"""Wave 6 (`[W1-K3]`): 32x32 Strict-FP32 Blackwell FlashAttention & Bucketed CUDA Graphs.

First-principles Blackwell `sm_120` (RTX PRO 6000 / RTX 5050) and contingency `sm_100`
(B200 A4) bare-metal engine implementing two zero-stub, `0-ULP` OFF-toggleable systems:

1. **`fused_flash_attn_32x32_strict_fp32` (`FlashAttention32x32StrictFP32Module6`):**
   - Retiled at `BLOCK_M = 32, BLOCK_N = 32` with rolled `STEP_D = 16` sub-tiling specifically
     for strict IEEE-754 FP32 (zero TF32 Tensor Cores), eliminating the `64x64` `224..288 > 255`
     register spill cliff on `sm_120`: `<= 96` regs/thread, `0` local register spills (PTX
     `.local == 0`, `ptxas` `stack/spill == 0 B`, SASS `STL/LDL == 0`), and `<= 48 KiB` SMEM
     (`~6 KiB` actual -> `2` CTAs/SM = `376` active CTAs across `188` SMs on RTX PRO 6000).
   - Pure strict IEEE-754 `.rn.f32` math (`0` `.ftz`, `0` `.approx`, `0` `atom.f32`, `0` `f64`,
     `0` Tensor-Core MMA, `input_precision="ieee"`, `enable_reflect_ftz=False`).
   - Inline compensated overflow/underflow-safe `QK-RMSNorm` scaling (`O(T D)` `inv_rms` stats +
     inline register normalization), `softcap(30.0)`, causal or full masking, implicit
     attention-sink-free null-key (`m_0 = 0.0, l_0 = 1.0`, `V_null = 0`, zero `torch.cat`), and
     optional 1-row-overlap strictly causal 2-tap Haar wavelet denoising on `(K, V)` with exact
     analytical zero-atomic Forward + Backward (`dQ`, `dK`, `dV`).
   - Exact strict-FP32/FP64 PyTorch fallback (`< 1e-5` fwd, `< 1e-4` bwd vs FP64 explicit
     attention across `D = 256..10,240+`, `T = 1..1024`, `hd = 16..128+`) with `0-ULP` `-0.0`
     signbit preservation when `enabled=False`.

2. **`StaticBucketedCUDAGraphRunner6` (`BucketedCUDAGraphConfig6`):**
   - Static padded breadth bucketing across `<= 9` canonical buckets
     `(64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)` covering dynamic `N_t in [1..16384]`
     with `valid_mask` zero-bleed isolation (`padded_slot_max_bleed == 0.0`), zero host syncs
     during warmup/capture/replay, `0-ULP` eager-vs-graph bitwise parity verifier, clean CPU
     static-buffer passthrough, and zero-sync automatic cache invalidation on model weight
     (`_version` / `data_ptr`), shape, dtype, device, grad-mode, or `training`-mode changes.
"""

from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

import torch
import torch.nn as nn
from torch import Tensor

try:
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.language.extra import libdevice

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments without Triton
    triton = None
    tl = None
    GPUTarget = None
    ASTSource = None
    libdevice = None
    _HAS_TRITON = False


# ---------------------------------------------------------------------------
# Hardware Constants & Strict Policy Contracts
# ---------------------------------------------------------------------------

BLACKWELL_TARGET_ARCH_6: int = 120  # RTX 5050 & RTX PRO 6000 Blackwell (sm_120 / GB202)
BLACKWELL_CONTINGENCY_ARCH_6: int = 100  # B200 A4 contingency (sm_100)
SM120_TWO_CTA_SMEM_LIMIT_BYTES_6: int = 49_152  # 48 KiB/CTA -> 2 CTAs/SM (376 CTAs on 188 SMs)
SM120_MAX_REGS_PER_THREAD_TARGET_6: int = 96  # <= 96 regs/thread -> 0 spills, 2 CTAs/SM
FLASH32_BLOCK_M_6: int = 32
FLASH32_BLOCK_N_6: int = 32
FLASH32_STEP_D_6: int = 16

CANONICAL_BREADTH_BUCKETS_6: tuple[int, ...] = (
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
)
MAX_STATIC_BUCKETS_6: int = 9

_CUDA_BIN_CANDIDATES: tuple[Path, ...] = (
    Path("/usr/local/cuda/bin"),
    Path("/usr/local/cuda-13.0/bin"),
    Path("/usr/local/cuda-12.8/bin"),
)


class Wave6PrecisionError(TypeError):
    """Raised when strict IEEE-754 FP32/FP64 policy (`#1934`) is violated."""


class Wave6PTXAuditError(RuntimeError):
    """Raised when offline `sm_120`/`sm_100` PTX, `ptxas`, or SASS fails strict verification."""


class BucketedCUDAGraphError6(RuntimeError):
    """Raised on CUDA Graph bucketing, zero-sync, bleed, or parity contract violations."""


# ---------------------------------------------------------------------------
# Strict Input & Runtime Validation Helpers (0 bare asserts, 0 host syncs)
# ---------------------------------------------------------------------------


def _require_bool_6(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a strict bool, got {type(value).__name__}")
    return value


def _require_int_6(
    value: Any, name: str, *, min_val: int | None = None, max_val: int | None = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a strict int, got {type(value).__name__}")
    if min_val is not None and value < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {value}")
    if max_val is not None and value > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {value}")
    return value


def _require_float_6(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a strict float, got {type(value).__name__}")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value}")
    if strictly_positive and f <= 0.0:
        raise ValueError(f"{name} must be > 0, got {f}")
    if min_val is not None and f < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {f}")
    if max_val is not None and f > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {f}")
    return f


def _autocast_device_type_6(x: Tensor) -> str:
    return "cuda" if x.device.type == "cuda" else "cpu"


def _require_strict_fp_tensor_6(
    x: Any,
    name: str,
    *,
    ndim: int | None = None,
    allow_fp64: bool = True,
) -> Tensor:
    if not isinstance(x, Tensor):
        raise Wave6PrecisionError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    allowed = (torch.float32, torch.float64) if allow_fp64 else (torch.float32,)
    if x.dtype not in allowed:
        raise Wave6PrecisionError(
            f"STRICT_IEEE_FP32_VIOLATION (#1934): {name} must have dtype in {allowed}, "
            f"got {x.dtype}"
        )
    if ndim is not None and x.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {tuple(x.shape)}")
    return x


def _require_bool_mask_6(
    mask: Any,
    name: str,
    expected_shape: tuple[int, ...],
    *,
    device: torch.device,
) -> Tensor:
    if not isinstance(mask, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(mask).__name__}")
    if mask.dtype != torch.bool:
        raise TypeError(f"{name} must have dtype torch.bool, got {mask.dtype}")
    if tuple(mask.shape) != expected_shape:
        raise ValueError(f"{name} shape {tuple(mask.shape)} != expected {expected_shape}")
    if mask.device != device:
        raise ValueError(f"{name} device {mask.device} != expected {device}")
    return mask


def enforce_strict_ieee_fp32_runtime_6() -> None:
    """Configure PyTorch backends for strict IEEE-754 FP32 (PyTorch 2.x / 2.14 compatible)."""
    torch.set_float32_matmul_precision("highest")
    cuda_be = getattr(torch.backends, "cuda", None)
    mm_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if mm_be is not None:
        if hasattr(mm_be, "fp32_precision"):
            mm_be.fp32_precision = "ieee"
        elif hasattr(mm_be, "allow_tf32"):
            mm_be.allow_tf32 = False
    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None:
        if hasattr(cudnn_be, "fp32_precision"):
            cudnn_be.fp32_precision = "ieee"
            for sub_name in ("conv", "rnn"):
                sub_be = getattr(cudnn_be, sub_name, None)
                if sub_be is not None and hasattr(sub_be, "fp32_precision"):
                    sub_be.fp32_precision = "ieee"
        elif hasattr(cudnn_be, "allow_tf32"):
            cudnn_be.allow_tf32 = False


def assert_strict_ieee_fp32_runtime_6(
    device: torch.device | str | None = None,
    *,
    forbid_ambient_autocast: bool = False,
) -> None:
    """Fail closed if TF32 mode is enabled (or active autocast when requested; `0` syncs)."""
    _require_bool_6(forbid_ambient_autocast, "forbid_ambient_autocast")
    if forbid_ambient_autocast:
        if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
            raise Wave6PrecisionError(
                "STRICT_IEEE_FP32_VIOLATION (#1934): active autocast context is forbidden."
            )
        if device is not None:
            dev = torch.device(device) if isinstance(device, str) else device
            if dev.type not in ("cpu", "cuda") and torch.is_autocast_enabled(dev.type):
                raise Wave6PrecisionError(
                    f"STRICT_IEEE_FP32_VIOLATION (#1934): active autocast on {dev.type!r}."
                )
    cuda_be = getattr(torch.backends, "cuda", None)
    mm_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if mm_be is not None:
        if hasattr(mm_be, "fp32_precision"):
            val = str(mm_be.fp32_precision).lower()
            if val not in ("ieee", "none"):
                raise Wave6PrecisionError(
                    f"STRICT_IEEE_FP32_VIOLATION (#1934): cuda.matmul.fp32_precision={val!r}"
                )
        elif hasattr(mm_be, "allow_tf32") and mm_be.allow_tf32 is True:
            raise Wave6PrecisionError(
                "STRICT_IEEE_FP32_VIOLATION (#1934): cuda.matmul.allow_tf32=True"
            )
    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None:
        if hasattr(cudnn_be, "fp32_precision"):
            val = str(cudnn_be.fp32_precision).lower()
            if val not in ("ieee", "none"):
                raise Wave6PrecisionError(
                    f"STRICT_IEEE_FP32_VIOLATION (#1934): cudnn.fp32_precision={val!r}"
                )
        elif hasattr(cudnn_be, "allow_tf32") and cudnn_be.allow_tf32 is True:
            raise Wave6PrecisionError("STRICT_IEEE_FP32_VIOLATION (#1934): cudnn.allow_tf32=True")


def _tensor_bitwise_zero_ulp_equal_6(a: Tensor, b: Tensor) -> bool:
    """Return True iff `a` and `b` match bit-for-bit across all bytes (incl. `-0.0`)."""
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return False
    a_u8 = a.detach().contiguous().view(torch.uint8)
    b_u8 = b.detach().contiguous().view(torch.uint8)
    return bool(torch.equal(a_u8, b_u8))


# ---------------------------------------------------------------------------
# Strict Zero-Host-Sync Context Manager (Captures ALL Host Sync Entrypoints)
# ---------------------------------------------------------------------------


class ZeroHostSyncGuard6:
    """Trap tensor host syncs (`item/tolist/numpy/cpu/bool/float/int/nonzero/equal/to/sync`)."""

    def __init__(self, *, fail_closed: bool = True) -> None:
        self.fail_closed = _require_bool_6(fail_closed, "fail_closed")
        self.counts: dict[str, int] = {
            "item": 0,
            "tolist": 0,
            "numpy": 0,
            "cpu": 0,
            "__bool__": 0,
            "__float__": 0,
            "__int__": 0,
            "nonzero": 0,
            "equal": 0,
            "to_cpu": 0,
            "cuda_sync": 0,
        }
        self._originals: dict[str, Any] = {}

    @property
    def total_syncs(self) -> int:
        return int(sum(self.counts.values()))

    def __enter__(self) -> Self:
        for key in self.counts:
            self.counts[key] = 0
        self._originals = {
            "item": Tensor.item,
            "tolist": Tensor.tolist,
            "numpy": Tensor.numpy,
            "cpu": Tensor.cpu,
            "__bool__": Tensor.__bool__,
            "__float__": Tensor.__float__,
            "__int__": Tensor.__int__,
            "nonzero": Tensor.nonzero,
            "equal": Tensor.equal,
            "to": Tensor.to,
            "torch_nonzero": torch.nonzero,
            "torch_equal": torch.equal,
            "cuda_sync": getattr(torch.cuda, "synchronize", None),
        }

        def _make_wrapper(attr_name: str, orig_fn: Callable[..., Any]) -> Callable[..., Any]:
            def _wrapped(self_t: Tensor, *args: Any, **kwargs: Any) -> Any:
                self.counts[attr_name] += 1
                if self.fail_closed:
                    raise BucketedCUDAGraphError6(
                        f"HOT_PATH_HOST_SYNC_DETECTED: Tensor.{attr_name}() in guarded region"
                    )
                return orig_fn(self_t, *args, **kwargs)

            return _wrapped

        for attr_name in (
            "item",
            "tolist",
            "numpy",
            "cpu",
            "__bool__",
            "__float__",
            "__int__",
            "nonzero",
            "equal",
        ):
            setattr(Tensor, attr_name, _make_wrapper(attr_name, self._originals[attr_name]))

        orig_to = self._originals["to"]

        def _wrapped_to(self_t: Tensor, *args: Any, **kwargs: Any) -> Any:
            target_dev: Any = kwargs.get("device")
            explicit_dev = target_dev is not None
            if target_dev is None and args:
                first = args[0]
                if isinstance(first, (torch.device, str)):
                    target_dev = first
                    explicit_dev = True
                elif isinstance(first, Tensor):
                    target_dev = first.device
            is_cpu_target = False
            if isinstance(target_dev, torch.device):
                is_cpu_target = target_dev.type == "cpu"
            elif isinstance(target_dev, str):
                is_cpu_target = target_dev.lower().startswith("cpu")
            if is_cpu_target and (explicit_dev or self_t.device.type != "cpu"):
                self.counts["to_cpu"] += 1
                if self.fail_closed:
                    raise BucketedCUDAGraphError6(
                        "HOT_PATH_HOST_SYNC_DETECTED: Tensor.to('cpu') in guarded region"
                    )
            return orig_to(self_t, *args, **kwargs)

        Tensor.to = _wrapped_to  # type: ignore[method-assign]

        orig_torch_nonzero = self._originals["torch_nonzero"]

        def _wrapped_torch_nonzero(*args: Any, **kwargs: Any) -> Any:
            self.counts["nonzero"] += 1
            if self.fail_closed:
                raise BucketedCUDAGraphError6(
                    "HOT_PATH_HOST_SYNC_DETECTED: torch.nonzero() in guarded region"
                )
            return orig_torch_nonzero(*args, **kwargs)

        torch.nonzero = _wrapped_torch_nonzero  # type: ignore[assignment]

        orig_torch_equal = self._originals["torch_equal"]

        def _wrapped_torch_equal(*args: Any, **kwargs: Any) -> Any:
            self.counts["equal"] += 1
            if self.fail_closed:
                raise BucketedCUDAGraphError6(
                    "HOT_PATH_HOST_SYNC_DETECTED: torch.equal() in guarded region"
                )
            return orig_torch_equal(*args, **kwargs)

        torch.equal = _wrapped_torch_equal  # type: ignore[assignment]

        orig_cuda_sync = self._originals["cuda_sync"]
        if orig_cuda_sync is not None:

            def _wrapped_cuda_sync(*args: Any, **kwargs: Any) -> Any:
                self.counts["cuda_sync"] += 1
                if self.fail_closed:
                    raise BucketedCUDAGraphError6(
                        "HOT_PATH_HOST_SYNC_DETECTED: torch.cuda sync called inside guarded region"
                    )
                return orig_cuda_sync(*args, **kwargs)

            torch.cuda.synchronize = _wrapped_cuda_sync
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        for attr_name in (
            "item",
            "tolist",
            "numpy",
            "cpu",
            "__bool__",
            "__float__",
            "__int__",
            "nonzero",
            "equal",
            "to",
        ):
            if attr_name in self._originals:
                setattr(Tensor, attr_name, self._originals[attr_name])
        if "torch_nonzero" in self._originals:
            torch.nonzero = self._originals["torch_nonzero"]  # type: ignore[assignment]
        if "torch_equal" in self._originals:
            torch.equal = self._originals["torch_equal"]  # type: ignore[assignment]
        if self._originals.get("cuda_sync") is not None:
            torch.cuda.synchronize = self._originals["cuda_sync"]
        if exc_type is None and self.fail_closed and self.total_syncs > 0:
            raise BucketedCUDAGraphError6(
                f"HOT_PATH_HOST_SYNC_DETECTED: total={self.total_syncs}, counts={self.counts}"
            )


# ---------------------------------------------------------------------------
# Pure Strict-IEEE-754 FP32 Triton Device Primitives (`0` .ftz/.approx/f64)
# ---------------------------------------------------------------------------

if _HAS_TRITON:  # pragma: no cover - Compiled offline to sm_120/sm_100 PTX/SASS and run on CUDA

    @triton.jit
    def _w6_exp_rn_f32(x):
        """Strict IEEE-754 FP32 `exp(x)` via `fma_rn` + split-exp (`0` .ftz/.approx/f64)."""
        xc = tl.minimum(tl.maximum(x * 1.4426950408889634, -149.0), 128.0)
        kf = libdevice.rint(xc)
        r = (xc - kf) * 0.6931471824645996
        p = 0.001388894859701395
        p = libdevice.fma_rn(p, r, 0.008333368226885796)
        p = libdevice.fma_rn(p, r, 4.1666664183139801e-02)
        p = libdevice.fma_rn(p, r, 1.6666667163372040e-01)
        p = libdevice.fma_rn(p, r, 5.0000000000000000e-01)
        p = libdevice.fma_rn(p, r, 1.0)
        p = libdevice.fma_rn(p, r, 1.0)
        ki = kf.to(tl.int32)
        k1 = ki >> 1
        k2 = ki - k1
        s1 = ((k1 + 127) << 23).to(tl.float32, bitcast=True)
        s2 = ((k2 + 127) << 23).to(tl.float32, bitcast=True)
        y = p * s1 * s2
        y = tl.where(x >= 88.722839, float("inf"), y)
        y = tl.where(x <= -103.97208, 0.0, y)
        return tl.where(x == x, y, x)

    @triton.jit
    def _w6_tanh_rn_f32(x):
        """Overflow-free strict IEEE-754 FP32 `tanh(x)` (`0` .ftz/.approx/CALL)."""
        ax = tl.abs(x)
        e = _w6_exp_rn_f32(tl.minimum(ax, 10.0) * -2.0)
        d = 1.0 + e  # strictly in [1.0, 2.0] -> exact 3-step Markstein FMA quotient (< 1 ULP)
        n = 1.0 - e
        dt = d - 1.5
        y = libdevice.fma_rn(
            libdevice.fma_rn(0.29629629850387573, dt, -0.4444444477558136),
            dt,
            0.6666666865348816,
        )
        y = libdevice.fma_rn(y, libdevice.fma_rn(-d, y, 1.0), y)
        y = libdevice.fma_rn(y, libdevice.fma_rn(-d, y, 1.0), y)
        q0 = n * y
        t = libdevice.fma_rn(y, libdevice.fma_rn(-d, q0, n), q0)
        t = tl.where(ax >= 9.010913848876953, 1.0, t)
        t_sm = libdevice.fma_rn(ax * ax * ax, -0.3333333432674408, ax)
        t = tl.where(ax < 0.0009765625, t_sm, t)
        res = tl.where(x < 0.0, -t, t)
        return tl.where(x == x, res, x)

    @triton.jit
    def _w6_log_rn_f32(x):
        """Strict IEEE-754 FP32 `ln(x)` (`x > 0`): exp split + atanh (`0` .ftz/.approx/CALL)."""
        ix = x.to(tl.int32, bitcast=True)
        exp_i = ((ix >> 23) & 255) - 127
        m = ((ix & 0x007FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)
        gt = m > 1.4142135623730951
        m = tl.where(gt, m * 0.5, m)
        exp_i = tl.where(gt, exp_i + 1, exp_i)
        d = m + 1.0  # strictly in [1.7071, 2.4142] -> exact Markstein FMA quotient (< 1 ULP)
        n = m - 1.0
        dt = d - 2.0
        y = libdevice.fma_rn(libdevice.fma_rn(0.125, dt, -0.25), dt, 0.5)
        y = libdevice.fma_rn(y, libdevice.fma_rn(-d, y, 1.0), y)
        y = libdevice.fma_rn(y, libdevice.fma_rn(-d, y, 1.0), y)
        u0 = n * y
        u = libdevice.fma_rn(y, libdevice.fma_rn(-d, u0, n), u0)
        u2 = u * u
        p = libdevice.fma_rn(0.1111111111111111, u2, 0.14285714285714285)
        p = libdevice.fma_rn(p, u2, 0.2)
        p = libdevice.fma_rn(p, u2, 0.3333333333333333)
        p = libdevice.fma_rn(p, u2, 1.0)
        ln_m = (2.0 * u) * p
        ef = exp_i.to(tl.float32)
        res = libdevice.fma_rn(
            ef, 1.428606765330187e-06, libdevice.fma_rn(ef, 0.693145751953125, ln_m)
        )
        res = tl.where(x == float("inf"), float("inf"), res)
        res = tl.where(x == 0.0, -float("inf"), res)
        res = tl.where(x < 0.0, float("nan"), res)
        return tl.where(x == x, res, float("nan"))

    @triton.jit
    def _w6_twosum_efdd_add_f32(hi, lo, x):
        """Knuth TwoSum EFDD 48-bit compensated FP32 addition (`0` f64 instructions)."""
        s = libdevice.add_rn(hi, x)
        bb = libdevice.add_rn(s, -hi)
        err = libdevice.add_rn(
            libdevice.add_rn(hi, -libdevice.add_rn(s, -bb)), libdevice.add_rn(x, -bb)
        )
        lo_acc = libdevice.add_rn(lo, err)
        hi_out = libdevice.add_rn(s, lo_acc)
        lo_out = libdevice.add_rn(libdevice.add_rn(s, -hi_out), lo_acc)
        return hi_out, lo_out

    # -----------------------------------------------------------------------
    # 1A. O(B H T D) Compensated QK-RMSNorm `inv_rms` Kernel (0 spills, 0 SMEM)
    # -----------------------------------------------------------------------

    @triton.jit
    def _flash32_qk_rmsnorm_inv_rms_kernel(
        x_ptr,
        mask_ptr,
        inv_rms_ptr,
        stride_xb,
        stride_xh,
        stride_xt,
        stride_xd,
        stride_mb,
        stride_mt,
        stride_ib,
        stride_ih,
        stride_it,
        T,
        D,
        QK_NORM_EPS,
        HAAR_W_CUR,
        HAAR_W_PRV,
        H_DIM: tl.constexpr,
        HAS_MASK: tl.constexpr,
        USE_CAUSAL_HAAR: tl.constexpr,
        BLOCK_T: tl.constexpr,
        STEP_D: tl.constexpr,
    ) -> None:
        """Compute exact overflow/underflow-safe compensated `inv_rms` once per token in O(TD)."""
        num_t = tl.cdiv(T, BLOCK_T)
        pid = tl.program_id(0)
        pid_t = pid % num_t
        pid_bh = pid // num_t
        b_idx = pid_bh // H_DIM
        h_idx = pid_bh % H_DIM

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_in = offs_t < T
        b_i64 = b_idx.to(tl.int64)
        h_i64 = h_idx.to(tl.int64)
        offs_t64 = offs_t.to(tl.int64)
        m_base = mask_ptr + b_i64 * stride_mb
        if HAS_MASK:
            v_t = t_in & (tl.load(m_base + offs_t64 * stride_mt, mask=t_in, other=0) != 0)
        else:
            v_t = t_in
        if USE_CAUSAL_HAAR:
            hp = v_t & (offs_t > 0)
            op_m = tl.where(hp, offs_t - 1, 0)
            if HAS_MASK:
                pv = hp & (tl.load(m_base + op_m.to(tl.int64) * stride_mt, mask=hp, other=0) != 0)
            else:
                pv = hp
        else:
            pv = tl.zeros([BLOCK_T], dtype=tl.int1)

        x_base = x_ptr + b_i64 * stride_xb + h_i64 * stride_xh
        se = libdevice.sqrt_rn(QK_NORM_EPS)

        x_max = tl.zeros([BLOCK_T], dtype=tl.float32)
        for d0 in tl.range(0, D, STEP_D, loop_unroll_factor=1):
            od = d0 + tl.arange(0, STEP_D)
            di = od[None, :] < D
            od64 = od.to(tl.int64)
            xc = tl.load(
                x_base + offs_t64[:, None] * stride_xt + od64[None, :] * stride_xd,
                mask=v_t[:, None] & di,
                other=0.0,
            ).to(tl.float32)
            if USE_CAUSAL_HAAR:
                op_x = tl.maximum(offs_t - 1, 0).to(tl.int64)
                xp = tl.load(
                    x_base + op_x[:, None] * stride_xt + od64[None, :] * stride_xd,
                    mask=pv[:, None] & di,
                    other=0.0,
                ).to(tl.float32)
                xc = tl.where(pv[:, None], libdevice.fma_rn(HAAR_W_CUR, xc, HAAR_W_PRV * xp), xc)
            x_max = tl.maximum(x_max, tl.max(tl.abs(xc), axis=1))

        inv_r = libdevice.div_rn(1.0, tl.maximum(x_max, se))
        sum_u2 = tl.zeros([BLOCK_T], dtype=tl.float32)
        for d0 in tl.range(0, D, STEP_D, loop_unroll_factor=1):
            od = d0 + tl.arange(0, STEP_D)
            di = od[None, :] < D
            od64 = od.to(tl.int64)
            xc = tl.load(
                x_base + offs_t64[:, None] * stride_xt + od64[None, :] * stride_xd,
                mask=v_t[:, None] & di,
                other=0.0,
            ).to(tl.float32)
            if USE_CAUSAL_HAAR:
                op_x = tl.maximum(offs_t - 1, 0).to(tl.int64)
                xp = tl.load(
                    x_base + op_x[:, None] * stride_xt + od64[None, :] * stride_xd,
                    mask=pv[:, None] & di,
                    other=0.0,
                ).to(tl.float32)
                xc = tl.where(pv[:, None], libdevice.fma_rn(HAAR_W_CUR, xc, HAAR_W_PRV * xp), xc)
            u = xc * inv_r[:, None]
            sum_u2 += tl.sum(u * u, axis=1)

        xe = se * inv_r
        d_f32 = D.to(tl.float32)
        inv_sig = libdevice.div_rn(
            1.0, libdevice.sqrt_rn(libdevice.fma_rn(xe, xe, libdevice.div_rn(sum_u2, d_f32)))
        )
        inv_rms = tl.where(v_t, inv_r * inv_sig, 0.0)
        tl.store(
            inv_rms_ptr + b_i64 * stride_ib + h_i64 * stride_ih + offs_t64 * stride_it,
            inv_rms,
            mask=t_in,
            eviction_policy="evict_first",
        )

    # -----------------------------------------------------------------------
    # 1B. 32x32 Strict-FP32 FlashAttention Forward Kernel (`sm_120` / `sm_100`)
    #     <= 96 regs/thread, 0 local register spills, <= 8 KiB SMEM!
    # -----------------------------------------------------------------------

    @triton.jit
    def _flash32_strict_fp32_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        q_inv_ptr,
        k_inv_ptr,
        mask_ptr,
        out_ptr,
        lse_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_qib,
        stride_qih,
        stride_qit,
        stride_kib,
        stride_kih,
        stride_kit,
        stride_mb,
        stride_mt,
        stride_ob,
        stride_oh,
        stride_ot,
        stride_od,
        stride_lb,
        stride_lh,
        stride_lt,
        T,
        D,
        SM_SCALE,
        SOFTCAP,
        INV_SOFTCAP,
        HAAR_W_CUR,
        HAAR_W_PRV,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        CAUSAL: tl.constexpr,
        HAS_MASK: tl.constexpr,
        USE_QK_RMSNORM: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        USE_NULL_KEY: tl.constexpr,
        USE_CAUSAL_HAAR: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        STEP_D: tl.constexpr,
    ) -> None:
        num_m = tl.cdiv(T, BLOCK_M)
        num_dv = tl.cdiv(D, STEP_D)
        pid = tl.program_id(0)
        pid_rest = pid // num_dv
        pid_m_raw = pid_rest % num_m
        pid_bh = pid_rest // num_m
        pid_m = (num_m - 1 - pid_m_raw) if CAUSAL else pid_m_raw
        b_idx = pid_bh // H_Q

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_in = offs_m < T
        b_i64 = b_idx.to(tl.int64)
        if HAS_MASK:
            q_v = m_in & (
                tl.load(
                    mask_ptr + b_i64 * stride_mb + offs_m.to(tl.int64) * stride_mt,
                    mask=m_in,
                    other=0,
                )
                != 0
            )
        else:
            q_v = m_in

        neg_inf = -float("inf")
        if USE_NULL_KEY:
            m_i = tl.zeros([BLOCK_M], dtype=tl.float32)
            l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        else:
            m_i = tl.full([BLOCK_M], neg_inf, dtype=tl.float32)
            l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, STEP_D], dtype=tl.float32)
        hi_n = tl.minimum(T, pid_m * BLOCK_M + BLOCK_M) if CAUSAL else T

        for start_n in tl.range(0, hi_n, BLOCK_N, loop_unroll_factor=1):
            pid_k = tl.program_id(0)
            pid_bh_k = (pid_k // num_dv) // num_m
            b_k = (pid_bh_k // H_Q).to(tl.int64)
            h_q_k = (pid_bh_k % H_Q).to(tl.int64)
            h_kv_k = ((pid_bh_k % H_Q) // GQA_GROUP).to(tl.int64)
            m_base = mask_ptr + b_k * stride_mb

            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_in = offs_n < T
            offs_n64 = offs_n.to(tl.int64)
            offs_m64 = offs_m.to(tl.int64)
            if HAS_MASK:
                k_v = n_in & (tl.load(m_base + offs_n64 * stride_mt, mask=n_in, other=0) != 0)
            else:
                k_v = n_in

            if USE_CAUSAL_HAAR:
                hp = k_v & (offs_n > 0)
                op_m = tl.where(hp, offs_n - 1, 0)
                if HAS_MASK:
                    pv = hp & (
                        tl.load(m_base + op_m.to(tl.int64) * stride_mt, mask=hp, other=0) != 0
                    )
                else:
                    pv = hp
            else:
                pv = tl.zeros([BLOCK_N], dtype=tl.int1)

            if USE_QK_RMSNORM:
                q_inv_rms = tl.load(
                    q_inv_ptr + b_k * stride_qib + h_q_k * stride_qih + offs_m64 * stride_qit,
                    mask=q_v,
                    other=0.0,
                ).to(tl.float32)
                k_inv_rms = tl.load(
                    k_inv_ptr + b_k * stride_kib + h_kv_k * stride_kih + offs_n64 * stride_kit,
                    mask=k_v,
                    other=0.0,
                ).to(tl.float32)
            else:
                q_inv_rms = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
                k_inv_rms = tl.full([BLOCK_N], 1.0, dtype=tl.float32)

            q_base = q_ptr + b_k * stride_qb + h_q_k * stride_qh
            k_base = k_ptr + b_k * stride_kb + h_kv_k * stride_kh
            s = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for d0 in tl.range(0, D, STEP_D, loop_unroll_factor=1):
                od = d0 + tl.arange(0, STEP_D)
                di = od[None, :] < D
                od64 = od.to(tl.int64)
                qc = tl.load(
                    q_base + offs_m64[:, None] * stride_qt + od64[None, :] * stride_qd,
                    mask=q_v[:, None] & di,
                    other=0.0,
                ).to(tl.float32)
                kc = tl.load(
                    k_base + offs_n64[:, None] * stride_kt + od64[None, :] * stride_kd,
                    mask=k_v[:, None] & di,
                    other=0.0,
                ).to(tl.float32)
                if USE_CAUSAL_HAAR:
                    op_k = tl.maximum(offs_n - 1, 0).to(tl.int64)
                    kp = tl.load(
                        k_base + op_k[:, None] * stride_kt + od64[None, :] * stride_kd,
                        mask=pv[:, None] & di,
                        other=0.0,
                    ).to(tl.float32)
                    kc = tl.where(
                        pv[:, None], libdevice.fma_rn(HAAR_W_CUR, kc, HAAR_W_PRV * kp), kc
                    )
                if USE_QK_RMSNORM:
                    qc = qc * q_inv_rms[:, None]
                    kc = kc * k_inv_rms[:, None]
                s += tl.dot(qc, tl.trans(kc), input_precision="ieee")

            s = s * SM_SCALE
            if USE_SOFTCAP:
                s = SOFTCAP * _w6_tanh_rn_f32(s * INV_SOFTCAP)

            pair_valid = q_v[:, None] & k_v[None, :]
            if CAUSAL:
                pair_valid = pair_valid & (offs_n[None, :] <= offs_m[:, None])

            s_nonfin_i = ((s.to(tl.int32, bitcast=True) & 0x7F800000) == 0x7F800000).to(tl.int32)
            s_bad_row = tl.max(tl.where(pair_valid, s_nonfin_i, 0), axis=1) > 0

            m_new = tl.maximum(m_i, tl.max(tl.where(pair_valid, s, neg_inf), axis=1))
            if USE_NULL_KEY:
                alpha = _w6_exp_rn_f32(m_i - m_new)
                p = tl.where(
                    pair_valid,
                    _w6_exp_rn_f32(tl.where(pair_valid, s - m_new[:, None], -1000.0)),
                    0.0,
                )
            else:
                row_act = m_new > neg_inf
                prev_act = m_i > neg_inf
                m_safe = tl.where(row_act, m_new, 0.0)
                alpha = tl.where(
                    prev_act & row_act,
                    _w6_exp_rn_f32(tl.where(prev_act & row_act, m_i - m_safe, 0.0)),
                    0.0,
                )
                p_v = pair_valid & row_act[:, None]
                p = tl.where(
                    p_v,
                    _w6_exp_rn_f32(tl.where(p_v, s - m_safe[:, None], -1000.0)),
                    0.0,
                )

            pid_v = tl.program_id(0)
            pid_dv_v = pid_v % num_dv
            pid_bh_v = (pid_v // num_dv) // num_m
            b_v = (pid_bh_v // H_Q).to(tl.int64)
            h_kv_v = ((pid_bh_v % H_Q) // GQA_GROUP).to(tl.int64)
            v_base = v_ptr + b_v * stride_vb + h_kv_v * stride_vh
            offs_dv = pid_dv_v * STEP_D + tl.arange(0, STEP_D)
            dv_in = offs_dv < D
            offs_dv64 = offs_dv.to(tl.int64)
            vc = tl.load(
                v_base + offs_n64[:, None] * stride_vt + offs_dv64[None, :] * stride_vd,
                mask=k_v[:, None] & dv_in[None, :],
                other=0.0,
            ).to(tl.float32)
            if USE_CAUSAL_HAAR:
                op_v = tl.maximum(offs_n - 1, 0).to(tl.int64)
                vp = tl.load(
                    v_base + op_v[:, None] * stride_vt + offs_dv64[None, :] * stride_vd,
                    mask=pv[:, None] & dv_in[None, :],
                    other=0.0,
                ).to(tl.float32)
                vc = tl.where(pv[:, None], libdevice.fma_rn(HAAR_W_CUR, vc, HAAR_W_PRV * vp), vc)

            vc_exp = vc.to(tl.int32, bitcast=True) & 0x7F800000
            vc_fin = vc_exp != 0x7F800000
            vc_safe = tl.where(vc_fin, vc, 0.0)
            vc_bad_n = tl.max((vc_exp == 0x7F800000).to(tl.int32), axis=1) > 0
            hit_bad_v = tl.max(tl.where(pair_valid & vc_bad_n[None, :], 1, 0), axis=1) > 0

            l_i = l_i * alpha + tl.sum(p, axis=1)
            l_i = tl.where(s_bad_row, float("nan"), l_i)
            acc = acc * alpha[:, None] + tl.dot(p, vc_safe, input_precision="ieee")
            acc = tl.where((hit_bad_v | s_bad_row)[:, None], float("nan"), acc)
            m_i = m_new

        pid_e = tl.program_id(0)
        pid_dv_e = pid_e % num_dv
        pid_bh_e = (pid_e // num_dv) // num_m
        b_e = (pid_bh_e // H_Q).to(tl.int64)
        h_q_e = (pid_bh_e % H_Q).to(tl.int64)
        offs_dv_e = pid_dv_e * STEP_D + tl.arange(0, STEP_D)
        dv_in_e = offs_dv_e < D

        if USE_NULL_KEY:
            inv_l = libdevice.div_rn(1.0, l_i)
            out = tl.where(q_v[:, None], acc * inv_l[:, None], 0.0)
            lse = tl.where(q_v, m_i + _w6_log_rn_f32(l_i), 0.0)
        else:
            v_row = q_v & (l_i > 0.0) & (m_i > neg_inf)
            l_nan = (l_i.to(tl.int32, bitcast=True) & 0x7FFFFFFF) > 0x7F800000
            safe_l = tl.where(v_row, l_i, 1.0)
            out = tl.where(v_row[:, None], acc * libdevice.div_rn(1.0, safe_l)[:, None], 0.0)
            out = tl.where((q_v & l_nan)[:, None], float("nan"), out)
            lse = tl.where(v_row, m_i + _w6_log_rn_f32(safe_l), neg_inf)
            lse = tl.where(q_v & l_nan, float("nan"), lse)

        offs_m64_e = offs_m.to(tl.int64)
        tl.store(
            out_ptr
            + b_e * stride_ob
            + h_q_e * stride_oh
            + offs_m64_e[:, None] * stride_ot
            + offs_dv_e.to(tl.int64)[None, :] * stride_od,
            out,
            mask=m_in[:, None] & dv_in_e[None, :],
            eviction_policy="evict_first",
        )
        if pid_dv_e == 0:
            tl.store(
                lse_ptr + b_e * stride_lb + h_q_e * stride_lh + offs_m64_e * stride_lt,
                lse,
                mask=m_in,
                eviction_policy="evict_first",
            )

    # -----------------------------------------------------------------------
    # 1C. Zero-FP64 EFDD Delta Preprocess (`D_i = sum_d O_i * dO_i`)
    # -----------------------------------------------------------------------

    @triton.jit
    def _flash32_bwd_delta_efdd_kernel(
        o_ptr,
        do_ptr,
        delta_ptr,
        do_nz_ptr,
        stride_ob,
        stride_oh,
        stride_ot,
        stride_od,
        stride_dob,
        stride_doh,
        stride_dot,
        stride_dod,
        stride_db,
        stride_dh,
        stride_dt,
        stride_nzb,
        stride_nzh,
        stride_nzt,
        T,
        D,
        H_Q: tl.constexpr,
        BLOCK_M: tl.constexpr,
        STEP_D: tl.constexpr,
    ) -> None:
        """Pure-FP32 Knuth TwoSum EFDD dot-product + `do_nz` row mask (`0` f64, `0` spills)."""
        pid = tl.program_id(0)
        num_m = tl.cdiv(T, BLOCK_M)
        pid_m = pid % num_m
        pid_bh = pid // num_m
        b_i64 = (pid_bh // H_Q).to(tl.int64)
        h_q64 = (pid_bh % H_Q).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < T
        offs_m64 = offs_m.to(tl.int64)
        hi = tl.zeros([BLOCK_M], dtype=tl.float32)
        lo = tl.zeros([BLOCK_M], dtype=tl.float32)
        row_nz = tl.zeros([BLOCK_M], dtype=tl.int32)
        o_base = o_ptr + b_i64 * stride_ob + h_q64 * stride_oh + offs_m64[:, None] * stride_ot
        do_base = do_ptr + b_i64 * stride_dob + h_q64 * stride_doh + offs_m64[:, None] * stride_dot

        for d0 in tl.range(0, D, STEP_D, loop_unroll_factor=1):
            offs_d = d0 + tl.arange(0, STEP_D)
            md_mask = m_mask[:, None] & (offs_d[None, :] < D)
            od64 = offs_d.to(tl.int64)
            o_val = tl.load(o_base + od64[None, :] * stride_od, mask=md_mask, other=0.0).to(
                tl.float32
            )
            do_val = tl.load(do_base + od64[None, :] * stride_dod, mask=md_mask, other=0.0).to(
                tl.float32
            )
            do_mag = do_val.to(tl.int32, bitcast=True) & 0x7FFFFFFF
            do_zero = do_mag == 0
            prod = tl.where(do_zero, 0.0, o_val * do_val)
            hi, lo = _w6_twosum_efdd_add_f32(hi, lo, tl.sum(prod, axis=1))
            row_nz = tl.maximum(row_nz, tl.max(tl.where(md_mask & (do_mag != 0), 1, 0), axis=1))

        tl.store(
            delta_ptr + b_i64 * stride_db + h_q64 * stride_dh + offs_m64 * stride_dt,
            libdevice.add_rn(hi, lo),
            mask=m_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            do_nz_ptr + b_i64 * stride_nzb + h_q64 * stride_nzh + offs_m64 * stride_nzt,
            row_nz.to(tl.uint8),
            mask=m_mask,
            eviction_policy="evict_first",
        )

    # -----------------------------------------------------------------------
    # 1D. Zero-Atomic 32x32 Strict-FP32 Backward `dQ`, `dK`, `dV` Kernels
    # -----------------------------------------------------------------------

    @triton.jit
    def _flash32_strict_fp32_bwd_dq_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        q_inv_ptr,
        k_inv_ptr,
        mask_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        do_nz_ptr,
        dq_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_qib,
        stride_qih,
        stride_qit,
        stride_kib,
        stride_kih,
        stride_kit,
        stride_mb,
        stride_mt,
        stride_dob,
        stride_doh,
        stride_dot,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_lt,
        stride_deltab,
        stride_deltah,
        stride_deltat,
        stride_nzb,
        stride_nzh,
        stride_nzt,
        stride_dqb,
        stride_dqh,
        stride_dqt,
        stride_dqd,
        T,
        D,
        SM_SCALE,
        SOFTCAP,
        INV_SOFTCAP,
        HAAR_W_CUR,
        HAAR_W_PRV,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        CAUSAL: tl.constexpr,
        HAS_MASK: tl.constexpr,
        USE_QK_RMSNORM: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        USE_NULL_KEY: tl.constexpr,
        USE_CAUSAL_HAAR: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        STEP_D: tl.constexpr,
    ) -> None:
        num_m = tl.cdiv(T, BLOCK_M)
        num_dq = tl.cdiv(D, STEP_D)
        pid0 = tl.program_id(0)
        pid_rest0 = pid0 // num_dq
        pid_m_raw0 = pid_rest0 % num_m
        pid_bh0 = pid_rest0 // num_m
        pid_m = (num_m - 1 - pid_m_raw0) if CAUSAL else pid_m_raw0
        b_idx0 = (pid_bh0 // H_Q).to(tl.int64)
        h_q0 = (pid_bh0 % H_Q).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_in0 = offs_m < T
        offs_m64 = offs_m.to(tl.int64)
        m_base0 = mask_ptr + b_idx0 * stride_mb
        if HAS_MASK:
            q_v = m_in0 & (tl.load(m_base0 + offs_m64 * stride_mt, mask=m_in0, other=0) != 0)
        else:
            q_v = m_in0
        q_v = q_v & (
            tl.load(
                do_nz_ptr + b_idx0 * stride_nzb + h_q0 * stride_nzh + offs_m64 * stride_nzt,
                mask=q_v,
                other=0,
            )
            != 0
        )

        dq_acc = tl.zeros([BLOCK_M, STEP_D], dtype=tl.float32)
        hi_n = tl.minimum(T, pid_m * BLOCK_M + BLOCK_M) if CAUSAL else T

        for start_n in tl.range(0, hi_n, BLOCK_N, loop_unroll_factor=1):
            pid_k = tl.program_id(0)
            pid_bh_k = (pid_k // num_dq) // num_m
            b_k = (pid_bh_k // H_Q).to(tl.int64)
            h_q_k = (pid_bh_k % H_Q).to(tl.int64)
            h_kv_k = ((pid_bh_k % H_Q) // GQA_GROUP).to(tl.int64)
            m_base = mask_ptr + b_k * stride_mb

            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_in = offs_n < T
            offs_n64 = offs_n.to(tl.int64)
            if HAS_MASK:
                k_v = n_in & (tl.load(m_base + offs_n64 * stride_mt, mask=n_in, other=0) != 0)
            else:
                k_v = n_in
            if USE_CAUSAL_HAAR:
                hp = k_v & (offs_n > 0)
                op_m = tl.where(hp, offs_n - 1, 0)
                if HAS_MASK:
                    pv = hp & (
                        tl.load(m_base + op_m.to(tl.int64) * stride_mt, mask=hp, other=0) != 0
                    )
                else:
                    pv = hp
            else:
                pv = tl.zeros([BLOCK_N], dtype=tl.int1)

            if USE_QK_RMSNORM:
                q_inv_rms = tl.load(
                    q_inv_ptr + b_k * stride_qib + h_q_k * stride_qih + offs_m64 * stride_qit,
                    mask=q_v,
                    other=0.0,
                ).to(tl.float32)
                k_inv_rms = tl.load(
                    k_inv_ptr + b_k * stride_kib + h_kv_k * stride_kih + offs_n64 * stride_kit,
                    mask=k_v,
                    other=0.0,
                ).to(tl.float32)
            else:
                q_inv_rms = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
                k_inv_rms = tl.full([BLOCK_N], 1.0, dtype=tl.float32)

            q_base = q_ptr + b_k * stride_qb + h_q_k * stride_qh
            k_base = k_ptr + b_k * stride_kb + h_kv_k * stride_kh
            s = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for d0 in tl.range(0, D, STEP_D, loop_unroll_factor=1):
                od = d0 + tl.arange(0, STEP_D)
                di = od[None, :] < D
                od64 = od.to(tl.int64)
                kc = tl.load(
                    k_base + offs_n64[:, None] * stride_kt + od64[None, :] * stride_kd,
                    mask=k_v[:, None] & di,
                    other=0.0,
                ).to(tl.float32)
                if USE_CAUSAL_HAAR:
                    op_k = tl.maximum(offs_n - 1, 0).to(tl.int64)
                    kp = tl.load(
                        k_base + op_k[:, None] * stride_kt + od64[None, :] * stride_kd,
                        mask=pv[:, None] & di,
                        other=0.0,
                    ).to(tl.float32)
                    kc = tl.where(
                        pv[:, None], libdevice.fma_rn(HAAR_W_CUR, kc, HAAR_W_PRV * kp), kc
                    )
                if USE_QK_RMSNORM:
                    kc = kc * k_inv_rms[:, None]
                qc = tl.load(
                    q_base + offs_m64[:, None] * stride_qt + od64[None, :] * stride_qd,
                    mask=q_v[:, None] & di,
                    other=0.0,
                ).to(tl.float32)
                if USE_QK_RMSNORM:
                    qc = qc * q_inv_rms[:, None]
                s += tl.dot(qc, tl.trans(kc), input_precision="ieee")

            lse_m = tl.load(
                lse_ptr + b_k * stride_lb + h_q_k * stride_lh + offs_m64 * stride_lt,
                mask=q_v,
                other=-float("inf"),
            ).to(tl.float32)
            lse_v = q_v if USE_NULL_KEY else (q_v & (lse_m > -float("inf")))

            s_raw = s * SM_SCALE
            if USE_SOFTCAP:
                th = _w6_tanh_rn_f32(s_raw * INV_SOFTCAP)
                s_eff = SOFTCAP * th
                dcap_scale = (1.0 - th) * (1.0 + th) * SM_SCALE
            else:
                s_eff = s_raw
                dcap_scale = SM_SCALE

            pair_valid = lse_v[:, None] & k_v[None, :]
            if CAUSAL:
                pair_valid = pair_valid & (offs_n[None, :] <= offs_m[:, None])
            p_eff = tl.where(
                pair_valid,
                _w6_exp_rn_f32(tl.where(pair_valid, s_eff - lse_m[:, None], -1000.0)) * dcap_scale,
                0.0,
            )

            pid_bh_v = (tl.program_id(0) // num_dq) // num_m
            b_v = (pid_bh_v // H_Q).to(tl.int64)
            h_q_v = (pid_bh_v % H_Q).to(tl.int64)
            h_kv_v = ((pid_bh_v % H_Q) // GQA_GROUP).to(tl.int64)
            do_base = do_ptr + b_v * stride_dob + h_q_v * stride_doh
            v_base = v_ptr + b_v * stride_vb + h_kv_v * stride_vh
            dp = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for d0 in tl.range(0, D, STEP_D, loop_unroll_factor=1):
                od = d0 + tl.arange(0, STEP_D)
                di = od[None, :] < D
                od64 = od.to(tl.int64)
                vc = tl.load(
                    v_base + offs_n64[:, None] * stride_vt + od64[None, :] * stride_vd,
                    mask=k_v[:, None] & di,
                    other=0.0,
                ).to(tl.float32)
                if USE_CAUSAL_HAAR:
                    op_v = tl.maximum(offs_n - 1, 0).to(tl.int64)
                    vp = tl.load(
                        v_base + op_v[:, None] * stride_vt + od64[None, :] * stride_vd,
                        mask=pv[:, None] & di,
                        other=0.0,
                    ).to(tl.float32)
                    vc = tl.where(
                        pv[:, None], libdevice.fma_rn(HAAR_W_CUR, vc, HAAR_W_PRV * vp), vc
                    )
                vc_exp = vc.to(tl.int32, bitcast=True) & 0x7F800000
                vc_fin = vc_exp != 0x7F800000
                vc_bad_n = tl.max((vc_exp == 0x7F800000).to(tl.int32), axis=1) > 0
                do_c = tl.load(
                    do_base + offs_m64[:, None] * stride_dot + od64[None, :] * stride_dod,
                    mask=q_v[:, None] & di,
                    other=0.0,
                ).to(tl.float32)
                dp += tl.dot(do_c, tl.trans(tl.where(vc_fin, vc, 0.0)), input_precision="ieee")
                dp = tl.where(pair_valid & vc_bad_n[None, :], float("nan"), dp)

            delta_m = tl.load(
                delta_ptr + b_v * stride_deltab + h_q_v * stride_deltah + offs_m64 * stride_deltat,
                mask=q_v,
                other=0.0,
            ).to(tl.float32)
            ds_scaled = tl.where(pair_valid, p_eff * (dp - delta_m[:, None]), 0.0)

            pid_r = tl.program_id(0)
            pid_dq_v = pid_r % num_dq
            pid_bh_r = (pid_r // num_dq) // num_m
            b_r = (pid_bh_r // H_Q).to(tl.int64)
            h_kv_r = ((pid_bh_r % H_Q) // GQA_GROUP).to(tl.int64)
            k_base_r = k_ptr + b_r * stride_kb + h_kv_r * stride_kh
            offs_dq = pid_dq_v * STEP_D + tl.arange(0, STEP_D)
            dq_in = offs_dq < D
            offs_dq64 = offs_dq.to(tl.int64)
            k_dq = tl.load(
                k_base_r + offs_n64[:, None] * stride_kt + offs_dq64[None, :] * stride_kd,
                mask=k_v[:, None] & dq_in[None, :],
                other=0.0,
            ).to(tl.float32)
            if USE_CAUSAL_HAAR:
                op_k2 = tl.maximum(offs_n - 1, 0).to(tl.int64)
                kp2 = tl.load(
                    k_base_r + op_k2[:, None] * stride_kt + offs_dq64[None, :] * stride_kd,
                    mask=pv[:, None] & dq_in[None, :],
                    other=0.0,
                ).to(tl.float32)
                k_dq = tl.where(
                    pv[:, None], libdevice.fma_rn(HAAR_W_CUR, k_dq, HAAR_W_PRV * kp2), k_dq
                )
            if USE_QK_RMSNORM:
                k_inv_r = tl.load(
                    k_inv_ptr + b_r * stride_kib + h_kv_r * stride_kih + offs_n64 * stride_kit,
                    mask=k_v,
                    other=0.0,
                ).to(tl.float32)
                k_dq = k_dq * k_inv_r[:, None]
            k_dq_exp = k_dq.to(tl.int32, bitcast=True) & 0x7F800000
            k_dq_fin = k_dq_exp != 0x7F800000
            k_dq_bad_n = tl.max((k_dq_exp == 0x7F800000).to(tl.int32), axis=1) > 0
            hit_bad_k = tl.max(tl.where(pair_valid & k_dq_bad_n[None, :], 1, 0), axis=1) > 0
            dq_acc += tl.dot(ds_scaled, tl.where(k_dq_fin, k_dq, 0.0), input_precision="ieee")
            dq_acc = tl.where(hit_bad_k[:, None], float("nan"), dq_acc)

        pid_e = tl.program_id(0)
        pid_dq_e = pid_e % num_dq
        pid_bh_e = (pid_e // num_dq) // num_m
        b_e = (pid_bh_e // H_Q).to(tl.int64)
        h_q_e = (pid_bh_e % H_Q).to(tl.int64)
        m_in_e = offs_m < T
        offs_dq_e = pid_dq_e * STEP_D + tl.arange(0, STEP_D)
        dq_in_e = offs_dq_e < D
        dq_out = tl.where(q_v[:, None] & dq_in_e[None, :], dq_acc, 0.0)
        tl.store(
            dq_ptr
            + b_e * stride_dqb
            + h_q_e * stride_dqh
            + offs_m64[:, None] * stride_dqt
            + offs_dq_e.to(tl.int64)[None, :] * stride_dqd,
            dq_out,
            mask=m_in_e[:, None] & dq_in_e[None, :],
            eviction_policy="evict_first",
        )

    @triton.jit
    def _flash32_strict_fp32_bwd_dk_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        q_inv_ptr,
        k_inv_ptr,
        mask_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        do_nz_ptr,
        dk_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_qib,
        stride_qih,
        stride_qit,
        stride_kib,
        stride_kih,
        stride_kit,
        stride_mb,
        stride_mt,
        stride_dob,
        stride_doh,
        stride_dot,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_lt,
        stride_deltab,
        stride_deltah,
        stride_deltat,
        stride_nzb,
        stride_nzh,
        stride_nzt,
        stride_dkb,
        stride_dkh,
        stride_dkt,
        stride_dkd,
        T,
        D,
        SM_SCALE,
        SOFTCAP,
        INV_SOFTCAP,
        HAAR_W_CUR,
        HAAR_W_PRV,
        H_KV: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        CAUSAL: tl.constexpr,
        HAS_MASK: tl.constexpr,
        USE_QK_RMSNORM: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        USE_NULL_KEY: tl.constexpr,
        USE_CAUSAL_HAAR: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        STEP_D: tl.constexpr,
    ) -> None:
        num_n = tl.cdiv(T, BLOCK_N)
        num_dk = tl.cdiv(D, STEP_D)
        pid0 = tl.program_id(0)
        pid_rest0 = pid0 // num_dk
        pid_n = pid_rest0 % num_n
        pid_bhkv0 = pid_rest0 // num_n
        b_idx0 = (pid_bhkv0 // H_KV).to(tl.int64)
        h_kv0 = (pid_bhkv0 % H_KV).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_in0 = offs_n < T
        offs_n64 = offs_n.to(tl.int64)
        m_base0 = mask_ptr + b_idx0 * stride_mb
        if HAS_MASK:
            k_v = n_in0 & (tl.load(m_base0 + offs_n64 * stride_mt, mask=n_in0, other=0) != 0)
        else:
            k_v = n_in0
        if USE_CAUSAL_HAAR:
            hp = k_v & (offs_n > 0)
            op_m = tl.where(hp, offs_n - 1, 0)
            if HAS_MASK:
                pv = hp & (tl.load(m_base0 + op_m.to(tl.int64) * stride_mt, mask=hp, other=0) != 0)
            else:
                pv = hp
        else:
            pv = tl.zeros([BLOCK_N], dtype=tl.int1)

        if USE_QK_RMSNORM:
            k_inv_rms = tl.load(
                k_inv_ptr + b_idx0 * stride_kib + h_kv0 * stride_kih + offs_n64 * stride_kit,
                mask=k_v,
                other=0.0,
            ).to(tl.float32)
        else:
            k_inv_rms = tl.full([BLOCK_N], 1.0, dtype=tl.float32)

        dk_acc = tl.zeros([BLOCK_N, STEP_D], dtype=tl.float32)
        lo_m = ((pid_n * BLOCK_N) // BLOCK_M) * BLOCK_M if CAUSAL else 0

        for g in tl.range(0, GQA_GROUP, 1, loop_unroll_factor=1):
            for start_m in tl.range(lo_m, T, BLOCK_M, loop_unroll_factor=1):
                pid_g = tl.program_id(0)
                pid_bhkv_g = (pid_g // num_dk) // num_n
                b_g = (pid_bhkv_g // H_KV).to(tl.int64)
                h_kv_g = (pid_bhkv_g % H_KV).to(tl.int64)
                h_q = ((pid_bhkv_g % H_KV) * GQA_GROUP + g).to(tl.int64)
                m_base = mask_ptr + b_g * stride_mb
                q_base = q_ptr + b_g * stride_qb + h_q * stride_qh
                k_base = k_ptr + b_g * stride_kb + h_kv_g * stride_kh

                offs_m = start_m + tl.arange(0, BLOCK_M)
                m_in = offs_m < T
                offs_m64 = offs_m.to(tl.int64)
                if HAS_MASK:
                    q_v = m_in & (tl.load(m_base + offs_m64 * stride_mt, mask=m_in, other=0) != 0)
                else:
                    q_v = m_in
                q_v = q_v & (
                    tl.load(
                        do_nz_ptr + b_g * stride_nzb + h_q * stride_nzh + offs_m64 * stride_nzt,
                        mask=q_v,
                        other=0,
                    )
                    != 0
                )

                if USE_QK_RMSNORM:
                    q_inv_rms = tl.load(
                        q_inv_ptr + b_g * stride_qib + h_q * stride_qih + offs_m64 * stride_qit,
                        mask=q_v,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    q_inv_rms = tl.full([BLOCK_M], 1.0, dtype=tl.float32)

                s = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
                for d0 in tl.range(0, D, STEP_D, loop_unroll_factor=1):
                    od = d0 + tl.arange(0, STEP_D)
                    di = od[None, :] < D
                    od64 = od.to(tl.int64)
                    kc = tl.load(
                        k_base + offs_n64[:, None] * stride_kt + od64[None, :] * stride_kd,
                        mask=k_v[:, None] & di,
                        other=0.0,
                    ).to(tl.float32)
                    if USE_CAUSAL_HAAR:
                        op_k = tl.maximum(offs_n - 1, 0).to(tl.int64)
                        kp = tl.load(
                            k_base + op_k[:, None] * stride_kt + od64[None, :] * stride_kd,
                            mask=pv[:, None] & di,
                            other=0.0,
                        ).to(tl.float32)
                        kc = tl.where(
                            pv[:, None], libdevice.fma_rn(HAAR_W_CUR, kc, HAAR_W_PRV * kp), kc
                        )
                    if USE_QK_RMSNORM:
                        kc = kc * k_inv_rms[:, None]
                    qc = tl.load(
                        q_base + offs_m64[:, None] * stride_qt + od64[None, :] * stride_qd,
                        mask=q_v[:, None] & di,
                        other=0.0,
                    ).to(tl.float32)
                    if USE_QK_RMSNORM:
                        qc = qc * q_inv_rms[:, None]
                    s += tl.dot(qc, tl.trans(kc), input_precision="ieee")

                lse_m = tl.load(
                    lse_ptr + b_g * stride_lb + h_q * stride_lh + offs_m64 * stride_lt,
                    mask=q_v,
                    other=-float("inf"),
                ).to(tl.float32)
                lse_v = q_v if USE_NULL_KEY else (q_v & (lse_m > -float("inf")))

                s_raw = s * SM_SCALE
                if USE_SOFTCAP:
                    th = _w6_tanh_rn_f32(s_raw * INV_SOFTCAP)
                    s_eff = SOFTCAP * th
                    dcap_scale = (1.0 - th) * (1.0 + th) * SM_SCALE
                else:
                    s_eff = s_raw
                    dcap_scale = SM_SCALE

                pair_valid = lse_v[:, None] & k_v[None, :]
                if CAUSAL:
                    pair_valid = pair_valid & (offs_n[None, :] <= offs_m[:, None])
                p_eff = tl.where(
                    pair_valid,
                    _w6_exp_rn_f32(tl.where(pair_valid, s_eff - lse_m[:, None], -1000.0))
                    * dcap_scale,
                    0.0,
                )

                do_base = do_ptr + b_g * stride_dob + h_q * stride_doh
                v_base = v_ptr + b_g * stride_vb + h_kv_g * stride_vh
                dp = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
                for d0 in tl.range(0, D, STEP_D, loop_unroll_factor=1):
                    od = d0 + tl.arange(0, STEP_D)
                    di = od[None, :] < D
                    od64 = od.to(tl.int64)
                    vc = tl.load(
                        v_base + offs_n64[:, None] * stride_vt + od64[None, :] * stride_vd,
                        mask=k_v[:, None] & di,
                        other=0.0,
                    ).to(tl.float32)
                    if USE_CAUSAL_HAAR:
                        op_v = tl.maximum(offs_n - 1, 0).to(tl.int64)
                        vp = tl.load(
                            v_base + op_v[:, None] * stride_vt + od64[None, :] * stride_vd,
                            mask=pv[:, None] & di,
                            other=0.0,
                        ).to(tl.float32)
                        vc = tl.where(
                            pv[:, None], libdevice.fma_rn(HAAR_W_CUR, vc, HAAR_W_PRV * vp), vc
                        )
                    vc_exp = vc.to(tl.int32, bitcast=True) & 0x7F800000
                    vc_fin = vc_exp != 0x7F800000
                    vc_bad_n = tl.max((vc_exp == 0x7F800000).to(tl.int32), axis=1) > 0
                    do_c = tl.load(
                        do_base + offs_m64[:, None] * stride_dot + od64[None, :] * stride_dod,
                        mask=q_v[:, None] & di,
                        other=0.0,
                    ).to(tl.float32)
                    dp += tl.dot(do_c, tl.trans(tl.where(vc_fin, vc, 0.0)), input_precision="ieee")
                    dp = tl.where(pair_valid & vc_bad_n[None, :], float("nan"), dp)

                delta_m = tl.load(
                    delta_ptr
                    + b_g * stride_deltab
                    + h_q * stride_deltah
                    + offs_m64 * stride_deltat,
                    mask=q_v,
                    other=0.0,
                ).to(tl.float32)
                ds_scaled = tl.where(pair_valid, p_eff * (dp - delta_m[:, None]), 0.0)

                pid_r = tl.program_id(0)
                pid_dk_g = pid_r % num_dk
                pid_bhkv_r = (pid_r // num_dk) // num_n
                b_r = (pid_bhkv_r // H_KV).to(tl.int64)
                h_q_r = ((pid_bhkv_r % H_KV) * GQA_GROUP + g).to(tl.int64)
                q_base_r = q_ptr + b_r * stride_qb + h_q_r * stride_qh
                offs_dk = pid_dk_g * STEP_D + tl.arange(0, STEP_D)
                dk_in = offs_dk < D
                offs_dk64 = offs_dk.to(tl.int64)
                q_dk = tl.load(
                    q_base_r + offs_m64[:, None] * stride_qt + offs_dk64[None, :] * stride_qd,
                    mask=q_v[:, None] & dk_in[None, :],
                    other=0.0,
                ).to(tl.float32)
                if USE_QK_RMSNORM:
                    q_inv_r = tl.load(
                        q_inv_ptr + b_r * stride_qib + h_q_r * stride_qih + offs_m64 * stride_qit,
                        mask=q_v,
                        other=0.0,
                    ).to(tl.float32)
                    q_dk = q_dk * q_inv_r[:, None]
                q_dk_exp = q_dk.to(tl.int32, bitcast=True) & 0x7F800000
                q_dk_fin = q_dk_exp != 0x7F800000
                q_dk_bad_m = tl.max((q_dk_exp == 0x7F800000).to(tl.int32), axis=1) > 0
                hit_bad_q = tl.max(tl.where(pair_valid & q_dk_bad_m[:, None], 1, 0), axis=0) > 0
                dk_acc += tl.dot(
                    tl.trans(ds_scaled), tl.where(q_dk_fin, q_dk, 0.0), input_precision="ieee"
                )
                dk_acc = tl.where(hit_bad_q[:, None], float("nan"), dk_acc)

        pid_e = tl.program_id(0)
        pid_dk_e = pid_e % num_dk
        pid_bhkv_e = (pid_e // num_dk) // num_n
        b_e = (pid_bhkv_e // H_KV).to(tl.int64)
        h_kv_e = (pid_bhkv_e % H_KV).to(tl.int64)
        n_in_e = offs_n < T
        offs_dk_e = pid_dk_e * STEP_D + tl.arange(0, STEP_D)
        dk_in_e = offs_dk_e < D
        dk_out = tl.where(k_v[:, None] & dk_in_e[None, :], dk_acc, 0.0)
        tl.store(
            dk_ptr
            + b_e * stride_dkb
            + h_kv_e * stride_dkh
            + offs_n64[:, None] * stride_dkt
            + offs_dk_e.to(tl.int64)[None, :] * stride_dkd,
            dk_out,
            mask=n_in_e[:, None] & dk_in_e[None, :],
            eviction_policy="evict_first",
        )

    @triton.jit
    def _flash32_strict_fp32_bwd_dv_kernel(
        q_ptr,
        k_ptr,
        q_inv_ptr,
        k_inv_ptr,
        mask_ptr,
        do_ptr,
        lse_ptr,
        do_nz_ptr,
        dv_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_qib,
        stride_qih,
        stride_qit,
        stride_kib,
        stride_kih,
        stride_kit,
        stride_mb,
        stride_mt,
        stride_dob,
        stride_doh,
        stride_dot,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_lt,
        stride_nzb,
        stride_nzh,
        stride_nzt,
        stride_dvb,
        stride_dvh,
        stride_dvt,
        stride_dvd,
        T,
        D,
        SM_SCALE,
        SOFTCAP,
        INV_SOFTCAP,
        HAAR_W_CUR,
        HAAR_W_PRV,
        H_KV: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        CAUSAL: tl.constexpr,
        HAS_MASK: tl.constexpr,
        USE_QK_RMSNORM: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        USE_NULL_KEY: tl.constexpr,
        USE_CAUSAL_HAAR: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        STEP_D: tl.constexpr,
    ) -> None:
        num_n = tl.cdiv(T, BLOCK_N)
        num_dv = tl.cdiv(D, STEP_D)
        pid0 = tl.program_id(0)
        pid_rest0 = pid0 // num_dv
        pid_n = pid_rest0 % num_n
        pid_bhkv0 = pid_rest0 // num_n
        b_idx0 = (pid_bhkv0 // H_KV).to(tl.int64)
        h_kv0 = (pid_bhkv0 % H_KV).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_in0 = offs_n < T
        offs_n64 = offs_n.to(tl.int64)
        m_base0 = mask_ptr + b_idx0 * stride_mb
        if HAS_MASK:
            k_v = n_in0 & (tl.load(m_base0 + offs_n64 * stride_mt, mask=n_in0, other=0) != 0)
        else:
            k_v = n_in0
        if USE_CAUSAL_HAAR:
            hp = k_v & (offs_n > 0)
            op_m = tl.where(hp, offs_n - 1, 0)
            if HAS_MASK:
                pv = hp & (tl.load(m_base0 + op_m.to(tl.int64) * stride_mt, mask=hp, other=0) != 0)
            else:
                pv = hp
        else:
            pv = tl.zeros([BLOCK_N], dtype=tl.int1)

        if USE_QK_RMSNORM:
            k_inv_rms = tl.load(
                k_inv_ptr + b_idx0 * stride_kib + h_kv0 * stride_kih + offs_n64 * stride_kit,
                mask=k_v,
                other=0.0,
            ).to(tl.float32)
        else:
            k_inv_rms = tl.full([BLOCK_N], 1.0, dtype=tl.float32)

        dv_acc = tl.zeros([BLOCK_N, STEP_D], dtype=tl.float32)
        lo_m = ((pid_n * BLOCK_N) // BLOCK_M) * BLOCK_M if CAUSAL else 0

        for g in tl.range(0, GQA_GROUP, 1, loop_unroll_factor=1):
            for start_m in tl.range(lo_m, T, BLOCK_M, loop_unroll_factor=1):
                pid_bhkv_g = (tl.program_id(0) // num_dv) // num_n
                b_g = (pid_bhkv_g // H_KV).to(tl.int64)
                h_kv_g = (pid_bhkv_g % H_KV).to(tl.int64)
                h_q = ((pid_bhkv_g % H_KV) * GQA_GROUP + g).to(tl.int64)
                q_base = q_ptr + b_g * stride_qb + h_q * stride_qh
                k_base = k_ptr + b_g * stride_kb + h_kv_g * stride_kh
                m_base = mask_ptr + b_g * stride_mb

                offs_m = start_m + tl.arange(0, BLOCK_M)
                m_in = offs_m < T
                offs_m64 = offs_m.to(tl.int64)
                if HAS_MASK:
                    q_v = m_in & (tl.load(m_base + offs_m64 * stride_mt, mask=m_in, other=0) != 0)
                else:
                    q_v = m_in
                q_v = q_v & (
                    tl.load(
                        do_nz_ptr + b_g * stride_nzb + h_q * stride_nzh + offs_m64 * stride_nzt,
                        mask=q_v,
                        other=0,
                    )
                    != 0
                )

                if USE_QK_RMSNORM:
                    q_inv_rms = tl.load(
                        q_inv_ptr + b_g * stride_qib + h_q * stride_qih + offs_m64 * stride_qit,
                        mask=q_v,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    q_inv_rms = tl.full([BLOCK_M], 1.0, dtype=tl.float32)

                s = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
                for d0 in tl.range(0, D, STEP_D, loop_unroll_factor=1):
                    od = d0 + tl.arange(0, STEP_D)
                    di = od[None, :] < D
                    od64 = od.to(tl.int64)
                    kc = tl.load(
                        k_base + offs_n64[:, None] * stride_kt + od64[None, :] * stride_kd,
                        mask=k_v[:, None] & di,
                        other=0.0,
                    ).to(tl.float32)
                    if USE_CAUSAL_HAAR:
                        op_k = tl.maximum(offs_n - 1, 0).to(tl.int64)
                        kp = tl.load(
                            k_base + op_k[:, None] * stride_kt + od64[None, :] * stride_kd,
                            mask=pv[:, None] & di,
                            other=0.0,
                        ).to(tl.float32)
                        kc = tl.where(
                            pv[:, None], libdevice.fma_rn(HAAR_W_CUR, kc, HAAR_W_PRV * kp), kc
                        )
                    if USE_QK_RMSNORM:
                        kc = kc * k_inv_rms[:, None]
                    qc = tl.load(
                        q_base + offs_m64[:, None] * stride_qt + od64[None, :] * stride_qd,
                        mask=q_v[:, None] & di,
                        other=0.0,
                    ).to(tl.float32)
                    if USE_QK_RMSNORM:
                        qc = qc * q_inv_rms[:, None]
                    s += tl.dot(qc, tl.trans(kc), input_precision="ieee")

                lse_m = tl.load(
                    lse_ptr + b_g * stride_lb + h_q * stride_lh + offs_m64 * stride_lt,
                    mask=q_v,
                    other=-float("inf"),
                ).to(tl.float32)
                lse_v = q_v if USE_NULL_KEY else (q_v & (lse_m > -float("inf")))
                s = s * SM_SCALE
                if USE_SOFTCAP:
                    s = SOFTCAP * _w6_tanh_rn_f32(s * INV_SOFTCAP)
                pair_valid = lse_v[:, None] & k_v[None, :]
                if CAUSAL:
                    pair_valid = pair_valid & (offs_n[None, :] <= offs_m[:, None])
                p = tl.where(
                    pair_valid,
                    _w6_exp_rn_f32(tl.where(pair_valid, s - lse_m[:, None], -1000.0)),
                    0.0,
                )

                pid_dv_g = tl.program_id(0) % num_dv
                offs_dv = pid_dv_g * STEP_D + tl.arange(0, STEP_D)
                dv_in = offs_dv < D
                do_c = tl.load(
                    do_ptr
                    + b_g * stride_dob
                    + h_q * stride_doh
                    + offs_m64[:, None] * stride_dot
                    + offs_dv.to(tl.int64)[None, :] * stride_dod,
                    mask=q_v[:, None] & dv_in[None, :],
                    other=0.0,
                ).to(tl.float32)
                do_exp = do_c.to(tl.int32, bitcast=True) & 0x7F800000
                do_fin = do_exp != 0x7F800000
                do_bad_m = tl.max((do_exp == 0x7F800000).to(tl.int32), axis=1) > 0
                hit_bad_do = tl.max(tl.where(pair_valid & do_bad_m[:, None], 1, 0), axis=0) > 0
                dv_acc += tl.dot(tl.trans(p), tl.where(do_fin, do_c, 0.0), input_precision="ieee")
                dv_acc = tl.where(hit_bad_do[:, None], float("nan"), dv_acc)

        pid_e = tl.program_id(0)
        pid_dv_e = pid_e % num_dv
        pid_bhkv_e = (pid_e // num_dv) // num_n
        b_e = (pid_bhkv_e // H_KV).to(tl.int64)
        h_kv_e = (pid_bhkv_e % H_KV).to(tl.int64)
        n_in_e = offs_n < T
        offs_dv_e = pid_dv_e * STEP_D + tl.arange(0, STEP_D)
        dv_in_e = offs_dv_e < D
        dv_out = tl.where(k_v[:, None] & dv_in_e[None, :], dv_acc, 0.0)
        tl.store(
            dv_ptr
            + b_e * stride_dvb
            + h_kv_e * stride_dvh
            + offs_n64[:, None] * stride_dvt
            + offs_dv_e.to(tl.int64)[None, :] * stride_dvd,
            dv_out,
            mask=n_in_e[:, None] & dv_in_e[None, :],
            eviction_policy="evict_first",
        )

    # -----------------------------------------------------------------------
    # 1E. Exact Zero-Atomic Compensated QK-RMSNorm VJP Kernel (Reuses inv_rms!)
    # -----------------------------------------------------------------------

    @triton.jit
    def _flash32_qk_rmsnorm_vjp_kernel(
        x_ptr,
        inv_rms_ptr,
        gy_ptr,
        mask_ptr,
        gx_ptr,
        stride_xb,
        stride_xh,
        stride_xt,
        stride_xd,
        stride_ib,
        stride_ih,
        stride_it,
        stride_gyb,
        stride_gyh,
        stride_gyt,
        stride_gyd,
        stride_mb,
        stride_mt,
        stride_gxb,
        stride_gxh,
        stride_gxt,
        stride_gxd,
        T,
        D,
        HAAR_W_CUR,
        HAAR_W_PRV,
        H_DIM: tl.constexpr,
        HAS_MASK: tl.constexpr,
        USE_CAUSAL_HAAR: tl.constexpr,
        BLOCK_T: tl.constexpr,
        STEP_D: tl.constexpr,
    ) -> None:
        num_t = tl.cdiv(T, BLOCK_T)
        pid = tl.program_id(0)
        pid_t = pid % num_t
        pid_bh = pid // num_t
        b_idx = pid_bh // H_DIM
        h_idx = pid_bh % H_DIM

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_in = offs_t < T
        b_i64 = b_idx.to(tl.int64)
        h_i64 = h_idx.to(tl.int64)
        offs_t64 = offs_t.to(tl.int64)
        m_base = mask_ptr + b_i64 * stride_mb
        if HAS_MASK:
            v_t = t_in & (tl.load(m_base + offs_t64 * stride_mt, mask=t_in, other=0) != 0)
        else:
            v_t = t_in
        if USE_CAUSAL_HAAR:
            hp = v_t & (offs_t > 0)
            op_m = tl.where(hp, offs_t - 1, 0)
            if HAS_MASK:
                pv = hp & (tl.load(m_base + op_m.to(tl.int64) * stride_mt, mask=hp, other=0) != 0)
            else:
                pv = hp
        else:
            pv = tl.zeros([BLOCK_T], dtype=tl.int1)

        inv_rms = tl.load(
            inv_rms_ptr + b_i64 * stride_ib + h_i64 * stride_ih + offs_t64 * stride_it,
            mask=v_t,
            other=0.0,
        ).to(tl.float32)

        x_base = x_ptr + b_i64 * stride_xb + h_i64 * stride_xh
        gy_base = gy_ptr + b_i64 * stride_gyb + h_i64 * stride_gyh
        gx_base = gx_ptr + b_i64 * stride_gxb + h_i64 * stride_gxh

        dot_sum = tl.zeros([BLOCK_T], dtype=tl.float32)
        gy_row_nz = tl.zeros([BLOCK_T], dtype=tl.int32)
        for d0 in tl.range(0, D, STEP_D, loop_unroll_factor=1):
            od = d0 + tl.arange(0, STEP_D)
            di = od[None, :] < D
            od64 = od.to(tl.int64)
            xc = tl.load(
                x_base + offs_t64[:, None] * stride_xt + od64[None, :] * stride_xd,
                mask=v_t[:, None] & di,
                other=0.0,
            ).to(tl.float32)
            if USE_CAUSAL_HAAR:
                op_x = tl.maximum(offs_t - 1, 0).to(tl.int64)
                xp = tl.load(
                    x_base + op_x[:, None] * stride_xt + od64[None, :] * stride_xd,
                    mask=pv[:, None] & di,
                    other=0.0,
                ).to(tl.float32)
                xc = tl.where(pv[:, None], libdevice.fma_rn(HAAR_W_CUR, xc, HAAR_W_PRV * xp), xc)
            gyc = tl.load(
                gy_base + offs_t64[:, None] * stride_gyt + od64[None, :] * stride_gyd,
                mask=v_t[:, None] & di,
                other=0.0,
            ).to(tl.float32)
            gy_mag = gyc.to(tl.int32, bitcast=True) & 0x7FFFFFFF
            gy_zero = gy_mag == 0
            gy_row_nz = tl.maximum(
                gy_row_nz, tl.max(tl.where(v_t[:, None] & di & (gy_mag != 0), 1, 0), axis=1)
            )
            dot_sum += tl.sum(tl.where(gy_zero, 0.0, gyc * (xc * inv_rms[:, None])), axis=1)
        dot_mean = libdevice.div_rn(dot_sum, D.to(tl.float32))
        row_act = v_t & (gy_row_nz > 0)

        for d0 in tl.range(0, D, STEP_D, loop_unroll_factor=1):
            od = d0 + tl.arange(0, STEP_D)
            di = od[None, :] < D
            od64 = od.to(tl.int64)
            xc = tl.load(
                x_base + offs_t64[:, None] * stride_xt + od64[None, :] * stride_xd,
                mask=row_act[:, None] & di,
                other=0.0,
            ).to(tl.float32)
            if USE_CAUSAL_HAAR:
                op_x = tl.maximum(offs_t - 1, 0).to(tl.int64)
                xp = tl.load(
                    x_base + op_x[:, None] * stride_xt + od64[None, :] * stride_xd,
                    mask=(pv & row_act)[:, None] & di,
                    other=0.0,
                ).to(tl.float32)
                xc = tl.where(pv[:, None], libdevice.fma_rn(HAAR_W_CUR, xc, HAAR_W_PRV * xp), xc)
            gyc = tl.load(
                gy_base + offs_t64[:, None] * stride_gyt + od64[None, :] * stride_gyd,
                mask=row_act[:, None] & di,
                other=0.0,
            ).to(tl.float32)
            x_hat = xc * inv_rms[:, None]
            gxc = tl.where(
                row_act[:, None] & di,
                (gyc - x_hat * dot_mean[:, None]) * inv_rms[:, None],
                0.0,
            )
            tl.store(
                gx_base + offs_t64[:, None] * stride_gxt + od64[None, :] * stride_gxd,
                gxc,
                mask=t_in[:, None] & di,
                eviction_policy="evict_first",
            )

    # -----------------------------------------------------------------------
    # 1F. Exact Zero-Atomic Causal 2-Tap Haar Adjoint Kernel (O(B H T D))
    # -----------------------------------------------------------------------

    @triton.jit
    def _flash32_causal_haar_adjoint_kernel(
        gt_ptr,
        mask_ptr,
        out_ptr,
        stride_gb,
        stride_gh,
        stride_gt,
        stride_gd,
        stride_mb,
        stride_mt,
        stride_ob,
        stride_oh,
        stride_ot,
        stride_od,
        T,
        D,
        HAAR_W_CUR,
        HAAR_W_PRV,
        H_KV: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_T: tl.constexpr,
        STEP_D: tl.constexpr,
    ) -> None:
        num_t = tl.cdiv(T, BLOCK_T)
        pid = tl.program_id(0)
        pid_t = pid % num_t
        pid_bh = pid // num_t
        b_idx = pid_bh // H_KV
        h_idx = pid_bh % H_KV

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_in = offs_t < T
        b_i64 = b_idx.to(tl.int64)
        h_i64 = h_idx.to(tl.int64)
        offs_t64 = offs_t.to(tl.int64)
        m_base = mask_ptr + b_i64 * stride_mb
        if HAS_MASK:
            cur_v = t_in & (tl.load(m_base + offs_t64 * stride_mt, mask=t_in, other=0) != 0)
            has_prev = (offs_t > 0) & t_in
            offs_prev = tl.where(has_prev, offs_t - 1, 0)
            prev_v = has_prev & (
                tl.load(m_base + offs_prev.to(tl.int64) * stride_mt, mask=has_prev, other=0) != 0
            )
            has_next = (offs_t + 1 < T) & cur_v
            offs_next = tl.where(has_next, offs_t + 1, 0)
            next_v = has_next & (
                tl.load(m_base + offs_next.to(tl.int64) * stride_mt, mask=has_next, other=0) != 0
            )
        else:
            cur_v = t_in
            prev_v = (offs_t > 0) & t_in
            next_v = (offs_t + 1 < T) & t_in
            offs_next = tl.where(next_v, offs_t + 1, 0)

        g_base = gt_ptr + b_i64 * stride_gb + h_i64 * stride_gh
        o_base = out_ptr + b_i64 * stride_ob + h_i64 * stride_oh
        self_w = tl.where(prev_v, HAAR_W_CUR, 1.0)
        offs_next64 = offs_next.to(tl.int64)

        for d0 in tl.range(0, D, STEP_D, loop_unroll_factor=1):
            od = d0 + tl.arange(0, STEP_D)
            di = od[None, :] < D
            od64 = od.to(tl.int64)
            g_cur = tl.load(
                g_base + offs_t64[:, None] * stride_gt + od64[None, :] * stride_gd,
                mask=cur_v[:, None] & di,
                other=0.0,
            ).to(tl.float32)
            g_nxt = tl.load(
                g_base + offs_next64[:, None] * stride_gt + od64[None, :] * stride_gd,
                mask=next_v[:, None] & di,
                other=0.0,
            ).to(tl.float32)
            res = tl.where(
                cur_v[:, None] & di,
                libdevice.fma_rn(self_w[:, None], g_cur, HAAR_W_PRV * g_nxt),
                0.0,
            )
            tl.store(
                o_base + offs_t64[:, None] * stride_ot + od64[None, :] * stride_od,
                res,
                mask=t_in[:, None] & di,
                eviction_policy="evict_first",
            )


# ---------------------------------------------------------------------------
# 1G. Exact Strict-FP32/FP64 PyTorch Reference & Fallback Implementations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FlashAttention32x32Config6:
    """Configuration for 32x32-retiled strict-FP32 Blackwell FlashAttention."""

    scale: float | None = None
    causal: bool = True
    use_qk_rmsnorm: bool = True
    qk_norm_eps: float = 1e-6
    softcap: float | None = 30.0
    use_null_key: bool = True
    use_causal_haar: bool = False
    haar_detail_shrink: float = 0.50
    backend: Literal["auto", "triton", "torch"] = "auto"
    enabled: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.scale is not None:
            _require_float_6(self.scale, "scale", strictly_positive=True)
        _require_bool_6(self.causal, "causal")
        _require_bool_6(self.use_qk_rmsnorm, "use_qk_rmsnorm")
        _require_float_6(self.qk_norm_eps, "qk_norm_eps", strictly_positive=True, max_val=1.0)
        if self.softcap is not None:
            _require_float_6(self.softcap, "softcap", strictly_positive=True, max_val=1e4)
        _require_bool_6(self.use_null_key, "use_null_key")
        _require_bool_6(self.use_causal_haar, "use_causal_haar")
        _require_float_6(self.haar_detail_shrink, "haar_detail_shrink", min_val=0.0, max_val=1.0)
        if self.backend not in ("auto", "triton", "torch"):
            raise ValueError(f"backend must be 'auto', 'triton', or 'torch', got {self.backend!r}")
        _require_bool_6(self.enabled, "enabled")


def _compensated_qk_rmsnorm_torch_6(x: Tensor, *, eps: float) -> Tensor:
    """Overflow/underflow-safe compensated QK-RMSNorm in `x.dtype` (`0` host syncs).

    Detaching the positive rescaling factor `r = max(max|x|, sqrt(eps))` preserves the exact
    mathematical output and exact analytical derivative (since `d(u/sigma)/dr == 0` identically)
    while removing the non-differentiable `abs(0)` / tied-`amax` subgradient kinks.
    """
    sqrt_eps = math.sqrt(float(eps))
    sqrt_eps_t = x.new_full((), sqrt_eps)
    r = torch.maximum(x.detach().abs().amax(dim=-1, keepdim=True), sqrt_eps_t)
    u = x / r
    e = sqrt_eps_t / r
    mean_u2 = (u * u).mean(dim=-1, keepdim=True)
    sigma = torch.sqrt(mean_u2 + e * e)
    return u / sigma


def _causal_haar_denoise_torch_6(
    u: Tensor,
    *,
    haar_detail_shrink: float,
    valid_mask: Tensor | None,
) -> Tensor:
    """Strictly causal 2-tap Haar wavelet filter on `[B, H, T, D]` (`0-ULP` future-invariant)."""
    bsz, _heads, t_len, _dim = (
        int(u.shape[0]),
        int(u.shape[1]),
        int(u.shape[2]),
        int(u.shape[3]),
    )
    if t_len == 0:
        return u.clone()
    w_cur = 0.5 * (1.0 + float(haar_detail_shrink))
    w_prv = 0.5 * (1.0 - float(haar_detail_shrink))
    if valid_mask is not None:
        vm = valid_mask[:, None, :, None]
        u_clean = torch.where(vm, u, torch.zeros_like(u))
    else:
        vm = None
        u_clean = u

    if t_len == 1:
        return u_clean.clone()

    u_prev_raw = torch.cat([u_clean[:, :, :1, :], u_clean[:, :, :-1, :]], dim=2)
    if vm is not None:
        vm_prev = torch.cat(
            [torch.zeros((bsz, 1, 1, 1), device=u.device, dtype=torch.bool), vm[:, :, :-1, :]],
            dim=2,
        )
        u_prev = torch.where(vm_prev, u_prev_raw, u_clean)
        u_tilde = w_cur * u_clean + w_prv * u_prev
        return torch.where(vm, u_tilde, torch.zeros_like(u_tilde))
    return w_cur * u_clean + w_prv * u_prev_raw


def _validate_flash32_inputs_6(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    valid_mask: Tensor | None,
    scale: float | None,
    causal: bool,
    use_qk_rmsnorm: bool,
    qk_norm_eps: float,
    softcap: float | None,
    use_null_key: bool,
    use_causal_haar: bool,
    haar_detail_shrink: float,
    backend: str,
    enabled: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None, float, int]:
    qt = _require_strict_fp_tensor_6(q, "q", ndim=4, allow_fp64=True)
    kt = _require_strict_fp_tensor_6(k, "k", ndim=4, allow_fp64=True)
    vt = _require_strict_fp_tensor_6(v, "v", ndim=4, allow_fp64=True)
    if not (qt.dtype == kt.dtype == vt.dtype):
        raise Wave6PrecisionError(
            f"q/k/v must share exact IEEE FP32/FP64 dtype, got {qt.dtype}, {kt.dtype}, {vt.dtype}"
        )
    if not (qt.device == kt.device == vt.device):
        raise ValueError(
            f"q/k/v must reside on the same device, got {qt.device}, {kt.device}, {vt.device}"
        )
    bq, hq, tq, dq = (int(qt.shape[0]), int(qt.shape[1]), int(qt.shape[2]), int(qt.shape[3]))
    bk, hkv, tk, dk = (int(kt.shape[0]), int(kt.shape[1]), int(kt.shape[2]), int(kt.shape[3]))
    bv, hv, tv, dv = (int(vt.shape[0]), int(vt.shape[1]), int(vt.shape[2]), int(vt.shape[3]))
    if not (bq == bk == bv and tq == tk == tv and dq == dk == dv and hkv == hv):
        raise ValueError(
            f"Incompatible q/k/v shapes: q={tuple(qt.shape)}, "
            f"k={tuple(kt.shape)}, v={tuple(vt.shape)}"
        )
    if hq < 1 or hkv < 1 or hq % hkv != 0:
        raise ValueError(f"H_q={hq} must be a positive multiple of H_kv={hkv}")
    if dq < 1:
        raise ValueError(f"head_dim must be >= 1, got {dq}")

    _require_bool_6(causal, "causal")
    _require_bool_6(use_qk_rmsnorm, "use_qk_rmsnorm")
    _require_float_6(qk_norm_eps, "qk_norm_eps", strictly_positive=True, max_val=1.0)
    if softcap is not None:
        _require_float_6(softcap, "softcap", strictly_positive=True, max_val=1e4)
    _require_bool_6(use_null_key, "use_null_key")
    _require_bool_6(use_causal_haar, "use_causal_haar")
    _require_float_6(haar_detail_shrink, "haar_detail_shrink", min_val=0.0, max_val=1.0)
    if backend not in ("auto", "triton", "torch"):
        raise ValueError(f"backend must be 'auto', 'triton', or 'torch', got {backend!r}")
    _require_bool_6(enabled, "enabled")

    vm: Tensor | None = None
    if valid_mask is not None:
        vm = _require_bool_mask_6(valid_mask, "valid_mask", (bq, tq), device=qt.device)

    eff_scale = (
        1.0 / math.sqrt(float(dq))
        if scale is None
        else _require_float_6(scale, "scale", strictly_positive=True)
    )
    return qt, kt, vt, vm, eff_scale, hq // hkv


def _flash32_torch_exact_core_6(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    valid_mask: Tensor | None,
    sm_scale: float,
    causal: bool,
    use_qk_rmsnorm: bool,
    qk_norm_eps: float,
    softcap: float | None,
    use_null_key: bool,
    use_causal_haar: bool,
    haar_detail_shrink: float,
) -> tuple[Tensor, Tensor]:
    """Exact differentiable strict-FP32/FP64 FlashAttention core (`0` host syncs)."""
    bsz, h_q, t_len, d_head = (
        int(q.shape[0]),
        int(q.shape[1]),
        int(q.shape[2]),
        int(q.shape[3]),
    )
    h_kv = int(k.shape[1])
    gqa_group = h_q // h_kv

    if bsz == 0 or t_len == 0:
        anchor = q.sum() * 0.0 + k.sum() * 0.0 + v.sum() * 0.0
        out_empty = torch.zeros((bsz, h_q, t_len, d_head), dtype=q.dtype, device=q.device) + anchor
        lse_empty = torch.zeros((bsz, h_q, t_len), dtype=q.dtype, device=q.device)
        return out_empty, lse_empty

    if valid_mask is not None:
        qm = valid_mask[:, None, :, None]
        q_in = torch.where(qm, q, torch.zeros_like(q))
        k_in = torch.where(qm, k, torch.zeros_like(k))
        v_in = torch.where(qm, v, torch.zeros_like(v))
    else:
        qm = None
        q_in = q
        k_in = k
        v_in = v

    # Track per-token finiteness BEFORE Haar/RMSNorm/GEMM so unmasked future NaN/Inf
    # cannot poison past tokens via `0.0 * NaN = NaN` in forward or `MatmulBackward0`.
    q_fin = torch.isfinite(q_in).all(dim=-1)
    k_fin = torch.isfinite(k_in).all(dim=-1)
    v_fin = torch.isfinite(v_in).all(dim=-1)
    if use_causal_haar and t_len > 1:
        if valid_mask is not None:
            vm_prev = torch.cat(
                [
                    torch.zeros((bsz, 1, 1), device=q.device, dtype=torch.bool),
                    valid_mask[:, None, :-1],
                ],
                dim=2,
            )
            has_prev = valid_mask[:, None, :] & vm_prev
        else:
            has_prev = torch.cat(
                [
                    torch.zeros((bsz, 1, 1), device=q.device, dtype=torch.bool),
                    torch.ones((bsz, 1, t_len - 1), device=q.device, dtype=torch.bool),
                ],
                dim=2,
            )
        k_prev_fin = torch.cat(
            [torch.ones((bsz, h_kv, 1), device=q.device, dtype=torch.bool), k_fin[:, :, :-1]],
            dim=2,
        )
        v_prev_fin = torch.cat(
            [torch.ones((bsz, h_kv, 1), device=q.device, dtype=torch.bool), v_fin[:, :, :-1]],
            dim=2,
        )
        k_fin = k_fin & (~has_prev | k_prev_fin)
        v_fin = v_fin & (~has_prev | v_prev_fin)

    q_work = torch.where(torch.isfinite(q_in), q_in, torch.zeros_like(q_in))
    k_work = torch.where(torch.isfinite(k_in), k_in, torch.zeros_like(k_in))
    v_work = torch.where(torch.isfinite(v_in), v_in, torch.zeros_like(v_in))

    if use_causal_haar:
        k_work = _causal_haar_denoise_torch_6(
            k_work, haar_detail_shrink=haar_detail_shrink, valid_mask=valid_mask
        )
        v_work = _causal_haar_denoise_torch_6(
            v_work, haar_detail_shrink=haar_detail_shrink, valid_mask=valid_mask
        )

    if use_qk_rmsnorm:
        q_work = _compensated_qk_rmsnorm_torch_6(q_work, eps=qk_norm_eps)
        k_work = _compensated_qk_rmsnorm_torch_6(k_work, eps=qk_norm_eps)
        if qm is not None:
            q_work = torch.where(qm, q_work, torch.zeros_like(q_work))
            k_work = torch.where(qm, k_work, torch.zeros_like(k_work))

    if gqa_group > 1:
        k_exp = k_work.repeat_interleave(gqa_group, dim=1)
        v_exp = v_work.repeat_interleave(gqa_group, dim=1)
        k_fin_h = k_fin.repeat_interleave(gqa_group, dim=1)
        v_fin_h = v_fin.repeat_interleave(gqa_group, dim=1)
    else:
        k_exp = k_work
        v_exp = v_work
        k_fin_h = k_fin
        v_fin_h = v_fin

    scores = torch.matmul(q_work, k_exp.transpose(-2, -1)) * sm_scale
    if softcap is not None:
        cap = float(softcap)
        scores = cap * torch.tanh(scores / cap)

    idx = torch.arange(t_len, device=q.device)
    if causal:
        pair_valid = (idx[None, :] <= idx[:, None])[None, None, :, :].expand(bsz, 1, t_len, t_len)
    else:
        pair_valid = torch.ones((bsz, 1, t_len, t_len), dtype=torch.bool, device=q.device)
    if valid_mask is not None:
        pair_valid = pair_valid & valid_mask[:, None, :, None] & valid_mask[:, None, None, :]

    q_bad = (~q_fin) & (valid_mask[:, None, :] if valid_mask is not None else True)
    k_hit_bad = (pair_valid & (~k_fin_h)[:, :, None, :]).any(dim=-1)
    v_hit_bad = (pair_valid & (~v_fin_h)[:, :, None, :]).any(dim=-1)
    lse_bad = q_bad | k_hit_bad
    out_bad = lse_bad | v_hit_bad

    neg_inf = q.new_full((), float("-inf"))
    nan_val = q.new_full((), float("nan"))
    scores_masked = torch.where(pair_valid, scores, neg_inf)

    if use_null_key:
        zero_col = torch.zeros((bsz, h_q, t_len, 1), dtype=q.dtype, device=q.device)
        aug = torch.cat([scores_masked, zero_col], dim=-1)
        lse_full = torch.logsumexp(aug, dim=-1)
        probs = torch.where(
            pair_valid,
            torch.exp(
                torch.where(
                    pair_valid,
                    scores - lse_full.unsqueeze(-1),
                    torch.full_like(scores, -1000.0),
                )
            ),
            torch.zeros_like(scores),
        )
        out = torch.matmul(probs, v_exp)
        if valid_mask is not None:
            out = torch.where(valid_mask[:, None, :, None], out, torch.zeros_like(out))
            lse = torch.where(valid_mask[:, None, :], lse_full, torch.zeros_like(lse_full))
        else:
            lse = lse_full
        out = torch.where(out_bad.unsqueeze(-1), nan_val, out)
        lse = torch.where(lse_bad, nan_val, lse)
        return out, lse.detach()

    has_any = pair_valid.any(dim=-1)
    row_max = scores_masked.amax(dim=-1)
    safe_max = torch.where(has_any, row_max, torch.zeros_like(row_max))
    exp_s = torch.where(
        pair_valid,
        torch.exp(
            torch.where(
                pair_valid,
                scores - safe_max.unsqueeze(-1),
                torch.full_like(scores, -1000.0),
            )
        ),
        torch.zeros_like(scores),
    )
    denom = exp_s.sum(dim=-1)
    safe_denom = torch.where(has_any, denom, torch.ones_like(denom))
    probs = torch.where(
        has_any.unsqueeze(-1), exp_s / safe_denom.unsqueeze(-1), torch.zeros_like(exp_s)
    )
    out = torch.matmul(probs, v_exp)
    lse = torch.where(has_any, safe_max + torch.log(safe_denom), neg_inf)
    if valid_mask is not None:
        out = torch.where(valid_mask[:, None, :, None], out, torch.zeros_like(out))
        lse = torch.where(valid_mask[:, None, :], lse, neg_inf)
    out = torch.where(out_bad.unsqueeze(-1), nan_val, out)
    lse = torch.where(lse_bad, nan_val, lse)
    return out, lse.detach()


def reference_flash_attn_32x32_fp64(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    valid_mask: Tensor | None = None,
    scale: float | None = None,
    causal: bool = True,
    use_qk_rmsnorm: bool = True,
    qk_norm_eps: float = 1e-6,
    softcap: float | None = 30.0,
    use_null_key: bool = True,
    use_causal_haar: bool = False,
    haar_detail_shrink: float = 0.50,
    return_lse: bool = False,
    enabled: bool = True,
) -> Tensor | tuple[Tensor, Tensor]:
    """Independent FP64 explicit attention oracle matching all Wave-6 Flash32 features."""
    qt, kt, vt, vm, eff_scale, gqa_group = _validate_flash32_inputs_6(
        q,
        k,
        v,
        valid_mask=valid_mask,
        scale=scale,
        causal=causal,
        use_qk_rmsnorm=use_qk_rmsnorm,
        qk_norm_eps=qk_norm_eps,
        softcap=softcap,
        use_null_key=use_null_key,
        use_causal_haar=use_causal_haar,
        haar_detail_shrink=haar_detail_shrink,
        backend="torch",
        enabled=enabled,
    )
    _require_bool_6(return_lse, "return_lse")
    with torch.amp.autocast(device_type=_autocast_device_type_6(qt), enabled=False):
        if not enabled:
            v_pass = vt if gqa_group == 1 else vt.repeat_interleave(gqa_group, dim=1)
            v_64 = v_pass.to(dtype=torch.float64)
            if return_lse:
                return v_64, torch.zeros(
                    (qt.shape[0], qt.shape[1], qt.shape[2]),
                    dtype=torch.float64,
                    device=qt.device,
                )
            return v_64
        out, lse = _flash32_torch_exact_core_6(
            qt.to(dtype=torch.float64),
            kt.to(dtype=torch.float64),
            vt.to(dtype=torch.float64),
            valid_mask=vm,
            sm_scale=eff_scale,
            causal=causal,
            use_qk_rmsnorm=use_qk_rmsnorm,
            qk_norm_eps=qk_norm_eps,
            softcap=softcap,
            use_null_key=use_null_key,
            use_causal_haar=use_causal_haar,
            haar_detail_shrink=haar_detail_shrink,
        )
        return (out, lse) if return_lse else out


def _ensure_positive_strides_6(t: Tensor) -> Tensor:
    for st in t.stride():
        if st < 0:
            return t.contiguous()
    return t


class _FusedFlashAttn32x32TorchFn6(torch.autograd.Function):
    """Exact strict-FP32/FP64 PyTorch autograd wrapper immune to ambient autocast in fwd & bwd."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        valid_mask: Tensor | None,
        sm_scale: float,
        causal: bool,
        use_qk_rmsnorm: bool,
        qk_norm_eps: float,
        softcap: float | None,
        use_null_key: bool,
        use_causal_haar: bool,
        haar_detail_shrink: float,
    ) -> tuple[Tensor, Tensor]:
        dev_type = _autocast_device_type_6(q)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            out, lse = _flash32_torch_exact_core_6(
                q.detach(),
                k.detach(),
                v.detach(),
                valid_mask=valid_mask,
                sm_scale=float(sm_scale),
                causal=bool(causal),
                use_qk_rmsnorm=bool(use_qk_rmsnorm),
                qk_norm_eps=float(qk_norm_eps),
                softcap=softcap,
                use_null_key=bool(use_null_key),
                use_causal_haar=bool(use_causal_haar),
                haar_detail_shrink=float(haar_detail_shrink),
            )
        if valid_mask is not None:
            ctx.save_for_backward(q, k, v, valid_mask)
            ctx.has_mask = True
        else:
            ctx.save_for_backward(q, k, v)
            ctx.has_mask = False
        ctx.sm_scale = float(sm_scale)
        ctx.causal = bool(causal)
        ctx.use_qk_rmsnorm = bool(use_qk_rmsnorm)
        ctx.qk_norm_eps = float(qk_norm_eps)
        ctx.softcap = softcap
        ctx.use_null_key = bool(use_null_key)
        ctx.use_causal_haar = bool(use_causal_haar)
        ctx.haar_detail_shrink = float(haar_detail_shrink)
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_out: Tensor | None, grad_lse: Tensor | None
    ) -> tuple[Any, ...]:
        del grad_lse
        if grad_out is None:
            return (None,) * 12
        if ctx.has_mask:
            q, k, v, vm = ctx.saved_tensors
        else:
            q, k, v = ctx.saved_tensors
            vm = None
        grad_out_fp = _require_strict_fp_tensor_6(grad_out, "grad_out", ndim=4, allow_fp64=True)
        need_q, need_k, need_v = (
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
        )
        if not (need_q or need_k or need_v):
            return (None,) * 12

        dev_type = _autocast_device_type_6(q)
        with torch.amp.autocast(device_type=dev_type, enabled=False), torch.enable_grad():
            q_d = q.detach().requires_grad_(need_q)
            k_d = k.detach().requires_grad_(need_k)
            v_d = v.detach().requires_grad_(need_v)
            out_re, _ = _flash32_torch_exact_core_6(
                q_d,
                k_d,
                v_d,
                valid_mask=vm,
                sm_scale=ctx.sm_scale,
                causal=ctx.causal,
                use_qk_rmsnorm=ctx.use_qk_rmsnorm,
                qk_norm_eps=ctx.qk_norm_eps,
                softcap=ctx.softcap,
                use_null_key=ctx.use_null_key,
                use_causal_haar=ctx.use_causal_haar,
                haar_detail_shrink=ctx.haar_detail_shrink,
            )
            req_list: list[Tensor] = []
            if need_q:
                req_list.append(q_d)
            if need_k:
                req_list.append(k_d)
            if need_v:
                req_list.append(v_d)
            grads = torch.autograd.grad(
                out_re,
                req_list,
                grad_outputs=grad_out_fp.to(dtype=out_re.dtype),
                allow_unused=True,
            )
        gi = 0
        gq = grads[gi] if need_q else None
        if need_q:
            gi += 1
        gk = grads[gi] if need_k else None
        if need_k:
            gi += 1
        gv = grads[gi] if need_v else None
        return gq, gk, gv, None, None, None, None, None, None, None, None, None


class _FusedFlashAttn32x32TritonFn6(torch.autograd.Function):
    """Differentiable 32x32 strict-FP32 Triton FlashAttention autograd wrapper (`0` atomics)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        valid_mask: Tensor | None,
        sm_scale: float,
        causal: bool,
        use_qk_rmsnorm: bool,
        qk_norm_eps: float,
        softcap: float | None,
        use_null_key: bool,
        use_causal_haar: bool,
        haar_detail_shrink: float,
    ) -> tuple[Tensor, Tensor]:
        assert_strict_ieee_fp32_runtime_6(q.device)
        q_w = _ensure_positive_strides_6(q)
        k_w = _ensure_positive_strides_6(k)
        v_w = _ensure_positive_strides_6(v)
        bsz, h_q, t_len, d_head = (
            int(q_w.shape[0]),
            int(q_w.shape[1]),
            int(q_w.shape[2]),
            int(q_w.shape[3]),
        )
        h_kv = int(k_w.shape[1])
        gqa_group = h_q // h_kv
        out = torch.empty((bsz, h_q, t_len, d_head), dtype=torch.float32, device=q_w.device)
        lse = torch.empty((bsz, h_q, t_len), dtype=torch.float32, device=q_w.device)

        has_mask = valid_mask is not None
        if valid_mask is not None:
            m_u8 = valid_mask.to(dtype=torch.uint8).contiguous()
            stride_mb, stride_mt = int(m_u8.stride(0)), int(m_u8.stride(1))
        else:
            m_u8 = torch.empty((1, 1), dtype=torch.uint8, device=q_w.device)
            stride_mb, stride_mt = 0, 0

        step_d = FLASH32_STEP_D_6
        num_dv = (d_head + step_d - 1) // step_d
        num_m = (t_len + FLASH32_BLOCK_M_6 - 1) // FLASH32_BLOCK_M_6
        num_n = (t_len + FLASH32_BLOCK_N_6 - 1) // FLASH32_BLOCK_N_6
        w_cur = 0.5 * (1.0 + float(haar_detail_shrink))
        w_prv = 0.5 * (1.0 - float(haar_detail_shrink))

        with torch.amp.autocast(device_type="cuda", enabled=False):
            if use_qk_rmsnorm:
                q_inv = torch.empty((bsz, h_q, t_len), dtype=torch.float32, device=q_w.device)
                k_inv = torch.empty((bsz, h_kv, t_len), dtype=torch.float32, device=q_w.device)
                _flash32_qk_rmsnorm_inv_rms_kernel[(num_m * bsz * h_q,)](
                    q_w,
                    m_u8,
                    q_inv,
                    int(q_w.stride(0)),
                    int(q_w.stride(1)),
                    int(q_w.stride(2)),
                    int(q_w.stride(3)),
                    stride_mb,
                    stride_mt,
                    int(q_inv.stride(0)),
                    int(q_inv.stride(1)),
                    int(q_inv.stride(2)),
                    t_len,
                    d_head,
                    float(qk_norm_eps),
                    w_cur,
                    w_prv,
                    H_DIM=h_q,
                    HAS_MASK=has_mask,
                    USE_CAUSAL_HAAR=False,
                    BLOCK_T=FLASH32_BLOCK_M_6,
                    STEP_D=step_d,
                    num_warps=4,
                    num_stages=1,
                    maxnreg=SM120_MAX_REGS_PER_THREAD_TARGET_6,
                    enable_reflect_ftz=False,
                )
                _flash32_qk_rmsnorm_inv_rms_kernel[(num_n * bsz * h_kv,)](
                    k_w,
                    m_u8,
                    k_inv,
                    int(k_w.stride(0)),
                    int(k_w.stride(1)),
                    int(k_w.stride(2)),
                    int(k_w.stride(3)),
                    stride_mb,
                    stride_mt,
                    int(k_inv.stride(0)),
                    int(k_inv.stride(1)),
                    int(k_inv.stride(2)),
                    t_len,
                    d_head,
                    float(qk_norm_eps),
                    w_cur,
                    w_prv,
                    H_DIM=h_kv,
                    HAS_MASK=has_mask,
                    USE_CAUSAL_HAAR=use_causal_haar,
                    BLOCK_T=FLASH32_BLOCK_N_6,
                    STEP_D=step_d,
                    num_warps=4,
                    num_stages=1,
                    maxnreg=SM120_MAX_REGS_PER_THREAD_TARGET_6,
                    enable_reflect_ftz=False,
                )
            else:
                q_inv = torch.empty((1, 1, 1), dtype=torch.float32, device=q_w.device)
                k_inv = torch.empty((1, 1, 1), dtype=torch.float32, device=q_w.device)

            _flash32_strict_fp32_fwd_kernel[(num_dv * num_m * bsz * h_q,)](
                q_w,
                k_w,
                v_w,
                q_inv,
                k_inv,
                m_u8,
                out,
                lse,
                int(q_w.stride(0)),
                int(q_w.stride(1)),
                int(q_w.stride(2)),
                int(q_w.stride(3)),
                int(k_w.stride(0)),
                int(k_w.stride(1)),
                int(k_w.stride(2)),
                int(k_w.stride(3)),
                int(v_w.stride(0)),
                int(v_w.stride(1)),
                int(v_w.stride(2)),
                int(v_w.stride(3)),
                int(q_inv.stride(0)) if use_qk_rmsnorm else 0,
                int(q_inv.stride(1)) if use_qk_rmsnorm else 0,
                int(q_inv.stride(2)) if use_qk_rmsnorm else 0,
                int(k_inv.stride(0)) if use_qk_rmsnorm else 0,
                int(k_inv.stride(1)) if use_qk_rmsnorm else 0,
                int(k_inv.stride(2)) if use_qk_rmsnorm else 0,
                stride_mb,
                stride_mt,
                int(out.stride(0)),
                int(out.stride(1)),
                int(out.stride(2)),
                int(out.stride(3)),
                int(lse.stride(0)),
                int(lse.stride(1)),
                int(lse.stride(2)),
                t_len,
                d_head,
                float(sm_scale),
                float(softcap) if softcap is not None else 0.0,
                (1.0 / float(softcap)) if softcap is not None else 0.0,
                w_cur,
                w_prv,
                H_Q=h_q,
                GQA_GROUP=gqa_group,
                CAUSAL=causal,
                HAS_MASK=has_mask,
                USE_QK_RMSNORM=use_qk_rmsnorm,
                USE_SOFTCAP=(softcap is not None),
                USE_NULL_KEY=use_null_key,
                USE_CAUSAL_HAAR=use_causal_haar,
                BLOCK_M=FLASH32_BLOCK_M_6,
                BLOCK_N=FLASH32_BLOCK_N_6,
                STEP_D=step_d,
                num_warps=16,
                num_stages=1,
                maxnreg=SM120_MAX_REGS_PER_THREAD_TARGET_6,
                enable_reflect_ftz=False,
            )

        ctx.save_for_backward(q_w, k_w, v_w, q_inv, k_inv, out, lse, m_u8)
        ctx.has_mask = has_mask
        ctx.sm_scale = float(sm_scale)
        ctx.causal = causal
        ctx.use_qk_rmsnorm = use_qk_rmsnorm
        ctx.softcap = softcap
        ctx.use_null_key = use_null_key
        ctx.use_causal_haar = use_causal_haar
        ctx.haar_detail_shrink = float(haar_detail_shrink)
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_out: Tensor | None, grad_lse: Tensor | None
    ) -> tuple[Any, ...]:
        del grad_lse
        if grad_out is None:
            return (None,) * 12
        q_w, k_w, v_w, q_inv, k_inv, out, lse, m_u8 = ctx.saved_tensors
        assert_strict_ieee_fp32_runtime_6(q_w.device)
        do_w = _ensure_positive_strides_6(
            _require_strict_fp_tensor_6(grad_out, "grad_out", ndim=4, allow_fp64=False)
        )
        bsz, h_q, t_len, d_head = (
            int(q_w.shape[0]),
            int(q_w.shape[1]),
            int(q_w.shape[2]),
            int(q_w.shape[3]),
        )
        h_kv = int(k_w.shape[1])
        gqa_group = h_q // h_kv
        step_d = FLASH32_STEP_D_6
        has_mask = bool(ctx.has_mask)
        use_qkn = bool(ctx.use_qk_rmsnorm)
        stride_mb = int(m_u8.stride(0)) if has_mask else 0
        stride_mt = int(m_u8.stride(1)) if has_mask else 0
        sqib = int(q_inv.stride(0)) if use_qkn else 0
        sqih = int(q_inv.stride(1)) if use_qkn else 0
        sqit = int(q_inv.stride(2)) if use_qkn else 0
        skib = int(k_inv.stride(0)) if use_qkn else 0
        skih = int(k_inv.stride(1)) if use_qkn else 0
        skit = int(k_inv.stride(2)) if use_qkn else 0

        delta = torch.empty((bsz, h_q, t_len), dtype=torch.float32, device=q_w.device)
        do_nz = torch.empty((bsz, h_q, t_len), dtype=torch.uint8, device=q_w.device)
        dq_hat = torch.empty_like(q_w)
        dk_hat = torch.empty_like(k_w)
        dv_tilde = torch.empty_like(v_w)

        num_d = (d_head + step_d - 1) // step_d
        num_m = (t_len + FLASH32_BLOCK_M_6 - 1) // FLASH32_BLOCK_M_6
        num_n = (t_len + FLASH32_BLOCK_N_6 - 1) // FLASH32_BLOCK_N_6
        w_cur = 0.5 * (1.0 + float(ctx.haar_detail_shrink))
        w_prv = 0.5 * (1.0 - float(ctx.haar_detail_shrink))

        with torch.amp.autocast(device_type="cuda", enabled=False):
            _flash32_bwd_delta_efdd_kernel[(num_m * bsz * h_q,)](
                out,
                do_w,
                delta,
                do_nz,
                int(out.stride(0)),
                int(out.stride(1)),
                int(out.stride(2)),
                int(out.stride(3)),
                int(do_w.stride(0)),
                int(do_w.stride(1)),
                int(do_w.stride(2)),
                int(do_w.stride(3)),
                int(delta.stride(0)),
                int(delta.stride(1)),
                int(delta.stride(2)),
                int(do_nz.stride(0)),
                int(do_nz.stride(1)),
                int(do_nz.stride(2)),
                t_len,
                d_head,
                H_Q=h_q,
                BLOCK_M=FLASH32_BLOCK_M_6,
                STEP_D=step_d,
                num_warps=4,
                num_stages=1,
                maxnreg=SM120_MAX_REGS_PER_THREAD_TARGET_6,
                enable_reflect_ftz=False,
            )

            _flash32_strict_fp32_bwd_dq_kernel[(num_d * num_m * bsz * h_q,)](
                q_w,
                k_w,
                v_w,
                q_inv,
                k_inv,
                m_u8,
                do_w,
                lse,
                delta,
                do_nz,
                dq_hat,
                int(q_w.stride(0)),
                int(q_w.stride(1)),
                int(q_w.stride(2)),
                int(q_w.stride(3)),
                int(k_w.stride(0)),
                int(k_w.stride(1)),
                int(k_w.stride(2)),
                int(k_w.stride(3)),
                int(v_w.stride(0)),
                int(v_w.stride(1)),
                int(v_w.stride(2)),
                int(v_w.stride(3)),
                sqib,
                sqih,
                sqit,
                skib,
                skih,
                skit,
                stride_mb,
                stride_mt,
                int(do_w.stride(0)),
                int(do_w.stride(1)),
                int(do_w.stride(2)),
                int(do_w.stride(3)),
                int(lse.stride(0)),
                int(lse.stride(1)),
                int(lse.stride(2)),
                int(delta.stride(0)),
                int(delta.stride(1)),
                int(delta.stride(2)),
                int(do_nz.stride(0)),
                int(do_nz.stride(1)),
                int(do_nz.stride(2)),
                int(dq_hat.stride(0)),
                int(dq_hat.stride(1)),
                int(dq_hat.stride(2)),
                int(dq_hat.stride(3)),
                t_len,
                d_head,
                ctx.sm_scale,
                float(ctx.softcap) if ctx.softcap is not None else 0.0,
                (1.0 / float(ctx.softcap)) if ctx.softcap is not None else 0.0,
                w_cur,
                w_prv,
                H_Q=h_q,
                GQA_GROUP=gqa_group,
                CAUSAL=ctx.causal,
                HAS_MASK=has_mask,
                USE_QK_RMSNORM=use_qkn,
                USE_SOFTCAP=(ctx.softcap is not None),
                USE_NULL_KEY=ctx.use_null_key,
                USE_CAUSAL_HAAR=ctx.use_causal_haar,
                BLOCK_M=FLASH32_BLOCK_M_6,
                BLOCK_N=FLASH32_BLOCK_N_6,
                STEP_D=step_d,
                num_warps=16,
                num_stages=1,
                maxnreg=SM120_MAX_REGS_PER_THREAD_TARGET_6,
                enable_reflect_ftz=False,
            )

            _flash32_strict_fp32_bwd_dk_kernel[(num_d * num_n * bsz * h_kv,)](
                q_w,
                k_w,
                v_w,
                q_inv,
                k_inv,
                m_u8,
                do_w,
                lse,
                delta,
                do_nz,
                dk_hat,
                int(q_w.stride(0)),
                int(q_w.stride(1)),
                int(q_w.stride(2)),
                int(q_w.stride(3)),
                int(k_w.stride(0)),
                int(k_w.stride(1)),
                int(k_w.stride(2)),
                int(k_w.stride(3)),
                int(v_w.stride(0)),
                int(v_w.stride(1)),
                int(v_w.stride(2)),
                int(v_w.stride(3)),
                sqib,
                sqih,
                sqit,
                skib,
                skih,
                skit,
                stride_mb,
                stride_mt,
                int(do_w.stride(0)),
                int(do_w.stride(1)),
                int(do_w.stride(2)),
                int(do_w.stride(3)),
                int(lse.stride(0)),
                int(lse.stride(1)),
                int(lse.stride(2)),
                int(delta.stride(0)),
                int(delta.stride(1)),
                int(delta.stride(2)),
                int(do_nz.stride(0)),
                int(do_nz.stride(1)),
                int(do_nz.stride(2)),
                int(dk_hat.stride(0)),
                int(dk_hat.stride(1)),
                int(dk_hat.stride(2)),
                int(dk_hat.stride(3)),
                t_len,
                d_head,
                ctx.sm_scale,
                float(ctx.softcap) if ctx.softcap is not None else 0.0,
                (1.0 / float(ctx.softcap)) if ctx.softcap is not None else 0.0,
                w_cur,
                w_prv,
                H_KV=h_kv,
                GQA_GROUP=gqa_group,
                CAUSAL=ctx.causal,
                HAS_MASK=has_mask,
                USE_QK_RMSNORM=use_qkn,
                USE_SOFTCAP=(ctx.softcap is not None),
                USE_NULL_KEY=ctx.use_null_key,
                USE_CAUSAL_HAAR=ctx.use_causal_haar,
                BLOCK_M=FLASH32_BLOCK_M_6,
                BLOCK_N=FLASH32_BLOCK_N_6,
                STEP_D=step_d,
                num_warps=16,
                num_stages=1,
                maxnreg=SM120_MAX_REGS_PER_THREAD_TARGET_6,
                enable_reflect_ftz=False,
            )

            _flash32_strict_fp32_bwd_dv_kernel[(num_d * num_n * bsz * h_kv,)](
                q_w,
                k_w,
                q_inv,
                k_inv,
                m_u8,
                do_w,
                lse,
                do_nz,
                dv_tilde,
                int(q_w.stride(0)),
                int(q_w.stride(1)),
                int(q_w.stride(2)),
                int(q_w.stride(3)),
                int(k_w.stride(0)),
                int(k_w.stride(1)),
                int(k_w.stride(2)),
                int(k_w.stride(3)),
                sqib,
                sqih,
                sqit,
                skib,
                skih,
                skit,
                stride_mb,
                stride_mt,
                int(do_w.stride(0)),
                int(do_w.stride(1)),
                int(do_w.stride(2)),
                int(do_w.stride(3)),
                int(lse.stride(0)),
                int(lse.stride(1)),
                int(lse.stride(2)),
                int(do_nz.stride(0)),
                int(do_nz.stride(1)),
                int(do_nz.stride(2)),
                int(dv_tilde.stride(0)),
                int(dv_tilde.stride(1)),
                int(dv_tilde.stride(2)),
                int(dv_tilde.stride(3)),
                t_len,
                d_head,
                ctx.sm_scale,
                float(ctx.softcap) if ctx.softcap is not None else 0.0,
                (1.0 / float(ctx.softcap)) if ctx.softcap is not None else 0.0,
                w_cur,
                w_prv,
                H_KV=h_kv,
                GQA_GROUP=gqa_group,
                CAUSAL=ctx.causal,
                HAS_MASK=has_mask,
                USE_QK_RMSNORM=use_qkn,
                USE_SOFTCAP=(ctx.softcap is not None),
                USE_NULL_KEY=ctx.use_null_key,
                USE_CAUSAL_HAAR=ctx.use_causal_haar,
                BLOCK_M=FLASH32_BLOCK_M_6,
                BLOCK_N=FLASH32_BLOCK_N_6,
                STEP_D=step_d,
                num_warps=16,
                num_stages=1,
                maxnreg=SM120_MAX_REGS_PER_THREAD_TARGET_6,
                enable_reflect_ftz=False,
            )

            if use_qkn:
                dq = torch.empty_like(dq_hat)
                dk_tilde = torch.empty_like(dk_hat)
                _flash32_qk_rmsnorm_vjp_kernel[(num_m * bsz * h_q,)](
                    q_w,
                    q_inv,
                    dq_hat,
                    m_u8,
                    dq,
                    int(q_w.stride(0)),
                    int(q_w.stride(1)),
                    int(q_w.stride(2)),
                    int(q_w.stride(3)),
                    sqib,
                    sqih,
                    sqit,
                    int(dq_hat.stride(0)),
                    int(dq_hat.stride(1)),
                    int(dq_hat.stride(2)),
                    int(dq_hat.stride(3)),
                    stride_mb,
                    stride_mt,
                    int(dq.stride(0)),
                    int(dq.stride(1)),
                    int(dq.stride(2)),
                    int(dq.stride(3)),
                    t_len,
                    d_head,
                    w_cur,
                    w_prv,
                    H_DIM=h_q,
                    HAS_MASK=has_mask,
                    USE_CAUSAL_HAAR=False,
                    BLOCK_T=FLASH32_BLOCK_M_6,
                    STEP_D=step_d,
                    num_warps=4,
                    num_stages=1,
                    maxnreg=SM120_MAX_REGS_PER_THREAD_TARGET_6,
                    enable_reflect_ftz=False,
                )
                _flash32_qk_rmsnorm_vjp_kernel[(num_n * bsz * h_kv,)](
                    k_w,
                    k_inv,
                    dk_hat,
                    m_u8,
                    dk_tilde,
                    int(k_w.stride(0)),
                    int(k_w.stride(1)),
                    int(k_w.stride(2)),
                    int(k_w.stride(3)),
                    skib,
                    skih,
                    skit,
                    int(dk_hat.stride(0)),
                    int(dk_hat.stride(1)),
                    int(dk_hat.stride(2)),
                    int(dk_hat.stride(3)),
                    stride_mb,
                    stride_mt,
                    int(dk_tilde.stride(0)),
                    int(dk_tilde.stride(1)),
                    int(dk_tilde.stride(2)),
                    int(dk_tilde.stride(3)),
                    t_len,
                    d_head,
                    w_cur,
                    w_prv,
                    H_DIM=h_kv,
                    HAS_MASK=has_mask,
                    USE_CAUSAL_HAAR=ctx.use_causal_haar,
                    BLOCK_T=FLASH32_BLOCK_N_6,
                    STEP_D=step_d,
                    num_warps=4,
                    num_stages=1,
                    maxnreg=SM120_MAX_REGS_PER_THREAD_TARGET_6,
                    enable_reflect_ftz=False,
                )
            else:
                dq = dq_hat
                dk_tilde = dk_hat

            if ctx.use_causal_haar:
                dk = torch.empty_like(dk_tilde)
                dv = torch.empty_like(dv_tilde)
                grid_haar = (num_n * bsz * h_kv,)
                _flash32_causal_haar_adjoint_kernel[grid_haar](
                    dk_tilde,
                    m_u8,
                    dk,
                    int(dk_tilde.stride(0)),
                    int(dk_tilde.stride(1)),
                    int(dk_tilde.stride(2)),
                    int(dk_tilde.stride(3)),
                    stride_mb,
                    stride_mt,
                    int(dk.stride(0)),
                    int(dk.stride(1)),
                    int(dk.stride(2)),
                    int(dk.stride(3)),
                    t_len,
                    d_head,
                    w_cur,
                    w_prv,
                    H_KV=h_kv,
                    HAS_MASK=has_mask,
                    BLOCK_T=FLASH32_BLOCK_N_6,
                    STEP_D=step_d,
                    num_warps=4,
                    num_stages=1,
                    maxnreg=SM120_MAX_REGS_PER_THREAD_TARGET_6,
                    enable_reflect_ftz=False,
                )
                _flash32_causal_haar_adjoint_kernel[grid_haar](
                    dv_tilde,
                    m_u8,
                    dv,
                    int(dv_tilde.stride(0)),
                    int(dv_tilde.stride(1)),
                    int(dv_tilde.stride(2)),
                    int(dv_tilde.stride(3)),
                    stride_mb,
                    stride_mt,
                    int(dv.stride(0)),
                    int(dv.stride(1)),
                    int(dv.stride(2)),
                    int(dv.stride(3)),
                    t_len,
                    d_head,
                    w_cur,
                    w_prv,
                    H_KV=h_kv,
                    HAS_MASK=has_mask,
                    BLOCK_T=FLASH32_BLOCK_N_6,
                    STEP_D=step_d,
                    num_warps=4,
                    num_stages=1,
                    maxnreg=SM120_MAX_REGS_PER_THREAD_TARGET_6,
                    enable_reflect_ftz=False,
                )
            else:
                dk = dk_tilde
                dv = dv_tilde

        return dq, dk, dv, None, None, None, None, None, None, None, None, None


def fused_flash_attn_32x32_strict_fp32(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    valid_mask: Tensor | None = None,
    scale: float | None = None,
    causal: bool = True,
    use_qk_rmsnorm: bool = True,
    qk_norm_eps: float = 1e-6,
    softcap: float | None = 30.0,
    use_null_key: bool = True,
    use_causal_haar: bool = False,
    haar_detail_shrink: float = 0.50,
    return_lse: bool = False,
    backend: Literal["auto", "triton", "torch"] = "auto",
    enabled: bool = True,
) -> Tensor | tuple[Tensor, Tensor]:
    """32x32-retiled strict-FP32 Blackwell FlashAttention (`0-ULP` `-0.0` OFF-toggle).

    Dispatches to the `32x32` zero-atomic Triton Forward + Backward kernels on CUDA FP32
    and to the exact strict-FP32/FP64 PyTorch engine on CPU or FP64 gradcheck.
    """
    qt, kt, vt, vm, eff_scale, gqa_group = _validate_flash32_inputs_6(
        q,
        k,
        v,
        valid_mask=valid_mask,
        scale=scale,
        causal=causal,
        use_qk_rmsnorm=use_qk_rmsnorm,
        qk_norm_eps=qk_norm_eps,
        softcap=softcap,
        use_null_key=use_null_key,
        use_causal_haar=use_causal_haar,
        haar_detail_shrink=haar_detail_shrink,
        backend=backend,
        enabled=enabled,
    )
    _require_bool_6(return_lse, "return_lse")
    if not enabled:
        v_pass = vt if gqa_group == 1 else vt.repeat_interleave(gqa_group, dim=1)
        if return_lse:
            lse_z = torch.zeros(
                (qt.shape[0], qt.shape[1], qt.shape[2]), dtype=qt.dtype, device=qt.device
            )
            return v_pass, lse_z
        return v_pass

    assert_strict_ieee_fp32_runtime_6(qt.device)
    bsz, _hq, t_len, _d_head = (
        int(qt.shape[0]),
        int(qt.shape[1]),
        int(qt.shape[2]),
        int(qt.shape[3]),
    )
    can_triton = bool(
        _HAS_TRITON
        and qt.device.type == "cuda"
        and qt.dtype == torch.float32
        and bsz > 0
        and t_len > 0
    )
    if backend == "triton" and not can_triton:
        raise RuntimeError(
            "backend='triton' requires CUDA FP32 non-empty tensors and Triton installed; "
            f"got device={qt.device}, dtype={qt.dtype}, shape={tuple(qt.shape)}, "
            f"has_triton={_HAS_TRITON}"
        )

    use_triton = can_triton and backend in ("auto", "triton")
    with torch.amp.autocast(device_type=_autocast_device_type_6(qt), enabled=False):
        if use_triton:  # pragma: no cover - Blackwell CUDA path
            out, lse = _FusedFlashAttn32x32TritonFn6.apply(
                qt,
                kt,
                vt,
                vm,
                eff_scale,
                causal,
                use_qk_rmsnorm,
                float(qk_norm_eps),
                softcap,
                use_null_key,
                use_causal_haar,
                float(haar_detail_shrink),
            )
        else:
            out, lse = _FusedFlashAttn32x32TorchFn6.apply(
                qt,
                kt,
                vt,
                vm,
                eff_scale,
                causal,
                use_qk_rmsnorm,
                float(qk_norm_eps),
                softcap,
                use_null_key,
                use_causal_haar,
                float(haar_detail_shrink),
            )
    return (out, lse) if return_lse else out


class FlashAttention32x32StrictFP32Module6(nn.Module):
    """Stateful `nn.Module` wrapper for 32x32 strict-FP32 Blackwell FlashAttention."""

    def __init__(self, cfg: FlashAttention32x32Config6 | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else FlashAttention32x32Config6()
        self.cfg.validate()

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        valid_mask: Tensor | None = None,
        return_lse: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        return fused_flash_attn_32x32_strict_fp32(
            q,
            k,
            v,
            valid_mask=valid_mask,
            scale=self.cfg.scale,
            causal=self.cfg.causal,
            use_qk_rmsnorm=self.cfg.use_qk_rmsnorm,
            qk_norm_eps=self.cfg.qk_norm_eps,
            softcap=self.cfg.softcap,
            use_null_key=self.cfg.use_null_key,
            use_causal_haar=self.cfg.use_causal_haar,
            haar_detail_shrink=self.cfg.haar_detail_shrink,
            return_lse=return_lse,
            backend=self.cfg.backend,
            enabled=self.cfg.enabled,
        )


# ---------------------------------------------------------------------------
# 1H. Offline `sm_120` / `sm_100` PTX + `ptxas` + `cuobjdump` SASS Auditor
# ---------------------------------------------------------------------------

_RE_BLOCK_COMMENT_6 = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT_6 = re.compile(r"//[^\n]*")
_RE_DIRECTIVE_LINE_6 = re.compile(
    r"^\s*\.(?:version|target|address_size|visible|entry|func|param|reg|file|loc|section|b8|u8|u32|align|pragma|maxnreg|maxntid|minnctapersm)\b.*$",
    re.MULTILINE,
)
_LOW_PREC_TOK_6 = r"(?:tf32|bf16|f16|e4m3|e5m2|e2m1|e2m3|e3m2|ue8m0)(?:x[24])?"
_FORBIDDEN_PTX_RULES_6: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ftz_modifier", re.compile(r"\.ftz\b")),
    ("approx_modifier", re.compile(r"\.approx\b")),
    ("non_ieee_rn_div", re.compile(r"\bdiv\.(?:full|approx|rz|rm|rp)\.f32\b")),
    ("fast_transcendental", re.compile(r"\b(?:ex2|lg2|sin|cos|rcp|rsqrt)\.approx\b")),
    ("atomic_global_fp", re.compile(r"\b(?:atom|red)(?:\.[a-z0-9_]+)*\.f(?:32|64)\b")),
    ("fp64_instruction", re.compile(r"\.f64\b")),
    ("tensor_core_mma", re.compile(r"\b(?:mma\.sync|wgmma|wmma|tcgen05)\b")),
    ("low_prec_type_token", re.compile(rf"\.{_LOW_PREC_TOK_6}\b")),
    ("unordered_fp32_setp", re.compile(r"\bsetp\.(?:neu|equ|ltu|leu|gtu|geu|nan)\.f32\b")),
)
_RE_LOCAL_DECL_6 = re.compile(r"^\s*\.local\b[^;]*;", re.MULTILINE)
_RE_LOCAL_TYPE_BITS_6 = re.compile(r"\.(?:b|u|s|f)(8|16|32|64)\b")
_RE_LOCAL_ARRAY_CNT_6 = re.compile(r"\[(\d+)\]")
_RE_LOCAL_LDST_6 = re.compile(r"\b(?:ld|st)(?:\.[\w:]+)*\.local\b")
_RE_EXEC_INSN_6 = re.compile(r"^(?:@!?%p\d+\s+)?[a-z][a-z0-9_.]*\b[^;]*;\s*$")
_RE_PTX_TARGET_6 = re.compile(r"^\s*\.target\s+(sm_\d+[a-z]?)\b", re.MULTILINE)
_RE_PTXAS_REGS_6 = re.compile(r"Used\s+(\d+)\s+registers")
_RE_PTXAS_SPILLS_6 = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)
_RE_SASS_FTZ_6 = re.compile(
    r"\b(FFMA\.FTZ|FMNMX\.FTZ|FSEL\.FTZ|F2F\.FTZ|MUFU\.[A-Z0-9]+\.FTZ|D(?:FMA|MUL|ADD)\.FTZ)\b"
)
_RE_SASS_ATOM_F32_6 = re.compile(r"\b(?:ATOM[GS]?|RED[GS]?)\.[A-Za-z0-9_.]*F32\b")
_RE_SASS_TC_6 = re.compile(r"\b(HMMA|QMMA|IMMA|BMMA|DMMA|GMMA|QGMMA|UTC[A-Z]*MMA|TCGEN05)\b")
_RE_SASS_LOCAL_SPILL_6 = re.compile(r"\b(?:STL|LDL)(?:\.[A-Z0-9]+)*\b")
_RE_SASS_F64_6 = re.compile(r"\b(?:DFMA|DMUL|DADD|DSETP|DMNMX|F2F\.F64|F2F\.F32\.F64)\b")


def _find_cuda_tool_6(tool_name: str) -> Path | None:
    for base in _CUDA_BIN_CANDIDATES:
        cand = base / tool_name
        if cand.is_file():
            return cand
    return None


def _find_ptxas_tool_6(arch: int) -> Path | None:
    if _HAS_TRITON:
        try:
            from triton.backends.nvidia.compiler import get_ptxas

            tool = get_ptxas(arch)
            tool_path = Path(str(getattr(tool, "path", tool)))
            if tool_path.is_file():
                return tool_path
        except Exception:
            pass
    return _find_cuda_tool_6("ptxas")


def _run_ptxas_resource_audit_6(ptx_str: str, *, arch: int) -> dict[str, int]:
    ptxas = _find_ptxas_tool_6(arch)
    if ptxas is None:
        raise Wave6PTXAuditError(
            f"PTXAS_TOOL_MISSING: cannot locate ptxas for sm_{arch} during strict resource audit."
        )
    m_tgt = _RE_PTX_TARGET_6.search(ptx_str)
    gpu_name = m_tgt.group(1) if m_tgt is not None else f"sm_{arch}"
    with tempfile.TemporaryDirectory() as tmpdir:
        ptx_path = Path(tmpdir) / "kernel.ptx"
        cubin_path = Path(tmpdir) / "kernel.cubin"
        ptx_path.write_text(ptx_str, encoding="utf-8")
        proc = subprocess.run(
            [str(ptxas), "-v", f"--gpu-name={gpu_name}", str(ptx_path), "-o", str(cubin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise Wave6PTXAuditError(
                f"ptxas failed for {gpu_name} (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        output = f"{proc.stdout}\n{proc.stderr}"
    m_reg = _RE_PTXAS_REGS_6.search(output)
    m_sp = _RE_PTXAS_SPILLS_6.search(output)
    if m_reg is None:
        raise Wave6PTXAuditError(
            f"PTXAS_PARSE_FAILED ({gpu_name}): missing register count in output: {output.strip()}"
        )
    return {
        "registers_per_thread": int(m_reg.group(1)),
        "stack_frame_bytes": int(m_sp.group(1)) if m_sp else 0,
        "spill_store_bytes": int(m_sp.group(2)) if m_sp else 0,
        "spill_load_bytes": int(m_sp.group(3)) if m_sp else 0,
    }


def _run_cuobjdump_sass_audit_6(
    cubin: bytes, *, kernel_name: str, forbid_local_spills: bool = True
) -> dict[str, Any]:
    cuobjdump = _find_cuda_tool_6("cuobjdump")
    if cuobjdump is None:
        raise Wave6PTXAuditError(
            f"CUOBJDUMP_TOOL_MISSING ({kernel_name}): cuobjdump required for strict SASS audit."
        )
    if not isinstance(cubin, (bytes, bytearray)) or len(cubin) == 0:
        raise Wave6PTXAuditError(
            f"EMPTY_CUBIN ({kernel_name}): compiled cubin bytes missing for strict SASS audit."
        )
    with tempfile.TemporaryDirectory() as tmpdir:
        cubin_path = Path(tmpdir) / "kernel.cubin"
        cubin_path.write_bytes(bytes(cubin))
        proc = subprocess.run(
            [str(cuobjdump), "--dump-sass", str(cubin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise Wave6PTXAuditError(
                f"cuobjdump failed for {kernel_name} (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        sass = proc.stdout
    if not sass.strip():
        raise Wave6PTXAuditError(
            f"EMPTY_SASS_OUTPUT ({kernel_name}): cuobjdump returned empty SASS"
        )
    ftz_hits = _RE_SASS_FTZ_6.findall(sass)
    atom_hits = _RE_SASS_ATOM_F32_6.findall(sass)
    tc_hits = _RE_SASS_TC_6.findall(sass)
    spill_hits = _RE_SASS_LOCAL_SPILL_6.findall(sass)
    f64_hits = _RE_SASS_F64_6.findall(sass)
    violations: dict[str, list[str]] = {}
    if ftz_hits:
        violations["sass_ftz"] = ftz_hits[:5]
    if atom_hits:
        violations["sass_atom_f32"] = atom_hits[:5]
    if tc_hits:
        violations["sass_tensor_core"] = tc_hits[:5]
    if forbid_local_spills and spill_hits:
        violations["sass_local_spill_stl_ldl"] = spill_hits[:5]
    if f64_hits:
        violations["sass_f64_ops"] = f64_hits[:5]
    if violations:
        raise Wave6PTXAuditError(
            f"STRICT_SASS_AUDIT_FAILED ({kernel_name}): {json.dumps(violations, sort_keys=True)}"
        )
    return {
        "sass_verified": True,
        "sass_ftz_count": 0,
        "sass_atom_f32_count": 0,
        "sass_tc_count": 0,
        "sass_spill_stl_ldl_count": len(spill_hits),
        "sass_f64_count": 0,
    }


def assert_ptx_strict_ieee_fp32_6(
    ptx_str: str,
    *,
    kernel_name: str = "<wave6_kernel>",
    forbid_local_spills: bool = True,
) -> dict[str, Any]:
    """Fail-closed PTX auditor verifying `0` .ftz/.approx/atom.f32/f64/TC/spills."""
    if not isinstance(ptx_str, str) or not ptx_str.strip():
        raise Wave6PTXAuditError(f"PTX audit failed for {kernel_name}: empty PTX string.")
    _require_bool_6(forbid_local_spills, "forbid_local_spills")

    cleaned = _RE_LINE_COMMENT_6.sub("", _RE_BLOCK_COMMENT_6.sub("", ptx_str))
    normalized = cleaned.replace("{", "\n{\n").replace("}", "\n}\n").replace(";", ";\n")

    local_spill_bytes = 0
    local_decl_hits: list[str] = []
    for match_sp in _RE_LOCAL_DECL_6.finditer(normalized):
        decl = match_sp.group(0).strip()
        m_bits = _RE_LOCAL_TYPE_BITS_6.search(decl)
        m_cnt = _RE_LOCAL_ARRAY_CNT_6.search(decl)
        bits = int(m_bits.group(1)) if m_bits is not None else 8
        count = int(m_cnt.group(1)) if m_cnt is not None else 1
        local_spill_bytes += count * max(1, bits // 8)
        local_decl_hits.append(decl)

    insn_body = _RE_DIRECTIVE_LINE_6.sub("", normalized)
    non_brace_lines = [
        ln.strip()
        for ln in insn_body.splitlines()
        if ln.strip() and ln.strip() not in ("{", "}", "(", ")", ",")
    ]
    exec_lines = [ln for ln in non_brace_lines if _RE_EXEC_INSN_6.match(ln)]
    if not exec_lines:
        raise Wave6PTXAuditError(
            f"STRICT_PTX_AUDIT_FAILED ({kernel_name}): empty executable PTX instruction body."
        )

    violations: dict[str, list[str]] = {}
    for rule_name, pattern in _FORBIDDEN_PTX_RULES_6:
        hits = [line for line in non_brace_lines if pattern.search(line)]
        if hits:
            violations[rule_name] = hits[:5]

    if forbid_local_spills:
        if local_spill_bytes > 0 or local_decl_hits:
            violations["local_register_spill_bytes"] = [f"{local_spill_bytes} B"]
        ldst_hits = [line for line in non_brace_lines if _RE_LOCAL_LDST_6.search(line)]
        if ldst_hits:
            violations["local_memory_ld_st"] = ldst_hits[:5]

    if violations:
        raise Wave6PTXAuditError(
            f"STRICT_PTX_AUDIT_FAILED ({kernel_name}): {json.dumps(violations, sort_keys=True)}"
        )

    return {
        "kernel_name": kernel_name,
        "strict_ieee_pass": True,
        "exec_insn_count": len(exec_lines),
        "ftz_count": 0,
        "approx_count": 0,
        "atom_f32_count": 0,
        "f64_ops_count": 0,
        "tc_count": 0,
        "low_prec_count": 0,
        "local_spill_bytes": local_spill_bytes,
    }


def compile_and_audit_wave6_flash32_ptx(
    *,
    arches: Sequence[int] = (BLACKWELL_TARGET_ARCH_6, BLACKWELL_CONTINGENCY_ARCH_6),
    head_dims: Sequence[int] = (32, 64, 128),
    use_causal_haar: bool = True,
    causal_modes: Sequence[bool] = (True, False),
    null_key_modes: Sequence[bool] = (True, False),
    max_smem_bytes: int = SM120_TWO_CTA_SMEM_LIMIT_BYTES_6,
    max_regs_per_thread: int = SM120_MAX_REGS_PER_THREAD_TARGET_6,
    forbid_local_spills: bool = True,
    run_ptxas_and_sass: bool = True,
) -> dict[str, dict[str, Any]]:
    """Offline CPU-only `sm_120`/`sm_100` PTX + `ptxas` + SASS audit for all 8 Wave-6 kernels."""
    if not _HAS_TRITON:
        raise Wave6PTXAuditError("Triton is not installed; cannot compile offline PTX.")
    _require_bool_6(use_causal_haar, "use_causal_haar")
    validated_causal = tuple(_require_bool_6(c, "causal_mode") for c in causal_modes)
    validated_null = tuple(_require_bool_6(nk, "null_key_mode") for nk in null_key_modes)
    if not validated_causal or not validated_null:
        raise ValueError("causal_modes and null_key_modes must be non-empty sequences of bools")
    _require_int_6(max_smem_bytes, "max_smem_bytes", min_val=1024, max_val=98_304)
    _require_int_6(max_regs_per_thread, "max_regs_per_thread", min_val=16, max_val=255)
    _require_bool_6(forbid_local_spills, "forbid_local_spills")
    _require_bool_6(run_ptxas_and_sass, "run_ptxas_and_sass")

    inv_rms_sig = {
        "x_ptr": "*fp32",
        "mask_ptr": "*u8",
        "inv_rms_ptr": "*fp32",
        "stride_xb": "i64",
        "stride_xh": "i64",
        "stride_xt": "i64",
        "stride_xd": "i64",
        "stride_mb": "i64",
        "stride_mt": "i64",
        "stride_ib": "i64",
        "stride_ih": "i64",
        "stride_it": "i64",
        "T": "i32",
        "D": "i32",
        "QK_NORM_EPS": "fp32",
        "HAAR_W_CUR": "fp32",
        "HAAR_W_PRV": "fp32",
    }
    fwd_sig = {
        "q_ptr": "*fp32",
        "k_ptr": "*fp32",
        "v_ptr": "*fp32",
        "q_inv_ptr": "*fp32",
        "k_inv_ptr": "*fp32",
        "mask_ptr": "*u8",
        "out_ptr": "*fp32",
        "lse_ptr": "*fp32",
        "stride_qb": "i64",
        "stride_qh": "i64",
        "stride_qt": "i64",
        "stride_qd": "i64",
        "stride_kb": "i64",
        "stride_kh": "i64",
        "stride_kt": "i64",
        "stride_kd": "i64",
        "stride_vb": "i64",
        "stride_vh": "i64",
        "stride_vt": "i64",
        "stride_vd": "i64",
        "stride_qib": "i64",
        "stride_qih": "i64",
        "stride_qit": "i64",
        "stride_kib": "i64",
        "stride_kih": "i64",
        "stride_kit": "i64",
        "stride_mb": "i64",
        "stride_mt": "i64",
        "stride_ob": "i64",
        "stride_oh": "i64",
        "stride_ot": "i64",
        "stride_od": "i64",
        "stride_lb": "i64",
        "stride_lh": "i64",
        "stride_lt": "i64",
        "T": "i32",
        "D": "i32",
        "SM_SCALE": "fp32",
        "SOFTCAP": "fp32",
        "INV_SOFTCAP": "fp32",
        "HAAR_W_CUR": "fp32",
        "HAAR_W_PRV": "fp32",
    }
    delta_sig = {
        "o_ptr": "*fp32",
        "do_ptr": "*fp32",
        "delta_ptr": "*fp32",
        "do_nz_ptr": "*u8",
        "stride_ob": "i64",
        "stride_oh": "i64",
        "stride_ot": "i64",
        "stride_od": "i64",
        "stride_dob": "i64",
        "stride_doh": "i64",
        "stride_dot": "i64",
        "stride_dod": "i64",
        "stride_db": "i64",
        "stride_dh": "i64",
        "stride_dt": "i64",
        "stride_nzb": "i64",
        "stride_nzh": "i64",
        "stride_nzt": "i64",
        "T": "i32",
        "D": "i32",
    }
    bwd_dq_sig = {
        "q_ptr": "*fp32",
        "k_ptr": "*fp32",
        "v_ptr": "*fp32",
        "q_inv_ptr": "*fp32",
        "k_inv_ptr": "*fp32",
        "mask_ptr": "*u8",
        "do_ptr": "*fp32",
        "lse_ptr": "*fp32",
        "delta_ptr": "*fp32",
        "do_nz_ptr": "*u8",
        "dq_ptr": "*fp32",
        "stride_qb": "i64",
        "stride_qh": "i64",
        "stride_qt": "i64",
        "stride_qd": "i64",
        "stride_kb": "i64",
        "stride_kh": "i64",
        "stride_kt": "i64",
        "stride_kd": "i64",
        "stride_vb": "i64",
        "stride_vh": "i64",
        "stride_vt": "i64",
        "stride_vd": "i64",
        "stride_qib": "i64",
        "stride_qih": "i64",
        "stride_qit": "i64",
        "stride_kib": "i64",
        "stride_kih": "i64",
        "stride_kit": "i64",
        "stride_mb": "i64",
        "stride_mt": "i64",
        "stride_dob": "i64",
        "stride_doh": "i64",
        "stride_dot": "i64",
        "stride_dod": "i64",
        "stride_lb": "i64",
        "stride_lh": "i64",
        "stride_lt": "i64",
        "stride_deltab": "i64",
        "stride_deltah": "i64",
        "stride_deltat": "i64",
        "stride_nzb": "i64",
        "stride_nzh": "i64",
        "stride_nzt": "i64",
        "stride_dqb": "i64",
        "stride_dqh": "i64",
        "stride_dqt": "i64",
        "stride_dqd": "i64",
        "T": "i32",
        "D": "i32",
        "SM_SCALE": "fp32",
        "SOFTCAP": "fp32",
        "INV_SOFTCAP": "fp32",
        "HAAR_W_CUR": "fp32",
        "HAAR_W_PRV": "fp32",
    }
    bwd_dk_sig = {
        "q_ptr": "*fp32",
        "k_ptr": "*fp32",
        "v_ptr": "*fp32",
        "q_inv_ptr": "*fp32",
        "k_inv_ptr": "*fp32",
        "mask_ptr": "*u8",
        "do_ptr": "*fp32",
        "lse_ptr": "*fp32",
        "delta_ptr": "*fp32",
        "do_nz_ptr": "*u8",
        "dk_ptr": "*fp32",
        "stride_qb": "i64",
        "stride_qh": "i64",
        "stride_qt": "i64",
        "stride_qd": "i64",
        "stride_kb": "i64",
        "stride_kh": "i64",
        "stride_kt": "i64",
        "stride_kd": "i64",
        "stride_vb": "i64",
        "stride_vh": "i64",
        "stride_vt": "i64",
        "stride_vd": "i64",
        "stride_qib": "i64",
        "stride_qih": "i64",
        "stride_qit": "i64",
        "stride_kib": "i64",
        "stride_kih": "i64",
        "stride_kit": "i64",
        "stride_mb": "i64",
        "stride_mt": "i64",
        "stride_dob": "i64",
        "stride_doh": "i64",
        "stride_dot": "i64",
        "stride_dod": "i64",
        "stride_lb": "i64",
        "stride_lh": "i64",
        "stride_lt": "i64",
        "stride_deltab": "i64",
        "stride_deltah": "i64",
        "stride_deltat": "i64",
        "stride_nzb": "i64",
        "stride_nzh": "i64",
        "stride_nzt": "i64",
        "stride_dkb": "i64",
        "stride_dkh": "i64",
        "stride_dkt": "i64",
        "stride_dkd": "i64",
        "T": "i32",
        "D": "i32",
        "SM_SCALE": "fp32",
        "SOFTCAP": "fp32",
        "INV_SOFTCAP": "fp32",
        "HAAR_W_CUR": "fp32",
        "HAAR_W_PRV": "fp32",
    }
    bwd_dv_sig = {
        "q_ptr": "*fp32",
        "k_ptr": "*fp32",
        "q_inv_ptr": "*fp32",
        "k_inv_ptr": "*fp32",
        "mask_ptr": "*u8",
        "do_ptr": "*fp32",
        "lse_ptr": "*fp32",
        "do_nz_ptr": "*u8",
        "dv_ptr": "*fp32",
        "stride_qb": "i64",
        "stride_qh": "i64",
        "stride_qt": "i64",
        "stride_qd": "i64",
        "stride_kb": "i64",
        "stride_kh": "i64",
        "stride_kt": "i64",
        "stride_kd": "i64",
        "stride_qib": "i64",
        "stride_qih": "i64",
        "stride_qit": "i64",
        "stride_kib": "i64",
        "stride_kih": "i64",
        "stride_kit": "i64",
        "stride_mb": "i64",
        "stride_mt": "i64",
        "stride_dob": "i64",
        "stride_doh": "i64",
        "stride_dot": "i64",
        "stride_dod": "i64",
        "stride_lb": "i64",
        "stride_lh": "i64",
        "stride_lt": "i64",
        "stride_nzb": "i64",
        "stride_nzh": "i64",
        "stride_nzt": "i64",
        "stride_dvb": "i64",
        "stride_dvh": "i64",
        "stride_dvt": "i64",
        "stride_dvd": "i64",
        "T": "i32",
        "D": "i32",
        "SM_SCALE": "fp32",
        "SOFTCAP": "fp32",
        "INV_SOFTCAP": "fp32",
        "HAAR_W_CUR": "fp32",
        "HAAR_W_PRV": "fp32",
    }
    qknorm_vjp_sig = {
        "x_ptr": "*fp32",
        "inv_rms_ptr": "*fp32",
        "gy_ptr": "*fp32",
        "mask_ptr": "*u8",
        "gx_ptr": "*fp32",
        "stride_xb": "i64",
        "stride_xh": "i64",
        "stride_xt": "i64",
        "stride_xd": "i64",
        "stride_ib": "i64",
        "stride_ih": "i64",
        "stride_it": "i64",
        "stride_gyb": "i64",
        "stride_gyh": "i64",
        "stride_gyt": "i64",
        "stride_gyd": "i64",
        "stride_mb": "i64",
        "stride_mt": "i64",
        "stride_gxb": "i64",
        "stride_gxh": "i64",
        "stride_gxt": "i64",
        "stride_gxd": "i64",
        "T": "i32",
        "D": "i32",
        "HAAR_W_CUR": "fp32",
        "HAAR_W_PRV": "fp32",
    }
    haar_adj_sig = {
        "gt_ptr": "*fp32",
        "mask_ptr": "*u8",
        "out_ptr": "*fp32",
        "stride_gb": "i64",
        "stride_gh": "i64",
        "stride_gt": "i64",
        "stride_gd": "i64",
        "stride_mb": "i64",
        "stride_mt": "i64",
        "stride_ob": "i64",
        "stride_oh": "i64",
        "stride_ot": "i64",
        "stride_od": "i64",
        "T": "i32",
        "D": "i32",
        "HAAR_W_CUR": "fp32",
        "HAAR_W_PRV": "fp32",
    }

    validated_head_dims = tuple(
        _require_int_6(hd_raw, "head_dim", min_val=16, max_val=256) for hd_raw in head_dims
    )
    if not validated_head_dims:
        raise ValueError("head_dims must be a non-empty sequence of ints")

    step_d = FLASH32_STEP_D_6
    core_opts = {
        "num_warps": 16,
        "num_stages": 1,
        "maxnreg": SM120_MAX_REGS_PER_THREAD_TARGET_6,
        "enable_reflect_ftz": False,
    }
    aux_opts = {
        "num_warps": 4,
        "num_stages": 1,
        "maxnreg": SM120_MAX_REGS_PER_THREAD_TARGET_6,
        "enable_reflect_ftz": False,
    }

    specs: list[tuple[str, Any, dict[str, str], dict[str, Any], dict[str, Any]]] = [
        (
            "flash32_qk_inv_rms",
            _flash32_qk_rmsnorm_inv_rms_kernel,
            inv_rms_sig,
            {
                "H_DIM": 2,
                "HAS_MASK": True,
                "USE_CAUSAL_HAAR": use_causal_haar,
                "BLOCK_T": FLASH32_BLOCK_N_6,
                "STEP_D": step_d,
            },
            aux_opts,
        ),
        (
            "flash32_bwd_delta",
            _flash32_bwd_delta_efdd_kernel,
            delta_sig,
            {"H_Q": 4, "BLOCK_M": FLASH32_BLOCK_M_6, "STEP_D": step_d},
            aux_opts,
        ),
        (
            "flash32_bwd_qknorm_vjp",
            _flash32_qk_rmsnorm_vjp_kernel,
            qknorm_vjp_sig,
            {
                "H_DIM": 2,
                "HAS_MASK": True,
                "USE_CAUSAL_HAAR": use_causal_haar,
                "BLOCK_T": FLASH32_BLOCK_N_6,
                "STEP_D": step_d,
            },
            aux_opts,
        ),
    ]
    if use_causal_haar:
        specs.append(
            (
                "flash32_bwd_haar_adj",
                _flash32_causal_haar_adjoint_kernel,
                haar_adj_sig,
                {
                    "H_KV": 2,
                    "HAS_MASK": True,
                    "BLOCK_T": FLASH32_BLOCK_N_6,
                    "STEP_D": step_d,
                },
                aux_opts,
            )
        )

    for is_causal in validated_causal:
        for is_null in validated_null:
            tag = f"{'causal' if is_causal else 'full'}_{'null' if is_null else 'nonull'}"
            specs.extend(
                [
                    (
                        f"flash32_fwd_{tag}",
                        _flash32_strict_fp32_fwd_kernel,
                        fwd_sig,
                        {
                            "H_Q": 4,
                            "GQA_GROUP": 2,
                            "CAUSAL": is_causal,
                            "HAS_MASK": True,
                            "USE_QK_RMSNORM": True,
                            "USE_SOFTCAP": True,
                            "USE_NULL_KEY": is_null,
                            "USE_CAUSAL_HAAR": use_causal_haar,
                            "BLOCK_M": FLASH32_BLOCK_M_6,
                            "BLOCK_N": FLASH32_BLOCK_N_6,
                            "STEP_D": step_d,
                        },
                        core_opts,
                    ),
                    (
                        f"flash32_bwd_dq_{tag}",
                        _flash32_strict_fp32_bwd_dq_kernel,
                        bwd_dq_sig,
                        {
                            "H_Q": 4,
                            "GQA_GROUP": 2,
                            "CAUSAL": is_causal,
                            "HAS_MASK": True,
                            "USE_QK_RMSNORM": True,
                            "USE_SOFTCAP": True,
                            "USE_NULL_KEY": is_null,
                            "USE_CAUSAL_HAAR": use_causal_haar,
                            "BLOCK_M": FLASH32_BLOCK_M_6,
                            "BLOCK_N": FLASH32_BLOCK_N_6,
                            "STEP_D": step_d,
                        },
                        core_opts,
                    ),
                    (
                        f"flash32_bwd_dk_{tag}",
                        _flash32_strict_fp32_bwd_dk_kernel,
                        bwd_dk_sig,
                        {
                            "H_KV": 2,
                            "GQA_GROUP": 2,
                            "CAUSAL": is_causal,
                            "HAS_MASK": True,
                            "USE_QK_RMSNORM": True,
                            "USE_SOFTCAP": True,
                            "USE_NULL_KEY": is_null,
                            "USE_CAUSAL_HAAR": use_causal_haar,
                            "BLOCK_M": FLASH32_BLOCK_M_6,
                            "BLOCK_N": FLASH32_BLOCK_N_6,
                            "STEP_D": step_d,
                        },
                        core_opts,
                    ),
                    (
                        f"flash32_bwd_dv_{tag}",
                        _flash32_strict_fp32_bwd_dv_kernel,
                        bwd_dv_sig,
                        {
                            "H_KV": 2,
                            "GQA_GROUP": 2,
                            "CAUSAL": is_causal,
                            "HAS_MASK": True,
                            "USE_QK_RMSNORM": True,
                            "USE_SOFTCAP": True,
                            "USE_NULL_KEY": is_null,
                            "USE_CAUSAL_HAAR": use_causal_haar,
                            "BLOCK_M": FLASH32_BLOCK_M_6,
                            "BLOCK_N": FLASH32_BLOCK_N_6,
                            "STEP_D": step_d,
                        },
                        core_opts,
                    ),
                ]
            )

    reports: dict[str, dict[str, Any]] = {}
    for arch in arches:
        arch_i = _require_int_6(arch, "arch", min_val=1, max_val=999)
        if arch_i not in (BLACKWELL_TARGET_ARCH_6, BLACKWELL_CONTINGENCY_ARCH_6):
            raise Wave6PTXAuditError(
                f"NON_BLACKWELL_ARCH_FORBIDDEN: sm_{arch_i} not in "
                f"(sm_{BLACKWELL_TARGET_ARCH_6}, sm_{BLACKWELL_CONTINGENCY_ARCH_6})"
            )
        target = GPUTarget("cuda", arch_i, 32)
        for k_name, k_fn, sig, cexprs, opts in specs:
            eff_opts = opts
            full_name = f"{k_name}@sm_{arch_i}"
            src = ASTSource(fn=k_fn, signature=sig, constexprs=cexprs)
            compiled = triton.compile(src, target=target, options=eff_opts)
            asm = getattr(compiled, "asm", None)
            if not isinstance(asm, dict) or "ptx" not in asm:
                raise Wave6PTXAuditError(f"{full_name}: missing compiled asm['ptx']")
            ptx_raw = asm["ptx"]
            ptx_str = (
                ptx_raw.decode("utf-8", errors="replace")
                if isinstance(ptx_raw, bytes)
                else str(ptx_raw)
            )
            rep = assert_ptx_strict_ieee_fp32_6(
                ptx_str, kernel_name=full_name, forbid_local_spills=forbid_local_spills
            )
            meta = getattr(compiled, "metadata", None)
            smem_bytes = int(getattr(meta, "shared", -1)) if meta is not None else -1
            if smem_bytes < 0 or smem_bytes > max_smem_bytes:
                raise Wave6PTXAuditError(
                    f"SMEM_BUDGET_EXCEEDED ({full_name}): {smem_bytes} B > {max_smem_bytes} B"
                )
            rep["shared_mem_bytes"] = smem_bytes
            rep["arch"] = arch_i
            rep["head_dims_supported"] = validated_head_dims
            rep["step_d"] = step_d
            rep["num_warps"] = int(eff_opts["num_warps"])
            rep["num_stages"] = int(eff_opts["num_stages"])

            if run_ptxas_and_sass:
                ptxas_info = _run_ptxas_resource_audit_6(ptx_str, arch=arch_i)
                rep.update(ptxas_info)
                if forbid_local_spills and (
                    ptxas_info["stack_frame_bytes"] > 0
                    or ptxas_info["spill_store_bytes"] > 0
                    or ptxas_info["spill_load_bytes"] > 0
                ):
                    raise Wave6PTXAuditError(f"PTXAS_REGISTER_SPILL ({full_name}): {ptxas_info}")
                if ptxas_info["registers_per_thread"] > max_regs_per_thread:
                    raise Wave6PTXAuditError(
                        f"REG_BUDGET_EXCEEDED ({full_name}): "
                        f"{ptxas_info['registers_per_thread']} > {max_regs_per_thread}"
                    )
                cubin_raw = asm.get("cubin", b"")
                sass_info = _run_cuobjdump_sass_audit_6(
                    cubin_raw,
                    kernel_name=full_name,
                    forbid_local_spills=forbid_local_spills,
                )
                rep.update(sass_info)

            reports[full_name] = rep
    return reports


# ---------------------------------------------------------------------------
# 2. `StaticBucketedCUDAGraphRunner6`: 8/9-Bucket Static Full-Step Graph Runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BucketedCUDAGraphConfig6:
    """Configuration for static padded breadth-bucketed CUDA Graph runner."""

    buckets: tuple[int, ...] = CANONICAL_BREADTH_BUCKETS_6
    breadth_dim: int = 0
    warmup_steps: int = 2
    enabled: bool = True
    enforce_zero_host_sync: bool = True
    enforce_strict_fp32: bool = True
    zero_fill_padded_slots: bool = True
    clone_output: bool = True
    inplace_weight_step: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.buckets, tuple) or len(self.buckets) == 0:
            raise ValueError("buckets must be a non-empty tuple of strictly ascending ints")
        if len(self.buckets) > MAX_STATIC_BUCKETS_6:
            raise ValueError(
                f"buckets length {len(self.buckets)} exceeds max {MAX_STATIC_BUCKETS_6}"
            )
        prev = 0
        for idx, b_val in enumerate(self.buckets):
            b_i = _require_int_6(b_val, f"buckets[{idx}]", min_val=1)
            if b_i <= prev:
                raise ValueError(f"buckets must be strictly ascending, got {self.buckets}")
            prev = b_i
        _require_int_6(self.breadth_dim, "breadth_dim", min_val=0, max_val=8)
        _require_int_6(self.warmup_steps, "warmup_steps", min_val=1, max_val=16)
        _require_bool_6(self.enabled, "enabled")
        _require_bool_6(self.enforce_zero_host_sync, "enforce_zero_host_sync")
        _require_bool_6(self.enforce_strict_fp32, "enforce_strict_fp32")
        _require_bool_6(self.zero_fill_padded_slots, "zero_fill_padded_slots")
        _require_bool_6(self.clone_output, "clone_output")
        _require_bool_6(self.inplace_weight_step, "inplace_weight_step")


@dataclass(frozen=True)
class BucketedGraphParityReport6:
    """Audit receipt proving `0-ULP` eager-vs-graph parity, `0` syncs, & `0.0` padded bleed."""

    mode: Literal["cuda_graph", "cpu_passthrough", "disabled"]
    bucket_n: int
    n_active: int
    passed: bool
    zero_ulp_exact: bool
    max_abs_diff: float
    padded_slot_max_bleed: float
    hot_path_host_syncs: int
    sync_counts: dict[str, int]
    output_shape: tuple[int, ...]
    output_dtype: str


@dataclass
class _BucketGraphEntry6:
    bucket_n: int
    static_x: Tensor
    static_valid_mask: Tensor
    static_extras: tuple[Tensor, ...]
    static_output: Tensor
    graph: Any  # torch.cuda.CUDAGraph on CUDA, None on CPU passthrough
    signature: tuple[Any, ...]
    replays: int = 0


def _capture_model_state_signature_6(model: nn.Module | None) -> tuple[Any, ...]:
    """Zero-host-sync metadata signature detecting weight, buffer, or mode changes."""
    if model is None:
        return ()
    mod_modes = tuple(bool(m.training) for m in model.modules())
    param_sig = tuple(
        (
            id(p),
            int(p.data_ptr()),
            int(p._version),
            tuple(int(s) for s in p.shape),
            str(p.dtype),
            str(p.device),
            bool(p.requires_grad),
        )
        for p in model.parameters()
    )
    buf_sig = tuple(
        (
            id(b),
            int(b.data_ptr()),
            int(b._version),
            tuple(int(s) for s in b.shape),
            str(b.dtype),
            str(b.device),
        )
        for b in model.buffers()
    )
    return (mod_modes, param_sig, buf_sig)


def _validate_model_strict_fp32_6(model: nn.Module | None) -> None:
    if model is None:
        return
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be nn.Module or None, got {type(model).__name__}")
    for pname, p in model.named_parameters():
        if p.is_floating_point() or p.is_complex():
            _require_strict_fp_tensor_6(p, f"model.param[{pname}]", allow_fp64=True)
    for bname, b in model.named_buffers():
        if b.is_floating_point() or b.is_complex():
            _require_strict_fp_tensor_6(b, f"model.buffer[{bname}]", allow_fp64=True)


class StaticBucketedCUDAGraphRunner6:
    """Static `<= 9`-bucket padded full-step CUDA Graph runner with zero-bleed & auto-invalidation.

    Wraps any callable `step_fn(x_padded, valid_mask, *extra_padded) -> Tensor` where `valid_mask`
    has shape `[bucket_n]` (`True` on active `[0:N_t]`, `False` on padded `[N_t:bucket_n]`).
    """

    def __init__(
        self,
        step_fn: Callable[..., Tensor],
        *,
        cfg: BucketedCUDAGraphConfig6 | None = None,
        model: nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        if not callable(step_fn):
            raise TypeError(f"step_fn must be callable, got {type(step_fn).__name__}")
        self.step_fn = step_fn
        self.cfg = cfg if cfg is not None else BucketedCUDAGraphConfig6()
        self.cfg.validate()
        self.model: nn.Module | None = model
        if self.model is None and isinstance(step_fn, nn.Module):
            self.model = step_fn
        if optimizer is not None and not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError(
                f"optimizer must be torch.optim.Optimizer or None, got {type(optimizer).__name__}"
            )
        self.optimizer: torch.optim.Optimizer | None = optimizer
        if self.cfg.enforce_strict_fp32:
            _validate_model_strict_fp32_6(self.model)

        self._cache: dict[int, _BucketGraphEntry6] = {}
        self._last_global_sig: tuple[Any, ...] | None = None
        self.capture_count: int = 0
        self.replay_count: int = 0
        self.invalidation_count: int = 0

    @property
    def cached_buckets(self) -> tuple[int, ...]:
        return tuple(sorted(self._cache.keys()))

    def select_bucket(self, n_active: int) -> int:
        """Select smallest static bucket `B >= n_active` (fail closed if out of range)."""
        n_i = _require_int_6(n_active, "n_active", min_val=1)
        for b_n in self.cfg.buckets:
            if b_n >= n_i:
                return b_n
        raise BucketedCUDAGraphError6(
            f"BREADTH_EXCEEDS_MAX_BUCKET: n_active={n_i} > max(buckets)={self.cfg.buckets[-1]}"
        )

    def invalidate(self) -> None:
        """Explicitly clear all cached bucket graphs and static buffers."""
        if self._cache:
            self.invalidation_count += 1
        self._cache.clear()
        self._last_global_sig = None

    def _build_global_signature(
        self,
        x: Tensor,
        extra_inputs: tuple[Tensor, ...],
    ) -> tuple[Any, ...]:
        bdim = self.cfg.breadth_dim
        non_b_shape = tuple(int(s) for i, s in enumerate(x.shape) if i != bdim)
        extra_sig = tuple(
            (
                tuple(int(s) for i, s in enumerate(t.shape) if i != bdim),
                str(t.dtype),
                str(t.device),
                bool(t.requires_grad),
            )
            for t in extra_inputs
        )
        return (
            non_b_shape,
            str(x.dtype),
            str(x.device),
            bool(x.requires_grad),
            bdim,
            extra_sig,
            bool(torch.is_grad_enabled()),
            _capture_model_state_signature_6(self.model),
        )

    def _validate_call_inputs(
        self,
        x: Tensor,
        valid_mask: Tensor | None,
        extra_inputs: tuple[Tensor, ...],
    ) -> tuple[Tensor, Tensor | None, tuple[Tensor, ...], int]:
        if self.cfg.enforce_strict_fp32:
            x_t = _require_strict_fp_tensor_6(x, "x", allow_fp64=True)
        elif not isinstance(x, Tensor):
            raise TypeError(f"x must be torch.Tensor, got {type(x).__name__}")
        else:
            x_t = x

        bdim = self.cfg.breadth_dim
        if x_t.ndim <= bdim:
            raise ValueError(
                f"x.ndim={x_t.ndim} must be > breadth_dim={bdim}; shape={tuple(x_t.shape)}"
            )
        n_active = int(x_t.shape[bdim])
        if n_active < 1:
            raise BucketedCUDAGraphError6(f"n_active must be >= 1, got {n_active}")

        vm: Tensor | None = None
        if valid_mask is not None:
            vm = _require_bool_mask_6(valid_mask, "valid_mask", (n_active,), device=x_t.device)

        checked_extras: list[Tensor] = []
        for idx, ext in enumerate(extra_inputs):
            if not isinstance(ext, Tensor):
                raise TypeError(f"extra_inputs[{idx}] must be Tensor, got {type(ext).__name__}")
            if ext.device != x_t.device:
                raise ValueError(
                    f"extra_inputs[{idx}] device {ext.device} != x.device {x_t.device}"
                )
            if ext.ndim <= bdim or int(ext.shape[bdim]) != n_active:
                raise ValueError(
                    f"extra_inputs[{idx}] shape {tuple(ext.shape)} must match n_active={n_active} "
                    f"on dim={bdim}"
                )
            if self.cfg.enforce_strict_fp32 and (ext.is_floating_point() or ext.is_complex()):
                _require_strict_fp_tensor_6(ext, f"extra_inputs[{idx}]", allow_fp64=True)
            checked_extras.append(ext)
        return x_t, vm, tuple(checked_extras), n_active

    def _allocate_padded_buffer(self, src: Tensor, bucket_n: int) -> Tensor:
        bdim = self.cfg.breadth_dim
        padded_shape = list(src.shape)
        padded_shape[bdim] = bucket_n
        return torch.zeros(
            padded_shape,
            dtype=src.dtype,
            device=src.device,
            requires_grad=bool(src.requires_grad),
        )

    def _copy_into_static_slots(
        self,
        entry: _BucketGraphEntry6,
        x: Tensor,
        valid_mask: Tensor | None,
        extra_inputs: tuple[Tensor, ...],
        n_active: int,
    ) -> None:
        bdim = self.cfg.breadth_dim
        bucket_n = entry.bucket_n
        with torch.no_grad():
            entry.static_x.narrow(bdim, 0, n_active).copy_(x)
            if self.cfg.zero_fill_padded_slots and n_active < bucket_n:
                entry.static_x.narrow(bdim, n_active, bucket_n - n_active).zero_()
            if entry.static_x.requires_grad:
                entry.static_x.grad = None

            if valid_mask is None:
                entry.static_valid_mask[:n_active].fill_(True)
            else:
                entry.static_valid_mask[:n_active].copy_(valid_mask)
            if n_active < bucket_n:
                entry.static_valid_mask[n_active:].fill_(False)

            for dst_ext, src_ext in zip(entry.static_extras, extra_inputs, strict=True):
                dst_ext.narrow(bdim, 0, n_active).copy_(src_ext)
                if self.cfg.zero_fill_padded_slots and n_active < bucket_n:
                    dst_ext.narrow(bdim, n_active, bucket_n - n_active).zero_()
                if dst_ext.requires_grad:
                    dst_ext.grad = None

    def _invoke_step_fn(
        self,
        x_in: Tensor,
        valid_mask: Tensor,
        extra_inputs: tuple[Tensor, ...],
    ) -> Tensor:
        with torch.amp.autocast(device_type=_autocast_device_type_6(x_in), enabled=False):
            out = self.step_fn(x_in, valid_mask, *extra_inputs)
        if not isinstance(out, Tensor):
            raise BucketedCUDAGraphError6(
                f"step_fn must return a torch.Tensor, got {type(out).__name__}"
            )
        if self.cfg.enforce_strict_fp32 and (out.is_floating_point() or out.is_complex()):
            _require_strict_fp_tensor_6(out, "step_fn_output", allow_fp64=True)
        return out

    def _slice_output(self, full_out: Tensor, *, bucket_n: int, n_active: int) -> Tensor:
        bdim = self.cfg.breadth_dim
        if full_out.ndim > bdim and int(full_out.shape[bdim]) == bucket_n:
            sliced = full_out.narrow(bdim, 0, n_active)
        else:
            sliced = full_out
        return sliced.clone() if self.cfg.clone_output else sliced

    def _capture_bucket(
        self,
        bucket_n: int,
        x: Tensor,
        valid_mask: Tensor | None,
        extra_inputs: tuple[Tensor, ...],
        n_active: int,
        sig: tuple[Any, ...],
    ) -> _BucketGraphEntry6:
        static_x = self._allocate_padded_buffer(x, bucket_n)
        static_vm = torch.zeros((bucket_n,), dtype=torch.bool, device=x.device)
        static_extras = tuple(self._allocate_padded_buffer(ext, bucket_n) for ext in extra_inputs)

        entry = _BucketGraphEntry6(
            bucket_n=bucket_n,
            static_x=static_x,
            static_valid_mask=static_vm,
            static_extras=static_extras,
            static_output=static_x,
            graph=None,
            signature=sig,
        )
        self._copy_into_static_slots(entry, x, valid_mask, extra_inputs, n_active)

        if x.device.type == "cuda" and torch.cuda.is_available():  # pragma: no cover - GPU path
            param_snaps: list[tuple[Tensor, Tensor, Tensor | None]] = []
            buf_snaps: list[tuple[Tensor, Tensor]] = []
            opt_state_snap: dict[str, Any] | None = None
            if self.cfg.inplace_weight_step:
                if self.model is not None:
                    with torch.no_grad():
                        param_snaps = [
                            (
                                p,
                                p.detach().clone(),
                                p.grad.detach().clone() if p.grad is not None else None,
                            )
                            for p in self.model.parameters()
                        ]
                        buf_snaps = [(b, b.detach().clone()) for b in self.model.buffers()]
                if self.optimizer is not None:
                    opt_state_snap = {
                        "param_groups": [dict(g) for g in self.optimizer.param_groups],
                        "state": {
                            k: {
                                sk: (sv.detach().clone() if isinstance(sv, Tensor) else sv)
                                for sk, sv in v.items()
                            }
                            for k, v in self.optimizer.state.items()
                        },
                    }

            side_stream = torch.cuda.Stream(device=x.device)
            cur_stream = torch.cuda.current_stream(device=x.device)
            side_stream.wait_stream(cur_stream)
            with torch.cuda.stream(side_stream):
                with ZeroHostSyncGuard6(fail_closed=self.cfg.enforce_zero_host_sync):
                    for _ in range(self.cfg.warmup_steps):
                        _ = self._invoke_step_fn(
                            entry.static_x, entry.static_valid_mask, entry.static_extras
                        )
            cur_stream.wait_stream(side_stream)

            if self.cfg.inplace_weight_step:
                with torch.no_grad():
                    for p_live, p_snap, g_snap in param_snaps:
                        p_live.copy_(p_snap)
                        if g_snap is not None and p_live.grad is not None:
                            p_live.grad.copy_(g_snap)
                        elif g_snap is None and p_live.grad is not None:
                            p_live.grad.zero_()
                    for b_live, b_snap in buf_snaps:
                        b_live.copy_(b_snap)
                    if self.optimizer is not None and opt_state_snap is not None:
                        snap_states = opt_state_snap["state"]
                        for k, live_st in self.optimizer.state.items():
                            if not isinstance(live_st, dict):
                                continue
                            v_snap = snap_states.get(k)
                            if isinstance(v_snap, dict):
                                for sk, sv in v_snap.items():
                                    if isinstance(sv, Tensor) and isinstance(
                                        live_st.get(sk), Tensor
                                    ):
                                        live_st[sk].copy_(sv)
                                    else:
                                        live_st[sk] = sv
                            else:
                                # Lazily allocated during warmup: reset in-place to preserve
                                # static tensor addresses for CUDA Graph capture.
                                for sk, lv in list(live_st.items()):
                                    if isinstance(lv, Tensor):
                                        lv.zero_()
                                    elif isinstance(lv, (int, float)) and not isinstance(lv, bool):
                                        live_st[sk] = 0

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side_stream):
                with ZeroHostSyncGuard6(fail_closed=self.cfg.enforce_zero_host_sync):
                    static_out = self._invoke_step_fn(
                        entry.static_x, entry.static_valid_mask, entry.static_extras
                    )
            cur_stream.wait_stream(side_stream)
            entry.static_output = static_out
            entry.graph = graph
        else:
            with ZeroHostSyncGuard6(fail_closed=self.cfg.enforce_zero_host_sync):
                static_out = self._invoke_step_fn(
                    entry.static_x, entry.static_valid_mask, entry.static_extras
                )
            entry.static_output = static_out
            entry.graph = None

        self.capture_count += 1
        self._cache[bucket_n] = entry
        return entry

    def __call__(
        self,
        x: Tensor,
        valid_mask: Tensor | None = None,
        *extra_inputs: Tensor,
    ) -> Tensor:
        """Execute `step_fn` under static bucketed CUDA Graph (or clean CPU/OFF passthrough)."""
        x_t, vm, extras, n_active = self._validate_call_inputs(x, valid_mask, extra_inputs)
        if self.cfg.enforce_strict_fp32:
            assert_strict_ieee_fp32_runtime_6(x_t.device)

        if not self.cfg.enabled:
            if self.cfg.enforce_strict_fp32:
                _validate_model_strict_fp32_6(self.model)
            vm_eff = (
                vm
                if vm is not None
                else torch.ones((n_active,), dtype=torch.bool, device=x_t.device)
            )
            return self._invoke_step_fn(x_t, vm_eff, extras)

        if torch.is_grad_enabled() and not self.cfg.inplace_weight_step:
            if x_t.requires_grad or any(ext.requires_grad for ext in extras):
                raise BucketedCUDAGraphError6(
                    "STATIC_GRAPH_INPUT_GRAD_SEVERED: inputs with requires_grad=True are "
                    "forbidden when inplace_weight_step=False because copying into static "
                    "buffers detaches caller input gradients; use inplace_weight_step=True "
                    "for full fwd+bwd+opt steps or enabled=False for eager autograd."
                )

        bucket_n = self.select_bucket(n_active)
        cur_sig = self._build_global_signature(x_t, extras)
        if self._last_global_sig is None or cur_sig != self._last_global_sig:
            if self.cfg.enforce_strict_fp32:
                _validate_model_strict_fp32_6(self.model)
            if self._last_global_sig is not None:
                self.invalidate()
        self._last_global_sig = cur_sig

        entry = self._cache.get(bucket_n)
        is_cold_capture = entry is None or entry.signature != cur_sig
        if is_cold_capture:
            if entry is not None:
                self.invalidation_count += 1
            # Cold CUDA Graph capture legitimately invokes `torch.cuda.synchronize()` inside
            # `torch.cuda.graph.__enter__()` (CUDA stream-capture precondition); keep the
            # hot-path zero-host-sync guard strictly on graph replay and buffer copy/slicing.
            entry = self._capture_bucket(bucket_n, x_t, vm, extras, n_active, cur_sig)

        guard = ZeroHostSyncGuard6(fail_closed=self.cfg.enforce_zero_host_sync)
        with guard:
            if is_cold_capture:
                if entry.graph is not None:  # pragma: no cover - GPU replay after capture
                    entry.graph.replay()
                    entry.replays += 1
                    self.replay_count += 1
            else:
                self._copy_into_static_slots(entry, x_t, vm, extras, n_active)
                if entry.graph is not None:  # pragma: no cover - GPU path
                    entry.graph.replay()
                else:
                    entry.static_output = self._invoke_step_fn(
                        entry.static_x, entry.static_valid_mask, entry.static_extras
                    )
                entry.replays += 1
                self.replay_count += 1

            out = self._slice_output(entry.static_output, bucket_n=bucket_n, n_active=n_active)

        if self.cfg.inplace_weight_step and self.model is not None:
            refreshed_sig = self._build_global_signature(x_t, extras)
            for cached_entry in self._cache.values():
                if cached_entry.signature[:-1] == refreshed_sig[:-1]:
                    cached_entry.signature = refreshed_sig
            self._last_global_sig = refreshed_sig

        return out

    def verify_padded_slot_zero_bleed(
        self,
        x: Tensor,
        valid_mask: Tensor | None = None,
        *extra_inputs: Tensor,
        poison_value: float = 500.0,
    ) -> dict[str, Any]:
        """Prove `padded_slot_max_bleed == 0.0` under both stale-buffer & live-slot poisoning."""
        _require_float_6(poison_value, "poison_value")
        x_t, vm, extras, n_active = self._validate_call_inputs(x, valid_mask, extra_inputs)
        bucket_n = self.select_bucket(n_active)
        if not self.cfg.enabled:
            out_off = self(x_t, vm, *extras)
            return {
                "bucket_n": bucket_n,
                "n_active": n_active,
                "padded_slot_max_bleed": 0.0,
                "zero_ulp_bleed_free": True,
                "output_shape": tuple(out_off.shape),
            }

        out_clean = self(x_t, vm, *extras).detach().clone()
        entry = self._cache[bucket_n]
        bdim = self.cfg.breadth_dim

        with torch.no_grad():
            if n_active < bucket_n:
                entry.static_x.narrow(bdim, n_active, bucket_n - n_active).fill_(
                    float(poison_value)
                )
        out_after_stale_poison = self(x_t, vm, *extras).detach().clone()
        stale_diff = float((out_clean - out_after_stale_poison).abs().max().item())
        stale_exact = _tensor_bitwise_zero_ulp_equal_6(out_clean, out_after_stale_poison)

        x_pad_poison = self._allocate_padded_buffer(x_t, bucket_n)
        vm_pad = torch.zeros((bucket_n,), dtype=torch.bool, device=x_t.device)
        extras_pad: list[Tensor] = []
        with torch.no_grad():
            x_pad_poison.narrow(bdim, 0, n_active).copy_(x_t)
            if n_active < bucket_n:
                x_pad_poison.narrow(bdim, n_active, bucket_n - n_active).fill_(float(poison_value))
            if vm is None:
                vm_pad[:n_active].fill_(True)
            else:
                vm_pad[:n_active].copy_(vm)
            for ext in extras:
                ep = self._allocate_padded_buffer(ext, bucket_n)
                ep.narrow(bdim, 0, n_active).copy_(ext)
                if n_active < bucket_n and ext.is_floating_point():
                    ep.narrow(bdim, n_active, bucket_n - n_active).fill_(float(poison_value))
                extras_pad.append(ep)
        out_live_full = self._invoke_step_fn(x_pad_poison, vm_pad, tuple(extras_pad))
        out_live_poison = self._slice_output(
            out_live_full, bucket_n=bucket_n, n_active=n_active
        ).detach()
        live_diff = float((out_clean - out_live_poison).abs().max().item())
        live_exact = _tensor_bitwise_zero_ulp_equal_6(out_clean, out_live_poison)

        finite_diffs = math.isfinite(stale_diff) and math.isfinite(live_diff)
        max_bleed = max(stale_diff, live_diff) if finite_diffs else float("inf")
        bleed_free = bool(finite_diffs and max_bleed == 0.0 and stale_exact and live_exact)
        if not bleed_free:
            raise BucketedCUDAGraphError6(
                f"PADDED_SLOT_BLEED_DETECTED: bucket={bucket_n}, n_active={n_active}, "
                f"stale_diff={stale_diff}, live_diff={live_diff}"
            )
        return {
            "bucket_n": bucket_n,
            "n_active": n_active,
            "padded_slot_max_bleed": max_bleed,
            "stale_buffer_bleed": stale_diff,
            "live_poison_bleed": live_diff,
            "zero_ulp_bleed_free": bleed_free,
            "output_shape": tuple(out_clean.shape),
        }

    def verify_eager_vs_graph_zero_ulp(
        self,
        x: Tensor,
        valid_mask: Tensor | None = None,
        *extra_inputs: Tensor,
        replay_checks: int = 2,
        poison_value: float = 500.0,
    ) -> tuple[Tensor, BucketedGraphParityReport6]:
        """Prove `0-ULP` eager-vs-graph bitwise parity, `0` host syncs, & `0.0` padded bleed."""
        _require_int_6(replay_checks, "replay_checks", min_val=1, max_val=16)
        x_t, vm, extras, n_active = self._validate_call_inputs(x, valid_mask, extra_inputs)
        if not self.cfg.enabled:
            out_off = self(x_t, vm, *extras)
            return out_off, BucketedGraphParityReport6(
                mode="disabled",
                bucket_n=n_active,
                n_active=n_active,
                passed=True,
                zero_ulp_exact=True,
                max_abs_diff=0.0,
                padded_slot_max_bleed=0.0,
                hot_path_host_syncs=0,
                sync_counts={},
                output_shape=tuple(out_off.shape),
                output_dtype=str(out_off.dtype),
            )

        bucket_n = self.select_bucket(n_active)
        bdim = self.cfg.breadth_dim
        x_pad = self._allocate_padded_buffer(x_t, bucket_n)
        vm_pad = torch.zeros((bucket_n,), dtype=torch.bool, device=x_t.device)
        extras_pad: list[Tensor] = []
        with torch.no_grad():
            x_pad.narrow(bdim, 0, n_active).copy_(x_t)
            if vm is None:
                vm_pad[:n_active].fill_(True)
            else:
                vm_pad[:n_active].copy_(vm)
            for ext in extras:
                ep = self._allocate_padded_buffer(ext, bucket_n)
                ep.narrow(bdim, 0, n_active).copy_(ext)
                extras_pad.append(ep)

        eager_full = self._invoke_step_fn(x_pad, vm_pad, tuple(extras_pad))
        eager_ref = self._slice_output(eager_full, bucket_n=bucket_n, n_active=n_active).detach()

        # Ensure one-time cold bucket capture runs outside the hot-path replay sync guard,
        # then verify strictly zero host syncs across all `replay_checks` hot-path replays.
        cur_sig_v = self._build_global_signature(x_t, extras)
        cached_v = self._cache.get(bucket_n)
        if cached_v is None or cached_v.signature != cur_sig_v:
            _ = self(x_t, vm, *extras)

        sync_guard = ZeroHostSyncGuard6(fail_closed=self.cfg.enforce_zero_host_sync)
        graph_out: Tensor | None = None
        with sync_guard:
            for _ in range(replay_checks):
                graph_out = self(x_t, vm, *extras)
        if graph_out is None:
            raise BucketedCUDAGraphError6("No graph output produced during parity verification.")

        max_diff = float((eager_ref - graph_out.detach()).abs().max().item())
        zero_ulp = _tensor_bitwise_zero_ulp_equal_6(eager_ref, graph_out)
        bleed_rep = self.verify_padded_slot_zero_bleed(x_t, vm, *extras, poison_value=poison_value)
        max_bleed = float(bleed_rep["padded_slot_max_bleed"])
        mode: Literal["cuda_graph", "cpu_passthrough", "disabled"] = (
            "cuda_graph"
            if (x_t.device.type == "cuda" and torch.cuda.is_available())
            else "cpu_passthrough"
        )
        passed = bool(
            math.isfinite(max_diff)
            and zero_ulp
            and max_diff == 0.0
            and max_bleed == 0.0
            and sync_guard.total_syncs == 0
        )
        if not passed:
            raise BucketedCUDAGraphError6(
                f"EAGER_VS_GRAPH_PARITY_FAILED: zero_ulp={zero_ulp}, max_diff={max_diff}, "
                f"max_bleed={max_bleed}, syncs={sync_guard.counts}"
            )
        return graph_out, BucketedGraphParityReport6(
            mode=mode,
            bucket_n=bucket_n,
            n_active=n_active,
            passed=passed,
            zero_ulp_exact=zero_ulp,
            max_abs_diff=max_diff,
            padded_slot_max_bleed=max_bleed,
            hot_path_host_syncs=sync_guard.total_syncs,
            sync_counts=dict(sync_guard.counts),
            output_shape=tuple(graph_out.shape),
            output_dtype=str(graph_out.dtype),
        )


# ---------------------------------------------------------------------------
# 3. Module-Level AST Self-Audit Helper (Mirrors `test_strict_fp32_ptx_gate`)
# ---------------------------------------------------------------------------

_BANNED_TL_OPS_6: frozenset[str] = frozenset({"rsqrt", "sqrt", "exp", "exp2", "erf", "cos", "sin"})
_BANNED_LIBDEV_OPS_6: frozenset[str] = frozenset(
    {"exp", "exp2", "expm1", "cos", "sin", "hypot", "erfc", "normcdf", "normcdfinv"}
)
_BANNED_ATOMIC_OPS_6: frozenset[str] = frozenset(
    {"scatter_add_", "scatter_add", "index_add_", "index_add", "scatter_reduce_", "atomic_add"}
)


def audit_wave6_module_ast(source_path: Path | None = None) -> dict[str, Any]:
    """Verify strict AST compliance: `0` bare asserts, `100%` reflect_ftz=False & IEEE tl.dot."""
    path = Path(__file__).resolve() if source_path is None else Path(source_path).resolve()
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))

    jit_kernels: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                dec_s = ast.unparse(dec)
                if "jit" in dec_s or "autotune" in dec_s:
                    jit_kernels.add(node.name)

    violations: dict[str, list[Any]] = {
        "bare_asserts": [],
        "missing_reflect_ftz_false": [],
        "non_ieee_tl_dot": [],
        "banned_tl_ops": [],
        "banned_libdevice_ops": [],
        "atomic_ops": [],
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            violations["bare_asserts"].append(node.lineno)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Subscript):
                base = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                if base in jit_kernels:
                    ftz_kw = next(
                        (kw for kw in node.keywords if kw.arg == "enable_reflect_ftz"), None
                    )
                    if ftz_kw is None or not (
                        isinstance(ftz_kw.value, ast.Constant) and ftz_kw.value.value is False
                    ):
                        violations["missing_reflect_ftz_false"].append((node.lineno, base))
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                val = node.func.value
                if attr in _BANNED_ATOMIC_OPS_6:
                    violations["atomic_ops"].append((node.lineno, attr))
                if isinstance(val, ast.Name) and val.id == "tl":
                    if attr == "dot":
                        prec_kw = next(
                            (kw for kw in node.keywords if kw.arg == "input_precision"), None
                        )
                        if prec_kw is None or not (
                            isinstance(prec_kw.value, ast.Constant)
                            and prec_kw.value.value == "ieee"
                        ):
                            violations["non_ieee_tl_dot"].append(node.lineno)
                    if attr in _BANNED_TL_OPS_6:
                        violations["banned_tl_ops"].append((node.lineno, f"tl.{attr}"))
                if (
                    isinstance(val, ast.Attribute)
                    and val.attr == "math"
                    and isinstance(val.value, ast.Name)
                    and val.value.id == "tl"
                    and attr in _BANNED_TL_OPS_6
                ):
                    violations["banned_tl_ops"].append((node.lineno, f"tl.math.{attr}"))
                if (
                    isinstance(val, ast.Name)
                    and "libdevice" in val.id
                    and attr in _BANNED_LIBDEV_OPS_6
                ):
                    violations["banned_libdevice_ops"].append((node.lineno, f"{val.id}.{attr}"))

    active = {k: v for k, v in violations.items() if v}
    if active:
        raise Wave6PTXAuditError(
            f"WAVE6_AST_AUDIT_FAILED ({path.name}): {json.dumps(active, sort_keys=True)}"
        )
    return {
        "file": str(path.name),
        "ast_clean": True,
        "jit_kernels_found": sorted(jit_kernels),
        "violations": {},
    }


__all__ = [
    "BLACKWELL_CONTINGENCY_ARCH_6",
    "BLACKWELL_TARGET_ARCH_6",
    "CANONICAL_BREADTH_BUCKETS_6",
    "FLASH32_BLOCK_M_6",
    "FLASH32_BLOCK_N_6",
    "FLASH32_STEP_D_6",
    "MAX_STATIC_BUCKETS_6",
    "SM120_MAX_REGS_PER_THREAD_TARGET_6",
    "SM120_TWO_CTA_SMEM_LIMIT_BYTES_6",
    "BucketedCUDAGraphConfig6",
    "BucketedCUDAGraphError6",
    "BucketedGraphParityReport6",
    "FlashAttention32x32Config6",
    "FlashAttention32x32StrictFP32Module6",
    "StaticBucketedCUDAGraphRunner6",
    "Wave6PTXAuditError",
    "Wave6PrecisionError",
    "ZeroHostSyncGuard6",
    "assert_ptx_strict_ieee_fp32_6",
    "assert_strict_ieee_fp32_runtime_6",
    "audit_wave6_module_ast",
    "compile_and_audit_wave6_flash32_ptx",
    "enforce_strict_ieee_fp32_runtime_6",
    "fused_flash_attn_32x32_strict_fp32",
    "reference_flash_attn_32x32_fp64",
]

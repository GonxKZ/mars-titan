"""Pure IEEE-754 FP32 Blackwell Triton Kernels for Causal ``T-SSA`` & FM-8 ``CS-SSA``.

Implements Commit 3B Priority #1 (`K-C3-2`) for dual Blackwell silicon targets:
- **Target A:** NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 188 SMs, 96 GB GDDR7 ECC,
  1,597 GB/s, 120.0 TFLOPS pure IEEE FP32, ridge = 75.14 FLOP/B, `max_parallel=2`
  -> 94 SMs & <= 42 GB/slot).
- **Target B:** NVIDIA GB10 (`sm_121`, 48 SMs, 128 GB unified LPDDR5X / 54 GB safe budget,
  273 GB/s, 31.0 TFLOPS pure IEEE FP32, ridge = 113.55 FLOP/B).

Absolute V15 #1934 Precision & Isolation Guarantees:
1. Strict IEEE-754 ``torch.float32`` inputs/outputs and ``tl.dot(..., input_precision="ieee")``
   everywhere (zero sub-FP32 reduced precision, zero TF32, zero active mixed-precision context).
2. FlashAttention-2 online max-rescaled softmax forward + zero-atomic analytical backward
   (``torch.autograd.Function``) without materializing the ``O(T^2)`` or ``O(N^2)`` matrix in HBM.
3. Exact ``0.000e+00`` future isolation in ``T-SSA`` (forward & backward) and exact ``0.000e+00``
   cross-partition ``FM-8`` isolation in ``CS-SSA`` (forward & backward).
4. Deterministic pure-IEEE-FP32/FP64 CPU fallback (``backend="auto" | "triton" | "cpu"``) and
   standalone independent FP64 reference oracles for differential parity testing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments without Triton
    triton = None
    tl = None
    libdevice = None
    _HAS_TRITON = False

BackendMode = Literal["auto", "triton", "cpu"]

# Hardware dynamic shared-memory ceiling on both Blackwell sm_120 (GB202) and sm_121 (GB10)
MAX_DYNAMIC_SMEM_BYTES_SM12X: int = 98_304  # 96 KiB safe ceiling (< 100 KiB opt-in limit)

_SIGNED_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


@dataclass(frozen=True)
class BlackwellTargetSpec:
    """Verified hardware specification for V15 dual Blackwell deployment targets."""

    name: str
    arch: str
    compute_capability: tuple[int, int]
    sm_count: int
    vram_gb: float
    bandwidth_gbs: float
    fp32_ieee_tflops: float
    ridge_flop_per_byte: float
    max_dynamic_smem_bytes: int
    l2_cache_mb: float
    max_parallel_slots: int
    per_slot_sm_budget: int
    per_slot_vram_gb: float


BLACKWELL_TARGET_SPECS: dict[str, BlackwellTargetSpec] = {
    "RTX_5050_SM120": BlackwellTargetSpec(
        name="NVIDIA GeForce RTX 5050 Laptop GPU",
        arch="sm_120",
        compute_capability=(12, 0),
        sm_count=20,
        vram_gb=8.0,
        bandwidth_gbs=384.0,
        fp32_ieee_tflops=13.63,
        ridge_flop_per_byte=13_630.0 / 384.0,
        max_dynamic_smem_bytes=MAX_DYNAMIC_SMEM_BYTES_SM12X,
        l2_cache_mb=24.0,
        max_parallel_slots=1,
        per_slot_sm_budget=20,
        per_slot_vram_gb=6.5,
    ),
    "RTX_PRO_6000_SM120": BlackwellTargetSpec(
        name="NVIDIA RTX PRO 6000 Blackwell",
        arch="sm_120",
        compute_capability=(12, 0),
        sm_count=188,
        vram_gb=96.0,
        bandwidth_gbs=1597.0,
        fp32_ieee_tflops=120.0,
        ridge_flop_per_byte=120_000.0 / 1597.0,
        max_dynamic_smem_bytes=MAX_DYNAMIC_SMEM_BYTES_SM12X,
        l2_cache_mb=128.0,
        max_parallel_slots=2,
        per_slot_sm_budget=94,
        per_slot_vram_gb=42.0,
    ),
    "B200_SM100": BlackwellTargetSpec(
        name="NVIDIA B200 (A4 Contingency)",
        arch="sm_100",
        compute_capability=(10, 0),
        sm_count=148,
        vram_gb=180.0,
        bandwidth_gbs=7700.0,
        fp32_ieee_tflops=75.0,
        ridge_flop_per_byte=75_000.0 / 7700.0,
        max_dynamic_smem_bytes=227 * 1024,
        l2_cache_mb=96.0,
        max_parallel_slots=1,
        per_slot_sm_budget=148,
        per_slot_vram_gb=160.0,
    ),
    "GB10_SM121": BlackwellTargetSpec(
        name="NVIDIA GB10",
        arch="sm_121",
        compute_capability=(12, 1),
        sm_count=48,
        vram_gb=128.0,
        bandwidth_gbs=273.0,
        fp32_ieee_tflops=31.0,
        ridge_flop_per_byte=31_000.0 / 273.0,
        max_dynamic_smem_bytes=MAX_DYNAMIC_SMEM_BYTES_SM12X,
        l2_cache_mb=24.0,
        max_parallel_slots=1,
        per_slot_sm_budget=48,
        per_slot_vram_gb=54.0,
    ),
}


def _iter_fp32_precision_backends() -> tuple[tuple[str, Any], ...]:
    """Return PyTorch backend objects exposing the ``fp32_precision`` knob (PyTorch 2.x)."""
    be = torch.backends
    items: list[tuple[str, Any]] = [("backends", be)]
    mkldnn_be = getattr(be, "mkldnn", None)
    if mkldnn_be is not None:
        items.append(("mkldnn", mkldnn_be))
        for sub in ("matmul", "conv", "rnn"):
            sub_obj = getattr(mkldnn_be, sub, None)
            if sub_obj is not None:
                items.append((f"mkldnn.{sub}", sub_obj))
    cudnn_be = getattr(be, "cudnn", None)
    if cudnn_be is not None:
        items.append(("cudnn", cudnn_be))
        for sub in ("conv", "rnn"):
            sub_obj = getattr(cudnn_be, sub, None)
            if sub_obj is not None:
                items.append((f"cudnn.{sub}", sub_obj))
    cuda_be = getattr(be, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        items.append(("cuda.matmul", matmul_be))
    return tuple(items)


def enforce_strict_ieee_fp32() -> None:
    """Explicitly configure PyTorch runtime for strict IEEE-754 FP32 (V15 #1934)."""
    torch.set_default_dtype(torch.float32)
    for _name, obj in _iter_fp32_precision_backends():
        try:
            obj.fp32_precision = "ieee"
        except (AttributeError, RuntimeError):
            continue
    try:
        torch.set_float32_matmul_precision("highest")
    except RuntimeError as exc:
        raise RuntimeError(f"V15 #1934 precision enforcement failed: {exc}") from exc
    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        try:
            matmul_be.allow_tf32 = False
        except AttributeError:
            matmul_be = None
        except RuntimeError as exc:
            raise RuntimeError(f"V15 #1934 precision enforcement failed: {exc}") from exc
    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None:
        try:
            cudnn_be.allow_tf32 = False
        except AttributeError:
            cudnn_be = None
        except RuntimeError as exc:
            raise RuntimeError(f"V15 #1934 precision enforcement failed: {exc}") from exc
    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    if mkldnn_be is not None:
        # Only write mkldnn.allow_tf32 when truthy: non-XPU builds emit a UserWarning on write.
        try:
            mk_tf32 = bool(mkldnn_be.allow_tf32)
        except AttributeError:
            mk_tf32 = False
        except RuntimeError:
            mk_tf32 = True
        if mk_tf32:
            mkldnn_be.allow_tf32 = False


def assert_strict_ieee_fp32_runtime(device: torch.device | str | None = None) -> None:
    """Fail closed under active mixed-precision context or non-IEEE FP32 mode (#1934)."""
    if device is not None:
        if type(device) is str:
            device = torch.device(device)
        elif not isinstance(device, torch.device):
            raise TypeError(
                f"device must be a torch.device, plain str, or None; got {type(device).__name__}"
            )
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "V15 #1934 precision violation: active mixed-precision context is forbidden; "
            "pure IEEE FP32 is mandatory."
        )
    if device is not None and device.type not in ("cpu", "cuda"):
        if torch.is_autocast_enabled(device.type):
            raise RuntimeError(
                f"V15 #1934 precision violation: active mixed-precision context on {device.type!r}."
            )

    # Check new-API fp32_precision knobs BEFORE legacy getters (wraps PyTorch 2.14 mixed-API errors)
    for label, obj in _iter_fp32_precision_backends():
        try:
            fp32_prec = obj.fp32_precision
        except AttributeError:
            continue
        except RuntimeError as exc:
            raise RuntimeError(
                f"V15 #1934 precision violation reading {label}.fp32_precision: {exc}"
            ) from exc
        if fp32_prec is not None and str(fp32_prec).lower() not in ("ieee", "none"):
            raise RuntimeError(
                f"V15 #1934 precision violation: {label}.fp32_precision={fp32_prec!r} is forbidden."
            )

    try:
        matmul_prec = torch.get_float32_matmul_precision()
    except RuntimeError as exc:
        raise RuntimeError(
            f"V15 #1934 precision violation: inconsistent float32 matmul precision API ({exc})."
        ) from exc
    if matmul_prec != "highest":
        raise RuntimeError(
            "V15 #1934 precision violation: float32_matmul_precision must be 'highest', "
            f"got {matmul_prec!r}."
        )

    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    cudnn_be = getattr(torch.backends, "cudnn", None)
    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    for label, obj in (
        ("torch.backends.cuda.matmul", matmul_be),
        ("torch.backends.cudnn", cudnn_be),
        ("torch.backends.mkldnn", mkldnn_be),
    ):
        if obj is None:
            continue
        try:
            enabled = bool(obj.allow_tf32)
        except AttributeError:
            continue
        except RuntimeError as exc:
            raise RuntimeError(
                f"V15 #1934 precision violation: inconsistent {label}.allow_tf32 state ({exc})."
            ) from exc
        if enabled:
            raise RuntimeError(
                f"V15 #1934 precision violation: {label}.allow_tf32 is enabled "
                "(forbidden); pure IEEE FP32 is mandatory."
            )

    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        raise RuntimeError(
            "V15 #1934 precision violation: default dtype must be IEEE FP32/FP64, "
            f"got {torch.get_default_dtype()}."
        )


def _assert_strict_fp32_tensor(x: Any, name: str) -> Tensor:
    """Validate strictly ``torch.float32`` tensor (rejects all sub-FP32/int/bool per #1934)."""
    if not isinstance(x, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    if x.dtype != torch.float32:
        raise TypeError(
            f"{name} violates V15 #1934 strict IEEE FP32 policy: "
            f"expected torch.float32, got {x.dtype}"
        )
    return x


class _StrictFP32BackwardGuardFn(torch.autograd.Function):
    """Identity autograd guard enforcing #1934 runtime + dtype checks inside ``backward()``."""

    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> Tensor:
        assert_strict_ieee_fp32_runtime(grad_out.device)
        return _assert_strict_fp32_tensor(grad_out, "grad_out")


def _attach_strict_fp32_backward_guard(x: Tensor) -> Tensor:
    """Attach fail-closed #1934 backward guard on differentiable fallback outputs (P0-4)."""
    if x.requires_grad:
        guarded: Tensor = _StrictFP32BackwardGuardFn.apply(x)
        return guarded
    return x


def _assert_ieee_float_oracle_tensor(x: Any, name: str) -> Tensor:
    """Validate IEEE FP32 or upward FP64 tensor for reference oracle helpers."""
    if not isinstance(x, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"{name} violates V15 #1934 strict IEEE FP32/FP64 policy: got dtype={x.dtype}"
        )
    return x


def _assert_signed_int_tensor(x: Any, name: str) -> Tensor:
    if not isinstance(x, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    if x.dtype not in _SIGNED_INT_DTYPES:
        raise TypeError(
            f"{name} must have signed integer dtype (rejecting unsigned/bool/float), got {x.dtype}"
        )
    return x


def _assert_bool_mask(x: Any, expected_shape: tuple[int, ...], name: str) -> Tensor:
    if not isinstance(x, Tensor) or x.dtype != torch.bool:
        got = x.dtype if isinstance(x, Tensor) else type(x).__name__
        raise TypeError(f"{name} must be a torch.bool Tensor, got {got}")
    if tuple(x.shape) != expected_shape:
        raise ValueError(f"{name} shape {tuple(x.shape)} != expected {expected_shape}")
    return x


def _resolve_backend(backend: BackendMode, device: torch.device) -> Literal["triton", "cpu"]:
    if backend not in ("auto", "triton", "cpu"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'triton', or 'cpu'")
    if backend == "cpu":
        return "cpu"
    if backend == "triton":
        if not _HAS_TRITON:
            raise RuntimeError("Triton backend requested but triton is not installed.")
        if device.type != "cuda":
            raise RuntimeError(f"Triton backend requires CUDA tensors, got device={device}.")
        return "triton"
    if device.type == "cuda" and _HAS_TRITON:
        return "triton"
    return "cpu"


def _estimate_attn_smem_bytes(block_m: int, block_n: int, block_d: int, num_stages: int) -> int:
    """Estimate Blackwell CTA shared memory footprint for FP32 (4 B/elem) tiled attention.

    Fixed for C4-BW-P1-0 (#2481 / #2475): Triton stages the FULL ``Q`` tile in SMEM for
    scalar IEEE ``tl.dot(..., input_precision="ieee")`` (previously ``q_bytes // 2``
    under-estimated ``HD=128 (64x32, s=2)`` by ``+16,512 B`` -> ``98,432 B`` with mask!).
    Also includes ``2 * block_m * block_n + 1024`` score/mask/reduction staging slack
    (covering ``D=32`` tiles like ``64x64``) so ``actual <= est <= 98,304 B`` across all ``D``.
    """
    kv_stage_bytes = 2 * block_n * block_d * 4
    q_bytes = block_m * block_d * 4
    return int(num_stages * kv_stage_bytes + q_bytes + 2 * block_m * block_n + 1024)


def _estimate_attn_bwd_smem_bytes(block_m: int, block_n: int, block_d: int, num_stages: int) -> int:
    """Conservative Blackwell CTA shared memory estimate for FP32 tiled attention backward."""
    # Backward pipelines 2 operand tiles (Q, dO or K, V) + stationary pair + score scratch + slack
    return int(
        num_stages * 2 * max(block_m, block_n) * block_d * 4
        + 2 * min(block_m, block_n) * block_d * 4
        + block_m * block_n * 4
        + 2048
    )


def _select_csssa_num_splits(
    device: torch.device,
    bsz: int,
    h_q: int,
    n_assets: int,
    *,
    ref_block_m: int = 32,
    target_sm_count: int | None = None,
) -> int:
    """Choose deterministic Split-N factor for K2-CSSSA so small grids saturate sm_120 (188 SMs)."""
    if n_assets < 256 or bsz <= 0 or h_q <= 0:
        return 1
    if target_sm_count is not None:
        sm_count = int(target_sm_count)
    elif device.type == "cuda":
        try:
            sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
        except Exception:
            sm_count = 48
    else:
        return 1
    base_ctas = bsz * h_q * ((n_assets + ref_block_m - 1) // ref_block_m)
    if base_ctas >= sm_count:
        return 1
    for splits in (2, 4):
        if base_ctas * splits >= sm_count and (n_assets // splits) >= 64:
            return splits
    return 4 if (n_assets // 4) >= 64 else 2


# ---------------------------------------------------------------------------
# Blackwell sm_120 & sm_121 Autotune Spaces (<= 96 KiB SMEM Ceiling)
# ---------------------------------------------------------------------------

if _HAS_TRITON:
    _SSA_LOG2E: Any = tl.constexpr(1.4426950408889634)
    _SSA_LN2: Any = tl.constexpr(0.6931471805599453)
    _SSA_GROUP_M: Any = tl.constexpr(8)

    @triton.jit
    def _bit_or_i32(a, b):
        return a | b

    @triton.jit
    def _swizzle_tile_bh(pid_lin, num_tiles, num_bh, GROUP_M: tl.constexpr):
        """GROUP_SIZE_M=8 L2-cache swizzle sharing K/V tiles across concurrent GQA heads."""
        group_size = tl.minimum(GROUP_M, num_tiles)
        num_pid_in_group = group_size * num_bh
        group_id = pid_lin // num_pid_in_group
        first_tile = group_id * group_size
        cur_group = tl.minimum(num_tiles - first_tile, group_size)
        in_group = pid_lin % num_pid_in_group
        pid_tile = first_tile + (in_group % cur_group)
        pid_bh = in_group // cur_group
        return pid_tile, pid_bh

    def _prune_sm12x_attn_configs(
        configs: list[Any], named_args: dict[str, Any], **kwargs: Any
    ) -> list[Any]:
        block_d = int(named_args.get("BLOCK_D", kwargs.get("BLOCK_D", 64)))
        kept: list[Any] = []
        for cfg in configs:
            bm = int(cfg.kwargs["BLOCK_M"])
            bn = int(cfg.kwargs["BLOCK_N"])
            stages = int(cfg.num_stages)
            est = _estimate_attn_smem_bytes(bm, bn, block_d, stages)
            if est <= MAX_DYNAMIC_SMEM_BYTES_SM12X:
                kept.append(cfg)
        if not kept:
            return [triton.Config({"BLOCK_M": 16, "BLOCK_N": 16}, num_warps=4, num_stages=1)]
        return kept

    # Commit 4 zero-spill dual-Blackwell (sm_120/sm_121) forward autotune space:
    # Eliminated legacy (64,64,w=4,s=2) [704-1544B spill], (64,32,w=4,s=3) [464B spill],
    # (32,32,w=4,s=3) [272B spill], and H100 (128,64,w=8,s=4) [>144 KiB SMEM].
    _SM12X_ATTN_FWD_CONFIGS: list[Any] = [
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 16}, num_warps=4, num_stages=1),
    ]

    def _prune_sm12x_attn_bwd_configs(
        configs: list[Any], named_args: dict[str, Any], **kwargs: Any
    ) -> list[Any]:
        block_d = int(named_args.get("BLOCK_D", kwargs.get("BLOCK_D", 64)))
        kept: list[Any] = []
        for cfg in configs:
            bm = int(cfg.kwargs["BLOCK_M"])
            bn = int(cfg.kwargs["BLOCK_N"])
            stages = int(cfg.num_stages)
            est = _estimate_attn_bwd_smem_bytes(bm, bn, block_d, stages)
            if est <= MAX_DYNAMIC_SMEM_BYTES_SM12X:
                kept.append(cfg)
        if not kept:
            return [triton.Config({"BLOCK_M": 16, "BLOCK_N": 16}, num_warps=4, num_stages=1)]
        return kept

    # Includes (32, 32, w=8, s=1) (~69 KiB @ HD=128) so HD=128 bwd is NOT starved down to 16x32!
    _SM12X_ATTN_BWD_CONFIGS: list[Any] = [
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 16}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 16}, num_warps=4, num_stages=1),
    ]

    @triton.jit
    def _ssa_exp2_rn_f32(x):
        """Strict IEEE-754 FP32 2**x via fma.rn.f32 + split power-of-2 scale (zero .ftz/.approx)."""
        xc = tl.minimum(tl.maximum(x, -149.0), 128.0)
        kf = libdevice.rint(xc)
        r = libdevice.mul_rn(libdevice.add_rn(xc, -kf), 0.6931471824645996)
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
        y = libdevice.mul_rn(libdevice.mul_rn(p, s1), s2)
        y = tl.where(x >= 128.0, float("inf"), y)
        y = tl.where(x <= -150.0, 0.0, y)
        return tl.where(x == x, y, x)

    @triton.jit
    def _ssa_tanh_rn_f32(x):
        """Strict IEEE-754 FP32 tanh(x) via _ssa_exp2_rn_f32 + div.rn.f32 (zero .ftz/.approx)."""
        ax = tl.abs(x)
        e = _ssa_exp2_rn_f32(libdevice.mul_rn(tl.minimum(ax, 10.0), -2.885390043258667))
        t = libdevice.div_rn(libdevice.add_rn(1.0, -e), libdevice.add_rn(1.0, e))
        t = tl.where(ax >= 9.010913848876953, 1.0, t)
        t_sm = libdevice.fma_rn(
            libdevice.mul_rn(ax, libdevice.mul_rn(ax, ax)), -0.3333333432674408, ax
        )
        t = tl.where(ax < 0.0009765625, t_sm, t)
        res = tl.where(x < 0.0, -t, t)
        return tl.where(x == x, res, x)

    # -----------------------------------------------------------------------
    # Kernel 1A: Pure IEEE FP32 Causal T-SSA Forward & Zero-Atomic Backward
    # -----------------------------------------------------------------------

    @triton.autotune(
        configs=_SM12X_ATTN_FWD_CONFIGS,
        key=["T_BUCKET", "BLOCK_D", "HAS_MASK", "USE_SOFTCAP", "USE_WINDOW"],
        prune_configs_by={"early_config_prune": _prune_sm12x_attn_configs},
    )
    @triton.jit
    def _tssa_causal_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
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
        stride_mb,
        stride_mt,
        stride_ob,
        stride_oh,
        stride_ot,
        stride_od,
        stride_lb,
        stride_lh,
        stride_lt,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        NUM_BH,
        T,
        T_BUCKET: tl.constexpr,
        D: tl.constexpr,
        SM_SCALE,
        SOFTCAP,
        WINDOW_SIZE,
        HAS_MASK: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        USE_WINDOW: tl.constexpr,
        ASSUME_FINITE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        num_m = tl.cdiv(T, BLOCK_M)
        pid_m_raw, pid_bh = _swizzle_tile_bh(tl.program_id(0), num_m, NUM_BH, _SSA_GROUP_M)
        # Reverse-causal LPT schedule: longest causal tiles (pid_m = num_m - 1) start in wave 1!
        pid_m = num_m - 1 - pid_m_raw
        b_idx = pid_bh // H_Q
        h_q = pid_bh % H_Q
        h_kv = h_q // GQA_GROUP

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        m_in_bounds = offs_m < T
        d_in_bounds = offs_d < D

        if HAS_MASK:
            q_valid = m_in_bounds & (
                tl.load(
                    mask_ptr + b_idx * stride_mb + offs_m * stride_mt, mask=m_in_bounds, other=0
                )
                != 0
            )
        else:
            q_valid = m_in_bounds

        q_ptrs = (
            q_ptr
            + b_idx * stride_qb
            + h_q * stride_qh
            + offs_m[:, None] * stride_qt
            + offs_d[None, :] * stride_qd
        )
        q_blk = tl.load(q_ptrs, mask=q_valid[:, None] & d_in_bounds[None, :], other=0.0).to(
            tl.float32
        )
        pos_inf_f32 = tl.full([], float("inf"), dtype=tl.float32)
        neg_inf_f32 = tl.full([], -float("inf"), dtype=tl.float32)
        nan_f32 = tl.full([], float("nan"), dtype=tl.float32)

        if not ASSUME_FINITE:
            q_fin = (q_blk == q_blk) & (tl.abs(q_blk) < pos_inf_f32)
            q_row_bad = (
                tl.reduce(
                    (q_valid[:, None] & d_in_bounds[None, :] & (~q_fin)).to(tl.int32),
                    axis=1,
                    combine_fn=_bit_or_i32,
                )
                != 0
            )
            q_blk = tl.where(q_fin, q_blk, 0.0)
        else:
            q_row_bad = tl.zeros([BLOCK_M], dtype=tl.int1)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        row_poison_lse = tl.zeros([BLOCK_M], dtype=tl.int1)
        row_poison_out = tl.zeros([BLOCK_M], dtype=tl.int1)

        start_m = pid_m * BLOCK_M
        hi_n = tl.minimum(T, start_m + BLOCK_M)
        if USE_WINDOW:
            lo_n_raw = start_m - WINDOW_SIZE + 1
            lo_n = tl.maximum(0, (lo_n_raw // BLOCK_N) * BLOCK_N)
            int_hi = lo_n
        else:
            lo_n = 0
            int_hi = (start_m // BLOCK_N) * BLOCK_N

        sm_scale_f32 = tl.full([], SM_SCALE, dtype=tl.float32)
        cap_f32 = tl.full([], SOFTCAP, dtype=tl.float32)
        inv_cap_f32 = tl.where(cap_f32 > 0.0, 1.0 / cap_f32, 0.0)
        k_base = k_ptr + b_idx * stride_kb + h_kv * stride_kh
        v_base = v_ptr + b_idx * stride_vb + h_kv * stride_vh

        # Phase A: Strictly interior full causal tiles (ZERO triangle mask or n<T bounds check!)
        if not USE_WINDOW:
            for start_n in range(0, int_hi, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)
                if HAS_MASK:
                    k_valid = tl.load(mask_ptr + b_idx * stride_mb + offs_n * stride_mt) != 0
                    k_blk = tl.load(
                        k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd,
                        mask=k_valid[:, None] & d_in_bounds[None, :],
                        other=0.0,
                    ).to(tl.float32)
                else:
                    k_valid = tl.full([BLOCK_N], True, dtype=tl.int1)
                    k_blk = tl.load(
                        k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd,
                        mask=d_in_bounds[None, :],
                        other=0.0,
                    ).to(tl.float32)

                if ASSUME_FINITE:
                    s = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee") * sm_scale_f32
                    if USE_SOFTCAP:
                        s = cap_f32 * _ssa_tanh_rn_f32(s * inv_cap_f32)
                    if HAS_MASK:
                        pv = q_valid[:, None] & k_valid[None, :]
                        s_m = tl.where(pv, s, neg_inf_f32)
                        m_new = tl.maximum(m_i, tl.max(s_m, axis=1))
                        ra = m_new > neg_inf_f32
                        pa = m_i > neg_inf_f32
                        mns = tl.where(ra, m_new, 0.0)
                        alpha = tl.where(pa & ra, _ssa_exp2_rn_f32((m_i - mns) * _SSA_LOG2E), 0.0)
                        p = tl.where(
                            pv & ra[:, None], _ssa_exp2_rn_f32((s - mns[:, None]) * _SSA_LOG2E), 0.0
                        )
                    else:
                        m_new = tl.maximum(m_i, tl.max(s, axis=1))
                        pa = m_i > neg_inf_f32
                        alpha = tl.where(pa, _ssa_exp2_rn_f32((m_i - m_new) * _SSA_LOG2E), 0.0)
                        p = _ssa_exp2_rn_f32((s - m_new[:, None]) * _SSA_LOG2E)
                    v_blk = tl.load(
                        v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd,
                        mask=(k_valid[:, None] & d_in_bounds[None, :])
                        if HAS_MASK
                        else d_in_bounds[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc = acc * alpha[:, None] + tl.dot(p, v_blk, input_precision="ieee")
                    m_i = m_new
                else:
                    k_fin = (k_blk == k_blk) & (tl.abs(k_blk) < pos_inf_f32)
                    k_col_bad = (
                        tl.reduce(
                            (k_valid[:, None] & d_in_bounds[None, :] & (~k_fin)).to(tl.int32),
                            axis=1,
                            combine_fn=_bit_or_i32,
                        )
                        != 0
                    )
                    k_blk = tl.where(k_fin, k_blk, 0.0)
                    s = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee") * sm_scale_f32
                    if USE_SOFTCAP:
                        s = cap_f32 * _ssa_tanh_rn_f32(s * inv_cap_f32)
                    v_blk = tl.load(
                        v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd,
                        mask=(k_valid[:, None] & d_in_bounds[None, :])
                        if HAS_MASK
                        else d_in_bounds[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    v_fin = (v_blk == v_blk) & (tl.abs(v_blk) < pos_inf_f32)
                    v_col_bad = (
                        tl.reduce(
                            (k_valid[:, None] & d_in_bounds[None, :] & (~v_fin)).to(tl.int32),
                            axis=1,
                            combine_fn=_bit_or_i32,
                        )
                        != 0
                    )
                    v_blk = tl.where(v_fin, v_blk, 0.0)

                    pair_valid = q_valid[:, None] & k_valid[None, :]
                    s_fin = (s == s) & (tl.abs(s) < pos_inf_f32)
                    s_clean = tl.where(s_fin, s, 0.0)
                    # Single 4-bit OR reduction replaces 4 separate per-tile tl.sum barriers!
                    p_bits = tl.where(
                        pair_valid,
                        1
                        | tl.where(~s_fin, 2, 0)
                        | tl.where(k_col_bad[None, :], 4, 0)
                        | tl.where(v_col_bad[None, :], 8, 0),
                        0,
                    )
                    row_bits = tl.reduce(p_bits, axis=1, combine_fn=_bit_or_i32)
                    row_poison_lse = (
                        row_poison_lse | (q_row_bad & ((row_bits & 1) != 0)) | ((row_bits & 6) != 0)
                    )
                    row_poison_out = row_poison_out | row_poison_lse | ((row_bits & 8) != 0)

                    s_masked = tl.where(pair_valid & s_fin, s_clean, neg_inf_f32)
                    m_new = tl.maximum(m_i, tl.max(s_masked, axis=1))
                    row_active = (m_new == m_new) & (tl.abs(m_new) < pos_inf_f32)
                    prev_active = (m_i == m_i) & (tl.abs(m_i) < pos_inf_f32)
                    m_new_safe = tl.where(row_active, m_new, 0.0)
                    alpha = tl.where(
                        prev_active & row_active,
                        _ssa_exp2_rn_f32((m_i - m_new_safe) * _SSA_LOG2E),
                        0.0,
                    )
                    p_valid = pair_valid & s_fin & row_active[:, None]
                    p = tl.where(
                        p_valid,
                        _ssa_exp2_rn_f32(
                            tl.where(p_valid, (s_clean - m_new_safe[:, None]) * _SSA_LOG2E, -1e9)
                        ),
                        0.0,
                    )
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc = acc * alpha[:, None] + tl.dot(p, v_blk, input_precision="ieee")
                    m_i = m_new

        # Phase B: Diagonal / windowed boundary tiles (exact causal & window masks)
        for start_n in range(int_hi, hi_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_in_bounds = offs_n < T
            if HAS_MASK:
                k_valid = n_in_bounds & (
                    tl.load(
                        mask_ptr + b_idx * stride_mb + offs_n * stride_mt,
                        mask=n_in_bounds,
                        other=0,
                    )
                    != 0
                )
            else:
                k_valid = n_in_bounds

            k_blk = tl.load(
                k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd,
                mask=k_valid[:, None] & d_in_bounds[None, :],
                other=0.0,
            ).to(tl.float32)

            pair_valid = (offs_n[None, :] <= offs_m[:, None]) & q_valid[:, None] & k_valid[None, :]
            if USE_WINDOW:
                pair_valid = pair_valid & (offs_n[None, :] >= (offs_m[:, None] - WINDOW_SIZE + 1))

            if ASSUME_FINITE:
                s = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee") * sm_scale_f32
                if USE_SOFTCAP:
                    s = cap_f32 * _ssa_tanh_rn_f32(s * inv_cap_f32)
                s_masked = tl.where(pair_valid, s, neg_inf_f32)
                m_new = tl.maximum(m_i, tl.max(s_masked, axis=1))
                row_active = m_new > neg_inf_f32
                prev_active = m_i > neg_inf_f32
                m_new_safe = tl.where(row_active, m_new, 0.0)
                alpha = tl.where(
                    prev_active & row_active, _ssa_exp2_rn_f32((m_i - m_new_safe) * _SSA_LOG2E), 0.0
                )
                p_valid = pair_valid & row_active[:, None]
                p = tl.where(
                    p_valid,
                    _ssa_exp2_rn_f32(
                        tl.where(p_valid, (s - m_new_safe[:, None]) * _SSA_LOG2E, -1e9)
                    ),
                    0.0,
                )
                v_blk = tl.load(
                    v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd,
                    mask=k_valid[:, None] & d_in_bounds[None, :],
                    other=0.0,
                ).to(tl.float32)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p, v_blk, input_precision="ieee")
                m_i = m_new
            else:
                k_fin = (k_blk == k_blk) & (tl.abs(k_blk) < pos_inf_f32)
                k_col_bad = (
                    tl.reduce(
                        (k_valid[:, None] & d_in_bounds[None, :] & (~k_fin)).to(tl.int32),
                        axis=1,
                        combine_fn=_bit_or_i32,
                    )
                    != 0
                )
                k_blk = tl.where(k_fin, k_blk, 0.0)
                s = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee") * sm_scale_f32
                if USE_SOFTCAP:
                    s = cap_f32 * _ssa_tanh_rn_f32(s * inv_cap_f32)
                v_blk = tl.load(
                    v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd,
                    mask=k_valid[:, None] & d_in_bounds[None, :],
                    other=0.0,
                ).to(tl.float32)
                v_fin = (v_blk == v_blk) & (tl.abs(v_blk) < pos_inf_f32)
                v_col_bad = (
                    tl.reduce(
                        (k_valid[:, None] & d_in_bounds[None, :] & (~v_fin)).to(tl.int32),
                        axis=1,
                        combine_fn=_bit_or_i32,
                    )
                    != 0
                )
                v_blk = tl.where(v_fin, v_blk, 0.0)

                s_fin = (s == s) & (tl.abs(s) < pos_inf_f32)
                s_clean = tl.where(s_fin, s, 0.0)
                p_bits = tl.where(
                    pair_valid,
                    1
                    | tl.where(~s_fin, 2, 0)
                    | tl.where(k_col_bad[None, :], 4, 0)
                    | tl.where(v_col_bad[None, :], 8, 0),
                    0,
                )
                row_bits = tl.reduce(p_bits, axis=1, combine_fn=_bit_or_i32)
                row_poison_lse = (
                    row_poison_lse | (q_row_bad & ((row_bits & 1) != 0)) | ((row_bits & 6) != 0)
                )
                row_poison_out = row_poison_out | row_poison_lse | ((row_bits & 8) != 0)

                s_masked = tl.where(pair_valid & s_fin, s_clean, neg_inf_f32)
                m_new = tl.maximum(m_i, tl.max(s_masked, axis=1))
                row_active = (m_new == m_new) & (tl.abs(m_new) < pos_inf_f32)
                prev_active = (m_i == m_i) & (tl.abs(m_i) < pos_inf_f32)
                m_new_safe = tl.where(row_active, m_new, 0.0)
                alpha = tl.where(
                    prev_active & row_active,
                    _ssa_exp2_rn_f32((m_i - m_new_safe) * _SSA_LOG2E),
                    0.0,
                )
                p_valid = pair_valid & s_fin & row_active[:, None]
                p = tl.where(
                    p_valid,
                    _ssa_exp2_rn_f32(
                        tl.where(p_valid, (s_clean - m_new_safe[:, None]) * _SSA_LOG2E, -1e9)
                    ),
                    0.0,
                )
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p, v_blk, input_precision="ieee")
                m_i = m_new

        valid_row = (l_i > 0.0) & (m_i == m_i) & (tl.abs(m_i) < pos_inf_f32)
        safe_l = tl.where(valid_row, l_i, 1.0)
        out = tl.where(valid_row[:, None], acc / safe_l[:, None], 0.0)
        lse = tl.where(valid_row, m_i + tl.math.log(safe_l), neg_inf_f32)
        if not ASSUME_FINITE:
            out = tl.where(row_poison_out[:, None], nan_f32, out)
            lse = tl.where(row_poison_lse, nan_f32, lse)

        o_ptrs = (
            out_ptr
            + b_idx * stride_ob
            + h_q * stride_oh
            + offs_m[:, None] * stride_ot
            + offs_d[None, :] * stride_od
        )
        tl.store(
            o_ptrs,
            out,
            mask=m_in_bounds[:, None] & d_in_bounds[None, :],
            eviction_policy="evict_first",
        )
        l_ptrs = lse_ptr + b_idx * stride_lb + h_q * stride_lh + offs_m * stride_lt
        tl.store(l_ptrs, lse, mask=m_in_bounds, eviction_policy="evict_first")

    @triton.jit
    def _attn_bwd_preprocess_delta_kernel(
        o_ptr,
        do_ptr,
        delta_ptr,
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
        H_Q: tl.constexpr,
        T,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        """Zero-spill chunked exact FP64 backward delta preprocess (1D gridDim.x)."""
        pid = tl.program_id(0).to(tl.int64)
        num_m = tl.cdiv(tl.zeros([], dtype=tl.int64) + T, BLOCK_M)
        pid_m = pid % num_m
        pid_bh = pid // num_m
        b_idx = pid_bh // H_Q
        h_q = pid_bh % H_Q

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = offs_m < T
        STEP_D: tl.constexpr = 32 if BLOCK_D > 32 else BLOCK_D
        acc = tl.zeros([BLOCK_M], dtype=tl.float64)
        o_base = o_ptr + b_idx * stride_ob + h_q * stride_oh + offs_m[:, None] * stride_ot
        do_base = do_ptr + b_idx * stride_dob + h_q * stride_doh + offs_m[:, None] * stride_dot
        for d0 in range(0, D, STEP_D):
            offs_d = d0 + tl.arange(0, STEP_D)
            mask_md = m_mask[:, None] & (offs_d[None, :] < D)
            o_val = tl.load(o_base + offs_d[None, :] * stride_od, mask=mask_md, other=0.0).to(
                tl.float64
            )
            do_val = tl.load(do_base + offs_d[None, :] * stride_dod, mask=mask_md, other=0.0).to(
                tl.float64
            )
            acc += tl.sum(tl.where(do_val != 0.0, o_val * do_val, 0.0), axis=1)
        tl.store(
            delta_ptr + b_idx * stride_db + h_q * stride_dh + offs_m * stride_dt,
            acc.to(tl.float32),
            mask=m_mask,
            eviction_policy="evict_first",
        )

    @triton.autotune(
        configs=_SM12X_ATTN_BWD_CONFIGS,
        key=[
            "T_BUCKET",
            "BLOCK_D",
            "HAS_MASK",
            "USE_SOFTCAP",
            "USE_WINDOW",
            "HAS_GRAD_LSE",
        ],
        prune_configs_by={"early_config_prune": _prune_sm12x_attn_bwd_configs},
    )
    @triton.jit
    def _tssa_causal_bwd_dkdv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        mask_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        glse_ptr,
        dk_ptr,
        dv_ptr,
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
        stride_glb,
        stride_glh,
        stride_glt,
        stride_dkb,
        stride_dkh,
        stride_dkt,
        stride_dkd,
        stride_dvb,
        stride_dvh,
        stride_dvt,
        stride_dvd,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        NUM_BH,
        T,
        T_BUCKET: tl.constexpr,
        D: tl.constexpr,
        SM_SCALE,
        SOFTCAP,
        WINDOW_SIZE,
        HAS_MASK: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        USE_WINDOW: tl.constexpr,
        HAS_GRAD_LSE: tl.constexpr,
        ASSUME_FINITE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        # Parallel over (N_tiles * B * H_Q) with GROUP_SIZE_M=8 L2 swizzle & LPT (pid_n=0 longest).
        # ZERO atomics -> bitwise deterministic!
        num_n = tl.cdiv(T, BLOCK_N)
        pid_n, pid_bh = _swizzle_tile_bh(tl.program_id(0), num_n, NUM_BH, _SSA_GROUP_M)
        b_idx = pid_bh // H_Q
        h_q = pid_bh % H_Q
        h_kv = h_q // GQA_GROUP

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        n_in_bounds = offs_n < T
        d_in_bounds = offs_d < D

        if HAS_MASK:
            k_valid = n_in_bounds & (
                tl.load(
                    mask_ptr + b_idx * stride_mb + offs_n * stride_mt, mask=n_in_bounds, other=0
                )
                != 0
            )
        else:
            k_valid = n_in_bounds

        k_blk = tl.load(
            k_ptr
            + b_idx * stride_kb
            + h_kv * stride_kh
            + offs_n[:, None] * stride_kt
            + offs_d[None, :] * stride_kd,
            mask=k_valid[:, None] & d_in_bounds[None, :],
            other=0.0,
        ).to(tl.float32)
        v_blk = tl.load(
            v_ptr
            + b_idx * stride_vb
            + h_kv * stride_vh
            + offs_n[:, None] * stride_vt
            + offs_d[None, :] * stride_vd,
            mask=k_valid[:, None] & d_in_bounds[None, :],
            other=0.0,
        ).to(tl.float32)

        pos_inf_f32 = tl.full([], float("inf"), dtype=tl.float32)
        nan_f32 = tl.full([], float("nan"), dtype=tl.float32)
        if not ASSUME_FINITE:
            k_fin = (k_blk == k_blk) & (tl.abs(k_blk) < pos_inf_f32)
            v_fin = (v_blk == v_blk) & (tl.abs(v_blk) < pos_inf_f32)
            kd_act = k_valid[:, None] & d_in_bounds[None, :]
            kv_bad_bits = tl.reduce(
                (kd_act & (~k_fin)).to(tl.int32) | ((kd_act & (~v_fin)).to(tl.int32) << 1),
                axis=1,
                combine_fn=_bit_or_i32,
            )
            k_col_bad = (kv_bad_bits & 1) != 0
            v_col_bad = (kv_bad_bits & 2) != 0
            k_blk = tl.where(k_fin, k_blk, 0.0)
            v_blk = tl.where(v_fin, v_blk, 0.0)
        else:
            k_col_bad = tl.zeros([BLOCK_N], dtype=tl.int1)
            v_col_bad = tl.zeros([BLOCK_N], dtype=tl.int1)

        dk_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        dk_col_poison = tl.zeros([BLOCK_N], dtype=tl.int1)
        dv_col_poison = tl.zeros([BLOCK_N], dtype=tl.int1)

        start_n = pid_n * BLOCK_N
        lo_m = (start_n // BLOCK_M) * BLOCK_M
        if USE_WINDOW:
            hi_m = tl.minimum(T, start_n + BLOCK_N + WINDOW_SIZE - 1)
        else:
            hi_m = T

        sm_scale_f32 = tl.full([], SM_SCALE, dtype=tl.float32)
        cap_f32 = tl.full([], SOFTCAP, dtype=tl.float32)
        inv_cap_f32 = tl.where(cap_f32 > 0.0, 1.0 / cap_f32, 0.0)

        for start_m in range(lo_m, hi_m, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            m_in_bounds = offs_m < T
            if HAS_MASK:
                q_valid = m_in_bounds & (
                    tl.load(
                        mask_ptr + b_idx * stride_mb + offs_m * stride_mt,
                        mask=m_in_bounds,
                        other=0,
                    )
                    != 0
                )
            else:
                q_valid = m_in_bounds

            q_blk = tl.load(
                q_ptr
                + b_idx * stride_qb
                + h_q * stride_qh
                + offs_m[:, None] * stride_qt
                + offs_d[None, :] * stride_qd,
                mask=q_valid[:, None] & d_in_bounds[None, :],
                other=0.0,
            ).to(tl.float32)
            do_blk = tl.load(
                do_ptr
                + b_idx * stride_dob
                + h_q * stride_doh
                + offs_m[:, None] * stride_dot
                + offs_d[None, :] * stride_dod,
                mask=q_valid[:, None] & d_in_bounds[None, :],
                other=0.0,
            ).to(tl.float32)
            lse_m = tl.load(
                lse_ptr + b_idx * stride_lb + h_q * stride_lh + offs_m * stride_lt,
                mask=q_valid,
                other=-float("inf"),
            ).to(tl.float32)
            delta_m = tl.load(
                delta_ptr + b_idx * stride_deltab + h_q * stride_deltah + offs_m * stride_deltat,
                mask=q_valid,
                other=0.0,
            ).to(tl.float32)
            if HAS_GRAD_LSE:
                glse_m = tl.load(
                    glse_ptr + b_idx * stride_glb + h_q * stride_glh + offs_m * stride_glt,
                    mask=q_valid,
                    other=0.0,
                ).to(tl.float32)
            else:
                glse_m = tl.zeros([BLOCK_M], dtype=tl.float32)

            pair_valid = (offs_n[None, :] <= offs_m[:, None]) & q_valid[:, None] & k_valid[None, :]
            if USE_WINDOW:
                pair_valid = pair_valid & (offs_n[None, :] >= (offs_m[:, None] - WINDOW_SIZE + 1))

            if ASSUME_FINITE:
                qk = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee")
                s_raw = qk * sm_scale_f32
                if USE_SOFTCAP:
                    tanh_u = _ssa_tanh_rn_f32(s_raw * inv_cap_f32)
                    s = cap_f32 * tanh_u
                else:
                    s = s_raw
                row_has_lse = lse_m > -pos_inf_f32
                lse_safe = tl.where(row_has_lse, lse_m, 0.0)
                p_valid = pair_valid & row_has_lse[:, None]
                p = tl.where(
                    p_valid,
                    _ssa_exp2_rn_f32(tl.where(p_valid, (s - lse_safe[:, None]) * _SSA_LOG2E, -1e9)),
                    0.0,
                )
                dv_acc = tl.dot(tl.trans(p), do_blk, acc=dv_acc, input_precision="ieee")
                dp = tl.dot(do_blk, tl.trans(v_blk), input_precision="ieee")
                ds = p * (dp - delta_m[:, None] + glse_m[:, None])
                if USE_SOFTCAP:
                    ds_raw = ds * (1.0 - tanh_u * tanh_u)
                else:
                    ds_raw = ds
                ds_raw = tl.where(p_valid, ds_raw, 0.0)
                dk_acc = tl.dot(tl.trans(ds_raw), q_blk, acc=dk_acc, input_precision="ieee")
            else:
                q_fin = (q_blk == q_blk) & (tl.abs(q_blk) < pos_inf_f32)
                do_fin = (do_blk == do_blk) & (tl.abs(do_blk) < pos_inf_f32)
                qd_act = q_valid[:, None] & d_in_bounds[None, :]
                qdo_bits = tl.reduce(
                    (qd_act & (~q_fin)).to(tl.int32)
                    | ((qd_act & (~do_fin)).to(tl.int32) << 1)
                    | ((qd_act & (do_blk != 0.0)).to(tl.int32) << 2),
                    axis=1,
                    combine_fn=_bit_or_i32,
                )
                q_row_bad = (qdo_bits & 1) != 0
                do_row_bad = (qdo_bits & 2) != 0
                do_row_nz = (qdo_bits & 4) != 0
                q_clean = tl.where(q_fin, q_blk, 0.0)
                do_clean = tl.where(do_fin, do_blk, 0.0)

                delta_fin = (delta_m == delta_m) & (tl.abs(delta_m) < pos_inf_f32)
                delta_row_bad = q_valid & (~delta_fin)
                delta_clean = tl.where(delta_fin, delta_m, 0.0)

                glse_fin = (glse_m == glse_m) & (tl.abs(glse_m) < pos_inf_f32)
                glse_row_bad = q_valid & (~glse_fin)
                glse_row_nz = q_valid & (glse_m != 0.0)
                glse_clean = tl.where(glse_fin, glse_m, 0.0)

                qk = tl.dot(q_clean, tl.trans(k_blk), input_precision="ieee")
                s_raw = qk * sm_scale_f32
                if USE_SOFTCAP:
                    tanh_u = _ssa_tanh_rn_f32(s_raw * inv_cap_f32)
                    s = cap_f32 * tanh_u
                else:
                    s = s_raw

                s_fin = (s == s) & (tl.abs(s) < pos_inf_f32)
                s_clean = tl.where(s_fin, s, 0.0)
                row_has_lse = (lse_m == lse_m) & (tl.abs(lse_m) < pos_inf_f32)
                lse_row_bad = q_valid & ((lse_m != lse_m) | ((~row_has_lse) & (lse_m > 0.0)))
                lse_safe = tl.where(row_has_lse, lse_m, 0.0)
                p_valid = pair_valid & row_has_lse[:, None] & s_fin
                p = tl.where(
                    p_valid,
                    _ssa_exp2_rn_f32(
                        tl.where(p_valid, (s_clean - lse_safe[:, None]) * _SSA_LOG2E, -1e9)
                    ),
                    0.0,
                )
                p_fin = (p == p) & (tl.abs(p) < pos_inf_f32)
                p_clean = tl.where(p_fin, p, 0.0)

                row_up_o = do_row_nz | do_row_bad
                row_up_l = glse_row_nz | glse_row_bad
                bad_qk = (
                    q_row_bad[:, None]
                    | lse_row_bad[:, None]
                    | k_col_bad[None, :]
                    | (~s_fin)
                    | (~p_fin)
                )
                dv_pair_bad = pair_valid & row_up_o[:, None] & (bad_qk | do_row_bad[:, None])

                dv_acc = tl.dot(tl.trans(p_clean), do_clean, acc=dv_acc, input_precision="ieee")
                dp = tl.dot(do_clean, tl.trans(v_blk), input_precision="ieee")
                dp_fin = (dp == dp) & (tl.abs(dp) < pos_inf_f32)
                dp_clean = tl.where(dp_fin, dp, 0.0)
                ds = tl.where(
                    pair_valid,
                    p_clean * (dp_clean - delta_clean[:, None] + glse_clean[:, None]),
                    0.0,
                )
                if USE_SOFTCAP:
                    tanh_u_c = tl.where(s_fin, tanh_u, 0.0)
                    ds_raw = tl.where(pair_valid, ds * (1.0 - tanh_u_c * tanh_u_c), 0.0)
                else:
                    ds_raw = ds
                ds_raw_fin = (ds_raw == ds_raw) & (tl.abs(ds_raw) < pos_inf_f32)
                ds_raw_clean = tl.where(ds_raw_fin, ds_raw, 0.0)
                dk_pair_bad = pair_valid & (
                    (
                        row_up_o[:, None]
                        & (
                            bad_qk
                            | do_row_bad[:, None]
                            | delta_row_bad[:, None]
                            | v_col_bad[None, :]
                            | (~dp_fin)
                        )
                    )
                    | (row_up_l[:, None] & (bad_qk | glse_row_bad[:, None]))
                    | ((row_up_o[:, None] | row_up_l[:, None]) & (~ds_raw_fin))
                )
                col_bad_bits = tl.reduce(
                    dv_pair_bad.to(tl.int32) | (dk_pair_bad.to(tl.int32) << 1),
                    axis=0,
                    combine_fn=_bit_or_i32,
                )
                dv_col_poison = dv_col_poison | ((col_bad_bits & 1) != 0)
                dk_col_poison = dk_col_poison | ((col_bad_bits & 2) != 0)
                dk_acc = tl.dot(tl.trans(ds_raw_clean), q_clean, acc=dk_acc, input_precision="ieee")

        dk_scaled = dk_acc * sm_scale_f32
        if ASSUME_FINITE:
            dk_out = tl.where(k_valid[:, None], dk_scaled, 0.0)
            dv_out = tl.where(k_valid[:, None], dv_acc, 0.0)
        else:
            dk_out = tl.where(
                k_valid[:, None], tl.where(dk_col_poison[:, None], nan_f32, dk_scaled), 0.0
            )
            dv_out = tl.where(
                k_valid[:, None], tl.where(dv_col_poison[:, None], nan_f32, dv_acc), 0.0
            )
        tl.store(
            dk_ptr
            + b_idx * stride_dkb
            + h_q * stride_dkh
            + offs_n[:, None] * stride_dkt
            + offs_d[None, :] * stride_dkd,
            dk_out,
            mask=n_in_bounds[:, None] & d_in_bounds[None, :],
            eviction_policy="evict_first",
        )
        tl.store(
            dv_ptr
            + b_idx * stride_dvb
            + h_q * stride_dvh
            + offs_n[:, None] * stride_dvt
            + offs_d[None, :] * stride_dvd,
            dv_out,
            mask=n_in_bounds[:, None] & d_in_bounds[None, :],
            eviction_policy="evict_first",
        )

    @triton.autotune(
        configs=_SM12X_ATTN_BWD_CONFIGS,
        key=[
            "T_BUCKET",
            "BLOCK_D",
            "HAS_MASK",
            "USE_SOFTCAP",
            "USE_WINDOW",
            "HAS_GRAD_LSE",
        ],
        prune_configs_by={"early_config_prune": _prune_sm12x_attn_bwd_configs},
    )
    @triton.jit
    def _tssa_causal_bwd_dq_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        mask_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        glse_ptr,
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
        stride_glb,
        stride_glh,
        stride_glt,
        stride_dqb,
        stride_dqh,
        stride_dqt,
        stride_dqd,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        NUM_BH,
        T,
        T_BUCKET: tl.constexpr,
        D: tl.constexpr,
        SM_SCALE,
        SOFTCAP,
        WINDOW_SIZE,
        HAS_MASK: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        USE_WINDOW: tl.constexpr,
        HAS_GRAD_LSE: tl.constexpr,
        ASSUME_FINITE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        num_m = tl.cdiv(T, BLOCK_M)
        pid_m_raw, pid_bh = _swizzle_tile_bh(tl.program_id(0), num_m, NUM_BH, _SSA_GROUP_M)
        # Reverse-causal LPT schedule: longest query tiles launch first.
        pid_m = num_m - 1 - pid_m_raw
        b_idx = pid_bh // H_Q
        h_q = pid_bh % H_Q
        h_kv = h_q // GQA_GROUP

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        m_in_bounds = offs_m < T
        d_in_bounds = offs_d < D

        if HAS_MASK:
            q_valid = m_in_bounds & (
                tl.load(
                    mask_ptr + b_idx * stride_mb + offs_m * stride_mt, mask=m_in_bounds, other=0
                )
                != 0
            )
        else:
            q_valid = m_in_bounds

        q_blk = tl.load(
            q_ptr
            + b_idx * stride_qb
            + h_q * stride_qh
            + offs_m[:, None] * stride_qt
            + offs_d[None, :] * stride_qd,
            mask=q_valid[:, None] & d_in_bounds[None, :],
            other=0.0,
        ).to(tl.float32)
        do_blk = tl.load(
            do_ptr
            + b_idx * stride_dob
            + h_q * stride_doh
            + offs_m[:, None] * stride_dot
            + offs_d[None, :] * stride_dod,
            mask=q_valid[:, None] & d_in_bounds[None, :],
            other=0.0,
        ).to(tl.float32)
        lse_m = tl.load(
            lse_ptr + b_idx * stride_lb + h_q * stride_lh + offs_m * stride_lt,
            mask=q_valid,
            other=-float("inf"),
        ).to(tl.float32)
        delta_m = tl.load(
            delta_ptr + b_idx * stride_deltab + h_q * stride_deltah + offs_m * stride_deltat,
            mask=q_valid,
            other=0.0,
        ).to(tl.float32)
        if HAS_GRAD_LSE:
            glse_m = tl.load(
                glse_ptr + b_idx * stride_glb + h_q * stride_glh + offs_m * stride_glt,
                mask=q_valid,
                other=0.0,
            ).to(tl.float32)
        else:
            glse_m = tl.zeros([BLOCK_M], dtype=tl.float32)

        pos_inf_f32 = tl.full([], float("inf"), dtype=tl.float32)
        nan_f32 = tl.full([], float("nan"), dtype=tl.float32)

        if ASSUME_FINITE:
            row_has_lse = lse_m > -pos_inf_f32
            lse_safe = tl.where(row_has_lse, lse_m, 0.0)
            q_row_bad = tl.zeros([BLOCK_M], dtype=tl.int1)
            do_row_bad = tl.zeros([BLOCK_M], dtype=tl.int1)
            delta_row_bad = tl.zeros([BLOCK_M], dtype=tl.int1)
            glse_row_bad = tl.zeros([BLOCK_M], dtype=tl.int1)
            lse_row_bad = tl.zeros([BLOCK_M], dtype=tl.int1)
            row_up_o = tl.zeros([BLOCK_M], dtype=tl.int1)
            row_up_l = tl.zeros([BLOCK_M], dtype=tl.int1)
            delta_clean = delta_m
            glse_clean = glse_m
        else:
            q_fin = (q_blk == q_blk) & (tl.abs(q_blk) < pos_inf_f32)
            do_fin = (do_blk == do_blk) & (tl.abs(do_blk) < pos_inf_f32)
            qd_act = q_valid[:, None] & d_in_bounds[None, :]
            qdo_bits = tl.reduce(
                (qd_act & (~q_fin)).to(tl.int32)
                | ((qd_act & (~do_fin)).to(tl.int32) << 1)
                | ((qd_act & (do_blk != 0.0)).to(tl.int32) << 2),
                axis=1,
                combine_fn=_bit_or_i32,
            )
            q_row_bad = (qdo_bits & 1) != 0
            do_row_bad = (qdo_bits & 2) != 0
            do_row_nz = (qdo_bits & 4) != 0
            q_blk = tl.where(q_fin, q_blk, 0.0)
            do_blk = tl.where(do_fin, do_blk, 0.0)

            delta_fin = (delta_m == delta_m) & (tl.abs(delta_m) < pos_inf_f32)
            delta_row_bad = q_valid & (~delta_fin)
            delta_clean = tl.where(delta_fin, delta_m, 0.0)

            glse_fin = (glse_m == glse_m) & (tl.abs(glse_m) < pos_inf_f32)
            glse_row_bad = q_valid & (~glse_fin)
            glse_row_nz = q_valid & (glse_m != 0.0)
            glse_clean = tl.where(glse_fin, glse_m, 0.0)

            row_has_lse = (lse_m == lse_m) & (tl.abs(lse_m) < pos_inf_f32)
            lse_row_bad = q_valid & ((lse_m != lse_m) | ((~row_has_lse) & (lse_m > 0.0)))
            lse_safe = tl.where(row_has_lse, lse_m, 0.0)
            row_up_o = do_row_nz | do_row_bad
            row_up_l = glse_row_nz | glse_row_bad

        dq_acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        dq_row_poison = tl.zeros([BLOCK_M], dtype=tl.int1)

        start_m = pid_m * BLOCK_M
        hi_n = tl.minimum(T, start_m + BLOCK_M)
        if USE_WINDOW:
            lo_n_raw = start_m - WINDOW_SIZE + 1
            lo_n = tl.maximum(0, (lo_n_raw // BLOCK_N) * BLOCK_N)
        else:
            lo_n = 0

        sm_scale_f32 = tl.full([], SM_SCALE, dtype=tl.float32)
        cap_f32 = tl.full([], SOFTCAP, dtype=tl.float32)
        inv_cap_f32 = tl.where(cap_f32 > 0.0, 1.0 / cap_f32, 0.0)

        for start_n in range(lo_n, hi_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_in_bounds = offs_n < T
            if HAS_MASK:
                k_valid = n_in_bounds & (
                    tl.load(
                        mask_ptr + b_idx * stride_mb + offs_n * stride_mt,
                        mask=n_in_bounds,
                        other=0,
                    )
                    != 0
                )
            else:
                k_valid = n_in_bounds

            k_blk = tl.load(
                k_ptr
                + b_idx * stride_kb
                + h_kv * stride_kh
                + offs_n[:, None] * stride_kt
                + offs_d[None, :] * stride_kd,
                mask=k_valid[:, None] & d_in_bounds[None, :],
                other=0.0,
            ).to(tl.float32)
            v_blk = tl.load(
                v_ptr
                + b_idx * stride_vb
                + h_kv * stride_vh
                + offs_n[:, None] * stride_vt
                + offs_d[None, :] * stride_vd,
                mask=k_valid[:, None] & d_in_bounds[None, :],
                other=0.0,
            ).to(tl.float32)

            pair_valid = (offs_n[None, :] <= offs_m[:, None]) & q_valid[:, None] & k_valid[None, :]
            if USE_WINDOW:
                pair_valid = pair_valid & (offs_n[None, :] >= (offs_m[:, None] - WINDOW_SIZE + 1))

            if ASSUME_FINITE:
                qk = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee")
                s_raw = qk * sm_scale_f32
                if USE_SOFTCAP:
                    tanh_u = _ssa_tanh_rn_f32(s_raw * inv_cap_f32)
                    s = cap_f32 * tanh_u
                else:
                    s = s_raw
                p_valid = pair_valid & row_has_lse[:, None]
                p = tl.where(
                    p_valid,
                    _ssa_exp2_rn_f32(tl.where(p_valid, (s - lse_safe[:, None]) * _SSA_LOG2E, -1e9)),
                    0.0,
                )
                dp = tl.dot(do_blk, tl.trans(v_blk), input_precision="ieee")
                ds = p * (dp - delta_clean[:, None] + glse_clean[:, None])
                if USE_SOFTCAP:
                    ds_raw = ds * (1.0 - tanh_u * tanh_u)
                else:
                    ds_raw = ds
                ds_raw = tl.where(p_valid, ds_raw, 0.0)
                dq_acc = tl.dot(ds_raw, k_blk, acc=dq_acc, input_precision="ieee")
            else:
                k_fin = (k_blk == k_blk) & (tl.abs(k_blk) < pos_inf_f32)
                v_fin = (v_blk == v_blk) & (tl.abs(v_blk) < pos_inf_f32)
                kd_act = k_valid[:, None] & d_in_bounds[None, :]
                kv_bad_bits = tl.reduce(
                    (kd_act & (~k_fin)).to(tl.int32) | ((kd_act & (~v_fin)).to(tl.int32) << 1),
                    axis=1,
                    combine_fn=_bit_or_i32,
                )
                k_col_bad = (kv_bad_bits & 1) != 0
                v_col_bad = (kv_bad_bits & 2) != 0
                k_clean = tl.where(k_fin, k_blk, 0.0)
                v_clean = tl.where(v_fin, v_blk, 0.0)

                qk = tl.dot(q_blk, tl.trans(k_clean), input_precision="ieee")
                s_raw = qk * sm_scale_f32
                if USE_SOFTCAP:
                    tanh_u = _ssa_tanh_rn_f32(s_raw * inv_cap_f32)
                    s = cap_f32 * tanh_u
                else:
                    s = s_raw

                s_fin = (s == s) & (tl.abs(s) < pos_inf_f32)
                s_clean = tl.where(s_fin, s, 0.0)
                p_valid = pair_valid & row_has_lse[:, None] & s_fin
                p = tl.where(
                    p_valid,
                    _ssa_exp2_rn_f32(
                        tl.where(p_valid, (s_clean - lse_safe[:, None]) * _SSA_LOG2E, -1e9)
                    ),
                    0.0,
                )
                p_fin = (p == p) & (tl.abs(p) < pos_inf_f32)
                p_clean = tl.where(p_fin, p, 0.0)

                bad_qk = (
                    q_row_bad[:, None]
                    | lse_row_bad[:, None]
                    | k_col_bad[None, :]
                    | (~s_fin)
                    | (~p_fin)
                )
                dp = tl.dot(do_blk, tl.trans(v_clean), input_precision="ieee")
                dp_fin = (dp == dp) & (tl.abs(dp) < pos_inf_f32)
                dp_clean = tl.where(dp_fin, dp, 0.0)
                ds = tl.where(
                    pair_valid,
                    p_clean * (dp_clean - delta_clean[:, None] + glse_clean[:, None]),
                    0.0,
                )
                if USE_SOFTCAP:
                    tanh_u_c = tl.where(s_fin, tanh_u, 0.0)
                    ds_raw = tl.where(pair_valid, ds * (1.0 - tanh_u_c * tanh_u_c), 0.0)
                else:
                    ds_raw = ds
                ds_raw_fin = (ds_raw == ds_raw) & (tl.abs(ds_raw) < pos_inf_f32)
                ds_raw_clean = tl.where(ds_raw_fin, ds_raw, 0.0)
                dq_pair_bad = pair_valid & (
                    (
                        row_up_o[:, None]
                        & (
                            bad_qk
                            | do_row_bad[:, None]
                            | delta_row_bad[:, None]
                            | v_col_bad[None, :]
                            | (~dp_fin)
                        )
                    )
                    | (row_up_l[:, None] & (bad_qk | glse_row_bad[:, None]))
                    | ((row_up_o[:, None] | row_up_l[:, None]) & (~ds_raw_fin))
                )
                dq_row_poison = dq_row_poison | (
                    tl.reduce(dq_pair_bad.to(tl.int32), axis=1, combine_fn=_bit_or_i32) != 0
                )
                dq_acc = tl.dot(ds_raw_clean, k_clean, acc=dq_acc, input_precision="ieee")

        dq_scaled = dq_acc * sm_scale_f32
        if ASSUME_FINITE:
            dq_out = tl.where(q_valid[:, None], dq_scaled, 0.0)
        else:
            dq_out = tl.where(
                q_valid[:, None], tl.where(dq_row_poison[:, None], nan_f32, dq_scaled), 0.0
            )
        tl.store(
            dq_ptr
            + b_idx * stride_dqb
            + h_q * stride_dqh
            + offs_m[:, None] * stride_dqt
            + offs_d[None, :] * stride_dqd,
            dq_out,
            mask=m_in_bounds[:, None] & d_in_bounds[None, :],
            eviction_policy="evict_first",
        )

    # -----------------------------------------------------------------------
    # Kernel 1B: Pure IEEE FP32 Hard FM-8 Masked CS-SSA Forward & Backward
    # Two-phase tight block-span scan activates cp.async software pipelining!
    # Deterministic Split-N saturates RTX PRO 6000 (sm_120, 188 SMs).
    # -----------------------------------------------------------------------

    @triton.autotune(
        configs=_SM12X_ATTN_FWD_CONFIGS,
        key=["N_BUCKET", "BLOCK_D", "HAS_MASK", "USE_SOFTCAP"],
        prune_configs_by={"early_config_prune": _prune_sm12x_attn_configs},
    )
    @triton.jit
    def _csssa_fm8_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        fm8_ptr,
        mask_ptr,
        out_ptr,
        lse_ptr,
        stride_qb,
        stride_qh,
        stride_qn,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_fb,
        stride_fn,
        stride_mb,
        stride_mn,
        stride_ob,
        stride_oh,
        stride_on,
        stride_od,
        stride_lb,
        stride_lh,
        stride_ln,
        H_Q: tl.constexpr,
        NUM_BH,
        N,
        N_BUCKET: tl.constexpr,
        D: tl.constexpr,
        SM_SCALE,
        SOFTCAP,
        HAS_MASK: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        ASSUME_FINITE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        num_m = tl.cdiv(N, BLOCK_M)
        pid_m, pid_bh = _swizzle_tile_bh(tl.program_id(0), num_m, NUM_BH, _SSA_GROUP_M)
        b_idx = pid_bh // H_Q
        h_q = pid_bh % H_Q

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        m_in_bounds = offs_m < N
        d_in_bounds = offs_d < D

        fm8_m = tl.load(
            fm8_ptr + b_idx * stride_fb + offs_m * stride_fn, mask=m_in_bounds, other=-1
        )
        if HAS_MASK:
            q_valid = m_in_bounds & (
                tl.load(
                    mask_ptr + b_idx * stride_mb + offs_m * stride_mn, mask=m_in_bounds, other=0
                )
                != 0
            )
        else:
            q_valid = m_in_bounds

        # Phase 1: Lightweight metadata scan for tight active [lo_n, hi_n) FM-8 tile span.
        # Removing the data-dependent `if` around K/V loads activates Blackwell cp.async pipelining!
        lo_n = N
        hi_n = 0
        for scan_n in range(0, N, BLOCK_N):
            soffs_n = scan_n + tl.arange(0, BLOCK_N)
            sn_ib = soffs_n < N
            sfm8_n = tl.load(
                fm8_ptr + b_idx * stride_fb + soffs_n * stride_fn, mask=sn_ib, other=-2
            )
            if HAS_MASK:
                sk_valid = sn_ib & (
                    tl.load(
                        mask_ptr + b_idx * stride_mb + soffs_n * stride_mn,
                        mask=sn_ib,
                        other=0,
                    )
                    != 0
                )
            else:
                sk_valid = sn_ib
            hit = (
                tl.sum(
                    ((fm8_m[:, None] == sfm8_n[None, :]) & q_valid[:, None] & sk_valid[None, :]).to(
                        tl.int32
                    )
                )
                > 0
            )
            lo_n = tl.where(hit & (scan_n < lo_n), scan_n, lo_n)
            hi_n = tl.where(hit, scan_n + BLOCK_N, hi_n)
        hi_n = tl.minimum(hi_n, N)

        pos_inf_f32 = tl.full([], float("inf"), dtype=tl.float32)
        neg_inf_f32 = tl.full([], -float("inf"), dtype=tl.float32)
        nan_f32 = tl.full([], float("nan"), dtype=tl.float32)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        row_poison_lse = tl.zeros([BLOCK_M], dtype=tl.int1)
        row_poison_out = tl.zeros([BLOCK_M], dtype=tl.int1)

        if lo_n < hi_n:
            q_blk = tl.load(
                q_ptr
                + b_idx * stride_qb
                + h_q * stride_qh
                + offs_m[:, None] * stride_qn
                + offs_d[None, :] * stride_qd,
                mask=q_valid[:, None] & d_in_bounds[None, :],
                other=0.0,
            ).to(tl.float32)
            if not ASSUME_FINITE:
                q_fin = (q_blk == q_blk) & (tl.abs(q_blk) < pos_inf_f32)
                q_row_bad = (
                    tl.reduce(
                        (q_valid[:, None] & d_in_bounds[None, :] & (~q_fin)).to(tl.int32),
                        axis=1,
                        combine_fn=_bit_or_i32,
                    )
                    != 0
                )
                q_blk = tl.where(q_fin, q_blk, 0.0)
            else:
                q_row_bad = tl.zeros([BLOCK_M], dtype=tl.int1)

            sm_scale_f32 = tl.full([], SM_SCALE, dtype=tl.float32)
            cap_f32 = tl.full([], SOFTCAP, dtype=tl.float32)
            inv_cap_f32 = tl.where(cap_f32 > 0.0, 1.0 / cap_f32, 0.0)

            # Phase 2: Unconditional software-pipelined cp.async loop over active span [lo_n, hi_n).
            for start_n in range(lo_n, hi_n, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)
                n_in_bounds = offs_n < N
                fm8_n = tl.load(
                    fm8_ptr + b_idx * stride_fb + offs_n * stride_fn, mask=n_in_bounds, other=-2
                )
                if HAS_MASK:
                    k_valid = n_in_bounds & (
                        tl.load(
                            mask_ptr + b_idx * stride_mb + offs_n * stride_mn,
                            mask=n_in_bounds,
                            other=0,
                        )
                        != 0
                    )
                else:
                    k_valid = n_in_bounds

                k_blk = tl.load(
                    k_ptr
                    + b_idx * stride_kb
                    + h_q * stride_kh
                    + offs_n[:, None] * stride_kn
                    + offs_d[None, :] * stride_kd,
                    mask=k_valid[:, None] & d_in_bounds[None, :],
                    other=0.0,
                ).to(tl.float32)
                v_blk = tl.load(
                    v_ptr
                    + b_idx * stride_vb
                    + h_q * stride_vh
                    + offs_n[:, None] * stride_vn
                    + offs_d[None, :] * stride_vd,
                    mask=k_valid[:, None] & d_in_bounds[None, :],
                    other=0.0,
                ).to(tl.float32)

                # Hard FM-8 partition mask BEFORE any score accumulation (0.000e+00 bleed!)
                pair_valid = (
                    (fm8_m[:, None] == fm8_n[None, :]) & q_valid[:, None] & k_valid[None, :]
                )

                if ASSUME_FINITE:
                    s = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee") * sm_scale_f32
                    if USE_SOFTCAP:
                        s = cap_f32 * _ssa_tanh_rn_f32(s * inv_cap_f32)
                    s_masked = tl.where(pair_valid, s, neg_inf_f32)
                    m_new = tl.maximum(m_i, tl.max(s_masked, axis=1))
                    row_active = m_new > -pos_inf_f32
                    prev_active = m_i > -pos_inf_f32
                    m_new_safe = tl.where(row_active, m_new, 0.0)
                    alpha = tl.where(
                        prev_active & row_active,
                        _ssa_exp2_rn_f32((m_i - m_new_safe) * _SSA_LOG2E),
                        0.0,
                    )
                    p_valid = pair_valid & row_active[:, None]
                    p = tl.where(
                        p_valid,
                        _ssa_exp2_rn_f32(
                            tl.where(p_valid, (s - m_new_safe[:, None]) * _SSA_LOG2E, -1e9)
                        ),
                        0.0,
                    )
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc = tl.dot(p, v_blk, acc=acc * alpha[:, None], input_precision="ieee")
                    m_i = m_new
                else:
                    k_fin = (k_blk == k_blk) & (tl.abs(k_blk) < pos_inf_f32)
                    v_fin = (v_blk == v_blk) & (tl.abs(v_blk) < pos_inf_f32)
                    kd_act = k_valid[:, None] & d_in_bounds[None, :]
                    kv_bad_bits = tl.reduce(
                        (kd_act & (~k_fin)).to(tl.int32) | ((kd_act & (~v_fin)).to(tl.int32) << 1),
                        axis=1,
                        combine_fn=_bit_or_i32,
                    )
                    k_col_bad = (kv_bad_bits & 1) != 0
                    v_col_bad = (kv_bad_bits & 2) != 0
                    k_clean = tl.where(k_fin, k_blk, 0.0)
                    v_clean = tl.where(v_fin, v_blk, 0.0)

                    s = tl.dot(q_blk, tl.trans(k_clean), input_precision="ieee") * sm_scale_f32
                    if USE_SOFTCAP:
                        s = cap_f32 * _ssa_tanh_rn_f32(s * inv_cap_f32)

                    s_fin = (s == s) & (tl.abs(s) < pos_inf_f32)
                    s_clean = tl.where(s_fin, s, 0.0)
                    row_bits = tl.reduce(
                        pair_valid.to(tl.int32)
                        | ((pair_valid & (~s_fin)).to(tl.int32) << 1)
                        | ((pair_valid & k_col_bad[None, :]).to(tl.int32) << 2)
                        | ((pair_valid & v_col_bad[None, :]).to(tl.int32) << 3),
                        axis=1,
                        combine_fn=_bit_or_i32,
                    )
                    row_has_pair = (row_bits & 1) != 0
                    bad_s_row = (row_bits & 2) != 0
                    bad_k_row = (row_bits & 4) != 0
                    bad_v_row = (row_bits & 8) != 0
                    row_poison_lse = (
                        row_poison_lse | (q_row_bad & row_has_pair) | bad_k_row | bad_s_row
                    )
                    row_poison_out = row_poison_out | row_poison_lse | bad_v_row

                    s_masked = tl.where(pair_valid & s_fin, s_clean, neg_inf_f32)
                    m_new = tl.maximum(m_i, tl.max(s_masked, axis=1))
                    row_active = (m_new == m_new) & (tl.abs(m_new) < pos_inf_f32)
                    prev_active = (m_i == m_i) & (tl.abs(m_i) < pos_inf_f32)
                    m_new_safe = tl.where(row_active, m_new, 0.0)
                    alpha = tl.where(
                        prev_active & row_active,
                        _ssa_exp2_rn_f32((m_i - m_new_safe) * _SSA_LOG2E),
                        0.0,
                    )
                    p_valid = pair_valid & s_fin & row_active[:, None]
                    p = tl.where(
                        p_valid,
                        _ssa_exp2_rn_f32(
                            tl.where(p_valid, (s_clean - m_new_safe[:, None]) * _SSA_LOG2E, -1e9)
                        ),
                        0.0,
                    )
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc = tl.dot(p, v_clean, acc=acc * alpha[:, None], input_precision="ieee")
                    m_i = m_new

        valid_row = (l_i > 0.0) & (m_i == m_i) & (tl.abs(m_i) < pos_inf_f32)
        safe_l = tl.where(valid_row, l_i, 1.0)
        out = tl.where(valid_row[:, None], acc / safe_l[:, None], 0.0)
        lse = tl.where(valid_row, m_i + tl.math.log(safe_l), neg_inf_f32)
        if not ASSUME_FINITE:
            out = tl.where(row_poison_out[:, None], nan_f32, out)
            lse = tl.where(row_poison_lse, nan_f32, lse)

        tl.store(
            out_ptr
            + b_idx * stride_ob
            + h_q * stride_oh
            + offs_m[:, None] * stride_on
            + offs_d[None, :] * stride_od,
            out,
            mask=m_in_bounds[:, None] & d_in_bounds[None, :],
            eviction_policy="evict_first",
        )
        tl.store(
            lse_ptr + b_idx * stride_lb + h_q * stride_lh + offs_m * stride_ln,
            lse,
            mask=m_in_bounds,
            eviction_policy="evict_first",
        )

    @triton.autotune(
        configs=_SM12X_ATTN_FWD_CONFIGS,
        key=["N_BUCKET", "BLOCK_D", "HAS_MASK", "USE_SOFTCAP", "NUM_SPLITS"],
        prune_configs_by={"early_config_prune": _prune_sm12x_attn_configs},
    )
    @triton.jit
    def _csssa_fm8_fwd_splitn_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        fm8_ptr,
        mask_ptr,
        acc_part_ptr,
        m_part_ptr,
        l_part_ptr,
        poison_part_ptr,
        stride_qb,
        stride_qh,
        stride_qn,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_fb,
        stride_fn,
        stride_mb,
        stride_mn,
        stride_aps,
        stride_apb,
        stride_aph,
        stride_apn,
        stride_apd,
        stride_mps,
        stride_mpb,
        stride_mph,
        stride_mpn,
        H_Q: tl.constexpr,
        NUM_BH,
        N,
        N_BUCKET: tl.constexpr,
        D: tl.constexpr,
        SM_SCALE,
        SOFTCAP,
        NUM_SPLITS: tl.constexpr,
        HAS_MASK: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        ASSUME_FINITE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        """Deterministic Split-N forward kernel for K2-CSSSA (saturates sm_120 188 SMs!)."""
        num_m = tl.cdiv(N, BLOCK_M)
        pid_m, pid_bh = _swizzle_tile_bh(tl.program_id(0), num_m, NUM_BH, _SSA_GROUP_M)
        split_id = tl.program_id(1)
        b_idx = pid_bh // H_Q
        h_q = pid_bh % H_Q

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        m_in_bounds = offs_m < N
        d_in_bounds = offs_d < D

        total_n_tiles = tl.cdiv(N, BLOCK_N)
        tiles_per_split = tl.cdiv(total_n_tiles, NUM_SPLITS)
        split_lo = split_id * tiles_per_split * BLOCK_N
        split_hi = tl.minimum(N, (split_id + 1) * tiles_per_split * BLOCK_N)

        fm8_m = tl.load(
            fm8_ptr + b_idx * stride_fb + offs_m * stride_fn, mask=m_in_bounds, other=-1
        )
        if HAS_MASK:
            q_valid = m_in_bounds & (
                tl.load(
                    mask_ptr + b_idx * stride_mb + offs_m * stride_mn, mask=m_in_bounds, other=0
                )
                != 0
            )
        else:
            q_valid = m_in_bounds

        lo_n = split_hi
        hi_n = split_lo
        for scan_n in range(split_lo, split_hi, BLOCK_N):
            soffs_n = scan_n + tl.arange(0, BLOCK_N)
            sn_ib = soffs_n < split_hi
            sfm8_n = tl.load(
                fm8_ptr + b_idx * stride_fb + soffs_n * stride_fn, mask=sn_ib, other=-2
            )
            if HAS_MASK:
                sk_valid = sn_ib & (
                    tl.load(
                        mask_ptr + b_idx * stride_mb + soffs_n * stride_mn,
                        mask=sn_ib,
                        other=0,
                    )
                    != 0
                )
            else:
                sk_valid = sn_ib
            hit = (
                tl.sum(
                    ((fm8_m[:, None] == sfm8_n[None, :]) & q_valid[:, None] & sk_valid[None, :]).to(
                        tl.int32
                    )
                )
                > 0
            )
            lo_n = tl.where(hit & (scan_n < lo_n), scan_n, lo_n)
            hi_n = tl.where(hit, scan_n + BLOCK_N, hi_n)
        hi_n = tl.minimum(hi_n, split_hi)

        pos_inf_f32 = tl.full([], float("inf"), dtype=tl.float32)
        neg_inf_f32 = tl.full([], -float("inf"), dtype=tl.float32)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        row_poison_lse = tl.zeros([BLOCK_M], dtype=tl.int1)
        row_poison_out = tl.zeros([BLOCK_M], dtype=tl.int1)

        if lo_n < hi_n:
            q_blk = tl.load(
                q_ptr
                + b_idx * stride_qb
                + h_q * stride_qh
                + offs_m[:, None] * stride_qn
                + offs_d[None, :] * stride_qd,
                mask=q_valid[:, None] & d_in_bounds[None, :],
                other=0.0,
            ).to(tl.float32)
            if not ASSUME_FINITE:
                q_fin = (q_blk == q_blk) & (tl.abs(q_blk) < pos_inf_f32)
                q_row_bad = (
                    tl.reduce(
                        (q_valid[:, None] & d_in_bounds[None, :] & (~q_fin)).to(tl.int32),
                        axis=1,
                        combine_fn=_bit_or_i32,
                    )
                    != 0
                )
                q_blk = tl.where(q_fin, q_blk, 0.0)
            else:
                q_row_bad = tl.zeros([BLOCK_M], dtype=tl.int1)

            sm_scale_f32 = tl.full([], SM_SCALE, dtype=tl.float32)
            cap_f32 = tl.full([], SOFTCAP, dtype=tl.float32)
            inv_cap_f32 = tl.where(cap_f32 > 0.0, 1.0 / cap_f32, 0.0)

            for start_n in range(lo_n, hi_n, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)
                n_in_bounds = offs_n < split_hi
                fm8_n = tl.load(
                    fm8_ptr + b_idx * stride_fb + offs_n * stride_fn, mask=n_in_bounds, other=-2
                )
                if HAS_MASK:
                    k_valid = n_in_bounds & (
                        tl.load(
                            mask_ptr + b_idx * stride_mb + offs_n * stride_mn,
                            mask=n_in_bounds,
                            other=0,
                        )
                        != 0
                    )
                else:
                    k_valid = n_in_bounds

                k_blk = tl.load(
                    k_ptr
                    + b_idx * stride_kb
                    + h_q * stride_kh
                    + offs_n[:, None] * stride_kn
                    + offs_d[None, :] * stride_kd,
                    mask=k_valid[:, None] & d_in_bounds[None, :],
                    other=0.0,
                ).to(tl.float32)
                v_blk = tl.load(
                    v_ptr
                    + b_idx * stride_vb
                    + h_q * stride_vh
                    + offs_n[:, None] * stride_vn
                    + offs_d[None, :] * stride_vd,
                    mask=k_valid[:, None] & d_in_bounds[None, :],
                    other=0.0,
                ).to(tl.float32)
                pair_valid = (
                    (fm8_m[:, None] == fm8_n[None, :]) & q_valid[:, None] & k_valid[None, :]
                )

                if ASSUME_FINITE:
                    s = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee") * sm_scale_f32
                    if USE_SOFTCAP:
                        s = cap_f32 * _ssa_tanh_rn_f32(s * inv_cap_f32)
                    s_masked = tl.where(pair_valid, s, neg_inf_f32)
                    m_new = tl.maximum(m_i, tl.max(s_masked, axis=1))
                    row_active = m_new > -pos_inf_f32
                    prev_active = m_i > -pos_inf_f32
                    m_new_safe = tl.where(row_active, m_new, 0.0)
                    alpha = tl.where(
                        prev_active & row_active,
                        _ssa_exp2_rn_f32((m_i - m_new_safe) * _SSA_LOG2E),
                        0.0,
                    )
                    p_valid = pair_valid & row_active[:, None]
                    p = tl.where(
                        p_valid,
                        _ssa_exp2_rn_f32(
                            tl.where(p_valid, (s - m_new_safe[:, None]) * _SSA_LOG2E, -1e9)
                        ),
                        0.0,
                    )
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc = tl.dot(p, v_blk, acc=acc * alpha[:, None], input_precision="ieee")
                    m_i = m_new
                else:
                    k_fin = (k_blk == k_blk) & (tl.abs(k_blk) < pos_inf_f32)
                    v_fin = (v_blk == v_blk) & (tl.abs(v_blk) < pos_inf_f32)
                    kd_act = k_valid[:, None] & d_in_bounds[None, :]
                    kv_bad_bits = tl.reduce(
                        (kd_act & (~k_fin)).to(tl.int32) | ((kd_act & (~v_fin)).to(tl.int32) << 1),
                        axis=1,
                        combine_fn=_bit_or_i32,
                    )
                    k_col_bad = (kv_bad_bits & 1) != 0
                    v_col_bad = (kv_bad_bits & 2) != 0
                    k_clean = tl.where(k_fin, k_blk, 0.0)
                    v_clean = tl.where(v_fin, v_blk, 0.0)

                    s = tl.dot(q_blk, tl.trans(k_clean), input_precision="ieee") * sm_scale_f32
                    if USE_SOFTCAP:
                        s = cap_f32 * _ssa_tanh_rn_f32(s * inv_cap_f32)
                    s_fin = (s == s) & (tl.abs(s) < pos_inf_f32)
                    s_clean = tl.where(s_fin, s, 0.0)
                    row_bits = tl.reduce(
                        pair_valid.to(tl.int32)
                        | ((pair_valid & (~s_fin)).to(tl.int32) << 1)
                        | ((pair_valid & k_col_bad[None, :]).to(tl.int32) << 2)
                        | ((pair_valid & v_col_bad[None, :]).to(tl.int32) << 3),
                        axis=1,
                        combine_fn=_bit_or_i32,
                    )
                    row_has_pair = (row_bits & 1) != 0
                    bad_s_row = (row_bits & 2) != 0
                    bad_k_row = (row_bits & 4) != 0
                    bad_v_row = (row_bits & 8) != 0
                    row_poison_lse = (
                        row_poison_lse | (q_row_bad & row_has_pair) | bad_k_row | bad_s_row
                    )
                    row_poison_out = row_poison_out | row_poison_lse | bad_v_row

                    s_masked = tl.where(pair_valid & s_fin, s_clean, neg_inf_f32)
                    m_new = tl.maximum(m_i, tl.max(s_masked, axis=1))
                    row_active = (m_new == m_new) & (tl.abs(m_new) < pos_inf_f32)
                    prev_active = (m_i == m_i) & (tl.abs(m_i) < pos_inf_f32)
                    m_new_safe = tl.where(row_active, m_new, 0.0)
                    alpha = tl.where(
                        prev_active & row_active,
                        _ssa_exp2_rn_f32((m_i - m_new_safe) * _SSA_LOG2E),
                        0.0,
                    )
                    p_valid = pair_valid & s_fin & row_active[:, None]
                    p = tl.where(
                        p_valid,
                        _ssa_exp2_rn_f32(
                            tl.where(p_valid, (s_clean - m_new_safe[:, None]) * _SSA_LOG2E, -1e9)
                        ),
                        0.0,
                    )
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc = tl.dot(p, v_clean, acc=acc * alpha[:, None], input_precision="ieee")
                    m_i = m_new

        ap_ptrs = (
            acc_part_ptr
            + split_id * stride_aps
            + b_idx * stride_apb
            + h_q * stride_aph
            + offs_m[:, None] * stride_apn
            + offs_d[None, :] * stride_apd
        )
        tl.store(
            ap_ptrs,
            acc,
            mask=m_in_bounds[:, None] & d_in_bounds[None, :],
            eviction_policy="evict_first",
        )
        mp_off = split_id * stride_mps + b_idx * stride_mpb + h_q * stride_mph + offs_m * stride_mpn
        tl.store(m_part_ptr + mp_off, m_i, mask=m_in_bounds, eviction_policy="evict_first")
        tl.store(l_part_ptr + mp_off, l_i, mask=m_in_bounds, eviction_policy="evict_first")
        poison_bits = (
            row_poison_lse.to(tl.int8) | (row_poison_out.to(tl.int8) << 1)
            if not ASSUME_FINITE
            else tl.zeros([BLOCK_M], dtype=tl.int8)
        )
        tl.store(
            poison_part_ptr + mp_off, poison_bits, mask=m_in_bounds, eviction_policy="evict_first"
        )

    @triton.jit
    def _csssa_fm8_fwd_splitn_reduce_kernel(
        acc_part_ptr,
        m_part_ptr,
        l_part_ptr,
        poison_part_ptr,
        out_ptr,
        lse_ptr,
        stride_aps,
        stride_apb,
        stride_aph,
        stride_apn,
        stride_apd,
        stride_mps,
        stride_mpb,
        stride_mph,
        stride_mpn,
        stride_ob,
        stride_oh,
        stride_on,
        stride_od,
        stride_lb,
        stride_lh,
        stride_ln,
        H_Q: tl.constexpr,
        N,
        D: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        ASSUME_FINITE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        """Fixed-order zero-atomic deterministic reduction for K2-CSSSA Split-N (1D gridDim.x)."""
        pid = tl.program_id(0).to(tl.int64)
        num_m = tl.cdiv(tl.zeros([], dtype=tl.int64) + N, BLOCK_M)
        pid_m = pid % num_m
        pid_bh = pid // num_m
        b_idx = pid_bh // H_Q
        h_q = pid_bh % H_Q
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_ib = offs_m < N

        pos_inf_f32 = tl.full([], float("inf"), dtype=tl.float32)
        neg_inf_f32 = tl.full([], -float("inf"), dtype=tl.float32)
        nan_f32 = tl.full([], float("nan"), dtype=tl.float32)

        mp_base = b_idx * stride_mpb + h_q * stride_mph + offs_m * stride_mpn
        m_glob = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        poison_glob = tl.zeros([BLOCK_M], dtype=tl.int8)
        for s in tl.static_range(0, NUM_SPLITS):
            m_s = tl.load(m_part_ptr + s * stride_mps + mp_base, mask=m_ib, other=-float("inf"))
            l_s = tl.load(l_part_ptr + s * stride_mps + mp_base, mask=m_ib, other=0.0)
            s_ok = (l_s > 0.0) & (m_s == m_s) & (tl.abs(m_s) < pos_inf_f32)
            m_glob = tl.where(s_ok, tl.maximum(m_glob, m_s), m_glob)
            if not ASSUME_FINITE:
                p_s = tl.load(poison_part_ptr + s * stride_mps + mp_base, mask=m_ib, other=0)
                poison_glob = poison_glob | p_s

        glob_active = (m_glob == m_glob) & (tl.abs(m_glob) < pos_inf_f32)
        m_glob_safe = tl.where(glob_active, m_glob, 0.0)
        l_glob = tl.zeros([BLOCK_M], dtype=tl.float32)
        for s in tl.static_range(0, NUM_SPLITS):
            m_s = tl.load(m_part_ptr + s * stride_mps + mp_base, mask=m_ib, other=-float("inf"))
            l_s = tl.load(l_part_ptr + s * stride_mps + mp_base, mask=m_ib, other=0.0)
            s_ok = glob_active & (l_s > 0.0) & (m_s == m_s) & (tl.abs(m_s) < pos_inf_f32)
            w_s = tl.where(s_ok, _ssa_exp2_rn_f32((m_s - m_glob_safe) * _SSA_LOG2E), 0.0)
            l_glob += l_s * w_s

        valid_row = glob_active & (l_glob > 0.0)
        safe_l = tl.where(valid_row, l_glob, 1.0)
        inv_l = 1.0 / safe_l
        poison_lse = (poison_glob & 1) != 0
        poison_out = (poison_glob & 2) != 0

        STEP_D: tl.constexpr = 32 if BLOCK_D > 32 else BLOCK_D
        ap_base = b_idx * stride_apb + h_q * stride_aph + offs_m[:, None] * stride_apn
        o_base = out_ptr + b_idx * stride_ob + h_q * stride_oh + offs_m[:, None] * stride_on
        for d0 in range(0, D, STEP_D):
            offs_d = d0 + tl.arange(0, STEP_D)
            mask_md = m_ib[:, None] & (offs_d[None, :] < D)
            acc_d = tl.zeros([BLOCK_M, STEP_D], dtype=tl.float32)
            for sp in range(0, NUM_SPLITS):
                m_s = tl.load(
                    m_part_ptr + sp * stride_mps + mp_base, mask=m_ib, other=-float("inf")
                )
                l_s = tl.load(l_part_ptr + sp * stride_mps + mp_base, mask=m_ib, other=0.0)
                s_ok = glob_active & (l_s > 0.0) & (m_s == m_s) & (tl.abs(m_s) < pos_inf_f32)
                w_s = tl.where(s_ok, _ssa_exp2_rn_f32((m_s - m_glob_safe) * _SSA_LOG2E), 0.0)
                a_s = tl.load(
                    acc_part_ptr + sp * stride_aps + ap_base + offs_d[None, :] * stride_apd,
                    mask=mask_md,
                    other=0.0,
                )
                acc_d += a_s * w_s[:, None]
            out_d = tl.where(valid_row[:, None], acc_d * inv_l[:, None], 0.0)
            if not ASSUME_FINITE:
                out_d = tl.where(poison_out[:, None], nan_f32, out_d)
            tl.store(
                o_base + offs_d[None, :] * stride_od,
                out_d,
                mask=mask_md,
                eviction_policy="evict_first",
            )

        lse = tl.where(valid_row, m_glob + tl.math.log(safe_l), neg_inf_f32)
        if not ASSUME_FINITE:
            lse = tl.where(poison_lse, nan_f32, lse)
        tl.store(
            lse_ptr + b_idx * stride_lb + h_q * stride_lh + offs_m * stride_ln,
            lse,
            mask=m_ib,
            eviction_policy="evict_first",
        )

    @triton.autotune(
        configs=_SM12X_ATTN_BWD_CONFIGS,
        key=["N_BUCKET", "BLOCK_D", "HAS_MASK", "USE_SOFTCAP", "HAS_GRAD_LSE"],
        prune_configs_by={"early_config_prune": _prune_sm12x_attn_bwd_configs},
    )
    @triton.jit
    def _csssa_fm8_bwd_dkdv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        fm8_ptr,
        mask_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        glse_ptr,
        dk_ptr,
        dv_ptr,
        stride_qb,
        stride_qh,
        stride_qn,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_fb,
        stride_fn,
        stride_mb,
        stride_mn,
        stride_dob,
        stride_doh,
        stride_don,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_ln,
        stride_deltab,
        stride_deltah,
        stride_deltan,
        stride_glb,
        stride_glh,
        stride_gln,
        stride_dkb,
        stride_dkh,
        stride_dkn,
        stride_dkd,
        stride_dvb,
        stride_dvh,
        stride_dvn,
        stride_dvd,
        H_Q: tl.constexpr,
        NUM_BH,
        N,
        N_BUCKET: tl.constexpr,
        D: tl.constexpr,
        SM_SCALE,
        SOFTCAP,
        HAS_MASK: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        HAS_GRAD_LSE: tl.constexpr,
        ASSUME_FINITE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        num_n = tl.cdiv(N, BLOCK_N)
        pid_n, pid_bh = _swizzle_tile_bh(tl.program_id(0), num_n, NUM_BH, _SSA_GROUP_M)
        b_idx = pid_bh // H_Q
        h_q = pid_bh % H_Q

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        n_in_bounds = offs_n < N
        d_in_bounds = offs_d < D

        fm8_n = tl.load(
            fm8_ptr + b_idx * stride_fb + offs_n * stride_fn, mask=n_in_bounds, other=-2
        )
        if HAS_MASK:
            k_valid = n_in_bounds & (
                tl.load(
                    mask_ptr + b_idx * stride_mb + offs_n * stride_mn, mask=n_in_bounds, other=0
                )
                != 0
            )
        else:
            k_valid = n_in_bounds

        # Phase 1: tight [lo_m, hi_m) FM-8 tile span so Phase 2 pipelines Q/dO via cp.async!
        lo_m = N
        hi_m = 0
        for scan_m in range(0, N, BLOCK_M):
            soffs_m = scan_m + tl.arange(0, BLOCK_M)
            sm_ib = soffs_m < N
            sfm8_m = tl.load(
                fm8_ptr + b_idx * stride_fb + soffs_m * stride_fn, mask=sm_ib, other=-1
            )
            if HAS_MASK:
                sq_valid = sm_ib & (
                    tl.load(
                        mask_ptr + b_idx * stride_mb + soffs_m * stride_mn,
                        mask=sm_ib,
                        other=0,
                    )
                    != 0
                )
            else:
                sq_valid = sm_ib
            hit = (
                tl.sum(
                    ((sfm8_m[:, None] == fm8_n[None, :]) & sq_valid[:, None] & k_valid[None, :]).to(
                        tl.int32
                    )
                )
                > 0
            )
            lo_m = tl.where(hit & (scan_m < lo_m), scan_m, lo_m)
            hi_m = tl.where(hit, scan_m + BLOCK_M, hi_m)
        hi_m = tl.minimum(hi_m, N)

        pos_inf_f32 = tl.full([], float("inf"), dtype=tl.float32)
        nan_f32 = tl.full([], float("nan"), dtype=tl.float32)
        dk_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        dk_col_poison = tl.zeros([BLOCK_N], dtype=tl.int1)
        dv_col_poison = tl.zeros([BLOCK_N], dtype=tl.int1)
        sm_scale_f32 = tl.full([], SM_SCALE, dtype=tl.float32)

        if lo_m < hi_m:
            k_blk = tl.load(
                k_ptr
                + b_idx * stride_kb
                + h_q * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :] * stride_kd,
                mask=k_valid[:, None] & d_in_bounds[None, :],
                other=0.0,
            ).to(tl.float32)
            v_blk = tl.load(
                v_ptr
                + b_idx * stride_vb
                + h_q * stride_vh
                + offs_n[:, None] * stride_vn
                + offs_d[None, :] * stride_vd,
                mask=k_valid[:, None] & d_in_bounds[None, :],
                other=0.0,
            ).to(tl.float32)
            if not ASSUME_FINITE:
                k_fin = (k_blk == k_blk) & (tl.abs(k_blk) < pos_inf_f32)
                v_fin = (v_blk == v_blk) & (tl.abs(v_blk) < pos_inf_f32)
                kd_act = k_valid[:, None] & d_in_bounds[None, :]
                kv_bad_bits = tl.reduce(
                    (kd_act & (~k_fin)).to(tl.int32) | ((kd_act & (~v_fin)).to(tl.int32) << 1),
                    axis=1,
                    combine_fn=_bit_or_i32,
                )
                k_col_bad = (kv_bad_bits & 1) != 0
                v_col_bad = (kv_bad_bits & 2) != 0
                k_blk = tl.where(k_fin, k_blk, 0.0)
                v_blk = tl.where(v_fin, v_blk, 0.0)
            else:
                k_col_bad = tl.zeros([BLOCK_N], dtype=tl.int1)
                v_col_bad = tl.zeros([BLOCK_N], dtype=tl.int1)

            cap_f32 = tl.full([], SOFTCAP, dtype=tl.float32)
            inv_cap_f32 = tl.where(cap_f32 > 0.0, 1.0 / cap_f32, 0.0)

            for start_m in range(lo_m, hi_m, BLOCK_M):
                offs_m = start_m + tl.arange(0, BLOCK_M)
                m_in_bounds = offs_m < N
                fm8_m = tl.load(
                    fm8_ptr + b_idx * stride_fb + offs_m * stride_fn, mask=m_in_bounds, other=-1
                )
                if HAS_MASK:
                    q_valid = m_in_bounds & (
                        tl.load(
                            mask_ptr + b_idx * stride_mb + offs_m * stride_mn,
                            mask=m_in_bounds,
                            other=0,
                        )
                        != 0
                    )
                else:
                    q_valid = m_in_bounds

                q_blk = tl.load(
                    q_ptr
                    + b_idx * stride_qb
                    + h_q * stride_qh
                    + offs_m[:, None] * stride_qn
                    + offs_d[None, :] * stride_qd,
                    mask=q_valid[:, None] & d_in_bounds[None, :],
                    other=0.0,
                ).to(tl.float32)
                do_blk = tl.load(
                    do_ptr
                    + b_idx * stride_dob
                    + h_q * stride_doh
                    + offs_m[:, None] * stride_don
                    + offs_d[None, :] * stride_dod,
                    mask=q_valid[:, None] & d_in_bounds[None, :],
                    other=0.0,
                ).to(tl.float32)
                lse_m = tl.load(
                    lse_ptr + b_idx * stride_lb + h_q * stride_lh + offs_m * stride_ln,
                    mask=q_valid,
                    other=-float("inf"),
                ).to(tl.float32)
                delta_m = tl.load(
                    delta_ptr
                    + b_idx * stride_deltab
                    + h_q * stride_deltah
                    + offs_m * stride_deltan,
                    mask=q_valid,
                    other=0.0,
                ).to(tl.float32)
                if HAS_GRAD_LSE:
                    glse_m = tl.load(
                        glse_ptr + b_idx * stride_glb + h_q * stride_glh + offs_m * stride_gln,
                        mask=q_valid,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    glse_m = tl.zeros([BLOCK_M], dtype=tl.float32)

                pair_valid = (
                    (fm8_m[:, None] == fm8_n[None, :]) & q_valid[:, None] & k_valid[None, :]
                )

                if ASSUME_FINITE:
                    s_raw = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee") * sm_scale_f32
                    if USE_SOFTCAP:
                        tanh_u = _ssa_tanh_rn_f32(s_raw * inv_cap_f32)
                        s = cap_f32 * tanh_u
                    else:
                        s = s_raw
                    row_has_lse = lse_m > -pos_inf_f32
                    lse_safe = tl.where(row_has_lse, lse_m, 0.0)
                    p_valid = pair_valid & row_has_lse[:, None]
                    p = tl.where(
                        p_valid,
                        _ssa_exp2_rn_f32(
                            tl.where(p_valid, (s - lse_safe[:, None]) * _SSA_LOG2E, -1e9)
                        ),
                        0.0,
                    )
                    dv_acc = tl.dot(tl.trans(p), do_blk, acc=dv_acc, input_precision="ieee")
                    dp = tl.dot(do_blk, tl.trans(v_blk), input_precision="ieee")
                    ds = p * (dp - delta_m[:, None] + glse_m[:, None])
                    if USE_SOFTCAP:
                        ds_raw = ds * (1.0 - tanh_u * tanh_u)
                    else:
                        ds_raw = ds
                    ds_raw = tl.where(p_valid, ds_raw, 0.0)
                    dk_acc = tl.dot(tl.trans(ds_raw), q_blk, acc=dk_acc, input_precision="ieee")
                else:
                    q_fin = (q_blk == q_blk) & (tl.abs(q_blk) < pos_inf_f32)
                    do_fin = (do_blk == do_blk) & (tl.abs(do_blk) < pos_inf_f32)
                    qd_act = q_valid[:, None] & d_in_bounds[None, :]
                    qdo_bits = tl.reduce(
                        (qd_act & (~q_fin)).to(tl.int32)
                        | ((qd_act & (~do_fin)).to(tl.int32) << 1)
                        | ((qd_act & (do_blk != 0.0)).to(tl.int32) << 2),
                        axis=1,
                        combine_fn=_bit_or_i32,
                    )
                    q_row_bad = (qdo_bits & 1) != 0
                    do_row_bad = (qdo_bits & 2) != 0
                    do_row_nz = (qdo_bits & 4) != 0
                    q_clean = tl.where(q_fin, q_blk, 0.0)
                    do_clean = tl.where(do_fin, do_blk, 0.0)

                    delta_fin = (delta_m == delta_m) & (tl.abs(delta_m) < pos_inf_f32)
                    delta_row_bad = q_valid & (~delta_fin)
                    delta_clean = tl.where(delta_fin, delta_m, 0.0)

                    glse_fin = (glse_m == glse_m) & (tl.abs(glse_m) < pos_inf_f32)
                    glse_row_bad = q_valid & (~glse_fin)
                    glse_row_nz = q_valid & (glse_m != 0.0)
                    glse_clean = tl.where(glse_fin, glse_m, 0.0)

                    s_raw = tl.dot(q_clean, tl.trans(k_blk), input_precision="ieee") * sm_scale_f32
                    if USE_SOFTCAP:
                        tanh_u = _ssa_tanh_rn_f32(s_raw * inv_cap_f32)
                        s = cap_f32 * tanh_u
                    else:
                        s = s_raw

                    s_fin = (s == s) & (tl.abs(s) < pos_inf_f32)
                    s_clean = tl.where(s_fin, s, 0.0)
                    row_has_lse = (lse_m == lse_m) & (tl.abs(lse_m) < pos_inf_f32)
                    lse_row_bad = q_valid & ((lse_m != lse_m) | ((~row_has_lse) & (lse_m > 0.0)))
                    lse_safe = tl.where(row_has_lse, lse_m, 0.0)
                    p_valid = pair_valid & row_has_lse[:, None] & s_fin
                    p = tl.where(
                        p_valid,
                        _ssa_exp2_rn_f32(
                            tl.where(p_valid, (s_clean - lse_safe[:, None]) * _SSA_LOG2E, -1e9)
                        ),
                        0.0,
                    )
                    p_fin = (p == p) & (tl.abs(p) < pos_inf_f32)
                    p_clean = tl.where(p_fin, p, 0.0)

                    row_up_o = do_row_nz | do_row_bad
                    row_up_l = glse_row_nz | glse_row_bad
                    bad_qk = (
                        q_row_bad[:, None]
                        | lse_row_bad[:, None]
                        | k_col_bad[None, :]
                        | (~s_fin)
                        | (~p_fin)
                    )
                    dv_pair_bad = pair_valid & row_up_o[:, None] & (bad_qk | do_row_bad[:, None])

                    dv_acc = tl.dot(tl.trans(p_clean), do_clean, acc=dv_acc, input_precision="ieee")
                    dp = tl.dot(do_clean, tl.trans(v_blk), input_precision="ieee")
                    dp_fin = (dp == dp) & (tl.abs(dp) < pos_inf_f32)
                    dp_clean = tl.where(dp_fin, dp, 0.0)
                    ds = tl.where(
                        pair_valid,
                        p_clean * (dp_clean - delta_clean[:, None] + glse_clean[:, None]),
                        0.0,
                    )
                    if USE_SOFTCAP:
                        tanh_u_c = tl.where(s_fin, tanh_u, 0.0)
                        ds_raw = tl.where(pair_valid, ds * (1.0 - tanh_u_c * tanh_u_c), 0.0)
                    else:
                        ds_raw = ds
                    ds_raw_fin = (ds_raw == ds_raw) & (tl.abs(ds_raw) < pos_inf_f32)
                    ds_raw_clean = tl.where(ds_raw_fin, ds_raw, 0.0)
                    dk_pair_bad = pair_valid & (
                        (
                            row_up_o[:, None]
                            & (
                                bad_qk
                                | do_row_bad[:, None]
                                | delta_row_bad[:, None]
                                | v_col_bad[None, :]
                                | (~dp_fin)
                            )
                        )
                        | (row_up_l[:, None] & (bad_qk | glse_row_bad[:, None]))
                        | ((row_up_o[:, None] | row_up_l[:, None]) & (~ds_raw_fin))
                    )
                    col_bad_bits = tl.reduce(
                        dv_pair_bad.to(tl.int32) | (dk_pair_bad.to(tl.int32) << 1),
                        axis=0,
                        combine_fn=_bit_or_i32,
                    )
                    dv_col_poison = dv_col_poison | ((col_bad_bits & 1) != 0)
                    dk_col_poison = dk_col_poison | ((col_bad_bits & 2) != 0)
                    dk_acc = tl.dot(
                        tl.trans(ds_raw_clean), q_clean, acc=dk_acc, input_precision="ieee"
                    )

        dk_scaled = dk_acc * sm_scale_f32
        if ASSUME_FINITE:
            dk_out = tl.where(k_valid[:, None], dk_scaled, 0.0)
            dv_out = tl.where(k_valid[:, None], dv_acc, 0.0)
        else:
            dk_out = tl.where(
                k_valid[:, None], tl.where(dk_col_poison[:, None], nan_f32, dk_scaled), 0.0
            )
            dv_out = tl.where(
                k_valid[:, None], tl.where(dv_col_poison[:, None], nan_f32, dv_acc), 0.0
            )
        tl.store(
            dk_ptr
            + b_idx * stride_dkb
            + h_q * stride_dkh
            + offs_n[:, None] * stride_dkn
            + offs_d[None, :] * stride_dkd,
            dk_out,
            mask=n_in_bounds[:, None] & d_in_bounds[None, :],
            eviction_policy="evict_first",
        )
        tl.store(
            dv_ptr
            + b_idx * stride_dvb
            + h_q * stride_dvh
            + offs_n[:, None] * stride_dvn
            + offs_d[None, :] * stride_dvd,
            dv_out,
            mask=n_in_bounds[:, None] & d_in_bounds[None, :],
            eviction_policy="evict_first",
        )

    @triton.autotune(
        configs=_SM12X_ATTN_BWD_CONFIGS,
        key=["N_BUCKET", "BLOCK_D", "HAS_MASK", "USE_SOFTCAP", "HAS_GRAD_LSE"],
        prune_configs_by={"early_config_prune": _prune_sm12x_attn_bwd_configs},
    )
    @triton.jit
    def _csssa_fm8_bwd_dq_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        fm8_ptr,
        mask_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        glse_ptr,
        dq_ptr,
        stride_qb,
        stride_qh,
        stride_qn,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_fb,
        stride_fn,
        stride_mb,
        stride_mn,
        stride_dob,
        stride_doh,
        stride_don,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_ln,
        stride_deltab,
        stride_deltah,
        stride_deltan,
        stride_glb,
        stride_glh,
        stride_gln,
        stride_dqb,
        stride_dqh,
        stride_dqn,
        stride_dqd,
        H_Q: tl.constexpr,
        NUM_BH,
        N,
        N_BUCKET: tl.constexpr,
        D: tl.constexpr,
        SM_SCALE,
        SOFTCAP,
        HAS_MASK: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        HAS_GRAD_LSE: tl.constexpr,
        ASSUME_FINITE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        num_m = tl.cdiv(N, BLOCK_M)
        pid_m, pid_bh = _swizzle_tile_bh(tl.program_id(0), num_m, NUM_BH, _SSA_GROUP_M)
        b_idx = pid_bh // H_Q
        h_q = pid_bh % H_Q

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        m_in_bounds = offs_m < N
        d_in_bounds = offs_d < D

        fm8_m = tl.load(
            fm8_ptr + b_idx * stride_fb + offs_m * stride_fn, mask=m_in_bounds, other=-1
        )
        if HAS_MASK:
            q_valid = m_in_bounds & (
                tl.load(
                    mask_ptr + b_idx * stride_mb + offs_m * stride_mn, mask=m_in_bounds, other=0
                )
                != 0
            )
        else:
            q_valid = m_in_bounds

        # Phase 1: tight [lo_n, hi_n) FM-8 tile span so Phase 2 pipelines K/V via cp.async!
        lo_n = N
        hi_n = 0
        for scan_n in range(0, N, BLOCK_N):
            soffs_n = scan_n + tl.arange(0, BLOCK_N)
            sn_ib = soffs_n < N
            sfm8_n = tl.load(
                fm8_ptr + b_idx * stride_fb + soffs_n * stride_fn, mask=sn_ib, other=-2
            )
            if HAS_MASK:
                sk_valid = sn_ib & (
                    tl.load(
                        mask_ptr + b_idx * stride_mb + soffs_n * stride_mn,
                        mask=sn_ib,
                        other=0,
                    )
                    != 0
                )
            else:
                sk_valid = sn_ib
            hit = (
                tl.sum(
                    ((fm8_m[:, None] == sfm8_n[None, :]) & q_valid[:, None] & sk_valid[None, :]).to(
                        tl.int32
                    )
                )
                > 0
            )
            lo_n = tl.where(hit & (scan_n < lo_n), scan_n, lo_n)
            hi_n = tl.where(hit, scan_n + BLOCK_N, hi_n)
        hi_n = tl.minimum(hi_n, N)

        pos_inf_f32 = tl.full([], float("inf"), dtype=tl.float32)
        nan_f32 = tl.full([], float("nan"), dtype=tl.float32)
        dq_acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        dq_row_poison = tl.zeros([BLOCK_M], dtype=tl.int1)
        sm_scale_f32 = tl.full([], SM_SCALE, dtype=tl.float32)

        if lo_n < hi_n:
            q_blk = tl.load(
                q_ptr
                + b_idx * stride_qb
                + h_q * stride_qh
                + offs_m[:, None] * stride_qn
                + offs_d[None, :] * stride_qd,
                mask=q_valid[:, None] & d_in_bounds[None, :],
                other=0.0,
            ).to(tl.float32)
            do_blk = tl.load(
                do_ptr
                + b_idx * stride_dob
                + h_q * stride_doh
                + offs_m[:, None] * stride_don
                + offs_d[None, :] * stride_dod,
                mask=q_valid[:, None] & d_in_bounds[None, :],
                other=0.0,
            ).to(tl.float32)
            lse_m = tl.load(
                lse_ptr + b_idx * stride_lb + h_q * stride_lh + offs_m * stride_ln,
                mask=q_valid,
                other=-float("inf"),
            ).to(tl.float32)
            delta_m = tl.load(
                delta_ptr + b_idx * stride_deltab + h_q * stride_deltah + offs_m * stride_deltan,
                mask=q_valid,
                other=0.0,
            ).to(tl.float32)
            if HAS_GRAD_LSE:
                glse_m = tl.load(
                    glse_ptr + b_idx * stride_glb + h_q * stride_glh + offs_m * stride_gln,
                    mask=q_valid,
                    other=0.0,
                ).to(tl.float32)
            else:
                glse_m = tl.zeros([BLOCK_M], dtype=tl.float32)

            if ASSUME_FINITE:
                row_has_lse = lse_m > -pos_inf_f32
                lse_safe = tl.where(row_has_lse, lse_m, 0.0)
                q_row_bad = tl.zeros([BLOCK_M], dtype=tl.int1)
                do_row_bad = tl.zeros([BLOCK_M], dtype=tl.int1)
                delta_row_bad = tl.zeros([BLOCK_M], dtype=tl.int1)
                glse_row_bad = tl.zeros([BLOCK_M], dtype=tl.int1)
                lse_row_bad = tl.zeros([BLOCK_M], dtype=tl.int1)
                row_up_o = tl.zeros([BLOCK_M], dtype=tl.int1)
                row_up_l = tl.zeros([BLOCK_M], dtype=tl.int1)
                delta_clean = delta_m
                glse_clean = glse_m
            else:
                q_fin = (q_blk == q_blk) & (tl.abs(q_blk) < pos_inf_f32)
                do_fin = (do_blk == do_blk) & (tl.abs(do_blk) < pos_inf_f32)
                qd_act = q_valid[:, None] & d_in_bounds[None, :]
                qdo_bits = tl.reduce(
                    (qd_act & (~q_fin)).to(tl.int32)
                    | ((qd_act & (~do_fin)).to(tl.int32) << 1)
                    | ((qd_act & (do_blk != 0.0)).to(tl.int32) << 2),
                    axis=1,
                    combine_fn=_bit_or_i32,
                )
                q_row_bad = (qdo_bits & 1) != 0
                do_row_bad = (qdo_bits & 2) != 0
                do_row_nz = (qdo_bits & 4) != 0
                q_blk = tl.where(q_fin, q_blk, 0.0)
                do_blk = tl.where(do_fin, do_blk, 0.0)

                delta_fin = (delta_m == delta_m) & (tl.abs(delta_m) < pos_inf_f32)
                delta_row_bad = q_valid & (~delta_fin)
                delta_clean = tl.where(delta_fin, delta_m, 0.0)

                glse_fin = (glse_m == glse_m) & (tl.abs(glse_m) < pos_inf_f32)
                glse_row_bad = q_valid & (~glse_fin)
                glse_row_nz = q_valid & (glse_m != 0.0)
                glse_clean = tl.where(glse_fin, glse_m, 0.0)

                row_has_lse = (lse_m == lse_m) & (tl.abs(lse_m) < pos_inf_f32)
                lse_row_bad = q_valid & ((lse_m != lse_m) | ((~row_has_lse) & (lse_m > 0.0)))
                lse_safe = tl.where(row_has_lse, lse_m, 0.0)
                row_up_o = do_row_nz | do_row_bad
                row_up_l = glse_row_nz | glse_row_bad

            cap_f32 = tl.full([], SOFTCAP, dtype=tl.float32)
            inv_cap_f32 = tl.where(cap_f32 > 0.0, 1.0 / cap_f32, 0.0)

            for start_n in range(lo_n, hi_n, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)
                n_in_bounds = offs_n < N
                fm8_n = tl.load(
                    fm8_ptr + b_idx * stride_fb + offs_n * stride_fn, mask=n_in_bounds, other=-2
                )
                if HAS_MASK:
                    k_valid = n_in_bounds & (
                        tl.load(
                            mask_ptr + b_idx * stride_mb + offs_n * stride_mn,
                            mask=n_in_bounds,
                            other=0,
                        )
                        != 0
                    )
                else:
                    k_valid = n_in_bounds

                k_blk = tl.load(
                    k_ptr
                    + b_idx * stride_kb
                    + h_q * stride_kh
                    + offs_n[:, None] * stride_kn
                    + offs_d[None, :] * stride_kd,
                    mask=k_valid[:, None] & d_in_bounds[None, :],
                    other=0.0,
                ).to(tl.float32)
                v_blk = tl.load(
                    v_ptr
                    + b_idx * stride_vb
                    + h_q * stride_vh
                    + offs_n[:, None] * stride_vn
                    + offs_d[None, :] * stride_vd,
                    mask=k_valid[:, None] & d_in_bounds[None, :],
                    other=0.0,
                ).to(tl.float32)

                pair_valid = (
                    (fm8_m[:, None] == fm8_n[None, :]) & q_valid[:, None] & k_valid[None, :]
                )

                if ASSUME_FINITE:
                    s_raw = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee") * sm_scale_f32
                    if USE_SOFTCAP:
                        tanh_u = _ssa_tanh_rn_f32(s_raw * inv_cap_f32)
                        s = cap_f32 * tanh_u
                    else:
                        s = s_raw
                    p_valid = pair_valid & row_has_lse[:, None]
                    p = tl.where(
                        p_valid,
                        _ssa_exp2_rn_f32(
                            tl.where(p_valid, (s - lse_safe[:, None]) * _SSA_LOG2E, -1e9)
                        ),
                        0.0,
                    )
                    dp = tl.dot(do_blk, tl.trans(v_blk), input_precision="ieee")
                    ds = p * (dp - delta_clean[:, None] + glse_clean[:, None])
                    if USE_SOFTCAP:
                        ds_raw = ds * (1.0 - tanh_u * tanh_u)
                    else:
                        ds_raw = ds
                    ds_raw = tl.where(p_valid, ds_raw, 0.0)
                    dq_acc = tl.dot(ds_raw, k_blk, acc=dq_acc, input_precision="ieee")
                else:
                    k_fin = (k_blk == k_blk) & (tl.abs(k_blk) < pos_inf_f32)
                    v_fin = (v_blk == v_blk) & (tl.abs(v_blk) < pos_inf_f32)
                    kd_act = k_valid[:, None] & d_in_bounds[None, :]
                    kv_bad_bits = tl.reduce(
                        (kd_act & (~k_fin)).to(tl.int32) | ((kd_act & (~v_fin)).to(tl.int32) << 1),
                        axis=1,
                        combine_fn=_bit_or_i32,
                    )
                    k_col_bad = (kv_bad_bits & 1) != 0
                    v_col_bad = (kv_bad_bits & 2) != 0
                    k_clean = tl.where(k_fin, k_blk, 0.0)
                    v_clean = tl.where(v_fin, v_blk, 0.0)

                    s_raw = tl.dot(q_blk, tl.trans(k_clean), input_precision="ieee") * sm_scale_f32
                    if USE_SOFTCAP:
                        tanh_u = _ssa_tanh_rn_f32(s_raw * inv_cap_f32)
                        s = cap_f32 * tanh_u
                    else:
                        s = s_raw

                    s_fin = (s == s) & (tl.abs(s) < pos_inf_f32)
                    s_clean = tl.where(s_fin, s, 0.0)
                    p_valid = pair_valid & row_has_lse[:, None] & s_fin
                    p = tl.where(
                        p_valid,
                        _ssa_exp2_rn_f32(
                            tl.where(p_valid, (s_clean - lse_safe[:, None]) * _SSA_LOG2E, -1e9)
                        ),
                        0.0,
                    )
                    p_fin = (p == p) & (tl.abs(p) < pos_inf_f32)
                    p_clean = tl.where(p_fin, p, 0.0)

                    bad_qk = (
                        q_row_bad[:, None]
                        | lse_row_bad[:, None]
                        | k_col_bad[None, :]
                        | (~s_fin)
                        | (~p_fin)
                    )
                    dp = tl.dot(do_blk, tl.trans(v_clean), input_precision="ieee")
                    dp_fin = (dp == dp) & (tl.abs(dp) < pos_inf_f32)
                    dp_clean = tl.where(dp_fin, dp, 0.0)
                    ds = tl.where(
                        pair_valid,
                        p_clean * (dp_clean - delta_clean[:, None] + glse_clean[:, None]),
                        0.0,
                    )
                    if USE_SOFTCAP:
                        tanh_u_c = tl.where(s_fin, tanh_u, 0.0)
                        ds_raw = tl.where(pair_valid, ds * (1.0 - tanh_u_c * tanh_u_c), 0.0)
                    else:
                        ds_raw = ds
                    ds_raw_fin = (ds_raw == ds_raw) & (tl.abs(ds_raw) < pos_inf_f32)
                    ds_raw_clean = tl.where(ds_raw_fin, ds_raw, 0.0)
                    dq_pair_bad = pair_valid & (
                        (
                            row_up_o[:, None]
                            & (
                                bad_qk
                                | do_row_bad[:, None]
                                | delta_row_bad[:, None]
                                | v_col_bad[None, :]
                                | (~dp_fin)
                            )
                        )
                        | (row_up_l[:, None] & (bad_qk | glse_row_bad[:, None]))
                        | ((row_up_o[:, None] | row_up_l[:, None]) & (~ds_raw_fin))
                    )
                    dq_row_poison = dq_row_poison | (
                        tl.reduce(dq_pair_bad.to(tl.int32), axis=1, combine_fn=_bit_or_i32) != 0
                    )
                    dq_acc = tl.dot(ds_raw_clean, k_clean, acc=dq_acc, input_precision="ieee")

        dq_scaled = dq_acc * sm_scale_f32
        if ASSUME_FINITE:
            dq_out = tl.where(q_valid[:, None], dq_scaled, 0.0)
        else:
            dq_out = tl.where(
                q_valid[:, None], tl.where(dq_row_poison[:, None], nan_f32, dq_scaled), 0.0
            )
        tl.store(
            dq_ptr
            + b_idx * stride_dqb
            + h_q * stride_dqh
            + offs_m[:, None] * stride_dqn
            + offs_d[None, :] * stride_dqd,
            dq_out,
            mask=m_in_bounds[:, None] & d_in_bounds[None, :],
            eviction_policy="evict_first",
        )


# ---------------------------------------------------------------------------
# Independent FP64 Reference Oracles & Deterministic CPU Fallbacks
# ---------------------------------------------------------------------------


class _ExactSafeAttnFP64Fn(torch.autograd.Function):
    """Exact IEEE FP64 masked attention with zero ``0.0 * NaN`` bleed in fwd AND bwd (P0-2/P1-2)."""

    @staticmethod
    def forward(
        ctx: Any,
        q64: Tensor,
        k64: Tensor,
        v64: Tensor,
        pair_valid: Tensor,
        sm_scale: float,
        softcap: float,
        lse_differentiable: bool,
    ) -> tuple[Tensor, Tensor]:
        q_fin = torch.isfinite(q64)
        k_fin = torch.isfinite(k64)
        v_fin = torch.isfinite(v64)
        q_c = torch.where(q_fin, q64, torch.zeros_like(q64))
        k_c = torch.where(k_fin, k64, torch.zeros_like(k64))
        v_c = torch.where(v_fin, v64, torch.zeros_like(v64))

        q_row_bad = ~q_fin.all(dim=-1)  # [B, H, M]
        k_col_bad = ~k_fin.all(dim=-1)  # [B, H, N]
        v_col_bad = ~v_fin.all(dim=-1)  # [B, H, N]

        s_raw = torch.matmul(q_c, k_c.transpose(-1, -2)) * sm_scale
        if softcap > 0.0:
            tanh_u = torch.tanh(s_raw / softcap)
            s = softcap * tanh_u
        else:
            tanh_u = torch.empty(0, dtype=torch.float64, device=q64.device)
            s = s_raw

        s_fin = torch.isfinite(s)
        s_c = torch.where(s_fin, s, torch.zeros_like(s))
        row_has_pair = pair_valid.any(dim=-1)
        bad_s_row = (pair_valid & (~s_fin)).any(dim=-1)
        bad_k_row = (pair_valid & k_col_bad.unsqueeze(-2)).any(dim=-1)
        bad_v_row = (pair_valid & v_col_bad.unsqueeze(-2)).any(dim=-1)
        row_poison_lse = (q_row_bad & row_has_pair) | bad_k_row | bad_s_row
        row_poison_out = row_poison_lse | bad_v_row

        neg_inf = torch.full_like(s_c, -float("inf"))
        s_masked = torch.where(pair_valid & s_fin, s_c, neg_inf)
        m = torch.amax(s_masked, dim=-1, keepdim=True)
        row_active = torch.isfinite(m)
        m_safe = torch.where(row_active, m, torch.zeros_like(m))
        elem_active = pair_valid & s_fin & row_active
        p_unnorm = torch.where(
            elem_active,
            torch.exp(torch.where(elem_active, s_c - m_safe, torch.zeros_like(s_c))),
            torch.zeros_like(s_c),
        )
        denom = torch.sum(p_unnorm, dim=-1, keepdim=True)
        denom_ok = (denom > 0.0) & row_active
        safe_denom = torch.where(denom_ok, denom, torch.ones_like(denom))
        p_c = torch.where(denom_ok, p_unnorm / safe_denom, torch.zeros_like(p_unnorm))

        out_c = torch.matmul(p_c, v_c)
        lse_c = torch.where(
            denom_ok.squeeze(-1),
            m_safe.squeeze(-1) + torch.log(safe_denom.squeeze(-1)),
            torch.full(q64.shape[:-1], -float("inf"), dtype=torch.float64, device=q64.device),
        )
        nan_t = torch.full((), float("nan"), dtype=torch.float64, device=q64.device)
        out = torch.where(row_poison_out.unsqueeze(-1), nan_t, out_c)
        lse = torch.where(row_poison_lse, nan_t, lse_c)
        if not lse_differentiable:
            ctx.mark_non_differentiable(lse)

        ctx.save_for_backward(
            q_c,
            k_c,
            v_c,
            p_c,
            out_c,
            tanh_u,
            pair_valid,
            s_fin,
            q_row_bad,
            k_col_bad,
            v_col_bad,
            row_poison_lse,
            row_poison_out,
        )
        ctx.sm_scale = sm_scale
        ctx.softcap = softcap
        return out, lse

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor | None, grad_lse: Tensor | None) -> tuple[Any, ...]:
        (
            q_c,
            k_c,
            v_c,
            p_c,
            out_c,
            tanh_u,
            pair_valid,
            s_fin,
            q_row_bad,
            k_col_bad,
            v_col_bad,
            row_poison_lse,
            row_poison_out,
        ) = ctx.saved_tensors
        assert_strict_ieee_fp32_runtime(q_c.device)

        if grad_out is None:
            do_raw = torch.zeros_like(q_c)
        else:
            do_raw = _assert_ieee_float_oracle_tensor(grad_out, "grad_out").to(
                device=q_c.device, dtype=torch.float64
            )
        if grad_lse is None:
            glse_raw = torch.zeros(q_c.shape[:-1], dtype=torch.float64, device=q_c.device)
        else:
            glse_raw = _assert_ieee_float_oracle_tensor(grad_lse, "grad_lse").to(
                device=q_c.device, dtype=torch.float64
            )

        do_fin = torch.isfinite(do_raw)
        do_row_bad = ~do_fin.all(dim=-1)
        do_row_nz = (do_raw != 0.0).any(dim=-1)
        do_c = torch.where(do_fin, do_raw, torch.zeros_like(do_raw))

        glse_fin = torch.isfinite(glse_raw)
        glse_row_bad = ~glse_fin
        glse_row_nz = glse_raw != 0.0
        glse_c = torch.where(glse_fin, glse_raw, torch.zeros_like(glse_raw))

        delta_c = torch.sum(out_c * do_c, dim=-1, keepdim=True)
        delta_fin = torch.isfinite(delta_c.squeeze(-1))
        delta_row_bad = (~delta_fin) | (row_poison_out & do_row_nz)
        delta_c = torch.where(delta_fin.unsqueeze(-1), delta_c, torch.zeros_like(delta_c))

        p_fin = torch.isfinite(p_c)
        dp = torch.matmul(do_c, v_c.transpose(-1, -2))
        dp_fin = torch.isfinite(dp)
        dp_c = torch.where(dp_fin, dp, torch.zeros_like(dp))
        ds = torch.where(pair_valid, p_c * (dp_c - delta_c + glse_c.unsqueeze(-1)), 0.0)
        if ctx.softcap > 0.0:
            tanh_u_c = torch.where(s_fin, tanh_u, torch.zeros_like(tanh_u))
            ds_raw = torch.where(pair_valid, ds * (1.0 - tanh_u_c * tanh_u_c), 0.0)
        else:
            ds_raw = ds
        ds_raw_fin = torch.isfinite(ds_raw)
        ds_raw_c = torch.where(ds_raw_fin, ds_raw, torch.zeros_like(ds_raw))

        row_up_o = do_row_nz | do_row_bad
        row_up_l = glse_row_nz | glse_row_bad
        bad_qk = (
            q_row_bad.unsqueeze(-1)
            | row_poison_lse.unsqueeze(-1)
            | k_col_bad.unsqueeze(-2)
            | (~s_fin)
            | (~p_fin)
        )
        dv_pair_bad = pair_valid & row_up_o.unsqueeze(-1) & (bad_qk | do_row_bad.unsqueeze(-1))
        dqk_pair_bad = pair_valid & (
            (
                row_up_o.unsqueeze(-1)
                & (
                    bad_qk
                    | do_row_bad.unsqueeze(-1)
                    | delta_row_bad.unsqueeze(-1)
                    | v_col_bad.unsqueeze(-2)
                    | (~dp_fin)
                )
            )
            | (row_up_l.unsqueeze(-1) & (bad_qk | glse_row_bad.unsqueeze(-1)))
            | ((row_up_o | row_up_l).unsqueeze(-1) & (~ds_raw_fin))
        )

        nan_t = torch.full((), float("nan"), dtype=torch.float64, device=q_c.device)
        dq: Tensor | None = None
        dk: Tensor | None = None
        dv: Tensor | None = None
        if ctx.needs_input_grad[0]:
            dq_c = torch.matmul(ds_raw_c, k_c) * ctx.sm_scale
            dq_bad = dqk_pair_bad.any(dim=-1, keepdim=True)
            dq = torch.where(dq_bad, nan_t, dq_c)
        if ctx.needs_input_grad[1]:
            dk_c = torch.matmul(ds_raw_c.transpose(-1, -2), q_c) * ctx.sm_scale
            dk_bad = dqk_pair_bad.any(dim=-2).unsqueeze(-1)
            dk = torch.where(dk_bad, nan_t, dk_c)
        if ctx.needs_input_grad[2]:
            dv_c = torch.matmul(p_c.transpose(-1, -2), do_c)
            dv_bad = dv_pair_bad.any(dim=-2).unsqueeze(-1)
            dv = torch.where(dv_bad, nan_t, dv_c)

        return dq, dk, dv, None, None, None, None


def causal_tssa_fp64_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    valid_mask: Tensor | None = None,
    temperature: float = 1.0,
    softcap: float = 30.0,
    window_size: int | None = None,
    return_lse: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Independent exact IEEE FP64 reference oracle for causal ``T-SSA`` (differentiable)."""
    assert_strict_ieee_fp32_runtime(q.device)
    q64 = _assert_ieee_float_oracle_tensor(q, "q").to(dtype=torch.float64)
    k64 = _assert_ieee_float_oracle_tensor(k, "k").to(dtype=torch.float64)
    v64 = _assert_ieee_float_oracle_tensor(v, "v").to(dtype=torch.float64)
    if q64.ndim != 4 or k64.ndim != 4 or v64.ndim != 4:
        raise ValueError("q, k, v must be 4-D [B, H, T, D]")
    bsz, h_q, seq_len, head_dim = q64.shape
    h_kv = int(k64.shape[1])
    if k64.shape != (bsz, h_kv, seq_len, head_dim) or v64.shape != (bsz, h_kv, seq_len, head_dim):
        raise ValueError(f"Incompatible k/v shapes vs q={tuple(q64.shape)}")
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    if h_kv != h_q:
        rep = h_q // h_kv
        k64 = k64.repeat_interleave(rep, dim=1)
        v64 = v64.repeat_interleave(rep, dim=1)

    dev = q64.device
    if seq_len == 0 or bsz == 0 or h_q == 0:
        zero_link = (q64.sum() + k64.sum() + v64.sum()) * 0.0
        out0 = q64 * 0.0 + zero_link
        lse0 = torch.full((bsz, h_q, seq_len), -float("inf"), dtype=torch.float64, device=dev)
        if return_lse:
            lse0 = lse0 + zero_link
        return (out0, lse0) if return_lse else out0

    sm_scale = 1.0 / (float(temperature) * math.sqrt(float(head_dim)))
    idx = torch.arange(seq_len, device=dev, dtype=torch.int64)
    causal = idx[None, :] <= idx[:, None]  # [T, T]
    if window_size is not None:
        causal = causal & (idx[None, :] >= idx[:, None] - int(window_size) + 1)

    if valid_mask is not None:
        vm = _assert_bool_mask(valid_mask, (bsz, seq_len), "valid_mask").to(device=dev)
        pair_valid = causal[None, None, :, :] & vm[:, None, :, None] & vm[:, None, None, :]
        q_in = torch.where(vm[:, None, :, None], q64, torch.zeros_like(q64))
        k_in = torch.where(vm[:, None, :, None], k64, torch.zeros_like(k64))
        v_in = torch.where(vm[:, None, :, None], v64, torch.zeros_like(v64))
    else:
        pair_valid = causal[None, None, :, :].expand(bsz, h_q, seq_len, seq_len)
        q_in, k_in, v_in = q64, k64, v64

    out, lse = _ExactSafeAttnFP64Fn.apply(
        q_in, k_in, v_in, pair_valid, sm_scale, float(softcap), bool(return_lse)
    )
    return (out, lse) if return_lse else out


def fm8_csssa_fp64_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    fm8_id: Tensor,
    *,
    valid_mask: Tensor | None = None,
    temperature: float = 1.0,
    softcap: float = 30.0,
    return_lse: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Independent exact IEEE FP64 reference oracle for FM-8 masked ``CS-SSA``."""
    assert_strict_ieee_fp32_runtime(q.device)
    q64 = _assert_ieee_float_oracle_tensor(q, "q").to(dtype=torch.float64)
    k64 = _assert_ieee_float_oracle_tensor(k, "k").to(dtype=torch.float64)
    v64 = _assert_ieee_float_oracle_tensor(v, "v").to(dtype=torch.float64)
    if q64.ndim != 4 or k64.shape != q64.shape or v64.shape != q64.shape:
        raise ValueError("q, k, v must share 4-D shape [B, H, N, D]")
    bsz, h_q, n_assets, head_dim = q64.shape
    dev = q64.device
    fm8 = _assert_signed_int_tensor(fm8_id, "fm8_id").to(device=dev, dtype=torch.int64)
    if fm8.shape != (bsz, n_assets):
        raise ValueError(f"fm8_id shape {tuple(fm8.shape)} != expected {(bsz, n_assets)}")
    if n_assets == 0 or bsz == 0 or h_q == 0:
        zero_link = (q64.sum() + k64.sum() + v64.sum()) * 0.0
        out0 = q64 * 0.0 + zero_link
        lse0 = torch.full((bsz, h_q, n_assets), -float("inf"), dtype=torch.float64, device=dev)
        if return_lse:
            lse0 = lse0 + zero_link
        return (out0, lse0) if return_lse else out0

    same_part = fm8[:, None, :, None] == fm8[:, None, None, :]
    if valid_mask is not None:
        vm = _assert_bool_mask(valid_mask, (bsz, n_assets), "valid_mask").to(device=dev)
        pair_valid = same_part & vm[:, None, :, None] & vm[:, None, None, :]
        q_in = torch.where(vm[:, None, :, None], q64, torch.zeros_like(q64))
        k_in = torch.where(vm[:, None, :, None], k64, torch.zeros_like(k64))
        v_in = torch.where(vm[:, None, :, None], v64, torch.zeros_like(v64))
    else:
        pair_valid = same_part.expand(bsz, h_q, n_assets, n_assets)
        q_in, k_in, v_in = q64, k64, v64

    sm_scale = 1.0 / (float(temperature) * math.sqrt(float(head_dim)))
    out, lse = _ExactSafeAttnFP64Fn.apply(
        q_in, k_in, v_in, pair_valid, sm_scale, float(softcap), bool(return_lse)
    )
    return (out, lse) if return_lse else out


# ---------------------------------------------------------------------------
# Autograd Functions Wrapping Pure IEEE FP32 Blackwell Triton Kernels
# ---------------------------------------------------------------------------


_SSA_DUMMY_CACHE: dict[tuple[str, int, str], Tensor] = {}


def _canon_ssa_device_key(device: torch.device) -> tuple[str, int]:
    """Normalize ``torch.device('cuda')`` and ``torch.device('cuda:0')`` to one cache key."""
    if device.type == "cuda":
        idx = torch.cuda.current_device() if device.index is None else int(device.index)
        return ("cuda", idx)
    return (device.type, -1 if device.index is None else int(device.index))


def _get_ssa_dummy(device: torch.device, kind: Literal["mask", "glse"]) -> Tensor:
    dev_type, dev_idx = _canon_ssa_device_key(device)
    key = (dev_type, dev_idx, kind)
    cached = _SSA_DUMMY_CACHE.get(key)
    if cached is not None:
        return cached
    target_dev = torch.device(f"cuda:{dev_idx}") if dev_type == "cuda" else device
    if kind == "mask":
        t = torch.zeros((1, 1), device=target_dev, dtype=torch.int8)
    else:
        t = torch.zeros((1, 1, 1), device=target_dev, dtype=torch.float32)
    _SSA_DUMMY_CACHE[key] = t
    return t


class _FusedCausalTSSAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        valid_mask: Tensor | None,
        temperature: float,
        softcap: float,
        window_size: int | None,
        lse_differentiable: bool,
        assume_finite_fwd: bool,
        assume_finite_bwd: bool,
    ) -> tuple[Tensor, Tensor]:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        bsz, h_q, seq_len, head_dim = q_c.shape
        h_kv = int(k_c.shape[1])
        gqa_group = h_q // h_kv
        block_d = max(16, int(triton.next_power_of_2(head_dim)))

        out = torch.empty_like(q_c)
        lse = torch.empty((bsz, h_q, seq_len), device=q_c.device, dtype=torch.float32)

        has_mask = valid_mask is not None
        if has_mask:
            if valid_mask is None:
                raise RuntimeError("Internal error: valid_mask is None when has_mask is True")
            mask_i8 = valid_mask.to(device=q_c.device, dtype=torch.int8).contiguous()
            stride_mb, stride_mt = mask_i8.stride(0), mask_i8.stride(1)
        else:
            mask_i8 = _get_ssa_dummy(q_c.device, "mask")
            stride_mb, stride_mt = 0, 0

        sm_scale = 1.0 / (float(temperature) * math.sqrt(float(head_dim)))
        use_softcap = softcap > 0.0
        use_window = window_size is not None
        win_val = int(window_size) if window_size is not None else seq_len
        num_bh = bsz * h_q

        if bsz > 0 and h_q > 0 and seq_len > 0:

            def _grid(meta: dict[str, Any]) -> tuple[int]:
                return (triton.cdiv(seq_len, meta["BLOCK_M"]) * num_bh,)

            _tssa_causal_fwd_kernel[_grid](
                q_c,
                k_c,
                v_c,
                mask_i8,
                out,
                lse,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                q_c.stride(3),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                k_c.stride(3),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                v_c.stride(3),
                stride_mb,
                stride_mt,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                out.stride(3),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                H_Q=h_q,
                GQA_GROUP=gqa_group,
                NUM_BH=num_bh,
                T=seq_len,
                T_BUCKET=min(4096, int(triton.next_power_of_2(max(64, seq_len)))),
                D=head_dim,
                SM_SCALE=sm_scale,
                SOFTCAP=float(softcap),
                WINDOW_SIZE=win_val,
                HAS_MASK=has_mask,
                USE_SOFTCAP=use_softcap,
                USE_WINDOW=use_window,
                ASSUME_FINITE=bool(assume_finite_fwd),
                BLOCK_D=block_d,
                enable_reflect_ftz=False,
            )

        if not lse_differentiable:
            ctx.mark_non_differentiable(lse)
        ctx.save_for_backward(q_c, k_c, v_c, out, lse, mask_i8)
        ctx.has_mask = has_mask
        ctx.temperature = float(temperature)
        ctx.softcap = float(softcap)
        ctx.window_size = window_size
        ctx.h_kv = h_kv
        ctx.gqa_group = gqa_group
        ctx.block_d = block_d
        ctx.assume_finite_bwd = bool(assume_finite_bwd)
        return out, lse

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor | None, grad_lse: Tensor | None) -> tuple[Any, ...]:
        q_c, k_c, v_c, out, lse, mask_i8 = ctx.saved_tensors
        assert_strict_ieee_fp32_runtime(grad_out.device if grad_out is not None else q_c.device)
        if grad_out is None:
            do_c = torch.zeros_like(q_c)
        else:
            do_c = _assert_strict_fp32_tensor(grad_out, "grad_out").contiguous()
        has_glse = grad_lse is not None
        if has_glse:
            if grad_lse is None:
                raise RuntimeError("Internal error: grad_lse is None when has_glse is True")
            glse_c = _assert_strict_fp32_tensor(grad_lse, "grad_lse").contiguous()
            stride_glb, stride_glh, stride_glt = (
                glse_c.stride(0),
                glse_c.stride(1),
                glse_c.stride(2),
            )
        else:
            glse_c = _get_ssa_dummy(q_c.device, "glse")
            stride_glb, stride_glh, stride_glt = 0, 0, 0

        bsz, h_q, seq_len, head_dim = q_c.shape

        if bsz == 0 or h_q == 0 or seq_len == 0:
            return (
                torch.zeros_like(q_c),
                torch.zeros_like(k_c),
                torch.zeros_like(v_c),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        num_bh = bsz * h_q
        delta = torch.empty((bsz, h_q, seq_len), device=q_c.device, dtype=torch.float32)
        block_m_pre = 32
        _attn_bwd_preprocess_delta_kernel[(triton.cdiv(seq_len, block_m_pre) * num_bh,)](
            out,
            do_c,
            delta,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            do_c.stride(3),
            delta.stride(0),
            delta.stride(1),
            delta.stride(2),
            H_Q=h_q,
            T=seq_len,
            D=head_dim,
            BLOCK_M=block_m_pre,
            BLOCK_D=ctx.block_d,
            num_warps=4,
            num_stages=2,
            enable_reflect_ftz=False,
        )

        stride_mb = mask_i8.stride(0) if ctx.has_mask else 0
        stride_mt = mask_i8.stride(1) if ctx.has_mask else 0
        sm_scale = 1.0 / (ctx.temperature * math.sqrt(float(head_dim)))
        use_softcap = ctx.softcap > 0.0
        use_window = ctx.window_size is not None
        win_val = int(ctx.window_size) if ctx.window_size is not None else seq_len
        t_bucket = min(4096, int(triton.next_power_of_2(max(64, seq_len))))

        dq: Tensor | None = None
        dk: Tensor | None = None
        dv: Tensor | None = None

        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            dk_exp = torch.empty(
                (bsz, h_q, seq_len, head_dim), device=q_c.device, dtype=torch.float32
            )
            dv_exp = torch.empty(
                (bsz, h_q, seq_len, head_dim), device=q_c.device, dtype=torch.float32
            )

            def _grid_kv(meta: dict[str, Any]) -> tuple[int]:
                return (triton.cdiv(seq_len, meta["BLOCK_N"]) * num_bh,)

            _tssa_causal_bwd_dkdv_kernel[_grid_kv](
                q_c,
                k_c,
                v_c,
                mask_i8,
                do_c,
                lse,
                delta,
                glse_c,
                dk_exp,
                dv_exp,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                q_c.stride(3),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                k_c.stride(3),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                v_c.stride(3),
                stride_mb,
                stride_mt,
                do_c.stride(0),
                do_c.stride(1),
                do_c.stride(2),
                do_c.stride(3),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                delta.stride(0),
                delta.stride(1),
                delta.stride(2),
                stride_glb,
                stride_glh,
                stride_glt,
                dk_exp.stride(0),
                dk_exp.stride(1),
                dk_exp.stride(2),
                dk_exp.stride(3),
                dv_exp.stride(0),
                dv_exp.stride(1),
                dv_exp.stride(2),
                dv_exp.stride(3),
                H_Q=h_q,
                GQA_GROUP=ctx.gqa_group,
                NUM_BH=num_bh,
                T=seq_len,
                T_BUCKET=t_bucket,
                D=head_dim,
                SM_SCALE=sm_scale,
                SOFTCAP=ctx.softcap,
                WINDOW_SIZE=win_val,
                HAS_MASK=ctx.has_mask,
                USE_SOFTCAP=use_softcap,
                USE_WINDOW=use_window,
                HAS_GRAD_LSE=has_glse,
                ASSUME_FINITE=ctx.assume_finite_bwd,
                BLOCK_D=ctx.block_d,
                enable_reflect_ftz=False,
            )
            if ctx.gqa_group > 1:
                dk = (
                    dk_exp.view(bsz, ctx.h_kv, ctx.gqa_group, seq_len, head_dim)
                    .sum(dim=2, dtype=torch.float64)
                    .to(dtype=torch.float32)
                )
                dv = (
                    dv_exp.view(bsz, ctx.h_kv, ctx.gqa_group, seq_len, head_dim)
                    .sum(dim=2, dtype=torch.float64)
                    .to(dtype=torch.float32)
                )
            else:
                dk = dk_exp
                dv = dv_exp

        if ctx.needs_input_grad[0]:
            dq = torch.empty_like(q_c)

            def _grid_q(meta: dict[str, Any]) -> tuple[int]:
                return (triton.cdiv(seq_len, meta["BLOCK_M"]) * num_bh,)

            _tssa_causal_bwd_dq_kernel[_grid_q](
                q_c,
                k_c,
                v_c,
                mask_i8,
                do_c,
                lse,
                delta,
                glse_c,
                dq,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                q_c.stride(3),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                k_c.stride(3),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                v_c.stride(3),
                stride_mb,
                stride_mt,
                do_c.stride(0),
                do_c.stride(1),
                do_c.stride(2),
                do_c.stride(3),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                delta.stride(0),
                delta.stride(1),
                delta.stride(2),
                stride_glb,
                stride_glh,
                stride_glt,
                dq.stride(0),
                dq.stride(1),
                dq.stride(2),
                dq.stride(3),
                H_Q=h_q,
                GQA_GROUP=ctx.gqa_group,
                NUM_BH=num_bh,
                T=seq_len,
                T_BUCKET=t_bucket,
                D=head_dim,
                SM_SCALE=sm_scale,
                SOFTCAP=ctx.softcap,
                WINDOW_SIZE=win_val,
                HAS_MASK=ctx.has_mask,
                USE_SOFTCAP=use_softcap,
                USE_WINDOW=use_window,
                HAS_GRAD_LSE=has_glse,
                ASSUME_FINITE=ctx.assume_finite_bwd,
                BLOCK_D=ctx.block_d,
                enable_reflect_ftz=False,
            )

        return dq, dk, dv, None, None, None, None, None, None, None


class _FusedFM8CSSSAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        fm8_id: Tensor,
        valid_mask: Tensor | None,
        temperature: float,
        softcap: float,
        lse_differentiable: bool,
        assume_finite_fwd: bool,
        assume_finite_bwd: bool,
        fm8_fits_i8: bool,
        num_splits: int,
    ) -> tuple[Tensor, Tensor]:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        bsz, h_q, n_assets, head_dim = q_c.shape
        block_d = max(16, int(triton.next_power_of_2(head_dim)))

        # Keep fm8_id compact (int8 when already int8 or in [-128, 127], never widen to int64!).
        if fm8_id.dtype == torch.int8:
            fm8_c = fm8_id.contiguous()
        elif fm8_fits_i8:
            fm8_c = fm8_id.to(device=q_c.device, dtype=torch.int8).contiguous()
        else:
            fm8_c = fm8_id.contiguous()
        out = torch.empty_like(q_c)
        lse = torch.empty((bsz, h_q, n_assets), device=q_c.device, dtype=torch.float32)

        has_mask = valid_mask is not None
        if has_mask:
            if valid_mask is None:
                raise RuntimeError("Internal error: valid_mask is None when has_mask is True")
            mask_i8 = valid_mask.to(device=q_c.device, dtype=torch.int8).contiguous()
            stride_mb, stride_mn = mask_i8.stride(0), mask_i8.stride(1)
        else:
            mask_i8 = _get_ssa_dummy(q_c.device, "mask")
            stride_mb, stride_mn = 0, 0

        sm_scale = 1.0 / (float(temperature) * math.sqrt(float(head_dim)))
        use_softcap = softcap > 0.0
        num_bh = bsz * h_q
        n_bucket = min(4096, int(triton.next_power_of_2(max(64, n_assets))))

        if bsz > 0 and h_q > 0 and n_assets > 0:
            eff_splits = int(num_splits) if num_splits > 1 and n_assets >= 2 else 1
            if eff_splits > 1:
                acc_part = torch.empty(
                    (eff_splits, bsz, h_q, n_assets, head_dim),
                    device=q_c.device,
                    dtype=torch.float32,
                )
                m_part = torch.empty(
                    (eff_splits, bsz, h_q, n_assets), device=q_c.device, dtype=torch.float32
                )
                l_part = torch.empty(
                    (eff_splits, bsz, h_q, n_assets), device=q_c.device, dtype=torch.float32
                )
                poison_part = torch.empty(
                    (eff_splits, bsz, h_q, n_assets), device=q_c.device, dtype=torch.int8
                )

                def _grid_split(meta: dict[str, Any]) -> tuple[int, int]:
                    return (triton.cdiv(n_assets, meta["BLOCK_M"]) * num_bh, eff_splits)

                _csssa_fm8_fwd_splitn_kernel[_grid_split](
                    q_c,
                    k_c,
                    v_c,
                    fm8_c,
                    mask_i8,
                    acc_part,
                    m_part,
                    l_part,
                    poison_part,
                    q_c.stride(0),
                    q_c.stride(1),
                    q_c.stride(2),
                    q_c.stride(3),
                    k_c.stride(0),
                    k_c.stride(1),
                    k_c.stride(2),
                    k_c.stride(3),
                    v_c.stride(0),
                    v_c.stride(1),
                    v_c.stride(2),
                    v_c.stride(3),
                    fm8_c.stride(0),
                    fm8_c.stride(1),
                    stride_mb,
                    stride_mn,
                    acc_part.stride(0),
                    acc_part.stride(1),
                    acc_part.stride(2),
                    acc_part.stride(3),
                    acc_part.stride(4),
                    m_part.stride(0),
                    m_part.stride(1),
                    m_part.stride(2),
                    m_part.stride(3),
                    H_Q=h_q,
                    NUM_BH=num_bh,
                    N=n_assets,
                    N_BUCKET=n_bucket,
                    D=head_dim,
                    SM_SCALE=sm_scale,
                    SOFTCAP=float(softcap),
                    NUM_SPLITS=eff_splits,
                    HAS_MASK=has_mask,
                    USE_SOFTCAP=use_softcap,
                    ASSUME_FINITE=bool(assume_finite_fwd),
                    BLOCK_D=block_d,
                    enable_reflect_ftz=False,
                )
                block_m_red = 32
                _csssa_fm8_fwd_splitn_reduce_kernel[(triton.cdiv(n_assets, block_m_red) * num_bh,)](
                    acc_part,
                    m_part,
                    l_part,
                    poison_part,
                    out,
                    lse,
                    acc_part.stride(0),
                    acc_part.stride(1),
                    acc_part.stride(2),
                    acc_part.stride(3),
                    acc_part.stride(4),
                    m_part.stride(0),
                    m_part.stride(1),
                    m_part.stride(2),
                    m_part.stride(3),
                    out.stride(0),
                    out.stride(1),
                    out.stride(2),
                    out.stride(3),
                    lse.stride(0),
                    lse.stride(1),
                    lse.stride(2),
                    H_Q=h_q,
                    N=n_assets,
                    D=head_dim,
                    NUM_SPLITS=eff_splits,
                    ASSUME_FINITE=bool(assume_finite_fwd),
                    BLOCK_M=block_m_red,
                    BLOCK_D=block_d,
                    num_warps=4,
                    num_stages=2,
                    enable_reflect_ftz=False,
                )
            else:

                def _grid(meta: dict[str, Any]) -> tuple[int]:
                    return (triton.cdiv(n_assets, meta["BLOCK_M"]) * num_bh,)

                _csssa_fm8_fwd_kernel[_grid](
                    q_c,
                    k_c,
                    v_c,
                    fm8_c,
                    mask_i8,
                    out,
                    lse,
                    q_c.stride(0),
                    q_c.stride(1),
                    q_c.stride(2),
                    q_c.stride(3),
                    k_c.stride(0),
                    k_c.stride(1),
                    k_c.stride(2),
                    k_c.stride(3),
                    v_c.stride(0),
                    v_c.stride(1),
                    v_c.stride(2),
                    v_c.stride(3),
                    fm8_c.stride(0),
                    fm8_c.stride(1),
                    stride_mb,
                    stride_mn,
                    out.stride(0),
                    out.stride(1),
                    out.stride(2),
                    out.stride(3),
                    lse.stride(0),
                    lse.stride(1),
                    lse.stride(2),
                    H_Q=h_q,
                    NUM_BH=num_bh,
                    N=n_assets,
                    N_BUCKET=n_bucket,
                    D=head_dim,
                    SM_SCALE=sm_scale,
                    SOFTCAP=float(softcap),
                    HAS_MASK=has_mask,
                    USE_SOFTCAP=use_softcap,
                    ASSUME_FINITE=bool(assume_finite_fwd),
                    BLOCK_D=block_d,
                    enable_reflect_ftz=False,
                )

        if not lse_differentiable:
            ctx.mark_non_differentiable(lse)
        ctx.save_for_backward(q_c, k_c, v_c, fm8_c, out, lse, mask_i8)
        ctx.has_mask = has_mask
        ctx.temperature = float(temperature)
        ctx.softcap = float(softcap)
        ctx.block_d = block_d
        ctx.assume_finite_bwd = bool(assume_finite_bwd)
        return out, lse

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor | None, grad_lse: Tensor | None) -> tuple[Any, ...]:
        q_c, k_c, v_c, fm8_c, out, lse, mask_i8 = ctx.saved_tensors
        assert_strict_ieee_fp32_runtime(grad_out.device if grad_out is not None else q_c.device)
        if grad_out is None:
            do_c = torch.zeros_like(q_c)
        else:
            do_c = _assert_strict_fp32_tensor(grad_out, "grad_out").contiguous()
        has_glse = grad_lse is not None
        if has_glse:
            if grad_lse is None:
                raise RuntimeError("Internal error: grad_lse is None when has_glse is True")
            glse_c = _assert_strict_fp32_tensor(grad_lse, "grad_lse").contiguous()
            stride_glb, stride_glh, stride_gln = (
                glse_c.stride(0),
                glse_c.stride(1),
                glse_c.stride(2),
            )
        else:
            glse_c = _get_ssa_dummy(q_c.device, "glse")
            stride_glb, stride_glh, stride_gln = 0, 0, 0

        bsz, h_q, n_assets, head_dim = q_c.shape

        if bsz == 0 or h_q == 0 or n_assets == 0:
            return (
                torch.zeros_like(q_c),
                torch.zeros_like(k_c),
                torch.zeros_like(v_c),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        num_bh = bsz * h_q
        delta = torch.empty((bsz, h_q, n_assets), device=q_c.device, dtype=torch.float32)
        block_m_pre = 32
        _attn_bwd_preprocess_delta_kernel[(triton.cdiv(n_assets, block_m_pre) * num_bh,)](
            out,
            do_c,
            delta,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            do_c.stride(3),
            delta.stride(0),
            delta.stride(1),
            delta.stride(2),
            H_Q=h_q,
            T=n_assets,
            D=head_dim,
            BLOCK_M=block_m_pre,
            BLOCK_D=ctx.block_d,
            num_warps=4,
            num_stages=2,
            enable_reflect_ftz=False,
        )

        stride_mb = mask_i8.stride(0) if ctx.has_mask else 0
        stride_mn = mask_i8.stride(1) if ctx.has_mask else 0
        sm_scale = 1.0 / (ctx.temperature * math.sqrt(float(head_dim)))
        use_softcap = ctx.softcap > 0.0
        n_bucket = min(4096, int(triton.next_power_of_2(max(64, n_assets))))

        dq: Tensor | None = None
        dk: Tensor | None = None
        dv: Tensor | None = None

        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            dk = torch.empty_like(k_c)
            dv = torch.empty_like(v_c)

            def _grid_kv(meta: dict[str, Any]) -> tuple[int]:
                return (triton.cdiv(n_assets, meta["BLOCK_N"]) * num_bh,)

            _csssa_fm8_bwd_dkdv_kernel[_grid_kv](
                q_c,
                k_c,
                v_c,
                fm8_c,
                mask_i8,
                do_c,
                lse,
                delta,
                glse_c,
                dk,
                dv,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                q_c.stride(3),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                k_c.stride(3),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                v_c.stride(3),
                fm8_c.stride(0),
                fm8_c.stride(1),
                stride_mb,
                stride_mn,
                do_c.stride(0),
                do_c.stride(1),
                do_c.stride(2),
                do_c.stride(3),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                delta.stride(0),
                delta.stride(1),
                delta.stride(2),
                stride_glb,
                stride_glh,
                stride_gln,
                dk.stride(0),
                dk.stride(1),
                dk.stride(2),
                dk.stride(3),
                dv.stride(0),
                dv.stride(1),
                dv.stride(2),
                dv.stride(3),
                H_Q=h_q,
                NUM_BH=num_bh,
                N=n_assets,
                N_BUCKET=n_bucket,
                D=head_dim,
                SM_SCALE=sm_scale,
                SOFTCAP=ctx.softcap,
                HAS_MASK=ctx.has_mask,
                USE_SOFTCAP=use_softcap,
                HAS_GRAD_LSE=has_glse,
                ASSUME_FINITE=ctx.assume_finite_bwd,
                BLOCK_D=ctx.block_d,
                enable_reflect_ftz=False,
            )

        if ctx.needs_input_grad[0]:
            dq = torch.empty_like(q_c)

            def _grid_q(meta: dict[str, Any]) -> tuple[int]:
                return (triton.cdiv(n_assets, meta["BLOCK_M"]) * num_bh,)

            _csssa_fm8_bwd_dq_kernel[_grid_q](
                q_c,
                k_c,
                v_c,
                fm8_c,
                mask_i8,
                do_c,
                lse,
                delta,
                glse_c,
                dq,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                q_c.stride(3),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                k_c.stride(3),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                v_c.stride(3),
                fm8_c.stride(0),
                fm8_c.stride(1),
                stride_mb,
                stride_mn,
                do_c.stride(0),
                do_c.stride(1),
                do_c.stride(2),
                do_c.stride(3),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                delta.stride(0),
                delta.stride(1),
                delta.stride(2),
                stride_glb,
                stride_glh,
                stride_gln,
                dq.stride(0),
                dq.stride(1),
                dq.stride(2),
                dq.stride(3),
                H_Q=h_q,
                NUM_BH=num_bh,
                N=n_assets,
                N_BUCKET=n_bucket,
                D=head_dim,
                SM_SCALE=sm_scale,
                SOFTCAP=ctx.softcap,
                HAS_MASK=ctx.has_mask,
                USE_SOFTCAP=use_softcap,
                HAS_GRAD_LSE=has_glse,
                ASSUME_FINITE=ctx.assume_finite_bwd,
                BLOCK_D=ctx.block_d,
                enable_reflect_ftz=False,
            )

        return dq, dk, dv, None, None, None, None, None, None, None, None, None


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------


def fused_causal_tssa_fp32(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    valid_mask: Tensor | None = None,
    temperature: float = 1.0,
    softcap: float = 30.0,
    window_size: int | None = None,
    backend: BackendMode = "auto",
    return_lse: bool = False,
    check_finite: bool = True,
    assume_finite_inputs: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Fused pure IEEE-754 FP32 causal Temporal Selective Softmax Attention (``T-SSA``).

    Args:
        q: ``[B, H, T, D]`` strict ``torch.float32`` query tensor.
        k: ``[B, H_kv, T, D]`` strict ``torch.float32`` key tensor (``H % H_kv == 0``).
        v: ``[B, H_kv, T, D]`` strict ``torch.float32`` value tensor.
        valid_mask: Optional ``[B, T]`` ``torch.bool`` active-token mask.
        temperature: Positive temperature divisor applied alongside ``1/sqrt(D)``.
        softcap: Positive tanh logit softcap (``<= 0`` disables softcap).
        window_size: Optional positive causal sliding-window span (``j >= i - window_size + 1``).
        backend: ``"auto"`` (Triton on CUDA, deterministic FP64-accumulated CPU fallback on CPU),
            ``"triton"``, or ``"cpu"``.
        return_lse: If ``True``, returns ``(out, lse)`` both strict ``torch.float32``.
        check_finite: Fail closed with ``ValueError`` if active ``q, k, v`` contain NaN/Inf.
        assume_finite_inputs: When ``True``, caller certifies active ``q, k, v`` and backward
            ``grad_out`` are finite with bounded magnitude (no ``NaN``/``Inf`` or logit overflow),
            skipping per-tile in-kernel IEEE poison reductions in forward and backward.
    """
    q = _assert_strict_fp32_tensor(q, "q")
    k = _assert_strict_fp32_tensor(k, "k")
    v = _assert_strict_fp32_tensor(v, "v")
    assert_strict_ieee_fp32_runtime(q.device)
    if q.device != k.device or q.device != v.device:
        raise ValueError(
            f"q, k, v must reside on the same device, got {q.device}, {k.device}, {v.device}"
        )
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"q, k, v must be 4-D [B, H, T, D], got {q.shape}, {k.shape}, {v.shape}")
    bsz, h_q, seq_len, head_dim = q.shape
    h_kv = int(k.shape[1])
    if head_dim <= 0 or head_dim > 256:
        raise ValueError(f"head_dim must be in [1, 256], got {head_dim}")
    if k.shape != (bsz, h_kv, seq_len, head_dim) or v.shape != (bsz, h_kv, seq_len, head_dim):
        raise ValueError(f"k/v shape mismatch against q={tuple(q.shape)}: k={k.shape}, v={v.shape}")
    if h_kv <= 0 or h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or float(temperature) <= 0.0
    ):
        raise ValueError(f"temperature must be finite > 0, got {temperature!r}")
    if (
        isinstance(softcap, bool)
        or not isinstance(softcap, (int, float))
        or not math.isfinite(float(softcap))
    ):
        raise ValueError(f"softcap must be finite float, got {softcap!r}")
    if window_size is not None and (
        isinstance(window_size, bool) or not isinstance(window_size, int) or window_size <= 0
    ):
        raise ValueError(f"window_size must be positive int or None, got {window_size!r}")
    if (
        not isinstance(return_lse, bool)
        or not isinstance(check_finite, bool)
        or not isinstance(assume_finite_inputs, bool)
    ):
        raise TypeError("return_lse, check_finite, and assume_finite_inputs must be strict bool")
    if valid_mask is not None:
        valid_mask = _assert_bool_mask(valid_mask, (bsz, seq_len), "valid_mask")
        if valid_mask.device != q.device:
            raise ValueError(f"valid_mask device {valid_mask.device} != q device {q.device}")

    temp_f = float(temperature)
    assume_finite_fwd = assume_finite_inputs
    assume_finite_bwd = assume_finite_inputs
    if check_finite and bsz > 0 and h_q > 0 and seq_len > 0:
        # Single coalesced D2H sync (replaces 3 sequential .item() calls) while keeping
        # default check_finite={True,False} bit-exact (same cubin unless assume_finite_inputs=True).
        if valid_mask is not None:
            vm4 = valid_mask[:, None, :, None]
            all_fin = bool(
                (
                    torch.where(vm4, torch.isfinite(q), True).all()
                    & torch.where(vm4, torch.isfinite(k), True).all()
                    & torch.where(vm4, torch.isfinite(v), True).all()
                ).item()
            )
            if not all_fin:
                raise ValueError(
                    "NON-FINITE active values in q, k, or v passed to fused_causal_tssa_fp32"
                )
        else:
            all_fin = bool(
                (torch.isfinite(q).all() & torch.isfinite(k).all() & torch.isfinite(v).all()).item()
            )
            if not all_fin:
                raise ValueError("NON-FINITE values in q, k, or v passed to fused_causal_tssa_fp32")

    eff_backend = _resolve_backend(backend, q.device)
    if eff_backend == "triton":
        out, lse = _FusedCausalTSSAFn.apply(
            q,
            k,
            v,
            valid_mask,
            temp_f,
            float(softcap),
            window_size,
            bool(return_lse),
            bool(assume_finite_fwd),
            bool(assume_finite_bwd),
        )
        return (out, lse) if return_lse else out

    if return_lse:
        out64, lse64 = causal_tssa_fp64_reference(
            q,
            k,
            v,
            valid_mask=valid_mask,
            temperature=temp_f,
            softcap=float(softcap),
            window_size=window_size,
            return_lse=True,
        )
        out32 = _attach_strict_fp32_backward_guard(out64.to(dtype=torch.float32))
        lse32 = _attach_strict_fp32_backward_guard(lse64.to(dtype=torch.float32))
        return out32, lse32
    out64 = causal_tssa_fp64_reference(
        q,
        k,
        v,
        valid_mask=valid_mask,
        temperature=temp_f,
        softcap=float(softcap),
        window_size=window_size,
        return_lse=False,
    )
    return _attach_strict_fp32_backward_guard(out64.to(dtype=torch.float32))


def fused_fm8_csssa_fp32(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    fm8_id: Tensor,
    *,
    valid_mask: Tensor | None = None,
    temperature: float = 1.0,
    softcap: float = 30.0,
    backend: BackendMode = "auto",
    return_lse: bool = False,
    check_finite: bool = True,
    assume_finite_inputs: bool = False,
    num_splits: int | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Fused pure IEEE-754 FP32 hard FM-8 masked Cross-Sectional SSA (``CS-SSA``).

    Enforces ``fm8_id[b, i] != fm8_id[b, j] => -inf`` before softmax normalization and masks
    backward probabilities & score gradients identically, guaranteeing literal ``0.000e+00``
    cross-market bleed in both forward and backward passes.
    """
    q = _assert_strict_fp32_tensor(q, "q")
    k = _assert_strict_fp32_tensor(k, "k")
    v = _assert_strict_fp32_tensor(v, "v")
    fm8_id = _assert_signed_int_tensor(fm8_id, "fm8_id")
    assert_strict_ieee_fp32_runtime(q.device)
    if q.device != k.device or q.device != v.device or q.device != fm8_id.device:
        raise ValueError("q, k, v, and fm8_id must reside on the same device")
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError(
            f"q, k, v must share 4-D shape [B, H, N, D], got {q.shape}, {k.shape}, {v.shape}"
        )
    bsz, _h_q, n_assets, head_dim = q.shape
    if head_dim <= 0 or head_dim > 256:
        raise ValueError(f"head_dim must be in [1, 256], got {head_dim}")
    if fm8_id.shape != (bsz, n_assets):
        raise ValueError(f"fm8_id shape {tuple(fm8_id.shape)} != expected {(bsz, n_assets)}")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or float(temperature) <= 0.0
    ):
        raise ValueError(f"temperature must be finite > 0, got {temperature!r}")
    if (
        isinstance(softcap, bool)
        or not isinstance(softcap, (int, float))
        or not math.isfinite(float(softcap))
    ):
        raise ValueError(f"softcap must be finite float, got {softcap!r}")
    if (
        not isinstance(return_lse, bool)
        or not isinstance(check_finite, bool)
        or not isinstance(assume_finite_inputs, bool)
    ):
        raise TypeError("return_lse, check_finite, and assume_finite_inputs must be strict bool")
    if num_splits is not None and (
        isinstance(num_splits, bool)
        or not isinstance(num_splits, int)
        or num_splits < 1
        or num_splits > 8
    ):
        raise ValueError(f"num_splits must be int in [1, 8] or None, got {num_splits!r}")
    if valid_mask is not None:
        valid_mask = _assert_bool_mask(valid_mask, (bsz, n_assets), "valid_mask")
        if valid_mask.device != q.device:
            raise ValueError(f"valid_mask device {valid_mask.device} != q device {q.device}")

    temp_f = float(temperature)
    assume_finite_fwd = assume_finite_inputs
    assume_finite_bwd = assume_finite_inputs
    fm8_fits_i8 = fm8_id.dtype == torch.int8
    if check_finite and bsz > 0 and _h_q > 0 and n_assets > 0:
        need_fm8_range = fm8_id.dtype != torch.int8
        if valid_mask is not None:
            vm4 = valid_mask[:, None, :, None]
            qkv_ok_t = (
                torch.where(vm4, torch.isfinite(q), True).all()
                & torch.where(vm4, torch.isfinite(k), True).all()
                & torch.where(vm4, torch.isfinite(v), True).all()
            )
            if need_fm8_range:
                fm8_ok_t = ((fm8_id >= -128) & (fm8_id <= 127)).all()
                flags = int((qkv_ok_t.to(torch.int32) | (fm8_ok_t.to(torch.int32) << 1)).item())
                all_fin = (flags & 1) != 0
                fm8_fits_i8 = (flags & 2) != 0
            else:
                all_fin = bool(qkv_ok_t.item())
            if not all_fin:
                raise ValueError(
                    "NON-FINITE active values in q, k, or v passed to fused_fm8_csssa_fp32"
                )
        else:
            qkv_ok_t = torch.isfinite(q).all() & torch.isfinite(k).all() & torch.isfinite(v).all()
            if need_fm8_range:
                fm8_ok_t = ((fm8_id >= -128) & (fm8_id <= 127)).all()
                flags = int((qkv_ok_t.to(torch.int32) | (fm8_ok_t.to(torch.int32) << 1)).item())
                all_fin = (flags & 1) != 0
                fm8_fits_i8 = (flags & 2) != 0
            else:
                all_fin = bool(qkv_ok_t.item())
            if not all_fin:
                raise ValueError("NON-FINITE values in q, k, or v passed to fused_fm8_csssa_fp32")

    eff_backend = _resolve_backend(backend, q.device)
    if eff_backend == "triton":
        eff_splits = (
            int(num_splits)
            if num_splits is not None
            else _select_csssa_num_splits(q.device, bsz, _h_q, n_assets)
        )
        out, lse = _FusedFM8CSSSAFn.apply(
            q,
            k,
            v,
            fm8_id,
            valid_mask,
            temp_f,
            float(softcap),
            bool(return_lse),
            bool(assume_finite_fwd),
            bool(assume_finite_bwd),
            bool(fm8_fits_i8),
            eff_splits,
        )
        return (out, lse) if return_lse else out

    if return_lse:
        out64, lse64 = fm8_csssa_fp64_reference(
            q,
            k,
            v,
            fm8_id,
            valid_mask=valid_mask,
            temperature=temp_f,
            softcap=float(softcap),
            return_lse=True,
        )
        out32 = _attach_strict_fp32_backward_guard(out64.to(dtype=torch.float32))
        lse32 = _attach_strict_fp32_backward_guard(lse64.to(dtype=torch.float32))
        return out32, lse32
    out64 = fm8_csssa_fp64_reference(
        q,
        k,
        v,
        fm8_id,
        valid_mask=valid_mask,
        temperature=temp_f,
        softcap=float(softcap),
        return_lse=False,
    )
    return _attach_strict_fp32_backward_guard(out64.to(dtype=torch.float32))


if _HAS_TRITON:

    @triton.jit
    def _w5_add_rn_f64(a, b):
        return tl.inline_asm_elementwise(
            asm="add.rn.f64 $0, $1, $2;",
            constraints="=d,d,d",
            args=[a, b],
            dtype=tl.float64,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _w5_sub_rn_f64(a, b):
        return tl.inline_asm_elementwise(
            asm="sub.rn.f64 $0, $1, $2;",
            constraints="=d,d,d",
            args=[a, b],
            dtype=tl.float64,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _w5_mul_rn_f64(a, b):
        return tl.inline_asm_elementwise(
            asm="mul.rn.f64 $0, $1, $2;",
            constraints="=d,d,d",
            args=[a, b],
            dtype=tl.float64,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _w5_fma_rn_f64(a, b, c):
        return tl.inline_asm_elementwise(
            asm="fma.rn.f64 $0, $1, $2, $3;",
            constraints="=d,d,d,d",
            args=[a, b, c],
            dtype=tl.float64,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _w5_two_sum_f64(a, b):
        s = _w5_add_rn_f64(a, b)
        bb = _w5_sub_rn_f64(s, a)
        e = _w5_add_rn_f64(_w5_sub_rn_f64(a, _w5_sub_rn_f64(s, bb)), _w5_sub_rn_f64(b, bb))
        return s, e

    @triton.jit
    def _w5_two_prod_f64(a, b):
        p = _w5_mul_rn_f64(a, b)
        e = _w5_fma_rn_f64(a, b, -p)
        return p, e

    @triton.jit
    def _w5_three_limb_add_f64(s0, s1, s2, x):
        t0, e0 = _w5_two_sum_f64(s0, x)
        t1, e1 = _w5_two_sum_f64(s1, e0)
        t2 = _w5_add_rn_f64(s2, e1)
        r0, u0 = _w5_two_sum_f64(t0, t1)
        r1, u1 = _w5_two_sum_f64(u0, t2)
        return r0, r1, u1

    @triton.jit
    def _w5_fp64_pv_twosum_3limb_dense_kernel(
        P_ptr,
        V_ptr,
        O_HI_ptr,
        O_MD_ptr,
        O_LO_ptr,
        stride_p_b,
        stride_p_m,
        stride_p_k,
        stride_v_b,
        stride_v_k,
        stride_v_d,
        stride_o_b,
        stride_o_m,
        stride_o_d,
        Q_len,
        K_len,
        D_len,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Pure-IEEE FP64 3-limb Knuth TwoSum register-resident PV matmul (0 .ftz, 0 stack)."""
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        m_valid = offs_m < Q_len
        d_valid = offs_d < D_len

        s0 = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float64)
        s1 = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float64)
        s2 = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float64)

        p_base = P_ptr + pid_b * stride_p_b + offs_m * stride_p_m
        v_base = V_ptr + pid_b * stride_v_b + offs_d * stride_v_d

        for k_idx in range(0, K_len):
            p_k = tl.load(p_base + k_idx * stride_p_k, mask=m_valid, other=0.0)
            v_k = tl.load(v_base + k_idx * stride_v_k, mask=d_valid, other=0.0)
            # Bitwise masked-key invariance: p_k == 0.0 zeroes v BEFORE TwoProd!
            p_act = p_k != 0.0
            p_mat = tl.where(p_act[:, None], p_k[:, None], 0.0)
            v_mat = tl.where(p_act[:, None], v_k[None, :], 0.0)
            prod_hi, prod_lo = _w5_two_prod_f64(p_mat, v_mat)
            s0, s1, s2 = _w5_three_limb_add_f64(s0, s1, s2, prod_hi)
            s0, s1, s2 = _w5_three_limb_add_f64(s0, s1, s2, prod_lo)

        o_offs = pid_b * stride_o_b + offs_m[:, None] * stride_o_m + offs_d[None, :] * stride_o_d
        o_mask = m_valid[:, None] & d_valid[None, :]
        tl.store(O_HI_ptr + o_offs, s0, mask=o_mask)
        tl.store(O_MD_ptr + o_offs, s1, mask=o_mask)
        tl.store(O_LO_ptr + o_offs, s2, mask=o_mask)

    @triton.jit
    def _w5_fp64_pv_twosum_3limb_gathered_kernel(
        P_ptr,
        V_ptr,
        O_HI_ptr,
        O_MD_ptr,
        O_LO_ptr,
        stride_p_b,
        stride_p_m,
        stride_p_k,
        stride_v_b,
        stride_v_m,
        stride_v_k,
        stride_v_d,
        stride_o_b,
        stride_o_m,
        stride_o_d,
        Q_len,
        K_len,
        D_len,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Pure-IEEE FP64 3-limb Knuth TwoSum gathered PV contraction (0 .ftz, 0 stack)."""
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        m_valid = offs_m < Q_len
        d_valid = offs_d < D_len
        md_valid = m_valid[:, None] & d_valid[None, :]

        s0 = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float64)
        s1 = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float64)
        s2 = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float64)

        p_base = P_ptr + pid_b * stride_p_b + offs_m * stride_p_m
        v_base = (
            V_ptr + pid_b * stride_v_b + offs_m[:, None] * stride_v_m + offs_d[None, :] * stride_v_d
        )

        for k_idx in range(0, K_len):
            p_k = tl.load(p_base + k_idx * stride_p_k, mask=m_valid, other=0.0)
            v_k = tl.load(v_base + k_idx * stride_v_k, mask=md_valid, other=0.0)
            p_act = p_k != 0.0
            p_mat = tl.where(p_act[:, None], p_k[:, None], 0.0)
            v_mat = tl.where(p_act[:, None], v_k, 0.0)
            prod_hi, prod_lo = _w5_two_prod_f64(p_mat, v_mat)
            s0, s1, s2 = _w5_three_limb_add_f64(s0, s1, s2, prod_hi)
            s0, s1, s2 = _w5_three_limb_add_f64(s0, s1, s2, prod_lo)

        o_offs = pid_b * stride_o_b + offs_m[:, None] * stride_o_m + offs_d[None, :] * stride_o_d
        tl.store(O_HI_ptr + o_offs, s0, mask=md_valid)
        tl.store(O_MD_ptr + o_offs, s1, mask=md_valid)
        tl.store(O_LO_ptr + o_offs, s2, mask=md_valid)


def _unbroadcast_to_shape(grad: Tensor, target_shape: tuple[int, ...]) -> Tensor:
    while grad.ndim > len(target_shape):
        grad = grad.sum(dim=0)
    for ax, (g_dim, t_dim) in enumerate(zip(grad.shape, target_shape, strict=True)):
        if t_dim == 1 and g_dim != 1:
            grad = grad.sum(dim=ax, keepdim=True)
    return grad


class _W5FP64PVTwoSum3LimbDenseFn(torch.autograd.Function):
    """Fused 3-limb Knuth TwoSum FP64 dense PV (replaces 1,355-launch 12-band frexp loop)."""

    @staticmethod
    def forward(p_blk_64: Tensor, v_blk_clean: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        lead_shape = torch.broadcast_shapes(p_blk_64.shape[:-2], v_blk_clean.shape[:-2])
        q_len = int(p_blk_64.shape[-2])
        k_len = int(p_blk_64.shape[-1])
        d_len = int(v_blk_clean.shape[-1])
        b_tot = math.prod(lead_shape) if lead_shape else 1

        p_3d = p_blk_64.expand(*lead_shape, q_len, k_len).reshape(b_tot, q_len, k_len)
        v_3d = v_blk_clean.expand(*lead_shape, k_len, d_len).reshape(b_tot, k_len, d_len)

        o_hi = torch.empty((b_tot, q_len, d_len), device=p_blk_64.device, dtype=torch.float64)
        o_md = torch.empty((b_tot, q_len, d_len), device=p_blk_64.device, dtype=torch.float64)
        o_lo = torch.empty((b_tot, q_len, d_len), device=p_blk_64.device, dtype=torch.float64)
        if b_tot > 0 and q_len > 0 and d_len > 0:
            block_m = 16
            block_d = 16 if d_len <= 32 else 32
            grid = (triton.cdiv(q_len, block_m), triton.cdiv(d_len, block_d), b_tot)
            _w5_fp64_pv_twosum_3limb_dense_kernel[grid](
                p_3d,
                v_3d,
                o_hi,
                o_md,
                o_lo,
                p_3d.stride(0),
                p_3d.stride(1),
                p_3d.stride(2),
                v_3d.stride(0),
                v_3d.stride(1),
                v_3d.stride(2),
                o_hi.stride(0),
                o_hi.stride(1),
                o_hi.stride(2),
                q_len,
                k_len,
                d_len,
                BLOCK_M=block_m,
                BLOCK_D=block_d,
                num_warps=4,
                num_stages=2,
                enable_reflect_ftz=False,
            )
        out_shape = (*lead_shape, q_len, d_len)
        return o_hi.reshape(out_shape), o_md.reshape(out_shape), o_lo.reshape(out_shape)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        p_blk_64, v_blk_clean = inputs
        ctx.save_for_backward(p_blk_64, v_blk_clean)
        ctx.p_shape = tuple(int(s) for s in p_blk_64.shape)
        ctx.v_shape = tuple(int(s) for s in v_blk_clean.shape)

    @staticmethod
    def backward(
        ctx: Any, grad_hi: Tensor | None, grad_md: Tensor | None, grad_lo: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None]:
        p_blk_64, v_blk_clean = ctx.saved_tensors
        # Downstream computes o_sum = o_hi + (o_md + o_lo) -> grad_hi carries exact dL/d(PV)!
        g_out = grad_hi if grad_hi is not None else (grad_md if grad_md is not None else grad_lo)
        if g_out is None:
            return None, None
        g64 = g_out.to(dtype=torch.float64)
        grad_p: Tensor | None = None
        grad_v: Tensor | None = None
        if ctx.needs_input_grad[0]:
            gp = torch.matmul(g64, v_blk_clean.transpose(-1, -2))
            grad_p = _unbroadcast_to_shape(gp, ctx.p_shape)
        if ctx.needs_input_grad[1]:
            gv = torch.matmul(p_blk_64.transpose(-1, -2), g64)
            grad_v = _unbroadcast_to_shape(gv, ctx.v_shape)
        return grad_p, grad_v


class _W5FP64PVTwoSum3LimbGatheredFn(torch.autograd.Function):
    """Fused 3-limb Knuth TwoSum FP64 gathered PV (replaces 1,355-launch 12-band frexp loop)."""

    @staticmethod
    def forward(p_blk_64: Tensor, v_blk_clean: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        lead_shape = torch.broadcast_shapes(p_blk_64.shape[:-2], v_blk_clean.shape[:-3])
        q_len = int(p_blk_64.shape[-2])
        k_len = int(p_blk_64.shape[-1])
        d_len = int(v_blk_clean.shape[-1])
        b_tot = math.prod(lead_shape) if lead_shape else 1

        p_3d = p_blk_64.expand(*lead_shape, q_len, k_len).reshape(b_tot, q_len, k_len)
        v_4d = v_blk_clean.expand(*lead_shape, q_len, k_len, d_len).reshape(
            b_tot, q_len, k_len, d_len
        )

        o_hi = torch.empty((b_tot, q_len, d_len), device=p_blk_64.device, dtype=torch.float64)
        o_md = torch.empty((b_tot, q_len, d_len), device=p_blk_64.device, dtype=torch.float64)
        o_lo = torch.empty((b_tot, q_len, d_len), device=p_blk_64.device, dtype=torch.float64)
        if b_tot > 0 and q_len > 0 and d_len > 0:
            block_m = 8
            block_d = 16 if d_len <= 32 else 32
            grid = (triton.cdiv(q_len, block_m), triton.cdiv(d_len, block_d), b_tot)
            _w5_fp64_pv_twosum_3limb_gathered_kernel[grid](
                p_3d,
                v_4d,
                o_hi,
                o_md,
                o_lo,
                p_3d.stride(0),
                p_3d.stride(1),
                p_3d.stride(2),
                v_4d.stride(0),
                v_4d.stride(1),
                v_4d.stride(2),
                v_4d.stride(3),
                o_hi.stride(0),
                o_hi.stride(1),
                o_hi.stride(2),
                q_len,
                k_len,
                d_len,
                BLOCK_M=block_m,
                BLOCK_D=block_d,
                num_warps=4,
                num_stages=2,
                enable_reflect_ftz=False,
            )
        out_shape = (*lead_shape, q_len, d_len)
        return o_hi.reshape(out_shape), o_md.reshape(out_shape), o_lo.reshape(out_shape)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        p_blk_64, v_blk_clean = inputs
        ctx.save_for_backward(p_blk_64, v_blk_clean)
        ctx.p_shape = tuple(int(s) for s in p_blk_64.shape)
        ctx.v_shape = tuple(int(s) for s in v_blk_clean.shape)

    @staticmethod
    def backward(
        ctx: Any, grad_hi: Tensor | None, grad_md: Tensor | None, grad_lo: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None]:
        p_blk_64, v_blk_clean = ctx.saved_tensors
        g_out = grad_hi if grad_hi is not None else (grad_md if grad_md is not None else grad_lo)
        if g_out is None:
            return None, None
        g64 = g_out.to(dtype=torch.float64)
        grad_p: Tensor | None = None
        grad_v: Tensor | None = None
        if ctx.needs_input_grad[0]:
            gp = torch.matmul(v_blk_clean, g64.unsqueeze(-1)).squeeze(-1)
            grad_p = _unbroadcast_to_shape(gp, ctx.p_shape)
        if ctx.needs_input_grad[1]:
            gv = p_blk_64.unsqueeze(-1) * g64.unsqueeze(-2)
            grad_v = _unbroadcast_to_shape(gv, ctx.v_shape)
        return grad_p, grad_v


def fused_fp64_pv_twosum_3limb_dense(
    p_blk_64: Tensor, v_blk_clean: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-IEEE FP64 3-limb Knuth TwoSum dense PV (`enable_reflect_ftz=False`, 0 syncs)."""
    if not _HAS_TRITON or not p_blk_64.is_cuda:
        raise RuntimeError("fused_fp64_pv_twosum_3limb_dense requires CUDA + Triton")
    return _W5FP64PVTwoSum3LimbDenseFn.apply(p_blk_64, v_blk_clean)


def fused_fp64_pv_twosum_3limb_gathered(
    p_blk_64: Tensor, v_blk_clean: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-IEEE FP64 3-limb Knuth TwoSum gathered PV (`enable_reflect_ftz=False`, 0 syncs)."""
    if not _HAS_TRITON or not p_blk_64.is_cuda:
        raise RuntimeError("fused_fp64_pv_twosum_3limb_gathered requires CUDA + Triton")
    return _W5FP64PVTwoSum3LimbGatheredFn.apply(p_blk_64, v_blk_clean)


__all__ = [
    "BLACKWELL_TARGET_SPECS",
    "MAX_DYNAMIC_SMEM_BYTES_SM12X",
    "BackendMode",
    "BlackwellTargetSpec",
    "assert_strict_ieee_fp32_runtime",
    "causal_tssa_fp64_reference",
    "enforce_strict_ieee_fp32",
    "fm8_csssa_fp64_reference",
    "fused_causal_tssa_fp32",
    "fused_fm8_csssa_fp32",
    "fused_fp64_pv_twosum_3limb_dense",
    "fused_fp64_pv_twosum_3limb_gathered",
]

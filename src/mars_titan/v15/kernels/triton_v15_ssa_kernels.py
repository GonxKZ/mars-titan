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


def assert_strict_ieee_fp32_runtime(device: torch.device | None = None) -> None:
    """Fail closed under active mixed-precision context or non-IEEE FP32 mode (#1934)."""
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
    """Estimate Blackwell CTA shared memory footprint for FP32 (4 B/elem) tiled attention."""
    # Pipelined K and V tiles in SMEM + modest alignment slack; Q remains register-resident.
    kv_stage_bytes = 2 * block_n * block_d * 4
    q_bytes = block_m * block_d * 4
    return int(num_stages * kv_stage_bytes + q_bytes // 2)


# ---------------------------------------------------------------------------
# Blackwell sm_120 & sm_121 Autotune Spaces (<= 96 KiB SMEM Ceiling)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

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

    _SM12X_ATTN_FWD_CONFIGS: list[Any] = [
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=3),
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
            # Backward pipelines 2 operand tiles (Q, dO or K, V) + stationary pair + score scratch
            est = int(stages * 2 * max(bm, bn) * block_d * 4 + 2 * min(bm, bn) * block_d * 4)
            est += int(bm * bn * 4)
            if est <= MAX_DYNAMIC_SMEM_BYTES_SM12X:
                kept.append(cfg)
        if not kept:
            return [triton.Config({"BLOCK_M": 16, "BLOCK_N": 16}, num_warps=4, num_stages=1)]
        return kept

    _SM12X_ATTN_BWD_CONFIGS: list[Any] = [
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 16}, num_warps=4, num_stages=1),
    ]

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
        T,
        T_BUCKET: tl.constexpr,
        D: tl.constexpr,
        SM_SCALE,
        SOFTCAP,
        WINDOW_SIZE,
        HAS_MASK: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        USE_WINDOW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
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

        q_fin = (q_blk == q_blk) & (tl.abs(q_blk) < pos_inf_f32)
        q_row_bad = (
            tl.sum((q_valid[:, None] & d_in_bounds[None, :] & (~q_fin)).to(tl.int32), axis=1) > 0
        )
        q_clean = tl.where(q_fin, q_blk, 0.0)

        # Online softmax state: max-shifted pure IEEE-754 FP32 (full Blackwell FP32 SFU/FMA rate).
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        row_poison_lse = tl.zeros([BLOCK_M], dtype=tl.int1)
        row_poison_out = tl.zeros([BLOCK_M], dtype=tl.int1)

        # Strictly causal key loop bounds: j <= max_m_in_tile & j >= min_m_in_tile - W + 1.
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

            k_ptrs = (
                k_ptr
                + b_idx * stride_kb
                + h_kv * stride_kh
                + offs_n[:, None] * stride_kt
                + offs_d[None, :] * stride_kd
            )
            v_ptrs = (
                v_ptr
                + b_idx * stride_vb
                + h_kv * stride_vh
                + offs_n[:, None] * stride_vt
                + offs_d[None, :] * stride_vd
            )
            k_blk = tl.load(k_ptrs, mask=k_valid[:, None] & d_in_bounds[None, :], other=0.0).to(
                tl.float32
            )
            v_blk = tl.load(v_ptrs, mask=k_valid[:, None] & d_in_bounds[None, :], other=0.0).to(
                tl.float32
            )

            # P0-2: Sanitize non-finite entries BEFORE tl.dot to eliminate 0.0 * NaN bleed
            k_fin = (k_blk == k_blk) & (tl.abs(k_blk) < pos_inf_f32)
            k_col_bad = (
                tl.sum((k_valid[:, None] & d_in_bounds[None, :] & (~k_fin)).to(tl.int32), axis=1)
                > 0
            )
            k_clean = tl.where(k_fin, k_blk, 0.0)

            v_fin = (v_blk == v_blk) & (tl.abs(v_blk) < pos_inf_f32)
            v_col_bad = (
                tl.sum((k_valid[:, None] & d_in_bounds[None, :] & (~v_fin)).to(tl.int32), axis=1)
                > 0
            )
            v_clean = tl.where(v_fin, v_blk, 0.0)

            # Strict pure IEEE-754 FP32 matmul (ZERO TF32!)
            qk = tl.dot(q_clean, tl.trans(k_clean), input_precision="ieee")
            s = qk * sm_scale_f32
            if USE_SOFTCAP:
                s = cap_f32 * libdevice.tanh(s * inv_cap_f32)

            pair_valid = (offs_n[None, :] <= offs_m[:, None]) & q_valid[:, None] & k_valid[None, :]
            if USE_WINDOW:
                pair_valid = pair_valid & (offs_n[None, :] >= (offs_m[:, None] - WINDOW_SIZE + 1))

            s_fin = (s == s) & (tl.abs(s) < pos_inf_f32)
            s_clean = tl.where(s_fin, s, 0.0)
            row_has_pair = tl.sum(pair_valid.to(tl.int32), axis=1) > 0
            bad_s_row = tl.sum((pair_valid & (~s_fin)).to(tl.int32), axis=1) > 0
            bad_k_row = tl.sum((pair_valid & k_col_bad[None, :]).to(tl.int32), axis=1) > 0
            bad_v_row = tl.sum((pair_valid & v_col_bad[None, :]).to(tl.int32), axis=1) > 0
            row_poison_lse = row_poison_lse | (q_row_bad & row_has_pair) | bad_k_row | bad_s_row
            row_poison_out = row_poison_out | row_poison_lse | bad_v_row

            s_masked = tl.where(pair_valid & s_fin, s_clean, neg_inf_f32)
            m_blk = tl.max(s_masked, axis=1)
            m_new = tl.maximum(m_i, m_blk)

            # P2-1: Exact IEEE-754 finiteness test (no -1e37 cutoff clipping valid negative logits!)
            row_active = (m_new == m_new) & (tl.abs(m_new) < pos_inf_f32)
            prev_active = (m_i == m_i) & (tl.abs(m_i) < pos_inf_f32)
            m_new_safe = tl.where(row_active, m_new, 0.0)
            alpha_arg = tl.where(prev_active & row_active, m_i - m_new_safe, 0.0)
            alpha = tl.where(prev_active & row_active, tl.math.exp(alpha_arg), 0.0)

            p_valid = pair_valid & s_fin & row_active[:, None]
            p_arg = tl.where(p_valid, s_clean - m_new_safe[:, None], -1e9)
            p = tl.where(p_valid, tl.math.exp(p_arg), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p, v_clean, input_precision="ieee")
            m_i = m_new

        valid_row = (l_i > 0.0) & (m_i == m_i) & (tl.abs(m_i) < pos_inf_f32)
        safe_l = tl.where(valid_row, l_i, 1.0)
        out = tl.where(valid_row[:, None], acc / safe_l[:, None], 0.0)
        lse = tl.where(valid_row, m_i + tl.math.log(safe_l), neg_inf_f32)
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
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H_Q
        h_q = pid_bh % H_Q

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_md = (offs_m[:, None] < T) & (offs_d[None, :] < D)

        o_val = tl.load(
            o_ptr
            + b_idx * stride_ob
            + h_q * stride_oh
            + offs_m[:, None] * stride_ot
            + offs_d[None, :] * stride_od,
            mask=mask_md,
            other=0.0,
        ).to(tl.float64)
        do_val = tl.load(
            do_ptr
            + b_idx * stride_dob
            + h_q * stride_doh
            + offs_m[:, None] * stride_dot
            + offs_d[None, :] * stride_dod,
            mask=mask_md,
            other=0.0,
        ).to(tl.float64)
        prod = tl.where(do_val != 0.0, o_val * do_val, 0.0)
        delta = tl.sum(prod, axis=1).to(tl.float32)
        tl.store(
            delta_ptr + b_idx * stride_db + h_q * stride_dh + offs_m * stride_dt,
            delta,
            mask=offs_m < T,
        )

    @triton.autotune(
        configs=_SM12X_ATTN_BWD_CONFIGS,
        key=["T_BUCKET", "BLOCK_D", "HAS_MASK", "USE_SOFTCAP", "USE_WINDOW", "HAS_GRAD_LSE"],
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
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        # Parallelized over (N_tiles, B * H_Q) -> ZERO atomics, bitwise deterministic!
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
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
        k_fin = (k_blk == k_blk) & (tl.abs(k_blk) < pos_inf_f32)
        k_col_bad = (
            tl.sum((k_valid[:, None] & d_in_bounds[None, :] & (~k_fin)).to(tl.int32), axis=1) > 0
        )
        k_clean = tl.where(k_fin, k_blk, 0.0)
        v_fin = (v_blk == v_blk) & (tl.abs(v_blk) < pos_inf_f32)
        v_col_bad = (
            tl.sum((k_valid[:, None] & d_in_bounds[None, :] & (~v_fin)).to(tl.int32), axis=1) > 0
        )
        v_clean = tl.where(v_fin, v_blk, 0.0)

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

            q_fin = (q_blk == q_blk) & (tl.abs(q_blk) < pos_inf_f32)
            q_row_bad = (
                tl.sum((q_valid[:, None] & d_in_bounds[None, :] & (~q_fin)).to(tl.int32), axis=1)
                > 0
            )
            q_clean = tl.where(q_fin, q_blk, 0.0)

            do_fin = (do_blk == do_blk) & (tl.abs(do_blk) < pos_inf_f32)
            do_row_bad = (
                tl.sum((q_valid[:, None] & d_in_bounds[None, :] & (~do_fin)).to(tl.int32), axis=1)
                > 0
            )
            do_row_nz = (
                tl.sum(
                    (q_valid[:, None] & d_in_bounds[None, :] & (do_blk != 0.0)).to(tl.int32), axis=1
                )
                > 0
            )
            do_clean = tl.where(do_fin, do_blk, 0.0)

            delta_fin = (delta_m == delta_m) & (tl.abs(delta_m) < pos_inf_f32)
            delta_row_bad = q_valid & (~delta_fin)
            delta_clean = tl.where(delta_fin, delta_m, 0.0)

            glse_fin = (glse_m == glse_m) & (tl.abs(glse_m) < pos_inf_f32)
            glse_row_bad = q_valid & (~glse_fin)
            glse_row_nz = q_valid & (glse_m != 0.0)
            glse_clean = tl.where(glse_fin, glse_m, 0.0)

            qk = tl.dot(q_clean, tl.trans(k_clean), input_precision="ieee")
            s_raw = qk * sm_scale_f32
            if USE_SOFTCAP:
                tanh_u = libdevice.tanh(s_raw * inv_cap_f32)
                s = cap_f32 * tanh_u
            else:
                tanh_u = tl.zeros_like(s_raw)
                s = s_raw

            s_fin = (s == s) & (tl.abs(s) < pos_inf_f32)
            s_clean = tl.where(s_fin, s, 0.0)
            row_has_lse = (lse_m == lse_m) & (tl.abs(lse_m) < pos_inf_f32)
            lse_row_bad = q_valid & ((lse_m != lse_m) | ((~row_has_lse) & (lse_m > 0.0)))
            lse_safe = tl.where(row_has_lse, lse_m, 0.0)
            p_valid = pair_valid & row_has_lse[:, None] & s_fin
            p_arg = tl.where(p_valid, s_clean - lse_safe[:, None], -1e9)
            p = tl.where(p_valid, tl.math.exp(p_arg), 0.0)
            p_fin = (p == p) & (tl.abs(p) < pos_inf_f32)
            p_clean = tl.where(p_fin, p, 0.0)

            row_up_o = do_row_nz | do_row_bad
            row_up_l = glse_row_nz | glse_row_bad
            bad_qk = (
                q_row_bad[:, None] | lse_row_bad[:, None] | k_col_bad[None, :] | (~s_fin) | (~p_fin)
            )
            dv_pair_bad = pair_valid & row_up_o[:, None] & (bad_qk | do_row_bad[:, None])
            dv_col_poison = dv_col_poison | (tl.sum(dv_pair_bad.to(tl.int32), axis=0) > 0)

            dv_acc += tl.dot(tl.trans(p_clean), do_clean, input_precision="ieee")
            dp = tl.dot(do_clean, tl.trans(v_clean), input_precision="ieee")
            dp_fin = (dp == dp) & (tl.abs(dp) < pos_inf_f32)
            dp_clean = tl.where(dp_fin, dp, 0.0)
            ds = tl.where(
                pair_valid, p_clean * (dp_clean - delta_clean[:, None] + glse_clean[:, None]), 0.0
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
            dk_col_poison = dk_col_poison | (tl.sum(dk_pair_bad.to(tl.int32), axis=0) > 0)
            dk_acc += tl.dot(tl.trans(ds_raw_clean), q_clean, input_precision="ieee") * sm_scale_f32

        dk_out = tl.where(k_valid[:, None], tl.where(dk_col_poison[:, None], nan_f32, dk_acc), 0.0)
        dv_out = tl.where(k_valid[:, None], tl.where(dv_col_poison[:, None], nan_f32, dv_acc), 0.0)
        tl.store(
            dk_ptr
            + b_idx * stride_dkb
            + h_q * stride_dkh
            + offs_n[:, None] * stride_dkt
            + offs_d[None, :] * stride_dkd,
            dk_out,
            mask=n_in_bounds[:, None] & d_in_bounds[None, :],
        )
        tl.store(
            dv_ptr
            + b_idx * stride_dvb
            + h_q * stride_dvh
            + offs_n[:, None] * stride_dvt
            + offs_d[None, :] * stride_dvd,
            dv_out,
            mask=n_in_bounds[:, None] & d_in_bounds[None, :],
        )

    @triton.autotune(
        configs=_SM12X_ATTN_BWD_CONFIGS,
        key=["T_BUCKET", "BLOCK_D", "HAS_MASK", "USE_SOFTCAP", "USE_WINDOW", "HAS_GRAD_LSE"],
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
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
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

        q_fin = (q_blk == q_blk) & (tl.abs(q_blk) < pos_inf_f32)
        q_row_bad = (
            tl.sum((q_valid[:, None] & d_in_bounds[None, :] & (~q_fin)).to(tl.int32), axis=1) > 0
        )
        q_clean = tl.where(q_fin, q_blk, 0.0)

        do_fin = (do_blk == do_blk) & (tl.abs(do_blk) < pos_inf_f32)
        do_row_bad = (
            tl.sum((q_valid[:, None] & d_in_bounds[None, :] & (~do_fin)).to(tl.int32), axis=1) > 0
        )
        do_row_nz = (
            tl.sum((q_valid[:, None] & d_in_bounds[None, :] & (do_blk != 0.0)).to(tl.int32), axis=1)
            > 0
        )
        do_clean = tl.where(do_fin, do_blk, 0.0)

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

            k_fin = (k_blk == k_blk) & (tl.abs(k_blk) < pos_inf_f32)
            k_col_bad = (
                tl.sum((k_valid[:, None] & d_in_bounds[None, :] & (~k_fin)).to(tl.int32), axis=1)
                > 0
            )
            k_clean = tl.where(k_fin, k_blk, 0.0)
            v_fin = (v_blk == v_blk) & (tl.abs(v_blk) < pos_inf_f32)
            v_col_bad = (
                tl.sum((k_valid[:, None] & d_in_bounds[None, :] & (~v_fin)).to(tl.int32), axis=1)
                > 0
            )
            v_clean = tl.where(v_fin, v_blk, 0.0)

            pair_valid = (offs_n[None, :] <= offs_m[:, None]) & q_valid[:, None] & k_valid[None, :]
            if USE_WINDOW:
                pair_valid = pair_valid & (offs_n[None, :] >= (offs_m[:, None] - WINDOW_SIZE + 1))

            qk = tl.dot(q_clean, tl.trans(k_clean), input_precision="ieee")
            s_raw = qk * sm_scale_f32
            if USE_SOFTCAP:
                tanh_u = libdevice.tanh(s_raw * inv_cap_f32)
                s = cap_f32 * tanh_u
            else:
                tanh_u = tl.zeros_like(s_raw)
                s = s_raw

            s_fin = (s == s) & (tl.abs(s) < pos_inf_f32)
            s_clean = tl.where(s_fin, s, 0.0)
            p_valid = pair_valid & row_has_lse[:, None] & s_fin
            p_arg = tl.where(p_valid, s_clean - lse_safe[:, None], -1e9)
            p = tl.where(p_valid, tl.math.exp(p_arg), 0.0)
            p_fin = (p == p) & (tl.abs(p) < pos_inf_f32)
            p_clean = tl.where(p_fin, p, 0.0)

            bad_qk = (
                q_row_bad[:, None] | lse_row_bad[:, None] | k_col_bad[None, :] | (~s_fin) | (~p_fin)
            )
            dp = tl.dot(do_clean, tl.trans(v_clean), input_precision="ieee")
            dp_fin = (dp == dp) & (tl.abs(dp) < pos_inf_f32)
            dp_clean = tl.where(dp_fin, dp, 0.0)
            ds = tl.where(
                pair_valid, p_clean * (dp_clean - delta_clean[:, None] + glse_clean[:, None]), 0.0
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
            dq_row_poison = dq_row_poison | (tl.sum(dq_pair_bad.to(tl.int32), axis=1) > 0)
            dq_acc += tl.dot(ds_raw_clean, k_clean, input_precision="ieee") * sm_scale_f32

        dq_out = tl.where(q_valid[:, None], tl.where(dq_row_poison[:, None], nan_f32, dq_acc), 0.0)
        tl.store(
            dq_ptr
            + b_idx * stride_dqb
            + h_q * stride_dqh
            + offs_m[:, None] * stride_dqt
            + offs_d[None, :] * stride_dqd,
            dq_out,
            mask=m_in_bounds[:, None] & d_in_bounds[None, :],
        )

    # -----------------------------------------------------------------------
    # Kernel 1B: Pure IEEE FP32 Hard FM-8 Masked CS-SSA Forward & Backward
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
        N,
        N_BUCKET: tl.constexpr,
        D: tl.constexpr,
        SM_SCALE,
        SOFTCAP,
        HAS_MASK: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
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

        q_blk = tl.load(
            q_ptr
            + b_idx * stride_qb
            + h_q * stride_qh
            + offs_m[:, None] * stride_qn
            + offs_d[None, :] * stride_qd,
            mask=q_valid[:, None] & d_in_bounds[None, :],
            other=0.0,
        ).to(tl.float32)

        pos_inf_f32 = tl.full([], float("inf"), dtype=tl.float32)
        neg_inf_f32 = tl.full([], -float("inf"), dtype=tl.float32)
        nan_f32 = tl.full([], float("nan"), dtype=tl.float32)
        q_fin = (q_blk == q_blk) & (tl.abs(q_blk) < pos_inf_f32)
        q_row_bad = (
            tl.sum((q_valid[:, None] & d_in_bounds[None, :] & (~q_fin)).to(tl.int32), axis=1) > 0
        )
        q_clean = tl.where(q_fin, q_blk, 0.0)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        row_poison_lse = tl.zeros([BLOCK_M], dtype=tl.int1)
        row_poison_out = tl.zeros([BLOCK_M], dtype=tl.int1)

        sm_scale_f32 = tl.full([], SM_SCALE, dtype=tl.float32)
        cap_f32 = tl.full([], SOFTCAP, dtype=tl.float32)
        inv_cap_f32 = tl.where(cap_f32 > 0.0, 1.0 / cap_f32, 0.0)

        for start_n in range(0, N, BLOCK_N):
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

            # Hard FM-8 partition mask BEFORE any score accumulation (0.000e+00 cross-market bleed!)
            pair_valid = (fm8_m[:, None] == fm8_n[None, :]) & q_valid[:, None] & k_valid[None, :]
            if tl.sum(pair_valid.to(tl.int32)) > 0:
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

                # P0-2: Sanitize non-finite entries BEFORE tl.dot (zero cross-market 0*NaN bleed!)
                k_fin = (k_blk == k_blk) & (tl.abs(k_blk) < pos_inf_f32)
                k_col_bad = (
                    tl.sum(
                        (k_valid[:, None] & d_in_bounds[None, :] & (~k_fin)).to(tl.int32), axis=1
                    )
                    > 0
                )
                k_clean = tl.where(k_fin, k_blk, 0.0)
                v_fin = (v_blk == v_blk) & (tl.abs(v_blk) < pos_inf_f32)
                v_col_bad = (
                    tl.sum(
                        (k_valid[:, None] & d_in_bounds[None, :] & (~v_fin)).to(tl.int32), axis=1
                    )
                    > 0
                )
                v_clean = tl.where(v_fin, v_blk, 0.0)

                qk = tl.dot(q_clean, tl.trans(k_clean), input_precision="ieee")
                s = qk * sm_scale_f32
                if USE_SOFTCAP:
                    s = cap_f32 * libdevice.tanh(s * inv_cap_f32)

                s_fin = (s == s) & (tl.abs(s) < pos_inf_f32)
                s_clean = tl.where(s_fin, s, 0.0)
                row_has_pair = tl.sum(pair_valid.to(tl.int32), axis=1) > 0
                bad_s_row = tl.sum((pair_valid & (~s_fin)).to(tl.int32), axis=1) > 0
                bad_k_row = tl.sum((pair_valid & k_col_bad[None, :]).to(tl.int32), axis=1) > 0
                bad_v_row = tl.sum((pair_valid & v_col_bad[None, :]).to(tl.int32), axis=1) > 0
                row_poison_lse = row_poison_lse | (q_row_bad & row_has_pair) | bad_k_row | bad_s_row
                row_poison_out = row_poison_out | row_poison_lse | bad_v_row

                s_masked = tl.where(pair_valid & s_fin, s_clean, neg_inf_f32)
                m_blk = tl.max(s_masked, axis=1)
                m_new = tl.maximum(m_i, m_blk)

                # P2-1: Exact IEEE-754 finiteness test (no -1e37 cutoff!)
                row_active = (m_new == m_new) & (tl.abs(m_new) < pos_inf_f32)
                prev_active = (m_i == m_i) & (tl.abs(m_i) < pos_inf_f32)
                m_new_safe = tl.where(row_active, m_new, 0.0)
                alpha_arg = tl.where(prev_active & row_active, m_i - m_new_safe, 0.0)
                alpha = tl.where(prev_active & row_active, tl.math.exp(alpha_arg), 0.0)

                p_valid = pair_valid & s_fin & row_active[:, None]
                p_arg = tl.where(p_valid, s_clean - m_new_safe[:, None], -1e9)
                p = tl.where(p_valid, tl.math.exp(p_arg), 0.0)

                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p, v_clean, input_precision="ieee")
                m_i = m_new

        valid_row = (l_i > 0.0) & (m_i == m_i) & (tl.abs(m_i) < pos_inf_f32)
        safe_l = tl.where(valid_row, l_i, 1.0)
        out = tl.where(valid_row[:, None], acc / safe_l[:, None], 0.0)
        lse = tl.where(valid_row, m_i + tl.math.log(safe_l), neg_inf_f32)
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
        N,
        N_BUCKET: tl.constexpr,
        D: tl.constexpr,
        SM_SCALE,
        SOFTCAP,
        HAS_MASK: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        HAS_GRAD_LSE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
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

        pos_inf_f32 = tl.full([], float("inf"), dtype=tl.float32)
        nan_f32 = tl.full([], float("nan"), dtype=tl.float32)
        k_fin = (k_blk == k_blk) & (tl.abs(k_blk) < pos_inf_f32)
        k_col_bad = (
            tl.sum((k_valid[:, None] & d_in_bounds[None, :] & (~k_fin)).to(tl.int32), axis=1) > 0
        )
        k_clean = tl.where(k_fin, k_blk, 0.0)
        v_fin = (v_blk == v_blk) & (tl.abs(v_blk) < pos_inf_f32)
        v_col_bad = (
            tl.sum((k_valid[:, None] & d_in_bounds[None, :] & (~v_fin)).to(tl.int32), axis=1) > 0
        )
        v_clean = tl.where(v_fin, v_blk, 0.0)

        dk_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        dk_col_poison = tl.zeros([BLOCK_N], dtype=tl.int1)
        dv_col_poison = tl.zeros([BLOCK_N], dtype=tl.int1)
        sm_scale_f32 = tl.full([], SM_SCALE, dtype=tl.float32)
        cap_f32 = tl.full([], SOFTCAP, dtype=tl.float32)
        inv_cap_f32 = tl.where(cap_f32 > 0.0, 1.0 / cap_f32, 0.0)

        for start_m in range(0, N, BLOCK_M):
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

            pair_valid = (fm8_m[:, None] == fm8_n[None, :]) & q_valid[:, None] & k_valid[None, :]
            if tl.sum(pair_valid.to(tl.int32)) > 0:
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

                q_fin = (q_blk == q_blk) & (tl.abs(q_blk) < pos_inf_f32)
                q_row_bad = (
                    tl.sum(
                        (q_valid[:, None] & d_in_bounds[None, :] & (~q_fin)).to(tl.int32), axis=1
                    )
                    > 0
                )
                q_clean = tl.where(q_fin, q_blk, 0.0)

                do_fin = (do_blk == do_blk) & (tl.abs(do_blk) < pos_inf_f32)
                do_row_bad = (
                    tl.sum(
                        (q_valid[:, None] & d_in_bounds[None, :] & (~do_fin)).to(tl.int32), axis=1
                    )
                    > 0
                )
                do_row_nz = (
                    tl.sum(
                        (q_valid[:, None] & d_in_bounds[None, :] & (do_blk != 0.0)).to(tl.int32),
                        axis=1,
                    )
                    > 0
                )
                do_clean = tl.where(do_fin, do_blk, 0.0)

                delta_fin = (delta_m == delta_m) & (tl.abs(delta_m) < pos_inf_f32)
                delta_row_bad = q_valid & (~delta_fin)
                delta_clean = tl.where(delta_fin, delta_m, 0.0)

                glse_fin = (glse_m == glse_m) & (tl.abs(glse_m) < pos_inf_f32)
                glse_row_bad = q_valid & (~glse_fin)
                glse_row_nz = q_valid & (glse_m != 0.0)
                glse_clean = tl.where(glse_fin, glse_m, 0.0)

                qk = tl.dot(q_clean, tl.trans(k_clean), input_precision="ieee")
                s_raw = qk * sm_scale_f32
                if USE_SOFTCAP:
                    tanh_u = libdevice.tanh(s_raw * inv_cap_f32)
                    s = cap_f32 * tanh_u
                else:
                    tanh_u = tl.zeros_like(s_raw)
                    s = s_raw

                s_fin = (s == s) & (tl.abs(s) < pos_inf_f32)
                s_clean = tl.where(s_fin, s, 0.0)
                row_has_lse = (lse_m == lse_m) & (tl.abs(lse_m) < pos_inf_f32)
                lse_row_bad = q_valid & ((lse_m != lse_m) | ((~row_has_lse) & (lse_m > 0.0)))
                lse_safe = tl.where(row_has_lse, lse_m, 0.0)
                p_valid = pair_valid & row_has_lse[:, None] & s_fin
                p_arg = tl.where(p_valid, s_clean - lse_safe[:, None], -1e9)
                p = tl.where(p_valid, tl.math.exp(p_arg), 0.0)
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
                dv_col_poison = dv_col_poison | (tl.sum(dv_pair_bad.to(tl.int32), axis=0) > 0)

                dv_acc += tl.dot(tl.trans(p_clean), do_clean, input_precision="ieee")
                dp = tl.dot(do_clean, tl.trans(v_clean), input_precision="ieee")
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
                dk_col_poison = dk_col_poison | (tl.sum(dk_pair_bad.to(tl.int32), axis=0) > 0)
                dk_acc += (
                    tl.dot(tl.trans(ds_raw_clean), q_clean, input_precision="ieee") * sm_scale_f32
                )

        dk_out = tl.where(k_valid[:, None], tl.where(dk_col_poison[:, None], nan_f32, dk_acc), 0.0)
        dv_out = tl.where(k_valid[:, None], tl.where(dv_col_poison[:, None], nan_f32, dv_acc), 0.0)
        tl.store(
            dk_ptr
            + b_idx * stride_dkb
            + h_q * stride_dkh
            + offs_n[:, None] * stride_dkn
            + offs_d[None, :] * stride_dkd,
            dk_out,
            mask=n_in_bounds[:, None] & d_in_bounds[None, :],
        )
        tl.store(
            dv_ptr
            + b_idx * stride_dvb
            + h_q * stride_dvh
            + offs_n[:, None] * stride_dvn
            + offs_d[None, :] * stride_dvd,
            dv_out,
            mask=n_in_bounds[:, None] & d_in_bounds[None, :],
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
        N,
        N_BUCKET: tl.constexpr,
        D: tl.constexpr,
        SM_SCALE,
        SOFTCAP,
        HAS_MASK: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        HAS_GRAD_LSE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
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

        pos_inf_f32 = tl.full([], float("inf"), dtype=tl.float32)
        nan_f32 = tl.full([], float("nan"), dtype=tl.float32)

        q_fin = (q_blk == q_blk) & (tl.abs(q_blk) < pos_inf_f32)
        q_row_bad = (
            tl.sum((q_valid[:, None] & d_in_bounds[None, :] & (~q_fin)).to(tl.int32), axis=1) > 0
        )
        q_clean = tl.where(q_fin, q_blk, 0.0)

        do_fin = (do_blk == do_blk) & (tl.abs(do_blk) < pos_inf_f32)
        do_row_bad = (
            tl.sum((q_valid[:, None] & d_in_bounds[None, :] & (~do_fin)).to(tl.int32), axis=1) > 0
        )
        do_row_nz = (
            tl.sum((q_valid[:, None] & d_in_bounds[None, :] & (do_blk != 0.0)).to(tl.int32), axis=1)
            > 0
        )
        do_clean = tl.where(do_fin, do_blk, 0.0)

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
        sm_scale_f32 = tl.full([], SM_SCALE, dtype=tl.float32)
        cap_f32 = tl.full([], SOFTCAP, dtype=tl.float32)
        inv_cap_f32 = tl.where(cap_f32 > 0.0, 1.0 / cap_f32, 0.0)

        for start_n in range(0, N, BLOCK_N):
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

            pair_valid = (fm8_m[:, None] == fm8_n[None, :]) & q_valid[:, None] & k_valid[None, :]
            if tl.sum(pair_valid.to(tl.int32)) > 0:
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

                k_fin = (k_blk == k_blk) & (tl.abs(k_blk) < pos_inf_f32)
                k_col_bad = (
                    tl.sum(
                        (k_valid[:, None] & d_in_bounds[None, :] & (~k_fin)).to(tl.int32), axis=1
                    )
                    > 0
                )
                k_clean = tl.where(k_fin, k_blk, 0.0)
                v_fin = (v_blk == v_blk) & (tl.abs(v_blk) < pos_inf_f32)
                v_col_bad = (
                    tl.sum(
                        (k_valid[:, None] & d_in_bounds[None, :] & (~v_fin)).to(tl.int32), axis=1
                    )
                    > 0
                )
                v_clean = tl.where(v_fin, v_blk, 0.0)

                qk = tl.dot(q_clean, tl.trans(k_clean), input_precision="ieee")
                s_raw = qk * sm_scale_f32
                if USE_SOFTCAP:
                    tanh_u = libdevice.tanh(s_raw * inv_cap_f32)
                    s = cap_f32 * tanh_u
                else:
                    tanh_u = tl.zeros_like(s_raw)
                    s = s_raw

                s_fin = (s == s) & (tl.abs(s) < pos_inf_f32)
                s_clean = tl.where(s_fin, s, 0.0)
                p_valid = pair_valid & row_has_lse[:, None] & s_fin
                p_arg = tl.where(p_valid, s_clean - lse_safe[:, None], -1e9)
                p = tl.where(p_valid, tl.math.exp(p_arg), 0.0)
                p_fin = (p == p) & (tl.abs(p) < pos_inf_f32)
                p_clean = tl.where(p_fin, p, 0.0)

                bad_qk = (
                    q_row_bad[:, None]
                    | lse_row_bad[:, None]
                    | k_col_bad[None, :]
                    | (~s_fin)
                    | (~p_fin)
                )
                dp = tl.dot(do_clean, tl.trans(v_clean), input_precision="ieee")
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
                dq_row_poison = dq_row_poison | (tl.sum(dq_pair_bad.to(tl.int32), axis=1) > 0)
                dq_acc += tl.dot(ds_raw_clean, k_clean, input_precision="ieee") * sm_scale_f32

        dq_out = tl.where(q_valid[:, None], tl.where(dq_row_poison[:, None], nan_f32, dq_acc), 0.0)
        tl.store(
            dq_ptr
            + b_idx * stride_dqb
            + h_q * stride_dqh
            + offs_m[:, None] * stride_dqn
            + offs_d[None, :] * stride_dqd,
            dq_out,
            mask=m_in_bounds[:, None] & d_in_bounds[None, :],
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
            assert valid_mask is not None
            mask_i8 = valid_mask.to(device=q_c.device, dtype=torch.int8).contiguous()
            stride_mb, stride_mt = mask_i8.stride(0), mask_i8.stride(1)
        else:
            mask_i8 = torch.empty((1, 1), device=q_c.device, dtype=torch.int8)
            stride_mb, stride_mt = 0, 0

        sm_scale = 1.0 / (float(temperature) * math.sqrt(float(head_dim)))
        use_softcap = softcap > 0.0
        use_window = window_size is not None
        win_val = int(window_size) if window_size is not None else seq_len

        if bsz > 0 and h_q > 0 and seq_len > 0:

            def _grid(meta: dict[str, Any]) -> tuple[int, int]:
                return (triton.cdiv(seq_len, meta["BLOCK_M"]), bsz * h_q)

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
                T=seq_len,
                T_BUCKET=min(4096, int(triton.next_power_of_2(max(64, seq_len)))),
                D=head_dim,
                SM_SCALE=sm_scale,
                SOFTCAP=float(softcap),
                WINDOW_SIZE=win_val,
                HAS_MASK=has_mask,
                USE_SOFTCAP=use_softcap,
                USE_WINDOW=use_window,
                BLOCK_D=block_d,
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
            assert grad_lse is not None
            glse_c = _assert_strict_fp32_tensor(grad_lse, "grad_lse").contiguous()
            stride_glb, stride_glh, stride_glt = (
                glse_c.stride(0),
                glse_c.stride(1),
                glse_c.stride(2),
            )
        else:
            glse_c = torch.empty((1, 1, 1), device=q_c.device, dtype=torch.float32)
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
            )

        delta = torch.empty((bsz, h_q, seq_len), device=q_c.device, dtype=torch.float32)
        block_m_pre = 64
        _attn_bwd_preprocess_delta_kernel[(triton.cdiv(seq_len, block_m_pre), bsz * h_q)](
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
        )

        stride_mb = mask_i8.stride(0) if ctx.has_mask else 0
        stride_mt = mask_i8.stride(1) if ctx.has_mask else 0
        sm_scale = 1.0 / (ctx.temperature * math.sqrt(float(head_dim)))
        use_softcap = ctx.softcap > 0.0
        use_window = ctx.window_size is not None
        win_val = int(ctx.window_size) if ctx.window_size is not None else seq_len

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

            def _grid_kv(meta: dict[str, Any]) -> tuple[int, int]:
                return (triton.cdiv(seq_len, meta["BLOCK_N"]), bsz * h_q)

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
                T=seq_len,
                T_BUCKET=min(4096, int(triton.next_power_of_2(max(64, seq_len)))),
                D=head_dim,
                SM_SCALE=sm_scale,
                SOFTCAP=ctx.softcap,
                WINDOW_SIZE=win_val,
                HAS_MASK=ctx.has_mask,
                USE_SOFTCAP=use_softcap,
                USE_WINDOW=use_window,
                HAS_GRAD_LSE=has_glse,
                BLOCK_D=ctx.block_d,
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

            def _grid_q(meta: dict[str, Any]) -> tuple[int, int]:
                return (triton.cdiv(seq_len, meta["BLOCK_M"]), bsz * h_q)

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
                T=seq_len,
                T_BUCKET=min(4096, int(triton.next_power_of_2(max(64, seq_len)))),
                D=head_dim,
                SM_SCALE=sm_scale,
                SOFTCAP=ctx.softcap,
                WINDOW_SIZE=win_val,
                HAS_MASK=ctx.has_mask,
                USE_SOFTCAP=use_softcap,
                USE_WINDOW=use_window,
                HAS_GRAD_LSE=has_glse,
                BLOCK_D=ctx.block_d,
            )

        return dq, dk, dv, None, None, None, None, None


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
    ) -> tuple[Tensor, Tensor]:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        bsz, h_q, n_assets, head_dim = q_c.shape
        block_d = max(16, int(triton.next_power_of_2(head_dim)))

        fm8_c = fm8_id.to(device=q_c.device, dtype=torch.int64).contiguous()
        out = torch.empty_like(q_c)
        lse = torch.empty((bsz, h_q, n_assets), device=q_c.device, dtype=torch.float32)

        has_mask = valid_mask is not None
        if has_mask:
            assert valid_mask is not None
            mask_i8 = valid_mask.to(device=q_c.device, dtype=torch.int8).contiguous()
            stride_mb, stride_mn = mask_i8.stride(0), mask_i8.stride(1)
        else:
            mask_i8 = torch.empty((1, 1), device=q_c.device, dtype=torch.int8)
            stride_mb, stride_mn = 0, 0

        sm_scale = 1.0 / (float(temperature) * math.sqrt(float(head_dim)))
        use_softcap = softcap > 0.0

        if bsz > 0 and h_q > 0 and n_assets > 0:

            def _grid(meta: dict[str, Any]) -> tuple[int, int]:
                return (triton.cdiv(n_assets, meta["BLOCK_M"]), bsz * h_q)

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
                N=n_assets,
                N_BUCKET=min(4096, int(triton.next_power_of_2(max(64, n_assets)))),
                D=head_dim,
                SM_SCALE=sm_scale,
                SOFTCAP=float(softcap),
                HAS_MASK=has_mask,
                USE_SOFTCAP=use_softcap,
                BLOCK_D=block_d,
            )

        if not lse_differentiable:
            ctx.mark_non_differentiable(lse)
        ctx.save_for_backward(q_c, k_c, v_c, fm8_c, out, lse, mask_i8)
        ctx.has_mask = has_mask
        ctx.temperature = float(temperature)
        ctx.softcap = float(softcap)
        ctx.block_d = block_d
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
            assert grad_lse is not None
            glse_c = _assert_strict_fp32_tensor(grad_lse, "grad_lse").contiguous()
            stride_glb, stride_glh, stride_gln = (
                glse_c.stride(0),
                glse_c.stride(1),
                glse_c.stride(2),
            )
        else:
            glse_c = torch.empty((1, 1, 1), device=q_c.device, dtype=torch.float32)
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
            )

        delta = torch.empty((bsz, h_q, n_assets), device=q_c.device, dtype=torch.float32)
        block_m_pre = 64
        _attn_bwd_preprocess_delta_kernel[(triton.cdiv(n_assets, block_m_pre), bsz * h_q)](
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
        )

        stride_mb = mask_i8.stride(0) if ctx.has_mask else 0
        stride_mn = mask_i8.stride(1) if ctx.has_mask else 0
        sm_scale = 1.0 / (ctx.temperature * math.sqrt(float(head_dim)))
        use_softcap = ctx.softcap > 0.0

        dq: Tensor | None = None
        dk: Tensor | None = None
        dv: Tensor | None = None

        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            dk = torch.empty_like(k_c)
            dv = torch.empty_like(v_c)

            def _grid_kv(meta: dict[str, Any]) -> tuple[int, int]:
                return (triton.cdiv(n_assets, meta["BLOCK_N"]), bsz * h_q)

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
                N=n_assets,
                N_BUCKET=min(4096, int(triton.next_power_of_2(max(64, n_assets)))),
                D=head_dim,
                SM_SCALE=sm_scale,
                SOFTCAP=ctx.softcap,
                HAS_MASK=ctx.has_mask,
                USE_SOFTCAP=use_softcap,
                HAS_GRAD_LSE=has_glse,
                BLOCK_D=ctx.block_d,
            )

        if ctx.needs_input_grad[0]:
            dq = torch.empty_like(q_c)

            def _grid_q(meta: dict[str, Any]) -> tuple[int, int]:
                return (triton.cdiv(n_assets, meta["BLOCK_M"]), bsz * h_q)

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
                N=n_assets,
                N_BUCKET=min(4096, int(triton.next_power_of_2(max(64, n_assets)))),
                D=head_dim,
                SM_SCALE=sm_scale,
                SOFTCAP=ctx.softcap,
                HAS_MASK=ctx.has_mask,
                USE_SOFTCAP=use_softcap,
                HAS_GRAD_LSE=has_glse,
                BLOCK_D=ctx.block_d,
            )

        return dq, dk, dv, None, None, None, None, None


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
    if not isinstance(return_lse, bool) or not isinstance(check_finite, bool):
        raise TypeError("return_lse and check_finite must be strict bool")
    if valid_mask is not None:
        valid_mask = _assert_bool_mask(valid_mask, (bsz, seq_len), "valid_mask")
        if valid_mask.device != q.device:
            raise ValueError(f"valid_mask device {valid_mask.device} != q device {q.device}")

    if check_finite and seq_len > 0:
        if valid_mask is not None:
            vm4 = valid_mask[:, None, :, None]
            if not (
                bool(torch.where(vm4, torch.isfinite(q), True).all().item())
                and bool(torch.where(vm4, torch.isfinite(k), True).all().item())
                and bool(torch.where(vm4, torch.isfinite(v), True).all().item())
            ):
                raise ValueError(
                    "NON-FINITE active values in q, k, or v passed to fused_causal_tssa_fp32"
                )
        else:
            if not (
                bool(torch.isfinite(q).all().item())
                and bool(torch.isfinite(k).all().item())
                and bool(torch.isfinite(v).all().item())
            ):
                raise ValueError("NON-FINITE values in q, k, or v passed to fused_causal_tssa_fp32")

    eff_backend = _resolve_backend(backend, q.device)
    if eff_backend == "triton":
        out, lse = _FusedCausalTSSAFn.apply(
            q, k, v, valid_mask, float(temperature), float(softcap), window_size, bool(return_lse)
        )
        return (out, lse) if return_lse else out

    if return_lse:
        out64, lse64 = causal_tssa_fp64_reference(
            q,
            k,
            v,
            valid_mask=valid_mask,
            temperature=float(temperature),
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
        temperature=float(temperature),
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
    if not isinstance(return_lse, bool) or not isinstance(check_finite, bool):
        raise TypeError("return_lse and check_finite must be strict bool")
    if valid_mask is not None:
        valid_mask = _assert_bool_mask(valid_mask, (bsz, n_assets), "valid_mask")
        if valid_mask.device != q.device:
            raise ValueError(f"valid_mask device {valid_mask.device} != q device {q.device}")

    if check_finite and n_assets > 0:
        if valid_mask is not None:
            vm4 = valid_mask[:, None, :, None]
            if not (
                bool(torch.where(vm4, torch.isfinite(q), True).all().item())
                and bool(torch.where(vm4, torch.isfinite(k), True).all().item())
                and bool(torch.where(vm4, torch.isfinite(v), True).all().item())
            ):
                raise ValueError(
                    "NON-FINITE active values in q, k, or v passed to fused_fm8_csssa_fp32"
                )
        else:
            if not (
                bool(torch.isfinite(q).all().item())
                and bool(torch.isfinite(k).all().item())
                and bool(torch.isfinite(v).all().item())
            ):
                raise ValueError("NON-FINITE values in q, k, or v passed to fused_fm8_csssa_fp32")

    eff_backend = _resolve_backend(backend, q.device)
    if eff_backend == "triton":
        out, lse = _FusedFM8CSSSAFn.apply(
            q, k, v, fm8_id, valid_mask, float(temperature), float(softcap), bool(return_lse)
        )
        return (out, lse) if return_lse else out

    if return_lse:
        out64, lse64 = fm8_csssa_fp64_reference(
            q,
            k,
            v,
            fm8_id,
            valid_mask=valid_mask,
            temperature=float(temperature),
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
        temperature=float(temperature),
        softcap=float(softcap),
        return_lse=False,
    )
    return _attach_strict_fp32_backward_guard(out64.to(dtype=torch.float32))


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
]

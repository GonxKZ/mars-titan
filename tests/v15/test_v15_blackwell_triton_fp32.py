"""Comprehensive GPU (`NVIDIA GB10 sm_121`) + Deterministic CPU Test Suite for V15 Commit 3B.

Tests all 6 pure IEEE-754 FP32 Blackwell Triton kernels & CPU fallbacks across:
1. `triton_v15_ssa_kernels.py`: `fused_causal_tssa_fp32`, `fused_fm8_csssa_fp32`
2. `triton_v15_decision_kernels.py`: `fused_crps_mix_fz0_loss_fp32`,
   `fused_box_neutral_kkt_proj_fp32`
3. `triton_v15_geometry_kernels.py`: `fused_gated_deltanet_yaad_fp32`,
   `fused_f2_so2_retract_fp32`

Verification coverage (kernel test plan, numerical stability, `#1934`, `#1694`):
- Independent FP64 oracle forward & analytical backward parity (`<= 1e-5` rel/abs)
- Central finite-difference gradient verification in FP64
- Exact `0.000e+00` causality (fwd & bwd) for `T-SSA` & `Gated DeltaNet + MIRAS-Yaad`
- Exact `0.000e+00` FM-8 cross-market isolation (fwd & bwd) for `CS-SSA`
- Non-power-of-2 & boundary shapes (`1, 7, 63, 129, 500, 1024`), non-contiguous & sliced layouts
- Adversarial values (`0`, `1`, `1e3`, `1e-6`, `1e-30..1e30`, all-masked rows, NaN/Inf fail-closed)
- Strict `#1934` rejection of `bfloat16`, `float16`, `float8_*`, `autocast`, `allow_tf32=True`
- Deterministic `hypothesis` (`derandomize=True`) property-based invariants
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor

from mars_titan.v15.families.unified_horizon_head import crps_mix_loss_fp64
from mars_titan.v15.kernels.triton_v15_decision_kernels import (
    crps_mix_fz0_fp64_reference,
    fused_box_neutral_kkt_proj_fp32,
    fused_crps_mix_fz0_loss_fp32,
)
from mars_titan.v15.kernels.triton_v15_geometry_kernels import (
    f2_so2_retract_fp64_reference,
    fused_f2_so2_retract_fp32,
    fused_gated_deltanet_yaad_fp32,
    gated_deltanet_yaad_fp64_reference,
)
from mars_titan.v15.kernels.triton_v15_ssa_kernels import (
    BLACKWELL_TARGET_SPECS,
    MAX_DYNAMIC_SMEM_BYTES_SM12X,
    _FusedCausalTSSAFn,
    assert_strict_ieee_fp32_runtime,
    causal_tssa_fp64_reference,
    enforce_strict_ieee_fp32,
    fm8_csssa_fp64_reference,
    fused_causal_tssa_fp32,
    fused_fm8_csssa_fp32,
)
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    pairwise_phase_sphere_retract_fp64,
)
from mars_titan.v15.tier_b.sota_decision_models import project_box_neutral_gross_exact

try:
    import triton  # noqa: F401

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

HAS_CUDA_TRITON: bool = bool(torch.cuda.is_available() and _HAS_TRITON)

BACKEND_TARGETS: list[tuple[str, str]] = [("cpu", "cpu")]
if HAS_CUDA_TRITON:
    BACKEND_TARGETS.append(("cuda", "triton"))


@pytest.fixture(autouse=True)
def _strict_fp32_fixture() -> Any:
    enforce_strict_ieee_fp32()
    yield
    enforce_strict_ieee_fp32()


def _assert_close_fp64_oracle(
    actual: Tensor,
    expected_fp64: Tensor,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-5,
    label: str = "tensor",
) -> None:
    assert actual.dtype == torch.float32, f"{label}: expected strict float32, got {actual.dtype}"
    assert tuple(actual.shape) == tuple(expected_fp64.shape), (
        f"{label}: shape mismatch {tuple(actual.shape)} vs {tuple(expected_fp64.shape)}"
    )
    a64 = actual.detach().to(device="cpu", dtype=torch.float64)
    e64 = expected_fp64.detach().to(device="cpu", dtype=torch.float64)
    assert bool(torch.isfinite(a64).all().item()), f"{label}: non-finite values in output"
    diff = (a64 - e64).abs()
    bound = atol + rtol * e64.abs()
    max_excess = float((diff - bound).max().item()) if diff.numel() > 0 else 0.0
    assert max_excess <= 0.0, (
        f"{label}: max_abs={float(diff.max().item()):.3e}, "
        f"max_rel={float((diff / e64.abs().clamp(min=1e-12)).max().item()):.3e} "
        f"exceeded rtol={rtol}, atol={atol}"
    )


def _finite_diff_check(
    fn_scalar: Any,
    x: Tensor,
    analytic_grad: Tensor,
    *,
    eps: float = 1e-3,
    tol: float = 2e-3,
    max_probes: int = 16,
) -> None:
    """Verify analytical FP32 backward gradients via central finite differences."""
    flat_x = x.detach().clone().reshape(-1)
    flat_g = analytic_grad.detach().to(dtype=torch.float64).reshape(-1)
    n = flat_x.numel()
    step = max(1, n // max_probes)
    for idx in range(0, n, step):
        xp = flat_x.clone()
        xm = flat_x.clone()
        xp[idx] = xp[idx] + eps
        xm[idx] = xm[idx] - eps
        fp = float(fn_scalar(xp.view_as(x)).detach().to(dtype=torch.float64).item())
        fm = float(fn_scalar(xm.view_as(x)).detach().to(dtype=torch.float64).item())
        fd = (fp - fm) / (2.0 * eps)
        ag = float(flat_g[idx].item())
        err = abs(ag - fd)
        scale = max(1.0, abs(ag), abs(fd))
        assert err <= tol * scale, (
            f"FD mismatch at idx={idx}: analytic={ag:.6e}, fd={fd:.6e}, err={err:.3e}"
        )


def _make_monotonic_19q(
    prefix_shape: tuple[int, ...],
    *,
    device: str,
    seed: int = 7,
) -> Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.randn((*prefix_shape, 1), generator=gen, dtype=torch.float32) * 0.04 - 0.10
    raw = torch.randn((*prefix_shape, 18), generator=gen, dtype=torch.float32)
    steps = torch.nn.functional.softplus(raw) * 0.015 + 0.002
    q = torch.cat([base, base + torch.cumsum(steps, dim=-1)], dim=-1)
    return q.to(device=device)


# ---------------------------------------------------------------------------
# 1. Hardware Specs & Strict #1934 Fail-Closed Gate Tests (ALL 6 Kernels)
# ---------------------------------------------------------------------------


def test_blackwell_target_specs_and_smem_ceiling() -> None:
    rtx = BLACKWELL_TARGET_SPECS["RTX_PRO_6000_SM120"]
    gb10 = BLACKWELL_TARGET_SPECS["GB10_SM121"]
    assert rtx.arch == "sm_120" and rtx.sm_count == 188 and rtx.max_parallel_slots == 2
    assert rtx.per_slot_sm_budget == 94 and rtx.per_slot_vram_gb <= 42.0
    assert math.isclose(rtx.bandwidth_gbs, 1597.0) and math.isclose(rtx.fp32_ieee_tflops, 120.0)
    assert gb10.arch == "sm_121" and gb10.sm_count == 48
    assert math.isclose(gb10.bandwidth_gbs, 273.0) and math.isclose(gb10.fp32_ieee_tflops, 31.0)
    assert MAX_DYNAMIC_SMEM_BYTES_SM12X <= 98_304


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_1934_rejects_reduced_dtypes_autocast_and_tf32_all_kernels(
    device_str: str, backend: str
) -> None:
    torch.manual_seed(1934)
    q = torch.randn(1, 2, 8, 16, device=device_str, dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    fm8 = torch.zeros(1, 8, device=device_str, dtype=torch.int8)

    q19 = _make_monotonic_19q((8,), device=device_str, seed=19)
    p_ruin = torch.full((8,), 0.05, device=device_str, dtype=torch.float32)
    rec = torch.full((8,), 1e-5, device=device_str, dtype=torch.float32)
    y_s = torch.randn(8, device=device_str, dtype=torch.float32) * 0.05

    z_kkt = torch.randn(2, 8, device=device_str, dtype=torch.float32) * 0.2
    lo_kkt = torch.full((2, 8), -0.25, device=device_str, dtype=torch.float32)
    hi_kkt = torch.full((2, 8), 0.25, device=device_str, dtype=torch.float32)

    alpha = torch.full((1, 2, 8), 0.9, device=device_str, dtype=torch.float32)
    beta = torch.full((1, 2, 8), 0.2, device=device_str, dtype=torch.float32)
    h_so2 = torch.randn(4, 16, device=device_str, dtype=torch.float32)

    bad_dtypes: list[torch.dtype] = [torch.bfloat16, torch.float16, torch.float64]
    if hasattr(torch, "float8_e4m3fn"):
        bad_dtypes.append(torch.float8_e4m3fn)

    for bad_dt in bad_dtypes:
        with pytest.raises(TypeError, match="#1934"):
            fused_causal_tssa_fp32(q.to(bad_dt), k, v, backend=backend)
        with pytest.raises(TypeError, match="#1934"):
            fused_fm8_csssa_fp32(q.to(bad_dt), k, v, fm8, backend=backend)
        with pytest.raises(TypeError, match="#1934"):
            fused_crps_mix_fz0_loss_fp32(q19.to(bad_dt), p_ruin, rec, y_s, backend=backend)
        with pytest.raises(TypeError, match="#1934"):
            fused_box_neutral_kkt_proj_fp32(z_kkt.to(bad_dt), lo_kkt, hi_kkt, backend=backend)
        with pytest.raises(TypeError, match="#1934"):
            fused_gated_deltanet_yaad_fp32(q.to(bad_dt), k, v, alpha, beta, backend=backend)
        with pytest.raises(TypeError, match="#1934"):
            fused_f2_so2_retract_fp32(h_so2.to(bad_dt), backend=backend)

    # Active autocast context rejected fail-closed (#1934)
    ac_dev = "cuda" if device_str == "cuda" else "cpu"
    with torch.amp.autocast(device_type=ac_dev, dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            fused_causal_tssa_fp32(q, k, v, backend=backend)
        with pytest.raises(RuntimeError, match="#1934"):
            fused_fm8_csssa_fp32(q, k, v, fm8, backend=backend)
        with pytest.raises(RuntimeError, match="#1934"):
            fused_crps_mix_fz0_loss_fp32(q19, p_ruin, rec, y_s, backend=backend)
        with pytest.raises(RuntimeError, match="#1934"):
            fused_box_neutral_kkt_proj_fp32(z_kkt, lo_kkt, hi_kkt, backend=backend)
        with pytest.raises(RuntimeError, match="#1934"):
            fused_gated_deltanet_yaad_fp32(q, k, v, alpha, beta, backend=backend)
        with pytest.raises(RuntimeError, match="#1934"):
            fused_f2_so2_retract_fp32(h_so2, backend=backend)

    # allow_tf32=True rejected fail-closed (#1934)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError, match="#1934"):
            fused_causal_tssa_fp32(q, k, v, backend=backend)
        with pytest.raises(RuntimeError, match="#1934"):
            fused_fm8_csssa_fp32(q, k, v, fm8, backend=backend)
        with pytest.raises(RuntimeError, match="#1934"):
            fused_crps_mix_fz0_loss_fp32(q19, p_ruin, rec, y_s, backend=backend)
        with pytest.raises(RuntimeError, match="#1934"):
            fused_box_neutral_kkt_proj_fp32(z_kkt, lo_kkt, hi_kkt, backend=backend)
        with pytest.raises(RuntimeError, match="#1934"):
            fused_gated_deltanet_yaad_fp32(q, k, v, alpha, beta, backend=backend)
        with pytest.raises(RuntimeError, match="#1934"):
            fused_f2_so2_retract_fp32(h_so2, backend=backend)
    finally:
        enforce_strict_ieee_fp32()

    # Non-highest matmul precision rejected fail-closed (#1934)
    try:
        torch.set_float32_matmul_precision("high")
        with pytest.raises(RuntimeError, match="#1934"):
            fused_causal_tssa_fp32(q, k, v, backend=backend)
    finally:
        enforce_strict_ieee_fp32()

    # cudnn.allow_tf32=True & sub-FP32 default dtype rejected fail-closed (#1934)
    try:
        torch.backends.cudnn.allow_tf32 = True
        with pytest.raises(RuntimeError, match=r"V15 #1934.*cudnn"):
            fused_causal_tssa_fp32(q, k, v, backend=backend)
    finally:
        enforce_strict_ieee_fp32()

    prev_default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with pytest.raises(RuntimeError, match="default dtype"):
            fused_f2_so2_retract_fp32(h_so2, backend=backend)
    finally:
        torch.set_default_dtype(prev_default)

    # Strict bool/int scalar validation (no silent float/int coercion)
    with pytest.raises(ValueError, match="window_size"):
        fused_causal_tssa_fp32(q, k, v, window_size=3.5, backend=backend)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strict bool"):
        fused_box_neutral_kkt_proj_fp32(
            z_kkt,
            lo_kkt,
            hi_kkt,
            market_neutral="yes",
            backend=backend,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="chunk_size"):
        fused_gated_deltanet_yaad_fp32(
            q,
            k,
            v,
            alpha,
            beta,
            chunk_size=True,
            backend=backend,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="strict bool"):
        fused_f2_so2_retract_fp32(
            h_so2,
            preserve_radius=1,
            backend=backend,  # type: ignore[arg-type]
        )


def test_triton_backend_on_cpu_tensor_fails_closed() -> None:
    x = torch.randn(1, 2, 8, 16, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="CUDA tensors"):
        fused_causal_tssa_fp32(x, x, x, backend="triton")


# ---------------------------------------------------------------------------
# 2. Kernel 1A: Causal T-SSA Tests (Shapes, Parity, Causality, FD, Layouts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@pytest.mark.parametrize(
    "seq_len,head_dim,window_size,softcap",
    [
        (1, 16, None, 30.0),
        (7, 17, None, 30.0),
        (63, 32, 19, 30.0),
        (129, 64, None, 0.0),
        (500, 32, 64, 30.0),
        (1024, 32, 128, 30.0),
    ],
)
def test_tssa_fp64_parity_fwd_and_bwd_shapes(
    device_str: str,
    backend: str,
    seq_len: int,
    head_dim: int,
    window_size: int | None,
    softcap: float,
) -> None:
    torch.manual_seed(100 + seq_len + head_dim)
    bsz, h_q, h_kv = 2, 4, 2
    q = torch.randn(
        bsz, h_q, seq_len, head_dim, device=device_str, dtype=torch.float32, requires_grad=True
    )
    k = torch.randn(
        bsz, h_kv, seq_len, head_dim, device=device_str, dtype=torch.float32, requires_grad=True
    )
    v = torch.randn(
        bsz, h_kv, seq_len, head_dim, device=device_str, dtype=torch.float32, requires_grad=True
    )
    vm = torch.rand(bsz, seq_len, device=device_str) > 0.1
    vm[:, 0] = True

    out, lse = fused_causal_tssa_fp32(
        q,
        k,
        v,
        valid_mask=vm,
        temperature=1.25,
        softcap=softcap,
        window_size=window_size,
        backend=backend,
        return_lse=True,
    )
    g = torch.randn_like(out)
    out.backward(g)

    q64 = q.detach().double().requires_grad_(True)
    k64 = k.detach().double().requires_grad_(True)
    v64 = v.detach().double().requires_grad_(True)
    ref_out, ref_lse = causal_tssa_fp64_reference(
        q64,
        k64,
        v64,
        valid_mask=vm,
        temperature=1.25,
        softcap=softcap,
        window_size=window_size,
        return_lse=True,
    )
    ref_out.backward(g.double())

    _assert_close_fp64_oracle(out, ref_out, rtol=1e-5, atol=1e-5, label="tssa.out")
    valid_lse = torch.isfinite(ref_lse)
    _assert_close_fp64_oracle(
        lse[valid_lse], ref_lse[valid_lse], rtol=1e-5, atol=1e-5, label="tssa.lse"
    )
    _assert_close_fp64_oracle(q.grad, q64.grad, rtol=1e-5, atol=1e-5, label="tssa.dq")
    _assert_close_fp64_oracle(k.grad, k64.grad, rtol=1e-5, atol=1e-5, label="tssa.dk")
    _assert_close_fp64_oracle(v.grad, v64.grad, rtol=1e-5, atol=1e-5, label="tssa.dv")


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_tssa_exact_zero_future_isolation_fwd_bwd_and_adversarial(
    device_str: str, backend: str
) -> None:
    torch.manual_seed(2026)
    bsz, h_q, seq_len, head_dim = 2, 4, 73, 32
    t_cut = 35
    q1 = torch.randn(
        bsz, h_q, seq_len, head_dim, device=device_str, dtype=torch.float32, requires_grad=True
    )
    k1 = torch.randn_like(q1, requires_grad=True)
    v1 = torch.randn_like(q1, requires_grad=True)

    q2 = q1.detach().clone()
    k2 = k1.detach().clone()
    v2 = v1.detach().clone()
    q2[:, :, t_cut + 1 :, :] = 1e3
    k2[:, :, t_cut + 1 :, :] = -1e3
    v2[:, :, t_cut + 1 :, :] = 1e3
    q2.requires_grad_(True)
    k2.requires_grad_(True)
    v2.requires_grad_(True)

    out1 = fused_causal_tssa_fp32(q1, k1, v1, softcap=30.0, backend=backend)
    out2 = fused_causal_tssa_fp32(q2, k2, v2, softcap=30.0, backend=backend)

    # Non-vacuousness check + present-bar positive control (t == t_cut MUST affect out[t_cut])
    assert float(out1[:, :, : t_cut + 1, :].abs().max().item()) > 1e-2
    assert (
        float((out1[:, :, : t_cut + 1, :] - out2[:, :, : t_cut + 1, :]).abs().max().item()) == 0.0
    )
    v_pres = v1.detach().clone()
    v_pres[:, :, t_cut, :] += 5.0
    out_pres = fused_causal_tssa_fp32(
        q1.detach(), k1.detach(), v_pres, softcap=30.0, backend=backend
    )
    assert float((out_pres[:, :, t_cut, :] - out1[:, :, t_cut, :]).abs().max().item()) > 1e-3
    assert float((out_pres[:, :, :t_cut, :] - out1[:, :, :t_cut, :]).abs().max().item()) == 0.0

    # Loss strictly on prefix t <= t_cut -> zero future gradient leak!
    w = torch.randn_like(out1[:, :, : t_cut + 1, :])
    (out1[:, :, : t_cut + 1, :] * w).sum().backward()
    (out2[:, :, : t_cut + 1, :] * w).sum().backward()

    assert float(q1.grad[:, :, : t_cut + 1, :].abs().max().item()) > 1e-3
    assert (
        float((q1.grad[:, :, : t_cut + 1, :] - q2.grad[:, :, : t_cut + 1, :]).abs().max().item())
        == 0.0
    )
    assert (
        float((k1.grad[:, :, : t_cut + 1, :] - k2.grad[:, :, : t_cut + 1, :]).abs().max().item())
        == 0.0
    )
    assert (
        float((v1.grad[:, :, : t_cut + 1, :] - v2.grad[:, :, : t_cut + 1, :]).abs().max().item())
        == 0.0
    )

    # All-masked rows -> exact 0.0 output & 0.0 gradient, zero NaNs
    all_false = torch.zeros((bsz, seq_len), device=device_str, dtype=torch.bool)
    q3 = torch.randn_like(q1, requires_grad=True)
    k3 = torch.randn_like(k1, requires_grad=True)
    v3 = torch.randn_like(v1, requires_grad=True)
    o3 = fused_causal_tssa_fp32(q3, k3, v3, valid_mask=all_false, backend=backend)
    assert float(o3.abs().max().item()) == 0.0
    o3.sum().backward()
    assert float(q3.grad.abs().max().item()) == 0.0
    assert float(k3.grad.abs().max().item()) == 0.0
    assert float(v3.grad.abs().max().item()) == 0.0

    # Non-contiguous transposed & sliced views
    base = torch.randn(bsz, seq_len + 5, h_q, head_dim + 3, device=device_str, dtype=torch.float32)
    q_nc = base[:, :seq_len, :, :head_dim].transpose(1, 2)
    assert not q_nc.is_contiguous()
    o_nc = fused_causal_tssa_fp32(q_nc, q_nc, q_nc, backend=backend)
    o_c = fused_causal_tssa_fp32(
        q_nc.contiguous(), q_nc.contiguous(), q_nc.contiguous(), backend=backend
    )
    _assert_close_fp64_oracle(o_nc, o_c.double(), rtol=1e-6, atol=1e-6, label="tssa.noncontig")

    # Finite-difference gradient check
    q_fd = torch.randn(1, 2, 7, 16, device=device_str, dtype=torch.float32, requires_grad=True)
    k_fd = torch.randn_like(q_fd, requires_grad=True)
    v_fd = torch.randn_like(q_fd, requires_grad=True)
    w_fd = torch.randn_like(q_fd)
    (fused_causal_tssa_fp32(q_fd, k_fd, v_fd, backend=backend) * w_fd).sum().backward()
    _finite_diff_check(
        lambda x: (
            fused_causal_tssa_fp32(x, k_fd.detach(), v_fd.detach(), backend=backend) * w_fd
        ).sum(),
        q_fd,
        q_fd.grad,
    )

    # NaN / Inf fail-closed
    q_nan = q1.detach().clone()
    q_nan[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NON-FINITE"):
        fused_causal_tssa_fp32(q_nan, k1.detach(), v1.detach(), backend=backend)


# ---------------------------------------------------------------------------
# 3. Kernel 1B: FM-8 Cross-Sectional SSA Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@pytest.mark.parametrize(
    "n_assets,head_dim", [(1, 16), (7, 17), (63, 32), (129, 64), (500, 32), (1024, 32)]
)
def test_csssa_fm8_fp64_parity_fwd_bwd_and_isolation(
    device_str: str, backend: str, n_assets: int, head_dim: int
) -> None:
    torch.manual_seed(300 + n_assets + head_dim)
    bsz, h_q = 2, 2
    q = torch.randn(
        bsz, h_q, n_assets, head_dim, device=device_str, dtype=torch.float32, requires_grad=True
    )
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    fm8 = torch.randint(0, 4, (bsz, n_assets), device=device_str, dtype=torch.int8)
    vm = torch.rand(bsz, n_assets, device=device_str) > 0.1
    vm[:, 0] = True

    out = fused_fm8_csssa_fp32(q, k, v, fm8, valid_mask=vm, softcap=30.0, backend=backend)
    g = torch.randn_like(out)
    out.backward(g)

    q64 = q.detach().double().requires_grad_(True)
    k64 = k.detach().double().requires_grad_(True)
    v64 = v.detach().double().requires_grad_(True)
    ref = fm8_csssa_fp64_reference(q64, k64, v64, fm8, valid_mask=vm, softcap=30.0)
    ref.backward(g.double())

    _assert_close_fp64_oracle(out, ref, rtol=1e-5, atol=1e-5, label="csssa.out")
    _assert_close_fp64_oracle(q.grad, q64.grad, rtol=1e-5, atol=1e-5, label="csssa.dq")
    _assert_close_fp64_oracle(k.grad, k64.grad, rtol=1e-5, atol=1e-5, label="csssa.dk")
    _assert_close_fp64_oracle(v.grad, v64.grad, rtol=1e-5, atol=1e-5, label="csssa.dv")


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_csssa_exact_zero_fm8_bleed_fwd_and_bwd(device_str: str, backend: str) -> None:
    torch.manual_seed(777)
    bsz, h_q, n_assets, head_dim = 2, 4, 97, 32
    fm8 = torch.zeros((bsz, n_assets), device=device_str, dtype=torch.int16)
    fm8[:, 33:67] = 17  # CN_A partition
    fm8[:, 67:] = 33  # CRYPTO partition
    mkt_a = fm8 == 0

    q1 = torch.randn(
        bsz, h_q, n_assets, head_dim, device=device_str, dtype=torch.float32, requires_grad=True
    )
    k1 = torch.randn_like(q1, requires_grad=True)
    v1 = torch.randn_like(q1, requires_grad=True)

    q2 = q1.detach().clone()
    k2 = k1.detach().clone()
    v2 = v1.detach().clone()
    other = ~mkt_a
    q2[other.unsqueeze(1).expand(-1, h_q, -1)] = 1e4
    k2[other.unsqueeze(1).expand(-1, h_q, -1)] = -1e4
    v2[other.unsqueeze(1).expand(-1, h_q, -1)] = 1e4
    q2.requires_grad_(True)
    k2.requires_grad_(True)
    v2.requires_grad_(True)

    o1 = fused_fm8_csssa_fp32(q1, k1, v1, fm8, softcap=30.0, backend=backend)
    o2 = fused_fm8_csssa_fp32(q2, k2, v2, fm8, softcap=30.0, backend=backend)

    sel_a = mkt_a.unsqueeze(1).unsqueeze(-1).expand_as(o1)
    assert float(o1[sel_a].abs().max().item()) > 1e-2
    assert float((o1[sel_a] - o2[sel_a]).abs().max().item()) == 0.0

    # Backward: even with non-zero upstream grad across ALL partitions,
    # Market A grads must stay literally 0.000e+00 identical!
    w = torch.randn_like(o1)
    (o1 * w).sum().backward()
    (o2 * w).sum().backward()
    assert float(q1.grad[sel_a].abs().max().item()) > 1e-3
    assert float((q1.grad[sel_a] - q2.grad[sel_a]).abs().max().item()) == 0.0
    assert float((k1.grad[sel_a] - k2.grad[sel_a]).abs().max().item()) == 0.0
    assert float((v1.grad[sel_a] - v2.grad[sel_a]).abs().max().item()) == 0.0

    # Unsigned fm8_id rejected fail-closed
    with pytest.raises(TypeError, match="signed integer"):
        fused_fm8_csssa_fp32(
            q1.detach(), k1.detach(), v1.detach(), fm8.to(torch.uint8), backend=backend
        )


# ---------------------------------------------------------------------------
# 4. Kernel 2A: 20-Atom CRPS_mix + FZ0 Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@pytest.mark.parametrize("n_rows", [1, 7, 63, 129, 500, 1024])
@pytest.mark.parametrize("fz0_weight", [0.0, 0.35])
def test_crps_mix_fz0_fp64_oracle_parity_fwd_and_bwd(
    device_str: str, backend: str, n_rows: int, fz0_weight: float
) -> None:
    torch.manual_seed(500 + n_rows)
    q = _make_monotonic_19q((n_rows,), device=device_str, seed=500 + n_rows).requires_grad_(True)
    p = (torch.rand(n_rows, device=device_str, dtype=torch.float32) * 0.12).requires_grad_(True)
    rec = (torch.rand(n_rows, device=device_str, dtype=torch.float32) * 1e-4).requires_grad_(True)
    y = torch.randn(n_rows, device=device_str, dtype=torch.float32) * 0.12
    mask = torch.rand(n_rows, device=device_str) > 0.1
    mask[0] = True
    # Inject NaN on a masked-out target to prove masked NaNs never poison active grads!
    if n_rows > 1 and not bool(mask[-1].item()):
        y[-1] = float("nan")

    loss = fused_crps_mix_fz0_loss_fp32(
        q, p, rec, y, mask_valid=mask, fz0_weight=fz0_weight, backend=backend
    )
    loss.backward()

    q64 = q.detach().double().requires_grad_(True)
    p64 = p.detach().double().requires_grad_(True)
    rec64 = rec.detach().double().requires_grad_(True)
    ref = crps_mix_fz0_fp64_reference(
        q64, p64, rec64, y.double(), mask_valid=mask, fz0_weight=fz0_weight
    )
    ref.backward()

    _assert_close_fp64_oracle(loss, ref, rtol=1e-5, atol=1e-5, label="crps_fz0.loss")
    _assert_close_fp64_oracle(q.grad, q64.grad, rtol=1e-5, atol=1e-5, label="crps_fz0.dq")
    _assert_close_fp64_oracle(p.grad, p64.grad, rtol=1e-5, atol=1e-5, label="crps_fz0.dp")
    _assert_close_fp64_oracle(rec.grad, rec64.grad, rtol=1e-5, atol=1e-5, label="crps_fz0.drec")

    if fz0_weight == 0.0:
        uh_loss = crps_mix_loss_fp64(q.detach(), p.detach(), rec.detach(), y, mask_valid=mask)
        _assert_close_fp64_oracle(loss, uh_loss, rtol=1e-5, atol=1e-5, label="crps.vs_unified_head")


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_crps_mix_fz0_5d_layout_fd_all_masked_and_nan(device_str: str, backend: str) -> None:
    torch.manual_seed(611)
    # Realistic 5D shape [B=2, T=3, N=5, H=12, Q=19]
    q = _make_monotonic_19q((2, 3, 5, 12), device=device_str, seed=611).requires_grad_(True)
    p = (
        torch.rand(2, 3, 5, 12, device=device_str, dtype=torch.float32) * 0.08 + 0.01
    ).requires_grad_(True)
    rec = (torch.rand(2, 3, 5, 12, device=device_str, dtype=torch.float32) * 1e-4).requires_grad_(
        True
    )
    y = torch.randn(2, 3, 5, 12, device=device_str, dtype=torch.float32) * 0.08
    elem = fused_crps_mix_fz0_loss_fp32(
        q, p, rec, y, fz0_weight=0.2, reduction="none", backend=backend
    )
    assert elem.shape == (2, 3, 5, 12) and elem.dtype == torch.float32
    assert float(elem.min().item()) >= 0.0

    # Central finite-difference check on small batch (avoiding exact y == atom kinks)
    q_s = _make_monotonic_19q((4,), device=device_str, seed=612).requires_grad_(True)
    p_s = torch.tensor(
        [0.02, 0.08, 0.01, 0.12], device=device_str, dtype=torch.float32, requires_grad=True
    )
    rec_s = torch.tensor(
        [1e-5, 2e-5, 3e-5, 4e-5], device=device_str, dtype=torch.float32, requires_grad=True
    )
    y_s = torch.tensor([0.031, -0.073, 0.117, -0.251], device=device_str, dtype=torch.float32)
    l_s = fused_crps_mix_fz0_loss_fp32(q_s, p_s, rec_s, y_s, fz0_weight=0.25, backend=backend)
    l_s.backward()
    _finite_diff_check(
        lambda x: fused_crps_mix_fz0_loss_fp32(
            x, p_s.detach(), rec_s.detach(), y_s, fz0_weight=0.25, backend=backend
        ),
        q_s,
        q_s.grad,
        eps=5e-4,
        tol=5e-3,
    )
    _finite_diff_check(
        lambda x: fused_crps_mix_fz0_loss_fp32(
            q_s.detach(), x, rec_s.detach(), y_s, fz0_weight=0.25, backend=backend
        ),
        p_s,
        p_s.grad,
        eps=5e-4,
        tol=5e-3,
    )

    # All-masked -> 0.0 loss, 0.0 grad, zero NaNs
    all_false = torch.zeros(4, device=device_str, dtype=torch.bool)
    q_s.grad = p_s.grad = rec_s.grad = None
    l_z = fused_crps_mix_fz0_loss_fp32(
        q_s, p_s, rec_s, y_s, mask_valid=all_false, fz0_weight=0.25, backend=backend
    )
    assert float(l_z.item()) == 0.0
    l_z.backward()
    assert float(q_s.grad.abs().max().item()) == 0.0

    # Active NaN rejected fail-closed
    y_bad = y_s.clone()
    y_bad[0] = float("inf")
    with pytest.raises(ValueError, match="NON-FINITE"):
        fused_crps_mix_fz0_loss_fp32(
            q_s.detach(), p_s.detach(), rec_s.detach(), y_bad, backend=backend
        )


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@pytest.mark.parametrize("fz0_weight", [0.0, 0.35])
def test_crps_mix_fz0_tied_clamped_unsorted_and_boundary_alpha_fallback(
    device_str: str, backend: str, fz0_weight: float
) -> None:
    """Exercise tied, clamped, unsorted quantiles (fallback path) and boundary p_ruin=0/1."""
    torch.manual_seed(619)
    n_rows = 40
    q = _make_monotonic_19q((n_rows,), device=device_str, seed=619)
    # Row 0: tied adjacent survivor quantiles (triggers fallback path)
    q[0, 3] = q[0, 2]
    q[0, 4] = q[0, 2]
    # Row 1: clamped saturation at +/-12.0 (> clamp_log_return=10.0)
    q[1, :5] = -12.0
    q[1, -4:] = 12.0
    # Row 2: unsorted / inverted survivor quantiles
    q[2] = torch.flip(q[2], dims=[0])
    # Row 3: all identical survivor quantiles
    q[3] = 0.05
    # Row 4: boundary p_ruin=0.0, Row 5: boundary p_ruin=1.0
    p = torch.rand(n_rows, device=device_str, dtype=torch.float32) * 0.15
    p[4] = 0.0
    p[5] = 1.0
    # Row 6: exact CDF alpha boundary (p_ruin = 0.05 == fz0_alpha)
    p[6] = 0.05
    rec = torch.rand(n_rows, device=device_str, dtype=torch.float32) * 1e-3
    y = torch.randn(n_rows, device=device_str, dtype=torch.float32) * 0.12

    q_in = q.clone().requires_grad_(True)
    p_in = p.clone().requires_grad_(True)
    rec_in = rec.clone().requires_grad_(True)
    loss = fused_crps_mix_fz0_loss_fp32(
        q_in, p_in, rec_in, y, fz0_weight=fz0_weight, backend=backend
    )
    loss.backward()

    q64 = q.double().requires_grad_(True)
    p64 = p.double().requires_grad_(True)
    rec64 = rec.double().requires_grad_(True)
    ref = crps_mix_fz0_fp64_reference(q64, p64, rec64, y.double(), fz0_weight=fz0_weight)
    ref.backward()

    _assert_close_fp64_oracle(loss, ref, rtol=1e-5, atol=1e-5, label="crps_tie.loss")
    _assert_close_fp64_oracle(q_in.grad, q64.grad, rtol=1e-5, atol=1e-5, label="crps_tie.dq")
    _assert_close_fp64_oracle(p_in.grad, p64.grad, rtol=1e-5, atol=1e-5, label="crps_tie.dp")
    _assert_close_fp64_oracle(rec_in.grad, rec64.grad, rtol=1e-5, atol=1e-5, label="crps_tie.drec")


# ---------------------------------------------------------------------------
# 5. Kernel 2B: Batched Box-Neutral KKT Projection Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@pytest.mark.parametrize("n_assets", [1, 7, 63, 129, 500, 1024])
@pytest.mark.parametrize("market_neutral", [True, False])
def test_box_neutral_kkt_parity_and_implicit_bwd(
    device_str: str, backend: str, n_assets: int, market_neutral: bool
) -> None:
    if n_assets == 1 and market_neutral:
        # With N=1, sum(w)=0 pins w=0 deterministically (test that exact degenerate edge!)
        z = torch.tensor([[0.7]], device=device_str, dtype=torch.float32, requires_grad=True)
        lo = torch.tensor([[-0.5]], device=device_str, dtype=torch.float32)
        hi = torch.tensor([[0.5]], device=device_str, dtype=torch.float32)
        w = fused_box_neutral_kkt_proj_fp32(
            z, lo, hi, market_neutral=True, gross_cap=1.0, backend=backend
        )
        assert float(w.abs().max().item()) <= 1e-6
        return

    torch.manual_seed(800 + n_assets + (1000 if market_neutral else 0))
    bsz = 6
    for gcap in (0.35, 3.0):
        z = (
            torch.randn(bsz, n_assets, device=device_str, dtype=torch.float32) * 0.4
        ).requires_grad_(True)
        lo = (
            -torch.rand(bsz, n_assets, device=device_str, dtype=torch.float32) * 0.15 - 0.05
        ).requires_grad_(True)
        hi = (
            torch.rand(bsz, n_assets, device=device_str, dtype=torch.float32) * 0.15 + 0.05
        ).requires_grad_(True)
        tmask = torch.ones(bsz, n_assets, device=device_str, dtype=torch.bool)
        if n_assets >= 7:
            # Lock index 0 at lo=0.0 to exercise locked/untradable exclusion!
            with torch.no_grad():
                lo[:, 0] = 0.0
                hi[:, 0] = 0.0
            tmask[:, 0] = False

        w = fused_box_neutral_kkt_proj_fp32(
            z,
            lo,
            hi,
            market_neutral=market_neutral,
            target_sum=0.0,
            gross_cap=gcap,
            tradable_mask=tmask,
            backend=backend,
        )
        g = torch.randn_like(w)
        w.backward(g)

        z64 = z.detach().double().requires_grad_(True)
        lo64 = lo.detach().double().requires_grad_(True)
        hi64 = hi.detach().double().requires_grad_(True)
        w_ref = project_box_neutral_gross_exact(
            z64,
            lo64,
            hi64,
            market_neutral=market_neutral,
            target_sum=0.0,
            gross_cap=gcap,
            tradable_mask=tmask,
        )
        w_ref.backward(g.double())

        _assert_close_fp64_oracle(w, w_ref, rtol=1e-5, atol=1e-5, label="kkt.w")
        _assert_close_fp64_oracle(z.grad, z64.grad, rtol=1e-5, atol=1e-5, label="kkt.gz")
        _assert_close_fp64_oracle(lo.grad, lo64.grad, rtol=1e-5, atol=1e-5, label="kkt.glo")
        _assert_close_fp64_oracle(hi.grad, hi64.grad, rtol=1e-5, atol=1e-5, label="kkt.ghi")

        # Primal KKT constraint feasibility invariants
        assert bool((w >= lo - 1e-5).all().item()) and bool((w <= hi + 1e-5).all().item())
        assert float((w.abs().sum(dim=-1) - gcap).max().item()) <= 1e-5
        if market_neutral:
            assert float(w.sum(dim=-1).abs().max().item()) <= 1e-5


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_box_neutral_kkt_fd_and_fail_closed(device_str: str, backend: str) -> None:
    torch.manual_seed(855)
    z = torch.tensor(
        [[0.12, -0.09, 0.04, -0.07, 0.02, -0.02, 0.15]],
        device=device_str,
        dtype=torch.float32,
        requires_grad=True,
    )
    lo = torch.full_like(z, -0.3)
    hi = torch.full_like(z, 0.3)
    w_vec = torch.randn_like(z)
    out = fused_box_neutral_kkt_proj_fp32(
        z, lo, hi, market_neutral=True, gross_cap=0.45, backend=backend
    )
    (out * w_vec).sum().backward()
    _finite_diff_check(
        lambda x: (
            fused_box_neutral_kkt_proj_fp32(
                x, lo, hi, market_neutral=True, gross_cap=0.45, backend=backend
            )
            * w_vec
        ).sum(),
        z,
        z.grad,
        eps=5e-4,
        tol=5e-3,
    )
    # Fail closed on lo > hi and NaN
    with pytest.raises(ValueError, match="lo > hi"):
        fused_box_neutral_kkt_proj_fp32(z.detach(), hi, lo, backend=backend)
    z_nan = z.detach().clone()
    z_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NON-FINITE"):
        fused_box_neutral_kkt_proj_fp32(z_nan, lo, hi, backend=backend)


# ---------------------------------------------------------------------------
# 6. Kernel 3A: Chunk-32 Gated DeltaNet + MIRAS-Yaad Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@pytest.mark.parametrize(
    "seq_len,d_k,d_v,yaad_mode",
    [
        (1, 16, 16, "scalar"),
        (7, 17, 13, "tensor"),
        (31, 32, 32, "scalar"),
        (32, 32, 32, "none"),
        (63, 32, 32, "scalar"),
        (129, 48, 32, "tensor"),
    ],
)
def test_gated_deltanet_yaad_fp64_parity_fwd_and_bwd(
    device_str: str, backend: str, seq_len: int, d_k: int, d_v: int, yaad_mode: str
) -> None:
    torch.manual_seed(900 + seq_len + d_k)
    bsz, n_h = 2, 2
    q = (
        torch.randn(bsz, n_h, seq_len, d_k, device=device_str, dtype=torch.float32) * 0.3
    ).requires_grad_(True)
    k = (
        torch.randn(bsz, n_h, seq_len, d_k, device=device_str, dtype=torch.float32) * 0.3
    ).requires_grad_(True)
    v = (
        torch.randn(bsz, n_h, seq_len, d_v, device=device_str, dtype=torch.float32) * 0.3
    ).requires_grad_(True)
    alpha = (
        torch.rand(bsz, n_h, seq_len, device=device_str, dtype=torch.float32) * 0.5 + 0.45
    ).requires_grad_(True)
    beta = (
        torch.rand(bsz, n_h, seq_len, device=device_str, dtype=torch.float32) * 0.4 + 0.05
    ).requires_grad_(True)
    init_m = (
        torch.randn(bsz, n_h, d_v, d_k, device=device_str, dtype=torch.float32) * 0.1
    ).requires_grad_(True)

    if yaad_mode == "scalar":
        yd: float | Tensor | None = 0.75
        yd64: float | Tensor | None = 0.75
    elif yaad_mode == "tensor":
        yd = (
            torch.rand(bsz, n_h, seq_len, device=device_str, dtype=torch.float32) * 0.8 + 0.3
        ).requires_grad_(True)
        yd64 = yd.detach().double().requires_grad_(True)
    else:
        yd = None
        yd64 = None

    out, final_m = fused_gated_deltanet_yaad_fp32(
        q, k, v, alpha, beta, initial_state=init_m, yaad_delta=yd, chunk_size=32, backend=backend
    )
    g_out = torch.randn_like(out)
    g_fin = torch.randn_like(final_m)
    (out * g_out).sum().add((final_m * g_fin).sum()).backward()

    q64 = q.detach().double().requires_grad_(True)
    k64 = k.detach().double().requires_grad_(True)
    v64 = v.detach().double().requires_grad_(True)
    a64 = alpha.detach().double().requires_grad_(True)
    b64 = beta.detach().double().requires_grad_(True)
    m0_64 = init_m.detach().double().requires_grad_(True)
    ref_out, ref_fin = gated_deltanet_yaad_fp64_reference(
        q64, k64, v64, a64, b64, initial_state=m0_64, yaad_delta=yd64
    )
    (ref_out * g_out.double()).sum().add((ref_fin * g_fin.double()).sum()).backward()

    _assert_close_fp64_oracle(out, ref_out, rtol=1e-5, atol=1e-5, label="deltanet.out")
    _assert_close_fp64_oracle(final_m, ref_fin, rtol=1e-5, atol=1e-5, label="deltanet.final")
    _assert_close_fp64_oracle(q.grad, q64.grad, rtol=1e-5, atol=1e-5, label="deltanet.dq")
    _assert_close_fp64_oracle(k.grad, k64.grad, rtol=1e-5, atol=1e-5, label="deltanet.dk")
    _assert_close_fp64_oracle(v.grad, v64.grad, rtol=1e-5, atol=1e-5, label="deltanet.dv")
    _assert_close_fp64_oracle(alpha.grad, a64.grad, rtol=1e-5, atol=1e-5, label="deltanet.dalpha")
    _assert_close_fp64_oracle(beta.grad, b64.grad, rtol=1e-5, atol=1e-5, label="deltanet.dbeta")
    _assert_close_fp64_oracle(init_m.grad, m0_64.grad, rtol=1e-5, atol=1e-5, label="deltanet.dinit")
    if isinstance(yd, Tensor) and isinstance(yd64, Tensor):
        _assert_close_fp64_oracle(yd.grad, yd64.grad, rtol=1e-5, atol=1e-5, label="deltanet.ddelta")


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_gated_deltanet_yaad_causality_outlier_brake_alpha0_and_fd(
    device_str: str, backend: str
) -> None:
    torch.manual_seed(950)
    bsz, n_h, seq_len, d = 1, 2, 70, 16
    t_cut = 37

    q1 = torch.randn(
        bsz, n_h, seq_len, d, device=device_str, dtype=torch.float32, requires_grad=True
    )
    k1 = torch.randn_like(q1, requires_grad=True)
    v1 = torch.randn_like(q1, requires_grad=True)
    a1 = (
        torch.rand(bsz, n_h, seq_len, device=device_str, dtype=torch.float32) * 0.4 + 0.5
    ).requires_grad_(True)
    b1 = (
        torch.rand(bsz, n_h, seq_len, device=device_str, dtype=torch.float32) * 0.4 + 0.1
    ).requires_grad_(True)
    # Test alpha == 0.0 regime-wipe step inside chunk!
    with torch.no_grad():
        a1[:, :, 15] = 0.0

    q2 = q1.detach().clone()
    k2 = k1.detach().clone()
    v2 = v1.detach().clone()
    a2 = a1.detach().clone()
    b2 = b1.detach().clone()
    q2[:, :, t_cut + 1 :, :] = 1e3
    k2[:, :, t_cut + 1 :, :] = -1e3
    v2[:, :, t_cut + 1 :, :] = 1e4
    for ten in (q2, k2, v2, a2, b2):
        ten.requires_grad_(True)

    o1, _ = fused_gated_deltanet_yaad_fp32(q1, k1, v1, a1, b1, yaad_delta=1.0, backend=backend)
    o2, _ = fused_gated_deltanet_yaad_fp32(q2, k2, v2, a2, b2, yaad_delta=1.0, backend=backend)
    assert float(o1[:, :, : t_cut + 1, :].abs().max().item()) > 1e-2
    assert float((o1[:, :, : t_cut + 1, :] - o2[:, :, : t_cut + 1, :]).abs().max().item()) == 0.0

    w = torch.randn_like(o1[:, :, : t_cut + 1, :])
    (o1[:, :, : t_cut + 1, :] * w).sum().backward()
    (o2[:, :, : t_cut + 1, :] * w).sum().backward()
    assert float(v1.grad[:, :, : t_cut + 1, :].abs().max().item()) > 1e-3
    assert (
        float((q1.grad[:, :, : t_cut + 1, :] - q2.grad[:, :, : t_cut + 1, :]).abs().max().item())
        == 0.0
    )
    assert (
        float((k1.grad[:, :, : t_cut + 1, :] - k2.grad[:, :, : t_cut + 1, :]).abs().max().item())
        == 0.0
    )
    assert (
        float((v1.grad[:, :, : t_cut + 1, :] - v2.grad[:, :, : t_cut + 1, :]).abs().max().item())
        == 0.0
    )
    assert (
        float((a1.grad[:, :, : t_cut + 1] - a2.grad[:, :, : t_cut + 1]).abs().max().item()) == 0.0
    )
    assert (
        float((b1.grad[:, :, : t_cut + 1] - b2.grad[:, :, : t_cut + 1]).abs().max().item()) == 0.0
    )

    # MIRAS-Yaad outlier surprise braking: 1e4 flash crash bounded by beta * delta!
    v_spike = torch.zeros(1, 1, 1, 16, device=device_str, dtype=torch.float32)
    v_spike[0, 0, 0, 0] = 1e4
    k_u = torch.zeros(1, 1, 1, 16, device=device_str, dtype=torch.float32)
    k_u[0, 0, 0, 0] = 1.0
    a_u = torch.ones(1, 1, 1, device=device_str, dtype=torch.float32)
    b_u = torch.full((1, 1, 1), 0.25, device=device_str, dtype=torch.float32)
    _, m_yaad = fused_gated_deltanet_yaad_fp32(
        k_u, k_u, v_spike, a_u, b_u, yaad_delta=1.0, backend=backend
    )
    _, m_lin = fused_gated_deltanet_yaad_fp32(
        k_u, k_u, v_spike, a_u, b_u, yaad_delta=None, backend=backend
    )
    assert float(torch.linalg.norm(m_yaad).item()) <= 0.25 + 1e-4
    assert float(torch.linalg.norm(m_lin).item()) > 2000.0

    # Central finite-difference check
    q_f = torch.randn(1, 1, 5, 16, device=device_str, dtype=torch.float32, requires_grad=True)
    k_f = torch.randn_like(q_f, requires_grad=True)
    v_f = torch.randn_like(q_f, requires_grad=True)
    a_f = torch.full((1, 1, 5), 0.85, device=device_str, dtype=torch.float32, requires_grad=True)
    b_f = torch.full((1, 1, 5), 0.30, device=device_str, dtype=torch.float32, requires_grad=True)
    w_f = torch.randn_like(q_f)
    o_f, _ = fused_gated_deltanet_yaad_fp32(
        q_f, k_f, v_f, a_f, b_f, yaad_delta=0.8, backend=backend
    )
    (o_f * w_f).sum().backward()
    _finite_diff_check(
        lambda x: (
            fused_gated_deltanet_yaad_fp32(
                q_f.detach(),
                x,
                v_f.detach(),
                a_f.detach(),
                b_f.detach(),
                yaad_delta=0.8,
                backend=backend,
            )[0]
            * w_f
        ).sum(),
        k_f,
        k_f.grad,
    )


# ---------------------------------------------------------------------------
# 7. Kernel 3B: F2 Pairwise (re, im) SO(2) Retraction Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@pytest.mark.parametrize(
    "n_rows,dim", [(1, 2), (7, 7), (63, 64), (129, 129), (500, 64), (1024, 128)]
)
@pytest.mark.parametrize("preserve_radius", [False, True])
def test_f2_so2_retract_parity_unit_norm_and_scales(
    device_str: str, backend: str, n_rows: int, dim: int, preserve_radius: bool
) -> None:
    torch.manual_seed(1100 + n_rows + dim)
    h = (torch.randn(n_rows, dim, device=device_str, dtype=torch.float32) * 2.0).requires_grad_(
        True
    )
    delta = (torch.randn(n_rows, dim, device=device_str, dtype=torch.float32) * 0.5).requires_grad_(
        True
    )

    # Mode A: with delta
    out = fused_f2_so2_retract_fp32(h, delta, preserve_radius=preserve_radius, backend=backend)
    g = torch.randn_like(out)
    out.backward(g)

    h64 = h.detach().double().requires_grad_(True)
    d64 = delta.detach().double().requires_grad_(True)
    ref = f2_so2_retract_fp64_reference(h64, d64, preserve_radius=preserve_radius)
    ref.backward(g.double())

    _assert_close_fp64_oracle(out, ref, rtol=1e-5, atol=1e-5, label="so2.out")
    _assert_close_fp64_oracle(h.grad, h64.grad, rtol=1e-5, atol=1e-5, label="so2.dh")
    _assert_close_fp64_oracle(delta.grad, d64.grad, rtol=1e-5, atol=1e-5, label="so2.dd")

    d_even = (dim // 2) * 2
    pairs = out[:, :d_even].reshape(n_rows, dim // 2, 2).double()
    norms = torch.linalg.vector_norm(pairs, dim=-1)
    h_norms = torch.linalg.vector_norm(
        h.detach()[:, :d_even].reshape(n_rows, dim // 2, 2).double(), dim=-1
    )
    if not preserve_radius:
        assert float((norms - 1.0).abs().max().item()) <= 1e-6
    else:
        assert float(((norms - h_norms).abs() / h_norms.clamp(min=1e-12)).max().item()) <= 1e-6
        # Verify full-tensor parity (including odd trailing scalar!) vs frozen Tier B reference.
        h_tb = h.detach().clone().requires_grad_(True)
        d_tb = delta.detach().clone().requires_grad_(True)
        ref_idc = pairwise_phase_sphere_retract_fp64(h_tb, d_tb)
        ref_idc.backward(g)
        _assert_close_fp64_oracle(out, ref_idc.double(), rtol=1e-5, atol=1e-5, label="so2.vs_idc")
        _assert_close_fp64_oracle(
            h.grad, h_tb.grad.double(), rtol=1e-5, atol=1e-5, label="so2.dh_vs_idc"
        )
        _assert_close_fp64_oracle(
            delta.grad, d_tb.grad.double(), rtol=1e-5, atol=1e-5, label="so2.dd_vs_idc"
        )


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_f2_so2_extreme_scales_1e30_origin_fd_and_nan_fail_closed(
    device_str: str, backend: str
) -> None:
    torch.manual_seed(1200)
    scales = [1e-30, 1e-20, 1e-10, 1.0, 1e10, 1e20, 1e30]
    base = torch.tensor(
        [[0.6, -0.8, 1.2, 0.5, -0.3, 0.9, 2.0, -1.5]],
        device=device_str,
        dtype=torch.float32,
    )
    delta_base = torch.tensor(
        [[0.1, 0.4, -0.2, 0.3, 0.5, -0.1, -0.4, 0.2]],
        device=device_str,
        dtype=torch.float32,
    )
    for sc in scales:
        h_s = base * sc
        d_s = delta_base * sc
        z_unit = fused_f2_so2_retract_fp32(h_s, None, preserve_radius=False, backend=backend)
        norms = torch.linalg.vector_norm(z_unit.reshape(-1, 2).double(), dim=-1)
        assert float((norms - 1.0).abs().max().item()) <= 1e-6, f"scale={sc} norm err"

        z_ret = fused_f2_so2_retract_fp32(h_s, d_s, preserve_radius=False, backend=backend)
        norms_r = torch.linalg.vector_norm(z_ret.reshape(-1, 2).double(), dim=-1)
        assert float((norms_r - 1.0).abs().max().item()) <= 1e-6, f"scale={sc} retract norm err"

    # Exact origin h == 0 -> exact 0 output & identity gradient when delta=None
    h0 = torch.zeros(2, 6, device=device_str, dtype=torch.float32, requires_grad=True)
    z0 = fused_f2_so2_retract_fp32(h0, None, preserve_radius=False, backend=backend)
    assert float(z0.abs().max().item()) == 0.0
    g0 = torch.randn_like(z0)
    z0.backward(g0)
    assert float((h0.grad - g0).abs().max().item()) == 0.0

    # Central finite-difference check
    h_fd = torch.tensor(
        [[1.3, -0.7, -0.9, 1.1]], device=device_str, dtype=torch.float32, requires_grad=True
    )
    d_fd = torch.tensor(
        [[0.2, 0.5, -0.3, 0.4]], device=device_str, dtype=torch.float32, requires_grad=True
    )
    w_fd = torch.randn_like(h_fd)
    (
        fused_f2_so2_retract_fp32(h_fd, d_fd, preserve_radius=False, backend=backend) * w_fd
    ).sum().backward()
    _finite_diff_check(
        lambda x: (
            fused_f2_so2_retract_fp32(x, d_fd.detach(), preserve_radius=False, backend=backend)
            * w_fd
        ).sum(),
        h_fd,
        h_fd.grad,
    )
    _finite_diff_check(
        lambda x: (
            fused_f2_so2_retract_fp32(h_fd.detach(), x, preserve_radius=False, backend=backend)
            * w_fd
        ).sum(),
        d_fd,
        d_fd.grad,
    )

    # NaN / Inf fail-closed
    for bad_v in (float("nan"), float("inf"), float("-inf")):
        h_bad = base.clone()
        h_bad[0, 1] = bad_v
        with pytest.raises(ValueError, match="NON-FINITE"):
            fused_f2_so2_retract_fp32(h_bad, backend=backend)
        with pytest.raises(ValueError, match="NON-FINITE"):
            fused_f2_so2_retract_fp32(base, h_bad, backend=backend)


# ---------------------------------------------------------------------------
# 8. Deterministic Hypothesis Property-Based Tests (derandomize=True, #1694)
# ---------------------------------------------------------------------------


@settings(max_examples=12, derandomize=True, database=None, deadline=None)
@given(
    seq_len=st.integers(min_value=2, max_value=35),
    head_dim=st.integers(min_value=4, max_value=32),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_tssa_causality_and_fp64_parity(seq_len: int, head_dim: int, seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q_cpu = torch.randn(1, 2, seq_len, head_dim, generator=gen, dtype=torch.float32)
    k_cpu = torch.randn(1, 2, seq_len, head_dim, generator=gen, dtype=torch.float32)
    v_cpu = torch.randn(1, 2, seq_len, head_dim, generator=gen, dtype=torch.float32)
    t_cut = seq_len // 2
    ref_cpu = causal_tssa_fp64_reference(q_cpu, k_cpu, v_cpu)
    for dev, be in BACKEND_TARGETS:
        q = q_cpu.to(dev)
        k = k_cpu.to(dev)
        v = v_cpu.to(dev)
        q2, k2, v2 = q.clone(), k.clone(), v.clone()
        q2[:, :, t_cut:, :] = 999.0
        k2[:, :, t_cut:, :] = -999.0
        v2[:, :, t_cut:, :] = 999.0

        o1 = fused_causal_tssa_fp32(q, k, v, backend=be)
        o2 = fused_causal_tssa_fp32(q2, k2, v2, backend=be)
        assert float((o1[:, :, :t_cut, :] - o2[:, :, :t_cut, :]).abs().max().item()) == 0.0
        _assert_close_fp64_oracle(o1, ref_cpu, rtol=1e-5, atol=1e-5, label=f"prop.tssa[{be}]")


@settings(max_examples=12, derandomize=True, database=None, deadline=None)
@given(
    n_assets=st.integers(min_value=2, max_value=35),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_csssa_fm8_isolation(n_assets: int, seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q_cpu = torch.randn(1, 2, n_assets, 16, generator=gen, dtype=torch.float32)
    k_cpu = torch.randn(1, 2, n_assets, 16, generator=gen, dtype=torch.float32)
    v_cpu = torch.randn(1, 2, n_assets, 16, generator=gen, dtype=torch.float32)
    fm8_cpu = torch.randint(0, 3, (1, n_assets), generator=gen, dtype=torch.int8)
    fm8_cpu[0, 0] = 0
    fm8_cpu[0, -1] = 1
    for dev, be in BACKEND_TARGETS:
        q, k, v, fm8 = q_cpu.to(dev), k_cpu.to(dev), v_cpu.to(dev), fm8_cpu.to(dev)
        q2, k2, v2 = q.clone(), k.clone(), v.clone()
        other = fm8 != 0
        q2[:, :, other[0], :] = 5e3
        k2[:, :, other[0], :] = -5e3
        v2[:, :, other[0], :] = 5e3

        o1 = fused_fm8_csssa_fp32(q, k, v, fm8, backend=be)
        o2 = fused_fm8_csssa_fp32(q2, k2, v2, fm8, backend=be)
        m0 = fm8[0] == 0
        assert float((o1[:, :, m0, :] - o2[:, :, m0, :]).abs().max().item()) == 0.0


@settings(max_examples=12, derandomize=True, database=None, deadline=None)
@given(
    n_assets=st.integers(min_value=2, max_value=40),
    gross_cap=st.floats(min_value=0.1, max_value=2.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_kkt_feasibility_and_idempotence(n_assets: int, gross_cap: float, seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z_cpu = torch.randn(2, n_assets, generator=gen, dtype=torch.float32) * 0.5
    for dev, be in BACKEND_TARGETS:
        z = z_cpu.to(dev)
        lo = torch.full_like(z, -0.5)
        hi = torch.full_like(z, 0.5)

        w1 = fused_box_neutral_kkt_proj_fp32(
            z, lo, hi, market_neutral=True, target_sum=0.0, gross_cap=gross_cap, backend=be
        )
        w2 = fused_box_neutral_kkt_proj_fp32(
            w1, lo, hi, market_neutral=True, target_sum=0.0, gross_cap=gross_cap, backend=be
        )
        assert bool((w1 >= lo - 1e-5).all().item()) and bool((w1 <= hi + 1e-5).all().item())
        assert float(w1.sum(dim=-1).abs().max().item()) <= 1e-5
        assert float((w1.abs().sum(dim=-1) - gross_cap).max().item()) <= 1e-5
        # Idempotence: projecting a feasible point returns itself!
        assert float((w2 - w1).abs().max().item()) <= 1e-5


@settings(max_examples=12, derandomize=True, database=None, deadline=None)
@given(
    n_rows=st.integers(min_value=1, max_value=32),
    fz0_w=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_crps_fz0_nonneg_and_fp64_parity(n_rows: int, fz0_w: float, seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q_cpu = _make_monotonic_19q((n_rows,), device="cpu", seed=seed)
    p_cpu = torch.rand(n_rows, generator=gen, dtype=torch.float32) * 0.2
    rec_cpu = torch.rand(n_rows, generator=gen, dtype=torch.float32) * 1e-4
    y_cpu = torch.randn(n_rows, generator=gen, dtype=torch.float32) * 0.1
    ref_cpu = crps_mix_fz0_fp64_reference(q_cpu, p_cpu, rec_cpu, y_cpu, fz0_weight=fz0_w)
    for dev, be in BACKEND_TARGETS:
        loss = fused_crps_mix_fz0_loss_fp32(
            q_cpu.to(dev),
            p_cpu.to(dev),
            rec_cpu.to(dev),
            y_cpu.to(dev),
            fz0_weight=fz0_w,
            backend=be,
        )
        assert float(loss.item()) >= 0.0
        _assert_close_fp64_oracle(loss, ref_cpu, rtol=1e-5, atol=1e-5, label=f"prop.crps[{be}]")


@settings(max_examples=12, derandomize=True, database=None, deadline=None)
@given(
    exp10=st.floats(min_value=-30.0, max_value=30.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_f2_so2_scale_invariance_and_unit_norm(exp10: float, seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ang = torch.rand(4, 8, generator=gen, dtype=torch.float32) * (2.0 * math.pi)
    base_cpu = torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1).reshape(4, 16)
    scale = float(10.0**exp10)
    for dev, be in BACKEND_TARGETS:
        base = base_cpu.to(dev)
        h_scaled = base * scale
        z_base = fused_f2_so2_retract_fp32(base, None, preserve_radius=False, backend=be)
        z_scaled = fused_f2_so2_retract_fp32(h_scaled, None, preserve_radius=False, backend=be)
        norms = torch.linalg.vector_norm(z_scaled.reshape(-1, 2).double(), dim=-1)
        assert float((norms - 1.0).abs().max().item()) <= 1e-6
        assert float((z_scaled - z_base).abs().max().item()) <= 1e-5


@settings(max_examples=15, derandomize=True, database=None, deadline=None)
@given(
    n_pairs=st.integers(min_value=1, max_value=16),
    preserve_radius=st.booleans(),
    with_delta=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_f2_so2_origin_and_mixed_zero_grad_finite(
    n_pairs: int, preserve_radius: bool, with_delta: bool, seed: int
) -> None:
    """Bug-to-property (#1694): zero-origin & mixed-zero pairs stay finite with exact adjoints."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    h_base = torch.randn(3, 2 * n_pairs, generator=gen, dtype=torch.float32)
    h_base[0, :] = 0.0  # exact all-zero origin row
    h_base[1, :2] = 0.0  # mixed zero + non-zero row
    d_base = torch.randn(3, 2 * n_pairs, generator=gen, dtype=torch.float32) * 0.25
    d_base[0, :2] = 0.0  # exact zero delta on first origin pair -> identity adjoint!
    g_base = torch.randn(3, 2 * n_pairs, generator=gen, dtype=torch.float32)

    for dev_str, be in BACKEND_TARGETS:
        h = h_base.to(dev_str).clone().detach().requires_grad_(True)
        d = d_base.to(dev_str).clone().detach().requires_grad_(True) if with_delta else None
        g = g_base.to(dev_str)
        out = fused_f2_so2_retract_fp32(h, d, preserve_radius=preserve_radius, backend=be)
        assert bool(torch.isfinite(out).all().item())
        assert float(out[0].abs().max().item()) == 0.0
        out.backward(g)
        assert bool(torch.isfinite(h.grad).all().item())
        assert float((h.grad[0, :2] - g[0, :2]).abs().max().item()) <= 1e-6
        if d is not None:
            assert bool(torch.isfinite(d.grad).all().item())
            assert float(d.grad[0].abs().max().item()) == 0.0


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_adversarial_empty_negative_fm8_scalar_kkt_fallbacks_and_d128_smem(
    device_str: str, backend: str
) -> None:
    """Guard empty shapes, negative fm8_id sentinels, 0-D KKT tensors, fallbacks, & D=128 SMEM."""
    # 1. Empty shapes (T=0, N=0, R=0, D=1) preserve autograd connectivity fwd+bwd
    q0 = torch.empty(1, 2, 0, 16, device=device_str, dtype=torch.float32, requires_grad=True)
    k0 = torch.empty_like(q0, requires_grad=True)
    v0 = torch.empty_like(q0, requires_grad=True)
    o0 = fused_causal_tssa_fp32(q0, k0, v0, backend=backend)
    assert o0.shape == (1, 2, 0, 16)
    o0.sum().backward()
    assert q0.grad is not None and q0.grad.shape == q0.shape

    fm8_0 = torch.empty(1, 0, device=device_str, dtype=torch.int8)
    o0c = fused_fm8_csssa_fp32(q0, k0, v0, fm8_0, backend=backend)
    assert o0c.shape == (1, 2, 0, 16)
    o0c.sum().backward()

    qc0 = torch.empty(0, 19, device=device_str, dtype=torch.float32, requires_grad=True)
    pc0 = torch.empty(0, device=device_str, dtype=torch.float32, requires_grad=True)
    rc0 = torch.empty(0, device=device_str, dtype=torch.float32, requires_grad=True)
    yc0 = torch.empty(0, device=device_str, dtype=torch.float32)
    lc0 = fused_crps_mix_fz0_loss_fp32(qc0, pc0, rc0, yc0, fz0_weight=0.35, backend=backend)
    assert float(lc0.item()) == 0.0
    lc0.backward()

    zk0 = torch.empty(2, 0, device=device_str, dtype=torch.float32, requires_grad=True)
    wk0 = fused_box_neutral_kkt_proj_fp32(zk0, zk0.detach(), zk0.detach(), backend=backend)
    assert wk0.shape == (2, 0)
    wk0.sum().backward()

    a0 = torch.empty(1, 2, 0, device=device_str, dtype=torch.float32, requires_grad=True)
    b0 = torch.empty_like(a0, requires_grad=True)
    init0 = torch.randn(1, 2, 16, 16, device=device_str, dtype=torch.float32, requires_grad=True)
    od0, sd0 = fused_gated_deltanet_yaad_fp32(
        q0, k0, v0, a0, b0, initial_state=init0, backend=backend
    )
    assert od0.shape == (1, 2, 0, 16) and torch.equal(sd0, init0)
    (od0.sum() + sd0.sum()).backward()
    assert init0.grad is not None and torch.allclose(init0.grad, torch.ones_like(init0))

    h1 = torch.randn(4, 1, device=device_str, dtype=torch.float32, requires_grad=True)
    o_h1 = fused_f2_so2_retract_fp32(h1, backend=backend)
    assert torch.equal(o_h1, h1)
    o_h1.sum().backward()
    assert h1.grad is not None and torch.allclose(h1.grad, torch.ones_like(h1))

    # 2. Negative fm8_id sentinels (-1, -2, -128) match FP64 oracle cleanly
    torch.manual_seed(942)
    qn = torch.randn(1, 2, 33, 32, device=device_str, dtype=torch.float32, requires_grad=True)
    kn = torch.randn_like(qn, requires_grad=True)
    vn = torch.randn_like(qn, requires_grad=True)
    fm8_neg = torch.tensor(
        [[-1] * 11 + [-2] * 11 + [-128] * 11], device=device_str, dtype=torch.int8
    )
    on = fused_fm8_csssa_fp32(qn, kn, vn, fm8_neg, backend=backend)
    on.sum().backward()
    qnr = qn.detach().double().requires_grad_(True)
    knr = kn.detach().double().requires_grad_(True)
    vnr = vn.detach().double().requires_grad_(True)
    onr = fm8_csssa_fp64_reference(qnr, knr, vnr, fm8_neg)
    onr.sum().backward()
    _assert_close_fp64_oracle(on, onr, rtol=1e-5, atol=1e-5, label="neg_fm8.out")
    _assert_close_fp64_oracle(qn.grad, qnr.grad, rtol=1e-5, atol=1e-5, label="neg_fm8.dq")

    # 3. 0-D scalar target_sum & gross_cap tensors broadcast cleanly with exact grad sum
    z3 = (torch.randn(4, 16, device=device_str, dtype=torch.float32) * 0.3).requires_grad_(True)
    lo3 = torch.full_like(z3, -0.2)
    hi3 = torch.full_like(z3, 0.2)
    tgt_s = torch.tensor(0.0, device=device_str, dtype=torch.float32, requires_grad=True)
    gcap_s = torch.tensor(1.0, device=device_str, dtype=torch.float32, requires_grad=True)
    w3 = fused_box_neutral_kkt_proj_fp32(
        z3, lo3, hi3, target_sum=tgt_s, gross_cap=gcap_s, backend=backend
    )
    g3 = torch.randn_like(w3)
    w3.backward(g3)
    z3r = z3.detach().double().requires_grad_(True)
    tgtr = torch.zeros(4, device=device_str, dtype=torch.float64, requires_grad=True)
    gcapr = torch.ones(4, device=device_str, dtype=torch.float64, requires_grad=True)
    w3r = project_box_neutral_gross_exact(
        z3r, lo3.double(), hi3.double(), target_sum=tgtr, gross_cap=gcapr
    )
    w3r.backward(g3.double())
    _assert_close_fp64_oracle(w3, w3r, rtol=1e-5, atol=1e-5, label="kkt_0d.w")
    assert tgt_s.grad is not None and gcap_s.grad is not None
    assert abs(float(tgt_s.grad.item()) - float(tgtr.grad.sum().item())) < 1e-4
    assert abs(float(gcap_s.grad.item()) - float(gcapr.grad.sum().item())) < 1e-4

    # 4. Large fallback paths: N=4213 (>4096) KKT and D_k=80 (>64) DeltaNet
    zbig = (torch.randn(2, 4213, device=device_str, dtype=torch.float32) * 0.01).requires_grad_(
        True
    )
    lobig = torch.full_like(zbig, -0.005)
    hibig = torch.full_like(zbig, 0.005)
    wbig = fused_box_neutral_kkt_proj_fp32(zbig, lobig, hibig, gross_cap=1.0, backend=backend)
    assert float(wbig.sum(dim=-1).abs().max().item()) < 1e-5
    assert float(wbig.abs().sum(dim=-1).max().item()) <= 1.0 + 1e-5
    wbig.sum().backward()
    assert zbig.grad is not None and bool(torch.isfinite(zbig.grad).all().item())

    q80 = (torch.randn(1, 2, 16, 80, device=device_str, dtype=torch.float32) * 0.1).requires_grad_(
        True
    )
    k80 = (torch.randn(1, 2, 16, 80, device=device_str, dtype=torch.float32) * 0.1).requires_grad_(
        True
    )
    v80 = (torch.randn(1, 2, 16, 80, device=device_str, dtype=torch.float32) * 0.1).requires_grad_(
        True
    )
    a80 = torch.full((1, 2, 16), 0.9, device=device_str, dtype=torch.float32, requires_grad=True)
    b80 = torch.full((1, 2, 16), 0.2, device=device_str, dtype=torch.float32, requires_grad=True)
    o80, _ = fused_gated_deltanet_yaad_fp32(q80, k80, v80, a80, b80, backend=backend)
    o80.sum().backward()
    assert q80.grad is not None and bool(torch.isfinite(q80.grad).all().item())
    assert a80.grad is not None and bool(torch.isfinite(a80.grad).all().item())

    # 5. D=128 SMEM-pruned Blackwell T-SSA (verifies <= 96 KiB/CTA pruning live)
    q128 = torch.randn(1, 2, 131, 128, device=device_str, dtype=torch.float32, requires_grad=True)
    k128 = torch.randn_like(q128, requires_grad=True)
    v128 = torch.randn_like(q128, requires_grad=True)
    o128 = fused_causal_tssa_fp32(q128, k128, v128, backend=backend)
    g128 = torch.randn_like(o128)
    o128.backward(g128)
    q128r = q128.detach().double().requires_grad_(True)
    k128r = k128.detach().double().requires_grad_(True)
    v128r = v128.detach().double().requires_grad_(True)
    o128r = causal_tssa_fp64_reference(q128r, k128r, v128r)
    o128r.backward(g128.double())
    _assert_close_fp64_oracle(o128, o128r, rtol=1e-5, atol=1e-5, label="tssa_d128.out")
    _assert_close_fp64_oracle(q128.grad, q128r.grad, rtol=1e-5, atol=1e-5, label="tssa_d128.dq")
    _assert_close_fp64_oracle(k128.grad, k128r.grad, rtol=1e-5, atol=1e-5, label="tssa_d128.dk")
    _assert_close_fp64_oracle(v128.grad, v128r.grad, rtol=1e-5, atol=1e-5, label="tssa_d128.dv")


# ---------------------------------------------------------------------------
# 9. Pass-2 Audit Regression Suite (P0-1..P0-4, P1-1..P1-5, P2-1, TF32 Mantissa)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_reg_p0_1_fz0_clamp_at_zero_backward(device_str: str, backend: str) -> None:
    """P0-1: When raw FZ0 < 0 is clamped to 0, d(FZ0)/d(q, p, rec) MUST be gated to 0."""
    cases = [
        # Default fz0_l_min=-10.0 (previously leaked dp ~= 436.65 instead of ~0.28287!)
        (
            torch.linspace(2.47, 2.65, 19, dtype=torch.float32).unsqueeze(0),
            torch.tensor([0.002], dtype=torch.float32),
            torch.tensor([0.0], dtype=torch.float32),
            torch.tensor([12.0], dtype=torch.float32),
            -10.0,
        ),
        # fz0_l_min=0.0 clamped regime
        (
            torch.linspace(0.2, 0.8, 19, dtype=torch.float32).unsqueeze(0),
            torch.tensor([0.02], dtype=torch.float32),
            torch.tensor([0.0], dtype=torch.float32),
            torch.tensor([0.9], dtype=torch.float32),
            0.0,
        ),
    ]
    for idx, (q0, p0, r0, y0, l_min) in enumerate(cases):
        q = q0.to(device_str).clone().requires_grad_(True)
        p = p0.to(device_str).clone().requires_grad_(True)
        r = r0.to(device_str).clone().requires_grad_(True)
        y = y0.to(device_str)
        loss = fused_crps_mix_fz0_loss_fp32(
            q, p, r, y, fz0_weight=1.0, fz0_l_min=l_min, backend=backend
        )
        loss.backward()

        q64 = q0.to(device_str, dtype=torch.float64).clone().requires_grad_(True)
        p64 = p0.to(device_str, dtype=torch.float64).clone().requires_grad_(True)
        r64 = r0.to(device_str, dtype=torch.float64).clone().requires_grad_(True)
        ref = crps_mix_fz0_fp64_reference(
            q64, p64, r64, y.double(), fz0_weight=1.0, fz0_l_min=l_min
        )
        ref.backward()

        _assert_close_fp64_oracle(loss, ref, rtol=1e-5, atol=1e-5, label=f"p0_1[{idx}].loss")
        _assert_close_fp64_oracle(q.grad, q64.grad, rtol=1e-5, atol=1e-5, label=f"p0_1[{idx}].dq")
        _assert_close_fp64_oracle(p.grad, p64.grad, rtol=1e-5, atol=1e-5, label=f"p0_1[{idx}].dp")
        _assert_close_fp64_oracle(r.grad, r64.grad, rtol=1e-5, atol=1e-5, label=f"p0_1[{idx}].dr")
        if idx == 0:
            # Confirm pure CRPS derivative (~0.283), NOT unclamped ~436.65 explosion
            assert abs(float(p.grad.item())) < 2.0

        # Central finite-difference verification on p_ruin
        eps = 1e-4
        lp = fused_crps_mix_fz0_loss_fp32(
            q.detach(),
            p.detach() + eps,
            r.detach(),
            y,
            fz0_weight=1.0,
            fz0_l_min=l_min,
            backend=backend,
        )
        lm = fused_crps_mix_fz0_loss_fp32(
            q.detach(),
            p.detach() - eps,
            r.detach(),
            y,
            fz0_weight=1.0,
            fz0_l_min=l_min,
            backend=backend,
        )
        fd_dp = float((lp.double() - lm.double()).item()) / (2.0 * eps)
        assert abs(float(p.grad.item()) - fd_dp) < 5e-3

    # Mixed batch: row 0 clamped (fz0_raw < 0) + row 1 active (fz0_raw > 0)
    qm = (
        torch.cat(
            [
                torch.linspace(2.47, 2.65, 19, dtype=torch.float32).unsqueeze(0),
                torch.linspace(-0.2, 0.2, 19, dtype=torch.float32).unsqueeze(0),
            ],
            dim=0,
        )
        .to(device_str)
        .requires_grad_(True)
    )
    pm = torch.tensor([0.002, 0.08], device=device_str, dtype=torch.float32, requires_grad=True)
    rm = torch.tensor([0.0, 1e-4], device=device_str, dtype=torch.float32, requires_grad=True)
    ym = torch.tensor([12.0, -0.35], device=device_str, dtype=torch.float32)
    lmix = fused_crps_mix_fz0_loss_fp32(qm, pm, rm, ym, fz0_weight=1.0, backend=backend)
    lmix.backward()
    qmr = qm.detach().double().requires_grad_(True)
    pmr = pm.detach().double().requires_grad_(True)
    rmr = rm.detach().double().requires_grad_(True)
    rmix = crps_mix_fz0_fp64_reference(qmr, pmr, rmr, ym.double(), fz0_weight=1.0)
    rmix.backward()
    _assert_close_fp64_oracle(qm.grad, qmr.grad, rtol=1e-5, atol=1e-5, label="p0_1.mix.dq")
    _assert_close_fp64_oracle(pm.grad, pmr.grad, rtol=1e-5, atol=1e-5, label="p0_1.mix.dp")
    _assert_close_fp64_oracle(rm.grad, rmr.grad, rtol=1e-5, atol=1e-5, label="p0_1.mix.dr")


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_reg_p0_2_zero_times_nan_isolation_fwd_bwd(device_str: str, backend: str) -> None:
    """P0-2: Zero 0*NaN bleed across FM-8 markets & T-SSA future bars in fwd and bwd."""
    torch.manual_seed(2272)
    n_a, head_dim = 40, 32
    fm8 = torch.tensor([[i % 2 for i in range(n_a)]], device=device_str, dtype=torch.int8)
    us = fm8[0] == 0
    eu = fm8[0] == 1

    # (a) CS-SSA default check_finite=True, grad_out[EU] = NaN -> US grads exact & finite
    q0 = torch.randn(1, 2, n_a, head_dim, device=device_str, dtype=torch.float32)
    k0 = torch.randn_like(q0)
    v0 = torch.randn_like(q0)
    g_zero = torch.randn_like(q0)
    g_zero[:, :, eu, :] = 0.0
    g_nan = g_zero.clone()
    g_nan[:, :, eu, :] = float("nan")

    qa, ka, va = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    qb, kb, vb = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    oa = fused_fm8_csssa_fp32(qa, ka, va, fm8, backend=backend, check_finite=True)
    ob = fused_fm8_csssa_fp32(qb, kb, vb, fm8, backend=backend, check_finite=True)
    oa.backward(g_zero)
    ob.backward(g_nan)
    for ga, gb in ((qa.grad, qb.grad), (ka.grad, kb.grad), (va.grad, vb.grad)):
        assert bool(torch.isfinite(gb[:, :, us, :]).all().item())
        assert float((ga[:, :, us, :] - gb[:, :, us, :]).abs().max().item()) == 0.0
    assert bool(torch.isnan(vb.grad[:, :, eu, :]).any().item())  # non-vacuous

    # (a2) CS-SSA return_lse=True, grad_lse[EU] = NaN -> US grads exact & finite
    gl_zero = torch.randn(1, 2, n_a, device=device_str, dtype=torch.float32)
    gl_zero[:, :, eu] = 0.0
    gl_nan = gl_zero.clone()
    gl_nan[:, :, eu] = float("nan")
    qc, kc, vc = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    qd, kd, vd = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    oc, lc = fused_fm8_csssa_fp32(qc, kc, vc, fm8, backend=backend, return_lse=True)
    od, ld = fused_fm8_csssa_fp32(qd, kd, vd, fm8, backend=backend, return_lse=True)
    torch.autograd.backward([oc, lc], [g_zero, gl_zero])
    torch.autograd.backward([od, ld], [g_zero, gl_nan])
    for gc, gd in ((qc.grad, qd.grad), (kc.grad, kd.grad), (vc.grad, vd.grad)):
        assert bool(torch.isfinite(gd[:, :, us, :]).all().item())
        assert float((gc[:, :, us, :] - gd[:, :, us, :]).abs().max().item()) == 0.0
    assert bool(torch.isnan(qd.grad[:, :, eu, :]).any().item())

    # (b) CS-SSA check_finite=False, q/k/v[EU] = NaN (same tile!) -> US fwd+bwd exact
    q_eu_nan, k_eu_nan, v_eu_nan = q0.clone(), k0.clone(), v0.clone()
    q_eu_nan[:, :, eu, :] = float("nan")
    k_eu_nan[:, :, eu, :] = float("nan")
    v_eu_nan[:, :, eu, :] = float("nan")
    qe, ke, ve = (t.requires_grad_(True) for t in (q_eu_nan, k_eu_nan, v_eu_nan))
    oe = fused_fm8_csssa_fp32(qe, ke, ve, fm8, backend=backend, check_finite=False)
    assert bool(torch.isfinite(oe[:, :, us, :]).all().item())
    assert float((oa[:, :, us, :] - oe[:, :, us, :]).abs().max().item()) == 0.0
    oe.backward(g_zero)
    for ga, ge in ((qa.grad, qe.grad), (ka.grad, ke.grad), (va.grad, ve.grad)):
        assert bool(torch.isfinite(ge[:, :, us, :]).all().item())
        assert float((ga[:, :, us, :] - ge[:, :, us, :]).abs().max().item()) == 0.0

    # (c) T-SSA check_finite=False, same-tile future q/k/v[t > 10] = NaN -> prefix fwd+bwd exact
    t_cut = 10
    gp = torch.randn_like(q0)
    gp[:, :, t_cut + 1 :, :] = 0.0
    q1, k1, v1 = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    qf, kf, vf = q0.clone(), k0.clone(), v0.clone()
    qf[:, :, t_cut + 1 :, :] = float("nan")
    kf[:, :, t_cut + 1 :, :] = float("nan")
    vf[:, :, t_cut + 1 :, :] = float("nan")
    qf.requires_grad_(True)
    kf.requires_grad_(True)
    vf.requires_grad_(True)
    o1 = fused_causal_tssa_fp32(q1, k1, v1, backend=backend, check_finite=False)
    of = fused_causal_tssa_fp32(qf, kf, vf, backend=backend, check_finite=False)
    assert bool(torch.isfinite(of[:, :, : t_cut + 1, :]).all().item())
    assert float((o1[:, :, : t_cut + 1, :] - of[:, :, : t_cut + 1, :]).abs().max().item()) == 0.0
    o1.backward(gp)
    of.backward(gp)
    for g1, gf in ((q1.grad, qf.grad), (k1.grad, kf.grad), (v1.grad, vf.grad)):
        assert bool(torch.isfinite(gf[:, :, : t_cut + 1, :]).all().item())
        assert (
            float((g1[:, :, : t_cut + 1, :] - gf[:, :, : t_cut + 1, :]).abs().max().item()) == 0.0
        )

    # (d) T-SSA default check_finite=True, grad_out[t > 10] = NaN -> prefix dq exact & finite
    gp_nan = gp.clone()
    gp_nan[:, :, t_cut + 1 :, :] = float("nan")
    q2, k2, v2 = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    o2 = fused_causal_tssa_fp32(q2, k2, v2, backend=backend, check_finite=True)
    o2.backward(gp_nan)
    assert bool(torch.isfinite(q2.grad[:, :, : t_cut + 1, :]).all().item())
    assert (
        float((q1.grad[:, :, : t_cut + 1, :] - q2.grad[:, :, : t_cut + 1, :]).abs().max().item())
        == 0.0
    )
    assert bool(torch.isnan(v2.grad[:, :, : t_cut + 1, :]).any().item())  # non-vacuous


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_reg_p0_3_kkt_zero_gross_cap_and_tiny_scale_1e14(device_str: str, backend: str) -> None:
    """P0-3: Scale-relative KKT tolerances stay exact at gross_cap=0 and 1e-14 box scale."""
    # Case 1: gross_cap = 0.0 with 1e-14 signal -> exact zero primal & zero gradient
    z0 = torch.tensor(
        [[1e-14, -1e-14, 2e-14, -2e-14]],
        device=device_str,
        dtype=torch.float32,
        requires_grad=True,
    )
    lo0 = torch.full_like(z0, -0.5)
    hi0 = torch.full_like(z0, 0.5)
    w0 = fused_box_neutral_kkt_proj_fp32(
        z0, lo0, hi0, market_neutral=True, target_sum=0.0, gross_cap=0.0, backend=backend
    )
    assert float(w0.abs().max().item()) == 0.0
    assert float(w0.abs().sum().item()) == 0.0
    w0.backward(torch.tensor([[1.0, -2.0, 3.0, -4.0]], device=device_str, dtype=torch.float32))
    assert float(z0.grad.abs().max().item()) == 0.0

    # Case 2: 1e-14 scale primal on exact audit vector + interior vector for unique KKT Jacobian
    sc_f32 = float(torch.tensor(1e-14, dtype=torch.float32).item())
    z_kink = (
        torch.tensor([[0.8, -0.2, 0.4, -0.1, 0.5, -0.3]], device=device_str, dtype=torch.float32)
        * sc_f32
    )
    lo_k = torch.full_like(z_kink, -0.5 * sc_f32)
    hi_k = torch.full_like(z_kink, 0.5 * sc_f32)
    wk = fused_box_neutral_kkt_proj_fp32(
        z_kink, lo_k, hi_k, market_neutral=True, target_sum=0.0, gross_cap=sc_f32, backend=backend
    )
    wkr = project_box_neutral_gross_exact(
        z_kink.double(),
        lo_k.double(),
        hi_k.double(),
        market_neutral=True,
        target_sum=0.0,
        gross_cap=sc_f32,
    )
    _assert_close_fp64_oracle(wk / sc_f32, wkr / sc_f32, rtol=1e-5, atol=1e-5, label="p0_3.wk")

    # Strictly interior active set at 1e-14 scale (away from w_2 == 0 subdifferential kink)
    z1 = (
        torch.tensor(
            [[0.85, -0.22, 0.51, -0.11, 0.59, -0.34]], device=device_str, dtype=torch.float32
        )
        * sc_f32
    ).requires_grad_(True)
    lo1 = torch.full_like(z1, -0.5 * sc_f32).requires_grad_(True)
    hi1 = torch.full_like(z1, 0.5 * sc_f32).requires_grad_(True)
    g1 = torch.tensor([[0.7, -1.1, 0.3, 0.9, -0.4, 0.2]], device=device_str, dtype=torch.float32)
    w1 = fused_box_neutral_kkt_proj_fp32(
        z1, lo1, hi1, market_neutral=True, target_sum=0.0, gross_cap=sc_f32, backend=backend
    )
    w1.backward(g1)

    z1r = z1.detach().double().requires_grad_(True)
    lo1r = lo1.detach().double().requires_grad_(True)
    hi1r = hi1.detach().double().requires_grad_(True)
    w1r = project_box_neutral_gross_exact(
        z1r, lo1r, hi1r, market_neutral=True, target_sum=0.0, gross_cap=sc_f32
    )
    w1r.backward(g1.double())

    _assert_close_fp64_oracle(
        w1 / sc_f32, w1r / sc_f32, rtol=1e-5, atol=1e-5, label="p0_3.w_scaled"
    )
    _assert_close_fp64_oracle(z1.grad, z1r.grad, rtol=1e-5, atol=1e-5, label="p0_3.gz")
    _assert_close_fp64_oracle(lo1.grad, lo1r.grad, rtol=1e-5, atol=1e-5, label="p0_3.glo")
    _assert_close_fp64_oracle(hi1.grad, hi1r.grad, rtol=1e-5, atol=1e-5, label="p0_3.ghi")
    assert float(w1.double().abs().sum().item()) <= sc_f32 * (1.0 + 1e-6)
    assert float(w1.double().sum().abs().item()) <= sc_f32 * 1e-6


def test_reg_p0_4_backward_runtime_guards_cpu_and_large_cuda_fallbacks() -> None:
    """P0-4: Every CPU fallback and large-shape CUDA fallback enforces #1934 inside backward()."""

    def _build_cpu_outputs() -> list[tuple[str, Tensor]]:
        q = torch.randn(1, 2, 6, 8, dtype=torch.float32, requires_grad=True)
        k = torch.randn_like(q, requires_grad=True)
        v = torch.randn_like(q, requires_grad=True)
        fm8 = torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.int8)
        o_tssa, l_tssa = fused_causal_tssa_fp32(q, k, v, backend="cpu", return_lse=True)
        o_csssa, l_csssa = fused_fm8_csssa_fp32(q, k, v, fm8, backend="cpu", return_lse=True)
        qc = _make_monotonic_19q((4,), device="cpu", seed=7).requires_grad_(True)
        pc = torch.full((4,), 0.05, dtype=torch.float32, requires_grad=True)
        rc = torch.full((4,), 1e-4, dtype=torch.float32, requires_grad=True)
        yc = torch.zeros(4, dtype=torch.float32)
        o_crps = fused_crps_mix_fz0_loss_fp32(qc, pc, rc, yc, fz0_weight=0.35, backend="cpu")
        zk = torch.randn(2, 6, dtype=torch.float32, requires_grad=True)
        o_kkt = fused_box_neutral_kkt_proj_fp32(
            zk, torch.full_like(zk, -0.5), torch.full_like(zk, 0.5), backend="cpu"
        )
        a = torch.full((1, 2, 6), 0.9, dtype=torch.float32, requires_grad=True)
        b = torch.full((1, 2, 6), 0.2, dtype=torch.float32, requires_grad=True)
        o_dn, s_dn = fused_gated_deltanet_yaad_fp32(q, k, v, a, b, backend="cpu")
        h = torch.randn(3, 5, dtype=torch.float32, requires_grad=True)
        d = torch.randn(3, 5, dtype=torch.float32, requires_grad=True)
        o_so2 = fused_f2_so2_retract_fp32(h, d, backend="cpu")
        return [
            ("tssa.out", o_tssa.sum()),
            ("tssa.lse", l_tssa.sum()),
            ("csssa.out", o_csssa.sum()),
            ("csssa.lse", l_csssa.sum()),
            ("crps", o_crps),
            ("kkt", o_kkt.sum()),
            ("deltanet.out", o_dn.sum()),
            ("deltanet.state", s_dn.sum()),
            ("so2", o_so2.sum()),
        ]

    # CPU backward attacks: autocast(bf16), matmul_precision="medium", default_dtype=float16
    for attack in ("autocast_cpu_bf16", "matmul_medium", "default_fp16"):
        for label, scalar in _build_cpu_outputs():
            try:
                if attack == "autocast_cpu_bf16":
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        with pytest.raises(RuntimeError, match="#1934"):
                            scalar.backward()
                elif attack == "matmul_medium":
                    torch.set_float32_matmul_precision("medium")
                    with pytest.raises(RuntimeError, match="#1934"):
                        scalar.backward()
                else:
                    torch.set_default_dtype(torch.float16)
                    with pytest.raises(RuntimeError, match="#1934"):
                        scalar.backward()
            finally:
                torch.set_default_dtype(torch.float32)
                enforce_strict_ieee_fp32()
            assert label  # keep label used for pytest tracebacks

    if HAS_CUDA_TRITON:
        # Large-shape CUDA fallbacks: K4-KKT (N=4097 > 4096) & K5-DELTANET (D=80 > 64)
        for cuda_attack in ("autocast_cuda_bf16", "matmul_tf32", "cudnn_tf32"):
            zb = (torch.randn(1, 4097, device="cuda", dtype=torch.float32) * 0.01).requires_grad_(
                True
            )
            wb = fused_box_neutral_kkt_proj_fp32(
                zb,
                torch.full_like(zb, -0.01),
                torch.full_like(zb, 0.01),
                gross_cap=1.0,
                backend="triton",
            )
            q80 = (
                torch.randn(1, 1, 4, 80, device="cuda", dtype=torch.float32) * 0.1
            ).requires_grad_(True)
            k80 = torch.randn_like(q80, requires_grad=True)
            v80 = torch.randn_like(q80, requires_grad=True)
            a80 = torch.full((1, 1, 4), 0.9, device="cuda", dtype=torch.float32, requires_grad=True)
            b80 = torch.full((1, 1, 4), 0.2, device="cuda", dtype=torch.float32, requires_grad=True)
            o80, _ = fused_gated_deltanet_yaad_fp32(q80, k80, v80, a80, b80, backend="triton")
            for scalar in (wb.sum(), o80.sum()):
                try:
                    if cuda_attack == "autocast_cuda_bf16":
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            with pytest.raises(RuntimeError, match="#1934"):
                                scalar.backward()
                    elif cuda_attack == "matmul_tf32":
                        torch.backends.cuda.matmul.allow_tf32 = True
                        with pytest.raises(RuntimeError, match="#1934"):
                            scalar.backward()
                    else:
                        torch.backends.cudnn.allow_tf32 = True
                        with pytest.raises(RuntimeError, match="#1934"):
                            scalar.backward()
                finally:
                    enforce_strict_ieee_fp32()

        # Direct autograd.Function.backward() call rejects sub-FP32 grad_out & grad_lse fail-closed
        q_s = torch.ones(1, 1, 4, 16, device="cuda", dtype=torch.float32)
        l_s = torch.zeros(1, 1, 4, device="cuda", dtype=torch.float32)
        m_s = torch.ones(1, 4, device="cuda", dtype=torch.int8)

        class _MinimalCtx:
            saved_tensors: tuple[Tensor, ...] = (q_s, q_s, q_s, q_s, l_s, m_s)

        for bad_dt in (torch.bfloat16, torch.float16):
            bad_grad = torch.ones(1, 1, 4, 16, device="cuda", dtype=bad_dt)
            with pytest.raises(TypeError, match="#1934"):
                _FusedCausalTSSAFn.backward(_MinimalCtx(), bad_grad, None)
            bad_glse = torch.ones(1, 1, 4, device="cuda", dtype=bad_dt)
            with pytest.raises(TypeError, match="#1934"):
                _FusedCausalTSSAFn.backward(_MinimalCtx(), q_s, bad_glse)


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@pytest.mark.parametrize("fz0_weight", [0.0, 0.35])
def test_reg_p1_1_crps_masked_nan_in_all_inputs(
    device_str: str, backend: str, fz0_weight: float
) -> None:
    """P1-1: NaN in mask_valid=False rows of q, p, rec, or y MUST NOT leak into grads."""
    mask = torch.tensor([True, True, True, False], device=device_str, dtype=torch.bool)
    q_clean = _make_monotonic_19q((4,), device=device_str, seed=111)
    p_clean = torch.tensor([0.04, 0.08, 0.02, 0.0], device=device_str, dtype=torch.float32)
    r_clean = torch.tensor([1e-4, 2e-4, 0.0, 0.0], device=device_str, dtype=torch.float32)
    y_clean = torch.tensor([-0.05, 0.03, -0.12, 0.0], device=device_str, dtype=torch.float32)

    qb = q_clean.clone().requires_grad_(True)
    pb = p_clean.clone().requires_grad_(True)
    rb = r_clean.clone().requires_grad_(True)
    lb = fused_crps_mix_fz0_loss_fp32(
        qb, pb, rb, y_clean, mask_valid=mask, fz0_weight=fz0_weight, backend=backend
    )
    lb.backward()

    for field in ("q", "p", "rec", "y"):
        q = q_clean.clone()
        p = p_clean.clone()
        r = r_clean.clone()
        y = y_clean.clone()
        if field == "q":
            q[3, 5] = float("nan")
        elif field == "p":
            p[3] = float("nan")
        elif field == "rec":
            r[3] = float("nan")
        else:
            y[3] = float("nan")
        q.requires_grad_(True)
        p.requires_grad_(True)
        r.requires_grad_(True)
        loss = fused_crps_mix_fz0_loss_fp32(
            q, p, r, y, mask_valid=mask, fz0_weight=fz0_weight, backend=backend, check_finite=True
        )
        loss.backward()
        assert bool(torch.isfinite(loss).all().item()), f"field={field} loss non-finite"
        for name, ga, gb in (
            ("dq", q.grad, qb.grad),
            ("dp", p.grad, pb.grad),
            ("dr", r.grad, rb.grad),
        ):
            assert bool(torch.isfinite(ga).all().item()), f"field={field} {name} non-finite"
            assert float(ga[3].abs().max().item()) == 0.0, f"field={field} {name}[3] != 0"
            assert float((ga - gb).abs().max().item()) == 0.0

    # reduction="none" with NaN upstream grad on masked row
    qn = q_clean.clone().requires_grad_(True)
    pn = p_clean.clone().requires_grad_(True)
    rn = r_clean.clone().requires_grad_(True)
    elem = fused_crps_mix_fz0_loss_fp32(
        qn,
        pn,
        rn,
        y_clean,
        mask_valid=mask,
        fz0_weight=fz0_weight,
        reduction="none",
        backend=backend,
    )
    g_elem = torch.tensor([1.0, 0.5, 2.0, float("nan")], device=device_str, dtype=torch.float32)
    elem.backward(g_elem)
    assert bool(torch.isfinite(qn.grad).all().item())
    assert bool(torch.isfinite(pn.grad).all().item())
    assert bool(torch.isfinite(rn.grad).all().item())
    assert float(qn.grad[3].abs().max().item()) == 0.0


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_reg_p1_2_ssa_return_lse_analytical_backward(device_str: str, backend: str) -> None:
    """P1-2: return_lse=True backpropagates exact non-zero grad_lse on BOTH GPU Triton and CPU."""
    torch.manual_seed(1212)
    q0 = torch.randn(2, 4, 29, 32, device=device_str, dtype=torch.float32)
    k0_gqa = torch.randn(2, 2, 29, 32, device=device_str, dtype=torch.float32)
    v0_gqa = torch.randn_like(k0_gqa)
    k0_mha = torch.randn_like(q0)
    v0_mha = torch.randn_like(q0)
    fm8 = torch.randint(0, 3, (2, 29), device=device_str, dtype=torch.int8)
    g_o = torch.randn_like(q0)
    g_l = torch.randn(2, 4, 29, device=device_str, dtype=torch.float32)

    for kind in ("tssa", "csssa"):
        k0_use, v0_use = (k0_gqa, v0_gqa) if kind == "tssa" else (k0_mha, v0_mha)
        # Pure lse.sum().backward()
        q, k, v = (t.clone().requires_grad_(True) for t in (q0, k0_use, v0_use))
        qr, kr, vr = (t.detach().double().requires_grad_(True) for t in (q0, k0_use, v0_use))
        if kind == "tssa":
            _, lse = fused_causal_tssa_fp32(q, k, v, softcap=30.0, backend=backend, return_lse=True)
            _, lser = causal_tssa_fp64_reference(qr, kr, vr, softcap=30.0, return_lse=True)
        else:
            _, lse = fused_fm8_csssa_fp32(
                q, k, v, fm8, softcap=30.0, backend=backend, return_lse=True
            )
            _, lser = fm8_csssa_fp64_reference(qr, kr, vr, fm8, softcap=30.0, return_lse=True)
        lse.sum().backward()
        lser.sum().backward()
        assert float(q.grad.abs().max().item()) > 1e-2  # strictly non-zero!
        _assert_close_fp64_oracle(q.grad, qr.grad, rtol=1e-5, atol=1e-5, label=f"{kind}.lse.dq")
        _assert_close_fp64_oracle(k.grad, kr.grad, rtol=1e-5, atol=1e-5, label=f"{kind}.lse.dk")
        assert float(v.grad.abs().max().item()) == 0.0

        # Joint (out, lse) backward
        qj, kj, vj = (t.clone().requires_grad_(True) for t in (q0, k0_use, v0_use))
        qjr, kjr, vjr = (t.detach().double().requires_grad_(True) for t in (q0, k0_use, v0_use))
        if kind == "tssa":
            oj, lj = fused_causal_tssa_fp32(
                qj, kj, vj, softcap=30.0, backend=backend, return_lse=True
            )
            ojr, ljr = causal_tssa_fp64_reference(qjr, kjr, vjr, softcap=30.0, return_lse=True)
        else:
            oj, lj = fused_fm8_csssa_fp32(
                qj, kj, vj, fm8, softcap=30.0, backend=backend, return_lse=True
            )
            ojr, ljr = fm8_csssa_fp64_reference(qjr, kjr, vjr, fm8, softcap=30.0, return_lse=True)
        torch.autograd.backward([oj, lj], [g_o, g_l])
        torch.autograd.backward([ojr, ljr], [g_o.double(), g_l.double()])
        _assert_close_fp64_oracle(qj.grad, qjr.grad, rtol=1e-5, atol=1e-5, label=f"{kind}.j.dq")
        _assert_close_fp64_oracle(kj.grad, kjr.grad, rtol=1e-5, atol=1e-5, label=f"{kind}.j.dk")
        _assert_close_fp64_oracle(vj.grad, vjr.grad, rtol=1e-5, atol=1e-5, label=f"{kind}.j.dv")


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_reg_p1_3_kkt_strict_feasibility_decoupled_from_check_finite(
    device_str: str, backend: str
) -> None:
    """P1-3: strict_feasibility=True enforces 1e-12 FP64 feasibility under check_finite=False."""
    z = torch.zeros(2, 4, device=device_str, dtype=torch.float32)
    with pytest.raises(ValueError, match="lo > hi"):
        fused_box_neutral_kkt_proj_fp32(
            z,
            torch.full_like(z, 0.2),
            torch.full_like(z, -0.2),
            strict_feasibility=True,
            check_finite=False,
            backend=backend,
        )
    for lo_v, hi_v in ((0.1, 0.5), (-0.5, -0.1), (1.25e-9, 0.5)):
        with pytest.raises(ValueError, match="INFEASIBLE"):
            fused_box_neutral_kkt_proj_fp32(
                z,
                torch.full_like(z, lo_v),
                torch.full_like(z, hi_v),
                market_neutral=True,
                target_sum=0.0,
                gross_cap=2.0,
                strict_feasibility=True,
                check_finite=False,
                backend=backend,
            )
    with pytest.raises(ValueError, match="gross_cap"):
        fused_box_neutral_kkt_proj_fp32(
            z,
            torch.full_like(z, -0.5),
            torch.full_like(z, 0.5),
            gross_cap=-1e-9,
            strict_feasibility=True,
            check_finite=False,
            backend=backend,
        )


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_reg_p1_4_deltanet_tensor_yaad_delta_nonpositive_rejected(
    device_str: str, backend: str
) -> None:
    """P1-4: Tensor yaad_delta <= 0 fails closed even under check_finite=False."""
    q = torch.zeros(1, 2, 8, 16, device=device_str, dtype=torch.float32)
    a = torch.full((1, 2, 8), 0.9, device=device_str, dtype=torch.float32)
    b = torch.full((1, 2, 8), 0.2, device=device_str, dtype=torch.float32)
    for bad in (0.0, -1.0):
        yd = torch.full((1, 2, 8), 1.0, device=device_str, dtype=torch.float32)
        yd[0, 1, 3] = bad
        with pytest.raises(ValueError, match="strictly positive"):
            fused_gated_deltanet_yaad_fp32(
                q, q, q, a, b, yaad_delta=yd, check_finite=False, backend=backend
            )


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@pytest.mark.parametrize("dim", [1, 7, 129])
@pytest.mark.parametrize("preserve_radius", [True, False])
def test_reg_p1_5_f2_so2_odd_dim_full_parity_vs_tier_b(
    device_str: str, backend: str, dim: int, preserve_radius: bool
) -> None:
    """P1-5: Odd trailing scalar computes h[...,-1] + delta[...,-1] with exact grad == 1."""
    torch.manual_seed(1500 + dim)
    h = torch.randn(5, dim, device=device_str, dtype=torch.float32, requires_grad=True)
    delta = (torch.randn(5, dim, device=device_str, dtype=torch.float32) * 0.4).requires_grad_(True)
    out = fused_f2_so2_retract_fp32(h, delta, preserve_radius=preserve_radius, backend=backend)
    out.sum().backward()

    h64 = h.detach().double().requires_grad_(True)
    d64 = delta.detach().double().requires_grad_(True)
    ref = f2_so2_retract_fp64_reference(h64, d64, preserve_radius=preserve_radius)
    ref.sum().backward()
    _assert_close_fp64_oracle(out, ref, rtol=1e-5, atol=1e-5, label=f"p1_5[{dim}].out")
    _assert_close_fp64_oracle(h.grad, h64.grad, rtol=1e-5, atol=1e-5, label=f"p1_5[{dim}].dh")
    _assert_close_fp64_oracle(delta.grad, d64.grad, rtol=1e-5, atol=1e-5, label=f"p1_5[{dim}].dd")
    assert torch.allclose(out[:, -1], h.detach()[:, -1] + delta.detach()[:, -1], atol=1e-6)
    assert torch.allclose(delta.grad[:, -1], torch.ones(5, device=device_str), atol=1e-6)

    if preserve_radius:
        ht = h.detach().clone().requires_grad_(True)
        dt = delta.detach().clone().requires_grad_(True)
        tb = pairwise_phase_sphere_retract_fp64(ht, dt)
        tb.sum().backward()
        _assert_close_fp64_oracle(out, tb.double(), rtol=1e-5, atol=1e-5, label=f"p1_5_tb[{dim}]")
        _assert_close_fp64_oracle(
            delta.grad, dt.grad.double(), rtol=1e-5, atol=1e-5, label=f"p1_5_tb_dd[{dim}]"
        )


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_reg_p2_1_ssa_large_negative_finite_logit(device_str: str, backend: str) -> None:
    """P2-1: Valid finite negative logits (-2e37 < -1e37) MUST NOT be treated as masked out."""
    q = torch.full((1, 1, 2, 16), 1e18, device=device_str, dtype=torch.float32)
    k = torch.full((1, 1, 2, 16), -5e18, device=device_str, dtype=torch.float32)
    v = torch.ones((1, 1, 2, 16), device=device_str, dtype=torch.float32)
    fm8 = torch.zeros((1, 2), device=device_str, dtype=torch.int8)

    o_t, l_t = fused_causal_tssa_fp32(q, k, v, softcap=0.0, backend=backend, return_lse=True)
    o_c, l_c = fused_fm8_csssa_fp32(q, k, v, fm8, softcap=0.0, backend=backend, return_lse=True)
    assert float((o_t - 1.0).abs().max().item()) <= 1e-6
    assert float((o_c - 1.0).abs().max().item()) <= 1e-6
    assert bool(torch.isfinite(l_t).all().item())
    assert bool(torch.isfinite(l_c).all().item())


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_reg_live_ieee_fp32_mantissa_beyond_tf32(device_str: str, backend: str) -> None:
    """Live proof that tl.dot uses full 23-bit IEEE FP32 mantissa (distinguishes 1 + 2^-18)."""
    eps_m = 2.0**-18  # Truncated identically to 0 under TF32 (10-bit mantissa)!
    q = torch.ones((1, 1, 2, 64), device=device_str, dtype=torch.float32)
    q[:, :, :, 1::2] = -1.0  # sum(q) == 0 -> Q @ K[0] == 0.0 exact!
    k = torch.ones((1, 1, 2, 64), device=device_str, dtype=torch.float32)
    k[:, :, 1, 0::2] = 1.0 + eps_m  # Q @ K[1] == 32 * 2^-18 == 2^-13 exact in IEEE FP32!
    v = torch.zeros((1, 1, 2, 64), device=device_str, dtype=torch.float32)
    v[:, :, 1, :] = 1.0 + eps_m
    # sm_scale = 1 / (temperature * sqrt(64)) = 4096.0 -> logit diff = 4096 * 2^-13 = 0.5 exact!
    temp = 1.0 / (4096.0 * math.sqrt(64.0))
    fm8 = torch.zeros((1, 2), device=device_str, dtype=torch.int8)

    o_t = fused_causal_tssa_fp32(q, k, v, temperature=temp, softcap=0.0, backend=backend)
    o_c = fused_fm8_csssa_fp32(q, k, v, fm8, temperature=temp, softcap=0.0, backend=backend)
    ref_t = causal_tssa_fp64_reference(q, k, v, temperature=temp, softcap=0.0)
    ref_c = fm8_csssa_fp64_reference(q, k, v, fm8, temperature=temp, softcap=0.0)

    _assert_close_fp64_oracle(o_t, ref_t, rtol=1e-5, atol=1e-5, label="ieee_mantissa.tssa")
    _assert_close_fp64_oracle(o_c, ref_c, rtol=1e-5, atol=1e-5, label="ieee_mantissa.csssa")
    # TF32 would yield 0.500000; true IEEE sigmoid(0.5) * (1 + 2^-18) ~= 0.622462!
    assert float(o_t[0, 0, 1, 0].item()) > 0.62
    assert float(o_c[0, 0, 0, 0].item()) > 0.62


# ---------------------------------------------------------------------------
# 10. Pass-3 Audit Regression Tests (NEW-P2-1, NEW-P2-2, #1934 fp32_precision)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_reg_new_p2_1_ssa_active_overflow_not_zeroed(device_str: str, backend: str) -> None:
    """NEW-P2-1: Active-pair dp/ds_raw +-Inf overflows must NOT be silently clamped to 0.0."""
    # (a) CS-SSA exact Pass-2 repro (finite inputs pass check_finite=True, out cancels to 0)
    q = (
        torch.tensor([1.0, -1.0] * 8, device=device_str, dtype=torch.float32)
        .view(1, 1, 1, 16)
        .repeat(1, 1, 2, 1)
        .requires_grad_(True)
    )
    k = torch.ones(1, 1, 2, 16, device=device_str, dtype=torch.float32)
    k[:, :, 1, :] = -1.0
    k.requires_grad_(True)
    v = torch.full((1, 1, 2, 16), 1e20, device=device_str, dtype=torch.float32)
    v[:, :, 1, :] = -1e20
    v.requires_grad_(True)
    do = torch.full((1, 1, 2, 16), 1e20, device=device_str, dtype=torch.float32)
    fm8 = torch.zeros((1, 2), device=device_str, dtype=torch.int8)
    out = fused_fm8_csssa_fp32(q, k, v, fm8, backend=backend, check_finite=True)
    assert float(out.abs().max().item()) == 0.0
    out.backward(do)
    assert not bool(torch.isfinite(q.grad).all().item())
    assert not bool(torch.isfinite(k.grad).all().item())

    # (b) Cross-market dp=+Inf on ~pair_valid MUST remain isolated with literal 0.000e+00 bleed
    torch.manual_seed(2343)
    q4_base = torch.randn(1, 1, 4, 16, device=device_str, dtype=torch.float32)
    k4_base = torch.randn_like(q4_base)
    v4_base = torch.randn_like(q4_base)
    do4_base = torch.randn_like(q4_base)
    do4_base[:, :, 2:, :] = 1e20  # makes cross-pair dp[EU, US] = +inf when v[US] = 1e20!
    v4_base[:, :, 2:, :] *= 1e-20  # keep active EU dp O(1) finite
    fm8_4 = torch.tensor([[0, 0, 1, 1]], device=device_str, dtype=torch.int8)

    qa, ka, va = (t.clone().requires_grad_(True) for t in (q4_base, k4_base, v4_base))
    fused_fm8_csssa_fp32(qa, ka, va, fm8_4, backend=backend, check_finite=True).backward(do4_base)

    v4_big = v4_base.clone()
    v4_big[:, :, 0, :] = 1e20
    v4_big[:, :, 1, :] = -1e20
    do4_big = do4_base.clone()
    do4_big[:, :, :2, :] = 1e20
    qb, kb, vb = (t.clone().requires_grad_(True) for t in (q4_base, k4_base, v4_big))
    fused_fm8_csssa_fp32(qb, kb, vb, fm8_4, backend=backend, check_finite=True).backward(do4_big)
    for ga, gb in ((qa.grad, qb.grad), (ka.grad, kb.grad), (va.grad, vb.grad)):
        assert bool(torch.isfinite(gb[:, :, 2:, :]).all().item())
        assert float((ga[:, :, 2:, :] - gb[:, :, 2:, :]).abs().max().item()) == 0.0

    # (c) T-SSA active dp overflow (q=[1,-1]*8 orthogonal to k=+-1, v=+-1e20, do=1e20)
    qt = q.detach().clone().requires_grad_(True)
    kt = torch.ones(1, 1, 2, 16, device=device_str, dtype=torch.float32)
    kt[:, :, 1, :] = -1.0
    kt.requires_grad_(True)
    vt = v.detach().clone().requires_grad_(True)
    ot = fused_causal_tssa_fp32(qt, kt, vt, backend=backend, check_finite=True)
    assert float(ot[:, :, 1, :].abs().max().item()) == 0.0
    ot.backward(do)
    assert not bool(torch.isfinite(qt.grad[:, :, 1, :]).all().item())
    assert not bool(torch.isfinite(kt.grad).all().item())

    # (d) Active ds_raw overflow when dp itself is finite (dp=2.4e38, glse=2.0e38 -> dp+glse=+inf)
    qd = (q.detach().clone() * 10.0).requires_grad_(True)
    kd = torch.full((1, 1, 2, 16), 10.0, device=device_str, dtype=torch.float32)
    kd[:, :, 1, :] = -10.0
    kd.requires_grad_(True)
    vd = torch.full((1, 1, 2, 16), 1.5e19, device=device_str, dtype=torch.float32)
    vd[:, :, 1, :] = -1.5e19
    vd.requires_grad_(True)
    dod = torch.full((1, 1, 2, 16), 1e18, device=device_str, dtype=torch.float32)
    gld = torch.full((1, 1, 2), 2.0e38, device=device_str, dtype=torch.float32)
    od, ld = fused_fm8_csssa_fp32(
        qd, kd, vd, fm8, softcap=0.0, backend=backend, return_lse=True, check_finite=True
    )
    torch.autograd.backward([od, ld], [dod, gld])
    assert not bool(torch.isfinite(qd.grad).all().item())
    assert not bool(torch.isfinite(kd.grad).all().item())

    # (e) Direct FP64 reference overflow at 1e160 (dp = +-1.6e321 = +-inf in float64)
    if backend == "cpu":
        q64 = (
            torch.tensor([1.0, -1.0] * 8, dtype=torch.float64)
            .view(1, 1, 1, 16)
            .repeat(1, 1, 2, 1)
            .requires_grad_(True)
        )
        k64 = torch.ones(1, 1, 2, 16, dtype=torch.float64)
        k64[:, :, 1, :] = -1.0
        k64.requires_grad_(True)
        v64 = torch.full((1, 1, 2, 16), 1e160, dtype=torch.float64)
        v64[:, :, 1, :] = -1e160
        v64.requires_grad_(True)
        do64 = torch.full((1, 1, 2, 16), 1e160, dtype=torch.float64)
        causal_tssa_fp64_reference(q64, k64, v64).backward(do64)
        assert not bool(torch.isfinite(q64.grad[:, :, 1, :]).all().item())
        assert not bool(torch.isfinite(k64.grad).all().item())

        q64c = q64.detach().clone().requires_grad_(True)
        k64c = k64.detach().clone().requires_grad_(True)
        v64c = v64.detach().clone().requires_grad_(True)
        fm8_cpu = torch.zeros((1, 2), dtype=torch.int8)
        fm8_csssa_fp64_reference(q64c, k64c, v64c, fm8_cpu).backward(do64)
        assert not bool(torch.isfinite(q64c.grad).all().item())
        assert not bool(torch.isfinite(k64c.grad).all().item())


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@pytest.mark.parametrize("shape", [(1, 2, 0, 16), (0, 2, 4, 16), (1, 0, 4, 16)])
def test_reg_new_p2_2_empty_autograd_and_backward_guard_parity(
    device_str: str, backend: str, shape: tuple[int, int, int, int]
) -> None:
    """NEW-P2-2: Empty T=0/N=0/B=0/H=0 SSA lse & DeltaNet (init=None) match Triton autograd."""
    bsz, n_h, seq_len, dim = shape
    fm8 = torch.empty(bsz, seq_len, device=device_str, dtype=torch.int8)

    # 1. T-SSA & CS-SSA return_lse=True (requires_grad=True; T-SSA requires H_kv > 0 for GQA)
    for kind in ("tssa", "csssa"):
        kv_shape = (bsz, max(n_h, 2), seq_len, dim) if kind == "tssa" else shape
        q = torch.empty(shape, device=device_str, dtype=torch.float32, requires_grad=True)
        k = torch.zeros(kv_shape, device=device_str, dtype=torch.float32, requires_grad=True)
        v = torch.zeros(kv_shape, device=device_str, dtype=torch.float32, requires_grad=True)
        if kind == "tssa":
            out, lse = fused_causal_tssa_fp32(q, k, v, backend=backend, return_lse=True)
        else:
            out, lse = fused_fm8_csssa_fp32(q, k, v, fm8, backend=backend, return_lse=True)
        assert out.requires_grad and lse.requires_grad
        lse.sum().backward()
        assert q.grad is not None and q.grad.shape == shape
        assert k.grad is not None and k.grad.shape == kv_shape
        assert v.grad is not None and v.grad.shape == kv_shape

        # Detached inputs stay requires_grad=False (no spurious graph)
        qd = torch.empty(shape, device=device_str, dtype=torch.float32)
        kvd = torch.zeros(kv_shape, device=device_str, dtype=torch.float32)
        if kind == "tssa":
            od, ld = fused_causal_tssa_fp32(qd, kvd, kvd, backend=backend, return_lse=True)
        else:
            od, ld = fused_fm8_csssa_fp32(qd, kvd, kvd, fm8, backend=backend, return_lse=True)
        assert not od.requires_grad and not ld.requires_grad

    # 2. DeltaNet initial_state=None (scalar & tensor yaad_delta, incl. D=80 CUDA fallback)
    dims_to_test = [dim] + ([80] if (backend == "triton" and seq_len == 0) else [])
    for d_use in dims_to_test:
        sh = (bsz, n_h, seq_len, d_use)
        for mode in ("out", "state"):
            q = torch.empty(sh, device=device_str, dtype=torch.float32, requires_grad=True)
            k = torch.empty_like(q, requires_grad=True)
            v = torch.empty_like(q, requires_grad=True)
            a = torch.empty(
                (bsz, n_h, seq_len), device=device_str, dtype=torch.float32, requires_grad=True
            )
            b = torch.empty_like(a, requires_grad=True)
            yd = torch.empty_like(a, requires_grad=True)
            out_dn, st_dn = fused_gated_deltanet_yaad_fp32(
                q, k, v, a, b, initial_state=None, yaad_delta=yd, backend=backend
            )
            assert out_dn.requires_grad and st_dn.requires_grad
            (out_dn.sum() if mode == "out" else st_dn.sum()).backward()
            assert q.grad is not None and q.grad.shape == sh
            assert a.grad is not None and a.grad.shape == (bsz, n_h, seq_len)
            assert yd.grad is not None and yd.grad.shape == (bsz, n_h, seq_len)

    # 3. #1934 backward guard fires on empty lse & DeltaNet initial_state=None
    if seq_len == 0:
        qg = torch.empty(shape, device=device_str, dtype=torch.float32, requires_grad=True)
        kg = torch.empty_like(qg, requires_grad=True)
        vg = torch.empty_like(qg, requires_grad=True)
        ag = torch.empty((bsz, n_h, 0), device=device_str, dtype=torch.float32, requires_grad=True)
        bg = torch.empty_like(ag, requires_grad=True)
        _, lse_t = fused_causal_tssa_fp32(qg, kg, vg, backend=backend, return_lse=True)
        _, lse_c = fused_fm8_csssa_fp32(qg, kg, vg, fm8, backend=backend, return_lse=True)
        odn, sdn = fused_gated_deltanet_yaad_fp32(
            qg, kg, vg, ag, bg, initial_state=None, backend=backend
        )
        for scalar in (lse_t.sum(), lse_c.sum(), odn.sum(), sdn.sum()):
            try:
                torch.set_float32_matmul_precision("medium")
                with pytest.raises(RuntimeError, match="V15 #1934"):
                    scalar.backward()
            finally:
                enforce_strict_ieee_fp32()


def test_reg_1934_fp32_precision_knobs_and_enforce() -> None:
    """#1934: PyTorch 2.x fp32_precision knobs (mkldnn/cudnn/cuda.matmul) emit V15 #1934 error."""
    q = torch.randn(1, 1, 4, 16, dtype=torch.float32, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)

    knobs: list[tuple[str, Any, str]] = []
    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    if mkldnn_be is not None and hasattr(mkldnn_be, "fp32_precision"):
        knobs.append(("mkldnn", mkldnn_be, "bf16"))
    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None and hasattr(matmul_be, "fp32_precision"):
        knobs.append(("cuda.matmul", matmul_be, "tf32"))
    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None and hasattr(cudnn_be, "fp32_precision"):
        knobs.append(("cudnn", cudnn_be, "tf32"))
    cudnn_conv = getattr(cudnn_be, "conv", None) if cudnn_be is not None else None
    if cudnn_conv is not None and hasattr(cudnn_conv, "fp32_precision"):
        knobs.append(("cudnn.conv", cudnn_conv, "tf32"))

    assert len(knobs) >= 1
    for _label, obj, bad_val in knobs:
        out = fused_causal_tssa_fp32(q, k, v, backend="cpu")
        try:
            obj.fp32_precision = bad_val
            with pytest.raises(RuntimeError, match="V15 #1934"):
                assert_strict_ieee_fp32_runtime(torch.device("cpu"))
            with pytest.raises(RuntimeError, match="V15 #1934"):
                fused_causal_tssa_fp32(q, k, v, backend="cpu")
            with pytest.raises(RuntimeError, match="V15 #1934"):
                out.sum().backward()
        finally:
            enforce_strict_ieee_fp32()
        assert_strict_ieee_fp32_runtime(torch.device("cpu"))


# ---------------------------------------------------------------------------
# 11. Pass-4 Audit Regression Tests (NEW-P3-1, NEW-P3-2, NEW-P3-3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_reg_new_p3_1_softcap_zero_grad_row_s_raw_nan_no_bleed(
    device_str: str, backend: str
) -> None:
    """NEW-P3-1: Zero-grad rows with s_raw==NaN under softcap=30.0 must NOT poison dk or dq."""
    # (a) FP32 finite inputs with temp=1e46 -> sm_scale_f32 underflows to 0.0 -> (+inf)*0.0 = NaN
    q = torch.zeros(1, 1, 3, 16, device=device_str, dtype=torch.float32)
    k = torch.zeros(1, 1, 3, 16, device=device_str, dtype=torch.float32)
    q[0, 0, 2, 0] = 1e20
    k[0, 0, 0, 0] = 1e20
    v = torch.ones(1, 1, 3, 16, device=device_str, dtype=torch.float32)
    v[0, 0, 1, :] = 2.0
    fm8 = torch.zeros((1, 3), device=device_str, dtype=torch.int8)
    do = torch.zeros_like(q)
    do[:, :, :2, :] = 1.0  # row 2 has exact zero upstream grad (do[2]==0, glse[2]==0)!

    for kind in ("tssa", "csssa"):
        qt, kt, vt = (t.clone().requires_grad_(True) for t in (q, k, v))
        if kind == "tssa":
            out = fused_causal_tssa_fp32(
                qt, kt, vt, temperature=1e46, softcap=30.0, backend=backend, check_finite=True
            )
        else:
            out = fused_fm8_csssa_fp32(
                qt, kt, vt, fm8, temperature=1e46, softcap=30.0, backend=backend, check_finite=True
            )
        assert bool(torch.isfinite(out[:, :, :2, :]).all().item())
        out.backward(do)
        assert bool(torch.isfinite(kt.grad).all().item())
        assert bool(torch.isfinite(qt.grad).all().item())
        assert float(qt.grad[:, :, 2, :].abs().max().item()) == 0.0

    # (b) Exact FP64 default temp=1.0, softcap=30.0, D=256 repro (q@k[2,0] = +inf - inf = NaN)
    if backend == "cpu":
        dim = 256
        q64 = torch.zeros(1, 1, 3, dim, dtype=torch.float64)
        k64 = torch.zeros(1, 1, 3, dim, dtype=torch.float64)
        q64[0, 0, 1, dim - 1] = 1.0
        k64[0, 0, 1, dim - 1] = 0.5
        q64[0, 0, 2, : dim - 2] = 1e200
        k64[0, 0, 0, : (dim - 2) // 2] = 1e200
        k64[0, 0, 0, (dim - 2) // 2 : dim - 2] = -1e200
        v64 = torch.ones(1, 1, 3, dim, dtype=torch.float64)
        v64[0, 0, 1, :] = 2.0

        # Reference prefix T=2 without future bar 2
        qp, kp, vp = (t[:, :, :2, :].clone().requires_grad_(True) for t in (q64, k64, v64))
        causal_tssa_fp64_reference(qp, kp, vp, softcap=30.0).sum().backward()

        qf, kf, vf = (t.clone().requires_grad_(True) for t in (q64, k64, v64))
        of = causal_tssa_fp64_reference(qf, kf, vf, softcap=30.0)
        assert bool(torch.isfinite(of[:, :, :2, :]).all().item())
        of[:, :, :2, :].sum().backward()
        assert bool(torch.isfinite(kf.grad).all().item())
        assert bool(torch.isfinite(qf.grad).all().item())
        assert float(qf.grad[:, :, 2, :].abs().max().item()) == 0.0
        assert float((kf.grad[:, :, :2, :] - kp.grad).abs().max().item()) == 0.0

        qc, kc, vc = (t.clone().requires_grad_(True) for t in (q64, k64, v64))
        fm8_c = torch.zeros((1, 3), dtype=torch.int8)
        oc = fm8_csssa_fp64_reference(qc, kc, vc, fm8_c, softcap=30.0)
        oc[:, :, :2, :].sum().backward()
        assert bool(torch.isfinite(kc.grad).all().item())
        assert bool(torch.isfinite(qc.grad).all().item())
        assert float(qc.grad[:, :, 2, :].abs().max().item()) == 0.0


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
@pytest.mark.parametrize("shape", [(1, 2, 0, 16), (0, 2, 4, 16), (1, 0, 4, 16)])
def test_reg_new_p3_2_deltanet_empty_only_initial_state_requires_grad(
    device_str: str, backend: str, shape: tuple[int, int, int, int]
) -> None:
    """NEW-P3-2: Empty DeltaNet with ONLY initial_state.requires_grad=True keeps out grad-linked."""
    bsz, n_h, seq_len, dim = shape
    dims = [dim] + ([80] if (backend == "triton" and seq_len == 0) else [])
    for d_use in dims:
        q = torch.empty((bsz, n_h, seq_len, d_use), device=device_str, dtype=torch.float32)
        k = torch.empty_like(q)
        v = torch.empty_like(q)
        a = torch.empty((bsz, n_h, seq_len), device=device_str, dtype=torch.float32)
        b = torch.empty_like(a)
        init = torch.randn(
            (bsz, n_h, d_use, d_use), device=device_str, dtype=torch.float32, requires_grad=True
        )
        out, state = fused_gated_deltanet_yaad_fp32(
            q, k, v, a, b, initial_state=init, backend=backend
        )
        assert out.requires_grad and state.requires_grad
        out.sum().backward()
        assert init.grad is not None and init.grad.shape == init.shape
        if init.numel() > 0:
            assert float(init.grad.abs().max().item()) == 0.0

        # #1934 backward guard fires on empty out when ONLY initial_state requires grad
        if seq_len == 0:
            init2 = init.detach().clone().requires_grad_(True)
            out2, _ = fused_gated_deltanet_yaad_fp32(
                q, k, v, a, b, initial_state=init2, backend=backend
            )
            try:
                torch.set_float32_matmul_precision("medium")
                with pytest.raises(RuntimeError, match="V15 #1934"):
                    out2.sum().backward()
            finally:
                enforce_strict_ieee_fp32()


@pytest.mark.parametrize("device_str,backend", BACKEND_TARGETS)
def test_reg_new_p3_3_deltanet_zero_dk_or_dv_zero_initialized_output(
    device_str: str, backend: str
) -> None:
    """NEW-P3-3: d_k=0, d_v>0, T>0 never leaks stale uninitialized allocator memory in out."""
    # Poison the allocator free-list with 99999.25 and NaN blocks of exact matching size (1*2*64*16)
    for poison_val in (99999.25, float("nan")):
        junk = torch.full((2, 64, 16), poison_val, device=device_str, dtype=torch.float32)
        del junk

        q = torch.empty((1, 2, 64, 0), device=device_str, dtype=torch.float32, requires_grad=True)
        k = torch.empty_like(q, requires_grad=True)
        v = torch.ones((1, 2, 64, 16), device=device_str, dtype=torch.float32, requires_grad=True)
        a = torch.full((1, 2, 64), 0.9, device=device_str, dtype=torch.float32, requires_grad=True)
        b = torch.full((1, 2, 64), 0.2, device=device_str, dtype=torch.float32, requires_grad=True)
        out, state = fused_gated_deltanet_yaad_fp32(
            q, k, v, a, b, check_finite=False, backend=backend
        )
        assert out.shape == (1, 2, 64, 16)
        assert state.shape == (1, 2, 16, 0)
        assert bool(torch.isfinite(out).all().item())
        assert float(out.abs().max().item()) == 0.0
        out.sum().backward()
        assert float(v.grad.abs().max().item()) == 0.0
        assert float(a.grad.abs().max().item()) == 0.0
        assert float(b.grad.abs().max().item()) == 0.0

    # Symmetric d_k=16, d_v=0 case
    q2 = torch.ones((1, 2, 64, 16), device=device_str, dtype=torch.float32, requires_grad=True)
    k2 = torch.ones_like(q2, requires_grad=True)
    v2 = torch.empty((1, 2, 64, 0), device=device_str, dtype=torch.float32, requires_grad=True)
    a2 = torch.full((1, 2, 64), 0.9, device=device_str, dtype=torch.float32, requires_grad=True)
    b2 = torch.full((1, 2, 64), 0.2, device=device_str, dtype=torch.float32, requires_grad=True)
    out2, state2 = fused_gated_deltanet_yaad_fp32(q2, k2, v2, a2, b2, backend=backend)
    assert out2.shape == (1, 2, 64, 0) and state2.shape == (1, 2, 0, 16)
    (out2.sum() + state2.sum()).backward()
    assert float(q2.grad.abs().max().item()) == 0.0
    assert float(k2.grad.abs().max().item()) == 0.0
    assert float(a2.grad.abs().max().item()) == 0.0
    assert float(b2.grad.abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 11. Commit 4 Unit A — Dual-Blackwell (sm_120 & sm_121) Turbo & #2481 EFT Tests
# ---------------------------------------------------------------------------


def _c4_unwrap_jit(fn: Any) -> Any:
    import triton as _tr

    while not isinstance(fn, _tr.runtime.JITFunction) and hasattr(fn, "fn"):
        fn = fn.fn
    return fn


_C4_FORBIDDEN_PTX_PATTERN = r"\b(?:mma\.sync|wgmma|tcgen05)\b|\.(?:tf32|bf16|f16|e4m3|e5m2|e2m1)\b"


@pytest.mark.skipif(
    not (_HAS_TRITON and torch.cuda.is_available()),
    reason="Requires live CUDA + Triton for PTX .rn.f32 EFT witnesses",
)
def test_c4_eft_rn_f32_guards_and_overflow_witnesses() -> None:
    """#2481 C4-DS-P0-2: Guarded PTX .rn.f32 TwoSum/TwoProd resist enable_fp_fusion=True."""
    import re

    import triton as _tr
    import triton.language as _tl

    from mars_titan.v15.kernels import triton_v15_decision_kernels as tdec

    @_tr.jit
    def _eft_probe_kernel(a_ptr, b_ptr, sh_ptr, sl_ptr, ph_ptr, pl_ptr, n) -> None:
        idx = _tl.arange(0, 8)
        m = idx < n
        a = _tl.load(a_ptr + idx, mask=m, other=0.0)
        b = _tl.load(b_ptr + idx, mask=m, other=0.0)
        sh, sl = tdec._two_sum(a, b)
        ph, pl = tdec._two_prod(a, b)
        _tl.store(sh_ptr + idx, sh, mask=m)
        _tl.store(sl_ptr + idx, sl, mask=m)
        _tl.store(ph_ptr + idx, ph, mask=m)
        _tl.store(pl_ptr + idx, pl, mask=m)

    # Row 0: #2481 C4-DS-P0-2 Dekker fusion killer a = b = 1 + 2^-12 (exact product = 1+2^-11+2^-24)
    # Row 1: TwoProd exact normal boundary a = 2^-52, b = 1 + 2^-23
    # Row 2: TwoProd subnormal product boundary a = 2^-52, b = 2^-52 (2^-104)
    # Row 3: TwoSum high-precision cancellation a = 1.0, b = 2^-24 + 2^-40
    # Row 4: TwoSum(2^127, 2^127) overflow witness (must be non-finite, never silent wrap)
    a_vals = [1.0 + 2.0**-12, 2.0**-52, 2.0**-52, 1.0, 2.0**127]
    b_vals = [1.0 + 2.0**-12, 1.0 + 2.0**-23, 2.0**-52, 2.0**-24 + 2.0**-40, 2.0**127]
    a_t = torch.tensor(a_vals, device="cuda", dtype=torch.float32)
    b_t = torch.tensor(b_vals, device="cuda", dtype=torch.float32)
    sh, sl, ph, pl = (torch.empty_like(a_t) for _ in range(4))

    compiled = _eft_probe_kernel[(1,)](
        a_t, b_t, sh, sl, ph, pl, len(a_vals), num_warps=1, num_stages=2
    )
    ptx_code = "\n".join(line.split("//", 1)[0] for line in compiled.asm["ptx"].splitlines())
    assert "fma.rn.f32" in ptx_code, "Expected guarded fma.rn.f32 in _two_prod PTX"
    assert "add.rn.f32" in ptx_code and "sub.rn.f32" in ptx_code, (
        "Expected guarded add.rn.f32/sub.rn.f32 in _two_sum PTX"
    )
    assert not re.findall(_C4_FORBIDDEN_PTX_PATTERN, ptx_code), (
        "Forbidden #1934 low-precision/tensor PTX token detected in EFT probe"
    )

    for i in range(4):
        da = float(a_t[i].double().item())
        db = float(b_t[i].double().item())
        sum_ds = float(sh[i].double().item()) + float(sl[i].double().item())
        prod_ds = float(ph[i].double().item()) + float(pl[i].double().item())
        assert sum_ds == da + db, f"TwoSum row {i} lost exactness: {sum_ds} != {da + db}"
        assert prod_ds == da * db, f"TwoProd row {i} lost exactness: {prod_ds} != {da * db}"
    # Row 0 specifically catches unguarded Dekker triple-count error (1.192e-7)
    assert float(pl[0].double().item()) == 2.0**-24, (
        f"C4-DS-P0-2 exact TwoProd tail expected 2^-24, got {pl[0].item()}"
    )
    # Row 4: TwoSum(2^127, 2^127) overflows FP32 hi -> +inf (never silent finite wrap)
    assert math.isinf(float(sh[4].item())), f"Expected +inf for TwoSum(2^127, 2^127), got {sh[4]}"


@pytest.mark.skipif(
    not (_HAS_TRITON and torch.cuda.is_available()),
    reason="Requires live CUDA + Triton for K3 DS 48-bit & fallback audit",
)
def test_c4_k3_crps_fz0_ds_internal_48bit_precision_and_fallback_predicates() -> None:
    """Verify K3-CRPS/FZ0 DS hi+lo <= 2e-9 vs FP64, tied fb_cnt==0, FZ0 Witness 4B, & fallback."""
    import re

    import triton as _tr
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from mars_titan.v15.kernels import triton_v15_decision_kernels as tdec

    enforce_strict_ieee_fp32()
    # 1. Compile check: DS fast-path cubin has ZERO f64 instructions and ZERO #1934 tokens
    k3_sig = {
        "q_ptr": "*fp32",
        "p_ptr": "*fp32",
        "rec_ptr": "*fp32",
        "y_ptr": "*fp32",
        "mask_ptr": "*i8",
        "omega_hi_ptr": "*fp32",
        "omega_lo_ptr": "*fp32",
        "out_ptr": "*fp32",
        "out_lo_ptr": "*fp32",
        "fb_idx_ptr": "*i32",
        "fb_cnt_ptr": "*i32",
        "R": "i32",
        "CLAMP_HI": "fp32",
        "CLAMP_LO": "fp32",
        "FZ0_W_HI": "fp32",
        "FZ0_W_LO": "fp32",
        "FZ0_A_HI": "fp32",
        "FZ0_A_LO": "fp32",
        "FZ0_C0_HI": "fp32",
        "FZ0_C0_LO": "fp32",
        "HAS_MASK": "constexpr",
        "USE_FZ0": "constexpr",
        "WRITE_LO": "constexpr",
        "BLOCK_R": "constexpr",
    }
    for cc in (120, 121):
        comp = _tr.compile(
            ASTSource(
                _c4_unwrap_jit(tdec._crps_mix_fz0_fwd_ds_kernel),
                k3_sig,
                {"HAS_MASK": False, "USE_FZ0": True, "WRITE_LO": True, "BLOCK_R": 128},
            ),
            target=GPUTarget("cuda", cc, 32),
            options={"num_warps": 4, "num_stages": 2},
        )
        ptx_c = "\n".join(line.split("//", 1)[0] for line in comp.asm["ptx"].splitlines())
        assert not re.findall(r"\.f64\b", ptx_c), f"Unexpected .f64 op in sm_{cc} K3 DS fast path"
        assert not re.findall(_C4_FORBIDDEN_PTX_PATTERN, ptx_c), (
            f"Forbidden #1934 PTX token in sm_{cc} K3 DS fast path"
        )

    # 2. Direct internal 48-bit hi+lo accuracy (<= 2e-9) & fb_cnt checks
    dev = torch.device("cuda")
    wh, wl, _ph, _pl, _w64, _th, _tl = tdec._get_crps_omega_tables(
        dev, tdec.CANONICAL_QUANTILE_LEVELS
    )
    dummy_m = torch.ones(1, device=dev, dtype=torch.int8)

    def _run_ds_direct(
        q: Tensor, p: Tensor, r: Tensor, y: Tensor, *, fz_w: float = 0.35, c0: float = 2.0
    ) -> tuple[Tensor, int]:
        n_r = int(y.numel())
        oh = torch.empty(n_r, device=dev, dtype=torch.float32)
        ol = torch.empty(n_r, device=dev, dtype=torch.float32)
        fb_idx = torch.empty(n_r, device=dev, dtype=torch.int32)
        fb_cnt = torch.zeros(1, device=dev, dtype=torch.int32)
        ch, cl = tdec._split_f64_to_ds(10.0)
        fwh, fwl = tdec._split_f64_to_ds(fz_w)
        fah, fal = tdec._split_f64_to_ds(0.025)
        c0h, c0l = tdec._split_f64_to_ds(c0)
        _c4_unwrap_jit(tdec._crps_mix_fz0_fwd_ds_kernel)[((n_r + 127) // 128,)](
            q.contiguous(),
            p.contiguous(),
            r.contiguous(),
            y.contiguous(),
            dummy_m,
            wh,
            wl,
            oh,
            ol,
            fb_idx,
            fb_cnt,
            n_r,
            ch,
            cl,
            fwh,
            fwl,
            fah,
            fal,
            c0h,
            c0l,
            HAS_MASK=False,
            USE_FZ0=fz_w > 0.0,
            WRITE_LO=True,
            BLOCK_R=128,
            num_warps=4,
            num_stages=2,
        )
        return oh.double() + ol.double(), int(fb_cnt.item())

    torch.manual_seed(2481)
    n_rows = 500
    bq = torch.randn(n_rows, 1, device=dev, dtype=torch.float32) * 0.05 - 0.1
    sq = (
        torch.nn.functional.softplus(torch.randn(n_rows, 18, device=dev, dtype=torch.float32))
        * 0.02
        + 0.002
    )
    q_norm = torch.cat([bq, bq + torch.cumsum(sq, dim=-1)], dim=-1)
    p_norm = torch.rand(n_rows, device=dev, dtype=torch.float32) * 0.1
    r_norm = torch.rand(n_rows, device=dev, dtype=torch.float32) * 1e-4
    y_norm = torch.randn(n_rows, device=dev, dtype=torch.float32) * 0.1

    # (a) Normal sorted + 500 tied rows + all-19-tied rows MUST stay 100% on DS fast path!
    q_tied = q_norm.clone()
    for j in (1, 2, 5, 6, 7, 12, 13, 18):
        q_tied[:, j] = q_tied[:, j - 1]
    q_flat = q_norm[:, :1].expand(n_rows, 19).contiguous()

    for tag, q_in in (("normal", q_norm), ("tied_500", q_tied), ("all_tied_500", q_flat)):
        ds_val, fb = _run_ds_direct(q_in, p_norm, r_norm, y_norm, fz_w=0.35, c0=2.0)
        assert fb == 0, f"Expected 0 FP64 fallbacks for {tag}, got {fb}/{n_rows}"
        ref = crps_mix_fz0_fp64_reference(
            q_in.double(),
            p_norm.double(),
            r_norm.double(),
            y_norm.double(),
            fz0_weight=0.35,
            fz0_alpha=0.025,
            fz0_l_min=-1.0,
            reduction="none",
        )
        err_48 = float((ds_val - ref).abs().max().item())
        assert err_48 <= 2e-9, f"{tag} 48-bit DS err {err_48:.3e} > 2e-9"
        # Full entrypoint fwd+bwd including exact tied-quantile abs(0).grad == 0
        qt = q_in.clone().requires_grad_(True)
        pt = p_norm.clone().requires_grad_(True)
        rt = r_norm.clone().requires_grad_(True)
        qr = q_in.double().clone().requires_grad_(True)
        pr = p_norm.double().clone().requires_grad_(True)
        rr = r_norm.double().clone().requires_grad_(True)
        lt = fused_crps_mix_fz0_loss_fp32(
            qt,
            pt,
            rt,
            y_norm,
            fz0_weight=0.35,
            fz0_alpha=0.025,
            fz0_l_min=-1.0,
            reduction="none",
            backend="triton",
        )
        lr = crps_mix_fz0_fp64_reference(
            qr,
            pr,
            rr,
            y_norm.double(),
            fz0_weight=0.35,
            fz0_alpha=0.025,
            fz0_l_min=-1.0,
            reduction="none",
        )
        assert float((lt - lr.float()).abs().max().item()) == 0.0, f"{tag} FP32 rounding drift"
        lt.sum().backward()
        lr.sum().backward()
        assert float((qt.grad.double() - qr.grad).abs().max().item()) <= 1e-6, f"{tag} dq drift"
        assert float((pt.grad.double() - pr.grad).abs().max().item()) <= 1e-6, f"{tag} dp drift"
        assert float((rt.grad.double() - rr.grad).abs().max().item()) <= 1e-6, f"{tag} dr drift"

    # (b) #2481 Witness 4B: FZ0 near e_s = 1 + 0.6 * 2^-13 (v_s = 1.0, cancellation-free u^2)
    q_w4b = torch.zeros(8, 19, device=dev, dtype=torch.float32)
    q_w4b[:, 0] = math.log1p(-(2.0**-13))
    y_w4b = torch.full((8,), 0.1, device=dev, dtype=torch.float32)  # stay off ls == v_s kink
    ds_w4b, fb_w4b = _run_ds_direct(
        q_w4b,
        torch.zeros(8, device=dev),
        torch.zeros(8, device=dev),
        y_w4b,
        fz_w=1.0,
        c0=1.0,
    )
    assert fb_w4b == 0, f"Witness 4B should run on DS fast path, got fb={fb_w4b}"
    ref_w4b = crps_mix_fz0_fp64_reference(
        q_w4b.double(),
        torch.zeros(8, device=dev, dtype=torch.float64),
        torch.zeros(8, device=dev, dtype=torch.float64),
        y_w4b.double(),
        fz0_weight=1.0,
        fz0_alpha=0.025,
        fz0_l_min=0.0,
        reduction="none",
    )
    err_w4b = float((ds_w4b - ref_w4b).abs().max().item())
    assert err_w4b <= 2e-9, f"Witness 4B err {err_w4b:.3e} > 2e-9"

    # (c) Exact #2481 fallback predicates MUST route out-of-envelope rows to FP64 fallback
    for tag, q_b, p_b, r_b, y_b, c0_b in (
        (
            "subnormal_p",
            q_norm[:16],
            torch.full((16,), 2.0**-65, device=dev),
            r_norm[:16],
            y_norm[:16],
            2.0,
        ),
        ("big_q_gt8.5", q_norm[:16] + 10.0, p_norm[:16], r_norm[:16], y_norm[:16], 2.0),
        (
            "extreme_y",
            q_norm[:16],
            p_norm[:16],
            r_norm[:16],
            torch.full((16,), 8192.0, device=dev),
            2.0,
        ),
        ("unsorted", q_norm[:16].flip(-1).contiguous(), p_norm[:16], r_norm[:16], y_norm[:16], 2.0),
        (
            "tiny_es",
            torch.full((16, 19), 1.5, device=dev),
            torch.zeros(16, device=dev),
            torch.zeros(16, device=dev),
            torch.zeros(16, device=dev),
            2.0,
        ),
    ):
        _, fb_b = _run_ds_direct(q_b, p_b, r_b, y_b, fz_w=0.35, c0=c0_b)
        assert fb_b == 16, f"Predicate {tag} expected 16/16 FP64 fallbacks, got {fb_b}"
        lt_b = fused_crps_mix_fz0_loss_fp32(
            q_b,
            p_b,
            r_b,
            y_b,
            fz0_weight=0.35,
            fz0_alpha=0.025,
            fz0_l_min=1.0 - c0_b,
            reduction="none",
            backend="triton",
            check_finite=False,
        )
        lr_b = crps_mix_fz0_fp64_reference(
            q_b.double(),
            p_b.double(),
            r_b.double(),
            y_b.double(),
            fz0_weight=0.35,
            fz0_alpha=0.025,
            fz0_l_min=1.0 - c0_b,
            reduction="none",
        )
        assert float((lt_b - lr_b.float()).abs().max().item()) == 0.0, (
            f"Fallback predicate {tag} did not match exact FP64 rounded to FP32"
        )


@pytest.mark.skipif(
    not (_HAS_TRITON and torch.cuda.is_available()),
    reason="Requires live CUDA + Triton",
)
@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=10_000),
    n_rows=st.integers(min_value=1, max_value=64),
    tie_stride=st.sampled_from([1, 2, 3, 5, 19]),
    fz_w=st.sampled_from([0.0, 0.35]),
)
def test_c4_k3_crps_fz0_tied_quantiles_hypothesis(
    seed: int, n_rows: int, tie_stride: int, fz_w: float
) -> None:
    """Property: sorted-with-arbitrary-ties rows match FP64 oracle in fwd & bwd."""
    enforce_strict_ieee_fp32()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bq = torch.randn((n_rows, 1), generator=gen, dtype=torch.float32) * 0.2
    step = torch.rand((n_rows, 18), generator=gen, dtype=torch.float32) * 0.05
    q = torch.cat([bq, bq + torch.cumsum(step, dim=-1)], dim=-1)
    if tie_stride == 1:
        q = q[:, :1].expand(n_rows, 19).contiguous()
    elif tie_stride < 19:
        for j in range(1, 19, tie_stride):
            q[:, j] = q[:, j - 1]
    p = torch.rand((n_rows,), generator=gen, dtype=torch.float32) * 0.25
    r = torch.rand((n_rows,), generator=gen, dtype=torch.float32) * 0.1
    y = torch.randn((n_rows,), generator=gen, dtype=torch.float32) * 0.3

    qt = q.cuda().requires_grad_(True)
    pt = p.cuda().requires_grad_(True)
    rt = r.cuda().requires_grad_(True)
    yt = y.cuda()
    lt = fused_crps_mix_fz0_loss_fp32(
        qt, pt, rt, yt, fz0_weight=fz_w, reduction="none", backend="triton"
    )
    lt.sum().backward()

    qr = q.double().cuda().requires_grad_(True)
    pr = p.double().cuda().requires_grad_(True)
    rr = r.double().cuda().requires_grad_(True)
    lr = crps_mix_fz0_fp64_reference(qr, pr, rr, yt.double(), fz0_weight=fz_w, reduction="none")
    lr.sum().backward()

    assert float((lt - lr.float()).abs().max().item()) <= 1e-6, "Fwd CRPS+FZ0 tie mismatch"
    assert float((qt.grad.double() - qr.grad).abs().max().item()) <= 2e-6, "Bwd dq tie mismatch"
    assert float((pt.grad.double() - pr.grad).abs().max().item()) <= 2e-6, "Bwd dp tie mismatch"
    assert float((rt.grad.double() - rr.grad).abs().max().item()) <= 2e-6, "Bwd dr tie mismatch"


@pytest.mark.skipif(
    not (_HAS_TRITON and torch.cuda.is_available()),
    reason="Requires live CUDA + Triton for K4 fused 5-bit device validator",
)
def test_c4_k4_kkt_val_5bit_fault_mask_precedence_and_deferred_flag() -> None:
    """Verify all 5 fused KKT device bitmask fault bits, precedence, & deferred out_err_flag."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda")
    z = torch.zeros((4, 32), device=dev, dtype=torch.float32)
    lo = torch.full((4, 32), -0.1, device=dev, dtype=torch.float32)
    hi = torch.full((4, 32), 0.1, device=dev, dtype=torch.float32)

    # Valid deferred zero-sync flag -> 0
    flag = torch.zeros((1,), device=dev, dtype=torch.int32)
    w_ok = fused_box_neutral_kkt_proj_fp32(
        z,
        lo,
        hi,
        market_neutral=True,
        gross_cap=1.0,
        strict_feasibility=True,
        check_finite=True,
        backend="triton",
        out_err_flag=flag,
    )
    assert int(flag.item()) == 0, f"Expected err_flag==0 on valid box, got {flag.item()}"
    assert bool(torch.isfinite(w_ok).all().item()), "Expected finite valid projection"

    # Bit 0 (1): NON-FINITE
    z_nan = z.clone()
    z_nan[3, 7] = float("nan")
    flag.zero_()
    fused_box_neutral_kkt_proj_fp32(
        z_nan,
        lo,
        hi,
        market_neutral=True,
        gross_cap=1.0,
        strict_feasibility=True,
        check_finite=True,
        backend="triton",
        out_err_flag=flag,
    )
    assert int(flag.item()) & 1 == 1, f"Bit 0 (NON-FINITE) not set: {flag.item()}"
    with pytest.raises(ValueError, match="NON-FINITE"):
        fused_box_neutral_kkt_proj_fp32(
            z_nan,
            lo,
            hi,
            market_neutral=True,
            gross_cap=1.0,
            strict_feasibility=True,
            check_finite=True,
            backend="triton",
        )

    # Bit 1 (2): lo > hi
    lo_bad = lo.clone()
    lo_bad[0, 0] = 0.2
    flag.zero_()
    fused_box_neutral_kkt_proj_fp32(
        z,
        lo_bad,
        hi,
        market_neutral=True,
        gross_cap=1.0,
        strict_feasibility=True,
        check_finite=True,
        backend="triton",
        out_err_flag=flag,
    )
    assert int(flag.item()) & 2 == 2, f"Bit 1 (lo > hi) not set: {flag.item()}"
    with pytest.raises(ValueError, match="lo > hi"):
        fused_box_neutral_kkt_proj_fp32(
            z,
            lo_bad,
            hi,
            market_neutral=True,
            gross_cap=1.0,
            strict_feasibility=True,
            check_finite=True,
            backend="triton",
        )

    # Precedence: row 0 lo > hi (bit 1) + row 3 NaN (bit 0) -> MUST raise NON-FINITE!
    flag.zero_()
    fused_box_neutral_kkt_proj_fp32(
        z_nan,
        lo_bad,
        hi,
        market_neutral=True,
        gross_cap=1.0,
        strict_feasibility=True,
        check_finite=True,
        backend="triton",
        out_err_flag=flag,
    )
    assert int(flag.item()) & 3 == 3, f"Expected both bits 0&1 set, got {flag.item()}"
    with pytest.raises(ValueError, match="NON-FINITE"):
        fused_box_neutral_kkt_proj_fp32(
            z_nan,
            lo_bad,
            hi,
            market_neutral=True,
            gross_cap=1.0,
            strict_feasibility=True,
            check_finite=True,
            backend="triton",
        )

    # Bit 2 (4): gross_cap < 0 (tensor path reaches kernel bit 2)
    gcap_neg = torch.tensor([1.0, -0.5, 1.0, 1.0], device=dev, dtype=torch.float32)
    flag.zero_()
    fused_box_neutral_kkt_proj_fp32(
        z,
        lo,
        hi,
        market_neutral=True,
        gross_cap=gcap_neg,
        strict_feasibility=True,
        check_finite=True,
        backend="triton",
        out_err_flag=flag,
    )
    assert int(flag.item()) & 4 == 4, f"Bit 2 (gross_cap < 0) not set: {flag.item()}"
    with pytest.raises(ValueError, match="gross_cap must be >= 0"):
        fused_box_neutral_kkt_proj_fp32(
            z,
            lo,
            hi,
            market_neutral=True,
            gross_cap=gcap_neg,
            strict_feasibility=True,
            check_finite=True,
            backend="triton",
        )

    # Bit 3 (8): gross_cap infeasible under box bounds (all lo >= 0.05 -> min gross = 1.6 > 1.0)
    lo_pos = torch.full((4, 32), 0.05, device=dev, dtype=torch.float32)
    flag.zero_()
    fused_box_neutral_kkt_proj_fp32(
        z,
        lo_pos,
        hi,
        market_neutral=False,
        gross_cap=1.0,
        strict_feasibility=True,
        check_finite=True,
        backend="triton",
        out_err_flag=flag,
    )
    assert int(flag.item()) & 8 == 8, f"Bit 3 (gross infeasible) not set: {flag.item()}"
    with pytest.raises(ValueError, match="gross_cap cannot satisfy"):
        fused_box_neutral_kkt_proj_fp32(
            z,
            lo_pos,
            hi,
            market_neutral=False,
            gross_cap=1.0,
            strict_feasibility=True,
            check_finite=True,
            backend="triton",
        )

    # Bit 4 (16): target_sum infeasible under box + gross_cap (|target_sum|=2.0 > gross_cap=1.0)
    tgt_bad = torch.tensor([0.0, 0.0, 2.0, 0.0], device=dev, dtype=torch.float32)
    flag.zero_()
    fused_box_neutral_kkt_proj_fp32(
        z,
        lo,
        hi,
        market_neutral=True,
        target_sum=tgt_bad,
        gross_cap=1.0,
        strict_feasibility=True,
        check_finite=True,
        backend="triton",
        out_err_flag=flag,
    )
    assert int(flag.item()) & 16 == 16, f"Bit 4 (target_sum infeasible) not set: {flag.item()}"
    with pytest.raises(ValueError, match="target_sum infeasible"):
        fused_box_neutral_kkt_proj_fp32(
            z,
            lo,
            hi,
            market_neutral=True,
            target_sum=tgt_bad,
            gross_cap=1.0,
            strict_feasibility=True,
            check_finite=True,
            backend="triton",
        )


@pytest.mark.skipif(
    not (_HAS_TRITON and torch.cuda.is_available()),
    reason="Requires live CUDA + Triton for chunked KKT N in (1024, 4096]",
)
@pytest.mark.parametrize("n_assets", [1537, 2048, 4096])
@pytest.mark.parametrize("market_neutral", [True, False])
def test_c4_k4_kkt_chunked_n2048_n4096_parity(n_assets: int, market_neutral: bool) -> None:
    """Zero-spill chunked KKT solver for N in (1024, 4096] matches FP64 exact oracle fwd & bwd."""
    enforce_strict_ieee_fp32()
    torch.manual_seed(4096 + n_assets + int(market_neutral))
    dev = torch.device("cuda")
    bsz = 3
    tmask = torch.rand(bsz, n_assets, device=dev) > 0.1
    tmask[:, :16] = True
    z = (torch.randn(bsz, n_assets, device=dev) * 0.4).requires_grad_(True)
    lo_raw = -torch.rand(bsz, n_assets, device=dev) * 0.01 - 0.002
    hi_raw = torch.rand(bsz, n_assets, device=dev) * 0.01 + 0.002
    locked = (torch.rand(bsz, n_assets, device=dev) - 0.5) * 2e-4  # non-zero locked, gross << 1.0
    lo = torch.where(tmask, lo_raw, locked)
    hi = torch.where(tmask, hi_raw, locked)
    gw = torch.randn(bsz, n_assets, device=dev)

    w_t = fused_box_neutral_kkt_proj_fp32(
        z,
        lo,
        hi,
        tradable_mask=tmask,
        market_neutral=market_neutral,
        gross_cap=1.0,
        strict_feasibility=True,
        check_finite=True,
        backend="triton",
    )
    w_t.backward(gw)

    zr = z.detach().double().requires_grad_(True)
    w_ref = project_box_neutral_gross_exact(
        zr,
        lo.double(),
        hi.double(),
        tradable_mask=tmask,
        market_neutral=market_neutral,
        gross_cap=1.0,
    )
    w_ref.backward(gw.double())

    err_w = float((w_t.double() - w_ref).abs().max().item())
    err_g = float((z.grad.double() - zr.grad).abs().max().item())
    assert err_w <= 2e-6, f"Chunked KKT N={n_assets} fwd err {err_w:.3e}"
    assert err_g <= 5e-5, f"Chunked KKT N={n_assets} bwd err {err_g:.3e}"


@pytest.mark.skipif(
    not _HAS_TRITON,
    reason="Requires Triton compiler for offline sm_120/sm_121 SMEM & cp.async audit",
)
def test_c4_ssa_smem_estimator_pruner_cp_async_and_1934_dual_blackwell() -> None:
    """C4-BW-P1-0 & INV-C4-06: Offline sm_120/sm_121 SMEM <= 98,304 < 101,376, cp.async > 0."""
    import re

    import triton as _tr
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from mars_titan.v15.kernels import triton_v15_ssa_kernels as tssa

    # C4-BW-P1-0: Legacy q_bytes//2 falsely admitted HD=128 (64,32,s=2) -> must now exceed 96 KiB!
    est_hd128_64x32 = tssa._estimate_attn_smem_bytes(64, 32, 128, 2)
    assert est_hd128_64x32 > MAX_DYNAMIC_SMEM_BYTES_SM12X, (
        f"Expected HD=128 (64,32,s=2) est > {MAX_DYNAMIC_SMEM_BYTES_SM12X}, got {est_hd128_64x32}"
    )

    # INV-C4-06: (32, 32, s=1) MUST be admitted for HD=128 backward pruner
    bwd_128 = tssa._prune_sm12x_attn_bwd_configs(tssa._SM12X_ATTN_BWD_CONFIGS, {"BLOCK_D": 128})
    has_32x32_s1 = any(
        c.kwargs["BLOCK_M"] == 32 and c.kwargs["BLOCK_N"] == 32 and c.num_stages == 1
        for c in bwd_128
    )
    assert has_32x32_s1, "INV-C4-06: (32, 32, stages=1) missing from HD=128 backward configs"

    # Offline sm_120 + sm_121 compile check on representative D=32,64,128,256 & K2 cp.async
    tssa_sig = {
        "q_ptr": "*fp32",
        "k_ptr": "*fp32",
        "v_ptr": "*fp32",
        "mask_ptr": "*i8",
        "out_ptr": "*fp32",
        "lse_ptr": "*fp32",
        **{
            s: "i32"
            for s in (
                "stride_qb",
                "stride_qh",
                "stride_qt",
                "stride_qd",
                "stride_kb",
                "stride_kh",
                "stride_kt",
                "stride_kd",
                "stride_vb",
                "stride_vh",
                "stride_vt",
                "stride_vd",
                "stride_mb",
                "stride_mt",
                "stride_ob",
                "stride_oh",
                "stride_ot",
                "stride_od",
                "stride_lb",
                "stride_lh",
                "stride_lt",
                "NUM_BH",
                "T",
                "WINDOW_SIZE",
            )
        },
        "SM_SCALE": "fp32",
        "SOFTCAP": "fp32",
        **{
            k: "constexpr"
            for k in (
                "H_Q",
                "GQA_GROUP",
                "T_BUCKET",
                "D",
                "HAS_MASK",
                "USE_SOFTCAP",
                "USE_WINDOW",
                "ASSUME_FINITE",
                "BLOCK_M",
                "BLOCK_N",
                "BLOCK_D",
            )
        },
    }
    k2_sig = {
        "q_ptr": "*fp32",
        "k_ptr": "*fp32",
        "v_ptr": "*fp32",
        "fm8_ptr": "*i8",
        "mask_ptr": "*i8",
        "out_ptr": "*fp32",
        "lse_ptr": "*fp32",
        **{
            s: "i32"
            for s in (
                "stride_qb",
                "stride_qh",
                "stride_qn",
                "stride_qd",
                "stride_kb",
                "stride_kh",
                "stride_kn",
                "stride_kd",
                "stride_vb",
                "stride_vh",
                "stride_vn",
                "stride_vd",
                "stride_fb",
                "stride_fn",
                "stride_mb",
                "stride_mn",
                "stride_ob",
                "stride_oh",
                "stride_on",
                "stride_od",
                "stride_lb",
                "stride_lh",
                "stride_ln",
                "NUM_BH",
                "N",
            )
        },
        "SM_SCALE": "fp32",
        "SOFTCAP": "fp32",
        **{
            k: "constexpr"
            for k in (
                "H_Q",
                "N_BUCKET",
                "D",
                "HAS_MASK",
                "USE_SOFTCAP",
                "ASSUME_FINITE",
                "BLOCK_M",
                "BLOCK_N",
                "BLOCK_D",
            )
        },
    }
    for cc in (120, 121):
        tgt = GPUTarget("cuda", cc, 32)
        for d, bm, bn, nw, ns in (
            (32, 64, 64, 8, 2),
            (64, 64, 64, 8, 2),
            (128, 32, 32, 8, 2),
            (256, 16, 16, 4, 1),
        ):
            est = tssa._estimate_attn_smem_bytes(bm, bn, d, ns)
            assert est <= MAX_DYNAMIC_SMEM_BYTES_SM12X < 101_376, (
                f"Est SMEM exceeded cap for D={d} ({bm}x{bn}, s={ns}): {est}"
            )
            comp = _tr.compile(
                ASTSource(
                    _c4_unwrap_jit(tssa._tssa_causal_fwd_kernel),
                    tssa_sig,
                    {
                        "H_Q": 8,
                        "GQA_GROUP": 1,
                        "T_BUCKET": 512,
                        "D": d,
                        "HAS_MASK": True,
                        "USE_SOFTCAP": True,
                        "USE_WINDOW": False,
                        "ASSUME_FINITE": False,
                        "BLOCK_M": bm,
                        "BLOCK_N": bn,
                        "BLOCK_D": d,
                    },
                ),
                target=tgt,
                options={"num_warps": nw, "num_stages": ns},
            )
            actual = int(comp.metadata.shared)
            assert actual <= est <= MAX_DYNAMIC_SMEM_BYTES_SM12X, (
                f"sm_{cc} K1 D={d} {bm}x{bn}: actual={actual} > est={est}"
            )
            ptx_c = "\n".join(line.split("//", 1)[0] for line in comp.asm["ptx"].splitlines())
            assert not re.findall(_C4_FORBIDDEN_PTX_PATTERN, ptx_c), (
                f"sm_{cc} K1 D={d} forbidden #1934 PTX token"
            )

        # K2-CSSSA cp.async MUST be > 0 (two-phase tight span removes data-dependent branch!)
        c_k2 = _tr.compile(
            ASTSource(
                _c4_unwrap_jit(tssa._csssa_fm8_fwd_kernel),
                k2_sig,
                {
                    "H_Q": 4,
                    "N_BUCKET": 512,
                    "D": 64,
                    "HAS_MASK": True,
                    "USE_SOFTCAP": True,
                    "ASSUME_FINITE": False,
                    "BLOCK_M": 32,
                    "BLOCK_N": 32,
                    "BLOCK_D": 64,
                },
            ),
            target=tgt,
            options={"num_warps": 8, "num_stages": 2},
        )
        ptx_k2 = "\n".join(line.split("//", 1)[0] for line in c_k2.asm["ptx"].splitlines())
        assert "cp.async." in ptx_k2, f"sm_{cc} K2-CSSSA failed to emit cp.async pipelining"
        assert int(c_k2.metadata.shared) <= tssa._estimate_attn_smem_bytes(32, 32, 64, 2), (
            f"sm_{cc} K2 SMEM exceeded estimate"
        )
        assert not re.findall(_C4_FORBIDDEN_PTX_PATTERN, ptx_k2), (
            f"sm_{cc} K2 forbidden #1934 PTX token"
        )


@pytest.mark.skipif(
    not (_HAS_TRITON and torch.cuda.is_available()),
    reason="Requires live CUDA + Triton for K2 Split-N & assume_finite_inputs",
)
def test_c4_k2_csssa_splitn_parity_zero_bleed_and_sm120_grid() -> None:
    """Verify K2 Split-N (1,2,4), sm_120 188-SM grid saturation, int64 fm8 > 127, & fast path."""
    from mars_titan.v15.kernels.triton_v15_ssa_kernels import _select_csssa_num_splits

    enforce_strict_ieee_fp32()
    # sm_120 (188 SMs): B=1, H=4, N=512 (base=64 CTAs) -> splits=4 -> 256 >= 188 CTAs!
    splits_120 = _select_csssa_num_splits(torch.device("cuda"), 1, 4, 512, target_sm_count=188)
    assert splits_120 == 4 and 64 * splits_120 >= 188, (
        f"Expected Split-N=4 saturating 188 SMs, got {splits_120}"
    )

    torch.manual_seed(120)
    dev = torch.device("cuda")
    q = torch.randn(1, 2, 192, 64, device=dev)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    # Include int64 fm8_id > 127 to prove ZERO int8 truncation!
    fm8 = torch.tensor(
        [[1000 if (i % 3 == 0) else (2000 if i % 3 == 1 else -300) for i in range(192)]],
        device=dev,
        dtype=torch.int64,
    )
    ref_o, ref_l = fm8_csssa_fp64_reference(q, k, v, fm8, softcap=30.0, return_lse=True)

    for ns in (1, 2, 4):
        o, lse = fused_fm8_csssa_fp32(
            q, k, v, fm8, softcap=30.0, return_lse=True, backend="triton", num_splits=ns
        )
        assert float((o.double() - ref_o).abs().max().item()) <= 3e-6, f"Split-N={ns} out drift"
        assert float((lse.double() - ref_l).abs().max().item()) <= 3e-6, f"Split-N={ns} lse drift"

        # Cross-market NaN isolation across Split-N partitions (literal 0.000e+00 bleed!)
        q_bad = q.clone()
        k_bad = k.clone()
        v_bad = v.clone()
        m_other = fm8[0] == 2000
        q_bad[:, :, m_other, :] = float("nan")
        k_bad[:, :, m_other, :] = float("nan")
        v_bad[:, :, m_other, :] = float("nan")
        o_bad, l_bad = fused_fm8_csssa_fp32(
            q_bad,
            k_bad,
            v_bad,
            fm8,
            softcap=30.0,
            return_lse=True,
            backend="triton",
            check_finite=False,
            num_splits=ns,
        )
        keep = ~m_other
        assert float((o_bad[:, :, keep, :] - o[:, :, keep, :]).abs().max().item()) == 0.0, (
            f"Split-N={ns} non-zero cross-market NaN out bleed"
        )
        assert float((l_bad[:, :, keep] - lse[:, :, keep]).abs().max().item()) == 0.0, (
            f"Split-N={ns} non-zero cross-market NaN lse bleed"
        )

    # assume_finite_inputs=True parity + strict argument validation
    o_af = fused_fm8_csssa_fp32(
        q, k, v, fm8, softcap=30.0, backend="triton", check_finite=False, assume_finite_inputs=True
    )
    assert float((o_af.double() - ref_o).abs().max().item()) <= 3e-6, "K2 assume_finite drift"
    with pytest.raises(ValueError, match="num_splits"):
        fused_fm8_csssa_fp32(q, k, v, fm8, num_splits=0)
    with pytest.raises(ValueError, match="num_splits"):
        fused_fm8_csssa_fp32(q, k, v, fm8, num_splits=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="assume_finite_inputs"):
        fused_causal_tssa_fp32(q, k, v, assume_finite_inputs=1)  # type: ignore[arg-type]


@pytest.mark.skipif(
    not (_HAS_TRITON and torch.cuda.is_available()),
    reason="Requires live CUDA + Triton for K6 SO(2) adversarial & .v2.b32 checks",
)
def test_c4_k6_so2_adversarial_witnesses_and_v2_vectorization() -> None:
    """#2481 Witness 2C (h_r=-1e-30), subnormals, collinear d||h, & aligned .v2.b32 loads."""
    import triton as _tr
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from mars_titan.v15.kernels import triton_v15_geometry_kernels as tgeo

    enforce_strict_ieee_fp32()
    dev = torch.device("cuda")
    # Pair 0: Witness 2C h_r = -1e-30, h_i = 0, d = 0 -> exact (-1.0, 0.0)
    # Pair 1: Subnormal 2^-104 & 1e-38
    # Pair 2: Collinear d || h with |d| = 1e6 |h| (Kahan FMA 2D det + fallback)
    # Pair 3: Huge scale 1e30 (dyadic ldexp avoids overflow)
    h = torch.tensor(
        [
            [-1e-30, 0.0, 2.0**-104, 1e-38, 0.6, 0.8, 3e30, -4e30],
        ],
        device=dev,
        dtype=torch.float32,
        requires_grad=True,
    )
    d = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 6e5, 8e5, 1e29, 2e29],
        ],
        device=dev,
        dtype=torch.float32,
        requires_grad=True,
    )
    out = fused_f2_so2_retract_fp32(h, d, preserve_radius=False, backend="triton")
    ref = f2_so2_retract_fp64_reference(h.double(), d.double(), preserve_radius=False)
    assert float(out[0, 0].item()) == -1.0 and float(out[0, 1].item()) == 0.0, (
        f"Witness 2C failed: got ({out[0, 0].item()}, {out[0, 1].item()})"
    )
    assert float((out.double() - ref).abs().max().item()) <= 1e-6, (
        f"K6 adversarial fwd mismatch: {(out.double() - ref).abs().max().item():.3e}"
    )

    # Verify aligned 64-bit .v2.b32 PTX vectorization on sm_120
    c6 = _tr.compile(
        ASTSource(
            _c4_unwrap_jit(tgeo._f2_so2_retract_fwd_kernel),
            {
                "h_ptr": "*fp32",
                "d_ptr": "*fp32",
                "out_ptr": "*fp32",
                "N_PAIRS": "i32",
                "HAS_DELTA": "constexpr",
                "PRESERVE_RADIUS": "constexpr",
                "BLOCK_P": "constexpr",
            },
            {"HAS_DELTA": True, "PRESERVE_RADIUS": False, "BLOCK_P": 256},
            attrs={
                (0,): [["tt.divisibility", 16]],
                (1,): [["tt.divisibility", 16]],
                (2,): [["tt.divisibility", 16]],
                (3,): [["tt.divisibility", 16]],
            },
        ),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4, "num_stages": 2},
    )
    ptx = c6.asm["ptx"]
    assert "ld.global.v2.b32" in ptx and ".v2.b32" in ptx and "st.global" in ptx, (
        "Expected aligned 64-bit .v2.b32 global vector load/store in K6 PTX"
    )


@pytest.mark.skipif(
    not (_HAS_TRITON and torch.cuda.is_available()),
    reason="Requires live CUDA + Triton for K5 D=64 parity & determinism",
)
def test_c4_k5_deltanet_d64_parity_adaptive_chunk_and_determinism() -> None:
    """Verify K5-DELTANET D=64 fwd+bwd parity, adaptive L2 chunk, & zero-race determinism."""
    from mars_titan.v15.kernels.triton_v15_geometry_kernels import _select_adaptive_deltanet_chunk

    enforce_strict_ieee_fp32()
    c_adapt = _select_adaptive_deltanet_chunk(torch.device("cuda"), 32, 512, 128, 64, 64)
    assert 1 <= c_adapt <= 16, f"Expected L2-bounded chunk <= 16 on large BH*D^2, got {c_adapt}"

    torch.manual_seed(5064)
    dev = torch.device("cuda")
    q = (torch.randn(2, 2, 33, 64, device=dev) * 0.2).requires_grad_(True)
    k = (torch.randn(2, 2, 33, 64, device=dev) * 0.2).requires_grad_(True)
    v = (torch.randn(2, 2, 33, 64, device=dev) * 0.2).requires_grad_(True)
    a = (torch.rand(2, 2, 33, device=dev) * 0.3 + 0.6).requires_grad_(True)
    be = (torch.rand(2, 2, 33, device=dev) * 0.3 + 0.1).requires_grad_(True)
    go = torch.randn(2, 2, 33, 64, device=dev)

    o1, s1 = fused_gated_deltanet_yaad_fp32(q, k, v, a, be, yaad_delta=1.0, backend="triton")
    o1.backward(go)
    g1 = tuple(t.grad.clone() for t in (q, k, v, a, be))

    # 8 consecutive replays must be bit-exact 0.000e+00 (proves _cta_global_barrier kills races)
    for rep in range(8):
        clones = tuple(t.detach().clone().requires_grad_(True) for t in (q, k, v, a, be))
        o2, s2 = fused_gated_deltanet_yaad_fp32(*clones, yaad_delta=1.0, backend="triton")
        o2.backward(go)
        assert float((o2 - o1).abs().max().item()) == 0.0, f"K5 D=64 fwd drift rep={rep}"
        assert float((s2 - s1).abs().max().item()) == 0.0, f"K5 D=64 state drift rep={rep}"
        for gi, gj in zip(g1, (c.grad for c in clones), strict=True):
            assert float((gi - gj).abs().max().item()) == 0.0, f"K5 D=64 bwd race rep={rep}"

    refs = tuple(t.detach().double().requires_grad_(True) for t in (q, k, v, a, be))
    or_, sr_ = gated_deltanet_yaad_fp64_reference(*refs, yaad_delta=1.0)
    or_.backward(go.double())
    assert float((o1.double() - or_).abs().max().item()) <= 2e-6, "K5 D=64 fwd vs FP64 drift"
    assert float((s1.double() - sr_).abs().max().item()) <= 2e-6, "K5 D=64 state vs FP64 drift"
    for gt, gr in zip(g1, (r.grad for r in refs), strict=True):
        assert float((gt.double() - gr).abs().max().item()) <= 5e-6, "K5 D=64 bwd vs FP64 drift"


# ---------------------------------------------------------------------------
# Commit 4 Pass-2 Remediation Regression & Property Suite (#2547 / #2548 / #2549)
# ---------------------------------------------------------------------------


def test_c4_p2_k6_collinear_exact_and_subnormal_nan_contracts() -> None:
    """Close C4A-P0-2 (collinear d||h fma.rn.f64 flip) & CARBON-C4A-P1-2 (subnormal bwd / NaN)."""
    enforce_strict_ieee_fp32()
    # Exact float64 collinearity at 1e200 via Veltkamp-Dekker scaled 2D determinant
    h64_ext = torch.tensor([[3.0, 4.0]], dtype=torch.float64)
    d64_ext = torch.tensor([[3.0 * 2.0**600, 4.0 * 2.0**600]], dtype=torch.float64)
    o64_ext = f2_so2_retract_fp64_reference(h64_ext, d64_ext, preserve_radius=False)
    exp64 = h64_ext / h64_ext.norm(dim=-1, keepdim=True)
    assert float((o64_ext - exp64).abs().max().item()) <= 1e-15, (
        f"FP64 oracle rotated collinear 2^600 pair: {o64_ext.tolist()}"
    )

    collinear_cases = [
        ((1.0, 1.0), (1e12, 1e12)),
        ((1.0, 1.0), (1e20, 1e20)),
        ((1.0, 1.0), (1e35, 1e35)),
        ((1.0, 2.0), (1e20, 2e20)),
        ((1.0, 2.0), (1e35, 2e35)),
        ((3.0, 4.0), (3.0 * 2.0**40, 4.0 * 2.0**40)),
        ((3.0, 4.0), (3.0 * 2.0**80, 4.0 * 2.0**80)),
        ((3.0, 4.0), (3.0 * 2.0**110, 4.0 * 2.0**110)),
    ]
    for dev_str, be in BACKEND_TARGETS:
        dev = torch.device(dev_str)
        for hv, dv in collinear_cases:
            for pr in (False, True):
                h = torch.tensor(
                    [[hv[0], hv[1]]], device=dev, dtype=torch.float32, requires_grad=True
                )
                d = torch.tensor(
                    [[dv[0], dv[1]]], device=dev, dtype=torch.float32, requires_grad=True
                )
                out = fused_f2_so2_retract_fp32(h, d, preserve_radius=pr, backend=be)
                h64 = h.detach().double()
                exp_o = h64 if pr else h64 / h64.norm(dim=-1, keepdim=True)
                oerr = float((out.double() - exp_o).abs().max().item())
                assert oerr <= 1e-6, f"K6[{be}] rotated collinear {hv}/{dv} pr={pr}: err={oerr:.3e}"
                # Parallel cotangent g == h must yield exact 0.0 tangent gradient (even at 1e35!)
                g_par = h.detach().clone()
                out.backward(g_par)
                assert h.grad is not None and d.grad is not None, "Missing K6 gradients"
                exp_gh = g_par if pr else torch.zeros_like(g_par)
                assert float((h.grad - exp_gh).abs().max().item()) <= 1e-6, (
                    f"K6[{be}] parallel dh drift {hv}/{dv} pr={pr}: {h.grad.tolist()}"
                )
                assert float(d.grad.abs().max().item()) == 0.0, (
                    f"K6[{be}] parallel dd drift {hv}/{dv} pr={pr}: {d.grad.tolist()}"
                )

        # Subnormal backward must stay finite on both Triton & CPU while preserving exact -1 phase
        for sub_val in (1e-40, 1.4e-45):
            hs = torch.tensor([[sub_val, 0.0]], device=dev, dtype=torch.float32, requires_grad=True)
            os_ = fused_f2_so2_retract_fp32(hs, preserve_radius=False, backend=be)
            assert torch.allclose(os_, torch.tensor([[1.0, 0.0]], device=dev)), (
                f"K6[{be}] subnormal fwd phase wrong for {sub_val}: {os_.tolist()}"
            )
            os_.backward(torch.tensor([[0.0, 10.0]], device=dev))
            assert hs.grad is not None and bool(torch.isfinite(hs.grad).all().item()), (
                f"K6[{be}] subnormal bwd overflowed for {sub_val}: {hs.grad}"
            )
            h_neg = torch.tensor([[-sub_val, 0.0]], device=dev, dtype=torch.float32)
            o_neg = fused_f2_so2_retract_fp32(h_neg, preserve_radius=False, backend=be)
            assert torch.allclose(o_neg, torch.tensor([[-1.0, 0.0]], device=dev)), (
                f"K6[{be}] negative subnormal phase wrong for {-sub_val}: {o_neg.tolist()}"
            )

        # NaN / +-Inf under check_finite=False must propagate NaN (never silent [0.0, 0.0])
        for bad_pair in ([float("nan"), 1.0], [float("inf"), 1.0], [float("-inf"), 0.0]):
            hn = torch.tensor([bad_pair], device=dev, dtype=torch.float32, requires_grad=True)
            on_ = fused_f2_so2_retract_fp32(
                hn, preserve_radius=False, backend=be, check_finite=False
            )
            on_.sum().backward()
            assert bool(torch.isnan(on_).all().item()), (
                f"K6[{be}] swallowed non-finite h={bad_pair} into {on_.tolist()}"
            )
            assert hn.grad is not None and bool(torch.isnan(hn.grad).all().item()), (
                f"K6[{be}] swallowed non-finite bwd for h={bad_pair}: {hn.grad}"
            )

    if _HAS_TRITON and torch.cuda.is_available():
        import triton as _tr
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        from mars_titan.v15.kernels import triton_v15_geometry_kernels as tgeo

        c_k6 = _tr.compile(
            ASTSource(
                _c4_unwrap_jit(tgeo._f2_so2_retract_fwd_kernel),
                {
                    "h_ptr": "*fp32",
                    "d_ptr": "*fp32",
                    "out_ptr": "*fp32",
                    "N_PAIRS": "i64",
                    "HAS_DELTA": "constexpr",
                    "PRESERVE_RADIUS": "constexpr",
                    "BLOCK_P": "constexpr",
                },
                {"HAS_DELTA": True, "PRESERVE_RADIUS": False, "BLOCK_P": 256},
            ),
            target=GPUTarget("cuda", 120, 32),
            options={"num_warps": 4, "num_stages": 2},
        )
        ptx6 = "\n".join(ln.split("//", 1)[0] for ln in c_k6.asm["ptx"].splitlines())
        assert "mul.rn.f64" in ptx6 and "sub.rn.f64" in ptx6, (
            "Expected uncontracted mul.rn.f64/sub.rn.f64 in K6 FP64 fallback PTX"
        )


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    hr=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    hi=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    exp2_k=st.integers(min_value=10, max_value=100),
    preserve_radius=st.booleans(),
)
def test_c4_p2_prop_k6_collinear_dyadic_zero_rotation(
    hr: float, hi: float, exp2_k: int, preserve_radius: bool
) -> None:
    """Exact binary32 collinear d = 2^k * h must incur zero rotation across k in [10, 100]."""
    from hypothesis import assume

    assume(max(abs(hr), abs(hi)) >= 0.25)
    enforce_strict_ieee_fp32()
    h_f32 = torch.tensor([[hr, hi]], dtype=torch.float32)
    scale = float(2.0**exp2_k)
    d_f32 = h_f32 * scale
    assume(bool(torch.isfinite(d_f32).all().item()))
    h64 = h_f32.double()
    exp_o = h64 if preserve_radius else h64 / h64.norm(dim=-1, keepdim=True)
    for dev_str, be in BACKEND_TARGETS:
        out = fused_f2_so2_retract_fp32(
            h_f32.to(dev_str), d_f32.to(dev_str), preserve_radius=preserve_radius, backend=be
        )
        ref_scale = max(1.0, float(exp_o.abs().max().item()))
        assert float((out.cpu().double() - exp_o).abs().max().item()) <= 1e-6 * ref_scale, (
            f"K6[{be}] collinear dyadic rotation drift for h=({hr},{hi}), k={exp2_k}"
        )


@pytest.mark.skipif(
    not (_HAS_TRITON and torch.cuda.is_available()),
    reason="Requires live CUDA + Triton for K5 dalpha cancellation test",
)
def test_c4_p2_k5_deltanet_dalpha_cancellation_and_overflow() -> None:
    """Close C4A-P1-3: K5 backward dalpha exact FP64 dot avoids row cancellation & 1e20^2 NaN."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda")
    q = torch.zeros(1, 1, 1, 4, device=dev)
    k = torch.zeros(1, 1, 1, 4, device=dev)
    v = torch.zeros(1, 1, 1, 4, device=dev)
    b = torch.zeros(1, 1, 1, device=dev)

    a1 = torch.tensor([[[0.5]]], device=dev, requires_grad=True)
    init1 = torch.zeros(1, 1, 4, 4, device=dev)
    init1[0, 0, 0, :3] = torch.tensor([1e8, 1.0, -1e8], device=dev)
    df1 = torch.zeros(1, 1, 4, 4, device=dev)
    df1[0, 0, 0, :3] = torch.tensor([1.0, 1.0, 1.0], device=dev)
    _, fin1 = fused_gated_deltanet_yaad_fp32(
        q, k, v, a1, b, initial_state=init1, yaad_delta=None, backend="triton"
    )
    fin1.backward(df1)
    assert a1.grad is not None and float(a1.grad.item()) == 1.0, (
        f"K5 dalpha row cancellation regression: expected 1.0, got {a1.grad}"
    )

    a2 = torch.tensor([[[0.5]]], device=dev, requires_grad=True)
    init2 = torch.zeros(1, 1, 4, 4, device=dev)
    init2[0, 0, 0, :2] = torch.tensor([1e20, -1e20], device=dev)
    df2 = torch.zeros(1, 1, 4, 4, device=dev)
    df2[0, 0, 0, :2] = torch.tensor([1e20, 1e20], device=dev)
    _, fin2 = fused_gated_deltanet_yaad_fp32(
        q, k, v, a2, b, initial_state=init2, yaad_delta=None, backend="triton"
    )
    fin2.backward(df2)
    assert a2.grad is not None and bool(torch.isfinite(a2.grad).all().item()), (
        f"K5 dalpha overflowed on 1e20*1e20: {a2.grad}"
    )
    assert float(a2.grad.item()) == 0.0, f"Expected exact 0.0 dalpha, got {a2.grad.item()}"


@pytest.mark.skipif(
    not (_HAS_TRITON and torch.cuda.is_available()),
    reason="Requires live CUDA + Triton for K3 Pass-2 verification",
)
def test_c4_p2_k3_nonexact_clamp_ptx_f64_literals_and_nan_inf_fallback() -> None:
    """Close C4A-P1-1, C4A-P1-2, C4A-P1-4, C4A-P2-2, & CARBON-C4A-P0-1."""
    import triton as _tr
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from mars_titan.v15.kernels import triton_v15_decision_kernels as tdec

    enforce_strict_ieee_fp32()
    dev = torch.device("cuda")
    om = tdec._get_crps_omega_tables(dev, tdec.CANONICAL_QUANTILE_LEVELS)

    # 1. C4A-P1-1: non-binary32-exact expm1_log_clamp (fwd 48-bit hi+lo <= 2e-9 & bwd parity)
    for cl in (8.3, 5.7, 1.3):
        ch, _ = tdec._split_f64_to_ds(cl)
        q3 = torch.linspace(-cl - 0.25, cl + 0.25, 19, device=dev).unsqueeze(0).repeat(6, 1)
        q3[1, -1] = ch
        q3[2, 0] = -ch
        q3[3] = torch.linspace(-cl + 0.1, cl - 0.1, 19, device=dev)  # stays on DS fast path
        p3 = torch.full((6,), 0.05, device=dev)
        r3 = torch.full((6,), 0.2, device=dev)
        y3 = torch.full((6,), 0.1, device=dev)
        oh, ol, fbc = tdec._launch_crps_fwd_hybrid(
            q3,
            p3,
            r3,
            y3,
            tdec._get_dummy_i8(dev),
            om,
            has_mask=False,
            expm1_log_clamp=cl,
            fz0_weight=0.35,
            fz0_alpha=0.05,
            fz0_c0=11.0,
            write_lo=True,
        )
        ref = crps_mix_fz0_fp64_reference(
            q3.double(),
            p3.double(),
            r3.double(),
            y3.double(),
            expm1_log_clamp=cl,
            fz0_weight=0.35,
            fz0_alpha=0.05,
            fz0_l_min=-10.0,
            reduction="none",
        )
        e48 = float(((oh.double() + ol.double()) - ref).abs().max().item())
        assert e48 <= 2e-9, f"K3 non-exact clamp={cl} err48={e48:.3e} > 2e-9"
        assert int(fbc.item()) == 5, f"Expected 5/6 fallback rows for clamp={cl}, got {fbc.item()}"

        qt = q3.clone().requires_grad_(True)
        pt = p3.clone().requires_grad_(True)
        rt = r3.clone().requires_grad_(True)
        lt = fused_crps_mix_fz0_loss_fp32(
            qt, pt, rt, y3, expm1_log_clamp=cl, fz0_weight=0.35, backend="triton"
        )
        lt.backward()
        qr = q3.double().requires_grad_(True)
        pr = p3.double().requires_grad_(True)
        rr = r3.double().requires_grad_(True)
        lr = crps_mix_fz0_fp64_reference(
            qr, pr, rr, y3.double(), expm1_log_clamp=cl, fz0_weight=0.35
        )
        lr.backward()
        assert qt.grad is not None and qr.grad is not None, "Missing K3 dq"
        _assert_close_fp64_oracle(qt.grad, qr.grad, rtol=1e-5, atol=1e-5, label=f"k3.dq[{cl}]")

    # 2. C4A-P1-2: 20,000-row stress across normal, tied, near-(1-1e-12), & near-es=1 regimes
    gen = torch.Generator(device="cpu").manual_seed(2547)
    n_stress = 20_000
    base = torch.randn(n_stress, 1, generator=gen) * 0.4
    inc = torch.nn.functional.softplus(torch.randn(n_stress, 18, generator=gen)) * 0.04
    inc[::3, 2::3] = 0.0  # ties
    qs = torch.cat([base, base + torch.cumsum(inc, dim=-1)], dim=-1).clamp(-10.5, 10.5).to(dev)
    ps = (torch.rand(n_stress, generator=gen) * 0.25).to(dev)
    ps[:25] = 0.0
    ps[25:50] = 1.0
    rs = (torch.rand(n_stress, generator=gen) * 0.6).to(dev)
    ys = (torch.randn(n_stress, generator=gen) * 0.5).to(dev)
    oh_s, ol_s, _ = tdec._launch_crps_fwd_hybrid(
        qs,
        ps,
        rs,
        ys,
        tdec._get_dummy_i8(dev),
        om,
        has_mask=False,
        expm1_log_clamp=10.0,
        fz0_weight=0.35,
        fz0_alpha=0.05,
        fz0_c0=11.0,
        write_lo=True,
    )
    ref_s = crps_mix_fz0_fp64_reference(
        qs.double(),
        ps.double(),
        rs.double(),
        ys.double(),
        expm1_log_clamp=10.0,
        fz0_weight=0.35,
        fz0_alpha=0.05,
        fz0_l_min=-10.0,
        reduction="none",
    )
    bad_cnt = int((((oh_s.double() + ol_s.double()) - ref_s).abs() > 2e-9).sum().item())
    assert bad_cnt == 0, f"K3 20k stress had {bad_cnt}/20000 rows with err48 > 2e-9"

    # 3. C4A-P1-2 & C4A-P2-2: exact binary64 literals in K3 & K4 PTX (no f32-truncated 0d...)
    for cc in (120, 121):
        ck3 = _tr.compile(
            ASTSource(
                _c4_unwrap_jit(tdec._crps_mix_fz0_fwd_fp64_fallback_kernel),
                {
                    "q_ptr": "*fp32",
                    "p_ptr": "*fp32",
                    "rec_ptr": "*fp32",
                    "y_ptr": "*fp32",
                    "omega_ptr": "*fp64",
                    "out_ptr": "*fp32",
                    "out_lo_ptr": "*fp32",
                    "fb_idx_ptr": "*i32",
                    "fb_cnt_ptr": "*i32",
                    "CLAMP_BITS": "i64",
                    "FZ0_W_BITS": "i64",
                    "FZ0_A_BITS": "i64",
                    "FZ0_C0_BITS": "i64",
                    "USE_FZ0": "constexpr",
                    "WRITE_LO": "constexpr",
                    "BLOCK_R": "constexpr",
                },
                {"USE_FZ0": True, "WRITE_LO": True, "BLOCK_R": 8},
            ),
            target=GPUTarget("cuda", cc, 32),
            options={"num_warps": 4, "num_stages": 2},
        )
        ptx_k3 = ck3.asm["ptx"].upper()
        assert "0D3EB0C6F7A0000000" not in ptx_k3, f"f32-truncated 1e-6 found in sm_{cc} K3 PTX"
        assert "0D3D71979980000000" not in ptx_k3, f"f32-truncated 1e-12 found in sm_{cc} K3 PTX"

        ck4 = _tr.compile(
            ASTSource(
                _c4_unwrap_jit(tdec._kkt_box_neutral_fwd_kernel),
                {
                    "z_ptr": "*fp32",
                    "lo_ptr": "*fp32",
                    "hi_ptr": "*fp32",
                    "tmask_ptr": "*i8",
                    "tgt_ptr": "*fp32",
                    "gcap_ptr": "*fp32",
                    "w_ptr": "*fp32",
                    "state_ptr": "*i8",
                    "need_lam_ptr": "*i8",
                    "err_flag_ptr": "*i32",
                    "stride_zb": "i32",
                    "stride_zn": "i32",
                    "stride_lob": "i32",
                    "stride_lon": "i32",
                    "stride_hib": "i32",
                    "stride_hin": "i32",
                    "stride_tb": "i32",
                    "stride_tn": "i32",
                    "N": "i32",
                    "TGT_SCALAR_BITS": "i64",
                    "GCAP_SCALAR_BITS": "i64",
                    "TGT_IS_SCALAR": "constexpr",
                    "GCAP_IS_SCALAR": "constexpr",
                    "MARKET_NEUTRAL": "constexpr",
                    "HAS_TMASK": "constexpr",
                    "CHECK_FINITE": "constexpr",
                    "STRICT_FEAS": "constexpr",
                    "BLOCK_N": "constexpr",
                },
                {
                    "TGT_IS_SCALAR": True,
                    "GCAP_IS_SCALAR": True,
                    "MARKET_NEUTRAL": True,
                    "HAS_TMASK": False,
                    "CHECK_FINITE": True,
                    "STRICT_FEAS": True,
                    "BLOCK_N": 64,
                },
            ),
            target=GPUTarget("cuda", cc, 32),
            options={"num_warps": 4, "num_stages": 2},
        )
        ptx_k4 = ck4.asm["ptx"].upper()
        assert "0D3D71979980000000" not in ptx_k4, f"f32-truncated 1e-12 found in sm_{cc} K4 PTX"
        assert "0D3EB0C6F7A0000000" not in ptx_k4, f"f32-truncated 1e-6 found in sm_{cc} K4 PTX"

    # 4. C4A-P1-4 & CARBON-C4A-P0-1: NaN & +-Inf propagation under check_finite=False
    bq = torch.linspace(-0.08, 0.08, 19, device=dev).unsqueeze(0).repeat(3, 1)
    bp, br, by = (torch.full((3,), val, device=dev) for val in (0.05, 0.01, 0.02))
    mask = torch.tensor([True, True, False], device=dev, dtype=torch.bool)
    for fw in (0.0, 0.35):
        for tag in ("q", "p", "r", "y", "r_inf", "y_pinf", "y_ninf"):
            qt, pt, rt, yt = bq.clone(), bp.clone(), br.clone(), by.clone()
            qt[2, 3] = float("nan")  # masked row must stay literal 0.0!
            if tag == "q":
                qt[0, 5] = float("nan")
            elif tag == "p":
                pt[0] = float("nan")
            elif tag == "r":
                rt[0] = float("nan")
            elif tag == "y":
                yt[0] = float("nan")
            elif tag == "r_inf":
                rt[0] = float("inf")
            elif tag == "y_pinf":
                yt[0] = float("inf")
            elif tag == "y_ninf":
                yt[0] = float("-inf")
            qt.requires_grad_(True)
            pt.requires_grad_(True)
            rt.requires_grad_(True)
            lt = fused_crps_mix_fz0_loss_fp32(
                qt,
                pt,
                rt,
                yt,
                mask_valid=mask,
                fz0_weight=fw,
                reduction="none",
                backend="triton",
                check_finite=False,
            )
            lt.sum().backward()
            assert float(lt[2].item()) == 0.0, f"Masked row leaked for {tag} fw={fw}: {lt[2]}"
            assert bool(torch.isfinite(lt[1]).item()), f"Clean row 1 corrupted for {tag} fw={fw}"
            assert qt.grad is not None and pt.grad is not None and rt.grad is not None, (
                f"Missing K3 backward grads for {tag} fw={fw}"
            )
            assert float(qt.grad[2].abs().max().item()) == 0.0, f"Masked dq leaked for {tag}"
            assert bool(torch.isfinite(qt.grad[1]).all().item()), f"Clean dq corrupted for {tag}"
            if tag in ("y_pinf", "y_ninf"):
                assert bool(torch.isposinf(lt[0]).item()), f"Expected +inf for {tag}, got {lt[0]}"
            else:
                assert bool(torch.isnan(lt[0]).item()), f"Expected NaN loss for {tag}, got {lt[0]}"
                assert bool(torch.isnan(qt.grad[0]).all().item()), f"Expected NaN dq0 for {tag}"
                assert bool(torch.isnan(pt.grad[0]).item()), f"Expected NaN dp0 for {tag}"
                assert bool(torch.isnan(rt.grad[0]).item()), f"Expected NaN dr0 for {tag}"


@pytest.mark.skipif(
    not (_HAS_TRITON and torch.cuda.is_available()),
    reason="Requires live CUDA + Triton for K4 deferred flag & CUDAGraph tests",
)
def test_c4_p2_k4_out_err_flag_strict_validation_poison_and_cudagraph() -> None:
    """Close C4A-P1-5, CARBON-C4A-P0-2, & C4A-P2-1 on K4-KKT-VAL out_err_flag."""
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda")
    z0 = torch.zeros((2, 16), device=dev)
    lo0 = torch.full((2, 16), -0.2, device=dev)
    hi0 = torch.full((2, 16), 0.2, device=dev)

    # 1. Strict shape / dtype / aliasing validation
    bad_flags = [
        torch.zeros((2, 2), device=dev, dtype=torch.int32),
        torch.zeros((4,), device=dev, dtype=torch.int32),
        torch.zeros((), device=dev, dtype=torch.int32),
        torch.zeros((0,), device=dev, dtype=torch.int32),
        torch.zeros((4,), device=dev, dtype=torch.int32)[::2],
        torch.zeros((1,), device=dev, dtype=torch.float32),
        z0.view(torch.int32)[0, :1],
        lo0.view(torch.int32)[0, :1],
    ]
    for bf in bad_flags:
        with pytest.raises(ValueError, match="out_err_flag"):
            fused_box_neutral_kkt_proj_fp32(z0, lo0, hi0, out_err_flag=bf, backend="triton")

    # 2. Allocator poison checks on direct (N=32), chunked (N=2048), & N=4097 fallback
    for n_a in (32, 2048, 4097):
        z = torch.zeros((4, n_a), device=dev, requires_grad=True)
        lo = torch.full((4, n_a), -0.1, device=dev)
        hi = torch.full((4, n_a), 0.1, device=dev)
        lo[1, 0] = 0.2  # bit 2 (infeasible box)
        flag = torch.zeros((1,), device=dev, dtype=torch.int32)
        _ = fused_box_neutral_kkt_proj_fp32(z.detach(), lo, hi, out_err_flag=flag, backend="triton")
        flag.zero_()
        poison = [torch.full((4, n_a), -98765.0, device=dev) for _ in range(4)]
        del poison
        w = fused_box_neutral_kkt_proj_fp32(z, lo, hi, out_err_flag=flag, backend="triton")
        w.sum().backward()
        assert int(flag.item()) == 2, f"N={n_a}: expected bit 2, got {flag.item()}"
        assert int((w[1] == -98765.0).sum().item()) == 0, f"N={n_a}: leaked uninit poison bytes!"
        assert bool((w[1] == 0.0).all().item()), f"N={n_a}: expected 0.0 sentinel on box fault"
        assert z.grad is not None and bool((z.grad[1] == 0.0).all().item()), (
            f"N={n_a}: expected 0.0 grad on faulting row"
        )

    # 3. C4A-P2-1: lo=NaN with check_finite=False, strict_feasibility=True sets bit 1 + NaN sentinel
    for n_a, be in ((16, "triton"), (2048, "triton"), (16, "cpu")):
        dd = dev if be == "triton" else torch.device("cpu")
        zn = torch.zeros((2, n_a), device=dd)
        lon = torch.full((2, n_a), -0.1, device=dd)
        hin = torch.full((2, n_a), 0.1, device=dd)
        lon[0, 0] = float("nan")
        fn = torch.zeros((1,), device=dd, dtype=torch.int32)
        wn = fused_box_neutral_kkt_proj_fp32(
            zn, lon, hin, check_finite=False, strict_feasibility=True, out_err_flag=fn, backend=be
        )
        assert (int(fn.item()) & 1) == 1, f"N={n_a} [{be}]: NaN bound missed under strict=True"
        assert bool(torch.isnan(wn[0]).all().item()), f"N={n_a} [{be}]: expected NaN sentinel"
        assert bool(torch.isfinite(wn[1]).all().item()), f"N={n_a} [{be}]: clean row corrupted"

    # 4. Live CUDA Graph capture on N=4097 and n_assets=0 (both valid & faulting rows, 0 syncs!)
    for n_a in (4097, 0):
        zg = torch.zeros((2, n_a), device=dev)
        log = torch.full((2, n_a), -0.1, device=dev)
        hig = torch.full((2, n_a), 0.1, device=dev)
        gc_t = torch.tensor([1.0, -0.5], device=dev)  # bit 4 fault on row 1
        fg = torch.zeros((1,), device=dev, dtype=torch.int32)
        _ = fused_box_neutral_kkt_proj_fp32(
            zg, log, hig, gross_cap=gc_t, out_err_flag=fg, backend="triton"
        )
        torch.cuda.synchronize()
        fg.zero_()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            wo = fused_box_neutral_kkt_proj_fp32(
                zg, log, hig, gross_cap=gc_t, out_err_flag=fg, backend="triton"
            )
        cg.replay()
        torch.cuda.synchronize()
        assert (int(fg.item()) & 4) == 4, f"CUDAGraph N={n_a}: expected bit 4, got {fg.item()}"
        assert wo.shape == (2, n_a), f"CUDAGraph N={n_a}: unexpected shape {tuple(wo.shape)}"


def test_c4_p2_runtime_device_str_import_isolation_caches_and_zero_src_asserts() -> None:
    """Close CARBON-C4A-P2-1, CARBON-C4A-P2-2, C4A-P2-4, & C4A-P2-5."""
    import ast
    import pathlib
    import subprocess
    import sys

    from mars_titan.v15.families import unified_horizon_head as uhh
    from mars_titan.v15.kernels import triton_v15_decision_kernels as tdec
    from mars_titan.v15.kernels import triton_v15_fe_and_targets as tfe
    from mars_titan.v15.kernels import triton_v15_ssa_kernels as tssa

    enforce_strict_ieee_fp32()
    # 1. Plain str device accepted; str subclass and non-str rejected with TypeError
    tssa.assert_strict_ieee_fp32_runtime("cpu")
    tssa.assert_strict_ieee_fp32_runtime("cuda")

    class _StrSub(str):
        pass

    for bad_dev in (_StrSub("cpu"), 123, object()):
        with pytest.raises(TypeError, match="device must be"):
            tssa.assert_strict_ieee_fp32_runtime(bad_dev)  # type: ignore[arg-type]

    # 2. Mirrored canonical quantile constants match unified_horizon_head identically
    assert tdec.CANONICAL_QUANTILE_LEVELS == uhh.CANONICAL_QUANTILE_LEVELS, (
        "decision CANONICAL_QUANTILE_LEVELS drifted from unified_horizon_head"
    )
    assert tfe.CANONICAL_QUANTILE_LEVELS == uhh.CANONICAL_QUANTILE_LEVELS, (
        "fe CANONICAL_QUANTILE_LEVELS drifted from unified_horizon_head"
    )
    assert (
        tdec.compute_canonical_quadrature_weights() == uhh.compute_canonical_quadrature_weights()
    ), "decision quadrature weights drifted from unified_horizon_head"
    assert (
        tfe.compute_canonical_quadrature_weights() == uhh.compute_canonical_quadrature_weights()
    ), "fe quadrature weights drifted from unified_horizon_head"

    # 3. Fresh subprocess import of ALL 4 kernel modules leaves cudnn.allow_tf32 untouched
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    src_dir = str(repo_root / "src")
    for mod in (
        "mars_titan.v15.kernels.triton_v15_ssa_kernels",
        "mars_titan.v15.kernels.triton_v15_geometry_kernels",
        "mars_titan.v15.kernels.triton_v15_decision_kernels",
        "mars_titan.v15.kernels.triton_v15_fe_and_targets",
    ):
        probe = (
            f"import sys; sys.path.insert(0, {src_dir!r}); import torch; "
            f"b = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32); "
            f"import {mod}; "
            f"a = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32); "
            f"assert a == b, f'mutated {{b}} -> {{a}}'"
        )
        res = subprocess.run([sys.executable, "-B", "-c", probe], capture_output=True, text=True)
        assert res.returncode == 0, f"Import of {mod} mutated TF32 state: {res.stderr}"

    # 4. Canonical cuda vs cuda:0 cache keys + LRU cap on _CRPS_OMEGA_CACHE
    if torch.cuda.is_available():
        d_unidx = torch.device("cuda")
        d_idx0 = torch.device(f"cuda:{torch.cuda.current_device()}")
        assert (
            tdec._get_crps_omega_tables(d_unidx, tdec.CANONICAL_QUANTILE_LEVELS)[0].data_ptr()
            == tdec._get_crps_omega_tables(d_idx0, tdec.CANONICAL_QUANTILE_LEVELS)[0].data_ptr()
        ), "cuda vs cuda:0 created duplicate _CRPS_OMEGA_CACHE entry"
        assert tdec._get_dummy_i8(d_unidx).data_ptr() == tdec._get_dummy_i8(d_idx0).data_ptr(), (
            "cuda vs cuda:0 created duplicate _DUMMY_I8_CACHE entry"
        )
        assert (
            tssa._get_ssa_dummy(d_unidx, "mask").data_ptr()
            == tssa._get_ssa_dummy(d_idx0, "mask").data_ptr()
        ), "cuda vs cuda:0 created duplicate _SSA_DUMMY_CACHE entry"
    for idx in range(80):
        eps = 1e-4 * (idx + 1)
        taus = tuple(round(0.05 + eps + 0.04 * j, 8) for j in range(19))
        tdec._get_crps_omega_tables(torch.device("cpu"), taus)
    assert len(tdec._CRPS_OMEGA_CACHE) <= tdec._CRPS_OMEGA_CACHE_MAXSIZE, (
        f"_CRPS_OMEGA_CACHE exceeded cap: {len(tdec._CRPS_OMEGA_CACHE)}"
    )

    # 5. Zero ast.Assert across all 4 owned src/ kernel modules
    for name in (
        "triton_v15_decision_kernels.py",
        "triton_v15_ssa_kernels.py",
        "triton_v15_geometry_kernels.py",
        "triton_v15_fe_and_targets.py",
    ):
        fp = repo_root / "src" / "mars_titan" / "v15" / "kernels" / name
        tree = ast.parse(fp.read_text(encoding="utf-8"), str(fp))
        hits = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert not hits, f"{name} still contains ast.Assert at lines {hits}"


def test_c4_p3_k4_out_err_flag_substorage_and_dlpack_alias_rejected() -> None:
    """Close C4A-P2-R1: reject shifted sub-storage and DLPack out_err_flag aliases."""
    enforce_strict_ieee_fp32()
    devices: list[tuple[torch.device, str, tuple[int, ...]]] = [
        (torch.device("cpu"), "cpu", (16,)),
    ]
    if torch.cuda.is_available():
        devices.append((torch.device("cuda"), "triton", (16, 4097)))

    for dev, backend, sizes in devices:
        for n_assets in sizes:
            z = torch.linspace(-0.2, 0.2, 2 * n_assets, device=dev, dtype=torch.float32).reshape(
                2, n_assets
            )
            lo = torch.full_like(z, -0.5)
            hi = torch.full_like(z, 0.5)
            z_snap = z.clone()
            lo_snap = lo.clone()

            # 1. Shifted sub-storage (different storage.data_ptr(), overlapping virtual address!)
            sub_stor = z.untyped_storage()[16:]
            flag_sub = torch.empty(0, dtype=torch.int32, device=dev).set_(sub_stor, 0, (1,), (1,))
            with pytest.raises(ValueError, match="out_err_flag must not alias"):
                fused_box_neutral_kkt_proj_fp32(
                    z,
                    lo,
                    hi,
                    target_sum=0.0,
                    gross_cap=1.0,
                    out_err_flag=flag_sub,
                    backend=backend,
                )
            assert torch.equal(z, z_snap), f"Shifted sub-storage mutated z on {dev} N={n_assets}"

            # 2. DLPack re-wrapped interior slice of z and lo
            flag_dl_z = torch.from_dlpack(z[1, :1]).view(torch.int32)
            with pytest.raises(ValueError, match="out_err_flag must not alias"):
                fused_box_neutral_kkt_proj_fp32(
                    z,
                    lo,
                    hi,
                    target_sum=0.0,
                    gross_cap=1.0,
                    out_err_flag=flag_dl_z,
                    backend=backend,
                )
            assert torch.equal(z, z_snap), f"DLPack z alias mutated z on {dev} N={n_assets}"

            flag_dl_lo = torch.from_dlpack(lo[1, :1]).view(torch.int32)
            with pytest.raises(ValueError, match="out_err_flag must not alias"):
                fused_box_neutral_kkt_proj_fp32(
                    z,
                    lo,
                    hi,
                    target_sum=0.0,
                    gross_cap=1.0,
                    out_err_flag=flag_dl_lo,
                    backend=backend,
                )
            assert torch.equal(lo, lo_snap), f"DLPack lo alias mutated lo on {dev} N={n_assets}"

            # 3. Disjoint slice of an enlarged backing buffer is accepted
            buf = torch.zeros(2 * n_assets + 4, device=dev, dtype=torch.float32)
            z_part = buf[: 2 * n_assets].view(2, n_assets).copy_(z_snap)
            flag_disjoint = torch.from_dlpack(buf[2 * n_assets : 2 * n_assets + 1]).view(
                torch.int32
            )
            flag_disjoint.zero_()
            w_out = fused_box_neutral_kkt_proj_fp32(
                z_part,
                lo,
                hi,
                target_sum=0.0,
                gross_cap=1.0,
                out_err_flag=flag_disjoint,
                backend=backend,
            )
            assert int(flag_disjoint.item()) == 0, (
                f"Disjoint out_err_flag reported fault on valid {dev} N={n_assets}: "
                f"{int(flag_disjoint.item())}"
            )
            assert bool(torch.isfinite(w_out).all().item()), (
                f"Non-finite KKT output on disjoint flag {dev} N={n_assets}"
            )


def test_c4_p3_k6_subnormal_preserve_radius_true_finite_bwd() -> None:
    """Close C4A-P2-R2: finite subnormal K6 backward with preserve_radius=True on CPU & CUDA."""
    enforce_strict_ieee_fp32()
    f32_sub = float(torch.tensor(1.0, dtype=torch.float32).nextafter(torch.tensor(0.0)).item())
    # Smallest positive binary32 subnormal 2^-149 ~= 1.401298e-45
    min_sub = float(torch.tensor(0.0, dtype=torch.float32).nextafter(torch.tensor(1.0)).item())
    assert min_sub > 0.0 and min_sub < f32_sub, "Expected valid binary32 min subnormal"
    h_cases = [
        (1e-40, 0.0),
        (min_sub, 0.0),
        (-min_sub, 0.0),
        (0.0, min_sub),
    ]
    d_cases = [
        (0.1, 0.0),
        (1.0, 0.0),
        (1.0, 1e-40),
        (-3.4e38, 0.0),
    ]
    h_vals = torch.tensor([hc for hc in h_cases for _ in d_cases], dtype=torch.float32)  # [16, 2]
    d_vals = torch.tensor([dc for _ in h_cases for dc in d_cases], dtype=torch.float32)  # [16, 2]
    g_vals = torch.tensor([[0.0, 1.0]] * h_vals.shape[0], dtype=torch.float32)

    hc_in = h_vals.clone().requires_grad_(True)
    dc_in = d_vals.clone().requires_grad_(True)
    yc = fused_f2_so2_retract_fp32(
        hc_in, dc_in, preserve_radius=True, check_finite=True, backend="cpu"
    )
    yc.backward(g_vals)
    assert hc_in.grad is not None and bool(torch.isfinite(hc_in.grad).all().item()), (
        f"CPU K6 subnormal preserve_radius=True produced non-finite h.grad: {hc_in.grad}"
    )
    assert dc_in.grad is not None and bool(torch.isfinite(dc_in.grad).all().item()), (
        f"CPU K6 subnormal preserve_radius=True produced non-finite d.grad: {dc_in.grad}"
    )

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        hg_in = h_vals.to(dev).requires_grad_(True)
        dg_in = d_vals.to(dev).requires_grad_(True)
        yg = fused_f2_so2_retract_fp32(
            hg_in, dg_in, preserve_radius=True, check_finite=True, backend="triton"
        )
        yg.backward(g_vals.to(dev))
        assert hg_in.grad is not None and bool(torch.isfinite(hg_in.grad).all().item()), (
            f"CUDA K6 subnormal preserve_radius=True produced non-finite h.grad: {hg_in.grad}"
        )
        assert dg_in.grad is not None and bool(torch.isfinite(dg_in.grad).all().item()), (
            f"CUDA K6 subnormal preserve_radius=True produced non-finite d.grad: {dg_in.grad}"
        )
        assert torch.equal(yg.cpu(), yc), "CUDA vs CPU K6 subnormal fwd mismatch"
        assert torch.equal(hg_in.grad.cpu(), hc_in.grad), (
            f"CUDA vs CPU K6 subnormal h.grad mismatch: "
            f"max={(hg_in.grad.cpu() - hc_in.grad).abs().max().item():.3e}"
        )
        assert torch.equal(dg_in.grad.cpu(), dc_in.grad), (
            f"CUDA vs CPU K6 subnormal d.grad mismatch: "
            f"max={(dg_in.grad.cpu() - dc_in.grad).abs().max().item():.3e}"
        )


def test_c4_p3_k5_extreme_k_eps_and_yaad_delta_i64_bitcast() -> None:
    """Close C4A-P2-R3: exact binary64 K_EPS_BITS / DELTA_SCALAR_BITS outside binary32 range."""
    if not torch.cuda.is_available():
        return
    enforce_strict_ieee_fp32()
    dev = torch.device("cuda")
    bsz, n_heads, seq_len, dim = 1, 1, 2, 16
    min_sub = float(torch.tensor(0.0, dtype=torch.float32).nextafter(torch.tensor(1.0)).item())

    # 1. k=0, k_eps=1e-50 (< FLT_TRUE_MIN ~= 1.4e-45): previously flushed to 0 -> 0/0 = NaN!
    q = torch.ones((bsz, n_heads, seq_len, dim), device=dev, dtype=torch.float32)
    k_zero = torch.zeros_like(q, requires_grad=True)
    v = torch.ones_like(q, requires_grad=True)
    alpha = torch.full((bsz, n_heads, seq_len), 0.9, device=dev, dtype=torch.float32)
    beta = torch.full((bsz, n_heads, seq_len), 0.5, device=dev, dtype=torch.float32)
    o_z, _ = fused_gated_deltanet_yaad_fp32(
        q, k_zero, v, alpha, beta, k_eps=1e-50, yaad_delta=1.0, backend="triton"
    )
    o_z.sum().backward()
    assert bool(torch.isfinite(o_z).all().item()) and float(o_z.abs().max().item()) == 0.0, (
        f"Expected exact 0.0 output for k=0, k_eps=1e-50, got {o_z}"
    )
    assert k_zero.grad is not None and bool(torch.isfinite(k_zero.grad).all().item()), (
        f"Expected finite k.grad for k=0, k_eps=1e-50, got {k_zero.grad}"
    )

    # 2. Subnormal k=min_sub (1.401e-45), k_eps=1e-50: match FP64 reference in fwd & bwd!
    k_sub_g = torch.full_like(q, min_sub).detach().requires_grad_(True)
    o_sub_g, _ = fused_gated_deltanet_yaad_fp32(
        q, k_sub_g, v.detach(), alpha, beta, k_eps=1e-50, yaad_delta=1.0, backend="triton"
    )
    o_sub_g.sum().backward()
    k_sub_r = torch.full_like(q, min_sub).detach().cpu().requires_grad_(True)
    o_sub_r, _ = gated_deltanet_yaad_fp64_reference(
        q.cpu(), k_sub_r, v.detach().cpu(), alpha.cpu(), beta.cpu(), k_eps=1e-50, yaad_delta=1.0
    )
    o_sub_r.sum().backward()
    assert bool(torch.isfinite(o_sub_g).all().item()), (
        "Non-finite K5 fwd for k=min_sub, k_eps=1e-50"
    )
    assert torch.allclose(o_sub_g.cpu().double(), o_sub_r, rtol=1e-5, atol=1e-30), (
        f"K5 subnormal k_eps=1e-50 fwd mismatch: got {o_sub_g.cpu()[0, 0, 0, 0].item():.6e} "
        f"vs ref {o_sub_r[0, 0, 0, 0].item():.6e}"
    )
    assert k_sub_g.grad is not None and k_sub_r.grad is not None, "Missing k.grad"
    assert torch.allclose(
        k_sub_g.grad.cpu().double(), k_sub_r.grad.double(), rtol=1e-4, atol=1e-12
    ), (
        f"K5 subnormal k_eps=1e-50 dk mismatch: "
        f"max={(k_sub_g.grad.cpu().double() - k_sub_r.grad.double()).abs().max().item():.3e}"
    )

    # 3. yaad_delta in {1e40, 1e100} (> FLT_MAX ~= 3.4e38): previously overflowed to +inf -> NaN!
    for big_delta in (1e40, 1e100):
        kg = torch.linspace(0.1, 0.5, dim, device=dev, dtype=torch.float32).view(1, 1, 1, dim)
        kg = kg.expand_as(q).clone().requires_grad_(True)
        vg = (torch.ones_like(q) * 0.5).requires_grad_(True)
        og, _ = fused_gated_deltanet_yaad_fp32(
            q, kg, vg, alpha, beta, k_eps=1e-6, yaad_delta=big_delta, backend="triton"
        )
        og.sum().backward()
        kr = kg.detach().cpu().clone().requires_grad_(True)
        vr = vg.detach().cpu().clone().requires_grad_(True)
        or_, _ = gated_deltanet_yaad_fp64_reference(
            q.cpu(), kr, vr, alpha.cpu(), beta.cpu(), k_eps=1e-6, yaad_delta=big_delta
        )
        or_.sum().backward()
        assert bool(torch.isfinite(og).all().item()), f"Non-finite K5 fwd at delta={big_delta}"
        assert torch.allclose(og.cpu().double(), or_, rtol=1e-5, atol=1e-6), (
            f"K5 fwd mismatch at delta={big_delta}: "
            f"max={(og.cpu().double() - or_).abs().max().item():.3e}"
        )
        assert kg.grad is not None and kr.grad is not None and vg.grad is not None, (
            f"Missing grads at delta={big_delta}"
        )
        assert bool(torch.isfinite(kg.grad).all().item()), f"Non-finite dk at delta={big_delta}"
        assert bool(torch.isfinite(vg.grad).all().item()), f"Non-finite dv at delta={big_delta}"
        assert torch.allclose(kg.grad.cpu().double(), kr.grad.double(), rtol=1e-5, atol=1e-5), (
            f"K5 dk mismatch at delta={big_delta}"
        )
        assert vr.grad is not None and torch.allclose(
            vg.grad.cpu().double(), vr.grad.double(), rtol=1e-5, atol=1e-5
        ), f"K5 dv mismatch at delta={big_delta}"

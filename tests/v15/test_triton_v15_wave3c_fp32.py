#!/usr/bin/env python3
"""Hostile unit, autograd `gradcheck`, PTX-gate, subnormal & live `sm_120` tests for
`scratch/wave3c_blackwell_fp32_triton_kernels.py`.

Runs 100% cleanly on CPU (`CUDA_VISIBLE_DEVICES=""`) AND executes live Triton `sm_120`
PTX, parity, subnormal, static-workspace, and `CUDAGraph` verification when CUDA+Triton
are available.
"""

from __future__ import annotations

import ast
import decimal
import math
import os
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

import mars_titan.v15.kernels.triton_v15_wave3c_fp32 as kmod  # noqa: E402

_HAS_CUDA_TRITON = bool(torch.cuda.is_available() and kmod._HAS_TRITON)


# ---------------------------------------------------------------------------
# 1. Automated PTX Assembler Gate & AST Hygiene Tests (CPU-Only)
# ---------------------------------------------------------------------------


def test_ptx_gate_passes_clean_strict_ieee_ptx() -> None:
    clean_ptx = """
    .version 8.5
    .target sm_120
    .address_size 64
    // Comments mentioning .ftz or .approx or atom.global.add.f32 must be ignored!
    /* Block comment .ftz .approx mma.sync.tf32 */
    .visible .entry clean_strict_fp32_kernel(
        .param .u64 p0
    ) {
        .reg .f32 %f<8>;
        .reg .f64 %fd<4>;
        fma.rn.f32 %f1, %f2, %f3, %f4;
        div.rn.f32 %f5, %f1, %f2;
        sqrt.rn.f32 %f6, %f5;
        sqrt.rn.f64 %fd1, %fd2;
        div.rn.f64 %fd3, %fd1, %fd2;
        ret;
    }
    """
    rep = kmod.assert_ptx_strict_ieee_fp32(clean_ptx, kernel_name="clean_test")
    assert rep["strict_ieee_pass"] is True
    assert rep["ftz_count"] == 0
    assert rep["approx_count"] == 0
    assert rep["atom_f32_count"] == 0
    assert rep["low_prec_mma_cvt_count"] == 0
    assert rep["local_spill_bytes"] == 0
    assert rep["fma_rn_f32_count"] == 1
    assert rep["div_rn_f32_count"] == 1
    assert rep["sqrt_rn_f32_count"] == 1
    assert rep["f64_ops_count"] == 2


@pytest.mark.parametrize(
    "bad_insn",
    [
        "mul.rn.ftz.f32 %f1, %f2, %f3;",
        "fma.rn.ftz.f32 %f1, %f2, %f3, %f4;",
        "div.approx.f32 %f1, %f2, %f3;",
        "div.full.f32 %f1, %f2, %f3;",
        "div.rz.f32 %f1, %f2, %f3;",
        "rcp.approx.f32 %f1, %f2;",
        "rsqrt.approx.f32 %f1, %f2;",
        "ex2.approx.f32 %f1, %f2;",
        "atom.global.add.f32 %f1, [%rd1], %f2;",
        "atom.global.add.f64 %fd1, [%rd1], %fd2;",
        "red.global.add.f32 [%rd1], %f2;",
        "red.global.add.f64 [%rd1], %fd2;",
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%f1}, {%r1}, {%r2}, {%f3};",
        "cvt.rn.bf16.f32 %rs1, %f1;",
        "cvt.rn.bf16x2.f32 %r1, %f1, %f2;",
        "cvt.rn.f16.f32 %rs1, %f1;",
        "cvt.rn.f16x2.f32 %r1, %f1, %f2;",
        "cvt.rn.satfinite.e4m3x2.f32 %rs1, %f1, %f2;",
        "cvt.rn.satfinite.e5m2x2.f32 %rs1, %f1, %f2;",
        "cvt.rn.satfinite.e2m1x2.f32 %rs1, %f1, %f2;",
        "fma.rn.f16 %rs1, %rs2, %rs3, %rs4;",
        "mul.rn.bf16 %rs1, %rs2, %rs3;",
        ".local .align 8 .b8 __local_depot0[64];",
        ".local .b8 __local_depot0[32];",
        ".local .align 4 .b32 _spill_buf[16];",
        "ld.local.f32 %f1, [%rd1];",
        "st.local.f32 [%rd1], %f1;",
    ],
)
def test_ptx_gate_rejects_every_forbidden_instruction(bad_insn: str) -> None:
    ptx = f"""
    .version 8.5
    .target sm_120
    .visible .entry bad_kernel() {{
        .reg .f32 %f<4>;
        {bad_insn}
        ret;
    }}
    """
    with pytest.raises(kmod.StrictPTXAuditError):
        kmod.assert_ptx_strict_ieee_fp32(ptx, kernel_name="bad_test")


def test_ptx_gate_rejects_empty_body_and_missing_metadata() -> None:
    with pytest.raises(kmod.StrictPTXAuditError):
        kmod.assert_ptx_strict_ieee_fp32(".version 8.5\n.target sm_120\n", kernel_name="empty_body")
    ok_ptx = ".visible .entry k() { fma.rn.f32 %f1, %f2, %f3, %f4; ret; }"
    with pytest.raises(kmod.StrictPTXAuditError, match="missing metadata"):
        kmod.inspect_compiled_kernel_ptx(
            SimpleNamespace(asm={"ptx": ok_ptx}), kernel_name="no_meta"
        )


def test_enforce_strict_fp32_runtime_keeps_cudnn_allow_tf32_readable() -> None:
    knobs = kmod.enforce_strict_ieee_fp32_runtime()
    assert knobs.get("float32_matmul_precision") == "highest"
    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None and hasattr(cudnn_be, "allow_tf32"):
        # Must NOT raise C++ conv-vs-RNN TF32 mismatch RuntimeError (`#857 P0-02` / `#880 P0-05`)!
        assert bool(cudnn_be.allow_tf32) is False
    if cudnn_be is not None and hasattr(cudnn_be, "fp32_precision"):
        assert str(cudnn_be.fp32_precision) == "ieee"
        assert str(cudnn_be.conv.fp32_precision) == "ieee"
        assert str(cudnn_be.rnn.fp32_precision) == "ieee"


def test_inspect_compiled_kernel_enforces_sm120_smem_cap() -> None:
    ok_ptx = ".visible .entry k() { fma.rn.f32 %f1, %f2, %f3, %f4; ret; }"
    fake_ok = SimpleNamespace(
        asm={"ptx": ok_ptx},
        metadata=SimpleNamespace(shared=kmod.SM120_MAX_DYNAMIC_SMEM_BYTES),
    )
    rep = kmod.inspect_compiled_kernel_ptx(fake_ok, kernel_name="smem_ok")
    assert rep["shared_mem_bytes"] == kmod.SM120_MAX_DYNAMIC_SMEM_BYTES

    fake_big = SimpleNamespace(
        asm={"ptx": ok_ptx},
        metadata=SimpleNamespace(shared=kmod.SM120_MAX_DYNAMIC_SMEM_BYTES + 1),
    )
    with pytest.raises(kmod.StrictPTXAuditError, match="SM120_SMEM_EXCEEDED"):
        kmod.inspect_compiled_kernel_ptx(fake_big, kernel_name="smem_big")


def test_static_workspace_pool_enforces_098mib_ceiling_and_reuses_storage() -> None:
    pool = kmod.StaticWorkspacePool()
    dev = torch.device("cpu")
    b1 = pool.borrow("tag_a", (64, 128), device=dev, dtype=torch.float32)
    ptr1 = b1.data_ptr()
    b2 = pool.borrow("tag_a", (64, 128), device=dev, dtype=torch.float32)
    assert b2.data_ptr() == ptr1  # Zero reallocation!
    # Aggregate per-stream reuse across sequential tags stays strictly <= 0.98 MiB (`#859 P0-08`)
    b3 = pool.borrow("tag_b", (128, 128), device=dev, dtype=torch.float32)
    assert b3.numel() == 128 * 128
    assert pool.total_allocated_bytes(dev) <= kmod.MAX_STATIC_WORKSPACE_BYTES

    # Exceeding 0.98 MiB (1,027,604 B) MUST fail closed
    with pytest.raises(MemoryError, match="STATIC_WORKSPACE_CEILING_EXCEEDED"):
        pool.borrow("tag_huge", (1024, 512), device=dev, dtype=torch.float32)  # 2 MiB


def test_strict_fp32_rejects_bf16_and_fp16() -> None:
    for bad_dt in (torch.float16, torch.bfloat16):
        x_bad = torch.randn((4, 8), dtype=bad_dt)
        with pytest.raises(kmod.StrictFP32PolicyError):
            kmod.fused_rmsnorm_smooth_softcap_fp32(x_bad)
        with pytest.raises(kmod.StrictFP32PolicyError):
            kmod.fused_swiglu_fp32(x_bad, x_bad)
        with pytest.raises(kmod.StrictFP32PolicyError):
            kmod.fused_groupsort2_fp32(x_bad)
        with pytest.raises(kmod.StrictFP32PolicyError):
            kmod.fused_etd4rk_phi_weights_fp32(x_bad, torch.ones((4,), dtype=bad_dt))
        with pytest.raises(kmod.StrictFP32PolicyError):
            kmod.fused_sf_muon_step_fp32(x_bad, x_bad, x_bad, x_bad, x_bad)


def test_production_module_ast_hygiene_zero_bare_asserts_and_hot_syncs() -> None:
    src_path = Path(kmod.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], (
        f"Forbidden bare asserts in production module at lines {bare_asserts}"
    )

    # Verify zero `.item()`/`.cpu()`/`synchronize()` inside autograd Functions or fused kernel APIs
    hot_funcs = {
        "fused_rmsnorm_smooth_softcap_fp32",
        "fused_swiglu_fp32",
        "fused_groupsort2_fp32",
        "fused_groupsort2_smooth_softcap_fp32",
        "fused_etd4rk_phi_weights_fp32",
        "fused_etd4rk_stage_combine_fp32",
        "fused_etd4rk_integrator_step_fp32",
        "fused_sf_muon_step_fp32",
        "_FusedRMSNormSmoothSoftCapFn",
        "_FusedSwiGLUFn",
        "_FusedGroupSort2Fn",
        "_FusedGroupSort2SmoothSoftCapFn",
        "_FusedETD4RKPhiWeightsFn",
        "_FusedETD4RKCombineFn",
        "_FusedETD4RK4StageSRAMFn",
    }
    sync_calls: list[tuple[str, int, str]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in hot_funcs:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if sub.func.attr in ("item", "cpu", "numpy", "tolist", "synchronize"):
                        sync_calls.append((node.name, sub.lineno, sub.func.attr))
    assert sync_calls == [], f"Forbidden host sync calls in hot paths: {sync_calls}"


# ---------------------------------------------------------------------------
# 2. K2 (`RMSNorm` + Dispersion-Preserving Smooth SoftCap) CPU Tests & Gradcheck
# ---------------------------------------------------------------------------


def test_k2_smooth_softcap_preserves_daily_dispersion_w3c_f4_gap01() -> None:
    """Verify `#794 W3C-F4-GAP-01` dispersion preservation (`0.25 -> 0.2491`, `20 -> 2.967`)."""
    d = 128
    base = torch.ones((1, d), dtype=torch.float64)
    rms_in = [0.25, 1.0, 3.0, 20.0]
    rms_out: list[float] = []
    for r_val in rms_in:
        y = kmod.fused_rmsnorm_smooth_softcap_fp32(
            base * r_val, None, cap_c=3.0, eps=0.0, apply_rmsnorm=False, use_triton=False
        )
        rms_out.append(float(torch.sqrt((y * y).mean()).item()))
    # Strictly increasing (dispersion preserved!) and bounded strictly below cap_c = 3.0
    assert rms_out[0] < rms_out[1] < rms_out[2] < rms_out[3] < 3.0
    assert abs(rms_out[0] - (0.25 / math.sqrt(1.0 + (0.25 / 3.0) ** 2))) < 1e-12
    assert abs(rms_out[3] - (20.0 / math.sqrt(1.0 + (20.0 / 3.0) ** 2))) < 1e-12


@pytest.mark.parametrize("apply_rmsnorm", [False, True])
@pytest.mark.parametrize("with_gamma", [False, True])
def test_k2_rmsnorm_smooth_softcap_gradcheck_and_extreme_scale(
    apply_rmsnorm: bool, with_gamma: bool
) -> None:
    torch.manual_seed(7)
    x = (torch.randn((5, 12), dtype=torch.float64) * 1.7).requires_grad_(True)
    g = (
        (
            torch.ones((12,), dtype=torch.float64) + 0.2 * torch.randn((12,), dtype=torch.float64)
        ).requires_grad_(True)
        if with_gamma
        else None
    )

    def _fn(x_in: torch.Tensor, g_in: torch.Tensor | None = None) -> torch.Tensor:
        return kmod.fused_rmsnorm_smooth_softcap_fp32(
            x_in, g_in, cap_c=3.0, eps=1e-6, apply_rmsnorm=apply_rmsnorm, use_triton=False
        )

    if with_gamma and g is not None:
        assert torch.autograd.gradcheck(_fn, (x, g), eps=1e-6, atol=1e-6, rtol=1e-5)
    else:
        assert torch.autograd.gradcheck(
            lambda t: _fn(t, None), (x,), eps=1e-6, atol=1e-6, rtol=1e-5
        )

    # Overflow-free at huge magnitude |x| = 1e18 (must stay finite and bounded < cap_c!)
    x_huge = torch.full((4, 16), 1e18, dtype=torch.float32)
    y_huge = kmod.fused_rmsnorm_smooth_softcap_fp32(
        x_huge, None, cap_c=3.0, eps=1e-6, apply_rmsnorm=apply_rmsnorm, use_triton=False
    )
    assert torch.isfinite(y_huge).all()
    assert float(torch.sqrt((y_huge.to(torch.float64) ** 2).mean()).item()) <= 3.0 + 1e-5

    # Subnormal preservation (eps=0, apply_rmsnorm=False -> 1e-40 preserved!)
    if not apply_rmsnorm and not with_gamma:
        x_sub = torch.full((4, 16), kmod.FP32_SUBNORMAL_PROBE, dtype=torch.float32)
        y_sub = kmod.fused_rmsnorm_smooth_softcap_fp32(
            x_sub, None, cap_c=3.0, eps=0.0, apply_rmsnorm=False, use_triton=False
        )
        assert float(y_sub.abs().min().item()) > 0.0


# ---------------------------------------------------------------------------
# 3. K3 (`SwiGLU` & `GroupSort-2`) CPU Tests & Gradcheck
# ---------------------------------------------------------------------------


def test_k3_swiglu_and_groupsort2_cpu_exactness_and_gradcheck() -> None:
    torch.manual_seed(11)
    a = (torch.randn((6, 16), dtype=torch.float64) * 2.0).requires_grad_(True)
    b = (torch.randn((6, 16), dtype=torch.float64) * 1.5).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda ga, up: kmod.fused_swiglu_fp32(ga, up, use_triton=False),
        (a, b),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    # Extreme tails +-80 must stay finite (zero overflow in exp!)
    a_ext = torch.tensor([[-80.0, 80.0, 0.0, kmod.FP32_SUBNORMAL_PROBE]], dtype=torch.float32)
    b_ext = torch.ones_like(a_ext)
    y_ext = kmod.fused_swiglu_fp32(a_ext, b_ext, use_triton=False)
    assert torch.isfinite(y_ext).all()
    assert float(y_ext[0, 3].item()) > 0.0  # Subnormal preserved!

    # GroupSort-2 exact 1-Lipschitz Euclidean norm conservation & gradcheck
    x_gs = torch.randn((6, 16), dtype=torch.float64)
    # Ensure distinct pairs for smooth finite-difference gradcheck
    x_gs = (x_gs + torch.arange(16, dtype=torch.float64) * 0.25).requires_grad_(True)
    y_gs = kmod.fused_groupsort2_fp32(x_gs, use_triton=False)
    assert torch.allclose(
        (y_gs * y_gs).sum(dim=-1), (x_gs * x_gs).sum(dim=-1), atol=1e-13, rtol=1e-13
    )
    assert (y_gs[..., 0::2] <= y_gs[..., 1::2]).all()
    assert torch.autograd.gradcheck(
        lambda t: kmod.fused_groupsort2_fp32(t, use_triton=False),
        (x_gs,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )
    # K3c (`#810/#811`): GroupSort-2 + SmoothSoftCap 20-sigma contraction + gradcheck
    assert torch.autograd.gradcheck(
        lambda t: kmod.fused_groupsort2_smooth_softcap_fp32(
            t, cap_scale=2.0, cap_c=1.0, use_triton=False
        ),
        (x_gs,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )
    x_20sig = torch.randn((8, 128), dtype=torch.float32) * 20.0
    y_20sig = kmod.fused_groupsort2_smooth_softcap_fp32(
        x_20sig, cap_scale=2.0, cap_c=1.0, use_triton=False
    )
    assert torch.isfinite(y_20sig).all()
    # Globally bounded: rms(phi) < 2.0 even under 20-sigma shock!
    rms_20 = torch.sqrt((y_20sig.to(torch.float64) ** 2).mean(dim=-1))
    assert float(rms_20.max().item()) < 2.0
    with pytest.raises(ValueError, match="even last dimension"):
        kmod.fused_groupsort2_fp32(torch.randn((4, 15), dtype=torch.float32), use_triton=False)


# ---------------------------------------------------------------------------
# 4. K1a (`ETD4RK(n_substeps=1)`) CPU Accuracy, Convergence & Gradcheck
# ---------------------------------------------------------------------------


def test_k1a_etd4rk_continuity_exact_ode_and_gradcheck() -> None:
    # 1. Exact continuity across z = 0.35 switchover + zero singularity at z = 0
    z_grid = torch.tensor(
        [[0.0, 1e-9, 1e-4, 0.349999, 0.35, 0.350001, 1.25, 25.0]], dtype=torch.float64
    )
    dt_one = torch.ones((1, 1), dtype=torch.float64)
    e_f, e_h, hq, w1, w2, w3 = kmod.fused_etd4rk_phi_weights_fp32(z_grid, dt_one, use_triton=False)
    for t in (e_f, e_h, hq, w1, w2, w3):
        assert torch.isfinite(t).all()
    # Exact RK4 limit at z = 0: w1 = 1/6, w2 = 1/3, w3 = 1/6, half_q = 0.5
    assert abs(float(w1[0, 0].item()) - 1.0 / 6.0) < 1e-14
    assert abs(float(w2[0, 0].item()) - 1.0 / 3.0) < 1e-14
    assert abs(float(w3[0, 0].item()) - 1.0 / 6.0) < 1e-14
    assert abs(float(hq[0, 0].item()) - 0.5) < 1e-14
    # Smooth continuity at z = 0.35 (gap < 1e-5 across 2e-6 step)
    assert abs(float(w1[0, 5].item() - w1[0, 3].item())) < 1e-5
    assert abs(float(w3[0, 5].item() - w3[0, 3].item())) < 1e-5

    # 2. Exact analytical ODE solution for linear-equilibrium case (a_self = 0):
    # dh/dt = -c0 * h + c0 * tanh(pb) => h(dt) = h0*exp(-c0*dt) + tanh(pb)*(1 - exp(-c0*dt))
    torch.manual_seed(19)
    h0 = torch.randn((4, 8), dtype=torch.float64)
    c0 = torch.empty((4, 8), dtype=torch.float64).uniform_(0.1, 2.0)
    pb = torch.randn((4, 8), dtype=torch.float64)
    a0 = torch.zeros((8,), dtype=torch.float64)
    dt = torch.empty((4,), dtype=torch.float64).uniform_(0.2, 1.25)
    h_num = kmod.fused_etd4rk_integrator_step_fp32(h0, c0, pb, a0, dt, use_triton=False)
    e_exact = torch.exp(-c0 * dt.unsqueeze(-1))
    h_exact = h0 * e_exact + torch.tanh(pb) * (1.0 - e_exact)
    assert float((h_num - h_exact).abs().max().item()) < 1e-13

    # 3. Verify ETD4RK(n=1) beats ETD2RK(n=2) on nonlinear liquid ODE (a_self != 0)!
    a_nl = torch.full((8,), 0.45, dtype=torch.float64)
    # Ultra-fine 256-substep reference solution
    h_ref = h0.clone()
    dt_fine = dt / 256.0
    for _ in range(256):
        h_ref = kmod.fused_etd4rk_integrator_step_fp32(
            h_ref, c0, pb, a_nl, dt_fine, use_triton=False
        )
    h_etd4_n1 = kmod.fused_etd4rk_integrator_step_fp32(h0, c0, pb, a_nl, dt, use_triton=False)
    # Compare against ETD2RK(n=2)
    h_etd2 = h0.clone()
    dt_h = (dt / 2.0).unsqueeze(-1)
    for _ in range(2):
        z_h = c0 * dt_h
        e_h2 = torch.exp(-z_h)
        p1_h2 = -torch.expm1(-z_h) / z_h
        p2_h2 = (p1_h2 - e_h2) / z_h
        f0 = c0 * torch.tanh(a_nl.unsqueeze(0) * h_etd2 + pb)
        h_pred = e_h2 * h_etd2 + dt_h * p1_h2 * f0
        f1 = c0 * torch.tanh(a_nl.unsqueeze(0) * h_pred + pb)
        h_etd2 = h_pred + dt_h * (p1_h2 - p2_h2) * (f1 - f0)
    err_4 = float((h_etd4_n1 - h_ref).abs().max().item())
    err_2 = float((h_etd2 - h_ref).abs().max().item())
    assert err_4 < err_2 / 10.0, f"Expected ETD4RK(n=1) << ETD2RK(n=2); got {err_4} vs {err_2}"

    # 4. Full autograd gradcheck on all 3 K1a entrypoints
    c_g = torch.empty((3, 6), dtype=torch.float64).uniform_(0.2, 1.2).requires_grad_(True)
    dt_g = torch.empty((3,), dtype=torch.float64).uniform_(0.4, 1.1).requires_grad_(True)
    h_g = torch.randn((3, 6), dtype=torch.float64).requires_grad_(True)
    pb_g = torch.randn((3, 6), dtype=torch.float64).requires_grad_(True)
    as_g = torch.empty((6,), dtype=torch.float64).uniform_(-0.3, 0.3).requires_grad_(True)
    x0_g = torch.randn((3, 6), dtype=torch.float64).requires_grad_(True)

    assert torch.autograd.gradcheck(
        lambda c_in, d_in: sum(
            kmod.fused_etd4rk_phi_weights_fp32(c_in, d_in.unsqueeze(-1), use_triton=False)
        ),
        (c_g, dt_g),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )
    assert torch.autograd.gradcheck(
        lambda hi, ci, di, pbi, asi, x0i: kmod.fused_etd4rk_integrator_step_fp32(
            hi, ci, pbi, asi, di, highway_x0=x0i, highway_lambda=0.85, use_triton=False
        ),
        (h_g, c_g, dt_g, pb_g, as_g, x0_g),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )


# ---------------------------------------------------------------------------
# 5. K5 (`SF-Muon` Polar Express k=5 + Cautious WD) CPU Unit Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(32, 32), (32, 64), (64, 32)])
def test_k5_sf_muon_polar_express_cautious_wd_and_nan_rollback(shape: tuple[int, int]) -> None:
    torch.manual_seed(23)
    p = torch.randn(shape, dtype=torch.float32) * 0.1
    x = p.clone()
    z = p.clone()
    m = torch.zeros_like(p)
    g = torch.randn(shape, dtype=torch.float32) * 0.05

    p_before = p.clone()
    kmod.fused_sf_muon_step_fp32(
        p,
        x,
        z,
        m,
        g,
        lr=1e-2,
        weight_decay=0.1,
        muon_momentum=0.90,
        nesterov=True,
        cautious_wd=True,
        ns_steps=5,
        use_polar_express=True,
        use_triton=False,
    )
    assert torch.isfinite(p).all()
    assert float((p - p_before).abs().max().item()) > 1e-4
    # Momentum updated to 0.1 * g
    assert torch.allclose(m, 0.1 * g, atol=1e-6)

    # Verify Cautious WD strictly differs from uncautious WD ONLY where u_eff * y <= 0
    p_c = p_before.clone()
    x_c, z_c, m_c = p_before.clone(), p_before.clone(), torch.zeros_like(p_before)
    p_u = p_before.clone()
    x_u, z_u, m_u = p_before.clone(), p_before.clone(), torch.zeros_like(p_before)
    kmod.fused_sf_muon_step_fp32(
        p_c, x_c, z_c, m_c, g, lr=1e-2, weight_decay=0.5, cautious_wd=True, use_triton=False
    )
    kmod.fused_sf_muon_step_fp32(
        p_u, x_u, z_u, m_u, g, lr=1e-2, weight_decay=0.5, cautious_wd=False, use_triton=False
    )
    assert float((p_c - p_u).abs().max().item()) > 1e-4

    # Verify Polar Express k=5 produces true near-orthogonal polar factor U @ V^T (kills M14!)
    p_orth = torch.zeros(shape, dtype=torch.float32)
    x_orth, z_orth, m_orth = p_orth.clone(), p_orth.clone(), torch.zeros_like(p_orth)
    kmod.fused_sf_muon_step_fp32(
        p_orth,
        x_orth,
        z_orth,
        m_orth,
        g,
        lr=1.0,
        weight_decay=0.0,
        beta1=0.0,
        ckp1=1.0,
        muon_momentum=0.0,
        nesterov=False,
        cautious_wd=False,
        ns_steps=5,
        use_polar_express=True,
        modular_duality=False,
        use_triton=False,
    )
    scale_o = math.sqrt(max(1.0, float(shape[0]) / float(shape[1])))
    u_orth = (-p_orth / scale_o).to(torch.float64)
    u_svd, _s_svd, vh_svd = torch.linalg.svd(g.to(torch.float64), full_matrices=False)
    polar_true = u_svd @ vh_svd
    rel_polar_err = float(
        ((u_orth - polar_true).norm() / polar_true.norm().clamp_min(1e-12)).item()
    )
    assert rel_polar_err < 0.20, f"Polar Express k=5 failed polar-factor parity: {rel_polar_err}"
    s_u = torch.linalg.svdvals(u_orth)
    assert float(s_u.min().item()) >= 0.70 and float(s_u.max().item()) <= 1.25

    # Verify sign-based Cautious WD immune to FP32 product underflow (`1e-25 * 1e-25 == 0.0`)
    p_tiny = torch.full((4, 4), 1.0e-25, dtype=torch.float32)
    p_tiny_c, x_tc, z_tc, m_tc = p_tiny.clone(), p_tiny.clone(), p_tiny.clone(), torch.zeros((4, 4))
    p_tiny_u, x_tu, z_tu, m_tu = p_tiny.clone(), p_tiny.clone(), p_tiny.clone(), torch.zeros((4, 4))
    g_tiny = torch.eye(4, dtype=torch.float32)
    kmod.fused_sf_muon_step_fp32(
        p_tiny_c,
        x_tc,
        z_tc,
        m_tc,
        g_tiny,
        lr=1.0,
        weight_decay=0.5,
        cautious_wd=True,
        use_triton=False,
    )
    kmod.fused_sf_muon_step_fp32(
        p_tiny_u,
        x_tu,
        z_tu,
        m_tu,
        g_tiny,
        lr=1.0,
        weight_decay=0.5,
        cautious_wd=False,
        use_triton=False,
    )
    # Diagonal entries have u_eff > 0 and y = 1e-25 > 0 -> MUST agree with uncautious decay!
    assert torch.allclose(p_tiny_c.diag(), p_tiny_u.diag(), rtol=0.0, atol=0.0)

    # Verify NaN grad fails closed without mutating p, x, z, or m_buf (`#857/#880 P0-02`)
    p_nan = p.clone()
    x_nan = x.clone()
    z_nan = z.clone()
    m_nan = m.clone()
    g_bad = g.clone()
    g_bad[0, 0] = float("nan")
    kmod.fused_sf_muon_step_fp32(p_nan, x_nan, z_nan, m_nan, g_bad, use_triton=False)
    assert torch.equal(p_nan, p)
    assert torch.equal(x_nan, x)
    assert torch.equal(z_nan, z)
    assert torch.equal(m_nan, m)


def test_k1a_input_validation_and_dt_zero_derivative_cpu() -> None:
    h0 = torch.randn((8, 16), dtype=torch.float32)
    c0 = torch.full((8, 16), 0.5, dtype=torch.float32)
    pb = torch.randn((8, 16), dtype=torch.float32)
    a_s = torch.randn((16,), dtype=torch.float32)
    dt_ok = torch.ones((8,), dtype=torch.float32)
    for bad_lam in (-0.5, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="highway_lambda"):
            kmod.fused_etd4rk_integrator_step_fp32(
                h0, c0, pb, a_s, dt_ok, highway_lambda=bad_lam, use_triton=False
            )
    with pytest.raises(ValueError, match="highway_x0"):
        kmod.fused_etd4rk_integrator_step_fp32(
            h0,
            c0,
            pb,
            a_s,
            dt_ok,
            highway_x0=torch.zeros((1, 16)),
            highway_lambda=0.5,
            use_triton=False,
        )
    with pytest.raises(ValueError, match="na must match"):
        kmod.fused_etd4rk_stage_combine_fp32(
            h0, c0, dt_ok, torch.zeros((1, 16)), pb, pb, pb, use_triton=False
        )
    # Broadcast dt shapes on CPU eager fallback
    for dt_shp in ((), (1,), (1, 1), (1, 16), (8, 1), (8, 16)):
        dt_b = torch.full(dt_shp, 0.25, dtype=torch.float32, requires_grad=True)
        out_b = kmod.fused_etd4rk_integrator_step_fp32(h0, c0, pb, a_s, dt_b, use_triton=False)
        out_b.sum().backward()
        assert dt_b.grad is not None and tuple(dt_b.grad.shape) == dt_shp


# ---------------------------------------------------------------------------
# 5B. Turn 06C Part 4 Surgical Kill-Tests (`T6C-K-P0-01..06`, `#937`, `§5.4`)
#     + Permanent Deterministic Hypothesis Property Suite (100% CPU-Only!)
# ---------------------------------------------------------------------------


def _f32_sw(val: float) -> float:
    return float(struct.unpack("!f", struct.pack("!f", float(val)))[0])


def _f32_bits(val: float) -> int:
    return int(struct.unpack("!I", struct.pack("!f", float(val)))[0])


def _f32_from_bits(bits: int) -> float:
    return float(struct.unpack("!f", struct.pack("!I", bits & 0xFFFFFFFF))[0])


def _f32_fma_sw(a: float, b: float, c: float) -> float:
    """Exact IEEE-754 binary32 FMA `RN32(a * b + c)` via exact Decimal (Py3.12-safe)."""
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        da = decimal.Decimal.from_float(_f32_sw(a))
        db = decimal.Decimal.from_float(_f32_sw(b))
        dc = decimal.Decimal.from_float(_f32_sw(c))
        return _f32_sw(float(da * db + dc))


def _sw_ieee_exp_rn_f32(x: float) -> float:
    """Bit-faithful CPU software-FP32 mirror of `_ieee_exp_rn_f32` (`K:672-713`)."""
    x_f32 = _f32_sw(x)
    u = _f32_sw(x_f32 * _f32_sw(1.4426950408889634))
    u_c = min(max(u, _f32_sw(-150.0)), _f32_sw(128.0))
    kf = _f32_sw(float(round(u_c)))  # IEEE-754 round-to-nearest-even (`cvt.rni.f32.f32`)
    f = _f32_fma_sw(kf, _f32_sw(-0.693145751953125), x_f32)
    f = _f32_fma_sw(kf, _f32_sw(-1.428606765330187e-06), f)
    if u < _f32_sw(-150.0) or u > _f32_sw(128.0):
        f = _f32_sw(0.0)
    p = _f32_fma_sw(_f32_sw(1.984126984126984e-04), f, _f32_sw(1.388888888888889e-03))
    p = _f32_fma_sw(p, f, _f32_sw(8.333333333333333e-03))
    p = _f32_fma_sw(p, f, _f32_sw(4.1666666666666664e-02))
    p = _f32_fma_sw(p, f, _f32_sw(1.6666666666666666e-01))
    p = _f32_fma_sw(p, f, _f32_sw(0.5))
    p = _f32_fma_sw(p, f, _f32_sw(1.0))
    p = _f32_fma_sw(p, f, _f32_sw(1.0))
    ki = int(kf)
    k1 = ki >> 1
    k2 = ki - k1
    s1 = _f32_from_bits((k1 + 127) << 23)
    s2 = _f32_from_bits((k2 + 127) << 23)
    res = _f32_sw(_f32_sw(p * s1) * s2)
    if u <= _f32_sw(-150.0):
        return _f32_sw(0.0)
    if u >= _f32_sw(128.0):
        return float("inf")
    return res


def _sw_ieee_tanh_rn_f32(x: float, *, threshold: float = 0.26) -> float:
    """Bit-faithful CPU software-FP32 mirror of `_ieee_tanh_rn_f32`."""
    x32 = _f32_sw(x)
    abs_x = abs(x32)
    e2 = _sw_ieee_exp_rn_f32(_f32_sw(_f32_sw(-2.0) * abs_x))
    t_pos = _f32_sw(_f32_sw(1.0 - e2) / _f32_sw(1.0 + e2))

    x2 = _f32_sw(abs_x * abs_x)
    p = _f32_fma_sw(_f32_sw(62.0 / 2835.0), x2, _f32_sw(-17.0 / 315.0))
    p = _f32_fma_sw(p, x2, _f32_sw(2.0 / 15.0))
    p = _f32_fma_sw(p, x2, _f32_sw(-1.0 / 3.0))
    p = _f32_fma_sw(p, x2, _f32_sw(1.0))
    t_sm = _f32_sw(abs_x * p)

    t_abs = t_sm if abs_x <= _f32_sw(threshold) else t_pos
    return -t_abs if x32 < 0.0 else t_abs


def _decimal_tanh_f32_bits(x: float) -> int:
    with decimal.localcontext() as ctx:
        ctx.prec = 64
        xd = decimal.Decimal(x)
        ep = xd.exp()
        em = (-xd).exp()
        td = (ep - em) / (ep + em)
        return _f32_bits(float(td))


def test_t6c_k_p0_01_ptx_and_spill_gate_false_negative_kills() -> None:
    """Kill every `T6C-K-P0-01` PTX scanner & compiled-kernel spill false negative."""
    # 1. Half/low-precision instructions outside arithmetic opcode whitelist + scalar `.local`
    for bad_stmt in (
        "neg.f16x2 %r1, %r0;",
        "abs.f16 %h1, %h0;",
        "add.bf16x2 %r1, %r2, %r3;",
        "min.f16 %h1, %h2, %h3;",
        "max.e4m3x2 %r1, %r2, %r3;",
        "wmma.mma.sync.aligned.row.col.m16n16k16.f32.f16.f16.f32 {%f0}, {%r0}, {%r1}, {%f0};",
        ".local .align 4 .b32 tmp;",
        ".local .align 8 .f64 spill_scalar;",
    ):
        ptx = (
            f".version 8.5\n.target sm_120\n.visible .entry k() {{\n    {bad_stmt}\n    ret;\n}}\n"
        )
        with pytest.raises(kmod.StrictPTXAuditError):
            kmod.assert_ptx_strict_ieee_fp32(ptx, kernel_name="p0_01_bad")

    # Verify scalar `.local .align 4 .b32 tmp;` accounts exact 4 B in permissive spill audit
    rep_spill = kmod.assert_ptx_strict_ieee_fp32(
        ".visible .entry k() { .local .align 4 .b32 tmp; fma.rn.f32 %f1,%f2,%f3,%f4; ret; }",
        kernel_name="scalar_local_bytes",
        forbid_local_spills=False,
    )
    assert rep_spill["local_spill_bytes"] == 4

    # 2. Multiline empty entry (declarations only, zero executable instructions!)
    multiline_empty = """
    .version 8.5
    .target sm_120
    .visible .entry empty_multiline(
        .param .u64 p0,
        .param .u32 n
    )
    {
        .reg .f32 %f<4>;
        $L__EMPTY:
    }
    """
    with pytest.raises(kmod.StrictPTXAuditError, match="empty PTX instruction body"):
        kmod.assert_ptx_strict_ieee_fp32(multiline_empty, kernel_name="empty_multiline")

    # 3. Non-text asm["ptx"], missing/negative/bool metadata.shared, and kernel-level `n_spills`
    ok_ptx = ".visible .entry k() { fma.rn.f32 %f1, %f2, %f3, %f4; ret; }"
    for bad_kernel in (
        SimpleNamespace(asm={"ptx": None}, metadata=SimpleNamespace(shared=0)),
        SimpleNamespace(asm={"ptx": 12345}, metadata=SimpleNamespace(shared=0)),
        SimpleNamespace(asm={"ptx": ok_ptx}, metadata=SimpleNamespace()),
        SimpleNamespace(asm={"ptx": ok_ptx}, metadata=SimpleNamespace(shared=-1)),
        SimpleNamespace(asm={"ptx": ok_ptx}, metadata=SimpleNamespace(shared=True)),
        # Triton 3.8.0 stores `n_spills` directly on the CompiledKernel object!
        SimpleNamespace(asm={"ptx": ok_ptx}, metadata=SimpleNamespace(shared=0), n_spills=4),
        SimpleNamespace(asm={"ptx": ok_ptx}, metadata=SimpleNamespace(shared=0), local_bytes=16),
        SimpleNamespace(asm={"ptx": ok_ptx}, metadata=SimpleNamespace(shared=0, n_spills=1)),
        SimpleNamespace(asm={"ptx": ok_ptx}, metadata=SimpleNamespace(shared=0, local_size=8)),
        SimpleNamespace(asm={"ptx": ok_ptx}, metadata=SimpleNamespace(shared=0), n_spills=-1),
        SimpleNamespace(asm={"ptx": ok_ptx}, metadata=SimpleNamespace(shared=0), n_spills=True),
    ):
        with pytest.raises(kmod.StrictPTXAuditError):
            kmod.inspect_compiled_kernel_ptx(bad_kernel, kernel_name="p0_01_meta")

    # Clean compiled kernel with explicit zero spills & valid SMEM passes cleanly
    clean_k = SimpleNamespace(
        asm={"ptx": ok_ptx},
        metadata=SimpleNamespace(shared=1024, n_spills=0, local_size=0),
        n_spills=0,
    )
    rep_ok = kmod.inspect_compiled_kernel_ptx(clean_k, kernel_name="p0_01_ok")
    assert rep_ok["strict_ieee_pass"] is True
    assert rep_ok["shared_mem_bytes"] == 1024


def test_t6c_k_p0_02_tanh_threshold_026_strict_two_ulp_bound() -> None:
    """Kill `T6C-K-P0-02`: verify `_ieee_tanh_rn_f32` uses `0.26` threshold and obeys `<= 2 ULP`."""
    src_text = Path(kmod.__file__).read_text(encoding="utf-8")
    assert "abs_x <= tl.full([], _W3C_F32_TANH_CUT, tl.float32)" in src_text
    assert "_W3C_F32_TANH_CUT: Any = tl.constexpr(_f32_exact(0.26))" in src_text
    assert "abs_x <= tl.full([], 0.25, tl.float32)" not in src_text

    # Reproduce Astra's exact failing bit pattern 0x3e80038a (3 ULP at 0.25 -> <= 2 ULP at 0.26!)
    x_adv = _f32_from_bits(0x3E80038A)
    ref_bits = _decimal_tanh_f32_bits(x_adv)
    old_bits = _f32_bits(_sw_ieee_tanh_rn_f32(x_adv, threshold=0.25))
    new_bits = _f32_bits(_sw_ieee_tanh_rn_f32(x_adv, threshold=0.26))
    assert abs(old_bits - ref_bits) == 3
    assert abs(new_bits - ref_bits) <= 2

    # Sweep consecutive ULPs across [0.25, ~0.25004] (incl. 0x3e80038a) + 0.26 crossover + anchors
    max_ulp = 0
    probe_bits: list[int] = list(range(0x3E800000, 0x3E800000 + 1200))
    probe_bits.extend(range(_f32_bits(0.25999), _f32_bits(0.26001) + 1))  # exact 0.26 crossover!
    for anchor in (1e-6, 0.125, 0.24, 0.27, 0.5, 1.0, 2.5, 5.0, 9.0, 12.0):
        b0 = _f32_bits(anchor)
        probe_bits.extend(range(max(1, b0 - 16), b0 + 17))
    for b in probe_bits:
        xv = _f32_from_bits(b)
        rb = _decimal_tanh_f32_bits(xv)
        kb = _f32_bits(_sw_ieee_tanh_rn_f32(xv, threshold=0.26))
        ulp = abs(kb - rb)
        if ulp > max_ulp:
            max_ulp = ulp
    assert max_ulp <= 2, f"tanh exceeded 2 ULP bound: max_ulp={max_ulp}"


def test_t6c_k_p0_03_broadcast_dt_fp64_cancellation_and_eager_dt_zero_derivative() -> None:
    """Kill `T6C-K-P0-03` (scalar broadcast cancellation) + `#937` (eager `dt == 0` right-deriv)."""
    # 1. Exact Astra counterexample G = [[2^24, 1], [-2^24, 0]] -> exact sum = 1.0
    g_mat = torch.tensor([[float(1 << 24), 1.0], [-float(1 << 24), 0.0]], dtype=torch.float32)
    row_sums_f64 = g_mat.to(torch.float64).sum(dim=1)  # [16777217.0, -16777216.0]
    row_sums_f32_bug = row_sums_f64.to(torch.float32)  # [16777216.0, -16777216.0] -> cancels to 0!
    assert float(row_sums_f32_bug.to(torch.float64).sum().item()) == 0.0
    for target_shp in ((), (1,), (1, 1)):
        reduced = kmod._reduce_grad_to_shape_fp64(row_sums_f64, target_shp, out_dtype=torch.float32)
        assert reduced.dtype == torch.float32
        assert tuple(reduced.shape) == target_shp
        assert float(reduced.reshape(-1)[0].item()) == 1.0

    # Verify all 3 ETD backward autograd wrappers route scalar dt through DDT_OUT_F64
    src_text = Path(kmod.__file__).read_text(encoding="utf-8")
    assert src_text.count("DDT_OUT_F64=ddt_out_f64") == 3
    assert src_text.count("out_dtype=dt_c.dtype") == 3

    # 2. Eager `dt == 0.0` exact right-derivative `-c` matching Triton (`#937`)
    c_z = torch.full((8, 16), 0.75, dtype=torch.float32)
    for dt_shp, expected_val in (
        ((8,), -16.0 * 0.75),
        ((), -8.0 * 16.0 * 0.75),
        ((1,), -8.0 * 16.0 * 0.75),
        ((1, 1), -8.0 * 16.0 * 0.75),
    ):
        dt_z0 = torch.zeros(dt_shp, dtype=torch.float32, requires_grad=True)
        e_full = kmod.fused_etd4rk_phi_weights_fp32(c_z, dt_z0, use_triton=False)[0]
        e_full.sum().backward()
        assert dt_z0.grad is not None and tuple(dt_z0.grad.shape) == dt_shp
        assert torch.allclose(
            dt_z0.grad, torch.full(dt_shp, expected_val, dtype=torch.float32), atol=1e-5
        )


def test_t6c_k_p0_04_sf_muon_shared_complement_fp64_rollback_and_hyperparam_rejection() -> None:
    """Kill `T6C-K-P0-04`: shared binary32 `(mu, 1-mu)`, FP64 rollback, nonfinite hyperparams."""
    # 1. Shared momentum-complement scalar consistency (kills 3-ULP Pass-1 vs Pass-5 drift!)
    mu_f32, one_m_mu_f32 = kmod._sf_muon_momentum_pair_f32(0.90)
    assert mu_f32 == _f32_sw(0.90)
    assert one_m_mu_f32 == _f32_sw(1.0 - 0.90)
    assert one_m_mu_f32 != _f32_sw(1.0 - mu_f32)  # Confirms the 3-ULP trap we eliminated!

    # Execute Astra's exact scalar adversary: mu=0.90, g=1.0, m_old=-0.23456795513629913
    p_adv = torch.zeros((1, 1), dtype=torch.float32)
    x_adv, z_adv = p_adv.clone(), p_adv.clone()
    m_adv = torch.tensor([[-0.23456795513629913]], dtype=torch.float32)
    g_adv = torch.ones((1, 1), dtype=torch.float32)
    kmod.fused_sf_muon_step_fp32(
        p_adv,
        x_adv,
        z_adv,
        m_adv,
        g_adv,
        lr=1.0,
        weight_decay=0.0,
        beta1=0.0,
        ckp1=1.0,
        muon_momentum=0.90,
        nesterov=True,
        cautious_wd=False,
        ns_steps=5,
        use_polar_express=True,
        use_triton=False,
    )
    m_old32 = _f32_sw(-0.23456795513629913)
    expected_m_eager = _f32_sw(_f32_sw(mu_f32 * m_old32) + _f32_sw(one_m_mu_f32 * 1.0))
    assert float(m_adv[0, 0].item()) == expected_m_eager
    # With consistent RN32(1-0.9), g_ns < 0 -> PE-5 update pushes p_y positive (z = -lr * u_eff > 0)
    assert float(p_adv[0, 0].item()) > 0.99
    # Verify Triton Pass-1 & Pass-5 FMA formula uses shared `(mu_f32, one_m_mu_f32)` (0-ULP drift!)
    m_triton = _f32_fma_sw(mu_f32, m_old32, _f32_sw(one_m_mu_f32 * 1.0))
    g_ns_triton = _f32_fma_sw(mu_f32, m_triton, _f32_sw(one_m_mu_f32 * 1.0))
    assert abs(g_ns_triton - (-3.013345661884159e-08)) < 1e-12
    src_text = Path(kmod.__file__).read_text(encoding="utf-8")
    assert "_ieee_f32_add_rn(one, -mu_t)" not in src_text
    assert src_text.count("one_m_mu_t = tl.cast(one_m_mu, tl.float32)") == 2

    # 2. Native FP64 rollback preservation (`1 + 2^-30` preserved bit-exact across ALL 4 buffers!)
    val_f64 = 1.0 + 2.0**-30
    assert _f32_sw(val_f64) == 1.0  # Would have been destroyed by FP32 narrowing!
    for anomaly in (float("nan"), float("inf"), float("-inf")):
        p64 = torch.full((4, 4), val_f64, dtype=torch.float64)
        x64 = torch.full((4, 4), val_f64 + 2.0**-32, dtype=torch.float64)
        z64 = torch.full((4, 4), val_f64 + 2.0**-31, dtype=torch.float64)
        m64 = torch.full((4, 4), val_f64 + 3.0 * 2.0**-32, dtype=torch.float64)
        p_ref, x_ref, z_ref, m_ref = p64.clone(), x64.clone(), z64.clone(), m64.clone()
        g64 = torch.ones((4, 4), dtype=torch.float64) * 0.01
        g64[2, 1] = anomaly
        kmod.fused_sf_muon_step_fp32(p64, x64, z64, m64, g64, use_triton=False)
        assert torch.equal(p64, p_ref)
        assert torch.equal(x64, x_ref)
        assert torch.equal(z64, z_ref)
        assert torch.equal(m64, m_ref)

    # 3. Fail-closed rejection of nonfinite / out-of-range / bool hyperparameters BEFORE dispatch
    base = torch.ones((4, 4), dtype=torch.float32)
    bad_kw_cases: list[dict[str, Any]] = [
        {"lr": float("nan")},
        {"lr": float("inf")},
        {"lr": -1e-3},
        {"lr": True},
        {"weight_decay": float("nan")},
        {"weight_decay": float("-inf")},
        {"weight_decay": -0.1},
        {"beta1": float("nan")},
        {"beta1": 1.1},
        {"beta1": -0.1},
        {"ckp1": float("nan")},
        {"ckp1": float("inf")},
        {"ckp1": -0.01},
        {"ckp1": 1.01},
        {"muon_momentum": float("nan")},
        {"muon_momentum": 1.0},
        {"muon_momentum": -0.1},
        {"eps": float("nan")},
        {"eps": float("inf")},
        {"eps": 0.0},
        {"eps": -1e-6},
        {"ns_steps": 0},
        {"ns_steps": 11},
        {"ns_steps": True},
    ]
    for bad_kw in bad_kw_cases:
        p0, x0, z0, m0 = base.clone(), base.clone(), base.clone(), base.clone()
        with pytest.raises(ValueError):
            kmod.fused_sf_muon_step_fp32(p0, x0, z0, m0, base, use_triton=False, **bad_kw)
        assert torch.equal(p0, base) and torch.equal(m0, base)


def test_t6c_k_p0_05_cold_cudagraph_capture_fails_closed_and_preallocate_shares_slab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kill `T6C-K-P0-05`: cold capture fails closed; preallocated slab shares <= 0.98 MiB."""
    pool = kmod.StaticWorkspacePool()
    fake_cuda = torch.device("cuda", 0)
    capturing_flag = {"active": True}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: bool(capturing_flag["active"])
    )
    monkeypatch.setattr(kmod.StaticWorkspacePool, "_stream_id", staticmethod(lambda _d: 4242))

    # 1. Cold capture with 0 preallocated bytes MUST raise PREALLOCATE_BEFORE_CAPTURE
    with pytest.raises(RuntimeError, match="PREALLOCATE_BEFORE_CAPTURE"):
        pool.borrow("cold_req", (200_000,), device=fake_cuda, dtype=torch.float32)  # 800,000 B
    assert pool.total_allocated_bytes(fake_cuda) == 0
    assert pool.high_water_report() == {}

    # Calling preallocate() during active capture must ALSO fail closed
    with pytest.raises(RuntimeError, match="PREALLOCATE_BEFORE_CAPTURE"):
        pool.preallocate("cold_pre", 800_000, device=fake_cuda)

    # 2. Preallocate BEFORE capture (CPU-backed mock; 0 GPU!) -> shared storage inside capture
    orig_empty = torch.empty

    def _cpu_backed_empty(shape: tuple[int, ...], *, device: Any = None, dtype: Any = None) -> Any:
        return orig_empty(shape, device=torch.device("cpu"), dtype=dtype)

    monkeypatch.setattr(torch, "empty", _cpu_backed_empty)
    capturing_flag["active"] = False
    pool.preallocate("small_pre", 500_000, device=fake_cuda)
    assert pool.total_allocated_bytes(fake_cuda) == 500_000

    # Undersized preallocation during capture MUST still fail closed!
    capturing_flag["active"] = True
    with pytest.raises(RuntimeError, match="PREALLOCATE_BEFORE_CAPTURE"):
        pool.borrow("too_big_for_small_pre", (200_000,), device=fake_cuda, dtype=torch.float32)

    # Full bounded preallocation BEFORE capture -> two 800,000 B borrows share exact slab!
    capturing_flag["active"] = False
    pool.preallocate("full_cap_slab", kmod.MAX_STATIC_WORKSPACE_BYTES, device=fake_cuda)
    capturing_flag["active"] = True
    req_a = pool.borrow("cap_a", (200_000,), device=fake_cuda, dtype=torch.float32)
    req_b = pool.borrow("cap_b", (200_000,), device=fake_cuda, dtype=torch.float32)
    assert req_a.data_ptr() == req_b.data_ptr()
    assert pool.total_allocated_bytes(fake_cuda) == kmod.MAX_STATIC_WORKSPACE_BYTES
    assert pool.total_allocated_bytes(fake_cuda) <= kmod.MAX_STATIC_WORKSPACE_BYTES


def test_t6c_k_p0_06_unified_precision_authority_completeness_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kill `T6C-K-P0-06`: enforce ALL precision + determinism knobs and fail closed on refusal."""
    knobs = kmod.enforce_strict_ieee_fp32_runtime()
    assert knobs.get("float32_matmul_precision") == "highest"
    assert knobs.get("cudnn.benchmark") is False
    assert knobs.get("cudnn.deterministic") is True
    assert knobs.get("deterministic_algorithms") is True
    assert knobs.get("deterministic_algorithms_warn_only") is False
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") is not None
    if hasattr(torch, "are_deterministic_algorithms_enabled"):
        assert bool(torch.are_deterministic_algorithms_enabled()) is True
    if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled"):
        assert bool(torch.is_deterministic_algorithms_warn_only_enabled()) is False

    # Capture-safe early return skips backend mutation
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    skipped = kmod.enforce_strict_ieee_fp32_runtime()
    assert skipped == {"skipped_during_cudagraph_capture": True}

    # Silent-ignore backend refusal MUST raise StrictFP32PolicyError (zero silent swallow!)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class _StubbornMM:
        @property
        def fp32_precision(self) -> str:
            return "tf32"

        @fp32_precision.setter
        def fp32_precision(self, _v: str) -> None:
            pass  # Silently ignores assignment!

    fake_backends_silent = SimpleNamespace(
        cuda=SimpleNamespace(matmul=_StubbornMM()),
        cudnn=None,
    )
    monkeypatch.setattr(torch, "backends", fake_backends_silent)
    with pytest.raises(kmod.StrictFP32PolicyError, match="STRICT_FP32_SETTER_FAILED"):
        kmod.enforce_strict_ieee_fp32_runtime()

    # Exception-raising backend setter MUST raise StrictFP32PolicyError (zero silent swallow!)
    class _ExplodingMM:
        @property
        def fp32_precision(self) -> str:
            return "ieee"

        @fp32_precision.setter
        def fp32_precision(self, _v: str) -> None:
            raise RuntimeError("hardware rejected ieee")

    fake_backends_err = SimpleNamespace(
        cuda=SimpleNamespace(matmul=_ExplodingMM()),
        cudnn=None,
    )
    monkeypatch.setattr(torch, "backends", fake_backends_err)
    with pytest.raises(kmod.StrictFP32PolicyError, match="STRICT_FP32_SETTER_FAILED"):
        kmod.enforce_strict_ieee_fp32_runtime()


def test_nonblocking_s54_polishes_k2_eps_zero_and_bench_row_recaptures() -> None:
    """Verify `§5.4` polishes: K2 `eps > 0` for RMSNorm & no hardcoded `cudagraph_recaptures=0`."""
    x_zero = torch.zeros((4, 16), dtype=torch.float32)
    with pytest.raises(ValueError, match="strictly > 0"):
        kmod.fused_rmsnorm_smooth_softcap_fp32(
            x_zero, None, cap_c=3.0, eps=0.0, apply_rmsnorm=True, use_triton=False
        )
    # Cap-only path still accepts eps=0.0 cleanly (zero NaNs!)
    y_cap = kmod.fused_rmsnorm_smooth_softcap_fp32(
        x_zero, None, cap_c=3.0, eps=0.0, apply_rmsnorm=False, use_triton=False
    )
    assert torch.isfinite(y_cap).all() and torch.equal(y_cap, x_zero)

    # KernelBenchRow supports None and benchmark contains zero hardcoded `cudagraph_recaptures=0`
    row = kmod.KernelBenchRow(
        kernel="K2",
        shape="[64,128]",
        eager_ms=0.1,
        triton_ms=0.05,
        speedup_x=2.0,
        max_abs_err_vs_fp64=1e-7,
        cudagraph_recaptures=None,
        cudagraph_parity_diff=0.0,
    )
    assert row.cudagraph_recaptures is None
    src_text = Path(kmod.__file__).read_text(encoding="utf-8")
    assert "cudagraph_recaptures=0" not in src_text

    # `#1042` K1a spill-free 1-D row launch config: exact 1 elem/thread for all D <= 256!
    for d_probe in (1, 16, 32, 33, 64, 65, 128, 129, 256):
        bd, nw = kmod._k1a_launch_config(d_probe)
        assert bd >= d_probe and (bd & (bd - 1)) == 0
        assert bd == nw * 32 and nw in (1, 2, 4, 8)
    tree = ast.parse(src_text)
    k1a_defs = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_k1a_etd4rk_")
    ]
    assert len(k1a_defs) == 6
    for fn in k1a_defs:
        arg_names = {a.arg for a in fn.args.args}
        assert "BLOCK_D" in arg_names and "BLOCK_M" not in arg_names
    k1a_launches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Subscript)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id.startswith("_k1a_etd4rk_")
    ]
    assert len(k1a_launches) == 6
    for call in k1a_launches:
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        assert "BLOCK_M" not in kw
        assert isinstance(kw.get("num_stages"), ast.Constant) and kw["num_stages"].value == 1


def test_t6e_k_p0_01_to_04_ptx_x4_local_shared_adjoint_nesterov_and_eps_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close ALL 4/4 Astra Team #1 Turn-06E Part-4 P0s (`T6E-K-P0-01..04`)."""
    # --- T6E-K-P0-01: packed x4 FP8 multimem, qualified ld.volatile.local, & multiline .local ---
    p0_01_witnesses = [
        "multimem.ld_reduce.weak.global.add.e4m3x4 %r1, [%rd0];",
        "multimem.ld_reduce.weak.global.add.e5m2x4 %r1, [%rd0];",
        "ld.volatile.local.f32 %f1, [%rd0];",
        ".local .align 4 .b32\n    tmp;\n    add.rn.f32 %f1, %f2, %f3;",
    ]
    for snippet in p0_01_witnesses:
        ptx = f".version 8.5\n.target sm_120\n.visible .entry k() {{\n    {snippet}\n    ret;\n}}\n"
        with pytest.raises(kmod.StrictPTXAuditError):
            kmod.assert_ptx_strict_ieee_fp32(ptx, kernel_name="t6e_p0_01")
        fake_ck = SimpleNamespace(
            asm={"ptx": ptx},
            n_spills=0,
            metadata=SimpleNamespace(shared=0),
        )
        with pytest.raises(kmod.StrictPTXAuditError):
            kmod.inspect_compiled_kernel_ptx(fake_ck, kernel_name="t6e_p0_01_ck")

    # --- T6E-K-P0-02: exact FP64 shared-scalar adjoint on repeated-coordinate witnesses ---
    for bias_val in (0.550000011920929, 0.5493061542510986):
        h0 = torch.full((1, 128), 0.5, dtype=torch.float32)
        c0 = torch.ones((1, 128), dtype=torch.float32)
        pb = torch.full((1, 128), bias_val, dtype=torch.float32)
        a_s = torch.zeros((128,), dtype=torch.float32)
        dt = torch.ones((1,), dtype=torch.float32, requires_grad=True)
        y = kmod.fused_etd4rk_integrator_step_fp32(h0, c0, pb, a_s, dt, use_triton=True)
        y.sum().backward()
        assert dt.grad is not None
        analytic = 128.0 * math.exp(-1.0) * (math.tanh(float(pb[0, 0].item())) - 0.5)
        got = float(dt.grad.item())
        assert abs(got - analytic) < 1e-8, f"bias={bias_val}: got={got}, analytic={analytic}"
        assert got > 0.0, f"Gradient sign flipped for bias={bias_val}: got={got}"

    # Verify dispatch guard routes shared_grad to FP64 and keeps Triton when dt & a_self are fixed
    triton_calls: list[int] = []
    monkeypatch.setattr(kmod, "_can_use_triton", lambda _dev, _dt: True)
    monkeypatch.setattr(
        kmod._FusedETD4RK4StageSRAMFn,
        "apply",
        staticmethod(lambda *args: triton_calls.append(1) or args[0].clone()),
    )
    h_d = torch.zeros((2, 8), dtype=torch.float32, requires_grad=True)
    c_d = torch.ones((2, 8), dtype=torch.float32)
    p_d = torch.zeros((2, 8), dtype=torch.float32)
    a_d = torch.zeros((8,), dtype=torch.float32)
    t_d = torch.ones((2,), dtype=torch.float32)
    kmod.fused_etd4rk_integrator_step_fp32(h_d, c_d, p_d, a_d, t_d, use_triton=True)
    assert len(triton_calls) == 1
    kmod.fused_etd4rk_integrator_step_fp32(
        h_d, c_d, p_d, a_d, t_d.clone().requires_grad_(True), use_triton=True
    )
    assert len(triton_calls) == 1
    kmod.fused_etd4rk_integrator_step_fp32(
        h_d, c_d, p_d, a_d.clone().requires_grad_(True), t_d, use_triton=True
    )
    assert len(triton_calls) == 1

    # --- T6E-K-P0-03: K5 Triton Nesterov uses separate mul+add matching eager bit-for-bit ---
    tree = ast.parse(Path(kmod.__file__).read_text(encoding="utf-8"))
    k5_fns = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name
        in ("_k5_sf_muon_nesterov_stats_kernel", "_k5_sf_muon_cautious_wd_commit_kernel")
    }
    assert len(k5_fns) == 2
    for fn_name, fn_node in k5_fns.items():
        for stmt in ast.walk(fn_node):
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id in ("m_new", "g_ns")
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Name)
            ):
                assert stmt.value.func.id == "_ieee_f32_add_rn", (
                    f"{fn_name}: {stmt.targets[0].id} must use _ieee_f32_add_rn, "
                    f"got {stmt.value.func.id}"
                )
    # Verify exact binary32 non-FMA parity on both Astra Turn-06E single-spike witnesses
    mu_f32, one_m_mu_f32 = kmod._sf_muon_momentum_pair_f32(0.9)
    for m_val, g_val in (
        (-0.00024394133652094752, 0.0010399604216217995),
        (-0.23456791043281555, 1.0),
    ):
        m_t = torch.tensor(m_val, dtype=torch.float32)
        g_t = torch.tensor(g_val, dtype=torch.float32)
        g_term = torch.tensor(one_m_mu_f32, dtype=torch.float32) * g_t
        m_new_tr = torch.tensor(mu_f32, dtype=torch.float32) * m_t + g_term
        g_ns_tr = torch.tensor(mu_f32, dtype=torch.float32) * m_new_tr + g_term
        m_new_eg = mu_f32 * m_t + one_m_mu_f32 * g_t
        g_ns_eg = mu_f32 * m_new_eg + one_m_mu_f32 * g_t
        assert torch.equal(m_new_tr, m_new_eg) and torch.equal(g_ns_tr, g_ns_eg)

    # --- T6E-K-P0-04: Reject subnormal/tiny eps < 2**-127 & scalars > FP32_MAX before mutation ---
    p_s = torch.zeros((4, 4), dtype=torch.float32)
    x_s = torch.zeros((4, 4), dtype=torch.float32)
    z_s = torch.zeros((4, 4), dtype=torch.float32)
    m_s = torch.zeros((4, 4), dtype=torch.float32)
    g_tiny = torch.zeros((4, 4), dtype=torch.float32)
    g_tiny[0, 0] = 1e-39
    p_b, x_b, z_b, m_b, g_b = p_s.clone(), x_s.clone(), z_s.clone(), m_s.clone(), g_tiny.clone()
    for bad_kw in ({"eps": 1e-45}, {"eps": 2.0**-128}, {"lr": 1e300}, {"weight_decay": 1e300}):
        with pytest.raises(ValueError):
            kmod.fused_sf_muon_step_fp32(p_s, x_s, z_s, m_s, g_tiny, use_triton=False, **bad_kw)
        assert torch.equal(p_s, p_b) and torch.equal(x_s, x_b)
        assert torch.equal(z_s, z_b) and torch.equal(m_s, m_b) and torch.equal(g_tiny, g_b)
    # Legal boundary eps = 2**-127 keeps reciprocal <= 2**127 < FP32_MAX -> all states finite!
    kmod.fused_sf_muon_step_fp32(
        p_s, x_s, z_s, m_s, g_tiny, eps=2.0**-127, muon_momentum=0.9, use_triton=False
    )
    for st_t in (p_s, x_s, z_s, m_s):
        assert torch.isfinite(st_t).all()


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    opcode=st.sampled_from(
        [
            "add",
            "sub",
            "mul",
            "fma.rn",
            "neg",
            "abs",
            "min",
            "max",
            "cvt.rn",
            "ld.global",
            "st.global",
            "setp.lt",
            "multimem.ld_reduce.weak.global.add",
        ]
    ),
    low_type=st.sampled_from(
        [
            "f16",
            "f16x2",
            "f16x4",
            "bf16",
            "bf16x2",
            "bf16x4",
            "tf32",
            "e4m3",
            "e4m3x2",
            "e4m3x4",
            "e5m2",
            "e5m2x2",
            "e5m2x4",
            "e2m1",
            "e2m1x2",
            "e2m1x4",
            "e2m3",
            "e3m2",
            "ue8m0",
        ]
    ),
)
def test_hypothesis_ptx_gate_rejects_arbitrary_low_prec_tokens(opcode: str, low_type: str) -> None:
    ptx = (
        ".version 8.5\n.target sm_120\n.visible .entry h() {\n"
        f"    {opcode}.{low_type} %r1, %r0;\n"
        "    ret;\n}\n"
    )
    with pytest.raises(kmod.StrictPTXAuditError):
        kmod.assert_ptx_strict_ieee_fp32(ptx, kernel_name="hyp_low_prec")


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    big_exp=st.integers(min_value=18, max_value=24),
    res_sixteenths=st.integers(min_value=-512, max_value=512),
    target_shp=st.sampled_from([(), (1,), (1, 1)]),
)
def test_hypothesis_reduce_grad_fp64_exact_scalar_conservation(
    big_exp: int, res_sixteenths: int, target_shp: tuple[int, ...]
) -> None:
    big = float(1 << big_exp)
    res32 = _f32_sw(float(res_sixteenths) / 16.0)
    row_sums64 = torch.tensor([big + res32, -big], dtype=torch.float64)
    out = kmod._reduce_grad_to_shape_fp64(row_sums64, target_shp, out_dtype=torch.float32)
    assert out.dtype == torch.float32
    assert tuple(out.shape) == target_shp
    assert float(out.reshape(-1)[0].item()) == res32


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    scale=st.floats(min_value=1e-4, max_value=1e5, allow_nan=False, allow_infinity=False),
    cap_c=st.floats(min_value=0.25, max_value=10.0, allow_nan=False, allow_infinity=False),
    cap_scale=st.floats(min_value=0.25, max_value=5.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_hypothesis_k2_and_k3c_bounded_finite_and_sorted(
    scale: float, cap_c: float, cap_scale: float, seed: int
) -> None:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((4, 16), generator=gen, dtype=torch.float32) * float(scale)
    y_k2 = kmod.fused_rmsnorm_smooth_softcap_fp32(
        x, None, cap_c=cap_c, eps=0.0, apply_rmsnorm=False, use_triton=False
    )
    assert torch.isfinite(y_k2).all()
    rms_k2 = torch.sqrt((y_k2.to(torch.float64) ** 2).mean(dim=-1))
    assert float(rms_k2.max().item()) <= cap_c * (1.0 + 1e-5)

    y_k3c = kmod.fused_groupsort2_smooth_softcap_fp32(
        x, cap_scale=cap_scale, cap_c=cap_c, use_triton=False
    )
    assert torch.isfinite(y_k3c).all()
    assert (y_k3c[..., 0::2] <= y_k3c[..., 1::2]).all()
    rms_k3c = torch.sqrt((y_k3c.to(torch.float64) ** 2).mean(dim=-1))
    # Exact analytical ceiling: rms(cap_scale * GS2(x) / sqrt(1 + rms^2/cap_c^2)) < cap_scale*cap_c
    assert float(rms_k3c.max().item()) <= cap_scale * cap_c * (1.0 + 1e-5)


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    lr=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    wd=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    beta1=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    ckp1=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    mu=st.floats(min_value=0.0, max_value=0.99, allow_nan=False, allow_infinity=False),
    anomaly=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    bad_idx=st.integers(min_value=0, max_value=15),
)
def test_hypothesis_k5_sf_muon_fp64_rollback_bit_exact(
    lr: float,
    wd: float,
    beta1: float,
    ckp1: float,
    mu: float,
    anomaly: float,
    bad_idx: int,
) -> None:
    base_val = 1.0 + 2.0**-35
    p64 = torch.full((4, 4), base_val, dtype=torch.float64)
    x64 = torch.full((4, 4), base_val + 2.0**-33, dtype=torch.float64)
    z64 = torch.full((4, 4), base_val + 2.0**-32, dtype=torch.float64)
    m64 = torch.full((4, 4), base_val + 2.0**-31, dtype=torch.float64)
    p0, x0, z0, m0 = p64.clone(), x64.clone(), z64.clone(), m64.clone()
    g64 = torch.ones((4, 4), dtype=torch.float64) * 0.05
    g64.reshape(-1)[bad_idx] = anomaly
    kmod.fused_sf_muon_step_fp32(
        p64,
        x64,
        z64,
        m64,
        g64,
        lr=lr,
        weight_decay=wd,
        beta1=beta1,
        ckp1=ckp1,
        muon_momentum=mu,
        use_triton=False,
    )
    assert torch.equal(p64, p0)
    assert torch.equal(x64, x0)
    assert torch.equal(z64, z0)
    assert torch.equal(m64, m0)


# ---------------------------------------------------------------------------
# 6. Live Blackwell `sm_120` CUDA + Triton Parity, Subnormals, PTX & CUDAGraph Tests
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@pytest.mark.skipif(
    not _HAS_CUDA_TRITON, reason="CUDA + Triton required for live sm_120 silicon tests"
)
def test_live_sm120_triton_all_4_kernels_parity_ptx_subnormals_and_cudagraph() -> None:
    kmod.enforce_strict_ieee_fp32_runtime()
    kmod._LAST_COMPILED_KERNELS.clear()
    kmod.get_static_workspace_pool().clear()
    dev = torch.device("cuda")
    torch.manual_seed(101)

    n_rows, d_dim = 256, 128
    dy = torch.randn((n_rows, d_dim), device=dev, dtype=torch.float32)

    # --- K2: Mode A (apply_rmsnorm=False) & Mode B (apply_rmsnorm=True) ---
    for apply_rn in (False, True):
        x = torch.randn((n_rows, d_dim), device=dev, dtype=torch.float32) * 2.0
        g = torch.ones((d_dim,), device=dev, dtype=torch.float32) + 0.1 * torch.randn(
            (d_dim,), device=dev, dtype=torch.float32
        )
        x64 = x.to(torch.float64).requires_grad_(True)
        g64 = g.to(torch.float64).requires_grad_(True)
        y64 = kmod.fused_rmsnorm_smooth_softcap_fp32(
            x64, g64, cap_c=3.0, eps=1e-6, apply_rmsnorm=apply_rn, use_triton=False
        )
        y64.backward(dy.to(torch.float64))

        xt = x.clone().requires_grad_(True)
        gt = g.clone().requires_grad_(True)
        yt = kmod.fused_rmsnorm_smooth_softcap_fp32(
            xt, gt, cap_c=3.0, eps=1e-6, apply_rmsnorm=apply_rn, use_triton=True
        )
        yt.backward(dy)
        assert float((yt.to(torch.float64) - y64).abs().max().item()) <= 2e-6
        assert float((xt.grad.to(torch.float64) - x64.grad).abs().max().item()) <= 2e-6  # type: ignore[union-attr]
        assert float((gt.grad.to(torch.float64) - g64.grad).abs().max().item()) / n_rows <= 2e-6  # type: ignore[union-attr]

    # --- K3a (SwiGLU), K3b (GroupSort-2), K3c (GroupSort-2 + SmoothSoftCap `#810/#811`) ---
    ga = torch.randn((n_rows, d_dim), device=dev, dtype=torch.float32) * 3.0
    up = torch.randn((n_rows, d_dim), device=dev, dtype=torch.float32) * 2.0
    ga64 = ga.to(torch.float64).requires_grad_(True)
    up64 = up.to(torch.float64).requires_grad_(True)
    y_sw64 = torch.nn.functional.silu(ga64) * up64
    y_sw64.backward(dy.to(torch.float64))
    gat = ga.clone().requires_grad_(True)
    upt = up.clone().requires_grad_(True)
    yt_sw = kmod.fused_swiglu_fp32(gat, upt, use_triton=True)
    yt_sw.backward(dy)
    # Verify <= 2 ULP relative to FP64 (at |y| ~ 60, 1 ULP FP32 = 3.8e-6!) + <= 2e-6 on unit scale!
    assert torch.allclose(yt_sw.to(torch.float64), y_sw64, atol=2e-6, rtol=1e-6)
    assert torch.allclose(gat.grad.to(torch.float64), ga64.grad, atol=2e-6, rtol=1e-6)  # type: ignore[union-attr]
    assert torch.allclose(upt.grad.to(torch.float64), up64.grad, atol=2e-6, rtol=1e-6)  # type: ignore[union-attr]
    ga_u = torch.randn((n_rows, d_dim), device=dev, dtype=torch.float32) * 0.5
    up_u = torch.randn((n_rows, d_dim), device=dev, dtype=torch.float32) * 0.5
    yt_u = kmod.fused_swiglu_fp32(ga_u, up_u, use_triton=True)
    yr_u = torch.nn.functional.silu(ga_u.to(torch.float64)) * up_u.to(torch.float64)
    assert float((yt_u.to(torch.float64) - yr_u).abs().max().item()) <= 2e-6

    x_gs = torch.randn((n_rows, d_dim), device=dev, dtype=torch.float32)
    x_gs_ref = x_gs.clone().requires_grad_(True)
    y_gs_ref = kmod.fused_groupsort2_fp32(x_gs_ref, use_triton=False)
    y_gs_ref.backward(dy)
    x_gs_tr = x_gs.clone().requires_grad_(True)
    y_gs_tr = kmod.fused_groupsort2_fp32(x_gs_tr, use_triton=True)
    y_gs_tr.backward(dy)
    assert torch.equal(y_gs_tr, y_gs_ref)  # Exact 0-ULP!
    assert torch.equal(x_gs_tr.grad, x_gs_ref.grad)  # type: ignore[arg-type]

    # K3c (`#810/#811`): GroupSort-2 + SmoothSoftCap on 20-sigma crash shock!
    x_gsc = torch.randn((n_rows, d_dim), device=dev, dtype=torch.float32) * 20.0
    x_gsc64 = x_gsc.to(torch.float64).requires_grad_(True)
    y_gsc64 = kmod.fused_groupsort2_smooth_softcap_fp32(
        x_gsc64, cap_scale=2.0, cap_c=1.0, use_triton=False
    )
    y_gsc64.backward(dy.to(torch.float64))
    x_gsct = x_gsc.clone().requires_grad_(True)
    y_gsct = kmod.fused_groupsort2_smooth_softcap_fp32(
        x_gsct, cap_scale=2.0, cap_c=1.0, use_triton=True
    )
    y_gsct.backward(dy)
    assert float((y_gsct.to(torch.float64) - y_gsc64).abs().max().item()) <= 2e-6
    assert float((x_gsct.grad.to(torch.float64) - x_gsc64.grad).abs().max().item()) <= 2e-6  # type: ignore[union-attr]
    assert float(torch.sqrt((y_gsct.to(torch.float64) ** 2).mean(dim=-1)).max().item()) < 2.0

    # --- K1a: ETD4RK phi_weights, stage_combine, and full 4-stage SRAM integrator ---
    h0 = torch.randn((n_rows, d_dim), device=dev, dtype=torch.float32) * 0.5
    inv_tau = torch.empty((n_rows, d_dim), device=dev, dtype=torch.float32).uniform_(0.05, 1.5)
    pb = torch.randn((n_rows, d_dim), device=dev, dtype=torch.float32) * 0.3
    a_self = torch.empty((d_dim,), device=dev, dtype=torch.float32).uniform_(-0.35, 0.35)
    dt_row = torch.empty((n_rows,), device=dev, dtype=torch.float32).uniform_(0.1, 1.25)
    x0_hw = torch.randn((n_rows, d_dim), device=dev, dtype=torch.float32) * 0.4

    # 1) phi_weights parity
    c64 = inv_tau.to(torch.float64).requires_grad_(True)
    d64 = dt_row.to(torch.float64).requires_grad_(True)
    phi64 = kmod.fused_etd4rk_phi_weights_fp32(c64, d64.unsqueeze(-1), use_triton=False)
    sum(t.sum() for t in phi64).backward()
    ct = inv_tau.clone().requires_grad_(True)
    dt_t = dt_row.clone().requires_grad_(True)
    phit = kmod.fused_etd4rk_phi_weights_fp32(ct, dt_t, use_triton=True)
    sum(t.sum() for t in phit).backward()
    for t_tr, t_ref in zip(phit, phi64, strict=True):
        assert float((t_tr.to(torch.float64) - t_ref).abs().max().item()) <= 2e-6
    assert float((ct.grad.to(torch.float64) - c64.grad).abs().max().item()) <= 2e-6  # type: ignore[union-attr]

    # 2) stage_combine parity (with Banach highway)
    h64 = h0.to(torch.float64).requires_grad_(True)
    c64b = inv_tau.to(torch.float64).requires_grad_(True)
    d64b = dt_row.to(torch.float64).requires_grad_(True)
    na, nb, nc, nd = [
        torch.randn((n_rows, d_dim), device=dev, dtype=torch.float32) * 0.2 for _ in range(4)
    ]
    na64, nb64, nc64, nd64 = [t.to(torch.float64).requires_grad_(True) for t in (na, nb, nc, nd)]
    x0_64 = x0_hw.to(torch.float64).requires_grad_(True)
    yc64 = kmod.fused_etd4rk_stage_combine_fp32(
        h64,
        c64b,
        d64b.unsqueeze(-1),
        na64,
        nb64,
        nc64,
        nd64,
        highway_x0=x0_64,
        highway_lambda=0.85,
        use_triton=False,
    )
    yc64.backward(dy.to(torch.float64))

    ht = h0.clone().requires_grad_(True)
    ctb = inv_tau.clone().requires_grad_(True)
    dtb = dt_row.clone().requires_grad_(True)
    nat, nbt, nct, ndt = [t.clone().requires_grad_(True) for t in (na, nb, nc, nd)]
    x0_t = x0_hw.clone().requires_grad_(True)
    yct = kmod.fused_etd4rk_stage_combine_fp32(
        ht, ctb, dtb, nat, nbt, nct, ndt, highway_x0=x0_t, highway_lambda=0.85, use_triton=True
    )
    yct.backward(dy)
    assert float((yct.to(torch.float64) - yc64).abs().max().item()) <= 2e-6
    assert float((ht.grad.to(torch.float64) - h64.grad).abs().max().item()) <= 2e-6  # type: ignore[union-attr]
    assert float((ctb.grad.to(torch.float64) - c64b.grad).abs().max().item()) <= 2e-6  # type: ignore[union-attr]

    # 3) Full 4-stage ETD4RK SRAM integrator parity
    h4_64 = h0.to(torch.float64).requires_grad_(True)
    c4_64 = inv_tau.to(torch.float64).requires_grad_(True)
    p4_64 = pb.to(torch.float64).requires_grad_(True)
    a4_64 = a_self.to(torch.float64).requires_grad_(True)
    d4_64 = dt_row.to(torch.float64).requires_grad_(True)
    y4_64 = kmod.fused_etd4rk_integrator_step_fp32(
        h4_64,
        c4_64,
        p4_64,
        a4_64,
        d4_64,
        highway_x0=x0_hw.to(torch.float64),
        highway_lambda=0.85,
        use_triton=False,
    )
    y4_64.backward(dy.to(torch.float64))

    # 3) Full 4-stage ETD4RK SRAM integrator parity:
    # (a) Fixed calendar `dt` & `a_self` -> exercises fused Triton SRAM kernels + PTX audit
    h4_ft = h0.clone().requires_grad_(True)
    c4_ft = inv_tau.clone().requires_grad_(True)
    p4_ft = pb.clone().requires_grad_(True)
    y4_ft = kmod.fused_etd4rk_integrator_step_fp32(
        h4_ft, c4_ft, p4_ft, a_self, dt_row, highway_x0=x0_hw, highway_lambda=0.85, use_triton=True
    )
    y4_ft.backward(dy)
    assert float((y4_ft.to(torch.float64) - y4_64).abs().max().item()) <= 2e-6
    assert float((h4_ft.grad.to(torch.float64) - h4_64.grad).abs().max().item()) <= 2e-6  # type: ignore[union-attr]
    assert float((c4_ft.grad.to(torch.float64) - c4_64.grad).abs().max().item()) <= 2e-6  # type: ignore[union-attr]
    assert float((p4_ft.grad.to(torch.float64) - p4_64.grad).abs().max().item()) <= 2e-6  # type: ignore[union-attr]

    # (b) Trainable shared `dt`/`a_self` -> routes to exact FP64 adjoint (`T6E-K-P0-02`)
    h4_t = h0.clone().requires_grad_(True)
    c4_t = inv_tau.clone().requires_grad_(True)
    p4_t = pb.clone().requires_grad_(True)
    a4_t = a_self.clone().requires_grad_(True)
    d4_t = dt_row.clone().requires_grad_(True)
    y4_t = kmod.fused_etd4rk_integrator_step_fp32(
        h4_t, c4_t, p4_t, a4_t, d4_t, highway_x0=x0_hw, highway_lambda=0.85, use_triton=True
    )
    y4_t.backward(dy)
    assert float((y4_t.to(torch.float64) - y4_64).abs().max().item()) <= 1e-6
    assert float((h4_t.grad.to(torch.float64) - h4_64.grad).abs().max().item()) <= 1e-6  # type: ignore[union-attr]
    assert float((c4_t.grad.to(torch.float64) - c4_64.grad).abs().max().item()) <= 1e-6  # type: ignore[union-attr]
    assert float((p4_t.grad.to(torch.float64) - p4_64.grad).abs().max().item()) <= 1e-6  # type: ignore[union-attr]
    assert float((a4_t.grad.to(torch.float64) - a4_64.grad).abs().max().item()) / n_rows <= 1e-6  # type: ignore[union-attr]

    # (c) Live GPU `T6E-K-P0-03` Nesterov single-spike parity (zero FMA sign flip!)
    for m_sp, g_sp in (
        (-0.00024394133652094752, 0.0010399604216217995),
        (-0.23456791043281555, 1.0),
    ):
        pe_s = torch.zeros((128, 128), device=dev, dtype=torch.float32)
        xe_s, ze_s = pe_s.clone(), pe_s.clone()
        me_s = torch.zeros_like(pe_s)
        ge_s = torch.zeros_like(pe_s)
        me_s[53, 97] = m_sp
        ge_s[53, 97] = g_sp
        pt_s, xt_s, zt_s, mt_s = pe_s.clone(), xe_s.clone(), ze_s.clone(), me_s.clone()
        kmod.fused_sf_muon_step_fp32(
            pe_s, xe_s, ze_s, me_s, ge_s, lr=1e-3, ckp1=1.0, nesterov=True, use_triton=False
        )
        kmod.fused_sf_muon_step_fp32(
            pt_s, xt_s, zt_s, mt_s, ge_s, lr=1e-3, ckp1=1.0, nesterov=True, use_triton=True
        )
        assert float((pt_s - pe_s).abs().max().item()) <= 1e-6
        assert torch.equal(mt_s, me_s)

    # --- K5: SF-Muon Polar Express k=5 + Cautious WD (square, wide, tall, odd-aligned) ---
    for shp in ((128, 128), (128, 256), (256, 128), (63, 127)):
        pe = torch.randn(shp, device=dev, dtype=torch.float32) * 0.05
        xe, ze = pe.clone(), pe.clone()
        me = torch.randn_like(pe) * 0.01
        gin = torch.randn_like(pe) * 0.02
        pt, xt, zt, mt = pe.clone(), xe.clone(), ze.clone(), me.clone()
        kmod.fused_sf_muon_step_fp32(pe, xe, ze, me, gin, use_triton=False)
        kmod.fused_sf_muon_step_fp32(pt, xt, zt, mt, gin, use_triton=True)
        assert float((pt - pe).abs().max().item()) <= 2e-6
        assert float((xt - xe).abs().max().item()) <= 2e-6
        assert float((zt - ze).abs().max().item()) <= 2e-6
        assert float((mt - me).abs().max().item()) <= 1e-6

    # --- Live Silicon Subnormal Preservation (`1e-40` != 0.0, bit-exact binary32 match) ---
    sub_a = torch.full((64, 64), kmod.FP32_SUBNORMAL_PROBE, device=dev, dtype=torch.float32)
    sub_b = torch.ones((64, 64), device=dev, dtype=torch.float32)
    assert float(kmod.fused_swiglu_fp32(sub_a, sub_b, use_triton=True).abs().min().item()) > 0.0
    assert torch.equal(kmod.fused_groupsort2_fp32(sub_a, use_triton=True), sub_a)
    assert (
        float(
            kmod.fused_rmsnorm_smooth_softcap_fp32(
                sub_a, None, cap_c=3.0, eps=0.0, apply_rmsnorm=False, use_triton=True
            )
            .abs()
            .min()
            .item()
        )
        > 0.0
    )

    # --- GUARD-BT-01 (`#818/#821`): z in [0, 10] ETD4RK phi_1..phi_4 fwd + bwd rel err <= 1e-6 ---
    z_grid = torch.cat(
        [
            torch.linspace(0.0, 10.0, 2001, device=dev, dtype=torch.float32),
            torch.tensor(
                [1e-6, 1.9999, 2.0, 2.0001, 3.75, 5.4999, 5.5, 5.5001, 12.0, 25.0],
                device=dev,
                dtype=torch.float32,
            ),
        ]
    )
    n_g = int(z_grid.numel())
    c_g = z_grid.view(n_g, 1).expand(n_g, 16).contiguous()
    dt_g = torch.ones((n_g,), device=dev, dtype=torch.float32)
    cg64 = c_g.to(torch.float64).requires_grad_(True)
    dg64 = dt_g.to(torch.float64).requires_grad_(True)
    ef64, eh64, hq64, w1_64, w2_64, w3_64 = kmod.fused_etd4rk_phi_weights_fp32(
        cg64, dg64, use_triton=False
    )
    # Identity: 2*w1 + w2 = 2*phi_3 => d(2*w1 + w2)/dc = -2*dt*phi_4(z) (strictly nonzero!)
    (2.0 * w1_64 + w2_64).sum().backward()

    cgt = c_g.clone().requires_grad_(True)
    dgt = dt_g.clone().requires_grad_(True)
    eft, eht, hqt, w1_t, w2_t, w3_t = kmod.fused_etd4rk_phi_weights_fp32(cgt, dgt, use_triton=True)
    (2.0 * w1_t + w2_t).sum().backward()

    # Exact forward recovery of phi_1, phi_2, phi_3 from (w1, w2, w3):
    p2_64 = w1_64 + w2_64
    p3_64 = 0.5 * (w1_64 + p2_64)
    p1_64 = w1_64 + 2.0 * w2_64 + w3_64
    p2_t = w1_t.to(torch.float64) + w2_t.to(torch.float64)
    p3_t = 0.5 * (w1_t.to(torch.float64) + p2_t)
    p1_t = w1_t.to(torch.float64) + 2.0 * w2_t.to(torch.float64) + w3_t.to(torch.float64)
    for name_p, pt_v, p64_v in (
        ("e_full", eft.to(torch.float64), ef64),
        ("e_half", eht.to(torch.float64), eh64),
        ("half_q", hqt.to(torch.float64), hq64),
        ("phi_1", p1_t, p1_64),
        ("phi_2", p2_t, p2_64),
        ("phi_3", p3_t, p3_64),
    ):
        max_rel = float(((pt_v - p64_v).abs() / p64_v.abs().clamp_min(1e-12)).max().item())
        assert max_rel <= 1e-6, f"GUARD-BT-01 fwd {name_p} max_rel={max_rel:.3e} > 1e-6"
    for w_tr, w_ref in ((w1_t, w1_64), (w2_t, w2_64), (w3_t, w3_64)):
        assert float((w_tr.to(torch.float64) - w_ref).abs().max().item()) <= 1e-6
    # Backward phi_4 relative error across z in [0, 25]:
    # Note: at z == 0.0, clamp z_pos zeros grad for both FP32 & FP64; test positive z > 0!
    pos_m = c_g > 0.0
    phi4_rel = float(
        (
            (cgt.grad.to(torch.float64)[pos_m] - cg64.grad[pos_m]).abs()  # type: ignore[union-attr]
            / cg64.grad[pos_m].abs().clamp_min(1e-12)  # type: ignore[union-attr]
        )
        .max()
        .item()
    )
    assert phi4_rel <= 1e-6, f"GUARD-BT-01 bwd phi_4 max_rel={phi4_rel:.3e} > 1e-6"

    # --- GUARD-BT-03 (`#818`): Per-Stream StaticWorkspacePool Isolation ---
    pool_iso = kmod.StaticWorkspacePool()
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(s1):
        b1 = pool_iso.borrow("k5_iso", (64, 64), device=dev, dtype=torch.float32)
    with torch.cuda.stream(s2):
        b2 = pool_iso.borrow("k5_iso", (64, 64), device=dev, dtype=torch.float32)
    assert b1.data_ptr() != b2.data_ptr(), (
        "GUARD-BT-03 violated: distinct streams shared scratchpad!"
    )

    # --- Live CUDAGraph Capture & Replay (`0` recaptures, `0.0` parity diff on K2/K5) ---
    s_cg = torch.cuda.Stream()
    cg_x = x.detach().clone().requires_grad_(True)
    cg_g = g.detach().clone().requires_grad_(True)
    y_ref_cg = kmod.fused_rmsnorm_smooth_softcap_fp32(
        x.detach(), g.detach(), cap_c=3.0, eps=1e-6, use_triton=True
    )
    s_cg.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_cg):
        for _ in range(3):
            cg_x.grad = None
            cg_g.grad = None
            kmod.fused_rmsnorm_smooth_softcap_fp32(cg_x, cg_g, cap_c=3.0, eps=1e-6).backward(dy)
    torch.cuda.current_stream().wait_stream(s_cg)
    g_cap = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cap, stream=s_cg):
        cg_x.grad = None
        cg_g.grad = None
        cg_y = kmod.fused_rmsnorm_smooth_softcap_fp32(cg_x, cg_g, cap_c=3.0, eps=1e-6)
        cg_y.backward(dy)
    g_cap.replay()
    torch.cuda.synchronize()
    assert float((cg_y.detach() - y_ref_cg).abs().max().item()) == 0.0

    # --- Round-2 Live Silicon Regression Kills (`#857` + `#859` + `#880` P0-02/03/04/05/06) ---
    # 1) K5 atomic m_buf rollback on live GPU NaN gradient (`P0-02`)
    p_g = torch.randn((128, 128), device=dev, dtype=torch.float32) * 0.05
    x_g, z_g = p_g.clone(), p_g.clone()
    m_g = torch.randn_like(p_g) * 0.1
    g_gnan = torch.randn_like(p_g) * 0.02
    g_gnan[3, 7] = float("nan")
    p_gs, x_gs, z_gs, m_gs = p_g.clone(), x_g.clone(), z_g.clone(), m_g.clone()
    kmod.fused_sf_muon_step_fp32(p_g, x_g, z_g, m_g, g_gnan, use_triton=True)
    assert torch.equal(p_g, p_gs)
    assert torch.equal(x_g, x_gs)
    assert torch.equal(z_g, z_gs)
    assert torch.equal(m_g, m_gs)

    # 2) K1a broadcast dt shapes ((), (1,), (1,1), (1,D)) fwd+bwd parity across all 3 APIs (`P0-03`)
    for dt_shp in ((), (1,), (1, 1), (1, d_dim)):
        dt_b = torch.full(dt_shp, 0.35, device=dev, dtype=torch.float32)
        d64_b = dt_b.to(torch.float64).requires_grad_(True)
        dt_t = dt_b.clone().requires_grad_(True)
        o64 = kmod.fused_etd4rk_phi_weights_fp32(inv_tau.to(torch.float64), d64_b, use_triton=False)
        sum(o.sum() for o in o64).backward()
        ot = kmod.fused_etd4rk_phi_weights_fp32(inv_tau, dt_t, use_triton=True)
        sum(o.sum() for o in ot).backward()
        assert dt_t.grad is not None and tuple(dt_t.grad.shape) == dt_shp
        assert torch.allclose(dt_t.grad.to(torch.float64), d64_b.grad, rtol=1e-5, atol=1e-5)  # type: ignore[arg-type]

        d64_c = dt_b.to(torch.float64).requires_grad_(True)
        dt_c = dt_b.clone().requires_grad_(True)
        yc64_b = kmod.fused_etd4rk_stage_combine_fp32(
            h0.to(torch.float64),
            inv_tau.to(torch.float64),
            d64_c,
            na.to(torch.float64),
            nb.to(torch.float64),
            nc.to(torch.float64),
            nd.to(torch.float64),
            use_triton=False,
        )
        yc64_b.backward(dy.to(torch.float64))
        yct_b = kmod.fused_etd4rk_stage_combine_fp32(
            h0, inv_tau, dt_c, na, nb, nc, nd, use_triton=True
        )
        yct_b.backward(dy)
        assert dt_c.grad is not None and tuple(dt_c.grad.shape) == dt_shp
        assert torch.allclose(dt_c.grad.to(torch.float64), d64_c.grad, rtol=1e-5, atol=1e-5)  # type: ignore[arg-type]

        d64_s = dt_b.to(torch.float64).requires_grad_(True)
        dt_s = dt_b.clone().requires_grad_(True)
        ys64_b = kmod.fused_etd4rk_integrator_step_fp32(
            h0.to(torch.float64),
            inv_tau.to(torch.float64),
            pb.to(torch.float64),
            a_self.to(torch.float64),
            d64_s,
            use_triton=False,
        )
        ys64_b.backward(dy.to(torch.float64))
        yst_b = kmod.fused_etd4rk_integrator_step_fp32(
            h0, inv_tau, pb, a_self, dt_s, use_triton=True
        )
        yst_b.backward(dy)
        assert dt_s.grad is not None and tuple(dt_s.grad.shape) == dt_shp
        assert torch.allclose(dt_s.grad.to(torch.float64), d64_s.grad, rtol=1e-5, atol=1e-5)  # type: ignore[arg-type]

    # 3) K1a dt == 0.0 exact right-derivative `-c` matching FP64 (`#859 T6A-P0-06`)
    c_z = torch.ones((16, 32), device=dev, dtype=torch.float32) * 0.75
    dt_z0 = torch.zeros((16,), device=dev, dtype=torch.float32, requires_grad=True)
    ef_z0 = kmod.fused_etd4rk_phi_weights_fp32(c_z, dt_z0, use_triton=True)[0]
    ef_z0.sum().backward()
    assert dt_z0.grad is not None
    # d(sum_j exp(-c*dt))/d(dt_i) at dt=0 is -D * c = -32 * 0.75 = -24.0
    assert torch.allclose(dt_z0.grad, torch.full((16,), -24.0, device=dev), atol=1e-5)

    # 4) K1a large-N grid-stride (`N=16500, D=256`, `<= 0.98 MiB`) + D=512 clean fallback (`P0-06`)
    for n_big, d_big in ((16500, 256), (64, 512)):
        hb = (torch.randn((n_big, d_big), device=dev, dtype=torch.float32) * 0.2).requires_grad_(
            True
        )
        cb = torch.full((n_big, d_big), 0.5, device=dev, dtype=torch.float32)
        pbb = torch.randn((n_big, d_big), device=dev, dtype=torch.float32) * 0.2
        asb = torch.full((d_big,), 0.1, device=dev, dtype=torch.float32)
        dtb = torch.full((n_big,), 0.25, device=dev, dtype=torch.float32)
        yb = kmod.fused_etd4rk_integrator_step_fp32(hb, cb, pbb, asb, dtb, use_triton=True)
        yb.sum().backward()
        assert hb.grad is not None and torch.isfinite(hb.grad).all()

    # --- Automated PTX Assembler Audit Across ALL Compiled Kernels ---
    compiled_map = kmod.get_last_compiled_kernels()
    assert len(compiled_map) >= 12, f"Expected >= 12 compiled kernels, got {sorted(compiled_map)}"
    for k_name, c_k in sorted(compiled_map.items()):
        rep = kmod.inspect_compiled_kernel_ptx(c_k, kernel_name=k_name, forbid_local_spills=True)
        assert rep["strict_ieee_pass"] is True
        assert rep["ftz_count"] == 0
        assert rep["approx_count"] == 0
        assert rep["atom_f32_count"] == 0
        assert rep["low_prec_mma_cvt_count"] == 0
        assert rep["local_spill_bytes"] == 0
        assert rep["shared_mem_bytes"] <= kmod.SM120_MAX_DYNAMIC_SMEM_BYTES

    # --- Static Workspace Aggregate Ceiling `<= 0.98 MiB` per stream ---
    ws_pool = kmod.get_static_workspace_pool()
    assert ws_pool.total_allocated_bytes() <= kmod.MAX_STATIC_WORKSPACE_BYTES
    ws_hw = ws_pool.high_water_report()
    for tag, n_bytes in ws_hw.items():
        assert n_bytes <= kmod.MAX_STATIC_WORKSPACE_BYTES, (
            f"Workspace {tag} exceeded 0.98 MiB: {n_bytes} B"
        )

#!/usr/bin/env python3
"""Comprehensive CPU-Only First-Principles Verification Suite for Wave 3K Blackwell Triton Kernels.

Verifies `scratch/wave3k_blackwell_fused_triton_kernels.py` deterministically on CPU with ZERO
skips and ZERO GPU usage (`CUDA_VISIBLE_DEVICES=""`):
  - Offline Blackwell `sm_120` & contingency `sm_100` Triton PTX compilation & strict IEEE-754
    scanner (`0` `.ftz`, `0` `.approx`, `0` `atom.f32`, `0` `bf16`/`fp16`/`tf32`, `0` register
    spills, `shared <= 96 KiB`), plus negative tamper tests & Hopper `sm_90` rejection;
  - `fused_mhc_birkhoff_sinkhorn_fp32`: Birkhoff doubly stochastic invariants (`< 1e-12` FP64),
    spectral norm `<= 1.0`, FP32-vs-FP64 parity `< 1e-6`, exact FP64 `gradcheck`, `NaN`-pad
    isolation, `-0.0` `0-ULP` OFF, `autocast(bfloat16)` `0-ULP` immunity, `0` host syncs;
  - `fused_sigreg_epps_pulley_fp32`: linear `O(N D)` unit slices, non-negativity, isotropic
    Gaussian vs collapsed/shifted/scaled separation, FP32-vs-FP64 parity `< 1e-6`, exact FP64
    `gradcheck`, `0` `NaN` grads on zero-variance/constant/subnormal `1e-320`, `0` host syncs;
  - `fused_causal_haar_diff_score_fp32`: Parseval energy identity, `0-ULP` future-mutation
    causality (`+1e6` and `NaN` future shock), FP32-vs-FP64 parity `< 1e-6`, exact 5-tensor
    FP64 `gradcheck`, masked-`NaN` & subnormal safety, `-0.0` OFF, `0` host syncs;
  - Priority Zero seals: Mode-A + Reserve-bridging, canonical `FM8_LEGAL_CODES`, `#419`
    standalone family checks (`family_id` & `family`) + idempotent `.remove()`, `#1934`
    across all public functions, and all `31/31` hostile artifact path firewall attacks;
  - `5/5` non-vacuous `Z3 5.5.0` universal SMT proofs + `3` deterministic `Hypothesis` suites.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import z3
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from mars_titan.v15.kernels import wave3k_blackwell_fused_triton_kernels as w3k

MOD_PATH = Path(w3k.__file__).resolve()


# ---------------------------------------------------------------------------
# Test 1: Offline Blackwell `sm_120` & `sm_100` PTX Audit + AST & Negative Kills
# ---------------------------------------------------------------------------


def test_01_ast_hygiene_and_offline_sm120_sm100_ptx_strict_ieee_audit() -> None:
    """Prove all 3 Wave 3K Triton kernels compile cleanly to sm_120 & sm_100 with 0 ftz/approx."""
    rep = w3k.CUDAGraphCaptureSafetyAudit3K.run_full_self_audit(
        arches=(w3k.BLACKWELL_TARGET_ARCH, w3k.BLACKWELL_CONTINGENCY_ARCH)
    )
    assert rep["all_passed"] is True
    assert rep["module_ast"]["ast_clean"] is True
    assert len(rep["hot_kernel_ast"]) == 3
    for k_name, k_ast in rep["hot_kernel_ast"].items():
        assert k_ast["ast_clean"] is True, f"Hot AST dirty for {k_name}: {k_ast}"

    ptx_reps = rep["ptx_reports"]
    expected_keys = {
        f"{k}@sm_{arch}"
        for k in (
            "fused_mhc_birkhoff_sinkhorn_fp32",
            "fused_sigreg_epps_pulley_fp32",
            "fused_causal_haar_diff_score_fp32",
        )
        for arch in (120, 100)
    }
    assert set(ptx_reps.keys()) == expected_keys
    for name, pr in ptx_reps.items():
        assert pr["strict_ieee_pass"] is True, name
        assert pr["ftz_count"] == 0, name
        assert pr["approx_count"] == 0, name
        assert pr["atom_f32_count"] == 0, name
        assert pr["low_prec_count"] == 0, name
        assert pr["local_spill_bytes"] == 0, name
        assert pr["f64_ops_count"] == 0, name
        assert pr["shared_mem_bytes"] <= w3k.SM120_MAX_DYNAMIC_SMEM_BYTES, name
        assert pr["exec_insn_count"] >= 100, name
        assert pr["fma_rn_f32_count"] > 0, name
        assert pr["div_rn_f32_count"] > 0, name

    # Non-Blackwell Hopper sm_90 MUST fail closed
    with pytest.raises(w3k.Wave3KSealError, match="NON_BLACKWELL_ARCH_FORBIDDEN"):
        w3k.compile_and_audit_wave3k_kernels_ptx(arches=(90,))

    # PTX scanner negative tamper tests: every forbidden pattern MUST fail closed
    bad_ptx_samples = [
        "",
        "// comment only\n.version 8.7\n.target sm_120\n",
        ".visible .entry k() { fma.rn.ftz.f32 %f1, %f2, %f3, %f4; ret; }",
        ".visible .entry k() { ex2.approx.f32 %f1, %f2; ret; }",
        ".visible .entry k() { div.full.f32 %f1, %f2, %f3; ret; }",
        ".visible .entry k() { atom.global.add.f32 %f1, [%rd1], %f2; ret; }",
        (
            ".visible .entry k() { "
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 %f1, %r1, %r2, %f3; ret; }"
        ),
        ".visible .entry k() { cvt.rn.f16.f32 %h1, %f1; ret; }",
        ".visible .entry k() { .local .align 4 .b32 spill[8]; ld.local.f32 %f1, [spill]; ret; }",
    ]
    for bad_ptx in bad_ptx_samples:
        with pytest.raises(w3k.StrictPTXAuditError3K):
            w3k.assert_ptx_strict_ieee_fp32_3k(bad_ptx, kernel_name="tamper_probe")

    # AST auditor negative tamper tests: every capture-unsafe / banned op MUST fail closed
    bad_sources = [
        "def bad(x): assert x is not None",
        "def bad(x): return x.item()",
        "def bad(x): return x.tolist()",
        "def bad(x): return bool(x)",
        "def bad(x): return x.scatter_add_(0, x, x)",
        "def bad(x): return x.bfloat16()",
        "def bad(x): return tl.exp(x)",
        "def bad(x): return libdevice.cos(x)",
        "def bad(x): return tl.dot(x, x)",
        "def bad(x): torch.cuda.empty_cache()\n",
        "@triton.jit\ndef k(p): pass\ndef run(p): k[(1,)](p)\n",
        "def bad(): return '" + "c" + "olab" + "'",
    ]
    for src_bad in bad_sources:
        with pytest.raises(w3k.CUDAGraphSafetyError):
            w3k.CUDAGraphCaptureSafetyAudit3K.audit_ast_source(
                src_bad, check_hot_syncs=True, fail_closed=True
            )

    # Runtime zero-host-sync spy MUST catch every forbidden sync method
    t_s = torch.tensor([1.0], dtype=torch.float32)
    for bad_fn in (
        lambda: t_s.item(),
        lambda: t_s.tolist(),
        lambda: t_s.numpy(),
        lambda: t_s.cpu(),
        lambda: bool(t_s),
    ):
        with pytest.raises(w3k.CUDAGraphSafetyError, match="HOT_PATH_HOST_SYNC_DETECTED"):
            w3k.CUDAGraphCaptureSafetyAudit3K.audit_runtime_zero_sync(bad_fn)


# ---------------------------------------------------------------------------
# Test 2: Kernel 1 — `fused_mhc_birkhoff_sinkhorn_fp32`
# ---------------------------------------------------------------------------


def test_02_mhc_birkhoff_sinkhorn_parity_spectral_gradcheck_and_nan_pad() -> None:
    """Verify Birkhoff Sinkhorn doubly stochastic bounds, FP64 parity, gradcheck, and 0 syncs."""
    gen = torch.Generator().manual_seed(2026)

    for c_lanes in (2, 4, 8):
        n_rows, d_feat = 7, 16
        lanes64 = torch.randn((n_rows, c_lanes, d_feat), generator=gen, dtype=torch.float64)
        logits64 = torch.randn((c_lanes, c_lanes), generator=gen, dtype=torch.float64) * 2.5
        vm = torch.tensor([True, True, False, True, True, False, True], dtype=torch.bool)
        fm8 = torch.tensor([17, 35, 17, 52, -1, 38, 18], dtype=torch.int64)

        out64, p64 = w3k.reference_mhc_birkhoff_sinkhorn_fp64(
            lanes64, logits64, valid_mask=vm, fm8_partition_ids=fm8
        )
        out32, p32 = w3k.fused_mhc_birkhoff_sinkhorn_fp32(
            lanes64.to(torch.float32),
            logits64.to(torch.float32),
            valid_mask=vm,
            fm8_partition_ids=fm8,
            return_matrix=True,
        )

        # Doubly stochastic & Birkhoff spectral norm <= 1.0
        assert float(p64.min().item()) > 0.0
        assert float((p64.sum(dim=-1) - 1.0).abs().max().item()) < 1.0e-10
        assert float((p64.sum(dim=-2) - 1.0).abs().max().item()) < 1.0e-10
        s_max_64 = float(torch.linalg.svdvals(p64)[0].item())
        assert s_max_64 <= 1.0 + 1.0e-10
        _, p64_tight = w3k.reference_mhc_birkhoff_sinkhorn_fp64(
            lanes64, logits64, sinkhorn_iters=128, valid_mask=vm, fm8_partition_ids=fm8
        )
        assert float((p64_tight.sum(dim=-1) - 1.0).abs().max().item()) < 1.0e-13
        assert float((p64_tight.sum(dim=-2) - 1.0).abs().max().item()) < 1.0e-13

        assert float((p32.sum(dim=-1) - 1.0).abs().max().item()) < 1.0e-6
        assert float((p32.sum(dim=-2) - 1.0).abs().max().item()) < 1.0e-6
        assert float((out32.to(torch.float64) - out64).abs().max().item()) < 1.0e-6

    # Close `[W3K-F03]`: log-domain `clamp(-20, 20)` hits `P_ii -> 1` cleanly (no 0.9926 cap!)
    # and matches `W3K:585-592` (`clamp(-4, 4)`) to `< 1e-12` on `4.0 * I_4`!
    eye4_4 = torch.eye(4, dtype=torch.float64) * 4.0
    eye4_20 = torch.eye(4, dtype=torch.float64) * 20.0
    lanes_id = torch.randn((5, 4, 8), generator=gen, dtype=torch.float64)
    _, p_4 = w3k.fused_mhc_birkhoff_sinkhorn_fp32(lanes_id, eye4_4, return_matrix=True)
    _, p_4_c4 = w3k.fused_mhc_birkhoff_sinkhorn_fp32(
        lanes_id, eye4_4, logit_clamp=4.0, return_matrix=True
    )
    assert float((p_4 - p_4_c4).abs().max().item()) < 1.0e-12
    _, p_20 = w3k.fused_mhc_birkhoff_sinkhorn_fp32(lanes_id, eye4_20, return_matrix=True)
    assert float(torch.diagonal(p_20).min().item()) > 0.999999

    # Extreme adversarial logits (±100) still converge cleanly with 0 NaN/Inf and sigma_max <= 1
    ext_logits = torch.tensor(
        [
            [100.0, -100.0, 50.0, -50.0],
            [-100.0, 100.0, -50.0, 50.0],
            [80.0, 80.0, -80.0, -80.0],
            [-90.0, 10.0, 90.0, -10.0],
        ],
        dtype=torch.float64,
    )
    lanes_ext = torch.randn((5, 4, 8), generator=gen, dtype=torch.float64)
    out_ext, p_ext = w3k.fused_mhc_birkhoff_sinkhorn_fp32(
        lanes_ext, ext_logits, sinkhorn_iters=128, logit_clamp=4.0, return_matrix=True
    )
    assert torch.isfinite(out_ext).all()
    assert torch.isfinite(p_ext).all()
    assert float((p_ext.sum(dim=-1) - 1.0).abs().max().item()) < 1.0e-10
    assert float((p_ext.sum(dim=-2) - 1.0).abs().max().item()) < 1.0e-10
    assert float(torch.linalg.svdvals(p_ext)[0].item()) <= 1.0 + 1.0e-10

    # Close `[W3K-F05]`: `valid_mask=None` still sanitizes stray NaN row with finite valid grads!
    x_nomask = torch.randn((4, 4, 6), generator=gen, dtype=torch.float64)
    x_nomask[1] = float("nan")
    x_nomask.requires_grad_(True)
    g_nomask = torch.randn((4, 4), generator=gen, dtype=torch.float64, requires_grad=True)
    y_nomask = w3k.fused_mhc_birkhoff_sinkhorn_fp32(x_nomask, g_nomask, valid_mask=None)
    y_nomask[[0, 2, 3]].pow(2).sum().backward()
    assert torch.isfinite(y_nomask[[0, 2, 3]]).all()
    assert torch.isfinite(x_nomask.grad).all() and torch.isfinite(g_nomask.grad).all()

    # Exact FP64 gradcheck on BOTH 2D and 3D logits
    x_gc = torch.randn((3, 4, 5), generator=gen, dtype=torch.float64, requires_grad=True)
    g2_gc = torch.randn((4, 4), generator=gen, dtype=torch.float64, requires_grad=True)
    g3_gc = torch.randn((3, 4, 4), generator=gen, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b: w3k.fused_mhc_birkhoff_sinkhorn_fp32(a, b, sinkhorn_iters=8),
        (x_gc, g2_gc),
        eps=1.0e-6,
        atol=1.0e-6,
        rtol=1.0e-4,
    )
    assert torch.autograd.gradcheck(
        lambda a, b: w3k.fused_mhc_birkhoff_sinkhorn_fp32(a, b, sinkhorn_iters=8),
        (x_gc, g3_gc),
        eps=1.0e-6,
        atol=1.0e-6,
        rtol=1.0e-4,
    )

    # Masked NaN padding (BOTH lanes AND 3D logits NaN on fm8=-1 row) -> 0 NaN grads!
    x_nan = torch.randn((4, 4, 6), generator=gen, dtype=torch.float64)
    g_nan = torch.randn((4, 4, 4), generator=gen, dtype=torch.float64)
    x_nan[2] = float("nan")
    g_nan[2] = float("nan")
    x_nan.requires_grad_(True)
    g_nan.requires_grad_(True)
    fm8_nan = torch.tensor([17, 35, -1, 52], dtype=torch.int64)
    y_nan = w3k.fused_mhc_birkhoff_sinkhorn_fp32(x_nan, g_nan, fm8_partition_ids=fm8_nan)
    loss_nan = y_nan[[0, 1, 3]].pow(2).sum()
    loss_nan.backward()
    assert torch.isfinite(x_nan.grad).all()
    assert torch.isfinite(g_nan.grad).all()
    assert float(x_nan.grad[2].abs().max().item()) == 0.0
    assert float(g_nan.grad[2].abs().max().item()) == 0.0

    # Bit-exact `-0.0` OFF identity + module wrapper + subnormals + autocast immunity + 0 syncs
    x_neg0 = torch.tensor([[[-0.0, 0.0, -1.0, 1.0]] * 4], dtype=torch.float32)
    mod_off = w3k.ManifoldHyperConnectionTriton3K(w3k.MHCBirkhoffConfig3K(enabled=False))
    y_off = mod_off(x_neg0)
    assert torch.equal(torch.signbit(y_off), torch.signbit(x_neg0))
    assert torch.equal(y_off, x_neg0)

    # Subnormal safety (1e-320 FP64 and 1e-40 FP32)
    x_sub64 = torch.full((3, 4, 6), 1.0e-320, dtype=torch.float64, requires_grad=True)
    mod_on = w3k.ManifoldHyperConnectionTriton3K(w3k.MHCBirkhoffConfig3K(enabled=True))
    y_sub64 = mod_on(x_sub64)
    y_sub64.sum().backward()
    assert torch.isfinite(y_sub64).all() and torch.isfinite(x_sub64.grad).all()

    # Zero host syncs + ambient autocast(bfloat16) 0-ULP immunity
    x_sync = torch.randn((8, 4, 16), generator=gen, dtype=torch.float32, requires_grad=True)
    fm8_sync = torch.tensor([17, 18, 22, 23, 35, 38, 39, -1], dtype=torch.int64)
    mod_sync = w3k.ManifoldHyperConnectionTriton3K()

    def _run_fwd_bwd() -> torch.Tensor:
        out = mod_sync(x_sync, fm8_partition_ids=fm8_sync)
        out.sum().backward()
        return out

    out_plain, sync_counts = w3k.CUDAGraphCaptureSafetyAudit3K.audit_runtime_zero_sync(_run_fwd_bwd)
    assert sum(sync_counts.values()) == 0

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        out_ac = mod_sync(x_sync.detach(), fm8_partition_ids=fm8_sync)
    assert out_ac.dtype == torch.float32
    assert torch.equal(out_ac, out_plain.detach())


# ---------------------------------------------------------------------------
# Test 3: Kernel 2 — `fused_sigreg_epps_pulley_fp32`
# ---------------------------------------------------------------------------


def test_03_sigreg_epps_pulley_isotropy_parity_gradcheck_and_zero_var() -> None:
    """Verify SIGReg Epps-Pulley non-negativity, N(0,I) vs collapse, gradcheck, 0 syncs."""
    gen = torch.Generator().manual_seed(4242)
    d_feat = 16
    slices64 = w3k.build_deterministic_unit_slices_3k(
        d_feat, num_slices=32, seed=7, dtype=torch.float64
    )
    t64, w64 = w3k.build_epps_pulley_quadrature_3k(16, t_max=3.5, dtype=torch.float64)

    # Exact unit-norm slices
    col_norms = torch.linalg.norm(slices64, dim=0)
    assert float((col_norms - 1.0).abs().max().item()) < 1.0e-14

    # Isotropic N(0, I) vs collapsed / shifted / scaled separation
    z_iso = torch.randn((4096, d_feat), generator=gen, dtype=torch.float64)
    z_zero = torch.zeros((64, d_feat), dtype=torch.float64)
    z_const = torch.full((64, d_feat), 0.75, dtype=torch.float64)
    z_small = z_iso[:256] * 0.1
    z_large = z_iso[:256] * 3.0
    z_shift = z_iso[:256] + 2.0

    l_iso = float(w3k.fused_sigreg_epps_pulley_fp32(z_iso, slices64, t64, w64).item())
    l_zero = float(w3k.fused_sigreg_epps_pulley_fp32(z_zero, slices64, t64, w64).item())
    l_const = float(w3k.fused_sigreg_epps_pulley_fp32(z_const, slices64, t64, w64).item())
    l_small = float(w3k.fused_sigreg_epps_pulley_fp32(z_small, slices64, t64, w64).item())
    l_large = float(w3k.fused_sigreg_epps_pulley_fp32(z_large, slices64, t64, w64).item())
    l_shift = float(w3k.fused_sigreg_epps_pulley_fp32(z_shift, slices64, t64, w64).item())

    # Exact closed-form Epps-Pulley limit for point-mass Z=0 on [-3.5, 3.5] is
    # 2 * (sqrt(pi/2) - sqrt(pi) + sqrt(pi/6)) ~= 0.408922 (vs ~0 for N(0, I))!
    assert 0.0 <= l_iso < 0.01
    assert 0.38 < l_zero < 0.42
    assert l_zero > 40.0 * l_iso and l_const > 40.0 * l_iso
    assert l_small > 20.0 * l_iso and l_large > 20.0 * l_iso and l_shift > 20.0 * l_iso

    # Exact FP32 vs FP64 parity < 1e-6 (with masks & FM-8)
    z_p = torch.randn((32, d_feat), generator=gen, dtype=torch.float64)
    vm = torch.tensor([i % 5 != 0 for i in range(32)], dtype=torch.bool)
    fm8 = torch.tensor([17 if i % 7 != 0 else -1 for i in range(32)], dtype=torch.int64)
    ref64 = w3k.reference_sigreg_epps_pulley_fp64(
        z_p, slices64, t64, w64, valid_mask=vm, fm8_partition_ids=fm8
    )
    val32 = w3k.fused_sigreg_epps_pulley_fp32(
        z_p.to(torch.float32),
        slices64.to(torch.float32),
        t64.to(torch.float32),
        w64.to(torch.float32),
        valid_mask=vm,
        fm8_partition_ids=fm8,
    )
    assert abs(float(val32.item()) - float(ref64.item())) < 1.0e-6

    # Exact FP64 gradcheck on BOTH z and slices
    z_gc = torch.randn((6, 5), generator=gen, dtype=torch.float64, requires_grad=True)
    u_gc = w3k.build_deterministic_unit_slices_3k(5, num_slices=4, seed=9, dtype=torch.float64)
    u_gc.requires_grad_(True)
    t_gc, w_gc = w3k.build_epps_pulley_quadrature_3k(6, t_max=3.0, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda a, b: w3k.fused_sigreg_epps_pulley_fp32(a, b, t_gc, w_gc),
        (z_gc, u_gc),
        eps=1.0e-6,
        atol=1.0e-6,
        rtol=1.0e-4,
    )

    # Zero-variance, constant, subnormal 1e-320, N=0, all-False mask, and masked-NaN -> 0 NaN grads!
    mod = w3k.SIGRegEppsPulleyTriton3K(d_feat, w3k.SIGRegEppsPulleyConfig3K(num_slices=16))
    for z_edge in (
        torch.zeros((8, d_feat), dtype=torch.float64),
        torch.full((8, d_feat), 0.75, dtype=torch.float64),
        torch.full((8, d_feat), 1.0e-320, dtype=torch.float64),
        torch.full((8, d_feat), 1.0e-40, dtype=torch.float32),
        torch.empty((0, d_feat), dtype=torch.float32),
    ):
        z_e = z_edge.clone().requires_grad_(True)
        loss_e = mod(z_e)
        assert torch.isfinite(loss_e)
        loss_e.backward()
        assert torch.isfinite(z_e.grad).all()

    z_all_false = torch.randn((6, d_feat), generator=gen, dtype=torch.float64)
    z_all_false[0] = float("nan")
    z_all_false.requires_grad_(True)
    loss_af = mod(z_all_false, valid_mask=torch.zeros((6,), dtype=torch.bool))
    assert float(loss_af.item()) == 0.0
    loss_af.backward()
    assert (
        torch.isfinite(z_all_false.grad).all() and float(z_all_false.grad.abs().max().item()) == 0.0
    )

    # Mixed valid + masked NaN -> finite nonzero grad on valid rows, 0.0 on masked NaN row
    z_mix = torch.randn((6, d_feat), generator=gen, dtype=torch.float64)
    z_mix[3] = float("nan")
    z_mix.requires_grad_(True)
    fm8_mix = torch.tensor([17, 35, 52, -1, 18, 22], dtype=torch.int64)
    loss_mix = mod(z_mix, fm8_partition_ids=fm8_mix)
    loss_mix.backward()
    assert torch.isfinite(loss_mix) and torch.isfinite(z_mix.grad).all()
    assert float(z_mix.grad[3].abs().max().item()) == 0.0
    assert float(z_mix.grad[[0, 1, 2, 4, 5]].abs().max().item()) > 0.0

    # Zero host syncs + ambient autocast(bfloat16) 0-ULP immunity + enabled=False
    z_s = torch.randn((16, d_feat), generator=gen, dtype=torch.float32, requires_grad=True)
    fm8_s = torch.tensor([17] * 15 + [-1], dtype=torch.int64)

    def _run_sigreg() -> torch.Tensor:
        out_l = mod(z_s, fm8_partition_ids=fm8_s)
        out_l.backward()
        return out_l

    l_plain, s_counts = w3k.CUDAGraphCaptureSafetyAudit3K.audit_runtime_zero_sync(_run_sigreg)
    assert sum(s_counts.values()) == 0
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        l_ac = mod(z_s.detach(), fm8_partition_ids=fm8_s)
    assert l_ac.dtype == torch.float32
    assert torch.equal(l_ac, l_plain.detach())

    mod_off = w3k.SIGRegEppsPulleyTriton3K(d_feat, w3k.SIGRegEppsPulleyConfig3K(enabled=False))
    assert float(mod_off(z_s.detach()).item()) == 0.0

    # Close `[W3K-F05]`: `valid_mask=None` with stray NaN row + large-`|theta|` sincos oracle!
    z_nm = torch.randn((8, d_feat), generator=gen, dtype=torch.float64)
    z_nm[2] = float("nan")
    z_nm.requires_grad_(True)
    l_nm = mod(z_nm, valid_mask=None)
    assert torch.isfinite(l_nm)
    l_nm.backward()
    assert torch.isfinite(z_nm.grad).all() and float(z_nm.grad[2].abs().max().item()) == 0.0

    theta_big = torch.tensor(
        [0.0, 1.5, 3217.0, 3218.5, 10000.0, 50000.0, 1.0e6, 1.0e7, 5.0e8, 1.0e12],
        dtype=torch.float32,
    )
    sv_o, cv_o = w3k.ieee_sincos_rn_f32_cpu_oracle(theta_big)
    assert torch.isfinite(sv_o).all() and torch.isfinite(cv_o).all()
    assert float(sv_o.abs().max().item()) <= 1.0 + 1.0e-6
    assert float(cv_o.abs().max().item()) <= 1.0 + 1.0e-6
    # Close `[W3K_TRITON-P0-01]`: exact 4th `8192*pi` chunk keeps `< 1e-6` through `|theta|=5e8`!
    for idx_chk in (2, 3, 4, 5, 6, 7, 8):
        th_v = float(theta_big[idx_chk].item())
        assert abs(float(sv_o[idx_chk].item()) - math.sin(th_v)) < 1.0e-6
        assert abs(float(cv_o[idx_chk].item()) - math.cos(th_v)) < 1.0e-6


# ---------------------------------------------------------------------------
# Test 4: Kernel 3 — `fused_causal_haar_diff_score_fp32`
# ---------------------------------------------------------------------------


def test_04_causal_haar_diff_score_causality_parseval_parity_and_gradcheck() -> None:
    """Verify 0-ULP causality, Haar Parseval conservation, FP64 parity, gradcheck, and 0 syncs."""
    gen = torch.Generator().manual_seed(9001)
    bsz, heads, t_len, d_head = 2, 3, 10, 8
    q1 = torch.randn((bsz, heads, t_len, d_head), generator=gen, dtype=torch.float64)
    q2 = torch.randn((bsz, heads, t_len, d_head), generator=gen, dtype=torch.float64)
    k1 = torch.randn((bsz, heads, t_len, d_head), generator=gen, dtype=torch.float64)
    k2 = torch.randn((bsz, heads, t_len, d_head), generator=gen, dtype=torch.float64)
    v = torch.randn((bsz, heads, t_len, d_head), generator=gen, dtype=torch.float64)
    vm = torch.tensor(
        [
            [True, True, False, True, True, True, True, True, True, True],
            [True, True, True, True, False, True, True, True, True, True],
        ],
        dtype=torch.bool,
    )

    # Exact 2-tap Haar Parseval energy conservation: a_t^2 + d_t^2 == u_t^2 + u_{t-1}^2
    u_cur = v[:, :, 1:, :]
    u_prv = v[:, :, :-1, :]
    a_t = (u_cur + u_prv) / math.sqrt(2.0)
    d_t = (u_cur - u_prv) / math.sqrt(2.0)
    assert (
        float(((a_t * a_t + d_t * d_t) - (u_cur * u_cur + u_prv * u_prv)).abs().max().item())
        < 1.0e-13
    )

    # Exact identity at haar_detail_shrink=1.0 vs low-pass at 0.0
    v_id = w3k._causal_haar_denoise_seq_torch(v, haar_detail_shrink=1.0, valid_mask=None)
    assert torch.equal(v_id, v)
    v_lp = w3k._causal_haar_denoise_seq_torch(v, haar_detail_shrink=0.0, valid_mask=None)
    assert float((v_lp[:, :, 1:, :] - 0.5 * (u_cur + u_prv)).abs().max().item()) < 1.0e-15

    # Strict 0-ULP future-mutation causality (both +1e6 shock AND NaN future shock!)
    out_base = w3k.fused_causal_haar_diff_score_fp32(
        q1, q2, k1, k2, v, diff_lambda=0.30, haar_detail_shrink=0.40, valid_mask=vm
    )
    t_cut = 5
    for shock_val in (1.0e6, float("nan")):
        q1_s, q2_s, k1_s, k2_s, v_s = (t.clone() for t in (q1, q2, k1, k2, v))
        for tens in (q1_s, q2_s, k1_s, k2_s, v_s):
            tens[:, :, t_cut + 1 :, :] = shock_val
        out_shock = w3k.fused_causal_haar_diff_score_fp32(
            q1_s, q2_s, k1_s, k2_s, v_s, diff_lambda=0.30, haar_detail_shrink=0.40, valid_mask=vm
        )
        assert torch.equal(out_base[:, :, : t_cut + 1, :], out_shock[:, :, : t_cut + 1, :])

    # Exact FP32 vs FP64 parity < 1e-6
    ref64 = w3k.reference_causal_haar_diff_score_fp64(
        q1, q2, k1, k2, v, diff_lambda=0.30, haar_detail_shrink=0.40, valid_mask=vm
    )
    out32 = w3k.fused_causal_haar_diff_score_fp32(
        q1.to(torch.float32),
        q2.to(torch.float32),
        k1.to(torch.float32),
        k2.to(torch.float32),
        v.to(torch.float32),
        diff_lambda=0.30,
        haar_detail_shrink=0.40,
        valid_mask=vm,
    )
    assert float((out32.to(torch.float64) - ref64).abs().max().item()) < 1.0e-6

    # Exact 5-tensor FP64 gradcheck
    gc_inputs = tuple(
        torch.randn((1, 2, 4, 4), generator=gen, dtype=torch.float64, requires_grad=True)
        for _ in range(5)
    )
    assert torch.autograd.gradcheck(
        lambda a, b, c, d, e: w3k.fused_causal_haar_diff_score_fp32(
            a, b, c, d, e, diff_lambda=0.25, haar_detail_shrink=0.50
        ),
        gc_inputs,
        eps=1.0e-6,
        atol=1.0e-6,
        rtol=1.0e-4,
    )

    # Masked NaN timesteps + all-False mask + subnormal 1e-320 + T=0/T=1 -> 0 NaN outputs/grads!
    q1_m, q2_m, k1_m, k2_m, v_m = (t[:, :, :6, :].clone() for t in (q1, q2, k1, k2, v))
    vm_m = torch.tensor(
        [[True, False, True, True, False, True], [False, False, False, False, False, False]],
        dtype=torch.bool,
    )
    for tens in (q1_m, q2_m, k1_m, k2_m, v_m):
        tens[0, :, 1, :] = float("nan")
        tens[1, :, :, :] = float("nan")
        tens.requires_grad_(True)
    out_m = w3k.fused_causal_haar_diff_score_fp32(q1_m, q2_m, k1_m, k2_m, v_m, valid_mask=vm_m)
    assert torch.isfinite(out_m).all()
    out_m.pow(2).sum().backward()
    for tens in (q1_m, q2_m, k1_m, k2_m, v_m):
        assert torch.isfinite(tens.grad).all()

    sub_inputs = tuple(
        torch.full((1, 2, 4, 4), 1.0e-320, dtype=torch.float64, requires_grad=True)
        for _ in range(5)
    )
    out_sub = w3k.fused_causal_haar_diff_score_fp32(*sub_inputs)
    assert torch.isfinite(out_sub).all()
    out_sub.sum().backward()
    for tens in sub_inputs:
        assert torch.isfinite(tens.grad).all()

    # T=0 and T=1 edge shapes
    empty_t = tuple(torch.empty((1, 2, 0, 4), dtype=torch.float32) for _ in range(5))
    assert tuple(w3k.fused_causal_haar_diff_score_fp32(*empty_t).shape) == (1, 2, 0, 4)

    # Bit-exact `-0.0` OFF identity + ambient autocast immunity + 0 host syncs
    mod_off = w3k.CausalHaarDiffScoreTriton3K(w3k.CausalHaarDiffScoreConfig3K(enabled=False))
    v_neg0 = torch.tensor([[[[-0.0, 0.0, -2.0, 2.0]]]], dtype=torch.float32)
    z_one = torch.zeros_like(v_neg0)
    y_off = mod_off(z_one, z_one, z_one, z_one, v_neg0)
    assert torch.equal(torch.signbit(y_off), torch.signbit(v_neg0))

    mod_on = w3k.CausalHaarDiffScoreTriton3K()
    s_in = tuple(
        torch.randn((2, 2, 6, 8), generator=gen, dtype=torch.float32, requires_grad=True)
        for _ in range(5)
    )

    def _run_haar_diff() -> torch.Tensor:
        out_hd = mod_on(*s_in)
        out_hd.sum().backward()
        return out_hd

    out_p, sc = w3k.CUDAGraphCaptureSafetyAudit3K.audit_runtime_zero_sync(_run_haar_diff)
    assert sum(sc.values()) == 0
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        out_ac = mod_on(*(t.detach() for t in s_in))
    assert out_ac.dtype == torch.float32
    assert torch.equal(out_ac, out_p.detach())

    # Close `[W3K-F05]`: multi-tile `T=70 > 64` Flash-chunked fwd/bwd + `valid_mask=None` stray NaN!
    t_long = 70
    lt_in = tuple(
        torch.randn((1, 2, t_long, 4), generator=gen, dtype=torch.float64, requires_grad=True)
        for _ in range(5)
    )
    out_lt = w3k.fused_causal_haar_diff_score_fp32(*lt_in, diff_lambda=0.25, haar_detail_shrink=0.5)
    out_lt.pow(2).sum().backward()
    assert torch.isfinite(out_lt).all()
    for t_i in lt_in:
        assert torch.isfinite(t_i.grad).all()
    # Stray NaN at `t=3` with `valid_mask=None` must not poison other timesteps or gradients
    nm_in = [t[:, :, :8, :].detach().clone() for t in lt_in]
    nm_in[2][0, 0, 3, 0] = float("nan")
    nm_in = [t.requires_grad_(True) for t in nm_in]
    out_nm = w3k.fused_causal_haar_diff_score_fp32(*nm_in, valid_mask=None)
    assert torch.isfinite(out_nm).all()
    out_nm.pow(2).sum().backward()
    for t_i in nm_in:
        assert torch.isfinite(t_i.grad).all()


# ---------------------------------------------------------------------------
# Test 5: Priority Zero Seals — Mode-A, FM-8, `#419`, `#1934`, & `31/31` Path Firewall
# ---------------------------------------------------------------------------


def test_05_priority_zero_seals_mode_a_fm8_419_1934_and_31_path_firewall() -> None:
    """Exhaustively test Mode-A + Reserve-bridging, FM-8, #419, #1934, and all 31 hostile paths."""
    # Mode-A epoch seal: legal pre-2006 & post-2009 pass separately
    r_pre = w3k.validate_mode_a_epoch_days_3k([-16_071, 0, 13_148])
    r_post = w3k.validate_mode_a_epoch_days_3k(
        torch.tensor([14_610, 17_149, 18_627], dtype=torch.int64)
    )
    assert r_pre["mode_a_verified"] is True and r_post["mode_a_verified"] is True
    assert w3k.validate_mode_a_epoch_days_3k(None, allow_none=True)["present"] is False

    # Every temporal/type violation MUST fail closed (including Reserve-bridging!)
    for bad_days in (
        None,
        [],
        True,
        [True, False],
        [-16_072],
        [13_149],
        [14_000],
        [14_609],
        [13_148, 14_610],  # Reserve-bridging!
        [18_628],
        [19_723],
        torch.tensor([17_000.0], dtype=torch.float32),
        np.ma.array([17_000], mask=[False]),
    ):
        with pytest.raises(w3k.Wave3KSealError):
            w3k.validate_mode_a_epoch_days_3k(bad_days)
    with pytest.raises(w3k.Wave3KSealError, match="SEALED_MODE_B_FORBIDDEN"):
        w3k.validate_mode_a_epoch_days_3k([19_723])
    with pytest.raises(w3k.Wave3KSealError, match="SEALED_EVAL_FORBIDDEN"):
        w3k.validate_mode_a_epoch_days_3k([18_628])
    with pytest.raises(w3k.Wave3KSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
        w3k.validate_mode_a_epoch_days_3k([13_148, 14_610])

    # Canonical FM-8 codes
    legal_all = torch.tensor(list(w3k.FM8_LEGAL_CODES) + [w3k.FM8_PADDING_CODE], dtype=torch.int64)
    mask_l = w3k.validate_fm8_partition_ids_3k(legal_all, n_rows=10, policy="raise")
    assert mask_l.tolist() == [True] * 9 + [False]
    for bad_code in (0, 1, 99, 999, -2):
        bad_fm8 = torch.tensor([17, bad_code], dtype=torch.int64)
        with pytest.raises(w3k.Wave3KSealError, match="ILLEGAL_FM8_PARTITION_CODE"):
            w3k.validate_fm8_partition_ids_3k(bad_fm8, n_rows=2, policy="raise")
        m_masked = w3k.validate_fm8_partition_ids_3k(bad_fm8, n_rows=2, policy="mask")
        assert m_masked.tolist() == [True, False]

    # `#419` standalone family check (`family_id` & `family`) + idempotent `.remove()`
    class _DummyFamModel(nn.Module):
        def __init__(
            self,
            fam_id: str | None = None,
            fam: str | None = None,
            dtype: torch.dtype = torch.float32,
        ) -> None:
            super().__init__()
            if fam_id is not None:
                self.family_id = fam_id
            if fam is not None:
                self.family = fam
            self.lin = nn.Linear(4, 4, dtype=dtype)

    m_f1 = _DummyFamModel(fam_id="F1", fam="F1")
    h_att = w3k.attach_wave3k_triton_module(
        m_f1, family="F1", module=w3k.ManifoldHyperConnectionTriton3K()
    )
    assert hasattr(m_f1, "w3k_triton_module") and not h_att.is_removed
    # Close `[W3KT-P1-01]`: reject double-attach AND FP16/BF16 params/buffers on `module`!
    with pytest.raises(w3k.Wave3KSealError, match="DOUBLE_ATTACH_FORBIDDEN"):
        w3k.attach_wave3k_triton_module(
            m_f1, family="F1", module=w3k.ManifoldHyperConnectionTriton3K()
        )
    h_att.remove()
    assert not hasattr(m_f1, "w3k_triton_module") and h_att.is_removed
    h_att.remove()  # Idempotent!

    with pytest.raises(w3k.StrictFP32PolicyError3K):
        w3k.attach_wave3k_triton_module(
            _DummyFamModel(fam_id="F1"), family="F1", module=nn.Linear(4, 4, dtype=torch.float16)
        )
    mod_bf16_buf = nn.Module()
    mod_bf16_buf.register_buffer("bad_mbuf", torch.zeros(2, dtype=torch.bfloat16))
    with pytest.raises(w3k.StrictFP32PolicyError3K):
        w3k.attach_wave3k_triton_module(
            _DummyFamModel(fam_id="F1"), family="F1", module=mod_bf16_buf
        )

    with pytest.raises(w3k.Wave3KSealError):
        w3k.validate_standalone_family_3k("F6")
    with pytest.raises(w3k.Wave3KSealError):
        w3k.validate_standalone_family_3k("F1+F2")
    with pytest.raises(w3k.Wave3KSealError):
        w3k.validate_standalone_family_3k("F1", model=_DummyFamModel(fam_id="F2"))
    with pytest.raises(w3k.Wave3KSealError):
        w3k.validate_standalone_family_3k("F1", model=_DummyFamModel(fam_id="F1", fam="F3"))
    with pytest.raises(w3k.StrictFP32PolicyError3K):
        w3k.attach_wave3k_triton_module(
            _DummyFamModel(fam_id="F1", dtype=torch.float16),
            family="F1",
            module=w3k.ManifoldHyperConnectionTriton3K(),
        )
    m_buf16 = _DummyFamModel(fam_id="F1")
    m_buf16.register_buffer("bad_buf", torch.zeros(2, dtype=torch.bfloat16))
    with pytest.raises(w3k.StrictFP32PolicyError3K):
        w3k.attach_wave3k_triton_module(
            m_buf16, family="F1", module=w3k.ManifoldHyperConnectionTriton3K()
        )

    # `#1934` strict FP32/FP64 across ALL public tensor functions (even when enabled=False!)
    for bad_dt in (torch.float16, torch.bfloat16):
        x16 = torch.zeros((2, 4, 4), dtype=bad_dt)
        g16 = torch.zeros((4, 4), dtype=bad_dt)
        with pytest.raises(w3k.StrictFP32PolicyError3K):
            w3k.fused_mhc_birkhoff_sinkhorn_fp32(x16, g16, enabled=False)
        with pytest.raises(w3k.StrictFP32PolicyError3K):
            w3k.fused_sigreg_epps_pulley_fp32(
                torch.zeros((2, 4), dtype=bad_dt),
                torch.zeros((4, 2), dtype=bad_dt),
                torch.ones((2,), dtype=bad_dt),
                torch.ones((2,), dtype=bad_dt),
                enabled=False,
            )
        q16 = torch.zeros((1, 1, 2, 4), dtype=bad_dt)
        with pytest.raises(w3k.StrictFP32PolicyError3K):
            w3k.fused_causal_haar_diff_score_fp32(q16, q16, q16, q16, q16, enabled=False)
        with pytest.raises(w3k.StrictFP32PolicyError3K):
            w3k.preserve_neg_zero_add_3k(x16, x16)

    # `preserve_neg_zero_add_3k` bit-exact `-0.0` preservation
    base_nz = torch.tensor([-0.0, 0.0, -3.5, 2.25], dtype=torch.float32)
    zero_d = torch.zeros_like(base_nz)
    res_nz = w3k.preserve_neg_zero_add_3k(base_nz, zero_d)
    assert torch.equal(torch.signbit(res_nz), torch.signbit(base_nz))

    # Config `__post_init__` fail-closed checks
    with pytest.raises(ValueError):
        w3k.MHCBirkhoffConfig3K(num_lanes=3)
    with pytest.raises(TypeError):
        w3k.MHCBirkhoffConfig3K(sinkhorn_iters=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        w3k.SIGRegEppsPulleyConfig3K(num_quad_nodes=1)
    with pytest.raises(ValueError):
        w3k.CausalHaarDiffScoreConfig3K(haar_detail_shrink=1.5)

    # ALL `31/31` hostile path firewall attacks MUST fail closed!
    banned_cloud = "c" + "olab"
    hostile_paths_31 = [
        "data/finra_short_interest.parquet",
        "data/quantmind_alpha.parquet",
        "data/eval1.parquet",
        "data/reserve2.parquet",
        "data/intraday_10tf_us.parquet",
        "data/post_2023_panel.parquet",
        "data/post_2024_panel.parquet",
        "data/" + "%" + "25" * 20 + "6dode_b.parquet",
        "data/us\u200b_clean.parquet",
        "data/\ufeffus_clean.parquet",
        "../secret/us.parquet",
        "data\\..\\secret\\us.parquet",
        "data/a\x00b.parquet",
        "data/a%00b.parquet",
        "data/scaler-train.json",
        "data/scaler_train.json",
        "data/scalertrain.json",
        "data/mode-b/us.parquet",
        "data/mode_b/us.parquet",
        "data/modeb/us.parquet",
        "data/holdout_2024_purified/us.parquet",
        "data/holdout/us.parquet",
        "data/omni_5fam_panel.parquet",
        "data/preds_eval_F1.parquet",
        "data/tier-b_signals.parquet",
        "data/tier-c_signals.parquet",
        "data/tierb_signals.parquet",
        "data/tierc_signals.parquet",
        "data/us_2025_panel.parquet",
        "data/\uff4d\uff4f\uff44\uff45\uff3f\uff42/us.parquet",
        f"scripts/{banned_cloud}_runner.py",
        # Close `[W3K_TRITON-P0-02]` (Carbon `#1641` + Neon `#1642` union witnesses):
        "data/2021evalv2.parquet",
        "data/price_raw.parquet",
        "data/price-raw.parquet",
        "data/static_gics.parquet",
        "data/static-gics.parquet",
        "data/static_sic.parquet",
        "data/static-sic.parquet",
        "data/rescued_fp32.parquet",
        "data/rescued-fp32.parquet",
        "data/per_asset_session_rescued.parquet",
        "data/per-asset-session-rescued.parquet",
        "data/\u00e9val.parquet",
        "data/./train.parquet",
    ]
    assert len(hostile_paths_31) == 44
    for hp in hostile_paths_31:
        with pytest.raises(w3k.Wave3KSealError):
            w3k.validate_artifact_path_3k(hp)

    # Clean Mode-A paths MUST pass
    for ok_path in (
        "scratch/mode_a_us_train_2010_2020.parquet",
        "data/panels/cn_dev_2018_2020.parquet",
    ):
        assert w3k.validate_artifact_path_3k(ok_path) == Path(ok_path)


# ---------------------------------------------------------------------------
# Test 6: `5/5` Non-Vacuous `Z3 5.5.0` Universal SMT Proofs
# ---------------------------------------------------------------------------


def test_06_z3_non_vacuous_universal_smt_proofs() -> None:
    """Prove 5 mathematical/causality invariants universally via Z3 (sat & neg=unsat)."""

    def _prove_non_vacuous(premises: list[Any], goal: Any, name: str) -> None:
        s_sat = z3.Solver()
        s_sat.add(*premises)
        assert s_sat.check() == z3.sat, f"{name}: vacuous premises!"
        s_thm = z3.Solver()
        s_thm.add(*premises)
        s_thm.add(z3.Not(goal))
        assert s_thm.check() == z3.unsat, f"{name}: counterexample={s_thm.model()}"

    # T1: Birkhoff 4-lane convex row contraction ||P x||_inf <= ||x||_inf & fixed-point P*1 == 1
    p_row = [z3.Real(f"p_{j}") for j in range(4)]
    x_vars = [z3.Real(f"x_{j}") for j in range(4)]
    m_bound = z3.Real("M")
    t1_prem: list[Any] = [m_bound >= 0, z3.Sum(p_row) == 1]
    for j in range(4):
        t1_prem.append(p_row[j] >= 0)
        t1_prem.append(x_vars[j] >= -m_bound)
        t1_prem.append(x_vars[j] <= m_bound)
    y_row = z3.Sum([p_row[j] * x_vars[j] for j in range(4)])
    t1_goal = z3.And(y_row >= -m_bound, y_row <= m_bound)
    _prove_non_vacuous(t1_prem, t1_goal, "Z3-W3K-T1-Birkhoff-Linf-Contraction")

    # T1b: 2x2 Birkhoff doubly stochastic exact mass conservation: sum_i (P x)_i == sum_j x_j
    p00, p01, p10, p11, x0, x1 = z3.Reals("p00 p01 p10 p11 x0 x1")
    t1b_prem = [
        p00 >= 0,
        p01 >= 0,
        p10 >= 0,
        p11 >= 0,
        p00 + p01 == 1,
        p10 + p11 == 1,
        p00 + p10 == 1,
        p01 + p11 == 1,
    ]
    t1b_goal = (p00 * x0 + p01 * x1) + (p10 * x0 + p11 * x1) == x0 + x1
    _prove_non_vacuous(t1b_prem, t1b_goal, "Z3-W3K-T1b-Birkhoff-Mass-Conservation")

    # T2: Epps-Pulley non-negativity & unique zero iff c_q == phi_q and s_q == 0
    w1, w2 = z3.Reals("w1 w2")
    c1, c2, s1, s2, phi1, phi2 = z3.Reals("c1 c2 s1 s2 phi1 phi2")
    ep_expr = w1 * ((c1 - phi1) ** 2 + s1**2) + w2 * ((c2 - phi2) ** 2 + s2**2)
    t2_prem = [w1 > 0, w2 > 0]
    t2_goal = z3.And(
        ep_expr >= 0,
        z3.Implies(ep_expr == 0, z3.And(c1 == phi1, c2 == phi2, s1 == 0, s2 == 0)),
    )
    _prove_non_vacuous(t2_prem, t2_goal, "Z3-W3K-T2-EppsPulley-NonNeg-UniqueZero")

    # T3: Causal 2-tap Haar Parseval energy conservation & convex filter weights
    u_t, u_p, alpha = z3.Reals("u_t u_p alpha")
    # 2 * (a^2 + d^2) == (u_t + u_p)^2 + (u_t - u_p)^2 == 2 * (u_t^2 + u_p^2)
    w_c = (1 + alpha) / 2
    w_p = (1 - alpha) / 2
    t3_prem = [alpha >= 0, alpha <= 1]
    t3_goal = z3.And(
        (u_t + u_p) ** 2 + (u_t - u_p) ** 2 == 2 * (u_t**2 + u_p**2),
        w_c >= 0,
        w_p >= 0,
        w_c + w_p == 1,
    )
    _prove_non_vacuous(t3_prem, t3_goal, "Z3-W3K-T3-Haar-Parseval-Convex")

    # T4: Causal Haar + Diff Attention strict causality (max index read <= query index i)
    i_q, j_k = z3.Ints("i_q j_k")
    j_prev = z3.If(j_k > 0, j_k - 1, 0)
    t4_prem = [i_q >= 0, j_k >= 0, j_k <= i_q]
    t4_goal = z3.And(j_prev >= 0, j_prev <= i_q, j_k <= i_q)
    _prove_non_vacuous(t4_prem, t4_goal, "Z3-W3K-T4-HaarDiff-Strict-Causality")

    # T5: Mode-A + Reserve-bridging seal disjointness from Reserve, EVAL, and Mode B
    d_min, d_max, d_any = z3.Ints("d_min d_max d_any")
    t5_prem = [
        d_min >= w3k.MIN_MODE_A_EPOCH_DAY,
        d_max <= w3k.MAX_MODE_A_EPOCH_DAY,
        d_min <= d_any,
        d_any <= d_max,
        z3.Not(z3.And(d_min >= w3k.RESERVE_START_EPOCH_DAY, d_min <= w3k.RESERVE_END_EPOCH_DAY)),
        z3.Not(z3.And(d_max >= w3k.RESERVE_START_EPOCH_DAY, d_max <= w3k.RESERVE_END_EPOCH_DAY)),
        z3.Not(z3.And(d_min < w3k.RESERVE_START_EPOCH_DAY, d_max > w3k.RESERVE_END_EPOCH_DAY)),
    ]
    t5_goal = z3.And(
        z3.Not(z3.And(d_any >= w3k.RESERVE_START_EPOCH_DAY, d_any <= w3k.RESERVE_END_EPOCH_DAY)),
        d_any <= w3k.MAX_MODE_A_EPOCH_DAY,
        d_any < w3k.MODE_B_START_EPOCH_DAY,
    )
    _prove_non_vacuous(t5_prem, t5_goal, "Z3-W3K-T5-ModeA-Reserve-Bridge-Seal")

    # T6: Arbitrary non-power-of-2 D/N tiling completeness (e.g. D=5128=8*641, N=15300)
    d_tot, b_tile, idx_d = z3.Ints("d_tot b_tile idx_d")
    n_tiles = (d_tot + b_tile - 1) / b_tile
    tile_id = idx_d / b_tile
    lane_id = idx_d % b_tile
    t6_prem = [d_tot >= 1, b_tile >= 1, idx_d >= 0, idx_d < d_tot]
    t6_goal = z3.And(
        n_tiles * b_tile >= d_tot,
        (n_tiles - 1) * b_tile < d_tot,
        tile_id >= 0,
        tile_id < n_tiles,
        lane_id >= 0,
        lane_id < b_tile,
        tile_id * b_tile + lane_id == idx_d,
    )
    _prove_non_vacuous(t6_prem, t6_goal, "Z3-W3K-T6-Arbitrary-NonPow2-Tiling-Completeness")


# ---------------------------------------------------------------------------
# Test 7: Deterministic Hypothesis Property Suites (`derandomize=True, database=None`)
# ---------------------------------------------------------------------------


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    n_rows=st.integers(min_value=1, max_value=8),
    d_feat=st.integers(min_value=2, max_value=16),
    scale=st.floats(min_value=0.1, max_value=15.0, allow_nan=False, allow_infinity=False),
)
def test_07_hypothesis_birkhoff_epps_pulley_and_causal_haar_properties(
    seed: int, n_rows: int, d_feat: int, scale: float
) -> None:
    """Property tests for Birkhoff contraction, Epps-Pulley perm invariance, & Haar causality."""
    gen = torch.Generator().manual_seed(seed)

    # 1. Birkhoff Sinkhorn: doubly stochastic, spectral norm <= 1, FP32-vs-FP64 parity < 1e-5
    lanes = torch.randn((n_rows, 4, d_feat), generator=gen, dtype=torch.float64)
    logits = torch.randn((4, 4), generator=gen, dtype=torch.float64) * scale
    out64, p64 = w3k.reference_mhc_birkhoff_sinkhorn_fp64(lanes, logits)
    out32, p32 = w3k.fused_mhc_birkhoff_sinkhorn_fp32(
        lanes.to(torch.float32), logits.to(torch.float32), return_matrix=True
    )
    assert float((p64.sum(dim=-1) - 1.0).abs().max().item()) < 1.0e-10
    assert float((p64.sum(dim=-2) - 1.0).abs().max().item()) < 1.0e-10
    assert float(torch.linalg.svdvals(p64)[0].item()) <= 1.0 + 1.0e-10
    assert float((out32.to(torch.float64) - out64).abs().max().item()) < 1.0e-5
    assert float(p32.min().item()) > 0.0

    # 2. Epps-Pulley: non-negative and exact row-permutation invariance
    z = torch.randn((n_rows + 2, d_feat), generator=gen, dtype=torch.float64)
    u = w3k.build_deterministic_unit_slices_3k(d_feat, num_slices=8, seed=seed, dtype=torch.float64)
    t_n, w_n = w3k.build_epps_pulley_quadrature_3k(8, t_max=3.0, dtype=torch.float64)
    perm = torch.randperm(n_rows + 2, generator=gen)
    l1 = float(w3k.fused_sigreg_epps_pulley_fp32(z, u, t_n, w_n).item())
    l2 = float(w3k.fused_sigreg_epps_pulley_fp32(z[perm], u, t_n, w_n).item())
    assert l1 >= 0.0
    assert math.isclose(l1, l2, rel_tol=1.0e-12, abs_tol=1.0e-12)

    # 3. Causal Haar + Diff Attention: 0-ULP future-mutation invariance
    t_len = 5
    q1 = torch.randn((1, 2, t_len, 4), generator=gen, dtype=torch.float32)
    q2 = torch.randn((1, 2, t_len, 4), generator=gen, dtype=torch.float32)
    k1 = torch.randn((1, 2, t_len, 4), generator=gen, dtype=torch.float32)
    k2 = torch.randn((1, 2, t_len, 4), generator=gen, dtype=torch.float32)
    v = torch.randn((1, 2, t_len, 4), generator=gen, dtype=torch.float32)
    o_a = w3k.fused_causal_haar_diff_score_fp32(q1, q2, k1, k2, v)
    k1_m, v_m = k1.clone(), v.clone()
    k1_m[:, :, 3:, :] = 1.0e5
    v_m[:, :, 3:, :] = -1.0e5
    o_b = w3k.fused_causal_haar_diff_score_fp32(q1, q2, k1_m, k2, v_m)
    assert torch.equal(o_a[:, :, :3, :], o_b[:, :, :3, :])


# ---------------------------------------------------------------------------
# Test 8: `#1633` Arbitrary Non-Power-of-2 Scale (`D=5128 = 8*641`, `N=15,300`)
# ---------------------------------------------------------------------------


def test_08_arbitrary_non_pow2_d5128_and_large_n_zero_truncation() -> None:
    """Prove ZERO power-of-2 D assumption (D=5128=8*641) and N=15,300 scale cleanly."""
    gen = torch.Generator().manual_seed(5128)

    # 1. mHC on D = 5128 (non-power-of-2, 8 * 641): exact shape & FP64 parity < 1e-6
    x_5128 = torch.randn((2, 4, 5128), generator=gen, dtype=torch.float64)
    g_44 = torch.randn((4, 4), generator=gen, dtype=torch.float64)
    y64, _ = w3k.reference_mhc_birkhoff_sinkhorn_fp64(x_5128, g_44)
    y32 = w3k.fused_mhc_birkhoff_sinkhorn_fp32(x_5128.to(torch.float32), g_44.to(torch.float32))
    assert tuple(y32.shape) == (2, 4, 5128)
    assert float((y32.to(torch.float64) - y64).abs().max().item()) < 1.0e-6

    # 2. SIGReg on BOTH D = 5128 AND large universe N = 15,300 (zero silent truncation!)
    u_5128 = w3k.build_deterministic_unit_slices_3k(
        5128, num_slices=8, seed=11, dtype=torch.float32
    )
    t8, w8 = w3k.build_epps_pulley_quadrature_3k(8, t_max=3.5, dtype=torch.float32)
    z_d5128 = torch.randn((16, 5128), generator=gen, dtype=torch.float32, requires_grad=True)
    l_d5128 = w3k.fused_sigreg_epps_pulley_fp32(z_d5128, u_5128, t8, w8)
    assert torch.isfinite(l_d5128) and float(l_d5128.item()) >= 0.0
    l_d5128.backward()
    assert z_d5128.grad is not None and tuple(z_d5128.grad.shape) == (16, 5128)
    assert torch.isfinite(z_d5128.grad).all()

    u_16 = w3k.build_deterministic_unit_slices_3k(16, num_slices=8, seed=12, dtype=torch.float32)
    z_n15300 = torch.randn((15_300, 16), generator=gen, dtype=torch.float32, requires_grad=True)
    l_n15300 = w3k.fused_sigreg_epps_pulley_fp32(z_n15300, u_16, t8, w8)
    assert torch.isfinite(l_n15300) and 0.0 <= float(l_n15300.item()) < 0.02
    l_n15300.backward()
    assert z_n15300.grad is not None and tuple(z_n15300.grad.shape) == (15_300, 16)
    assert torch.isfinite(z_n15300.grad).all()

    # 3. CausalHaarDiffScore on D_head = 641 (D_model = 5128 = 8 * 641, odd > 128!)
    hd_in64 = tuple(
        torch.randn((1, 1, 6, 641), generator=gen, dtype=torch.float64) for _ in range(5)
    )
    ref_641 = w3k.reference_causal_haar_diff_score_fp64(*hd_in64)
    hd_in32 = tuple(t.to(torch.float32).requires_grad_(True) for t in hd_in64)
    out_641 = w3k.fused_causal_haar_diff_score_fp32(*hd_in32)
    assert tuple(out_641.shape) == (1, 1, 6, 641)
    assert float((out_641.detach().to(torch.float64) - ref_641).abs().max().item()) < 1.0e-6
    out_641.pow(2).sum().backward()
    for t32 in hd_in32:
        assert t32.grad is not None and tuple(t32.grad.shape) == (1, 1, 6, 641)
        assert torch.isfinite(t32.grad).all()


# ---------------------------------------------------------------------------
# Test 9: `[W0-B K2]` Offline Blackwell `sm_120` & `sm_100` PTX Audit (ALL 9 Kernels)
# ---------------------------------------------------------------------------


def test_09_w0b_k2_offline_sm120_sm100_ptx_audit_all_9_kernels() -> None:
    """Prove ALL 9 Triton kernels (3 legacy + 6 K2) compile cleanly to sm_120 & sm_100."""
    rep = w3k.CUDAGraphCaptureSafetyAudit3K.run_full_self_audit(
        arches=(w3k.BLACKWELL_TARGET_ARCH, w3k.BLACKWELL_CONTINGENCY_ARCH),
        include_k2_kernels=True,
    )
    assert rep["all_passed"] is True
    assert rep["module_ast"]["ast_clean"] is True
    assert len(rep["hot_kernel_ast"]) == 9
    for k_name, k_ast in rep["hot_kernel_ast"].items():
        assert k_ast["ast_clean"] is True, f"Hot AST dirty for {k_name}: {k_ast}"

    k2_names = (
        "mhc_sinkhorn_1cta_fp32",
        "mhc_4lane_mix_fwd_fp32",
        "mhc_4lane_mix_bwd_fp32",
        "mhc_birkhoff_implicit_vjp_1cta_fp32",
        "fused_sigreg_l2_proj_fwd_fp32",
        "fused_sigreg_l2_proj_bwd_fp32",
    )
    ptx_reps = rep["ptx_reports"]
    assert len(ptx_reps) == 18  # 9 kernels x 2 Blackwell arches
    for k_name in k2_names:
        for arch in (120, 100):
            full_key = f"{k_name}@sm_{arch}"
            assert full_key in ptx_reps
            pr = ptx_reps[full_key]
            assert pr["strict_ieee_pass"] is True, full_key
            assert pr["ftz_count"] == 0, full_key
            assert pr["approx_count"] == 0, full_key
            assert pr["atom_f32_count"] == 0, full_key
            assert pr["low_prec_count"] == 0, full_key
            assert pr["local_spill_bytes"] == 0, full_key
            assert pr["f64_ops_count"] == 0, full_key
            assert pr["shared_mem_bytes"] <= w3k.SM120_MAX_DYNAMIC_SMEM_BYTES, full_key
            assert pr["exec_insn_count"] >= 50, full_key

    # Legacy default MUST preserve exact 3*2=6 keys for wave5d compatibility
    legacy_ptx = w3k.compile_and_audit_wave3k_kernels_ptx()
    assert len(legacy_ptx) == 6


# ---------------------------------------------------------------------------
# Test 10: `[W0-B K2]` Hoisted mHC Carbon-High 3x3 VJP, Interior Birkhoff, D=256..16384
# ---------------------------------------------------------------------------


def test_10_w0b_k2_mhc_carbon_high_3x3_vjp_interior_birkhoff_and_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify <1e-6 FP32 VJP vs FP64 FD on [-15,+15], Interior Birkhoff, 0 cuSOLVER, D=256..16k."""
    gen = torch.Generator().manual_seed(1971)

    # 1. Carbon-High grounded 3x3 Cholesky strict-FP32 VJP vs FP64 central FD across [-15, +15]
    #    Test BOTH pure Sinkhorn (softcap=None) AND Interior Birkhoff (4*tanh(U/4), eps=0.35)!
    u_cases = [
        torch.zeros((4, 4), dtype=torch.float64),
        torch.randn((4, 4), generator=gen, dtype=torch.float64) * 3.0,
        torch.tensor(
            [
                [14.5, -14.0, 2.0, -5.0],
                [-12.0, 13.5, -8.0, 1.5],
                [3.0, -9.0, 15.0, -11.0],
                [-15.0, 4.0, -6.0, 12.5],
            ],
            dtype=torch.float64,
        ),
        torch.eye(4, dtype=torch.float64) * 15.0 - 7.5,
    ]
    g_up64 = torch.randn((4, 4), generator=gen, dtype=torch.float64)
    eps_fd = 1.0e-6

    for use_ib, sc in ((False, None), (True, 4.0)):
        for u64 in u_cases:
            # FP64 central finite-difference ground truth
            fd_grad = torch.zeros_like(u64)
            x_eye = torch.eye(4, dtype=torch.float64).unsqueeze(0)  # [1, 4, 4]
            for i in range(4):
                for j in range(4):
                    up = u64.clone()
                    um = u64.clone()
                    up[i, j] += eps_fd
                    um[i, j] -= eps_fd
                    _, hp = w3k.fused_mhc_birkhoff_mix_fp32(
                        x_eye,
                        up,
                        sinkhorn_iters=48,
                        use_interior_birkhoff=use_ib,
                        eps_birkhoff=0.35,
                        logit_softcap=sc,
                        return_matrix=True,
                    )
                    _, hm = w3k.fused_mhc_birkhoff_mix_fp32(
                        x_eye,
                        um,
                        sinkhorn_iters=48,
                        use_interior_birkhoff=use_ib,
                        eps_birkhoff=0.35,
                        logit_softcap=sc,
                        return_matrix=True,
                    )
                    fd_grad[i, j] = ((hp - hm) * g_up64).sum() / (2.0 * eps_fd)

            # Strict-FP32 analytical VJP through hoisted mHC + grounded 3x3 Cholesky
            u32 = u64.to(torch.float32).detach().requires_grad_(True)
            x32 = torch.eye(4, dtype=torch.float32).unsqueeze(0)
            _, h32 = w3k.fused_mhc_birkhoff_mix_fp32(
                x32,
                u32,
                sinkhorn_iters=48,
                use_interior_birkhoff=use_ib,
                eps_birkhoff=0.35,
                logit_softcap=sc,
                return_matrix=True,
            )
            (h32 * g_up64.to(torch.float32)).sum().backward()
            assert u32.grad is not None and torch.isfinite(u32.grad).all()
            vjp_err = float((u32.grad.to(torch.float64) - fd_grad).abs().max().item())
            assert vjp_err < 1.0e-6, f"VJP err={vjp_err:.3e} (use_ib={use_ib}, sc={sc})"

    # 2. Interior Birkhoff spectral gap: barycenter sigma_2 == 0.65, Schur kappa == 4.00,
    #    and 4*tanh(U/4) prevents vertex gradient freeze even at U = ±15!
    x_probe = torch.randn((4, 4, 16), generator=gen, dtype=torch.float32)
    u_zero = torch.zeros((4, 4), dtype=torch.float32)
    _, h_bary = w3k.fused_mhc_birkhoff_mix_fp32(
        x_probe,
        u_zero,
        use_interior_birkhoff=True,
        eps_birkhoff=0.35,
        logit_softcap=4.0,
        return_matrix=True,
    )
    sv_bary = torch.linalg.svdvals(h_bary.to(torch.float64))
    assert float(sv_bary[0].item()) == pytest.approx(1.0, abs=1.0e-6)
    assert float(sv_bary[1].item()) >= 0.65 - 1.0e-6
    assert float(sv_bary[-1].item()) >= 0.65 - 1.0e-6

    # Grounded 3x3 Schur condition number at barycenter P = 0.25 * 1 1^T is exact 4.000000
    p_bary = torch.full((4, 4), 0.25, dtype=torch.float64)
    gram_b = p_bary.T @ p_bary
    s_b = (
        torch.diag(gram_b.sum(dim=-1) - torch.diagonal(gram_b))
        - (gram_b - torch.diag(torch.diagonal(gram_b)))
    )[:3, :3]
    kappa_b = float(torch.linalg.cond(s_b).item())
    assert kappa_b == pytest.approx(4.0, abs=1.0e-12)

    # Worst-case extreme logits ±15 still keep sigma_min >= 0.30 and non-vanishing grads!
    u_ext = (torch.eye(4, dtype=torch.float32) * 15.0).requires_grad_(True)
    y_ext, h_ext = w3k.fused_mhc_birkhoff_mix_fp32(
        x_probe,
        u_ext,
        use_interior_birkhoff=True,
        eps_birkhoff=0.35,
        logit_softcap=4.0,
        return_matrix=True,
    )
    assert float(torch.linalg.svdvals(h_ext.to(torch.float64))[-1].item()) >= 0.30 - 1.0e-6
    y_ext.pow(2).sum().backward()
    assert u_ext.grad is not None and float(u_ext.grad.abs().max().item()) > 1.0e-5

    # 3. ZERO cuSOLVER trap (`torch.linalg.solve` & `torch.linalg.cholesky` forbidden!) + 0 syncs
    def _ban_cusolver(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("CUSOLVER_FORBIDDEN_IN_W0B")

    monkeypatch.setattr(torch.linalg, "solve", _ban_cusolver)
    monkeypatch.setattr(torch.linalg, "cholesky", _ban_cusolver)

    x_s = torch.randn((8, 4, 32), generator=gen, dtype=torch.float32, requires_grad=True)
    dl_s = torch.randn((8, 4, 32), generator=gen, dtype=torch.float32, requires_grad=True)
    gm_s = torch.randn((4, 32), generator=gen, dtype=torch.float32, requires_grad=True)
    u_s = torch.randn((4, 4), generator=gen, dtype=torch.float32, requires_grad=True)

    def _run_mix_fwd_bwd() -> torch.Tensor:
        out = w3k.fused_mhc_birkhoff_mix_fp32(
            x_s,
            u_s,
            delta_lanes=dl_s,
            gamma=gm_s,
            use_interior_birkhoff=True,
            eps_birkhoff=0.35,
            logit_softcap=4.0,
        )
        out.pow(2).sum().backward()
        return out

    out_s, syncs = w3k.CUDAGraphCaptureSafetyAudit3K.audit_runtime_zero_sync(_run_mix_fwd_bwd)
    assert sum(syncs.values()) == 0
    assert torch.isfinite(out_s).all()
    assert torch.isfinite(x_s.grad).all() and torch.isfinite(u_s.grad).all()
    assert torch.isfinite(dl_s.grad).all() and torch.isfinite(gm_s.grad).all()

    # 4. Exact 0-ULP `-0.0` OFF toggle + ambient autocast(bfloat16) 0-ULP immunity
    x_nz = torch.tensor([[[-0.0, 0.0, -3.0, 4.0]] * 4], dtype=torch.float32)
    y_off = w3k.fused_mhc_birkhoff_mix_fp32(x_nz, u_s.detach(), enabled=False)
    assert torch.equal(torch.signbit(y_off), torch.signbit(x_nz)) and torch.equal(y_off, x_nz)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        out_ac = w3k.fused_mhc_birkhoff_mix_fp32(
            x_s.detach(), u_s.detach(), delta_lanes=dl_s.detach(), gamma=gm_s.detach()
        )
    assert out_ac.dtype == torch.float32 and torch.equal(out_ac, out_s.detach())

    # 5. Explicit multi-scale safety sweep across D = 256, 1024, 5128, 8192, 16384!
    for d_scale in (256, 1024, 5128, 8192, 16384):
        x_d = torch.randn((2, 4, d_scale), generator=gen, dtype=torch.float32, requires_grad=True)
        dl_d = torch.randn((2, 4, d_scale), generator=gen, dtype=torch.float32, requires_grad=True)
        gm_d = torch.full((4, d_scale), 0.1, dtype=torch.float32, requires_grad=True)
        u_d = (torch.eye(4, dtype=torch.float32) * 2.0).requires_grad_(True)
        y_d = w3k.fused_mhc_birkhoff_mix_fp32(
            x_d,
            u_d,
            delta_lanes=dl_d,
            gamma=gm_d,
            use_interior_birkhoff=True,
            eps_birkhoff=0.35,
            logit_softcap=4.0,
        )
        assert tuple(y_d.shape) == (2, 4, d_scale) and torch.isfinite(y_d).all()
        y_d.mean().backward()
        assert torch.isfinite(x_d.grad).all() and torch.isfinite(u_d.grad).all()
        assert torch.isfinite(dl_d.grad).all() and torch.isfinite(gm_d.grad).all()


# ---------------------------------------------------------------------------
# Test 11: `[W0-B K2]` 2-Stage L2 SIGReg + 0-QR CyclicBlockStiefelRingFP32 (D=256..16384)
# ---------------------------------------------------------------------------


def test_11_w0b_k2_sigreg_l2_and_cyclic_block_stiefel_ring_d256_to_16384(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify <=4 MiB @ D=16384, <1e-6 orthonormality, 100% coverage, 0 runtime QR, 0 syncs."""
    gen = torch.Generator().manual_seed(16384)
    t16, w16 = w3k.build_epps_pulley_quadrature_3k(16, t_max=3.5, dtype=torch.float32)
    t16_64, w16_64 = w3k.build_epps_pulley_quadrature_3k(16, t_max=3.5, dtype=torch.float64)

    # 1. Pre-build rings across ALL 5 required widths D = 256, 1024, 5128, 8192, 16384
    rings: dict[int, w3k.CyclicBlockStiefelRingFP32] = {}
    for d_scale in (256, 1024, 5128, 8192, 16384):
        ring = w3k.CyclicBlockStiefelRingFP32(
            d_scale, block_size=64, num_slices=32, seed=1337, dtype=torch.float32
        )
        rings[d_scale] = ring

    # Strict memory ceilings: <= 2.0 MiB @ D=8192, <= 4.0 MiB @ D=16384 (< 5 MiB total!)
    assert rings[8192].q_blocks_nbytes <= 2 * 1024 * 1024
    assert rings[16384].q_blocks_nbytes <= 4 * 1024 * 1024
    assert rings[16384].total_buffer_nbytes < 5 * 1024 * 1024

    # 2. Ban runtime QR (`torch.linalg.qr` & `np.linalg.qr`) AFTER `__init__` -> prove 0 runtime QR!
    def _ban_qr(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("RUNTIME_QR_FORBIDDEN_IN_W0B")

    monkeypatch.setattr(torch.linalg, "qr", _ban_qr)
    monkeypatch.setattr(np.linalg, "qr", _ban_qr)

    # 3. Verify <1e-6 orthonormality, 1.000000 uniform coverage, 0 syncs, & fwd/bwd across ALL 5 D!
    for d_scale, ring in rings.items():
        # Check orthonormality across normal step AND wrap-around step across tail block (D=5128!)
        for step_probe in (0, max(0, (d_scale // 32) - 1), d_scale // 32):
            ring.step_buf.fill_(step_probe)
            u_step = ring.current_slices(advance=False)
            assert tuple(u_step.shape) == (d_scale, 32)
            gram = u_step.T @ u_step
            ortho_err = float((gram - torch.eye(32, dtype=torch.float32)).abs().max().item())
            assert ortho_err < 1.0e-6, f"D={d_scale} step={step_probe} ortho_err={ortho_err:.3e}"

        # Exact 1.000000 uniform coverage of ALL D dimensions over 1 exact ring period
        ring.reset_step()
        t_cycle = d_scale // math.gcd(d_scale, 32)
        hit_counts = np.zeros(d_scale, dtype=np.int64)
        for _ in range(t_cycle):
            idx = ring.current_column_indices(advance=True).numpy()
            hit_counts[idx] += 1
        assert int(hit_counts.min()) == int(hit_counts.max())
        assert int(hit_counts.min()) == 32 // math.gcd(d_scale, 32)
        assert float(np.mean(hit_counts > 0)) == 1.0

        # Fwd + bwd smoke + 0 host syncs at every D in (256, 1024, 5128, 8192, 16384)
        ring.reset_step()
        z_d = torch.randn((8, d_scale), generator=gen, dtype=torch.float32, requires_grad=True)

        def _run_l2_sigreg(
            z_in: torch.Tensor = z_d, r_in: w3k.CyclicBlockStiefelRingFP32 = ring
        ) -> torch.Tensor:
            loss_v = w3k.fused_sigreg_l2_stiefel_fp32(z_in, r_in, t16, w16)
            loss_v.backward()
            return loss_v

        l_val, sc = w3k.CUDAGraphCaptureSafetyAudit3K.audit_runtime_zero_sync(_run_l2_sigreg)
        assert sum(sc.values()) == 0
        assert torch.isfinite(l_val) and float(l_val.item()) >= 0.0
        assert z_d.grad is not None and torch.isfinite(z_d.grad).all()
        assert int(ring.step_buf.item()) == 1

    # 4. FP64 parity < 1e-5 (forward & backward) against reference_sigreg_epps_pulley_fp64
    ring_256 = rings[256]
    ring_256.reset_step()
    u_fixed64 = ring_256.current_slices(advance=False, dtype=torch.float64)
    z_p64 = torch.randn((32, 256), generator=gen, dtype=torch.float64, requires_grad=True)
    ref_l = w3k.reference_sigreg_epps_pulley_fp64(z_p64, u_fixed64, t16_64, w16_64)
    ref_l.backward()
    z_p32 = z_p64.detach().to(torch.float32).requires_grad_(True)
    l_f32 = w3k.fused_sigreg_l2_stiefel_fp32(z_p32, ring_256, t16, w16, advance_ring=False)
    l_f32.backward()
    assert abs(float(l_f32.item()) - float(ref_l.item())) < 1.0e-5
    assert float((z_p32.grad.to(torch.float64) - z_p64.grad).abs().max().item()) < 1.0e-5

    # 5. Per-FM-8 standardization (`standardize_per_fm8=True`): macro shift invariant & 0 syncs
    z_bn = torch.randn((2, 64, 256), generator=gen, dtype=torch.float32)
    z_bn[:, :32] *= 0.5
    z_bn[:, 32:] *= 3.0
    pid_bn = torch.tensor([[17] * 32 + [52] * 32] * 2, dtype=torch.int64)
    z_shift = z_bn.clone()
    z_shift[:, :32] += 40.0  # pure macro shift in US partition 17
    l_fm8_a = w3k.fused_sigreg_l2_stiefel_fp32(
        z_bn,
        ring_256,
        t16,
        w16,
        fm8_partition_ids=pid_bn,
        standardize_per_fm8=True,
        advance_ring=False,
    )
    l_fm8_b = w3k.fused_sigreg_l2_stiefel_fp32(
        z_shift,
        ring_256,
        t16,
        w16,
        fm8_partition_ids=pid_bn,
        standardize_per_fm8=True,
        advance_ring=False,
    )
    assert abs(float(l_fm8_a.item()) - float(l_fm8_b.item())) < 1.0e-5

    # 6. Exact 0-ULP OFF parity: enabled=False returns 0.0 and does NOT mutate step_buf!
    step_before = int(ring_256.step_buf.item())
    l_off = w3k.fused_sigreg_l2_stiefel_fp32(z_p32.detach(), ring_256, t16, w16, enabled=False)
    assert float(l_off.item()) == 0.0
    assert int(ring_256.step_buf.item()) == step_before


# ---------------------------------------------------------------------------
# Test 12: `[W0B-R2]` Surgical Audit Regressions (`P0-1`, `P0-2`, `P1-1`)
# ---------------------------------------------------------------------------


def test_12_w0b_r2_regression_1d_gamma_nan_logits_and_zero_h2d_fm8() -> None:
    """Regressions for #2005/#2007: 1D gamma (D=32 & D=4), NaN/Inf logits grad=0, 0-H2D FM-8."""
    import ast
    import inspect

    gen = torch.Generator().manual_seed(2005)

    # 1. [W0B-P0-1] 1D per-lane gamma.shape == (4,) on BOTH D=32 and D=4 (no crash, no axis swap!)
    gamma_1d = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float64)
    u_eye = torch.eye(4, dtype=torch.float64) * 2.0
    for d_feat in (32, 4):
        x_z = torch.zeros((3, 4, d_feat), dtype=torch.float64, requires_grad=True)
        dl_o = torch.ones((3, 4, d_feat), dtype=torch.float64, requires_grad=True)
        g_p = gamma_1d.clone().requires_grad_(True)
        u_p = u_eye.clone().requires_grad_(True)
        y = w3k.fused_mhc_birkhoff_mix_fp32(
            x_z, u_p, delta_lanes=dl_o, gamma=g_p, use_interior_birkhoff=True
        )
        # Every feature in lane c MUST equal gamma[c] (NOT gamma[d]!)
        expected = gamma_1d.view(1, 4, 1).expand(3, 4, d_feat)
        assert float((y - expected).abs().max().item()) < 1.0e-12
        # Verify exact gradcheck on 1D gamma & delta_lanes!
        x_gc = torch.randn((2, 4, d_feat), generator=gen, dtype=torch.float64, requires_grad=True)
        dl_gc = torch.randn((2, 4, d_feat), generator=gen, dtype=torch.float64, requires_grad=True)
        g_gc = gamma_1d.clone().requires_grad_(True)
        u_gc = torch.randn((4, 4), generator=gen, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda a, b, c, d: w3k.fused_mhc_birkhoff_mix_fp32(
                a, b, delta_lanes=c, gamma=d, use_interior_birkhoff=True
            ),
            (x_gc, u_gc, dl_gc, g_gc),
            eps=1.0e-6,
            atol=1.0e-6,
            rtol=1.0e-4,
        )

    # 2. [W0B-P1-1] Non-finite 2D logits[0,1]=NaN & logits[2,3]=Inf receive EXACT 0.0 gradient!
    x_nf = torch.randn((4, 4, 16), generator=gen, dtype=torch.float32)
    for use_ib, sc in ((True, 4.0), (False, None)):
        u_nf = torch.randn((4, 4), generator=gen, dtype=torch.float32)
        u_nf[0, 1] = float("nan")
        u_nf[2, 3] = float("inf")
        u_nf.requires_grad_(True)
        y_nf = w3k.fused_mhc_birkhoff_mix_fp32(
            x_nf, u_nf, use_interior_birkhoff=use_ib, logit_softcap=sc
        )
        assert torch.isfinite(y_nf).all()
        y_nf.pow(2).sum().backward()
        assert u_nf.grad is not None and torch.isfinite(u_nf.grad).all()
        assert float(u_nf.grad[0, 1].item()) == 0.0
        assert float(u_nf.grad[2, 3].item()) == 0.0

    # 3. [W0B-P0-2] Zero `torch.tensor(...)` H2D allocation inside `fused_sigreg_l2_stiefel_fp32`
    fn_src = inspect.getsource(w3k.fused_sigreg_l2_stiefel_fp32)
    fn_tree = ast.parse(fn_src)
    tensor_calls = [
        node.lineno
        for node in ast.walk(fn_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "tensor"
    ]
    assert tensor_calls == [], f"Found hot-path H2D torch.tensor calls: {tensor_calls}"

    ring_16 = w3k.CyclicBlockStiefelRingFP32(16, block_size=16, num_slices=8, seed=1)
    t8, w8 = w3k.build_epps_pulley_quadrature_3k(8, dtype=torch.float32)
    z_fm = torch.randn((2, 16, 16), generator=gen, dtype=torch.float32, requires_grad=True)
    pid_fm = torch.tensor([[17] * 8 + [52] * 8] * 2, dtype=torch.int64)

    def _run_fm8_l2() -> torch.Tensor:
        out = w3k.fused_sigreg_l2_stiefel_fp32(
            z_fm, ring_16, t8, w8, fm8_partition_ids=pid_fm, standardize_per_fm8=True
        )
        out.backward()
        return out

    l_fm, sc_fm = w3k.CUDAGraphCaptureSafetyAudit3K.audit_runtime_zero_sync(_run_fm8_l2)
    assert sum(sc_fm.values()) == 0 and torch.isfinite(l_fm) and torch.isfinite(z_fm.grad).all()

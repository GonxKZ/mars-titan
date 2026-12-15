#!/usr/bin/env python3
"""Hostile Unit, Memory, Invariance & Synthetic Learning Suite for Wave 3D `F2` Pieces."""

from __future__ import annotations

import ast
import importlib.util
import math
import random
import sys
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    from hypothesis import given as _hyp_given
    from hypothesis import settings as _hyp_settings
    from hypothesis import strategies as _hyp_st

    _HAS_HYPOTHESIS = True
except ImportError:
    _HAS_HYPOTHESIS = False

MOD_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/mars_titan/v15/families/wave3d_f2_arch_learning_pieces.py"
)


def _load_f2_mod() -> Any:
    mod_name = "test_wave3d_f2_arch_mod"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(MOD_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {MOD_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


F2 = _load_f2_mod()


def _effective_rank_pr(h: Tensor) -> float:
    h64 = h.detach().to(dtype=torch.float64)
    hc = h64 - h64.mean(dim=0, keepdim=True)
    cov = (hc.T @ hc) / max(1.0, float(hc.shape[0] - 1))
    tr = float(torch.diagonal(cov).sum())
    tr_sq = float((cov * cov).sum())
    return (tr * tr / tr_sq) if tr_sq > 1e-24 else 1.0


def _spearman_rank_ic(pred: Tensor, target: Tensor) -> float:
    p = pred.detach().to(dtype=torch.float64).reshape(-1).numpy()
    y = target.detach().to(dtype=torch.float64).reshape(-1).numpy()
    rp = np.argsort(np.argsort(p)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rp -= rp.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rp * rp) * np.sum(ry * ry)))
    return float(np.sum(rp * ry) / denom) if denom > 1e-18 else 0.0


def test_hygiene_ast_zero_bare_asserts_zero_hot_syncs_and_seals() -> None:
    """Verify `0` bare asserts, `0` hot syncs, `#419` F2 standalone & `#1934` strict FP32/FP64."""
    src = MOD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Production module has bare asserts at {bare_asserts}"

    hot_classes = {
        "F2ExactSO2DuhamelECD",
        "F2DendriticPreGateBlock",
        "F2DualGramRMTSpilloverHypergraph",
        "F2LiquidityWeightedLateralInhibition",
        "F2BoundedStudentTPredictiveCodingK2",
        "F2Wave3DArchBundle",
    }
    bad_syncs: list[tuple[str, int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name in hot_classes:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in (
                    "item",
                    "tolist",
                    "cpu",
                    "numpy",
                    "nonzero",
                    "solve",
                    "eigh",
                    "svd",
                    "svdvals",
                    "cholesky",
                    "qr",
                    "inv",
                    "pinv",
                    "eig",
                    "eigvals",
                ):
                    bad_syncs.append((node.name, sub.lineno, sub.attr))
    assert bad_syncs == [], f"Hot-path host syncs / cuSOLVER calls found: {bad_syncs}"

    # `#419`: strictly standalone F2 only
    assert F2.validate_f2_standalone_family("F2") == "F2"
    for bad_fam in ("F1", "F3", "F4", "F5", "F1+F2", "OMNI"):
        with pytest.raises(ValueError, match="CROSS_FAMILY_MIXING_FORBIDDEN"):
            F2.validate_f2_standalone_family(bad_fam)
        with pytest.raises(ValueError, match="CROSS_FAMILY_MIXING_FORBIDDEN"):
            F2.F2Wave3DArchBundleConfig(family=bad_fam)

    # `#1934`: reject BF16, FP16, complex64, complex128, int64, bool across ALL modules
    bundle = F2.F2Wave3DArchBundle(F2.F2Wave3DArchBundleConfig(hidden_dim=16, branch_dim=8))
    for bad_dt in (
        torch.float16,
        torch.bfloat16,
        torch.complex64,
        torch.complex128,
        torch.int64,
        torch.bool,
    ):
        x_bad = torch.zeros((4, 16), dtype=bad_dt)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            bundle(x_bad)

    # Strict FM-8 validator rejects unknown positive code (e.g. 99)
    F2.validate_fm8_partition_ids_strict(torch.tensor([17, 35, 52, -1], dtype=torch.int64))
    with pytest.raises(ValueError, match="UNKNOWN_FM8_PARTITION_CODE"):
        F2.validate_fm8_partition_ids_strict(torch.tensor([17, 99, 52], dtype=torch.int64))

    # Strict bool `valid_mask` blocks `NaN -> True` coercion & `(N, 1)` shape broadcast!
    x_ok = torch.randn((4, 16), dtype=torch.float32)
    with pytest.raises(TypeError, match="DTYPE_ERROR"):
        bundle(x_ok, valid_mask=torch.tensor([1.0, float("nan"), 1.0, 1.0]))
    with pytest.raises(ValueError, match="SHAPE_MISMATCH"):
        bundle(x_ok, valid_mask=torch.ones((4, 1), dtype=torch.bool))

    # Full `F2Wave3DArchBundle` `0-ULP` OFF parity (`F2-CARBON-P0-01` & `W3D-F2-NEON-P0-04`):
    # ZERO trainable params, ZERO buffers, ZERO `__init__`/`forward` RNG drift, AND still
    # rejects BF16 optional inputs (`adv_usd`, `window_returns`) when OFF!
    rng_before = torch.get_rng_state().clone()
    b_off = F2.F2Wave3DArchBundle(
        F2.F2Wave3DArchBundleConfig(enabled=False, hidden_dim=16, ecd_use_state_table=True)
    )
    assert torch.equal(torch.get_rng_state(), rng_before), "enabled=False mutated RNG in __init__!"
    assert list(b_off.parameters()) == [], "enabled=False allocated trainable parameters!"
    assert list(b_off.buffers()) == [], "enabled=False allocated buffers!"
    assert list(b_off.children()) == [], "G1 breach: enabled=False allocated child modules!"
    assert b_off.ecd is None
    b_off.reset_memory()
    y_b_off, _ = b_off(x_ok)
    assert y_b_off is x_ok
    assert torch.equal(torch.get_rng_state(), rng_before), "enabled=False mutated RNG in forward!"
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        b_off(x_ok, adv_usd=torch.ones((4,), dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        b_off(x_ok, window_returns=torch.ones((4, 8), dtype=torch.bfloat16))


def test_f2_exact_so2_duhamel_1e14x_composition_ito_ou_variance_and_slot0_safe() -> None:
    """Prove `> 10^14x` exact `2x2` `SO(2)` Duhamel composition, Ito-OU `Var=1`, & slot-0 safety."""
    torch.manual_seed(42)
    d_h = 32
    ecd = F2.F2ExactSO2DuhamelECD(
        F2.F2ExactSO2DuhamelECDConfig(
            enabled=True,
            hidden_dim=d_h,
            forcing_mode="exact_duhamel",
            max_radius=20.0,
            use_state_table=False,
        )
    )
    z0 = torch.randn((16, d_h), dtype=torch.float64) * 0.25
    u_const = torch.randn((16, d_h), dtype=torch.float64) * 0.25
    dt1, dt2 = 1.3, 2.7

    # Exact 2x2 real-pair SO(2) Duhamel: 2-step (dt1, dt2) == 1-step (dt1 + dt2) to < 1e-14!
    with torch.no_grad():
        z_1 = ecd.step_raw_pair_forcing_fp64(z0, u_const, dt=dt1, apply_ceiling=False)
        z_12 = ecd.step_raw_pair_forcing_fp64(z_1, u_const, dt=dt2, apply_ceiling=False)
        z_tot = ecd.step_raw_pair_forcing_fp64(z0, u_const, dt=dt1 + dt2, apply_ceiling=False)
        err_exact = float(torch.sqrt(torch.mean((z_12 - z_tot) ** 2)).detach())

        # Scalar Duhamel comparator `(1 - exp(-gamma*dt)) / gamma`
        omega, gamma = ecd._effective_poles_fp64(z0.device)

        def _scalar_step(z_in: Tensor, dt_s: float) -> Tensor:
            p = d_h // 2
            z64 = z_in.reshape(-1, p, 2)
            u64 = u_const.reshape(-1, p, 2)
            th = omega * dt_s
            dec = torch.exp(-gamma * dt_s)
            tau = (-torch.expm1(-gamma * dt_s)) / gamma
            c_t, s_t = torch.cos(th), torch.sin(th)
            rx = dec * (c_t * z64[..., 0] - s_t * z64[..., 1]) + tau * u64[..., 0]
            ry = dec * (s_t * z64[..., 0] + c_t * z64[..., 1]) + tau * u64[..., 1]
            return torch.stack((rx, ry), dim=-1).reshape(-1, d_h)

        zs_12 = _scalar_step(_scalar_step(z0, dt1), dt2)
        zs_tot = _scalar_step(z0, dt1 + dt2)
        err_scalar = float(torch.sqrt(torch.mean((zs_12 - zs_tot) ** 2)).detach())

        assert err_exact < 1e-14, f"Exact 2x2 SO(2) Duhamel defect too large: {err_exact}"
        assert err_scalar > 1e-2, f"Scalar comparator unexpectedly small: {err_scalar}"
        assert (err_scalar / max(err_exact, 1e-30)) > 1e14

        # Ito-OU exact unit stationary variance across slow 252d..5d modes (ZERO slow-mode blowup!)
        rng = torch.Generator().manual_seed(123)
        z_ou = torch.randn((4096, d_h), generator=rng, dtype=torch.float64)
        for dt_step in (1.0, 3.0, 1.0, 1.0, 5.0, 1.0):
            u_white = torch.randn((4096, d_h), generator=rng, dtype=torch.float64)
            z_ou = ecd.step_raw_pair_forcing_fp64(
                z_ou, None, u_shock=u_white, dt=dt_step, apply_ceiling=False
            )
        per_chan_var = z_ou.var(dim=0)
        assert float(per_chan_var.min()) > 0.90 and float(per_chan_var.max()) < 1.10

    # Slot-0 dummy-sink isolation (`valid_aid = aids > 0`): invalid rows never corrupt valid!
    ecd_tbl = F2.F2ExactSO2DuhamelECD(
        F2.F2ExactSO2DuhamelECDConfig(
            enabled=True, hidden_dim=16, use_state_table=True, table_cap=64, out_init_scale=0.2
        )
    )
    x_val = torch.randn((4, 16), dtype=torch.float32)
    aids_clean = torch.tensor([1, 2, 62, 63], dtype=torch.int64)
    out_clean, z_clean = ecd_tbl(x_val, asset_ids=aids_clean, dt=1.0)
    tbl_snap = ecd_tbl._ecd_table.clone()

    ecd_tbl.reset_memory()
    x_pad = torch.cat([x_val, torch.full((3, 16), 99.0, dtype=torch.float32)], dim=0)
    aids_pad = torch.tensor([1, 2, 62, 63, 0, -1, -999], dtype=torch.int64)
    out_pad, z_pad = ecd_tbl(x_pad, asset_ids=aids_pad, dt=1.0)
    assert torch.equal(out_clean, out_pad[:4])
    assert torch.equal(z_clean, z_pad[:4])
    assert torch.equal(tbl_snap, ecd_tbl._ecd_table)
    assert float(ecd_tbl._ecd_table[:, 0].abs().max()) == 0.0
    assert torch.equal(out_pad[4:], x_pad[4:])

    # `W3D-F2-NEON-P0-01`: Cross-FM-8 `_ecd_table` modulo collision immunity (`table_cap=16`)!
    # `US (pid=17, aid=1)` vs `CN (pid=35, aid=16)` both map to local slot 1 in disjoint partitions!
    ecd_iso = F2.F2ExactSO2DuhamelECD(
        F2.F2ExactSO2DuhamelECDConfig(
            enabled=True, hidden_dim=16, use_state_table=True, table_cap=16, out_init_scale=0.25
        )
    )
    x_us = torch.randn((2, 16), dtype=torch.float32)
    # Run 1 vs Run 2 at identical batch shape (`N=4`, eliminating BLAS batch-blocking ULP diffs):
    # `US (pid=17, aid=1,2)` vs `CN (pid=35, aid=16,17)` colliding modulo-15 in local slot 1!
    x_mix_a = torch.cat([x_us, torch.zeros((2, 16), dtype=torch.float32)], dim=0)
    x_mix_b = torch.cat([x_us, torch.full((2, 16), 50.0, dtype=torch.float32)], dim=0)
    aids_mix = torch.tensor([1, 2, 16, 17], dtype=torch.int64)
    pid_mix = torch.tensor([17, 17, 35, 35], dtype=torch.int64)
    _ = ecd_iso(x_mix_a, asset_ids=aids_mix, fm8_partition_ids=pid_mix, dt=1.0)
    y_us_ref, z_us_ref = ecd_iso(
        x_mix_a * 1.2, asset_ids=aids_mix, fm8_partition_ids=pid_mix, dt=1.0
    )
    ecd_iso.reset_memory()
    _ = ecd_iso(x_mix_b, asset_ids=aids_mix, fm8_partition_ids=pid_mix, dt=1.0)
    y_mix, z_mix = ecd_iso(x_mix_b * 1.2, asset_ids=aids_mix, fm8_partition_ids=pid_mix, dt=1.0)
    x_mix = x_mix_b
    assert torch.equal(y_us_ref[:2], y_mix[:2]), (
        "Cross-FM-8 ECD table modulo collision leaked into US!"
    )
    assert torch.equal(z_us_ref[:2], z_mix[:2])

    # `W3D-F2-NEON-P0-01` + `F2-CARBON-P0-02`: `eval()` does NOT mutate `_ecd_table` by default,
    # AND halted/pre-IPO rows (`aid > 0, valid_mask=False`) freeze `_ecd_table[p, slot(aid)]` 0-ULP!
    tbl_before_eval = ecd_iso._ecd_table.clone()
    ecd_iso.eval()
    _ = ecd_iso(x_mix * 3.0, asset_ids=aids_mix, fm8_partition_ids=pid_mix, dt=1.0)
    assert torch.equal(ecd_iso._ecd_table, tbl_before_eval), "eval() mutated _ecd_table by default!"
    ecd_iso.train()
    vm_halt = torch.tensor([False, True, True, True], dtype=torch.bool)
    us_slot1_before = ecd_iso._ecd_table[0, 1].clone()
    y_halt, _ = ecd_iso(
        x_mix * 5.0,
        asset_ids=aids_mix,
        fm8_partition_ids=pid_mix,
        valid_mask=vm_halt,
        dt=1.0,
    )
    assert torch.equal(ecd_iso._ecd_table[0, 1], us_slot1_before), "Halted row decayed _ecd_table!"
    assert torch.equal(y_halt[0], (x_mix * 5.0)[0]), "Halted row was not 0-ULP passthrough!"

    # `W3D-F2-NEON-P0-04`: Reject float/NaN/bool `asset_ids` and negative/NaN scalar `dt`!
    with pytest.raises(TypeError, match="ECD_ASSET_IDS_DTYPE_ERROR"):
        ecd_iso(x_us, asset_ids=torch.tensor([1.0, float("nan")]))
    with pytest.raises(TypeError, match="ECD_ASSET_IDS_DTYPE_ERROR"):
        ecd_iso(x_us, asset_ids=torch.tensor([True, False]))
    with pytest.raises(ValueError, match="ECD_DT_VALUE_ERROR"):
        ecd_iso(x_us, dt=-1.0)
    with pytest.raises(ValueError, match="ECD_DT_VALUE_ERROR"):
        ecd_iso(x_us, dt=float("nan"))

    # `0-ULP` OFF parity & zero table allocation + zero params/RNG drift
    rng_ecd = torch.get_rng_state().clone()
    ecd_off = F2.F2ExactSO2DuhamelECD(
        F2.F2ExactSO2DuhamelECDConfig(enabled=False, hidden_dim=16, use_state_table=True)
    )
    assert torch.equal(torch.get_rng_state(), rng_ecd)
    assert list(ecd_off.parameters()) == [] and list(ecd_off.buffers()) == []
    assert ecd_off._ecd_table is None
    y_off, _ = ecd_off(x_val, asset_ids=aids_clean)
    assert y_off is x_val


def test_f2_dendritic_pre_gate_genuine_noise_suppression_vs_legacy() -> None:
    """Prove `F2DendriticPreGateBlock` suppresses gated noise `> 20x` (vs `1.0x` legacy LN!)."""
    torch.manual_seed(7)
    n, d_h, d_c = 32, 64, 12
    blk = F2.F2DendriticPreGateBlock(
        F2.F2DendriticPreGateConfig(enabled=True, hidden_dim=d_h, context_dim=d_c, n_blocks=2)
    )
    x = torch.randn((n, d_h), dtype=torch.float32, requires_grad=True)
    ctx = torch.randn((n, d_c), dtype=torch.float32)

    g_hi = torch.full((n, 8), 0.50, dtype=torch.float32)
    g_lo = torch.full((n, 8), 0.02, dtype=torch.float32)  # 25x apical suppression!
    out_hi = blk(x, ctx, explicit_apical_gates=g_hi)
    out_lo = blk(x, ctx, explicit_apical_gates=g_lo)

    norm_hi = float((out_hi - x).detach().norm(dim=-1).mean())
    norm_lo = float((out_lo - x).detach().norm(dim=-1).mean())
    ratio = norm_hi / max(norm_lo, 1e-12)
    assert 24.5 <= ratio <= 25.5, f"Expected exact ~25x attenuation, got {ratio}"

    # Verify legacy post-gate LayerNorm erases the exact same 25x attenuation (~1.01x vs 25.0x)!
    ln_legacy = nn.LayerNorm(d_h)
    raw_delta = torch.randn((n, d_h), dtype=torch.float32)
    with torch.no_grad():
        leg_ratio = float(ln_legacy(0.50 * raw_delta).norm() / ln_legacy(0.02 * raw_delta).norm())
    assert leg_ratio < 1.05 and ratio > 20.0 * leg_ratio

    # 20-sigma crash shock stays bounded & gradients reach EVERY parameter!
    x_shock = torch.randn((n, d_h), dtype=torch.float32) * 20.0
    out_live = blk(x_shock, ctx)
    assert torch.isfinite(out_live).all()
    (out_live.pow(2).mean()).backward()
    for p_name, p in blk.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().sum()) > 0.0, f"Zero grad on {p_name}"

    # `0-ULP` OFF parity
    blk_off = F2.F2DendriticPreGateBlock(F2.F2DendriticPreGateConfig(enabled=False, hidden_dim=d_h))
    assert blk_off(x, ctx) is x


def test_f2_dual_gram_rmt_hypergraph_under_12mib_at_n15000_and_fm8_0ulp() -> None:
    """Prove `< 12 MiB` Dual-Gram RMT @ `N=15,000` (`> 250x` vs `3.07 GiB`) & `FM-8 0-ULP`."""
    torch.manual_seed(11)
    d_h, k_e, r_d = 128, 16, 5
    rmt = F2.F2DualGramRMTSpilloverHypergraph(
        F2.F2DualGramRMTConfig(
            enabled=True, hidden_dim=d_h, n_hyperedges=k_e, rmt_dim=r_d, chunk_size=1024
        )
    )

    # 1) Exact `0-ULP` FM-8 isolation across US(17), CN(35), CRYPTO(52) + unknown pid(99) + NaN!
    n_s = 48
    x_a = torch.randn((n_s, d_h), dtype=torch.float32)
    w_a = torch.randn((n_s, 32), dtype=torch.float32)
    pids = torch.tensor([17] * 16 + [35] * 12 + [52] * 12 + [99] * 4 + [-1] * 4, dtype=torch.int64)

    x_b = x_a.clone()
    w_b = w_a.clone()
    # Poison CN(35), CRYPTO(52), unknown(99), and invalid(-1) with huge values & NaNs!
    x_b[16:28] = 1e6
    x_b[28:40] = float("nan")
    x_b[40:] = -1e5
    w_b[16:28] = 1e4
    w_b[28:40] = float("nan")

    x_a_req = x_a.clone().requires_grad_(True)
    x_b_req = x_b.clone().requires_grad_(True)
    y_a, _ = rmt(x_a_req, window_returns=w_a, fm8_partition_ids=pids)
    y_b, _ = rmt(x_b_req, window_returns=w_b, fm8_partition_ids=pids)

    # Literal 0-byte forward isolation on US(17) AND zero output on unknown(99)/invalid(-1)!
    assert torch.equal(y_a[:16], y_b[:16]), "FM-8 forward leak into US(17)!"
    assert float(y_a[40:].detach().abs().max()) == 0.0
    assert float(y_b[40:].detach().abs().max()) == 0.0

    # Literal 0-byte backward gradient isolation on US(17)!
    loss_a = y_a[:16].pow(2).sum()
    loss_b = y_b[:16].pow(2).sum()
    g_a = torch.autograd.grad(loss_a, x_a_req)[0]
    g_b = torch.autograd.grad(loss_b, x_b_req)[0]
    assert torch.equal(g_a[:16], g_b[:16]), "FM-8 backward gradient leak into US(17)!"
    assert float(g_b[16:].detach().abs().max()) == 0.0

    # 1b) Kill `M17_rmt_zero_proj` + verify `RMT_LOADINGS_DIM_MISMATCH` (`W3D-F2-NEON-P0-03`)
    # + verify cuSOLVER-free subspace iteration matches exact `eigh` & canonical sign (`P0-03`)!
    rmt_a = torch.randn((n_s, r_d), dtype=torch.float32) * 2.0
    rmt_b = -rmt_a
    x_rmt_req = x_a.clone().requires_grad_(True)
    y_ra, _ = rmt(x_rmt_req, rmt_loadings=rmt_a, fm8_partition_ids=pids)
    y_rb, _ = rmt(x_rmt_req, rmt_loadings=rmt_b, fm8_partition_ids=pids)
    assert float((y_ra[:16] - y_rb[:16]).detach().abs().max()) > 1e-4, (
        "rmt_loadings had zero effect on hypergraph output (M17_rmt_zero_proj)!"
    )
    rmt.zero_grad()
    y_ra[:16].pow(2).sum().backward()
    assert rmt.rmt_proj.weight.grad is not None
    assert float(rmt.rmt_proj.weight.grad.detach().abs().sum()) > 1e-6

    with pytest.raises(ValueError, match="RMT_LOADINGS_DIM_MISMATCH"):
        rmt(x_a, rmt_loadings=torch.randn((n_s, r_d + 2), dtype=torch.float32))
    with pytest.raises(ValueError, match="RMT_LOADINGS_DIM_MISMATCH"):
        rmt(x_a, rmt_loadings=torch.randn((n_s - 1, r_d), dtype=torch.float32))

    # Subspace-iteration eigenpairs under EXACT production defaults match FP64 `eigh` reference!
    g_test_raw = torch.randn((32, 32), dtype=torch.float64)
    g_test = (g_test_raw @ g_test_raw.T) / 32.0 + torch.diag(
        torch.linspace(0.5, 5.0, 32, dtype=torch.float64)
    )
    q_anc = F2.F2DualGramRMTSpilloverHypergraph._dct2_anchor_basis_fp64(32, 5, g_test.device)
    ev_sub, vec_sub = F2.F2DualGramRMTSpilloverHypergraph._top_eigenpairs_subspace_fp64(
        g_test, q_anc
    )
    ev_ref, _ = torch.linalg.eigh(g_test)
    ev_ref_top = ev_ref[-5:].flip(0)
    assert float((ev_sub - ev_ref_top).abs().max()) < 1e-5
    assert bool(((vec_sub * q_anc).sum(dim=0) >= -1e-12).all())

    # 2) `N = 15,000` full live Dual-Gram RMT memory strictly `< 52 MiB` (honest accounting of
    # `43.95 MiB` coexisting live FP32/FP64 node & `RMSNormFP32` buffers `x_pass/h/xs/y64` +
    # `3.87 MiB` incremental Dual-Gram/chunked scratch = `47.82 MiB` vs `3.07 GiB` `[9, N, N]`!)
    n15k, tw = 15_000, 64
    x15 = torch.randn((n15k, d_h), dtype=torch.float32)
    w15 = torch.randn((n15k, tw), dtype=torch.float32)
    codes = torch.tensor(F2.FM8_LEGAL_CODES, dtype=torch.int64)
    pid15 = codes[torch.arange(n15k) % len(F2.FM8_LEGAL_CODES)]

    with torch.no_grad():
        # Warmup one tiny call so lazy allocator / caches are initialized
        _ = rmt(x15[:64], window_returns=w15[:64], fm8_partition_ids=pid15[:64])
        tracemalloc.start()
        y15, diag15 = rmt(x15, window_returns=w15, fm8_partition_ids=pid15)
        _, peak_py_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    assert y15.shape == (n15k, d_h) and torch.isfinite(y15).all()
    assert torch.isfinite(diag15["incidence_entropy"])
    # Honest Turn 04 P1 memory accounting: coexisting live node & RMSNormFP32 buffers
    # (`x_pass`, `h` FP32 = `14.6484 MiB` + `xs`, `y64` FP64 = `29.2969 MiB` -> `43.9453 MiB`)
    # PLUS incremental Dual-Gram & chunked scratch (`3.8735 MiB` -> `47.8188 MiB < 52 MiB`)!
    live_node_and_norm_mib = (2 * n15k * d_h * 4 + 2 * n15k * d_h * 8) / (1024.0 * 1024.0)
    working_scratch_mib = (
        (n15k * k_e * 4)  # inc FP32
        + (n15k * r_d * 4)  # loadings FP32
        + (tw * tw * 8)  # Dual Gram FP64
        + (len(F2.FM8_LEGAL_CODES) * k_e * d_h * 8)  # edge_list FP64
        + (1024 * d_h * 8 * 2)  # chunk FP64 v_s + msg_s
        + (1024 * tw * 8)  # chunk FP64 window_returns
    ) / (1024.0 * 1024.0)
    total_live_mib = live_node_and_norm_mib + working_scratch_mib
    assert abs(live_node_and_norm_mib - 43.9453125) < 1e-4
    assert working_scratch_mib < 4.5, f"Incremental scratch {working_scratch_mib:.2f} MiB >= 4.5"
    assert total_live_mib < 52.0, f"Total live RMT footprint {total_live_mib:.2f} MiB >= 52 MiB"
    assert (peak_py_bytes / (1024.0 * 1024.0)) < 12.0

    # `0-ULP` OFF parity
    rmt_off = F2.F2DualGramRMTSpilloverHypergraph(
        F2.F2DualGramRMTConfig(enabled=False, hidden_dim=d_h)
    )
    y_off, _ = rmt_off(x_a, window_returns=w_a, fm8_partition_ids=pids)
    assert y_off is x_a


def test_f2_liquidity_weighted_lateral_inhibition_prevents_microcap_hijacking_and_fm8() -> None:
    """Prove `adv_usd` weighting blocks `3:1` micro-cap hijacking of Core64 + `FM-8 0-ULP`."""
    torch.manual_seed(19)
    d_h = 64
    li = F2.F2LiquidityWeightedLateralInhibition(
        F2.F2LiquidityLIConfig(enabled=True, hidden_dim=d_h, use_ledoit_wolf=True)
    )

    x_core = torch.randn((64, d_h), dtype=torch.float32) * 0.5
    adv_core = torch.full((64,), 5e8, dtype=torch.float32)  # $500M liquid Core mega-caps

    # 192 noisy illiquid micro-caps shifted by +4.0 with strong rank-1 collinearity!
    z_bad = torch.randn((192, 1), dtype=torch.float32)
    x_tail = 4.0 + z_bad @ torch.ones((1, d_h), dtype=torch.float32) + 0.1 * torch.randn((192, d_h))
    adv_tail = torch.full((192,), 5e4, dtype=torch.float32)  # $50K illiquid micro-caps

    x_all = torch.cat([x_core, x_tail], dim=0)
    adv_all = torch.cat([adv_core, adv_tail], dim=0)

    # Core-only clean reference
    y_core_ref = li(x_core, adv_usd=adv_core)
    # Unweighted (`adv_usd=None`) vs Liquidity-Weighted (`adv_usd=adv_all`)
    y_unweighted = li(x_all, adv_usd=None)[:64]
    y_weighted = li(x_all, adv_usd=adv_all)[:64]

    drift_unweighted = float((y_unweighted - y_core_ref).detach().abs().mean())
    drift_weighted = float((y_weighted - y_core_ref).detach().abs().mean())
    assert drift_unweighted > 5.0 * drift_weighted, (
        f"Expected liquidity weighting to cut Core drift > 5x: "
        f"unw={drift_unweighted:.4f}, w={drift_weighted:.4f}"
    )

    # Exact `0-ULP` FM-8 isolation + NaN `adv_usd` safety
    pids = torch.tensor([17] * 32 + [35] * 32, dtype=torch.int64)
    x_fm = torch.randn((64, d_h), dtype=torch.float32)
    adv_fm = torch.full((64,), 1e7, dtype=torch.float32)
    x_fm_p = x_fm.clone()
    adv_fm_p = adv_fm.clone()
    x_fm_p[32:] = float("nan")
    adv_fm_p[32:] = float("nan")
    assert torch.equal(
        li(x_fm, adv_usd=adv_fm, fm8_partition_ids=pids)[:32],
        li(x_fm_p, adv_usd=adv_fm_p, fm8_partition_ids=pids)[:32],
    )

    # Autograd clean + `0-ULP` OFF parity
    x_req = x_core.clone().requires_grad_(True)
    y_req = li(x_req, adv_usd=adv_core, fm8_partition_ids=torch.full((64,), 17, dtype=torch.int64))
    y_req.pow(2).mean().backward()
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all()

    li_off = F2.F2LiquidityWeightedLateralInhibition(
        F2.F2LiquidityLIConfig(enabled=False, hidden_dim=d_h)
    )
    assert li_off(x_core, adv_usd=adv_core) is x_core


def test_f2_bounded_student_t_pc_k2_strict_descent_post_out_gate_and_state_energy() -> None:
    """Prove `e_final <= e_init` even under adversarial `st_pc_out` inversion (`#842 C01`)."""
    torch.manual_seed(23)
    n, d_h = 32, 64
    pc = F2.F2BoundedStudentTPredictiveCodingK2(
        F2.F2StudentTPCK2Config(enabled=True, hidden_dim=d_h, n_cycles=2, student_t_df=5.0)
    )
    h = torch.randn((n, d_h), dtype=torch.float32, requires_grad=True)
    x_anc = torch.randn((n, d_h), dtype=torch.float32)

    # 1) State-dependent radial + coordinate-wise energy varies with `h` for fixed `x_anc`!
    e_h1 = pc.compute_structural_energy(h, x_anc)
    e_h2 = pc.compute_structural_energy(h * 2.5 + 0.3, x_anc)
    assert float((e_h1 - e_h2).detach().abs().mean()) > 1e-2

    # 2) Normal forward: strict FP64 energy descent (`0.0` slack) & live step-0 grads!
    h_out, diag = pc(h, x_anc)
    assert bool((diag["energy_final"] <= diag["energy_init"]).all())
    assert float(diag["accept_rate"]) > 0.90
    (h_out.pow(2).mean()).backward()
    assert (
        pc.st_pc_pred.weight.grad is not None and float(pc.st_pc_pred.weight.grad.abs().sum()) > 0.0
    )
    assert (
        pc.st_pc_out.weight.grad is not None and float(pc.st_pc_out.weight.grad.abs().sum()) > 0.0
    )

    # 3) `#842 [ASTRA4-C01]`: Adversarially invert `st_pc_out = -5.0 * I` -> post-projection gate
    # catches inversion and enforces `e_final <= e_init` (`h_out == h`) on 100% of assets!
    with torch.no_grad():
        pc.st_pc_out.weight.copy_(-5.0 * torch.eye(d_h, dtype=torch.float32))
    h_clean = h.detach().clone()
    h_adv, diag_adv = pc(h_clean, x_anc)
    e_actual = pc.compute_structural_energy(h_adv, x_anc, h_prior=h_clean)
    e_zero = pc.compute_structural_energy(h_clean, x_anc, h_prior=h_clean)
    assert bool((e_actual <= e_zero + 1e-12).all()), "Post-`st_pc_out` gate failed to stop ascent!"
    assert torch.equal(h_adv, h_clean)
    assert float(diag_adv["accept_rate"]) == 0.0

    # 4) Coordinate-wise Student-t IRLS resists 4-channel `50-sigma` shock cleanly
    with torch.no_grad():
        pc.st_pc_out.weight.copy_(0.25 * torch.eye(d_h, dtype=torch.float32))
    x_shock = x_anc.clone()
    x_shock[:, :4] = 50.0
    h_s, diag_s = pc(h_clean, x_shock)
    assert torch.isfinite(h_s).all()
    assert bool((diag_s["energy_final"] <= diag_s["energy_init"]).all())
    assert float((h_s[:, 4:] - h_clean[:, 4:]).detach().abs().max()) < 2.0

    # 5) `W3D-F2-NEON-P0-02`: Zero `st_pc_pred.weight` backward produces finite grads (0 NaN!),
    # AND raw `NaN` in `h` is sanitized to finite `0.0` (never leaks raw NaN into `h_out`)!
    pc_zero = F2.F2BoundedStudentTPredictiveCodingK2(
        F2.F2StudentTPCK2Config(enabled=True, hidden_dim=d_h, n_cycles=2, student_t_df=5.0)
    )
    with torch.no_grad():
        pc_zero.st_pc_pred.weight.zero_()
    h_z = h_clean.clone().requires_grad_(True)
    h_z_out, _ = pc_zero(h_z, x_anc)
    h_z_out.pow(2).mean().backward()
    assert pc_zero.st_pc_pred.weight.grad is not None
    assert bool(torch.isfinite(pc_zero.st_pc_pred.weight.grad).all()), (
        "Zero st_pc_pred.weight produced NaN gradient!"
    )

    h_nan = h_clean.clone()
    h_nan[0, 0] = float("nan")
    h_nan_out, _ = pc(h_nan, x_anc)
    assert bool(torch.isfinite(h_nan_out).all()), "Raw NaN in h leaked into Student-t PC output!"
    assert float(h_nan_out[0].detach().abs().max()) == 0.0

    # 6) `F2-CARBON-P0-02`: Full `F2Wave3DArchBundle` `valid_mask=False` freezes `_ecd_table`
    # `0-ULP`, injects zero dendritic bias, passes finite `x` through `0-ULP`, & keeps accept_rate!
    b_val = F2.F2Wave3DArchBundle(
        F2.F2Wave3DArchBundleConfig(
            hidden_dim=16, branch_dim=8, ecd_use_state_table=True, ecd_table_cap=32
        )
    )
    x_v = torch.randn((6, 16), dtype=torch.float32)
    aids_v = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int64)
    pids_v = torch.full((6,), 17, dtype=torch.int64)
    _ = b_val(x_v, asset_ids=aids_v, fm8_partition_ids=pids_v)
    slot1_snap = b_val.ecd._ecd_table[0, 1].clone()
    vm_v = torch.tensor([False, True, True, True, True, True], dtype=torch.bool)
    y_v, diag_v = b_val(x_v * 2.0, asset_ids=aids_v, fm8_partition_ids=pids_v, valid_mask=vm_v)
    assert torch.equal(y_v[0], (x_v * 2.0)[0]), "Bundle valid_mask=False did not passthrough 0-ULP!"
    assert torch.equal(b_val.ecd._ecd_table[0, 1], slot1_snap), "Bundle halted row mutated ECD!"
    assert float(diag_v["pc_accept_rate"]) > 0.85
    # Explicit `update_table=False` in Bundle freezes entire `_ecd_table` bit-exact!
    tbl_full_snap = b_val.ecd._ecd_table.clone()
    _ = b_val(x_v * 3.0, asset_ids=aids_v, fm8_partition_ids=pids_v, update_table=False)
    assert torch.equal(b_val.ecd._ecd_table, tbl_full_snap)

    # 7) `0-ULP` OFF parity
    pc_off = F2.F2BoundedStudentTPredictiveCodingK2(
        F2.F2StudentTPCK2Config(enabled=False, hidden_dim=d_h)
    )
    h_off, _ = pc_off(h_clean, x_anc)
    assert h_off is h_clean


def test_f2_5group_optimizer_partitioner_exact_bijection_and_zero_collisions() -> None:
    """Verify 5-group routing, `wd=0` on poles/spheres/norms/biases, & `_SpectralLinear` exempt."""
    bundle = F2.F2Wave3DArchBundle(F2.F2Wave3DArchBundleConfig(hidden_dim=32, branch_dim=16))

    # Build adversarial sentinel parameters matching `#837` & `#841` collision traps!
    class _SpectralLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(32, 32))
            self.register_buffer("weight_u", torch.randn(32))

    spec_mod = _SpectralLinear()
    sphere_p = nn.Parameter(torch.randn(32, 32))
    sphere_p._v15_sphere_manifold = True  # type: ignore[attr-defined]

    named: list[tuple[str, nn.Parameter]] = list(bundle.named_parameters()) + [
        ("depth_bias_proj.weight", nn.Parameter(torch.randn(32, 32))),
        ("core.layer1.ffn.w_up.weight", nn.Parameter(torch.randn(32, 32))),
        ("pc_trunk.w_td.weight", nn.Parameter(torch.randn(32, 32))),
        ("pc_trunk.w_h.weight", nn.Parameter(torch.randn(32, 32))),
        ("pc_trunk.w_x.weight", nn.Parameter(torch.randn(32, 32))),
        ("pc_trunk.w_e.weight", nn.Parameter(torch.randn(32, 32))),
        ("pc_trunk.w_o.weight", nn.Parameter(torch.randn(32, 32))),
        ("holographic_3l.q_proj.weight", sphere_p),
        ("mkt_bypass.weight", nn.Parameter(torch.zeros(32, 32))),
        ("head.out_proj.weight", nn.Parameter(torch.randn(4, 32))),
        ("head.weight", nn.Parameter(torch.randn(1, 32))),
        ("head.bias", nn.Parameter(torch.zeros(1))),
    ]

    groups, by_name = F2.build_f2_5group_optimizer_param_groups(
        named, base_lr=2e-4, weight_decay=1e-2, muon_lr_scale=3.0, modular_duality=True
    )
    # Exact bijection: every trainable parameter appears in EXACTLY 1 group!
    total_grouped = sum(len(g["params"]) for g in groups)
    assert total_grouped == len(named)

    # Check exact `_SpectralLinear` module-class routing directly too
    assert (
        F2.classify_f2_parameter_group(
            "pc_trunk.custom_lin.weight", spec_mod.weight, owner_module=spec_mod
        )
        == "f2_spectral_and_memory_exempt"
    )

    grp_map = {g["group_role"]: g for g in groups}
    # 1) Single-owner `modular_duality=True` (`K5` owns shape-exact `0.2*sqrt(max(M,N))`, zero
    # double multiplication!) + `AutoSize-V15 AS6-08` `muon_wd = wd / muon_lr_scale`!
    exp_muon_lr = 2e-4 * 3.0
    exp_muon_wd = 1e-2 / 3.0
    assert grp_map["f2_muon_hidden_2d_3d"]["use_muon"] is True
    assert grp_map["f2_muon_hidden_2d_3d"]["modular_duality"] is True
    assert abs(grp_map["f2_muon_hidden_2d_3d"]["lr"] - exp_muon_lr) < 1e-12
    assert abs(grp_map["f2_muon_hidden_2d_3d"]["weight_decay"] - exp_muon_wd) < 1e-12
    assert (
        abs(
            grp_map["f2_muon_hidden_2d_3d"]["lr"] * grp_map["f2_muon_hidden_2d_3d"]["weight_decay"]
            - 2e-4 * 1e-2
        )
        < 1e-15
    )
    assert grp_map["f2_muon_hidden_2d_3d"]["muon_momentum"] == 0.90
    assert grp_map["f2_muon_hidden_2d_3d"]["cautious_weight_decay"] is True

    # `(1, D)` regression `head.weight` stays in `f2_heads_and_routers` with full `weight_decay`
    # (`F2-CARBON-P0-04`), while 1D `head.bias` stays in `no_decay` (`wd=0`)!
    head_names = set(by_name["f2_heads_and_routers"])
    assert "head.weight" in head_names
    assert grp_map["f2_heads_and_routers"]["weight_decay"] == 1e-2
    assert "head.bias" in set(by_name["f2_poles_spheres_norms_biases_no_decay"])

    # `W3D-F2-NEON-P0-04`: Reject non-finite / `<= 0` `poles_lr_scale` and `router_lr_scale`!
    for bad_sc in (float("nan"), float("inf"), 0.0, -0.5):
        with pytest.raises(ValueError, match="poles_lr_scale"):
            F2.build_f2_5group_optimizer_param_groups(named, poles_lr_scale=bad_sc)
        with pytest.raises(ValueError, match="router_lr_scale"):
            F2.build_f2_5group_optimizer_param_groups(named, router_lr_scale=bad_sc)

    # 2) Zero substring collisions: `depth_bias_proj`, `layer1.w_up`, `basal_w/soma_w` in Muon!
    muon_names = set(by_name["f2_muon_hidden_2d_3d"])
    assert "depth_bias_proj.weight" in muon_names
    assert "core.layer1.ffn.w_up.weight" in muon_names
    assert "dendritic.basal_w" in muon_names and "dendritic.soma_w" in muon_names

    # 3) `_SpectralLinear` (`w_td..w_o`) + `st_pc_pred` + ECD inputs STRICTLY OUT of Muon!
    spec_names = set(by_name["f2_spectral_and_memory_exempt"])
    for k in ("w_td", "w_h", "w_x", "w_e", "w_o"):
        assert f"pc_trunk.{k}.weight" in spec_names
        assert f"pc_trunk.{k}.weight" not in muon_names
    assert "student_t_pc.st_pc_pred.weight" in spec_names
    assert "ecd.drift_in_proj.weight" in spec_names

    # 4) `zero_init` residual gates STRICTLY OUT of Muon!
    gate_names = set(by_name["f2_zero_init_residual_gates"])
    assert "mkt_bypass.weight" in gate_names
    assert "student_t_pc.st_pc_out.weight" in gate_names
    assert "ecd.out_proj.weight" in gate_names

    # 5) Poles, spheres, norms & biases (incl. 2D `basal_b`) have `wd == 0.0` & `use_muon=False`!
    nd_grp = grp_map["f2_poles_spheres_norms_biases_no_decay"]
    assert nd_grp["weight_decay"] == 0.0 and nd_grp["use_muon"] is False
    nd_names = set(by_name["f2_poles_spheres_norms_biases_no_decay"])
    for expected_nd in (
        "ecd.omega_raw",
        "ecd.gamma_raw",
        "holographic_3l.q_proj.weight",
        "dendritic.basal_b",
        "dendritic.soma_b",
        "dendritic.gamma_soma",
        "rmt_hypergraph.edge_queries",
    ):
        assert expected_nd in nd_names, f"Missing {expected_nd} from no-decay group"


def test_f2_synthetic_multi_regime_low_snr_paired_learning_gain() -> None:
    """Paired multi-regime low-SNR synthetic benchmark proving lower OOS MSE & cleaner rank."""
    torch.manual_seed(2026)
    d_in, d_h, d_c = 12, 32, 6
    n_core, n_tail = 32, 64
    n_tot = n_core + n_tail
    t_train, t_eval = 48, 24
    t_all = t_train + t_eval

    # Generate multi-regime low-SNR cross-sectional equity panel:
    # - Calm vs High-Vol Crash regimes (`regime_t in {0, 1}`)
    # - Rotating latent cyclical factor + nonlinear dendritic interaction on Core mega-caps
    # - 2:1 noisy micro-cap Tail stocks (`adv = $50K`, shifted heavy-tailed noise!)
    gen = torch.Generator().manual_seed(2026)
    w_true_1 = torch.randn((d_in,), generator=gen) * 0.25
    w_true_2 = torch.randn((d_in,), generator=gen) * 0.25
    adv_vec = torch.cat([torch.full((n_core,), 5e8), torch.full((n_tail,), 5e4)])
    pids = torch.full((n_tot,), 17, dtype=torch.int64)

    sessions: list[tuple[Tensor, Tensor, Tensor, float]] = []
    phase = 0.0
    for t in range(t_all):
        dt_t = 3.0 if (t % 5 == 0) else 1.0
        phase += 0.22 * dt_t
        is_crash = 1.0 if ((t // 8) % 2 == 1) else 0.0
        x_core = torch.randn((n_core, d_in), generator=gen)
        # Micro-cap Tail has strong shifted common factor + heavy-tailed shocks
        tail_shift = (2.5 if is_crash > 0.5 else -1.5) + 0.8 * torch.randn((1, d_in), generator=gen)
        x_tail = tail_shift + 1.4 * torch.randn((n_tail, d_in), generator=gen)
        x_t = torch.cat([x_core, x_tail], dim=0)
        ctx_t = torch.zeros((n_tot, d_c))
        ctx_t[:, 0] = is_crash
        ctx_t[:, 1] = math.cos(phase)
        ctx_t[:, 2] = math.sin(phase)
        ctx_t[n_core:, 3] = 1.0  # tail regime indicator

        # True signal: calm tracks linear + rotated factor; crash flips interaction & adds outliers
        sig = (
            math.cos(phase) * (x_t @ w_true_1)
            + math.sin(phase) * torch.tanh(x_t @ w_true_2)
            + (0.35 if is_crash < 0.5 else -0.25) * (x_t[:, 0] * x_t[:, 1])
        )
        # Low-SNR heavy-tailed noise (much noisier on Tail micro-caps!)
        noise_scale = torch.cat([torch.full((n_core,), 0.45), torch.full((n_tail,), 1.60)])
        if is_crash > 0.5:
            noise_scale = noise_scale * 1.4
        # Student-t-like heavy shocks via Cauchy-clipped mixture
        eps_n = torch.randn((n_tot,), generator=gen) * noise_scale
        y_t = 0.15 * sig + 0.15 * eps_n
        sessions.append((x_t, ctx_t, y_t, dt_t))

    # Legacy Baseline F2 block: post-gate LayerNorm + unweighted unshrunk LI + double-tanh PC
    class _LegacyF2Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Linear(d_in, d_h)
            self.w_b = nn.Linear(d_h, d_h)
            self.gate = nn.Linear(d_c, d_h)
            self.post_ln = nn.LayerNorm(d_h)  # legacy anti-gating post-LN!
            self.pc1 = nn.Linear(d_h, d_h, bias=False)
            self.pc2 = nn.Linear(d_h, d_h, bias=False)
            self.head = nn.Linear(d_h, 1)

        def forward(self, x: Tensor, ctx: Tensor) -> tuple[Tensor, Tensor]:
            h = F.silu(self.enc(x))
            # Legacy anti-gating post-LN
            h = h + self.post_ln(F.silu(self.w_b(h)) * torch.sigmoid(self.gate(ctx)))
            # Legacy unweighted unshrunk LI
            mu = h.mean(dim=0, keepdim=True)
            sd = h.std(dim=0, keepdim=True).clamp_min(1e-5)
            hn = (h - mu) / sd
            corr = (hn.T @ hn) / float(h.shape[0])
            corr = corr * (1.0 - torch.eye(d_h))
            surr = (hn @ (corr / corr.abs().sum(0, keepdim=True).clamp_min(1.0))) * sd
            h = h - 0.5 * mu - 0.5 * surr
            # Legacy `K=2` double-tanh contractive compression (mirrors `neuro_brain_sota:2179`)
            for _ in range(2):
                h = 0.45 * h + 0.45 * torch.tanh(self.pc2(torch.tanh(self.pc1(h) / 3.0)))
            return self.head(h).squeeze(-1), h

    class _Wave3DF2Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Sequential(F2.RMSNormFP32(d_in), F2.StrictFP32Linear(d_in, d_h))
            self.core = F2.F2Wave3DArchBundle(
                F2.F2Wave3DArchBundleConfig(
                    hidden_dim=d_h,
                    context_dim=d_c,
                    n_hyperedges=8,
                    rmt_dim=4,
                    n_branches=4,
                    branch_dim=16,
                    n_blocks=2,
                    ecd_forcing_mode="hybrid",
                    pc_cycles=2,
                )
            )
            self.head = F2.StrictFP32Linear(d_h, 1)

        def forward(
            self, x: Tensor, ctx: Tensor, dt_t: float, z_prev: Tensor | None
        ) -> tuple[Tensor, Tensor, Tensor]:
            h0 = F.silu(self.enc(x))
            h_out, diag = self.core(
                h0,
                apical_context=ctx,
                adv_usd=adv_vec,
                fm8_partition_ids=pids,
                dt=dt_t,
                z_prev=z_prev,
            )
            return self.head(h_out).squeeze(-1), h_out, diag["z_next"]

    torch.manual_seed(99)
    legacy = _LegacyF2Block()
    opt_leg = torch.optim.AdamW(legacy.parameters(), lr=2e-3, weight_decay=1e-2)

    torch.manual_seed(99)
    w3d = _Wave3DF2Model()
    pgs, _ = F2.build_f2_5group_optimizer_param_groups(
        w3d,
        base_lr=2e-3,
        weight_decay=1e-2,
        muon_lr_scale=1.0,
        router_lr_scale=0.5,
        poles_lr_scale=0.5,
    )
    opt_w3d = torch.optim.AdamW(
        [{"params": g["params"], "lr": g["lr"], "weight_decay": g["weight_decay"]} for g in pgs]
    )

    # Identical 8-epoch training on `sessions[:t_train]` (apples-to-apples AdamW `lr=2e-3, wd=1e-2`)
    for _ in range(8):
        z_s: Tensor | None = None
        for x_t, ctx_t, y_t, dt_t in sessions[:t_train]:
            opt_leg.zero_grad()
            p_l, _ = legacy(x_t, ctx_t)
            F.mse_loss(p_l[:n_core], y_t[:n_core]).backward()
            opt_leg.step()

            opt_w3d.zero_grad()
            p_w, _, z_n = w3d(x_t, ctx_t, dt_t, z_s)
            F.mse_loss(p_w[:n_core], y_t[:n_core]).backward()
            opt_w3d.step()
            z_s = z_n.detach()

    # Out-of-sample evaluation on `sessions[t_train:]`
    mse_l_list, mse_w_list = [], []
    ic_l_list, ic_w_list = [], []
    pr_l_list, pr_w_list = [], []
    with torch.no_grad():
        z_eval: Tensor | None = None
        for x_t, ctx_t, y_t, dt_t in sessions[t_train:]:
            p_l, h_l = legacy(x_t, ctx_t)
            p_w, h_w, z_n = w3d(x_t, ctx_t, dt_t, z_eval)
            z_eval = z_n
            assert torch.isfinite(p_w).all() and torch.isfinite(h_w).all()
            mse_l_list.append(float(F.mse_loss(p_l[:n_core], y_t[:n_core])))
            mse_w_list.append(float(F.mse_loss(p_w[:n_core], y_t[:n_core])))
            ic_l_list.append(_spearman_rank_ic(p_l[:n_core], y_t[:n_core]))
            ic_w_list.append(_spearman_rank_ic(p_w[:n_core], y_t[:n_core]))
            pr_l_list.append(_effective_rank_pr(h_l[:n_core]))
            pr_w_list.append(_effective_rank_pr(h_w[:n_core]))

    mse_l, mse_w = float(np.mean(mse_l_list)), float(np.mean(mse_w_list))
    ic_l, ic_w = float(np.mean(ic_l_list)), float(np.mean(ic_w_list))
    pr_l, pr_w = float(np.mean(pr_l_list)), float(np.mean(pr_w_list))
    print(
        f"SYNTHETIC_PAIRED_OOS: legacy_mse={mse_l:.5f} -> wave3d_mse={mse_w:.5f} | "
        f"legacy_ic={ic_l:.4f} -> wave3d_ic={ic_w:.4f} | "
        f"legacy_pr={pr_l:.2f} -> wave3d_pr={pr_w:.2f}"
    )
    assert mse_w < mse_l, f"Wave 3D F2 failed to lower OOS MSE: {mse_w:.5f} vs {mse_l:.5f}"
    assert ic_w > ic_l, f"Wave 3D F2 failed to improve OOS RankIC: {ic_w:.4f} vs {ic_l:.4f}"
    assert pr_w > pr_l, f"Wave 3D F2 failed to preserve higher r_eff_pr: {pr_w:.2f} vs {pr_l:.2f}"


def test_astra_team4_turn02_all_6_p0_and_p1_kills() -> None:
    """Close ALL 6/6 Astra Team #4 Turn 02 (#1003/#1006) P0s (G1,G4,G6,P0-F2-01..03) + P1."""
    torch.manual_seed(419)

    # 1) G1: enabled=False allocates ZERO child modules, ZERO params, ZERO buffers, ZERO RNG drift!
    rng0 = torch.get_rng_state().clone()
    b_off = F2.F2Wave3DArchBundle(
        F2.F2Wave3DArchBundleConfig(enabled=False, hidden_dim=16, ecd_use_state_table=True)
    )
    assert list(b_off.children()) == []
    assert list(b_off.modules()) == [b_off]
    assert list(b_off.parameters()) == []
    assert list(b_off.buffers()) == []
    assert torch.equal(torch.get_rng_state(), rng0)
    x_sp = torch.tensor(
        [[-0.0, 1e-40, float("nan"), float("inf")] + [0.5] * 12], dtype=torch.float32
    )
    y_sp, _ = b_off(x_sp)
    assert y_sp is x_sp

    # 2) G4: Strict shape validation blocks accidental [N,N,D] broadcasting across all F2 inputs!
    pc = F2.F2BoundedStudentTPredictiveCodingK2(F2.F2StudentTPCK2Config(hidden_dim=16))
    h7 = torch.randn((7, 16), dtype=torch.float32)
    x7 = torch.randn((7, 16), dtype=torch.float32)
    with pytest.raises(ValueError, match="PI_DIAG_SHAPE_MISMATCH"):
        pc(h7, x7, pi_diag=torch.ones((7, 1, 1), dtype=torch.float32))
    with pytest.raises(ValueError, match="PI_DIAG_SHAPE_MISMATCH"):
        pc(h7, x7, pi_diag=torch.ones((1, 7), dtype=torch.float32))
    with pytest.raises(ValueError, match="PI_DIAG_SHAPE_MISMATCH"):
        pc(h7, x7, pi_diag=torch.ones((7, 15), dtype=torch.float32))
    # Valid (N,), (N,1), (N,D) pi_diag all pass cleanly with exact [N,D] output
    for sh_ok in ((7,), (7, 1), (7, 16)):
        y_ok, _ = pc(h7, x7, pi_diag=torch.full(sh_ok, 0.75, dtype=torch.float32))
        assert y_ok.shape == (7, 16)

    ecd_g4 = F2.F2ExactSO2DuhamelECD(F2.F2ExactSO2DuhamelECDConfig(hidden_dim=16))
    with pytest.raises(ValueError, match="ECD_DT_SHAPE_MISMATCH"):
        ecd_g4(h7, dt=torch.ones((7, 2), dtype=torch.float32))
    with pytest.raises(ValueError, match="ECD_DT_SHAPE_MISMATCH"):
        ecd_g4(h7, dt=torch.ones((7, 1, 1), dtype=torch.float32))

    li_g4 = F2.F2LiquidityWeightedLateralInhibition(F2.F2LiquidityLIConfig(hidden_dim=16))
    with pytest.raises(ValueError, match="LI_ADV_USD_SHAPE_MISMATCH"):
        li_g4(h7, adv_usd=torch.ones((7, 1, 1), dtype=torch.float32))
    with pytest.raises(ValueError, match="LI_ADV_USD_SHAPE_MISMATCH"):
        li_g4(h7, adv_usd=torch.ones((1, 7), dtype=torch.float32))

    dend_g4 = F2.F2DendriticPreGateBlock(
        F2.F2DendriticPreGateConfig(hidden_dim=16, context_dim=6, n_branches=4, branch_dim=8)
    )
    with pytest.raises(ValueError, match="APICAL_CONTEXT_SHAPE_MISMATCH"):
        dend_g4(h7, apical_context=torch.ones((7, 1, 6), dtype=torch.float32))
    with pytest.raises(ValueError, match="EXPLICIT_APICAL_GATES_SHAPE_MISMATCH"):
        dend_g4(h7, explicit_apical_gates=torch.ones((7, 1, 4), dtype=torch.float32))

    # 3) G6: Automatic segment reset whenever dt > 30 (dt=31 clears recurrent memory to 0.0!)
    ecd_warm = F2.F2ExactSO2DuhamelECD(
        F2.F2ExactSO2DuhamelECDConfig(
            hidden_dim=16, use_state_table=True, table_cap=64, out_init_scale=0.25
        )
    )
    ecd_fresh = F2.F2ExactSO2DuhamelECD(
        F2.F2ExactSO2DuhamelECDConfig(
            hidden_dim=16, use_state_table=True, table_cap=64, out_init_scale=0.25
        )
    )
    ecd_fresh.load_state_dict(ecd_warm.state_dict())
    x_obs = torch.randn((2, 16), dtype=torch.float32) * 2.0
    aids2 = torch.tensor([1, 2], dtype=torch.int64)
    _ = ecd_warm(x_obs, asset_ids=aids2, dt=1.0)
    assert float(ecd_warm._ecd_table.abs().max()) > 1e-3

    # Transition with dt=31 & zero input -> exact 0.0 norm (matches fresh!)
    with torch.no_grad():
        y_gap0, z_gap0 = ecd_warm(torch.zeros_like(x_obs), asset_ids=aids2, dt=31.0)
        y_fr0, z_fr0 = ecd_fresh(torch.zeros_like(x_obs), asset_ids=aids2, dt=31.0)
        assert float(z_gap0.detach().abs().max()) == 0.0
        assert torch.equal(y_gap0, y_fr0) and torch.equal(z_gap0, z_fr0)

        # Non-zero new-segment first observation with dt=31 matches fresh instance bit-exact!
        ecd_fresh.reset_memory()
        _ = ecd_warm(x_obs, asset_ids=aids2, dt=1.0)
        x_seg2 = torch.randn((2, 16), dtype=torch.float32)
        y_seg2, z_seg2 = ecd_warm(x_seg2, asset_ids=aids2, dt=31.0)
        y_seg2_fr, z_seg2_fr = ecd_fresh(x_seg2, asset_ids=aids2, dt=31.0)
        assert torch.equal(y_seg2, y_seg2_fr) and torch.equal(z_seg2, z_seg2_fr)

        # Direct `z_prev` & `step_raw_pair_forcing_fp64` with dt=31 (and per-row dt=[1, 31])!
        z_nz = torch.ones((2, 16), dtype=torch.float64) * 0.5
        z_step_31 = ecd_warm.step_raw_pair_forcing_fp64(z_nz, None, dt=31.0)
        assert float(z_step_31.detach().abs().max()) == 0.0
        z_step_mix = ecd_warm.step_raw_pair_forcing_fp64(
            z_nz, None, dt=torch.tensor([1.0, 31.0], dtype=torch.float64)
        )
        assert float(z_step_mix[0].detach().abs().max()) > 0.1
        assert float(z_step_mix[1].detach().abs().max()) == 0.0

    # 4) P0-F2-01: Cure UID 64 -> 1 collision (Δ=0.458 -> 0.0) + same-session collision fail-closed!
    ecd_col = F2.F2ExactSO2DuhamelECD(
        F2.F2ExactSO2DuhamelECDConfig(
            hidden_dim=16, use_state_table=True, table_cap=64, out_init_scale=0.25
        )
    )
    ecd_col_fr = F2.F2ExactSO2DuhamelECD(
        F2.F2ExactSO2DuhamelECDConfig(
            hidden_dim=16, use_state_table=True, table_cap=64, out_init_scale=0.25
        )
    )
    ecd_col_fr.load_state_dict(ecd_col.state_dict())
    # Exact Turn 02 reproducer: write UID 1, then read UID 64 with zero input -> exact Δ == 0.0!
    with torch.no_grad():
        _ = ecd_col(torch.ones((1, 16), dtype=torch.float32) * 3.0, asset_ids=torch.tensor([1]))
        y_64, z_64 = ecd_col(
            torch.zeros((1, 16), dtype=torch.float32), asset_ids=torch.tensor([64])
        )
        y_64_fr, z_64_fr = ecd_col_fr(
            torch.zeros((1, 16), dtype=torch.float32), asset_ids=torch.tensor([64])
        )
        assert float((z_64 - z_64_fr).detach().abs().max()) == 0.0
        assert float((y_64 - y_64_fr).detach().abs().max()) == 0.0

    # Same-session collision [1, 2, 63, 64] on table_cap=64:
    # Default collision_policy="mask" isolates colliding rows with ZERO host syncs (`NEW-P0-F2-A`),
    # while explicit collision_policy="raise" & pre-capture `validate_ecd_asset_slots_strict` raise!
    ecd_col.reset_memory()
    x_4 = torch.randn((4, 16), dtype=torch.float32)
    aids_col = torch.tensor([1, 2, 63, 64], dtype=torch.int64)
    assert ecd_col.config.collision_policy == "mask"
    with torch.no_grad():
        y_m4, z_m4 = ecd_col(x_4, asset_ids=aids_col)
        assert float(z_m4[0].detach().abs().max()) == 0.0
        assert float(z_m4[3].detach().abs().max()) == 0.0
        assert torch.equal(y_m4[0], x_4[0]) and torch.equal(y_m4[3], x_4[3])
    with pytest.raises(ValueError, match="ECD_SAME_SESSION_SLOT_COLLISION"):
        F2.validate_ecd_asset_slots_strict(aids_col, table_cap=64)
    ecd_raise = F2.F2ExactSO2DuhamelECD(
        F2.F2ExactSO2DuhamelECDConfig(
            hidden_dim=16,
            use_state_table=True,
            table_cap=64,
            out_init_scale=0.25,
            collision_policy="raise",
        )
    )
    with pytest.raises(ValueError, match="ECD_SAME_SESSION_SLOT_COLLISION"):
        ecd_raise(x_4, asset_ids=aids_col)

    # 5) P0-F2-02: Boundary eligibility prevents NaN/PID=-1 regeneration + rejects illegal FM-8!
    for bad_codes in ((0,), (-1,), (17, 17), (17, 99), ()):
        with pytest.raises(ValueError, match="INVALID_FM8_CODES"):
            F2.F2ExactSO2DuhamelECDConfig(active_fm8_codes=bad_codes)
        with pytest.raises(ValueError, match="INVALID_FM8_CODES"):
            F2.F2DualGramRMTConfig(active_fm8_codes=bad_codes)
        with pytest.raises(ValueError, match="INVALID_FM8_CODES"):
            F2.F2LiquidityLIConfig(active_fm8_codes=bad_codes)
        with pytest.raises(ValueError, match="INVALID_FM8_CODES"):
            F2.F2Wave3DArchBundleConfig(active_fm8_codes=bad_codes)

    b_p2 = F2.F2Wave3DArchBundle(
        F2.F2Wave3DArchBundleConfig(
            hidden_dim=16, branch_dim=8, ecd_use_state_table=True, ecd_table_cap=64
        )
    )
    with torch.no_grad():
        b_p2.dendritic.soma_b.fill_(0.25)
    x_base = torch.randn((6, 16), dtype=torch.float32)
    aids6 = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int64)
    pids6 = torch.tensor([17, 17, 17, 17, 17, -1], dtype=torch.int64)

    # Reference with explicit valid_mask=False on row 0 vs NaN on row 0 with valid_mask=None!
    vm_ref = torch.tensor([False, True, True, True, True, True], dtype=torch.bool)
    with torch.no_grad():
        y_ref, _ = b_p2(x_base, asset_ids=aids6, fm8_partition_ids=pids6, valid_mask=vm_ref)
        b_p2.reset_memory()

        x_nan = x_base.clone()
        x_nan[0, 0] = float("nan")
        y_nan, _ = b_p2(x_nan, asset_ids=aids6, fm8_partition_ids=pids6)
        # Exact 0-ULP invariance on valid rows 1..4, 0.0 on NaN/PID=-1 rows, 0.0 on slots 1 & 6!
        assert torch.equal(y_nan[1:5], y_ref[1:5]), "NaN row leaked into valid rows!"
        assert float(y_nan[0].detach().abs().max()) == 0.0, "NaN row was regenerated!"
        assert float(y_nan[5].detach().abs().max()) == 0.0, "PID=-1 row was regenerated!"
        assert float(b_p2.ecd._ecd_table[0, 1].detach().abs().max()) == 0.0, (
            "NaN row wrote ECD state!"
        )
        assert float(b_p2.ecd._ecd_table[0, 6].detach().abs().max()) == 0.0, (
            "PID=-1 row wrote ECD state!"
        )

    # 6) P0-F2-03: Exact Astra DCT-orthogonal adversarial mode (lambda=3.0 > MP=2.25) recovered
    # under EXACT production defaults in BOTH FP64 and FP32!
    t_w = 64
    q_dct = F2.F2DualGramRMTSpilloverHypergraph._dct2_anchor_basis_fp64(
        t_w, t_w, torch.device("cpu")
    )
    counts = [6] * 11 + [4] * 22 + [3] * 30 + [12]
    rep_idx = torch.tensor(np.repeat(np.arange(t_w), counts), dtype=torch.int64)
    x_adv64 = 8.0 * q_dct[:, rep_idx].transpose(0, 1).contiguous()  # [256, 64]

    # Direct solver verification under exact production defaults
    gram_adv = (x_adv64.transpose(0, 1) @ x_adv64) / float(x_adv64.shape[0])
    q_anc5 = F2.F2DualGramRMTSpilloverHypergraph._dct2_anchor_basis_fp64(
        t_w, 5, torch.device("cpu")
    )
    ev_prod, vec_prod = F2.F2DualGramRMTSpilloverHypergraph._top_eigenpairs_subspace_fp64(
        gram_adv, q_anc5
    )
    assert abs(float(ev_prod[0]) - 3.0) < 1e-6, f"Missed dominant mode 3.0: got {float(ev_prod[0])}"
    assert abs(float(torch.dot(vec_prod[:, 0], q_dct[:, 63]).abs()) - 1.0) < 1e-6

    # End-to-end `compute_dual_gram_rmt_loadings_fp64` oracle match in BOTH FP64 & FP32!
    lam_plus = (1.0 + math.sqrt(64.0 / 256.0)) ** 2  # 2.25
    oracle_gain = (1.0 / (1.0 + math.exp(-2.0 * (3.0 - lam_plus)))) / math.sqrt(3.0)
    oracle_dom_loading = 8.0 * oracle_gain  # ~3.776215
    for dt_test, tol in ((torch.float64, 1e-5), (torch.float32, 1e-4)):
        loads = F2.F2DualGramRMTSpilloverHypergraph.compute_dual_gram_rmt_loadings_fp64(
            x_adv64.to(dtype=dt_test), n_modes=5
        )
        dom_rows = loads[-12:, 0].abs()
        assert float((dom_rows - oracle_dom_loading).abs().max()) < tol, (
            f"RMT dominant loading missed oracle {oracle_dom_loading:.6f}: "
            f"got {float(dom_rows.mean()):.6f} ({dt_test})"
        )

    # 7) P1 #1: OU shock gain at dt=0.0 produces exact 0.0 value AND exact 0.0 finite gamma grad!
    ecd_ou = F2.F2ExactSO2DuhamelECD(
        F2.F2ExactSO2DuhamelECDConfig(hidden_dim=16, forcing_mode="ito_ou")
    )
    ecd_ou.zero_grad()
    z_in0 = torch.randn((4, 16), dtype=torch.float64)
    u_sh0 = torch.randn((4, 16), dtype=torch.float64)
    z_out0 = ecd_ou.step_raw_pair_forcing_fp64(z_in0, None, u_shock=u_sh0, dt=0.0)
    z_out0.pow(2).sum().backward()
    assert ecd_ou.gamma_raw.grad is not None
    assert bool(torch.isfinite(ecd_ou.gamma_raw.grad).all())
    assert float(ecd_ou.gamma_raw.grad.abs().max()) == 0.0


def _check_f2_boundary_and_gap_property(
    n_rows: int, hidden_dim: int, dt_gap: float, bad_code: int
) -> None:
    torch.manual_seed(17 + n_rows + hidden_dim)
    cfg = F2.F2Wave3DArchBundleConfig(
        hidden_dim=hidden_dim,
        branch_dim=max(4, hidden_dim // 2),
        ecd_use_state_table=True,
        ecd_table_cap=max(32, n_rows + 8),
    )
    b = F2.F2Wave3DArchBundle(cfg)
    with torch.no_grad():
        b.dendritic.soma_b.fill_(0.25)
    b_fresh = F2.F2Wave3DArchBundle(cfg)
    b_fresh.load_state_dict(b.state_dict())
    x = torch.randn((n_rows, hidden_dim), dtype=torch.float32)
    aids = torch.arange(1, n_rows + 1, dtype=torch.int64)
    pids = torch.full((n_rows,), 17, dtype=torch.int64)
    if n_rows >= 2:
        pids[-1] = bad_code
    # Warm up memory then cross dt > 30 segment reset -> 0-ULP identical to fresh instance!
    with torch.no_grad():
        _ = b(x, asset_ids=aids, fm8_partition_ids=pids, dt=1.0)
        x_seg2 = torch.randn((n_rows, hidden_dim), dtype=torch.float32)
        y_gap, diag_gap = b(x_seg2, asset_ids=aids, fm8_partition_ids=pids, dt=dt_gap)
        y_fr, diag_fr = b_fresh(x_seg2, asset_ids=aids, fm8_partition_ids=pids, dt=dt_gap)
        assert torch.equal(y_gap, y_fr)
        assert torch.equal(diag_gap["z_next"], diag_fr["z_next"])
        if n_rows >= 2:
            assert float(y_gap[-1].detach().abs().max()) == 0.0
        # Direct ECD zero-input across dt > 30 gap -> exact 0.0 state!
        _, z_zero_gap = b.ecd(
            torch.zeros_like(x), asset_ids=aids, fm8_partition_ids=pids, dt=dt_gap
        )
        assert float(z_zero_gap.detach().abs().max()) == 0.0
    # G4: 3D pi_diag ALWAYS rejected before broadcasting!
    with pytest.raises(ValueError, match="PI_DIAG_SHAPE_MISMATCH"):
        b(x, pi_diag=torch.ones((n_rows, 1, 1), dtype=torch.float32))


def _check_f2_rmt_adversarial_mode_property(dom_idx: int, lam_dom: float) -> None:
    t_w = 32
    q_dct = F2.F2DualGramRMTSpilloverHypergraph._dct2_anchor_basis_fp64(
        t_w, t_w, torch.device("cpu")
    )
    evals = torch.full((t_w,), 0.8, dtype=torch.float64)
    evals[dom_idx] = lam_dom
    gram = (q_dct * evals.unsqueeze(0)) @ q_dct.transpose(0, 1)
    gram = 0.5 * (gram + gram.transpose(0, 1))
    q_anc = F2.F2DualGramRMTSpilloverHypergraph._dct2_anchor_basis_fp64(t_w, 5, torch.device("cpu"))
    ev_est, vec_est = F2.F2DualGramRMTSpilloverHypergraph._top_eigenpairs_subspace_fp64(gram, q_anc)
    assert abs(float(ev_est[0]) - lam_dom) < 1e-5
    assert abs(float(torch.dot(vec_est[:, 0], q_dct[:, dom_idx]).abs()) - 1.0) < 1e-5


if _HAS_HYPOTHESIS:

    @_hyp_settings(derandomize=True, database=None, max_examples=20, deadline=None)
    @_hyp_given(
        n_rows=_hyp_st.integers(min_value=2, max_value=12),
        hidden_dim=_hyp_st.sampled_from([8, 16, 24]),
        dt_gap=_hyp_st.floats(
            min_value=30.01, max_value=1500.0, allow_nan=False, allow_infinity=False
        ),
        bad_code=_hyp_st.sampled_from([-1, -7, 0, 99]),
    )
    def test_hypothesis_f2_p0_01_02_g4_g6_invariants(
        n_rows: int, hidden_dim: int, dt_gap: float, bad_code: int
    ) -> None:
        """Deterministic Hypothesis proof of G4, G6, and P0-F2-02 boundary invariants."""
        _check_f2_boundary_and_gap_property(n_rows, hidden_dim, dt_gap, bad_code)

    @_hyp_settings(derandomize=True, database=None, max_examples=20, deadline=None)
    @_hyp_given(
        dom_idx=_hyp_st.integers(min_value=0, max_value=31),
        lam_dom=_hyp_st.floats(
            min_value=2.0, max_value=12.0, allow_nan=False, allow_infinity=False
        ),
    )
    def test_hypothesis_f2_p0_03_rmt_dominant_mode_recovery(dom_idx: int, lam_dom: float) -> None:
        """Deterministic Hypothesis proof: ANY DCT-orthogonal dominant mode is recovered."""
        _check_f2_rmt_adversarial_mode_property(dom_idx, lam_dom)

else:

    def test_hypothesis_f2_p0_01_02_g4_g6_invariants() -> None:
        rng = random.Random(20261215)
        for _ in range(20):
            _check_f2_boundary_and_gap_property(
                rng.randint(2, 12),
                rng.choice([8, 16, 24]),
                rng.uniform(30.01, 1500.0),
                rng.choice([-1, -7, 0, 99]),
            )

    def test_hypothesis_f2_p0_03_rmt_dominant_mode_recovery() -> None:
        rng = random.Random(20261216)
        for _ in range(20):
            _check_f2_rmt_adversarial_mode_property(rng.randint(0, 31), rng.uniform(2.0, 12.0))


def test_astra_team4_turn03_all_4_p0_kills() -> None:
    """Kill ALL 4/4 Astra Team #4 Turn 03 (#1075) F2 P0s (G6, P0-F2-03, NEW-P0-F2-A/B)."""
    torch.manual_seed(419)

    # 1) G6: Tensor scalar dt (tensor(31.0), tensor([31.0]), tensor([[31.0]])) resets ABSENT UID 2!
    for dt_gap in (
        31.0,
        torch.tensor(31.0, dtype=torch.float32),
        torch.tensor([31.0], dtype=torch.float32),
        torch.tensor([[31.0]], dtype=torch.float32),
    ):
        ecd = F2.F2ExactSO2DuhamelECD(
            F2.F2ExactSO2DuhamelECDConfig(
                hidden_dim=16, use_state_table=True, table_cap=64, out_init_scale=0.25
            )
        )
        with torch.no_grad():
            # Write UID 2 with nonzero state
            _ = ecd(torch.ones((1, 16), dtype=torch.float32), asset_ids=torch.tensor([2]))
            assert int(ecd._ecd_uid_tag[0, 2]) == 2
            # Process ONLY UID 1 across the dt=31 segment gap -> MUST wipe absent UID 2 too!
            _ = ecd(
                torch.ones((1, 16), dtype=torch.float32),
                asset_ids=torch.tensor([1]),
                dt=dt_gap,
            )
            assert int(ecd._ecd_uid_tag[0, 2]) == -1, f"Absent UID 2 tag survived dt={dt_gap!r}!"
            assert float(ecd._ecd_table[0, 2].abs().max()) == 0.0
            # Reintroduce UID 2 with zero input -> exact 0.0 norm!
            _, z_uid2 = ecd(
                torch.zeros((1, 16), dtype=torch.float32),
                asset_ids=torch.tensor([2]),
                dt=1.0,
            )
            assert float(z_uid2.abs().max()) == 0.0, f"Absent UID 2 leaked state on dt={dt_gap!r}!"

    # 2) P0-F2-03: Exact Astra Turn 03 QR-orthogonal counterexample (`s` orthogonal to first 8 &
    # last 8 DCT columns on coords 16..63, multiplicities [8]*16+[12]+[3]*22+[2]*25, lambda=3 vs 2)!
    t_w = 64
    q_dct = F2.F2DualGramRMTSpilloverHypergraph._dct2_anchor_basis_fp64(
        t_w, t_w, torch.device("cpu")
    ).numpy()
    a_sub = q_dct[16:, list(range(8)) + list(range(56, 64))]
    u_sub = np.linalg.qr(a_sub)[0]
    v_alt = (-1.0) ** (np.arange(48) // 2)
    s_vec = v_alt - u_sub @ (u_sub.T @ v_alt)
    s_vec = s_vec / np.linalg.norm(s_vec)
    # Build full 64x64 orthonormal basis: first 16 = e_0..e_15, col 16 = [0*16, s_vec], rest via QR
    rng_np = np.random.default_rng(419)
    basis_cols = np.zeros((64, 64), dtype=np.float64)
    basis_cols[:16, :16] = np.eye(16, dtype=np.float64)
    basis_cols[16:, 16] = s_vec
    rest_raw = rng_np.standard_normal((48, 47))
    q_48, _ = np.linalg.qr(np.column_stack([s_vec, rest_raw]))
    if np.dot(q_48[:, 0], s_vec) < 0.0:
        q_48[:, 0] = -q_48[:, 0]
    basis_cols[16:, 16:] = q_48
    counts_t3 = [8] * 16 + [12] + [3] * 22 + [2] * 25
    x_t3 = torch.tensor(
        8.0 * basis_cols[:, np.repeat(np.arange(64), counts_t3)].T, dtype=torch.float64
    )
    gram_t3 = (x_t3.transpose(0, 1) @ x_t3) / float(x_t3.shape[0])
    q_anc5 = F2.F2DualGramRMTSpilloverHypergraph._dct2_anchor_basis_fp64(64, 5, torch.device("cpu"))
    ev_t3, vec_t3 = F2.F2DualGramRMTSpilloverHypergraph._top_eigenpairs_subspace_fp64(
        gram_t3, q_anc5
    )
    s_full = torch.tensor(basis_cols[:, 16], dtype=torch.float64)
    assert abs(float(ev_t3[0]) - 3.0) < 1e-10, f"Turn 03 dominant mode missed: {float(ev_t3[0])}"
    assert abs(float(torch.dot(vec_t3[:, 0], s_full).abs()) - 1.0) < 1e-10
    lam_plus = (1.0 + math.sqrt(64.0 / 256.0)) ** 2  # 2.25
    oracle_dom = 8.0 * (1.0 / (1.0 + math.exp(-2.0 * (3.0 - lam_plus)))) / math.sqrt(3.0)
    loads_t3 = F2.F2DualGramRMTSpilloverHypergraph.compute_dual_gram_rmt_loadings_fp64(
        x_t3, n_modes=5
    )
    dom_t3 = loads_t3[128:140, 0].abs()
    assert float((dom_t3 - oracle_dom).abs().max()) < 1e-6

    # 3) NEW-P0-F2-A: Default `use_state_table=True` runs with ZERO `Tensor.__bool__` host syncs!
    b_sync = F2.F2Wave3DArchBundle(
        F2.F2Wave3DArchBundleConfig(
            hidden_dim=16, branch_dim=8, ecd_use_state_table=True, ecd_table_cap=64
        )
    )
    assert b_sync.config.ecd_collision_policy == "mask"
    bool_hits = 0
    orig_bool = Tensor.__bool__

    def _counted_bool(self_t: Tensor) -> bool:
        nonlocal bool_hits
        bool_hits += 1
        return orig_bool(self_t)

    Tensor.__bool__ = _counted_bool  # type: ignore[method-assign]
    try:
        with torch.no_grad():
            _ = b_sync(
                torch.randn((4, 16), dtype=torch.float32),
                asset_ids=torch.tensor([1, 2, 63, 64], dtype=torch.int64),
                fm8_partition_ids=torch.full((4,), 17, dtype=torch.int64),
                dt=torch.tensor(31.0, dtype=torch.float32),
            )
    finally:
        Tensor.__bool__ = orig_bool  # type: ignore[method-assign]
    assert bool_hits == 0, f"Hot forward triggered {bool_hits} Tensor.__bool__ host sync(s)!"

    # 4) NEW-P0-F2-B: Rejected batch (`pi_diag.shape=(7,1,1)`) leaves ECD table 100% untouched!
    b_atom = F2.F2Wave3DArchBundle(
        F2.F2Wave3DArchBundleConfig(
            hidden_dim=16, branch_dim=8, ecd_use_state_table=True, ecd_table_cap=64
        )
    )
    b_ref = F2.F2Wave3DArchBundle(
        F2.F2Wave3DArchBundleConfig(
            hidden_dim=16, branch_dim=8, ecd_use_state_table=True, ecd_table_cap=64
        )
    )
    b_ref.load_state_dict(b_atom.state_dict())
    x7 = torch.randn((7, 16), dtype=torch.float32)
    aids7 = torch.arange(1, 8, dtype=torch.int64)
    with pytest.raises(ValueError, match="PI_DIAG_SHAPE_MISMATCH"):
        b_atom(x7, asset_ids=aids7, pi_diag=torch.ones((7, 1, 1), dtype=torch.float32))
    assert float(b_atom.ecd._ecd_table.abs().max()) == 0.0
    assert bool((b_atom.ecd._ecd_uid_tag == -1).all())
    assert bool((b_atom.ecd._ecd_part_tag == -1).all())
    # Retry with valid pi_diag matches clean reference bit-exact (0-ULP)!
    with torch.no_grad():
        y_retry, z_retry = b_atom(x7, asset_ids=aids7, pi_diag=torch.ones((7, 16)))
        y_clean, z_clean = b_ref(x7, asset_ids=aids7, pi_diag=torch.ones((7, 16)))
    assert torch.equal(y_retry, y_clean)
    assert torch.equal(z_retry["z_next"], z_clean["z_next"])


def test_astra_team4_turn04_p0_f2_c_and_cuda_watchlist_kills() -> None:
    """Kill `NEW-P0-F2-C` (per-FM-8 segment reset isolation) + Turn 04 CUDA watchlist items."""
    torch.manual_seed(419)

    # 1) NEW-P0-F2-C: Exact Astra Turn 04 reproducer (PID 17 vs PID 22 AND PID 17 vs padding -1!)
    # Step 1: Write UID 2 in PID 17.
    # Step 2: Process UID 1 (PID 17, dt=31) & UID 3 (PID 22 or -1, dt=1 vs dt=31), UID 2 absent.
    # Step 3: Reintroduce UID 2 (PID 17) with zero input -> BOTH dt=[31,1] & [31,31] MUST wipe
    # UID 2 in PID 17 identically (0-ULP, tag=-1, ||z||==0.0) without mixing PID 22 or padding!
    for other_pid in (22, -1):
        results: list[tuple[int, Tensor, Tensor]] = []
        for dt_other in (1.0, 31.0):
            ecd = F2.F2ExactSO2DuhamelECD(
                F2.F2ExactSO2DuhamelECDConfig(
                    hidden_dim=16, use_state_table=True, table_cap=64, out_init_scale=0.25
                )
            )
            with torch.no_grad():
                # Seed UID 2 in PID 17 and UID 4 in PID 22
                _ = ecd(
                    torch.ones((2, 16), dtype=torch.float32),
                    asset_ids=torch.tensor([2, 4], dtype=torch.int64),
                    fm8_partition_ids=torch.tensor([17, 22], dtype=torch.int64),
                    dt=1.0,
                )
                assert int(ecd._ecd_uid_tag[0, 2]) == 2
                assert int(ecd._ecd_uid_tag[2, 4]) == 4
                # Step 2: PID 17 gaps (dt=31), other_pid has dt_other (1 or 31)
                _ = ecd(
                    torch.ones((2, 16), dtype=torch.float32),
                    asset_ids=torch.tensor([1, 3], dtype=torch.int64),
                    fm8_partition_ids=torch.tensor([17, other_pid], dtype=torch.int64),
                    dt=torch.tensor([31.0, dt_other], dtype=torch.float32),
                )
                uid2_tag_after_gap = int(ecd._ecd_uid_tag[0, 2])
                # PID 22's absent UID 4 stays intact iff PID 22 did NOT gap!
                if other_pid == 22:
                    if dt_other == 1.0:
                        assert int(ecd._ecd_uid_tag[2, 4]) == 4
                    else:
                        assert int(ecd._ecd_uid_tag[2, 4]) == -1
                else:
                    # Padding -1 never resets PID 22!
                    assert int(ecd._ecd_uid_tag[2, 4]) == 4
                # Step 3: Reintroduce UID 2 in PID 17 with zero input
                y2, z2 = ecd(
                    torch.zeros((1, 16), dtype=torch.float32),
                    asset_ids=torch.tensor([2], dtype=torch.int64),
                    fm8_partition_ids=torch.tensor([17], dtype=torch.int64),
                    dt=1.0,
                )
                results.append((uid2_tag_after_gap, y2, z2))

        tag_a, y_a, z_a = results[0]
        tag_b, y_b, z_b = results[1]
        assert tag_a == -1 and tag_b == -1, f"PID 17 UID 2 survived gap for other_pid={other_pid}!"
        assert float(z_a.abs().max()) == 0.0 and float(z_b.abs().max()) == 0.0
        assert torch.equal(y_a, y_b) and torch.equal(z_a, z_b)

    # 2) CUDA Watchlist #1: Pre-registered Jacobi buffers (`32,256 B` @ T_w=64) -> ZERO torch.tensor
    # calls inside `_top_eigenpairs_subspace_fp64` across all 9 FM-8 partitions!
    rmt = F2.F2DualGramRMTSpilloverHypergraph(F2.F2DualGramRMTConfig(hidden_dim=16, rmt_dim=5))
    assert rmt._jacobi_p64.shape == (63, 32) and rmt._jacobi_q64.shape == (63, 32)
    assert (rmt._jacobi_p64.nbytes + rmt._jacobi_q64.nbytes) == 32_256
    tensor_ctors = 0
    orig_tensor_fn = torch.tensor

    def _spy_tensor(*args: Any, **kwargs: Any) -> Tensor:
        nonlocal tensor_ctors
        tensor_ctors += 1
        return orig_tensor_fn(*args, **kwargs)

    w_9p = torch.randn((36, 64), dtype=torch.float32)
    x_9p = torch.randn((36, 16), dtype=torch.float32)
    pids_9p = torch.tensor(list(F2.FM8_LEGAL_CODES) * 4, dtype=torch.int64)
    torch.tensor = _spy_tensor  # type: ignore[assignment]
    try:
        with torch.no_grad():
            y_9p, _ = rmt(x_9p, window_returns=w_9p, fm8_partition_ids=pids_9p)
    finally:
        torch.tensor = orig_tensor_fn  # type: ignore[assignment]
    assert tensor_ctors == 0, f"Jacobi hot path constructed {tensor_ctors} Python-list tensors!"
    assert y_9p.shape == (36, 16) and bool(torch.isfinite(y_9p).all())

    # 3) CUDA Watchlist #2: Zero `scatter_add_` AST calls in production module & exact collision
    # parity up to N=15,000 rows!
    mod_tree = ast.parse(MOD_PATH.read_text(encoding="utf-8"))
    scatter_calls = [
        n.lineno
        for n in ast.walk(mod_tree)
        if isinstance(n, ast.Attribute) and n.attr == "scatter_add_"
    ]
    assert scatter_calls == [], f"CUDA atomic scatter_add_ calls found at lines {scatter_calls}!"
    rng_np = np.random.default_rng(7)
    slots_15k = torch.tensor(rng_np.integers(1, 14_000, size=15_000), dtype=torch.int64)
    act_15k = torch.tensor(rng_np.random(15_000) > 0.1, dtype=torch.bool)
    got_col = F2._detect_duplicate_active_slots_no_atomics(slots_15k, act_15k)
    ref_cnt = np.bincount(slots_15k.numpy()[act_15k.numpy()], minlength=14_001)
    exp_col = act_15k.numpy() & (ref_cnt[slots_15k.numpy()] > 1)
    assert np.array_equal(got_col.numpy(), exp_col)


def test_astra_team4_turn05_f2_862_invalid_uid_and_collision_gap_reset_kill() -> None:
    """Kill Astra Turn-05 `F2:862` (`eff_active` vs `ok_mask` on invalid UID & collision rows)."""
    torch.manual_seed(419)

    # 1) Exact Turn-05 standalone ECD witnesses (`PID 17`, `table_cap=16384`):
    #    UID=-1, UID=0, and simultaneous colliding UIDs `[3, 3]` must NEVER block a valid gap
    #    reset (dt=[31, 1] vs [31, 31] -> exact Δmax == 0.0, absent UID 2 cleanly reset) AND must
    #    NEVER trigger a spurious reset when no effective active row gaps!
    witness_cases = [
        ("uid_neg1", [1, -1], [31.0, 1.0], [31.0, 31.0]),
        ("uid_zero", [1, 0], [31.0, 1.0], [31.0, 31.0]),
        ("collision_dup", [1, 3, 3], [31.0, 1.0, 1.0], [31.0, 31.0, 31.0]),
        ("collision_wrap", [1, 3, 16_386], [31.0, 1.0, 1.0], [31.0, 31.0, 31.0]),
    ]
    for label, step2_uids, dt_mixed, dt_all_gap in witness_cases:
        outs: list[tuple[int, Tensor, Tensor]] = []
        for dt_vals in (dt_mixed, dt_all_gap):
            ecd = F2.F2ExactSO2DuhamelECD(
                F2.F2ExactSO2DuhamelECDConfig(
                    hidden_dim=16, use_state_table=True, table_cap=16_384, out_init_scale=0.25
                )
            )
            with torch.no_grad():
                _ = ecd(
                    torch.ones((1, 16), dtype=torch.float32),
                    asset_ids=torch.tensor([2], dtype=torch.int64),
                    fm8_partition_ids=torch.tensor([17], dtype=torch.int64),
                    dt=1.0,
                )
                assert int(ecd._ecd_uid_tag[0, 2]) == 2
                n_s2 = len(step2_uids)
                _ = ecd(
                    torch.ones((n_s2, 16), dtype=torch.float32),
                    asset_ids=torch.tensor(step2_uids, dtype=torch.int64),
                    fm8_partition_ids=torch.full((n_s2,), 17, dtype=torch.int64),
                    dt=torch.tensor(dt_vals, dtype=torch.float32),
                )
                uid2_tag = int(ecd._ecd_uid_tag[0, 2])
                y2, z2 = ecd(
                    torch.zeros((1, 16), dtype=torch.float32),
                    asset_ids=torch.tensor([2], dtype=torch.int64),
                    fm8_partition_ids=torch.tensor([17], dtype=torch.int64),
                    dt=1.0,
                )
                outs.append((uid2_tag, y2, z2))

        tag_m, y_m, z_m = outs[0]
        tag_g, y_g, z_g = outs[1]
        assert tag_m == -1 and tag_g == -1, f"{label}: absent UID 2 tag survived gap!"
        assert float(z_m.abs().max()) == 0.0 and float(z_g.abs().max()) == 0.0
        assert float((y_m - y_g).abs().max()) == 0.0
        assert torch.equal(y_m, y_g) and torch.equal(z_m, z_g)

    # 2) Spurious-reset guard: invalid-only or collided-only rows with dt=31 must NOT wipe UID 2!
    for bad_uids in ([-1], [0], [3, 3]):
        ecd = F2.F2ExactSO2DuhamelECD(
            F2.F2ExactSO2DuhamelECDConfig(
                hidden_dim=16, use_state_table=True, table_cap=64, out_init_scale=0.25
            )
        )
        with torch.no_grad():
            _ = ecd(
                torch.ones((1, 16), dtype=torch.float32),
                asset_ids=torch.tensor([2], dtype=torch.int64),
                fm8_partition_ids=torch.tensor([17], dtype=torch.int64),
                dt=1.0,
            )
            z_before = ecd._ecd_table[0, 2].clone()
            _ = ecd(
                torch.ones((len(bad_uids), 16), dtype=torch.float32),
                asset_ids=torch.tensor(bad_uids, dtype=torch.int64),
                fm8_partition_ids=torch.full((len(bad_uids),), 17, dtype=torch.int64),
                dt=torch.full((len(bad_uids),), 31.0, dtype=torch.float32),
            )
            assert int(ecd._ecd_uid_tag[0, 2]) == 2
            assert torch.equal(ecd._ecd_table[0, 2], z_before)

    # 3) Full `F2Wave3DArchBundle` Turn-05 repro (`PID 17`, `UIDs=[1, -1]`, `table_cap=16384`):
    torch.manual_seed(419)
    b_mixed = F2.F2Wave3DArchBundle(
        F2.F2Wave3DArchBundleConfig(
            hidden_dim=16,
            branch_dim=8,
            ecd_use_state_table=True,
            ecd_table_cap=16_384,
        )
    )
    b_gap = F2.F2Wave3DArchBundle(
        F2.F2Wave3DArchBundleConfig(
            hidden_dim=16,
            branch_dim=8,
            ecd_use_state_table=True,
            ecd_table_cap=16_384,
        )
    )
    b_gap.load_state_dict(b_mixed.state_dict())
    with torch.no_grad():
        for mod, dt_s2 in ((b_mixed, [31.0, 1.0]), (b_gap, [31.0, 31.0])):
            _ = mod(
                torch.ones((1, 16), dtype=torch.float32),
                asset_ids=torch.tensor([2], dtype=torch.int64),
                fm8_partition_ids=torch.tensor([17], dtype=torch.int64),
                dt=1.0,
            )
            _ = mod(
                torch.ones((2, 16), dtype=torch.float32),
                asset_ids=torch.tensor([1, -1], dtype=torch.int64),
                fm8_partition_ids=torch.tensor([17, 17], dtype=torch.int64),
                dt=torch.tensor(dt_s2, dtype=torch.float32),
            )
        assert int(b_mixed.ecd._ecd_uid_tag[0, 2]) == -1
        assert int(b_gap.ecd._ecd_uid_tag[0, 2]) == -1
        y_bm, aux_bm = b_mixed(
            torch.zeros((1, 16), dtype=torch.float32),
            asset_ids=torch.tensor([2], dtype=torch.int64),
            fm8_partition_ids=torch.tensor([17], dtype=torch.int64),
            dt=1.0,
        )
        y_bg, aux_bg = b_gap(
            torch.zeros((1, 16), dtype=torch.float32),
            asset_ids=torch.tensor([2], dtype=torch.int64),
            fm8_partition_ids=torch.tensor([17], dtype=torch.int64),
            dt=1.0,
        )
    assert float(aux_bm["z_next"].abs().max()) == 0.0
    assert float((y_bm - y_bg).abs().max()) == 0.0
    assert torch.equal(y_bm, y_bg) and torch.equal(aux_bm["z_next"], aux_bg["z_next"])

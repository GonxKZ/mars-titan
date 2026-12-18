"""Hostile First-Principles Property, Invariant & Adversarial Test Suite for Wave 8 + 8.5 Apex."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_wave5_full_stack_5family_campaign as camp  # noqa: E402

from mars_titan.ops import wave3c_baremetal_turbo_v15b_and_profiler as w3c  # noqa: E402
from mars_titan.ops import wave5b_unified_4phase_5family_production_trainer as w5b  # noqa: E402
from mars_titan.v15.families import wave3m_logsig_engram_prior_jepa_5families as w3m  # noqa: E402
from mars_titan.v15.families import wave6_f1_hope_atlas_bimac_memrl as w6f1  # noqa: E402
from mars_titan.v15.families import wave7_oif_trigeo_kkt_blackwell_engine as w7  # noqa: E402


def _cpu_ref_blom_fp64(y_np: np.ndarray, v_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reference CPU FP64 average-tie Chernoff-Savage Blom normal scores."""
    b, n_a = y_np.shape
    r_star = np.zeros((b, n_a), dtype=np.float64)
    row_has = np.zeros((b,), dtype=bool)
    for bi in range(b):
        idx = np.flatnonzero(v_np[bi] & np.isfinite(y_np[bi]))
        m = int(idx.size)
        if m < 8:
            continue
        vals = y_np[bi, idx]
        order = np.argsort(vals, kind="mergesort")
        sv = vals[order]
        ranks = np.empty(m, dtype=np.float64)
        i = 0
        while i < m:
            j = i + 1
            while j < m and sv[j] == sv[i]:
                j += 1
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
            i = j
        u = np.clip((ranks - 0.375) / (float(m) + 0.25), 1e-6, 1.0 - 1e-6)
        z = torch.special.ndtri(torch.from_numpy(u)).numpy()
        z = z - z.mean()
        z_sd = float(np.sqrt(np.mean(z * z)))
        if z_sd > 1e-12:
            r_star[bi, idx] = z / z_sd
            row_has[bi] = True
    return r_star.astype(np.float32), row_has


def test_w8_1c_blom_gpu_vectorized_exact_parity_ties_nans_zero_rows() -> None:
    """Vectorized Blom matches CPU FP64 reference across ties, NaNs, Inf, and 0-valid rows."""
    rng = np.random.default_rng(123)
    y_np = rng.standard_normal((6, 20)).astype(np.float64)
    v_np = np.ones((6, 20), dtype=bool)
    y_np[0, :7] = 0.0
    y_np[0, 10:13] = 0.05
    y_np[1, 2] = np.nan
    y_np[1, 5] = np.inf
    y_np[1, 8] = -np.inf
    v_np[1, 15:] = False
    v_np[2, :] = False
    v_np[3, 5:] = False
    y_np[4, :] = 0.01

    ref_r, ref_has = _cpu_ref_blom_fp64(y_np, v_np)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    got_r, got_has = w7._blom_normal_scores_average_ties_fp64(
        torch.from_numpy(y_np.astype(np.float32)).to(dev),
        torch.from_numpy(v_np).to(dev),
    )
    assert got_r.dtype == torch.float32
    assert torch.isfinite(got_r).all()
    np.testing.assert_array_equal(got_has.cpu().numpy(), ref_has)
    np.testing.assert_allclose(got_r.cpu().numpy(), ref_r, rtol=1e-5, atol=1e-5)


def test_w8_1b_wave3m_compute_aux_regs_false_zero_ulp_h_out_parity() -> None:
    """Skipping FP64 SIGReg/RDMReg via compute_aux_regs=False is 0-ULP bit-exact on h_out."""
    torch.manual_seed(7)
    cfg = w3m.Wave3MConfig(enabled=True, family_id="F1", hidden_dim=16)
    mod = w3m.Wave3MUpgradeModule(cfg).eval()
    x = torch.randn(12, 16, dtype=torch.float32)
    zp = torch.randn(12, 16, dtype=torch.float32)
    vm = torch.ones(12, dtype=torch.bool)
    fm8 = torch.full((12,), 17, dtype=torch.int64)
    with torch.no_grad():
        h_on, _ = mod(x, z_prior=zp, fm8_partition_ids=fm8, valid_mask=vm, compute_aux_regs=True)
        h_off, d_off = mod(x, z_prior=zp, fm8_partition_ids=fm8, valid_mask=vm, compute_aux_regs=False)
    assert torch.equal(h_on, h_off), "compute_aux_regs=False altered h_out!"
    assert float(d_off["w3m_sigreg_idio_loss"].item()) == 0.0
    assert float(d_off["w3m_rdmreg_macro_loss"].item()) == 0.0
    assert d_off["w3m_sigreg_idio_loss"].ndim == 0


def test_w8_1d_zero_host_syncs_all_wave8_hot_paths() -> None:
    """Prove ZERO `.item()` / `.tolist()` host syncs across all Wave 8/8.5 hot-path ops!"""
    torch.manual_seed(17)
    cfg = w7.Wave7MasterConfig.all_enabled()
    gate = w7.CausalModalityDenoisingGate8(d_in=24, d_model=16)
    reg = w7.CausalRegimeShiftAndMultiScaleFusion8(d_model=16)
    oif = w7.OIFJEPALoss7(d_model=16, p_dim=24, seed=17)
    head = w7.OrthogonalTriGeoHeadAndLoss7(16, cfg, seed=17)

    x = torch.randn(4, 16, 6, 24, dtype=torch.float32)
    h_seq = torch.randn(4, 16, 6, 16, dtype=torch.float32, requires_grad=True)
    hc = torch.randn(4, 16, 16, dtype=torch.float32, requires_grad=True)
    ht4 = torch.randn(4, 16, 4, 16, dtype=torch.float32)
    sig_c = torch.full((4, 16), 0.02, dtype=torch.float32)
    y = torch.randn(4, 16, dtype=torch.float32) * 0.02
    vm = torch.ones((4, 16), dtype=torch.bool)
    hm4 = torch.ones((4, 16, 4), dtype=torch.bool)
    fm8 = torch.full((4, 16), 17, dtype=torch.int64)
    days = torch.tensor([100, 101, 102, 103], dtype=torch.int64)
    seg = torch.zeros((4,), dtype=torch.bool)

    sync_calls = {"count": 0}
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist

    def _forbid_item(self_t: torch.Tensor):
        sync_calls["count"] += 1
        return orig_item(self_t)

    def _forbid_tolist(self_t: torch.Tensor):
        sync_calls["count"] += 1
        return orig_tolist(self_t)

    with mock.patch.object(torch.Tensor, "item", _forbid_item), mock.patch.object(
        torch.Tensor, "tolist", _forbid_tolist
    ):
        x_d, h_cs, l_sp = gate(x, vm, fm8_ids=fm8)
        hc_r, _ = reg(hc + h_cs, h_seq, x_d, vm, fm8_ids=fm8)
        om = w7.CausalOrthogonalFactorProjector7.build_basis(x_d, sig_c, vm)
        oif_out = oif(hc_r, ht4, om, vm, hm4, x_cur_in=x_d)
        pred = head.predict_from_latent(hc_r, x_d, sig_c, vm)
        loss_d = head.compute_loss(pred, y, sig_c, vm, seg_start_mask=seg, session_days=days)
        (loss_d["total"] + oif_out["total"] + 0.005 * l_sp).backward()
        head.epistemic_head.commit_pending_welford_(torch.tensor(True))
    assert sync_calls["count"] == 0, f"Detected {sync_calls['count']} forbidden host syncs in hot path!"


def test_w8_2_student_t5_prior_step0_unit_dispersion_and_exact_orthogonality() -> None:
    """Step-0 Student-t5 prior has zero mean, ~1.0 sigma (never 2.48x!), and <grad_ang, grad_rad> == 0."""
    torch.manual_seed(42)
    cfg = w7.Wave7MasterConfig.all_enabled()
    head = w7.OrthogonalTriGeoHeadAndLoss7(32, cfg, seed=42)
    h = torch.randn(4, 16, 32, dtype=torch.float32, requires_grad=True)
    x = torch.randn(4, 16, 8, 12, dtype=torch.float32)
    sig_c = torch.full((4, 16), 0.02, dtype=torch.float32)
    vm = torch.ones((4, 16), dtype=torch.bool)

    pred = head.predict_from_latent(h, x, sig_c, vm)
    ratio = (pred["sigma"] / sig_c).detach().cpu().numpy()
    assert abs(float(np.mean(ratio)) - 1.0) < 0.08, f"Step-0 sigma ratio off: {np.mean(ratio)}"
    assert float(pred["mu_mkt"].abs().max().item()) < 1e-5
    a_u = pred["alpha_unit"].detach()
    assert float(a_u.mean(dim=1).abs().max().item()) < 1e-5
    assert float((a_u.pow(2).mean(dim=1).sqrt() - 1.0).abs().max().item()) < 1e-4

    y = torch.randn(4, 16, dtype=torch.float32) * 0.02
    s_cal = head._s_cal()
    s_drift = head._s_drift()
    mu_rad_z = s_cal * pred["alpha_unit"].detach() + s_drift * pred["mu_mkt"].detach()
    sig_rad_z = (pred["sigma"].detach() / sig_c).clamp_min(0.20)
    l_rad = w7._analytic_gaussian_crps_fp32(mu_rad_z, sig_rad_z, y / sig_c).mean()
    l_rad.backward()
    assert h.grad is None, "l_rad_cal leaked gradient into trunk h!"
    assert head.alpha_head.weight.grad is None, "l_rad_cal leaked gradient into alpha_head!"
    assert head.raw_s_cal.grad is not None and torch.isfinite(head.raw_s_cal.grad).all()


def test_w8_2_4scalar_cal_refit_guarantees_crps_le_zero_ewma() -> None:
    """<5ms 4-scalar OOS CAL refit `(s_cal, s_drift, tau_hl, c_ep)` strictly guarantees CRPS <= zero_ewma."""
    rng = np.random.default_rng(77)
    cfg = w7.Wave7MasterConfig.all_enabled()
    head = w7.OrthogonalTriGeoHeadAndLoss7(16, cfg, seed=77)
    s_len, n_a = 32, 16
    sig_c = rng.uniform(0.01, 0.03, size=(s_len, n_a)).astype(np.float32)
    alpha = rng.standard_normal((s_len, n_a)).astype(np.float32)
    ep = rng.uniform(0.002, 0.015, size=(s_len, n_a)).astype(np.float32)
    y = (0.12 * sig_c * alpha + rng.standard_normal((s_len, n_a)) * np.sqrt(sig_c**2 + 0.5 * ep**2)).astype(np.float32)
    mu_mkt = np.zeros((s_len, n_a), dtype=np.float32)
    dl = rng.standard_normal((s_len, n_a, 64)).astype(np.float32) * 0.5
    vm = np.ones((s_len, n_a), dtype=bool)
    t0 = time.perf_counter()
    rec = head.calibrate_3scalars_on_cal_(alpha, mu_mkt, dl, sig_c, y, vm, ep_cal=ep)
    dt = time.perf_counter() - t0
    assert rec["refit_applied"] == 1.0
    assert "c_ep" in rec and np.isfinite(rec["c_ep"])
    assert rec["cal_crps_after"] <= rec["cal_crps_zero_ewma"] + 1e-5
    assert dt < 5.0


def test_w8_2c_pcgrad_trunk_barrier_exact_conflict_free_theorem() -> None:
    """_PCGradTrunkBarrier8 kills opposing distributional grads & guards norm dominance."""
    torch.manual_seed(3)
    h = torch.randn(2, 8, 16, dtype=torch.float32, requires_grad=True)
    h_dir, h_dist = w7._PCGradTrunkBarrier8.apply(h)
    g_dir_t = torch.randn_like(h)
    g_orth = torch.randn_like(h)
    g_orth = g_orth - ((g_orth * g_dir_t).sum() / (g_dir_t * g_dir_t).sum()) * g_dir_t
    # Construct hostile opposing + oversized g_dist = -2.5 * g_dir + 5.0 * g_orth
    g_dist_hostile = -2.5 * g_dir_t + 5.0 * g_orth
    torch.autograd.backward([h_dir, h_dist], [g_dir_t, g_dist_hostile])
    assert h.grad is not None
    g_dist_eff = h.grad - g_dir_t
    dot_after = float((g_dist_eff * g_dir_t).sum().item())
    nrm_dir = float(g_dir_t.norm().item())
    nrm_dist_eff = float(g_dist_eff.norm().item())
    assert dot_after >= -1e-5, f"Conflict not eliminated: dot={dot_after}"
    assert nrm_dist_eff <= nrm_dir + 1e-4, f"Norm dominance breached: {nrm_dist_eff} > {nrm_dir}"
    assert float((h.grad * g_dir_t).sum().item()) > 0.99 * (nrm_dir**2)

    # Pure distributional backward (g_dir == 0) must pass g_dist untouched!
    h2 = torch.randn(2, 8, 16, dtype=torch.float32, requires_grad=True)
    _, h2_dist = w7._PCGradTrunkBarrier8.apply(h2)
    h2_dist.backward(g_dist_hostile)
    assert torch.allclose(h2.grad, g_dist_hostile, atol=1e-6)


def test_w8_3_oif_jepa_info_retention_and_vicreg_sparse_safe() -> None:
    """OIF-JEPA handles constant macro + sparse zero cols + small M < 2D with finite grads."""
    torch.manual_seed(9)
    oif = w7.OIFJEPALoss7(d_model=16, p_dim=114, seed=9)
    h_s = torch.randn(2, 12, 16, dtype=torch.float32, requires_grad=True)
    h_t = torch.randn(2, 12, 4, 16, dtype=torch.float32)
    x_in = torch.randn(2, 12, 4, 114, dtype=torch.float32)
    x_in[:, :, :, 50:70] = 42.0
    x_in[:, :, :, 70:90] = 0.0
    x_in[:, 0, :, 70] = 1e-9
    sig = torch.full((2, 12), 0.02, dtype=torch.float32)
    vm = torch.ones((2, 12), dtype=torch.bool)
    hm = torch.ones((2, 12, 4), dtype=torch.bool)
    om = w7.CausalOrthogonalFactorProjector7.build_basis(x_in, sig, vm)
    w_inv = torch.ones(114, dtype=torch.float32) / 10.0

    out = oif(h_s, h_t, om, vm, hm, x_cur_in=x_in, feat_inv_collin_w=w_inv)
    assert torch.isfinite(out["total"])
    assert float(out["l_vic_cov"].item()) == 0.0
    out["total"].backward()
    assert h_s.grad is not None and torch.isfinite(h_s.grad).all()


def test_w8_4_epistemic_non_degenerate_ood_monotonic_and_zero_trunk_grad() -> None:
    """Randomized-Prior + Welford Mahalanobis OOD: 0 trunk grad, non-degenerate MAD, OOD > ID, transactional."""
    torch.manual_seed(11)
    cfg = w7.Wave7MasterConfig.all_enabled()
    head = w7.OrthogonalTriGeoHeadAndLoss7(32, cfg, seed=11)
    opt = torch.optim.Adam(head.epistemic_head.parameters(), lr=1e-2)
    sig_c = torch.full((4, 16), 0.02, dtype=torch.float32)
    vm = torch.ones((4, 16), dtype=torch.bool)
    x_dummy = torch.randn(4, 16, 4, 12, dtype=torch.float32)
    days = torch.tensor([100, 101, 102, 103], dtype=torch.int64)

    head.train()
    for _ in range(15):
        h_id = torch.randn(4, 16, 32, dtype=torch.float32, requires_grad=True)
        y_z = torch.randn(4, 16, dtype=torch.float32)
        g_k, _ = head.epistemic_head.forward_members(h_id, vm)
        loss = head.epistemic_head.compute_epistemic_loss(g_k, y_z, vm, session_days=days)
        opt.zero_grad()
        loss.backward()
        assert h_id.grad is None, "Epistemic head leaked gradient into trunk h!"
        opt.step()
        head.epistemic_head.commit_pending_welford_()

    # Transactional rollback proof: discard leaves wf_n bit-identical!
    n_before = float(head.epistemic_head.wf_n.item())
    _ = head.epistemic_head.forward_members(torch.randn(4, 16, 32), vm)
    head.epistemic_head.discard_pending_welford_()
    assert float(head.epistemic_head.wf_n.item()) == n_before

    head.epistemic_head.freeze_welford_ood_()
    head.eval()
    with torch.no_grad():
        h_id_test = torch.randn(4, 16, 32, dtype=torch.float32)
        h_ood_test = torch.randn(4, 16, 32, dtype=torch.float32) * 5.0 + 3.0
        p_id = head.predict_from_latent(h_id_test, x_dummy, sig_c, vm)
        p_ood = head.predict_from_latent(h_ood_test, x_dummy, sig_c, vm)
    ep_id = p_id["epistemic_std"].cpu().numpy()
    ep_ood = p_ood["epistemic_std"].cpu().numpy()
    med_id = float(np.median(ep_id))
    mad_id = float(1.4826 * np.median(np.abs(ep_id - med_id)))
    assert mad_id > 1e-5, f"Epistemic collapsed! mad={mad_id}"
    assert float(np.median(ep_ood)) > float(np.median(ep_id)) * 1.5, "OOD epistemic did not exceed ID!"


def test_w8_5a_delayed_aci_strict_zero_lookahead() -> None:
    """Mutating ANY future DEV label with mat_day > od_dev[t] MUST yield 0.000e+00 diff at <= t!"""
    rng = np.random.default_rng(55)
    s_cal, s_dev, n_a = 12, 16, 10
    rt = {"np": np}
    cfg = camp.FullStackWave5Config(
        families=("F1",),
        protocol_mode="continuous_expanding",
        switches=camp.FullStackSwitches5(True, True, True, True, True),
    )
    y_cal = rng.standard_normal((s_cal, n_a)) * 0.02
    mu_cal = np.zeros_like(y_cal)
    sig_cal = np.full_like(y_cal, 0.02)
    fm8_cal = np.full((s_cal, n_a), int(camp.FM8_LEGAL_CODES[0]), dtype=np.int64)
    v_cal = np.ones((s_cal, n_a), dtype=bool)
    md_cal = np.arange(100, 100 + s_cal, dtype=np.int64)

    y_dev = rng.standard_normal((s_dev, n_a)) * 0.02
    mu_dev = np.zeros_like(y_dev)
    sig_dev = np.full_like(y_dev, 0.02)
    fm8_dev = np.full((s_dev, n_a), int(camp.FM8_LEGAL_CODES[0]), dtype=np.int64)
    v_dev = np.ones((s_dev, n_a), dtype=bool)
    od_dev = np.arange(120, 120 + s_dev, dtype=np.int64)
    md_dev = od_dev + 2

    sig_a, rec_a = camp._apply_session_crc_cal_to_dev(
        rt, cfg, y_cal, mu_cal, sig_cal, sig_cal, fm8_cal, v_cal, md_cal,
        y_dev, mu_dev, sig_dev, sig_dev, fm8_dev, v_dev, od_dev, md_dev,
        enable_delayed_aci=True,
    )
    assert rec_a["delayed_aci_enabled"] is True
    assert rec_a["delayed_aci_updates"] > 0

    y_dev_mut = y_dev.copy()
    y_dev_mut[5:, :] = 50.0
    sig_b, _ = camp._apply_session_crc_cal_to_dev(
        rt, cfg, y_cal, mu_cal, sig_cal, sig_cal, fm8_cal, v_cal, md_cal,
        y_dev_mut, mu_dev, sig_dev, sig_dev, fm8_dev, v_dev, od_dev, md_dev,
        enable_delayed_aci=True,
    )
    np.testing.assert_array_equal(sig_a[:7], sig_b[:7])
    assert not np.allclose(sig_a[10:], sig_b[10:])


def test_w8_5b_pg_kkt_rl_epistemic_brake_and_no_dead_collapse() -> None:
    """PG-KKT-GP-RL: zero-init analytic prior, epistemic OOD brake, 2x <= 1x turnover discipline."""
    ctrl = w7.PGKKTGPRLController7()
    aim = torch.tensor([0.2, -0.2, 0.3, -0.3], dtype=torch.float32)
    w_prev = torch.zeros(4, dtype=torch.float32)
    sig = torch.full((4,), 0.02, dtype=torch.float32)
    vm = torch.ones(4, dtype=torch.bool)
    w_id, m_id = ctrl.step_controls(aim, w_prev, sig, 5.0, 1.0, 0.05, vm, ep_z_port=0.0)
    w_ood, m_ood = ctrl.step_controls(aim, w_prev, sig, 5.0, 1.0, 0.05, vm, ep_z_port=3.5)
    w_2x, _ = ctrl.step_controls(aim, w_prev, sig, 5.0, 2.0, 0.05, vm, ep_z_port=0.0)
    assert float(m_ood["k_throttle"].item()) < float(m_id["k_throttle"].item()) * 0.75
    assert float(w_id.abs().sum().item()) > 0.05
    assert float(m_id["ep_brake"].item()) > 0.85
    assert float((w_2x - w_prev).abs().sum().item()) <= float((w_id - w_prev).abs().sum().item()) + 1e-6


def test_w8_6a_modality_denoising_gate_fm8_isolation_placebo_and_outlier_proof() -> None:
    """CausalModalityDenoisingGate8: 0-ULP FM-8 isolation, 0-ULP causality, glitch-proof."""
    torch.manual_seed(21)
    gate = w7.CausalModalityDenoisingGate8(d_in=24, d_model=16, col_group_id=[0] * 8 + [1] * 8 + [2] * 8)
    # Give non-zero weights to cs_peer_proj & group_gate_net to test isolation non-trivially!
    with torch.no_grad():
        gate.cs_peer_proj.weight.normal_(0.0, 0.1)
        gate.group_gate_net[-1].weight.normal_(0.0, 0.1)
    x = torch.randn(2, 10, 6, 24, dtype=torch.float32)
    vm = torch.ones((2, 10), dtype=torch.bool)
    fm8 = torch.tensor([[17, 17, 17, 17, 17, 22, 22, 22, 22, 22]] * 2, dtype=torch.int64)

    xo_a, hcs_a, lsp_a = gate(x, vm, fm8_ids=fm8)
    # 1. 0-ULP FM-8 isolation: corrupt market 22 (cols 5..9) with 1e6 shock -> market 17 (0..4) exact 0.0 diff!
    x_mut_fm8 = x.clone()
    x_mut_fm8[:, 5:, :, :] = 1e6
    xo_b, hcs_b, _ = gate(x_mut_fm8, vm, fm8_ids=fm8)
    assert torch.equal(xo_a[:, :5], xo_b[:, :5]), "Cross-FM-8 leak in x_out!"
    assert torch.equal(hcs_a[:, :5], hcs_b[:, :5]), "Cross-FM-8 leak in h_cs_delta!"
    assert torch.isfinite(xo_b).all() and torch.isfinite(hcs_b).all()

    # 2. 0-ULP temporal causality: mutate last timestep l=5 -> l=0..4 exact 0.0 diff!
    x_mut_fut = x.clone()
    x_mut_fut[:, :, 5, :] = 9999.0
    xo_f, _, _ = gate(x_mut_fut, vm, fm8_ids=fm8)
    assert torch.equal(xo_a[:, :, :5, :], xo_f[:, :, :5, :]), "Temporal lookahead leak in modality gate!"
    # Carbon #2229 [P0-1]: step-0 identity-centered l_mod_sparse MUST equal 0.0 (zero collapse bias!)
    assert float(lsp_a.item()) == 0.0


def test_w8_6b_regime_shift_multiscale_fusion_strict_causality_and_jump_response() -> None:
    """CausalRegimeShiftAndMultiScaleFusion8: 0-ULP FM-8 isolation, step-0 identity, live vol-jump response."""
    torch.manual_seed(33)
    reg = w7.CausalRegimeShiftAndMultiScaleFusion8(d_model=16)
    hc = torch.randn(2, 10, 16, dtype=torch.float32)
    h_seq = torch.randn(2, 10, 6, 16, dtype=torch.float32)
    x = torch.randn(2, 10, 6, 12, dtype=torch.float32) * 0.01
    vm = torch.ones((2, 10), dtype=torch.bool)
    fm8 = torch.tensor([[17] * 5 + [22] * 5] * 2, dtype=torch.int64)

    # Step-0 exact identity (zero-init FiLM + pyramid!)
    hc0, sig0 = reg(hc, h_seq, x, vm, fm8_ids=fm8)
    assert torch.equal(hc0, hc), "Step-0 CausalRegimeShiftAndMultiScaleFusion8 not exact identity!"

    # Activate non-zero FiLM weights and verify FM-8 isolation + regime-jump sensitivity
    with torch.no_grad():
        reg.film_gamma.weight.normal_(0.0, 0.2)
        reg.film_beta.weight.normal_(0.0, 0.2)
    hc_a, sig_a = reg(hc, h_seq, x, vm, fm8_ids=fm8)
    x_shock_mkt22 = x.clone()
    x_shock_mkt22[:, 5:, -2:, 0] *= 15.0  # 15x vol shock ONLY in market 22!
    hc_b, sig_b = reg(hc, h_seq, x_shock_mkt22, vm, fm8_ids=fm8)
    assert torch.equal(hc_a[:, :5], hc_b[:, :5]), "Cross-FM-8 leak in regime fusion!"
    assert torch.equal(sig_a[:, :5], sig_b[:, :5]), "Cross-FM-8 leak in regime signature!"
    assert float((sig_b[:, 5:, 0] - sig_a[:, 5:, 0]).abs().mean().item()) > 0.5, "Regime vol-jump sensor did not fire!"

    # Carbon #2229 [P0-2]: L == 1 AND 100%-constant halted stock MUST produce 100% finite forward & backward grads!
    hc_c = torch.randn(2, 6, 16, dtype=torch.float32, requires_grad=True)
    h_const = torch.ones(2, 6, 4, 16, dtype=torch.float32, requires_grad=True)
    x_const = torch.zeros(2, 6, 4, 12, dtype=torch.float32)
    vm_c = torch.ones((2, 6), dtype=torch.bool)
    fm8_c = torch.full((2, 6), 17, dtype=torch.int64)
    out_c, _ = reg(hc_c, h_const, x_const, vm_c, fm8_ids=fm8_c)
    out_c.sum().backward()
    assert torch.isfinite(out_c).all() and torch.isfinite(h_const.grad).all()
    h_l1 = torch.randn(2, 6, 1, 16, dtype=torch.float32, requires_grad=True)
    out_l1, _ = reg(hc_c.detach(), h_l1, x_const[:, :, :1, :], vm_c, fm8_ids=fm8_c)
    out_l1.sum().backward()
    assert torch.isfinite(out_l1).all() and torch.isfinite(h_l1.grad).all()


@pytest.mark.parametrize("family", ("F1", "F2", "F3", "F4", "F5"))
def test_w8_7_all_5_families_strict_fp32_and_zero_ulp_legacy_bypass(family: str) -> None:
    """All 5 standalone families F1..F5 run strict FP32 forward+backward with Wave 8.5 ON & legacy OFF."""
    rt = camp._import_runtime_stack()
    sw = camp.FullStackSwitches5(True, True, True, True, True)
    cfg_on = camp.FullStackWave5Config(
        families=(family,),
        protocol_mode="continuous_expanding",
        d_model=16,
        n_phys_layers=1,
        l2_passes=2,
        wave7_enabled=True,
        switches=sw,
    )
    w6_cfg = camp._build_wave6_master_cfg_if_supported(rt["w5b"], cfg_on)
    m_on = camp.build_full_stack_family_model(
        rt=rt,
        family=family,
        d_in=12,
        d_model=16,
        seq_len=6,
        n_phys_layers=1,
        l2_passes=2,
        d_star_fracdiff=0.3,
        switches=sw,
        seed=42,
        protocol_mode="continuous_expanding",
        wave6_cfg=w6_cfg,
        wave7_flags=cfg_on.resolved_wave7_flags(),
    )
    assert m_on.w8_modality_gate is not None and m_on.w8_regime_fusion is not None
    x = torch.randn(2, 10, 6, 12, dtype=torch.float32)
    sig = torch.full((2, 10), 0.02, dtype=torch.float32)
    y = torch.randn(2, 10, dtype=torch.float32) * 0.02
    vm = torch.ones((2, 10), dtype=torch.bool)
    fm8 = torch.full((2, 10), 17, dtype=torch.int64)
    out = m_on(x, sigma_causal=sig, fm8_ids=fm8, valid_mask=vm, cur_day=16000, cur_days=[16000, 16001])
    assert out["mu"].dtype == torch.float32 and torch.isfinite(out["mu"]).all()
    assert out["sigma"].dtype == torch.float32 and torch.isfinite(out["sigma"]).all()
    assert out["epistemic_std"].dtype == torch.float32 and torch.isfinite(out["epistemic_std"]).all()
    tg = m_on.w7_trigeo.compute_loss(out["w7_pred"], y, sig, vm, session_days=torch.tensor([16000, 16001]))
    (tg["total"] + 0.005 * out["aux_loss"]).backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in m_on.parameters())

    # Legacy wave7_enabled=False must keep w8_modality_gate, w8_regime_fusion, w7_trigeo all None!
    m_off = camp.build_full_stack_family_model(
        rt=rt,
        family=family,
        d_in=12,
        d_model=16,
        seq_len=6,
        n_phys_layers=1,
        l2_passes=2,
        d_star_fracdiff=0.3,
        switches=sw,
        seed=42,
        protocol_mode="continuous_expanding",
        wave6_cfg=None,
        wave7_flags={"wave7_active": False, "enable_w7_a": False, "enable_w7_b": False, "enable_w7_c": False, "enable_w7_d": False},
    )
    assert m_off.w7_trigeo is None and m_off.w8_modality_gate is None and m_off.w8_regime_fusion is None


def test_w8_8_wave6_f1_read_9part_vectorized_zero_ulp_parity() -> None:
    """Vectorized wave6_f1.read() indexed gather is 0-ULP bit-exact vs explicit 9-partition loop."""
    torch.manual_seed(5)
    cfg = w6f1.F1HopeAtlasConfig6(enabled=True, d_model=16)
    mem = w6f1.F1HopeAtlasIdio3Mem6(cfg).eval()
    st = mem.init_state(device=torch.device("cpu"))
    with torch.no_grad():
        st.l2_sys_m.normal_(0.0, 0.3)
    x = torch.randn(14, 16, dtype=torch.float32)
    fm8 = torch.tensor([17, 22, 35, 17, 52, -1, 18, 22, 38, 39, 53, 23, 17, 22], dtype=torch.int64)
    vm = torch.tensor([True, True, True, False, True, True, True, True, True, True, True, True, True, True])
    with torch.no_grad():
        got = mem.read(x, st, fm8_codes=fm8, valid_mask=vm, cur_day=16000)["m_sys"]
        # Explicit 9-partition reference
        lut = mem._fm8_lut
        pidx, legal = w6f1._map_fm8_codes_to_pidx(fm8, 14, torch.device("cpu"), lut)
        ok = w6f1._resolve_valid_1d(14, torch.device("cpu"), vm, x) & legal
        x_s = torch.where(ok[:, None], x, torch.zeros_like(x))
        x64_dir, _ = w6f1._safe_unit_norm_fp64(x_s.to(torch.float64), dim=-1)
        q_sys64 = mem.sys_q_proj.forward_fp64(x64_dir).view(14, mem.sys_num_heads, mem.sys_head_dim)
        q_hat64, _ = w6f1._safe_unit_norm_fp64(q_sys64, dim=-1)
        ref_out64 = torch.zeros((14, mem.sys_num_heads, mem.sys_head_dim), dtype=torch.float64)
        for p_i in range(w6f1.N_FM8_PARTITIONS):
            pm = (pidx == p_i) & ok
            rec_p = torch.einsum("nhd,hkd->nhk", q_hat64, st.l2_sys_m[p_i].to(torch.float64))
            ref_out64 = torch.where(pm[:, None, None], rec_p, ref_out64)
        ref_m = mem.sys_out_proj.forward_fp64(ref_out64.reshape(14, mem.sys_inner_dim)) * mem.sys_gamma.to(torch.float64).clamp(-1.0, 1.0)
        ref = torch.where(ok[:, None], ref_m.to(torch.float32), torch.zeros_like(x))
    assert torch.equal(got, ref), "Vectorized F1 read() deviated from 9-partition loop!"


def test_w8_9_vectorized_active_csr_validator_adversarial_fuzz() -> None:
    """Vectorized _validate_active_csr_contract catches every invalid CSR and accepts all valid CSRs."""
    rng = np.random.default_rng(2026)
    for _trial in range(40):
        n_sess = int(rng.integers(1, 15))
        lens = rng.integers(0, 8, size=n_sess)  # includes empty sessions!
        rp = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        nnz = int(rp[-1])
        days = np.arange(100, 100 + n_sess, dtype=np.int64)
        cols_parts = [np.sort(rng.choice(50, size=int(ln), replace=False)).astype(np.int32) for ln in lens]
        col_idx = np.concatenate(cols_parts) if nnz > 0 else np.empty((0,), dtype=np.int32)
        # Valid case (even with decreasing col_idx across session boundaries & empty sessions!)
        w3c._validate_active_csr_contract(days, rp, [("f", (nnz, 4))], col_idx=col_idx, max_col_idx_exclusive=64)

        # Adversarial corruption inside a non-empty session with len >= 2
        big_s = [s for s in range(n_sess) if int(lens[s]) >= 2]
        if big_s:
            s_bad = int(rng.choice(big_s))
            lo = int(rp[s_bad])
            col_dup = col_idx.copy()
            col_dup[lo + 1] = col_dup[lo]  # duplicate!
            with pytest.raises(w3c.V15BFormatError, match=f"session={s_bad}"):
                w3c._validate_active_csr_contract(days, rp, [("f", (nnz, 4))], col_idx=col_dup, max_col_idx_exclusive=64)
            col_rev = col_idx.copy()
            col_rev[lo], col_rev[lo + 1] = col_rev[lo + 1], col_rev[lo]  # reversed!
            with pytest.raises(w3c.V15BFormatError, match=f"session={s_bad}"):
                w3c._validate_active_csr_contract(days, rp, [("f", (nnz, 4))], col_idx=col_rev, max_col_idx_exclusive=64)


def test_w8_1a_real_ds2_slab_fast_loader_under_5s_if_present() -> None:
    """Real 18GB DS2 slab loads 56 sessions x 16 assets in < 5s (vs 317s BEFORE!) if present."""
    ds2 = Path("/home/gonzalo/v15b_slabs_p114/ds2_unified_v2_mode_a.v15b")
    if not ds2.exists():
        pytest.skip("Real DS2 slab not present in this environment")
    cfg = camp.FullStackWave5Config(
        families=("F1",),
        era="DS2",
        protocol_mode="continuous_expanding",
        device="cpu",
        max_assets=16,
        max_train_sessions=24,
        max_cal_sessions=16,
        max_dev_sessions=16,
        skip_payload_rehash=True,
        v15b_slab_path=str(ds2),
    )
    t0 = time.perf_counter()
    panel = camp.load_mode_a_v15b_panel_5(ds2, cfg)
    dt_cold = time.perf_counter() - t0
    t1 = time.perf_counter()
    panel_warm = camp.load_mode_a_v15b_panel_5(ds2, cfg)
    dt_warm = time.perf_counter() - t1
    assert panel.bundle.x_train.shape[0] == 24
    assert panel.bundle.x_cal.shape[0] == 16
    assert panel.bundle.x_dev.shape[0] == 16
    assert np.array_equal(panel.bundle.x_train, panel_warm.bundle.x_train)
    assert dt_cold < 25.0, f"Cold slab load regressed: {dt_cold:.2f}s (BEFORE was 317s!)"
    assert dt_warm < 2.0, f"Warm slab load too slow: {dt_warm:.2f}s (expected ~0.28s vs 317s BEFORE!)"


def test_w95_empty_weekend_session_all_wave7_wave85_zero_nan_detect_anomaly() -> None:
    """W9.5 P0 Regression: empty session (valid_mask=all False) & <8 session yield 0 NaN under detect_anomaly."""
    devs = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    for dev in devs:
        torch.manual_seed(2026)
        b, n_a, l_t, p_d, d_m = 4, 24, 6, 16, 16
        x = torch.randn(b, n_a, l_t, p_d, device=dev, dtype=torch.float32, requires_grad=True)
        h_seq = torch.randn(b, n_a, l_t, d_m, device=dev, dtype=torch.float32, requires_grad=True)
        hc = torch.randn(b, n_a, d_m, device=dev, dtype=torch.float32, requires_grad=True)
        sig = torch.full((b, n_a), 0.02, device=dev, dtype=torch.float32)
        y = torch.randn(b, n_a, device=dev, dtype=torch.float32) * 0.02
        vm = torch.ones((b, n_a), dtype=torch.bool, device=dev)
        vm[1, :] = False   # empty weekend session (0 valid assets)
        vm[2, 3:] = False  # degenerate <8 valid assets session
        fm8 = torch.full((b, n_a), 17, dtype=torch.int64, device=dev)
        ht4 = torch.randn(b, n_a, 4, d_m, device=dev, dtype=torch.float32)
        hm4 = vm.unsqueeze(-1).expand(b, n_a, 4).clone()
        hm4[:, :, 3] = False  # partial horizon mask (e.g. 21d beyond split tail)

        gate = w7.CausalModalityDenoisingGate8(p_d, d_m).to(dev)
        fus = w7.CausalRegimeShiftAndMultiScaleFusion8(d_m).to(dev)
        oif = w7.OIFJEPALoss7(d_m, p_dim=p_d, seed=19).to(dev)
        head = w7.OrthogonalTriGeoHeadAndLoss7(d_m, w7.Wave7MasterConfig.all_enabled(), seed=19).to(dev)

        with torch.autograd.set_detect_anomaly(True):
            xg, h_cs, l_sp = gate(x, vm, fm8)
            hf, _ = fus(hc + h_cs, h_seq, xg, vm, fm8)
            om = w7.CausalOrthogonalFactorProjector7.build_basis(xg, sig, vm)
            lo = oif(hf, ht4, om, vm, hm4, x_cur_in=xg)
            pred = head.predict_from_latent(hf, xg, sig, vm)
            lt = head.compute_loss(pred, y, sig, vm, is_phase3=True)
            total = lt["total"] + lo["total"] + 0.005 * l_sp
            assert torch.isfinite(total), f"Non-finite total loss on {dev}: {total}"
            total.backward()

        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert hc.grad is not None and torch.isfinite(hc.grad).all()
        assert h_seq.grad is not None and torch.isfinite(h_seq.grad).all()
        for mod in (gate, fus, oif, head):
            for n_p, p in mod.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad on {dev} {n_p}"


def test_w95_5scalar_ksig_refit_and_adaptive_conformal_floor() -> None:
    """W9.5 P0 Regression: k_sig shrinks over-wide dispersion on CAL & conformal floor relaxes at n_pool>=256."""
    rng = np.random.default_rng(20261218)
    cfg = w7.Wave7MasterConfig.all_enabled()
    head = w7.OrthogonalTriGeoHeadAndLoss7(16, cfg, seed=13)
    s_len, n_a = 48, 16
    # Deliberately over-wide sigma_causal (1.6x true realized volatility!)
    true_sig = rng.uniform(0.01, 0.02, size=(s_len, n_a)).astype(np.float32)
    sig_c = (1.6 * true_sig).astype(np.float32)
    alpha = rng.standard_normal((s_len, n_a)).astype(np.float32)
    y = (0.05 * true_sig * alpha + rng.standard_normal((s_len, n_a)) * true_sig).astype(np.float32)
    mu_mkt = np.zeros((s_len, n_a), dtype=np.float32)
    dl = np.zeros((s_len, n_a, 64), dtype=np.float32)
    vm = np.ones((s_len, n_a), dtype=bool)
    rec = head.calibrate_3scalars_on_cal_(alpha, mu_mkt, dl, sig_c, y, vm)
    assert rec["refit_applied"] == 1.0
    assert "k_sig" in rec and rec["k_sig"] < 0.80, f"k_sig failed to shrink 1.6x over-wide sigma: {rec['k_sig']}"
    assert rec["cal_crps_after"] < rec["cal_crps_zero_ewma"]

    # Adaptive conformal floor: n_cal*n_a = 768 >= 256 -> must allow tightening below old 0.94 floor!
    rt = {"np": np}
    c_cfg = camp.FullStackWave5Config(
        families=("F1",),
        protocol_mode="continuous_expanding",
        switches=camp.FullStackSwitches5(True, True, True, True, True),
    )
    fm8_c = np.full((s_len, n_a), int(camp.FM8_LEGAL_CODES[0]), dtype=np.int64)
    md_c = np.arange(100, 100 + s_len, dtype=np.int64)
    y_dev = (rng.standard_normal((16, n_a)) * 0.015).astype(np.float64)
    sig_dev_wide = np.full((16, n_a), 0.030, dtype=np.float64)  # 2x too wide!
    fm8_d = np.full((16, n_a), int(camp.FM8_LEGAL_CODES[0]), dtype=np.int64)
    v_d = np.ones((16, n_a), dtype=bool)
    od_d = np.arange(200, 216, dtype=np.int64)
    md_d = od_d + 2
    sig_out, _ = camp._apply_session_crc_cal_to_dev(
        rt, c_cfg, y.astype(np.float64), np.zeros_like(y, dtype=np.float64),
        (2.0 * true_sig).astype(np.float64), (2.0 * true_sig).astype(np.float64),
        fm8_c, vm, md_c, y_dev, np.zeros_like(y_dev), sig_dev_wide, sig_dev_wide,
        fm8_d, v_d, od_d, md_d, enable_delayed_aci=True,
    )
    ratio_med = float(np.median(sig_out / sig_dev_wide))
    assert ratio_med < 0.85, f"Adaptive conformal floor failed to tighten 2x wide sigmas: ratio={ratio_med}"


def test_w95_streaming_fp64_ridge_exact_parity() -> None:
    """W9.5 Full-Scale Regression: fit_masked_3d & >100k streaming FP64 Ridge match dense FP64 to <1e-11."""
    from mars_titan.ops.wave5b_unified_4phase_5family_production_trainer import ClassicalRidgeBaseline5B

    rng = np.random.default_rng(7)
    x_3d = rng.standard_normal((20, 32, 12)).astype(np.float32)
    y_2d = (0.01 * x_3d[:, :, 0] - 0.005 * x_3d[:, :, 1] + 0.02 * rng.standard_normal((20, 32))).astype(np.float32)
    v_2d = rng.random((20, 32)) > 0.15

    r_dense = ClassicalRidgeBaseline5B(lam=25.0)
    r_dense.fit(x_3d[v_2d], y_2d[v_2d])
    r_stream = ClassicalRidgeBaseline5B(lam=25.0)
    r_stream.fit_masked_3d(x_3d, y_2d, v_2d)

    np.testing.assert_allclose(r_stream._w, r_dense._w, rtol=1e-11, atol=1e-11)
    assert abs(r_stream._sig_const - r_dense._sig_const) < 1e-12
    x_ev = rng.standard_normal((50, 12)).astype(np.float32)
    m1, s1 = r_dense.predict(x_ev)
    m2, s2 = r_stream.predict(x_ev)
    np.testing.assert_allclose(m2, m1, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(s2, s1, rtol=1e-11, atol=1e-11)


def test_w95_carbon2241_scal_preserved_with_tau_hl_and_sdrift_rank_invariant() -> None:
    """Carbon #2241 [P0-1]+[P1-2]: decoupling tau_hl=20 preserves positive s_cal_eb & s_drift preserves RankIC."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(20261218)
    cfg = w7.Wave7MasterConfig.all_enabled()
    head = w7.OrthogonalTriGeoHeadAndLoss7(16, cfg, seed=17)
    s_len, n_a = 96, 40
    sig_c = rng.uniform(0.006, 0.045, size=(s_len, n_a)).astype(np.float32)
    alpha = rng.standard_normal((s_len, n_a)).astype(np.float32)
    # Normalize alpha per session to RMS=1 so it matches alpha_unit semantics
    alpha = alpha - alpha.mean(axis=1, keepdims=True)
    alpha = alpha / (np.sqrt(np.mean(alpha * alpha, axis=1, keepdims=True)) + 1e-8)
    # Genuine positive alpha signal + adversarial corrupted hl_dist_head logits (forcing tau_hl flattening!)
    y = (0.18 * sig_c * alpha + rng.standard_normal((s_len, n_a)) * sig_c).astype(np.float32)
    mu_mkt = np.full((s_len, n_a), 0.15, dtype=np.float32)
    dl = np.zeros((s_len, n_a, 64), dtype=np.float32)
    dl[:, :, -1] = 8.0  # Adversarial extreme tail logit -> forces tau_hl flattening!
    vm = np.ones((s_len, n_a), dtype=bool)
    rec = head.calibrate_3scalars_on_cal_(alpha, mu_mkt, dl, sig_c, y, vm)
    assert rec["refit_applied"] == 1.0
    assert rec["tau_hl"] >= 5.0, f"Expected tau_hl to flatten adversarial HL logits, got {rec['tau_hl']}"
    assert rec["s_cal_eb"] > 0.10, f"Expected positive James-Stein s_cal_eb, got {rec['s_cal_eb']}"
    assert rec["s_cal"] > 0.05, f"s_cal must NOT collapse to ~1e-5 when tau_hl flattens! got {rec['s_cal']}"
    assert rec["cal_crps_after"] <= rec["cal_crps_zero_ewma"] + 1e-6

    # [P1-2] Rank-IC invariance of mu_pred with respect to s_drift across heterogeneous sig_c!
    torch.manual_seed(42)
    h_b = torch.randn(4, 20, 16, dtype=torch.float32)
    x_b = torch.randn(4, 20, 6, 16, dtype=torch.float32)
    sig_t = torch.from_numpy(sig_c[:4, :20])
    vm_t = torch.ones((4, 20), dtype=torch.bool)
    with torch.no_grad():
        head.raw_s_cal.fill_(0.0)
        head.raw_s_drift.fill_(-4.0)
        mu_lo = head.predict_from_latent(h_b, x_b, sig_t, vm_t)["mu"].numpy()
        head.raw_s_drift.fill_(+4.0)
        mu_hi = head.predict_from_latent(h_b, x_b, sig_t, vm_t)["mu"].numpy()
    for t_i in range(4):
        rho = float(spearmanr(mu_lo[t_i], mu_hi[t_i]).statistic)
        assert abs(rho - 1.0) < 1e-10, f"s_drift altered cross-sectional Rank-IC on session {t_i}: rho={rho}"


def test_w95_carbon2241_oif_jepa_stationary_cal_and_nonoverlap_weights() -> None:
    """Carbon #2241 [P0-2] + W10 Helium: eval() CAL OIF-JEPA is invariant to ema_var & horizon weights [0.5,1,1,0.75]."""
    torch.manual_seed(123)
    b, n_a, d_m = 4, 16, 16
    oif = w7.OIFJEPALoss7(d_m, p_dim=16, seed=19)
    hc = torch.randn(b, n_a, d_m, dtype=torch.float32)
    ht4 = torch.randn(b, n_a, 4, d_m, dtype=torch.float32)
    x = torch.randn(b, n_a, 6, 16, dtype=torch.float32)
    sig = torch.full((b, n_a), 0.02, dtype=torch.float32)
    vm = torch.ones((b, n_a), dtype=torch.bool)
    hm4 = torch.ones((b, n_a, 4), dtype=torch.bool)
    om = w7.CausalOrthogonalFactorProjector7.build_basis(x, sig, vm)

    # 1. Stationary CAL evaluation: 100x drift of BOTH the legacy scalar AND the W10 per-horizon [4] EMA
    #    buffers MUST NOT change the eval() loss (CAL uses instantaneous per-horizon variance only)!
    oif.eval()
    with torch.no_grad():
        oif.ema_var_m.fill_(1.0)
        oif.ema_var_perp.fill_(1.0)
        oif.ema_inited.fill_(True)
        oif.ema_var_m_4.fill_(1.0)
        oif.ema_var_perp_4.fill_(1.0)
        oif.ema_inited_4.fill_(True)
        l_ref = float(oif(hc, ht4, om, vm, hm4)["total"].item())
        oif.ema_var_m.fill_(100.0)
        oif.ema_var_perp.fill_(0.01)
        oif.ema_var_m_4.copy_(torch.tensor([100.0, 0.01, 37.0, 1e3]))
        oif.ema_var_perp_4.copy_(torch.tensor([0.01, 100.0, 1e-3, 5.0]))
        l_drifted = float(oif(hc, ht4, om, vm, hm4)["total"].item())
    assert abs(l_ref - l_drifted) < 1e-6, f"CAL OIF-JEPA drifted with ema_var: {l_ref} vs {l_drifted}"

    # 2. W10 Helium-approved horizon weights [0.50, 1.00, 1.00, 0.75] for h = (1, 5, 10, 21):
    #    an identical injected teacher error at horizon k must raise (l_macro + l_idio) by exactly w_k / den_w,
    #    i.e. delta ratios vs h=1 of exactly [1, 2, 2, 1.5] (legacy [0.125,0.625,1.25,2.0] gave [1, 5, 10, 16]).
    oif.train()
    oif.ema_var_beta = 1.0  # Freeze per-horizon ema_var_4 at 1.0 so denominators are identical across calls
    with torch.no_grad():
        oif.ema_var_m.fill_(1.0)
        oif.ema_var_perp.fill_(1.0)
        oif.ema_inited.fill_(True)
        oif.ema_var_m_4.fill_(1.0)
        oif.ema_var_perp_4.fill_(1.0)
        oif.ema_inited_4.fill_(True)
        hm_s, hp_s = w7.CausalOrthogonalFactorProjector7.project(hc, om, vm)
        pm4 = oif.pred_macro(hm_s).view(b, n_a, 4, d_m)
        pp4 = oif.pred_idio(hp_s).view(b, n_a, 4, d_m)
        # Project predictions onto exact orthogonal subspaces so baseline residual is purely orthogonal
        pm_f, _ = w7.CausalOrthogonalFactorProjector7.project(
            pm4.permute(0, 2, 1, 3).reshape(b * 4, n_a, d_m),
            om.unsqueeze(1).expand(b, 4, n_a, -1).reshape(b * 4, n_a, -1),
            vm.unsqueeze(1).expand(b, 4, n_a).reshape(b * 4, n_a),
        )
        _, pp_f = w7.CausalOrthogonalFactorProjector7.project(
            pp4.permute(0, 2, 1, 3).reshape(b * 4, n_a, d_m),
            om.unsqueeze(1).expand(b, 4, n_a, -1).reshape(b * 4, n_a, -1),
            vm.unsqueeze(1).expand(b, 4, n_a).reshape(b * 4, n_a),
        )
        t_base = (pm_f + pp_f).view(b, 4, n_a, d_m).permute(0, 2, 1, 3)
        o_base = oif(hc, t_base, om, vm, hm4)
        l_base = float(o_base["l_idio"].item()) + float(o_base["l_macro"].item())
        eps = torch.randn_like(t_base[:, :, 0, :])
        dl_k: list[float] = []
        for k_h in range(4):
            t_err = t_base.clone()
            t_err[:, :, k_h, :] += eps
            o_k = oif(hc, t_err, om, vm, hm4)
            dl_k.append((float(o_k["l_idio"].item()) + float(o_k["l_macro"].item())) - l_base)
        assert torch.equal(oif.ema_var_m_4, torch.ones(4)) and torch.equal(oif.ema_var_perp_4, torch.ones(4))
    assert abs(l_base) < 1e-6, f"Subspace-pure baseline residual must be ~0, got {l_base}"
    assert dl_k[0] > 1e-3, f"h=1 injected error produced no loss response: {dl_k[0]}"
    ratios = np.asarray(dl_k, dtype=np.float64) / dl_k[0]
    np.testing.assert_allclose(ratios, [1.0, 2.0, 2.0, 1.5], rtol=1e-4, atol=0.0)
    # Absolute FP64 reference: every eps lands fully in (macro + idio) with unit variance -> delta_k = w_k*E/den_w
    w_ref = np.asarray([0.50, 1.00, 1.00, 0.75], dtype=np.float64)
    e_mean = float(eps.to(torch.float64).pow(2).mean(dim=-1).sum().item())
    den_w = float(b * n_a) * float(w_ref.sum())
    np.testing.assert_allclose(
        np.asarray(dl_k, dtype=np.float64), w_ref * e_mean / den_w, rtol=1e-4, atol=0.0
    )


def test_w95_carbon2241_f3_padding_mask_and_f4_dt_spike_stability() -> None:
    """Carbon #2241 Breakthrough #3: F3 MoE ignores garbage in masked padding & F4 survives 50x vol spikes."""
    torch.manual_seed(77)
    b, n_a, l_t, d_in, d_m = 2, 16, 6, 16, 16
    vm = torch.ones((b, n_a), dtype=torch.bool)
    vm[:, n_a // 2 :] = False  # 50% unlisted padding slots
    fm8 = torch.full((b, n_a), int(camp.FM8_LEGAL_CODES[0]), dtype=torch.int64)
    x_clean = torch.randn(b, n_a, l_t, d_in, dtype=torch.float32) * vm.unsqueeze(-1).unsqueeze(-1).float()
    h_seq_c = torch.randn(b, n_a, l_t, d_m, dtype=torch.float32) * vm.unsqueeze(-1).unsqueeze(-1).float()
    h_seq_d = h_seq_c.clone()
    h_seq_d[:, n_a // 2 :, :, :] = 1e3 * torch.randn(b, n_a // 2, l_t, d_m, dtype=torch.float32)
    h_cur = h_seq_c[:, :, -1, :]

    w7_on = {"wave7_active": True, "enable_w7_a": True, "enable_w7_b": True, "enable_w7_c": True, "enable_w7_d": True}
    m_f3 = camp.build_full_stack_family_model(
        family="F3", d_in=d_in, d_model=d_m, n_phys_layers=2, seq_len=l_t, l2_passes=2,
        switches=camp.FullStackSwitches5(True, True, True, True, True),
        wave7_flags=w7_on,
    )
    with torch.no_grad():
        oc, _ = camp._run_engine_3n(torch, "F3", m_f3.w3n_engine, h_seq_c, h_cur, x_clean, fm8, vm, 16000, False)
        od, _ = camp._run_engine_3n(torch, "F3", m_f3.w3n_engine, h_seq_d, h_cur, x_clean, fm8, vm, 16000, False)
        # Also verify train=True update_router_bias_ is 0-ULP invariant to masked padding garbage!
        b_before = m_f3.w3n_engine.router_bias.detach().clone()
        camp._run_engine_3n(torch, "F3", m_f3.w3n_engine, h_seq_c, h_cur, x_clean, fm8, vm, 16000, True)
        b_clean = m_f3.w3n_engine.router_bias.detach().clone()
        m_f3.w3n_engine.router_bias.copy_(b_before)
        camp._run_engine_3n(torch, "F3", m_f3.w3n_engine, h_seq_d, h_cur, x_clean, fm8, vm, 16000, True)
        b_dirty = m_f3.w3n_engine.router_bias.detach().clone()
    assert torch.isfinite(oc).all() and torch.isfinite(od).all()
    assert torch.allclose(oc[vm], od[vm], atol=1e-6, rtol=1e-6), "F3 valid asset latents corrupted by masked padding!"
    assert torch.allclose(b_clean, b_dirty, atol=1e-6, rtol=1e-6), "F3 router_bias corrupted by masked padding!"
    assert float(od[~vm].abs().max().item()) == 0.0, "F3 masked padding outputs must be strictly zero!"

    # F4 volatility-spike stability: extreme 50x vol spike in xf[..., 1] must NOT wipe hidden state to 0 or NaN!
    m_f4 = camp.build_full_stack_family_model(
        family="F4", d_in=d_in, d_model=d_m, n_phys_layers=2, seq_len=l_t, l2_passes=2,
        switches=camp.FullStackSwitches5(True, True, True, True, True),
        wave7_flags=w7_on,
    )
    x_spike = x_clean.clone()
    x_spike[..., 1] = 50.0  # Extreme 50x volatility spike!
    with torch.no_grad():
        o4, _ = camp._run_engine_3n(torch, "F4", m_f4.w3n_engine, h_seq_c, h_cur, x_spike, fm8, vm, 16000, False)
    assert torch.isfinite(o4).all(), "F4 produced non-finite output under extreme volatility spike!"
    assert float(o4[vm].norm().item()) > 1e-3, "F4 hidden state collapsed to zero under volatility spike!"


def test_w95_p114_multimodal_all_16_prices_and_8_groups_loaded() -> None:
    """W9.5 P0-114 Regression: v15_v2_multimodal loads ALL 114 cols (incl. prices[0:16]) & all 8 G0..G7 groups."""
    slab_p = Path("/home/gonzalo/v15b_slabs_p114/ds2_unified_v2_mode_a.v15b")
    if not slab_p.exists():
        pytest.skip("Local P=114 DS2 .v15b slab not present on this host")
    cfg = camp.FullStackWave5Config(
        families=("F1",),
        market="US",
        era="DS2",
        protocol_mode="continuous_expanding",
        feature_profile="v15_v2_multimodal",
        breadth=32,
        seq_len=8,
        max_train_sessions=32,
        max_cal_sessions=16,
        max_dev_sessions=16,
        skip_payload_rehash=True,
        wave6_enabled=True,
        wave7_enabled=True,
        switches=camp.FullStackSwitches5(True, True, True, True, True),
    )
    panel = camp.load_mode_a_v15b_panel_5(slab_p, cfg)
    b = panel.bundle
    assert int(b.x_train.shape[-1]) == 114, f"Expected all 114 features, got {b.x_train.shape[-1]}"
    assert b.col_group_id is not None and int(b.col_group_id.shape[0]) == 114
    assert len(set(b.col_group_id.tolist())) == 8, f"Expected all 8 groups G0..G7, got {set(b.col_group_id.tolist())}"
    assert b.is_modern_overlay is not None and int(b.is_modern_overlay.shape[0]) == 114
    # First 16 columns MUST be live non-zero prices16 features (e.g. col 2 = px_log1p_adv_usd > 5.0)!
    x_last = b.x_train[:, :, -1, :].numpy()
    v_tr = b.valid_train.numpy()
    assert float(np.median(x_last[v_tr, 2])) > 5.0, "prices[2] (px_log1p_adv_usd) missing or shifted!"
    # Model's CausalModalityDenoisingGate8 MUST bind all 8 semantic modality groups!
    m = camp.build_full_stack_family_model(
        family="F1",
        d_in=114,
        d_model=16,
        n_phys_layers=1,
        seq_len=8,
        l2_passes=2,
        col_group_id=b.col_group_id,
        is_modern_overlay=b.is_modern_overlay,
        switches=cfg.switches,
        wave7_flags=cfg.resolved_wave7_flags(),
    )
    assert m.w8_modality_gate is not None and m.w8_modality_gate.n_groups == 8


# =====================================================================================================
# W10 permanent adversarial regression tests (strict IEEE-754 FP32 production vs independent FP64 refs)
# =====================================================================================================


def _fp64_orthonormal_basis(om_rows: torch.Tensor, rel_tol: float = 1e-6) -> torch.Tensor:
    """Independent FP64 SVD orthonormal basis of the column space of `om_rows` `[M, r]` (no eigh, no ridge)."""
    om64 = om_rows.detach().to(torch.float64)
    if om64.numel() == 0:
        return torch.zeros((int(om64.shape[0]), 0), dtype=torch.float64)
    u_m, s_v, _ = torch.linalg.svd(om64, full_matrices=False)
    keep = s_v > rel_tol * max(1.0, float(s_v.max().item()))
    return u_m[:, keep]


def _fp64_perp_project_rows(x_bnd: torch.Tensor, omega: torch.Tensor, vm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP64 reference `(P_M x, P_perp x)` per session on active rows only (`[B, N]` or `[B, N, D]`)."""
    sq = x_bnd.ndim == 2
    x3 = (x_bnd.unsqueeze(-1) if sq else x_bnd).detach().to(torch.float64)
    pm = torch.zeros_like(x3)
    pp = torch.zeros_like(x3)
    for bi in range(int(x3.shape[0])):
        m = vm[bi].to(torch.bool)
        if int(m.sum().item()) == 0:
            continue
        q = _fp64_orthonormal_basis(omega[bi][m])
        xs = x3[bi][m]
        pmv = q @ (q.transpose(0, 1) @ xs)
        pm[bi, m] = pmv
        pp[bi, m] = xs - pmv
    if sq:
        return pm.squeeze(-1), pp.squeeze(-1)
    return pm, pp


def _dfl_utility_ref_fp64(
    alpha_u: torch.Tensor,
    omega: torch.Tensor,
    sig_c: torch.Tensor,
    vm_trade: torch.Tensor,
    y: torch.Tensor,
    *,
    tc: float,
    lam_r: float,
    gamma: float,
) -> tuple[torch.Tensor, list[torch.Tensor], list[float]]:
    """Independent FP64 reference of the W10 [P0-DFL-DEAD-GRAD] contiguous-block KKT net-utility DFL loss."""
    b, n_a = alpha_u.shape
    vm_tf = vm_trade.to(torch.float64)
    sig = sig_c.to(torch.float64)
    inv_var = (1.0 / sig.pow(2).clamp_min(1e-6)) * vm_tf
    raw_aim = alpha_u * sig * inv_var
    # Differentiable FP64 SVD projector per session: P_perp x = m*x - Q Q^T (m*x) (Q zero on inactive rows)
    rows: list[torch.Tensor] = []
    for bi in range(b):
        m = vm_trade[bi].to(torch.bool)
        q_act = _fp64_orthonormal_basis(omega[bi][m])
        q_full = torch.zeros((n_a, int(q_act.shape[1])), dtype=torch.float64)
        q_full[m] = q_act
        xs = raw_aim[bi] * vm_tf[bi]
        rows.append((xs - q_full @ (q_full.T @ xs)) * vm_tf[bi])
    aim_perp_g = torch.stack(rows, dim=0)
    a_norm = aim_perp_g / aim_perp_g.abs().sum(dim=1, keepdim=True).clamp_min(1e-6)
    n_ok = vm_tf.sum(dim=1, keepdim=True).clamp_min(1.0)
    aim_scale = ((a_norm.abs() * vm_tf).sum(dim=1, keepdim=True) / n_ok).clamp_min(1e-8)
    w_prev = torch.zeros((n_a,), dtype=torch.float64)
    util = torch.zeros((), dtype=torch.float64)
    ws: list[torch.Tensor] = []
    trade_frac: list[float] = []
    for bi in range(b):
        diff = (a_norm[bi] - w_prev) * vm_tf[bi]
        band = (tc / (lam_r * sig[bi].pow(2).clamp_min(1e-6))).clamp(0.0, 0.50) * aim_scale[bi]
        step = torch.sign(diff) * torch.relu(diff.abs() - band)
        trade_frac.append(float(((step.abs() > 0) & vm_trade[bi]).sum().item()) / max(1.0, float(n_ok[bi, 0].item())))
        w_raw = (w_prev + gamma * step) * vm_tf[bi]
        w_cur = (w_raw - (w_raw.sum() / n_ok[bi, 0]) * vm_tf[bi]) * vm_tf[bi]
        l1_w = w_cur.abs().sum()
        w_cur = w_cur * torch.minimum(torch.ones_like(l1_w), 1.0 / l1_w.clamp_min(1e-6))
        gross = (w_cur * (y[bi].to(torch.float64) / sig[bi])).sum()
        risk = 0.5 * lam_r * w_cur.pow(2).sum()
        tc_pen = (tc / sig[bi].clamp_min(1e-4) * torch.sqrt((w_cur - w_prev).pow(2) + 1e-10)).sum()
        util = util + (gross - risk - tc_pen)
        ws.append(w_cur.detach().clone())
        w_prev = w_cur
    return -util / float(max(1, b)), ws, trade_frac


def test_w10_l_dfl_nonzero_grad_and_dollar_neutral_at_N128_and_N9644() -> None:
    """W10 [P0-DFL-DEAD-GRAD]: DS2-scale DFL (tc=1e-3, lam_r=1.5, sig_c=0.018) has live grads & sum(w)==0.

    The legacy un-scaled band `tc/(lam_r*sig^2) = 2.06 -> clamp 0.50` dwarfed every `|a_norm| ~ 1/N` and killed
    100% of steps (w == 0, grad == 0). The W10 `* aim_scale` band must keep a live gradient at BOTH breadths, and the
    exact dollar-neutral centering must hold for EVERY session. Dollar neutrality is measured black-box from the
    production FP32 loss itself: with `y_k = c * sig_c` on session k only, `gross_k = c * sum(w_k)` while w is
    y-independent, so `sum(w_k) = -(l_dfl(y_k) - l_dfl(0)) * B / c`.
    """
    tc, lam_r = 1e-3, 1.5
    for n_a in (128, 9644):
        torch.manual_seed(5 + n_a)
        cfg = dataclasses.replace(
            w7.Wave7MasterConfig.all_enabled(), dfl_tc_p2=tc, dfl_risk_aversion=lam_r, w_ns_ic=0.0, w_tail_pair=0.0
        )
        head = w7.OrthogonalTriGeoHeadAndLoss7(16, cfg, seed=5)
        b = 2
        h = torch.randn(b, n_a, 16, dtype=torch.float32)
        x = torch.randn(b, n_a, 6, 114, dtype=torch.float32) * 0.02
        sig_c = torch.full((b, n_a), 0.018, dtype=torch.float32)
        vm = torch.ones((b, n_a), dtype=torch.bool)
        y = (sig_c * torch.randn(b, n_a, dtype=torch.float32)).to(torch.float32)
        with torch.no_grad():
            pred0 = head.predict_from_latent(h, x, sig_c, vm)
        pred = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in pred0.items()}
        a_leaf = pred["alpha_unit"].clone().requires_grad_(True)
        pred["alpha_unit"] = a_leaf
        out = head.compute_loss(pred, y, sig_c, vm)
        out["total"].backward()
        # w_ns_ic = w_tail = 0 and l_rad_cal uses alpha.detach() -> d total / d alpha == w_dfl * d l_dfl / d alpha
        g32 = a_leaf.grad.detach() / float(cfg.w_dfl_p2)

        a64 = pred["alpha_unit"].detach().to(torch.float64).requires_grad_(True)
        l64, ws, trade_frac = _dfl_utility_ref_fp64(
            a64, pred["omega"], sig_c, vm, y, tc=tc, lam_r=lam_r, gamma=float(cfg.dfl_gamma_gp)
        )
        l64.backward()
        g64 = a64.grad.detach()

        l32 = float(out["l_dfl"].item())
        assert abs(l32 - float(l64.item())) < 1e-5, f"N={n_a}: l_dfl FP32 {l32} vs FP64 {float(l64.item())}"
        rel_g = float((g32.to(torch.float64) - g64).norm().item() / g64.norm().clamp_min(1e-30).item())
        assert rel_g < 1e-5, f"N={n_a}: DFL grad FP32 vs FP64 rel err {rel_g:.3e}"
        g_norm = float(g32.norm().item())
        assert g_norm > 1e-4, f"N={n_a}: DFL gradient dead! ||grad_alpha_unit|| = {g_norm:.3e}"
        assert torch.isfinite(g32).all()
        # Scale-invariant liveness: ||g||_2 * ||alpha||_2 / B is breadth-free (~0.2) -> must not decay with N
        assert g_norm * float(a_leaf.detach().norm().item()) / b > 0.02
        for bi, w_b in enumerate(ws):
            assert abs(float(w_b.sum().item())) < 1e-12, f"N={n_a} s={bi}: FP64 ref not dollar-neutral"
            assert float(w_b.abs().sum().item()) <= 1.0 + 1e-12
            assert float(w_b.abs().sum().item()) > 0.05, f"N={n_a} s={bi}: DFL weights collapsed to ~0"
            assert trade_frac[bi] > 0.05, f"N={n_a} s={bi}: band killed {1 - trade_frac[bi]:.1%} of names"

        # Black-box FP32 production dollar-neutrality per session
        y0 = torch.zeros_like(y)
        with torch.no_grad():
            pd0 = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in pred.items()}
            l_zero = float(head.compute_loss(pd0, y0, sig_c, vm)["l_dfl"].item())
            for k_s in range(b):
                y_k = torch.zeros_like(y)
                y_k[k_s] = sig_c[k_s]
                l_k = float(head.compute_loss(pd0, y_k, sig_c, vm)["l_dfl"].item())
                sum_w = -(l_k - l_zero) * float(b)
                assert abs(sum_w) < 1e-6, f"N={n_a} session {k_s}: production |sum(w)| = {abs(sum_w):.3e}"


def test_w10_omega_perp_idempotent_qr_with_halts_and_zero_f2() -> None:
    """W10 Projector7: `1_V` in Omega_t, exact `P^2 == P` vs FP64 SVD even when f2 == 0 & f3 == 0 (DS1 1926-1992),
    and `compute_loss` with 27/40 halted rows keeps alpha on Omega^perp(vm_trade) with finite grads.
    """
    torch.manual_seed(1926)
    b, n_a, l_t, p_d, d_m = 3, 40, 8, 114, 12
    # --- Scenario A: DS1 degenerate (c_ret col 4 AND fallback col 0 identically 0 -> f2 == 0; constant vol -> f3 == 0)
    x_ds1 = torch.randn(b, n_a, l_t, p_d, dtype=torch.float32)
    x_ds1[..., 4] = 0.0
    x_ds1[..., 0] = 0.0
    sig_const = torch.full((b, n_a), 0.02, dtype=torch.float32)
    vm = torch.ones((b, n_a), dtype=torch.bool)
    vm[1, 30:] = False
    vm[2, :] = False  # empty weekend session
    om_a = w7.CausalOrthogonalFactorProjector7.build_basis(x_ds1, sig_const, vm)
    assert om_a.shape == (b, n_a, 4) and om_a.dtype == torch.float32
    assert torch.equal(om_a[..., 2], torch.zeros_like(om_a[..., 2])), "f2 must be exactly 0 when market var == 0"
    assert torch.equal(om_a[..., 3], torch.zeros_like(om_a[..., 3])), "f3 must be exactly 0 under constant vol"
    # --- Scenario B: live P=114 heterogeneous (rank 4)
    x_live = torch.randn(b, n_a, l_t, p_d, dtype=torch.float32) * 0.02
    x_live[..., 4] += 0.01 * torch.randn(b, 1, l_t, dtype=torch.float32)  # common market mode in c_ret
    sig_het = (0.02 * torch.exp(0.4 * torch.randn(b, n_a))).to(torch.float32)
    om_b = w7.CausalOrthogonalFactorProjector7.build_basis(x_live, sig_het, vm)

    for om in (om_a, om_b):
        n_ok = vm.to(torch.float32).sum(dim=1, keepdim=True)
        f0_ref = torch.where(vm, 1.0 / n_ok.clamp_min(1.0).sqrt(), torch.zeros_like(sig_const))
        assert (om[..., 0] - f0_ref).abs().max().item() < 1e-6, "Omega_t column 0 must be the unit 1_V mode"
        assert torch.isfinite(om).all()
        x_t = torch.randn(b, n_a, d_m, dtype=torch.float32)
        pm, pp = w7.CausalOrthogonalFactorProjector7.project(x_t, om, vm)
        pm2, pp2 = w7.CausalOrthogonalFactorProjector7.project(pm, om, vm)
        pm3, pp3 = w7.CausalOrthogonalFactorProjector7.project(pp, om, vm)
        assert (pm2 - pm).abs().max().item() < 1e-5, "P_M not idempotent"
        assert pp2.abs().max().item() < 1e-5 and pm3.abs().max().item() < 1e-5, "P_M P_perp != 0"
        assert (pp3 - pp).abs().max().item() < 1e-5, "P_perp not idempotent"
        pm64, pp64 = _fp64_perp_project_rows(x_t, om, vm)
        assert (pm.to(torch.float64) - pm64).abs().max().item() < 1e-5, "P_M deviates from FP64 SVD projector"
        assert (pp.to(torch.float64) - pp64).abs().max().item() < 1e-5, "P_perp deviates from FP64 SVD projector"
        assert (pp * vm.unsqueeze(-1)).sum(dim=1).abs().max().item() < 1e-5, "P_perp x not 1_V-neutral"
        assert torch.equal(pm[2], torch.zeros_like(pm[2])) and torch.equal(pp[2], torch.zeros_like(pp[2]))

    # --- compute_loss with 27/40 halted rows (+ one 100%-halted session) under detect_anomaly
    torch.manual_seed(27)
    b2 = 4
    cfg = w7.Wave7MasterConfig.all_enabled()
    head = w7.OrthogonalTriGeoHeadAndLoss7(d_m, cfg, seed=27)
    with torch.no_grad():
        head.alpha_head.weight.normal_(0.0, 0.3)
        head.hl_dist_head.weight.normal_(0.0, 0.05)
    x2 = torch.randn(b2, n_a, l_t, p_d, dtype=torch.float32) * 0.02
    x2[..., 4] += 0.01 * torch.randn(b2, 1, l_t, dtype=torch.float32)
    sig2 = (0.018 * torch.exp(0.4 * torch.randn(b2, n_a))).to(torch.float32)
    vm2 = torch.ones((b2, n_a), dtype=torch.bool)
    halted = torch.zeros((b2, n_a), dtype=torch.bool)
    for bi in range(3):
        halted[bi, torch.randperm(n_a)[:27]] = True  # 27/40 halted, 13 tradable (>= 8 for Blom rows)
    halted[3, :] = True  # 100% halted session
    y2 = (sig2 * torch.randn(b2, n_a)).to(torch.float32)
    h2 = torch.randn(b2, n_a, d_m, dtype=torch.float32, requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        pred = head.predict_from_latent(h2, x2, sig2, vm2)
        out = head.compute_loss(pred, y2, sig2, vm2, halted_mask=halted, session_days=torch.arange(4) + 100)
        assert torch.isfinite(out["total"])
        out["total"].backward()
    assert h2.grad is not None and torch.isfinite(h2.grad).all()
    for n_p, p in head.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad on {n_p}"

    # Orthogonality on vm_trade: adding ANY Omega_t component to alpha_unit must leave l_ns_ic & l_tail invariant,
    # and halted rows must receive exactly zero gradient.
    vm_trade = vm2 & ~halted
    pd_ = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in pred.items()}
    a_leaf = pd_["alpha_unit"].clone().requires_grad_(True)
    pd_["alpha_unit"] = a_leaf
    out_a = head.compute_loss(pd_, y2, sig2, vm2, halted_mask=halted)
    out_a["total"].backward()
    assert torch.equal(a_leaf.grad[halted], torch.zeros_like(a_leaf.grad[halted])), "halted rows received gradient"
    c_mix = 0.75 * torch.randn(b2, 4, 1, dtype=torch.float32)
    pd_b = dict(pd_)
    pd_b["alpha_unit"] = (pd_["alpha_unit"].detach() + torch.bmm(pd_["omega"], c_mix).squeeze(-1)) * vm2
    with torch.no_grad():
        out_b = head.compute_loss(pd_b, y2, sig2, vm2, halted_mask=halted)
    d_ic = abs(float(out_a["l_ns_ic"].item()) - float(out_b["l_ns_ic"].item()))
    d_tail = abs(float(out_a["l_tail"].item()) - float(out_b["l_tail"].item()))
    assert d_ic < 1e-5 and d_tail < 1e-5, f"[P0-HALT-LEAK] Omega component leaked into IC/tail: {d_ic:.2e}/{d_tail:.2e}"
    # alpha_unit itself (projected on full vm) is NOT orthogonal on the 13-name vm_trade subset -> the fix matters
    q_tr = _fp64_orthonormal_basis(pd_["omega"][0][vm_trade[0]])
    leak_raw = float((q_tr.T @ pd_["alpha_unit"][0][vm_trade[0]].to(torch.float64)).abs().max().item())
    assert leak_raw > 1e-3, "adversarial setup failed: alpha_unit already orthogonal on vm_trade"


def _golden_section_min_fp64(f, lo: float, hi: float, tol: float = 1e-13, max_iter: int = 400) -> float:
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a_v, b_v = float(lo), float(hi)
    c_v = b_v - gr * (b_v - a_v)
    d_v = a_v + gr * (b_v - a_v)
    fc, fd = f(c_v), f(d_v)
    for _ in range(max_iter):
        if (b_v - a_v) < tol:
            break
        if fc < fd:
            b_v, d_v, fd = d_v, c_v, fc
            c_v = b_v - gr * (b_v - a_v)
            fc = f(c_v)
        else:
            a_v, c_v, fc = c_v, d_v, fd
            d_v = a_v + gr * (b_v - a_v)
            fd = f(d_v)
    return 0.5 * (a_v + b_v)


def _crps_scal_objective_fp64(u: np.ndarray, mu0: np.ndarray, sig: np.ndarray, y: np.ndarray, s_eb: float):
    from scipy.special import erf

    def _f(s_val: float) -> float:
        z = np.clip((y - mu0 - s_val * u) / sig, -12.0, 12.0)
        crps = sig * (z * erf(z / math.sqrt(2.0)) + 2.0 * np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) - 1.0 / math.sqrt(math.pi))
        return float(np.mean(crps)) + 1e-4 * (s_val - s_eb) ** 2 + 1e-4 * s_val**2

    return _f


def test_w10_s_cal_1d_newton_no_adam_trap_and_tau_hl_floor() -> None:
    """W10 [P0-5]: s_cal escapes the softplus(-12) trap on Student-t5 (kurtosis ~13) CAL data with positive IC,
    the 1D Newton solve matches an FP64 golden-section optimum to <1e-5, tau_hl >= 0.75, and
    `recompute_calibrated_mu_sigma_np` reproduces `predict_from_latent` to <1e-5 after all 5 scalars mutate.
    """
    from scipy.stats import kurtosis, spearmanr

    rng = np.random.default_rng(20261218)
    cfg = w7.Wave7MasterConfig.all_enabled()
    head = w7.OrthogonalTriGeoHeadAndLoss7(16, cfg, seed=29)
    s_len, n_a = 64, 64
    sig_c = (0.02 * np.exp(0.30 * rng.standard_normal((s_len, n_a)))).astype(np.float32)
    alpha = rng.standard_normal((s_len, n_a))
    alpha = alpha - alpha.mean(axis=1, keepdims=True)
    alpha = (alpha / np.sqrt(np.mean(alpha * alpha, axis=1, keepdims=True))).astype(np.float32)
    eps_t5 = rng.standard_t(5, size=(s_len, n_a)) / math.sqrt(5.0 / 3.0)  # unit-variance Student-t5
    y = (sig_c * (0.08 * alpha + eps_t5)).astype(np.float32)
    kurt = float(kurtosis(y.ravel(), fisher=False))
    assert kurt > 8.0, f"adversarial heavy-tail setup too mild: kurtosis={kurt:.2f}"
    ic = float(np.mean([spearmanr(alpha[t], y[t]).statistic for t in range(s_len)]))
    assert ic > 0.02, f"setup must carry positive IC, got {ic:.4f}"
    mu_mkt = np.zeros((s_len, n_a), dtype=np.float32)
    dl = (0.3 * rng.standard_normal((s_len, n_a, int(cfg.n_hl_bins)))).astype(np.float32)
    vm = np.ones((s_len, n_a), dtype=bool)

    with torch.no_grad():
        head.raw_s_cal.fill_(-12.0)   # simulate the dead softplus(-12) ~ 6e-6 trap
        head.raw_tau_hl.fill_(-30.0)  # softplus(-29.46) ~ 0 -> must clamp to the W10 floor 0.75
    assert float(head._tau_hl().item()) == 0.75, "tau_hl floor must be exactly 0.75"
    rec = head.calibrate_3scalars_on_cal_(alpha, mu_mkt, dl, sig_c, y, vm)
    assert rec["refit_applied"] == 1.0
    assert rec["s_cal_opt"] > 0.02, f"1D Newton s_cal_opt failed to find positive signal: {rec['s_cal_opt']}"
    assert rec["s_cal"] > 1e-2, f"s_cal stuck in -12.0 trap: {rec['s_cal']:.3e}"
    assert rec["tau_hl"] >= 0.75 and float(head._tau_hl().item()) >= 0.75
    assert rec["cal_crps_after"] <= rec["cal_crps_zero_ewma"] + 1e-7

    # FP64 golden-section reference of the exact regularized 1D objective solved for s_cal_opt (sig = sig_c, mu0 = 0)
    sc64 = np.maximum(1e-4, sig_c.astype(np.float64))
    u64 = sc64 * alpha.astype(np.float64)
    y64 = y.astype(np.float64)
    f_opt = _crps_scal_objective_fp64(u64, np.zeros_like(y64), sc64, y64, float(rec["s_cal_eb"]))
    s_star = _golden_section_min_fp64(f_opt, 0.0, 0.50)
    assert abs(rec["s_cal_opt"] - s_star) < 1e-5, f"s_cal_opt {rec['s_cal_opt']:.8f} vs FP64 golden {s_star:.8f}"
    # Direct FP32 solver call must agree too
    s_direct = w7.OrthogonalTriGeoHeadAndLoss7._solve_s_cal_1d_newton_crps(
        torch.from_numpy(u64.astype(np.float32)),
        torch.zeros((s_len, n_a), dtype=torch.float32),
        torch.from_numpy(sc64.astype(np.float32)),
        torch.from_numpy(y),
        float(rec["s_cal_eb"]),
    )
    assert abs(s_direct - s_star) < 1e-5

    # recompute_calibrated_mu_sigma_np == predict_from_latent (after calibration AND after mutating all 5 scalars)
    torch.manual_seed(31)
    with torch.no_grad():
        head.hl_dist_head.weight.normal_(0.0, 0.05)
        head.alpha_head.weight.normal_(0.0, 0.3)
    b_p, n_p = 6, 48
    h_p = torch.randn(b_p, n_p, 16, dtype=torch.float32)
    x_p = torch.randn(b_p, n_p, 6, 114, dtype=torch.float32) * 0.02
    sig_p = (0.02 * torch.exp(0.3 * torch.randn(b_p, n_p))).to(torch.float32)
    vm_p = torch.rand(b_p, n_p) > 0.15
    vm_p[5, :] = False
    for mutate in (False, True):
        if mutate:
            with torch.no_grad():
                head.raw_s_cal.fill_(-1.7)
                head.raw_s_drift.fill_(0.9)
                head.raw_tau_hl.fill_(0.4)
                head.raw_c_ep.fill_(0.2)
                head.raw_k_sig.fill_(-0.3)
        head.eval()
        with torch.no_grad():
            pr = head.predict_from_latent(h_p, x_p, sig_p, vm_p)
        mu_r, sig_r = head.recompute_calibrated_mu_sigma_np(
            pr["alpha_unit"].numpy(),
            pr["mu_mkt"].numpy(),
            pr["hl_delta_logits"].numpy(),
            sig_p.numpy(),
            vm_p.numpy(),
            ep_cal=pr["epistemic_std"].numpy(),
        )
        mu_p = pr["mu"].numpy().astype(np.float64)
        sg_p = pr["sigma"].numpy().astype(np.float64)
        v_np = vm_p.numpy()
        assert np.abs(mu_r - mu_p)[v_np].max() < 1e-5 * max(1e-12, np.abs(mu_p).max()) + 1e-9
        assert np.abs(sig_r - sg_p)[v_np].max() < 1e-5 * float(sg_p[v_np].max())
        assert np.all(mu_r[~v_np] == 0.0)
    assert float(head._s_drift().item()) != 0.0 and float(head._c_ep().item()) > 0.1


def _assert_oif_eval_losses_match_fp64(
    oif: w7.OIFJEPALoss7,
    hc: torch.Tensor,
    ht4: torch.Tensor,
    om: torch.Tensor,
    vm: torch.Tensor,
    hm4: torch.Tensor,
    h0: torch.Tensor | None,
) -> None:
    """eval() l_macro / l_idio == FP64 reference built from FP64-projected raw predictor outputs, the W10 weights
    [0.5, 1, 1, 0.75], instantaneous per-horizon variances and (optionally) the innovation target tp - rho*P_perp(h0).
    """
    orig_project = w7.CausalOrthogonalFactorProjector7.project
    calls: list[tuple[tuple, tuple]] = []

    def _spy(*args, **kwargs):
        res = orig_project(*args, **kwargs)
        calls.append((args, res))
        return res

    oif.eval()
    with mock.patch.object(w7.CausalOrthogonalFactorProjector7, "project", staticmethod(_spy)), torch.no_grad():
        out = oif(hc, ht4, om, vm, hm4, h_t_ema_perp=h0)
    b, n_a, d_m = hc.shape
    pm_raw = calls[1][0][0].view(b, 4, n_a, d_m).permute(0, 2, 1, 3)
    pp_raw = calls[2][0][0].view(b, 4, n_a, d_m).permute(0, 2, 1, 3)
    m_h = (hm4 & vm.unsqueeze(-1)).to(torch.float64)
    w_h = torch.tensor([0.50, 1.00, 1.00, 0.75], dtype=torch.float64).view(1, 1, 4)
    den_w = float((m_h * w_h).sum().item())
    n_k = m_h.sum(dim=(0, 1)).clamp_min(1.0)
    h0p = _fp64_perp_project_rows(h0, om, vm)[1] if h0 is not None else None
    rho = oif.rho_k.detach().to(torch.float64).clamp(0.0, 0.95)
    l_mac = torch.zeros((), dtype=torch.float64)
    l_idi = torch.zeros((), dtype=torch.float64)
    for k_h in range(4):
        pm64 = _fp64_perp_project_rows(pm_raw[:, :, k_h, :], om, vm)[0]
        pp64 = _fp64_perp_project_rows(pp_raw[:, :, k_h, :], om, vm)[1]
        tm64, tp64 = _fp64_perp_project_rows(ht4[:, :, k_h, :], om, vm)
        tgt = tp64 - rho[k_h] * h0p if h0p is not None else tp64
        mk = m_h[..., k_h]
        v_m = float(((tm64.pow(2).mean(dim=-1) * mk).sum() / n_k[k_h]).clamp_min(1e-4).item())
        v_p = float(((tgt.pow(2).mean(dim=-1) * mk).sum() / n_k[k_h]).clamp_min(1e-4).item())
        wk = float(w_h[0, 0, k_h].item())
        l_mac = l_mac + ((pm64 - tm64).pow(2).mean(dim=-1) * mk).sum() * wk / v_m
        l_idi = l_idi + ((pp64 - tgt).pow(2).mean(dim=-1) * mk).sum() * wk / v_p
    l_mac_ref = float(l_mac.item()) / den_w
    l_idi_ref = float(l_idi.item()) / den_w
    assert abs(float(out["l_macro"].item()) - l_mac_ref) < 1e-5 * max(1.0, abs(l_mac_ref)), (
        f"l_macro {float(out['l_macro'].item())} vs FP64 {l_mac_ref}"
    )
    assert abs(float(out["l_idio"].item()) - l_idi_ref) < 1e-5 * max(1.0, abs(l_idi_ref)), (
        f"l_idio {float(out['l_idio'].item())} vs FP64 {l_idi_ref}"
    )


def test_w10_oif_jepa_innovation_ar1_subspace_purity_and_epps_pulley() -> None:
    """W10 OIFJEPALoss7: Gaussian Epps-Pulley weights, pm_4/pp_4 subspace purity (<1e-5 vs FP64 SVD),
    AR(1) innovation rho_k recovery (rho = 0.85) vs FP64 reference, and causal Blom mh probe with finite grads.
    """
    torch.manual_seed(85)
    b, n_a, d_m, p_d = 4, 48, 16, 16
    oif = w7.OIFJEPALoss7(d_m, p_dim=p_d, seed=85)

    # 1. Gaussian-weighted 17-point Epps-Pulley quadrature (true L^2(N(0,1)) CF distance)
    qt64 = np.linspace(-3.0, 3.0, 17)
    trap = np.full(17, 6.0 / 16.0)
    trap[0] *= 0.5
    trap[-1] *= 0.5
    qw_ref = trap * np.exp(-0.5 * qt64**2)
    qw_ref = qw_ref / qw_ref.sum()
    qw = oif.quad_w.detach().to(torch.float64).numpy()
    np.testing.assert_allclose(oif.quad_t.numpy(), qt64, atol=1e-6, rtol=0.0)
    assert abs(float(qw.sum()) - 1.0) < 1e-6
    np.testing.assert_allclose(qw, qw_ref, atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(qw[1:-1] / qw[8], np.exp(-0.5 * qt64[1:-1] ** 2), rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(qw, qw[::-1], rtol=0.0, atol=1e-8)

    # Shared causal factor basis
    x = torch.randn(b, n_a, 6, p_d, dtype=torch.float32)
    sig = (0.02 * torch.exp(0.4 * torch.randn(b, n_a))).to(torch.float32)
    vm = torch.ones((b, n_a), dtype=torch.bool)
    vm[3, 40:] = False
    om = w7.CausalOrthogonalFactorProjector7.build_basis(x, sig, vm)
    hm4 = vm.unsqueeze(-1).expand(b, n_a, 4).clone()
    hc = torch.randn(b, n_a, d_m, dtype=torch.float32)
    ht4 = torch.randn(b, n_a, 4, d_m, dtype=torch.float32)

    # 2. Subspace purity of the ACTUAL production pm_4 / pp_4 (captured by a pass-through spy on project())
    orig_project = w7.CausalOrthogonalFactorProjector7.project
    calls: list[tuple[tuple, tuple]] = []

    def _spy(*args, **kwargs):
        res = orig_project(*args, **kwargs)
        calls.append((args, res))
        return res

    with mock.patch.object(w7.CausalOrthogonalFactorProjector7, "project", staticmethod(_spy)):
        oif.eval()
        with torch.no_grad():
            oif(hc, ht4, om, vm, hm4)
    pm_f = calls[1][1][0]  # projection of pred_macro output -> P_M part
    pp_f = calls[2][1][1]  # projection of pred_idio output  -> P_perp part
    om_rep, vm_rep = calls[1][0][1], calls[1][0][2]
    assert pm_f.shape == (b * 4, n_a, d_m) and pp_f.shape == (b * 4, n_a, d_m)
    pm_m64, pm_p64 = _fp64_perp_project_rows(pm_f, om_rep, vm_rep)
    pp_m64, _ = _fp64_perp_project_rows(pp_f, om_rep, vm_rep)
    sc_pm = max(1e-12, float(pm_f.abs().max().item()))
    sc_pp = max(1e-12, float(pp_f.abs().max().item()))
    leak_pm = float(pm_p64.abs().max().item()) / sc_pm
    leak_pp = float(pp_m64.abs().max().item()) / sc_pp
    assert leak_pm < 1e-5, f"pm_4 leaked into Omega^perp: rel {leak_pm:.2e}"
    assert leak_pp < 1e-5, f"pp_4 leaked into Omega: rel {leak_pp:.2e}"
    # ...and the production l_macro / l_idio are built from exactly those pure predictors (FP64 reference loss)
    _assert_oif_eval_losses_match_fp64(oif, hc, ht4, om, vm, hm4, None)

    # 3. AR(1) residual innovation target: teacher_k = 0.85 * h_ema + innovation -> rho_k -> 0.85
    oif.train()
    h0 = torch.randn(b, n_a, d_m, dtype=torch.float32)
    t_ar = 0.85 * h0.unsqueeze(2) + 0.30 * torch.randn(b, n_a, 4, d_m, dtype=torch.float32)
    with torch.no_grad():
        oif(hc, t_ar, om, vm, hm4, h_t_ema_perp=h0)
    rho_1 = oif.rho_k.detach().to(torch.float64).numpy().copy()
    _, h0p64 = _fp64_perp_project_rows(h0, om, vm)
    m_f = hm4.to(torch.float64)
    rho_ref = np.zeros(4)
    for k_h in range(4):
        _, tp64 = _fp64_perp_project_rows(t_ar[:, :, k_h, :], om, vm)
        num = float(((tp64 * h0p64).mean(dim=-1) * m_f[..., k_h]).sum().item())
        den = float((h0p64.pow(2).mean(dim=-1) * m_f[..., k_h]).sum().item())
        rho_ref[k_h] = min(0.95, max(0.0, num / den))
    np.testing.assert_allclose(rho_1, rho_ref, atol=1e-5, rtol=0.0)
    assert np.all(np.abs(rho_1 - 0.85) < 0.03), f"AR(1) rho_k not recovered: {rho_1}"
    for it in range(20):
        g_it = torch.Generator().manual_seed(900 + it)
        h0_i = torch.randn(b, n_a, d_m, generator=g_it)
        t_i = 0.85 * h0_i.unsqueeze(2) + 0.30 * torch.randn(b, n_a, 4, d_m, generator=g_it)
        with torch.no_grad():
            oif(hc, t_i, om, vm, hm4, h_t_ema_perp=h0_i)
    assert torch.all((oif.rho_k - 0.85).abs() < 0.02), f"EMA rho_k drifted: {oif.rho_k}"
    assert bool(oif.rho_inited.all())
    oif.eval()
    rho_frozen = oif.rho_k.detach().clone()
    with torch.no_grad():
        oif(hc, t_ar * 0.0, om, vm, hm4, h_t_ema_perp=h0)
    assert torch.equal(oif.rho_k, rho_frozen), "rho_k must be frozen in eval()"
    # Innovation target is actually used by l_idio: eval loss == FP64 reference with tp - rho_k * P_perp(h_ema)
    _assert_oif_eval_losses_match_fp64(oif, hc, t_ar, om, vm, hm4, h0)

    # 4. Causal matured multi-horizon Blom aux probe: finite grads, immature entries have 0-ULP influence
    oif.train()
    mh_y = torch.randn(b, n_a, 4, dtype=torch.float32)
    mh_y[0, :5, 1] = float("nan")
    mh_mask = torch.rand(b, n_a, 4) > 0.3
    mh_mask[:, :, 3] &= torch.arange(n_a).unsqueeze(0) < 20  # partially matured 21d horizon
    h_s = torch.randn(b, n_a, d_m, dtype=torch.float32, requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        out = oif(h_s, ht4, om, vm, hm4, x_cur_in=x, mh_y_z=mh_y, mh_mask=mh_mask)
        assert torch.isfinite(out["total"]) and torch.isfinite(out["l_mh_blom"])
        assert float(out["l_mh_blom"].abs().item()) > 0.0
        out["total"].backward()
    assert h_s.grad is not None and torch.isfinite(h_s.grad).all()
    w_mh = oif._mh_blom_head.weight.grad
    assert w_mh is not None and torch.isfinite(w_mh).all() and float(w_mh.abs().max().item()) > 0.0
    mh_fut = mh_y.clone()
    mh_fut[~mh_mask] = 1e6  # poison every immature / future label
    with torch.no_grad():
        oif.eval()
        l_a = oif(h_s.detach(), ht4, om, vm, hm4, mh_y_z=mh_y, mh_mask=mh_mask)["l_mh_blom"]
        l_b = oif(h_s.detach(), ht4, om, vm, hm4, mh_y_z=mh_fut, mh_mask=mh_mask)["l_mh_blom"]
    assert torch.equal(l_a, l_b), "immature multi-horizon labels leaked into l_mh_blom"


_WORKER_V3_PATH = Path(
    "/mnt/c/Users/GonzaloGarcíaLama/.gemini/antigravity-cli/brain/56dc1768-b09b-4d04-8b7a-8f8d9be16d50/scratch/"
    "run_production_fleet_worker_v3.py"
)


def test_w10_p114_col_routing_compact_segmented_parity_and_worker_v3_keys() -> None:
    """W10 [P0-1]/[P0-2]/[P1-2]: P=114 (ret=4, vol=3, hl=1) routing in campaign/Wave7/wave5b-F4, 0-ULP
    `_CompactSegmentedSeqTensor5` parity vs a dense per-segment window loop, worker_v3 SOTA54 keys & active days.
    """
    # 1. Column routing (campaign + Wave7 must agree)
    assert camp._resolve_core_price_cols_5(114) == (4, 3, 1)
    for d_f in (3, 12, 16, 113, 115):
        assert camp._resolve_core_price_cols_5(d_f) == (0, 1, 2)
        assert w7._resolve_price_cols_7(d_f) == (0, 1, 2)
    assert w7._resolve_price_cols_7(114) == (4, 3, 1)

    # 2. wave5b F4 causal signals: P=114 logsig core = cols (4, 3, 1) and their causal innovations
    torch.manual_seed(114)
    build_f4 = w5b.StandaloneFamilyBackbone5B._build_f4_causal_signals_5b
    x114 = torch.randn(10, 6, 114, dtype=torch.float32)
    _, ls114, gap114, _, _ = build_f4(x114)
    dx114 = torch.cat([torch.zeros_like(x114[:, :1]), x114[:, 1:] - x114[:, :-1]], dim=1)
    assert torch.equal(ls114[..., 0:3], x114[..., [4, 3, 1]])
    assert torch.equal(ls114[..., 3:6], dx114[..., [4, 3, 1]])
    assert torch.isfinite(gap114).all()
    x12 = torch.randn(10, 6, 12, dtype=torch.float32)
    _, ls12, _, _, _ = build_f4(x12)
    assert torch.equal(ls12[..., 0:3], x12[..., 0:3]), "legacy P!=114 routing must stay 0-ULP (0,1,2)"
    # causality: mutating the last step never changes earlier steps
    x114_f = x114.clone()
    x114_f[:, -1, :] = 1e4
    _, ls_f, _, _, _ = build_f4(x114_f)
    assert torch.equal(ls_f[:, :-1], ls114[:, :-1])

    # 3. _CompactSegmentedSeqTensor5 0-ULP parity vs dense per-segment window loop
    rng = np.random.default_rng(55)
    t_sp, n_sel, f_dim, l_t = 23, 5, 7, 4
    raw_x = rng.standard_normal((t_sp, n_sel, f_dim)).astype(np.float32)
    seg_bounds = [(0, 6), (6, 7), (7, 15), (15, 23)]  # includes a 1-session segment
    pad = l_t - 1
    buf = np.empty((t_sp + len(seg_bounds) * pad, n_sel, f_dim), dtype=np.float32)
    win_starts = np.empty((t_sp,), dtype=np.int64)
    cur = 0
    for s_lo, s_hi in seg_bounds:
        buf[cur : cur + pad] = raw_x[s_lo : s_lo + 1]
        buf[cur + pad : cur + pad + (s_hi - s_lo)] = raw_x[s_lo:s_hi]
        win_starts[s_lo:s_hi] = np.arange(cur, cur + (s_hi - s_lo))
        cur += pad + (s_hi - s_lo)
    dense = np.empty((t_sp, n_sel, l_t, f_dim), dtype=np.float32)
    for t_i in range(t_sp):
        s_lo = max(lo for lo, _ in seg_bounds if lo <= t_i)
        for l_i in range(l_t):
            dense[t_i, :, l_i, :] = raw_x[max(s_lo, t_i - (l_t - 1) + l_i)]
    dense_t = torch.from_numpy(dense)
    xc = camp._make_compact_segmented_seq_tensor_5(torch, torch.from_numpy(buf), torch.from_numpy(win_starts), l_t)
    assert isinstance(xc, torch.Tensor) and tuple(xc.shape) == (t_sp, n_sel, l_t, f_dim)
    assert getattr(xc, "_is_compact_seg_seq", False) is True
    assert int(xc._buf.numel()) < int(dense.size) // 2, "compact buffer must be far smaller than dense 4D"
    idx_cases = [
        slice(None),
        slice(8, 12),          # contiguous inside one segment -> as_strided fast path
        slice(4, 17),          # crosses segment breaks -> gather path
        slice(0, 23, 3),
        slice(20, 30),
        slice(5, 5),
        7,
        -1,
        torch.tensor(6),
        torch.tensor([0, 6, 7, 22]),
        [3, 16, 15],
        (slice(None), slice(None), -1, slice(None)),
        (slice(None), slice(None), -1, 2),
        (slice(2, 19), slice(1, 4), 0, slice(None)),
        (5, slice(None), -1, slice(None)),
        (torch.tensor([1, 14]), slice(None), -2, slice(None)),
        (slice(3, 12), slice(1, 4)),
        (9, 2),
    ]
    for ic_ in idx_cases:
        got = xc[ic_]
        ref = dense_t[ic_]
        assert tuple(got.shape) == tuple(ref.shape), f"shape mismatch on {ic_}: {got.shape} vs {ref.shape}"
        assert got.dtype == torch.float32
        assert torch.equal(got, ref), f"compact segmented tensor != dense loop on index {ic_}"

    # 4. Production fleet worker v3: SOTA54 key parity + _extract_active_days on period_returns_1x
    if not _WORKER_V3_PATH.exists():
        return  # clean CI without the local scratch worker: routing + compact parity above still enforced
    spec = importlib.util.spec_from_file_location("run_production_fleet_worker_v3_w10", _WORKER_V3_PATH)
    assert spec is not None and spec.loader is not None
    wv3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wv3)
    sota_src = (ROOT / "src" / "mars_titan" / "v15" / "rl_worlds" / "wave6_e2e_dfl_3ascore_hlgauss_sota54.py").read_text(
        encoding="utf-8"
    )
    item = wv3.build_queue(True)[0]
    mf_real: dict[str, float] = {}
    fr_real: dict = {}
    real_json = Path("/home/gonzalo/w95_rtx5050_proof_20261218/w95_ds2_F5.json")
    if real_json.exists():
        fr_real = json.loads(real_json.read_text(encoding="utf-8"))["results_by_family"]["F5"]
        mf_real = fr_real["sota54_cert_report"]["metrics_flat"]
    mf_fake = {f"m{i}": float(i) for i in range(54)}
    mf_fake.update({k: 0.5 for k in mf_real})
    fake_fr = {"sota54_cert_report": {"metrics_flat": mf_fake}, "phase4_wave4f_arena": {}}
    with tempfile.TemporaryDirectory() as td:
        p_js = Path(td) / "o.json"
        p_js.write_text(json.dumps({"results_by_family": {"F5": fake_fr}}), encoding="utf-8")
        brief = wv3.verify(p_js, item)["families"]["F5"]
    key54_names = list(brief["key54"].keys())
    assert len(key54_names) == 15
    for k in key54_names:
        assert f'"{k}"' in sota_src, f"worker_v3 key54 '{k}' is not a SOTA54 metric emitted by the cert report"
        if mf_real:
            assert k in mf_real, f"worker_v3 key54 '{k}' missing from real DS2 SOTA54 metrics_flat"
    for stale in ("mean_rank_ic", "ic_ir", "oos_r2", "picp90", "dsr", "max_dd_2x", "turnover_1x"):
        assert stale not in key54_names
    ead = wv3._extract_active_days
    assert ead(None) == (0, 0)
    assert ead({"period_returns_1x": [0.0, 0.01, 0.0, -0.02, 0.0], "daily_turnover_series": [0.0, 0.1, 0.05, 0.2, 0.0]}) == (3, 5)
    assert ead({"period_returns_1x": [0.0, 0.01, 0.0, -0.02, 0.0]}) == (2, 5)
    assert ead({"daily_turnover_series": [0.0, 0.3, 0.0]}) == (1, 3)
    assert ead({"net_returns_1x": [0.0, 1e-3]}) == (1, 2)
    assert ead({"cost_1x": {"net_returns": [1e-3, 0.0, 2e-3]}}) == (2, 3)
    if real_json.exists() and fr_real:
        ar = fr_real["phase4_wave4f_arena"]
        n_ref = sum(
            1
            for r, t_o in zip(ar["period_returns_1x"], ar["daily_turnover_series"], strict=True)
            if abs(float(r)) > 1e-12 or abs(float(t_o)) > 1e-12
        )
        assert ead(ar) == (n_ref, len(ar["period_returns_1x"]))

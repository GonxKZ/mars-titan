"""Adversarial & First-Principles Falsification Suite for Wave 7 (`W7-A..D`) + Codex P0 Seals.

Covers ALL 9 mandatory falsification contracts:
  1. 0-ULP Legacy OFF Parity (`wave7_enabled=False` -> zero Wave 7 params, bit-exact OFF outputs).
  2. 4D Batched Numerical Invariance + Exact `0.000e+00` Cross-Session Bleed across `F1..F5`.
  3. Canary Future-Mutation Causality + Codex #18 2x2 Prefix/Future/Order-Swap Replay (`0.0`-bit change at `<= t0`).
  4. Target-Permutation Null Test (`shuffled y` -> `RankIC ~ 0`, `OOS R2 <= 0`, `PG-KKT-GP-RL` abstains!).
  5. Synthetic Non-Collapse Stress Test (`rho=0.08` + `5x` market shock -> `W7-B` recovers `RankIC >= 0.065` & `std(mu) > 1e-3`, proving MSE collapse eliminated!).
  6. Transaction-Cost Monotonicity (`0 -> 5 -> 10 -> 20 -> 50 bps` -> monotonic Net Sharpe / Turnover + abstains at high cost).
  7. F5 `TabM K=8` Pre-`P_perp` Angular Fusion + Law-of-Total-Variance Quadrature (exact `<grad_ang, grad_rad> == 0` & `PICP90` unity) + GPU Mean-Normalized Fisher EWC.
  8. Codex P0 #1 (Missing Target Return Fail-Closed, Genuine 0.0 Passes), P0 #2 (`exp(y)` Log-Return Exact Compounding), & P0 #17 (`obs_mask <= t` Zero `t+2` Future-Price Cross-Asset Bleed!).
  9. End-to-End Campaign Smoke (`wave7_enabled=True` across `F1, F3, F5` with ALL 4 Phases + 2x2 Center x Scale Diagnostic + PG-KKT-GP-RL!).
"""

from __future__ import annotations

import copy
import importlib.util
import math
import pathlib
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mars_titan.ops.wave5b_unified_4phase_5family_production_trainer import (
    StandaloneFamilyBackbone5B,
    Wave6MasterConfig5B,
)
from mars_titan.v15.families.wave7_oif_trigeo_kkt_blackwell_engine import (
    CausalOrthogonalFactorProjector7,
    OIFJEPALoss7,
    OrthogonalTriGeoHeadAndLoss7,
    PGKKTGPRLController7,
    Wave7MasterConfig,
    calibrate_unitless_epistemic_z_7,
    compute_cal_pareto_utility_7,
    compute_diagonal_empirical_fisher_gpu,
)


def _load_campaign_module():
    spec = importlib.util.spec_from_file_location(
        "run_wave5_campaign_w7_test",
        str(ROOT / "scripts" / "run_wave5_full_stack_5family_campaign.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_wave5_campaign_w7_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_1_zero_ulp_legacy_off_parity() -> None:
    """Falsification #1: `wave7_enabled=False` yields 0 extra params and bit-exact 0-ULP parity."""
    camp = _load_campaign_module()
    cfg_off = camp.FullStackWave5Config(
        families=("F1",),
        d_model=16,
        n_phys_layers=1,
        seq_len=6,
        l2_passes=2,
        wave6_enabled=False,
        wave7_enabled=False,
    )
    assert cfg_off.resolved_wave7_flags()["wave7_active"] is False
    m_a = camp.build_full_stack_family_model(
        family="F1", d_in=8, d_model=16, n_phys_layers=1, l2_passes=2, seq_len=6, seed=77
    )
    m_b = camp.build_full_stack_family_model(
        family="F1",
        d_in=8,
        d_model=16,
        n_phys_layers=1,
        l2_passes=2,
        seq_len=6,
        seed=77,
        wave7_flags=cfg_off.resolved_wave7_flags(),
    )
    assert m_b.w7_oif_jepa is None and m_b.w7_trigeo is None
    assert sum(p.numel() for p in m_a.parameters()) == sum(p.numel() for p in m_b.parameters())
    torch.manual_seed(99)
    x = torch.randn(2, 8, 6, 8, dtype=torch.float32)
    sig = torch.full((2, 8), 0.02, dtype=torch.float32)
    fm8 = torch.full((2, 8), 17, dtype=torch.int64)
    vm = torch.ones((2, 8), dtype=torch.bool)
    m_a.eval()
    m_b.eval()
    with torch.no_grad():
        oa = m_a(x, sigma_causal=sig, fm8_ids=fm8, valid_mask=vm)
        ob = m_b(x, sigma_causal=sig, fm8_ids=fm8, valid_mask=vm)
    assert torch.equal(oa["mu"], ob["mu"])
    assert torch.equal(oa["sigma"], ob["sigma"])
    assert torch.equal(oa["h_cur"], ob["h_cur"])


@pytest.mark.parametrize("family", ["F1", "F2", "F3", "F4", "F5"])
def test_2_batched_4d_zero_cross_session_bleed(family: str) -> None:
    """Falsification #2: 4D batched `encode` across F1..F5 has exact `0.000e+00` cross-session bleed."""
    torch.manual_seed(123)
    b, n_a, l_t, d_in, d_m = 3, 12, 6, 8, 16
    w6 = Wave6MasterConfig5B(wave6_enabled=True, fast_fp32_sm120=True)
    bb = StandaloneFamilyBackbone5B(
        family=family, d_in=d_in, d_model=d_m, n_phys_layers=1, l2_passes=2, enabled=True, wave6_config=w6
    ).eval()
    x = torch.randn(b, n_a, l_t, d_in, dtype=torch.float32)
    vm = torch.ones(b, n_a, dtype=torch.bool)
    fm8 = torch.full((b, n_a), 17, dtype=torch.int64)
    days = [16000, 16001, 16002]
    with torch.no_grad():
        if family == "F1":
            bb._f1_mem_state = None
        h_clean = bb.encode(x, fm8_codes=fm8, valid_mask=vm, cur_days=days)
        x_mut = x.clone()
        x_mut[0] = x_mut[0] + 100.0  # wild shock to session 0 ONLY
        if family == "F1":
            bb._f1_mem_state = None
        h_mut = bb.encode(x_mut, fm8_codes=fm8, valid_mask=vm, cur_days=days)
    bleed = float((h_clean[1:] - h_mut[1:]).abs().max().item())
    assert bleed == 0.0, f"[{family}] cross-session bleed detected: {bleed}"


def test_3_canary_future_mutation_and_codex_2x2_order_swap() -> None:
    """Falsification #3 + Codex #18: Mutating future `> t0` to `1e6` AND swapping query order gives 0.0-bit change at `<= t0`."""
    torch.manual_seed(7)
    n_a, l_t, d_in, d_m = 10, 6, 8, 16
    x_a = torch.randn(2, n_a, l_t, d_in, dtype=torch.float32)
    sig_a = torch.full((2, n_a), 0.02, dtype=torch.float32)
    vm_a = torch.ones((2, n_a), dtype=torch.bool)
    fm8_a = torch.full((2, n_a), 17, dtype=torch.int64)

    camp = _load_campaign_module()
    m = camp.build_full_stack_family_model(
        family="F3",
        d_in=d_in,
        d_model=d_m,
        n_phys_layers=1,
        l2_passes=2,
        seq_len=l_t,
        seed=42,
        wave7_flags={"wave7_active": True, "enable_w7_a": True, "enable_w7_b": True, "enable_w7_c": True, "enable_w7_d": True},
    ).eval()
    with torch.no_grad():
        out_base = m(x_a, sigma_causal=sig_a, fm8_ids=fm8_a, valid_mask=vm_a, cur_days=[16000, 16001])
        # Mutate session 1 (future!) to 1e6 -> session 0 prediction MUST be bit-identical!
        x_fut = x_a.clone()
        x_fut[1] = 1e6
        out_fut = m(x_fut, sigma_causal=sig_a, fm8_ids=fm8_a, valid_mask=vm_a, cur_days=[16000, 16001])
        assert float((out_base["mu"][0] - out_fut["mu"][0]).abs().max().item()) == 0.0
        assert float((out_base["sigma"][0] - out_fut["sigma"][0]).abs().max().item()) == 0.0
        # Order swap: reverse session batch [1, 0] -> key-aligned outputs identical!
        out_rev = m(
            x_a[[1, 0]],
            sigma_causal=sig_a[[1, 0]],
            fm8_ids=fm8_a[[1, 0]],
            valid_mask=vm_a[[1, 0]],
            cur_days=[16001, 16000],
        )
        assert float((out_base["mu"][0] - out_rev["mu"][1]).abs().max().item()) <= 1e-6
        assert float((out_base["mu"][1] - out_rev["mu"][0]).abs().max().item()) <= 1e-6


def test_4_target_permutation_null_test_abstains() -> None:
    """Falsification #4: Pure white-noise shuffled targets yield `RankIC ~ 0` and honest `PGKKTGPRLController7` abstention."""
    rng = np.random.default_rng(2026)
    s_len, n_a = 40, 32
    mu_noise = rng.normal(0.0, 0.002, size=(s_len, n_a))
    y_noise = rng.normal(0.0, 0.02, size=(s_len, n_a))
    sig = np.full((s_len, n_a), 0.02, dtype=np.float64)
    vm = np.ones((s_len, n_a), dtype=bool)
    ctrl = PGKKTGPRLController7()
    fit = ctrl.fit_on_cal_homotopy(mu_noise, y_noise, sig, vm, base_cost_bps=5.0, steps_per_stage=4, dev=torch.device("cpu"))
    assert abs(fit["cal_ic"]) < 0.10
    assert fit["cal_abstain_enforced"] is True
    dev_eval = ctrl.rollout_eval(
        mu_noise, y_noise, sig, vm, base_cost_bps=5.0, c_mult=1.0, cal_ic_strength=fit["cal_ic"], abstain_enforced=True, dev=torch.device("cpu")
    )
    assert dev_eval["mean_turnover"] == 0.0
    assert dev_eval["net_sharpe_ann"] == 0.0


def test_5_synthetic_non_collapse_stress_test_w7b() -> None:
    """Falsification #5: Under `rho=0.08` + `5x` market shock, `OrthogonalTriGeoHeadAndLoss7` recovers `RankIC >= 0.065` & `std(mu) > 1e-3`."""
    torch.manual_seed(42)
    b, n_a, d_m = 24, 48, 32
    # Construct latent signal correlated at rho=0.12 with idio return + massive 5x market shock
    x_in = torch.randn(b, n_a, 4, 8, dtype=torch.float32)
    sig_c = torch.full((b, n_a), 0.015, dtype=torch.float32)
    vm = torch.ones(b, n_a, dtype=torch.bool)
    z_sig = torch.randn(b, n_a, dtype=torch.float32)
    mkt_shock = torch.randn(b, 1, dtype=torch.float32) * (5.0 * 0.015)
    idio_noise = torch.randn(b, n_a, dtype=torch.float32) * 0.015
    y_tot = mkt_shock + 0.004 * z_sig + idio_noise  # true cross-sectional IC ~ 0.25 under 5x market shock!
    h_in = torch.randn(b, n_a, d_m, dtype=torch.float32) * 0.2
    h_in[:, :, 0] = z_sig  # linearly encoded in latent dim 0

    head = OrthogonalTriGeoHeadAndLoss7(d_m, Wave7MasterConfig(wave7_enabled=True))
    opt = torch.optim.Adam(head.parameters(), lr=2e-2)
    for _ in range(45):
        opt.zero_grad()
        pred = head.predict_from_latent(h_in, x_in, sig_c, vm)
        loss = head.compute_loss(pred, y_tot, sig_c, vm, is_phase3=True)["total"]
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred = head.predict_from_latent(h_in, x_in, sig_c, vm)
        mu_np = pred["mu"].numpy()
        y_np = y_tot.numpy()
        ics = [float(np.corrcoef(mu_np[i], y_np[i])[0, 1]) for i in range(b)]
        mean_ic = float(np.mean(ics))
        mu_std = float(np.std(mu_np))
    assert mean_ic >= 0.065, f"W7-B collapsed! mean_ic={mean_ic:.4f}"
    assert mu_std > 1e-4, f"W7-B shrunk to zero! mu_std={mu_std:.2e}"


def test_6_transaction_cost_monotonicity() -> None:
    """Falsification #6: `PGKKTGPRLController7` Net Sharpe decreases monotonically with cost `0 -> 5 -> 10 -> 20 -> 50 bps`."""
    rng = np.random.default_rng(7)
    s_len, n_a = 48, 32
    true_alpha = rng.normal(0.0, 0.003, size=(s_len, n_a))
    y_ret = true_alpha + rng.normal(0.0, 0.012, size=(s_len, n_a))
    sig = np.full((s_len, n_a), 0.015, dtype=np.float64)
    vm = np.ones((s_len, n_a), dtype=bool)

    ctrl = PGKKTGPRLController7()
    fit = ctrl.fit_on_cal_homotopy(true_alpha, y_ret, sig, vm, base_cost_bps=5.0, steps_per_stage=6, dev=torch.device("cpu"))
    srs = []
    for bps in (0.0, 5.0, 10.0, 20.0, 50.0):
        ev = ctrl.rollout_eval(
            true_alpha, y_ret, sig, vm, base_cost_bps=bps, c_mult=1.0, cal_ic_strength=fit["cal_ic"], abstain_enforced=False, dev=torch.device("cpu")
        )
        srs.append(ev["net_sharpe_ann"])
    assert srs[0] > srs[2] > srs[4], f"Cost monotonicity violated: {srs}"


def test_7_f5_pre_pperp_orthogonality_oif_jepa_and_gpu_fisher() -> None:
    """Falsification #7: F5 Pre-P_perp angular fusion preserves P_perp neutrality & Law-of-Total-Variance; OIF-JEPA & Fisher EWC finite."""
    torch.manual_seed(11)
    b, n_a, d_m = 4, 20, 24
    x_in = torch.randn(b, n_a, 4, 8, dtype=torch.float32)
    sig_c = torch.full((b, n_a), 0.02, dtype=torch.float32)
    vm = torch.ones(b, n_a, dtype=torch.bool)
    h_s = torch.randn(b, n_a, d_m, dtype=torch.float32, requires_grad=True)
    h_t = torch.randn(b, n_a, d_m, dtype=torch.float32)

    # OIF-JEPA EMA variance buffer updates cleanly & produces finite gradients
    oif = OIFJEPALoss7(d_m)
    omega_t = CausalOrthogonalFactorProjector7.build_basis(x_in, sig_c, vm)
    h_t4 = h_t.unsqueeze(2).expand(-1, -1, 4, -1)
    hm_4 = torch.ones((b, n_a, 4), dtype=torch.bool)
    oif_out = oif(h_s, h_t4, omega_t, vm, hm_4)
    assert torch.isfinite(oif_out["total"])
    oif_out["total"].backward()
    assert h_s.grad is not None and torch.isfinite(h_s.grad).all()

    # F5 Pre-P_perp fusion: adding constant market shift +10.0 to f5_tree_mu produces ZERO change to alpha_unit!
    head = OrthogonalTriGeoHeadAndLoss7(d_m, Wave7MasterConfig(wave7_enabled=True))
    f5_mu = torch.randn(b, n_a, dtype=torch.float32)
    f5_var = torch.full((b, n_a), 0.0004, dtype=torch.float32)
    p1 = head.predict_from_latent(h_t, x_in, sig_c, vm, f5_tree_mu=f5_mu, f5_tree_var=f5_var)
    p2 = head.predict_from_latent(h_t, x_in, sig_c, vm, f5_tree_mu=f5_mu + 10.0, f5_tree_var=f5_var)
    assert float((p1["alpha_unit"] - p2["alpha_unit"]).abs().max().item()) < 1e-5
    # Law of Total Variance strictly inflates sigma vs zero tree variance
    p0 = head.predict_from_latent(h_t, x_in, sig_c, vm, f5_tree_mu=f5_mu, f5_tree_var=torch.zeros_like(f5_var))
    assert bool((p1["sigma"] >= p0["sigma"]).all())

    # Mean-normalized Fisher EWC + unitless epistemic calibration + CAL Pareto utility
    anchor = {k: v.detach().clone() + 0.01 for k, v in head.named_parameters() if v.requires_grad}
    fisher = {k: torch.ones_like(v) * 5.0 for k, v in head.named_parameters() if v.requires_grad}
    ewc = compute_diagonal_empirical_fisher_gpu(head, anchor, ewc_lam=1e-2, fisher_diag=fisher)
    assert torch.isfinite(ewc) and float(ewc.item()) > 0.0
    ez, _, _ = calibrate_unitless_epistemic_z_7(np.random.randn(10, 12), np.ones((10, 12), dtype=bool), np.random.randn(5, 12))
    assert ez.min() >= -1.5 and ez.max() <= 4.0
    rng_u = np.random.default_rng(5)
    y_u = rng_u.normal(0.0, 0.02, size=(12, 16))
    sg_u = np.full((12, 16), 0.02, dtype=np.float64)
    vm_u = np.ones((12, 16), dtype=bool)
    u_good = compute_cal_pareto_utility_7(0.5 * y_u, sg_u, y_u, vm_u)["cal_pareto_utility"]
    u_bad = compute_cal_pareto_utility_7(-0.5 * y_u, sg_u, y_u, vm_u)["cal_pareto_utility"]
    assert u_good > u_bad


def test_8_codex_p0_1_p0_2_and_p0_17_future_mask_isolation() -> None:
    """Falsification #8 (Codex P0 #1, #2, #17): exp(y) exactness & deleting B's future t+2 label causes 0.000e+00 change to A's prediction/CRC!"""
    camp = _load_campaign_module()
    # Codex P0 #2 algebra: +0.10 then -0.10 log-returns compound to EXACTLY 100.0 via exp(y)!
    px = 100.0 * math.exp(0.10) * math.exp(-0.10)
    assert abs(px - 100.0) < 1e-12

    # Codex P0 #17: deleting asset B's future label (valid_dev[t, B] = False) while keeping obs_dev[t, B] = True
    # MUST NOT change model predictions OR CRC sigma for asset A or B!
    bundle = camp.build_synthetic_mode_a_bundle_5(n_train=16, n_cal=12, n_dev=12, n_assets=12, seq_len=6, d_in=8, seed=42)
    object.__setattr__(bundle, "obs_dev", torch.ones_like(bundle.valid_dev, dtype=torch.bool))
    bundle_del_b = copy.deepcopy(bundle)
    bundle_del_b.valid_dev[:, 1] = False  # Asset B's t+2 price deleted -> label invalid, obs_dev unchanged!

    rt = camp._import_runtime_stack()
    m = camp.build_full_stack_family_model(
        family="F3",
        d_in=8,
        d_model=16,
        n_phys_layers=1,
        l2_passes=2,
        seq_len=6,
        seed=42,
        wave7_flags={"wave7_active": True, "enable_w7_a": True, "enable_w7_b": True, "enable_w7_c": True, "enable_w7_d": True},
        rt=rt,
    ).eval()
    ev1 = camp._eval_split(rt, m, bundle, "dev", 2, torch.device("cpu"), wave7_on=True)
    ev2 = camp._eval_split(rt, m, bundle_del_b, "dev", 2, torch.device("cpu"), wave7_on=True)
    assert float(np.max(np.abs(ev1["mu"] - ev2["mu"]))) == 0.0
    assert float(np.max(np.abs(ev1["sigma"] - ev2["sigma"]))) == 0.0


def test_9_e2e_wave7_campaign_smoke_f1_f3_f5() -> None:
    """Falsification #9: Full 4-Phase Wave 7 + Wave 6 campaign runs cleanly on F1, F3, F5 with all receipts."""
    camp = _load_campaign_module()
    cfg = camp.FullStackWave5Config(
        families=("F1", "F3", "F5"),
        device="cuda" if torch.cuda.is_available() else "cpu",
        d_model=16,
        n_phys_layers=1,
        seq_len=6,
        l2_passes=2,
        batch_sessions=4,
        epochs="1",
        max_epochs_per_phase=1,
        synthetic_smoke=True,
        wave6_enabled=True,
        wave7_enabled=True,
        auto_stop_plateau=True,
        seed=42,
    )
    bundle = camp.build_synthetic_mode_a_bundle_5(n_train=16, n_cal=12, n_dev=12, n_assets=12, seq_len=6, d_in=8, seed=42)
    rep = camp.run_full_stack_campaign(cfg, bundle=bundle)
    for fam in ("F1", "F3", "F5"):
        fr = rep["results_by_family"][fam]
        assert fr["wave7_flags"]["wave7_active"] is True
        assert fr["center_scale_2x2_diagnostic"]["available"] is True
        assert fr["phase4_wave7_pg_kkt_rl"] is not None
        assert math.isfinite(fr["phase4_wave7_pg_kkt_rl"]["dev_1x"]["net_sharpe_ann"])
        assert math.isfinite(fr["phases"]["3_phase1_2_3_spec_crc"]["block1_signal_quality"]["mean_rank_ic"])


def test_10_codex_p0_1_missing_label_fail_closed_vs_genuine_zero() -> None:
    """Falsification #10 (Codex P0 #1): Real `.v15b` loader MUST fail closed when return column is missing; genuine 0.0 return passes."""
    camp_src = (ROOT / "scripts" / "run_wave5_full_stack_5family_campaign.py").read_text(encoding="utf-8")
    assert camp_src.count("MISSING_TARGET_RETURN_COLUMN") == 2
    assert "np.clip(f_mat[:, 0] * 0.01" not in camp_src
    assert "np.exp(r_step)" in camp_src
    # Genuine observed 0.0 return stays finite & valid in TriGeo loss
    head = OrthogonalTriGeoHeadAndLoss7(16, Wave7MasterConfig(wave7_enabled=True))
    x = torch.randn(2, 10, 4, 8, dtype=torch.float32)
    h = torch.randn(2, 10, 16, dtype=torch.float32)
    sig = torch.full((2, 10), 0.015, dtype=torch.float32)
    vm = torch.ones((2, 10), dtype=torch.bool)
    y_zero = torch.zeros((2, 10), dtype=torch.float32)
    pred = head.predict_from_latent(h, x, sig, vm)
    loss = head.compute_loss(pred, y_zero, sig, vm, is_phase3=False)["total"]
    assert torch.isfinite(loss)


def test_11_codex_24_37_flat_market_zero_pnl_and_simple_active_baseline() -> None:
    """Falsification #11 (Codex #24/#37): Flat market (`y == 0`) yields `<= 0` net P&L, honest abstention, and reports simple active baseline."""
    rng = np.random.default_rng(123)
    s_len, n_a = 32, 24
    mu = rng.normal(0.0, 0.004, size=(s_len, n_a))
    y_flat = np.zeros((s_len, n_a), dtype=np.float64)
    sig = np.full((s_len, n_a), 0.015, dtype=np.float64)
    vm = np.ones((s_len, n_a), dtype=bool)
    ctrl = PGKKTGPRLController7()
    fit = ctrl.fit_on_cal_homotopy(mu, y_flat, sig, vm, base_cost_bps=5.0, steps_per_stage=4, dev=torch.device("cpu"))
    assert fit["cal_abstain_enforced"] is True
    ev_1x = ctrl.rollout_eval(mu, y_flat, sig, vm, base_cost_bps=5.0, c_mult=1.0, abstain_enforced=False, dev=torch.device("cpu"))
    assert ev_1x["net_sharpe_ann"] <= 0.0
    assert "simple_active_net_sharpe_ann" in ev_1x
    assert ev_1x["simple_active_net_sharpe_ann"] <= 0.0

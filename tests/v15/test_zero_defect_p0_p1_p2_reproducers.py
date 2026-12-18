"""Hostile RED->GREEN reproducer suite for ALL remaining P0, P1, and P2 bugs.

Every test in this file was first executed BEFORE any fix (proving 9/9 RED failures
on the original code so no bug is merely masked), then verified 9/9 GREEN after
root-cause fixes across `per_stock_instant_forecast.py`, `wave3c_baremetal_turbo`
and `run_wave5_full_stack_5family_campaign.py`.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_wave5_full_stack_5family_campaign as camp  # noqa: E402

from mars_titan.ops.wave3c_baremetal_turbo_v15b_and_profiler import (  # noqa: E402
    NVMLTelemetrySampler,
)
from mars_titan.v15.per_stock_instant_forecast import (  # noqa: E402
    DecisionAction,
    PerStockInstantForecastAdapter,
    audit_multihorizon_coherence,
    per_stock_instant_forecast_loss,
)


def test_p0_a_skewed_excursion_mean_vs_q90_decoupled_and_elicited() -> None:
    """Codex #3 (P0): right-skewed excursion (95% 0.0, 5% 20.0 -> mean=1.0, q50=q90=0.0).

    The adapter MUST:
      1) Expose `adverse_excursion_median` & `favorable_excursion_median` with `q90 >= median`.
      2) Decouple `adverse_excursion_expected` (true mean) from `q90` so `mean > q90` is
         mathematically representable and elicited via strictly mean-proper squared error!
    """
    torch.manual_seed(7)
    adapter = PerStockInstantForecastAdapter(
        in_dim=8,
        family_id="F1",
        horizons=("15m", "1h"),
        hidden_dim=16,
        enabled=True,
    )
    opt = torch.optim.Adam(adapter.parameters(), lr=5e-2)

    # Constant input: 95% zeros, 5% twenty => mean = 1.0, q50 = 0.0, q90 = 0.0
    n_batch = 200
    x = torch.ones((n_batch, 8), dtype=torch.float32) * 0.25
    y_ret = torch.zeros((n_batch, 2), dtype=torch.float64)
    y_mae = torch.zeros((n_batch, 2), dtype=torch.float64)
    y_mae[:10, :] = 20.0  # exactly 5% = 20.0 -> exact mean = 1.0, exact q90 = 0.0!
    y_mfe = y_mae.clone()
    fp_outcome = torch.zeros((n_batch,), dtype=torch.long)  # 0 = survive/censored
    fp_hit_step = torch.zeros((n_batch,), dtype=torch.long)

    for _ in range(300):
        opt.zero_grad()
        out = adapter(x)
        loss = per_stock_instant_forecast_loss(
            out,
            fp_outcome=fp_outcome,
            fp_hit_step=fp_hit_step,
            realized_returns=y_ret,
            realized_mae=y_mae,
            realized_mfe=y_mfe,
            w_fp=0.0,
            w_return=0.0,
            w_uncertainty=0.0,
            w_excursion=1.0,
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        out = adapter(x[:1])

    assert hasattr(out, "adverse_excursion_median"), "Missing explicit adverse_excursion_median"
    assert hasattr(out, "favorable_excursion_median"), "Missing explicit favorable_excursion_median"
    assert torch.all(out.adverse_excursion_upper_q90 + 1e-12 >= out.adverse_excursion_median)
    assert torch.all(out.favorable_excursion_upper_q90 + 1e-12 >= out.favorable_excursion_median)
    mae_mean_h0 = float(out.adverse_excursion_expected[0, 0].item())
    mae_q90_h0 = float(out.adverse_excursion_upper_q90[0, 0].item())
    mae_med_h0 = float(out.adverse_excursion_median[0, 0].item())
    assert mae_mean_h0 > 0.65, (
        f"Expected MAE failed to learn population mean=1.0: got {mae_mean_h0:.4f}"
    )
    assert mae_q90_h0 < 0.25, f"q90 MAE should stay near 0.0 on 95% zeros: got {mae_q90_h0:.4f}"
    assert mae_med_h0 < 0.15, f"median MAE should stay near 0.0 on 95% zeros: got {mae_med_h0:.4f}"
    assert mae_mean_h0 > mae_q90_h0 + 0.40, (
        f"Architectural contradiction persists: mean ({mae_mean_h0:.4f}) <= q90 ({mae_q90_h0:.4f})"
    )


def test_p0_b_iid_gaussian_oracle_not_falsely_flagged_as_fabrication() -> None:
    """Codex #4 (P0): analytical i.i.d. Gaussian oracle (rho_1 = 0) scales exactly as sqrt(h).

    Must NOT be hard-rejected as fabrication when `empirical_lag1_autocorr == 0.0`,
    while non-i.i.d. (`empirical_lag1_autocorr=0.25` or `None`) MUST still hard-fail.
    """
    horizons = ("15m", "1h", "1d")
    ratios = np.array([1.0, 4.0, 26.0], dtype=np.float64)
    sigma0 = 0.01
    z_q = np.array([-1.6448536269514722, 0.0, 1.6448536269514722], dtype=np.float64)
    q_oracle = (sigma0 * np.sqrt(ratios)[:, None]) * z_q[None, :]  # [3, 3]
    v_oracle = (sigma0**2) * ratios  # [3]
    # Coherent survival / cum hit probabilities
    surv = np.array([0.80, 0.60, 0.30], dtype=np.float64)
    p_up = np.array([0.10, 0.20, 0.35], dtype=np.float64)
    p_dn = np.array([0.10, 0.20, 0.35], dtype=np.float64)

    # Case 1: Proven zero-autocorrelation i.i.d. process -> MUST PASS with diagnostic trace!
    aud_iid = audit_multihorizon_coherence(
        horizons,
        survival_probs=surv,
        cum_p_up=p_up,
        cum_p_down=p_dn,
        quantiles=q_oracle,
        variances=v_oracle,
        empirical_lag1_autocorr=0.0,
    )
    assert aud_iid.passed is True, f"True i.i.d. Gaussian oracle falsely rejected: {aud_iid.flags}"
    assert aud_iid.illegal_sqrt_h_quantile_flagged is False
    assert aud_iid.illegal_variance_sum_flagged is False
    assert hasattr(aud_iid, "diagnostic_warnings")
    assert "DIAGNOSTIC_SQRT_H_IID_ORACLE_SHAPE" in aud_iid.diagnostic_warnings

    # Case 2: Autocorrelated series (rho_1 = 0.25) -> MUST STILL HARD FAIL fabrication!
    aud_non_iid = audit_multihorizon_coherence(
        horizons,
        survival_probs=surv,
        cum_p_up=p_up,
        cum_p_down=p_dn,
        quantiles=q_oracle,
        variances=v_oracle,
        empirical_lag1_autocorr=0.25,
    )
    assert aud_non_iid.passed is False
    assert aud_non_iid.illegal_sqrt_h_quantile_flagged is True
    assert "ILLEGAL_SQRT_H_QUANTILE_FABRICATION" in aud_non_iid.flags


def test_p0_c_act_now_never_selected_when_first_hit_position_is_zero() -> None:
    """Codex #23 (P0): when cum_p_up == cum_p_down, evaluator executes position 0.0.

    Head decision economics MUST use the same signed directional edge `(p_up - p_dn)` so
    `ACT_NOW` is NEVER selected for an equiprobable zero-position state despite large `|total_ret|`.
    """
    torch.manual_seed(11)
    adapter = PerStockInstantForecastAdapter(
        in_dim=8,
        family_id="F1",
        horizons=("15m", "1h"),
        hidden_dim=16,
        default_exec_cost_bps=1.0,
        risk_aversion=0.1,
        enabled=True,
    )
    with torch.no_grad():
        # Force symmetric barrier logits (exact p_up == p_down at every step)
        for p in adapter.first_passage_head.parameters():
            p.zero_()
        # Force huge unsigned expected return magnitude (+0.20) & tiny variance
        adapter.factor_beta_head.weight.zero_()
        adapter.factor_beta_head.bias.zero_()
        adapter.factor_move_head.weight.zero_()
        adapter.factor_move_head.bias.zero_()
        adapter.idio_alpha_head.weight.zero_()
        adapter.idio_alpha_head.bias.fill_(0.20)
        adapter.ensemble_mean_head.weight.zero_()
        adapter.ensemble_mean_head.bias.fill_(0.20)
        adapter.ensemble_var_head.weight.zero_()
        adapter.ensemble_var_head.bias.fill_(-12.0)

    x = torch.zeros((4, 8), dtype=torch.float32)
    out = adapter(x, execution_cost=1e-4)

    # Confirm our setup actually produced p_up == p_down and huge |total_ret|
    p_diff = float((out.horizon_cum_p_up - out.horizon_cum_p_down).abs().max().item())
    assert p_diff < 1e-12
    assert float(out.factor_decomp.expected_total_return.abs().min().item()) > 0.001

    # Under unified semantics, zero directional edge MUST yield ev_act_now <= 0 and NEVER ACT_NOW!
    assert torch.all(out.decision_economics.ev_act_now <= 0.0), (
        f"Contradictory positive EV when p_up==p_dn: {out.decision_economics.ev_act_now}"
    )
    assert not torch.any(
        out.decision_economics.recommended_action == int(DecisionAction.ACT_NOW)
    ), "Head picked ACT_NOW while evaluator executes 0.0 position!"


def test_p1_1_empty_vol_regime_returns_none_not_zero() -> None:
    """Codex #21 (P1): empty volatility regimes MUST report None (N/A), NEVER 0.0."""
    from scipy.stats import rankdata

    rng = np.random.default_rng(42)
    s_cal = np.full((12, 8), 0.01, dtype=np.float64)
    s_cal[4:8] = 0.02
    s_cal[8:] = 0.03
    # ALL DEV sessions are high_vol (> q2 = 0.0233) -> low_vol and mid_vol have 0 sessions!
    s_dev = np.full((10, 8), 0.10, dtype=np.float64)
    y = rng.normal(0.0, 0.02, size=(10, 8))
    mu = rng.normal(0.0, 0.005, size=(10, 8))
    sig = np.full((10, 8), 0.02, dtype=np.float64)
    vm = np.ones((10, 8), dtype=bool)

    res = camp._compute_regime_slices(y, mu, sig, vm, s_cal, s_dev, rankdata)
    for empty_reg in ("low_vol", "mid_vol"):
        sl = res["slices"][empty_reg]
        assert sl["n_sessions"] == 0
        assert sl.get("status") == "N/A_EMPTY_REGIME"
        for k in ("mean_rank_ic", "oos_r2_zero", "crps", "picp90"):
            assert sl[k] is None, (
                f"Empty regime {empty_reg}[{k!r}] fabricated {sl[k]!r} instead of None!"
            )
    assert res["slices"]["high_vol"]["n_sessions"] == 10
    assert isinstance(res["slices"]["high_vol"]["crps"], float)


def test_p1_2_jepa_vs_random_init_linear_probe_control_receipt() -> None:
    """Codex #13 (P1): frozen-trunk random-init vs post-JEPA linear probe comparator must exist."""
    assert hasattr(camp, "_build_jepa_transfer_control_receipt_fp64"), (
        "Missing Codex #13 random-init vs post-JEPA frozen-trunk linear probe control helper"
    )
    rng = np.random.default_rng(7)
    s_tr, s_cal, s_dev, n_a, d_h = 16, 8, 8, 8, 6
    y_tr = rng.normal(0.0, 0.02, size=(s_tr, n_a))
    y_cal = rng.normal(0.0, 0.02, size=(s_cal, n_a))
    y_dev = rng.normal(0.0, 0.02, size=(s_dev, n_a))
    v_tr = np.ones((s_tr, n_a), dtype=bool)
    v_cal = np.ones((s_cal, n_a), dtype=bool)
    v_dev = np.ones((s_dev, n_a), dtype=bool)
    h_rand_tr = rng.normal(0.0, 1.0, size=(s_tr, n_a, d_h))
    h_rand_cal = rng.normal(0.0, 1.0, size=(s_cal, n_a, d_h))
    h_rand_dev = rng.normal(0.0, 1.0, size=(s_dev, n_a, d_h))
    # Post-JEPA carries genuine linear signal of y
    h_jepa_tr = h_rand_tr.copy()
    h_jepa_cal = h_rand_cal.copy()
    h_jepa_dev = h_rand_dev.copy()
    h_jepa_tr[:, :, 0] = y_tr * 25.0 + rng.normal(0.0, 0.1, size=(s_tr, n_a))
    h_jepa_cal[:, :, 0] = y_cal * 25.0 + rng.normal(0.0, 0.1, size=(s_cal, n_a))
    h_jepa_dev[:, :, 0] = y_dev * 25.0 + rng.normal(0.0, 0.1, size=(s_dev, n_a))

    w5b = camp.importlib.import_module(
        "mars_titan.ops.wave5b_unified_4phase_5family_production_trainer"
    )
    rec = camp._build_jepa_transfer_control_receipt_fp64(
        w5b=w5b,
        np=np,
        h_rand=(h_rand_tr, h_rand_cal, h_rand_dev),
        h_jepa=(h_jepa_tr, h_jepa_cal, h_jepa_dev),
        y_splits=(y_tr, y_cal, y_dev),
        v_splits=(v_tr, v_cal, v_dev),
    )
    assert "random_init_lp_dev" in rec and "post_jepa_lp_dev" in rec
    assert rec["delta_dev_rank_ic"] > 0.30
    assert rec["delta_dev_crps"] < 0.0
    assert rec["jepa_improved_over_random_init_cal"] is True


def test_p2_1_nvml_ecc_unsupported_stays_none_never_zero() -> None:
    """Codex #35 (P2): non-ECC GPUs (e.g. GeForce RTX 5050) MUST report ECC=None, NEVER 0."""

    class _FakeNVMLNoECC:
        NVML_TEMPERATURE_GPU = 0
        NVML_MEMORY_ERROR_TYPE_CORRECTED = 0
        NVML_MEMORY_ERROR_TYPE_UNCORRECTED = 1
        NVML_VOLATILE_ECC = 0

        def nvmlInit(self) -> None:
            pass

        def nvmlShutdown(self) -> None:
            pass

        def nvmlDeviceGetHandleByIndex(self, idx: int) -> object:
            return object()

        def nvmlDeviceGetUtilizationRates(self, h: object) -> object:
            return SimpleNamespace(gpu=50, memory=30)

        def nvmlDeviceGetMemoryInfo(self, h: object) -> object:
            return SimpleNamespace(used=1024 * 1024 * 1000, total=1024 * 1024 * 8192)

        def nvmlDeviceGetPowerUsage(self, h: object) -> int:
            return 45000

        def nvmlDeviceGetTemperature(self, h: object, s: int) -> int:
            return 60

        def nvmlDeviceGetEccMode(self, h: object) -> tuple[int, int]:
            raise RuntimeError("NVMLError_NotSupported")

        def nvmlDeviceGetTotalEccErrors(self, h: object, et: int, ct: int) -> int:
            raise RuntimeError("NVMLError_NotSupported")

    class _FakeNVMLWithECC(_FakeNVMLNoECC):
        def nvmlDeviceGetEccMode(self, h: object) -> tuple[int, int]:
            return (1, 1)

        def nvmlDeviceGetTotalEccErrors(self, h: object, et: int, ct: int) -> int:
            return 0

    s_no = NVMLTelemetrySampler(device_index=0, enabled=True, nvml_module=_FakeNVMLNoECC())
    r_no = s_no.sample()
    assert r_no["ecc_supported"] is False
    assert r_no["ecc_sbe_count"] is None
    assert r_no["ecc_dbe_count"] is None

    s_yes = NVMLTelemetrySampler(device_index=0, enabled=True, nvml_module=_FakeNVMLWithECC())
    r_yes = s_yes.sample()
    assert r_yes["ecc_supported"] is True
    assert r_yes["ecc_sbe_count"] == 0
    assert r_yes["ecc_dbe_count"] == 0


def test_p2_2_block3_directional_exposes_both_tau_cal_and_mu_pos_and_zero_ties() -> None:
    """Codex Final Clue (P2): Block 3 MUST expose both tau_cal and mu>0 rates + zero-tie counts."""
    y = np.array(
        [
            [0.01, -0.01, 0.0, 0.02, -0.02, 0.0],
            [0.02, -0.01, 0.01, -0.02, 0.0, 0.01],
            [-0.01, 0.02, -0.02, 0.01, 0.01, -0.01],
            [0.01, 0.01, -0.01, -0.01, 0.02, -0.02],
        ],
        dtype=np.float64,
    )
    mu = np.array(
        [
            [-0.001, -0.002, 0.0, 0.003, -0.001, 0.001],
            [0.002, -0.001, -0.001, -0.002, 0.0, -0.001],
            [-0.001, 0.001, -0.002, -0.001, 0.002, -0.001],
            [-0.001, 0.002, -0.001, -0.001, 0.001, -0.002],
        ],
        dtype=np.float64,
    )
    sig = np.full_like(y, 0.02)
    vm = np.ones_like(y, dtype=bool)
    sc = camp.compute_ml4t_6block_scorecard_fp64(
        y_dev=y,
        mu_dev=mu,
        sigma_dev_cal=sig,
        valid_dev=vm,
        sigma_ex_ante_cal=sig,
        sigma_ex_ante_dev=sig,
        tau_dir_cal=0.35,  # low threshold makes tau_cal predict UP much more often than mu > 0
        domain="US",
        n_trials=1,
    )
    b3 = sc["block3_directional"]
    assert "pred_up_rate_tau_cal" in b3
    assert "pred_up_rate_mu_pos" in b3
    assert "balanced_acc_mu_pos" in b3
    assert b3["exact_zero_y_ties_count"] == 3
    assert b3["exact_zero_mu_ties_count"] == 2
    assert b3["pred_up_rate_tau_cal"] > b3["pred_up_rate_mu_pos"] + 0.25


def test_p2_3_transactional_nonfinite_step_preserves_weights_opt_precond_and_ema() -> None:
    """Codex #36 (P2): a hostile NaN gradient MUST leave weights, optimizer state,
    F4 Lie-PSGD preconditioner, and EMA teacher 100% bit-identical!
    """
    assert hasattr(camp, "_transactional_opt_step_7"), "Missing _transactional_opt_step_7 guard"
    torch.manual_seed(13)
    w5b = camp.importlib.import_module(
        "mars_titan.ops.wave5b_unified_4phase_5family_production_trainer"
    )
    cfg = camp.FullStackWave5Config(
        market="US",
        era="DS1",
        d_model=32,
        seq_len=8,
        wave6_enabled=True,
        wave7_enabled=True,
    )
    w6_mc = camp._build_wave6_master_cfg_if_supported(w5b, cfg)
    model = camp.build_full_stack_family_model(
        family="F4",
        d_in=8,
        d_model=32,
        seq_len=8,
        switches=cfg.switches,
        wave6_cfg=w6_mc,
        wave7_flags=cfg.resolved_wave7_flags(),
    )
    ema = copy.deepcopy(model).eval()
    opt = camp.RoleRoutedCautiousOptimizer5(
        model.named_parameters(),
        lr_matrix=1e-3,
        lr_adamw=1e-3,
        d_model=32,
        enable_normuon=True,
    )
    # 1 clean warm step to populate optimizer & preconditioner states
    x = torch.randn(1, 4, 8, 8)
    fm8 = torch.zeros(1, 4, dtype=torch.long)
    vm = torch.ones(1, 4, dtype=torch.bool)
    sig = torch.full((1, 4), 0.02)
    out = model(x, fm8_ids=fm8, valid_mask=vm, sigma_causal=sig, cur_day=18000)
    (out["mu"].square().mean() + out["aux_loss"].abs()).backward()
    applied_ok = camp._transactional_opt_step_7(
        torch, model, opt, "F4", w7_on=True, ema_model=ema, in_cooldown=False
    )
    assert applied_ok is True

    # Snapshot weights, EMA, F4 Lie-PSGD preconditioner, and optimizer state AFTER warm step
    sd_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_before = {k: v.detach().clone() for k, v in ema.state_dict().items()}
    opt_steps_before = {
        k: (int(v.get("step", 0)), float(v["step_t"].item()) if "step_t" in v else 0.0)
        for k, v in opt._adamw_state.items()
    }
    precond_before = (
        {k: v.detach().clone() for k, v in model.backbone.f4_lie_psgd.state_dict().items()}
        if getattr(model.backbone, "f4_lie_psgd", None) is not None
        else {}
    )

    # Now run backward and inject a hostile NaN gradient directly into liquid_log_tau.weight!
    opt.zero_grad()
    out2 = model(x, fm8_ids=fm8, valid_mask=vm, sigma_causal=sig, cur_day=18001)
    (out2["mu"].square().mean() + out2["aux_loss"].abs()).backward()
    lin_f4 = getattr(model.backbone, "liquid_log_tau", None)
    if isinstance(lin_f4, torch.nn.Linear) and lin_f4.weight.grad is not None:
        lin_f4.weight.grad.view(-1)[0] = float("nan")
    else:
        for p in model.parameters():
            if p.grad is not None:
                p.grad.view(-1)[0] = float("nan")
                break

    applied_bad = camp._transactional_opt_step_7(
        torch, model, opt, "F4", w7_on=True, ema_model=ema, in_cooldown=False
    )
    assert applied_bad is False
    for k, v0 in sd_before.items():
        assert torch.equal(model.state_dict()[k], v0), f"Model tensor {k} corrupted on NaN step!"
    for k, v0 in ema_before.items():
        assert torch.equal(ema.state_dict()[k], v0), f"EMA tensor {k} corrupted on NaN step!"
    for k, v0 in precond_before.items():
        assert torch.equal(model.backbone.f4_lie_psgd.state_dict()[k], v0), (
            f"F4 Lie-PSGD preconditioner {k} corrupted on NaN step!"
        )
    for k, st0 in opt_steps_before.items():
        st1 = (
            int(opt._adamw_state[k].get("step", 0)),
            float(opt._adamw_state[k]["step_t"].item()) if "step_t" in opt._adamw_state[k] else 0.0,
        )
        assert st1 == st0, f"Optimizer step counter corrupted on NaN step: {st0} -> {st1}"


def test_p2_4_zero_support_ic_decay_returns_none_not_zero() -> None:
    """Codex #10 (P2): horizons with 0 matured sessions MUST return None (N/A), NEVER 0.0."""
    rng = np.random.default_rng(99)
    # Only 7 sessions -> H10 and H21 have ZERO matured observations!
    y = rng.normal(0.0, 0.02, size=(7, 8))
    mu = rng.normal(0.0, 0.01, size=(7, 8))
    sig = np.full((7, 8), 0.02, dtype=np.float64)
    vm = np.ones((7, 8), dtype=bool)
    sc = camp.compute_ml4t_6block_scorecard_fp64(
        y_dev=y,
        mu_dev=mu,
        sigma_dev_cal=sig,
        valid_dev=vm,
        sigma_ex_ante_cal=sig,
        sigma_ex_ante_dev=sig,
        tau_dir_cal=0.5,
        domain="US",
        n_trials=1,
    )
    b1 = sc["block1_signal_quality"]
    assert isinstance(b1["ic_decay"]["1d"], float)
    assert isinstance(b1["ic_decay"]["5d"], float)
    assert b1["ic_decay"]["10d"] is None, (
        f"H10 with 0 obs returned {b1['ic_decay']['10d']!r} instead of None"
    )
    assert b1["ic_decay"]["21d"] is None, (
        f"H21 with 0 obs returned {b1['ic_decay']['21d']!r} instead of None"
    )
    assert b1["ic_decay_n_sessions"]["10d"] == 0
    assert b1["ic_decay_n_sessions"]["21d"] == 0


def test_carbon_1_nan_autocorr_cannot_bypass_sqrt_h_fabrication_audit() -> None:
    """Carbon #2225 Bug #1: NaN/Inf empirical_lag1_autocorr MUST NOT bypass sqrt(h) audit."""
    horizons = ("15m", "1h", "1d")
    ratios = np.array([1.0, 4.0, 26.0], dtype=np.float64)
    z_q = np.array([-1.6448536269514722, 0.0, 1.6448536269514722], dtype=np.float64)
    q_sqrt = (0.01 * np.sqrt(ratios)[:, None]) * z_q[None, :]
    v_lin = (0.01**2) * ratios
    surv = np.array([0.80, 0.60, 0.30], dtype=np.float64)
    p_up = np.array([0.10, 0.20, 0.35], dtype=np.float64)
    p_dn = np.array([0.10, 0.20, 0.35], dtype=np.float64)

    for bad_rho in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="must be finite"):
            audit_multihorizon_coherence(
                horizons,
                survival_probs=surv,
                cum_p_up=p_up,
                cum_p_down=p_dn,
                quantiles=q_sqrt,
                variances=v_lin,
                empirical_lag1_autocorr=bad_rho,
            )


def test_carbon_2_left_skew_sign_inversion_and_full_cone_spread_shrink() -> None:
    """Carbon #2225 Bug #2 & Edge Case #1:
    1) Left-skew crash stock (h_up > h_dn -> LONG, total_ret < 0) MUST NEVER pick ACT_NOW!
    2) Full monotone cone allows q90 - q50 spread to shrink as median catches up across H!
    """
    torch.manual_seed(19)
    adapter = PerStockInstantForecastAdapter(
        in_dim=8,
        family_id="F1",
        horizons=("15m", "1h"),
        hidden_dim=16,
        default_exec_cost_bps=0.0,
        risk_aversion=0.0,
        enabled=True,
    )
    with torch.no_grad():
        # Force h_up > h_dn (LONG bias) while expected_total_return < 0 (left-skew crash!)
        for p in adapter.first_passage_head.parameters():
            p.zero_()
        # FirstPassageHazardHead layout is [num_steps, 3] = (UP_FIRST, DOWN_FIRST, SURVIVE)
        fp_b = adapter.first_passage_head.proj.bias.view(-1, 3)
        fp_b.zero_()
        fp_b[:, 0].fill_(2.5)
        fp_b[:, 1].fill_(-2.5)
        adapter.factor_beta_head.weight.zero_()
        adapter.factor_beta_head.bias.zero_()
        adapter.factor_move_head.weight.zero_()
        adapter.factor_move_head.bias.zero_()
        adapter.idio_alpha_head.weight.zero_()
        adapter.idio_alpha_head.bias.fill_(-5.0)  # negative expected return (-0.05)
        adapter.ensemble_mean_head.weight.zero_()
        adapter.ensemble_mean_head.bias.fill_(-5.0)
        adapter.ensemble_var_head.weight.zero_()
        adapter.ensemble_var_head.bias.fill_(-12.0)

    x = torch.zeros((4, 8), dtype=torch.float32)
    out = adapter(x, execution_cost=0.0)
    assert float((out.horizon_cum_p_up - out.horizon_cum_p_down).min().item()) > 0.1
    assert float(out.factor_decomp.expected_total_return.max().item()) < -0.01
    # Signed expected PnL is strictly negative -> MUST NEVER pick ACT_NOW!
    assert torch.all(out.decision_economics.ev_act_now <= 0.0)
    assert not torch.any(out.decision_economics.recommended_action == int(DecisionAction.ACT_NOW))

    # Verify full monotone cone allows shrinking q90 - q50 spread while q90 >= q50 and monotone in H
    with torch.no_grad():
        adapter.excursion_head.weight.zero_()
        b = adapter.excursion_head.bias.view(6, 2)
        b.zero_()
        # mae_med: h0 ~= 0.0, h1 ~= 8.0; mae_q90_inc: h0 ~= 10.0, h1 ~= 0.0
        b[0, 0] = -10.0
        b[0, 1] = 12.6  # softplus(8.0) ~= 8.0
        b[1, 0] = 14.6  # softplus(10.0) ~= 10.0
        b[1, 1] = -10.0
    out_c = adapter(x)
    m0 = float(out_c.adverse_excursion_median[0, 0].item())
    m1 = float(out_c.adverse_excursion_median[0, 1].item())
    q0 = float(out_c.adverse_excursion_upper_q90[0, 0].item())
    q1 = float(out_c.adverse_excursion_upper_q90[0, 1].item())
    assert q0 >= m0 and q1 >= m1 and q1 >= q0 and m1 >= m0
    assert (q1 - m1) < (q0 - m0) - 4.0, (
        f"Full cone failed to represent shrinking spread: s0={q0 - m0:.2f}, s1={q1 - m1:.2f}"
    )


def test_carbon_3_prestep_overflow_rolls_back_and_clears_residual_grad_nan() -> None:
    """Carbon #2225 Bug #3: finite grad overflowing inside F4 Lie-PSGD pre-step MUST roll back
    both F4 preconditioner and model weights AND leave zero residual NaN in p.grad!
    """
    torch.manual_seed(23)
    w5b = camp.importlib.import_module(
        "mars_titan.ops.wave5b_unified_4phase_5family_production_trainer"
    )
    cfg = camp.FullStackWave5Config(
        market="US",
        era="DS1",
        d_model=32,
        seq_len=8,
        wave6_enabled=True,
        wave7_enabled=True,
    )
    w6_mc = camp._build_wave6_master_cfg_if_supported(w5b, cfg)
    model = camp.build_full_stack_family_model(
        family="F4",
        d_in=8,
        d_model=32,
        seq_len=8,
        switches=cfg.switches,
        wave6_cfg=w6_mc,
        wave7_flags=cfg.resolved_wave7_flags(),
    )
    opt = camp.RoleRoutedCautiousOptimizer5(
        model.named_parameters(),
        lr_matrix=1e-3,
        lr_adamw=1e-3,
        d_model=32,
        enable_normuon=True,
    )
    x = torch.randn(1, 4, 8, 8)
    fm8 = torch.zeros(1, 4, dtype=torch.long)
    vm = torch.ones(1, 4, dtype=torch.bool)
    sig = torch.full((1, 4), 0.02)

    out = model(x, fm8_ids=fm8, valid_mask=vm, sigma_causal=sig, cur_day=18000)
    (out["mu"].square().mean() + out["aux_loss"].abs()).backward()
    assert camp._transactional_opt_step_7(torch, model, opt, "F4", w7_on=True) is True
    # Zero residual grads even after clean step
    assert all(p.grad is None for p in model.parameters())

    # Inject a huge finite grad (1e30) -> finite before pre-step, overflows g@g^T inside Lie-PSGD!
    sd0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    psgd0 = {k: v.detach().clone() for k, v in model.backbone.f4_lie_psgd.named_buffers()}
    out2 = model(x, fm8_ids=fm8, valid_mask=vm, sigma_causal=sig, cur_day=18001)
    (out2["mu"].square().mean() + out2["aux_loss"].abs()).backward()
    model.backbone.liquid_log_tau.weight.grad.fill_(1e30)
    applied_ov = camp._transactional_opt_step_7(torch, model, opt, "F4", w7_on=True)
    # Zero residual NaN/Inf in any grad AND finite preconditioner buffers!
    for p in model.parameters():
        assert p.grad is None or bool(torch.isfinite(p.grad).all().item())
    for k, buf in model.backbone.f4_lie_psgd.named_buffers():
        assert bool(torch.isfinite(buf).all().item()), f"Lie-PSGD buffer {k} poisoned!"
    if not applied_ov:
        for k, v0 in sd0.items():
            assert torch.equal(model.state_dict()[k], v0)
        for k, v0 in psgd0.items():
            assert torch.equal(dict(model.backbone.f4_lie_psgd.named_buffers())[k], v0)
    else:
        for _k, v in model.state_dict().items():
            if v.is_floating_point():
                assert bool(torch.isfinite(v).all().item())

"""Adversarial regression suite for MARS-TITAN V12 Pareto SOTA & Conformal Alignment."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mars_titan.calibration.pareto_conformal_alignment_v12 import (
    GPAlphaDecayEnsembleStacker,
    ParetoConformalPostTrainingAligner,
)
from mars_titan.evaluation.granular_evaluator import evaluate_granular_six_dimensions
from mars_titan.evaluation.sota_certification_harness import _neutralize_session
from mars_titan.models.mmarrs.pareto_v12_sota import (
    CausalMarketAwareFactorCascade,
    DecomposedFactorAlphaHead,
    FinanceFAMO,
    StrictFP32MultiTaskLosses,
)


def _make_synthetic_panel(
    seed: int,
    *,
    n_days: int = 60,
    n_assets: int = 80,
    drift_bps: float = 8.0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_days * n_assets
    y = np.empty(n, dtype=np.float32)
    pred = np.empty(n, dtype=np.float32)
    vol = rng.uniform(0.01, 0.035, n).astype(np.float32)
    adv = rng.uniform(1e6, 5e8, n).astype(np.float32)
    exp = rng.normal(0.0, 1.0, (n, 4)).astype(np.float32)
    aid = np.tile(np.arange(n_assets, dtype=np.int64), n_days)
    day = np.repeat(
        np.arange(18000 + seed * 200, 18000 + seed * 200 + n_days, dtype=np.int64), n_assets
    )
    bounds = np.array([[i * n_assets, (i + 1) * n_assets] for i in range(n_days)], dtype=np.int64)
    # Generate realistic common market factor + cross-sectional alpha + heavy-tailed noise
    mkt_sig = rng.normal(drift_bps * 1e-4, 0.008, n_days)
    prev_alpha = np.zeros(n_assets)
    for d in range(n_days):
        lo, hi = d * n_assets, (d + 1) * n_assets
        alpha_true = 0.45 * prev_alpha + rng.normal(0.0, 0.012, n_assets)
        prev_alpha = alpha_true
        y_d = mkt_sig[d] + alpha_true + rng.normal(0.0, 0.015, n_assets)
        p_d = 0.20 * mkt_sig[d] + 0.15 * alpha_true + rng.normal(0.0, 0.018, n_assets)
        y[lo:hi] = y_d.astype(np.float32)
        pred[lo:hi] = p_d.astype(np.float32)
    # Intentionally mis-scaled & crossed raw quantiles to test CQR + Chernozhukov rearrangement
    qs_bad = np.array([-0.12, -0.09, -0.05, -0.01, 0.0, 0.02, 0.01, 0.08, 0.11], dtype=np.float32)
    q = pred[:, None] + qs_bad[None, :]
    return {
        "pred": pred,
        "y": y,
        "q": q,
        "vol": vol,
        "adv": adv,
        "exp": exp,
        "aid": aid,
        "day": day,
        "bounds": bounds,
        "conf": np.full(n, 0.8, dtype=np.float32),
    }


def test_factor_cascade_decomposed_head_losses_and_famo_strict_fp32() -> None:
    torch.manual_seed(7)
    b_sz, n_assets, d_model, d_exo = 4, 64, 48, 12
    h = torch.randn(b_sz, n_assets, d_model, dtype=torch.float32, requires_grad=True)
    exo = torch.randn(b_sz, d_exo, dtype=torch.float32)
    exo[0, :6] = float("nan")  # Missing exogenous channels must stay finite (CrossLinear)
    mask = torch.ones(b_sz, n_assets, dtype=torch.bool)
    mask[:, -4:] = False
    y = torch.randn(b_sz, n_assets, dtype=torch.float32) * 0.02

    cascade = CausalMarketAwareFactorCascade(
        d_model, n_prior_factors=6, n_hidden_hyperedges=12, d_exo=d_exo
    )
    head = DecomposedFactorAlphaHead(d_model, d_macro=d_exo, k_factors=6, n_quantiles=9)
    crit = StrictFP32MultiTaskLosses()
    famo = FinanceFAMO(n_tasks=6, device=torch.device("cpu"))

    c_out = cascade(h, mask=mask, exo=exo)
    out = head(c_out["h_out"], mask=mask, macro_feat=torch.nan_to_num(exo, nan=0.0))

    # Strict zero-mean cross-sectional alpha over valid assets
    valid_means = (out["alpha_cs"] * mask.float()).sum(dim=1) / mask.float().sum(dim=1)
    assert torch.allclose(valid_means, torch.zeros_like(valid_means), atol=1e-5)

    # Zero quantile crossings by construction
    q = out["quantiles"]
    assert bool((q[..., 1:] >= q[..., :-1] - 1e-6).all())

    losses = crit(out, y, mask=mask)
    assert losses.shape == (6,)
    assert bool(torch.isfinite(losses).all()) and bool((losses > 0.0).all())

    total = famo.combine_losses(losses) + 0.01 * c_out["gib_loss"]
    total.backward()
    assert h.grad is not None and bool(torch.isfinite(h.grad).all())
    famo.update_logits(losses)
    assert bool(torch.isfinite(famo.task_weights()).all())


def test_pareto_aligner_strict_causality_shift_invariance_and_ece_collapse() -> None:
    cal = _make_synthetic_panel(1, n_days=120, n_assets=80, drift_bps=8.0)
    ev = _make_synthetic_panel(2, n_days=120, n_assets=80, drift_bps=8.0)

    aligner = ParetoConformalPostTrainingAligner(market="US", enable_online_pid=True).fit(cal)
    ev_out = aligner.transform(ev, use_online_pid=True)

    # 1. Zero lookahead: perturbing future sessions t >= 20 in `ev` must NOT change sessions t < 20!
    ev_pert = {k: v.copy() for k, v in ev.items()}
    cut = int(ev["bounds"][20, 0])
    ev_pert["y"][cut:] = -0.35
    ev_pert["pred"][cut:] = 9.9
    ev_out_pert = aligner.transform(ev_pert, use_online_pid=True)
    np.testing.assert_allclose(ev_out["pred"][:cut], ev_out_pert["pred"][:cut], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(ev_out["q"][:cut], ev_out_pert["q"][:cut], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        ev_out["prob_up"][:cut], ev_out_pert["prob_up"][:cut], atol=0.0, rtol=0.0
    )

    # 2. Zero quantile crossings (Chernozhukov rearrangement)
    assert int(np.sum(np.diff(ev_out["q"], axis=-1) < -1e-7)) == 0

    # 3. Exact scalar session-shift invariance on RankIC, Pure-Alpha IC, and Net Sharpe 1x/2x!
    bounds = [(int(r[0]), int(r[1])) for r in ev["bounds"]]
    rep_base = evaluate_granular_six_dimensions(
        y=ev_out["y"],
        pred=ev_out["pred"],
        bounds=bounds,
        quantiles=ev_out["q"],
        probabilities=ev_out["prob_up"],
        exposures=ev_out["exp"],
        volatility=ev_out["vol"],
        liquidity=ev_out["adv"],
        asset_ids=ev_out["aid"],
        market="US",
    )
    shifted_pred = ev_out["pred"].copy()
    for i, (lo, hi) in enumerate(bounds):
        shifted_pred[lo:hi] += 0.002 * ((-1) ** i)
    rep_shift = evaluate_granular_six_dimensions(
        y=ev_out["y"],
        pred=shifted_pred,
        bounds=bounds,
        quantiles=ev_out["q"],
        probabilities=ev_out["prob_up"],
        exposures=ev_out["exp"],
        volatility=ev_out["vol"],
        liquidity=ev_out["adv"],
        asset_ids=ev_out["aid"],
        market="US",
    )
    assert (
        abs(
            float(rep_base["dim2_ranking"]["rank_ic_mean"])
            - float(rep_shift["dim2_ranking"]["rank_ic_mean"])
        )
        < 1e-12
    )
    assert (
        abs(
            float(rep_base["dim6_economics"]["net_sharpe_1x"])
            - float(rep_shift["dim6_economics"]["net_sharpe_1x"])
        )
        < 1e-6
    )
    assert (
        abs(
            float(rep_base["dim6_economics"]["net_sharpe_2x"])
            - float(rep_shift["dim6_economics"]["net_sharpe_2x"])
        )
        < 1e-6
    )

    # 4. Exact shift invariance in sota_certification_harness._neutralize_session
    p0 = ev_out["pred"][:80].astype(np.float64)
    e0 = ev_out["exp"][:80].astype(np.float64)
    np.testing.assert_allclose(
        _neutralize_session(p0, e0), _neutralize_session(p0 + 0.05, e0), atol=1e-12
    )

    # 5. Massive ECE collapse vs uncalibrated fallback (`probabilities=None` -> ~0.16)
    rep_uncal = evaluate_granular_six_dimensions(
        y=ev_out["y"],
        pred=ev_out["pred"],
        bounds=bounds,
        quantiles=ev["q"],
        probabilities=None,
        exposures=ev_out["exp"],
        volatility=ev_out["vol"],
        liquidity=ev_out["adv"],
        asset_ids=ev_out["aid"],
        market="US",
    )
    assert float(rep_base["dim4_uncertainty"]["ece"]) < 0.06
    assert float(rep_base["dim4_uncertainty"]["ece"]) < 0.50 * float(
        rep_uncal["dim4_uncertainty"]["ece"]
    )
    assert float(rep_base["dim4_uncertainty"]["crps"]) < float(
        rep_uncal["dim4_uncertainty"]["crps"]
    )


def test_gp_alpha_decay_ensemble_stacker_cal_only_and_fail_closed() -> None:
    cal_a = _make_synthetic_panel(10, n_days=40, n_assets=60)
    ev_a = _make_synthetic_panel(11, n_days=30, n_assets=60)
    cal_b = {k: v.copy() for k, v in cal_a.items()}
    ev_b = {k: v.copy() for k, v in ev_a.items()}
    rng = np.random.default_rng(99)
    cal_b["pred"] = (0.7 * cal_a["pred"] + rng.normal(0.0, 0.01, len(cal_a["pred"]))).astype(
        np.float32
    )
    ev_b["pred"] = (0.7 * ev_a["pred"] + rng.normal(0.0, 0.01, len(ev_a["pred"]))).astype(
        np.float32
    )

    stacker = GPAlphaDecayEnsembleStacker(market="US")
    c_blend, e_blend = stacker.fit_and_blend({"A": cal_a, "B": cal_b}, {"A": ev_a, "B": ev_b})
    assert abs(sum(stacker.weights_.values()) - 1.0) < 1e-4
    assert all(w >= 0.0 for w in stacker.weights_.values())
    assert c_blend["pred"].shape == cal_a["pred"].shape
    assert e_blend["pred"].shape == ev_a["pred"].shape

    # Fail-closed on misaligned asset IDs
    ev_bad = {k: v.copy() for k, v in ev_b.items()}
    ev_bad["aid"][0] = 999999
    with pytest.raises(ValueError, match="alignment mismatch"):
        stacker.fit_and_blend({"A": cal_a, "B": cal_b}, {"A": ev_a, "B": ev_bad})


def test_p0_1_prob_up_decoupled_from_online_pid_and_cal_only_native_selection() -> None:
    """P0-1(a): prob_up uses static pre-PID signals and cal-only native dir_logit selection."""
    cal = _make_synthetic_panel(21, n_days=80, n_assets=60, drift_bps=5.0)
    ev = _make_synthetic_panel(22, n_days=80, n_assets=60, drift_bps=5.0)

    # Inject a strong native directional probability head (like V12.5/V12.6/V12.7 dir_logit)
    rng = np.random.default_rng(777)
    for split in (cal, ev):
        y_s = split["y"].astype(np.float64)
        logit_nat = 35.0 * y_s + rng.normal(0.0, 0.75, size=len(y_s))
        split["prob_up"] = (1.0 / (1.0 + np.exp(-np.clip(logit_nat, -8.0, 8.0)))).astype(np.float32)

    aligner = ParetoConformalPostTrainingAligner(market="CN", enable_online_pid=True).fit(cal)
    assert aligner.params_ is not None
    assert aligner.params_.prob_mode in ("native_prob_up", "blend_cdf_native", "blend_snr_native")
    assert aligner.params_.prob_native_weight > 0.0

    # 1. Exact decoupling from online PID: prob_up is bit-for-bit identical with vs without PID!
    ev_pid = aligner.transform(ev, use_online_pid=True)
    ev_nopid = aligner.transform(ev, use_online_pid=False)
    np.testing.assert_allclose(ev_pid["prob_up"], ev_nopid["prob_up"], atol=0.0, rtol=0.0)
    assert int(np.sum(np.diff(ev_pid["q"], axis=-1) < -1e-7)) == 0

    # 2. Online PID actually moved quantiles on eval while leaving prob_up untouched
    assert float(np.max(np.abs(ev_pid["q"] - ev_nopid["q"]))) > 1e-6

    # 3. Native selection genuinely improves calibration / discrimination vs static-only on eval
    cal_no_nat = {k: v for k, v in cal.items() if k != "prob_up"}
    ev_no_nat = {k: v for k, v in ev.items() if k != "prob_up"}
    al_static = ParetoConformalPostTrainingAligner(market="CN", enable_online_pid=True).fit(
        cal_no_nat
    )
    ev_static = al_static.transform(ev_no_nat, use_online_pid=True)
    yb = (ev["y"] > 0.0).astype(np.float64)
    ll_nat = float(
        -np.mean(
            yb * np.log(np.clip(ev_pid["prob_up"], 1e-6, 1 - 1e-6))
            + (1 - yb) * np.log(np.clip(1 - ev_pid["prob_up"], 1e-6, 1 - 1e-6))
        )
    )
    ll_stat = float(
        -np.mean(
            yb * np.log(np.clip(ev_static["prob_up"], 1e-6, 1 - 1e-6))
            + (1 - yb) * np.log(np.clip(1 - ev_static["prob_up"], 1e-6, 1 - 1e-6))
        )
    )
    assert ll_nat < ll_stat

    # 4. Graceful fallback if `prob_up` is absent at transform time
    ev_fallback = aligner.transform(ev_no_nat, use_online_pid=True)
    assert np.all(np.isfinite(ev_fallback["prob_up"]))
    assert float(np.min(ev_fallback["prob_up"])) > 0.0
    assert float(np.max(ev_fallback["prob_up"])) < 1.0


def test_p0_1_hybrid_scale_falls_back_to_calibrated_vol_when_q_beta_zero() -> None:
    """P0-1(b): scale-blown raw quantiles (`q_beta == 0`) use calibrated `vol`, not flat 0.25."""
    cal = _make_synthetic_panel(31, n_days=60, n_assets=60, drift_bps=2.0)
    ev = _make_synthetic_panel(32, n_days=60, n_assets=60, drift_bps=2.0)

    # Strong cross-sectional heteroscedasticity in `vol` + severely scale-blown raw quantiles
    rng = np.random.default_rng(314)
    z_q = np.array([-2.326, -1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645, 2.326])
    for split in (cal, ev):
        n = len(split["y"])
        vol_h = rng.uniform(0.008, 0.055, size=n).astype(np.float32)
        split["vol"] = vol_h
        split["y"] = (split["pred"] + vol_h * rng.standard_normal(n)).astype(np.float32)
        # Blow up raw quantile spread 25x so q_scale_med >> 5 * y_res_iqr -> q_beta = 0.0
        split["q"] = (split["pred"][:, None] + 0.50 * z_q[None, :]).astype(np.float32)

    aligner = ParetoConformalPostTrainingAligner(market="CN", enable_online_pid=True).fit(cal)
    assert aligner.params_ is not None
    assert aligner.params_.q_beta == 0.0

    s_ev = aligner._hybrid_scale(ev, aligner.params_.gamma_scale, q_beta=aligner.params_.q_beta)
    # Must NOT clamp flat at 0.25; must stay strictly proportional to heteroscedastic `vol`
    assert float(np.max(s_ev)) < 0.24
    assert float(np.std(s_ev)) > 0.005
    corr_vol = float(np.corrcoef(s_ev, ev["vol"].astype(np.float64))[0, 1])
    assert corr_vol > 0.999

    ev_out = aligner.transform(ev, use_online_pid=True)
    assert int(np.sum(np.diff(ev_out["q"], axis=-1) < -1e-7)) == 0
    assert np.all(np.isfinite(ev_out["q"]))
    assert np.all(np.isfinite(ev_out["prob_up"]))

    # Edge case: `q_beta == 0.0` + `inf`/`-inf`/`nan` in `ev["q"]` must NEVER yield `0.0*inf=NaN`
    ev_inf = {k: v.copy() for k, v in ev.items()}
    ev_inf["q"][0, 0] = np.inf
    ev_inf["q"][1, -1] = -np.inf
    ev_inf["q"][2, 4] = np.nan
    ev_inf_out = aligner.transform(ev_inf, use_online_pid=True)
    assert np.all(np.isfinite(ev_inf_out["q"]))
    assert np.all(np.isfinite(ev_inf_out["prob_up"]))
    assert int(np.sum(np.diff(ev_inf_out["q"], axis=-1) < -1e-7)) == 0
    np.testing.assert_allclose(ev_out["q"], ev_inf_out["q"], atol=0.0, rtol=0.0)


def test_p0_1_zero_whole_eval_peek_under_future_prob_up_q_corruption_and_small_slice() -> None:
    """Strict row/prefix causality: future prob_up/q corruption and <20-row slices have 0.0 diff."""
    cal = _make_synthetic_panel(41, n_days=80, n_assets=60, drift_bps=4.0)
    ev = _make_synthetic_panel(42, n_days=80, n_assets=60, drift_bps=4.0)

    # 1. Well-scaled raw quantiles (`q_beta > 0`, `use_iqr_hybrid=True`) + native prob_up
    rng = np.random.default_rng(4242)
    z_q = np.array([-2.326, -1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645, 2.326])
    for split in (cal, ev):
        y_s = split["y"].astype(np.float64)
        vol_s = split["vol"].astype(np.float64)
        split["q"] = (split["pred"][:, None] + vol_s[:, None] * z_q[None, :]).astype(np.float32)
        logit_nat = 30.0 * y_s + rng.normal(0.0, 0.7, size=len(y_s))
        split["prob_up"] = (1.0 / (1.0 + np.exp(-np.clip(logit_nat, -8.0, 8.0)))).astype(np.float32)

    aligner = ParetoConformalPostTrainingAligner(market="CN", enable_online_pid=True).fit(cal)
    assert aligner.params_ is not None
    assert aligner.params_.prob_native_weight > 0.0
    ev_base = aligner.transform(ev, use_online_pid=True)

    # (a) Corrupt future `ev["prob_up"]` (`1.5`, `NaN`, `Inf`) at t >= 20 -> 0.0 diff on t < 20!
    cut = int(ev["bounds"][20, 0])
    ev_bad_p = {k: v.copy() for k, v in ev.items()}
    ev_bad_p["prob_up"][-1] = 1.5
    ev_bad_p["prob_up"][cut] = np.nan
    ev_bad_p["prob_up"][cut + 1] = np.inf
    ev_out_p = aligner.transform(ev_bad_p, use_online_pid=True)
    np.testing.assert_allclose(ev_base["pred"][:cut], ev_out_p["pred"][:cut], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(ev_base["q"][:cut], ev_out_p["q"][:cut], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        ev_base["prob_up"][:cut], ev_out_p["prob_up"][:cut], atol=0.0, rtol=0.0
    )
    assert np.all(np.isfinite(ev_out_p["prob_up"]))

    # (b) Small `< 20`-row single-session slice must match full-eval session 0 bit-for-bit!
    n_small = 10
    ev_small = {
        k: (np.array([[0, n_small]], dtype=np.int64) if k == "bounds" else v[:n_small].copy())
        for k, v in ev.items()
    }
    # Use a single 10-asset full session to compare against full-eval session 0 of same width
    ev_10 = {
        k: (
            np.array([[i * n_small, (i + 1) * n_small] for i in range(5)], dtype=np.int64)
            if k == "bounds"
            else v[: 5 * n_small].copy()
        )
        for k, v in ev.items()
    }
    out_10_full = aligner.transform(ev_10, use_online_pid=True)
    out_10_one = aligner.transform(ev_small, use_online_pid=True)
    np.testing.assert_allclose(
        out_10_full["prob_up"][:n_small], out_10_one["prob_up"], atol=0.0, rtol=0.0
    )

    # (c) Force `q_beta > 0` + `use_iqr_hybrid = True` and zero ALL future `ev["q"]` at t >= 20!
    aligner.params_.q_beta = 0.5
    aligner.params_.use_iqr_hybrid = True
    ev_base_q = aligner.transform(ev, use_online_pid=True)
    ev_zero_q = {k: v.copy() for k, v in ev.items()}
    ev_zero_q["q"][cut:] = 0.0
    ev_out_q = aligner.transform(ev_zero_q, use_online_pid=True)
    np.testing.assert_allclose(ev_base_q["q"][:cut], ev_out_q["q"][:cut], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        ev_base_q["prob_up"][:cut], ev_out_q["prob_up"][:cut], atol=0.0, rtol=0.0
    )

    # (d) GPAlphaDecayEnsembleStacker with sparse NaN in prob_up -> 0 NaNs + 0.0 prefix diff
    cal_b = {k: v.copy() for k, v in cal.items()}
    ev_b = {k: v.copy() for k, v in ev.items()}
    cal_b["prob_up"][0] = np.nan
    ev_b["prob_up"][0] = np.nan
    stacker = GPAlphaDecayEnsembleStacker(market="CN")
    c_bl, e_bl = stacker.fit_and_blend({"A": cal, "B": cal_b}, {"A": ev, "B": ev_b})
    assert np.all(np.isfinite(c_bl["prob_up"]))
    assert np.all(np.isfinite(e_bl["prob_up"]))
    ev_b_fut = {k: v.copy() for k, v in ev_b.items()}
    ev_b_fut["prob_up"][-1] = 1.5
    _, e_bl_fut = stacker.fit_and_blend({"A": cal, "B": cal_b}, {"A": ev, "B": ev_b_fut})
    np.testing.assert_allclose(e_bl["prob_up"][:cut], e_bl_fut["prob_up"][:cut], atol=0.0, rtol=0.0)

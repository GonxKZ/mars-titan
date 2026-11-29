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

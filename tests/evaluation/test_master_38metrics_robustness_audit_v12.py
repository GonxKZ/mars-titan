"""Adversarial unit tests for Master 38+ Metric & 9-Robustness-Protocol Auditor V12.5."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mars_titan.evaluation.master_38metrics_robustness_audit_v12 import (
    SEALED_HOLDOUT_EPOCH_DAY,
    audit_model_full_38metrics_and_robustness,
    build_sota_dominance_scoreboard,
    diebold_mariano_hac,
    load_canonical_eval_arrays,
    resolve_var_cov_mode,
    summarize_seed_stability,
)
from mars_titan.models.baselines.master_cross_stock_sota import QUANTILE_LEVELS_9


def _make_synthetic_panel(
    *,
    n_sess: int = 40,
    n_assets: int = 30,
    signal_strength: float = 0.25,
    seed: int = 42,
    market: str = "US",
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n = n_sess * n_assets
    y = rng.normal(0.0005, 0.02, size=n).astype(np.float64)
    pred = signal_strength * y + rng.normal(0.0, 0.015, size=n)
    sig = np.full(n, 0.02, dtype=np.float64)
    z_q = np.array([-2.326, -1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645, 2.326])
    q = pred[:, None] + sig[:, None] * z_q[None, :]
    prob_up = 1.0 / (1.0 + np.exp(-np.clip(pred / 0.01, -8.0, 8.0)))
    vol = np.full(n, 0.02, dtype=np.float64)
    adv = np.full(n, 5e7, dtype=np.float64)
    exp = rng.normal(0.0, 1.0, size=(n, 4)).astype(np.float64)
    aid = np.tile(np.arange(n_assets, dtype=np.int64), n_sess)
    day = np.repeat(np.arange(19000, 19000 + n_sess, dtype=np.int64), n_assets)
    bounds = [(i * n_assets, (i + 1) * n_assets) for i in range(n_sess)]
    return {
        "pred": pred,
        "y": y,
        "q": q,
        "prob_up": prob_up,
        "vol": vol,
        "adv": adv,
        "exp": exp,
        "aid": aid,
        "day": day,
        "bounds": bounds,
        "nan_count": 0,
        "max_day": int(np.max(day)),
        "market": market,
    }


def test_all_42_metrics_and_robustness_protocols_populate_cleanly() -> None:
    for mkt in ("US", "CN", "CRYPTO"):
        arr = _make_synthetic_panel(
            n_sess=40, n_assets=30, signal_strength=0.45, seed=7, market=mkt
        )
        res = audit_model_full_38metrics_and_robustness(
            arr, market=mkt, model_id=f"TEST_{mkt}", run_robustness=True
        )
        m = res["metrics_42"]
        expected_keys = (
            "session_mae",
            "pooled_mae",
            "rmse",
            "mse",
            "oos_r2",
            "mase",
            "directional_accuracy",
            "precision",
            "recall",
            "f1_score",
            "macro_f1",
            "balanced_accuracy",
            "mcc",
            "auc_roc",
            "log_loss",
            "brier_score",
            "ece",
            "rank_ic",
            "icir",
            "neutralized_ic",
            "sharpe_1x",
            "sharpe_2x",
            "sharpe_3x",
            "max_drawdown",
            "cagr",
            "sortino",
            "win_rate",
            "expectancy_bps",
            "calmar",
            "profit_factor",
            "turnover",
            "net_return_ann",
            "jensens_alpha_ann",
            "cvar_95",
            "crps",
            "pinball_mean",
            "picp_80",
            "picp_90",
            "pinaw_80",
            "pinaw_90",
            "var05_kupiec_p",
            "var05_christoffersen_p",
        )
        for k in expected_keys:
            assert k in m, f"Missing metric {k}"
            assert math.isfinite(float(m[k])), f"Non-finite metric {k}={m[k]}"

        assert m["rank_ic"] > 0.25
        assert m["auc_roc"] > 0.60
        assert 0.65 <= m["picp_80"] <= 0.95
        assert 0.80 <= m["picp_90"] <= 0.99

        rob = res["robustness"]
        assert len(rob["walk_forward_analysis"]["quarters"]) == 4
        assert set(rob["regime_robustness"].keys()) == {"Bull", "Bear", "HighVol", "LowVol"}
        assert "Worst5Pct_CrashDays" in rob["stress_testing"]
        assert "breakeven_bps_per_turnover" in rob["cost_sensitivity"]
        assert "asset_dropout_10pct" in rob["data_perturbation"]


def test_sealed_2024_holdout_fail_closed(tmp_path) -> None:
    arr = _make_synthetic_panel(n_sess=10, n_assets=10)
    bad_day = np.full_like(arr["day"], SEALED_HOLDOUT_EPOCH_DAY)
    npz_p = tmp_path / "leaky_2024.npz"
    np.savez(
        npz_p,
        ev_pred=arr["pred"],
        ev_y=arr["y"],
        ev_q=arr["q"],
        ev_vol=arr["vol"],
        ev_adv=arr["adv"],
        ev_exp=arr["exp"],
        ev_aid=arr["aid"],
        ev_day=bad_day,
        ev_bounds=np.asarray(arr["bounds"], dtype=np.int64),
        quantile_levels=np.asarray(QUANTILE_LEVELS_9),
    )
    with pytest.raises(ValueError, match="SEALED 2024"):
        load_canonical_eval_arrays(npz_p)


def test_dm_test_seed_stability_and_dominance_scoreboard() -> None:
    strong = _make_synthetic_panel(signal_strength=0.60, seed=11)
    weak = _make_synthetic_panel(signal_strength=0.05, seed=11)
    a_strong = audit_model_full_38metrics_and_robustness(
        strong, market="US", model_id="MARS_TITAN_STRONG", run_robustness=False
    )
    a_weak = audit_model_full_38metrics_and_robustness(
        weak, market="US", model_id="RIVAL_WEAK", run_robustness=False
    )
    dm = diebold_mariano_hac(
        a_strong["_session_series"]["net_1x"],
        a_weak["_session_series"]["net_1x"],
        higher_is_better=True,
    )
    assert dm["dm_stat"] > 2.0
    assert dm["p_value_a_better"] < 0.05

    sb = build_sota_dominance_scoreboard(our_audits=[a_strong], rival_audits=[a_weak])
    assert sb["total_metrics_compared"] >= 44
    assert sb["win_rate_pct"] > 80.0
    for var_key in ("var05_rate", "var05_kupiec_p", "var05_christoffersen_p"):
        assert var_key in sb["per_metric"], f"Missing VaR05 metric {var_key} in scoreboard"
    assert sb["per_metric"]["var05_rate"]["higher_is_better"] == "closest_to_0.05"

    st = summarize_seed_stability({"s11": a_strong, "s12": a_strong})
    assert st["n_seeds"] == 2
    assert st["metric_dispersion"]["rank_ic"]["std"] == 0.0


def test_p0_2_var05_low_rank_exposures_auto_fallback_to_ewma_portfolio() -> None:
    """P0-2: low-rank K<=4 exposures with latent sector covariance use causal ewma_portfolio."""
    rng = np.random.default_rng(2026)
    n_sess, n_assets = 180, 120
    n = n_sess * n_assets
    bounds = [(s * n_assets, (s + 1) * n_assets) for s in range(n_sess)]

    # 4 observed exposures + 4 UNOBSERVED latent sector factors driving cross-stock correlation
    exp_k4 = rng.standard_normal((n, 4)).astype(np.float64)
    exp_k8 = rng.standard_normal((n, 8)).astype(np.float64)
    assert resolve_var_cov_mode(exp_k4, var_cov_mode="auto") == "causal_corr_ewma"
    assert resolve_var_cov_mode(exp_k8, var_cov_mode="auto") == "auto"
    assert resolve_var_cov_mode(None, var_cov_mode="auto") == "causal_corr_ewma"

    sectors = np.arange(n_assets) % 4
    sector_mat = np.eye(4, dtype=np.float64)[sectors]  # [N, 4] latent sector loadings
    # Prediction loads on latent sector alpha (orthogonal to exp_k4!)
    pred = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    vol = np.full(n, 0.02, dtype=np.float64)
    for _s, (lo, hi) in enumerate(bounds):
        sec_shocks = rng.normal(0.0, 0.020, size=4)
        idio = rng.normal(0.0, 0.015, size=n_assets)
        p_s = (sector_mat @ np.array([0.004, -0.004, 0.003, -0.003])) + rng.normal(
            0.0, 0.002, size=n_assets
        )
        pred[lo:hi] = p_s
        y[lo:hi] = p_s + sector_mat @ sec_shocks + idio
    # Exact calibrated per-asset quantiles (total marginal sd = sqrt(0.020^2 + 0.015^2) = 0.025)
    z_q = np.array([-2.326, -1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645, 2.326])
    q = pred[:, None] + 0.025 * z_q[None, :]
    arr = {
        "pred": pred,
        "y": y,
        "q": q,
        "prob_up": 1.0 / (1.0 + np.exp(-np.clip(pred / 0.01, -8.0, 8.0))),
        "vol": vol,
        "adv": np.full(n, 5e7, dtype=np.float64),
        "exp": exp_k4,
        "aid": np.tile(np.arange(n_assets, dtype=np.int64), n_sess),
        "day": np.repeat(np.arange(19000, 19000 + n_sess, dtype=np.int64), n_assets),
        "bounds": bounds,
        "nan_count": 0,
        "max_day": 19000 + n_sess - 1,
    }

    # Explicit 4-factor mode underestimates portfolio sigma & fails Kupiec severely
    res_fac = audit_model_full_38metrics_and_robustness(
        arr, market="CN", model_id="M_FAC4", run_robustness=False, var_cov_mode="factor_ewma"
    )
    assert res_fac["metrics_42"]["var05_rate"] > 0.18
    assert res_fac["metrics_42"]["var05_kupiec_p"] < 1e-6

    # Default `var_cov_mode="auto"` uses model-coupled `causal_corr_ewma` -> calibrated ~5% VaR!
    res_auto = audit_model_full_38metrics_and_robustness(
        arr, market="CN", model_id="M_AUTO", run_robustness=False, var_cov_mode="auto"
    )
    assert res_auto["var05_cov_mode"] == "causal_corr_ewma"
    assert 0.02 <= float(res_auto["metrics_42"]["var05_rate"]) <= 0.11
    assert float(res_auto["metrics_42"]["var05_kupiec_p"]) > 0.05
    assert float(res_auto["metrics_42"]["var05_cc_p"]) > 0.05

    # Model-coupled proof (P1-3): 0.35x too-narrow quantiles MUST STILL FAIL Kupiec & CC!
    arr_bad_q = dict(arr, q=pred[:, None] + (0.35 * 0.025) * z_q[None, :])
    res_bad = audit_model_full_38metrics_and_robustness(
        arr_bad_q, market="CN", model_id="M_BADQ", run_robustness=False, var_cov_mode="auto"
    )
    assert float(res_bad["metrics_42"]["var05_kupiec_p"]) < 0.01
    assert float(res_bad["metrics_42"]["var05_cc_p"]) < 0.01

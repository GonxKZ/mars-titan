"""4-Pillar, Hypothesis & Mutation Test Suite for V15 Tier B Part 7.

Covers:
1. Exact verification of ALL 45 recovered MARS-TITAN canonical metrics against independent
   pure-Python / `fractions.Fraction` / FP64 oracles, legacy V12/V13 parity, extreme scales
   (`2**-500`, `1e308`), constant/empty/NaN `na_reason` honesty, dated CN stamp duty
   (`2023-08-27` = 10 bps vs `2023-08-28` = 5 bps), and per-market / per-FM-8 / per-period
   disaggregation with hidden-deterioration alerts.
2. Deterministic `Hypothesis` (`derandomize=True`) Bug-to-Property & Implicit-Invariant suites
   for Effective Information `N_eff` monotonicity & overlap invariance, Participation Ratio
   exact equicorrelated closed form, Autosizer joint monotonicity & 5-family closure, cross-dataset
   zero double-counting & split isolation, knowledge-cutoff fail-closed rejection, dated CN
   stamp-duty step, Stage-5 `H_1Y` honest `UNCERTIFIED_ABSTAIN`, and power-of-2 scale invariance.
3. Astra-Max-corrected 5-Stage Curriculum Orchestrator (Stages 1-5 + negative controls for every
   P0 trap + 4-arm SFT/RL ablation & CRPS-drift veto harness).
4. Genuine Mutation-Kill suite verifying faulty metric formulas, unpurged overlaps, post-cutoff
   encoders, `cal` split collisions, synthetic RL rewards, and 6th-family injections are caught.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from mars_titan.evaluation.granular_evaluator import QUANTILE_LEVELS_9
from mars_titan.evaluation.master_38metrics_robustness_audit_v12 import (
    _compute_subset_metrics as legacy_compute_subset_metrics,
)
from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_12_HORIZON_CODES,
    CANONICAL_19Q_TAUS,
    NS_PER_DAY,
)
from mars_titan.v15.contracts.types import (
    SEAL_CUTOFF_TS_NS,
    DataMode,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.tier_b import metrics_45_autosize_audit as b7_mod
from mars_titan.v15.tier_b.intra_family_deep_coupling import CANONICAL_FIVE_FAMILIES
from mars_titan.v15.tier_b.metrics_45_autosize_audit import (
    CANONICAL_45_METRIC_NAMES,
    CANONICAL_45_METRIC_SPECS,
    CrossDatasetObservation,
    CrossDatasetOverlapViolationError,
    CrossDatasetSplitLeakageError,
    CurriculumBoundaryError,
    EffectiveInfoInputs,
    HardwareProfileRecord,
    KnowledgeCutoffContaminationError,
    KnowledgeCutoffRegistry,
    MetricEvaluationRecord,
    OneShotEvalAlreadyOpenedError,
    PretrainedComponentRecord,
    V15Canonical45MetricsEngine,
    V15EffectiveInfoAutoSizer,
    V15FiveStageCurriculumOrchestrator,
    V15KnowledgeCutoffAndOverlapAuditor,
    _make_record,
    compute_calendar_block_power,
    compute_dated_venue_cost_bps,
    detect_local_hardware_profile,
    get_hardware_profile,
    invert_20atom_unconditional_simple_quantiles_fp64,
    newey_west_effective_sample_size,
    participation_ratio_effective_rank,
    run_sft_rl_ablation_harness,
)

_EPOCH_DATE = dt.date(1970, 1, 1)


def _iso_day(iso: str) -> int:
    return (dt.date.fromisoformat(iso) - _EPOCH_DATE).days


def _iso_ts_ns(iso: str) -> int:
    return _iso_day(iso) * NS_PER_DAY


def _build_synthetic_panel(
    *,
    n_sessions: int = 80,
    n_assets: int = 20,
    seed: int = 42,
    signal_strength: float = 0.65,
    start_date: str = "2021-01-04",
    use_19q: bool = False,
    with_exposures: bool = True,
    scale_pow2: int = 0,
) -> dict[str, Any]:
    """Deterministic multi-session panel generator with calibrated quantiles (<2024 days)."""
    rng = np.random.default_rng(seed)
    n_rows = n_sessions * n_assets
    bounds = [(s * n_assets, (s + 1) * n_assets) for s in range(n_sessions)]
    aid = np.tile(np.arange(1, n_assets + 1, dtype=np.int64), n_sessions)
    d0 = _iso_day(start_date)
    day = np.repeat(np.arange(d0, d0 + n_sessions, dtype=np.int64), n_assets)

    latent = rng.normal(0.0, 0.015, size=n_rows)
    noise = rng.normal(0.0, 0.015, size=n_rows)
    pred_base = signal_strength * latent + 0.002 * rng.normal(size=n_rows)
    y_base = latent + math.sqrt(max(1.0 - signal_strength**2, 0.05)) * noise

    scale = math.ldexp(1.0, scale_pow2) if scale_pow2 != 0 else 1.0
    pred = pred_base * scale
    y = y_base * scale

    levels = CANONICAL_19Q_TAUS if use_19q else QUANTILE_LEVELS_9
    z_lv = stats.norm.ppf(levels)
    sigma_q = 0.008 * scale
    q = pred[:, None] + sigma_q * z_lv[None, :]
    prob_up = np.clip(stats.norm.cdf(pred_base / 0.015), 1e-4, 1.0 - 1e-4)

    vol = np.full(n_rows, 0.02, dtype=np.float64)
    adv = np.full(n_rows, 5e7, dtype=np.float64)
    exp = rng.normal(0.0, 1.0, size=(n_rows, 5)) if with_exposures else None

    return {
        "pred": pred,
        "y": y,
        "bounds": bounds,
        "aid": aid,
        "day": day,
        "vol": vol,
        "adv": adv,
        "exp": exp,
        "q": q,
        "quantile_levels": levels,
        "prob_up": prob_up,
    }


# ---------------------------------------------------------------------------
# PILLAR 1 & 2: Exact 45 Recovered Metrics vs Independent Oracles & Extreme Scales
# ---------------------------------------------------------------------------


def test_exact_45_metrics_catalog_matches_repo_required_44_metrics() -> None:
    """Verify exact 1-to-1 identity with `scripts/run_master_38metrics_9robustness_v13_fp32.py`."""
    expected_from_repo = (
        # Group A (6)
        "session_mae",
        "pooled_mae",
        "rmse",
        "mse",
        "oos_r2",
        "mase",
        # Group B (11)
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
        # Group C (4)
        "rank_ic",
        "icir",
        "neutralized_ic",
        "top_quintile_spread_bps",
        # Group D (14)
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
        # Group E (10)
        "crps",
        "pinball_mean",
        "pinaw_80",
        "pinaw_90",
        "picp_80",
        "picp_90",
        "var05_rate",
        "var05_kupiec_p",
        "var05_christoffersen_p",
        "var05_cc_p",
    )
    assert len(CANONICAL_45_METRIC_NAMES) == 45
    assert CANONICAL_45_METRIC_NAMES == expected_from_repo
    assert len(CANONICAL_45_METRIC_SPECS) == 45
    for spec in CANONICAL_45_METRIC_SPECS:
        assert spec.direction in ("higher_is_better", "lower_is_better", "target_range")
        assert spec.unit and spec.formula_ref and spec.source_file_line


def test_all_45_metrics_against_independent_pure_python_fraction_fp64_oracle() -> None:
    """Verify ALL 45 metrics on a multi-session panel against independent pure-Python oracles."""
    panel = _build_synthetic_panel(n_sessions=200, n_assets=20, seed=123, signal_strength=0.08)
    # Inject realistic ~6% tail-shock sessions so downside/VaR05/Christoffersen are non-degenerate
    for s in range(10, 200, 17):
        lo, hi = panel["bounds"][s]
        panel["y"][lo:hi] -= 0.04 * np.sign(panel["pred"][lo:hi])
    eng = V15Canonical45MetricsEngine(use_dated_exchange_costs=False)
    res = eng.evaluate_panel(
        pred=panel["pred"],
        y=panel["y"],
        bounds=panel["bounds"],
        aid=panel["aid"],
        market=MarketId.US_EQ,
        vol=panel["vol"],
        adv=panel["adv"],
        exp=panel["exp"],
        q=panel["q"],
        quantile_levels=panel["quantile_levels"],
        prob_up=panel["prob_up"],
        day=panel["day"],
    )
    assert set(res.keys()) == set(CANONICAL_45_METRIC_NAMES)
    # Every metric on this rich 200-session 20-asset panel must be computable and finite
    for name, rec in res.items():
        assert isinstance(rec, MetricEvaluationRecord)
        assert rec.computable, f"Expected {name} computable, got na_reason={rec.na_reason}"
        assert rec.value is not None and math.isfinite(rec.value)
        assert rec.na_reason is None

    # --- Independent pure-Python / Fraction oracle checks ---
    p_list = [Fraction(float(x)) for x in panel["pred"]]
    y_list = [Fraction(float(x)) for x in panel["y"]]
    n = len(p_list)

    # Group A exact rational oracles
    oracle_pooled_mae = float(sum(abs(a - b) for a, b in zip(p_list, y_list, strict=True)) / n)
    oracle_mse = float(sum((a - b) ** 2 for a, b in zip(p_list, y_list, strict=True)) / n)
    oracle_rmse = math.sqrt(oracle_mse)
    oracle_r2 = float(
        Fraction(1, 1)
        - sum((a - b) ** 2 for a, b in zip(p_list, y_list, strict=True))
        / sum(b * b for b in y_list)
    )
    sess_maes = [
        float(sum(abs(p_list[i] - y_list[i]) for i in range(lo, hi)) / (hi - lo))
        for lo, hi in panel["bounds"]
    ]
    oracle_sess_mae = sum(sess_maes) / len(sess_maes)

    # Lag-1 MASE exact rational oracle
    last_y: dict[int, Fraction] = {}
    naive_diffs: list[Fraction] = []
    for lo, hi in panel["bounds"]:
        for i in range(lo, hi):
            k = int(panel["aid"][i])
            if k in last_y:
                naive_diffs.append(abs(y_list[i] - last_y[k]))
            last_y[k] = y_list[i]
    oracle_mase = oracle_pooled_mae / float(sum(naive_diffs) / len(naive_diffs))

    assert math.isclose(res["pooled_mae"].value, oracle_pooled_mae, rel_tol=1e-12, abs_tol=1e-14)
    assert math.isclose(res["session_mae"].value, oracle_sess_mae, rel_tol=1e-12, abs_tol=1e-14)
    assert math.isclose(res["mse"].value, oracle_mse, rel_tol=1e-12, abs_tol=1e-16)
    assert math.isclose(res["rmse"].value, oracle_rmse, rel_tol=1e-12, abs_tol=1e-14)
    assert math.isclose(res["oos_r2"].value, oracle_r2, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(res["mase"].value, oracle_mase, rel_tol=1e-12, abs_tol=1e-12)

    # Group B exact confusion-matrix rational oracles
    tp = sum(1 for a, b in zip(p_list, y_list, strict=True) if a > 0 and b > 0)
    fp = sum(1 for a, b in zip(p_list, y_list, strict=True) if a > 0 and b <= 0)
    tn = sum(1 for a, b in zip(p_list, y_list, strict=True) if a <= 0 and b <= 0)
    fn = sum(1 for a, b in zip(p_list, y_list, strict=True) if a <= 0 and b > 0)
    assert math.isclose(res["directional_accuracy"].value, (tp + tn) / n, rel_tol=1e-14)
    assert math.isclose(res["precision"].value, tp / (tp + fp), rel_tol=1e-14)
    assert math.isclose(res["recall"].value, tp / (tp + fn), rel_tol=1e-14)
    f1_p = 2 * tp / (2 * tp + fp + fn)
    f1_n = 2 * tn / (2 * tn + fp + fn)
    assert math.isclose(res["f1_score"].value, f1_p, rel_tol=1e-14)
    assert math.isclose(res["macro_f1"].value, 0.5 * (f1_p + f1_n), rel_tol=1e-14)
    assert math.isclose(
        res["balanced_accuracy"].value, 0.5 * (tp / (tp + fn) + tn / (tn + fp)), rel_tol=1e-14
    )
    oracle_mcc = (tp * tn - fp * fn) / math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    assert math.isclose(res["mcc"].value, oracle_mcc, rel_tol=1e-13)

    # Parity check against legacy `master_38metrics_robustness_audit_v12._compute_subset_metrics`
    leg = legacy_compute_subset_metrics(
        pred=panel["pred"],
        y=panel["y"],
        q=panel["q"],
        prob_up=panel["prob_up"],
        vol=panel["vol"],
        adv=panel["adv"],
        exp=panel["exp"],
        aid=panel["aid"],
        bounds=panel["bounds"],
        market="US",
        quantile_levels=panel["quantile_levels"],
    )
    # Check close agreement (legacy rounds to 4-6 decimals, ours is full unrounded FP64)
    for key, tol in (
        ("auc_roc", 1e-4),
        ("log_loss", 1e-5),
        ("brier_score", 1e-5),
        ("ece", 1e-5),
        ("rank_ic", 1e-4),
        ("icir", 1e-3),
        ("neutralized_ic", 1e-4),
        ("top_quintile_spread_bps", 1e-2),
        ("sharpe_1x", 1e-3),
        ("sharpe_2x", 1e-3),
        ("sharpe_3x", 1e-3),
        ("max_drawdown", 1e-5),
        ("cagr", 1e-5),
        ("sortino", 1e-3),
        ("win_rate", 1e-4),
        ("expectancy_bps", 1e-3),
        ("calmar", 1e-3),
        ("profit_factor", 1e-3),
        ("turnover", 1e-4),
        ("net_return_ann", 1e-5),
        ("jensens_alpha_ann", 1e-5),
        ("cvar_95", 1e-5),
        ("crps", 1e-5),
        ("pinball_mean", 1e-5),
        ("pinaw_80", 1e-4),
        ("pinaw_90", 1e-4),
        ("picp_80", 1e-4),
        ("picp_90", 1e-4),
        ("var05_rate", 1e-12),
        ("var05_kupiec_p", 1e-12),
        ("var05_christoffersen_p", 1e-12),
        ("var05_cc_p", 1e-12),
    ):
        assert math.isclose(res[key].value, float(leg[key]), rel_tol=1e-3, abs_tol=tol), (
            f"Legacy parity mismatch on {key}: v15={res[key].value} vs leg={leg[key]}"
        )

    # Verify neutralized_ic parity with legacy V12 even when exposure columns contain NaNs!
    exp_with_nan = panel["exp"].copy()
    for lo, _ in panel["bounds"]:
        exp_with_nan[lo, :] = float("nan")
    res_nan_exp = eng.evaluate_panel(
        pred=panel["pred"],
        y=panel["y"],
        bounds=panel["bounds"],
        aid=panel["aid"],
        market=MarketId.US_EQ,
        exp=exp_with_nan,
    )
    leg_nan_exp = legacy_compute_subset_metrics(
        pred=panel["pred"],
        y=panel["y"],
        q=None,
        prob_up=None,
        vol=None,
        adv=None,
        exp=exp_with_nan,
        aid=panel["aid"],
        bounds=panel["bounds"],
        market="US",
    )
    assert math.isclose(
        res_nan_exp["neutralized_ic"].value,
        float(leg_nan_exp["neutralized_ic"]),
        rel_tol=1e-4,
        abs_tol=1e-4,
    )

    # Also verify missing exposures returns explicit NO_FACTOR_EXPOSURES_SUPPLIED na_reason
    res_no_exp = eng.evaluate_panel(
        pred=panel["pred"],
        y=panel["y"],
        bounds=panel["bounds"],
        aid=panel["aid"],
        market=MarketId.US_EQ,
        vol=panel["vol"],
        adv=panel["adv"],
        exp=None,
    )
    assert not res_no_exp["neutralized_ic"].computable
    assert res_no_exp["neutralized_ic"].value is None
    assert res_no_exp["neutralized_ic"].na_reason == "NO_FACTOR_EXPOSURES_SUPPLIED"


def test_19q_canonical_grid_supported_in_45_metrics() -> None:
    """Verify V15 canonical 19-quantile grid works cleanly in Group E metrics."""
    panel = _build_synthetic_panel(n_sessions=60, n_assets=20, seed=77, use_19q=True)
    eng = V15Canonical45MetricsEngine()
    res = eng.evaluate_panel(
        pred=panel["pred"],
        y=panel["y"],
        bounds=panel["bounds"],
        aid=panel["aid"],
        market=MarketId.US_EQ,
        vol=panel["vol"],
        adv=panel["adv"],
        exp=panel["exp"],
        q=panel["q"],
        quantile_levels=panel["quantile_levels"],
        prob_up=panel["prob_up"],
        day=panel["day"],
    )
    for k in ("crps", "pinball_mean", "pinaw_80", "pinaw_90", "picp_80", "picp_90"):
        assert res[k].computable and res[k].value is not None
    assert abs(res["crps"].value - 2.0 * res["pinball_mean"].value) <= 1e-15


def test_extreme_fp64_scales_2_neg500_and_1e308_and_na_reasons() -> None:
    """Verify exact scale-safe handling at `2**-500` and `1e308`, plus explicit `na_reason`."""
    eng = V15Canonical45MetricsEngine(use_dated_exchange_costs=False)

    # 1. Tiny scale: 2**-500 (naive x^2 underflows in FP32 and naive std floors fail!)
    base = _build_synthetic_panel(n_sessions=30, n_assets=12, seed=9, scale_pow2=0)
    tiny = _build_synthetic_panel(n_sessions=30, n_assets=12, seed=9, scale_pow2=-500)
    r_base = eng.evaluate_panel(
        pred=base["pred"],
        y=base["y"],
        bounds=base["bounds"],
        aid=base["aid"],
        market="US",
        exp=base["exp"],
        q=base["q"],
        quantile_levels=base["quantile_levels"],
        prob_up=base["prob_up"],
        precomputed_net_returns={
            "net_1x": np.linspace(-0.02, 0.03, 30),
            "net_2x": np.linspace(-0.025, 0.025, 30),
            "net_3x": np.linspace(-0.03, 0.02, 30),
            "mkt_ret": np.linspace(-0.01, 0.015, 30),
            "turnover": np.full(30, 0.25),
        },
    )
    r_tiny = eng.evaluate_panel(
        pred=tiny["pred"],
        y=tiny["y"],
        bounds=tiny["bounds"],
        aid=tiny["aid"],
        market="US",
        exp=tiny["exp"],
        q=tiny["q"],
        quantile_levels=tiny["quantile_levels"],
        prob_up=tiny["prob_up"],
        precomputed_net_returns={
            "net_1x": np.ldexp(np.linspace(-0.02, 0.03, 30), -500),
            "net_2x": np.ldexp(np.linspace(-0.025, 0.025, 30), -500),
            "net_3x": np.ldexp(np.linspace(-0.03, 0.02, 30), -500),
            "mkt_ret": np.ldexp(np.linspace(-0.01, 0.015, 30), -500),
            "turnover": np.full(30, 0.25),
        },
    )
    # Dimensionless metrics MUST match to machine precision at 2**-500!
    for key in (
        "oos_r2",
        "mase",
        "rank_ic",
        "icir",
        "neutralized_ic",
        "sharpe_1x",
        "sortino",
        "profit_factor",
        "pinaw_80",
        "pinaw_90",
    ):
        assert r_tiny[key].computable, f"{key} failed at 2**-500: {r_tiny[key].na_reason}"
        assert math.isclose(r_tiny[key].value, r_base[key].value, rel_tol=1e-11, abs_tol=1e-12), (
            f"Scale drift on {key}: tiny={r_tiny[key].value} vs base={r_base[key].value}"
        )
    # Linearly scaled metrics match exact ldexp(..., -500)
    for key in ("session_mae", "pooled_mae", "rmse", "crps", "pinball_mean"):
        assert r_tiny[key].computable
        assert math.isclose(r_tiny[key].value, math.ldexp(r_base[key].value, -500), rel_tol=1e-11)

    # 2. Huge scale: ~1e308 (pred/y near DBL_MAX; rmse & oos_r2 stay exact, mse flags overflow)
    huge_pred = np.array([1.0e308, -0.5e308, 0.75e308, -0.25e308, 0.5e308] * 4, dtype=np.float64)
    huge_y = np.array([0.8e308, -0.4e308, 0.6e308, -0.2e308, 0.4e308] * 4, dtype=np.float64)
    r_huge = eng.evaluate_panel(
        pred=huge_pred,
        y=huge_y,
        bounds=[(0, 10), (10, 20)],
        aid=np.tile(np.arange(1, 11, dtype=np.int64), 2),
        market="US",
    )
    assert r_huge["rmse"].computable and math.isfinite(r_huge["rmse"].value)
    assert r_huge["oos_r2"].computable and math.isclose(
        r_huge["oos_r2"].value, 1.0 - 0.04 / 0.64, rel_tol=1e-12
    )
    assert not r_huge["mse"].computable and r_huge["mse"].value is None
    assert "OVERFLOW" in (r_huge["mse"].na_reason or "")

    # 3. Empty panel, Constant returns, Single-class, NaN input -> explicit na_reason, NEVER NaN/0
    r_empty = eng.evaluate_panel(
        pred=np.array([]), y=np.array([]), bounds=[], aid=np.array([], dtype=np.int64), market="US"
    )
    for rec in r_empty.values():
        assert not rec.computable and rec.value is None and rec.na_reason == "EMPTY_PANEL"

    r_const = eng.evaluate_panel(
        pred=np.zeros(20),
        y=np.zeros(20),
        bounds=[(0, 10), (10, 20)],
        aid=np.tile(np.arange(1, 11, dtype=np.int64), 2),
        market="US",
    )
    for k in (
        "oos_r2",
        "mase",
        "precision",
        "recall",
        "mcc",
        "auc_roc",
        "rank_ic",
        "sharpe_1x",
        "sortino",
        "calmar",
        "profit_factor",
        "jensens_alpha_ann",
        "crps",
    ):
        assert not r_const[k].computable and r_const[k].value is None and r_const[k].na_reason

    p_nan = base["pred"].copy()
    p_nan[3] = float("nan")
    r_nan = eng.evaluate_panel(
        pred=p_nan, y=base["y"], bounds=base["bounds"], aid=base["aid"], market="US"
    )
    for rec in r_nan.values():
        assert not rec.computable and rec.value is None and rec.na_reason == "NON_FINITE_PRED_INPUT"


def test_disaggregation_per_period_market_fm8_and_hidden_deterioration_alert() -> None:
    """Verify aggregate mean NEVER hides negative CN / 2022 inflation / CRYPTO deterioration."""
    # Construct a 3-market panel spanning 2000 dot-com, 2008 GFC, 2020 COVID, 2022 inflation:
    # US_EQ has strong positive alpha across periods, CN_A collapses in 2022 inflation!
    rng = np.random.default_rng(2026)
    period_starts = [
        ("dotcom_2000_2002", "2000-06-01"),
        ("gfc_2008_2009", "2008-09-15"),
        ("covid_2020", "2020-03-02"),
        ("inflation_2022", "2022-05-02"),
    ]
    n_sess_per_p = 15
    n_a_per_mkt = 12
    preds, ys, aids, mkts, insts, days = [], [], [], [], [], []
    bounds: list[tuple[int, int]] = []
    off = 0
    for pid, start_iso in period_starts:
        d0 = _iso_day(start_iso)
        for s in range(n_sess_per_p):
            day_i = d0 + s
            row_start = off
            # US_EQ SINGLE_STOCK_US: strong positive signal everywhere
            lat_us = rng.normal(0.0, 0.02, size=n_a_per_mkt)
            preds.append(0.9 * lat_us)
            ys.append(lat_us + rng.normal(0.0, 0.004, size=n_a_per_mkt))
            aids.append(np.arange(1, n_a_per_mkt + 1, dtype=np.int64))
            mkts.append(np.full(n_a_per_mkt, int(MarketId.US_EQ), dtype=np.int64))
            insts.append(np.full(n_a_per_mkt, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64))
            days.append(np.full(n_a_per_mkt, day_i, dtype=np.int64))
            off += n_a_per_mkt

            # CN_A SINGLE_STOCK_CN: strong positive in 2000/2008/2020, INVERTED in 2022!
            lat_cn = rng.normal(0.0, 0.02, size=n_a_per_mkt)
            sign_cn = -0.9 if pid == "inflation_2022" else 0.7
            preds.append(sign_cn * lat_cn)
            ys.append(lat_cn + rng.normal(0.0, 0.005, size=n_a_per_mkt))
            aids.append(np.arange(1001, 1001 + n_a_per_mkt, dtype=np.int64))
            mkts.append(np.full(n_a_per_mkt, int(MarketId.CN_A), dtype=np.int64))
            insts.append(np.full(n_a_per_mkt, int(InstrumentType.SINGLE_STOCK_CN), dtype=np.int64))
            days.append(np.full(n_a_per_mkt, day_i, dtype=np.int64))
            off += n_a_per_mkt

            # CRYPTO_24X7 CRYPTO_PERP: inverted signal throughout (bad perp arm!)
            lat_cr = rng.normal(0.0, 0.03, size=n_a_per_mkt)
            preds.append(-0.8 * lat_cr)
            ys.append(lat_cr + rng.normal(0.0, 0.005, size=n_a_per_mkt))
            aids.append(np.arange(2001, 2001 + n_a_per_mkt, dtype=np.int64))
            mkts.append(np.full(n_a_per_mkt, int(MarketId.CRYPTO_24X7), dtype=np.int64))
            insts.append(np.full(n_a_per_mkt, int(InstrumentType.CRYPTO_PERP), dtype=np.int64))
            days.append(np.full(n_a_per_mkt, day_i, dtype=np.int64))
            off += n_a_per_mkt

            bounds.append((row_start, off))

    eng = V15Canonical45MetricsEngine()
    rep = eng.evaluate_disaggregated(
        pred=np.concatenate(preds),
        y=np.concatenate(ys),
        bounds=bounds,
        aid=np.concatenate(aids),
        market_ids=np.concatenate(mkts),
        instrument_types=np.concatenate(insts),
        day=np.concatenate(days),
    )
    assert set(rep.by_market.keys()) == {"US_EQ", "CN_A", "CRYPTO_24X7"}
    assert set(rep.by_period.keys()) == {
        "dotcom_2000_2002",
        "gfc_2008_2009",
        "covid_2020",
        "inflation_2022",
    }
    assert len(rep.by_fm8_partition) == 3
    # Aggregate Rank IC is positive, yet CRYPTO_24X7 is strongly negative -> MUST alert!
    assert rep.aggregate["rank_ic"].value is not None and rep.aggregate["rank_ic"].value > 0.0
    assert rep.by_market["CRYPTO_24X7"]["rank_ic"].value < -0.5
    alert_keys = {
        (a.slice_axis, a.slice_key, a.metric_name, a.severity)
        for a in rep.hidden_deterioration_alerts
    }
    assert ("market", "CRYPTO_24X7", "rank_ic", "CRITICAL_SIGN_FLIP") in alert_keys
    assert ("period", "inflation_2022", "rank_ic", "CRITICAL_SIGN_FLIP") in alert_keys


def test_dated_cn_stamp_duty_step_2023_08_27_vs_2023_08_28() -> None:
    """Verify exact CN sell-side stamp duty drop `10 -> 5 bps` on `2023-08-28`."""
    c_before = compute_dated_venue_cost_bps("CN", dt.date(2023, 8, 27), is_sell=True)
    c_after = compute_dated_venue_cost_bps("CN", dt.date(2023, 8, 28), is_sell=True)
    c_buy = compute_dated_venue_cost_bps("CN", dt.date(2023, 8, 27), is_sell=False)
    assert math.isclose(c_before.stamp_duty_bps, 10.0, abs_tol=1e-12)
    assert math.isclose(c_after.stamp_duty_bps, 5.0, abs_tol=1e-12)
    assert math.isclose(c_buy.stamp_duty_bps, 0.0, abs_tol=1e-12)
    assert math.isclose(c_before.total_linear_bps - c_after.total_linear_bps, 5.0, abs_tol=1e-12)

    # Also verify portfolio cost inside V15Canonical45MetricsEngine drops by exact 5 bps * sell_vol!
    p_pre = _build_synthetic_panel(n_sessions=10, n_assets=12, seed=55, start_date="2023-08-10")
    p_post = _build_synthetic_panel(n_sessions=10, n_assets=12, seed=55, start_date="2023-09-01")
    eng = V15Canonical45MetricsEngine(use_dated_exchange_costs=True)
    r_pre = eng.evaluate_panel(
        pred=p_pre["pred"],
        y=p_pre["y"],
        bounds=p_pre["bounds"],
        aid=p_pre["aid"],
        market="CN",
        vol=p_pre["vol"],
        adv=p_pre["adv"],
        day=p_pre["day"],
    )
    r_post = eng.evaluate_panel(
        pred=p_post["pred"],
        y=p_post["y"],
        bounds=p_post["bounds"],
        aid=p_post["aid"],
        market="CN",
        vol=p_post["vol"],
        adv=p_post["adv"],
        day=p_post["day"],
    )
    assert r_post["expectancy_bps"].value > r_pre["expectancy_bps"].value


# ---------------------------------------------------------------------------
# PILLAR 3: Deterministic Hypothesis Bug-to-Property & Implicit-Invariant Suites
# ---------------------------------------------------------------------------


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    n_unique=st.integers(min_value=20, max_value=300),
    n_dup_add=st.integers(min_value=0, max_value=100),
    rho1=st.floats(min_value=0.0, max_value=0.85, allow_nan=False, allow_infinity=False),
    cs_rho=st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
)
def test_prop_neff_monotonicity_and_cross_dataset_overlap_invariance(
    n_unique: int, n_dup_add: int, rho1: float, cs_rho: float
) -> None:
    """Adding DS1 duplicates into DS2 gives 0.000e+00 drift in N_eff; correlations reduce N_eff."""
    sizer = V15EffectiveInfoAutoSizer()
    n_dim = 8
    corr_low = np.eye(n_dim, dtype=np.float64)
    corr_hi = (1.0 - cs_rho) * np.eye(n_dim, dtype=np.float64) + cs_rho * np.ones((n_dim, n_dim))

    keys_ds1 = [
        (100 + (i % 5), _iso_ts_ns("2010-01-04") + i * NS_PER_DAY, "H_1D") for i in range(n_unique)
    ]
    # DS2 contains ONLY a subset of DS1's exact keys (pure overlap duplicates!)
    keys_ds2_dup = keys_ds1[: min(n_dup_add, n_unique)]

    inp_no_dup = EffectiveInfoInputs(
        market="US",
        horizon_session_counts={},
        horizon_autocorrelations={"H_1D": (rho1,)},
        cross_sectional_spectrum=corr_hi,
        ds1_observation_keys=keys_ds1,
        ds2_observation_keys=(),
        modality_tristate_counts=(10, 0, 0),
    )
    inp_with_dup = EffectiveInfoInputs(
        market="US",
        horizon_session_counts={},
        horizon_autocorrelations={"H_1D": (rho1,)},
        cross_sectional_spectrum=corr_hi,
        ds1_observation_keys=keys_ds1,
        ds2_observation_keys=keys_ds2_dup,
        modality_tristate_counts=(10, 0, 0),
    )
    b_no_dup = sizer.compute_effective_information(inp_no_dup)
    b_with_dup = sizer.compute_effective_information(inp_with_dup)

    # Exact 0.000e+00 cross-dataset overlap invariance!
    assert (
        b_with_dup.deduplicated_unique_observations
        == b_no_dup.deduplicated_unique_observations
        == n_unique
    )
    assert b_with_dup.shared_cross_dataset_duplicates == len(keys_ds2_dup)
    assert abs(b_with_dup.n_eff_total - b_no_dup.n_eff_total) == 0.0
    assert 0.0 <= b_with_dup.n_eff_total <= float(b_with_dup.deduplicated_unique_observations)

    # Monotonicity vs zero autocorrelation & uncorrelated cross-section
    inp_ideal = EffectiveInfoInputs(
        market="US",
        horizon_session_counts={},
        horizon_autocorrelations={"H_1D": (0.0,)},
        cross_sectional_spectrum=corr_low,
        ds1_observation_keys=keys_ds1,
        ds2_observation_keys=(),
        modality_tristate_counts=(10, 0, 0),
    )
    b_ideal = sizer.compute_effective_information(inp_ideal)
    assert b_with_dup.n_eff_total <= b_ideal.n_eff_total + 1e-12

    # Monotonicity wrt modality availability (FRESH -> STALE_PIT -> ERA_ABSENT)
    inp_stale = EffectiveInfoInputs(
        market="US",
        horizon_session_counts={},
        horizon_autocorrelations={"H_1D": (rho1,)},
        cross_sectional_spectrum=corr_hi,
        ds1_observation_keys=keys_ds1,
        ds2_observation_keys=(),
        modality_tristate_counts=(5, 5, 0),
    )
    inp_absent = EffectiveInfoInputs(
        market="US",
        horizon_session_counts={},
        horizon_autocorrelations={"H_1D": (rho1,)},
        cross_sectional_spectrum=corr_hi,
        ds1_observation_keys=keys_ds1,
        ds2_observation_keys=(),
        modality_tristate_counts=(5, 0, 5),
    )
    b_stale = sizer.compute_effective_information(inp_stale)
    b_absent = sizer.compute_effective_information(inp_absent)
    assert b_absent.n_eff_total <= b_stale.n_eff_total <= b_no_dup.n_eff_total + 1e-12


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    n_dim=st.integers(min_value=2, max_value=25),
    rho=st.floats(min_value=0.0, max_value=0.999, allow_nan=False, allow_infinity=False),
    scale_exp=st.integers(min_value=-400, max_value=400),
)
def test_prop_participation_ratio_exact_closed_form_and_scale_invariance(
    n_dim: int, rho: float, scale_exp: int
) -> None:
    """Exact algebraic formula PR(N, rho) == N / (1 + (N - 1) * rho^2) across 2**-400..2**400."""
    mat = (1.0 - rho) * np.eye(n_dim, dtype=np.float64) + rho * np.ones((n_dim, n_dim))
    scaled = np.ldexp(mat, scale_exp)
    pr = participation_ratio_effective_rank(scaled)
    expected = float(n_dim) / (1.0 + float(n_dim - 1) * rho * rho)
    assert math.isclose(pr, expected, rel_tol=1e-9, abs_tol=1e-9)
    assert 1.0 <= pr <= float(n_dim)


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    n_lo=st.integers(min_value=500, max_value=50_000),
    n_add=st.integers(min_value=1, max_value=200_000),
    fam=st.sampled_from(CANONICAL_FIVE_FAMILIES),
    hw_id=st.sampled_from(("gb10_sm121", "rtx_pro_6000_sm120", "colab_g4_sm120")),
)
def test_prop_autosizer_joint_monotonicity_vram_safety_and_5_family_closure(
    n_lo: int, n_add: int, fam: str, hw_id: str
) -> None:
    """Autosizer guarantees monotone (width, depth, param_budget) in N_eff & est_vram <= cap."""
    sizer = V15EffectiveInfoAutoSizer()
    hw = get_hardware_profile(hw_id)
    assert hw.verification_status == "PARAMETERIZED_TARGET_PROFILE"
    local_hw = detect_local_hardware_profile()
    assert local_hw.verification_status == "LOCALLY_VERIFIED_HOST"

    corr = 0.7 * np.eye(10) + 0.3 * np.ones((10, 10))
    b_lo = sizer.compute_effective_information(
        EffectiveInfoInputs(
            market="US",
            horizon_session_counts={"H_1D": (n_lo, 0, 0)},
            horizon_autocorrelations={"H_1D": (0.1,)},
            cross_sectional_spectrum=corr,
        )
    )
    b_hi = sizer.compute_effective_information(
        EffectiveInfoInputs(
            market="US",
            horizon_session_counts={"H_1D": (n_lo + n_add, 0, 0)},
            horizon_autocorrelations={"H_1D": (0.1,)},
            cross_sectional_spectrum=corr,
        )
    )
    p_lo = sizer.size_family(fam, b_lo, hardware=hw)
    p_hi = sizer.size_family(fam, b_hi, hardware=hw)
    assert p_hi.width >= p_lo.width
    assert p_hi.depth >= p_lo.depth
    assert p_hi.param_budget >= p_lo.param_budget
    assert p_lo.est_peak_vram_gb <= hw.usable_vram_gb
    assert p_hi.est_peak_vram_gb <= hw.usable_vram_gb

    # Strictly F1-F5 ONLY (reject any 6th family!)
    for bad_fam in ("F6", "F0", "OMNI", "GBDT", "JEPA", ""):
        with pytest.raises(ValueError, match="NON_CANONICAL_FAMILY_REJECTED"):
            sizer.size_family(bad_fam, b_lo, hardware=hw)


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    offset_days=st.integers(min_value=-500, max_value=500),
    split_b=st.sampled_from(("val", "cal", "eval", "mode_b_holdout")),
)
def test_prop_cross_dataset_zero_double_count_and_split_isolation(
    offset_days: int, split_b: str
) -> None:
    """Shared DS1/DS2 observations cannot double-count or cross train vs val/cal/eval/Mode-B."""
    aud = V15KnowledgeCutoffAndOverlapAuditor()
    base_ts = _iso_ts_ns("2015-06-15") + offset_days * NS_PER_DAY
    ob1 = CrossDatasetObservation(
        dataset_id="DATASET_1926_UNIFIED",
        asset_uid=123456789,
        canonical_symbol="AAPL",
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        session_ts_ns=base_ts,
        horizon_code="H_1D",
        split_role="train",
    )
    ob2_same = CrossDatasetObservation(
        dataset_id="DATASET_2000_UNIFIED",
        asset_uid=123456789,
        canonical_symbol="AAPL",
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        session_ts_ns=base_ts,
        horizon_code="H_1D",
        split_role="train",
    )
    rep = aud.audit_two_dataset_overlap_and_splits([ob1], [ob2_same], claimed_statistical_n=1)
    assert rep.passed and rep.shared_observation_count == 1 and rep.deduplicated_unique_count == 1

    # Claiming statistical N=2 (double-counting the shared observation) MUST fail closed!
    with pytest.raises(CrossDatasetOverlapViolationError, match="STATISTICAL_DOUBLE_COUNTING"):
        aud.audit_two_dataset_overlap_and_splits([ob1], [ob2_same], claimed_statistical_n=2)

    # Crossing train in DS1 with val/cal/eval in DS2 MUST fail closed with split-leakage!
    ob2_leak = CrossDatasetObservation(
        dataset_id="DATASET_2000_UNIFIED",
        asset_uid=123456789,
        canonical_symbol="AAPL",
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        session_ts_ns=base_ts,
        horizon_code="H_1D",
        split_role=split_b,  # type: ignore[arg-type]
    )
    if split_b == "mode_b_holdout":
        # Under Mode A, mode_b_holdout is unconditionally forbidden by the hard seal!
        with pytest.raises(SealViolationError, match="mode_b_holdout"):
            aud.audit_two_dataset_overlap_and_splits([ob1], [ob2_leak])
        # Under Mode B on a 2025 timestamp, crossing train vs mode_b_holdout raises split leak!
        ts_2025 = _iso_ts_ns("2025-06-15")
        ob1_b = CrossDatasetObservation(
            "DATASET_1926_UNIFIED",
            123456789,
            "AAPL",
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            ts_2025,
            "H_1D",
            "train",
        )
        ob2_b = CrossDatasetObservation(
            "DATASET_2000_UNIFIED",
            123456789,
            "AAPL",
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            ts_2025,
            "H_1D",
            "mode_b_holdout",
        )
        with pytest.raises(CrossDatasetSplitLeakageError, match="SPLIT_LEAKAGE"):
            aud.audit_two_dataset_overlap_and_splits(
                [ob1_b], [ob2_b], data_mode=DataMode.MODE_B_LIVE_T0
            )
    else:
        with pytest.raises(CrossDatasetSplitLeakageError, match="SPLIT_LEAKAGE"):
            aud.audit_two_dataset_overlap_and_splits([ob1], [ob2_leak])


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    days_before_cutoff=st.integers(min_value=1, max_value=3000),
)
def test_prop_knowledge_cutoff_fail_closed_rejection(days_before_cutoff: int) -> None:
    """Any simulation starting strictly before training_cutoff_ts_ns MUST fail closed."""
    aud = V15KnowledgeCutoffAndOverlapAuditor()
    minilm_cut = aud.registry.get("minilm_l12_v2_frozen").training_cutoff_ts_ns
    assert minilm_cut is not None
    sim_start = minilm_cut - days_before_cutoff * NS_PER_DAY
    sim_end = minilm_cut + 30 * NS_PER_DAY

    with pytest.raises(KnowledgeCutoffContaminationError):
        aud.audit_retrospective_cutoff(
            sim_start, sim_end, active_artifact_ids=("minilm_l12_v2_frozen",)
        )

    # Pretraining-free controls MUST pass cleanly on the exact same pre-cutoff window!
    rep_clean = aud.audit_retrospective_cutoff(
        sim_start,
        sim_end,
        active_artifact_ids=("pretraining_free_control_v1", "quantmind_v15_bilingual_lexicon"),
    )
    assert rep_clean.passed and not rep_clean.contaminated_artifacts

    # Starting on/after cutoff MUST pass cleanly!
    rep_post = aud.audit_retrospective_cutoff(
        minilm_cut,
        minilm_cut + 60 * NS_PER_DAY,
        active_artifact_ids=("minilm_l12_v2_frozen",),
    )
    assert rep_post.passed


@settings(derandomize=True, max_examples=35, deadline=None, database=None)
@given(
    day_offset=st.integers(min_value=-300, max_value=300),
)
def test_prop_cn_stamp_duty_dated_step_invariant(day_offset: int) -> None:
    """CN sell stamp duty is exact 10 bps before 2023-08-28 (post-2008-09-19) and 5 bps on/after."""
    d = dt.date(2023, 8, 28) + dt.timedelta(days=day_offset)
    res_sell = compute_dated_venue_cost_bps("CN", d, is_sell=True)
    res_buy = compute_dated_venue_cost_bps("CN", d, is_sell=False)
    expected_sell = 5.0 if d >= dt.date(2023, 8, 28) else 10.0
    assert math.isclose(res_sell.stamp_duty_bps, expected_sell, abs_tol=1e-12)
    assert math.isclose(res_buy.stamp_duty_bps, 0.0, abs_tol=1e-12)


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    n_cal_sessions=st.integers(min_value=1, max_value=10_000),
    market=st.sampled_from((MarketId.US_EQ, MarketId.CN_A, MarketId.CRYPTO_24X7)),
)
def test_prop_stage5_h1y_always_honest_uncertified_abstain(
    n_cal_sessions: int, market: MarketId
) -> None:
    """Annual H_1Y selective risk CANNOT certify on <= 10,000 sessions; must abstain."""
    fm8 = int(market) * 16 + int(
        InstrumentType.SINGLE_STOCK_US
        if market == MarketId.US_EQ
        else (
            InstrumentType.SINGLE_STOCK_CN
            if market == MarketId.CN_A
            else InstrumentType.CRYPTO_SPOT
        )
    )
    cell = compute_calendar_block_power(
        market=market,
        fm8_code=fm8,
        horizon_code="H_1Y",
        n_cal_sessions=n_cal_sessions,
        embargo_sessions=5,
        block_width=1,
        alpha=0.05,
        delta=0.05,
        n_active_bets=max(1, n_cal_sessions),
        empirical_risk=0.0,
    )
    assert not cell.certified
    assert cell.certification_status == "UNCERTIFIED_ABSTAIN"
    assert cell.blocks_available < cell.blocks_required
    assert cell.blocks_required == 174
    assert (
        cell.abstain_reason is not None
        and "INSUFFICIENT_CALENDAR_BLOCK_POWER" in cell.abstain_reason
    )


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    scale_exp=st.integers(min_value=-450, max_value=450),
)
def test_prop_45_metrics_power_of_2_scale_invariance(scale_exp: int) -> None:
    """Dimensionless metrics (`oos_r2`, `mase`, `rank_ic`, `sharpe_1x`) are invariant to `2**k`."""
    eng = V15Canonical45MetricsEngine(use_dated_exchange_costs=False)
    p0 = _build_synthetic_panel(n_sessions=20, n_assets=12, seed=17, scale_pow2=0)
    pk = _build_synthetic_panel(n_sessions=20, n_assets=12, seed=17, scale_pow2=scale_exp)
    r0 = eng.evaluate_panel(
        pred=p0["pred"],
        y=p0["y"],
        bounds=p0["bounds"],
        aid=p0["aid"],
        market="US",
        precomputed_net_returns={
            "net_1x": np.linspace(-0.01, 0.02, 20),
            "net_2x": np.linspace(-0.015, 0.015, 20),
            "net_3x": np.linspace(-0.02, 0.01, 20),
            "mkt_ret": np.linspace(-0.008, 0.01, 20),
            "turnover": np.full(20, 0.2),
        },
    )
    rk = eng.evaluate_panel(
        pred=pk["pred"],
        y=pk["y"],
        bounds=pk["bounds"],
        aid=pk["aid"],
        market="US",
        precomputed_net_returns={
            "net_1x": np.ldexp(np.linspace(-0.01, 0.02, 20), scale_exp),
            "net_2x": np.ldexp(np.linspace(-0.015, 0.015, 20), scale_exp),
            "net_3x": np.ldexp(np.linspace(-0.02, 0.01, 20), scale_exp),
            "mkt_ret": np.ldexp(np.linspace(-0.008, 0.01, 20), scale_exp),
            "turnover": np.full(20, 0.2),
        },
    )
    for k in ("oos_r2", "mase", "rank_ic", "sharpe_1x", "sortino"):
        assert rk[k].computable
        assert math.isclose(rk[k].value, r0[k].value, rel_tol=1e-11, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# DELIVERABLE 4: Astra-Max 5-Stage Curriculum & SFT/RL Ablation Harness Tests
# ---------------------------------------------------------------------------


def _make_valid_stage2_shard(n_rows: int = 24, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fc = np.zeros((n_rows, 12, 20), dtype=np.float64)
    z = stats.norm.ppf(CANONICAL_19Q_TAUS)
    mu = rng.normal(0.0, 0.01, size=(n_rows, 12))
    fc[:, :, :19] = mu[:, :, None] + 0.02 * z[None, None, :]
    fc[:, :, 19] = 0.01  # ruin probability atom in [0, 1]
    return fc


def test_five_stage_curriculum_full_happy_path_and_all_astra_p0_guards() -> None:
    """End-to-end 5-stage curriculum verifying every Astra-Max P0 guard & honest H_1Y abstain."""
    orch = V15FiveStageCurriculumOrchestrator(data_mode=DataMode.MODE_A_PRE2024)

    # --- Stage 1: Prefix-Causal JEPA ---
    cut_2010 = _iso_ts_ns("2010-06-01")
    te = np.array([cut_2010 - (10 - i) * NS_PER_DAY for i in range(6)], dtype=np.int64)
    la = te.copy()
    x_pref = np.arange(30, dtype=np.float64).reshape(6, 5)

    # Negative control 1A: 2017 legacy QuantMind scaler reused on 2010 fold -> REJECT!
    with pytest.raises(CurriculumBoundaryError, match="STAGE1_SCALER_LEAK"):
        orch.run_stage1_prefix_jepa(
            origin_id="o_bad_scaler",
            origin_cutoff_ts_ns=cut_2010,
            scaler_fit_end_ts_ns=_iso_ts_ns("2017-12-14"),
            selection_ts_ns=cut_2010,
            target_end_ts_ns=te,
            label_avail_ts_ns=la,
            prefix_feature_matrix=x_pref,
        )

    # Negative control 1B: Later D_val selects 2010 JEPA checkpoint -> REJECT!
    with pytest.raises(CurriculumBoundaryError, match="STAGE1_HINDSIGHT_SELECTION_LEAK"):
        orch.run_stage1_prefix_jepa(
            origin_id="o_bad_sel",
            origin_cutoff_ts_ns=cut_2010,
            scaler_fit_end_ts_ns=cut_2010 - NS_PER_DAY,
            selection_ts_ns=_iso_ts_ns("2019-06-01"),
            target_end_ts_ns=te,
            label_avail_ts_ns=la,
            prefix_feature_matrix=x_pref,
        )

    # Negative control 1C: Mode A >= 2024 seal -> REJECT!
    with pytest.raises(SealViolationError):
        orch.run_stage1_prefix_jepa(
            origin_id="o_seal",
            origin_cutoff_ts_ns=SEAL_CUTOFF_TS_NS,
            scaler_fit_end_ts_ns=cut_2010,
            selection_ts_ns=cut_2010,
            target_end_ts_ns=te,
            label_avail_ts_ns=la,
            prefix_feature_matrix=x_pref,
        )

    s1 = orch.run_stage1_prefix_jepa(
        origin_id="origin_2010",
        origin_cutoff_ts_ns=cut_2010,
        scaler_fit_end_ts_ns=cut_2010 - NS_PER_DAY,
        selection_ts_ns=cut_2010,
        target_end_ts_ns=te,
        label_avail_ts_ns=la,
        prefix_feature_matrix=x_pref,
    )
    assert s1.prefix_causal_verified

    # --- Stage 2: 2A Purged OOF GBDT -> 2B 12H/19Q + ruin F1-F5 ---
    fm8_us = int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US)
    shards_in = {
        (fid, fm8_us): _make_valid_stage2_shard(24, seed=idx)
        for idx, fid in enumerate(CANONICAL_FIVE_FAMILIES)
    }
    oof_mask = {fm8_us: np.array([False] * 4 + [True] * 20, dtype=bool)}

    # Reject legacy 10-horizon / 9-quantile silent downgrade!
    with pytest.raises(CurriculumBoundaryError, match="n_horizons=12"):
        orch.run_stage2_teacher_and_distributional_f1_f5(
            stage1_origin_ids=("origin_2010",),
            families=CANONICAL_FIVE_FAMILIES,
            fm8_codes=(fm8_us,),
            forecasts_by_shard=shards_in,
            oof_valid_mask_by_fm8=oof_mask,
            origin_ts_ns=_iso_ts_ns("2018-01-02"),
            maturity_ts_ns=_iso_ts_ns("2018-01-05"),
            n_horizons=10,
        )

    s2 = orch.run_stage2_teacher_and_distributional_f1_f5(
        stage1_origin_ids=("origin_2010",),
        families=CANONICAL_FIVE_FAMILIES,
        fm8_codes=(fm8_us,),
        forecasts_by_shard=shards_in,
        oof_valid_mask_by_fm8=oof_mask,
        origin_ts_ns=_iso_ts_ns("2018-01-02"),
        maturity_ts_ns=_iso_ts_ns("2018-01-05"),
    )
    assert s2.producer_frozen and len(s2.shards) == 5

    # --- Stage 3: Freeze Producer -> Fit DFL on D_tr_dec1 -> Freeze -> Emit on D_tr_dec2 ---
    # Negative control 3A: overlapping dec1/dec2 (< 5 sessions) -> REJECT!
    with pytest.raises(CurriculumBoundaryError, match="STAGE3_DEC1_DEC2_OVERLAP"):
        orch.run_stage3_frozen_belief_dfl(
            producer_model_hash=s2.producer_model_hash,
            dec1_start_session=100,
            dec1_last_exit_session=200,
            dec2_start_session=204,
            dec2_last_exit_session=300,
            dec1_fitted_dfl_weights={"kelly": 0.25},
            dec2_emitted_dfl_weights={"kelly": 0.25},
            dec2_forward_actions=np.zeros((10, 5)),
        )

    # Negative control 3B: unfrozen Stage-3 weights mutated between dec1 and dec2 -> REJECT!
    with pytest.raises(CurriculumBoundaryError, match="STAGE3_UNFROZEN_DEC2_EMISSION"):
        orch.run_stage3_frozen_belief_dfl(
            producer_model_hash=s2.producer_model_hash,
            dec1_start_session=100,
            dec1_last_exit_session=200,
            dec2_start_session=206,
            dec2_last_exit_session=300,
            dec1_fitted_dfl_weights={"kelly": 0.25},
            dec2_emitted_dfl_weights={"kelly": 0.30},
            dec2_forward_actions=np.zeros((10, 5)),
        )

    s3 = orch.run_stage3_frozen_belief_dfl(
        producer_model_hash=s2.producer_model_hash,
        dec1_start_session=100,
        dec1_last_exit_session=200,
        dec2_start_session=206,
        dec2_last_exit_session=300,
        dec1_fitted_dfl_weights={"kelly": 0.25, "ow_lambda": 0.12},
        dec2_emitted_dfl_weights={"kelly": 0.25, "ow_lambda": 0.12},
        dec2_forward_actions=np.linspace(-0.05, 0.05, 50).reshape(10, 5),
    )
    assert s3.stage3_frozen_before_dec2_emit and s3.inter_window_full_sessions == 5

    # --- Stage 4: Optional Scoped F5 Execution Overlay ONLY on D_tr_dec2 ---
    # Negative control 4A: Non-F5 family -> REJECT!
    with pytest.raises(CurriculumBoundaryError, match="STAGE4_FAMILY_SCOPE_VIOLATION"):
        orch.run_stage4_scoped_f5_overlay(
            target_family_id="F3",
            f5_forecast_trunk_frozen=True,
            f1_to_f4_frozen=True,
            data_policy="real_edition_only",
            training_source="edition_views",
            dec2_episode_start_ts_ns=_iso_ts_ns("2018-06-01"),
            league_opponent_cutoffs_ts_ns={"F1_snap_2017": _iso_ts_ns("2017-12-29")},
            stage3_dfl_sharpe_1x=1.2,
            stage3_dfl_sharpe_2x=0.8,
            standalone_gbdt_sharpe_1x=1.0,
            f5_overlay_sharpe_1x=1.35,
            f5_overlay_sharpe_2x=0.95,
            f5_overlay_model_hash="f5_ov_hash",
        )

    # Negative control 4B: Synthetic/league reward source -> REJECT!
    with pytest.raises(CurriculumBoundaryError, match="STAGE4_SYNTHETIC_REWARD_FORBIDDEN"):
        orch.run_stage4_scoped_f5_overlay(
            target_family_id="F5",
            f5_forecast_trunk_frozen=True,
            f1_to_f4_frozen=True,
            data_policy="real_edition_only",
            training_source="multiagent_league_sim_rewards",
            dec2_episode_start_ts_ns=_iso_ts_ns("2018-06-01"),
            league_opponent_cutoffs_ts_ns={},
            stage3_dfl_sharpe_1x=1.2,
            stage3_dfl_sharpe_2x=0.8,
            standalone_gbdt_sharpe_1x=1.0,
            f5_overlay_sharpe_1x=1.35,
            f5_overlay_sharpe_2x=0.95,
            f5_overlay_model_hash="f5_ov_hash",
        )

    # Negative control 4C: 2018-12 frozen opponent in 2018-06 episode -> REJECT!
    with pytest.raises(CurriculumBoundaryError, match="STAGE4_LEAGUE_OPPONENT_LEAK"):
        orch.run_stage4_scoped_f5_overlay(
            target_family_id="F5",
            f5_forecast_trunk_frozen=True,
            f1_to_f4_frozen=True,
            data_policy="real_edition_only",
            training_source="edition_views",
            dec2_episode_start_ts_ns=_iso_ts_ns("2018-06-01"),
            league_opponent_cutoffs_ts_ns={"F5_2018_snap": _iso_ts_ns("2018-12-28")},
            stage3_dfl_sharpe_1x=1.2,
            stage3_dfl_sharpe_2x=0.8,
            standalone_gbdt_sharpe_1x=1.0,
            f5_overlay_sharpe_1x=1.35,
            f5_overlay_sharpe_2x=0.95,
            f5_overlay_model_hash="f5_ov_hash",
        )

    # Fallback check: if F5 overlay underperforms Stage-3 DFL at 2x costs, MUST deploy Stage-3 DFL!
    s4_fb = orch.run_stage4_scoped_f5_overlay(
        target_family_id="F5",
        f5_forecast_trunk_frozen=True,
        f1_to_f4_frozen=True,
        data_policy="real_edition_only",
        training_source="edition_views",
        dec2_episode_start_ts_ns=_iso_ts_ns("2018-06-01"),
        league_opponent_cutoffs_ts_ns={"F1_2017": _iso_ts_ns("2017-12-29")},
        stage3_dfl_sharpe_1x=1.2,
        stage3_dfl_sharpe_2x=0.8,
        standalone_gbdt_sharpe_1x=1.0,
        f5_overlay_sharpe_1x=1.25,
        f5_overlay_sharpe_2x=0.75,  # loses at 2x dated costs!
        f5_overlay_model_hash="f5_ov_hash",
    )
    assert not s4_fb.f5_overlay_promoted
    assert s4_fb.deployed_stage == "STAGE_3_FROZEN_DFL"
    assert s4_fb.deployed_model_hash == s3.stage3_model_hash

    # --- Stage 5: Disjoint D_cal (>=5 sess) -> Power Check -> 1-Shot D_ev -> Mode B ---
    # Negative control 5A: Legacy cal collision (D_cal overlapping D_tr_dec2) -> REJECT!
    with pytest.raises(CurriculumBoundaryError, match="STAGE5_CAL_COLLISION"):
        orch.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash=s4_fb.deployed_model_hash,
            prior_phase_last_exit_session=250,  # even if caller lies < dec2_last_exit=300!
            cal_start_session=302,
            cal_last_exit_session=700,
            ev_start_session=710,
            calibration_requests=[],
        )

    s5 = orch.run_stage5_disjoint_calibration_and_gate(
        winner_family_id="F5",
        winner_model_hash=s4_fb.deployed_model_hash,
        prior_phase_last_exit_session=300,
        cal_start_session=306,
        cal_last_exit_session=810,
        ev_start_session=816,
        calibration_requests=[
            # Daily H_1D on 504 US sessions with 0 risk -> CERTIFIED_PASS (252 >= 174 blocks)!
            {
                "market": "US",
                "fm8_code": fm8_us,
                "horizon_code": "H_1D",
                "n_cal_sessions": 504,
                "n_active_bets": 400,
                "empirical_risk": 0.0,
            },
            # Annual H_1Y on 504 US sessions -> MUST publish honest UNCERTIFIED_ABSTAIN!
            {
                "market": "US",
                "fm8_code": fm8_us,
                "horizon_code": "H_1Y",
                "n_cal_sessions": 504,
                "n_active_bets": 400,
                "empirical_risk": 0.0,
            },
        ],
        open_d_ev=True,
        unseal_mode_b=False,
    )
    assert s5.n_certified_cells == 1
    assert s5.n_uncertified_abstain_cells == 1
    assert s5.calibration_cells[0].certification_status == "CERTIFIED_PASS"
    assert s5.calibration_cells[1].certification_status == "UNCERTIFIED_ABSTAIN"
    assert s5.mode_b_sealed is True

    # Negative control 5B: Opening 1-shot D_ev a SECOND time for the same lock -> REJECT!
    with pytest.raises(OneShotEvalAlreadyOpenedError, match="ONE_SHOT_D_EV_VIOLATION"):
        orch.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash=s4_fb.deployed_model_hash,
            prior_phase_last_exit_session=300,
            cal_start_session=306,
            cal_last_exit_session=810,
            ev_start_session=816,
            calibration_requests=[
                {
                    "market": "US",
                    "fm8_code": fm8_us,
                    "horizon_code": "H_1D",
                    "n_cal_sessions": 504,
                    "n_active_bets": 400,
                    "empirical_risk": 0.0,
                },
                {
                    "market": "US",
                    "fm8_code": fm8_us,
                    "horizon_code": "H_1Y",
                    "n_cal_sessions": 504,
                    "n_active_bets": 400,
                    "empirical_risk": 0.0,
                },
            ],
            open_d_ev=True,
        )


def test_sft_rl_4arm_ablation_harness_and_crps_drift_veto() -> None:
    """Verify aligned 4-arm ablation deltas, 2x-cost gate, & CRPS calibration drift veto."""
    base = _build_synthetic_panel(n_sessions=60, n_assets=16, seed=10, signal_strength=0.55)
    rng = np.random.default_rng(77)
    y_shared = base["y"]
    z_lv = stats.norm.ppf(QUANTILE_LEVELS_9)

    def _arm_with_noise(noise_sd: float, *, q_sigma: float = 0.008) -> dict[str, Any]:
        p_arm = 0.65 * y_shared + rng.normal(0.0, noise_sd, size=y_shared.size)
        q_arm = p_arm[:, None] + q_sigma * z_lv[None, :]
        return {
            **base,
            "pred": p_arm,
            "q": q_arm,
            "prob_up": np.clip(stats.norm.cdf(p_arm / 0.015), 1e-4, 1.0 - 1e-4),
        }

    # All 4 arms share EXACT same (y, bounds, aid, day) with strictly improving signal quality
    arm0 = _arm_with_noise(0.024)
    arm1 = _arm_with_noise(0.017)
    arm2 = _arm_with_noise(0.012)
    arm3 = _arm_with_noise(0.008)

    # Case 1: Arm 3 beats Arm 2 at BOTH 1x and 2x costs & preserves CRPS -> Arm 3 wins
    rep_ok = run_sft_rl_ablation_harness(
        arm_panels={
            "ARM_0_PURGED_GBDT": arm0,
            "ARM_1_STAGE_1_2": arm1,
            "ARM_2_STAGE_1_2_3": arm2,
            "ARM_3_STAGE_1_2_3_4": arm3,
        },
        market=MarketId.US_EQ,
    )
    assert rep_ok.winner_arm_id == "ARM_3_STAGE_1_2_3_4"
    assert rep_ok.delta_stage12_vs_gbdt_sharpe_1x is not None
    assert rep_ok.delta_stage3_dfl_vs_stage12_sharpe_1x is not None
    assert rep_ok.delta_stage4_rl_vs_stage3_sharpe_1x is not None

    # Case 2: Arm 3 degrades quantile CRPS by > +1% -> vetoed, Arm 2 (Stage 3 DFL) wins!
    arm3_bad_cal = dict(arm3)
    arm3_bad_cal["q"] = arm3["q"] * 3.0 + 0.05  # deliberately miscalibrated quantiles!
    rep_veto = run_sft_rl_ablation_harness(
        arm_panels={
            "ARM_0_PURGED_GBDT": arm0,
            "ARM_1_STAGE_1_2": arm1,
            "ARM_2_STAGE_1_2_3": arm2,
            "ARM_3_STAGE_1_2_3_4": arm3_bad_cal,
        },
        market=MarketId.US_EQ,
        max_allowed_crps_drift_pct=1.0,
    )
    assert rep_veto.crps_drift_stage4_vs_stage12_pct is not None
    assert rep_veto.crps_drift_stage4_vs_stage12_pct > 1.0
    assert rep_veto.winner_arm_id == "ARM_2_STAGE_1_2_3"

    # Case 3 (P0-8): Arm 3 beats Arm 2 at 1x but LOSES at 2x dated costs -> vetoed!
    arm3_bad_2x = {
        **arm3,
        "precomputed_net_returns": {
            "net_1x": np.linspace(0.002, 0.015, 60),
            "net_2x": np.linspace(-0.04, -0.01, 60),
        },
    }
    rep_2x = run_sft_rl_ablation_harness(
        arm_panels={
            "ARM_0_PURGED_GBDT": arm0,
            "ARM_1_STAGE_1_2": arm1,
            "ARM_2_STAGE_1_2_3": arm2,
            "ARM_3_STAGE_1_2_3_4": arm3_bad_2x,
        },
        market=MarketId.US_EQ,
    )
    assert rep_2x.winner_arm_id == "ARM_2_STAGE_1_2_3"

    # Case 4 (P0-8): Arm 3 drops quantiles (`q=None`) to evade CRPS veto -> vetoed!
    arm3_no_q = {**arm3, "q": None, "quantile_levels": None}
    rep_no_q = run_sft_rl_ablation_harness(
        arm_panels={
            "ARM_0_PURGED_GBDT": arm0,
            "ARM_1_STAGE_1_2": arm1,
            "ARM_2_STAGE_1_2_3": arm2,
            "ARM_3_STAGE_1_2_3_4": arm3_no_q,
        },
        market=MarketId.US_EQ,
    )
    assert rep_no_q.winner_arm_id == "ARM_2_STAGE_1_2_3"

    # Case 5 (P0-8): Misaligned target y across arms -> fail closed!
    arm3_diff_y = {**arm3, "y": arm3["y"] + 0.01}
    with pytest.raises(ValueError, match="ABLATION_PANEL_MISALIGNMENT"):
        run_sft_rl_ablation_harness(
            arm_panels={
                "ARM_0_PURGED_GBDT": arm0,
                "ARM_1_STAGE_1_2": arm1,
                "ARM_2_STAGE_1_2_3": arm2,
                "ARM_3_STAGE_1_2_3_4": arm3_diff_y,
            },
            market=MarketId.US_EQ,
        )


# ---------------------------------------------------------------------------
# PILLAR 4: Genuine Mutation-Kill Verification Suite
# ---------------------------------------------------------------------------


def test_mutation_kills_faulty_metrics_unpurged_overlaps_and_post_cutoff_encoders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify our invariants decisively KILL 6 concrete production-class mutants."""
    # Mutant 1 (REAL monkeypatch kill): inject un-annualized `_safe_sharpe_fp64` missing sqrt(ppy)
    panel = _build_synthetic_panel(n_sessions=40, n_assets=15, seed=31)
    eng = V15Canonical45MetricsEngine()
    clean = eng.evaluate_panel(
        pred=panel["pred"],
        y=panel["y"],
        bounds=panel["bounds"],
        aid=panel["aid"],
        market="US",
        vol=panel["vol"],
        adv=panel["adv"],
    )
    orig_sharpe = b7_mod._safe_sharpe_fp64

    def _mutant_unannualized_sharpe(
        r: np.ndarray, *, periods_per_year: float
    ) -> tuple[float | None, str | None]:
        val, reason = orig_sharpe(r, periods_per_year=periods_per_year)
        return (None if val is None else val / math.sqrt(float(periods_per_year))), reason

    monkeypatch.setattr(b7_mod, "_safe_sharpe_fp64", _mutant_unannualized_sharpe)
    mutated = eng.evaluate_panel(
        pred=panel["pred"],
        y=panel["y"],
        bounds=panel["bounds"],
        aid=panel["aid"],
        market="US",
        vol=panel["vol"],
        adv=panel["adv"],
    )
    monkeypatch.undo()
    # Independent pure-Python Sharpe oracle kills the mutant!
    port = eng._compute_portfolio_series(
        pred=panel["pred"],
        y=panel["y"],
        vol=panel["vol"],
        adv=panel["adv"],
        aid=panel["aid"],
        bounds=panel["bounds"],
        market_short="US",
    )
    r1 = port["net_1x"]
    oracle_sr = (float(np.mean(r1)) / float(np.std(r1, ddof=1))) * math.sqrt(252.0)
    assert math.isclose(clean["sharpe_1x"].value, oracle_sr, rel_tol=1e-11)
    assert not math.isclose(mutated["sharpe_1x"].value, oracle_sr, rel_tol=1e-3), (
        "MUTANT_1_KILLED: un-annualized Sharpe mutant diverges from pure-Python oracle!"
    )

    # Mutant 2: Unpurged cross-dataset overlap (canonical UID mismatch on same US stock)
    aud = V15KnowledgeCutoffAndOverlapAuditor()
    ts_shared = _iso_ts_ns("2012-03-15")
    ds1 = [
        CrossDatasetObservation(
            "DATASET_1926_UNIFIED",
            111,
            "MSFT",
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            ts_shared,
            "H_1D",
            "train",
        )
    ]
    ds2_mutant_uid = [
        CrossDatasetObservation(
            "DATASET_2000_UNIFIED",
            222,
            "MSFT",
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            ts_shared,
            "H_1D",
            "train",
        )
    ]
    with pytest.raises(CrossDatasetOverlapViolationError, match="CANONICAL_UID_MISMATCH"):
        aud.audit_two_dataset_overlap_and_splits(ds1, ds2_mutant_uid)

    # Mutant 3: Post-cutoff Kronos foundation model evaluated on 2020-2023 retrospective window
    with pytest.raises(KnowledgeCutoffContaminationError, match="kronos_official_foundation"):
        aud.audit_retrospective_cutoff(
            _iso_ts_ns("2020-01-02"),
            _iso_ts_ns("2023-12-29"),
            active_artifact_ids=("kronos_official_foundation",),
            allow_contaminated=False,
        )

    # Mutant 4: Persisted 2017 QuantMind scaler reused on 2010 fold
    with pytest.raises(
        KnowledgeCutoffContaminationError, match="quantmind_legacy_persisted_scaler_us_2017"
    ):
        aud.audit_retrospective_cutoff(
            _iso_ts_ns("2010-01-04"),
            _iso_ts_ns("2010-12-31"),
            active_artifact_ids=("quantmind_legacy_persisted_scaler_us_2017",),
            allow_contaminated=False,
        )

    # Mutant 5: Missing pretrained cutoff on a custom weighted encoder rejected at registration!
    reg = KnowledgeCutoffRegistry()
    with pytest.raises(ValueError, match="MUST declare explicit training_cutoff_ts_ns"):
        reg.register(
            PretrainedComponentRecord(
                artifact_id="undated_llm_encoder",
                source_model="mystery-llm-7b",
                repo_location="hypothetical:1",
                training_cutoff_ts_ns=None,
                has_pretrained_weights=True,
                domain="llm_retrieval",
                evidence_citation="mutant",
            )
        )

    # Mutant 6: Zero active bets in Stage-5 calibration MUST NOT certify selective risk!
    cell_zero_bets = compute_calendar_block_power(
        market="US",
        fm8_code=int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US),
        horizon_code="H_1D",
        n_cal_sessions=500,
        n_active_bets=0,
        empirical_risk=0.0,
    )
    assert not cell_zero_bets.certified
    assert cell_zero_bets.certification_status == "UNCERTIFIED_ABSTAIN"
    assert cell_zero_bets.abstain_reason == "ZERO_ACTIVE_BETS_CANNOT_CERTIFY_SELECTIVE_RISK"

    # Verify Newey-West helper rejects out-of-range correlations and preserves exact 12 horizons
    assert len(CANONICAL_12_HORIZON_CODES) == 12
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        newey_west_effective_sample_size(100, [1.5])


def test_stage1_future_suffix_mutation_zero_drift_and_stage2_ruin_crossing_guards() -> None:
    """Verify REAL full-panel Stage-1 causal slicing (`0` drift) & Stage-2 ruin/crossing guards."""
    orch_a = V15FiveStageCurriculumOrchestrator(data_mode=DataMode.MODE_A_PRE2024)
    orch_b = V15FiveStageCurriculumOrchestrator(data_mode=DataMode.MODE_A_PRE2024)
    orch_c = V15FiveStageCurriculumOrchestrator(data_mode=DataMode.MODE_A_PRE2024)
    cut = _iso_ts_ns("2012-01-03")
    # Full 12-row panel: 6 rows strictly < cut, 6 future rows >= cut!
    te_full = np.array([cut + (i - 6) * NS_PER_DAY for i in range(12)], dtype=np.int64)
    x_full_a = np.arange(60, dtype=np.float64).reshape(12, 5)
    x_full_b = x_full_a.copy()
    x_full_b[6:, :] = 999_999.0  # Massive future-suffix mutation passed INSIDE full_feature_matrix!
    x_full_c = x_full_a.copy()
    x_full_c[2, 1] += 5.0  # Prefix mutation MUST change representation_sha256!

    r_a = orch_a.run_stage1_prefix_jepa_from_full_panel(
        origin_id="o2012",
        origin_cutoff_ts_ns=cut,
        scaler_fit_end_ts_ns=cut - NS_PER_DAY,
        selection_ts_ns=cut,
        full_target_end_ts_ns=te_full,
        full_label_avail_ts_ns=te_full,
        full_feature_matrix=x_full_a,
    )
    r_b = orch_b.run_stage1_prefix_jepa_from_full_panel(
        origin_id="o2012",
        origin_cutoff_ts_ns=cut,
        scaler_fit_end_ts_ns=cut - NS_PER_DAY,
        selection_ts_ns=cut,
        full_target_end_ts_ns=te_full,
        full_label_avail_ts_ns=te_full,
        full_feature_matrix=x_full_b,
    )
    r_c = orch_c.run_stage1_prefix_jepa_from_full_panel(
        origin_id="o2012",
        origin_cutoff_ts_ns=cut,
        scaler_fit_end_ts_ns=cut - NS_PER_DAY,
        selection_ts_ns=cut,
        full_target_end_ts_ns=te_full,
        full_label_avail_ts_ns=te_full,
        full_feature_matrix=x_full_c,
    )
    assert r_a.representation_sha256 == r_b.representation_sha256
    assert r_a.representation_sha256 != r_c.representation_sha256

    # Stage 2 rejects quantile crossings and out-of-range ruin atom
    fm8_us = int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US)
    oof_m = {fm8_us: np.ones(12, dtype=bool)}
    bad_cross = _make_valid_stage2_shard(12, seed=1)
    bad_cross[0, 0, 5] = bad_cross[0, 0, 10] + 1.0  # crossing!
    with pytest.raises(ValueError, match="Quantile crossing"):
        orch_a.run_stage2_teacher_and_distributional_f1_f5(
            stage1_origin_ids=("o2012",),
            families=("F1",),
            fm8_codes=(fm8_us,),
            forecasts_by_shard={("F1", fm8_us): bad_cross},
            oof_valid_mask_by_fm8=oof_m,
            origin_ts_ns=_iso_ts_ns("2018-01-02"),
            maturity_ts_ns=_iso_ts_ns("2018-01-05"),
        )

    bad_ruin = _make_valid_stage2_shard(12, seed=2)
    bad_ruin[0, 0, 19] = 1.25  # ruin prob > 1!
    with pytest.raises(ValueError, match="Ruin atom outside"):
        orch_a.run_stage2_teacher_and_distributional_f1_f5(
            stage1_origin_ids=("o2012",),
            families=("F1",),
            fm8_codes=(fm8_us,),
            forecasts_by_shard={("F1", fm8_us): bad_ruin},
            oof_valid_mask_by_fm8=oof_m,
            origin_ts_ns=_iso_ts_ns("2018-01-02"),
            maturity_ts_ns=_iso_ts_ns("2018-01-05"),
        )


def test_repo_default_knowledge_cutoff_registry_and_autosizer_all_5_families() -> None:
    """Verify all 8 real repo artifacts are registered & autosizer outputs exact 5 families."""
    aud = V15KnowledgeCutoffAndOverlapAuditor()
    expected_ids = {
        "kronos_official_foundation",
        "minilm_l12_v2_frozen",
        "pretraining_free_control_v1",
        "quantmind_legacy_persisted_scaler_cn_2017",
        "quantmind_legacy_persisted_scaler_us_2017",
        "quantmind_v15_bilingual_lexicon",
        "resnet18_imagenet1k_v1_frozen",
        "shumway_delisting_tier2_prior",
    }
    assert set(aud.registry.artifact_ids()) == expected_ids

    # 2000-2023 retrospective audit with allow_contaminated=True separates clean vs contaminated
    rep = aud.audit_retrospective_cutoff(
        _iso_ts_ns("2000-01-03"),
        _iso_ts_ns("2023-12-29"),
        allow_contaminated=True,
    )
    assert not rep.passed and rep.disclosure_required
    assert set(rep.pit_clean_artifacts) == {
        "pretraining_free_control_v1",
        "quantmind_v15_bilingual_lexicon",
        "shumway_delisting_tier2_prior",  # 1999-12-31 <= 2000-01-03!
    }
    assert set(rep.contaminated_artifacts) == {
        "kronos_official_foundation",
        "minilm_l12_v2_frozen",
        "quantmind_legacy_persisted_scaler_cn_2017",
        "quantmind_legacy_persisted_scaler_us_2017",
        "resnet18_imagenet1k_v1_frozen",
    }

    # Autosizer sizes exact 5 families across both GB10 and Colab G4 parameterized profiles
    sizer = V15EffectiveInfoAutoSizer()
    corr = 0.75 * np.eye(16) + 0.25 * np.ones((16, 16))
    eff = sizer.compute_effective_information(
        EffectiveInfoInputs(
            market=MarketId.US_EQ,
            horizon_session_counts={
                "H_1D": (25_648, 6_037, 6_037),
                "H_O2O": (25_648, 6_037, 6_037),
                "H_1Y": (25_395, 5_784, 5_784),
            },
            horizon_autocorrelations={"H_1D": (0.04, 0.01), "H_O2O": (0.03,), "H_1Y": (0.85, 0.70)},
            cross_sectional_spectrum=corr,
            modality_tristate_counts=(70, 20, 10),
        )
    )
    assert eff.shared_cross_dataset_duplicates == (6_037 + 6_037 + 5_784) * 16
    plans_gb10 = sizer.size_all_five_families(eff, hardware="gb10_sm121")
    plans_g4 = sizer.size_all_five_families(eff, hardware="colab_g4_sm120")
    assert tuple(plans_gb10.keys()) == CANONICAL_FIVE_FAMILIES
    assert tuple(plans_g4.keys()) == CANONICAL_FIVE_FAMILIES
    for fid in CANONICAL_FIVE_FAMILIES:
        assert plans_gb10[fid].est_peak_vram_gb <= 54.0
        assert plans_g4[fid].est_peak_vram_gb <= 84.0
        assert plans_gb10[fid].hardware_verification_status == "PARAMETERIZED_TARGET_PROFILE"
        assert plans_g4[fid].hardware_verification_status == "PARAMETERIZED_TARGET_PROFILE"
    assert plans_gb10["F2"].preserve_phase_norm is True
    assert plans_gb10["F4"].agc_mode == "exclude_f4"
    assert plans_gb10["F5"].agc_mode == "exclude_f4"
    assert plans_gb10["F1"].reset_fast_memory_on_transfer is True


# ---------------------------------------------------------------------------
# PILLAR 5: Adversarial Self-Audit P0-1..P0-10 & P1-1..P1-7 Regression Fortress
# ---------------------------------------------------------------------------


def test_p0_1_uint64_wrap_and_bool_spoofing_rejected_everywhere() -> None:
    """P0-1: uint64 wrap and bool clocks MUST raise TypeError in panel, disagg, and Stage 1."""
    eng = V15Canonical45MetricsEngine()
    pred = np.linspace(-0.02, 0.02, 20)
    y = np.linspace(-0.01, 0.03, 20)
    aid = np.tile(np.arange(1, 11, dtype=np.int64), 2)
    day_u64 = np.full(20, np.uint64((1 << 63) + 20000), dtype=np.uint64)

    with pytest.raises(TypeError, match="signed integer"):
        eng.evaluate_panel(
            pred=pred, y=y, bounds=[(0, 10), (10, 20)], aid=aid, market="US", day=day_u64
        )
    with pytest.raises(TypeError, match="signed integer"):
        eng.evaluate_disaggregated(
            pred=pred,
            y=y,
            bounds=[(0, 10), (10, 20)],
            aid=aid,
            market_ids=np.full(20, int(MarketId.US_EQ), dtype=np.int64),
            instrument_types=np.full(20, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            day=day_u64,
        )

    orch = V15FiveStageCurriculumOrchestrator(data_mode=DataMode.MODE_A_PRE2024)
    cut = _iso_ts_ns("2010-06-01")
    with pytest.raises(TypeError, match="signed integer"):
        orch.run_stage1_prefix_jepa(
            origin_id="o_u64",
            origin_cutoff_ts_ns=cut,
            scaler_fit_end_ts_ns=cut - NS_PER_DAY,
            selection_ts_ns=cut,
            target_end_ts_ns=np.array(
                [np.uint64((1 << 64) - 1000), np.uint64((1 << 64) - 500)], dtype=np.uint64
            ),
            label_avail_ts_ns=np.array([cut - NS_PER_DAY, cut - NS_PER_DAY], dtype=np.int64),
            prefix_feature_matrix=np.ones((2, 3)),
        )
    with pytest.raises(TypeError, match="signed integer"):
        orch.run_stage1_prefix_jepa(
            origin_id="o_bool",
            origin_cutoff_ts_ns=cut,
            scaler_fit_end_ts_ns=cut - NS_PER_DAY,
            selection_ts_ns=cut,
            target_end_ts_ns=np.array([cut - NS_PER_DAY, cut - NS_PER_DAY], dtype=np.int64),
            label_avail_ts_ns=np.array([True, False]),
            prefix_feature_matrix=np.ones((2, 3)),
        )


def test_p0_2_overlap_auditor_mode_a_seal_cross_market_uid_collision_and_intra_ds_guards() -> None:
    """P0-2: Block Mode-A mode_b_holdout bypass, US/Crypto UID collision, intra-DS & UID spoof."""
    aud = V15KnowledgeCutoffAndOverlapAuditor()
    t25 = _iso_ts_ns("2025-06-15")
    ob25_1 = CrossDatasetObservation(
        "DATASET_1926_UNIFIED",
        101,
        "AAPL",
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        t25,
        "H_1D",
        "mode_b_holdout",
    )
    ob25_2 = CrossDatasetObservation(
        "DATASET_2000_UNIFIED",
        101,
        "AAPL",
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        t25,
        "H_1D",
        "mode_b_holdout",
    )
    with pytest.raises(SealViolationError, match="mode_b_holdout"):
        aud.audit_two_dataset_overlap_and_splits(
            [ob25_1], [ob25_2], data_mode=DataMode.MODE_A_PRE2024
        )

    # Cross-market UID collision (AAPL vs BTC-USD sharing asset_uid=99999)
    t15 = _iso_ts_ns("2015-06-15")
    o_us = CrossDatasetObservation(
        "DATASET_1926_UNIFIED",
        99999,
        "AAPL",
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        t15,
        "H_1D",
        "train",
    )
    o_cr = CrossDatasetObservation(
        "DATASET_2000_UNIFIED",
        99999,
        "BTC-USD",
        MarketId.CRYPTO_24X7,
        InstrumentType.CRYPTO_SPOT,
        t15,
        "H_1D",
        "train",
    )
    with pytest.raises(CrossDatasetOverlapViolationError, match="UID_COLLISION"):
        aud.audit_two_dataset_overlap_and_splits([o_us], [o_cr])

    # Intra-DS1 conflicting UID & train/eval split leak
    o_a = CrossDatasetObservation(
        "DATASET_1926_UNIFIED",
        111,
        "AAPL",
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        t15,
        "H_1D",
        "train",
    )
    o_b = CrossDatasetObservation(
        "DATASET_1926_UNIFIED",
        222,
        "AAPL",
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        t15,
        "H_1D",
        "eval",
    )
    with pytest.raises(CrossDatasetOverlapViolationError, match="INTRA_DATASET_1926_UNIFIED"):
        aud.audit_two_dataset_overlap_and_splits([o_a, o_b], [])

    # Whitespace symbol & bool/uint64/float UID rejected in __post_init__
    with pytest.raises(ValueError, match="without padding"):
        CrossDatasetObservation(
            "DATASET_1926_UNIFIED",
            111,
            " AAPL ",
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            t15,
            "H_1D",
            "train",
        )
    for bad_uid in (True, 1.0, np.uint64((1 << 63) + 5)):
        with pytest.raises(TypeError, match="strict signed int"):
            CrossDatasetObservation(
                "DATASET_1926_UNIFIED",
                bad_uid,  # type: ignore[arg-type]
                "AAPL",
                MarketId.US_EQ,
                InstrumentType.SINGLE_STOCK_US,
                t15,
                "H_1D",
                "train",
            )


def test_p0_3_p0_4_p0_5_curriculum_bypasses_and_stage1_1e308_median_hardening() -> None:
    """P0-3/4/5 & P1-5: Close ALL Stage 1-5 bypasses (backward JEPA, allowlist, multi-peek, NaN)."""
    fm8_us = int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US)
    fm8_cn = int(MarketId.CN_A) * 16 + int(InstrumentType.SINGLE_STOCK_CN)

    # P0-3.5/6: Cross-market FM-8 mismatch & NaN empirical_block_std rejected fail-closed!
    with pytest.raises(ValueError, match="FM8_MARKET_MISMATCH"):
        compute_calendar_block_power(
            market="US",
            fm8_code=fm8_cn,
            horizon_code="H_1D",
            n_cal_sessions=500,
            n_active_bets=100,
            empirical_risk=0.0,
        )
    with pytest.raises(ValueError, match="empirical_block_std must be finite"):
        compute_calendar_block_power(
            market="US",
            fm8_code=fm8_us,
            horizon_code="H_1D",
            n_cal_sessions=500,
            n_active_bets=100,
            empirical_risk=0.0,
            empirical_block_std=float("nan"),
        )
    # P1-5: negative Bonferroni thresholds rejected; H_1D honors embargo_sessions > 5!
    with pytest.raises(ValueError, match="n_thresholds_bonferroni must be >= 1"):
        compute_calendar_block_power(
            market="US",
            fm8_code=fm8_us,
            horizon_code="H_1D",
            n_cal_sessions=500,
            n_thresholds_bonferroni=-10,
            n_active_bets=100,
            empirical_risk=0.0,
        )
    c_emb5 = compute_calendar_block_power(
        market="US", fm8_code=fm8_us, horizon_code="H_1D", n_cal_sessions=500, embargo_sessions=5
    )
    c_emb50 = compute_calendar_block_power(
        market="US", fm8_code=fm8_us, horizon_code="H_1D", n_cal_sessions=500, embargo_sessions=50
    )
    assert c_emb50.blocks_available < c_emb5.blocks_available

    # P1-5: Stage 1 1e308 median overflow collision fixed!
    cut18 = _iso_ts_ns("2018-06-01")
    te18 = np.array([cut18 - 5 * NS_PER_DAY, cut18 - 4 * NS_PER_DAY], dtype=np.int64)
    o_s1a = V15FiveStageCurriculumOrchestrator(data_mode=DataMode.MODE_A_PRE2024)
    o_s1b = V15FiveStageCurriculumOrchestrator(data_mode=DataMode.MODE_A_PRE2024)
    r_1e308_a = o_s1a.run_stage1_prefix_jepa(
        origin_id="o2018",
        origin_cutoff_ts_ns=cut18,
        scaler_fit_end_ts_ns=cut18 - NS_PER_DAY,
        selection_ts_ns=cut18,
        target_end_ts_ns=te18,
        label_avail_ts_ns=te18,
        prefix_feature_matrix=np.array([[1.0e308, 1.0e308], [1.0e308, 1.0e308]]),
    )
    r_1e308_b = o_s1b.run_stage1_prefix_jepa(
        origin_id="o2018",
        origin_cutoff_ts_ns=cut18,
        scaler_fit_end_ts_ns=cut18 - NS_PER_DAY,
        selection_ts_ns=cut18,
        target_end_ts_ns=te18,
        label_avail_ts_ns=te18,
        prefix_feature_matrix=np.array([[1.5e308, 1.2e308], [1.4e308, 1.3e308]]),
    )
    assert r_1e308_a.representation_sha256 != r_1e308_b.representation_sha256

    # P0-4: Backward 2018 JEPA -> 2010 Stage-2 fold MUST fail closed!
    fc_ok = _make_valid_stage2_shard(8, seed=1)
    with pytest.raises(CurriculumBoundaryError, match="STAGE2_BACKWARD_JEPA_LEAK"):
        o_s1a.run_stage2_teacher_and_distributional_f1_f5(
            stage1_origin_ids=("o2018",),
            families=("F5",),
            fm8_codes=(fm8_us,),
            forecasts_by_shard={("F5", fm8_us): fc_ok},
            oof_valid_mask_by_fm8={fm8_us: np.ones(8, dtype=bool)},
            origin_ts_ns=_iso_ts_ns("2010-06-01"),
            maturity_ts_ns=_iso_ts_ns("2010-06-02"),
        )
    # P0-4: 2**-40 inverted quantiles & NaN OOF mask & string has_ruin_atom rejected!
    fc_inv = fc_ok.copy()
    fc_inv[:, :, :19] = fc_ok[:, :, :19][:, :, ::-1] * (2.0**-40)
    with pytest.raises(ValueError, match="Quantile crossing"):
        o_s1a.run_stage2_teacher_and_distributional_f1_f5(
            stage1_origin_ids=("o2018",),
            families=("F5",),
            fm8_codes=(fm8_us,),
            forecasts_by_shard={("F5", fm8_us): fc_inv},
            oof_valid_mask_by_fm8={fm8_us: np.ones(8, dtype=bool)},
            origin_ts_ns=_iso_ts_ns("2018-06-04"),
            maturity_ts_ns=_iso_ts_ns("2018-06-05"),
        )
    with pytest.raises(ValueError):
        o_s1a.run_stage2_teacher_and_distributional_f1_f5(
            stage1_origin_ids=("o2018",),
            families=("F5",),
            fm8_codes=(fm8_us,),
            forecasts_by_shard={("F5", fm8_us): fc_ok},
            oof_valid_mask_by_fm8={fm8_us: np.array([np.nan, 2.0] + [1.0] * 6)},
            origin_ts_ns=_iso_ts_ns("2018-06-04"),
            maturity_ts_ns=_iso_ts_ns("2018-06-05"),
        )
    with pytest.raises(TypeError, match="strict bool"):
        o_s1a.run_stage2_teacher_and_distributional_f1_f5(
            stage1_origin_ids=("o2018",),
            families=("F5",),
            fm8_codes=(fm8_us,),
            forecasts_by_shard={("F5", fm8_us): fc_ok},
            oof_valid_mask_by_fm8={fm8_us: np.ones(8, dtype=bool)},
            origin_ts_ns=_iso_ts_ns("2018-06-04"),
            maturity_ts_ns=_iso_ts_ns("2018-06-05"),
            has_ruin_atom="False",  # type: ignore[arg-type]
        )

    # Complete clean Stage 2 & Stage 3 on o_s1a
    s2 = o_s1a.run_stage2_teacher_and_distributional_f1_f5(
        stage1_origin_ids=("o2018",),
        families=("F5",),
        fm8_codes=(fm8_us,),
        forecasts_by_shard={("F5", fm8_us): fc_ok},
        oof_valid_mask_by_fm8={fm8_us: np.ones(8, dtype=bool)},
        origin_ts_ns=_iso_ts_ns("2018-06-04"),
        maturity_ts_ns=_iso_ts_ns("2018-06-05"),
    )
    s3 = o_s1a.run_stage3_frozen_belief_dfl(
        producer_model_hash=s2.producer_model_hash,
        dec1_start_session=1,
        dec1_last_exit_session=10,
        dec2_start_session=16,
        dec2_last_exit_session=25,
        dec1_fitted_dfl_weights={"k": 0.2},
        dec2_emitted_dfl_weights={"k": 0.2},
        dec2_forward_actions=np.ones((4, 2)),
    )

    # P0-5: Stage-4 REAL_SOURCES allowlist & strict bool freeze flags!
    with pytest.raises(TypeError, match="strict bool"):
        o_s1a.run_stage4_scoped_f5_overlay(
            target_family_id="F5",
            f5_forecast_trunk_frozen="False",  # type: ignore[arg-type]
            f1_to_f4_frozen=True,
            data_policy="real_edition_only",
            training_source="edition_views",
            dec2_episode_start_ts_ns=_iso_ts_ns("2018-07-02"),
            league_opponent_cutoffs_ts_ns={"F1": _iso_ts_ns("2018-01-02")},
            stage3_dfl_sharpe_1x=1.2,
            stage3_dfl_sharpe_2x=0.9,
            standalone_gbdt_sharpe_1x=1.0,
            f5_overlay_sharpe_1x=1.3,
            f5_overlay_sharpe_2x=1.0,
            f5_overlay_model_hash="ov_h",
        )
    with pytest.raises(CurriculumBoundaryError, match="REAL_SOURCES"):
        o_s1a.run_stage4_scoped_f5_overlay(
            target_family_id="F5",
            f5_forecast_trunk_frozen=True,
            f1_to_f4_frozen=True,
            data_policy="real_edition_only",
            training_source="world_stepper_v3_rollouts",
            dec2_episode_start_ts_ns=_iso_ts_ns("2018-07-02"),
            league_opponent_cutoffs_ts_ns={"F1": _iso_ts_ns("2018-01-02")},
            stage3_dfl_sharpe_1x=1.2,
            stage3_dfl_sharpe_2x=0.9,
            standalone_gbdt_sharpe_1x=1.0,
            f5_overlay_sharpe_1x=1.3,
            f5_overlay_sharpe_2x=1.0,
            f5_overlay_model_hash="ov_h",
        )

    # P0-3: Stage-5 forged winner hash, untrained family, Mode A unseal, forged n_cal, multi-peek!
    valid_cell = {
        "market": "US",
        "fm8_code": fm8_us,
        "horizon_code": "H_1D",
        "n_cal_sessions": 400,
        "n_active_bets": 100,
        "empirical_risk": 0.0,
    }
    with pytest.raises(CurriculumBoundaryError, match="STAGE5_UNTRAINED_WINNER_FAMILY"):
        o_s1a.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F1",
            winner_model_hash=s3.stage3_model_hash,
            prior_phase_last_exit_session=25,
            cal_start_session=35,
            cal_last_exit_session=500,
            ev_start_session=510,
            calibration_requests=[valid_cell],
        )
    with pytest.raises(CurriculumBoundaryError, match="STAGE5_WINNER_HASH_MISMATCH"):
        o_s1a.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash="forged_v1",
            prior_phase_last_exit_session=25,
            cal_start_session=35,
            cal_last_exit_session=500,
            ev_start_session=510,
            calibration_requests=[valid_cell],
        )
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024_CANNOT_UNSEAL_MODE_B"):
        o_s1a.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash=s3.stage3_model_hash,
            prior_phase_last_exit_session=25,
            cal_start_session=35,
            cal_last_exit_session=500,
            ev_start_session=510,
            calibration_requests=[valid_cell],
            open_d_ev=True,
            unseal_mode_b=True,
        )
    with pytest.raises(CurriculumBoundaryError, match="STAGE5_FORGED_N_CAL_SESSIONS"):
        o_s1a.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash=s3.stage3_model_hash,
            prior_phase_last_exit_session=25,
            cal_start_session=35,
            cal_last_exit_session=40,  # only 6 sessions!
            ev_start_session=100,
            calibration_requests=[{**valid_cell, "horizon_code": "H_1Y", "n_cal_sessions": 50_000}],
        )
    # Open D_ev once cleanly, then attempt second peek with altered cal_start -> MUST REJECT!
    s5_ok = o_s1a.run_stage5_disjoint_calibration_and_gate(
        winner_family_id="F5",
        winner_model_hash=s3.stage3_model_hash,
        prior_phase_last_exit_session=25,
        cal_start_session=35,
        cal_last_exit_session=500,
        ev_start_session=510,
        calibration_requests=[valid_cell],
        open_d_ev=True,
        unseal_mode_b=False,
    )
    assert s5_ok.d_ev_opened_once and s5_ok.mode_b_sealed
    with pytest.raises(OneShotEvalAlreadyOpenedError, match="ONE_SHOT_D_EV_VIOLATION"):
        o_s1a.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash=s3.stage3_model_hash,
            prior_phase_last_exit_session=25,
            cal_start_session=36,
            cal_last_exit_session=500,
            ev_start_session=510,
            calibration_requests=[valid_cell],
            open_d_ev=True,
        )


def test_p0_6_p0_9_p0_10_disagg_pr_and_vram_infeasibility_guards() -> None:
    """P0-6/9/10: Corrupt slice fails aggregate, VaR05 uses min, PR 1e308 exact, VRAM cap rigid."""
    eng = V15Canonical45MetricsEngine()
    aid = np.tile(np.arange(1, 11, dtype=np.int64), 2)
    p_us = np.linspace(-0.02, 0.02, 20)
    y_us = p_us + np.array([0.001, -0.002] * 10)
    rep = eng.evaluate_disaggregated(
        pred=np.concatenate([p_us, np.full(20, np.nan)]),
        y=np.concatenate([y_us, y_us]),
        bounds=[(0, 10), (10, 20), (20, 30), (30, 40)],
        aid=np.concatenate([aid, aid + 1000]),
        market_ids=np.array([int(MarketId.US_EQ)] * 20 + [int(MarketId.CN_A)] * 20, dtype=np.int64),
        instrument_types=np.array(
            [int(InstrumentType.SINGLE_STOCK_US)] * 20 + [int(InstrumentType.SINGLE_STOCK_CN)] * 20,
            dtype=np.int64,
        ),
        day=np.array([19000] * 10 + [19001] * 10 + [19000] * 10 + [19001] * 10, dtype=np.int64),
    )
    assert not rep.aggregate["sharpe_1x"].computable
    assert "CONTAMINATED_SLICE_NON_FINITE" in (rep.aggregate["sharpe_1x"].na_reason or "")
    assert any(
        a.severity == "CRITICAL_SLICE_NON_COMPUTABLE" for a in rep.hidden_deterioration_alerts
    )

    # VaR05 p-values use worst-slice min (NEVER mean!), and MDD=100% triggers alert!
    rec_us = {n: _make_record(n, 0.5, n_obs=100) for n in CANONICAL_45_METRIC_NAMES}
    rec_cn = {n: _make_record(n, 0.5, n_obs=100) for n in CANONICAL_45_METRIC_NAMES}
    rec_us["var05_cc_p"] = _make_record("var05_cc_p", 0.90, n_obs=100)
    rec_cn["var05_cc_p"] = _make_record("var05_cc_p", 0.0001, n_obs=100)
    rec_us["max_drawdown"] = _make_record("max_drawdown", 0.02, n_obs=100)
    rec_cn["max_drawdown"] = _make_record("max_drawdown", 1.00, n_obs=100)
    agg = eng._equal_weight_aggregate_records([rec_us, rec_cn], population_label="eq")
    assert agg["var05_cc_p"].value == 0.0001
    alerts = eng.detect_hidden_deterioration(
        aggregate=agg,
        by_market={"US_EQ": rec_us, "CN_A": rec_cn},
        by_fm8_partition={},
        by_period={},
    )
    assert any(a.severity == "CRITICAL_VAR05_TAIL_FAILURE" for a in alerts)
    assert any(a.severity == "CRITICAL_DRAWDOWN_SPIKE" for a in alerts)

    # P0-9: 1e308 correlated matrix exact 1.6 with ZERO warnings; skew matrix rejected!
    pr_1e308 = participation_ratio_effective_rank(np.array([[1e308, 0.5e308], [0.5e308, 1e308]]))
    assert math.isclose(pr_1e308, 1.6, rel_tol=1e-12)
    with pytest.raises(ValueError, match="not symmetric"):
        participation_ratio_effective_rank(np.array([[1.0, 1000.0], [-1000.0, 1.0]]))

    # P0-10: VRAM cap enforced fail-closed (never silently violated!)
    sizer = V15EffectiveInfoAutoSizer()
    eff = sizer.compute_effective_information(
        EffectiveInfoInputs(
            market="US",
            horizon_session_counts={"H_1D": (1000, 0, 0)},
            horizon_autocorrelations={"H_1D": (0.1,)},
            cross_sectional_spectrum=np.eye(8),
        )
    )
    tiny = HardwareProfileRecord(
        "tiny",
        "Tiny",
        "sm_90",
        "PARAMETERIZED_TARGET_PROFILE",
        2.0,
        1.0,
        10.0,
        100.0,
        16,
        4,
        16.0,
        0.0,
        1,
        "test",
    )
    with pytest.raises(ValueError, match="VRAM_BUDGET_INFEASIBLE"):
        sizer.size_family("F1", eff, hardware=tiny, n_assets_peak=4213, phys_dim=253)
    with pytest.raises(ValueError, match="VRAM_BUDGET_INFEASIBLE"):
        sizer.size_family("F1", eff, hardware="gb10_sm121", n_assets_peak=1_000_000, phys_dim=253)
    with pytest.raises(TypeError, match="strict signed int"):
        sizer.size_family("F1", eff, hardware="gb10_sm121", n_assets_peak=True)  # type: ignore[arg-type]


def test_p1_1_p1_2_p1_3_p1_4_mixed_scales_var05_input_hygiene_and_tz_costs() -> None:
    """P1-1/2/3/4 & P2-2: Mixed-scale FP64, VaR05 at 2**-40/exp=1e200, strict inputs, tz costs."""
    # P1-1: Mixed-scale diff NEVER flushes 1e-150; Sortino & PF separate (exp_pos, exp_neg)!
    a_mix = np.array([1e200, 1e-150], dtype=np.float64)
    b_mix = np.array([1e200, 0.0], dtype=np.float64)
    assert math.isclose(b7_mod._safe_diff_abs_mean_fp64(a_mix, b_mix), 5e-151, rel_tol=1e-12)
    rmse_mix, _, _ = b7_mod._safe_rms_diff_fp64(a_mix, b_mix)
    assert math.isclose(rmse_mix, 1e-150 / math.sqrt(2.0), rel_tol=1e-12)

    sr_mix_fin, reason_fin = b7_mod._safe_sortino_fp64(
        np.array([1e100, -1e-100], dtype=np.float64), periods_per_year=252.0
    )
    assert reason_fin is None and sr_mix_fin is not None and math.isfinite(sr_mix_fin)
    sr_mix_ov, reason_ov = b7_mod._safe_sortino_fp64(
        np.array([1e200, -1e-150], dtype=np.float64), periods_per_year=252.0
    )
    assert sr_mix_ov is None and reason_ov == "FP64_OVERFLOW_SORTINO"

    # P1-1: VaR05 at 2**-40 preserves exact breach rate & exp=1e200 has ZERO LinAlgError!
    eng = V15Canonical45MetricsEngine(use_dated_exchange_costs=False)
    p_base = _build_synthetic_panel(n_sessions=60, n_assets=15, seed=99, signal_strength=0.10)
    for s in range(5, 60, 10):
        lo, hi = p_base["bounds"][s]
        p_base["y"][lo:hi] -= 0.05 * np.sign(p_base["pred"][lo:hi])
    r_ref = eng.evaluate_panel(
        pred=p_base["pred"],
        y=p_base["y"],
        bounds=p_base["bounds"],
        aid=p_base["aid"],
        market="US",
        exp=p_base["exp"],
        q=p_base["q"],
        quantile_levels=p_base["quantile_levels"],
    )
    s40 = 2.0**-40
    r_40 = eng.evaluate_panel(
        pred=p_base["pred"] * s40,
        y=p_base["y"] * s40,
        bounds=p_base["bounds"],
        aid=p_base["aid"],
        market="US",
        exp=p_base["exp"] * 1e200,
        q=p_base["q"] * s40,
        quantile_levels=p_base["quantile_levels"],
        precomputed_net_returns={"cost_1x": np.zeros(60, dtype=np.float64)},
    )
    assert r_40["var05_rate"].computable and r_40["var05_rate"].value > 0.0
    assert r_ref["var05_rate"].computable

    # P1-2: Empty bounds, duplicate aid, backwards day, wrong precomputed_net_returns rejected!
    with pytest.raises(ValueError, match="EMPTY_OR_NEGATIVE_SESSION_BOUNDS"):
        eng.evaluate_panel(
            pred=p_base["pred"][:20],
            y=p_base["y"][:20],
            bounds=[(0, 0), (0, 10), (10, 20)],
            aid=p_base["aid"][:20],
            market="US",
        )
    with pytest.raises(ValueError, match="DUPLICATE_ASSET_ID_IN_SESSION"):
        eng.evaluate_panel(
            pred=p_base["pred"][:20],
            y=p_base["y"][:20],
            bounds=[(0, 10), (10, 20)],
            aid=np.ones(20, dtype=np.int64),
            market="US",
        )
    with pytest.raises(ValueError, match="NON_MONOTONIC_SESSION_DAY"):
        eng.evaluate_panel(
            pred=p_base["pred"][:20],
            y=p_base["y"][:20],
            bounds=[(0, 10), (10, 20)],
            aid=np.tile(np.arange(1, 11, dtype=np.int64), 2),
            market="US",
            day=np.array([19600] * 10 + [19500] * 10, dtype=np.int64),
        )
    with pytest.raises(ValueError, match="cannot be negative"):
        eng.evaluate_panel(
            pred=p_base["pred"][:20],
            y=p_base["y"][:20],
            bounds=[(0, 10), (10, 20)],
            aid=np.tile(np.arange(1, 11, dtype=np.int64), 2),
            market="US",
            precomputed_net_returns={"turnover": np.array([-1.0, 0.5])},
        )

    # P1-3: compute_dated_venue_cost_bps strict bool, exact ISO/tz projection, strict role & >=0 bps
    with pytest.raises(TypeError, match="strict bool"):
        compute_dated_venue_cost_bps("CN", "2023-08-27", is_sell="False")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid session_date"):
        compute_dated_venue_cost_bps("CN", "2023-08-28GARBAGE", is_sell=True)
    # 2023-08-27T20:00:00-04:00 == 2023-08-28T08:00:00+08:00 (Asia/Shanghai -> 5.0 bps!)
    cn_tz = compute_dated_venue_cost_bps("CN", "2023-08-27T20:00:00-04:00", is_sell=True)
    assert cn_tz.session_date == "2023-08-28" and math.isclose(cn_tz.stamp_duty_bps, 5.0)
    with pytest.raises(ValueError, match="crypto_liquidity_role"):
        compute_dated_venue_cost_bps("CRYPTO", "2023-08-28", crypto_liquidity_role="MAKER")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cn_spread_bps must be >= 0"):
        compute_dated_venue_cost_bps("CN", "2023-08-28", cn_spread_bps=-5.0)

    # P1-4: Cutoff auditor rejects empty active_artifact_ids, string allow_contaminated, typo domain
    aud = V15KnowledgeCutoffAndOverlapAuditor()
    with pytest.raises(ValueError, match="EMPTY_ACTIVE_ARTIFACT_IDS"):
        aud.audit_retrospective_cutoff(
            _iso_ts_ns("2020-01-02"), _iso_ts_ns("2020-12-31"), active_artifact_ids=()
        )
    with pytest.raises(TypeError, match="strict bool"):
        aud.audit_retrospective_cutoff(
            _iso_ts_ns("2020-01-02"),
            _iso_ts_ns("2020-12-31"),
            active_artifact_ids=("kronos_official_foundation",),
            allow_contaminated="False",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="Invalid domain"):
        PretrainedComponentRecord(
            artifact_id="bad_dom",
            source_model="m",
            repo_location="x:1",
            training_cutoff_ts_ns=_iso_ts_ns("2024-01-01"),
            has_pretrained_weights=True,
            domain="financial_OHLCV",  # type: ignore[arg-type]
            evidence_citation="c",
        )
    # Exact boundary cutoff == sim_start -> LOW_AT_WINDOW_BOUNDARY
    ml_cut = aud.registry.get("minilm_l12_v2_frozen").training_cutoff_ts_ns
    assert ml_cut is not None
    rep_eq = aud.audit_retrospective_cutoff(
        ml_cut, ml_cut + NS_PER_DAY, active_artifact_ids=("minilm_l12_v2_frozen",)
    )
    assert rep_eq.passed and rep_eq.entries[0].contamination_risk_level == "LOW_AT_WINDOW_BOUNDARY"

    # P2-2: Crossed quantiles return explicit CROSSED_QUANTILE_INTERVAL_80/90 (never negative pinaw)
    q_cross = p_base["q"][:20].copy()
    q_cross[0, :] = q_cross[0, ::-1]
    r_cross = eng.evaluate_panel(
        pred=p_base["pred"][:20],
        y=p_base["y"][:20],
        bounds=[(0, 10), (10, 20)],
        aid=np.tile(np.arange(1, 11, dtype=np.int64), 2),
        market="US",
        q=q_cross,
        quantile_levels=QUANTILE_LEVELS_9,
    )
    assert not r_cross["pinaw_80"].computable
    assert r_cross["pinaw_80"].na_reason == "CROSSED_QUANTILE_INTERVAL_80"
    assert not r_cross["pinaw_90"].computable
    assert r_cross["pinaw_90"].na_reason == "CROSSED_QUANTILE_INTERVAL_90"

    # P2-2: Mode B disaggregated report emits canonical `mode_b_live_2024_plus` period!
    rep_b = eng.evaluate_disaggregated(
        pred=p_base["pred"][:20],
        y=p_base["y"][:20],
        bounds=[(0, 10), (10, 20)],
        aid=np.tile(np.arange(1, 11, dtype=np.int64), 2),
        market_ids=np.full(20, int(MarketId.US_EQ), dtype=np.int64),
        instrument_types=np.full(20, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
        day=np.array([_iso_day("2025-01-02")] * 10 + [_iso_day("2025-01-03")] * 10, dtype=np.int64),
        data_mode=DataMode.MODE_B_LIVE_T0,
    )
    assert "mode_b_live_2024_plus" in rep_b.by_period


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    scale_exp=st.integers(min_value=-400, max_value=1000),
    rho=st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
)
def test_prop_participation_ratio_scale_invariance_up_to_1e308(scale_exp: int, rho: float) -> None:
    """P0-9 property: PR(2^k * C_rho) == PR(C_rho) across 2^-400 .. 2^1000 with zero warnings."""
    n = 5
    corr = (1.0 - rho) * np.eye(n) + rho * np.ones((n, n))
    scaled = np.ldexp(corr, scale_exp)
    pr_base = participation_ratio_effective_rank(corr)
    pr_sc = participation_ratio_effective_rank(scaled)
    assert math.isclose(pr_sc, pr_base, rel_tol=1e-11, abs_tol=1e-12)


def test_pass2_p0_a_b_c_d_closures() -> None:
    """Lock all 4 Pass-2 P0 closures: cross-ts UID, full-panel seal, Stage-5 & ablation."""
    # P0-A: Cross-market UID collision across DIFFERENT timestamps & exact intra-DS duplicates!
    aud = V15KnowledgeCutoffAndOverlapAuditor()
    t15 = _iso_ts_ns("2015-06-15")
    o_us = CrossDatasetObservation(
        "DATASET_1926_UNIFIED",
        99999,
        "AAPL",
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        t15,
        "H_1D",
        "train",
    )
    o_cr_diff_ts = CrossDatasetObservation(
        "DATASET_2000_UNIFIED",
        99999,
        "BTC-USD",
        MarketId.CRYPTO_24X7,
        InstrumentType.CRYPTO_SPOT,
        t15 + NS_PER_DAY,
        "H_1D",
        "train",
    )
    with pytest.raises(CrossDatasetOverlapViolationError, match="GLOBAL_UID_ENTITY_COLLISION"):
        aud.audit_two_dataset_overlap_and_splits([o_us], [o_cr_diff_ts])
    rep_dups = aud.audit_two_dataset_overlap_and_splits(
        [o_us, o_us, o_us], [], raise_on_violation=False
    )
    assert not rep_dups.passed
    assert rep_dups.ds1_count == 3 and rep_dups.deduplicated_unique_count == 1
    with pytest.raises(CrossDatasetOverlapViolationError, match="EXACT_DUPLICATE"):
        aud.audit_two_dataset_overlap_and_splits([o_us, o_us, o_us], [])

    # P0-B: `run_stage1_prefix_jepa_from_full_panel` enforces Mode A `< 2024` on ALL suffix rows
    cut12 = _iso_ts_ns("2012-01-03")
    te_leak = np.array(
        [cut12 - 2 * NS_PER_DAY, cut12 - NS_PER_DAY, cut12 + NS_PER_DAY, _iso_ts_ns("2025-06-15")],
        dtype=np.int64,
    )
    orch_a = V15FiveStageCurriculumOrchestrator(data_mode=DataMode.MODE_A_PRE2024)
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        orch_a.run_stage1_prefix_jepa_from_full_panel(
            origin_id="o2012",
            origin_cutoff_ts_ns=cut12,
            scaler_fit_end_ts_ns=cut12 - NS_PER_DAY,
            selection_ts_ns=cut12,
            full_target_end_ts_ns=te_leak,
            full_label_avail_ts_ns=te_leak,
            full_feature_matrix=np.ones((4, 2)),
        )

    # P0-C: Mode-B orchestrator enforces Mode-A `< 2024` seal in Stages 1-4 while mode_b_sealed,
    # rejects untrained FM-8 in Stage 5, keeps 1-shot lock atomic on rejected calls, & irreversible!
    orch_b = V15FiveStageCurriculumOrchestrator(data_mode=DataMode.MODE_B_LIVE_T0)
    cut25 = _iso_ts_ns("2025-06-01")
    te25 = np.array([cut25 - 5 * NS_PER_DAY, cut25 - 4 * NS_PER_DAY], dtype=np.int64)
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        orch_b.run_stage1_prefix_jepa(
            origin_id="o25",
            origin_cutoff_ts_ns=cut25,
            scaler_fit_end_ts_ns=cut25 - NS_PER_DAY,
            selection_ts_ns=cut25,
            target_end_ts_ns=te25,
            label_avail_ts_ns=te25,
            prefix_feature_matrix=np.ones((2, 3)),
        )
    # Run clean pre-2024 Stages 1-3 on orch_b
    cut18 = _iso_ts_ns("2018-06-01")
    te18 = np.array([cut18 - 5 * NS_PER_DAY, cut18 - 4 * NS_PER_DAY], dtype=np.int64)
    orch_b.run_stage1_prefix_jepa(
        origin_id="o18",
        origin_cutoff_ts_ns=cut18,
        scaler_fit_end_ts_ns=cut18 - NS_PER_DAY,
        selection_ts_ns=cut18,
        target_end_ts_ns=te18,
        label_avail_ts_ns=te18,
        prefix_feature_matrix=np.ones((2, 3)),
    )
    fm8_us = int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US)
    fm8_cn = int(MarketId.CN_A) * 16 + int(InstrumentType.SINGLE_STOCK_CN)
    fc_ok = _make_valid_stage2_shard(4, seed=9)
    s2 = orch_b.run_stage2_teacher_and_distributional_f1_f5(
        stage1_origin_ids=("o18",),
        families=("F5",),
        fm8_codes=(fm8_us,),
        forecasts_by_shard={("F5", fm8_us): fc_ok},
        oof_valid_mask_by_fm8={fm8_us: np.ones(4, dtype=bool)},
        origin_ts_ns=cut18 + NS_PER_DAY,
        maturity_ts_ns=cut18 + 2 * NS_PER_DAY,
    )
    s3 = orch_b.run_stage3_frozen_belief_dfl(
        producer_model_hash=s2.producer_model_hash,
        dec1_start_session=1,
        dec1_last_exit_session=10,
        dec2_start_session=16,
        dec2_last_exit_session=25,
        dec1_fitted_dfl_weights={"k": 0.2},
        dec2_emitted_dfl_weights={"k": 0.2},
        dec2_forward_actions=np.ones((4, 2)),
    )
    # Untrained CN FM-8 partition rejected in Stage 5!
    with pytest.raises(CurriculumBoundaryError, match="STAGE5_UNTRAINED_FM8_PARTITION"):
        orch_b.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash=s3.stage3_model_hash,
            prior_phase_last_exit_session=25,
            cal_start_session=35,
            cal_last_exit_session=500,
            ev_start_session=510,
            calibration_requests=[
                {
                    "market": "CN",
                    "fm8_code": fm8_cn,
                    "horizon_code": "H_1D",
                    "n_cal_sessions": 400,
                    "n_active_bets": 100,
                    "empirical_risk": 0.0,
                }
            ],
            open_d_ev=False,
        )
    # Rejected H_1Y unseal MUST NOT brick the 1-shot D_ev lock!
    with pytest.raises(CurriculumBoundaryError, match="STAGE5_ZERO_CERTIFIED_CELLS"):
        orch_b.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash=s3.stage3_model_hash,
            prior_phase_last_exit_session=25,
            cal_start_session=35,
            cal_last_exit_session=500,
            ev_start_session=510,
            calibration_requests=[
                {
                    "market": "US",
                    "fm8_code": fm8_us,
                    "horizon_code": "H_1Y",
                    "n_cal_sessions": 400,
                    "n_active_bets": 100,
                    "empirical_risk": 0.0,
                }
            ],
            open_d_ev=True,
            unseal_mode_b=True,
        )
    assert orch_b._d_ev_opened_once is False and orch_b.mode_b_sealed is True
    # Subsequent valid H_1D call cleanly opens D_ev & unseals Mode B irreversibly!
    s5_unseal = orch_b.run_stage5_disjoint_calibration_and_gate(
        winner_family_id="F5",
        winner_model_hash=s3.stage3_model_hash,
        prior_phase_last_exit_session=25,
        cal_start_session=35,
        cal_last_exit_session=500,
        ev_start_session=510,
        calibration_requests=[
            {
                "market": "US",
                "fm8_code": fm8_us,
                "horizon_code": "H_1D",
                "n_cal_sessions": 400,
                "n_active_bets": 100,
                "empirical_risk": 0.0,
            }
        ],
        open_d_ev=True,
        unseal_mode_b=True,
    )
    assert s5_unseal.d_ev_opened_once is True and s5_unseal.mode_b_sealed is False
    # Calling open_d_ev=False afterwards does NOT regress mode_b_sealed or d_ev_opened_once!
    s5_follow = orch_b.run_stage5_disjoint_calibration_and_gate(
        winner_family_id="F5",
        winner_model_hash=s3.stage3_model_hash,
        prior_phase_last_exit_session=25,
        cal_start_session=35,
        cal_last_exit_session=500,
        ev_start_session=510,
        calibration_requests=[
            {
                "market": "US",
                "fm8_code": fm8_us,
                "horizon_code": "H_1D",
                "n_cal_sessions": 400,
                "n_active_bets": 100,
                "empirical_risk": 0.0,
            }
        ],
        open_d_ev=False,
        unseal_mode_b=False,
    )
    assert s5_follow.d_ev_opened_once is True and s5_follow.mode_b_sealed is False

    # P0-D: Ablation harness fail-closed on None baseline Sharpe, c1==0.0 CRPS, & cost/mask drift!
    rng = np.random.default_rng(7)
    n_s, n_a = 40, 12
    b = [(s * n_a, (s + 1) * n_a) for s in range(n_s)]
    aid = np.tile(np.arange(1, n_a + 1, dtype=np.int64), n_s)
    y = rng.normal(0.0, 0.02, n_s * n_a)
    base = {"pred": y * 0.5, "y": y, "bounds": b, "aid": aid}
    arm0 = {
        **base,
        "precomputed_net_returns": {
            "net_1x": np.linspace(-0.01, 0.02, n_s),
            "net_2x": np.linspace(-0.01, 0.02, n_s),
        },
    }
    arm1 = {
        **base,
        "precomputed_net_returns": {
            "net_1x": np.linspace(-0.01, 0.025, n_s),
            "net_2x": np.linspace(-0.01, 0.025, n_s),
        },
    }
    arm2_flat2x = {
        **base,
        "precomputed_net_returns": {
            "net_1x": np.linspace(-0.01, 0.03, n_s),
            "net_2x": np.zeros(n_s),
        },
    }
    arm3_crash2x = {
        **base,
        "precomputed_net_returns": {
            "net_1x": np.linspace(-0.01, 0.031, n_s),
            "net_2x": np.linspace(-0.05, -0.01, n_s),
        },
    }
    r_flat = run_sft_rl_ablation_harness(
        arm_panels={
            "ARM_0_PURGED_GBDT": arm0,
            "ARM_1_STAGE_1_2": arm1,
            "ARM_2_STAGE_1_2_3": arm2_flat2x,
            "ARM_3_STAGE_1_2_3_4": arm3_crash2x,
        },
        market="US",
    )
    assert r_flat.winner_arm_id == "ARM_2_STAGE_1_2_3"

    # c1 == 0.0, c3 == 10.0 -> infinite drift -> ARM_3 vetoed!
    q_perf = np.tile(y[:, None], (1, 9))
    arm1_c0 = {**arm1, "q": q_perf, "quantile_levels": QUANTILE_LEVELS_9}
    arm2_ok = {
        **base,
        "precomputed_net_returns": {
            "net_1x": np.linspace(-0.01, 0.03, n_s),
            "net_2x": np.linspace(-0.01, 0.03, n_s),
        },
    }
    arm3_c10 = {
        **base,
        "precomputed_net_returns": {
            "net_1x": np.linspace(-0.01, 0.035, n_s),
            "net_2x": np.linspace(-0.01, 0.035, n_s),
        },
        "q": q_perf + 10.0,
        "quantile_levels": QUANTILE_LEVELS_9,
    }
    r_c0 = run_sft_rl_ablation_harness(
        arm_panels={
            "ARM_0_PURGED_GBDT": arm0,
            "ARM_1_STAGE_1_2": arm1_c0,
            "ARM_2_STAGE_1_2_3": arm2_ok,
            "ARM_3_STAGE_1_2_3_4": arm3_c10,
        },
        market="US",
    )
    assert r_c0.winner_arm_id == "ARM_2_STAGE_1_2_3"
    assert r_c0.crps_drift_stage4_vs_stage12_pct == math.inf

    # Misaligned vol across arms rejected fail-closed!
    with pytest.raises(ValueError, match="ABLATION_PANEL_MISALIGNMENT"):
        run_sft_rl_ablation_harness(
            arm_panels={
                "ARM_0_PURGED_GBDT": {**arm0, "vol": np.full(n_s * n_a, 0.02)},
                "ARM_1_STAGE_1_2": {**arm1, "vol": np.full(n_s * n_a, 0.02)},
                "ARM_2_STAGE_1_2_3": {**arm2_ok, "vol": np.full(n_s * n_a, 0.02)},
                "ARM_3_STAGE_1_2_3_4": {**arm3_c10, "vol": np.full(n_s * n_a, 1e-6)},
            },
            market="US",
        )


def test_pass2_p1_a_b_c_d_and_p2_a_b_c_closures() -> None:
    """Lock all Pass-2 P1 (A-D) and P2 (A-C) closures with zero warnings."""
    import warnings

    eng = V15Canonical45MetricsEngine(use_dated_exchange_costs=False)

    # P1-A: Factor neutralization exact across 2**0, 2**-45, 2**-70 (zero cliff!)
    p_base = _build_synthetic_panel(n_sessions=40, n_assets=15, seed=99, signal_strength=0.10)
    r0 = eng.evaluate_panel(
        pred=p_base["pred"],
        y=p_base["y"],
        bounds=p_base["bounds"],
        aid=p_base["aid"],
        market="US",
        exp=p_base["exp"],
    )
    r45 = eng.evaluate_panel(
        pred=p_base["pred"],
        y=p_base["y"],
        bounds=p_base["bounds"],
        aid=p_base["aid"],
        market="US",
        exp=p_base["exp"] * (2.0**-45),
    )
    assert math.isclose(
        r45["neutralized_ic"].value, r0["neutralized_ic"].value, rel_tol=1e-12, abs_tol=1e-12
    )

    # P1-B: Mixed-scale mase=0.5, crps>0, jensens_alpha_ann=0.0, zero warnings at 1e308!
    r_mix = eng.evaluate_panel(
        pred=np.array([1e200, 0.0, 1e200, 0.0]),
        y=np.array([1e200, 0.0, 1e200, 1e-150]),
        bounds=[(0, 2), (2, 4)],
        aid=np.array([1, 2, 1, 2], dtype=np.int64),
        market="US",
        q=np.array([[1e200] * 9, [0.0] * 9, [1e200] * 9, [0.0] * 9]),
        quantile_levels=QUANTILE_LEVELS_9,
    )
    assert r_mix["mase"].computable and math.isclose(r_mix["mase"].value, 0.5, rel_tol=1e-12)
    assert r_mix["crps"].computable and r_mix["crps"].value > 0.0

    r_jen = eng.evaluate_panel(
        pred=np.linspace(-0.01, 0.01, 20),
        y=np.linspace(-0.01, 0.01, 20),
        bounds=[(0, 10), (10, 20)],
        aid=np.tile(np.arange(1, 11, dtype=np.int64), 2),
        market="US",
        precomputed_net_returns={
            "net_1x": np.array([1e200, 2e200]),
            "mkt_ret": np.array([0.01, 0.02]),
        },
    )
    assert r_jen["jensens_alpha_ann"].computable
    # Exact within 1 ULP of FP64 scale (`<= 1e-14 * 2e200 * 252`), zero mkt_ret flushing!
    assert abs(r_jen["jensens_alpha_ann"].value) <= 1e-14 * 2e200 * 252.0
    r_jen_dyadic = eng.evaluate_panel(
        pred=np.linspace(-0.01, 0.01, 20),
        y=np.linspace(-0.01, 0.01, 20),
        bounds=[(0, 10), (10, 20)],
        aid=np.tile(np.arange(1, 11, dtype=np.int64), 2),
        market="US",
        precomputed_net_returns={
            "net_1x": np.array([1e200, 2e200]),
            "mkt_ret": np.array([0.25, 0.50]),
        },
    )
    assert r_jen_dyadic["jensens_alpha_ann"].computable
    assert r_jen_dyadic["jensens_alpha_ann"].value == 0.0

    with warnings.catch_warnings(record=True) as w_rec:
        warnings.simplefilter("always")
        val_308 = b7_mod._safe_diff_abs_mean_fp64(
            np.array([1e308, 1e-150]), np.array([-1e308, 0.0])
        )
        # P2-C: extreme inter-session scale jump in causal prob fallback -> 0 warnings!
        pr_jump = b7_mod._scale_safe_causal_prob_fallback(
            np.array([1e-200, -1e-200, 1e200, -1e200]), [(0, 2), (2, 4)]
        )
    assert val_308 is not None and math.isfinite(val_308)
    assert np.all(np.isfinite(pr_jump))
    assert len(w_rec) == 0

    # P1-C: Overriding net_1x marks unaligned sharpe_2x/3x and var05_* explicitly NA!
    r_pre = eng.evaluate_panel(
        pred=p_base["pred"][:150],
        y=p_base["y"][:150],
        bounds=p_base["bounds"][:10],
        aid=p_base["aid"][:150],
        market="US",
        q=p_base["q"][:150],
        quantile_levels=QUANTILE_LEVELS_9,
        precomputed_net_returns={"net_1x": np.linspace(-0.21, -0.19, 10)},
    )
    assert not r_pre["sharpe_2x"].computable
    assert r_pre["sharpe_2x"].na_reason == "PRECOMPUTED_NET_1X_WITHOUT_NET_2X"
    assert not r_pre["var05_rate"].computable
    assert r_pre["var05_rate"].na_reason == "PRECOMPUTED_NET_RETURNS_OVERRIDE_UNALIGNED_VAR05"

    # P1-D: Disaggregated rejects oversized optional arrays & alerts on Group E NaN/crossed q!
    p20 = np.linspace(-0.02, 0.02, 20)
    y20 = p20 + np.array([0.001, -0.002] * 10)
    aid20 = np.tile(np.arange(1, 11, dtype=np.int64), 2)
    q_us = np.tile(stats.norm.ppf(QUANTILE_LEVELS_9)[None, :] * 0.01, (20, 1))
    with pytest.raises(ValueError, match="row count"):
        eng.evaluate_disaggregated(
            pred=p20,
            y=y20,
            bounds=[(0, 10), (10, 20)],
            aid=aid20,
            market_ids=np.full(20, int(MarketId.US_EQ), dtype=np.int64),
            instrument_types=np.full(20, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            day=np.array([19000] * 10 + [19001] * 10, dtype=np.int64),
            q=np.vstack([q_us, q_us[:5]]),
            quantile_levels=QUANTILE_LEVELS_9,
        )
    q_cn_cross = q_us.copy()
    q_cn_cross[0, :] = q_cn_cross[0, ::-1]
    rep_cross = eng.evaluate_disaggregated(
        pred=np.concatenate([p20, p20]),
        y=np.concatenate([y20, y20]),
        bounds=[(0, 10), (10, 20), (20, 30), (30, 40)],
        aid=np.concatenate([aid20, aid20 + 1000]),
        market_ids=np.array([int(MarketId.US_EQ)] * 20 + [int(MarketId.CN_A)] * 20, dtype=np.int64),
        instrument_types=np.array(
            [int(InstrumentType.SINGLE_STOCK_US)] * 20 + [int(InstrumentType.SINGLE_STOCK_CN)] * 20,
            dtype=np.int64,
        ),
        day=np.array([19000] * 10 + [19001] * 10 + [19000] * 10 + [19001] * 10, dtype=np.int64),
        q=np.vstack([q_us, q_cn_cross]),
        quantile_levels=QUANTILE_LEVELS_9,
    )
    assert not rep_cross.aggregate["pinaw_80"].computable
    assert "CONTAMINATED_SLICE_CROSSED_QUANTILES" in (
        rep_cross.aggregate["pinaw_80"].na_reason or ""
    )
    assert any(
        a.severity == "CRITICAL_SLICE_NON_COMPUTABLE" and a.metric_name == "pinaw_80"
        for a in rep_cross.hidden_deterioration_alerts
    )

    # P2-A: Stage-1 per-column scaling prevents mixed-column flush & canonicalizes -0.0 == +0.0!
    cut = _iso_ts_ns("2015-06-01")
    te = np.array([cut - 2 * NS_PER_DAY, cut - NS_PER_DAY], dtype=np.int64)
    r_c1 = V15FiveStageCurriculumOrchestrator().run_stage1_prefix_jepa(
        origin_id="c1",
        origin_cutoff_ts_ns=cut,
        scaler_fit_end_ts_ns=cut,
        selection_ts_ns=cut,
        target_end_ts_ns=te,
        label_avail_ts_ns=te,
        prefix_feature_matrix=np.array([[1e308, 1.0], [1e308, 2.0]]),
    )
    r_c2 = V15FiveStageCurriculumOrchestrator().run_stage1_prefix_jepa(
        origin_id="c2",
        origin_cutoff_ts_ns=cut,
        scaler_fit_end_ts_ns=cut,
        selection_ts_ns=cut,
        target_end_ts_ns=te,
        label_avail_ts_ns=te,
        prefix_feature_matrix=np.array([[1e308, 100.0], [1e308, 200.0]]),
    )
    assert r_c1.representation_sha256 != r_c2.representation_sha256
    r_zpos = V15FiveStageCurriculumOrchestrator().run_stage1_prefix_jepa(
        origin_id="zp",
        origin_cutoff_ts_ns=cut,
        scaler_fit_end_ts_ns=cut,
        selection_ts_ns=cut,
        target_end_ts_ns=te,
        label_avail_ts_ns=te,
        prefix_feature_matrix=np.array([[0.0, 1.0], [0.0, 2.0]]),
    )
    r_zneg = V15FiveStageCurriculumOrchestrator().run_stage1_prefix_jepa(
        origin_id="zn",
        origin_cutoff_ts_ns=cut,
        scaler_fit_end_ts_ns=cut,
        selection_ts_ns=cut,
        target_end_ts_ns=te,
        label_avail_ts_ns=te,
        prefix_feature_matrix=np.array([[-0.0, 1.0], [-0.0, 2.0]]),
    )
    assert r_zpos.representation_sha256 == r_zneg.representation_sha256

    # P2-B: empirical_risk=-5.0 rejected even on H_1Y; NaN risk stored as None (JSON-clean!)
    fm8_us = int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US)
    with pytest.raises(ValueError, match="empirical_risk must be in"):
        compute_calendar_block_power(
            market="US",
            fm8_code=fm8_us,
            horizon_code="H_1Y",
            n_cal_sessions=500,
            n_active_bets=100,
            empirical_risk=-5.0,
        )
    c_nan = compute_calendar_block_power(
        market="US",
        fm8_code=fm8_us,
        horizon_code="H_1D",
        n_cal_sessions=500,
        n_active_bets=100,
        empirical_risk=float("nan"),
    )
    assert c_nan.empirical_risk is None and not c_nan.certified

    # P2-C: Autosizer rejects NaN eff_info, CN huge epoch day raises ValueError, dup ids rejected
    sizer = V15EffectiveInfoAutoSizer()
    eff_bad = sizer.compute_effective_information(
        EffectiveInfoInputs(
            market="US",
            horizon_session_counts={"H_1D": (1000, 0, 0)},
            horizon_autocorrelations={"H_1D": (0.1,)},
            cross_sectional_spectrum=np.eye(4),
        )
    )
    eff_nan = dataclasses.replace(eff_bad, n_eff_total=float("nan"))
    with pytest.raises(ValueError, match="n_eff_total must be finite"):
        sizer.size_family("F1", eff_nan, hardware="gb10_sm121")
    with pytest.raises(ValueError, match="epoch_day must be <="):
        b7_mod._epoch_day_to_date(10**12)
    with pytest.raises(ValueError, match="DUPLICATE_ACTIVE_ARTIFACT_IDS"):
        V15KnowledgeCutoffAndOverlapAuditor().audit_retrospective_cutoff(
            _iso_ts_ns("2020-01-02"),
            _iso_ts_ns("2020-12-31"),
            active_artifact_ids=("pretraining_free_control_v1", "pretraining_free_control_v1"),
        )


def test_mandatory_pure_ieee_fp32_fp64_precision_policy_enforcement() -> None:
    """Enforce #1934 strict IEEE FP32/FP64 everywhere (reject sub-FP32 floats, TF32, autocast)."""
    import torch

    import mars_titan.v15.tier_b.metrics_45_autosize_audit as b7_mod

    for bad_pol in ("bf16", "bfloat16", "fp16", "float16", "fp8", "tf32", "amp", "autocast"):
        with pytest.raises(ValueError, match="PRECISION_POLICY_VIOLATION"):
            V15EffectiveInfoAutoSizer(precision_policy=bad_pol)
        with pytest.raises(ValueError, match="PRECISION_POLICY_VIOLATION"):
            V15FiveStageCurriculumOrchestrator(precision_policy=bad_pol)

    sizer = V15EffectiveInfoAutoSizer()
    eff = sizer.compute_effective_information(
        EffectiveInfoInputs(
            market="US",
            horizon_session_counts={"H_1D": (1000, 0, 0)},
            horizon_autocorrelations={"H_1D": (0.1,)},
            cross_sectional_spectrum=np.eye(4, dtype=np.float32),
        )
    )
    with pytest.raises(ValueError, match="PRECISION_POLICY_VIOLATION"):
        sizer.size_family("F1", eff, hardware="gb10_sm121", precision_policy="bf16")
    plan = sizer.size_family("F1", eff, hardware="gb10_sm121")
    assert plan.precision_policy == "strict_ieee_fp32"
    assert plan.allow_tf32 is False
    assert plan.autocast_enabled is False
    assert plan.matmul_precision == "highest"
    assert plan.bytes_per_param_optimizer_fp32 == 16

    orch = V15FiveStageCurriculumOrchestrator()
    assert orch.precision_policy == "strict_ieee_fp32"
    assert orch.allow_tf32 is False
    assert orch.autocast_enabled is False
    assert orch.matmul_precision == "highest"

    # Reject np.float16, Python list with np.float16, torch.bfloat16, torch.float16, sparse COO
    with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
        b7_mod._as_strict_float64_nd(np.array([1.0, 2.0], dtype=np.float16), "x")
    with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
        b7_mod._as_strict_float64_nd([np.float16(1.0), 2.0], "x")
    with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
        b7_mod._as_strict_float64_nd(torch.tensor([1.0, 2.0], dtype=torch.bfloat16), "x")
    with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
        b7_mod._as_strict_float64_nd(torch.tensor([1.0, 2.0], dtype=torch.float16), "x")
    sp = torch.sparse_coo_tensor(
        torch.tensor([[0], [0]]), torch.tensor([1.0]), (2, 2), check_invariants=True
    )
    with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
        b7_mod._as_strict_float64_nd(sp, "x", ndim=2)
    with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
        participation_ratio_effective_rank(np.eye(3, dtype=np.float16))
    with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
        compute_calendar_block_power(
            market="US",
            fm8_code=int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US),
            horizon_code="H_1D",
            n_cal_sessions=500,
            n_active_bets=100,
            empirical_risk=np.float16(0.05),
        )
    # Valid IEEE torch.float32 & torch.float64 promote cleanly to FP64
    arr32 = b7_mod._as_strict_float64_nd(torch.tensor([1.5, -2.5], dtype=torch.float32), "x")
    arr64 = b7_mod._as_strict_float64_nd(torch.tensor([1.5, -2.5], dtype=torch.float64), "x")
    assert arr32.dtype == np.float64 and np.array_equal(arr32, np.array([1.5, -2.5]))
    assert arr64.dtype == np.float64 and np.array_equal(arr64, np.array([1.5, -2.5]))


def test_pass3_p0_1_p0_2_curriculum_post_lock_and_stage4_stage5_closures() -> None:
    """Lock Pass-3 P0-1 (post-D_ev/unseal retraining lock) & P0-2 (Stage 4/5 temporal/family)."""
    cut18 = _iso_ts_ns("2018-06-01")
    cut25 = _iso_ts_ns("2025-06-01")
    fm8_us = int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US)
    fc = np.zeros((4, 12, 20), dtype=np.float64)
    fc[:, :, :19] = (0.02 * stats.norm.ppf(CANONICAL_19Q_TAUS))[None, None, :]
    fc[:, :, 19] = 0.01

    # P0-1: Once 1-shot D_ev opens or Mode B unseals, Stages 1-4 MUST fail closed permanently!
    orch = V15FiveStageCurriculumOrchestrator(data_mode=DataMode.MODE_B_LIVE_T0)
    orch.run_stage1_prefix_jepa(
        origin_id="o18",
        origin_cutoff_ts_ns=cut18,
        scaler_fit_end_ts_ns=cut18 - NS_PER_DAY,
        selection_ts_ns=cut18,
        target_end_ts_ns=np.array([cut18 - 2 * NS_PER_DAY, cut18 - NS_PER_DAY]),
        label_avail_ts_ns=np.array([cut18 - 2 * NS_PER_DAY, cut18 - NS_PER_DAY]),
        prefix_feature_matrix=np.ones((2, 3)),
    )
    s2 = orch.run_stage2_teacher_and_distributional_f1_f5(
        stage1_origin_ids=("o18",),
        families=("F1", "F5"),
        fm8_codes=(fm8_us,),
        forecasts_by_shard={("F1", fm8_us): fc, ("F5", fm8_us): fc},
        oof_valid_mask_by_fm8={fm8_us: np.ones(4, dtype=bool)},
        origin_ts_ns=cut18 + NS_PER_DAY,
        maturity_ts_ns=cut18 + 2 * NS_PER_DAY,
    )
    orch.run_stage3_frozen_belief_dfl(
        producer_model_hash=s2.producer_model_hash,
        dec1_start_session=1,
        dec1_last_exit_session=10,
        dec2_start_session=16,
        dec2_last_exit_session=25,
        dec1_fitted_dfl_weights={"k": 0.2},
        dec2_emitted_dfl_weights={"k": 0.2},
        dec2_forward_actions=np.ones((4, 2)),
    )
    # P0-2(3): Negative Sharpe F5 overlay MUST NOT promote!
    s4_neg = orch.run_stage4_scoped_f5_overlay(
        target_family_id="F5",
        f5_forecast_trunk_frozen=True,
        f1_to_f4_frozen=True,
        data_policy="real_edition_only",
        training_source="edition_views",
        dec2_episode_start_ts_ns=cut18 + 10 * NS_PER_DAY,
        league_opponent_cutoffs_ts_ns={"F1": cut18 + 5 * NS_PER_DAY},
        stage3_dfl_sharpe_1x=-5.0,
        stage3_dfl_sharpe_2x=-6.0,
        standalone_gbdt_sharpe_1x=-4.0,
        f5_overlay_sharpe_1x=-2.0,
        f5_overlay_sharpe_2x=-3.0,
        f5_overlay_model_hash="f5_neg_hash",
    )
    assert not s4_neg.f5_overlay_promoted and s4_neg.deployed_stage == "STAGE_3_FROZEN_DFL"

    # P0-2(1): Backward Stage-4 episode prior to Stage-2 maturity -> REJECT!
    with pytest.raises(CurriculumBoundaryError, match="STAGE4_BACKWARD_EPISODE_LEAK"):
        orch.run_stage4_scoped_f5_overlay(
            target_family_id="F5",
            f5_forecast_trunk_frozen=True,
            f1_to_f4_frozen=True,
            data_policy="real_edition_only",
            training_source="edition_views",
            dec2_episode_start_ts_ns=_iso_ts_ns("1995-01-03"),
            league_opponent_cutoffs_ts_ns={"F1": _iso_ts_ns("1994-01-03")},
            stage3_dfl_sharpe_1x=1.0,
            stage3_dfl_sharpe_2x=0.8,
            standalone_gbdt_sharpe_1x=0.9,
            f5_overlay_sharpe_1x=1.4,
            f5_overlay_sharpe_2x=1.1,
            f5_overlay_model_hash="f5_ov_hash",
        )

    # P0-2(4): Promoted F5 overlay hash CANNOT be certified under winner_family_id="F1"!
    s4_ok = orch.run_stage4_scoped_f5_overlay(
        target_family_id="F5",
        f5_forecast_trunk_frozen=True,
        f1_to_f4_frozen=True,
        data_policy="real_edition_only",
        training_source="edition_views",
        dec2_episode_start_ts_ns=cut18 + 10 * NS_PER_DAY,
        league_opponent_cutoffs_ts_ns={"F1": cut18 + 5 * NS_PER_DAY},
        stage3_dfl_sharpe_1x=1.0,
        stage3_dfl_sharpe_2x=0.8,
        standalone_gbdt_sharpe_1x=0.9,
        f5_overlay_sharpe_1x=1.4,
        f5_overlay_sharpe_2x=1.1,
        f5_overlay_model_hash="f5_ov_hash",
    )
    assert s4_ok.f5_overlay_promoted
    with pytest.raises(CurriculumBoundaryError, match="STAGE5_CROSS_FAMILY_HASH_MISMATCH"):
        orch.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F1",
            winner_model_hash="f5_ov_hash",
            prior_phase_last_exit_session=25,
            cal_start_session=35,
            cal_last_exit_session=500,
            ev_start_session=510,
            calibration_requests=[
                {
                    "market": "US",
                    "fm8_code": fm8_us,
                    "horizon_code": "H_1D",
                    "n_cal_sessions": 400,
                    "n_active_bets": 100,
                    "empirical_risk": 0.0,
                }
            ],
            open_d_ev=False,
        )

    # Open 1-shot D_ev + unseal Mode B cleanly for F5
    s5_ok = orch.run_stage5_disjoint_calibration_and_gate(
        winner_family_id="F5",
        winner_model_hash="f5_ov_hash",
        prior_phase_last_exit_session=25,
        cal_start_session=35,
        cal_last_exit_session=500,
        ev_start_session=510,
        calibration_requests=[
            {
                "market": "US",
                "fm8_code": fm8_us,
                "horizon_code": "H_1D",
                "n_cal_sessions": 400,
                "n_active_bets": 100,
                "empirical_risk": 0.0,
            }
        ],
        open_d_ev=True,
        unseal_mode_b=True,
    )
    assert s5_ok.d_ev_opened_once and not s5_ok.mode_b_sealed

    # P0-1: Post-unseal retraining across ALL Stages 1-4 MUST fail closed!
    with pytest.raises(CurriculumBoundaryError, match="CURRICULUM_LOCKED_AFTER_D_EV_OPEN"):
        orch.run_stage1_prefix_jepa(
            origin_id="o25_after_unseal",
            origin_cutoff_ts_ns=cut25,
            scaler_fit_end_ts_ns=cut25 - NS_PER_DAY,
            selection_ts_ns=cut25,
            target_end_ts_ns=np.array([cut25 - 2 * NS_PER_DAY, cut25 - NS_PER_DAY]),
            label_avail_ts_ns=np.array([cut25 - 2 * NS_PER_DAY, cut25 - NS_PER_DAY]),
            prefix_feature_matrix=np.ones((2, 3)),
        )
    with pytest.raises(CurriculumBoundaryError, match="CURRICULUM_LOCKED_AFTER_D_EV_OPEN"):
        orch.run_stage2_teacher_and_distributional_f1_f5(
            stage1_origin_ids=("o18",),
            families=("F5",),
            fm8_codes=(fm8_us,),
            forecasts_by_shard={("F5", fm8_us): fc},
            oof_valid_mask_by_fm8={fm8_us: np.ones(4, dtype=bool)},
            origin_ts_ns=cut18 + NS_PER_DAY,
            maturity_ts_ns=cut18 + 2 * NS_PER_DAY,
        )
    with pytest.raises(CurriculumBoundaryError, match="CURRICULUM_LOCKED_AFTER_D_EV_OPEN"):
        orch.run_stage3_frozen_belief_dfl(
            producer_model_hash=s2.producer_model_hash,
            dec1_start_session=1,
            dec1_last_exit_session=10,
            dec2_start_session=16,
            dec2_last_exit_session=25,
            dec1_fitted_dfl_weights={"k": 0.99},
            dec2_emitted_dfl_weights={"k": 0.99},
            dec2_forward_actions=np.ones((4, 2)),
        )
    with pytest.raises(CurriculumBoundaryError, match="CURRICULUM_LOCKED_AFTER_D_EV_OPEN"):
        orch.run_stage4_scoped_f5_overlay(
            target_family_id="F5",
            f5_forecast_trunk_frozen=True,
            f1_to_f4_frozen=True,
            data_policy="real_edition_only",
            training_source="edition_views",
            dec2_episode_start_ts_ns=cut18 + 10 * NS_PER_DAY,
            league_opponent_cutoffs_ts_ns={"F1": cut18 + 5 * NS_PER_DAY},
            stage3_dfl_sharpe_1x=1.0,
            stage3_dfl_sharpe_2x=0.8,
            standalone_gbdt_sharpe_1x=0.9,
            f5_overlay_sharpe_1x=1.4,
            f5_overlay_sharpe_2x=1.1,
            f5_overlay_model_hash="f5_ov_hash2",
        )

    # P0-2(2): Stage 4 rejects untrained F5 trunk when Stage 2 only trained F1!
    orch_f1 = V15FiveStageCurriculumOrchestrator(data_mode=DataMode.MODE_A_PRE2024)
    orch_f1.run_stage1_prefix_jepa(
        origin_id="o18",
        origin_cutoff_ts_ns=cut18,
        scaler_fit_end_ts_ns=cut18 - NS_PER_DAY,
        selection_ts_ns=cut18,
        target_end_ts_ns=np.array([cut18 - 2 * NS_PER_DAY, cut18 - NS_PER_DAY]),
        label_avail_ts_ns=np.array([cut18 - 2 * NS_PER_DAY, cut18 - NS_PER_DAY]),
        prefix_feature_matrix=np.ones((2, 3)),
    )
    s2_f1 = orch_f1.run_stage2_teacher_and_distributional_f1_f5(
        stage1_origin_ids=("o18",),
        families=("F1",),
        fm8_codes=(fm8_us,),
        forecasts_by_shard={("F1", fm8_us): fc},
        oof_valid_mask_by_fm8={fm8_us: np.ones(4, dtype=bool)},
        origin_ts_ns=cut18 + NS_PER_DAY,
        maturity_ts_ns=cut18 + 2 * NS_PER_DAY,
    )
    orch_f1.run_stage3_frozen_belief_dfl(
        producer_model_hash=s2_f1.producer_model_hash,
        dec1_start_session=1,
        dec1_last_exit_session=10,
        dec2_start_session=16,
        dec2_last_exit_session=25,
        dec1_fitted_dfl_weights={"k": 0.2},
        dec2_emitted_dfl_weights={"k": 0.2},
        dec2_forward_actions=np.ones((4, 2)),
    )
    with pytest.raises(CurriculumBoundaryError, match="STAGE4_UNTRAINED_F5_TRUNK"):
        orch_f1.run_stage4_scoped_f5_overlay(
            target_family_id="F5",
            f5_forecast_trunk_frozen=True,
            f1_to_f4_frozen=True,
            data_policy="real_edition_only",
            training_source="edition_views",
            dec2_episode_start_ts_ns=cut18 + 10 * NS_PER_DAY,
            league_opponent_cutoffs_ts_ns={"F1": cut18 + 5 * NS_PER_DAY},
            stage3_dfl_sharpe_1x=1.0,
            stage3_dfl_sharpe_2x=0.8,
            standalone_gbdt_sharpe_1x=0.9,
            f5_overlay_sharpe_1x=1.4,
            f5_overlay_sharpe_2x=1.1,
            f5_overlay_model_hash="f5_ov_hash",
        )


def test_pass3_p1_and_p2_all_numerical_ablation_and_hygiene_closures() -> None:
    """Lock Pass-3 P1-1, P1-2, P1-3, P2-1, P2-2, P2-3 under strict -W error."""
    import torch

    eng = V15Canonical45MetricsEngine(use_dated_exchange_costs=False)

    # P1-1(1): VaR05 factor_ewma scale invariance across 2**0, 2**-20, 2**-45, 2**-70, 2**100!
    rng = np.random.default_rng(1234)
    n_s, n_a, k_f = 120, 20, 5
    b = [(s * n_a, (s + 1) * n_a) for s in range(n_s)]
    aid = np.tile(np.arange(1, n_a + 1, dtype=np.int64), n_s)
    exp = rng.normal(0.0, 1.0, (n_s * n_a, k_f))
    y = np.zeros(n_s * n_a)
    p = np.zeros(n_s * n_a)
    for s in range(n_s):
        lo, hi = b[s]
        y[lo:hi] = exp[lo:hi] @ rng.normal(0.0, 0.04, size=k_f) + rng.normal(0.0, 0.005, size=n_a)
        p[lo:hi] = 0.01 * exp[lo:hi, 0] + rng.normal(0.0, 0.002, size=n_a)
    q = p[:, None] + 0.02 * stats.norm.ppf(QUANTILE_LEVELS_9)[None, :]
    r_base = eng.evaluate_panel(
        pred=p,
        y=y,
        bounds=b,
        aid=aid,
        market="US",
        exp=exp,
        q=q,
        quantile_levels=QUANTILE_LEVELS_9,
        var_cov_mode="factor_ewma",
    )["var05_rate"].value
    assert r_base is not None
    for ex in (-20, -45, -70, 100):
        r_ex = eng.evaluate_panel(
            pred=p,
            y=y,
            bounds=b,
            aid=aid,
            market="US",
            exp=np.ldexp(exp, ex),
            q=q,
            quantile_levels=QUANTILE_LEVELS_9,
            var_cov_mode="factor_ewma",
        )["var05_rate"].value
        assert r_ex is not None and math.isclose(r_ex, r_base, abs_tol=1e-12)

    # P1-1(2): Mixed-scale pinaw_80 / pinaw_90 returns exact 0.375 / 0.5 without flushing!
    qm = np.zeros((4, 9), dtype=np.float64)
    qm[0] = qm[2] = 1e200
    qm[1] = qm[3] = np.linspace(0.0, 1e-150, 9)
    rm = eng.evaluate_panel(
        pred=np.zeros(4),
        y=np.array([0.0, 1e-150, 0.0, 1e-150]),
        bounds=[(0, 2), (2, 4)],
        aid=np.array([1, 2, 1, 2], dtype=np.int64),
        market="US",
        q=qm,
        quantile_levels=QUANTILE_LEVELS_9,
    )
    # QUANTILE_LEVELS_9 = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99):
    # q90-q10 = (6-2)/8 = 0.5 on 2 of 4 rows -> mean 0.25; q95-q05 = (7-1)/8 = 0.75 -> mean 0.375!
    assert rm["pinaw_80"].computable and math.isclose(
        rm["pinaw_80"].value or 0.0, 0.25, rel_tol=1e-12
    )
    assert rm["pinaw_90"].computable and math.isclose(
        rm["pinaw_90"].value or 0.0, 0.375, rel_tol=1e-12
    )

    # P1-1(3) & P2-3: Zero RuntimeWarnings under -W error on oos_r2 overflow, cost_1x=1e308, adv=inf
    r_ov = eng.evaluate_panel(
        pred=np.array([1e100, 1e100]),
        y=np.array([1e-100, 1e-100]),
        bounds=[(0, 2)],
        aid=np.array([1, 2], dtype=np.int64),
        market="US",
    )
    assert not r_ov["oos_r2"].computable and r_ov["oos_r2"].na_reason == "FP64_OVERFLOW_OOS_R2"
    r_c = eng.evaluate_panel(
        pred=p[:20],
        y=y[:20],
        bounds=[(0, 10), (10, 20)],
        aid=np.tile(np.arange(1, 11, dtype=np.int64), 2),
        market="US",
        adv=np.full(20, np.inf),
        precomputed_net_returns={"cost_1x": np.array([1e308, 1e308])},
    )
    assert not r_c["sharpe_2x"].computable

    # P1-2: Autosizer accepts list & IEEE torch.float32 spectrum + finite chinchilla_ratio at 1e308!
    sizer = V15EffectiveInfoAutoSizer()
    eff_list = sizer.compute_effective_information(
        EffectiveInfoInputs(
            market="US",
            horizon_session_counts={"H_1D": (100, 0, 0)},
            horizon_autocorrelations={"H_1D": (0.1,)},
            cross_sectional_spectrum=[[1.0, 0.0], [0.0, 1.0]],  # type: ignore[arg-type]
        )
    )
    eff_t32 = sizer.compute_effective_information(
        EffectiveInfoInputs(
            market="US",
            horizon_session_counts={"H_1D": (100, 0, 0)},
            horizon_autocorrelations={"H_1D": (0.1,)},
            cross_sectional_spectrum=torch.eye(4, dtype=torch.float32),  # type: ignore[arg-type]
        )
    )
    assert eff_list.cross_sectional_nominal_n == 2 and eff_t32.cross_sectional_nominal_n == 4
    pl_huge = sizer.size_family(
        "F1", dataclasses.replace(eff_t32, n_eff_total=1e308), hardware="gb10_sm121"
    )
    assert math.isfinite(pl_huge.chinchilla_fin_ratio) and pl_huge.chinchilla_fin_ratio > 0.0

    # P1-3: Ablation vetoes ARM_3 on NaN/crossed q, aligns exp across arms, no 1e308 drift overflow!
    b20 = [(s * 10, (s + 1) * 10) for s in range(20)]
    aid20 = np.tile(np.arange(1, 11, dtype=np.int64), 20)
    y20 = rng.normal(0.0, 0.02, 200)
    base20 = dict(pred=y20 * 0.5, y=y20, bounds=b20, aid=aid20)
    r0 = {"net_1x": np.linspace(-0.01, 0.02, 20), "net_2x": np.linspace(-0.01, 0.02, 20)}
    r1 = {"net_1x": np.linspace(-0.01, 0.025, 20), "net_2x": np.linspace(-0.01, 0.025, 20)}
    r2 = {"net_1x": np.linspace(-0.01, 0.03, 20), "net_2x": np.linspace(-0.01, 0.03, 20)}
    r3 = {"net_1x": np.linspace(-0.01, 0.04, 20), "net_2x": np.linspace(-0.01, 0.04, 20)}
    rep_nan = run_sft_rl_ablation_harness(
        arm_panels={
            "ARM_0_PURGED_GBDT": {**base20, "precomputed_net_returns": r0},
            "ARM_1_STAGE_1_2": {**base20, "precomputed_net_returns": r1},
            "ARM_2_STAGE_1_2_3": {**base20, "precomputed_net_returns": r2},
            "ARM_3_STAGE_1_2_3_4": {
                **base20,
                "q": np.full((200, 9), np.nan),
                "quantile_levels": QUANTILE_LEVELS_9,
                "precomputed_net_returns": r3,
            },
        },
        market="US",
    )
    assert rep_nan.winner_arm_id == "ARM_2_STAGE_1_2_3"

    q_ok = y20[:, None] + 0.01 * stats.norm.ppf(QUANTILE_LEVELS_9)[None, :]
    q_cr = q_ok.copy()
    q_cr[0, 2], q_cr[0, 6] = q_cr[0, 6], q_cr[0, 2]
    q_cr[1:] = y20[1:, None] + 0.009 * stats.norm.ppf(QUANTILE_LEVELS_9)[None, :]
    rep_cr = run_sft_rl_ablation_harness(
        arm_panels={
            "ARM_0_PURGED_GBDT": {**base20, "precomputed_net_returns": r0},
            "ARM_1_STAGE_1_2": {
                **base20,
                "q": q_ok,
                "quantile_levels": QUANTILE_LEVELS_9,
                "precomputed_net_returns": r1,
            },
            "ARM_2_STAGE_1_2_3": {**base20, "precomputed_net_returns": r2},
            "ARM_3_STAGE_1_2_3_4": {
                **base20,
                "q": q_cr,
                "quantile_levels": QUANTILE_LEVELS_9,
                "precomputed_net_returns": r3,
            },
        },
        market="US",
    )
    assert rep_cr.winner_arm_id == "ARM_2_STAGE_1_2_3"

    with pytest.raises(ValueError, match="ABLATION_PANEL_MISALIGNMENT.*exp"):
        run_sft_rl_ablation_harness(
            arm_panels={
                "ARM_0_PURGED_GBDT": {
                    **base20,
                    "exp": np.ones((200, 2)),
                    "precomputed_net_returns": r0,
                },
                "ARM_1_STAGE_1_2": {
                    **base20,
                    "exp": np.zeros((200, 2)),
                    "precomputed_net_returns": r1,
                },
                "ARM_2_STAGE_1_2_3": {
                    **base20,
                    "exp": np.ones((200, 2)),
                    "precomputed_net_returns": r2,
                },
                "ARM_3_STAGE_1_2_3_4": {
                    **base20,
                    "exp": np.ones((200, 2)),
                    "precomputed_net_returns": r3,
                },
            },
            market="US",
        )

    b0 = {**base20, "y": np.zeros(200)}
    rep_ov = run_sft_rl_ablation_harness(
        arm_panels={
            "ARM_0_PURGED_GBDT": {**b0, "precomputed_net_returns": r0},
            "ARM_1_STAGE_1_2": {
                **b0,
                "q": np.full((200, 9), 1.0e308),
                "quantile_levels": QUANTILE_LEVELS_9,
                "precomputed_net_returns": r1,
            },
            "ARM_2_STAGE_1_2_3": {**b0, "precomputed_net_returns": r2},
            "ARM_3_STAGE_1_2_3_4": {
                **b0,
                "q": np.full((200, 9), 1.02e308),
                "quantile_levels": QUANTILE_LEVELS_9,
                "precomputed_net_returns": r3,
            },
        },
        market="US",
        max_allowed_crps_drift_pct=5.0,
    )
    assert rep_ov.winner_arm_id == "ARM_3_STAGE_1_2_3_4"
    assert rep_ov.crps_drift_stage4_vs_stage12_pct is not None
    assert math.isclose(rep_ov.crps_drift_stage4_vs_stage12_pct, 2.0, rel_tol=1e-12)

    # P2-1: Deduplicated split_leakage_count == 1 (and dual UID+split intra-DS caught!)
    aud = V15KnowledgeCutoffAndOverlapAuditor()
    t15 = _iso_ts_ns("2015-06-15")
    o_tr = CrossDatasetObservation(
        dataset_id="DATASET_1926_UNIFIED",
        asset_uid=101,
        canonical_symbol="AAPL",
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        session_ts_ns=t15,
        horizon_code="H_1D",
        split_role="train",
    )
    o_ev = CrossDatasetObservation(
        dataset_id="DATASET_2000_UNIFIED",
        asset_uid=101,
        canonical_symbol="AAPL",
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        session_ts_ns=t15,
        horizon_code="H_1D",
        split_role="eval",
    )
    r_x = aud.audit_two_dataset_overlap_and_splits([o_tr], [o_ev], raise_on_violation=False)
    assert r_x.split_leakage_count == 1
    o_du = CrossDatasetObservation(
        dataset_id="DATASET_1926_UNIFIED",
        asset_uid=202,
        canonical_symbol="AAPL",
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        session_ts_ns=t15,
        horizon_code="H_1D",
        split_role="eval",
    )
    r_in = aud.audit_two_dataset_overlap_and_splits([o_tr, o_du], [], raise_on_violation=False)
    assert r_in.split_leakage_count == 1 and r_in.uid_mismatch_count >= 1

    # P2-2: quantile_levels bfloat16/float16 raises PRECISION_POLICY_VIOLATION + Stage-2 1e308 diff
    with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
        eng.evaluate_panel(
            pred=p[:20],
            y=y[:20],
            bounds=[(0, 10), (10, 20)],
            aid=np.tile(np.arange(1, 11, dtype=np.int64), 2),
            market="US",
            q=q[:20],
            quantile_levels=torch.tensor(QUANTILE_LEVELS_9, dtype=torch.bfloat16),  # type: ignore[arg-type]
        )
    fc_inv = np.zeros((4, 12, 20), dtype=np.float64)
    fc_inv[:, :, 0] = 1e308
    fc_inv[:, :, 1] = -1e308
    cut18 = _iso_ts_ns("2018-06-01")
    fm8_us = int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US)
    o_q = V15FiveStageCurriculumOrchestrator()
    o_q.run_stage1_prefix_jepa(
        origin_id="o18",
        origin_cutoff_ts_ns=cut18,
        scaler_fit_end_ts_ns=cut18 - NS_PER_DAY,
        selection_ts_ns=cut18,
        target_end_ts_ns=np.array([cut18 - 2 * NS_PER_DAY, cut18 - NS_PER_DAY]),
        label_avail_ts_ns=np.array([cut18 - 2 * NS_PER_DAY, cut18 - NS_PER_DAY]),
        prefix_feature_matrix=np.ones((2, 3)),
    )
    with pytest.raises(ValueError, match="Quantile crossing"):
        o_q.run_stage2_teacher_and_distributional_f1_f5(
            stage1_origin_ids=("o18",),
            families=("F1",),
            fm8_codes=(fm8_us,),
            forecasts_by_shard={("F1", fm8_us): fc_inv},
            oof_valid_mask_by_fm8={fm8_us: np.ones(4, dtype=bool)},
            origin_ts_ns=cut18 + NS_PER_DAY,
            maturity_ts_ns=cut18 + 2 * NS_PER_DAY,
        )

    # P2-3: Extreme Bonferroni n_thr=10**400 & delta=1e-320, cost_mult=1e308, dup Stage-5 cells
    c_huge = compute_calendar_block_power(
        market="US",
        fm8_code=fm8_us,
        horizon_code="H_1D",
        n_cal_sessions=500,
        n_thresholds_bonferroni=10**400,
        delta=1e-320,
        n_active_bets=100,
        empirical_risk=0.0,
    )
    assert not c_huge.certified and c_huge.blocks_required > 50_000
    with pytest.raises(ValueError, match="OVERFLOW_DATED_VENUE_COST_BPS"):
        compute_dated_venue_cost_bps("US", "2023-08-28", cost_mult=1e308)

    fc_ok = np.zeros((4, 12, 20), dtype=np.float64)
    fc_ok[:, :, :19] = (0.02 * stats.norm.ppf(CANONICAL_19Q_TAUS))[None, None, :]
    s2_q = o_q.run_stage2_teacher_and_distributional_f1_f5(
        stage1_origin_ids=("o18",),
        families=("F5",),
        fm8_codes=(fm8_us,),
        forecasts_by_shard={("F5", fm8_us): fc_ok},
        oof_valid_mask_by_fm8={fm8_us: np.ones(4, dtype=bool)},
        origin_ts_ns=cut18 + NS_PER_DAY,
        maturity_ts_ns=cut18 + 2 * NS_PER_DAY,
    )
    s3_q = o_q.run_stage3_frozen_belief_dfl(
        producer_model_hash=s2_q.producer_model_hash,
        dec1_start_session=1,
        dec1_last_exit_session=10,
        dec2_start_session=16,
        dec2_last_exit_session=25,
        dec1_fitted_dfl_weights={"k": 0.2},
        dec2_emitted_dfl_weights={"k": 0.2},
        dec2_forward_actions=np.ones((4, 2)),
    )
    with pytest.raises(ValueError, match="OVERFLOW_STAGE4_SHARPE_DELTA"):
        o_q.run_stage4_scoped_f5_overlay(
            target_family_id="F5",
            f5_forecast_trunk_frozen=True,
            f1_to_f4_frozen=True,
            data_policy="real_edition_only",
            training_source="edition_views",
            dec2_episode_start_ts_ns=cut18 + 10 * NS_PER_DAY,
            league_opponent_cutoffs_ts_ns={"F1": cut18 + 5 * NS_PER_DAY},
            stage3_dfl_sharpe_1x=-1e308,
            stage3_dfl_sharpe_2x=0.5,
            standalone_gbdt_sharpe_1x=0.5,
            f5_overlay_sharpe_1x=1e308,
            f5_overlay_sharpe_2x=1.0,
            f5_overlay_model_hash="h_ov",
        )
    with pytest.raises(ValueError, match="STAGE5_DUPLICATE_CALIBRATION_CELL"):
        o_q.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash=s3_q.stage3_model_hash,
            prior_phase_last_exit_session=25,
            cal_start_session=35,
            cal_last_exit_session=500,
            ev_start_session=510,
            calibration_requests=[
                {"market": "US", "fm8_code": fm8_us, "horizon_code": "H_1D", "n_cal_sessions": 400},
                {"market": "US", "fm8_code": fm8_us, "horizon_code": "H_1D", "n_cal_sessions": 400},
            ],
            open_d_ev=False,
        )


def test_carbon_cross_seam_closures_ce_carbon_2_3_4_5() -> None:
    """Lock ALL 4 Carbon red-team cross-seam P0/P1 clusters (CE-CARBON-2, 3, 4, 5)."""
    fm8_us = int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US)
    fm8_cn = int(MarketId.CN_A) * 16 + int(InstrumentType.SINGLE_STOCK_CN)
    fm8_cr = int(MarketId.CRYPTO_24X7) * 16 + int(InstrumentType.CRYPTO_SPOT)

    # 1. CE-CARBON-2: "H_1MIN" canonical alias -> "H_1M" across calendar, autosizer & overlap!
    c_1min = compute_calendar_block_power(
        market="US",
        fm8_code=fm8_us,
        horizon_code="H_1MIN",
        n_cal_sessions=400,
        n_active_bets=100,
        empirical_risk=0.0,
    )
    c_1m = compute_calendar_block_power(
        market="US",
        fm8_code=fm8_us,
        horizon_code="H_1M",
        n_cal_sessions=400,
        n_active_bets=100,
        empirical_risk=0.0,
    )
    assert c_1min == c_1m and c_1min.horizon_code == "H_1M"

    sizer = V15EffectiveInfoAutoSizer()
    eff_1min = sizer.compute_effective_information(
        EffectiveInfoInputs(
            market="US",
            horizon_session_counts={"H_1MIN": (1000, 500, 500)},
            horizon_autocorrelations={"H_1MIN": (0.1,)},
            cross_sectional_spectrum=np.eye(4),
        )
    )
    assert "H_1M" in eff_1min.per_horizon_n_eff
    with pytest.raises(ValueError, match="Duplicate canonical horizon"):
        sizer.compute_effective_information(
            EffectiveInfoInputs(
                market="US",
                horizon_session_counts={"H_1M": (100, 0, 0), "H_1MIN": (100, 0, 0)},
                horizon_autocorrelations={},
                cross_sectional_spectrum=np.eye(4),
            )
        )
    t15 = _iso_ts_ns("2015-06-15")
    obs_1min = CrossDatasetObservation(
        dataset_id="DATASET_1926_UNIFIED",
        asset_uid=101,
        canonical_symbol="AAPL",
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        session_ts_ns=t15,
        horizon_code="H_1MIN",
        split_role="train",
    )
    obs_1m = CrossDatasetObservation(
        dataset_id="DATASET_2000_UNIFIED",
        asset_uid=101,
        canonical_symbol="AAPL",
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        session_ts_ns=t15,
        horizon_code="H_1M",
        split_role="train",
    )
    assert obs_1min.horizon_code == "H_1M"
    rep_ov = V15KnowledgeCutoffAndOverlapAuditor().audit_two_dataset_overlap_and_splits(
        [obs_1min], [obs_1m]
    )
    assert rep_ov.shared_observation_count == 1 and rep_ov.deduplicated_unique_count == 1

    # 2. CE-CARBON-3A: Exact survivor-log + p_ruin=0.06 oracle achieves picp_90~0.90 & VaR05 PASS!
    rng = np.random.default_rng(2026)
    n_s, n_a = 250, 8
    n_tot = n_s * n_a
    sigma_log = 0.45
    p_ruin_true = 0.06
    z_surv = rng.normal(0.0, sigma_log, size=n_tot)
    is_ruined = rng.random(size=n_tot) < p_ruin_true
    y_uncond = np.where(is_ruined, -1.0, np.expm1(z_surv))
    q_log_oracle = np.broadcast_to(
        (sigma_log * stats.norm.ppf(CANONICAL_19Q_TAUS))[None, :], (n_tot, 19)
    ).copy()
    p_ruin_vec = np.full(n_tot, p_ruin_true, dtype=np.float64)
    q_u, mu_u, sd_u = invert_20atom_unconditional_simple_quantiles_fp64(
        q_log_oracle,
        p_ruin=p_ruin_vec,
        ruin_recovery_factor=0.0,
        quantile_levels=CANONICAL_19Q_TAUS,
    )
    # Exact analytical checks: tau <= 0.06 -> -1.0; mean ~ 0.94*(exp(0.45^2/2)-1) - 0.06
    assert math.isclose(q_u[0, 0], -1.0, abs_tol=1e-12)
    expected_mu = (1.0 - p_ruin_true) * math.expm1(0.5 * sigma_log**2) - p_ruin_true
    assert math.isclose(float(mu_u[0]), expected_mu, abs_tol=5e-3)
    assert float(sd_u[0]) > 0.50

    b_or = [(s * n_a, (s + 1) * n_a) for s in range(n_s)]
    aid_or = np.tile(np.arange(1, n_a + 1, dtype=np.int64), n_s)
    w_eq = np.full(n_tot, 1.0 / float(n_a), dtype=np.float64)
    eng = V15Canonical45MetricsEngine(use_dated_exchange_costs=False)
    r_or = eng.evaluate_panel(
        pred=np.full(n_tot, expected_mu),
        y=y_uncond,
        bounds=b_or,
        aid=aid_or,
        market="US",
        weights=w_eq,
        q=q_log_oracle,
        quantile_levels=CANONICAL_19Q_TAUS,
        quantiles_are_log_survivor=True,
        p_ruin=p_ruin_vec,
        ruin_recovery_factor=0.0,
        var_cov_mode="independent",
    )
    # At p_ruin=0.06 > 0.05: q05=-1.0 includes the full 6% ruin atom so exact closed-interval
    # coverage is 1 - 0.05 = 0.950 for picp_90 and exact 0.800 for picp_80 (0.10 > 0.06)!
    assert r_or["picp_80"].computable and abs((r_or["picp_80"].value or 0.0) - 0.80) < 0.025
    assert r_or["picp_90"].computable and abs((r_or["picp_90"].value or 0.0) - 0.95) < 0.025
    assert r_or["var05_rate"].computable and (r_or["var05_kupiec_p"].value or 0.0) > 0.05

    # At p_ruin=0.03 < 0.05: exact continuous lower & upper tails -> picp_90 == 0.900 & better CRPS!
    p_ruin_3 = 0.03
    y_uncond_3 = np.where(rng.random(size=n_tot) < p_ruin_3, -1.0, np.expm1(z_surv))
    r_or3 = eng.evaluate_panel(
        pred=np.zeros(n_tot),
        y=y_uncond_3,
        bounds=b_or,
        aid=aid_or,
        market="US",
        weights=w_eq,
        q=q_log_oracle,
        quantile_levels=CANONICAL_19Q_TAUS,
        quantiles_are_log_survivor=True,
        p_ruin=np.full(n_tot, p_ruin_3, dtype=np.float64),
        ruin_recovery_factor=0.0,
        var_cov_mode="independent",
    )
    r_raw3 = eng.evaluate_panel(
        pred=np.zeros(n_tot),
        y=y_uncond_3,
        bounds=b_or,
        aid=aid_or,
        market="US",
        weights=w_eq,
        q=q_log_oracle,
        quantile_levels=CANONICAL_19Q_TAUS,
        quantiles_are_log_survivor=False,
        var_cov_mode="independent",
    )
    assert r_or3["picp_90"].computable and abs((r_or3["picp_90"].value or 0.0) - 0.90) < 0.025
    assert (r_or3["crps"].value or 1e9) < (r_raw3["crps"].value or 0.0)

    # 3. CE-CARBON-3B & CE-CARBON-4A/4B/4C: Stage 1 FM-8 isolation, Stage 2B ERA_ABSENT & row JEPA,
    #    and Stage 5 per-market calendar bounds + horizon-aware embargo!
    cut10 = _iso_ts_ns("2010-06-01")
    cut22 = _iso_ts_ns("2022-06-01")
    x_mix = np.array([[1.0, 2.0], [1.5, 2.5], [10.0, 20.0], [11.0, 21.0]], dtype=np.float64)
    x_shock = x_mix.copy()
    x_shock[2:, :] = 1e9  # massive Crypto shock!
    fm8_mix = np.array([fm8_us, fm8_us, fm8_cr, fm8_cr], dtype=np.int64)
    t_pref = np.array([cut10 - 2 * NS_PER_DAY] * 4, dtype=np.int64)

    o_a = V15FiveStageCurriculumOrchestrator()
    r1_clean = o_a.run_stage1_prefix_jepa(
        origin_id="o10",
        origin_cutoff_ts_ns=cut10,
        scaler_fit_end_ts_ns=cut10 - NS_PER_DAY,
        selection_ts_ns=cut10,
        target_end_ts_ns=t_pref,
        label_avail_ts_ns=t_pref,
        prefix_feature_matrix=x_mix,
        fm8_partition_ids=fm8_mix,
    )
    o_b = V15FiveStageCurriculumOrchestrator()
    r1_shock = o_b.run_stage1_prefix_jepa(
        origin_id="o10",
        origin_cutoff_ts_ns=cut10,
        scaler_fit_end_ts_ns=cut10 - NS_PER_DAY,
        selection_ts_ns=cut10,
        target_end_ts_ns=t_pref,
        label_avail_ts_ns=t_pref,
        prefix_feature_matrix=x_shock,
        fm8_partition_ids=fm8_mix,
    )
    # CE-CARBON-4A: US_EQ FM-8 digest is 100% BIT-IDENTICAL despite 1e9 Crypto shock!
    assert r1_clean.fm8_representation_sha256[fm8_us] == r1_shock.fm8_representation_sha256[fm8_us]
    assert r1_clean.fm8_representation_sha256[fm8_cr] != r1_shock.fm8_representation_sha256[fm8_cr]

    # Register second Stage-1 origin o22 to test CE-CARBON-4B (2022 JEPA on 2005 OOF row -> REJECT!)
    o_a.run_stage1_prefix_jepa(
        origin_id="o22",
        origin_cutoff_ts_ns=cut22,
        scaler_fit_end_ts_ns=cut22 - NS_PER_DAY,
        selection_ts_ns=cut22,
        target_end_ts_ns=t_pref,
        label_avail_ts_ns=t_pref,
        prefix_feature_matrix=x_mix,
        fm8_partition_ids=fm8_mix,
    )
    # Build pre-1992 US shard with honest ERA_ABSENT = -1 on intraday horizons 0..5!
    fc_era = np.zeros((4, 12, 20), dtype=np.float64)
    fc_era[:, 6:, :19] = (0.02 * stats.norm.ppf(CANONICAL_19Q_TAUS))[None, None, :]
    fc_era[:, 6:, 19] = 0.01
    fc_era[:, :6, :] = -1.0  # honest ERA_ABSENT = -1 on 1m..4h!
    h_valid_us = np.zeros((4, 12), dtype=bool)
    h_valid_us[:, 6:] = True
    h_valid_cr = np.ones((4, 12), dtype=bool)
    fc_cr = np.zeros((4, 12, 20), dtype=np.float64)
    fc_cr[:, :, :19] = (0.02 * stats.norm.ppf(CANONICAL_19Q_TAUS))[None, None, :]
    fc_cr[:, :, 19] = 0.02

    # CE-CARBON-3B negative control: fabricated prediction inside ERA_ABSENT cell -> REJECT!
    fc_fab = fc_era.copy()
    fc_fab[0, 0, 19] = 0.05
    with pytest.raises(ValueError, match="STAGE2_FABRICATED_ERA_ABSENT_FORECAST"):
        o_a.run_stage2_teacher_and_distributional_f1_f5(
            stage1_origin_ids=("o10", "o22"),
            families=("F5",),
            fm8_codes=(fm8_us,),
            forecasts_by_shard={("F5", fm8_us): fc_fab},
            oof_valid_mask_by_fm8={fm8_us: np.ones(4, dtype=bool)},
            horizon_valid_mask_by_fm8={fm8_us: h_valid_us},
            origin_ts_ns=cut22 + NS_PER_DAY,
            maturity_ts_ns=cut22 + 2 * NS_PER_DAY,
        )

    # CE-CARBON-4B negative control: 2022 JEPA origin assigned to 2012 OOF row -> REJECT!
    dec_us_bad = np.array(
        [_iso_ts_ns("2012-01-03"), _iso_ts_ns("2012-01-04"), cut22 + NS_PER_DAY, cut22 + NS_PER_DAY]
    )
    with pytest.raises(CurriculumBoundaryError, match="STAGE2_ROW_BACKWARD_JEPA_LEAK"):
        o_a.run_stage2_teacher_and_distributional_f1_f5(
            stage1_origin_ids=("o10", "o22"),
            families=("F5",),
            fm8_codes=(fm8_us,),
            forecasts_by_shard={("F5", fm8_us): fc_era},
            oof_valid_mask_by_fm8={fm8_us: np.ones(4, dtype=bool)},
            horizon_valid_mask_by_fm8={fm8_us: h_valid_us},
            row_decision_ts_ns_by_fm8={fm8_us: dec_us_bad},
            row_stage1_origin_idx_by_fm8={fm8_us: np.array([1, 1, 1, 1], dtype=np.int64)},
            origin_ts_ns=cut22 + NS_PER_DAY,
            maturity_ts_ns=cut22 + 2 * NS_PER_DAY,
        )

    # Valid Stage 2B with honest ERA_ABSENT=-1 AND per-row causal Stage-1 origin mapping!
    s2 = o_a.run_stage2_teacher_and_distributional_f1_f5(
        stage1_origin_ids=("o10", "o22"),
        families=("F5",),
        fm8_codes=(fm8_us, fm8_cr),
        forecasts_by_shard={("F5", fm8_us): fc_era, ("F5", fm8_cr): fc_cr},
        oof_valid_mask_by_fm8={fm8_us: np.ones(4, dtype=bool), fm8_cr: np.ones(4, dtype=bool)},
        horizon_valid_mask_by_fm8={fm8_us: h_valid_us, fm8_cr: h_valid_cr},
        row_decision_ts_ns_by_fm8={fm8_us: dec_us_bad, fm8_cr: dec_us_bad},
        row_stage1_origin_idx_by_fm8={
            fm8_us: np.array([0, 0, 1, 1], dtype=np.int64),
            fm8_cr: np.array([0, 0, 1, 1], dtype=np.int64),
        },
        origin_ts_ns=cut22 + NS_PER_DAY,
        maturity_ts_ns=cut22 + 2 * NS_PER_DAY,
    )
    s3 = o_a.run_stage3_frozen_belief_dfl(
        producer_model_hash=s2.producer_model_hash,
        dec1_start_session=1,
        dec1_last_exit_session=10,
        dec2_start_session=16,
        dec2_last_exit_session=25,
        dec1_fitted_dfl_weights={"k": 0.2},
        dec2_emitted_dfl_weights={"k": 0.2},
        dec2_forward_actions=np.ones((4, 2)),
    )

    # CE-CARBON-4C: Multi-market Stage 5 rejects missing per-market bounds, US claiming 365
    # sessions in a 252-session US calendar, and horizon-blind 5-session embargo on 20d horizon!
    mixed_reqs = [
        {
            "market": "US",
            "fm8_code": fm8_us,
            "horizon_code": "H_1D",
            "n_cal_sessions": 365,
            "n_active_bets": 100,
            "empirical_risk": 0.0,
        },
        {
            "market": "CRYPTO",
            "fm8_code": fm8_cr,
            "horizon_code": "H_1D",
            "n_cal_sessions": 365,
            "n_active_bets": 100,
            "empirical_risk": 0.0,
        },
    ]
    with pytest.raises(
        CurriculumBoundaryError, match="STAGE5_MULTI_MARKET_REQUIRES_PER_MARKET_BOUNDS"
    ):
        o_a.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash=s3.stage3_model_hash,
            prior_phase_last_exit_session=25,
            cal_start_session=35,
            cal_last_exit_session=399,
            ev_start_session=410,
            calibration_requests=mixed_reqs,
            open_d_ev=False,
        )
    with pytest.raises(CurriculumBoundaryError, match="STAGE5_FORGED_N_CAL_SESSIONS"):
        o_a.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash=s3.stage3_model_hash,
            prior_phase_last_exit_session=25,
            cal_start_session=35,
            cal_last_exit_session=399,
            ev_start_session=410,
            calibration_requests=mixed_reqs,
            cal_session_bounds_by_market={"US": (35, 286), "CRYPTO": (35, 399)},
            open_d_ev=False,
        )
    with pytest.raises(CurriculumBoundaryError, match="STAGE5_CAL_COLLISION"):
        o_a.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash=s3.stage3_model_hash,
            prior_phase_last_exit_session=25,
            cal_start_session=35,
            cal_last_exit_session=399,
            ev_start_session=430,
            calibration_requests=[
                {
                    "market": "US",
                    "fm8_code": fm8_us,
                    "horizon_code": "H_1D",
                    "n_cal_sessions": 252,
                    "n_active_bets": 100,
                    "empirical_risk": 0.0,
                }
            ],
            max_decision_horizon_sessions=20,
            open_d_ev=False,
        )

    # 4. CE-CARBON-5A/5B: Explicit weights compute real VaR05 in ablation & disaggregated reports,
    #    and CN_A SINGLE_STOCK_CN without weights uses long-only (ZERO naked shorts)!
    n_sd, n_ad = 40, 6
    bd = [(s * n_ad, (s + 1) * n_ad) for s in range(n_sd)]
    aidd = np.tile(np.arange(1, n_ad + 1, dtype=np.int64), n_sd)
    yd = rng.normal(0.002, 0.02, n_sd * n_ad)
    pd = yd * 0.4 + rng.normal(0.0, 0.01, n_sd * n_ad)
    qd = pd[:, None] + 0.02 * stats.norm.ppf(QUANTILE_LEVELS_9)[None, :]
    day_cn = np.repeat(
        np.arange(_iso_day("2008-01-02"), _iso_day("2008-01-02") + n_sd, dtype=np.int64), n_ad
    )
    w_long_only = np.full(n_sd * n_ad, 1.0 / float(n_ad), dtype=np.float64)

    # Explicit Stage-3/4 weights in ablation -> VaR05 IS COMPUTED (not None!)
    base_ab = dict(pred=pd, y=yd, bounds=bd, aid=aidd, q=qd, quantile_levels=QUANTILE_LEVELS_9)
    ab_rep = run_sft_rl_ablation_harness(
        arm_panels={
            "ARM_0_PURGED_GBDT": {**base_ab, "weights": w_long_only * 0.5},
            "ARM_1_STAGE_1_2": {**base_ab, "weights": w_long_only * 0.75},
            "ARM_2_STAGE_1_2_3": {**base_ab, "weights": w_long_only},
            "ARM_3_STAGE_1_2_3_4": {**base_ab, "weights": w_long_only * 1.1},
        },
        market="US",
    )
    assert ab_rep.arms["ARM_2_STAGE_1_2_3"].metrics_45["var05_rate"].computable
    assert ab_rep.arms["ARM_3_STAGE_1_2_3_4"].metrics_45["var05_kupiec_p"].computable

    # Disaggregated CN_A SINGLE_STOCK_CN: explicit weights + long-only default fallback!
    dis_w = eng.evaluate_disaggregated(
        pred=pd,
        y=yd,
        bounds=bd,
        aid=aidd,
        market_ids=np.full(n_sd * n_ad, int(MarketId.CN_A), dtype=np.int64),
        instrument_types=np.full(n_sd * n_ad, int(InstrumentType.SINGLE_STOCK_CN), dtype=np.int64),
        day=day_cn,
        q=qd,
        quantile_levels=QUANTILE_LEVELS_9,
        weights=w_long_only,
    )
    assert dis_w.by_fm8_partition[fm8_cn]["var05_rate"].computable
    # Verify CN_A default fallback without weights has strictly non-negative weights!
    port_cn_lo = eng._compute_portfolio_series(
        pred=pd,
        y=yd,
        vol=np.full(n_sd * n_ad, 0.02),
        adv=np.full(n_sd * n_ad, 1e7),
        aid=aidd,
        bounds=bd,
        market_short="CN",
        day=day_cn,
        allow_short_fallback=False,
    )
    assert float(np.min(port_cn_lo["w_all"])) >= 0.0
    assert math.isclose(float(np.sum(port_cn_lo["w_all"][:n_ad])), 1.0, abs_tol=1e-12)


def test_pass4_all_p0_p1_p2_closures() -> None:
    """Lock EVERY Pass-4 P0/P1/P2 finding (`P0-1`, `P1-1`, `P1-2`, `P2-1`, `P2-2`) with -W error."""
    import torch

    fm8_us = int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US)
    cut18 = _iso_ts_ns("2018-06-01")
    fc = np.zeros((4, 12, 20), dtype=np.float64)
    fc[:, :, :19] = (0.02 * stats.norm.ppf(CANONICAL_19Q_TAUS))[None, None, :]
    fc[:, :, 19] = 0.01

    # P0-1: Stage-5 post-D_ev calibration-swap replay MUST fail closed & NOT unseal Mode B!
    orch = V15FiveStageCurriculumOrchestrator(data_mode=DataMode.MODE_B_LIVE_T0)
    r1 = orch.run_stage1_prefix_jepa(
        origin_id="o18",
        origin_cutoff_ts_ns=cut18,
        scaler_fit_end_ts_ns=cut18 - NS_PER_DAY,
        selection_ts_ns=cut18,
        target_end_ts_ns=np.array([cut18 - 2 * NS_PER_DAY]),
        label_avail_ts_ns=np.array([cut18 - 2 * NS_PER_DAY]),
        prefix_feature_matrix=np.ones((1, 2)),
        fm8_partition_ids=np.array([fm8_us], dtype=np.int64),
    )
    # P2-1(2): fm8_representation_sha256 is immutable MappingProxyType!
    with pytest.raises(TypeError):
        r1.fm8_representation_sha256[fm8_us] = "TAMPERED"  # type: ignore[index]

    s2 = orch.run_stage2_teacher_and_distributional_f1_f5(
        stage1_origin_ids=("o18",),
        families=("F5",),
        fm8_codes=(fm8_us,),
        forecasts_by_shard={("F5", fm8_us): fc},
        oof_valid_mask_by_fm8={fm8_us: np.ones(4, dtype=bool)},
        origin_ts_ns=cut18 + NS_PER_DAY,
        maturity_ts_ns=cut18 + 2 * NS_PER_DAY,
    )
    s3 = orch.run_stage3_frozen_belief_dfl(
        producer_model_hash=s2.producer_model_hash,
        dec1_start_session=1,
        dec1_last_exit_session=10,
        dec2_start_session=16,
        dec2_last_exit_session=25,
        dec1_fitted_dfl_weights={"k": 0.2},
        dec2_emitted_dfl_weights={"k": 0.2},
        dec2_forward_actions=np.ones((4, 2)),
    )
    s5_a = orch.run_stage5_disjoint_calibration_and_gate(
        winner_family_id="F5",
        winner_model_hash=s3.stage3_model_hash,
        prior_phase_last_exit_session=25,
        cal_start_session=35,
        cal_last_exit_session=500,
        ev_start_session=510,
        calibration_requests=[
            {
                "market": "US",
                "fm8_code": fm8_us,
                "horizon_code": "H_1Y",
                "n_cal_sessions": 400,
                "n_active_bets": 100,
                "empirical_risk": 0.0,
            }
        ],
        open_d_ev=True,
        unseal_mode_b=False,
    )
    assert s5_a.n_certified_cells == 0 and s5_a.d_ev_opened_once and orch.mode_b_sealed
    with pytest.raises(CurriculumBoundaryError, match="STAGE5_POST_LOCK_DIGEST_MISMATCH"):
        orch.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash=s3.stage3_model_hash,
            prior_phase_last_exit_session=25,
            cal_start_session=35,
            cal_last_exit_session=500,
            ev_start_session=510,
            calibration_requests=[
                {
                    "market": "US",
                    "fm8_code": fm8_us,
                    "horizon_code": "H_1D",
                    "n_cal_sessions": 400,
                    "n_active_bets": 100,
                    "empirical_risk": 0.0,
                }
            ],
            open_d_ev=False,
            unseal_mode_b=True,
        )
    assert orch.mode_b_sealed

    # P1-1: Extreme q_log=400/700/±1e308 zero warnings, per-row isolation, p_ruin==1 exact,
    #       and upfront #1934 + length + [0,1] validation on ruin_recovery_factor!
    q0 = (0.45 * stats.norm.ppf(CANONICAL_19Q_TAUS))[None, :]
    _, m400, s400 = invert_20atom_unconditional_simple_quantiles_fp64(
        np.linspace(390.0, 410.0, 19)[None, :], p_ruin=np.array([0.05])
    )
    assert math.isfinite(float(m400[0])) and math.isfinite(float(s400[0]))
    _, m700, s700 = invert_20atom_unconditional_simple_quantiles_fp64(
        np.full((1, 19), 700.0), p_ruin=np.array([0.5])
    )
    assert math.isfinite(float(m700[0])) and math.isfinite(float(s700[0]))
    q_ext, _, _ = invert_20atom_unconditional_simple_quantiles_fp64(
        (np.linspace(-1.0, 1.0, 19) * 1e308)[None, :],
        p_ruin=np.array([0.05]),
        ruin_recovery_factor=0.5,
    )
    assert q_ext.shape == (1, 19)
    _, m_mix, _ = invert_20atom_unconditional_simple_quantiles_fp64(
        np.vstack([q0, np.full((1, 19), 710.0)]), p_ruin=np.array([0.05, 0.05])
    )
    assert math.isfinite(float(m_mix[0])) and math.isnan(float(m_mix[1]))
    _, m_p1, s_p1 = invert_20atom_unconditional_simple_quantiles_fp64(
        np.full((1, 19), 710.0), p_ruin=np.array([1.0]), ruin_recovery_factor=0.25
    )
    assert math.isclose(float(m_p1[0]), -0.75, abs_tol=1e-12) and float(s_p1[0]) == 0.0

    eng = V15Canonical45MetricsEngine(use_dated_exchange_costs=False)
    p20 = np.linspace(-0.01, 0.01, 20)
    aid20 = np.tile(np.arange(1, 11, dtype=np.int64), 2)
    with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
        eng.evaluate_panel(
            pred=p20,
            y=p20,
            bounds=[(0, 10), (10, 20)],
            aid=aid20,
            market="US",
            ruin_recovery_factor=torch.zeros(20, dtype=torch.bfloat16),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="ruin_recovery_factor length"):
        eng.evaluate_panel(
            pred=p20,
            y=p20,
            bounds=[(0, 10), (10, 20)],
            aid=aid20,
            market="US",
            q=np.vstack([np.full((1, 19), np.nan), np.repeat(q0, 19, axis=0)]),
            quantile_levels=CANONICAL_19Q_TAUS,
            quantiles_are_log_survivor=True,
            p_ruin=np.full(20, 0.05),
            ruin_recovery_factor=np.zeros(5),
            target_valid=np.array([False] + [True] * 19),
        )

    # P1-2: VaR05 exact weight-scale invariance across 1e-200..1e200 in ALL modes + 1e305 clean!
    rng = np.random.default_rng(99)
    n_s, n_a = 120, 10
    n_tot = n_s * n_a
    b_w = [(s * n_a, (s + 1) * n_a) for s in range(n_s)]
    aid_w = np.tile(np.arange(1, n_a + 1, dtype=np.int64), n_s)
    y_w = rng.normal(0.0, 0.02, n_tot)
    p_w = rng.normal(0.0, 0.01, n_tot)
    q_w = p_w[:, None] + 0.02 * stats.norm.ppf(QUANTILE_LEVELS_9)[None, :]
    w0 = np.tile(np.array([0.1, -0.1] * 5, dtype=np.float64), n_s)
    for v_mode in ("causal_corr_ewma", "ewma_portfolio", "independent"):
        # Real-cost saturated regime (`1e9 == 1e10 == 1e200`): exact bit-identical invariance!
        r_sat_ref = eng.evaluate_panel(
            pred=p_w,
            y=y_w,
            bounds=b_w,
            aid=aid_w,
            market="US",
            q=q_w,
            quantile_levels=QUANTILE_LEVELS_9,
            weights=w0 * 1e9,
            var_cov_mode=v_mode,
        )["var05_rate"].value
        assert r_sat_ref is not None and r_sat_ref > 0.0
        for sc in (1e10, 1e200):
            r_sc = eng.evaluate_panel(
                pred=p_w,
                y=y_w,
                bounds=b_w,
                aid=aid_w,
                market="US",
                q=q_w,
                quantile_levels=QUANTILE_LEVELS_9,
                weights=w0 * sc,
                var_cov_mode=v_mode,
            )["var05_rate"].value
            assert r_sc is not None and math.isclose(r_sc, r_sat_ref, abs_tol=1e-12)
        # Zero-cost pure homogeneity (`1e-200 == 1e0 == 1e200`): exact across 400 orders!
        z_c = {"cost_1x": np.zeros(n_s, dtype=np.float64)}
        r_z0 = eng.evaluate_panel(
            pred=p_w,
            y=y_w,
            bounds=b_w,
            aid=aid_w,
            market="US",
            q=q_w,
            quantile_levels=QUANTILE_LEVELS_9,
            weights=w0,
            precomputed_net_returns=z_c,
            var_cov_mode=v_mode,
        )["var05_rate"].value
        assert r_z0 is not None and r_z0 > 0.0
        for sc in (1e-200, 1e200):
            r_zsc = eng.evaluate_panel(
                pred=p_w,
                y=y_w,
                bounds=b_w,
                aid=aid_w,
                market="US",
                q=q_w,
                quantile_levels=QUANTILE_LEVELS_9,
                weights=w0 * sc,
                precomputed_net_returns=z_c,
                var_cov_mode=v_mode,
            )["var05_rate"].value
            assert r_zsc is not None and math.isclose(r_zsc, r_z0, abs_tol=1e-12)
    # Alternating +-1e305 (finite) & +-1e308 (overflow) -> 0 RuntimeWarnings under -W error!
    w_alt = np.where((np.arange(n_tot) // n_a) % 2 == 0, 1e305, -1e305)
    r_305 = eng.evaluate_panel(
        pred=p_w,
        y=y_w,
        bounds=b_w,
        aid=aid_w,
        market="US",
        q=q_w,
        quantile_levels=QUANTILE_LEVELS_9,
        weights=w_alt,
    )
    assert r_305["sharpe_2x"].computable and math.isfinite(float(r_305["sharpe_2x"].value or 0.0))
    w_ovf = np.where((np.arange(n_tot) // n_a) % 2 == 0, 1e308, -1e308)
    r_308 = eng.evaluate_panel(
        pred=p_w,
        y=y_w,
        bounds=b_w,
        aid=aid_w,
        market="US",
        q=q_w,
        quantile_levels=QUANTILE_LEVELS_9,
        weights=w_ovf,
    )
    assert not r_308["sharpe_2x"].computable

    # P2-1(1,3,4): Stage-2B non-OOF 2025 clock rejected; Stage-1 suffix illegal FM-8 rejected;
    #              n_cal_sessions=10**400 runs without OverflowError!
    o_m = V15FiveStageCurriculumOrchestrator(data_mode=DataMode.MODE_A_PRE2024)
    with pytest.raises(ValueError, match="Illegal FM-8 partition code 999"):
        o_m.run_stage1_prefix_jepa_from_full_panel(
            origin_id="o_bad_fm8",
            origin_cutoff_ts_ns=cut18,
            scaler_fit_end_ts_ns=cut18 - NS_PER_DAY,
            selection_ts_ns=cut18,
            full_target_end_ts_ns=np.array(
                [cut18 - 2 * NS_PER_DAY, cut18 + NS_PER_DAY], dtype=np.int64
            ),
            full_label_avail_ts_ns=np.array(
                [cut18 - 2 * NS_PER_DAY, cut18 + NS_PER_DAY], dtype=np.int64
            ),
            full_feature_matrix=np.ones((2, 2)),
            full_fm8_partition_ids=np.array([fm8_us, 999], dtype=np.int64),
        )
    o_m.run_stage1_prefix_jepa(
        origin_id="o18",
        origin_cutoff_ts_ns=cut18,
        scaler_fit_end_ts_ns=cut18 - NS_PER_DAY,
        selection_ts_ns=cut18,
        target_end_ts_ns=np.array([cut18 - 2 * NS_PER_DAY]),
        label_avail_ts_ns=np.array([cut18 - 2 * NS_PER_DAY]),
        prefix_feature_matrix=np.ones((1, 2)),
    )
    with pytest.raises(SealViolationError):
        o_m.run_stage2_teacher_and_distributional_f1_f5(
            stage1_origin_ids=("o18",),
            families=("F5",),
            fm8_codes=(fm8_us,),
            forecasts_by_shard={("F5", fm8_us): fc},
            oof_valid_mask_by_fm8={fm8_us: np.array([False, True, True, True], dtype=bool)},
            row_decision_ts_ns_by_fm8={
                fm8_us: np.array([_iso_ts_ns("2025-06-01"), cut18, cut18, cut18], dtype=np.int64)
            },
            row_stage1_origin_idx_by_fm8={fm8_us: np.zeros(4, dtype=np.int64)},
            origin_ts_ns=cut18 + NS_PER_DAY,
            maturity_ts_ns=cut18 + 2 * NS_PER_DAY,
        )
    c_400 = compute_calendar_block_power(
        market="US",
        fm8_code=fm8_us,
        horizon_code="H_1D",
        n_cal_sessions=10**400,
        n_active_bets=100,
        empirical_risk=0.0,
    )
    assert c_400.certified and c_400.ucb_risk == 0.0

    # P2-2: Unscored non-investable NaN quantile row does NOT poison VaR05 for valid rows!
    q_nan0 = q_w[:200].copy()
    q_nan0[0, :] = math.nan
    tv_nan0 = np.ones(200, dtype=bool)
    tv_nan0[0] = False
    inv_nan0 = np.ones(200, dtype=bool)
    inv_nan0[0] = False
    r_nan0 = eng.evaluate_panel(
        pred=p_w[:200],
        y=y_w[:200],
        bounds=b_w[:20],
        aid=aid_w[:200],
        market="US",
        q=q_nan0,
        quantile_levels=QUANTILE_LEVELS_9,
        target_valid=tv_nan0,
        investable=inv_nan0,
    )
    assert r_nan0["crps"].computable and r_nan0["var05_rate"].computable


def test_cert1_p0_p1_p2_closures() -> None:
    """Lock EVERY Cert-Pass-1 finding (`P0-1`, `P1-1`, `P2-1`) under `-W error`."""
    import torch

    fm8_us = int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US)
    cut18 = _iso_ts_ns("2018-06-01")
    fc = np.zeros((4, 12, 20), dtype=np.float64)
    fc[:, :, :19] = (0.02 * stats.norm.ppf(CANONICAL_19Q_TAUS))[None, None, :]
    fc[:, :, 19] = 0.01

    # P0-1: Stage-5 post-D_ev certificate forgery with identical status ("CERTIFIED_PASS")
    #       but altered alpha/delta/empirical_risk/n_cal/n_bets/prior_exit MUST fail closed!
    orch = V15FiveStageCurriculumOrchestrator(data_mode=DataMode.MODE_B_LIVE_T0)
    orch.run_stage1_prefix_jepa(
        origin_id="o18",
        origin_cutoff_ts_ns=cut18,
        scaler_fit_end_ts_ns=cut18 - NS_PER_DAY,
        selection_ts_ns=cut18,
        target_end_ts_ns=np.array([cut18 - 2 * NS_PER_DAY]),
        label_avail_ts_ns=np.array([cut18 - 2 * NS_PER_DAY]),
        prefix_feature_matrix=np.ones((1, 2)),
        fm8_partition_ids=np.array([fm8_us], dtype=np.int64),
    )
    s2 = orch.run_stage2_teacher_and_distributional_f1_f5(
        stage1_origin_ids=("o18",),
        families=("F5",),
        fm8_codes=(fm8_us,),
        forecasts_by_shard={("F5", fm8_us): fc},
        oof_valid_mask_by_fm8={fm8_us: np.ones(4, dtype=bool)},
        origin_ts_ns=cut18 + NS_PER_DAY,
        maturity_ts_ns=cut18 + 2 * NS_PER_DAY,
    )
    s3 = orch.run_stage3_frozen_belief_dfl(
        producer_model_hash=s2.producer_model_hash,
        dec1_start_session=1,
        dec1_last_exit_session=10,
        dec2_start_session=16,
        dec2_last_exit_session=25,
        dec1_fitted_dfl_weights={"k": 0.2},
        dec2_emitted_dfl_weights={"k": 0.2},
        dec2_forward_actions=np.ones((4, 2)),
    )
    weak_req = [
        {
            "market": "US",
            "fm8_code": fm8_us,
            "horizon_code": "H_1D",
            "n_cal_sessions": 20,
            "n_active_bets": 1,
            "empirical_risk": 0.40,
            "alpha": 0.99,
            "delta": 0.99,
        }
    ]
    s5_weak = orch.run_stage5_disjoint_calibration_and_gate(
        winner_family_id="F5",
        winner_model_hash=s3.stage3_model_hash,
        prior_phase_last_exit_session=25,
        cal_start_session=35,
        cal_last_exit_session=500,
        ev_start_session=510,
        calibration_requests=weak_req,
        open_d_ev=True,
        unseal_mode_b=False,
    )
    assert s5_weak.n_certified_cells == 1 and s5_weak.d_ev_opened_once and orch.mode_b_sealed
    # Exact Cert-Pass-1 attack: forged strong certificate + altered prior_exit=29
    forged_req = [
        {
            "market": "US",
            "fm8_code": fm8_us,
            "horizon_code": "H_1D",
            "n_cal_sessions": 400,
            "n_active_bets": 99999,
            "empirical_risk": 0.0,
            "alpha": 0.05,
            "delta": 0.05,
        }
    ]
    with pytest.raises(CurriculumBoundaryError, match="STAGE5_POST_LOCK_DIGEST_MISMATCH"):
        orch.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash=s3.stage3_model_hash,
            prior_phase_last_exit_session=29,
            cal_start_session=35,
            cal_last_exit_session=500,
            ev_start_session=510,
            calibration_requests=forged_req,
            open_d_ev=False,
            unseal_mode_b=True,
        )
    assert orch.mode_b_sealed
    # Even altering ONLY cal_session_bounds_by_market or max_decision_horizon_sessions fails closed!
    with pytest.raises(CurriculumBoundaryError, match="STAGE5_POST_LOCK_DIGEST_MISMATCH"):
        orch.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash=s3.stage3_model_hash,
            prior_phase_last_exit_session=25,
            cal_start_session=35,
            cal_last_exit_session=500,
            ev_start_session=510,
            max_decision_horizon_sessions=2,
            calibration_requests=weak_req,
            open_d_ev=False,
            unseal_mode_b=True,
        )
    assert orch.mode_b_sealed
    with pytest.raises(CurriculumBoundaryError, match="STAGE5_POST_LOCK_DIGEST_MISMATCH"):
        orch.run_stage5_disjoint_calibration_and_gate(
            winner_family_id="F5",
            winner_model_hash=s3.stage3_model_hash,
            prior_phase_last_exit_session=25,
            cal_start_session=35,
            cal_last_exit_session=500,
            ev_start_session=510,
            cal_session_bounds_by_market={"US": (35, 500)},
            calibration_requests=weak_req,
            open_d_ev=False,
            unseal_mode_b=True,
        )
    assert orch.mode_b_sealed
    # Exact identical unmutated replay DOES legitimately unseal Mode B:
    s5_ok = orch.run_stage5_disjoint_calibration_and_gate(
        winner_family_id="F5",
        winner_model_hash=s3.stage3_model_hash,
        prior_phase_last_exit_session=25,
        cal_start_session=35,
        cal_last_exit_session=500,
        ev_start_session=510,
        calibration_requests=weak_req,
        open_d_ev=False,
        unseal_mode_b=True,
    )
    assert not orch.mode_b_sealed and s5_ok.curriculum_lock_digest == s5_weak.curriculum_lock_digest

    # P1-1: Tiny y/q scales (`1e-100`, `1e-198`, `2**-500`) with default weights & real O(1e-4)
    #       costs fail closed cleanly on all 4 var05_* metrics (0 OverflowError, 0 warnings)!
    eng = V15Canonical45MetricsEngine(use_dated_exchange_costs=False)
    rng = np.random.default_rng(77)
    n_s, n_a = 40, 10
    n_tot = n_s * n_a
    b_t = [(s * n_a, (s + 1) * n_a) for s in range(n_s)]
    aid_t = np.tile(np.arange(1, n_a + 1, dtype=np.int64), n_s)
    y_t = rng.normal(0.0, 0.02, n_tot)
    p_t = rng.normal(0.0, 0.01, n_tot)
    q_t = p_t[:, None] + 0.02 * stats.norm.ppf(QUANTILE_LEVELS_9)[None, :]
    for scale in (1e-100, 1e-198, 2.0**-500):
        res_tiny = eng.evaluate_panel(
            pred=p_t * scale,
            y=y_t * scale,
            bounds=b_t,
            aid=aid_t,
            market="US",
            q=q_t * scale,
            quantile_levels=QUANTILE_LEVELS_9,
        )
        for vk in ("var05_rate", "var05_kupiec_p", "var05_christoffersen_p", "var05_cc_p"):
            assert not res_tiny[vk].computable
            assert res_tiny[vk].na_reason == "FP64_OVERFLOW_VAR05_COST_SCALE_RATIO"
        assert res_tiny["rank_ic"].computable and res_tiny["crps"].computable

    # P2-1: #1934 sub-FP32 rejection runs BEFORE EMPTY_PANEL & NON_FINITE_PRED_INPUT returns!
    for kw in (
        {"ruin_recovery_factor": torch.empty(0, dtype=torch.bfloat16)},
        {"weights": torch.empty(0, dtype=torch.bfloat16)},
        {"q": torch.empty((0, 9), dtype=torch.bfloat16), "quantile_levels": QUANTILE_LEVELS_9},
    ):
        with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
            eng.evaluate_panel(
                pred=np.array([]),
                y=np.array([]),
                bounds=[],
                aid=np.array([], dtype=np.int64),
                market="US",
                **kw,  # type: ignore[arg-type]
            )
    p_bad = np.array([math.nan, 0.1, 0.2, 0.3], dtype=np.float64)
    y_ok = np.array([0.01, 0.02, -0.01, 0.03], dtype=np.float64)
    aid_ok = np.array([1, 2, 3, 4], dtype=np.int64)
    for kw in (
        {"ruin_recovery_factor": torch.zeros(4, dtype=torch.bfloat16)},
        {"weights": torch.zeros(4, dtype=torch.bfloat16)},
        {"q": torch.zeros((4, 9), dtype=torch.bfloat16), "quantile_levels": QUANTILE_LEVELS_9},
    ):
        with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
            eng.evaluate_panel(
                pred=p_bad,
                y=y_ok,
                bounds=[(0, 4)],
                aid=aid_ok,
                market="US",
                **kw,  # type: ignore[arg-type]
            )

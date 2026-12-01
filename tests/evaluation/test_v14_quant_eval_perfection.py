"""Comprehensive V14 Quantitative Evaluation Perfection Tests (Track 2C).

Covers:
  - P0-2: Silent zero-deflation DSR bug fix (no constant `[1.0]*N`, `sigma_emp > 1e-6` guard,
    `CRYPTO` cumulative trial ledger).
  - P0-3: Native `"CRYPTO"` (`365d`, 8 bps, eta=0.18, $10M AUM) + unified `$50M` US/CN AUM +
    per-asset-class (`is_crypto`) cost schedules + `investable` weighting gate.
  - P1-1: `dataset_v13.py` `"v14_crypto_24x7"` arm + default `embargo_sessions=5` (+ explicit `0`).
  - P1-2: `cpcv_groups=8` (`C(8,2)=28`), purged/embargoed `cscv_pbo`, and de Prado continuous
    CPCV backtest path assembly.
  - P1-3: Net-return Cornish-Fisher VaR05 backtesting, Christoffersen Conditional Coverage
    `LR_cc ~ chi2(2)`, honest 0-violation handling, binary scoreboard calibration gates, unified
    compounded MDD/Calmar and negative CVaR95 sign convention.
  - Protocol 9b real input-`X` perturbation checkpoint support across `V12.7`, `F1`, `OMNI`, and
    `rivals_v13` (`dlinear`, `ridge`).
  - Fail-closed `--strict-all-models` 100% 44+ metric coverage across Unified / Equities-only /
    Crypto-only views.
  - Track 2B `PhaseProfiler` guarded hooks (`h2d_ms` + Stage-1 JEPA `fwd_ms`) in
    `train_and_certify_5families_fp32.py`.
"""

from __future__ import annotations

import gzip
import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_master_38metrics_9robustness_v13_fp32 as master_cli  # noqa: E402
import train_and_certify_5families_fp32 as trainer  # noqa: E402

from mars_titan.calibration.pareto_conformal_alignment_v12 import (  # noqa: E402
    ParetoConformalPostTrainingAligner,
    _FastParetoGridEvaluator,
)
from mars_titan.data.dataset_v13 import (  # noqa: E402
    DATASET_ARMS,
    DEFAULT_EMBARGO_SESSIONS,
)
from mars_titan.evaluation import sota_certification_harness as cert  # noqa: E402
from mars_titan.evaluation.granular_evaluator import (  # noqa: E402
    MARKET_COST_PROFILES,
    MARKETS,
    QUANTILE_LEVELS_9,
    _compute_portfolio_var05_backtest,
    christoffersen_conditional_coverage_test,
    christoffersen_independence_test,
    cscv_pbo,
    deflated_sharpe_ratio,
    evaluate_granular_six_dimensions,
    get_market_cost_profile,
    kupiec_pof_test,
)
from mars_titan.evaluation.master_38metrics_robustness_audit_v12 import (  # noqa: E402
    MARKET_EXEC_PARAMS,
    _compute_session_portfolio_series,
    audit_model_full_38metrics_and_robustness,
    build_sota_dominance_scoreboard,
)
from mars_titan.evaluation.post_training_suite_sota import Stage2Config  # noqa: E402


def _make_synthetic_panel(
    *,
    n_sessions: int = 80,
    n_assets: int = 24,
    seed: int = 42,
    signal_strength: float = 0.08,
    mixed_crypto: bool = False,
    uninvestable_last_k: int = 0,
    start_day: int = 19_200,
) -> dict[str, np.ndarray]:
    """Build a strictly pre-2024 synthetic panel matching the canonical NPZ schema."""
    rng = np.random.default_rng(seed)
    n_tot = n_sessions * n_assets
    y = rng.normal(0.0, 0.015, size=n_tot).astype(np.float64)
    noise = rng.normal(0.0, 0.015, size=n_tot).astype(np.float64)
    pred = (signal_strength * y + math.sqrt(max(1.0 - signal_strength**2, 1e-6)) * noise).astype(
        np.float64
    )
    taus = np.array([-2.33, -1.64, -1.28, -0.67, 0.0, 0.67, 1.28, 1.64, 2.33], dtype=np.float64)
    vol = np.full(n_tot, 0.015, dtype=np.float64)
    q = pred[:, None] + vol[:, None] * taus[None, :]
    adv = np.full(n_tot, 5e7, dtype=np.float64)
    exp = rng.normal(0.0, 1.0, size=(n_tot, 6)).astype(np.float64)
    aid = np.tile(np.arange(1, n_assets + 1, dtype=np.int64), n_sessions)
    day = np.repeat(np.arange(start_day, start_day + n_sessions, dtype=np.int64), n_assets)
    bounds = np.array(
        [[i * n_assets, (i + 1) * n_assets] for i in range(n_sessions)], dtype=np.int64
    )
    is_crypto = np.zeros(n_tot, dtype=bool)
    if mixed_crypto:
        half = n_assets // 2
        row_pos = np.tile(np.arange(n_assets), n_sessions)
        is_crypto = row_pos >= half
    investable = np.ones(n_tot, dtype=bool)
    if uninvestable_last_k > 0:
        row_pos = np.tile(np.arange(n_assets), n_sessions)
        investable = row_pos < (n_assets - uninvestable_last_k)
    return {
        "pred": pred.astype(np.float32),
        "y": y.astype(np.float32),
        "q": q.astype(np.float32),
        "vol": vol.astype(np.float32),
        "adv": adv.astype(np.float32),
        "exp": exp.astype(np.float32),
        "aid": aid,
        "day": day,
        "bounds": bounds,
        "conf": np.ones(n_tot, dtype=np.float32),
        "is_crypto": is_crypto,
        "investable": investable,
    }


def _save_canonical_npz(path: Path, cal: dict[str, np.ndarray], ev: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    for k, v in cal.items():
        payload[f"cal_{k}"] = v
    for k, v in ev.items():
        payload[f"ev_{k}"] = v
    if "cal_q" in payload or "ev_q" in payload:
        payload["quantile_levels"] = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64)
    np.savez(str(path), **payload)


# ============================================================================
# P0-2: Silent Zero-Deflation DSR Fix + CRYPTO Trial Ledger
# ============================================================================


def test_p0_2_dsr_degenerate_constant_sharpes_falls_back_to_null_variance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(7)
    r = rng.normal(0.0012, 0.01, size=252)

    # 1. granular_evaluator.deflated_sharpe_ratio must NEVER allow sigma=0 zero-deflation
    dsr_const = deflated_sharpe_ratio(r, n_trials=100, trial_sharpes=[1.0] * 100)
    dsr_none = deflated_sharpe_ratio(r, n_trials=100, trial_sharpes=None)
    dsr_1 = deflated_sharpe_ratio(r, n_trials=1, trial_sharpes=None)
    assert dsr_const["sr_threshold"] > 0.0
    assert dsr_const["dsr"] < dsr_1["dsr"]
    assert dsr_const["sr_threshold"] == pytest.approx(dsr_none["sr_threshold"], rel=1e-6)
    assert dsr_const["dsr"] == pytest.approx(dsr_none["dsr"], rel=1e-6)

    # 2. sota_certification_harness.compute_cumulative_ledger_dsr must guard sigma_emp <= 1e-6
    h_const = cert.compute_cumulative_ledger_dsr(
        r,
        n_trials=100,
        trial_sharpes_annual=[1.0] * 100,
        periods_per_year=365.0,
    )
    assert h_const["sr_std_emp_fallback_used"] == 1.0
    assert h_const["sr_threshold_emp_annual"] > 0.0
    assert h_const["dsr_empirical"] < h_const["psr_zero"]
    assert h_const["dsr_empirical"] == pytest.approx(h_const["dsr_null"], rel=1e-6)

    # 3. load_cumulative_trial_ledger must separate CRYPTO trials cleanly
    ledger_dir = tmp_path / "phase2_ledger"
    ledger_dir.mkdir()
    empty_carbon = tmp_path / "empty_carbon"
    empty_carbon.mkdir()
    ledger_fp = ledger_dir / cert.NEON_LEDGER_FILES[0]
    with gzip.open(ledger_fp, "wt", encoding="utf-8") as fh:
        for row in (
            {"regime": "CRYPTO_2017", "net_sharpe_1x": 1.25},
            {"regime": "CRYPTO_2020", "net_sharpe_1x": 1.85},
            {"market": "CRYPTO", "net_sharpe_1x": 0.65},
            {"regime": "US_2013", "net_sharpe_1x": 1.10},
        ):
            fh.write(json.dumps(row) + "\n")
    led = cert.load_cumulative_trial_ledger(phase2_dir=ledger_dir, carbon_dir=empty_carbon)
    assert led["n_trials_crypto"] == 3
    assert led["n_trials_us"] == 1
    assert led["n_trials_global"] == 4
    assert len(led["trial_sharpes_annual_crypto"]) == 3

    # 4. run_stage6_14gate_certification must NOT fabricate `[1.0]*N` on empty ledger
    empty_lab = tmp_path / "empty_lab"
    empty_lab.mkdir()
    monkeypatch.setattr(trainer, "LAB_DIR", empty_lab)
    monkeypatch.setattr(cert, "DEFAULT_CARBON_DIR", empty_lab)
    cal = _make_synthetic_panel(n_sessions=40, n_assets=16, seed=11, start_day=19_000)
    ev = _make_synthetic_panel(n_sessions=64, n_assets=16, seed=12, start_day=19_100)
    npz_1 = tmp_path / "crypto_f1.npz"
    npz_2 = tmp_path / "crypto_f2.npz"
    _save_canonical_npz(npz_1, cal, ev)
    # Identical returns give degenerate cohort std==0 -> MUST fall back to null variance!
    _save_canonical_npz(npz_2, cal, ev)

    cert_out = tmp_path / "cert_crypto.json"
    rep = trainer.run_stage6_14gate_certification(
        {"F1_super_champ": npz_1, "F2_super_champ": npz_2},
        regime="CRYPTO_2017",
        market="CRYPTO",
        cert_out_path=cert_out,
        n_boot=40,
        seed=42,
    )
    assert rep["market"] == "CRYPTO"
    assert rep["periods_per_year"] == pytest.approx(365.0)
    dsr_mkt = rep["models"]["F1_super_champ"]["dsr_market_ledger"]
    assert dsr_mkt["sr_std_emp_fallback_used"] == 1.0
    assert dsr_mkt["sr_threshold_emp_annual"] > 0.0
    assert dsr_mkt["dsr_empirical"] == pytest.approx(dsr_mkt["dsr_null"], rel=1e-6)


# ============================================================================
# P0-3: Native CRYPTO Support, Unified AUM, Per-Asset-Class Costs & Investable Gate
# ============================================================================


def test_p0_3_native_crypto_annualization_costs_and_unified_aum() -> None:
    assert "CRYPTO" in MARKETS
    assert "CRYPTO" in cert.VALID_MARKETS
    assert "CRYPTO" in master_cli.VALID_MARKETS

    # Unified institutional AUM ($50M US/CN, $10M CRYPTO) across EVERY evaluator
    for mkt in ("US", "CN", "CRYPTO"):
        prof = get_market_cost_profile(mkt)
        exec_p = MARKET_EXEC_PARAMS[mkt]
        cfg = Stage2Config(market=mkt)
        assert exec_p["aum_musd"] == pytest.approx(prof["aum_musd"])
        assert exec_p["spread_bps"] == pytest.approx(prof["spread_bps"])
        assert exec_p["impact_eta"] == pytest.approx(prof["impact_eta"])
        assert exec_p["periods_per_year"] == pytest.approx(prof["periods_per_year"])
        assert cfg.aum_musd == pytest.approx(prof["aum_musd"])
        assert cfg.spread_bps == pytest.approx(prof["spread_bps"])
        assert cfg.impact_eta == pytest.approx(prof["impact_eta"])
        assert cfg.periods_per_year == pytest.approx(prof["periods_per_year"])

    assert MARKET_COST_PROFILES["US"]["aum_musd"] == pytest.approx(50.0)
    assert MARKET_COST_PROFILES["CN"]["aum_musd"] == pytest.approx(50.0)
    assert MARKET_COST_PROFILES["CRYPTO"]["aum_musd"] == pytest.approx(10.0)
    assert MARKET_COST_PROFILES["CRYPTO"]["periods_per_year"] == pytest.approx(365.0)
    assert MARKET_COST_PROFILES["CRYPTO"]["spread_bps"] == pytest.approx(8.0)

    # Verify exact sqrt(365 / 252) Sharpe scaling when costs are identical
    ev = _make_synthetic_panel(n_sessions=60, n_assets=20, seed=21, signal_strength=0.25)
    bnds = [(int(r[0]), int(r[1])) for r in ev["bounds"]]
    rep_us = evaluate_granular_six_dimensions(
        y=ev["y"],
        pred=ev["pred"],
        bounds=bnds,
        quantiles=ev["q"],
        volatility=ev["vol"],
        liquidity=ev["adv"],
        exposures=ev["exp"],
        asset_ids=ev["aid"],
        market="US",
        spread_bps=5.0,
        impact_eta=0.15,
        aum_musd=50.0,
    )
    rep_cr = evaluate_granular_six_dimensions(
        y=ev["y"],
        pred=ev["pred"],
        bounds=bnds,
        quantiles=ev["q"],
        volatility=ev["vol"],
        liquidity=ev["adv"],
        exposures=ev["exp"],
        asset_ids=ev["aid"],
        market="CRYPTO",
        spread_bps=5.0,
        impact_eta=0.15,
        aum_musd=50.0,
    )
    assert rep_cr["dim6_economics"]["periods_per_year"] == pytest.approx(365.0)
    assert rep_cr["dim6_economics"]["net_sharpe_1x"] == pytest.approx(
        rep_us["dim6_economics"]["net_sharpe_1x"] * math.sqrt(365.0 / 252.0), rel=1e-4
    )

    # ParetoConformalPostTrainingAligner must accept CRYPTO natively without coercing to US
    cal = _make_synthetic_panel(n_sessions=50, n_assets=20, seed=22, signal_strength=0.25)
    aligner = ParetoConformalPostTrainingAligner(market="CRYPTO")
    aligner.fit(cal)
    assert aligner.market == "CRYPTO"
    ev_al = aligner.transform(ev, use_online_pid=True)
    assert np.isfinite(ev_al["pred"]).all() and np.isfinite(ev_al["q"]).all()


def test_p0_3_per_asset_class_is_crypto_costs_and_investable_gate() -> None:
    ev = _make_synthetic_panel(
        n_sessions=40,
        n_assets=20,
        seed=33,
        signal_strength=0.20,
        mixed_crypto=True,
        uninvestable_last_k=4,
    )
    bnds = [(int(r[0]), int(r[1])) for r in ev["bounds"]]
    ic = ev["is_crypto"]
    inv = ev["investable"]

    # 1. Per-asset-class costs: US + crypto_rows pays MORE than pure US equity (8 bps > 5 bps)
    p_eq = _compute_session_portfolio_series(
        pred=ev["pred"],
        y=ev["y"],
        vol=ev["vol"],
        adv=ev["adv"],
        aid=ev["aid"],
        bounds=bnds,
        market="US",
        is_crypto=np.zeros_like(ic),
    )
    p_mix = _compute_session_portfolio_series(
        pred=ev["pred"],
        y=ev["y"],
        vol=ev["vol"],
        adv=ev["adv"],
        aid=ev["aid"],
        bounds=bnds,
        market="US",
        is_crypto=ic,
    )
    assert float(np.mean(p_mix["cost_1x"])) > float(np.mean(p_eq["cost_1x"]))

    # On CN: crypto rows are exempt from 10 bps stamp tax & limit-lock slippage!
    y_cn = ev["y"].copy()
    y_cn[ic] = 0.12  # > 9.8% CN limit lock, but crypto has no A-share limit lock!
    p_cn_nocrypto = _compute_session_portfolio_series(
        pred=ev["pred"],
        y=y_cn,
        vol=ev["vol"],
        adv=ev["adv"],
        aid=ev["aid"],
        bounds=bnds,
        market="CN",
        is_crypto=np.zeros_like(ic),
    )
    p_cn_crypto = _compute_session_portfolio_series(
        pred=ev["pred"],
        y=y_cn,
        vol=ev["vol"],
        adv=ev["adv"],
        aid=ev["aid"],
        bounds=bnds,
        market="CN",
        is_crypto=ic,
    )
    assert float(np.mean(p_cn_crypto["cost_1x"])) < float(np.mean(p_cn_nocrypto["cost_1x"]))

    # 2. Investable weighting gate: extreme signal + extreme return on ~investable MUST have 0 wt
    pred_poison = ev["pred"].copy()
    y_poison = ev["y"].copy()
    pred_poison[~inv] = 100.0
    y_poison[~inv] = 0.50

    p_gated = _compute_session_portfolio_series(
        pred=pred_poison,
        y=y_poison,
        vol=ev["vol"],
        adv=ev["adv"],
        aid=ev["aid"],
        bounds=bnds,
        market="US",
        is_crypto=ic,
        investable=inv,
    )
    assert float(np.max(np.abs(p_gated["w_all"][~inv]))) == 0.0
    for lo, hi in bnds:
        ws = p_gated["w_all"][lo:hi]
        assert abs(float(np.sum(ws))) < 1e-6
        assert abs(float(np.sum(np.abs(ws))) - 1.0) < 1e-6

    # Same investable gate invariant in granular, sota_certification_harness & Pareto grid
    rep_g1 = evaluate_granular_six_dimensions(
        y=y_poison,
        pred=pred_poison,
        bounds=bnds,
        volatility=ev["vol"],
        liquidity=ev["adv"],
        asset_ids=ev["aid"],
        market="US",
        is_crypto=ic,
        investable=inv,
    )
    y_poison2 = y_poison.copy()
    y_poison2[~inv] = -0.50  # flip sign on uninvestable rows -> MUST NOT change gated net Sharpe!
    rep_g2 = evaluate_granular_six_dimensions(
        y=y_poison2,
        pred=pred_poison,
        bounds=bnds,
        volatility=ev["vol"],
        liquidity=ev["adv"],
        asset_ids=ev["aid"],
        market="US",
        is_crypto=ic,
        investable=inv,
    )
    assert rep_g1["dim6_economics"]["net_sharpe_1x"] == pytest.approx(
        rep_g2["dim6_economics"]["net_sharpe_1x"], abs=1e-9
    )

    # _FastParetoGridEvaluator must also zero out uninvestable weights
    from mars_titan.calibration.pareto_conformal_alignment_v12 import _compact_asset_codes

    aid_codes, n_unique, uniq_s = _compact_asset_codes(ev["aid"], bnds)
    fge1 = _FastParetoGridEvaluator(
        y=y_poison,
        bounds=bnds,
        volatility=ev["vol"],
        liquidity=ev["adv"],
        aid_codes=aid_codes,
        n_unique=n_unique,
        unique_per_sess=uniq_s,
        market="US",
        is_crypto=ic,
        investable=inv,
    )
    fge2 = _FastParetoGridEvaluator(
        y=y_poison2,
        bounds=bnds,
        volatility=ev["vol"],
        liquidity=ev["adv"],
        aid_codes=aid_codes,
        n_unique=n_unique,
        unique_per_sess=uniq_s,
        market="US",
        is_crypto=ic,
        investable=inv,
    )
    # Index 1, 2, 3 are net_sharpe_1x, net_sharpe_2x, max_drawdown_1x (all gated by investable!)
    s1 = fge1.score_candidate(pred_poison)
    s2 = fge2.score_candidate(pred_poison)
    assert s1[1:] == pytest.approx(s2[1:], abs=1e-9)

    # sota_certification_harness._simulate_session_portfolio
    net1_a, _, _, _, _ = cert._simulate_session_portfolio(
        y=y_poison,
        pred=pred_poison,
        bounds=ev["bounds"],
        vol=ev["vol"],
        adv_usd=ev["adv"],
        aids=ev["aid"],
        market="US",
        is_crypto=ic,
        investable=inv,
    )
    net1_b, _, _, _, _ = cert._simulate_session_portfolio(
        y=y_poison2,
        pred=pred_poison,
        bounds=ev["bounds"],
        vol=ev["vol"],
        adv_usd=ev["adv"],
        aids=ev["aid"],
        market="US",
        is_crypto=ic,
        investable=inv,
    )
    np.testing.assert_allclose(net1_a, net1_b, atol=1e-12)


# ============================================================================
# P1-1 & P1-2: Embargo=5, `v14_crypto_24x7`, CPCV 8 groups, Purged CSCV & Paths
# ============================================================================


def test_p1_1_and_p1_2_embargo_crypto_arm_cpcv_8groups_and_paths() -> None:
    assert "v14_crypto_24x7" in DATASET_ARMS
    assert DEFAULT_EMBARGO_SESSIONS == 5
    assert (
        inspect.signature(trainer.run_stage6_14gate_certification).parameters["cpcv_groups"].default
        == 8
    )

    # Purged + embargoed cscv_pbo
    rng = np.random.default_rng(101)
    mat = rng.normal(0.0005, 0.01, size=(160, 4))
    pbo_res = cscv_pbo(mat, n_blocks=8, purge_sessions=2, embargo_sessions=3)
    assert 0.0 <= pbo_res["pbo"] <= 1.0
    assert pbo_res["n_splits"] == 70  # C(8, 4)
    assert pbo_res["mean_purged_and_embargoed_obs"] > 0.0

    # Continuous backtest path assembly in compute_purged_cpcv_pbo (N=8, k=2 -> 28 splits, 7 paths)
    cpcv = cert.compute_purged_cpcv_pbo(
        mat,
        n_groups=8,
        n_test_groups=2,
        label_horizon=1,
        embargo_sessions=1,
        periods_per_year=365.0,
    )
    assert cpcv["n_splits"] == 28
    assert cpcv["n_backtest_paths"] == 7  # phi = k * C(N,k) / N = 2 * 28 / 8 = 7
    assert math.isfinite(cpcv["cpcv_path_sharpe_ann_mean"])
    assert math.isfinite(cpcv["cpcv_path_sharpe_ann_std"])
    assert math.isfinite(cpcv["cpcv_path_sharpe_ann_min"])


# ============================================================================
# P1-3: Net VaR05 + Cornish-Fisher + LR_cc + Honest 0-Viol + Binary Gates + MDD/CVaR
# ============================================================================


def test_p1_3_var05_net_cornish_fisher_cc_zero_viol_and_scoreboard_gates() -> None:
    # 1. Honest 0-violation handling (NEVER fake p=1.0 perfection!)
    zeros = np.zeros(200, dtype=np.float64)
    k0 = kupiec_pof_test(zeros, 0.05)
    c0 = christoffersen_independence_test(zeros)
    cc0 = christoffersen_conditional_coverage_test(zeros, 0.05)
    assert k0["n_violations"] == 0 and k0["p_value"] < 0.01
    assert math.isnan(c0["p_value"]) and c0["testable"] == 0.0 and c0["degenerate"] == 1.0
    assert math.isnan(cc0["p_value"]) and cc0["testable"] == 0.0 and cc0["passed"] == 0.0

    # 2. Net returns & Cornish-Fisher: higher transaction costs MUST increase net breaches
    ev = _make_synthetic_panel(n_sessions=120, n_assets=20, seed=55)
    bnds = [(int(r[0]), int(r[1])) for r in ev["bounds"]]
    port = _compute_session_portfolio_series(
        pred=ev["pred"],
        y=ev["y"],
        vol=ev["vol"],
        adv=ev["adv"],
        aid=ev["aid"],
        bounds=bnds,
        market="US",
    )
    q = ev["q"]
    v_low_cost, _, _ = _compute_portfolio_var05_backtest(
        y_arr=ev["y"],
        q05=q[:, 1],
        q50=q[:, 4],
        q95=q[:, 7],
        w_all=port["w_all"],
        bounds=bnds,
        exposures=ev["exp"],
        factor_cov=None,
        var_cov_mode="auto",
        var_ewma_decay=0.94,
        session_costs=np.zeros(len(bnds), dtype=np.float64),
        tail_adjust=True,
    )
    v_hi_cost, _, _ = _compute_portfolio_var05_backtest(
        y_arr=ev["y"],
        q05=q[:, 1],
        q50=q[:, 4],
        q95=q[:, 7],
        w_all=port["w_all"],
        bounds=bnds,
        exposures=ev["exp"],
        factor_cov=None,
        var_cov_mode="auto",
        var_ewma_decay=0.94,
        session_costs=np.full(len(bnds), 0.02, dtype=np.float64),
        tail_adjust=True,
    )
    assert float(np.sum(v_hi_cost)) > float(np.sum(v_low_cost))

    # Narrow 0.35x miscalibrated quantiles MUST fail both Kupiec and Conditional Coverage LR_cc
    q_narrow = ev["pred"][:, None] + 0.35 * (q - ev["pred"][:, None])
    v_narrow, _, _ = _compute_portfolio_var05_backtest(
        y_arr=ev["y"],
        q05=q_narrow[:, 1],
        q50=q_narrow[:, 4],
        q95=q_narrow[:, 7],
        w_all=port["w_all"],
        bounds=bnds,
        exposures=None,  # tests causal_corr_ewma coupling!
        factor_cov=None,
        var_cov_mode="auto",
        var_ewma_decay=0.94,
        session_costs=port["cost_1x"],
        tail_adjust=True,
    )
    cc_narrow = christoffersen_conditional_coverage_test(v_narrow, 0.05)
    assert cc_narrow["p_value"] < 0.05 and cc_narrow["passed"] == 0.0

    # 3. Scoreboard binary calibration gate: two passing models (p=0.87 vs p=0.42) MUST TIE!
    base_m = {
        "session_mae": 0.01,
        "pooled_mae": 0.01,
        "rmse": 0.015,
        "mse": 0.000225,
        "oos_r2": 0.01,
        "mase": 0.9,
        "directional_accuracy": 0.52,
        "precision": 0.52,
        "recall": 0.52,
        "f1_score": 0.52,
        "macro_f1": 0.52,
        "balanced_accuracy": 0.52,
        "mcc": 0.04,
        "auc_roc": 0.53,
        "log_loss": 0.69,
        "brier_score": 0.24,
        "ece": 0.02,
        "rank_ic": 0.03,
        "icir": 0.4,
        "neutralized_ic": 0.025,
        "top_quintile_spread_bps": 10.0,
        "sharpe_1x": 1.2,
        "sharpe_2x": 1.0,
        "sharpe_3x": 0.8,
        "max_drawdown": 0.08,
        "cagr": 0.12,
        "sortino": 1.6,
        "win_rate": 0.54,
        "expectancy_bps": 4.0,
        "calmar": 1.5,
        "profit_factor": 1.2,
        "turnover": 0.4,
        "net_return_ann": 0.12,
        "jensens_alpha_ann": 0.10,
        "cvar_95": -0.018,
        "crps": 0.008,
        "pinball_mean": 0.004,
        "pinaw_80": 0.25,
        "pinaw_90": 0.35,
        "picp_80": 0.80,
        "picp_90": 0.90,
        "var05_rate": 0.05,
        "var05_n_violations": 12,
        "var05_kupiec_p": 0.42,
        "var05_christoffersen_p": 0.31,
        "var05_cc_p": 0.35,
    }
    rival_m = dict(
        base_m,
        var05_kupiec_p=0.87,
        var05_christoffersen_p=0.91,
        var05_cc_p=0.88,
        var05_n_violations=12,
    )
    sb_tie = build_sota_dominance_scoreboard(
        our_audits=[{"model_id": "Ours", "metrics_42": base_m}],
        rival_audits=[{"model_id": "Rival", "metrics_42": rival_m}],
    )
    for k in ("var05_kupiec_p", "var05_christoffersen_p", "var05_cc_p"):
        assert sb_tie["per_metric"][k]["status"] == "TIE"

    # Zero-violation rival fails the calibration gate even with bogus p=0.99 -> Ours WINS!
    rival_zero_viol = dict(
        base_m,
        var05_rate=0.0,
        var05_n_violations=0,
        var05_kupiec_p=0.99,
        var05_christoffersen_p=0.99,
        var05_cc_p=0.99,
    )
    sb_win = build_sota_dominance_scoreboard(
        our_audits=[{"model_id": "Ours", "metrics_42": base_m}],
        rival_audits=[{"model_id": "Rival", "metrics_42": rival_zero_viol}],
    )
    for k in ("var05_kupiec_p", "var05_christoffersen_p", "var05_cc_p"):
        assert sb_win["per_metric"][k]["status"] == "WIN"

    # 4. Unified compounded MDD and negative CVaR95 across granular, harness, master_38, trainer
    aud = audit_model_full_38metrics_and_robustness(
        {
            "pred": ev["pred"].astype(np.float64),
            "y": ev["y"].astype(np.float64),
            "q": ev["q"].astype(np.float64),
            "vol": ev["vol"].astype(np.float64),
            "adv": ev["adv"].astype(np.float64),
            "exp": ev["exp"].astype(np.float64),
            "aid": ev["aid"],
            "day": ev["day"],
            "bounds": bnds,
            "nan_count": 0,
            "max_day": int(ev["day"].max()),
        },
        market="US",
        model_id="parity_check",
        run_robustness=False,
    )
    rep_gr = evaluate_granular_six_dimensions(
        y=ev["y"],
        pred=ev["pred"],
        bounds=bnds,
        quantiles=ev["q"],
        exposures=ev["exp"],
        volatility=ev["vol"],
        liquidity=ev["adv"],
        asset_ids=ev["aid"],
        market="US",
    )
    assert aud["metrics_42"]["max_drawdown"] == pytest.approx(
        rep_gr["dim6_economics"]["max_drawdown_1x"], abs=1e-4
    )
    assert aud["metrics_42"]["cvar_95"] < 0.0
    assert rep_gr["dim6_economics"]["cvar_95_1x"] < 0.0
    assert aud["metrics_42"]["cvar_95"] == pytest.approx(
        rep_gr["dim6_economics"]["cvar_95_1x"], abs=1e-4
    )
    obs = trainer._compute_phd_observability(
        y_all=ev["y"],
        pred_all=ev["pred"],
        q_all=ev["q"],
        bounds_l=bnds,
        ics=[0.05] * len(bnds),
        rep_six_dim=rep_gr,
        periods_per_year=252.0,
    )
    assert obs["cvar_95_ls"] < 0.0
    assert obs["cvar_95_1x"] < 0.0


# ============================================================================
# Item 5a: Protocol 9b Checkpoint Loader Across V12.7, F1, OMNI, AND rivals_v13
# ============================================================================


def test_protocol_9b_checkpoint_loader_v12_f1_omni_and_rivals(tmp_path: Path) -> None:
    from dataclasses import asdict

    from run_v12_pareto_arena_and_gpu_train_fp32 import MarsTitanV12ParetoApexNet

    from mars_titan.models.baselines.master_cross_stock_sota import build_external_baseline
    from mars_titan.models.rivals_v13.data import _extract_feature_and_ctx_arrays

    dev = torch.device("cpu")
    splits = trainer.build_synthetic_regime_splits(
        "US_2013", n_train=4, n_val=2, n_cal=2, n_eval=6, n_assets=14, seed=19
    )
    ev_sessions = splits["eval"]
    dims = splits["dims"]

    # 1. V12.7 checkpoint
    d_in_v12 = int(ev_sessions[0]["prices"].shape[-1])
    d_mac_v12 = int(ev_sessions[0]["macro"].shape[-1])
    v12_sessions = [dict(s, x=s["prices"]) for s in ev_sessions]
    m_v12 = MarsTitanV12ParetoApexNet(
        d_in=d_in_v12, d_macro=d_mac_v12, d_model=16, d_ff=32, n_layers=1
    )
    ck_v12 = tmp_path / "v12_7__test__US__moderno__s42.best.pt"
    torch.save({"model_state": m_v12.state_dict()}, ck_v12)
    ld_v12, info_v12 = master_cli.load_v13_model_from_checkpoint(ck_v12, device=dev)
    assert info_v12["checkpoint_family"] == "V12"
    p9_v12 = master_cli.run_real_input_x_perturbation(
        ld_v12, v12_sessions, market="US", device=dev, noise_sigmas=(0.05,), dropout_rates=(0.10,)
    )
    assert p9_v12["clean_baseline"]["nan_count"] == 0
    assert p9_v12["perturbations"]["input_x_gauss_5pct"]["nan_count"] == 0

    # 2. F1 & OMNI (`3MEM_M5_baseline`) super-champion checkpoints
    for cid in ("F1_super_champ", "3MEM_M5_baseline"):
        spec = trainer.resolve_champion_spec(cid, "US_2013", "US")
        m_sc, _ = trainer.build_super_champion_model(
            spec, market="US", dims=dims, hidden_dim=32, seed=42, is_cuda=False
        )
        run_d = tmp_path / cid
        run_d.mkdir()
        ck_sc = run_d / "best_model.pt"
        torch.save(m_sc.state_dict(), ck_sc)
        (run_d / "config.json").write_text(
            json.dumps(
                {
                    "champion_id": cid,
                    "market": "US",
                    "hidden_dim": 32,
                    "seed": 42,
                    "dims": dims,
                    "spec": asdict(spec),
                }
            ),
            encoding="utf-8",
        )
        ld_sc, info_sc = master_cli.load_v13_model_from_checkpoint(ck_sc, device=dev)
        assert info_sc["input_mode"] == "session_dict"
        p9_sc = master_cli.run_real_input_x_perturbation(
            ld_sc, ev_sessions, market="US", device=dev, noise_sigmas=(0.05,), dropout_rates=(0.10,)
        )
        assert p9_sc["clean_baseline"]["nan_count"] == 0
        assert p9_sc["perturbations"]["input_x_gauss_5pct"]["pred_corr_vs_clean"] < 1.0
        assert p9_sc["perturbations"]["input_x_feature_dropout_10pct"]["nan_count"] == 0

    # 3. rivals_v13 (`dlinear` window-torch + `ridge`) checkpoints
    x0, c0 = _extract_feature_and_ctx_arrays(ev_sessions[0])
    f_in = int(x0.shape[-1]) + 1
    c_in = int(c0.shape[-1])
    m_dl = build_external_baseline(
        "dlinear", input_dim=f_in, market_dim=c_in, d_model=32, max_seq_len=4, dropout=0.0
    )
    riv_dir = tmp_path / "rivals_dlinear" / "checkpoints"
    riv_dir.mkdir(parents=True)
    ck_dl = riv_dir / "best.pt"
    torch.save(
        {
            "schema": "rivals_v13_checkpoint_v1",
            "identity": {
                "rival": "dlinear",
                "market": "US",
                "lookback": 4,
                "d_model": 32,
                "dropout": 0.0,
            },
            "rival": {"model": m_dl.state_dict()},
        },
        ck_dl,
    )
    (riv_dir.parent / "receipt.json").write_text(
        json.dumps(
            {
                "model": {
                    "input_dim": f_in,
                    "market_dim": c_in,
                    "d_model": 32,
                    "dropout": 0.0,
                    "lookback": 4,
                }
            }
        ),
        encoding="utf-8",
    )
    ld_dl, info_dl = master_cli.load_v13_model_from_checkpoint(ck_dl, device=dev)
    assert info_dl["checkpoint_family"] == "rivals_v13"
    assert info_dl["arch"] == "rivals_v13:dlinear"
    p9_dl = master_cli.run_real_input_x_perturbation(
        ld_dl, ev_sessions, market="US", device=dev, noise_sigmas=(0.05,), dropout_rates=(0.10,)
    )
    assert p9_dl["clean_baseline"]["nan_count"] == 0
    assert p9_dl["perturbations"]["input_x_gauss_5pct"]["nan_count"] == 0

    # rivals_v13 ridge checkpoint
    d_tab = int(x0.shape[-1]) + int(c0.shape[-1])
    ck_rg = tmp_path / "rivals_ridge" / "checkpoints" / "ridge_fit.pt"
    ck_rg.parent.mkdir(parents=True)
    torch.save(
        {
            "schema": "rivals_v13_checkpoint_v1",
            "identity": {"rival": "ridge", "market": "US"},
            "weights": torch.linspace(-0.01, 0.01, d_tab, dtype=torch.float32),
            "intercept": 0.0005,
            "mean": torch.zeros(d_tab, dtype=torch.float32),
            "std": torch.ones(d_tab, dtype=torch.float32),
        },
        ck_rg,
    )
    ld_rg, info_rg = master_cli.load_v13_model_from_checkpoint(ck_rg, device=dev)
    assert info_rg["arch"] == "rivals_v13:ridge"
    p9_rg = master_cli.run_real_input_x_perturbation(
        ld_rg, ev_sessions, market="US", device=dev, noise_sigmas=(0.05,), dropout_rates=(0.10,)
    )
    assert p9_rg["clean_baseline"]["nan_count"] == 0


# ============================================================================
# Item 5b: Fail-Closed `--strict-all-models` 100% 44-Metric Coverage Across 3 Views
# ============================================================================


def test_strict_all_models_44metric_coverage_3views_and_fail_closed(tmp_path: Path) -> None:
    camp_dir = tmp_path / "campaign_v13" / "US"
    riv_dir = tmp_path / "rivals_v13" / "US"
    out_dir = tmp_path / "audit_out"

    cal_base = _make_synthetic_panel(
        n_sessions=36, n_assets=20, seed=71, signal_strength=0.22, mixed_crypto=True
    )
    ev_base = _make_synthetic_panel(
        n_sessions=40,
        n_assets=20,
        seed=72,
        signal_strength=0.22,
        mixed_crypto=True,
        start_day=19_300,
    )

    def _variant(
        base: dict[str, np.ndarray], s: int, scale: float, *, zero: bool = False
    ) -> dict[str, np.ndarray]:
        d = {k: v.copy() for k, v in base.items()}
        if zero:
            d["pred"] = np.zeros_like(d["pred"])
            d.pop("q", None)
            return d
        rng = np.random.default_rng(s)
        d["pred"] = (d["pred"] * scale + rng.normal(0.0, 0.002, size=d["pred"].shape)).astype(
            np.float32
        )
        return d

    # Discoverable F1, V12_7, OMNI (MARS-TITAN) + DLinear & Zero (Rivals)
    _save_canonical_npz(
        camp_dir / "f1__F1_super_champ__US__moderno__s42.npz",
        _variant(cal_base, 1, 1.0),
        _variant(ev_base, 2, 1.0),
    )
    _save_canonical_npz(
        camp_dir / "v12_7__V12_7_APEX__US__moderno__s42.npz",
        _variant(cal_base, 3, 0.9),
        _variant(ev_base, 4, 0.9),
    )
    _save_canonical_npz(
        camp_dir / "f5__MARS_OMNI__US__moderno__s42.npz",
        _variant(cal_base, 5, 1.1),
        _variant(ev_base, 6, 1.1),
    )
    _save_canonical_npz(
        riv_dir / "rivals_v13__DLinear__US__v13_moderno_2000__s42.npz",
        _variant(cal_base, 7, 0.5),
        _variant(ev_base, 8, 0.5),
    )
    _save_canonical_npz(
        riv_dir / "rivals_v13__Zero__US__v13_moderno_2000__s42.npz",
        _variant(cal_base, 9, 0.0, zero=True),
        _variant(ev_base, 10, 0.0, zero=True),
    )

    rc = master_cli.main(
        [
            "--campaign-root",
            str(camp_dir.parent),
            "--rivals-root",
            str(riv_dir.parent),
            "--out-dir",
            str(out_dir),
            "--markets",
            "US",
            "--arms",
            "moderno",
            "--workers",
            "1",
            "--strict-all-models",
        ]
    )
    assert rc == 0
    with gzip.open(out_dir / "master_38metrics_9robustness_v13_fp32.json.gz", "rt") as fh:
        payload = json.load(fh)
    cov = payload["strict_coverage_audit"]
    assert cov["passed"] is True
    assert cov["n_required_metrics"] >= 44
    assert cov["per_arm"]["US__moderno"]["views_checked"] == [
        "unified",
        "equities_only",
        "crypto_only",
    ]
    assert cov["per_arm"]["US__moderno"]["n_skipped"] == 0

    # Fail-closed check: inject a NaN metric or skipped model -> MUST fail validation!
    corrupted = json.loads(json.dumps(payload["market_arms"]))
    corrupted["US__moderno"]["our_models"][0]["metrics_42"]["var05_cc_p"] = float("nan")
    bad_cov = master_cli.validate_strict_all_models_coverage(corrupted)
    assert bad_cov["passed"] is False
    assert bad_cov["n_violations"] >= 1

    # Fail-closed CLI check: inject an unalignable NPZ (different panel) -> MUST raise RuntimeError
    ev_bad = _make_synthetic_panel(n_sessions=10, n_assets=8, seed=99, start_day=19_400)
    _save_canonical_npz(
        camp_dir / "f2__F2_bad_panel__US__moderno__s42.npz",
        cal_base,
        ev_bad,
    )
    with pytest.raises(RuntimeError, match="strict-all-models"):
        master_cli.main(
            [
                "--campaign-root",
                str(camp_dir.parent),
                "--rivals-root",
                str(riv_dir.parent),
                "--out-dir",
                str(tmp_path / "audit_out_fail"),
                "--markets",
                "US",
                "--arms",
                "moderno",
                "--workers",
                "1",
                "--strict-all-models",
            ]
        )


# ============================================================================
# Item 6: PhaseProfiler Guarded Hooks (`h2d_ms` + Stage-1 JEPA `fwd_ms`)
# ============================================================================


def test_phase_profiler_trainer_hooks_h2d_and_jepa(tmp_path: Path) -> None:
    from mars_titan.training.campaign_v13.telemetry import (
        RotatingJsonlGz,
        StepTelemetry,
        read_stream,
    )

    dev = torch.device("cpu")
    splits = trainer.build_synthetic_regime_splits(
        "US_2013", n_train=3, n_val=2, n_cal=1, n_eval=1, n_assets=10, seed=42
    )
    bw = trainer.build_blackwell_profile(precision="fp32_strict")

    # 1. Works cleanly with NO telemetry installed
    b_no_tel = trainer._session_to_dev(splits["train"][0], dev)
    assert "prices" in b_no_tel

    # 2. Records h2d_ms around `_session_to_dev` and fwd_ms around Stage-1 JEPA when active
    writer = RotatingJsonlGz(tmp_path, "steps", max_records=100)
    tel = StepTelemetry(writer, every_n_steps=1, min_tracked_elements=1)
    tel.set_context(phase="pretrain")
    dummy_model = torch.nn.Linear(4, 4)

    with tel:
        tel.attach_model(dummy_model)
        j_meta = trainer._run_causal_jepa_pretraining(
            dummy_model,
            train_s=splits["train"],
            val_s=splits["val"],
            dims=splits["dims"],
            hidden_dim=16,
            dev=dev,
            bw_profile=bw,
            featurizer=None,
            seed=42,
            min_epochs=1,
            max_epochs=1,
            patience=1,
        )
        assert j_meta["pretrain_epochs_run"] == 1
    writer.close()

    rows = read_stream(tmp_path, "steps")
    assert len(rows) >= 1
    pp = rows[0]["phase_profile"]
    assert pp["h2d_ms"] is not None and pp["h2d_ms"] >= 0.0
    assert pp["fwd_ms"] is not None and pp["fwd_ms"] > 0.0
    assert pp["bwd_ms"] is not None and pp["bwd_ms"] > 0.0
    assert pp["opt_ms"] is not None and pp["opt_ms"] >= 0.0

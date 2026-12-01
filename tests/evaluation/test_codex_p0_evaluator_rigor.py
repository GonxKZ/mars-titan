"""Regression proofs for every Codex GPT-6.2 Astra Max P0 + high-impact P1 evaluator defect.

Each test reproduces the exact counterexample published in `/tmp/codex_v14_math_eval_audit.md`
and asserts the corrected behaviour (CPU-only, deterministic, zero GPU).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import run_master_38metrics_9robustness_v13_fp32 as v13_runner
import torch
from run_v12_pareto_arena_and_gpu_train_fp32 import MarsTitanV12ParetoApexNet
from scipy import stats

from mars_titan.evaluation import granular_evaluator as ge
from mars_titan.evaluation import master_38metrics_robustness_audit_v12 as m38

CODEX_WRONG_GRID = (0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95)
LEVELS = np.asarray(ge.QUANTILE_LEVELS_9, dtype=np.float64)


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def _oracle_panel(n_sess: int = 20, n_assets: int = 50, seed: int = 7) -> dict[str, Any]:
    """Deterministic continuous oracle: y_i = sigma_i * Phi^-1(u_i) with u on an exact grid."""
    rng = np.random.default_rng(seed)
    n = n_sess * n_assets
    u = (np.arange(n, dtype=np.float64) + 0.5) / n
    rng.shuffle(u)
    sigma = rng.uniform(0.01, 0.03, size=n)
    y = sigma * stats.norm.ppf(u)
    q = sigma[:, None] * stats.norm.ppf(LEVELS)[None, :]
    pred = 0.3 * y + rng.normal(0.0, 0.01, size=n)
    return dict(
        y=y,
        pred=pred,
        q=q,
        vol=sigma,
        adv=np.full(n, 5e7),
        aid=np.tile(np.arange(n_assets, dtype=np.int64), n_sess),
        day=np.repeat(np.arange(19000, 19000 + n_sess, dtype=np.int64), n_assets),
        bounds=[(i * n_assets, (i + 1) * n_assets) for i in range(n_sess)],
    )


def _violations_from_counts(n00: int, n01: int, n10: int, n11: int) -> np.ndarray:
    """0/1 sequence (starting at 0) reproducing the requested first-order transition counts."""
    runs_len = [2] * n11 + [1] * (n01 - n11)  # n01 breach runs, n11 extra consecutive breaches
    zeros_total = n00 + n10 + 1  # zero observations (last one ends the sequence)
    n_gaps = len(runs_len) + 1
    base = zeros_total // n_gaps
    gaps = [base] * n_gaps
    gaps[-1] += zeros_total - base * n_gaps
    seq: list[int] = []
    for g, r in zip(gaps[:-1], runs_len, strict=True):
        seq.extend([0] * g)
        seq.extend([1] * r)
    seq.extend([0] * gaps[-1])
    return np.asarray(seq, dtype=bool)


def _base_m42(**over: Any) -> dict[str, Any]:
    m = {k: 0.5 for k in v13_runner.REQUIRED_44_METRICS}
    m.update(
        var05_rate=0.05,
        var05_n_violations=20,
        nan_count=0,
        quantile_crossings=0,
        quantile_levels_declared=True,
    )
    m.update(over)
    return m


# ---------------------------------------------------------------------------------------------
# P0-1: canonical 9-quantile grid, resolved by level, oracle recovers exact 80 % / 90 %
# ---------------------------------------------------------------------------------------------


def test_p0_1_oracle_recovers_exact_picp80_picp90_master_and_granular() -> None:
    pnl = _oracle_panel()
    m = m38._compute_subset_metrics(
        pred=pnl["pred"],
        y=pnl["y"],
        q=pnl["q"],
        prob_up=None,
        vol=pnl["vol"],
        adv=pnl["adv"],
        exp=None,
        aid=pnl["aid"],
        bounds=pnl["bounds"],
        market="US",
        quantile_levels=ge.QUANTILE_LEVELS_9,
    )
    assert m["picp_80"] == 0.80
    assert m["picp_90"] == 0.90
    rep = ge.evaluate_granular_six_dimensions(
        y=pnl["y"],
        pred=pnl["pred"],
        bounds=pnl["bounds"],
        quantiles=pnl["q"],
        quantile_levels=ge.QUANTILE_LEVELS_9,
        volatility=pnl["vol"],
    )
    assert rep["dim4_uncertainty"]["cov_80"] == 0.80
    assert rep["dim4_uncertainty"]["cov_90"] == 0.90


def test_p0_1_permuted_columns_resolved_by_level_and_wrong_grid_fails_closed() -> None:
    pnl = _oracle_panel()
    perm = np.array([4, 0, 8, 2, 6, 1, 7, 3, 5])
    q_perm = pnl["q"][:, perm]
    lv_perm = tuple(float(LEVELS[i]) for i in perm)
    kw = dict(
        pred=pnl["pred"],
        y=pnl["y"],
        prob_up=None,
        vol=pnl["vol"],
        adv=pnl["adv"],
        exp=None,
        aid=pnl["aid"],
        bounds=pnl["bounds"],
        market="US",
    )
    m_perm = m38._compute_subset_metrics(q=q_perm, quantile_levels=lv_perm, **kw)
    assert m_perm["picp_80"] == 0.80 and m_perm["picp_90"] == 0.90
    g_perm = ge.evaluate_granular_six_dimensions(
        y=pnl["y"],
        pred=pnl["pred"],
        bounds=pnl["bounds"],
        quantiles=q_perm,
        quantile_levels=lv_perm,
    )
    assert g_perm["dim4_uncertainty"]["cov_80"] == 0.80
    assert g_perm["dim4_uncertainty"]["cov_90"] == 0.90

    # Codex counterexample: same nine columns labelled with the aligner's old grid.
    with pytest.raises(ValueError, match="canonical"):
        m38._compute_subset_metrics(q=pnl["q"], quantile_levels=CODEX_WRONG_GRID, **kw)
    with pytest.raises(ValueError, match="canonical"):
        ge.evaluate_granular_six_dimensions(
            y=pnl["y"],
            pred=pnl["pred"],
            bounds=pnl["bounds"],
            quantiles=pnl["q"],
            quantile_levels=CODEX_WRONG_GRID,
        )
    with pytest.raises(ValueError, match="canonical"):
        m38.audit_model_full_38metrics_and_robustness(
            dict(
                pred=pnl["pred"],
                y=pnl["y"],
                q=pnl["q"],
                vol=pnl["vol"],
                adv=pnl["adv"],
                aid=pnl["aid"],
                bounds=pnl["bounds"],
                quantile_levels=CODEX_WRONG_GRID,
            ),
            market="US",
            model_id="wrong_grid",
            run_robustness=False,
        )
    # Mislabelled columns would have scored PICP80 = 0.60 / PICP90 = 0.80 (Codex's numbers).
    wrong_q80 = (pnl["y"] >= pnl["q"][:, 1]) & (pnl["y"] <= pnl["q"][:, 7])
    assert float(np.mean(wrong_q80)) == pytest.approx(0.90)  # true .05/.95 read as .10/.90
    with pytest.raises(ValueError):
        ge.validate_quantile_levels((0.1, 0.1, 0.5), canonical=None)


def test_p0_1_runner_validates_npz_grid_and_aligner_output_grid(tmp_path: Path) -> None:
    n_s, n_a = 25, 10
    n = n_s * n_a
    split = dict(
        pred=np.zeros(n, dtype=np.float32),
        y=np.zeros(n, dtype=np.float32),
        q=np.zeros((n, 9), dtype=np.float32),
        vol=np.full(n, 0.02, dtype=np.float32),
        adv=np.full(n, 5e7, dtype=np.float32),
        aid=np.tile(np.arange(n_a), n_s).astype(np.int64),
        day=np.repeat(np.arange(19000, 19000 + n_s), n_a).astype(np.int64),
        bounds=np.array([[i * n_a, (i + 1) * n_a] for i in range(n_s)], dtype=np.int64),
    )
    payload = {f"cal_{k}": v for k, v in split.items()}
    payload.update({f"ev_{k}": v for k, v in split.items()})
    payload["quantile_levels"] = np.asarray(CODEX_WRONG_GRID, dtype=np.float32)
    bad = tmp_path / "bad_grid.npz"
    np.savez(bad, **payload)
    with pytest.raises(ValueError, match="canonical"):
        v13_runner.load_and_verify_sealed_npz(bad)
    with pytest.raises(ValueError, match="canonical"):
        v13_runner._aligner_declared_quantile_levels(
            {"q": np.zeros((3, 9)), "quantile_levels": np.asarray(CODEX_WRONG_GRID)}
        )
    ok = v13_runner._aligner_declared_quantile_levels(
        {"q": np.zeros((3, 9)), "quantile_levels": np.asarray(ge.QUANTILE_LEVELS_9, np.float32)}
    )
    assert ok == pytest.approx(ge.QUANTILE_LEVELS_9)


# ---------------------------------------------------------------------------------------------
# P0-2: zero-lookahead decision-time portfolio formation
# ---------------------------------------------------------------------------------------------


def test_p0_2_codex_three_asset_weights_ignore_tomorrows_target_valid() -> None:
    pred = np.array([2.0, 0.0, -1.0])
    y = np.array([0.01, -0.02, 0.005])
    common = dict(
        pred=pred,
        y=y,
        vol=np.full(3, 0.02),
        adv=np.full(3, 5e7),
        aid=np.arange(3, dtype=np.int64),
        bounds=[(0, 3)],
        market="US",
    )
    p_all = m38._compute_session_portfolio_series(target_valid=np.ones(3, dtype=bool), **common)
    p_mut = m38._compute_session_portfolio_series(
        target_valid=np.array([False, True, True]), **common
    )
    np.testing.assert_allclose(p_all["w_all"], [0.5, -0.1, -0.4], rtol=0, atol=1e-15)
    assert np.array_equal(p_all["w_all"], p_mut["w_all"])  # bit-for-bit (0.0 diff)
    assert float(np.max(np.abs(p_all["w_all"] - p_mut["w_all"]))) == 0.0
    assert np.array_equal(p_all["turnover"], p_mut["turnover"])  # identical orders
    assert np.array_equal(p_all["cost_1x"], p_mut["cost_1x"])
    # Unresolved label: frozen weight earns the declared 0.0 return (never re-weighted).
    assert p_mut["gross"][0] == pytest.approx(-0.1 * -0.02 + -0.4 * 0.005)
    assert p_mut["unresolved_gross"][0] == pytest.approx(0.5)


def _write_v14_npz(path: Path, *, tv_ev: np.ndarray, seed: int = 3) -> None:
    rng = np.random.default_rng(seed)
    n_cal, n_ev, n_a = 30, 12, 20
    z_q = stats.norm.ppf(LEVELS)

    def _split(n_s: int, day0: int, tv: np.ndarray | None) -> dict[str, np.ndarray]:
        n = n_s * n_a
        y = rng.normal(0.0005, 0.02, size=n)
        pred = 0.3 * y + rng.normal(0.0, 0.015, size=n)
        out = dict(
            pred=pred.astype(np.float32),
            y=np.where(tv, y, 0.0).astype(np.float32) if tv is not None else y.astype(np.float32),
            q=(pred[:, None] + 0.02 * z_q[None, :]).astype(np.float32),
            vol=np.full(n, 0.02, dtype=np.float32),
            adv=np.full(n, 5e7, dtype=np.float32),
            exp=rng.normal(size=(n, 4)).astype(np.float32),
            aid=np.tile(np.arange(n_a), n_s).astype(np.int64),
            day=np.repeat(np.arange(day0, day0 + n_s), n_a).astype(np.int64),
            bounds=np.array([[i * n_a, (i + 1) * n_a] for i in range(n_s)], dtype=np.int64),
            investable=np.ones(n, dtype=bool),
        )
        out["target_valid"] = np.ones(n, dtype=bool) if tv is None else tv
        return out

    cal = _split(n_cal, 19000, None)
    ev = _split(n_ev, 19000 + n_cal + 2, tv_ev)
    payload = {f"cal_{k}": v for k, v in cal.items()}
    payload.update({f"ev_{k}": v for k, v in ev.items()})
    payload["quantile_levels"] = np.asarray(ge.QUANTILE_LEVELS_9, dtype=np.float32)
    np.savez(path, **payload)


def test_p0_2_runner_decisive_tomorrow_validity_mutation_leaves_today_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    n_ev, n_a, t_mut = 12, 20, 5
    tv_a = np.ones(n_ev * n_a, dtype=bool)
    tv_b = tv_a.copy()
    tv_b[t_mut * n_a : t_mut * n_a + 7] = False  # ONLY tomorrow's label availability changes
    pa, pb = tmp_path / "a.npz", tmp_path / "b.npz"
    _write_v14_npz(pa, tv_ev=tv_a)
    _write_v14_npz(pb, tv_ev=tv_b)

    ca, ea, _ = v13_runner.load_and_verify_sealed_npz(pa)
    cb, eb, _ = v13_runner.load_and_verify_sealed_npz(pb)
    # No eval row is dropped: identical decision-time universe.
    assert np.array_equal(ea["bounds"], eb["bounds"]) and np.array_equal(ea["aid"], eb["aid"])
    assert np.array_equal(ea["pred"], eb["pred"])
    assert int(ea["bounds"].shape[0]) == n_ev

    captured: list[dict[str, Any]] = []

    def _spy(e_dict: dict[str, Any], **_: Any) -> dict[str, Any]:
        captured.append(e_dict)
        return {"metrics_42": {"nan_count": 0}}

    monkeypatch.setattr(v13_runner, "audit_model_full_38metrics_and_robustness", _spy)
    for c_x, e_x in ((ca, ea), (cb, eb)):
        v13_runner._worker_align_and_audit(
            ("US", "OURS", "F1_test__s42", c_x, e_x, False, {}, None)
        )
    d_a, d_b = captured
    cut = (t_mut + 1) * n_a  # sessions 0..t (today and before)
    assert float(np.max(np.abs(d_a["pred"][:cut] - d_b["pred"][:cut]))) == 0.0
    assert float(np.max(np.abs(d_a["q"][:cut] - d_b["q"][:cut]))) == 0.0

    def _w(d: dict[str, Any]) -> dict[str, np.ndarray]:
        return m38._compute_session_portfolio_series(
            pred=d["pred"],
            y=d["y"],
            vol=d["vol"],
            adv=d["adv"],
            aid=d["aid"],
            bounds=d["bounds"],
            market="US",
            investable=d.get("investable"),
            target_valid=d.get("target_valid"),
        )

    w_a, w_b = _w(d_a), _w(d_b)
    assert float(np.max(np.abs(w_a["w_all"][:cut] - w_b["w_all"][:cut]))) == 0.0
    assert np.array_equal(w_a["turnover"][: t_mut + 1], w_b["turnover"][: t_mut + 1])


def test_p0_2_master_loader_and_audit_keep_every_decision_row(tmp_path: Path) -> None:
    n_ev, n_a = 12, 20
    tv = np.ones(n_ev * n_a, dtype=bool)
    tv[3 * n_a : 3 * n_a + 5] = False
    p = tmp_path / "v14.npz"
    _write_v14_npz(p, tv_ev=tv)
    arr = m38.load_canonical_eval_arrays(p)
    assert len(arr["pred"]) == n_ev * n_a and np.array_equal(arr["target_valid"], tv)
    aud = m38.audit_model_full_38metrics_and_robustness(
        arr, market="US", model_id="x", run_robustness=False
    )
    m = aud["metrics_42"]
    assert m["n_decision_rows"] == n_ev * n_a
    assert m["n_target_invalid_rows"] == 5
    assert m["n_obs"] == n_ev * n_a - 5


# ---------------------------------------------------------------------------------------------
# P0-3: fail-closed strict coverage + canonical ground-truth parity + raw NaN preservation
# ---------------------------------------------------------------------------------------------


def test_p0_3_strict_coverage_rejects_empty_and_enforces_roster() -> None:
    assert v13_runner.validate_strict_all_models_coverage({}, {})["passed"] is False
    assert v13_runner.validate_strict_all_models_coverage({})["passed"] is False
    good = {
        "US__moderno": {
            "market": "US",
            "arm": "moderno",
            "our_models": [{"model_id": "F1__s42", "metrics_42": _base_m42()}],
            "external_rivals": [{"model_id": "LightGBM", "metrics_42": _base_m42()}],
        }
    }
    assert v13_runner.validate_strict_all_models_coverage(good)["passed"] is True
    roster_ok = {"US__moderno": ["F1__s42", "LightGBM"]}
    assert v13_runner.validate_strict_all_models_coverage(good, expected_roster=roster_ok)["passed"]
    roster_bad = {"US__moderno": ["F1__s42", "LightGBM", "MASTER_Official"], "CN__moderno": ["x"]}
    res = v13_runner.validate_strict_all_models_coverage(good, expected_roster=roster_bad)
    assert res["passed"] is False and res["n_violations"] >= 2
    empty_arm = {"US__moderno": {"market": "US", "arm": "moderno", "our_models": []}}
    assert v13_runner.validate_strict_all_models_coverage(empty_arm)["passed"] is False
    assert (
        v13_runner.validate_strict_all_models_coverage(good, required_metrics=())["passed"] is False
    )
    # NaN VaR p-value accepted ONLY when explicitly declared untestable.
    nan_decl = _base_m42(var05_christoffersen_p=float("nan"), var05_chr_testable=False)
    nan_silent = _base_m42(var05_christoffersen_p=float("nan"))
    for m42, expected in ((nan_decl, True), (nan_silent, False)):
        arm = {
            "US__moderno": {
                **good["US__moderno"],
                "our_models": [{"model_id": "F", "metrics_42": m42}],
            }
        }
        assert v13_runner.validate_strict_all_models_coverage(arm)["passed"] is expected


def _ref_ev(n_s: int = 4, n_a: int = 6) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1)
    n = n_s * n_a
    return dict(
        pred=rng.normal(size=n),
        y=rng.normal(0, 0.02, size=n),
        vol=np.full(n, 0.02),
        adv=np.full(n, 5e7),
        exp=rng.normal(size=(n, 3)),
        aid=np.tile(np.arange(n_a), n_s).astype(np.int64),
        day=np.repeat(np.arange(19000, 19000 + n_s), n_a).astype(np.int64),
        bounds=np.array([[i * n_a, (i + 1) * n_a] for i in range(n_s)], dtype=np.int64),
        investable=np.ones(n, dtype=bool),
        is_crypto=np.zeros(n, dtype=bool),
        target_valid=np.ones(n, dtype=bool),
    )


@pytest.mark.parametrize(
    ("field", "mutate"),
    [
        ("y", lambda a: a + 1e-3),
        ("vol", lambda a: a * 1.5),
        ("adv", lambda a: a * 0.5),
        ("exp", lambda a: a + 0.1),
        ("investable", lambda a: ~a),
        ("is_crypto", lambda a: ~a),
        ("target_valid", lambda a: np.r_[~a[:1], a[1:]]),
        ("quantile_levels", lambda _: np.asarray(CODEX_WRONG_GRID, dtype=np.float64)),
    ],
)
def test_p0_3_alignment_checks_ground_truth_values_not_shapes(field: str, mutate: Any) -> None:
    ref = _ref_ev()
    ref["quantile_levels"] = np.asarray(ge.QUANTILE_LEVELS_9, dtype=np.float64)
    cand = {k: np.asarray(v).copy() for k, v in ref.items()}
    cand["pred"] = cand["pred"] * 2.0  # forecasts may differ freely
    ok = v13_runner._align_ev_to_ref({k: v.copy() for k, v in cand.items()}, ref)
    assert ok is not None
    cand[field] = mutate(cand[field])
    reasons: list[str] = []
    assert v13_runner._align_ev_to_ref(cand, ref, reasons) is None
    assert f"{field}_mismatch" in reasons


def test_p0_3_raw_producer_nan_counts_survive_sanitization(tmp_path: Path) -> None:
    n_ev, n_a = 12, 20
    p = tmp_path / "nan.npz"
    _write_v14_npz(p, tv_ev=np.ones(n_ev * n_a, dtype=bool))
    with np.load(p) as z:
        d = {k: z[k] for k in z.files}
    d["ev_pred"] = d["ev_pred"].copy()
    d["ev_pred"][[3, 17]] = np.nan
    d["ev_raw_nan_count"] = np.asarray(4, dtype=np.int64)
    np.savez(p, **d)
    _, ev, meta = v13_runner.load_and_verify_sealed_npz(p)
    assert meta["nan_ev"] == 2 + 4
    e_dict = v13_runner._eval_dict_from_aligned(
        ev, {"pred": ev["pred"]}, raw_nan_count=int(meta["nan_ev"]), passthrough_raw=True
    )
    assert np.all(np.isfinite(e_dict["pred"]))  # sanitized for scoring ...
    assert (
        e_dict["nan_count"] == 6
    )  # ... producer + loader raw counts preserved without double-count
    e_dict_al = v13_runner._eval_dict_from_aligned(
        ev,
        {"pred": np.zeros_like(ev["pred"])},
        raw_nan_count=int(meta["nan_ev"]),
        passthrough_raw=False,
    )
    assert e_dict_al["nan_count"] == 6 and e_dict_al["aligned_nan_count"] == 0
    struct = v13_runner.validate_panel_structure(ev)
    assert struct == []
    broken = dict(ev, aid=np.zeros_like(ev["aid"]))
    assert any("duplicated" in s for s in v13_runner.validate_panel_structure(broken))


# ---------------------------------------------------------------------------------------------
# P0-4: cash portfolio never becomes 1/N long in VaR05
# ---------------------------------------------------------------------------------------------


def test_p0_4_cash_day_is_not_a_long_book_in_var05() -> None:
    n_s, n_a = 60, 10
    rng = np.random.default_rng(5)
    n = n_s * n_a
    y = rng.normal(0.0, 0.01, size=n)
    y[30 * n_a : 31 * n_a] = -0.10  # every asset loses 10 % on session 30
    q = 0.01 * stats.norm.ppf(LEVELS)[None, :] * np.ones((n, 1))
    w = rng.normal(size=n)
    bounds = [(i * n_a, (i + 1) * n_a) for i in range(n_s)]
    for lo, hi in bounds:
        w[lo:hi] -= w[lo:hi].mean()
        w[lo:hi] /= np.abs(w[lo:hi]).sum()
    w[30 * n_a : 31 * n_a] = 0.0  # zero-signal / all-ineligible => cash
    costs = np.full(n_s, 1e-4)
    costs[30] = 7e-4  # liquidation cost when moving to cash
    diag: dict[str, Any] = {}
    viol, _, _ = ge._compute_portfolio_var05_backtest(
        y_arr=y,
        q05=q[:, 1],
        q50=q[:, 4],
        q95=q[:, 7],
        w_all=w,
        bounds=bounds,
        exposures=None,
        factor_cov=None,
        var_cov_mode="causal_corr_ewma",
        var_ewma_decay=0.94,
        session_costs=costs,
        diagnostics=diag,
    )
    assert diag["n_cash_sessions"] == 1 and diag["n_risk_bearing_sessions"] == n_s - 1
    assert len(viol) == n_s - 1  # the deterministic cash atom is not a Bernoulli(5 %) trial
    assert 30 not in set(diag["risk_bearing_session_idx"].tolist())
    np.testing.assert_allclose(diag["cash_session_net_returns"], [-7e-4])  # == economics net

    # Zero control: an all-cash book has ZERO risk-bearing sessions -> VaR unavailable, not 1/N.
    pnl = _oracle_panel(n_sess=12, n_assets=10)
    m = m38._compute_subset_metrics(
        pred=np.zeros_like(pnl["pred"]),
        y=pnl["y"],
        q=pnl["q"],
        prob_up=None,
        vol=pnl["vol"],
        adv=pnl["adv"],
        exp=None,
        aid=pnl["aid"],
        bounds=pnl["bounds"],
        market="US",
    )
    assert m["var05_n_risk_bearing_sessions"] == 0
    assert m["var05_kupiec_testable"] is False and math.isnan(m["var05_rate"])
    assert m["var05_cc_pass"] is False


# ---------------------------------------------------------------------------------------------
# P0-5: unrounded FP64 CC decision (426-session witness) + empty transition rows
# ---------------------------------------------------------------------------------------------


def test_p0_5_codex_426_session_witness_fails_in_tests_and_scoreboard() -> None:
    viol = _violations_from_counts(361, 31, 31, 2)
    assert viol.size == 426 and int(viol.sum()) == 33
    cc = ge.christoffersen_conditional_coverage_test(viol, 0.05)
    assert (cc["n00"], cc["n01"], cc["n10"], cc["n11"]) == (361, 31, 31, 2)
    assert cc["p_value"] == pytest.approx(0.0499988866107672, abs=1e-12)
    assert cc["p_value"] < 0.05 and cc["passed"] == 0.0 and cc["testable"] == 1.0
    assert round(cc["p_value"], 5) == 0.05  # the old display rounding would have flipped it

    ours = {
        "model_id": "OURS",
        "metrics_42": _base_m42(
            var05_rate=33 / 426,
            var05_n_violations=33,
            var05_cc_p=float(cc["p_value"]),
            var05_cc_pass=bool(cc["passed"] >= 0.5),
            var05_cc_testable=True,
        ),
    }
    riv = {
        "model_id": "RIVAL",
        "metrics_42": _base_m42(var05_cc_p=0.40, var05_cc_pass=True, var05_cc_testable=True),
    }
    sb = m38.build_sota_dominance_scoreboard(our_audits=[ours], rival_audits=[riv])
    assert sb["per_metric"]["var05_cc_p"]["our_passed"] is False
    assert sb["per_metric"]["var05_cc_p"]["status"] == "LOSS"
    # Even without the carried Boolean, the unrounded p-value alone must fail the gate.
    ours_p_only = {"model_id": "OURS", "metrics_42": dict(ours["metrics_42"])}
    ours_p_only["metrics_42"].pop("var05_cc_pass")
    sb2 = m38.build_sota_dominance_scoreboard(our_audits=[ours_p_only], rival_audits=[riv])
    assert sb2["per_metric"]["var05_cc_p"]["our_passed"] is False


def test_p0_5_empty_transition_row_is_untestable_never_p_one() -> None:
    v = np.r_[np.zeros(19, dtype=bool), True]  # 19 non-breaches then one breach
    ind = ge.christoffersen_independence_test(v)
    assert ind["testable"] == 0.0 and math.isnan(ind["p_value"])
    assert (ind["n10"], ind["n11"]) == (0, 0)
    cc = ge.christoffersen_conditional_coverage_test(v, 0.05)
    assert cc["testable"] == 0.0 and math.isnan(cc["p_value"]) and cc["passed"] == 0.0
    # Boundary likelihood with n11 = 0 uses 0*log(0) = 0 exactly (finite LR, no eps clipping).
    v2 = np.zeros(100, dtype=bool)
    v2[[10, 40, 70]] = True
    ind2 = ge.christoffersen_independence_test(v2)
    assert ind2["testable"] == 1.0 and ind2["n11"] == 0 and math.isfinite(ind2["lr_ind"])
    pi = 3 / 99
    pi0 = 3 / 96
    ll_ind = 96 * math.log(1 - pi) + 3 * math.log(pi)
    ll_dep = 93 * math.log(1 - pi0) + 3 * math.log(pi0)  # n10 * log(1 - 0) = 0, n11*log(0) = 0
    assert ind2["lr_ind"] == pytest.approx(-2.0 * (ll_ind - ll_dep), rel=1e-12)


def test_p0_5_master_metrics_carry_unrounded_p_counts_and_decision() -> None:
    pnl = _oracle_panel(n_sess=40, n_assets=20)
    m = m38._compute_subset_metrics(
        pred=pnl["pred"],
        y=pnl["y"],
        q=pnl["q"],
        prob_up=None,
        vol=pnl["vol"],
        adv=pnl["adv"],
        exp=None,
        aid=pnl["aid"],
        bounds=pnl["bounds"],
        market="US",
    )
    for k in ("var05_n00", "var05_n01", "var05_n10", "var05_n11"):
        assert isinstance(m[k], int)
    assert m["var05_n00"] + m["var05_n01"] + m["var05_n10"] + m["var05_n11"] == (
        m["var05_n_risk_bearing_sessions"] - 1
    )
    viol_cnt = m["var05_n01"] + m["var05_n11"]
    assert viol_cnt <= m["var05_n_violations"]
    assert isinstance(m["var05_cc_pass"], bool)
    if math.isfinite(m["var05_cc_p"]):
        assert m["var05_cc_pass"] is bool(m["var05_cc_p"] >= 0.05 and m["var05_n_violations"] > 0)


# ---------------------------------------------------------------------------------------------
# High-impact P1 fixes
# ---------------------------------------------------------------------------------------------


def _econ(r: np.ndarray) -> dict[str, Any]:
    z = np.zeros_like(r)
    return m38._econ_metrics_from_returns(r, r, r, r, z, z, z, periods_per_year=252.0)


def test_p1_expectancy_is_exact_mean() -> None:
    e = _econ(np.array([0.01, 0.0, -0.01]))
    assert e["expectancy_bps"] == 0.0  # not -33.33 bps


def test_p1_wealth_curve_exact_compounding_and_explicit_insolvency() -> None:
    r = np.array([0.10, -0.20, 0.05, 1.0])
    curve = ge.compound_wealth_curve(r)
    np.testing.assert_allclose(curve, np.r_[1.0, np.cumprod(1.0 + r)], rtol=1e-14)
    ruin = ge.compound_wealth_curve(np.array([0.10, -1.0, 0.50]))
    assert ruin[2] == 0.0 and ruin[3] == 0.0  # absorbed: no 5 % left to compound
    e_ruin = _econ(np.array([0.01, -1.0, 0.5, 0.2]))
    assert e_ruin["cagr"] == -1.0 and e_ruin["max_drawdown"] == 1.0 and e_ruin["insolvent"]
    e_big = _econ(np.array([0.01, 6.0, -0.01]))  # no +500 % upper clip either
    assert e_big["net_return_cum"] == pytest.approx(1.01 * 7.0 * 0.99 - 1.0, rel=1e-12)
    rng = np.random.default_rng(3)
    n = 30 * 10
    rep = ge.evaluate_granular_six_dimensions(
        y=rng.normal(0, 0.01, size=n),
        pred=rng.normal(size=n),
        bounds=[(i * 10, (i + 1) * 10) for i in range(30)],
        portfolio_weights=np.full(n, 0.1),
    )
    assert rep["dim6_economics"]["insolvent_1x"] is False


def test_p1_dsr_internal_trial_sharpes_not_double_annualized() -> None:
    rng = np.random.default_rng(11)
    n_s, n_a = 160, 12
    n = n_s * n_a
    y = rng.normal(0.0, 0.01, size=n)
    pred = 0.2 * y + rng.normal(0, 0.01, size=n)
    bounds = [(i * n_a, (i + 1) * n_a) for i in range(n_s)]
    mat = rng.normal(0.0004, 0.01, size=(n_s, 6))
    kw = dict(y=y, pred=pred, bounds=bounds, trial_returns_matrix=mat, n_trials=6)
    r_false = ge.evaluate_granular_six_dimensions(trial_sharpes_annualized=False, **kw)
    r_true = ge.evaluate_granular_six_dimensions(trial_sharpes_annualized=True, **kw)
    d_f, d_t = r_false["dim6_economics"], r_true["dim6_economics"]
    assert d_t["dsr"] == d_f["dsr"]
    assert d_t["dsr_sr_std_used"] == d_f["dsr_sr_std_used"]
    assert d_t["dsr_trial_sharpes_annualized"] is False
    session_srs = mat.mean(axis=0) / mat.std(axis=0, ddof=1)
    assert d_f["dsr_sr_std_used"] == pytest.approx(float(np.std(session_srs, ddof=1)), rel=1e-12)


def test_p1_cscv_pbo_tie_averaging_codex_12_day_swap_witness() -> None:
    a = np.array([-0.01, 0.01] * 3 + [0.0, 0.02] * 3)
    b = np.array([-0.01, 0.01] * 3 + [0.01, 0.03] * 3)
    ab = ge.cscv_pbo(np.column_stack([a, b]), n_blocks=2, purge_sessions=1, embargo_sessions=1)
    ba = ge.cscv_pbo(np.column_stack([b, a]), n_blocks=2, purge_sessions=1, embargo_sessions=1)
    assert ab["n_splits"] == 2 and ba["n_splits"] == 2
    assert ab["pbo"] == ba["pbo"] == 0.5  # Codex saw 0.75 vs 0.25 under argmax tie-breaking
    assert ab["logit_median"] == pytest.approx(ba["logit_median"], abs=1e-15)
    short = ge.cscv_pbo(np.column_stack([a[:5], b[:5]]), n_blocks=2)
    assert short["available"] == 0.0 and math.isnan(short["pbo"])


def test_p1_no_full_eval_peeking_in_prob_adv_vol_fallbacks() -> None:
    rng = np.random.default_rng(9)
    p1 = rng.normal(0, 0.01, size=50)
    b1 = [(0, 25), (25, 50)]
    p2 = np.r_[p1, rng.normal(0, 0.5, size=25)]  # append a wildly scaled FUTURE session
    b2 = b1 + [(50, 75)]
    pr1 = ge.causal_probability_fallback(p1, b1)
    pr2 = ge.causal_probability_fallback(p2, b2)
    assert np.array_equal(pr1, pr2[:50])
    assert ge.causal_probability_fallback(np.zeros(4), [(0, 4)])[0] == 0.5
    adv1 = np.full(50, 5e7)
    adv2 = np.r_[adv1, np.full(25, 15.0)]  # future session in log-ADV units
    assert np.array_equal(
        ge._normalize_adv_usd(adv1, 50, b1), ge._normalize_adv_usd(adv2, 75, b2)[:50]
    )
    v1 = np.full(50, 0.02)
    v2 = np.r_[v1, np.full(25, 1.5)]  # future session in z-score units
    assert np.array_equal(m38._normalize_vol(v1, 50, b1), m38._normalize_vol(v2, 75, b2)[:50])
    pnl = _oracle_panel(n_sess=6, n_assets=10)
    bad_prob = np.full(len(pnl["y"]), 0.5)
    bad_prob[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        m38._compute_subset_metrics(
            pred=pnl["pred"],
            y=pnl["y"],
            q=None,
            prob_up=bad_prob,
            vol=pnl["vol"],
            adv=pnl["adv"],
            exp=None,
            aid=pnl["aid"],
            bounds=pnl["bounds"],
            market="US",
        )


def _flat_sessions(d_in: int, d_macro: int, n_s: int, day0: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for s in range(n_s):
        n_a = 16
        y = rng.normal(0.0, 0.02, size=(n_a, 1)).astype(np.float32)
        tvm = np.ones(n_a, dtype=bool)
        tvm[:3] = False  # padded / invalid targets
        y[:3] = np.nan
        out.append(
            {
                "day_int": torch.tensor(day0 + s, dtype=torch.int64),
                "x": torch.from_numpy(rng.normal(size=(n_a, d_in)).astype(np.float32)),
                "macro": torch.from_numpy(rng.normal(size=(n_a, d_macro)).astype(np.float32)),
                "target_returns": torch.from_numpy(y),
                "target_valid_mask": torch.from_numpy(tvm),
                "realized_vol": torch.full((n_a,), 0.02),
                "adv_usd": torch.full((n_a,), 5e7),
                "asset_ids": torch.arange(n_a, dtype=torch.int64),
            }
        )
    return out


def test_p1_protocol_9b_pre_heads_replay_fidelity_and_scorer(tmp_path: Path) -> None:
    torch.manual_seed(0)
    d_in, d_macro = 12, 4
    model = MarsTitanV12ParetoApexNet(
        d_in=d_in,
        d_macro=d_macro,
        d_model=32,
        d_ff=64,
        n_layers=1,
        pre_scale_align=True,
        pre_proper_prob_head=True,
    )
    with torch.no_grad():
        model.head.g_cal.fill_(1.7)  # non-identity calibration => y_cal != y_hat
    ckpt = tmp_path / "v12_7__PRE__US__v13_moderno_2000__s42.best.pt"
    torch.save(model.state_dict(), ckpt)
    reloaded, info = v13_runner.load_v13_model_from_checkpoint(ckpt, device=torch.device("cpu"))
    assert info["pre_scale_align"] is True and info["pre_proper_prob_head"] is True

    sess = _flat_sessions(d_in, d_macro, 8, 19500, seed=4)
    x0, m0 = v13_runner._extract_input_x_and_macro(sess[0], torch.device("cpu"))
    with torch.no_grad():
        out = model(x0, macro=m0)
        p_dep = v13_runner._model_forward_pred(reloaded, x0, m0, sess[0], None)
    assert torch.allclose(p_dep, out["y_cal"]) and not torch.allclose(p_dep, out["y_hat"])

    res = v13_runner.run_real_input_x_perturbation(
        reloaded,
        sess,
        market="US",
        device=torch.device("cpu"),
        noise_sigmas=(0.05,),
        dropout_rates=(0.10,),
    )
    assert res["n_scored_obs"] == 8 * 13  # padded invalid targets excluded from the scorer
    assert res["clean_baseline"]["nan_count"] == 0
    assert res["perturbations_interpretable"] is None

    # Archived PRE forecasts: exact reproduction verifies; a different forecast does not.
    with torch.no_grad():
        arch_pred = np.concatenate(
            [
                v13_runner._model_forward_pred(
                    reloaded,
                    *v13_runner._extract_input_x_and_macro(s, torch.device("cpu")),
                    s,
                    None,
                ).numpy()
                for s in sess
            ]
        )
    days = np.concatenate([np.full(16, 19500 + i) for i in range(8)])
    aids = np.tile(np.arange(16), 8)
    ok = v13_runner.run_real_input_x_perturbation(
        reloaded,
        sess,
        market="US",
        device=torch.device("cpu"),
        noise_sigmas=(0.05,),
        dropout_rates=(),
        archived_pre=(days, aids, arch_pred),
    )
    assert ok["clean_replay_vs_archived_pre"]["verified"] is True
    assert ok["perturbations_interpretable"] is True
    bad = v13_runner.run_real_input_x_perturbation(
        reloaded,
        sess,
        market="US",
        device=torch.device("cpu"),
        noise_sigmas=(0.05,),
        dropout_rates=(),
        archived_pre=(days, aids, np.random.default_rng(0).normal(size=arch_pred.shape)),
    )
    assert bad["perturbations_interpretable"] is False

    # Chronology is validated before any state update; warmup must precede eval.
    with pytest.raises(ValueError, match="precede"):
        v13_runner.run_real_input_x_perturbation(
            reloaded,
            sess,
            market="US",
            device=torch.device("cpu"),
            warmup_sessions=_flat_sessions(d_in, d_macro, 2, 19505, seed=1),
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        v13_runner.run_real_input_x_perturbation(
            reloaded, sess[::-1], market="US", device=torch.device("cpu")
        )
    single = v13_runner._perturb_feature_tensor(
        torch.ones((1, 1)),
        noise_sigma=0.1,
        drop_rate=0.0,
        gen=torch.Generator().manual_seed(0),
        device=torch.device("cpu"),
    )
    assert torch.isfinite(single).all()  # population SD for singleton inputs (never NaN)

    # Contradictory declared flags vs state_dict fail closed.
    plain = MarsTitanV12ParetoApexNet(d_in=d_in, d_macro=d_macro, d_model=32, d_ff=64, n_layers=1)
    ck2 = tmp_path / "plain.pt"
    torch.save(
        {"model_state_dict": plain.state_dict(), "model_cfg": {"pre_scale_align": True}}, ck2
    )
    with pytest.raises(ValueError, match="contradicts"):
        v13_runner.load_v13_model_from_checkpoint(ck2, device=torch.device("cpu"))


def test_p1_official_master_requires_train_fitted_scaler(tmp_path: Path) -> None:
    from mars_titan.models.rivals_v13.data import RobustScaler

    ckpt = tmp_path / "run" / "checkpoints" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="RobustScaler"):
        v13_runner._load_rival_train_scaler(ckpt, "master_official")
    sc = RobustScaler(
        np.zeros(3, np.float32),
        np.full(3, 2.0, np.float32),
        np.zeros(2, np.float32),
        np.ones(2, np.float32),
        3.0,
        4,
        40,
    )
    torch.save(sc.state(), tmp_path / "run" / "scaler.pt")
    loaded = v13_runner._load_rival_train_scaler(ckpt, "master_official")
    assert loaded is not None
    np.testing.assert_allclose(
        loaded.transform_x(np.array([[4.0, -20.0, 1.0]])), [[2.0, -3.0, 0.5]]
    )


def test_p0_2_granular_evaluator_target_valid_preserves_decision_weights_and_pit_atom() -> None:
    # 1. Granular evaluator with target_valid keeps frozen decision-time weights & turnover
    pnl = _oracle_panel(n_sess=10, n_assets=12, seed=42)
    tv_all = np.ones(len(pnl["y"]), dtype=bool)
    tv_mut = tv_all.copy()
    tv_mut[0:3] = False  # invalidate first 3 labels on session 0 (their realized return -> 0.0)
    rep_all = ge.evaluate_granular_six_dimensions(
        y=pnl["y"],
        pred=pnl["pred"],
        bounds=pnl["bounds"],
        quantiles=pnl["q"],
        volatility=pnl["vol"],
        liquidity=pnl["adv"],
        asset_ids=pnl["aid"],
        target_valid=tv_all,
    )
    rep_mut = ge.evaluate_granular_six_dimensions(
        y=pnl["y"],
        pred=pnl["pred"],
        bounds=pnl["bounds"],
        quantiles=pnl["q"],
        volatility=pnl["vol"],
        liquidity=pnl["adv"],
        asset_ids=pnl["aid"],
        target_valid=tv_mut,
    )
    # Turnover & transaction costs depend strictly on decision-time weights -> 0.0 diff!
    assert rep_all["dim6_economics"]["turnover_mean"] == rep_mut["dim6_economics"]["turnover_mean"]
    assert (
        rep_all["dim6_economics"]["linear_cost_bps"] == rep_mut["dim6_economics"]["linear_cost_bps"]
    )
    assert (
        rep_all["dim6_economics"]["impact_cost_bps"] == rep_mut["dim6_economics"]["impact_cost_bps"]
    )

    # 2. Randomized PIT on a Dirac-delta atom (all quantiles == y == 0) spans [0, 1] uniformly
    q_atom = np.zeros((2000, 9), dtype=np.float64)
    y_atom = np.zeros(2000, dtype=np.float64)
    pit = ge._randomized_quantile_pit(q_atom, y_atom, ge.QUANTILE_LEVELS_9, seed=7)
    assert float(pit.min()) < 0.05 and float(pit.max()) > 0.95
    assert abs(float(pit.mean()) - 0.5) < 0.03


def test_p1_protocol_9b_v12_6_warmup_25_sessions_and_single_keyed_macro_alias(
    tmp_path: Path,
) -> None:
    from mars_titan.models.mmarrs.dual_path_orthogonal_symplectic_v12_6 import (
        OrthogonalDualPathSymplecticNet,
    )
    from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import CompletePScalingLawConfig

    torch.manual_seed(17)
    d_p, d_m = 6, 4
    d_in = d_p + d_m  # prices + macro concatenated by _extract_session_x
    cfg = CompletePScalingLawConfig(
        d_model=16,
        d_ff_shared=16,
        d_ff_expert=16,
        n_layers=1,
        n_loops=2,
        n_shared_experts=1,
        n_routed_experts=4,
        top_k=2,
        use_symplectic_loop=True,
        use_fisher_shrinkage=True,
    )
    model = OrthogonalDualPathSymplecticNet(d_in=d_in, d_macro=d_m, cfg=cfg, d_mem_proj=8)
    model.deep_trunk.head.enable_pre_calibration(pre_scale_align=True, pre_proper_prob_head=True)
    with torch.no_grad():
        model.deep_trunk.head.g_cal.fill_(1.5)
    ckpt = tmp_path / "v12_6__DUALPATH__US__v13_moderno_2000__s42.best.pt"
    torch.save(model.state_dict(), ckpt)

    reloaded, info = v13_runner.load_v13_model_from_checkpoint(ckpt, device=torch.device("cpu"))
    assert info["arch"] == "OrthogonalDualPathSymplecticNet"
    assert info["pre_scale_align"] is True and info["pre_proper_prob_head"] is True
    assert info["memory_warmup_sessions"] == 25

    rng = np.random.default_rng(99)
    n_a = 10

    def _raw_sess(day: int) -> dict[str, torch.Tensor]:
        return {
            "day_int": torch.tensor(day, dtype=torch.int64),
            "prices": torch.from_numpy(rng.normal(size=(n_a, d_p)).astype(np.float32)),
            "macro": torch.from_numpy(rng.normal(size=(n_a, d_m)).astype(np.float32)),
            "target_returns": torch.from_numpy(
                rng.normal(0, 0.02, size=(n_a, 1)).astype(np.float32)
            ),
            "realized_vol": torch.full((n_a,), 0.02),
            "adv_usd": torch.full((n_a,), 5e7),
            "asset_ids": torch.arange(n_a, dtype=torch.int64),
        }

    warm_sess = [_raw_sess(19400 + i) for i in range(28)]  # > 25 prior sessions -> last 25 used
    eval_sess = [_raw_sess(19500 + i) for i in range(6)]

    # Single keyed perturbation: macro slice inside concatenated X MUST equal separate macro arg!
    gen = torch.Generator(device="cpu").manual_seed(123)
    x_p, mac_p = v13_runner._extract_input_x_and_macro(
        eval_sess[0], torch.device("cpu"), noise_sigma=0.25, drop_rate=0.20, gen=gen
    )
    assert mac_p is not None
    assert torch.equal(x_p[:, d_p : d_p + d_m], mac_p)

    # Exact clean replay with 25-session warmup reproduces canonical V12.6 bank inference (corr==1)
    model.eval()
    bank = model.init_memory_bank()
    head_dp = model.deep_trunk.head
    expected_preds = []
    with torch.no_grad():
        for s in warm_sess[-25:]:
            xw, mw = v13_runner._extract_input_x_and_macro(s, torch.device("cpu"))
            _ = model(xw, macro=mw, asset_ids=s["asset_ids"], mem_bank=bank)
        for s in eval_sess:
            xe, me = v13_runner._extract_input_x_and_macro(s, torch.device("cpu"))
            out = head_dp.apply_post_head_pre_calibration(
                model(xe, macro=me, asset_ids=s["asset_ids"], mem_bank=bank)
            )
            expected_preds.append(out["y_cal"].numpy())
    arch_pred = np.concatenate(expected_preds)
    arch_days = np.concatenate([np.full(n_a, 19500 + i) for i in range(6)])
    arch_aids = np.tile(np.arange(n_a), 6)

    res = v13_runner.run_real_input_x_perturbation(
        reloaded,
        eval_sess,
        market="US",
        device=torch.device("cpu"),
        noise_sigmas=(0.10,),
        dropout_rates=(),
        warmup_sessions=warm_sess,
        archived_pre=(arch_days, arch_aids, arch_pred),
    )
    assert res["n_warmup_sessions"] == 25
    assert res["clean_replay_vs_archived_pre"]["verified"] is True
    assert res["clean_replay_vs_archived_pre"]["max_abs_diff_vs_archived_pre"] == pytest.approx(
        0.0, abs=1e-6
    )
    assert res["perturbations_interpretable"] is True


def test_p0_3_and_p0_5_malformed_masks_fail_closed_and_both_empty_rows_untestable() -> None:
    for bad in (
        np.array([0.0, np.nan, 1.0]),
        np.array([0.0, 0.5, 1.0]),
        np.array([0, 2, 1]),
        np.ones(2, dtype=bool),
    ):
        with pytest.raises(ValueError, match="fail-closed"):
            ge.validate_bool_mask(bad, 3, name="investable")
    # Both empty transition rows fail closed as untestable: n10 + n11 == 0 and n00 + n01 == 0
    for v_emp in (
        np.r_[np.zeros(19, dtype=bool), True],  # n10 + n11 == 0
        np.r_[np.ones(19, dtype=bool), False],  # n00 + n01 == 0
    ):
        ind_e = ge.christoffersen_independence_test(v_emp)
        cc_e = ge.christoffersen_conditional_coverage_test(v_emp, 0.05)
        assert ind_e["testable"] == 0.0 and math.isnan(ind_e["p_value"])
        assert cc_e["testable"] == 0.0 and math.isnan(cc_e["p_value"]) and cc_e["passed"] == 0.0


def test_audit_1305_p0_saved_post_npz_preserves_target_valid_and_roundtrips(tmp_path: Path) -> None:
    n_ev, n_a = 12, 20
    tv_ev = np.ones(n_ev * n_a, dtype=bool)
    tv_ev[: n_a // 2] = False
    tv_ev[-n_a:] = False  # final all-unresolved session like 2023-12-29
    pre_p = tmp_path / "pre.npz"
    post_p = tmp_path / "post_aligned.npz"
    _write_v14_npz(pre_p, tv_ev=tv_ev, seed=19)

    cal, ev, meta = v13_runner.load_and_verify_sealed_npz(pre_p)
    assert meta["nan_ev"] == 0
    v13_runner._worker_align_and_audit(
        ("US", "MARS_TITAN_MODEL", "F1_rt__s42", cal, ev, False, {}, str(post_p))
    )
    assert post_p.is_file()
    with np.load(post_p, allow_pickle=False) as z:
        assert "ev_target_valid" in z.files
        assert np.array_equal(np.asarray(z["ev_target_valid"], dtype=bool), tv_ev)
        assert bool(np.all(np.isfinite(z["ev_y"])))

    _, ev_rt, meta_rt = v13_runner.load_and_verify_sealed_npz(post_p)
    assert meta_rt["nan_ev"] == 0
    assert np.array_equal(ev_rt["target_valid"], tv_ev)

    can = m38.load_canonical_eval_arrays(post_p)
    assert can["nan_count"] == 0
    assert np.array_equal(can["target_valid"], tv_ev)
    aud = m38.audit_model_full_38metrics_and_robustness(
        can, market="US", model_id="F1_rt__s42", run_robustness=False
    )
    assert aud["metrics_42"]["n_target_invalid_rows"] == int((~tv_ev).sum())
    assert aud["metrics_42"]["n_obs"] == int(tv_ev.sum())


def test_audit_1305_p1_all_unresolved_session_excluded_from_var05_trials() -> None:
    n_s, n_a = 25, 10
    pnl = _oracle_panel(n_sess=n_s, n_assets=n_a, seed=31)
    tv = np.ones(n_s * n_a, dtype=bool)
    tv[(n_s - 1) * n_a :] = False  # 2023-12-29 witness: 0/N valid on final session
    y_with_unres = np.where(tv, pnl["y"], 0.0)
    m = m38._compute_subset_metrics(
        pred=pnl["pred"],
        y=y_with_unres,
        q=pnl["q"],
        prob_up=None,
        vol=pnl["vol"],
        adv=pnl["adv"],
        exp=None,
        aid=pnl["aid"],
        bounds=pnl["bounds"],
        market="US",
        target_valid=tv,
        quantile_levels=ge.QUANTILE_LEVELS_9,
    )
    assert m["var05_n_risk_bearing_sessions"] == n_s - 1
    assert m["var05_n_unresolved_sessions"] == 1
    assert m["var05_n00"] + m["var05_n01"] + m["var05_n10"] + m["var05_n11"] == (n_s - 1) - 1
    rep = ge.evaluate_granular_six_dimensions(
        y=y_with_unres,
        pred=pnl["pred"],
        bounds=pnl["bounds"],
        quantiles=pnl["q"],
        volatility=pnl["vol"],
        target_valid=tv,
    )
    assert rep["dim4_uncertainty"]["var05_n_risk_bearing_sessions"] == n_s - 1
    assert rep["dim4_uncertainty"]["var05_n_unresolved_sessions"] == 1


def test_audit_1305_p1_corrupt_prob_up_not_laundered_and_broadcast_malformed_q_fail_closed(
    tmp_path: Path,
) -> None:
    # 1. Non-finite / out-of-[0, 1] prob_up in PRE NPZ cannot be laundered by POST aligner
    p = tmp_path / "bad_prob.npz"
    n_ev, n_a = 12, 20
    _write_v14_npz(p, tv_ev=np.ones(n_ev * n_a, dtype=bool), seed=23)
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    pr = np.full(n_ev * n_a, 0.5, dtype=np.float32)
    pr[5] = np.nan
    pr[12] = -5.0
    pr[18] = 1.5
    d["ev_prob_up"] = pr
    np.savez(p, **d)
    cal, ev, meta = v13_runner.load_and_verify_sealed_npz(p)
    assert meta["nan_ev"] == 3
    aud = v13_runner._worker_align_and_audit(
        (
            "US",
            "MARS_TITAN_MODEL",
            "F1_badp__s42",
            cal,
            ev,
            False,
            {"raw_nan_count": meta["nan_ev"]},
            None,
        )
    )
    assert aud["metrics_42"]["nan_count"] >= 3

    # 2. _ground_truth_mismatches handles wrong-length target_valid without broadcast crash
    ref = _ref_ev(n_s=2, n_a=4)
    cand = {k: np.asarray(v).copy() for k, v in ref.items()}
    cand["target_valid"] = np.ones(3, dtype=bool)
    reasons: list[str] = []
    assert v13_runner._align_ev_to_ref(cand, ref, reasons) is None
    assert "target_valid_mismatch" in reasons

    # 3. Malformed non-9-col or 1-D q fails closed in _resolve_quantiles / master auditor
    pnl = _oracle_panel(n_sess=4, n_assets=8)
    with pytest.raises(ValueError, match="fail-closed"):
        m38._compute_subset_metrics(
            pred=pnl["pred"],
            y=pnl["y"],
            q=np.zeros((len(pnl["y"]), 5), dtype=np.float64),
            prob_up=None,
            vol=pnl["vol"],
            adv=pnl["adv"],
            exp=None,
            aid=pnl["aid"],
            bounds=pnl["bounds"],
            market="US",
        )
    with pytest.raises(ValueError, match="fail-closed"):
        m38._resolve_quantiles(np.zeros(len(pnl["y"])), None, context="test")


# ---------------------------------------------------------------------------------------------
# Codex GPT-6.2 Astra Max Pack C Re-Audit (`/tmp/codex_v14_packC_reaudit.md` / `#1307`) Proofs
# ---------------------------------------------------------------------------------------------


def test_reaudit_p0_1_undeclared_wrong_grid_swapped_provenance_and_crossed_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Undeclared wrong grid NPZ (9 cols on CODEX_WRONG_GRID without quantile_levels) fails closed
    pnl = _oracle_panel(n_sess=25, n_assets=40, seed=101)
    q_wrong = pnl["vol"][:, None] * stats.norm.ppf(np.asarray(CODEX_WRONG_GRID))[None, :]
    split_w = dict(
        pred=pnl["pred"].astype(np.float32),
        y=pnl["y"].astype(np.float32),
        q=q_wrong.astype(np.float32),
        vol=pnl["vol"].astype(np.float32),
        adv=pnl["adv"].astype(np.float32),
        aid=pnl["aid"].astype(np.int64),
        day=pnl["day"].astype(np.int64),
        bounds=np.asarray(pnl["bounds"], dtype=np.int64),
    )
    payload_u = {f"cal_{k}": v for k, v in split_w.items()}
    payload_u.update({f"ev_{k}": v for k, v in split_w.items()})
    p_undec = tmp_path / "undeclared_wrong_grid.npz"
    np.savez(p_undec, **payload_u)
    with pytest.raises(ValueError, match="quantile_levels"):
        v13_runner.load_and_verify_sealed_npz(p_undec)
    with pytest.raises(ValueError, match="quantile_levels"):
        m38.load_canonical_eval_arrays(p_undec)

    # Legacy in-memory dict without quantile_levels must NOT stamp canonical QUANTILE_GRID_VERSION.
    m_leg = m38._compute_subset_metrics(
        pred=pnl["pred"],
        y=pnl["y"],
        q=pnl["q"],
        prob_up=None,
        vol=pnl["vol"],
        adv=pnl["adv"],
        exp=None,
        aid=pnl["aid"],
        bounds=pnl["bounds"],
        market="US",
        quantile_levels=None,
    )
    assert m_leg["quantile_levels_declared"] is False
    assert m_leg["quantile_grid_version"] == "undeclared_legacy"

    # 2. Declared swapped .05/.10 permutation: loader canonicalizes q & meta, Zero does NOT
    #    double-reorder nonconstant q, and POST with permuted output records 0 false crossings.
    swap_idx = [0, 2, 1, 3, 4, 5, 6, 7, 8]
    swap_levels = tuple(float(ge.QUANTILE_LEVELS_9[i]) for i in swap_idx)
    q_swap = pnl["q"][:, swap_idx]
    split_s = dict(split_w, q=q_swap.astype(np.float32))
    payload_s = {f"cal_{k}": v for k, v in split_s.items()}
    payload_s.update({f"ev_{k}": v for k, v in split_s.items()})
    payload_s["quantile_levels"] = np.asarray(swap_levels, dtype=np.float64)
    p_swap = tmp_path / "swapped_declared.npz"
    np.savez(p_swap, **payload_s)
    c_s, e_s, meta_s = v13_runner.load_and_verify_sealed_npz(p_swap)
    assert meta_s["quantile_levels"] == tuple(ge.QUANTILE_LEVELS_9)
    assert np.allclose(e_s["q"], pnl["q"].astype(np.float32), atol=1e-6)

    aud_zero = v13_runner._worker_align_and_audit(
        (
            "US",
            "EXTERNAL_SOTA_RIVAL",
            "Zero",
            c_s,
            e_s,
            False,
            {"input_quantile_levels": meta_s["quantile_levels"]},
            None,
        )
    )
    assert aud_zero["quantile_crossings"] == 0
    assert aud_zero["metrics_42"]["picp_80"] == pytest.approx(0.80, abs=1e-3)
    assert aud_zero["metrics_42"]["picp_90"] == pytest.approx(0.90, abs=1e-3)

    # POST aligner emitting permuted .05/.10 with declared levels: 0 crossings + canonical save
    class _PermAligner:
        params_ = None

        def __init__(self, market: str = "US") -> None:
            self.market = market

        def fit(self, c: dict[str, np.ndarray]) -> None:
            return None

        def transform(
            self, d: dict[str, np.ndarray], use_online_pid: bool = True
        ) -> dict[str, np.ndarray]:
            out = {k: np.asarray(v).copy() for k, v in d.items()}
            out["q"] = np.asarray(d["q"])[:, swap_idx]
            out["quantile_levels"] = np.asarray(swap_levels, dtype=np.float64)
            return out

    monkeypatch.setattr(v13_runner, "ParetoConformalPostTrainingAligner", _PermAligner)
    saved_perm = tmp_path / "saved_post_perm.npz"
    aud_post = v13_runner._worker_align_and_audit(
        ("US", "MARS_TITAN_MODEL", "F1_perm__s42", c_s, e_s, False, {}, str(saved_perm))
    )
    assert aud_post["quantile_crossings"] == 0
    assert aud_post["metrics_42"]["quantile_crossings"] == 0
    assert aud_post["metrics_42"]["picp_80"] == pytest.approx(0.80, abs=1e-3)
    assert aud_post["metrics_42"]["picp_90"] == pytest.approx(0.90, abs=1e-3)
    _, ev_saved, _ = v13_runner.load_and_verify_sealed_npz(saved_perm)
    assert np.allclose(ev_saved["q"], pnl["q"].astype(np.float32), atol=1e-6)

    # 3. Crossed forecast (swap values of q10 and q25 keeping declared levels fixed):
    #    BOTH granular and master score issued q10 -> identical 0.65 PICP80 (no silent row sort)
    n_u = 1000
    u_mid = (np.arange(n_u, dtype=np.float64) + 0.5) / n_u
    q_unif = np.broadcast_to(LEVELS[None, :], (n_u, 9)).copy()
    q_cross = q_unif.copy()
    q_cross[:, 2], q_cross[:, 3] = q_unif[:, 3].copy(), q_unif[:, 2].copy()  # q10=0.25, q25=0.10
    bnds_u = [(i * 50, (i + 1) * 50) for i in range(20)]
    m_cr = m38._compute_subset_metrics(
        pred=u_mid,
        y=u_mid,
        q=q_cross,
        prob_up=None,
        vol=np.full(n_u, 0.02),
        adv=np.full(n_u, 5e7),
        exp=None,
        aid=np.tile(np.arange(50, dtype=np.int64), 20),
        bounds=bnds_u,
        market="US",
        quantile_levels=ge.QUANTILE_LEVELS_9,
    )
    g_cr = ge.evaluate_granular_six_dimensions(
        y=u_mid,
        pred=u_mid,
        bounds=bnds_u,
        quantiles=q_cross,
        quantile_levels=ge.QUANTILE_LEVELS_9,
    )
    assert m_cr["picp_80"] == pytest.approx(0.65, abs=1e-12)
    assert g_cr["dim4_uncertainty"]["cov_80"] == pytest.approx(0.65, abs=1e-12)
    assert m_cr["quantile_crossings"] == n_u
    assert g_cr["dim4_uncertainty"]["quantile_crossings"] == n_u


def test_reaudit_p0_2_future_cal_row_quintile_neutralization_unobserved_var_and_full_runner(
    tmp_path: Path,
) -> None:
    # 1. Future-dated row [19019, 19022] in 20th cal session with min_ev_day=19020 is rejected!
    p_ref = tmp_path / "ref_ok.npz"
    p_bad_cal = tmp_path / "bad_cal.npz"
    _write_v14_npz(p_ref, tv_ev=np.ones(12 * 20, dtype=bool), seed=11)
    with np.load(p_ref, allow_pickle=False) as z:
        d_bad = {k: z[k].copy() for k in z.files}
    min_ev = int(np.min(d_bad["ev_day"]))
    # Put a mixed-day session in cal: first row < min_ev, second row > min_ev!
    lo_last, hi_last = int(d_bad["cal_bounds"][-1, 0]), int(d_bad["cal_bounds"][-1, 1])
    d_bad["cal_day"][lo_last] = min_ev - 1
    d_bad["cal_day"][lo_last + 1 : hi_last] = min_ev + 2
    np.savez(p_bad_cal, **d_bad)
    ref_run = v13_runner.DiscoveredRun(
        market="US",
        arm="moderno",
        group="EXTERNAL_SOTA_RIVAL",
        family="RIVAL",
        model_id="LightGBM",
        base_model_id="LightGBM",
        seed=42,
        ablated_block=None,
        source_tag="test",
        source_dir="test",
        path=p_ref,
    )
    bad_run = v13_runner.DiscoveredRun(
        market="US",
        arm="moderno",
        group="MARS_TITAN_MODEL",
        family="F1",
        model_id="F1_leak__s42",
        base_model_id="F1_leak",
        seed=42,
        ablated_block=None,
        source_tag="test",
        source_dir="test",
        path=p_bad_cal,
    )
    arm_out = v13_runner.audit_v13_market_arm(
        market="US",
        arm="moderno",
        ours_runs=[bad_run],
        rival_runs=[ref_run],
        n_workers=1,
        run_all_robustness=False,
    )
    assert arm_out is not None
    skipped = arm_out["alignment_manifest"]["skipped"]
    assert any(
        s["model_id"] == "F1_leak__s42" and s["reason"] == "cal_panel_structure_invalid"
        for s in skipped
    )
    assert all(m["model_id"] != "F1_leak__s42" for m in arm_out["our_models"])

    # 2. Auxiliary quintile basket (scores 0..11, mark 10 & 11 invalid -> asset 8 must NOT enter!)
    #    AND factor neutralization fitted on FULL decision-time cross-section in master & granular.
    ps12 = np.arange(12, dtype=np.float64)
    ys12 = np.zeros(12, dtype=np.float64)
    ys12[8] = 0.50  # poison asset 8: if it enters top quintile {9,10,11}, spread explodes!
    ys12[9] = 0.04  # sole surviving member of frozen top quintile (q80 = 8.8 -> {9,10,11})
    ys12[0:3] = 0.01  # bottom quintile {0,1,2}
    tv12 = np.ones(12, dtype=bool)
    tv12[[10, 11]] = False
    port12 = m38._compute_session_portfolio_series(
        pred=ps12,
        y=ys12,
        vol=np.full(12, 0.02),
        adv=np.full(12, 5e7),
        aid=np.arange(12, dtype=np.int64),
        bounds=[(0, 12)],
        market="US",
        target_valid=tv12,
    )
    # Frozen top quintile is {9,10,11}; only asset 9 is valid -> spread = 0.04 - 0.01 = 0.03!
    assert port12["sess_topq"][0] == pytest.approx(0.03, abs=1e-12)

    # Factor neutralization & granular Dim 2 quintiles on FULL decision-time cross-section:
    rng = np.random.default_rng(77)
    exp12 = rng.normal(size=(12, 2))
    g12 = ge.evaluate_granular_six_dimensions(
        y=ys12,
        pred=ps12,
        bounds=[(0, 12)],
        exposures=exp12,
        volatility=np.full(12, 0.02),
        liquidity=np.full(12, 5e7),
        asset_ids=np.arange(12, dtype=np.int64),
        target_valid=tv12,
    )
    # Frozen Q5 is {10,11} (both invalid) -> Q5 is empty (0.0), poison asset 8 NEVER enters Q5!
    assert g12["dim2_ranking"]["q1_to_q5_returns"][4] == 0.0
    # Neutralization fitted on full 12-asset universe, scored on valid 10 assets:
    from mars_titan.evaluation import factor_neutralization as fn_mod

    p_neut_full = fn_mod.neutralize_sessions(ps12, exp12, [(0, 12)], ridge_lambda=1.0, gamma=1.0)
    expected_neut_ic = float(m38._rank_ic_1d(p_neut_full[tv12], ys12[tv12]))
    m12 = m38._compute_subset_metrics(
        pred=ps12,
        y=ys12,
        q=None,
        prob_up=None,
        vol=np.full(12, 0.02),
        adv=np.full(12, 5e7),
        exp=exp12,
        aid=np.arange(12, dtype=np.int64),
        bounds=[(0, 12)],
        market="US",
        target_valid=tv12,
    )
    assert m12["neutralized_ic"] == pytest.approx(round(expected_neut_ic, 5), abs=1e-9)
    assert g12["dim2_ranking"]["pure_alpha_ic_mean"] == pytest.approx(expected_neut_ic, abs=1e-9)

    # 3. Codex exact unobserved portfolio VaR witness: w=(+0.5,-0.5), q50=(+0.03,-0.03), tail=0.01,
    #    cost=0, both labels invalid -> 0 breaches, 0 risk-bearing, 1 unresolved, zero EWMA update!
    y_u = np.array([0.0, 0.0, -0.05, 0.05])
    w_u = np.array([0.5, -0.5, 0.5, -0.5])
    q50_u = np.array([0.03, -0.03, 0.0, 0.0])
    q05_u = q50_u - 0.01
    q95_u = q50_u + 0.01
    tv_u = np.array([False, False, True, True])
    diag_u: dict[str, Any] = {}
    viol_u, excess_u, _ = ge._compute_portfolio_var05_backtest(
        y_arr=y_u,
        q05=q05_u,
        q50=q50_u,
        q95=q95_u,
        w_all=w_u,
        bounds=[(0, 2), (2, 4)],
        exposures=None,
        factor_cov=None,
        var_cov_mode="causal_corr_ewma",
        var_ewma_decay=0.94,
        session_costs=np.zeros(2),
        tail_adjust=True,
        target_valid=tv_u,
        diagnostics=diag_u,
    )
    assert diag_u["n_unresolved_sessions"] == 1
    assert diag_u["n_risk_bearing_sessions"] == 1
    assert diag_u["risk_bearing_session_idx"].tolist() == [1]
    assert int(viol_u.sum()) == 1
    # Compare session 1 excess loss with vs without unobserved session 0 -> identical (0 EWMA leak!)
    diag_ref: dict[str, Any] = {}
    _, excess_ref, _ = ge._compute_portfolio_var05_backtest(
        y_arr=y_u[2:],
        q05=q05_u[2:],
        q50=q50_u[2:],
        q95=q95_u[2:],
        w_all=w_u[2:],
        bounds=[(0, 2)],
        exposures=None,
        factor_cov=None,
        var_cov_mode="causal_corr_ewma",
        var_ewma_decay=0.94,
        session_costs=np.zeros(1),
        tail_adjust=True,
        target_valid=np.array([True, True]),
        diagnostics=diag_ref,
    )
    assert len(excess_u) == 1 and len(excess_ref) == 1
    assert float(excess_u[0]) == pytest.approx(float(excess_ref[0]), abs=1e-15)

    # 4. Eight-session audit with one wholly invalid quarter preserves economics & WF never crashes!
    pnl8 = _oracle_panel(n_sess=8, n_assets=10, seed=55)
    tv8 = np.ones(8 * 10, dtype=bool)
    tv8[2 * 10 : 4 * 10] = False  # entire Q2 invalid
    aud8 = m38.audit_model_full_38metrics_and_robustness(
        dict(
            pred=pnl8["pred"],
            y=np.where(tv8, pnl8["y"], 0.0),
            q=pnl8["q"],
            vol=pnl8["vol"],
            adv=pnl8["adv"],
            aid=pnl8["aid"],
            day=pnl8["day"],
            bounds=pnl8["bounds"],
            target_valid=tv8,
            quantile_levels=ge.QUANTILE_LEVELS_9,
        ),
        market="US",
        model_id="wf_invalid_q2",
        run_robustness=True,
    )
    wf = aud8["robustness"]["walk_forward_analysis"]
    assert len(wf["quarters"]) == 4
    q2_wf = wf["quarters"]["Q2"]
    assert q2_wf["n_sessions"] == 2
    assert math.isnan(q2_wf["rank_ic"]) and math.isfinite(q2_wf["sharpe_1x"])
    assert math.isfinite(wf["min_quarter_ic"])

    # 5. Full end-to-end `audit_v13_market_arm` (2 OURS -> Grand Ensembles + 1 rival + aligned NPZ)
    #    bit-for-bit (.tobytes()) invariance when ONLY the final day's target_valid is mutated!
    n_ev_e, n_a_e = 12, 20
    tv_full = np.ones(n_ev_e * n_a_e, dtype=bool)
    tv_last_mut = tv_full.copy()
    tv_last_mut[-n_a_e:] = False  # mutate ONLY final day's target_valid
    dir_a, dir_b = tmp_path / "full_a", tmp_path / "full_b"
    dir_a.mkdir()
    dir_b.mkdir()
    save_a, save_b = tmp_path / "saved_a", tmp_path / "saved_b"

    def _mk_arm_runs(root: Path, tv: np.ndarray) -> tuple[list[Any], list[Any]]:
        # Shared canonical ground-truth from seed=30; distinct forecasts per model.
        p_base = root / "base.npz"
        _write_v14_npz(p_base, tv_ev=tv, seed=30)
        with np.load(p_base, allow_pickle=False) as z:
            base_d = {k: z[k].copy() for k in z.files}
        ours_r: list[Any] = []
        rivals_r: list[Any] = []
        specs = [
            ("MARS_TITAN_MODEL", "F1", "F1_a__s42", "F1_a", 1.0, 0.001),
            ("MARS_TITAN_MODEL", "F2", "F2_b__s42", "F2_b", 0.8, -0.002),
            ("EXTERNAL_SOTA_RIVAL", "RIVAL", "LightGBM", "LightGBM", 0.5, 0.003),
        ]
        for idx_m, (grp, fam, mid, bmid, sc, sh) in enumerate(specs):
            dm = {k: v.copy() for k, v in base_d.items()}
            rng_m = np.random.default_rng(200 + idx_m)
            for pref in ("cal", "ev"):
                dm[f"{pref}_pred"] = (
                    sc * dm[f"{pref}_pred"]
                    + sh
                    + rng_m.normal(0, 0.005, size=dm[f"{pref}_pred"].shape)
                ).astype(np.float32)
            fp = root / f"{mid}.npz"
            np.savez(fp, **dm)
            dr = v13_runner.DiscoveredRun(
                market="US",
                arm="moderno",
                group=grp,
                family=fam,
                model_id=mid,
                base_model_id=bmid,
                seed=42,
                ablated_block=None,
                source_tag="test",
                source_dir=str(root),
                path=fp,
            )
            (ours_r if grp != "EXTERNAL_SOTA_RIVAL" else rivals_r).append(dr)
        return ours_r, rivals_r

    ours_a, rivs_a = _mk_arm_runs(dir_a, tv_full)
    ours_b, rivs_b = _mk_arm_runs(dir_b, tv_last_mut)
    res_a = v13_runner.audit_v13_market_arm(
        market="US",
        arm="moderno",
        ours_runs=ours_a,
        rival_runs=rivs_a,
        n_workers=1,
        save_aligned_dir=save_a,
        run_all_robustness=False,
    )
    res_b = v13_runner.audit_v13_market_arm(
        market="US",
        arm="moderno",
        ours_runs=ours_b,
        rival_runs=rivs_b,
        n_workers=1,
        save_aligned_dir=save_b,
        run_all_robustness=False,
    )
    assert res_a is not None and res_b is not None
    assert res_a["grand_ensemble_weights"] == res_b["grand_ensemble_weights"]
    assert res_a["grand_raw_ensemble_weights"] == res_b["grand_raw_ensemble_weights"]
    saved_names = sorted(p.name for p in (save_a / "US" / "moderno").glob("*.npz"))
    assert "MARS_TITAN_GRAND_V13_ENSEMBLE.npz" in saved_names
    assert "MARS_TITAN_GRAND_V13_RAW_ENS.npz" in saved_names
    for fn_npz in saved_names:
        pa_s = save_a / "US" / "moderno" / fn_npz
        pb_s = save_b / "US" / "moderno" / fn_npz
        with np.load(pa_s, allow_pickle=False) as za, np.load(pb_s, allow_pickle=False) as zb:
            for key_b in ("ev_pred", "ev_q", "ev_prob_up"):
                assert za[key_b].tobytes() == zb[key_b].tobytes(), f"{fn_npz}:{key_b} differed!"
            # Formed portfolio weights and orders must be byte-for-byte identical across all days!
            pa_can = m38.load_canonical_eval_arrays(pa_s)
            pb_can = m38.load_canonical_eval_arrays(pb_s)
            wp_a = m38._compute_session_portfolio_series(
                pred=pa_can["pred"],
                y=pa_can["y"],
                vol=pa_can["vol"],
                adv=pa_can["adv"],
                aid=pa_can["aid"],
                bounds=pa_can["bounds"],
                market="US",
                investable=pa_can.get("investable"),
                target_valid=pa_can.get("target_valid"),
            )
            wp_b = m38._compute_session_portfolio_series(
                pred=pb_can["pred"],
                y=pb_can["y"],
                vol=pb_can["vol"],
                adv=pb_can["adv"],
                aid=pb_can["aid"],
                bounds=pb_can["bounds"],
                market="US",
                investable=pb_can.get("investable"),
                target_valid=pb_can.get("target_valid"),
            )
            assert wp_a["w_all"].tobytes() == wp_b["w_all"].tobytes()
            assert wp_a["turnover"].tobytes() == wp_b["turnover"].tobytes()
            assert wp_a["cost_1x"].tobytes() == wp_b["cost_1x"].tobytes()


def test_reaudit_p0_3_strict_coverage_exact_gt_legacy_ref_malformed_bounds_and_raw_counts(
    tmp_path: Path,
) -> None:
    good = {
        "US__moderno": {
            "market": "US",
            "arm": "moderno",
            "our_models": [{"model_id": "F1__s42", "metrics_42": _base_m42()}],
            "external_rivals": [{"model_id": "LightGBM", "metrics_42": _base_m42()}],
        }
    }
    dummy_run = v13_runner.DiscoveredRun(
        market="US",
        arm="moderno",
        group="MARS_TITAN_MODEL",
        family="F1",
        model_id="F1__s42",
        base_model_id="F1",
        seed=42,
        ablated_block=None,
        source_tag="t",
        source_dir="t",
        path=tmp_path / "x.npz",
    )
    # 1. Empty requested CN arm missing from market_arms_out -> MUST fail closed!
    disc_missing_arm = {
        ("US", "moderno"): {"ours": [dummy_run], "rivals": []},
        ("CN", "moderno"): {"ours": [], "rivals": []},
    }
    res_miss = v13_runner.validate_strict_all_models_coverage(good, disc_missing_arm)
    assert res_miss["passed"] is False

    # 2. Missing payload market/arm keys -> MUST fail closed!
    no_mk = {"US__moderno": {k: v for k, v in good["US__moderno"].items() if k != "market"}}
    assert (
        v13_runner.validate_strict_all_models_coverage(no_mk, disc_missing_arm)["passed"] is False
    )

    # 3. Per-model raw_nan_count=4 / metrics_42.nan_count=4 / undeclared / +inf untestable -> FAIL!
    for bad_row in (
        {"model_id": "F1__s42", "raw_nan_count": 4, "metrics_42": _base_m42()},
        {"model_id": "F1__s42", "metrics_42": _base_m42(nan_count=4)},
        {"model_id": "F1__s42", "metrics_42": _base_m42(quantile_crossings=1)},
        {"model_id": "F1__s42", "metrics_42": _base_m42(quantile_levels_declared=False)},
        {
            "model_id": "F1__s42",
            "metrics_42": _base_m42(var05_cc_p=float("inf"), var05_cc_testable=False),
        },
    ):
        arm_b = {"US__moderno": {**good["US__moderno"], "our_models": [bad_row]}}
        assert v13_runner.validate_strict_all_models_coverage(arm_b)["passed"] is False

    # 4. Exact ground-truth parity (no 1e-6/1e-7 slack, no equal_nan on vol/adv/exp)
    ref = _ref_ev(n_s=2, n_a=4)
    ref["quantile_levels"] = np.asarray(ge.QUANTILE_LEVELS_9, dtype=np.float64)
    for field, fn_m in (
        ("y", lambda a: np.r_[a[0] + 5e-8, a[1:]]),
        ("adv", lambda a: np.r_[50_000_032.0, a[1:]]),
        ("quantile_levels", lambda a: a + 5e-7),
    ):
        c_m = {k: np.asarray(v).copy() for k, v in ref.items()}
        c_m[field] = fn_m(c_m[field])
        rs: list[str] = []
        assert v13_runner._align_ev_to_ref(c_m, ref, rs) is None
        assert f"{field}_mismatch" in rs
    for nan_f in ("vol", "adv", "exp"):
        ref_n = {k: np.asarray(v).copy() for k, v in ref.items()}
        cand_n = {k: np.asarray(v).copy() for k, v in ref.items()}
        ref_n[nan_f][0] = np.nan
        cand_n[nan_f][0] = np.nan
        rs_n: list[str] = []
        assert v13_runner._align_ev_to_ref(cand_n, ref_n, rs_n) is None
        assert f"{nan_f}_mismatch" in rs_n

    # 5. Malformed bounds rejected BEFORE slicing (orphan row, zero-length session, float dtype)
    ref2 = _ref_ev(n_s=1, n_a=2)
    cand_orphan = {
        k: (
            np.concatenate([v[:1], v], axis=0)
            if k not in ("bounds", "quantile_levels")
            else v.copy()
        )
        for k, v in ref2.items()
    }
    cand_orphan["bounds"] = np.array([[1, 3]], dtype=np.int64)
    rs_o: list[str] = []
    assert v13_runner._align_ev_to_ref(cand_orphan, ref2, rs_o) is None
    assert "structure_invalid" in rs_o
    assert v13_runner.validate_panel_structure(
        dict(ref2, bounds=np.array([[0, 0], [0, 2]], dtype=np.int64))
    )
    assert v13_runner.validate_panel_structure(
        dict(ref2, bounds=np.array([[0.0, 2.0]], dtype=np.float64))
    )

    # 6. Legacy reference omitting investable/is_crypto/exp rejects opposing candidate masks/exp!
    base_p = tmp_path / "leg_base.npz"
    _write_v14_npz(base_p, tv_ev=np.ones(12 * 20, dtype=bool), seed=41)
    with np.load(base_p, allow_pickle=False) as z:
        bd = {k: z[k].copy() for k in z.files}
    ref_leg = {k: v for k, v in bd.items() if k not in ("ev_investable", "ev_is_crypto", "ev_exp")}
    p_leg_ref = tmp_path / "leg_ref.npz"
    np.savez(p_leg_ref, **ref_leg)
    mk = lambda mid, grp, pth: v13_runner.DiscoveredRun(  # noqa: E731
        market="US",
        arm="moderno",
        group=grp,
        family="F1",
        model_id=mid,
        base_model_id=mid,
        seed=42,
        ablated_block=None,
        source_tag="t",
        source_dir="t",
        path=pth,
    )
    # Opposing ev_investable against a reference omitting ev_investable (semantic all-True):
    # the all-False contestant is rejected at alignment (skipped), NEVER hijacking the reference!
    pa_inv, pb_inv = tmp_path / "ca_ev_investable.npz", tmp_path / "cb_ev_investable.npz"
    np.savez(pa_inv, **dict(ref_leg, ev_investable=np.ones(12 * 20, dtype=bool)))
    np.savez(pb_inv, **dict(ref_leg, ev_investable=np.zeros(12 * 20, dtype=bool)))
    res_inv = v13_runner.audit_v13_market_arm(
        market="US",
        arm="moderno",
        ours_runs=[
            mk("F1_a__s42", "MARS_TITAN_MODEL", pa_inv),
            mk("F1_b__s42", "MARS_TITAN_MODEL", pb_inv),
        ],
        rival_runs=[mk("LightGBM", "EXTERNAL_SOTA_RIVAL", p_leg_ref)],
        n_workers=1,
    )
    assert res_inv is not None
    sk_inv = {s["model_id"]: s for s in res_inv["alignment_manifest"]["skipped"]}
    assert "F1_b__s42" in sk_inv and "investable_mismatch" in sk_inv["F1_b__s42"]["mismatch_fields"]
    for conflict_key, val_a, val_b in (
        ("ev_is_crypto", np.zeros(12 * 20, dtype=bool), np.ones(12 * 20, dtype=bool)),
        ("ev_exp", bd["ev_exp"].copy(), bd["ev_exp"].copy() + 1.0),
    ):
        pa_c, pb_c = tmp_path / f"ca_{conflict_key}.npz", tmp_path / f"cb_{conflict_key}.npz"
        da_c, db_c = dict(ref_leg), dict(ref_leg)
        da_c[conflict_key] = val_a
        db_c[conflict_key] = val_b
        np.savez(pa_c, **da_c)
        np.savez(pb_c, **db_c)
        with pytest.raises(ValueError, match="differ.*across aligned models"):
            v13_runner.audit_v13_market_arm(
                market="US",
                arm="moderno",
                ours_runs=[
                    mk("F1_a__s42", "MARS_TITAN_MODEL", pa_c),
                    mk("F1_b__s42", "MARS_TITAN_MODEL", pb_c),
                ],
                rival_runs=[mk("LightGBM", "EXTERNAL_SOTA_RIVAL", p_leg_ref)],
                n_workers=1,
            )

    # 7. Mask validation across ALL entry points + liquid-top-third slices target_valid cleanly
    pnl = _oracle_panel(n_sess=2, n_assets=3, seed=5)
    with pytest.raises(ValueError, match="fail-closed"):
        m38.audit_model_full_38metrics_and_robustness(
            dict(
                pred=pnl["pred"],
                y=pnl["y"],
                q=pnl["q"],
                vol=pnl["vol"],
                adv=pnl["adv"],
                aid=pnl["aid"],
                bounds=pnl["bounds"],
                investable=np.array([0, 2, 1, 0, 1, 1]),
                quantile_levels=ge.QUANTILE_LEVELS_9,
            ),
            market="US",
            model_id="bad_inv",
            run_robustness=False,
        )
    with pytest.raises(ValueError, match="fail-closed"):
        ge._compute_portfolio_var05_backtest(
            y_arr=pnl["y"],
            q05=pnl["q"][:, 1],
            q50=pnl["q"][:, 4],
            q95=pnl["q"][:, 7],
            w_all=np.full(6, 0.1),
            bounds=pnl["bounds"],
            exposures=None,
            factor_cov=None,
            var_cov_mode="causal_corr_ewma",
            var_ewma_decay=0.94,
            target_valid=np.ones(2, dtype=bool),  # wrong length!
        )
    liq_res = ge.evaluate_liquid_top_third_stratification(
        y=pnl["y"],
        pred=pnl["pred"],
        bounds=pnl["bounds"],
        liquidity=np.array([1e6, 5e6, 5e7, 1e6, 5e6, 5e7]),
        target_valid=np.ones(6, dtype=bool),
        investable=np.ones(6, dtype=bool),
    )
    assert liq_res["selected_rows"] == 2

    # 8. Raw vol=NaN / q=NaN counted & saved aligned NPZ preserves distinct ev_raw_nan_count
    p_vol_nan = tmp_path / "vol_nan.npz"
    d_vn = {k: v.copy() for k, v in bd.items()}
    d_vn["ev_vol"][0] = np.nan
    d_vn["ev_q"][1, 0] = np.nan
    np.savez(p_vol_nan, **d_vn)
    _, _, meta_vn = v13_runner.load_and_verify_sealed_npz(p_vol_nan)
    assert meta_vn["nan_ev"] == 2
    can_vn = m38.load_canonical_eval_arrays(p_vol_nan)
    assert can_vn["nan_count"] == 2

    p_c0, p_c4 = tmp_path / "c0.npz", tmp_path / "c4.npz"
    d_c0, d_c4 = {k: v.copy() for k, v in bd.items()}, {k: v.copy() for k, v in bd.items()}
    d_c0["ev_raw_nan_count"] = np.asarray(0, dtype=np.int64)
    d_c4["ev_raw_nan_count"] = np.asarray(4, dtype=np.int64)
    np.savez(p_c0, **d_c0)
    np.savez(p_c4, **d_c4)
    s0, s4 = tmp_path / "saved_c0.npz", tmp_path / "saved_c4.npz"
    for src_p, dst_p in ((p_c0, s0), (p_c4, s4)):
        ca_x, ev_x, mt_x = v13_runner.load_and_verify_sealed_npz(src_p)
        v13_runner._worker_align_and_audit(
            (
                "US",
                "MARS_TITAN_MODEL",
                "F1__s42",
                ca_x,
                ev_x,
                False,
                {"raw_nan_count": mt_x["nan_ev"], "cal_raw_nan_count": mt_x["nan_cal"]},
                str(dst_p),
            )
        )
    assert v13_runner.load_and_verify_sealed_npz(s0)[2]["nan_ev"] == 0
    assert v13_runner.load_and_verify_sealed_npz(s4)[2]["nan_ev"] == 4


def test_reaudit_p0_4_and_p0_5_int_pred_tiny_weights_nan_untestable_and_528_witness() -> None:
    # 1. Integer forecasts (2, 0, -1) with all-True investable -> exact w=(0.5, -0.1, -0.4)!
    p_int = m38._compute_session_portfolio_series(
        pred=np.array([2, 0, -1], dtype=np.int64),
        y=np.array([0.01, -0.02, 0.005]),
        vol=np.full(3, 0.02),
        adv=np.full(3, 5e7),
        aid=np.arange(3, dtype=np.int64),
        bounds=[(0, 3)],
        market="US",
        investable=np.ones(3, dtype=bool),
    )
    np.testing.assert_allclose(p_int["w_all"], [0.5, -0.1, -0.4], rtol=0, atol=1e-15)

    # 2. Tiny supplied holdings (5e-13, 0) stay risk-bearing in VaR (NOT cash)!
    diag_tiny: dict[str, Any] = {}
    ge._compute_portfolio_var05_backtest(
        y_arr=np.array([0.1, 0.0]),
        q05=np.array([-0.02, -0.02]),
        q50=np.array([0.0, 0.0]),
        q95=np.array([0.02, 0.02]),
        w_all=np.array([5e-13, 0.0]),
        bounds=[(0, 2)],
        exposures=None,
        factor_cov=None,
        var_cov_mode="causal_corr_ewma",
        var_ewma_decay=0.94,
        diagnostics=diag_tiny,
    )
    assert diag_tiny["n_risk_bearing_sessions"] == 1 and diag_tiny["n_cash_sessions"] == 0

    # 3. All-cash gives var05_rate = NaN in BOTH granular and master!
    pnl = _oracle_panel(n_sess=10, n_assets=6, seed=13)
    g_cash = ge.evaluate_granular_six_dimensions(
        y=pnl["y"],
        pred=np.zeros_like(pnl["pred"]),
        bounds=pnl["bounds"],
        quantiles=pnl["q"],
        volatility=pnl["vol"],
    )
    assert math.isnan(g_cash["dim4_uncertainty"]["var05_rate"])

    # 4. 20 non-breaches & 20 breaches emit NaN (NEVER 0.0!) and scoreboard stores None (NEVER 0.0)
    for v_deg in (np.zeros(20, dtype=bool), np.ones(20, dtype=bool)):
        ind_d = ge.christoffersen_independence_test(v_deg)
        cc_d = ge.christoffersen_conditional_coverage_test(v_deg, 0.05)
        assert ind_d["testable"] == 0.0 and math.isnan(ind_d["p_value"])
        assert cc_d["testable"] == 0.0 and math.isnan(cc_d["p_value"]) and cc_d["passed"] == 0.0
    sb_nan = m38.build_sota_dominance_scoreboard(
        our_audits=[
            {
                "model_id": "OURS",
                "metrics_42": _base_m42(
                    var05_cc_p=float("nan"),
                    var05_cc_testable=False,
                    var05_cc_pass=False,
                    var05_n_violations=0,
                ),
            }
        ],
        rival_audits=[
            {
                "model_id": "RIV",
                "metrics_42": _base_m42(var05_cc_p=0.4, var05_cc_testable=True, var05_cc_pass=True),
            }
        ],
    )
    assert sb_nan["per_metric"]["var05_cc_p"]["best_mars_titan_val"] is None
    assert sb_nan["per_metric"]["var05_cc_p"]["best_mars_titan_val_fp64"] is None

    # 5. Codex 528-session witness (495, 16, 16, 0): unrounded p_cc = 0.04999995132463 stays < 0.05!
    v528 = _violations_from_counts(495, 16, 16, 0)
    assert v528.size == 528
    cc528 = ge.christoffersen_conditional_coverage_test(v528, 0.05)
    assert (cc528["n00"], cc528["n01"], cc528["n10"], cc528["n11"]) == (495, 16, 16, 0)
    assert cc528["p_value"] == pytest.approx(0.04999995132463, abs=1e-11)
    assert round(cc528["p_value"], 6) == 0.05
    riv_pass = {
        "model_id": "RIV",
        "metrics_42": _base_m42(var05_cc_p=0.40, var05_cc_testable=True, var05_cc_pass=True),
    }
    sb528 = m38.build_sota_dominance_scoreboard(
        our_audits=[
            {
                "model_id": "OURS528",
                "metrics_42": _base_m42(
                    var05_rate=16 / 528,
                    var05_n_violations=16,
                    var05_n00=495,
                    var05_n01=16,
                    var05_n10=16,
                    var05_n11=0,
                    var05_cc_p=float(cc528["p_value"]),
                    var05_cc_testable=True,
                    var05_cc_pass=False,
                ),
            }
        ],
        rival_audits=[riv_pass],
    )
    cell528 = sb528["per_metric"]["var05_cc_p"]
    assert cell528["our_passed"] is False
    assert cell528["best_mars_titan_val"] < 0.05  # strictly unrounded FP64, NOT 0.050000!
    assert cell528["best_mars_titan_val"] == pytest.approx(cc528["p_value"], abs=1e-14)

    # Legacy rounded 0.05 row (no counts, no bool) fails closed; contradictory row raises ValueError
    sb_leg05 = m38.build_sota_dominance_scoreboard(
        our_audits=[
            {"model_id": "LEG", "metrics_42": _base_m42(var05_cc_p=0.05, var05_n_violations=16)}
        ],
        rival_audits=[riv_pass],
    )
    assert sb_leg05["per_metric"]["var05_cc_p"]["our_passed"] is False
    with pytest.raises(ValueError, match="contradictory"):
        m38.build_sota_dominance_scoreboard(
            our_audits=[
                {
                    "model_id": "BAD",
                    "metrics_42": _base_m42(
                        var05_cc_p=0.01, var05_cc_testable=True, var05_cc_pass=True
                    ),
                }
            ],
            rival_audits=[riv_pass],
        )


def test_reaudit_p1_single_session_compounding_causality_two_atom_pit_and_scoreboard(
    tmp_path: Path,
) -> None:
    # 1. Single-session economics: [+1%] -> +100 bps, [-100%] -> cagr=-1, mdd=1, insolvent=True
    e1 = _econ(np.array([0.01]))
    assert e1["expectancy_bps"] == pytest.approx(100.0, abs=1e-9)
    e_ruin1 = _econ(np.array([-1.0]))
    assert e_ruin1["cagr"] == -1.0 and e_ruin1["max_drawdown"] == 1.0 and e_ruin1["insolvent"]

    # 2. Compounding extremes: 20 x -90% stays solvent (~1e-20); 2 x +1600% finite without overflow
    r_m90 = np.full(20, -0.90)
    w_m90 = ge.compound_wealth_curve(r_m90)
    st_m90 = ge.wealth_curve_stats(r_m90, periods_per_year=252.0)
    assert w_m90[-1] > 0.0 and w_m90[-1] == pytest.approx(1e-20, rel=1e-9)
    assert st_m90["insolvent"] == 0.0 and math.isfinite(st_m90["cagr"])
    st_m10 = ge.wealth_curve_stats(np.full(10, -0.90), periods_per_year=252.0)
    assert st_m10["insolvent"] == 0.0 and st_m10["max_drawdown"] == pytest.approx(
        1.0 - 1e-10, abs=1e-15
    )

    r_p16 = np.array([16.0, 16.0])
    w_p16 = ge.compound_wealth_curve(r_p16)
    st_p16 = ge.wealth_curve_stats(r_p16, periods_per_year=252.0)
    assert w_p16[-1] == pytest.approx(289.0, rel=1e-12)
    assert st_p16["net_return_cum"] == pytest.approx(288.0, rel=1e-12)
    assert st_p16["insolvent"] == 0.0

    # 3. Unbounded ADV/vol fallback causality (majority future rows cannot alter earlier rows!)
    adv_a = np.array([5e7, 5e7])
    adv_b = np.concatenate([adv_a, np.full(5, 15.0)])
    np.testing.assert_allclose(ge._normalize_adv_usd(adv_b, 7, None)[:2], [5e7, 5e7], rtol=0)
    vol_a = np.array([0.02, 0.02])
    vol_b = np.concatenate([vol_a, np.full(5, 1.5)])
    np.testing.assert_allclose(ge._normalize_vol_causal(vol_b, 7, None)[:2], [0.02, 0.02], rtol=0)

    # Crypto-only session 0 on US arm uses $10M AUM even when a future equity session is appended!
    c_only = m38._compute_session_portfolio_series(
        pred=np.array([1.0, -1.0]),
        y=np.array([0.0, 0.0]),
        vol=np.array([0.02, 0.02]),
        adv=np.array([5e7, 5e7]),
        aid=np.array([0, 1], dtype=np.int64),
        bounds=[(0, 2)],
        market="US",
        is_crypto=np.array([True, True]),
    )
    c_plus_eq = m38._compute_session_portfolio_series(
        pred=np.array([1.0, -1.0, 1.0, -1.0]),
        y=np.zeros(4),
        vol=np.full(4, 0.02),
        adv=np.full(4, 5e7),
        aid=np.array([0, 1, 2, 3], dtype=np.int64),
        bounds=[(0, 2), (2, 4)],
        market="US",
        is_crypto=np.array([True, True, False, False]),
    )
    assert c_only["cost_1x"][0] == c_plus_eq["cost_1x"][0]
    assert c_only["cost_1x"][0] * 1e4 == pytest.approx(19.3842, abs=1e-3)

    # 4. Two-atom fair {0, 1} oracle PIT: P(PIT <= 0.5) == 0.50 (NOT 1/3!)
    n_pit = 20000
    rng_p = np.random.default_rng(7)
    y_bin = rng_p.integers(0, 2, size=n_pit).astype(np.float64)
    q_bin = np.broadcast_to(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]), (n_pit, 9))
    pit = ge._randomized_quantile_pit(q_bin, y_bin, ge.QUANTILE_LEVELS_9, seed=11)
    assert float(pit[y_bin == 0.0].max()) <= 0.5 + 1e-12
    assert float(pit[y_bin == 1.0].min()) >= 0.5 - 1e-12
    assert abs(float(np.mean(pit <= 0.5)) - 0.5) < 0.015

    # 5. Clean scoreboard availability (0 rivals -> available=False, MD renders N/A not 0/0 WINS)
    #    and lone Zero rival is excluded from active-strategy metrics (no fallback to Zero!).
    p_one = tmp_path / "only_ours.npz"
    _write_v14_npz(p_one, tv_ev=np.ones(12 * 20, dtype=bool), seed=61)
    run_o = v13_runner.DiscoveredRun(
        market="US",
        arm="moderno",
        group="MARS_TITAN_MODEL",
        family="F1",
        model_id="F1_solo__s42",
        base_model_id="F1_solo",
        seed=42,
        ablated_block=None,
        source_tag="t",
        source_dir="t",
        path=p_one,
    )
    arm_solo = v13_runner.audit_v13_market_arm(
        market="US",
        arm="moderno",
        ours_runs=[run_o],
        rival_runs=[],
        n_workers=1,
    )
    assert arm_solo is not None
    assert arm_solo["dominance_scoreboard"]["available"] is False
    assert arm_solo["dominance_scoreboard_clean_pre2024"]["available"] is False
    md = v13_runner._render_markdown_summary(
        {
            "ts_utc": "2026-01-01T00:00:00Z",
            "strict_fp32": True,
            "allow_tf32": False,
            "sealed_holdout_verified_lt_2024": True,
            "market_arms": {"US__moderno": arm_solo},
        }
    )
    assert "N/A (unavailable:" in md and "0/0 WINS" not in md

    sb_zero_only = m38.build_sota_dominance_scoreboard(
        our_audits=[{"model_id": "OURS", "metrics_42": _base_m42()}],
        rival_audits=[{"model_id": "Zero", "metrics_42": _base_m42()}],
    )
    assert "sharpe_1x" not in sb_zero_only["per_metric"]
    assert "rank_ic" not in sb_zero_only["per_metric"]
    assert "var05_cc_p" not in sb_zero_only["per_metric"]
    assert "session_mae" in sb_zero_only["per_metric"]


def test_reaudit_p1_protocol_9b_replay_gates_shared_features_invalid_targets_and_ckpt_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mars_titan.models.mmarrs.dual_path_orthogonal_symplectic_v12_6 import (
        OrthogonalDualPathSymplecticNet,
    )
    from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (
        CompletePScalingLawConfig,
        MarsTitanScalableMoELoopNet,
    )
    from mars_titan.models.rivals_v13.data import RobustScaler

    torch.manual_seed(0)
    d_in, d_macro = 10, 4
    model = MarsTitanV12ParetoApexNet(d_in=d_in, d_macro=d_macro, d_model=16, d_ff=32, n_layers=1)
    sess = _flat_sessions(d_in, d_macro, 4, 19600, seed=14)
    with torch.no_grad():
        clean_p = np.concatenate(
            [
                v13_runner._model_forward_pred(
                    model, *v13_runner._extract_input_x_and_macro(s, torch.device("cpu")), s, None
                ).numpy()
                for s in sess
            ]
        )
    days = np.concatenate([np.full(16, 19600 + i) for i in range(4)])
    aids = np.tile(np.arange(16), 4)

    # 1. Parity beyond correlation: 100 + 2*clean, duplicate archive keys, extra asset -> FAIL
    for bad_arch in (
        (days, aids, 100.0 + 2.0 * clean_p),
        (np.r_[days, days[0]], np.r_[aids, aids[0]], np.r_[clean_p, clean_p[0]]),
        (np.r_[days, 19600], np.r_[aids, 999], np.r_[clean_p, 0.0]),
    ):
        r_bad = v13_runner.run_real_input_x_perturbation(
            model,
            sess,
            market="US",
            device=torch.device("cpu"),
            noise_sigmas=(),
            dropout_rates=(),
            archived_pre=bad_arch,
        )
        assert r_bad["clean_replay_vs_archived_pre"]["verified"] is False
        assert r_bad["perturbations_interpretable"] is False

    # Raw NaN prediction sanitized to archived 0.0 -> MUST fail verification!
    class _NanModel(torch.nn.Module):
        def forward(
            self, x: torch.Tensor, macro: torch.Tensor | None = None
        ) -> dict[str, torch.Tensor]:
            return {"y_hat": torch.full((x.shape[0],), float("nan"), dtype=torch.float32)}

    r_nan = v13_runner.run_real_input_x_perturbation(
        _NanModel(),
        sess,
        market="US",
        device=torch.device("cpu"),
        noise_sigmas=(),
        dropout_rates=(),
        archived_pre=(days, aids, np.zeros_like(clean_p)),
    )
    assert r_nan["clean_replay_vs_archived_pre"]["verified"] is False

    # 2. strict_replay=True rejects missing archived_pre AND under-warmed V12.6 (3/25 sessions)!
    with pytest.raises(RuntimeError, match="strict_replay"):
        v13_runner.run_real_input_x_perturbation(
            model,
            sess,
            market="US",
            device=torch.device("cpu"),
            noise_sigmas=(),
            dropout_rates=(),
            strict_replay=True,
        )
    cfg_dp = CompletePScalingLawConfig(
        d_model=16,
        d_ff_shared=16,
        d_ff_expert=16,
        n_layers=1,
        n_loops=2,
        n_shared_experts=1,
        n_routed_experts=4,
        top_k=2,
        use_symplectic_loop=True,
        use_fisher_shrinkage=True,
    )
    dp_m = OrthogonalDualPathSymplecticNet(d_in=d_in, d_macro=d_macro, cfg=cfg_dp, d_mem_proj=8)
    warm3 = _flat_sessions(d_in, d_macro, 3, 19550, seed=2)
    r_uw = v13_runner.run_real_input_x_perturbation(
        dp_m,
        sess,
        market="US",
        device=torch.device("cpu"),
        noise_sigmas=(),
        dropout_rates=(),
        warmup_sessions=warm3,
    )
    assert r_uw["required_warmup_sessions"] == 25 and r_uw["warmup_sufficient"] is False
    assert r_uw["perturbations_interpretable"] is False
    with pytest.raises(RuntimeError, match="strict_replay"):
        v13_runner.run_real_input_x_perturbation(
            dp_m,
            sess,
            market="US",
            device=torch.device("cpu"),
            noise_sigmas=(),
            dropout_rates=(),
            warmup_sessions=warm3,
            strict_replay=True,
        )

    # 3. Shared raw feature perturbation: packed sess["x"] with sess["macro"] slice & Ridge ctx
    mac_slice = torch.arange(16 * d_macro, dtype=torch.float32).reshape(16, d_macro) * 0.1 + 1.0
    x_packed = torch.cat([torch.ones(16, 3), mac_slice, torch.full((16, 3), 2.0)], dim=1)
    gen_p = torch.Generator(device="cpu").manual_seed(7)
    xp, mp = v13_runner._extract_input_x_and_macro(
        {"x": x_packed, "macro": mac_slice},
        torch.device("cpu"),
        noise_sigma=0.2,
        drop_rate=0.5,
        gen=gen_p,
    )
    assert mp is not None and torch.equal(xp[:, 3 : 3 + d_macro], mp)

    # Ridge perturbs shared market ctx ONCE before broadcasting across assets:
    # 4 identical asset rows with weights only on ctx cols -> all 4 assets MUST get identical pred!
    ridge = v13_runner._RivalRidgePerturbAdapter(
        weights=torch.tensor([0.0, 0.0, 1.0, 2.0]),
        intercept=0.0,
        mean=torch.zeros(4),
        std=torch.ones(4),
    )
    s_ridge = {
        "prices": torch.zeros((4, 2), dtype=torch.float32),
        "macro": torch.full((4, 2), 3.0, dtype=torch.float32),
    }
    p_ridge = ridge.forward_perturbed_session(
        s_ridge,
        noise_sigma=0.5,
        drop_rate=0.5,
        gen=torch.Generator().manual_seed(9),
        device=torch.device("cpu"),
    )
    assert torch.all(p_ridge == p_ridge[0])

    # 4. Invalid target_valid_mask fails closed & _SessionDictPerturbAdapter masks placeholders
    s_bad_len = dict(sess[0], target_valid_mask=torch.ones(3, dtype=torch.bool))
    with pytest.raises(ValueError, match="fail-closed"):
        v13_runner.run_real_input_x_perturbation(
            model,
            [s_bad_len],
            market="US",
            device=torch.device("cpu"),
            noise_sigmas=(),
            dropout_rates=(),
        )
    s_nan_tv = dict(sess[0], target_valid_mask=torch.tensor([float("nan")] + [1.0] * 15))
    with pytest.raises(ValueError, match="fail-closed"):
        v13_runner.run_real_input_x_perturbation(
            model,
            [s_nan_tv],
            market="US",
            device=torch.device("cpu"),
            noise_sigmas=(),
            dropout_rates=(),
        )

    seen_batches: list[dict[str, Any]] = []
    seen_y: list[torch.Tensor] = []

    class _DummySessionModel(torch.nn.Module):
        def forward(self, b: dict[str, Any], state: Any = None) -> dict[str, torch.Tensor]:
            seen_batches.append(dict(b))
            n_r = int(b["prices"].shape[0])
            return {"alpha": torch.zeros((n_r, 1), dtype=torch.float32)}

        def step_matured(self, out: Any, batch: Any, y_ret: torch.Tensor, **_: Any) -> torch.Tensor:
            seen_y.append(y_ret.clone())
            return y_ret.sum()

    # Patch train_and_certify_5families_fp32 helpers via monkeypatch-free local check on adapter:
    import train_and_certify_5families_fp32 as tc5

    orig_fwd, orig_step = tc5._forward_model, tc5._step_model_matured
    try:
        dummy_inner = _DummySessionModel()
        tc5._forward_model = lambda m, b, st: m(b, st)  # type: ignore[assignment]
        tc5._step_model_matured = lambda m, o, batch, y_ret, keep_grad=False: m.step_matured(  # type: ignore[assignment]
            o, batch, y_ret
        )
        adp = v13_runner._SessionDictPerturbAdapter(dummy_inner, dims={})
        tv4 = torch.tensor([False, True, True, False])
        for ph in (99.0, -99.0):
            adp._state = None
            s_ph = {
                "prices": torch.ones((4, 3), dtype=torch.float32),
                "target_returns": torch.tensor([[ph], [0.01], [-0.02], [ph]], dtype=torch.float32),
                "target_valid_mask": tv4,
            }
            adp.forward_perturbed_session(
                s_ph,
                noise_sigma=0.0,
                drop_rate=0.0,
                gen=torch.Generator().manual_seed(0),
                device=torch.device("cpu"),
            )
        assert "target_returns" not in seen_batches[0]
        assert "horizon_mask" not in seen_batches[0]
        assert torch.equal(seen_y[0], seen_y[1])  # finite placeholder on invalid rows zeroed out!
    finally:
        tc5._forward_model = orig_fwd  # type: ignore[assignment]
        tc5._step_model_matured = orig_step  # type: ignore[assignment]

    # 5. Checkpoint reconstruction parity: sibling scaler beats parent; MASTER receipt beta;
    #    V12 MoE use_fisher_shrinkage/top_k from checkpoint/config (invariant to NO_INNOV rename!)
    run_dir = tmp_path / "rival_run"
    sub_dir = run_dir / "checkpoints"
    sub_dir.mkdir(parents=True)
    sc_parent = RobustScaler(
        np.zeros(2, np.float32),
        np.full(2, 10.0, np.float32),
        np.zeros(1, np.float32),
        np.ones(1, np.float32),
        3.0,
        4,
        40,
    )
    sc_sibling = RobustScaler(
        np.zeros(2, np.float32),
        np.full(2, 2.0, np.float32),
        np.zeros(1, np.float32),
        np.ones(1, np.float32),
        3.0,
        4,
        40,
    )
    torch.save(sc_parent.state(), run_dir / "scaler.pt")
    torch.save(sc_sibling.state(), sub_dir / "scaler.pt")
    sc_loaded = v13_runner._load_rival_train_scaler(sub_dir / "best.pt", "master_official")
    assert sc_loaded is not None
    np.testing.assert_allclose(sc_loaded.transform_x(np.array([[4.0, 4.0]])), [[2.0, 2.0]])

    # V12 MoE identical checkpoint bytes renamed with NO_INNOV must reconstruct identical config!
    cfg_moe = CompletePScalingLawConfig(
        d_model=16,
        d_ff_shared=16,
        d_ff_expert=16,
        n_layers=1,
        n_loops=2,
        n_shared_experts=1,
        n_routed_experts=4,
        top_k=3,
        use_symplectic_loop=True,
        use_fisher_shrinkage=False,
    )
    moe_m = MarsTitanScalableMoELoopNet(d_in=d_in, d_macro=d_macro, cfg=cfg_moe, drop_path=0.0)
    ck_payload = {
        "model_state_dict": moe_m.state_dict(),
        "model_cfg": {"use_fisher_shrinkage": False, "top_k": 3},
    }
    ck_a = tmp_path / "v12_moe_plain.pt"
    ck_b = tmp_path / "v12_moe_NO_INNOV.pt"
    torch.save(ck_payload, ck_a)
    torch.save(ck_payload, ck_b)
    _, info_a = v13_runner.load_v13_model_from_checkpoint(ck_a, device=torch.device("cpu"))
    _, info_b = v13_runner.load_v13_model_from_checkpoint(ck_b, device=torch.device("cpu"))
    assert info_a["use_fisher_shrinkage"] is False and info_b["use_fisher_shrinkage"] is False
    assert info_a["top_k"] == 3 and info_b["top_k"] == 3

    # Sibling config.json reconstructs TRUE (False, 3) under BOTH filenames (invariant to NO_INNOV!)
    cfg_dir_a = tmp_path / "moe_cfg_a"
    cfg_dir_b = tmp_path / "moe_cfg_b"
    cfg_dir_a.mkdir()
    cfg_dir_b.mkdir()
    cfg_json = json.dumps({"model_cfg": {"use_fisher_shrinkage": False, "top_k": 3}})
    (cfg_dir_a / "config.json").write_text(cfg_json, encoding="utf-8")
    (cfg_dir_b / "config.json").write_text(cfg_json, encoding="utf-8")
    ck_sd_a = cfg_dir_a / "v12_sd_clean.pt"
    ck_sd_b = cfg_dir_b / "v12_sd_NO_INNOV.pt"
    torch.save(moe_m.state_dict(), ck_sd_a)
    torch.save(moe_m.state_dict(), ck_sd_b)
    _, info_sda = v13_runner.load_v13_model_from_checkpoint(ck_sd_a, device=torch.device("cpu"))
    _, info_sdb = v13_runner.load_v13_model_from_checkpoint(ck_sd_b, device=torch.device("cpu"))
    assert info_sda["use_fisher_shrinkage"] is False and info_sdb["use_fisher_shrinkage"] is False
    assert info_sda["top_k"] == 3 and info_sdb["top_k"] == 3

    # Official MASTER receipt with model.lookback (no model.beta) falls back to identity.options
    from mars_titan.models.rivals_v13 import master_official as mo_mod

    seen_beta: list[float] = []

    class _FakeOfficialMASTER(torch.nn.Module):
        def __init__(self, *, beta: float, **_: Any) -> None:
            super().__init__()
            seen_beta.append(float(beta))
            self.w = torch.nn.Linear(3, 1)

        def load_state_dict(self, state_dict: Any, strict: bool = True) -> Any:
            return None

    class _FakeMod:
        MASTER = _FakeOfficialMASTER

    monkeypatch.setattr(mo_mod, "load_official_master", lambda *a, **k: (_FakeMod, {}))
    m_dir = tmp_path / "master_run" / "checkpoints"
    m_dir.mkdir(parents=True)
    torch.save(sc_sibling.state(), m_dir / "scaler.pt")
    (m_dir.parent / "receipt.json").write_text(
        json.dumps({"model": {"lookback": 8, "d_model": 16}}), encoding="utf-8"
    )
    m_ckpt = m_dir / "best.pt"
    torch.save(
        {
            "schema": "rivals_v13_checkpoint_v1",
            "identity": {"rival": "master_official", "options": {"beta": 3.5}},
            "rival": {
                "model": {
                    "layers.0.weight": torch.zeros((16, 2)),
                    "layers.1.qtrans.weight": torch.zeros((16, 16)),
                    "layers.3.linear.weight": torch.zeros((2, 1)),
                }
            },
        },
        m_ckpt,
    )
    v13_runner.load_v13_model_from_checkpoint(m_ckpt, device=torch.device("cpu"))
    assert seen_beta == [3.5]


# ---------------------------------------------------------------------------------------------
# Auditor #1321 Live Witnesses (`P0-C1`, `P1-C1`, `P1-C2`, `P1-C3`, `P2`)
# ---------------------------------------------------------------------------------------------


def test_auditor_1321_p0_c1_p1_c1_p1_c2_p1_c3_all_live_witnesses_closed(tmp_path: Path) -> None:
    # 1. P0-C1: 2-D quantile_levels ((9,1), (3,3), (1,9)) rejected everywhere (no silent flatten!)
    base_lv = np.asarray(ge.QUANTILE_LEVELS_9, dtype=np.float64)
    p_base = tmp_path / "base_1321.npz"
    _write_v14_npz(p_base, tv_ev=np.ones(12 * 20, dtype=bool), seed=73)
    with np.load(p_base, allow_pickle=False) as z:
        bd = {k: z[k].copy() for k in z.files}
    for bad_shape in ((9, 1), (3, 3), (1, 9)):
        lv2d = base_lv.reshape(bad_shape)
        with pytest.raises(ValueError, match="1-D"):
            ge.validate_quantile_levels(lv2d)
        p_2d = tmp_path / f"lv2d_{bad_shape[0]}x{bad_shape[1]}.npz"
        d_2d = dict(bd, quantile_levels=lv2d)
        np.savez(p_2d, **d_2d)
        with pytest.raises(ValueError, match="1-D"):
            v13_runner.load_and_verify_sealed_npz(p_2d)
        with pytest.raises(ValueError, match="1-D"):
            m38.load_canonical_eval_arrays(p_2d)

    # 2. P1-C2: ev_quantile_levels perturbed by 5e-7 alongside canonical top quantile_levels -> FAIL
    lv_shift = base_lv.copy()
    lv_shift[0] += 5e-7
    p_shift = tmp_path / "lv_shift_5e7.npz"
    np.savez(p_shift, **dict(bd, quantile_levels=base_lv, ev_quantile_levels=lv_shift))
    with pytest.raises(ValueError, match="canonical|inconsistent"):
        v13_runner.load_and_verify_sealed_npz(p_shift)
    with pytest.raises(ValueError, match="canonical|inconsistent"):
        m38.load_canonical_eval_arrays(p_shift)

    # 3. P1-C1: malformed cal panels NEVER laundered by _filter_split_target_valid before validation
    def _small_cal_npz(
        name: str,
        *,
        cal_bounds: np.ndarray,
        cal_day: np.ndarray,
        cal_tv: np.ndarray,
    ) -> Path:
        n_c = len(cal_day)
        d_c = {
            "cal_pred": np.zeros(n_c, dtype=np.float32),
            "cal_y": np.zeros(n_c, dtype=np.float32),
            "cal_q": np.broadcast_to(base_lv[None, :], (n_c, 9)).astype(np.float32),
            "cal_vol": np.full(n_c, 0.02, dtype=np.float32),
            "cal_adv": np.full(n_c, 5e7, dtype=np.float32),
            "cal_aid": np.arange(n_c, dtype=np.int64),
            "cal_day": cal_day,
            "cal_bounds": cal_bounds,
            "cal_target_valid": cal_tv,
            "ev_pred": np.zeros(4, dtype=np.float32),
            "ev_y": np.zeros(4, dtype=np.float32),
            "ev_q": np.broadcast_to(base_lv[None, :], (4, 9)).astype(np.float32),
            "ev_vol": np.full(4, 0.02, dtype=np.float32),
            "ev_adv": np.full(4, 5e7, dtype=np.float32),
            "ev_aid": np.arange(4, dtype=np.int64),
            "ev_day": np.full(4, 19100, dtype=np.int64),
            "ev_bounds": np.array([[0, 4]], dtype=np.int64),
            "quantile_levels": base_lv,
        }
        pth = tmp_path / name
        np.savez(pth, **d_c)
        return pth

    # Witness A: zero-length session + orphan future row 0 masked False
    p_w1 = _small_cal_npz(
        "cal_orphan.npz",
        cal_bounds=np.array([[0, 0], [1, 6]], dtype=np.int64),
        cal_day=np.array([19050, 18900, 18900, 18900, 18900, 18900], dtype=np.int64),
        cal_tv=np.array([False, True, True, True, True, True], dtype=bool),
    )
    cal1, _, _ = v13_runner.load_and_verify_sealed_npz(p_w1)
    assert v13_runner.validate_panel_structure(cal1, label="cal1") != []

    # Witness B: unsorted cal_day with first session masked False
    p_w2 = _small_cal_npz(
        "cal_unsorted.npz",
        cal_bounds=np.array([[0, 3], [3, 6]], dtype=np.int64),
        cal_day=np.array([18905, 18905, 18905, 18900, 18900, 18900], dtype=np.int64),
        cal_tv=np.array([False, False, False, True, True, True], dtype=bool),
    )
    cal2, _, _ = v13_runner.load_and_verify_sealed_npz(p_w2)
    assert v13_runner.validate_panel_structure(cal2, label="cal2") != []

    # Witness C: float64 cal_bounds with one False mask
    p_w3 = _small_cal_npz(
        "cal_float_bounds.npz",
        cal_bounds=np.array([[0.5, 3.5], [3.5, 6.0]], dtype=np.float64),
        cal_day=np.array([18900, 18900, 18900, 18901, 18901, 18901], dtype=np.int64),
        cal_tv=np.array([False, True, True, True, True, True], dtype=bool),
    )
    cal3, _, _ = v13_runner.load_and_verify_sealed_npz(p_w3)
    assert v13_runner.validate_panel_structure(cal3, label="cal3") != []

    # 4. P1-C3: Protocol 9b horizon_mask in _SessionDictPerturbAdapter (without target_valid_mask)
    #    AND np.ndarray horizon_mask in run_real_input_x_perturbation
    import train_and_certify_5families_fp32 as tc5

    seen_y: list[torch.Tensor] = []

    class _DummyHMModel(torch.nn.Module):
        def forward(self, b: dict[str, Any], state: Any = None) -> dict[str, torch.Tensor]:
            return {"alpha": torch.zeros((int(b["prices"].shape[0]), 1), dtype=torch.float32)}

        def step_matured(self, out: Any, batch: Any, y_ret: torch.Tensor, **_: Any) -> torch.Tensor:
            seen_y.append(y_ret.clone())
            return y_ret.sum()

    orig_fwd, orig_step = tc5._forward_model, tc5._step_model_matured
    try:
        dummy_hm = _DummyHMModel()
        tc5._forward_model = lambda m, b, st: m(b, st)  # type: ignore[assignment]
        tc5._step_model_matured = lambda m, o, batch, y_ret, keep_grad=False: m.step_matured(  # type: ignore[assignment]
            o, batch, y_ret
        )
        adp = v13_runner._SessionDictPerturbAdapter(dummy_hm, dims={})
        hm_arr = np.array([[1.0], [0.0], [1.0], [1.0]], dtype=np.float32)
        s_hm = {
            "prices": torch.ones((4, 3), dtype=torch.float32),
            "target_returns": torch.tensor([[0.1], [99.0], [0.3], [0.4]], dtype=torch.float32),
            "horizon_mask": hm_arr,
        }
        adp.forward_perturbed_session(
            s_hm,
            noise_sigma=0.0,
            drop_rate=0.0,
            gen=torch.Generator().manual_seed(0),
            device=torch.device("cpu"),
        )
        assert float(seen_y[0][1, 0]) == 0.0
        np.testing.assert_allclose(seen_y[0][:, 0].numpy(), [0.1, 0.0, 0.3, 0.4], atol=1e-6)
    finally:
        tc5._forward_model = orig_fwd  # type: ignore[assignment]
        tc5._step_model_matured = orig_step  # type: ignore[assignment]

    # np.ndarray horizon_mask in run_real_input_x_perturbation excludes row 0 from n_scored_obs!
    torch.manual_seed(0)
    m_flat = MarsTitanV12ParetoApexNet(d_in=6, d_macro=2, d_model=16, d_ff=32, n_layers=1)
    s_nd = {
        "day_int": torch.tensor(19600, dtype=torch.int64),
        "x": torch.ones((5, 6), dtype=torch.float32),
        "macro": torch.ones((5, 2), dtype=torch.float32),
        "target_returns": torch.full((5, 1), 0.01, dtype=torch.float32),
        "horizon_mask": np.array([[0.0], [1.0], [1.0], [1.0], [1.0]], dtype=np.float32),
        "realized_vol": torch.full((5,), 0.02),
        "adv_usd": torch.full((5,), 5e7),
        "asset_ids": torch.arange(5, dtype=torch.int64),
    }
    res_nd = v13_runner.run_real_input_x_perturbation(
        m_flat, [s_nd], market="US", device=torch.device("cpu"), noise_sigmas=(), dropout_rates=()
    )
    assert res_nd["n_scored_obs"] == 4


# ---------------------------------------------------------------------------------------------
# Codex GPT-6.2 Astra Max Final Audit (`/tmp/codex_v14_packC_final_audit.md` / `#1328`) Proofs
# ---------------------------------------------------------------------------------------------


def test_codex_final_p0_5_cc_initial_breach_contradiction_and_rounded_005() -> None:
    riv_pass = {
        "model_id": "RIV",
        "metrics_42": _base_m42(var05_cc_p=0.40, var05_cc_testable=True, var05_cc_pass=True),
    }

    # 1. Codex [1,0,0,0,1] witness: transitions (2,1,1,0), 2 breaches (initial breach at t=0!),
    #    var05_rate=0.4, p_cc=0.04415345192 -> MUST FAIL (never overwrite to 0.3539175!)
    v5 = np.array([True, False, False, False, True])
    cc5 = ge.christoffersen_conditional_coverage_test(v5, 0.05)
    assert (cc5["n00"], cc5["n01"], cc5["n10"], cc5["n11"]) == (2, 1, 1, 0)
    assert cc5["p_value"] == pytest.approx(0.04415345192, abs=1e-9)
    m5 = _base_m42(
        var05_n00=2,
        var05_n01=1,
        var05_n10=1,
        var05_n11=0,
        var05_rate=0.4,
        var05_cc_p=float(cc5["p_value"]),
    )
    m5.pop("var05_n_violations", None)
    sb5 = m38.build_sota_dominance_scoreboard(
        our_audits=[{"model_id": "OURS5", "metrics_42": m5}], rival_audits=[riv_pass]
    )
    cell5 = sb5["per_metric"]["var05_cc_p"]
    assert cell5["our_passed"] is False and cell5["status"] == "LOSS"
    assert cell5["best_mars_titan_val"] == pytest.approx(0.04415345192, abs=1e-9)

    # 2. Contradictory supplied p_cc=0.01 vs counts (90,5,4,0) x=5 (exact 0.80919) -> ValueError!
    with pytest.raises(ValueError, match="contradictory"):
        m38.build_sota_dominance_scoreboard(
            our_audits=[
                {
                    "model_id": "BAD_CNT",
                    "metrics_42": _base_m42(
                        var05_n00=90,
                        var05_n01=5,
                        var05_n10=4,
                        var05_n11=0,
                        var05_n_violations=5,
                        var05_cc_p=0.01,
                        var05_cc_testable=True,
                        var05_cc_pass=True,
                    ),
                }
            ],
            rival_audits=[riv_pass],
        )

    # 3. Rounded 0.05 without exact counts + var05_cc_pass=True -> MUST fail closed (ValueError)!
    with pytest.raises(ValueError, match="contradictory"):
        m38.build_sota_dominance_scoreboard(
            our_audits=[
                {
                    "model_id": "ROUND05",
                    "metrics_42": _base_m42(
                        var05_cc_p=0.05,
                        var05_n_violations=16,
                        var05_cc_testable=True,
                        var05_cc_pass=True,
                    ),
                }
            ],
            rival_audits=[riv_pass],
        )

    # 4. Scoreboard JSON round-trip with all-cash var05_rate=None never raises TypeError!
    sb_none = m38.build_sota_dominance_scoreboard(
        our_audits=[{"model_id": "CASH_O", "metrics_42": _base_m42(var05_rate=None)}],
        rival_audits=[riv_pass],
    )
    assert "var05_rate" not in sb_none["per_metric"]


def test_codex_final_9b_opposite_rank_low_var_archive_ids_extra_days_and_raw_nan(
    tmp_path: Path,
) -> None:
    # 1. Opposite daily rankings: m=-0.02,+0.02; j=-2..+2; clean m+j*1e-5 vs arch m-j*1e-5
    j_vec = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)

    class _ExactLinearModel(torch.nn.Module):
        def forward(
            self, x: torch.Tensor, macro: torch.Tensor | None = None
        ) -> dict[str, torch.Tensor]:
            return {"y_hat": x[:, 0]}

    s0 = {
        "day_int": torch.tensor(19500, dtype=torch.int64),
        "x": torch.from_numpy((-0.02 + j_vec * 1e-5)[:, None]),
        "target_returns": torch.zeros((5, 1), dtype=torch.float32),
        "realized_vol": torch.full((5,), 0.02),
        "adv_usd": torch.full((5,), 5e7),
        "asset_ids": torch.arange(5, dtype=torch.int64),
    }
    s1 = {
        "day_int": torch.tensor(19501, dtype=torch.int64),
        "x": torch.from_numpy((+0.02 + j_vec * 1e-5)[:, None]),
        "target_returns": torch.zeros((5, 1), dtype=torch.float32),
        "realized_vol": torch.full((5,), 0.02),
        "adv_usd": torch.full((5,), 5e7),
        "asset_ids": torch.arange(5, dtype=torch.int64),
    }
    days2 = np.concatenate([np.full(5, 19500, dtype=np.int64), np.full(5, 19501, dtype=np.int64)])
    aids2 = np.tile(np.arange(5, dtype=np.int64), 2)
    arch_opp = np.concatenate([-0.02 - j_vec * 1e-5, +0.02 - j_vec * 1e-5]).astype(np.float64)
    res_opp = v13_runner.run_real_input_x_perturbation(
        _ExactLinearModel(),
        [s0, s1],
        market="US",
        device=torch.device("cpu"),
        noise_sigmas=(),
        dropout_rates=(),
        max_sessions=None,
        archived_pre=(days2, aids2, arch_opp),
    )
    rep_opp = res_opp["clean_replay_vs_archived_pre"]
    assert rep_opp["corr_vs_archived_pre"] > 0.99999
    assert rep_opp["max_abs_diff_vs_archived_pre"] < 1e-4
    assert rep_opp["min_daily_spearman_vs_archived_pre"] == pytest.approx(-1.0, abs=1e-12)
    assert rep_opp["verified"] is False and res_opp["perturbations_interpretable"] is False

    # 2. Low-variance opposite signs [-1e-13, +1e-13] vs [+1e-13, -1e-13] -> corr == -1.0 (NOT +1)
    assert v13_runner._safe_corr_exact(
        np.array([-1e-13, 1e-13]), np.array([1e-13, -1e-13])
    ) == pytest.approx(-1.0, abs=1e-12)

    # 3. Non-integer archive asset IDs [0.25, 1.25] rejected fail-closed!
    with pytest.raises(ValueError, match="integer dtype"):
        v13_runner.run_real_input_x_perturbation(
            _ExactLinearModel(),
            [s0],
            market="US",
            device=torch.device("cpu"),
            noise_sigmas=(),
            dropout_rates=(),
            archived_pre=(
                np.full(5, 19500, dtype=np.int64),
                np.array([0.25, 1.25, 2.25, 3.25, 4.25], dtype=np.float64),
                (-0.02 + j_vec * 1e-5).astype(np.float64),
            ),
        )

    # 4. Extra archive day rejected when max_sessions=None!
    arch_ok = np.concatenate([-0.02 + j_vec * 1e-5, +0.02 + j_vec * 1e-5]).astype(np.float64)
    res_extra_day = v13_runner.run_real_input_x_perturbation(
        _ExactLinearModel(),
        [s0, s1],
        market="US",
        device=torch.device("cpu"),
        noise_sigmas=(),
        dropout_rates=(),
        max_sessions=None,
        archived_pre=(
            np.r_[days2, np.int64(19502)],
            np.r_[aids2, np.int64(0)],
            np.r_[arch_ok, 0.0],
        ),
    )
    assert res_extra_day["clean_replay_vs_archived_pre"]["extra_archive_days"] == 1
    assert res_extra_day["clean_replay_vs_archived_pre"]["verified"] is False

    # 5. CLI archive loader preserves ev_raw_nan_count=1 -> fails verification!
    p_arch = tmp_path / "arch_dirty.npz"
    np.savez(
        p_arch,
        ev_day=days2,
        ev_aid=aids2,
        ev_pred=arch_ok,
        ev_raw_nan_count=np.asarray(1, dtype=np.int64),
    )
    ad, aa, ap, arn = v13_runner._load_archived_pre_npz(p_arch)
    assert arn == 1
    res_dirty = v13_runner.run_real_input_x_perturbation(
        _ExactLinearModel(),
        [s0, s1],
        market="US",
        device=torch.device("cpu"),
        noise_sigmas=(),
        dropout_rates=(),
        max_sessions=None,
        archived_pre=(ad, aa, ap),
        archived_raw_nan_count=arn,
    )
    assert res_dirty["clean_replay_vs_archived_pre"]["verified"] is False


def test_codex_final_p0_1_p0_2_p0_3_p0_4_split_grids_mask_hijack_raw_counts_and_const_pred(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. P0-1: cal_quantile_levels ONLY must NOT authorize undeclared ev_q; explicit None fails!
    p_base = tmp_path / "b_final.npz"
    _write_v14_npz(p_base, tv_ev=np.ones(12 * 20, dtype=bool), seed=83)
    with np.load(p_base, allow_pickle=False) as z:
        bd = {k: z[k].copy() for k in z.files}
    d_cal_only = {k: v.copy() for k, v in bd.items() if k != "quantile_levels"}
    d_cal_only["cal_quantile_levels"] = np.asarray(ge.QUANTILE_LEVELS_9, dtype=np.float64)
    p_cal_only = tmp_path / "cal_ql_only.npz"
    np.savez(p_cal_only, **d_cal_only)
    with pytest.raises(ValueError, match="ev_q present without ev quantile_levels"):
        v13_runner.load_and_verify_sealed_npz(p_cal_only)

    with pytest.raises(ValueError, match="quantile_levels"):
        v13_runner._aligner_declared_quantile_levels(
            {"q": np.zeros((3, 9)), "quantile_levels": None}
        )

    # POST writer canonicalizes cal_q independently when cal is swapped .05/.10 and ev is canonical
    swap_idx = [0, 2, 1, 3, 4, 5, 6, 7, 8]
    swap_lv = tuple(float(ge.QUANTILE_LEVELS_9[i]) for i in swap_idx)

    class _SplitSwapAligner:
        params_ = None

        def __init__(self, market: str = "US") -> None:
            self.market = market

        def fit(self, c: dict[str, np.ndarray]) -> None:
            return None

        def transform(
            self, d: dict[str, np.ndarray], use_online_pid: bool = True
        ) -> dict[str, np.ndarray]:
            out = {k: np.asarray(v).copy() for k, v in d.items()}
            if not use_online_pid:  # cal transform emits swapped .05/.10
                out["q"] = np.asarray(d["q"])[:, swap_idx]
                out["quantile_levels"] = np.asarray(swap_lv, dtype=np.float64)
            else:
                out["quantile_levels"] = np.asarray(ge.QUANTILE_LEVELS_9, dtype=np.float64)
            return out

    monkeypatch.setattr(v13_runner, "ParetoConformalPostTrainingAligner", _SplitSwapAligner)
    c_in, e_in, _ = v13_runner.load_and_verify_sealed_npz(p_base)
    p_sw = tmp_path / "saved_split_swap.npz"
    v13_runner._worker_align_and_audit(
        ("US", "MARS_TITAN_MODEL", "F1_sw__s42", c_in, e_in, False, {}, str(p_sw))
    )
    c_rt, _, _ = v13_runner.load_and_verify_sealed_npz(p_sw)
    assert np.allclose(c_rt["q"], c_in["q"], atol=1e-6)
    monkeypatch.undo()

    # 2. P0-2: single contestant cannot hijack legacy all-finite ref's target_valid!
    ref_no_tv = {k: v.copy() for k, v in bd.items() if k != "ev_target_valid"}
    p_ref_leg = tmp_path / "ref_no_tv.npz"
    np.savez(p_ref_leg, **ref_no_tv)
    cand_hijack = dict(ref_no_tv)
    tv_hij = np.ones(12 * 20, dtype=bool)
    tv_hij[0] = False
    cand_hijack["ev_target_valid"] = tv_hij
    p_hij = tmp_path / "cand_hijack.npz"
    np.savez(p_hij, **cand_hijack)
    _, e_ref_leg, _ = v13_runner.load_and_verify_sealed_npz(p_ref_leg)
    _, e_hij, _ = v13_runner.load_and_verify_sealed_npz(p_hij)
    rs_h: list[str] = []
    assert v13_runner._align_ev_to_ref(e_hij, e_ref_leg, rs_h) is None
    assert "target_valid_mismatch" in rs_h

    # Explicit BEFORE/AFTER caller-array .tobytes() immutability proof!
    can_imm = m38.load_canonical_eval_arrays(p_base)
    snap_before = {
        k: np.asarray(v).tobytes() for k, v in can_imm.items() if isinstance(v, np.ndarray)
    }
    _ = m38.audit_model_full_38metrics_and_robustness(
        can_imm, market="US", model_id="imm", run_robustness=False
    )
    for k, b0 in snap_before.items():
        assert np.asarray(can_imm[k]).tobytes() == b0

    # 3. P0-3: negative raw_nan_count rejected; direct audit counts vol=NaN; Grand Ensemble
    #    inherits member raw NaN counts; missing campaign root & TYPO market fail closed;
    #    validate_strict_all_models_coverage requires explicit nan_count & quantile_levels_declared
    d_neg = {k: v.copy() for k, v in bd.items()}
    d_neg["ev_prob_up"] = np.full(12 * 20, 0.5, dtype=np.float32)
    d_neg["ev_prob_up"][0] = np.nan
    d_neg["ev_raw_nan_count"] = np.asarray(-1, dtype=np.int64)
    p_neg = tmp_path / "neg_nan.npz"
    np.savez(p_neg, **d_neg)
    with pytest.raises(ValueError, match="negative"):
        v13_runner.load_and_verify_sealed_npz(p_neg)
    with pytest.raises(ValueError, match="negative"):
        m38.load_canonical_eval_arrays(p_neg)

    pnl_d = _oracle_panel(n_sess=4, n_assets=8, seed=19)
    vol_nan = pnl_d["vol"].copy()
    vol_nan[0] = np.nan
    aud_direct = m38.audit_model_full_38metrics_and_robustness(
        dict(
            pred=pnl_d["pred"],
            y=pnl_d["y"],
            q=pnl_d["q"],
            vol=vol_nan,
            adv=pnl_d["adv"],
            aid=pnl_d["aid"],
            bounds=pnl_d["bounds"],
            quantile_levels=ge.QUANTILE_LEVELS_9,
        ),
        market="US",
        model_id="direct_vol_nan",
        run_robustness=False,
    )
    assert aud_direct["metrics_42"]["nan_count"] == 1

    # Grand Ensemble inherits member ev_raw_nan_count=4, cal_raw_nan_count=3 into saved NPZ!
    d_m1 = {k: v.copy() for k, v in bd.items()}
    d_m1["ev_raw_nan_count"] = np.asarray(4, dtype=np.int64)
    d_m1["cal_raw_nan_count"] = np.asarray(3, dtype=np.int64)
    d_m2 = {k: v.copy() for k, v in bd.items()}
    d_m2["ev_pred"] = (d_m2["ev_pred"] * 0.9 + 0.001).astype(np.float32)
    d_m2["cal_pred"] = (d_m2["cal_pred"] * 0.9 + 0.001).astype(np.float32)
    p_m1, p_m2 = tmp_path / "m1.npz", tmp_path / "m2.npz"
    np.savez(p_m1, **d_m1)
    np.savez(p_m2, **d_m2)
    save_ge = tmp_path / "ge_saved"
    mk_r = lambda mid, bmid, pth: v13_runner.DiscoveredRun(  # noqa: E731
        market="US",
        arm="moderno",
        group="MARS_TITAN_MODEL",
        family="F1",
        model_id=mid,
        base_model_id=bmid,
        seed=42,
        ablated_block=None,
        source_tag="t",
        source_dir="t",
        path=pth,
    )
    _ = v13_runner.audit_v13_market_arm(
        market="US",
        arm="moderno",
        ours_runs=[mk_r("F1_m1__s42", "F1_m1", p_m1), mk_r("F2_m2__s42", "F2_m2", p_m2)],
        rival_runs=[],
        n_workers=1,
        save_aligned_dir=save_ge,
    )
    for ens_name in ("MARS_TITAN_GRAND_V13_ENSEMBLE.npz", "MARS_TITAN_GRAND_V13_RAW_ENS.npz"):
        _, _, ens_meta = v13_runner.load_and_verify_sealed_npz(
            save_ge / "US" / "moderno" / ens_name
        )
        assert ens_meta["nan_ev"] >= 4 and ens_meta["nan_cal"] >= 3

    with pytest.raises(FileNotFoundError, match="does not exist"):
        v13_runner.discover_v13_npzs(campaign_dirs=[tmp_path / "missing_camp_root"])
    with pytest.raises(ValueError, match="Unrecognized market"):
        v13_runner.discover_v13_npzs(campaign_dirs=[tmp_path], markets=("US", "TYPO"))

    # Missing explicit nan_count or quantile_levels_declared fails strict coverage!
    for drop_k in ("nan_count", "quantile_levels_declared"):
        m_miss = _base_m42()
        m_miss.pop(drop_k)
        arm_miss = {
            "US__moderno": {
                "market": "US",
                "arm": "moderno",
                "our_models": [{"model_id": "F1__s42", "metrics_42": m_miss}],
                "external_rivals": [],
            }
        }
        assert v13_runner.validate_strict_all_models_coverage(arm_miss)["passed"] is False

    # 4. P0-4: constant FP64 [3276.8, 3276.8, 3276.8] -> exact [0, 0, 0] cash in BOTH evaluators;
    #    supplied holdings (2e-12, 0) with all-True investable are NOT renormalized to (1, 0)!
    c_pred = np.array([3276.8, 3276.8, 3276.8], dtype=np.float64)
    p_const = m38._compute_session_portfolio_series(
        pred=c_pred,
        y=np.array([0.01, -0.02, 0.03]),
        vol=np.full(3, 0.02),
        adv=np.full(3, 5e7),
        aid=np.arange(3, dtype=np.int64),
        bounds=[(0, 3)],
        market="US",
    )
    assert np.array_equal(p_const["w_all"], np.zeros(3))
    g_const = ge.evaluate_granular_six_dimensions(
        y=np.array([0.01, -0.02, 0.03]),
        pred=c_pred,
        bounds=[(0, 3)],
        volatility=np.full(3, 0.02),
        liquidity=np.full(3, 5e7),
    )
    assert g_const["dim6_economics"]["turnover_mean"] == 0.0

    g_tiny = ge.evaluate_granular_six_dimensions(
        y=np.array([0.1, 0.0]),
        pred=np.array([1.0, -1.0]),
        bounds=[(0, 2)],
        portfolio_weights=np.array([2e-12, 0.0]),
        investable=np.array([True, True]),
        spread_bps=0.0,
        impact_eta=0.0,
    )
    assert g_tiny["dim6_economics"]["gross_mean_bps"] == pytest.approx(2e-13 * 1e4, rel=1e-9)


def test_codex_final_p1_masks_econ_cagr_es_packed_macro_post_pert_and_consumers(
    tmp_path: Path,
) -> None:
    # 1. Full-array mask validation BEFORE liquidity slicing: target_valid=[2, 1, 1] rejected!
    with pytest.raises(ValueError, match="fail-closed"):
        ge.evaluate_liquid_top_third_stratification(
            y=np.array([0.01, 0.02, 0.03]),
            pred=np.array([1.0, 2.0, 3.0]),
            bounds=[(0, 3)],
            liquidity=np.array([1e6, 5e6, 5e7]),
            target_valid=np.array([2, 1, 1]),
        )

    # 2. Protocol 9b horizon_mask: reject non-binary 2 and wrong-width (4, 3) vs (4, 2) targets!
    with pytest.raises(ValueError, match="non-binary"):
        v13_runner._validate_horizon_mask(np.array([[2.0], [1.0]]), 2, 1)
    with pytest.raises(ValueError, match="cols"):
        v13_runner._validate_horizon_mask(np.ones((4, 3)), 4, 2)

    # 3. Execution economics harmony: US crypto-only session -> BOTH master & granular = 19.3842 bps
    g_cr = ge.evaluate_granular_six_dimensions(
        y=np.array([0.0, 0.0]),
        pred=np.array([1.0, -1.0]),
        bounds=[(0, 2)],
        volatility=np.array([0.02, 0.02]),
        liquidity=np.array([5e7, 5e7]),
        asset_ids=np.array([0, 1], dtype=np.int64),
        market="US",
        is_crypto=np.array([True, True]),
    )
    total_cost_bps = (
        g_cr["dim6_economics"]["linear_cost_bps"] + g_cr["dim6_economics"]["impact_cost_bps"]
    )
    assert total_cost_bps == pytest.approx(19.38420, abs=1e-3)

    # CN equity day with +12% return: toggling target_valid leaves execution cost (lock slip) exact!
    cn_a = m38._compute_session_portfolio_series(
        pred=np.array([1.0, -1.0]),
        y=np.array([0.12, 0.0]),
        vol=np.array([0.02, 0.02]),
        adv=np.array([5e7, 5e7]),
        aid=np.array([0, 1], dtype=np.int64),
        bounds=[(0, 2)],
        market="CN",
        target_valid=np.array([True, True]),
    )
    cn_b = m38._compute_session_portfolio_series(
        pred=np.array([1.0, -1.0]),
        y=np.array([0.12, 0.0]),
        vol=np.array([0.02, 0.02]),
        adv=np.array([5e7, 5e7]),
        aid=np.array([0, 1], dtype=np.int64),
        bounds=[(0, 2)],
        market="CN",
        target_valid=np.array([False, True]),
    )
    assert cn_a["cost_1x"][0] == cn_b["cost_1x"][0]

    # 4. FP64 wealth/CAGR limit (expm1(709.5/252) -> ~1.3549863e308) & 1-session ES (-1.0 not 0.0)
    r_near_max = np.array([math.expm1(709.5 / 252.0)])
    ws_nm = ge.wealth_curve_stats(r_near_max, periods_per_year=252.0)
    ec_nm = _econ(r_near_max)
    assert math.isfinite(ws_nm["cagr"]) and ws_nm["cagr"] == pytest.approx(1.3549863e308, rel=1e-5)
    assert math.isfinite(ec_nm["cagr"]) and ec_nm["cagr"] == pytest.approx(1.3549863e308, rel=1e-5)
    assert math.isinf(_econ(np.array([16.0, 16.0]))["cagr"])

    g_es1 = ge.evaluate_granular_six_dimensions(
        y=np.array([-1.0, 1.0]),
        pred=np.array([1.0, -1.0]),
        bounds=[(0, 2)],
        portfolio_weights=np.array([1.0, 0.0]),
        spread_bps=0.0,
        impact_eta=0.0,
    )
    assert g_es1["dim6_economics"]["cvar_95_1x"] == pytest.approx(-1.0, abs=1e-12)

    # 5. Packed macro binding with identical col 0 == col 1: macro = x[:, 1:2] MUST bind to col 1!
    x_dup = torch.tensor([[1.0, 1.0, 2.0], [3.0, 3.0, 4.0], [5.0, 5.0, 6.0], [7.0, 7.0, 8.0]])
    mac_view = x_dup[:, 1:2]
    for sd_i in range(10):
        xp_d, mp_d = v13_runner._extract_input_x_and_macro(
            {"x": x_dup, "macro": mac_view},
            torch.device("cpu"),
            noise_sigma=0.2,
            drop_rate=0.5,
            gen=torch.Generator().manual_seed(100 + sd_i),
        )
        assert mp_d is not None and torch.equal(xp_d[:, 1:2], mp_d)

    # 6. Post-perturbation finite gate: x[:, 0] / x[:, 0] passes clean, fails dropout=1.0 -> strict!
    class _DivSelfModel(torch.nn.Module):
        def forward(
            self, x: torch.Tensor, macro: torch.Tensor | None = None
        ) -> dict[str, torch.Tensor]:
            return {"y_hat": x[:, 0] / x[:, 0]}

    s_ones = {
        "day_int": torch.tensor(19500, dtype=torch.int64),
        "x": torch.ones((4, 2), dtype=torch.float32),
        "target_returns": torch.zeros((4, 1), dtype=torch.float32),
        "realized_vol": torch.full((4,), 0.02),
        "adv_usd": torch.full((4,), 5e7),
        "asset_ids": torch.arange(4, dtype=torch.int64),
    }
    arch_ones = (
        np.full(4, 19500, dtype=np.int64),
        np.arange(4, dtype=np.int64),
        np.ones(4, dtype=np.float64),
    )
    res_div = v13_runner.run_real_input_x_perturbation(
        _DivSelfModel(),
        [s_ones],
        market="US",
        device=torch.device("cpu"),
        noise_sigmas=(),
        dropout_rates=(1.0,),
        archived_pre=arch_ones,
        strict_replay=False,
    )
    assert res_div["clean_replay_vs_archived_pre"]["verified"] is True
    assert res_div["perturbations"]["input_x_feature_dropout_100pct"]["nan_count"] == 4
    assert res_div["perturbations_interpretable"] is False
    with pytest.raises(RuntimeError, match="nonfinite_perturbed_predictions"):
        v13_runner.run_real_input_x_perturbation(
            _DivSelfModel(),
            [s_ones],
            market="US",
            device=torch.device("cpu"),
            noise_sigmas=(),
            dropout_rates=(1.0,),
            archived_pre=arch_ones,
            strict_replay=True,
        )

    # 7. _SessionDictPerturbAdapter honors warmup_sessions & _unique_ckpt_key avoids collisions
    import train_and_certify_5families_fp32 as tc5

    warm_calls: list[int] = []

    class _StatefulDummy(torch.nn.Module):
        def forward(self, b: dict[str, Any], state: Any = None) -> dict[str, torch.Tensor]:
            n_r = int(b["prices"].shape[0])
            val = float(state or 0.0)
            return {"alpha": torch.full((n_r, 1), val, dtype=torch.float32)}

        def step_matured(self, out: Any, batch: Any, y_ret: torch.Tensor, **_: Any) -> float:
            warm_calls.append(1)
            return float(len(warm_calls))

    orig_f, orig_s = tc5._forward_model, tc5._step_model_matured
    try:
        tc5._forward_model = lambda m, b, st: m(b, st)  # type: ignore[assignment]
        tc5._step_model_matured = lambda m, o, batch, y_ret, keep_grad=False: m.step_matured(  # type: ignore[assignment]
            o, batch, y_ret
        )
        adp_w = v13_runner._SessionDictPerturbAdapter(_StatefulDummy(), dims={})
        mk_sd = lambda d: {  # noqa: E731
            "day_int": torch.tensor(d, dtype=torch.int64),
            "prices": torch.ones((4, 3), dtype=torch.float32),
            "target_returns": torch.zeros((4, 1), dtype=torch.float32),
            "realized_vol": torch.full((4,), 0.02),
            "adv_usd": torch.full((4,), 5e7),
            "asset_ids": torch.arange(4, dtype=torch.int64),
        }
        res_w = v13_runner.run_real_input_x_perturbation(
            adp_w,
            [mk_sd(19510)],
            market="US",
            device=torch.device("cpu"),
            noise_sigmas=(),
            dropout_rates=(),
            warmup_sessions=[mk_sd(19508), mk_sd(19509)],
        )
        assert res_w["n_warmup_sessions"] == 2 and len(warm_calls) == 3
    finally:
        tc5._forward_model = orig_f  # type: ignore[assignment]
        tc5._step_model_matured = orig_s  # type: ignore[assignment]

    ck_list = [Path("/tmp/a/best.pt"), Path("/tmp/b/best.pt")]
    used_k: set[str] = set()
    keys_out = [v13_runner._unique_ckpt_key(p, ck_list, used_k) for p in ck_list]
    assert len(set(keys_out)) == 2 and keys_out == ["a__best", "b__best"]

    # 8. DM rival selection excludes Zero__s7!
    p_solo = tmp_path / "dm_base.npz"
    _write_v14_npz(p_solo, tv_ev=np.ones(12 * 20, dtype=bool), seed=91)
    r_ours = v13_runner.DiscoveredRun(
        market="US",
        arm="moderno",
        group="MARS_TITAN_MODEL",
        family="F1",
        model_id="F1__s42",
        base_model_id="F1",
        seed=42,
        ablated_block=None,
        source_tag="t",
        source_dir="t",
        path=p_solo,
    )
    r_z7 = v13_runner.DiscoveredRun(
        market="US",
        arm="moderno",
        group="EXTERNAL_SOTA_RIVAL",
        family="RIVAL",
        model_id="Zero__s7",
        base_model_id="Zero",
        seed=7,
        ablated_block=None,
        source_tag="t",
        source_dir="t",
        path=p_solo,
    )
    arm_z7 = v13_runner.audit_v13_market_arm(
        market="US", arm="moderno", ours_runs=[r_ours], rival_runs=[r_z7], n_workers=1
    )
    assert arm_z7 is not None and arm_z7["diebold_mariano_hac"] == {}

    # 9. Protocol 3 CLI export on 0-rival arm sets scoreboard_available=False & win_rate_pct=None!
    camp_p3 = tmp_path / "camp_p3" / "US"
    camp_p3.mkdir(parents=True)
    _write_v14_npz(
        camp_p3 / "f1__F1_solo__US__moderno__s42.npz",
        tv_ev=np.ones(12 * 20, dtype=bool),
        seed=92,
    )
    out_p3 = tmp_path / "out_p3"
    rc_p3 = v13_runner.main(
        [
            "--campaign-root",
            str(camp_p3.parent),
            "--rivals-root",
            str(tmp_path / "no_rivals_dir"),
            "--out-dir",
            str(out_p3),
            "--markets",
            "US",
            "--arms",
            "moderno",
            "--workers",
            "1",
        ]
    )
    assert rc_p3 == 0
    summary_p3 = json.loads((out_p3 / "summary_report_v13.json").read_text(encoding="utf-8"))
    p3_arm = summary_p3["protocol_3_cross_market_generalization"]["US__moderno"]
    assert p3_arm["scoreboard_available"] is False
    assert p3_arm["scoreboard_win_rate_pct"] is None

    # 10. Protocol 9 causal forecast noise scale: appending a volatile future session does NOT
    #     alter earlier sessions' perturbed noise standard deviation!
    pnl9 = _oracle_panel(n_sess=8, n_assets=10, seed=66)
    n9 = len(pnl9["y"])
    # Append 2 wild-scale future sessions (1000x larger predictions)
    pnl9_ext = {
        "pred": np.r_[pnl9["pred"], np.full(20, 1000.0) * np.tile([1.0, -1.0], 10)],
        "y": np.r_[pnl9["y"], np.zeros(20)],
        "q": np.vstack([pnl9["q"], pnl9["q"][:20]]),
        "vol": np.r_[pnl9["vol"], np.full(20, 0.02)],
        "adv": np.r_[pnl9["adv"], np.full(20, 5e7)],
        "aid": np.r_[pnl9["aid"], np.tile(np.arange(10, dtype=np.int64), 2)],
        "day": np.r_[pnl9["day"], np.repeat([19008, 19009], 10)],
        "bounds": pnl9["bounds"] + [(n9, n9 + 10), (n9 + 10, n9 + 20)],
        "quantile_levels": ge.QUANTILE_LEVELS_9,
    }
    captured_p_noisy: list[np.ndarray] = []
    orig_port_fn = m38._compute_session_portfolio_series

    def _capture_port(*args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        p_in = kwargs.get("pred", args[0] if args else None)
        if p_in is not None:
            captured_p_noisy.append(np.asarray(p_in, dtype=np.float64).copy())
        return orig_port_fn(*args, **kwargs)

    m38._compute_session_portfolio_series = _capture_port  # type: ignore[assignment]
    try:
        m38.audit_model_full_38metrics_and_robustness(
            dict(pnl9, quantile_levels=ge.QUANTILE_LEVELS_9),
            market="US",
            model_id="p9_base",
            run_robustness=True,
        )
        base_g1 = captured_p_noisy[1].copy()  # first gauss_1pct perturbation
        captured_p_noisy.clear()
        m38.audit_model_full_38metrics_and_robustness(
            pnl9_ext, market="US", model_id="p9_ext", run_robustness=True
        )
        ext_g1 = captured_p_noisy[1].copy()
    finally:
        m38._compute_session_portfolio_series = orig_port_fn  # type: ignore[assignment]
    assert np.array_equal(base_g1, ext_g1[:n9])


def test_codex_approve_audit_all_11_witnesses_closed(tmp_path: Path) -> None:
    """Close ALL 11 findings (5 P0 + 6 P1) from `/tmp/codex_v14_packC_approve.md` (`#1346`)."""
    import sys

    import torch

    # 1. P0-5: CC rate contradiction with explicit x AND impossible `(0,1,2,0), x=1` transitions
    riv_ok = [{"model_id": "R", "metrics_42": _base_m42(var05_cc_p=0.5, var05_cc_pass=True)}]
    for bad_cc_row in (
        # Explicit x=1 contradicts rate=0.4 (implies x=2) on 5-session (2,1,1,0)
        _base_m42(
            var05_n00=2,
            var05_n01=1,
            var05_n10=1,
            var05_n11=0,
            var05_n_violations=1,
            var05_rate=0.4,
            var05_cc_p=0.3539175130,
            var05_cc_pass=True,
            var05_cc_testable=True,
        ),
        # (0,1,2,0) forces sequence 1010 -> x=2 (p_cc=0.0053481481); x=1 is impossible!
        _base_m42(
            var05_n00=0,
            var05_n01=1,
            var05_n10=2,
            var05_n11=0,
            var05_n_violations=1,
            var05_rate=0.25,
            var05_cc_p=0.0602161866,
            var05_cc_pass=True,
            var05_cc_testable=True,
        ),
        # Same (0,1,2,0) with omitted x and rate still uniquely forces x=2 -> rejects 0.060216!
        {
            k: v
            for k, v in _base_m42(
                var05_n00=0,
                var05_n01=1,
                var05_n10=2,
                var05_n11=0,
                var05_cc_p=0.0602161866,
                var05_cc_pass=True,
                var05_cc_testable=True,
            ).items()
            if k not in ("var05_n_violations", "var05_rate")
        },
        # Disconnected (2,0,0,2) and flow-unbalanced (0,0,2,0)
        _base_m42(var05_n00=2, var05_n01=0, var05_n10=0, var05_n11=2, var05_n_violations=3),
        _base_m42(var05_n00=0, var05_n01=0, var05_n10=2, var05_n11=0, var05_n_violations=2),
    ):
        with pytest.raises(ValueError):
            m38.build_sota_dominance_scoreboard(
                our_audits=[{"model_id": "M", "metrics_42": bad_cc_row}],
                rival_audits=riv_ok,
            )

    # 2. Additional P0: direct master audit verifies `day` against 2024 holdout seal and `max_day`
    pnl_seal = _oracle_panel(n_sess=2, n_assets=4, seed=71)
    pnl_seal["quantile_levels"] = ge.QUANTILE_LEVELS_9
    pnl_holdout = dict(pnl_seal, day=np.full(8, 19723, dtype=np.int64), max_day=19722)
    with pytest.raises(ValueError, match="SEALED 2024\\+ HOLDOUT VIOLATION"):
        m38.audit_model_full_38metrics_and_robustness(
            pnl_holdout, market="US", model_id="M_seal_lie", run_robustness=False
        )
    pnl_holdout_nomax = {k: v for k, v in pnl_holdout.items() if k != "max_day"}
    with pytest.raises(ValueError, match="SEALED 2024\\+ HOLDOUT VIOLATION"):
        m38.audit_model_full_38metrics_and_robustness(
            pnl_holdout_nomax, market="US", model_id="M_seal_nomax", run_robustness=False
        )
    pnl_ok_nomax = {k: v for k, v in pnl_seal.items() if k != "max_day"}
    aud_ok_seal = m38.audit_model_full_38metrics_and_robustness(
        pnl_ok_nomax, market="US", model_id="M_seal_ok", run_robustness=False
    )
    assert aud_ok_seal["metrics_42"]["max_day_verified_lt_2024"] == int(np.max(pnl_seal["day"]))
    with pytest.raises(ValueError, match="supplied max_day"):
        m38.audit_model_full_38metrics_and_robustness(
            dict(pnl_seal, max_day=int(np.max(pnl_seal["day"])) + 5),
            market="US",
            model_id="M_seal_mismatch",
            run_robustness=False,
        )

    # 3. P0 (9b): Investable-only per-day rank gate + live non-integer asset_ids rejected
    n24 = 24
    p24 = np.arange(n24, dtype=np.float64) / 32768.0
    p24_arch = p24.copy()
    p24_arch[11], p24_arch[12] = p24_arch[12], p24_arch[11]
    inv24 = np.zeros(n24, dtype=bool)
    inv24[11] = True
    inv24[12] = True

    class _FirstColModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, 0]

    sess24 = [
        {
            "day_int": 19100,
            "x": torch.tensor(np.column_stack([p24, np.zeros(n24)]), dtype=torch.float32),
            "target_returns": torch.tensor(
                [0.01 if j == 11 else (-0.01 if j == 12 else 0.0) for j in range(n24)],
                dtype=torch.float32,
            ),
            "asset_ids": torch.arange(n24, dtype=torch.int64),
            "investable": torch.from_numpy(inv24),
        }
    ]
    arch24 = (np.full(n24, 19100, dtype=np.int64), np.arange(n24, dtype=np.int64), p24_arch)
    r_inv_gate = v13_runner.run_real_input_x_perturbation(
        _FirstColModel(),
        sess24,
        market="US",
        device=torch.device("cpu"),
        noise_sigmas=(),
        dropout_rates=(),
        archived_pre=arch24,
        strict_replay=False,
    )
    rep24 = r_inv_gate["clean_replay_vs_archived_pre"]
    assert rep24["min_daily_spearman_vs_archived_pre"] > 0.999
    assert rep24["min_daily_investable_spearman_vs_archived_pre"] == pytest.approx(-1.0, abs=1e-12)
    assert rep24["verified"] is False
    assert r_inv_gate["perturbations_interpretable"] is False
    with pytest.raises(RuntimeError, match="daily_investable"):
        v13_runner.run_real_input_x_perturbation(
            _FirstColModel(),
            sess24,
            market="US",
            device=torch.device("cpu"),
            noise_sigmas=(),
            dropout_rates=(),
            archived_pre=arch24,
            strict_replay=True,
        )
    # Live fractional asset_ids [0.25, 1.25] MUST raise ValueError (not cast to [0, 1])!
    sess_f_aid = [
        {
            "day_int": 19100,
            "x": torch.tensor([[0.1, 0.0], [0.2, 0.0]], dtype=torch.float32),
            "target_returns": torch.tensor([0.01, -0.01], dtype=torch.float32),
            "asset_ids": torch.tensor([0.25, 1.25], dtype=torch.float32),
        }
    ]
    with pytest.raises(ValueError, match="live asset_ids must have integer dtype"):
        v13_runner.run_real_input_x_perturbation(
            _FirstColModel(),
            sess_f_aid,
            market="US",
            device=torch.device("cpu"),
            noise_sigmas=(),
            dropout_rates=(),
            archived_pre=(
                np.array([19100, 19100], dtype=np.int64),
                np.array([0, 1], dtype=np.int64),
                np.array([0.1, 0.2], dtype=np.float64),
            ),
            strict_replay=False,
        )

    # 4. P0-2: Contestant all-False investable CANNOT hijack legacy ref (rival keeps non-cash P&L!)
    p_inv_base = tmp_path / "inv_hij_base.npz"
    _write_v14_npz(p_inv_base, tv_ev=np.ones(12 * 20, dtype=bool), seed=73)
    with np.load(p_inv_base, allow_pickle=False) as z_i:
        d_i = {k: z_i[k].copy() for k in z_i.files if k != "ev_investable"}
    p_riv_noinv = tmp_path / "riv_noinv.npz"
    p_hij_false = tmp_path / "hij_false.npz"
    np.savez(p_riv_noinv, **d_i)
    np.savez(p_hij_false, **dict(d_i, ev_investable=np.zeros(12 * 20, dtype=bool)))
    mk_run = lambda mid, grp, pth: v13_runner.DiscoveredRun(  # noqa: E731
        market="US",
        arm="moderno",
        group=grp,
        family="F1",
        model_id=mid,
        base_model_id=mid,
        seed=42,
        ablated_block=None,
        source_tag="t",
        source_dir="t",
        path=pth,
    )
    res_no_hij = v13_runner.audit_v13_market_arm(
        market="US",
        arm="moderno",
        ours_runs=[mk_run("F1_hij__s42", "MARS_TITAN_MODEL", p_hij_false)],
        rival_runs=[mk_run("LightGBM", "EXTERNAL_SOTA_RIVAL", p_riv_noinv)],
        n_workers=1,
    )
    assert res_no_hij is not None
    assert len(res_no_hij["our_models"]) == 0
    assert res_no_hij["alignment_manifest"]["skipped"][0]["model_id"] == "F1_hij__s42"
    assert (
        "investable_mismatch" in res_no_hij["alignment_manifest"]["skipped"][0]["mismatch_fields"]
    )
    # Rival is NOT rescored in cash!
    assert float(res_no_hij["external_rivals"][0]["metrics_42"]["turnover"]) > 0.5

    # 5a & 5b. P0: Strict slice coverage + exact scalar integer raw_nan_count
    slice_good_row = {"model_id": "F1__s42", "metrics_42": _base_m42()}
    riv_good_row = {"model_id": "LightGBM", "metrics_42": _base_m42()}
    mixed_arm = {
        "US__moderno": {
            "market": "US",
            "arm": "moderno",
            "our_models": [slice_good_row],
            "external_rivals": [riv_good_row],
            "asset_class_breakdown": {
                "has_mixed_equity_crypto": True,
                "slices": {
                    "equities_only": {
                        "our_models": [
                            {
                                "model_id": "F1__s42",
                                "metrics_42": {
                                    k: v
                                    for k, v in _base_m42().items()
                                    if k not in ("nan_count", "quantile_levels_declared")
                                },
                            }
                        ],
                        "external_rivals": [riv_good_row],
                    },
                    "crypto_only": {
                        "our_models": [slice_good_row],
                        "external_rivals": [riv_good_row],
                    },
                },
            },
        }
    }
    res_sl = v13_runner.validate_strict_all_models_coverage(mixed_arm)
    assert res_sl["passed"] is False
    assert any("equities_only" in v and "nan_count" in v for v in res_sl["violations"])
    assert any(
        "equities_only" in v and "quantile_levels_declared" in v for v in res_sl["violations"]
    )
    # Unified fractional nan_count=0.5 rejected!
    frac_arm = {
        "US__moderno": {
            "market": "US",
            "arm": "moderno",
            "our_models": [{"model_id": "F1__s42", "metrics_42": _base_m42(nan_count=0.5)}],
            "external_rivals": [riv_good_row],
        }
    }
    assert v13_runner.validate_strict_all_models_coverage(frac_arm)["passed"] is False
    # Malformed ev_raw_nan_count (-0.5, +0.5, [0, 4]) rejected in ALL THREE loaders!
    for idx_b, bad_cnt in enumerate((np.float64(-0.5), np.float64(0.5), np.array([0, 4]))):
        p_bad_cnt = tmp_path / f"bad_cnt_{idx_b}.npz"
        np.savez(p_bad_cnt, **dict(d_i, ev_raw_nan_count=bad_cnt))
        with pytest.raises(ValueError):
            v13_runner.load_and_verify_sealed_npz(p_bad_cnt)
        with pytest.raises(ValueError):
            m38.load_canonical_eval_arrays(p_bad_cnt)
        with pytest.raises(ValueError):
            v13_runner._load_archived_pre_npz(p_bad_cnt)

    # 6. P1: Legacy Zero worker never borrows cal_quantile_levels to mark undeclared ev_q declared!
    d_cal_only = {k: v.copy() for k, v in d_i.items() if k != "quantile_levels"}
    d_cal_only["cal_quantile_levels"] = np.asarray(ge.QUANTILE_LEVELS_9, dtype=np.float64)
    # Swap .05 (col 1) and .10 (col 2) in undeclared ev_q
    ev_q_sw = np.tile(np.asarray(ge.QUANTILE_LEVELS_9, dtype=np.float64), (12 * 20, 1))
    ev_q_sw[:, [1, 2]] = ev_q_sw[:, [2, 1]]
    d_cal_only["ev_q"] = ev_q_sw
    d_cal_only["ev_pred"] = np.zeros(12 * 20, dtype=np.float64)
    p_z_leg = tmp_path / "zero_cal_only_q.npz"
    np.savez(p_z_leg, **d_cal_only)
    c_zl, e_zl, m_zl = v13_runner.load_and_verify_sealed_npz(p_z_leg, require_quantile_levels=False)
    assert m_zl["quantile_levels"] is None
    z_aud = v13_runner._worker_align_and_audit(
        (
            "US",
            "EXTERNAL_SOTA_RIVAL",
            "Zero",
            c_zl,
            e_zl,
            False,
            {"input_quantile_levels": m_zl["quantile_levels"], "raw_nan_count": 0},
            None,
        )
    )
    assert z_aud["metrics_42"]["quantile_levels_declared"] is False

    # 7. P1: Scale-relative VaR floor (tiny 2e-12 gross position preserves breach!)
    viol_tiny, exc_tiny, _ = ge._compute_portfolio_var05_backtest(
        y_arr=np.array([-0.0004, 0.0], dtype=np.float64),
        q05=np.array([-0.0002, -0.0002], dtype=np.float64),
        q50=np.array([0.0, 0.0], dtype=np.float64),
        q95=np.array([0.0002, 0.0002], dtype=np.float64),
        w_all=np.array([2e-12, 0.0], dtype=np.float64),
        bounds=[(0, 2)],
        exposures=None,
        factor_cov=None,
        var_cov_mode="independent",
        var_ewma_decay=0.94,
        session_costs=np.array([0.0], dtype=np.float64),
        tail_adjust=False,
    )
    assert viol_tiny == [True]
    assert exc_tiny[0] == pytest.approx(-4e-16, rel=1e-6)

    # 8. P1 (9b): 1-D (4,) targets reject (4,3) horizon_mask; all-False mask fails strict_replay
    sess_1d_bad = [
        {
            "day_int": 19100,
            "x": torch.tensor([[0.1], [0.2], [0.3], [0.4]], dtype=torch.float32),
            "target_returns": torch.tensor([0.01, -0.01, 0.02, -0.02], dtype=torch.float32),
            "horizon_mask": torch.ones((4, 3), dtype=torch.bool),
            "asset_ids": torch.arange(4, dtype=torch.int64),
        }
    ]
    with pytest.raises(ValueError, match="horizon_mask cols 3 != 1"):
        v13_runner.run_real_input_x_perturbation(
            _FirstColModel(),
            sess_1d_bad,
            market="US",
            device=torch.device("cpu"),
            noise_sigmas=(),
            dropout_rates=(),
        )
    sess_zero_sc = [
        {
            "day_int": 19100,
            "x": torch.tensor([[0.1], [0.2], [0.3], [0.4]], dtype=torch.float32),
            "target_returns": torch.tensor([0.01, -0.01, 0.02, -0.02], dtype=torch.float32),
            "horizon_mask": torch.zeros(4, dtype=torch.bool),
            "asset_ids": torch.arange(4, dtype=torch.int64),
        }
    ]
    arch4 = (
        np.full(4, 19100, dtype=np.int64),
        np.arange(4, dtype=np.int64),
        np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64),
    )
    r_zsc = v13_runner.run_real_input_x_perturbation(
        _FirstColModel(),
        sess_zero_sc,
        market="US",
        device=torch.device("cpu"),
        noise_sigmas=(),
        dropout_rates=(),
        archived_pre=arch4,
        strict_replay=False,
    )
    assert r_zsc["n_scored_obs"] == 0
    assert math.isnan(r_zsc["clean_baseline"]["session_mae"])
    assert r_zsc["perturbations_interpretable"] is False
    with pytest.raises(RuntimeError, match="zero_scored_observations"):
        v13_runner.run_real_input_x_perturbation(
            _FirstColModel(),
            sess_zero_sc,
            market="US",
            device=torch.device("cpu"),
            noise_sigmas=(),
            dropout_rates=(),
            archived_pre=arch4,
            strict_replay=True,
        )

    # 9a. P1: Granular capacity uses per-session AUM ($10M -> $5M cap at 5% max ADV, NOT $25M!)
    g_cr_cap = ge.evaluate_granular_six_dimensions(
        pred=np.array([1.0, -1.0], dtype=np.float64),
        y=np.array([0.01, -0.01], dtype=np.float64),
        bounds=[(0, 2)],
        market="US",
        volatility=np.array([0.02, 0.02], dtype=np.float64),
        liquidity=np.array([5e7, 5e7], dtype=np.float64),
        asset_ids=np.array([0, 1], dtype=np.int64),
        is_crypto=np.array([True, True], dtype=bool),
        portfolio_weights=np.array([0.5, -0.5], dtype=np.float64),
        execution_mode="open_to_close_200pct",
        max_adv_participation=0.05,
    )
    assert g_cr_cap["dim6_economics"]["capacity_adv_cap_musd"] == pytest.approx(5.0, rel=1e-9)

    # 9b. P1: CN +12% finite return preserves exact 56.2132 bps lock cost across ALL loaders & 9b!
    p_cn_lock = tmp_path / "cn_lock_witness.npz"
    np.savez(
        p_cn_lock,
        cal_pred=np.tile([1.0, -1.0], 20).astype(np.float64),
        cal_y=np.tile([0.01, -0.01], 20).astype(np.float64),
        cal_vol=np.full(40, 0.02, dtype=np.float64),
        cal_adv=np.full(40, 5e7, dtype=np.float64),
        cal_aid=np.tile([0, 1], 20).astype(np.int64),
        cal_day=np.repeat(np.arange(19000, 19020, dtype=np.int64), 2),
        cal_bounds=np.column_stack([np.arange(0, 40, 2), np.arange(2, 42, 2)]).astype(np.int64),
        ev_pred=np.array([1.0, -1.0], dtype=np.float64),
        ev_y=np.array([0.12, -0.01], dtype=np.float64),
        ev_vol=np.array([0.02, 0.02], dtype=np.float64),
        ev_adv=np.array([5e7, 5e7], dtype=np.float64),
        ev_aid=np.array([0, 1], dtype=np.int64),
        ev_day=np.array([19100, 19100], dtype=np.int64),
        ev_bounds=np.array([[0, 2]], dtype=np.int64),
        ev_target_valid=np.array([False, True], dtype=bool),
        quantile_levels=np.asarray(ge.QUANTILE_LEVELS_9, dtype=np.float64),
    )
    can_cn = m38.load_canonical_eval_arrays(p_cn_lock)
    port_can_cn = m38._compute_session_portfolio_series(
        pred=can_cn["pred"],
        y=can_cn["y"],
        vol=can_cn["vol"],
        adv=can_cn["adv"],
        aid=can_cn["aid"],
        bounds=can_cn["bounds"],
        market="CN",
        target_valid=can_cn["target_valid"],
    )
    assert float(port_can_cn["cost_1x"][0] * 1e4) == pytest.approx(56.2132034, abs=1e-4)
    _, ev_s_cn, _ = v13_runner.load_and_verify_sealed_npz(p_cn_lock)
    port_sealed_cn = m38._compute_session_portfolio_series(
        pred=ev_s_cn["pred"],
        y=ev_s_cn["y"],
        vol=ev_s_cn["vol"],
        adv=ev_s_cn["adv"],
        aid=ev_s_cn["aid"],
        bounds=[(int(lo), int(hi)) for lo, hi in ev_s_cn["bounds"]],
        market="CN",
        target_valid=ev_s_cn["target_valid"],
    )
    assert float(port_sealed_cn["cost_1x"][0] * 1e4) == pytest.approx(56.2132034, abs=1e-4)
    # Also verify Protocol 9b scorer preserves exact CN 56.2132 bps cost on ~target_valid_mask!
    sess_cn_lock = [
        {
            "day_int": 19100,
            "x": torch.tensor([[1.0], [-1.0]], dtype=torch.float32),
            "target_returns": torch.tensor([0.12, -0.01], dtype=torch.float32),
            "target_valid_mask": torch.tensor([False, True], dtype=torch.bool),
            "realized_vol": torch.tensor([0.02, 0.02], dtype=torch.float32),
            "adv_usd": torch.tensor([5e7, 5e7], dtype=torch.float32),
            "asset_ids": torch.tensor([0, 1], dtype=torch.int64),
        }
    ]
    cap_cn_9b: list[dict[str, np.ndarray]] = []
    orig_p9b_port = v13_runner._compute_session_portfolio_series

    def _spy_cn_9b(*args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        out_p = orig_p9b_port(*args, **kwargs)
        cap_cn_9b.append(out_p)
        return out_p

    v13_runner._compute_session_portfolio_series = _spy_cn_9b  # type: ignore[assignment]
    try:
        v13_runner.run_real_input_x_perturbation(
            _FirstColModel(),
            sess_cn_lock,
            market="CN",
            device=torch.device("cpu"),
            noise_sigmas=(),
            dropout_rates=(),
        )
    finally:
        v13_runner._compute_session_portfolio_series = orig_p9b_port  # type: ignore[assignment]
    assert float(cap_cn_9b[0]["cost_1x"][0] * 1e4) == pytest.approx(56.2132034, abs=1e-4)

    # 9c. P1: Protocol 9 Chan/Welford expanding SD avoids cancellation on 255x2^20 + (2^20+0.125)
    p_wf = np.full(256, float(2**20), dtype=np.float64)
    p_wf[-1] = float(2**20) + 0.125
    pnl_wf = {
        "pred": p_wf,
        "y": np.linspace(-0.01, 0.01, 256, dtype=np.float64),
        "vol": np.full(256, 0.02, dtype=np.float64),
        "adv": np.full(256, 5e7, dtype=np.float64),
        "aid": np.tile(np.arange(32, dtype=np.int64), 8),
        "day": np.repeat(np.arange(19000, 19008, dtype=np.int64), 32),
        "bounds": [(i * 32, (i + 1) * 32) for i in range(8)],
    }
    captured_wf: list[np.ndarray] = []
    orig_wf_fn = m38._compute_session_portfolio_series

    def _cap_wf(*args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        p_in = kwargs.get("pred", args[0] if args else None)
        if p_in is not None:
            captured_wf.append(np.asarray(p_in, dtype=np.float64).copy())
        return orig_wf_fn(*args, **kwargs)

    m38._compute_session_portfolio_series = _cap_wf  # type: ignore[assignment]
    try:
        m38.audit_model_full_38metrics_and_robustness(
            pnl_wf, market="US", model_id="p9_welford", run_robustness=True, perturbation_seed=77
        )
    finally:
        m38._compute_session_portfolio_series = orig_wf_fn  # type: ignore[assignment]
    # Last session (indices 224:256) in gauss_10pct perturbation (3rd perturbed pass) uses exact SD!
    # Check noise std on last session is ~0.10 * 0.0077972263 (~7.8e-4), NOT 0.10 * 1e-6 (1e-7)!
    diff_last_10 = captured_wf[3][224:256] - p_wf[224:256]
    assert float(np.std(diff_last_10)) > 1e-4

    # 10. P1: FP64 endpoint returns=[sys.float_info.max], periods_per_year=1 stays exact finite!
    ws_max = ge.wealth_curve_stats(np.array([sys.float_info.max], dtype=np.float64), 1.0)
    assert math.isfinite(ws_max["net_return_cum"])
    assert ws_max["net_return_cum"] == sys.float_info.max
    assert math.isfinite(ws_max["cagr"])
    assert ws_max["cagr"] == sys.float_info.max
    assert math.isfinite(ws_max["final_wealth"])

    # 11a. P1 (9b): dropout_rates=(1.0, 0.999) produce distinct keys & preserve all NaNs!
    class _NanOnAllZeroModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if float(torch.abs(x).sum()) == 0.0:
                return torch.full((x.shape[0],), float("nan"), dtype=torch.float32)
            return x[:, 0]

    sess_d = [
        {
            "day_int": 19100,
            "x": torch.ones((4, 32), dtype=torch.float32)
            * torch.tensor([[0.1], [0.2], [0.3], [0.4]]),
            "target_returns": torch.tensor([0.01, 0.02, 0.03, 0.04], dtype=torch.float32),
            "asset_ids": torch.arange(4, dtype=torch.int64),
        }
    ]
    r_dup = v13_runner.run_real_input_x_perturbation(
        _NanOnAllZeroModel(),
        sess_d,
        market="US",
        device=torch.device("cpu"),
        noise_sigmas=(),
        dropout_rates=(1.0, 0.999),
        archived_pre=arch4,
        strict_replay=False,
    )
    assert "input_x_feature_dropout_100pct" in r_dup["perturbations"]
    assert "input_x_feature_dropout_99.9pct" in r_dup["perturbations"]
    assert r_dup["perturbations"]["input_x_feature_dropout_100pct"]["nan_count"] == 4
    assert r_dup["perturbations_interpretable"] is False
    with pytest.raises(RuntimeError, match="nonfinite_perturbed_predictions"):
        v13_runner.run_real_input_x_perturbation(
            _NanOnAllZeroModel(),
            sess_d,
            market="US",
            device=torch.device("cpu"),
            noise_sigmas=(),
            dropout_rates=(1.0, 0.999),
            archived_pre=arch4,
            strict_replay=True,
        )

    # 11b. P1 (9b): Strided macro_slice=slice(0,4,2) & strided view x[:,::2] stay coherent!
    x_str = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [0.5, 1.5, 2.5, 3.5]], dtype=torch.float32
    )
    for use_meta in (True, False):
        sess_st: dict[str, Any] = {"x": x_str, "macro": x_str[:, ::2]}
        if use_meta:
            sess_st["macro_slice"] = slice(0, 4, 2)
        for n_sig, d_rt in ((0.25, 0.0), (0.0, 0.5)):
            x_p, m_p = v13_runner._extract_input_x_and_macro(
                sess_st,
                torch.device("cpu"),
                noise_sigma=n_sig,
                drop_rate=d_rt,
                gen=torch.Generator(device="cpu").manual_seed(99),
            )
            assert m_p is not None
            assert float(torch.max(torch.abs(m_p - x_p[:, ::2]))) == 0.0

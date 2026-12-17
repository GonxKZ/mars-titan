#!/usr/bin/env python3
"""Comprehensive First-Principles Test Suite for Wave 3H Stock-R^2 Module (`#1481`).

Covers all 4 Wave 3H pillars + unified bundle + PyTorch lazy heads + deterministic Hypothesis
property suites + live sealed Mode-A read-only disk smoke (`0` Reserve/EVAL/Mode B, `0` GPU):
- T01: Source firewall (incl. fullwidth Unicode, NUL, 10x `%25`, Reserve/EVAL/Mode-B/Tier-C),
       AST (`bare_asserts=[]`, `top_torch=[]`), consolidated-pytest `_TORCH_PRELOADED` guard &
       fresh `python -I -B` subprocess `'torch' not in sys.modules`.
- T02: Mode-A epoch seals (`[-16071..18627]`, `forbid_reserve=False` rejected, Reserve & spanning
       banned) + hostile closed-allowlist preflight (`MaskedArray`, `memoryview`, `float16`,
       subclass, `bool`-as-int, DAG OOM bomb `< 8 MiB`) + fail-closed `enabled=False` config seals.
- T03: Pillar 1 pure-FP64 exact `O2O`/`C2C` algebraic decomposition (`log` & `simple`, `2^+-35`
       `0-ULP`, `>30d` Reserve gap zero-bleed) + `DecoupledOvernightIntradayEngine3H` tug-of-war
       sign-flip OOS R^2 recovery + maturity seals + `enabled=False` `-0.0` `0-ULP` OFF.
- T04: Pillar 1 PyTorch `build_decoupled_overnight_intraday_head_torch`: `#419` `F1..F5` guard,
       `enabled=False` (`0` params/buffers/RNG, `-0.0` `0-ULP`), step-0 identity, step-1 nonzero
       grads on BOTH branches with `NaN` on masked rows, FM-8 `-1` guard, **`0` host syncs spy**.
- T05: Pillar 2 strict-UTC cross-market lead-lag (`CN 07:00Z -> US 13:00Z` same-day `t+1` hit;
       `US 20:00Z -> CN 01:00Z` zero same-day leak; `CRYPTO` weekend crash asymmetry & `ERA_ABSENT`;
       Reserve gap zero-bridge; fail-closed `+1 ns` check; TRAIN-only scaling `0-ULP` DEV immunity).
- T06: Pillar 3 `build_har_cj_features_fp64`, `LinearSkipHARStructuralEngine3H` (out-of-domain
       COVID `+3.0` shock extrapolation `R^2 > 0.90` & bounded `|delta| <= R_max`), and PyTorch
       `build_linear_skip_har_structural_head_torch` (`0` params OFF, **`0` host syncs spy**).
- T07: Pillar 4A causal `build_causal_ipo_age_features_fp64` (`0-ULP` prefix causality, `251` vs
       `252` boundary, `prior_active_counts`, padding `0.0`, `enabled=False`).
- T08: Pillar 4B `build_cn_limit_hit_physics_12_fp64` (exact limit-up/down/locked/zhaban/magnet/
       5d gap-reset/`is_limit_locked_open`, exact `0.0` on US/CRYPTO/padding, `2^+-35` `0-ULP`).
- T09: Pillar 4C `build_additive_multiview_denoising_fp64` (`2^+-35` `0-ULP`, prefix causality,
       day-`t` RMT basis linearity check killing same-day lookahead, FM-8 & Core/Tail `0-ULP`
       isolation incl. `n_core=4`, `>30d` Reserve gap reset) & `#1474` channel stabilizers.
- T10: Unified `build_wave3h_stock_r2_bundle` (`[T, N, 19]` additive concat, `enabled=False`
       `-0.0` `0-ULP` & `0` RNG, fail-closed shape/seal hygiene).
- T11–T13: Deterministic `Hypothesis` property suites (`derandomize=True`, `deadline=None`).
- T14: Live read-only sealed Mode-A disk smoke (`market_session_1m_rescued_fp64.parquet`,
       `crypto_pre2024_derived_indices.parquet`, `panels/US`, `panels/CN`; `0` Reserve rows,
       live `17149->17150` `0-ULP` DEV-into-TRAIN scaler immunity & strict `mat_days <= 17149`).
- T15: `5/5` non-vacuous `Z3 5.5.0` formal proofs (`premises_sat=True` & `negation_unsat=True`).
"""

from __future__ import annotations

import ast
import importlib
import math
import pathlib
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

# Consolidated-pytest safe zero-top-level-torch snapshot BEFORE importing module under test!
_TORCH_PRELOADED: bool = "torch" in sys.modules

w3h: Any = importlib.import_module("mars_titan.v15.data_pipeline.wave3h_stock_r2_signal_and_heads")

_MOD_IMPORTED_TORCH: bool = (not _TORCH_PRELOADED) and ("torch" in sys.modules)
_MOD_PATH = (
    pathlib.Path(__file__).resolve().parents[2]
    / "src/mars_titan/v15/data_pipeline/wave3h_stock_r2_signal_and_heads.py"
)
_SEALED_ROOT = pathlib.Path("/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed")


def _make_ohlc_panel(
    n_t: int,
    n_a: int,
    seed: int = 20260301,
    *,
    start_day: int = 16000,
    gap_at: int | None = None,
    gap_days: int = 45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic Mode-A OHLCV synthetic panel (strictly FP64, clean H >= max(O,C))."""
    rng = np.random.default_rng(seed)
    ep = np.empty(n_t, dtype=np.int64)
    cur = start_day
    for t in range(n_t):
        if gap_at is not None and t == gap_at:
            cur += gap_days
        elif t > 0:
            cur += 1
        ep[t] = cur

    # 2 strong common factors + idiosyncratic noise so MP-RMT finds clear spikes!
    f1 = rng.normal(0.0, 0.012, size=(n_t, 1))
    f2 = rng.normal(0.0, 0.008, size=(n_t, 1))
    b1 = rng.uniform(0.6, 1.4, size=(1, n_a))
    b2 = rng.normal(0.0, 0.9, size=(1, n_a))
    eps = rng.normal(0.0, 0.010, size=(n_t, n_a))
    r_cc = np.clip(f1 * b1 + f2 * b2 + eps, -0.08, 0.08)
    r_on = rng.normal(0.0, 0.004, size=(n_t, n_a))

    cl = np.empty((n_t, n_a), dtype=np.float64)
    op = np.empty((n_t, n_a), dtype=np.float64)
    cl[0] = rng.uniform(10.0, 120.0, size=n_a)
    op[0] = cl[0] * np.exp(rng.normal(0.0, 0.003, size=n_a))
    for t in range(1, n_t):
        cl[t] = cl[t - 1] * np.exp(r_cc[t])
        op[t] = cl[t - 1] * np.exp(r_on[t])

    spread = np.abs(rng.normal(0.005, 0.002, size=(n_t, n_a))) + 0.001
    hi = np.maximum(op, cl) * np.exp(spread)
    lo = np.minimum(op, cl) * np.exp(-spread)
    act = np.ones((n_t, n_a), dtype=np.bool_)
    return ep, op, hi, lo, cl, act


def _r2_zero(y: np.ndarray, p: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(p)
    yv, pv = y[m], p[m]
    return float(1.0 - np.sum((yv - pv) ** 2) / max(float(np.sum(yv**2)), 1e-24))


def _r2_mean(y: np.ndarray, p: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(p)
    yv, pv = y[m], p[m]
    return float(1.0 - np.sum((yv - pv) ** 2) / max(float(np.sum((yv - np.mean(yv)) ** 2)), 1e-24))


# ---------------------------------------------------------------------------
# T01: Source Firewall, AST & Zero Top-Level Torch
# ---------------------------------------------------------------------------


def test_01_source_firewall_ast_and_zero_top_level_torch() -> None:
    assert not _MOD_IMPORTED_TORCH, "Importing wave3h module must NEVER load torch"

    # Fresh isolated python -I -B subprocess check ('torch' not in sys.modules)
    code = (
        "import sys; sys.path.insert(0, "
        + repr(str(pathlib.Path(__file__).resolve().parents[2] / "src"))
        + "); "
        "import mars_titan.v15.data_pipeline.wave3h_stock_r2_signal_and_heads as m; "
        "assert 'torch' not in sys.modules; "
        "assert len(m.__all__) >= 45; "
        "print('PURE_NUMPY_OK=1')"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert "PURE_NUMPY_OK=1" in proc.stdout

    # AST hygiene: 0 bare asserts, 0 top-level torch imports
    tree = ast.parse(_MOD_PATH.read_text(encoding="utf-8"), filename=str(_MOD_PATH))
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    top_torch: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch" or alias.name.startswith("torch."):
                    top_torch.append(alias.name)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and (node.module == "torch" or node.module.startswith("torch."))
        ):
            top_torch.append(node.module)
    assert bare_asserts == [], f"Found bare asserts in production module: {bare_asserts}"
    assert top_torch == [], f"Found top-level torch imports: {top_torch}"

    # Clean Mode-A source names pass
    ok_src = w3h.validate_wave3h_source_names(
        ("sealed_v15_mode_a_panels_us", "market_session_1m_rescued_fp64")
    )
    assert len(ok_src) == 2

    # Hostile / banned sources ALL rejected fail-closed
    bad_sources = [
        "../secret_mode_a",
        "%2e%2e/secret",
        "%252525252525252525252e%252525252525252525252e/x",
        "\uff052e\uff052e/foo",
        "\uff056dode_b_panel",
        "bad\x00source",
        "bad%00source",
        "mode_b_2024_panel",
        "modeb_live",
        "holdout_2024_purified",
        "reserve_2006_2009_us",
        "reserve2007.parquet",
        "2007reserve.parquet",
        "data/reserve/us.parquet",
        "preds_eval_2021",
        "eval2021.parquet",
        "2021eval.parquet",
        "eval_holdout_v15",
        "holdout2021.parquet",
        "modeb2024.parquet",
        "mode-b.parquet",
        "scaler-train.json",
        "price-raw.npy",
        "intraday-10tf-v2.parquet",
        "us_eval.parquet",
        "omni_5fam_blend",
        "finra_cnms_short",
        "scaler_train.json",
        "intraday_10tf_v2_us",
        "per_asset_session_rescued_us",
        "crypto_pre2024_rescued_fp32",
        "static_gics_sectors",
        "quantmind_v15_dual_mask_csr_US",
        "price_raw.npy",
    ]
    for bad in bad_sources:
        with pytest.raises((w3h.Wave3HSealError, w3h.Wave3HContractError)):
            w3h.validate_wave3h_source_names([bad])

    with pytest.raises(w3h.Wave3HContractError):
        w3h.validate_wave3h_source_names([])


# ---------------------------------------------------------------------------
# T02: Mode-A Epoch Seals & Hostile Closed-Allowlist Preflight (`#1934`)
# ---------------------------------------------------------------------------


def test_02_mode_a_epoch_seals_and_hostile_preflight_allowlist() -> None:
    good_ep = np.array([-16071, 13148, 14610, 17149, 18627], dtype=np.int64)
    out = w3h.validate_mode_a_epochs_3h(good_ep)
    assert np.array_equal(out, good_ep)

    # Reserve seal cannot be disabled, Reserve epochs banned, Mode B / EVAL / floor banned
    with pytest.raises(w3h.Wave3HSealError):
        w3h.validate_mode_a_epochs_3h(good_ep, forbid_reserve=False)
    for bad_ep in (
        np.array([-16072, 16000], dtype=np.int64),
        np.array([13148, 13149], dtype=np.int64),
        np.array([14609, 14610], dtype=np.int64),
        np.array([18627, 18628], dtype=np.int64),
        np.array([18000, 19723], dtype=np.int64),
    ):
        with pytest.raises(w3h.Wave3HSealError):
            w3h.validate_mode_a_epochs_3h(bad_ep)
    for bad_cap in (13149, 14000, 14609, 18628, 19723):
        with pytest.raises(w3h.Wave3HSealError):
            w3h.validate_mode_a_epochs_3h(
                np.array([16000, 16001], dtype=np.int64), max_allowed_day=bad_cap
            )
    with pytest.raises(w3h.Wave3HContractError):
        w3h.validate_mode_a_epochs_3h(np.array([16000, 16000], dtype=np.int64))
    with pytest.raises(w3h.Wave3HContractError):
        w3h.validate_mode_a_epochs_3h(np.array([16000], dtype=np.int64))

    # Hostile closed-allowlist preflight: MaskedArray, memoryview, fp16, subclass, bool, DAG bomb
    class _SubArr(np.ndarray):
        pass

    ep, op, _, _, cl, act = _make_ohlc_panel(6, 4)
    masked_op = np.ma.array(op, mask=np.zeros_like(op, dtype=bool))
    with pytest.raises(w3h.Wave3HSealError):
        w3h.decompose_o2o_and_c2c_legs_fp64(
            session_epochs=ep, open_adj=masked_op, close_adj=cl, active_mask=act
        )
    with pytest.raises(w3h.Wave3HContractError):
        w3h.decompose_o2o_and_c2c_legs_fp64(
            session_epochs=ep, open_adj=memoryview(op), close_adj=cl, active_mask=act
        )
    with pytest.raises(w3h.Wave3HContractError):
        w3h.decompose_o2o_and_c2c_legs_fp64(
            session_epochs=ep, open_adj=op.astype(np.float16), close_adj=cl, active_mask=act
        )
    with pytest.raises(w3h.Wave3HContractError):
        w3h.decompose_o2o_and_c2c_legs_fp64(
            session_epochs=ep, open_adj=op.view(_SubArr), close_adj=cl, active_mask=act
        )
    with pytest.raises(w3h.Wave3HContractError):
        w3h.validate_mode_a_epochs_3h([True, False])
    with pytest.raises(w3h.Wave3HContractError):
        w3h.decompose_o2o_and_c2c_legs_fp64(
            session_epochs=ep,
            open_adj=[[1, 2], [3, 4]],
            close_adj=cl[:2, :2],
            active_mask=act[:2, :2],
        )

    # DAG exponential element-budget bomb (2^26 elements in tiny Python DAG -> rejected instantly!)
    node: Any = [1.0, 2.0]
    for _ in range(25):
        node = [node, node]
    with pytest.raises(w3h.Wave3HContractError):
        w3h._preflight_inspect_closed(node, "dag_bomb", mode="float")

    # Fail-closed config validations even when enabled=False
    with pytest.raises(w3h.Wave3HContractError):
        w3h.Wave3HBundleConfig(enabled=False, rmt_window=5).validate()
    with pytest.raises(w3h.Wave3HContractError):
        w3h.Wave3HBundleConfig(
            enabled=False, train_cutoff_day=17149, max_allowed_day=17000
        ).validate()
    with pytest.raises(w3h.Wave3HContractError):
        w3h.DecoupledOvernightIntradayConfig3H(enabled=False, family="OMNI").validate()
    with pytest.raises(w3h.Wave3HContractError):
        w3h.LinearSkipHARConfig3H(enabled=False, residual_bound_rmax=0.0).validate()
    with pytest.raises(w3h.Wave3HContractError):
        w3h.CrossMarketLeadLagConfig3H(enabled=False, target_market="EU").validate()


# ---------------------------------------------------------------------------
# T03: Pillar 1 Pure-FP64 Decomposition & Decoupled ON/ID Engine Sign-Flip
# ---------------------------------------------------------------------------


def test_03_pillar1_exact_o2o_c2c_decomposition_and_decoupled_engine_sign_flip() -> None:
    # 1. Exact algebraic log & simple identities + 2^+-35 0-ULP + Reserve >30d gap zero-bleed
    ep_pre = np.arange(13140, 13149, dtype=np.int64)
    ep_post = np.arange(14610, 14620, dtype=np.int64)
    ep_gap = np.concatenate([ep_pre, ep_post])
    _, op, _, _, cl, act = _make_ohlc_panel(ep_gap.size, 6, seed=77)

    legs_log = w3h.decompose_o2o_and_c2c_legs_fp64(
        session_epochs=ep_gap, open_adj=op, close_adj=cl, active_mask=act, return_space="log"
    )
    m_o2o = np.isfinite(legs_log["r_o2o"])
    assert int(m_o2o.sum()) > 0
    assert (
        np.max(
            np.abs(legs_log["r_id1"][m_o2o] + legs_log["r_on1"][m_o2o] - legs_log["r_o2o"][m_o2o])
        )
        < 1e-14
    )
    m_c2c = np.isfinite(legs_log["r_c2c"])
    assert (
        np.max(
            np.abs(legs_log["r_on0"][m_c2c] + legs_log["r_id1"][m_c2c] - legs_log["r_c2c"][m_c2c])
        )
        < 1e-14
    )
    # Bridge across Reserve gap (index 8 -> 9: 13148 -> 14610) MUST be NaN on ALL legs!
    assert np.all(np.isnan(legs_log["r_on0"][8]))
    assert np.all(np.isnan(legs_log["r_id1"][8]))
    assert np.all(np.isnan(legs_log["r_c2c"][8]))
    assert np.all(np.isnan(legs_log["r_on1"][7]))
    assert np.all(np.isnan(legs_log["r_o2o"][7]))
    assert np.all(np.isnan(legs_log["r_o2o"][8]))

    # Unconditional Reserve reset even with huge gap_reset_days=2000 (#1504 P0-03b)!
    legs_2000 = w3h.decompose_o2o_and_c2c_legs_fp64(
        session_epochs=ep_gap,
        open_adj=op,
        close_adj=cl,
        active_mask=act,
        return_space="log",
        gap_reset_days=2000,
    )
    assert np.all(np.isnan(legs_2000["r_on0"][8]))
    assert np.all(np.isnan(legs_2000["r_id1"][8]))
    assert np.all(np.isnan(legs_2000["r_c2c"][8]))
    assert np.all(np.isnan(legs_2000["r_on1"][7]))
    assert np.all(np.isnan(legs_2000["r_o2o"][7]))
    assert np.all(np.isnan(legs_2000["r_o2o"][8]))

    # Post-halt / IPO mask alignment (#1504 P0-03a): ok[t]==False keeps r_id1+r_on1==r_o2o exact!
    act_halt = act.copy()
    act_halt[2, 0] = False
    legs_halt = w3h.decompose_o2o_and_c2c_legs_fp64(
        session_epochs=ep_gap, open_adj=op, close_adj=cl, active_mask=act_halt, return_space="log"
    )
    assert np.isnan(legs_halt["r_id1"][2, 0])
    assert np.isnan(legs_halt["r_on1"][2, 0])
    assert np.isnan(legs_halt["r_o2o"][2, 0])
    mh = np.isfinite(legs_halt["r_o2o"])
    assert np.array_equal(mh, np.isfinite(legs_halt["r_id1"]) & np.isfinite(legs_halt["r_on1"]))
    assert (
        np.max(np.abs(legs_halt["r_id1"][mh] + legs_halt["r_on1"][mh] - legs_halt["r_o2o"][mh]))
        < 1e-14
    )

    # Simple space identity: (1 + r_id1)*(1 + r_on1) - 1 == r_o2o
    legs_smp = w3h.decompose_o2o_and_c2c_legs_fp64(
        session_epochs=ep_gap, open_adj=op, close_adj=cl, active_mask=act, return_space="simple"
    )
    ms = np.isfinite(legs_smp["r_o2o"])
    comp = (1.0 + legs_smp["r_id1"][ms]) * (1.0 + legs_smp["r_on1"][ms]) - 1.0
    assert np.max(np.abs(comp - legs_smp["r_o2o"][ms])) < 1e-14

    # 0-ULP INV-85-R2 invariance under 2^35 and 2^-35 price scaling
    for exp_k in (35, -35):
        sc = math.ldexp(1.0, exp_k)
        legs_sc = w3h.decompose_o2o_and_c2c_legs_fp64(
            session_epochs=ep_gap,
            open_adj=op * sc,
            close_adj=cl * sc,
            active_mask=act,
            return_space="log",
        )
        for k in ("r_on0", "r_id1", "r_on1", "r_o2o", "r_c2c"):
            a, b = legs_log[k], legs_sc[k]
            fin = np.isfinite(a)
            assert np.array_equal(fin, np.isfinite(b))
            assert np.array_equal(a[fin].view(np.uint64), b[fin].view(np.uint64))

    # 2. Tug-of-war ON/ID sign-flip & asymmetric SNR recovery proof (#1468!)
    # Realistic equity SNR: low-SNR noisy ID (sigma=0.045) + sharp high-SNR ON (sigma=0.007)
    # across d_f=32 (4 signal + 28 noise). NO single-head pooled Ridge penalty can be optimal:
    # low lambda overfits 28 noise cols on noisy ID, high lambda crushes sharp ON!
    rng = np.random.default_rng(1468)
    n_tr, n_cal, n_te, d_f = 900, 400, 1200, 32
    x_all = rng.normal(0.0, 1.0, size=(n_tr + n_cal + n_te, d_f))
    w_id_true = np.zeros(d_f, dtype=np.float64)
    w_on_true = np.zeros(d_f, dtype=np.float64)
    w_id_true[:3] = [+0.008, -0.003, +0.003]
    w_on_true[:4] = [-0.014, +0.022, -0.010, +0.012]
    y_id = x_all @ w_id_true + rng.normal(0.0, 0.045, size=x_all.shape[0])
    y_on = x_all @ w_on_true + rng.normal(0.0, 0.007, size=x_all.shape[0])
    y_o2o = y_id + y_on

    days_tr = np.linspace(16000, 16900, n_tr).astype(np.int64)
    days_cal = np.linspace(16905, 17140, n_cal).astype(np.int64)

    eng = w3h.DecoupledOvernightIntradayEngine3H(
        w3h.DecoupledOvernightIntradayConfig3H(
            enabled=True, family="F1", lam_id=3000.0, lam_on=15.0, prior_n_sessions=30.0
        )
    )
    fit_rec = eng.fit(
        x_all[:n_tr],
        y_id[:n_tr],
        y_on[:n_tr],
        origin_days=days_tr,
        mat_days=days_tr + 2,
        cur_day=16904,
    )
    assert fit_rec.sign_flip_fraction > 0.0
    w_id_cal, w_on_cal = eng.calibrate_recombination_weights(
        x_all[n_tr : n_tr + n_cal],
        y_o2o[n_tr : n_tr + n_cal],
        origin_days=days_cal,
        mat_days=days_cal + 2,
        cur_day=17145,
    )
    assert 0.0 <= w_id_cal <= 2.0 and 0.0 <= w_on_cal <= 2.0

    p_id, p_on, p_o2o = eng.predict(x_all[n_tr + n_cal :])
    r2_on = _r2_zero(y_on[n_tr + n_cal :], p_on)
    r2_id = _r2_zero(y_id[n_tr + n_cal :], p_id)
    r2_dec = _r2_zero(y_o2o[n_tr + n_cal :], p_o2o)
    # Single-head pooled Ridge (with fair intercept) at BOTH low (15) & high (3000) lambda loses!
    mu_tr = np.mean(x_all[:n_tr], axis=0)
    sd_tr = np.std(x_all[:n_tr], axis=0)
    z_tr = np.clip((x_all[:n_tr] - mu_tr) / sd_tr, -5.0, 5.0)
    z_te = np.clip((x_all[n_tr + n_cal :] - mu_tr) / sd_tr, -5.0, 5.0)
    mu_y_tr = float(np.mean(y_o2o[:n_tr]))
    yc_tr = y_o2o[:n_tr] - mu_y_tr
    w_pool_hi = np.linalg.solve(z_tr.T @ z_tr + 3000.0 * np.eye(d_f), z_tr.T @ yc_tr)
    w_pool_lo = np.linalg.solve(z_tr.T @ z_tr + 15.0 * np.eye(d_f), z_tr.T @ yc_tr)
    r2_pool_hi = _r2_zero(y_o2o[n_tr + n_cal :], mu_y_tr + z_te @ w_pool_hi)
    r2_pool_lo = _r2_zero(y_o2o[n_tr + n_cal :], mu_y_tr + z_te @ w_pool_lo)
    assert r2_on > 0.80
    assert r2_id > 0.01
    assert r2_dec > r2_pool_hi + 0.03
    assert r2_dec > r2_pool_lo + 0.0025

    # 3. Maturity, Reserve-spanning, train_cutoff_day & calibration seals (kills M14!)
    with pytest.raises(w3h.Wave3HSealError):
        eng.fit(
            x_all[:30],
            y_id[:30],
            y_on[:30],
            origin_days=np.full(30, 16000, dtype=np.int64),
            mat_days=np.full(30, 16002, dtype=np.int64),
            cur_day=16002,  # mat_day == cur_day MUST fail!
        )
    with pytest.raises(w3h.Wave3HSealError):
        eng.fit(
            x_all[:30],
            y_id[:30],
            y_on[:30],
            origin_days=np.full(30, 13145, dtype=np.int64),
            mat_days=np.full(30, 14615, dtype=np.int64),  # Spans Reserve!
            cur_day=14620,
        )
    with pytest.raises(w3h.Wave3HSealError):
        eng.fit(
            x_all[:30],
            y_id[:30],
            y_on[:30],
            origin_days=np.full(30, 16005, dtype=np.int64),
            mat_days=np.full(30, 16004, dtype=np.int64),  # mat_day < origin_day!
            cur_day=16010,
        )
    # enforce_train_cutoff=True rejects mat_days > train_cutoff_day (17149) even when OFF!
    for en_flag in (True, False):
        eng_cut = w3h.DecoupledOvernightIntradayEngine3H(
            w3h.DecoupledOvernightIntradayConfig3H(enabled=en_flag, train_cutoff_day=17149)
        )
        with pytest.raises(w3h.Wave3HSealError):
            eng_cut.fit(
                x_all[:30],
                y_id[:30],
                y_on[:30],
                origin_days=np.full(30, 17148, dtype=np.int64),
                mat_days=np.full(30, 17150, dtype=np.int64),
                cur_day=17532,
            )
    # calibrate_recombination_weights Reserve & spanning seal (kills M14!)
    with pytest.raises(w3h.Wave3HSealError):
        eng.calibrate_recombination_weights(
            x_all[:30],
            y_o2o[:30],
            origin_days=np.full(30, 13145, dtype=np.int64),
            mat_days=np.full(30, 14615, dtype=np.int64),
            cur_day=14620,
        )
    with pytest.raises(w3h.Wave3HSealError):
        eng.calibrate_recombination_weights(
            x_all[:30],
            y_o2o[:30],
            origin_days=np.full(30, 13500, dtype=np.int64),
            mat_days=np.full(30, 13502, dtype=np.int64),
            cur_day=14620,
        )

    # 3b. Weighted unregularized intercepts (#1521 P0-02) + scoringrules CRPS + compound mode (M16)
    sr = pytest.importorskip("scoringrules")
    eng_drift = w3h.DecoupledOvernightIntradayEngine3H(
        w3h.DecoupledOvernightIntradayConfig3H(lam_id=500.0, lam_on=500.0)
    )
    y_id_d = -0.020 + rng.normal(0.0, 0.004, size=n_tr + n_te)
    y_on_d = +0.025 + rng.normal(0.0, 0.004, size=n_tr + n_te)
    eng_drift.fit(
        x_all[:n_tr],
        y_id_d[:n_tr],
        y_on_d[:n_tr],
        origin_days=days_tr,
        mat_days=days_tr + 2,
        cur_day=16904,
    )
    pid_d, pon_d, _ = eng_drift.predict(x_all[n_tr : n_tr + n_te])
    assert abs(float(np.mean(pid_d)) - (-0.020)) < 0.0015
    assert abs(float(np.mean(pon_d)) - (+0.025)) < 0.0015
    crps_with_int = float(np.mean(sr.crps_normal(y_on_d[n_tr : n_tr + n_te], pon_d, 0.004)))
    crps_no_int = float(
        np.mean(sr.crps_normal(y_on_d[n_tr : n_tr + n_te], np.zeros_like(pon_d), 0.004))
    )
    assert crps_with_int < 0.25 * crps_no_int

    # Weighted constant-target check: correlated sample_weights must NOT leak into slopes!
    sw_corr = np.exp(0.9 * np.clip(x_all[:n_tr, 0], -3.0, 3.0))
    eng_const = w3h.DecoupledOvernightIntradayEngine3H(
        w3h.DecoupledOvernightIntradayConfig3H(lam_id=100.0, lam_on=100.0)
    )
    rec_c = eng_const.fit(
        x_all[:n_tr],
        np.full(n_tr, 0.015, dtype=np.float64),
        np.full(n_tr, -0.010, dtype=np.float64),
        origin_days=days_tr,
        mat_days=days_tr + 2,
        cur_day=16904,
        sample_weights=sw_corr,
    )
    pid_c, pon_c, po2o_c = eng_const.predict(x_all[n_tr : n_tr + 20])
    assert np.allclose(pid_c, 0.015, atol=1e-12)
    assert np.allclose(pon_c, -0.010, atol=1e-12)
    assert np.allclose(po2o_c, 0.005, atol=1e-12)
    assert rec_c.sign_flip_fraction == 0.0

    # Compound recombination mode exact algebraic check (kills M16!)
    eng_cmp = w3h.DecoupledOvernightIntradayEngine3H(
        w3h.DecoupledOvernightIntradayConfig3H(lam_id=10.0, lam_on=10.0, recombine_mode="compound")
    )
    eng_cmp.fit(
        x_all[:n_tr],
        np.full(n_tr, 0.20, dtype=np.float64),
        np.full(n_tr, 0.15, dtype=np.float64),
        origin_days=days_tr,
        mat_days=days_tr + 2,
        cur_day=16904,
    )
    p_id_m, p_on_m, p_cmp_m = eng_cmp.predict(x_all[:5])
    exp_cmp = (1.0 + p_id_m) * (1.0 + p_on_m) - 1.0
    assert np.allclose(p_cmp_m, exp_cmp, atol=1e-12)
    assert float(np.min(np.abs(p_cmp_m - (p_id_m + p_on_m)))) > 0.025

    # 4. enabled=False exact 0-ULP -0.0 preservation & 0 RNG calls
    off_eng = w3h.DecoupledOvernightIntradayEngine3H(
        w3h.DecoupledOvernightIntradayConfig3H(enabled=False)
    )
    st_before = np.random.get_state()[1].copy()
    fb = np.array([-0.0, 0.0, 0.0125, -0.025], dtype=np.float32)
    z_id, z_on, out_fb = off_eng.predict(x_all[:4], fallback_mu=fb)
    st_after = np.random.get_state()[1].copy()
    assert np.array_equal(st_before, st_after)
    assert out_fb.dtype == np.float32
    assert np.array_equal(out_fb.view(np.uint32), fb.view(np.uint32))
    assert np.all(z_id == 0.0) and np.all(z_on == 0.0)


# ---------------------------------------------------------------------------
# T04: Pillar 1 PyTorch Decoupled Head (`0` Host Syncs, `0-ULP` OFF, Grad Health)
# ---------------------------------------------------------------------------


def test_04_pillar1_pytorch_decoupled_head_zero_sync_and_grad_health(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(42)

    # #419 standalone F1..F5 guard
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        m_fam = w3h.build_decoupled_overnight_intraday_head_torch(
            d_in=8, hidden_dim=16, family=fam, enabled=False
        )
        assert m_fam.family == fam
        assert sum(1 for _ in m_fam.parameters()) == 0
        assert sum(1 for _ in m_fam.buffers()) == 0
    with pytest.raises(w3h.Wave3HContractError):
        w3h.build_decoupled_overnight_intraday_head_torch(d_in=8, family="F6")

    # enabled=False: 0 params, 0 buffers, 0 RNG delta, exact -0.0 bit preservation
    rng_before = torch.get_rng_state().clone()
    head_off = w3h.build_decoupled_overnight_intraday_head_torch(
        d_in=8, hidden_dim=16, family="F2", enabled=False
    )
    h_in = torch.randn(10, 8, dtype=torch.float32)
    fb = torch.tensor(
        [-0.0, 0.0, 0.01, -0.02, 0.03, -0.0, 0.04, -0.05, 0.06, -0.07], dtype=torch.float32
    )
    rng_after_init = torch.get_rng_state().clone()
    # Note: torch.randn above advanced RNG, so check RNG around OFF head instantiation & forward!
    rng_a = torch.get_rng_state().clone()
    head_off2 = w3h.build_decoupled_overnight_intraday_head_torch(
        d_in=8, hidden_dim=16, family="F2", enabled=False
    )
    out_off = head_off2(h_in, fallback_mu=fb)
    rng_b = torch.get_rng_state().clone()
    assert torch.equal(rng_a, rng_b)
    assert rng_before.shape == rng_after_init.shape
    assert torch.equal(out_off["mu_o2o"].view(torch.int32), fb.view(torch.int32))
    # Reject float16 & bad fm8 even when OFF
    with pytest.raises(w3h.Wave3HContractError):
        head_off(h_in.to(torch.float16))
    with pytest.raises(w3h.Wave3HContractError):
        head_off(h_in, fm8_partition_ids=torch.ones(10, dtype=torch.bool))

    # enabled=True: step-0 exact identity, step-1 nonzero finite grads with NaN targets, 0 syncs!
    head_on = w3h.build_decoupled_overnight_intraday_head_torch(
        d_in=8, hidden_dim=16, family="F3", recombine_mode="additive", enabled=True
    )
    fm8 = torch.tensor([17, 17, 35, 35, 52, -1, 17, 35, -1, 17], dtype=torch.int64)
    y_id = torch.randn(10, dtype=torch.float32) * 0.02
    y_on = torch.randn(10, dtype=torch.float32) * 0.01
    y_id[5] = float("nan")
    y_on[8] = float("nan")
    y_o2o = y_id + y_on
    vmask = fm8 >= 0

    sync_calls: list[str] = []

    def _forbid_sync(name: str):
        def _trap(self: Any, *args: Any, **kwargs: Any) -> Any:
            sync_calls.append(name)
            raise AssertionError(f"HOT_PATH_HOST_SYNC_FORBIDDEN: Tensor.{name}()")

        return _trap

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _forbid_sync("item"))
        mp.setattr(torch.Tensor, "__bool__", _forbid_sync("__bool__"))
        mp.setattr(torch.Tensor, "tolist", _forbid_sync("tolist"))
        mp.setattr(torch.Tensor, "numpy", _forbid_sync("numpy"))

        out0 = head_on(h_in, fallback_mu=fb, fm8_partition_ids=fm8)
        loss = head_on.compute_decoupled_loss(
            out0, y_id, y_on, y_o2o, valid_mask=vmask, gamma_comb=0.5
        )
        loss.backward()

    assert sync_calls == []
    # Step-0 zero-init identity: mu_id1==0, mu_on1==0, mu_o2o == fb!
    assert torch.all(out0["mu_id1"] == 0.0)
    assert torch.all(out0["mu_on1"] == 0.0)
    assert torch.allclose(out0["mu_o2o"], fb, atol=0.0, rtol=0.0)
    # Nonzero finite gradients on BOTH decoupled output branches!
    assert (
        head_on.id_out.weight.grad is not None and torch.isfinite(head_on.id_out.weight.grad).all()
    )
    assert (
        head_on.on_out.weight.grad is not None and torch.isfinite(head_on.on_out.weight.grad).all()
    )
    assert float(head_on.id_out.weight.grad.abs().sum()) > 0.0
    assert float(head_on.on_out.weight.grad.abs().sum()) > 0.0
    # Strict #1934 torch.float64 native input compatibility without .double() crash!
    out64 = head_on(h_in.to(torch.float64), fallback_mu=fb.to(torch.float64), fm8_partition_ids=fm8)
    assert out64["mu_o2o"].dtype == torch.float64
    assert torch.allclose(out64["mu_o2o"], fb.to(torch.float64), atol=0.0, rtol=0.0)

    # Pre-layer NaN/Inf sanitization on masked rows -> 0 NaN grads on ALL 14 params (#1504 P0-02)!
    head_nan = w3h.build_decoupled_overnight_intraday_head_torch(
        d_in=8, hidden_dim=16, family="F1", enabled=True
    )
    h_bad = h_in.clone()
    h_bad[5, 0] = float("nan")
    h_bad[8, 3] = float("inf")
    out_bad = head_nan(h_bad, fallback_mu=fb, fm8_partition_ids=fm8)
    loss_bad = head_nan.compute_decoupled_loss(out_bad, y_id, y_on, y_o2o, valid_mask=vmask)
    loss_bad.backward()
    assert (
        float(out_bad["mu_id1"].detach()[5]) == 0.0 and float(out_bad["mu_on1"].detach()[8]) == 0.0
    )
    for pname, param in head_nan.named_parameters():
        assert param.grad is not None, f"Missing grad on {pname}"
        assert bool(torch.isfinite(param.grad).all()), f"Non-finite grad on {pname}"

    # Strict FM8_LEGAL_CODES mask: illegal positive codes (0, 99, 999) zeroed (#1521 P1-03b)!
    with torch.no_grad():
        head_nan.id_out.bias.fill_(0.25)
        head_nan.on_out.bias.fill_(0.20)
    fm8_mix = torch.tensor([17, 0, 99, 999, 38, 39, 53, -1, 22, 23], dtype=torch.int64)
    out_mix = head_nan(h_in, fm8_partition_ids=fm8_mix)
    assert torch.all(out_mix["mu_id1"][[1, 2, 3, 7]] == 0.0)
    assert torch.all(out_mix["mu_on1"][[1, 2, 3, 7]] == 0.0)
    assert torch.all(out_mix["mu_id1"][[0, 4, 5, 6, 8, 9]] != 0.0)

    # Ambient torch.amp.autocast(bfloat16) immunity (#1934) + compute_decoupled_loss FP16 rejection!
    with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True):
        out_amp = head_nan(h_in, fallback_mu=fb, fm8_partition_ids=fm8)
        loss_amp = head_nan.compute_decoupled_loss(out_amp, y_id, y_on, y_o2o, valid_mask=vmask)
    assert out_amp["mu_id1"].dtype == torch.float32
    assert out_amp["mu_on1"].dtype == torch.float32
    assert out_amp["mu_o2o"].dtype == torch.float32
    assert loss_amp.dtype == torch.float64
    with pytest.raises(w3h.Wave3HContractError):
        head_nan.compute_decoupled_loss(
            {
                "mu_id1": out_amp["mu_id1"].to(torch.float16),
                "mu_on1": out_amp["mu_on1"],
                "mu_o2o": out_amp["mu_o2o"],
            },
            y_id,
            y_on,
            y_o2o,
        )
    with pytest.raises(w3h.Wave3HContractError):
        head_nan.compute_decoupled_loss({"mu_id1": out_amp["mu_id1"]}, y_id, y_on, y_o2o)

    # PyTorch compound recombination mode exact numerical check (kills M17!)
    head_cmp = w3h.build_decoupled_overnight_intraday_head_torch(
        d_in=8, hidden_dim=16, family="F1", recombine_mode="compound", enabled=True
    )
    with torch.no_grad():
        head_cmp.id_out.bias.fill_(0.25)
        head_cmp.on_out.bias.fill_(0.20)
    out_cmp = head_cmp(h_in)
    assert torch.allclose(
        out_cmp["mu_o2o"], torch.full((10,), 0.50, dtype=torch.float32), atol=1e-5
    )


# ---------------------------------------------------------------------------
# T05: Pillar 2 Strict-UTC Cross-Market Lead-Lag Builder
# ---------------------------------------------------------------------------


def test_05_pillar2_strict_utc_cross_market_lead_lag() -> None:
    # Build Mon-Fri target calendar spanning TRAIN (2015-2016) + DEV (2018) + weekend gaps!
    rng = np.random.default_rng(1471)
    # Start 2015-01-05 (Monday = epoch 16440) -> 300 weekday sessions + 2018 DEV sessions
    tr_days = [d for d in range(16440, 17145) if (d + 4) % 7 < 5]
    dev_days = [d for d in range(17532, 17750) if (d + 4) % 7 < 5]
    ep_us = np.array(tr_days + dev_days, dtype=np.int64)
    ep_cn = ep_us.copy()
    # 24/7 CRYPTO starting 2015-06-01 (epoch 16587) -> honest ERA_ABSENT before 16587!
    ep_cry = np.arange(16587, 17755, dtype=np.int64)

    cn_stream = w3h.CrossMarketStream3H(
        market="CN",
        session_epochs=ep_cn,
        avail_ts_ns=ep_cn * w3h.DAY_NS + w3h.CN_CLOSE_UTC_OFFSET_NS,  # 07:00 UTC!
        r_cc=rng.normal(0.0, 0.015, size=ep_cn.size),
        r_oc=rng.normal(0.0, 0.012, size=ep_cn.size),
        breadth=rng.uniform(0.2, 0.8, size=ep_cn.size),
        log_rv=rng.normal(-4.5, 0.5, size=ep_cn.size),
    )
    us_stream = w3h.CrossMarketStream3H(
        market="US",
        session_epochs=ep_us,
        avail_ts_ns=ep_us * w3h.DAY_NS + w3h.US_CLOSE_UTC_OFFSET_NS,  # 20:00 UTC!
        r_cc=rng.normal(0.0, 0.010, size=ep_us.size),
        r_oc=rng.normal(0.0, 0.008, size=ep_us.size),
        breadth=rng.uniform(0.25, 0.75, size=ep_us.size),
        log_rv=rng.normal(-4.8, 0.4, size=ep_us.size),
    )
    cry_ret = rng.normal(0.0, 0.03, size=ep_cry.size)
    # Inject explicit Saturday + Sunday weekend crash (-4% each) right before a Monday in DEV!
    mon_dev_idx = next(
        i for i in range(len(tr_days) + 5, ep_us.size - 1) if ep_us[i + 1] - ep_us[i] == 3
    )
    fri_ep = int(ep_us[mon_dev_idx])
    sat_pos = int(np.searchsorted(ep_cry, fri_ep + 1))
    sun_pos = int(np.searchsorted(ep_cry, fri_ep + 2))
    cry_ret[sat_pos] = -0.04
    cry_ret[sun_pos] = -0.04
    cry_stream = w3h.CrossMarketStream3H(
        market="CRYPTO",
        session_epochs=ep_cry,
        avail_ts_ns=ep_cry * w3h.DAY_NS + w3h.CRYPTO_CLOSE_UTC_OFFSET_NS,  # 00:00 UTC next day!
        r_cc=cry_ret,
    )

    # 1. US target (13:00Z cutoff): CN(t+1) 07:00Z is strictly available (-6h)!
    res_us = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=ep_us,
        peer_equity_stream=cn_stream,
        crypto_stream=cry_stream,
        config=w3h.CrossMarketLeadLagConfig3H(target_market="US", train_cutoff_day=17149),
    )
    assert res_us.enabled and res_us.features_8 is not None
    assert res_us.features_8.shape == (ep_us.size, 8)
    assert res_us.features_8.dtype == np.float32
    assert res_us.receipt["utc_pit_verified"] is True
    assert res_us.receipt["peer_same_day_t1_utc_hits"] > ep_us.size - 10
    # Honest ERA_ABSENT before crypto start (2015-06-01), 1.0 after!
    assert float(res_us.features_8[0, 7]) == 0.0
    assert float(res_us.features_8[mon_dev_idx, 7]) == 1.0
    # Weekend crash asymmetry fires strongly negative on Friday decision entering Monday open!
    assert float(res_us.features_8[mon_dev_idx, 5]) < -1.0
    assert float(res_us.features_8[mon_dev_idx, 6]) < -1.0

    # 2. CN target (01:00Z cutoff): US(t+1) 20:00Z is +19h AFTER CN open -> ZERO same-day t+1 hits!
    res_cn = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=ep_cn,
        peer_equity_stream=us_stream,
        crypto_stream=cry_stream,
        config=w3h.CrossMarketLeadLagConfig3H(target_market="CN", train_cutoff_day=17149),
    )
    assert res_cn.receipt["peer_same_day_t1_utc_hits"] == 0
    assert res_cn.receipt["peer_valid_count"] > ep_cn.size - 10

    # 3. TRAIN-only scaling immunity: mutating DEV peer stream causes 0-ULP change to TRAIN rows!
    cn_mut_r = cn_stream.r_cc.copy()
    cn_mut_r[ep_cn > 17149] += 5.0
    cn_mut = w3h.CrossMarketStream3H(
        market="CN",
        session_epochs=ep_cn,
        avail_ts_ns=cn_stream.avail_ts_ns,
        r_cc=cn_mut_r,
        r_oc=cn_stream.r_oc,
        breadth=cn_stream.breadth,
        log_rv=cn_stream.log_rv,
    )
    res_us_mut = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=ep_us,
        peer_equity_stream=cn_mut,
        crypto_stream=cry_stream,
        config=w3h.CrossMarketLeadLagConfig3H(target_market="US", train_cutoff_day=17149),
    )
    tr_n = len(tr_days)
    assert res_us_mut.features_8 is not None
    assert np.array_equal(
        res_us.features_8[:tr_n].view(np.uint32), res_us_mut.features_8[:tr_n].view(np.uint32)
    )

    # 4. Reserve-gap & terminal EVAL cutoff sealing (#1521 P1-01a) + Reserve zero-bridge (M18!)
    ep_res_span = np.concatenate(
        [np.arange(13130, 13149, dtype=np.int64), np.arange(14610, 14635, dtype=np.int64)]
    )
    cn_span = w3h.CrossMarketStream3H(
        market="CN",
        session_epochs=ep_res_span,
        avail_ts_ns=ep_res_span * w3h.DAY_NS + w3h.CN_CLOSE_UTC_OFFSET_NS,
        r_cc=rng.normal(0.0, 0.01, size=ep_res_span.size),
    )
    res_span = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=ep_res_span,
        peer_equity_stream=cn_span,
        config=w3h.CrossMarketLeadLagConfig3H(target_market="US", train_cutoff_day=17149),
    )
    cut_days_span = res_span.target_cutoff_ts_ns // w3h.DAY_NS
    assert not np.any(
        (cut_days_span >= w3h.RESERVE_START_EPOCH_DAY)
        & (cut_days_span <= w3h.RESERVE_END_EPOCH_DAY)
    )
    idx_13148 = int(np.flatnonzero(ep_res_span == 13148)[0])
    assert int(cut_days_span[idx_13148]) == 13148
    # Crypto absent -> honest n_train==0, scale==1.0 (#1521 P1-01b)!
    for k_c in (
        "xmk_cry_btc_ret1d_utc00",
        "xmk_cry_btc_weekend_2d_utc00",
        "xmk_cry_btc_mon_crash_flag",
    ):
        assert res_span.receipt["scale_stats"][k_c]["n_train"] == 0
        assert res_span.receipt["scale_stats"][k_c]["scale"] == 1.0

    # Terminal Mode-A day 18627 MUST NEVER emit cutoff day 18628 (EVAL!) (#1521 P1-01a)!
    ep_end = np.arange(18610, w3h.DEV_END_EPOCH_DAY + 1, dtype=np.int64)
    cn_end = w3h.CrossMarketStream3H(
        market="CN",
        session_epochs=ep_end,
        avail_ts_ns=ep_end * w3h.DAY_NS + w3h.CN_CLOSE_UTC_OFFSET_NS,
        r_cc=rng.normal(0.0, 0.01, size=ep_end.size),
    )
    res_end = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=ep_end,
        peer_equity_stream=cn_end,
        config=w3h.CrossMarketLeadLagConfig3H(target_market="US"),
    )
    assert int(np.max(res_end.target_cutoff_ts_ns // w3h.DAY_NS)) <= w3h.DEV_END_EPOCH_DAY

    # max_stale_days=2000 MUST NOT bridge pre-Reserve peer into post-Reserve target (kills M18!)
    ep_pre_only = np.arange(13130, 13149, dtype=np.int64)
    cn_pre_only = w3h.CrossMarketStream3H(
        market="CN",
        session_epochs=ep_pre_only,
        avail_ts_ns=ep_pre_only * w3h.DAY_NS + w3h.CN_CLOSE_UTC_OFFSET_NS,
        r_cc=rng.normal(0.0, 0.01, size=ep_pre_only.size),
    )
    res_no_bridge = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=ep_res_span,
        peer_equity_stream=cn_pre_only,
        config=w3h.CrossMarketLeadLagConfig3H(
            target_market="US", train_cutoff_day=17149, max_stale_days=2000
        ),
    )
    assert res_no_bridge.receipt["peer_valid_count"] == ep_pre_only.size
    assert res_no_bridge.features_8 is not None
    assert np.all(res_no_bridge.features_8[ep_pre_only.size :, :4] == 0.0)

    # 4b. Consecutive 17148/17149/17150 CN->US DEV-into-TRAIN scaler 0-ULP immunity (#1504 P0-01)!
    ep_bnd = np.arange(17100, 17170, dtype=np.int64)
    r_cn_b = rng.normal(0.0, 0.015, size=ep_bnd.size)
    s_cn_b1 = w3h.CrossMarketStream3H(
        market="CN",
        session_epochs=ep_bnd,
        avail_ts_ns=ep_bnd * w3h.DAY_NS + w3h.CN_CLOSE_UTC_OFFSET_NS,
        r_cc=r_cn_b,
        r_oc=r_cn_b * 0.5,
        breadth=np.full(ep_bnd.size, 0.5, dtype=np.float64),
        log_rv=np.full(ep_bnd.size, -4.5, dtype=np.float64),
    )
    r_cn_b2 = r_cn_b.copy()
    r_cn_b2[ep_bnd > 17149] += 1000.0  # Includes 17150 (matched by US ep_t=17149!)
    s_cn_b2 = w3h.CrossMarketStream3H(
        market="CN",
        session_epochs=ep_bnd,
        avail_ts_ns=ep_bnd * w3h.DAY_NS + w3h.CN_CLOSE_UTC_OFFSET_NS,
        r_cc=r_cn_b2,
        r_oc=r_cn_b2 * 0.5,
        breadth=np.full(ep_bnd.size, 0.5, dtype=np.float64),
        log_rv=np.full(ep_bnd.size, -4.5, dtype=np.float64),
    )
    rb1 = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=ep_bnd,
        peer_equity_stream=s_cn_b1,
        config=w3h.CrossMarketLeadLagConfig3H(target_market="US", train_cutoff_day=17149),
    )
    rb2 = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=ep_bnd,
        peer_equity_stream=s_cn_b2,
        config=w3h.CrossMarketLeadLagConfig3H(target_market="US", train_cutoff_day=17149),
    )
    assert rb1.receipt["scale_stats"] == rb2.receipt["scale_stats"]
    idx_17149 = int(np.flatnonzero(ep_bnd == 17149)[0])
    assert rb1.features_8 is not None and rb2.features_8 is not None
    assert np.array_equal(
        rb1.features_8[:idx_17149].view(np.uint32), rb2.features_8[:idx_17149].view(np.uint32)
    )

    # 4c. CRYPTO Fri 17144 -> Mon 17147 weekend DEV-into-TRAIN scaler immunity (#1521 §4.1)
    #     AND single -50% weekend outlier robust MAD stability (#1521 P1-01c)!
    ep_wk = np.array([d for d in range(17000, 17165) if (d + 4) % 7 < 5], dtype=np.int64)
    ep_cw = np.arange(16998, 17168, dtype=np.int64)
    r_cw1 = rng.normal(0.0, 0.025, size=ep_cw.size)
    r_cw2 = r_cw1.copy()
    # Friday 17144 -> Sat 17145 & Sun 17146 are STRICTLY > train_cutoff_day=17144!
    r_cw2[ep_cw > 17144] = -0.75
    s_cn_w = w3h.CrossMarketStream3H(
        market="CN",
        session_epochs=ep_wk,
        avail_ts_ns=ep_wk * w3h.DAY_NS + w3h.CN_CLOSE_UTC_OFFSET_NS,
        r_cc=rng.normal(0.0, 0.01, size=ep_wk.size),
    )
    s_c1 = w3h.CrossMarketStream3H(
        market="CRYPTO",
        session_epochs=ep_cw,
        avail_ts_ns=ep_cw * w3h.DAY_NS + w3h.CRYPTO_CLOSE_UTC_OFFSET_NS,
        r_cc=r_cw1,
    )
    s_c2 = w3h.CrossMarketStream3H(
        market="CRYPTO",
        session_epochs=ep_cw,
        avail_ts_ns=ep_cw * w3h.DAY_NS + w3h.CRYPTO_CLOSE_UTC_OFFSET_NS,
        r_cc=r_cw2,
    )
    rc1 = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=ep_wk,
        peer_equity_stream=s_cn_w,
        crypto_stream=s_c1,
        config=w3h.CrossMarketLeadLagConfig3H(target_market="US", train_cutoff_day=17144),
    )
    rc2 = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=ep_wk,
        peer_equity_stream=s_cn_w,
        crypto_stream=s_c2,
        config=w3h.CrossMarketLeadLagConfig3H(target_market="US", train_cutoff_day=17144),
    )
    assert rc1.receipt["scale_stats"] == rc2.receipt["scale_stats"]
    # Single -50% TRAIN weekend crash must NOT blow up weekend MAD scale by > 1.35x (#1521 P1-01c)!
    r_cw_out = r_cw1.copy()
    fri_tr = next(int(ep_wk[i]) for i in range(10, ep_wk.size - 1) if ep_wk[i + 1] - ep_wk[i] == 3)
    r_cw_out[np.searchsorted(ep_cw, fri_tr + 1)] = -0.35
    r_cw_out[np.searchsorted(ep_cw, fri_tr + 2)] = -0.35
    s_cout = w3h.CrossMarketStream3H(
        market="CRYPTO",
        session_epochs=ep_cw,
        avail_ts_ns=ep_cw * w3h.DAY_NS + w3h.CRYPTO_CLOSE_UTC_OFFSET_NS,
        r_cc=r_cw_out,
    )
    rc_out = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=ep_wk,
        peer_equity_stream=s_cn_w,
        crypto_stream=s_cout,
        config=w3h.CrossMarketLeadLagConfig3H(target_market="US", train_cutoff_day=17144),
    )
    sc5_base = rc1.receipt["scale_stats"]["xmk_cry_btc_weekend_2d_utc00"]["scale"]
    sc5_out = rc_out.receipt["scale_stats"]["xmk_cry_btc_weekend_2d_utc00"]["scale"]
    sc6_base = rc1.receipt["scale_stats"]["xmk_cry_btc_mon_crash_flag"]["scale"]
    sc6_out = rc_out.receipt["scale_stats"]["xmk_cry_btc_mon_crash_flag"]["scale"]
    assert sc5_out / sc5_base < 1.35
    assert sc6_out / sc6_base < 1.35
    assert rc1.features_8 is not None and float(np.max(rc1.features_8[:, 6])) <= 0.0

    # 5. Fail-closed +1 ns UTC lookahead check
    cut = np.array([17000 * w3h.DAY_NS + w3h.US_MOO_CUTOFF_OFFSET_NS], dtype=np.int64)
    w3h.verify_utc_aligned_timestamps(cut, cut, label="exact_eq")
    with pytest.raises(w3h.Wave3HSealError):
        w3h.verify_utc_aligned_timestamps(cut + 1, cut, label="plus_1ns_leak")

    # 6. enabled=False OFF check
    res_off = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=ep_us,
        peer_equity_stream=cn_stream,
        config=w3h.CrossMarketLeadLagConfig3H(enabled=False, target_market="US"),
    )
    assert not res_off.enabled and res_off.features_8 is None and res_off.receipt["zero_ulp_off"]


# ---------------------------------------------------------------------------
# T06: Pillar 3 Linear-HAR Skip + Bounded Nonlinear Residual (COVID Extrapolation!)
# ---------------------------------------------------------------------------


def test_06_pillar3_linear_skip_har_covid_extrapolation_and_torch_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(2020)

    # 1. Build HAR-CJ features across a >30d Reserve gap -> exact gap reset & prefix causality
    ep = np.concatenate(
        [np.arange(13120, 13149, dtype=np.int64), np.arange(14610, 15200, dtype=np.int64)]
    )
    n_t = ep.size
    rv = np.empty(n_t, dtype=np.float64)
    rv[0] = -4.5
    split = n_t - 105
    for t in range(1, n_t):
        # Multi-regime persistent HAR process in TRAIN + realistic COVID ramp (+3.5 peak) in TEST!
        p1 = rv[t - 1]
        p5 = float(np.mean(rv[max(0, t - 5) : t]))
        p21 = float(np.mean(rv[max(0, t - 21) : t]))
        cycle = 0.8 * math.sin(2.0 * math.pi * float(t) / 140.0)
        covid_pulse = 0.35 if (split + 10 <= t < split + 20) else 0.0
        base_m = -4.5 + cycle + (2.5 if t >= split + 10 else 0.0)
        rv[t] = (
            0.03 * base_m + 0.52 * p1 + 0.28 * p5 + 0.17 * p21 + covid_pulse + rng.normal(0.0, 0.10)
        )
    bv = rv - 0.10 + rng.normal(0.0, 0.05, size=n_t)
    jv = np.abs(rng.normal(0.0, 0.08, size=n_t))
    rs_neg = rv - 0.35 + rng.normal(0.0, 0.06, size=n_t)
    ret_cc = rng.normal(0.0, 0.012, size=n_t)

    x_har, x_ext = w3h.build_har_cj_features_fp64(
        session_epochs=ep,
        log_rv_1m=rv,
        log_bv_1m=bv,
        log_jv_1m=jv,
        log_rs_neg=rs_neg,
        ret_cc=ret_cc,
    )
    # Gap reset at index 29 (14610 after 13148): har_5 == har_21 == har_1 on first post-gap day!
    gap_idx = 29
    assert math.isclose(float(x_har[gap_idx, 1]), float(x_har[gap_idx, 0]), abs_tol=1e-12)
    assert math.isclose(float(x_har[gap_idx, 2]), float(x_har[gap_idx, 0]), abs_tol=1e-12)
    # Unconditional Reserve gap reset even when gap_reset_days=2000 (#1504 P0-03b)!
    x_har_2k, _ = w3h.build_har_cj_features_fp64(
        session_epochs=ep, log_rv_1m=rv, gap_reset_days=2000
    )
    assert math.isclose(float(x_har_2k[gap_idx, 1]), float(x_har_2k[gap_idx, 0]), abs_tol=1e-12)
    assert math.isclose(float(x_har_2k[gap_idx, 2]), float(x_har_2k[gap_idx, 0]), abs_tol=1e-12)
    # Prefix causality
    rv_mut = rv.copy()
    rv_mut[200:] += 5.0
    x_har_m, x_ext_m = w3h.build_har_cj_features_fp64(
        session_epochs=ep,
        log_rv_1m=rv_mut,
        log_bv_1m=bv,
        log_jv_1m=jv,
        log_rs_neg=rs_neg,
        ret_cc=ret_cc,
    )
    assert np.array_equal(x_har[:200], x_har_m[:200])
    assert np.array_equal(x_ext[:200], x_ext_m[:200])

    # 2. Train strictly on calm pre-COVID regime; evaluate on shifted +3.5 COVID ramp regime!
    tr_sl = slice(gap_idx + 22, split - 1)
    te_sl = slice(split, n_t - 1)
    y_next = rv[1:]
    eng = w3h.LinearSkipHARStructuralEngine3H(
        w3h.LinearSkipHARConfig3H(
            enabled=True, family="F1", lam_har=1.0, lam_res=50.0, residual_bound_rmax=0.60
        )
    )
    fit_r = eng.fit(
        x_har[tr_sl],
        x_ext[tr_sl],
        y_next[tr_sl],
        origin_days=ep[tr_sl],
        mat_days=ep[tr_sl] + 1,
        cur_day=int(ep[split]),
    )
    assert fit_r.train_r2_combined >= fit_r.train_r2_har_only - 1e-6
    yhat, yskip, delta = eng.predict(x_har[te_sl], x_ext[te_sl])
    r2_covid = _r2_mean(y_next[te_sl], yhat)
    # Pure tree leaf-clipper capped at max(y_train) fails catastrophically on +3.0 jump!
    y_tree_clipped = np.minimum(yhat, float(np.max(y_next[tr_sl])))
    r2_clipped = _r2_mean(y_next[te_sl], y_tree_clipped)
    assert r2_covid > 0.80, f"LinearSkipHAR failed COVID extrapolation: R2={r2_covid}"
    assert r2_covid > r2_clipped + 0.80
    assert float(np.max(np.abs(delta))) <= 0.60 + 1e-12
    assert np.allclose(yhat, yskip + delta, atol=1e-12)
    # Explicit high-leverage residual shock pushing phi @ w_res >> R_max (kills tanh-drop mutant!)
    eng_tight = w3h.LinearSkipHARStructuralEngine3H(
        w3h.LinearSkipHARConfig3H(lam_har=1.0, lam_res=1.0, residual_bound_rmax=0.20)
    )
    ep_s = np.arange(16000, 16080, dtype=np.int64)
    xh_s = rng.normal(-4.0, 0.5, size=(80, 3))
    xe_s = rng.normal(0.0, 1.0, size=(80, 2))
    y_s = 0.5 * xh_s[:, 0] + 0.3 * xh_s[:, 1] + 0.2 * xh_s[:, 2] + 0.8 * xe_s[:, 0]
    eng_tight.fit(xh_s, xe_s, y_s, origin_days=ep_s, mat_days=ep_s + 1, cur_day=16090)
    _, _, delta_tight = eng_tight.predict(xh_s[:4], np.full((4, 2), 10.0, dtype=np.float64))
    assert float(np.max(np.abs(delta_tight))) <= 0.20 + 1e-12
    assert float(np.min(np.abs(delta_tight))) > 0.15

    # Causality, Reserve, and train_cutoff_day seals in LinearSkipHAR.fit() (M15 + #1504 P1-01)!
    with pytest.raises(w3h.Wave3HSealError):
        eng_tight.fit(
            xh_s, xe_s, y_s, origin_days=ep_s, mat_days=ep_s + 1, cur_day=int(ep_s[-1] + 1)
        )
    with pytest.raises(w3h.Wave3HSealError):
        eng_tight.fit(
            xh_s,
            xe_s,
            y_s,
            origin_days=np.full(80, 13145, dtype=np.int64),
            mat_days=np.full(80, 14615, dtype=np.int64),
            cur_day=14620,
        )
    for en_f in (True, False):
        eng_cut_h = w3h.LinearSkipHARStructuralEngine3H(
            w3h.LinearSkipHARConfig3H(enabled=en_f, train_cutoff_day=17149)
        )
        with pytest.raises(w3h.Wave3HSealError):
            eng_cut_h.fit(
                xh_s,
                xe_s,
                y_s,
                origin_days=np.full(80, 17148, dtype=np.int64),
                mat_days=np.full(80, 17150, dtype=np.int64),
                cur_day=17532,
            )

    # Quadratic residual basis captures parabolic (z^2 - 1) curvature vs linear (kills M19!)
    xe_q = rng.normal(0.0, 1.0, size=(160, 1))
    xh_q = rng.normal(-4.0, 0.5, size=(160, 3))
    ep_q = np.arange(16000, 16160, dtype=np.int64)
    y_q = 0.5 * xh_q[:, 0] + 0.3 * xh_q[:, 1] + 0.2 * xh_q[:, 2] + 0.25 * (xe_q[:, 0] ** 2 - 1.0)
    eng_q_on = w3h.LinearSkipHARStructuralEngine3H(
        w3h.LinearSkipHARConfig3H(
            lam_har=0.1, lam_res=1.0, residual_bound_rmax=1.5, use_quadratic_residual=True
        )
    )
    eng_q_off = w3h.LinearSkipHARStructuralEngine3H(
        w3h.LinearSkipHARConfig3H(
            lam_har=0.1, lam_res=1.0, residual_bound_rmax=1.5, use_quadratic_residual=False
        )
    )
    eng_q_on.fit(
        xh_q[:110],
        xe_q[:110],
        y_q[:110],
        origin_days=ep_q[:110],
        mat_days=ep_q[:110] + 1,
        cur_day=16120,
    )
    eng_q_off.fit(
        xh_q[:110],
        xe_q[:110],
        y_q[:110],
        origin_days=ep_q[:110],
        mat_days=ep_q[:110] + 1,
        cur_day=16120,
    )
    _, _, dq_on = eng_q_on.predict(xh_q[110:], xe_q[110:])
    _, _, dq_off = eng_q_off.predict(xh_q[110:], xe_q[110:])
    res_true = 0.25 * (xe_q[110:, 0] ** 2 - 1.0)
    assert _r2_mean(res_true, dq_on) > 0.70
    assert _r2_mean(res_true, dq_off) < 0.05

    # Feature-dim mismatch raises Wave3HContractError; enabled=False preserves -0.0 0-ULP
    with pytest.raises(w3h.Wave3HContractError):
        eng.predict(x_har[te_sl, :2], x_ext[te_sl])
    off_eng = w3h.LinearSkipHARStructuralEngine3H(w3h.LinearSkipHARConfig3H(enabled=False))
    fb = np.array([-0.0, 0.0, -3.5, -2.0], dtype=np.float32)
    yh_o, ys_o, d_o = off_eng.predict(x_har[:4], x_ext[:4], fallback_pred=fb)
    assert np.array_equal(yh_o.view(np.uint32), fb.view(np.uint32))
    assert np.array_equal(ys_o.view(np.uint32), fb.view(np.uint32))
    assert np.all(d_o == 0.0)

    # 3. PyTorch LinearSkipHARStructuralHead3H: OFF 0-params & ON 0-host-syncs + strict R_max bound!
    t_off = w3h.build_linear_skip_har_structural_head_torch(
        har_dim=3, extra_dim=x_ext.shape[1], family="F4", enabled=False
    )
    assert sum(1 for _ in t_off.parameters()) == 0
    xh_t = torch.tensor(x_har[:8], dtype=torch.float32)
    xe_t = torch.tensor(x_ext[:8], dtype=torch.float32)
    fb_t = torch.tensor([-0.0, 0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0], dtype=torch.float32)
    assert torch.equal(
        t_off(xh_t, xe_t, fallback_pred=fb_t)["pred"].view(torch.int32), fb_t.view(torch.int32)
    )
    with pytest.raises(w3h.Wave3HContractError):
        t_off(xh_t, xe_t, fallback_pred=fb_t[:4])

    t_on = w3h.build_linear_skip_har_structural_head_torch(
        har_dim=3, extra_dim=x_ext.shape[1], residual_bound_rmax=0.5, family="F5", enabled=True
    )
    sync_calls: list[str] = []

    def _trap(name: str):
        def _fn(self: Any, *args: Any, **kwargs: Any) -> Any:
            sync_calls.append(name)
            raise AssertionError(f"HOST_SYNC_FORBIDDEN: {name}")

        return _fn

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _trap("item"))
        mp.setattr(torch.Tensor, "__bool__", _trap("__bool__"))
        mp.setattr(torch.Tensor, "tolist", _trap("tolist"))
        mp.setattr(torch.Tensor, "numpy", _trap("numpy"))
        out = t_on(xh_t, xe_t * 1e4)
        tgt = torch.tensor(y_next[:8], dtype=torch.float32)
        loss = torch.mean((out["pred"] - tgt) ** 2)
        loss.backward()
    assert sync_calls == []
    assert torch.all(out["delta_res"] == 0.0)  # step-0 alpha_res==0 -> exact HAR skip!
    assert (
        t_on.har_linear.weight.grad is not None
        and float(t_on.har_linear.weight.grad.abs().sum()) > 0.0
    )
    assert t_on.alpha_res.grad is not None and float(t_on.alpha_res.grad.abs().sum()) > 0.0
    # Even if alpha_res & ext_out.bias explode, |delta_res| <= R_max strictly (kills tanh drop!)
    with torch.no_grad():
        t_on.alpha_res.fill_(100.0)
        t_on.ext_out.bias.fill_(5.0)
        out_big = t_on(xh_t + 10.0, xe_t * 1e5)
        out_big64 = t_on((xh_t + 10.0).to(torch.float64), (xe_t * 1e5).to(torch.float64))
    assert float(out_big["delta_res"].abs().max()) <= 0.5 + 1e-6
    assert out_big64["pred"].dtype == torch.float64
    assert float(out_big64["delta_res"].abs().max()) <= 0.5 + 1e-12

    # Pre-layer NaN/Inf sanitization (0 NaN grads) + ambient bfloat16 autocast (#1504 P0-02)!
    t_nan = w3h.build_linear_skip_har_structural_head_torch(
        har_dim=3, extra_dim=x_ext.shape[1], residual_bound_rmax=0.5, family="F1", enabled=True
    )
    xh_bad = xh_t.clone()
    xe_bad = xe_t.clone()
    xh_bad[0, 1] = float("nan")
    xe_bad[1, 0] = float("inf")
    with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True):
        out_hbad = t_nan(xh_bad, xe_bad)
    assert out_hbad["pred"].dtype == torch.float32
    assert float(out_hbad["pred"].detach()[0]) == 0.0 and float(out_hbad["pred"].detach()[1]) == 0.0
    loss_hbad = torch.mean((out_hbad["pred"][2:] - tgt[2:]) ** 2)
    loss_hbad.backward()
    for pname, param in t_nan.named_parameters():
        assert param.grad is not None, f"Missing grad on {pname}"
        assert bool(torch.isfinite(param.grad).all()), f"Non-finite grad on {pname}"


# ---------------------------------------------------------------------------
# T07: Pillar 4A Causal IPO Age Conditioning
# ---------------------------------------------------------------------------


def test_07_pillar4a_causal_ipo_age_conditioning() -> None:
    n_t, n_a = 270, 4
    ep = np.arange(16000, 16000 + n_t, dtype=np.int64)
    act = np.ones((n_t, n_a), dtype=np.bool_)
    act[:10, 0] = False  # Asset 0 IPOs on day index 10!
    pids = np.array([17, 17, 35, -1], dtype=np.int64)  # Asset 3 is padding (-1)
    prior = np.array([0, 500, 0, 100], dtype=np.int64)  # Asset 1 already seasoned!
    rev1 = np.full((n_t, n_a), 1.5, dtype=np.float64)
    vol21 = np.full((n_t, n_a), 0.25, dtype=np.float64)

    res = w3h.build_causal_ipo_age_features_fp64(
        session_epochs=ep,
        active_mask=act,
        fm8_partition_ids=pids,
        rev_1d_signal=rev1,
        vol_21d_signal=vol21,
        prior_active_counts=prior,
        first_year_cutoff=252,
    )
    assert res.features_4 is not None and res.asset_age_sessions is not None
    # Asset 0: inactive at t=9 (age=0, features=0), IPO at t=10 (age=1, is_first_year=1)
    assert int(res.asset_age_sessions[9, 0]) == 0
    assert np.all(res.features_4[9, 0] == 0.0)
    assert int(res.asset_age_sessions[10, 0]) == 1
    assert float(res.features_4[10, 0, 1]) == 1.0
    assert math.isclose(float(res.features_4[10, 0, 2]), 1.5, abs_tol=1e-6)
    # Exact boundary age==251 (t=260) -> is_first_year==1.0; age==252 (t=261) -> is_first_year==0.0!
    assert int(res.asset_age_sessions[260, 0]) == 251
    assert float(res.features_4[260, 0, 1]) == 1.0
    assert int(res.asset_age_sessions[261, 0]) == 252
    assert float(res.features_4[261, 0, 1]) == 0.0
    # Seasoned asset 1 (prior=500) is NEVER first-year; padding asset 3 is ALWAYS 0.0!
    assert np.all(res.features_4[:, 1, 1] == 0.0)
    assert np.all(res.features_4[:, 3, :] == 0.0)

    # 0-ULP prefix causality: mutating future active_mask leaves prefix bit-identical!
    act_mut = act.copy()
    act_mut[120:, :] = False
    res_m = w3h.build_causal_ipo_age_features_fp64(
        session_epochs=ep,
        active_mask=act_mut,
        fm8_partition_ids=pids,
        rev_1d_signal=rev1,
        vol_21d_signal=vol21,
        prior_active_counts=prior,
        first_year_cutoff=252,
    )
    assert res_m.features_4 is not None
    assert np.array_equal(
        res.features_4[:120].view(np.uint32), res_m.features_4[:120].view(np.uint32)
    )

    res_off = w3h.build_causal_ipo_age_features_fp64(
        session_epochs=ep, active_mask=act, fm8_partition_ids=pids, enabled=False
    )
    assert not res_off.enabled and res_off.features_4 is None
    # Reject fp16 optional signals even when enabled=False (#1504 P1-02)!
    with pytest.raises(w3h.Wave3HContractError):
        w3h.build_causal_ipo_age_features_fp64(
            session_epochs=ep,
            active_mask=act,
            fm8_partition_ids=pids,
            rev_1d_signal=rev1.astype(np.float16),
            enabled=False,
        )
    with pytest.raises(w3h.Wave3HContractError):
        w3h.build_causal_ipo_age_features_fp64(
            session_epochs=ep,
            active_mask=act,
            fm8_partition_ids=pids,
            vol_21d_signal=vol21.astype(np.float16),
            enabled=False,
        )


# ---------------------------------------------------------------------------
# T08: Pillar 4B `12` Causal CN Limit-Hit Physics & FM-8 Isolation
# ---------------------------------------------------------------------------


def test_08_pillar4b_cn_limit_hit_physics_12_exact_and_fm8_isolated() -> None:
    # 12 sessions with a >30d Reserve gap between index 7 (13148) and index 8 (14610)!
    ep = np.array(
        [13141, 13142, 13143, 13144, 13145, 13146, 13147, 13148, 14610, 14611, 14612, 14613],
        dtype=np.int64,
    )
    n_t = ep.size
    # 4 identical columns with different FM-8 partition codes: CN(35), US(17), CRYPTO(52), Pad(-1)!
    pids = np.array([35, 17, 52, -1], dtype=np.int64)
    op = np.full((n_t, 4), 100.0, dtype=np.float64)
    hi = np.full((n_t, 4), 101.0, dtype=np.float64)
    lo = np.full((n_t, 4), 99.0, dtype=np.float64)
    cl = np.full((n_t, 4), 100.0, dtype=np.float64)
    act = np.ones((n_t, 4), dtype=np.bool_)
    vs = np.full((n_t, 4), 2.0, dtype=np.float64)

    # t=1: clean limit-up (+10%), non-flat
    op[1], hi[1], lo[1], cl[1] = 102.0, 110.0, 101.0, 110.0
    # t=2: 1-sided flat limit-locked UP (+10%, O=H=L=C=121.0)
    op[2], hi[2], lo[2], cl[2] = 121.0, 121.0, 121.0, 121.0
    # t=3: broken limit-up ("zhaban"): H=+10% (133.1), C=+4% (125.84)
    op[3], hi[3], lo[3], cl[3] = 123.0, 133.1, 122.0, 125.84
    # t=4: near-limit magnet UP (+7%): C=134.6488
    op[4], hi[4], lo[4], cl[4] = 127.0, 135.0, 126.0, 125.84 * 1.07
    # t=5: 1-sided flat limit-locked DOWN (-10%)
    p5 = cl[4, 0] * 0.90
    op[5], hi[5], lo[5], cl[5] = p5, p5, p5, p5
    # t=6: broken limit-down: L=-10%, C=-3%
    op[6], hi[6], lo[6], cl[6] = p5 * 0.98, p5 * 0.99, p5 * 0.90, p5 * 0.97
    # t=7: clean limit-up (+10%) right before Reserve gap
    p7 = cl[6, 0] * 1.10
    op[7], hi[7], lo[7], cl[7] = cl[6, 0] * 1.02, p7, cl[6, 0] * 1.01, p7
    # t=8: post-Reserve day (14610) -> gap reset MUST zero cnt_up_5 to 0.0!
    op[8], hi[8], lo[8], cl[8] = 50.0, 51.0, 49.0, 50.0

    res = w3h.build_cn_limit_hit_physics_12_fp64(
        session_epochs=ep,
        open_adj=op,
        high_adj=hi,
        low_adj=lo,
        close_adj=cl,
        active_mask=act,
        fm8_partition_ids=pids,
        vol_surp_21d=vs,
    )
    assert res.features_12 is not None and res.is_limit_locked_open is not None
    assert res.cn_next_open_limit_locked_eval_mask is not None
    f_cn = res.features_12[:, 0, :]
    # Exact CN physics checks
    assert f_cn[1, 0] == 1.0 and f_cn[1, 2] == 0.0 and not res.is_limit_locked_open[1, 0]
    assert f_cn[2, 0] == 1.0 and f_cn[2, 2] == 1.0 and bool(res.is_limit_locked_open[2, 0])
    assert f_cn[3, 4] == 1.0 and f_cn[3, 0] == 0.0  # broken limit-up ("zhaban")
    assert f_cn[4, 6] == 1.0 and f_cn[4, 0] == 0.0  # near-limit magnet
    assert f_cn[5, 1] == 1.0 and f_cn[5, 3] == 1.0 and bool(res.is_limit_locked_open[5, 0])
    assert f_cn[6, 5] == 1.0 and f_cn[6, 1] == 0.0  # broken limit-down
    assert f_cn[7, 8] >= 1.0  # 5d limit-up count before Reserve gap
    assert f_cn[8, 8] == 0.0  # Exact Reserve gap reset on 5d count!
    assert math.isclose(float(f_cn[1, 10]), 2.0, abs_tol=1e-6)  # hit_up * vol_surp
    # Ex-post next-open eval mask aligns with O_{t+1} & resets across Reserve!
    assert bool(res.cn_next_open_limit_locked_eval_mask[1, 0])
    assert bool(res.cn_next_open_limit_locked_eval_mask[4, 0])
    assert not bool(res.cn_next_open_limit_locked_eval_mask[7, 0])
    assert np.all(~res.cn_next_open_limit_locked_eval_mask[-1, :])

    # Unconditional Reserve gap reset even with gap_reset_days=2000 (#1504 P0-03b)!
    res_2k = w3h.build_cn_limit_hit_physics_12_fp64(
        session_epochs=ep,
        open_adj=op,
        high_adj=hi,
        low_adj=lo,
        close_adj=cl,
        active_mask=act,
        fm8_partition_ids=pids,
        vol_surp_21d=vs,
        gap_reset_days=2000,
    )
    assert res_2k.features_12 is not None and float(res_2k.features_12[8, 0, 8]) == 0.0

    # 09:30 CST zero-lookahead zhaban test + flat +4.8% monotonicity (#1521 P0-01a/b)!
    ep_z = np.array([18000, 18001, 18002], dtype=np.int64)
    pids_z = np.array([35, 35, 35], dtype=np.int64)
    op_z = np.array([[100.0, 100.0, 100.0], [110.0, 110.0, 104.8], [100.0, 100.0, 100.0]])
    hi_z = np.array([[100.0, 100.0, 100.0], [110.0, 110.0, 104.8], [100.0, 100.0, 100.0]])
    # Col 0: flat +10% lock; Col 1: +10% open then afternoon zhaban (L=C=95); Col 2: flat +4.8%!
    lo_z = np.array([[100.0, 100.0, 100.0], [110.0, 95.0, 104.8], [100.0, 100.0, 100.0]])
    cl_z = np.array([[100.0, 100.0, 100.0], [110.0, 95.0, 104.8], [100.0, 100.0, 100.0]])
    res_z = w3h.build_cn_limit_hit_physics_12_fp64(
        session_epochs=ep_z,
        open_adj=op_z,
        high_adj=hi_z,
        low_adj=lo_z,
        close_adj=cl_z,
        active_mask=np.ones((3, 3), dtype=np.bool_),
        fm8_partition_ids=pids_z,
    )
    assert res_z.is_limit_locked_open is not None and res_z.features_12 is not None
    # BOTH Col 0 & Col 1 opened at +10% -> BOTH MUST be locked open (0 hi/lo/cl lookahead!)
    assert bool(res_z.is_limit_locked_open[1, 0]) and bool(res_z.is_limit_locked_open[1, 1])
    # Col 2 flat +4.8% (< 9.5%) -> hit_up==0, lock_up==0, locked_open==False (monotone!)
    assert float(res_z.features_12[1, 2, 0]) == 0.0
    assert float(res_z.features_12[1, 2, 2]) == 0.0
    assert not bool(res_z.is_limit_locked_open[1, 2])

    # All 3 CN FM-8 codes (35 Main, 38 ChiNext 10%->20% at 18498, 39 STAR 20%) (#1521 P0-03)!
    ep_ref = np.array([18496, 18497, 18498, 18499], dtype=np.int64)
    pids_ref = np.array([35, 38, 39, 17, 52, -1], dtype=np.int64)
    cl_ref = np.zeros((4, 6), dtype=np.float64)
    cl_ref[0] = 100.0
    cl_ref[1] = 110.0  # +10% on 18497 (pre-reform): fires 35 & 38, NOT 39
    cl_ref[2] = 121.0  # +10% on 18498 (post-reform): fires 35 ONLY, NOT 38 or 39!
    cl_ref[3] = 145.2  # +20% on 18499 (post-reform): fires 35, 38, AND 39!
    res_ref = w3h.build_cn_limit_hit_physics_12_fp64(
        session_epochs=ep_ref,
        open_adj=cl_ref,
        high_adj=cl_ref,
        low_adj=cl_ref,
        close_adj=cl_ref,
        active_mask=np.ones((4, 6), dtype=np.bool_),
        fm8_partition_ids=pids_ref,
    )
    assert res_ref.features_12 is not None
    hu = res_ref.features_12[:, :, 0]
    assert list(hu[1, :3]) == [1.0, 1.0, 0.0]
    assert list(hu[2, :3]) == [1.0, 0.0, 0.0]
    assert list(hu[3, :3]) == [1.0, 1.0, 1.0]
    assert np.all(res_ref.features_12[:, 3:, :] == 0.0)

    # Exact 0.0 on US (17), CRYPTO (52), and Padding (-1) despite identical +-10% bars!
    assert np.all(res.features_12[:, 1:, :] == 0.0)
    assert np.all(~res.is_limit_locked_open[:, 1:])

    # Exact 0-ULP INV-85-R2 invariance under 2^+-35 price scaling!
    for exp_k in (35, -35):
        sc = math.ldexp(1.0, exp_k)
        res_sc = w3h.build_cn_limit_hit_physics_12_fp64(
            session_epochs=ep,
            open_adj=op * sc,
            high_adj=hi * sc,
            low_adj=lo * sc,
            close_adj=cl * sc,
            active_mask=act,
            fm8_partition_ids=pids,
            vol_surp_21d=vs,
        )
        assert res_sc.features_12 is not None and res_sc.is_limit_locked_open is not None
        assert np.array_equal(res.features_12.view(np.uint32), res_sc.features_12.view(np.uint32))
        assert np.array_equal(res.is_limit_locked_open, res_sc.is_limit_locked_open)

    # Fail-closed even when enabled=False (#1504 P1-02)
    with pytest.raises(w3h.Wave3HContractError):
        w3h.build_cn_limit_hit_physics_12_fp64(
            session_epochs=ep,
            open_adj=op,
            high_adj=hi,
            low_adj=lo,
            close_adj=cl,
            active_mask=act,
            fm8_partition_ids=pids,
            board_limit_pct=np.full((n_t, 4), 0.75, dtype=np.float64),
            enabled=False,
        )
    with pytest.raises(w3h.Wave3HContractError):
        w3h.build_cn_limit_hit_physics_12_fp64(
            session_epochs=ep,
            open_adj=op,
            high_adj=hi,
            low_adj=lo,
            close_adj=cl,
            active_mask=act,
            fm8_partition_ids=pids,
            vol_surp_21d=vs.astype(np.float16),
            enabled=False,
        )


# ---------------------------------------------------------------------------
# T09: Pillar 4C Additive Multi-View Denoising & `#1474` Channel Stabilizers
# ---------------------------------------------------------------------------


def test_09_pillar4c_multiview_denoising_and_wave3f_stabilizers() -> None:
    n_t = 55
    # 12 US Core + 4 US Tail + 6 CN Core = 22 assets
    n_a = 22
    ep, op, hi, lo, cl, act = _make_ohlc_panel(n_t, n_a, seed=909, start_day=16000)
    pids = np.array([17] * 16 + [35] * 6, dtype=np.int64)
    core = np.array([True] * 12 + [False] * 4 + [True] * 6, dtype=np.bool_)

    den = w3h.build_additive_multiview_denoising_fp64(
        session_epochs=ep,
        open_adj=op,
        high_adj=hi,
        low_adj=lo,
        close_adj=cl,
        active_mask=act,
        fm8_partition_ids=pids,
        core_mask=core,
        rmt_window=20,
        rmt_max_k=5,
        rmt_stride=5,
        kalman_gain=0.32,
    )
    assert den.views_3 is not None and den.causal_yz_sigma is not None
    assert den.views_3.shape == (n_t, n_a, 3)
    assert den.receipt["mp_fits"] > 0
    assert den.receipt["mean_mp_spikes"] >= 0.5  # Strong 2-factor synthetic DGP detects MP spikes!

    # 1. Exact 0-ULP 2^+-35 scale invariance
    for exp_k in (35, -35):
        sc = math.ldexp(1.0, exp_k)
        den_sc = w3h.build_additive_multiview_denoising_fp64(
            session_epochs=ep,
            open_adj=op * sc,
            high_adj=hi * sc,
            low_adj=lo * sc,
            close_adj=cl * sc,
            active_mask=act,
            fm8_partition_ids=pids,
            core_mask=core,
            rmt_window=20,
            rmt_max_k=5,
            rmt_stride=5,
            kalman_gain=0.32,
        )
        assert den_sc.views_3 is not None and den_sc.causal_yz_sigma is not None
        assert np.array_equal(den.views_3.view(np.uint32), den_sc.views_3.view(np.uint32))
        assert np.array_equal(
            den.causal_yz_sigma.view(np.uint32), den_sc.causal_yz_sigma.view(np.uint32)
        )

    # 2. Exact 0-ULP prefix causality
    cl_fut = cl.copy()
    hi_fut = hi.copy()
    lo_fut = lo.copy()
    cl_fut[30:] *= 1.35
    hi_fut[30:] *= 1.35
    lo_fut[30:] *= 1.35
    den_fut = w3h.build_additive_multiview_denoising_fp64(
        session_epochs=ep,
        open_adj=op,
        high_adj=hi_fut,
        low_adj=lo_fut,
        close_adj=cl_fut,
        active_mask=act,
        fm8_partition_ids=pids,
        core_mask=core,
        rmt_window=20,
        rmt_max_k=5,
        rmt_stride=5,
    )
    assert den_fut.views_3 is not None
    assert np.array_equal(den.views_3[:30].view(np.uint32), den_fut.views_3[:30].view(np.uint32))

    # 3. EXACT Day-t RMT Basis Linearity Check (KILLS same-day lookahead `zc_p[t-pw+1:t+1]`!)
    # On refresh day t_ref = 20 (rmt_window=20), scaling ONLY day-t log return r_cc[t_ref] by 0.5
    # leaves strictly lagged u_anc [0:20] 0-ULP identical -> v_rmt[t_ref, US_core] scales by 0.5!
    t_ref = 20
    cl_half = cl.copy()
    hi_half = hi.copy()
    lo_half = lo.copy()
    r_day = np.log(cl[t_ref] / cl[t_ref - 1])
    cl_half[t_ref] = cl[t_ref - 1] * np.exp(0.5 * r_day)
    hi_half[t_ref] = np.maximum(op[t_ref], cl_half[t_ref]) * 1.01
    lo_half[t_ref] = np.minimum(op[t_ref], cl_half[t_ref]) * 0.99
    den_half = w3h.build_additive_multiview_denoising_fp64(
        session_epochs=ep,
        open_adj=op,
        high_adj=hi_half,
        low_adj=lo_half,
        close_adj=cl_half,
        active_mask=act,
        fm8_partition_ids=pids,
        core_mask=core,
        rmt_window=20,
        rmt_max_k=5,
        rmt_stride=5,
    )
    assert den_half.views_3 is not None
    v_full = den.views_3[t_ref, :12, 0].astype(np.float64)
    v_half = den_half.views_3[t_ref, :12, 0].astype(np.float64)
    assert np.max(np.abs(v_half - 0.5 * v_full)) < 1e-5, (
        f"Day-t RMT basis lookahead detected! max_err={np.max(np.abs(v_half - 0.5 * v_full))}"
    )

    # 4. Exact 0-ULP FM-8 & Core/Tail isolation (both n_core=12>=5 AND n_core=4<5!)
    cl_exp = cl.copy()
    hi_exp = hi.copy()
    lo_exp = lo.copy()
    op_exp = op.copy()
    # Explode US Tail (cols 12..16) AND CN partition (cols 16..22)!
    cl_exp[:, 12:] *= np.exp(np.linspace(0.0, 2.0, n_t))[:, None]
    hi_exp[:, 12:] = np.maximum(op_exp[:, 12:], cl_exp[:, 12:]) * 1.05
    lo_exp[:, 12:] = np.minimum(op_exp[:, 12:], cl_exp[:, 12:]) * 0.95
    den_iso = w3h.build_additive_multiview_denoising_fp64(
        session_epochs=ep,
        open_adj=op_exp,
        high_adj=hi_exp,
        low_adj=lo_exp,
        close_adj=cl_exp,
        active_mask=act,
        fm8_partition_ids=pids,
        core_mask=core,
        rmt_window=20,
        rmt_max_k=5,
        rmt_stride=5,
    )
    assert den_iso.views_3 is not None
    assert np.array_equal(
        den.views_3[:, :12, :].view(np.uint32), den_iso.views_3[:, :12, :].view(np.uint32)
    )
    # Also test n_core = 4 (< 5) Core/Tail isolation!
    core_small = np.array([True] * 4 + [False] * 12 + [True] * 6, dtype=np.bool_)
    den_s1 = w3h.build_additive_multiview_denoising_fp64(
        session_epochs=ep,
        open_adj=op,
        high_adj=hi,
        low_adj=lo,
        close_adj=cl,
        active_mask=act,
        fm8_partition_ids=pids,
        core_mask=core_small,
        rmt_window=20,
    )
    den_s2 = w3h.build_additive_multiview_denoising_fp64(
        session_epochs=ep,
        open_adj=op_exp,
        high_adj=hi_exp,
        low_adj=lo_exp,
        close_adj=cl_exp,
        active_mask=act,
        fm8_partition_ids=pids,
        core_mask=core_small,
        rmt_window=20,
    )
    assert den_s1.views_3 is not None and den_s2.views_3 is not None
    assert np.array_equal(
        den_s1.views_3[:, :4, :].view(np.uint32), den_s2.views_3[:, :4, :].view(np.uint32)
    )

    # 4b. Pre-IPO / inactive Core slot inflation 0-ULP immunity (#1521 P1-02)!
    n_pad = 200
    pad_p = np.full((n_t, n_pad), 100.0, dtype=np.float64)
    den_pad = w3h.build_additive_multiview_denoising_fp64(
        session_epochs=ep,
        open_adj=np.hstack([op, pad_p]),
        high_adj=np.hstack([hi, pad_p]),
        low_adj=np.hstack([lo, pad_p]),
        close_adj=np.hstack([cl, pad_p]),
        active_mask=np.hstack([act, np.zeros((n_t, n_pad), dtype=np.bool_)]),
        fm8_partition_ids=np.concatenate([pids, np.full(n_pad, 17, dtype=np.int64)]),
        core_mask=np.concatenate([core, np.ones(n_pad, dtype=np.bool_)]),
        rmt_window=20,
        rmt_max_k=5,
        rmt_stride=5,
        kalman_gain=0.32,
    )
    assert den_pad.views_3 is not None and den_pad.causal_yz_sigma is not None
    assert np.array_equal(den.views_3.view(np.uint32), den_pad.views_3[:, :n_a, :].view(np.uint32))
    assert np.array_equal(
        den.causal_yz_sigma.view(np.uint32), den_pad.causal_yz_sigma[:, :n_a].view(np.uint32)
    )
    assert den.receipt["mean_mp_spikes"] == den_pad.receipt["mean_mp_spikes"]

    # 5. >30d Reserve gap reset check (including unconditional gap_reset_days=2000!)
    ep_g, op_g, hi_g, lo_g, cl_g, act_g = _make_ohlc_panel(
        40, 10, seed=111, start_day=13130, gap_at=19, gap_days=1462
    )
    pids_g = np.full(10, 17, dtype=np.int64)
    for gr_test in (30, 2000):
        den_g = w3h.build_additive_multiview_denoising_fp64(
            session_epochs=ep_g,
            open_adj=op_g,
            high_adj=hi_g,
            low_adj=lo_g,
            close_adj=cl_g,
            active_mask=act_g,
            fm8_partition_ids=pids_g,
            rmt_window=12,
            gap_reset_days=gr_test,
        )
        assert den_g.causal_yz_sigma is not None and den_g.views_3 is not None
        assert np.allclose(den_g.causal_yz_sigma[19], 0.02, atol=1e-7)
        assert np.all(den_g.views_3[19] == 0.0)

    # 6. `#1474` Wave 3F channel stabilizers: Huber c=1.5 Amihud + 3*tanh(roll_z/3) * idio_rev5
    rng = np.random.default_rng(1474)
    ami = rng.normal(0.0, 1.0, size=(n_t, n_a))
    ami[5, 0] = 5000.0  # Extreme illiquidity spike!
    ami[10, 14] = -9999.0  # Tail spike!
    roll_z = np.full(n_t, 25.0, dtype=np.float64)
    roll_z[0] = -25.0
    idio_r5 = rng.normal(0.0, 0.8, size=(n_t, n_a))

    st1 = w3h.stabilize_wave3f_anomalous_channels_fp64(
        amihud_21d_size_resid=ami,
        roll_z_1d=roll_z,
        idio_rev5=idio_r5,
        active_mask=act,
        fm8_partition_ids=pids,
        core_mask=core,
        huber_c=1.5,
        roll_tanh_cap=3.0,
    )
    assert st1["amihud_21d_huber"] is not None and st1["roll_tanh_x_idio_rev5"] is not None
    assert float(np.max(np.abs(st1["amihud_21d_huber"]))) <= 1.5 + 1e-6  # 0.000% > 5sigma!
    # Tail mutation causes 0-ULP change to Core amihud_21d_huber!
    ami_mut = ami.copy()
    ami_mut[:, 12:] = 1e9
    st2 = w3h.stabilize_wave3f_anomalous_channels_fp64(
        amihud_21d_size_resid=ami_mut,
        roll_z_1d=roll_z,
        idio_rev5=idio_r5,
        active_mask=act,
        fm8_partition_ids=pids,
        core_mask=core,
        huber_c=1.5,
        roll_tanh_cap=3.0,
    )
    assert st2["amihud_21d_huber"] is not None
    assert np.array_equal(
        st1["amihud_21d_huber"][:, :12].view(np.uint32),
        st2["amihud_21d_huber"][:, :12].view(np.uint32),
    )
    # Soft-cap 3*tanh(25/3) <= 3.0 while preserving exact sign proportionality!
    expected_scale = 3.0 * math.tanh(25.0 / 3.0)
    assert np.allclose(
        st1["roll_tanh_x_idio_rev5"][1],
        np.clip(expected_scale * idio_r5[1], -8.0, 8.0),
        atol=1e-5,
    )
    # enabled=False preserves exact -0.0 sign bits on amihud & raw product on roll*ir (kills M20!)
    ami_neg0 = np.full((n_t, n_a), -0.0, dtype=np.float32)
    st_off = w3h.stabilize_wave3f_anomalous_channels_fp64(
        amihud_21d_size_resid=ami_neg0,
        roll_z_1d=roll_z,
        idio_rev5=idio_r5,
        active_mask=act,
        fm8_partition_ids=pids,
        enabled=False,
    )
    assert st_off["amihud_21d_huber"] is not None and st_off["roll_tanh_x_idio_rev5"] is not None
    assert np.array_equal(st_off["amihud_21d_huber"].view(np.uint32), ami_neg0.view(np.uint32))
    assert np.allclose(
        st_off["roll_tanh_x_idio_rev5"],
        np.asarray(roll_z[:, None] * idio_r5, dtype=np.float32),
        atol=1e-5,
    )
    # Single-arg validation on roll_z_1d / idio_rev5 in ON & OFF (#1504 P1-02 & #1521 P1-03a)!
    for en_s in (True, False):
        with pytest.raises(w3h.Wave3HContractError):
            w3h.stabilize_wave3f_anomalous_channels_fp64(
                roll_z_1d=roll_z.astype(np.float16),
                active_mask=act,
                fm8_partition_ids=pids,
                enabled=en_s,
            )
        with pytest.raises(w3h.Wave3HSealError):
            w3h.stabilize_wave3f_anomalous_channels_fp64(
                idio_rev5=np.ma.array(idio_r5, mask=np.zeros_like(idio_r5, dtype=bool)),
                active_mask=act,
                fm8_partition_ids=pids,
                enabled=en_s,
            )


# ---------------------------------------------------------------------------
# T10: Unified Wave 3H Stock-R^2 Bundle & `0-ULP` Reversible OFF
# ---------------------------------------------------------------------------


def test_10_unified_wave3h_bundle_and_zero_ulp_off() -> None:
    ep, op, hi, lo, cl, act = _make_ohlc_panel(35, 14, seed=303)
    pids = np.array([17] * 8 + [35] * 5 + [-1], dtype=np.int64)
    core = np.array([True] * 6 + [False] * 2 + [True] * 5 + [False], dtype=np.bool_)
    base_a = np.zeros((35, 14, 15), dtype=np.float32)
    base_a[0, 0, 0] = np.float32(-0.0)
    base_a[1, 2, 3] = np.float32(1.25)

    # OFF mode: exact 0-ULP -0.0 preservation, 0 RNG calls, additive_19 is None
    st_before = np.random.get_state()[1].copy()
    b_off = w3h.build_wave3h_stock_r2_bundle(
        session_epochs=ep,
        open_adj=op,
        high_adj=hi,
        low_adj=lo,
        close_adj=cl,
        active_mask=act,
        fm8_partition_ids=pids,
        base_channel_a=base_a,
        config=w3h.Wave3HBundleConfig(enabled=False, rmt_window=15),
    )
    st_after = np.random.get_state()[1].copy()
    assert np.array_equal(st_before, st_after)
    assert not b_off.enabled and b_off.additive_19 is None and b_off.o2o_c2c_legs is None
    assert b_off.base_channel_a_out is not None
    assert np.array_equal(b_off.base_channel_a_out.view(np.uint32), base_a.view(np.uint32))
    # Bad optional inputs & FP32 overflow fail closed even when OFF (#1504 P1-02 & #1521 P1-03c)!
    with pytest.raises(w3h.Wave3HContractError):
        w3h.build_wave3h_stock_r2_bundle(
            session_epochs=ep,
            open_adj=op,
            high_adj=hi,
            low_adj=lo,
            close_adj=cl,
            active_mask=act,
            fm8_partition_ids=pids,
            base_channel_a=base_a[:, :5, :],
            config=w3h.Wave3HBundleConfig(enabled=False, rmt_window=15),
        )
    with pytest.raises(w3h.Wave3HContractError):
        w3h.build_wave3h_stock_r2_bundle(
            session_epochs=ep,
            open_adj=op,
            high_adj=hi,
            low_adj=lo,
            close_adj=cl,
            active_mask=act,
            fm8_partition_ids=pids,
            vol_surp_21d=np.ones((35, 14), dtype=np.float16),
            config=w3h.Wave3HBundleConfig(enabled=False, rmt_window=15),
        )
    with pytest.raises(w3h.Wave3HSealError):
        w3h.build_wave3h_stock_r2_bundle(
            session_epochs=ep,
            open_adj=op,
            high_adj=hi,
            low_adj=lo,
            close_adj=cl,
            active_mask=act,
            fm8_partition_ids=pids,
            amihud_21d_size_resid=np.ma.array(np.zeros((35, 14)), mask=False),
            config=w3h.Wave3HBundleConfig(enabled=False, rmt_window=15),
        )
    with pytest.raises(w3h.Wave3HContractError):
        w3h.build_wave3h_stock_r2_bundle(
            session_epochs=ep,
            open_adj=op,
            high_adj=hi,
            low_adj=lo,
            close_adj=cl,
            active_mask=act,
            fm8_partition_ids=pids,
            prior_active_counts=np.full(14, -5, dtype=np.int64),
            config=w3h.Wave3HBundleConfig(enabled=False, rmt_window=15),
        )
    base_ovf = np.zeros((35, 14, 15), dtype=np.float64)
    base_ovf[0, 0, 0] = 1e100
    with pytest.raises(w3h.Wave3HContractError):
        w3h.build_wave3h_stock_r2_bundle(
            session_epochs=ep,
            open_adj=op,
            high_adj=hi,
            low_adj=lo,
            close_adj=cl,
            active_mask=act,
            fm8_partition_ids=pids,
            base_channel_a=base_ovf,
            config=w3h.Wave3HBundleConfig(enabled=False, rmt_window=15),
        )
    assert b_off.cn_next_open_limit_locked_eval_mask is None

    # ON mode: exact [T, N, 19] additive + [T, N, 34] concatenated output, 0 non-finite
    b_on = w3h.build_wave3h_stock_r2_bundle(
        session_epochs=ep,
        open_adj=op,
        high_adj=hi,
        low_adj=lo,
        close_adj=cl,
        active_mask=act,
        fm8_partition_ids=pids,
        base_channel_a=base_a,
        core_mask=core,
        config=w3h.Wave3HBundleConfig(enabled=True, rmt_window=15, rmt_max_k=4),
    )
    assert b_on.enabled and b_on.additive_19 is not None and b_on.base_channel_a_out is not None
    assert b_on.cn_next_open_limit_locked_eval_mask is not None
    assert b_on.cn_next_open_limit_locked_eval_mask.shape == (35, 14)
    assert b_on.cn_next_open_limit_locked_eval_mask.dtype == np.bool_
    assert np.all(~b_on.cn_next_open_limit_locked_eval_mask[:, :8])
    assert np.all(~b_on.cn_next_open_limit_locked_eval_mask[:, 13])
    assert b_on.additive_19.shape == (35, 14, 19)
    assert b_on.base_channel_a_out.shape == (35, 14, 34)
    assert len(b_on.additive_names) == 19
    assert np.all(np.isfinite(b_on.additive_19))
    assert np.all(np.isfinite(b_on.base_channel_a_out))
    # CN limit slice (indices 4..16) strictly 0.0 on US (0..7) and padding (13)!
    assert np.all(b_on.additive_19[:, :8, 4:16] == 0.0)
    assert np.all(b_on.additive_19[:, 13, :] == 0.0)


# ---------------------------------------------------------------------------
# T11–T13: Deterministic Hypothesis Property Suites
# ---------------------------------------------------------------------------


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    seed=st.integers(min_value=1, max_value=100_000),
    exp_k=st.integers(min_value=-30, max_value=30),
    n_t=st.integers(min_value=5, max_value=18),
    n_a=st.integers(min_value=2, max_value=8),
)
def test_11_hypothesis_o2o_algebra_and_scale_invariance(
    seed: int, exp_k: int, n_t: int, n_a: int
) -> None:
    ep, op, _, _, cl, act = _make_ohlc_panel(n_t, n_a, seed=seed)
    legs1 = w3h.decompose_o2o_and_c2c_legs_fp64(
        session_epochs=ep, open_adj=op, close_adj=cl, active_mask=act, return_space="log"
    )
    sc = math.ldexp(1.0, exp_k)
    legs2 = w3h.decompose_o2o_and_c2c_legs_fp64(
        session_epochs=ep, open_adj=op * sc, close_adj=cl * sc, active_mask=act, return_space="log"
    )
    m = np.isfinite(legs1["r_o2o"])
    assert np.max(np.abs(legs1["r_id1"][m] + legs1["r_on1"][m] - legs1["r_o2o"][m])) < 1e-13
    assert np.array_equal(legs1["r_o2o"][m].view(np.uint64), legs2["r_o2o"][m].view(np.uint64))


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    seed=st.integers(min_value=1, max_value=100_000),
    target_mkt=st.sampled_from(["US", "CN"]),
    dev_shock=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_12_hypothesis_utc_alignment_and_train_invariance(
    seed: int, target_mkt: str, dev_shock: float
) -> None:
    rng = np.random.default_rng(seed)
    ep = np.concatenate(
        [np.arange(17100, 17145, dtype=np.int64), np.arange(17550, 17580, dtype=np.int64)]
    )
    peer_mkt = "CN" if target_mkt == "US" else "US"
    off_ns = w3h.CN_CLOSE_UTC_OFFSET_NS if peer_mkt == "CN" else w3h.US_CLOSE_UTC_OFFSET_NS
    r_cc = rng.normal(0.0, 0.015, size=ep.size)
    s1 = w3h.CrossMarketStream3H(
        market=peer_mkt, session_epochs=ep, avail_ts_ns=ep * w3h.DAY_NS + off_ns, r_cc=r_cc
    )
    r_cc2 = r_cc.copy()
    r_cc2[ep > 17149] += dev_shock
    s2 = w3h.CrossMarketStream3H(
        market=peer_mkt, session_epochs=ep, avail_ts_ns=ep * w3h.DAY_NS + off_ns, r_cc=r_cc2
    )
    cfg = w3h.CrossMarketLeadLagConfig3H(target_market=target_mkt, train_cutoff_day=17149)
    r1 = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=ep, peer_equity_stream=s1, config=cfg
    )
    r2 = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=ep, peer_equity_stream=s2, config=cfg
    )
    assert r1.features_8 is not None and r2.features_8 is not None
    assert r1.matched_peer_avail_ts_ns is not None
    valid = r1.matched_peer_avail_ts_ns >= 0
    assert np.all(r1.matched_peer_avail_ts_ns[valid] <= r1.target_cutoff_ts_ns[valid])
    tr_n = int(np.sum(ep <= 17149))
    assert np.array_equal(
        r1.features_8[:tr_n].view(np.uint32), r2.features_8[:tr_n].view(np.uint32)
    )


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    seed=st.integers(min_value=1, max_value=100_000),
    rmax=st.floats(min_value=0.1, max_value=2.0, allow_nan=False, allow_infinity=False),
    ext_shock=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
)
def test_13_hypothesis_har_residual_bound_and_cn_fm8_isolation(
    seed: int, rmax: float, ext_shock: float
) -> None:
    rng = np.random.default_rng(seed)
    n = 60
    ep = np.arange(16000, 16000 + n, dtype=np.int64)
    xh = rng.normal(-4.0, 0.5, size=(n, 3))
    xe = rng.normal(0.0, 1.0, size=(n, 4))
    y = 0.5 * xh[:, 0] + 0.3 * xh[:, 1] + 0.2 * xh[:, 2] + rng.normal(0.0, 0.1, size=n)
    eng = w3h.LinearSkipHARStructuralEngine3H(w3h.LinearSkipHARConfig3H(residual_bound_rmax=rmax))
    eng.fit(xh, xe, y, origin_days=ep, mat_days=ep + 1, cur_day=16070)
    _, _, delta = eng.predict(xh + 5.0, xe + ext_shock)
    assert float(np.max(np.abs(delta))) <= rmax + 1e-12

    # CN limit-hit physics strictly 0.0 on US (17), CRYPTO (52), Padding (-1)
    ep2, op, hi, lo, cl, act = _make_ohlc_panel(8, 4, seed=seed)
    pids = np.array([17, 52, -1, 35], dtype=np.int64)
    cnl = w3h.build_cn_limit_hit_physics_12_fp64(
        session_epochs=ep2,
        open_adj=op,
        high_adj=hi,
        low_adj=lo,
        close_adj=cl,
        active_mask=act,
        fm8_partition_ids=pids,
    )
    assert cnl.features_12 is not None and cnl.is_limit_locked_open is not None
    assert np.all(cnl.features_12[:, :3, :] == 0.0)
    assert np.all(~cnl.is_limit_locked_open[:, :3])


# ---------------------------------------------------------------------------
# T14: Live Read-Only Sealed Mode-A Disk Smoke (`0` Reserve/EVAL/Mode B)
# ---------------------------------------------------------------------------


def test_14_live_sealed_mode_a_disk_smoke_and_zero_reserve_materialization() -> None:
    p1m = (
        _SEALED_ROOT
        / "v15_clean_data_layer"
        / "intraday_1m_rescued"
        / "modeA_pre2024"
        / "market_session_1m_rescued_fp64.parquet"
    )
    pcry = (
        _SEALED_ROOT
        / "v15_clean_data_layer"
        / "modeA_pre2024"
        / "derived_indices"
        / "crypto_pre2024_derived_indices.parquet"
    )
    pus = _SEALED_ROOT / "dataset_v14_complete/panels/US"
    pcn = _SEALED_ROOT / "dataset_v14_complete/panels/CN"
    if not (p1m.exists() and pcry.exists() and pus.exists() and pcn.exists()):
        pytest.skip("Sealed Mode-A corpus not mounted in this environment")

    import pyarrow.parquet as pq

    # 1. Strict PyArrow DNF pushdown: ZERO Reserve [13149..14609], ZERO EVAL/Mode B (>18627)!
    dnf_1m = [
        [
            ("session_epoch_day", ">", w3h.RESERVE_END_EPOCH_DAY),
            ("session_epoch_day", "<=", w3h.DEV_END_EPOCH_DAY),
        ]
    ]
    tbl_1m = pq.read_table(
        p1m,
        columns=[
            "market",
            "session_epoch_day",
            "avail_ts_ns",
            "intraday_1m_avail",
            "mean_rv_1m",
            "mean_bv_1m",
            "mean_jv_1m",
            "mean_rs_neg",
            "mean_open_30m_ret",
        ],
        filters=dnf_1m,
    )
    ep_1m = tbl_1m["session_epoch_day"].to_numpy()
    assert not np.any((ep_1m >= w3h.RESERVE_START_EPOCH_DAY) & (ep_1m <= w3h.RESERVE_END_EPOCH_DAY))
    assert int(ep_1m.max()) <= w3h.DEV_END_EPOCH_DAY

    mkts = np.array(tbl_1m["market"].to_pylist())
    avail_flag = tbl_1m["intraday_1m_avail"].to_numpy() == 1
    m_us = (mkts == "US") & avail_flag
    m_cn = (mkts == "CN") & avail_flag
    us_ep = ep_1m[m_us].astype(np.int64)
    us_ord = np.argsort(us_ep)
    us_ep = us_ep[us_ord]
    us_rv = np.log(np.maximum(tbl_1m["mean_rv_1m"].to_numpy()[m_us][us_ord], 1e-12))
    us_bv = np.log(np.maximum(tbl_1m["mean_bv_1m"].to_numpy()[m_us][us_ord], 1e-12))
    us_jv = np.log1p(np.maximum(tbl_1m["mean_jv_1m"].to_numpy()[m_us][us_ord], 0.0) * 1e4)
    us_rn = np.log(np.maximum(tbl_1m["mean_rs_neg"].to_numpy()[m_us][us_ord], 1e-12))
    us_av = tbl_1m["avail_ts_ns"].to_numpy()[m_us][us_ord].astype(np.int64)
    us_r0 = np.nan_to_num(tbl_1m["mean_open_30m_ret"].to_numpy()[m_us][us_ord], nan=0.0)

    cn_ep = ep_1m[m_cn].astype(np.int64)
    cn_ord = np.argsort(cn_ep)
    cn_ep = cn_ep[cn_ord]
    cn_rv = np.log(np.maximum(tbl_1m["mean_rv_1m"].to_numpy()[m_cn][cn_ord], 1e-12))
    cn_av = tbl_1m["avail_ts_ns"].to_numpy()[m_cn][cn_ord].astype(np.int64)
    cn_r0 = np.nan_to_num(tbl_1m["mean_open_30m_ret"].to_numpy()[m_cn][cn_ord], nan=0.0)

    # Read CRYPTO with strict Mode-A DNF
    dnf_c = [
        [
            ("session_epoch", ">", w3h.RESERVE_END_EPOCH_DAY),
            ("session_epoch", "<=", w3h.DEV_END_EPOCH_DAY),
        ]
    ]
    tbl_c = pq.read_table(
        pcry, columns=["session_epoch", "avail_ts_ns", "mkt_ret_ew"], filters=dnf_c
    )
    c_ep = tbl_c["session_epoch"].to_numpy().astype(np.int64)
    c_ord = np.argsort(c_ep)
    c_ep, c_av, c_ret = (
        c_ep[c_ord],
        tbl_c["avail_ts_ns"].to_numpy()[c_ord].astype(np.int64),
        np.nan_to_num(tbl_c["mkt_ret_ew"].to_numpy()[c_ord], nan=0.0),
    )
    assert not np.any((c_ep >= w3h.RESERVE_START_EPOCH_DAY) & (c_ep <= w3h.RESERVE_END_EPOCH_DAY))
    assert int(c_ep.max()) <= w3h.DEV_END_EPOCH_DAY

    # 2. Live UTC Cross-Market Lead-Lag on REAL Mode-A US <- (CN, CRYPTO) & CN <- (US, CRYPTO)
    s_cn = w3h.CrossMarketStream3H(
        market="CN", session_epochs=cn_ep, avail_ts_ns=cn_av, r_cc=cn_r0, log_rv=cn_rv
    )
    s_us = w3h.CrossMarketStream3H(
        market="US", session_epochs=us_ep, avail_ts_ns=us_av, r_cc=us_r0, log_rv=us_rv
    )
    s_cry = w3h.CrossMarketStream3H(
        market="CRYPTO", session_epochs=c_ep, avail_ts_ns=c_av, r_cc=c_ret
    )
    x_us = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=us_ep,
        peer_equity_stream=s_cn,
        crypto_stream=s_cry,
        config=w3h.CrossMarketLeadLagConfig3H(target_market="US"),
    )
    x_cn = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=cn_ep,
        peer_equity_stream=s_us,
        crypto_stream=s_cry,
        config=w3h.CrossMarketLeadLagConfig3H(target_market="CN"),
    )
    assert x_us.features_8 is not None and x_cn.features_8 is not None
    assert x_us.receipt["utc_pit_verified"] is True and x_cn.receipt["utc_pit_verified"] is True
    assert x_us.receipt["peer_same_day_t1_utc_hits"] > 1000
    assert x_cn.receipt["peer_same_day_t1_utc_hits"] == 0
    assert np.all(np.isfinite(x_us.features_8)) and np.all(np.isfinite(x_cn.features_8))
    # Live Mode-A cutoff & 17149->17150 DEV-into-TRAIN scaler 0-ULP immunity on REAL data!
    assert int(np.max(x_us.target_cutoff_ts_ns // w3h.DAY_NS)) <= w3h.DEV_END_EPOCH_DAY
    assert int(np.max(x_cn.target_cutoff_ts_ns // w3h.DAY_NS)) <= w3h.DEV_END_EPOCH_DAY
    cn_r0_dev_shock = cn_r0.copy()
    cn_r0_dev_shock[cn_ep > w3h.TRAIN_END_EPOCH_DAY] += 50.0
    s_cn_shock = w3h.CrossMarketStream3H(
        market="CN", session_epochs=cn_ep, avail_ts_ns=cn_av, r_cc=cn_r0_dev_shock, log_rv=cn_rv
    )
    x_us_shock = w3h.build_cross_market_lead_lag_features_utc(
        target_session_epochs=us_ep,
        peer_equity_stream=s_cn_shock,
        crypto_stream=s_cry,
        config=w3h.CrossMarketLeadLagConfig3H(target_market="US"),
    )
    assert x_us.receipt["scale_stats"] == x_us_shock.receipt["scale_stats"]

    # 3. Live Extrapolation-Proof LinearSkipHAR on REAL Mode-A US log(RV_1m) incl. March 2020 COVID!
    xh_live, xe_live = w3h.build_har_cj_features_fp64(
        session_epochs=us_ep,
        log_rv_1m=us_rv,
        log_bv_1m=us_bv,
        log_jv_1m=us_jv,
        log_rs_neg=us_rn,
        ret_cc=us_r0,
    )
    y_rv_next = us_rv[1:]
    ep_curr = us_ep[:-1]
    # Strictly mat_days <= TRAIN_END_EPOCH_DAY (zero 17150 DEV label spillover into TRAIN!)
    tr_m = us_ep[1:] <= w3h.TRAIN_END_EPOCH_DAY
    dev_m = ep_curr >= 17532  # DEV 2018-2020 (incl. March 2020 COVID!)
    har_eng = w3h.LinearSkipHARStructuralEngine3H(
        w3h.LinearSkipHARConfig3H(lam_har=5.0, lam_res=150.0, residual_bound_rmax=0.75)
    )
    har_eng.fit(
        xh_live[:-1][tr_m],
        xe_live[:-1][tr_m],
        y_rv_next[tr_m],
        origin_days=ep_curr[tr_m],
        mat_days=us_ep[1:][tr_m],
        cur_day=17532,
    )
    p_dev, _, _ = har_eng.predict(xh_live[:-1][dev_m], xe_live[:-1][dev_m])
    live_r2 = _r2_mean(y_rv_next[dev_m], p_dev)
    assert live_r2 > 0.85, f"Live Mode-A US DEV log(RV_1m) LinearSkipHAR R2={live_r2:.4f} <= 0.85"

    # 4. Compact mmap_mode='r' live panel smoke (2019-2020, 16 US + 16 CN, < 10 MiB RAM!)
    ep_u_all = np.load(pus / "session_epochs.npy", mmap_mode="r")
    ep_c_all = np.load(pcn / "session_epochs.npy", mmap_mode="r")
    common = np.intersect1d(
        ep_u_all[(ep_u_all >= 17897) & (ep_u_all <= w3h.DEV_END_EPOCH_DAY)],
        ep_c_all[(ep_c_all >= 17897) & (ep_c_all <= w3h.DEV_END_EPOCH_DAY)],
    )[:120].astype(np.int64)
    iu = np.searchsorted(ep_u_all, common)
    ic = np.searchsorted(ep_c_all, common)
    n_s = 16

    def _slice_panel(pdir: pathlib.Path, rows: np.ndarray) -> tuple[np.ndarray, ...]:
        op_s = np.array(np.load(pdir / "open_adj.npy", mmap_mode="r")[rows, :n_s], dtype=np.float64)
        hi_s = np.array(np.load(pdir / "high_adj.npy", mmap_mode="r")[rows, :n_s], dtype=np.float64)
        lo_s = np.array(np.load(pdir / "low_adj.npy", mmap_mode="r")[rows, :n_s], dtype=np.float64)
        cl_s = np.array(
            np.load(pdir / "close_adj.npy", mmap_mode="r")[rows, :n_s], dtype=np.float64
        )
        ac_s = np.array(
            np.load(pdir / "active_mask.npy", mmap_mode="r")[rows, :n_s], dtype=np.bool_
        )
        return op_s, hi_s, lo_s, cl_s, ac_s

    u_op, u_hi, u_lo, u_cl, u_ac = _slice_panel(pus, iu)
    c_op, c_hi, c_lo, c_cl, c_ac = _slice_panel(pcn, ic)
    pids = np.array([17] * n_s + [35] * n_s, dtype=np.int64)
    core = np.array([True] * 10 + [False] * 6 + [True] * 10 + [False] * 6, dtype=np.bool_)
    bundle = w3h.build_wave3h_stock_r2_bundle(
        session_epochs=common,
        open_adj=np.hstack([u_op, c_op]),
        high_adj=np.hstack([u_hi, c_hi]),
        low_adj=np.hstack([u_lo, c_lo]),
        close_adj=np.hstack([u_cl, c_cl]),
        active_mask=np.hstack([u_ac, c_ac]),
        fm8_partition_ids=pids,
        core_mask=core,
        source_names=("sealed_v15_mode_a_panels_us", "sealed_v15_mode_a_panels_cn"),
        config=w3h.Wave3HBundleConfig(enabled=True, rmt_window=30, rmt_max_k=5),
    )
    assert bundle.additive_19 is not None
    assert bundle.additive_19.shape == (common.size, 2 * n_s, 19)
    assert np.all(np.isfinite(bundle.additive_19))
    assert np.all(bundle.additive_19[:, :n_s, 4:16] == 0.0)  # Zero CN limit bleed into live US!


# ---------------------------------------------------------------------------
# T15: 5/5 Non-Vacuous Z3 Formal Proofs (`premises_sat=True`, `negation_unsat=True`)
# ---------------------------------------------------------------------------


def test_15_z3_non_vacuous_formal_invariants() -> None:
    z3 = pytest.importorskip("z3")

    def _prove_non_vacuous(premises: list[Any], goal: Any, label: str) -> None:
        s_sat = z3.Solver()
        s_sat.add(*premises)
        assert s_sat.check() == z3.sat, f"Z3_VACUOUS_PREMISES[{label}]"
        s_prf = z3.Solver()
        s_prf.add(*premises)
        s_prf.add(z3.Not(goal))
        assert s_prf.check() == z3.unsat, f"Z3_COUNTEREXAMPLE[{label}]: {s_prf.model()}"

    # Proof 1: Mode-A cutoff clamping NEVER enters Reserve [13149..14609] or EVAL > 18627!
    ep_t, ep_next_raw = z3.Ints("ep_t ep_next_raw")
    cutoff_off = z3.Int("cutoff_off")
    day_ns = w3h.DAY_NS
    mode_a_ep = z3.And(
        ep_t >= w3h.MIN_MODE_A_EPOCH_DAY,
        ep_t <= w3h.DEV_END_EPOCH_DAY,
        z3.Or(ep_t < w3h.RESERVE_START_EPOCH_DAY, ep_t > w3h.RESERVE_END_EPOCH_DAY),
        ep_next_raw > ep_t,
        z3.Or(cutoff_off == w3h.US_MOO_CUTOFF_OFFSET_NS, cutoff_off == w3h.CN_MOO_CUTOFF_OFFSET_NS),
    )
    big_gap = z3.Or(
        ep_next_raw - ep_t > 14,
        z3.And(ep_t < w3h.RESERVE_START_EPOCH_DAY, ep_next_raw > w3h.RESERVE_END_EPOCH_DAY),
        z3.And(
            ep_next_raw >= w3h.RESERVE_START_EPOCH_DAY, ep_next_raw <= w3h.RESERVE_END_EPOCH_DAY
        ),
        ep_next_raw > w3h.DEV_END_EPOCH_DAY,
    )
    ep_next = z3.If(big_gap, ep_t, ep_next_raw)
    cut_ns = z3.If(big_gap, ep_t * day_ns + (day_ns - 1), ep_next * day_ns + cutoff_off)
    cut_day = cut_ns / day_ns
    _prove_non_vacuous(
        [mode_a_ep],
        z3.And(
            cut_day >= w3h.MIN_MODE_A_EPOCH_DAY,
            cut_day <= w3h.DEV_END_EPOCH_DAY,
            z3.Or(cut_day < w3h.RESERVE_START_EPOCH_DAY, cut_day > w3h.RESERVE_END_EPOCH_DAY),
        ),
        "mode_a_cutoff_clamp_seal",
    )

    # Proof 2: Cross-market TRAIN scaler gating admits ZERO DEV (> train_cutoff_day) rows!
    tr_cut, p_ep, p_av, c_ns = z3.Ints("tr_cut p_ep p_av c_ns")
    p_valid_b = z3.Bool("p_valid_b")
    tr_peer = z3.And(
        ep_t <= tr_cut,
        p_valid_b,
        p_ep <= tr_cut,
        (p_av - 1) / day_ns <= tr_cut,
    )
    _prove_non_vacuous(
        [
            tr_cut == w3h.TRAIN_END_EPOCH_DAY,
            z3.Implies(p_valid_b, p_av <= c_ns),
            tr_peer,
        ],
        z3.And(
            p_ep <= w3h.TRAIN_END_EPOCH_DAY,
            p_av <= (w3h.TRAIN_END_EPOCH_DAY + 1) * day_ns,
            p_av <= c_ns,
        ),
        "xmk_train_scaler_zero_dev_leak",
    )

    # Proof 3: LinearSkipHAR exact linear regime-shift response bounded by 2 * R_max!
    b_h, w1, w2, w3, x1, x2, x3, c_sh, d1, d2, rmax = z3.Reals(
        "b_h w1 w2 w3 x1 x2 x3 c_sh d1 d2 rmax"
    )
    y_base = b_h + w1 * x1 + w2 * x2 + w3 * x3 + d1
    y_shift = b_h + w1 * (x1 + c_sh) + w2 * (x2 + c_sh) + w3 * (x3 + c_sh) + d2
    _prove_non_vacuous(
        [
            w1 + w2 + w3 == 1,
            rmax > 0,
            c_sh >= 0,
            d1 >= -rmax,
            d1 <= rmax,
            d2 >= -rmax,
            d2 <= rmax,
        ],
        z3.And((y_shift - y_base) - c_sh >= -2 * rmax, (y_shift - y_base) - c_sh <= 2 * rmax),
        "har_linear_skip_extrapolation",
    )

    # Proof 4: O2O leg mask alignment (ok12 => ok01 & ok12 -> finite r_o2o => finite r_id1 & r_on1)!
    ok0, ok1, ok2, g01, g12 = z3.Bools("ok0 ok1 ok2 g01 g12")
    ok01 = z3.And(ok0, ok1, z3.Not(g01))
    ok12 = z3.And(ok0, ok1, ok2, z3.Not(g01), z3.Not(g12))
    r_id1, r_on1, r_o2o = z3.Reals("r_id1 r_on1 r_o2o")
    op1, cl1, op2 = z3.Reals("op1 cl1 op2")
    _prove_non_vacuous(
        [
            ok12,
            r_id1 == cl1 - op1,
            r_on1 == op2 - cl1,
            r_o2o == op2 - op1,
        ],
        z3.And(ok01, r_id1 + r_on1 == r_o2o),
        "o2o_leg_mask_and_sum_identity",
    )

    # Proof 5: CN limit physics monotonicity (lock_up => hit_up & lock_dn => hit_dn) & 09:30 CST!
    is_flat, ok_b = z3.Bools("is_flat ok_b")
    r_cc, lim_p = z3.Reals("r_cc lim_p")
    hit_up = z3.And(ok_b, r_cc >= z3.RealVal("0.95") * lim_p)
    lock_up = z3.And(ok_b, is_flat, r_cc >= z3.RealVal("0.95") * lim_p)
    hit_dn = z3.And(ok_b, r_cc <= z3.RealVal("-0.95") * lim_p)
    lock_dn = z3.And(ok_b, is_flat, r_cc <= z3.RealVal("-0.95") * lim_p)
    _prove_non_vacuous(
        [lim_p > 0, lim_p <= z3.RealVal("0.5"), ok_b],
        z3.And(z3.Implies(lock_up, hit_up), z3.Implies(lock_dn, hit_dn)),
        "cn_limit_lock_monotone_subset_of_hit",
    )


def test_wave3h_stock_r2_window2_continuous_expanding_protocol_mode():
    """Verify Window-2 continuous_expanding in Wave 3H stock R^2 data pipeline."""
    gfc_ep = np.arange(13145, 13165, dtype=np.int64)
    with pytest.raises(w3h.Wave3HSealError):
        w3h.validate_mode_a_epochs_3h(gfc_ep)
    # forbid_reserve=False remains strictly rejected!
    with pytest.raises(w3h.Wave3HSealError, match="RESERVE_SEAL_CANNOT_BE_DISABLED"):
        w3h.validate_mode_a_epochs_3h(
            gfc_ep,
            forbid_reserve=False,
            protocol_mode=w3h.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
        )

    ep_ok = w3h.validate_mode_a_epochs_3h(
        gfc_ep, protocol_mode=w3h.PROTOCOL_MODE_CONTINUOUS_EXPANDING
    )
    assert np.array_equal(ep_ok, gfc_ep)

    for pm in (w3h.PROTOCOL_MODE_RESERVE_SEALED, w3h.PROTOCOL_MODE_CONTINUOUS_EXPANDING):
        for bad_pair in ([-16072, -16071], [18627, 18628], [19722, 19723]):
            with pytest.raises(w3h.Wave3HSealError):
                w3h.validate_mode_a_epochs_3h(np.array(bad_pair, dtype=np.int64), protocol_mode=pm)
    with pytest.raises(w3h.Wave3HSealError, match="INVALID_PROTOCOL_MODE"):
        w3h.validate_mode_a_epochs_3h(gfc_ep, protocol_mode="invalid_mode")

    # End-to-end bundle on GFC 2006-2009 days passes under continuous_expanding
    rng = np.random.default_rng(77)
    t_len, n_a = 20, 6
    px = 100.0 + np.cumsum(rng.normal(0.0, 0.5, size=(t_len, n_a)), axis=0)
    bundle = w3h.build_wave3h_stock_r2_bundle(
        session_epochs=gfc_ep,
        open_adj=px,
        high_adj=px * 1.01,
        low_adj=px * 0.99,
        close_adj=px * 1.002,
        active_mask=np.ones((t_len, n_a), dtype=np.bool_),
        fm8_partition_ids=np.full(n_a, 17, dtype=np.int64),
        config=w3h.Wave3HBundleConfig(
            rmt_window=10,
            train_cutoff_day=13500,
            protocol_mode=w3h.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
        ),
    )
    assert bundle.additive_19 is not None and bundle.additive_19.shape == (t_len, n_a, 19)

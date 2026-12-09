"""Adversarial & property-based verification suite for V15 2-dataset encyclopedia pipeline.

Covers:
  - Strict ``0.000e+00`` suffix-mutation causality on EVERY macro, breadth, volatility,
    microstructure, cross-sectional factor (all 9), FINRA shortflow, and ``#2512`` Hidden Market
    Physics formula (Kritzman-Li eigenvalue absorption, BVC signed flow, Lo-MacKinlay lead-lag,
    downside/upside co-jumps).
  - Causal forward-chaining seam invariance (2023-12-29 -> 2024-01-02 dividend/split cancellation).
  - Strict ``0.000e+00`` FM-8 cross-market isolation (US=17, CN=35, CRYPTO=52).
  - Degenerate/boundary regimes: singleton ``N=1``, small ``N=2/4/8/9``, flat pegs
    ``O==H==L==C``, zero volume, partial-NaN, all-NaN, ``0 ns`` UTC, pre-1926 negative int64 ns.
  - OHLC structural repair invariants, idempotency, causality & bit-exact ledger reversibility.
  - Safety guards, atomic hardlink invariants, Mode-A-only anti-noise gate discipline,
    sandbox tamper/symlink/leak killing, and live verification of BOTH unified manifests plus
    original certified Mode A (302) / Mode B (41) manifests.

All Hypothesis tests use inline ``@settings(derandomize=True, database=None, ...)``.
Zero mocks, zero stubs, zero bare asserts, zero skips, pure IEEE FP32/FP64 CPU-only.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import math
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
_SCRIPTS_ROOT = _REPO_ROOT / "scripts"
for _p in (str(_SRC_ROOT), str(_SCRIPTS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v15_complete_2datasets_encyclopedia as enc  # noqa: E402
from v15_materialize_purified_dataset import (  # noqa: E402
    DEFAULT_OUTPUT_DIR,
    MODE_A_MAX_EPOCH_DAY,
    NS_PER_DAY,
    sha256_file,
    verify_sealed_manifest,
)

from mars_titan.v15.contracts.types import SEAL_CUTOFF_TS_NS, DataMode  # noqa: E402


def _assert_bit_equal_prefix(a: np.ndarray, b: np.ndarray, cut: int, label: str) -> None:
    """Assert ``a[:cut]`` and ``b[:cut]`` match bit-for-bit including NaN locations."""
    pa_s = np.asarray(a[:cut], dtype=np.float64)
    pb_s = np.asarray(b[:cut], dtype=np.float64)
    nan_a = np.isnan(pa_s)
    nan_b = np.isnan(pb_s)
    assert np.array_equal(nan_a, nan_b), f"{label}: NaN mask diverged before cutoff {cut}"
    fin = ~nan_a
    if bool(np.any(fin)):
        max_d = float(np.max(np.abs(pa_s[fin] - pb_s[fin])))
        assert max_d == 0.0, f"{label}: prefix causality violated (max_abs_diff={max_d:.3e})"


def _make_synthetic_ohlcv_panel(
    rng: np.random.Generator,
    t_len: int,
    n_assets: int,
    *,
    base_price: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate clean strictly positive finite OHLCV + dvol arrays from deterministic RNG."""
    log_r = rng.normal(0.0003, 0.02, size=(t_len, n_assets))
    close = base_price * np.exp(np.cumsum(log_r, axis=0))
    gap = rng.normal(0.0, 0.005, size=(t_len, n_assets))
    open_ = np.empty_like(close)
    open_[0] = close[0] * np.exp(gap[0])
    open_[1:] = close[:-1] * np.exp(gap[1:])
    spread_hi = np.abs(rng.normal(0.01, 0.006, size=(t_len, n_assets)))
    spread_lo = np.abs(rng.normal(0.01, 0.006, size=(t_len, n_assets)))
    high = np.maximum(open_, close) * (1.0 + spread_hi)
    low = np.minimum(open_, close) * np.maximum(0.2, 1.0 - spread_lo)
    vol = rng.lognormal(mean=12.0, sigma=1.2, size=(t_len, n_assets))
    dvol = close * vol
    return open_, high, low, close, vol, dvol


# ---------------------------------------------------------------------------
# 1. Strict 0.000e+00 Suffix-Mutation Causality (Hypothesis Property Tests)
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=25)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    n=st.integers(min_value=35, max_value=90),
    cut_frac=st.floats(min_value=0.25, max_value=0.8),
)
def test_rolling_primitives_zero_lookahead_property(seed: int, n: int, cut_frac: float) -> None:
    """Mutating x[cut:] to extreme values leaves every 1D causal primitive bit-equal on [:cut]."""
    rng = np.random.default_rng(seed)
    x = np.exp(np.cumsum(rng.normal(0.0, 0.03, size=n))) * 10.0
    y = rng.normal(0.0, 0.02, size=n)
    nan_pos = rng.random(n) < 0.08
    x[nan_pos] = np.nan
    cut = max(5, min(n - 2, int(n * cut_frac)))

    x2 = x.copy()
    y2 = y.copy()
    x2[cut:] = x2[cut:] * 97.5 + 1234.5
    x2[cut] = np.nan
    y2[cut:] = -y2[cut:] * 42.0 + 9.0

    for name, f1, f2 in (
        (
            "zscore",
            enc.causal_rolling_zscore_past(x, 15, min_obs=5),
            enc.causal_rolling_zscore_past(x2, 15, min_obs=5),
        ),
        (
            "pct",
            enc.causal_rolling_percentile_past(x, 20, min_obs=5),
            enc.causal_rolling_percentile_past(x2, 20, min_obs=5),
        ),
        (
            "std",
            enc.causal_rolling_std(x, 12, min_obs=4),
            enc.causal_rolling_std(x2, 12, min_obs=4),
        ),
        (
            "mean",
            enc.causal_rolling_mean(x, 12, min_obs=4),
            enc.causal_rolling_mean(x2, 12, min_obs=4),
        ),
        (
            "sum",
            enc.causal_rolling_sum(x, 10, min_obs=3),
            enc.causal_rolling_sum(x2, 10, min_obs=3),
        ),
        ("ema", enc.causal_ema(x, 10), enc.causal_ema(x2, 10)),
        ("diff", enc.causal_diff(x, 5), enc.causal_diff(x2, 5)),
        ("log_ret", enc.causal_log_ret(x, 5), enc.causal_log_ret(x2, 5)),
        (
            "consec",
            enc.causal_consecutive_true(x > 10.0, np.isfinite(x)),
            enc.causal_consecutive_true(x2 > 10.0, np.isfinite(x2)),
        ),
        (
            "corr",
            enc.causal_rolling_corr(x, y, 15, min_obs=5),
            enc.causal_rolling_corr(x2, y2, 15, min_obs=5),
        ),
    ):
        _assert_bit_equal_prefix(f1, f2, cut, name)

    # Also test Sahm rule monthly indicator
    u1 = 3.5 + np.cumsum(rng.normal(0.0, 0.15, size=n))
    u1 = np.clip(u1, 1.0, 20.0)
    u2 = u1.copy()
    u2[cut:] = 19.5
    s1, g1, fl1 = enc.compute_sahm_rule_monthly(u1)
    s2, g2, fl2 = enc.compute_sahm_rule_monthly(u2)
    _assert_bit_equal_prefix(s1, s2, cut, "sahm_3m")
    _assert_bit_equal_prefix(g1, g2, cut, "unrate_min12")
    _assert_bit_equal_prefix(fl1, fl2, cut, "sahm_flag")


@settings(derandomize=True, database=None, deadline=None, max_examples=15)
@given(
    seed=st.integers(min_value=0, max_value=5_000),
    n_grid=st.integers(min_value=20, max_value=60),
)
def test_asof_align_and_macro_encyclopedia_zero_lookahead(seed: int, n_grid: int) -> None:
    """Mutating publications after ``grid[cut-1]`` causes 0.000e+00 drift on all macro cols."""
    rng = np.random.default_rng(seed)
    m = n_grid + 130  # enough rows to pass min_obs=60 for z-scores & 120 for percentiles
    grid = np.arange(m, dtype=np.int64) * NS_PER_DAY
    cut = m - 15
    cut_ts = int(grid[cut - 1])

    daily_keys = (
        "DGS10",
        "DGS2",
        "DGS3MO",
        "DGS5",
        "DGS1",
        "DGS20",
        "DGS30",
        "DFII10",
        "T10YIE",
        "T5YIFR",
        "DFF",
        "SOFR",
        "DBAA",
        "DAAA",
        "VIX",
        "DCOILWTICO",
        "DCOILBRENTEU",
        "DHHNGSP",
        "DTWEXBGS",
        "DEXCHUS",
        "DEXJPUS",
        "DEXUSEU",
        "USEPUINDXD",
        "TEDRATE",
        "STLFSI4",
        "WALCL",
        "WTREGEN",
        "RRPONTSYD",
        "FED_NET_LIQ",
    )
    monthly_keys = (
        "shiller_earnings_yield_cape",
        "excess_cape_yield_pct",
        "shiller_div_yield_pct",
        "div_yield_minus_gs10_pct",
        "shiller_payout_ratio",
        "shiller_cpi_yoy_pct",
        "shiller_real_gs10_pct",
        "shiller_cape_pct_10y",
        "cpi_yoy_pct",
        "cpi_3m_ann_pct",
        "cpi_accel_yoy",
        "core_pce_yoy_pct",
        "sahm_rule_3m_indicator",
        "unrate_minus_min12m",
        "sahm_recession_flag",
        "unrate_yoy_diff",
        "indpro_g1m",
        "indpro_g3m",
        "indpro_g6m",
        "indpro_g12m",
        "indpro_accel_3m",
        "payems_g1m",
        "payems_g3m",
        "payems_g12m",
        "rsxfs_g3m",
        "rsxfs_g12m",
        "rsafs_g12m",
        "gold_level_usd",
        "gold_log_ret_3m",
        "gold_log_ret_12m",
        "copper_level_usd",
        "copper_log_ret_6m",
        "copper_log_ret_12m",
    )
    al1, al2 = {}, {}
    for k in daily_keys:
        av = grid[::1].copy()
        vv = np.abs(rng.normal(4.0, 0.8, size=m)) + 0.5
        if k in ("WALCL", "FED_NET_LIQ"):
            vv *= 1e12
        elif k in ("WTREGEN", "RRPONTSYD"):
            vv *= 1e11
        elif k == "DBAA":
            vv += 1.2
        vv2 = vv.copy()
        vv2[av > cut_ts] = vv2[av > cut_ts] * 50.0 + 333.0
        al1[k] = enc.causal_asof_align(grid, av, vv)
        al2[k] = enc.causal_asof_align(grid, av, vv2)
    mo1, mo2 = {}, {}
    for k in monthly_keys:
        av = grid[::20].copy()
        vv = np.abs(rng.normal(3.0, 0.6, size=av.size)) + 0.5
        vv2 = vv.copy()
        vv2[av > cut_ts] = 999.0
        mo1[k] = enc.causal_asof_align(grid, av, vv)
        mo2[k] = enc.causal_asof_align(grid, av, vv2)

    f1, p1, _f2p, mx1, mn1 = enc.compute_macro_encyclopedia_features_from_aligned(
        grid, al1, monthly_precomputed=mo1
    )
    f2, p2, _f2p2, mx2, mn2 = enc.compute_macro_encyclopedia_features_from_aligned(
        grid, al2, monthly_precomputed=mo2
    )
    assert np.array_equal(mx1[:cut], mx2[:cut]), "macro max_avail_ts_ns leaked future date"
    assert np.array_equal(mn1[:cut], mn2[:cut]), "macro oldest_avail_ts_ns leaked future date"
    assert len(f1) >= 95, f"expected >=95 macro candidate features, got {len(f1)}"
    for col in f1:
        _assert_bit_equal_prefix(f1[col], f2[col], cut, f"macro.{col}")
        assert not bool(np.any(np.isinf(f1[col]))), f"macro.{col} emitted ±Inf"
    for pcol in p1:
        assert np.array_equal(p1[pcol][:cut], p2[pcol][:cut]), f"macro.{pcol} leaked future"
        uniq = set(np.unique(p1[pcol]).tolist())
        assert uniq.issubset({-1, 0, 1}), f"macro.{pcol} invalid EraTag values {uniq}"


@settings(derandomize=True, database=None, max_examples=6, deadline=None)
@given(seed=st.integers(min_value=1, max_value=2_000))
def test_breadth_factors_and_2512_physics_zero_lookahead_and_fm8(seed: int) -> None:
    """Suffix-mutation proof on ALL breadth, microstructure, 9 factors & #2512 physics outputs."""
    rng = np.random.default_rng(seed)
    t_len = 280  # activates 252d NH/NL, MOM_12_1 (t>=253), 63d Kritzman-Li AR & absorption delta!
    n_assets = 40  # >=32 activates full K=16 (4 dvol x 4 vol) buckets!
    cut = 265
    o, h, lo, c, v, dv = _make_synthetic_ohlcv_panel(rng, t_len, n_assets)
    vix = 18.0 + np.abs(rng.normal(0.0, 4.0, size=t_len))
    dates = [(dt.date(2020, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(t_len)]

    r1 = enc.compute_panel_breadth_physics_core(
        session_dates=dates,
        open_m=o,
        high_m=h,
        low_m=lo,
        close_m=c,
        vol_m=v,
        dvol_m=dv,
        traded_m=None,
        quarantine_m=None,
        ann_days=252,
        vix_aligned=vix,
        market="US",
    )

    # Hostile suffix mutation on [cut:] across ALL arrays + VIX
    o2, h2, l2, c2, v2, dv2 = o.copy(), h.copy(), lo.copy(), c.copy(), v.copy(), dv.copy()
    o2[cut:] *= 8.5
    h2[cut:] *= 12.0
    l2[cut:] *= 0.25
    c2[cut:] *= 7.0
    v2[cut:] *= 50.0
    dv2[cut:] *= 350.0
    vix2 = vix.copy()
    vix2[cut:] = 85.0

    r2 = enc.compute_panel_breadth_physics_core(
        session_dates=dates,
        open_m=o2,
        high_m=h2,
        low_m=l2,
        close_m=c2,
        vol_m=v2,
        dvol_m=dv2,
        traded_m=None,
        quarantine_m=None,
        ann_days=252,
        vix_aligned=vix2,
        market="US",
    )

    assert "vix_vrp_daily" in r1, "US partition must include vix_vrp_daily"
    for k in (
        "absorption_ratio_k1_63d",
        "absorption_ratio_k3_63d",
        "absorption_cov_eff_rank_norm_63d",
        "absorption_cov_entropy_63d",
        "absorption_ratio_delta_21_63",
        "cs_var_share_entropy_norm",
        "cs_var_eff_rank_ratio",
        "bvc_dvol_imb_agg",
        "bvc_imb_median",
        "bvc_imb_dispersion",
        "bvc_dvol_flow_cum_5d",
        "bvc_dvol_flow_cum_21d",
        "lead_lag_xautocorr_21d",
        "lead_lag_xautocorr_63d",
        "lead_lag_asym_63d",
        "lead_lag_diffusion_spread",
        "lead_lag_diffusion_spread_5d",
        "downside_cojump_ratio",
        "upside_cojump_ratio",
        "carbon_log_dispersion",
        "fac_mom_12_1_ret",
        "fac_tail_skew_ret",
        "fac_overnight_vs_intraday_ret",
    ):
        assert k in r1, f"missing required physics/factor column {k}"
        assert bool(np.any(np.isfinite(r1[k][:cut]))), f"{k} stayed completely NaN on 280x40 panel"

    for k, a1 in r1.items():
        if a1.dtype.kind == "f":
            _assert_bit_equal_prefix(a1, r2[k], cut, f"breadth.{k}")
            assert not bool(np.any(np.isinf(a1))), f"breadth.{k} emitted ±Inf"
        else:
            assert np.array_equal(a1[:cut], r2[k][:cut]), f"breadth.{k} int prefix drifted"

    # Value-range physics checks
    ar1 = r1["absorption_ratio_k1_63d"]
    ar3 = r1["absorption_ratio_k3_63d"]
    ok_ar = np.isfinite(ar1) & np.isfinite(ar3)
    assert bool(
        np.all(
            (ar1[ok_ar] >= 0.0) & (ar1[ok_ar] <= ar3[ok_ar] + 1e-12) & (ar3[ok_ar] <= 1.0 + 1e-12)
        )
    ), "Kritzman-Li AR violated 0 <= AR_k1 <= AR_k3 <= 1"
    bvc = r1["bvc_dvol_imb_agg"]
    assert bool(np.all(np.abs(bvc[np.isfinite(bvc)]) <= 1.0 + 1e-12)), (
        "BVC imbalance outside [-1, 1]"
    )
    dcj = r1["downside_cojump_ratio"]
    assert bool(np.all((dcj[np.isfinite(dcj)] >= 0.0) & (dcj[np.isfinite(dcj)] <= 1.0))), (
        "downside_cojump_ratio outside [0, 1]"
    )

    # Strict FM-8 isolation: CN & CRYPTO must NOT emit US vix_vrp_daily even if passed vix
    r_cn = enc.compute_panel_breadth_physics_core(
        session_dates=dates[:40],
        open_m=o[:40],
        high_m=h[:40],
        low_m=lo[:40],
        close_m=c[:40],
        vol_m=v[:40],
        dvol_m=dv[:40],
        traded_m=None,
        quarantine_m=None,
        ann_days=252,
        vix_aligned=vix[:40],
        market="CN",
    )
    r_cr = enc.compute_panel_breadth_physics_core(
        session_dates=dates[:40],
        open_m=o[:40],
        high_m=h[:40],
        low_m=lo[:40],
        close_m=c[:40],
        vol_m=v[:40],
        dvol_m=dv[:40],
        traded_m=None,
        quarantine_m=None,
        ann_days=365,
        vix_aligned=vix[:40],
        market="CRYPTO",
    )
    assert "vix_vrp_daily" not in r_cn, "FM-8 leak: vix_vrp_daily inside CN"
    assert "vix_vrp_daily" not in r_cr, "FM-8 leak: vix_vrp_daily inside CRYPTO"


@settings(derandomize=True, database=None, max_examples=20)
@given(
    seed=st.integers(min_value=0, max_value=5_000),
    t_len=st.integers(min_value=40, max_value=85),
)
def test_finra_shortflow_stats_and_dynamics_zero_lookahead(seed: int, t_len: int) -> None:
    """FINRA daily stats satisfy quantile ordering, valid bounds & 0.000e+00 suffix causality."""
    rng = np.random.default_rng(seed)
    cut = t_len - 8
    recs = []
    for _t in range(t_len):
        tv = rng.integers(100, 100_000, size=25).astype(np.float64)
        sv = np.floor(tv * rng.uniform(0.05, 0.95, size=25))
        ev = np.floor(sv * rng.uniform(0.0, 0.12, size=25))
        pr = rng.uniform(2.0, 400.0, size=25)
        st_d = enc.compute_finra_shortflow_daily_stats(sv, ev, tv, prices=pr)
        assert (
            0.0
            <= st_d["sr_p10"]
            <= st_d["sr_p25"]
            <= st_d["sr_p50"]
            <= st_d["sr_p75"]
            <= st_d["sr_p90"]
            <= 1.0
        ), f"FINRA quantile ordering violated: {st_d}"
        assert 0.0 <= st_d["sr_dvw_us_panel_mean"] <= 1.0, "FINRA dvw short ratio outside [0,1]"
        recs.append(st_d)

    keys = [k for k in recs[0] if k != "n_tickers"]
    d1 = {k: np.asarray([r[k] for r in recs], dtype=np.float64) for k in keys}
    d2 = {k: v.copy() for k, v in d1.items()}
    for k in d2:
        d2[k][cut:] = 0.99 if k != "total_vol_sum" else 9e9
    out1 = enc.add_finra_causal_dynamics(d1)
    out2 = enc.add_finra_causal_dynamics(d2)
    for k in out1:
        _assert_bit_equal_prefix(out1[k], out2[k], cut, f"finra.{k}")
        assert not bool(np.any(np.isinf(out1[k]))), f"finra.{k} emitted ±Inf"


# ---------------------------------------------------------------------------
# 2. Causal Forward-Chain Seam Cancellation (2023-12-29 -> 2024-01-02)
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=30)
@given(
    prev_adj=st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    prev_raw=st.floats(min_value=1.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    div_factor=st.floats(min_value=0.5, max_value=0.995, allow_nan=False, allow_infinity=False),
    ex_idx=st.integers(min_value=3, max_value=15),
)
def test_forward_chain_cancels_future_dividend_back_adjustment(
    prev_adj: float, prev_raw: float, div_factor: float, ex_idx: int
) -> None:
    """Backward adj_factor from a future ex-date cancels out completely BEFORE ``ex_idx``."""
    n = 20
    raw_c = np.full(n, prev_raw * 1.01, dtype=np.float64)
    raw_c[ex_idx:] = raw_c[ex_idx:] * div_factor  # exact ex-div raw price drop!
    raw_o = raw_c * 0.999
    raw_h = raw_c * 1.005
    raw_l = raw_c * 0.995

    # Scenario A: NO dividend occurred yet (af == 1.0 everywhere)
    af_no_div = np.ones(n, dtype=np.float64)
    _, _, _, c_no_div = enc.forward_chain_holdout_ohlc_causal(
        raw_o, raw_h, raw_l, raw_c, af_no_div, prev_adj, prev_raw
    )
    # Scenario B: Future dividend on ex_idx scaled ALL earlier backward adj_factors by div_factor!
    af_with_div = np.ones(n, dtype=np.float64)
    af_with_div[:ex_idx] = div_factor
    _, _, _, c_with_div = enc.forward_chain_holdout_ohlc_causal(
        raw_o, raw_h, raw_l, raw_c, af_with_div, prev_adj, prev_raw
    )
    # STRICT ZERO LOOKAHEAD: pre-ex_idx chained prices are BIT-EXACT identical!
    assert np.allclose(c_no_div[:ex_idx], c_with_div[:ex_idx], rtol=0.0, atol=0.0), (
        "Future dividend leaked into pre-ex-date chained prices!"
    )
    # Exact seam return equality on day 0
    assert math.isclose(c_with_div[0] / prev_adj, raw_c[0] / prev_raw, rel_tol=1e-12), (
        "Seam return mismatch on first Mode B session"
    )
    # On ex_idx itself, total return is preserved (no fake ex-dividend drop!)
    assert math.isclose(c_with_div[ex_idx], c_with_div[ex_idx - 1], rel_tol=1e-12), (
        "Ex-dividend total-return continuity broken on ex_idx"
    )


def test_forward_chain_rejects_nonpositive_anchor() -> None:
    arr = np.array([10.0, 10.5])
    with pytest.raises(ValueError, match=r"Invalid non-positive anchor or adj_factor\[0\]"):
        enc.forward_chain_holdout_ohlc_causal(arr, arr, arr, arr, np.ones(2), 0.0, 10.0)
    with pytest.raises(ValueError, match=r"Invalid non-positive anchor or adj_factor\[0\]"):
        enc.forward_chain_holdout_ohlc_causal(arr, arr, arr, arr, np.array([0.0, 1.0]), 10.0, 10.0)
    # Empty input returns 4 empty arrays safely
    eo, eh, el, ec = enc.forward_chain_holdout_ohlc_causal(
        np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.empty(0), 10.0, 10.0
    )
    assert eo.size == eh.size == el.size == ec.size == 0, "empty forward chain must be empty"


# ---------------------------------------------------------------------------
# 3. Degenerate & Hostile Boundary Regimes (#2512)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_assets", [1, 2, 4, 9])
def test_degenerate_small_and_singleton_markets_no_inf_or_crash(n_assets: int) -> None:
    """Singleton (N=1) and small markets (N=2,4,9) never crash or emit ±Inf."""
    rng = np.random.default_rng(100 + n_assets)
    t_len = 35
    o, h, lo, c, v, dv = _make_synthetic_ohlcv_panel(rng, t_len, n_assets)
    dates = [(dt.date(2022, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(t_len)]
    res = enc.compute_panel_breadth_physics_core(
        session_dates=dates,
        open_m=o,
        high_m=h,
        low_m=lo,
        close_m=c,
        vol_m=v,
        dvol_m=dv,
        traded_m=None,
        quarantine_m=None,
        ann_days=252,
        market="CN",
    )
    for k, arr in res.items():
        if arr.dtype.kind == "f":
            assert not bool(np.any(np.isinf(arr))), f"N={n_assets}: {k} emitted ±Inf"
    if n_assets == 1:
        assert bool(np.all(np.isnan(res["cs_ret_std"]))), "N=1 cs_ret_std must be NaN"
        assert bool(np.all(np.isnan(res["cs_var_share_entropy_norm"]))), "N=1 entropy must be NaN"
    # N < 10 must leave quintile factors honestly NaN (never fabricate long-short from tiny baskets)
    assert bool(np.all(np.isnan(res["fac_rev_5d_ret"]))), f"N={n_assets} must have NaN factors"


def test_flat_peg_and_zero_volume_and_partial_nan_bars() -> None:
    """Flat pegs (O==H==L==C), zero volume, all-NaN & partial-NaN produce clean bounded outputs."""
    t_len, n_assets = 70, 16
    dates = [(dt.date(2021, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(t_len)]
    peg = np.full((t_len, n_assets), 1.0, dtype=np.float64)
    vol = np.full((t_len, n_assets), 1000.0, dtype=np.float64)

    # Case A: Exact flat peg with positive volume
    r_peg = enc.compute_panel_breadth_physics_core(
        session_dates=dates,
        open_m=peg,
        high_m=peg,
        low_m=peg,
        close_m=peg,
        vol_m=vol,
        dvol_m=vol,
        traded_m=None,
        quarantine_m=None,
        ann_days=365,
        market="CRYPTO",
    )
    for k, arr in r_peg.items():
        if arr.dtype.kind == "f":
            assert not bool(np.any(np.isinf(arr))), f"flat peg {k} emitted ±Inf"
    assert bool(np.all(r_peg["bvc_dvol_imb_agg"] == 0.0)), "flat peg BVC must be 0.0"
    assert bool(np.all(r_peg["clv_mean"] == 0.0)), "flat peg CLV must be 0.0"
    assert bool(np.all(r_peg["vol_pk_med_ann"] == 0.0)), "flat peg Parkinson vol must be 0.0"
    nh20 = r_peg["pct_new_high_20d"][25:]
    nl20 = r_peg["pct_new_low_20d"][25:]
    assert bool(np.all(nh20 == 0.0)) and bool(np.all(nl20 == 0.0)), (
        "flat peg must not simultaneously register as both 20d high and 20d low"
    )
    assert bool(np.all(np.isnan(r_peg["absorption_ratio_k1_63d"]))), (
        "flat peg zero-variance covariance must return honest NaN absorption"
    )

    # Case B: Zero volume everywhere
    zero_v = np.zeros((t_len, n_assets), dtype=np.float64)
    rng = np.random.default_rng(77)
    o, h, lo, c, _, _ = _make_synthetic_ohlcv_panel(rng, t_len, n_assets)
    r_zv = enc.compute_panel_breadth_physics_core(
        session_dates=dates,
        open_m=o,
        high_m=h,
        low_m=lo,
        close_m=c,
        vol_m=zero_v,
        dvol_m=zero_v,
        traded_m=None,
        quarantine_m=None,
        ann_days=252,
        market="US",
    )
    assert bool(np.all(r_zv["volume_presence_i8"] == -1)), "zero vol must set volume_presence=-1"
    assert bool(np.all(np.isnan(r_zv["amihud_median"]))), "zero vol Amihud must be NaN"
    assert bool(np.all(np.isnan(r_zv["dvol_hhi"]))), "zero vol HHI must be NaN"
    assert bool(np.all(np.isnan(r_zv["bvc_dvol_imb_agg"]))), "zero vol BVC must be NaN"
    assert bool(np.all(np.isnan(r_zv["trin_arms_index"]))), "zero vol TRIN must be NaN"

    # Case C: Partial-NaN and all-NaN session
    o_p = o.copy()
    o_p[5, :8] = np.nan  # partial-NaN open
    c_p = c.copy()
    c_p[10, :] = np.nan  # completely absent holiday row
    r_pn = enc.compute_panel_breadth_physics_core(
        session_dates=dates[:20],
        open_m=o_p[:20],
        high_m=h[:20],
        low_m=lo[:20],
        close_m=c_p[:20],
        vol_m=vol[:20],
        dvol_m=vol[:20],
        traded_m=None,
        quarantine_m=None,
        ann_days=252,
        market="US",
    )
    assert int(r_pn["n_active_assets"][10]) == 0, "all-NaN row must report 0 active assets"
    assert math.isnan(float(r_pn["cs_ret_mean"][10])), "all-NaN row mean return must be NaN"
    assert int(r_pn["ohlc_presence_i8"][10]) == -1, "all-NaN row ohlc_presence must be -1"

    # Case D: Empty FINRA day (all zero volume)
    empty_fin = enc.compute_finra_shortflow_daily_stats(
        np.array([0.0, 0.0]), np.array([0.0, 0.0]), np.array([0.0, 0.0])
    )
    assert empty_fin["n_tickers"] == 0.0 and math.isnan(empty_fin["sr_p50"]), (
        "zero-vol FINRA day must yield n_tickers=0 and NaN quantiles"
    )


def test_epoch_zero_ns_and_pre_1926_timestamps_no_wraparound() -> None:
    """Verify exact int64 ns at 0 ns UTC (1970-01-01), leap days, Mode A/B seam, and 1871-01-01."""
    assert enc.iso_date_to_utc_midnight_ns("1970-01-01") == 0, "1970-01-01 must be literal 0 ns"
    ns_1871 = enc.iso_date_to_utc_midnight_ns("1871-01-01")
    ns_1926 = enc.iso_date_to_utc_midnight_ns("1926-07-01")
    assert ns_1871 < ns_1926 < 0, f"pre-1926 negative int64 ordering broken: {ns_1871}, {ns_1926}"
    assert ns_1871 == -36_159 * NS_PER_DAY, f"unexpected 1871-01-01 ns: {ns_1871}"

    us_1871_c = enc.session_close_avail_ts_ns("US", "1871-01-02")
    assert us_1871_c < ns_1926, "1871 US session close must precede 1926 without wraparound"

    # Exact Mode A / Mode B seam across all 3 markets
    for mkt, d_a, d_b in (
        ("US", "2023-12-29", "2024-01-02"),
        ("CN", "2023-12-29", "2024-01-02"),
        ("CRYPTO", "2023-12-31", "2024-01-01"),
    ):
        assert enc.session_close_avail_ts_ns(mkt, d_a) < SEAL_CUTOFF_TS_NS, f"{mkt} {d_a} leaked B"
        assert enc.session_close_avail_ts_ns(mkt, d_b) >= SEAL_CUTOFF_TS_NS, f"{mkt} {d_b} leaked A"

    # Leap day 2024-02-29 and bad inputs
    assert enc.iso_date_to_epoch_day("2024-02-29") == enc.iso_date_to_epoch_day("2024-02-28") + 1, (
        "leap day 2024-02-29 arithmetic error"
    )
    with pytest.raises(ValueError, match=r"Expected ISO date YYYY-MM-DD"):
        enc.iso_date_to_epoch_day("2024")
    with pytest.raises(ValueError, match=r"Unsupported market for session close clock"):
        enc.session_close_avail_ts_ns("JP", "2024-01-02")
    with pytest.raises(ValueError, match=r"Unsupported FRED cadence"):
        enc.compute_fred_series_avail_clock(dt.date(2024, 1, 2), "weekly_unknown")


# ---------------------------------------------------------------------------
# 4. OHLCV Structural Repair, Idempotency, Causality & Bit-Exact Reversibility
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=20)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    use_f32=st.booleans(),
)
def test_parquet_ohlcv_repair_invariants_idempotent_and_reversible(
    seed: int, use_f32: bool
) -> None:
    """Inject H<L, stub opens, <=0, partial-NaN, ±Inf & neg vol -> verify repair + inverse."""
    rng = np.random.default_rng(seed)
    n = 24
    dtype = np.float32 if use_f32 else np.float64
    pa_t = pa.float32() if use_f32 else pa.float64()
    o = rng.uniform(10.0, 20.0, size=n).astype(dtype)
    c = rng.uniform(10.0, 20.0, size=n).astype(dtype)
    h = (np.maximum(o, c) + rng.uniform(0.1, 1.5, size=n)).astype(dtype)
    lo = (np.minimum(o, c) - rng.uniform(0.1, 1.5, size=n)).astype(dtype)
    v = rng.uniform(100.0, 5000.0, size=n).astype(dtype)

    # Inject every structural anomaly class
    h[2], lo[2] = lo[2], h[2]  # H < L swap
    o[4] = dtype(99_999.0)  # extreme corrupt stub open (must clamp, NOT stretch H!)
    h4_orig = float(h[4])
    lo[6] = dtype(0.0)  # zero low glitch
    o[8] = dtype(np.nan)  # partial-NaN open
    h[10] = dtype(np.inf)  # +Inf high
    v[12] = dtype(-500.0)  # negative volume
    v[14] = dtype(np.inf)  # +Inf volume
    c[16] = dtype(-3.0)  # negative close glitch
    # Real positive bankruptcy distress bar (must preserve close > 0!)
    o[18], h[18], lo[18], c[18] = dtype(0.08), dtype(0.09), dtype(0.05), dtype(0.05)

    dates = [(dt.date(2024, 1, 2) + dt.timedelta(days=i)).isoformat() for i in range(n)]
    tbl = pa.table(
        {
            "ticker": pa.array(["TEST"] * n, type=pa.large_string()),
            "session_date": pa.array(dates, type=pa.large_string()),
            "open": pa.array(o, type=pa_t),
            "high": pa.array(h, type=pa_t),
            "low": pa.array(lo, type=pa_t),
            "close": pa.array(c, type=pa_t),
            "volume": pa.array(v, type=pa_t),
        }
    )
    lbl = "sandbox/test_ohlcv.parquet"
    rep, led, st_rep = enc.repair_ohlcv_parquet_table_causal(
        tbl, source_label=lbl, sym_col="ticker", ts_col="session_date"
    )
    assert st_rep["cells_modified"] == led.num_rows and led.num_rows > 0, (
        "ledger row count must equal cells_modified > 0"
    )
    # Anti-fake-wick open clamp proof: row 4 high MUST NOT have stretched to 99,999!
    assert float(rep["high"][4].as_py()) == h4_orig, (
        "corrupt stub open stretched high into fake wick"
    )
    # Real distress bar preserved byte-exact
    assert float(rep["close"][18].as_py()) == float(dtype(0.05)), "bankruptcy close was altered"
    # All post-repair invariants strictly 0
    for k, val in st_rep["after"].items():
        if k != "rows":
            assert val == 0, f"post-repair invariant {k}={val} != 0"

    # Idempotency: second repair modifies 0 cells
    rep2, led2, st2 = enc.repair_ohlcv_parquet_table_causal(
        rep, source_label=lbl, sym_col="ticker", ts_col="session_date"
    )
    assert st2["cells_modified"] == 0 and led2.num_rows == 0, "repair must be idempotent"
    assert rep2.schema.equals(rep.schema), "second repair changed schema"
    u_view = np.uint32 if use_f32 else np.uint64
    for col in ("open", "high", "low", "close", "volume"):
        b1 = rep[col].to_numpy(zero_copy_only=False).view(u_view)
        b2 = rep2[col].to_numpy(zero_copy_only=False).view(u_view)
        assert np.array_equal(b1, b2), f"second repair altered bits on {col}"
    assert rep2["ticker"].to_pylist() == rep["ticker"].to_pylist(), "ticker column drifted"
    assert rep2["session_date"].to_pylist() == rep["session_date"].to_pylist(), (
        "date column drifted"
    )

    # Bit-exact reversibility via IEEE-754 bit patterns
    restored = enc.apply_inverse_parquet_ledger(rep, led, source_label=lbl)
    for col in ("open", "high", "low", "close", "volume"):
        b_orig = tbl[col].to_numpy(zero_copy_only=False).view(u_view)
        b_rest = restored[col].to_numpy(zero_copy_only=False).view(u_view)
        assert np.array_equal(b_orig, b_rest), f"inverse ledger failed bit-exact restore on {col}"

    # Causality check: corrupting row 22 cannot alter repaired rows 0..20
    c_mut = c.copy()
    c_mut[22] = dtype(-999.0)
    tbl_mut = tbl.set_column(
        tbl.schema.get_field_index("close"), "close", pa.array(c_mut, type=pa_t)
    )
    rep_mut, _, _ = enc.repair_ohlcv_parquet_table_causal(
        tbl_mut, source_label=lbl, sym_col="ticker", ts_col="session_date"
    )
    for col in ("open", "high", "low", "close", "volume"):
        _assert_bit_equal_prefix(
            rep[col].to_numpy(zero_copy_only=False),
            rep_mut[col].to_numpy(zero_copy_only=False),
            21,
            f"repair_causality.{col}",
        )


def test_repair_missing_ohlc_column_raises() -> None:
    t = pa.table({"open": [1.0], "close": [1.0]})
    with pytest.raises(ValueError, match=r"missing OHLC column 'high'"):
        enc.repair_ohlcv_parquet_table_causal(t, source_label="bad.parquet")


# ---------------------------------------------------------------------------
# 5. Safety Guards, Hardlinks, FRED Mode B Parser, Anti-Noise Gate & Tamper Kill
# ---------------------------------------------------------------------------


def test_safety_guards_and_atomic_hardlink(tmp_path: Path) -> None:
    raw = tmp_path / "dataset_v14_complete"
    sealed = tmp_path / "dataset_v15_purified_sealed"
    raw.mkdir()
    sealed.mkdir()
    src_file = raw / "clean.bin"
    src_file.write_bytes(b"real-market-bytes-v15")
    os.chmod(src_file, 0o640)
    orig_mode = stat.S_IMODE(src_file.lstat().st_mode)
    forbidden = (raw,)

    # Refuse writing inside raw source
    with pytest.raises(PermissionError, match=r"SAFETY VIOLATION.*read-only source root"):
        enc.assert_allowed_sealed_write(raw / "evil.bin", sealed, forbidden)
    # Refuse escaping sealed root
    with pytest.raises(PermissionError, match=r"SAFETY VIOLATION.*escapes sealed root"):
        enc.assert_allowed_sealed_write(tmp_path / "outside.bin", sealed, forbidden)
    # Refuse mutating pre-existing protected sealed files
    for prot in (
        "README_SEAL.json",
        "manifests/manifest_modeA_pre2024_sha256.json",
        "manifests/manifest_modeB_2024plus_sha256.json",
        "ledger/cell_repair_ledger.parquet",
        "dataset_v14_complete/panels/US/close_adj.npy",
        "v15_clean_data_layer/modeB_2024plus/macro_fred/moodys_baa_aaa_spread_pct.parquet",
    ):
        with pytest.raises(
            PermissionError, match=r"SAFETY VIOLATION.*protected pre-existing sealed"
        ):
            enc.assert_allowed_sealed_write(sealed / prot, sealed, forbidden)

    # Refuse symlinked parent directory escaping into raw source
    esc_dir = sealed / "century_purified"
    os.symlink(raw, esc_dir)
    with pytest.raises(
        PermissionError, match=r"SAFETY VIOLATION.*(read-only source root|escapes sealed root)"
    ):
        enc.assert_allowed_sealed_write(esc_dir / "x.bin", sealed, forbidden)
    esc_dir.unlink()

    # Valid atomic hardlink preserves inode AND source mode, and is idempotent!
    dst = sealed / "century_purified/US/clean.bin"
    assert enc.atomic_hardlink(dst, src_file, sealed, forbidden) is True, (
        "first link must return True"
    )
    assert enc.atomic_hardlink(dst, src_file, sealed, forbidden) is False, "repeat link is no-op"
    assert not dst.is_symlink(), "hardlink must never be a symlink"
    assert dst.lstat().st_ino == src_file.lstat().st_ino, "hardlink must share source inode"
    assert stat.S_IMODE(src_file.lstat().st_mode) == orig_mode, "hardlink must not mutate src mode"

    # Refuse hardlinking a symlink or directory
    sym_src = tmp_path / "sym.bin"
    os.symlink(src_file, sym_src)
    with pytest.raises(ValueError, match=r"Refusing to hardlink symlink source"):
        enc.atomic_hardlink(sealed / "century_purified/s.bin", sym_src, sealed, forbidden)
    with pytest.raises(ValueError, match=r"Refusing to hardlink non-regular file"):
        enc.atomic_hardlink(sealed / "century_purified/d.bin", raw, sealed, forbidden)


def test_parse_fred_csv_mode_b_strict_firewall_and_moodys_spread() -> None:
    """Mode A rows drop unconditionally; 2023-12-29 daily & 2023-11-01 monthly enter Mode B."""
    csv_dbaa = (
        b"observation_date,DBAA\n"
        b"2023-12-28,5.46\n"  # avail 2023-12-29 -> Mode A (MUST DROP!)
        b"2023-12-29,5.50\n"  # avail 2024-01-02 -> Mode B (MUST KEEP!)
        b"2024-01-01,.\n"  # holiday dot -> drop
        b"2024-01-02,5.57\n"
        b"2024-01-02,9.99\n"  # duplicate date -> ignored deterministically
    )
    csv_daaa = b"observation_date,DAAA\n2023-12-28,4.61\n2023-12-29,4.65\n2024-01-02,4.72\n"
    tb = enc.parse_fred_csv_mode_b(
        csv_dbaa, series_id="DBAA", cadence="daily_t1", retrieved_at_ts_ns=123
    )
    ta = enc.parse_fred_csv_mode_b(
        csv_daaa, series_id="DAAA", cadence="daily_t1", retrieved_at_ts_ns=123
    )
    assert tb["obs_date"].to_pylist() == ["2023-12-29", "2024-01-02"], (
        f"unexpected DBAA Mode B dates: {tb['obs_date'].to_pylist()}"
    )
    assert tb["avail_date"].to_pylist()[0] == "2024-01-02", "2023-12-29 must shift to 2024-01-02"
    assert float(tb["value"][1].as_py()) == 5.57, "duplicate obs_date must keep first observation"
    assert bool(np.all(tb["avail_ts_ns"].to_numpy() >= SEAL_CUTOFF_TS_NS)), "Mode B firewall failed"

    spr = enc.derive_moodys_spread_mode_b(tb, ta)
    assert spr.num_rows == 2, f"expected 2 Moody's spread rows, got {spr.num_rows}"
    assert math.isclose(float(spr["value"][0].as_py()), 5.50 - 4.65, abs_tol=1e-15), (
        "spread FP64 mismatch"
    )

    # Monthly 30d lag exact seam: 2023-10-01 -> 2023-12-01 (DROP), 2023-11-01 -> 2024-01-02 (KEEP)
    csv_mo = b"observation_date,UNRATE\n2023-10-01,3.8\n2023-11-01,3.7\n2024-01-01,3.7\n"
    tm = enc.parse_fred_csv_mode_b(
        csv_mo, series_id="UNRATE", cadence="monthly_30d", retrieved_at_ts_ns=123
    )
    assert tm["obs_date"].to_pylist() == ["2023-11-01", "2024-01-01"], (
        f"monthly Mode B seam failed: {tm['obs_date'].to_pylist()}"
    )
    with pytest.raises(ValueError, match=r"Malformed FRED CSV header"):
        enc.parse_fred_csv_mode_b(
            b"onlyonecol\n", series_id="X", cadence="daily_t1", retrieved_at_ts_ns=1
        )


def test_anti_noise_gate_mode_a_only_and_collinearity_prune() -> None:
    """Gate prunes |corr|>0.999 and constants strictly on Mode A; Mode B changes nothing."""
    rng = np.random.default_rng(42)
    na, nb = 80, 20
    av_a = np.arange(na, dtype=np.int64) * NS_PER_DAY
    av_b = SEAL_CUTOFF_TS_NS + np.arange(nb, dtype=np.int64) * NS_PER_DAY
    x_a = rng.normal(0.0, 1.0, size=na)
    x_b1 = rng.normal(0.0, 1.0, size=nb)
    x_b2 = rng.normal(50.0, 20.0, size=nb)
    cols = ["f_base", "f_dup", "f_indep", "f_const", "f_modeb_only"]
    pres = pa.array([1] * na, type=pa.int8())
    pres_b = pa.array([1] * nb, type=pa.int8())

    ta = pa.table(
        {
            "avail_ts_ns": pa.array(av_a, type=pa.int64()),
            "p": pres,
            "f_base": pa.array(x_a, type=pa.float64()),
            "f_dup": pa.array(3.0 * x_a + 1.0, type=pa.float64()),  # corr == 1.0 -> drop!
            "f_indep": pa.array(rng.normal(0.0, 1.0, size=na), type=pa.float64()),
            "f_const": pa.array(np.full(na, 7.0), type=pa.float64()),  # zero var -> drop!
            "f_modeb_only": pa.array(np.full(na, np.nan), type=pa.float64()),  # preserved!
        }
    )
    tb1 = pa.table(
        {
            "avail_ts_ns": pa.array(av_b, type=pa.int64()),
            "p": pres_b,
            "f_base": pa.array(x_b1, type=pa.float64()),
            "f_dup": pa.array(
                rng.normal(0.0, 1.0, size=nb), type=pa.float64()
            ),  # uncorrelated in B!
            "f_indep": pa.array(x_b1, type=pa.float64()),  # identical to f_base in B!
            "f_const": pa.array(x_b1, type=pa.float64()),
            "f_modeb_only": pa.array(x_b1, type=pa.float64()),
        }
    )
    tb2 = tb1.set_column(
        tb1.schema.get_field_index("f_indep"), "f_indep", pa.array(x_b2, type=pa.float64())
    )
    pmap = {c: "p" for c in cols}

    oa1, ob1, r1 = enc.run_mode_a_anti_noise_gate(
        ta,
        tb1,
        feature_cols=cols,
        presence_map=pmap,
        table_name="test",
        preserve_mode_b_only=frozenset({"f_modeb_only"}),
    )
    oa2, ob2, r2 = enc.run_mode_a_anti_noise_gate(
        ta,
        tb2,
        feature_cols=cols,
        presence_map=pmap,
        table_name="test",
        preserve_mode_b_only=frozenset({"f_modeb_only"}),
    )
    assert oa1.schema.names == ob1.schema.names == oa2.schema.names == ob2.schema.names, (
        "Mode A & B pruned schemas must match identically"
    )
    assert set(oa1.schema.names) == {"avail_ts_ns", "p", "f_base", "f_indep", "f_modeb_only"}, (
        f"unexpected kept schema: {oa1.schema.names}"
    )
    assert r1["kept_diagnostics"] == r2["kept_diagnostics"], (
        "Mode B leaked into Mode A diagnostics!"
    )

    # Reject Mode B timestamp inside Mode A table
    ta_leak = ta.set_column(
        0, "avail_ts_ns", pa.array(np.full(na, SEAL_CUTOFF_TS_NS, dtype=np.int64), type=pa.int64())
    )
    with pytest.raises(RuntimeError, match=r"Mode A gate received Mode B timestamp"):
        enc.run_mode_a_anti_noise_gate(
            ta_leak, tb1, feature_cols=cols, presence_map=pmap, table_name="t"
        )

    # Reject ±Inf in Mode A and Mode B
    bad_x = x_a.copy()
    bad_x[0] = np.inf
    ta_inf = ta.set_column(
        ta.schema.get_field_index("f_base"), "f_base", pa.array(bad_x, type=pa.float64())
    )
    with pytest.raises(RuntimeError, match=r"Anti-noise gate FAIL.*±Inf in Mode A"):
        enc.run_mode_a_anti_noise_gate(
            ta_inf, tb1, feature_cols=cols, presence_map=pmap, table_name="t"
        )


def test_verify_unified_manifest_kills_tamper_symlink_and_mode_leaks(tmp_path: Path) -> None:
    """Sandbox mutations (1-byte flip, symlink, parquet/day_int Mode leaks) must fail closed."""
    sroot = tmp_path / "sealed"
    (sroot / "manifests").mkdir(parents=True)
    pq_a = sroot / "a.parquet"
    pq.write_table(pa.table({"avail_ts_ns": pa.array([0], type=pa.int64())}), pq_a)
    di_a = sroot / "day_int.npy"
    np.save(di_a, np.array([MODE_A_MAX_EPOCH_DAY], dtype=np.int64))

    def _write_man(pqa_path: Path, dia_path: Path, dm_pq: str = "MODE_A_PRE2024") -> Path:
        entries = [
            {
                "rel_path": "a.parquet",
                "data_mode": dm_pq,
                "layer": "test",
                "size_bytes": pqa_path.lstat().st_size,
                "inode": pqa_path.lstat().st_ino,
                "sha256": sha256_file(pqa_path),
                "tags": [],
            },
            {
                "rel_path": "day_int.npy",
                "data_mode": "MODE_A_PRE2024",
                "layer": "test",
                "size_bytes": dia_path.lstat().st_size,
                "inode": dia_path.lstat().st_ino,
                "sha256": sha256_file(dia_path),
                "tags": [],
            },
        ]
        mp = sroot / "manifests/m.json"
        mp.write_text(json.dumps({"dataset_id": "T", "n_entries": 2, "entries": entries}))
        return mp

    mp = _write_man(pq_a, di_a)
    assert enc.verify_unified_manifest(sroot, mp)["ok"] is True, (
        "clean sandbox manifest should pass"
    )

    # 1. Tamper 1 byte in day_int.npy
    raw_b = bytearray(di_a.read_bytes())
    raw_b[-1] ^= 0x01
    di_a.write_bytes(bytes(raw_b))
    v_tamper = enc.verify_unified_manifest(sroot, mp)
    assert v_tamper["ok"] is False and v_tamper["mismatches"], "1-byte tamper was not caught!"

    # 2. Epoch day leak (> MODE_A_MAX_EPOCH_DAY) with matching sha256
    np.save(di_a, np.array([MODE_A_MAX_EPOCH_DAY + 1], dtype=np.int64))
    mp = _write_man(pq_a, di_a)
    v_dileak = enc.verify_unified_manifest(sroot, mp)
    assert v_dileak["ok"] is False and v_dileak["mode_leaks"], "day_int.npy Mode A leak not caught!"
    np.save(di_a, np.array([MODE_A_MAX_EPOCH_DAY], dtype=np.int64))

    # 3. Parquet avail_ts_ns Mode A->B leak with matching sha256
    pq.write_table(pa.table({"avail_ts_ns": pa.array([SEAL_CUTOFF_TS_NS], type=pa.int64())}), pq_a)
    mp = _write_man(pq_a, di_a, dm_pq="MODE_A_PRE2024")
    v_pqleak = enc.verify_unified_manifest(sroot, mp)
    assert v_pqleak["ok"] is False and v_pqleak["mode_leaks"], "parquet Mode A leak not caught!"
    pq.write_table(pa.table({"avail_ts_ns": pa.array([0], type=pa.int64())}), pq_a)
    mp = _write_man(pq_a, di_a)

    # 4. Stray symlink anywhere inside sealed root
    stray = sroot / "stray_link"
    os.symlink(pq_a, stray)
    v_sym = enc.verify_unified_manifest(sroot, mp)
    assert v_sym["ok"] is False and "stray_link" in v_sym["tree_symlinks"], "symlink not caught!"
    stray.unlink()


# ---------------------------------------------------------------------------
# 6. Live Sealed Dataset & Unified Dual-Manifest Verification (Read-Only)
# ---------------------------------------------------------------------------


def test_live_both_unified_manifests_and_original_manifests_ok() -> None:
    """Verify BOTH top-level unified manifests + original Mode A (302) / B (41) + 0 symlinks."""
    sroot = DEFAULT_OUTPUT_DIR
    assert sroot.is_dir(), f"sealed dataset root missing: {sroot}"
    assert enc.list_symlinks(sroot) == [], (
        f"symlinks found in sealed root: {enc.list_symlinks(sroot)}"
    )

    p_ds1 = sroot / "manifests/V15_DATASET_1_CENTURY_1926_HOY_manifest_sha256.json"
    p_ds2 = sroot / "manifests/V15_DATASET_2_MODERN_2000_HOY_manifest_sha256.json"
    assert p_ds1.is_file() and p_ds2.is_file(), "unified top-level manifests missing"

    v1 = enc.verify_unified_manifest(sroot, p_ds1, check_mode_timestamps=True)
    v2 = enc.verify_unified_manifest(sroot, p_ds2, check_mode_timestamps=True)
    assert v1["ok"] is True, f"Dataset 1 manifest failed: {v1}"
    assert v2["ok"] is True, f"Dataset 2 manifest failed: {v2}"
    assert v1["entries_checked"] > v2["entries_checked"], (
        "Century dataset 1 must contain strictly more entries than modern dataset 2"
    )

    # Original certified v15_materialize_purified_dataset.py manifests STILL 100% ok!
    va = verify_sealed_manifest(
        sroot,
        sroot / "manifests/manifest_modeA_pre2024_sha256.json",
        expected_mode=DataMode.MODE_A_PRE2024,
    )
    vb = verify_sealed_manifest(
        sroot,
        sroot / "manifests/manifest_modeB_2024plus_sha256.json",
        expected_mode=DataMode.MODE_B_LIVE_T0,
    )
    assert va["ok"] is True and va["entries_checked"] == 302, f"orig Mode A failed: {va}"
    assert vb["ok"] is True and vb["entries_checked"] == 41, f"orig Mode B failed: {vb}"

    # Verify finrpt_cn.parquet explicitly quarantined in BOTH manifests
    for mp in (p_ds1, p_ds2):
        doc = json.loads(mp.read_text(encoding="utf-8"))
        hits = [e for e in doc["entries"] if e["rel_path"].endswith("finrpt_cn.parquet")]
        assert len(hits) == 1, f"expected 1 finrpt_cn entry in {mp.name}, got {len(hits)}"
        assert "QUARANTINE_EMPTY_TEXT_ARTIFACT" in hits[0]["tags"], (
            f"finrpt_cn missing QUARANTINE_EMPTY_TEXT_ARTIFACT tag in {mp.name}"
        )


def test_live_encyclopedia_overlays_schema_firewall_fm8_and_vr5() -> None:
    """Verify every live Mode A/B overlay pair: identical schema, 0 ±Inf, EraTag, FM-8, VR(5)."""
    sroot = DEFAULT_OUTPUT_DIR
    ov_a = sroot / "encyclopedia_overlays/modeA_pre2024"
    ov_b = sroot / "encyclopedia_overlays/modeB_2024plus"

    pairs = (
        "macro_curve_credit_cycle_encyclopedia.parquet",
        "fm8_market_breadth_physics_encyclopedia_US.parquet",
        "fm8_market_breadth_physics_encyclopedia_CN.parquet",
        "fm8_market_breadth_physics_encyclopedia_CRYPTO.parquet",
        "finra_shortflow_market_encyclopedia.parquet",
    )
    for fn in pairs:
        ta = pq.read_table(ov_a / fn)
        tb = pq.read_table(ov_b / fn)
        assert ta.schema.equals(tb.schema), f"{fn}: Mode A/B schema mismatch"
        assert ta.num_rows > 0 and tb.num_rows > 0, (
            f"{fn}: empty Mode A ({ta.num_rows}) or B ({tb.num_rows})"
        )
        ava = ta["avail_ts_ns"].to_numpy(zero_copy_only=False)
        avb = tb["avail_ts_ns"].to_numpy(zero_copy_only=False)
        assert int(ava.max()) < SEAL_CUTOFF_TS_NS, f"{fn}: Mode A avail_ts_ns leaked Mode B"
        assert int(avb.min()) >= SEAL_CUTOFF_TS_NS, f"{fn}: Mode B avail_ts_ns leaked Mode A"
        assert bool(np.all(np.diff(ava) >= 0)), f"{fn}: Mode A avail_ts_ns not monotonic"
        assert bool(np.all(np.diff(avb) >= 0)), f"{fn}: Mode B avail_ts_ns not monotonic"
        for lbl, tbl in (("modeA", ta), ("modeB", tb)):
            for fld in tbl.schema:
                if pa.types.is_floating(fld.type):
                    arr = tbl[fld.name].to_numpy(zero_copy_only=False)
                    assert not bool(np.any(np.isinf(arr))), f"{fn} {lbl}.{fld.name} has ±Inf"
                elif fld.name.endswith("_i8") or fld.name.startswith("pres_"):
                    vals = set(np.unique(tbl[fld.name].to_numpy(zero_copy_only=False)).tolist())
                    assert vals.issubset({-1, 0, 1}), f"{fn} {lbl}.{fld.name} bad EraTag {vals}"

    # Verify FM-8 partition IDs & US-only VIX VRP isolation
    for mkt, exp_pid, has_vrp in (("US", 17, True), ("CN", 35, False), ("CRYPTO", 52, False)):
        ta = pq.read_table(ov_a / f"fm8_market_breadth_physics_encyclopedia_{mkt}.parquet")
        assert set(ta["fm8_partition_id"].to_pylist()) == {exp_pid}, f"{mkt} wrong fm8_partition_id"
        assert ("vix_vrp_daily" in ta.schema.names) is has_vrp, (
            f"{mkt} vix_vrp_daily FM-8 violation"
        )
        for phys_col in (
            "cs_var_share_entropy_norm",
            "absorption_ratio_k1_63d",
            "bvc_dvol_imb_agg",
            "lead_lag_xautocorr_63d",
            "downside_cojump_ratio",
        ):
            assert phys_col in ta.schema.names, f"{mkt} missing #2512 physics col {phys_col}"

    # Verify anti-noise gate JSON + FSI_causal strictly less smoothed than quarantined Kalman NFCI!
    gate = json.loads((ov_a / "anti_noise_redundancy_gate_modeA.json").read_text(encoding="utf-8"))
    vr = gate["tables"]["macro_curve_credit_cycle"]["fsi_causal_vs_nfci_vr5_modeA"]
    assert vr["fsi_causal_daily_vr5"] < 2.0, f"FSI_causal daily VR(5) too high: {vr}"
    assert vr["fsi_causal_weekly_5d_vr5"] < vr["quarantined_nfci_weekly_vr5"], (
        f"FSI_causal weekly VR(5) not below Kalman NFCI: {vr}"
    )

    # Verify live Mode B Moody's spread populated AND original 0-row placeholder untouched!
    orig_mb = pq.read_table(
        sroot / "v15_clean_data_layer/modeB_2024plus/macro_fred/moodys_baa_aaa_spread_pct.parquet"
    )
    assert orig_mb.num_rows == 0, "original Mode B 0-row placeholder must stay untouched"
    fred_audit = json.loads(
        (ov_b / "fred_harvest/fred_harvest_audit.json").read_text(encoding="utf-8")
    )
    if fred_audit["moodys_baa_aaa_modeB"]["status"] == "POPULATED_LIVE_MODE_B":
        live_mb = pq.read_table(ov_b / "fred_harvest/moodys_baa_aaa_spread_pct_modeB.parquet")
        assert live_mb.num_rows > 500, (
            f"expected >500 live Mode B Moody's rows, got {live_mb.num_rows}"
        )
        diff = np.max(
            np.abs(
                live_mb["value"].to_numpy()
                - (live_mb["dbaa_pct"].to_numpy() - live_mb["daaa_pct"].to_numpy())
            )
        )
        assert diff == 0.0, f"Moody's Mode B spread not exact FP64 DBAA-DAAA: max_diff={diff}"
        assert int(live_mb["avail_ts_ns"].to_numpy().min()) >= SEAL_CUTOFF_TS_NS, (
            "Moody's Mode B spread leaked Mode A timestamp"
        )

    # Verify reversible encyclopedia ledger schema matches CELL_LEDGER_SCHEMA
    eled = pq.read_table(sroot / "ledger/encyclopedia_repair_ledger.parquet")
    assert eled.schema.equals(enc.CELL_LEDGER_SCHEMA), "encyclopedia ledger schema mismatch"


# ---------------------------------------------------------------------------
# 7. Exact Closed-Form #2512 Physics Identities & Extra Branch Coverage
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=20)
@given(
    k=st.integers(min_value=4, max_value=12),
    scale=st.floats(min_value=1e-4, max_value=1e4, allow_nan=False, allow_infinity=False),
)
def test_eigen_absorption_exact_rank1_and_isotropic_bounds(k: int, scale: float) -> None:
    """Rank-1 market gives AR_k1==1, entropy==0; orthogonal equal-var gives AR_k1==1/K, ent==1."""
    t = 64
    base = np.sin(np.linspace(0.0, 6.0 * math.pi, t)) * scale
    rank1 = np.repeat(base[:, None], k, axis=1)
    ar1, ark, ern, ent = enc.compute_eigen_absorption_metrics(rank1, min_obs=25, min_buckets=4)
    assert math.isclose(ar1, 1.0, abs_tol=1e-10), f"rank-1 AR_k1 expected 1.0, got {ar1}"
    assert math.isclose(ark, 1.0, abs_tol=1e-10), f"rank-1 AR_k3 expected 1.0, got {ark}"
    assert math.isclose(ern, 1.0 / k, abs_tol=1e-10), f"rank-1 eff_rank_norm mismatch: {ern}"
    assert math.isclose(ent, 0.0, abs_tol=1e-10), f"rank-1 entropy expected 0.0, got {ent}"

    # Build exact centered orthonormal columns (cov == I_k * scale^2) via QR decomposition
    rng = np.random.default_rng(k + 500)
    raw = rng.normal(size=(t, k))
    raw -= raw.mean(axis=0, keepdims=True)
    q_mat, _ = np.linalg.qr(raw)
    iso = q_mat * scale
    ar1_i, ark_i, ern_i, ent_i = enc.compute_eigen_absorption_metrics(
        iso, min_obs=25, min_buckets=4
    )
    assert math.isclose(ar1_i, 1.0 / k, abs_tol=1e-9), (
        f"isotropic AR_k1 expected 1/{k}, got {ar1_i}"
    )
    assert math.isclose(ark_i, min(3, k) / k, abs_tol=1e-9), f"isotropic AR_k3 mismatch: {ark_i}"
    assert math.isclose(ern_i, 1.0, abs_tol=1e-9), (
        f"isotropic eff_rank_norm expected 1, got {ern_i}"
    )
    assert math.isclose(ent_i, 1.0, abs_tol=1e-9), f"isotropic entropy expected 1, got {ent_i}"

    # Too few rows returns all NaN gracefully
    nan_res = enc.compute_eigen_absorption_metrics(iso[:5], min_obs=25, min_buckets=4)
    assert all(math.isnan(v) for v in nan_res), "short window must return NaN tuple"


@settings(derandomize=True, database=None, max_examples=25)
@given(
    p_scale=st.floats(min_value=1e-3, max_value=1e4, allow_nan=False, allow_infinity=False),
    v_scale=st.floats(min_value=1e-3, max_value=1e5, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=5_000),
)
def test_bvc_bar_imbalance_scale_invariance_and_extremes(
    p_scale: float, v_scale: float, seed: int
) -> None:
    """BVC is invariant to positive price/volume rescaling and hits exact ±1 at bar extremes."""
    rng = np.random.default_rng(seed)
    n = 12
    lo = rng.uniform(5.0, 20.0, size=n)
    hi = lo + rng.uniform(0.5, 5.0, size=n)
    cl = lo + rng.uniform(0.0, 1.0, size=n) * (hi - lo)
    vol = rng.uniform(10.0, 1000.0, size=n)
    dv = cl * vol

    b1 = enc.compute_bvc_bar_imbalance(cl, hi, lo, cl, dv, vol)
    b2 = enc.compute_bvc_bar_imbalance(
        cl * p_scale,
        hi * p_scale,
        lo * p_scale,
        cl * p_scale,
        dv * p_scale * v_scale,
        vol * v_scale,
    )
    assert math.isclose(b1["bvc_dvol_imb_agg"], b2["bvc_dvol_imb_agg"], abs_tol=1e-11), (
        f"BVC agg not scale-invariant: {b1['bvc_dvol_imb_agg']} vs {b2['bvc_dvol_imb_agg']}"
    )
    assert math.isclose(b1["bvc_imb_median"], b2["bvc_imb_median"], abs_tol=1e-11), (
        "BVC median not scale-invariant"
    )
    b_hi = enc.compute_bvc_bar_imbalance(hi, hi, lo, hi, dv, vol)
    b_lo = enc.compute_bvc_bar_imbalance(lo, hi, lo, lo, dv, vol)
    mid = 0.5 * (hi + lo)
    b_mid = enc.compute_bvc_bar_imbalance(mid, hi, lo, mid, dv, vol)
    assert math.isclose(b_hi["bvc_dvol_imb_agg"], 1.0, abs_tol=1e-12), "close==high must give +1"
    assert math.isclose(b_lo["bvc_dvol_imb_agg"], -1.0, abs_tol=1e-12), "close==low must give -1"
    assert math.isclose(b_mid["bvc_dvol_imb_agg"], 0.0, abs_tol=1e-12), "close==mid must give 0"


def test_lead_lag_planted_diffusion_and_exact_cojump_ratio() -> None:
    """Planted r_follower[t] == r_leader[t-1] produces +1 cross-autocorr; exact 50% co-jump test."""
    rng = np.random.default_rng(2026)
    t_len, n_assets = 90, 20
    # First 2 assets are mega-cap leaders (1000x dollar volume); assets 2..19 are followers
    r_lead = rng.normal(0.0, 0.015, size=t_len)
    rets = np.zeros((t_len, n_assets), dtype=np.float64)
    rets[:, :2] = r_lead[:, None]
    rets[1:, 2:] = r_lead[:-1, None]  # exact 1-day lag propagation!
    # Plant simultaneous -5 sigma crash with 4x volume on exactly 10 / 20 assets at day 80
    rets[80, :10] = -0.15
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    vol = np.full((t_len, n_assets), 1_000.0, dtype=np.float64)
    vol[:, :2] = 1_000_000.0
    vol[80, :10] *= 4.0
    dvol = close * vol
    dates = [(dt.date(2023, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(t_len)]

    res = enc.compute_panel_breadth_physics_core(
        session_dates=dates,
        open_m=close,
        high_m=close,
        low_m=close,
        close_m=close,
        vol_m=vol,
        dvol_m=dvol,
        traded_m=None,
        quarantine_m=None,
        ann_days=252,
        market="US",
    )
    xc_79 = float(res["lead_lag_xautocorr_63d"][79])
    asym_79 = float(res["lead_lag_asym_63d"][79])
    assert xc_79 > 0.99, (
        f"planted 1-day leader->follower cross-autocorr expected >0.99, got {xc_79}"
    )
    assert asym_79 > 0.5, f"planted Lo-MacKinlay asymmetry expected >0.5, got {asym_79}"
    assert math.isclose(float(res["downside_cojump_ratio"][80]), 0.5, abs_tol=1e-12), (
        f"expected exact 0.50 downside_cojump_ratio, got {res['downside_cojump_ratio'][80]}"
    )


def test_sahm_rule_known_trigger_and_synthetic_century_repair(tmp_path: Path) -> None:
    """Exact Sahm 2019 0.50pp trigger + synthetic century store +Inf/neg-vol repair & ledger."""
    # 15 months steady at 4.0%, then jumps to 4.6% (3m avg = 4.2 -> 0.2), 4.9% (4.5 -> 0.5 TRIGGER!)
    u = np.array([4.0] * 15 + [4.6, 4.9, 5.2], dtype=np.float64)
    sahm, raw_g, flg = enc.compute_sahm_rule_monthly(u)
    assert math.isclose(float(sahm[14]), 0.0, abs_tol=1e-12), "steady UNRATE Sahm must be 0.0"
    assert float(flg[15]) == 0.0, "0.2pp 3m-avg rise must NOT trigger Sahm >= 0.50"
    assert math.isclose(float(sahm[16]), 0.5, abs_tol=1e-12) and float(flg[16]) == 1.0, (
        f"exact 0.50pp rise must trigger Sahm rule: sahm={sahm[16]}, flg={flg[16]}"
    )
    assert math.isclose(float(raw_g[15]), 0.6, abs_tol=1e-12), "raw unrate_minus_min12m mismatch"

    # Synthetic century store with 1 corrupted chunk (realized_vol<=0, vol_raw<0, +Inf) + 1 clean
    raw_root = tmp_path / "raw_src"
    s_cent = raw_root / "century"
    c0 = s_cent / "chunk_00000"
    c0.mkdir(parents=True)
    np.save(c0 / "day_int.npy", np.array([100, 101], dtype=np.int64))
    np.save(c0 / "asset_ids.npy", np.array([[0], [1], [0], [1]], dtype=np.int64))
    np.save(
        c0 / "realized_vol.npy", np.array([[0.02], [-0.01], [0.03], [np.inf]], dtype=np.float32)
    )
    np.save(c0 / "vol_raw.npy", np.array([[10.0], [-5.0], [20.0], [30.0]], dtype=np.float32))
    np.save(c0 / "prices.npy", np.ones((4, 2), dtype=np.float32))
    man = {
        "schema": "session_store_v13",
        "first_day": 100,
        "last_day": 101,
        "n_rows": 4,
        "n_sessions": 2,
        "chunks": [{"dir": "chunk_00000"}],
        "sessions": [[0, 0, 2, 100], [0, 2, 4, 101]],
    }
    (s_cent / "manifest.json").write_text(json.dumps(man))
    sealed = tmp_path / "sealed"
    sealed.mkdir()
    summary, led = enc.audit_and_purify_century_store(
        s_cent,
        sealed / "century_purified/US",
        market="US",
        sealed_root=sealed,
        forbidden_roots=(raw_root,),
    )
    assert summary["repaired_files"] == 2 and summary["cells_repaired"] == 3, (
        f"unexpected synthetic century repair summary: {summary}"
    )
    assert led.num_rows == 3 and led.schema.equals(enc.CELL_LEDGER_SCHEMA), "bad century ledger"
    # Clean prices.npy was hardlinked (same inode); repaired vol_raw.npy has -5.0 -> 0.0
    dst_p = sealed / "century_purified/US/chunk_00000"
    assert (dst_p / "prices.npy").lstat().st_ino == (c0 / "prices.npy").lstat().st_ino, (
        "clean century file must be hardlinked"
    )
    rep_vr = np.load(dst_p / "vol_raw.npy")
    assert float(rep_vr[1, 0]) == 0.0, "negative vol_raw must clamp to 0.0"
    rep_rv = np.load(dst_p / "realized_vol.npy")
    assert math.isnan(float(rep_rv[1, 0])) and math.isnan(float(rep_rv[3, 0])), (
        "realized_vol <= 0 and +Inf must become NaN"
    )


def test_combine_presence_truth_table_and_mode_b_inf_rejection() -> None:
    """Verify all 9 tri-state EraTag combinations + fail-closed Mode B ±Inf rejection."""
    expected = {
        (-1, -1): -1,
        (-1, 0): -1,
        (-1, 1): -1,
        (0, -1): -1,
        (0, 0): 0,
        (0, 1): 1,
        (1, -1): -1,
        (1, 0): 1,
        (1, 1): 1,
    }
    for (a, b), exp in expected.items():
        got = int(
            enc.combine_presence(np.array([a], dtype=np.int8), np.array([b], dtype=np.int8))[0]
        )
        assert got == exp, f"combine_presence({a}, {b}) = {got}, expected {exp}"

    ta = pa.table(
        {
            "avail_ts_ns": pa.array([0, NS_PER_DAY], type=pa.int64()),
            "p": pa.array([1, 1], type=pa.int8()),
            "f": pa.array([1.0, 2.0], type=pa.float64()),
        }
    )
    tb = pa.table(
        {
            "avail_ts_ns": pa.array(
                [SEAL_CUTOFF_TS_NS, SEAL_CUTOFF_TS_NS + NS_PER_DAY], type=pa.int64()
            ),
            "p": pa.array([1, 1], type=pa.int8()),
            "f": pa.array([1.0, -np.inf], type=pa.float64()),
        }
    )
    with pytest.raises(RuntimeError, match=r"Mode B invariant FAIL.*±Inf"):
        enc.run_mode_a_anti_noise_gate(
            ta, tb, feature_cols=["f"], presence_map={"f": "p"}, table_name="x"
        )


# ---------------------------------------------------------------------------
# Pass-2 Adversarial Regression & Property Tests (#2532 Neon + #2537 Carbon)
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=20, deadline=None)
@given(
    gap_offset=st.integers(min_value=14, max_value=24),
    base_val=st.floats(min_value=80.0, max_value=350.0, allow_nan=False, allow_infinity=False),
)
def test_p0_1_monthly_calendar_reindex_across_gap_and_preserve_nan_obs(
    gap_offset: int,
    base_val: float,
) -> None:
    """Missing monthly obs (like real 2025-10-01 FRED gap) must preserve exact calendar lags."""
    total_months = 42
    all_dates: list[str] = []
    all_av: list[int] = []
    all_vals: list[float] = []
    full_vals = np.empty(total_months, dtype=np.float64)
    for k in range(total_months):
        yr = 2023 + k // 12
        mo = 1 + k % 12
        full_vals[k] = base_val * (1.0 + 0.004 * k + 0.002 * math.sin(0.7 * k))
        if k == gap_offset:
            continue
        all_dates.append(f"{yr:04d}-{mo:02d}-01")
        all_av.append(enc.iso_date_to_utc_midnight_ns(f"{yr:04d}-{mo:02d}-01") + 60 * NS_PER_DAY)
        all_vals.append(float(full_vals[k]))

    ym_idx, dense_av, dense_v, has_obs = enc.reindex_monthly_series_calendar(
        all_dates,
        np.asarray(all_av, dtype=np.int64),
        np.asarray(all_vals, dtype=np.float64),
    )
    assert ym_idx.shape[0] == total_months, (
        f"expected dense length {total_months}, got {len(ym_idx)}"
    )
    assert bool(not has_obs[gap_offset] and math.isnan(float(dense_v[gap_offset]))), (
        "missing calendar month must be explicit NaN with has_obs=False"
    )
    yoy = (np.exp(enc.causal_log_ret(dense_v, 12)) - 1.0) * 100.0
    m3 = (np.exp(enc.causal_log_ret(dense_v, 3) * 4.0) - 1.0) * 100.0
    # One month after gap: base t-12 and t-3 both exist -> exact calendar lags, NOT 13m/4m!
    k_after = gap_offset + 1
    exp_yoy = (full_vals[k_after] / full_vals[k_after - 12] - 1.0) * 100.0
    exp_m3 = ((full_vals[k_after] / full_vals[k_after - 3]) ** 4 - 1.0) * 100.0
    assert abs(float(yoy[k_after]) - exp_yoy) <= 1e-10, (
        f"YoY lag shifted across gap: got {yoy[k_after]} vs {exp_yoy}"
    )
    assert abs(float(m3[k_after]) - exp_m3) <= 1e-9, (
        f"3m ann lag shifted across gap: got {m3[k_after]} vs {exp_m3}"
    )
    # Exactly 3 and 12 months after gap: base month missing -> must be NaN!
    assert math.isnan(float(m3[gap_offset + 3])), "3m lag referencing missing month must be NaN"
    assert math.isnan(float(yoy[gap_offset + 12])), "12m lag referencing missing month must be NaN"

    # preserve_nan_obs=True must NOT forward-fill stale YoY over an active release with NaN base!
    obs_av = dense_av[has_obs]
    obs_yoy = yoy[has_obs]
    grid = np.array(
        [
            int(dense_av[gap_offset + 11]),
            int(dense_av[gap_offset + 12]),
            int(dense_av[gap_offset + 12]) + 5 * NS_PER_DAY,
            int(dense_av[gap_offset + 13]),
        ],
        dtype=np.int64,
    )
    av_vals, av_pres, _ = enc.causal_asof_align(grid, obs_av, obs_yoy, preserve_nan_obs=True)
    assert math.isfinite(float(av_vals[0])) and int(av_pres[0]) == 1, "prior release must be FRESH"
    assert math.isnan(float(av_vals[1])) and int(av_pres[1]) == -1, (
        "release with missing t-12 base must emit NaN + ERA_ABSENT (-1), not stale carry"
    )
    assert math.isnan(float(av_vals[2])) and int(av_pres[2]) == -1, (
        "days following NaN-base release must stay ERA_ABSENT (-1)"
    )
    assert math.isfinite(float(av_vals[3])) and int(av_pres[3]) == 1, (
        "subsequent valid release must recover to FRESH (+1)"
    )


def test_p0_1_sahm_and_unrate_yoy_across_missing_month() -> None:
    """UNRATE sign flip regression (2026-08-03) and Sahm strict consecutive-month rule."""
    # 30 months starting 2024-01, drop 2025-10 (idx=21):
    # 2025-06 (idx=17)=4.1, 2025-05 (idx=16)=4.3, 2026-06 (idx=29)=4.2
    dates: list[str] = []
    av: list[int] = []
    vals: list[float] = []
    for k in range(30):
        yr = 2024 + k // 12
        mo = 1 + k % 12
        if k == 21:  # 2025-10 absent!
            continue
        v = 4.0
        if k == 16:
            v = 4.3
        elif k == 17:
            v = 4.1
        elif k == 29:
            v = 4.2
        dates.append(f"{yr:04d}-{mo:02d}-01")
        av.append(enc.iso_date_to_utc_midnight_ns(f"{yr:04d}-{mo:02d}-01") + 60 * NS_PER_DAY)
        vals.append(v)
    _, _, dv, _ = enc.reindex_monthly_series_calendar(
        dates, np.asarray(av, dtype=np.int64), np.asarray(vals, dtype=np.float64)
    )
    yoy = enc.causal_diff(dv, 12)
    assert abs(float(yoy[29]) - 0.10) <= 1e-12, f"expected +0.10 pp, got {yoy[29]}"
    sahm, raw_gap, flg = enc.compute_sahm_rule_monthly(dv)
    assert (
        math.isnan(float(sahm[22]))
        and math.isnan(float(raw_gap[22]))
        and math.isnan(float(flg[22]))
    ), "Sahm/min12m must be NaN immediately after a missing UNRATE month"


def test_p1_1_verify_unified_manifest_rejects_traversal_bad_dtypes_nulls_and_dates(
    tmp_path: Path,
) -> None:
    """verify_unified_manifest must match #2509 verify_sealed_manifest strictness."""
    sroot = tmp_path / "sealed"
    (sroot / "manifests").mkdir(parents=True)
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("secret", encoding="utf-8")

    def _write_man(rel_path: str, file_for_hash: Path, dm: str = "MODE_A_PRE2024") -> Path:
        st_f = file_for_hash.lstat()
        doc = {
            "dataset_id": "TEST_STRICT",
            "n_entries": 1,
            "entries": [
                {
                    "rel_path": rel_path,
                    "data_mode": dm,
                    "layer": "test",
                    "kind": "verified",
                    "is_symlink": False,
                    "size_bytes": int(st_f.st_size),
                    "inode": int(st_f.st_ino),
                    "sha256": sha256_file(file_for_hash),
                    "tags": [],
                }
            ],
        }
        mp = sroot / "manifests/m.json"
        mp.write_text(json.dumps(doc), encoding="utf-8")
        return mp

    # 1. Path traversal: ../ and absolute path
    for bad_rel in ("../outside_secret.txt", str(outside)):
        v = enc.verify_unified_manifest(sroot, _write_man(bad_rel, outside))
        assert v["ok"] is False, f"path traversal must fail closed: {bad_rel}"

    # 2. Bad Arrow timestamp dtypes (bool, duration[ns]) & Arrow nulls & all-INT64_MIN
    pq_p = sroot / "t.parquet"
    for arr_name, bad_arr in (
        ("bool_avail", pa.array([True], type=pa.bool_())),
        ("dur_avail", pa.array([0], type=pa.duration("ns"))),
        ("null_avail", pa.array([0, None], type=pa.int64())),
        ("min_avail", pa.array([np.iinfo(np.int64).min], type=pa.int64())),
    ):
        pq.write_table(pa.table({"avail_ts_ns": bad_arr}), pq_p)
        v = enc.verify_unified_manifest(sroot, _write_man("t.parquet", pq_p, "MODE_A_PRE2024"))
        assert v["ok"] is False and v["mode_leaks"], f"{arr_name} must fail cleanly (no crash/ok)"

    # 3. Exact 1-ns boundary without float64 ±128 ns truncation
    pq.write_table(
        pa.table({"avail_ts_ns": pa.array([SEAL_CUTOFF_TS_NS - 1], type=pa.int64())}), pq_p
    )
    assert (
        enc.verify_unified_manifest(sroot, _write_man("t.parquet", pq_p, "MODE_A_PRE2024"))["ok"]
        is True
    ), "SEAL_CUTOFF_TS_NS - 1 must pass Mode A without float64 rounding"
    assert (
        enc.verify_unified_manifest(sroot, _write_man("t.parquet", pq_p, "MODE_B_LIVE_T0"))["ok"]
        is False
    ), "SEAL_CUTOFF_TS_NS - 1 must fail Mode B without float64 rounding"

    # 4. obs_ts_ns strict int64 & Mode A cutoff enforcement
    pq.write_table(
        pa.table(
            {
                "avail_ts_ns": pa.array([0], type=pa.int64()),
                "obs_ts_ns": pa.array([SEAL_CUTOFF_TS_NS], type=pa.int64()),
            }
        ),
        pq_p,
    )
    v_obs = enc.verify_unified_manifest(sroot, _write_man("t.parquet", pq_p, "MODE_A_PRE2024"))
    assert v_obs["ok"] is False and v_obs["mode_leaks"], "Mode A obs_ts_ns >= cutoff must fail"

    # 5. day_int.npy bool & uint64 rejection
    di = sroot / "day_int.npy"
    for bad_npy in (np.array([True], dtype=bool), np.array([2**63 + 5], dtype=np.uint64)):
        np.save(di, bad_npy)
        v_di = enc.verify_unified_manifest(sroot, _write_man("day_int.npy", di, "MODE_A_PRE2024"))
        assert v_di["ok"] is False and v_di["mode_leaks"], f"day_int {bad_npy.dtype} must fail"

    # 6. Non-avail_ts_ns Parquets: Mode A date>=2024, Mode B avail_date<2024, NULL dates
    for col, vals, dm in (
        ("date", ["2025-06-01"], "MODE_A_PRE2024"),
        ("date", [None], "MODE_A_PRE2024"),
        ("avail_date", ["2023-12-15"], "MODE_B_LIVE_T0"),
        ("effective_session_date", [None], "MODE_B_LIVE_T0"),
    ):
        pq.write_table(pa.table({col: pa.array(vals, type=pa.large_string())}), pq_p)
        v_dt = enc.verify_unified_manifest(sroot, _write_man("t.parquet", pq_p, dm))
        assert v_dt["ok"] is False and v_dt["mode_leaks"], f"{dm} {col}={vals} must fail closed"


def test_p1_2_causal_asof_align_and_gate_strict_int64_and_mode_b_bound() -> None:
    """Reject uint64 wrap, MaskedArray, bool, timedelta64 in align & Mode A rows in Mode B gate."""
    g = np.array([0, NS_PER_DAY], dtype=np.int64)
    for bad_av, exc_t, pat in (
        (np.array([2**63 + 100], dtype=np.uint64), TypeError, r"signed integer"),
        (np.array([True], dtype=bool), TypeError, r"signed integer"),
        (np.array([0], dtype="timedelta64[ns]"), TypeError, r"signed integer"),
        (np.array([0.0], dtype=np.float64), TypeError, r"signed integer"),
        (
            np.ma.array([0, NS_PER_DAY], mask=[True, False], dtype=np.int64),
            TypeError,
            r"MaskedArray",
        ),
    ):
        v = np.ones(bad_av.shape[0], dtype=np.float64)
        with pytest.raises(exc_t, match=pat):
            enc.causal_asof_align(g, bad_av, v)

    with pytest.raises(TypeError, match=r"MaskedArray"):
        enc.causal_asof_align(
            g,
            np.array([0, NS_PER_DAY], dtype=np.int64),
            np.ma.array([1.0, 2.0], mask=[True, False]),
        )
    with pytest.raises(ValueError, match=r"monotonic non-decreasing"):
        enc.causal_asof_align(
            np.array([NS_PER_DAY, 0], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([1.0], dtype=np.float64),
        )

    ta = pa.table(
        {
            "avail_ts_ns": pa.array([0, NS_PER_DAY], type=pa.int64()),
            "p": pa.array([1, 1], type=pa.int8()),
            "f": pa.array([1.0, 2.0], type=pa.float64()),
        }
    )
    tb_leak = pa.table(
        {
            "avail_ts_ns": pa.array([0, SEAL_CUTOFF_TS_NS], type=pa.int64()),
            "p": pa.array([1, 1], type=pa.int8()),
            "f": pa.array([1.0, 2.0], type=pa.float64()),
        }
    )
    with pytest.raises(RuntimeError, match=r"Mode B gate received Mode A timestamp"):
        enc.run_mode_a_anti_noise_gate(
            ta, tb_leak, feature_cols=["f"], presence_map={"f": "p"}, table_name="x"
        )
    tb_null = pa.table(
        {
            "avail_ts_ns": pa.array([SEAL_CUTOFF_TS_NS, None], type=pa.int64()),
            "p": pa.array([1, 1], type=pa.int8()),
            "f": pa.array([1.0, 2.0], type=pa.float64()),
        }
    )
    with pytest.raises(RuntimeError, match=r"avail_ts_ns.*null"):
        enc.run_mode_a_anti_noise_gate(
            ta, tb_null, feature_cols=["f"], presence_map={"f": "p"}, table_name="x"
        )


def test_carbon_p1_1_macro_f2p_complete_and_zero_active_nonfinite_gate() -> None:
    """All 4 fixed macro f2p legs + per-feature __era_i8 gate enforce 0 active NaN cells."""
    m = 30
    grid = np.arange(m, dtype=np.int64) * NS_PER_DAY
    av_all = grid.copy()
    p_all = np.full(m, 1, dtype=np.int8)
    p_abs = np.full(m, -1, dtype=np.int8)
    v_ok = np.linspace(3.0, 5.0, m, dtype=np.float64)
    v_nan = np.full(m, np.nan, dtype=np.float64)
    i64m = np.full(m, np.iinfo(np.int64).min, dtype=np.int64)
    # Present DGS30 & DGS5, absent DGS10 -> yc_30y_10y & moodys_*_10y MUST be ERA_ABSENT (-1)!
    # Present DHHNGSP, absent DCOILWTICO -> log_wti_to_natgas_ratio MUST be ERA_ABSENT (-1)!
    # Present DEXCHUS, absent DEXJPUS -> fx_basket_rvol_21d MUST be active when finite!
    aligned = {
        "DGS30": (v_ok + 1.0, p_all, av_all),
        "DGS5": (v_ok, p_all, av_all),
        "DGS10": (v_nan, p_abs, i64m),
        "DBAA": (v_ok + 2.0, p_all, av_all),
        "DAAA": (v_ok + 1.0, p_all, av_all),
        "DHHNGSP": (v_ok, p_all, av_all),
        "DCOILWTICO": (v_nan, p_abs, i64m),
        "DEXJPUS": (v_nan, p_abs, i64m),
        "DEXCHUS": (np.linspace(6.5, 7.2, m) + 0.05 * np.sin(np.arange(m)), p_all, av_all),
    }
    feats, pcols, f2p, _mx, _mn = enc.compute_macro_encyclopedia_features_from_aligned(
        grid, aligned, monthly_precomputed={}
    )
    for col in (
        "yc_30y_10y",
        "moodys_baa_10y_pct",
        "moodys_aaa_10y_pct",
        "log_wti_to_natgas_ratio",
    ):
        assert bool(np.all(pcols[f2p[col]] == -1)), (
            f"{col} mapped to {f2p[col]} must be ERA_ABSENT (-1) when secondary leg is absent"
        )
    fin_fx = np.isfinite(feats["fx_basket_rvol_21d"])
    assert bool(np.any(fin_fx)), "fx_basket_rvol_21d must populate from DEXCHUS alone"
    assert bool(np.all(pcols[f2p["fx_basket_rvol_21d"]][fin_fx] == 1)), (
        "fx_basket_rvol_21d presence must reflect active DEXCHUS leg even when DEXJPUS absent"
    )

    # require_zero_active_nonfinite=True rejects NaN under active presence >= 0
    ta_bad = pa.table(
        {
            "avail_ts_ns": pa.array([0, NS_PER_DAY], type=pa.int64()),
            "p": pa.array([1, 1], type=pa.int8()),
            "f": pa.array([np.nan, 2.0], type=pa.float64()),
        }
    )
    tb_ok = pa.table(
        {
            "avail_ts_ns": pa.array([SEAL_CUTOFF_TS_NS], type=pa.int64()),
            "p": pa.array([1], type=pa.int8()),
            "f": pa.array([3.0], type=pa.float64()),
        }
    )
    with pytest.raises(RuntimeError, match=r"active non-finite"):
        enc.run_mode_a_anti_noise_gate(
            ta_bad,
            tb_ok,
            feature_cols=["f"],
            presence_map={"f": "p"},
            table_name="x",
            require_zero_active_nonfinite=True,
        )


@settings(derandomize=True, database=None, max_examples=8, deadline=None)
@given(seed=st.integers(min_value=1, max_value=500))
def test_carbon_p1_2_y2k_warmup_prefix_continuity_and_zero_lookahead(seed: int) -> None:
    """Warm-starting compute_panel_breadth_physics_core yields warm day-0 and 0.000e+00 bleed."""
    rng = np.random.default_rng(seed)
    t_warm, t_mod, n_ast = 75, 12, 16
    t_tot = t_warm + t_mod
    rets = rng.normal(0.0005, 0.015, size=(t_tot, n_ast))
    close = 50.0 * np.cumprod(1.0 + rets, axis=0)
    op = close * (1.0 + rng.normal(0.0, 0.003, size=(t_tot, n_ast)))
    hi = np.maximum(op, close) * (1.0 + rng.uniform(0.001, 0.01, size=(t_tot, n_ast)))
    lo = np.minimum(op, close) * (1.0 - rng.uniform(0.001, 0.01, size=(t_tot, n_ast)))
    vol = rng.uniform(1e4, 1e6, size=(t_tot, n_ast))
    dvol = close * vol
    tr = np.ones((t_tot, n_ast), dtype=bool)
    dates = [(dt.date(1999, 9, 1) + dt.timedelta(days=i)).isoformat() for i in range(t_tot)]
    ema_seed = {
        "ema19": 25.0,
        "ema39": 10.0,
        "zweig": 0.55,
        "ad_line": 1000.0,
        "ad_line_norm": 12.5,
        "mcclellan_summation": 300.0,
    }
    res1 = enc.compute_panel_breadth_physics_core(
        session_dates=dates,
        open_m=op,
        high_m=hi,
        low_m=lo,
        close_m=close,
        vol_m=vol,
        dvol_m=dvol,
        traded_m=tr,
        ann_days=252,
        market="US",
        warmup_sessions=t_warm,
        ema_seed=ema_seed,
    )
    assert res1["cs_ret_mean"].shape[0] == t_mod, "warmup prefix must be sliced off"
    assert int(res1["n_valid_ret_assets"][0]) == n_ast, "day-0 post-warmup must have full returns"
    for k in (
        "cs_ret_mean",
        "mcclellan_osc",
        "zweig_breadth_thrust",
        "pct_above_sma50",
        "pollet_wilson_avg_corr_21d",
        "carbon_log_dispersion",
        "absorption_ratio_k1_63d",
        "fac_rev_1m_ret",
        "fac_rev_5d_sharpe_21d",
    ):
        assert math.isfinite(float(res1[k][0])), f"warm day-0 feature {k} must be finite"

    # Suffix-mutation proof: destroy day >= 1 post-warmup -> day 0 bit-exact 0.000e+00!
    close2 = close.copy()
    close2[t_warm + 1 :] = 1e12
    res2 = enc.compute_panel_breadth_physics_core(
        session_dates=dates,
        open_m=op,
        high_m=hi,
        low_m=lo,
        close_m=close2,
        vol_m=vol,
        dvol_m=dvol,
        traded_m=tr,
        ann_days=252,
        market="US",
        warmup_sessions=t_warm,
        ema_seed=ema_seed,
    )
    for k, a1 in res1.items():
        v1, v2 = a1[0], res2[k][0]
        if isinstance(v1, (float, np.floating)):
            assert (math.isnan(float(v1)) and math.isnan(float(v2))) or float(v1) == float(v2), (
                f"suffix leak on warm day-0 in {k}: {v1} != {v2}"
            )


def test_p2_1_zero_bare_asserts_in_production_script() -> None:
    """Production encyclopedia script must contain ZERO ast.Assert statements."""
    src_path = _SCRIPTS_ROOT / "v15_complete_2datasets_encyclopedia.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    assert_lines = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert assert_lines == [], f"production assert statements found at lines {assert_lines}"


def test_p2_2_us_session_open_clock_uniform_t_minus_1_vix() -> None:
    """us_session_open_avail_ts_ns yields uniform T-1 VIX close across Mode A and Mode B."""
    # Mode A VIX.parquet has avail_ts_ns at 16:00 ET on obs_date; Mode B VIXCLS at T+1 09:30 ET.
    dates = ["2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03"]
    grid_open = np.asarray([enc.us_session_open_avail_ts_ns(d) for d in dates], dtype=np.int64)
    vix_av = np.array(
        [
            enc.session_close_avail_ts_ns("US", "2023-12-27"),  # 12.43
            enc.session_close_avail_ts_ns("US", "2023-12-28"),  # 12.47
            enc.us_session_open_avail_ts_ns("2024-01-02"),  # 12.45 (obs 2023-12-29 Mode B)
            enc.us_session_open_avail_ts_ns("2024-01-03"),  # 13.20 (obs 2024-01-02 Mode B)
        ],
        dtype=np.int64,
    )
    vix_v = np.array([12.43, 12.47, 12.45, 13.20], dtype=np.float64)
    aligned, _, _ = enc.causal_asof_align(grid_open, vix_av, vix_v)
    assert aligned.tolist() == [12.43, 12.47, 12.45, 13.20], (
        f"non-uniform VIX clock across seam: {aligned.tolist()}"
    )


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(scale_exp=st.sampled_from([-200, -100, 0, 100, 200]))
def test_p2_3_eigen_absorption_scale_invariant_extremes(scale_exp: int) -> None:
    """compute_eigen_absorption_metrics must be scale-invariant across 1e-200..1e200."""
    rng = np.random.default_rng(17)
    base = rng.normal(0.0, 1.0, size=(40, 4))
    ref = enc.compute_eigen_absorption_metrics(base, min_obs=25, min_buckets=4, top_k=3)
    scaled = enc.compute_eigen_absorption_metrics(
        base * (10.0**scale_exp), min_obs=25, min_buckets=4, top_k=3
    )
    for r, s in zip(ref, scaled, strict=True):
        assert math.isfinite(s) and abs(r - s) <= 1e-11, (
            f"eigen absorption scale drift at 1e{scale_exp}: {s} vs {r}"
        )


def test_p2_3_split_nan_range_vol_corwin_schultz_pollet_finra_and_bounds() -> None:
    """Cover internal-NaN split carry, 1e200/1e-200 range-vol/CS, PW window, FINRA clip, bounds."""
    # 1. forward_chain preserves split ratio across internal NaN in adj_factor
    af = np.array([0.5, 0.5, np.nan, 1.0, 1.0], dtype=np.float64)
    rc = np.array([100.0, 100.0, np.nan, 50.0, 50.0], dtype=np.float64)
    _, _, _, cc = enc.forward_chain_holdout_ohlc_causal(rc, rc, rc, rc, af, 100.0, 100.0)
    assert abs(float(cc[3]) - 100.0) <= 1e-12 and abs(float(cc[4]) - 100.0) <= 1e-12, (
        f"split across NaN adj_factor dropped: {cc.tolist()}"
    )

    # 2. Extreme H=1e200, L=1e-200 must produce finite vol_pk/vol_gk and finite Corwin-Schultz
    dates = ["2020-01-01", "2020-01-02"]
    hi = np.full((2, 2), 1e200, dtype=np.float64)
    lo = np.full((2, 2), 1e-200, dtype=np.float64)
    oc = np.full((2, 2), 1.0, dtype=np.float64)
    res_ex = enc.compute_panel_breadth_physics_core(
        session_dates=dates,
        open_m=oc,
        high_m=hi,
        low_m=lo,
        close_m=oc,
        ann_days=252,
        market="US",
    )
    for k in ("vol_pk_med_ann", "vol_gk_med_ann", "vol_rs_med_ann", "cs_spread_hl_median"):
        assert math.isfinite(float(res_ex[k][1])), f"{k} overflowed on extreme H/L: {res_ex[k]}"

    # 3. Pollet-Wilson identical [t-20..t] window: identical asset returns => exact rho == 1.0
    #    and sudden spike on day t cannot exceed 1.0 unclipped when all assets identical!
    t_pw = 25
    r_mkt = np.full((t_pw, 4), 0.001, dtype=np.float64)
    r_mkt[1::2, :] = -0.001
    r_mkt[-1, :] = [0.20, -0.20, 0.20, -0.20]  # zero market move, huge idio move on day t!
    c_pw = 100.0 * np.cumprod(1.0 + r_mkt, axis=0)
    d_pw = [(dt.date(2020, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(t_pw)]
    res_pw = enc.compute_panel_breadth_physics_core(
        session_dates=d_pw, close_m=c_pw, ann_days=252, market="US"
    )
    # With inclusive [t-20..t] denominator, day -1 idio variance jumps ~400x -> rho drops << 0.1!
    assert float(res_pw["pollet_wilson_avg_corr_21d"][-1]) < 0.05, (
        f"pollet_wilson denominator lagged behind day t: {res_pw['pollet_wilson_avg_corr_21d'][-1]}"
    )

    # 4. FINRA VW ratios clipped to [0, 1] when sv > tv or ev > tv
    fs = enc.compute_finra_shortflow_daily_stats(
        np.array([150.0]), np.array([120.0]), np.array([100.0]), prices=np.array([10.0])
    )
    for k in ("sr_vw_mean", "sr_dvw_us_panel_mean", "exempt_ratio_vw"):
        assert 0.0 <= fs[k] <= 1.0, f"FINRA {k} escaped [0, 1]: {fs[k]}"

    # 5. zscore min_obs=1 and causal_diff lag<=0 / ±Inf sanitization
    with pytest.raises(ValueError, match=r"min_obs must be >= 2"):
        enc.causal_rolling_zscore_past(np.array([1.0, 2.0, 3.0]), 3, min_obs=1)
    with pytest.raises(ValueError, match=r"lag must be >= 1"):
        enc.causal_diff(np.array([1.0, 2.0, 3.0]), 0)
    with pytest.raises(ValueError, match=r"lag must be >= 1"):
        enc.causal_log_ret(np.array([1.0, 2.0, 3.0]), -1)
    d_inf = enc.causal_diff(np.array([1.0, np.inf, 3.0]), 1)
    assert not bool(np.any(np.isinf(d_inf))), f"causal_diff emitted ±Inf: {d_inf}"


def test_p2_4_parser_arrow_null_int_volume_curl_and_audit_hardening(tmp_path: Path) -> None:
    """Arrow null int64 volume, compact ISO dup, trailing garbage date, curl flags, audit checks."""
    # 1. Arrow nullable int64 volume with None + negative -5 must repair without ArrowInvalid
    tbl = pa.table(
        {
            "symbol": pa.array(["AAA", "AAA", "AAA"], type=pa.large_string()),
            "date": pa.array(["2024-01-02", "2024-01-03", "2024-01-04"], type=pa.large_string()),
            "open": pa.array([10.0, 10.0, 10.0], type=pa.float64()),
            "high": pa.array([11.0, 11.0, 11.0], type=pa.float64()),
            "low": pa.array([9.0, 9.0, 9.0], type=pa.float64()),
            "close": pa.array([10.5, 10.5, 10.5], type=pa.float64()),
            "volume": pa.array([100, None, -5], type=pa.int64()),
        }
    )
    rep, led, st_rep = enc.repair_ohlcv_parquet_table_causal(
        tbl,
        source_label="test_null_vol",
        ohlc_cols=("open", "high", "low", "close"),
        vol_col="volume",
        sym_col="symbol",
        ts_col="date",
    )
    assert rep["volume"].to_pylist() == [100, None, 0], (
        f"nullable int64 volume repair wrong: {rep['volume'].to_pylist()}"
    )
    assert led.num_rows == 1 and st_rep["after"]["neg_vol"] == 0, "expected 1 repaired neg volume"

    # 2. Compact ISO duplicate in parse_fred_csv_mode_b
    csv_bytes = b"observation_date,DGS10\n2024-01-02,4.00\n20240102,4.50\n"
    ft = enc.parse_fred_csv_mode_b(
        csv_bytes, series_id="DGS10", cadence="daily_t1", retrieved_at_ts_ns=1
    )
    assert ft.num_rows == 1, f"compact ISO duplicate not deduplicated: {ft.num_rows}"

    # 3. Trailing garbage in iso_date_to_epoch_day
    with pytest.raises(ValueError, match=r"Expected ISO date YYYY-MM-DD"):
        enc.iso_date_to_epoch_day("2024-01-02GARBAGE")

    # 4. Hardened curl argv builder & timeout validation
    argv = enc.build_fred_curl_argv("/usr/bin/curl", "DGS10", timeout_s=10)
    assert "--proto" in argv and "=https" in argv and "--tlsv1.2" in argv and "--" in argv, (
        f"missing curl hardening flags: {argv}"
    )
    assert "--max-filesize" in argv, f"missing --max-filesize: {argv}"
    with pytest.raises(ValueError, match=r"Invalid FRED series_id"):
        enc.build_fred_curl_argv("/usr/bin/curl", "BAD;id", timeout_s=10)
    with pytest.raises(ValueError, match=r"timeout_s must be >= 1"):
        enc.build_fred_curl_argv("/usr/bin/curl", "DGS10", timeout_s=0)

    # 5. Century store audit fails closed on negative asset_id
    raw_root = tmp_path / "raw"
    sealed = tmp_path / "sealed"
    s_cent = raw_root / "store/US/century"
    c0 = s_cent / "chunk_00000"
    c0.mkdir(parents=True)
    sealed.mkdir(parents=True)
    np.save(c0 / "day_int.npy", np.array([100, 100], dtype=np.int32))
    np.save(c0 / "asset_ids.npy", np.array([0, -1], dtype=np.int32))
    np.save(c0 / "prices.npy", np.zeros((2, 2), dtype=np.float32))
    (s_cent / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "test",
                "first_day": 100,
                "last_day": 100,
                "chunks": [{"dir": "chunk_00000", "n_rows": 2}],
                "sessions": [[0, 0, 2, 100]],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=r"structural invariant failure.*neg_aid=1"):
        enc.audit_and_purify_century_store(
            s_cent,
            sealed / "century_purified/US",
            market="US",
            sealed_root=sealed,
            forbidden_roots=(raw_root,),
        )

    # 6. Holdout audit reports real non-hardcoded aggregate_after on null_sym
    hb = tmp_path / "hbase"
    hs = tmp_path / "hsealed"
    hs.mkdir()
    for sub in ("continuo", "moderno", "crypto"):
        (hb / f"dataset_v11_holdout_2024_{sub}").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAPL", None], type=pa.large_string()),
                "session_date": pa.array(["2024-01-02", "2024-01-03"], type=pa.large_string()),
                "open": pa.array([10.0, 10.0], type=pa.float64()),
                "high": pa.array([11.0, 11.0], type=pa.float64()),
                "low": pa.array([9.0, 9.0], type=pa.float64()),
                "close": pa.array([10.5, 10.5], type=pa.float64()),
                "volume": pa.array([100.0, 100.0], type=pa.float64()),
            }
        ),
        hb / "dataset_v11_holdout_2024_continuo/test.parquet",
    )
    ha, _ = enc.audit_and_purify_holdout_2024(
        hb, hs / "holdout_2024_purified", sealed_root=hs, forbidden_roots=(hb,)
    )
    assert ha["aggregate_after"]["null_sym"] == 1, (
        f"unrepaired null_sym must not be hardcoded to 0: {ha['aggregate_after']}"
    )


def test_live_pass2_sealed_invariants_fred_gap_zero_active_nan_y2k_seam_and_vix() -> None:
    """Verify Pass-2 live disk closures: 2025-10 FRED gap, 0 active NaNs, Y2K warm seam, VIX."""
    sroot = DEFAULT_OUTPUT_DIR
    ov_a = sroot / "encyclopedia_overlays/modeA_pre2024"
    ov_b = sroot / "encyclopedia_overlays/modeB_2024plus"

    # 1. Exact live 2025-10-01 FRED gap spot-checks in Mode B macro
    mb = pq.read_table(ov_b / "macro_curve_credit_cycle_encyclopedia.parquet")
    d_idx = {str(d): i for i, d in enumerate(mb["decision_date"].to_pylist())}
    i_dec = d_idx["2025-12-31"]
    assert abs(float(mb["cpi_yoy_pct"][i_dec].as_py()) - 2.6964) < 0.002, (
        f"2025-12-31 cpi_yoy_pct wrong: {mb['cpi_yoy_pct'][i_dec].as_py()}"
    )
    assert abs(float(mb["cpi_3m_ann_pct"][i_dec].as_py()) - 2.2105) < 0.002, (
        f"2025-12-31 cpi_3m_ann_pct wrong: {mb['cpi_3m_ann_pct'][i_dec].as_py()}"
    )
    i_mar = d_idx["2026-03-03"]
    assert abs(float(mb["cpi_yoy_pct"][i_mar].as_py()) - 2.3912) < 0.002, (
        f"2026-03-03 cpi_yoy_pct wrong: {mb['cpi_yoy_pct'][i_mar].as_py()}"
    )
    assert math.isnan(float(mb["cpi_3m_ann_pct"][i_mar].as_py())), (
        "2026-03-03 cpi_3m_ann_pct must be NaN (2025-10 absent)"
    )
    assert int(mb["cpi_3m_ann_pct__era_i8"][i_mar].as_py()) == -1, (
        "2026-03-03 cpi_3m_ann_pct__era_i8 must be ERA_ABSENT (-1)"
    )
    i_aug = d_idx["2026-08-03"]
    assert abs(float(mb["unrate_yoy_diff"][i_aug].as_py()) - 0.10) < 1e-9, (
        f"2026-08-03 unrate_yoy_diff sign flip: {mb['unrate_yoy_diff'][i_aug].as_py()}"
    )
    i_dec26 = d_idx["2026-12-01"]
    for c_miss in ("cpi_yoy_pct", "real_dff_pct", "real_dgs10_cpi_pct"):
        assert math.isnan(float(mb[c_miss][i_dec26].as_py())), f"2026-12-01 {c_miss} must be NaN"
        assert int(mb[f"{c_miss}__era_i8"][i_dec26].as_py()) == -1, (
            f"2026-12-01 {c_miss}__era_i8 must be -1"
        )

    # 2. ZERO active NaN/Inf cells across ALL 10 sealed overlay Parquets!
    pairs = (
        "macro_curve_credit_cycle_encyclopedia.parquet",
        "fm8_market_breadth_physics_encyclopedia_US.parquet",
        "fm8_market_breadth_physics_encyclopedia_CN.parquet",
        "fm8_market_breadth_physics_encyclopedia_CRYPTO.parquet",
        "finra_shortflow_market_encyclopedia.parquet",
    )
    for fn in pairs:
        for lbl, root in (("modeA", ov_a), ("modeB", ov_b)):
            tbl = pq.read_table(root / fn)
            rep = enc.audit_overlay_active_nonfinite(tbl)
            assert rep["total_active_nonfinite"] == 0, (
                f"{lbl}/{fn} has {rep['total_active_nonfinite']} active non-finite cells: "
                f"{rep['bad_columns'][:5]}"
            )
    us_head = pq.read_table(ov_a / "fm8_market_breadth_physics_encyclopedia_US.parquet").slice(0, 4)
    x_ov, e_ov, cols_ov = enc.load_overlay_feature_matrix_with_era_tags(
        us_head, ["cs_ret_mean", "pct_above_sma5"]
    )
    assert cols_ov == ["cs_ret_mean", "pct_above_sma5"] and e_ov.dtype == np.dtype(np.int8), (
        "unexpected loader output shape/dtype"
    )
    assert not bool(np.any((e_ov >= 0) & (~np.isfinite(x_ov.astype(np.float32))))), (
        "Unit F FP32 contract violated: active EraTag >= 0 on non-finite cell"
    )
    assert bool(np.all(e_ov[:, 1] == -1)), "century absent pct_above_sma5 must carry ERA_ABSENT -1"

    # 3. Live Y2K warm-start continuity on US 2000-01-03 & CN 2000-01-04
    for mkt, y2k_d, min_vr in (("US", "2000-01-03", 1000), ("CN", "2000-01-04", 850)):
        ta = pq.read_table(ov_a / f"fm8_market_breadth_physics_encyclopedia_{mkt}.parquet")
        sd = ta["session_date"].to_pylist()
        j = sd.index(y2k_d)
        assert int(ta["n_valid_ret_assets"][j].as_py()) >= min_vr, (
            f"{mkt} {y2k_d} cold seam: n_valid_ret_assets={ta['n_valid_ret_assets'][j].as_py()}"
        )
        assert int(ta["ret_presence_i8"][j].as_py()) == 1, f"{mkt} {y2k_d} ret_presence_i8 != +1"
        for col in (
            "cs_ret_mean",
            "mcclellan_osc",
            "carbon_log_dispersion",
            "pct_above_sma200",
            "absorption_ratio_k1_63d",
            "fac_mom_12_1_ret",
        ):
            assert math.isfinite(float(ta[col][j].as_py())), f"{mkt} {y2k_d} {col} is NaN"
            assert int(ta[f"{col}__era_i8"][j].as_py()) == 1, f"{mkt} {y2k_d} {col}__era_i8 != +1"

    # 4. DS2 manifest explicitly discloses causal pre-2000 warmup provenance
    ds2 = json.loads(
        (sroot / "manifests/V15_DATASET_2_MODERN_2000_HOY_manifest_sha256.json").read_text(
            encoding="utf-8"
        )
    )
    assert "y2k_causal_warmup_provenance" in ds2, "DS2 manifest missing Y2K warmup provenance"

    # 5. Live US vix_vrp_daily uses uniform T-1 VIX close across 2023-12-29 -> 2024-01-02
    usa = pq.read_table(
        ov_a / "fm8_market_breadth_physics_encyclopedia_US.parquet",
        columns=["session_date", "cs_ret_mean", "vix_vrp_daily"],
    )
    usb = pq.read_table(
        ov_b / "fm8_market_breadth_physics_encyclopedia_US.parquet",
        columns=["session_date", "cs_ret_mean", "vix_vrp_daily"],
    )
    r_all = np.concatenate([usa["cs_ret_mean"].to_numpy()[-30:], usb["cs_ret_mean"].to_numpy()[:5]])
    sd21 = enc.causal_rolling_std(r_all, 21, min_obs=10)
    vrp_1229 = float(usa["vix_vrp_daily"][-1].as_py())
    vrp_0102 = float(usb["vix_vrp_daily"][0].as_py())
    imp_1229 = math.sqrt((vrp_1229 + float(sd21[29]) ** 2) * 252.0) * 100.0
    imp_0102 = math.sqrt((vrp_0102 + float(sd21[30]) ** 2) * 252.0) * 100.0
    assert abs(imp_1229 - 12.47) < 0.02 and abs(imp_0102 - 12.45) < 0.02, (
        f"vix_vrp_daily seam clock mismatch: 2023-12-29={imp_1229:.4f}, 2024-01-02={imp_0102:.4f}"
    )


# ---------------------------------------------------------------------------
# Pass-3 TDD Regression & Property Tests (Audit #2567: P0-1, P1-1, P1-2, P2-1, P2-2)
# ---------------------------------------------------------------------------


def test_pass3_p0_1_p1_2_us_y2k_warmup_pre2024_survivorship_free_and_split_invariance(
    tmp_path: Path,
) -> None:
    """Synthetic wiki+boris US Y2K warmup: priority, delisted, split scaling, feed masking, gate."""
    wiki_p = tmp_path / "wiki_prices.parquet"
    boris_p = tmp_path / "boris_stooq_2017.parquet"
    # Universe: 0=BASE_SPLIT (4:1 Mode-A split 2018-2023), 1=BASE_DWSN (bad 100x vol),
    # 2=BASE_RENAME (intraday O/C collision), 3=BASE_BORIS (only in boris),
    # 4=ADDED_DELIST (ci >= base_cut=4, delisted in 2005), 5=ADDED_RECYCLED (not active day0),
    # 6=ADDED_BORIS_DELIST (only in boris, ci >= 4, delisted).
    tks = [
        "BASE_SPLIT",
        "BASE_DWSN",
        "BASE_RENAME",
        "BASE_BORIS",
        "ADDED_DELIST",
        "ADDED_RECYCLED",
        "ADDED_BORIS_DELIST",
    ]
    tk_map = {t: i for i, t in enumerate(tks)}
    n_assets = len(tks)
    base_cut = 4

    # panels/US 2000-01-03 anchor arrays (BASE_SPLIT has 4:1 split after 2018: price/4, vol*4)
    oa0 = np.array([25.0, 10.0, 20.0, 50.0, 12.0, np.nan, 8.0], dtype=np.float32)
    ca0 = np.array([26.0, 10.2, 18.0, 51.0, 12.5, np.nan, 8.2], dtype=np.float32)
    vr0 = np.array([4000.0, 100000.0, 1300.0, 2000.0, 5000.0, np.nan, 900.0], dtype=np.float32)
    c_last = np.array([200.0, 5.0, 40.0, 80.0, np.nan, 30.0, np.nan], dtype=np.float32)

    w_rows = [
        # 1999-12-30
        ("BASE_SPLIT", "1999-12-30", 96.0, 99.0, 95.0, 98.0, 900.0, 96.0, 99.0, 95.0, 98.0, 900.0),
        ("BASE_DWSN", "1999-12-30", 9.8, 10.1, 9.7, 9.9, 1000.0, 9.8, 10.1, 9.7, 9.9, 1000.0),
        (
            "BASE_RENAME",
            "1999-12-30",
            200.0,
            202.0,
            198.0,
            201.0,
            1000.0,
            200.0,
            202.0,
            198.0,
            201.0,
            1000.0,
        ),
        (
            "ADDED_DELIST",
            "1999-12-30",
            23.0,
            24.0,
            22.0,
            23.5,
            4500.0,
            11.5,
            12.0,
            11.0,
            11.75,
            9000.0,
        ),
        (
            "ADDED_RECYCLED",
            "1999-12-30",
            100.0,
            101.0,
            99.0,
            100.5,
            9999.0,
            100.0,
            101.0,
            99.0,
            100.5,
            9999.0,
        ),
        # 1999-12-31
        (
            "BASE_SPLIT",
            "1999-12-31",
            98.0,
            101.0,
            97.0,
            100.0,
            800.0,
            98.0,
            101.0,
            97.0,
            100.0,
            800.0,
        ),
        ("BASE_DWSN", "1999-12-31", 9.9, 10.2, 9.8, 10.0, 1000.0, 9.9, 10.2, 9.8, 10.0, 1000.0),
        (
            "BASE_RENAME",
            "1999-12-31",
            200.0,
            203.0,
            199.0,
            200.0,
            1000.0,
            200.0,
            203.0,
            199.0,
            200.0,
            1000.0,
        ),
        (
            "ADDED_DELIST",
            "1999-12-31",
            23.5,
            24.5,
            23.0,
            24.0,
            4000.0,
            11.75,
            12.25,
            11.5,
            12.0,
            8000.0,
        ),
        (
            "ADDED_RECYCLED",
            "1999-12-31",
            100.0,
            102.0,
            99.0,
            101.0,
            9999.0,
            100.0,
            102.0,
            99.0,
            101.0,
            9999.0,
        ),
        # 2000-01-03 anchor row inside frozen archive (< 2024)
        (
            "BASE_SPLIT",
            "2000-01-03",
            100.0,
            105.0,
            99.0,
            104.0,
            1000.0,
            100.0,
            105.0,
            99.0,
            104.0,
            1000.0,
        ),
        ("BASE_DWSN", "2000-01-03", 10.0, 10.3, 9.9, 10.2, 1000.0, 10.0, 10.3, 9.9, 10.2, 1000.0),
        (
            "BASE_RENAME",
            "2000-01-03",
            200.0,
            202.0,
            199.0,
            200.0,
            1000.0,
            200.0,
            202.0,
            199.0,
            200.0,
            1000.0,
        ),
        (
            "ADDED_DELIST",
            "2000-01-03",
            24.0,
            25.5,
            23.8,
            25.0,
            5000.0,
            12.0,
            12.75,
            11.9,
            12.5,
            10000.0,
        ),
    ]
    w_cols = [
        "symbol",
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "adj_volume",
    ]
    pq.write_table(
        pa.table({c: [r[i] for r in w_rows] for i, c in enumerate(w_cols)}),
        wiki_p,
    )
    b_rows = [
        # Duplicate BASE_SPLIT with deliberately different values to assert wiki priority
        ("BASE_SPLIT", "1999-12-31", 777.0, 777.0, 777.0, 777.0, 777.0),
        ("BASE_BORIS", "1999-12-30", 49.0, 50.0, 48.0, 49.5, 1800.0),
        ("BASE_BORIS", "1999-12-31", 49.5, 50.5, 49.0, 50.0, 1900.0),
        ("BASE_BORIS", "2000-01-03", 50.0, 52.0, 49.5, 51.0, 2000.0),
        ("ADDED_BORIS_DELIST", "1999-12-30", 7.8, 8.1, 7.7, 7.9, 850.0),
        ("ADDED_BORIS_DELIST", "1999-12-31", 7.9, 8.2, 7.8, 8.0, 880.0),
        ("ADDED_BORIS_DELIST", "2000-01-03", 8.0, 8.3, 7.9, 8.2, 900.0),
        # Recycled ticker not active on day0 must be ignored
        ("ADDED_RECYCLED", "1999-12-31", 99.0, 100.0, 98.0, 99.5, 8888.0),
    ]
    b_cols = ["symbol", "date", "adj_open", "adj_high", "adj_low", "adj_close", "volume"]
    pq.write_table(
        pa.table({c: [r[i] for r in b_rows] for i, c in enumerate(b_cols)}),
        boris_p,
    )

    dates_w, _ep_w, ow, _hw, _lw, cw, vw, dvw, trw, prov = enc._load_us_y2k_warmup_arrays(
        wiki_p,
        boris_p,
        tk_map,
        n_assets,
        panel_day0_open_adj=oa0,
        panel_day0_close_adj=ca0,
        panel_day0_vol_raw=vr0,
        base_tickers_cutoff=base_cut,
        panel_last_close_adj=c_last,
    )
    assert dates_w == ["1999-12-30", "1999-12-31"], f"unexpected warmup dates: {dates_w}"
    # 1. BASE_SPLIT uses wiki (not boris 777), scaled p*0.25, v*4.0, split-invariant dvol=80,000
    assert math.isclose(float(cw[1, 0]), 25.0, rel_tol=1e-6), f"BASE_SPLIT close wrong: {cw[1, 0]}"
    assert math.isclose(float(vw[1, 0]), 3200.0, rel_tol=1e-6), f"BASE_SPLIT vol wrong: {vw[1, 0]}"
    assert math.isclose(float(dvw[1, 0]), 80000.0, rel_tol=1e-6), (
        f"dvol not split-invariant: {dvw[1, 0]}"
    )
    assert bool(trw[1, 0]) is True, "BASE_SPLIT must be marked traded"
    # 2. BASE_DWSN keeps clean price, masks 100x mismatched volume/dvol to NaN
    assert math.isclose(float(cw[1, 1]), 10.0, rel_tol=1e-6), f"BASE_DWSN price wrong: {cw[1, 1]}"
    assert math.isnan(float(vw[1, 1])) and math.isnan(float(dvw[1, 1])), (
        f"BASE_DWSN mismatched volume must be masked NaN: v={vw[1, 1]}, dv={dvw[1, 1]}"
    )
    assert "BASE_DWSN" in prov["volume_masked_mismatch_tickers"], (
        f"BASE_DWSN missing from provenance masked list: {prov}"
    )
    # 3. BASE_RENAME (rp=0.1, rv=1.3, oc_rat=0.90) excluded completely to avoid ticker collision
    assert math.isnan(float(cw[1, 2])) and math.isnan(float(ow[1, 2])), (
        f"BASE_RENAME collision should be skipped: c={cw[1, 2]}"
    )
    assert "BASE_RENAME" in prov["skipped_rename_collision_tickers"], (
        f"BASE_RENAME missing from rename provenance: {prov}"
    )
    # 4. BASE_BORIS & ADDED_BORIS_DELIST picked up from secondary boris archive
    assert math.isclose(float(cw[1, 3]), 50.0, rel_tol=1e-6), f"BASE_BORIS close wrong: {cw[1, 3]}"
    assert math.isclose(float(cw[1, 6]), 8.0, rel_tol=1e-6), f"ADDED_BORIS_DELIST wrong: {cw[1, 6]}"
    # 5. ADDED_DELIST uses wiki exact adj_close=12.0, raw volume=4000, raw dvol=24*4000=96000
    assert math.isclose(float(cw[1, 4]), 12.0, rel_tol=1e-6), (
        f"ADDED_DELIST close wrong: {cw[1, 4]}"
    )
    assert math.isclose(float(vw[1, 4]), 4000.0, rel_tol=1e-6), (
        f"ADDED_DELIST vol wrong: {vw[1, 4]}"
    )
    assert math.isclose(float(dvw[1, 4]), 96000.0, rel_tol=1e-6), (
        f"ADDED_DELIST dvol wrong: {dvw[1, 4]}"
    )
    # 6. ADDED_RECYCLED (not active on day0) must stay NaN (zero double-counting like AABA/YHOO)
    assert math.isnan(float(cw[1, 5])), f"ADDED_RECYCLED leaked into warmup: {cw[1, 5]}"
    # 7. Provenance explicitly reports survivorship-free pre-2024 status & delisted counts
    assert prov["survivorship_audited"] is True, f"expected survivorship_audited=True: {prov}"
    assert prov["strictly_pre_2024_archives"] is True, (
        f"expected strictly_pre_2024_archives: {prov}"
    )
    assert prov["matched_delisted_2000_2023"] == 2, f"expected 2 delisted matched: {prov}"
    assert prov["matched_alive_2023"] == 3, f"expected 3 alive matched: {prov}"

    # 8. Fail closed if ANY archive contains a Mode-B date >= 2024-01-01!
    bad_wiki = tmp_path / "wiki_modeb_leak.parquet"
    w_leak = [
        *w_rows,
        ("BASE_SPLIT", "2024-01-02", 25.0, 26.0, 24.0, 25.5, 100.0, 25.0, 26.0, 24.0, 25.5, 100.0),
    ]
    pq.write_table(
        pa.table({c: [r[i] for r in w_leak] for i, c in enumerate(w_cols)}),
        bad_wiki,
    )
    with pytest.raises(ValueError, match=r"strictly pre-2024.*2024-01-02"):
        enc._load_us_y2k_warmup_arrays(
            bad_wiki,
            boris_p,
            tk_map,
            n_assets,
            panel_day0_open_adj=oa0,
            panel_day0_close_adj=ca0,
            panel_day0_vol_raw=vr0,
            base_tickers_cutoff=base_cut,
        )


def test_pass3_p1_1_apply_inverse_ledger_nullable_int64_and_int32_exact_precision() -> None:
    """Repair + inverse ledger round-trip preserves Arrow nulls and >2**53 int64 precision."""
    big_val = (1 << 60) + 7
    neg_big = -((1 << 58) + 13)
    for pa_t, vals, expected_rep in (
        (pa.int64(), [100, None, -50, big_val, neg_big], [100, None, 0, big_val, 0]),
        (pa.int32(), [10, None, -5, 42, -1], [10, None, 0, 42, 0]),
    ):
        n = len(vals)
        tbl = pa.table(
            {
                "symbol": pa.array(["AAA"] * n, type=pa.large_string()),
                "date": pa.array([f"2024-01-0{i + 2}" for i in range(n)], type=pa.large_string()),
                "open": pa.array([10.0] * n, type=pa.float64()),
                "high": pa.array([11.0] * n, type=pa.float64()),
                "low": pa.array([9.0] * n, type=pa.float64()),
                "close": pa.array([10.5] * n, type=pa.float64()),
                "volume": pa.array(vals, type=pa_t),
            }
        )
        rep, led, _ = enc.repair_ohlcv_parquet_table_causal(
            tbl,
            source_label=f"null_inv_{pa_t}",
            ohlc_cols=("open", "high", "low", "close"),
            vol_col="volume",
            sym_col="symbol",
            ts_col="date",
        )
        assert rep["volume"].to_pylist() == expected_rep, (
            f"{pa_t} repaired mismatch: {rep['volume'].to_pylist()}"
        )
        assert rep["volume"].type == pa_t, f"{pa_t} schema mutated: {rep['volume'].type}"
        restored = enc.apply_inverse_parquet_ledger(rep, led, source_label=f"null_inv_{pa_t}")
        assert restored["volume"].type == pa_t, (
            f"{pa_t} restored type wrong: {restored['volume'].type}"
        )
        assert restored["volume"].to_pylist() == vals, (
            f"{pa_t} inverse did not restore bit-exact values/nulls: "
            f"{restored['volume'].to_pylist()} != {vals}"
        )
        assert restored["volume"].null_count == 1, f"{pa_t} lost null bitmap"


def test_pass3_p2_1_verify_unified_manifest_normpath_whitespace_and_mode_b_i64min(
    tmp_path: Path,
) -> None:
    """Reject ./ duplicate rel_path, non-canonical rel_path, padded dates, and Mode B INT64_MIN."""
    sealed = tmp_path / "sealed"
    sealed.mkdir()
    dup_f = sealed / "dup.txt"
    dup_f.write_text("ok", encoding="utf-8")
    dup_sha = sha256_file(dup_f)
    dup_sz = dup_f.stat().st_size

    def _run_man(entries: list[dict[str, object]], name: str) -> dict[str, object]:
        mp = tmp_path / name
        mp.write_text(
            json.dumps({"dataset_id": "TEST", "n_entries": len(entries), "entries": entries}),
            encoding="utf-8",
        )
        return enc.verify_unified_manifest(sealed, mp, check_mode_timestamps=True)

    # 1. ["dup.txt", "./dup.txt"] must be flagged as both duplicate normalized path & unsafe
    v_dup = _run_man(
        [
            {
                "rel_path": "dup.txt",
                "data_mode": "METADATA",
                "size_bytes": dup_sz,
                "sha256": dup_sha,
            },
            {
                "rel_path": "./dup.txt",
                "data_mode": "METADATA",
                "size_bytes": dup_sz,
                "sha256": dup_sha,
            },
        ],
        "man_dup.json",
    )
    assert v_dup["ok"] is False, f"expected failure on ./dup.txt: {v_dup}"
    assert v_dup["dup_rel"], f"missing normalized dup detection: {v_dup}"
    assert v_dup["unsafe_paths"], f"missing non-canonical ./ rejection: {v_dup}"

    # 2. Non-canonical "sub//a.txt" and "sub/./a.txt" rejected
    (sealed / "sub").mkdir()
    sub_f = sealed / "sub/a.txt"
    sub_f.write_text("x", encoding="utf-8")
    sub_sha = sha256_file(sub_f)
    for bad_rel in ("./dup.txt", "sub//a.txt", "sub/./a.txt"):
        sz = dup_sz if "dup" in bad_rel else 1
        sh = dup_sha if "dup" in bad_rel else sub_sha
        vr = _run_man(
            [{"rel_path": bad_rel, "data_mode": "METADATA", "size_bytes": sz, "sha256": sh}],
            f"man_nc_{abs(hash(bad_rel))}.json",
        )
        assert vr["ok"] is False and vr["unsafe_paths"], (
            f"non-canonical rel_path {bad_rel!r} not rejected: {vr}"
        )

    # 3. Mode A leading-whitespace date " 2025-06-01" (lexicographically < "2024"!) MUST be rejected
    for tag, bad_dates in (
        ("lead_ws", [" 2025-06-01"]),
        ("trail_ws", ["2023-06-01 "]),
        ("bad_fmt", ["2023/06/01"]),
        ("bad_month", ["2023-13-01"]),
    ):
        pf = sealed / f"modea_{tag}.parquet"
        pq.write_table(pa.table({"date": pa.array(bad_dates, type=pa.large_string())}), pf)
        vw = _run_man(
            [
                {
                    "rel_path": pf.name,
                    "data_mode": "MODE_A_PRE2024",
                    "size_bytes": pf.stat().st_size,
                    "sha256": sha256_file(pf),
                }
            ],
            f"man_{tag}.json",
        )
        assert vw["ok"] is False and vw["mode_leaks"], (
            f"Mode A malformed/padded date {bad_dates!r} bypassed gate: {vw}"
        )

    # Valid YYYY-MM monthly date in Mode A still passes!
    pm = sealed / "modea_ym.parquet"
    pq.write_table(pa.table({"date": pa.array(["2023-12"], type=pa.large_string())}), pm)
    vm = _run_man(
        [
            {
                "rel_path": pm.name,
                "data_mode": "MODE_A_PRE2024",
                "size_bytes": pm.stat().st_size,
                "sha256": sha256_file(pm),
            }
        ],
        "man_ym.json",
    )
    assert vm["ok"] is True, f"valid YYYY-MM monthly Mode A rejected: {vm}"

    # 4. Mode B mixed [INT64_MIN, SEAL_CUTOFF_TS_NS] MUST be rejected!
    pb = sealed / "modeb_i64min.parquet"
    pq.write_table(
        pa.table(
            {"avail_ts_ns": pa.array([enc.INT64_MIN, int(SEAL_CUTOFF_TS_NS)], type=pa.int64())}
        ),
        pb,
    )
    vb = _run_man(
        [
            {
                "rel_path": pb.name,
                "data_mode": "MODE_B_LIVE_T0",
                "size_bytes": pb.stat().st_size,
                "sha256": sha256_file(pb),
            }
        ],
        "man_i64min.json",
    )
    assert vb["ok"] is False and any("int64_min" in s for s in vb["mode_leaks"]), (
        f"Mode B INT64_MIN bypassed verifier: {vb}"
    )


@settings(derandomize=True, database=None, max_examples=25)
@given(
    v_old=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    v_new=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    t_old=st.integers(min_value=0, max_value=10**12),
    dt_pos=st.integers(min_value=1, max_value=10**12),
)
def test_pass3_p2_2_reindex_monthly_dup_tiebreak_newest_avail_wins(
    v_old: float, v_new: float, t_old: int, dt_pos: int
) -> None:
    """Duplicate (year, month) in reindex_monthly_series_calendar keeps newest avail_ts_ns."""
    t_new = t_old + dt_pos
    # Deliberately place newest FIRST so unstable / input-order overwrite would regress to t_old!
    ym, dav, dv, ho = enc.reindex_monthly_series_calendar(
        ["2024-05-01", "2024-05-01"],
        np.array([t_new, t_old], dtype=np.int64),
        np.array([v_new, v_old], dtype=np.float64),
    )
    assert ym.size == 1 and bool(ho[0]) is True, f"unexpected dense grid size: {ym}"
    assert int(dav[0]) == t_new, f"older avail_ts_ns won tie-break: {dav[0]} != {t_new}"
    assert float(dv[0]) == v_new, f"older value won tie-break: {dv[0]} != {v_new}"


def test_pass3_p2_2_strict_int_params_and_strict_array_containers() -> None:
    """Reject np.bool_, bool, float, UserList, IntFlag, IntEnum, ndarray subclass & bad dtypes."""
    from collections import UserList
    from enum import IntEnum, IntFlag

    class _MyFlag(IntFlag):
        A = 1

    class _MyEnum(IntEnum):
        X = 1

    class _SubArr(np.ndarray):
        pass

    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    for bad_int in (True, False, np.bool_(True), np.bool_(False), 1.7, 2.0, _MyFlag.A, _MyEnum.X):
        with pytest.raises(TypeError, match=r"strict signed integer"):
            enc.causal_diff(x, bad_int)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=r"strict signed integer"):
            enc.causal_log_ret(x, bad_int)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=r"strict signed integer"):
            enc.build_fred_curl_argv("/usr/bin/curl", "DGS10", timeout_s=bad_int)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=r"strict signed integer"):
            enc.build_fred_curl_argv(
                "/usr/bin/curl",
                "DGS10",
                max_filesize_bytes=bad_int,  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match=r"strict signed integer"):
            enc.causal_rolling_zscore_past(x, bad_int, min_obs=2)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=r"strict signed integer"):
            enc.causal_rolling_zscore_past(x, 3, min_obs=bad_int)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=r"strict signed integer"):
            enc.compute_panel_breadth_physics_core(
                session_dates=["2024-01-02", "2024-01-03"],
                close_m=np.array([[10.0], [11.0]], dtype=np.float32),
                ann_days=252,
                market="US",
                warmup_sessions=bad_int,  # type: ignore[arg-type]
            )

    # Strict signed integer scalars (int, np.int32, np.int64) must succeed
    assert np.isfinite(enc.causal_diff(x, np.int64(1))[1]), "np.int64 lag should succeed"

    # _require_strict_signed_int_1d rejects UserList, IntFlag, IntEnum, bool, ndarray subclass
    sub_arr = np.array([0, NS_PER_DAY], dtype=np.int64).view(_SubArr)
    for bad_ts in (
        UserList([0, NS_PER_DAY]),
        [_MyFlag.A],
        [_MyEnum.X],
        [True, False],
        [np.bool_(True)],
        sub_arr,
    ):
        with pytest.raises(TypeError, match=r"strict signed int"):
            enc._require_strict_signed_int_1d(bad_ts, "ts")

    # Plain list/tuple of exact ints succeeds
    ok_ts = enc._require_strict_signed_int_1d([0, int(NS_PER_DAY)], "ts")
    assert ok_ts.dtype == np.dtype(np.int64) and ok_ts.tolist() == [0, int(NS_PER_DAY)], (
        f"plain int list failed: {ok_ts}"
    )

    # causal_asof_align rejects bool, timedelta64, datetime64, complex, str, UserList, subclass
    g = np.array([0, NS_PER_DAY], dtype=np.int64)
    sa = np.array([0, NS_PER_DAY], dtype=np.int64)
    for bad_sv in (
        np.array([True, False], dtype=bool),
        np.array([1, 2], dtype="timedelta64[ns]"),
        np.array([1, 2], dtype="datetime64[ns]"),
        np.array([1 + 2j, 3 + 4j], dtype=np.complex128),
        np.array(["1.0", "2.0"], dtype=str),
        UserList([1.0, 2.0]),
        [True, False],
        np.array([1.0, 2.0], dtype=np.float64).view(_SubArr),
    ):
        with pytest.raises(TypeError, match=r"float|signed int"):
            enc.causal_asof_align(g, sa, bad_sv)


def test_live_pass3_us_y2k_survivorship_free_and_zero_split_leak() -> None:
    """Verify live Pass-3 DS1/DS2 & fm8_US use strictly pre-2024 survivorship-free warmup."""
    sroot = DEFAULT_OUTPUT_DIR
    ds1 = json.loads(
        (sroot / "manifests/V15_DATASET_1_CENTURY_1926_HOY_manifest_sha256.json").read_text(
            encoding="utf-8"
        )
    )
    ds2 = json.loads(
        (sroot / "manifests/V15_DATASET_2_MODERN_2000_HOY_manifest_sha256.json").read_text(
            encoding="utf-8"
        )
    )
    for lbl, doc in (("DS1", ds1), ("DS2", ds2)):
        us_prov = doc["y2k_causal_warmup_provenance"]["US"]
        assert us_prov["survivorship_audited"] is True, f"{lbl}: survivorship_audited != True"
        assert us_prov["strictly_pre_2024_archives"] is True, (
            f"{lbl}: strictly_pre_2024_archives != True"
        )
        assert us_prov["matched_delisted_2000_2023"] >= 650, (
            f"{lbl}: delisted warmup coverage regressed: {us_prov['matched_delisted_2000_2023']}"
        )
        n_m99 = us_prov["last_1999_session_matched_tickers"]
        assert n_m99 >= 1750, f"{lbl}: matched US 1999-12-31 tickers too low: {n_m99}"
        assert "all_us_pre2000" not in json.dumps(us_prov), (
            f"{lbl}: forbidden 2026 Yahoo all_us_pre2000 archive referenced in provenance!"
        )
        for src in us_prov["sources"]:
            assert str(src["archive_max_date"]) < "2024-01-01", (
                f"{lbl}: warmup archive not strictly pre-2024: {src}"
            )
        assert us_prov["day0_n_valid_ret_assets"] >= 1700, (
            f"{lbl}: US 2000-01-03 n_valid_ret_assets too low: {us_prov['day0_n_valid_ret_assets']}"
        )
        assert us_prov["day0_finite_feature_count"] == us_prov["day0_total_features"] == 146, (
            f"{lbl}: US 2000-01-03 not 146/146 finite: {us_prov}"
        )

    # Confirm 2000-01-03 live fm8_US row has >= 1,750 valid returns and 0 active NaNs
    ov_a = sroot / "encyclopedia_overlays/modeA_pre2024"
    ov_b = sroot / "encyclopedia_overlays/modeB_2024plus"
    us_a = pq.read_table(ov_a / "fm8_market_breadth_physics_encyclopedia_US.parquet")
    us_b = pq.read_table(ov_b / "fm8_market_breadth_physics_encyclopedia_US.parquet")
    assert enc.audit_overlay_active_nonfinite(us_a)["total_active_nonfinite"] == 0, (
        "fm8_US Mode A active non-finite > 0"
    )
    assert enc.audit_overlay_active_nonfinite(us_b)["total_active_nonfinite"] == 0, (
        "fm8_US Mode B active non-finite > 0"
    )
    j = us_a["session_date"].to_pylist().index("2000-01-03")
    assert int(us_a["n_valid_ret_assets"][j].as_py()) >= 1700, (
        f"fm8_US 2000-01-03 n_valid_ret_assets={us_a['n_valid_ret_assets'][j].as_py()}"
    )
    # Cross-check zero post-2023 Yahoo split leak correlation if legacy read-only file present
    legacy_yahoo = (
        enc.DEFAULT_BASE_DIR
        / "multiframe_market_lake_v10/century_pre2000/US/century_daily_1962_1999"
        / "all_us_pre2000_daily.parquet"
    )
    if legacy_yahoo.is_file():
        y99 = (
            pq.read_table(
                legacy_yahoo,
                filters=[("session_date", "==", "1999-12-31")],
                columns=["ticker", "splice_to_v31_factor", "volume"],
            )
            .to_pandas()
            .drop_duplicates("ticker")
            .set_index("ticker")
        )
        us_dir = sroot / "dataset_v14_complete/panels/US"
        tks = json.loads((us_dir / "tickers.json").read_text(encoding="utf-8"))
        tk_map = {str(t): i for i, t in enumerate(tks)}
        oa0 = np.asarray(np.load(us_dir / "open_adj.npy", mmap_mode="r")[0], dtype=np.float64)
        ca0 = np.asarray(np.load(us_dir / "close_adj.npy", mmap_mode="r")[0], dtype=np.float64)
        vr0 = np.asarray(np.load(us_dir / "vol_raw.npy", mmap_mode="r")[0], dtype=np.float64)
        base_cut = int(
            json.loads((us_dir / "meta.json").read_text(encoding="utf-8"))["base_tickers"]
        )
        w_p = enc.DEFAULT_BASE_DIR / "external_v13/us_delisted/derived/wiki_prices.parquet"
        b_p = enc.DEFAULT_BASE_DIR / "external_v13/us_delisted/derived/boris_stooq_2017.parquet"
        _dw, _ew, _ow, _hw, _lw, _cw, vw, dvw, _trw, _pr = enc._load_us_y2k_warmup_arrays(
            w_p,
            b_p,
            tk_map,
            len(tks),
            panel_day0_open_adj=oa0,
            panel_day0_close_adj=ca0,
            panel_day0_vol_raw=vr0,
            base_tickers_cutoff=base_cut,
            max_sessions=5,
        )
        xs, ys = [], []
        for sym, row in y99.iterrows():
            ci = tk_map.get(str(sym))
            sf = float(row["splice_to_v31_factor"])
            if ci is None or not (math.isfinite(sf) and sf > 0.0 and vr0[ci] > 0.0):
                continue
            nv = float(vw[-1, ci])
            if math.isfinite(nv) and nv > 0.0:
                xs.append(math.log(sf))
                ys.append(math.log(nv / vr0[ci]))
        corr_v = float(np.corrcoef(xs, ys)[0, 1])
        assert abs(corr_v) < 0.15, (
            f"US Y2K warmup volume still correlated with 2026 Yahoo splice factor: r={corr_v:+.4f}"
        )
        # Verify BKNG (2026 25:1 split) absent & PCLN (real 1999 Priceline) ~$116.6M (<1% of market)
        assert math.isnan(float(dvw[-1, tk_map["BKNG"]])), "BKNG must not leak 2026 Yahoo warmup"
        pcln_dv = float(dvw[-1, tk_map["PCLN"]])
        assert 50e6 < pcln_dv < 250e6, f"PCLN 1999-12-31 dvol unrealistic: {pcln_dv}"


# ---------------------------------------------------------------------------
# Pass-4 Script-Only Polish Tests (#2598 / #2600 / #2601: P2-1 & P2-2)
# ---------------------------------------------------------------------------


def test_pass4_p2_1_parquet_max_iso_date_strict_validation(tmp_path: Path) -> None:
    """Reject whitespace, garbage suffixes, impossible dates, binary/bad types & decode dicts."""
    bad_cases: list[tuple[str, pa.Array, bool, str]] = [
        (
            "lead_space_stats",
            pa.array(["1999-12-31", "2000-01-03", " 2025-06-01"], type=pa.string()),
            True,
            r"Whitespace-padded date string",
        ),
        (
            "lead_space_nostats",
            pa.array(["1999-12-31", " 2025-06-01"], type=pa.large_string()),
            False,
            r"Whitespace-padded date string",
        ),
        (
            "lead_tab",
            pa.array(["1999-12-31", "\t2025-06-01"], type=pa.string()),
            True,
            r"Whitespace-padded date string",
        ),
        (
            "trail_space",
            pa.array(["1999-12-31", "2000-01-03 "], type=pa.string()),
            True,
            r"Whitespace-padded date string",
        ),
        (
            "trail_newline",
            pa.array(["1999-12-31", "2000-01-03\n"], type=pa.string()),
            True,
            r"Whitespace-padded date string",
        ),
        (
            "nbsp_prefix",
            pa.array(["1999-12-31", "\u00a02025-06-01"], type=pa.string()),
            True,
            r"Whitespace-padded|Malformed ISO date string",
        ),
        (
            "trail_garbage",
            pa.array(["1999-12-31", "2023-12-31_GARBAGE"], type=pa.string()),
            True,
            r"Malformed ISO date string",
        ),
        (
            "empty_str",
            pa.array(["1999-12-31", ""], type=pa.string()),
            True,
            r"Empty date string",
        ),
        (
            "impossible_feb31",
            pa.array(["1999-12-31", "2023-02-31"], type=pa.string()),
            True,
            r"Invalid calendar date|day is out of range|Expected ISO date",
        ),
        (
            "dict_padded",
            pa.array(["1999-12-31", " 2025-06-01"], type=pa.string()).dictionary_encode(),
            True,
            r"Whitespace-padded date string",
        ),
        (
            "binary_col",
            pa.array([b"1999-12-31", b" 2025-06-01"], type=pa.binary()),
            True,
            r"Unsupported date column dtype",
        ),
        (
            "dict_binary_col",
            pa.array([b"1999-12-31"], type=pa.binary()).dictionary_encode(),
            True,
            r"Unsupported date column dtype",
        ),
        (
            "int_col",
            pa.array([19991231, 20000103], type=pa.int64()),
            True,
            r"Unsupported date column dtype",
        ),
    ]
    for name, arr, w_stats, pat in bad_cases:
        p = tmp_path / f"{name}.parquet"
        pq.write_table(pa.table({"date": arr}), p, write_statistics=w_stats)
        with pytest.raises(ValueError, match=pat):
            enc._parquet_max_iso_date(p, "date")

    # End-to-end: _load_us_y2k_warmup_arrays rejects whitespace-masked Mode-B date in archive
    bad_wiki = tmp_path / "wiki_ws_leak.parquet"
    pq.write_table(
        pa.table(
            {
                "symbol": pa.array(["AAA", "AAA", "AAA"], type=pa.string()),
                "date": pa.array(["1999-12-31", "2000-01-03", " 2025-06-01"], type=pa.string()),
                "open": [10.0, 10.0, 10.0],
                "high": [11.0, 11.0, 11.0],
                "low": [9.0, 9.0, 9.0],
                "close": [10.5, 10.5, 10.5],
                "volume": [100.0, 100.0, 100.0],
                "adj_open": [10.0, 10.0, 10.0],
                "adj_high": [11.0, 11.0, 11.0],
                "adj_low": [9.0, 9.0, 9.0],
                "adj_close": [10.5, 10.5, 10.5],
                "adj_volume": [100.0, 100.0, 100.0],
            }
        ),
        bad_wiki,
    )
    with pytest.raises(ValueError, match=r"Whitespace-padded date string"):
        enc._load_us_y2k_warmup_arrays(
            bad_wiki,
            None,
            {"AAA": 0},
            1,
            panel_day0_open_adj=np.array([10.0], dtype=np.float32),
            panel_day0_close_adj=np.array([10.5], dtype=np.float32),
            panel_day0_vol_raw=np.array([100.0], dtype=np.float32),
            base_tickers_cutoff=1,
        )

    # Valid dict-encoded string, unused poisoned dict entry, date32, and tz-aware UTC conversion
    dict_ok = pa.DictionaryArray.from_arrays(
        pa.array([0, 1, None], type=pa.int32()),
        pa.array(["1999-12-31", "2018-03-27", " 2099-01-01"], type=pa.string()),
    )
    p_dict = tmp_path / "dict_ok.parquet"
    pq.write_table(pa.table({"date": dict_ok}), p_dict, write_statistics=False)
    assert enc._parquet_max_iso_date(p_dict, "date") == "2018-03-27", (
        "valid dict-encoded string date failed (unused dict entry must not fail)"
    )

    p_d32 = tmp_path / "date32_ok.parquet"
    pq.write_table(
        pa.table({"date": pa.array([dt.date(1999, 12, 31), None, dt.date(2017, 11, 10)])}),
        p_d32,
        write_statistics=False,
    )
    assert enc._parquet_max_iso_date(p_d32, "date") == "2017-11-10", "date32 max mismatch"

    # Timezone-aware 2023-12-31T23:00-05:00 == 2024-01-01T04:00Z MUST report 2024-01-01!
    ny_tz = dt.timezone(dt.timedelta(hours=-5))
    ts_utc_cross = pa.array(
        [dt.datetime(2023, 12, 31, 23, 0, tzinfo=ny_tz)],
        type=pa.timestamp("us", tz="America/New_York"),
    )
    p_tz = tmp_path / "ts_tz.parquet"
    pq.write_table(pa.table({"date": ts_utc_cross}), p_tz)
    assert enc._parquet_max_iso_date(p_tz, "date") == "2024-01-01", (
        "tz-aware timestamp crossing midnight UTC must normalize to UTC date"
    )


def test_pass4_p2_2_apply_inverse_ledger_clears_null_on_float_and_uint() -> None:
    """Inverse ledger clears null bit for float64/float32/uint64/uint32 & keeps >2**63 uint64."""

    def _mk_ledger(label: str, row_idx: int, vdt: str, obits: int, orig_v: float) -> pa.Table:
        return pa.table(
            {
                "source_file": pa.array([label], type=pa.large_string()),
                "entity_id": pa.array(["AAA"], type=pa.large_string()),
                "col_idx": pa.array([4], type=pa.int32()),
                "row_idx": pa.array([row_idx], type=pa.int64()),
                "ts_ns": pa.array([0], type=pa.int64()),
                "field": pa.array(["volume"], type=pa.large_string()),
                "value_dtype": pa.array([vdt], type=pa.large_string()),
                "orig_value": pa.array([orig_v], type=pa.float64()),
                "repaired_value": pa.array([0.0], type=pa.float64()),
                "orig_bits_u64": pa.array([obits], type=pa.uint64()),
                "repaired_bits_u64": pa.array([0], type=pa.uint64()),
                "orig_str": pa.array([None], type=pa.large_string()),
                "repaired_str": pa.array([None], type=pa.large_string()),
                "flag_code": pa.array([1], type=pa.uint16()),
                "flag_names": pa.array(["TEST"], type=pa.large_string()),
            },
            schema=enc.CELL_LEDGER_SCHEMA,
        )

    # 1. Nullable float64: [10.0, None, None] restoring -5.0 at row 1 -> [10.0, -5.0, None]
    t_f64 = pa.table({"volume": pa.array([10.0, None, None], type=pa.float64())})
    l_f64 = _mk_ledger("f64", 1, "float64", enc._f64_bits(-5.0), -5.0)
    r_f64 = enc.apply_inverse_parquet_ledger(t_f64, l_f64, source_label="f64")
    assert r_f64["volume"].to_pylist() == [10.0, -5.0, None], (
        f"float64 null bit not cleared: {r_f64['volume'].to_pylist()}"
    )
    assert r_f64["volume"].null_count == 1, "untouched float64 null lost"

    # 2. Nullable float32: [10.0, None, None] restoring -2.5 at row 1 -> [10.0, -2.5, None]
    t_f32 = pa.table({"volume": pa.array([10.0, None, None], type=pa.float32())})
    l_f32 = _mk_ledger("f32", 1, "float32", enc._f32_bits(np.float32(-2.5)), -2.5)
    r_f32 = enc.apply_inverse_parquet_ledger(t_f32, l_f32, source_label="f32")
    assert r_f32["volume"].type == pa.float32(), f"float32 dtype mutated: {r_f32['volume'].type}"
    assert r_f32["volume"].to_pylist() == [10.0, -2.5, None], (
        f"float32 null bit not cleared: {r_f32['volume'].to_pylist()}"
    )

    # 3. Nullable uint64 with high bit >= 2**63 (must NOT sign-wrap via int64!)
    hi_u64 = (1 << 63) + 123456789
    keep_u64 = (1 << 62) + 19
    t_u64 = pa.table({"volume": pa.array([keep_u64, None, None], type=pa.uint64())})
    l_u64 = _mk_ledger("u64", 1, "uint64", hi_u64, float(hi_u64))
    r_u64 = enc.apply_inverse_parquet_ledger(t_u64, l_u64, source_label="u64")
    assert r_u64["volume"].type == pa.uint64(), f"uint64 dtype mutated: {r_u64['volume'].type}"
    assert r_u64["volume"].to_pylist() == [keep_u64, hi_u64, None], (
        f"uint64 high-bit restore mismatch: {r_u64['volume'].to_pylist()}"
    )

    # 4. Nullable uint32
    max_u32 = (1 << 32) - 1
    t_u32 = pa.table({"volume": pa.array([7, None, None], type=pa.uint32())})
    l_u32 = _mk_ledger("u32", 1, "uint32", max_u32, float(max_u32))
    r_u32 = enc.apply_inverse_parquet_ledger(t_u32, l_u32, source_label="u32")
    assert r_u32["volume"].type == pa.uint32(), f"uint32 dtype mutated: {r_u32['volume'].type}"
    assert r_u32["volume"].to_pylist() == [7, max_u32, None], (
        f"uint32 restore mismatch: {r_u32['volume'].to_pylist()}"
    )

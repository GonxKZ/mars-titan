"""Exhaustive Hypothesis Property-Based Tests for Master v10 Dual-Era & News/Intraday Stack."""

from __future__ import annotations

import datetime
import math

import numpy as np
import pandas as pd
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.data.dual_complete_datasets_v10 import ChainedContinuousSessionSequence
from mars_titan.data.financial_news_lake_v10 import (
    assign_causal_effective_session,
    score_financial_headline_cn,
    score_financial_headline_en,
)
from mars_titan.data.hierarchical_news_sector_engine_v10 import (
    CANONICAL_SECTORS,
    _lag_ym_by_1_month,
    classify_headline_multilevel,
    compute_leave_one_out_sector_spillover,
)
from mars_titan.data.master_multimodal_fusion_v10_sota import (
    causal_cross_sectional_zscore_2d,
    causal_expanding_zscore_1d,
    compute_causal_sector_policy_betas,
    smooth_bound_fp32,
)
from mars_titan.data.multiframe_market_harvester_v10 import (
    aggregate_intraday_timeframes,
    classify_sessions_and_buckets,
    compute_daily_intraday_microstructure,
    sanitize_and_dedupe_1m,
)


@settings(max_examples=120, deadline=None)
@given(
    vals=st.lists(
        st.one_of(
            st.floats(min_value=-1e12, max_value=1e12, allow_nan=False, allow_infinity=False),
            st.just(float("nan")),
            st.just(float("inf")),
            st.just(float("-inf")),
        ),
        min_size=1,
        max_size=80,
    ),
    limit=st.floats(min_value=1.0, max_value=16.0, allow_nan=False, allow_infinity=False),
)
def test_prop_smooth_bound_strict_invariants(vals: list[float], limit: float) -> None:
    arr = np.asarray(vals, dtype=np.float64)
    out = smooth_bound_fp32(arr, limit=limit)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    # Smooth tanh stays <= limit and strictly preserves sign/odd symmetry on finite inputs
    assert float(np.max(np.abs(out))) <= float(limit) + 1e-5
    fin = np.isfinite(arr) & (np.abs(arr) < 1e6)
    if np.any(fin):
        neg_out = smooth_bound_fp32(-arr[fin], limit=limit)
        np.testing.assert_allclose(neg_out, -out[fin], atol=1e-5)
        order = np.argsort(arr[fin])
        sorted_out = out[fin][order]
        assert np.all(np.diff(sorted_out) >= -1e-5)


@settings(max_examples=80, deadline=None)
@given(
    n=st.integers(min_value=25, max_value=90),
    seed=st.integers(min_value=0, max_value=100_000),
    shock_mag=st.floats(min_value=10.0, max_value=1e5, allow_nan=False, allow_infinity=False),
)
def test_prop_causal_expanding_zscore_zero_lookahead(n: int, seed: int, shock_mag: float) -> None:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 2.0, size=n)
    cut = n // 2
    x_perturbed = x.copy()
    x_perturbed[cut + 1 :] += shock_mag

    z_orig = causal_expanding_zscore_1d(x, min_obs=10, limit=8.0)
    z_pert = causal_expanding_zscore_1d(x_perturbed, min_obs=10, limit=8.0)
    assert np.all(np.isfinite(z_orig))
    assert float(np.max(np.abs(z_orig))) <= 8.0
    # Strict causal invariance: prefix [0..cut] MUST be bit-exact untouched!
    np.testing.assert_array_equal(z_orig[: cut + 1], z_pert[: cut + 1])


@settings(max_examples=80, deadline=None)
@given(
    t_len=st.integers(min_value=3, max_value=15),
    n_a=st.integers(min_value=4, max_value=20),
    seed=st.integers(min_value=0, max_value=100_000),
)
def test_prop_cross_sectional_zscore_mask_and_permutation(t_len: int, n_a: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    mat = rng.normal(5.0, 3.0, size=(t_len, n_a)).astype(np.float32)
    mask = rng.random((t_len, n_a)) > 0.35
    out = causal_cross_sectional_zscore_2d(mat, mask, limit=8.0)
    assert np.all(np.isfinite(out))
    # Unobserved entries MUST be strictly 0.0
    assert np.all(out[~mask] == 0.0)
    # Asset permutation equivariance
    perm = rng.permutation(n_a)
    out_p = causal_cross_sectional_zscore_2d(mat[:, perm], mask[:, perm], limit=8.0)
    np.testing.assert_allclose(out_p, out[:, perm], atol=1e-5)


@settings(max_examples=50, deadline=None)
@given(
    t_len=st.integers(min_value=70, max_value=130),
    n_sec=st.integers(min_value=2, max_value=5),
    n_pol=st.integers(min_value=1, max_value=3),
    seed=st.integers(min_value=0, max_value=100_000),
)
def test_prop_causal_sector_policy_betas_zero_future_leak(
    t_len: int, n_sec: int, n_pol: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0, 0.02, size=(t_len, n_sec))
    pol = rng.normal(0.0, 1.0, size=(t_len, n_pol))
    cut = t_len // 2

    ret_fut = ret.copy()
    pol_fut = pol.copy()
    ret_fut[cut + 1 :] += 50.0
    pol_fut[cut + 1 :] -= 50.0

    imp1 = compute_causal_sector_policy_betas(ret, pol, window=30, min_obs=15)
    imp2 = compute_causal_sector_policy_betas(ret_fut, pol_fut, window=30, min_obs=15)
    assert imp1.shape == (t_len, n_sec, n_pol)
    assert np.all(np.isfinite(imp1))
    assert float(np.max(np.abs(imp1))) <= 8.0
    # Strict causal invariance: future shocks MUST cause 0.0 change on [0..cut]!
    np.testing.assert_array_equal(imp1[: cut + 1], imp2[: cut + 1])


@settings(max_examples=60, deadline=None)
@given(
    n_bars=st.integers(min_value=2, max_value=45),
    market=st.sampled_from(["US", "CN"]),
    seed=st.integers(min_value=0, max_value=100_000),
)
def test_prop_intraday_aggregation_ohlc_and_volume_conservation(
    n_bars: int, market: str, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    # Generate real RTH minute timestamps for either US (ET) or CN (CST)
    if market == "US":
        base = pd.Timestamp("2023-06-15 13:30:00", tz="UTC")  # 09:30 EDT
        offsets = np.sort(rng.choice(np.arange(0, 390), size=n_bars, replace=False))
    else:
        base = pd.Timestamp("2023-06-15 01:31:00", tz="UTC")  # 09:31 CST
        valid_offsets = np.concatenate([np.arange(0, 120), np.arange(210, 330)])
        offsets = np.sort(rng.choice(valid_offsets, size=n_bars, replace=False))

    closes = np.exp(np.cumsum(rng.normal(0.0, 0.002, size=n_bars))) * 100.0
    opens = closes * np.exp(rng.normal(0.0, 0.001, size=n_bars))
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.0, 0.005, size=n_bars))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.0, 0.005, size=n_bars))
    vols = rng.uniform(10.0, 1e5, size=n_bars)

    df = pd.DataFrame(
        {
            "ticker": ["SYM"] * n_bars,
            "timestamp_utc": [base + pd.Timedelta(minutes=int(m)) for m in offsets],
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        }
    )
    san = sanitize_and_dedupe_1m(df)
    cls = classify_sessions_and_buckets(san, market=market)
    tfs = aggregate_intraday_timeframes(cls, market=market)

    rth_vol_total = float(cls.loc[cls["session_type"] == 0, "volume"].sum())
    rth_n_total = int((cls["session_type"] == 0).sum())
    for tf, tdf in tfs.items():
        assert (tdf["n_bars_1m"] >= 1).all(), f"Synthetic empty bar emitted in {tf}!"
        assert int(tdf["n_bars_1m"].sum()) == rth_n_total
        assert math.isclose(float(tdf["volume"].sum()), rth_vol_total, rel_tol=1e-6, abs_tol=1e-4)
        assert (tdf["high"] + 1e-9 >= np.maximum(tdf["open"], tdf["close"])).all()
        assert (tdf["low"] - 1e-9 <= np.minimum(tdf["open"], tdf["close"])).all()
        assert (tdf["low"] > 0.0).all()

    mic = compute_daily_intraday_microstructure(cls, tfs["5m"])
    assert len(mic) == 1
    row = mic.iloc[0]
    if len(tfs["5m"]) >= 2:
        assert float(row["rv_5m"]) >= 0.0
    else:
        assert pd.isna(row["rv_5m"])
    assert 0.0 <= float(row["ext_volume_share"]) <= 1.0 + 1e-9
    assert float(row["intraday_hl_log_range"]) >= 0.0
    assert np.isfinite(float(row["raw_rth_vwap"]))


@settings(max_examples=120, deadline=None)
@given(
    year=st.integers(min_value=2000, max_value=2023),
    month=st.integers(min_value=1, max_value=12),
    day=st.integers(min_value=1, max_value=28),
    hour=st.integers(min_value=0, max_value=23),
    minute=st.integers(min_value=0, max_value=59),
    market=st.sampled_from(["US", "CN"]),
)
def test_prop_after_hours_and_weekend_causal_shift(
    year: int, month: int, day: int, hour: int, minute: int, market: str
) -> None:
    ts = pd.Timestamp(year=year, month=month, day=day, hour=hour, minute=minute, tz="UTC")
    eff_s, bkt_s = assign_causal_effective_session(pd.Series([ts]), market=market)
    eff_d = datetime.date.fromisoformat(str(eff_s.iloc[0]))
    bkt = str(bkt_s.iloc[0])

    # Effective trading session MUST ALWAYS be a weekday (Mon..Fri)
    assert eff_d.weekday() < 5
    tz_name = "America/New_York" if market == "US" else "Asia/Shanghai"
    loc = ts.tz_convert(tz_name)
    loc_d = loc.date()
    if bkt in ("post", "weekend"):
        assert eff_d > loc_d
    else:
        assert eff_d == loc_d


@settings(max_examples=80, deadline=None)
@given(
    n_stocks=st.integers(min_value=3, max_value=18),
    seed=st.integers(min_value=0, max_value=100_000),
    self_shock=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
)
def test_prop_leave_one_out_strict_self_and_sector_isolation(
    n_stocks: int, seed: int, self_shock: float
) -> None:
    rng = np.random.default_rng(seed)
    tickers = [f"S{i}" for i in range(n_stocks)]
    sectors = [CANONICAL_SECTORS[int(rng.integers(0, 4))] for _ in range(n_stocks)]
    t2s = dict(zip(tickers, sectors, strict=True))

    df = pd.DataFrame(
        {
            "ticker": tickers,
            "effective_session_date": ["2023-05-10"] * n_stocks,
            "sentiment": rng.uniform(-1.0, 1.0, size=n_stocks),
            "n_articles": rng.integers(1, 15, size=n_stocks),
            "n_reg_alerts": rng.integers(0, 3, size=n_stocks),
        }
    )
    out1 = compute_leave_one_out_sector_spillover(df, t2s)

    # Perturb ONLY stock 0's own sentiment -> stock 0's own peer_sent_1d MUST NOT change!
    # AND stocks in DIFFERENT sectors from stock 0 MUST NOT change!
    df2 = df.copy()
    df2.loc[0, "sentiment"] = float(df2.loc[0, "sentiment"]) + self_shock
    out2 = compute_leave_one_out_sector_spillover(df2, t2s)

    assert float(out1.loc[0, "peer_sent_1d"]) == float(out2.loc[0, "peer_sent_1d"])
    assert int(out1.loc[0, "peer_news_count_1d"]) == int(out2.loc[0, "peer_news_count_1d"])
    sec0 = sectors[0]
    for i in range(1, n_stocks):
        if sectors[i] != sec0:
            assert float(out1.loc[i, "peer_sent_1d"]) == float(out2.loc[i, "peer_sent_1d"])


@settings(max_examples=100, deadline=None)
@given(
    year=st.integers(min_value=1900, max_value=2030),
    month=st.integers(min_value=1, max_value=12),
)
def test_prop_lag_ym_by_1_month_strictly_after_month(year: int, month: int) -> None:
    avail = _lag_ym_by_1_month(year, month)
    d_avail = datetime.date.fromisoformat(avail)
    assert d_avail.day == 1
    assert (d_avail.year, d_avail.month) > (year, month)
    if month == 12:
        assert d_avail.year == year + 1 and d_avail.month == 1
    else:
        assert d_avail.year == year and d_avail.month == month + 1


@settings(max_examples=100, deadline=None)
@given(text=st.text(min_size=0, max_size=200))
def test_prop_lexicon_and_multilevel_classifier_bounds(text: str) -> None:
    s_en = score_financial_headline_en(text)
    s_cn = score_financial_headline_cn(text)
    assert -1.0 <= s_en <= 1.0 and math.isfinite(s_en)
    assert -1.0 <= s_cn <= 1.0 and math.isfinite(s_cn)
    cls = classify_headline_multilevel(text)
    assert isinstance(cls["primary_event"], str)
    assert isinstance(cls["is_government_policy"], bool)
    assert isinstance(cls["is_sector_wire"], bool)


@settings(max_examples=80, deadline=None)
@given(
    n_pre=st.integers(min_value=0, max_value=25),
    n_mod=st.integers(min_value=1, max_value=25),
)
def test_prop_chained_continuous_sequence_matches_eager_list(n_pre: int, n_mod: int) -> None:
    pre = [{"day_int": torch.tensor(-100 + i)} for i in range(n_pre)]
    mod = [{"day_int": torch.tensor(10959 + i)} for i in range(n_mod)]
    eager = pre + mod
    chained = ChainedContinuousSessionSequence(pre, mod)
    assert len(chained) == len(eager)
    for i in range(-len(eager), len(eager)):
        assert int(chained[i]["day_int"]) == int(eager[i]["day_int"])
    assert [int(x["day_int"]) for x in chained[1:-1:2]] == [
        int(x["day_int"]) for x in eager[1:-1:2]
    ]

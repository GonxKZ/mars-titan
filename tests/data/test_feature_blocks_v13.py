"""Tests for the V13 launch feature blocks: lake alignment, quant-40 and century regime."""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mars_titan.data.crypto_context_v13 import (
    PRE_2024_EPOCH_DAY,
    SealViolationError,
    tickers_sha256,
    write_feature_block,
)
from mars_titan.data.obsessive_quant_financial_toolkit_v11 import (
    CRYPTO_NATIVE_CHANNEL_START,
    OBSESSIVE_QUANT_FEATURE_NAMES,
    compute_obsessive_quant_features_causal,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import materialize_feature_blocks_v13 as fb  # noqa: E402

EPOCH = datetime.date(1970, 1, 1)
XSEC_CHANNEL = OBSESSIVE_QUANT_FEATURE_NAMES.index("xsec_dispersion_entropy")
KYLE_CHANNEL = OBSESSIVE_QUANT_FEATURE_NAMES.index("kyle_lambda_proxy_21")
AMIHUD_CHANNEL = OBSESSIVE_QUANT_FEATURE_NAMES.index("amihud_illiquidity_21")
MACRO_KEYS = ("yield_curve_10y2y", "hy_credit_spread", "m2_yoy", "vix", "dxy_ret")


def _day(iso: str) -> int:
    return (datetime.date.fromisoformat(iso) - EPOCH).days


def _iso(day: int) -> str:
    return (EPOCH + datetime.timedelta(days=int(day))).isoformat()


def _weekdays(first_iso: str, last_iso: str) -> np.ndarray:
    days = np.arange(_day(first_iso), _day(last_iso) + 1, dtype=np.int64)
    return days[((days + 3) % 7) < 5]


def _ohlcv_panel(t_len: int, n_assets: int, seed: int) -> dict[str, np.ndarray]:
    """Random-walk OHLCV with late listings, delistings, holes and a partly missing VWAP."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0003, 0.02, size=(t_len, n_assets))
    close = 50.0 * np.exp(np.cumsum(rets, axis=0))
    open_ = close * np.exp(rng.normal(0.0, 0.004, size=(t_len, n_assets)))
    spread = np.abs(rng.normal(0.008, 0.004, size=(t_len, n_assets))) + 0.002
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    volume = np.exp(rng.normal(12.0, 0.8, size=(t_len, n_assets)))
    vwap = (high + low + close) / 3.0 * (1.0 + rng.normal(0.0, 0.001, size=(t_len, n_assets)))
    fields = {"open": open_, "high": high, "low": low, "close": close, "volume": volume}
    for j in range(n_assets):
        first = int(rng.integers(0, t_len // 3)) if j % 3 == 0 else 0
        last = int(rng.integers(2 * t_len // 3, t_len)) if j % 5 == 0 else t_len
        for arr in (*fields.values(), vwap):
            arr[:first, j] = np.nan
            arr[last:, j] = np.nan
    holes = rng.random((t_len, n_assets)) < 0.01
    for arr in (*fields.values(), vwap):
        arr[holes] = np.nan
    vwap[rng.random((t_len, n_assets)) < 0.2] = np.nan
    return {**fields, "vwap": vwap}


def _macro(t_len: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = {key: rng.normal(0.0, 1.0, size=t_len) for key in MACRO_KEYS}
    out["vix"][:40] = np.nan  # a series that starts late
    return out


# ---------------------------------------------------------------------------
# Lake alignment and seal
# ---------------------------------------------------------------------------


def _write_year(lake_dir: Path, year: int, rows: list[dict[str, object]]) -> None:
    lake_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), lake_dir / f"{year}.parquet")


def _lake_row(
    iso: str, ticker: str, close: float, *, intraday: bool = True, **over: object
) -> dict:
    row: dict[str, object] = {
        "session_date": iso,
        "ticker": ticker,
        "open": close * 0.99,
        "high": close * 1.02,
        "low": close * 0.97,
        "close": close,
        "volume": 1000.0 + close,
        "is_post_2023_extension": False,
        "raw_rth_close": close * 4.0 if intraday else float("nan"),
        "raw_rth_vwap": close * 4.0 * 1.01 if intraday else float("nan"),
        "has_intraday": intraday,
    }
    row.update(over)
    return row


def _write_master_index(path: Path, market: str, sessions: np.ndarray, tickers: list[str]) -> None:
    np.savez(
        path,
        session_dates=np.array([_iso(d) for d in sessions]),
        session_epochs=sessions.astype(np.int32),
        tickers=np.array(tickers),
        market=np.array(market),
        dataset_sha256=np.array("0" * 64),
    )


def test_master_index_loader_checks_market_calendar_and_seal(tmp_path: Path) -> None:
    sessions = _weekdays("2022-12-26", "2023-01-06")
    path = tmp_path / "universe_index_US.npz"
    _write_master_index(path, "US", sessions, ["AAA", "BBB"])
    index = fb.load_master_index(path, "US")
    assert index.market == "US" and index.tickers == ("AAA", "BBB")
    assert index.session_epochs.dtype == np.int64
    assert np.array_equal(index.session_epochs, sessions)
    with pytest.raises(ValueError, match="market"):
        fb.load_master_index(path, "CN")

    sealed = tmp_path / "universe_index_sealed.npz"
    _write_master_index(sealed, "US", _weekdays("2023-12-27", "2024-01-03"), ["AAA"])
    with pytest.raises(SealViolationError):
        fb.load_master_index(sealed, "US")


def test_lake_loader_aligns_to_master_index_and_never_opens_post_2023_files(
    tmp_path: Path,
) -> None:
    lake = tmp_path / "US" / "1d"
    sessions = _weekdays("2022-12-26", "2023-01-06")
    tickers = ["AAA", "BBB", "CCC", "DDD"]
    rows_2022: list[dict[str, object]] = []
    rows_2023: list[dict[str, object]] = []
    expected: dict[tuple[int, int], float] = {}
    for t, day in enumerate(sessions.tolist()):
        for n, tk in enumerate(tickers[:3]):
            if tk == "CCC" and t % 2 == 0:
                continue  # CCC trades every other session
            close = 10.0 * (n + 1) + 0.25 * t
            row = _lake_row(_iso(day), tk, close, intraday=(tk != "BBB"))
            (rows_2022 if _iso(day) < "2023-01-01" else rows_2023).append(row)
            expected[(t, n)] = close
    rows_2023.append(_lake_row("2023-01-03", "ZZZ", 77.0))  # ticker outside the master universe
    rows_2022.append(_lake_row("2022-12-25", "AAA", 55.0))  # a date that is not a master session
    _write_year(lake, 2022, rows_2022)
    _write_year(lake, 2023, rows_2023)
    (lake / "2024.parquet").write_bytes(b"sealed: opening this file must fail the test")
    (lake / "2025.parquet").write_bytes(b"sealed: opening this file must fail the test")

    assert [p.name for p in fb.lake_year_files_pre2024(lake)] == ["2022.parquet", "2023.parquet"]
    panel, stats = fb.load_lake_daily_panel(lake, sessions, tickers)
    assert set(panel) == {"open", "high", "low", "close", "volume", "vwap"}
    for arr in panel.values():
        assert arr.shape == (len(sessions), 4) and arr.dtype == np.float64
    for t in range(len(sessions)):
        for n in range(4):
            if (t, n) in expected:
                close = expected[(t, n)]
                assert panel["close"][t, n] == close
                assert panel["open"][t, n] == close * 0.99
                assert panel["volume"][t, n] == 1000.0 + close
                if tickers[n] == "BBB":  # no intraday tape: VWAP stays missing
                    assert np.isnan(panel["vwap"][t, n])
                else:  # raw VWAP rescaled to the adjusted price basis
                    np.testing.assert_allclose(panel["vwap"][t, n], close * 1.01, rtol=1e-12)
            else:
                assert all(np.isnan(panel[k][t, n]) for k in panel)
    assert stats["rows_outside_universe"] == 1
    assert stats["rows_outside_calendar"] == 1
    assert stats["rows_used"] == len(expected)
    assert stats["tickers_without_rows"] == ["DDD"]
    assert stats["max_session_date"] == "2023-01-06"
    assert sorted(stats["files"]) == ["2022.parquet", "2023.parquet"]


def test_lake_loader_fails_closed_on_seal_and_duplicates(tmp_path: Path) -> None:
    sessions = _weekdays("2023-12-25", "2023-12-29")
    tickers = ["AAA", "BBB"]

    leak = tmp_path / "leak" / "1d"
    _write_year(
        leak, 2023, [_lake_row("2023-12-28", "AAA", 9.0), _lake_row("2024-01-02", "AAA", 9.5)]
    )
    with pytest.raises(SealViolationError):
        fb.load_lake_daily_panel(leak, sessions, tickers)

    ext = tmp_path / "ext" / "1d"
    _write_year(ext, 2023, [_lake_row("2023-12-28", "AAA", 9.0, is_post_2023_extension=True)])
    with pytest.raises(SealViolationError):
        fb.load_lake_daily_panel(ext, sessions, tickers)

    dup = tmp_path / "dup" / "1d"
    _write_year(
        dup, 2023, [_lake_row("2023-12-28", "AAA", 9.0), _lake_row("2023-12-28", "AAA", 9.1)]
    )
    with pytest.raises(ValueError, match="duplicate"):
        fb.load_lake_daily_panel(dup, sessions, tickers)

    with pytest.raises(SealViolationError):
        fb.load_lake_daily_panel(tmp_path / "lake_holdout_2024" / "1d", sessions, tickers)
    with pytest.raises(SealViolationError):
        fb.load_lake_daily_panel(leak, np.array([PRE_2024_EPOCH_DAY]), tickers)


# ---------------------------------------------------------------------------
# Point-in-time alignment of external series
# ---------------------------------------------------------------------------


def test_daily_series_are_taken_strictly_before_the_session_date() -> None:
    obs = np.array([100, 101, 102, 105, 106, 120], dtype=np.int64)
    val = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    sessions = np.array([100, 101, 102, 103, 106, 107, 113, 114, 121], dtype=np.int64)
    got = fb.align_daily_strictly_before(obs, val, sessions, max_stale_days=7)
    # session 100: nothing dated < 100; 101 -> obs 100; 103 -> obs 102; 106 -> obs 105 (not 106);
    # 113 -> obs 106 is exactly 7 days old (kept); 114 -> 8 days old (masked); 121 -> obs 120.
    want = np.array([np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0, np.nan, 6.0])
    np.testing.assert_array_equal(got, want)

    mutated = val.copy()
    mutated[obs >= 106] = 1.0e9
    got_mut = fb.align_daily_strictly_before(obs, mutated, sessions, max_stale_days=7)
    past = sessions <= 106
    np.testing.assert_array_equal(got_mut[past], want[past])
    with pytest.raises(SealViolationError):
        fb.align_daily_strictly_before(
            np.array([PRE_2024_EPOCH_DAY]), np.array([1.0]), sessions, max_stale_days=7
        )


def test_monthly_series_wait_for_month_end_plus_release_lag() -> None:
    months = np.array([_day("2020-01-01"), _day("2020-02-01"), _day("2020-03-01")])
    val = np.array([10.0, 20.0, 30.0])
    sessions = _weekdays("2020-01-02", "2020-06-30")
    got = fb.align_monthly_after_release(
        months, val, sessions, release_lag_days=35, max_stale_days=62
    )
    first_jan = _day("2020-01-31") + 35  # 2020-03-06
    first_feb = _day("2020-02-29") + 35  # 2020-04-04 (a Saturday)
    first_mar = _day("2020-03-31") + 35  # 2020-05-05
    assert np.isnan(got[sessions < first_jan]).all()
    assert (got[(sessions >= first_jan) & (sessions < first_feb)] == 10.0).all()
    assert (got[(sessions >= first_feb) & (sessions < first_mar)] == 20.0).all()
    assert got[np.searchsorted(sessions, first_mar)] == 30.0
    # Nothing newer arrives: the March value is dropped once it is older than max_stale_days.
    assert np.isnan(got[sessions > first_mar + 62]).all()
    assert (got[(sessions >= first_mar) & (sessions <= first_mar + 62)] == 30.0).all()


# ---------------------------------------------------------------------------
# Quant-40 block
# ---------------------------------------------------------------------------


def test_equal_weight_benchmark_is_the_mean_log_return_of_valid_pairs() -> None:
    close = np.array(
        [[10.0, 5.0, np.nan], [11.0, np.nan, 2.0], [12.1, 6.0, 2.2], [np.nan, 6.6, 2.42]],
        dtype=np.float64,
    )
    level, n_valid = fb.equal_weight_benchmark(close)
    np.testing.assert_array_equal(n_valid, np.array([0, 1, 2, 2]))
    steps = np.array([0.0, np.log(1.1), np.log(1.1), np.log(1.1)])
    np.testing.assert_allclose(level, np.exp(np.cumsum(steps)), rtol=1e-12)


def test_quant40_equals_the_unchunked_engine_with_its_default_market_proxy() -> None:
    panel = _ohlcv_panel(420, 23, seed=3)
    macro = _macro(420, seed=4)
    feats, mask = fb.compute_quant40(panel, market="US", macro=macro, asset_chunk=6)
    # The engine is fed with every asset rebased to 100 at its first close (traded value kept).
    rebased = fb.rebase_panel_to_first_close(panel)
    ohlc = (rebased["open"], rebased["high"], rebased["low"], rebased["close"])
    ref = compute_obsessive_quant_features_causal(
        *ohlc, rebased["volume"], market="US", vwap=rebased["vwap"], macro_features=macro
    )
    assert feats.dtype == np.float32 and mask.dtype == np.uint8
    assert feats.shape == (420, 23, 40) == mask.shape
    # Sessions in which an asset has no bar belong to no cross-section: masked, exact zeros.
    active = np.isfinite(panel["close"])
    assert 0.02 < float((~active).mean()) < 0.5
    assert int(mask[~active].sum()) == 0 and float(np.abs(feats[~active]).max()) == 0.0
    assert int(ref.observed_mask[~active].sum()) > 0  # the raw engine keeps trailing values there
    rest = [j for j in range(40) if j != KYLE_CHANNEL]
    assert np.array_equal(mask[active][:, rest].astype(bool), ref.observed_mask[active][:, rest])
    assert np.array_equal(feats[active][:, XSEC_CHANNEL], ref.features[active][:, XSEC_CHANNEL])
    assert float(np.max(np.abs(feats[active][:, rest] - ref.features[active][:, rest]))) <= 1e-6
    # The order-flow impact channel is the same engine fed with volume in units of the asset's
    # own trailing mean, so that the level of back-adjusted share volume never enters.
    rel = compute_obsessive_quant_features_causal(
        *ohlc, fb.trailing_relative_volume(rebased["volume"]), market="US"
    )
    assert np.array_equal(feats[active][:, KYLE_CHANNEL], rel.features[active][:, KYLE_CHANNEL])
    assert np.array_equal(
        mask[active][:, KYLE_CHANNEL].astype(bool), rel.observed_mask[active][:, KYLE_CHANNEL]
    )
    assert int(mask[:, :, KYLE_CHANNEL].sum()) > 0.6 * 420 * 23
    # Honest masks: crypto-native channels stay off on equities, masked cells are exact zeros.
    assert int(mask[:, :, CRYPTO_NATIVE_CHANNEL_START:].sum()) == 0
    assert float(np.abs(feats[mask == 0]).max()) == 0.0
    assert np.isfinite(feats).all()
    assert int(mask[:, :, :CRYPTO_NATIVE_CHANNEL_START].sum()) > 0.5 * 420 * 23 * 34
    assert int(mask[:, :, 32:34].sum()) > 0  # macro channels are fed


def test_rebase_to_first_close_is_causal_and_removes_the_price_scale() -> None:
    panel = _ohlcv_panel(200, 9, seed=31)
    rebased = fb.rebase_panel_to_first_close(panel)
    assert set(rebased) == set(panel)
    close = panel["close"]
    for j in range(9):
        valid = np.nonzero(np.isfinite(close[:, j]))[0]
        first = int(valid[0])
        assert rebased["close"][first, j] == 100.0
        factor = 100.0 / close[first, j]
        np.testing.assert_allclose(
            rebased["high"][valid, j], panel["high"][valid, j] * factor, rtol=1e-13
        )
        # Traded value (price x volume) is what the asset actually traded: unchanged.
        both = np.isfinite(close[:, j]) & np.isfinite(panel["volume"][:, j])
        np.testing.assert_allclose(
            rebased["close"][both, j] * rebased["volume"][both, j],
            close[both, j] * panel["volume"][both, j],
            rtol=1e-12,
        )
        assert np.array_equal(np.isnan(rebased["close"][:, j]), np.isnan(close[:, j]))
    # The anchor is the first bar of the asset: later bars never change earlier rebased values.
    for keep in (150, 60):
        cut = fb.rebase_panel_to_first_close({k: v[:keep] for k, v in panel.items()})
        for name in panel:
            assert np.array_equal(cut[name], rebased[name][:keep], equal_nan=True), (keep, name)
    # Any constant rescaling of an asset (another adjustment basis) gives the same rebased panel.
    other = {k: v.copy() for k, v in panel.items()}
    for name in ("open", "high", "low", "close", "vwap"):
        other[name][:, ::2] *= 0.125
    other["volume"][:, ::2] *= 8.0
    again = fb.rebase_panel_to_first_close(other)
    for name in panel:
        assert np.array_equal(again[name], rebased[name], equal_nan=True), name
    empty = {k: np.full((5, 2), np.nan) for k in panel}
    assert all(np.isnan(v).all() for v in fb.rebase_panel_to_first_close(empty).values())


def test_trailing_relative_volume_is_point_in_time_under_later_splits() -> None:
    rng = np.random.default_rng(12)
    volume = np.exp(rng.normal(12.0, 0.7, size=(400, 3)))
    volume[:30, 1] = np.nan  # listed later
    volume[150:160, 2] = 0.0  # halted: zero volume is a real observation
    rel = fb.trailing_relative_volume(volume, window=252, min_bars=21)
    assert rel.shape == volume.shape
    assert np.isnan(rel[:20, 0]).all() and np.isfinite(rel[20:, 0]).all()
    assert np.isnan(rel[:50, 1]).all() and np.isfinite(rel[50, 1])
    for t, j in ((20, 0), (137, 0), (399, 0), (300, 1), (155, 2), (260, 2)):
        lo = max(0, t - 251)
        window = volume[lo : t + 1, j]
        want = volume[t, j] / np.nanmean(window)
        np.testing.assert_allclose(rel[t, j], want, rtol=1e-12)
    # A split after day 250 rescales every earlier back-adjusted volume by the same factor:
    # the relative volume of those earlier days must not move by a single bit.
    later_split = volume.copy()
    later_split[:250] *= 2.0
    again = fb.trailing_relative_volume(later_split, window=252, min_bars=21)
    assert np.array_equal(rel[:250], again[:250], equal_nan=True)
    assert np.array_equal(rel[:300], fb.trailing_relative_volume(volume[:300]), equal_nan=True)


def test_quant40_past_is_unchanged_when_history_is_back_adjusted_for_a_later_event() -> None:
    panel = _ohlcv_panel(300, 12, seed=15)
    event = 210  # bar of a later split or dividend; rows before it are "the past"
    base_f, base_m = fb.compute_quant40(panel, market="US", asset_chunk=5)

    # 2-for-1 split at the event bar: back-adjustment halves earlier prices, doubles volumes.
    split = {k: v.copy() for k, v in panel.items()}
    for key in ("open", "high", "low", "close", "vwap"):
        split[key][:event] *= 0.5
    split["volume"][:event] *= 2.0
    split_f, split_m = fb.compute_quant40(split, market="US", asset_chunk=5)
    # A power-of-two factor is exact in floating point: not a single bit of the past may move.
    assert np.array_equal(base_m[:event], split_m[:event])
    assert np.array_equal(base_f[:event], split_f[:event])
    # With plain back-adjusted share volume the engine's order-flow channel does move: the
    # volume level carries the later split, which is why the block does not feed it that way.
    ohlc = ("open", "high", "low", "close")
    plain_a = compute_obsessive_quant_features_causal(
        *(panel[k] for k in ohlc), panel["volume"], market="US"
    ).features[:event]
    plain_b = compute_obsessive_quant_features_causal(
        *(split[k] for k in ohlc), split["volume"], market="US"
    ).features[:event]
    assert float(np.max(np.abs(plain_a - plain_b)[:, :, KYLE_CHANNEL])) > 1e-3

    # 2% cash dividend at the event bar: earlier prices are scaled by 0.98, volumes untouched.
    dividend = {k: v.copy() for k, v in panel.items()}
    for key in ("open", "high", "low", "close", "vwap"):
        dividend[key][:event] *= 0.98
    div_f, div_m = fb.compute_quant40(dividend, market="US", asset_chunk=5)
    rest = [j for j in range(40) if j != AMIHUD_CHANNEL]
    assert np.array_equal(base_m[:event], div_m[:event])
    assert float(np.max(np.abs(base_f[:event][:, :, rest] - div_f[:event][:, :, rest]))) <= 2e-6
    # Known, bounded limit: dollar volume built from adjusted closes moves with the dividend
    # factor, so the Amihud level shifts by at most |log(0.98)|.
    amihud_shift = np.abs(base_f[:event, :, AMIHUD_CHANNEL] - div_f[:event, :, AMIHUD_CHANNEL])
    assert 0.0 < float(amihud_shift.max()) <= abs(np.log(0.98)) + 1e-6


def test_quant40_does_not_depend_on_asset_or_time_chunking() -> None:
    panel = _ohlcv_panel(300, 19, seed=5)
    macro = _macro(300, seed=6)
    base_f, base_m = fb.compute_quant40(
        panel, market="CN", macro=macro, asset_chunk=19, xsec_time_chunk=300
    )
    for asset_chunk, time_chunk in ((1, 300), (4, 7), (7, 64), (16, 1), (100, 129)):
        f, m = fb.compute_quant40(
            panel, market="CN", macro=macro, asset_chunk=asset_chunk, xsec_time_chunk=time_chunk
        )
        assert np.array_equal(base_f, f), (asset_chunk, time_chunk)
        assert np.array_equal(base_m, m), (asset_chunk, time_chunk)


def test_quant40_future_mutation_and_truncation_leave_the_past_bit_identical() -> None:
    t_len, cut = 260, 171
    panel = _ohlcv_panel(t_len, 14, seed=7)
    macro = _macro(t_len, seed=8)
    base_f, base_m = fb.compute_quant40(panel, market="US", macro=macro, asset_chunk=5)

    shocked = {k: v.copy() for k, v in panel.items()}
    for arr in shocked.values():
        arr[cut + 1 : cut + 12] = 1.0e12
        arr[cut + 12 : cut + 25] = np.nan
        arr[cut + 25 :] *= 7.5
    shocked_macro = {k: v.copy() for k, v in macro.items()}
    for arr in shocked_macro.values():
        arr[cut + 1 :] = 1.0e10
    mut_f, mut_m = fb.compute_quant40(shocked, market="US", macro=shocked_macro, asset_chunk=5)
    assert float(np.max(np.abs(base_f[: cut + 1] - mut_f[: cut + 1]))) == 0.0
    assert int(np.sum(base_m[: cut + 1] != mut_m[: cut + 1])) == 0
    assert float(np.max(np.abs(base_f[cut + 1 :] - mut_f[cut + 1 :]))) > 0.0

    for keep in (cut + 1, 97, 2):
        trunc_f, trunc_m = fb.compute_quant40(
            {k: v[:keep] for k, v in panel.items()},
            market="US",
            macro={k: v[:keep] for k, v in macro.items()},
            asset_chunk=5,
        )
        assert np.array_equal(base_f[:keep], trunc_f), keep
        assert np.array_equal(base_m[:keep], trunc_m), keep


def test_quant40_is_invariant_to_rescaling_price_and_inverse_volume_of_some_assets() -> None:
    """Price x k with volume / k (traded value unchanged) on a subset of assets changes nothing."""
    panel = _ohlcv_panel(320, 16, seed=21)
    macro = _macro(320, seed=22)
    base_f, base_m = fb.compute_quant40(panel, market="US", macro=macro, asset_chunk=5)
    for k in (7.0, 1.0 / 7.0, 2.0):
        scaled = {name: arr.copy() for name, arr in panel.items()}
        subset = np.arange(16) % 2 == 0
        for name in ("open", "high", "low", "close", "vwap"):
            scaled[name][:, subset] *= k
        scaled["volume"][:, subset] /= k
        f, m = fb.compute_quant40(scaled, market="US", macro=macro, asset_chunk=5)
        assert np.array_equal(base_m, m), k
        diff = np.abs(base_f - f)
        # Assets that were not rescaled do not notice it at all (no cross-asset channel moves).
        assert float(diff[:, ~subset].max()) == 0.0, k
        # Rescaled assets: every asset is rebased to 100 at its first close before the engine
        # sees it, so only float rounding is left (exactly nothing for a power of two).
        assert float(diff.max()) <= 2e-6, (k, float(diff.max()))
        if k == 2.0:
            assert float(diff.max()) == 0.0


def test_quant40_writes_into_caller_buffers_and_handles_empty_assets() -> None:
    panel = _ohlcv_panel(90, 6, seed=9)
    for arr in panel.values():
        arr[:, 2] = np.nan  # a ticker of the universe with no rows in the lake
    out_f = np.full((90, 6, 40), 7.0, dtype=np.float32)
    out_m = np.full((90, 6, 40), 9, dtype=np.uint8)
    f, m = fb.compute_quant40(
        panel, market="US", macro=None, asset_chunk=4, out_features=out_f, out_mask=out_m
    )
    assert f is out_f and m is out_m
    assert int(m[:, 2, :].sum()) == 0 and float(np.abs(f[:, 2, :]).max()) == 0.0
    assert int(m[:, :, 32:].sum()) == 0  # no macro supplied: masked, not invented
    assert set(np.unique(m).tolist()) <= {0, 1}
    with pytest.raises(ValueError, match="float32"):
        fb.compute_quant40(
            panel, market="US", out_features=out_f.astype(np.float64), out_mask=out_m
        )


# ---------------------------------------------------------------------------
# Century regime block
# ---------------------------------------------------------------------------


def _business_days(first_iso: str, n_days: int) -> np.ndarray:
    days = np.arange(_day(first_iso), _day(first_iso) + 2 * n_days + 10, dtype=np.int64)
    return days[((days + 3) % 7) < 5][:n_days]


def _month_starts(first_iso: str, last_iso: str) -> np.ndarray:
    first = np.datetime64(first_iso[:7], "M")
    last = np.datetime64(last_iso[:7], "M")
    return np.arange(first, last + np.timedelta64(1, "M")).astype("datetime64[D]").astype(np.int64)


def _century_sources(market: str, seed: int = 0, n_days: int = 700) -> dict[str, fb.DatedSeries]:
    rng = np.random.default_rng(seed)
    days = _business_days("1990-01-02", n_days)
    months = _month_starts("1988-01-01", _iso(int(days[-1])))

    def level(start: float, vol: float) -> np.ndarray:
        return start * np.exp(np.cumsum(rng.normal(0.0002, vol, size=n_days)))

    src: dict[str, fb.DatedSeries] = {
        "mkt_excess": fb.DatedSeries(days, rng.normal(0.0003, 0.01, size=n_days)),
        "rf_daily": fb.DatedSeries(days, np.full(n_days, 0.0002)),
        "rf_monthly": fb.DatedSeries(months, 0.004 + 0.001 * rng.random(months.size)),
        "vix": fb.DatedSeries(days, 18.0 * np.exp(rng.normal(0.0, 0.2, size=n_days))),
        "long_rate_10y": fb.DatedSeries(days, 6.0 + np.cumsum(rng.normal(0.0, 0.03, size=n_days))),
    }
    if market == "US":
        sp = level(350.0, 0.01)
        for key in ("smb", "hml", "mom", "st_rev", "lt_rev", "rmw", "cma"):
            src[key] = fb.DatedSeries(days, rng.normal(0.0, 0.004, size=n_days))
        src["sp500_close"] = fb.DatedSeries(days, sp)
        src["sp500_high"] = fb.DatedSeries(
            days, sp * (1.0 + np.abs(rng.normal(0.004, 0.002, n_days)))
        )
        src["sp500_low"] = fb.DatedSeries(
            days, sp * (1.0 - np.abs(rng.normal(0.004, 0.002, n_days)))
        )
        src["nasdaq_close"] = fb.DatedSeries(days, level(450.0, 0.013))
        src["russell2000_close"] = fb.DatedSeries(days, level(170.0, 0.012))
        src["long_rate_30y"] = fb.DatedSeries(days, src["long_rate_10y"].values + 0.4)
        src["long_rate_10y_monthly"] = fb.DatedSeries(
            months, 7.0 + rng.normal(0.0, 0.2, months.size)
        )
        src["cpi_monthly"] = fb.DatedSeries(
            months, 120.0 * np.exp(np.cumsum(np.full(months.size, 0.003)))
        )
    else:
        cn_days = days[rng.random(n_days) > 0.06]  # CN holidays: its own, sparser calendar
        sse = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, size=cn_days.size)))
        src["sse_close"] = fb.DatedSeries(cn_days, sse)
        src["sse_high"] = fb.DatedSeries(cn_days, sse * 1.012)
        src["sse_low"] = fb.DatedSeries(cn_days, sse * 0.991)
        src["sse_amount"] = fb.DatedSeries(cn_days, np.exp(rng.normal(20.0, 0.5, cn_days.size)))
        src["szse_close"] = fb.DatedSeries(
            cn_days, 900.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.022, size=cn_days.size)))
        )
    return src


def _sessions_for(market: str, src: dict[str, fb.DatedSeries]) -> np.ndarray:
    key = "mkt_excess" if market == "US" else "sse_close"
    return src[key].epochs[5:].copy()


def _shock(src: dict[str, fb.DatedSeries], from_day: int) -> dict[str, fb.DatedSeries]:
    out = {}
    for key, series in src.items():
        values = series.values.copy()
        future = series.epochs >= from_day
        values[future] = values[future] * 3.0 + 5.0
        out[key] = fb.DatedSeries(series.epochs, values)
    return out


def _truncate(src: dict[str, fb.DatedSeries], before_day: int) -> dict[str, fb.DatedSeries]:
    return {
        key: fb.DatedSeries(s.epochs[s.epochs < before_day], s.values[s.epochs < before_day])
        for key, s in src.items()
    }


def test_century_regime_names_are_new_and_do_not_duplicate_the_century_panel() -> None:
    from mars_titan.data.master_multimodal_fusion_v10_sota import V10_REGIME_NAMES

    already_there = set(V10_REGIME_NAMES) | {
        "ret_1d",
        "mom_5d",
        "mom_21d",
        "mom_63d",
        "mom_252d",
        "vol_21d",
        "vol_63d",
        "century_shiller_cape_z",
        "century_credit_spread_baa_aaa_z",
    }
    for market in ("US", "CN"):
        names = fb.century_regime_feature_names(market)
        every = fb.century_regime_feature_names(market, include_historical_only=True)
        assert len(set(names)) == len(names) >= 20
        assert not (set(every) & already_there)
        joined = " ".join(every)
        for banned in ("cape", "baa", "epu", "gpr", "ind49"):  # already built by the v10 panel
            assert banned not in joined
        # Channels whose source stops at the historical cut are left out by default, so no
        # channel of the block disappears when the modern sessions begin.
        dropped = set(every) - set(names)
        assert dropped == set(fb.CENTURY_HISTORICAL_ONLY[market]) and dropped
        assert [n for n in every if n not in dropped] == list(names)
    assert any(n.endswith("_prev") for n in fb.century_regime_feature_names("CN"))


def test_century_regime_values_match_bruteforce_us() -> None:
    src = _century_sources("US", seed=1)
    sessions = _sessions_for("US", src)
    feats, mask = fb.compute_century_regime("US", sessions, src)
    names = fb.century_regime_feature_names("US")
    col = {n: i for i, n in enumerate(names)}
    assert feats.shape == (sessions.size, len(names)) == mask.shape
    assert feats.dtype == np.float32 and mask.dtype == np.uint8
    assert np.isfinite(feats).all() and float(np.abs(feats[mask == 0]).max()) == 0.0

    days = src["mkt_excess"].epochs
    log_ret = np.log1p(src["mkt_excess"].values + src["rf_daily"].values)
    level = np.cumsum(log_ret)
    for t in (300, 451, sessions.size - 1):
        i = int(np.searchsorted(days, sessions[t]))
        assert days[i] == sessions[t]
        want = {
            "us_mkt_ret_1d": log_ret[i],
            "us_mkt_ret_21d": log_ret[i - 20 : i + 1].sum(),
            "us_mkt_ret_252d": log_ret[i - 251 : i + 1].sum(),
            "us_mkt_vol_21d": np.std(log_ret[i - 20 : i + 1], ddof=1) * np.sqrt(252.0),
            "us_mkt_drawdown_252d": level[i] - level[i - 251 : i + 1].max(),
            "us_mkt_drawdown_expanding": level[i] - level[: i + 1].max(),
            "us_mkt_ma200_gap": level[i] - level[i - 199 : i + 1].mean(),
            "us_smb_ret_63d": src["smb"].values[i - 62 : i + 1].sum(),
            # VIX and yields settle after the cash close: the print of the previous day is used.
            "us_vix_log_level": np.log(src["vix"].values[i - 1] / 20.0),
            "us_long_rate_10y_level": src["long_rate_10y"].values[i - 1] / 100.0,
            "us_curve_30y_10y": 0.4 / 100.0,
        }
        for name, value in want.items():
            assert mask[t, col[name]] == 1, name
            np.testing.assert_allclose(feats[t, col[name]], value, rtol=2e-5, atol=1e-7)
        month = np.datetime64(_iso(int(sessions[t]))[:7], "M")
        m_idx = int(
            np.searchsorted(src["rf_monthly"].epochs, month.astype("datetime64[D]").astype(int))
        )
        short = src["rf_monthly"].values[m_idx] * 12.0
        np.testing.assert_allclose(feats[t, col["us_short_rate_level"]], short, rtol=1e-6)
        np.testing.assert_allclose(
            feats[t, col["us_term_spread_10y_short"]],
            src["long_rate_10y"].values[i - 1] / 100.0 - short,
            rtol=1e-4,
            atol=1e-7,
        )
        # CPI grows 0.3% a month: 12-month inflation is constant once it is published.
        np.testing.assert_allclose(
            feats[t, col["us_inflation_yoy"]], np.exp(0.036) - 1.0, rtol=1e-5
        )
    # Full windows only: nothing is reported before a window has all of its observations.
    assert int(mask[:240, col["us_mkt_ret_252d"]].sum()) == 0
    assert mask[0, col["us_mkt_ret_1d"]] == 1 and mask[0, col["us_mkt_ret_21d"]] == 0


@pytest.mark.parametrize("market", ["US", "CN"])
def test_century_regime_future_mutation_and_truncation_leave_the_past_identical(
    market: str,
) -> None:
    src = _century_sources(market, seed=2)
    sessions = _sessions_for(market, src)
    cut = int(sessions[430])
    base_f, base_m = fb.compute_century_regime(market, sessions, src)
    past = sessions <= cut
    for other in (_shock(src, cut + 1), _truncate(src, cut + 1)):
        f, m = fb.compute_century_regime(market, sessions, other)
        assert float(np.max(np.abs(base_f[past] - f[past]))) == 0.0
        assert int(np.sum(base_m[past] != m[past])) == 0
    # Once a daily source stops, sessions more than 7 days later are masked, never carried on.
    _, trunc_m = fb.compute_century_regime(market, sessions, _truncate(src, cut + 1))
    names = fb.century_regime_feature_names(market)
    daily = (
        ("us_mkt_ret_1d", "us_vix_log_level", "us_curve_30y_10y")
        if market == "US"
        else (
            "cn_sse_ret_1d",
            "us_mkt_ret_1d_prev",
            "us_vix_log_level_prev",
        )
    )
    for name in daily:
        assert int(base_m[:, names.index(name)].sum()) > 400, name
        assert int(trunc_m[sessions > cut + 10, names.index(name)].sum()) == 0, name
    part_f, part_m = fb.compute_century_regime(market, sessions[:431], src)
    assert np.array_equal(base_f[:431], part_f) and np.array_equal(base_m[:431], part_m)
    assert int(base_m.sum()) > 0.5 * base_m.size


def test_century_regime_timing_same_day_versus_previous_print() -> None:
    us = _century_sources("US", seed=3)
    sessions = _sessions_for("US", us)
    names = fb.century_regime_feature_names("US")
    col = {n: i for i, n in enumerate(names)}
    base, _ = fb.compute_century_regime("US", sessions, us)
    t = 500
    day = int(sessions[t])

    def bump(src: dict[str, fb.DatedSeries], key: str) -> dict[str, fb.DatedSeries]:
        values = src[key].values.copy()
        values[src[key].epochs == day] *= 1.5
        return {**src, key: fb.DatedSeries(src[key].epochs, values)}

    mkt, _ = fb.compute_century_regime("US", sessions, bump(us, "mkt_excess"))
    assert mkt[t, col["us_mkt_ret_1d"]] != base[t, col["us_mkt_ret_1d"]]  # known at the close
    assert np.array_equal(mkt[:t], base[:t])
    for key, name in (("vix", "us_vix_log_level"), ("long_rate_10y", "us_long_rate_10y_level")):
        got, _ = fb.compute_century_regime("US", sessions, bump(us, key))
        assert np.array_equal(got[: t + 1], base[: t + 1]), name  # not known at the close of t
        assert got[t + 1, col[name]] != base[t + 1, col[name]], name

    cn = _century_sources("CN", seed=4)
    cn_sessions = _sessions_for("CN", cn)
    cn_names = fb.century_regime_feature_names("CN")
    ccol = {n: i for i, n in enumerate(cn_names)}
    cn_base, cn_mask = fb.compute_century_regime("CN", cn_sessions, cn)
    t = 400
    day = int(cn_sessions[t])
    got, _ = fb.compute_century_regime("CN", cn_sessions, bump(cn, "sse_close"))
    assert got[t, ccol["cn_sse_ret_1d"]] != cn_base[t, ccol["cn_sse_ret_1d"]]
    # US data stamped on the CN session date is in the future of the CN close (07:00 UTC).
    got, _ = fb.compute_century_regime("CN", cn_sessions, bump(cn, "mkt_excess"))
    assert np.array_equal(got[: t + 1], cn_base[: t + 1])
    assert got[t + 1, ccol["us_mkt_ret_21d_prev"]] != cn_base[t + 1, ccol["us_mkt_ret_21d_prev"]]
    assert int(cn_mask[:, ccol["us_mkt_ret_1d_prev"]].sum()) > 0.9 * cn_sessions.size


def test_century_regime_masks_missing_sources_and_enforces_the_seal() -> None:
    src = _century_sources("US", seed=5)
    sessions = _sessions_for("US", src)
    names = fb.century_regime_feature_names("US")
    col = {n: i for i, n in enumerate(names)}
    late = {**src}
    start = int(sessions[350])
    keep = src["vix"].epochs >= start
    late["vix"] = fb.DatedSeries(src["vix"].epochs[keep], src["vix"].values[keep])
    del late["nasdaq_close"]
    feats, mask = fb.compute_century_regime("US", sessions, late)
    assert int(mask[:351, col["us_vix_log_level"]].sum()) == 0  # first usable the day after
    assert mask[351, col["us_vix_log_level"]] == 1
    every = fb.century_regime_feature_names("US", include_historical_only=True)
    feats_all, mask_all = fb.compute_century_regime(
        "US", sessions, late, include_historical_only=True
    )
    assert feats_all.shape == (sessions.size, len(every))
    nasdaq, russell = (
        every.index("us_nasdaq_rel_sp500_63d"),
        every.index("us_russell2000_rel_sp500_63d"),
    )
    assert int(mask_all[:, nasdaq].sum()) == 0 and float(np.abs(feats_all[:, nasdaq]).max()) == 0.0
    assert int(mask_all[:, russell].sum()) > 500
    keep = [every.index(n) for n in names]
    assert np.array_equal(feats_all[:, keep], feats) and np.array_equal(mask_all[:, keep], mask)

    with pytest.raises(SealViolationError):
        fb.compute_century_regime("US", np.array([PRE_2024_EPOCH_DAY - 1, PRE_2024_EPOCH_DAY]), src)
    with pytest.raises(SealViolationError):
        fb.DatedSeries(np.array([PRE_2024_EPOCH_DAY]), np.array([1.0]))
    with pytest.raises(ValueError, match="increasing"):
        fb.DatedSeries(np.array([5, 5]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="market"):
        fb.compute_century_regime("JP", sessions, src)


def test_century_session_calendar_is_read_from_the_sessions_file(tmp_path: Path) -> None:
    import torch

    def payload(dates: list[str]) -> dict[str, object]:
        return {
            "market": "CN",
            "cut_date": "2006-01-01",
            "sessions": [
                {
                    "date": d,
                    "day_int": _day(d),
                    "assets": ["600000.SS", "000001.SZ"],
                    "x": torch.zeros((2, 3)),
                    "y": torch.zeros(2),
                }
                for d in dates
            ],
        }

    good = tmp_path / "century_pre2000_sessions_CN.pt"
    torch.save(payload(["2005-12-27", "2005-12-28", "2005-12-29"]), good)
    epochs = fb.load_century_sessions(good, "CN")
    assert epochs.dtype == np.int64
    assert epochs.tolist() == [_day("2005-12-27"), _day("2005-12-28"), _day("2005-12-29")]
    with pytest.raises(ValueError, match="market"):
        fb.load_century_sessions(good, "US")

    bad = tmp_path / "century_pre2000_sessions_bad.pt"
    torch.save(payload(["2005-12-29", "2006-01-04"]), bad)
    with pytest.raises(SealViolationError):
        fb.load_century_sessions(bad, "CN")


def test_century_source_reader_never_returns_rows_on_or_after_the_cut(tmp_path: Path) -> None:
    path = tmp_path / "ff3_daily_1926.parquet"
    pq.write_table(
        pa.table(
            {
                "date": ["1999-12-29", "1999-12-30", "1999-12-31", "2000-01-03", "2024-01-02"],
                "Mkt-RF": [0.01, 0.02, float("nan"), 0.04, 0.05],
                "RF": [0.0001, 0.0001, 0.0001, 0.0001, 0.0001],
            }
        ),
        path,
    )
    got = fb.read_dated_parquet(path, "date", ["Mkt-RF", "RF"], before_iso="2000-01-01")
    assert got["Mkt-RF"].epochs.tolist() == [_day("1999-12-29"), _day("1999-12-30")]  # NaN dropped
    assert got["RF"].epochs.tolist() == [
        _day(d) for d in ("1999-12-29", "1999-12-30", "1999-12-31")
    ]
    assert got["Mkt-RF"].values.tolist() == [0.01, 0.02]
    with pytest.raises(SealViolationError):
        fb.read_dated_parquet(path, "date", ["RF"], before_iso="2024-06-01")
    monthly = tmp_path / "ff3_monthly_1926.parquet"
    pq.write_table(
        pa.table({"date": ["1999-11", "1999-12", "2000-01"], "RF": [0.004, 0.005, 0.006]}), monthly
    )
    got_m = fb.read_dated_parquet(monthly, "date", ["RF"], before_iso="2000-01-01", monthly=True)
    assert got_m["RF"].epochs.tolist() == [_day("1999-11-01"), _day("1999-12-01")]


# ---------------------------------------------------------------------------
# Canonical panel grid and manifest stamping
# ---------------------------------------------------------------------------


def _paths(tmp_path: Path) -> fb.BlockPaths:
    return fb.BlockPaths(
        lab=tmp_path / "lab",
        lake=tmp_path / "lake",
        dataset_a=tmp_path / "dataset_a",
        dataset_b=tmp_path / "dataset_b",
        out_root=tmp_path / "v13",
    )


def _write_panel_grid(
    paths: fb.BlockPaths, market: str, sessions: np.ndarray, tickers: list[str]
) -> None:
    grid_dir = paths.out_root / "panels" / market
    grid_dir.mkdir(parents=True, exist_ok=True)
    np.save(grid_dir / "session_epochs.npy", sessions.astype(np.int32))
    (grid_dir / "tickers.json").write_text(json.dumps(tickers), encoding="utf-8")


def test_panel_grid_must_match_the_master_index_exactly(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    sessions = _weekdays("2023-11-01", "2023-12-29")
    tickers = ["AAA", "BBB", "CCC"]
    index_path = tmp_path / "universe_index_US.npz"
    _write_master_index(index_path, "US", sessions, tickers)
    index = fb.load_master_index(index_path, "US")

    assert fb.panel_grid_info(paths, index) == {"present": False, "dir": str(paths.panel_dir("US"))}
    _write_panel_grid(paths, "US", sessions, tickers)
    info = fb.panel_grid_info(paths, index)
    assert info["present"] is True and info["matches_block_grid"] is True
    assert info["tickers_json_sha256"] == tickers_sha256(tickers)
    assert info["n_sessions"] == sessions.size and info["n_tickers"] == 3

    _write_panel_grid(paths, "US", sessions, ["AAA", "CCC", "BBB"])  # same set, another order
    with pytest.raises(ValueError, match="grid"):
        fb.panel_grid_info(paths, index)
    _write_panel_grid(paths, "US", sessions[:-1], tickers)
    with pytest.raises(ValueError, match="grid"):
        fb.panel_grid_info(paths, index)


def test_restamp_adds_the_grid_to_an_existing_block_without_touching_its_arrays(
    tmp_path: Path,
) -> None:
    paths = _paths(tmp_path)
    sessions = _weekdays("2023-10-02", "2023-12-29")
    tickers = ["AAA", "BBB", "CCC", "DDD"]
    index_dir = paths.lab / "master_multimodal_dataset_v10" / "CN"
    index_dir.mkdir(parents=True)
    _write_master_index(index_dir / "universe_index_CN.npz", "CN", sessions, tickers)
    rng = np.random.default_rng(0)
    mask = (rng.random((sessions.size, 4, 3)) > 0.3).astype(np.uint8)
    feats = np.where(mask == 1, rng.normal(size=mask.shape), 0.0).astype(np.float32)
    block_dir = paths.block_dir("CN", "quant40")
    first = write_feature_block(
        block_dir,
        features=feats,
        mask=mask,
        feature_names=["f0", "f1", "f2"],
        session_epochs=sessions,
        extra={"block": "quant40", "market": "CN", "self_verification": {"ok": 1}},
    )
    assert "tickers_sha256" not in first
    before = {name: (block_dir / name).read_bytes() for name in ("features.npy", "mask.npy")}

    _write_panel_grid(paths, "CN", sessions, tickers)
    stamped = fb.restamp_block_manifest(block_dir, paths)
    assert stamped["tickers_sha256"] == tickers_sha256(tickers) and stamped["n_tickers"] == 4
    assert stamped["session_epochs"] == sessions.tolist()
    assert stamped["panel_grid"]["present"] is True
    assert stamped["self_verification"] == {"ok": 1} and stamped["files"] == first["files"]
    assert json.loads((block_dir / "manifest.json").read_text(encoding="utf-8")) == stamped
    for name, data in before.items():
        assert (block_dir / name).read_bytes() == data

    with open(block_dir / "mask.npy", "r+b") as fh:  # a block whose bytes changed is refused
        fh.seek(-1, 2)
        fh.write(bytes([1 - mask.reshape(-1)[-1]]))
    with pytest.raises(ValueError):
        fb.restamp_block_manifest(block_dir, paths)


def test_century_calendar_is_historical_trading_days_plus_the_modern_grid() -> None:
    us = _century_sources("US", seed=6)
    cn = _century_sources("CN", seed=6)
    assert np.array_equal(fb.century_calendar("US", us), us["mkt_excess"].epochs)
    assert np.array_equal(fb.century_calendar("CN", cn), cn["sse_close"].epochs)
    calendar = fb.century_calendar("CN", cn)
    fb.require_sessions_in_calendar(calendar[10:50:3], calendar, "subset")
    missing = np.array([int(calendar[0]) - 3])
    with pytest.raises(ValueError, match="calendar"):
        fb.require_sessions_in_calendar(missing, calendar, "before the first trading day")

    # Source rows after the historical cut are not calendar days by themselves: from the cut
    # on, the calendar is exactly the modern master grid.
    modern = _weekdays("2000-01-04", "2000-02-29")
    late_days = _weekdays("1999-12-01", "2000-03-31")
    cn_long = {
        **cn,
        "sse_close": fb.DatedSeries(late_days, np.linspace(1000.0, 1100.0, late_days.size)),
    }
    full = fb.century_calendar("CN", cn_long, modern[::2])
    historical = late_days[late_days < _day("2000-01-01")]
    assert np.array_equal(full, np.concatenate([historical, modern[::2]]))
    assert bool(np.all(np.diff(full) > 0))
    with pytest.raises(ValueError, match="cut"):
        fb.century_calendar("CN", cn_long, _weekdays("1999-12-27", "2000-01-10"))


def test_splice_uses_the_early_source_before_the_switch_and_reports_the_overlap() -> None:
    early = fb.DatedSeries(np.array([10, 11, 12, 13, 14]), np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    late = fb.DatedSeries(np.array([12, 13, 14, 15, 16]), np.array([3.5, 4.0, 5.5, 6.0, 7.0]))
    merged, report = fb.splice_series(early, late, switch_day=13)
    assert merged.epochs.tolist() == [10, 11, 12, 13, 14, 15, 16]
    assert merged.values.tolist() == [1.0, 2.0, 3.0, 4.0, 5.5, 6.0, 7.0]
    assert report["overlap_days"] == 3
    assert report["overlap_max_abs_diff"] == 0.5 and report["overlap_median_abs_diff"] == 0.5
    only_early, empty_report = fb.splice_series(
        early, fb.DatedSeries(np.array([], dtype=np.int64), np.array([])), 13
    )
    assert only_early.epochs.tolist() == [10, 11, 12] and empty_report["overlap_days"] == 0


def _raw_spliced_inputs(
    seed: int = 9,
) -> tuple[dict[str, fb.DatedSeries], dict[str, fb.DatedSeries]]:
    """CN-style inputs around the 2000 cut: century index files and a later download."""
    rng = np.random.default_rng(seed)
    days = _weekdays("1997-06-02", "2001-11-30")
    cut = _day("2000-01-01")
    close = 1500.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, size=days.size)))
    szse = 3000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.017, size=days.size)))
    early_sel = days < cut
    late_sel = days >= _day("1999-03-01")  # the later download overlaps the century file
    early = {
        "sse_close": fb.DatedSeries(days[early_sel], close[early_sel]),
        "sse_high": fb.DatedSeries(days[early_sel], close[early_sel] * 1.01),
        "sse_low": fb.DatedSeries(days[early_sel], close[early_sel] * 0.99),
        "szse_close": fb.DatedSeries(days[early_sel], szse[early_sel]),
    }
    late = {
        "sse_close": fb.DatedSeries(days[late_sel], close[late_sel] * (1.0 + 1e-6)),
        "sse_high": fb.DatedSeries(days[late_sel], close[late_sel] * 1.01),
        "sse_low": fb.DatedSeries(days[late_sel], close[late_sel] * 0.99),
        "szse_close": fb.DatedSeries(days[late_sel], szse[late_sel]),
    }
    us_days = _weekdays("1997-01-02", "2001-11-30")
    months = _month_starts("1996-01-01", "2001-11-30")
    shared = {
        "mkt_excess": fb.DatedSeries(us_days, rng.normal(0.0003, 0.01, size=us_days.size)),
        "rf_daily": fb.DatedSeries(us_days, np.full(us_days.size, 0.0001)),
        "rf_monthly": fb.DatedSeries(months, 0.003 + 0.001 * rng.random(months.size)),
        "vix": fb.DatedSeries(us_days, 15.0 * np.exp(rng.normal(0.0, 0.2, size=us_days.size))),
        "long_rate_10y": fb.DatedSeries(
            us_days, 4.5 + np.cumsum(rng.normal(0.0, 0.03, us_days.size))
        ),
    }
    return {**shared, **{f"early:{k}": v for k, v in early.items()}}, late


def _assemble_cn(
    raw: dict[str, fb.DatedSeries], late: dict[str, fb.DatedSeries]
) -> dict[str, fb.DatedSeries]:
    cut = _day("2000-01-01")
    src = {k: v for k, v in raw.items() if not k.startswith("early:")}
    for key, late_series in late.items():
        src[key], _ = fb.splice_series(raw[f"early:{key}"], late_series, cut)
    return src


def test_century_regime_value_of_a_day_does_not_change_when_later_data_is_added() -> None:
    raw, late = _raw_spliced_inputs()
    modern_grid = _weekdays("2000-01-04", "2001-11-30")[::1]
    full_src = _assemble_cn(raw, late)
    calendar = fb.century_calendar("CN", full_src, modern_grid)
    assert calendar[0] < _day("2000-01-01") < calendar[-1]
    full_f, full_m = fb.compute_century_regime("CN", calendar, full_src)
    names = fb.century_regime_feature_names("CN")
    assert "cn_sse_turnover_surge_21d_252d" not in names
    # Every channel of the default block is alive on both sides of the historical cut.
    modern_rows = calendar >= _day("2001-06-01")
    hist_rows = (calendar >= _day("1999-06-01")) & (calendar < _day("2000-01-01"))
    assert int(full_m[modern_rows].min()) == 1 and int(full_m[hist_rows].min()) == 1

    def as_of(day: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rebuild everything from inputs that end on `day`: nothing later exists yet."""
        cut_raw = _truncate(raw, day + 1)
        cut_late = _truncate(late, day + 1)
        sessions = calendar[calendar <= day]
        f, m = fb.compute_century_regime("CN", sessions, _assemble_cn(cut_raw, cut_late))
        return sessions, f, m

    for iso in ("1999-09-15", "1999-12-30", "2000-01-04", "2000-01-05", "2000-06-30", "2001-03-09"):
        sessions, f, m = as_of(_day(iso))
        n = sessions.size
        assert sessions[-1] == _day(iso)
        assert float(np.max(np.abs(full_f[:n] - f))) == 0.0, iso
        assert int(np.sum(full_m[:n] != m)) == 0, iso
        assert int(m[-1].sum()) > 0.6 * m.shape[1], iso  # the last day itself is populated


def test_yahoo_cache_reader_returns_unadjusted_ohlc_in_exchange_dates(tmp_path: Path) -> None:
    import datetime as dt

    cache = tmp_path / "_raw_cache"
    cache.mkdir()

    def stamp(iso: str) -> int:  # 09:30 Shanghai = 01:30 UTC of the same calendar day
        d = dt.datetime.fromisoformat(iso + "T01:30:00+00:00")
        return int(d.timestamp())

    def write(source_id: str, dates: list[str], name: str) -> None:
        payload = {
            "chart": {
                "result": [
                    {
                        "meta": {"exchangeTimezoneName": "Asia/Shanghai"},
                        "timestamp": [stamp(d) for d in dates],
                        "indicators": {
                            "quote": [
                                {
                                    "close": [10.0, None, 12.0][: len(dates)],
                                    "high": [10.5, None, 12.5][: len(dates)],
                                    "low": [9.5, None, 11.5][: len(dates)],
                                    "volume": [0, None, 0][: len(dates)],
                                }
                            ],
                            "adjclose": [{"adjclose": [99.0, None, 98.0][: len(dates)]}],
                        },
                    }
                ]
            }
        }
        (cache / f"{name}.raw").write_text(json.dumps(payload), encoding="utf-8")
        (cache / f"{name}.meta.json").write_text(
            json.dumps({"source_id": source_id, "url": "https://example.invalid/x"}),
            encoding="utf-8",
        )

    write("yf_000001_ss", ["2023-12-27", "2023-12-28", "2023-12-29"], "aaa")
    got = fb.load_raw_cache_yahoo_ohlc(cache, "yf_000001_ss")
    assert got["series"]["close"].epochs.tolist() == [_day("2023-12-27"), _day("2023-12-29")]
    assert got["series"]["close"].values.tolist() == [10.0, 12.0]  # quote close, not adjclose
    assert got["series"]["high"].values.tolist() == [10.5, 12.5]
    assert got["series"]["low"].values.tolist() == [9.5, 11.5]
    assert got["provenance"]["n_obs"] == 2 and got["provenance"]["max_date"] == "2023-12-29"

    write("yf_399001_sz", ["2023-12-29", "2024-01-02"], "bbb")
    with pytest.raises(SealViolationError):
        fb.load_raw_cache_yahoo_ohlc(cache, "yf_399001_sz")
    with pytest.raises(FileNotFoundError):
        fb.load_raw_cache_yahoo_ohlc(cache, "yf_missing")

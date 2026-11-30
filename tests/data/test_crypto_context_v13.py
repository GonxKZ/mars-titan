"""Tests for the causal crypto 24/7 context block aligned to equity sessions (V13)."""

from __future__ import annotations

import datetime
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from mars_titan.data.crypto_24x7_master_lake_v11 import export_crypto_macro_bridge_pre2024
from mars_titan.data.crypto_context_v13 import (
    CRYPTO_CONTEXT_FEATURE_NAMES,
    PRE_2024_EPOCH_DAY,
    SealViolationError,
    build_crypto_daily_panel,
    compute_bridge_reference,
    compute_crypto_context,
    coverage_by_year,
    load_crypto_daily_panel,
    tickers_sha256,
    write_feature_block,
)

EPOCH = datetime.date(1970, 1, 1)
NAMES = CRYPTO_CONTEXT_FEATURE_NAMES
IDX = {name: i for i, name in enumerate(NAMES)}


def _day(iso: str) -> int:
    return (datetime.date.fromisoformat(iso) - EPOCH).days


def _iso(day: int) -> str:
    return (EPOCH + datetime.timedelta(days=int(day))).isoformat()


def _weekday_sessions(first_iso: str, last_iso: str) -> np.ndarray:
    d0, d1 = _day(first_iso), _day(last_iso)
    days = np.arange(d0, d1 + 1, dtype=np.int64)
    return days[((days + 3) % 7) < 5]


def _synthetic_rows(
    *,
    n_symbols: int = 14,
    first_iso: str = "2021-01-01",
    n_days: int = 150,
    seed: int = 7,
    stagger: int = 3,
) -> dict[str, np.ndarray]:
    """Random-walk daily bars; symbol k starts k * stagger days after the first one."""
    rng = np.random.default_rng(seed)
    d0 = _day(first_iso)
    symbols = ["BTCUSDT", "ETHUSDT"] + [f"ALT{k:02d}USDT" for k in range(n_symbols - 2)]
    sym_col: list[str] = []
    day_col: list[int] = []
    close_col: list[float] = []
    qv_col: list[float] = []
    src_col: list[str] = []
    for k, sym in enumerate(symbols):
        start = k * stagger
        steps = rng.normal(0.0005, 0.04, size=n_days - start)
        closes = (50.0 + 20.0 * k) * np.exp(np.cumsum(steps))
        vols = np.exp(rng.normal(15.0, 0.6, size=n_days - start))
        for j in range(n_days - start):
            sym_col.append(sym)
            day_col.append(d0 + start + j)
            close_col.append(float(closes[j]))
            qv_col.append(float(vols[j]))
            src_col.append("binance_spot_rest_real")
    f_sym: list[str] = []
    f_day: list[int] = []
    f_rate: list[float] = []
    for k, sym in enumerate(symbols[:9]):
        start = 20 + 2 * k
        for j in range(start, n_days):
            for _ in range(3):
                f_sym.append(sym)
                f_day.append(d0 + j)
                f_rate.append(float(rng.normal(1e-4, 2e-4)))
    return {
        "symbol": np.array(sym_col),
        "epoch_day": np.array(day_col, dtype=np.int64),
        "close": np.array(close_col, dtype=np.float64),
        "quote_volume": np.array(qv_col, dtype=np.float64),
        "source": np.array(src_col),
        "funding_symbol": np.array(f_sym),
        "funding_epoch_day": np.array(f_day, dtype=np.int64),
        "funding_rate": np.array(f_rate, dtype=np.float64),
    }


def _panel(rows: dict[str, np.ndarray]):
    return build_crypto_daily_panel(**rows)


def _filter_rows(rows: dict[str, np.ndarray], keep_before_day: int) -> dict[str, np.ndarray]:
    keep = rows["epoch_day"] < keep_before_day
    keep_f = rows["funding_epoch_day"] < keep_before_day
    out = {}
    for key, arr in rows.items():
        out[key] = arr[keep_f] if key.startswith("funding_") else arr[keep]
    return out


def test_feature_names_are_unique_and_cover_requested_aggregates() -> None:
    assert len(set(NAMES)) == len(NAMES)
    for required in (
        "btc_preopen_ret_1d",
        "eth_btc_risk_on_spread",
        "mkt_ret_mean_1d",
        "mkt_ret_dispersion_1d",
        "mkt_breadth_1d",
        "mkt_median_vol_14d",
        "funding_mean_1d",
        "funding_dispersion_1d",
        "pairs_alive_frac",
    ):
        assert required in IDX


def test_session_d_uses_utc_day_d_minus_1_and_never_day_d() -> None:
    rows = _synthetic_rows()
    panel = _panel(rows)
    sessions = _weekday_sessions("2021-02-15", "2021-05-20")
    feats, mask = compute_crypto_context(sessions, panel, min_pairs=5, min_funding_pairs=2)
    assert feats.dtype == np.float32 and mask.dtype == np.uint8
    assert feats.shape == (len(sessions), len(NAMES)) == mask.shape

    btc = rows["symbol"] == "BTCUSDT"
    btc_close = dict(zip(rows["epoch_day"][btc].tolist(), rows["close"][btc].tolist(), strict=True))
    for t in (0, 11, 37, len(sessions) - 1):
        d = int(sessions[t])
        expected = math.log(btc_close[d - 1] / btc_close[d - 2])
        assert mask[t, IDX["btc_preopen_ret_1d"]] == 1
        assert feats[t, IDX["btc_preopen_ret_1d"]] == np.float32(expected)
        # The same-day bar (closing at 24:00 UTC of d) must never be the one used.
        same_day = math.log(btc_close[d] / btc_close[d - 1])
        assert feats[t, IDX["btc_preopen_ret_1d"]] != np.float32(same_day)


def test_mutating_or_truncating_future_crypto_never_changes_past_sessions() -> None:
    rows = _synthetic_rows(seed=11)
    sessions = _weekday_sessions("2021-01-01", "2021-05-28")
    cut_day = _day("2021-04-07")  # a Wednesday; crypto bars dated >= cut_day are "future"
    base_f, base_m = compute_crypto_context(sessions, _panel(rows), min_pairs=5)

    mutated = {k: v.copy() for k, v in rows.items()}
    fut = mutated["epoch_day"] >= cut_day
    mutated["close"][fut] = mutated["close"][fut] * 37.0 + 1.0e6
    mutated["quote_volume"][fut] = 1.0e15
    fut_f = mutated["funding_epoch_day"] >= cut_day
    mutated["funding_rate"][fut_f] = 0.5
    mut_f, mut_m = compute_crypto_context(sessions, _panel(mutated), min_pairs=5)

    trunc_f, trunc_m = compute_crypto_context(
        sessions, _panel(_filter_rows(rows, cut_day)), min_pairs=5
    )

    past = sessions <= cut_day  # session d only sees bars dated <= d - 1 < cut_day
    assert int(past.sum()) > 40
    for other_f, other_m in ((mut_f, mut_m), (trunc_f, trunc_m)):
        assert float(np.max(np.abs(base_f[past] - other_f[past]))) == 0.0
        assert int(np.sum(base_m[past] != other_m[past])) == 0

    # Tightness: the very next session (cut_day + 1) does see the mutated bar of cut_day.
    nxt = int(np.searchsorted(sessions, cut_day + 1))
    assert sessions[nxt] == cut_day + 1
    assert base_f[nxt, IDX["btc_preopen_ret_1d"]] != mut_f[nxt, IDX["btc_preopen_ret_1d"]]
    # After truncation there is no closed bar for later sessions: masked, not carried forward.
    later = sessions > cut_day + 1
    assert int(trunc_m[later].sum()) == 0
    assert float(np.abs(trunc_f[later]).max()) == 0.0


def test_truncating_future_sessions_never_changes_past_sessions() -> None:
    rows = _synthetic_rows(seed=13)
    panel = _panel(rows)
    sessions = _weekday_sessions("2021-01-01", "2021-05-28")
    full_f, full_m = compute_crypto_context(sessions, panel, min_pairs=5)
    for n_keep in (1, 17, 60):
        part_f, part_m = compute_crypto_context(sessions[:n_keep], panel, min_pairs=5)
        assert np.array_equal(full_f[:n_keep], part_f)
        assert np.array_equal(full_m[:n_keep], part_m)


def test_seal_rejects_2024_bars_funding_and_sessions() -> None:
    rows = _synthetic_rows(first_iso="2023-09-01", n_days=140)  # runs into 2024
    assert int(rows["epoch_day"].max()) >= PRE_2024_EPOCH_DAY
    with pytest.raises(SealViolationError):
        _panel(rows)

    ok_rows = _filter_rows(rows, PRE_2024_EPOCH_DAY)
    bad_funding = {k: v.copy() for k, v in ok_rows.items()}
    bad_funding["funding_epoch_day"][-1] = PRE_2024_EPOCH_DAY
    with pytest.raises(SealViolationError):
        _panel(bad_funding)

    panel = _panel(ok_rows)
    sessions = np.array([PRE_2024_EPOCH_DAY - 2, PRE_2024_EPOCH_DAY - 1, PRE_2024_EPOCH_DAY])
    with pytest.raises(SealViolationError):
        compute_crypto_context(sessions, panel)
    feats, _ = compute_crypto_context(sessions[:2], panel, min_pairs=5)
    assert np.isfinite(feats).all()


def test_loader_refuses_sealed_paths_before_touching_them(tmp_path: Path) -> None:
    sealed = tmp_path / "crypto_holdout_2024" / "all_days.parquet"
    with pytest.raises(SealViolationError):
        load_crypto_daily_panel(sealed, None)


def test_sessions_before_crypto_existed_are_masked_and_zero() -> None:
    rows = _synthetic_rows(first_iso="2021-03-01", n_days=120)
    panel = _panel(rows)
    sessions = _weekday_sessions("2020-11-02", "2021-06-10")
    feats, mask = compute_crypto_context(sessions, panel, min_pairs=5)
    before = sessions <= _day("2021-03-01")  # day d-1 has no bar yet
    assert int(before.sum()) > 60
    assert int(mask[before].sum()) == 0
    assert float(np.abs(feats[before]).max()) == 0.0
    assert np.isfinite(feats).all()
    assert set(np.unique(mask).tolist()) <= {0, 1}
    assert float(np.abs(feats[mask == 0]).max()) == 0.0
    assert int(mask[~before].sum()) > 0


def test_bridge_reference_matches_the_export_written_by_the_v11_lake(tmp_path: Path) -> None:
    rows = _synthetic_rows(n_symbols=4, first_iso="2021-01-06", n_days=130, seed=5, stagger=9)
    sessions = _weekday_sessions("2020-12-21", "2021-05-14")
    table = pa.table(
        {
            "symbol": rows["symbol"].tolist(),
            "bar_end_date": [_iso(d) for d in rows["epoch_day"]],
            "close": rows["close"].tolist(),
            "quote_volume": rows["quote_volume"].tolist(),
        }
    )
    out_path = tmp_path / "bridge.parquet"
    export_crypto_macro_bridge_pre2024(
        table, out_path=out_path, equity_session_dates=[_iso(d) for d in sessions]
    )
    import pyarrow.parquet as pq

    exported = pq.read_table(out_path).to_pydict()
    assert exported["equity_session_date"] == [_iso(d) for d in sessions]

    ref = compute_bridge_reference(sessions, _panel(rows))
    for col, values in ref.items():
        got = np.asarray(values, dtype=np.float64)
        want = np.asarray(exported[col], dtype=np.float64)
        assert got.shape == want.shape, col
        assert float(np.max(np.abs(got - want))) < 1e-12, col
    assert int(np.sum(ref["btc_bridge_observed"])) > 80
    assert int(np.sum(ref["eth_bridge_observed"])) > 70


def test_block_bridge_columns_equal_reference_where_fully_observed() -> None:
    rows = _synthetic_rows(seed=3)
    panel = _panel(rows)
    sessions = _weekday_sessions("2021-01-04", "2021-05-28")
    feats, mask = compute_crypto_context(sessions, panel, min_pairs=5)
    ref = compute_bridge_reference(sessions, panel)
    for name in (
        "btc_preopen_ret_1d",
        "btc_weekend_impulse_ret",
        "btc_realized_vol_7d",
        "btc_quote_vol_zscore_30d",
        "eth_preopen_ret_1d",
        "eth_weekend_impulse_ret",
        "eth_realized_vol_7d",
        "eth_quote_vol_zscore_30d",
        "eth_btc_risk_on_spread",
    ):
        on = mask[:, IDX[name]] == 1
        assert int(on.sum()) > 50, name
        assert np.array_equal(feats[on, IDX[name]], ref[name][on].astype(np.float32)), name
    # Partial windows are observed in the v11 bridge but masked here (no short-window values).
    first_obs = int(np.argmax(ref["btc_bridge_observed"]))
    assert mask[first_obs, IDX["btc_preopen_ret_1d"]] == 1
    assert mask[first_obs, IDX["btc_realized_vol_7d"]] == 0
    assert mask[first_obs, IDX["btc_quote_vol_zscore_30d"]] == 0


def test_market_aggregates_match_bruteforce() -> None:
    rows = _synthetic_rows(seed=21, n_symbols=12, n_days=110, stagger=2)
    panel = _panel(rows)
    sessions = _weekday_sessions("2021-01-04", "2021-04-16")
    min_pairs = 6
    feats, mask = compute_crypto_context(sessions, panel, min_pairs=min_pairs, min_funding_pairs=3)
    closes: dict[str, dict[int, float]] = {}
    for sym, day, close in zip(rows["symbol"], rows["epoch_day"], rows["close"], strict=True):
        closes.setdefault(str(sym), {})[int(day)] = float(close)
    funding: dict[str, dict[int, float]] = {}
    for sym, day, rate in zip(
        rows["funding_symbol"], rows["funding_epoch_day"], rows["funding_rate"], strict=True
    ):
        per = funding.setdefault(str(sym), {})
        per[int(day)] = per.get(int(day), 0.0) + float(rate)
    n_universe = len(closes)

    checked = 0
    for t in (5, 20, 41, len(sessions) - 1):
        c_day = int(sessions[t]) - 1
        rets = []
        vols = []
        for per in closes.values():
            if c_day in per and (c_day - 1) in per:
                rets.append(float(np.clip(per[c_day] / per[c_day - 1] - 1.0, -0.8, 3.0)))
            window = []
            for k in range(14):
                if (c_day - k) in per and (c_day - k - 1) in per:
                    r = per[c_day - k] / per[c_day - k - 1] - 1.0
                    window.append(float(np.clip(r, -0.8, 3.0)))
            if len(window) == 14:
                vols.append(float(np.std(np.array(window))))
        alive = sum(1 for per in closes.values() if c_day in per)
        assert feats[t, IDX["pairs_alive_frac"]] == np.float32(alive / n_universe)
        if len(rets) >= min_pairs:
            arr = np.array(rets)
            assert mask[t, IDX["mkt_ret_mean_1d"]] == 1
            np.testing.assert_allclose(feats[t, IDX["mkt_ret_mean_1d"]], arr.mean(), rtol=1e-6)
            np.testing.assert_allclose(feats[t, IDX["mkt_ret_dispersion_1d"]], arr.std(), rtol=1e-6)
            np.testing.assert_allclose(
                feats[t, IDX["mkt_breadth_1d"]], float((arr > 0).mean() - 0.5), atol=1e-7
            )
            checked += 1
        else:
            assert mask[t, IDX["mkt_ret_mean_1d"]] == 0
        if len(vols) >= min_pairs:
            assert mask[t, IDX["mkt_median_vol_14d"]] == 1
            np.testing.assert_allclose(
                feats[t, IDX["mkt_median_vol_14d"]], float(np.median(vols)), rtol=1e-6
            )
        f_today = [per[c_day] * 1e3 for per in funding.values() if c_day in per]
        assert feats[t, IDX["pairs_funding_frac"]] == np.float32(len(f_today) / n_universe)
        if len(f_today) >= 3:
            assert mask[t, IDX["funding_mean_1d"]] == 1
            np.testing.assert_allclose(
                feats[t, IDX["funding_mean_1d"]], float(np.mean(f_today)), rtol=1e-5
            )
            np.testing.assert_allclose(
                feats[t, IDX["funding_dispersion_1d"]], float(np.std(f_today)), rtol=1e-5
            )
        else:
            assert mask[t, IDX["funding_mean_1d"]] == 0
        btc_f = funding.get("BTCUSDT", {})
        if c_day in btc_f:
            np.testing.assert_allclose(
                feats[t, IDX["btc_funding_1d"]], btc_f[c_day] * 1e3, rtol=1e-5
            )
        else:
            assert mask[t, IDX["btc_funding_1d"]] == 0
    assert checked >= 3


def test_since_previous_session_returns_span_the_whole_gap() -> None:
    rows = _synthetic_rows(seed=17)
    panel = _panel(rows)
    sessions = _weekday_sessions("2021-02-01", "2021-05-28")
    feats, mask = compute_crypto_context(sessions, panel, min_pairs=5)
    btc = rows["symbol"] == "BTCUSDT"
    btc_close = dict(zip(rows["epoch_day"][btc].tolist(), rows["close"][btc].tolist(), strict=True))
    assert mask[0, IDX["btc_ret_since_prev_session"]] == 0  # no previous session
    mondays = np.nonzero((sessions % 7) == 4)[0]  # 1970-01-05 (day 4) was a Monday
    t = int(mondays[3])
    d, d_prev = int(sessions[t]), int(sessions[t - 1])
    assert d - d_prev == 3
    expected = math.log(btc_close[d - 1] / btc_close[d_prev - 1])  # Fri + Sat + Sun bars
    assert feats[t, IDX["btc_ret_since_prev_session"]] == np.float32(expected)
    weekend_only = math.log(btc_close[d - 1] / btc_close[d - 3])  # v11 impulse: Sat + Sun
    assert feats[t, IDX["btc_weekend_impulse_ret"]] == np.float32(weekend_only)


def test_gaps_and_source_switches_are_masked_not_bridged() -> None:
    rows = _synthetic_rows(seed=29, n_symbols=8, n_days=120, stagger=0)
    gap_lo, gap_hi = _day("2021-03-01"), _day("2021-03-06")
    in_gap = (
        (rows["symbol"] == "ALT00USDT")
        & (rows["epoch_day"] >= gap_lo)
        & (rows["epoch_day"] <= gap_hi)
    )
    keep = ~in_gap
    gapped = {k: (v if k.startswith("funding_") else v[keep]) for k, v in rows.items()}
    switch_day = _day("2021-02-20")
    btc_early = (gapped["symbol"] == "BTCUSDT") & (gapped["epoch_day"] < switch_day)
    gapped["source"] = gapped["source"].astype(object)
    gapped["source"][btc_early] = "yahoo_chart_v8_pre_binance_real"
    gapped["quote_volume"][btc_early] *= 900.0
    panel = _panel(gapped)

    sessions = _weekday_sessions("2021-01-04", "2021-04-23")
    feats, mask = compute_crypto_context(sessions, panel, min_pairs=8)
    # With min_pairs == universe size, the day after the gap (one pair has no valid return)
    # and the gap days themselves cannot reach the minimum: masked instead of bridged.
    for iso in ("2021-03-02", "2021-03-05", "2021-03-08"):
        t = int(np.searchsorted(sessions, _day(iso)))
        assert sessions[t] == _day(iso)
        assert mask[t, IDX["mkt_ret_mean_1d"]] == 0, iso
    t_ok = int(np.searchsorted(sessions, _day("2021-03-09")))
    assert mask[t_ok, IDX["mkt_ret_mean_1d"]] == 1

    # The 30-bar volume z-score is masked while its window mixes two volume sources.
    z = IDX["btc_quote_vol_zscore_30d"]
    t_mix = int(np.searchsorted(sessions, switch_day + 5))
    t_clean = int(np.searchsorted(sessions, switch_day + 31))
    assert mask[t_mix, z] == 0 and feats[t_mix, z] == 0.0
    assert mask[t_clean, z] == 1
    assert mask[t_mix, IDX["btc_preopen_ret_1d"]] == 1


def test_duplicate_bars_are_rejected() -> None:
    rows = _synthetic_rows(n_symbols=3, n_days=30)
    dup = {
        k: (v if k.startswith("funding_") else np.concatenate([v, v[:1]])) for k, v in rows.items()
    }
    with pytest.raises(ValueError, match="duplicate"):
        _panel(dup)


def test_write_feature_block_roundtrip_and_manifest(tmp_path: Path) -> None:
    rows = _synthetic_rows(seed=31)
    panel = _panel(rows)
    sessions = _weekday_sessions("2021-01-04", "2021-05-28")
    feats, mask = compute_crypto_context(sessions, panel, min_pairs=5)
    out_dir = tmp_path / "blocks" / "US" / "crypto_context"
    tickers = ["AAA", "BBB", "CCC"]
    manifest = write_feature_block(
        out_dir,
        features=feats,
        mask=mask,
        feature_names=NAMES,
        session_epochs=sessions,
        extra={"block": "crypto_context", "market": "US"},
        tickers=tickers,
    )
    # The grid a block is aligned to is stated in full: every session and the ticker-list hash
    # (the SHA-256 of the canonical `tickers.json` text, i.e. of `json.dumps(tickers)`).
    assert manifest["session_epochs"] == sessions.tolist()
    assert manifest["n_tickers"] == 3
    assert manifest["tickers_sha256"] == hashlib.sha256(json.dumps(tickers).encode()).hexdigest()
    assert manifest["tickers_sha256"] == tickers_sha256(tickers)
    assert tickers_sha256(["BBB", "AAA", "CCC"]) != manifest["tickers_sha256"]  # order matters
    loaded_f = np.load(out_dir / "features.npy")
    loaded_m = np.load(out_dir / "mask.npy")
    assert loaded_f.dtype == np.float32 and loaded_m.dtype == np.uint8
    assert np.array_equal(loaded_f, feats) and np.array_equal(loaded_m, mask)
    on_disk = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == manifest
    assert on_disk["feature_names"] == list(NAMES)
    assert on_disk["shape"] == [len(sessions), len(NAMES)]
    assert on_disk["max_session_epoch_day"] < PRE_2024_EPOCH_DAY
    for fname in ("features.npy", "mask.npy"):
        digest = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
        assert on_disk["files"][fname]["sha256"] == digest
    cov = coverage_by_year(mask, sessions, NAMES)
    assert cov["btc_preopen_ret_1d"]["2021"] > 90.0
    assert on_disk["coverage_pct_by_year"] == cov

    bad = feats.copy()
    bad[3, 2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        write_feature_block(
            tmp_path / "bad", features=bad, mask=mask, feature_names=NAMES, session_epochs=sessions
        )
    with pytest.raises(SealViolationError):
        write_feature_block(
            tmp_path / "bad2",
            features=feats,
            mask=mask,
            feature_names=NAMES,
            session_epochs=sessions + 2000,
        )
    with pytest.raises(ValueError, match="float32"):
        write_feature_block(
            tmp_path / "bad3",
            features=feats.astype(np.float64),
            mask=mask,
            feature_names=NAMES,
            session_epochs=sessions,
        )

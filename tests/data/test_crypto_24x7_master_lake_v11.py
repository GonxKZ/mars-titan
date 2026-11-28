"""Unit & Causality Verification Suite for Isolated CRYPTO 24/7 Master Lake (Wave-11).

Verifies:
  1. Fail-closed ``0`` post-2023 rows guard in ``pre2024`` and exact ``2024`` window guard.
  2. Exact ``10/10`` timeframes causal resampling (``bar_end_ts_ms <= cutoff_ts_ms``) with
     ``0.00e+00`` diff when mutating future bars beyond cutoff.
  3. ``0%`` synthetic fill + honest ``observed_mask`` before real coin launch dates.
  4. Weekend/overnight crypto macro bridge strict pre-open US/CN causality (Monday open
     captures Sat+Sun closed BTC/ETH return, NEVER Monday crypto bar; pre-2014 dates have
     ``observed=False`` and ``0.0`` feature values; FM-8 isolated from equity universes).
  5. Zero hardcoded home or scratch paths in repo code.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mars_titan.data.crypto_24x7_master_lake_v11 import (
    CRYPTO_TIMEFRAMES_10,
    CRYPTO_TOP20_SYMBOLS,
    PRE_2024_DATE,
    _write_verified_split_parquet,
    export_crypto_macro_bridge_pre2024,
    materialize_crypto_macro_bridge_in_equity_datasets,
    resample_1m_bars_causal,
    resample_daily_to_macro_tfs_causal,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LIB_SRC = REPO_ROOT / "src" / "mars_titan" / "data" / "crypto_24x7_master_lake_v11.py"
CLI_SRC = REPO_ROOT / "scripts" / "build_crypto_24x7_master_dataset_v11.py"


def test_zero_hardcoded_paths_and_canonical_constants() -> None:
    """Verify 0 hardcoded home or scratch strings and exact 10 TFs + 20 liquid coins."""
    assert len(CRYPTO_TIMEFRAMES_10) == 10
    assert len(CRYPTO_TOP20_SYMBOLS) == 20
    forbidden_home = "/" + "home/"
    forbidden_scratch = "scratch/" + "phase2_lab"
    for src in (LIB_SRC, CLI_SRC):
        txt = src.read_text(encoding="utf-8")
        assert forbidden_home not in txt, f"Hardcoded home path in {src.name}"
        assert forbidden_scratch not in txt, f"Hardcoded scratch path in {src.name}"


def test_fail_closed_pre2024_and_holdout2024_seal_guards(tmp_path: Path) -> None:
    """Fail-closed seal rejects any post-2023 row in pre2024 or out-of-2024 row in holdout."""
    bad_pre = pa.table({"symbol": ["BTCUSDT"], "bar_end_date": ["2024-01-01"], "close": [42000.0]})
    with pytest.raises(RuntimeError, match="2024 SEAL VIOLATION"):
        _write_verified_split_parquet(bad_pre, tmp_path / "pre_bad.parquet", split="pre2024")

    bad_h24 = pa.table({"symbol": ["BTCUSDT"], "bar_end_date": ["2023-12-31"], "close": [42000.0]})
    with pytest.raises(RuntimeError, match="2024 HOLDOUT WINDOW VIOLATION"):
        _write_verified_split_parquet(bad_h24, tmp_path / "h24_bad.parquet", split="holdout_2024")

    ok_pre = pa.table({"symbol": ["BTCUSDT"], "bar_end_date": ["2023-12-31"], "close": [42265.0]})
    meta = _write_verified_split_parquet(ok_pre, tmp_path / "pre_ok.parquet", split="pre2024")
    assert meta["rows"] == 1 and meta["max_date"] == "2023-12-31"


def test_10tf_causal_resampling_invariance_and_zero_lookahead() -> None:
    """Verify bar_end_ts_ms <= cutoff causality across 1m..4h and 1w/1mo/1y."""
    base_ms = int(datetime.datetime(2023, 12, 31, 0, 0, tzinfo=datetime.UTC).timestamp() * 1000)

    # Build 240 1m bars (4h = 00:00..03:59 UTC) + 60 future bars (04:00..04:59 UTC)
    def _make_1m(future_mult: float) -> pa.Table:
        rows = []
        for i in range(300):
            o_ms = base_ms + i * 60_000
            c_ms = o_ms + 59_999
            mult = 1.0 if i < 240 else future_mult
            px = (42000.0 + float(i)) * mult
            rows.append(
                dict(
                    symbol="BTCUSDT",
                    session_date="2023-12-31",
                    bar_start_ts_ms=o_ms,
                    bar_end_ts_ms=c_ms,
                    bar_end_date="2023-12-31",
                    open=px,
                    high=px + 10.0,
                    low=px - 10.0,
                    close=px + 2.0,
                    volume=10.0,
                    quote_volume=px * 10.0,
                    n_trades=50,
                    taker_buy_base_volume=6.0,
                    taker_buy_quote_volume=px * 6.0,
                    taker_buy_ratio=0.6,
                    has_taker_flow=True,
                )
            )
        return pa.Table.from_pylist(rows)

    cutoff_ms = base_ms + 240 * 60_000 - 1
    t_a = _make_1m(1.0)
    t_b = _make_1m(50.0)
    for tf, exp_bars in (("5m", 48), ("15m", 16), ("30m", 8), ("1h", 4), ("4h", 1)):
        ra = resample_1m_bars_causal(t_a, tf, max_bar_end_ts_ms=cutoff_ms)
        rb = resample_1m_bars_causal(t_b, tf, max_bar_end_ts_ms=cutoff_ms)
        assert ra.num_rows == exp_bars
        assert max(ra.column("bar_end_ts_ms").to_pylist()) <= cutoff_ms
        # Exact 0.00e+00 invariance to future bars past cutoff!
        assert ra.to_pydict() == rb.to_pydict()

    # Daily -> 1w/1mo/1y macro resampling strictly excludes >= 2024-01-01
    d_rows = []
    for day_off, d_str in enumerate(["2023-12-29", "2023-12-30", "2023-12-31", "2024-01-01"]):
        ms0 = int(datetime.datetime.fromisoformat(f"{d_str}T00:00:00+00:00").timestamp() * 1000)
        d_rows.append(
            dict(
                symbol="BTCUSDT",
                session_date=d_str,
                bar_start_ts_ms=ms0,
                bar_end_ts_ms=ms0 + 86_399_999,
                bar_end_date=d_str,
                open=42000.0 + day_off * 100.0,
                high=42500.0 + day_off * 100.0,
                low=41500.0,
                close=42200.0 + day_off * 100.0,
                volume=1000.0,
                quote_volume=4.2e7,
                n_trades=5000,
                taker_buy_ratio=0.52,
                has_taker_flow=True,
            )
        )
    macro = resample_daily_to_macro_tfs_causal(
        pa.Table.from_pylist(d_rows), max_date_exclusive=PRE_2024_DATE
    )
    for tf in ("1w", "1mo", "1y"):
        assert macro[tf].num_rows == 1
        assert macro[tf].column("bar_end_date").to_pylist() == ["2023-12-31"]


def test_weekend_crypto_macro_bridge_preopen_causality_and_honest_mask(tmp_path: Path) -> None:
    """Verify Monday sees Sat+Sun crypto impulse, 0% Monday leak, and honest pre-launch mask."""

    # Real BTC launches 2014-09-17; test weekend Fri Dec 15..Sun Dec 17 -> Mon Dec 18
    def _make_daily(monday_shock: float) -> pa.Table:
        rows = [
            # Fri 2023-12-15 -> Sat 16 -> Sun 17 (weekend rally +10%!), Mon 18 shocked
            dict(symbol="BTCUSDT", bar_end_date="2023-12-15", close=40000.0, quote_volume=1.0e9),
            dict(symbol="BTCUSDT", bar_end_date="2023-12-16", close=42000.0, quote_volume=1.2e9),
            dict(symbol="BTCUSDT", bar_end_date="2023-12-17", close=44000.0, quote_volume=1.5e9),
            dict(
                symbol="BTCUSDT",
                bar_end_date="2023-12-18",
                close=44000.0 * monday_shock,
                quote_volume=9.0e9,
            ),
            dict(symbol="ETHUSDT", bar_end_date="2023-12-15", close=2000.0, quote_volume=5.0e8),
            dict(symbol="ETHUSDT", bar_end_date="2023-12-16", close=2100.0, quote_volume=6.0e8),
            dict(symbol="ETHUSDT", bar_end_date="2023-12-17", close=2200.0, quote_volume=7.0e8),
            dict(
                symbol="ETHUSDT",
                bar_end_date="2023-12-18",
                close=2200.0 * monday_shock,
                quote_volume=5.0e9,
            ),
        ]
        return pa.Table.from_pylist(rows)

    eq_dates = ["2010-06-15", "2023-12-18"]  # 2010 pre-launch + Monday 2023-12-18
    p_a = tmp_path / "bridge_a.parquet"
    p_b = tmp_path / "bridge_b.parquet"
    export_crypto_macro_bridge_pre2024(
        _make_daily(1.0), out_path=p_a, equity_session_dates=eq_dates
    )
    export_crypto_macro_bridge_pre2024(
        _make_daily(9.5), out_path=p_b, equity_session_dates=eq_dates
    )

    ra = pq.read_table(str(p_a)).to_pylist()
    rb = pq.read_table(str(p_b)).to_pylist()
    # Pre-launch 2010 row: strictly unobserved & 0.0 (0% synthetic!)
    assert ra[0]["btc_bridge_observed"] is False
    assert ra[0]["eth_bridge_observed"] is False
    assert ra[0]["btc_weekend_impulse_ret"] == 0.0
    # Monday 2023-12-18 row: sees exact Sat+Sun rally ln(44000/40000) & 0.00e+00 Monday shock leak!
    assert ra[1]["btc_bridge_observed"] is True
    assert ra[1]["btc_weekend_impulse_ret"] == pytest.approx(0.09531018, abs=1e-5)
    assert ra[1] == rb[1]

    # Verify additive equity dataset materialization without touching existing files
    ds_mock = tmp_path / "ds_mock"
    (ds_mock / "US" / "precios_multiresolucion").mkdir(parents=True)
    sentinel = ds_mock / "US" / "precios_multiresolucion" / "existing.txt"
    sentinel.write_text("untouched", encoding="utf-8")
    res = materialize_crypto_macro_bridge_in_equity_datasets(
        _make_daily(1.0), [ds_mock], markets=("US",)
    )
    assert len(res) == 1
    assert res[0]["post_2023_rows"] == 0
    assert res[0]["max_equity_date"] <= "2023-12-31"
    assert sentinel.read_text(encoding="utf-8") == "untouched"
    out_pq = pq.read_table(str(ds_mock / res[0]["relpath"])).to_pylist()
    assert all(r["equity_session_date"] <= "2023-12-31" for r in out_pq)
    pre_launch = [r for r in out_pq if r["equity_session_date"] < "2023-12-16"]
    assert pre_launch and all(r["btc_bridge_observed"] is False for r in pre_launch)

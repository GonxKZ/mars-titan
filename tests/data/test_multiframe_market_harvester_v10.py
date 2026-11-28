"""Offline unit tests for zero-synthetic multi-resolution market lake harvester v10."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mars_titan.data.multiframe_market_harvester_v10 import (
    aggregate_intraday_timeframes,
    build_daily_monthly_yearly,
    build_us_alias_map,
    classify_sessions_and_buckets,
    compute_daily_intraday_microstructure,
    sanitize_and_dedupe_1m,
)


def test_us_alias_map_handles_hyphen_and_dot_classes() -> None:
    amap = build_us_alias_map(["AAPL", "AGM-A", "BRK-B", "PBR-A"])
    assert amap["AAPL"] == "AAPL"
    assert amap["AGM.A"] == "AGM-A"
    assert amap["AGM-A"] == "AGM-A"
    assert amap["BRK.B"] == "BRK-B"
    assert amap["PBR.A"] == "PBR-A"


def test_us_dst_classification_and_zero_synthetic_aggregation() -> None:
    # Winter (EST = UTC-5): 09:30 ET = 14:30 UTC; Summer (EDT = UTC-4): 09:30 ET = 13:30 UTC
    rows = [
        # Pre-market winter (09:25 ET -> 14:25 UTC)
        dict(
            ticker="AAPL",
            timestamp_utc="2023-01-03T14:25:00Z",
            open=100.0,
            high=100.5,
            low=99.8,
            close=100.2,
            volume=500.0,
            source_priority=0,
        ),
        # RTH winter first 5m bucket (09:30..09:34 ET)
        dict(
            ticker="AAPL",
            timestamp_utc="2023-01-03T14:30:00Z",
            open=101.0,
            high=102.0,
            low=100.5,
            close=101.5,
            volume=1000.0,
            source_priority=0,
        ),
        # Duplicate from lower priority source (must be dropped!)
        dict(
            ticker="AAPL",
            timestamp_utc="2023-01-03T14:30:00Z",
            open=999.0,
            high=999.0,
            low=999.0,
            close=999.0,
            volume=9999.0,
            source_priority=1,
        ),
        dict(
            ticker="AAPL",
            timestamp_utc="2023-01-03T14:34:00Z",
            open=101.5,
            high=103.0,
            low=101.0,
            close=102.5,
            volume=2000.0,
            source_priority=0,
        ),
        # RTH winter closing 30m bucket (15:45 ET -> 20:45 UTC)
        dict(
            ticker="AAPL",
            timestamp_utc="2023-01-03T20:45:00Z",
            open=104.0,
            high=105.0,
            low=103.5,
            close=104.8,
            volume=3000.0,
            source_priority=0,
        ),
        # Post-market winter (16:05 ET -> 21:05 UTC)
        dict(
            ticker="AAPL",
            timestamp_utc="2023-01-03T21:05:00Z",
            open=105.0,
            high=105.2,
            low=104.9,
            close=105.1,
            volume=400.0,
            source_priority=0,
        ),
        # Summer EDT RTH (09:30 ET -> 13:30 UTC)
        dict(
            ticker="AAPL",
            timestamp_utc="2023-07-03T13:30:00Z",
            open=190.0,
            high=191.0,
            low=189.5,
            close=190.5,
            volume=1500.0,
            source_priority=0,
        ),
        # Corrupt bar (negative price -> dropped!)
        dict(
            ticker="AAPL",
            timestamp_utc="2023-07-03T13:31:00Z",
            open=-1.0,
            high=191.0,
            low=189.5,
            close=190.5,
            volume=100.0,
            source_priority=0,
        ),
    ]
    df = sanitize_and_dedupe_1m(pd.DataFrame(rows))
    assert len(df) == 6  # dropped 1 duplicate + 1 corrupt
    df = classify_sessions_and_buckets(df, "US")

    # Verify session types: 1 pre, 4 rth, 1 post
    assert int((df["session_type"] == 1).sum()) == 1
    assert int((df["session_type"] == 0).sum()) == 4
    assert int((df["session_type"] == 2).sum()) == 1

    tfs = aggregate_intraday_timeframes(df, "US")
    # Zero synthetic bars: only buckets with actual 1m prints exist!
    # Winter day had 2 distinct 5m buckets (09:30 & 15:45); summer day had 1 -> total 3 bars
    assert len(tfs["5m"]) == 3
    first_5m = tfs["5m"].iloc[0]
    assert first_5m["open"] == pytest.approx(101.0)
    assert first_5m["high"] == pytest.approx(103.0)
    assert first_5m["low"] == pytest.approx(100.5)
    assert first_5m["close"] == pytest.approx(102.5)
    assert first_5m["volume"] == pytest.approx(3000.0)
    assert int(first_5m["n_bars_1m"]) == 2
    # Exact RTH volume conservation across EVERY timeframe
    rth_vol = float(df.loc[df["session_type"] == 0, "volume"].sum())
    for tf, tdf in tfs.items():
        assert float(tdf["volume"].sum()) == pytest.approx(rth_vol), f"Volume mismatch on {tf}"
        assert (tdf["high"] >= tdf["open"]).all()
        assert (tdf["high"] >= tdf["close"]).all()
        assert (tdf["low"] <= tdf["open"]).all()
        assert (tdf["low"] <= tdf["close"]).all()
        assert (tdf["n_bars_1m"] >= 1).all()


def test_cn_session_bucketing_excludes_lunch_and_builds_dmy(tmp_path: Path) -> None:
    # Build CN 1m bars in Asia/Shanghai (UTC+8): 09:30, 11:30, lunch 12:15 (excl.), 13:01, 15:00
    rows = [
        dict(
            ticker="600519.SS",
            timestamp_utc="2023-06-01T01:30:00Z",
            open=1700.0,
            high=1710.0,
            low=1695.0,
            close=1705.0,
            volume=100.0,
            source_priority=0,
        ),
        dict(
            ticker="600519.SS",
            timestamp_utc="2023-06-01T03:30:00Z",
            open=1705.0,
            high=1715.0,
            low=1702.0,
            close=1712.0,
            volume=200.0,
            source_priority=0,
        ),
        # Lunch stray timestamp (12:15 CST = 04:15 UTC) must NOT be RTH!
        dict(
            ticker="600519.SS",
            timestamp_utc="2023-06-01T04:15:00Z",
            open=1712.0,
            high=1712.0,
            low=1712.0,
            close=1712.0,
            volume=50.0,
            source_priority=0,
        ),
        dict(
            ticker="600519.SS",
            timestamp_utc="2023-06-01T05:01:00Z",
            open=1713.0,
            high=1720.0,
            low=1710.0,
            close=1718.0,
            volume=300.0,
            source_priority=0,
        ),
        dict(
            ticker="600519.SS",
            timestamp_utc="2023-06-01T07:00:00Z",
            open=1718.0,
            high=1730.0,
            low=1715.0,
            close=1725.0,
            volume=400.0,
            source_priority=0,
        ),
        # Post-2023 extension bar
        dict(
            ticker="600519.SS",
            timestamp_utc="2024-01-02T01:30:00Z",
            open=1730.0,
            high=1740.0,
            low=1720.0,
            close=1735.0,
            volume=500.0,
            source_priority=0,
        ),
    ]
    df = classify_sessions_and_buckets(sanitize_and_dedupe_1m(pd.DataFrame(rows)), "CN")
    # Lunch bar marked non-RTH
    assert int((df["session_type"] == 0).sum()) == 5
    tfs = aggregate_intraday_timeframes(df, "CN")
    # 4h CN is 1 bar per trading day -> 2 bars total (2023-06-01 and 2024-01-02)
    assert len(tfs["4h"]) == 2
    assert float(tfs["4h"].iloc[0]["volume"]) == pytest.approx(1000.0)  # excludes 50 lunch vol

    micro = compute_daily_intraday_microstructure(df, tfs["5m"])
    assert len(micro) == 2

    # Create mock prepared-v3.1 daily anchor (split-adjusted at 0.5x)
    prep = tmp_path / "prepared"
    p_dir = prep / "CN" / "600519.SS"
    p_dir.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame(
                [
                    dict(
                        session="2023-06-01",
                        open=850.0,
                        high=865.0,
                        low=847.5,
                        close=862.5,
                        volume=1000.0,
                    ),
                    dict(
                        session="2023-06-02",
                        open=862.5,
                        high=870.0,
                        low=860.0,
                        close=868.0,
                        volume=900.0,
                    ),
                ]
            )
        ),
        p_dir / "prices.parquet",
    )
    out_cn = tmp_path / "lake" / "CN"
    stats = build_daily_monthly_yearly(prep, "CN", ["600519.SS"], micro, out_cn)
    assert stats["daily_rows_pre2024"] == 2
    assert stats["daily_rows_post2023"] == 1
    assert stats["monthly_rows"] == 2
    assert stats["yearly_rows"] == 2

    d23 = pq.read_table(out_cn / "1d" / "2023.parquet").to_pandas()
    row0 = d23.loc[d23["session_date"] == "2023-06-01"].iloc[0]
    row1 = d23.loc[d23["session_date"] == "2023-06-02"].iloc[0]
    assert bool(row0["has_intraday"]) is True
    assert float(row0["adj_factor"]) == pytest.approx(862.5 / 1725.0)
    assert bool(row1["has_intraday"]) is False
    assert np.isnan(float(row1["rv_5m"]))

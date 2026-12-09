"""Exhaustive TDD, Property-Based (#1694), Mutation-Kill & Live-Seal Tests for V15 Tier B Part 9.

Tests ``mars_titan.v15.tier_b.high_density_public_sources`` and the live harvested
``/home/gpic/.local/state/mars-titan/v15_high_density_sources/`` data layer across:
1. Security hardening (HTTPS allowlist / SSRF rejection, challenge detection, zip-bomb/traversal).
2. Exact DST-aware PIT clock laws (FRED H.4.1 Thu 16:30 ET -> Fri open, CFTC Fri 15:30 ET ->
   Crypto vs next US open for Equities, Ken French T+1 US open, Binance exact 8h settlement +
   .CHECKSUM verification, FINRA T+1 US open — NEVER same-day!).
3. Strict Mode A (< 2024-01-01T00:00:00Z) seal enforcement on all clocks & ISO date columns.
4. Pack 1..5 real-format parsers & causal derived composites (exact USD unit reconciliation for
   ``fed_net_liquidity_usd = WALCL*1e6 - WTREGEN*1e6 - RRPONTSYD*1e9``, causal COT z-scores,
   Ken French %->decimal & -99.99 sentinel handling, Binance market aggregate max-avail clock,
   FINRA market breadth & per-symbol deduplication).
5. Unified 2-Dataset Connector (``HighDensitySourceBundle`` +
   ``align_high_density_sources_to_unified_tape``):
   - Literal ``0.000e+00`` FM-8 cross-market bleed,
   - Literal ``0.000e+00`` prefix-truncation drift,
   - Literal ``0.000e+00`` row-permutation drift,
   - Literal ``0.000e+00`` Dataset 1 vs Dataset 2 raw feature deduplication parity on 2000+ rows,
   - Honest tri-state ``FRESH (+1) / STALE_PIT (0) / ERA_ABSENT (-1)`` (1950 US = ERA_ABSENT),
   - Scale-safe FP64 causal rolling standardization across ``2^-500 .. 1e308`` emitting pure
     IEEE ``np.float32`` neural tensors (strictly pure FP32/FP64 precision).
6. #1694 Hypothesis (``derandomize=True``) bug-to-property suites covering full input domains.
7. Genuine production-code mutation-kill tests proving lookahead/seal/FM-8/checksum leaks are
   caught deterministically.
8. Live read-only disk Mode A cryptographic SHA-256, seal, and ``<= 450 MiB`` budget checks.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import math
import os
import struct
import subprocess
import tracemalloc
import zipfile
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import mars_titan.v15.tier_b.high_density_public_sources as hd_mod
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    PADDING_ASSET_UID,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.tier_b.high_density_public_sources import (
    CFTC_KNOWN_OUTAGE_RELEASE_OVERRIDES,
    DISK_BUDGET_BYTES,
    HIGH_DENSITY_FEATURE_NAMES,
    NON_STRICT_PIT_FEATURE_SET,
    PACK1_FRED_SPECS,
    ChecksumMismatchError,
    HarvestReceipt,
    HighDensitySourceBundle,
    align_high_density_sources_to_unified_tape,
    assert_high_density_mode_a_sealed,
    build_binance_funding_market_aggregate,
    build_cross_market_fx_stress_bridge,
    build_fed_net_liquidity_composite,
    causal_rolling_zscore_fp64,
    compute_cftc_pit_clocks,
    compute_fred_pit_clocks,
    curl_fetch_https_ipv4,
    datetime_to_utc_ns,
    et_clock_to_utc_ns,
    harvest_binance_um_funding_pack4,
    is_challenge_page,
    is_us_federal_business_day,
    is_us_federal_holiday,
    next_us_federal_and_xnys_business_day,
    parse_binance_funding_zip,
    parse_cftc_disagg_zip,
    parse_cftc_legacy_zip,
    parse_cftc_tff_zip,
    parse_finra_cnms_txt,
    parse_fred_pack1_csv,
    parse_ken_french_daily_zip,
    split_high_density_mode_a_mode_b,
    validate_public_source_url,
    verify_binance_zip_checksum,
)
from mars_titan.v15.tier_b.unified_2dataset_tape import (
    DAILY_ONLY_FEATURE_SCHEMA,
    Unified2DatasetTape,
    UnifiedDatasetId,
    canonical_session_landmark_ts_ns,
)

LIVE_STATE_ROOT = Path("/home/gpic/.local/state/mars-titan/v15_high_density_sources")
_NY_TZ = ZoneInfo("America/New_York")


def _make_zip_bytes(inner_name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(inner_name, text.encode("utf-8"))
    return buf.getvalue()


def _utc_ns(y: int, m: int, d: int, hh: int = 0, mm: int = 0, ss: int = 0) -> int:
    return datetime_to_utc_ns(dt.datetime(y, m, d, hh, mm, ss, tzinfo=dt.UTC))


def _build_fixture_bundle() -> HighDensitySourceBundle:
    """Build deterministic multi-era offline HighDensitySourceBundle across all 5 packs."""
    # Pack 1: FRED series + Fed Net Liquidity + FX/stress bridge
    walcl_csv = (
        b"observation_date,WALCL\n"
        b"2023-11-29,7795000\n"
        b"2023-12-06,7737000\n"
        b"2023-12-13,7739000\n"
        b"2023-12-20,7724000\n"
    )
    wtregen_csv = (
        b"observation_date,WTREGEN\n"
        b"2023-11-29,700000\n"
        b"2023-12-06,680000\n"
        b"2023-12-13,690000\n"
        b"2023-12-20,720000\n"
    )
    rrp_csv = (
        b"observation_date,RRPONTSYD\n"
        b"2023-11-29,914.0\n"
        b"2023-12-06,846.0\n"
        b"2023-12-13,823.0\n"
        b"2023-12-20,779.0\n"
    )
    dff_csv = (
        b"observation_date,DFF\n1955-01-03,1.50\n"
        b"2023-12-01,5.33\n2023-12-15,5.33\n2023-12-22,5.33\n"
    )
    sofr_csv = b"observation_date,SOFR\n2023-12-01,5.37\n2023-12-15,5.31\n2023-12-22,5.32\n"
    nfci_csv = b"observation_date,NFCI\n2023-12-01,-0.45\n2023-12-08,-0.47\n2023-12-15,-0.50\n"
    dexchus_csv = (
        b"observation_date,DEXCHUS\n"
        b"2023-11-17,7.17\n"
        b"2023-11-24,7.15\n"
        b"2023-12-01,7.13\n"
        b"2023-12-08,7.16\n"
        b"2023-12-15,7.12\n"
        b"2023-12-20,7.14\n"
        b"2023-12-22,7.13\n"
    )
    fred_frames = {
        "WALCL": parse_fred_pack1_csv(walcl_csv, "WALCL"),
        "WTREGEN": parse_fred_pack1_csv(wtregen_csv, "WTREGEN"),
        "RRPONTSYD": parse_fred_pack1_csv(rrp_csv, "RRPONTSYD"),
        "DFF": parse_fred_pack1_csv(dff_csv, "DFF"),
        "SOFR": parse_fred_pack1_csv(sofr_csv, "SOFR"),
        "NFCI": parse_fred_pack1_csv(nfci_csv, "NFCI"),
        "DEXCHUS": parse_fred_pack1_csv(dexchus_csv, "DEXCHUS"),
    }
    fed_liq = build_fed_net_liquidity_composite(
        fred_frames["WALCL"], fred_frames["WTREGEN"], fred_frames["RRPONTSYD"]
    )
    fx_bridge = build_cross_market_fx_stress_bridge(fred_frames, fed_liq)

    # Pack 2: CFTC Legacy + TFF + Disagg
    leg_csv = (
        '"Market and Exchange Names","As of Date in Form YYMMDD","As of Date in Form YYYY-MM-DD",'
        '"CFTC Contract Market Code","Open Interest (All)","Noncommercial Positions-Long (All)",'
        '"Noncommercial Positions-Short (All)","Noncommercial Positions-Spreading (All)",'
        '"Commercial Positions-Long (All)","Commercial Positions-Short (All)"\n'
        '"E-MINI S&P 500 - CME",231205,2023-12-05,13874A,'
        "2100000,500000,600000,10000,1200000,1100000\n"
        '"E-MINI S&P 500 - CME",231212,2023-12-12,13874A,'
        "2200000,560000,580000,10000,1250000,1200000\n"
        '"E-MINI S&P 500 - CME",231219,2023-12-19,13874A,'
        "2300000,650000,550000,10000,1250000,1300000\n"
        '"BITCOIN - CME",231212,2023-12-12,133741,25000,15000,12000,500,5000,7000\n'
        '"BITCOIN - CME",231219,2023-12-19,133741,28000,18000,11000,500,5000,9000\n'
    )
    cot_legacy = parse_cftc_legacy_zip(_make_zip_bytes("annual.txt", leg_csv))
    tff_csv = (
        '"Market_and_Exchange_Names","As_of_Date_In_Form_YYMMDD","Report_Date_as_YYYY-MM-DD",'
        '"CFTC_Contract_Market_Code","Open_Interest_All","Dealer_Positions_Long_All",'
        '"Dealer_Positions_Short_All","Asset_Mgr_Positions_Long_All",'
        '"Asset_Mgr_Positions_Short_All",'
        '"Lev_Money_Positions_Long_All","Lev_Money_Positions_Short_All"\n'
        '"E-MINI S&P 500 - CME",231212,2023-12-12,13874A,'
        "2200000,400000,300000,1100000,600000,500000,700000\n"
        '"E-MINI S&P 500 - CME",231219,2023-12-19,13874A,'
        "2300000,410000,310000,1150000,580000,550000,650000\n"
    )
    cot_tff = parse_cftc_tff_zip(_make_zip_bytes("FinFutYY.txt", tff_csv))
    disagg_csv = (
        '"Market_and_Exchange_Names","As_of_Date_In_Form_YYMMDD","Report_Date_as_YYYY-MM-DD",'
        '"CFTC_Contract_Market_Code","Open_Interest_All","Prod_Merc_Positions_Long_All",'
        '"Prod_Merc_Positions_Short_All","Swap_Positions_Long_All","Swap__Positions_Short_All",'
        '"M_Money_Positions_Long_All","M_Money_Positions_Short_All"\n'
        '"GOLD - COMEX",231212,2023-12-12,088691,500000,50000,150000,80000,180000,200000,90000\n'
        '"GOLD - COMEX",231219,2023-12-19,088691,520000,52000,155000,82000,185000,220000,85000\n'
    )
    cot_disagg = parse_cftc_disagg_zip(_make_zip_bytes("f_year.txt", disagg_csv))

    # Pack 3: Ken French
    kf_3f_text = (
        "This file was created by using CRSP.\n\n"
        ",Mkt-RF,SMB,HML,RF\n"
        "19500103,   0.50,  -0.10,   0.20,   0.01\n"
        "20231215,   0.35,   0.12,  -0.25,   0.02\n"
        "20231218,   0.45,  -0.15,   0.10,   0.02\n"
        "20231222,   0.20,   0.05,  -0.05,   0.02\n"
        "\nCopyright Eugene F. Fama and Kenneth R. French\n"
    )
    kf_df = parse_ken_french_daily_zip(
        _make_zip_bytes("F-F_Research_Data_Factors_daily.csv", kf_3f_text), "ff3_daily"
    )

    # Pack 4: Binance Vision UM Funding
    t1_ms = int(_utc_ns(2023, 12, 15, 0, 0) // 1_000_000)
    t2_ms = int(_utc_ns(2023, 12, 15, 8, 0) // 1_000_000)
    t3_ms = int(_utc_ns(2023, 12, 22, 16, 0) // 1_000_000)
    b_btc = parse_binance_funding_zip(
        _make_zip_bytes(
            "BTCUSDT-fundingRate-2023-12.csv",
            f"calc_time,funding_interval_hours,last_funding_rate\n"
            f"{t1_ms},8,0.00010\n{t2_ms},8,0.00020\n{t3_ms},8,0.00035\n",
        ),
        "BTCUSDT",
    )
    b_eth = parse_binance_funding_zip(
        _make_zip_bytes(
            "ETHUSDT-fundingRate-2023-12.csv",
            f"calc_time,funding_interval_hours,last_funding_rate\n"
            f"{t1_ms},8,0.00012\n{t2_ms},8,0.00018\n{t3_ms},8,0.00040\n",
        ),
        "ETHUSDT",
    )
    binance_sym = pd.concat([b_btc, b_eth], ignore_index=True)
    binance_agg = build_binance_funding_market_aggregate(binance_sym)

    # Pack 5: FINRA RegSHO
    finra_txt_1 = (
        b"Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
        b"20231215|AAPL|4000000|100000|10000000|B,Q,N\n"
        b"20231215|MSFT|3000000|50000|5000000|B,Q,N\n"
    )
    finra_txt_2 = (
        b"Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
        b"20231221|AAPL|5500000|120000|10000000|B,Q,N\n"
        b"20231221|MSFT|2000000|40000|5000000|B,Q,N\n"
    )
    f1_sym, f1_mkt = parse_finra_cnms_txt(finra_txt_1)
    f2_sym, f2_mkt = parse_finra_cnms_txt(finra_txt_2)
    finra_sym = pd.concat([f1_sym, f2_sym], ignore_index=True)
    finra_mkt = pd.concat([f1_mkt, f2_mkt], ignore_index=True)

    return HighDensitySourceBundle(
        data_mode=DataMode.MODE_A_PRE2024,
        fred_bridge=fx_bridge,
        fed_net_liquidity=fed_liq,
        cot_legacy=cot_legacy,
        cot_tff=cot_tff,
        cot_disagg=cot_disagg,
        ken_french_daily=kf_df,
        binance_funding_symbol=binance_sym,
        binance_funding_aggregate=binance_agg,
        finra_market_breadth=finra_mkt,
        finra_symbol_daily=finra_sym,
    )


# ---------------------------------------------------------------------------
# 1. Security Hardening (URL Allowlist, Challenge Detection, Zip Safety)
# ---------------------------------------------------------------------------


def test_url_allowlist_rejects_ssrf_and_non_https() -> None:
    assert (
        validate_public_source_url("https://fred.stlouisfed.org/graph/fredgraph.csv?id=WALCL")
        == "https://fred.stlouisfed.org/graph/fredgraph.csv?id=WALCL"
    )
    assert validate_public_source_url("https://www.cftc.gov/files/dea/history/deacot2023.zip")
    for bad_url in (
        "http://fred.stlouisfed.org/graph/fredgraph.csv?id=WALCL",
        "https://169.254.169.254/latest/meta-data/",
        "https://127.0.0.1/admin",
        "https://evil.example.com/fredgraph.csv",
        "https://user:pass@fred.stlouisfed.org/x",
        "file:///etc/passwd",
        "https://fred.stlouisfed.org/x\r\nInjected: 1",
    ):
        with pytest.raises(ValueError):
            validate_public_source_url(bad_url)


def test_challenge_page_detection_and_binance_checksum_fail_closed() -> None:
    assert is_challenge_page(b"<!DOCTYPE html><html><title>Just a moment...</title>cf-chl-</html>")
    assert is_challenge_page(b"<html><body><div class='cf-turnstile'></div></body></html>")
    assert not is_challenge_page(b"observation_date,WALCL\n2023-12-20,7724000\n")

    payload = b"PK\x03\x04sample-zip-archive-bytes"
    good_hex = hashlib.sha256(payload).hexdigest()
    assert verify_binance_zip_checksum(payload, f"{good_hex}  BTCUSDT.zip\n".encode(), "test") == (
        good_hex
    )
    with pytest.raises(ChecksumMismatchError):
        verify_binance_zip_checksum(payload, f"{'0' * 64}  BTCUSDT.zip\n".encode(), "test")
    with pytest.raises(ValueError):
        verify_binance_zip_checksum(payload, b"not-a-valid-sha256", "test")


def test_zip_path_traversal_rejected_fail_closed() -> None:
    bad_zip = _make_zip_bytes("../../etc/passwd", "root:x:0:0")
    with pytest.raises(ValueError, match="Unsafe ZIP member"):
        parse_ken_french_daily_zip(bad_zip, "ff3_daily")


# ---------------------------------------------------------------------------
# 2. Exact DST-Aware PIT Clock Laws (Packs 1..5)
# ---------------------------------------------------------------------------


def test_cftc_dst_aware_pit_clocks_est_edt_and_good_friday_holiday() -> None:
    # Winter EST Tuesday 2023-01-10 -> Fri 2023-01-13 15:30 EST = 20:30:00Z;
    # Mon 2023-01-16 is MLK Day holiday -> equities open Tue 2023-01-17 09:30 EST = 14:30:00Z!
    rel_d, rel_ns, eq_d, eq_ns = compute_cftc_pit_clocks(dt.date(2023, 1, 10))
    assert rel_d == dt.date(2023, 1, 13)
    assert rel_ns == _utc_ns(2023, 1, 13, 20, 30, 0)
    assert eq_d == dt.date(2023, 1, 17)
    assert eq_ns == _utc_ns(2023, 1, 17, 14, 30, 0)

    # Summer EDT Tuesday 2023-07-11 -> Fri 2023-07-14 15:30 EDT = 19:30:00Z;
    # Equities open Mon 2023-07-17 09:30 EDT = 13:30:00Z!
    rel_d2, rel_ns2, eq_d2, eq_ns2 = compute_cftc_pit_clocks(dt.date(2023, 7, 11))
    assert rel_d2 == dt.date(2023, 7, 14)
    assert rel_ns2 == _utc_ns(2023, 7, 14, 19, 30, 0)
    assert eq_d2 == dt.date(2023, 7, 17)
    assert eq_ns2 == _utc_ns(2023, 7, 17, 13, 30, 0)

    # Good Friday week: Tue 2023-04-04 -> Fri 2023-04-07 CLOSED -> delayed Mon 2023-04-10!
    rel_d3, rel_ns3, eq_d3, eq_ns3 = compute_cftc_pit_clocks(dt.date(2023, 4, 4))
    assert rel_d3 == dt.date(2023, 4, 10)
    assert rel_ns3 == _utc_ns(2023, 4, 10, 19, 30, 0)
    assert eq_d3 == dt.date(2023, 4, 11)
    assert eq_ns3 == _utc_ns(2023, 4, 11, 13, 30, 0)


def test_fred_h41_nfci_stlfsi4_and_copper_pit_clocks() -> None:
    # WALCL Wed 2023-12-20 -> H.4.1 Thu 16:30 EST; equity avail Fri 2023-12-22 09:30 EST
    rel_d, rel_ns, eq_d, eq_ns = compute_fred_pit_clocks("WALCL", dt.date(2023, 12, 20))
    assert rel_d == dt.date(2023, 12, 21)
    assert rel_ns == _utc_ns(2023, 12, 21, 21, 30, 0)
    assert eq_d == dt.date(2023, 12, 22)
    assert eq_ns == _utc_ns(2023, 12, 22, 14, 30, 0)

    # Thanksgiving week WALCL Wed 2023-11-22 -> Thu CLOSED -> Fri 11-24 rel -> Mon 11-27 open!
    rel_t, _, eq_t, _ = compute_fred_pit_clocks("WALCL", dt.date(2023, 11, 22))
    assert rel_t == dt.date(2023, 11, 24)
    assert eq_t == dt.date(2023, 11, 27)

    # PCOPPUSDM 2023-11-01 -> month_end 11-30 + 30d = 12-30 -> next US open 2024-01-02 (Mode B!)
    _, _, cop_d, cop_ns = compute_fred_pit_clocks("PCOPPUSDM", dt.date(2023, 11, 1))
    assert cop_d == dt.date(2024, 1, 2)
    assert cop_ns >= SEAL_CUTOFF_TS_NS


def test_finra_regsho_never_same_day_and_20231229_routes_to_mode_b() -> None:
    txt = (
        b"Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
        b"20231228|AAPL|400|10|1000|B\n"
        b"20231228|AAPL|100|5|500|Q\n"
        b"20231229|AAPL|600|20|1200|B,Q\n"
    )
    sym_df, mkt_df = parse_finra_cnms_txt(txt)
    # Deduplicated by (obs_date, symbol) summing exact int64 volumes!
    r28 = sym_df[sym_df["obs_date"] == "2023-12-28"].iloc[0]
    assert int(r28["short_vol"]) == 500
    assert int(r28["short_exempt_vol"]) == 15
    assert int(r28["total_vol"]) == 1500
    assert math.isclose(float(r28["short_ratio"]), 500.0 / 1500.0, rel_tol=0.0, abs_tol=1e-15)
    # 2023-12-28 available strictly at 2023-12-29 09:30 EST (< SEAL)
    assert int(r28["avail_ts_ns"]) == _utc_ns(2023, 12, 29, 14, 30, 0)
    assert int(r28["avail_ts_ns"]) > int(r28["obs_ts_ns"])

    # 2023-12-29 available strictly at 2024-01-02 09:30 EST -> routed to Mode B!
    sym_a, sym_b = split_high_density_mode_a_mode_b(sym_df)
    mkt_a, mkt_b = split_high_density_mode_a_mode_b(mkt_df)
    assert set(sym_a["obs_date"]) == {"2023-12-28"}
    assert set(sym_b["obs_date"]) == {"2023-12-29"}
    assert set(mkt_a["obs_date"]) == {"2023-12-28"}
    assert set(mkt_b["obs_date"]) == {"2023-12-29"}


# ---------------------------------------------------------------------------
# 3. Pack 1..4 Parsing, Unit Accuracy & Causal Composites
# ---------------------------------------------------------------------------


def test_fed_net_liquidity_exact_usd_units_and_max_avail_clock() -> None:
    # WALCL (Millions) = 7,724,000 -> $7.724T; WTREGEN (Millions) = 720,000 -> $0.720T;
    # RRPONTSYD (Billions) = 779.0 -> $0.779T => Net Liq = $6.225T = 6,225,000,000,000 USD!
    w = parse_fred_pack1_csv(b"observation_date,WALCL\n2023-12-20,7724000\n", "WALCL")
    t = parse_fred_pack1_csv(b"observation_date,WTREGEN\n2023-12-20,720000\n", "WTREGEN")
    r = parse_fred_pack1_csv(
        b"observation_date,RRPONTSYD\n2023-12-20,779.0\n2023-12-21,750.0\n", "RRPONTSYD"
    )
    comp = build_fed_net_liquidity_composite(w, t, r)
    assert len(comp) >= 1
    row = comp.iloc[-1]
    # On 2023-12-22 09:30 EST, WALCL (avail Fri 12-22 09:30), WTREGEN (avail Fri 12-22 09:30),
    # and RRP 12-21 (avail Fri 12-22 09:30) are all known -> 7724 - 720 - 750 = 6254 Bn USD!
    assert math.isclose(float(row["fed_net_liquidity_bn"]), 6254.0, abs_tol=1e-12)
    assert math.isclose(float(row["fed_net_liquidity_usd"]), 6_254_000_000_000.0, abs_tol=1e-3)
    # Never aligned before Thu H.4.1 release!
    thu_open = _utc_ns(2023, 12, 21, 14, 30, 0)
    assert int(comp["avail_ts_ns"].min()) > thu_open
    assert int(comp["release_ts_ns"].min()) == _utc_ns(2023, 12, 21, 21, 30, 0)


def test_ken_french_percent_to_decimal_and_missing_sentinels() -> None:
    txt = (
        "Header line\n\n"
        ",Mkt-RF,SMB,HML,RF\n"
        "19260701,    0.09,   -0.23,  -99.99,    0.01\n"
        "19260702,    0.45, -999.00,   -0.03,    0.01\n"
        "20231229,   -0.28,   -0.30,    0.05,    0.02\n"
        "\nAnnual Factors:\n1927, 30.0, 1.0, 2.0, 3.0\n"
    )
    df = parse_ken_french_daily_zip(_make_zip_bytes("ff3.csv", txt), "ff3_daily")
    assert len(df) == 3  # Annual table ignored cleanly!
    assert math.isclose(float(df.iloc[0]["mkt_rf"]), 0.0009, abs_tol=1e-15)
    assert np.isnan(float(df.iloc[0]["hml"]))  # -99.99 -> NaN!
    assert np.isnan(float(df.iloc[1]["smb"]))  # -999.0 -> NaN!
    assert str(df.iloc[0]["vintage_provenance"]) == "OBSERVED_EXTERNAL_BENCHMARK"
    assert int(df.iloc[0]["market_id"]) == int(MarketId.US_EQ)
    # 2023-12-29 routes to Mode B (T+1 = 2024-01-02)
    df_a, df_b = split_high_density_mode_a_mode_b(df)
    assert len(df_a) == 2 and len(df_b) == 1


def test_binance_aggregate_uses_max_constituent_avail_ts_no_backward_rounding() -> None:
    base_ms = int(_utc_ns(2023, 12, 15, 8, 0) // 1_000_000)
    b1 = parse_binance_funding_zip(
        _make_zip_bytes(
            "a.csv", f"calc_time,funding_interval_hours,last_funding_rate\n{base_ms},8,0.0001\n"
        ),
        "BTCUSDT",
    )
    # Second symbol settles +17 ms later -> aggregate MUST stamp at base + 17ms, NEVER base!
    b2 = parse_binance_funding_zip(
        _make_zip_bytes(
            "b.csv",
            f"calc_time,funding_interval_hours,last_funding_rate\n{base_ms + 17},8,0.0003\n",
        ),
        "ETHUSDT",
    )
    agg = build_binance_funding_market_aggregate(pd.concat([b1, b2], ignore_index=True))
    assert len(agg) == 1
    assert int(agg.iloc[0]["avail_ts_ns"]) == (base_ms + 17) * 1_000_000
    assert int(agg.iloc[0]["fm8_partition_id"]) == int(MarketId.CRYPTO_24X7) * 16 + int(
        InstrumentType.CRYPTO_PERP
    )
    assert math.isclose(float(agg.iloc[0]["mean_funding_rate"]), 0.0002, abs_tol=1e-15)


# ---------------------------------------------------------------------------
# 4. Unified 2-Dataset Connector: FM-8 Isolation, Causality, Era Honesty, Scale Safety
# ---------------------------------------------------------------------------


def test_connector_era_honesty_1950_us_vs_2023_tri_market_and_cftc_clock_split() -> None:
    bundle = _build_fixture_bundle()
    # Row 0: 1950-01-04 US_EQ (only KF 3F available; COT/FINRA/Binance/WALCL/SOFR ERA_ABSENT!)
    # Row 1: 2023-12-22 14:30Z US_EQ (Fri open: Fri 15:30 ET COT NOT released; Tue 12-12 IS!)
    # Row 2: 2023-12-22 21:00Z CRYPTO_PERP (Fri 16:00 EST: Fri 15:30 EST 12-19 COT AVAILABLE!)
    # Row 3: 2023-12-22 02:00Z CN_A (Shanghai Fri morning: no US FINRA, no KF, no Binance!)
    # Row 4: Padding row (asset_uid = -1 -> ALL ERA_ABSENT!)
    dec = np.array(
        [
            canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(1950, 1, 4), event="open"),
            _utc_ns(2023, 12, 22, 14, 30),  # Fri 09:30 EST
            _utc_ns(2023, 12, 22, 21, 0),  # Fri 16:00 EST (after 15:30 EST CFTC release!)
            _utc_ns(2023, 12, 22, 2, 0),
            _utc_ns(2023, 12, 22, 14, 30),
        ],
        dtype=np.int64,
    )
    mkt = np.array(
        [
            MarketId.US_EQ,
            MarketId.US_EQ,
            MarketId.CRYPTO_24X7,
            MarketId.CN_A,
            MarketId.US_EQ,
        ],
        dtype=np.int64,
    )
    inst = np.array(
        [
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.CRYPTO_PERP,
            InstrumentType.SINGLE_STOCK_CN,
            InstrumentType.SINGLE_STOCK_US,
        ],
        dtype=np.int64,
    )
    uid = np.array([101, 101, 301, 201, PADDING_ASSET_UID], dtype=np.int64)
    syms = ["AAPL", "AAPL", "BTCUSDT", "600519", ""]

    res = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_1926_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=dec,
        market_id=mkt,
        instrument_type=inst,
        asset_uid=uid,
        symbols=syms,
    )
    name_to_idx = {n: i for i, n in enumerate(res.feature_names)}
    assert res.scaled_features_fp32.dtype == np.float32
    assert res.raw_features_fp64.dtype == np.float64
    assert res.presence_i8.dtype == np.int8

    # 1950 US: KF mkt_rf FRESH (+1), while Fed Net Liq, COT, Binance, FINRA = ERA_ABSENT (-1)!
    assert res.presence_i8[0, name_to_idx["p3_kf_mkt_rf"]] == EraTag.FRESH
    for absent_col in (
        "p1_fed_net_liq_bn",
        "p1_sofr_minus_dff_bps",
        "p2_cot_sp500_net_spec_pct_oi",
        "p4_binance_mkt_funding_mean",
        "p5_finra_mkt_short_ratio_vw",
        "p5_finra_sym_short_ratio",
    ):
        c = name_to_idx[absent_col]
        assert res.presence_i8[0, c] == EraTag.ERA_ABSENT
        assert res.raw_features_fp64[0, c] == 0.0
        assert res.scaled_features_fp32[0, c] == np.float32(0.0)

    # 2023-12-22 09:30 EST US_EQ: sees 12-12 COT (Mon 12-18), NOT 12-19 COT (releases 15:30 EST!)
    c_sp = name_to_idx["p2_cot_sp500_net_spec_pct_oi"]
    assert res.presence_i8[1, c_sp] == EraTag.FRESH
    assert math.isclose(
        res.raw_features_fp64[1, c_sp], (560000 - 580000) / 2200000.0, abs_tol=1e-12
    )
    # US_EQ sees FINRA AAPL from 2023-12-21 (avail Fri 12-22 09:30 EST) and ZERO Binance!
    assert math.isclose(
        res.raw_features_fp64[1, name_to_idx["p5_finra_sym_short_ratio"]], 0.55, abs_tol=1e-12
    )
    assert res.presence_i8[1, name_to_idx["p4_binance_sym_funding_rate"]] == EraTag.ERA_ABSENT

    # 2023-12-22 16:00 EST CRYPTO_PERP: sees 2023-12-19 COT (released 15:30 EST = 20:30Z <= 21:00Z!)
    assert res.presence_i8[2, c_sp] == EraTag.FRESH
    assert math.isclose(
        res.raw_features_fp64[2, c_sp], (650000 - 550000) / 2300000.0, abs_tol=1e-12
    )
    # CRYPTO sees BTCUSDT funding & ZERO US Ken French / ZERO US FINRA!
    assert res.presence_i8[2, name_to_idx["p4_binance_sym_funding_rate"]] == EraTag.FRESH
    assert math.isclose(
        res.raw_features_fp64[2, name_to_idx["p4_binance_sym_funding_rate"]], 0.00035, abs_tol=1e-12
    )
    assert res.presence_i8[2, name_to_idx["p3_kf_mkt_rf"]] == EraTag.ERA_ABSENT
    assert res.presence_i8[2, name_to_idx["p5_finra_mkt_short_ratio_vw"]] == EraTag.ERA_ABSENT

    # CN_A receives ERA_ABSENT for US Ken French, US FINRA, and Crypto Binance!
    assert res.presence_i8[3, name_to_idx["p3_kf_mkt_rf"]] == EraTag.ERA_ABSENT
    assert res.presence_i8[3, name_to_idx["p4_binance_mkt_funding_mean"]] == EraTag.ERA_ABSENT
    assert res.presence_i8[3, name_to_idx["p5_finra_mkt_short_ratio_vw"]] == EraTag.ERA_ABSENT
    assert res.presence_i8[3, name_to_idx["p1_usdcny_log_ret_5d"]] == EraTag.FRESH

    # Padding row: all ERA_ABSENT and fm8_partition_id == -1
    assert res.fm8_partition_id[4] == -1
    assert np.all(res.presence_i8[4] == EraTag.ERA_ABSENT)
    assert np.all(res.raw_features_fp64[4] == 0.0)
    assert np.all(res.scaled_features_fp32[4] == np.float32(0.0))


def test_connector_fm8_zero_bleed_prefix_invariance_and_permutation_invariance() -> None:
    bundle = _build_fixture_bundle()
    # 6 distinct dates + min_periods=2 guarantees genuinely non-zero FP32 scaled tensors (P1-8)!
    dates = [
        dt.date(2023, 12, 8),
        dt.date(2023, 12, 11),
        dt.date(2023, 12, 14),
        dt.date(2023, 12, 15),
        dt.date(2023, 12, 18),
        dt.date(2023, 12, 22),
    ]
    n_d = len(dates)
    dec = np.array(
        [
            *[_utc_ns(d.year, d.month, d.day, 15, 0) for d in dates],
            *[_utc_ns(d.year, d.month, d.day, 15, 0) for d in dates],
            *[_utc_ns(d.year, d.month, d.day, 21, 0) for d in dates],
        ],
        dtype=np.int64,
    )
    mkt = np.array(
        [MarketId.US_EQ] * n_d + [MarketId.CN_A] * n_d + [MarketId.CRYPTO_24X7] * n_d,
        dtype=np.int64,
    )
    inst = np.array(
        [InstrumentType.SINGLE_STOCK_US] * n_d
        + [InstrumentType.SINGLE_STOCK_CN] * n_d
        + [InstrumentType.CRYPTO_PERP] * n_d,
        dtype=np.int64,
    )
    uid = np.array([101] * n_d + [201] * n_d + [301] * n_d, dtype=np.int64)
    syms = ["AAPL"] * n_d + ["600519"] * n_d + ["BTCUSDT"] * n_d

    base = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=dec,
        market_id=mkt,
        instrument_type=inst,
        asset_uid=uid,
        symbols=syms,
        min_periods=2,
    )
    # Non-vacuous precondition (P1-8): normalizer MUST produce genuinely non-zero FP32 entries!
    assert np.count_nonzero(base.scaled_features_fp32) > 0
    assert np.count_nonzero(base.scaled_features_fp32[:n_d]) > 0

    # 1. FM-8 isolation: drop ALL CN_A and CRYPTO rows -> US_EQ outputs MUST be bit-exact 0.000e+00!
    us_only = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=dec[:n_d],
        market_id=mkt[:n_d],
        instrument_type=inst[:n_d],
        asset_uid=uid[:n_d],
        symbols=syms[:n_d],
        min_periods=2,
    )
    assert np.array_equal(base.raw_features_fp64[:n_d], us_only.raw_features_fp64)
    assert np.array_equal(base.scaled_features_fp32[:n_d], us_only.scaled_features_fp32)
    assert np.array_equal(base.presence_i8[:n_d], us_only.presence_i8)

    # 2. Prefix-truncation invariance: truncate at 2023-12-18 -> rows <= cutoff are bit-exact!
    cutoff = _utc_ns(2023, 12, 18, 23, 59)
    keep = dec <= cutoff
    pref = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=dec[keep],
        market_id=mkt[keep],
        instrument_type=inst[keep],
        asset_uid=uid[keep],
        symbols=[s for s, k in zip(syms, keep, strict=True) if k],
        min_periods=2,
    )
    assert np.count_nonzero(pref.scaled_features_fp32) > 0
    assert np.array_equal(base.raw_features_fp64[keep], pref.raw_features_fp64)
    assert np.array_equal(base.scaled_features_fp32[keep], pref.scaled_features_fp32)
    assert np.array_equal(base.presence_i8[keep], pref.presence_i8)

    # 3. Row-permutation invariance: arbitrary permutation produces bit-exact outputs!
    perm = np.array([15, 2, 11, 0, 17, 6, 4, 13, 8, 1, 16, 9, 5, 14, 3, 12, 7, 10], dtype=np.int64)
    permuted = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=dec[perm],
        market_id=mkt[perm],
        instrument_type=inst[perm],
        asset_uid=uid[perm],
        symbols=[syms[i] for i in perm.tolist()],
        min_periods=2,
    )
    assert np.array_equal(base.raw_features_fp64[perm], permuted.raw_features_fp64)
    assert np.array_equal(base.scaled_features_fp32[perm], permuted.scaled_features_fp32)
    assert np.array_equal(base.presence_i8[perm], permuted.presence_i8)

    # 4. Dataset 1 (1926) vs Dataset 2 (2000) deduplicated parity on shared 2000+ rows!
    ds1 = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_1926_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=dec,
        market_id=mkt,
        instrument_type=inst,
        asset_uid=uid,
        symbols=syms,
        min_periods=2,
    )
    assert np.array_equal(base.raw_features_fp64, ds1.raw_features_fp64)
    assert np.array_equal(base.scaled_features_fp32, ds1.scaled_features_fp32)
    assert np.array_equal(base.presence_i8, ds1.presence_i8)


def test_connector_integrates_directly_with_unified_2dataset_tape_batch() -> None:
    bundle = _build_fixture_bundle()
    tape = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    d1 = canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(2023, 12, 18), event="close")
    d2 = canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(2023, 12, 22), event="close")
    batch = tape.ingest_batch(
        features=np.array([[1.0, 2.0], [1.5, 2.5]], dtype=np.float64),
        asset_uid=np.array([101, 101], dtype=np.int64),
        market_id=np.array([MarketId.US_EQ, MarketId.US_EQ], dtype=np.int64),
        instrument_type=np.array(
            [InstrumentType.SINGLE_STOCK_US, InstrumentType.SINGLE_STOCK_US], dtype=np.int64
        ),
        session_id=np.array([1, 2], dtype=np.int64),
        decision_ts_ns=np.array([d1, d2], dtype=np.int64),
        apply_scaling=False,
    )
    aligned = align_high_density_sources_to_unified_tape(
        bundle,
        unified_batch=batch,
        symbols=["AAPL", "AAPL"],
    )
    assert aligned.scaled_features_fp32.shape == (2, len(HIGH_DENSITY_FEATURE_NAMES))
    assert aligned.scaled_features_fp32.dtype == np.float32
    assert np.all(np.isfinite(aligned.scaled_features_fp32))


# ---------------------------------------------------------------------------
# 5. #1694 Hypothesis Property-Based Suites (derandomize=True)
# ---------------------------------------------------------------------------


@settings(derandomize=True, max_examples=50, deadline=None, database=None)
@given(
    exp_shift=st.integers(min_value=-1060, max_value=1010),
    base_vals=st.lists(
        st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=40,
    ),
)
def test_property_causal_rolling_zscore_dyadic_scale_invariance_and_prefix_causality(
    exp_shift: int,
    base_vals: list[float],
) -> None:
    """#1694 Property: power-of-2 scale invariance across 2^-1060..2^1010 and 0.0 prefix drift."""
    x = np.asarray(base_vals, dtype=np.float64)
    x_scaled = np.ldexp(x, exp_shift)
    if not bool(np.all(np.isfinite(x_scaled))):
        return
    z_base = causal_rolling_zscore_fp64(x, window=16, min_periods=3, clip_limit=8.0)
    z_shifted = causal_rolling_zscore_fp64(x_scaled, window=16, min_periods=3, clip_limit=8.0)
    assert np.all(np.isfinite(z_base))
    assert np.all(np.isfinite(z_shifted))
    assert np.all(np.abs(z_base) <= 8.0)
    # Exact power-of-2 scaling preserves mantissa -> parity when no subnormal precision loss!
    if exp_shift >= -980 and bool(np.all((x == 0.0) | (x_scaled != 0.0))):
        assert np.allclose(z_base, z_shifted, rtol=1e-12, atol=1e-12)

    # Prefix invariance: mutating the suffix must cause 0.000e+00 drift on prefix!
    cut = len(x) // 2
    x_mut = x.copy()
    x_mut[cut:] = x_mut[cut:] * -7.5 + 1234.5
    z_mut = causal_rolling_zscore_fp64(x_mut, window=16, min_periods=3, clip_limit=8.0)
    assert np.array_equal(z_base[:cut], z_mut[:cut])


@settings(derandomize=True, max_examples=50, deadline=None, database=None)
@given(
    day_offset=st.integers(min_value=0, max_value=35_000),  # 1926-01-05 .. ~2021-10-30
)
def test_property_cftc_and_fred_clocks_strictly_causal_pre1970_to_2023(day_offset: int) -> None:
    """#1694 Bug-to-Property: PIT clocks strictly causal across pre-1970 negative & post-1970 ns."""
    d = dt.date(1926, 1, 5) + dt.timedelta(days=day_offset)
    obs_ns = et_clock_to_utc_ns(d, 16, 0)
    rel_d, rel_ns, eq_d, eq_ns = compute_cftc_pit_clocks(d)
    assert rel_d > d
    assert eq_d > rel_d
    assert obs_ns < rel_ns < eq_ns
    assert EARLIEST_VALID_TS_NS <= obs_ns < SEAL_CUTOFF_TS_NS

    f_rel_d, f_rel_ns, f_eq_d, f_eq_ns = compute_fred_pit_clocks("WALCL", d)
    assert f_rel_d > d
    assert f_eq_d > f_rel_d
    assert obs_ns < f_rel_ns < f_eq_ns


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    ts_offset_ns=st.integers(min_value=0, max_value=10**15),
    bad_dtype_kind=st.sampled_from(["uint64", "float64", "bool", "object"]),
)
def test_property_mode_a_seal_rejects_post_cutoff_and_bad_clock_dtypes(
    ts_offset_ns: int,
    bad_dtype_kind: str,
) -> None:
    """#1694 Property: Mode A seal rejects >= 2024-01-01Z and non-signed-int clocks even empty."""
    post_ts = SEAL_CUTOFF_TS_NS + ts_offset_ns
    df_bad = pd.DataFrame(
        {
            "obs_date": ["2023-12-28"],
            "avail_date": ["2024-01-02"],
            "obs_ts_ns": np.array([_utc_ns(2023, 12, 28, 16, 0)], dtype=np.int64),
            "avail_ts_ns": np.array([post_ts], dtype=np.int64),
        }
    )
    with pytest.raises(SealViolationError):
        assert_high_density_mode_a_sealed(df_bad)

    # Empty DataFrame with non-signed-int clock dtype MUST still fail closed!
    empty_bad = pd.DataFrame({"avail_ts_ns": pd.Series([], dtype=bad_dtype_kind)})
    with pytest.raises(SealViolationError):
        assert_high_density_mode_a_sealed(empty_bad)


# ---------------------------------------------------------------------------
# 6. Genuine Production-Code Mutation-Kill Tests (4/4 Mutants MUST Be Killed!)
# ---------------------------------------------------------------------------


def test_mutation_kill_lookahead_seal_fm8_and_checksum(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inject real production faults into module functions and verify invariant tests kill ALL 4."""
    bundle = _build_fixture_bundle()
    dec = np.array([_utc_ns(2023, 12, 22, 14, 30)], dtype=np.int64)
    mkt = np.array([MarketId.US_EQ], dtype=np.int64)
    inst = np.array([InstrumentType.SINGLE_STOCK_US], dtype=np.int64)
    uid = np.array([101], dtype=np.int64)

    def _assert_all_invariants() -> None:
        # Invariant A: FINRA 2023-12-29 MUST route out of Mode A (< SEAL)
        sym_df, _ = parse_finra_cnms_txt(
            b"Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
            b"20231229|AAPL|500|10|1000|B\n"
        )
        assert int(sym_df.iloc[0]["avail_ts_ns"]) >= SEAL_CUTOFF_TS_NS
        # Invariant B: US_EQ Fri 09:30 EST MUST NOT see Fri 15:30 EST CFTC release
        res = align_high_density_sources_to_unified_tape(
            bundle,
            dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
            data_mode=DataMode.MODE_A_PRE2024,
            decision_ts_ns=dec,
            market_id=mkt,
            instrument_type=inst,
            asset_uid=uid,
            symbols=["AAPL"],
        )
        idx_sp = res.feature_names.index("p2_cot_sp500_net_spec_pct_oi")
        assert math.isclose(
            res.raw_features_fp64[0, idx_sp], (560000 - 580000) / 2200000.0, abs_tol=1e-12
        )
        # Invariant C: US_EQ MUST receive ERA_ABSENT for Binance Crypto funding
        idx_bin = res.feature_names.index("p4_binance_mkt_funding_mean")
        assert res.presence_i8[0, idx_bin] == EraTag.ERA_ABSENT
        # Invariant D: Bad Binance checksum MUST raise ChecksumMismatchError
        with pytest.raises(ChecksumMismatchError):
            verify_binance_zip_checksum(b"abc", f"{'f' * 64}  x.zip\n".encode(), "m")

    # Baseline passes unmodified!
    _assert_all_invariants()

    # Mutant 1: Same-day FINRA lookahead (returning obs_date instead of next US session)
    with monkeypatch.context() as mp:
        mp.setattr(hd_mod, "next_us_trading_session", lambda d: d)
        with pytest.raises(AssertionError):
            _assert_all_invariants()

    # Mutant 2A: Shifting lookup avail_ns without true_avail_ts_ns -> runtime guard kills it!
    with monkeypatch.context() as mp:
        orig_align = hd_mod._asof_lookup_scalar_series

        def _leaky_asof_unshifted_true(
            avail_ns: np.ndarray, vals: np.ndarray, q_ts: np.ndarray, **kw: Any
        ):
            return orig_align(avail_ns - 5 * 86_400 * 10**9, vals, q_ts, **kw)

        mp.setattr(hd_mod, "_asof_lookup_scalar_series", _leaky_asof_unshifted_true)
        with pytest.raises(ValueError, match="CAUSAL LOOKAHEAD VIOLATION"):
            _assert_all_invariants()

    # Mutant 2B: Shifting ALL clocks (forged CFTC clock) -> invariant assertion kills it!
    with monkeypatch.context() as mp:
        orig_align = hd_mod._asof_lookup_scalar_series
        shift = 5 * 86_400 * 10**9

        def _leaky_asof_forged(avail_ns: np.ndarray, vals: np.ndarray, q_ts: np.ndarray, **kw: Any):
            kw2 = dict(kw)
            for k in ("true_avail_ts_ns", "staleness_avail_ts_ns"):
                if kw2.get(k) is not None:
                    arr = kw2[k].copy()
                    m = arr != hd_mod.INT64_MIN
                    arr[m] = arr[m] - shift
                    kw2[k] = arr
            return orig_align(avail_ns - shift, vals, q_ts, **kw2)

        mp.setattr(hd_mod, "_asof_lookup_scalar_series", _leaky_asof_forged)
        with pytest.raises(AssertionError):
            _assert_all_invariants()

    # Mutant 3: FM-8 cross-market bleed (breaching both market & instrument guards for Pack 4)
    with monkeypatch.context() as mp:
        mp.setattr(
            hd_mod, "_PACK4_ELIGIBLE_MARKETS", frozenset({MarketId.US_EQ, MarketId.CRYPTO_24X7})
        )
        mp.setattr(
            hd_mod,
            "_PACK4_SYM_ELIGIBLE_INSTRUMENTS",
            frozenset({InstrumentType.CRYPTO_PERP, InstrumentType.SINGLE_STOCK_US}),
        )
        with pytest.raises(AssertionError):
            _assert_all_invariants()

    # Mutant 4: Disabling Binance SHA-256 checksum comparison
    with monkeypatch.context() as mp:
        mp.setattr(hd_mod, "sha256_bytes", lambda _b: "f" * 64)
        with pytest.raises(pytest.fail.Exception):
            _assert_all_invariants()


def test_tristate_stale_pit_vs_fresh_and_mode_a_rejection_on_mode_b_bundle() -> None:
    bundle = _build_fixture_bundle()
    # Query 2023-12-28 with daily_staleness_days=2 -> 12-21 FINRA (avail 12-22) is STALE_PIT (0)!
    dec = np.array([_utc_ns(2023, 12, 28, 15, 0)], dtype=np.int64)
    res = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=dec,
        market_id=np.array([MarketId.US_EQ], dtype=np.int64),
        instrument_type=np.array([InstrumentType.SINGLE_STOCK_US], dtype=np.int64),
        asset_uid=np.array([101], dtype=np.int64),
        symbols=["AAPL"],
        daily_staleness_days=2,
    )
    idx_f = res.feature_names.index("p5_finra_sym_short_ratio")
    assert res.presence_i8[0, idx_f] == EraTag.STALE_PIT
    assert math.isclose(res.raw_features_fp64[0, idx_f], 0.55, abs_tol=1e-12)

    # Mode A MUST reject query decision_ts_ns == SEAL_CUTOFF_TS_NS (2024-01-01T00:00:00Z)!
    with pytest.raises(SealViolationError):
        align_high_density_sources_to_unified_tape(
            bundle,
            dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
            data_mode=DataMode.MODE_A_PRE2024,
            decision_ts_ns=np.array([SEAL_CUTOFF_TS_NS], dtype=np.int64),
            market_id=np.array([MarketId.US_EQ], dtype=np.int64),
            instrument_type=np.array([InstrumentType.SINGLE_STOCK_US], dtype=np.int64),
            asset_uid=np.array([101], dtype=np.int64),
            symbols=["AAPL"],
        )

    # Mode A alignment MUST fail-closed if passed a MODE_B_LIVE_T0 bundle!
    mode_b_bundle = HighDensitySourceBundle(data_mode=DataMode.MODE_B_LIVE_T0)
    with pytest.raises(SealViolationError):
        align_high_density_sources_to_unified_tape(
            mode_b_bundle,
            dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
            data_mode=DataMode.MODE_A_PRE2024,
            decision_ts_ns=dec,
            market_id=np.array([MarketId.US_EQ], dtype=np.int64),
            instrument_type=np.array([InstrumentType.SINGLE_STOCK_US], dtype=np.int64),
            asset_uid=np.array([101], dtype=np.int64),
            symbols=["AAPL"],
        )


def test_intra_market_fm8_instrument_isolation_crypto_spot_vs_perp_and_us_stock_vs_kf() -> None:
    bundle = _build_fixture_bundle()
    # CRYPTO_24X7: SPOT vs PERP have 0.000e+00 bleed & SPOT gets ERA_ABSENT on sym perp funding!
    t1 = _utc_ns(2023, 12, 15, 9, 0)
    t2 = _utc_ns(2023, 12, 22, 21, 0)
    dec = np.array([t1, t2, t1, t2, t1, t2, t1, t2], dtype=np.int64)
    mkt = np.array(
        [MarketId.CRYPTO_24X7] * 4 + [MarketId.US_EQ] * 4,
        dtype=np.int64,
    )
    inst = np.array(
        [
            InstrumentType.CRYPTO_PERP,
            InstrumentType.CRYPTO_PERP,
            InstrumentType.CRYPTO_SPOT,
            InstrumentType.CRYPTO_SPOT,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.CRSP_PORTFOLIO_1926,
            InstrumentType.CRSP_PORTFOLIO_1926,
        ],
        dtype=np.int64,
    )
    uid = np.array([301, 301, 302, 302, 101, 101, 102, 102], dtype=np.int64)
    syms = ["BTCUSDT", "BTCUSDT", "BTCUSDT", "BTCUSDT", "AAPL", "AAPL", "AAPL", "AAPL"]

    full = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_1926_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=dec,
        market_id=mkt,
        instrument_type=inst,
        asset_uid=uid,
        symbols=syms,
    )
    idx_sym_finra = full.feature_names.index("p5_finra_sym_short_ratio")
    p4_indices = [i for i, n in enumerate(full.feature_names) if n.startswith("p4_")]
    assert len(p4_indices) == 6
    # CRYPTO_PERP (FM-8=53) sees ALL 6 Pack 4 features; CRYPTO_SPOT (FM-8=52) ALL ERA_ABSENT!
    assert np.all(full.presence_i8[0:2, p4_indices] == EraTag.FRESH)
    assert np.all(full.presence_i8[2:4, p4_indices] == EraTag.ERA_ABSENT)
    assert np.all(full.raw_features_fp64[2:4, p4_indices] == 0.0)
    assert np.all(full.scaled_features_fp32[2:4, p4_indices] == np.float32(0.0))
    # SINGLE_STOCK_US sees AAPL FINRA (row 5 on 12-22); CRSP_PORTFOLIO_1926 gets ERA_ABSENT (-1)!
    assert full.presence_i8[5, idx_sym_finra] == EraTag.FRESH
    assert np.all(full.presence_i8[6:8, idx_sym_finra] == EraTag.ERA_ABSENT)

    # Removing CRYPTO_SPOT & CRSP_PORTFOLIO_1926 causes literal 0.000e+00 drift on PERP & STOCK!
    keep = np.array([0, 1, 4, 5], dtype=np.int64)
    sub = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_1926_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=dec[keep],
        market_id=mkt[keep],
        instrument_type=inst[keep],
        asset_uid=uid[keep],
        symbols=[syms[i] for i in keep.tolist()],
    )
    assert np.array_equal(full.scaled_features_fp32[keep], sub.scaled_features_fp32)
    assert np.array_equal(full.raw_features_fp64[keep], sub.raw_features_fp64)


def test_cftc_historical_code_continuity_1986_to_modern_deduplication() -> None:
    leg_csv = (
        '"Market and Exchange Names","As of Date in Form YYMMDD","As of Date in Form YYYY-MM-DD",'
        '"CFTC Contract Market Code","Open Interest (All)","Noncommercial Positions-Long (All)",'
        '"Noncommercial Positions-Short (All)","Noncommercial Positions-Spreading (All)",'
        '"Commercial Positions-Long (All)","Commercial Positions-Short (All)"\n'
        '"STOCK INDEX S&P 500 - IMM",860115,1986-01-15,138741,'
        "100000,30000,20000,1000,60000,70000\n"
        '"STOCK INDEX S&P 500 - IMM",050607,2005-06-07,138741,'
        "600000,100000,200000,5000,400000,300000\n"
        '"E-MINI S&P 500 - CME",050607,2005-06-07,13874A,'
        "1200000,400000,280000,10000,700000,820000\n"
    )
    df = parse_cftc_legacy_zip(_make_zip_bytes("legacy.txt", leg_csv))
    assert len(df) == 2
    r86 = df[df["obs_date"] == "1986-01-15"].iloc[0]
    r05 = df[df["obs_date"] == "2005-06-07"].iloc[0]
    assert r86["cftc_code"] == "138741"
    assert r05["cftc_code"] == "13874A"  # Modern E-mini preferred over overlapping pit code!
    assert math.isclose(float(r86["net_spec_pct_oi"]), 0.10, abs_tol=1e-15)
    assert math.isclose(float(r05["net_spec_pct_oi"]), 0.10, abs_tol=1e-15)


def test_harvester_safe_rmtree_rejects_escape_outside_generations(tmp_path: Path) -> None:
    import scripts.v15_harvest_high_density_sources as cli_mod

    gens = tmp_path / ".generations"
    gens.mkdir()
    outside = tmp_path / "protected_dir"
    outside.mkdir()
    (outside / "keep.txt").write_text("do-not-delete", encoding="utf-8")

    with pytest.raises(ValueError, match="Refusing destructive delete"):
        cli_mod._safe_rmtree_under(outside, gens)
    with pytest.raises(ValueError, match="Refusing destructive delete"):
        cli_mod._safe_rmtree_under(gens, gens)
    assert (outside / "keep.txt").is_file()

    # Valid child under .generations IS deleted cleanly
    old_gen = gens / "modeA_old"
    old_gen.mkdir()
    (old_gen / "x.txt").write_text("ok", encoding="utf-8")
    cli_mod._safe_rmtree_under(old_gen, gens)
    assert not old_gen.exists()


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(perm=st.permutations(list(range(18))))
def test_property_connector_arbitrary_row_permutation_bit_exact(perm: list[int]) -> None:
    """#1694 Property: ANY row permutation yields bit-exact non-zero FP32 scaled & presence."""
    bundle = _build_fixture_bundle()
    dates = [
        dt.date(2023, 12, 8),
        dt.date(2023, 12, 11),
        dt.date(2023, 12, 14),
        dt.date(2023, 12, 15),
        dt.date(2023, 12, 18),
        dt.date(2023, 12, 22),
    ]
    n_d = len(dates)
    dec = np.array(
        [
            *[_utc_ns(d.year, d.month, d.day, 15, 0) for d in dates],
            *[_utc_ns(d.year, d.month, d.day, 15, 0) for d in dates],
            *[_utc_ns(d.year, d.month, d.day, 21, 0) for d in dates],
        ],
        dtype=np.int64,
    )
    mkt = np.array(
        [MarketId.US_EQ] * n_d + [MarketId.CN_A] * n_d + [MarketId.CRYPTO_24X7] * n_d,
        dtype=np.int64,
    )
    inst = np.array(
        [InstrumentType.SINGLE_STOCK_US] * n_d
        + [InstrumentType.SINGLE_STOCK_CN] * n_d
        + [InstrumentType.CRYPTO_PERP] * n_d,
        dtype=np.int64,
    )
    uid = np.array([101] * n_d + [201] * n_d + [301] * n_d, dtype=np.int64)
    syms = ["AAPL"] * n_d + ["600519"] * n_d + ["BTCUSDT"] * n_d

    base = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=dec,
        market_id=mkt,
        instrument_type=inst,
        asset_uid=uid,
        symbols=syms,
        min_periods=2,
    )
    assert np.count_nonzero(base.scaled_features_fp32) > 0
    p = np.asarray(perm, dtype=np.int64)
    res_p = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=dec[p],
        market_id=mkt[p],
        instrument_type=inst[p],
        asset_uid=uid[p],
        symbols=[syms[i] for i in perm],
        min_periods=2,
    )
    assert np.array_equal(base.raw_features_fp64[p], res_p.raw_features_fp64)
    assert np.array_equal(base.scaled_features_fp32[p], res_p.scaled_features_fp32)
    assert np.array_equal(base.presence_i8[p], res_p.presence_i8)
    assert np.array_equal(base.source_avail_ts_ns[p], res_p.source_avail_ts_ns)


def test_adversarial_edge_cases_empty_batch_subnormals_1e308_and_tampered_manifest(
    tmp_path: Path,
) -> None:
    # 1. Empty N=0 batch succeeds cleanly with pure FP32 output & 0 rows
    bundle = _build_fixture_bundle()
    empty_res = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=np.array([], dtype=np.int64),
        market_id=np.array([], dtype=np.int64),
        instrument_type=np.array([], dtype=np.int64),
        asset_uid=np.array([], dtype=np.int64),
    )
    assert empty_res.scaled_features_fp32.shape == (0, len(HIGH_DENSITY_FEATURE_NAMES))
    assert empty_res.scaled_features_fp32.dtype == np.float32

    # 2. Subnormal 2^-1060 and near-DBL_MAX 1e308 without OverflowError or NaN
    z_sub = causal_rolling_zscore_fp64(
        np.ldexp(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), -1060),
        window=8,
        min_periods=2,
        clip_limit=8.0,
    )
    z_big = causal_rolling_zscore_fp64(
        np.array([-1e308, 1e308, -1e308, 1e308, 0.5e308]),
        window=8,
        min_periods=2,
        clip_limit=8.0,
    )
    assert np.all(np.isfinite(z_sub))
    assert np.all(np.isfinite(z_big))

    # 3. CFTC mixed date format parses cleanly with zero UserWarning (under -W error!)
    mixed_csv = (
        '"Market and Exchange Names","As of Date in Form YYYY-MM-DD",'
        '"CFTC Contract Market Code","Open Interest (All)","Noncommercial Positions-Long (All)",'
        '"Noncommercial Positions-Short (All)","Noncommercial Positions-Spreading (All)",'
        '"Commercial Positions-Long (All)","Commercial Positions-Short (All)"\n'
        '"GOLD - COMEX",01/15/1986,088691,100000,40000,30000,1000,50000,60000\n'
        '"GOLD - COMEX",2023-12-19,088691,500000,200000,100000,5000,250000,350000\n'
    )
    df_mixed = parse_cftc_legacy_zip(_make_zip_bytes("mix.txt", mixed_csv))
    assert list(df_mixed["obs_date"]) == ["1986-01-15", "2023-12-19"]

    # 4. Missing sidecar fails closed (FileNotFoundError); tampered Parquet fails ChecksumMismatch!
    ma = tmp_path / "modeA_pre2024" / "pack1_fred"
    ma.mkdir(parents=True)
    pq_p = ma / "fed_net_liquidity.parquet"
    bundle.fed_net_liquidity.to_parquet(pq_p, index=False)
    mf_p = tmp_path / "modeA_pre2024" / "manifest_sha256.json"
    mf_p.write_text(
        json.dumps({"files": {"pack1_fred/fed_net_liquidity.parquet": {"sha256": "0" * 64}}}),
        encoding="utf-8",
    )
    # Deleting/omitting manifest_sha256.sha256 MUST fail closed with FileNotFoundError (P1-6(c))!
    with pytest.raises(FileNotFoundError, match="sidecar"):
        HighDensitySourceBundle.load_from_root(
            tmp_path, data_mode=DataMode.MODE_A_PRE2024, verify_hashes=True
        )
    # With valid sidecar, tampered Parquet hash MUST raise ChecksumMismatchError!
    sc_p = tmp_path / "modeA_pre2024" / "manifest_sha256.sha256"
    sc_p.write_text(
        f"{hashlib.sha256(mf_p.read_bytes()).hexdigest()}  manifest_sha256.json\n",
        encoding="utf-8",
    )
    with pytest.raises(ChecksumMismatchError):
        HighDensitySourceBundle.load_from_root(
            tmp_path, data_mode=DataMode.MODE_A_PRE2024, verify_hashes=True
        )


# ---------------------------------------------------------------------------
# 6B. Pass 2 Adversarial Audit Closure Suites (P0-1..P0-4, P1-1..P1-8, P2-1..P2-3)
# ---------------------------------------------------------------------------


def test_p0_1_us_federal_holiday_calendar_cftc_and_fred_h41_zero_lookahead() -> None:
    """P0-1: OPM Federal holidays (Veterans, Thanksgiving, Juneteenth 2021, Dec 31) delay PIT."""
    # Veterans Day Observed Fri 2023-11-10 (XNYS open, CFTC CLOSED -> Mon 2023-11-13 15:30 ET)
    assert is_us_federal_holiday(dt.date(2023, 11, 10))
    assert not is_us_federal_business_day(dt.date(2023, 11, 10))
    rel_d, _, eq_d, _ = compute_cftc_pit_clocks(dt.date(2023, 11, 7))
    assert rel_d == dt.date(2023, 11, 13)
    assert eq_d == dt.date(2023, 11, 14)

    # Thanksgiving Thu 2023-11-23 interrupts Wed-Fri processing -> Mon 2023-11-27 15:30 ET!
    rel_t, _, eq_t, _ = compute_cftc_pit_clocks(dt.date(2023, 11, 21))
    assert rel_t == dt.date(2023, 11, 27)
    assert eq_t == dt.date(2023, 11, 28)

    # Juneteenth 2021 Fri 2021-06-18 (XNYS open, federal CLOSED -> Mon 2021-06-21 15:30 ET)
    assert is_us_federal_holiday(dt.date(2021, 6, 18))
    rel_j, _, eq_j, _ = compute_cftc_pit_clocks(dt.date(2021, 6, 15))
    assert rel_j == dt.date(2021, 6, 21)
    assert eq_j == dt.date(2021, 6, 22)

    # Observed New Year's Day Fri 2021-12-31 (Sat Jan 1 2022 -> Fri Dec 31 2021 federal CLOSED!)
    assert is_us_federal_holiday(dt.date(2021, 12, 31))
    rel_ny, _, eq_ny, _ = compute_cftc_pit_clocks(dt.date(2021, 12, 28))
    assert rel_ny == dt.date(2022, 1, 3)
    assert eq_ny == dt.date(2022, 1, 4)

    # Wed Veterans Day 2026-11-11 matches official CFTC 2026 release schedule (Mon 2026-11-16)!
    rel_26, _, _, _ = compute_cftc_pit_clocks(dt.date(2026, 11, 10))
    assert rel_26 == dt.date(2026, 11, 16)

    # Monday federal holiday (Columbus Day 2023-10-09) does NOT delay Tue 2023-10-10 CFTC Fri!
    rel_col, _, _, _ = compute_cftc_pit_clocks(dt.date(2023, 10, 10))
    assert rel_col == dt.date(2023, 10, 13)

    # Fed H.4.1 WALCL/WTREGEN on Thu Veterans Day weeks (2004, 2010, 2021) -> Fri 16:30 ET -> Mon!
    for yr in (2004, 2010, 2021):
        h_rel, _, h_eq, _ = compute_fred_pit_clocks("WALCL", dt.date(yr, 11, 10))
        assert h_rel == dt.date(yr, 11, 12)
        assert h_eq == dt.date(yr, 11, 15)

    # NY Fed SOFR on Fri 2023-10-06 waits past Columbus Day Mon 2023-10-09 -> Tue 2023-10-10!
    _, _, sofr_d, _ = compute_fred_pit_clocks("SOFR", dt.date(2023, 10, 6))
    assert sofr_d == dt.date(2023, 10, 10)
    assert next_us_federal_and_xnys_business_day(dt.date(2021, 11, 10)) == dt.date(2021, 11, 12)


@settings(derandomize=True, max_examples=50, deadline=None, database=None)
@given(day_offset=st.integers(min_value=0, max_value=14_500))  # 1986-01-01 .. ~2025-09
def test_property_p0_1_cftc_and_h41_releases_always_federal_business_days(
    day_offset: int,
) -> None:
    """#1694 Property: CFTC & H.4.1 release dates NEVER fall on an OPM Federal holiday."""
    d = dt.date(1986, 1, 1) + dt.timedelta(days=day_offset)
    rel_c, _, _, _ = compute_cftc_pit_clocks(d)
    assert is_us_federal_business_day(rel_c)
    rel_h, _, _, _ = compute_fred_pit_clocks("WALCL", d)
    assert is_us_federal_business_day(rel_h)


def test_p0_2_fred_bridge_per_series_true_avail_clock_and_dead_tedrate_stale_pit() -> None:
    """P0-2: Forward-filled bridge preserves true per-series avail_ts_ns and enforces STALE_PIT."""
    ted_csv = b"observation_date,TEDRATE\n2022-01-21,0.09\n"
    dff_csv = b"observation_date,DFF\n2022-01-21,0.08\n2023-12-27,5.33\n2023-12-28,5.33\n"
    sofr_csv = (
        b"observation_date,SOFR\n2022-01-21,0.05\n"  # Stale SOFR vs fresh DFF -> stale spread!
    )
    nfci_csv = b"observation_date,NFCI\n2023-12-22,-0.357\n"
    frames = {
        "TEDRATE": parse_fred_pack1_csv(ted_csv, "TEDRATE"),
        "DFF": parse_fred_pack1_csv(dff_csv, "DFF"),
        "SOFR": parse_fred_pack1_csv(sofr_csv, "SOFR"),
        "NFCI": parse_fred_pack1_csv(nfci_csv, "NFCI"),
    }
    bridge = build_cross_market_fx_stress_bridge(frames, None)
    assert "p1_tedrate_pct__avail_ts_ns" in bridge.columns
    assert "p1_sofr_minus_dff_bps__oldest_avail_ts_ns" in bridge.columns
    assert_high_density_mode_a_sealed(bridge)

    bundle = HighDensitySourceBundle(data_mode=DataMode.MODE_A_PRE2024, fred_bridge=bridge)
    q_ns = canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(2023, 12, 29), event="open")
    res = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=np.array([q_ns], dtype=np.int64),
        market_id=np.array([MarketId.US_EQ], dtype=np.int64),
        instrument_type=np.array([InstrumentType.SINGLE_STOCK_US], dtype=np.int64),
        asset_uid=np.array([101], dtype=np.int64),
    )
    idx = {n: i for i, n in enumerate(res.feature_names)}
    true_ted_av = int(frames["TEDRATE"]["avail_ts_ns"].iloc[0])
    true_nfci_av = int(frames["NFCI"]["avail_ts_ns"].iloc[0])
    # Dead TEDRATE (704d stale) MUST be STALE_PIT (0) with true 2022-01-24 source_avail_ts_ns!
    assert res.presence_i8[0, idx["p1_tedrate_pct"]] == EraTag.STALE_PIT
    assert int(res.source_avail_ts_ns[0, idx["p1_tedrate_pct"]]) == true_ted_av
    # Spread with stale SOFR leg + fresh DFF leg MUST be STALE_PIT (0)!
    assert res.presence_i8[0, idx["p1_sofr_minus_dff_bps"]] == EraTag.STALE_PIT
    # Fresh weekly NFCI MUST emit its exact true avail_ts_ns (NOT union grid 2023-12-29)!
    assert res.presence_i8[0, idx["p1_nfci"]] == EraTag.FRESH
    assert int(res.source_avail_ts_ns[0, idx["p1_nfci"]]) == true_nfci_av


def test_p0_3_fed_net_liquidity_duplicate_friday_deterministic_and_mode_a_b_parity(
    tmp_path: Path,
) -> None:
    """P0-3: Duplicate Friday avail_ts_ns picks fresher Friday-RRP row in bridge & Mode A/B."""
    # Build 30 weeks where Thu RRP differs sharply from Wed RRP -> 2 rows share Friday avail_ts_ns!
    walcl_lines = ["observation_date,WALCL"]
    tga_lines = ["observation_date,WTREGEN"]
    rrp_lines = ["observation_date,RRPONTSYD"]
    start_wed = dt.date(2023, 7, 5)
    for k in range(30):
        wed = start_wed + dt.timedelta(days=7 * k)
        thu = wed + dt.timedelta(days=1)
        walcl_lines.append(f"{wed.isoformat()},8000000")
        tga_lines.append(f"{wed.isoformat()},500000")
        rrp_lines.append(f"{wed.isoformat()},1000.0")  # Wed RRP -> Net Liq = 6500 Bn
        rrp_lines.append(f"{thu.isoformat()},1135.6")  # Thu RRP surge -> Net Liq = 6364.4 Bn!
    frames = {
        "WALCL": parse_fred_pack1_csv("\n".join(walcl_lines).encode(), "WALCL"),
        "WTREGEN": parse_fred_pack1_csv("\n".join(tga_lines).encode(), "WTREGEN"),
        "RRPONTSYD": parse_fred_pack1_csv("\n".join(rrp_lines).encode(), "RRPONTSYD"),
    }
    fl_full = build_fed_net_liquidity_composite(
        frames["WALCL"], frames["WTREGEN"], frames["RRPONTSYD"]
    )
    bridge = build_cross_market_fx_stress_bridge(frames, fl_full)
    # Check every Friday in bridge matches fresher Thu-RRP net liquidity (6364.4 Bn, NEVER 6500!)
    dup_av = fl_full.loc[fl_full.duplicated(subset=["avail_ts_ns"], keep=False), "avail_ts_ns"]
    dup_unique = sorted(int(x) for x in dup_av.unique())
    assert len(dup_unique) >= 15
    br_dups = bridge[bridge["avail_ts_ns"].isin(dup_unique)]
    assert np.allclose(br_dups["p1_fed_net_liq_bn"].to_numpy(), 6364.4, atol=1e-9)

    # Mode A vs Mode B split + reload parity MUST be 0.000e+00 on ALL pre-2024 duplicate Fridays!
    fl_a, fl_b = split_high_density_mode_a_mode_b(fl_full)
    assert len(fl_a) > 0 and len(fl_b) > 0
    for tag, df_part in (("modeA_pre2024", fl_a), ("modeB_2024plus", fl_b)):
        d_dir = tmp_path / tag / "pack1_fred"
        d_dir.mkdir(parents=True)
        pq_p = d_dir / "fed_net_liquidity.parquet"
        df_part.to_parquet(pq_p, index=False)
        sha = hashlib.sha256(pq_p.read_bytes()).hexdigest()
        mf_p = tmp_path / tag / "manifest_sha256.json"
        mf_p.write_text(
            json.dumps({"files": {"pack1_fred/fed_net_liquidity.parquet": {"sha256": sha}}}),
            encoding="utf-8",
        )
        (tmp_path / tag / "manifest_sha256.sha256").write_text(
            f"{hashlib.sha256(mf_p.read_bytes()).hexdigest()}  manifest_sha256.json\n",
            encoding="utf-8",
        )

    ba = HighDensitySourceBundle.load_from_root(
        tmp_path, data_mode=DataMode.MODE_A_PRE2024, verify_hashes=True, load_finra_symbols=False
    )
    bb = HighDensitySourceBundle.load_from_root(
        tmp_path, data_mode=DataMode.MODE_B_LIVE_T0, verify_hashes=True, load_finra_symbols=False
    )
    pre_dups = np.array([t for t in dup_unique if t < SEAL_CUTOFF_TS_NS], dtype=np.int64)
    n = len(pre_dups)
    kw: dict[str, Any] = dict(
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        decision_ts_ns=pre_dups,
        market_id=np.full(n, MarketId.US_EQ, dtype=np.int64),
        instrument_type=np.full(n, InstrumentType.SINGLE_STOCK_US, dtype=np.int64),
        asset_uid=np.full(n, 101, dtype=np.int64),
    )
    ra = align_high_density_sources_to_unified_tape(ba, data_mode=DataMode.MODE_A_PRE2024, **kw)
    rb = align_high_density_sources_to_unified_tape(bb, data_mode=DataMode.MODE_B_LIVE_T0, **kw)
    ci = ra.feature_names.index("p1_fed_net_liq_bn")
    assert np.array_equal(ra.raw_features_fp64[:, ci], rb.raw_features_fp64[:, ci])
    assert np.allclose(ra.raw_features_fp64[:, ci], 6364.4, atol=1e-9)


def test_p1_1_and_p2_3_finra_preserves_na_null_tickers_and_rejects_bad_volume_and_ttl() -> None:
    """P1-1 & P2-3: Ticker NA/NULL preserved, sv>tv & sev>sv rejected, bad/bool TTL rejected."""
    txt = (
        b"Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
        b"20231221|NA|400|10|1000|Q\n"
        b"20231221|NULL|300|5|1000|Q\n"
        b"20231221|NAN|500|0|1000|Q\n"
        b"20231221|NONE|200|0|1000|Q\n"
        b"20231221|BAD1|1500|0|1000|Q\n"  # ShortVolume > TotalVolume -> REJECTED!
        b"20231221|BAD2|400|500|1000|Q\n"  # ShortExemptVolume > ShortVolume -> REJECTED!
    )
    sym_df, mkt_df = parse_finra_cnms_txt(txt)
    assert sorted(sym_df["symbol"].tolist()) == ["NA", "NAN", "NONE", "NULL"]
    assert int(mkt_df.iloc[0]["n_tickers"]) == 4

    bundle = _build_fixture_bundle()
    base_kw: dict[str, Any] = dict(
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=np.array([_utc_ns(2023, 12, 22, 15, 0)], dtype=np.int64),
        market_id=np.array([MarketId.US_EQ], dtype=np.int64),
        instrument_type=np.array([InstrumentType.SINGLE_STOCK_US], dtype=np.int64),
        asset_uid=np.array([101], dtype=np.int64),
    )
    for bad_arg in (
        {"daily_staleness_days": -5},
        {"daily_staleness_days": 0},
        {"weekly_staleness_days": -1},
        {"monthly_staleness_days": 0},
        {"crypto_funding_staleness_hours": -2},
        {"daily_staleness_days": True},
    ):
        with pytest.raises(ValueError, match="positive integer"):
            align_high_density_sources_to_unified_tape(bundle, **base_kw, **bad_arg)


def test_p1_2_and_p2_1_binance_2h_4h_funding_annualization_8h_boundary_and_matic_delist(
    tmp_path: Path,
) -> None:
    """P1-2 & P2-1: 2h/4h carry uses 24/ih*365, 8h-boundary agg has zero +6h lag, MATIC filtered."""
    t0 = _utc_ns(2022, 11, 10, 0, 0) // 1_000_000
    t2 = _utc_ns(2022, 11, 10, 2, 0) // 1_000_000
    t6 = _utc_ns(2022, 11, 10, 6, 0) // 1_000_000
    btc_csv = f"calc_time,funding_interval_hours,last_funding_rate\n{t0},8,0.0001\n"
    sol_csv = (
        "calc_time,funding_interval_hours,last_funding_rate\n"
        f"{t0},2,-0.02\n"
        f"{t2},2,-0.02\n"
        f"{t6},2,-0.01\n"
    )
    df_btc = parse_binance_funding_zip(_make_zip_bytes("btc.csv", btc_csv), "BTCUSDT")
    df_sol = parse_binance_funding_zip(_make_zip_bytes("sol.csv", sol_csv), "SOLUSDT")
    # 2h SOLUSDT carry MUST be -0.02 * 12 * 365 = -87.60 (NOT -21.90)!
    assert math.isclose(float(df_sol.iloc[0]["annualized_carry"]), -87.6, abs_tol=1e-12)
    assert math.isclose(float(df_sol.iloc[0]["funding_rate_8h_equiv"]), -0.08, abs_tol=1e-12)

    # Market aggregate anchors at 00:00 UTC boundary (delay == 0s, NOT +6h!) using 8h-equiv rates!
    sym_all = pd.concat([df_btc, df_sol], ignore_index=True)
    agg = build_binance_funding_market_aggregate(sym_all)
    assert len(agg) == 1
    assert int(agg.iloc[0]["avail_ts_ns"]) == _utc_ns(2022, 11, 10, 0, 0)
    assert math.isclose(
        float(agg.iloc[0]["mean_funding_rate"]), (0.0001 - 0.08) / 2.0, abs_tol=1e-12
    )

    # Connector aligns per-symbol SOLUSDT annualized carry accurately (4x higher for 2h!)
    bundle = HighDensitySourceBundle(
        data_mode=DataMode.MODE_A_PRE2024,
        binance_funding_symbol=sym_all,
        binance_funding_aggregate=agg,
    )
    res = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=np.array([_utc_ns(2022, 11, 10, 0, 5)], dtype=np.int64),
        market_id=np.array([MarketId.CRYPTO_24X7], dtype=np.int64),
        instrument_type=np.array([InstrumentType.CRYPTO_PERP], dtype=np.int64),
        asset_uid=np.array([305], dtype=np.int64),
        symbols=["SOLUSDT"],
    )
    c_ann = res.feature_names.index("p4_binance_sym_funding_ann_carry")
    assert math.isclose(float(res.raw_features_fp64[0, c_ann]), -87.6, abs_tol=1e-12)

    # Mode B delisted MATICUSDT post-2024-09-04 frozen 0.0001 zombie rows MUST be filtered out!
    m_pre = _utc_ns(2024, 9, 4, 8, 0) // 1_000_000
    m_post = _utc_ns(2024, 9, 5, 0, 0) // 1_000_000
    matic_zip = _make_zip_bytes(
        "matic.csv",
        "calc_time,funding_interval_hours,last_funding_rate\n"
        f"{m_pre},8,0.0001\n{m_post},8,0.0001\n",
    )
    matic_csum = (
        f"{hashlib.sha256(matic_zip).hexdigest()}  MATICUSDT-fundingRate-2024-09.zip\n".encode()
    )

    def _mock_fetch(u: str) -> tuple[int, bytes, str]:
        if u.endswith("2024-09.zip"):
            return 200, matic_zip, ""
        if u.endswith("2024-09.zip.CHECKSUM"):
            return 200, matic_csum, ""
        return 404, b"", "not_found"

    ma_dir, mb_dir = tmp_path / "ma", tmp_path / "mb"
    recs = harvest_binance_um_funding_pack4(
        ma_dir,
        mb_dir,
        symbols=("MATICUSDT",),
        start_ym="2024-09",
        mode_a_end_ym="2023-12",
        mode_b_end_ym="2024-09",
        fetch_fn=_mock_fetch,
        max_workers=1,
    )
    assert recs[0].rows_mode_b == 1
    assert recs[0].extra["delist_zombie_rows_filtered"] == 1


def test_p1_3_causal_rolling_zscore_extreme_1e308_outlier_saturates_clip_limit() -> None:
    """P1-3: Extreme 1e308/-1e308 outlier against normal trailing window saturates ±clip_limit."""
    z1 = causal_rolling_zscore_fp64(
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 1e308]), window=5, min_periods=2, clip_limit=8.0
    )
    z2 = causal_rolling_zscore_fp64(
        np.array([1e-10, 2e-10, 3e-10, 4e-10, 5e-10, 1e300]),
        window=5,
        min_periods=2,
        clip_limit=8.0,
    )
    z3 = causal_rolling_zscore_fp64(
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, -1e308]), window=5, min_periods=2, clip_limit=8.0
    )
    assert z1[-1] == 8.0
    assert z2[-1] == 8.0
    assert z3[-1] == -8.0


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    sign=st.sampled_from([-1.0, 1.0]),
    base_exp=st.integers(min_value=-400, max_value=200),
    outlier_exp=st.integers(min_value=600, max_value=1020),
)
def test_property_p1_3_extreme_outlier_always_saturates_clip_limit(
    sign: float, base_exp: int, outlier_exp: int
) -> None:
    """#1694 Property: Any outlier > 2^500 above non-constant window saturates ±clip_limit."""
    win = np.ldexp(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), base_exp)
    outlier = math.ldexp(sign * 1.0, outlier_exp)
    arr = np.append(win, outlier)
    z = causal_rolling_zscore_fp64(arr, window=5, min_periods=2, clip_limit=7.5)
    assert z[-1] == math.copysign(7.5, sign)


def test_p1_4_unified_batch_data_mode_and_dataset_id_mismatch_fail_closed() -> None:
    """P1-4: Explicit data_mode / dataset_id conflicting with unified_batch MUST fail closed."""
    bundle = _build_fixture_bundle()
    tape_b = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_B_LIVE_T0,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    d_post = canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(2024, 6, 3), event="close")
    batch_b = tape_b.ingest_batch(
        features=np.array([[1.0, 2.0]], dtype=np.float64),
        asset_uid=np.array([101], dtype=np.int64),
        market_id=np.array([MarketId.US_EQ], dtype=np.int64),
        instrument_type=np.array([InstrumentType.SINGLE_STOCK_US], dtype=np.int64),
        session_id=np.array([1], dtype=np.int64),
        decision_ts_ns=np.array([d_post], dtype=np.int64),
        apply_scaling=False,
    )
    with pytest.raises(SealViolationError, match="conflicts"):
        align_high_density_sources_to_unified_tape(
            bundle, unified_batch=batch_b, data_mode=DataMode.MODE_A_PRE2024
        )
    with pytest.raises(ValueError, match="dataset_id mismatch"):
        align_high_density_sources_to_unified_tape(
            bundle,
            unified_batch=batch_b,
            dataset_id=UnifiedDatasetId.DATASET_1926_UNIFIED,
        )


def test_p1_5_mode_a_receipt_sanitization_zero_mode_b_leak() -> None:
    """P1-5: Mode A audit receipt serialization strips Mode B & 2024..2026 metadata completely."""
    rec = HarvestReceipt(
        pack="pack2_cftc_cot",
        series_id="CFTC_COT_LEGACY",
        status="ok",
        url="https://www.cftc.gov/files/dea/history/deacot1986_2016.zip",
        rows_mode_a=100,
        rows_mode_b=20,
        notes="Harvested 11/11 archives",
        extra={
            "unique_symbols_mode_b": 17337,
            "raw_zip_sha256": {
                "deacot2023.zip": "a" * 64,
                "deacot2024.zip": "b" * 64,
                "deacot2025.zip": "c" * 64,
            },
        },
        notes_mode_a="Harvested 8/8 pre-2024 archives",
        extra_mode_a={"raw_zip_sha256": {"deacot2023.zip": "a" * 64}},
    )
    d_a = rec.to_dict(include_mode_b=False)
    blob = json.dumps(d_a).lower()
    assert "mode_b" not in blob
    assert "deacot2024" not in blob
    assert "deacot2025" not in blob
    assert d_a["notes"] == "Harvested 8/8 pre-2024 archives"
    # Even without explicit extra_mode_a, sanitizer strips post-2023 keys automatically!
    rec_auto = HarvestReceipt(
        pack="pack5_finra_regsho",
        series_id="FINRA_CNMS_SYMBOL_DAILY",
        status="ok",
        url="https://cdn.finra.org/",
        extra={"unique_symbols_mode_a": 12000, "unique_symbols_mode_b": 17000},
    )
    d_auto = rec_auto.to_dict(include_mode_b=False)
    assert "unique_symbols_mode_b" not in d_auto["extra"]
    assert d_auto["extra"]["unique_symbols_mode_a"] == 12000


def test_p1_6_security_spoofed_zip_bomb_macosx_metadata_and_redirect_ssrf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-6: Bounded ZIP stream stops spoofed-header bomb; skips __MACOSX; blocks redirect SSRF."""
    # 1. Multi-member ZIP with __MACOSX junk before real data.csv -> reads data.csv!
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("__MACOSX/._data.csv", b"JUNK_MACOS_RESOURCE_FORK")
        zf.writestr("data.csv", b"col1,col2\n1,2\n")
    name, data = hd_mod._safe_read_single_zip_member(buf.getvalue())
    assert name == "data.csv"
    assert data == b"col1,col2\n1,2\n"

    # 2. Spoofed-header 10 MiB ZIP bomb (header claims file_size=100, cap=1024 B):
    # MUST fail closed AND keep peak RAM strictly < 512 KiB (vs 23.43 MiB OOM before fix)!
    buf_b = io.BytesIO()
    with zipfile.ZipFile(buf_b, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bomb.txt", b"A" * (10 * 1024 * 1024))
    raw_zip = bytearray(buf_b.getvalue())
    loc = raw_zip.find(b"PK\x03\x04")
    cd = raw_zip.find(b"PK\x01\x02")
    struct.pack_into("<I", raw_zip, loc + 22, 100)
    struct.pack_into("<I", raw_zip, cd + 24, 100)
    tracemalloc.start()
    try:
        with pytest.raises((ValueError, zipfile.BadZipFile)):
            hd_mod._safe_read_single_zip_member(bytes(raw_zip), max_uncompressed_bytes=1024)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_bytes < 512 * 1024, f"ZIP bomb peak RAM too high: {peak_bytes} B"

    # 3. Redirect SSRF: allowlisted URL returning 302 -> https://127.0.0.1 blocked BEFORE hop!
    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[bytes]:
        calls.append(cmd)
        out = (
            b"\n__V15_HD_HTTP_CODE__:302"
            b"\n__V15_HD_REDIR_URL__:https://127.0.0.1/admin"
            b"\n__V15_HD_EFF_URL__:https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr=b"")

    monkeypatch.setattr(hd_mod.subprocess, "run", _fake_run)
    code, body, err = curl_fetch_https_ipv4(
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF", retries=0
    )
    assert code == 403
    assert body == b""
    assert "redirect_ssrf_blocked" in err
    assert len(calls) == 1  # NEVER followed the redirect to 127.0.0.1!


def test_p1_7_cftc_causal_highest_oi_stitch_no_1997_flicker_and_fred_provenance() -> None:
    """P1-7: Causal highest-OI stitch eliminates 1997 SP500 flicker; USEPUINDXD/DEX* provenance."""
    # 1997-09-16: Big S&P 500 (138741) has OI 211,551 vs newborn E-Mini (13874A) OI 7,578!
    # 2005-06-07: E-Mini (13874A) has OI 1,200,000 vs Big S&P 500 (138741) OI 600,000!
    leg_csv = (
        '"Market and Exchange Names","As of Date in Form YYMMDD","As of Date in Form YYYY-MM-DD",'
        '"CFTC Contract Market Code","Open Interest (All)","Noncommercial Positions-Long (All)",'
        '"Noncommercial Positions-Short (All)","Noncommercial Positions-Spreading (All)",'
        '"Commercial Positions-Long (All)","Commercial Positions-Short (All)"\n'
        '"STOCK INDEX S&P 500 - IMM",970916,1997-09-16,138741,'
        "211551,20000,28600,1000,170000,160000\n"
        '"E-MINI S&P 500 - CME",970916,1997-09-16,13874A,'
        "7578,1200,360,100,5000,5840\n"
        '"STOCK INDEX S&P 500 - IMM",050607,2005-06-07,138741,'
        "600000,100000,200000,5000,400000,300000\n"
        '"E-MINI S&P 500 - CME",050607,2005-06-07,13874A,'
        "1200000,400000,280000,10000,700000,820000\n"
    )
    df = parse_cftc_legacy_zip(_make_zip_bytes("leg.txt", leg_csv))
    assert len(df) == 2
    assert df.loc[df["obs_date"] == "1997-09-16", "cftc_code"].iloc[0] == "138741"
    assert df.loc[df["obs_date"] == "2005-06-07", "cftc_code"].iloc[0] == "13874A"

    # Pack 1 vintage provenance checks
    assert PACK1_FRED_SPECS["USEPUINDXD"].is_strict_pit_eligible is False
    assert PACK1_FRED_SPECS["USEPUINDXD"].vintage_provenance == "REVISED_HISTORICAL_PROXY"
    for fx_id in ("DEXCHUS", "DEXJPUS", "DEXUSEU"):
        assert PACK1_FRED_SPECS[fx_id].vintage_provenance == "OBSERVED_H10_NOON_FX_SPOT_PROXY"


def test_p2_2_harvester_multi_symlink_transactional_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-2: Failure mid-swap rolls back ALL previously swapped symlinks cleanly."""
    import scripts.v15_harvest_high_density_sources as cli_mod

    gens = tmp_path / ".generations"
    (gens / "old_a").mkdir(parents=True)
    (gens / "old_b").mkdir(parents=True)
    (gens / "new_a").mkdir(parents=True)
    (gens / "new_b").mkdir(parents=True)

    link_a = tmp_path / "modeA_pre2024"
    link_mf = tmp_path / "manifest_sha256.json"
    link_b = tmp_path / "modeB_2024plus"
    os.symlink(".generations/old_a", link_a)
    os.symlink("modeA_pre2024/manifest_sha256.json", link_mf)
    os.symlink(".generations/old_b", link_b)

    orig_swap = cli_mod._atomic_swap_symlink
    call_n = 0

    def _fail_on_third(lp: Path, rel: str, tag: str) -> tuple[str | None, Path | None]:
        nonlocal call_n
        call_n += 1
        if call_n == 3:
            raise OSError("injected mid-swap failure")
        return orig_swap(lp, rel, tag)

    monkeypatch.setattr(cli_mod, "_atomic_swap_symlink", _fail_on_third)
    with pytest.raises(OSError, match="injected mid-swap failure"):
        cli_mod.promote_generation_symlinks_transactional(
            [
                (link_a, ".generations/new_a"),
                (link_mf, "modeA_pre2024/manifest_sha256.json"),
                (link_b, ".generations/new_b"),
            ],
            "testrun",
        )
    # ALL symlinks MUST have rolled back cleanly to their exact prior targets!
    assert os.readlink(link_a) == ".generations/old_a"
    assert os.readlink(link_mf) == "modeA_pre2024/manifest_sha256.json"
    assert os.readlink(link_b) == ".generations/old_b"


def test_ce_carbon_6_native_zscore_1bar_intraday_strict_pit_outages_and_cna_clock() -> None:
    """CE-CARBON-6A..6F: T=1 & 1m intraday non-zero FP32, strict PIT gate, CFTC outages, CN_A."""
    # Build 20-day DFF series + 4-week Fed Net Liq + FINRA BRK/B + Ken French + NFCI
    dff_rows = ["observation_date,DFF"]
    for k in range(25):
        d = dt.date(2023, 11, 20) + dt.timedelta(days=k)
        if d.weekday() < 5:
            dff_rows.append(f"{d.isoformat()},{5.10 + 0.02 * (k % 5):.2f}")
    nfci_csv = b"observation_date,NFCI\n2023-12-01,-0.40\n2023-12-08,-0.45\n2023-12-15,-0.50\n"
    walcl_csv = (
        b"observation_date,WALCL\n2023-12-06,7737000\n2023-12-13,7739000\n2023-12-20,7724000\n"
    )
    tga_csv = b"observation_date,WTREGEN\n2023-12-06,680000\n2023-12-13,690000\n2023-12-20,720000\n"
    rrp_csv = b"observation_date,RRPONTSYD\n2023-12-06,846.0\n2023-12-13,823.0\n2023-12-20,779.0\n"
    frames = {
        "DFF": parse_fred_pack1_csv("\n".join(dff_rows).encode(), "DFF"),
        "NFCI": parse_fred_pack1_csv(nfci_csv, "NFCI"),
        "WALCL": parse_fred_pack1_csv(walcl_csv, "WALCL"),
        "WTREGEN": parse_fred_pack1_csv(tga_csv, "WTREGEN"),
        "RRPONTSYD": parse_fred_pack1_csv(rrp_csv, "RRPONTSYD"),
    }
    fl = build_fed_net_liquidity_composite(frames["WALCL"], frames["WTREGEN"], frames["RRPONTSYD"])
    fb = build_cross_market_fx_stress_bridge(frames, fl)
    kf_df = parse_ken_french_daily_zip(
        _make_zip_bytes(
            "kf.csv",
            "Header\n,Mkt-RF,SMB,HML,RF\n20231218,0.50,0.10,-0.20,0.02\n"
            "20231219,0.20,-0.10,0.10,0.02\n20231220,-0.80,0.30,0.05,0.02\n",
        ),
        "ff3_daily",
    )
    finra_sym, finra_mkt = parse_finra_cnms_txt(
        b"Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
        b"20231218|BRK/B|400|10|1000|Q\n"
        b"20231219|BRK/B|500|10|1000|Q\n"
        b"20231220|BRK/B|650|15|1000|Q\n"
    )
    bundle = HighDensitySourceBundle(
        data_mode=DataMode.MODE_A_PRE2024,
        fred_bridge=fb,
        fed_net_liquidity=fl,
        ken_french_daily=kf_df,
        finra_market_breadth=finra_mkt,
        finra_symbol_daily=finra_sym,
    )

    # 1. P0-B9-6A: Single-row T=1 live inference MUST produce non-zero FP32 scaled z-scores!
    q1 = canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(2023, 12, 22), event="open")
    r1 = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=np.array([q1], dtype=np.int64),
        market_id=np.array([MarketId.US_EQ], dtype=np.int64),
        instrument_type=np.array([InstrumentType.SINGLE_STOCK_US], dtype=np.int64),
        asset_uid=np.array([777], dtype=np.int64),
        asset_uid_to_symbol={777: "BRK.B"},  # P1-B9-6E: asset_uid_to_symbol + BRK.B -> BRK/B!
        min_periods=2,
    )
    idx = {n: i for i, n in enumerate(r1.feature_names)}
    assert float(r1.scaled_features_fp32[0, idx["p1_dff_pct"]]) != 0.0
    assert float(r1.scaled_features_fp32[0, idx["p5_finra_sym_short_ratio"]]) != 0.0
    assert math.isclose(
        float(r1.raw_features_fp64[0, idx["p5_finra_sym_short_ratio"]]), 0.65, abs_tol=1e-12
    )

    # 2. P0-B9-6A: 300x 1-minute intraday bars MUST NOT collapse to 0.0 at minute 299!
    t_1m = q1 + np.arange(300, dtype=np.int64) * (60 * 10**9)
    r_1m = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=t_1m,
        market_id=np.full(300, MarketId.US_EQ, dtype=np.int64),
        instrument_type=np.full(300, InstrumentType.SINGLE_STOCK_US, dtype=np.int64),
        asset_uid=np.full(300, 777, dtype=np.int64),
        asset_uid_to_symbol={777: "BRK.B"},
        min_periods=2,
    )
    c_dff = idx["p1_dff_pct"]
    assert float(r_1m.scaled_features_fp32[299, c_dff]) == float(r1.scaled_features_fp32[0, c_dff])
    assert float(r_1m.scaled_features_fp32[299, c_dff]) != 0.0

    # 3. P0-B9-6C: require_strict_pit=True quarantines ALL NON_STRICT_PIT_FEATURE_SET to ERA_ABSENT!
    r_strict = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=np.array([q1], dtype=np.int64),
        market_id=np.array([MarketId.US_EQ], dtype=np.int64),
        instrument_type=np.array([InstrumentType.SINGLE_STOCK_US], dtype=np.int64),
        asset_uid=np.array([777], dtype=np.int64),
        asset_uid_to_symbol={777: "BRK.B"},
        require_strict_pit=True,
        min_periods=2,
    )
    assert r_strict.provenance_manifest["require_strict_pit"] is True
    for col_np in NON_STRICT_PIT_FEATURE_SET:
        ci_np = idx[col_np]
        assert r_strict.presence_i8[0, ci_np] == EraTag.ERA_ABSENT
        assert r_strict.raw_features_fp64[0, ci_np] == 0.0
        assert r_strict.scaled_features_fp32[0, ci_np] == np.float32(0.0)
    # Strict-PIT features (DFF, Fed Net Liq, FINRA) remain FRESH!
    assert r_strict.presence_i8[0, idx["p1_dff_pct"]] == EraTag.FRESH
    assert r_strict.presence_i8[0, idx["p5_finra_sym_short_ratio"]] == EraTag.FRESH

    # 4. P0-B9-6B: CFTC 2013/2018-19 shutdowns, 2023 ION cyberattack, and pre-1992 semi-monthly lag!
    assert len(CFTC_KNOWN_OUTAGE_RELEASE_OVERRIDES) >= 20
    assert compute_cftc_pit_clocks(dt.date(2018, 12, 24))[0] == dt.date(2019, 2, 1)
    assert compute_cftc_pit_clocks(dt.date(2023, 1, 31))[0] == dt.date(2023, 2, 24)
    assert compute_cftc_pit_clocks(dt.date(2013, 10, 1))[0] == dt.date(2013, 10, 21)
    pre92_rel, _, _, _ = compute_cftc_pit_clocks(dt.date(1986, 1, 15))
    assert (pre92_rel - dt.date(1986, 1, 15)).days >= 12

    # 5. P1-B9-6F: CN_A Fri 01:30Z sees Thu 21:30Z public Fed H.4.1 release (4h post-release)!
    cn_fri_open = _utc_ns(2023, 12, 22, 1, 30)  # Fri 09:30 Asia/Shanghai == Fri 01:30 UTC
    r_cn = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=np.array([cn_fri_open], dtype=np.int64),
        market_id=np.array([MarketId.CN_A], dtype=np.int64),
        instrument_type=np.array([InstrumentType.SINGLE_STOCK_CN], dtype=np.int64),
        asset_uid=np.array([201], dtype=np.int64),
        min_periods=2,
    )
    c_liq = idx["p1_fed_net_liq_bn"]
    assert r_cn.presence_i8[0, c_liq] == EraTag.FRESH
    # Sees Wed 2023-12-20 H.4.1 (7724 - 720 - 779 = 6225 Bn) released Thu 2023-12-21 21:30 UTC!
    assert math.isclose(float(r_cn.raw_features_fp64[0, c_liq]), 6225.0, abs_tol=1e-9)
    assert int(r_cn.source_avail_ts_ns[0, c_liq]) == et_clock_to_utc_ns(
        dt.date(2023, 12, 21), 16, 30
    )


# ---------------------------------------------------------------------------
# 7. Live Disk Mode A Seal, Cryptographic SHA-256 & <= 450 MiB Budget Verification
# ---------------------------------------------------------------------------


def test_live_harvested_high_density_layer_mode_a_seal_hashes_and_budget() -> None:
    """Read-only cryptographic & Mode A seal verification of live harvested state directory."""
    if not (LIVE_STATE_ROOT / "modeA_pre2024" / "manifest_sha256.json").is_file():
        pytest.skip("Live high-density data layer not yet harvested on disk")

    # 1. Atomic symlink swap layout check
    mode_a_link = LIVE_STATE_ROOT / "modeA_pre2024"
    assert mode_a_link.is_symlink(), "modeA_pre2024 MUST be an atomic generation symlink"
    target_rel = os.readlink(mode_a_link)
    assert target_rel.startswith(".generations/modeA_"), f"unexpected target {target_rel}"

    # 2. Hard disk footprint cap <= 450 MiB across entire state root (real POSIX du -sb)!
    du_out = subprocess.run(
        ["du", "-sb", str(LIVE_STATE_ROOT)], capture_output=True, text=True, check=True
    ).stdout
    du_bytes = int(du_out.strip().split()[0])
    assert du_bytes <= DISK_BUDGET_BYTES, (
        f"Disk cap exceeded (du -sb): {du_bytes} > {DISK_BUDGET_BYTES} (450 MiB)"
    )

    # 2B. P1-5: modeA_pre2024/audit_summary.json MUST NOT leak Mode B or post-2023 metadata!
    audit_sum_path = mode_a_link / "audit_summary.json"
    assert audit_sum_path.is_file()
    audit_sum = json.loads(audit_sum_path.read_text(encoding="utf-8"))
    audit_sum_no_ts = {k: v for k, v in audit_sum.items() if k != "generated_utc"}
    # Check keys, notes, and archive filenames (excluding 64-hex SHA digests) for Mode B leaks
    for rec_d in audit_sum_no_ts.get("receipts_mode_a", []):
        assert "rows_mode_b" not in rec_d
        assert "mode_b" not in json.dumps(rec_d.get("notes", "")).lower()
        for k_e in rec_d.get("extra", {}):
            assert "mode_b" not in k_e.lower()
            assert not any(yr in k_e for yr in ("2024", "2025", "2026"))
        raw_zips = rec_d.get("extra", {}).get("raw_zip_sha256", {})
        if isinstance(raw_zips, dict):
            for zname in raw_zips:
                assert not any(yr in zname for yr in ("2024", "2025", "2026"))

    # 3. Verify root manifest + Mode A manifest SHA-256 sidecar and EVERY Parquet hash & seal!
    manifest_path = mode_a_link / "manifest_sha256.json"
    sidecar_path = mode_a_link / "manifest_sha256.sha256"
    assert sidecar_path.is_file()
    expected_m_sha = sidecar_path.read_text(encoding="utf-8").strip().split()[0]
    actual_m_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert actual_m_sha == expected_m_sha

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_map = manifest["files"]
    assert len(files_map) >= 25, f"Expected >= 25 Mode A parquets, got {len(files_map)}"

    # Verify EVERY Mode A parquet on disk matches manifest SHA-256 and passes strict Mode A seal!
    for rel_path, meta in files_map.items():
        fp = mode_a_link / rel_path
        assert fp.is_file(), f"Missing manifest file: {rel_path}"
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_sha == meta["sha256"], f"SHA-256 mismatch on {rel_path}"
        # Read clock columns efficiently via pyarrow for huge tables (FINRA)
        pf = pq.ParquetFile(fp)
        check_cols = [
            c
            for c in pf.schema_arrow.names
            if c
            in (
                "obs_date",
                "avail_date",
                "release_date",
                "obs_ts_ns",
                "release_ts_ns",
                "avail_ts_ns",
            )
            or c.endswith("__avail_ts_ns")
            or c.endswith("__oldest_avail_ts_ns")
        ]
        df_clocks = pf.read(columns=check_cols).to_pandas()
        assert_high_density_mode_a_sealed(df_clocks)
        assert int(df_clocks["avail_ts_ns"].max()) < SEAL_CUTOFF_TS_NS

    # 4. Load HighDensitySourceBundle in MODE_A_PRE2024 with hash verification and align live!
    bundle = HighDensitySourceBundle.load_from_root(
        LIVE_STATE_ROOT, data_mode=DataMode.MODE_A_PRE2024, verify_hashes=True
    )
    dec = np.array(
        [
            canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(1950, 6, 15), event="open"),
            canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(2023, 12, 22), event="open"),
            _utc_ns(2023, 12, 22, 21, 0),
            _utc_ns(2023, 12, 22, 21, 0),
            canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(2023, 12, 29), event="open"),
        ],
        dtype=np.int64,
    )
    mkt = np.array(
        [
            MarketId.US_EQ,
            MarketId.US_EQ,
            MarketId.CRYPTO_24X7,
            MarketId.CRYPTO_24X7,
            MarketId.US_EQ,
        ],
        dtype=np.int64,
    )
    inst = np.array(
        [
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.CRYPTO_PERP,
            InstrumentType.CRYPTO_SPOT,
            InstrumentType.SINGLE_STOCK_US,
        ],
        dtype=np.int64,
    )
    uid = np.array([101, 101, 301, 302, 101], dtype=np.int64)
    res = align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id=UnifiedDatasetId.DATASET_1926_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=dec,
        market_id=mkt,
        instrument_type=inst,
        asset_uid=uid,
        symbols=["AAPL", "AAPL", "BTCUSDT", "BTCUSDT", "NA"],
    )
    assert res.scaled_features_fp32.dtype == np.float32
    assert np.all(np.isfinite(res.scaled_features_fp32))
    idx_map = {n: i for i, n in enumerate(res.feature_names)}
    # Live 1950 US has Ken French FRESH and FINRA/COT/Binance/WALCL ERA_ABSENT!
    assert res.presence_i8[0, idx_map["p3_kf_mkt_rf"]] == EraTag.FRESH
    assert res.presence_i8[0, idx_map["p5_finra_mkt_short_ratio_vw"]] == EraTag.ERA_ABSENT
    assert res.presence_i8[0, idx_map["p2_cot_sp500_net_spec_pct_oi"]] == EraTag.ERA_ABSENT
    assert res.presence_i8[0, idx_map["p4_binance_mkt_funding_mean"]] == EraTag.ERA_ABSENT
    # Live 2023-12-22 US has FRED Fed Net Liq, COT, Ken French, and FINRA AAPL all FRESH!
    assert res.presence_i8[1, idx_map["p1_fed_net_liq_bn"]] == EraTag.FRESH
    assert res.presence_i8[1, idx_map["p2_cot_sp500_net_spec_pct_oi"]] == EraTag.FRESH
    assert res.presence_i8[1, idx_map["p3_kf_mkt_rf"]] == EraTag.FRESH
    assert res.presence_i8[1, idx_map["p5_finra_sym_short_ratio"]] == EraTag.FRESH
    # Live 2023-12-22 Crypto PERP (FM-8=53) ALL 6 Pack 4 FRESH; Crypto SPOT (FM-8=52) ALL ABSENT!
    p4_cols = [i for i, n in enumerate(res.feature_names) if n.startswith("p4_")]
    assert np.all(res.presence_i8[2, p4_cols] == EraTag.FRESH)
    assert np.all(res.presence_i8[3, p4_cols] == EraTag.ERA_ABSENT)
    assert res.presence_i8[2, idx_map["p2_cot_sp500_net_spec_pct_oi"]] == EraTag.FRESH
    assert res.presence_i8[2, idx_map["p5_finra_mkt_short_ratio_vw"]] == EraTag.ERA_ABSENT
    assert res.presence_i8[2, idx_map["p3_kf_mkt_rf"]] == EraTag.ERA_ABSENT
    # P0-2 Live: Dead TEDRATE on 2023-12-29 MUST be STALE_PIT (0), NOT FRESH (+1)!
    assert res.presence_i8[4, idx_map["p1_tedrate_pct"]] == EraTag.STALE_PIT
    # P1-1 Live: Nasdaq ticker "NA" (Nano Labs) MUST be preserved in live FINRA symbol daily!
    assert res.presence_i8[4, idx_map["p5_finra_sym_short_ratio"]] >= 0
    # P1-2 Live: Binance market aggregate has max delay <= 60s from 8h boundary (zero +6h FTX lag)!
    agg_live = bundle.binance_funding_aggregate
    max_delay_ns = int((agg_live["avail_ts_ns"] - agg_live["bucket_ts_ns"]).max())
    assert max_delay_ns <= 60 * 10**9
    # Every non-absent matched source clock strictly < SEAL_CUTOFF_TS_NS and <= decision_ts_ns!
    valid_cells = res.presence_i8 >= 0
    assert bool(np.all(res.source_avail_ts_ns[valid_cells] < SEAL_CUTOFF_TS_NS))
    dec_2d = np.broadcast_to(dec[:, None], res.source_avail_ts_ns.shape)
    assert bool(np.all(res.source_avail_ts_ns[valid_cells] <= dec_2d[valid_cells]))

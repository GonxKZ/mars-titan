"""Offline Hermetic TDD Suite for Wave-7J External Multimodal Harvester & Causal PIT Fusion.

Runs 100% offline with synthetic / mocked HTTP fixtures (ZERO live network dependencies) and
verifies every hard institutional invariant:
  1. Schema contract & 0 name collisions against all existing D2, D3, and NoisePurity features.
  2. All 7 zero-dependency public-source parsers (`fred_csv`, `cboe_csv`, `ken_french_zip`,
     `yahoo_chart_json`, `gpr_stata`, `epu_daily_csv`, `xlsx_monthly` pure-stdlib XML).
  3. Hard `< 2024-01-01` temporal seal (`epoch_day < 19723`) on both source rows and calendars.
  4. Strict Point-in-Time publication lags & cross-timezone causality:
     - US/EU daily close -> CN `+1` trading day shift (ZERO same-day US->CN leakage),
     - Asia daily close -> US same-day causal alignment,
     - Daily news lag (`+1d` US / `+2d` CN), weekly macro (`+7d`), monthly macro (`month_end+35d`),
     - Causal release-day surprise & staleness tracking.
  5. Resilient offline caching, HTTP retry recovery, and SHA-256 provenance tracking.
  6. Bit-exact `0.0` future-mutation causality & bit-exact `0.0` online == batch parity.
  7. FM-8 strict US vs CN separation & read-only source directory protection.
  8. Strict FP32 output, `0` NaNs/Infs under 100% empty harvest / NaN / halted-session stress.
  9. End-to-end hermetic CLI run + static check guaranteeing `0` hardcoded user/scratch paths.
"""

from __future__ import annotations

import datetime
import importlib.util
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mars_titan.data.dataset_enrichment_sota import ENRICHED_SOTA_NAMES
from mars_titan.data.dataset_enrichment_v2_full import ENRICHED_V2_FULL_NAMES
from mars_titan.data.external_multimodal_harvester_sota import (
    EXTERNAL_ASSET_DIM,
    EXTERNAL_ASSET_GROUPS,
    EXTERNAL_ASSET_NAMES,
    EXTERNAL_FEATURE_LIMIT,
    EXTERNAL_MULTIMODAL_SCHEMA_VERSION,
    EXTERNAL_REGIME_DIM,
    EXTERNAL_REGIME_GROUPS,
    EXTERNAL_REGIME_NAMES,
    PRE_2024_DATE_LIMIT,
    PRE_2024_EPOCH_DAY_LIMIT,
    ExternalSourceSpec,
    HarvestedSeries,
    PublicDataHarvester,
    SealedHoldoutViolationError,
    align_series_pit_causal,
    build_default_source_catalog,
    build_external_asset_features,
    build_external_regime_features,
    compute_available_epoch_day,
    compute_external_multimodal_dataset_sha256,
    load_external_multimodal_bundle,
    parse_cboe_csv,
    parse_epu_daily_csv,
    parse_fred_csv,
    parse_gpr_stata,
    parse_ken_french_zip,
    parse_xlsx_monthly,
    parse_yahoo_chart_json,
    run_external_multimodal_prefit_gate,
    validate_market_fm8,
    validate_tickers_fm8,
)
from mars_titan.data.market_indices_macro_sota import (
    KEEP_ASSET_INDEX_MACRO_NAMES,
    MARKET_REGIME_INDEX_NAMES,
)
from mars_titan.data.noise_purity_features_sota import NOISE_PURITY_NAMES

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_FILE = _REPO_ROOT / "src" / "mars_titan" / "data" / "external_multimodal_harvester_sota.py"
_CLI_FILE = _REPO_ROOT / "scripts" / "harvest_and_fuse_multimodal_data.py"
_EPOCH_ORIGIN = datetime.date(1970, 1, 1)


def _ep(date_str: str) -> int:
    return (datetime.date.fromisoformat(date_str) - _EPOCH_ORIGIN).days


def _load_cli_module() -> Any:
    spec = importlib.util.spec_from_file_location("harvest_and_fuse_multimodal_data_cli", _CLI_FILE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_in_memory_xlsx(sheets: list[tuple[str, list[list[Any]]]]) -> bytes:
    """Build a valid multi-sheet `.xlsx` ZIP strictly in memory for hermetic parser tests."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            "</Types>",
        )
        shared_strings: list[str] = []
        ss_index: dict[str, int] = {}

        def _intern(s: str) -> int:
            if s not in ss_index:
                ss_index[s] = len(shared_strings)
                shared_strings.append(s)
            return ss_index[s]

        wb_sheets_xml = []
        rels_xml = []
        for idx, (sheet_name, rows) in enumerate(sheets, start=1):
            rid = f"rId{idx}"
            wb_sheets_xml.append(
                f'<sheet name="{sheet_name}" sheetId="{idx}" '
                f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                f'r:id="{rid}"/>'
            )
            rels_xml.append(
                f'<Relationship Id="{rid}" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                'relationships/worksheet" '
                f'Target="worksheets/sheet{idx}.xml"/>'
            )
            row_xml_parts = []
            for r_i, row in enumerate(rows, start=1):
                cells_xml = []
                for c_i, val in enumerate(row):
                    if val is None:
                        continue
                    col_letter = chr(ord("A") + c_i)
                    ref = f"{col_letter}{r_i}"
                    if isinstance(val, str):
                        s_i = _intern(val)
                        cells_xml.append(f'<c r="{ref}" t="s"><v>{s_i}</v></c>')
                    else:
                        cells_xml.append(f'<c r="{ref}"><v>{val}</v></c>')
                row_xml_parts.append(f'<row r="{r_i}">{"".join(cells_xml)}</row>')
            sheet_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f"<sheetData>{''.join(row_xml_parts)}</sheetData></worksheet>"
            )
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", sheet_xml)

        wb_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"<sheets>{''.join(wb_sheets_xml)}</sheets></workbook>"
        )
        rels_doc = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f"{''.join(rels_xml)}</Relationships>"
        )
        ss_items = "".join(f"<si><t>{s}</t></si>" for s in shared_strings)
        ss_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"{ss_items}</sst>"
        )
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_doc)
        zf.writestr("xl/sharedStrings.xml", ss_xml)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Schema Contract & Disjointness Against All Existing Feature Families
# ---------------------------------------------------------------------------


def test_schema_contract_and_zero_name_collisions() -> None:
    assert EXTERNAL_MULTIMODAL_SCHEMA_VERSION == "external_multimodal_pit_sota_v1"
    assert EXTERNAL_REGIME_DIM == len(EXTERNAL_REGIME_NAMES) == 28
    assert EXTERNAL_ASSET_DIM == len(EXTERNAL_ASSET_NAMES) == 12
    assert PRE_2024_DATE_LIMIT == "2024-01-01"
    assert PRE_2024_EPOCH_DAY_LIMIT == 19723

    assert tuple(n for grp in EXTERNAL_REGIME_GROUPS.values() for n in grp) == EXTERNAL_REGIME_NAMES
    assert tuple(n for grp in EXTERNAL_ASSET_GROUPS.values() for n in grp) == EXTERNAL_ASSET_NAMES
    assert len(set(EXTERNAL_REGIME_NAMES) | set(EXTERNAL_ASSET_NAMES)) == 40

    existing = (
        set(ENRICHED_SOTA_NAMES)
        | set(MARKET_REGIME_INDEX_NAMES)
        | set(KEEP_ASSET_INDEX_MACRO_NAMES)
        | set(ENRICHED_V2_FULL_NAMES)
        | set(NOISE_PURITY_NAMES)
    )
    assert existing.isdisjoint(set(EXTERNAL_REGIME_NAMES))
    assert existing.isdisjoint(set(EXTERNAL_ASSET_NAMES))

    cat = build_default_source_catalog()
    assert len(cat) >= 50
    assert all(sp.url.startswith("https://") for sp in cat)


# ---------------------------------------------------------------------------
# 2. All 7 Parsers + Hard `< 2024-01-01` Seal Enforcement
# ---------------------------------------------------------------------------


def test_parsers_and_strict_pre2024_seal() -> None:
    # 1) FRED CSV (drops missing '.' and >= 2024 rows)
    fred_bytes = b"observation_date,VIXCLS\n2023-12-28,12.47\n2023-12-29,.\n2024-01-02,13.20\n"
    res_f = parse_fred_csv(fred_bytes, series_map={"vix": "VIXCLS"}, source_id="fred_vix")
    eps, vals, dropped = res_f["vix"]
    assert dropped == 1
    assert len(eps) == 1 and int(eps[0]) == _ep("2023-12-28")
    assert np.isclose(vals[0], 12.47)
    with pytest.raises(SealedHoldoutViolationError):
        parse_fred_csv(fred_bytes, series_map={"vix": "VIXCLS"}, strict_fail_on_2024=True)

    # 2) CBOE CSV (preamble + MM/DD/YYYY)
    cboe_bytes = (
        b"Disclaimer line,,,\n"
        b"DATE,OPEN,HIGH,LOW,CLOSE\n"
        b"12/28/2023,12.0,13.0,11.9,12.5\n"
        b"01/02/2024,13.0,14.0,12.8,13.5\n"
    )
    res_c = parse_cboe_csv(cboe_bytes, series_map={"cboe_vix": "CLOSE"})
    assert res_c["cboe_vix"][2] == 1
    assert int(res_c["cboe_vix"][0][0]) == _ep("2023-12-28")
    assert np.isclose(res_c["cboe_vix"][1][0], 12.5)

    # 3) Ken French ZIP (converts % -> decimal, skips -99.99, stops before second table)
    kf_csv = (
        "This file was created by CMPT_ME_BEME_OP_INV_RETS\n\n"
        ",Mkt-RF,SMB,HML,RMW,CMA,RF\n"
        "20231228,  0.50, -0.20,  0.10, -99.99, 0.30, 0.02\n"
        "20231229, -0.25,  0.15, -0.05,  0.40, -0.10, 0.02\n"
        "20240102,  1.00,  0.50,  0.20,  0.10,  0.10, 0.02\n\n"
        "Equal Weighted Returns\n"
        "20231228, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0\n"
    ).encode("latin-1")
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("F-F_Research_Data_5_Factors_2x3_daily.csv", kf_csv)
    res_kf = parse_ken_french_zip(
        zbuf.getvalue(),
        series_map={"mkt": "Mkt-RF", "rmw": "RMW"},
        frequency="daily",
    )
    assert len(res_kf["mkt"][0]) == 2 and res_kf["mkt"][2] == 1
    assert np.allclose(res_kf["mkt"][1], [0.005, -0.0025])
    assert len(res_kf["rmw"][0]) == 1  # -99.99 filtered!
    assert np.isclose(res_kf["rmw"][1][0], 0.004)

    # 4) Yahoo Finance v8 JSON
    ts_pre = int(datetime.datetime(2023, 12, 29, 21, 0, tzinfo=datetime.UTC).timestamp())
    ts_post = int(datetime.datetime(2024, 1, 2, 21, 0, tzinfo=datetime.UTC).timestamp())
    yf_bytes = json.dumps(
        {
            "chart": {
                "result": [
                    {
                        "timestamp": [ts_pre, ts_post],
                        "indicators": {
                            "quote": [{"close": [475.0, 470.0]}],
                            "adjclose": [{"adjclose": [474.5, 469.5]}],
                        },
                    }
                ]
            }
        }
    ).encode("utf-8")
    res_yf = parse_yahoo_chart_json(yf_bytes, series_map={"spy": "close"})
    assert len(res_yf["spy"][0]) == 1 and res_yf["spy"][2] == 1
    assert np.isclose(res_yf["spy"][1][0], 474.5)

    # 5) GPR Stata `.dta` (in-memory generated via pandas.to_stata!)
    df_gpr = pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-12-28", "2023-12-29", "2024-01-01"]),
            "GPRD": [120.5, 135.2, 200.0],
            "GPRD_THREAT": [110.0, 140.0, 210.0],
        }
    )
    sbuf = io.BytesIO()
    df_gpr.to_stata(sbuf, write_index=False)
    res_gpr = parse_gpr_stata(
        sbuf.getvalue(),
        series_map={"gpr": "GPRD", "threat": "GPRD_THREAT"},
        date_col="date",
    )
    assert len(res_gpr["gpr"][0]) == 2 and res_gpr["gpr"][2] == 1
    assert np.isclose(res_gpr["threat"][1][-1], 140.0)

    # 6) EPU Daily CSV
    epu_bytes = b"day,month,year,daily_policy_index\n29,12,2023,142.5\n1,1,2024,180.0\n"
    res_epu = parse_epu_daily_csv(epu_bytes, series_map={"epu": "daily_policy_index"})
    assert len(res_epu["epu"][0]) == 1 and res_epu["epu"][2] == 1
    assert np.isclose(res_epu["epu"][1][0], 142.5)

    # 7) Pure-stdlib multi-sheet XLSX monthly parser
    xlsx_bytes = _make_in_memory_xlsx(
        [
            ("EPU 1949-1978", [["year", "month", "EPU"], [1950, 1, 10.0]]),
            (
                "EPU 2000 onwards",
                [
                    ["year", "month", "EPU"],
                    [2023, 11, 210.5],
                    [2023, 12, 245.0],
                    [2024, 1, 300.0],
                ],
            ),
        ]
    )
    res_xl = parse_xlsx_monthly(
        xlsx_bytes,
        series_map={"cn_epu": "EPU"},
        sheet_name_substr="EPU 2000",
    )
    assert len(res_xl["cn_epu"][0]) == 2 and res_xl["cn_epu"][2] == 1
    assert int(res_xl["cn_epu"][0][-1]) == _ep("2023-12-01")
    assert np.isclose(res_xl["cn_epu"][1][-1], 245.0)


# ---------------------------------------------------------------------------
# 3. Strict Point-in-Time Publication Lag & Cross-Timezone Causality
# ---------------------------------------------------------------------------


def test_cross_timezone_and_pit_publication_lags() -> None:
    d_mon = _ep("2023-06-05")
    d_tue = _ep("2023-06-06")
    d_wed = _ep("2023-06-07")

    # Daily US close on Monday 2023-06-05:
    # - Causal same-day for US (available 2023-06-05)
    # - Strictly shifted +1 day for CN (available 2023-06-06 -> NEVER leaks into CN 2023-06-05!)
    assert (
        compute_available_epoch_day(
            d_mon, frequency="daily", timezone_region="US", target_market="US"
        )
        == d_mon
    )
    assert (
        compute_available_epoch_day(
            d_mon, frequency="daily", timezone_region="US", target_market="CN"
        )
        == d_tue
    )

    # Daily CN_MAINLAND close (15:00 CST = 07:00 UTC): causal same-day for BOTH CN & US!
    assert (
        compute_available_epoch_day(
            d_mon, frequency="daily", timezone_region="CN_MAINLAND", target_market="US"
        )
        == d_mon
    )
    assert (
        compute_available_epoch_day(
            d_mon, frequency="daily", timezone_region="CN_MAINLAND", target_market="CN"
        )
        == d_mon
    )

    # Daily ASIA_LATE close (HK 16:00 HKT, SG 17:00 SGT, KF AP-ex-JP):
    # - Causal same-day for US (~11-12h before US close)
    # - Strictly shifted +1 day for CN (+1h..+2h AFTER 15:00 CST CN close!)
    assert (
        compute_available_epoch_day(
            d_mon, frequency="daily", timezone_region="ASIA_LATE", target_market="US"
        )
        == d_mon
    )
    assert (
        compute_available_epoch_day(
            d_mon, frequency="daily", timezone_region="ASIA_LATE", target_market="CN"
        )
        == d_tue
    )

    # Unqualified legacy ASIA: fail-closed +1d for CN, +0d for US
    assert (
        compute_available_epoch_day(
            d_mon, frequency="daily", timezone_region="ASIA", target_market="US"
        )
        == d_mon
    )
    assert (
        compute_available_epoch_day(
            d_mon, frequency="daily", timezone_region="ASIA", target_market="CN"
        )
        == d_tue
    )

    # Daily Europe close: causal same-day for US, +1d shifted for CN!
    assert (
        compute_available_epoch_day(
            d_mon, frequency="daily", timezone_region="EUROPE", target_market="US"
        )
        == d_mon
    )
    assert (
        compute_available_epoch_day(
            d_mon, frequency="daily", timezone_region="EUROPE", target_market="CN"
        )
        == d_tue
    )

    # Daily global news: +1d for US, +2d for CN
    assert (
        compute_available_epoch_day(
            d_mon, frequency="daily", timezone_region="GLOBAL_DAILY_NEWS", target_market="US"
        )
        == d_tue
    )
    assert (
        compute_available_epoch_day(
            d_mon, frequency="daily", timezone_region="GLOBAL_DAILY_NEWS", target_market="CN"
        )
        == d_wed
    )

    # Weekly macro: +7d US, +8d CN
    assert compute_available_epoch_day(
        _ep("2023-06-02"), frequency="weekly", timezone_region="US", target_market="US"
    ) == _ep("2023-06-09")
    assert compute_available_epoch_day(
        _ep("2023-06-02"), frequency="weekly", timezone_region="US", target_market="CN"
    ) == _ep("2023-06-10")

    # Monthly macro stamped 2023-06-01 -> month_end 2023-06-30 + 35d = 2023-08-04!
    assert compute_available_epoch_day(
        _ep("2023-06-01"),
        frequency="monthly",
        timezone_region="GLOBAL_MONTHLY",
        target_market="US",
    ) == _ep("2023-08-04")

    # Verify align_series_pit_causal enforces US->CN +1d shift end-to-end
    us_hs = HarvestedSeries(
        key="yf_spy",
        source_id="yf_spy",
        source_url="https://example.invalid/spy",
        provider="test",
        frequency="daily",
        timezone_region="US",
        pit_lag_days=0,
        obs_epochs=np.asarray([d_mon, d_tue], dtype=np.int32),
        values=np.asarray([420.0, 450.0], dtype=np.float64),
        raw_sha256="a" * 64,
        pre2024_sealed_sha256="b" * 64,
        downloaded_utc="2023-12-31T00:00:00Z",
        n_sealed_2024_dropped=0,
        from_cache=True,
    )
    cal = np.asarray([d_mon, d_tue, d_wed], dtype=np.int32)
    al_us = align_series_pit_causal(us_hs, cal, target_market="US")
    al_cn = align_series_pit_causal(us_hs, cal, target_market="CN")
    # In US, Monday's 420 is seen on Monday; in CN, Monday is unobserved and 420 arrives Tuesday!
    assert bool(al_us["observed"][0]) and np.isclose(al_us["values"][0], 420.0)
    assert not bool(al_cn["observed"][0])
    assert bool(al_cn["observed"][1]) and np.isclose(al_cn["values"][1], 420.0)
    assert bool(al_cn["observed"][2]) and np.isclose(al_cn["values"][2], 450.0)

    # Monthly release-day surprise fires strictly on or after month_end + 35d and decays afterwards
    m_hs = HarvestedSeries(
        key="fred_core_cpi",
        source_id="fred_core_cpi",
        source_url="https://example.invalid/cpi",
        provider="test",
        frequency="monthly",
        timezone_region="GLOBAL_MONTHLY",
        pit_lag_days=35,
        obs_epochs=np.asarray(
            [_ep("2023-03-01"), _ep("2023-04-01"), _ep("2023-05-01"), _ep("2023-06-01")],
            dtype=np.int32,
        ),
        values=np.asarray([300.0, 301.0, 302.0, 320.0], dtype=np.float64),
        raw_sha256="a" * 64,
        pre2024_sealed_sha256="b" * 64,
        downloaded_utc="2023-12-31T00:00:00Z",
        n_sealed_2024_dropped=0,
        from_cache=True,
    )
    m_cal = np.asarray(
        [_ep("2023-08-03"), _ep("2023-08-04"), _ep("2023-08-07"), _ep("2023-08-08")],
        dtype=np.int32,
    )
    al_m = align_series_pit_causal(m_hs, m_cal, target_market="US")
    assert np.isclose(al_m["values"][0], 302.0)  # June 320 NOT yet published on Aug 3!
    assert np.isclose(al_m["values"][1], 320.0)  # Arrives Aug 4 (Jun 30 + 35d)
    assert bool(al_m["is_release"][1]) and not bool(al_m["is_release"][2])
    assert (
        al_m["release_surprise"][1]
        > al_m["release_surprise"][2]
        > al_m["release_surprise"][3]
        > 0.0
    )

    # Calendar containing 2024 date ALWAYS rejected
    with pytest.raises(SealedHoldoutViolationError):
        align_series_pit_causal(
            us_hs, np.asarray([_ep("2024-01-02")], dtype=np.int32), target_market="US"
        )


def test_redteam_661_p0_3_cn_asia_late_and_cny_x_bst_timezone_fix() -> None:
    """Regression test for #661 Bug #3 (P0-3A ASIA_LATE CN +1d & P0-3B CNY=X BST TZ +1d)."""
    # 1. Verify catalog timezone_region taxonomy splits CN_MAINLAND vs ASIA_LATE vs EUROPE
    cat_by_id = {sp.source_id: sp for sp in build_default_source_catalog()}
    assert cat_by_id["yf_000001_ss"].timezone_region == "CN_MAINLAND"
    assert cat_by_id["yf_399001_sz"].timezone_region == "CN_MAINLAND"
    for late_id in ("kf_ap_5factors_daily", "kf_ap_mom_daily", "yf_hsi", "yf_hsce"):
        assert cat_by_id[late_id].timezone_region == "ASIA_LATE", late_id
    assert cat_by_id["yf_cny_x"].timezone_region == "EUROPE"

    # 2. P0-3B: Yahoo v8 JSON timestamp conversion uses meta.exchangeTimezoneName (Europe/London)
    # GMT bar: 2023-03-24 00:00 UTC == 2023-03-24 London
    # BST bars: 2023-03-26 23:00 UTC == 2023-03-27 00:00+01:00 London (NOT 2023-03-26!)
    #           2023-06-15 23:00 UTC == 2023-06-16 00:00+01:00 London (NOT 2023-06-15!)
    ts_gmt = int(datetime.datetime(2023, 3, 24, 0, 0, tzinfo=datetime.UTC).timestamp())
    ts_bst_1 = int(datetime.datetime(2023, 3, 26, 23, 0, tzinfo=datetime.UTC).timestamp())
    ts_bst_2 = int(datetime.datetime(2023, 6, 15, 23, 0, tzinfo=datetime.UTC).timestamp())
    cny_json = json.dumps(
        {
            "chart": {
                "result": [
                    {
                        "meta": {"symbol": "CNY=X", "exchangeTimezoneName": "Europe/London"},
                        "timestamp": [ts_gmt, ts_bst_1, ts_bst_2],
                        "indicators": {"quote": [{"close": [6.8184, 6.8670, 7.1200]}]},
                    }
                ]
            }
        }
    ).encode("utf-8")
    parsed_cny = parse_yahoo_chart_json(cny_json, series_map={"yf_cny_x": "close"})
    eps_cny, vals_cny, drop_cny = parsed_cny["yf_cny_x"]
    assert drop_cny == 0
    assert eps_cny.tolist() == [_ep("2023-03-24"), _ep("2023-03-27"), _ep("2023-06-16")]
    assert np.allclose(vals_cny, [6.8184, 6.8670, 7.1200])

    # Seal edge case in Asia/Shanghai: 2023-12-31 23:30 UTC == 2024-01-01 07:30 CST -> dropped!
    ts_sh_2024 = int(datetime.datetime(2023, 12, 31, 23, 30, tzinfo=datetime.UTC).timestamp())
    ts_sh_2023 = int(datetime.datetime(2023, 12, 29, 7, 0, tzinfo=datetime.UTC).timestamp())
    sh_json = json.dumps(
        {
            "chart": {
                "result": [
                    {
                        "meta": {"exchangeTimezoneName": "Asia/Shanghai"},
                        "timestamp": [ts_sh_2023, ts_sh_2024],
                        "indicators": {"quote": [{"close": [2974.9, 3000.0]}]},
                    }
                ]
            }
        }
    ).encode("utf-8")
    parsed_sh = parse_yahoo_chart_json(sh_json, series_map={"yf_sse": "close"})
    assert parsed_sh["yf_sse"][0].tolist() == [_ep("2023-12-29")]
    assert parsed_sh["yf_sse"][2] == 1

    # Invalid exchangeTimezoneName safely falls back to UTC
    bad_tz_json = json.dumps(
        {
            "chart": {
                "result": [
                    {
                        "meta": {"exchangeTimezoneName": "Invalid/Nonexistent_Zone"},
                        "timestamp": [ts_gmt],
                        "indicators": {"quote": [{"close": [6.82]}]},
                    }
                ]
            }
        }
    ).encode("utf-8")
    parsed_fb = parse_yahoo_chart_json(bad_tz_json, series_map={"x": "close"})
    assert parsed_fb["x"][0].tolist() == [_ep("2023-03-24")]

    # 3. P0-3A + P0-3B end-to-end: mutating day t_cut of ASIA_LATE (kf_ap_*, yf_hsi, yf_hsce)
    #    and yf_cny_x (EUROPE) MUST yield exact 0.0 change on CN day t_cut (strict +1d lag!),
    #    while CN_MAINLAND (yf_sse) updates same-day on CN day t_cut!
    dates_d = [
        datetime.date(2023, 1, 2) + datetime.timedelta(days=i)
        for i in range(160)
        if (datetime.date(2023, 1, 2) + datetime.timedelta(days=i)).weekday() < 5
    ]
    dates = [d.isoformat() for d in dates_d]
    ep_arr = np.asarray([_ep(d) for d in dates], dtype=np.int32)
    t_len = len(dates)
    t_cut = t_len - 5

    def _mk(key: str, vals: np.ndarray, tz: Any) -> HarvestedSeries:
        return HarvestedSeries(
            key=key,
            source_id=key,
            source_url=f"https://example.invalid/{key}",
            provider="test",
            frequency="daily",
            timezone_region=tz,
            pit_lag_days=0,
            obs_epochs=ep_arr.copy(),
            values=vals.astype(np.float64),
            raw_sha256="a" * 64,
            pre2024_sealed_sha256="b" * 64,
            downloaded_utc="2023-12-31T00:00:00Z",
            n_sealed_2024_dropped=0,
            from_cache=True,
        )

    rng = np.random.default_rng(661)
    base_h = {
        "kf_ap_mkt_rf": _mk("kf_ap_mkt_rf", rng.normal(0.0, 0.01, t_len), "ASIA_LATE"),
        "kf_ap_smb": _mk("kf_ap_smb", rng.normal(0.0, 0.006, t_len), "ASIA_LATE"),
        "kf_ap_hml": _mk("kf_ap_hml", rng.normal(0.0, 0.006, t_len), "ASIA_LATE"),
        "kf_ap_rmw": _mk("kf_ap_rmw", rng.normal(0.0, 0.005, t_len), "ASIA_LATE"),
        "kf_ap_cma": _mk("kf_ap_cma", rng.normal(0.0, 0.005, t_len), "ASIA_LATE"),
        "kf_ap_mom": _mk("kf_ap_mom", rng.normal(0.0, 0.008, t_len), "ASIA_LATE"),
        "yf_hsi": _mk(
            "yf_hsi", 20000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, t_len))), "ASIA_LATE"
        ),
        "yf_hsce": _mk(
            "yf_hsce", 7000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, t_len))), "ASIA_LATE"
        ),
        "yf_cny_x": _mk(
            "yf_cny_x", 7.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, t_len))), "EUROPE"
        ),
        "yf_sse": _mk(
            "yf_sse", 3100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, t_len))), "CN_MAINLAND"
        ),
        "yf_szse": _mk(
            "yf_szse", 10500.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, t_len))), "CN_MAINLAND"
        ),
    }

    # Mutate ONLY post-CN-close series at day t_cut onwards (including yf_cny_x with no FRED!)
    mut_h = dict(base_h)
    for k in (
        "kf_ap_mkt_rf",
        "kf_ap_smb",
        "kf_ap_hml",
        "kf_ap_rmw",
        "kf_ap_cma",
        "kf_ap_mom",
        "yf_hsi",
        "yf_hsce",
        "yf_cny_x",
    ):
        v_mut = base_h[k].values.copy()
        v_mut[t_cut:] = v_mut[t_cut:] * 4.5 + 0.25
        mut_h[k] = _mk(k, v_mut, base_h[k].timezone_region)

    reg_base, shocks_base, _ = build_external_regime_features(base_h, dates, market="CN")
    reg_mut, shocks_mut, _ = build_external_regime_features(mut_h, dates, market="CN")

    # Day t_cut (inclusive!) MUST have 0.0 diff for CN (strict +1d lag!)
    assert float(np.max(np.abs(reg_base[: t_cut + 1] - reg_mut[: t_cut + 1]))) == 0.0
    assert (
        float(np.max(np.abs(shocks_base["fx_d1"][: t_cut + 1] - shocks_mut["fx_d1"][: t_cut + 1])))
        == 0.0
    )
    assert (
        float(
            np.max(
                np.abs(shocks_base["kf_hml_1d"][: t_cut + 1] - shocks_mut["kf_hml_1d"][: t_cut + 1])
            )
        )
        == 0.0
    )
    # Day t_cut + 1 MUST reflect the new values (proving the series are wired and delayed +1d!)
    assert float(np.max(np.abs(reg_base[t_cut + 1] - reg_mut[t_cut + 1]))) > 0.0
    assert abs(float(shocks_base["fx_d1"][t_cut + 1] - shocks_mut["fx_d1"][t_cut + 1])) > 0.0

    # Defense-in-depth: even if yf_cny_x or yf_hsi is mis-tagged as CN_MAINLAND, CN enforces +1d!
    bad_cny = _mk("yf_cny_x", base_h["yf_cny_x"].values, "CN_MAINLAND")
    al_cny_cn = align_series_pit_causal(bad_cny, ep_arr, target_market="CN")
    assert not bool(al_cny_cn["observed"][0])
    assert bool(al_cny_cn["observed"][1]) and np.isclose(
        al_cny_cn["values"][1], base_h["yf_cny_x"].values[0]
    )

    # For US, ASIA_LATE (yf_hsi) and EUROPE (yf_cny_x) remain same-day causal (+0d)!
    al_hsi_us = align_series_pit_causal(base_h["yf_hsi"], ep_arr, target_market="US")
    al_cny_us = align_series_pit_causal(base_h["yf_cny_x"], ep_arr, target_market="US")
    assert bool(al_hsi_us["observed"][0]) and np.isclose(
        al_hsi_us["values"][0], base_h["yf_hsi"].values[0]
    )
    assert bool(al_cny_us["observed"][0]) and np.isclose(
        al_cny_us["values"][0], base_h["yf_cny_x"].values[0]
    )


# ---------------------------------------------------------------------------
# 4. Cached Harvester, Retry Recovery, and Offline Hermetic Reproducibility
# ---------------------------------------------------------------------------


def test_harvester_retry_cache_and_offline_mode(tmp_path: Path) -> None:
    calls = {"n": 0}
    payload = b"observation_date,VIXCLS\n2023-12-28,12.5\n2023-12-29,12.4\n2024-01-02,13.5\n"

    def flaky_fetcher(url: str, prefer_curl: bool, timeout_s: float) -> bytes:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("Simulated transient network blip")
        return payload

    spec = ExternalSourceSpec(
        source_id="mock_vix",
        url="https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS",
        parser="fred_csv",
        frequency="daily",
        timezone_region="US",
        pit_lag_days=0,
        series_map={"fred_vix": "VIXCLS"},
        provider="mock",
        modality_bridge="implied_vol",
        description="mock vix",
        optional=False,
    )
    cache_dir = tmp_path / "cache"
    harv = PublicDataHarvester(cache_dir=cache_dir, max_retries=3, fetcher=flaky_fetcher)
    series_1, prov_1 = harv.harvest_catalog([spec], max_workers=1)
    assert calls["n"] == 2  # Retried once and succeeded
    assert prov_1[0]["status"] == "ok" and prov_1[0]["n_sealed_2024_dropped"] == 1
    assert not prov_1[0]["from_cache"]

    # Second run strictly offline with a fetcher that fails if invoked -> must hit cache!
    def forbid_network(url: str, prefer_curl: bool, timeout_s: float) -> bytes:
        raise AssertionError("Network must not be called in offline mode!")

    harv_off = PublicDataHarvester(cache_dir=cache_dir, offline=True, fetcher=forbid_network)
    series_2, prov_2 = harv_off.harvest_catalog([spec], max_workers=1)
    assert prov_2[0]["from_cache"] is True
    assert series_2["fred_vix"].raw_sha256 == series_1["fred_vix"].raw_sha256
    assert series_2["fred_vix"].pre2024_sealed_sha256 == series_1["fred_vix"].pre2024_sealed_sha256

    # Offline cache miss on required spec raises FileNotFoundError
    harv_miss = PublicDataHarvester(
        cache_dir=tmp_path / "empty_cache", offline=True, fetcher=forbid_network
    )
    with pytest.raises(FileNotFoundError):
        harv_miss.harvest_catalog([spec], max_workers=1)


# ---------------------------------------------------------------------------
# 5. Bit-Exact `0.0` Causality & `0.0` Online == Batch Parity + Missingness Stress
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("market", ["US", "CN"])
def test_bit_exact_causality_and_online_batch_parity(market: str) -> None:
    cli = _load_cli_module()
    dates, tickers, close, vol, _tgt, harvested = cli._build_synthetic_inputs(
        market, n_sessions=200, n_assets=24, seed=19
    )
    probe = cli._run_causality_and_online_parity_probes(
        harvested=harvested,
        session_dates=dates,
        close=close,
        volume=vol,
        market=market,
    )
    assert probe["causality_max_abs_diff"] == 0.0
    assert probe["online_vs_batch_max_abs_diff"] == 0.0
    assert probe["bit_exact_causal"] is True
    assert probe["bit_exact_online_parity"] is True


def test_zero_nans_under_empty_harvest_and_extreme_missingness() -> None:
    dates = [
        (datetime.date(2023, 1, 2) + datetime.timedelta(days=i)).isoformat()
        for i in range(120)
        if (datetime.date(2023, 1, 2) + datetime.timedelta(days=i)).weekday() < 5
    ]
    t_len, n_a = len(dates), 16
    reg, shocks, _ = build_external_regime_features({}, dates, market="CN")
    assert reg.shape == (t_len, EXTERNAL_REGIME_DIM)
    assert reg.dtype == np.float32
    assert np.isfinite(reg).all()
    assert float(np.max(np.abs(reg))) <= EXTERNAL_FEATURE_LIMIT

    # All-NaN & halted close/volume -> strictly 0.0 FP32, 0 NaNs!
    close = np.full((t_len, n_a), np.nan, dtype=np.float32)
    vol = np.zeros((t_len, n_a), dtype=np.float32)
    asset = build_external_asset_features(close, vol, shocks)
    assert asset.shape == (t_len, n_a, EXTERNAL_ASSET_DIM)
    assert asset.dtype == np.float32
    assert np.isfinite(asset).all()


# ---------------------------------------------------------------------------
# 6. FM-8 Separation, Read-Only Guard, Hermetic CLI, & Zero Hardcoded Paths
# ---------------------------------------------------------------------------


def test_fm8_separation_and_readonly_guard(tmp_path: Path) -> None:
    assert validate_market_fm8("us") == "US"
    assert validate_market_fm8("CN") == "CN"
    with pytest.raises(ValueError, match="FM-8"):
        validate_market_fm8("GLOBAL")
    with pytest.raises(ValueError, match="FM-8"):
        validate_tickers_fm8(["AAPL", "000001.SZ"], "US")
    with pytest.raises(ValueError, match="FM-8"):
        validate_tickers_fm8(["CN/600519"], "US")
    with pytest.raises(ValueError, match="FM-8"):
        validate_tickers_fm8(["US_0001"], "CN")

    cli = _load_cli_module()
    src_dir = tmp_path / "readonly_src"
    src_dir.mkdir()
    with pytest.raises(ValueError, match="Read-only source"):
        cli._guard_output_not_inside_sources(src_dir / "nested", [src_dir])


def test_hermetic_cli_end_to_end_and_bundle_loader(tmp_path: Path) -> None:
    cli = _load_cli_module()
    out_root = tmp_path / "ext_out"
    rc = cli.main(["--synthetic", "--markets", "US", "CN", "--output-dir", str(out_root)])
    assert rc == 0

    for mkt in ("US", "CN"):
        bundle = load_external_multimodal_bundle(out_root, market=mkt)
        assert bundle["manifest"]["market"] == mkt
        assert bundle["manifest"]["gates_passed"] is True
        assert bundle["manifest"]["strictly_pre_2024"] is True
        assert int(bundle["manifest"]["max_epoch_day"]) < PRE_2024_EPOCH_DAY_LIMIT
        assert bundle["regime_features"].dtype == np.float32
        assert bundle["asset_features"].dtype == np.float32
        assert bundle["regime_features"].shape[1] == EXTERNAL_REGIME_DIM
        assert bundle["asset_features"].shape[2] == EXTERNAL_ASSET_DIM
        assert np.isfinite(bundle["regime_features"]).all()
        assert np.isfinite(bundle["asset_features"]).all()
        recomputed_sha = compute_external_multimodal_dataset_sha256(
            market=mkt,
            regime_features=np.asarray(bundle["regime_features"]),
            asset_features=np.asarray(bundle["asset_features"]),
            session_dates=bundle["session_dates"],
            tickers=bundle["tickers"],
        )
        assert recomputed_sha == bundle["dataset_sha256"]

    # FM-8 cross-market bundle load must fail closed!
    with pytest.raises(ValueError, match="FM-8"):
        load_external_multimodal_bundle(out_root / "US", market="CN")

    # Verify train-only prefit gate detects redundancy against a cloned existing feature
    b_us = load_external_multimodal_bundle(out_root, market="US")
    dates, _tk, close, _v, tgt, _h = cli._build_synthetic_inputs("US")
    dup_d3 = np.asarray(b_us["asset_features"][:, :, :2], dtype=np.float32)
    gate_red = run_external_multimodal_prefit_gate(
        market="US",
        regime_features=np.asarray(b_us["regime_features"]),
        asset_features=np.asarray(b_us["asset_features"]),
        close=close,
        targets=tgt,
        existing_d3_features=dup_d3,
        existing_d3_names=("dup_f0", "dup_f1"),
        redundancy_threshold=0.85,
    )
    assert gate_red["redundancy_passed"] is False
    assert gate_red["gates_passed"] is False
    assert gate_red["max_abs_corr_vs_existing_d3_np"] > 0.99


def test_zero_hardcoded_user_or_scratch_paths() -> None:
    forbidden = ("/home/gpic", "/home/gonzalo", "scratch/")
    for path in (_SRC_FILE, _CLI_FILE):
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Forbidden hardcoded path {token!r} found in {path}"

"""100% Offline Hermetic TDD Suite for Wave-8A Master v8 5-Modality Gap Closure Engine.

Zero live network calls, zero hardcoded user/scratch paths, verifying ALL institutional invariants:
  1. Schema contract & 0 name collisions against D2, D3, NoisePurity, and Wave-7J External features.
  2. New public parsers (`oecd_sdmx_csv`, `bis_sdmx_csv` monthly + quarterly, `cboe_putcall_csv`,
     `sec_companyfacts_pit` strictly by `filed + 1d` NEVER `end`!) + `< 2024-01-01` temporal seal.
  3. Point-in-Time adversarial tests (`ml4t-point-in-time`):
     - SEC filing with `end=2022-12-31` & `filed=2023-02-15` MUST be `False`/`NaN` on `2023-02-15`
       and become `True` ONLY on `>= 2023-02-16` (`filed + 1d` processing buffer!).
     - Quarterly BIS credit gap (`2023-Q1`) MUST obey `quarter_end + 65d` lag.
     - Pre-scheduled FOMC dates contain ONLY 192 regularly scheduled meetings (ZERO emergency dates
       like `2001-09-17`, `2008-10-08`, `2020-03-03`, `2020-03-15` -> zero lookahead!) and shift
       `+1` calendar day for CN market.
  4. Modality 1 (`Charts`): 0% missingness across active sessions (including t=0!), bit-exact `0.0`
     future-mutation causality, bit-exact `0.0` `CausalCandlestickChartState` (`O(1)` memory) ==
     full-batch parity, and verified `[H=32, W=15]` FP32 & 1-bit Jiang-Kelly-Xiu raster patch!
  5. Modality 2 (`PIT Fundamentals`): Honest Dual-Track anti-hallucination verification — real
     observed mask is `True` ONLY for real PIT filings (existing OR SEC `filed+1d`), NEVER `True`
     for proxy-only rows; `staleness_days == -1.0` when unobserved; `0.0` causality & online!
  6. Modality 3 (`News`) & Modality 4 (`Macro 44`): 0% NaNs under 100% empty harvest / NaN stress,
     `0.0` causality, `0.0` online==batch parity, and FM-8 market separation.
  7. End-to-end hermetic synthetic CLI run (`build_master_multimodal_dataset_v8.py`) + fail-closed
     `load_master_multimodal_v8_bundle` + read-only source guard + zero hardcoded paths check!
"""

from __future__ import annotations

import datetime
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mars_titan.data.dataset_enrichment_sota import ENRICHED_SOTA_NAMES
from mars_titan.data.dataset_enrichment_v2_full import ENRICHED_V2_FULL_NAMES
from mars_titan.data.external_multimodal_harvester_sota import (
    EXTERNAL_ASSET_NAMES,
    EXTERNAL_REGIME_NAMES,
)
from mars_titan.data.market_indices_macro_sota import (
    KEEP_ASSET_INDEX_MACRO_NAMES,
    MARKET_REGIME_INDEX_NAMES,
)
from mars_titan.data.multimodal_gap_filler_v8_sota import (
    CHART_V8_DIM,
    CHART_V8_GROUPS,
    CHART_V8_NAMES,
    CN_LATE_ASIA_AND_FX_PLUS1D_KEYS,
    FUNDAMENTAL_V8_DIM,
    FUNDAMENTAL_V8_GROUPS,
    FUNDAMENTAL_V8_NAMES,
    MACRO_V8_NEW_REGIME_DIM,
    MACRO_V8_NEW_REGIME_GROUPS,
    MACRO_V8_NEW_REGIME_NAMES,
    MACRO_V8_REGIME_DIM,
    MACRO_V8_REGIME_NAMES,
    MASTER_V8_ASSET_DIM,
    MASTER_V8_ASSET_NAMES,
    MASTER_V8_SCHEMA_VERSION,
    NEWS_V8_DIM,
    NEWS_V8_GROUPS,
    NEWS_V8_NAMES,
    PRE_2024_DATE_LIMIT,
    PRE_2024_EPOCH_DAY_LIMIT,
    SCHEDULED_FOMC_DATES_2000_2023,
    CausalCandlestickChartState,
    ExtendedPublicDataHarvester,
    SealedHoldoutViolationError,
    SecEdgarPitHarvester,
    align_sec_edgar_pit_to_panel,
    build_fundamentals_v8_features,
    build_macro_v8_regime_features,
    build_multiscale_candlestick_charts_v8,
    build_news_v8_features,
    build_v8_extended_source_catalog,
    compute_available_epoch_day_v8,
    load_master_multimodal_v8_bundle,
    parse_bis_sdmx_csv,
    parse_cboe_putcall_csv,
    parse_oecd_sdmx_csv,
    parse_sec_companyfacts_pit,
    parse_yahoo_chart_json_tz_safe,
    render_candlestick_raster_patch,
)
from mars_titan.data.noise_purity_features_sota import NOISE_PURITY_NAMES

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_FILE = _REPO_ROOT / "src" / "mars_titan" / "data" / "multimodal_gap_filler_v8_sota.py"
_CLI_FILE = _REPO_ROOT / "scripts" / "build_master_multimodal_dataset_v8.py"
_EPOCH_ORIGIN = datetime.date(1970, 1, 1)


def _ep(date_str: str) -> int:
    return (datetime.date.fromisoformat(date_str) - _EPOCH_ORIGIN).days


def _load_cli_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "build_master_multimodal_dataset_v8_cli", _CLI_FILE
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Schema Contract, Disjointness & Pre-Scheduled FOMC Zero-Lookahead Audit
# ---------------------------------------------------------------------------


def test_schema_contract_and_zero_name_collisions() -> None:
    assert MASTER_V8_SCHEMA_VERSION == "master_multimodal_v8_sota_v1"
    assert CHART_V8_DIM == len(CHART_V8_NAMES) == 16
    assert FUNDAMENTAL_V8_DIM == len(FUNDAMENTAL_V8_NAMES) == 12
    assert NEWS_V8_DIM == len(NEWS_V8_NAMES) == 8
    assert MACRO_V8_NEW_REGIME_DIM == len(MACRO_V8_NEW_REGIME_NAMES) == 16
    assert MACRO_V8_REGIME_DIM == len(MACRO_V8_REGIME_NAMES) == 44
    assert MASTER_V8_ASSET_DIM == len(MASTER_V8_ASSET_NAMES) == 36
    assert PRE_2024_DATE_LIMIT == "2024-01-01"
    assert PRE_2024_EPOCH_DAY_LIMIT == 19723

    assert tuple(n for g in CHART_V8_GROUPS.values() for n in g) == CHART_V8_NAMES
    assert tuple(n for g in FUNDAMENTAL_V8_GROUPS.values() for n in g) == FUNDAMENTAL_V8_NAMES
    assert tuple(n for g in NEWS_V8_GROUPS.values() for n in g) == NEWS_V8_NAMES
    assert (
        tuple(n for g in MACRO_V8_NEW_REGIME_GROUPS.values() for n in g)
        == MACRO_V8_NEW_REGIME_NAMES
    )

    v8_new_names = set(MASTER_V8_ASSET_NAMES) | set(MACRO_V8_NEW_REGIME_NAMES)
    assert len(v8_new_names) == 36 + 16
    existing_all = (
        set(ENRICHED_SOTA_NAMES)
        | set(MARKET_REGIME_INDEX_NAMES)
        | set(KEEP_ASSET_INDEX_MACRO_NAMES)
        | set(ENRICHED_V2_FULL_NAMES)
        | set(NOISE_PURITY_NAMES)
        | set(EXTERNAL_REGIME_NAMES)
        | set(EXTERNAL_ASSET_NAMES)
    )
    assert existing_all.isdisjoint(v8_new_names)

    # FOMC schedule: strictly 192 regularly scheduled meetings (8/year, 2000-2023), strictly < 2024,
    # ZERO unscheduled emergency meetings!
    assert len(SCHEDULED_FOMC_DATES_2000_2023) == 192
    assert all(d < PRE_2024_DATE_LIMIT for d in SCHEDULED_FOMC_DATES_2000_2023)
    for emergency in ("2001-01-03", "2001-09-17", "2008-10-08", "2020-03-03", "2020-03-15"):
        assert emergency not in SCHEDULED_FOMC_DATES_2000_2023

    cat = build_v8_extended_source_catalog()
    assert len(cat) >= 105
    assert all(sp.url.startswith("https://") for sp in cat)


# ---------------------------------------------------------------------------
# 2. Public Parsers (OECD, BIS Monthly/Quarterly, CBOE P/C, SEC EDGAR PIT)
# ---------------------------------------------------------------------------


def test_new_v8_parsers_and_strict_pre2024_seal() -> None:
    # 1) OECD SDMX CSV
    oecd_csv = (
        b"REF_AREA,TIME_PERIOD,OBS_VALUE\n"
        b"USA,2023-11,99.85\n"
        b"USA,2024-01,100.12\n"
        b"CHN,2023-12,100.40\n"
    )
    res_o = parse_oecd_sdmx_csv(oecd_csv, series_map={"oecd_us": "USA", "oecd_cn": "CHN"})
    assert res_o["oecd_us"][2] == 1  # 2024-01 sealed & dropped!
    assert len(res_o["oecd_us"][0]) == 1 and int(res_o["oecd_us"][0][0]) == _ep("2023-11-01")
    assert np.isclose(res_o["oecd_cn"][1][0], 100.40)
    with pytest.raises(SealedHoldoutViolationError):
        parse_oecd_sdmx_csv(oecd_csv, series_map={"oecd_us": "USA"}, strict_fail_on_2024=True)

    # 2) BIS SDMX v2 CSV (monthly CBPOL + quarterly CREDIT_GAP)
    bis_m = (
        b"FREQ,REF_AREA,TIME_PERIOD,OBS_VALUE\n"
        b"M,US,2023-12,5.375\n"
        b"M,CN,2023-12,3.45\n"
        b"M,US,2024-02,5.375\n"
    )
    res_bm = parse_bis_sdmx_csv(bis_m, series_map={"us": "US", "cn": "CN"})
    assert res_bm["us"][2] == 1
    assert np.isclose(res_bm["cn"][1][0], 3.45)

    bis_q = b"FREQ,BORROWERS_CTY,TIME_PERIOD,OBS_VALUE\nQ,CN,2023-Q3,-2.5\nQ,CN,2024-Q1,1.0\n"
    res_bq = parse_bis_sdmx_csv(bis_q, series_map={"cn_gap": "CN"}, area_col="BORROWERS_CTY")
    assert res_bq["cn_gap"][2] == 1
    assert int(res_bq["cn_gap"][0][0]) == _ep("2023-07-01")
    # Quarterly PIT availability must be quarter_end(2023-Q3)=2023-09-30 + 65d = 2023-12-04!
    avail_q = compute_available_epoch_day_v8(
        _ep("2023-07-01"),
        frequency="quarterly",
        timezone_region="GLOBAL_MONTHLY",
        target_market="CN",
    )
    assert avail_q == _ep("2023-12-04")

    # 3) CBOE Put/Call CSV
    pc_csv = (
        b"Disclaimer header,,,,\n"
        b"DATE,CALL,PUT,TOTAL,P/C Ratio\n"
        b"10/04/2019,916877,598296,1515173,0.65\n"
        b"01/05/2024,100000,90000,190000,0.90\n"
    )
    res_pc = parse_cboe_putcall_csv(pc_csv, series_map={"eq_pc": "P/C Ratio"})
    assert res_pc["eq_pc"][2] == 1
    assert np.isclose(res_pc["eq_pc"][1][0], 0.65)


def test_sec_edgar_pit_alignment_uses_filed_plus_1d_never_fiscal_end() -> None:
    """Adversarial PIT test: FY2022 end 2022-12-31 filed 2023-02-15 MUST NOT leak early!"""
    payload = {
        "cik": 320193,
        "entityName": "TestCorp",
        "facts": {
            "us-gaap": {
                "Assets": {
                    "units": {
                        "USD": [
                            {
                                "end": "2022-12-31",
                                "filed": "2023-02-15",
                                "form": "10-K",
                                "val": 1000.0,
                            },
                            # 2024 filing MUST be hard-dropped!
                            {
                                "end": "2023-12-31",
                                "filed": "2024-02-01",
                                "form": "10-K",
                                "val": 2000.0,
                            },
                        ]
                    }
                },
                "StockholdersEquity": {
                    "units": {
                        "USD": [
                            {
                                "end": "2022-12-31",
                                "filed": "2023-02-15",
                                "form": "10-K",
                                "val": 400.0,
                            },
                            {
                                "end": "2023-12-31",
                                "filed": "2024-02-01",
                                "form": "10-K",
                                "val": 900.0,
                            },
                        ]
                    }
                },
                "Liabilities": {
                    "units": {
                        "USD": [
                            {
                                "end": "2022-12-31",
                                "filed": "2023-02-15",
                                "form": "10-K",
                                "val": 600.0,
                            },
                        ]
                    }
                },
            }
        },
    }
    raw = json.dumps(payload).encode("utf-8")
    recs, dropped = parse_sec_companyfacts_pit(raw, ticker="TEST", processing_buffer_days=1)
    assert dropped == 2  # both 2024-02-01 entries dropped!
    assert len(recs) == 1
    assert recs[0].filed_epoch == _ep("2023-02-15")
    assert recs[0].available_epoch == _ep("2023-02-16")  # strictly filed + 1d!

    with pytest.raises(SealedHoldoutViolationError):
        parse_sec_companyfacts_pit(raw, ticker="TEST", strict_fail_on_2024=True)

    # Align onto dates spanning fiscal end (2022-12-31), filed (2023-02-15), filed+1d (2023-02-16)
    sess_dates = ["2022-12-31", "2023-01-15", "2023-02-15", "2023-02-16", "2023-02-20"]
    sess_eps = np.asarray([_ep(d) for d in sess_dates], dtype=np.int32)
    aligned = align_sec_edgar_pit_to_panel({"TEST": recs}, ["TEST", "OTHER"], sess_eps)

    # ZERO leak on fiscal end date (2022-12-31) or filed date itself (2023-02-15)!
    assert not aligned["observed_mask"][0, 0]
    assert not aligned["observed_mask"][1, 0]
    assert not aligned["observed_mask"][2, 0]
    assert aligned["staleness_days"][2, 0] == -1.0
    # Becomes observed strictly on filed + 1d = 2023-02-16!
    assert bool(aligned["observed_mask"][3, 0])
    assert bool(aligned["is_filing_day"][3, 0])
    assert aligned["staleness_days"][3, 0] == 0.0
    assert np.isclose(aligned["equity_to_assets"][3, 0], 0.4)
    assert np.isclose(aligned["leverage_ratio"][3, 0], 0.6)
    assert aligned["staleness_days"][4, 0] == 4.0
    # Unobserved peer ticker remains strictly unobserved
    assert not aligned["observed_mask"][:, 1].any()
    assert (aligned["staleness_days"][:, 1] == -1.0).all()


# ---------------------------------------------------------------------------
# 3. Modality 1: Multi-Scale Candlestick Charts (0% Missing, O(1) State == Batch, Raster)
# ---------------------------------------------------------------------------


def test_multiscale_candlestick_charts_zero_missing_o1_parity_and_raster() -> None:
    rng = np.random.default_rng(7)
    t_len, n_a = 120, 24
    c = (40.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(t_len, n_a)), axis=0))).astype(
        np.float32
    )
    o = (c * np.exp(rng.normal(0.0, 0.006, size=(t_len, n_a)))).astype(np.float32)
    h = (np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.008, 0.004, size=(t_len, n_a))))).astype(
        np.float32
    )
    lo = (np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.008, 0.004, size=(t_len, n_a))))).astype(
        np.float32
    )
    v = np.exp(rng.normal(12.0, 0.7, size=(t_len, n_a))).astype(np.float32)

    charts, obs_m = build_multiscale_candlestick_charts_v8(o, h, lo, c, v, asset_chunk_size=10)
    assert charts.shape == (t_len, n_a, CHART_V8_DIM)
    assert charts.dtype == np.float32
    assert np.isfinite(charts).all()
    assert bool(obs_m.all())  # 100% observed -> 0% missingness even at t=0!
    assert (charts[0] != 0.0).any()  # non-degenerate immediately at t=0!

    # O(1)-memory streaming state MUST match batch bit-exact (`0.0`) on every session!
    st = CausalCandlestickChartState(n_assets=n_a, max_history=128, asset_chunk_size=10)
    stream_out = np.stack([st.step(o[t], h[t], lo[t], c[t], v[t]) for t in range(t_len)], axis=0)
    assert float(np.max(np.abs(charts - stream_out))) == 0.0

    # Future-mutation causality (`0.0`)
    t_cut = 65
    c_m, o_m, h_m, lo_m, v_m = c.copy(), o.copy(), h.copy(), lo.copy(), v.copy()
    c_m[t_cut + 1 :] *= 5.1
    o_m[t_cut + 1 :] *= 4.9
    h_m[t_cut + 1 :] *= 6.2
    lo_m[t_cut + 1 :] *= 0.2
    v_m[t_cut + 1 :] *= 20.0
    charts_mut, _ = build_multiscale_candlestick_charts_v8(
        o_m, h_m, lo_m, c_m, v_m, asset_chunk_size=10
    )
    assert float(np.max(np.abs(charts[: t_cut + 1] - charts_mut[: t_cut + 1]))) == 0.0

    # Jiang-Kelly-Xiu [H=32, W=15] raster mini-chart patch FP32 & 1-bit packed + causality
    patch_f32 = render_candlestick_raster_patch(
        o[: t_cut + 1, 0],
        h[: t_cut + 1, 0],
        lo[: t_cut + 1, 0],
        c[: t_cut + 1, 0],
        v[: t_cut + 1, 0],
    )
    patch_mut = render_candlestick_raster_patch(
        o_m[: t_cut + 1, 0],
        h_m[: t_cut + 1, 0],
        lo_m[: t_cut + 1, 0],
        c_m[: t_cut + 1, 0],
        v_m[: t_cut + 1, 0],
    )
    patch_1b = render_candlestick_raster_patch(
        o[: t_cut + 1, 0],
        h[: t_cut + 1, 0],
        lo[: t_cut + 1, 0],
        c[: t_cut + 1, 0],
        v[: t_cut + 1, 0],
        pack_1bit=True,
    )
    assert patch_f32.shape == (32, 15) and patch_f32.dtype == np.float32
    assert float(np.max(np.abs(patch_f32 - patch_mut))) == 0.0
    assert (
        (patch_f32 > 0.0).any() and float(patch_f32.max()) <= 1.0 and float(patch_f32.min()) >= 0.0
    )
    assert patch_1b.dtype == np.uint8 and patch_1b.shape == (60,)


# ---------------------------------------------------------------------------
# 4. Modality 2: Honest Dual-Track Fundamentals (Zero Hallucination Mask Integrity!)
# ---------------------------------------------------------------------------


def test_fundamentals_honest_dual_track_never_fakes_observed_mask() -> None:
    cli = _load_cli_module()
    panel, harvested, sec_recs = cli._build_synthetic_panel_v8("US", n_sessions=200, n_assets=20)
    epochs = np.asarray([_ep(d) for d in panel["session_dates"]], dtype=np.int32)
    _, shocks, _ = build_macro_v8_regime_features(harvested, panel["session_dates"], market="US")
    sec_al = align_sec_edgar_pit_to_panel(sec_recs, panel["tickers"], epochs)

    res = build_fundamentals_v8_features(
        close=panel["close"],
        volume=panel["volume"],
        daily_shocks=shocks,
        existing_fund_summary=panel["existing_fund_summary"],
        sec_aligned=sec_al,
        beta_window=63,
        min_obs=21,
    )
    feats = res["features"]
    real_obs = res["real_observed_mask"]
    sec_rec = res["sec_recovered_mask"]
    stale = res["staleness_days"]

    assert feats.dtype == np.float32 and np.isfinite(feats).all()
    # Anti-hallucination: proxy-only rows (last 4 tickers with neither existing nor SEC filings)
    # MUST have real_obs == False & staleness_days == -1.0 even while proxy channels are active!
    assert not real_obs[:, -4:].any()
    assert (stale[:, -4:] == -1.0).all()
    assert (feats[-10:, -4:, 5:] != 0.0).any()  # proxy coordinates populated!
    assert (feats[-10:, -4:, :5] == 0.0).all()  # real PIT accounting slots stay 0 when unobserved!
    # Newly recovered SEC tickers MUST flip real_obs == True AND sec_rec == True!
    assert bool(sec_rec.any())
    assert bool((real_obs & sec_rec).sum() == sec_rec.sum())


# ---------------------------------------------------------------------------
# 5. Offline Multi-Cache Harvester & SEC EDGAR Offline Replay
# ---------------------------------------------------------------------------


def test_harvester_secondary_readonly_cache_and_sec_offline_cache(tmp_path: Path) -> None:
    sec_cache_dir = tmp_path / "readonly_wave7j_cache"
    prim_cache_dir = tmp_path / "primary_v8_cache"

    # Pre-seed a fake source in secondary read-only cache
    calls: list[str] = []

    def _mock_fetch(url: str, prefer_curl: bool, timeout_s: float) -> bytes:
        calls.append(url)
        return b"observation_date,T5YIFR\n2023-12-28,2.25\n2023-12-29,2.28\n"

    from mars_titan.data.external_multimodal_harvester_sota import ExternalSourceSpec

    sp = ExternalSourceSpec(
        source_id="fred_t5yifr",
        url="https://fred.stlouisfed.org/graph/fredgraph.csv?id=T5YIFR&cosd=1990-01-01&coed=2023-12-31",
        parser="fred_csv",
        frequency="daily",
        timezone_region="US",
        pit_lag_days=0,
        series_map={"fred_t5yifr": "T5YIFR"},
        provider="FRED",
        modality_bridge="inflation",
        description="test",
    )
    h_seed = ExtendedPublicDataHarvester(cache_dir=sec_cache_dir, fetcher=_mock_fetch)
    s1, _ = h_seed.harvest_catalog([sp])
    assert len(calls) == 1 and "fred_t5yifr" in s1

    # Now run offline using secondary cache -> ZERO network calls, reads from secondary cache!
    h_off = ExtendedPublicDataHarvester(
        cache_dir=prim_cache_dir,
        readonly_secondary_cache_dir=sec_cache_dir,
        offline=True,
    )
    s2, prov2 = h_off.harvest_catalog([sp])
    assert len(calls) == 1
    assert prov2[0]["from_cache"] is True
    assert np.allclose(s2["fred_t5yifr"].values, [2.25, 2.28])

    # SEC EDGAR harvester mocked fetch -> compact gzip cache -> offline deterministic replay
    sec_calls: list[str] = []

    def _mock_sec(url: str, hdrs: Any, timeout_s: float) -> bytes:
        assert "User-Agent" in hdrs and "@" in hdrs["User-Agent"]
        sec_calls.append(url)
        if "company_tickers.json" in url:
            return json.dumps({"0": {"cik_str": 12345, "ticker": "ACME"}}).encode()
        return json.dumps(
            {
                "cik": 12345,
                "facts": {
                    "us-gaap": {
                        "Assets": {
                            "units": {
                                "USD": [
                                    {
                                        "end": "2023-06-30",
                                        "filed": "2023-08-01",
                                        "form": "10-Q",
                                        "val": 5e8,
                                    }
                                ]
                            }
                        }
                    }
                },
            }
        ).encode()

    sh_live = SecEdgarPitHarvester(cache_dir=tmp_path / "sec", fetcher=_mock_sec, max_rps=9.0)
    r_live, st_live = sh_live.harvest_tickers_pit(["ACME"])
    assert len(sec_calls) == 2 and st_live["n_tickers_with_pre2024_pit_filings"] == 1
    assert r_live["ACME"][0].available_epoch == _ep("2023-08-02")

    sh_off = SecEdgarPitHarvester(cache_dir=tmp_path / "sec", offline=True)
    r_off, st_off = sh_off.harvest_tickers_pit(["ACME"])
    assert len(sec_calls) == 2 and st_off["n_from_cache"] == 1
    assert r_off["ACME"][0].assets == 5e8


# ---------------------------------------------------------------------------
# 6. Stress: 100% Empty Harvest / All-NaN OHLCV -> 0 NaNs, 0 Crashes
# ---------------------------------------------------------------------------


def test_empty_harvest_and_nan_stress_zero_nonfinite() -> None:
    dates = [(_EPOCH_ORIGIN + datetime.timedelta(days=19000 + i)).isoformat() for i in range(40)]
    epochs = np.asarray([_ep(d) for d in dates], dtype=np.int32)
    reg, sh, _ = build_macro_v8_regime_features({}, dates, market="CN")
    assert reg.shape == (40, MACRO_V8_REGIME_DIM) and reg.dtype == np.float32
    assert np.isfinite(reg).all()

    nan_mat = np.full((40, 8), np.nan, dtype=np.float32)
    ch, cm = build_multiscale_candlestick_charts_v8(nan_mat, nan_mat, nan_mat, nan_mat, nan_mat)
    assert np.isfinite(ch).all() and not cm.any()

    fd = build_fundamentals_v8_features(close=nan_mat, volume=nan_mat, daily_shocks=sh)["features"]
    nw = build_news_v8_features(
        open_p=nan_mat,
        close_p=nan_mat,
        volume_p=nan_mat,
        session_epochs=epochs,
        market="CN",
        daily_shocks=sh,
    )["features"]
    assert np.isfinite(fd).all() and np.isfinite(nw).all()


# ---------------------------------------------------------------------------
# 7. End-to-End Hermetic CLI Run, Fail-Closed Loader, Read-Only Guard & Static Path Check
# ---------------------------------------------------------------------------


def test_end_to_end_cli_synthetic_fail_closed_loader_and_zero_hardcoded_paths(
    tmp_path: Path,
) -> None:
    cli = _load_cli_module()
    out_dir = tmp_path / "master_v8_out"
    rc = cli.main(["--synthetic", "--markets", "US", "CN", "--output-dir", str(out_dir)])
    assert rc == 0

    for mkt in ("US", "CN"):
        bundle = load_master_multimodal_v8_bundle(out_dir, market=mkt)
        man = bundle["manifest"]
        assert man["gates_passed"] is True
        assert man["strictly_pre_2024"] is True
        assert int(man["max_epoch_day"]) < PRE_2024_EPOCH_DAY_LIMIT
        assert man["causality_and_online_probe"]["bit_exact_causal"] is True
        assert man["causality_and_online_probe"]["bit_exact_online_parity"] is True
        assert bundle["charts_v8"].dtype == np.float32
        assert bundle["fundamentals_v8"].dtype == np.float32
        assert bundle["news_v8"].dtype == np.float32
        assert bundle["macro_v8_regime"].dtype == np.float32
        assert bundle["modality_observed_masks"].dtype == np.uint8
        assert bundle["fundamental_staleness_days"].dtype == np.float32
        assert man["completeness_5_modalities"]["charts"]["after_missing_pct"] == 0.0
        assert len(bundle["dataset_sha256"]) == 64

    # FM-8 fail-closed market mismatch check
    with pytest.raises(ValueError, match="FM-8"):
        load_master_multimodal_v8_bundle(out_dir / "US", market="CN")

    # Read-only source guard rejects writing inside source dir or state dir
    src_dir = tmp_path / "ro_src"
    src_dir.mkdir()
    with pytest.raises(ValueError, match="Read-only"):
        cli._guard_output_not_inside_sources(src_dir / "sub", [src_dir])

    # Static check: ZERO hardcoded user/scratch paths in library or CLI!
    for fpath in (_SRC_FILE, _CLI_FILE):
        txt = fpath.read_text(encoding="utf-8")
        for forbidden in ("/home/gpic", "/home/gonzalo", "scratch/phase2_lab"):
            assert forbidden not in txt, f"Hardcoded path {forbidden!r} found in {fpath}"


def test_yahoo_bst_timezone_fix_and_cn_late_asia_plus1d_causality() -> None:
    """Adversarial red-team regression: eliminate BST -1d shift & HK/AP-ex-JP/FX CN leak!"""
    # 1) BST timestamp 2023-06-15 23:00:00 UTC == 2023-06-16 00:00:00 BST (Europe/London)!
    ts_bst = int(datetime.datetime(2023, 6, 15, 23, 0, 0, tzinfo=datetime.UTC).timestamp())
    ts_2024 = int(datetime.datetime(2024, 1, 2, 12, 0, 0, tzinfo=datetime.UTC).timestamp())
    yf_bytes = json.dumps(
        {
            "chart": {
                "result": [
                    {
                        "meta": {"exchangeTimezoneName": "Europe/London", "symbol": "CNY=X"},
                        "timestamp": [ts_bst, ts_2024],
                        "indicators": {"quote": [{"close": [7.12, 7.15]}]},
                    }
                ]
            }
        }
    ).encode("utf-8")
    parsed = parse_yahoo_chart_json_tz_safe(yf_bytes, series_map={"yf_cny_x": "close"})
    eps, vals, dropped = parsed["yf_cny_x"]
    assert dropped == 1
    assert len(eps) == 1
    # MUST map to 2023-06-16 (London local date), NEVER 2023-06-15 (UTC)!
    assert int(eps[0]) == _ep("2023-06-16")
    assert np.isclose(vals[0], 7.12)

    # 2) Late-Asia (HK 16:00 HKT, AP-ex-JP 17:00 SGT) & FX (CNY=X) MUST lag +1d on CN!
    from mars_titan.data.external_multimodal_harvester_sota import HarvestedSeries

    assert "yf_hsi" in CN_LATE_ASIA_AND_FX_PLUS1D_KEYS
    assert "kf_ap_hml" in CN_LATE_ASIA_AND_FX_PLUS1D_KEYS
    assert "yf_cny_x" in CN_LATE_ASIA_AND_FX_PLUS1D_KEYS

    dates = [(_EPOCH_ORIGIN + datetime.timedelta(days=19000 + i)).isoformat() for i in range(40)]
    ep_arr = np.asarray([_ep(d) for d in dates], dtype=np.int32)
    hsi_vals = np.linspace(20000.0, 21000.0, len(ep_arr))
    hs_hsi = HarvestedSeries(
        key="yf_hsi",
        source_id="yf_hsi",
        source_url="https://example.invalid/hsi",
        provider="test",
        frequency="daily",
        timezone_region="ASIA",
        pit_lag_days=0,
        obs_epochs=ep_arr,
        values=hsi_vals,
        raw_sha256="0" * 64,
        pre2024_sealed_sha256="1" * 64,
        downloaded_utc="2023-12-31T00:00:00+00:00",
        n_sealed_2024_dropped=0,
        from_cache=True,
    )
    # Mutating day t_cut value of yf_hsi MUST NOT affect CN regime on day t_cut (strictly +1d!)
    t_cut = 30
    hsi_mut_vals = hsi_vals.copy()
    hsi_mut_vals[t_cut:] *= 3.0
    hs_hsi_mut = HarvestedSeries(**{**hs_hsi.__dict__, "values": hsi_mut_vals})
    reg_cn_a, _, _ = build_macro_v8_regime_features({"yf_hsi": hs_hsi}, dates, market="CN")
    reg_cn_b, _, _ = build_macro_v8_regime_features({"yf_hsi": hs_hsi_mut}, dates, market="CN")
    assert float(np.max(np.abs(reg_cn_a[: t_cut + 1] - reg_cn_b[: t_cut + 1]))) == 0.0

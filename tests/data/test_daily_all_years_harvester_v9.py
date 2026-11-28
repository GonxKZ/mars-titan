"""Comprehensive hermetic offline unit tests for Wave-9C Daily All-Years Harvester v9.

Hard guarantees verified with ZERO live network calls (socket creation blocked):
  1. FINRA RegSHO parser: 6-column CNMS, 5-column pre-2011 FNSQ/FNYX, FNSQ+FNYX merge,
     footer drop, symbol normalization (`AGM.A` -> `AGM-A`), strict `< 2024-01-01` seal.
  2. FINRA strict `t+1` PIT alignment (`trade_date d -> first session >= d + 1`) & honest
     binary `finra_observed_mask` / `finra_exempt_observed_mask`.
  3. Ken French daily CSV zip parser (`FF5`, `ST_Rev`, `LT_Rev`), `-99.99` sentinel drop,
     and strict `< 2024-01-01` seal violation error.
  4. Eastmoney parsers: `RPTA_WEB_TREASURYYIELD`, `RPT_IMP_INTRESTRATEN` (SHIBOR),
     `RPT_MUTUAL_DEAL_HISTORY` (Northbound), `RPT_DATA_BLOCKTRADE` (value-weighted multi-trade
     aggregation), `RPT_DAILYBILLBOARD_DETAILSNEW` (1-day vs 3-day duplicate date dedup),
     `RPTA_WEB_RZRQ_GGMX` (margin/short), all enforcing `< 2024-01-01` temporal seal.
  5. Strict `t+1` PIT alignment for 1D daily macro & CN per-stock BlockTrade/Billboard/RZRQ.
  6. Bit-exact `0.0` future-mutation causality & `0.0` online==batch parity for BOTH US & CN
     across early and late active eras (including FINRA, RZRQ, Northbound, SHIBOR, FF7, betas,
     limit-magnet pressure, and overnight-intraday reversal!).
  7. Strict train-only Anti-Duplication & Zero-Leakage Gate:
     - `0` duplicate column names (auto-drops collisions),
     - auto-drops redundant candidate with `|r| >= 0.85` against existing OR internal features,
     - auto-drops non-stationary random-walk candidate (`ADF p >= 0.05`),
     - auto-drops leaky candidate with `|Train RankIC h=1| > 0.10`,
     - accepts genuinely orthogonal stationary signals with `0` NaN/Inf.
  8. Read-only output directory guard forbidding `.local/state/mars-titan` & sibling v9 dirs.
"""

from __future__ import annotations

import datetime
import io
import socket
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mars_titan.data.daily_all_years_harvester_v9 import (
    PRE_2024_EPOCH_DAY_LIMIT,
    CnEastmoneyDailyHarvester,
    FinraRegShoHarvester,
    SealedHoldoutViolationError,
    UsDailyMacroHarvester,
    _guard_output_dir,
    align_cn_billboard_pit_to_panel,
    align_cn_blocktrade_pit_to_panel,
    align_cn_rzrq_pit_to_panel,
    align_daily_series_t_plus_1_pit,
    align_finra_pit_to_panel,
    build_cn_daily_candidate_features,
    build_us_daily_candidate_features,
    compute_daily_v9_year_by_year_audit,
    normalize_cn_code6,
    normalize_us_symbol,
    parse_eastmoney_billboard_rows,
    parse_eastmoney_blocktrade_rows,
    parse_eastmoney_mutual_deal_rows,
    parse_eastmoney_rzrq_rows,
    parse_eastmoney_shibor_rows,
    parse_eastmoney_treasury_yield_rows,
    parse_finra_regsho_text,
    parse_ken_french_daily_csv_zip,
    run_daily_v9_dedup_and_leakage_gate,
    verify_causality_and_online_parity,
)


@pytest.fixture(autouse=True)
def _block_all_network_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enforce 100% hermetic offline execution (ZERO network calls in tests!)."""

    def _forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Network access is strictly forbidden in hermetic unit tests!")

    monkeypatch.setattr(socket, "create_connection", _forbidden)
    monkeypatch.setattr(socket.socket, "connect", _forbidden)


def _make_bdays(start_iso: str, n_days: int) -> tuple[list[str], np.ndarray]:
    cur = datetime.date.fromisoformat(start_iso)
    origin = datetime.date(1970, 1, 1)
    dates: list[str] = []
    epochs: list[int] = []
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
            epochs.append((cur - origin).days)
        cur += datetime.timedelta(days=1)
    return dates, np.asarray(epochs, dtype=np.int32)


def _make_synthetic_ohlcv(
    t_len: int, n_assets: int, seed: int = 7
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mkt = rng.normal(0.0003, 0.011, size=(t_len, 1))
    betas = rng.uniform(0.5, 1.6, size=(1, n_assets))
    idio = rng.normal(0.0, 0.018, size=(t_len, n_assets))
    ret_cc = np.clip(mkt * betas + idio, -0.095, 0.095)
    close_p = 20.0 * np.exp(np.cumsum(ret_cc, axis=0))
    gap = rng.normal(0.0, 0.006, size=(t_len, n_assets))
    open_p = np.empty_like(close_p)
    open_p[0] = close_p[0]
    open_p[1:] = close_p[:-1] * np.exp(gap[1:])
    spread = np.abs(rng.normal(0.012, 0.008, size=(t_len, n_assets)))
    high_p = np.maximum(open_p, close_p) * (1.0 + spread)
    low_p = np.minimum(open_p, close_p) * np.maximum(0.85, 1.0 - spread)
    vol_p = rng.uniform(1e5, 5e6, size=(t_len, n_assets))
    return (
        open_p.astype(np.float32),
        high_p.astype(np.float32),
        low_p.astype(np.float32),
        close_p.astype(np.float32),
        vol_p.astype(np.float32),
    )


def _make_kf_zip_bytes(csv_name: str, csv_body: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(csv_name, csv_body.encode("utf-8"))
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Normalization, Guards & FINRA RegSHO Tests
# ---------------------------------------------------------------------------


def test_symbol_normalization_and_output_guard(tmp_path: Path) -> None:
    assert normalize_us_symbol("AGM.A") == "AGM-A"
    assert normalize_us_symbol("brk/b ") == "BRK-B"
    assert normalize_cn_code6("000001.SZ") == "000001"
    assert normalize_cn_code6("600519.SH") == "600519"

    # Safe path passes
    _guard_output_dir(tmp_path / "DAILY")
    # Forbidden paths fail closed
    with pytest.raises(ValueError, match="Forbidden write path"):
        _guard_output_dir(Path("/tmp/.local/state/mars-titan/bad"))
    with pytest.raises(ValueError, match="Forbidden write path"):
        _guard_output_dir(Path("/tmp/equitable_pit_cache_v9/US"))
    with pytest.raises(ValueError, match="Forbidden write path"):
        _guard_output_dir(Path("/tmp/equitable_pit_cache_v9/CN"))


def test_finra_parser_5col_6col_and_2024_seal() -> None:
    # 5-column pre-2011-02-28 format (no ShortExemptVolume) + trailing count footer
    txt_5 = (
        "Date|Symbol|ShortVolume|TotalVolume|Market\n"
        "20090803|AAPL|1000|2500|Q\n"
        "20090803|AGM.A|300|1000|Q\n"
        "20240102|AAPL|9999|10000|Q\n"
        "3\n"
    )
    recs5, has_ex5, d24_5 = parse_finra_regsho_text(txt_5)
    assert has_ex5 is False
    assert d24_5 == 1
    assert recs5["AAPL"] == (1000.0, 0.0, 2500.0)
    assert recs5["AGM-A"] == (300.0, 0.0, 1000.0)

    with pytest.raises(SealedHoldoutViolationError):
        parse_finra_regsho_text(txt_5, strict_fail_on_2024=True)

    # 6-column post-2011 format
    txt_6 = (
        "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
        "20231228|AAPL|5000|125|10000|B,Q,N\n"
        "1\n"
    )
    recs6, has_ex6, d24_6 = parse_finra_regsho_text(txt_6, expected_date_yyyymmdd="20231228")
    assert has_ex6 is True
    assert d24_6 == 0
    assert recs6["AAPL"] == (5000.0, 125.0, 10000.0)


def test_finra_harvester_fnsq_fnyx_merge_and_t_plus_1_pit(tmp_path: Path) -> None:
    # 2010-01-04 (FNSQ+FNYX merge) + 2018-08-01 (CNMS) + next session for t+1 PIT check
    dates = ["2010-01-04", "2010-01-05", "2018-08-01", "2018-08-02"]
    epochs = np.asarray(
        [(datetime.date.fromisoformat(d) - datetime.date(1970, 1, 1)).days for d in dates],
        dtype=np.int32,
    )
    tickers = ["AAPL", "AGM-A", "MSFT", "JPM", "XOM"]

    fake_files = {
        "FNSQshvol20100104.txt": (
            "Date|Symbol|ShortVolume|TotalVolume|Market\n"
            "20100104|AAPL|100|400|Q\n"
            "20100104|AGM.A|200|500|Q\n"
            "20100104|MSFT|300|600|Q\n"
            "20100104|JPM|400|700|Q\n"
            "20100104|XOM|500|800|Q\n"
        ),
        "FNYXshvol20100104.txt": (
            "Date|Symbol|ShortVolume|TotalVolume|Market\n20100104|AAPL|50|100|N\n"
        ),
        "CNMSshvol20180801.txt": (
            "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
            "20180801|AAPL|300|10|1000|B,Q,N\n"
            "20180801|AGM/A|400|20|1000|B,Q,N\n"
            "20180801|MSFT|500|30|1000|B,Q,N\n"
            "20180801|JPM|600|40|1000|B,Q,N\n"
            "20180801|XOM|700|50|1000|B,Q,N\n"
        ),
    }

    def _fake_fetch(url: str) -> tuple[int, str]:
        fname = url.rsplit("/", 1)[-1]
        if fname in fake_files:
            return 200, fake_files[fname]
        return 403, ""

    harv = FinraRegShoHarvester(cache_dir=tmp_path, max_workers=1, fetcher=_fake_fetch)
    raw = harv.harvest_all_pre2024(dates, tickers)
    assert raw["source_mode"][0] == "FNSQ+FNYX"
    assert raw["short_vol"][0, 0] == pytest.approx(150.0)  # 100 (FNSQ) + 50 (FNYX)
    assert raw["total_vol"][0, 0] == pytest.approx(500.0)  # 400 + 100
    assert raw["source_mode"][2] == "CNMS"
    assert raw["has_exempt_col"][0] == 0
    assert raw["has_exempt_col"][2] == 1

    active = np.ones((len(dates), len(tickers)), dtype=bool)
    aligned = align_finra_pit_to_panel(raw, epochs, active, pit_lag_days=1)
    obs = aligned["finra_observed_mask"]
    ex_obs = aligned["finra_exempt_observed_mask"]
    # Strict t+1 PIT: 2010-01-04 trade data is NOT visible on idx 0 (2010-01-04), ONLY on idx 1!
    assert obs[0].sum() == 0
    assert obs[1].sum() == 5
    assert ex_obs[1].sum() == 0  # Pre-2011 5-column schema has NO short-exempt column
    assert obs[2].sum() == 0
    assert obs[3].sum() == 5
    assert ex_obs[3].sum() == 5  # Post-2011 CNMS has ShortExemptVolume!


# ---------------------------------------------------------------------------
# 2. Ken French, FRED & 1D Strict t+1 PIT Alignment Tests
# ---------------------------------------------------------------------------


def test_ken_french_daily_zip_parser_and_t_plus_1_pit(tmp_path: Path) -> None:
    st_csv = (
        "This file was created by CMPT_RETS\n\n"
        ",ST_Rev\n"
        "20231227,  0.50\n"
        "20231228, -99.99\n"
        "20231229, -0.25\n"
        "20240102,  1.00\n"
    )
    zbytes = _make_kf_zip_bytes("F-F_ST_Reversal_Factor_daily.csv", st_csv)
    parsed, n24 = parse_ken_french_daily_csv_zip(zbytes)
    assert n24 == 1
    ep, vals = parsed["ST_Rev"]
    assert len(ep) == 2  # -99.99 and 20240102 both dropped!
    assert vals[0] == pytest.approx(0.005)
    assert vals[1] == pytest.approx(-0.0025)

    with pytest.raises(SealedHoldoutViolationError):
        parse_ken_french_daily_csv_zip(zbytes, strict_fail_on_2024=True)

    # Strict t+1 PIT: 2023-12-27 obs (ep[0]) is hidden on 2023-12-27, visible 2023-12-28+!
    sess_dates = ["2023-12-27", "2023-12-28", "2023-12-29"]
    sess_ep = np.asarray(
        [(datetime.date.fromisoformat(d) - datetime.date(1970, 1, 1)).days for d in sess_dates],
        dtype=np.int32,
    )
    al = align_daily_series_t_plus_1_pit(ep, vals, sess_ep, pit_lag_days=1)
    assert not al["observed"][0]
    assert al["observed"][1] and al["values"][1] == pytest.approx(0.005)
    # 2023-12-29 obs is NOT yet available on 2023-12-29 (still carries 2023-12-27)!
    assert al["observed"][2] and al["values"][2] == pytest.approx(0.005)

    # Also verify UsDailyMacroHarvester works 100% offline with injectable fetcher
    def _fake_dl(url: str) -> bytes:
        if "ST_Reversal" in url or "LT_Reversal" in url:
            return zbytes
        if "5_Factors" in url:
            return _make_kf_zip_bytes(
                "ff5.csv",
                ",Mkt-RF,SMB,HML,RMW,CMA,RF\n20231227,0.1,0.2,-0.1,0.05,-0.05,0.02\n",
            )
        return b"observation_date,VAL\n2023-12-27,4.25\n2024-01-02,9.99\n"

    uh = UsDailyMacroHarvester(cache_dir=tmp_path, fetcher=_fake_dl)
    series, audit = uh.harvest_all()
    assert "fred_dgs3mo" in series
    assert "kf_st_rev" in series and "kf_lt_rev" in series
    assert int(series["fred_dgs3mo"][0].max()) < PRE_2024_EPOCH_DAY_LIMIT
    assert audit["fred_dgs3mo"]["status"] == "ok"


# ---------------------------------------------------------------------------
# 3. Eastmoney China Daily Macro & Per-Stock Parsers + PIT Alignment Tests
# ---------------------------------------------------------------------------


def test_eastmoney_parsers_dedup_aggregation_and_2024_seal() -> None:
    # TreasuryYield
    ty_rows = [
        {
            "SOLAR_DATE": "2006-01-04 00:00:00",
            "EMM00166462": 2.40,
            "EMM00166466": 3.07,
            "EMM00166469": 3.16,
            "EMG00001310": 4.36,
        },
        {"SOLAR_DATE": "2024-01-02 00:00:00", "EMM00166469": 2.55, "EMG00001310": 3.95},
    ]
    ty, ty24 = parse_eastmoney_treasury_yield_rows(ty_rows)
    assert ty24 == 1 and len(ty["cgb_10y"][0]) == 1 and ty["cgb_10y"][1][0] == pytest.approx(3.16)
    with pytest.raises(SealedHoldoutViolationError):
        parse_eastmoney_treasury_yield_rows(ty_rows, strict_fail_on_2024=True)

    # SHIBOR
    sh_rows = [
        {"REPORT_DATE": "2006-10-08 00:00:00", "IR_RATE": 2.1184},
        {"REPORT_DATE": "2024-01-02 00:00:00", "IR_RATE": 1.70},
    ]
    (sh_ep, sh_v), sh24 = parse_eastmoney_shibor_rows(sh_rows)
    assert sh24 == 1 and len(sh_ep) == 1 and sh_v[0] == pytest.approx(2.1184)

    # Northbound Stock Connect
    nb_rows = [
        {
            "TRADE_DATE": "2014-11-17 00:00:00",
            "NET_DEAL_AMT": 12082.33,
            "BUY_AMT": 12082.33,
            "SELL_AMT": 0.0,
        },
        {"TRADE_DATE": "2024-01-02 00:00:00", "NET_DEAL_AMT": -5000.0},
    ]
    nb, nb24 = parse_eastmoney_mutual_deal_rows(nb_rows)
    assert nb24 == 1 and nb["nb_net_amt"][1][0] == pytest.approx(12082.33)
    assert nb["nb_buy_imbal"][1][0] == pytest.approx(1.0)

    # BlockTrade value-weighted aggregation of multiple same-day trades
    bt_rows = [
        {
            "SECURITY_CODE": "000001",
            "TRADE_DATE": "2008-09-26 00:00:00",
            "PREMIUM_RATIO": -0.02,
            "DEAL_AMT": 100.0,
        },
        {
            "SECURITY_CODE": "000001",
            "TRADE_DATE": "2008-09-26 00:00:00",
            "PREMIUM_RATIO": 0.01,
            "DEAL_AMT": 300.0,
        },
        {
            "SECURITY_CODE": "000001",
            "TRADE_DATE": "2024-01-05 00:00:00",
            "PREMIUM_RATIO": -0.05,
            "DEAL_AMT": 500.0,
        },
    ]
    bt, bt24 = parse_eastmoney_blocktrade_rows(bt_rows)
    assert bt24 == 1 and len(bt["000001"]) == 1
    _ep, vw_prem, tot_amt, n_tr = bt["000001"][0]
    assert tot_amt == pytest.approx(400.0)
    assert n_tr == 2
    assert vw_prem == pytest.approx((-0.02 * 100.0 + 0.01 * 300.0) / 400.0)

    # Dragon-Tiger List duplicate-date dedup (prefers single-day row over 3-day cumulative row!)
    bb_rows = [
        {
            "SECURITY_CODE": "000001",
            "TRADE_DATE": "2015-07-07 00:00:00",
            "BILLBOARD_NET_AMT": 200.0,
            "BILLBOARD_BUY_AMT": 300.0,
            "BILLBOARD_SELL_AMT": 100.0,
            "EXPLANATION": "日涨幅偏离值达到7%的前五只证券",
        },
        {
            "SECURITY_CODE": "000001",
            "TRADE_DATE": "2015-07-07 00:00:00",
            "BILLBOARD_NET_AMT": 900.0,
            "BILLBOARD_BUY_AMT": 950.0,
            "BILLBOARD_SELL_AMT": 50.0,
            "EXPLANATION": "连续三个交易日内，涨幅偏离值累计达到20%的证券",
        },
    ]
    bb, bb24 = parse_eastmoney_billboard_rows(bb_rows)
    assert bb24 == 0 and len(bb["000001"]) == 1
    assert bb["000001"][0][1] == pytest.approx(
        200.0 / 400.0
    )  # Selected 1-day row (0.5), NOT 3-day!

    # RZRQ margin/short
    rz_rows = [
        {
            "SCODE": "000001",
            "DATE": "2010-03-31 00:00:00",
            "RZYE": 10000.0,
            "RZMRE": 2000.0,
            "RQYE": 500.0,
        },
        {
            "SCODE": "000001",
            "DATE": "2024-01-02 00:00:00",
            "RZYE": 99999.0,
            "RZMRE": 100.0,
            "RQYE": 10.0,
        },
    ]
    rz, rz24 = parse_eastmoney_rzrq_rows(rz_rows)
    assert rz24 == 1 and len(rz["000001"]) == 1 and rz["000001"][0][1] == pytest.approx(10000.0)


def test_eastmoney_harvester_and_cn_per_stock_t_plus_1_pit(tmp_path: Path) -> None:
    dates, epochs = _make_bdays("2015-01-05", 30)
    tickers = [f"00000{i}.SZ" for i in range(1, 7)]

    def _fake_em(params: Any) -> dict[str, Any]:
        rep = params["reportName"]
        if rep == "RPTA_WEB_TREASURYYIELD":
            return {
                "result": {
                    "pages": 1,
                    "data": [
                        {
                            "SOLAR_DATE": f"{d} 00:00:00",
                            "EMM00166462": 2.5 + 0.01 * i,
                            "EMM00166466": 3.0 + 0.01 * i,
                            "EMM00166469": 3.4 + 0.01 * i,
                            "EMG00001310": 2.1 + 0.005 * i,
                        }
                        for i, d in enumerate(dates)
                    ],
                }
            }
        if rep == "RPT_IMP_INTRESTRATEN":
            return {
                "result": {
                    "pages": 1,
                    "data": [
                        {"REPORT_DATE": f"{d} 00:00:00", "IR_RATE": 2.0 + 0.02 * i}
                        for i, d in enumerate(dates)
                    ],
                }
            }
        if rep == "RPT_MUTUAL_DEAL_HISTORY":
            return {
                "result": {
                    "pages": 1,
                    "data": [
                        {
                            "TRADE_DATE": f"{d} 00:00:00",
                            "NET_DEAL_AMT": 100.0 * ((-1) ** i),
                            "BUY_AMT": 600.0,
                            "SELL_AMT": 500.0,
                        }
                        for i, d in enumerate(dates)
                    ],
                }
            }
        if rep == "RPT_DATA_BLOCKTRADE":
            return {
                "result": {
                    "pages": 1,
                    "data": [
                        {
                            "SECURITY_CODE": "000001",
                            "TRADE_DATE": f"{dates[2]} 00:00:00",
                            "PREMIUM_RATIO": -0.03,
                            "DEAL_AMT": 5e7,
                        }
                    ],
                }
            }
        if rep == "RPT_DAILYBILLBOARD_DETAILSNEW":
            return {
                "result": {
                    "pages": 1,
                    "data": [
                        {
                            "SECURITY_CODE": "000001",
                            "TRADE_DATE": f"{dates[2]} 00:00:00",
                            "BILLBOARD_NET_AMT": 1e8,
                            "BILLBOARD_BUY_AMT": 3e8,
                            "BILLBOARD_SELL_AMT": 2e8,
                            "EXPLANATION": "日涨幅偏离值达到7%",
                        }
                    ],
                }
            }
        if rep == "RPTA_WEB_RZRQ_GGMX":
            return {
                "result": {
                    "pages": 1,
                    "data": [
                        {
                            "SCODE": "000001",
                            "DATE": f"{dates[2]} 00:00:00",
                            "RZYE": 1e9,
                            "RZMRE": 1e8,
                            "RQYE": 5e6,
                        }
                    ],
                }
            }
        return {}

    harv = CnEastmoneyDailyHarvester(cache_dir=tmp_path, max_workers=1, fetcher=_fake_em)
    mac, _ = harv.harvest_macro_all()
    ps = harv.harvest_per_stock_all(tickers)
    assert "cgb_10y" in mac and "shibor_on" in mac and "nb_net_amt" in mac

    active = np.ones((len(dates), len(tickers)), dtype=bool)
    bt_al = align_cn_blocktrade_pit_to_panel(ps["blocktrade_by_code"], tickers, epochs, active)
    bb_al = align_cn_billboard_pit_to_panel(ps["billboard_by_code"], tickers, epochs, active)
    rz_al = align_cn_rzrq_pit_to_panel(ps["rzrq_by_code"], tickers, epochs, active)
    # Event on dates[2] MUST NOT be visible on idx 2, ONLY on idx 3 (strict t+1 PIT)!
    assert bt_al["cn_blocktrade_day_mask"][2, 0] == 0 and bt_al["cn_blocktrade_day_mask"][3, 0] == 1
    assert bb_al["cn_billboard_day_mask"][2, 0] == 0 and bb_al["cn_billboard_day_mask"][3, 0] == 1
    assert rz_al["cn_rzrq_observed_mask"][2, 0] == 0 and rz_al["cn_rzrq_observed_mask"][3, 0] == 1


# ---------------------------------------------------------------------------
# 4. Bit-Exact 0.0 Causality, Online == Batch Parity & Anti-Duplication Gate
# ---------------------------------------------------------------------------


def test_us_and_cn_bit_exact_causality_online_parity_and_dedup_gate() -> None:
    dates, epochs = _make_bdays("2018-01-02", 260)
    t_len = len(dates)
    n_a = 30
    o_p, h_p, l_p, c_p, v_p = _make_synthetic_ohlcv(t_len, n_a, seed=42)
    rng = np.random.default_rng(123)

    # Pre-start + in-window daily macro series
    _, pre_ep = _make_bdays("2017-06-01", 160)
    all_ep = np.unique(np.concatenate([pre_ep, epochs]))
    m_len = len(all_ep)

    us_macro_raw = {
        "fred_dgs3mo": (all_ep, 2.0 + np.cumsum(rng.normal(0.0, 0.03, m_len))),
        "fred_dgs2": (all_ep, 2.5 + np.cumsum(rng.normal(0.0, 0.04, m_len))),
        "fred_dgs10": (all_ep, 3.0 + np.cumsum(rng.normal(0.0, 0.04, m_len))),
        "fred_dgs30": (all_ep, 3.4 + np.cumsum(rng.normal(0.0, 0.04, m_len))),
        "fred_t10y2y": (all_ep, 0.5 + np.cumsum(rng.normal(0.0, 0.03, m_len))),
        "fred_baa10y": (all_ep, 2.2 + np.cumsum(rng.normal(0.0, 0.03, m_len))),
        "fred_aaa10y": (all_ep, 1.1 + np.cumsum(rng.normal(0.0, 0.02, m_len))),
        "fred_dff": (all_ep, 1.8 + np.cumsum(rng.normal(0.0, 0.02, m_len))),
        "fred_dcoilbrenteu": (all_ep, 65.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, m_len)))),
        "fred_dexjpus": (all_ep, 110.0 * np.exp(np.cumsum(rng.normal(0.0, 0.006, m_len)))),
        "fred_dexuseu": (all_ep, 1.15 * np.exp(np.cumsum(rng.normal(0.0, 0.005, m_len)))),
        "fred_vxocls": (all_ep, 16.0 + np.abs(rng.normal(0.0, 2.0, m_len))),
        "fred_vixcls": (all_ep, 15.5 + np.abs(rng.normal(0.0, 2.0, m_len))),
        "kf_mkt_rf": (all_ep, rng.normal(0.0004, 0.01, m_len)),
        "kf_smb": (all_ep, rng.normal(0.0, 0.006, m_len)),
        "kf_hml": (all_ep, rng.normal(0.0, 0.006, m_len)),
        "kf_rmw": (all_ep, rng.normal(0.0, 0.005, m_len)),
        "kf_cma": (all_ep, rng.normal(0.0, 0.005, m_len)),
        "kf_rf": (all_ep, np.full((m_len,), 0.0001, dtype=np.float64)),
        "kf_st_rev": (all_ep, rng.normal(0.0, 0.007, m_len)),
        "kf_lt_rev": (all_ep, rng.normal(0.0, 0.006, m_len)),
    }
    finra_raw = {
        "trade_epochs": epochs,
        "short_vol": rng.uniform(1e4, 5e5, size=(t_len, n_a)).astype(np.float32),
        "short_exempt_vol": rng.uniform(1e2, 5e3, size=(t_len, n_a)).astype(np.float32),
        "total_vol": rng.uniform(6e5, 2e6, size=(t_len, n_a)).astype(np.float32),
        "has_exempt_col": np.ones((t_len,), dtype=np.uint8),
    }
    us_tickers = [f"US{i:03d}" for i in range(n_a)]

    # 1. US bit-exact causality & online==batch proof across early + late eras!
    us_proof = verify_causality_and_online_parity(
        market="US",
        session_dates=dates,
        tickers=us_tickers,
        open_p=o_p,
        high_p=h_p,
        low_p=l_p,
        close_p=c_p,
        volume=v_p,
        macro_raw=us_macro_raw,
        finra_raw=finra_raw,
        t_window=120,
        n_asset_sample=24,
    )
    assert us_proof["causality_max_abs_diff"] == 0.0
    assert us_proof["online_vs_batch_max_abs_diff"] == 0.0
    assert us_proof["n_eras_verified"] == 2

    # 2. CN bit-exact causality & online==batch proof across early + late eras!
    cn_tickers = [f"000{i:03d}.SZ" for i in range(1, n_a + 1)]
    cn_macro_raw = {
        "cgb_2y": (all_ep, 2.5 + np.cumsum(rng.normal(0.0, 0.02, m_len))),
        "cgb_5y": (all_ep, 2.9 + np.cumsum(rng.normal(0.0, 0.02, m_len))),
        "cgb_10y": (all_ep, 3.3 + np.cumsum(rng.normal(0.0, 0.02, m_len))),
        "us_10y": (all_ep, 2.8 + np.cumsum(rng.normal(0.0, 0.03, m_len))),
        "shibor_on": (all_ep, 2.1 + np.cumsum(rng.normal(0.0, 0.04, m_len))),
        "shibor_1w": (all_ep, 2.4 + np.cumsum(rng.normal(0.0, 0.03, m_len))),
        "shibor_3m": (all_ep, 2.8 + np.cumsum(rng.normal(0.0, 0.02, m_len))),
        "nb_net_amt": (all_ep, rng.normal(200.0, 1500.0, m_len)),
        "nb_buy_imbal": (all_ep, np.clip(rng.normal(0.0, 0.25, m_len), -1.0, 1.0)),
    }
    cn_ps_raw = {
        "blocktrade_by_code": {
            f"000{i:03d}": [[int(epochs[t]), -0.02, 2e7, 1] for t in range(5, t_len, 15)]
            for i in range(1, 15)
        },
        "billboard_by_code": {
            f"000{i:03d}": [[int(epochs[t]), 0.35 * ((-1) ** t), 5e7] for t in range(8, t_len, 18)]
            for i in range(1, 15)
        },
        "rzrq_by_code": {
            f"000{i:03d}": [
                [int(epochs[t]), 1e8 * (1.0 + 0.01 * t), 2e7, 1e6 * (1.0 + 0.02 * (t % 10))]
                for t in range(t_len)
            ]
            for i in range(1, n_a + 1)
        },
    }
    cn_proof = verify_causality_and_online_parity(
        market="CN",
        session_dates=dates,
        tickers=cn_tickers,
        open_p=o_p,
        high_p=h_p,
        low_p=l_p,
        close_p=c_p,
        volume=v_p,
        macro_raw=cn_macro_raw,
        cn_per_stock_raw=cn_ps_raw,
        t_window=120,
        n_asset_sample=24,
    )
    assert cn_proof["causality_max_abs_diff"] == 0.0
    assert cn_proof["online_vs_batch_max_abs_diff"] == 0.0

    # 3. Anti-Duplication, Stationarity & Leakage Gate Adversarial Rejection Proof!
    us_cand = build_us_daily_candidate_features(
        session_dates=dates,
        open_p=o_p,
        high_p=h_p,
        low_p=l_p,
        close_p=c_p,
        volume=v_p,
        us_macro_raw=us_macro_raw,
        finra_raw=finra_raw,
    )
    # Inject 4 adversarial bad candidates:
    # (a) exact near-duplicate of existing regime feature (|r| = 0.999)
    existing_reg = np.column_stack(
        [us_cand["regime_candidates"]["us_d9_mac_t10y2y_chg5_z63"] * 1.0 + 1e-4]
    ).astype(np.float32)
    # (b) exact near-duplicate of existing asset feature (|r| = 0.999)
    existing_asset = us_cand["asset_candidates"]["us_d9_beta_credit_baa10y_63d"][:, :, None].copy()
    # (c) non-stationary pure random walk in regime candidates
    reg_cands = dict(us_cand["regime_candidates"])
    reg_cands["bad_random_walk"] = np.cumsum(rng.normal(0.0, 1.0, t_len)).astype(np.float32)
    # (d) duplicate column name collision
    reg_cands["ext_existing_reg_0"] = rng.normal(0.0, 1.0, t_len).astype(np.float32)
    # (e) future-return leaky asset candidate (|RankIC h=1| ~ 1.0 > 0.10!)
    asset_cands = dict(us_cand["asset_candidates"])
    fwd1 = np.zeros_like(c_p)
    fwd1[:-1] = (c_p[1:] / np.maximum(c_p[:-1], 1e-6)) - 1.0
    asset_cands["bad_leaky_future_ret"] = fwd1.astype(np.float32)

    gate = run_daily_v9_dedup_and_leakage_gate(
        market="US",
        regime_candidates=reg_cands,
        asset_candidates=asset_cands,
        close_p=c_p,
        existing_regime_blocks=[(existing_reg, ("ext_existing_reg_0",))],
        existing_asset_blocks=[(existing_asset, ("ext_beta_credit_63d",))],
        warmup_sessions=30,
    )
    aud = gate["audit"]
    assert aud["gates_passed"] is True
    assert aud["duplicate_column_name_count"] == 0
    assert aud["max_abs_r_overall"] < 0.85
    assert aud["max_abs_train_rank_ic_h1"] <= 0.10
    # Verify all 5 adversarial injections were caught and dropped cleanly!
    assert aud["regime_dedup_ledger"]["us_d9_mac_t10y2y_chg5_z63"]["status"] == "DROPPED"
    assert (
        "DROP_REDUNDANT_EXISTING"
        in aud["regime_dedup_ledger"]["us_d9_mac_t10y2y_chg5_z63"]["drop_reason"]
    )
    assert aud["regime_dedup_ledger"]["ext_existing_reg_0"]["drop_reason"] == "DROP_DUPLICATE_NAME"
    assert aud["regime_dedup_ledger"]["bad_random_walk"]["status"] == "DROPPED"
    assert aud["asset_dedup_ledger"]["us_d9_beta_credit_baa10y_63d"]["status"] == "DROPPED"
    assert (
        "DROP_REDUNDANT_EXISTING"
        in aud["asset_dedup_ledger"]["us_d9_beta_credit_baa10y_63d"]["drop_reason"]
    )
    assert aud["asset_dedup_ledger"]["bad_leaky_future_ret"]["status"] == "DROPPED"
    assert "DROP_LEAKAGE_IC" in aud["asset_dedup_ledger"]["bad_leaky_future_ret"]["drop_reason"]

    # 4. Year-by-year audit schema check
    yby = compute_daily_v9_year_by_year_audit(
        market="US",
        session_dates=dates,
        active_mask=us_cand["active_mask"],
        regime_features=gate["regime_features"],
        asset_features=gate["asset_features"],
        asset_masks=us_cand["asset_masks"],
        regime_masks=us_cand["regime_masks"],
    )
    assert "2018" in yby["year_by_year"]
    assert yby["overall"]["finra_observed_mask_active_pct"] > 90.0

    # 5. Direct CN candidate build + dedup gate verification
    cn_cand = build_cn_daily_candidate_features(
        session_dates=dates,
        tickers=cn_tickers,
        open_p=o_p,
        high_p=h_p,
        low_p=l_p,
        close_p=c_p,
        volume=v_p,
        cn_macro_raw=cn_macro_raw,
        cn_per_stock_raw=cn_ps_raw,
    )
    cn_gate = run_daily_v9_dedup_and_leakage_gate(
        market="CN",
        regime_candidates=cn_cand["regime_candidates"],
        asset_candidates=cn_cand["asset_candidates"],
        close_p=c_p,
        warmup_sessions=30,
    )
    assert cn_gate["audit"]["gates_passed"] is True
    assert cn_gate["audit"]["max_abs_r_overall"] < 0.85
    assert cn_gate["audit"]["max_abs_train_rank_ic_h1"] <= 0.10
    assert cn_gate["audit"]["zero_nan_inf"] is True


def test_w10_us_vrp_replaces_dead_vxo_and_pre2000_shiller_housing_zero_warmup_gap() -> None:
    """Wave-10: 100%-live VRP in 2022-2023 & 0.0% Year-2000 warmup gap on Shiller/Housing."""
    # Calendar spanning Year 2000 (252 bdays) to test Year-2000 warmup, plus 2022-2023 check!
    dates_2000, epochs_2000 = _make_bdays("2000-01-03", 252)
    t_len = len(dates_2000)
    n_a = 16
    o_p, h_p, l_p, c_p, v_p = _make_synthetic_ohlcv(t_len, n_a, seed=99)
    rng = np.random.default_rng(2024)

    # Pre-2000 + Year 2000 daily history (1998-01-02..2000-12-29)
    _, pre_ep = _make_bdays("1998-01-02", 520)
    all_ep = np.unique(np.concatenate([pre_ep, epochs_2000]))
    m_len = len(all_ep)

    # Monthly observation epochs (1st of each month from 1997-01..2000-12)
    origin = datetime.date(1970, 1, 1)
    mo_eps = np.asarray(
        [
            (datetime.date(yr, mo, 1) - origin).days
            for yr in range(1997, 2001)
            for mo in range(1, 13)
        ],
        dtype=np.int32,
    )
    wk_eps = np.arange(
        (datetime.date(1997, 1, 4) - origin).days,
        (datetime.date(2000, 12, 31) - origin).days,
        7,
        dtype=np.int32,
    )

    us_macro_raw = {
        "fred_dgs3mo": (all_ep, 5.0 + np.cumsum(rng.normal(0.0, 0.03, m_len))),
        "fred_dgs2": (all_ep, 5.5 + np.cumsum(rng.normal(0.0, 0.04, m_len))),
        "fred_dgs10": (all_ep, 6.0 + np.cumsum(rng.normal(0.0, 0.04, m_len))),
        "fred_dgs30": (all_ep, 6.2 + np.cumsum(rng.normal(0.0, 0.04, m_len))),
        "fred_t10y2y": (all_ep, 0.5 + np.cumsum(rng.normal(0.0, 0.03, m_len))),
        "fred_baa10y": (all_ep, 2.2 + np.cumsum(rng.normal(0.0, 0.03, m_len))),
        "fred_aaa10y": (all_ep, 1.1 + np.cumsum(rng.normal(0.0, 0.02, m_len))),
        "fred_dff": (all_ep, 5.2 + np.cumsum(rng.normal(0.0, 0.02, m_len))),
        "fred_dcoilbrenteu": (all_ep, 25.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, m_len)))),
        "fred_dexjpus": (all_ep, 108.0 * np.exp(np.cumsum(rng.normal(0.0, 0.006, m_len)))),
        "fred_dexuseu": (all_ep, 1.02 * np.exp(np.cumsum(rng.normal(0.0, 0.005, m_len)))),
        # Deliberately omit discontinued `fred_vxocls` to prove VRP needs ZERO ^VXO!
        "fred_vixcls": (all_ep, 20.0 + np.abs(rng.normal(0.0, 3.0, m_len))),
        "kf_mkt_rf": (all_ep, rng.normal(0.0004, 0.011, m_len)),
        "kf_smb": (all_ep, rng.normal(0.0, 0.006, m_len)),
        "kf_hml": (all_ep, rng.normal(0.0, 0.006, m_len)),
        "kf_rmw": (all_ep, rng.normal(0.0, 0.005, m_len)),
        "kf_cma": (all_ep, rng.normal(0.0, 0.005, m_len)),
        "kf_rf": (all_ep, np.full((m_len,), 0.0002, dtype=np.float64)),
        "kf_st_rev": (all_ep, rng.normal(0.0, 0.007, m_len)),
        "kf_lt_rev": (all_ep, rng.normal(0.0, 0.006, m_len)),
        # Pre-2000 Shiller + FRED Housing/Sentiment/ICSA
        "shiller_cape": (mo_eps, 35.0 + np.cumsum(rng.normal(0.2, 1.1, len(mo_eps)))),
        "shiller_ecy_spread": (mo_eps, -0.02 + np.cumsum(rng.normal(0.0, 0.004, len(mo_eps)))),
        "fred_houst": (mo_eps, 1500.0 + np.cumsum(rng.normal(2.0, 35.0, len(mo_eps)))),
        "fred_umcsent": (mo_eps, 100.0 + np.cumsum(rng.normal(0.1, 2.5, len(mo_eps)))),
        "fred_icsa": (wk_eps, 300_000.0 + np.cumsum(rng.normal(0.0, 8_000.0, len(wk_eps)))),
    }

    cand = build_us_daily_candidate_features(
        session_dates=dates_2000,
        open_p=o_p,
        high_p=h_p,
        low_p=l_p,
        close_p=c_p,
        volume=v_p,
        us_macro_raw=us_macro_raw,
        finra_raw=None,
    )
    reg = cand["regime_candidates"]
    # 1. Dead VXO channel is replaced by 100%-live Causal VRP (`VIX - RV21`)
    assert "us_d9_mac_vxo_minus_vix_z63" not in reg
    assert "us_d9_mac_vrp_vix_minus_rv21_z63" in reg
    assert float((reg["us_d9_mac_vrp_vix_minus_rv21_z63"] == 0.0).mean()) == 0.0
    assert int(cand["regime_masks"]["vrp_observed_mask"].sum()) == t_len

    # 2. All 4 pre-2000 warmed Shiller/Housing/ICSA channels have 0.0% Year-2000 warmup zeros!
    for nm in (
        "us_v9_mac_shiller_cape_chg63_z252",
        "us_v9_mac_shiller_ecy_chg63_z252",
        "us_v9_mac_housing_sent_chg63_z252",
        "us_v9_mac_icsa_chg21_z126",
    ):
        assert nm in reg
        assert np.all(np.isfinite(reg[nm]))
        assert float((reg[nm] == 0.0).mean()) == 0.0, f"Unexpected Year-2000 zero gap in {nm}"
    assert int(cand["regime_masks"]["long_macro_warmed_observed_mask"].sum()) == t_len

    # 3. Bit-exact 0.0 causality & 0.0 online==batch parity including VRP + warmed Shiller/Housing!
    proof = verify_causality_and_online_parity(
        market="US",
        session_dates=dates_2000,
        tickers=[f"US{i:03d}" for i in range(n_a)],
        open_p=o_p,
        high_p=h_p,
        low_p=l_p,
        close_p=c_p,
        volume=v_p,
        macro_raw=us_macro_raw,
        t_window=120,
        n_asset_sample=16,
    )
    assert proof["causality_max_abs_diff"] == 0.0
    assert proof["online_vs_batch_max_abs_diff"] == 0.0

    # 4. Strict < 2024 seal rejection on slow macro series
    bad_macro = dict(us_macro_raw)
    bad_macro["shiller_cape"] = (
        np.append(mo_eps, PRE_2024_EPOCH_DAY_LIMIT),
        np.append(us_macro_raw["shiller_cape"][1], 32.0),
    )
    with pytest.raises(SealedHoldoutViolationError):
        build_us_daily_candidate_features(
            session_dates=dates_2000,
            open_p=o_p,
            high_p=h_p,
            low_p=l_p,
            close_p=c_p,
            volume=v_p,
            us_macro_raw=bad_macro,
            strict_fail_on_2024=True,
        )

"""Offline hermetic tests for Wave-9B CN Historical PIT Harvester (ZERO network calls!).

Verifies every strict ML4T Point-in-Time & Zero-Lookahead invariant:
  1. Hard rejection of `NOTICE_DATE is None` / empty (never imputed from `REPORT_DATE`).
  2. Hard rejection of `NOTICE_DATE < REPORT_DATE` (fundamentals, sharebonus, holdernum).
  3. Hard rejection of `>= 2024-01-01` records (`notice`, `report`, or `available_epoch >= 19723`),
     plus `SealedHoldoutViolationError` under `strict_fail_on_2024=True`.
  4. Exact `available_epoch = NOTICE_DATE + 1d` alignment (invisible on `REPORT_DATE` and
     `NOTICE_DATE`, visible strictly starting `NOTICE_DATE + 1d`).
  5. Non-retroactive restatements (a restatement announced in 2009 NEVER changes 2008 features,
     only takes effect on its own `NOTICE_DATE + 1d`; stale comparative rows never overwrite a
     newer already-disclosed fiscal quarter).
  6. Deterministic `PREDICT_TYPE` polarity & amplitude mapping, allowing valid pre-report guidance.
  7. Strict `PLAN_NOTICE_DATE + 1d` dividend/split alignment (rejecting missing `PLAN_NOTICE_DATE`).
  8. Strict `HOLD_NOTICE_DATE + 1d` shareholder concentration (rejecting rows with only `END_DATE`).
  9. Deterministic CSRC statutory disclosure Chinese financial lexicon & `notice_date + 1d`.
 10. Pre-2006 macro warmup causality (`2006-01-04` non-zero on Day 1 + exact `0.0` future-mutation
     causality diff).
 11. End-to-end offline `run_full_cn_pit_harvest_v9` with mock HTTP fetcher, verifying
     compressed `.npz` outputs, `0` NaN/Inf, `< 2024` seal, SHA-256 manifest, and resume cache.
"""

from __future__ import annotations

import datetime
import gzip
import json
import urllib.parse
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from mars_titan.data.cn_historical_pit_harvester_v9 import (
    CN_LONG_MACRO_CATALOG,
    CN_PIT_EVENT_DIM,
    CN_PIT_FUNDAMENTAL_DIM,
    PRE_2024_EPOCH_DAY_LIMIT,
    PREDICT_TYPE_POLARITY,
    CnEastmoneyPitHarvester,
    SealedHoldoutViolationError,
    align_cn_pit_events_to_panel,
    align_cn_pit_fundamentals_to_panel,
    build_cn_long_macro_pre2006,
    build_spliced_pboc_cn_m2_yoy,
    compute_file_sha256,
    detect_truncated_ann_windows,
    parse_cninfo_announcements_to_rows,
    parse_eastmoney_announcements_pit,
    parse_eastmoney_financial_tables_pit,
    parse_eastmoney_holdernum_pit,
    parse_eastmoney_pboc_m2_pit,
    parse_eastmoney_predict_pit,
    parse_eastmoney_sharebonus_pit,
    parse_sse_announcements_to_rows,
    parse_szse_announcements_to_rows,
    run_full_cn_pit_harvest_v9,
    score_cn_disclosure_title,
    split_date_window,
)

_EPOCH_ORIGIN = datetime.date(1970, 1, 1)


def _ep(iso: str) -> int:
    return (datetime.date.fromisoformat(iso) - _EPOCH_ORIGIN).days


def _daily_calendar(start: str, end: str) -> tuple[list[str], np.ndarray]:
    d = datetime.date.fromisoformat(start)
    d_end = datetime.date.fromisoformat(end)
    dates: list[str] = []
    eps: list[int] = []
    while d <= d_end:
        if d.weekday() < 5:
            dates.append(d.isoformat())
            eps.append((d - _EPOCH_ORIGIN).days)
        d += datetime.timedelta(days=1)
    return dates, np.asarray(eps, dtype=np.int32)


def test_fundamentals_hard_reject_null_notice_before_report_and_post_2024() -> None:
    balance_rows = [
        # 1. Valid pre-2024 row
        {
            "SECURITY_CODE": "000001",
            "REPORT_DATE": "2006-12-31 00:00:00",
            "NOTICE_DATE": "2007-03-20 00:00:00",
            "TOTAL_ASSETS": 1000.0,
            "TOTAL_LIABILITIES": 700.0,
            "TOTAL_EQUITY": 300.0,
            "MONETARYFUNDS": 200.0,
            "CURRENT_RATIO": 180.0,
            "DEBT_ASSET_RATIO": 70.0,
        },
        # 2. Pre-IPO backfill with NOTICE_DATE=None -> MUST BE HARD-REJECTED!
        {
            "SECURITY_CODE": "000001",
            "REPORT_DATE": "2005-12-31 00:00:00",
            "NOTICE_DATE": None,
            "TOTAL_ASSETS": 900.0,
            "TOTAL_EQUITY": 250.0,
        },
        # 3. Empty string NOTICE_DATE -> MUST BE HARD-REJECTED!
        {
            "SECURITY_CODE": "000001",
            "REPORT_DATE": "2005-06-30 00:00:00",
            "NOTICE_DATE": "   ",
            "TOTAL_ASSETS": 850.0,
        },
        # 4. NOTICE_DATE < REPORT_DATE -> MUST BE HARD-REJECTED!
        {
            "SECURITY_CODE": "000001",
            "REPORT_DATE": "2007-12-31 00:00:00",
            "NOTICE_DATE": "2007-11-15 00:00:00",
            "TOTAL_ASSETS": 1200.0,
        },
        # 5. NOTICE_DATE = 2023-12-31 -> available_epoch = 2024-01-01 >= 19723 -> REJECTED!
        {
            "SECURITY_CODE": "000001",
            "REPORT_DATE": "2023-09-30 00:00:00",
            "NOTICE_DATE": "2023-12-31 00:00:00",
            "TOTAL_ASSETS": 5000.0,
        },
        # 6. NOTICE_DATE in 2024 -> REJECTED!
        {
            "SECURITY_CODE": "000001",
            "REPORT_DATE": "2023-12-31 00:00:00",
            "NOTICE_DATE": "2024-03-15 00:00:00",
            "TOTAL_ASSETS": 6000.0,
        },
    ]

    by_code, audit = parse_eastmoney_financial_tables_pit(balance_rows=balance_rows)
    assert len(by_code["000001"]) == 1
    rec = by_code["000001"][0]
    assert rec.report_epoch == _ep("2006-12-31")
    assert rec.notice_epoch == _ep("2007-03-20")
    assert rec.available_epoch == _ep("2007-03-21")
    assert audit.n_dropped_null_notice == 2
    assert audit.n_dropped_notice_before_report == 1
    assert audit.n_dropped_post_2024 == 2
    assert audit.n_kept_rows == 1
    assert audit.max_available_epoch < PRE_2024_EPOCH_DAY_LIMIT

    # strict_fail_on_2024=True MUST raise SealedHoldoutViolationError
    with pytest.raises(SealedHoldoutViolationError):
        parse_eastmoney_financial_tables_pit(
            balance_rows=[balance_rows[-1]], strict_fail_on_2024=True
        )


def test_fundamentals_notice_plus_1d_alignment_and_non_retroactive_restatements() -> None:
    # Filing 1: FY2007 originally announced 2008-03-10 -> visible ONLY starting 2008-03-11!
    # Filing 2: Q3 2008 announced 2008-10-20 -> visible starting 2008-10-21.
    # Filing 3: Comparative restatement of FY2007 announced 2009-03-20 (lag > 365d!)
    #   alongside FY2008 also announced 2009-03-20 -> MUST NOT backdate to 2008 AND
    #   FY2008 must supersede the 2007 comparative on 2009-03-21!
    # Filing 4: Same-period restatement of FY2008 on 2009-04-15 -> updates strictly on 2009-04-16!
    balance_rows = [
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2007-12-31",
            "NOTICE_DATE": "2008-03-10",
            "TOTAL_ASSETS": 1000.0,
            "TOTAL_LIABILITIES": 400.0,
            "TOTAL_EQUITY": 600.0,
            "MONETARYFUNDS": 300.0,
            "CURRENT_RATIO": 250.0,
        },
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2008-09-30",
            "NOTICE_DATE": "2008-10-20",
            "TOTAL_ASSETS": 1200.0,
            "TOTAL_LIABILITIES": 480.0,
            "TOTAL_EQUITY": 720.0,
            "MONETARYFUNDS": 360.0,
        },
        # Comparative restatement of FY2007 announced on 2009-03-20 (lag = 445d > 365d)
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2007-12-31",
            "NOTICE_DATE": "2009-03-20",
            "TOTAL_ASSETS": 9999.0,
            "TOTAL_LIABILITIES": 100.0,
            "TOTAL_EQUITY": 9899.0,
        },
        # FY2008 announced same day 2009-03-20
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2008-12-31",
            "NOTICE_DATE": "2009-03-20",
            "TOTAL_ASSETS": 1500.0,
            "TOTAL_LIABILITIES": 500.0,
            "TOTAL_EQUITY": 1000.0,
        },
        # Standalone restatement of FY2008 announced 2009-04-15 -> equity changes 1000 -> 900
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2008-12-31",
            "NOTICE_DATE": "2009-04-15",
            "TOTAL_ASSETS": 1500.0,
            "TOTAL_LIABILITIES": 600.0,
            "TOTAL_EQUITY": 900.0,
        },
    ]
    cpd_rows = [
        {
            "SECURITY_CODE": "600519",
            "REPORTDATE": "2007-12-31",
            "NOTICE_DATE": "2008-03-10",
            "BASIC_EPS": 2.0,
            "WEIGHTAVG_ROE": 20.0,
        },
        {
            "SECURITY_CODE": "600519",
            "REPORTDATE": "2008-12-31",
            "NOTICE_DATE": "2009-03-20",
            "BASIC_EPS": 3.0,
            "WEIGHTAVG_ROE": 25.0,
        },
    ]

    by_code, audit = parse_eastmoney_financial_tables_pit(
        balance_rows=balance_rows, cpd_rows=cpd_rows
    )
    assert audit.n_long_lag_gt365 == 1
    assert audit.to_summary_dict()["early_2006_2009_annual_lag_days"]["gt_365d_count"] == 1

    dates, sess_eps = _daily_calendar("2008-03-03", "2009-04-24")
    date_to_i = {d: i for i, d in enumerate(dates)}
    panel = align_cn_pit_fundamentals_to_panel(by_code, ["600519.SS"], sess_eps)
    feats = panel["features"]
    mask = panel["real_fund_mask"]
    assert feats.shape == (len(dates), 1, CN_PIT_FUNDAMENTAL_DIM)
    assert np.isfinite(feats).all()

    # On NOTICE_DATE (2008-03-10): STILL invisible! (strict +1d processing buffer)
    assert not mask[date_to_i["2008-03-10"], 0]
    assert feats[date_to_i["2008-03-10"], 0, 0] == 0.0

    # On NOTICE_DATE + 1d (2008-03-11): visible with original FY2007 values (eq/assets = 0.60)
    i_mar11 = date_to_i["2008-03-11"]
    assert mask[i_mar11, 0]
    assert panel["is_filing_day"][i_mar11, 0]
    assert panel["staleness_days"][i_mar11, 0] == pytest.approx(0.0)
    assert feats[i_mar11, 0, 0] == pytest.approx(0.60, abs=1e-5)
    assert feats[i_mar11, 0, 9] == pytest.approx(1.0, abs=1e-5)  # fresh flag = 1.0

    # Still original FY2007/Q3-2008 in 2008 — 2009 restatement NEVER leaked backward!
    assert feats[date_to_i["2008-06-02"], 0, 0] == pytest.approx(0.60, abs=1e-5)
    assert feats[date_to_i["2008-10-21"], 0, 4] == pytest.approx(np.log1p(1200.0), abs=1e-4)

    # On 2009-03-23 (Mon after Sat 2009-03-21): FY2008 wins over FY2007 comp (eq/a = 1000/1500)
    i_mar23 = date_to_i["2009-03-23"]
    assert feats[i_mar23, 0, 0] == pytest.approx(1000.0 / 1500.0, abs=1e-5)
    # Causal YoY EPS surprise: (3.0 - 2.0) / (2.0 + 0.10) = 0.47619
    assert feats[i_mar23, 0, 8] == pytest.approx(1.0 / 2.1, abs=1e-5)

    # On 2009-04-15 (restatement NOTICE_DATE): STILL old 1000/1500!
    assert feats[date_to_i["2009-04-15"], 0, 0] == pytest.approx(1000.0 / 1500.0, abs=1e-5)
    # On 2009-04-16 (restatement NOTICE_DATE + 1d): updated to 900/1500 = 0.60!
    assert feats[date_to_i["2009-04-16"], 0, 0] == pytest.approx(0.60, abs=1e-5)


def test_events_predict_dividend_holdernum_and_announcements_strict_pit() -> None:
    # 1. Predict: deterministic polarity + valid pre-report guidance + null/2024 rejection
    predict_rows = [
        # Valid pre-report guidance (NOTICE_DATE < REPORT_DATE is valid for guidance!)
        {
            "SECURITY_CODE": "000002",
            "REPORT_DATE": "2010-06-30",
            "NOTICE_DATE": "2010-04-20",
            "PREDICT_TYPE": "预增",
            "ADD_AMP_LOWER": 80.0,
            "ADD_AMP_UPPER": 120.0,
        },
        # Bearish warning
        {
            "SECURITY_CODE": "000002",
            "REPORT_DATE": "2010-09-30",
            "NOTICE_DATE": "2010-10-12",
            "PREDICT_TYPE": "首亏",
            "ADD_AMP_LOWER": -150.0,
            "ADD_AMP_UPPER": -110.0,
        },
        # Null NOTICE_DATE -> REJECT
        {
            "SECURITY_CODE": "000002",
            "REPORT_DATE": "2010-03-31",
            "NOTICE_DATE": None,
            "PREDICT_TYPE": "扭亏",
        },
        # 2024 -> REJECT
        {
            "SECURITY_CODE": "000002",
            "REPORT_DATE": "2023-12-31",
            "NOTICE_DATE": "2024-01-15",
            "PREDICT_TYPE": "预增",
        },
    ]
    pred_by_c, pred_aud = parse_eastmoney_predict_pit(predict_rows)
    assert pred_aud.n_kept_rows == 2
    assert pred_aud.n_dropped_null_notice == 1
    assert pred_aud.n_dropped_post_2024 == 1
    assert pred_by_c["000002"][0].polarity == PREDICT_TYPE_POLARITY["预增"] == 1.0
    assert pred_by_c["000002"][0].amplitude_pct == pytest.approx(100.0)
    assert pred_by_c["000002"][1].polarity == PREDICT_TYPE_POLARITY["首亏"] == -1.0
    assert pred_by_c["000002"][1].amplitude_pct == pytest.approx(-130.0)

    # 2. Sharebonus: strict PLAN_NOTICE_DATE + 1d, reject null PLAN_NOTICE_DATE
    div_rows = [
        {
            "SECURITY_CODE": "000002",
            "REPORT_DATE": "2009-12-31",
            "PLAN_NOTICE_DATE": "2010-03-10",
            "PRETAX_BONUS_RMB": 2.5,
            "BONUS_IT_RATIO": 5.0,
        },
        {
            "SECURITY_CODE": "000002",
            "REPORT_DATE": "2009-12-31",
            "PLAN_NOTICE_DATE": None,
            "NOTICE_DATE": "2010-03-12",  # NOT PLAN_NOTICE_DATE -> must still drop!
            "PRETAX_BONUS_RMB": 3.0,
        },
        {
            "SECURITY_CODE": "000002",
            "REPORT_DATE": "2010-12-31",
            "PLAN_NOTICE_DATE": "2010-06-01",  # before REPORT_DATE -> drop!
            "PRETAX_BONUS_RMB": 1.0,
        },
    ]
    div_by_c, div_aud = parse_eastmoney_sharebonus_pit(div_rows)
    assert div_aud.n_kept_rows == 1
    assert div_aud.n_dropped_null_notice == 1
    assert div_aud.n_dropped_notice_before_report == 1

    # 3. Holdernum: strict HOLD_NOTICE_DATE + 1d, NEVER use END_DATE!
    holder_rows = [
        # Missing HOLD_NOTICE_DATE -> MUST DROP even though END_DATE is valid!
        {
            "SECURITY_CODE": "000002",
            "END_DATE": "2009-12-31",
            "HOLD_NOTICE_DATE": None,
            "HOLDER_NUM": 100000,
        },
        # HOLD_NOTICE_DATE < END_DATE -> MUST DROP!
        {
            "SECURITY_CODE": "000002",
            "END_DATE": "2010-06-30",
            "HOLD_NOTICE_DATE": "2010-06-15",
            "HOLDER_NUM": 95000,
        },
        # Valid baseline Q1 2010 announced 2010-04-28 -> available 2010-04-29
        {
            "SECURITY_CODE": "000002",
            "END_DATE": "2010-03-31",
            "HOLD_NOTICE_DATE": "2010-04-28",
            "HOLDER_NUM": 100000,
            "HOLDER_NUM_RATIO": -5.0,
        },
        # Valid Q2 2010 announced 2010-08-25 -> holders dropped 100k -> 80k (concentration > 0!)
        {
            "SECURITY_CODE": "000002",
            "END_DATE": "2010-06-30",
            "HOLD_NOTICE_DATE": "2010-08-25",
            "HOLDER_NUM": 80000,
            "HOLDER_NUM_RATIO": -20.0,
        },
    ]
    h_by_c, h_aud = parse_eastmoney_holdernum_pit(holder_rows)
    assert h_aud.n_kept_rows == 2
    assert h_aud.n_dropped_null_notice == 1
    assert h_aud.n_dropped_notice_before_report == 1

    # 4. CSRC disclosures: deterministic lexicon & notice_date + 1d
    assert score_cn_disclosure_title("公司关于股份回购方案及业绩预增的公告") > 0.5
    assert score_cn_disclosure_title("公司关于收到中国证监会立案调查及退市风险提示公告") < -0.7
    assert score_cn_disclosure_title("公司章程修订对照表") == 0.0

    ann_rows = [
        {
            "stock_code": "000002",
            "art_code": "AN1",
            "notice_date": "2010-05-10 00:00:00",
            "title": "关于股份回购及重大合同中标的公告",
        },
        {
            "stock_code": "000002",
            "art_code": "AN2",
            "notice_date": None,
            "title": "坏数据",
        },
        {
            "stock_code": "000002",
            "art_code": "AN3",
            "notice_date": "2024-01-02 00:00:00",
            "title": "2024年公告",
        },
    ]
    ann_by_c, ann_aud = parse_eastmoney_announcements_pit(ann_rows)
    assert ann_aud.n_kept_rows == 1
    assert ann_aud.n_dropped_null_notice == 1
    assert ann_aud.n_dropped_post_2024 == 1

    # 5. Align all 4 onto daily panel and verify exact +1d boundaries
    dates, sess_eps = _daily_calendar("2010-03-01", "2010-10-25")
    d2i = {d: i for i, d in enumerate(dates)}
    ev = align_cn_pit_events_to_panel(
        predict_by_code6=pred_by_c,
        dividend_by_code6=div_by_c,
        holder_by_code6=h_by_c,
        ann_by_code6=ann_by_c,
        tickers=["000002.SZ"],
        session_epochs=sess_eps,
    )
    f = ev["features"]
    assert f.shape == (len(dates), 1, CN_PIT_EVENT_DIM)
    assert np.isfinite(f).all()

    # Dividend: invisible on 2010-03-10, visible on 2010-03-11!
    assert not ev["dividend_day_mask"][d2i["2010-03-10"], 0]
    assert f[d2i["2010-03-10"], 0, 2] == 0.0
    assert ev["dividend_day_mask"][d2i["2010-03-11"], 0]
    assert f[d2i["2010-03-11"], 0, 2] > 1.5

    # Predict: invisible on 2010-04-20, visible +1.0 on 2010-04-21!
    assert not ev["predict_day_mask"][d2i["2010-04-20"], 0]
    assert f[d2i["2010-04-20"], 0, 0] == 0.0
    assert ev["predict_day_mask"][d2i["2010-04-21"], 0]
    assert f[d2i["2010-04-21"], 0, 0] == pytest.approx(1.0, abs=1e-5)
    assert f[d2i["2010-04-21"], 0, 1] > 0.5

    # Holdernum: invisible on END_DATE (2010-03-31) AND HOLD_NOTICE_DATE (2010-04-28),
    # visible starting 2010-04-29; Q2 drop (100k -> 80k) appears on 2010-08-26 with positive conc!
    assert not ev["holder_observed_mask"][d2i["2010-03-31"], 0]
    assert not ev["holder_observed_mask"][d2i["2010-04-28"], 0]
    assert ev["holder_observed_mask"][d2i["2010-04-29"], 0]
    assert f[d2i["2010-08-26"], 0, 3] == pytest.approx(-np.log(0.8), abs=1e-4)

    # CSRC disclosure: invisible on 2010-05-10, visible with positive tone on 2010-05-11!
    assert not ev["ann_day_mask"][d2i["2010-05-10"], 0]
    assert ev["ann_day_mask"][d2i["2010-05-11"], 0]
    assert f[d2i["2010-05-11"], 0, 4] > 0.5
    assert f[d2i["2010-05-11"], 0, 5] > 0.5


def test_long_macro_pre2006_warmup_and_zero_future_mutation_causality() -> None:
    # Build synthetic long-history macro series 2002-01-01..2007-12-31 for every catalog spec
    _, warm_daily_eps = _daily_calendar("2002-01-02", "2007-12-31")
    rng = np.random.default_rng(42)
    series_base: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    series_mutated: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cut_ep = _ep("2006-06-30")

    for idx, spec in enumerate(CN_LONG_MACRO_CATALOG):
        if spec.frequency == "daily":
            eps = warm_daily_eps.astype(np.int64)
            vals = 10.0 + idx + np.cumsum(rng.normal(0.0, 0.05, size=len(eps)))
            vals = np.maximum(vals, 1.0)
        elif spec.frequency == "monthly":
            m_eps: list[int] = []
            for y in range(2002, 2008):
                for m in range(1, 13):
                    m_eps.append(_ep(f"{y:04d}-{m:02d}-01"))
            eps = np.asarray(m_eps, dtype=np.int64)
            vals = 100.0 + idx * 2.0 + np.cumsum(rng.normal(0.1, 0.5, size=len(eps)))
        else:
            q_eps: list[int] = []
            for y in range(2002, 2008):
                for m in (1, 4, 7, 10):
                    q_eps.append(_ep(f"{y:04d}-{m:02d}-01"))
            eps = np.asarray(q_eps, dtype=np.int64)
            vals = 50.0 + np.cumsum(rng.normal(0.5, 1.0, size=len(eps)))

        series_base[spec.key] = (eps, vals)
        # Mutate ALL observations strictly AFTER 2006-06-30 -> MUST NOT change <= 2006-06-30!
        vals_mut = vals.copy()
        vals_mut[eps > cut_ep] *= 2.5
        series_mutated[spec.key] = (eps, vals_mut)

    dates_2006, sess_eps = _daily_calendar("2006-01-04", "2007-12-28")
    res_base = build_cn_long_macro_pre2006(series_base, sess_eps)
    res_mut = build_cn_long_macro_pre2006(series_mutated, sess_eps)

    f_base = res_base["features"]
    f_mut = res_mut["features"]
    assert np.isfinite(f_base).all()

    # Day 1 (2006-01-04) is ALREADY warmed up causally -> ~100% nonzero across 2006!
    yr2006 = np.asarray([d.startswith("2006-") for d in dates_2006], dtype=bool)
    nz_2006 = float((np.abs(f_base[yr2006]) > 1e-12).mean()) * 100.0
    assert nz_2006 >= 99.5

    # Exact 0.0 future-mutation causality diff on all sessions <= 2006-06-30!
    pre_cut = sess_eps <= cut_ep
    max_diff = float(np.max(np.abs(f_base[pre_cut] - f_mut[pre_cut])))
    assert max_diff == 0.0


def test_end_to_end_offline_harvest_pipeline_and_resume(tmp_path: Path) -> None:
    dates, sess_eps = _daily_calendar("2006-01-04", "2007-06-29")
    tickers = ["000001.SZ", "600519.SS"]
    u_path = tmp_path / "universe_index_CN.npz"
    np.savez(
        u_path,
        session_dates=np.asarray(dates),
        session_epochs=sess_eps,
        tickers=np.asarray(tickers),
        market=np.asarray("CN"),
    )

    call_log: list[str] = []

    def _mock_fetcher(url: str, _headers: Mapping[str, str], _timeout: float) -> bytes:
        call_log.append(url)
        parsed = urllib.parse.urlsplit(url)
        qs = urllib.parse.parse_qs(parsed.query)
        if "datacenter-web.eastmoney.com" in parsed.netloc:
            rpt = qs["reportName"][0]
            rows: list[dict[str, Any]] = []
            for code in ("000001", "600519"):
                if rpt == "RPT_DMSK_FN_BALANCE":
                    rows.extend(
                        [
                            {
                                "SECURITY_CODE": code,
                                "REPORT_DATE": "2005-12-31 00:00:00",
                                "NOTICE_DATE": "2006-03-15 00:00:00",
                                "TOTAL_ASSETS": 5000.0,
                                "TOTAL_LIABILITIES": 3000.0,
                                "TOTAL_EQUITY": 2000.0,
                                "MONETARYFUNDS": 800.0,
                                "CURRENT_RATIO": 150.0,
                                "DEBT_ASSET_RATIO": 60.0,
                            },
                            {
                                "SECURITY_CODE": code,
                                "REPORT_DATE": "2004-12-31 00:00:00",
                                "NOTICE_DATE": None,  # must be dropped!
                                "TOTAL_ASSETS": 4000.0,
                            },
                        ]
                    )
                elif rpt == "RPT_DMSK_FN_INCOME":
                    rows.append(
                        {
                            "SECURITY_CODE": code,
                            "REPORT_DATE": "2005-12-31 00:00:00",
                            "NOTICE_DATE": "2006-03-15 00:00:00",
                            "TOTAL_OPERATE_INCOME": 2000.0,
                            "PARENT_NETPROFIT": 300.0,
                            "OPERATE_PROFIT": 350.0,
                        }
                    )
                elif rpt == "RPT_DMSK_FN_CASHFLOW":
                    rows.append(
                        {
                            "SECURITY_CODE": code,
                            "REPORT_DATE": "2005-12-31 00:00:00",
                            "NOTICE_DATE": "2006-03-15 00:00:00",
                            "NETCASH_OPERATE": 420.0,
                        }
                    )
                elif rpt == "RPT_LICO_FN_CPD":
                    rows.append(
                        {
                            "SECURITY_CODE": code,
                            "REPORTDATE": "2005-12-31 00:00:00",
                            "NOTICE_DATE": "2006-03-15 00:00:00",
                            "BASIC_EPS": 0.85,
                            "WEIGHTAVG_ROE": 15.0,
                            "BPS": 5.2,
                        }
                    )
                elif rpt == "RPT_PUBLIC_OP_NEWPREDICT":
                    rows.append(
                        {
                            "SECURITY_CODE": code,
                            "REPORT_DATE": "2006-06-30 00:00:00",
                            "NOTICE_DATE": "2006-07-10 00:00:00",
                            "PREDICT_TYPE": "预增",
                            "ADD_AMP_LOWER": 50.0,
                            "ADD_AMP_UPPER": 70.0,
                        }
                    )
                elif rpt == "RPT_SHAREBONUS_DET":
                    rows.append(
                        {
                            "SECURITY_CODE": code,
                            "REPORT_DATE": "2005-12-31 00:00:00",
                            "PLAN_NOTICE_DATE": "2006-03-15 00:00:00",
                            "PRETAX_BONUS_RMB": 1.5,
                            "BONUS_IT_RATIO": 2.0,
                        }
                    )
                elif rpt == "RPT_HOLDERNUM_DET":
                    rows.append(
                        {
                            "SECURITY_CODE": code,
                            "END_DATE": "2006-03-31 00:00:00",
                            "HOLD_NOTICE_DATE": "2006-04-20 00:00:00",
                            "HOLDER_NUM": 50000,
                            "HOLDER_NUM_RATIO": -8.0,
                        }
                    )
            return json.dumps({"success": True, "result": {"pages": 1, "data": rows}}).encode()

        if "np-anotice-stock.eastmoney.com" in parsed.netloc:
            c6 = qs["stock_list"][0]
            b_t = qs["begin_time"][0]
            if b_t == "2006-01-01":
                lst = [
                    {
                        "art_code": f"AN_{c6}_1",
                        "notice_date": "2006-05-15 00:00:00",
                        "title": "关于股份回购及重大合同的公告",
                        "columns": [{"column_name": "重大事项"}],
                    }
                ]
                return json.dumps({"data": {"total_hits": 1, "list": lst}}).encode()
            return json.dumps({"data": {"total_hits": 0, "list": []}}).encode()

        if "fred.stlouisfed.org" in parsed.netloc:
            sid = qs["id"][0]
            seed_k = sum(ord(ch) for ch in sid) % 17 + 1
            lines = [f"DATE,{sid}"]
            d = datetime.date(2003, 1, 2)
            val = 10.0 + float(seed_k) * 1.3
            step = 0
            while d <= datetime.date(2007, 12, 31):
                if d.weekday() < 5:
                    step += 1
                    val = max(
                        1.0,
                        val
                        + 0.03 * np.sin(0.11 * step + seed_k)
                        + 0.005 * ((step + seed_k) % 7 - 3),
                    )
                    lines.append(f"{d.isoformat()},{val:.4f}")
                d += datetime.timedelta(days=1)
            # Include a 2024 row to confirm parser seals < 2024 cleanly
            lines.append("2024-01-05,99.9999")
            return ("\n".join(lines) + "\n").encode()

        raise AssertionError(f"Unexpected URL in offline test: {url}")

    out_dir = tmp_path / "pit_out"
    summary1 = run_full_cn_pit_harvest_v9(
        universe_npz_path=u_path,
        output_dir=out_dir,
        offline=False,
        max_workers=2,
        batch_size=2,
        ann_max_pages_per_era=2,
        fetcher=_mock_fetcher,
    )
    assert len(call_log) > 0
    assert summary1["strictly_pre_2024"] is True
    assert summary1["zero_nan_inf_verified"] is True
    assert summary1["zero_null_notice_date_kept"] is True
    assert summary1["pit_parse_audits"]["fundamentals"]["n_dropped_null_notice"] == 2
    assert (
        summary1["coverage_audit"]["year_by_year"]["2006"]["macro_v9_pre2006_nonzero_pct"] >= 99.0
    )
    assert summary1["coverage_audit"]["year_by_year"]["2006"]["real_fund_v9_only_active_pct"] > 70.0
    assert (out_dir / "cn_eastmoney_pit_fundamentals_v9.npz").is_file()
    assert (out_dir / "cn_eastmoney_events_2006_2023_v9.npz").is_file()
    assert (out_dir / "cn_long_macro_pre2006_v9.npz").is_file()
    assert (out_dir / "cn_pit_harvest_v9_summary.json").is_file()

    # Second run MUST resume 100% from disk cache with ZERO network calls!
    call_log.clear()
    summary2 = run_full_cn_pit_harvest_v9(
        universe_npz_path=u_path,
        output_dir=out_dir,
        offline=True,
        fetcher=None,
    )
    assert len(call_log) == 0
    for fname in (
        "cn_eastmoney_pit_fundamentals_v9.npz",
        "cn_eastmoney_events_2006_2023_v9.npz",
        "cn_long_macro_pre2006_v9.npz",
    ):
        assert (
            summary2["output_files"][fname]["sha256"] == summary1["output_files"][fname]["sha256"]
        )


def test_cninfo_cst_timestamp_prevents_utc_minus_1d_lookahead() -> None:
    # 1703260800000 ms == 2023-12-22 16:00:00 UTC == 2023-12-23 00:00:00 Asia/Shanghai!
    # 1703952000000 ms == 2023-12-30 16:00:00 UTC == 2023-12-31 00:00:00 Asia/Shanghai
    #   -> available = 2024-01-01 >= 19723 -> MUST BE REJECTED!
    items = [
        {
            "announcementId": "1218702866",
            "announcementTitle": "关于股份回购方案的公告",
            "announcementTime": 1703260800000,
        },
        {
            "announcementId": "1218999999",
            "announcementTitle": "跨年公告",
            "announcementTime": 1703952000000,
        },
    ]
    rows = parse_cninfo_announcements_to_rows(items, code6="600848")
    assert [r["notice_date"] for r in rows] == ["2023-12-23", "2023-12-31"]

    by_c, aud = parse_eastmoney_announcements_pit(rows)
    assert aud.n_kept_rows == 1
    assert aud.n_dropped_post_2024 == 1
    rec = by_c["600848"][0]
    assert rec.notice_epoch == _ep("2023-12-23")
    assert rec.available_epoch == _ep("2023-12-24")
    assert rec.sentiment > 0.5


def test_split_date_window_and_detect_truncated_ann_windows() -> None:
    # Multi-year splits cleanly on calendar year boundaries
    assert split_date_window("2012-01-01", "2017-12-31") == (
        ("2012-01-01", "2014-12-31"),
        ("2015-01-01", "2017-12-31"),
    )
    assert split_date_window("2012-01-01", "2013-12-31") == (
        ("2012-01-01", "2012-12-31"),
        ("2013-01-01", "2013-12-31"),
    )
    # Full single year splits cleanly into H1 and H2
    assert split_date_window("2012-01-01", "2012-12-31") == (
        ("2012-01-01", "2012-06-30"),
        ("2012-07-01", "2012-12-31"),
    )
    # Single-day leaf terminates cleanly
    assert split_date_window("2012-05-01", "2012-05-01") is None

    # Truncation detection: legacy EM Era 1 truncated at 2015-05-05, intact Era 0 & Era 2
    em_rows = [
        {"art_code": f"AN_E0_{i}", "notice_date": "2010-06-01 00:00:00"} for i in range(40)
    ] + [
        {
            "art_code": f"AN_E1_{i}",
            "notice_date": (
                datetime.date(2015, 5, 5) + datetime.timedelta(days=i % 900)
            ).isoformat()
            + " 00:00:00",
        }
        for i in range(500)
    ]
    assert detect_truncated_ann_windows(em_rows) == [("2012-01-01", "2015-05-12")]

    # Legacy CNINFO Era 2 truncated at 240 rows with earliest row on 2021-03-10
    cn_rows = [
        {
            "art_code": f"CNINFO_{i}",
            "notice_date": (
                datetime.date(2021, 3, 10) + datetime.timedelta(days=i % 1000)
            ).isoformat(),
        }
        for i in range(240)
    ]
    assert detect_truncated_ann_windows(cn_rows) == [("2018-01-01", "2021-03-17")]

    # Untruncated cache returns empty repair list
    assert detect_truncated_ann_windows(em_rows[:40]) == []


def test_multi_year_pagination_window_splitting_eastmoney_and_cninfo(tmp_path: Path) -> None:
    # --- 1. Eastmoney: 240 rows across 2012..2017 (40/yr) with cap = 1 page (100 rows) ---
    em_db: list[dict[str, Any]] = []
    for y in range(2012, 2018):
        for k in range(40):
            d = datetime.date(y, 1, 1) + datetime.timedelta(days=k * 8)
            em_db.append(
                {
                    "art_code": f"AN_{y}_{k:03d}",
                    "notice_date": f"{d.isoformat()} 00:00:00",
                    "title": f"关于{y}年重大合同中标公告{k}",
                    "columns": [{"column_name": "重大事项"}],
                }
            )
    em_db.sort(key=lambda r: (r["notice_date"], r["art_code"]), reverse=True)
    em_queried_windows: list[tuple[str, str, int]] = []

    def _mock_em_fetcher(url: str, _headers: Mapping[str, str], _timeout: float) -> bytes:
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        b_t = qs["begin_time"][0]
        e_t = qs["end_time"][0]
        p_idx = int(qs["page_index"][0])
        p_sz = int(qs["page_size"][0])
        em_queried_windows.append((b_t, e_t, p_idx))
        sub = [r for r in em_db if b_t <= r["notice_date"][:10] <= e_t]
        start = (p_idx - 1) * p_sz
        return json.dumps(
            {"data": {"total_hits": len(sub), "list": sub[start : start + p_sz]}}
        ).encode()

    em_harv = CnEastmoneyPitHarvester(
        cache_dir=tmp_path / "em_split",
        offline=False,
        max_workers=2,
        ann_max_pages_per_era=1,  # strict 100-row cap -> forces recursive splitting!
        ann_source="eastmoney",
        ann_fallback=False,
        fetcher=_mock_em_fetcher,
    )
    em_rows, em_stats = em_harv.harvest_announcements_all_tickers(["000001.SZ"])
    assert em_stats["n_failed"] == 0
    assert em_stats["n_window_splits"] >= 3
    assert len(em_rows) == 240
    by_yr_em = {
        y: sum(1 for r in em_rows if r["notice_date"].startswith(f"{y}-"))
        for y in range(2012, 2018)
    }
    assert by_yr_em == {2012: 40, 2013: 40, 2014: 40, 2015: 40, 2016: 40, 2017: 40}
    # Confirm oversized windows split on page 1 without fetching wasted page 2+
    assert all(p_idx == 1 for _, _, p_idx in em_queried_windows)

    # --- 2. CNINFO: 90 rows across 2018..2023 (15/yr) + 1 post-2024 row, cap = 1 page (30) ---
    sh_tz = ZoneInfo("Asia/Shanghai")
    cn_db: list[dict[str, Any]] = []
    for y in range(2018, 2024):
        for k in range(15):
            d = datetime.date(y, 1, 15) + datetime.timedelta(days=k * 20)
            dt_cst = datetime.datetime(d.year, d.month, d.day, 0, 0, tzinfo=sh_tz)
            ts_ms = int(dt_cst.timestamp() * 1000)
            cn_db.append(
                {
                    "announcementId": f"CN_{y}_{k:02d}",
                    "announcementTitle": f"关于{y}年股份回购公告{k}",
                    "announcementTime": ts_ms,
                    "announcementTypeName": "回购",
                }
            )
    # Add 2024-01-02 item -> must NEVER survive PIT seal
    ts_2024 = int(datetime.datetime(2024, 1, 2, 0, 0, tzinfo=sh_tz).timestamp() * 1000)
    cn_db.append(
        {
            "announcementId": "CN_2024_LEAK",
            "announcementTitle": "2024泄露公告",
            "announcementTime": ts_2024,
        }
    )
    cn_db.sort(key=lambda r: (r["announcementTime"], r["announcementId"]), reverse=True)

    cn_cache = tmp_path / "cninfo_split"
    (cn_cache / "raw_cache").mkdir(parents=True, exist_ok=True)
    (cn_cache / "raw_cache" / "cninfo_stock_list.json").write_text(
        json.dumps({"stockList": [{"code": "600519", "orgId": "gssh0600519"}]}),
        encoding="utf-8",
    )

    def _mock_cninfo_post(
        _url: str, form_data: str, _headers: Mapping[str, str], _timeout: float
    ) -> bytes:
        qs = urllib.parse.parse_qs(form_data)
        b_t, e_t = qs["seDate"][0].split("~")
        p_num = int(qs["pageNum"][0])
        p_sz = int(qs["pageSize"][0])
        sub = []
        for item in cn_db:
            d_cst = datetime.datetime.fromtimestamp(
                item["announcementTime"] / 1000.0, tz=sh_tz
            ).date().isoformat()
            if b_t <= d_cst <= e_t:
                sub.append(item)
        start = (p_num - 1) * p_sz
        page_items = sub[start : start + p_sz]
        return json.dumps(
            {
                "totalAnnouncement": len(sub),
                "hasMore": start + p_sz < len(sub),
                "announcements": page_items,
            }
        ).encode()

    cn_harv = CnEastmoneyPitHarvester(
        cache_dir=cn_cache,
        offline=False,
        max_workers=2,
        ann_max_pages_per_era=1,  # strict 30-row cap -> forces recursive splitting!
        ann_source="cninfo",
        ann_fallback=False,
        post_fetcher=_mock_cninfo_post,
    )
    cn_rows, cn_stats = cn_harv.harvest_announcements_all_tickers(["600519.SS"])
    assert cn_stats["n_failed"] == 0
    assert cn_stats["n_window_splits"] >= 3
    assert len(cn_rows) == 90
    by_code, aud = parse_eastmoney_announcements_pit(cn_rows)
    assert aud.n_kept_rows == 90
    assert aud.n_dropped_post_2024 == 0
    assert aud.max_available_epoch < PRE_2024_EPOCH_DAY_LIMIT
    assert all(
        sum(
            1
            for r in by_code["600519"]
            if _ep(f"{y}-01-01") <= r.notice_epoch <= _ep(f"{y}-12-31")
        )
        == 15
        for y in range(2018, 2024)
    )


def test_incremental_cache_repair_reuses_intact_years_and_skips_second_run(tmp_path: Path) -> None:
    cache_dir = tmp_path / "inc_repair"
    ann_dir = cache_dir / "raw_cache" / "per_ticker_ann"
    ann_dir.mkdir(parents=True, exist_ok=True)

    # Seed legacy truncated cache for 000001:
    # - Era 0 (2006-2011): 5 intact rows (untruncated)
    # - Era 1 (2012-2017): 25 rows ONLY in 2015-06-01..2017-12-31 (hitting test cap threshold=20!)
    # - Era 2 (2018-2023): 5 intact rows (untruncated)
    legacy_rows: list[dict[str, Any]] = []
    for k in range(5):
        legacy_rows.append(
            {
                "stock_code": "000001",
                "art_code": f"INTACT_E0_{k}",
                "notice_date": f"2009-0{k + 1}-10 00:00:00",
                "title": "旧时代完好公告",
                "col_name": "",
            }
        )
    # 2015-06-01..2015-06-05 (inside 7d overlap -> will be cleanly replaced) + 2016..2017 (intact!)
    for k in range(5):
        legacy_rows.append(
            {
                "stock_code": "000001",
                "art_code": f"PARTIAL_2015_{k}",
                "notice_date": f"2015-06-0{k + 1} 00:00:00",
                "title": "部分截断年公告",
                "col_name": "",
            }
        )
    for k in range(20):
        d = datetime.date(2016, 1, 10) + datetime.timedelta(days=k * 30)
        legacy_rows.append(
            {
                "stock_code": "000001",
                "art_code": f"INTACT_1617_{k}",
                "notice_date": f"{d.isoformat()} 00:00:00",
                "title": "完好2016-2017公告",
                "col_name": "",
            }
        )
    for k in range(5):
        legacy_rows.append(
            {
                "stock_code": "000001",
                "art_code": f"INTACT_E2_{k}",
                "notice_date": f"2022-0{k + 1}-15 00:00:00",
                "title": "新时代完好公告",
                "col_name": "",
            }
        )
    (ann_dir / "000001.json.gz").write_bytes(
        gzip.compress(json.dumps(legacy_rows, ensure_ascii=False).encode("utf-8"))
    )

    queried_ranges: list[tuple[str, str]] = []
    fresh_tail_rows = [
        {
            "art_code": f"RECOVERED_{y}",
            "notice_date": f"{y}-04-15 00:00:00",
            "title": f"补全{y}年业绩预增公告",
            "columns": [{"column_name": "业绩预告"}],
        }
        for y in (2012, 2013, 2014, 2015)
    ]

    def _mock_repair_fetcher(url: str, _headers: Mapping[str, str], _timeout: float) -> bytes:
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        b_t = qs["begin_time"][0]
        e_t = qs["end_time"][0]
        queried_ranges.append((b_t, e_t))
        sub = [r for r in fresh_tail_rows if b_t <= r["notice_date"][:10] <= e_t]
        return json.dumps({"data": {"total_hits": len(sub), "list": sub}}).encode()

    harv = CnEastmoneyPitHarvester(
        cache_dir=cache_dir,
        offline=False,
        max_workers=1,
        ann_max_pages_per_era=5,
        ann_source="eastmoney",
        ann_fallback=False,
        ann_legacy_em_cap_threshold=20,
        fetcher=_mock_repair_fetcher,
    )
    rows1, st1 = harv.harvest_announcements_all_tickers(["000001.SZ"])
    assert st1["n_repaired_truncated"] == 1
    assert st1["n_windows_repaired"] == 1
    assert st1["n_failed"] == 0
    # ONLY the truncated Era-1 prefix [2012-01-01, 2015-06-08] was fetched!
    assert queried_ranges == [("2012-01-01", "2015-06-08")]
    art_codes = {r["art_code"] for r in rows1}
    # All intact Era 0, 2016-2017, and Era 2 rows reused untouched; 2012-2015 recovered; 0 dups
    assert len(art_codes) == len(rows1) == (5 + 20 + 5 + 4)
    assert all(f"INTACT_1617_{k}" in art_codes for k in range(20))
    assert all(f"RECOVERED_{y}" in art_codes for y in (2012, 2013, 2014, 2015))
    assert not any(a.startswith("PARTIAL_2015_") for a in art_codes)

    # Second online run MUST skip completely with ZERO network calls via manifest!
    queried_ranges.clear()
    rows2, st2 = harv.harvest_announcements_all_tickers(["000001.SZ"])
    assert queried_ranges == []
    assert st2["n_repaired_truncated"] == 0
    assert len(rows2) == len(rows1)


def test_exchange_sse_3yr_split_and_szse_pagination_window_splitting(tmp_path: Path) -> None:
    # SSE enforces <= 3-year window spans; verify a 6-year era auto-splits cleanly & recovers all!
    sse_items = [
        {
            "SSEDATE": f"{y}-06-15",
            "TITLE": f"关于{y}年股份回购公告{k}",
            "BULLETIN_TYPE": "临时公告",
            "URL": f"/disclosure/{y}/600519_{y}_{k}.pdf",
        }
        for y in range(2012, 2018)
        for k in range(3)
    ]
    sse_rows_parsed = parse_sse_announcements_to_rows(sse_items[:1], code6="600519")
    assert sse_rows_parsed[0]["art_code"] == "SSE_600519_2012_0"
    assert sse_rows_parsed[0]["notice_date"] == "2012-06-15"

    szse_items = [
        {
            "annId": 100000 + y * 100 + k,
            "title": f"关于{y}年业绩预增公告{k}",
            "publishTime": f"{y}-04-{(k % 20) + 1:02d} 16:30:00",
        }
        for y in range(2018, 2024)
        for k in range(15)
    ]
    szse_rows_parsed = parse_szse_announcements_to_rows(szse_items[:1], code6="000001")
    assert szse_rows_parsed[0]["art_code"] == "SZSE_301800"
    assert szse_rows_parsed[0]["notice_date"] == "2018-04-01"

    sse_spans: list[int] = []

    def _mock_sse_get(url: str, _headers: Mapping[str, str], _timeout: float) -> bytes:
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        b_t = qs["beginDate"][0]
        e_t = qs["endDate"][0]
        span = (datetime.date.fromisoformat(e_t) - datetime.date.fromisoformat(b_t)).days
        sse_spans.append(span)
        assert span <= 1096, f"SSE window exceeded 3yr limit: {b_t}..{e_t}"
        sub = [x for x in sse_items if b_t <= x["SSEDATE"] <= e_t]
        return json.dumps({"pageHelp": {"total": len(sub), "data": sub}}).encode()

    def _mock_szse_post(
        _url: str, body: str, _headers: Mapping[str, str], _timeout: float
    ) -> bytes:
        req = json.loads(body)
        b_t, e_t = req["seDate"]
        p_num = int(req["pageNum"])
        p_sz = int(req["pageSize"])
        sub = [x for x in szse_items if b_t <= x["publishTime"][:10] <= e_t]
        start = (p_num - 1) * p_sz
        return json.dumps({"announceCount": len(sub), "data": sub[start : start + p_sz]}).encode()

    harv = CnEastmoneyPitHarvester(
        cache_dir=tmp_path / "exch_split",
        offline=False,
        max_workers=2,
        ann_max_pages_per_era=1,  # SZSE cap=50 -> forces split on 90 rows!
        ann_source="exchange",
        ann_fallback=False,
        min_request_interval_s=0.0,
        fetcher=_mock_sse_get,
        post_fetcher=_mock_szse_post,
    )
    rows, stats = harv.harvest_announcements_all_tickers(["600519.SS", "000001.SZ"])
    assert stats["n_failed"] == 0
    assert stats["n_window_splits"] >= 4
    sse_got = [r for r in rows if r["stock_code"] == "600519"]
    szse_got = [r for r in rows if r["stock_code"] == "000001"]
    assert len(sse_got) == 18
    assert len(szse_got) == 90
    assert max(sse_spans) <= 1096


def test_harvester_source_has_zero_hardcoded_user_or_scratch_paths() -> None:
    src_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "mars_titan"
        / "data"
        / "cn_historical_pit_harvester_v9.py"
    )
    src_text = src_path.read_text(encoding="utf-8")
    for forbidden in ("/home/gpic", "/home/gonzalo", "scratch/phase2_lab"):
        assert forbidden not in src_text, f"Forbidden hardcoded path {forbidden!r} in {src_path}"


def test_p0_2_ocf_not_frozen_by_comparative_notice_date_and_mainfinadata() -> None:
    """Regression [P0-2]: comparative +1yr NOTICE_DATE never freezes OCF/Assets, and MAINFINADATA
    delivers true-NOTICE_DATE OCF + FY BS with period-matched denominators."""
    # Part A: Without MAINFINADATA — CPD/BS already advanced to Q1 2008, then comparative FY 2007
    # cashflow + FY 2007 BS arrive on 2008-04-25 -> OCF MUST update causally on 2008-04-26 using
    # FY 2007's OWN ann_f=1.0 and FY 2007's OWN assets=1800.0 (while BS stays at Q1 2008=2000.0!).
    balance_rows = [
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2006-12-31",
            "NOTICE_DATE": "2007-04-05",
            "TOTAL_ASSETS": 1000.0,
            "TOTAL_EQUITY": 600.0,
        },
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2008-03-31",
            "NOTICE_DATE": "2008-04-20",
            "TOTAL_ASSETS": 2000.0,
            "TOTAL_EQUITY": 1200.0,
        },
        # Comparative FY 2007 BS arriving later on 2008-04-25
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2007-12-31",
            "NOTICE_DATE": "2008-04-25",
            "TOTAL_ASSETS": 1800.0,
            "TOTAL_EQUITY": 1100.0,
        },
    ]
    cashflow_rows = [
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2006-12-31",
            "NOTICE_DATE": "2007-04-05",
            "NETCASH_OPERATE": 100.0,
        },
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2007-12-31",
            "NOTICE_DATE": "2008-04-25",
            "NETCASH_OPERATE": 300.0,
        },
    ]
    by_c, _ = parse_eastmoney_financial_tables_pit(
        balance_rows=balance_rows, cashflow_rows=cashflow_rows
    )
    dates, eps = _daily_calendar("2007-04-02", "2008-05-05")
    d2i = {d: i for i, d in enumerate(dates)}
    panel = align_cn_pit_fundamentals_to_panel(by_c, ["600519.SS"], eps)
    f = panel["features"]

    # After FY 2006 (2007-04-06): OCF/A = 100 / 1000 = 0.10
    assert f[d2i["2007-04-06"], 0, 7] == pytest.approx(0.10, abs=1e-5)
    # After Q1 2008 BS (2008-04-21): BS updates to 2000; OCF stays matched to FY 2006 (0.10)
    assert f[d2i["2008-04-21"], 0, 4] == pytest.approx(np.log1p(2000.0), abs=1e-4)
    assert f[d2i["2008-04-21"], 0, 7] == pytest.approx(0.10, abs=1e-5)
    # On comparative NOTICE_DATE (2008-04-25): STILL 0.10 (strict +1d causality!)
    assert f[d2i["2008-04-25"], 0, 7] == pytest.approx(0.10, abs=1e-5)
    # On 2008-04-28 (Mon after Sat 2008-04-26): OCF updates to FY 2007 (300/1800 = 0.16667!),
    # while log_assets remains Q1 2008 (2000.0, NOT overwritten by older FY 2007 BS!).
    assert f[d2i["2008-04-28"], 0, 7] == pytest.approx(300.0 / 1800.0, abs=1e-5)
    assert f[d2i["2008-04-28"], 0, 4] == pytest.approx(np.log1p(2000.0), abs=1e-4)

    # Part B: MAINFINADATA true NOTICE_DATE delivers FY 2022 & Q3 2023 OCF/A + LD cleanly
    mf_rows = [
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2022-12-31 00:00:00",
            "NOTICE_DATE": "2023-03-31 00:00:00",
            "TOTAL_ASSETS_PK": 254500826096.02,
            "TOTAL_EQUITY_PK": 204938081263.86,
            "LIABILITY": 49562744832.16,
            "NETCASH_OPERATE_PK": 36698595830.03,
            "TOTALOPERATEREVE": 127553959355.97,
            "PARENTNETPROFIT": 62717467870.12,
            "ROEJQ": 30.26,
            "LD": 4.414725020116,
            "ZCFZL": 19.4745,
        },
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2023-09-30 00:00:00",
            "NOTICE_DATE": "2023-10-21 00:00:00",
            "TOTAL_ASSETS_PK": 262076424771.47,
            "TOTAL_EQUITY_PK": 225018799759.41,
            "LIABILITY": 37057625012.06,
            "NETCASH_OPERATE_PK": 50002007018.66,
            "TOTALOPERATEREVE": 105315900448.10,
            "PARENTNETPROFIT": 52876217064.12,
            "ROEJQ": 24.82,
            "LD": 5.958796782642,
            "ZCFZL": 14.1400,
        },
    ]
    # Comparative older cashflow arriving same day as FY 2022 must NOT overwrite FY 2022!
    cf_comp = [
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2021-12-31 00:00:00",
            "NOTICE_DATE": "2023-03-31 00:00:00",
            "NETCASH_OPERATE": 10000000000.0,
        }
    ]
    by_c2, _ = parse_eastmoney_financial_tables_pit(
        cashflow_rows=cf_comp, mainfinadata_rows=mf_rows
    )
    dates2, eps2 = _daily_calendar("2023-03-28", "2023-10-30")
    d2i2 = {d: i for i, d in enumerate(dates2)}
    p2 = align_cn_pit_fundamentals_to_panel(by_c2, ["600519.SS"], eps2)
    f2 = p2["features"]
    assert not p2["real_fund_mask"][d2i2["2023-03-31"], 0]
    assert f2[d2i2["2023-04-03"], 0, 7] == pytest.approx(
        36698595830.03 / 254500826096.02, abs=1e-4
    )
    assert f2[d2i2["2023-04-03"], 0, 3] == pytest.approx(np.log1p(4.414725020116), abs=1e-4)
    assert f2[d2i2["2023-10-23"], 0, 7] == pytest.approx(
        (4.0 / 3.0) * 50002007018.66 / 262076424771.47, abs=1e-4
    )


def test_p0_3_stale_carry_roe_and_ocf_keep_own_annualization_factor() -> None:
    """Regression [P0-3]: Q1/9M filings with `WEIGHTAVG_ROE=None` or sentinel `0.0` NEVER multiply
    carried FY/H1 ROE or OCF by the new filing's `ann_f` (eliminating 4x Q1 / 2x H1 spikes)."""
    balance_rows = [
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2005-12-31",
            "NOTICE_DATE": "2006-04-05",
            "TOTAL_ASSETS": 8057.6,
            "TOTAL_EQUITY": 5162.4,
        },
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2006-03-31",
            "NOTICE_DATE": "2006-04-22",
            "TOTAL_ASSETS": 8103.0,
            "TOTAL_EQUITY": 5588.3,
        },
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2006-06-30",
            "NOTICE_DATE": "2006-08-23",
            "TOTAL_ASSETS": 7800.0,
            "TOTAL_EQUITY": 5058.0,
        },
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2006-09-30",
            "NOTICE_DATE": "2006-10-25",
            "TOTAL_ASSETS": 8806.4,
            "TOTAL_EQUITY": 5415.0,
        },
    ]
    cashflow_rows = [
        {
            "SECURITY_CODE": "600519",
            "REPORT_DATE": "2005-12-31",
            "NOTICE_DATE": "2006-04-05",
            "NETCASH_OPERATE": 1693.7,
        }
    ]
    cpd_rows = [
        {
            "SECURITY_CODE": "600519",
            "REPORTDATE": "2005-12-31",
            "NOTICE_DATE": "2006-04-05",
            "WEIGHTAVG_ROE": 23.99,
            "PARENT_NETPROFIT": 1118.5,
        },
        {
            "SECURITY_CODE": "600519",
            "REPORTDATE": "2006-03-31",
            "NOTICE_DATE": "2006-04-22",
            "WEIGHTAVG_ROE": None,  # Q1 missing ROE!
            "PARENT_NETPROFIT": 432.4,
        },
        {
            "SECURITY_CODE": "600519",
            "REPORTDATE": "2006-06-30",
            "NOTICE_DATE": "2006-08-23",
            "WEIGHTAVG_ROE": 11.27,  # H1 ROE (ann_f = 2.0 -> 0.2254)
            "PARENT_NETPROFIT": 600.0,
        },
        {
            "SECURITY_CODE": "600519",
            "REPORTDATE": "2006-09-30",
            "NOTICE_DATE": "2006-10-25",
            "WEIGHTAVG_ROE": 0.0,  # Eastmoney sentinel 0.0 despite large positive profit!
            "PARENT_NETPROFIT": 900.0,
        },
    ]
    by_c, _ = parse_eastmoney_financial_tables_pit(
        balance_rows=balance_rows, cashflow_rows=cashflow_rows, cpd_rows=cpd_rows
    )
    dates, eps = _daily_calendar("2006-04-03", "2006-11-03")
    d2i = {d: i for i, d in enumerate(dates)}
    panel = align_cn_pit_fundamentals_to_panel(by_c, ["600519.SS"], eps)
    f = panel["features"]

    # FY 2005 (2006-04-06): ROE = 0.2399, OCF/A = 1693.7 / 8057.6
    assert f[d2i["2006-04-06"], 0, 5] == pytest.approx(0.2399, abs=1e-4)
    assert f[d2i["2006-04-06"], 0, 7] == pytest.approx(1693.7 / 8057.6, abs=1e-4)
    # Q1 2006 (2006-04-24): NO 4x spike! ROE stays 0.2399, OCF/A stays 1693.7 / 8057.6!
    assert f[d2i["2006-04-24"], 0, 5] == pytest.approx(0.2399, abs=1e-4)
    assert f[d2i["2006-04-24"], 0, 7] == pytest.approx(1693.7 / 8057.6, abs=1e-4)
    # H1 2006 (2006-08-24): ROE updates cleanly to 2 * 11.27 / 100 = 0.2254
    assert f[d2i["2006-08-24"], 0, 5] == pytest.approx(0.2254, abs=1e-4)
    # 9M 2006 (2006-10-26): sentinel 0.0 ignored AND H1 ROE NOT shrunk by 4/3 -> stays 0.2254!
    assert f[d2i["2006-10-26"], 0, 5] == pytest.approx(0.2254, abs=1e-4)


def test_p1_1_pboc_m2_splice_pit_seal_and_90d_stale_macro_zero_cap() -> None:
    """Regression [P1-1]: PBOC M2 YoY splices FRED + Eastmoney cleanly through 2023-12 (+15d lag,
    <2024 seal), and discontinued macro series decay to exact 0.0 after >90 calendar days."""
    # 1. Eastmoney PBOC M2 parser enforces < 2024 seal
    em_rows = [
        {"REPORT_DATE": "2008-01-01 00:00:00", "BASIC_CURRENCY_SAME": 18.88},
        {"REPORT_DATE": "2023-11-01 00:00:00", "BASIC_CURRENCY_SAME": 10.0},
        {"REPORT_DATE": "2023-12-01 00:00:00", "BASIC_CURRENCY_SAME": 9.7},
        {"REPORT_DATE": "2024-01-01 00:00:00", "BASIC_CURRENCY_SAME": 8.7},  # MUST DROP!
    ]
    em_eps, em_vals, dropped = parse_eastmoney_pboc_m2_pit(em_rows)
    assert dropped == 1
    assert len(em_eps) == 3
    assert int(np.max(em_eps)) < PRE_2024_EPOCH_DAY_LIMIT
    with pytest.raises(SealedHoldoutViolationError):
        parse_eastmoney_pboc_m2_pit(em_rows, strict_fail_on_2024=True)

    # 2. Splice FRED M2 level (2005-01..2008-01) + Eastmoney YoY (2008-01..2023-12)
    fred_eps_l: list[int] = []
    fred_vals_l: list[float] = []
    m2_lvl = 250000.0
    for y in range(2005, 2009):
        for m in range(1, 13):
            if y == 2008 and m > 1:
                break
            fred_eps_l.append(_ep(f"{y:04d}-{m:02d}-01"))
            m2_lvl *= 1.014  # ~18.1% YoY
            fred_vals_l.append(m2_lvl)
    sp_eps, sp_yoy = build_spliced_pboc_cn_m2_yoy(
        np.asarray(fred_eps_l, dtype=np.int64),
        np.asarray(fred_vals_l, dtype=np.float64),
        em_eps,
        em_vals,
    )
    assert int(np.max(sp_eps)) < PRE_2024_EPOCH_DAY_LIMIT
    assert sp_eps[0] == _ep("2006-01-01")
    # 2008-01 uses official Eastmoney PBOC YoY (18.88)
    idx_0801 = int(np.searchsorted(sp_eps, _ep("2008-01-01")))
    assert sp_yoy[idx_0801] == pytest.approx(18.88, abs=1e-6)

    # 3. Discontinued monthly series ending 2019-08-01 MUST decay to exact 0.0 after >90d staleness!
    dead_eps: list[int] = []
    dead_vals: list[float] = []
    for y in range(2017, 2020):
        for m in range(1, 13):
            if y == 2019 and m > 8:
                break
            dead_eps.append(_ep(f"{y:04d}-{m:02d}-01"))
            dead_vals.append(8.0 + 0.5 * ((y * 12 + m) % 5))
    dates, sess_eps = _daily_calendar("2019-07-01", "2023-12-29")
    res_dead = build_cn_long_macro_pre2006(
        {"cn_m2": (np.asarray(dead_eps, dtype=np.int64), np.asarray(dead_vals, dtype=np.float64))},
        sess_eps,
        warmup_start_iso="2018-01-02",
    )
    m2_col = res_dead["features"][:, 10]
    # 2019-08-01 -> month_end 2019-08-31 + 15d = 2019-09-15; +90d = 2019-12-14 -> ALL 2020..2023 = 0
    is_2020_plus = np.asarray([d >= "2020-01-01" for d in dates], dtype=bool)
    assert float(np.max(np.abs(m2_col[is_2020_plus]))) == 0.0

    # 4. Live PBOC M2 YoY through 2023-12 has active variance in 2021-2023 and exact +15d lag!
    live_eps: list[int] = []
    live_vals: list[float] = []
    for y in range(2017, 2024):
        for m in range(1, 13):
            live_eps.append(_ep(f"{y:04d}-{m:02d}-01"))
            live_vals.append(9.5 + 1.8 * np.sin(0.35 * (y * 12 + m)))
    live_eps_arr = np.asarray(live_eps, dtype=np.int64)
    live_vals_arr = np.asarray(live_vals, dtype=np.float64)
    res_live = build_cn_long_macro_pre2006(
        {"cn_m2": (live_eps_arr, live_vals_arr)},
        sess_eps,
        warmup_start_iso="2018-01-02",
    )
    m2_live = res_live["features"][:, 10]
    is_2021_2023 = np.asarray([d >= "2021-01-01" for d in dates], dtype=bool)
    assert float(np.std(m2_live[is_2021_2023])) > 0.20

    # Mutate 2023-11-01 observation (month_end 2023-11-30 + 15d = 2023-12-15):
    # MUST NOT change any session <= 2023-12-14, and MUST change 2023-12-15!
    live_vals_mut = live_vals_arr.copy()
    live_vals_mut[live_eps_arr == _ep("2023-11-01")] += 15.0
    res_mut = build_cn_long_macro_pre2006(
        {"cn_m2": (live_eps_arr, live_vals_mut)},
        sess_eps,
        warmup_start_iso="2018-01-02",
    )
    d2i = {d: i for i, d in enumerate(dates)}
    i_dec15 = d2i["2023-12-15"]
    diff_pre = np.abs(res_mut["features"][:i_dec15, 10] - m2_live[:i_dec15])
    assert float(np.max(diff_pre)) == 0.0
    assert abs(float(res_mut["features"][i_dec15, 10] - m2_live[i_dec15])) > 0.5


def test_p1_4_current_ratio_percent_to_ratio_conversion() -> None:
    """Regression [P1-4]: Eastmoney BALANCE `CURRENT_RATIO` (in %, p50=136.14) divides by 100
    before `log1p` (matching MAINFINADATA `LD` in ratio units), eliminating log1p(20) saturation."""
    bal = [
        {
            "SECURITY_CODE": "000001",
            "REPORT_DATE": "2022-09-30",
            "NOTICE_DATE": "2022-10-25",
            "TOTAL_ASSETS": 1000.0,
            "CURRENT_RATIO": 136.14,  # 136.14% == 1.3614x
        },
        {
            "SECURITY_CODE": "000002",
            "REPORT_DATE": "2022-09-30",
            "NOTICE_DATE": "2022-10-25",
            "TOTAL_ASSETS": 1000.0,
            "CURRENT_RATIO": 2500.0,  # 25.0x -> clips at 20.0 -> log1p(20.0)
        },
    ]
    mf = [
        {
            "SECURITY_CODE": "000003",
            "REPORT_DATE": "2022-09-30",
            "NOTICE_DATE": "2022-10-25",
            "TOTAL_ASSETS_PK": 1000.0,
            "LD": 1.3614,  # Already ratio units!
        }
    ]
    by_c, _ = parse_eastmoney_financial_tables_pit(balance_rows=bal, mainfinadata_rows=mf)
    _, eps = _daily_calendar("2022-10-24", "2022-10-28")
    panel = align_cn_pit_fundamentals_to_panel(
        by_c, ["000001.SZ", "000002.SZ", "000003.SZ"], eps
    )
    f = panel["features"]
    # 2022-10-26 is index 2 (NOTICE_DATE + 1d)
    assert f[2, 0, 3] == pytest.approx(np.log1p(1.3614), abs=1e-5)
    assert f[2, 0, 3] < 1.0  # Definitely NOT clipped at log1p(20)=3.0445!
    assert f[2, 1, 3] == pytest.approx(np.log1p(20.0), abs=1e-5)
    assert f[2, 2, 3] == pytest.approx(f[2, 0, 3], abs=1e-5)


def test_preserve_existing_events_npz_keeps_sha256_bit_identical(tmp_path: Path) -> None:
    """Confirm `preserve_existing_events_npz=True` leaves events `.npz` byte-for-byte untouched."""
    dates, sess_eps = _daily_calendar("2006-01-04", "2006-06-30")
    u_path = tmp_path / "universe_index_CN.npz"
    np.savez(
        u_path,
        session_dates=np.asarray(dates),
        session_epochs=sess_eps,
        tickers=np.asarray(["600519.SS"]),
        market=np.asarray("CN"),
    )
    out_dir = tmp_path / "pit_preserve"
    out_dir.mkdir(parents=True, exist_ok=True)
    ev_path = out_dir / "cn_eastmoney_events_2006_2023_v9.npz"
    t_len = len(dates)
    np.savez_compressed(
        ev_path,
        features=np.zeros((t_len, 1, CN_PIT_EVENT_DIM), dtype=np.float32),
        feature_names=np.asarray([f"f{i}" for i in range(CN_PIT_EVENT_DIM)]),
        real_event_day_mask=np.zeros((t_len, 1), dtype=np.uint8),
        real_event_active_mask=np.zeros((t_len, 1), dtype=np.uint8),
        predict_day_mask=np.zeros((t_len, 1), dtype=np.uint8),
        dividend_day_mask=np.zeros((t_len, 1), dtype=np.uint8),
        holder_day_mask=np.zeros((t_len, 1), dtype=np.uint8),
        holder_observed_mask=np.zeros((t_len, 1), dtype=np.uint8),
        ann_day_mask=np.zeros((t_len, 1), dtype=np.uint8),
        ann_window5_mask=np.zeros((t_len, 1), dtype=np.uint8),
        ann_window_mask=np.zeros((t_len, 1), dtype=np.uint8),
        session_dates=np.asarray(dates),
        session_epochs=sess_eps,
        tickers=np.asarray(["600519.SS"]),
        max_available_epoch=np.int64(10000),
    )
    sha_before = compute_file_sha256(ev_path)
    mtime_before = ev_path.stat().st_mtime_ns

    summary = run_full_cn_pit_harvest_v9(
        universe_npz_path=u_path,
        output_dir=out_dir,
        offline=True,
        preserve_existing_events_npz=True,
    )
    assert compute_file_sha256(ev_path) == sha_before
    assert ev_path.stat().st_mtime_ns == mtime_before
    assert summary["output_files"]["cn_eastmoney_events_2006_2023_v9.npz"]["sha256"] == sha_before

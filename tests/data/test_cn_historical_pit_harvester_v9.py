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
import json
import urllib.parse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mars_titan.data.cn_historical_pit_harvester_v9 import (
    CN_LONG_MACRO_CATALOG,
    CN_PIT_EVENT_DIM,
    CN_PIT_FUNDAMENTAL_DIM,
    PRE_2024_EPOCH_DAY_LIMIT,
    PREDICT_TYPE_POLARITY,
    SealedHoldoutViolationError,
    align_cn_pit_events_to_panel,
    align_cn_pit_fundamentals_to_panel,
    build_cn_long_macro_pre2006,
    parse_cninfo_announcements_to_rows,
    parse_eastmoney_announcements_pit,
    parse_eastmoney_financial_tables_pit,
    parse_eastmoney_holdernum_pit,
    parse_eastmoney_predict_pit,
    parse_eastmoney_sharebonus_pit,
    run_full_cn_pit_harvest_v9,
    score_cn_disclosure_title,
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
            "CURRENT_RATIO": 1.8,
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
            "CURRENT_RATIO": 2.5,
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
                                "CURRENT_RATIO": 1.5,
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

"""Offline unit tests for Point-in-Time Financial News Lake v10."""

from __future__ import annotations

import pandas as pd

from mars_titan.data.financial_news_lake_v10 import (
    assign_causal_effective_session,
    score_financial_headline_cn,
    score_financial_headline_en,
)


def test_us_after_hours_and_friday_evening_shift_causally() -> None:
    # 2023-01-06 is a Friday (EST = UTC-5)
    ts = pd.Series(
        [
            "2023-01-06T13:30:00Z",  # 08:30 ET -> pre -> same day Fri 2023-01-06
            "2023-01-06T15:00:00Z",  # 10:00 ET -> rth -> same day Fri 2023-01-06
            "2023-01-06T21:05:00Z",  # 16:05 ET -> post Fri -> NEXT Monday 2023-01-09!
            "2023-01-07T18:00:00Z",  # Saturday -> NEXT Monday 2023-01-09!
            "2023-01-09T21:30:00Z",  # 16:30 ET Mon -> NEXT Tuesday 2023-01-10!
        ]
    )
    eff, bkt = assign_causal_effective_session(ts, "US")
    assert list(eff) == [
        "2023-01-06",
        "2023-01-06",
        "2023-01-09",
        "2023-01-09",
        "2023-01-10",
    ]
    assert list(bkt) == ["pre", "rth", "post", "weekend", "post"]


def test_cn_after_hours_shift_causally() -> None:
    # 2023-06-02 is Friday (CST = UTC+8: 15:00 CST = 07:00 UTC)
    ts = pd.Series(
        [
            "2023-06-02T01:00:00Z",  # 09:00 CST -> pre -> 2023-06-02
            "2023-06-02T06:30:00Z",  # 14:30 CST -> rth -> 2023-06-02
            "2023-06-02T07:05:00Z",  # 15:05 CST Fri -> NEXT Monday 2023-06-05!
        ]
    )
    eff, bkt = assign_causal_effective_session(ts, "CN")
    assert list(eff) == ["2023-06-02", "2023-06-02", "2023-06-05"]
    assert list(bkt) == ["pre", "rth", "post"]


def test_financial_headline_polarity_en_and_cn() -> None:
    assert score_financial_headline_en("Apple beats earnings, raises dividend and buyback") > 0.5
    assert (
        score_financial_headline_en("SEC investigation and lawsuit after weak loss warning") < -0.5
    )
    assert score_financial_headline_cn("贵州茅台业绩超预期增长，机构维持买入评级") > 0.5
    assert score_financial_headline_cn("公司因涉嫌违规被立案处罚，存在退市风险") < -0.5

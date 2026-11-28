"""Offline unit tests for 3-Level Hierarchical News & Sector Spillover Engine v10."""

from __future__ import annotations

import pandas as pd
import pytest

from mars_titan.data.hierarchical_news_sector_engine_v10 import (
    classify_headline_multilevel,
    compute_leave_one_out_sector_spillover,
    map_cn_industry_to_sector,
    map_us_sic_to_sector,
)


def test_us_and_cn_sector_mappers() -> None:
    assert (
        map_us_sic_to_sector("3674", "Semiconductors", "operating_sec_filer", "NVIDIA")[0]
        == "technology_semis"
    )
    assert (
        map_us_sic_to_sector("2911", "Petroleum Refining", "operating_sec_filer", "Exxon")[0]
        == "energy"
    )
    assert map_us_sic_to_sector("6221", "", "etf_etn_fund", "Goldman Sachs Physical Gold ETF") == (
        "etf_fund_other",
        "etf_commodity_alt",
    )
    assert map_cn_industry_to_sector("食品饮料-饮料-白酒", "制造业")[0] == "consumer_staples"
    assert map_cn_industry_to_sector("电子-半导体-集成电路", "")[0] == "technology_semis"
    assert map_cn_industry_to_sector("银行-国有大型银行", "")[0] == "financials"


def test_multilevel_headline_classifier_captures_policy_and_sector() -> None:
    h1 = classify_headline_multilevel(
        "White House announces new export control tariffs on AI semiconductor chips"
    )
    assert h1["is_government_policy"] is True
    assert "trade_tariff_sanction" in h1["policies"]
    assert "technology_semis" in h1["sectors"]
    assert (
        h1["primary_event"] == "product_tech_contract" or "regulatory_legal_probe" in h1["events"]
    )

    h2 = classify_headline_multilevel("央行宣布降准降息释放流动性，银行及房地产板块迎政策利好")
    assert h2["is_government_policy"] is True
    assert "monetary_central_bank" in h2["policies"]
    assert "financials" in h2["sectors"]
    assert "real_estate" in h2["sectors"]


def test_leave_one_out_sector_spillover_has_zero_self_or_cross_sector_leakage() -> None:
    news = pd.DataFrame(
        [
            dict(
                ticker="NVDA",
                effective_session_date="2023-05-25",
                sentiment=1.0,
                n_articles=10,
                n_reg_alerts=0,
            ),
            dict(
                ticker="AMD",
                effective_session_date="2023-05-25",
                sentiment=-0.5,
                n_articles=2,
                n_reg_alerts=1,
            ),
            dict(
                ticker="XOM",
                effective_session_date="2023-05-25",
                sentiment=-1.0,
                n_articles=5,
                n_reg_alerts=2,
            ),
        ]
    )
    t2s = {"NVDA": "technology_semis", "AMD": "technology_semis", "XOM": "energy"}
    out = compute_leave_one_out_sector_spillover(news, t2s).set_index("ticker")

    # AMD receives NVDA's +1.0 shock (10 articles), NOT its own -0.5 and NOT XOM's energy shock!
    assert float(out.loc["AMD", "peer_sent_1d"]) == pytest.approx(1.0)
    assert int(out.loc["AMD", "peer_news_count_1d"]) == 10
    assert int(out.loc["AMD", "peer_reg_alert_1d"]) == 0

    # NVDA receives AMD's -0.5 shock (2 articles, 1 reg alert), NOT its own +1.0!
    assert float(out.loc["NVDA", "peer_sent_1d"]) == pytest.approx(-0.5)
    assert int(out.loc["NVDA", "peer_news_count_1d"]) == 2
    assert int(out.loc["NVDA", "peer_reg_alert_1d"]) == 1

    # XOM has no other energy peer in this sample -> has_peer_news=False, 0.0!
    assert bool(out.loc["XOM", "has_peer_news"]) is False
    assert float(out.loc["XOM", "peer_sent_1d"]) == pytest.approx(0.0)

"""End-to-End Offline Pipeline Integration & Branch-Coverage Tests for Master v10 Dual Datasets."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mars_titan.data.dual_complete_datasets_v10 import build_two_complete_datasets_v10
from mars_titan.data.hierarchical_news_sector_engine_v10 import (
    CANONICAL_SECTORS,
    map_cn_industry_to_sector,
    map_us_sic_to_sector,
)
from mars_titan.data.master_multimodal_fusion_v10_sota import (
    build_century_pre2000_panel_v10,
    build_master_v10_modern_dataset,
)
from mars_titan.data.multimodal_gap_filler_v8_sota import load_master_multimodal_v8_bundle


def _wpq(df: pd.DataFrame, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), dst, compression="zstd")


def _seed_synthetic_v9_and_lake(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create minimal but complete US + CN Master v9 + Lake v10 + prepared-v3.1 fixtures."""
    v9_dir = tmp_path / "master_v9"
    lake_dir = tmp_path / "lake_v10"
    prep_dir = tmp_path / "prepared"

    rng = np.random.default_rng(31415)
    # 60 business days in 2023 (< 2024!)
    dates_mod = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2023-01-03", periods=60)]
    ep_ref = datetime.date(1970, 1, 1)
    epochs_mod = np.array(
        [(datetime.date.fromisoformat(d) - ep_ref).days for d in dates_mod], dtype=np.int32
    )

    # Shared policy / EMV / GPR / Shiller / FRED / CRSP tables
    pol_dir = lake_dir / "hierarchical_news_sector" / "government_policy_emv"
    avail_dates = [f"{y}-{m:02d}-01" for y in range(1998, 2024) for m in range(1, 13)]
    n_m = len(avail_dates)
    _wpq(
        pd.DataFrame(
            {
                "available_from_date": avail_dates,
                "monetary_policy": rng.uniform(50, 200, n_m),
                "fiscal_policy": rng.uniform(50, 200, n_m),
                "trade_policy": rng.uniform(50, 200, n_m),
                "regulation": rng.uniform(50, 200, n_m),
            }
        ),
        pol_dir / "us_categorical_epu_1985.parquet",
    )
    _wpq(
        pd.DataFrame(
            {
                "available_from_date": avail_dates,
                "inflation_emv": rng.uniform(1, 10, n_m),
                "interest_rates_emv": rng.uniform(1, 10, n_m),
                "policy_related_emv": rng.uniform(1, 10, n_m),
            }
        ),
        pol_dir / "us_emv_45cat_1985.parquet",
    )
    _wpq(
        pd.DataFrame(
            {
                "available_from_date": avail_dates,
                "cn_mainland_epu": rng.uniform(50, 300, n_m),
                "cn_trade_policy_unc": rng.uniform(20, 250, n_m),
            }
        ),
        pol_dir / "cn_mainland_epu_1949.parquet",
    )
    _wpq(
        pd.DataFrame(
            {"available_from_date": avail_dates, "gepu_current": rng.uniform(80, 250, n_m)}
        ),
        pol_dir / "global_epu_1997.parquet",
    )

    # Century macro / GPR / CRSP 1926+
    cent_us = lake_dir / "century_pre2000" / "US"
    pre_dates_us = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("1999-08-02", periods=65)]
    _wpq(
        pd.DataFrame(
            {
                "date": pre_dates_us + dates_mod,
                "GPRD": rng.uniform(60, 180, len(pre_dates_us) + len(dates_mod)),
            }
        ),
        cent_us / "century_news_1900" / "gpr_daily_1985.parquet",
    )
    crsp_cols = {
        f"Ind{i:02d}": rng.normal(0.0005, 0.015, len(pre_dates_us) + len(dates_mod))
        for i in range(15)
    }
    crsp_df = pd.DataFrame({"date": pre_dates_us + dates_mod, **crsp_cols})
    _wpq(crsp_df, cent_us / "crsp_portfolios_1926" / "ind49_daily_1926.parquet")
    _wpq(crsp_df, cent_us / "crsp_portfolios_1926" / "port25_5x5_daily_1926.parquet")
    _wpq(
        pd.DataFrame(
            {
                "date": [f"{y}-{m:02d}" for y in range(1998, 2024) for m in range(1, 13)],
                "cape": rng.uniform(15, 35, n_m),
            }
        ),
        cent_us / "century_macro_1871" / "shiller_ie_data_1871.parquet",
    )
    _wpq(
        pd.DataFrame(
            {
                "date": pre_dates_us + dates_mod,
                "value": rng.uniform(3.0, 6.0, len(pre_dates_us) + len(dates_mod)),
            }
        ),
        cent_us / "century_macro_1871" / "fred_AAA.parquet",
    )
    _wpq(
        pd.DataFrame(
            {
                "date": pre_dates_us + dates_mod,
                "value": rng.uniform(5.0, 8.0, len(pre_dates_us) + len(dates_mod)),
            }
        ),
        cent_us / "century_macro_1871" / "fred_BAA.parquet",
    )

    for mkt in ("US", "CN"):
        tickers = [f"{mkt}{i:03d}" for i in range(18)]
        n_a = len(tickers)
        t_len = len(dates_mod)

        # Sector taxonomy
        tax_df = pd.DataFrame(
            {"ticker": tickers, "sector": [CANONICAL_SECTORS[i % 6] for i in range(n_a)]}
        )
        _wpq(
            tax_df,
            lake_dir
            / "hierarchical_news_sector"
            / "sector_taxonomy"
            / f"{mkt.lower()}_sector_taxonomy_{n_a}.parquet",
        )

        # Prepared daily prices + 1d intraday microstructure
        micro_rows = []
        for tk in tickers:
            closes = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, t_len)))
            _wpq(
                pd.DataFrame({"session": dates_mod, "close": closes}),
                prep_dir / mkt / tk / "prices.parquet",
            )
            for idx_d, ds in enumerate(dates_mod):
                micro_rows.append(
                    {
                        "ticker": tk,
                        "session_date": ds,
                        "open": float(closes[idx_d] * 0.995),
                        "high": float(closes[idx_d] * 1.01),
                        "low": float(closes[idx_d] * 0.99),
                        "close": float(closes[idx_d]),
                        "volume": float(rng.uniform(1e5, 5e5)),
                        "has_intraday": True,
                        "rv_5m": float(rng.uniform(0.005, 0.04)),
                        "intraday_skew_5m": float(rng.normal(0.0, 0.5)),
                        "open_30m_ret": float(rng.normal(0.0, 0.01)),
                        "close_30m_ret": float(rng.normal(0.0, 0.01)),
                        "vwap_close_spread": float(rng.normal(0.0, 0.005)),
                        "ext_volume_share": float(rng.uniform(0.0, 0.2)),
                        "intraday_hl_log_range": float(rng.uniform(0.005, 0.05)),
                    }
                )
        _wpq(pd.DataFrame(micro_rows), lake_dir / mkt / "1d" / "2023.parquet")

        # Financial news fixtures
        if mkt == "US":
            _wpq(
                pd.DataFrame(
                    {
                        "ticker": [tickers[i % n_a] for i in range(40)],
                        "effective_session_date": [dates_mod[i % t_len] for i in range(40)],
                        "title": [
                            "Q3 earnings beat upgrade SEC probe merger chip launch"
                            if i % 2 == 0
                            else "Analyst downgrade lawsuit investigation"
                            for i in range(40)
                        ],
                        "lexicon_sentiment": [0.8 if i % 2 == 0 else -0.7 for i in range(40)],
                    }
                ),
                lake_dir / "financial_news" / "US" / "fnspid_news" / "2023.parquet",
            )
            _wpq(
                pd.DataFrame(
                    {
                        "ticker": [tickers[0], tickers[1]],
                        "effective_session_date": [dates_mod[5], dates_mod[10]],
                        "lexicon_sentiment": [0.5, -0.3],
                    }
                ),
                lake_dir
                / "financial_news"
                / "US"
                / "earnings_transcripts"
                / "sp500_earnings_transcripts.parquet",
            )
            _wpq(
                pd.DataFrame(
                    {
                        "effective_session_date": [dates_mod[3], dates_mod[8]],
                        "Headline": [
                            "Fed rate cut boosts semiconductor cloud stocks",
                            "Bank regulation probe",
                        ],
                        "lexicon_sentiment": [0.6, -0.5],
                    }
                ),
                lake_dir
                / "financial_news"
                / "US"
                / "institutional_wires"
                / "bloomberg_2006_2013.parquet",
            )
            # Pre-2000 US equities + 1992-1999 1d_micro
            eq_rows = []
            for tk in tickers[:10]:
                c = 20.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, len(pre_dates_us))))
                for idx_p, ds in enumerate(pre_dates_us):
                    eq_rows.append(
                        {
                            "ticker": tk,
                            "session_date": ds,
                            "adj_close": float(c[idx_p]),
                            "raw_rth_close": float(c[idx_p]),
                        }
                    )
            _wpq(
                pd.DataFrame(eq_rows),
                cent_us / "century_daily_1962_1999" / "all_us_pre2000_daily.parquet",
            )
            _wpq(
                pd.DataFrame(eq_rows), cent_us / "intraday_1992_1999" / "1d_micro" / "1999.parquet"
            )
        else:
            _wpq(
                pd.DataFrame(
                    {
                        "ticker": [tickers[i % n_a] for i in range(30)],
                        "effective_session_date": [dates_mod[i % t_len] for i in range(30)],
                        "title": ["业绩预增买入评级中标半导体芯片" for _ in range(30)],
                        "lexicon_sentiment": [0.7 for _ in range(30)],
                    }
                ),
                lake_dir
                / "financial_news"
                / "CN"
                / "cn_broker_research"
                / "eastmoney_broker_reports_810.parquet",
            )
            _wpq(
                pd.DataFrame(
                    {
                        "effective_session_date": [dates_mod[2], dates_mod[9]],
                        "text": ["央行降准利好银行和科技股", "医药集采政策监管"],
                        "lexicon_sentiment": [0.8, -0.4],
                    }
                ),
                lake_dir / "financial_news" / "CN" / "cn_wire_news" / "jevm_cls_jinshi_all.parquet",
            )
            # Pre-2006 CN equities
            pre_dates_cn = [
                d.strftime("%Y-%m-%d") for d in pd.bdate_range("2005-08-01", periods=65)
            ]
            eq_cn = []
            for tk in tickers:
                c = 15.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, len(pre_dates_cn))))
                for idx_p, ds in enumerate(pre_dates_cn):
                    eq_cn.append({"ticker": tk, "session_date": ds, "adj_close": float(c[idx_p])})
            _wpq(
                pd.DataFrame(eq_cn),
                lake_dir
                / "century_pre2000"
                / "CN"
                / "century_daily_1990_2005"
                / "all_cn_pre2006_daily.parquet",
            )

        # Master v9 base tensors
        d9 = v9_dir / mkt
        d9.mkdir(parents=True, exist_ok=True)
        np.save(
            d9 / "charts_v8_features.npy", rng.normal(0, 1, (t_len, n_a, 16)).astype(np.float32)
        )
        np.save(
            d9 / "fundamentals_v8_features.npy",
            rng.normal(0, 1, (t_len, n_a, 12)).astype(np.float32),
        )
        np.save(d9 / "news_v8_features.npy", rng.normal(0, 1, (t_len, n_a, 8)).astype(np.float32))
        np.save(
            d9 / "macro_v8_regime_features.npy", rng.normal(0, 1, (t_len, 44)).astype(np.float32)
        )
        np.save(d9 / "modality_observed_masks_v8.npy", np.ones((t_len, n_a, 5), dtype=np.uint8))
        np.save(d9 / "fundamental_staleness_days_v8.npy", np.zeros((t_len, n_a), dtype=np.float32))
        np.save(
            d9 / "daily_v9_regime_features.npy", rng.normal(0, 1, (t_len, 5)).astype(np.float32)
        )
        np.save(
            d9 / "daily_v9_asset_features.npy", rng.normal(0, 1, (t_len, n_a, 4)).astype(np.float32)
        )
        np.savez(
            d9 / f"universe_index_{mkt}.npz",
            session_epochs=epochs_mod,
            session_dates=np.array(dates_mod),
            tickers=np.array(tickers),
        )
        v9_man = {
            "schema_version": "master_multimodal_v9_sota_v1",
            "market": mkt,
            "dataset_sha256": f"v9_sha_{mkt}",
            "max_epoch_day": int(epochs_mod[-1]),
            "max_date": dates_mod[-1],
            "t_sessions": t_len,
            "n_assets": n_a,
            "gates_passed": True,
            "duplicate_column_name_count": 0,
            "chart_feature_names": [f"c{i}" for i in range(16)],
            "fundamental_feature_names": [f"f{i}" for i in range(12)],
            "news_feature_names": [f"n{i}" for i in range(8)],
            "macro_regime_feature_names": [f"m{i}" for i in range(44)],
            "daily_v9_regime_feature_names": [f"r{i}" for i in range(5)],
            "daily_v9_asset_feature_names": [f"a{i}" for i in range(4)],
            "daily_v9_regime_n_features": 5,
            "daily_v9_asset_n_features": 4,
            "files": {
                "charts_v8": "charts_v8_features.npy",
                "fundamentals_v8": "fundamentals_v8_features.npy",
                "news_v8": "news_v8_features.npy",
                "macro_v8_regime": "macro_v8_regime_features.npy",
                "modality_observed_masks": "modality_observed_masks_v8.npy",
                "fundamental_staleness_days": "fundamental_staleness_days_v8.npy",
                "universe_index": f"universe_index_{mkt}.npz",
                "daily_v9_regime": "daily_v9_regime_features.npy",
                "daily_v9_asset": "daily_v9_asset_features.npy",
            },
        }
        (d9 / f"master_v8_manifest_{mkt}.json").write_text(json.dumps(v9_man), encoding="utf-8")

    return v9_dir, lake_dir, prep_dir


@pytest.mark.parametrize("mkt", ["US", "CN"])
def test_e2e_v10_modern_century_and_dual_packager_zero_fault(tmp_path: Path, mkt: str) -> None:
    v9_dir, lake_dir, prep_dir = _seed_synthetic_v9_and_lake(tmp_path)
    out_v10 = tmp_path / "v10_out"
    out_cent = tmp_path / "cent_out"
    out_mod = tmp_path / "dataset_moderno"
    out_cont = tmp_path / "dataset_continuo"

    m_man = build_master_v10_modern_dataset(
        master_v9_dir=v9_dir,
        lake_v10_dir=lake_dir,
        prepared_root=prep_dir,
        out_v10_dir=out_v10,
        market=mkt,
    )
    assert m_man["gates_passed"] is True
    assert m_man["v10_audit"]["nan_inf_count"] == 0
    assert m_man["v10_audit"]["wall_clips_at_8"] == 0
    assert m_man["v10_audit"]["intraday_microstructure_coverage_pct"] == 100.0
    assert m_man["v10_audit"]["v10_news_stats"]["total_events_ingested_pre2024"] > 0

    c_man = build_century_pre2000_panel_v10(
        lake_v10_dir=lake_dir,
        out_century_dir=out_cent,
        market=mkt,
    )
    assert c_man["sessions"] > 40
    assert c_man["max_date"] < ("2000-01-01" if mkt == "US" else "2006-01-01")

    rep = build_two_complete_datasets_v10(
        v10_dir=out_v10,
        century_dir=out_cent,
        lake_dir=lake_dir,
        out_modern_dir=out_mod,
        out_continuous_dir=out_cont,
        markets=(mkt,),
    )
    # Continuous unbroken daily merged parquet spans pre-2000 right through 2023!
    cdm = rep["dataset_2_continuo_1926_2023"]["markets"][mkt]["continuous_daily_merged"]
    assert cdm["rows"] > 1000
    assert cdm["min_date"] < ("2000-01-01" if mkt == "US" else "2006-01-01")
    assert cdm["max_date"] >= "2023-01-03" and cdm["max_date"] < "2024-01-01"

    # Both permanent datasets load cleanly through the fail-closed production loader!
    b_mod = load_master_multimodal_v8_bundle(out_mod, market=mkt)
    b_cont = load_master_multimodal_v8_bundle(out_cont, market=mkt)
    assert b_mod["schema_version"] == "master_multimodal_v10_sota_v1"
    assert b_mod["continuous_century_extension_path"] is None
    assert b_cont["continuous_century_extension_path"] is not None


def test_sector_mappers_cover_all_us_etf_sic_and_cn_branches() -> None:
    # Exercise EVERY ETF sub-tag + EVERY major US SIC range + EVERY CN industry family
    us_cases = [
        ("0", "", "etf_etn_fund", "US Treasury Bond ETF", "etf_fund_other", "etf_bond_rates"),
        ("0", "", "etf_etn_fund", "SPDR Gold Trust", "etf_fund_other", "etf_commodity_alt"),
        ("0", "", "etf_etn_fund", "ProShares Ultra 3x VIX", "etf_fund_other", "etf_leveraged_vol"),
        (
            "0",
            "",
            "etf_etn_fund",
            "Semiconductor AI Cloud ETF",
            "etf_fund_other",
            "etf_sector_tech",
        ),
        (
            "0",
            "",
            "etf_etn_fund",
            "Biotech Healthcare ETF",
            "etf_fund_other",
            "etf_sector_healthcare",
        ),
        ("0", "", "etf_etn_fund", "Energy Oil Gas ETF", "etf_fund_other", "etf_sector_energy"),
        (
            "0",
            "",
            "etf_etn_fund",
            "Regional Bank Financial ETF",
            "etf_fund_other",
            "etf_sector_financials",
        ),
        ("0", "", "etf_etn_fund", "Real Estate REIT ETF", "etf_fund_other", "etf_sector_reit"),
        ("0", "", "etf_etn_fund", "S&P 500 Broad Market ETF", "etf_fund_other", "etf_broad_equity"),
        ("3674", "SEMICONDUCTORS", "operating", "NVIDIA", "technology_semis", "sic_3674"),
        ("2834", "PHARMA", "operating", "Pfizer", "healthcare_biotech", "sic_2834"),
        ("1311", "CRUDE OIL", "operating", "Exxon", "energy", "sic_1311"),
        ("6021", "NATIONAL BANK", "operating", "JPM", "financials", "sic_6021"),
        ("6798", "REIT", "operating", "Prologis", "real_estate", "sic_6798"),
        ("4911", "ELECTRIC SERVICES", "operating", "NextEra", "utilities", "sic_4911"),
        ("4813", "TELECOM", "operating", "AT&T", "comm_services", "sic_4813"),
        ("2086", "BEVERAGES", "operating", "Coca-Cola", "consumer_staples", "sic_2086"),
        ("3711", "MOTOR VEHICLES", "operating", "Ford", "consumer_discretionary", "sic_3711"),
        ("1040", "GOLD ORES", "operating", "Newmont", "materials_chemicals", "sic_1040"),
        ("3721", "AIRCRAFT", "operating", "Boeing", "industrials_defense", "sic_3721"),
    ]
    for sic, desc, ecls, name, exp_s, _ in us_cases:
        sec, _ = map_us_sic_to_sector(sic, desc, ecls, name)
        assert sec == exp_s, (sic, name, sec, exp_s)

    cn_cases = [
        ("半导体", "technology_semis"),
        ("银行", "financials"),
        ("生物医药", "healthcare_biotech"),
        ("煤炭石油", "energy"),
        ("国防军工", "industrials_defense"),
        ("汽车家电", "consumer_discretionary"),
        ("酿酒食品", "consumer_staples"),
        ("钢铁化工", "materials_chemicals"),
        ("电力燃气", "utilities"),
        ("房地产", "real_estate"),
        ("通信传媒", "comm_services"),
    ]
    for raw_ind, exp_s in cn_cases:
        sec, _ = map_cn_industry_to_sector(em2016=raw_ind, csrc=raw_ind)
        assert sec == exp_s, (raw_ind, sec, exp_s)

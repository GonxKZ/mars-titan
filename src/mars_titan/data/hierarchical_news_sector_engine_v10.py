"""3-Level Hierarchical News, Government-Policy & Sector-Spillover Engine (v10).

Implements SOTA hierarchical financial news & policy propagation grounded in:
- Baker, Bloom & Davis (QJE / NBER): Categorical EPU (12 government policy domains),
  45-category Newspaper Equity Market Volatility (EMV) Trackers, China Mainland EPU
  (1949-2026) & China Trade Policy Uncertainty (TPU 2000-2026).
- Hierarchical Graph Attention / Dynamic Sector-Spillover GNNs (HATS, THGNN, FinKG):
  propagating news across 3 explicit semantic levels:
    Level 1: Government / Central Bank / Geopolitics / Macro Policy Shocks
             propagated via strictly causal trailing 252-day sector betas.
    Level 2: Official Sector / Industry Taxonomy (12 canonical sectors across all
             4,213 US & 810 CN stocks) + Leave-One-Out Peer News Spillover +
             Sector-Tagged Wire Headlines (Bloomberg/Reuters/FNSPID/CLS/Jinshi).
    Level 3: Firm-Specific Categorized Events (8 orthogonal event categories) with
             strict point-in-time after-hours causal alignment and zero synthetic fill.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from mars_titan.data.multiframe_market_harvester_v10 import load_universe_tickers

SCHEMA_VERSION = "hierarchical_news_sector_v10_0"
USER_AGENT = "Mozilla/5.0"

CANONICAL_SECTORS: tuple[str, ...] = (
    "technology_semis",
    "financials",
    "healthcare_biotech",
    "energy",
    "industrials_defense",
    "consumer_discretionary",
    "consumer_staples",
    "materials_chemicals",
    "utilities",
    "real_estate",
    "comm_services",
    "etf_fund_other",
)
SECTOR_TO_ID: dict[str, int] = {s: i for i, s in enumerate(CANONICAL_SECTORS)}

EVENT_CATEGORIES: tuple[str, ...] = (
    "earnings_guidance",
    "analyst_rating",
    "mna_restructuring",
    "product_tech_contract",
    "regulatory_legal_probe",
    "capital_return",
    "exec_governance",
    "macro_policy_sector",
)

POLICY_CHANNELS: tuple[str, ...] = (
    "monetary_central_bank",
    "fiscal_tax_budget",
    "trade_tariff_sanction",
    "regulation_antitrust",
    "geopolitics_defense",
    "energy_climate_policy",
)

POLICY_URLS: dict[str, str] = {
    "us_categorical_epu_1985": "https://www.policyuncertainty.com/media/Categorical_EPU_Data.xlsx",
    "us_emv_45cat_1985": "https://www.policyuncertainty.com/media/EMV_Data.xlsx",
    "us_monetary_policy_unc": "https://www.policyuncertainty.com/media/US_MPU_Monthly.xlsx",
    "cn_mainland_epu_1949": "https://www.policyuncertainty.com/media/China_Mainland_Paper_EPU.xlsx",
    "global_epu_1997": "https://www.policyuncertainty.com/media/Global_Policy_Uncertainty_Data.xlsx",
}

# Event & Government-Policy keyword matchers (EN + ZH, transparent & zero-hallucination)
_EVENT_PATTERNS: dict[str, re.Pattern[str]] = {
    "earnings_guidance": re.compile(
        r"(earnings|eps|revenue|quarter|q[1-4]|guidance|outlook|forecast|beat|miss|profit|results|"
        r"业绩|财报|净利润|营收|预增|预亏|季报|年报|超预期)",
        re.I,
    ),
    "analyst_rating": re.compile(
        r"(upgrade|downgrade|price target|overweight|underweight|outperform|buy rating|sell rating|"
        r"analyst|morgan stanley|goldman|jpmorgan|买入|增持|推荐|评级|目标价|研报)",
        re.I,
    ),
    "mna_restructuring": re.compile(
        r"(acquir|acquisition|merger|buyout|takeover|spin[- ]?off|divest|restructur|bankrupt|"
        r"并购|收购|重组|兼并|剥离|借壳|破产)",
        re.I,
    ),
    "product_tech_contract": re.compile(
        r"(launch|fda|approv|patent|contract|chip|ai |gpu|cloud|drug|trial|phase [123]|order|"
        r"发布|获批|临床|专利|中标|订单|芯片|大模型|人工智能|新品)",
        re.I,
    ),
    "regulatory_legal_probe": re.compile(
        r"(sec |ftc |doj |antitrust|lawsuit|sued|probe|investig|fine|penalt|tariff|sanction|ban|"
        r"recall|subpoena|立案|调查|处罚|监管|诉讼|反垄断|制裁|关税|禁令|召回)",
        re.I,
    ),
    "capital_return": re.compile(
        r"(dividend|buyback|repurchase|split|offering|ipo|bond|debt|refinanc|"
        r"分红|派息|回购|增发|配股|发债|融资|减持)",
        re.I,
    ),
    "exec_governance": re.compile(
        r"(ceo|cfo|chief executive|board|resign|step down|appoint|insider|activist|"
        r"董事长|总经理|辞职|任命|高管|实控人)",
        re.I,
    ),
}

_POLICY_PATTERNS: dict[str, re.Pattern[str]] = {
    "monetary_central_bank": re.compile(
        r"(fed |federal reserve|fomc|powell|interest rate|rate cut|rate hike|quantitative|"
        r"ecb|boj|pboc|central bank|央行|降准|降息|利率|货币政策|流动性|美联储)",
        re.I,
    ),
    "fiscal_tax_budget": re.compile(
        r"(tax|fiscal|stimulus|budget|deficit|treasury|congress|subsid|spending bill|"
        r"财政|减税|补贴|专项债|赤字|刺激政策|国务院)",
        re.I,
    ),
    "trade_tariff_sanction": re.compile(
        r"(tariff|trade war|export control|sanction|embargo|customs|wto|import dut|entity list|"
        r"关税|贸易战|出口管制|制裁|实体清单|反倾销)",
        re.I,
    ),
    "regulation_antitrust": re.compile(
        r"(antitrust|regulator|regulation|sec rule|basel|capital requirement|privacy law|fda rule|"
        r"监管|反垄断|证监会|银保监|新规|政策收紧)",
        re.I,
    ),
    "geopolitics_defense": re.compile(
        r"(war|missile|military|nato|pentagon|defense|middle east|taiwan|ukraine|russia|iran|"
        r"战争|冲突|军事|国防|地缘|导弹|局势)",
        re.I,
    ),
    "energy_climate_policy": re.compile(
        r"(opec|crude oil|oil output|carbon|climate|clean energy|ev subsidy|pipeline|lng|"
        r"欧佩克|原油|碳中和|新能源政策|电力改革|光伏)",
        re.I,
    ),
}

_SECTOR_WIRE_PATTERNS: dict[str, re.Pattern[str]] = {
    "technology_semis": re.compile(
        r"(semiconductor|chip|chips|nvidia|ai |cloud|software|cybersecurity|saas|datacenter|"
        r"半导体|芯片|算力|软件|人工智能|消费电子|科技股)",
        re.I,
    ),
    "financials": re.compile(
        r"(bank|banks|banking|lender|insur|credit card|mortgage|broker|wall street|"
        r"银行|保险|券商|金融股|信托)",
        re.I,
    ),
    "healthcare_biotech": re.compile(
        r"(pharma|biotech|fda|clinical trial|vaccine|hospital|medicare|drugmaker|"
        r"医药|生物|创新药|医疗|医保|集采)",
        re.I,
    ),
    "energy": re.compile(
        r"(oil|gas|opec|refiner|drilling|shale|petroleum|lng|crude|energy sector|"
        r"石油|原油|煤炭|天然气|油气|能源)",
        re.I,
    ),
    "industrials_defense": re.compile(
        r"(aerospace|defense|airline|freight|railroad|machinery|manufacturing|shipping|boeing|"
        r"军工|航空|航运|机械|基建|制造|物流)",
        re.I,
    ),
    "consumer_discretionary": re.compile(
        r"(automaker|electric vehicle|ev |retail|restaurant|hotel|travel|ecommerce|luxury|"
        r"汽车|新能源车|零售|电商|旅游|家电|消费)",
        re.I,
    ),
    "consumer_staples": re.compile(
        r"(grocery|beverage|food|tobacco|household|supermarket|alcohol|baijiu|"
        r"白酒|食品|饮料|农林牧渔|猪肉|乳业)",
        re.I,
    ),
    "materials_chemicals": re.compile(
        r"(steel|copper|lithium|gold miner|aluminum|chemical|cement|mining|rare earth|"
        r"钢铁|有色|锂矿|黄金|化工|水泥|稀土)",
        re.I,
    ),
    "utilities": re.compile(
        r"(utility|utilities|power grid|electric power|nuclear power|water utility|"
        r"电力|水电|核电|公用事业|燃气)",
        re.I,
    ),
    "real_estate": re.compile(
        r"(real estate|housing|homebuilder|reit|mortgage rate|property developer|"
        r"房地产|楼市|房企|物业|按揭)",
        re.I,
    ),
    "comm_services": re.compile(
        r"(telecom|wireless|5g|streaming|social media|advertising|gaming|broadcast|"
        r"通信|电信|传媒|游戏|互联网平台)",
        re.I,
    ),
}


def map_us_sic_to_sector(
    sic_code: str | int | None,
    sic_desc: str = "",
    entity_class: str = "",
    name: str = "",
) -> tuple[str, str]:
    """Deterministically map a US security (SEC SIC + entity_class) to (sector, subtag)."""
    ecls = (entity_class or "").lower()
    nm = (name or "").lower()
    desc = (sic_desc or "").lower()

    if ecls in ("etf_etn_fund", "non_operating_etn", "cef"):
        if any(
            k in nm
            for k in (
                "bond",
                "treasury",
                "fixed income",
                "municipal",
                "aggregate",
                "tips",
                "t-bill",
                "corporate",
                "high yield",
            )
        ):
            return "etf_fund_other", "etf_bond_rates"
        if any(
            k in nm
            for k in ("gold", "silver", "commodity", "oil", "crude", "uranium", "bitcoin", "crypto")
        ):
            return "etf_fund_other", "etf_commodity_alt"
        if any(k in nm for k in ("2x", "3x", "ultra", "short", "inverse", "vix", "volatility")):
            return "etf_fund_other", "etf_leveraged_vol"
        if any(
            k in nm
            for k in ("tech", "semiconductor", "software", "cloud", "cyber", "nasdaq", "ai ")
        ):
            return "etf_fund_other", "etf_sector_tech"
        if any(
            k in nm
            for k in (
                "health",
                "biotech",
                "pharma",
                "energy",
                "bank",
                "financial",
                "real estate",
                "reit",
                "utility",
            )
        ):
            return "etf_fund_other", "etf_sector_other"
        if any(
            k in nm
            for k in (
                "emerging",
                "china",
                "japan",
                "europe",
                "msci",
                "international",
                "world",
                "global",
                "eafe",
            )
        ):
            return "etf_fund_other", "etf_intl"
        return "etf_fund_other", "etf_equity_broad"

    sic = 0
    try:
        sic = int(str(sic_code or "").strip())
    except ValueError:
        sic = 0

    # Official SEC SIC -> 11 GICS-aligned canonical sectors
    if 1300 <= sic <= 1399 or 2900 <= sic <= 2999 or sic in (1220, 1221, 4610, 5171, 5172):
        return "energy", f"sic_{sic}"
    if (
        1000 <= sic <= 1499
        or 2600 <= sic <= 2699
        or (2800 <= sic <= 2829)
        or (2850 <= sic <= 2899)
        or 3200 <= sic <= 3399
    ):
        return "materials_chemicals", f"sic_{sic}"
    if (
        (2830 <= sic <= 2836)
        or (3826 <= sic <= 3851)
        or (8000 <= sic <= 8099)
        or sic in (5047, 5122, 5912)
    ):
        return "healthcare_biotech", f"sic_{sic}"
    if (
        (3570 <= sic <= 3579)
        or (3660 <= sic <= 3699)
        or (3812 <= sic <= 3825)
        or (7370 <= sic <= 7379)
    ):
        return "technology_semis", f"sic_{sic}"
    if (4800 <= sic <= 4899) or (7800 <= sic <= 7841) or (2711 <= sic <= 2741) or sic == 7311:
        return "comm_services", f"sic_{sic}"
    if 4900 <= sic <= 4999:
        return "utilities", f"sic_{sic}"
    if (
        sic in (6500, 6510, 6512, 6513, 6519, 6531, 6532, 6552, 6798)
        or "real estate" in desc
        or "reit" in nm
    ):
        return "real_estate", f"sic_{sic}"
    if 6000 <= sic <= 6799:
        return "financials", f"sic_{sic}"
    if (
        (100 <= sic <= 999)
        or (2000 <= sic <= 2199)
        or (2840 <= sic <= 2844)
        or sic in (5140, 5141, 5400, 5411, 5412)
    ):
        return "consumer_staples", f"sic_{sic}"
    if (
        (2200 <= sic <= 2399)
        or (2500 <= sic <= 2599)
        or (3710 <= sic <= 3716)
        or (5200 <= sic <= 5999)
        or (7000 <= sic <= 7299)
        or (7900 <= sic <= 7999)
    ):
        return "consumer_discretionary", f"sic_{sic}"
    if (
        (1500 <= sic <= 1799)
        or (3400 <= sic <= 3799)
        or (4000 <= sic <= 4799)
        or (5000 <= sic <= 5199)
        or (7300 <= sic <= 8999)
    ):
        return "industrials_defense", f"sic_{sic}"

    # Fallback on description/name keywords if SIC was absent
    combo = f"{desc} {nm}"
    for sec, pat in _SECTOR_WIRE_PATTERNS.items():
        if pat.search(combo):
            return sec, "name_fallback"
    return "etf_fund_other", "unclassified"


def map_cn_industry_to_sector(em2016: str = "", csrc: str = "") -> tuple[str, str]:
    """Deterministically map official Eastmoney EM2016 / CSRC CN industry to canonical sector."""
    txt = f"{em2016 or ''} {csrc or ''}"
    if any(k in txt for k in ("电子", "半导体", "计算机", "软件", "信息技术", "光学", "芯片")):
        return "technology_semis", em2016 or csrc
    if any(k in txt for k in ("银行", "保险", "证券", "金融", "多元金融", "信托")):
        return "financials", em2016 or csrc
    if any(k in txt for k in ("医药", "医疗", "生物", "制药", "卫生")):
        return "healthcare_biotech", em2016 or csrc
    if any(k in txt for k in ("石油", "煤炭", "天然气", "油气", "采掘", "能源")):
        return "energy", em2016 or csrc
    if any(k in txt for k in ("食品", "饮料", "白酒", "酿酒", "农林牧渔", "乳业", "烟草", "日化")):
        return "consumer_staples", em2016 or csrc
    if any(
        k in txt
        for k in (
            "汽车",
            "家电",
            "纺织",
            "服装",
            "商贸",
            "零售",
            "旅游",
            "酒店",
            "餐饮",
            "家居",
            "轻工",
        )
    ):
        return "consumer_discretionary", em2016 or csrc
    if any(
        k in txt
        for k in ("化工", "化学", "有色", "钢铁", "金属", "建材", "水泥", "造纸", "矿", "稀土")
    ):
        return "materials_chemicals", em2016 or csrc
    if any(k in txt for k in ("电力", "水务", "燃气", "公用事业", "环保")):
        return "utilities", em2016 or csrc
    if any(k in txt for k in ("房地产", "地产", "园区开发")):
        return "real_estate", em2016 or csrc
    if any(k in txt for k in ("通信", "电信", "传媒", "文化", "广播", "互联网")):
        return "comm_services", em2016 or csrc
    if any(
        k in txt
        for k in (
            "机械",
            "设备",
            "军工",
            "国防",
            "航空",
            "航天",
            "交通",
            "运输",
            "航运",
            "港口",
            "建筑",
            "工程",
            "电气",
            "电力设备",
            "光伏",
            "电池",
            "风电",
        )
    ):
        return "industrials_defense", em2016 or csrc
    return "industrials_defense", em2016 or csrc or "cn_other"


def classify_headline_multilevel(text: str) -> dict[str, Any]:
    """Classify any EN/ZH headline into event category, government policy channel,
    and target sector tags (for macro/government -> sector propagation).
    """
    s = str(text or "")
    events = [k for k, p in _EVENT_PATTERNS.items() if p.search(s)]
    policies = [k for k, p in _POLICY_PATTERNS.items() if p.search(s)]
    sectors = [k for k, p in _SECTOR_WIRE_PATTERNS.items() if p.search(s)]
    primary_event = (
        events[0] if events else ("macro_policy_sector" if (policies or sectors) else "other")
    )
    return {
        "primary_event": primary_event,
        "events": events,
        "policies": policies,
        "sectors": sectors,
        "is_government_policy": bool(policies),
        "is_sector_wire": bool(sectors),
    }


def compute_leave_one_out_sector_spillover(
    firm_daily_news: pd.DataFrame,
    ticker_to_sector: dict[str, str],
) -> pd.DataFrame:
    """Compute STRICTLY CAUSAL Leave-One-Out Sector Peer News Spillover.

    For every stock i on session date t:
      - `peer_sent_1d(i, t)` = mean sentiment of ALL OTHER stocks j != i in the same sector S(i)
      - `peer_news_count_1d(i, t)` = total articles hitting OTHER stocks j != i in S(i)
      - `peer_reg_alert_1d(i, t)` = regulatory/legal alerts hitting peers j != i in S(i)
    Guarantees ZERO self-leakage and ZERO cross-sector contamination!
    """
    required = {"ticker", "effective_session_date", "sentiment", "n_articles"}
    missing = required - set(firm_daily_news.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if firm_daily_news.empty:
        return pd.DataFrame(
            columns=[
                "ticker",
                "effective_session_date",
                "sector",
                "peer_sent_1d",
                "peer_news_count_1d",
                "peer_reg_alert_1d",
                "has_peer_news",
            ]
        )

    df = firm_daily_news.copy()
    df["sector"] = df["ticker"].map(lambda t: ticker_to_sector.get(t, "etf_fund_other"))
    if "n_reg_alerts" not in df.columns:
        df["n_reg_alerts"] = 0
    df["_sent_w"] = df["sentiment"].to_numpy(dtype=np.float64) * df["n_articles"].to_numpy(
        dtype=np.float64
    )

    sec_tot = df.groupby(["sector", "effective_session_date"], as_index=False).agg(
        _sec_sent_w=("_sent_w", "sum"),
        _sec_n=("n_articles", "sum"),
        _sec_reg=("n_reg_alerts", "sum"),
    )
    m = df.merge(sec_tot, on=["sector", "effective_session_date"], how="left")
    peer_n = np.maximum(
        0.0, m["_sec_n"].to_numpy(dtype=np.float64) - m["n_articles"].to_numpy(dtype=np.float64)
    )
    peer_sw = m["_sec_sent_w"].to_numpy(dtype=np.float64) - m["_sent_w"].to_numpy(dtype=np.float64)
    peer_reg = np.maximum(
        0.0, m["_sec_reg"].to_numpy(dtype=np.float64) - m["n_reg_alerts"].to_numpy(dtype=np.float64)
    )

    m["peer_news_count_1d"] = peer_n.astype(np.int32)
    m["peer_sent_1d"] = np.where(
        peer_n > 0.0, peer_sw / np.where(peer_n > 0.0, peer_n, 1.0), 0.0
    ).astype(np.float32)
    m["peer_reg_alert_1d"] = peer_reg.astype(np.int32)
    m["has_peer_news"] = peer_n > 0.0
    return m[
        [
            "ticker",
            "effective_session_date",
            "sector",
            "peer_sent_1d",
            "peer_news_count_1d",
            "peer_reg_alert_1d",
            "has_peer_news",
        ]
    ]


def _http_get(url: str, timeout: int = 30, retries: int = 3) -> bytes | None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404, 410):
                return None
        except Exception:  # noqa: BLE001
            pass
        if attempt + 1 < retries:
            time.sleep(1.2 * (attempt + 1))
    return None


def _atomic_parquet(df: pd.DataFrame, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
    os.replace(tmp, dst)


def _lag_ym_by_1_month(year: int, month: int) -> str:
    """Strict 1-month publication lag for monthly indices (zero intra-month leakage!)."""
    if month == 12:
        return f"{year + 1:04d}-01-01"
    return f"{year:04d}-{month + 1:02d}-01"


def harvest_government_policy_and_emv(out_dir: Path, skip_existing: bool = True) -> dict[str, Any]:
    """Download & strictly lag all 5 official Baker-Bloom-Davis Government Policy,
    45-Category Newspaper EMV, China Mainland EPU (1949-2026) & Trade Policy Uncertainty tables.
    """
    pol_dir = out_dir / "government_policy_emv"
    pol_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {}

    for name, url in POLICY_URLS.items():
        dst = pol_dir / f"{name}.parquet"
        if skip_existing and dst.exists():
            stats[name] = {"rows": int(pq.read_metadata(dst).num_rows), "cached": True}
            continue
        raw = _http_get(url, timeout=45)
        if not raw:
            continue
        xl = pd.ExcelFile(io.BytesIO(raw))

        if name == "cn_mainland_epu_1949":
            # Parse all 4 sheets: EPU 1949-1978, EPU 1979-1999, EPU 2000+, TPU 2000+
            epu_parts = []
            tpu_df = pd.DataFrame()
            for sh in xl.sheet_names:
                sdf = xl.parse(sh)
                cols_l = [str(c).strip().lower() for c in sdf.columns]
                if len(cols_l) >= 3 and cols_l[0] == "year" and cols_l[1] == "month":
                    sub = sdf.iloc[:, :3].copy()
                    sub.columns = ["year", "month", "val"]
                    sub["year"] = pd.to_numeric(sub["year"], errors="coerce")
                    sub["month"] = pd.to_numeric(sub["month"], errors="coerce")
                    sub["val"] = pd.to_numeric(sub["val"], errors="coerce")
                    sub = sub.dropna(subset=["year", "month", "val"]).copy()
                    sub["year"] = sub["year"].astype(int)
                    sub["month"] = sub["month"].astype(int)
                    sub = sub.loc[(sub["year"] >= 1949) & (sub["month"].between(1, 12))].copy()
                    if "tpu" in sh.lower():
                        tpu_df = sub.rename(columns={"val": "cn_trade_policy_unc"})
                    else:
                        epu_parts.append(sub.rename(columns={"val": "cn_mainland_epu"}))
            df = (
                pd.concat(epu_parts, ignore_index=True)
                .drop_duplicates(subset=["year", "month"], keep="last")
                .sort_values(["year", "month"])
            )
            if not tpu_df.empty:
                df = df.merge(
                    tpu_df.drop_duplicates(subset=["year", "month"], keep="last"),
                    on=["year", "month"],
                    how="outer",
                )
            df = df.sort_values(["year", "month"]).reset_index(drop=True)
        else:
            df = xl.parse(xl.sheet_names[0])
            # Clean column names & extract numeric Year/Month rows
            rename_map = {}
            for c in df.columns:
                cl = re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")
                rename_map[c] = cl or "col"
            df = df.rename(columns=rename_map)
            if "year" not in df.columns or "month" not in df.columns:
                continue
            df["year"] = pd.to_numeric(df["year"], errors="coerce")
            df["month"] = pd.to_numeric(df["month"], errors="coerce")
            df = df.dropna(subset=["year", "month"]).copy()
            df["year"] = df["year"].astype(int)
            df["month"] = df["month"].astype(int)
            df = df.loc[(df["year"] >= 1900) & (df["month"].between(1, 12))].copy()
            for col in df.columns:
                if col not in ("year", "month"):
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            # Drop completely empty unnamed columns
            keep_cols = ["year", "month"] + [
                c for c in df.columns if c not in ("year", "month") and df[c].notna().any()
            ]
            df = df[keep_cols].sort_values(["year", "month"]).reset_index(drop=True)

        df["year_month"] = [
            f"{y:04d}-{m:02d}" for y, m in zip(df["year"], df["month"], strict=False)
        ]
        df["available_from_date"] = [
            _lag_ym_by_1_month(y, m) for y, m in zip(df["year"], df["month"], strict=False)
        ]
        df["era"] = np.where(
            df["available_from_date"] < "2000-01-01",
            "century_pre2000",
            np.where(
                df["available_from_date"] < "2024-01-01", "modern_2000_2023", "post2023_holdout"
            ),
        )
        _atomic_parquet(df, dst)
        stats[name] = {
            "rows": int(len(df)),
            "cols": len(df.columns),
            "min_ym": str(df["year_month"].min()),
            "max_ym": str(df["year_month"].max()),
        }
        print(
            f"[POLICY][OK] {name}: rows={len(df):,} cols={len(df.columns)} "
            f"{df['year_month'].min()}..{df['year_month'].max()}",
            flush=True,
        )
    return stats


def build_us_sector_taxonomy(
    prepared_root: Path,
    sec_metadata_json: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Build official 12-sector taxonomy for ALL 4,213 US tickers from SEC SIC metadata."""
    us_tickers = load_universe_tickers(prepared_root, "US")
    meta = json.loads(sec_metadata_json.read_text(encoding="utf-8")).get("tickers", {})
    rows = []
    for sym in us_tickers:
        info = meta.get(sym, {})
        sec, sub = map_us_sic_to_sector(
            sic_code=info.get("sic"),
            sic_desc=str(info.get("sic_description") or ""),
            entity_class=str(info.get("entity_class") or ""),
            name=str(info.get("name") or ""),
        )
        rows.append(
            {
                "ticker": sym,
                "market": "US",
                "sector": sec,
                "sector_id": SECTOR_TO_ID[sec],
                "subtag": sub,
                "sic": str(info.get("sic") or ""),
                "sic_description": str(info.get("sic_description") or ""),
                "entity_class": str(info.get("entity_class") or ""),
                "company_name": str(info.get("name") or ""),
            }
        )
    df = pd.DataFrame(rows)
    dst = out_dir / "sector_taxonomy" / "us_sector_taxonomy_4213.parquet"
    _atomic_parquet(df, dst)
    counts = df["sector"].value_counts().to_dict()
    print(
        f"[TAXONOMY][US] {len(df)} tickers mapped across {len(counts)} sectors: {counts}",
        flush=True,
    )
    return {"n_tickers": int(len(df)), "sector_counts": {str(k): int(v) for k, v in counts.items()}}


def build_cn_sector_taxonomy(
    prepared_root: Path,
    out_dir: Path,
    skip_existing: bool = True,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Fetch official Eastmoney EM2016 + CSRC industry for ALL 810 CN A-shares."""
    dst = out_dir / "sector_taxonomy" / "cn_sector_taxonomy_810.parquet"
    if skip_existing and dst.exists():
        df = pq.read_table(dst).to_pandas()
        counts = df["sector"].value_counts().to_dict()
        return {
            "n_tickers": int(len(df)),
            "sector_counts": {str(k): int(v) for k, v in counts.items()},
            "cached": True,
        }

    cn_tickers = load_universe_tickers(prepared_root, "CN")

    def _fetch_one(canon: str) -> dict[str, Any]:
        code = canon.split(".")[0]
        url = (
            "https://datacenter-web.eastmoney.com/api/data/v1/get"
            "?reportName=RPT_F10_BASIC_ORGINFO"
            "&columns=SECUCODE,SECURITY_CODE,SECURITY_NAME_ABBR,EM2016,INDUSTRYCSRC1"
            f"&filter=(SECURITY_CODE=%22{code}%22)"
        )
        raw = _http_get(url, timeout=15, retries=2)
        em2016, csrc, abbr = "", "", ""
        if raw:
            try:
                data = (json.loads(raw.decode("utf-8", errors="ignore")).get("result") or {}).get(
                    "data"
                ) or []
                if data:
                    em2016 = str(data[0].get("EM2016") or "")
                    csrc = str(data[0].get("INDUSTRYCSRC1") or "")
                    abbr = str(data[0].get("SECURITY_NAME_ABBR") or "")
            except Exception:  # noqa: BLE001
                pass
        sec, sub = map_cn_industry_to_sector(em2016=em2016, csrc=csrc)
        return {
            "ticker": canon,
            "market": "CN",
            "sector": sec,
            "sector_id": SECTOR_TO_ID[sec],
            "subtag": sub,
            "em2016": em2016,
            "industry_csrc": csrc,
            "company_name": abbr,
        }

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_one, sym): sym for sym in cn_tickers}
        for fut in as_completed(futs):
            rows.append(fut.result())
    df = pd.DataFrame(rows).sort_values("ticker").reset_index(drop=True)
    _atomic_parquet(df, dst)
    counts = df["sector"].value_counts().to_dict()
    matched = int((df["em2016"].str.len() > 0).sum())
    print(
        f"[TAXONOMY][CN] {len(df)} tickers ({matched} official EM2016 matched): {counts}",
        flush=True,
    )
    return {
        "n_tickers": int(len(df)),
        "official_em2016_matched": matched,
        "sector_counts": {str(k): int(v) for k, v in counts.items()},
    }


def write_hierarchy_manifest(out_dir: Path, payload: dict[str, Any]) -> Path:
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(UTC).isoformat(),
        "zero_synthetic_policy": True,
        "canonical_sectors": list(CANONICAL_SECTORS),
        "event_categories": list(EVENT_CATEGORIES),
        "policy_channels": list(POLICY_CHANNELS),
        **payload,
    }
    raw = json.dumps(manifest, sort_keys=True).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    dst = out_dir / "hierarchical_taxonomy_manifest.json"
    tmp = dst.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, dst)
    return dst

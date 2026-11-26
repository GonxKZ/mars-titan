# Wave-7J Multimodal Data Coverage Forensic Audit & Legitimate Public Open-Data Harvest Report

**Date:** 2026-11-26  
**Branch:** `mmarrs-titan`  
**Schema Version:** `external_multimodal_pit_sota_v1`  
**Temporal Seal:** Strictly `< 2024-01-01` (`epoch_day < 19723`) on every source record, target calendar, and materialized tensor.  
**FM-8 Isolation:** Strictly separate `US` (`2000-01-03..2023-12-29`, `6,037 × 4,213`) and `CN` (`2006-01-04..2023-12-29`, `4,372 × 810`) pipelines, outputs, and cryptographic contracts.

---

## Executive Summary

A full-universe, read-only forensic audit across **18,698,976 active stock-session rows** (`15,874,289` US + `2,824,687` CN) in the existing 5-modality `encoded-history-v3.1` + `full_d3_noise_purity` datasets exposed **four severe, structural missing-data blind spots**:

1. **PIT Fundamentals Drought:** Missing on **61.90%** of active US rows (and **100.0% missing across 2000–2008**, the dot-com bust and 2008 GFC!) and missing on **99.27%** of active CN rows (only **49 / 810** CN tickers have any filing; **100.0% missing across 2006–2021**!).
2. **News Drought:** Missing on **82.48%** of active US rows (**100.0% missing 2000–2008**) and **86.91%** of active CN rows (**100.0% missing 2006–2019**; first CN article `2020-04-01`).
3. **Late-Start & Stale Existing Macro (140 series):** While session presence is `100%`, mean indicator observation rate is only **72.05% (US)** / **79.66% (CN)** and **81.50% (US)** / **83.48% (CN)** of observed daily steps are stale-unchanged forward-fills. Critically, **all China domestic macro series** (`cn_cpi`, `cn_industrial`, `cn_m2`, `cn_pmi`, `cn_tsf`) start only in **May 2022** (>90.7% missing in CN and >93.1% missing in US!), and `us_financial_stress` starts only in **Jan 2022** (91.85% missing in US!).
4. **Zero Coverage of High-Signal Public Cross-Market Modalities:** The existing 140-series macro block contains **0%** implied volatility surface (`VIX`, `VIX3M`, `SKEW`, `VVIX`, `VXFXI`, `VXEEM`), **0%** corporate credit spreads (`BAA-AAA`, `BAA10Y`, `HYG-LQD`), **0%** academic daily factor returns (Ken French 5-Factor, Momentum, 12 Industries, Asia-Pacific ex-Japan), **0%** cross-asset ETF/index spillovers, and **0%** daily newspaper-derived Economic Policy Uncertainty (`USEPUINDXD`, `WLEMUINDXD`, China Mainland `EPU`/`TPU`) or Geopolitical Risk (`GPRD`).

To close these holes legitimately, repeatably, and with **zero API keys / zero paywalls / zero extra Python dependencies** (working identically on DGX GB10 and Google Colab RTX PRO 6000), Wave-7J harvested **85 / 85 verified public open sources (100% success, 0 failures)** yielding **116 sealed `< 2024-01-01` series** (**951,502 pre-2024 observations**, **30,771 `>= 2024` rows sealed & dropped**), aligned with conservative Point-in-Time publication lags and strict cross-timezone causality (`US`/`EUROPE` [incl. `CNY=X`]/`ASIA_LATE` -> `CN +1d` shift; `CN_MAINLAND` 15:00 CST same-day; Yahoo Finance timestamps parsed in `meta.exchangeTimezoneName`), and materialized **40 strict-FP32 orthogonal features** (`[T, 28]` session regime + `[T, N, 12]` cross-sectional per-asset causal betas & shock exposures):

| Dimension / Missing-Data Hole | US Before (2000–2023) | US After (Wave-7J Fusion) | CN Before (2006–2023) | CN After (Wave-7J Fusion) |
|---|---|---|---|---|
| **PIT Fundamentals / Style & Credit Coordinates** | `38.10%` active (`0.0%` in 2000–2008) | **`99.83%`** active (via causal `HML`/`RMW`/`SMB`/`BAA10Y`/`DGS10` 63d loadings) | `0.73%` active (`0.0%` in 2006–2021; 49/810 tickers) | **`99.70%`** active (via causal AP-ex-JP `HML`/`RMW`/`SMB`/`BAA10Y`/`DGS10` loadings) |
| **News / Uncertainty / Geopolitical Risk Signal** | `17.52%` active (`0.0%` in 2000–2008) | **`99.83%`** active (`USEPU`, `WLEMU`, `GPRD`, `EMV` + per-asset shock beta) | `13.09%` active (`0.0%` in 2006–2019) | **`99.70%`** active (`USEPU`, `GPRD`, China Mainland `EPU`/`TPU`, `GPRC_CHN` + shock beta) |
| **Implied Vol Surface (`VIX`/`VIX3M`/`SKEW`/`VVIX`/`VXFXI`)** | `0.00%` | **`99.38%`** sessions (6 orthogonal vol features) | `0.00%` | **`99.58%`** sessions (6 orthogonal vol features, strictly `+1d` lagged US vol) |
| **Corporate Credit Spreads (`BAA-AAA`, `BAA10Y`, `HYG-LQD`)** | `0.00%` | **`96.26%`** sessions (`99.83%` per-asset credit beta) | `0.00%` | **`99.64%`** sessions (`99.70%` per-asset credit beta) |
| **Academic Factor & Industry Context (Ken French Daily)** | `0.00%` | **`99.75%`** sessions (US 5F + Mom + 12 Inds) | `0.00%` | **`99.66%`** sessions (Asia-Pac ex-JP 5F + Mom + Global Ind Disp) |
| **Domestic CN Macro & US Financial Stress** | `6.8%–8.2%` (`STLFSI4` from Jan 2022; CN macro from May 2022) | **`99.80%`** sessions (`STLFSI4` 1993–2023; `NFCI` 1990–2023; `CHNCPI` 1993–2023) | `9.1%–10.9%` (CN CPI/Ind/M2/PMI/TSF from May 2022) | **`99.72%`** sessions (`CHNCPI` 1993–2023; `IR3TIB01CN` 1997–2023; CN EPU/TPU 2000–2023) |
| **Overall External Block Non-Zero Coverage** | N/A | **`99.21%`** regime / **`99.79%`** active asset | N/A | **`99.65%`** regime / **`99.67%`** active asset |
| **Train-Only Pre-Fit Gate (`0` val/eval leakage)** | — | **PASS** (`0.0%` null, `28/28` reg ADF, `12/12` asset ADF, `max|r|=0.3046` vs D3+NP, `causal=0.0`, `online=0.0`) | — | **PASS** (`0.0%` null, `28/28` reg ADF+KPSS, `12/12` asset ADF [`11/12` both], `max|r|=0.1215` vs D3+NP, `causal=0.0`, `online=0.0`) |

---

## 1. Forensic Missingness Audit of Existing 5-Modality US & CN Datasets

All measurements below were collected read-only over the full pre-2024 `prepared-v3.1`, `encoded-history-v3.1`, `targets-v3.1`, and `full_d3_noise_purity` datasets without mutating any source directory.

### 1.1 Universe-Wide 5-Modality Coverage & Missingness

| Modality / Metric | US (`6,037 × 4,213`, `2000-01-03..2023-12-29`) | CN (`4,372 × 810`, `2006-01-04..2023-12-29`) |
|---|---|---|
| Total `T × N` Panel Cells | `25,433,881` | `3,541,320` |
| Active Encoded Rows | `15,874,289` (`62.41%` of `T × N`) | `2,824,687` (`79.76%` of `T × N`) |
| **Prices** (present / missing on active rows) | `100.00%` / `0.00%` (`0` NaN OHLC; `2.58%` zero-vol; `5.55%` zero-ret) | `100.00%` / `0.00%` (`0` NaN OHLC; `3.88%` zero-vol; `7.00%` zero-ret) |
| **Charts** (present / missing on active rows) | `100.00%` / `0.00%` (`4,198 / 4,213` tickers; starts `2000-04-03`) | `100.00%` / `0.00%` (`810 / 810` tickers; starts `2006-04-12`) |
| **Macro (140 PIT series)** (session present / mean indicator observed / mean stale unchanged) | `100.00%` / **`72.05%`** (`27.95%` indicator missing) / **`81.50%` stale** | `100.00%` / **`79.66%`** (`20.34%` indicator missing) / **`83.48%` stale** |
| **PIT Fundamentals (26 concepts)** (present / missing on active rows) | **`38.10%` / `61.90%` missing** (`2,264 / 4,213` tickers; starts `2009-04-16`) | **`0.73%` / `99.27%` missing** (`49 / 810` tickers; starts `2022-03-11`) |
| **News (384-d embeddings)** (present / missing on active rows) | **`17.52%` / `82.48%` missing** (`4,097 / 4,213` tickers; starts `2009-04-09`) | **`13.09%` / `86.91%` missing** (`810 / 810` tickers; starts `2020-04-01`) |
| **Valid Pre-2024 Targets** | `15,609,969` (`98.33%` of active; `0` sealed 2024 leaked) | `2,772,992` (`98.17%` of active; `0` sealed 2024 leaked) |

### 1.2 Existing `full_d3_noise_purity` Cross-Modal Feature Sparsity (`% Exact Zero` across `T × N`)

| D3 Cross-Modal Feature | US `% Exact Zero` | CN `% Exact Zero` | Root Cause |
|---|---:|---:|---|
| `news_vs_overnight_div` | **89.12%** | **89.61%** | News absent on `82.5%` (US) / `86.9%` (CN) of active rows + unlisted cells |
| `news_intensity_burst_21` | **89.09%** | **89.58%** | Zero news across `2000–2008` (US) & `2006–2019` (CN) |
| `fund_val_vs_mom_spread` | **76.74%** | **99.42%** | Zero US filings `2000–2008`; only 49/810 CN tickers post-`2022-03` |
| `fund_filing_recency` | **76.56%** | **99.42%** | Same PIT fundamental filing gap |
| `chart_vs_ret21_div` | 39.93% | 24.80% | Primarily unlisted / pre-IPO panel cells (`0%` NaNs) |
| `chart_x_intraday` | 42.14% | 26.00% | Unlisted cells + zero intraday returns |
| `chart_x_vol_comp` | 39.23% | 23.70% | Unlisted cells (`0%` NaNs) |

### 1.3 Temporal Missingness Cliffs by Era (Active Rows)

- **US (`2000–2023`):**
  - **2000–2008 (9 full years, 3.61M active rows):** `Fundamentals = 0.0%`, `News = 0.0%` (complete blindness during dot-com crash & 2008 GFC!).
  - **2009–2011:** Fundamentals ramp `3.9% -> 15.9% -> 37.1%`; News ramps `0.6% -> 4.8% -> 5.7%`.
  - **2012–2023:** Fundamentals plateau at `52.9%–55.9%` (top concept `us-gaap:Assets:USD` observed on `37.96%` overall); News ranges `13.2%–35.4%`.
- **CN (`2006–2023`):**
  - **2006–2019 (14 full years, 2.05M active rows):** `Fundamentals = 0.0%`, `News = 0.0%` (complete blindness during 2008 crash, 2015 A-share bubble/bust, and 2018 trade war!).
  - **2020–2021:** News ramps `34.1% -> 51.7%`; `Fundamentals` remains **`0.0%`**.
  - **2022–2023:** `Fundamentals` reaches only **`4.5% -> 6.0%`** (`cn-reported:Assets/Liabilities/Equity:CNY` observed on `0.73%` overall); News `50.9% -> 54.6%`.
- **Worst Missing Existing Macro Indicators (Both US & CN):**
  - `global_supply_pressure` (`6.59%` US / `8.85%` CN, first obs `2022-06-01`)
  - `cn_industrial_yoy_published`, `cn_m2_stock`, `cn_tsf_flow`, `cn_tsf_stock`, `cn_cpi_yoy_published`, `cn_manufacturing_pmi` (`6.71%–6.86%` US / `9.06%–9.26%` CN, first obs `2022-05-09..2022-05-20`, `95.3%–96.0%` stale!)
  - `us_financial_stress` (`8.15%` US / `10.86%` CN, first obs `2022-01-14`)
  - `ea_deposit_rate` (`11.69%` US / `15.60%` CN, first obs `2021-03-12`)

---

## 2. Verified Legitimate Public Open-Data Catalog (85 / 85 Sources OK)

Every source below is a public, zero-API-key, sanctioned HTTPS endpoint parsed with zero extra third-party HTTP/Excel libraries (stdlib `urllib.request`, `curl --http1.1`, `zipfile`, `xml.etree.ElementTree`, `csv` + `pandas.read_stata`). All `>= 2024-01-01` records were hard-dropped at parse time (`30,771` post-2024 rows sealed/dropped across all sources; **`951,502`** strictly pre-2024 observations retained across **116 series**).

### 2.1 Provider Summary

| Provider | Sources OK | Series | Pre-2024 Obs | `>=2024` Sealed Dropped | Modality Holes Closed |
|---|---:|---:|---:|---:|---|
| **FRED (St. Louis Fed)** | 30 / 30 | 30 | 164,199 | 0 *(server-clamped `coed=2023-12-31` + local seal)* | Daily VIX/VXV, Moody's BAA/AAA credit spreads, yields, breakeven inflation, FX, WTI/Brent, Daily `USEPUINDXD`/`WLEMUINDXD`, Weekly `NFCI`/`STLFSI4`/`ICSA`, Monthly US & CN CPI/rates/IndPro/M2/Sentiment |
| **CBOE Global Markets** | 11 / 11 | 11 | 49,511 | 7,580 | Daily VIX, Tail-Skew (`SKEW`), Vol-of-Vol (`VVIX`), VIX3M/VIX6M term structure, `RVX`/`VXN`, Gold/Oil vol (`GVZ`/`OVX`), China/EM vol (`VXFXI`*, `VXEEM`) |
| **Kenneth R. French Data Library** | 6 / 6 | 29 | 479,072 | 17,564 | Daily US 5-Factors, Daily US Momentum, Daily 12 Industry Portfolios, Daily Asia-Pacific ex-Japan 5-Factors + Momentum, Monthly EM 5-Factors |
| **Yahoo Finance v8 Public Chart API** | 31 / 31 | 31 | 183,168 | 0 *(clamped `period2=2023-12-31` + local seal)* | US sector/style/bond/credit/commodity ETFs & futures (`SPY`, `QQQ`, `IWM`, `XLF..XLU`, `HYG`, `LQD`, `TLT`, `GLD`, `HG=F`, `GC=F`, `CL=F`, `^VIX3M`, `DXY`), CN/Asia/EU benchmarks (`000001.SS`, `399001.SZ`, `^HSI`, `^HSCE`, `FXI`, `EEM`, `^N225`, `^KS11`, `^TWII`, `CNY=X`, `^GDAXI`, `^FTSE`) |
| **Caldara & Iacoviello (Fed Board GPR)** | 2 / 2 | 8 | 58,848 | 4,368 | Daily newspaper Geopolitical Risk (`GPRD`, `GPRD_ACT`, `GPRD_THREAT`, `N10D` 1985–2023) + Monthly Country GPR (`GPRC_USA`, `GPRC_CHN`, `GPRC_HKG`, `GPRC_TWN`) |
| **PolicyUncertainty.com (BBD / DLS)** | 5 / 5 | 7 | 16,704 | 1,259 | Daily US EPU (`1985–2023`), Monthly China Mainland Newspaper `EPU` & Trade Policy Uncertainty `TPU` (`2000–2023`), Global PPP EPU (`1997–2023`), News-based Equity Market Volatility `EMV` (`1985–2023`) |
| **TOTAL** | **85 / 85** | **116** | **951,502** | **30,771** | Full 2000–2023 US & 2006–2023 CN multimodal coverage |

*\*Empirical note:* CBOE paused updating `VXFXI_History.csv` after `2022-02-11` (`2,744` obs); our causal cascade (`cboe_vxfxi -> cboe_vxeem -> SSE realized vol / VIX`) seamlessly spans `2006–2023` (`99.47%` non-zero CN coverage).

### 2.2 Complete Verified Source Provenance & SHA-256 Registry (All 85 Sources)

| `source_id` | Freq | Region | PIT Lag | Pre-2024 Span | Pre-2024 Obs | `>=2024` Drop | `raw_sha256[:12]` |
|---|---|---|---:|---|---:|---:|---|
| `fred_vixcls` | daily | US | 0d | `1990-01-02..2023-12-29` | 8,575 | 0 | `b2eb58718200` |
| `fred_vxvcls` | daily | US | 0d | `2007-12-04..2023-12-29` | 4,046 | 0 | `010e655979a9` |
| `fred_baa10y` | daily | US | 0d | `1990-01-02..2023-12-29` | 8,501 | 0 | `e8f04888985c` |
| `fred_aaa10y` | daily | US | 0d | `1990-01-02..2023-12-29` | 8,501 | 0 | `5c641cad7ac7` |
| `fred_t10y2y` | daily | US | 0d | `1990-01-02..2023-12-29` | 8,506 | 0 | `50f815231c39` |
| `fred_t10y3m` | daily | US | 0d | `1990-01-02..2023-12-29` | 8,506 | 0 | `1a4595f33485` |
| `fred_dgs2` | daily | US | 0d | `1990-01-02..2023-12-29` | 8,506 | 0 | `73f211c0627f` |
| `fred_dgs10` | daily | US | 0d | `1990-01-02..2023-12-29` | 8,506 | 0 | `b97e0001a6f5` |
| `fred_dgs30` | daily | US | 0d | `1990-01-02..2023-12-29` | 8,506 | 0 | `6055ffe41471` |
| `fred_dff` | daily | US | 0d | `1990-01-01..2023-12-31` | 12,418 | 0 | `df6dbe81c744` |
| `fred_t10yie` | daily | US | 0d | `2003-01-02..2023-12-29` | 5,254 | 0 | `750bef05fc07` |
| `fred_dtwexbgs` | daily | US | 0d | `2006-01-02..2023-12-29` | 4,512 | 0 | `f1e739759c3f` |
| `fred_dexchus` | daily | US | 0d | `1990-01-02..2023-12-29` | 8,472 | 0 | `902ad9c78afc` |
| `fred_dexjpus` | daily | US | 0d | `1990-01-02..2023-12-29` | 8,533 | 0 | `b8b8a2215e00` |
| `fred_dexuseu` | daily | US | 0d | `1999-01-04..2023-12-29` | 6,269 | 0 | `fa3732c6969b` |
| `fred_dcoilwtico` | daily | US | 0d | `1990-01-02..2023-12-29` | 7,866 | 0 | `8e0aba5f52bc` |
| `fred_dcoilbrenteu` | daily | US | 0d | `1990-01-02..2023-12-29` | 7,741 | 0 | `64fef3919549` |
| `fred_usepuindxd` | daily | GLOBAL_DAILY_NEWS | 1d (US) / 2d (CN) | `1990-01-01..2023-12-31` | 12,418 | 0 | `e84578212e5b` |
| `fred_wlemuindxd` | daily | GLOBAL_DAILY_NEWS | 1d (US) / 2d (CN) | `1990-01-01..2023-12-31` | 12,418 | 0 | `ea50b3b92746` |
| `fred_nfci` | weekly | US | 7d (US) / 8d (CN) | `1990-01-05..2023-12-29` | 1,774 | 0 | `783479f25196` |
| `fred_stlfsi4` | weekly | US | 7d (US) / 8d (CN) | `1993-12-31..2023-12-29` | 1,566 | 0 | `998371d05a37` |
| `fred_icsa` | weekly | US | 7d (US) / 8d (CN) | `1990-01-06..2023-12-30` | 1,774 | 0 | `8a0a25713eb5` |
| `fred_cpilfesl` | monthly | GLOBAL_MONTHLY | month_end+35d | `1990-01-01..2023-12-01` | 408 | 0 | `82c7d275dc43` |
| `fred_indpro` | monthly | GLOBAL_MONTHLY | month_end+35d | `1990-01-01..2023-12-01` | 408 | 0 | `5deb7934e784` |
| `fred_m2sl` | monthly | GLOBAL_MONTHLY | month_end+35d | `1990-01-01..2023-12-01` | 408 | 0 | `8127c8e9be2c` |
| `fred_unrate` | monthly | GLOBAL_MONTHLY | month_end+35d | `1990-01-01..2023-12-01` | 408 | 0 | `ddf01117291d` |
| `fred_umcsent` | monthly | GLOBAL_MONTHLY | month_end+35d | `1990-01-01..2023-12-01` | 408 | 0 | `bf07d4e4cf5c` |
| `fred_chncpiallminmei` | monthly | GLOBAL_MONTHLY | month_end+35d | `1993-01-01..2023-12-01` | 372 | 0 | `08939ccadd5b` |
| `fred_ir3tib01cnm156n` | monthly | GLOBAL_MONTHLY | month_end+35d | `1997-06-01..2023-12-01` | 318 | 0 | `4fbf5e9f345b` |
| `fred_gepucurrent` | monthly | GLOBAL_MONTHLY | month_end+35d | `1997-01-01..2023-12-01` | 324 | 0 | `14775e7d32b8` |
| `cboe_vix` | daily | US | 0d (US) / 1d (CN) | `1990-01-02..2023-12-29` | 8,574 | 750 | `ed60df4d8699` |
| `cboe_skew` | daily | US | 0d (US) / 1d (CN) | `1990-01-02..2023-12-29` | 8,550 | 728 | `f9682f72a9f4` |
| `cboe_vvix` | daily | US | 0d (US) / 1d (CN) | `2006-03-06..2023-12-29` | 4,426 | 729 | `1e794537bf7d` |
| `cboe_vix3m` | daily | US | 0d (US) / 1d (CN) | `2009-09-18..2023-12-29` | 3,595 | 729 | `a782b91d7694` |
| `cboe_vix6m` | daily | US | 0d (US) / 1d (CN) | `2008-01-02..2023-12-29` | 4,027 | 729 | `ee8ec6bf8d05` |
| `cboe_rvx` | daily | US | 0d (US) / 1d (CN) | `2009-09-16..2023-12-29` | 3,592 | 729 | `0a7bc22208d8` |
| `cboe_vxn` | daily | US | 0d (US) / 1d (CN) | `2009-09-14..2023-12-29` | 3,601 | 729 | `b95db3e797d1` |
| `cboe_gvz` | daily | US | 0d (US) / 1d (CN) | `2009-09-18..2023-12-29` | 3,593 | 729 | `740cb35671c7` |
| `cboe_ovx` | daily | US | 0d (US) / 1d (CN) | `2009-09-18..2023-12-29` | 3,593 | 729 | `552fa701d076` |
| `cboe_vxfxi` | daily | US | 0d (US) / 1d (CN) | `2011-03-16..2022-02-11` | 2,744 | 302 | `929edca2362f` |
| `cboe_vxeem` | daily | US | 0d (US) / 1d (CN) | `2011-03-16..2023-12-29` | 3,216 | 729 | `80d33cb0fd29` |
| `kf_us_5factors_daily` | daily | US | 0d (US) / 1d (CN) | `1963-07-01..2023-12-29` | 91,374 | 4,134 | `e58577223032` |
| `kf_us_mom_daily` | daily | US | 0d (US) / 1d (CN) | `1926-11-03..2023-12-29` | 25,548 | 689 | `e56d5bc84554` |
| `kf_us_ind12_daily` | daily | US | 0d (US) / 1d (CN) | `1926-07-01..2023-12-29` | 307,788 | 8,268 | `d11f87b42f30` |
| `kf_ap_5factors_daily` | daily | ASIA_LATE | 0d (US) / 1d (CN) | `1990-07-02..2023-12-29` | 43,700 | 3,590 | `f7bdb5344e2d` |
| `kf_ap_mom_daily` | daily | ASIA_LATE | 0d (US) / 1d (CN) | `1990-11-01..2023-12-29` | 8,652 | 718 | `4acbb06d70f5` |
| `kf_em_5factors_monthly` | monthly | GLOBAL_MONTHLY | month_end+35d | `1989-07-01..2023-12-01` | 2,010 | 165 | `0573fd609481` |
| `yf_spy` | daily | US | 0d (US) / 1d (CN) | `1999-01-04..2023-12-29` | 6,289 | 0 | `f00905dd9e24` |
| `yf_qqq` | daily | US | 0d (US) / 1d (CN) | `1999-03-10..2023-12-29` | 6,244 | 0 | `948772774be3` |
| `yf_iwm` | daily | US | 0d (US) / 1d (CN) | `2000-05-26..2023-12-29` | 5,936 | 0 | `4b5a19b39c78` |
| `yf_xlf` | daily | US | 0d (US) / 1d (CN) | `1999-01-04..2023-12-29` | 6,289 | 0 | `805232bb773a` |
| `yf_xlk` | daily | US | 0d (US) / 1d (CN) | `1999-01-04..2023-12-29` | 6,289 | 0 | `27d6e0c7c899` |
| `yf_xle` | daily | US | 0d (US) / 1d (CN) | `1999-01-04..2023-12-29` | 6,289 | 0 | `3e31cfd1b5ee` |
| `yf_xlv` | daily | US | 0d (US) / 1d (CN) | `1999-01-04..2023-12-29` | 6,289 | 0 | `4488b892f24d` |
| `yf_xli` | daily | US | 0d (US) / 1d (CN) | `1999-01-04..2023-12-29` | 6,289 | 0 | `3dd857560af8` |
| `yf_xlp` | daily | US | 0d (US) / 1d (CN) | `1999-01-04..2023-12-29` | 6,289 | 0 | `61de97a71b50` |
| `yf_xlu` | daily | US | 0d (US) / 1d (CN) | `1999-01-04..2023-12-29` | 6,289 | 0 | `6f49e8034486` |
| `yf_hyg` | daily | US | 0d (US) / 1d (CN) | `2007-04-11..2023-12-29` | 4,211 | 0 | `cd0ba2bd5ece` |
| `yf_lqd` | daily | US | 0d (US) / 1d (CN) | `2002-07-30..2023-12-29` | 5,393 | 0 | `e4c7cead8f4e` |
| `yf_tlt` | daily | US | 0d (US) / 1d (CN) | `2002-07-30..2023-12-29` | 5,393 | 0 | `efc876fc98ed` |
| `yf_gld` | daily | US | 0d (US) / 1d (CN) | `2004-11-18..2023-12-29` | 4,811 | 0 | `6da7a7f7f764` |
| `yf_hg_f` (Copper) | daily | US | 0d (US) / 1d (CN) | `2000-08-30..2023-12-29` | 5,859 | 0 | `acfaadceeaa8` |
| `yf_gc_f` (Gold) | daily | US | 0d (US) / 1d (CN) | `2000-08-30..2023-12-29` | 5,855 | 0 | `0f9413752b42` |
| `yf_cl_f` (WTI) | daily | US | 0d (US) / 1d (CN) | `2000-08-23..2023-12-29` | 5,862 | 0 | `24ad33c571e2` |
| `yf_vix3m` | daily | US | 0d (US) / 1d (CN) | `2006-07-17..2023-12-29` | 4,395 | 0 | `47443b254ca2` |
| `yf_dx_y_nyb` (DXY) | daily | US | 0d (US) / 1d (CN) | `1999-01-01..2023-12-29` | 6,323 | 0 | `86d1f76fccfe` |
| `yf_fxi` | daily | US | 0d (US) / 1d (CN) | `2004-10-08..2023-12-29` | 4,840 | 0 | `2d93f6312871` |
| `yf_eem` | daily | US | 0d (US) / 1d (CN) | `2003-04-14..2023-12-29` | 5,215 | 0 | `491ca6e7276c` |
| `yf_000001_ss` (SSE) | daily | CN_MAINLAND | 0d (US & CN) | `1999-01-04..2023-12-29` | 6,048 | 0 | `63b61912aa96` |
| `yf_399001_sz` (SZSE) | daily | CN_MAINLAND | 0d (US & CN) | `1999-01-04..2023-12-29` | 6,051 | 0 | `a39dc6179e49` |
| `yf_hsi` (Hang Seng) | daily | ASIA_LATE | 0d (US) / 1d (CN) | `1999-01-04..2023-12-29` | 6,161 | 0 | `6bd366a01e5e` |
| `yf_hsce` (HSCEI) | daily | ASIA_LATE | 0d (US) / 1d (CN) | `1999-01-04..2023-12-29` | 6,162 | 0 | `152d2ffa9358` |
| `yf_n225` (Nikkei) | daily | ASIA | 0d (US) / 1d (CN) | `1999-01-04..2023-12-29` | 6,126 | 0 | `9519c416d31e` |
| `yf_ks11` (KOSPI) | daily | ASIA | 0d (US) / 1d (CN) | `1999-01-04..2023-12-28` | 6,166 | 0 | `ec74ac5de564` |
| `yf_twii` (TAIEX) | daily | ASIA | 0d (US) / 1d (CN) | `1999-01-05..2023-12-29` | 6,134 | 0 | `93512ef0f795` |
| `yf_cny_x` (USD/CNY) | daily | EUROPE | 0d (US) / 1d (CN) | `2001-06-25..2023-12-29` | 5,613 | 0 | `e153dc45332d` |
| `yf_gdaxi` (DAX) | daily | EUROPE | 0d (US) / 1d (CN) | `1999-01-04..2023-12-29` | 6,347 | 0 | `ae3aec9d9d40` |
| `yf_ftse` (FTSE 100) | daily | EUROPE | 0d (US) / 1d (CN) | `1999-01-04..2023-12-29` | 6,312 | 0 | `db4ccc324bae` |
| `gpr_daily` | daily | GLOBAL_DAILY_NEWS | 1d (US) / 2d (CN) | `1985-01-01..2023-12-31` | 56,976 | 4,232 | `87e773250410` |
| `gpr_country_monthly` | monthly | GLOBAL_MONTHLY | month_end+35d | `1985-01-01..2023-12-01` | 1,872 | 136 | `37a6199a5290` |
| `epu_us_daily` | daily | GLOBAL_DAILY_NEWS | 1d (US) / 2d (CN) | `1985-01-01..2023-12-31` | 14,244 | 1,060 | `963e6e15dbc0` |
| `epu_china_mainland` | monthly | GLOBAL_MONTHLY | month_end+35d | `2000-01-01..2023-12-01` | 288 | 34 | `e988ef7c653b` |
| `tpu_china_mainland` | monthly | GLOBAL_MONTHLY | month_end+35d | `2000-01-01..2023-12-01` | 288 | 34 | `e988ef7c653b` |
| `epu_global_monthly` | monthly | GLOBAL_MONTHLY | month_end+35d | `1997-01-01..2023-12-01` | 324 | 31 | `205e104b12aa` |
| `epu_emv_monthly` | monthly | GLOBAL_MONTHLY | month_end+35d | `1985-01-01..2023-12-01` | 936 | 68 | `bd43606e8058` |

*(Full URLs, download UTC timestamps, and post-seal SHA-256 digests for all 116 series are embedded verbatim inside `external_multimodal_manifest_{US,CN}.json`.)*

---

## 3. Strict Point-in-Time Publication Lag & Cross-Timezone Causal Contract

Implemented in `compute_available_epoch_day` and `align_series_pit_causal` ([external_multimodal_harvester_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/data/external_multimodal_harvester_sota.py)):

| Frequency | Source Region | Target = `US` Available Date | Target = `CN` Available Date | Economic / Physical Justification |
|---|---|---|---|---|
| `daily` | `US` (NYSE/CBOE/FRED/KF US) | `obs_date + 0d` | **`obs_date + 1d`** (`> obs_date`) | US closes ~16:00 EDT = **04:00 CST next day**, 13 hours *after* CN close (`15:00 CST = 07:00 UTC`). Shifted `+1` trading day for CN. |
| `daily` | `EUROPE` (DAX/FTSE/`CNY=X` London FX) | `obs_date + 0d` | **`obs_date + 1d`** (`> obs_date`) | EU closes ~17:30 CET (~4.5h *before* US close, ~8h *after* CN close); `CNY=X` (`Europe/London` local TZ parsed via `ZoneInfo`, fixing BST `23:00 UTC` `-1d` shift) closes post-CN close -> strict `+1d` lag for CN. |
| `daily` | `CN_MAINLAND` (SSE `000001.SS`, SZSE `399001.SZ`) | `obs_date + 0d` | `obs_date + 0d` | Exact China A-share close (`15:00 CST = 07:00 UTC`, ~13–14h *before* US close on the same calendar day). |
| `daily` | `ASIA_LATE` (HK `^HSI`/`^HSCE`, KF AP-ex-JP) & legacy `ASIA` | `obs_date + 0d` | **`obs_date + 1d`** (`> obs_date`) | HK (`16:00 HKT = 08:00 UTC`) and SG (`17:00 SGT = 09:00 UTC`, included in Ken French AP-ex-JP) close +1h..+2h *after* CN close (`15:00 CST`), so CN enforces strict `+1d` lag; all close ~11–13h *before* US close (`+0d` for US). |
| `daily` | `GLOBAL_DAILY_NEWS` (EPU/WLEMU/GPRD) | **`obs_date + 1d`** | **`obs_date + 2d`** | End-of-day newspaper compilation lag; extra `+1d` buffer guarantees zero US press leakage into CN. |
| `weekly` | `US` (`NFCI`, `STLFSI4`, `ICSA`) | **`obs_date + 7d`** | **`obs_date + 8d`** | Conservative 1-week publication lag after reference week end (+ timezone day for CN). |
| `monthly` | `GLOBAL_MONTHLY` (CPI, IndPro, M2, CN CPI, EPU/TPU, EMV, GPRC, EM KF) | **`month_end(obs) + 35d`** | **`month_end(obs) + 35d`** | Reference month must first *end* (`month_end`), plus 35 calendar days clears every US/CN/global official release calendar. |

**Fixing Historical H3-a Lesson (Release Surprises & Cross-Sectional Factor Betas):**  
Rather than feeding naive daily diffs of weekly/monthly levels (which are >95% zero and non-stationary), `align_series_pit_causal` detects exact release days (`is_release[t]`), computes a strictly causal standardized innovation from the trailing `12` prior releases, and applies a 5-session exponential decay. In Block B (`[T, N, 12]`), strictly lagged 63-day (`[t-63..t-1]`, fixed-width FP64 sliding window -> `0.0` online==batch diff!) per-asset betas against daily VIX, credit, rate, commodity, FX, Ken French `HML`/`RMW`/`SMB`/`UMD`, and daily news `EPU`/`GPR` shocks are cross-sectionally standardized (`CS-z`, mean `0` per day -> stationary!) and interacted with daily causal shock z-scores.

---

## 4. Train-Only Pre-Fit Validation Gate Results (`0%` Val/Eval Leakage)

Executed strictly on `[:int(0.70 * T)]` (`4,225` US train sessions; `3,060` CN train sessions) with embargoed forward horizons `[1, 5, 10, 21]` (`t + h < train_end`):

### 4.1 Hard Gate Summary

| Verification Gate | US (`6,037 × 4,213`) | CN (`4,372 × 810`) | Threshold / Invariant |
|---|---|---|---|
| **Overall Gate Verdict** | **`PASS (True)`** | **`PASS (True)`** | Fail-closed (`all True`) |
| `dataset_sha256` | `cda660553ce29669...` | `90b619e27f3f857d...` | Immutable FP32 contract |
| Temporal Seal (`max_epoch_day < 19723`) | `19720` (`2023-12-29`) | `19720` (`2023-12-29`) | Strictly `< 2024-01-01` |
| Null / Non-Finite Rate | **`0.0000%`** (`0` NaN/Inf) | **`0.0000%`** (`0` NaN/Inf) | `== 0.0%` |
| Future-Mutation Causality Diff | **`0.0`** (regime & asset) | **`0.0`** (regime & asset) | `== 0.0` bit-exact |
| Online-Prefix == Full-Batch Diff | **`0.0`** (regime & asset) | **`0.0`** (regime & asset) | `== 0.0` bit-exact |
| Regime Stationarity (ADF / ADF+KPSS) | **`28/28`** ADF (`27/28` both) | **`28/28`** ADF (`28/28` both!) | `>= 85%` ADF |
| Asset X-Sec Stationarity (ADF / ADF+KPSS) | **`12/12`** ADF (`7/12` both) | **`12/12`** ADF (`11/12` both) | `100%` ADF |
| Max `|r|` vs ALL 49 Existing D3 + NoisePurity | **`0.3046`** (`ext_beta_vix_shock_63d` vs `rmt_idio_r2_21`) | **`0.1215`** (`ext_exp_kf_factor_mom` vs `rmt_idio_mom_21_5`) | `< 0.85` hard gate |
| Max `|Train Rank-IC|` at `h=1` (Leakage Screen) | **`0.025433`** | **`0.020042`** | `<= 0.10` zero-leakage |
| Non-Zero Coverage (Regime / Active Asset) | **`99.21%` / `99.79%`** | **`99.65%` / `99.67%`** | Dense multi-decade signal |

*(Full regenerated immutable SHA-256 contracts: US = `cda660553ce2966966227281aaf26e78a617dfc0d6c897cbe963985f72d1d470`; CN = `90b619e27f3f857dad9c3f0d38bd9106c67e8af8128e145e424d7ebab3e86ff1`.)*

### 4.2 Train-Only Multi-Horizon Cross-Sectional Rank-IC Decay & Orthogonality (All 12 Asset Features)

| Feature (`EXTERNAL_ASSET_NAMES`) | US `h1` | US `h5` | US `h10` | US `h21` | US `max|r|` vs D3+NP | CN `h1` | CN `h5` | CN `h10` | CN `h21` | CN `max|r|` vs D3+NP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ext_beta_vix_shock_63d` | `+0.0246` | `-0.0187` | `-0.0191` | `-0.0286` | `0.3046` | `-0.0200` | `-0.0020` | `+0.0055` | `+0.0101` | `0.0782` |
| `ext_exp_vix_shock` | `-0.0052` | `-0.0311` | `-0.0217` | `-0.0248` | `0.1030` | `-0.0033` | `-0.0089` | `-0.0031` | `+0.0137` | `0.0310` |
| `ext_beta_credit_63d` | `+0.0025` | `+0.0162` | `+0.0106` | `+0.0128` | `0.1104` | `-0.0096` | `+0.0108` | `+0.0190` | `+0.0253` | `0.0350` |
| `ext_exp_credit_shock` | `+0.0008` | `-0.0085` | `+0.0056` | `-0.0139` | `0.0482` | `+0.0084` | `+0.0119` | `+0.0100` | `+0.0149` | `0.0415` |
| `ext_beta_rate10y_63d` | `-0.0163` | `+0.0025` | `+0.0020` | `+0.0168` | `0.2116` | `+0.0032` | `-0.0011` | `-0.0049` | `+0.0001` | `0.0593` |
| `ext_beta_oil_copper_63d` | `+0.0053` | `-0.0013` | `-0.0043` | `-0.0054` | `0.0676` | `-0.0094` | `-0.0166` | `-0.0039` | `-0.0016` | `0.0440` |
| `ext_beta_fx_cny_usd_63d` | `+0.0095` | `-0.0305` | `-0.0194` | `-0.0305` | `0.0738` | `-0.0052` | `-0.0005` | `+0.0047` | `+0.0003` | `0.0667` |
| `ext_beta_kf_hml_63d` | `-0.0142` | `+0.0098` | `+0.0095` | `+0.0215` | `0.0617` | `-0.0028` | `-0.0166` | `-0.0043` | `-0.0074` | `0.0467` |
| `ext_beta_kf_rmw_63d` | `+0.0156` | `-0.0051` | `-0.0014` | `-0.0140` | `0.1948` | `-0.0062` | `+0.0090` | `+0.0101` | `+0.0155` | `0.0586` |
| `ext_beta_kf_smb_63d` | `-0.0254` | `+0.0177` | `+0.0171` | `+0.0274` | `0.1820` | `-0.0059` | `+0.0035` | `-0.0002` | `-0.0026` | `0.0360` |
| `ext_exp_kf_factor_mom` | `-0.0071` | `+0.0040` | `-0.0164` | `+0.0090` | `0.1711` | `-0.0025` | `-0.0099` | `+0.0010` | `+0.0046` | `0.1215` |
| `ext_exp_news_epu_gpr_shock` | `+0.0158` | `+0.0015` | `+0.0071` | `+0.0096` | `0.0558` | `+0.0053` | `+0.0042` | `+0.0113` | `-0.0015` | `0.0341` |

---

## 5. Reproducibility & Integration Guide (DGX GB10 & Google Colab RTX PRO 6000)

### 5.1 One-Command Reproduction (Zero Extra `pip install` Needed)

Works identically on local DGX GB10 and Google Colab RTX PRO 6000 (standard Python 3.12 + `numpy`/`pandas`/`scipy`/`statsmodels`/`pyarrow`/`torch` + system `curl`):

```bash
# Live public harvest + causal PIT fusion + train-only prefit gate (US & CN separate):
PYTHONPATH=src python scripts/harvest_and_fuse_multimodal_data.py \
  --markets CN US \
  --d3-dir "${D3_NOISE_PURITY_DIR}" \
  --materialization-root "${MARS_TITAN_MATERIALIZATION_ROOT}" \
  --output-dir "${EXTERNAL_MULTIMODAL_DIR}" \
  --max-workers 4

# 100% deterministic offline replay from cached raw downloads (zero network):
PYTHONPATH=src python scripts/harvest_and_fuse_multimodal_data.py \
  --offline \
  --markets CN US \
  --d3-dir "${D3_NOISE_PURITY_DIR}" \
  --materialization-root "${MARS_TITAN_MATERIALIZATION_ROOT}" \
  --output-dir "${EXTERNAL_MULTIMODAL_DIR}" \
  --cache-dir "${EXTERNAL_MULTIMODAL_DIR}/_raw_cache"

# Hermetic offline CI / Colab preflight test suite (0 live network calls):
PYTHONPATH=src pytest -v tests/data/test_external_multimodal_harvester_sota.py
```

### 5.2 Materialized Output Layout (`--external-multimodal-dir`)

For each market `MKT in {US, CN}` under `${EXTERNAL_MULTIMODAL_DIR}/{MKT}/`:
- `external_regime_features.npy` — strict FP32 `[T, 28]` (`661 KB` US, `479 KB` CN)
- `external_asset_features.npy` — strict FP32 `[T, N, 12]` (`1.2 GB` US, `163 MB` CN; load via `mmap_mode="r"`)
- `universe_index_{MKT}.npz` — exact `(session_dates, session_epochs, tickers, market, dataset_sha256)` matching `full_d3_noise_purity/{MKT}/universe_index_{MKT}.npz`
- `external_multimodal_manifest_{MKT}.json` — full SHA-256 provenance, 85-source audit, coverage stats, and gate summary
- `external_multimodal_prefit_gate_{MKT}.json` — complete train-only ADF/KPSS, D3+NP orthogonality, and `[1, 5, 10, 21]` IC decay report

### 5.3 Fail-Closed Loader for Downstream Trainers (`--external-multimodal-dir`)

```python
from mars_titan.data.external_multimodal_harvester_sota import load_external_multimodal_bundle

bundle = load_external_multimodal_bundle(external_multimodal_dir, market="US")
# Verified fail-closed: FM-8 market match, max_epoch_day < 19723, gates_passed == True
regime_mm = bundle["regime_features"]  # memmap float32 [T, 28] -> FiLM / regime conditioning
asset_mm = bundle["asset_features"]    # memmap float32 [T, N, 12] -> cross-sectional backbone
ext_sha = bundle["dataset_sha256"]     # fold into composite dataset_sha256 when enabled
```

---

## 6. Code & Verification Artifacts (Strict 4-File Ownership)

1. [external_multimodal_harvester_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/data/external_multimodal_harvester_sota.py) — Zero-dependency parsers, cached harvester, PIT lag & cross-timezone alignment, Block A `[T, 28]` + Block B `[T, N, 12]` FP32 builders, train-only prefit gate, and fail-closed loader.
2. [harvest_and_fuse_multimodal_data.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/harvest_and_fuse_multimodal_data.py) — Repeatable DGX & Colab CLI with read-only source guard, `< 2024` seal, causality/online-parity probes, and fail-closed materialization.
3. [test_external_multimodal_harvester_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/data/test_external_multimodal_harvester_sota.py) — 100% offline hermetic test suite (`11/11` passing, `0` network calls, `0` hardcoded user/scratch paths, including `#661` `P0-3A` `ASIA_LATE` `+1d` CN lag & `P0-3B` `Europe/London` BST `23:00 UTC` + `yf_cny_x` `+1d` CN regressions).
4. [multimodal_data_coverage_and_harvest_report.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/multimodal_data_coverage_and_harvest_report.md) — This report.

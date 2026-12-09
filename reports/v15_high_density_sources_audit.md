# V15 Tier B Part 9 — High-Density Orthogonal Public Data Layer Audit Report

## Executive Summary

The V15 High-Density Orthogonal Public Data Layer live harvest completed in **456.3s**, populating `/home/gpic/.local/state/mars-titan/v15_high_density_sources` with **34 cryptographically sealed Mode A (`< 2024-01-01T00:00:00Z`) Parquets** totaling **12,699,608 rows** across all 5 orthogonal real-world packs (FRED Fed Net Liquidity & Cross-Market FX/Stress, CFTC COT Legacy/TFF/Disaggregated, Ken French 1926+ Daily Factors, Binance Vision `.CHECKSUM`-verified UM Perpetual Funding, and FINRA RegSHO CNMS Multi-Year Daily Short Volume).
Total on-disk footprint (`du -sb`) is **330,575,337 bytes (315.26 MiB)** — strictly within the **450 MiB (`471,859,200` bytes)** hard cap, with `max(avail_ts_ns) = 1704038400000000000` strictly `< SEAL_CUTOFF_TS_NS (1704067200000000000)` across 100% of Mode A files and zero CAPTCHA/anti-bot bypasses.

## Cryptographic Seal & Disk Budget Verification

| Check | Verified Value | Status |
|---|---|---|
| State Root | `/home/gpic/.local/state/mars-titan/v15_high_density_sources` | PASS |
| Atomic Mode A Symlink | `modeA_pre2024 -> .generations/modeA_20261206T032133Z_428743` | PASS |
| Mode A Manifest SHA-256 | `b7b49dff17a608ba979ff37feb9c02bb779a2983968c8a2e961fbe8f9c469620` | PASS |
| Mode A Parquets / Rows | `34` files / `12,699,608` rows | PASS |
| Mode A `max(avail_ts_ns)` | `1704038400000000000` (`< 1704067200000000000`) | PASS |
| Mode A Date Span | `1926-01-26` -> `2023-12-31` | PASS |
| Isolated Mode B Symlink | `modeB_2024plus -> .generations/modeB_20261206T032133Z_428743` | PASS |
| Mode B Manifest SHA-256 | `6142de16ed2b501a0924e42a4ee628af8adf50130fba772bd7324e2c4e73f42c` | PASS |
| Mode B Parquets / Rows | `33` files / `8,019,109` rows | PASS |
| Total Footprint (`du -sb`) | `330,575,337` bytes (**315.26 MiB** <= 450 MiB; regular files `330,575,117` B) | PASS |
| Precision Law (`#1934`) | Pure IEEE FP64 / exact `int64` storage & PIT clocks; pure IEEE FP32 neural tensors | PASS |
| `/tmp` Temporary Files Left | `0` bytes (all ZIP/CSV/TXT archives parsed strictly in memory) | PASS |

## Pack-by-Pack Empirical Coverage & Mode A SHA-256 Ledger

| Pack | Series / Dataset | Status | Mode A Rows | Mode A Span | Mode A Size | Mode B Rows | Mode A SHA-256 (16-hex) |
|---|---|---|---:|---|---:|---:|---|
| `pack1_fred` | `ANFCI` | `ok` | 2,764 | `1971-01-08..2023-12-22` | 108.4 KiB | 153 | `b986362f767c378e` |
| `pack1_fred` | `BAMLH0A3HYC` | `ok` | 17 | `2023-12-05..2023-12-28` | 7.6 KiB | 769 | `abcf5d259f03444f` |
| `pack1_fred` | `CROSS_MARKET_FX_STRESS_BRIDGE` | `ok` | 17,456 | `1954-07-01..2023-12-28` | 1.78 MiB | 736 | `fdd79657cdb646fb` |
| `pack1_fred` | `DCOILBRENTEU` | `ok` | 8,401 | `1987-05-20..2023-12-28` | 293.5 KiB | 741 | `e1c188a53533149b` |
| `pack1_fred` | `DCOILWTICO` | `ok` | 8,827 | `1986-01-02..2023-12-28` | 308.1 KiB | 729 | `a0ea213183c32bce` |
| `pack1_fred` | `DEXCHUS` | `ok` | 10,729 | `1981-01-02..2023-12-28` | 366.2 KiB | 726 | `eb940d4fc47da045` |
| `pack1_fred` | `DEXJPUS` | `ok` | 13,283 | `1971-01-04..2023-12-28` | 452.0 KiB | 726 | `19031fc57a7894d6` |
| `pack1_fred` | `DEXUSEU` | `ok` | 6,268 | `1999-01-04..2023-12-28` | 214.8 KiB | 726 | `416c421772f1836f` |
| `pack1_fred` | `DFF` | `ok` | 25,383 | `1954-07-01..2023-12-28` | 664.0 KiB | 1,071 | `b6056f220419a0ca` |
| `pack1_fred` | `FED_NET_LIQUIDITY` | `ok` | 3,740 | `2003-02-07..2023-12-28` | 244.4 KiB | 883 | `90c52766d6486190` |
| `pack1_fred` | `NFCI` | `ok` | 2,764 | `1971-01-08..2023-12-22` | 108.2 KiB | 153 | `4e4d56f753ed813b` |
| `pack1_fred` | `PCOPPUSDM` | `ok` | 382 | `1992-01-01..2023-10-01` | 21.9 KiB | 36 | `3b13079d2c41cd29` |
| `pack1_fred` | `RRPONTSYD` | `ok` | 2,650 | `2003-02-07..2023-12-28` | 97.9 KiB | 731 | `1584c9025ea67751` |
| `pack1_fred` | `SOFR` | `ok` | 1,435 | `2018-04-03..2023-12-28` | 49.4 KiB | 730 | `207d0563c446825d` |
| `pack1_fred` | `STLFSI4` | `ok` | 1,565 | `1993-12-31..2023-12-22` | 66.7 KiB | 153 | `29e7f8ae407b15cf` |
| `pack1_fred` | `T10YIE` | `ok` | 5,253 | `2003-01-02..2023-12-28` | 169.8 KiB | 732 | `b9c890a982185f14` |
| `pack1_fred` | `T5YIFR` | `ok` | 5,253 | `2003-01-02..2023-12-28` | 169.6 KiB | 732 | `e86ee44c762b3a94` |
| `pack1_fred` | `TEDRATE` | `ok` | 8,853 | `1986-01-02..2022-01-21` | 288.3 KiB | 0 | `aa05689044786f6c` |
| `pack1_fred` | `USEPUINDXD` | `ok` | 14,241 | `1985-01-01..2023-12-28` | 413.7 KiB | 1,071 | `9faf291935aa0145` |
| `pack1_fred` | `WALCL` | `ok` | 1,098 | `2002-12-18..2023-12-27` | 47.7 KiB | 153 | `f0a677a344a81379` |
| `pack1_fred` | `WTREGEN` | `ok` | 1,098 | `2002-12-18..2023-12-27` | 47.8 KiB | 153 | `0a69801b2fcaf44c` |
| `pack2_cftc_cot` | `CFTC_COT_DISAGG` | `ok` | 2,745 | `2006-06-13..2023-12-19` | 172.3 KiB | 462 | `180705a268c309f0` |
| `pack2_cftc_cot` | `CFTC_COT_LEGACY` | `ok` | 17,170 | `1986-01-15..2023-12-19` | 963.4 KiB | 1,694 | `1c8e6a8d0323a6cd` |
| `pack2_cftc_cot` | `CFTC_COT_TFF` | `ok` | 6,703 | `2006-06-13..2023-12-19` | 369.1 KiB | 1,232 | `9f1359cd6d5332d6` |
| `pack3_ken_french` | `KF_DAILY_FACTORS_MERGED` | `ok` | 25,777 | `1926-01-26..2023-12-28` | 766.1 KiB | 690 | `17641b5c2bf4dbc2` |
| `pack3_ken_french` | `KF_FF3_DAILY` | `ok` | 25,648 | `1926-07-01..2023-12-28` | 629.3 KiB | 690 | `59a7f25d1f4bd1b1` |
| `pack3_ken_french` | `KF_FF5_DAILY` | `ok` | 15,228 | `1963-07-01..2023-12-28` | 410.2 KiB | 690 | `e92567fd6b7f438e` |
| `pack3_ken_french` | `KF_LT_REV_DAILY` | `ok` | 24,547 | `1930-03-20..2023-12-28` | 539.9 KiB | 690 | `0918d6cb8bd39e02` |
| `pack3_ken_french` | `KF_MOM_DAILY` | `ok` | 25,547 | `1926-11-03..2023-12-28` | 560.6 KiB | 690 | `0f16632a618b94e4` |
| `pack3_ken_french` | `KF_ST_REV_DAILY` | `ok` | 25,777 | `1926-01-26..2023-12-28` | 566.2 KiB | 690 | `a3351dafa1544728` |
| `pack4_binance_funding` | `BINANCE_UM_FUNDING_MARKET_AGG` | `ok` | 4,383 | `2020-01-01..2023-12-31` | 335.6 KiB | 3,195 | `2bd2e61ad1a9f29c` |
| `pack4_binance_funding` | `BINANCE_UM_FUNDING_PER_SYMBOL` | `ok` | 74,436 | `2020-01-01..2023-12-31` | 1.11 MiB | 61,449 | `77f3e8a1b80b3a90` |
| `pack5_finra_regsho` | `FINRA_CNMS_MARKET_BREADTH` | `ok` | 1,362 | `2018-08-01..2023-12-28` | 106.2 KiB | 736 | `21e68404f112f731` |
| `pack5_finra_regsho` | `FINRA_CNMS_SYMBOL_DAILY` | `ok` | 12,308,825 | `2018-08-01..2023-12-28` | 191.31 MiB | 7,934,297 | `02b535f360402e59` |

## Point-in-Time (PIT) Clock & FM-8 Isolation Specification

1. **Pack 1 (FRED):**
   - Dedicated US Federal OPM + XNYS business-day calendar prevents Federal Reserve holiday lookahead on Veterans Day, Columbus Day, Juneteenth (`>= 2021`), Thanksgiving, and observed Dec 31 New Year's Day (even when XNYS is open).
   - `WALCL` (millions USD) & `WTREGEN` (millions USD): Wednesday H.4.1 balance-sheet levels released Thursday `16:30 America/New_York` (`release_ts_ns`, shifted to next US Federal & XNYS business day `16:30 ET` on Thursday US holidays such as Veterans Day or Thanksgiving); US/CN equities strictly wait until the next XNYS session open (`avail_ts_ns`).
   - `RRPONTSYD` (billions USD): exact USD reconciliation `fed_net_liquidity_usd = WALCL*1e6 - WTREGEN*1e6 - RRPONTSYD*1e9` aligned strictly on `max(component release_ts_ns)` and `max(component avail_ts_ns)` with stable `mergesort` tie-breaking on `(avail_ts_ns, release_ts_ns)`.
   - `cross_market_fx_stress_bridge.parquet` persists per-feature `<fname>__avail_ts_ns` (and `<fname>__oldest_avail_ts_ns` for spreads) so true per-series `source_avail_ts_ns` and `STALE_PIT` TTL enforcement are never defeated by forward-filling onto the union grid.
   - `NFCI` / `ANFCI` (Friday obs, released Wed) & `STLFSI4` (Friday obs, released Thu) advance release dates past US Federal holidays before next XNYS open. `PCOPPUSDM` (monthly) uses `next_us_trading_session(month_end + 30d)`.
2. **Pack 2 (CFTC COT `1986->2023+`):**
   - Official `cftc.gov` historical ZIPs (Legacy `1986+`, TFF `2006+`, Disaggregated `2006+`) across 11 macro contracts (`SP500, NASDAQ100, UST_10Y, UST_30Y, GOLD, WTI_CRUDE, COPPER, EUR_FX, JPY_FX, USD_INDEX, CME_BTC`), stitched causally by highest observed `open_interest` per `(contract_key, obs_date)` in deterministic URL order.
   - Exact DST-aware `America/New_York` 3-business-day processing clock (`15:30 ET`, shifted to the next US Federal & XNYS business day whenever a Wed/Thu/Fri federal holiday or XNYS closure occurs — Thanksgiving, Veterans Day, Juneteenth, Good Friday, Dec 31 observed NYD), PLUS explicit official operational outage overrides (Oct 2013 shutdown, Dec 2018–Jan 2019 shutdown per CFTC PR `7864-19`, Feb–Mar 2023 ION cyberattack per CFTC PR `8662-23`) and conservative `>= 12`-day pre-Oct `1992` semi-monthly lag: `CRYPTO_24X7` and `CN_A` read `>= release_ts_ns` (exact public UTC release); `US_EQ` waits strictly until `next_us_trading_session(release_date)` open (`avail_ts_ns`).
3. **Pack 3 (Ken French Daily Factors `1926->2023+`):**
   - Official Dartmouth ZIPs (`F-F_Research_Data_Factors_daily`, `5_Factors_2x3_daily`, `Momentum`, `ST_Reversal`, `LT_Reversal`), converted `% -> decimal FP64`, `-99.99/-999 -> NaN`, tagged `OBSERVED_EXTERNAL_BENCHMARK`, strictly `US_EQ` only, `avail_ts_ns = T+1` XNYS session open.
4. **Pack 4 (Binance Vision UM Perpetual Funding):**
   - Every monthly ZIP across 20 liquid pairs verified fail-closed via SHA-256 `.CHECKSUM`, exact int64 settlement `avail_ts_ns` (never rounded backwards), interval-normalized (`funding_rate_8h_equiv`, `annualized_carry = rate * (24 / interval_h) * 365`), strictly confined to `MarketId.CRYPTO_24X7` + `InstrumentType.CRYPTO_PERP` (`FM-8 = 53`, zero bleed into `CRYPTO_SPOT` `FM-8 = 52`), with 8h-boundary (`<= 10m`) cross-sectional aggregates stamped at exact `max(constituent avail_ts_ns)`.
5. **Pack 5 (FINRA RegSHO CNMS Daily Short Sale Volume `2018-08->2023-12`):**
   - Parsed with `keep_default_na=False` (preserving literal tickers `NA` and `NULL`), enforcing `0 <= ShortExemptVolume <= ShortVolume <= TotalVolume`, exact `(obs_date, symbol)` deduplication summing exact `int64` volumes + FP64 ratios; `avail_ts_ns` strictly next XNYS trading session open (`T+1` `09:30 ET`) — NEVER same-day! (`2023-12-29` routes cleanly to Mode B with `avail_date = 2024-01-02`).

## Methodological, Vintage & Survivorship Bias Disclosures

- **Pack 1 (`USEPUINDXD` & Fed H.10 `DEX*` FX Series):** `USEPUINDXD` (Baker–Bloom–Davis daily US EPU) is tagged `REVISED_HISTORICAL_PROXY` (`is_strict_pit_eligible=False`) because newspaper archives are backfilled in batches with retroactive trailing 1–2 month revisions (`policyuncertainty.com`). FRED `DEXCHUS`, `DEXJPUS`, and `DEXUSEU` originate from Federal Reserve H.10 (published weekly Monday `16:15 ET` for the prior week's daily noon rates) and are tagged `OBSERVED_H10_NOON_FX_SPOT_PROXY` reflecting contemporaneous FX spot observability rather than H.10 statistical publication timing. Discontinued `TEDRATE` (last observation `2022-01-21`, LIBOR cessation) transitions honestly to `EraTag.STALE_PIT (0)` once `age_ns > daily_staleness_days`.
- **Pack 2 (CFTC Historical Regime & Operational Discontinuities):** `EUR_FX` (`099741`) spans the European Currency Unit (`ECU`) prior to `1999-01-01` and Euro FX thereafter. Pre-October `1992` CFTC reports were semi-monthly (mid-month and month-end) with ~6–11 calendar day reporting lags. Operational release delays occurred during the Oct `2013` and Dec `2018`–Jan `2019` US federal government shutdowns and the Feb–Mar `2023` ION Markets cyberattack.
- **Pack 3 (Ken French Retroactive CRSP Revisions):** The Ken French Data Library reconstitutes its entire `1926+` daily history monthly from current CRSP vintages (including 2005/2014 backfills and the 2025 CRSP CIZ migration; Akey–Robertson–Simutin vintage drift). All Pack 3 series are tagged `OBSERVED_EXTERNAL_BENCHMARK` rather than unrevised historical tape vintages.
- **Pack 4 (Crypto Perpetual Survivorship & Mode B `MATICUSDT` Delisting):** `PACK4_BINANCE_UM_SYMBOLS` tracks 20 modern liquid surviving contracts and excludes collapsed 2020–2023 perpetuals (`LUNAUSDT`, `FTTUSDT`, `SRMUSDT`). In Mode B, Binance delisted `MATICUSDT` on `2024-09-04` (POL migration), after which archives emit frozen `0.0001` post-delist rows; `PACK4_KNOWN_DELIST_CUTOFF_ISO` removes all post-`2024-09-04` zombie rows.
- **Pack 5 (FINRA Ticker Reuse Without CUSIP/PERMNO):** FINRA RegSHO CNMS files key solely on raw ticker strings without permanent CUSIP/PERMNO identifiers; tickers reused by new issuers after delisting share one `symbol` string unless joined via a point-in-time security master (`asset_uid`).

## Unresolved / Transparent Source Disclosures & Unavailable Endpoints

- **`pack1_fred/BAMLH0A3HYC` (`ok`):** ICE BofA FRED public window exposes rolling ~3-year history (honestly documented)
- **`pack1_fred/CROSS_MARKET_FX_STRESS_BRIDGE` (`ok`):** Strictly causal Pack 1 macro/liquidity/FX/commodity/stress UTC bridge
- **`pack1_fred/FED_NET_LIQUIDITY` (`ok`):** Exact USD WALCL*1e6 - WTREGEN*1e6 - RRPONTSYD*1e9 aligned strictly on max(avail_ts_ns)
- **`pack1_fred/TEDRATE` (`ok`):** Discontinued 2022-01-21 (LIBOR cessation); complete pre-cessation history preserved
- **`pack2_cftc_cot/CFTC_COT_LEGACY` (`ok`):** Harvested 11/11 official CFTC archives (US Federal & XNYS DST 15:30 ET PIT; causal highest-OI contract stitch)
- **`pack2_cftc_cot/CFTC_COT_TFF` (`ok`):** Harvested 11/11 official CFTC archives (US Federal & XNYS DST 15:30 ET PIT; causal highest-OI contract stitch)
- **`pack2_cftc_cot/CFTC_COT_DISAGG` (`ok`):** Harvested 11/11 official CFTC archives (US Federal & XNYS DST 15:30 ET PIT; causal highest-OI contract stitch)
- **`pack3_ken_french/KF_FF3_DAILY` (`ok`):** OBSERVED_EXTERNAL_BENCHMARK (US_EQ, T+1 XNYS open, decimal FP64)
- **`pack3_ken_french/KF_FF5_DAILY` (`ok`):** OBSERVED_EXTERNAL_BENCHMARK (US_EQ, T+1 XNYS open, decimal FP64)
- **`pack3_ken_french/KF_MOM_DAILY` (`ok`):** OBSERVED_EXTERNAL_BENCHMARK (US_EQ, T+1 XNYS open, decimal FP64)
- **`pack3_ken_french/KF_ST_REV_DAILY` (`ok`):** OBSERVED_EXTERNAL_BENCHMARK (US_EQ, T+1 XNYS open, decimal FP64)
- **`pack3_ken_french/KF_LT_REV_DAILY` (`ok`):** OBSERVED_EXTERNAL_BENCHMARK (US_EQ, T+1 XNYS open, decimal FP64)
- **`pack3_ken_french/KF_DAILY_FACTORS_MERGED` (`ok`):** Unified 1926+ US equity factor benchmarks (Mkt-RF,SMB,HML,RMW,CMA,Mom,ST_Rev,LT_Rev,RF)
- **`pack4_binance_funding/BINANCE_UM_FUNDING_PER_SYMBOL` (`ok`):** SHA-256 .CHECKSUM verified on 1523 monthly archives across 20 symbols (pre-listing 404s skipped=217, post-delist zombie rows filtered=2451) | prelisting_404_skipped=217
- **`pack4_binance_funding/BINANCE_UM_FUNDING_MARKET_AGG` (`ok`):** 8h-boundary 8h-equivalent cross-sectional crypto perp funding heat/dispersion at exact max(avail_ts_ns)
- **`pack5_finra_regsho/FINRA_CNMS_MARKET_BREADTH` (`ok`):** Fetched 2098/2098 XNYS trading days (strict T+1 XNYS session open PIT clock; 0 same-day lookahead!)
- **`pack5_finra_regsho/FINRA_CNMS_SYMBOL_DAILY` (`ok`):** Compact ZSTD-9 per-symbol daily FINRA CNMS short volume (int64 vols + FP64 ratio, T+1 open)

## Complete Mode A Parquet SHA-256 Receipt Table

| Relative Path (`modeA_pre2024/`) | Rows | Bytes | Date Span | `max(avail_ts_ns)` | SHA-256 |
|---|---:|---:|---|---:|---|
| `pack1_fred/cross_market_fx_stress_bridge.parquet` | 17,456 | 1,868,904 | `1954-07-01..2023-12-28` | `1703860200000000000` | `fdd79657cdb646fb7abf0a814a5badf9de6f917dc91e90f779ef70e7ab4b87f9` |
| `pack1_fred/fed_net_liquidity.parquet` | 3,740 | 250,285 | `2003-02-07..2023-12-28` | `1703860200000000000` | `90c52766d6486190bd2e93d116a6ef7732e6606c0d7d6d96fddb912a50848081` |
| `pack1_fred/fred_ANFCI.parquet` | 2,764 | 110,983 | `1971-01-08..2023-12-22` | `1703773800000000000` | `b986362f767c378e18934779c5d2af9b6076a94e0f27323b1029bf47bca57c3b` |
| `pack1_fred/fred_BAMLH0A3HYC.parquet` | 17 | 7,750 | `2023-12-05..2023-12-28` | `1703860200000000000` | `abcf5d259f03444ffa13d3c4038325c9eb76dde3525a77a0e049708bf65b0844` |
| `pack1_fred/fred_DCOILBRENTEU.parquet` | 8,401 | 300,540 | `1987-05-20..2023-12-28` | `1703860200000000000` | `e1c188a53533149b0a441c7b539f0c28bb8155ffc63a03c58d8d8c390c7f21f5` |
| `pack1_fred/fred_DCOILWTICO.parquet` | 8,827 | 315,509 | `1986-01-02..2023-12-28` | `1703860200000000000` | `a0ea213183c32bce3991ab4f9850c2e05a8c05f7444605689a9a2fd9fb0a6265` |
| `pack1_fred/fred_DEXCHUS.parquet` | 10,729 | 374,993 | `1981-01-02..2023-12-28` | `1703860200000000000` | `eb940d4fc47da045edcefce389bc2507d786f5f2f04430f50f647174431f28d1` |
| `pack1_fred/fred_DEXJPUS.parquet` | 13,283 | 462,836 | `1971-01-04..2023-12-28` | `1703860200000000000` | `19031fc57a7894d6740408072dbe2def08deb5503233290fa51b62da987ce56f` |
| `pack1_fred/fred_DEXUSEU.parquet` | 6,268 | 219,974 | `1999-01-04..2023-12-28` | `1703860200000000000` | `416c421772f1836f0c2ec861cfabde5cc63f5e16d0305a03196f8f3b2c20ec16` |
| `pack1_fred/fred_DFF.parquet` | 25,383 | 679,986 | `1954-07-01..2023-12-28` | `1703860200000000000` | `b6056f220419a0ca40882a11e76afb05d05b870970a4f8c0acd3f9dd3b9da8e7` |
| `pack1_fred/fred_NFCI.parquet` | 2,764 | 110,746 | `1971-01-08..2023-12-22` | `1703773800000000000` | `4e4d56f753ed813b2093d82987c47b430221c7bf53dba0588a7cf9ee18b4155f` |
| `pack1_fred/fred_PCOPPUSDM.parquet` | 382 | 22,415 | `1992-01-01..2023-10-01` | `1701441000000000000` | `3b13079d2c41cd29696d1b02ae502d943f4e64bccc41c3df7ab1235bd39cf47e` |
| `pack1_fred/fred_RRPONTSYD.parquet` | 2,650 | 100,287 | `2003-02-07..2023-12-28` | `1703860200000000000` | `1584c9025ea677514e186c7d73800ff87cb7b3926e0ae07dd6c75ea802eb3ead` |
| `pack1_fred/fred_SOFR.parquet` | 1,435 | 50,557 | `2018-04-03..2023-12-28` | `1703860200000000000` | `207d0563c446825dd36302d663310b0231fede14dc3a9360298208c7adfd5a47` |
| `pack1_fred/fred_STLFSI4.parquet` | 1,565 | 68,326 | `1993-12-31..2023-12-22` | `1703860200000000000` | `29e7f8ae407b15cf6d3e012d0a67edc540be2a6ba5ae7d2011c654f60e59219e` |
| `pack1_fred/fred_T10YIE.parquet` | 5,253 | 173,857 | `2003-01-02..2023-12-28` | `1703860200000000000` | `b9c890a982185f14d748d644a75af993e5596a15984f11efe6d934cdfdba7b5a` |
| `pack1_fred/fred_T5YIFR.parquet` | 5,253 | 173,692 | `2003-01-02..2023-12-28` | `1703860200000000000` | `e86ee44c762b3a94e87f5b39762e4fa76091df90604d98b8ccb8d0bcf628727d` |
| `pack1_fred/fred_TEDRATE.parquet` | 8,853 | 295,237 | `1986-01-02..2022-01-21` | `1643034600000000000` | `aa05689044786f6cb81713e0cb33d640b04fff46bb604c73a4ae84ef224b4c92` |
| `pack1_fred/fred_USEPUINDXD.parquet` | 14,241 | 423,637 | `1985-01-01..2023-12-28` | `1703860200000000000` | `9faf291935aa014507f097e6fffe7b45f93d3e98605e55f31044b94c1bbeea98` |
| `pack1_fred/fred_WALCL.parquet` | 1,098 | 48,818 | `2002-12-18..2023-12-27` | `1703860200000000000` | `f0a677a344a81379c6eeef42babbf15b217c779276dbc62ecabadacc553aebbd` |
| `pack1_fred/fred_WTREGEN.parquet` | 1,098 | 48,906 | `2002-12-18..2023-12-27` | `1703860200000000000` | `0a69801b2fcaf44c27503a107a84b88965b65309589e7c14c56e4cd6c89b8387` |
| `pack2_cftc_cot/cftc_cot_disagg_macro.parquet` | 2,745 | 176,452 | `2006-06-13..2023-12-19` | `1703601000000000000` | `180705a268c309f08d439c877cff653e9d242365079d79232715a75f37ed7cea` |
| `pack2_cftc_cot/cftc_cot_legacy_macro.parquet` | 17,170 | 986,527 | `1986-01-15..2023-12-19` | `1703601000000000000` | `1c8e6a8d0323a6cd49af6ba16e4eeead6b3cd19378a19936118d1d8e2ce3c2df` |
| `pack2_cftc_cot/cftc_cot_tff_macro.parquet` | 6,703 | 377,915 | `2006-06-13..2023-12-19` | `1703601000000000000` | `9f1359cd6d5332d6a34bdc4782dfed573a5820ff9ba0b6ae2da0aa875e7f94fd` |
| `pack3_ken_french/ken_french_daily_factors.parquet` | 25,777 | 784,522 | `1926-01-26..2023-12-28` | `1703860200000000000` | `17641b5c2bf4dbc2d7edab044a48c0f4d4756199160cba349405475af8579d30` |
| `pack3_ken_french/kf_ff3_daily.parquet` | 25,648 | 644,401 | `1926-07-01..2023-12-28` | `1703860200000000000` | `59a7f25d1f4bd1b156b3d942b368ad8bad296e9cec570c878b0c595644ac1c7c` |
| `pack3_ken_french/kf_ff5_daily.parquet` | 15,228 | 420,016 | `1963-07-01..2023-12-28` | `1703860200000000000` | `e92567fd6b7f438ec8e527ebaede9e7933ec8d93c2d3e39d367b4ac8ee7cd29f` |
| `pack3_ken_french/kf_lt_rev_daily.parquet` | 24,547 | 552,904 | `1930-03-20..2023-12-28` | `1703860200000000000` | `0918d6cb8bd39e0227dde38c543e9d254e8fbf433dbfc86255aebb49fe400a46` |
| `pack3_ken_french/kf_mom_daily.parquet` | 25,547 | 574,016 | `1926-11-03..2023-12-28` | `1703860200000000000` | `0f16632a618b94e4e4ef01d9f5b98a0ef28a78fdfad73e7d72cad1efced7260b` |
| `pack3_ken_french/kf_st_rev_daily.parquet` | 25,777 | 579,770 | `1926-01-26..2023-12-28` | `1703860200000000000` | `a3351dafa154472821d563f5320ad1c8fefeebd783922a54749ca52ca275ae51` |
| `pack4_binance_funding/binance_um_funding_market_aggregate.parquet` | 4,383 | 343,619 | `2020-01-01..2023-12-31` | `1704038400000000000` | `2bd2e61ad1a9f29cfc10671687f099bd286aeeb3d7d536d5c9dfaca758111b58` |
| `pack4_binance_funding/binance_um_funding_per_symbol.parquet` | 74,436 | 1,166,064 | `2020-01-01..2023-12-31` | `1704038400000000000` | `77f3e8a1b80b3a90359146bace7a785539a3411b38a1bcea4057d65a0b173dc5` |
| `pack5_finra_regsho/finra_cnms_market_breadth.parquet` | 1,362 | 108,762 | `2018-08-01..2023-12-28` | `1703860200000000000` | `21e68404f112f731bd8473c43a39d28a53f1ef27b1a88c8b0b9b68cfe66e6586` |
| `pack5_finra_regsho/finra_cnms_symbol_daily.parquet` | 12,308,825 | 200,600,722 | `2018-08-01..2023-12-28` | `1703860200000000000` | `02b535f360402e592a5d28b6d2edf92563a28f3ab68a95410d03b2bf08898bf6` |

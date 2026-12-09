# V15 Tier A Full-Disk 1-Minute (`1m`) Intraday Rescue Report

> Generated UTC: `2026-12-06T03:44:28+00:00` | Elapsed: `2612.37s` | Throughput: `1.51M bars/sec` | Final Manifest SHA-256: `34f250ea67e64caa`

## Executive Summary

Rescued **100% of all 55 unique `1m` archives on disk** (`3,932,326,404` source 1-minute bars -> `3,835,402,577` clean RTH bars, `96,923,822` quarantined bad/out-of-session bars, `5` Mode A midnight-completing boundary bars excluded) in native IEEE FP64 strictly causal format with zero raw-file duplication and zero afternoon lookahead (`Gate A = 0.000e+00`). Total persisted output under `v15_clean_data_layer/intraday_1m_rescued/` is **`133.58 MiB`** (soft cap `145 MiB` / hard ceiling `450 MiB`), with fail-closed Mode A seal (`< 2024-01-01T00:00:00Z`) **`True`**, Mode B isolation (`>= 2024-01-01T00:00:00Z`) **`True`**, canonical `AssetRegistryV15` join parity **`8,864`** shared UIDs verified (`0` mismatches), and real `DatasetEraAdapter.ingest(...)` **100% PASSED** across `F1`–`F5`.

## 1. Era-by-Era 1m Rescue Totals (100% Primary Counts)

| Era Bucket | Data Mode | Files | Raw `1m` Bars | Clean `1m` Bars | Quarantined | Zero-Vol/Halt | Extreme Jumps (>0.50) | Early-Close Late Dropped | Asset-Sessions | Trading Days | Partial Days |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `us_1926_1991_era_absent` | `modeA_pre2024` | 0 (honest `-1`) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 17,590 | 0 |
| `cn_1990_2005_era_absent` | `modeA_pre2024` | 0 (honest `-1`) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3,752 | 0 |
| `cn_2006_2023` | `modeA_pre2024` | 18 | 618,293,005 | 618,293,005 | 0 | 30,677,936 | 0 | 0 | 2,566,224 | 4,374 | 0 |
| `cn_2024_plus` | `modeB_live_t0` | 3 | 122,213,815 | 122,213,815 | 0 | 1,421,976 | 0 | 0 | 507,742 | 629 | 1 |
| `crypto_2024_plus` | `modeB_live_t0` | 1 | 223,200 | 223,200 | 0 | 0 | 0 | 0 | 155 | 31 | 0 |
| `crypto_pre2024` | `modeA_pre2024` | 1 | 223,195 | 223,195 | 0 | 0 | 0 | 0 | 155 | 31 | 1 |
| `us_1992_1999` | `modeA_pre2024` | 8 | 626,407,882 | 611,283,650 | 15,124,232 | 0 | 115,918 | 88,559 | 17,113,630 | 2,022 | 1 |
| `us_2000_2023` | `modeA_pre2024` | 24 | 2,564,965,302 | 2,483,165,712 | 81,799,590 | 0 | 74,825 | 234,952 | 15,092,730 | 6,037 | 3 |

## 2. Bad-Tick, OHLC-Violation & Exchange-Calendar Cleaner Breakdown

| Violation Category | Count Across All 55 `1m` Archives |
|---|---:|
| Non-positive / non-finite OHLC prices | `0` |
| OHLC geometry violations (`low > min(o,c)` or `high < max(o,c)`) | `0` |
| Extreme unsplit 1m jumps (`|log_ret| > 0.50`, accepted-tick ref) | `190,743` |
| Duplicate / non-monotonic timestamps | `0` |
| Sub-minute misaligned timestamps (`ts_ns % 60s != 0`) | `0` |
| Malformed vendor bar-end timestamps | `0` |
| Zero-volume / halt 1m bars (flagged, preserved cleanly) | `32,099,912` |
| Outside RTH session / closed holidays (XNYS/XSHG) / CN `13:00` | `96,409,568` |
| US NYSE early-close (`13:00` & `14:00 ET`) late prints dropped | `323,511` |
| CN lunch-break (`11:31–12:59 CST`) violations | `0` |
| Mode A midnight-completing boundary bars excluded (`2023-12-31 23:59Z`) | `5` |

## 3. Causality, Precision Boundary & Seal Proofs

- **Gate A 1m Prefix Causality Passed:** `True`
- **Causal Extractor Morning Max Abs Diff (after 100x afternoon volume + 1.4x price shock):** `0.000e+00`
- **Legacy Full-Day Volume Denominator Morning Leak (Positive Control):** `1.610278` (`detected=True`)
- **Mode A Seal Audit (`< 2024-01-01T00:00:00Z`):** `passed=True`, `violations=0`, `parquets=8`
- **Mode B Physical Isolation (`>= 2024-01-01T00:00:00Z`):** `passed=True`, `pre2024_leaks=0`, `parquets=7`
- **Partial / Early-Ending Sessions Flagged (`close_window_avail_ts_ns=-1`):** `6`
- **Cross-Archive Prior-Close Gap-Fill Anchors Stitched:** `144,626`
- **Canonical `AssetRegistryV15` Join Parity:** `modeA_assets=29,690`, `modeA_master_matched=8,049`, `shared_verified=8,864` (`0` splits)
- **Rescue Engine(s) Used:** `duckdb` (fail-closed dispatch; zero silent fallback)
- **IEEE Storage Precision Boundary:** Per-asset FP64 additive volatility fields (`rv_1m`, `bv_1m`, `jv_1m`, `rs_pos`, `rs_neg`, `signed_jump`) preserve exact FP64 additivity to 0 ULP (`rv_1m == rs_pos + rs_neg`), while independently reduced cross-sectional **means** (`mean_rs_pos + mean_rs_neg` vs `mean_rv_1m`) agree within standard FP64 rounding (observed max 4 ULP, `6.94e-18`) and independent cross-sectional **medians** (`median_rs_pos`, `median_rs_neg`, `median_rv_1m`) are order statistics and are not linearly additive; `market_session_1m_rescued_fp64`, `market_intraday_checkpoints_fp64`, and `crypto_1m_causal_prefix_fp64` persist full IEEE FP64; `per_asset_session_rescued/*` persist the 6 additive volatility fields in IEEE FP64 and auxiliary features in FP32; `causal_tod_20d_profiles_fp32` persists daily 1m profiles in FP32 promoted to FP64 on read.

## 4. Disk Budget, Per-Asset Reconciliation & Sub-Daily Catalog

- **Rescued Layer Total Disk Footprint:** `133.58 MiB` / `450.00 MiB` hard ceiling (`within_budget=True`)
- **Root `/` Free Space Before -> After:** `185.93 GiB` -> `195.97 GiB` (hard floor `>= 8.00 GiB`, per-asset shard floor `>= 12.00 GiB`, soft cap `145 MiB`)
- **Per-Asset Session Reconciliation:** `total_computed=35,280,636`, `selected_in_memory=3,639,916`, `committed_on_disk=135,259` (cap breakdown: `{'soft_cap_size': 50}`)
- **Hardlink Duplicate Archives Skipped (Inode Dedup):** `564` (discovery metadata read errors: `0`)

### Persisted Artifacts (`manifest_1m_sha256.json`)

| Partition | File | Rows | Size (MiB) | SHA-256 (prefix) |
|---|---|---:|---:|---|
| `modeA_pre2024` | `asset_uid_registry_modeA.parquet` | 29,690 | 1.27 | `9fc55b7f1590ef1a` |
| `modeA_pre2024` | `causal_tod_20d_profiles_fp32.parquet` | 4,232,470 | 31.09 | `2bf1ceed3de05256` |
| `modeA_pre2024` | `crypto_1m_causal_prefix_fp64.parquet` | 223,195 | 35.41 | `9f7adb7386d10781` |
| `modeA_pre2024` | `market_intraday_checkpoints_fp64.parquet` | 107,731 | 4.62 | `afbe8868f190e420` |
| `modeA_pre2024` | `market_session_1m_rescued_fp64.parquet` | 33,806 | 6.21 | `8f32cf43fec3d414` |
| `modeA_pre2024` | `per_asset_session_rescued/cn_2006_2023_rescued_fp32.parquet` | 48,600 | 6.01 | `49a2bfd85c93e8f6` |
| `modeA_pre2024` | `per_asset_session_rescued/crypto_pre2024_rescued_fp32.parquet` | 155 | 0.03 | `cfcb87eea74599ec` |
| `modeA_pre2024` | `per_asset_session_rescued/us_2000_2023_rescued_fp32.parquet` | 37,949 | 5.03 | `6f7a3a8efb8daec1` |
| `modeB_live_t0` | `asset_uid_registry_modeB.parquet` | 815 | 0.04 | `6d307d3f0e0229e8` |
| `modeB_live_t0` | `causal_tod_20d_profiles_fp32.parquet` | 192,239 | 1.44 | `d9df4d65b693f08d` |
| `modeB_live_t0` | `crypto_1m_causal_prefix_fp64.parquet` | 223,200 | 35.69 | `dff666ec41ed0784` |
| `modeB_live_t0` | `market_intraday_checkpoints_fp64.parquet` | 5,311 | 0.22 | `7797ab50c66e6973` |
| `modeB_live_t0` | `market_session_1m_rescued_fp64.parquet` | 660 | 0.36 | `2e1a6eaf649571b8` |
| `modeB_live_t0` | `per_asset_session_rescued/cn_2024_plus_rescued_fp32.parquet` | 48,400 | 5.99 | `4feaf250d90d92e7` |
| `modeB_live_t0` | `per_asset_session_rescued/crypto_2024_plus_rescued_fp32.parquet` | 155 | 0.03 | `59f0f4b762a18215` |

### Sub-Daily Catalog (`5m`/`15m`/`30m`/`1h`/`4h`, Read-Only Inventory)

| Timeframe | Unique Files | Total Rows | Raw Size (GiB) |
|---|---:|---:|---:|
| `15m` | 55 | 539,732,739 | 9.56 |
| `1h` | 59 | 210,739,436 | 4.81 |
| `30m` | 55 | 313,433,860 | 5.73 |
| `4h` | 55 | 63,351,865 | 1.34 |
| `5m` | 55 | 1,232,740,888 | 20.98 |

## 5. Pre-Training Bridge & `DatasetEraAdapter.ingest` Verification (`F1`–`F5`)

| Family | Era | Mode | Market | Batches | Shape | Shard Batches | Finite | Adapter Ingest | `ERA_ABSENT` Rows | Fresh `1m` Rows | Partial Rows |
|---|---|---|---|---:|---|---:|---|---|---:|---:|---:|
| `F1` | `dataset_1926` | `MODE_A_PRE2024` | `US` | 26 | `(1024, 1, 32)` | 2 | `True` | `True` | 17,590 | 8,055 | 4 |
| `F2` | `dataset_2000` | `MODE_A_PRE2024` | `US` | 6 | `(1024, 1, 32)` | 2 | `True` | `True` | 0 | 6,034 | 3 |
| `F3` | `dataset_2000` | `MODE_A_PRE2024` | `CN` | 6 | `(1024, 1, 32)` | 2 | `True` | `True` | 1,442 | 4,374 | 0 |
| `F4` | `dataset_2000` | `MODE_A_PRE2024` | `CRYPTO` | 1 | `(31, 1, 32)` | 2 | `True` | `True` | 0 | 30 | 1 |
| `F5` | `dataset_2000` | `MODE_B_LIVE_T0` | `CN` | 1 | `(629, 1, 32)` | 2 | `True` | `True` | 0 | 628 | 1 |

### Explicit Partial / Early-Ending Sessions (`P0-1`)

| Mode | Market | Session Date | Status | Raw Bars | Clean Bars | Sched Close (ns) | Max Clean Avail (ns) | Final Avail (ns) |
|---|---|---|---|---:|---:|---:|---:|---:|
| `modeA_pre2024` | `CRYPTO` | `2023-12-31` | `PARTIAL_MODE_A_SEAL_CUTOFF` | 7,195 | 7,195 | `-1` | `1704067140000000000` | `1704067140000000000` |
| `modeA_pre2024` | `US` | `1996-01-08` | `PARTIAL_EARLY_END` | 126,530 | 126,207 | `821134800000000000` | `821131980000000000` | `821134800000000000` |
| `modeA_pre2024` | `US` | `2022-09-30` | `PARTIAL_EARLY_END` | 533,584 | 514,573 | `1664568000000000000` | `1664565000000000000` | `1664581200000000000` |
| `modeA_pre2024` | `US` | `2023-03-10` | `PARTIAL_EARLY_END` | 448,100 | 417,081 | `1678482000000000000` | `1678479600000000000` | `1678496400000000000` |
| `modeA_pre2024` | `US` | `2023-03-13` | `PARTIAL_EARLY_END` | 234,883 | 221,907 | `1678737600000000000` | `1678737000000000000` | `1678752000000000000` |
| `modeB_live_t0` | `CN` | `2026-08-07` | `PARTIAL_EARLY_END` | 41,756 | 41,756 | `1786086000000000000` | `1786069260000000000` | `1786086000000000000` |

### US 2023 March DST Physical Verification (`2023-03-10` EST / `2023-03-13` EDT)

| Session Date | Status | Raw Bars | Clean Bars | Quarantined | Sched Close (ns) | Max Clean Avail (ns) | Final Avail (ns) |
|---|---|---:|---:|---:|---:|---:|---:|
| `2023-03-10` | `PARTIAL_EARLY_END` | 448,100 | 417,081 | 31,019 | `1678482000000000000` | `1678479600000000000` | `1678496400000000000` |
| `2023-03-13` | `PARTIAL_EARLY_END` | 234,883 | 221,907 | 12,976 | `1678737600000000000` | `1678737000000000000` | `1678752000000000000` |

## 6. Unresolved / Coverage Notes (Generated Dynamically from Final Run)

- **Pre-1m Historical Absence Bridge (`US`: 17,590 verified sessions; `CN`: 3,752 verified sessions including `2000–2005` modern store dates):** Earliest discovered authentic 1-minute equity tape on disk starts at `1992-01-02` (US) and `2006-01-04` (CN). Earlier sessions carry explicit `[ERA_ABSENT] = -1` / `intraday_1m_avail = 0` without any synthetic bars.
- **Mode B (`2024 -> HOY`) `1m` Coverage:** Discovered `cn_2024_plus` (`3` files, `122,213,815` raw bars, `629` trading days, `1` partial days), `crypto_2024_plus` (`1` files, `223,200` raw bars, `31` trading days, `0` partial days); no `2024+` 1m archive discovered for `US`.
- **Full Per-Asset & Minute-Level Granularity:** Within the compact disk budget (`145 MiB` soft cap / `450 MiB` hard ceiling; actual `133.58 MiB`, exact `140,072,749` bytes including manifests / `139,973,238` bytes excluding master manifest), 100% of all `3,932,326,404` source 1m bars (`35,280,636` asset-sessions across all `55` unique archives) are aggregated into FP64 market-session + causal checkpoint + daily lagged-20d TOD + canonical asset-UID registry parquets, plus merged minute-by-minute FP64 Crypto `1m` causal prefix tables (`223,195` Mode A + `223,200` Mode B bars, per-source row conservation verified). Per-asset US/CN shard writes are gated at `>= 12.0 GiB` free on `/` and `<= 145 MiB` soft cap (`135,259` committed on disk out of `3,639,916` selected in memory; cap breakdown `{'soft_cap_size': 50}`), while `V15Intraday1mPretrainFeeder.stream_raw_1m_session_causal()` provides compact columnar on-the-fly streaming of every raw 1m bar directly from read-only archives.

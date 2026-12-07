# V15 Purified & Sealed Dataset — Live Forensic Repair Ledger & Self-Containment Audit

**Executive Summary:** We materialized and cryptographically sealed a strictly causal (`0.000e+00` lookahead), idempotent, bit-exact reversible dataset copy at [`dataset_v15_purified_sealed/`](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/) using only **`1.553 GiB`** physical disk (`7.7×` under the `12.0 GiB` ceiling, **`157.79 GiB` free**), repairing **`107,478` US panel bars** (`102,235` traded + `5,243` untraded, `116,831` cells), **`47` CBOE `VIX.parquet` open-only inversions** (`0` fake wicks fabricated), **`3` FINRA literal `"NA"` symbols** (`+29,607` T+1 XNYS clock shifts split into Mode A `19,707` / Mode B `9,900`), and deriving **`9,536` exact FP64 Moody's `DBAA - DAAA` rows** (`CARBON-XSEAM-P1-4`) while leaving **100% (`11/11`) of watched original source files bit-for-bit untouched**. To support decision `#2480` (`A2` standalone V15 without deleting any legacy directory yet), this report also audits all **`5` external directory symlinks (`176` leaf files) + `154` external file symlinks = `330` leaf targets (`6.0456 GiB`, `0` dangling, `100%` same filesystem)** and documents the `--standalone {hardlink,copy}` CLI flag (with read-only pre-flight cycle/containment/`S_ISREG`/`EXDEV`/disk-budget checks & mid-flight rollback) plus unique unlinked data warnings (`store/US/century` `2.2G`, `dataset_v11_holdout_2024_*` `741M`, `blocks/{US,CN}` `39.8G`, raw text/1m archives `27.4G`).

- **Commit / Branch:** `v15-tier-a-foundations` (`HEAD = c059572b`, Commit 4 task `#2474` + addendum `#2480` + Pass 2 `#2491` + Pass 3 `#2503`)
- **Timestamp (UTC):** `2026-12-06T22:03:57.426335+00:00` (`schema_version = v15.purified_sealed.1.0`)
- **Pure IEEE FP32/FP64 (`#1934`):** Zero `BF16`, `FP16`, `FP8`, `TF32`, or `torch.amp.autocast`.
- **Execution Mode:** Polite CPU-only (`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10`).
- **Artifacts Created (3 new repo files; 0 existing/tracked/Commit-3 files edited):**
  - Pipeline & CLI: [v15_materialize_purified_dataset.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/v15_materialize_purified_dataset.py) (`3,313` lines · `139,231` B)
  - Verification Suite: [test_v15_materialize_purified_dataset.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_materialize_purified_dataset.py) (`1,667` lines · `76,735` B · **`35 passed in 6.66s`**, `-W error`)
  - This Ledger Report: [v15_purified_dataset_repair_ledger.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/reports/v15_purified_dataset_repair_ledger.md)
- **Sealed Manifests & Metadata:**
  - [README_SEAL.json](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/README_SEAL.json)
  - [manifest_modeA_pre2024_sha256.json](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/manifests/manifest_modeA_pre2024_sha256.json) (`302` entries)
  - [manifest_modeB_2024plus_sha256.json](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/manifests/manifest_modeB_2024plus_sha256.json) (`41` entries)
  - [manifest_source_readonly_proof_sha256.json](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/manifests/manifest_source_readonly_proof_sha256.json) (`11/11` untouched)
  - [large_stores_readonly_audit.json](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/manifests/large_stores_readonly_audit.json) (`cloned: false`)
  - [cell_repair_ledger.parquet](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/ledger/cell_repair_ledger.parquet) (`116,884` rows · `2.45 MiB`)
  - [us_top_cliffs_forensic_review.parquet](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/ledger/us_top_cliffs_forensic_review.parquet) (`8,882` rows · `0.64 MiB`)

---

## 1. Master BEFORE → AFTER Summary Table (All Dataset Layers)

| Dataset Layer | Scope / Shape / Dates | BEFORE Anomalies (Live Disk Scan) | AFTER (`dataset_v15_purified_sealed/`) | Action & Materialization | Reversible? |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **`panels/US`** (`dataset_v14_complete`) | `6,037 × 15,300` (`92,366,100` cells, `float32`, `2000-01-03..2023-12-29`, Mode A) | `95,756` OHLC inversions (`94,522` traded + `1,234` untraded; `H<L=2`, `L>min=51,701`, `H<max=53,312`); `11,719` partial-NaN (`7,712` traded + `4,007` untraded); `3` non-positive finite prices (`1` traded `WMLP`, `2` untraded `GBB`/`BLJ`); `0` `±Inf`; `0` neg vol | **`0` `H<L`, `0` `L>min(O,C)`, `0` `H<max(O,C)`, `0` non-pos prices, `0` `±Inf`, `0` neg vol, `0` traded partial-NaN, `0` all partial-NaN** (`32,339,094` fully finite cells; `31,728,619` traded) | Atomic repaired `open/high/low/close_adj.npy` + `quality_flags_u16.npy`; `16` clean companion files symlinked | **YES** (exact `uint32` SHA-256 `4/4`) |
| **`panels/CN`** (`dataset_v14_complete`) | `5,816 × 5,318` (`30,929,488` cells, `float32`, `2000-01-04..2023-12-29`, Mode A) | `0` inversions, `0` partial-NaN, `0` non-pos, `0` `±Inf`, `0` neg vol (`13,805,609` finite; `13,698,928` traded) | `0` violations (100% clean) | Directory symlink (`25` files, `1.9881 GiB`) | N/A (unmodified) |
| **`century/v13`** (`dataset_v14_complete`) | `4` files (`130.67 MiB`; `century_pre2000_panel_CN.parquet` `822,568` rows) | `0` IEEE `NaN`/`±Inf` (Arrow warm-up nulls on `ret_1d`/`mom_*`/`vol_*`/`target_next_ret_1d` only) | `0` violations | Directory symlink (`4` files, `0.1276 GiB`) | N/A (unmodified) |
| **`grid/`** (`dataset_v14_complete`) | `8` files (`0.57 MiB`) | `0` anomalies | `0` violations | Directory symlink (`8` files, `0.0006 GiB`) | N/A (unmodified) |
| **`store/CRYPTO`** & **`blocks/CRYPTO`** | `93` + `46` = `139` files (`0.5936 GiB`) | `0` anomalies | `0` violations | Directory symlinks (`139` files, `0.5936 GiB`) | N/A (unmodified) |
| **`D2` `VIX.parquet`** (`macro_cboe`) | `8,574` rows (`float64`, Mode A) | **`47` open-only OHLC inversions** (`27` `L>O`, `20` `H<O`, `0` close breach, `0` `H<L`, `0` non-pos) | **`0` inversions** (`20` corrupt opens clamped without stretching `[L,H]`; `16` minor low + `11` minor high extended) | Atomic repaired `VIX.parquet` + `VIX_quality_flags_u16.npy` | **YES** (exact `uint64`) |
| **`D2` `finra_cnms_shortvol_sample.parquet`** | `29,607` rows (`2023-12-27..29`) | **`3` `null` symbols** (pandas `"NA"` parse glitch for Nano Labs); same-day `avail_date` clock (`2023-12-29` crosses Mode B under `T+1` XNYS open!) | **`0` null symbols** (`3` literal `"NA"` restored); **all `29,607` shifted to `T+1` XNYS open (`14:30 UTC`)**; split into **Mode A `19,707`** (`2023-12-27..28`) + **Mode B `9,900`** (`2023-12-29 → 2024-01-02T14:30Z`) | Atomic Mode A + Mode B split Parquets; tagged `LEGACY_SAMPLE_USE_B9_PRIMARY` | **YES** (`.equals()` exact) |
| **`D2` `moodys_baa_aaa_spread_pct.parquet`** *(NEW — `CARBON-XSEAM-P1-4`)* | Derived from `DBAA` (`9,536` rows) & `DAAA` (`10,295` rows) | ICE BofA OAS (`BAMLC0A0CM`, `BAMLH0A0HYM2`, `fred_BAMLH0A3HYC`) have only `17–18` Mode A rows (`0.097%` coverage) | **Mode A: `9,536` exact FP64 rows** (`1986-01-02..2023-12-28`, spread `0.50%..3.50%`, `avail_ts_ns = max(DBAA, DAAA)`); **Mode B: `0`-row schema-identical placeholder** (`AWAITING_MODE_B_DBAA_DAAA_HARVEST`) | Atomic derived Parquets (`value` FP64 + `value_fp32` mirror); zero synthetic OAS backfill | Derived deterministically |
| **`D2` remaining `modeA_pre2024` Parquets** | `46` Parquets (`60,887,687` B · `0.0567 GiB`) | `0` anomalies (ICE BofA tagged `LOW_COVERAGE_MODE_A`) | `0` violations | File symlinks (`46` files) | N/A (unmodified) |
| **`D3` `full_dataset_overlays/`** | `15` files (`14` Mode A + `1` `modeB_inventory_only.json`, `0.0183 GiB`) | `0` anomalies | `0` violations | File symlinks (`15` files) | N/A (unmodified) |
| **`D9` `intraday_1m_rescued/`** | `10` Parquets (`5` Mode A + `5` Mode B, `0.1136 GiB`) | `0` anomalies | `0` violations | File symlinks (`10` files) | N/A (unmodified) |
| **`B9` `v15_high_density_sources/`** | `67` Parquets (`34` Mode A + `33` Mode B, `20,718,717` total rows, `330,526,957` B · `0.3078 GiB`) | `0` IEEE `NaN`/`±Inf`, `0` null symbols, `0` Mode A/B leaks, `5/5` composite PKs `100%` unique | `0` violations + semantic manifest tags (`NON_STRICT_PIT_QUARANTINE`, `LOW_COVERAGE_MODE_A`, `PRIMARY_CANONICAL_FINRA`) | File symlinks (`67` files) | N/A (unmodified) |
| **`store/{US,CN}` & `blocks/{US,CN}`** | `85.043 GiB` (`91.31 GB`, `5,235` files, `169` chunks) | `EPR-C 2012-12-28` `price_raw=1.9081` propagated in `store/US/modern/chunk_00027` (`prices.npy` `0` NaN/Inf, `max_abs=3.754`) | **NOT cloned** (saves `85.04 GiB`!); documented in `large_stores_readonly_audit.json` + §6 on-read binding | Read-only audit only | N/A (unmodified) |

---

## 2. Exact Arithmetic Reconciliations & Ledger Breakdown

Every count reconciles to the single cell against our independent `239.49s` read-only forensic scan (`c4_forensic_diagnose.json`):

1. **US Panel Traded Repaired Bars:** `94,522` (`any_ohlc_inv`) `+ 7,712` (`partial_nan_ohlc`) `+ 1` (`WMLP L=0.0`, where `0.0 <= min(O, C)` so excluded from `any_ohlc_inv`) **`= 102,235` exact**.
2. **US Panel Untraded Repaired Bars:** `1,234` (`95,756 - 94,522`) `+ 4,007` (`partial_nan_ohlc`) `+ 2` (`GBB`, `BLJ` where `O=L=0.0 <= H=C`) **`= 5,243` exact**.
3. **US Panel Post-Repair Fully Finite Cells:** `32,327,376` (BEFORE) `+ 11,719` (`partial_nan_ohlc`) `- 1` (untraded orphan `H`-only `TMPO` bar `0.02 → NaN`) **`= 32,339,094` exact**.
4. **Unified Reversible Cell Ledger (`116,884` rows · `2,565,456` B zstd Parquet):**
   - `dataset_v14_complete/panels/US`: `low_adj` **`62,438`** + `high_adj` **`52,640`** + `open_adj` **`1,752`** + `close_adj` **`1`** = **`116,831`** rows.
   - `VIX.parquet`: `open` **`20`** + `low` **`16`** + `high` **`11`** = **`47`** rows.
   - `finra_cnms_shortvol_sample.parquet`: `symbol` **`3`** + `avail_date_and_ts_ns_rule` **`3`** = **`6`** rows.
   - **Total:** `116,831 + 47 + 6` **`= 116,884` exact**.
5. **Why `close_adj` Was Modified ONLY ONCE (`EPR-C 2012-12-28`) Across `32,339,094` Bars:**
   - Full chunked scan of all **`18,999` strictly single-close-only inversions** (`9,329` `c<L` + `9,670` `c>H` with `L <= O <= H`) — as well as the `28,255` one-sided count including the `9,256` straddling bars — proved: **`max_rel = 0.009757` (`0.976%`), `0` exceed `5%`, `0` exceed `25%`**.
   - Every single-close breach in `panels/US` is a sub-1% closing-auction rounding offset resolved via minimal envelope extension (`L` or `H`), whereas **100% of severe `5%–166,400×` single-print corruptions (`1,213` clamped bars) were `open_adj` opening quotes** (plus `EPR-C`'s `0.1×` decimal shift on `H` and `C`).

---

## 3. Root-Cause Anatomy of `dataset_v14_complete/panels/US`

### 3.1 Secondary Vendor Block Localization (`col >= 4,213`)
- Base universe (`col 0..4,212`, `4,213` tickers): **`0` OHLC inversions**.
- Secondary vendor block (`col 4,213..15,299`): **100% (`95,756 / 95,756`)** of OHLC inversions across `3,888` columns (`3,884` traded, `min_col = 4,213`, `max_col = 15,284`; `352` untraded, `min_col = 4,311`, `max_col = 15,252`).
- Partial-NaN breakdown (`11,719` total):
  - Traded (`7,712`): `0111` (`O=NaN`): **`499`** (e.g., `LLEN` `col=10151`); `1101` (`L=NaN`): **`7,213`**; `H=NaN`: `0`; `C=NaN`: `0`.
  - Untraded (`4,007`): `1101` (`L=NaN`): **`3,952`**; `0001` (`C`-only): **`38`**; `1001` (`O,C`): **`16`**; `0100` (orphan `H`-only `TMPO` `0.02`, masked to all-`NaN`): **`1`**.
- **Mutually exclusive** Open/Close inversion anatomy (`H >= L > 0`, all finite, **no double-counting**):
  - `o_only_below_l` (`O<L`, `L<=C<=H`): **`26,324`**
  - `o_only_above_h` (`O>H`, `L<=C<=H`): **`27,847`**
  - `c_only_below_l` (`C<L`, `L<=O<=H`): **`9,329`**
  - `c_only_above_h` (`C>H`, `L<=O<=H`): **`9,670`**
  - `both_below_l` (`O<L` & `C<L`): **`6,791`**
  - `both_above_h` (`O>H` & `C>H`): **`6,537`**
  - `straddling`: **`9,256`** (`4,712` `O<L & C>H` + `4,544` `C<L & O>H`)
  - **Exact sum:** `26,324 + 27,847 + 9,329 + 9,670 + 6,791 + 6,537 + 9,256 = 95,754` (`+ 2` `H<L` = **`95,756`** exact; `6,791 + 6,537 + 9,256 = 22,584` = `FLAG_BOTH_OC_OUTSIDE_RANGE` exact!). *(One-sided marginal counts with straddling included: `o_below_only = 31,036`, `o_above_only = 32,391`, `c_below_only = 13,873`, `c_above_only = 14,382`.)*

### 3.2 Relative Breach Quantiles & Bucket Histograms (BEFORE)

| Quantile | `rel_breach_low` (`(L - min(O,C))/L`, `n=51,700`) | `rel_breach_high` (`(max(O,C) - H)/H`, `n=53,310`) |
| :---: | :---: | :---: |
| `p10` | `0.042%` (`0.000419`) | `0.043%` (`0.000430`) |
| `p25` | `0.110%` (`0.001099`) | `0.115%` (`0.001146`) |
| **`p50`** | **`0.283%`** (`0.002830`) | **`0.297%`** (`0.002965`) |
| `p75` | `0.663%` (`0.006634`) | `0.747%` (`0.007468`) |
| `p90` | `1.574%` (`0.015738`) | `1.802%` (`0.018018`) |
| `p95` | `2.548%` (`0.025478`) | `2.964%` (`0.029637`) |
| `p99` | `6.400%` (`0.063997`) | `7.093%` (`0.070930`) |
| `p99.9` | `26.526%` (`0.265261`) | `31.702%` (`0.317022`) |
| **`max`** | **`99.9994%`** (`PETQ O=0.0001 vs L=16.64`) | **`3,759,338%`** (`EMX O=100,001.05 vs H=2.66`) |

| Relative Breach Bucket | Low Count | High Count |
| :--- | ---: | ---: |
| `(0, 1e-6]` | `0` | `0` |
| `(1e-6, 1e-5]` | `18` | `21` |
| `(1e-5, 1e-4]` | `949` | `950` |
| `(1e-4, 1e-3]` | `10,822` | `10,788` |
| `(1e-3, 5e-3]` | `23,771` | `23,675` |
| `(5e-3, 0.01]` | `7,478` | `7,556` |
| `(0.01, 0.02]` | `4,925` | `5,725` |
| `(0.02, 0.05]` | `2,952` | `3,523` |
| `(0.05, 0.10]` | `577` | `796` |
| `(0.10, 0.25]` | `154` | `209` |
| `(0.25, 0.50]` | `14` | `41` |
| `(0.50, 1.00]` | `40` | `7` |
| `(1.00, +inf)` | `0` | `19` |

### 3.3 `OHLCVRepairFlag` 16-Bit Bitmask Counts (`quality_flags_u16.npy`)

| Bit | Flag Name | US Panel Cell Count | Meaning |
| :---: | :--- | ---: | :--- |
| `0` | `FLAG_PARTIAL_NAN_REPAIRED` | `11,719` | Partial-NaN bar completed causally (`11,718`) or orphan `H`-only masked (`1`) |
| `1` | `FLAG_ZERO_LOW_REPAIRED` | `3` | `L_t <= 0` glitch repaired (`WMLP`, `GBB`, `BLJ`) |
| `2` | `FLAG_ZERO_OPEN_REPAIRED` | `2` | `O_t <= 0` glitch repaired (`GBB`, `BLJ`) |
| `3` | `FLAG_HL_SWAPPED` | `1` | Genuine inverted H/L swapped (`AMCA`, ratio `1.025 < 5.0`) |
| `4` | `FLAG_DECIMAL_SHIFT_QUARANTINED` | `1` | Order-of-magnitude `H<L` decimal shift (`EPR-C`, ratio `9.908 >= 5.0`) |
| `5` | `FLAG_CORRUPT_OPEN_CLAMP` | `1,213` | Corrupt isolated open print clamped into `[L_t, H_t]` (no fake wick!) |
| `6` | `FLAG_CORRUPT_CLOSE_CLAMP` | `1` | Corrupt close print clamped (`EPR-C 2012-12-28` only) |
| `7` | `FLAG_ENVELOPE_LOW_EXTEND` | `51,215` | Minor auction/gap breach extended `L_t` downward |
| `8` | `FLAG_ENVELOPE_HIGH_EXTEND` | `52,583` | Minor auction/gap breach extended `H_t` upward |
| `9` | `FLAG_BAD_TICK_LOW_VOL` | `1,031` | Non-destructive causal annotation: low-vol `|r|>50%` jump |
| `10` | `FLAG_UNADJUSTED_SPLIT_CANDIDATE` | `1,352` | Non-destructive causal split ratio sentinel (`|r|>30%`, `±5%` tol, low body/dvol) |
| `11` | `FLAG_GENUINE_SHOCK` | `7,465` | Non-destructive causal high-volume / confirmed dollar-volume shock |
| `12` | `FLAG_BANKRUPTCY_DELIST_PRESERVED` | `509` | Non-destructive `p_ruin` distress bar (`close_adj <= $1`, drop `>50%`) |
| `13` | `FLAG_PENNY_TAIL` | `576` | Non-destructive sub-dime (`<$0.10`) microstructure annotation |
| `14` | `FLAG_BOTH_OC_OUTSIDE_RANGE` | `22,584` | Both `O_t` and `C_t` originally outside `[L_t, H_t]` |
| `15` | `FLAG_UNPHYSICAL_QUOTE_QUARANTINED` | `19` | `>10×` stub quote clamps (`15`) + `EPR-C` (`1`) + `>100×` low-vol cliffs (`3`) *(Pass 2 `P2-2`: cleared `3` `1.25×–1.33×` Step-`4c` bars `MLPZ`/`MOXC`)* |

*(Note: Multiple bits can be set on the same cell, e.g., `EPR-C` carries `0x8050` = `DECIMAL_SHIFT | CORRUPT_CLOSE_CLAMP | UNPHYSICAL_QUOTE_QUARANTINED`.)*

### 3.4 Key Live BEFORE → AFTER Witness Cells (`panels/US`)

| Ticker (col) | Date | `C_{t-1}` | Vol | BEFORE `[O, H, L, C]` | AFTER `[O', H', L', C']` | Flags (hex) | Outcome |
| :--- | :---: | ---: | ---: | :--- | :--- | :---: | :--- |
| **`EPR-C`** (`7284`) | `2012-12-28` | `18.983` | `8,934` | `[19.029, 1.9081, 18.905, 1.9081]` | `[19.029, 19.029, 18.905, 18.983]` | `0x8050` | `0.1×` decimal shift quarantined (NOT swapped!) |
| **`AMCA`** (`4608`) | `2020-09-25` | `28.449` | `7` | `[29.218, 28.492, 29.218, 29.218]` | `[29.218, 29.218, 28.492, 29.218]` | `0x0008` | Genuine H/L swap repaired |
| **`WMLP`** (`14947`) | `2010-08-05` | `96.380` | `77,168` | `[97.017, 97.017, 0.0, 95.960]` | `[97.017, 97.017, 95.960, 95.960]` | `0x0002` | Traded zero-low repaired |
| **`GBB`** (`8028`) | `2007-05-08` | `NaN` | `0` | `[0.0, 50.0, 0.0, 50.0]` | `[50.0, 50.0, 50.0, 50.0]` | `0x0006` | Untraded `O=L=0` repaired |
| **`BLJ`** (`5373`) | `2008-02-07` | `12.138` | `0` | `[0.0, 12.138, 0.0, 12.138]` | `[12.138, 12.138, 12.138, 12.138]` | `0x0006` | Untraded `O=L=0` repaired |
| **`EMX`** (`7223`) | `2012-02-24` | `2.620` | `28,708` | `[100001.05, 2.66, 2.52, 2.60]` | `[2.66, 2.66, 2.52, 2.60]` | `0x8020` | NASDAQ stub clamped (`37,594×`, `H` untouched!) |
| **`PETQ`** (`11792`) | `2020-03-16` | `21.820` | `604,252` | `[0.0001, 19.49, 16.64, 17.21]` | `[16.64, 19.49, 16.64, 17.21]` | `0x8020` | Stub quote clamped (`166,400×`, `L` untouched!) |
| **`LLEN`** (`10151`) | `2014-04-23` | `0.410` | traded | `[NaN, 0.63, 0.36, 0.59]` | `[0.41, 0.63, 0.36, 0.59]` | `0x0001` | Traded `0111` `O=NaN` anchored to `C_{t-1}` |
| **`TMPO`** | untraded | — | `0` | `[NaN, 0.02, NaN, NaN]` | `[NaN, NaN, NaN, NaN]` | `0x0001` | Sole orphan `H`-only bar masked to all-`NaN` |
| **`FUBC`** (`7944`) | `2008-04-16` | `7.679` | `0` | `[7.6785, 21.1159, 21.1159, 7.6785]` | `[7.6785, 21.1159, 7.6785, 7.6785]` | `0x4080` | Stale `H=L`; `O=C` preserved via `L` extend |
| **`TPST`** (`14207`) | `2023-10-11` | `0.01599` | `2.595B` | `[0.142, 0.6513, 0.1213, 0.6513]` | **IDENTICAL (0 bits changed)** | `0x2800` | `+3,972.5%` genuine biotech shock preserved |
| **`AAPL`** (`10`) | `2000-09-29` | `0.805` | `7.422B` | `[0.4241, 0.4364, 0.3818, 0.3875]` | **IDENTICAL (0 bits changed)** | `0x1800` | `-51.87%` earnings shock preserved* |
| **`CLAR`** (`6066`) | `2012-04-09` | `9.230` | `5,333` | `[0.0015, 0.0015, 0.0015, 0.0015]` | **IDENTICAL (annotated only)** | `0xa200` | `-99.98%` low-vol (`vr=0.07×`) quarantined flag |
| **`INVA`** (`9268`) | `2012-04-09` | `23.070` | `700,000` | `[0.0095, 0.0095, 0.0085, 0.0085]` | **IDENTICAL (annotated only)** | `0xa200` | `-99.96%` low-vol (`vr=1.38×`) quarantined flag |

*\*Other top `>5×` corrupt open clamps (`23` total): `ELLO` (`0.0001→5.78`), `KBSF` (`199,999.98→8.30`), `BRG` (`204,417.83→13.41`), `IBA` (`204,039.84→22.36`), `AXO` (`199,999.98→24.65`), `MYT` (`199,999.98→30.72`), `BTB` (`199,999.98→30.72`), `AIC` (`0.00226→8.39`), `GXTG` (`0.01→23.99`), `SMED` (`0.0096→5.00`), `ZNH` (`0.06→21.98`), `YTEN` (`0.0126→1.83`). Note on `AAPL 2000-09-29`: `close_adj` is split-adjusted (`$0.387 <= $1.00`, raw unadjusted `$25.75`), so it carries both `FLAG_GENUINE_SHOCK` and `FLAG_BANKRUPTCY_DELIST_PRESERVED` with zero price alteration — see §9.*

### 3.5 Non-Destructive `|r_t| > 50%` Causal Cliff Taxonomy (`8,882` Rows)

All `8,882` valid-envelope extreme return bars are **preserved byte-exact** and classified strictly causally (after fixing `42` mechanical `C_t * V_t` low-share-volume `GENUINE_SHOCK` misclassifications by requiring `vol_ratio >= 1.0` when `hi_dvol` fires):

| Classification | Count | Share | Notes |
| :--- | ---: | ---: | :--- |
| `GENUINE_SHOCK` | `6,945` | `78.19%` | High share volume (`>=3×`) or high dollar volume (`>=5×` with `vr>=1×`) |
| `BAD_TICK_LOW_VOL` | `919` | `10.35%` | Low-volume extreme jump / non-canonical reorg |
| `BANKRUPTCY_DELIST_PRESERVED` | `489` | `5.51%` | Real `p_ruin` distress tail (`close_adj <= $1`, drop `>50%`) |
| `UNADJUSTED_SPLIT_CANDIDATE` | `460` | `5.18%` | Matches canonical split ratio within `±5%`, low intraday body (`<=15%`) |
| `PENNY_TAIL` | `66` | `0.74%` | Sub-dime (`<$0.10`) low-vol jump/rebound |
| `UNPHYSICAL_QUOTE_QUARANTINED` | `3` | `0.03%` | `>100×` / `<0.01×` low-vol jump from `C_{t-1} >= $1`: `CLAR 2012-04-09`, `INVA 2012-04-09`, `AMR 2019-06-14` |
| **Total** | **`8,882`** | **`100.00%`** | Raw scan had `8,876` (`-2` `EPR-C` repaired false cliffs `+ 8` newly completed traded partial-NaN bars) |

**Top 15 Cliffs by `|simple_ret|` (Updated Causal Taxonomy):**

| Ticker | Date | `C_{t-1}` | `C_t` | `simple_ret` | `vol_ratio` | `dvol_ratio` | Classification |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `CLAR` | `2012-04-10` | `0.0015` | `9.07` | `+604,566.6%` | `1.70×` | `1.55×` | `PENNY_TAIL` |
| `INVA` | `2012-04-10` | `0.0085` | `20.99` | `+246,841.2%` | `0.96×` | `1.07×` | `PENNY_TAIL` |
| `CLAR` | `2011-05-17` | `0.0070` | `7.66` | `+109,328.6%` | `0.97×` | `1.07×` | `PENNY_TAIL` |
| `AMR` | `2019-06-13` | `0.1559` | `52.69` | `+33,697.3%` | `0.07×` | `24.63×` | `BAD_TICK_LOW_VOL` *(fixed from `GENUINE_SHOCK`!)* |
| `AMPY` | `2016-10-24` | `0.11663` | `18.87` | `+16,078.6%` | `0.22×` | `41.11×` | `BAD_TICK_LOW_VOL` |
| `RSLS` | `2018-11-08` | `0.0197` | `1.94` | `+9,747.7%` | `0.65×` | `42.83×` | `PENNY_TAIL` |
| `PCO` | `2017-12-05` | `6.97` | `660.0` | `+9,369.2%` | `0.13×` | `12.12×` | `BAD_TICK_LOW_VOL` |
| `BCEI` | `2017-05-01` | `0.505` | `39.2` | `+7,662.4%` | `0.61×` | `23.32×` | `BAD_TICK_LOW_VOL` |
| `TAM` | `2013-04-18` | `0.214` | `14.55` | `+6,699.1%` | `126.29×` | `8,507.31×` | `GENUINE_SHOCK` |
| `ADYX` | `2013-11-19` | `0.079` | `4.21` | `+5,229.1%` | `0.24×` | `11.83×` | `PENNY_TAIL` |
| `KLDO` | `2023-02-06` | `0.0002` | `0.0099` | `+4,850.0%` | `0.48×` | `9.09×` | `UNADJUSTED_SPLIT_CANDIDATE` |
| `NTN` | `2016-06-17` | `0.1035` | `4.89` | `+4,624.6%` | `0.82×` | `24.69×` | `BAD_TICK_LOW_VOL` |
| `SLS` | `2019-11-08` | `0.136` | `5.75` | `+4,127.9%` | `0.16×` | `7.13×` | `BAD_TICK_LOW_VOL` |
| `TDS` | `2005-05-16` | `0.54928` | `22.385` | `+3,975.2%` | `0.92×` | `35.86×` | `UNADJUSTED_SPLIT_CANDIDATE` |
| `TPST` | `2023-10-11` | `0.015993` | `0.65133` | `+3,972.5%` | `1,452.80×` | `38,613.27×` | `GENUINE_SHOCK` |

**Top 10 Negative Cliffs:** `CLAR 2012-04-09` (`9.23→0.0015`, `-99.98%`, `vr=0.07×`, `UNPHYSICAL_QUOTE_QUARANTINED`), `INVA 2012-04-09` (`23.07→0.0085`, `-99.96%`, `vr=1.38×`, `UNPHYSICAL_QUOTE_QUARANTINED`), `AMR 2019-06-14` (`52.69→0.1569`, `-99.70%`, `vr=1.04×`, `UNPHYSICAL_QUOTE_QUARANTINED`), `KGJI 2021-09-17` (`0.02→0.0001`, `-99.50%`, `BANKRUPTCY_DELIST_PRESERVED`), `LMNL 2012-10-19` (`16.5→0.152`, `-99.08%`, `vr=3.63×`, `BANKRUPTCY_DELIST_PRESERVED`), `CHMT 2010-11-10` (`1028.7→15.5`, `-98.49%`, `vr=92.86×`, `GENUINE_SHOCK`), `KLDO 2022-07-21` (`0.0473→0.0013`, `-97.25%`, `vr=29.48×`, `BANKRUPTCY_DELIST_PRESERVED`), `ROSE 2022-06-10` (`362.4→10.05`, `-97.23%`, `vr=1.03×`, `BAD_TICK_LOW_VOL`), `AXON 2018-11-06` (`60.44→2.02`, `-96.66%`, `vr=0.42×`, `BAD_TICK_LOW_VOL`), `CRRS 2000-01-06` (`7874.1→318.59`, `-95.95%`, `vr=0.67×`, `BAD_TICK_LOW_VOL`).

---

## 4. `D2` `VIX.parquet`, `FINRA` Legacy Sample & `CARBON-XSEAM-P1-4` Overlay

### 4.1 CBOE `VIX.parquet` (`47 → 0` Open-Only Inversions)
- **All `20` Corrupt Opening Prints Clamped Into `[L_t, H_t]` (zero fake wicks fabricated):**
  - `1992-08-24` (`O: 13.74→15.21`, `Cp=15.01`, `L=15.21`), `1992-09-16` (`11.53→13.52`), `1992-11-20` (`14.98→14.20`), `1992-12-09` (`10.29→10.93`), `1992-12-23` (`10.57→11.27`), `1993-04-28` (`15.39→13.78`), `1993-07-13` (`9.18→10.27`), `1993-07-14` (`9.18→10.04`), `1993-10-15` (`12.35→11.63`), `1993-10-27` (`10.04→11.64`), `1993-11-24` (`16.20→13.89`), `1994-01-05` (`12.87→11.47`), `1994-02-07` (`10.71→13.86`), `1994-02-23` (`14.95→14.14`), `1994-03-08` (`12.20→16.07`), `1996-01-08` (`14.02→13.22`), `1998-01-12` (`25.79→28.02`), `2004-10-26` (`19.54→16.87`), **`2004-11-08` (`2.58→13.68`, `Cp=13.84`, `L=13.68` preserved!)**, **`2006-02-08` (`41.60→13.61`, `Cp=13.59`, `H=13.61` preserved!)**.
- **Minor Envelope Extensions (`27` bars = `16` low + `11` high):** e.g., `1992-02-11` (`H: 18.57→19.24`), `1992-02-19` (`H: 17.69→17.79`), `1992-10-09` (`L: 19.67→19.57`), `1993-04-19` (`L: 11.39→11.11`).

### 4.2 FINRA Legacy Sample (`finra_cnms_shortvol_sample.parquet`)
- All `3` `null` symbols cross-verified byte-for-byte against literal `"NA"` (Nano Labs: `1553/2615`, `1672/3343`, `3229/4898`) in canonical B9 `finra_cnms_symbol_daily.parquet`.
- All `29,607` rows shifted to strict `T+1` XNYS open (`09:30 ET = 14:30 UTC`):
  - **Mode A (`19,707` rows):** `2023-12-27 → 2023-12-28` (`1703773800000000000`, `9,819` rows) & `2023-12-28 → 2023-12-29` (`1703860200000000000`, `9,888` rows); `2` `"NA"` rows.
  - **Mode B (`9,900` rows):** `2023-12-29 → 2024-01-02` (`1704205800000000000`); `1` `"NA"` row.

### 4.3 `CARBON-XSEAM-P1-4` Moody's `DBAA - DAAA` Spread & Semantic Manifest Tags
- Exact `9,536 / 9,536` `obs_date` intersection between `DBAA.parquet` (`1986-01-02..2023-12-28`) and `DAAA.parquet` (`1983-01-03..2023-12-28`).
- `value = dbaa_pct - daaa_pct` computed in IEEE `float64` (plus `value_fp32` mirror), `avail_ts_ns = max(avail_DBAA, avail_DAAA)`, spread range `0.50% .. 3.50%`.
- **Mode B placeholder:** `0` rows, schema-identical (`AWAITING_MODE_B_DBAA_DAAA_HARVEST`) — no daily Mode B `DBAA`/`DAAA` exists on disk.
- **Semantic manifest tags verified live:**
  - `NON_STRICT_PIT_QUARANTINE`: `fred_NFCI.parquet`, `fred_ANFCI.parquet` (Mode A & B)
  - `LOW_COVERAGE_MODE_A`: `BAMLC0A0CM.parquet`, `BAMLH0A0HYM2.parquet`, `fred_BAMLH0A3HYC.parquet`
  - `PRIMARY_CANONICAL_FINRA`: `finra_cnms_symbol_daily.parquet` (Mode A & B)
  - `LEGACY_SAMPLE_USE_B9_PRIMARY`: `finra_cnms_shortvol_sample.parquet` (Mode A & B)

---

## 5. `#2480` Self-Containment Audit & `--standalone` Readiness (ZERO Deletions Performed)

**No legacy directories were modified or deleted.** Every external symlink inside [`dataset_v15_purified_sealed/`](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/) was inventoried live:

- **Owned regular files:** `18` files = **`1,667,494,054` B (`1.5530 GiB`)** *(pre-write `README_SEAL.json` snapshot records `1,667,494,053` B, `1` B smaller before writing the final `4,083`-B `README_SEAL.json`)*
- **External directory symlinks:** **`5`** symlinks expanding to **`176` leaf files** (`2,909,687,012` B = **`2.7099 GiB`**)
- **External file symlinks:** **`154`** symlinks (`3,581,702,246` B = **`3.3357 GiB`**)
- **Total external leaf targets:** **`330` files** (`291` Mode A + `39` Mode B `symlink_clean` manifest entries exact!), **`0` dangling**, **`6,491,389,258` B (`6.0456 GiB`)** unique inode bytes, **`ALL_SAME_FS = True`** (`/dev/nvme0n1p2`).
- **One-command standalone conversion (implemented & tested, ready to run when approved):**
  ```bash
  # Zero extra disk bytes (same-FS hardlinks; preserves source inode permissions untouched!):
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES="" /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python \
    scripts/v15_materialize_purified_dataset.py --standalone hardlink

  # OR independent 0o444 byte-exact copies (+6.0456 GiB -> 7.5986 GiB total, <= 12.0 GiB ceiling!):
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES="" /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python \
    scripts/v15_materialize_purified_dataset.py --standalone copy
  ```
  Both modes run a **read-only pre-flight scan** (enforcing `(st_dev, st_ino)` cycle detection, nested-symlink containment, `stat.S_ISREG`, same-device `EXDEV` for `hardlink`, and both `>= 135 GiB` free disk & `<= 12.0 GiB` total budget for `copy` before mutating a single entry), roll back on mid-flight error, verify `remaining_symlinks == 0`, and re-run full Mode A (`302/302`, `97` Parquets) and Mode B (`41/41`, `40` Parquets) SHA-256 verification. Total standalone size after removing originals: **`8,158,883,312` B (`7.5986 GiB`)**.

### 5.1 CRITICAL Unique-Data Checklist BEFORE Deleting Legacy Directories (`~250 GB` Reclaim)

| External Path (NOT symlinked into `dataset_v15_purified_sealed/`) | Live Size | Contains Unique Data Needed by V15? | Safe to `rm -rf` Right Now? |
| :--- | :---: | :--- | :---: |
| `dataset_v14_complete/store/US/century/` (`52` chunks) | **`2.2G`** | **YES — CRITICAL!** Holds **`20,644,429` pre-2000 US equity rows (`1926-07-01..1999-12-30`, `19,611` sessions, `sha256: b51e7b4c...`)**. `century/v13/` only has CN! | **NO — preserve/move into V15 first!** |
| `dataset_v14_complete/store/CN/century/` (`3` chunks) | **`86M`** | Pre-2000 CN equity store (`818,063` rows, `1992-03-30..1999-12-29`, `1,930` sessions); complements `century/v13/century_pre2000_panel_CN.parquet` (`51M`, already linked). | **Keep (`86M`) or copy first** |
| `dataset_v11_holdout_2024_{moderno,continuo,crypto}/` | **`741M`** (`723M+152K+18M`) | **YES — CRITICAL!** Holds sealed **Mode B 2024+ daily equity & crypto holdout OHLCV** (not inside `dataset_v14_complete`, which ends `2023-12-29`!). | **NO — preserve/seal into V15 first!** |
| `dataset_v14_complete/store/US/modern/` (`79` chunks) & `store/CN/modern/` (`35` chunks) | **`44G`** (`31G + 13G`) | Derived feature/training stores built from `panels/{US,CN}` + `blocks/{US,CN}` (`US`: `686.2s` rebuild). `store/US/modern/chunk_00027` carries un-repaired `EPR-C price_raw=1.9081`. | Only if V15 rebuilds from purified panels (or trains directly on panels) |
| `dataset_v14_complete/blocks/{US,CN}/` | **`39.8G`** (`30G + 9.8G`) | Precomputed blocks: `intraday_10tf_v2`, `intraday_traj_v2`, `quant34_v2`, `quantmind_v2`, `ta_stat_factor_v14`, `century_regime`, `macro_global_v14`, `crypto_*`. | Only if V15 will not read V14 blocks (rebuilding `intraday_10tf_v2`/`quantmind_v2` requires raw `1m`/news below) |
| `external_v13/` (`13G`), `external_v14/` (`2.4G`), `multiframe_market_lake_v10/` (`12G`) | **`27.4G`** | Raw SEC 8-K, EDGAR XBRL, Benzinga, earnings calls, FOMC, GDELT `1979–2013`, Eastmoney CN disclosures/dividends/buybacks, Binance Vision, raw `1m` bars (`3.932B` summarized into `116 MiB` `intraday_1m_rescued/`). | Only if V15 will not re-extract raw text/1m bars |
| `dataset_v10_continuo_1926_2023/` | **`91G`** | Legacy V10 corpus (verify zero remaining refs via `v15-prune-architect` blueprint!). | Wait for `v15-prune-architect` sign-off |
| `v15_clean_data_layer/.generations/modeA_3128382_624504940972376` | **`60M`** | Superseded old generation NOT pointed to by `modeA_pre2024` (`modeA_3566519_627094341961691`, `56M`). | **YES** (after `--standalone`) |

### 5.2 Grouped External Symlink Totals

| Link Kind | Group | Leaf Files | Bytes | GiB | Same FS? |
| :--- | :--- | ---: | ---: | ---: | :---: |
| `dir_symlink` | `dataset_v14_complete/panels/CN` | `25` | `2,134,653,375` | `1.9881` | yes |
| `dir_symlink` | `dataset_v14_complete/blocks/CRYPTO` | `46` | `474,632,967` | `0.4420` | yes |
| `dir_symlink` | `dataset_v14_complete/store/CRYPTO` | `93` | `162,786,036` | `0.1516` | yes |
| `dir_symlink` | `dataset_v14_complete/century` | `4` | `137,019,636` | `0.1276` | yes |
| `dir_symlink` | `dataset_v14_complete/grid` | `8` | `594,998` | `0.0006` | yes |
| `file` | `dataset_v14_complete/panels/US` (clean companions) | `16` | `3,048,664,414` | `2.8393` | yes |
| `file` | `v15_clean_data_layer/intraday_1m_rescued` (Mode A+B) | `10` | `121,993,091` | `0.1136` | yes |
| `file` | `v15_clean_data_layer/modeA_pre2024/*` (`46` Parquets) | `46` | `60,887,687` | `0.0567` | yes |
| `file` | `v15_clean_data_layer/full_dataset_overlays` | `15` | `19,630,097` | `0.0183` | yes |
| `file` | `v15_high_density_sources/modeA_pre2024/*` (`34` Parquets) | `34` | `213,423,928` | `0.1988` | yes |
| `file` | `v15_high_density_sources/modeB_2024plus/*` (`33` Parquets) | `33` | `117,103,029` | `0.1091` | yes |
| **Total** | **`5` dir + `154` file symlinks** | **`330`** | **`6,491,389,258`** | **`6.0456`** | **yes** |

---

## 6. Large-Stores (`85.04 GiB`) Read-Only Audit & On-Read Sanitizer Binding

| Directory | Files | Chunks | Total Bytes | Total GiB | Cloned? |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `store/US` | `3,910` | `131` (`52` century + `79` modern) | `35,509,998,226` | `33.071` | No |
| `store/CN` | `1,111` | `38` (`3` century + `35` modern) | `13,120,399,802` | `12.219` | No |
| `blocks/US` | `107` | `0` | `32,186,058,516` | `29.976` | No |
| `blocks/CN` | `107` | `0` | `10,497,575,042` | `9.777` | No |
| **Total** | **`5,235`** | **`169`** | **`91,314,031,586`** | **`85.043`** | **No** |

- **Witness propagation verified read-only (`store/US/modern`):**
  - `WMLP 2010-08-05` (`chunk_00019`, `asset_id=14947`, `59` rows): `price_raw` `88.594..107.360`, `prices.npy` `0` NaN/Inf, `max_abs = 3.4746`.
  - `EMX 2012-02-24` (`chunk_00024`, `asset_id=7223`, `72` rows): `price_raw` `2.130..2.770`, `prices.npy` `0` NaN/Inf, `max_abs = 2.5371`.
  - **`EPR-C 2012-12-28` (`chunk_00027`, `asset_id=7284`, `71` rows): `price_raw_min = 1.9081` (`0.1×` decimal shift propagated!)**, `prices.npy` `0` NaN/Inf, `max_abs = 3.7539`.
- **On-read streaming binding (until `store/US/modern` is rebuilt from purified `panels/US`):** stream chunks through frozen Commit-3 `mars_titan.v15.tier_b.all_sources_signal_purifier.CausalOHLCVSanitizer` (`enabled=True`, pure IEEE FP32) and join `dataset_v14_complete/panels/US/quality_flags_u16.npy` on `(day_int, asset_id)` to gate `FLAG_DECIMAL_SHIFT_QUARANTINED | FLAG_UNPHYSICAL_QUOTE_QUARANTINED`.

---

## 7. Physical Disk Usage, Runtime, Reversibility & Source Read-Only Proofs

### 7.1 All `18` Physical Regular Files in `dataset_v15_purified_sealed/`

| Size (Bytes) | Size (MiB) | Relative Path |
| ---: | ---: | :--- |
| `369,464,528` | `352.35` | `dataset_v14_complete/panels/US/open_adj.npy` |
| `369,464,528` | `352.35` | `dataset_v14_complete/panels/US/high_adj.npy` |
| `369,464,528` | `352.35` | `dataset_v14_complete/panels/US/low_adj.npy` |
| `369,464,528` | `352.35` | `dataset_v14_complete/panels/US/close_adj.npy` |
| `184,732,328` | `176.17` | `dataset_v14_complete/panels/US/quality_flags_u16.npy` |
| `2,565,456` | `2.45` | `ledger/cell_repair_ledger.parquet` |
| `668,180` | `0.64` | `ledger/us_top_cliffs_forensic_review.parquet` |
| `552,254` | `0.53` | `v15_clean_data_layer/modeA_pre2024/equity_finra_regsho/finra_cnms_shortvol_sample.parquet` |
| `307,050` | `0.29` | `v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX.parquet` |
| `304,528` | `0.29` | `v15_clean_data_layer/modeB_2024plus/equity_finra_regsho/finra_cnms_shortvol_sample.parquet` |
| `274,882` | `0.26` | `v15_clean_data_layer/modeA_pre2024/macro_fred/moodys_baa_aaa_spread_pct.parquet` |
| `168,819` | `0.16` | `manifests/manifest_modeA_pre2024_sha256.json` |
| `25,390` | `0.02` | `manifests/manifest_modeB_2024plus_sha256.json` |
| `17,276` | `0.02` | `v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX_quality_flags_u16.npy` |
| `9,667` | `0.01` | `manifests/large_stores_readonly_audit.json` |
| `4,083` | `0.00` | `README_SEAL.json` |
| `3,695` | `0.00` | `manifests/manifest_source_readonly_proof_sha256.json` |
| `2,334` | `0.00` | `v15_clean_data_layer/modeB_2024plus/macro_fred/moodys_baa_aaa_spread_pct.parquet` |
| **`1,667,494,054`** | **`1,590.25` (`1.5530 GiB`)** | **`du -sb = 1,667,514,310` · `du -sh = 1.6G` · `df -h / = 158G free` (`157.79 GiB`, `0` `.tmp` files)** |

- **Timing & Memory Telemetry (honest Linux `ru_maxrss` vs anon heap):**
  - Initial cold-cache seal run: **`48.89s`**, `PEAK_RSS_MB = 9,391.1` (includes kernel-evictable read-only `mmap` page cache of 92M-cell panels + `store/US` chunks accounted inside Linux `ru_maxrss`).
  - Run #2 (idempotent re-seal over existing `0o444` files & symlinks): **`40.06s`**, `PEAK_RSS_MB = 4,271.9` (`RssAnon: 687,860 kB`, `RssFile: 284,840 kB`).
  - Run #3 (Pass 2 `P2-2` re-seal after V14 training stopped): **`19.37s`** (`panels/US` `5.2s`), **`PEAK_RSS_MB = 4,279.8` (`VmHWM: 4,382,484 kB`, exit `VmRSS: 1,269,044 kB`, `RssAnon: 984,476 kB`, `RssFile: 284,568 kB`)**, **`ZERO_TMP_FILES`**. All `4/4` repaired US OHLC `.npy` arrays stayed **100% byte-identical** (`open=5460a7af…`, `high=e6ac9aef…`, `low=aaa6e2ec…`, `close=f15a01ab…`); only `quality_flags_u16.npy` (`97f7ad84… → a07171e0…`, `3` `MLPZ`/`MOXC` cells clearing bit 15) + ledger/manifests updated.
- **Pass 1 Audit Remediations Closed (`#2490` / `#2491`: `5/5 P1` + `5/5 P2`):**
  1. **`P1-1`:** Added `inf_any` to `need_fix` in both panel & streaming paths, emitted `FLAG_UNPHYSICAL_QUOTE_QUARANTINED` on all-non-finite bars with `±Inf`, and preserved custom `float64` all-`NaN` payloads with `FLAG_NONE`.
  2. **`P1-2`:** Added `(st_dev, st_ino)` cycle detection, nested-symlink containment inside `resolved_dir`, `stat.S_ISREG` guard, `tempfile.mkdtemp` staging, and `*.standalone.tmp` discovery skip in `dereference_symlinks_standalone`.
  3. **`P1-3`:** Added full read-only pre-flight scan (`EXDEV` `st_dev`, `min_free_bytes`, `max_total_bytes` upfront) plus mid-flight rollback restoring already-replaced symlinks (never `chmod`ding shared hardlink inodes).
  4. **`P1-4`:** Added `_strict_arrow_int64_ns` (rejecting `uint*`/`bool`/`duration`/Arrow `null` before `.to_numpy()`, eliminating `aarch64` `NaN → 0 ns` coercion) and `_strict_epoch_days_to_ns` (`dtype.kind == "i"` + `|epoch_day| <= 106,751`, rejecting `213504` wraparound).
  5. **`P1-5`:** Upgraded `verify_sealed_manifest` to verify **all `137` Parquets** (`97` Mode A + `40` Mode B, including `symlink_clean` & `sidecar`), enforce exact `pa.int64` via `drop_null()` (zero `float64` `±128 ns` truncation!), reject `bool`/non-`int64`/all-`null`/all-`INT64_MIN`, and check `obs_ts_ns`.
  6. **`P2-1`:** Wrapped `atomic_symlink` in `try/except BaseException` `.tmp` cleanup and rejected overwriting standalone directories with explicit `RuntimeError`.
  7. **`P2-2`:** Gated Step `4c` `FLAG_UNPHYSICAL_QUOTE_QUARANTINED` with `unphysical_stub_rel_thresh` (`>10×`, matching Step `4a`/`4b`) and re-sealed `quality_flags_u16.npy` (`22 → 19`, clearing `MLPZ 2018-10-29`, `MOXC 2018-12-19`, `MLPZ 2019-02-12`).
  8. **`P2-3`:** Validated `split_ret_thresh <= cliff_abs_ret_thresh`, `unphysical_stub_rel_thresh > 1.0`, strict numeric checks on `hl_decimal_shift_ratio`/`unphysical_jump_factor`, and `min(split_ret_thresh, cliff_abs_ret_thresh)` pre-filter.
  9. **`P2-4`:** Added per-row override entries in `repair_finra_sample_table` / `apply_inverse_finra_ledger` for heterogeneous `avail` per `obs_date`; rejected Arrow `null` OHLC in `repair_vix_table`, synced `value` mirror when `close` changes & originally matched `value`, and added `FLAG_ZERO_OPEN_REPAIRED`/zero-price bits when `NaN` and `<=0` co-occur.
  10. **`P2-5`:** Updated sibling comment (`15 → 16`) and reconciled all report numbers & column sums to the exact byte.

### 7.2 Watched Original Source Read-Only SHA-256 Proof (`11/11` Untouched)

| Source File | SHA-256 (BEFORE == AFTER) | Match |
| :--- | :--- | :---: |
| `dataset_v14_complete/panels/US/open_adj.npy` | `00be3fc60267bf2d83cd15ca39479aaba3afdc235cb764f02ba975e80dc9d12d` | `True` |
| `dataset_v14_complete/panels/US/high_adj.npy` | `ee7b6dd5c6496901c96a3053976354d6ef292d53acb9bf51507149621affecbd` | `True` |
| `dataset_v14_complete/panels/US/low_adj.npy` | `8f43ffb172b291a0e0c10563d3a57fea6b7a1e7f7c99d22d70f5dd0bc9b1576c` | `True` |
| `dataset_v14_complete/panels/US/close_adj.npy` | `2d38193af8429cf9f0cdb0c378aba290781ffe854b2bdbdf8553cc51e5d8a14d` | `True` |
| `dataset_v14_complete/panels/US/price_raw.npy` | `6a863407865b4b49b141c5230a5f1631a9361d6d263852008bc5a7fcefc17924` | `True` |
| `dataset_v14_complete/panels/US/traded_mask.npy` | `f3e4a3ed09f71cf8588f794cb35d27e3d16057aae6f2e604ca72448a72d2e013` | `True` |
| `dataset_v14_complete/panels/US/vol_adj.npy` | `699ce8bfd824f12dd1effb19f5ba8fe08c2d1b629418c1dba7667db1e3604426` | `True` |
| `v15_clean_data_layer/.../VIX.parquet` | `0decd9957524d5227dd56a4fdb8800f7a2c9340b9448efbdea18c140db644038` | `True` |
| `v15_clean_data_layer/.../finra_cnms_shortvol_sample.parquet` | `4b2b1eda36c5c790812d1add4a7a1e6c47e915cab0124f2307363e707cc53fda` | `True` |
| `v15_clean_data_layer/.../DAAA.parquet` | `fa004d34bc2181175196e50ab7a1f7e7b2812716e452836a9a9bcf4429c7956d` | `True` |
| `v15_clean_data_layer/.../DBAA.parquet` | `758024bfd715fd9ee1a53d8d82dd83c06092d9ff83266ac79179aa8be558235a` | `True` |

---

## 8. Cryptographic Checksums & Command Provenance

| Artifact | Status | SHA-256 |
| :--- | :---: | :--- |
| [v15_materialize_purified_dataset.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/v15_materialize_purified_dataset.py) | NEW (Commit 4) | `6812b2e87db6d46448aa1fa214f1398fa59416f3c325c1156d494728c51aff22` |
| [test_v15_materialize_purified_dataset.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_materialize_purified_dataset.py) | NEW (Commit 4) | `2a82e3333267e720443f54b0c68a84175cc502faf9be76dc9db4fec621282c06` |
| [all_sources_signal_purifier.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/all_sources_signal_purifier.py) | FROZEN (Commit 3) | `d9a4b60c7c5053a9742fab30879fde7f007dff663bdd4c48a22e585e4ac67411` |
| [test_v15_all_sources_signal_purifier.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/tests/v15/test_v15_all_sources_signal_purifier.py) | FROZEN (Commit 3) | `13067e10fd9f269c548b9bad7bdbfc55c5de6cae974ce4f7b111bbbaf27b0b0b` |
| [v15_all_data_sources_precision_audit.md](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/reports/v15_all_data_sources_precision_audit.md) | FROZEN (Commit 3) | `be34b505c60e92377e46f92a5f62ae0105027ec85c8011139a47a7620b7b7618` |
| [README_SEAL.json](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/README_SEAL.json) | SEALED | `edab9e12b5e82026651df85ee17d646e60d8b9650d4a8cdfbcdf81ca99163b06` |
| [manifest_modeA_pre2024_sha256.json](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/manifests/manifest_modeA_pre2024_sha256.json) | SEALED (`302` / `97` pq) | `4224c3f26b55999ed9ccfb148fb5370a046a6e0bbc789d7e7d31bcc42e13a7c3` |
| [manifest_modeB_2024plus_sha256.json](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/manifests/manifest_modeB_2024plus_sha256.json) | SEALED (`41` / `40` pq) | `6f3388fa4aa7fd69b81510a31b7f720e0a9c310141bb5a418171ec0991eefe33` |
| [manifest_source_readonly_proof_sha256.json](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/manifests/manifest_source_readonly_proof_sha256.json) | SEALED (`11/11`) | `d32e0282206507707ac0ed02a3b163c6427bdab8ad5a50e5a2ad1209382da96d` |
| [large_stores_readonly_audit.json](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/manifests/large_stores_readonly_audit.json) | SEALED | `55f366b2c5e21d3649bc784e41007b7a7ff8faa12473df9e107a097381b40b5b` |
| [cell_repair_ledger.parquet](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/ledger/cell_repair_ledger.parquet) | SEALED (`116,884`) | `520968c33448d399fca594fd63dff656c9500db77e1353c5d517903882fea722` |
| [us_top_cliffs_forensic_review.parquet](file:///home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/ledger/us_top_cliffs_forensic_review.parquet) | SEALED (`8,882`) | `4186d1341d42801b91e0ec67ea4edb6133869f11daad3a74fd7719341c871d9d` |

**Verification Commands Run (all exit `0`):**
- `/home/gpic/.local/bin/ruff format --check scripts/v15_materialize_purified_dataset.py tests/v15/test_v15_materialize_purified_dataset.py` (`2 files already formatted`)
- `/home/gpic/.local/bin/ruff check scripts/v15_materialize_purified_dataset.py tests/v15/test_v15_materialize_purified_dataset.py` (`All checks passed!`)
- `env -u PYTHONPATH CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/pytest -q -W error tests/v15/test_v15_materialize_purified_dataset.py` (`35 passed in 6.66s`)
- `env -u PYTHONPATH CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python scripts/v15_materialize_purified_dataset.py --verify-only` (`mode_a: 302/302 ok, 97 Parquets checked`, `mode_b: 41/41 ok, 40 Parquets checked`)
- AST quality gate: `given=9 bad_given=[]` (`100%` `derandomize=True, database=None`), `raises=57 bad_raises=[]` (`100%` tight `match=`), `script_bare_asserts=[]`, `0` stubs/mocks/skips/`TODO`/`FIXME`.
- Pass 3 (`#2503`, no re-seal needed): closed residual `P2-1` (`epoch_day_to_ns` strict `type is int` or `isinstance(..., np.signedinteger) and dtype.kind == "i"` rejecting `uint*`, `IntFlag`, `timedelta64`), `P2-2` (`_strict_epoch_days_to_ns` strict `type in (np.ndarray, np.memmap)` rejecting `MaskedArray`/`UserList`, returning plain `np.ndarray`), and `P2-3` (`dereference_symlinks_standalone` Phase 3 `dns[:]` pruning of `*.standalone.tmp` + collision-free unique `rb_tmp` rollback symlink with `from orig_exc`).

*Cross-model skipped: non-interactive context.*

---

## 9. Unresolved / Scope Boundaries

1. **Mode B `DBAA` / `DAAA` Harvest:** Zero daily `2024+` `obs_date` `DBAA`/`DAAA` rows exist on disk (`external_v14/macros_fred/{DBAA,DAAA}.parquet` end on `2023-12-29`, whose `T+1` XNYS open is `2024-01-02`; D2 `modeA_pre2024` cleanly ends on `2023-12-28`, `avail_date=2023-12-29`). `modeB_2024plus/macro_fred/moodys_baa_aaa_spread_pct.parquet` is an honest `0`-row schema-identical placeholder tagged `AWAITING_MODE_B_DBAA_DAAA_HARVEST`.
2. **`store/US/modern` `EPR-C` Propagation:** `store/US/modern/chunk_00027` retains `price_raw_min = 1.9081` because the `85.04 GiB` stores/blocks were intentionally not cloned. Apply on-read `CausalOHLCVSanitizer` + `quality_flags_u16.npy` gating until `store/US` is rebuilt from purified `panels/US`.
3. **Split-Adjusted `bankruptcy_price_max` Flagging:** `classify_causal_cliff` compares `close_adj <= $1.00`, so heavily split-adjusted pre-split mega-caps (e.g., `AAPL 2000-09-29`, `close_adj=$0.387`, raw `$25.75`) carry both `FLAG_GENUINE_SHOCK` and `FLAG_BANKRUPTCY_DELIST_PRESERVED` (non-destructive; `0` price mutation). Downstream `p_ruin` models isolating nominal sub-$1 distress should also check `price_raw.npy <= 1.0`.
4. **Same-Bar `O_t` EOD Clamping Semantics:** `repair_ohlc_bar_causal` clamps corrupt `O_t` into same-day `[L_t, H_t]`, which is strictly causal (`0.000e+00` lookahead from `t+1..T`) for EOD daily bars observed at `t_close`; strategies reading `open_adj` *at* `t_open` (before `t_close`) must not assume `[L_t, H_t]` were known at `t_open`.
5. **Manifest `is_symlink` Metadata on Dir-Symlinked Leaves:** The `176` files inside the `5` directory symlinks carry `kind="symlink_clean"` with `is_symlink=False` because `Path.is_symlink()` inspects only the final path component.
6. **`--standalone` Not Executed Yet:** Per `#2480`, no legacy directories were deleted and `dataset_v15_purified_sealed/` remains symlinked (`1.553 GiB`) until verified and approved to flip via `--standalone hardlink` (or `copy`) plus migration of `store/US/century` (`2.2G`) and `dataset_v11_holdout_2024_*` (`741M`).
7. **D3 `full_dataset_overlays/` Non-Time-Indexed Metadata:** The `15` symlinked files in `full_dataset_overlays/` (`asset_uid_master_map`, `delisting_quarantine_overlay`, `quantmind_v15_dual_mask_csr_*`, `stale_close_quarantine_mask`, JSON audits) carry no `avail_ts_ns` column (`modeB_inventory_only.json` is routed to `manifest_modeB_2024plus_sha256.json`).

---

## Appendix A — Verbatim External Symlink Inventory (`5` Directory + `154` File Symlinks = `330` Leaf Targets)

### A.1 Directory Symlinks (`5` entries → `176` leaf files, `2,909,687,012` B = `2.7099 GiB`)

| # | Relative Path inside `dataset_v15_purified_sealed/` | Resolved External Target | Leaf Files | Bytes | GiB | Same FS |
| ---: | :--- | :--- | ---: | ---: | ---: | :---: |
| 1 | `dataset_v14_complete/century` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/century` | 4 | 137,019,636 | 0.1276 | yes |
| 2 | `dataset_v14_complete/grid` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/grid` | 8 | 594,998 | 0.0006 | yes |
| 3 | `dataset_v14_complete/blocks/CRYPTO` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/blocks/CRYPTO` | 46 | 474,632,967 | 0.4420 | yes |
| 4 | `dataset_v14_complete/panels/CN` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/CN` | 25 | 2,134,653,375 | 1.9881 | yes |
| 5 | `dataset_v14_complete/store/CRYPTO` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/store/CRYPTO` | 93 | 162,786,036 | 0.1516 | yes |

### A.2 File Symlinks (`154` entries → `154` leaf files, `3,581,702,246` B = `3.3357 GiB`)

| # | Relative Path inside `dataset_v15_purified_sealed/` | Resolved External Target | Bytes |
| ---: | :--- | :--- | ---: |
| 1 | `dataset_v14_complete/panels/US/active_mask.npy` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/active_mask.npy` | 92,366,228 |
| 2 | `dataset_v14_complete/panels/US/adv_usd.npy` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/adv_usd.npy` | 369,464,528 |
| 3 | `dataset_v14_complete/panels/US/d2_regime_18.npy` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/d2_regime_18.npy` | 434,792 |
| 4 | `dataset_v14_complete/panels/US/dollar_vol_raw.npy` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/dollar_vol_raw.npy` | 369,464,528 |
| 5 | `dataset_v14_complete/panels/US/is_investable_liq.npy` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/is_investable_liq.npy` | 92,366,228 |
| 6 | `dataset_v14_complete/panels/US/is_microcap_spike_flag.npy` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/is_microcap_spike_flag.npy` | 92,366,228 |
| 7 | `dataset_v14_complete/panels/US/meta.json` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/meta.json` | 4,043 |
| 8 | `dataset_v14_complete/panels/US/price_raw.npy` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/price_raw.npy` | 369,464,528 |
| 9 | `dataset_v14_complete/panels/US/realized_vol.npy` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/realized_vol.npy` | 369,464,528 |
| 10 | `dataset_v14_complete/panels/US/session_epochs.npy` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/session_epochs.npy` | 24,276 |
| 11 | `dataset_v14_complete/panels/US/target_valid_mask.npy` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/target_valid_mask.npy` | 92,366,228 |
| 12 | `dataset_v14_complete/panels/US/target_y.npy` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/target_y.npy` | 369,464,528 |
| 13 | `dataset_v14_complete/panels/US/tickers.json` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/tickers.json` | 118,467 |
| 14 | `dataset_v14_complete/panels/US/traded_mask.npy` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/traded_mask.npy` | 92,366,228 |
| 15 | `dataset_v14_complete/panels/US/vol_adj.npy` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/vol_adj.npy` | 369,464,528 |
| 16 | `dataset_v14_complete/panels/US/vol_raw.npy` | `/home/gpic/.local/state/mars-titan/dataset_v14_complete/panels/US/vol_raw.npy` | 369,464,528 |
| 17 | `v15_clean_data_layer/full_dataset_overlays/asset_uid_master_map.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/asset_uid_master_map.parquet` | 2,180,846 |
| 18 | `v15_clean_data_layer/full_dataset_overlays/asset_uid_master_map_audit.json` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/asset_uid_master_map_audit.json` | 6,416 |
| 19 | `v15_clean_data_layer/full_dataset_overlays/delisting_post_exit_sec_followups.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/delisting_post_exit_sec_followups.parquet` | 26,027 |
| 20 | `v15_clean_data_layer/full_dataset_overlays/delisting_quarantine_audit.json` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/delisting_quarantine_audit.json` | 15,213 |
| 21 | `v15_clean_data_layer/full_dataset_overlays/delisting_quarantine_overlay.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/delisting_quarantine_overlay.parquet` | 531,347 |
| 22 | `v15_clean_data_layer/full_dataset_overlays/eastmoney_clean_schema_audit.json` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/eastmoney_clean_schema_audit.json` | 35,613 |
| 23 | `v15_clean_data_layer/full_dataset_overlays/full_disk_mode_a_inventory.json` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/full_disk_mode_a_inventory.json` | 1,086,844 |
| 24 | `v15_clean_data_layer/full_dataset_overlays/modeB_inventory_only.json` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/modeB_inventory_only.json` | 49,704 |
| 25 | `v15_clean_data_layer/full_dataset_overlays/overlays_manifest_sha256.json` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/overlays_manifest_sha256.json` | 12,771 |
| 26 | `v15_clean_data_layer/full_dataset_overlays/quantmind_antiflood_overlay_audit.json` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/quantmind_antiflood_overlay_audit.json` | 559,800 |
| 27 | `v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_CN.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_CN.parquet` | 5,466,088 |
| 28 | `v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_US.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_US.parquet` | 6,879,680 |
| 29 | `v15_clean_data_layer/full_dataset_overlays/shifted_h1y_calendars.json` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/shifted_h1y_calendars.json` | 60,561 |
| 30 | `v15_clean_data_layer/full_dataset_overlays/stale_close_quarantine_mask.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/stale_close_quarantine_mask.parquet` | 2,610,560 |
| 31 | `v15_clean_data_layer/full_dataset_overlays/v14_complete_172_chunk_census.json` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/v14_complete_172_chunk_census.json` | 108,627 |
| 32 | `v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/asset_uid_registry_modeA.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/asset_uid_registry_modeA.parquet` | 1,333,123 |
| 33 | `v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/causal_tod_20d_profiles_fp32.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/causal_tod_20d_profiles_fp32.parquet` | 32,601,732 |
| 34 | `v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/crypto_1m_causal_prefix_fp64.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/crypto_1m_causal_prefix_fp64.parquet` | 37,131,721 |
| 35 | `v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/market_intraday_checkpoints_fp64.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/market_intraday_checkpoints_fp64.parquet` | 4,839,228 |
| 36 | `v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/market_session_1m_rescued_fp64.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/market_session_1m_rescued_fp64.parquet` | 6,513,717 |
| 37 | `v15_clean_data_layer/intraday_1m_rescued/modeB_live_t0/asset_uid_registry_modeB.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/intraday_1m_rescued/modeB_live_t0/asset_uid_registry_modeB.parquet` | 39,635 |
| 38 | `v15_clean_data_layer/intraday_1m_rescued/modeB_live_t0/causal_tod_20d_profiles_fp32.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/intraday_1m_rescued/modeB_live_t0/causal_tod_20d_profiles_fp32.parquet` | 1,505,043 |
| 39 | `v15_clean_data_layer/intraday_1m_rescued/modeB_live_t0/crypto_1m_causal_prefix_fp64.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/intraday_1m_rescued/modeB_live_t0/crypto_1m_causal_prefix_fp64.parquet` | 37,423,895 |
| 40 | `v15_clean_data_layer/intraday_1m_rescued/modeB_live_t0/market_intraday_checkpoints_fp64.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/intraday_1m_rescued/modeB_live_t0/market_intraday_checkpoints_fp64.parquet` | 226,506 |
| 41 | `v15_clean_data_layer/intraday_1m_rescued/modeB_live_t0/market_session_1m_rescued_fp64.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/intraday_1m_rescued/modeB_live_t0/market_session_1m_rescued_fp64.parquet` | 378,491 |
| 42 | `v15_clean_data_layer/modeA_pre2024/cn_eastmoney_sanitized/em_cn_buybacks_clean.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/cn_eastmoney_sanitized/em_cn_buybacks_clean.parquet` | 495,954 |
| 43 | `v15_clean_data_layer/modeA_pre2024/cn_eastmoney_sanitized/em_cn_buybacks_outcome_clean.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/cn_eastmoney_sanitized/em_cn_buybacks_outcome_clean.parquet` | 191,825 |
| 44 | `v15_clean_data_layer/modeA_pre2024/cn_eastmoney_sanitized/em_cn_dividends_clean.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/cn_eastmoney_sanitized/em_cn_dividends_clean.parquet` | 3,129,967 |
| 45 | `v15_clean_data_layer/modeA_pre2024/cn_eastmoney_sanitized/em_cn_share_capital_clean.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/cn_eastmoney_sanitized/em_cn_share_capital_clean.parquet` | 28,779,838 |
| 46 | `v15_clean_data_layer/modeA_pre2024/crypto_binance_sample/binance_spot_1d_sample.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/crypto_binance_sample/binance_spot_1d_sample.parquet` | 17,516 |
| 47 | `v15_clean_data_layer/modeA_pre2024/crypto_binance_sample/binance_um_funding_sample.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/crypto_binance_sample/binance_um_funding_sample.parquet` | 10,767 |
| 48 | `v15_clean_data_layer/modeA_pre2024/derived_indices/cn_century_1990_1999_derived_indices.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/derived_indices/cn_century_1990_1999_derived_indices.parquet` | 404,153 |
| 49 | `v15_clean_data_layer/modeA_pre2024/derived_indices/cn_continuous_1990_2023_derived_indices.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/derived_indices/cn_continuous_1990_2023_derived_indices.parquet` | 3,038,980 |
| 50 | `v15_clean_data_layer/modeA_pre2024/derived_indices/cn_modern_2000_2023_derived_indices.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/derived_indices/cn_modern_2000_2023_derived_indices.parquet` | 2,657,988 |
| 51 | `v15_clean_data_layer/modeA_pre2024/derived_indices/crypto_pre2024_derived_indices.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/derived_indices/crypto_pre2024_derived_indices.parquet` | 1,178,884 |
| 52 | `v15_clean_data_layer/modeA_pre2024/derived_indices/us_century_1926_1999_derived_indices.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/derived_indices/us_century_1926_1999_derived_indices.parquet` | 5,226,733 |
| 53 | `v15_clean_data_layer/modeA_pre2024/derived_indices/us_continuous_1926_2023_derived_indices.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/derived_indices/us_continuous_1926_2023_derived_indices.parquet` | 8,077,125 |
| 54 | `v15_clean_data_layer/modeA_pre2024/derived_indices/us_modern_2000_2023_derived_indices.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/derived_indices/us_modern_2000_2023_derived_indices.parquet` | 2,836,935 |
| 55 | `v15_clean_data_layer/modeA_pre2024/derived_indices/us_pit_macro_composites.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/derived_indices/us_pit_macro_composites.parquet` | 1,045,565 |
| 56 | `v15_clean_data_layer/modeA_pre2024/derived_indices/us_revised_proxy_macro_non_pit.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/derived_indices/us_revised_proxy_macro_non_pit.parquet` | 145,556 |
| 57 | `v15_clean_data_layer/modeA_pre2024/macro_alfred_pit/CPIAUCSL_vintages.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_alfred_pit/CPIAUCSL_vintages.parquet` | 28,938 |
| 58 | `v15_clean_data_layer/modeA_pre2024/macro_alfred_pit/INDPRO_vintages.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_alfred_pit/INDPRO_vintages.parquet` | 35,343 |
| 59 | `v15_clean_data_layer/modeA_pre2024/macro_alfred_pit/PAYEMS_vintages.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_alfred_pit/PAYEMS_vintages.parquet` | 30,637 |
| 60 | `v15_clean_data_layer/modeA_pre2024/macro_alfred_pit/PCEPILFE_vintages.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_alfred_pit/PCEPILFE_vintages.parquet` | 31,284 |
| 61 | `v15_clean_data_layer/modeA_pre2024/macro_alfred_pit/RSXFS_vintages.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_alfred_pit/RSXFS_vintages.parquet` | 30,346 |
| 62 | `v15_clean_data_layer/modeA_pre2024/macro_alfred_pit/UNRATE_vintages.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_alfred_pit/UNRATE_vintages.parquet` | 24,523 |
| 63 | `v15_clean_data_layer/modeA_pre2024/macro_cboe/SKEW.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_cboe/SKEW.parquet` | 313,019 |
| 64 | `v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX1D.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_cboe/VIX1D.parquet` | 27,635 |
| 65 | `v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX3M.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_cboe/VIX3M.parquet` | 138,580 |
| 66 | `v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX9D.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_cboe/VIX9D.parquet` | 129,880 |
| 67 | `v15_clean_data_layer/modeA_pre2024/macro_cboe/VVIX.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_cboe/VVIX.parquet` | 187,395 |
| 68 | `v15_clean_data_layer/modeA_pre2024/macro_fred/BAMLC0A0CM.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/BAMLC0A0CM.parquet` | 7,941 |
| 69 | `v15_clean_data_layer/modeA_pre2024/macro_fred/BAMLH0A0HYM2.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/BAMLH0A0HYM2.parquet` | 7,979 |
| 70 | `v15_clean_data_layer/modeA_pre2024/macro_fred/CPIAUCSL.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/CPIAUCSL.parquet` | 30,981 |
| 71 | `v15_clean_data_layer/modeA_pre2024/macro_fred/DAAA.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/DAAA.parquet` | 262,398 |
| 72 | `v15_clean_data_layer/modeA_pre2024/macro_fred/DBAA.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/DBAA.parquet` | 242,553 |
| 73 | `v15_clean_data_layer/modeA_pre2024/macro_fred/DFII10.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/DFII10.parquet` | 132,940 |
| 74 | `v15_clean_data_layer/modeA_pre2024/macro_fred/DGS10.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/DGS10.parquet` | 390,863 |
| 75 | `v15_clean_data_layer/modeA_pre2024/macro_fred/DGS2.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/DGS2.parquet` | 304,260 |
| 76 | `v15_clean_data_layer/modeA_pre2024/macro_fred/DGS3MO.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/DGS3MO.parquet` | 269,450 |
| 77 | `v15_clean_data_layer/modeA_pre2024/macro_fred/DGS5.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/DGS5.parquet` | 391,118 |
| 78 | `v15_clean_data_layer/modeA_pre2024/macro_fred/DHHNGSP.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/DHHNGSP.parquet` | 130,586 |
| 79 | `v15_clean_data_layer/modeA_pre2024/macro_fred/DTWEXBGS.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/DTWEXBGS.parquet` | 137,944 |
| 80 | `v15_clean_data_layer/modeA_pre2024/macro_fred/INDPRO.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/INDPRO.parquet` | 42,658 |
| 81 | `v15_clean_data_layer/modeA_pre2024/macro_fred/PAYEMS.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/PAYEMS.parquet` | 33,042 |
| 82 | `v15_clean_data_layer/modeA_pre2024/macro_fred/PCEPILFE.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/PCEPILFE.parquet` | 28,203 |
| 83 | `v15_clean_data_layer/modeA_pre2024/macro_fred/RSAFS.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/RSAFS.parquet` | 16,966 |
| 84 | `v15_clean_data_layer/modeA_pre2024/macro_fred/RSXFS.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/RSXFS.parquet` | 16,996 |
| 85 | `v15_clean_data_layer/modeA_pre2024/macro_fred/UNRATE.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_fred/UNRATE.parquet` | 27,723 |
| 86 | `v15_clean_data_layer/modeA_pre2024/macro_shiller/shiller_ie_data_pit4m.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_shiller/shiller_ie_data_pit4m.parquet` | 163,252 |
| 87 | `v15_clean_data_layer/modeA_pre2024/macro_wb/wb_gold_monthly.parquet` | `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/.generations/modeA_3566519_627094341961691/macro_wb/wb_gold_monthly.parquet` | 34,468 |
| 88 | `v15_high_density_sources/modeA_pre2024/pack1_fred/cross_market_fx_stress_bridge.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/cross_market_fx_stress_bridge.parquet` | 1,868,904 |
| 89 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fed_net_liquidity.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fed_net_liquidity.parquet` | 250,285 |
| 90 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_ANFCI.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_ANFCI.parquet` | 110,983 |
| 91 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_BAMLH0A3HYC.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_BAMLH0A3HYC.parquet` | 7,750 |
| 92 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_DCOILBRENTEU.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_DCOILBRENTEU.parquet` | 300,540 |
| 93 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_DCOILWTICO.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_DCOILWTICO.parquet` | 315,509 |
| 94 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_DEXCHUS.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_DEXCHUS.parquet` | 374,993 |
| 95 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_DEXJPUS.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_DEXJPUS.parquet` | 462,836 |
| 96 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_DEXUSEU.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_DEXUSEU.parquet` | 219,974 |
| 97 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_DFF.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_DFF.parquet` | 679,986 |
| 98 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_NFCI.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_NFCI.parquet` | 110,746 |
| 99 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_PCOPPUSDM.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_PCOPPUSDM.parquet` | 22,415 |
| 100 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_RRPONTSYD.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_RRPONTSYD.parquet` | 100,287 |
| 101 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_SOFR.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_SOFR.parquet` | 50,557 |
| 102 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_STLFSI4.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_STLFSI4.parquet` | 68,326 |
| 103 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_T10YIE.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_T10YIE.parquet` | 173,857 |
| 104 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_T5YIFR.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_T5YIFR.parquet` | 173,692 |
| 105 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_TEDRATE.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_TEDRATE.parquet` | 295,237 |
| 106 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_USEPUINDXD.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_USEPUINDXD.parquet` | 423,637 |
| 107 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_WALCL.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_WALCL.parquet` | 48,818 |
| 108 | `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_WTREGEN.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack1_fred/fred_WTREGEN.parquet` | 48,906 |
| 109 | `v15_high_density_sources/modeA_pre2024/pack2_cftc_cot/cftc_cot_disagg_macro.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack2_cftc_cot/cftc_cot_disagg_macro.parquet` | 176,452 |
| 110 | `v15_high_density_sources/modeA_pre2024/pack2_cftc_cot/cftc_cot_legacy_macro.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack2_cftc_cot/cftc_cot_legacy_macro.parquet` | 986,527 |
| 111 | `v15_high_density_sources/modeA_pre2024/pack2_cftc_cot/cftc_cot_tff_macro.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack2_cftc_cot/cftc_cot_tff_macro.parquet` | 377,915 |
| 112 | `v15_high_density_sources/modeA_pre2024/pack3_ken_french/ken_french_daily_factors.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack3_ken_french/ken_french_daily_factors.parquet` | 784,522 |
| 113 | `v15_high_density_sources/modeA_pre2024/pack3_ken_french/kf_ff3_daily.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack3_ken_french/kf_ff3_daily.parquet` | 644,401 |
| 114 | `v15_high_density_sources/modeA_pre2024/pack3_ken_french/kf_ff5_daily.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack3_ken_french/kf_ff5_daily.parquet` | 420,016 |
| 115 | `v15_high_density_sources/modeA_pre2024/pack3_ken_french/kf_lt_rev_daily.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack3_ken_french/kf_lt_rev_daily.parquet` | 552,904 |
| 116 | `v15_high_density_sources/modeA_pre2024/pack3_ken_french/kf_mom_daily.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack3_ken_french/kf_mom_daily.parquet` | 574,016 |
| 117 | `v15_high_density_sources/modeA_pre2024/pack3_ken_french/kf_st_rev_daily.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack3_ken_french/kf_st_rev_daily.parquet` | 579,770 |
| 118 | `v15_high_density_sources/modeA_pre2024/pack4_binance_funding/binance_um_funding_market_aggregate.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack4_binance_funding/binance_um_funding_market_aggregate.parquet` | 343,619 |
| 119 | `v15_high_density_sources/modeA_pre2024/pack4_binance_funding/binance_um_funding_per_symbol.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack4_binance_funding/binance_um_funding_per_symbol.parquet` | 1,166,064 |
| 120 | `v15_high_density_sources/modeA_pre2024/pack5_finra_regsho/finra_cnms_market_breadth.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack5_finra_regsho/finra_cnms_market_breadth.parquet` | 108,762 |
| 121 | `v15_high_density_sources/modeA_pre2024/pack5_finra_regsho/finra_cnms_symbol_daily.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeA_20261206T032133Z_428743/pack5_finra_regsho/finra_cnms_symbol_daily.parquet` | 200,600,722 |
| 122 | `v15_high_density_sources/modeB_2024plus/pack1_fred/cross_market_fx_stress_bridge.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/cross_market_fx_stress_bridge.parquet` | 177,139 |
| 123 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fed_net_liquidity.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fed_net_liquidity.parquet` | 62,763 |
| 124 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_ANFCI.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_ANFCI.parquet` | 12,982 |
| 125 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_BAMLH0A3HYC.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_BAMLH0A3HYC.parquet` | 30,431 |
| 126 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_DCOILBRENTEU.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_DCOILBRENTEU.parquet` | 31,159 |
| 127 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_DCOILWTICO.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_DCOILWTICO.parquet` | 31,042 |
| 128 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_DEXCHUS.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_DEXCHUS.parquet` | 32,280 |
| 129 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_DEXJPUS.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_DEXJPUS.parquet` | 30,489 |
| 130 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_DEXUSEU.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_DEXUSEU.parquet` | 31,552 |
| 131 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_DFF.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_DFF.parquet` | 31,664 |
| 132 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_NFCI.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_NFCI.parquet` | 12,933 |
| 133 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_PCOPPUSDM.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_PCOPPUSDM.parquet` | 8,659 |
| 134 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_RRPONTSYD.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_RRPONTSYD.parquet` | 32,048 |
| 135 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_SOFR.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_SOFR.parquet` | 28,957 |
| 136 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_STLFSI4.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_STLFSI4.parquet` | 13,433 |
| 137 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_T10YIE.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_T10YIE.parquet` | 28,833 |
| 138 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_T5YIFR.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_T5YIFR.parquet` | 28,808 |
| 139 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_USEPUINDXD.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_USEPUINDXD.parquet` | 36,613 |
| 140 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_WALCL.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_WALCL.parquet` | 12,889 |
| 141 | `v15_high_density_sources/modeB_2024plus/pack1_fred/fred_WTREGEN.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack1_fred/fred_WTREGEN.parquet` | 12,890 |
| 142 | `v15_high_density_sources/modeB_2024plus/pack2_cftc_cot/cftc_cot_disagg_macro.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack2_cftc_cot/cftc_cot_disagg_macro.parquet` | 42,091 |
| 143 | `v15_high_density_sources/modeB_2024plus/pack2_cftc_cot/cftc_cot_legacy_macro.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack2_cftc_cot/cftc_cot_legacy_macro.parquet` | 111,315 |
| 144 | `v15_high_density_sources/modeB_2024plus/pack2_cftc_cot/cftc_cot_tff_macro.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack2_cftc_cot/cftc_cot_tff_macro.parquet` | 81,190 |
| 145 | `v15_high_density_sources/modeB_2024plus/pack3_ken_french/ken_french_daily_factors.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack3_ken_french/ken_french_daily_factors.parquet` | 37,661 |
| 146 | `v15_high_density_sources/modeB_2024plus/pack3_ken_french/kf_ff3_daily.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack3_ken_french/kf_ff3_daily.parquet` | 25,488 |
| 147 | `v15_high_density_sources/modeB_2024plus/pack3_ken_french/kf_ff5_daily.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack3_ken_french/kf_ff5_daily.parquet` | 29,933 |
| 148 | `v15_high_density_sources/modeB_2024plus/pack3_ken_french/kf_lt_rev_daily.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack3_ken_french/kf_lt_rev_daily.parquet` | 19,806 |
| 149 | `v15_high_density_sources/modeB_2024plus/pack3_ken_french/kf_mom_daily.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack3_ken_french/kf_mom_daily.parquet` | 20,271 |
| 150 | `v15_high_density_sources/modeB_2024plus/pack3_ken_french/kf_st_rev_daily.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack3_ken_french/kf_st_rev_daily.parquet` | 20,137 |
| 151 | `v15_high_density_sources/modeB_2024plus/pack4_binance_funding/binance_um_funding_market_aggregate.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack4_binance_funding/binance_um_funding_market_aggregate.parquet` | 245,774 |
| 152 | `v15_high_density_sources/modeB_2024plus/pack4_binance_funding/binance_um_funding_per_symbol.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack4_binance_funding/binance_um_funding_per_symbol.parquet` | 922,055 |
| 153 | `v15_high_density_sources/modeB_2024plus/pack5_finra_regsho/finra_cnms_market_breadth.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack5_finra_regsho/finra_cnms_market_breadth.parquet` | 62,804 |
| 154 | `v15_high_density_sources/modeB_2024plus/pack5_finra_regsho/finra_cnms_symbol_daily.parquet` | `/home/gpic/.local/state/mars-titan/v15_high_density_sources/.generations/modeB_20261206T032133Z_428743/pack5_finra_regsho/finra_cnms_symbol_daily.parquet` | 114,796,940 |

# MARS-TITAN V15 Full-Dataset Streaming Audit & Zero-Duplication Overlays (1926–2026)

**Executive Summary.** This audit performed a 100% element-by-element binary streaming scan of all `172/172` chunks (`67,847,230` rows, `36,787` sessions, `11,971,440,719` float elements, `63,693,444` logical valid targets with `__bcast.npy` decoding) in `dataset_v14_complete`, paired with a 100% Parquet footer & date-column metadata inventory of all Mode A lakes (`18,162,474,478` lake rows across `2,594` parquets, `0` unverified bounds, including `626,407,882` real US `1m` `1992–1999` bars) and physically isolated Mode B `2024+` holdout metadata (`125,863,837` rows, zero feature statistics leaked). Compact zstd-compressed V15 overlays totaling **`18.721 MiB`** (`< 300 MiB` budget) resolve all **`331 -> 0`** US-1926 vs Crypto `asset_uid` collisions (tagging `416` `CRYPTO_SPOT` + `15` UM perp-only `CRYPTO_PERP`), prove via real overlay-reader round-trip **`218 -> 0`** margin / **`271 -> 0`** strict / **`236,371 -> 0`** interior US stale-close quarantine (`AMUB` `117 -> 0`), separate theoretical `H_1Y` `120/120/252` grid calendars from real per-asset annual maturity, strip `42` Eastmoney CN future/mutable columns (`0` surviving), and replay the genuine V15 dual-clock / `mask_shape=[2]` QuantMind CSR path (recovering from the `855,413` US flood wipeout while collapsing `ch19` `|z|>=8` saturation `23.7727% -> 0.0000%` US and `47.7031% -> 0.0000%` CN).

- **Generated UTC:** `2026-12-06T01:51:53.816297+00:00`
- **Total Wall-Clock Audit Runtime:** `2852.82s`
- **Overlay Directory:** [`/home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays)
- **Total Disk Footprint Written:** `19,630,097` bytes (`18.721 MiB` / `300.000 MiB` hard ceiling — zero raw copy)
- **Index Metadata Master SHA-256 (`dataset_v14_complete`):** `77d0c129da69085270dd27ef1709192aff34e3852e9b9b052f574fdf28aafdfc`

## 1. Full 172/172 Binary Streaming Census of `dataset_v14_complete` (with `__bcast.npy` Decoding)

Every float element (`11,971,440,719` values across `45.44 GiB`) across all `172` store chunks was stream-verified with zero sampling shortcuts, decoding `__bcast.npy` session broadcasts identically to `SessionStoreV13`:

| Store | Chunks | Sessions | Rows | Date Range | Mode A `<2024` | Size | NaN / Inf | Struct Drift | `5/6` Empty H | Slot-0 Fill | Valid Targets |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `CN/century` | `3` | `1,930` | `818,063` | `1992-03-30..1999-12-29` | `True` | `0.08 GiB` | `0 / 0` | `0` | `3/3` | `99.4057%` | `813,201` (`99.4057%`) |
| `CN/modern` | `35` | `5,816` | `13,969,397` | `2000-01-04..2023-12-29` | `True` | `12.14 GiB` | `0 / 0` | `0` | `35/35` | `94.0634%` | `13,140,093` (`94.0634%`) |
| `CRYPTO/modern` | `3` | `3,393` | `406,722` | `2014-09-17..2023-12-31` | `True` | `0.15 GiB` | `0 / 0` | `0` | `3/3` | `93.3505%` | `379,677` (`93.3505%`) |
| `US/century` | `52` | `19,611` | `20,644,429` | `1926-07-01..1999-12-30` | `True` | `2.09 GiB` | `0 / 0` | `0` | `52/52` | `94.5281%` | `19,514,781` (`94.5281%`) |
| `US/modern` | `79` | `6,037` | `32,008,619` | `2000-01-03..2023-12-29` | `True` | `30.98 GiB` | `0 / 0` | `0` | `79/79` | `93.2427%` | `29,845,692` (`93.2427%`) |
| **TOTAL** | **`172`** | **`36,787`** | **`67,847,230`** | `1926-07-01..2023-12-31` | **`True`** | **`45.44 GiB`** | **`0 / 0`** | **`0`** | **`172/172`** | — | **`63,693,444`** |

- **`SessionStoreV13` `__bcast.npy` Cross-Verification (P0-5):** `US/century/chunk_00001` = `400,066` valid targets (`5435` sessions), `US/century/chunk_00005` = `400,315` valid targets (`675` sessions) — exact bit-for-bit match!
- **Horizon Structural Finding:** `100%` (`172/172`) chunks declare `horizon_mask` `width=6` with `support=[0]` (**5 of 6 horizons unmaterialized** on disk in V14).

### 1.1 Grids, Panels, Blocks & Century Companion Census

| Market | Grid Tickers | Modern Sessions | Modern Span | Century Sessions | Century Span | Panel Size | Panel NaN / Inf |
|---|---:|---:|---|---:|---|---:|---:|
| `US` | `15,731` | `6,037` | `2000-01-03..2023-12-29` | `25,648` | `1926-07-01..2023-12-29` | `4.22 GiB` | `302,386,833 / 0` |
| `CN` | `5,749` | `5,816` | `2000-01-04..2023-12-29` | `8,070` | `1990-12-19..2023-12-29` | `1.99 GiB` | `172,840,281 / 0` |
| `CRYPTO` | `431` | `3,393` | `2014-09-17..2023-12-31` | n/a | n/a | `n/a` | `n/a` |

CSR Feature Blocks total `40.19 GiB` across `24` blocks (`US`: `9`, `CN`: `9`, `CRYPTO`: `6`).

## 2. Complete Universe Canonical `BLAKE2b(digest_size=8)` `asset_uid` Master Map (`331 -> 0`)

- **Artifact:** [`asset_uid_master_map.parquet`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/asset_uid_master_map.parquet) (`48,791` total canonical instruments, `48,791` unique 62-bit UIDs, **`0` global collisions**, `0` out-of-range store-to-grid joins)
- **Crypto Instrument Typing (P0-1):** `416` `CRYPTO_SPOT` + `15` UM perp-only `CRYPTO_PERP` (`1000RATSUSDT, BIGTIMEUSDT, BLUEBIRDUSDT, BSVUSDT, BTCDOMUSDT, DEFIUSDT, DODOXUSDT, DOTECOUSDT, ETHWUSDT, FOOTBALLUSDT, KASUSDT, LUNA2USDT, ORBSUSDT, PYTHUSDT, TOKENUSDT`)
- **Cross-Producer Identity Parity (`merge_crypto_into_v14` US+CN vs Master Map):** listing date source = `canonical_24x7_crypto_store_utc`, `US+CRYPTO = 15,731`, `CN+CRYPTO = 5,749`, `US<->CN shared CRYPTO = 431`, `byte_for_byte_match = True`
- **Real US-1926 Century vs Crypto Legacy `asset_id` Collisions:** **`331 -> 0`**
- **Real US-1926 Century vs US-2000 Modern Legacy `asset_id` Overlaps:** **`5,030 -> 0`**
- **Witness #1 (`legacy_asset_id = 15400`):** `US_1926_CENTURY` (`KF_PORT_15400`, `1926-07-01`) -> `0x2143e0554a628248` vs `CRYPTO_PRE2024` (`COMBOUSDT`, `CRYPTO_SPOT`, `2023-06-02`) -> `0x2a79f6b41f73f69b` (distinct: `True`)

| Universe | Canonical Instruments |
|---|---:|
| `CN_1990_CENTURY` | `923` |
| `CN_2000_MODERN` | `5,318` |
| `CRYPTO_PRE2024` | `431` |
| `US_1926_CENTURY` | `26,745` |
| `US_2000_MODERN` | `15,300` |
| `US_V10_CONTINUO_EXTRA` | `74` |

## 3. Stale-Close Quarantine Mask Overlay (`218 -> 0` Reader-Verified) & Causal SEC 8-K / 3-Tier DLRET

- **Artifacts:** [`delisting_quarantine_overlay.parquet`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/delisting_quarantine_overlay.parquet) + [`delisting_post_exit_sec_followups.parquet`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/delisting_post_exit_sec_followups.parquet) + [`stale_close_quarantine_mask.parquet`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/stale_close_quarantine_mask.parquet) (`250,610` per-cell mask entries across US/CN/CRYPTO; reader join key = `(market, decision_session_idx, asset_uid)`; `mask_sha256_bound = True`, `n_excess_quarantine_cells = 0`)
- **US Modern Persisted-Parquet Reader Round-Trip Proof (`reader_roundtrip_verified = True`, `mask_sha256 = e3197a859972e1e4`, `n_mask_uid_mismatches = 0`, `n_excess_quarantine_tradable_cells = 0`):**
  - Exited (`lt < T - 20` margin, `5,565` tickers): `apply_overlay=False` -> **`218`**, `apply_overlay=True` -> **`0`**
  - Exited (strict `lt < T - 1`, `5,834` tickers): `apply_overlay=False` -> **`271`**, `apply_overlay=True` -> **`0`**
  - Interior halt/gap stale transitions (all assets, incl. survivors): **`236,371 -> 0`** (named `AMUB` witness: **`117 -> 0`**)
- **Forward-Only Causal Non-Trading Confirmation (`t_last + 20`) & Append-Only Post-Confirmation Follow-Ups (P1-1 / P1-21):** **`9,829`** causally confirmed 20-session non-trading episodes across **`6,473`** unique US assets (stamped strictly at `exit_confirmation_ts_ns = session_close_ts_ns(t_last + 20)` — ZERO whole-tape `last_t < T - 1` backdating; `269` Dec-2023 tail stops with `t_last + 20 >= T` remain unconfirmed at Mode A seal; `n_base_rows_shifted_by_post_exit_filing = 0`, `n_rows_post_exit_flag_leaked_at_exit = 0`); at-confirmation filings (`<= exit_confirmation_ts_ns`): Item `1.03` = `4`, Item `3.01` = `109`, Item `2.01` = `190`; separate append-only post-confirmation 180d follow-up records (`> exit_confirmation_ts_ns`, persisted in `delisting_post_exit_sec_followups.parquet`): **`221`** records across **`111`** assets (Item `1.03` = `1`, Item `3.01` = `57`, Item `2.01` = `67`).
- **CN Modern:** `0 -> 0` margin, `13,968 -> 0` interior.
- **CRYPTO Modern:** `0 -> 0` margin, `0 -> 0` strict.

### 3.1 Mandatory 4-Arm DLRET Sensitivity Sweep (Transparent Denominators, P1-6/P1-21)

| Sensitivity Arm | Total | Finite | Unknown (NaN) | Ruin | Cond. Mean (Finite) | Full Pop. Mean | Full Bound (Unk=`-55%`) | Full Bound (Unk=`-100%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `calibrated_prior` | `9,829` | `6,787` | `3,042` | `0` | `-0.4328` | `NaN` | `-0.4691` | `-0.6084` |
| `prior_minus_30pct` | `9,829` | `9,829` | `0` | `0` | `-0.3000` | `-0.3000` | `-0.3000` | `-0.3000` |
| `prior_minus_55pct` | `9,829` | `9,829` | `0` | `0` | `-0.5500` | `-0.5500` | `-0.5500` | `-0.5500` |
| `wipeout_minus_100pct` | `9,829` | `9,829` | `0` | `9,829` | `-1.0000` | `-1.0000` | `-1.0000` | `-1.0000` |

### 3.2 Named Witness #2 Stale-Close Tickers (Reader-Measured Remaining = `0/8`)

| Ticker | `asset_uid` | Last Session | Last Date | Fabricated `y_before` | Remaining After | Exchange Tier | DLRET Tier | Separate Post-Exit Follow-Up |
|---|---|---:|---|---:|---:|---|---|---:|
| `AABA` | `0x1021f4a72958e8a9` | `4968` | `2019-10-02` | `-0.007886` | `False` | `NASDAQ` | `TIER2_EXCHANGE_PRIOR` | `False` |
| `ACHN` | `0x35d4cff573c4c8b9` | `5047` | `2020-01-27` | `-0.010839` | `False` | `NASDAQ` | `TIER2_EXCHANGE_PRIOR` | `False` |
| `ADSW` | `0x1f40dbd7fce616eb` | `5240` | `2020-10-29` | `+0.001797` | `False` | `NYSE` | `TIER2_EXCHANGE_PRIOR` | `False` |
| `BOSS` | `0x1e2c5678c8f14f49` | `6003` | `2023-11-10` | `+0.000107` | `False` | `NYSE` | `TIER2_EXCHANGE_PRIOR` | `False` |
| `CATC` | `0x00ea609053952c5e` | `5915` | `2023-07-10` | `-0.001217` | `False` | `UNKNOWN` | `TIER3_RUIN_OR_UNOBSERVED` | `False` |
| `QIWI` | `0x27800cfb084b4759` | `5573` | `2022-02-25` | `-0.002981` | `False` | `UNKNOWN` | `TIER3_RUIN_OR_UNOBSERVED` | `False` |
| `RESI` | `0x10e40bb7e2ea59cb` | `6016` | `2023-11-30` | `-0.020093` | `False` | `NYSE` | `TIER2_EXCHANGE_PRIOR` | `False` |
| `WIZ` | `0x0400f04c8373dc39` | `6003` | `2023-11-10` | `+0.000038` | `False` | `NASDAQ` | `TIER2_EXCHANGE_PRIOR` | `False` |

## 4. Shifted `H_1Y` `120/120/252` Pre-2024 Calendars: Theoretical Grid vs Real Per-Asset Maturity (P1-20)

- **Artifact:** [`shifted_h1y_calendars.json`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/shifted_h1y_calendars.json) (`calendar_scope = theoretical_grid_calendar_plus_real_per_asset_maturity`, strict seal `< 2024-01-01T00:00:00Z`, 5-session embargoes, `0` phase overlap)

### 4.1 Theoretical Session-Grid Calendars (`THEORETICAL_GRID_ONLY`)

| Calendar | Sessions | Shift | Train Decisions | Val (`120`) | Cal (`120`) | Eval (`252`) | Last Theoretical Exit | `< 2024-01-01Z` |
|---|---:|---:|---:|---|---|---|---|---:|
| `CN_1990` | `8,070` | `253` | `6,551` (`1990-12-19..2017-09-27`) | `2018-10-25..2019-04-22` | `2020-05-18..2020-11-11` | `2021-12-03..2022-12-15` | `2023-12-29` | `True` |
| `CN_2000` | `5,816` | `253` | `4,297` (`2000-01-04..2017-09-27`) | `2018-10-25..2019-04-22` | `2020-05-18..2020-11-11` | `2021-12-03..2022-12-15` | `2023-12-29` | `True` |
| `CRYPTO_PRE2024` | `3,393` | `366` | `1,422` (`2014-09-17..2018-08-08`) | `2019-08-15..2019-12-12` | `2020-12-18..2021-04-16` | `2022-04-23..2022-12-30` | `2023-12-31` | `True` |
| `US_1926` | `25,648` | `253` | `24,129` (`1926-07-01..2017-12-14`) | `2018-12-27..2019-06-19` | `2020-06-29..2020-12-16` | `2021-12-28..2022-12-27` | `2023-12-29` | `True` |
| `US_2000` | `6,037` | `253` | `4,518` (`2000-01-03..2017-12-14`) | `2018-12-27..2019-06-19` | `2020-06-29..2020-12-16` | `2021-12-28..2022-12-27` | `2023-12-29` | `True` |

### 4.2 Realized Per-Asset Annual `H_1Y` Maturity Census (Positive Finite Prices & Honest Settlement Evidence)

Survivor maturity verifies positive finite daily-close `price_raw > 0` at decision `t`, entry `t+1`, and exit `t+shift` under the actual observation availability clock `session_close_ts_ns(exit_session) + settlement_lag_ns < 2024-01-01Z` (for `CRYPTO_PRE2024`, the `2023-12-31` daily close matures at `2024-01-01T00:00:00Z == SEAL`, so **`323`** eval cells on that exit day are classified honestly as `n_immature_post_seal` with zero Mode A seal leak!). CN and CRYPTO early exits have **no delisting settlement feed on disk** and are therefore classified honestly as **`delisted_unobserved_settlement_tier3` (`TIER3_RUIN_OR_UNOBSERVED`, `0` assumed Tier-2 matured cells)**.

| Market | Phase | Total Traded Cells | Survivor Matured | Untradeable Entry | Exit Gap/Halt | Delist Tier-2 Matured | Delist Tier-3 Unobs. | Post-Seal Immature |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `CN_2000` | `train` | `7,434,686` | `6,916,540` | `66,016` | `206,747` | `0` | `245,383` | `0` |
| `CN_2000` | `val` | `426,252` | `422,986` | `279` | `1,083` | `0` | `1,904` | `0` |
| `CN_2000` | `cal` | `470,462` | `467,958` | `286` | `806` | `0` | `1,412` | `0` |
| `CN_2000` | `eval` | `1,188,764` | `1,175,894` | `503` | `2,171` | `0` | `10,196` | `0` |
| `CRYPTO_PRE2024` | `train` | `6,902` | `6,603` | `1` | `19` | `0` | `279` | `0` |
| `CRYPTO_PRE2024` | `val` | `8,624` | `8,251` | `1` | `38` | `0` | `334` | `0` |
| `CRYPTO_PRE2024` | `cal` | `23,300` | `22,827` | `6` | `57` | `0` | `410` | `0` |
| `CRYPTO_PRE2024` | `eval` | `82,439` | `76,558` | `24` | `189` | `0` | `5,345` | `323` |
| `US_2000` | `train` | `19,157,921` | `18,194,763` | `292,139` | `247,996` | `167,080` | `255,943` | `0` |
| `US_2000` | `val` | `894,096` | `808,661` | `18,846` | `9,531` | `50,797` | `6,261` | `0` |
| `US_2000` | `cal` | `934,178` | `849,503` | `8,162` | `10,651` | `60,670` | `5,192` | `0` |
| `US_2000` | `eval` | `2,353,272` | `2,064,596` | `45,068` | `43,861` | `187,643` | `12,104` | `0` |

## 5. Eastmoney CN 100% Full-Disk Allowlist & Lookahead/Mutable Audit (P1-10)

- **Artifact:** [`eastmoney_clean_schema_audit.json`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/eastmoney_clean_schema_audit.json) (`34` Eastmoney parquets audited; `42` denylisted future/snapshot/mutable columns stripped, `1` non-allowlisted stripped, **`0` surviving forbidden columns**, **`0` notice-date ordering violations** (`avail_date > NOTICEDATE/NOTICE_DATE`); other `31` files method = `parquet_footer_schema_and_date_bounds_only`)

| Table | Input Rows | Mode A Kept | Seal Dropped | Undated/Bad Quarantined | Notice Order Viol. | Cols In -> Kept | Stripped Denylisted Columns |
|---|---:|---:|---:|---:|---:|---|---|
| `buybacks` | `1,943` | `1,853` | `1` | `89` | `0` | `68 -> 34` | `REPURPROGRESS`, `SHMRSLTNOTICEDATE`, `UPDATEDATE`, `FINISHDATE`, `REPURADVANCEDATE`, `NEWPRICE`, `ZSZ`, `CPRICE`, *(+29 more)* |
| `dividends` | `42,389` | `42,389` | `0` | `0` | `0` | `30 -> 29` | `ASSIGN_PROGRESS`, `EX_DIVIDEND_DAYS`, `D10_CLOSE_ADJCHRATE`, `BD10_CLOSE_ADJCHRATE`, `D30_CLOSE_ADJCHRATE` |
| `share_capital` | `266,057` | `265,983` | `74` | `0` | `0` | `73 -> 77` | *(none)* |

## 6. QuantMind US & CN Real V15 Dual-Clock / `mask_shape=[2]` CSR Replay & `Gate_QM_3` Audit (P1-22)

- **Artifacts:** [`quantmind_antiflood_overlay_audit.json`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/quantmind_antiflood_overlay_audit.json), [`quantmind_v15_dual_mask_csr_US.parquet`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_US.parquet), [`quantmind_v15_dual_mask_csr_CN.parquet`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_CN.parquet) (`315` input parquets, `27,074,467` rows, `4` post-2024 files verified blocklisted)
- **Strict `Gate_QM_3` Honest Verdict (144 market×era×channel cells):** `strict_all_144_cells_passed = False` (`37/144` passed, `107` failed; dense core 60 cells passed = `False`, `n_dense_core_failures = 24`; all eras `|z|>=8 < 0.5%` = `True`)

| Market | Events In | Primaries Kept | Secondary Kept | Dedup Lineage | Quarantined | Rejected | Legacy Flood Dropped -> V15 Flood Dropped | Flood Primaries Recovered |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `US` | `9,553,719` | `3,736,347` | `3,219,298` | `1,490,640` | `1,107,434` | `0` | **`855,413 -> 0`** | `4,551/4,551` (`100.0000%`) |
| `CN` | `6,585,005` | `5,904,640` | `561,321` | `67,700` | `51,344` | `0` | **`1,379 -> 0`** | `431/431` (`100.0000%`) |

### 6.1 `Gate_QM_3` Anti-Collapse & Per-Era Signal Health on V15 Dual-Mask CSR

| Market | Slice | Rows (`event_day` / `carry_only`) | `ch19` `|z|>=8` | `ch20` `|z|>=8` | `ch19` Active IQR | Channels IQR `>=0.25` (Dense Core) | Beat Const+Spearman | Era Fallback Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `US` | `full_span` | `15,996,081` (`3,073,529` / `12,922,552`) | `0.0000%` | `0.0000%` | `1.1614` | `11/24` (`10/10`) | `7/24` | `0.0000%` |
| `US` | `2000_2009` | `1,576,176` (`127,552` / `1,448,624`) | `0.0000%` | `0.0000%` | `0.1749` | `4/24` (`3/10`) | `7/24` | `0.0000%` |
| `US` | `2010_2017` | `7,985,157` (`1,560,634` / `6,424,523`) | `0.0000%` | `0.0000%` | `1.1588` | `10/24` (`10/10`) | `8/24` | `0.0000%` |
| `US` | `2018_2023` | `6,434,748` (`1,385,343` / `5,049,405`) | `0.0000%` | `0.0000%` | `1.1726` | `10/24` (`9/10`) | `7/24` | `0.0000%` |
| `CN` | `full_span` | `11,713,472` (`2,074,924` / `9,638,548`) | `0.0000%` | `0.0000%` | `1.3072` | `9/24` (`8/10`) | `6/24` | `4.1667%` |
| `CN` | `2000_2009` | `1,266,337` (`162,965` / `1,103,372`) | `0.0000%` | `0.0000%` | `1.3687` | `9/24` (`8/10`) | `6/24` | `4.1667%` |
| `CN` | `2010_2017` | `4,589,264` (`757,462` / `3,831,802`) | `0.0000%` | `0.0000%` | `1.1795` | `9/24` (`8/10`) | `6/24` | `4.1667%` |
| `CN` | `2018_2023` | `5,857,871` (`1,154,497` / `4,703,374`) | `0.0000%` | `0.0000%` | `1.3878` | `9/24` (`8/10`) | `8/24` | `4.1667%` |

- **US Leak-Free Scaler Fit & 24-Ch Readback:** Scaler fit strictly on `H_1Y` `train` (`<= 2017-12-14`, `val_start=2018-12-27`, `eval_start=2021-12-28`, `0` val / `0` cal / `0` eval sessions leaked); V14 `ch19` `|z|>=8` = `23.7727%` -> V15 `0.0000%` (scale `0.0916`); persisted CSR readback (`117,065` rows, `mask_shape=[2]`): `0` raw `ch0..17` / `0` z `ch0..17` / `0` z `ch18` / `0` z `ch19..23` inactive violations (`all_24ch = 0`, `invalid_mask = 0`, `nonfinite = 0`).
- **CN Leak-Free Scaler Fit & 24-Ch Readback:** Scaler fit strictly on `H_1Y` `train` (`<= 2017-09-27`, `val_start=2018-10-25`, `eval_start=2021-12-03`, `0` val / `0` cal / `0` eval sessions leaked); V14 `ch19` `|z|>=8` = `47.7031%` -> V15 `0.0000%` (scale `0.0500`); persisted CSR readback (`99,140` rows, `mask_shape=[2]`): `0` raw `ch0..17` / `0` z `ch0..17` / `0` z `ch18` / `0` z `ch19..23` inactive violations (`all_24ch = 0`, `invalid_mask = 0`, `nonfinite = 0`).
- **US ETF vs Single-Stock Macro Scope Isolation (P1-4):** `4,341` replay ETFs (incl. `SPY` slot `3453` = `INDEX_ETF_HEDGE`) classified strictly as `INDEX_ETF_HEDGE` (`10,959` `SINGLE_STOCK_US`); stock-scoped macro `ch18` leakage onto ETFs = **`0`** across `1,971,991` full-CSR ETF rows (`0` on persisted CSR readback; note: `asset_uid_master_map.parquet` retains `SINGLE_STOCK_US` for `merge_crypto_into_v14.py` byte-parity while QuantMind replay assigns `INDEX_ETF_HEDGE` using the identical 62-bit Master Map `asset_uid`).

## 7. Mode A Lake Parquet Footer & Date-Column Metadata Inventory (1926–2023, P2-3 Explicit Method)

**Inventory Method:** `parquet_footer_and_date_column_metadata_only` — distinguishes Parquet footer & date-column verification across all `2,594` lake parquets (`18,162,474,478` rows) from the 100% binary element-by-element stream scan of `dataset_v14_complete/store/` (`67,847,230` rows, `11,971,440,719` floats). Date-bound verification breakdown: `undated_static_reference_table` = `7`, `verified_date_col_scan` = `10`, `verified_footer_stats` = `2,577`; **`0` unverified-bound parquets**, `7` undated static reference tables.

| Dataset Root | Files | Parquets | Parquet Rows | Total Size | Date Span | Raw Files `>=2024` (Need Seal) | Unverified Bounds |
|---|---:|---:|---:|---:|---|---:|---:|
| `dataset_v10_continuo_1926_2023` | `498` | `453` | `6,162,903,100` | `99.94 GiB` | `1854-12-01..2023-12-31` | `0` | `0` |
| `dataset_v10_moderno_2000_2023` | `386` | `343` | `4,754,726,309` | `81.73 GiB` | `1900-01-01..2023-12-31` | `0` | `0` |
| `dataset_v11_crypto_24x7_pre2024` | `15` | `13` | `434,683` | `0.04 GiB` | `2000-01-03..2023-12-31` | `0` | `0` |
| `external_v13` | `110,655` | `14` | `73,669,603` | `11.96 GiB` | `1962-01-02..2023-12-31` | `0` | `0` |
| `external_v14` | `473` | `451` | `95,422,474` | `2.35 GiB` | `1913-01-01..2023-12-31` | `0` | `0` |
| `multiframe_market_lake_v10` | `1,330` | `1,320` | `7,075,318,309` | `88.08 GiB` | `1854-12-01..2026-11-30` | `885` | `0` |
| `v14_classified_archive` | `12,130` | `0` | `0` | `14.28 GiB` | *(archive/static)* | `0` | `0` |

**US `1m` `1992–1999` Real Intraday Bars (`dataset_v10_continuo_1926_2023`):** `8` annual parquets containing **`626,407,882`** real 1-minute bars (`4.44 GiB`) out of `3,191,373,184` total `1992–2023` US 1-minute bars.

**Undated Static Reference Tables (explicitly classified):** `dataset_v10_continuo_1926_2023/CN/macro_y_sectores/cn_sector_taxonomy_810.parquet`, `dataset_v10_continuo_1926_2023/US/macro_y_sectores/us_sector_taxonomy_4213.parquet`, `dataset_v10_moderno_2000_2023/CN/macro_y_sectores/cn_sector_taxonomy_810.parquet`, `dataset_v10_moderno_2000_2023/US/macro_y_sectores/us_sector_taxonomy_4213.parquet`, `external_v14/cn_cninfo_disclosures/szse_stock_map.parquet`, `multiframe_market_lake_v10/hierarchical_news_sector/sector_taxonomy/cn_sector_taxonomy_810.parquet`, `multiframe_market_lake_v10/hierarchical_news_sector/sector_taxonomy/us_sector_taxonomy_4213.parquet`

## 8. Physically Isolated Mode B `2024+` Holdout Inventory (Metadata-Only)

- **Artifact:** [`modeB_inventory_only.json`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/modeB_inventory_only.json) (`isolation_policy = METADATA_ROW_COUNTS_DATE_BOUNDS_ONLY_ZERO_FEATURE_STATS`, `mixed_into_mode_a = False`)

| Mode B Holdout Root | Files | Parquets | Parquet Rows | Total Size | Date Span |
|---|---:|---:|---:|---:|---|
| `dataset_v11_holdout_2024_continuo` | `54` | `53` | `62,767,611` | `0.70 GiB` | `2024-01-01..2024-12-31` |
| `dataset_v11_holdout_2024_crypto` | `13` | `12` | `328,615` | `0.02 GiB` | `2024-01-01..2024-12-31` |
| `dataset_v11_holdout_2024_moderno` | `55` | `53` | `62,767,611` | `0.71 GiB` | `2024-01-01..2024-12-31` |

## 9. Materialized Zero-Duplication V15 Overlays & SHA-256 Receipts

| Overlay Artifact | Size | SHA-256 Prefix (16 hex) |
|---|---:|---|
| [`asset_uid_master_map.parquet`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/asset_uid_master_map.parquet) | `2.08 MiB` | `eaa0c54b8f848858` |
| [`asset_uid_master_map_audit.json`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/asset_uid_master_map_audit.json) | `0.01 MiB` | `776858734917df59` |
| [`delisting_post_exit_sec_followups.parquet`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/delisting_post_exit_sec_followups.parquet) | `0.02 MiB` | `bd5730f9817e205f` |
| [`delisting_quarantine_audit.json`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/delisting_quarantine_audit.json) | `0.01 MiB` | `fcb5e7d377ff544c` |
| [`delisting_quarantine_overlay.parquet`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/delisting_quarantine_overlay.parquet) | `0.51 MiB` | `1c5081c1a89dc81f` |
| [`eastmoney_clean_schema_audit.json`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/eastmoney_clean_schema_audit.json) | `0.03 MiB` | `3112f51656db9296` |
| [`full_disk_mode_a_inventory.json`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/full_disk_mode_a_inventory.json) | `1.04 MiB` | `dd0a71a53154cfb6` |
| [`modeB_inventory_only.json`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/modeB_inventory_only.json) | `0.05 MiB` | `24566d1cdb4d385f` |
| [`quantmind_antiflood_overlay_audit.json`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/quantmind_antiflood_overlay_audit.json) | `0.53 MiB` | `79f95ff1a251a988` |
| [`quantmind_v15_dual_mask_csr_CN.parquet`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_CN.parquet) | `5.21 MiB` | `73c129aa71c0c31f` |
| [`quantmind_v15_dual_mask_csr_US.parquet`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_US.parquet) | `6.56 MiB` | `0e622c8171f3ae7d` |
| [`shifted_h1y_calendars.json`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/shifted_h1y_calendars.json) | `0.06 MiB` | `269d2120bd85d0da` |
| [`stale_close_quarantine_mask.parquet`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/stale_close_quarantine_mask.parquet) | `2.49 MiB` | `e3197a859972e1e4` |
| [`v14_complete_172_chunk_census.json`](file:///home/gpic/.local/state/mars-titan/v15_clean_data_layer/full_dataset_overlays/v14_complete_172_chunk_census.json) | `0.10 MiB` | `ccb8e7cdaa332550` |

## 10. Unresolved Items & Operational Guardrails

1. **Tier 1 Observed US CRSP Terminal Delisting Prices:** Raw disk stores contain Dolt/SEC exchange listings and SEC `8-K` Items `1.03`/`3.01`/`2.01`, not CRSP `DLRET` cash payouts. All `9,829` causally confirmed 20-session non-trading episodes remain tagged `dlret_is_imputed=True`, base rows remain 100% immutable at `exit_confirmation_ts_ns = session_close_ts_ns(t_last + 20)` (post-confirmation 180d SEC follow-ups live strictly in separate append-only `delisting_post_exit_sec_followups.parquet`), and unknown-exchange episodes remain explicit `NaN` with full-inventory `-55%` / `-100%` bounds reported alongside the 4-arm sweep.
2. **Raw Lake Files Extending Past `2023-12-31` & Scrape-Time Leakage:** `885` raw files inside `multiframe_market_lake_v10` extend past `2023-12-31`, and `external_v14` Eastmoney CN tables embed both future-return columns and mutable post-announcement completion fields. All Mode A consumers MUST enforce the strict `< 2024-01-01` seal and V2 announcement-time allowlist.
3. **V14 5/6 Empty Horizons:** Confirmed across `172/172` store chunks (`support=[0]` of `width=6`); multi-horizon training on `H_7D`/`H_1M`/`H_3M`/`H_1Y` must compute exact causal returns from adjusted prices + corporate-action overlays and never apply `y1 * sqrt(h)`.
4. **Strict `Gate_QM_3` Measured Failure-Reason Breakdown:** Across all `144` market×era×channel cells (`141/144` with measurable positive active support), `107` fail strict `Gate_QM_3` (`24` dense-core): `3` zero-support cells (`active_rows == 0`, saturation/IQR unmeasurable (`CN/2000_2009/qm_macro_policy_event_intensity`, `CN/2010_2017/qm_macro_policy_event_intensity`, `CN/2018_2023/qm_macro_policy_event_intensity`)), `78` positive-support sparse cells (`active_rows > 0`, `<25%` nonzero on active rows -> `IQR_z < 0.25`), `12` active (`>=25%` nonzero) cells with `IQR_z < 0.25`, and `14` high-dispersion (`IQR_z >= 0.25`) cells failing ONLY the constant-median / Spearman control; e.g. `US/2000_2009/qm_earnings_surprise_intensity` (`40.0699%` nonzero, `IQR=1.2196`, `Spearman=1.0000`), `US/2000_2009/qm_macro_policy_event_intensity` (`100.0000%` nonzero, `IQR=1.1080`, `Spearman=1.0000`), `US/2010_2017/qm_macro_policy_event_intensity` (`100.0000%` nonzero, `IQR=1.1080`, `Spearman=1.0000`), `US/2010_2017/qm_net_materiality_sentiment` (`32.3210%` nonzero, `IQR=0.4812`, `Spearman=1.0000`). Exact strict 144-cell and dense-core 60-cell verdicts are reported openly in Section 6 and `quantmind_antiflood_overlay_audit.json`.

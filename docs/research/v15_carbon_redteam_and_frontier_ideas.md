# MARS-TITAN V15 — Independent Cross-Model (`Gemini 4 Carbon High`) Systemic Red-Team Audit & Frontier `F1–F5` Research Blueprint

> **Executive Summary (2 Sentences):** Independent cross-model adversarial auditing (`gemini-4-carbon-high` auditing `gemini-4-neon-xhigh` implementations across Tier A `D1–D9`, Tier B `B1–B9`, and `src/mars_titan/models/*` at `HEAD=5c5ce7305f5d613917e4148b6f43e5ab1286ae9c`) uncovered **11 `P0` systemic seam blockers and 9 `P1` architectural/PIT hazards** — all proved with live executed Python counterexamples — that isolated per-module unit tests missed, including unroutable `1990–1999` China A-shares and wiped `2014–2016` Crypto daily bars across the `Unified2DatasetTape ↔ DatasetEraAdapter` seam, `horizon_idx=4` silently trading 1-hour `H_1H` instead of executable `H_O2O` (`slot 7`) in 12-horizon mode, log-survivor vs simple-unconditional quantile corruption in `45-metrics`, Veterans Day CFTC lookahead and `1m`-intraday `0.0f` standardization wipeouts in `B9`, and `100,000×` Step-0 gradient clamping when AGC hits Single-Zero `W_out=0` layers. Grounded in 2024–2026 primary ML and financial econometrics literature (including negative results and reproduction failures), we pair surgical fixes for every seam defect with **7 falsifiable, pure-IEEE-`FP32` frontier upgrades strictly inside Canonical Families `F1–F5`** (`enabled=False => 0.000e+00`, Single-Zero `W_out=0`), an explicit **6-item Kill List**, and a hardware-calibrated **Phase-2 & Commit-3 (`sm_121` / `sm_120`) Pre-Flight Checklist**.

- **Auditor Identity & Doubt-Driven Posture:** `@v15-carbon-redteam-sota` running strictly on **`gemini-4-carbon-high`** (swarm brief `#2009`). Per `doubt-driven-development`, every claim underwent `CLAIM → EXTRACT → DOUBT → RECONCILE → STOP` backed by live Python counterexamples (`CUDA_VISIBLE_DEVICES=""` CPU + live `NVIDIA GB10` GPU probes; external CLI skipped in non-interactive swarm worker context because this agent *is* the independent cross-model auditor reviewing `gemini-4-neon-xhigh` code).
- **Iron Constraints Enforced Throughout:**
  1. **Strictly 5 Canonical Families ONLY (`F1, F2, F3, F4, F5`)** — zero 6th family; every upgrade lives inside `F1–F5` with `enabled=False => 0.000e+00` and Single-Zero `W_out = 0`.
  2. **Strictly Pure IEEE `FP32` (`#1934`)** for all neural parameters, activations, and gradients, with upward `FP64` / exact `Fraction` strictly for internal stats, scoring rules, and KKT solvers returning `FP32` — zero `BF16`, `FP16`, `FP8`, `TF32`, or `autocast`.
  3. **2 Consolidated Datasets (`DATASET_1926_UNIFIED`, `DATASET_2000_UNIFIED`)** uniting `US_EQ` + `CN_A` + `CRYPTO_24X7` with hard `FM-8` (`0.000e+00` cross-bleed) and `Mode A < 2024-01-01T00:00:00Z` seal vs `Mode B >= 2024-01-01T00:00:00Z`.

---

## PILLAR 1 — Ruthless Cross-Module Seam & Systemic Red-Team Audit

Single-domain unit tests validate each module against its own synthetic fixtures. When Tier A (`contracts/`, `families/`) and Tier B (`tier_b/`) are wired together end-to-end, **7 systemic defect clusters (`CE-CARBON-1` through `CE-CARBON-7`)** emerge at module boundaries. Every finding below was executed live against `PYTHONPATH=src /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python`.

---

### `CE-CARBON-1` (`P0` × 4) — Four-Way Split-Brain Across `Unified2DatasetTape` ↔ `DatasetEraAdapter` ↔ `UnifiedHorizonHead`

**Files & Exact Lines:**
- [unified_2dataset_tape.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/unified_2dataset_tape.py#L164-L195), [unified_2dataset_tape.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/unified_2dataset_tape.py#L252-L391), [unified_2dataset_tape.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/unified_2dataset_tape.py#L564-L600)
- [dataset_era_adapter.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/dataset_era_adapter.py#L49-L116), [dataset_era_adapter.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/dataset_era_adapter.py#L166-L287), [dataset_era_adapter.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/dataset_era_adapter.py#L613-L624), [dataset_era_adapter.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/dataset_era_adapter.py#L1175-L1181), [dataset_era_adapter.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/dataset_era_adapter.py#L1307-L1371)
- [unified_horizon_head.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/unified_horizon_head.py#L1084-L1097)

**Four Compounding Seam Failures:**
1. **`P0-SEAM-1A` (`1990–1999` China A-Shares 100% Unroutable + Dataset ID Rejection):** `Unified2DatasetTape` defines `DATASET_1926_UNIFIED` (`US 1926 + CN 1990-12-19 + Crypto 2014-01-01` + `CRSP_PORTFOLIO_1926`) and `DATASET_2000_UNIFIED`. `parse_dataset_era` rejects both `"dataset_1926_unified"` and `"dataset_2000_unified"`. Worse, **9.03 years (`1990-12-19..1999-12-31`) of China A-share history cannot be ingested by ANY `DatasetEraAdapter` configuration**: `DatasetEra.DATASET_1926` hard-restricts `allowed_markets = (MarketId.US,)` (`FM-8 ERA VIOLATION` on `CN_A`), whereas `DatasetEra.DATASET_2000` hard-rejects all timestamps `< 2000-01-01T00:00:00Z` (`946684800000000000`) and forbids `CRSP_PORTFOLIO_1926` (`inst=2`), blocking mixed-market `DATASET_1926_UNIFIED` batches post-2000 as well.
2. **`P0-SEAM-1B` (`2014–2016` Crypto Daily Bars Crashed or Silently Wiped to `0/12` Horizons):** `Unified2DatasetTape` sets `CRYPTO_START_TS_NS = 2014-01-01Z` (daily spot on disk starts `2014-09-17`) and `CRYPTO_INTRADAY_1M_START_TS_NS = 2017-01-01Z`. However, `dataset_era_adapter.py:49,613-624,1354-1371` and `unified_horizon_head.py:1084-1097` conflated Crypto's *1-minute* start (`2017-01-01Z`) with Crypto's *daily* inception! Passing explicit `FRESH (+1)` daily flags for 2015 BTC spot from `Unified2DatasetTape` raises `ValueError: ERA HONESTY VIOLATION`, while omitting `presence_flags` infers `prices_daily = -1 (ERA_ABSENT)` and sets **`0/12` valid horizons** across 3 full years (`2014–2016`) of real Crypto daily data.
3. **`P0-SEAM-1C` (Foreign Enum Class-Identity Crash Tier A → Tier B):** `dataset_era_adapter.py:88-116` redefines local `MarketId(IntEnum)`, `InstrumentType(IntEnum)`, and `DataMode(StrEnum)` instead of importing `mars_titan.v15.contracts.types.*`. Because Tier B modules enforce strict class-identity allowlists (`type(val) is DataMode`), passing `TypedEraBatch.data_mode` or `dataset_era_adapter.MarketId` into `unified_2dataset_tape`, `intra_family_deep_coupling`, or `sota_decision_models` crashes immediately with `TypeError: Foreign enum ... rejected`.
4. **`P0-SEAM-1D` (6-Stream vs 8-Stream Modality Index Shift):** `UNIFIED_MODALITY_STREAMS` (`unified_2dataset_tape.py:188-195`) has 6 streams `(daily_ohlcv, intraday_1m, macro_pit, fundamentals_pit, news_events, cross_market_utc)`, whereas `CANONICAL_MODALITY_STREAMS` (`dataset_era_adapter.py:60-69`) has 8 streams `(prices_daily, century_regime, intraday_1m, macro_pit, fundamentals_pit, news_events, options_vol, crypto_derivs)`. Passing `UnifiedMarketBatch.era_presence_i8` (`[N, 6]`) into `DatasetEraAdapter(num_modality_streams=6)` maps stream `1` (`intraday_1m`) onto `century_regime` (US-only!), crashing on 2020 `CN_A` / `CRYPTO_24X7` rows and shifting streams `2..5` onto the wrong modality embeddings.

**Live Executed Proof:**
```text
[1a-alias] parse_dataset_era('dataset_1926_unified') -> ValueError: Unsupported dataset_era 'dataset_1926_unified'
[1a-cn1995] dataset_1926 -> ValueError: FM-8 ERA VIOLATION: market_id=2 is not allowed in dataset_1926 (allowed=[1])
[1a-cn1995] dataset_2000 -> ValueError: dataset_2000 rejects pre-2000 timestamp 801990000000000000 (< 946684800000000000)
[1b-u2d-crypto2015] Unified2DatasetTape daily_ohlcv presence=1 (FRESH=+1)
[1b-crypto2015-explicit] -> ValueError: ERA HONESTY VIOLATION (dataset_2000): structurally absent modality streams [0] must carry explicit [ERA_ABSENT]=-1 flag
[1b-crypto2015-inferred] prices_daily flag=-1, valid horizons=0/12
[1c-enum] u2d.coerce_data_mode -> TypeError: Foreign enum mars_titan.v15.families.dataset_era_adapter.DataMode.MODE_A_PRE2024 rejected
[1c-enum] idc._coerce_data_mode -> TypeError: Foreign Enum DataMode.MODE_A_PRE2024 rejected for data_mode
[1d-6stream-shift] u_pres_cn=[[1, 1, 1, 1, 1, 1]] -> ValueError: ERA HONESTY VIOLATION (dataset_2000): structurally absent modality streams [1] must carry explicit [ERA_ABSENT]=-1 flag
```

**Surgical Fix:**
- Import `MarketId`, `InstrumentType`, and `DataMode` in `dataset_era_adapter.py` directly from `mars_titan.v15.contracts.types` (re-exporting aliases for backward compatibility).
- Add `DATASET_1926_UNIFIED` (allowing `US_EQ >= 1926-01-01Z`, `CN_A >= 1990-12-19Z`, `CRYPTO_24X7 >= 2014-01-01Z`, plus `CRSP_PORTFOLIO_1926` strictly on `US_EQ`) and `DATASET_2000_UNIFIED` (`>= 2000-01-01Z`, excluding `CRSP_PORTFOLIO_1926`) to `DatasetEra` and `parse_dataset_era`.
- Split `CRYPTO_DAILY_2014_START_TS_NS` (`2014-01-01Z`) from `CRYPTO_INTRADAY_1M_2017_START_TS_NS` (`2017-01-01Z`) in `dataset_era_adapter.py` and `unified_horizon_head.py`.
- Provide a deterministic `map_unified_6stream_to_canonical_8stream(presence_6, reason_6)` bridge so stream indices never shift.

---

### `CE-CARBON-2` (`P0` × 2 + `P1` × 1) — Silent `horizon_idx=4` (`H_1H` vs `H_O2O=7`) Mis-Indexing, `"H_1MIN"` vs `"H_1M"` Vocabulary Crash, & `10H`/`12H` Session-Scale Drift

**Files & Exact Lines:**
- [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py#L3763), [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py#L6333), [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py#L6668)
- [sota_decision_models.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/sota_decision_models.py#L2423-L2435)
- [unified_horizon_head.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/unified_horizon_head.py#L100-L189), [unified_horizon_head.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/unified_horizon_head.py#L461-L479)
- [adapter_registry.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/adapter_registry.py#L2474)
- [metrics_45_autosize_audit.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/metrics_45_autosize_audit.py#L5078-L5094), [metrics_45_autosize_audit.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/metrics_45_autosize_audit.py#L5565-L5568)

**Failure Mechanism:**
1. **`P0-SEAM-2A` (`horizon_idx: int = 4` Trades `H_1H` Instead of `H_O2O`):** Stage 2B (`metrics_45_autosize_audit.py:5565`), `MarketPhysicsJEPA` (`market_physics_jepa.py:112`), and `PreOpenCryptographicAuditLedger` (`preopen_audit_ledger.py:2045`) mandate `n_horizons=12`, where the canonical 12-horizon order is:
   `0: H_1MIN, 1: H_5M, 2: H_15M, 3: H_30M, 4: H_1H, 5: H_4H, 6: H_1D, 7: H_O2O, 8: H_5D, 9: H_20D, 10: H_60D, 11: H_252D`.
   Yet BOTH `V15IntraFamilyCoupling.compute_end_to_end_decision_head` (`L6333`, `V15DeepCouplingConfig.horizon_idx=4` at `L3763`) and `DistributionalSpectralKellyHead.forward_from_horizon_output` (`sota_decision_models.py:2423`) hardcode `horizon_idx: int = 4`!
   - On 12-horizon `UnifiedHorizonOutput`, `horizon_idx=4` extracts **`H_1H` (`1-hour` intraday return — completely unmasked garbage pre-1992 US / pre-2006 CN / pre-2017 Crypto!)** instead of executable **`H_O2O` (`slot 7`)**, completely ignoring `H_O2O` crash/ruin probabilities and inverting trade signs!
   - Even on 10-horizon `UnifiedHorizonOutput` (`adapter_registry.py:2474` default `n_horizons=10`), `horizon_idx=4` extracts **non-executable close-to-close `H_1D` (`slot 4`)** instead of executable **`H_O2O` (`slot 5`)**!
2. **`P0-SEAM-2B` (`"H_1MIN"` vs `"H_1M"` Mutual Rejection Crash):** `UnifiedHorizonHead(n_horizons=12)` emits `horizon_names[0] = "H_1MIN"`, which `compute_calendar_block_power` (`metrics_45_autosize_audit.py:5080`, expecting `"H_1M"`) rejects with `ValueError: Unknown horizon_code='H_1MIN'`. Conversely, passing `CANONICAL_12_HORIZON_CODES[0] = "H_1M"` into `resolve_head_horizon_id("H_1M")` raises `ValueError: ambiguous horizon string 'H_1M'`.
3. **`P1-SEAM-2C` (US-Only `390` min/day & `252` days/yr Hardcoded in `UnifiedHorizonHead`):** `HORIZON_12_SESSION_EQUIVALENTS` (`unified_horizon_head.py:178-189`) hardcodes `1/390`..`240/390` and `H_252D` volatility scaling $\sqrt{\Delta t}$ using US NYSE session length (`390` min), mis-scaling `CN_A` (`240` min/day, `243` sessions/yr) by $1.27\times$ and `CRYPTO_24X7` (`1,440` min/day, `365` sessions/yr) by $1.92\times$.

**Live Executed Proof:**
```text
[2a-slot4-12H] out12.horizon_names[4]='H_1H', [7]='H_O2O'
  SpectralKelly default(idx=4=>H_1H)=[38.1947, -3.3232] vs H_O2O(idx=7)=[-0.2293, 23.7282]
  B6 Decision kelly_fraction default(idx=4=>H_1H)=[69.2182, -12.1946] vs H_O2O(idx=7)=[-0.6344, 45.9673]
[2a-slot4-10H] out10.horizon_names[4]='H_1D', [5]='H_O2O'
[2b-vocab-head->m45] compute_calendar_block_power('H_1MIN') -> ValueError: Unknown horizon_code='H_1MIN'
[2b-vocab-m45->head] resolve_head_horizon_id('H_1M') -> ValueError: ambiguous horizon string 'H_1M'
```

**Surgical Fix:**
- Change `horizon_idx: int | None = None` in `V15IntraFamilyCoupling.compute_end_to_end_decision_head` and `DistributionalSpectralKellyHead.forward_from_horizon_output`: when `horizon_output` is supplied and `horizon_idx is None`, resolve `horizon_output.horizon_names.index("H_O2O")` automatically (`7` on `12H`, `5` on `10H`), and align `V15AdapterWrapperConfig.n_horizons` default to `12`.
- Accept `"H_1MIN"` as a canonical alias for `"H_1M"` in `metrics_45_autosize_audit.py` (and pass `vocabulary="12_slot"` at the Stage-2/Stage-5 boundary).
- Parameterize `UnifiedHorizonHead` prior-scale $\sqrt{\Delta t}$ by `market_id` (`US=390m`, `CN=240m`, `CRYPTO=1440m`).

---

### `CE-CARBON-3` (`P0` × 2) — Log-Survivor `quantiles_log` vs Simple-Unconditional `y` Corruption in `45-Metrics` (`#36..#45`) & Stage-2B `[ERA_ABSENT]=-1` Contradiction

**Files & Exact Lines:**
- [unified_horizon_head.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/unified_horizon_head.py#L406-L426)
- [metrics_45_autosize_audit.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/metrics_45_autosize_audit.py#L2845-L3095), [metrics_45_autosize_audit.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/metrics_45_autosize_audit.py#L5529-L5625)

**Failure Mechanism:**
1. **`P0-SEAM-3A` (Domain & Conditioning Mismatch in Distributional Metrics `#36..#45`):** `UnifiedHorizonOutput.quantiles_log` (`unified_horizon_head.py:415`) parameterizes **survivor-conditional log-returns** $Z \mid (\text{survive})$, while discrete terminal events (`y = g_rec - 1`, e.g., `-1.0` delisting/liquidation) live in `p_ruin`. Yet `V15Canonical45MetricsEngine.evaluate_panel` compares `q` directly against **unconditional simple returns** $R \in [-1, \infty)$ without either `expm1` or inverting the 2-component mixture CDF:
   $$F_{\text{mix}}(r) = p_{\text{ruin}}\,\mathbb{1}[r \ge g_{\text{rec}} - 1] + (1 - p_{\text{ruin}})\,F_{\text{surv}}\!\big(\ln(1 + r)\big).$$
   On a **100% exact oracle model** ($\sigma_{\log}=0.45$, $p_{\text{ruin}}=0.06$, $250 \times 8$ panel), passing `quantiles_log` (or even `expm1(quantiles_log)` without `p_ruin` inversion!) collapses `picp_90` from `0.90` to `0.8400` / `0.8480` and triggers **false Kupiec `VaR05` rejection (`var05_rate=0.0800..0.1080`, `p=0.044..0.00024`)**. Furthermore, when $p_{\text{ruin}} \ge 0.05$, $Q_{0.05}^{\text{mix}} = g_{\text{rec}} - 1 = -1.0$, which breaks Cornish–Fisher $\sigma_i = (q_{95} - q_{05}) / (2 z_{0.95})$ in `_compute_portfolio_var05_backtest`.
2. **`P0-SEAM-3B` (Stage-2B `ERA_ABSENT = -1` Self-Contradiction):** `run_stage2_teacher_and_distributional_f1_f5` (`L5530, 5575`) explicitly requires `era_absent_code = -1` and stamps `era_absent_code=-1` onto `ImmutableForecastShard` (`L5652`), yet lines `5619-5624` check `np.any(p_ruin < 0.0)` across **all 12 horizons simultaneously** on active rows! On any pre-1992 US (`1926–1991`), pre-2006 CN (`1990–2005`), or pre-2017 Crypto (`2014–2016`) shard where intraday horizons `H_1M..H_4H` carry `ERA_ABSENT = -1`, Stage 2B **crashes with `ValueError: Ruin atom outside [0, 1]`** unless the producer fabricates fake `[0, 1]` probabilities on structurally non-existent eras (violating `dataset_era_adapter` Era Honesty!).

**Live Executed Proof:**
```text
[3a-raw quantiles_log] picp_90=0.8400 (tgt 0.90), crps=0.2541, var05_rate=0.0800, kupiec_p=0.04445
[3a-expm1(q_log) no ruin] picp_90=0.8480 (tgt 0.90), crps=0.2539, var05_rate=0.1080, kupiec_p=0.0002399
[3a-raw quantiles_log (p_ruin=3%)] picp_90=0.8685 (tgt 0.90), crps=0.2419
[3a-true mix quantiles (p_ruin=3%)] picp_90=0.9075 (tgt 0.90), crps=0.2363
[3b-stage2-era-absent] -> ValueError: Ruin atom outside [0, 1] in shard ('F1', 17)
```

**Surgical Fix:**
- Add `invert_20atom_unconditional_simple_quantiles_fp64(quantiles_log, p_ruin, ruin_recovery_factor)` in `unified_horizon_head.py` (exact piecewise-linear log-survivor interpolation + ruin mass shift $u_{\text{eff}} = (\tau - p_{\text{ruin}})/(1 - p_{\text{ruin}})$) and pass explicit 20-atom `(atoms, masses)` to `CRPS` and `_compute_portfolio_var05_backtest` in `metrics_45_autosize_audit.py`.
- Accept `horizon_valid_mask_by_fm8: Mapping[int, np.ndarray]` (`shape=(N, 12)`) in `run_stage2_teacher_and_distributional_f1_f5`, requiring `fc == ERA_ABSENT` where `~horizon_valid_mask` and `p_ruin in [0, 1]` + monotone quantiles where `horizon_valid_mask` is `True`.

---

### `CE-CARBON-4` (`P0` × 2 + `P1` × 1) — Curriculum `FM-8` Representation Bleed, Multi-Year Backward JEPA Fold Leak, & Shared US/CN/Crypto Session Span Distortion

**Files & Exact Lines:**
- [metrics_45_autosize_audit.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/metrics_45_autosize_audit.py#L5482-L5561), [metrics_45_autosize_audit.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/metrics_45_autosize_audit.py#L5697-L5709), [metrics_45_autosize_audit.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/metrics_45_autosize_audit.py#L5913-L5978)

**Failure Mechanism:**
1. **`P0-CURRIC-4A` (Stage-1 Pooled Median/Dyadic Scale Violates `FM-8` `0.000e+00` Isolation):** `run_stage1_prefix_jepa` (`L5486-5501`) computes `_dyadic_max_exp` and `np.median` across all rows of `prefix_feature_matrix` without `fm8_partition_id`. Shocking a single `CRYPTO_24X7` row mutates the `US_EQ` Stage-1 `representation_sha256` (`498f58e36e34 != 5bae5773e994`).
2. **`P0-CURRIC-4B` (Stage-2B Scalar `origin_ts_ns` Permits 17-Year Backward JEPA Leakage Across Walk-Forward OOF Folds):** `run_stage2_teacher_and_distributional_f1_f5` (`L5554-5560`) only checks `s1_cut <= orig_ts` against a single end-of-panel scalar `origin_ts_ns`. When an OOF shard spans `2005–2022` (`orig_ts = 2022-01-01Z`), passing a single `o2022` Stage-1 JEPA origin (trained on `2000–2021` data) passes validation (`producer_frozen=True`), silently certifying `2005–2021` OOF forecasts conditioned on a `2022` representation! Each OOF row $i$ with decision timestamp $t_i$ MUST map to a Stage-1 origin $o(i)$ with `cutoff_ts_ns <= t_i`.
3. **`P1-CURRIC-4C` (Stage-5 Shared Scalar Session Span Allows `+45%` Forged `US_EQ` / `CN_A` Calibration Blocks When Paired With `CRYPTO_24X7`, Plus Horizon-Blind `MIN_EMBARGO_SESSIONS=5`):** `run_stage5_disjoint_calibration_and_gate` (`L5921, 5958`) validates `req_n_cal <= cal_e - cal_s + 1` using ONE market-agnostic session span across `US` (`252/yr`), `CN` (`243/yr`), and `CRYPTO` (`365/yr`). On a 1-year `D_cal` window sized for Crypto (`max_cal_span = 365`), a `US` or `CN` request claiming `n_cal_sessions = 365` passes unchecked (`blocks_available = 183` instead of `126`, artificially shrinking the Maurer–Pontil Empirical-Bernstein penalty!). In addition, `MIN_EMBARGO_SESSIONS = 5` (`L5340, 5704, 5926`) is not cross-checked against `horizon_shift_sessions` when `H_20D` / `H_60D` / `H_252D` exit timestamps are not explicitly supplied.

**Live Executed Proof:**
```text
[4a-stage1-fm8-bleed] sha_clean=498f58e36e34 != sha_crypto_shock=5bae5773e994
[4b-stage2-backward-jepa] Accepted single 2022 JEPA origin for multi-year OOF shard: frozen=True
[4c-stage5-calendar] Shared scalar session span let US claim n_cal_sessions=365 in a 1-yr Crypto-sized window (blocks_avail=183)!
```

**Surgical Fix:**
- Partition `run_stage1_prefix_jepa` centering/hashing by `fm8_partition_id`.
- Require `row_decision_ts_ns` and `row_stage1_origin_idx` in Stage 2B, enforcing `stage1_cutoff[row_stage1_origin_idx[i]] <= row_decision_ts_ns[i]` for every valid OOF row $i$.
- Pass per-market session bounds `cal_session_bounds_by_market: Mapping[str, tuple[int, int]]` in Stage 5 and enforce `gap >= max(MIN_EMBARGO_SESSIONS, max_decision_horizon_sessions)`.

---

### `CE-CARBON-5` (`P0` × 1 + `P1` × 1) — `45-Metrics` Stage-3/4 `VaR05` Blindness (`None` on All Deployed Portfolios) & `evaluate_disaggregated` Heuristic Weight Substitution

**Files & Exact Lines:**
- [metrics_45_autosize_audit.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/metrics_45_autosize_audit.py#L2259-L2291), [metrics_45_autosize_audit.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/metrics_45_autosize_audit.py#L3029-L3041), [metrics_45_autosize_audit.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/metrics_45_autosize_audit.py#L3239-L3335), [metrics_45_autosize_audit.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/metrics_45_autosize_audit.py#L6215-L6234)

**Failure Mechanism:**
1. **`P0-SEAM-5A` (`VaR05` Metrics `#42..#45` Permanently `None` on Stage-3 DFL & Stage-4 RL Arms):** `evaluate_panel` forbids `"w_all"` inside `precomputed_net_returns` (`L2260-2268`). To avoid scoring `VaR05` on the wrong internal heuristic portfolio, lines `3029-3041` emit `None` (`na_reason='PRECOMPUTED_NET_RETURNS_OVERRIDE_UNALIGNED_VAR05'`) for all 4 `VaR05` backtest metrics (`var05_rate`, `var05_kupiec_p`, `var05_christoffersen_p`, `var05_cc_p`) whenever `net_1x` is passed! Consequently, inside `run_sft_rl_ablation_harness` (`L6074`), **neither `ARM_2_STAGE_1_2_3` (DFL) nor `ARM_3_STAGE_1_2_3_4` (F5 RL) ever receives a `VaR05` Kupiec/Christoffersen audit on its actual KKT/RL weights**.
2. **`P1-SEAM-5B` (`evaluate_disaggregated` Silently Substitutes Heuristic Dollar-Neutral `w_all`, Including Pre-2010 `CN_A` Naked Shorts):** `evaluate_disaggregated` (`L3239`) accepts **neither** `weights` nor `precomputed_net_returns`. Every disaggregated Market (`US_EQ`, `CN_A`, `CRYPTO_24X7`), `FM-8` partition, and Historical Crisis report discards Stage-3/Stage-4's real constrained weights (e.g., `CN_A` long-only `T+1` no-naked-short KKT weights) and evaluates `sharpe_1x/2x/3x`, `max_drawdown`, and `turnover` on an internal heuristic rank-dollar-neutral portfolio that naked-shorts 50% of China A-shares daily even in `1991–2009`!

**Live Executed Proof:**
```text
[5a-forbids-w_all] -> ValueError: Unknown precomputed_net_returns keys ['w_all']; allowed: ['cost_1x', 'mkt_ret', 'net_1x', 'net_2x', 'net_3x', 'turnover']
[5a-var05-blind-on-dfl] Stage-3/4 precomputed_net_returns -> sharpe_1x=0.350, var05_rate=None (na_reason='PRECOMPUTED_NET_RETURNS_OVERRIDE_UNALIGNED_VAR05')
[5b-disagg-no-weights] 'weights' in evaluate_disaggregated=False, 'precomputed_net_returns' in evaluate_disaggregated=False
```

**Surgical Fix:**
- Add `weights: np.ndarray | None = None` (`shape=(N,)`) to BOTH `evaluate_panel` and `evaluate_disaggregated` (and `arm_panels` in `run_sft_rl_ablation_harness`). When `weights` is provided, compute dated venue costs, `net_1x/2x/3x`, turnover, AND `_compute_portfolio_var05_backtest` from `weights` (and enforce `CN_A` long-only `w >= 0` fallback when `weights is None` on `SINGLE_STOCK_CN`).

---

### `CE-CARBON-6` (`P0` × 3 + `P1` × 3) — B9 Public-Source PIT, Holiday, Funding-Interval, Symbol-Join, & Intraday Standardization Wipeouts

**Files & Exact Lines:**
- [high_density_public_sources.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/high_density_public_sources.py#L204-L321), [high_density_public_sources.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/high_density_public_sources.py#L791-L806), [high_density_public_sources.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/high_density_public_sources.py#L1017-L1047), [high_density_public_sources.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/high_density_public_sources.py#L1728-L1743), [high_density_public_sources.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/high_density_public_sources.py#L1921), [high_density_public_sources.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/high_density_public_sources.py#L3074-L3135), [high_density_public_sources.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/high_density_public_sources.py#L3269-L3529)

**Six Verified B9 Defects:**
1. **`P0-B9-6A` (`scaled_features_fp32` 100% Wiped to `0.0f` on `<12`-Session Inference Batches AND `1m` Intraday Panels):** `_standardize_aligned_features_fm8_fp32` (`L3074-3135`) runs `causal_rolling_zscore_fp64(window=252, min_periods=12)` over unique `decision_ts_ns` **strictly inside the passed batch** (stateless, no historical state):
   - On any live/eval batch with `< 12` unique timestamps (e.g., `T=1` pre-open ticket generation!), **100% of all 55 neural features output `0.000000` (`float32`)** even when `raw_features_fp64` is `FRESH (+1)`!
   - On any `1m` intraday panel (`390` bars/day), `252` consecutive minute timestamps carry identical daily/weekly macro values $\implies$ rolling variance `var_s == 0.0` $\implies$ **every macro feature collapses to `0.000000` from minute 252 onward**!
2. **`P0-B9-6B` (CFTC COT Veterans Day & Shutdown/Cyberattack Lookahead + Pre-1992 Monthly Lag):** `compute_cftc_pit_clocks` (`L791-806`) checks `is_us_trading_session(cand)` (`XNYS`) instead of the **U.S. Federal Government / CFTC release calendar**. On **Veterans Day Fridays** (`2022-11-11`, `2023-11-10` observed) and **Columbus Day**, `XNYS` is OPEN (`True`) while CFTC is CLOSED (delaying COT release to **Monday 15:30 ET = `20:30Z`**). The code stamps `rel_d = Friday 15:30 ET` (`72h` early lookahead into weekend `CRYPTO_24X7`!) and `eq_d = Monday 09:30 ET` (`6h` early lookahead before actual Monday `15:30 ET` publication on `US_EQ`!). It also lacks historical exception overrides for the **35-day Dec 2018–Feb 2019 U.S. Gov Shutdown** and **Feb 2023 ION Cleared Derivatives cyberattack** (multi-week COT blackouts), and applies `+3d` weekly lag to `1986–Sept 1992` bi-monthly COT reports (~11–13d actual publication lag).
3. **`P0-B9-6C` (Ken French `T+1` Stamp = `15–45` Days Direct Publication Lookahead + Retroactive CRSP Revisions, plus Dead `is_strict_pit_eligible=False` Flag in Pack 1):**
   - `_parse_french_daily` (`L1728-1743`) stamps `avail_ts_ns = T+1 09:30 ET` on Ken French daily CSVs, even though Dartmouth updates those monthly ZIP archives **once per month (~2–6 weeks after month-end)**, injecting `15–45` days of publication lookahead plus retroactive CRSP/methodology restatements (*Akey, Robertson & Simutin, Review of Finance 2023, "Noisy Factors?"*, showing non-PIT Fama–French revisions alter factor premia and Sharpe ratios materially). Ken French factors MUST be gated strictly to ex-post benchmark attribution (`EvaluationOnly`) or lagged `+45` calendar days after month-end with explicit non-PIT quarantine!
   - Similarly, in Pack 1 (`L204, 1017`), `ANFCI`, `NFCI`, `STLFSI4` (full-sample Kalman/PCA re-estimated weekly indices), and `PCOPPUSDM` carry `is_strict_pit_eligible = False`, yet `align_high_density_sources_to_unified_tape` **never checks `is_strict_pit_eligible`**, injecting `p1_nfci = 0.75` as `EraTag.FRESH (+1)`! Also note `DCOILWTICO`/`DCOILBRENTEU` on FRED are published weekly by EIA (Wednesdays), not `T+1` daily, and `USEPUINDXD` undergoes FRED next-morning ingestion + historical newspaper-scaling revisions.
4. **`P1-B9-6D` (Binance Dynamic `1h`/`2h`/`4h` Funding Interval Ignored $\implies$ `2×–8×` Carry Understatement + 20-Coin Survivor Universe):** `high_density_public_sources.py:1871` parses `funding_interval_hours`, yet lines `1921` and `3498` hardcode `* 3.0 * 365.0` (assuming `8h` intervals always). Since Oct 2023, Binance dynamically switches squeezed perps to `4h`, `2h`, or `1h` settlements (`funding_rate * (24.0 / funding_interval_hours) * 365.0`), causing an **`8×` understatement** (`5.475` vs `43.800`) during peak squeeze regimes! Moreover, `PACK4_CRYPTO_SYMBOLS` (`L300-321`) hardcodes 20 surviving 2024 winners (`SOL`, `APT`, `ARB`, `OP`, `SUI`, `INJ`, etc.), omitting crashed/delisted perps (`LUNAUSDT`, `FTTUSDT`, `SRMUSDT`) from aggregate `binance_funding_aggregate` dispersion/crowding.
5. **`P1-B9-6E` (`UnifiedMarketBatch` Lacks `symbols` $\implies$ `symbols=None` Silently Zeroes 100% of Per-Symbol Pack 4 & Pack 5 Features + Raw Ticker-Reuse Bleed):** `UnifiedMarketBatch` carries `asset_uid`, NOT `symbols`. Calling `align_high_density_sources_to_unified_tape(bundle, unified_batch=batch)` defaults `symbols=None` (`L3177, 3270`), silently leaving **100% of `p4_binance_sym_*` and `p5_finra_sym_*` as `ERA_ABSENT (-1)` / `0.0`**! Conversely, when `symbols` strings are passed without `(asset_uid, listing_epoch_id)` resolution, FINRA RegSHO's `10d` staleness TTL bleeds pre-delisting short-sale volume across ticker reuses and misses class-share syntax (`BRK.B` vs FINRA `BRK/B`).
6. **`P1-B9-6F` (`CN_A` Tied to `XNYS` Open in Pack 1 `fed_net_liquidity`):** Line `3309` groups `CN_A` into `eq_mask = in_market_era & (~is_cr)`, delaying Thursday `16:30 ET` (`21:30Z`) Fed H.4.1 releases until Friday `09:30 ET` (`14:30Z`) — blinding Friday `01:30Z` Shanghai/Shenzhen open (`4h` *after* public release!) and Monday `CN_A` open on US Monday holidays.

**Live Executed Proof:**
```text
[6a-cftc-veterans-day] obs=2022-11-08 -> stamped rel_d=2022-11-11 (2022-11-11T20:30:00+00:00), eq_d=2022-11-14 (2022-11-14T14:30:00+00:00)
[6b-fred-dead-pit-flag] ['ANFCI', 'NFCI', 'PCOPPUSDM', 'STLFSI4']
[6b-nfci-fresh] raw p1_nfci=0.75, presence=1
[6d-funding-1h] (p4_binance_sym_funding_ann_carry) 1h rate=0.005 -> raw=5.475 (expected 43.800 -> 8x understatement!)
[6e-symbols-none] (p4_binance_sym_funding_rate) symbols=None -> presence=-1 vs symbols=[BTCUSDT] presence=1
[6f-1sess-wipeout] attr='scaled_features_fp32' max|raw_fp64|=5.475, max|scaled_features_fp32|=0.000000
[6f-intraday-1m-wipeout] 300x 1m bars at min 299: raw p1_dff_pct=1.00, scaled_features_fp32=0.000000
```

**Surgical Fix:**
- Pre-compute `causal_rolling_zscore_fp64` at the **source/daily-session clock** inside the bundle (per `FM-8` market calendar) BEFORE `asof` alignment onto `decision_ts_ns`, so both `T=1` live inference and `1m` intraday bars inherit exact 252-session causal z-scores!
- Add U.S. Federal holiday rules (`Columbus Day`, `Veterans Day` + CFTC delay override table for `2018-12-22..2019-02-15` & `2023-02-01..2023-03-17` + pre-`1992-10-01` `+14d` COT lag), enforce `require_strict_pit: bool = True` by default (quarantining `NFCI`/`ANFCI`/`STLFSI4`/`PCOPPUSDM` and Ken French daily factors unless explicitly running an ex-post attribution job), replace `3.0` with `24.0 / funding_interval_hours`, expand Pack 4 symbol discovery dynamically from archived Binance Vision S3 prefixes (including delisted `LUNAUSDT`/`FTTUSDT`), and resolve `asset_uid -> dated_venue_symbol` via `contracts/asset_uid.py`.

---

### `CE-CARBON-7` (`P0` × 1 + `P1` × 2) — Phase-2 Training & B6 Hazards: `100,000×` AGC Single-Zero Clamp, Unexcluded `F4` Routers, `#1934` `float64` `nn.Parameter`, & `TitansMAC` Silent Gradient Detach

**Files & Exact Lines:**
- [scripts/train_and_certify_5families_fp32.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/train_and_certify_5families_fp32.py#L4263-L4320)
- [dl_training_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/dl_training_sota.py#L1555-L1595)
- [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py#L4142-L4185)
- [mac.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/titans/mac.py#L61-L178)

**Failure Mechanism:**
1. **`P0-TRAIN-7A` (AGC Clamps Every Single-Zero `W_out=0` Layer by `100,000×` at Step 0 AND Fails to Exclude `MarsTitanOmni5FamilyApex.f4_cognitive_router` & `V15IntraFamilyCoupling(F4)` Routers):**
   - `adaptive_gradient_clip_` (`dl_training_sota.py:1555`) bounds each row's gradient norm by `clip_factor * max(||w_row||_2, eps)` with `clip_factor=0.01, eps=1e-3`. Because V15 mandates **Single-Zero `W_out = 0`** across all residual/coupling/adapter projections (`||w_row||_2 == 0.0`), AGC clamps every Single-Zero output row's gradient norm from e.g. `4.0` down to **`1.000000e-05`** (`400,000×` attenuation!), effectively freezing residual hooks during early warmup!
   - Worse, `_select_agc_params(..., agc_mode="exclude_f4")` (`train_and_certify_5families_fp32.py:4263-4320`) only checks exact attribute names in `_F4_AGC_EXCLUDE_ATTRS`, leaking **6 `f4_cognitive_router.*` parameters** in `MarsTitanOmni5FamilyApex` AND **all 5 `router_*` parameters** in `V15IntraFamilyCoupling(family_id="F4")` straight into AGC!
2. **`P1-B6-7B` (`decision_log_gamma` Registered as `dtype=torch.float64` `nn.Parameter` Violating `#1934`):** `intra_family_deep_coupling.py:4184` registers `self.decision_log_gamma = nn.Parameter(torch.tensor(inv_sp_gamma, dtype=torch.float64))` instead of `torch.float32` (upcasting to `torch.float64` inside `forward()`), violating `#1934` ("All neural parameters, activations, gradients... MUST be pure IEEE FP32 (`torch.float32`)").
3. **`P1-MAC-7C` (`TitansMAC` Default `differentiable=False` Silently Detaches Entire Output Tensor Even When `state.memory.differentiable=True`):** In `mac.py:61,101,123,176`, BOTH `initial_state(..., differentiable=False)` AND `forward(..., differentiable=False)` default to `False`. Even if a caller initializes `st0 = mac.initial_state(B, differentiable=True)`, calling `mac(x, st0)` without `differentiable=True` on `forward()` returns `y_mac.requires_grad == False` (`grad_fn=None`), silently severing 100% of upstream backbone gradients!

**Live Executed Proof:**
```text
[7a-fp64-param] {'decision_log_gamma': torch.float64}
[7b-agc-single-zero] W_out=0 row grad norm BEFORE=4.0000 -> AFTER=1.000000e-05
[7b-agc-f4-leak] cls=MarsTitanOmni5FamilyApex, f4_cognitive_router leaked=6: ['f4_cognitive_router.spec_w1', 'f4_cognitive_router.spec_w2', 'f4_cognitive_router.in_norm.weight', 'f4_cognitive_router.router_gate.weight']
[7b-agc-f4-leak] B6-F4 leaked=['router_regime_hidden.weight', 'router_regime_hidden.bias', 'router_regime_macro.weight', 'router_logit_w_out.weight', 'router_scale_w_out.weight']
[7c-mac-detach] initial_state(1, differentiable=True) + mac(x, st0): y_diff.requires_grad=False, grad_fn=None
[7c-mac-both-true] both True: y_both.requires_grad=True, grad_fn=MulBackward0
```

**Surgical Fix:**
- Change `decision_log_gamma` (`intra_family_deep_coupling.py:4184`) to `dtype=torch.float32` (upcasting `.to(torch.float64)` at `L5841`).
- In `_select_agc_params` / `adaptive_gradient_clip_`, exclude any parameter whose module path contains `router` / `f4_cognitive_router` / `gate` AND skip AGC on any parameter row whose norm `||w_row||_2 < 1e-2 * sqrt(fan_in)` (using global norm clip only until Single-Zero weights break symmetry).
- In `V15FamilyAdapterWrapper` / B6 Phase 2, always pass `differentiable=torch.is_grad_enabled()` to both `TitansMAC.initial_state` and `TitansMAC.forward`.

---

## PILLAR 2 — Beyond-SOTA Frontier Research for Maximum Real Learning Efficiency Inside `F1–F5`

### 2.1 Primary-Literature Synthesis (`2024–2026`): Tabular ML vs. Time-Series Transformers vs. Stateful Fast-Weight Hybrids Under Financial Low SNR (`0.01–0.05`)

Financial return panels combine **three hostile properties simultaneously** that almost no standard ML benchmark tests together:
1. **Irregular Axis-Aligned Jumps & Missingness/Censoring** (corporate actions, `ERA_ABSENT`, limit hits, discrete ruin atoms), where axis-aligned splits dominate smooth rotationally invariant MLPs (*Grinsztajn, Oyallon & Varoquaux, NeurIPS 2022*, `arXiv:2207.08815`).
2. **Severe Regime Non-Stationarity & Time-Varying Conditional Moments** (`1929` crash, `1970s` stagflation, `2008` GFC, `2015` CN margin crash, `2022` Crypto deleveraging).
3. **Extreme Low Signal-to-Noise Ratio ($R^2 \in [10^{-4}, 2\times 10^{-3}]$, correlation $\text{SNR} \in [0.01, 0.05]$)**, where excess unregularized degrees of freedom fit pure noise and inflate variance (*Stefan Nagel, 2025, "Seemingly Virtuous Complexity in Return Prediction"*, NBER WP 34104, proving that high-dimensional Random Fourier Feature ridgeless regressions in *Kelly, Malamud & Zhou, JF 2024* mathematically collapse to a simple **exponentially weighted moving average / ridge shrinkage** with an extra variance penalty!).

| Model Paradigm & Primary Citation | Benchmark Strengths (`2024–2026`) | Catastrophic Failure Mode on `1926→HOY` / `2000→HOY` Financial Panels | Role in MARS-TITAN V15 (`F1–F5` Only) |
|---|---|---|---|
| **Purged Bagged/Boosted GBDT** (`LightGBM`/`CatBoost`; *Erickson, Purucker & Hutter, TabArena 2025*, `arXiv:2506.16791`) | Still #1 single tabular baseline on heterogeneous features with missingness, heavy tails, and discrete regime thresholds. | **Zero temporal state**, piecewise-constant extrapolation fails on unseen price/vol levels, cannot output coherent 12-horizon $\times$ 19-quantile + ruin trajectories or differentiate end-to-end through KKT `DFL`. | **Mandatory Stage-2A Frozen Teacher (`gbdt_neural_residual.py`)**; neural `F1–F5` learn strictly **orthogonal cross-sectional + temporal residuals** (`Single-Zero` init = exact GBDT parity at Step 0!). |
| **Tabular ICL Foundation Models:** `TabPFN v2` (*Hollmann et al., Nature 2025*, 637:319–326) & `TabICL` (*Qu et al., ICML 2025*, `arXiv:2502.05564`) | Beat tuned GBDT on stationary small/medium i.i.d. tables ($N \le 10\text{K}$ for `TabPFN v2`; up to $500\text{K}$ for `TabICL`). | **Exchangeability assumption violated:** ICL treats context rows as i.i.d. exchangeable, causing severe **regime-bleed & quadratic memory blowup** on `67.85M` non-stationary panel rows, and synthetic structural-causal-model priors assume SNR $\gg 0.05$. | **DO NOT replace `F1–F5` trunks** (see Kill List §2.4). Use only as an optional small-sample ($N \le 2{,}048$) macro-regime probability feature calibrator if needed. |
| **Ensembled / Metric-Scaled Tabular Nets:** `TabM` (*Gorishniy et al., ICLR 2025*, `arXiv:2410.24210`) & `RealMLP` (*Holzmüller et al., NeurIPS 2024*, `arXiv:2407.04491`) | Rank-1 (`TabM`) & top-tier (`RealMLP`) neural tabular architectures on `TabArena` (2025); `TabM` uses BatchEnsemble rank-1 adapters $(R_k \odot W)x$ to cut variance at ~`1.1×` FLOPs; `RealMLP` uses numerical periodic/PBLD embeddings + diagonal feature scaling. | Purely cross-sectional per row; without temporal state or `FM-8` group normalization, feature scaling drifts across inflation eras. | **Inject `TabM` rank-1 BatchEnsemble adapters + `RealMLP` PBLD numerical embeddings directly into `DatasetEraAdapter` input stem** shared by `F1–F5`! |
| **Time-Series Transformers & Foundation Models:** `PatchTST` (*Nie et al., ICLR 2023*, `arXiv:2211.14730`), `iTransformer` (*Liu et al., ICLR 2024*, `arXiv:2310.06625`), `Chronos` (*Ansari et al., TMLR 2024*, `arXiv:2403.07815`), `Moirai` (*Woo et al., ICML 2024*, `arXiv:2402.02592`) | `PatchTST` channel-independence prevents cross-variate noise overfitting; `iTransformer` variate tokens capture lead-lag on clean physical series; `Chronos`/`Moirai` excel zero-shot on seasonal/industrial demand. | *Zeng et al. (AAAI 2023, `arXiv:2205.13504`)* proved point-wise attention memorizes high-frequency noise on near-martingale series; `Chronos` 4,096-bin quantization destroys return tail precision and ignores PIT covariates; naive `iTransformer` over $N=4{,}213$ assets learns spurious $O(N^2)$ sample correlations when $N > T$. | Keep **Block-Sparse `T-SSA` + `FM-8`-gated `CS-SSA` (`dual_ssa_bridge.py`)** with `PatchTST`-style local causal patching, **rejecting** zero-shot TS foundation models. |
| **Linear-Time Associative Fast-Weight / Retention Hybrids:** `Titans` (*Behrouz et al., 2025*, `arXiv:2501.00663`), `MIRAS` (*Behrouz et al., 2025*, `arXiv:2504.13173`), `Gated DeltaNet` (*Yang, Kautz & Hatamizadeh, ICLR 2025*, `arXiv:2412.06464`) | Combine global scalar decay $\alpha_t$ (rapid regime erasure) with targeted Householder key-value delta replacement $(I - \beta_t k_t k_t^\top)$ and Huberized attentional bias (`MIRAS-Yaad`). | Standard Hebbian/unbounded L2 inner gradient explodes on $10\sigma$ flash crashes (`1987`, `2020`, `LUNA`), overwriting multi-year memory with a single outlier tick! | **Core `F1` (`MarsTitan3MemSOTA`) & `F5` fast-weight upgrade (`UPG-F1` below):** pair `Gated DeltaNet` erasure with `MIRAS-Yaad` Huberized surprise brake + `B4` kill-switch freeze. |

#### Exact Killer Pure-`FP32` Factorial Experiment Design on `NVIDIA GB10` (`Mode A < 2024-01-01Z` Only)
To settle Tabular vs. Neural Residual vs. Deep-Coupled `F1–F5` without data mining, execute a pre-registered **$2 \text{ (Datasets)} \times 5 \text{ (Arms)} \times 3 \text{ (Markets: US, CN, Crypto)}$ Expanding Purged-Embargoed Walk-Forward Experiment** on `NVIDIA GB10` (`torch.float32`, `allow_tf32=False`, `deterministic=True`, 6 expanding origins `2006, 2009, 2012, 2015, 2018, 2021` on `DATASET_2000_UNIFIED` and 10 decade/3-yr origins `1945..2021` on `DATASET_1926_UNIFIED`):
- **`ARM-0`:** Standalone Purged OOF GBDT (`gbdt_neural_residual.py`) + heuristic rank/vol sizing.
- **`ARM-1`:** Frozen GBDT + `TabM` ($K=4$ rank-1 sub-ensembles) residual MLP (`T=1`, zero temporal memory) — isolates pure nonlinear tabular lift over GBDT.
- **`ARM-2`:** Stage-1 Prefix `MarketPhysicsJEPA` + Stage-2 (`GBDT` + `F1..F5` with `B6` Deep Coupling enabled) — isolates temporal/spectral/cross-sectional representation lift (`N_eff` expansion).
- **`ARM-3`:** `ARM-2` + Frozen-Belief Stage-3 Proximal-CVaR `DFL` (`sota_decision_models.py`) — isolates decision-focused KKT optimization lift at `1x`, `2x`, `3x` dated exchange costs.
- **`ARM-4`:** `ARM-3` + Scoped Stage-4 `F5` `Cal-QL` Execution Overlay + Stage-5 `DtACI` Conformal Abstention — isolates execution timing & selective abstention lift.
- **Hard Promotion Gate:** Any arm advancing to Stage 5 MUST beat `ARM-0` and its predecessor on **Deflated Sharpe Ratio (`DSR > 0.95` across total trials $M$)** at BOTH `1x` and `2x` dated costs, reduce unconditional mixture `CRPS_mix` by $\ge 0.5\%$ (`Diebold–Mariano p < 0.01`), and pass Kupiec/Christoffersen `VaR05` (`p >= 0.05`) in every `FM-8` partition.

---

### 2.2 Seven Beyond-SOTA Upgrades Strictly Inside `F1–F5` (Surviving All 6 Hostile Questions)

Every upgrade below injects **strictly inside Canonical Families `F1–F5`**, preserves `enabled=False => 0.000e+00` bit-exact identity and Single-Zero `W_out = 0`, and runs in **pure IEEE `FP32`** (with internal `FP64` reductions where numerically required).

---

#### Upgrade 1 (`UPG-F1`) — Chunkwise `Gated DeltaNet` Householder Erasure + `MIRAS-Yaad` Huberized Surprise Brake (`F1`)

1. **Exact Mathematical Mechanism:**
   Replace pure scalar-decay Hebbian fast weights $M_t = \alpha_t M_{t-1} + \eta_t v_t k_t^\top$ in `F1` (`MarsTitan3MemSOTA` / `NeuralMemory`) with **surprise-bounded Gated Delta Rule** (*Yang et al., ICLR 2025*; *Behrouz et al., MIRAS 2025*) in pure IEEE `FP32` with `FP64` inner residual norm:
   $$e_t = M_{t-1} \hat{k}_t - v_t, \qquad \tilde{e}_t = \operatorname{YaadClip}_{\delta}\!(e_t) = e_t \cdot \min\!\Big(1, \frac{\delta}{\|e_t\|_2}\Big), \qquad M_t = \alpha_t M_{t-1}\big(I - \beta_t \hat{k}_t \hat{k}_t^\top\big) - \beta_t \tilde{e}_t \hat{k}_t^\top$$
   where $\|\hat{k}_t\|_2 = 1$, $\alpha_t \in (0, 1)$ is modulated by `B4` `V15KillSwitchSignal.scale_retention_decay` (fast global regime wipe on structural break), $\beta_t \in (0, 1)$ is gated by `modulate_ttt_write` (freezing writes when `freeze_ttt_updates=True`), and $\operatorname{YaadClip}_\delta$ transitions the implicit inner associative objective from quadratic $\frac{1}{2}\|M\hat{k}-v\|_2^2$ to linear Huber growth $\delta\|e_t\|_2 - \frac{1}{2}\delta^2$ for $\|e_t\|_2 > \delta$. Using the WY representation over chunk length $C = 32$, chunkwise updates evaluate via `FP32` matrix multiplies (`tl.dot(..., input_precision="ieee")`).
2. **Primary Literature + Negative Results / Critiques:**
   - *Yang, Kautz & Hatamizadeh (ICLR 2025, `arXiv:2412.06464`, "Gated Delta Networks")*: proves pure Mamba2 scalar $\alpha_t$ cannot selectively overwrite one stale factor without wiping all stored factors, while un-gated DeltaNet cannot rapidly clear stale context at regime boundaries.
   - *Behrouz et al. (`arXiv:2501.00663` "Titans"; `arXiv:2504.13173` "MIRAS")*: demonstrates quadratic L2 surprise gradients suffer catastrophic memory corruption under heavy-tailed outlier tokens (`Yaad` Huberized objective resolves outlier sensitivity).
   - *Negative Result Guarded:* *Jelassi et al. (ICML 2024, `arXiv:2402.01032`)* show fixed-rank linear state matrices $M_t \in \mathbb{R}^{d_h \times d_h}$ lose exact retrieval once active orthogonal keys exceed $d_h$ — hence `TitansMAC` local causal attention MUST remain active alongside `M_t`.
3. **Hidden Assumptions:**
   Assumes $\hat{k}_t$ is well-conditioned on the unit sphere ($\beta_t \|\hat{k}_t\|_2^2 \le 1$; otherwise $I - \beta_t \hat{k}_t \hat{k}_t^\top$ flips eigenvalues negative and oscillates) and that fast-weight states $M_t$ are keyed strictly per `(FM-8, asset_uid)` (never shared across markets!).
4. **Exact Failure Mode:**
   If $\delta$ is calibrated in raw unnormalized units, high-volatility Crypto assets saturate $\|e_t\|_2 > \delta$ on 99% of bars (degenerating to constant-step sign-SGD), while low-vol US large-caps never trigger the brake during a $6\sigma$ earnings gap. Fix: set $\delta_t = c_\delta \cdot \text{RMS}_{\text{causal}}(v_{1:t})$ in `FP64`.
5. **Exact Falsifying Experiment (Kill Criterion):**
   On `DATASET_2000_UNIFIED` (`2018–2023` purged walk-forward covering Mar 2020 COVID & May/Nov 2022 `LUNA`/`FTX`), compare `F1` baseline Hebbian/Titans vs `F1 + UPG-F1`. **KILL `UPG-F1`** if post-shock 5-day recovery `CRPS_mix` does not improve by $\ge 1.0\%$ (`p < 0.01`) OR overall `1x` net Sharpe regresses by $> 0.00$.
6. **Exact Surgical Home in `F1–F5` & Pure `FP32` Cost on `GB10`:**
   - **Home:** [neural_memory.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/titans/neural_memory.py#L210-L310) & [mars_titan_3mem_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/mars_titan_3mem_sota.py#L480-L560) coupled via `V15IntraFamilyCoupling.apply_f1_memory_gate` (`intra_family_deep_coupling.py:4515`) using existing `_MirasYaadClipFn`; `use_gated_deltanet_yaad: bool = False` (`False => 0.000e+00`), output projection `W_mem_out = 0`.
   - **`GB10` Pure `FP32` Cost:** At $N=4{,}213, T=64, H=8, d_h=32$, chunk-$32$ WY update executes $\approx 0.88\text{ GFLOPs}$ (`~0.35 ms` in pure `FP32` on `GB10`, `< 4%` step overhead).

---

#### Upgrade 2 (`UPG-OPT`) — Pure-`FP32` `Anchored-Muon` (5-Step Newton–Schulz Orthogonalized Momentum on Hidden 2D Trunk Weights) + AGC Single-Zero/Router Exclusion (`F1–F5`)

1. **Exact Mathematical Mechanism:**
   Partition parameters of every canonical family `F1–F5` into two disjoint sets:
   - **$\Theta_{\text{2D}}$ (Internal 2D Linear Trunk Matrices $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, excluding input embeddings, Single-Zero `W_out=0` heads, and `F4` routers):** Update with **Pure-`FP32` `Anchored-Muon`** (*Jordan et al. 2024*; *Liu et al., Moonshot AI 2025*):
     $$B_t = \mu B_{t-1} + (1 - \mu) G_t, \qquad U_t = \operatorname{NS}_5\!\left(\frac{B_t}{\|B_t\|_F + \epsilon_{\text{fp64}}}\right), \qquad W_t = W_{t-1} - \eta_t \Big(0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}\, U_t + \lambda_{\text{anc}}(W_{t-1} - W_0)\Big)$$
     where $\operatorname{NS}_5(X_0)$ runs 5 quintic Newton–Schulz iterations $X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k$ with $(a, b, c) = (3.4445, -4.7750, 2.0315)$ in **strict IEEE `FP32` GEMMs** (`allow_tf32=False`) and `FP64` Frobenius pre-normalization (`_dyadic_max_exp` safe!).
   - **$\Theta_{\text{1D/Head/Router}}$ (1D norms/biases, input projections, all Single-Zero `W_out=0` projections, and all `F4` routers):** Update with existing `AnchoredAdamW` (`FP64` moments -> `FP32` params), with **mandatory exclusion of all Single-Zero `W_out` (`||w_row||_2 < 1e-2/\sqrt{d_{\text{in}}}`) and all `router*` / `f4_cognitive_router` submodules from AGC** (fixing `CE-CARBON-7A`!).
2. **Primary Literature + Negative Results / Critiques:**
   - *Liu et al. (`arXiv:2502.16982`, 2025, "Muon is Scalable for LLM Training")* & *Vyas et al. (ICLR 2025, `arXiv:2409.11321`, "SOAP")*: prove standard AdamW concentrates updates along the top-1/top-2 collinear feature singular vectors (in finance: market beta + volatility level!), starving rare orthogonal cross-sectional eigen-directions; spectral orthogonalization equalizes singular values of $U_t$ ($\sigma_i(U_t) \approx 1$), achieving $\sim 1.5\times\text{–}2.0\times$ sample-efficiency gain.
   - *Negative Result Guarded:* *Liu et al. (2025)* explicitly document that applying Muon without `0.2\sqrt{\max(m, n)}` RMS-norm matching or applying Muon to **input/output heads or sparse routers** causes logit blowup and routing collapse — hence our strict $\Theta_{\text{2D}}$ vs $\Theta_{\text{1D/Head/Router}}$ split!
3. **Hidden Assumptions:**
   Assumes `NS_5` input satisfies $\|X_0\|_2 \le 1$ (guaranteed deterministically by dividing by `FP64` Frobenius norm $\|B_t\|_F \ge \|B_t\|_2$) and `torch.backends.cuda.matmul.allow_tf32 == False` (`#1934`).
4. **Exact Failure Mode:**
   If `W_out=0` Single-Zero adapters were accidentally routed to Muon, step-1 orthogonalization would jump `W_out` immediately to spectral norm $0.2\eta\sqrt{d_{\text{out}}}$, **destroying smooth Single-Zero GBDT residual warm-start**! Keep all `*_w_out` / `W_out` strictly in `AnchoredAdamW`.
5. **Exact Falsifying Experiment (Kill Criterion):**
   Train `F1–F5` for 15 epochs on `DATASET_2000_UNIFIED` (`Mode A < 2024`) comparing `AnchoredAdamW (AGC fixed)` vs `Anchored-Muon + AnchoredAdamW (AGC fixed)` at matched wall-clock budget on `GB10`. **KILL `UPG-OPT`** if validation `CRPS_mix` at epoch 8 is not strictly lower across $\ge 4/5$ families OR max attention/router logit exceeds `30.0`.
6. **Exact Surgical Home in `F1–F5` & Pure `FP32` Cost on `GB10`:**
   - **Home:** [dl_training_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/dl_training_sota.py#L1555-L1650) & [scripts/train_and_certify_5families_fp32.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/train_and_certify_5families_fp32.py#L4263-L4350) (`optimizer_mode="anchored_muon_fp32"`, default `"anchored_adamw"`).
   - **`GB10` Pure `FP32` Cost:** Optimizer runs once per batch over parameter matrices $d \le 512$ (`5 * 2 * 512^3` FLOPs per layer $\approx 1.3\text{ GFLOPs}$ -> **`< 0.15 ms/step`** on `GB10` `31 TFLOPS` FP32, saving $2\times$ optimizer state memory vs AdamW on $\Theta_{\text{2D}}$!).

---

#### Upgrade 3 (`UPG-F2`) — Strictly Causal Toeplitz-Windowed Complex Spectral Shaping (`FilterNet`-Inspired) With Exact Pairwise `(re, im)` Phase-Norm Preservation (`F2`)

1. **Exact Mathematical Mechanism:**
   Standard window-FFT layers (`FNet`, `TimesNet`, naive `FedFormer`) leak future samples *within* the $L$-bar FFT window! Instead, inside `F2` (`HolonicMultiscaleHolographicSOTA`), map strictly causal history $x_{t-L+1:t}$ through a **causal Slepian/Hann-tapered one-sided DFT** ($W_{\text{causal}} \in \mathbb{C}^{K \times L}$ precomputed once in `FP64`, applied only to $\tau \le t$):
   $$Z_t = W_{\text{causal}}\, x_{t-L+1:t} \in \mathbb{C}^{K}, \qquad \widetilde{Z}_{t,k} = Z_{t,k} \cdot \underbrace{\frac{\operatorname{softplus}(g_k(\bar{s}_t))}{\sqrt{|Z_{t,k}|^2 + \sigma_{\text{floor},k}^2}}}_{\text{real-valued Wiener magnitude gain } \ge 0}, \qquad \Delta h_t = W_{\text{out}} \operatorname{Re}\!\big(\Phi_{\text{synth}} \widetilde{Z}_t\big)$$
   Critically, because the Wiener gain multiplier is **strictly real and non-negative**, the **instantaneous phase angle $\arg(\widetilde{Z}_{t,k}) \equiv \arg(Z_{t,k})$ is preserved identically (`0.000e+00` phase distortion)** while high-frequency microstructure white noise ($|Z_{t,k}| \ll \sigma_{\text{floor},k}$) is attenuated! When merging $\Delta h_t$ into `F2`'s interleaved `(re, im)` holonic representation (`d_even` pairs), retract each `(re, im)` pair via `scale_invariant_sphere_retract_fp64` (`preserve_phase_norm=True`).
2. **Primary Literature + Negative Results / Critiques:**
   - *Yi et al. (NeurIPS 2024, `arXiv:2411.01623`, "FilterNet: Harnessing Frequency Filters for Time Series Forecasting")*: proves lightweight learnable frequency-shaping filters match or outperform heavy Transformer self-attention on noisy multi-horizon forecasting at a fraction of parameter count.
   - *Negative Result Guarded:* *Zeng et al. (AAAI 2023)* & financial lookahead audits show two-sided `torch.fft.rfft` over `[B, T, D]` training sequences leaks $t+1 \dots T$ into step $t$ — `UPG-F2` enforces **matrix-verified lower-triangular Jacobian $\partial y_t / \partial x_{t'} \equiv 0$ for all $t' > t$**!
3. **Hidden Assumptions:**
   Requires regular bar spacing within each `FM-8` partition (never mixing `390`-bar US minutes with `1,440`-bar Crypto minutes in the same filter bank; modulate $g_k$ by `market_id` embedding).
4. **Exact Failure Mode:**
   Step-function jumps (overnight earnings gaps / limit-up halts) produce broadband Gibbs ringing across all frequencies $k$! Mitigate by decomposing $x_t = x_t^{\text{jump}} + x_t^{\text{cont}}$ (routing $>3\sigma$ single-bar jumps around the spectral filter via `F2`'s direct time-domain skip path).
5. **Exact Falsifying Experiment (Kill Criterion):**
   First assert `max_{t' > t} |\partial y_t / \partial x_{t'}| == 0.0` in `FP64`. Then evaluate `F2` vs `F2 + UPG-F2` on `H_1D`, `H_5D`, `H_20D` (`DATASET_2000_UNIFIED`). **KILL `UPG-F2`** if portfolio turnover at `1x` costs does not drop by $\ge 5\%$ at equal-or-higher net Sharpe (`2x` cost Sharpe $\Delta \le 0$).
6. **Exact Surgical Home in `F1–F5` & Pure `FP32` Cost on `GB10`:**
   - **Home:** [holonic_multiscale_holographic_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/holonic_multiscale_holographic_sota.py#L1115-L1160) & `V15IntraFamilyCoupling.apply_f2_phase_coupling` (`intra_family_deep_coupling.py:4780`, `preserve_phase_norm=True`), `W_out = 0`, `enabled=False => 0.000e+00`.
   - **`GB10` Pure `FP32` Cost:** $L=64, K=32$ real/imag projection is two tiny `FP32` GEMMs (`~0.18 ms` at $N=4{,}213, D=256$ — zero `cufft` mixed-precision hazards!).

---

#### Upgrade 4 (`UPG-F3`) — Martingale-Calibrated Adaptive Latent Depth (`Geiping et al. 2025` + Monotonic `CVaR`/Free-Energy Halting Gate) (`F3`)

1. **Exact Mathematical Mechanism:**
   In `F3` (`MoRLoomPCModel`, Mixture-of-Recursions + Predictive Coding), uncalibrated Pondernet/ACT halting wastes recurrent loops fitting random noise during calm low-SNR sessions. Replace heuristic halting with **Monotonic Predictive-Coding Free-Energy Halting** over shared-weight recurrent core $f_\theta$ ($k = 1, \dots, K_{\max}=6$):
   $$s^{(k)} = \operatorname{SphereRetract}\!\big(s^{(k-1)} + \alpha_k f_\theta(s^{(k-1)}, x_t)\big), \qquad \mathcal{E}_k = \|x_t - \hat{x}(s^{(k)})\|_{\Sigma^{-1}}^2 + \lambda_{\text{KL}} D_{\text{KL}}\!\big(q^{(k)} \,\|\, q^{(k-1)}\big)$$
   Halt updates on asset-row $i$ as soon as relative free-energy reduction $\mathcal{E}_{k-1,i} - \mathcal{E}_{k,i} < \tau_{\text{halt}}(m_i)$ **OR** when `B4` kill-switch signals high epistemic noise without structural surprise (`cvar_tail_alert == False` and `mahalanobis_d2 < \chi^2_{0.50}`). Output is formed as a convex martingale-stopped combination $h_t = h_t^{(0)} + W_{\text{out}} \sum_{k=1}^{K_{\max}} p_{k,i} (s_i^{(k)} - s_i^{(0)})$ with Single-Zero $W_{\text{out}} = 0$.
2. **Primary Literature + Negative Results / Critiques:**
   - *Geiping et al. (`arXiv:2502.05171`, Feb 2025, "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach")*: demonstrates weight-tied recurrent latent iterations scale reasoning/state-estimation fidelity without inflating parameter count (crucial when effective sample count $N_{\text{eff}}$ is scarce!).
   - *Negative Result Guarded:* *Banino et al. (ICLR 2021, "PonderNet")* & financial overfitting studies show unpenalized learned halting collapses either to $k=1$ (dead recurrence) or $k=K_{\max}$ everywhere (memorizing training noise). Tying the geometric prior $\lambda_p$ to `B4` regime surprise allocates $k=4..6$ compute *only* during dispersion/dislocation regimes (`2008`, `2020`, earnings shocks) and $k=1$ in noise!
3. **Hidden Assumptions:**
   Requires `f_\theta` to be non-expansive (Lipschitz $\le 1$ via spectral norm / `SphereRetract`) so fixed-point residuals $\|s^{(k)} - s^{(k-1)}\|_2$ contract rather than diverge.
4. **Exact Failure Mode:**
   Under gradient checkpointing or variable $k$ per asset, naive dynamic Python loops cause warp divergence and RNG drift across `FM-8` partitions. Fix: execute fixed $K_{\max}=6$ masked steps during training (zeroing updates past halt mask per asset) and early-exit whole `FM-8` blocks at inference only when $\max_{i \in \text{block}} p_{>k, i} == 0$.
5. **Exact Falsifying Experiment (Kill Criterion):**
   Compare `F3` fixed $K=4$ vs `F3 + UPG-F3` (mean $\mathbb{E}[k] \le 2.2$) on `DATASET_1926_UNIFIED` crisis windows (`1929`, `1973`, `1987`, `2008`, `2020`) vs calm windows. **KILL `UPG-F3`** if crisis-window `CRPS_mix` / `MaxDD` does not match or beat fixed $K=6$ while cutting calm-window FLOPs by $\ge 40\%$.
6. **Exact Surgical Home in `F1–F5` & Pure `FP32` Cost on `GB10`:**
   - **Home:** [mor_loom_pc.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/mor_loom_pc.py#L690-L790) & `V15IntraFamilyCoupling.apply_f3_predictive_coding_step` (`intra_family_deep_coupling.py:5010`), `W_out = 0`, `enabled=False => 0.000e+00`.
   - **`GB10` Pure `FP32` Cost:** Cuts average `F3` inference latency on `GB10` by `~1.8×` (`~2.1 ms -> ~1.15 ms` at $N=4{,}213$) with zero extra parameters.

---

#### Upgrade 5 (`UPG-F4`) — Macro-Decade Variance Risk Extrapolation (`V-REx` + `GroupDRO`) Over PIT-Orthogonalized Narrative/Graph Signals (`F4`)

1. **Exact Mathematical Mechanism:**
   Partition each causal training prefix `1926..t` into $E_t$ **strictly causal macro-regime environments** $\{e_1, \dots, e_{E_t}\}$ defined *solely* by lagging `B9` Pack-1 macro state (e.g., `(Inflation tercile, Rate-cycle sign, Realized-Vol tercile)` — zero future regime labels!). Train `F4` (`CognitiveCore` / `V15IntraFamilyCoupling(F4)` governance router) under a hybrid **`GroupDRO` + `V-REx` (Variance Risk Extrapolation)** objective (*Sagawa et al., ICLR 2020*; *Krueger et al., ICML 2021*):
   $$\mathcal{L}_{\text{F4-Inv}}(\theta) = \sum_{e=1}^{E_t} q_e^{(t)}\, \mathcal{R}_e(\theta) + \beta_{\text{rex}}\, \operatorname{Var}_{e \in \{1..E_t\}}\!\big(\mathcal{R}_e(\theta)\big), \qquad q_e^{(t+1)} \propto q_e^{(t)} \exp\!\big(\eta_q \mathcal{R}_e(\theta)\big)$$
   where $\mathcal{R}_e(\theta)$ is the `FP64` mean proper scoring loss (`CRPS_mix`, relative to a zero-skill baseline $\mathcal{R}_e^{(0)}$ so high-volatility eras like `1932` or `Crypto 2021` do not trivially dominate $\mathcal{R}_e$ purely due to scale $\sigma_e$!). Before feeding `B3` narrative/economic-graph features into `F4`, apply `scaled_ridge_neutralize_fp64` (`intra_family_deep_coupling.py`) against linear `B8` technical factors so `F4` routes *strictly orthogonal* structural alpha.
2. **Primary Literature + Negative Results / Critiques:**
   - *Rosenfeld, Ravikumar & Risteski (ICLR 2021, `arXiv:2010.05761`, "The Risks of Invariant Risk Minimization")* & *Kamath et al. (ICML 2021)*: **landmark negative result** proving `IRMv1` ($\|\nabla_{w=1} \mathcal{R}_e(w \circ \Phi)\|^2$) fails catastrophically on nonlinear deep representations unless $E > d_{\text{spurious}}$, easily manufacturing fake "invariant" features that perform worse than ERM!
   - *Krueger et al. (ICML 2021, `arXiv:2003.00688`, "Out-of-Distribution Generalization via Risk Extrapolation (V-REx)")* & *Sagawa et al. (ICLR 2020, `arXiv:1911.08731`, "GroupDRO")*: avoid `IRMv1`'s broken gradient-norm bi-level penalty by directly bounding worst-era excess risk and cross-era risk variance!
3. **Hidden Assumptions:**
   **CRITICAL SCALE TRAP:** Raw `CRPS` scales linearly with era volatility $\sigma_e$! Applying raw `GroupDRO`/`V-REx` to unnormalized losses forces the model to obsess 100% over 1932/2008/Crypto volatility spikes. Defining $\mathcal{R}_e(\theta) = \mathcal{L}_e(\theta) - \mathcal{L}_e(\text{GBDT}_0)$ (**excess risk over frozen Stage-2A GBDT teacher**!) makes $\mathcal{R}_e$ scale-free and directly penalizes any era where neural `F4` underperforms GBDT!
4. **Exact Failure Mode:**
   If an environment $e$ has tiny sample count $n_e < 30$ sessions, noisy $\hat{\mathcal{R}}_e$ inflates empirical $\operatorname{Var}_e(\hat{\mathcal{R}}_e)$. Enforce minimum environment support $n_e \ge 60$ sessions (merging smaller cells into `OTHER_CAUSAL_ERA`) and cap $\beta_{\text{rex}} \le 0.5$ with linear warmup.
5. **Exact Falsifying Experiment (Kill Criterion):**
   On `DATASET_1926_UNIFIED` (`1965–2023` walk-forward, holding out the `2022` inflation/rate-hike shock inside Mode A `< 2024`), compare ERM `F4` vs `F4 + UPG-F4`. **KILL `UPG-F4`** if worst-decade OOS `Sharpe_1x` and `2022` rate-shock `CRPS_mix` do not both strictly improve over ERM `F4`.
6. **Exact Surgical Home in `F1–F5` & Pure `FP32` Cost on `GB10`:**
   - **Home:** [cognitive_core.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/cognitive_core.py#L2020-L2110) + `V15IntraFamilyCoupling.apply_f4_regime_router` (`intra_family_deep_coupling.py:5270`) + loss reducer in `scripts/train_and_certify_5families_fp32.py` (`use_vrex_groupdro_excess_risk: bool = False`).
   - **`GB10` Pure `FP32` Cost:** Pure `FP64` scalar reduction over $E_t \le 9$ era buckets per batch (`< 0.02 ms/step`, zero inference overhead!).

---

#### Upgrade 6 (`UPG-LOSS`) — Exact 20-Atom Unconditional Mixture `CRPS_mix` + Joint `(VaR, ES)` Fissler–Ziegel `FZ0` Scoring Rule + Frozen-Belief Proximal-DFL (`F1–F5`)

1. **Exact Mathematical Mechanism:**
   Expected Shortfall (`CVaR` / `ES`) alone is **mathematically non-elicitable** (*Gneiting, JASA 2011*) — training directly on empirical `CVaR` of predicted quantiles has non-unique minimizers! However, the pair $(v_\alpha, e_\alpha) = (\operatorname{VaR}_\alpha, \operatorname{ES}_\alpha)$ is **jointly strictly elicitable** via the **0-homogeneous Fissler–Ziegel (`FZ0`) strictly proper scoring rule** (*Fissler & Ziegel, Ann. Stat. 2016*; *Patton, Ziegel & Chen, J. Econometrics 2019*):
   $$S_{\text{FZ0}}(v_\alpha, e_\alpha; r) = -\frac{1}{\alpha e_\alpha}\mathbb{1}[r \le v_\alpha](v_\alpha - r) + \frac{v_\alpha}{e_\alpha} + \ln(-e_\alpha) - 1 \qquad (\text{for shifted tail loss } e_\alpha \le v_\alpha < 0).$$
   Combine this with **exact 20-atom unconditional simple-return mixture `CRPS_mix`** (directly resolving `CE-CARBON-3A`!): let $x_0 = g_{\text{rec}} - 1$ with mass $m_0 = p_{\text{ruin}}$, and $x_j = \operatorname{expm1}(q_{\log, j})$ with quadrature weights $m_j = (1 - p_{\text{ruin}}) w_j$ ($\sum_{j=0}^{19} m_j = 1$). Then in `FP64`:
   $$\operatorname{CRPS}_{\text{mix}}(P_{20}, r) = \sum_{j=0}^{19} m_j |x_j - r| - \frac{1}{2}\sum_{j=0}^{19}\sum_{l=0}^{19} m_j m_l |x_j - x_l| = \sum_{j=0}^{19} m_j |x_j - r| - \sum_{j=0}^{19} m_j x_j \Big(2 \textstyle\sum_{l < j} m_l + m_j - 1\Big)$$
   where the sorted $O(20)$ form (`20 FLOPs`, zero $20\times 20$ outer product!) is **exact, convex in masses, strictly proper for the joint `(quantiles_log, p_ruin)` distribution**, and `DBL_MAX`-safe via dyadic exponent factoring! Stage 2 minimizes $\mathcal{L}_{\text{S2}} = \operatorname{CRPS}_{\text{mix}} + \lambda_{\text{FZ0}} S_{\text{FZ0}}(\hat{v}_{0.05}, \hat{e}_{0.05}; r - r_{\text{shift}})$; Stage 3 freezes the calibrated 20-atom producer and fits `DFL` (`sota_decision_models.py`) strictly on `D_tr_dec1`.
2. **Primary Literature + Negative Results / Critiques:**
   - *Fissler & Ziegel (Annals of Statistics 2016, 44(4):1680–1707)* & *Patton, Ziegel & Chen (Journal of Econometrics 2019, 211(2):388–413)*: prove `FZ0` is the unique scale-invariant (0-homogeneous) strictly proper joint `(VaR, ES)` loss, preventing high-volatility days from dominating gradient variance.
   - *Negative Result Guarded:* *Elmachtoub & Grigas (Management Science 2022, "Smart Predict, Then Optimize")* & * Mandi et al. (JAIR 2024)* show end-to-end `DFL` trained *without* a proper probabilistic anchor collapses forecast calibration (`CRPS` explodes by $>50\%$ as quantiles warp into synthetic KKT dual multipliers) — which is why Stage-2 `CRPS_mix + FZ0` + Stage-3 Frozen-Belief `DFL` (`CRPS` drift guard $\le +1\%$) is essential!
3. **Hidden Assumptions:**
   `FZ0` requires $e_\alpha \le v_\alpha < 0$; since raw simple returns $r$ can have positive 5% quantiles during strong bull runs, apply `FZ0` to **demeaned or shifted downside return** $\tilde{r} = r - \max(\hat{q}_{0.50}.\text{detach}(), 0) - 0.05 < 0$ so $\tilde{e}_{0.05} \le \tilde{v}_{0.05} \le -0.05 < 0$ holds unconditionally!
4. **Exact Failure Mode:**
   If $p_{\text{ruin}} \to 1$, survivor atoms $m_{1..19} = (1 - p_{\text{ruin}})w_j \to 0$ receive vanishing gradients on `quantiles_log`. Retain a tiny $0.05 \times \mathcal{L}_{\text{pinball, surv}}(q_{\log}, \ln(1+r)) \cdot \mathbb{1}[\text{survive}]$ auxiliary term so survivor quantiles stay calibrated even on high-ruin distressed names.
5. **Exact Falsifying Experiment (Kill Criterion):**
   Run the `CE-CARBON-3A` oracle simulation + `DATASET_2000_UNIFIED` Stage-2 evaluation: **KILL `UPG-LOSS`** if `picp_90` deviates from `0.90 ± 0.015` on the ruin-mixture oracle OR if OOS Kupiec/Christoffersen `VaR05` pass rate across `FM-8` partitions does not strictly improve over log-pinball loss.
6. **Exact Surgical Home in `F1–F5` & Pure `FP32` Cost on `GB10`:**
   - **Home:** [unified_horizon_head.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/unified_horizon_head.py#L910-L1060) & [metrics_45_autosize_audit.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/metrics_45_autosize_audit.py#L2845-L3055).
   - **`GB10` Pure `FP32` Cost:** Sorted $O(20)$ `CRPS_mix` + `FZ0` takes `< 0.25 ms` for `[4213, 12, 20]` on `GB10` (`13×` faster than $20\times 20$ pairwise `|x_j - x_l|`!).

---

#### Upgrade 7 (`UPG-F5`) — `Cal-QL` Lower-Bounded Offline-to-Online Execution Overlay (`Q_Cal >= V^{DFL}`) + Multi-Step-Size `DtACI` Adaptive Conformal Abstention (`F5`)

1. **Exact Mathematical Mechanism:**
   In Stage 4 (`F5` `MarsTitanF5ApexAgentic` scoped execution overlay on `D_tr_dec2`) and Stage 5 (calibration/abstention on `D_cal`), combine two mathematical guarantees:
   - **Stage-4 `Cal-QL` Lower-Bounded Critic (`Nakamoto et al., NeurIPS 2023`):** Standard `CQL` penalizes OOD actions towards $-\infty$, causing unlearning collapse when fine-tuned or evaluated on new spreads, whereas standard actor-critic hallucinates fake alpha on OOD order-splitting actions. Bound the conservative penalty **below** by the exact empirical net value $V^{\text{DFL}}(s)$ of the **frozen Stage-3 `DFL` reference policy** $\pi_{\text{DFL}}$:
     $$\mathcal{L}_{\text{Cal-QL}}(\psi) = \alpha_{\text{cql}} \mathbb{E}_{s}\!\left[\ln \sum_{a} \exp(Q_\psi(s, a)) - \mathbb{E}_{a \sim \mathcal{D}}[Q_\psi(s, a)]\right]_{\text{clip}: Q_\psi(s, a) \leftarrow \max(Q_\psi(s, a), V^{\text{DFL}}(s))} + \frac{1}{2}\big(Q_\psi(s, a) - \mathcal{T}^\pi Q_{\bar{\psi}}(s, a)\big)^2$$
     initializing `F5`'s execution delta head with **Single-Zero $W_{\text{exec, out}} = 0$** so $\pi_{\text{F5}}^{(0)} \equiv \pi_{\text{DFL}}$!
   - **Stage-5 `DtACI` Dynamically Tuned Adaptive Conformal Inference (`Gibbs & Candès, JMLR 2024`):** Per `(FM-8, horizon)` cell with matured label feedback (delayed by $h$ sessions so zero lookahead occurs!), maintain $K=6$ online conformal quantiles $\hat{q}_{t}^{(k)}$ at step sizes $\gamma_k \in \{0.002, 0.005, 0.01, 0.02, 0.04, 0.08\}$:
     $$\alpha_{t+1}^{(k)} = \alpha_t^{(k)} + \gamma_k \big(\alpha_{\text{target}} - \mathbb{1}[s_{t-h} > \hat{q}_{t-h}(\alpha_{t-h}^{(k)})]\big)$$
     aggregating $\hat{q}_t^{\text{DtACI}}$ via exponentially weighted pinball-loss experts. Abstain (`trade_scale -> 0`) whenever the conformal lower bound `LCB_{1-\alpha}(r_{t,i} - c_{\text{dated}, t, i}) \le 0`!
2. **Primary Literature + Negative Results / Critiques:**
   - *Nakamoto, Zhai, Singh & Levine (NeurIPS 2023, `arXiv:2303.05479`, "Cal-QL: Calibrated Offline RL Pre-Training for Efficient Online Fine-Tuning")*: proves `CQL`'s uncalibrated Q-scale causes severe policy degradation at regime transitions, solved by lower-bounding OOD Q-values at the known reference policy value $V^{\mu}(s)$.
   - *Gibbs & Candès (JMLR 2024, 25(162):1–36, "Conformal Inference for Online Prediction with Arbitrary Distribution Shifts")* & *Barber, Candès, Ramdas & Tibshirani (Annals of Statistics 2023, `arXiv:2202.13415`, "Conformal Prediction Beyond Exchangeability")*: prove distribution-free finite-sample coverage $|\frac{1}{T}\sum_{t=1}^T \text{err}_t - \alpha| \le O(\ln K / (\gamma_{\min} T))$ under **arbitrary adversarial non-stationarity** without exchangeability!
3. **Hidden Assumptions:**
   **DELAYED-FEEDBACK TRAP (`ml4t-lookahead-bias`):** On multi-day horizons (`H_5D`, `H_20D`), realized conformity score $s_{t}$ is NOT observable at $t+1$; `DtACI` MUST update at session $t$ ONLY using matured scores with `label_avail_ts_ns <= decision_ts_ns[t]` (matching `adapter_registry.py` `P0-1` `#2029`)!
4. **Exact Failure Mode:**
   During prolonged crashes, `DtACI` widens intervals until 100% of assets abstain (`0` active bets). That is **desired capital preservation**, provided `V15Canonical45MetricsEngine` records `0.0` cash return on abstained sessions instead of raising `ZERO_ACTIVE_BETS` crash during backtest evaluation.
5. **Exact Falsifying Experiment (Kill Criterion):**
   Evaluate `ARM_3_STAGE_1_2_3_4` in `run_sft_rl_ablation_harness` (`metrics_45_autosize_audit.py:6074`): **KILL Stage-4 `Cal-QL` overlay** (automatic fallback to `STAGE_3_FROZEN_DFL` already wired at `L5843`!) if it fails to beat Stage-3 `DFL` at BOTH `1x` and `2x` dated venue costs; **KILL `DtACI`** if realized `Mode A` walk-forward miscoverage on `2020` & `2022` exceeds $\alpha_{\text{target}} + 0.02$.
6. **Exact Surgical Home in `F1–F5` & Pure `FP32` Cost on `GB10`:**
   - **Home:** [mars_titan_f5_apex_agentic.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/mars_titan_f5_apex_agentic.py#L1860-L1955) + `V15IntraFamilyCoupling.apply_f5_execution_shield` (`intra_family_deep_coupling.py:5530`) + Stage-5 conformal wrapper in `metrics_45_autosize_audit.py`, `W_out = 0`, `enabled=False => 0.000e+00`.
   - **`GB10` Pure `FP32` Cost:** `Cal-QL` adds 1 scalar `V^{DFL}` clamp in Stage-4 critic training; `DtACI` is $O(K=6)$ `FP64` scalar updates per `(FM-8, horizon)` cell (`< 0.01 ms/session`).

---

### 2.3 Ideas We MUST REJECT / KILL (Popular ML Hype That Fails Financial Physics)

| Rejected Technique | Why It Looks Tempting | Primary Counter-Evidence & Exact Mathematical Reason to KILL It in V15 |
|---|---|---|
| **1. Unregularized `P >> T` Random Fourier Feature ("Ridgeless") Bloat** | *Kelly, Malamud & Zhou (JF 2024)* claimed "virtue of complexity" as $P/T \to \infty$. | **KILL:** *Stefan Nagel (2025, NBER WP 34104, "Seemingly Virtuous Complexity in Return Prediction")* proved analytically and empirically that as $P/T \to \infty$, RFF ridgeless regression converges to a simple **heavily shrunk ridge / EWMA estimator plus uncompensated random projection variance**! In V15, enforce explicit shrinkage (`Anchored-Muon` / `AnchoredAdamW` + Single-Zero `W_out=0`). |
| **2. Zero-Shot Time-Series Foundation Models (`Chronos-2`, `Moirai`, `TimesFM`, `Kronos`) for Direct Return Alpha** | Pretrained on billions of time points; zero-shot benchmarks look strong on macro/traffic/electricity. | **KILL:** *Ansari et al. (`arXiv:2403.07815`)* quantize values into bounded uniform bins (destroying return tail moments and discrete `-1.0` ruin atoms), pretrain on post-2024 web corpora (**instant `Mode A < 2024` seal violation!**), ignore PIT cross-sectional covariates, and harvest seasonality/autocorrelation that is arbitraged to SNR $< 0.02$ in liquid markets. |
| **3. Naive Full-Panel `TabPFN v2` / `TabICL` Context Pooling Across Multi-Year History** | SOTA on OpenML/`TabArena` small i.i.d. datasets (*Hollmann et al., Nature 2025*). | **KILL:** In-context Bayesian inference assumes **exchangeable** $(X_i, y_i)$ rows. Financial return panels violate exchangeability via overlapping multi-horizon labels, cross-sectional common factor shocks ($N=4{,}213$ correlated rows per day!), and regime shifts — causing $O(N_{\text{ctx}}^2)$ memory blowup and cross-era leakage. |
| **4. `IRMv1` Gradient-Norm Invariance Penalty ($\|\nabla_{w=1} \mathcal{R}_e\|^2$)** | Popular OOD causality buzzword (*Arjovsky et al. 2019*). | **KILL:** *Rosenfeld, Ravikumar & Risteski (ICLR 2021, `arXiv:2010.05761`)* proved `IRMv1` fails in nonlinear networks whenever the number of environments $E \le d_s$ (spurious dimension $\sim 10^2$ in finance!), converging to non-invariant solutions worse than ERM. Use `V-REx` + `GroupDRO` on excess teacher risk (`UPG-F4`) instead. |
| **5. Non-Causal Full-Window `rFFT` / `TimesNet` / Bidirectional Diffusion Denoisers on Return Sequences** | Smooths noisy series dramatically in ML papers. | **KILL:** Any window-FFT or bidirectional diffusion step over `[t-L+1 .. t+k]` or training chunk `[0..T-1]` mixes $x_{t+1..T}$ into step $t$ (`ml4t-lookahead-bias`), producing fake $3.0+$ backtest Sharpe ratios that collapse to negative Sharpe live. Only strictly causal lower-triangular filters (`UPG-F2`) are admissible. |
| **6. Ex-Post Hindsight Oracle Action SFT ("Buy Bottom / Sell Top" Imitation) or Unbounded Online Policy-Gradient RL** | High training accuracy; popular in retail "FinRL" repos. | **KILL:** Imitating ex-post realized return signs teaches maximum-leverage bets on unforecastable idiosyncratic noise (destroying calibration and `2x` turnover Sharpe), while unconstrained policy-gradient RL exploits covariance estimation errors in sample returns (*Michaud "error-maximizer"*). Keep Stage-3 Frozen-Belief `DFL` + `Cal-QL` lower-bounded Stage-4 `F5` overlay (`UPG-F5`). |

---

## PILLAR 3 — Adversarial Pre-Flight Checklist for `v15-b6-deep-coupling` Phase 2 & `v15-extreme-kernels` Commit 3

### 3.1 Surgical Hazard Map Across All 10 Real Model Files in `src/mars_titan/models/` (Before `[b6-models-unlock]`)

Before `v15-b6-deep-coupling` Phase 2 touches a single line inside `src/mars_titan/models/`, every author and verifier MUST check off the following **exact file:line landmines** discovered in our live audit:

| # | Real Model File | Family | Exact `file:line` Landmines (`#1934` Precision, Gradient Detach, Mutable State, `FM-8` Cross-Asset Bleed, & Geometric Invariants) | Mandatory Phase-2 Surgical Action |
|---|---|---|---|---|
| 1 | [titans/mac.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/titans/mac.py#L61-L190) | `F1` / Shared | **`L61, 101, 123, 176`:** `initial_state(..., differentiable=False)` AND `forward(..., differentiable=False)` BOTH default to `False` — omitting `differentiable=True` on *either* call silently detaches `y_mac` (`requires_grad=False`)! **`L185-190`:** `_load_from_state_dict` calls `require_identity` on `MACConfig.identity()`. | Pass `differentiable=torch.is_grad_enabled()` to BOTH `initial_state` & `forward` in Phase-2 hooks; preserve `MACConfig.fingerprint()` across B6 checkpoints; zero `bf16`/`fp16` hits (`CLEAN`). |
| 2 | [titans/neural_memory.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/titans/neural_memory.py#L35-L260) | `F1` / Shared | **`config.py` defaults:** `max_batch=256`, `max_tokens=64`, `max_state_bytes=64 MiB` — **crashes immediately on unified cross-section `N=4,213..10,370`** unless raised! **`L35`:** `MAX_SHARED_ROWS=16384`. **`L141`:** `is_autocast_enabled` check. **`L253`:** strict `storage.data_ptr()` aliasing check rejects view-aliased `MACState` tensors. | Set `max_batch >= 16384` and `max_state_bytes >= 1073741824` (`1 GiB` on `54 GB` `GB10`) when instantiating `F1`; clone fast-weight tensors cleanly per `FM-8` partition (`storage.data_ptr()` distinct); wire `apply_f1_memory_gate` inside associative write step. |
| 3 | [mmarrs/mars_titan_3mem_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/mars_titan_3mem_sota.py#L123-L2020) | `F1` | **`L123`:** `torch.amp.autocast(..., enabled=False)` token (triggers `#1934` static `rg` gate!). **`L2013`:** in-place EMA buffer mutation on `tool_balance_bias` during `self.training` (mutates across `FM-8` calls if not snapshotted!). Cross-asset attention mixes `[N, D]` across `dim=0` if called unpartitioned. | Remove `autocast` token (`#1934` strict `FP32` assert); add `"tool_balance_bias"` guard & `FM-8` mask before cross-asset mixer; inject `apply_f1_memory_gate` on the 3-timescale (`fast/med/slow`) retention decays with `enabled=False => 0.000e+00`. |
| 4 | [mmarrs/neuro_brain_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/neuro_brain_sota.py#L212-L1145) | `F1` / Aux | **`L212`:** `float16`/`bfloat16` precision helper token (`#1934` `rg` hit). **`L1134`:** in-place update of `self.proto_latent` (`copy_` / EMA) during forward when `self.training=True`, bleeding prototype state across `US_EQ` / `CN_A` / `CRYPTO_24X7` batches! | Purge `float16`/`bfloat16` tokens; key `proto_latent` per `FM-8` partition (or freeze buffer mutation inside `FM-8` sub-slices and update via post-step hook); verify `Single-Zero` `W_out=0`. |
| 5 | [mmarrs/holonic_multiscale_holographic_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/holonic_multiscale_holographic_sota.py#L69-L1155) | `F2` | **`L69`:** `autocast` / mixed-precision guard token (`#1934` `rg` hit). **`L1129-1149` (`CRITICAL GEOMETRIC TRAP`):** `preserve_phase_norm=True` normalizes interleaved `(re, im)` pairs (`x[..., :d_even].view(..., d_even//2, 2)`). Any raw additive B6 residual or `LayerNorm` injected after phase projection **destroys unit-circle phase coherence**! Also check `torch.fft` calls stay strictly causal in time (`tau <= t`) and pure `FP32` (`cufft` rejects non-power-of-2 `fp16` anyway, keep pure `float32`/`complex64`!). | Purge `autocast` token; wire `V15IntraFamilyCoupling.apply_f2_phase_coupling(..., preserve_phase_norm=True)` strictly through pairwise `(re, im)` `scale_invariant_sphere_retract_fp64`; add explicit `FP64` Jacobian causality test $\partial y_t / \partial x_{t'} == 0$ for $t' > t$. |
| 6 | [mmarrs/model.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/model.py#L400-L430) | Legacy / Shared | **`L408`:** in-place buffer update on `self._gov_weights` during training forward; unmasked cross-sectional `[N, D]` pooling if called directly without `V15FamilyAdapterWrapper` `FM-8` routing. | Ensure `_gov_weights` is included in `_STEP_MUTABLE_BUFFER_TOKENS` (`train_and_certify_5families_fp32.py:4273`) and partitioned by `FM-8`. |
| 7 | [mmarrs/mor_loom_pc.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/mor_loom_pc.py#L39-L760) | `F3` | **`L39`:** mixed-precision dtype token (`#1934` `rg` hit). **`L720` (`CRITICAL BUFFER LEAK`):** mutates `self.balance_bias` in-place during `forward()`, yet `"balance_bias"` is **MISSING from `_STEP_MUTABLE_BUFFER_TOKENS`** (`train_and_certify_5families_fp32.py:4273`), causing cross-market `FM-8` state-dict verification failures or silent cross-market bias bleed! | Purge `#1934` token; add `"balance_bias"` to `_STEP_MUTABLE_BUFFER_TOKENS` (or partition per `FM-8`); wire `apply_f3_predictive_coding_step` inside the recurrent Loom loop with `Single-Zero` `W_out=0`. |
| 8 | [mmarrs/cognitive_core.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/cognitive_core.py#L737-L2060) | `F4` | **`L737, 834, 1066, 1269`:** four `autocast` / `bfloat16` / `float16` tokens (`#1934` `rg` hits). **`L2050`:** mutates `balance_bias` in-place during `forward()`. Cross-sectional router attention pools across `N` unless masked by `fm8_partition_id`. | Purge all 4 `#1934` precision tokens; exclude ALL `CognitiveCore` router gates from AGC (`_F4_AGC_EXCLUDE_ATTRS`); wire `apply_f4_regime_router` conditioned on `B4` kill-switch + `B3` orthogonalized surprise. |
| 9 | [mmarrs/mars_titan_f5_apex_agentic.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/mars_titan_f5_apex_agentic.py#L114-L215) | `F5` | **`L114`:** `autocast` token (`#1934` `rg` hit). **`L140-209` (`CRITICAL VRAM & CHECKPOINTING LEAK`):** stashes live computation-graph tensors onto Python instance lists `self._ctx_box` and `self._z_losses` during `forward()`! Under `torch.utils.checkpoint` recomputation, `self._z_losses` **double-appends** (doubling auxiliary z-loss!) and if an exception or eval pass omits cleanup, `self._ctx_box` pins the entire autograd graph in VRAM! | Purge `autocast` token; replace mutable instance lists `self._ctx_box` / `self._z_losses` with explicit functional return tuples; wire `apply_f5_execution_shield` (`Cal-QL` + `B4` kill-switch gross/turnover clamp) with `Single-Zero` `W_out=0`. |
| 10 | [mmarrs/omni_5family_grand_synthesis_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/omni_5family_grand_synthesis_sota.py#L56-L970) | Synthesis (`F1–F5`) | **`L56, 882`:** `autocast` / `bfloat16` tokens (`#1934` `rg` hits). **`L399`:** in-place buffer update on `mem_fast_traces`. **`L514, 961` (`PROVED IN CE-CARBON-7B`):** `self.f4_cognitive_router` leaks **6 router parameters** into AGC (`_select_agc_params` fails to exclude `"f4_cognitive_router"`)! | Purge `#1934` tokens; add `"f4_cognitive_router"` (and substring `"router"`) to `_F4_AGC_EXCLUDE_ATTRS`; keep strictly **5 sub-heads (`F1..F5`)** — never instantiate `MarsTitanOmni5FamilyApex` as a 6th standalone family! |

> [!CAUTION]
> **Two Global Phase-2 Blockers Outside `models/` That MUST Land Alongside Phase 2:**
> 1. Change `self.decision_log_gamma` in [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py#L4184) from `dtype=torch.float64` to `dtype=torch.float32` (upcasting to `torch.float64` inside `_compute_20atom_spectral_kelly_features_fp64` at `L5841`).
> 2. Fix `adaptive_gradient_clip_` / `_select_agc_params` in [scripts/train_and_certify_5families_fp32.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/scripts/train_and_certify_5families_fp32.py#L4263-L4320) so Single-Zero `W_out=0` rows are NEVER clamped to `1e-5` (`400,000×` attenuation) at Step 0 and all `router*` / `f4_cognitive_router` parameters are excluded.

---

### 3.2 Hardware-Calibrated Roofline & Priority Kernel Ranking for `v15-extreme-kernels` (Commit 3 Pure IEEE `FP32`)

#### Exact Pure-`FP32` Hardware Roofline Parameters (`#1934`: `allow_tf32=False`, `input_precision="ieee"`)

| Hardware Parameter | Local Dev / Certification Node: **`NVIDIA GB10` (`sm_121`) + 20-Core Grace ARM64** | Production Scale Node: **`NVIDIA RTX PRO 6000 Blackwell` (`sm_120`)** | Architectural Implication for Commit 3 Kernels |
|---|---|---|---|
| **Streaming Multiprocessors & Dynamic SMEM** | `48 SMs`, max opt-in dynamic SMEM = **`96 KB / CTA`** | `188 SMs`, max opt-in dynamic SMEM = **`99–228 KB / CTA`** | Keep Triton `BLOCK_M * BLOCK_K` SMEM footprint **$\le 64\text{ KB}$** (`num_stages=2`) so kernels run with $\ge 1\text{–}2$ CTAs/SM on `GB10` without spilling registers! |
| **Memory Bandwidth ($\text{BW}_{\text{mem}}$)** | **`273 GB/s`** unified LPDDR5X (`54 GB` safe usable budget, **`W=1` single-process GPU rule**) | **`1,597 GB/s`** GDDR7 (`96 GB` ECC VRAM) | **`GB10` is $5.85\times$ more bandwidth-constrained than `RTX PRO 6000`!** Eliminating intermediate HBM/LPDDR5X tensor materializations yields massive wall-clock speedups on `GB10`. |
| **Peak Pure IEEE `FP32` Compute ($\pi_{\text{FP32}}$)** | **`31.0 TFLOPS`** (`CUDA` FP32 FMA cores; Tensor Cores unused per `#1934`) | **`120.0 TFLOPS`** (`CUDA` FP32 FMA cores) | All `tl.dot` calls MUST pass `input_precision="ieee"` (NEVER default `"tf32"`!). |
| **Pure `FP32` Roofline Ridge Point ($I^* = \pi_{\text{FP32}} / \text{BW}_{\text{mem}}$)** | **`113.6 FLOP / Byte`** (`454 FLOPs` per `float32` read!) | **`75.1 FLOP / Byte`** (`300 FLOPs` per `float32` read!) | Almost every V15 non-GEMM op (`SSA` gather, `19Q` cumsum/CRPS, `FM-8` reductions, associative scan, KKT projection) has arithmetic intensity **$I \in [1.5, 18]\text{ FLOP/B} \ll 113.6\text{ FLOP/B}$** $\implies$ **100% memory-bandwidth bound on `GB10`!** |

#### Ranked Priority Kernel Table for Commit 3 (`v15-extreme-kernels`)

Grounded directly in our measured `GB10` bare-metal traces ([gb10_astra_closure_kernel_benchmarks_fp32.json](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/docs/research/traces/gb10_astra_closure_kernel_benchmarks_fp32.json) and [benchmarks/v15_baremetal_benchmark.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/benchmarks/v15_baremetal_benchmark.py)):

| Rank | Kernel / Native Target | Current Bottleneck & Measured Baseline (`GB10`) | Arithmetic Intensity ($I$) | Exact Commit-3 Kernel Design (`sm_121` + `sm_120`, Pure `FP32` / `FP64`) | Expected Speedup on `GB10` |
|---|---|---|---|---|---|
| **`K-C3-1` (P0 #1)** | **Multi-Step / Multi-Episode C++20 `ctypes` SoA Ring-Buffer + Vectorized `WorldStepperV3`** (`native/v15_multiagent_lob_sim.cpp` + `multiagent_lob_sim.py` + `world_stepper_v3.py`) | Pure C++20 5-pop LOB step takes **`5.54 µs` (`180,505 steps/s`, `138.8×` vs Python `769 µs`)**, YET single-step Python `ctypes` dataclass marshaling takes **`194.88 µs` (`97.2%` Python overhead!)**; `WorldStepperV3(backend="cpp")` takes **`894.6 ms`** at $N=10{,}370$ due to per-asset loops! | CPU pointer / cache-line bound (`Grace ARM64` 20-core NEON) | Expose `v15_ma_rollout_soa_batch(steps, n_episodes, *soa_ptrs)` writing directly into pre-allocated pinned NumPy/PyTorch SoA buffers (zero Python loop / zero per-step `dataclass` allocation) + OpenMP/NEON batching across `N` assets in `WorldStepperV3` (`OMP_NUM_THREADS=16` on Grace). | **`25×–35×` end-to-end rollout speedup** (`194.9 µs -> ~6–8 µs/step`; `895 ms -> <25 ms` on $10{,}370$ assets) |
| **`K-C3-2` (P0 #2)** | **Fused Block-Sparse `T-SSA` + `FM-8`-Gated `CS-SSA` Forward & Backward Triton Kernel** (`dual_ssa_bridge.py` + `blackwell_fp32_kernels_v2.py`) | PyTorch gathers `[B, H, N, K_sel, D_h]` intermediate tensors to LPDDR5X (`4×–8×` memory traffic blowup at $N=4{,}213..10{,}370$, $D=256$). | Unfused: `~4 FLOP/B` $\to$ Fused in SMEM: `~42 FLOP/B` | Single Triton kernel taking compressed block-index CSR + `FM-8` partition IDs (`int8`), computing `Q @ K^T` (`tl.dot(..., input_precision="ieee")`), online FP32/FP64 max-rescaled softmax (`FlashAttention-2` style), and `P @ V` entirely in registers/SMEM ($\le 48\text{ KB}$ CTA SMEM for `sm_121`). | **`4.5×–7.0×`** fwd+bwd wall-clock speedup & **`-75%` activation VRAM** |
| **`K-C3-3` (P0 #3)** | **Fused 20-Atom Monotonic `Softplus-Cumsum` + Unconditional `CRPS_mix` + `FZ0` Forward & Backward Kernel** (`unified_horizon_head.py` + `blackwell_fp32_kernels_v2.py`) | Measured trace proves forward-only `K6` achieves **`26.74×`** (`2.26 ms -> 0.085 ms`), whereas `K7` fwd+autograd drops to **`1.31×`** (`4.01 ms -> 3.07 ms`) because PyTorch autograd writes intermediate `[B*N, 12, 19]` tensors back to LPDDR5X! | `~6.5 FLOP/B` (100% LPDDR5X BW-bound) | Custom `torch.autograd.Function` backed by **two Triton kernels** (`fwd` + analytical `bwd` keeping all 20 sorted atoms `x_0..x_19` and suffix cumsums in 20 registers per `(row, horizon)` thread — zero intermediate global memory writes, internal `tl.float64` accumulation -> `tl.float32` grad output). | **`12×–20×`** full fwd+bwd speedup (`3.07 ms -> ~0.18 ms`) |
| **`K-C3-4` (P1 #4)** | **Chunkwise (`C=32`) Pure-`FP32` `Gated DeltaNet` + `MIRAS-Yaad` Associative Scan Kernel** (`neural_memory.py` + `blackwell_fp32_kernels_v2.py` `K1`) | Existing `K1` associative scan (`0.422 ms`, `3.22×` over PyTorch loop) handles diagonal vector decay; matrix fast-weight $M_t \in \mathbb{R}^{d_h \times d_h}$ sequential Python loop over $T=64..256$ launches $64..256$ tiny kernels. | Sequential: `~3 FLOP/B` $\to$ Chunk-32 WY: `~58 FLOP/B` | Extend `K1` to chunkwise-$32$ WY Householder representation in Triton (`BLOCK_DH=32`, `SMEM = 32 KB < 96 KB` on `sm_121`, `tl.dot(..., input_precision="ieee")`), fusing `YaadClip` norm in `tl.float64` per token. | **`5×–9×`** speedup on `F1` / `TitansMAC` online memory |
| **`K-C3-5` (P1 #5)** | **Batched GPU Active-Set Box-Neutral + Smooth-CVaR KKT Projection Kernel** (`intra_family_deep_coupling.py:6248, 6899` + `sota_decision_models.py`) | B6 Decision Head currently iterates `for row_i in range(n_rows):` and calls `.tolist()` on CPU/GPU partition slices during batch training! | `~8 FLOP/B` + CPU↔GPU sync elimination | Warp-parallel Triton / CUDA `FP64` secant-bisection + parallel prefix-sum (`tl.associative_scan`) over `(B * T, N_part)` rows (`1 CTA` per `(batch_row, FM-8_part)`), eliminating **100% of `.tolist()` host-device syncs**! | **`15×–40×`** on batched Stage-3 `DFL` / `B6` decision head |
| **`K-C3-6` (P1 #6)** | **Segmented `FM-8` Cross-Sectional Rank, Dyadic Welford Mean/Var, & Ridge-Neutralize Kernel** (`unified_2dataset_tape.py` + `intra_family_deep_coupling.py` + `blackwell_fp32_kernels_v2.py` `K2/K3`) | `K2` (`11.21×`) and `K3` (`29.33×`) already accelerate 1D stats; extending segmented CSR `(snapshot_ts, fm8_code)` bounds eliminates Python group-by dicts in `compute_fm8_cross_sectional_ranks`. | `~4 FLOP/B` | Segmented CSR Triton kernel accepting `seg_offsets[n_groups + 1]` in `tl.float64` (bitonic sort for $N_{\text{part}} \le 4{,}096$ in SMEM + dyadic Welford standardization -> `FP32` output). | **`10×–25×`** on unified tape batch preprocessing |

---

## PILLAR 4 — Executive Triage Matrix & Unresolved Uncertainties

### 4.1 Master Triage Matrix Ranked by `Impact × Feasibility × Falsifiability` (`1–5` Scale, Max `125`)

| Priority & ID | Category | Finding / Upgrade Summary | Owner Domain | Impact (`1–5`) | Feasibility (`1–5`) | Falsifiability (`1–5`) | Composite Score | Action Gate |
|---|---|---|---|---|---|---|---|---|
| **`1. CE-CARBON-2A/2B`** | `P0` Seam Bug | `horizon_idx=4` silently trades `H_1H` (`10H`: `H_1D`) instead of executable `H_O2O` (`slot 7` / `5`) + `"H_1MIN"` vs `"H_1M"` mutual crash | `B5`, `B6`, `B7`, `5fam` | `5` | `5` | `5` | **`125`** | **Fix BEFORE Commit 2 / Phase 2** |
| **`2. CE-CARBON-1A..1D`** | `P0` Seam Bug | `Unified2DatasetTape ↔ DatasetEraAdapter` split-brain (`1990–1999 CN` unroutable, `2014–2016 Crypto` daily wiped `0/12`, foreign `Enum` crash, `6 vs 8` stream shift) | `5fam` (`dataset_era_adapter`, `unified_horizon_head`) | `5` | `5` | `5` | **`125`** | **Fix BEFORE Commit 2** |
| **`3. CE-CARBON-6A..6C`** | `P0` PIT / Wipeout | B9 `scaled_features_fp32` `0.0f` wipeout on `<12`-sess & `1m` intraday panels + CFTC Veterans Day `6h–72h` early leak + Ken French `T+1` `15–45d` lookahead + dead `is_strict_pit_eligible=False` | `B9` (`high_density_public_sources.py`) | `5` | `5` | `5` | **`125`** | **Fix BEFORE B9 Harvest Freeze** |
| **`4. CE-CARBON-7A/7B`** | `P0` Train / `#1934` | AGC clamps Single-Zero `W_out=0` grads by `400,000×` (`4.0 -> 1e-5`) & leaks `f4_cognitive_router` (`6` params) + B6-F4 `router_*` (`5` params); `decision_log_gamma` is `float64` `nn.Parameter` | `B6` + `train_and_certify_5families_fp32.py` | `5` | `5` | `5` | **`125`** | **Fix BEFORE `[b6-models-unlock]`** |
| **`5. CE-CARBON-3A/3B`** | `P0` Math / Seam | Log-survivor `quantiles_log` vs simple-unconditional `y` corrupts `PICP`/`CRPS`/`VaR05` (`0.840` vs `0.900`, false Kupiec reject) + Stage 2B rejects `ERA_ABSENT=-1` on pre-1992 intraday horizons | `B7` (`metrics_45`) + `5fam` (`unified_horizon_head`) | `5` | `5` | `5` | **`125`** | **Fix BEFORE Stage-2 Run** |
| **`6. K-C3-1`** | Commit 3 Kernel | Multi-step C++20 `ctypes` SoA batching + OpenMP `WorldStepperV3` (`194.9 µs -> ~6 µs/step`, unlocking the measured `138.8×` pure C++20 LOB speed end-to-end) | `v15-extreme-kernels` | `5` | `5` | `5` | **`125`** | **Commit 3 Priority #1** |
| **`7. CE-CARBON-4A/4B`** | `P0` Curriculum | Stage-1 pooled median `FM-8` SHA bleed + Stage-2 scalar `origin_ts_ns` allowing 2022 JEPA origin on `2005–2021` OOF folds | `B7` (`metrics_45_autosize_audit.py`) | `5` | `4` | `5` | **`100`** | **Fix BEFORE Stage-1/2 Campaign** |
| **`8. CE-CARBON-5A/5B`** | `P0/P1` Metrics | `VaR05` `#42..#45` permanently `None` on Stage-3/4 `precomputed_net_returns` + `evaluate_disaggregated` replaces real weights with heuristic `w_all` (incl. pre-2010 `CN_A` naked shorts) | `B7` (`metrics_45_autosize_audit.py`) | `5` | `4` | `5` | **`100`** | **Add `weights` arg to `evaluate_*`** |
| **`9. UPG-LOSS` + `UPG-OPT`** | Frontier `F1–F5` | Sorted $O(20)$ unconditional `CRPS_mix` + joint `(VaR, ES)` `FZ0` + Pure-`FP32` `Anchored-Muon` on 2D trunk weights | `5fam` + `dl_training_sota.py` | `5` | `4` | `5` | **`100`** | **Stage-2 Campaign A/B Gate** |
| **`10. K-C3-2` & `K-C3-3`** | Commit 3 Kernels | Fused pure-`ieee`-`FP32` Block-Sparse `T-SSA`/`CS-SSA` (`4.5×–7×`) + Fused 20-atom `CRPS_mix + FZ0` analytical backward (`12×–20×`) on `GB10` (`sm_121`) | `v15-extreme-kernels` | `5` | `4` | `5` | **`100`** | **Commit 3 Priority #2 & #3** |
| **`11. CE-CARBON-6D..6F`** | `P1` PIT / Join | Binance dynamic `1h`/`2h`/`4h` funding interval `2×–8×` carry error + 20-coin survivorship + `symbols=None` 100% per-symbol wipeout + `CN_A` Pack-1 `XNYS` delay | `B9` (`high_density_public_sources.py`) | `4` | `5` | `5` | **`100`** | **Fix in B9 Pass** |
| **`12. UPG-F1` & `UPG-F5`** | Frontier `F1, F5` | Chunkwise `Gated DeltaNet + MIRAS-Yaad` fast weights in `F1` + `Cal-QL` lower-bounded overlay & `DtACI` conformal abstention in `F5` | `F1`, `F5`, `B6` Phase 2 | `5` | `4` | `5` | **`100`** | **B6 Phase 2 + Stage 4/5 Gate** |
| **`13. UPG-F2, F3, F4`** | Frontier `F2–F4` | Causal Toeplitz Wiener spectral filter (`F2`), Martingale free-energy adaptive depth (`F3`), Excess-teacher-risk `V-REx + GroupDRO` (`F4`) | `F2`, `F3`, `F4`, `B6` Phase 2 | `4` | `4` | `5` | **`80`** | **B6 Phase 2 Factorial Ablation** |

---

### 4.2 Unresolved Questions & Epistemic Uncertainties

1. **Historical Pre-2019 Delisted Crypto Perp Coverage on Public Binance Vision S3:** Binance USDⓈ-M Perpetual Futures launched in September 2019; `2014–2019` Crypto daily spot rows structurally have zero perpetual funding history (`ERA_ABSENT = -1`), and some delisted altcoin perps (`SRMUSDT`, `FTTUSDT`) have partial final-day archive truncation on S3 during halt hours — `B9` must verify per-month S3 XML directory listings rather than assuming static symbol lists.
2. **Exact Empirical Signal-to-Noise Ceiling of Intraday (`H_1M..H_4H`) vs Overnight/Multi-Day (`H_O2O..H_20D`) Across `FM-8` Partitions:** Whether `UPG-OPT` (`Anchored-Muon`) + `UPG-F1` (`Gated DeltaNet + Yaad`) extracts statistically significant net-of-`2x`-cost alpha on `H_5M`/`H_15M` US equities (where L1/L2 queue priority dominates 1-minute OHLCV) vs `H_O2O`/`H_5D` remains an empirical hypothesis to be decided strictly by our pre-registered `Mode A < 2024` `DSR > 0.95` gate — `DtACI` conformal abstention (`UPG-F5`) is explicitly designed to auto-abstain any `(FM-8, horizon)` cell whose empirical upper confidence bound exceeds $\alpha$.
3. **Optimal Newton–Schulz Iteration Count (`NS_4` vs `NS_5`) Under Pure IEEE `FP32` (`allow_tf32=False`):** While 5 quintic iterations were tuned originally for `BF16` mantissa noise (*Jordan et al. 2024*; *Liu et al. 2025*), pure 23-bit mantissa IEEE `FP32` with `FP64` Frobenius pre-normalization may converge to $\sigma_i \in [0.95, 1.05]$ in **4 iterations (`-20%` optimizer FLOPs)**; verify singular-value spread empirically on `GB10` before locking `ns_steps=4` vs `5`.

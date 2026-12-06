# MARS-TITAN V15 Whole-Codebase Cross-Seam Adversarial Red-Team Audit (Gemini 4 Carbon High)

**Executive Summary:** Independent fresh-context cross-model adversarial auditing across Tier A, Commit 2 Tier B, Commit 3, and all 88 live Parquet files (`v15_clean_data_layer` + `v15_high_density_sources`) uncovered **5 `P0` cross-seam blockers, 4 `P1` high-severity defects, and 3 `P2` precision/throughput defects** that escaped up to 10 passes of single-module unit audits because each module's local assumptions contradicted its neighbor's wire enum, statistical horizon, tri-state mask convention, or real historical Parquet clock domain. Most critically, `PostTrainSFTEngine.step` defaults to `horizon_index=5` (`H_4H` instead of `H_O2O` slot `7` on 12-horizon heads while `HorizonId.H_O2O == 5` silently passes `isinstance(..., int)` into `B5`/`B6`), `ExternalSotaVictoryGate` uses untruncated `Lo (2002)` `q=252` on `T=252` Mode A eval windows (inflating `candidate_sharpe_lo_2x` by **`2.03x` median / `3.54x` realized** over `TournamentRung123Runner`), `B8`/`B6` factor bridges wipe out **100% of `EraTag.STALE_PIT (0)`** carried-forward fundamental factors, `B5` divides default FM-8 budgets by `21` instead of `9` legal partitions (**stranding `57.14%` of gross capacity**), and 9 real Mode A macro/bridge Parquets trigger fail-closed crashes on legitimate `1970-01-01T00:00:00Z` (`0 ns`), pre-1926 (`1871`/`1919`) PIT vintages, and `INT64_MIN` pre-inception clocks.

---

## 1. Audit Scope, Snapshot Receipts & Summary Counts

- **Auditor:** `v15-carbon-full-audit` (Gemini 4 Carbon High — 100% read-only on all code & data)
- **Branch / Base Commit:** `v15-tier-a-foundations` (`HEAD = 2dcc19af792867fcd50b560ff0954c8e0361eeea`)
- **Workspace:** `/home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt`
- **Live Data Layers Audited:** `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/` (`48` Mode A + `6` full-dataset overlay Parquets) and `/home/gpic/.local/state/mars-titan/v15_high_density_sources/` (`34` Mode A Parquets)

| Category | Count | Summary |
| :--- | :---: | :--- |
| **`P0` Critical Cross-Seam Blockers** | **5** | `CARBON-XSEAM-P0-1` .. `P0-5` (silent wrong-horizon training/sizing, `2.03x–3.54x` Sharpe inflation, `100%` `STALE_PIT` factor wipeout, `57.14%` stranded FM-8 gross cap + Chimera codes, live Parquet `0 ns` / pre-1926 / `INT64_MIN` crashes) |
| **`P1` High-Severity Cross-Seam Defects** | **4** | `CARBON-XSEAM-P1-1` .. `P1-4` (Tier A & B8 `#1934` `autocast`/`TF32`/backward bypasses, `Kronos` lookback context pretrain contamination, `PRM` physical-vs-requested turnover blindness + OOF `== cutoff` leak, Mode A `17–18` row ICE BofA credit starvation) |
| **`P2` Precision, Learning & Speedup Defects** | **3** | `CARBON-XSEAM-P2-1` .. `P2-3` (double Rank-Gauss dispersion erasure, `GBDT` `uint64 -> int64` wraparound collision, hot-path `.item()`/`.tolist()` host syncs & Python loops up to `274.6x` slower) |
| **Concurrent Builder Fixes Verified Live** | **4** | Independently caught on earlier snapshots (`frontier_rl` @ `5dd42f35`, `B5` @ `3fc7df54`, `B6` @ `bd17c0b1`) and verified closed/in-progress during parallel Pass-2/Pass-11 remediation (§4) |
| **Implicit Cross-Seam Invariants Mined (`#2295`)** | **10** | Formal universal invariants mined across Tier A / Tier B / Commit 3 (§5: `7` falsified with live counterexamples, `3` proved/verified) |
| **Verified Defenses (Hostile Attacks Passed)** | **10** | Untouched legacy `v12` models, `14/14` Triton `input_precision="ieee"`, Mode A `< 2024-01-01Z` strictness, C++20 SoA `uint64` guard, `F2` `SO(2)` exact norm, Single-Zero `W_out=0` grad flow, `B9` `strict_pit` quarantine (§8) |

---

## 2. `P0` Critical Cross-Seam Findings (All Live-Reproduced)

### `CARBON-XSEAM-P0-1` — Cross-Seam `H_O2O` 10-Slot vs 12-Slot & `HorizonId` `IntEnum` Collision (`5 = H_4H` vs `7 = H_O2O`)

- **Severity:** `P0` (Silent wrong-horizon SFT/DFL optimization & inverted risk sizing)
- **Affected Modules / Commits:**
  - `Commit 3`: [posttrain_sft_rl_engine.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/posttrain_sft_rl_engine.py#L979-L985), [posttrain_sft_rl_engine.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/posttrain_sft_rl_engine.py#L2297-L2350) (`sha256: 57ae34a490438145`, `5,731` L)
  - `Commit 2 Tier B`: [sota_decision_models.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/sota_decision_models.py#L4178-L4228) (`sha256: f23fdc5d6fa568dd`, `15,926` L), [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py#L7600-L7625) (`sha256: db01ab3d8e5946e2`, `8,639` L)
  - `Tier A`: [types.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/types.py#L184-L210) (`sha256: 74d305899b005332`), [horizon_labels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/horizon_labels.py#L118-L168) (`sha256: 329f3507c8cf7efd`), [unified_horizon_head.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/unified_horizon_head.py#L505-L520) (`sha256: 68889b6f3f7e3852`)
- **Root Cause:**
  1. `UnifiedHorizonHeadConfig` defaults to `n_horizons=10` (`slot 5 = H_O2O`), whereas V15 Stage 2B (`metrics_45_autosize_audit.py:44`), `B6` `12H×19Q+ruin` family heads, and `external_sota_rivals_suite.py:222` (`H_O2O_HORIZON_SLOT = 7`) operate on the canonical **12-horizon superset** (`('H_1MIN', 'H_5M', 'H_15M', 'H_30M', 'H_1H', 'H_4H', 'H_1D', 'H_O2O', 'H_1W', 'H_1MTH', 'H_3MTH', 'H_1Y')`), where **slot `5` is `H_4H` (4-hour intraday)** and **`H_O2O` is slot `7`**.
  2. `PostTrainSFTEngine.step` ([posttrain_sft_rl_engine.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/posttrain_sft_rl_engine.py#L2305)) hardcodes `horizon_index: int = 5` instead of `horizon_index: int | None = None` resolved via `horizon_output.horizon_names.index("H_O2O")`. On any 12-horizon Stage-2B head, default Stage-3 SFT/CAGrad/ConfTr trains `H_4H` quantiles against `H_O2O` overnight returns (and in pre-1992 `dataset_1926`, `H_4H` is `[ERA_ABSENT] = -1`).
  3. Because `HorizonId` subclasses Python `IntEnum` (`isinstance(HorizonId.H_O2O, int) == True`, `int(HorizonId.H_O2O) == 5`), passing typed `horizon_idx=HorizonId.H_O2O` into `DistributionalSpectralKellyHead.forward_from_horizon_output` (`sota_decision_models.py:4211`) or `V15IntraFamilyCoupling._resolve_horizon_output_index` (`intra_family_deep_coupling.py:7618`) bypasses `horizon_idx is None` name resolution and silently indexes slot `5` (`H_4H`) on 12-horizon outputs.
- **Live-Executed Repro Command & Raw Output:**
  ```bash
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=/home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src \
    /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python -c '
  import inspect, torch
  from dataclasses import replace
  from mars_titan.v15.contracts.types import HorizonId
  from mars_titan.v15.families.unified_horizon_head import UnifiedHorizonHead, UnifiedHorizonHeadConfig
  from mars_titan.v15.tier_b.sota_decision_models import V15SotaDecisionStack
  from mars_titan.v15.tier_b.intra_family_deep_coupling import V15IntraFamilyCoupling
  from mars_titan.v15.tier_b.posttrain_sft_rl_engine import PostTrainSFTEngine

  def_h = inspect.signature(PostTrainSFTEngine.step).parameters["horizon_index"].default
  uhead12 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=12))
  hout = uhead12(torch.zeros(1, 4, 16, dtype=torch.float32))
  q_mod = hout.quantiles_log.clone()
  q_mod[:, 0, 5, :] = -0.45 + torch.linspace(-0.20, -0.05, 19)
  q_mod[:, 0, 7, :] = +0.15 + torch.linspace(+0.05, +0.25, 19)
  hout2 = replace(hout, quantiles_log=q_mod)
  print("PostTrainSFTEngine.step default horizon_index:", def_h, "->", hout2.horizon_names[def_h])
  kelly = [m for m in V15SotaDecisionStack().modules() if hasattr(m, "forward_from_horizon_output")][0]
  k_none = kelly.forward_from_horizon_output(hout2, torch.full((1, 4), 0.2), horizon_idx=None)
  k_enum = kelly.forward_from_horizon_output(hout2, torch.full((1, 4), 0.2), horizon_idx=HorizonId.H_O2O)
  print("Kelly dist_var None:", f"{k_none.dist_variance[0,0].item():.6e}", "vs HorizonId.H_O2O:", f"{k_enum.dist_variance[0,0].item():.6e}")
  print("B6 resolve(12H): None ->", V15IntraFamilyCoupling._resolve_horizon_output_index(hout2, None),
        "| HorizonId.H_O2O ->", V15IntraFamilyCoupling._resolve_horizon_output_index(hout2, HorizonId.H_O2O))
  '
  ```
  ```text
  PostTrainSFTEngine.step default horizon_index: 5 -> H_4H
  Kelly dist_var None: 1.525048e-02 vs HorizonId.H_O2O: 2.333747e-03
  B6 resolve(12H): None -> 7 | HorizonId.H_O2O -> 5
  ```
- **Quantified Impact:** `100%` silent wrong-horizon misrouting (`H_4H` substituted for `H_O2O`, `6.53x` variance distortion in repro above) whenever `PostTrainSFTEngine.step` uses its default argument on 12-horizon heads or any caller passes `HorizonId` instead of `HorizonSlot12` / `str`.
- **Minimal Surgical Fix:** Change `PostTrainSFTEngine.step` default to `horizon_index: int | str | None = None` resolving `"H_O2O"` via `output.horizon_names.index("H_O2O")`, and explicitly reject `isinstance(horizon_idx, HorizonId)` (or map `HorizonId` through `output.horizon_names` / `HORIZON_ID_TO_SLOT12` when `n_horizons == 12`) in `B5`, `B6`, and `PostTrainSFTEngine`.

---

### `CARBON-XSEAM-P0-2` — Cross-Seam `Lo (2002)` Annualized Sharpe `2.03x` Median (`3.54x` Realized) Inflation on Canonical `T=252` Eval Windows in `ExternalSotaVictoryGate` vs `TournamentRung123Runner`

- **Severity:** `P0` (Statistical certification distortion & `2x–3.5x` cross-runner metric contradiction)
- **Affected Modules / Commits:**
  - `Commit 3`: [external_sota_rivals_suite.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/external_sota_rivals_suite.py#L5568-L5576) (`sha256: 7d83e57b195097e2`, `6,115` L) vs [tournament_rung123_runner.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/tournament_rung123_runner.py#L5604-L5610) (`sha256: 3a087424a32a8121`, `7,012` L)
  - `Tier A`: [certification_v15.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/stats/certification_v15.py#L301-L387) (`sha256: fac0ceaa05fc4159`, `2,799` L)
- **Root Cause:** `TournamentRung123Runner` extracts `lo_2002_sharpe(r, q=ppy).sharpe_lo_hac` (Bartlett-kernel Newey-West HAC with Andrews lag $L = \lfloor 4(T/100)^{2/9}\rfloor = 4$). In contrast, `ExternalSotaVictoryGate.evaluate` ([external_sota_rivals_suite.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/external_sota_rivals_suite.py#L5570-L5573)) prefers untruncated `lo_res.sharpe_lo` with `q = 252`. On the canonical `ShiftedH1YCalendar` Mode A eval window (`T = 252` sessions, `horizon_labels.py:15`), sample demeaning enforces the algebraic identity $1 + 2\sum_{k=1}^{T-1}\hat{\rho}_k \equiv -\frac{1}{T}\sum_t z_t^2 \approx 0$ (with $\hat{\rho}_k = \frac{1}{T-k}\sum \tilde{r}_t \tilde{r}_{t-k}/\hat{\sigma}^2$), collapsing the untruncated Lo variance multiplier from $1.0$ to $\mathbb{E}[D_{\text{Lo}}(252)] \approx 1/3$ (and frequently $< 0.1$ or negative!). Whenever $D_{\text{Lo}}(252) > 0$, `sharpe_lo` divides by $\sqrt{D_{\text{Lo}}(252)}$, inflating the reported `candidate_sharpe_lo_2x` by `2x–4x` on pure i.i.d. noise.
- **Live-Executed Repro Command & Raw Output:**
  ```bash
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=/home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src \
    /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python -c '
  import statistics, numpy as np
  from mars_titan.v15.contracts.types import DataMode
  from mars_titan.v15.stats.certification_v15 import lo_2002_sharpe
  from mars_titan.v15.tier_b.external_sota_rivals_suite import (
      ExternalSotaVictoryGate, ExternalSotaVictoryGateConfig,
      CandidateSeriesInput, ExternalRivalSeriesInput, CANONICAL_EXTERNAL_RIVAL_IDS,
  )
  rng = np.random.default_rng(2026)
  ratios_lo, ratios_hac = [], []
  for _ in range(500):
      r = rng.normal(0.0008, 0.01, size=252)
      res = lo_2002_sharpe(r, q=252)
      if abs(res.sharpe_naive) > 0.2:
          ratios_lo.append(res.sharpe_lo / res.sharpe_naive)
          ratios_hac.append(res.sharpe_lo_hac / res.sharpe_naive)
  r_c = rng.normal(0.0010, 0.01, size=252)
  ts_252 = np.arange(1_600_000_000_000_000_000, 1_600_000_000_000_000_000 + 252*86_400_000_000_000, 86_400_000_000_000, dtype=np.int64)
  cand = CandidateSeriesInput("F5_test", "F5", net_returns_2x=r_c, crps_mix_by_session=np.full(252, 0.01))
  rivals = [ExternalRivalSeriesInput(rid, net_returns_2x=r_c - 0.0005, crps_mix_by_session=np.full(252, 0.02)) for rid in CANONICAL_EXTERNAL_RIVAL_IDS]
  v = ExternalSotaVictoryGate(ExternalSotaVictoryGateConfig(n_bootstrap=100, mcs_replicates=100)).evaluate(cand, rivals, data_mode=DataMode.MODE_A_PRE2024, timestamps_ns=ts_252)
  lo_chk = lo_2002_sharpe(r_c, q=252)
  print(f"500 iid trials: median(sharpe_lo/naive)={statistics.median(ratios_lo):.4f}x | median(sharpe_lo_hac/naive)={statistics.median(ratios_hac):.4f}x")
  print(f"Verdict cand_sr_2x={v.candidate_sharpe_2x:.4f}, cand_sr_lo_2x={v.candidate_sharpe_lo_2x:.4f} vs Rung123 sharpe_lo_hac={lo_chk.sharpe_lo_hac:.4f} ({v.candidate_sharpe_lo_2x/lo_chk.sharpe_lo_hac:.3f}x!)")
  '
  ```
  ```text
  500 iid trials: median(sharpe_lo/naive)=2.0275x | median(sharpe_lo_hac/naive)=1.0124x
  Verdict cand_sr_2x=2.6306, cand_sr_lo_2x=8.2448 vs Rung123 sharpe_lo_hac=2.3310 (3.537x!)
  ```
- **Quantified Impact:** `2.03x` median (`+102.8%`) and `3.537x` (`8.2448` vs `2.3310`) realized Sharpe inflation on canonical 252-day evaluation windows.
- **Minimal Surgical Fix:** In [external_sota_rivals_suite.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/external_sota_rivals_suite.py#L5570-L5575), select `lo_res.sharpe_lo_hac` as the primary autocorrelation-adjusted Sharpe (matching `tournament_rung123_runner.py:5604-5608`), or disallow untruncated `sharpe_lo` whenever `q > n_obs // 5`.

---

### `CARBON-XSEAM-P0-3` — Cross-Seam Tri-State `EraTag.STALE_PIT == 0` Wipeout Across `B8 FactorConditionedProjectionBridge` & `B6 apply_v15_optional_factor_bridge`

- **Severity:** `P0` (`100%` feature/gradient blackout of carried-forward PIT fundamental & macro factors)
- **Affected Modules / Commits:**
  - `Commit 2 Tier B`: [factors_technical_indices_analytics.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/factors_technical_indices_analytics.py#L6431-L6452) (`sha256: 0e8c4cf9e7ee17ab`, `6,483` L), [intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py#L563-L570) (`sha256: db01ab3d8e5946e2`, `8,639` L)
  - `Tier A`: [types.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/types.py#L159-L165) (`sha256: 74d305899b005332`)
- **Root Cause:** V15 `EraTag` defines `ERA_ABSENT = -1`, `STALE_PIT = 0` (valid causal PIT observation carried forward within TTL between filings/releases — explicitly emitted as `PRESENCE_STALE_PIT = 0` across `factors_technical_indices_analytics.py:171, 3211, 4395` and `high_density_public_sources.py:3745`), and `FRESH = +1`. Every upstream purifier/adapter (`all_sources_signal_purifier.py:2144`, `dataset_era_adapter.py:1073`, `candle_image_denoised_signals.py:1103`) treats `presence != ERA_ABSENT` (`>= 0`) as active. However:
  1. `FactorConditionedProjectionBridge.forward` ([factors_technical_indices_analytics.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/factors_technical_indices_analytics.py#L6444)) computes `active = factor_presence_i8.to(device=factor_features.device) > 0`, treating `STALE_PIT == 0` identically to `ERA_ABSENT == -1` (zeroing 100% of quarterly/monthly fundamental factor features on ~62 of 63 trading days per quarter!) and failing to validate values lie in `{-1, 0, +1}`.
  2. `apply_v15_optional_factor_bridge` ([intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py#L564-L568)) converts any non-`int8` integer `factor_mask` (e.g. `int16`/`int64` `EraTag`) via `(factor_mask > 0).to(dtype=torch.int8)`, collapsing both `-1` (`ERA_ABSENT`) and `0` (`STALE_PIT`) to `0`.
- **Live-Executed Repro Command & Raw Output:**
  ```bash
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=/home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src \
    /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python -c '
  import torch
  from mars_titan.v15.contracts.types import EraTag
  from mars_titan.v15.tier_b.factors_technical_indices_analytics import FactorConditionedProjectionBridge, FactorProjectionBridgeConfig
  from mars_titan.v15.tier_b.intra_family_deep_coupling import apply_v15_optional_factor_bridge
  bridge = FactorConditionedProjectionBridge(FactorProjectionBridgeConfig(hidden_dim=8, factor_dim=4))
  with torch.no_grad(): bridge.w_out.weight.fill_(0.25)
  h0 = torch.ones(2, 3, 8, dtype=torch.float32); ff = torch.full((2, 3, 4), 2.5, dtype=torch.float32)
  out_stale = bridge(h0, ff, factor_presence_i8=torch.full((2, 3, 4), int(EraTag.STALE_PIT), dtype=torch.int8))
  out_fresh = bridge(h0, ff, factor_presence_i8=torch.full((2, 3, 4), int(EraTag.FRESH), dtype=torch.int8))
  out_b6 = apply_v15_optional_factor_bridge(h0, bridge, ff, factor_mask=torch.full((2, 3, 4), int(EraTag.STALE_PIT), dtype=torch.int16))
  print(f"B8 STALE_PIT(0) max|delta|={(out_stale - h0).abs().max().item():.6e} | B6 int16 STALE_PIT(0) max|delta|={(out_b6 - h0).abs().max().item():.6e} | FRESH(+1) max|delta|={(out_fresh - h0).abs().max().item():.6e}")
  '
  ```
  ```text
  B8 STALE_PIT(0) max|delta|=0.000000e+00 | B6 int16 STALE_PIT(0) max|delta|=0.000000e+00 | FRESH(+1) max|delta|=1.948126e+00
  ```
- **Quantified Impact:** `100.0%` loss of `STALE_PIT (0)` factor conditioning (`delta == 0.000e+00`, `grad == 0.0`) across ~98% of daily bars for quarterly fundamental factors and ~95% of daily bars for monthly macro factors.
- **Minimal Surgical Fix:** Validate `factor_presence_i8` lies strictly in `{-1, 0, +1}` (when integer) or `bool`; set `active = factor_presence_i8 >= 0` (`!= EraTag.ERA_ABSENT`), optionally feeding separate `(is_fresh, is_stale)` indicators into `in_norm_w` (or weighting `pres_ind64` as `1.0` on `FRESH`, `0.5` on `STALE_PIT`, `0.0` on `ERA_ABSENT`); in `apply_v15_optional_factor_bridge`, preserve signed tri-state values when casting `int16`/`int32`/`int64 -> int8` (only converting `torch.bool` via `torch.where(mask, 1, -1).to(torch.int8)`).

---

### `CARBON-XSEAM-P0-4` — Cross-Seam `FM-8` Universe Mismatch (`21` vs `9` Legal Partitions): `B5` Strands `57.14%` of Gross Capacity & Accepts Illegal Chimera Codes Alongside `DatasetEraAdapter`

- **Severity:** `P0` (`57.14%` permanent portfolio under-investment under default explicit FM-8 partitioning + cross-seam Chimera code crashes)
- **Affected Modules / Commits:**
  - `Commit 2 Tier B`: [sota_decision_models.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/sota_decision_models.py#L260-L265), [sota_decision_models.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/sota_decision_models.py#L5225-L5284) (`sha256: f23fdc5d6fa568dd`)
  - `Tier A`: [dataset_era_adapter.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/dataset_era_adapter.py#L542-L560) (`sha256: 9d152cf2e7682b69`)
- **Root Cause:** Across `B1`, `B2`, `B4`, `B6`, `B7`, `B8`, `3A`, `3C`, `posttrain`, `frontier_rl`, `rivals`, and `rung123`, the legal `FM-8` universe is the closed **9-partition** set `LEGAL_FM8_PARTITION_IDS = {17, 18, 22, 23, 35, 38, 39, 52, 53}`. Yet:
  1. `sota_decision_models.py:5225` defines `_CANONICAL_FM8_PARTITION_SLOTS = len(_VALID_MARKET_VALUES) * len(_VALID_INSTRUMENT_VALUES) = 3 * 7 = 21` and divides `total_gross_cap / 21` (`0.047619` per partition instead of `1/9 = 0.111111`), stranding `12/21 = 57.1429%` of capital in 12 impossible Cartesian combinations (e.g., `CN_A + CRYPTO_PERP = 37`, `US_EQ + SINGLE_STOCK_CN = 19`).
  2. Both `sota_decision_models.py:fm8_partition_code` and `dataset_era_adapter.py:compute_fm8_partition_ids` accept all 12 illegal Chimera `(MarketId, InstrumentType)` pairs without raising, producing partition codes (`37`, `19`, `50`, ...) that crash downstream `B2`/`B6`/`B7`/`B8`/`RL` validators with `ILLEGAL_FM8_PARTITION_ID`.
- **Live-Executed Repro Command & Raw Output:**
  ```bash
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=/home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src \
    /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python -c '
  import torch
  from mars_titan.v15.contracts.types import MarketId, InstrumentType
  from mars_titan.v15.tier_b.sota_decision_models import _resolve_asset_partition_groups, _resolve_partition_gross_budgets, fm8_partition_code
  from mars_titan.v15.families.dataset_era_adapter import compute_fm8_partition_ids
  from mars_titan.v15.tier_b.intra_family_deep_coupling import LEGAL_FM8_PARTITION_IDS
  all9_pg = _resolve_asset_partition_groups(9, asset_partition_ids=sorted(LEGAL_FM8_PARTITION_IDS))
  all9_budgets = _resolve_partition_gross_budgets(all9_pg, total_gross_cap=1.0, explicit_partitioning=True)
  c_b5 = fm8_partition_code(MarketId.CN_A, InstrumentType.CRYPTO_PERP)
  c_dea = compute_fm8_partition_ids(torch.tensor([int(MarketId.CN_A)]), torch.tensor([int(InstrumentType.CRYPTO_PERP)])).item()
  print(f"each={all9_budgets[0]:.6f}, sum_all_9_legal={sum(all9_budgets):.6f}, stranded={1.0 - sum(all9_budgets):.4%} | Chimera(CN_A,CRYPTO_PERP): B5={c_b5}, DEA={c_dea}, legal={c_b5 in LEGAL_FM8_PARTITION_IDS}")
  '
  ```
  ```text
  each=0.047619, sum_all_9_legal=0.428571, stranded=57.1429% | Chimera(CN_A,CRYPTO_PERP): B5=37, DEA=37, legal=False
  ```
- **Quantified Impact:** Even when all 9 legal global `FM-8` partitions are simultaneously active at maximum cap, total portfolio gross exposure cannot exceed `0.428571` (`57.14%` gross cap starvation, ~`2.33x` suppression of unlevered returns before target-vol scaling).
- **Minimal Surgical Fix:** Set `_CANONICAL_FM8_PARTITION_SLOTS = len(LEGAL_FM8_PARTITION_IDS)` (`= 9`) and enforce membership in `LEGAL_FM8_PARTITION_IDS` inside `sota_decision_models.py:fm8_partition_code` and `dataset_era_adapter.py:compute_fm8_partition_ids`.

---

### `CARBON-XSEAM-P0-5` — Live Data Layer vs Timestamp Validators Seam Crashes on Real `1970-01-01T00:00:00Z` (`0 ns`), Pre-1926 Macro Vintages (`1871` Shiller / `1919` INDPRO), & `INT64_MIN` Bridge Columns

- **Severity:** `P0` (Hard runtime `ValueError` crashes when feeding real Mode A Parquet columns into V15 contracts/validators)
- **Affected Modules / Commits:**
  - `Live Data`: `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/modeA_pre2024/macro_shiller/shiller_ie_data_pit4m.parquet`, `macro_fred/{CPIAUCSL,INDPRO,PAYEMS,PCEPILFE,UNRATE}.parquet`, `macro_wb/wb_gold_monthly.parquet`, `/home/gpic/.local/state/mars-titan/v15_high_density_sources/modeA_pre2024/pack1_fred/cross_market_fx_stress_bridge.parquet`
  - `Tier A`: [types.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/contracts/types.py#L510-L518) (`sha256: 74d305899b005332`), [zero_noise_purifier.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/zero_noise_purifier.py#L341-L344) (`sha256: e0f1809dde9c3723`)
  - `Commit 2 Tier B`: [unified_2dataset_tape.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/unified_2dataset_tape.py#L711-L763) (`sha256: 8698c5e4015b0c2b`), [gbdt_neural_residual.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/gbdt_neural_residual.py#L1566) (`sha256: 6271a3d7d4250671`), [all_sources_signal_purifier.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/all_sources_signal_purifier.py#L528-L563) (`sha256: bca7a14f474050dd`)
  - `Commit 3`: [external_sota_rivals_suite.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/external_sota_rivals_suite.py#L724-L760) (`sha256: 7d83e57b195097e2`)
- **Root Cause:**
  1. **`0 ns` (`1970-01-01T00:00:00Z`) false-sentinel rejection:** **7 real Mode A Parquets** (`CPIAUCSL`, `INDPRO`, `PAYEMS`, `PCEPILFE`, `UNRATE`, `wb_gold_monthly`, `shiller_ie_data_pit4m`) contain legitimate `1970-01-01T00:00:00Z` timestamps (`obs_ts_ns == 0`, plus `shiller_ie_data_pit4m` `avail_market_ts_ns == 0`), yet `external_sota_rivals_suite.py:_validate_timestamps_ns`, `gbdt_neural_residual.py:1566`, and `forbid_zero_sentinel=True` callers in `unified_2dataset_tape.py` unconditionally reject `ts == 0` alongside `INT64_MIN`.
  2. **Pre-1926 (`1871..1925`) PIT macro history rejection:** `shiller_ie_data_pit4m.parquet` (`660` rows `1871-01..1925-12`) and `INDPRO.parquet` (`84` rows `1919-01..1925-12`) contain valid pre-1926 `obs_ts_ns`, `period_end_ts_ns`, and `avail_ts_ns` required for trailing macro lookbacks at the `1926-01-02` equity start, yet `DataVintage.__post_init__` (`types.py:510-515`), `TypedScalarField` (`types.py:669`), and `unified_2dataset_tape.py:724` enforce `>= EARLIEST_VALID_TS_NS` (`1926-01-01Z`) without `allow_pre_1926=True` on `period_end_ts_ns` / `public_available_ts_ns`.
  3. **`INT64_MIN` (`NaT`) in `cross_market_fx_stress_bridge.parquet`:** `12,197` pre-2003 rows of `p1_fed_net_liq_bn__avail_ts_ns` (and 14 peer `__avail_ts_ns` columns) store `INT64_MIN` (`-9223372036854775808`), crashing `validate_pit_timestamps_ns` if passed unmasked.
- **Live-Executed Repro Command & Raw Output:**
  ```bash
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=/home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src \
    /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python -c '
  import pyarrow.parquet as pq
  from mars_titan.v15.contracts.types import DataMode, DataVintage, TimestampPrecision
  from mars_titan.v15.tier_b.external_sota_rivals_suite import _validate_timestamps_ns
  from mars_titan.v15.tier_b.all_sources_signal_purifier import validate_pit_timestamps_ns
  sh = pq.read_table("/home/gpic/.local/state/mars-titan/v15_clean_data_layer/modeA_pre2024/macro_shiller/shiller_ie_data_pit4m.parquet")
  avm = sh["avail_market_ts_ns"].to_numpy(); avm_26 = avm[avm >= -1_388_534_400_000_000_000]
  br = pq.read_table("/home/gpic/.local/state/mars-titan/v15_high_density_sources/modeA_pre2024/pack1_fred/cross_market_fx_stress_bridge.parquet")
  for lbl, fn in [
      ("rivals._validate_timestamps_ns(shiller>=1926)", lambda: _validate_timestamps_ns(avm_26.reshape(1,-1), batch_size=1, time_len=avm_26.size, data_mode=DataMode.MODE_A_PRE2024)),
      ("DataVintage(shiller_1871_row0)", lambda: DataVintage(int(sh["period_end_ts_ns"][0].as_py()), int(sh["avail_ts_ns"][0].as_py()), int(sh["avail_ts_ns"][0].as_py()), 0, int(sh["retrieved_at_ts_ns"][0].as_py()), 0, "0"*64, "0"*64, DataMode.MODE_A_PRE2024, TimestampPrecision.SECOND)),
      ("purifier.validate_pit_timestamps_ns(bridge_avail)", lambda: validate_pit_timestamps_ns(br["p1_fed_net_liq_bn__avail_ts_ns"].to_numpy())),
  ]:
      try: fn()
      except Exception as e: print(f"{lbl} -> {type(e).__name__}: {e}")
  '
  ```
  ```text
  rivals._validate_timestamps_ns(shiller>=1926) -> ValueError: timestamps_ns contains forbidden sentinel (0 or INT64_MIN)
  DataVintage(shiller_1871_row0) -> ValueError: period_end_ts_ns=-3121459260000000000 precedes EARLIEST_VALID_TS_NS (-1388534400000000000)
  purifier.validate_pit_timestamps_ns(bridge_avail) -> ValueError: timestamps_ns contains forbidden INT64_MIN / NaT sentinel
  ```
- **Quantified Impact:** `100%` deterministic ingestion failure on full-century (`1926–2023`) macro/equity alignment whenever `1970-01-01Z` (`0 ns`) or pre-1926 `INDPRO`/`Shiller` vintages are wrapped in `DataVintage` or passed to `rivals`/`gbdt`/`tape` validators.
- **Minimal Surgical Fix:** Reserve ONLY `INT64_MIN` (`-(1 << 63)`) and `PADDING_TS_NS` as forbidden sentinels (`0 ns = 1970-01-01T00:00:00Z` is a valid UTC timestamp; only reject all-zero arrays when `n >= 2` and non-strictly-increasing); allow `allow_pre_1926=True` (bounded by e.g. `1850-01-01Z`) on `period_end_ts_ns`, `public_available_ts_ns`, and `historical_arrival_ts_ns` while keeping `decision_ts_ns >= EARLIEST_VALID_TS_NS`; and pass `availability_mask` into `validate_pit_timestamps_ns` to skip `ERA_ABSENT` (`INT64_MIN`) cells.

---

## 3. `P1` High-Severity & `P2` Precision/Throughput Findings

### `CARBON-XSEAM-P1-1` — Whole-Codebase `#1934` Pure IEEE `FP32` Enforcement Gaps in Tier A (`dataset_era_adapter.py`) & Tier B (`FactorConditionedProjectionBridge`)

- **Severity:** `P1` (`#1934` pure IEEE `FP32` invariant bypass in forward & backward passes)
- **Affected Modules / Commits:**
  - `Tier A`: [dataset_era_adapter.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/dataset_era_adapter.py#L313-L318) (`sha256: 9d152cf2e7682b69`), imported by [unified_horizon_head.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/unified_horizon_head.py#L799-L802) (`sha256: 68889b6f3f7e3852`) and [adapter_registry.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/adapter_registry.py#L5722-L5789) (`sha256: 223588e5d1996c7a`)
  - `Commit 2 Tier B`: [factors_technical_indices_analytics.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/factors_technical_indices_analytics.py#L6315-L6483) (`sha256: 0e8c4cf9e7ee17ab`)
- **Root Cause:**
  1. `FactorConditionedProjectionBridge` claims `"Pure IEEE FP32 Parameters (ZERO BF16/FP16/FP8/TF32/autocast)"` (`L6315`), yet `forward()` (`L6371-6483`) never checks `torch.is_autocast_enabled`, `allow_tf32`, `get_float32_matmul_precision()`, `named_buffers()`, or `.backward()`. Under `torch.amp.autocast("cpu", dtype=torch.bfloat16)`, `nn.functional.linear(x_norm, fc1_w, fc1_b)` (`L6472`) and `nn.functional.linear(h_norm, w_out_w)` (`L6478`) silently execute in **BFloat16**!
  2. Tier A `_assert_no_autocast_active` (`dataset_era_adapter.py:313`) checks only `is_autocast_enabled("cuda" | "cpu")`, ignoring `cuda.matmul.allow_tf32=True` (10-bit mantissa TF32 truncation on `GB10` / `RTX PRO 6000`), `cudnn.allow_tf32=True`, `get_float32_matmul_precision() != "highest"`, `get_default_dtype() == torch.float16`, `named_buffers()`, and `.backward()` under `autocast`.
- **Live-Executed Repro Command & Raw Output:**
  ```bash
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=/home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src \
    /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python -c '
  import torch
  from mars_titan.v15.contracts.types import EraTag
  from mars_titan.v15.families.dataset_era_adapter import _assert_no_autocast_active
  from mars_titan.v15.tier_b.factors_technical_indices_analytics import FactorConditionedProjectionBridge, FactorProjectionBridgeConfig
  br = FactorConditionedProjectionBridge(FactorProjectionBridgeConfig(hidden_dim=8, factor_dim=4))
  with torch.no_grad(): br.w_out.weight.fill_(0.25)
  h0 = torch.ones(2, 3, 8); ff = torch.full((2, 3, 4), 2.5, requires_grad=True); pm = torch.full((2, 3, 4), int(EraTag.FRESH), dtype=torch.int8)
  ref = br(h0, ff, factor_presence_i8=pm)
  with torch.amp.autocast("cpu", dtype=torch.bfloat16):
      ac = br(h0, ff, factor_presence_i8=pm)
  torch.set_float32_matmul_precision("medium"); torch.backends.cuda.matmul.allow_tf32 = True
  _assert_no_autocast_active("UnifiedHorizonHead.forward")
  print(f"B8 autocast(bf16) silent err={(ac - ref).abs().max().item():.6e} | TierA allow_tf32=True+medium -> NO RAISE")
  '
  ```
  ```text
  B8 autocast(bf16) silent err=2.813339e-03 | TierA allow_tf32=True+medium -> NO RAISE
  ```
- **Quantified Impact:** `2.81e-3` BFloat16 truncation inside `FactorConditionedProjectionBridge` and up to `~1.38e-2` TF32 GEMM truncation across `UnifiedHorizonHead` / `DatasetEraAdapter` without raising.
- **Minimal Surgical Fix:** Unify a single shared `assert_strict_ieee_fp32_runtime(..., attach_backward_guard=True)` helper across Tier A (`dataset_era_adapter.py`) and Tier B (`FactorConditionedProjectionBridge`, `B6`) checking `autocast` (all devices), `matmul.allow_tf32=False`, `cudnn.allow_tf32=False`, `get_float32_matmul_precision() == "highest"`, `get_default_dtype() in (float32, float64)`, `named_parameters()`, `named_buffers()`, and autograd `.backward()`.

---

### `CARBON-XSEAM-P1-2` — `KronosQuarantineGuard` Lookback Context-Window Pretrain Corpus Contamination (`<= 2024-06-30`) in Mode B

- **Severity:** `P1` (Pretraining memorization leak into early post-`2024-07-01Z` Mode B benchmark evaluations)
- **Affected Modules / Commits:**
  - `Commit 3`: [external_sota_rivals_suite.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/external_sota_rivals_suite.py#L4080-L4120), [external_sota_rivals_suite.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/external_sota_rivals_suite.py#L5510-L5525) (`sha256: 7d83e57b195097e2`) vs `Commit 2 Tier B` [metrics_45_autosize_audit.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/metrics_45_autosize_audit.py#L5154-L5167) (`sha256: dcc1c8d33629bd62`)
- **Root Cause:** `NeoQuasar/Kronos` (`arXiv:2508.02739`) pretrained on NASDAQ & SSE OHLCV through `2024-06-30` with a `512`-bar lookback context window. `KronosQuarantineGuard` defaults `require_clean_context_window: bool = False` (`L4085`), and `ExternalSotaVictoryGate.evaluate` never supplies `context_window_start_ts_ns`. Evaluating `EXT-KRONOS` on `2024-07-01T00:00:00Z` feeds up to `512` trailing daily bars (`2022-06 .. 2024-06-28`) that lie **100% inside Kronos's pretraining corpus** while emitting `KronosQuarantineReceipt(permitted=True)`.
- **Live-Executed Repro Command & Raw Output:**
  ```bash
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=/home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src \
    /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python -c '
  import numpy as np
  from mars_titan.v15.contracts.types import DataMode
  from mars_titan.v15.tier_b.external_sota_rivals_suite import KronosQuarantineGuard
  kg = KronosQuarantineGuard()
  r1 = kg.check_timestamps(np.array([1_719_792_000_000_000]), data_mode=DataMode.MODE_B_LIVE_T0)
  r2 = kg.check_timestamps(np.array([1_719_792_000_000_000]), data_mode=DataMode.MODE_B_LIVE_T0, context_window_start_ts_ns=1_688_169_600_000_000_000)
  print(f"default permitted={r1.permitted} | with 2023-07-01 context permitted={r2.permitted} (require_clean_context_window={kg.require_clean_context_window})")
  '
  ```
  ```text
  default permitted=True | with 2023-07-01 context permitted=True (require_clean_context_window=False)
  ```
- **Quantified Impact:** Up to `511 / 512` (`99.8%`) of Kronos's input context tokens on `2024-07-01Z` come from in-corpus pretraining candles unless explicitly flagged or quarantined.
- **Minimal Surgical Fix:** Either default `require_clean_context_window: bool = True` for strict zero-overlap Mode B certification or emit an explicit `context_overlaps_pretrain: bool = True` taint flag in `KronosQuarantineReceipt` whenever `context_window_start_ts_ns is None` or `<= KRONOS_PRETRAIN_CUTOFF_INCLUSIVE_TS_NS`.

---

### `CARBON-XSEAM-P1-3` — RL `VerifiableFinancialPRM` Physical-vs-Requested Turnover Blindness (`0.0` Turnover on `$5M` Rebalance!) & OOF Maturity Off-by-One (`label_matured_ts_ns == cutoff_ts_ns`)

- **Severity:** `P1` (RL reward-hacking exploit in Stage-4 `F5` execution overlay + boundary lookahead leak)
- **Affected Module / Commit:** `Commit 3` [frontier_rl_selfplay_prm.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/frontier_rl_selfplay_prm.py#L1391-L1396), [frontier_rl_selfplay_prm.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/frontier_rl_selfplay_prm.py#L2705-L2720) (`sha256: a1dfbdf670bc3a5a`, `6,099` L)
- **Root Cause:**
  1. `VerifiableFinancialPRM.score_trajectory` (`L2706-2708`) measures turnover as `dw_cur = w_req - w_prev` (change in *requested* target weights) instead of physical post-drift traded notional `|out_exec_qty_micro[t] * open_px_i64[t]| / nav_t` from C++20 `WorldStepperV3SoA`! Holding constant `w_req = [0.5, -0.5]` across a `+50% / -50%` return step causes `WorldStepperV3SoA` to physically trade `-100,000,000` shares (`$5,000,000` notional = `33.3%` of NAV) to rebalance back to `-0.5`, yet `PRM` scores **`step_turnover[1] = 0.0`** (zero turnover/churn penalty!). Conversely, changing `w_req` on a `TRAD_BIT_HALTED` asset where C++20 executes `0` shares incurs a phantom turnover penalty.
  2. `FrontierRolloutTape.validate` (`L1392`) checks `if bool((mat > cut).any()):` instead of `mat >= cut` (contradicting `posttrain_sft_rl_engine.py`), permitting labels maturing at the exact `cutoff_ts_ns` instant.
- **Live-Executed Repro Command & Raw Output:**
  ```bash
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=/home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src \
    /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python -c '
  import numpy as np
  from mars_titan.v15.contracts.types import DataMode
  from mars_titan.v15.rl_worlds.exact_math_py import AssetStateV3Py
  from mars_titan.v15.tier_b.frontier_rl_selfplay_prm import FrontierRolloutTape, VerifiableFinancialPRM
  cut = 1_650_000_000_000_000_000
  a0 = AssetStateV3Py(asset_uid=101, market_id=1, lot_size_micro=1_000_000, tradability_bits=3)
  a1 = AssetStateV3Py(asset_uid=102, market_id=1, lot_size_micro=1_000_000, tradability_bits=3)
  w_c = np.array([[0.5, -0.5], [0.5, -0.5]], dtype=np.float32)
  tape = FrontierRolloutTape(
      data_mode=DataMode.MODE_A_PRE2024,
      decision_ts_ns=np.array([cut - 200_000_000_000_000, cut - 100_000_000_000_000]),
      open_ts_ns=np.array([cut - 190_000_000_000_000, cut - 90_000_000_000_000]),
      close_ts_ns=np.array([cut - 150_000_000_000_000, cut - 50_000_000_000_000]),
      label_matured_ts_ns=np.array([cut - 110_000_000_000_000, cut]),
      initial_cash_femto=10_000_000 * 10**15, initial_assets=(a0, a1),
      fm8_partition_ids=np.array([17, 17], dtype=np.int32),
      prev_close_px_i64=np.array([[100_000_000, 100_000_000], [150_000_000, 50_000_000]]),
      open_px_i64=np.array([[100_000_000, 100_000_000], [150_000_000, 50_000_000]]),
      close_px_i64=np.array([[150_000_000, 50_000_000], [150_000_000, 50_000_000]]),
      w_dfl=w_c, context_features=np.zeros((2, 2, 4), dtype=np.float32),
  )
  tape.validate(cutoff_ts_ns=cut)
  roll = tape.run_target_weights_soa(w_c[None, ...])
  res = VerifiableFinancialPRM().score_trajectory(tape, roll, w_c)
  print("label_matured==cutoff ACCEPTED | exec_qty_micro[0]:", roll.out_exec_qty_micro[0].tolist(), "| PRM step_turnover:", res.step_turnover.tolist())
  '
  ```
  ```text
  label_matured==cutoff ACCEPTED | exec_qty_micro[0]: [[50000000000000, -50000000000000], [0, -100000000000000]] | PRM step_turnover: [0.5, 0.0]
  ```
- **Quantified Impact:** `100%` invisible rebalancing turnover (`0.0` reported vs `33.3%` NAV physically traded in C++20) when holding constant target weights across volatile sessions.
- **Minimal Surgical Fix:** Compute `step_turnover[t]` and `churn_flip[t]` from physical `rollout.out_exec_qty_micro[world_idx, t] * tape.open_px_i64[t] / nav_pre_trade_t` (ground-truth executed trades in `WorldStepperV3SoA`), and tighten `L1392` to `mat >= cut` (or document inclusive vs exclusive convention identically across `posttrain` and `frontier_rl`).

---

### `CARBON-XSEAM-P1-4` — Live Mode A Credit-Spread History Starvation (`17–18` Dec-2023 Rows Only, `99.7%` Missing History) Across ICE BofA `BAMLC0A0CM`, `BAMLH0A0HYM2`, & `BAMLH0A3HYC`

- **Severity:** `P1` (Zero historical crisis coverage in Mode A `< 2024-01-01Z` for 3 credit OAS features)
- **Affected Modules / Data:**
  - `Live Data`: `v15_clean_data_layer/modeA_pre2024/macro_fred/{BAMLC0A0CM,BAMLH0A0HYM2}.parquet` (`18` rows: `2023-12-04 .. 2023-12-28`) & `v15_high_density_sources/modeA_pre2024/pack1_fred/fred_BAMLH0A3HYC.parquet` (`17` rows: `2023-12-05 .. 2023-12-28`)
  - `Commit 2 Tier B`: [high_density_public_sources.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/high_density_public_sources.py#L1623-L1630), [high_density_public_sources.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/high_density_public_sources.py#L2603-L2606) (`sha256: f36c3ead1c913d5c`), [public_harvesters.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/data_pipeline/public_harvesters.py#L990-L995) (`sha256: 004a1424b3f21a10`)
- **Root Cause:** ICE Data Indices restricts public FRED downloads of BofA OAS series to a rolling 3-year window from retrieval date. Because these Parquets were harvested on `2026-12-03`, the rolling 3-year window began `2023-12-04` — leaving **only 17–18 calm trading days in late December 2023** inside Mode A (`< 2024-01-01Z`), and **0 rows** across 2000 Dot-Com, 2008 GFC, 2011 Eurozone, 2015 HY Energy, 2020 COVID, and 2022 Rate Shock (`17,439 / 17,456 = 99.90%` `NaN`/`ERA_ABSENT` in `cross_market_fx_stress_bridge.parquet`!). Meanwhile, `macro_fred/DBAA.parquet` (`9,536` rows `1986..2023`) and `DAAA.parquet` (`10,295` rows `1983..2023`) have full uninterrupted Mode A crisis history.
- **Live-Executed Repro Command & Raw Output:**
  ```bash
  CUDA_VISIBLE_DEVICES="" /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python -c '
  import pyarrow.parquet as pq, numpy as np
  for p in [
      "/home/gpic/.local/state/mars-titan/v15_clean_data_layer/modeA_pre2024/macro_fred/BAMLC0A0CM.parquet",
      "/home/gpic/.local/state/mars-titan/v15_clean_data_layer/modeA_pre2024/macro_fred/BAMLH0A0HYM2.parquet",
      "/home/gpic/.local/state/mars-titan/v15_high_density_sources/modeA_pre2024/pack1_fred/fred_BAMLH0A3HYC.parquet",
      "/home/gpic/.local/state/mars-titan/v15_clean_data_layer/modeA_pre2024/macro_fred/DBAA.parquet",
  ]:
      t = pq.read_table(p)
      print(p.split("/")[-1], "rows=", t.num_rows, "first=", t["obs_date"][0].as_py(), "last=", t["obs_date"][-1].as_py())
  br = pq.read_table("/home/gpic/.local/state/mars-titan/v15_high_density_sources/modeA_pre2024/pack1_fred/cross_market_fx_stress_bridge.parquet")
  ccc = br["p1_ccc_hy_oas_pct"].to_numpy()
  print(f"p1_ccc_hy_oas_pct valid={int(np.isfinite(ccc).sum())}/{ccc.size} ({100*np.isfinite(ccc).mean():.3f}%)")
  '
  ```
  ```text
  BAMLC0A0CM.parquet rows= 18 first= 2023-12-04 last= 2023-12-28
  BAMLH0A0HYM2.parquet rows= 18 first= 2023-12-04 last= 2023-12-28
  fred_BAMLH0A3HYC.parquet rows= 17 first= 2023-12-05 last= 2023-12-28
  DBAA.parquet rows= 9536 first= 1986-01-02 last= 2023-12-28
  p1_ccc_hy_oas_pct valid=17/17456 (0.097%)
  ```
- **Quantified Impact:** `99.90%` missingness (`0` Mode A train rows on `ShiftedH1YCalendar` where Mode A train ends `<= 2021`!), so `p1_ccc_hy_oas_pct` is `100% ERA_ABSENT` during all Mode A training and only activates (`FRESH`) on the final 17 sessions of Mode A `D_ev` (`Dec 2023`), risking OOD feature activation at evaluation time!
- **Minimal Surgical Fix:** Add a primary full-history credit-spread feature `moodys_baa_aaa_spread_pct = DBAA - DAAA` (`1986..2023`, `9,536` PIT T+1 rows) alongside `p1_ccc_hy_oas_pct`, and gate any feature with `0` training-split `FRESH`/`STALE_PIT` observations to `ERA_ABSENT` at `D_val`/`D_ev` inference so unseen post-train features never fire cold in `D_ev`.

---

### `CARBON-XSEAM-P2-1` — Double Cross-Sectional Rank-Gauss Normalization Across `DatasetEraAdapter` -> `F1/F3/F4/F5` Toolboxes Compressing Calm-vs-Crisis Cross-Sectional Dispersion

- **Severity:** `P2` (Information compression of cross-sectional dispersion scale when intermediate linear/RevIN layers sit between two Rank-Gauss stages)
- **Affected Modules / Commits:** `Tier A` [dataset_era_adapter.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/dataset_era_adapter.py#L1400-L1435) (`sha256: 9d152cf2e7682b69`) -> `Commit 2 Tier B` [cognitive_core.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/cognitive_core.py#L1275-L1290) (`sha256: 356c7c5cb659a2f1`), [mars_titan_3mem_sota.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/mars_titan_3mem_sota.py#L2275-L2290) (`sha256: f299221d271ea1c6`)
- **Live-Executed Repro Command & Raw Output:**
  ```bash
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=/home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src \
    /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python -c '
  import torch
  from mars_titan.v15.tier_b.intra_family_deep_coupling import fm8_partitioned_gaussian_rank_features
  fm8 = torch.full((1, 8), 17, dtype=torch.int64)
  x_calm = torch.linspace(-0.001, 0.001, 8).view(1, 8, 1)   # 10 bps dispersion
  x_crash = torch.linspace(-0.080, 0.080, 8).view(1, 8, 1)  # 800 bps dispersion (80x larger!)
  r1_calm = fm8_partitioned_gaussian_rank_features(x_calm, fm8)
  r1_crash = fm8_partitioned_gaussian_rank_features(x_crash, fm8)
  print(f"80x dispersion ratio collapsed: max|r1_calm - r1_crash|={(r1_calm - r1_crash).abs().max().item():.3e}")
  '
  ```
  ```text
  80x dispersion ratio collapsed: max|r1_calm - r1_crash|=0.000e+00
  ```
- **Quantified Impact:** `80x` calm-vs-crash cross-sectional return dispersion (`10 bps` vs `800 bps`) collapses to `0.000e+00` difference after Rank-Gauss unless a causal per-FM-8 log-dispersion scalar (`log(MAD_fm8 + eps)`) is concatenated alongside ranked features.
- **Minimal Surgical Fix:** Concatenate a strictly per-FM-8 causal log-MAD dispersion channel (`1` feature) before Rank-Gauss so `UnifiedHorizonHead` spread/aleatoric projections retain raw volatility regime scale.

---

### `CARBON-XSEAM-P2-2` — Silent `np.uint64 -> np.int64` Two's-Complement Cast in `gbdt_neural_residual.py:hash_leaf_indices_to_embedding` & `market_physics_jepa.py:3574`

- **Severity:** `P2` (Silent unsigned wraparound colliding `uint64 > INT64_MAX` with negative signed `int64` IDs)
- **Affected Modules / Commits:** [gbdt_neural_residual.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/gbdt_neural_residual.py#L247-L250) (`sha256: 6271a3d7d4250671`), [market_physics_jepa.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/market_physics_jepa.py#L3572-L3575) (`sha256: e3542c01f8af93f9`)
- **Live-Executed Repro Command & Raw Output:**
  ```bash
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=/home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src \
    /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python -c '
  import numpy as np
  from mars_titan.v15.tier_b.gbdt_neural_residual import hash_leaf_indices_to_embedding
  e_u64 = hash_leaf_indices_to_embedding(np.array([[np.uint64((1 << 64) - 1)]], dtype=np.uint64), embed_dim=8)
  e_neg1 = hash_leaf_indices_to_embedding(np.array([[-1]], dtype=np.int64), embed_dim=8)
  print("max_diff(uint64(2^64-1), int64(-1)):", float(np.max(np.abs(e_u64 - e_neg1))))
  '
  ```
  ```text
  max_diff(uint64(2^64-1), int64(-1)): 0.0
  ```
- **Minimal Surgical Fix:** Reject `np.unsignedinteger` values exceeding `INT64_MAX` (or require non-negative `leaf_ids >= 0` and signed integer `asset_fm8_partition_ids`) before `.astype(np.int64)`.

---

### `CARBON-XSEAM-P2-3` — Per-Forward Host Syncs (`.item()` / `.tolist()`) & Python Scalar Loops Blocking CUDA Graph / Async Execution on Rung 2 (`GB10`) & Rung 3 (`RTX PRO 6000`)

- **Severity:** `P2` (`5.8 ms – 48.1 ms` per-call CPU bottlenecks & CUDA stream stalls; up to `274.6x` measured speedup available)
- **Affected Modules / Commits:** [dataset_era_adapter.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/dataset_era_adapter.py#L486-L539), [factors_technical_indices_analytics.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/factors_technical_indices_analytics.py#L6405-L6450), [sota_decision_models.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/sota_decision_models.py#L5165-L5205), [frontier_rl_selfplay_prm.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/frontier_rl_selfplay_prm.py#L2665-L2760), [market_physics_jepa.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/market_physics_jepa.py#L2488-L2492)
- **Live-Executed Repro Command & Raw Output:** See full benchmark table & commands in **§7** below (`31.635 ms -> 0.1152 ms = 274.6x` speedup on `columns_have_invariant_identity`).

---

## 4. Concurrent Single-Module Defects Caught by Carbon & Verified During Live Parallel Remediation

During this read-only audit, Carbon independently identified and live-executed counterexamples on four additional defects in modules undergoing active parallel remediation (`#2289`..`#2310`). Recording exact before/after SHA-256 receipts prevents duplicate churn while confirming closure status:

1. **`frontier_rl_selfplay_prm.py` (`5dd42f3588b71572` -> `a1dfbdf670bc3a5a`):** Carbon independently caught (a) `np.uint64((1<<64) - 10**18)` wrapping to `-10**18` (`1938`) to bypass Mode A `< 2024-01-01Z` seal, (b) `np.int64((1<<32) + 17)` wrapping via `dtype=np.int32` to legal FM-8 `17`, (c) `smooth_cvar_np_fp64([-1e307, 0.0])` returning `+5.05e+278` (96-step bisection exhaustion), and (d) `FrontierF5ExecutionPolicy` `±2e38` FP32 `dw_base` subtraction overflow to `NaN`. **Live re-verification on `a1dfbdf670bc3a5a` (`6,099` L):** All 4 now raise/converge cleanly (`smooth_cvar = 0.002502`, `w_exec = [[0.5, -0.5]]`), while **`CARBON-XSEAM-P1-3`** (`PRM` requested-weight turnover blindness + `mat > cut` off-by-one) remains **OPEN**.
2. **`sota_decision_models.py` (`3fc7df54d7800afb` -> `f23fdc5d6fa568dd`):** Carbon independently caught `_dec_snap_exact_zeros` snapping true nonzero `Fraction` residual `-8.287e-156` (`2.0**-512` orthogonal block alongside `2/3, -1/3, -1/3` rounding noise) to literal `0.0` (`100%` relative error) + sub-`1e-326` `_dec_to_fp64` convergence blindness (`audit-b5-pass10` `P1-B5-15B`; currently under Pass-11 remediation), while **`CARBON-XSEAM-P0-1`** (`HorizonId.H_O2O == 5`) and **`CARBON-XSEAM-P0-4`** (`21` vs `9` FM-8 slots) remain **OPEN**.
3. **`B6 Phase 2` (`neural_memory.py` `95f32de9` -> `446e1bfe`, `cognitive_core.py` `acc7f469` -> `356c7c5c`, `intra_family_deep_coupling.py` `bd17c0b1` -> `db01ab3d`):** Carbon independently caught `NeuralMemory._write` `momentum_copies == 3` early return bypassing `KillSwitch` freeze, unpartitioned cross-sectional `median`/`MAD`/`tier_mean` adjacent to `fm8_partitioned_gaussian_rank_features`, and `assert_v15_strict_fp32_runtime` missing `TF32`/`named_buffers`/backward checks (`audit-b6-p2a/p2b` Pass-2 remediation in progress), while **`CARBON-XSEAM-P0-1`** and **`CARBON-XSEAM-P0-3`** (`apply_v15_optional_factor_bridge` `(factor_mask > 0)`) remain **OPEN**.
4. **`candle_image_denoised_signals.py` (`f2e1affaeebdc358`, `3,364` L):** Verified Pass-3 frozen artifact (`0` `BatchNorm`, QR-stabilized `_masked_sg_wls_batch_fp64`, per-row prefix SG `0.000e+00` FM-8 grad isolation, `_guard_backward_fp32` across all 12 outputs).

---

## 5. Implicit Cross-Seam Invariants Mined (`#2295` Formal Matrix)

Every implicit cross-module contract across V15 was formalized as $\forall x \in \mathcal{D},\, P(x)$ and subjected to hostile falsification:

| ID | Cross-Seam Invariant $\forall x \in \mathcal{D},\, P(x)$ | Producer -> Consumer Seam | Verdict | Proof Sketch or Minimal Falsifying Counterexample |
| :--- | :--- | :--- | :---: | :--- |
| **`INV-1`** | $\forall h \in \text{UnifiedHorizonOutput}(12\text{H}),\ \text{resolve}(\text{H\_O2O}) = 7$ | `UnifiedHorizonHead` -> `PostTrainSFTEngine`, `B5`, `B6` | **FALSIFIED (`P0-1`)** | `PostTrainSFTEngine.step` defaults `horizon_index=5` (`'H_4H'`); `HorizonId.H_O2O` (`IntEnum == 5`) passes `isinstance(..., int)` in `B5`/`B6` and selects `'H_4H'`. |
| **`INV-2`** | $\forall r \in \mathbb{R}^{252},\ \text{SR}_{\text{Lo}}(\text{VictoryGate}, r) \equiv \text{SR}_{\text{Lo}}(\text{Rung123}, r)$ | `certification_v15` -> `Rung123` vs `ExternalSotaVictoryGate` | **FALSIFIED (`P0-2`)** | `Rung123` reads `sharpe_lo_hac` (`2.3310`); `VictoryGate` reads untruncated `sharpe_lo(q=252)` (`8.2448`, `3.537x` inflation via $\sum_{k=1}^{T-1}\hat{\rho}_k \approx -0.5$). |
| **`INV-3`** | $\forall p \in \{-1, 0, +1\},\ \text{active}(p) \iff p \neq \text{ERA\_ABSENT}(-1)$ | `B8`/`B9` PIT Factors (`STALE_PIT=0`) -> `B8`/`B6` Factor Bridge | **FALSIFIED (`P0-3`)** | `FactorConditionedProjectionBridge` uses `p > 0` and `B6` uses `(m > 0).to(int8)`, wiping `STALE_PIT == 0` to `0.000e+00`. |
| **`INV-4`** | $\sum_{p \in \mathcal{P}_{\text{legal}}} B_{\text{default}}(p) = G_{\text{tot}}$ where $|\mathcal{P}_{\text{legal}}| = 9$ | `LEGAL_FM8_PARTITION_IDS` (`9`) -> `B5` `_resolve_partition_gross_budgets` | **FALSIFIED (`P0-4`)** | `B5` sets `_CANONICAL_FM8_PARTITION_SLOTS = 3 * 7 = 21`, capping all 9 legal partitions combined at `9/21 = 0.428571` (`57.14%` stranded) and accepting Chimera `37`. |
| **`INV-5`** | $\forall t \in \text{Parquet}_{\text{ModeA}},\ \text{valid\_pit}(t) \implies \text{ValidatorsAccept}(t)$ | `macro_shiller` / `macro_fred` -> `DataVintage`, `rivals`, `gbdt`, `tape` | **FALSIFIED (`P0-5`)** | Real `1970-01-01T00:00:00Z` (`0 ns`) rejected as `"zero sentinel"`; `1871` Shiller & `1919` INDPRO vintages rejected by `EARLIEST_VALID_TS_NS` (`1926`). |
| **`INV-6`** | $\forall f \in \text{V15},\ (\text{autocast} \lor \text{allow\_tf32}) \implies \text{raise RuntimeError}$ | `#1934` Policy -> Tier A `UnifiedHorizonHead` & Tier B `B8` Bridge | **FALSIFIED (`P1-1`)** | `B8` `FactorConditionedProjectionBridge` executes `F.linear` in `bfloat16` (`err=2.81e-3`); Tier A `_assert_no_autocast_active` ignores `allow_tf32=True` & `medium` precision. |
| **`INV-7`** | $\forall t \ge 0,\ \text{PRM.turnover}_t > 0 \iff \|\Delta q^{\text{exec}}_t\|_1 > 0$ | C++20 `WorldStepperV3SoA` -> `VerifiableFinancialPRM` | **FALSIFIED (`P1-3`)** | Constant `w_req=[0.5,-0.5]` across `±50%` return executes `-100M` shares (`$5M`) in C++20 while `PRM` `dw_cur = w_req - w_prev` scores `step_turnover[1] == 0.0`. |
| **`INV-8`** | $\forall u \in \text{uint64},\ u \ge 2^{63} \implies \text{SoABridge}(u)\ \text{raises OverflowError}$ | Python NumPy/Torch -> C++20 `rollout_soa_bridge.py` | **PROVED / VERIFIED** | `_coerce_exact_int_array` (`rollout_soa_bridge.py:391-394`) checks `int(np_arr.max()) > int(info.max)` using arbitrary-precision Python `int` before `np.int64` cast. |
| **`INV-9`** | $\forall t \ge \text{2024-01-01T00:00:00Z},\ \text{ModeA}(t)\ \text{raises SealViolationError}$ | `SEAL_CUTOFF_TS_NS = 1_704_067_200_000_000_000` across all modules | **PROVED / VERIFIED** | Verified strict `>= SEAL_CUTOFF_TS_NS` rejection across `types.py:398`, `unified_2dataset_tape.py:713`, `all_sources_signal_purifier.py:566`, `sota_decision_models.py:397`, `frontier_rl_selfplay_prm.py`, and all 82 Mode A Parquets (`ge_seal = 0`). |
| **`INV-10`** | $\forall (z, \Delta) \in \mathbb{S}^1 \times \mathbb{R}^2,\ \|\text{retract}_{\text{FP64}}(z, \Delta)\|_2 = 1$ | `B6` `pairwise_phase_sphere_retract_fp64` -> `F2` Holonic/HRR | **PROVED / VERIFIED** | Dyadic `frexp`/`ldexp` FP64 normalization preserves `max|norm - 1.0| == 0.000e+00` across `1e-25 .. 1e25` perturbations and exact identity at `delta = 0`. |

---

## 6. All-Data-Sources Residual Noise & PIT Cross-Check (`88` Real Parquets Inspected)

Full programmatic scan of `/home/gpic/.local/state/mars-titan/v15_clean_data_layer/` (`48` Mode A + `6` overlays) and `/home/gpic/.local/state/mars-titan/v15_high_density_sources/` (`34` Mode A Parquets):

1. **Mode A `< 2024-01-01T00:00:00Z` Boundary Seal (`PASS — 0/82 Leaks`):** Across all `82` Mode A Parquets (`>13.1M` rows including `12,308,825` rows in `finra_cnms_symbol_daily.parquet`), **zero** `obs_ts_ns`, `avail_ts_ns`, `release_ts_ns`, or `decision_ts_ns` timestamps violate `< 1_704_067_200_000_000_000` (`max = 2023-12-31T16:00:00Z` on Binance 8h funding; `2023-12-29T23:59:00Z` on US/Shiller). `retrieved_at_ts_ns` honestly records physical harvest time (`2026-12-03T12:38..12:40Z`).
2. **Release-Lag & Timezone Alignment (`PASS on CFTC, ALFRED, CBOE, Eastmoney, Binance, FINRA`):**
   - **CFTC COT (`pack2_cftc_cot`):** Tuesday `obs_ts_ns` (`20:00/21:00Z`) -> Friday `15:30 ET` release -> next tradable US open `avail_ts_ns` (`lag_h = 89.5h .. 1001.5h`), including explicit historical overrides for the 2013 & 2018–2019 US government shutdowns and 2023 ION cyberattack (`high_density_public_sources.py:444-490`).
   - **ALFRED Vintages (`macro_alfred_pit/*_vintages.parquet`):** Real-time first-release lags `1,165.5h .. 28,213.5h` (`>= 48.5` days); zero `avail_ts_ns < obs_ts_ns` inversions.
   - **Eastmoney CN Sanitized (`cn_eastmoney_sanitized/*.parquet`):** `avail_ts_ns` stamped at `01:30:00Z` (`09:30 CST` Shanghai open) across `312,164` corporate-action rows; non-PIT snapshot columns removed.
   - **US Delisting Quarantine (`full_dataset_overlays/delisting_quarantine_overlay.parquet` & `delisting_post_exit_sec_followups.parquet`):** `9,829` delisting events + `221` SEC post-exit followups carry strict `exit_confirmation_ts_ns >= last_traded_close_ts_ns` (+29d confirmation lag) preventing survivorship/delisting-return lookahead.
   - **Ken French Retroactive Revision Quarantine (`pack3_ken_french/*.parquet`):** Raw files stamp `avail_ts_ns` at `T+1 09:30 ET` back to `1926-01-27` (anachronistic for CRSP/Compustat 2x3 revisions), **but** `high_density_public_sources.py:421-438, 4107` properly quarantines all 9 `p3_kf_*` features (plus `NFCI`, `ANFCI`, `STLFSI4`, `USEPU`, `PCOPPUSDM`) inside `NON_STRICT_PIT_FEATURE_SET` (`ERA_ABSENT = -1` when `require_strict_pit=True`). **Warning:** Direct Parquet consumers outside `high_density_public_sources.py` MUST NOT ingest `pack3_ken_french/*.parquet` without enforcing `NON_STRICT_PIT_FEATURE_SET`!
3. **Actionable Data-Layer Defects Found:**
   - **`CARBON-XSEAM-P0-5`:** `7` Mode A macro Parquets contain legitimate `obs_ts_ns == 0` (`1970-01-01Z`), `2` contain pre-1926 vintages (`1871` Shiller, `1919` INDPRO), and `cross_market_fx_stress_bridge.parquet` stores `12,197` `INT64_MIN` pre-inception timestamps in `p1_*__avail_ts_ns`.
   - **`CARBON-XSEAM-P1-4`:** ICE BofA credit OAS Parquets (`BAMLC0A0CM`, `BAMLH0A0HYM2`, `fred_BAMLH0A3HYC`) have only **17–18 Mode A rows (`2023-12-04..28`)** (`99.90%` missingness in Mode A).

---

## 7. Ranked Uncaptured Speedup & Precision Opportunities for Rung 2 (`GB10`) & Rung 3 (`RTX PRO 6000 max_parallel=2`)

All latencies below were measured live (`median` of 5–15 runs, `time.perf_counter()`, `OMP_NUM_THREADS=1`, CPU baseline isolating Python/sync overhead that serializes CUDA streams):

| Rank | Hotspot Location | Bottleneck Mechanism | Measured Baseline Latency | Measured / Projected Post-Fix | Impact on Rung 2 (`GB10`) & Rung 3 (`RTX PRO 6000`) |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | [dataset_era_adapter.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/families/dataset_era_adapter.py#L486-L539) `columns_have_invariant_identity` | Nested Python `(B, N)` loop calling `.any().item()` & `unique_consecutive()` per asset column (`1,024+` CUDA stream syncs/batch!) | **`31.635 ms`** `(B=4, T=32, N=256)` | **`0.1152 ms`** (**`274.6x` measured speedup!**) | Eliminates `>1,000` GPU->CPU sync stalls per batch via vectorized `((uid == uid[:,:1]) \| ~valid).all()` (single check or graph-free tensor mask). |
| **2** | [frontier_rl_selfplay_prm.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/frontier_rl_selfplay_prm.py#L2665-L2760) `VerifiableFinancialPRM.score_trajectory` | Pure Python `for t in range(T): for i in range(N):` scalar `math.fsum` / `neumaier_sum_fp64` loops per trajectory | **`48.127 ms`** `(T=252, N=64)` (~`1.50 s` at `N=2,000`) | **`~0.8 ms`** (`~60x` via vectorized NumPy/Triton pairwise cascade) | Critical for Stage-4 `ReSTEM` / `Dr. GRPO` `G=16..32` group rollouts on Rung 3 (`saves ~24–48 s` per RL update at full universe). |
| **3** | [sota_decision_models.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/sota_decision_models.py#L5165-L5205) `_resolve_asset_partition_groups` + `_decimal` `.cpu().tolist()` (`#L1428, #L9082`) | `.detach().cpu().tolist()` + `6,000`-iter Python `coerce_market_id` dict build on every decision forward | **`12.536 ms`** `(N=6,000)` | **`~0.15 ms`** (`~80x` via `torch.unique` / cached partition index tensor) | Unblocks async GPU pipelining across `max_parallel=2` family workers on `RTX PRO 6000` without GIL contention. |
| **4** | [factors_technical_indices_analytics.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/factors_technical_indices_analytics.py#L6405-L6450) `FactorConditionedProjectionBridge.forward` | **4 separate `.item()` / `.cpu().tolist()` host syncs** (`isfinite`, `fm8_partition_ids`, `active.any()`, `isfinite(active)`) per forward | **`5.831 ms`** `(16x256x64)` CPU + **4 CUDA syncs/step** | **`< 1.2 ms` & `0` CUDA syncs** (fuse finite/FM-8 check into single async/Triton check) | Enables full `torch.compile` / CUDA Graph capture of `F1–F5` + `B8` factor bridge on `GB10` & `sm_120`. |
| **5** | [market_physics_jepa.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/market_physics_jepa.py#L2466-L2540), `#L2862` `compute_pretraining_loss` | Per-step `.detach().cpu().tolist()` over `B*T*N` prefix tokens + per-partition `.any().item()` syncs | `8+` host syncs + full `[B*T*N]` host copy/step | `0` host copies via `LEGAL_FM8_PARTITION_IDS` fixed 9-slot tensor mask | Removes PCIe/NVLink-C2C host-copy bottleneck during Stage-1 `MarketPhysicsJEPA` full-dataset pretraining on `GB10`. |

---

## 8. Verified Defenses (Hostile Red-Team Attacks Executed That PASSED)

| Defense ID | Target Module & Invariant Attacked | Attack Executed | Verified Result |
| :--- | :--- | :--- | :---: |
| **`DEF-1`** | Untouched Legacy V12 Models ([scalable_moe_loop_mcjepa_v12.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/scalable_moe_loop_mcjepa_v12.py), [dual_path_orthogonal_symplectic_v12_6.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/models/mmarrs/dual_path_orthogonal_symplectic_v12_6.py)) | `git diff HEAD` + SHA-256 verification (`8ee51c72388f6445`, `faa6ba6a7a9ea869`) | **PASSED** (`0` lines modified) |
| **`DEF-2`** | Commit 3B Triton IEEE FP32 `tl.dot` ([triton_v15_ssa_kernels.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/kernels/triton_v15_ssa_kernels.py#L478-L825), `sha256: 2d608e3486324ee2`) | Exhaustive `rg` scan of every `tl.dot(...)` call across all 4 Triton kernel modules | **PASSED** (`14/14` `tl.dot` calls pass `input_precision="ieee"`, zero TF32 tensor-core fallback) |
| **`DEF-3`** | Tier A C++20 SoA Bridge Unsigned Overflow ([rollout_soa_bridge.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/rl_worlds/rollout_soa_bridge.py#L363-L398), `sha256: a632a55569333f43`) | Injected `np.array([1 << 63], dtype=np.uint64)` into `_coerce_exact_int_array` | **PASSED** (`OverflowError: open_px_i64 values exceed int64 bounds`) |
| **`DEF-4`** | `B5` & `B1` & `Purifier` Unsigned Timestamp Wraparound (`sota_decision_models.py:383`, `unified_2dataset_tape.py:463`, `zero_noise_purifier.py:1694`) | Injected `uint64 > MAX_VALID_TS_NS` / `INT64_MAX` | **PASSED** (Explicit `np.unsignedinteger` check before `np.int64` cast) |
| **`DEF-5`** | Mode A Strict `< 2024-01-01T00:00:00Z` Off-by-One Boundary (`1_704_067_200_000_000_000`) | Probed exact boundary `ts == SEAL_CUTOFF_TS_NS` across `types.py`, `tape`, `purifier`, `B5`, `rivals`, `rung123` + all 82 Mode A Parquets | **PASSED** (`100%` use strict `>= SEAL_CUTOFF_TS_NS` fail-closed `SealViolationError`; `0` rows `>=` seal in 82 Parquets) |
| **`DEF-6`** | `F2` Complex Phase Unit-Circle Retraction ([intra_family_deep_coupling.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/intra_family_deep_coupling.py#L465-L530)) | Injected `1e25` & `1e-25` perturbations into `pairwise_phase_sphere_retract_fp64` | **PASSED** (`max\|norm - 1.0\| == 0.000e+00`, zero NaN/underflow) |
| **`DEF-7`** | Single-Zero `W_out = 0` Gradient Flow (`FactorConditionedProjectionBridge`, `UnifiedHorizonHead`, `B6` adapters) | Checked Step-0 `w_out.grad` (`!= 0`, no Double-Zero deadlock!) and Step-1 `fc1.grad` (`!= 0` after 1 SGD step) | **PASSED** (`Step0 \|w_out.grad\| = 3.932e+01`, `Step1 \|fc1.grad\| = 2.401e+03`) |
| **`DEF-8`** | Canonical `H_O2O` Typo Guard (`O20` / `H_O20`) | Scanned entire `src/mars_titan/v15/` for stray `O20` / `H_O20` | **PASSED** (`0` accidental typos; `v15_observability_traces.py:267` explicitly rejects `_FORBIDDEN_HORIZON_TYPOS`) |
| **`DEF-9`** | `B9` Ken French & Revised Index Strict-PIT Quarantine ([high_density_public_sources.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/high_density_public_sources.py#L421-L438)) | Audited `NON_STRICT_PIT_FEATURE_SET` (`p3_kf_*`, `NFCI`, `ANFCI`, `STLFSI4`, `USEPU`, `PCOPPUSDM`) & CFTC shutdown overrides | **PASSED** (`require_strict_pit=True` quarantines all 14 revised series to `ERA_ABSENT = -1`) |
| **`DEF-10`** | `TournamentRung123Runner` Statistical Gates ([tournament_rung123_runner.py](file:///home/gpic/TITANS-IA/MARS-TITAN-postentrenamiento-opt/src/mars_titan/v15/tier_b/tournament_rung123_runner.py), `sha256: 3a087424a32a8121`) | Audited `K_total=51` (`45` internal + `6` external), `lo_2002_sharpe.sharpe_lo_hac`, Romano-Wolf StepM, HLN MCS `T_R` | **PASSED** (Clean `sharpe_lo_hac` usage & non-vacuous `K=51` trial accounting) |

---

## 9. Unresolved / Not Executed Live

1. **Live GPU Kernel Execution on `NVIDIA GB10`:** `nvidia-smi` showed `NVIDIA GB10` at **`95%` utilization** by concurrent swarm workers during our window. Per mission safety rules (*"check GPU GB10 carefully without hogging memory if safe, or CPU CUDA_VISIBLE_DEVICES=''"*), all Triton kernel audits (`triton_v15_ssa_kernels.py`, `triton_v15_fe_and_targets.py`, `triton_v15_decision_kernels.py`, `triton_v15_geometry_kernels.py`) were performed via static source inspection while `v15-triton-fp32-kernels` (Commit 3B) and `v15-fast-fe-targets` (Commit 3C) complete their active Pass-2 GPU remediations.
2. **In-Flight Parallel Remediations (`B5` Pass 11, `B6 Phase 2` Pass 2, `3B`/`3C` Pass 2, `v15-telemetry-traces`, `v15-data-purify-sota`):** Because builders were actively modifying those files during this audit, every finding above is pinned to an exact per-file `sha256` prefix and verified against the latest on-disk revision at report generation time; a quick post-freeze regression check on `CARBON-XSEAM-P0-1..P0-5` and `P1-1..P1-4` is recommended once all builders freeze.
3. **Raw Intraday 1-Minute Equities (`1992–2023` full multi-TB archive):** Spot-checks covered all `88` materialized Mode A & overlay Parquets in `v15_clean_data_layer` and `v15_high_density_sources`; full streaming scan over raw multi-TB 1-minute equity archives was not run in this read-only audit turn.

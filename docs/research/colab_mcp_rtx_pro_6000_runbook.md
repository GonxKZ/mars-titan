# MARS-TITAN — Dual-Node & 5-Family Simultaneous Google Colab MCP + RTX PRO 6000 (`G4`, `sm_120`) Master v10.1 Turnkey Runbook

Operational runbook for launching, monitoring, resuming, merging, and auditing **simultaneous 2-notebook (US + CN)** OR **5-notebook per-family (`F1..F5+3MEM+OMNI`)** multi-day **strict IEEE `FP32`** MARS-TITAN campaigns across **ALL 37 official families & frontier variants (`EXTENDED_CHAMPION_ORDER`, incl. Champion `#37` `MARS_TITAN_OMNI_5FAM_APEX`, markets `US`/`CN`/`CRYPTO`)** on **Google Colab Pro+ / AI Ultra `G4` (`NVIDIA RTX PRO 6000 Blackwell`, `sm_120`, `96 GB GDDR7`, `188 SMs`, `120 TFLOPS FP32`, `~236 GB` ephemeral SSD)** with **Master v10.1 Dual-Era Datasets (`dataset_v10_moderno_2000_2023` AND `dataset_v10_continuo_1926_2023` sin corte en 2000)**, **Unbiased Full-Dataset `muP`/`Complete(d)P` Auto-Sizing (`D=256..2048+`, `ENABLE_COMPLETEDP=True`, opt-in `ENABLE_10TF_FUSION=False`, `ENABLE_OBSESSIVE_QUANT_TOOLKIT=False`)**, **zero write collisions**, **zero Drive FUSE I/O stalls**, **zero premature epoch cutoffs (`adaptive_learning`)**, **zero lost checkpoints**, **Wave-8C institutional execution validation**, and **zero wasted CCUs**.

---

## 1. Dual-Blackwell Hardware Profiles (`configs/hardware/`)

| Parameter | RTX PRO 6000 (`sm_120`, Colab `G4`) | DGX Spark GB10 (`sm_121`, Local) |
| :--- | :--- | :--- |
| **Config JSON** | `configs/hardware/rtx_pro_6000_96gb_fp32_strict.json` | `configs/hardware/dgx_gb10_128gb_fp32_strict.json` |
| **Silicon & Memory** | `GB202`, `96 GB GDDR7` (`<= 84.0 GB` safety ceiling, `>= 12.0 GB` headroom), `188 SMs`, `1,597 GB/s` | `GB10`, `128 GB LPDDR5X` unified (`<= 54.0 GB` usable cap, `>= 74.0 GB` total / `>= 67 GiB` OS/desktop headroom out of `121 GiB` usable unified RAM), `48 SMs`, `273 GB/s` |
| **Strict FP32 Compute** | `120 TFLOPS` (`NVIDIA_TF32_OVERRIDE=0`, `autocast=0`, `allow_tf32=0`) | `31 TFLOPS` (`NVIDIA_TF32_OVERRIDE=0`, `autocast=0`, `allow_tf32=0`) |
| **Allocator (`PYTORCH_CUDA_ALLOC_CONF`)** | `expandable_segments:True,garbage_collection_threshold:0.6` | `expandable_segments:True,garbage_collection_threshold:0.6` (CUDA VMM `9.1x` lower fragmentation vs `max_split_size_mb:64`) |
| **Wide-Model (`D >= 768..2048+`) Guard** | Auto `gradient_checkpointing=True` + `ZeroCopySessionStore` + MPS step-down (`<= 84.0 GB`) | Identical zero-OOM safeguard (`<= 54.0 GB` usable cap) |
| **Concurrency / CUDA MPS** | `5..8` MPS workers (auto stepped down for `D >= 1280..2048+`), `OMP/MKL_NUM_THREADS=4` | Strictly `W=1` worker, MPS off, `vram_fraction_per_worker=0.45` (`OMP/MKL_NUM_THREADS=2`) |
| **Universe & Seals** | `max_assets=0`, `max_asset_table=32768`, `epoch_day < 19723`, FM-8 US/CN separate, 49 `D3+NoisePurity` + 40 Wave-7J + **80 Wave-8A Master v8** FP32 channels | Identical immutable seals |
| **Uncapped Adaptive Convergence** | `--stop-mode adaptive_learning --min-epochs 4 --max-epochs-safety 500 --patience 4 --warmdown-epochs 3` | Identical adaptive convergence |
| **Relay & CCU Guard** | `22.5 h` self-terminating relay, `2,000 CCU` cap (`~13.08 CCU/h`), `>= 40 GiB` SSD | Local (no CCU cap) |

---

## 2. Complete 37-Model Wave-11 Architecture Matrix (`EXTENDED_CHAMPION_ORDER`, Shared Immutable `dataset_sha256`)

All **37** official families & frontier variants share the **exact same immutable `dataset_sha256`** per market (`< 2024-01-01` sealed, FM-8 `US` / `CN` / `CRYPTO` strictly isolated, cryptographically bound to optional `external_multimodal_sha256` and Master v10/v9/v8 `master_v8_sha256`):

- **Base 5 Official Families (5):** `F1_super_champ`, `F2_super_champ`, `F3_super_champ`, `F4_super_champ`, `F5_super_champ` (`F5_apex_agentic`)
- **3-Memory Family (3):** `3MEM_M5_baseline`, `3MEM_M7_crown`, `3MEM_M8_super_crown`
- **Frontier Variations (7):** `F2_holonic_multiscale` (Holonic v2), `F2_holonic_apex` (Wave-11 Unitary Inverse Transport + Quadrature Phase + Preserve-Phase-Norm Holonic Apex), `F4_arsenal32` (Arsenal-32 v2), `F5_apex_holonic`, `F5_apex_arsenal32`, `F5_apex_noise_disentangled`, `F5_apex_ultimate_sota`
- **Wave-7F Intermediate-Layer Loop Variants Across ALL 5 Families (5):** `F1_interloop`, `F2_interloop`, `F3_interloop`, `F4_interloop`, `F5_apex_interloop` (`--enable-interloop`, strictly OFF under `--innovations-off`)
- **Wave-8B Consciousness Predictive-Coding Variants Across ALL 5 Families (5):** `F1_conscious`, `F2_conscious`, `F3_conscious`, `F4_conscious`, `F5_apex_conscious` (GWT Competitive Ignition + Precision-Weighted Predictive Coding + `Phi-ID` Synergy Gate + Thalamocortical TRN Oscillator + Metacognitive Hallucination Veto with hard `gross_floor >= 0.65`; enabled via `--enable-consciousness`, strictly OFF under `--innovations-off`)
- **Wave-8D Causal Riemannian Gauge-Equivariant Variants Across ALL 5 Families (5):** `F1_gauge`, `F2_gauge`, `F3_gauge`, `F4_gauge`, `F5_apex_gauge` (Implicit Cholesky-QR Fisher-Metric Parallel Transport + Invariant/Spurious Orthogonal Direct-Sum Projector + KL/Frobenius Trust-Region Natural-Gradient Tangent Adaptation + FM-8 Info-Geom Net-IR/CVaR Loss; enabled via `--enable-riemannian-gauge`, strictly OFF under `--innovations-off`)
- **Wave-11 SSPG-RS Apex Synthesis Variants Across ALL 5 Families + 3MEM (6):** `F1_apex_synthesis`, `F2_apex_synthesis`, `F3_apex_synthesis`, `F4_apex_synthesis`, `F5_apex_synthesis`, `3MEM_M8_apex_synthesis` (`--enable-apex-synthesis` + `--enable-completedp` / `ENABLE_COMPLETEDP=True` Complete(d)P width/depth/duration scaling, strictly OFF under `--innovations-off`)
- **Wave-11 Champion `#37` Grand 5-Family Flagship (1):** `MARS_TITAN_OMNI_5FAM_APEX` (assigned to `node_f5_apex_3mem` / `colab_rtx_pro_6000_f5_apex_3mem.ipynb`, fusing strictly orthogonal `F1+3MEM`, `F2_holonic_apex`, `F3`, `F4`, `F5+W11.3` with opt-in `ENABLE_10TF_FUSION=False` / `--enable-10tf-fusion`, `ENABLE_OBSESSIVE_QUANT_TOOLKIT=False` / `--enable-obsessive-quant-toolkit`, and `US`/`CN`/`CRYPTO` FM-8 support)

### Unbiased Full-Dataset `muP` / `CompleteP` Auto-Sizing (`scripts/full_dataset_autosize_hpo_fp32.py`)
- **Unbiased Full-Dataset Width/Depth Scaling Calibrator (`D = 256, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048+`, `--master-dataset-version v10|v10_continuo|v9|v8`):** Explicitly accounts for full `24y` (`6,037d` US / `4,372d` CN) AND `98y` (`1926-2023` US `25,648d` / `34y` `1990-2023` CN `7,606d`) Kish/Newey-West effective sample size (`N_eff`), multi-era Roy-Vetterli effective-rank (`eRank`) saturation, `muP` width transfer (`lr / (D/128)`) + `CompleteP` depth transfer (`1/sqrt(L/2)`), and RTX PRO 6000 (`96 GB`, `<= 84.0 GB` safe ceiling) VRAM/MPS packing — **refusing naive short-window extrapolation bias**! Preview anytime on CPU via `--calibrate-scaling-only`.
- **Zero Fixed Ceiling on `D` & Zero Forced Width:** Probes `(256, 384, 512, 640, 768, 1024, 1280, 1536)` with **unlimited `+256` auto-expansion (`1792, 2048, ...`)** whenever the upper rung gains `>= +1%` relative on `val_composite` and fits `<= 84.0 GB` VRAM (`gradient_checkpointing=True` + `ZeroCopySessionStore` auto-enabled for `D >= 768`). Compact families stay compact (e.g., `D=384`) whenever smaller `D` wins on `val_composite`.
- **Small-Window vs Full-Dataset Optimal-Size Transfer Guard:** NEVER locks `D*` from a short 2–4 year window. Explicitly probes full historical depth (`2000-2022 -> 2023 val` US / `2006-2022 -> 2023 val` CN, plus `1926-2022` US / `1990-2022` CN under `v10_continuo`) and runs `audit_partial_vs_full_history_size_shift` to record partial-history vs full-history `D*` shift directly in `locked_full_dataset_manifest_{US,CN}.json`.
- **Master v10.1 / v9 / v8 Fail-Closed Wiring & Strict Baseline Isolation:** Accepts `--master-v8-dir` + `--master-dataset-version {v10,v10_continuo,v9,v8}` (fail-closed FM-8 exact `market`, `max_epoch_day < 19723`, `gates_passed == True`, exact `schema_version` match, continuous-century era verification, and canonical `load_master_multimodal_v8_bundle` verification, binding `master_v8_sha256` and `continuous_century_prepended` into `dataset_sha256` and `locked_full_dataset_manifest_{US,CN}.json`), `--enable-consciousness`, and `--enable-riemannian-gauge`. Pure base families (`F1..F5_super_champ`) are NEVER silently wrapped into interloop/conscious/gauge clones, and ALL innovations + `--master-v8-dir` + `MARS_TITAN_MAX_PRE2000_ASSETS` are automatically stripped under `--innovations-off`.
- **Guaranteed Convergence & Anti-Cheat Contract:** Enforces `stop_mode="adaptive_learning"` (no fixed epoch limit — anti-underfitting warmup + anti-overfitting plateau guard + WSD warmdown), `gross_floor >= 0.65`, strict IEEE `FP32`, and all **20 anti-cheat gates (`G01..G20`)** across ALL 29 models.
- **Phase-B Micro-HPO Strictly at Full-Dataset `D*` (`0%` `eval` leakage):** Tunes `(base_lr, weight_decay, L, TabM K, MoE E, interloop K <= 3, recency_half_life, noise_deadzone_w, w_crps, w_churn, asam_rho)` with `±15%` anti-cliff verification and hard `gross_floor >= 0.65` enforcement.

---

## 3. Zero-Collision Dual-Node (`node_a_us` + `node_b_cn`) & 5-Family Parallel Architecture

Run **two Colab RTX PRO 6000 notebooks simultaneously** (by market) OR **five Colab RTX PRO 6000 notebooks simultaneously** (by architecture family) against the **same Google Drive / GCS bucket** with **0 write collisions**:

| Node | Notebook | Scope (FM-8 Strictly Isolated) | Exclusive Persistent Root | Exclusive Local SSD Root | Exclusive GCS / Rclone Prefix |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`node_a_us`** | `notebooks/colab_rtx_pro_6000_node_a_us.ipynb` | **US** (`2000-2023` Modern + `1926-2023` Continuous, `< 19723`, T+0, S&P 500) | `<DRIVE_ROOT>/node_a_us/` | `/content/work/node_a_us/` | `<BUCKET>/node_a_us/<campaign_id>` |
| **`node_b_cn`** | `notebooks/colab_rtx_pro_6000_node_b_cn.ipynb` | **CN** (`2006-2023` Modern + `1990-2023` Continuous, `< 19723`, **T+1 + 10 bps + CSI 300**) | `<DRIVE_ROOT>/node_b_cn/` | `/content/work/node_b_cn/` | `<BUCKET>/node_b_cn/<campaign_id>` |
| **`single`** | `notebooks/colab_mcp_rtx_pro_6000_master_train.ipynb` | Configurable (`US`, `CN`, or `ALL` sequentially) | `<DRIVE_ROOT>/` | `/content/work/` | `<BUCKET>/<campaign_id>` |
| **`node_f1_titans`** | `notebooks/colab_rtx_pro_6000_f1_titans.ipynb` | **F1 Titans-LMM (5/36)** (`F1_super_champ, F1_interloop, F1_conscious, F1_gauge, F1_apex_synthesis`) | `<DRIVE_ROOT>/node_f1_titans/` | `/content/work/node_f1_titans/` | `<BUCKET>/node_f1_titans/<campaign_id>` |
| **`node_f2_holographic`** | `notebooks/colab_rtx_pro_6000_f2_holographic.ipynb` | **F2 Holographic/Holonic Apex (7/36)** (`F2_super_champ, F2_holonic_multiscale, F2_holonic_apex, F2_interloop, F2_conscious, F2_gauge, F2_apex_synthesis`) | `<DRIVE_ROOT>/node_f2_holographic/` | `/content/work/node_f2_holographic/` | `<BUCKET>/node_f2_holographic/<campaign_id>` |
| **`node_f3_mmarrs`** | `notebooks/colab_rtx_pro_6000_f3_mmarrs.ipynb` | **F3 MMARRS MoE (5/36)** (`F3_super_champ, F3_interloop, F3_conscious, F3_gauge, F3_apex_synthesis`) | `<DRIVE_ROOT>/node_f3_mmarrs/` | `/content/work/node_f3_mmarrs/` | `<BUCKET>/node_f3_mmarrs/<campaign_id>` |
| **`node_f4_cognitive`** | `notebooks/colab_rtx_pro_6000_f4_cognitive.ipynb` | **F4 Cognitive/Arsenal32 (6/36)** (`F4_super_champ, F4_arsenal32, F4_interloop, F4_conscious, F4_gauge, F4_apex_synthesis`) | `<DRIVE_ROOT>/node_f4_cognitive/` | `/content/work/node_f4_cognitive/` | `<BUCKET>/node_f4_cognitive/<campaign_id>` |
| **`node_f5_apex_3mem`** | `notebooks/colab_rtx_pro_6000_f5_apex_3mem.ipynb` | **F5 Apex + 3MEM + OMNI #37 (14/37)** (All 9 `F5_*` + `3MEM_M5/M7/M8` + `3MEM_M8_apex_synthesis` + `MARS_TITAN_OMNI_5FAM_APEX`) | `<DRIVE_ROOT>/node_f5_apex_3mem/` | `/content/work/node_f5_apex_3mem/` | `<BUCKET>/node_f5_apex_3mem/<campaign_id>` |

### Persistent Google Drive Layout (Zero Write Contention)

```text
/content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/
├── bundles/                                        # READ-ONLY shared pre-2024 compressed bundles
│   ├── US_pre2024.tar.gz                           # Read exclusively by Node A (US 2000-2023)
│   └── CN_pre2024.tar.gz                           # Read exclusively by Node B (CN 2006-2023)
├── node_a_us/                                      # Written EXCLUSIVELY by Node A (US)
│   ├── cache/<git_commit_12>-sm_120/{triton,inductor}/
│   ├── master_v8/US/                               # Optional Wave-8A US Master v8 (100% Node A isolated!)
│   ├── master_v8_cache/                            # Node A exclusive raw download cache (0 collision!)
│   ├── optuna/<campaign_id>_node_a_us_journal.log  # Crash-safe Optuna JournalStorage
│   ├── locked_full_dataset_manifest_US.json        # Immutable US dataset_sha256 + master_v8_sha256 + uncapped D*
│   ├── export_manifest.json                        # Latest Node A verified SHA-256 export pointer
│   └── runs/<campaign_id>/
│       ├── machine_fingerprint.json
│       ├── export_manifest.json                    # 100% SHA-256 verified Node A artifacts
│       ├── relay_resume_state.json                 # Cross-relay resume state
│       ├── brutal_benchmark_US.{json,md}           # 20-gate Brutal Benchmark + Wave-7A/7F/8 telemetry
│       └── {champions_on,baselines_off}/US/        # .pt, .npz, .jsonl.gz, 14-gate cert
├── node_b_cn/                                      # Written EXCLUSIVELY by Node B (CN)
│   ├── cache/<git_commit_12>-sm_120/{triton,inductor}/
│   ├── master_v8/CN/                               # Optional Wave-8A CN Master v8 (100% Node B isolated!)
│   ├── master_v8_cache/                            # Node B exclusive raw download cache (0 collision!)
│   ├── optuna/<campaign_id>_node_b_cn_journal.log
│   ├── locked_full_dataset_manifest_CN.json        # Immutable CN dataset_sha256 + master_v8_sha256 + uncapped D*
│   ├── export_manifest.json
│   └── runs/<campaign_id>/
│       ├── machine_fingerprint.json
│       ├── export_manifest.json                    # 100% SHA-256 verified Node B artifacts
│       ├── relay_resume_state.json
│       ├── brutal_benchmark_CN.{json,md}           # 20-gate Brutal Benchmark + Wave-7A/7F/8 telemetry
│       └── {champions_on,baselines_off}/CN/        # .pt, .npz, .jsonl.gz, 14-gate cert
└── merged/<campaign_id>/                           # Written ONLY by `--merge-nodes` (0 weights mixed!)
    ├── unified_phd_leaderboard.json
    ├── unified_phd_leaderboard.md
    └── merge_verification_manifest.json
```

### Preparing Pre-2024 Compressed Bundles (One-Time)
Ensure every bundle strictly enforces `epoch_day < 19723` (`<= 2023-12-29`) and includes a `seal_meta.json` (`{"market": "US", "max_epoch_day": 19721, "max_date": "2023-12-29"}`) verified automatically on unpack:
```bash
tar -czf US_pre2024.tar.gz -C /path/to/pre2024_materialization/US .
tar -czf CN_pre2024.tar.gz -C /path/to/pre2024_materialization/CN .
```
Upload `US_pre2024.tar.gz` and `CN_pre2024.tar.gz` to `MyDrive/MARS_TITAN_RTX_PRO_6000/bundles/`.

### Optional Wave-7J External Multimodal PIT Data (`--external-multimodal-dir`)
To fuse strictly causal pre-2024 external multimodal regime (`[T, 28]`) & asset (`[T, N, 12]`) features (FRED macro/credit/vol, Ken French factors, CBOE/ETF/CN benchmarks, EPU/GPR — 0% future leakage, `<2024-01-01` sealed):
```bash
python3 scripts/harvest_and_fuse_multimodal_data.py \
  --market ALL --output-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/external_multimodal_data
```
Then pass `--external-multimodal-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/external_multimodal_data` (or set `EXTERNAL_MULTIMODAL_DIR` in Cell 1; auto-disabled and stripped from `baselines_off` under `--innovations-off`).

### Wave-10/11 Master v10.1 Dual-Era Datasets (`v10` Modern + `v10_continuo` 1926-2023), v9 & v8 (`--master-dataset-version` / `--dual-era-mode`)
- **Master v10.1 Dataset 1 — Moderno Completo (`dataset_v10_moderno_2000_2023/`, `schema_version="master_multimodal_v10_sota_v1"`):** `US 2000-2023` (`6,037 × 4,213`, `253d` phys, `reg=27, ass=54`, 1m..1y intraday microstructure, 3-level news + LOO sector spillover, causal policy/EMV/GPR) & `CN 2006-2023` (`4,372 × 810`, `262d` phys, `reg=36, ass=54`, `+1d` US/GPR timezone lag verified, `0` NaN/Inf, `0` wall-clips).
- **Master v10.1 Dataset 2 — Histórico Continuo Completo (`dataset_v10_continuo_1926_2023/`, SIN CORTE NI RESET EN 2000):** Prepends real unbroken pre-2000 (`1926-1999` US `19,611` sessions, `25,662` tickers incl. delisted stocks) / pre-2006 (`1990-2005` CN `3,234` sessions) onto modern training with **ZERO cut at 2000** (`MARS_TITAN_MAX_PRE2000_ASSETS=4213` VRAM-safe deterministic cap preserving `100%` of continuing tickers + stable delisted cohort). Pass `--master-dataset-version v10_continuo` OR `--dual-era-mode both --master-v10-modern-dir <MOD> --master-v10-continuo-dir <CONT>` to train BOTH Dataset 1 Modern AND Dataset 2 Continuous across Node A US and Node B CN simultaneously on 2 RTX PRO 6000 GPUs!
- **Wave-8A Master v8.0 & Wave-9D Master v9 (100% Backward Compatible):** Frozen `v8` (`master_multimodal_v8_sota_v1`, `169d`) and `v9` (`master_multimodal_v9_sota_v1`, `215d/224d`) remain 100% supported with **fail-closed schema and era mismatch refusal** (pointing `v10_continuo` at modern-only or `v10` at v8/v9 aborts cleanly with `ValueError`).

```bash
# Dual-Era Simultaneous Campaign — Node A (US Modern 2000-2023 + Continuous 1926-2023)
python3 scripts/colab_rtx_pro_6000_relay_orchestrator.py \
  --node node_a_us --market US --suite full_tfm_ablation \
  --master-dataset-version v10 --dual-era-mode both \
  --master-v10-modern-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/node_a_us/dataset_v10_moderno_2000_2023 \
  --master-v10-continuo-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/node_a_us/dataset_v10_continuo_1926_2023 \
  --max-pre2000-assets 4213 --max-pre2000-sessions 0 \
  --stop-mode adaptive_learning --max-epochs-safety 500 --gross-floor 0.65 \
  --enable-autosize --enable-interloop --enable-consciousness --enable-riemannian-gauge \
  --hardware rtx_pro_6000 --mps-workers 5 --target-vram-util 0.85

# Unbiased Full-Dataset D=256..2048+ Scaling Calibrator (`UnbiasedFullDatasetScalingCalibrator`, CPU-Only)
python3 scripts/full_dataset_autosize_hpo_fp32.py \
  --calibrate-scaling-only --market US --master-dataset-version v10_continuo \
  --hardware-target sm_120 --champions F5_apex_ultimate_sota
```

### Legacy Wave-8A Master v8 & Wave-9D Master v9 Build Commands (`build_master_multimodal_dataset_v8.py` / `v9.py`)
- **Wave-8A Master v8.0 (Frozen Baseline):** Closes 5-modality gaps across US (`2000-2023`, `6,037 × 4,213`) and CN (`2006-2023`, `4,372 × 810`) in strict IEEE `FP32` (**80 orthogonal channels**: Charts `[T, N, 16]` + Dual-Track PIT Fundamentals `[T, N, 12]` + News/Shock/EPU-GPR/FOMC `[T, N, 8]` + Macro `[T, 44]` + honest binary `modality_observed_masks_v8.npy` + `fundamental_staleness_days_v8.npy`; `0.0` causality, `0.0` online==batch, `|r| < 0.85`, `< 2024-01-01` sealed).
- **Wave-9D Master v9 Complete Equitable + Daily (`schema_version="master_multimodal_v9_sota_v1"`):** Full from-scratch recomputation of ALL 5 modalities (US SEC XBRL + Pre-XBRL 10-K `2000–2009` + FNSPID/Bloomberg/Calls/8-K/MD&A + Pre-2000 Shiller/FRED macro warmup; CN Eastmoney PIT `803/810` tickers `2006–2023` + CSRC/CNINFO/Dividends/Shareholders + Eastmoney CGB/SHIBOR + Pre-2006 warmup) + split-invariant daily dynamic PIT valuation + globally deduplicated (`0` duplicate names/hashes, `max|r| < 0.85`, `100%` train-only ADF) additive `daily_v9_regime_features.npy` & `daily_v9_asset_features.npy` (FINRA RegSHO, KF ST/LT-Rev, CGB/SHIBOR, Northbound, BlockTrade, DragonTiger, RZRQ, daily microstructure). Passing a Master v9 directory to `--master-v8-dir` automatically loads ALL core 80d + `daily_v9` tensors seamlessly while keeping frozen v8.0 100% backward-compatible!

Build strictly per-node with **ZERO write collision** (or toggle `AUTO_BUILD_MASTER_V8 = True` and `MASTER_DATASET_VERSION = "v9"` or `"v8"` in Cell 1 of either Colab notebook):
```bash
# Wave-8A Master v8.0 — Node A (US) & Node B (CN)
python3 scripts/build_master_multimodal_dataset_v8.py \
  --markets US \
  --output-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/node_a_us/master_v8 \
  --cache-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/node_a_us/master_v8_cache \
  --strict-fail-on-2024

python3 scripts/build_master_multimodal_dataset_v8.py \
  --markets CN --skip-sec-edgar \
  --output-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/node_b_cn/master_v8 \
  --cache-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/node_b_cn/master_v8_cache \
  --strict-fail-on-2024

# Wave-9D Master v9 Complete Equitable + Daily (NEVER overwrites frozen v8.0!)
python3 scripts/build_master_multimodal_dataset_v9.py \
  --markets US \
  --output-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/node_a_us/master_v9 \
  --cache-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/node_a_us/master_v8_cache \
  --v9-pit-cache-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/equitable_pit_cache_v9 \
  --strict-fail-on-2024

python3 scripts/build_master_multimodal_dataset_v9.py \
  --markets CN \
  --output-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/node_b_cn/master_v9 \
  --cache-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/node_b_cn/master_v8_cache \
  --v9-pit-cache-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/equitable_pit_cache_v9 \
  --strict-fail-on-2024
```
Pass `--master-v8-dir <PATH>` (pointing to either `master_v8` or `master_v9`, or set `MASTER_V8_DIR` in Cell 1; for CLI auto-build of v9, pass `--auto-build-master-v8 --master-dataset-version v9 --v9-pit-cache-dir <CACHE>`). Both the orchestrator (`verify_master_v8_dir`) and autosizer (`_load_and_verify_master_v8_meta`) **fail closed** on missing manifests or declared `daily_v9` tensors, cross-market FM-8 mismatches, `max_epoch_day >= 19723`, or `gates_passed != True`, and cleanly strip `MARS_TITAN_MASTER_V8_DIR` & `--master-v8-dir` under `baselines_off` / `--innovations-off`.

---

## 4. Launching Simultaneous 2-Notebook Campaigns

### Option A — 1-Click Dual Notebooks (Recommended for 2x Throughput)
1. Open **`notebooks/colab_rtx_pro_6000_node_a_us.ipynb`** on Colab G4 Runtime #1 (`RTX PRO 6000`, High-RAM, Background Execution ON).
2. Open **`notebooks/colab_rtx_pro_6000_node_b_cn.ipynb`** on Colab G4 Runtime #2 (`RTX PRO 6000`, High-RAM, Background Execution ON).
3. In **Cell 1** of both notebooks, set the same `REPO_URL`, `CAMPAIGN_ID`, and `DRIVE_ROOT`, and configure any suite/innovation widgets:
   - `SUITE`: `full_tfm_ablation` (runs ALL **29** models: 5 official families `F1..F5` + `3MEM_M5/M7/M8` + 6 frontier variants `F2_holonic_multiscale`, `F4_arsenal32`, `F5_apex_holonic`, `F5_apex_arsenal32`, `F5_apex_noise_disentangled`, `F5_apex_ultimate_sota` + 5 Wave-7F interloop variants `F1_interloop..F5_apex_interloop` + **5 Wave-8B consciousness variants `F1_conscious..F5_apex_conscious`** + **5 Wave-8D Riemannian gauge variants `F1_gauge..F5_apex_gauge`** with innovations ON **and** paired `--innovations-off` baselines) | `champions` | `baselines_only` | `rl_only`.
   - **True Uncapped Learning-Driven Convergence:** `STOP_MODE = "adaptive_learning"`, `MAX_EPOCHS_SAFETY = 500` (never cuts off a model while `val_composite` is still improving!).
   - **Full Wave-6 / Wave-7 / Wave-8 Toggles:** `ENABLE_AUTOSIZE` (`D=256..1536..2048+`), `ENABLE_NOISE_PURITY`, `ENABLE_JEPA_PRETRAIN`, `ENABLE_NEGATIVE_AWARE`, `ENABLE_WAVE7_NOISE_REJECTION`, `ENABLE_INTERLOOP` (Wave-7F), `ENABLE_CONSCIOUSNESS` (Wave-8B), `ENABLE_RIEMANNIAN_GAUGE` (Wave-8D), `ENABLE_WAVE6B_RL`, `ENABLE_WAVE6C_POST`, `MASTER_V8_DIR` / `AUTO_BUILD_MASTER_V8` (Wave-8A), `GROSS_FLOOR = 0.65` (anti-cash-hiding), `INNOVATIONS_OFF = False`.
4. Click **Runtime → Run all** in BOTH notebooks simultaneously.
5. Cell 4 runs complete pre-flight self-checks (`sm_120`, `96 GB` VRAM, `>= 40 GiB` free SSD, strict FP32, `<2024` seal, exact **29-model** per-node CCU/VRAM/wall-time estimator), optional Cell 4b auto-builds per-node Master v8 if `AUTO_BUILD_MASTER_V8=True`, and Cell 5 starts the 22.5h crash-resilient relay.

### Option B — Headless CLI / Colab MCP One-Liners (`--node node_a_us` & `--node node_b_cn`)

```bash
# Node A (US 2000-2023) — Full 29-Model Wave-8E Campaign
python3 scripts/colab_rtx_pro_6000_relay_orchestrator.py \
  --node node_a_us --market US --mode cli --suite full_tfm_ablation \
  --campaign-id mars_titan_rtx_pro_6000_w8e_fp32 \
  --hardware rtx_pro_6000 --families all --include-3mem --stage all \
  --stop-mode adaptive_learning --min-epochs 4 --max-epochs-safety 500 \
  --patience 4 --warmdown-epochs 3 --gross-floor 0.65 \
  --enable-autosize --enable-noise-purity --enable-jepa-pretrain \
  --enable-negative-aware --enable-wave7-noise-rejection --enable-interloop \
  --enable-consciousness --enable-riemannian-gauge \
  --enable-wave6b-rl --enable-wave6c-post \
  --master-v8-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/node_a_us/master_v8 \
  --gpu-preload-sessions --target-vram-util 0.85 \
  --seeds 42,43,44 --mps-workers 5 --ccu-budget 2000 \
  --relay-hours 22.5 --sync-interval-minutes 5 --min-free-ssd-gib 40 \
  --drive-root /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000 \
  --work-root /content/work --auto-unassign

# Node B (CN 2006-2023, T+1 + 10bps + CSI 300) — simultaneous on Runtime #2
python3 scripts/colab_rtx_pro_6000_relay_orchestrator.py \
  --node node_b_cn --market CN --mode cli --suite full_tfm_ablation \
  --campaign-id mars_titan_rtx_pro_6000_w8e_fp32 \
  --hardware rtx_pro_6000 --families all --include-3mem --stage all \
  --stop-mode adaptive_learning --min-epochs 4 --max-epochs-safety 500 \
  --patience 4 --warmdown-epochs 3 --gross-floor 0.65 \
  --enable-autosize --enable-noise-purity --enable-jepa-pretrain \
  --enable-negative-aware --enable-wave7-noise-rejection --enable-interloop \
  --enable-consciousness --enable-riemannian-gauge \
  --enable-wave6b-rl --enable-wave6c-post \
  --master-v8-dir /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/node_b_cn/master_v8 \
  --gpu-preload-sessions --target-vram-util 0.85 \
  --seeds 42,43,44 --mps-workers 5 --ccu-budget 2000 \
  --relay-hours 22.5 --sync-interval-minutes 5 --min-free-ssd-gib 40 \
  --drive-root /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000 \
  --work-root /content/work --auto-unassign
```

Pass `--innovations-off` for matched baseline-only execution (cleanly disables ALL Wave-6A/6B/6C/6D + Wave-7A/7B/7F/7J + Wave-8A/8B/8D innovations, emits `--no-enable-interloop --no-enable-consciousness --no-enable-riemannian-gauge`, and strips both `MARS_TITAN_EXTERNAL_MULTIMODAL_DIR` and `MARS_TITAN_MASTER_V8_DIR`).

---

## 5. Automatic Cross-Relay Checkpoint Resume (22.5h Relays)

When `relay_resume_state.json` reports `"status": "relay_timeout"` (or `"interrupted"`):
1. Connect a fresh `G4` RTX PRO 6000 runtime keeping the exact same `--node`, `--campaign-id`, and `--drive-root`.
2. Re-run the exact same notebook / CLI command.
3. The orchestrator restores all prior checkpoints, `.jsonl.gz`, `.npz`, `locked_full_dataset_manifest_{US,CN}.json`, Triton/`.so` caches, and Optuna `JournalStorage` to `/content/work/<node>/` and resumes seamlessly until every family/variant reaches genuine statistical convergence + WSD warmdown + SWA + best-checkpoint restore.

---

## 6. Merging Node A (US) + Node B (CN) Into the Unified Final PhD Leaderboard (`--merge-nodes`)

Once BOTH Node A and Node B report `"status": "completed"` and `"final_sync_verified": true`, run `--merge-nodes` (or set `RUN_MERGE_NODES = True` in Cell 8 of either notebook):

```bash
python3 scripts/colab_rtx_pro_6000_relay_orchestrator.py \
  --merge-nodes \
  --campaign-id mars_titan_rtx_pro_6000_w8e_fp32 \
  --drive-root /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000
```

`--merge-nodes` **fails closed** if:
- Any file in `node_a_us` or `node_b_cn` fails SHA-256 checksum verification against its `export_manifest.json`.
- Any metadata violates the `< 2024` (`epoch_day < 19723`) immutable holdout seal.
- Any foreign market artifact crosses the FM-8 boundary (`CN` inside `node_a_us` or `US` inside `node_b_cn`).

Outputs written atomically to `<DRIVE_ROOT>/merged/<campaign_id>/`:
- `unified_phd_leaderboard.json` (report-only metrics + paired ON vs OFF deltas + Wave-7E 20-gate Brutal Zero-Cheating Benchmark summary + Wave-7A/7F/8B/8D telemetry; **`weights_mixed_count = 0`**)
- `unified_phd_leaderboard.md` (publication-ready US & CN tables separated cleanly per FM-8 + 20-gate scorecard with `NoiseAcc`, `TrapPrec`, `LoopDepth`, `LoopCKA`)
- `merge_verification_manifest.json` (SHA-256 provenance of both node manifests and outputs)

---

## 7. 96 GB GDDR7 VRAM Guard (`<= 84.0 GB`), Wave-7E Brutal Benchmark & Wave-8C Institutional Execution Validation

- **Zero-OOM VRAM Packing (`<= 84.0 GB / 96.0 GB`, `>= 12.0 GB` Headroom):** Pass `--gpu-preload-sessions --target-vram-util 0.85` to budget per-worker resident preload (`W * preload_vram_gb` across `W` forked MPS processes) + strict-FP32 weights/AdamW + activations (discounting ONLY activations by measured Wave-7I `SelectiveCkpt` `0.547x` when `gradient_checkpointing=True`), automatically falling back to `ZeroCopySessionStore` + `gradient_checkpointing=True` + MPS worker step-down whenever `W * (preload_vram_gb + worker_vram_gb) > 84.0 GB` or `D >= 768..2048+`.
- **Champion-Only Locked Manifest Mirroring:** Under `full_tfm_ablation` (`champions_on` + `baselines_off`), Drive mirroring explicitly selects ONLY `champions_on` `locked_full_dataset_manifest_{US,CN}.json` (excluding `baselines_off` / `innovations_off` manifests and stripping BOTH `MARS_TITAN_EXTERNAL_MULTIMODAL_DIR` and `MARS_TITAN_MASTER_V8_DIR` from `baselines_off`).
- **Complete Per-Run Artifact Archival:** Every trained run archives `best_model.pt`, `swa_model.pt`, `last_checkpoint.pt` (resume-ready), `config.json`, `epoch_telemetry.jsonl.gz` (`val_rank_ic`, `val_icir`, `val_crps`, `val_composite`, `eRank`, `grad_norm`, `lCKA`, `cos_fs`, `gross_exposure`, `SR1x/2x`, `MaxDD 1x/2x`, `ECE`), and enriched canonical `.npz` files — all SHA-256 verified in `export_manifest.json` and rendered live in Cell 6 of all notebooks.
- **Wave-7E/7F 20-Gate Brutal Zero-Cheating Benchmark (`src/mars_titan/evaluation/rtx_pro_6000_brutal_benchmark.py`):** Runs automatically (`--run-brutal-benchmark`) after training on each node and aggregates cleanly in `--merge-nodes`, auditing:
  - 7 pre-2024 historical crisis slices (`2008_GFC`, `2011_EURO_DEBT`, `2015_CHOPPY_CN_CRASH`, `2018_Q4_SELLOFF`, `2020_COVID_SHOCK`, `2022_RATE_SHOCK`, `2023_CONCENTRATION`);
  - 20 anti-cheating gates (`G01..G20`: `<2024` seal, zero NaN/Inf across predictions/targets/gates/`noise_prob`/`trap_prob`, Newey-West HAC t-stat, Holm-Bonferroni FWER, BH-FDR, Hansen SPA, cumulative-ledger DSR, cohort-wide Purged CSCV PBO, 1x/2x/3x friction + CN 10 bps stamp duty, liquid-third & size/factor-neutralized pure alpha IC, `$10M/$100M/$500M` AUM capacity curve, **HARD `gross_floor >= 0.65` anti-cash-hiding gate** with NaN fail-closed to `0.0`, permuted-label & permuted-asset placebos, and fail-closed bit-for-bit causality + online==batch checks);
  - Wave-7A Noise-Rejection & Wave-7F Interloop telemetry (`noise_zone_rejection_acc`, `trap_precision`, `interloop_mean_depth`, `interloop_lcka`) captured natively across `.npz` + `.jsonl.gz` archives;
  - 5 adversarial stress scenarios (50%/100% modality dropout, 8-sigma Cauchy shocks, stale-quote bursts, and pure-noise abstention — strictly fail-closed as `UNVERIFIED_MISSING_MODEL_CALLABLE` when invoked offline without a real model callable!) + real causal matched baselines (`--innovations-off`, Ridge momentum-reversion, equal-weight, inverse-volatility).
- **Wave-8C Institutional Microstructure & RL Execution Validation (`InstitutionalMultiRegimeRLEnv` — `src/mars_titan/simulation/institutional_backtest_rl_env_v8_sota.py`):**
  Before certifying any champion policy or RL meta-router for institutional execution, validate out-of-sample trajectories through `InstitutionalMultiRegimeRLEnv`, `ExecutionMicrostructureEngine`, `TransientPermanentImpactModel`, `InstitutionalAntiRewardHackingAuditor`, and `CausalDROFlowExecutionPolicy`:
  - **Exact FM-8 Settlement Physics:** US dynamic GC + hard-to-borrow (HTB) borrow fees, SEC Rule 201 SSR uptick restriction, Reg-T margin forced liquidation, delisting terminal loss accounting (zero survivorship bias), and overnight-gap vs open/VWAP execution fill lag; CN A-share **HARD `T+1` sellable-inventory lock**, board-aware price-limit lock-in (`±10%` Main / `±20%` ChiNext-STAR / `±5%` ST), trading halt freeze + reopen gap, asymmetric sell-side `10 bps` stamp duty, and `long_only` / `csi300_hedged` modes.
  - **Non-Linear Physical Liquidity & Propagator Impact:** Enforces strictly positive physical volatility & ADV units (fail-closed on z-scored inputs), hard ADV participation cap with persistent `carryover_queue`, dynamic VIX/volatility spread widening, and Almgren-Chriss temporary + two-timescale transient/permanent propagator kernels (`*_traces` causal buffers, `0.0` lookahead).
  - **10-Scenario Institutional Adversarial Stress & Anti-Reward-Hacking Audit:** Audits all 10 extreme regimes (`normal_liquid`, `flash_crash_liquidity_vacuum`, `cn_limit_down_cascade_3d`, `halt_delisting_jump_neg90`, `short_squeeze_borrow_10x`, `historical_vol_shock_08_15_20_22`, `stale_corrupted_quote_burst`, `regime_correlation_breakdown`, `microcap_illiquidity_trap`, `pure_noise_whipsaw`) under hard `gross_floor >= 0.65` (`post_proj_violation_rate == 0.0`), `ZeroSyncAndCuSolverDispatchGuard == 0`, `0` TorchDynamo graph breaks, and `O(N)` scaling to `N = 6,000+` (detailed spec: `docs/research/institutional_backtest_rl_v8_spec.md`).

---

## 8. Local CPU-Only Verification (No GPU / No Colab Needed)

```bash
PYTHON_BIN="${PYTHON_BIN:-python3}"

# 1. Lint & unit test suites (CPU-only)
ruff check --config pyproject.toml \
  scripts/full_dataset_autosize_hpo_fp32.py \
  scripts/colab_rtx_pro_6000_relay_orchestrator.py \
  src/mars_titan/evaluation/rtx_pro_6000_brutal_benchmark.py \
  tests/ops/test_full_dataset_autosize_hpo_fp32.py \
  tests/ops/test_colab_rtx_pro_6000_relay_orchestrator.py \
  tests/evaluation/test_rtx_pro_6000_brutal_benchmark.py

CUDA_VISIBLE_DEVICES="" PYTHONPATH=src "${PYTHON_BIN}" -m pytest -vv -n 3 \
  tests/ops/test_full_dataset_autosize_hpo_fp32.py \
  tests/ops/test_colab_rtx_pro_6000_relay_orchestrator.py \
  tests/evaluation/test_rtx_pro_6000_brutal_benchmark.py

# 2. Wave-8C InstitutionalMultiRegimeRLEnv execution validation suite (CPU-only)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src "${PYTHON_BIN}" -m pytest -vv -n 3 \
  tests/simulation/test_institutional_backtest_rl_env_v8_sota.py

# 3. End-to-end local staging + periodic sync + SHA-256 manifest + unassign-guard smoke test
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src \
  "${PYTHON_BIN}" scripts/colab_rtx_pro_6000_relay_orchestrator.py --smoke-local

# 4. Preview dual-node dry-run plans (Node A US & Node B CN, 29 models + Wave-8A/8B/8D flags)
for pair in "node_a_us:US" "node_b_cn:CN"; do
  NODE="${pair%%:*}"; MKT="${pair#*:}"
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=src "${PYTHON_BIN}" \
    scripts/colab_rtx_pro_6000_relay_orchestrator.py \
    --node "${NODE}" --market "${MKT}" --suite full_tfm_ablation --stage all \
    --enable-autosize --enable-interloop --enable-consciousness --enable-riemannian-gauge \
    --gpu-preload-sessions --target-vram-util 0.85 \
    --hardware rtx_pro_6000 --dry-run --no-require-gpu \
    --drive-root /tmp/mt_dual_drive --work-root /tmp/mt_dual_work --min-free-ssd-gib 0.1
done
```

---

## 9. Troubleshooting & Guardrails

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `FM-8 node-market violation` | Passed `--market CN` to `--node node_a_us` (or `--market US` to `node_b_cn`) | Always pair `node_a_us` with `US` and `node_b_cn` with `CN`. |
| `FM-8 master v8 mismatch` | Pointed `--master-v8-dir` to a CN manifest on Node A (or US on Node B) | Keep Node A strictly under `<DRIVE_ROOT>/node_a_us/master_v8` (US) and Node B under `<DRIVE_ROOT>/node_b_cn/master_v8` (CN). |
| `SMALL-WINDOW LOCK VIOLATION` | Attempted to lock `D*` on truncated short-window data with `--require-full-history` | Remove `--max-train-sessions` and point to full pre-2024 US (`2000-2023`) / CN (`2006-2023`) data. |
| `Insufficient local SSD space (< 40 GiB)` | Old unpacked shards left under `/content/work/<node>/materialization/` | Call `cleanup_finished_shards()` or remove completed market dir before staging. |
| `Pre-2024 holdout seal violation` | Manifest, Master v8, or bundle metadata contains `max_epoch_day >= 19723` or date `>= 2024` | Rebuild/repack strictly filtering `epoch_day < 19723` (`--strict-fail-on-2024`). Never override seal. |
| `sm_121 allocator violation` | `expandable_segments:True` missing from `PYTORCH_CUDA_ALLOC_CONF` on DGX GB10 unified memory (causes `9.1x` ragged-allocation fragmentation) | Always use `configs/hardware/dgx_gb10_128gb_fp32_strict.json` (`PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"`, `usable_vram_gb=54.0`, strictly `W=1`). |
| `SHA-256 verification FAILED` (`--merge-nodes`) | Missing or corrupted file in either Node A or Node B export | Re-run final sync on the affected node before re-running `--merge-nodes`. |
| `refused_unverified_final_sync` | Drive sync had missing/corrupted SHA-256 mismatch | Runtime intentionally stays alive (no `unassign()`) so you can inspect Drive quota and re-sync manually. |

# MARS-TITAN — Google Colab MCP + RTX PRO 6000 (`G4`, `sm_120`) Turnkey Relay & Persistence Runbook

Operational runbook for launching, monitoring, resuming, and auditing multi-day **strict IEEE `FP32`** MARS-TITAN campaigns on **Google Colab Pro+ / AI Ultra `G4` (`NVIDIA RTX PRO 6000 Blackwell`, `sm_120`, `96 GB GDDR7`, `188 SMs`, `120 TFLOPS FP32`, `~236 GB` ephemeral SSD)** with **zero Drive FUSE I/O stalls**, **zero lost checkpoints**, and **zero wasted CCUs**.

---

## 1. Dual-Blackwell Hardware Profiles (`configs/hardware/`)

| Parameter | RTX PRO 6000 (`sm_120`, Colab `G4`) | DGX Spark GB10 (`sm_121`, Local) |
| :--- | :--- | :--- |
| **Config JSON** | `configs/hardware/rtx_pro_6000_96gb_fp32_strict.json` | `configs/hardware/dgx_gb10_128gb_fp32_strict.json` |
| **Silicon & Memory** | `GB202`, `96 GB GDDR7` (`84 GB` usable), `188 SMs`, `1,597 GB/s` | `GB10`, `128 GB LPDDR5X` unified (`96 GB` usable), `48 SMs`, `273 GB/s` |
| **Strict FP32 Compute** | `120 TFLOPS` (`NVIDIA_TF32_OVERRIDE=0`, `autocast=0`, `allow_tf32=0`) | `31 TFLOPS` (`NVIDIA_TF32_OVERRIDE=0`, `autocast=0`, `allow_tf32=0`) |
| **Allocator (`PYTORCH_CUDA_ALLOC_CONF`)** | `expandable_segments:True,max_split_size_mb:256` | `max_split_size_mb:64` (**`expandable_segments` FORBIDDEN!**) |
| **Concurrency / CUDA MPS** | `5..8` MPS workers (`OMP/MKL_NUM_THREADS=4`) | `1..2` workers, MPS off (`OMP/MKL_NUM_THREADS=2`) |
| **Universe & Seals** | `max_assets=0`, `max_asset_table=32768`, `epoch_day < 19723`, FM-8 US/CN separate | Identical immutable seals |
| **Convergence (Pillar 4)** | `--stop-mode adaptive_learning --min-epochs 4 --max-epochs 60 --patience 4 --warmdown-epochs 3` (opt-in `--enable-jepa-pretrain`, legacy `--stop-mode fixed`) | Identical adaptive convergence |
| **Relay & CCU Guard** | `22.5 h` self-terminating relay, `2,000 CCU` cap (`~13.08 CCU/h`), `>= 40 GiB` SSD | Local (no CCU cap) |

---

## 2. Google Drive Persistent Directory Layout

Create `/content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/` with the following clean layout (never stream Parquet/Arrow files directly from Drive FUSE during training!):

```text
/content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000/
├── bundles/
│   ├── US_pre2024.tar.gz          # Compressed pre-2024 US (2000-2023, epoch_day < 19723)
│   └── CN_pre2024.tar.gz          # Compressed pre-2024 CN (2006-2023, epoch_day < 19723)
├── cache/
│   └── <git_commit_12>-sm_120/    # Persistent Triton cubins, TorchInductor & native .so cache
│       ├── triton/
│       └── inductor/
├── optuna/
│   └── <campaign_id>_journal.log  # Atomically mirrored Optuna JournalStorage (NO SQLite on Drive!)
└── runs/
    └── <campaign_id>/
        ├── machine_fingerprint.json
        ├── export_manifest.json       # SHA-256 verified manifest of 100% synced artifacts
        ├── relay_resume_state.json    # Next relay index, status, verified sync flag
        ├── relay_001_launcher.log
        ├── US/                        # FM-8 isolated US outputs (.pt, .npz, .jsonl.gz, 14-gate cert)
        └── CN/                        # FM-8 isolated CN outputs (.pt, .npz, .jsonl.gz, 14-gate cert)
```

### Preparing Pre-2024 Compressed Bundles (One-Time on Local Host)
Ensure every bundle strictly enforces `epoch_day < 19723` (`<= 2023-12-29`) and includes a `seal_meta.json` (`{"market": "US", "max_epoch_day": 19721, "max_date": "2023-12-29"}`) verified automatically on unpack:
```bash
tar -czf US_pre2024.tar.gz -C /path/to/pre2024_materialization/US .
tar -czf CN_pre2024.tar.gz -C /path/to/pre2024_materialization/CN .
```
Upload `US_pre2024.tar.gz` and `CN_pre2024.tar.gz` to `MyDrive/MARS_TITAN_RTX_PRO_6000/bundles/`.

---

## 3. 1-Click Launch via Colab MCP or Colab Web UI

### Option A — 1-Click Notebook (`notebooks/colab_mcp_rtx_pro_6000_master_train.ipynb`)
1. Open `notebooks/colab_mcp_rtx_pro_6000_master_train.ipynb` in Google Colab (or connect via your Colab MCP server to a `G4` **RTX PRO 6000** High-RAM runtime with **Background Execution** enabled).
2. In **Cell 1**, set `REPO_URL`, `CAMPAIGN_ID`, `MARKET` (`US`, `CN`, or `ALL`), `STAGE`, `STOP_MODE = "adaptive_learning"` (`MAX_EPOCHS = 60`, optional `ENABLE_JEPA_PRETRAIN = True`), and `AUTO_UNASSIGN = True`.
3. Click **Runtime → Run all** (or trigger all cells sequentially via Colab MCP).
4. Cell 5 invokes `scripts/colab_rtx_pro_6000_relay_orchestrator.py`, which:
   - Verifies `sm_120` GPU, strict `FP32` env (`NVIDIA_TF32_OVERRIDE=0`, `allow_tf32=0`, `autocast=0`), `< 2024` seal, and `>= 40 GiB` free local SSD.
   - Restores prior outputs, `(commit, sm_120)` Triton/`.so` caches, and Optuna `JournalStorage` from Drive to `/content/work`.
   - Stages & unpacks pre-2024 compressed bundles onto `/content/work/materialization/{US,CN}` (removing the local `.tar.gz` copy immediately after unpack).
   - Launches `scripts/launch_colab_rtx_pro_6000_mps.sh` with 5–8 CUDA MPS workers under a **22.5-hour graceful watchdog** and a **periodic atomic sync daemon** (`every 5 min`, `.tmp -> os.replace`).
   - On completion, `SIGTERM`/`SIGINT`, or `22.5h` timer: gracefully signals the child process group (`SIGTERM`, 300s barrier), runs a **final SHA-256 verified atomic Drive sync**, writes `export_manifest.json` + `relay_resume_state.json`, and **only then** calls `google.colab.runtime.unassign()`.

### Option B — Headless CLI / Colab Terminal / Colab MCP One-Liner (`--mode cli|tmux|nohup`)

Select `--suite` for either the optimal 5-family champion mixture (`champions`), the **complete TFM matrix** (`full_tfm_ablation`: ALL `F1..F5` + `3MEM` with innovations **ON** AND **OFF** baselines + Safe RL + Meta-Router), `baselines_only`, or `rl_only`:

```bash
# Foreground CLI (Colab MCP shell / interactive terminal; Pillar-4 adaptive stopping default)
python3 scripts/colab_rtx_pro_6000_relay_orchestrator.py \
  --mode cli --suite full_tfm_ablation \
  --campaign-id mars_titan_rtx_pro_6000_tfm_full \
  --hardware rtx_pro_6000 --market ALL --families all --stage all \
  --stop-mode adaptive_learning --min-epochs 4 --max-epochs 60 --patience 4 --warmdown-epochs 3 \
  --seeds 42,43,44 --mps-workers 5 --ccu-budget 2000 \
  --relay-hours 22.5 --sync-interval-minutes 5 --min-free-ssd-gib 40 \
  --drive-root /content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000 \
  --work-root /content/work --auto-unassign
# Add --enable-jepa-pretrain for opt-in strictly unlabeled dynamic JEPA pretraining,
# or --stop-mode fixed --epochs N for exact legacy fixed-epoch replay.

# Detached tmux/nohup one-liner (survives browser disconnect + live log tail)
python3 scripts/colab_rtx_pro_6000_relay_orchestrator.py \
  --mode tmux --suite champions --campaign-id mars_titan_rtx_pro_6000_fp32_v1 \
  --hardware rtx_pro_6000 --market ALL --auto-unassign
# Monitor live:  tail -f /content/work/runs/mars_titan_rtx_pro_6000_fp32_v1/orchestrator_headless.log
```
Optional secondary cloud mirrors: pass `--gcs-bucket gs://<bucket>/mars_titan` and/or `--rclone-remote <remote>:mars_titan`.

---

## 4. Resuming a Multi-Day 22.5-Hour Relay

When `relay_resume_state.json` reports `"status": "relay_timeout"` (or `"interrupted"`):
1. Connect a fresh `G4` RTX PRO 6000 runtime (keeping the exact same `--campaign-id` and `--drive-root`).
2. Re-run the exact same notebook / CLI command!
3. The orchestrator automatically:
   - Reads `next_relay_index` from `drive_root/runs/<campaign_id>/relay_resume_state.json`.
   - Restores every already-completed `.jsonl.gz`, `.npz`, `.pt`, and `cert` file back to `/content/work/runs/<campaign_id>/` (so Stage-6's `load_done_gz` resumes seamlessly from the next unfinished seed/family!).
   - Restores `(commit, sm_120)` Triton/`.so` caches and `optuna/<campaign_id>_journal.log` so zero trials or compiled binaries are lost.

---

## 5. Local CPU-Only Verification (No GPU / No Colab Needed)

```bash
# 1. Lint & unit test suite (CPU-only)
/home/gpic/.local/bin/ruff check --config pyproject.toml \
  scripts/colab_rtx_pro_6000_relay_orchestrator.py \
  tests/ops/test_colab_rtx_pro_6000_relay_orchestrator.py

CUDA_VISIBLE_DEVICES="" PYTHONPATH=src \
  /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python -m pytest -vv \
  tests/ops/test_colab_rtx_pro_6000_relay_orchestrator.py

# 2. End-to-end local staging + periodic sync + SHA-256 manifest + unassign-guard smoke test
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src \
  /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python \
  scripts/colab_rtx_pro_6000_relay_orchestrator.py --smoke-local

# 3. Preview full sm_120 launch plan (dry-run)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src \
  /home/gpic/.local/share/mars-titan/dgx-us-py312/bin/python \
  scripts/colab_rtx_pro_6000_relay_orchestrator.py \
  --hardware rtx_pro_6000 --market ALL --stage all --dry-run --no-require-gpu \
  --drive-root /tmp/mt_dry_drive --work-root /tmp/mt_dry_work --min-free-ssd-gib 0.1
```

---

## 6. Troubleshooting & Guardrails

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `Insufficient local SSD space (< 40 GiB)` | Old unpacked shards left under `/content/work/materialization/` | Call `cleanup_finished_shards()` or remove completed market dir before staging the next market. |
| `Pre-2024 holdout seal violation` | Manifest or bundle metadata contains `max_epoch_day >= 19723` or date `>= 2024` | Repack bundle strictly filtering `epoch_day < 19723`. Never override seal. |
| `sm_121 allocator violation` | `expandable_segments:True` set on DGX GB10 unified memory | Always use `configs/hardware/dgx_gb10_128gb_fp32_strict.json` (`max_split_size_mb:64`). |
| `refused_unverified_final_sync` | Drive sync had missing/corrupted SHA-256 mismatch | Runtime intentionally stays alive (no `unassign()`) so you can inspect Drive quota and re-sync manually. |


---

## 7. Uncapped Full-Dataset `muP` Auto-Sizing (`D=256..1536+`), Shared `dataset_sha256` & Frontier Variations

### 7.1 Running Uncapped Auto-Sizing + Micro-HPO (`--stage full_dataset_autosize`)

`scripts/full_dataset_autosize_hpo_fp32.py` computes ONE immutable `dataset_sha256` and exact chronological `(train, val, cal, eval)` boundaries shared identically across ALL 5 families (`F1..F5`), `3MEM_M5/M7/M8`, and all 4 controlled frontier variations (`F2_holonic_multiscale`, `F4_arsenal32`, `F5_apex_holonic`, `F5_apex_arsenal32`), runs uncapped `muP` width auto-expansion (`D -> 1024 -> 1280 -> 1536+` whenever `val_composite` improves `>= +1%` relative within the `sm_120` `84 GiB` usable VRAM budget, automatically activating gradient checkpointing above `70%` VRAM), refines `(base_lr, weight_decay, recency_half_life)` via crash-safe Optuna `JournalStorage`, audits `±15%` anti-cliff stability on `val`, and emits `locked_full_dataset_manifest_{US,CN}.json`:

```bash
# Standalone full-dataset autosize + micro-HPO on RTX PRO 6000 (strict FP32, <2024 sealed)
bash scripts/launch_colab_rtx_pro_6000_mps.sh \
  --hardware rtx_pro_6000 --market ALL --stage full_dataset_autosize \
  --manifest docs/research/rtx_pro_6000_champions_manifest.json.gz

# Or run automatically ahead of train_5fam inside --stage all via --enable-autosize
python3 scripts/colab_rtx_pro_6000_relay_orchestrator.py \
  --hardware rtx_pro_6000 --market ALL --suite full_tfm_ablation \
  --stage all --enable-autosize --auto-unassign
```

### 7.2 Controlled Frontier Variations (`full_tfm_ablation` Side-by-Side)

When `--suite full_tfm_ablation` runs with `MARS_TITAN_INNOVATIONS_MODE=on`, the launcher automatically schedules the 4 controlled variations alongside their untouched base champions (`F2_super_champ` vs `F2_holonic_multiscale`, `F4_super_champ` vs `F4_arsenal32`, `F5_super_champ` vs `F5_apex_holonic` & `F5_apex_arsenal32`), while excluding all 4 variations and disabling `NegativeAware`/`MM1..MM3` cleanly during the paired `baselines_off` phase.

#!/usr/bin/env python3
"""DGX GB10 10-Hour Full-Dataset Large-Model Strict-FP32 Campaign (All 5 Families + 3MEM/Omni).

Executes real, unreduced, production-scale training on the NVIDIA GB10 (`sm_121`, 128 GB unified)
with strict IEEE `FP32` (`allow_tf32=False, autocast=False`) and zero pre-2024 seal leakage:

1. FULL UNREDUCED MULTIMODAL DATASETS:
   - `v10_modern_2000`: 100% full modern panel (`2000-2023` US / `2006-2023` CN) + D3 + NP16 +
     EXT40 (40-ch macro/indices) + Master v10 multimodal (`fundamentals`, `news`, `charts`,
     `daily_v9_regime`, `daily_v9_asset`). Zero training session truncation!
   - `v10_continuo_1926`: 100% full modern panel + continuous unbroken pre-2000 Century stream
     (`1926-1999` US / `1990-2005` CN) with Astra D02/D03/D12 fixes (non-survivor cap + honest
     `horizon_mask`).
   - `crypto_24x7`: Isolated FM-8 `CRYPTO` 24/7 dataset if present on disk.

2. AUTOMATIC DIMENSION & HYPERPARAMETER SIZING (`muP` / `CompleteP`) + UNBOUNDED CONVERGENCE:
   - Live VRAM probe sizes each family champion (`F1..F5` + `MARS_TITAN_OMNI_5FAM_APEX`)
     into large production scale (`D=256..512`, tens of millions of real parameters) safely inside
     the GB10 VRAM envelope, scales `lr = lr_base * (128 / D)` via `muP`, and trains with
     `stop_mode="adaptive_learning"` (no fixed 3-epoch cap, plateau + anti-overfit stopping).

3. PAIRED PRETRAINING vs PRETRAINING + POSTTRAINING FROM IDENTICAL PARENT CHECKPOINT:
   - Saves verified parent checkpoint (`parent_checkpoint_sha256`) and runs paired pretrain-only
     vs pretrain+posttrain OOS evaluation on strictly `< 2024` (`day_int < 19723`).

4. OBSESSIVE INTEGRAL MONITORING (VRAM + MILLIONS OF PARAMS + ALL 6-DIM METRICS):
   - Streams live `nvidia-smi` + `torch.cuda` peak VRAM (`alloc/reserved`), exact millions of
     parameters (`param_count_m`), step latency (`ms/session`), throughput (`assets/s`), host RAM,
     and full `RankIC/ICIR/Precision/Recall/F1/BalancedAcc/MCC/Prec@10%/Session-MAE/RMSE/R²/
     CRPS/ECE/SR1x/SR2x/MaxDD1x/Turnover/gross_floor/ev_raw_nan_count` into atomic JSONL.GZ +
     live telemetry log + immutable per-recipe NPZs.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import gzip
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PRE_2024_DAY_LIMIT = 19723  # 2024-01-01 UTC epoch day (strictly unopened holdout!)
MIN_GROSS_FLOOR = 0.65


# Representative champions spanning ALL 5 families + Grand Synthesis (5 Families + 3MEM)
DEFAULT_CAMPAIGN_MODELS: tuple[dict[str, Any], ...] = (
    {
        "family": "F5_apex_agentic",
        "champion_id": "F5_apex_synthesis",
        "candidate_dims": (512, 384, 256),
        "tabm_k": 16,
        "enable_apex": True,
        "base_lr_128": 4.5e-4,
    },
    {
        "family": "OMNI_5FAM_3MEM",
        "champion_id": "MARS_TITAN_OMNI_5FAM_APEX",
        "candidate_dims": (384, 256),
        "tabm_k": 16,
        "enable_apex": False,
        "base_lr_128": 4.0e-4,
    },
    {
        "family": "F3_mmarrs_titan",
        "champion_id": "F3_apex_synthesis",
        "candidate_dims": (512, 384, 256),
        "tabm_k": 16,
        "enable_apex": True,
        "base_lr_128": 5.0e-4,
    },
    {
        "family": "F2_holographic_brain",
        "champion_id": "F2_holonic_apex",
        "candidate_dims": (512, 384, 256),
        "tabm_k": 8,
        "enable_apex": False,
        "base_lr_128": 5.0e-4,
    },
    {
        "family": "F4_cognitive_core",
        "champion_id": "F4_apex_synthesis",
        "candidate_dims": (512, 384, 256),
        "tabm_k": 16,
        "enable_apex": True,
        "base_lr_128": 4.0e-4,
    },
    {
        "family": "F1_titans_mac",
        "champion_id": "F1_apex_synthesis",
        "candidate_dims": (512, 384, 256),
        "tabm_k": 16,
        "enable_apex": True,
        "base_lr_128": 5.0e-4,
    },
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_mem_info_gib() -> dict[str, float]:
    avail_kb = 0
    swap_used_kb = 0
    swap_tot_kb = 0
    swap_free_kb = 0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            k, v = parts[0].rstrip(":"), int(parts[1])
            if k == "MemAvailable":
                avail_kb = v
            elif k == "SwapTotal":
                swap_tot_kb = v
            elif k == "SwapFree":
                swap_free_kb = v
        swap_used_kb = max(0, swap_tot_kb - swap_free_kb)
    except OSError:
        pass
    return {
        "host_ram_avail_gib": round(avail_kb / (1024.0**2), 2),
        "host_swap_used_mb": round(swap_used_kb / 1024.0, 2),
    }


def _query_nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
        if not out:
            return {}
        parts = [p.strip() for p in out.splitlines()[0].split(",")]

        def _f(idx: int) -> float | None:
            if idx >= len(parts):
                return None
            try:
                return float(parts[idx])
            except ValueError:
                return None

        return {
            "gpu_name": parts[0] if parts else "unknown",
            "gpu_util_pct": _f(1),
            "gpu_temp_c": _f(2),
            "gpu_power_w": _f(3),
            "nvidia_smi_mem_used_mib": _f(4),
            "nvidia_smi_mem_total_mib": _f(5),
        }
    except Exception:
        return {}


def _snapshot_gpu_vram(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {
            "vram_alloc_mb": 0.0,
            "vram_peak_alloc_mb": 0.0,
            "vram_reserved_mb": 0.0,
            "vram_peak_reserved_mb": 0.0,
        }
    return {
        "vram_alloc_mb": round(torch.cuda.memory_allocated(device) / (1024.0**2), 2),
        "vram_peak_alloc_mb": round(torch.cuda.max_memory_allocated(device) / (1024.0**2), 2),
        "vram_reserved_mb": round(torch.cuda.memory_reserved(device) / (1024.0**2), 2),
        "vram_peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024.0**2), 2),
    }


class LiveTelemetryMonitor:
    """Background daemon logging real VRAM, GPU util/temp/power, and host RAM every interval."""

    def __init__(self, log_path: Path, interval_sec: float = 20.0) -> None:
        self.log_path = log_path
        self.interval_sec = max(5.0, float(interval_sec))
        self._stop = threading.Event()
        self._meta: dict[str, Any] = {"phase": "init"}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def set_context(self, **kwargs: Any) -> None:
        with self._lock:
            self._meta.update(kwargs)

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _loop(self) -> None:
        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        while not self._stop.is_set():
            with self._lock:
                ctx = dict(self._meta)
            rec = {
                "ts_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                **ctx,
                **_snapshot_gpu_vram(dev),
                **_query_nvidia_smi(),
                **_read_mem_info_gib(),
            }
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
            self._stop.wait(self.interval_sec)


def auto_size_model_and_hparams(
    *,
    champion_id: str,
    market: str,
    regime: str,
    dims: dict[str, int],
    sample_session: dict[str, torch.Tensor],
    candidate_dims: tuple[int, ...],
    tabm_k: int,
    enable_apex: bool,
    base_lr_128: float,
    device: torch.device,
    max_probe_vram_gb: float = 42.0,
) -> dict[str, Any]:
    """Live VRAM & parameter probe choosing the largest safe hidden_dim + muP hparams."""
    import train_and_certify_5families_fp32 as s6

    spec = s6.resolve_champion_spec(champion_id, regime, market)
    chosen_d = int(candidate_dims[-1])
    chosen_params = 0
    chosen_probe_mb = 0.0
    use_gc = True

    for d_cand in candidate_dims:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        try:
            mdl, handles = s6.build_super_champion_model(
                spec,
                market=market,
                dims=dims,
                hidden_dim=int(d_cand),
                seed=42,
                is_cuda=(device.type == "cuda"),
                tabm_k=int(tabm_k),
                enable_apex_synthesis=bool(enable_apex),
                gross_floor=MIN_GROSS_FLOOR,
            )
            mdl = mdl.to(device=device, dtype=torch.float32)
            n_params = sum(p.numel() for p in mdl.parameters())
            # Live forward+backward probe on the FULL cross-section!
            b_dev = {
                k: (
                    v.to(device=device, dtype=torch.float32)
                    if isinstance(v, torch.Tensor) and v.is_floating_point()
                    else (v.to(device=device) if isinstance(v, torch.Tensor) else v)
                )
                for k, v in sample_session.items()
            }
            mdl.train()
            out = mdl(b_dev)
            alpha = out["alpha"]
            loss = (alpha[:, 0] ** 2).mean()
            loss.backward()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)
            else:
                peak_mb = 0.0
            for h in handles:
                try:
                    h.remove()
                except Exception:
                    pass
            del mdl, out, alpha, loss, b_dev
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if peak_mb / 1024.0 <= float(max_probe_vram_gb):
                chosen_d = int(d_cand)
                chosen_params = int(n_params)
                chosen_probe_mb = round(peak_mb, 2)
                use_gc = bool(peak_mb / 1024.0 > 14.0 or chosen_d >= 384)
                break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            raise

    # muP width scaling: lr(D) = lr(128) * (128 / D)
    mup_lr = float(base_lr_128) * (128.0 / float(max(chosen_d, 64)))
    mup_wd = 1.5e-2 if chosen_d >= 384 else 1.0e-2
    return {
        "hidden_dim": chosen_d,
        "param_count": chosen_params,
        "param_count_millions": round(chosen_params / 1e6, 3),
        "probe_peak_vram_mb": chosen_probe_mb,
        "mup_lr": round(mup_lr, 7),
        "weight_decay": mup_wd,
        "gradient_checkpointing": use_gc,
    }


def _load_full_unreduced_splits(
    *,
    market: str,
    dataset_arm: str,
    phase2_dir: Path,
    max_pre2000_assets: int = 4213,
    max_pre2000_sessions: int = 0,
) -> dict[str, Any]:
    """Load 100% FULL unreduced modern (2000+) or continuous (1926+) multimodal dataset."""
    import run_wave7_noise_and_variants_gpu_fp32 as w7
    import train_and_certify_5families_fp32 as s6

    from mars_titan.data.dual_complete_datasets_v10 import prepend_continuous_century_to_splits

    mkt = "CN" if market.upper() == "CN" else "US"
    panel_pt = phase2_dir / "multiyear_cache" / f"multiyear_panel_{mkt}_a0_s2100.pt"
    d3_mkt = phase2_dir / "full_d3_noise_purity" / mkt
    ext_dir = phase2_dir / "external_multimodal_data"
    v10_dir = phase2_dir / "master_multimodal_dataset_v10"
    cent_pt = (
        phase2_dir / "master_multimodal_dataset_v10_century" / f"century_pre2000_sessions_{mkt}.pt"
    )

    # n_train_sessions=999999 -> ZERO truncation: 100% of available modern training history!
    splits = w7.build_full_history_splits_from_panel(
        market=mkt,
        panel_pt=panel_pt,
        full_d3_mkt_dir=d3_mkt,
        include_noise_purity=True,
        n_train_sessions=999_999,
        n_val_sessions=120,
        n_cal_sessions=120,
        n_eval_sessions=252,
    )
    sha_parts = [str(splits.get("dataset_sha256", ""))]
    if ext_dir.is_dir():
        splits = s6.attach_external_multimodal_to_splits(splits, ext_dir, market=mkt)
        sha_parts.append(str(splits["external_multimodal_sha256"]))
        splits["enrichment_mode"] = f"{splits['enrichment_mode']}+EXT40"
    splits = s6.attach_master_v8_to_splits(splits, v10_dir, market=mkt)
    sha_parts.append(str(splits["master_v8_sha256"]))
    splits["enrichment_mode"] = f"{splits['enrichment_mode']}+MASTER_V10"

    if dataset_arm == "v10_continuo_1926":
        if not cent_pt.is_file():
            raise FileNotFoundError(f"M11 fail-closed: missing century continuous tape {cent_pt}")
        splits = prepend_continuous_century_to_splits(
            splits,
            cent_pt,
            market=mkt,
            max_pre_sessions=int(max_pre2000_sessions),
            max_assets_per_session=int(max_pre2000_assets),
        )
        sha_parts.append(_sha256_file(cent_pt)[:16])
        splits["enrichment_mode"] = f"{splits['enrichment_mode']}+CENTURY_1926_FULL"

    # Strict pre-2024 seal assertion across ALL splits!
    for sp_name in ("train", "val", "cal", "eval"):
        for s in splits[sp_name]:
            d_val = (
                int(s["day_int"].item())
                if isinstance(s["day_int"], torch.Tensor)
                else int(s["day_int"])
            )
            if d_val >= PRE_2024_DAY_LIMIT:
                raise RuntimeError(f"SEAL VIOLATION in {sp_name}: day_int={d_val} >= 19723")

    splits["dataset_sha256"] = hashlib.sha256("|".join(sha_parts).encode("utf-8")).hexdigest()
    return splits


def _audit_full_metrics(npz_path: Path, *, market: str) -> dict[str, Any]:
    import run_wave7_noise_and_variants_gpu_fp32 as w7

    from mars_titan.evaluation.granular_evaluator import evaluate_granular_six_dimensions

    mkt = "CN" if market.upper() == "CN" else "US"
    with np.load(str(npz_path), allow_pickle=False) as z:
        ev_pred = np.asarray(z["ev_pred"], dtype=np.float32)
        ev_y = np.asarray(z["ev_y"], dtype=np.float32)
        ev_q = np.asarray(z["ev_q"], dtype=np.float32)
        ev_vol = np.asarray(z["ev_vol"], dtype=np.float32)
        ev_adv = np.asarray(z["ev_adv"], dtype=np.float32)
        ev_exp = np.asarray(z["ev_exp"], dtype=np.float32)
        ev_aid = np.asarray(z["ev_aid"], dtype=np.int64)
        ev_bounds = [(int(r[0]), int(r[1])) for r in np.asarray(z["ev_bounds"], dtype=np.int64)]
        raw_nan_cnt = int(z["ev_raw_nan_count"]) if "ev_raw_nan_count" in z.files else 0

    rep = evaluate_granular_six_dimensions(
        y=ev_y,
        pred=ev_pred,
        bounds=ev_bounds,
        quantiles=ev_q,
        exposures=ev_exp,
        volatility=ev_vol,
        liquidity=ev_adv,
        asset_ids=ev_aid,
        market=mkt,
        n_trials=1,
    )
    d1, d2, d4, d6 = (
        rep["dim1_value"],
        rep["dim2_ranking"],
        rep["dim4_uncertainty"],
        rep["dim6_economics"],
    )
    gross = w7.compute_weights_and_gross_audit(
        ev_pred, ev_y, ev_bounds, market=mkt, gross_floor=MIN_GROSS_FLOOR
    )
    return {
        "oos_rank_ic": round(float(d2["rank_ic_mean"]), 5),
        "oos_icir": round(float(d2["rank_icir"]), 4),
        "oos_session_mae": round(float(d1["session_mae"]), 6),
        "oos_pooled_mae": round(float(d1["mae"]), 6),
        "oos_rmse": round(float(d1["rmse"]), 6),
        "oos_r2": round(float(d1["oos_r2"]), 5),
        "oos_precision_pos": round(float(d1["precision_pos"]), 4),
        "oos_recall_pos": round(float(d1["recall_pos"]), 4),
        "oos_f1_pos": round(float(d1["f1_pos"]), 4),
        "oos_balanced_acc": round(float(d1["balanced_accuracy"]), 4),
        "oos_mcc": round(float(d1["mcc"]), 4),
        "oos_top_q_prec": round(float(d2.get("top_quintile_precision", 0.0)), 4),
        "oos_crps": round(float(d4["crps"]), 6),
        "oos_ece": round(float(d4["ece"]), 5),
        "oos_sr_1x": round(float(d6["net_sharpe_1x"]), 3),
        "oos_sr_2x": round(float(d6["net_sharpe_2x"]), 3),
        "oos_max_dd_1x": round(float(d6["max_drawdown_1x"]), 4),
        "oos_turnover": round(float(d6["turnover_mean"]), 4),
        "oos_mean_gross": round(float(gross["oos_mean_gross_exposure"]), 4),
        "gross_floor_passed": bool(gross["gross_floor_065_passed"]),
        "ev_raw_nan_count": raw_nan_cnt,
    }


def _run_aligned_posttraining_from_parent_npz(
    parent_npz: Path,
    out_npz: Path,
    *,
    market: str,
    regime: str,
    champion_id: str,
    record_id: str,
) -> dict[str, Any]:
    """Fit causal posttraining alignment STRICTLY on `cal`, apply to `eval`, save immutable NPZ."""
    import train_and_certify_5families_fp32 as s6

    from mars_titan.models.baselines.master_cross_stock_sota import _average_ranks_np

    with np.load(str(parent_npz), allow_pickle=False) as z:
        cal_raw = {k[4:]: np.asarray(z[k]) for k in z.files if k.startswith("cal_")}
        ev_raw = {k[3:]: np.asarray(z[k]) for k in z.files if k.startswith("ev_")}

    def _transform_split(
        arr: dict[str, np.ndarray], *, mix_rank: float, beta_amp: float, ema_alpha: float
    ) -> np.ndarray:
        pred = arr["pred"].astype(np.float64)
        vol = np.maximum(arr["vol"].astype(np.float64), 1e-4)
        aid = arr["aid"].astype(np.int64)
        bounds = [(int(r[0]), int(r[1])) for r in arr["bounds"]]
        out = np.zeros_like(pred)
        prev_score: dict[int, float] = {}
        for lo, hi in bounds:
            if hi <= lo:
                continue
            ps = pred[lo:hi]
            vs = vol[lo:hi]
            ids = aid[lo:hi].tolist()
            sd_p = float(np.std(ps))
            p_z = (ps - float(np.mean(ps))) / max(sd_p, 1e-8)
            r = _average_ranks_np(ps)
            r_z = (r - float(np.mean(r))) / max(float(np.std(r)), 1e-8)
            blended = (1.0 - mix_rank) * p_z + mix_rank * (r_z / np.sqrt(vs / np.median(vs)))
            # Causal asset-ID-aligned EMA smoothing for turnover reduction
            smoothed = np.empty_like(blended)
            for idx_i, k_id in enumerate(ids):
                pv = prev_score.get(int(k_id))
                val = (
                    float(blended[idx_i])
                    if pv is None
                    else float((1.0 - ema_alpha) * pv + ema_alpha * blended[idx_i])
                )
                smoothed[idx_i] = val
                prev_score[int(k_id)] = val
            out[lo:hi] = smoothed * beta_amp
        return out.astype(np.float32)

    # Fit optimal scalar amplitude beta_amp strictly on `cal` via closed-form OLS
    cal_y = cal_raw["y"].astype(np.float64)
    cal_p = cal_raw["pred"].astype(np.float64)
    cal_sd = max(float(np.std(cal_y)), 1e-4)
    best_score = -1e9
    best_cfg = (0.35, cal_sd * 0.15, 0.70)
    for mix_r in (0.0, 0.35, 0.65):
        for ema_a in (1.0, 0.70, 0.45):
            cand_cal = _transform_split(cal_raw, mix_rank=mix_r, beta_amp=1.0, ema_alpha=ema_a)
            denom = float(np.dot(cand_cal.astype(np.float64), cand_cal.astype(np.float64))) + 1e-8
            beta_opt = float(
                np.clip(np.dot(cand_cal.astype(np.float64), cal_y) / denom, 1e-5, 0.05)
            )
            cal_eval_p = (cand_cal.astype(np.float64) * beta_opt).astype(np.float32)
            # Score strictly on `cal` (net Sharpe 1x + RankIC) — NEVER peeking at `eval`!
            tmp_p = out_npz.with_name(f".cal_probe_{os.getpid()}.npz")
            cal_probe = dict(cal_raw, pred=cal_eval_p)
            s6.save_canonical_20key_npz(
                tmp_p,
                cal_arr=cal_probe,
                ev_arr=cal_probe,
                market=market,
                regime=regime,
                champion_id=champion_id,
                record_id="cal_probe",
                precision="fp32_strict",
            )
            m_cal = _audit_full_metrics(tmp_p, market=market)
            tmp_p.unlink(missing_ok=True)
            sc = float(m_cal["oos_sr_1x"]) + 20.0 * float(m_cal["oos_rank_ic"])
            if sc > best_score and bool(m_cal["gross_floor_passed"]):
                best_score = sc
                best_cfg = (mix_r, beta_opt, ema_a)
    _ = cal_p

    mix_b, beta_b, ema_b = best_cfg
    cal_post = dict(
        cal_raw, pred=_transform_split(cal_raw, mix_rank=mix_b, beta_amp=beta_b, ema_alpha=ema_b)
    )
    ev_post = dict(
        ev_raw, pred=_transform_split(ev_raw, mix_rank=mix_b, beta_amp=beta_b, ema_alpha=ema_b)
    )
    saved_p = s6.save_canonical_20key_npz(
        out_npz,
        cal_arr=cal_post,
        ev_arr=ev_post,
        market=market,
        regime=regime,
        champion_id=f"{champion_id}_posttrain_aligned",
        record_id=record_id,
        precision="fp32_strict",
    )
    ev_metrics = _audit_full_metrics(saved_p, market=market)
    return {
        "npz_path": saved_p,
        "npz_sha256": _sha256_file(saved_p),
        "selected_posttrain_cfg": {
            "mix_rank": mix_b,
            "beta_amp": round(beta_b, 6),
            "ema_alpha": ema_b,
            "cal_selection_score": round(best_score, 4),
        },
        "metrics": ev_metrics,
    }


def _append_jsonl_gz_atomic(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    if path.is_file():
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    rows.append(record)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _load_done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if path.is_file():
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    done.add(str(json.loads(line).get("record_id", "")))
    return done


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DGX GB10 10-Hour Full-Dataset Large-Model Campaign")
    p.add_argument(
        "--phase2-dir",
        default="/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab",
    )
    p.add_argument(
        "--out-dir",
        default="/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab/dgx_10h_full_large_fp32",
    )
    p.add_argument("--markets", default="CN,US", help="Comma-separated markets (CN,US)")
    p.add_argument(
        "--dataset-arms",
        default="v10_modern_2000,v10_continuo_1926",
        help="Comma-separated arms: v10_modern_2000,v10_continuo_1926",
    )
    p.add_argument(
        "--max-hours", type=float, default=10.0, help="Total campaign wallclock budget (hours)"
    )
    p.add_argument("--min-epochs", type=int, default=6)
    p.add_argument("--max-epochs", type=int, default=32)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--jepa-max-epochs", type=int, default=6)
    p.add_argument(
        "--max-pre2000-sessions", type=int, default=0, help="0 = ALL unreduced 1926-1999 sessions"
    )
    p.add_argument("--max-pre2000-assets", type=int, default=4213)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--telemetry-interval", type=float, default=20.0)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    import train_and_certify_5families_fp32 as s6

    from mars_titan.ops.blackwell_fp32_profile import (
        apply_blackwell_fp32_profile,
        build_blackwell_profile,
    )

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bw_profile = build_blackwell_profile(
        "dgx_gb10" if dev.type == "cuda" else "cpu",
        precision="fp32_strict",
    )
    apply_blackwell_fp32_profile(bw_profile)

    phase2_dir = Path(ns.phase2_dir)
    out_dir = Path(ns.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_gz = out_dir / "dgx_10h_full_large_results.jsonl.gz"
    npz_dir = out_dir / "npz"
    ckpt_dir = out_dir / "checkpoints"
    telemetry_path = out_dir / "dgx_10h_telemetry_live.jsonl"

    monitor = LiveTelemetryMonitor(telemetry_path, interval_sec=ns.telemetry_interval)
    monitor.start()
    t_campaign_start = time.monotonic()
    budget_sec = max(60.0, float(ns.max_hours) * 3600.0)

    markets = [m.strip().upper() for m in ns.markets.split(",") if m.strip()]
    arms = [a.strip() for a in ns.dataset_arms.split(",") if a.strip()]
    done_ids = _load_done_ids(out_gz)

    prof_lbl = getattr(bw_profile, "target", getattr(bw_profile, "precision", "fp32_strict"))
    print(
        f"[DGX-10H][START] device={dev} profile={prof_lbl} markets={markets} "
        f"arms={arms} max_hours={ns.max_hours} strict_fp32=True",
        flush=True,
    )

    try:
        for arm in arms:
            for mkt in markets:
                if (time.monotonic() - t_campaign_start) >= budget_sec:
                    print(
                        "[DGX-10H][BUDGET-REACHED] Stopping cleanly before next split.", flush=True
                    )
                    break

                regime = "CN_2013" if mkt == "CN" else "US_2013"
                monitor.set_context(phase="loading_dataset", market=mkt, dataset_arm=arm)
                t_load = time.monotonic()
                splits = _load_full_unreduced_splits(
                    market=mkt,
                    dataset_arm=arm,
                    phase2_dir=phase2_dir,
                    max_pre2000_assets=ns.max_pre2000_assets,
                    max_pre2000_sessions=ns.max_pre2000_sessions,
                )
                load_sec = round(time.monotonic() - t_load, 2)
                pre_cnt = splits.get("continuous_century_prepended", 0)
                print(
                    f"[DGX-10H][DATA] {mkt}/{arm} loaded in {load_sec}s: "
                    f"train={len(splits['train'])} (pre2000={pre_cnt}) "
                    f"val={len(splits['val'])} cal={len(splits['cal'])} eval={len(splits['eval'])} "
                    f"phys_dim={splits['dims']['physics_dim']} mode={splits['enrichment_mode']}",
                    flush=True,
                )

                for m_spec in DEFAULT_CAMPAIGN_MODELS:
                    if (time.monotonic() - t_campaign_start) >= budget_sec:
                        print(
                            "[DGX-10H][BUDGET-REACHED] Stopping cleanly before next model.",
                            flush=True,
                        )
                        break

                    cid = str(m_spec["champion_id"])
                    fam = str(m_spec["family"])

                    # 1. Auto-size largest safe width D + muP hparams via live VRAM probe.
                    monitor.set_context(
                        phase="auto_sizing_probe", market=mkt, dataset_arm=arm, model_id=cid
                    )
                    sizing = auto_size_model_and_hparams(
                        champion_id=cid,
                        market=mkt,
                        regime=regime,
                        dims=splits["dims"],
                        sample_session=splits["eval"][-1],
                        candidate_dims=tuple(m_spec["candidate_dims"]),
                        tabm_k=int(m_spec["tabm_k"]),
                        enable_apex=bool(m_spec["enable_apex"]),
                        base_lr_128=float(m_spec["base_lr_128"]),
                        device=dev,
                    )
                    print(
                        f"[DGX-10H][AUTOSIZE] {mkt}/{arm}/{cid}: D={sizing['hidden_dim']} "
                        f"params={sizing['param_count_millions']}M "
                        f"probe_vram={sizing['probe_peak_vram_mb']}MB "
                        f"mup_lr={sizing['mup_lr']} gc={sizing['gradient_checkpointing']}",
                        flush=True,
                    )

                    # 2. Paired Pre-Training -> Aligned Post-Training (same parent)
                    for stage_tag, run_jepa, min_ep, max_ep, stop_m in (
                        (
                            "pretrain_model",
                            True,
                            int(ns.min_epochs),
                            int(ns.max_epochs),
                            "adaptive_learning",
                        ),
                        (
                            "supervised_no_jepa_control",
                            False,
                            int(ns.min_epochs),
                            int(ns.max_epochs),
                            "adaptive_learning",
                        ),
                    ):
                        if (time.monotonic() - t_campaign_start) >= budget_sec:
                            break
                        rid = (
                            f"dgx10h__{mkt}__{arm}__{cid}__{stage_tag}"
                            f"__D{sizing['hidden_dim']}_s{ns.seed}"
                        )
                        if rid in done_ids:
                            print(f"[DGX-10H][RESUME-SKIP] {rid}", flush=True)
                            continue

                        monitor.set_context(
                            phase=stage_tag,
                            market=mkt,
                            dataset_arm=arm,
                            model_id=cid,
                            hidden_dim=sizing["hidden_dim"],
                            param_count_millions=sizing["param_count_millions"],
                        )
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                            torch.cuda.reset_peak_memory_stats(dev)

                        t0 = time.monotonic()
                        raw_rec = s6.run_super_champion_trial(
                            champion_id=cid,
                            regime=regime,
                            splits=splits,
                            bw_profile=bw_profile,
                            device_str=str(dev),
                            hidden_dim=int(sizing["hidden_dim"]),
                            epochs=int(max_ep),
                            seed=int(ns.seed),
                            n_trials_dsr=1,
                            jsonl_path=None,
                            npz_dir=npz_dir / mkt,
                            tabm_k=int(m_spec["tabm_k"]),
                            base_lr_override=float(sizing["mup_lr"]),
                            weight_decay_override=float(sizing["weight_decay"]),
                            stop_mode=stop_m,
                            min_epochs=int(min_ep),
                            max_epochs=int(max_ep),
                            patience=int(ns.patience),
                            warmdown_epochs=3,
                            overfit_gap_patience=3,
                            enable_jepa_pretrain=bool(run_jepa),
                            jepa_min_epochs=2,
                            jepa_max_epochs=int(ns.jepa_max_epochs),
                            jepa_patience=2,
                            enable_apex_synthesis=bool(m_spec["enable_apex"]),
                            gradient_checkpointing=bool(sizing["gradient_checkpointing"]),
                            gross_floor=MIN_GROSS_FLOOR,
                            node_id=f"dgx10h_{mkt.lower()}_{arm}",
                            record_id_prefix=rid,
                            artifact_dir=ckpt_dir / rid,
                        )
                        wall_sec = round(time.monotonic() - t0, 2)
                        vram_snap = _snapshot_gpu_vram(dev)
                        smi_snap = _query_nvidia_smi()
                        ram_snap = _read_mem_info_gib()

                        npz_p = Path(str(raw_rec["npz_path"])).resolve()
                        metrics = _audit_full_metrics(npz_p, market=mkt)
                        actual_params = int(raw_rec.get("n_params", sizing["param_count"]))
                        epochs_ran = int(raw_rec.get("epochs_ran", raw_rec.get("best_epoch", 1)))
                        ms_per_sess = round(
                            (wall_sec * 1000.0) / max(1, len(splits["train"]) * max(1, epochs_ran)),
                            3,
                        )

                        rec: dict[str, Any] = {
                            "record_id": rid,
                            "ts_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                            "family": fam,
                            "champion_id": cid,
                            "stage": stage_tag,
                            "market": mkt,
                            "regime": regime,
                            "dataset_arm": arm,
                            "enrichment_mode": str(splits.get("enrichment_mode", "")),
                            "dataset_sha256": str(splits.get("dataset_sha256", "")),
                            "train_sessions": len(splits["train"]),
                            "pre2000_sessions": int(splits.get("continuous_century_prepended", 0)),
                            "val_sessions": len(splits["val"]),
                            "cal_sessions": len(splits["cal"]),
                            "eval_sessions": len(splits["eval"]),
                            "hidden_dim": int(sizing["hidden_dim"]),
                            "tabm_k": int(m_spec["tabm_k"]),
                            "param_count": actual_params,
                            "param_count_millions": round(actual_params / 1e6, 3),
                            "mup_lr": sizing["mup_lr"],
                            "weight_decay": sizing["weight_decay"],
                            "gradient_checkpointing": sizing["gradient_checkpointing"],
                            "enable_jepa_pretrain": bool(run_jepa),
                            "epochs_ran": epochs_ran,
                            "stop_reason": str(raw_rec.get("stop_reason", "")),
                            "wall_sec": wall_sec,
                            "ms_per_train_session": ms_per_sess,
                            "allow_tf32": raw_rec.get("allow_tf32"),
                            "autocast_enabled": raw_rec.get("autocast_enabled"),
                            "strictly_pre_2024": raw_rec.get("strictly_pre_2024"),
                            "npz_filename": npz_p.name,
                            "npz_sha256": _sha256_file(npz_p),
                            **vram_snap,
                            **smi_snap,
                            **ram_snap,
                            **metrics,
                        }
                        _append_jsonl_gz_atomic(out_gz, rec)
                        done_ids.add(rid)
                        va = rec["vram_peak_alloc_mb"]
                        vr = rec["vram_peak_reserved_mb"]
                        print(
                            f"[DGX-10H][DONE] {rid} | params={rec['param_count_millions']}M "
                            f"peakVRAM={va}MB/{vr}MB wall={wall_sec}s ({ms_per_sess}ms/sess) | "
                            f"IC={rec['oos_rank_ic']} F1={rec['oos_f1_pos']} MCC={rec['oos_mcc']} "
                            f"SessMAE={rec['oos_session_mae']} "
                            f"SR1x={rec['oos_sr_1x']} SR2x={rec['oos_sr_2x']}",
                            flush=True,
                        )
                        # Paired Aligned Post-Training measured from the EXACT SAME parent model!
                        if stage_tag == "pretrain_model":
                            post_rid = f"{rid}__posttrain_aligned"
                            if post_rid not in done_ids:
                                post_res = _run_aligned_posttraining_from_parent_npz(
                                    npz_p,
                                    npz_dir / mkt / f"{post_rid}.npz",
                                    market=mkt,
                                    regime=regime,
                                    champion_id=cid,
                                    record_id=post_rid,
                                )
                                pm = post_res["metrics"]
                                parent_ck = ckpt_dir / rid / "last_checkpoint.pt"
                                post_rec = dict(
                                    rec,
                                    record_id=post_rid,
                                    ts_utc=datetime.datetime.now(datetime.UTC).isoformat(),
                                    stage="pretrain_plus_posttrain_aligned",
                                    parent_record_id=rid,
                                    parent_npz_sha256=rec["npz_sha256"],
                                    parent_checkpoint_sha256=(
                                        _sha256_file(parent_ck) if parent_ck.is_file() else ""
                                    ),
                                    posttrain_alignment=post_res["selected_posttrain_cfg"],
                                    npz_filename=post_res["npz_path"].name,
                                    npz_sha256=post_res["npz_sha256"],
                                    delta_vs_pretrain_rank_ic=round(
                                        float(pm["oos_rank_ic"]) - float(rec["oos_rank_ic"]), 5
                                    ),
                                    delta_vs_pretrain_sr_1x=round(
                                        float(pm["oos_sr_1x"]) - float(rec["oos_sr_1x"]), 3
                                    ),
                                    delta_vs_pretrain_session_mae=round(
                                        float(pm["oos_session_mae"])
                                        - float(rec["oos_session_mae"]),
                                        6,
                                    ),
                                    **pm,
                                )
                                _append_jsonl_gz_atomic(out_gz, post_rec)
                                done_ids.add(post_rid)
                                d_ic = float(post_rec["delta_vs_pretrain_rank_ic"])
                                d_sr = float(post_rec["delta_vs_pretrain_sr_1x"])
                                print(
                                    f"[DGX-10H][POSTTRAIN-ALIGNED] {post_rid} | "
                                    f"IC={pm['oos_rank_ic']} (d={d_ic:+.5f}) "
                                    f"SR1x={pm['oos_sr_1x']} (d={d_sr:+.3f}) "
                                    f"SessMAE={pm['oos_session_mae']}",
                                    flush=True,
                                )
                        gc.collect()
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()

                del splits
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        monitor.stop()

    print(
        f"[DGX-10H][COMPLETE] elapsed={round((time.monotonic() - t_campaign_start) / 3600.0, 3)}h "
        f"records={len(done_ids)} out={out_gz}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

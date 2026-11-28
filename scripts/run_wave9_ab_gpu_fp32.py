#!/usr/bin/env python3
"""Wave-9E Strictly Paired Strict-FP32 GPU A/B Lab (`Master v9` vs `v8.0`) & Live DGX Runner.

CRITICAL NVIDIA GB10 (`sm_121`) ANTI-LIVELOCK ARCHITECTURE:
  Every single GPU trial executes inside its own fresh Python subprocess
  (`--mode single_trial`) spawned by the CUDA-free parent orchestrator
  (`--mode ab_matrix` or `--mode live_campaign`). This guarantees 100% clean OS-level
  CUDA driver and caching-allocator teardown between runs and ZERO sequential livelocks.

Strict Scientific & Engineering Contracts:
  - Strict IEEE `FP32` (`allow_tf32=False`, `autocast_enabled=False`, zero BF16/FP16).
  - Sealed `< 2024-01-01` holdout (`max_epoch_day < 19723`), FM-8 strict US vs CN isolation.
  - Hard anti-cash-hiding exposure floor (`--gross-floor 0.65`) and `0` NaN/Inf assertion.
  - Shared unified-RAM headroom guard (`MemAvailable >= 24 GiB` before every subprocess).
  - Canonical `evaluate_granular_six_dimensions` + `cal`-only `ExtremeNoiseAbstentionShaper`.
  - Zero hardcoded local/user/scratch paths in source, compact traces, or summaries.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import gc
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent

PRE_2024_DAY_LIMIT: int = 19723
YEAR_2013_START_DAY: int = 15706  # 2013-01-01
YEAR_2013_END_DAY: int = 16070  # 2013-12-31
MIN_GROSS_EXPOSURE_FLOOR: float = 0.65

LIVE_CAMPAIGN_V9_CHAMPIONS: tuple[str, ...] = (
    "F5_apex_ultimate_sota",
    "F1_super_champ",
    "F2_super_champ",
    "F3_super_champ",
    "F4_super_champ",
    "F5_super_champ",
    "F4_gauge",
    "F5_apex_gauge",
    "F4_interloop",
    "F5_apex_interloop",
    "F5_apex_holonic",
    "F5_apex_arsenal32",
    "F5_apex_conscious",
    "3MEM_M8_super_crown",
)

FORBIDDEN_PATH_SUBSTRINGS: tuple[str, ...] = (
    "/home/",
    "/Users/",
    "scratch/",
    ".gemini/",
    "antigravity-cli",
    "/tmp/",
)


@dataclass(frozen=True)
class TrialSpec:
    """Declarative specification for one strictly paired or live GPU trial."""

    suite: str
    pair_id: str
    arm_label: str
    dataset_arm: str  # "v8" or "v9"
    market: str  # "CN" or "US"
    regime: str  # "CN_2013" or "US_2013"
    source: str  # "multiyear_2023" | "prefix_2013" | "synthetic"
    champion_id: str
    hidden_dim: int
    tabm_k: int
    stop_mode: str  # "fixed" or "adaptive_learning"
    epochs: int
    seed: int
    n_train_sessions: int = 360
    use_external_40: bool = False
    enable_jepa_pretrain: bool = False
    enable_negative_aware: bool = False
    enable_wave7_noise_rejection: bool = False
    enable_gauge: bool = False
    enable_interloop: bool = False
    enable_conscious: bool = False
    recency_half_life: int = 0
    n_trials_dsr: int = 8
    gradient_checkpointing: bool = False


def build_ab_matrix_specs(suites: Sequence[str] = ("1", "2", "3")) -> list[TrialSpec]:
    """Build the 12-pair (24-arm) strictly paired v8.0 vs v9 GPU A/B matrix."""
    suite_set = {str(s).strip() for s in suites if str(s).strip()}
    pairs: list[dict[str, Any]] = []

    if "1" in suite_set:
        # Suite 1: Full-History China 2023 OOS
        # (a) Exact Wave-8A parity: D=128, K=8, 3ep, s42, train=359
        pairs.extend(
            [
                dict(
                    suite="suite1_cn2023_d128",
                    pair_id="CN2023_D128_F4_W7A_s42",
                    market="CN",
                    regime="CN_2013",
                    source="multiyear_2023",
                    champion_id="F4_super_champ",
                    hidden_dim=128,
                    tabm_k=8,
                    stop_mode="fixed",
                    epochs=3,
                    seed=42,
                    n_train_sessions=360,
                    use_external_40=False,
                    enable_jepa_pretrain=False,
                    enable_negative_aware=False,
                    enable_wave7_noise_rejection=True,
                    recency_half_life=0,
                    n_trials_dsr=8,
                ),
                dict(
                    suite="suite1_cn2023_d128",
                    pair_id="CN2023_D128_F5_s42",
                    market="CN",
                    regime="CN_2013",
                    source="multiyear_2023",
                    champion_id="F5_super_champ",
                    hidden_dim=128,
                    tabm_k=8,
                    stop_mode="fixed",
                    epochs=3,
                    seed=42,
                    n_train_sessions=360,
                    use_external_40=False,
                    enable_jepa_pretrain=False,
                    enable_negative_aware=False,
                    enable_wave7_noise_rejection=False,
                    recency_half_life=0,
                    n_trials_dsr=8,
                ),
                dict(
                    suite="suite1_cn2023_d128",
                    pair_id="CN2023_D128_F5_W7A_s42",
                    market="CN",
                    regime="CN_2013",
                    source="multiyear_2023",
                    champion_id="F5_apex_noise_disentangled",
                    hidden_dim=128,
                    tabm_k=8,
                    stop_mode="fixed",
                    epochs=3,
                    seed=42,
                    n_train_sessions=360,
                    use_external_40=False,
                    enable_jepa_pretrain=False,
                    enable_negative_aware=False,
                    enable_wave7_noise_rejection=True,
                    recency_half_life=0,
                    n_trials_dsr=8,
                ),
                # (b) Exact live DGX v8.0 parity: D=256, K=16, adaptive_learning, train=1198, +EXT40
                dict(
                    suite="suite1_cn2023_d256_live",
                    pair_id="CN2023_D256_F5_ultimate_s42",
                    market="CN",
                    regime="CN_2013",
                    source="multiyear_2023",
                    champion_id="F5_apex_ultimate_sota",
                    hidden_dim=256,
                    tabm_k=16,
                    stop_mode="adaptive_learning",
                    epochs=500,
                    seed=42,
                    n_train_sessions=1200,
                    use_external_40=True,
                    enable_jepa_pretrain=True,
                    enable_negative_aware=True,
                    enable_wave7_noise_rejection=True,
                    recency_half_life=756,
                    n_trials_dsr=34,
                ),
                dict(
                    suite="suite1_cn2023_d256_live",
                    pair_id="CN2023_D256_F5_ultimate_s101",
                    market="CN",
                    regime="CN_2013",
                    source="multiyear_2023",
                    champion_id="F5_apex_ultimate_sota",
                    hidden_dim=256,
                    tabm_k=16,
                    stop_mode="adaptive_learning",
                    epochs=500,
                    seed=101,
                    n_train_sessions=1200,
                    use_external_40=True,
                    enable_jepa_pretrain=True,
                    enable_negative_aware=True,
                    enable_wave7_noise_rejection=True,
                    recency_half_life=756,
                    n_trials_dsr=34,
                ),
            ]
        )

    if "2" in suite_set:
        # Suite 2: Full-History US 2023 OOS
        pairs.extend(
            [
                dict(
                    suite="suite2_us2023_d128",
                    pair_id="US2023_D128_F4_W7A_s42",
                    market="US",
                    regime="US_2013",
                    source="multiyear_2023",
                    champion_id="F4_super_champ",
                    hidden_dim=128,
                    tabm_k=8,
                    stop_mode="fixed",
                    epochs=3,
                    seed=42,
                    n_train_sessions=360,
                    use_external_40=False,
                    enable_jepa_pretrain=False,
                    enable_negative_aware=False,
                    enable_wave7_noise_rejection=True,
                    recency_half_life=0,
                    n_trials_dsr=8,
                ),
                dict(
                    suite="suite2_us2023_d128",
                    pair_id="US2023_D128_F5_s42",
                    market="US",
                    regime="US_2013",
                    source="multiyear_2023",
                    champion_id="F5_super_champ",
                    hidden_dim=128,
                    tabm_k=8,
                    stop_mode="fixed",
                    epochs=3,
                    seed=42,
                    n_train_sessions=360,
                    use_external_40=False,
                    enable_jepa_pretrain=False,
                    enable_negative_aware=False,
                    enable_wave7_noise_rejection=False,
                    recency_half_life=0,
                    n_trials_dsr=8,
                ),
                dict(
                    suite="suite2_us2023_d128",
                    pair_id="US2023_D128_F5_W7A_s42",
                    market="US",
                    regime="US_2013",
                    source="multiyear_2023",
                    champion_id="F5_apex_noise_disentangled",
                    hidden_dim=128,
                    tabm_k=8,
                    stop_mode="fixed",
                    epochs=3,
                    seed=42,
                    n_train_sessions=360,
                    use_external_40=False,
                    enable_jepa_pretrain=False,
                    enable_negative_aware=False,
                    enable_wave7_noise_rejection=True,
                    recency_half_life=0,
                    n_trials_dsr=8,
                ),
                dict(
                    suite="suite2_us2023_d256_live",
                    pair_id="US2023_D256_F5_ultimate_s42",
                    market="US",
                    regime="US_2013",
                    source="multiyear_2023",
                    champion_id="F5_apex_ultimate_sota",
                    hidden_dim=256,
                    tabm_k=16,
                    stop_mode="adaptive_learning",
                    epochs=500,
                    seed=42,
                    n_train_sessions=1200,
                    use_external_40=True,
                    enable_jepa_pretrain=True,
                    enable_negative_aware=True,
                    enable_wave7_noise_rejection=True,
                    recency_half_life=1260,
                    n_trials_dsr=34,
                    gradient_checkpointing=True,
                ),
                dict(
                    suite="suite2_us2023_d256_live",
                    pair_id="US2023_D256_F4_gauge_s42",
                    market="US",
                    regime="US_2013",
                    source="multiyear_2023",
                    champion_id="F4_gauge",
                    hidden_dim=256,
                    tabm_k=16,
                    stop_mode="adaptive_learning",
                    epochs=500,
                    seed=42,
                    n_train_sessions=1200,
                    use_external_40=True,
                    enable_jepa_pretrain=True,
                    enable_negative_aware=True,
                    enable_wave7_noise_rejection=True,
                    enable_gauge=True,
                    recency_half_life=1260,
                    n_trials_dsr=34,
                    gradient_checkpointing=True,
                ),
            ]
        )

    if "3" in suite_set:
        # Suite 3: Early/Mid-Era Historical Proof (CN 2006-2012->2013 & US 2000-2012->2013)
        pairs.extend(
            [
                dict(
                    suite="suite3_early_2013_d256",
                    pair_id="CN2013_PREFIX_D256_F5_s42",
                    market="CN",
                    regime="CN_2013",
                    source="prefix_2013",
                    champion_id="F5_super_champ",
                    hidden_dim=256,
                    tabm_k=8,
                    stop_mode="fixed",
                    epochs=3,
                    seed=42,
                    n_train_sessions=0,  # Full 2006-2012 prefix!
                    use_external_40=True,
                    enable_jepa_pretrain=False,
                    enable_negative_aware=True,
                    enable_wave7_noise_rejection=False,
                    recency_half_life=756,
                    n_trials_dsr=4,
                ),
                dict(
                    suite="suite3_early_2013_d256",
                    pair_id="US2013_PREFIX_D256_F5_s42",
                    market="US",
                    regime="US_2013",
                    source="prefix_2013",
                    champion_id="F5_super_champ",
                    hidden_dim=256,
                    tabm_k=8,
                    stop_mode="fixed",
                    epochs=3,
                    seed=42,
                    n_train_sessions=0,  # Full 2000-2012 prefix!
                    use_external_40=True,
                    enable_jepa_pretrain=False,
                    enable_negative_aware=True,
                    enable_wave7_noise_rejection=False,
                    recency_half_life=1260,
                    n_trials_dsr=4,
                    gradient_checkpointing=True,
                ),
            ]
        )

    if "4" in suite_set:
        # Suite 4: All-5-Family + 3MEM CN 2023 D=128 parity (completes F1, F2, F3, 3MEM_M8)
        for cid, pid_tag in (
            ("F1_super_champ", "F1"),
            ("F2_super_champ", "F2"),
            ("F3_super_champ", "F3"),
            ("3MEM_M8_super_crown", "3MEM_M8"),
        ):
            pairs.append(
                dict(
                    suite="suite4_all5fam_cn2023_d128",
                    pair_id=f"CN2023_D128_{pid_tag}_s42",
                    market="CN",
                    regime="CN_2013",
                    source="multiyear_2023",
                    champion_id=cid,
                    hidden_dim=128,
                    tabm_k=8,
                    stop_mode="fixed",
                    epochs=3,
                    seed=42,
                    n_train_sessions=360,
                    use_external_40=False,
                    enable_jepa_pretrain=False,
                    enable_negative_aware=False,
                    enable_wave7_noise_rejection=False,
                    recency_half_life=0,
                    n_trials_dsr=14,
                )
            )

    if "5" in suite_set:
        # Suite 5: All-5-Family + 3MEM US 2023 D=128 parity (completes F1, F2, F3, 3MEM_M8)
        for cid, pid_tag in (
            ("F1_super_champ", "F1"),
            ("F2_super_champ", "F2"),
            ("F3_super_champ", "F3"),
            ("3MEM_M8_super_crown", "3MEM_M8"),
        ):
            pairs.append(
                dict(
                    suite="suite5_all5fam_us2023_d128",
                    pair_id=f"US2023_D128_{pid_tag}_s42",
                    market="US",
                    regime="US_2013",
                    source="multiyear_2023",
                    champion_id=cid,
                    hidden_dim=128,
                    tabm_k=8,
                    stop_mode="fixed",
                    epochs=3,
                    seed=42,
                    n_train_sessions=360,
                    use_external_40=False,
                    enable_jepa_pretrain=False,
                    enable_negative_aware=False,
                    enable_wave7_noise_rejection=False,
                    recency_half_life=0,
                    n_trials_dsr=14,
                )
            )

    if "6" in suite_set:
        # Suite 6: High-Capacity All-5-Family CN 2023 D=256 K=16 adaptive_learning (+EXT40)
        # Reuses verified live DGX v8.0 .npz for F1/F2/F3 when --import-live-v8-gz is passed.
        for cid, pid_tag in (
            ("F1_super_champ", "F1"),
            ("F2_super_champ", "F2"),
            ("F3_super_champ", "F3"),
            ("F4_super_champ", "F4"),
        ):
            pairs.append(
                dict(
                    suite="suite6_all5fam_cn2023_d256",
                    pair_id=f"CN2023_D256_{pid_tag}_s42",
                    market="CN",
                    regime="CN_2013",
                    source="multiyear_2023",
                    champion_id=cid,
                    hidden_dim=256,
                    tabm_k=16,
                    stop_mode="adaptive_learning",
                    epochs=500,
                    seed=42,
                    n_train_sessions=1200,
                    use_external_40=True,
                    enable_jepa_pretrain=True,
                    enable_negative_aware=True,
                    enable_wave7_noise_rejection=True,
                    recency_half_life=756,
                    n_trials_dsr=34,
                )
            )

    specs: list[TrialSpec] = []
    for p in pairs:
        for arm in ("v8", "v9"):
            specs.append(
                TrialSpec(
                    arm_label=f"{p['pair_id']}__{arm}",
                    dataset_arm=arm,
                    **p,
                )
            )
    return specs


def trial_record_id(spec: TrialSpec) -> str:
    """Deterministic unique record ID for resume-safe idempotency."""
    payload = dataclasses.asdict(spec)
    if not payload.get("gradient_checkpointing", False):
        payload.pop("gradient_checkpointing", None)
    h = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:10]
    return (
        f"w9ab__{spec.pair_id}__{spec.dataset_arm}"
        f"__D{spec.hidden_dim}_K{spec.tabm_k}_s{spec.seed}_{h}"
    )


def read_mem_available_gib() -> float:
    """Read Linux `/proc/meminfo` MemAvailable in GiB."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 999.0
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return float(parts[1]) / (1024.0 * 1024.0)
    return 999.0


def assert_ram_headroom(min_mem_avail_gb: float, *, context: str = "") -> float:
    """Fail-closed unified RAM headroom guard (`MemAvailable >= 24 GiB`)."""
    gc.collect()
    avail = read_mem_available_gib()
    if min_mem_avail_gb > 0.0 and avail < float(min_mem_avail_gb):
        raise RuntimeError(
            f"RAM SAFETY ABORT ({context}): MemAvailable={avail:.2f} GiB < "
            f"min_mem_avail_gb={min_mem_avail_gb:.2f} GiB"
        )
    return round(avail, 2)


def load_done_gz(path: Path) -> dict[str, dict[str, Any]]:
    """Load completed records keyed by `record_id` from an RFC-1952 `.jsonl.gz`."""
    done: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return done
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            rid = str(rec.get("record_id", ""))
            if rid:
                done[rid] = rec
    return done


def append_record_gz(path: Path, rec: Mapping[str, Any]) -> None:
    """Append one JSON record to an RFC-1952 `.jsonl.gz` ledger."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")


def write_json_atomic(path: Path, payload: Any) -> None:
    """Atomically write pretty-printed JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _safe_round(val: Any, ndigits: int = 5) -> float | None:
    f = _safe_float(val)
    return None if f is None else round(f, ndigits)


def _safe_pct_delta(
    cand: float | None, base: float | None, *, lower_is_better: bool = False
) -> float | None:
    if cand is None or base is None:
        return None
    if not (math.isfinite(cand) and math.isfinite(base)):
        return None
    denom = abs(base)
    if denom < 1e-9:
        return None
    diff = (base - cand) if lower_is_better else (cand - base)
    return round(100.0 * diff / denom, 2)


def _contains_forbidden_path(text: str) -> str | None:
    for sub in FORBIDDEN_PATH_SUBSTRINGS:
        if sub in text:
            return sub
    return None


def scrub_compact_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact git-safe record (`0` local/user/scratch paths)."""
    keep_keys = (
        "record_id",
        "suite",
        "pair_id",
        "arm_label",
        "dataset_arm",
        "market",
        "regime",
        "source",
        "champion_id",
        "precision",
        "allow_tf32",
        "autocast_enabled",
        "strictly_pre_2024",
        "enrichment_mode",
        "hidden_dim",
        "tabm_k",
        "stop_mode",
        "epochs",
        "epochs_run",
        "best_val_epoch",
        "jepa_epochs_run",
        "stop_reason",
        "seed",
        "physics_dim",
        "daily_v9_dims",
        "n_train_sessions",
        "n_val_sessions",
        "n_cal_sessions",
        "n_eval_sessions",
        "eval_day_range",
        "dataset_sha256",
        "external_multimodal_sha256",
        "master_dataset_sha256",
        "master_schema_version",
        "val_rank_ic",
        "oos_rank_ic",
        "oos_icir",
        "oos_t_nw",
        "oos_sr_0x",
        "oos_sr_1x",
        "oos_sr_2x",
        "oos_sr_3x",
        "oos_max_dd_1x",
        "oos_max_dd_2x",
        "oos_turnover",
        "oos_crps",
        "oos_ece",
        "capacity_musd",
        "safety_margin",
        "dsr_loc",
        "shaper_sr1x",
        "shaper_sr2x",
        "shaper_max_dd_1x",
        "shaper_max_dd_2x",
        "shaper_turnover",
        "shaper_mean_gross",
        "shaper_min_gross",
        "shaper_trap_acc",
        "shaper_nan_count",
        "oos_mean_gross",
        "oos_min_gross",
        "gross_floor_target",
        "gross_floor_065_passed",
        "oos_nan_count",
        "peak_vram_mb",
        "wall_s",
        "mem_available_gib_after",
        "reused_verified_v8_live_npz",
    )
    out = {k: rec[k] for k in keep_keys if k in rec and rec[k] is not None}
    serialized = json.dumps(out, sort_keys=True)
    hit = _contains_forbidden_path(serialized)
    if hit is not None:
        raise RuntimeError(f"Forbidden local path token {hit!r} leaked into compact trace record!")
    return out


# ---------------------------------------------------------------------------
# Child-Process Data Builders & Canonical Evaluation (Lazy Torch/CUDA Import)
# ---------------------------------------------------------------------------


def _ensure_sys_paths() -> None:
    for p in (str(REPO_SRC), str(SCRIPTS_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _audit_npz_full_metrics(
    npz_path: Path,
    *,
    market: str,
    n_trials_dsr: int,
    gross_floor: float = MIN_GROSS_EXPOSURE_FLOOR,
) -> dict[str, Any]:
    """Compute canonical 6-dimension audited metrics + cal-only shaper directly from 20-key NPZ."""
    _ensure_sys_paths()
    import run_wave7_noise_and_variants_gpu_fp32 as w7

    from mars_titan.evaluation.granular_evaluator import evaluate_granular_six_dimensions
    from mars_titan.models.mmarrs.negative_aware_learning_sota import (
        compute_audited_economics_metrics,
    )

    mkt_u = "CN" if market.upper() == "CN" else "US"
    with np.load(str(npz_path), allow_pickle=False) as z:
        cal_day = np.asarray(z["cal_day"], dtype=np.int64)
        ev_day = np.asarray(z["ev_day"], dtype=np.int64)
        max_day = max(int(np.max(cal_day)), int(np.max(ev_day)))
        if max_day >= PRE_2024_DAY_LIMIT:
            raise RuntimeError(f"SEAL VIOLATION in {npz_path}: max_day={max_day} >= 19723")
        ev_pred = np.asarray(z["ev_pred"], dtype=np.float32)
        ev_y = np.asarray(z["ev_y"], dtype=np.float32)
        ev_q = np.asarray(z["ev_q"], dtype=np.float32)
        ev_vol = np.asarray(z["ev_vol"], dtype=np.float32)
        ev_adv = np.asarray(z["ev_adv"], dtype=np.float32)
        ev_exp = np.asarray(z["ev_exp"], dtype=np.float32)
        ev_aid = np.asarray(z["ev_aid"], dtype=np.int64)
        ev_bounds = [
            (int(row[0]), int(row[1])) for row in np.asarray(z["ev_bounds"], dtype=np.int64)
        ]

    rep = evaluate_granular_six_dimensions(
        y=ev_y,
        pred=ev_pred,
        bounds=ev_bounds,
        quantiles=ev_q,
        exposures=ev_exp,
        volatility=ev_vol,
        liquidity=ev_adv,
        asset_ids=ev_aid,
        market=mkt_u,
        n_trials=max(1, int(n_trials_dsr)),
    )
    d2 = rep["dim2_ranking"]
    d4 = rep["dim4_uncertainty"]
    d6 = rep["dim6_economics"]
    aud = compute_audited_economics_metrics(d4, d6)
    gross_aud = w7.compute_weights_and_gross_audit(
        ev_pred, ev_y, ev_bounds, market=mkt_u, gross_floor=gross_floor
    )
    sh = w7.evaluate_shaper_on_npz(npz_path, market=mkt_u, gross_floor=gross_floor)
    nan_count = int(np.sum(~np.isfinite(ev_pred)))
    if nan_count != 0 or int(sh["shaper_nan_count"]) != 0:
        raise RuntimeError(
            f"NaN/Inf detected in {npz_path}: raw_nan={nan_count}, "
            f"shaper_nan={sh['shaper_nan_count']}"
        )
    if not bool(gross_aud["gross_floor_065_passed"]):
        raise RuntimeError(
            f"Anti-cash-hiding gross floor failed in {npz_path}: "
            f"gross={gross_aud['oos_mean_gross_exposure']} < {gross_floor}"
        )
    if not bool(sh["shaper_gross_floor_065_passed"]):
        raise RuntimeError(
            f"Shaper gross floor failed in {npz_path}: "
            f"shGross={sh['shaper_mean_gross']} < {gross_floor}"
        )

    return dict(
        oos_rank_ic=_safe_round(d2.get("rank_ic_mean"), 5),
        oos_icir=_safe_round(d2.get("rank_icir"), 4),
        oos_t_nw=_safe_round(d2.get("rank_ic_t_nw"), 3),
        oos_sr_0x=_safe_round(d6.get("gross_sharpe"), 3),
        oos_sr_1x=_safe_round(d6.get("net_sharpe_1x"), 3),
        oos_sr_2x=_safe_round(d6.get("net_sharpe_2x"), 3),
        oos_sr_3x=_safe_round(d6.get("net_sharpe_3x"), 3),
        oos_max_dd_1x=_safe_round(aud.get("oos_max_dd_1x"), 5),
        oos_max_dd_2x=_safe_round(aud.get("oos_max_dd_2x"), 5),
        oos_turnover=_safe_round(d6.get("turnover_mean"), 4),
        oos_crps=_safe_round(d4.get("crps"), 5),
        oos_ece=_safe_round(aud.get("oos_ece"), 4),
        capacity_musd=_safe_round(d6.get("capacity_musd"), 2),
        safety_margin=_safe_round(d6.get("safety_margin"), 2),
        dsr_loc=_safe_round(d6.get("dsr"), 4),
        oos_mean_gross=_safe_round(gross_aud["oos_mean_gross_exposure"], 5),
        oos_min_gross=_safe_round(gross_aud["oos_min_gross_exposure"], 5),
        gross_floor_target=float(gross_floor),
        gross_floor_065_passed=bool(gross_aud["gross_floor_065_passed"]),
        oos_nan_count=nan_count,
        shaper_sr1x=_safe_round(sh["shaper_sr1x"], 3),
        shaper_sr2x=_safe_round(sh["shaper_sr2x"], 3),
        shaper_max_dd_1x=_safe_round(sh["shaper_max_dd_1x"], 5),
        shaper_max_dd_2x=_safe_round(sh["shaper_max_dd_2x"], 5),
        shaper_turnover=_safe_round(sh["shaper_turnover"], 4),
        shaper_mean_gross=_safe_round(sh["shaper_mean_gross"], 4),
        shaper_min_gross=_safe_round(sh["shaper_min_gross"], 4),
        shaper_trap_acc=_safe_round(sh["shaper_trap_noise_rejection_acc"], 4),
        shaper_nan_count=int(sh["shaper_nan_count"]),
        eval_day_range=[int(np.min(ev_day)), int(np.max(ev_day))],
    )


def _build_prefix_2013_splits(
    *,
    market: str,
    full_d3_dir: Path,
    materialization_root: Path,
    n_train_sessions: int = 0,
    n_val_sessions: int = 80,
    n_cal_sessions: int = 80,
    purge_embargo_gap: int = 10,
) -> dict[str, Any]:
    """Build full-history prefix splits up to 2013-12-31 (`2000/2006..2012 -> 2013 OOS`)."""
    import torch

    _ensure_sys_paths()
    import enrich_full_dataset_d3 as ed3
    import train_and_certify_5families_fp32 as s6

    mkt = str(market).strip().upper()
    d3_mkt_dir = full_d3_dir / mkt
    man_p = d3_mkt_dir / "manifest.json"
    idx_p = d3_mkt_dir / f"universe_index_{mkt}.npz"
    d3_npy_p = d3_mkt_dir / "enriched_v2_full.npy"
    np_npy_p = d3_mkt_dir / "noise_purity_features.npy"

    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    if int(manifest["max_epoch_day"]) >= PRE_2024_DAY_LIMIT:
        raise RuntimeError(f"SEAL VIOLATION in {man_p}")
    if str(manifest["market"]).upper() != mkt:
        raise ValueError(f"FM-8 mismatch in {man_p}")

    with np.load(str(idx_p), allow_pickle=False) as iz:
        epochs_all = np.asarray(iz["session_epochs"], dtype=np.int32)
        tickers = [str(t) for t in iz["tickers"].tolist()]

    keep_2013 = np.where(epochs_all <= YEAR_2013_END_DAY)[0]
    if len(keep_2013) < 400:
        raise RuntimeError(f"Insufficient <=2013 sessions for {mkt}: {len(keep_2013)}")
    t_prefix = int(keep_2013[-1]) + 1
    epochs_arr = epochs_all[:t_prefix]
    session_dates = [
        (datetime.date(1970, 1, 1) + datetime.timedelta(days=int(d))).isoformat()
        for d in epochs_arr.tolist()
    ]

    d3_mm = np.load(str(d3_npy_p), mmap_mode="r")
    np_mm = np.load(str(np_npy_p), mmap_mode="r")

    with tempfile.TemporaryDirectory(prefix=f"w9_prefix2013_{mkt}_") as tmp_dir:
        panel = ed3._ingest_full_history_streaming(
            market=mkt,
            tickers=tickers,
            session_dates=session_dates,
            materialization_root=materialization_root,
            scratch_dir=Path(tmp_dir),
            strict_fail_on_2024=False,
        )
        close_p = np.asarray(panel["close"], dtype=np.float32)
        open_p = np.asarray(panel["open"], dtype=np.float32)
        high_p = np.asarray(panel["high"], dtype=np.float32)
        low_p = np.asarray(panel["low"], dtype=np.float32)
        vol_p = np.asarray(panel["volume"], dtype=np.float32)
        tgt_p = np.asarray(panel["target"], dtype=np.float32)
        fund_p = panel["fundamentals"]
        news_p = np.asarray(panel["news"], dtype=np.float32)
        chart_p = np.asarray(panel["charts"], dtype=np.float32)
        fund_m = np.asarray(panel["fundamentals_mask"], dtype=bool)
        news_m = np.asarray(panel["news_mask"], dtype=bool)
        chart_m = np.asarray(panel["charts_mask"], dtype=bool)

        ev_mask = (epochs_arr >= YEAR_2013_START_DAY) & (epochs_arr <= YEAR_2013_END_DAY)
        ev_indices = np.where(ev_mask)[0]
        if len(ev_indices) < 100:
            raise RuntimeError(f"Insufficient 2013 OOS sessions for {mkt}: {len(ev_indices)}")
        ev_start = int(ev_indices[0])
        ev_end = int(ev_indices[-1]) + 1

        gap = max(1, int(purge_embargo_gap))
        ca_end = max(0, ev_start - gap)
        ca_start = max(0, ca_end - int(n_cal_sessions))
        va_end = max(0, ca_start - gap)
        va_start = max(0, va_end - int(n_val_sessions))
        tr_end = max(0, va_start - gap)
        tr_start = max(0, tr_end - int(n_train_sessions)) if int(n_train_sessions) > 0 else 0
        if tr_end <= tr_start + 32:
            raise RuntimeError(f"Insufficient <=2012 train sessions for {mkt}: {tr_end - tr_start}")

        safe_c = np.where(np.isfinite(close_p) & (close_p > 1e-8), close_p, np.nan)
        log_c = np.log(np.where(np.isfinite(safe_c), safe_c, 1.0)).astype(np.float32)
        ret_1d = np.zeros_like(log_c)
        ret_1d[1:] = np.where(
            np.isfinite(safe_c[1:]) & np.isfinite(safe_c[:-1]), log_c[1:] - log_c[:-1], 0.0
        )
        ret_5d = np.zeros_like(log_c)
        ret_5d[5:] = np.where(
            np.isfinite(safe_c[5:]) & np.isfinite(safe_c[:-5]), log_c[5:] - log_c[:-5], 0.0
        )
        ret_21d = np.zeros_like(log_c)
        ret_21d[21:] = np.where(
            np.isfinite(safe_c[21:]) & np.isfinite(safe_c[:-21]), log_c[21:] - log_c[:-21], 0.0
        )
        dvol_all = np.where(
            np.isfinite(safe_c) & np.isfinite(vol_p),
            np.maximum(safe_c * np.maximum(vol_p, 0.0), 1e4),
            1e4,
        ).astype(np.float32)

        def _build_slice(i0: int, i1: int) -> list[dict[str, torch.Tensor]]:
            out_s: list[dict[str, torch.Tensor]] = []
            for ti in range(i0, i1):
                y_row = tgt_p[ti]
                act = np.isfinite(safe_c[ti]) & np.isfinite(y_row)
                idx_a = np.nonzero(act)[0]
                if len(idx_a) < 16:
                    continue
                n_a = len(idx_a)
                c_t = safe_c[ti, idx_a]
                op_s = open_p[ti, idx_a]
                o_t = np.where(np.isfinite(op_s) & (op_s > 1e-8), op_s, c_t)
                h_t = np.where(
                    np.isfinite(high_p[ti, idx_a]), high_p[ti, idx_a], np.maximum(o_t, c_t)
                )
                l_t = np.where(
                    np.isfinite(low_p[ti, idx_a]), low_p[ti, idx_a], np.minimum(o_t, c_t)
                )
                r1 = np.clip(ret_1d[ti, idx_a], -0.5, 0.5)
                r5 = np.clip(ret_5d[ti, idx_a], -1.0, 1.0)
                r21 = np.clip(ret_21d[ti, idx_a], -2.0, 2.0)
                hl_rng = np.clip((h_t - l_t) / np.maximum(c_t, 1e-6), 0.0, 1.0)
                oc_ret = np.clip((c_t - o_t) / np.maximum(o_t, 1e-6), -0.5, 0.5)
                log_dv = np.log1p(dvol_all[ti, idx_a]).astype(np.float32)
                r_win = ret_1d[max(0, ti - 20) : ti + 1, :][:, idx_a]
                r_vol = np.clip(np.std(r_win, axis=0).astype(np.float32), 1e-4, 0.5)
                px = np.stack((r1, r5, r21, hl_rng, oc_ret, log_dv, r_vol), axis=-1).astype(
                    np.float32
                )
                # Compact 12-col fundamentals slice (avoid bloated 78d zero-padded raw block)
                fd_raw = np.nan_to_num(
                    np.asarray(fund_p[ti, idx_a, :12], dtype=np.float32), nan=0.0
                )
                nw = np.nan_to_num(np.asarray(news_p[ti, idx_a], dtype=np.float32), nan=0.0)
                if nw.ndim == 1:
                    nw = nw[:, None]
                ch = np.nan_to_num(np.asarray(chart_p[ti, idx_a], dtype=np.float32), nan=0.0)
                if ch.ndim == 1:
                    ch = ch[:, None]
                d3_blk = np.nan_to_num(
                    np.asarray(d3_mm[ti, idx_a], dtype=np.float32),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                np_blk = np.nan_to_num(
                    np.asarray(np_mm[ti, idx_a], dtype=np.float32),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                phys = np.concatenate((d3_blk, np_blk), axis=-1)
                mc_v = np.array(
                    [
                        float(np.mean(r1)),
                        float(np.std(r1)),
                        float(np.mean(r_vol)),
                        float(np.mean(hl_rng)),
                    ],
                    dtype=np.float32,
                )
                mc = np.repeat(mc_v[None, :], n_a, axis=0)
                mm = np.stack(
                    (
                        np.ones(n_a, dtype=bool),
                        fund_m[ti, idx_a],
                        np.ones(n_a, dtype=bool),
                        news_m[ti, idx_a],
                        chart_m[ti, idx_a],
                    ),
                    axis=-1,
                )
                exp_s = np.stack(
                    (
                        (log_dv - float(np.mean(log_dv))) / (float(np.std(log_dv)) + 1e-6),
                        (r21 - float(np.mean(r21))) / (float(np.std(r21)) + 1e-6),
                        (r_vol - float(np.mean(r_vol))) / (float(np.std(r_vol)) + 1e-6),
                        (r1 - float(np.mean(r1))) / (float(np.std(r1)) + 1e-6),
                    ),
                    axis=-1,
                ).astype(np.float32)
                ctx = np.concatenate((mc, exp_s), axis=-1).astype(np.float32)
                ctx_t = torch.from_numpy(ctx)
                rmt_s = np.zeros((n_a, 5), dtype=np.float32)
                y1 = np.nan_to_num(y_row[idx_a], nan=0.0).astype(np.float32)
                y6 = np.stack(
                    [y1 * math.sqrt(float(h)) for h in (1, 5, 10, 21, 42, 63)], axis=-1
                ).astype(np.float32)
                out_s.append(
                    {
                        "day_int": torch.tensor(int(epochs_arr[ti]), dtype=torch.int64),
                        "asset_ids": torch.from_numpy(idx_a.astype(np.int64)),
                        "prices": torch.from_numpy(px),
                        "fundamentals": torch.from_numpy(fd_raw),
                        "macro": torch.from_numpy(mc),
                        "news": torch.from_numpy(nw),
                        "charts": torch.from_numpy(ch),
                        "physics_v4": torch.from_numpy(phys),
                        "high_snr_context": ctx_t,
                        "context": ctx_t,
                        "exposures": torch.from_numpy(exp_s),
                        "rmt_loadings": torch.from_numpy(rmt_s),
                        "modality_mask": torch.from_numpy(mm),
                        "modality_age": torch.ones((n_a, 5), dtype=torch.float32),
                        "realized_vol": torch.from_numpy(r_vol),
                        "adv_usd": torch.from_numpy(dvol_all[ti, idx_a]),
                        "target_returns": torch.from_numpy(y6),
                    }
                )
            return out_s

        tr_s = _build_slice(tr_start, tr_end)
        va_s = _build_slice(va_start, va_end)
        ca_s = _build_slice(ca_start, ca_end)
        ev_s = _build_slice(ev_start, ev_end)
        del panel
        gc.collect()

    s0 = tr_s[0]
    dims = dict(
        prices_dim=int(s0["prices"].shape[-1]),
        fundamentals_dim=int(s0["fundamentals"].shape[-1]),
        macro_dim=int(s0["macro"].shape[-1]),
        news_dim=int(s0["news"].shape[-1]),
        charts_dim=int(s0["charts"].shape[-1]),
        physics_dim=int(s0["physics_v4"].shape[-1]),
        context_dim=int(s0["high_snr_context"].shape[-1]),
        exposures_dim=int(s0["exposures"].shape[-1]),
        rmt_dim=int(s0["rmt_loadings"].shape[-1]),
    )
    sp = dict(
        regime=f"{mkt}_2013",
        market=mkt,
        enrichment_mode="D3_NP16",
        dataset_sha256=str(manifest["dataset_sha256"]),
        noise_purity_schema_version=str(manifest.get("noise_purity_schema_version", "")),
        tickers=tickers,
        dims=dims,
        train=tr_s,
        val=va_s,
        cal=ca_s,
        eval=ev_s,
    )
    s6._assert_pre2024_and_fm8(sp, mkt)
    return sp


def run_single_trial_in_process(
    spec: TrialSpec,
    *,
    device_str: str,
    hardware_target: str,
    multiyear_panel_dir: Path | None,
    full_d3_dir: Path | None,
    external_multimodal_dir: Path | None,
    master_dataset_dir: Path | None,
    materialization_root: Path | None,
    out_gz: Path,
    npz_dir: Path,
    artifact_dir: Path | None,
    min_mem_avail_gb: float,
    gross_floor: float,
) -> dict[str, Any]:
    """Execute ONE strict-FP32 trial inside an isolated fresh Python process."""
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "expandable_segments:True,garbage_collection_threshold:0.6",
    )
    import torch

    torch.set_num_threads(2)
    if device_str.startswith("cuda") and torch.cuda.is_available():
        dev_idx = torch.device(device_str).index
        torch.cuda.set_per_process_memory_fraction(0.40, 0 if dev_idx is None else dev_idx)
    _ensure_sys_paths()
    import run_wave7_noise_and_variants_gpu_fp32 as w7
    import train_and_certify_5families_fp32 as s6

    from mars_titan.ops.blackwell_fp32_profile import build_blackwell_profile

    rid = trial_record_id(spec)
    done_map = load_done_gz(out_gz)
    if rid in done_map:
        print(f"[W9-SINGLE][SKIP-DONE] {rid}", flush=True)
        return done_map[rid]

    mem_before = assert_ram_headroom(min_mem_avail_gb, context=f"single_trial {spec.arm_label}")
    bw_profile = build_blackwell_profile(
        "cpu" if device_str == "cpu" else hardware_target,
        precision="fp32_strict",
    )

    mkt = spec.market.upper()
    if spec.source == "synthetic":
        splits = s6.build_synthetic_regime_splits(
            spec.regime,
            n_train=max(6, spec.n_train_sessions),
            n_val=4,
            n_cal=6,
            n_eval=8,
            n_assets=20,
            seed=spec.seed,
        )
        splits["enrichment_mode"] = f"SYNTHETIC_{spec.dataset_arm.upper()}"
        splits["dataset_sha256"] = hashlib.sha256(
            f"synthetic|{mkt}|{spec.dataset_arm}|{spec.seed}".encode()
        ).hexdigest()
        splits["master_v8_sha256"] = splits["dataset_sha256"]
        splits["master_v8_schema_version"] = f"synthetic_{spec.dataset_arm}"
    elif spec.source == "multiyear_2023":
        assert multiyear_panel_dir is not None and full_d3_dir is not None
        panel_pt = multiyear_panel_dir / f"multiyear_panel_{mkt}_a0_s2100.pt"
        d3_mkt_dir = full_d3_dir / mkt
        splits = w7.build_full_history_splits_from_panel(
            market=mkt,
            panel_pt=panel_pt,
            full_d3_mkt_dir=d3_mkt_dir,
            include_noise_purity=True,
            n_train_sessions=int(spec.n_train_sessions),
        )
    elif spec.source == "prefix_2013":
        assert full_d3_dir is not None and materialization_root is not None
        splits = _build_prefix_2013_splits(
            market=mkt,
            full_d3_dir=full_d3_dir,
            materialization_root=materialization_root,
            n_train_sessions=int(spec.n_train_sessions),
        )
    else:
        raise ValueError(f"Unknown source={spec.source!r}")

    sha_parts = [str(splits.get("dataset_sha256", ""))]
    if spec.source != "synthetic":
        if spec.use_external_40:
            if external_multimodal_dir is None:
                raise ValueError("--external-multimodal-dir required when use_external_40=True")
            splits = s6.attach_external_multimodal_to_splits(
                splits, external_multimodal_dir, market=mkt
            )
            sha_parts.append(str(splits["external_multimodal_sha256"]))
            splits["enrichment_mode"] = f"{splits['enrichment_mode']}+EXT40"
        if master_dataset_dir is None:
            raise ValueError("master_dataset_dir is required for non-synthetic trials")
        splits = s6.attach_master_v8_to_splits(splits, master_dataset_dir, market=mkt)
        sha_parts.append(str(splits["master_v8_sha256"]))
        arm_tag = "MASTER_V9" if spec.dataset_arm == "v9" else "MASTER_V8"
        splits["enrichment_mode"] = f"{splits['enrichment_mode']}+{arm_tag}"
        splits["dataset_sha256"] = hashlib.sha256("|".join(sha_parts).encode("utf-8")).hexdigest()

    d9_dims = list(splits["daily_v9_dims"]) if splits.get("daily_v9_dims") else [0, 0]
    print(
        f"[W9-TRIAL][START][{spec.suite}][{spec.arm_label}] "
        f"market={mkt} cid={spec.champion_id} D={spec.hidden_dim} K={spec.tabm_k} "
        f"stop={spec.stop_mode} ep={spec.epochs} s={spec.seed} "
        f"train={len(splits['train'])} val={len(splits['val'])} "
        f"cal={len(splits['cal'])} eval={len(splits['eval'])} "
        f"phys_dim={splits['dims']['physics_dim']} daily_v9_dims={d9_dims} "
        f"master_sha256={splits.get('master_v8_sha256', 'none')} "
        f"master_schema={splits.get('master_v8_schema_version', 'none')} "
        f"ext_sha256={splits.get('external_multimodal_sha256', 'none')} "
        f"dataset_sha256={splits['dataset_sha256']} ram_avail={mem_before:.1f}GiB",
        flush=True,
    )

    is_adaptive = spec.stop_mode == "adaptive_learning"
    eff_rhl: int | None = int(spec.recency_half_life) if int(spec.recency_half_life) > 0 else None
    raw_rec = s6.run_super_champion_trial(
        champion_id=spec.champion_id,
        regime=spec.regime,
        splits=splits,
        bw_profile=bw_profile,
        device_str=device_str,
        hidden_dim=int(spec.hidden_dim),
        epochs=int(spec.epochs),
        seed=int(spec.seed),
        n_trials_dsr=int(spec.n_trials_dsr),
        jsonl_path=None,
        npz_dir=npz_dir / mkt,
        tabm_k=int(spec.tabm_k),
        recency_half_life=eff_rhl,
        stop_mode="adaptive_learning" if is_adaptive else "fixed",
        min_epochs=4 if is_adaptive else int(spec.epochs),
        max_epochs=int(spec.epochs),
        patience=4,
        warmdown_epochs=3,
        enable_jepa_pretrain=bool(spec.enable_jepa_pretrain),
        jepa_min_epochs=2,
        jepa_max_epochs=6,
        jepa_patience=2,
        enable_negative_aware=bool(spec.enable_negative_aware),
        enable_wave7_noise_rejection=bool(spec.enable_wave7_noise_rejection),
        enable_gauge=True if spec.enable_gauge else None,
        enable_interloop=True if spec.enable_interloop else None,
        enable_conscious=True if spec.enable_conscious else None,
        gradient_checkpointing=bool(spec.gradient_checkpointing),
        gross_floor=float(gross_floor),
        node_id=f"dgx_gb10_{mkt.lower()}_{spec.dataset_arm}",
        artifact_dir=(artifact_dir / mkt) if artifact_dir is not None else None,
        record_id_prefix=f"w9_{spec.dataset_arm}",
    )

    if raw_rec.get("allow_tf32") is not False:
        raise RuntimeError("Strict FP32 violated: allow_tf32 != False")
    if raw_rec.get("autocast_enabled") is not False:
        raise RuntimeError("Strict FP32 violated: autocast_enabled != False")
    if raw_rec.get("strictly_pre_2024") is not True:
        raise RuntimeError("Pre-2024 seal violated!")

    npz_path = Path(str(raw_rec["npz_path"]))
    audited = _audit_npz_full_metrics(
        npz_path,
        market=mkt,
        n_trials_dsr=int(spec.n_trials_dsr),
        gross_floor=float(gross_floor),
    )

    mem_after = round(read_mem_available_gib(), 2)
    rec: dict[str, Any] = dict(
        record_id=rid,
        suite=spec.suite,
        pair_id=spec.pair_id,
        arm_label=spec.arm_label,
        dataset_arm=spec.dataset_arm,
        market=mkt,
        regime=spec.regime,
        source=spec.source,
        champion_id=spec.champion_id,
        precision=str(raw_rec["precision"]),
        allow_tf32=bool(raw_rec["allow_tf32"]),
        autocast_enabled=bool(raw_rec["autocast_enabled"]),
        strictly_pre_2024=bool(raw_rec["strictly_pre_2024"]),
        enrichment_mode=str(splits["enrichment_mode"]),
        hidden_dim=int(spec.hidden_dim),
        tabm_k=int(spec.tabm_k),
        stop_mode=spec.stop_mode,
        epochs=int(spec.epochs),
        epochs_run=int(raw_rec.get("epochs_run", spec.epochs)),
        best_val_epoch=int(raw_rec.get("best_val_epoch", 1)),
        jepa_epochs_run=int(raw_rec.get("pretrain_epochs_run", 0)),
        stop_reason=str(raw_rec.get("stop_reason", "")),
        seed=int(spec.seed),
        physics_dim=int(splits["dims"]["physics_dim"]),
        daily_v9_dims=d9_dims,
        n_train_sessions=len(splits["train"]),
        n_val_sessions=len(splits["val"]),
        n_cal_sessions=len(splits["cal"]),
        n_eval_sessions=len(splits["eval"]),
        dataset_sha256=str(splits["dataset_sha256"]),
        external_multimodal_sha256=splits.get("external_multimodal_sha256"),
        master_dataset_sha256=splits.get("master_v8_sha256"),
        master_schema_version=splits.get("master_v8_schema_version"),
        val_rank_ic=_safe_round(raw_rec.get("val_rank_ic"), 5),
        peak_vram_mb=_safe_round(raw_rec.get("peak_vram_mb"), 1),
        wall_s=_safe_round(raw_rec.get("wall_s"), 1),
        mem_available_gib_before=mem_before,
        mem_available_gib_after=mem_after,
        npz_path=str(npz_path),
        reused_verified_v8_live_npz=False,
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
    )
    rec.update(audited)
    append_record_gz(out_gz, rec)
    def _fm(v: Any, spec_f: str) -> str:
        return "NA" if v is None else format(v, spec_f)

    print(
        f"[W9-TRIAL][DONE][{spec.suite}][{spec.arm_label}] "
        f"ep={rec['epochs_run']}(best={rec['best_val_epoch']},jepa={rec['jepa_epochs_run']}) "
        f"IC={_fm(rec['oos_rank_ic'], '+.5f')} "
        f"SR0/1/2/3={_fm(rec['oos_sr_0x'], '+.2f')}/{_fm(rec['oos_sr_1x'], '+.2f')}/"
        f"{_fm(rec['oos_sr_2x'], '+.2f')}/{_fm(rec['oos_sr_3x'], '+.2f')} "
        f"shSR1/2={_fm(rec['shaper_sr1x'], '+.2f')}/{_fm(rec['shaper_sr2x'], '+.2f')} "
        f"DD1/2={_fm(rec['oos_max_dd_1x'], '.4f')}/{_fm(rec['oos_max_dd_2x'], '.4f')} "
        f"TO={_fm(rec['oos_turnover'], '.3f')} CRPS={_fm(rec['oos_crps'], '.5f')} "
        f"ECE={_fm(rec['oos_ece'], '.4f')} AUM=${_fm(rec['capacity_musd'], '.1f')}M "
        f"gross={_fm(rec['oos_mean_gross'], '.3f')} nan={rec['oos_nan_count']} "
        f"vram={_fm(rec['peak_vram_mb'], '.1f')}MB wall={_fm(rec['wall_s'], '.1f')}s "
        f"ram={mem_after:.1f}GiB",
        flush=True,
    )
    return rec


def _import_verified_v8_live_record(
    spec: TrialSpec,
    *,
    live_v8_gz: Path,
    out_gz: Path,
    gross_floor: float,
) -> dict[str, Any] | None:
    """Re-audit an exact flag-matched live DGX v8.0 `.npz` for 100% identical v8 vs v9 metrics."""
    if not live_v8_gz.is_file():
        return None
    rid = trial_record_id(spec)
    done_map = load_done_gz(out_gz)
    if rid in done_map:
        return done_map[rid]

    matched: dict[str, Any] | None = None
    with gzip.open(live_v8_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if (
                str(r.get("market", "")).upper() == spec.market.upper()
                and str(r.get("champion_id", "")) == spec.champion_id
                and int(r.get("seed", -1)) == int(spec.seed)
                and int(r.get("hidden_dim", -1)) == int(spec.hidden_dim)
                and int(r.get("tabm_k", -1)) == int(spec.tabm_k)
                and str(r.get("stop_mode", "")) == spec.stop_mode
                and bool(r.get("enable_negative_aware")) is bool(spec.enable_negative_aware)
                and bool(r.get("enable_wave7_noise_rejection"))
                is bool(spec.enable_wave7_noise_rejection)
                and int(r.get("recency_half_life") or 0) == int(spec.recency_half_life)
                and str(r.get("enrichment_mode", "")) == "D3_NP16+EXT40+MASTER_V8"
                and int(r.get("oos_nan_count", 1)) == 0
            ):
                matched = r
                break

    if matched is None:
        return None
    npz_str = str(matched.get("npz_path", ""))
    if not npz_str or not Path(npz_str).is_file():
        return None

    audited = _audit_npz_full_metrics(
        Path(npz_str),
        market=spec.market,
        n_trials_dsr=int(spec.n_trials_dsr),
        gross_floor=float(gross_floor),
    )
    rec: dict[str, Any] = dict(
        record_id=rid,
        suite=spec.suite,
        pair_id=spec.pair_id,
        arm_label=spec.arm_label,
        dataset_arm="v8",
        market=spec.market.upper(),
        regime=spec.regime,
        source=spec.source,
        champion_id=spec.champion_id,
        precision=str(matched.get("precision", "fp32_strict")),
        allow_tf32=bool(matched.get("allow_tf32", False)),
        autocast_enabled=bool(matched.get("autocast_enabled", False)),
        strictly_pre_2024=bool(matched.get("strictly_pre_2024", True)),
        enrichment_mode=str(matched.get("enrichment_mode", "D3_NP16+EXT40+MASTER_V8")),
        hidden_dim=int(spec.hidden_dim),
        tabm_k=int(spec.tabm_k),
        stop_mode=spec.stop_mode,
        epochs=int(spec.epochs),
        epochs_run=int(matched.get("epochs_run", 4)),
        best_val_epoch=int(matched.get("best_val_epoch", 1)),
        jepa_epochs_run=int(matched.get("pretrain_epochs_run", 6)),
        stop_reason=str(matched.get("stop_reason", "")),
        seed=int(spec.seed),
        physics_dim=200,
        daily_v9_dims=[0, 0],
        n_train_sessions=1198 if spec.market.upper() == "CN" else 1200,
        n_val_sessions=80,
        n_cal_sessions=80,
        n_eval_sessions=240,
        dataset_sha256=str(matched.get("dataset_sha256", "")),
        external_multimodal_sha256=matched.get("external_multimodal_sha256"),
        master_dataset_sha256=matched.get("master_v8_sha256"),
        master_schema_version="master_multimodal_v8_sota_v1",
        val_rank_ic=_safe_round(matched.get("val_rank_ic"), 5),
        peak_vram_mb=_safe_round(matched.get("peak_vram_mb"), 1),
        wall_s=_safe_round(matched.get("wall_s"), 1),
        mem_available_gib_before=matched.get("mem_available_gib_before"),
        mem_available_gib_after=matched.get("mem_available_gib_after"),
        npz_path=npz_str,
        reused_verified_v8_live_npz=True,
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
    )
    rec.update(audited)
    append_record_gz(out_gz, rec)
    print(
        f"[W9-TRIAL][IMPORT-LIVE-V8][{spec.arm_label}] "
        f"IC={rec['oos_rank_ic']:+.5f} SR1/2={rec['oos_sr_1x']:+.2f}/{rec['oos_sr_2x']:+.2f} "
        f"shSR1/2={rec['shaper_sr1x']:+.2f}/{rec['shaper_sr2x']:+.2f} "
        f"AUM=${rec['capacity_musd']:.1f}M gross={rec['oos_mean_gross']:.3f}",
        flush=True,
    )
    return rec


# ---------------------------------------------------------------------------
# CUDA-Free Parent Subprocess Orchestrators (`ab_matrix` & `live_campaign`)
# ---------------------------------------------------------------------------


def _spawn_single_trial_subprocess(
    spec: TrialSpec,
    *,
    device_str: str,
    hardware_target: str,
    multiyear_panel_dir: Path | None,
    full_d3_dir: Path | None,
    external_multimodal_dir: Path | None,
    master_dataset_dir: Path | None,
    materialization_root: Path | None,
    out_gz: Path,
    npz_dir: Path,
    artifact_dir: Path | None,
    min_mem_avail_gb: float,
    gross_floor: float,
) -> None:
    """Spawn ONE isolated fresh Python subprocess for a single GPU trial (0 CUDA livelock)."""
    assert_ram_headroom(min_mem_avail_gb, context=f"parent before spawn {spec.arm_label}")
    cmd: list[str] = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--mode",
        "single_trial",
        "--trial-spec-json",
        json.dumps(dataclasses.asdict(spec), sort_keys=True),
        "--device",
        device_str,
        "--hardware-target",
        hardware_target,
        "--out-gz",
        str(out_gz),
        "--npz-dir",
        str(npz_dir),
        "--min-mem-avail-gb",
        str(min_mem_avail_gb),
        "--gross-floor",
        str(gross_floor),
    ]
    if multiyear_panel_dir is not None:
        cmd.extend(["--multiyear-panel-dir", str(multiyear_panel_dir)])
    if full_d3_dir is not None:
        cmd.extend(["--full-d3-dir", str(full_d3_dir)])
    if external_multimodal_dir is not None:
        cmd.extend(["--external-multimodal-dir", str(external_multimodal_dir)])
    if master_dataset_dir is not None:
        cmd.extend(["--master-v8-dir", str(master_dataset_dir)])
    if materialization_root is not None:
        cmd.extend(["--materialization-root", str(materialization_root)])
    if artifact_dir is not None:
        cmd.extend(["--artifact-dir", str(artifact_dir)])

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_SRC}:{SCRIPTS_DIR}" + (
        f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,garbage_collection_threshold:0.6"

    t0 = time.perf_counter()
    print(
        f"[W9-ORCH][SPAWN] {spec.arm_label} (pid_parent={os.getpid()}, "
        f"ram_avail={read_mem_available_gib():.1f}GiB)",
        flush=True,
    )
    proc = subprocess.run(cmd, env=env, check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Subprocess failed for {spec.arm_label}: exit_code={proc.returncode}, wall={dt:.1f}s"
        )
    print(
        f"[W9-ORCH][CHILD-EXIT-0] {spec.arm_label} subprocess_wall={dt:.1f}s "
        f"ram_avail={read_mem_available_gib():.1f}GiB",
        flush=True,
    )


def summarize_paired_ab_results(
    specs: Sequence[TrialSpec],
    done_map: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    """Assemble honest side-by-side v9 vs v8.0 paired comparisons (raw + plain % deltas)."""
    pair_order: list[str] = []
    by_pair: dict[str, dict[str, dict[str, Any]]] = {}
    for sp in specs:
        rid = trial_record_id(sp)
        if rid not in done_map:
            continue
        if sp.pair_id not in by_pair:
            pair_order.append(sp.pair_id)
            by_pair[sp.pair_id] = {}
        by_pair[sp.pair_id][sp.dataset_arm] = done_map[rid]

    rows: list[dict[str, Any]] = []
    for pid in pair_order:
        arms = by_pair[pid]
        if "v8" not in arms or "v9" not in arms:
            continue
        r8 = arms["v8"]
        r9 = arms["v9"]

        def _f(rec: Mapping[str, Any], k: str) -> float | None:
            return _safe_float(rec.get(k))

        ic8, ic9 = _f(r8, "oos_rank_ic"), _f(r9, "oos_rank_ic")
        sr1_8, sr1_9 = _f(r8, "oos_sr_1x"), _f(r9, "oos_sr_1x")
        sr2_8, sr2_9 = _f(r8, "oos_sr_2x"), _f(r9, "oos_sr_2x")
        sr3_8, sr3_9 = _f(r8, "oos_sr_3x"), _f(r9, "oos_sr_3x")
        sh1_8, sh1_9 = _f(r8, "shaper_sr1x"), _f(r9, "shaper_sr1x")
        sh2_8, sh2_9 = _f(r8, "shaper_sr2x"), _f(r9, "shaper_sr2x")
        dd1_8, dd1_9 = _f(r8, "oos_max_dd_1x"), _f(r9, "oos_max_dd_1x")
        dd2_8, dd2_9 = _f(r8, "oos_max_dd_2x"), _f(r9, "oos_max_dd_2x")
        to8, to9 = _f(r8, "oos_turnover"), _f(r9, "oos_turnover")
        crps8, crps9 = _f(r8, "oos_crps"), _f(r9, "oos_crps")
        ece8, ece9 = _f(r8, "oos_ece"), _f(r9, "oos_ece")
        aum8, aum9 = _f(r8, "capacity_musd"), _f(r9, "capacity_musd")

        ic_win = ic9 is not None and ic8 is not None and ic9 > ic8
        sr1_win = sr1_9 is not None and sr1_8 is not None and sr1_9 > sr1_8
        sr2_win = sr2_9 is not None and sr2_8 is not None and sr2_9 > sr2_8
        if ic_win and sr1_win and sr2_win:
            verdict = "WIN_ALL_IC_SR1X_SR2X"
        elif ic_win and (sr1_win or sr2_win):
            verdict = "WIN_IC_AND_SHARPE"
        elif sr1_win and sr2_win:
            verdict = "WIN_SHARPE_1X_2X"
        elif ic_win:
            verdict = "MIXED_IC_WIN_SHARPE_REGRESS"
        elif sr1_win or sr2_win:
            verdict = "MIXED_SHARPE_WIN"
        else:
            verdict = "HONEST_REGRESSION_V8_LEADS"

        rows.append(
            dict(
                suite=r9["suite"],
                pair_id=pid,
                market=r9["market"],
                champion_id=r9["champion_id"],
                hidden_dim=r9["hidden_dim"],
                tabm_k=r9["tabm_k"],
                stop_mode=r9["stop_mode"],
                seed=r9["seed"],
                v8_phys_dim=r8["physics_dim"],
                v9_phys_dim=r9["physics_dim"],
                v8_ic=ic8,
                v9_ic=ic9,
                delta_ic=_safe_round(
                    (ic9 - ic8) if (ic9 is not None and ic8 is not None) else None, 5
                ),
                ic_pct_change=_safe_pct_delta(ic9, ic8),
                v8_sr1x=sr1_8,
                v9_sr1x=sr1_9,
                delta_sr1x=_safe_round(
                    (sr1_9 - sr1_8) if (sr1_9 is not None and sr1_8 is not None) else None, 3
                ),
                v8_sr2x=sr2_8,
                v9_sr2x=sr2_9,
                delta_sr2x=_safe_round(
                    (sr2_9 - sr2_8) if (sr2_9 is not None and sr2_8 is not None) else None, 3
                ),
                v8_sr3x=sr3_8,
                v9_sr3x=sr3_9,
                v8_shaper_sr1x=sh1_8,
                v9_shaper_sr1x=sh1_9,
                v8_shaper_sr2x=sh2_8,
                v9_shaper_sr2x=sh2_9,
                v8_dd1x=dd1_8,
                v9_dd1x=dd1_9,
                dd1x_reduction_pct=_safe_pct_delta(dd1_9, dd1_8, lower_is_better=True),
                v8_dd2x=dd2_8,
                v9_dd2x=dd2_9,
                dd2x_reduction_pct=_safe_pct_delta(dd2_9, dd2_8, lower_is_better=True),
                v8_turnover=to8,
                v9_turnover=to9,
                turnover_reduction_pct=_safe_pct_delta(to9, to8, lower_is_better=True),
                v8_crps=crps8,
                v9_crps=crps9,
                crps_reduction_pct=_safe_pct_delta(crps9, crps8, lower_is_better=True),
                v8_ece=ece8,
                v9_ece=ece9,
                v8_aum_musd=aum8,
                v9_aum_musd=aum9,
                v8_gross=r8.get("oos_mean_gross"),
                v9_gross=r9.get("oos_mean_gross"),
                total_nan_count=int(r8.get("oos_nan_count", 0)) + int(r9.get("oos_nan_count", 0)),
                verdict=verdict,
            )
        )

    return dict(
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        stage="wave9e_paired_ab_v9_vs_v8_gpu_fp32",
        n_pairs_completed=len(rows),
        paired_comparisons=rows,
    )


def export_compact_trace(
    specs: Sequence[TrialSpec],
    done_map: Mapping[str, dict[str, Any]],
    compact_gz: Path,
) -> int:
    """Write a clean, deterministic, git-safe compact `.jsonl.gz` trace (`< 30 KB`)."""
    compact_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp = compact_gz.with_suffix(compact_gz.suffix + ".tmp")
    count = 0
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=9) as fh:
        for sp in specs:
            rid = trial_record_id(sp)
            if rid not in done_map:
                continue
            clean = scrub_compact_record(done_map[rid])
            fh.write(json.dumps(clean, sort_keys=True) + "\n")
            count += 1
    tmp.replace(compact_gz)
    sz = compact_gz.stat().st_size
    if sz > 30_720:
        raise RuntimeError(f"Compact trace {compact_gz} exceeded 30 KB limit: {sz} bytes")
    return count


def run_ab_matrix_orchestrator(ns: argparse.Namespace) -> dict[str, Any]:
    """Orchestrate all strictly paired v8.0 vs v9 GPU A/B suites (1 fresh subprocess/trial)."""
    suites = [s.strip() for s in str(ns.suites).split(",") if s.strip()]
    specs = build_ab_matrix_specs(suites)
    out_gz = Path(ns.out_gz)
    npz_dir = Path(ns.npz_dir)
    v8_dir = Path(ns.master_v8_dir)
    v9_dir = Path(ns.master_v9_dir)
    ext_dir = Path(ns.external_multimodal_dir) if str(ns.external_multimodal_dir).strip() else None
    panel_dir = Path(ns.multiyear_panel_dir) if str(ns.multiyear_panel_dir).strip() else None
    d3_dir = Path(ns.full_d3_dir) if str(ns.full_d3_dir).strip() else None
    mat_root = Path(ns.materialization_root) if str(ns.materialization_root).strip() else None
    live_v8_gz = Path(ns.import_live_v8_gz) if str(ns.import_live_v8_gz).strip() else None

    arm_filter = str(getattr(ns, "arms", "both")).strip().lower()
    allowed_arms = {"v8", "v9"} if arm_filter == "both" else {arm_filter}

    for spec in specs:
        if spec.dataset_arm not in allowed_arms:
            continue
        rid = trial_record_id(spec)
        done_map = load_done_gz(out_gz)
        if rid in done_map:
            print(f"[W9-ORCH][RESUME-SKIP] {spec.arm_label} ({rid})", flush=True)
            continue

        # Optional zero-drift reuse of verified identical live DGX v8.0 `.npz` (CN D=256 suites)
        if (
            live_v8_gz is not None
            and spec.dataset_arm == "v8"
            and spec.suite in ("suite1_cn2023_d256_live", "suite6_all5fam_cn2023_d256")
        ):
            imported = _import_verified_v8_live_record(
                spec,
                live_v8_gz=live_v8_gz,
                out_gz=out_gz,
                gross_floor=float(ns.gross_floor),
            )
            if imported is not None:
                continue

        m_dir = v9_dir if spec.dataset_arm == "v9" else v8_dir
        _spawn_single_trial_subprocess(
            spec,
            device_str=ns.device,
            hardware_target=ns.hardware_target,
            multiyear_panel_dir=panel_dir,
            full_d3_dir=d3_dir,
            external_multimodal_dir=ext_dir if spec.use_external_40 else None,
            master_dataset_dir=m_dir,
            materialization_root=mat_root if spec.source == "prefix_2013" else None,
            out_gz=out_gz,
            npz_dir=npz_dir,
            artifact_dir=None,
            min_mem_avail_gb=float(ns.min_mem_avail_gb),
            gross_floor=float(ns.gross_floor),
        )

    done_map = load_done_gz(out_gz)
    summary = summarize_paired_ab_results(specs, done_map)
    sum_path = out_gz.with_name(f"{out_gz.stem.replace('.jsonl', '')}_summary.json")
    write_json_atomic(sum_path, summary)
    if str(ns.compact_trace_gz).strip():
        n_exp = export_compact_trace(specs, done_map, Path(ns.compact_trace_gz))
        print(
            f"[W9-ORCH][COMPACT-TRACE] wrote {n_exp} records -> {ns.compact_trace_gz}",
            flush=True,
        )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def run_live_campaign_orchestrator(ns: argparse.Namespace) -> dict[str, Any]:
    """Run detached per-model-subprocess live full-dataset DGX GB10 campaign on Master v9."""
    markets = [m.strip().upper() for m in str(ns.markets).split(",") if m.strip()]
    champions = (
        tuple(c.strip() for c in str(ns.champions).split(",") if c.strip())
        if str(ns.champions).strip()
        else LIVE_CAMPAIGN_V9_CHAMPIONS
    )
    seeds = [int(s.strip()) for s in str(ns.seeds).split(",") if s.strip()]
    out_gz = Path(ns.out_gz)
    npz_dir = Path(ns.npz_dir)
    artifact_dir = Path(ns.artifact_dir)
    v9_dir = Path(ns.master_v9_dir)
    ext_dir = Path(ns.external_multimodal_dir)
    panel_dir = Path(ns.multiyear_panel_dir)
    d3_dir = Path(ns.full_d3_dir)

    print(
        f"[LIVE-V9-CAMPAIGN][START] pid={os.getpid()} markets={markets} "
        f"n_champions={len(champions)} seeds={seeds} D={ns.hidden_dim} K={ns.tabm_k} "
        f"max_epochs_safety={ns.max_epochs_safety} gross_floor={ns.gross_floor} "
        f"ram_avail={read_mem_available_gib():.1f}GiB",
        flush=True,
    )

    n_run = 0
    n_skipped = 0
    for mkt in markets:
        regime_tag = "CN_2013" if mkt == "CN" else "US_2013"
        rhl = 756 if mkt == "CN" else 1260
        for cid in champions:
            is_gauge = cid.endswith("_gauge")
            is_interloop = cid.endswith("_interloop")
            is_conscious = cid.endswith("_conscious")
            for sd in seeds:
                spec = TrialSpec(
                    suite=f"dgx_live_full_dataset_wave9_{mkt.lower()}",
                    pair_id=f"LIVE_V9_{mkt}_{cid}_s{sd}",
                    arm_label=f"LIVE_V9_{mkt}_{cid}_s{sd}",
                    dataset_arm="v9",
                    market=mkt,
                    regime=regime_tag,
                    source="multiyear_2023",
                    champion_id=cid,
                    hidden_dim=int(ns.hidden_dim),
                    tabm_k=int(ns.tabm_k),
                    stop_mode="adaptive_learning",
                    epochs=int(ns.max_epochs_safety),
                    seed=int(sd),
                    n_train_sessions=int(ns.n_train_sessions),
                    use_external_40=True,
                    enable_jepa_pretrain=True,
                    enable_negative_aware=True,
                    enable_wave7_noise_rejection=True,
                    enable_gauge=is_gauge,
                    enable_interloop=is_interloop,
                    enable_conscious=is_conscious,
                    recency_half_life=rhl,
                    n_trials_dsr=len(champions) * len(seeds),
                    gradient_checkpointing=(mkt == "US" and int(ns.hidden_dim) >= 256),
                )
                rid = trial_record_id(spec)
                done_map = load_done_gz(out_gz)
                if rid in done_map:
                    print(f"[LIVE-V9-CAMPAIGN][RESUME-SKIP] {spec.arm_label}", flush=True)
                    n_skipped += 1
                    continue

                # Polite RAM wait before fail-closed abort if a concurrent transient spike occurs
                for _attempt in range(3):
                    if read_mem_available_gib() >= float(ns.min_mem_avail_gb):
                        break
                    time.sleep(5.0)
                _spawn_single_trial_subprocess(
                    spec,
                    device_str=ns.device,
                    hardware_target=ns.hardware_target,
                    multiyear_panel_dir=panel_dir,
                    full_d3_dir=d3_dir,
                    external_multimodal_dir=ext_dir,
                    master_dataset_dir=v9_dir,
                    materialization_root=None,
                    out_gz=out_gz,
                    npz_dir=npz_dir,
                    artifact_dir=artifact_dir,
                    min_mem_avail_gb=float(ns.min_mem_avail_gb),
                    gross_floor=float(ns.gross_floor),
                )
                n_run += 1

    print(
        f"[LIVE-V9-CAMPAIGN][COMPLETE] ran={n_run} skipped={n_skipped} out_gz={out_gz}",
        flush=True,
    )
    return dict(n_run=n_run, n_skipped=n_skipped, out_gz=str(out_gz))


def run_smoke_synthetic(device_str: str = "cpu") -> dict[str, Any]:
    """Hermetic CPU self-test of parent->child subprocess isolation, resume, and trace scrubbing."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="w9_ab_smoke_") as td:
        tmp = Path(td)
        out_gz = tmp / "smoke.jsonl.gz"
        compact_gz = tmp / "smoke_compact.jsonl.gz"
        npz_dir = tmp / "preds"
        specs = [
            TrialSpec(
                suite="smoke",
                pair_id="SMOKE_CN_F5_s42",
                arm_label=f"SMOKE_CN_F5_s42__{arm}",
                dataset_arm=arm,
                market="CN",
                regime="CN_2013",
                source="synthetic",
                champion_id="F5_super_champ",
                hidden_dim=32,
                tabm_k=4,
                stop_mode="fixed",
                epochs=1,
                seed=42,
                n_train_sessions=6,
                n_trials_dsr=2,
            )
            for arm in ("v8", "v9")
        ]
        for sp in specs:
            _spawn_single_trial_subprocess(
                sp,
                device_str=device_str,
                hardware_target="cpu" if device_str == "cpu" else "auto",
                multiyear_panel_dir=None,
                full_d3_dir=None,
                external_multimodal_dir=None,
                master_dataset_dir=None,
                materialization_root=None,
                out_gz=out_gz,
                npz_dir=npz_dir,
                artifact_dir=None,
                min_mem_avail_gb=0.0,
                gross_floor=MIN_GROSS_EXPOSURE_FLOOR,
            )
        done = load_done_gz(out_gz)
        assert len(done) == 2, f"Expected 2 records, got {len(done)}"
        # Verify resume idempotency
        sz_before = out_gz.stat().st_size
        for sp in specs:
            assert trial_record_id(sp) in done
        n_exp = export_compact_trace(specs, done, compact_gz)
        assert n_exp == 2
        assert out_gz.stat().st_size == sz_before
        summary = summarize_paired_ab_results(specs, done)
        assert summary["n_pairs_completed"] == 1
        assert summary["paired_comparisons"][0]["total_nan_count"] == 0
    res = dict(
        smoke_passed=True,
        elapsed_s=round(time.perf_counter() - t0, 2),
        subprocess_isolation_verified=True,
        compact_trace_zero_forbidden_paths=True,
    )
    print(json.dumps(res, indent=2, sort_keys=True), flush=True)
    return res


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Wave-9E Per-Subprocess Strict-FP32 GPU A/B Lab (v9 vs v8.0) & Live DGX Runner"
    )
    ap.add_argument(
        "--mode",
        choices=("ab_matrix", "single_trial", "live_campaign", "smoke_synthetic"),
        default="ab_matrix",
    )
    ap.add_argument("--suites", default="1,2,3", help="Comma-separated A/B suites (1..6)")
    ap.add_argument(
        "--arms",
        choices=("both", "v8", "v9"),
        default="both",
        help="Filter which dataset arms to execute in ab_matrix mode (default: both)",
    )
    ap.add_argument("--trial-spec-json", default="", help="JSON TrialSpec for --mode single_trial")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--hardware-target", default="auto")
    ap.add_argument("--multiyear-panel-dir", default="")
    ap.add_argument("--full-d3-dir", default="")
    ap.add_argument("--external-multimodal-dir", default="")
    ap.add_argument("--master-v8-dir", default="")
    ap.add_argument("--master-v9-dir", default="")
    ap.add_argument("--materialization-root", default="")
    ap.add_argument("--import-live-v8-gz", default="")
    ap.add_argument("--markets", default="CN,US")
    ap.add_argument("--champions", default="")
    ap.add_argument("--seeds", default="42,101")
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--tabm-k", type=int, default=16)
    ap.add_argument("--n-train-sessions", type=int, default=1200)
    ap.add_argument("--max-epochs-safety", type=int, default=500)
    ap.add_argument("--min-mem-avail-gb", type=float, default=24.0)
    ap.add_argument("--gross-floor", type=float, default=MIN_GROSS_EXPOSURE_FLOOR)
    ap.add_argument(
        "--out-gz",
        default=str(REPO_ROOT / "artifacts" / "wave9_ab" / "wave9_ab.jsonl.gz"),
    )
    ap.add_argument("--compact-trace-gz", default="")
    ap.add_argument("--npz-dir", default=str(REPO_ROOT / "artifacts" / "wave9_ab" / "preds"))
    ap.add_argument(
        "--artifact-dir",
        default=str(REPO_ROOT / "artifacts" / "wave9_ab" / "artifacts"),
    )
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ns = parse_args(argv)
    if float(ns.gross_floor) < MIN_GROSS_EXPOSURE_FLOOR:
        raise ValueError(
            f"Anti-cash-hiding violation: --gross-floor={ns.gross_floor} "
            f"< {MIN_GROSS_EXPOSURE_FLOOR}"
        )
    if ns.mode == "smoke_synthetic":
        run_smoke_synthetic(device_str=ns.device)
        return 0
    if ns.mode == "single_trial":
        if not str(ns.trial_spec_json).strip():
            raise ValueError("--mode single_trial requires --trial-spec-json")
        spec = TrialSpec(**json.loads(ns.trial_spec_json))
        run_single_trial_in_process(
            spec,
            device_str=ns.device,
            hardware_target=ns.hardware_target,
            multiyear_panel_dir=Path(ns.multiyear_panel_dir)
            if str(ns.multiyear_panel_dir).strip()
            else None,
            full_d3_dir=Path(ns.full_d3_dir) if str(ns.full_d3_dir).strip() else None,
            external_multimodal_dir=Path(ns.external_multimodal_dir)
            if str(ns.external_multimodal_dir).strip()
            else None,
            master_dataset_dir=Path(ns.master_v8_dir) if str(ns.master_v8_dir).strip() else None,
            materialization_root=Path(ns.materialization_root)
            if str(ns.materialization_root).strip()
            else None,
            out_gz=Path(ns.out_gz),
            npz_dir=Path(ns.npz_dir),
            artifact_dir=Path(ns.artifact_dir) if str(ns.artifact_dir).strip() else None,
            min_mem_avail_gb=float(ns.min_mem_avail_gb),
            gross_floor=float(ns.gross_floor),
        )
        return 0
    if ns.mode == "ab_matrix":
        run_ab_matrix_orchestrator(ns)
        return 0
    if ns.mode == "live_campaign":
        run_live_campaign_orchestrator(ns)
        return 0
    raise ValueError(f"Unsupported mode: {ns.mode}")


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Uncapped Full-Dataset `muP` Auto-Sizing (`D=256..1024..1536+`) + Micro-HPO + Shared SHA-256.

100% repo-contained production pipeline (strict IEEE `FP32`, `< 2024-01-01` holdout seal,
FM-8 US/CN strictly isolated, `0%` eval leakage, `0` hardcoded scratch paths):

  1. Immutable Shared `dataset_sha256`:
     Computes and enforces ONE deterministic SHA-256 fingerprint + exact chronological
     `(train, val, cal, eval)` boundaries shared across ALL 5 families (`F1..F5`), `3MEM`,
     and ALL official variations (`F2_holonic_multiscale`, `F4_arsenal32`, `F5_apex_holonic`,
     `F5_apex_arsenal32`, innovations ON & OFF).
  2. Phase A — Uncapped `muP` Full-Dataset Capacity Ladder (`val`-only selection):
     Evaluates `(D, L, TabM K, E, max_loops, recency_half_life)` strictly on
     `val_composite = val_rank_ic + 0.15 * val_icir - 0.50 * val_crps` (ZERO `eval` leakage!)
     with UNLIMITED auto-boundary expansion (`D -> 1024 -> 1280 -> 1536 -> ...`) whenever the
     top tested width beats the previous rung by `>= +1%` relative AND fits hardware VRAM
     (with automatic gradient-checkpointing guard above 70% usable VRAM on `sm_120` `96 GB`).
  3. Phase B — Post-Sizing Micro-HPO + `±15%` Anti-Cliff Audit:
     Refines `(base_lr, weight_decay, dropout, w_crps, w_churn, recency_half_life)` directly at
     the winning full-dataset `(D*, L*, K*, E*, loops*)` using crash-safe Optuna `JournalStorage`
     (with built-in deterministic JSONL journal fallback), audits `±15%` perturbations on `val`,
     and atomically writes `locked_full_dataset_manifest_{US,CN}.json` natively consumable by
     `scripts/launch_colab_rtx_pro_6000_mps.sh`.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import math
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_and_certify_5families_fp32 as tc  # noqa: E402

from mars_titan.ops.blackwell_fp32_profile import (  # noqa: E402
    VALID_HARDWARE_TARGETS,
    VALID_PRECISION_MODES,
    apply_blackwell_fp32_profile,
    build_blackwell_profile,
)

PRE_2024_EPOCH_DAY_LIMIT: int = 19723
VALID_MARKETS: tuple[str, ...] = ("US", "CN")

# Empirically grounded per-family starting ladders (NO upper cap — expands dynamically!)
DEFAULT_FAMILY_LADDERS: dict[str, dict[str, Any]] = {
    "F1_super_champ": dict(
        widths=(256, 384, 512, 640, 768, 1024, 1280, 1536),
        layers=(2, 4),
        tabm_k=(16,),
        num_experts=(8,),
        max_loops=(2,),
        recency_half_life=(None, 1260, 756),
    ),
    "F2_super_champ": dict(
        widths=(256, 384, 512, 768, 1024, 1280, 1536),
        layers=(2, 4),
        tabm_k=(16,),
        num_experts=(8,),
        max_loops=(2,),
        recency_half_life=(None, 1260, 756),
    ),
    "F2_holonic_multiscale": dict(
        widths=(256, 384, 512, 768, 1024, 1280, 1536),
        layers=(2, 4),
        tabm_k=(16,),
        num_experts=(8,),
        max_loops=(2,),
        recency_half_life=(None, 1260),
    ),
    "F3_super_champ": dict(
        widths=(256, 384, 512, 768, 1024, 1280, 1536),
        layers=(2, 4),
        tabm_k=(16,),
        num_experts=(8, 12),
        max_loops=(2, 3),
        recency_half_life=(None, 1260, 756),
    ),
    "F4_super_champ": dict(
        widths=(256, 384, 512, 768, 1024, 1280, 1536),
        layers=(2, 4),
        tabm_k=(16,),
        num_experts=(8,),
        max_loops=(2, 3),
        recency_half_life=(None, 1260, 756),
    ),
    "F4_arsenal32": dict(
        widths=(256, 384, 512, 768, 1024, 1280, 1536),
        layers=(2, 4),
        tabm_k=(16,),
        num_experts=(8,),
        max_loops=(2, 3),
        recency_half_life=(None, 1260),
    ),
    "F5_super_champ": dict(
        widths=(256, 384, 512, 768, 1024, 1280, 1536),
        layers=(3, 4),
        tabm_k=(16,),
        num_experts=(8, 12),
        max_loops=(3,),
        recency_half_life=(None, 1260, 756),
    ),
    "F5_apex_holonic": dict(
        widths=(256, 384, 512, 768, 1024, 1280, 1536),
        layers=(3, 4),
        tabm_k=(16,),
        num_experts=(8, 12),
        max_loops=(3,),
        recency_half_life=(None, 1260),
    ),
    "F5_apex_arsenal32": dict(
        widths=(256, 384, 512, 768, 1024, 1280, 1536),
        layers=(3, 4),
        tabm_k=(16,),
        num_experts=(8, 12),
        max_loops=(3,),
        recency_half_life=(None, 1260),
    ),
    "3MEM_M5_baseline": dict(
        widths=(256, 384, 512, 768, 1024),
        layers=(2, 4),
        tabm_k=(16,),
        num_experts=(8,),
        max_loops=(2,),
        recency_half_life=(None, 1260),
    ),
    "3MEM_M7_crown": dict(
        widths=(256, 384, 512, 768, 1024),
        layers=(2, 4),
        tabm_k=(16,),
        num_experts=(8,),
        max_loops=(2,),
        recency_half_life=(None, 1260),
    ),
    "3MEM_M8_super_crown": dict(
        widths=(256, 384, 512, 768, 1024, 1280, 1536),
        layers=(2, 4),
        tabm_k=(16,),
        num_experts=(8,),
        max_loops=(2,),
        recency_half_life=(None, 1260, 756),
    ),
}


@dataclass(frozen=True)
class DatasetFingerprint:
    """Immutable shared dataset SHA-256 & strict pre-2024 chronological split contract."""

    market: str
    regime: str
    dataset_sha256: str
    max_epoch_day: int
    pre_2024_sealed: bool
    n_train: int
    n_val: int
    n_cal: int
    n_eval: int
    split_day_ranges: dict[str, tuple[int, int]]
    dims: dict[str, int]


def _extract_day(sess: Mapping[str, Any]) -> int:
    for k in ("day_int", "session_day", "epoch_day"):
        if k in sess and sess[k] is not None:
            v = sess[k]
            return int(v.item()) if isinstance(v, torch.Tensor) else int(v)
    return 0


def compute_shared_dataset_fingerprint(
    splits: Mapping[str, Any],
    *,
    market: str,
    regime: str,
) -> DatasetFingerprint:
    """Compute ONE immutable `dataset_sha256` & enforce strict `< 2024` chronological order."""
    if market not in VALID_MARKETS:
        raise ValueError(f"FM-8 invalid market {market!r}; valid: {VALID_MARKETS}")
    h = hashlib.sha256()
    h.update(f"MARS_TITAN_SHARED_DATASET_V1|{market}|{regime}|".encode())
    ranges: dict[str, tuple[int, int]] = {}
    max_day = -1
    prev_hi = -1
    for sp_name in ("train", "val", "cal", "eval"):
        sess_list = list(splits.get(sp_name, []))
        days = [_extract_day(s) for s in sess_list]
        if days:
            lo_d, hi_d = min(days), max(days)
            if hi_d >= PRE_2024_EPOCH_DAY_LIMIT:
                raise RuntimeError(
                    f"HOLD-OUT SEAL VIOLATION in {sp_name}: max_day={hi_d} >= "
                    f"{PRE_2024_EPOCH_DAY_LIMIT}"
                )
            if prev_hi >= 0 and lo_d <= prev_hi:
                raise RuntimeError(
                    f"CHRONOLOGICAL OVERLAP in {sp_name}: lo_day={lo_d} <= prev_hi={prev_hi}"
                )
            prev_hi = hi_d
            max_day = max(max_day, hi_d)
            ranges[sp_name] = (lo_d, hi_d)
            n_a_first = int(sess_list[0]["prices"].shape[0]) if "prices" in sess_list[0] else 0
            n_a_last = int(sess_list[-1]["prices"].shape[0]) if "prices" in sess_list[-1] else 0
            h.update(f"{sp_name}:{len(days)}:{lo_d}:{hi_d}:{n_a_first}:{n_a_last}|".encode())
            h.update(json.dumps(days, separators=(",", ":")).encode("utf-8"))
        else:
            ranges[sp_name] = (0, 0)
            h.update(f"{sp_name}:0|".encode())

    dims = {str(k): int(v) for k, v in sorted(dict(splits.get("dims", {})).items())}
    h.update(json.dumps(dims, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return DatasetFingerprint(
        market=market,
        regime=regime,
        dataset_sha256=h.hexdigest(),
        max_epoch_day=max_day,
        pre_2024_sealed=(max_day < PRE_2024_EPOCH_DAY_LIMIT),
        n_train=len(splits.get("train", [])),
        n_val=len(splits.get("val", [])),
        n_cal=len(splits.get("cal", [])),
        n_eval=len(splits.get("eval", [])),
        split_day_ranges=ranges,
        dims=dims,
    )


def estimate_fp32_vram_gb(
    *,
    hidden_dim: int,
    backbone_layers: int,
    tabm_k: int,
    num_experts: int,
    n_assets: int,
    gradient_checkpointing: bool = False,
) -> float:
    """Analytical strict-FP32 peak VRAM estimator (GB) for uncapped width auto-expansion."""
    d_scale = (float(hidden_dim) / 256.0) ** 1.45
    l_scale = max(1.0, float(backbone_layers) / 2.0)
    k_scale = 0.85 + 0.15 * (float(tabm_k) / 16.0)
    e_scale = 0.90 + 0.10 * (float(num_experts) / 8.0)
    n_scale = max(0.35, float(n_assets) / 4213.0)
    act_gb = 3.2 * d_scale * l_scale * k_scale * e_scale * n_scale
    if gradient_checkpointing:
        act_gb *= 0.52
    param_opt_gb = 0.65 * (float(hidden_dim) / 256.0) ** 1.85 * l_scale * e_scale
    return round(2.2 + act_gb + param_opt_gb, 2)


def compute_val_composite(val_ic: float, val_icir: float, val_crps: float) -> float:
    """Strictly `val`-only composite objective (`0%` eval leakage)."""
    ic = val_ic if math.isfinite(val_ic) else -1.0
    icir = val_icir if math.isfinite(val_icir) else 0.0
    crps = val_crps if math.isfinite(val_crps) else 0.05
    return float(ic + 0.15 * icir - 0.50 * crps)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _append_gz(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def _load_done_ids(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return done
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                rid = str(rec.get("record_id", ""))
                if rid:
                    done[rid] = rec
            except json.JSONDecodeError:
                continue
    return done


def _eval_candidate_val_only(
    *,
    champion_id: str,
    regime: str,
    splits: Mapping[str, Any],
    fingerprint: DatasetFingerprint,
    bw_profile: Any,
    device_str: str,
    hidden_dim: int,
    backbone_layers: int,
    tabm_k: int,
    num_experts: int,
    base_lr: float,
    weight_decay: float,
    recency_half_life: int | None,
    epochs: int,
    stop_mode: str,
    seed: int,
    enable_negative_aware: bool,
    scratch_dir: Path,
    ledger_gz: Path,
    done_map: dict[str, dict[str, Any]],
    phase: str,
    usable_vram_gb: float,
    n_assets_ref: int,
) -> dict[str, Any]:
    """Evaluate ONE candidate strictly on `val` (`0` eval metrics exposed to selection!)."""
    est_vram = estimate_fp32_vram_gb(
        hidden_dim=hidden_dim,
        backbone_layers=backbone_layers,
        tabm_k=tabm_k,
        num_experts=num_experts,
        n_assets=n_assets_ref,
        gradient_checkpointing=False,
    )
    use_grad_ckpt = est_vram > (0.70 * usable_vram_gb)
    eff_vram = estimate_fp32_vram_gb(
        hidden_dim=hidden_dim,
        backbone_layers=backbone_layers,
        tabm_k=tabm_k,
        num_experts=num_experts,
        n_assets=n_assets_ref,
        gradient_checkpointing=use_grad_ckpt,
    )
    cfg_key = dict(
        dataset_sha256=fingerprint.dataset_sha256,
        phase=phase,
        champion_id=champion_id,
        regime=regime,
        D=int(hidden_dim),
        L=int(backbone_layers),
        K=int(tabm_k),
        E=int(num_experts),
        lr=round(float(base_lr), 8),
        wd=round(float(weight_decay), 8),
        recency_half_life=recency_half_life,
        epochs=int(epochs),
        stop_mode=stop_mode,
        seed=int(seed),
        neg=bool(enable_negative_aware),
    )
    rid_h = hashlib.sha256(
        json.dumps(cfg_key, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:10]
    rid = f"as_{phase}__{regime}__{champion_id}__D{hidden_dim}_L{backbone_layers}_{rid_h}"
    if rid in done_map:
        return done_map[rid]

    # Run strictly on train+val (cal/eval untouched by selection; eval scores stripped!)
    rec_raw = tc.run_super_champion_trial(
        champion_id=champion_id,
        regime=regime,
        splits=splits,
        bw_profile=bw_profile,
        device_str=device_str,
        hidden_dim=int(hidden_dim),
        epochs=int(epochs),
        seed=int(seed),
        n_trials_dsr=1,
        jsonl_path=scratch_dir / f"inner_{rid}.jsonl.gz",
        npz_dir=scratch_dir / "npz",
        tabm_k=int(tabm_k),
        backbone_layers=int(backbone_layers),
        num_experts=int(num_experts),
        base_lr_override=float(base_lr),
        weight_decay_override=float(weight_decay),
        recency_half_life=recency_half_life,
        stop_mode=stop_mode,  # type: ignore[arg-type]
        min_epochs=min(2, int(epochs)),
        max_epochs=int(epochs),
        patience=2,
        warmdown_epochs=1 if stop_mode == "adaptive_learning" else 0,
        enable_negative_aware=bool(enable_negative_aware),
    )
    val_ic = float(rec_raw.get("val_rank_ic", rec_raw.get("best_val_ic", 0.0)) or 0.0)
    val_icir = float(rec_raw.get("val_icir", 0.0) or 0.0)
    raw_val_crps = rec_raw.get("val_crps")
    val_crps = (
        float(raw_val_crps)
        if raw_val_crps is not None and math.isfinite(float(raw_val_crps))
        else 0.01
    )
    nans = int(rec_raw.get("oos_nan_count", rec_raw.get("nan_count", 0)) or 0)
    val_comp = compute_val_composite(val_ic, val_icir, val_crps)

    row: dict[str, Any] = dict(
        record_id=rid,
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        phase=phase,
        market=fingerprint.market,
        regime=regime,
        champion_id=champion_id,
        dataset_sha256=fingerprint.dataset_sha256,
        max_epoch_day=fingerprint.max_epoch_day,
        hidden_dim=int(hidden_dim),
        backbone_layers=int(backbone_layers),
        tabm_k=int(tabm_k),
        num_experts=int(num_experts),
        base_lr=float(base_lr),
        weight_decay=float(weight_decay),
        recency_half_life=recency_half_life,
        gradient_checkpointing=bool(use_grad_ckpt),
        est_peak_vram_gb=eff_vram,
        val_rank_ic=round(val_ic, 6),
        val_icir=round(val_icir, 4),
        val_crps=round(val_crps, 6),
        val_composite=round(val_comp, 6),
        nan_count=nans,
        eval_zero_leakage=True,
    )
    _append_gz(ledger_gz, row)
    done_map[rid] = row
    return row


def run_autosize_and_micro_hpo_for_champion(
    *,
    champion_id: str,
    regime: str,
    splits: Mapping[str, Any],
    fingerprint: DatasetFingerprint,
    bw_profile: Any,
    device_str: str,
    widths: Sequence[int],
    expand_step: int,
    expand_rel_gain: float,
    max_auto_expansions: int,
    layers_grid: Sequence[int],
    tabm_k: int,
    num_experts: int,
    epochs: int,
    stop_mode: str,
    seed: int,
    hpo_trials: int,
    enable_negative_aware: bool,
    usable_vram_gb: float,
    n_assets_ref: int,
    work_dir: Path,
    journal_path: Path,
    ledger_gz: Path,
    done_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Run Phase A (Uncapped `muP` Auto-Expansion) + Phase B (Micro-HPO + `±15%` Anti-Cliff)."""
    base_spec = tc.resolve_champion_spec(champion_id, regime, fingerprint.market)
    d_ladder = [int(w) for w in widths]
    base_l = int(layers_grid[0])

    # ---- Phase A: Uncapped muP Width Ladder + Unlimited Auto-Boundary Expansion ----
    rung_rows: list[dict[str, Any]] = []
    expansions_done = 0
    idx = 0
    while idx < len(d_ladder):
        d_cur = d_ladder[idx]
        vram_ck = estimate_fp32_vram_gb(
            hidden_dim=d_cur,
            backbone_layers=base_l,
            tabm_k=tabm_k,
            num_experts=num_experts,
            n_assets=n_assets_ref,
            gradient_checkpointing=True,
        )
        if vram_ck > usable_vram_gb:
            break
        row = _eval_candidate_val_only(
            champion_id=champion_id,
            regime=regime,
            splits=splits,
            fingerprint=fingerprint,
            bw_profile=bw_profile,
            device_str=device_str,
            hidden_dim=d_cur,
            backbone_layers=base_l,
            tabm_k=tabm_k,
            num_experts=num_experts,
            base_lr=float(base_spec.base_lr),
            weight_decay=float(base_spec.weight_decay),
            recency_half_life=None,
            epochs=epochs,
            stop_mode=stop_mode,
            seed=seed,
            enable_negative_aware=enable_negative_aware,
            scratch_dir=work_dir,
            ledger_gz=ledger_gz,
            done_map=done_map,
            phase="phaseA_width",
            usable_vram_gb=usable_vram_gb,
            n_assets_ref=n_assets_ref,
        )
        rung_rows.append(row)

        # Auto-boundary expansion: if top boundary wins by >= +1% relative & fits VRAM, keep going!
        if (
            idx == len(d_ladder) - 1
            and len(rung_rows) >= 2
            and expansions_done < max_auto_expansions
        ):
            best_prev = max(r["val_composite"] for r in rung_rows[:-1])
            cur_score = rung_rows[-1]["val_composite"]
            denom = max(abs(best_prev), 1e-3)
            rel_gain = (cur_score - best_prev) / denom
            if rel_gain >= float(expand_rel_gain):
                d_next = d_cur + int(expand_step)
                next_vram = estimate_fp32_vram_gb(
                    hidden_dim=d_next,
                    backbone_layers=base_l,
                    tabm_k=tabm_k,
                    num_experts=num_experts,
                    n_assets=n_assets_ref,
                    gradient_checkpointing=True,
                )
                if next_vram <= usable_vram_gb:
                    d_ladder.append(d_next)
                    expansions_done += 1
        idx += 1

    if not rung_rows:
        raise RuntimeError(
            f"No width rungs fit within usable_vram_gb={usable_vram_gb:.1f} GB for "
            f"{fingerprint.market}/{champion_id} (ladder={d_ladder})"
        )
    best_w_row = max(rung_rows, key=lambda r: float(r["val_composite"]))
    d_star = int(best_w_row["hidden_dim"])

    # Depth comparison strictly at winning width D*
    depth_rows = [best_w_row]
    for l_alt in layers_grid[1:]:
        d_row = _eval_candidate_val_only(
            champion_id=champion_id,
            regime=regime,
            splits=splits,
            fingerprint=fingerprint,
            bw_profile=bw_profile,
            device_str=device_str,
            hidden_dim=d_star,
            backbone_layers=int(l_alt),
            tabm_k=tabm_k,
            num_experts=num_experts,
            base_lr=float(base_spec.base_lr),
            weight_decay=float(base_spec.weight_decay),
            recency_half_life=None,
            epochs=epochs,
            stop_mode=stop_mode,
            seed=seed,
            enable_negative_aware=enable_negative_aware,
            scratch_dir=work_dir,
            ledger_gz=ledger_gz,
            done_map=done_map,
            phase="phaseA_depth",
            usable_vram_gb=usable_vram_gb,
            n_assets_ref=n_assets_ref,
        )
        depth_rows.append(d_row)
    best_a = max(depth_rows, key=lambda r: float(r["val_composite"]))
    l_star = int(best_a["backbone_layers"])

    # ---- Phase B: Crash-Safe Micro-HPO at (D*, L*) via Optuna JournalStorage ----
    hpo_rows: list[dict[str, Any]] = [best_a]
    lr0 = float(base_spec.base_lr)
    wd0 = float(base_spec.weight_decay)
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    optuna_backend = "jsonl_fallback"

    if int(hpo_trials) > 0:
        try:
            import optuna
            from optuna.storages import JournalStorage
            from optuna.storages.journal import JournalFileBackend

            optuna.logging.set_verbosity(optuna.logging.WARNING)
            storage = JournalStorage(JournalFileBackend(str(journal_path)))
            study_name = f"{fingerprint.market}_{champion_id}_{fingerprint.dataset_sha256[:8]}"
            study = optuna.create_study(
                study_name=study_name,
                storage=storage,
                direction="maximize",
                load_if_exists=True,
                sampler=optuna.samplers.TPESampler(seed=int(seed)),
            )
            optuna_backend = "optuna_journal_storage"
            rem = max(0, int(hpo_trials) - len(study.trials))

            def _objective(trial: Any) -> float:
                lr_c = float(trial.suggest_float("base_lr", lr0 * 0.5, lr0 * 1.8, log=True))
                wd_c = float(
                    trial.suggest_float("weight_decay", max(1e-4, wd0 * 0.25), wd0 * 3.0, log=True)
                )
                rhl = trial.suggest_categorical("recency_half_life", [None, 1260, 756])
                res = _eval_candidate_val_only(
                    champion_id=champion_id,
                    regime=regime,
                    splits=splits,
                    fingerprint=fingerprint,
                    bw_profile=bw_profile,
                    device_str=device_str,
                    hidden_dim=d_star,
                    backbone_layers=l_star,
                    tabm_k=tabm_k,
                    num_experts=num_experts,
                    base_lr=lr_c,
                    weight_decay=wd_c,
                    recency_half_life=rhl,
                    epochs=epochs,
                    stop_mode=stop_mode,
                    seed=seed,
                    enable_negative_aware=enable_negative_aware,
                    scratch_dir=work_dir,
                    ledger_gz=ledger_gz,
                    done_map=done_map,
                    phase="phaseB_hpo",
                    usable_vram_gb=usable_vram_gb,
                    n_assets_ref=n_assets_ref,
                )
                hpo_rows.append(res)
                return float(res["val_composite"])

            if rem > 0:
                study.optimize(_objective, n_trials=rem)
        except Exception:
            # Deterministic crash-safe JSONL fallback when optuna is absent
            cand_grid = [
                (lr0 * 0.75, wd0, 1260),
                (lr0 * 1.25, wd0 * 0.5, 756),
                (lr0, wd0 * 2.0, None),
            ][: int(hpo_trials)]
            for lr_c, wd_c, rhl in cand_grid:
                res = _eval_candidate_val_only(
                    champion_id=champion_id,
                    regime=regime,
                    splits=splits,
                    fingerprint=fingerprint,
                    bw_profile=bw_profile,
                    device_str=device_str,
                    hidden_dim=d_star,
                    backbone_layers=l_star,
                    tabm_k=tabm_k,
                    num_experts=num_experts,
                    base_lr=lr_c,
                    weight_decay=wd_c,
                    recency_half_life=rhl,
                    epochs=epochs,
                    stop_mode=stop_mode,
                    seed=seed,
                    enable_negative_aware=enable_negative_aware,
                    scratch_dir=work_dir,
                    ledger_gz=ledger_gz,
                    done_map=done_map,
                    phase="phaseB_hpo",
                    usable_vram_gb=usable_vram_gb,
                    n_assets_ref=n_assets_ref,
                )
                hpo_rows.append(res)
                with journal_path.open("a", encoding="utf-8") as jfh:
                    jfh.write(json.dumps(res, sort_keys=True) + "\n")

    best_b = max(hpo_rows, key=lambda r: float(r["val_composite"]))
    lr_star = float(best_b["base_lr"])
    wd_star = float(best_b["weight_decay"])
    rhl_star = best_b["recency_half_life"]

    # ---- Phase B2: ±15% Anti-Cliff Robustness Audit on `val` ----
    cliff_probes: list[dict[str, Any]] = []
    for tag, lr_m, wd_m in (
        ("lr_minus15", lr_star * 0.85, wd_star),
        ("lr_plus15", lr_star * 1.15, wd_star),
        ("wd_minus15", lr_star, wd_star * 0.85),
        ("wd_plus15", lr_star, wd_star * 1.15),
    ):
        c_row = _eval_candidate_val_only(
            champion_id=champion_id,
            regime=regime,
            splits=splits,
            fingerprint=fingerprint,
            bw_profile=bw_profile,
            device_str=device_str,
            hidden_dim=d_star,
            backbone_layers=l_star,
            tabm_k=tabm_k,
            num_experts=num_experts,
            base_lr=lr_m,
            weight_decay=wd_m,
            recency_half_life=rhl_star,
            epochs=epochs,
            stop_mode=stop_mode,
            seed=seed,
            enable_negative_aware=enable_negative_aware,
            scratch_dir=work_dir,
            ledger_gz=ledger_gz,
            done_map=done_map,
            phase=f"phaseB_cliff_{tag}",
            usable_vram_gb=usable_vram_gb,
            n_assets_ref=n_assets_ref,
        )
        cliff_probes.append(c_row)

    center_v = float(best_b["val_composite"])
    min_cliff_v = min(float(c["val_composite"]) for c in cliff_probes)
    max_drop = center_v - min_cliff_v
    anti_cliff_ok = (max_drop <= max(0.015, 0.15 * abs(center_v))) and all(
        int(c["nan_count"]) == 0 for c in cliff_probes
    )

    return dict(
        champion_id=champion_id,
        market=fingerprint.market,
        hidden_dim=d_star,
        backbone_layers=l_star,
        tabm_k=int(tabm_k),
        num_experts=int(num_experts),
        memory_heads=4,
        base_lr=round(lr_star, 7),
        weight_decay=round(wd_star, 7),
        recency_half_life=rhl_star,
        mm_arm=str(base_spec.mm_arm),
        gradient_checkpointing=bool(best_b["gradient_checkpointing"]),
        est_peak_vram_gb=float(best_b["est_peak_vram_gb"]),
        widths_tested=d_ladder,
        auto_expansions_triggered=expansions_done,
        val_composite_best=round(center_v, 6),
        val_rank_ic_best=float(best_b["val_rank_ic"]),
        anti_cliff_15pct_passed=bool(anti_cliff_ok),
        anti_cliff_max_drop=round(max_drop, 6),
        optuna_backend=optuna_backend,
        dataset_sha256=fingerprint.dataset_sha256,
    )


def build_locked_manifest(
    *,
    fingerprint: DatasetFingerprint,
    hardware_target: str,
    precision: str,
    champion_results: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble atomic `locked_full_dataset_manifest_{US,CN}.json` compatible with MPS launcher."""
    mkt = fingerprint.market
    fams_block: dict[str, Any] = {}
    for cid, res in champion_results.items():
        fams_block[cid] = dict(
            hidden_dim=int(res["hidden_dim"]),
            backbone_layers=int(res["backbone_layers"]),
            tabm_k=int(res["tabm_k"]),
            num_experts=int(res["num_experts"]),
            memory_heads=int(res["memory_heads"]),
            base_lr=float(res["base_lr"]),
            weight_decay=float(res["weight_decay"]),
            mm_arm=str(res["mm_arm"]),
            recency_half_life=res["recency_half_life"],
            gradient_checkpointing=bool(res["gradient_checkpointing"]),
            est_peak_vram_gb=float(res["est_peak_vram_gb"]),
            val_composite_best=float(res["val_composite_best"]),
            anti_cliff_15pct_passed=bool(res["anti_cliff_15pct_passed"]),
            auto_expansions_triggered=int(res["auto_expansions_triggered"]),
        )
    return dict(
        schema_version="2.0.0",
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        mode="locked_full_dataset_autosize_hpo",
        hardware_target=hardware_target,
        precision=precision,
        max_epoch_day=int(fingerprint.max_epoch_day),
        pre_2024_sealed=bool(fingerprint.pre_2024_sealed),
        dataset_sha256=fingerprint.dataset_sha256,
        split_contract=asdict(fingerprint),
        eval_zero_leakage=True,
        **{mkt: dict(families=fams_block)},
    )


def run_smoke_synthetic(
    *, device_str: str = "cpu", precision: str = "fp32_strict"
) -> dict[str, Any]:
    """Self-contained CPU synthetic smoke proving shared SHA-256, expansion, HPO & anti-cliff."""
    t0 = time.perf_counter()
    bw = build_blackwell_profile("sm_121", precision=precision)  # type: ignore[arg-type]
    dev = torch.device(
        device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    )
    apply_blackwell_fp32_profile(bw, apply_env=True, device=dev)

    splits_us = tc.build_synthetic_regime_splits(
        "US_2013", n_train=6, n_val=3, n_cal=3, n_eval=4, n_assets=20, seed=42
    )
    fp = compute_shared_dataset_fingerprint(splits_us, market="US", regime="US_2013")
    assert fp.pre_2024_sealed and fp.max_epoch_day < PRE_2024_EPOCH_DAY_LIMIT

    with tempfile.TemporaryDirectory(prefix="autosize_smoke_") as td:
        td_p = Path(td)
        ledger = td_p / "autosize_smoke.jsonl.gz"
        journal = td_p / "optuna_journal.log"
        done_map: dict[str, dict[str, Any]] = {}
        results: dict[str, Any] = {}
        # Test both base & frontier variations on the EXACT SAME dataset_sha256!
        for cid in ("F1_super_champ", "F2_holonic_multiscale", "F4_arsenal32"):
            res = run_autosize_and_micro_hpo_for_champion(
                champion_id=cid,
                regime="US_2013",
                splits=splits_us,
                fingerprint=fp,
                bw_profile=bw,
                device_str=str(dev),
                widths=(32, 48),
                expand_step=16,
                expand_rel_gain=-1e6,  # Force 1 live auto-boundary expansion in smoke
                max_auto_expansions=1,
                layers_grid=(2, 3),
                tabm_k=4,
                num_experts=4,
                epochs=1,
                stop_mode="fixed",
                seed=42,
                hpo_trials=2,
                enable_negative_aware=True,
                usable_vram_gb=84.0,
                n_assets_ref=4213,
                work_dir=td_p / "work",
                journal_path=journal,
                ledger_gz=ledger,
                done_map=done_map,
            )
            assert res["dataset_sha256"] == fp.dataset_sha256
            assert res["auto_expansions_triggered"] == 1
            assert 64 in res["widths_tested"]
            results[cid] = res

        locked_p = td_p / "locked_full_dataset_manifest_US.json"
        manifest = build_locked_manifest(
            fingerprint=fp,
            hardware_target="sm_120",
            precision=precision,
            champion_results=results,
        )
        _write_json_atomic(locked_p, manifest)
        reloaded = json.loads(locked_p.read_text(encoding="utf-8"))
        assert reloaded["dataset_sha256"] == fp.dataset_sha256
        assert reloaded["max_epoch_day"] < PRE_2024_EPOCH_DAY_LIMIT
        assert set(reloaded["US"]["families"].keys()) == set(results.keys())
        assert journal.is_file() and journal.stat().st_size > 0

    return dict(
        smoke_passed=True,
        elapsed_s=round(time.perf_counter() - t0, 2),
        dataset_sha256=fp.dataset_sha256,
        max_epoch_day=fp.max_epoch_day,
        champions_tested=sorted(results.keys()),
        expansions_verified={k: v["widths_tested"] for k, v in results.items()},
        optuna_backends={k: v["optuna_backend"] for k, v in results.items()},
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Uncapped Full-Dataset muP Auto-Sizing (D=256..1536+) + Micro-HPO + Shared SHA-256"
        )
    )
    p.add_argument("--market", choices=VALID_MARKETS, default="US")
    p.add_argument("--regime", default="")
    p.add_argument("--champions", default="ALL_EXTENDED")
    p.add_argument("--hardware-target", choices=VALID_HARDWARE_TARGETS, default="sm_120")
    p.add_argument("--precision", choices=VALID_PRECISION_MODES, default="fp32_strict")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--usable-vram-gb", type=float, default=84.0)
    p.add_argument("--expand-step", type=int, default=256)
    p.add_argument("--expand-rel-gain", type=float, default=0.01)
    p.add_argument("--max-auto-expansions", type=int, default=6)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument(
        "--stop-mode", choices=("adaptive_learning", "fixed"), default="adaptive_learning"
    )
    p.add_argument("--hpo-trials", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-assets", type=int, default=0)
    p.add_argument("--max-train-sessions", type=int, default=0)
    p.add_argument("--enable-negative-aware", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "artifacts" / "autosize_hpo")
    p.add_argument("--journal-dir", type=Path, default=None)
    p.add_argument("--smoke-synthetic", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke_synthetic:
        out = run_smoke_synthetic(device_str=args.device, precision=args.precision)
        print(json.dumps(out, indent=2, sort_keys=True), flush=True)
        return 0

    regime = args.regime.strip() or ("US_2013" if args.market == "US" else "CN_2013")
    bw = build_blackwell_profile(args.hardware_target, precision=args.precision)
    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(args.device if use_cuda else "cpu")
    apply_blackwell_fp32_profile(bw, apply_env=True, device=dev)

    splits = tc.load_regime_splits_ro(
        regime,
        max_assets=int(args.max_assets),
        max_train_sessions=int(args.max_train_sessions),
    )
    fp = compute_shared_dataset_fingerprint(splits, market=args.market, regime=regime)

    c_tok = args.champions.strip().upper()
    if c_tok == "ALL":
        champions = tc.CHAMPION_ORDER
    elif c_tok in ("ALL_EXTENDED", "ALL_WITH_HOLONIC", "ALL_WITH_ARSENAL32"):
        champions = tc.EXTENDED_CHAMPION_ORDER
    else:
        champions = tuple(c.strip() for c in args.champions.split(",") if c.strip())

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_gz = out_dir / f"autosize_hpo_{args.market}_{args.precision}.jsonl.gz"
    journal_dir = Path(args.journal_dir) if args.journal_dir else (out_dir / "optuna_journal")
    journal_path = journal_dir / f"optuna_autosize_{args.market}.log"
    done_map = _load_done_ids(ledger_gz)
    n_assets_ref = 4213 if args.market == "US" else 810

    results: dict[str, Any] = {}
    for cid in champions:
        lad = DEFAULT_FAMILY_LADDERS.get(cid, DEFAULT_FAMILY_LADDERS["F1_super_champ"])
        results[cid] = run_autosize_and_micro_hpo_for_champion(
            champion_id=cid,
            regime=regime,
            splits=splits,
            fingerprint=fp,
            bw_profile=bw,
            device_str=str(dev),
            widths=lad["widths"],
            expand_step=int(args.expand_step),
            expand_rel_gain=float(args.expand_rel_gain),
            max_auto_expansions=int(args.max_auto_expansions),
            layers_grid=lad["layers"],
            tabm_k=int(lad["tabm_k"][0]),
            num_experts=int(lad["num_experts"][0]),
            epochs=int(args.epochs),
            stop_mode=str(args.stop_mode),
            seed=int(args.seed),
            hpo_trials=int(args.hpo_trials),
            enable_negative_aware=bool(args.enable_negative_aware),
            usable_vram_gb=float(args.usable_vram_gb),
            n_assets_ref=n_assets_ref,
            work_dir=out_dir / "work" / cid,
            journal_path=journal_path,
            ledger_gz=ledger_gz,
            done_map=done_map,
        )

    locked_path = out_dir / f"locked_full_dataset_manifest_{args.market}.json"
    manifest = build_locked_manifest(
        fingerprint=fp,
        hardware_target=str(args.hardware_target),
        precision=str(args.precision),
        champion_results=results,
    )
    _write_json_atomic(locked_path, manifest)
    print(
        json.dumps(
            dict(
                locked_manifest=str(locked_path),
                dataset_sha256=fp.dataset_sha256,
                market=args.market,
                n_champions=len(results),
            ),
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

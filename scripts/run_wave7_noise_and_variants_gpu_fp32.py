#!/usr/bin/env python3
"""Wave-7C Strict-FP32 GPU Frontier Variants & Extreme Noise Rejection Lab (`<2024`, FM-8).

100% self-contained production benchmark & ablation lab (`0` hardcoded user or scratch paths)
enforcing strict IEEE `FP32` (`allow_tf32=False`, no autocast/bf16), uncapped full universes
(`--max-assets 0`), strict pre-2024 seal (`max_epoch_day < 19723`), FM-8 US vs CN separation
(incl. 10 bps CN stamp duty), RAM safety guard (`MemAvailable >= 24 GiB`), resume-safe
RFC-1952 `.jsonl.gz`, canonical 20-key `.npz` dumps, and HARD anti-cash-hiding gross-exposure
auditing (`mean_gross_exposure >= 0.65`).

Parts (`--part`):
  - `variants`: Paired strict-FP32 GPU benchmark of landed frontier variations:
      (a) `F2_holonic_multiscale` vs `F2_super_champ`
      (b) `F4_arsenal32` vs `F4_super_champ`
      (c) `F5_apex_holonic` & `F5_apex_arsenal32` vs `F5_super_champ` (`F5_apex_agentic`)
    across `US_2013`, `CN_2013`, and choppy OOD `US_2015`.
  - `noise_ablation`: Paired strict-FP32 Wave-7A Extreme Noise Rejection ablations (Phase 2).
  - `full_history`: Multi-year / full-history pre-2024 US & CN validation (Phase 2).
  - `perf_n6000`: Strict-FP32 `N=6000` step-latency, peak VRAM, and zero-sync audit (Phase 2).
  - `all`: Run enabled parts sequentially.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Enforce allocator fragmentation guard and polite CPU thread cap before CUDA init
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")
torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
WORK_DIR = Path(
    os.environ.get("MARS_TITAN_WORK_DIR", str(REPO_ROOT / "artifacts" / "wave7_campaign"))
)
DEFAULT_OUT_GZ = WORK_DIR / "wave7_variants_gpu_fp32.jsonl.gz"
DEFAULT_NPZ_DIR = WORK_DIR / "wave7_preds"

for _p in (str(REPO_SRC), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_and_certify_5families_fp32 as s6  # noqa: E402

from mars_titan.ops.blackwell_fp32_profile import (  # noqa: E402
    VALID_HARDWARE_TARGETS,
    VALID_PRECISION_MODES,
    BlackwellProfile,
    build_blackwell_profile,
)

# Phase 1 paired frontier variation benchmark registry
VARIANT_BENCHMARK_CHAMPIONS: tuple[str, ...] = (
    "F2_super_champ",
    "F2_holonic_multiscale",
    "F4_super_champ",
    "F4_arsenal32",
    "F5_super_champ",
    "F5_apex_holonic",
    "F5_apex_arsenal32",
)

VARIANT_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("F2_holonic_vs_base", "F2_holonic_multiscale", "F2_super_champ"),
    ("F4_arsenal32_vs_base", "F4_arsenal32", "F4_super_champ"),
    ("F5_holonic_vs_apex", "F5_apex_holonic", "F5_super_champ"),
    ("F5_arsenal32_vs_apex", "F5_apex_arsenal32", "F5_super_champ"),
    ("F1_interloop_vs_base", "F1_interloop", "F1_super_champ"),
    ("F2_interloop_vs_base", "F2_interloop", "F2_super_champ"),
    ("F3_interloop_vs_base", "F3_interloop", "F3_super_champ"),
    ("F4_interloop_vs_base", "F4_interloop", "F4_super_champ"),
    ("F5_interloop_vs_apex", "F5_apex_interloop", "F5_super_champ"),
    ("F1_conscious_vs_base", "F1_conscious", "F1_super_champ"),
    ("F2_conscious_vs_base", "F2_conscious", "F2_super_champ"),
    ("F3_conscious_vs_base", "F3_conscious", "F3_super_champ"),
    ("F4_conscious_vs_base", "F4_conscious", "F4_super_champ"),
    ("F5_conscious_vs_apex", "F5_apex_conscious", "F5_super_champ"),
    ("F1_gauge_vs_base", "F1_gauge", "F1_super_champ"),
    ("F2_gauge_vs_base", "F2_gauge", "F2_super_champ"),
    ("F3_gauge_vs_base", "F3_gauge", "F3_super_champ"),
    ("F4_gauge_vs_base", "F4_gauge", "F4_super_champ"),
    ("F5_gauge_vs_apex", "F5_apex_gauge", "F5_super_champ"),
)

# FM-8 friction-calibrated noise deadzone half-widths (5 bps US vs 15 bps CN incl. 10 bps stamp)
MARKET_DEADZONE_BPS: dict[str, float] = {
    "US": 5.0,
    "CN": 15.0,
}

MIN_GROSS_EXPOSURE_FLOOR: float = 0.65


# ---------------------------------------------------------------------------
# Hardware / RAM Safety & Audited Economics / Gross Exposure Helpers
# ---------------------------------------------------------------------------


def read_mem_available_gib() -> float:
    """Read Linux `/proc/meminfo` MemAvailable in GiB (fail-open only if unavailable)."""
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
    """Fail-closed RAM safety check keeping shared DGX GB10 unified RAM >= 24 GiB free."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    avail = read_mem_available_gib()
    if min_mem_avail_gb > 0.0 and avail < float(min_mem_avail_gb):
        raise RuntimeError(
            f"RAM SAFETY ABORT ({context}): MemAvailable={avail:.2f} GiB < "
            f"min_mem_avail_gb={min_mem_avail_gb:.2f} GiB"
        )
    return round(avail, 2)


def compute_weights_and_gross_audit(
    pred: np.ndarray,
    y: np.ndarray,
    bounds: Sequence[tuple[int, int]] | np.ndarray,
    *,
    market: str,
    gross_floor: float = MIN_GROSS_EXPOSURE_FLOOR,
    weights_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit session gross exposure (anti-cash-hiding >= 0.65) and dual-polarity precision."""
    p_arr = np.asarray(pred, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    bounds_list = [(int(lo), int(hi)) for lo, hi in bounds]
    deadzone = float(MARKET_DEADZONE_BPS.get(market.upper(), 5.0)) * 1e-4

    gross_list: list[float] = []
    active_frac_list: list[float] = []
    pos_hits: list[float] = []
    neg_hits: list[float] = []
    clean_dir_hits: list[float] = []
    noise_fracs: list[float] = []

    w_ov = None if weights_override is None else np.asarray(weights_override, dtype=np.float64)
    for lo, hi in bounds_list:
        if hi <= lo:
            continue
        ps = p_arr[lo:hi]
        ys = y_arr[lo:hi]
        ok = np.isfinite(ps) & np.isfinite(ys)
        if not np.any(ok):
            gross_list.append(0.0)
            active_frac_list.append(0.0)
            continue
        ps_ok = ps[ok]
        ys_ok = ys[ok]
        if w_ov is not None:
            wt = w_ov[lo:hi][ok]
            g_t = float(np.sum(np.abs(wt)))
            active_t = float(np.mean(np.abs(wt) > 1e-9))
        else:
            z = ps_ok - float(np.mean(ps_ok))
            s = float(np.sum(np.abs(z)))
            if s > 1e-12:
                wt = z / s
                g_t = float(np.sum(np.abs(wt)))
                active_t = float(np.mean(np.abs(wt) > 1e-9))
            else:
                wt = np.zeros_like(ps_ok)
                g_t = 0.0
                active_t = 0.0
        gross_list.append(g_t)
        active_frac_list.append(active_t)

        # Dual-polarity precision & dead-zone noise metrics (FM-8 calibrated c_market)
        is_noise = np.abs(ys_ok) <= deadzone
        noise_fracs.append(float(np.mean(is_noise)))
        clean_mask = ~is_noise
        if np.any(clean_mask):
            p_c = ps_ok[clean_mask] - float(np.mean(ps_ok))
            y_c = ys_ok[clean_mask]
            clean_dir_hits.append(float(np.mean((p_c * y_c) > 0.0)))
        if len(ps_ok) >= 5:
            order = np.argsort(ps_ok, kind="stable")
            y_ord = ys_ok[order]
            k_q = max(1, len(y_ord) // 5)
            pos_hits.append(float(np.mean(y_ord[-k_q:] > deadzone)))
            neg_hits.append(float(np.mean(y_ord[:k_q] < -deadzone)))

    mean_gross = float(np.mean(gross_list)) if gross_list else 0.0
    min_gross = float(np.min(gross_list)) if gross_list else 0.0
    p05_gross = float(np.percentile(gross_list, 5)) if gross_list else 0.0
    pos_prec = float(np.mean(pos_hits)) if pos_hits else 0.0
    neg_prec = float(np.mean(neg_hits)) if neg_hits else 0.0
    dual_f1 = (
        2.0 * pos_prec * neg_prec / max(pos_prec + neg_prec, 1e-12)
        if (pos_prec + neg_prec) > 0.0
        else 0.0
    )
    return dict(
        oos_mean_gross_exposure=round(mean_gross, 5),
        oos_min_gross_exposure=round(min_gross, 5),
        oos_p05_gross_exposure=round(p05_gross, 5),
        oos_active_asset_frac=round(
            float(np.mean(active_frac_list)) if active_frac_list else 0.0, 4
        ),
        gross_floor_target=float(gross_floor),
        gross_floor_065_passed=bool(mean_gross >= float(gross_floor) - 1e-6),
        deadzone_bps=float(MARKET_DEADZONE_BPS.get(market.upper(), 5.0)),
        eval_noise_zone_frac=round(float(np.mean(noise_fracs)) if noise_fracs else 0.0, 4),
        oos_clean_sign_acc=round(float(np.mean(clean_dir_hits)) if clean_dir_hits else 0.0, 5),
        oos_pos_alpha_top_q_prec=round(pos_prec, 5),
        oos_neg_alpha_bot_q_prec=round(neg_prec, 5),
        oos_dual_polarity_f1=round(dual_f1, 5),
    )


def _augment_record_with_gross_audit(
    rec: dict[str, Any],
    *,
    gross_floor: float = MIN_GROSS_EXPOSURE_FLOOR,
) -> dict[str, Any]:
    """Attach audited gross-exposure and dual-polarity precision fields from 20-key NPZ."""
    npz_str = rec.get("npz_path")
    if not npz_str or not Path(str(npz_str)).is_file():
        return rec
    with np.load(str(npz_str), allow_pickle=False) as z:
        audit = compute_weights_and_gross_audit(
            z["ev_pred"],
            z["ev_y"],
            z["ev_bounds"],
            market=str(rec["market"]),
            gross_floor=gross_floor,
        )
    out = dict(rec)
    out.update(audit)
    return out


def _safe_pct_delta(cand: float, base: float, *, lower_is_better: bool = False) -> float | None:
    if not (math.isfinite(cand) and math.isfinite(base)):
        return None
    denom = abs(base)
    if denom < 1e-9:
        return None
    diff = (base - cand) if lower_is_better else (cand - base)
    return round(100.0 * diff / denom, 2)


def _trial_record_id(
    *,
    prefix: str,
    champion_id: str,
    regime: str,
    market: str,
    precision: str,
    hidden_dim: int,
    epochs: int,
    seed: int,
    enrichment: str,
    tabm_k: int = 0,
    extra_tag: Mapping[str, Any] | None = None,
) -> str:
    rid_obj: dict[str, Any] = dict(
        champion_id=champion_id,
        regime=regime,
        market=market,
        precision=precision,
        hidden_dim=int(hidden_dim),
        epochs=int(epochs),
        seed=int(seed),
        enrichment=enrichment,
    )
    if int(tabm_k) > 0:
        rid_obj["tabm_k"] = int(tabm_k)
    if extra_tag:
        rid_obj.update(extra_tag)
    rid_hash = hashlib.sha256(
        json.dumps(rid_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:8]
    return (
        f"{prefix}__{regime}__{champion_id}__{precision}"
        f"__D{int(hidden_dim)}_s{int(seed)}_{rid_hash}"
    )


# ---------------------------------------------------------------------------
# Phase 1: Paired Strict-FP32 GPU Frontier Variants Benchmark
# ---------------------------------------------------------------------------


def run_frontier_variants_suite(
    *,
    regimes: Sequence[str],
    champions: Sequence[str],
    seeds: Sequence[int],
    bw_profile: BlackwellProfile,
    device_str: str,
    hidden_dim: int,
    epochs_override: int,
    tabm_k: int,
    max_assets: int,
    out_gz: Path,
    npz_dir: Path,
    min_mem_avail_gb: float = 24.0,
    gross_floor: float = MIN_GROSS_EXPOSURE_FLOOR,
    synthetic_splits_map: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run paired strict-FP32 benchmark of landed frontier variants across regimes & seeds."""
    done_map = s6.load_done_gz(out_gz)
    all_records: dict[tuple[str, str], list[dict[str, Any]]] = {}
    n_trials_total = len(champions) * len(seeds)

    for regime in regimes:
        if synthetic_splits_map is not None:
            splits = synthetic_splits_map[regime]
        else:
            assert_ram_headroom(min_mem_avail_gb, context=f"before load {regime}")
            splits = s6.load_regime_splits_ro(regime, max_assets=int(max_assets))

        market = str(splits["market"])
        enrich = str(splits.get("enrichment_mode", "D2"))
        ep = (
            int(epochs_override)
            if int(epochs_override) > 0
            else int(s6.REGIME_META[regime]["default_epochs"])
        )

        for cid in champions:
            spec_r = s6.resolve_champion_spec(cid, regime, market)
            rid_extra: dict[str, Any] = {}
            if spec_r.use_extreme_noise_filter:
                rid_extra["enable_wave7_noise_rejection"] = True
            if spec_r.use_interloop:
                rid_extra["enable_interloop"] = True
            if spec_r.use_conscious:
                rid_extra["enable_conscious"] = True
            if spec_r.use_gauge:
                rid_extra["enable_gauge"] = True
            rec_list: list[dict[str, Any]] = []
            for sd in seeds:
                rid = _trial_record_id(
                    prefix="w7v",
                    champion_id=cid,
                    regime=regime,
                    market=market,
                    precision=bw_profile.precision,
                    hidden_dim=int(hidden_dim),
                    epochs=ep,
                    seed=int(sd),
                    enrichment=enrich,
                    tabm_k=int(tabm_k),
                    extra_tag=rid_extra or None,
                )
                if rid in done_map and "oos_mean_gross_exposure" in done_map[rid]:
                    rec = done_map[rid]
                    print(
                        f"[W7V][RESUME] {rid} oos_ic={rec['oos_rank_ic']:+.5f} "
                        f"SR1x/2x={rec['oos_net_sharpe_1x']:+.2f}/{rec['oos_net_sharpe_2x']:+.2f} "
                        f"gross={rec['oos_mean_gross_exposure']:.3f}",
                        flush=True,
                    )
                    rec_list.append(rec)
                    continue

                mem_before = assert_ram_headroom(
                    min_mem_avail_gb, context=f"before {regime}/{cid}/s{sd}"
                )
                raw_rec = s6.run_super_champion_trial(
                    champion_id=cid,
                    regime=regime,
                    splits=splits,
                    bw_profile=bw_profile,
                    device_str=device_str,
                    hidden_dim=int(hidden_dim),
                    epochs=ep,
                    seed=int(sd),
                    n_trials_dsr=n_trials_total,
                    jsonl_path=None,  # write enriched record with gross_exposure audit once!
                    npz_dir=npz_dir,
                    tabm_k=int(tabm_k),
                    record_id_prefix="w7v",
                )
                assert raw_rec["allow_tf32"] is False, "Strict FP32 violated: allow_tf32=True"
                assert raw_rec["autocast_enabled"] is False, "Strict FP32 violated: autocast=True"
                assert raw_rec["strictly_pre_2024"] is True, "Pre-2024 seal violated!"

                rec = _augment_record_with_gross_audit(raw_rec, gross_floor=gross_floor)
                rec["stage"] = "wave7c_variants_gpu_fp32"
                rec["mem_available_gib_before"] = mem_before
                rec["mem_available_gib_after"] = round(read_mem_available_gib(), 2)
                rec["generated_utc"] = datetime.datetime.now(datetime.UTC).isoformat()

                s6.append_record_gz(out_gz, rec)
                done_map[str(rec["record_id"])] = rec
                rec_list.append(rec)
                print(
                    f"[W7V][DONE][{regime}][{cid}][s{sd}] "
                    f"IC={rec['oos_rank_ic']:+.5f} SR1x/2x={rec['oos_net_sharpe_1x']:+.2f}/"
                    f"{rec['oos_net_sharpe_2x']:+.2f} DD1x/2x={rec['oos_max_dd_1x']:.4f}/"
                    f"{rec['oos_max_dd_2x']:.4f} TO={rec['oos_turnover']:.3f} "
                    f"ECE={rec['oos_ece']:.4f} CRPS={rec['oos_crps']:.5f} "
                    f"gross={rec.get('oos_mean_gross_exposure', 0.0):.3f} "
                    f"nan={rec['oos_nan_count']} wall={rec['wall_s']:.1f}s "
                    f"ram_avail={rec['mem_available_gib_after']:.1f}GiB",
                    flush=True,
                )
            all_records[(regime, cid)] = rec_list

        # Release regime tensors between regimes to keep unified RAM clean
        if synthetic_splits_map is None:
            del splits
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Build paired comparison summary (exact raw deltas + plain % changes + anti-cash-hiding)
    paired_rows: list[dict[str, Any]] = []
    for regime in regimes:
        for pair_name, cand_id, base_id in VARIANT_PAIRS:
            c_recs = all_records.get((regime, cand_id), [])
            b_recs = all_records.get((regime, base_id), [])
            if not c_recs or not b_recs:
                continue

            def _avg(recs: Sequence[Mapping[str, Any]], key: str) -> float:
                vals = [float(r[key]) for r in recs if r.get(key) is not None]
                return float(np.mean(vals)) if vals else float("nan")

            c_ic, b_ic = _avg(c_recs, "oos_rank_ic"), _avg(b_recs, "oos_rank_ic")
            c_val, b_val = _avg(c_recs, "val_rank_ic"), _avg(b_recs, "val_rank_ic")
            c_sr1, b_sr1 = _avg(c_recs, "oos_net_sharpe_1x"), _avg(b_recs, "oos_net_sharpe_1x")
            c_sr2, b_sr2 = _avg(c_recs, "oos_net_sharpe_2x"), _avg(b_recs, "oos_net_sharpe_2x")
            c_dd1, b_dd1 = _avg(c_recs, "oos_max_dd_1x"), _avg(b_recs, "oos_max_dd_1x")
            c_dd2, b_dd2 = _avg(c_recs, "oos_max_dd_2x"), _avg(b_recs, "oos_max_dd_2x")
            c_to, b_to = _avg(c_recs, "oos_turnover"), _avg(b_recs, "oos_turnover")
            c_ece, b_ece = _avg(c_recs, "oos_ece"), _avg(b_recs, "oos_ece")
            c_crps, b_crps = _avg(c_recs, "oos_crps"), _avg(b_recs, "oos_crps")
            c_gr, b_gr = (
                _avg(c_recs, "oos_mean_gross_exposure"),
                _avg(b_recs, "oos_mean_gross_exposure"),
            )
            c_nans = int(sum(int(r.get("oos_nan_count", 0)) for r in c_recs))
            b_nans = int(sum(int(r.get("oos_nan_count", 0)) for r in b_recs))
            gross_ok = bool(c_gr >= gross_floor - 1e-6 and b_gr >= gross_floor - 1e-6)

            paired_rows.append(
                dict(
                    regime=regime,
                    pair=pair_name,
                    candidate=cand_id,
                    baseline=base_id,
                    n_seeds=min(len(c_recs), len(b_recs)),
                    base_val_ic=round(b_val, 5),
                    cand_val_ic=round(c_val, 5),
                    delta_val_ic=round(c_val - b_val, 5),
                    base_oos_ic=round(b_ic, 5),
                    cand_oos_ic=round(c_ic, 5),
                    delta_oos_ic=round(c_ic - b_ic, 5),
                    oos_ic_pct_change=_safe_pct_delta(c_ic, b_ic),
                    base_sr1x=round(b_sr1, 3),
                    cand_sr1x=round(c_sr1, 3),
                    delta_sr1x=round(c_sr1 - b_sr1, 3),
                    base_sr2x=round(b_sr2, 3),
                    cand_sr2x=round(c_sr2, 3),
                    delta_sr2x=round(c_sr2 - b_sr2, 3),
                    base_dd1x=round(b_dd1, 5),
                    cand_dd1x=round(c_dd1, 5),
                    dd1x_reduction_pct=_safe_pct_delta(c_dd1, b_dd1, lower_is_better=True),
                    base_dd2x=round(b_dd2, 5),
                    cand_dd2x=round(c_dd2, 5),
                    dd2x_reduction_pct=_safe_pct_delta(c_dd2, b_dd2, lower_is_better=True),
                    base_turnover=round(b_to, 4),
                    cand_turnover=round(c_to, 4),
                    delta_turnover=round(c_to - b_to, 4),
                    base_ece=round(b_ece, 5),
                    cand_ece=round(c_ece, 5),
                    ece_reduction_pct=_safe_pct_delta(c_ece, b_ece, lower_is_better=True),
                    base_crps=round(b_crps, 6),
                    cand_crps=round(c_crps, 6),
                    crps_reduction_pct=_safe_pct_delta(c_crps, b_crps, lower_is_better=True),
                    base_gross=round(b_gr, 4),
                    cand_gross=round(c_gr, 4),
                    gross_floor_065_passed=gross_ok,
                    total_nan_count=c_nans + b_nans,
                    verdict=(
                        "WIN_IC_AND_SR2X"
                        if (c_ic > b_ic and c_sr2 > b_sr2 and c_nans == 0 and gross_ok)
                        else (
                            "MIXED_IC_WIN"
                            if (c_ic > b_ic and c_nans == 0 and gross_ok)
                            else (
                                "MIXED_SR2X_WIN"
                                if (c_sr2 > b_sr2 and c_nans == 0 and gross_ok)
                                else "FALSIFIED_REGRESSION"
                            )
                        )
                    ),
                )
            )

    summary = dict(
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        stage="wave7c_variants_summary",
        precision=bw_profile.precision,
        hidden_dim=int(hidden_dim),
        epochs_override=int(epochs_override),
        seeds=[int(x) for x in seeds],
        regimes=list(regimes),
        out_gz=str(out_gz),
        n_pairs_evaluated=len(paired_rows),
        paired_comparisons=paired_rows,
    )
    sum_path = out_gz.with_name(f"{out_gz.stem.replace('.jsonl', '')}_summary.json")
    s6._write_json_atomic(sum_path, summary)
    print(json.dumps(s6._json_clean(summary), indent=2, sort_keys=True), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Phase 2A: Wave-7A Extreme Noise Rejection + Shaper Paired GPU Ablation
# ---------------------------------------------------------------------------


def evaluate_shaper_on_npz(
    npz_path: Path,
    *,
    market: str,
    gross_floor: float = MIN_GROSS_EXPOSURE_FLOOR,
) -> dict[str, Any]:
    """Fit `ExtremeNoiseAbstentionShaper` strictly on `cal` and audit `eval` (0 leak)."""
    from mars_titan.evaluation.granular_evaluator import evaluate_granular_six_dimensions
    from mars_titan.models.mmarrs.extreme_noise_rejection_sota import (
        ExtremeNoiseAbstentionShaper,
    )
    from mars_titan.models.mmarrs.negative_aware_learning_sota import (
        compute_audited_economics_metrics,
    )

    with np.load(str(npz_path), allow_pickle=False) as z:
        cal_day = np.asarray(z["cal_day"], dtype=np.int64)
        ev_day = np.asarray(z["ev_day"], dtype=np.int64)
        max_day = max(int(np.max(cal_day)), int(np.max(ev_day)))
        if max_day >= s6.PRE_2024_DAY_LIMIT:
            raise RuntimeError(f"SEAL VIOLATION in {npz_path}: max_day={max_day} >= 19723")

        def _pack(pref: str) -> dict[str, torch.Tensor]:
            d = {
                k: torch.from_numpy(np.asarray(z[f"{pref}_{k}"]))
                for k in ("pred", "y", "vol", "adv", "conf", "aid", "bounds")
            }
            if f"{pref}_p_noise" in z.files:
                pn = np.asarray(z[f"{pref}_p_noise"], dtype=np.float32)
                if float(np.std(pn)) > 1e-6:
                    d["p_noise"] = torch.from_numpy(pn)
            if f"{pref}_z_noise_energy" in z.files:
                zn = np.asarray(z[f"{pref}_z_noise_energy"], dtype=np.float32)
                if float(np.std(zn)) > 1e-6:
                    d["z_noise_energy"] = torch.from_numpy(zn)
            return d

        cal_t = _pack("cal")
        ev_t = _pack("ev")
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

    shaper = ExtremeNoiseAbstentionShaper(
        market="CN" if market.upper() == "CN" else "US",
        gross_floor=float(gross_floor),
    )
    cal_info = shaper.fit_cal(cal_t, n_steps=60, max_day=int(np.max(cal_day)))
    ev_out = shaper.transform_eval(ev_t, max_day=int(np.max(ev_day)))

    p_sh = ev_out["pred_shaped"].detach().cpu().numpy().astype(np.float32)
    w_sh = ev_out["weights_shaped"].detach().cpu().numpy().astype(np.float64)
    keep = ev_out["keep_mask"].detach().cpu().numpy().astype(bool)
    gross_s = ev_out["gross_exposure"].detach().cpu().numpy().astype(np.float64)

    rep_sh = evaluate_granular_six_dimensions(
        y=ev_y,
        pred=p_sh,
        bounds=ev_bounds,
        quantiles=ev_q,
        exposures=ev_exp,
        volatility=ev_vol,
        liquidity=ev_adv,
        portfolio_weights=w_sh,
        asset_ids=ev_aid,
        market="CN" if market.upper() == "CN" else "US",
        n_trials=1,
    )
    aud_sh = compute_audited_economics_metrics(rep_sh["dim4_uncertainty"], rep_sh["dim6_economics"])
    gross_aud = compute_weights_and_gross_audit(
        p_sh, ev_y, ev_bounds, market=market, gross_floor=gross_floor, weights_override=w_sh
    )
    deadzone = float(MARKET_DEADZONE_BPS.get(market.upper(), 5.0)) * 1e-4
    fin = np.isfinite(ev_pred) & np.isfinite(ev_y)
    base_correct = (ev_pred[fin] * ev_y[fin]) > 0.0
    is_noise_or_trap = (~base_correct) | (np.abs(ev_y[fin]) <= deadzone)
    km = keep[fin]
    rej = ~km
    trap_rej_acc = float(np.mean(is_noise_or_trap[rej])) if np.any(rej) else 0.0
    kept_clean = km & (np.abs(ev_y[fin]) > deadzone)
    kept_clean_acc = (
        float(np.mean((p_sh[fin][kept_clean] * ev_y[fin][kept_clean]) > 0.0))
        if np.any(kept_clean)
        else 0.0
    )
    return dict(
        cal_fit=cal_info,
        shaper_rank_ic=round(float(rep_sh["dim2_ranking"]["rank_ic_mean"]), 5),
        shaper_sr1x=round(float(rep_sh["dim6_economics"]["net_sharpe_1x"]), 3),
        shaper_sr2x=round(float(rep_sh["dim6_economics"]["net_sharpe_2x"]), 3),
        shaper_max_dd_1x=round(float(aud_sh["oos_max_dd_1x"]), 5),
        shaper_max_dd_2x=round(float(aud_sh["oos_max_dd_2x"]), 5),
        shaper_turnover=round(float(rep_sh["dim6_economics"]["turnover_mean"]), 4),
        shaper_ece=round(float(aud_sh["oos_ece"]), 5),
        shaper_mean_gross=round(float(np.mean(gross_s)) if len(gross_s) else 0.0, 5),
        shaper_min_gross=round(float(np.min(gross_s)) if len(gross_s) else 0.0, 5),
        shaper_gross_floor_065_passed=bool(gross_aud["gross_floor_065_passed"]),
        shaper_reject_rate=round(float(np.mean(rej)) if len(rej) else 0.0, 4),
        shaper_trap_noise_rejection_acc=round(trap_rej_acc, 5),
        shaper_kept_clean_sign_acc=round(kept_clean_acc, 5),
        shaper_pos_alpha_prec=gross_aud["oos_pos_alpha_top_q_prec"],
        shaper_neg_alpha_prec=gross_aud["oos_neg_alpha_bot_q_prec"],
        shaper_dual_polarity_f1=gross_aud["oos_dual_polarity_f1"],
        shaper_nan_count=int(np.sum(~np.isfinite(w_sh))),
    )


WAVE7A_ABLATION_ARMS: tuple[tuple[str, str, bool], ...] = (
    ("F4_base", "F4_super_champ", False),
    ("F4_wave7_noise", "F4_super_champ", True),
    ("F5_base", "F5_super_champ", False),
    ("F5_apex_noise_disentangled", "F5_apex_noise_disentangled", True),
)

WAVE7A_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("F4_wave7_vs_base", "F4_wave7_noise", "F4_base"),
    ("F5_wave7_noise_vs_apex", "F5_apex_noise_disentangled", "F5_base"),
)


def run_wave7_noise_ablation_suite(
    *,
    regimes: Sequence[str],
    seeds: Sequence[int],
    bw_profile: BlackwellProfile,
    device_str: str,
    hidden_dim: int,
    epochs_override: int,
    tabm_k: int,
    max_assets: int,
    out_gz: Path,
    npz_dir: Path,
    min_mem_avail_gb: float = 24.0,
    gross_floor: float = MIN_GROSS_EXPOSURE_FLOOR,
    synthetic_splits_map: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run paired strict-FP32 Wave-7A Extreme Noise Rejection + Shaper GPU ablation."""
    done_map = s6.load_done_gz(out_gz)
    arm_recs: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for regime in regimes:
        if synthetic_splits_map is not None:
            splits = synthetic_splits_map[regime]
        else:
            assert_ram_headroom(min_mem_avail_gb, context=f"noise_ablation load {regime}")
            splits = s6.load_regime_splits_ro(regime, max_assets=int(max_assets))
        market = str(splits["market"])
        enrich = str(splits.get("enrichment_mode", "D2"))
        ep = (
            int(epochs_override)
            if int(epochs_override) > 0
            else int(s6.REGIME_META[regime]["default_epochs"])
        )

        for arm_lbl, cid, w7_flag in WAVE7A_ABLATION_ARMS:
            recs: list[dict[str, Any]] = []
            for sd in seeds:
                rid = _trial_record_id(
                    prefix="w7n",
                    champion_id=cid,
                    regime=regime,
                    market=market,
                    precision=bw_profile.precision,
                    hidden_dim=int(hidden_dim),
                    epochs=ep,
                    seed=int(sd),
                    enrichment=enrich,
                    tabm_k=int(tabm_k),
                    extra_tag={"enable_wave7_noise_rejection": True} if w7_flag else None,
                )
                if rid in done_map and "shaper_eval" in done_map[rid]:
                    rec = done_map[rid]
                    recs.append(rec)
                    continue

                mem_before = assert_ram_headroom(
                    min_mem_avail_gb, context=f"noise_ablation {regime}/{arm_lbl}/s{sd}"
                )
                raw_rec = s6.run_super_champion_trial(
                    champion_id=cid,
                    regime=regime,
                    splits=splits,
                    bw_profile=bw_profile,
                    device_str=device_str,
                    hidden_dim=int(hidden_dim),
                    epochs=ep,
                    seed=int(sd),
                    n_trials_dsr=len(WAVE7A_ABLATION_ARMS) * len(seeds),
                    jsonl_path=None,
                    npz_dir=npz_dir,
                    tabm_k=int(tabm_k),
                    record_id_prefix="w7n",
                    enable_wave7_noise_rejection=w7_flag,
                    gross_floor=float(gross_floor),
                )
                assert raw_rec["allow_tf32"] is False and raw_rec["autocast_enabled"] is False
                assert raw_rec["strictly_pre_2024"] is True
                rec = _augment_record_with_gross_audit(raw_rec, gross_floor=gross_floor)
                sh_eval = evaluate_shaper_on_npz(
                    Path(str(rec["npz_path"])), market=market, gross_floor=gross_floor
                )
                assert sh_eval["shaper_nan_count"] == 0, "NaN in ExtremeNoiseAbstentionShaper!"
                assert sh_eval["shaper_gross_floor_065_passed"] is True, "Cash-hiding violation!"
                rec["stage"] = "wave7a_noise_ablation_gpu_fp32"
                rec["arm_label"] = arm_lbl
                rec["shaper_eval"] = sh_eval
                rec["mem_available_gib_before"] = mem_before
                rec["mem_available_gib_after"] = round(read_mem_available_gib(), 2)
                rec["generated_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
                s6.append_record_gz(out_gz, rec)
                done_map[str(rec["record_id"])] = rec
                recs.append(rec)
                print(
                    f"[W7N][{regime}][{arm_lbl}][s{sd}] "
                    f"IC={rec['oos_rank_ic']:+.5f} SR1/2={rec['oos_net_sharpe_1x']:+.2f}/"
                    f"{rec['oos_net_sharpe_2x']:+.2f} shSR1/2={sh_eval['shaper_sr1x']:+.2f}/"
                    f"{sh_eval['shaper_sr2x']:+.2f} shDD2x={sh_eval['shaper_max_dd_2x']:.4f} "
                    f"trapAcc={sh_eval['shaper_trap_noise_rejection_acc']:.3f} "
                    f"shGross={sh_eval['shaper_mean_gross']:.3f} wall={rec['wall_s']:.1f}s",
                    flush=True,
                )
            arm_recs[(regime, arm_lbl)] = recs

        if synthetic_splits_map is None:
            del splits
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    paired: list[dict[str, Any]] = []
    for regime in regimes:
        for pair_lbl, cand_lbl, base_lbl in WAVE7A_PAIRS:
            cr = arm_recs.get((regime, cand_lbl), [])
            br = arm_recs.get((regime, base_lbl), [])
            if not cr or not br:
                continue

            def _m(rs: Sequence[Mapping[str, Any]], k: str) -> float:
                return float(np.mean([float(r[k]) for r in rs]))

            def _ms(rs: Sequence[Mapping[str, Any]], k: str) -> float:
                return float(np.mean([float(r["shaper_eval"][k]) for r in rs]))

            b_ic, c_ic = _m(br, "oos_rank_ic"), _m(cr, "oos_rank_ic")
            b_sr1, c_sr1 = _m(br, "oos_net_sharpe_1x"), _m(cr, "oos_net_sharpe_1x")
            b_sr2, c_sr2 = _m(br, "oos_net_sharpe_2x"), _m(cr, "oos_net_sharpe_2x")
            b_dd2, c_dd2 = _m(br, "oos_max_dd_2x"), _m(cr, "oos_max_dd_2x")
            c_sh_sr1, c_sh_sr2 = _ms(cr, "shaper_sr1x"), _ms(cr, "shaper_sr2x")
            c_sh_dd2 = _ms(cr, "shaper_max_dd_2x")
            c_sh_gr = _ms(cr, "shaper_mean_gross")
            c_trap = _ms(cr, "shaper_trap_noise_rejection_acc")
            paired.append(
                dict(
                    regime=regime,
                    pair=pair_lbl,
                    baseline=base_lbl,
                    candidate=cand_lbl,
                    n_seeds=min(len(cr), len(br)),
                    base_oos_ic=round(b_ic, 5),
                    cand_oos_ic=round(c_ic, 5),
                    delta_oos_ic=round(c_ic - b_ic, 5),
                    oos_ic_pct_change=_safe_pct_delta(c_ic, b_ic),
                    base_sr1x=round(b_sr1, 3),
                    cand_sr1x=round(c_sr1, 3),
                    cand_shaper_sr1x=round(c_sh_sr1, 3),
                    base_sr2x=round(b_sr2, 3),
                    cand_sr2x=round(c_sr2, 3),
                    cand_shaper_sr2x=round(c_sh_sr2, 3),
                    delta_shaper_sr2x_vs_base=round(c_sh_sr2 - b_sr2, 3),
                    base_dd2x=round(b_dd2, 5),
                    cand_dd2x=round(c_dd2, 5),
                    cand_shaper_dd2x=round(c_sh_dd2, 5),
                    shaper_dd2x_reduction_pct=_safe_pct_delta(
                        c_sh_dd2, b_dd2, lower_is_better=True
                    ),
                    shaper_mean_gross=round(c_sh_gr, 4),
                    shaper_trap_noise_rejection_acc=round(c_trap, 4),
                    gross_floor_065_passed=bool(c_sh_gr >= gross_floor - 1e-4),
                    total_nan_count=int(
                        sum(int(r["oos_nan_count"]) for r in cr)
                        + sum(int(r["oos_nan_count"]) for r in br)
                    ),
                )
            )

    summary = dict(
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        stage="wave7a_noise_ablation_summary",
        precision=bw_profile.precision,
        out_gz=str(out_gz),
        n_pairs_evaluated=len(paired),
        paired_comparisons=paired,
    )
    sum_path = out_gz.with_name(f"{out_gz.stem.replace('.jsonl', '')}_noise_summary.json")
    s6._write_json_atomic(sum_path, summary)
    print(json.dumps(s6._json_clean(summary), indent=2, sort_keys=True), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Phase 2B: Real Multi-Year / Full-History (2000-2022 -> 2023) D3+NoisePurity
# ---------------------------------------------------------------------------


def build_full_history_splits_from_panel(
    *,
    market: str,
    panel_pt: Path,
    full_d3_mkt_dir: Path,
    include_noise_purity: bool,
    n_train_sessions: int = 360,
    n_val_sessions: int = 80,
    n_cal_sessions: int = 80,
    n_eval_sessions: int = 240,
) -> dict[str, Any]:
    """Assemble strictly pre-2024 multi-year -> 2023 OOS splits joined with verified Wave-7B NP."""
    man_p = full_d3_mkt_dir / "manifest.json"
    idx_p = full_d3_mkt_dir / f"universe_index_{market}.npz"
    np_npy_p = full_d3_mkt_dir / "noise_purity_features.npy"
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    if int(manifest["max_epoch_day"]) >= s6.PRE_2024_DAY_LIMIT:
        raise RuntimeError(f"SEAL VIOLATION in {man_p}: max_epoch_day={manifest['max_epoch_day']}")
    if str(manifest["market"]).upper() != market.upper():
        raise ValueError(f"FM-8 mismatch in {man_p}: {manifest['market']} != {market}")

    try:
        pt = torch.load(panel_pt, map_location="cpu", weights_only=True, mmap=True)
    except (TypeError, RuntimeError):
        pt = torch.load(panel_pt, map_location="cpu", weights_only=True)
    p_epochs = np.asarray(pt["session_epochs"], dtype=np.int32)
    p_tickers = [str(t) for t in pt["tickers"]]
    t_total = int(len(p_epochs))
    if int(np.max(p_epochs)) >= s6.PRE_2024_DAY_LIMIT:
        raise RuntimeError(f"SEAL VIOLATION in {panel_pt}: max_day={int(np.max(p_epochs))}")

    n_need = int(n_train_sessions + n_val_sessions + n_cal_sessions + n_eval_sessions)
    start_i = max(0, t_total - n_need)
    sel_idx = list(range(start_i, t_total))

    # Align mmap Wave-7B 16-feature Noise-Purity slab by exact (epoch_day, ticker)
    np_mmap: np.ndarray | None = None
    day_to_d3_row: dict[int, int] = {}
    ticker_to_d3_col: np.ndarray | None = None
    np_dim = 0
    if include_noise_purity:
        with np.load(str(idx_p), allow_pickle=False) as iz:
            d3_epochs = np.asarray(iz["session_epochs"], dtype=np.int32)
            d3_tickers = [str(t) for t in iz["tickers"]]
        day_to_d3_row = {int(d): i for i, d in enumerate(d3_epochs.tolist())}
        t_map = {t: j for j, t in enumerate(d3_tickers)}
        ticker_to_d3_col = np.array([t_map.get(t, -1) for t in p_tickers], dtype=np.int64)
        np_mmap = np.load(str(np_npy_p), mmap_mode="r")
        np_dim = int(np_mmap.shape[-1])

    active_m = np.asarray(pt["active_mask"], dtype=bool)
    base_px = pt["base_prices"]
    fund_c = pt["fund_compact"]
    news_c = pt["news_compact"]
    chart_c = pt["charts_compact"]
    mod_m = pt["mod_mask"]
    d2_a = pt["d2_asset_31"]
    d2_r = pt["d2_regime_18"]
    v2_33 = pt["v2_full_33"]
    tgt_y = pt["target_y"]
    r_vol = pt["realized_vol"]
    adv_u = pt["adv_usd"]
    exp_a = pt["exposures"]
    rmt_a = pt["rmt_loadings"]

    sessions: list[dict[str, torch.Tensor]] = []
    for ti in sel_idx:
        day_val = int(p_epochs[ti])
        y_row = np.asarray(tgt_y[ti], dtype=np.float32)
        # D01 fix: universe membership MUST depend ONLY on observable activity at close t,
        # NEVER on future label finiteness `np.isfinite(y_row)`!
        act = np.asarray(active_m[ti], dtype=bool)
        idx_a = np.nonzero(act)[0]
        if len(idx_a) < 16:
            continue
        y_fin = np.isfinite(y_row[idx_a])
        if int(y_fin.sum()) < 8:
            continue
        px = np.nan_to_num(np.asarray(base_px[ti, idx_a], dtype=np.float32), nan=0.0)
        fd = np.nan_to_num(np.asarray(fund_c[ti, idx_a], dtype=np.float32), nan=0.0)
        nw = np.nan_to_num(np.asarray(news_c[ti, idx_a], dtype=np.float32), nan=0.0)
        ch = np.nan_to_num(np.asarray(chart_c[ti, idx_a], dtype=np.float32), nan=0.0)
        mc_1d = np.nan_to_num(np.asarray(d2_r[ti], dtype=np.float32), nan=0.0)
        mc = np.repeat(mc_1d[None, :], len(idx_a), axis=0)
        d2_s = np.nan_to_num(np.asarray(d2_a[ti, idx_a], dtype=np.float32), nan=0.0)
        v2_s = np.nan_to_num(np.asarray(v2_33[ti, idx_a], dtype=np.float32), nan=0.0)
        # physics_v4 combines D2 (31) + D3 (33) [+ verified Wave-7B Noise-Purity 16]
        if include_noise_purity and np_mmap is not None and ticker_to_d3_col is not None:
            d3_r = day_to_d3_row.get(day_val, -1)
            np_blk = np.zeros((len(idx_a), np_dim), dtype=np.float32)
            if d3_r >= 0:
                cols = ticker_to_d3_col[idx_a]
                ok_c = cols >= 0
                if np.any(ok_c):
                    np_blk[ok_c] = np.nan_to_num(
                        np.asarray(np_mmap[d3_r, cols[ok_c]], dtype=np.float32),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
            phys = np.concatenate((d2_s, v2_s, np_blk), axis=-1)
        else:
            phys = np.concatenate((d2_s, v2_s), axis=-1)

        mm = np.asarray(mod_m[ti, idx_a], dtype=bool)
        age = np.ones((len(idx_a), 5), dtype=np.float32)
        vol_s = np.clip(
            np.nan_to_num(np.asarray(r_vol[ti, idx_a], dtype=np.float32), nan=0.02), 1e-4, 0.5
        )
        adv_s = np.clip(
            np.nan_to_num(np.asarray(adv_u[ti, idx_a], dtype=np.float32), nan=1e7), 1e4, 1e12
        )
        exp_s = np.nan_to_num(np.asarray(exp_a[ti, idx_a], dtype=np.float32), nan=0.0)
        rmt_s = np.nan_to_num(np.asarray(rmt_a[ti, idx_a], dtype=np.float32), nan=0.0)
        ctx = np.concatenate(
            (mc_1d[:4][None, :].repeat(len(idx_a), axis=0), exp_s), axis=-1
        ).astype(np.float32)
        y1 = np.where(y_fin, y_row[idx_a], 0.0).astype(np.float32)
        # D02 fix: only horizon 0 (1-day forward return) is truly observed; NEVER supervise
        # fabricated sqrt(h) horizons 1..5 (explicit zero-masked in `horizon_mask`).
        y6 = np.zeros((len(idx_a), 6), dtype=np.float32)
        y6[:, 0] = y1
        h_mask = np.zeros((len(idx_a), 6), dtype=np.float32)
        h_mask[:, 0] = y_fin.astype(np.float32)
        sessions.append(
            {
                "day_int": torch.tensor(day_val, dtype=torch.int64),
                "asset_ids": torch.from_numpy(idx_a.astype(np.int64)),
                "prices": torch.from_numpy(px),
                "fundamentals": torch.from_numpy(fd),
                "macro": torch.from_numpy(mc),
                "news": torch.from_numpy(nw),
                "charts": torch.from_numpy(ch),
                "physics_v4": torch.from_numpy(phys),
                "high_snr_context": torch.from_numpy(ctx),
                "exposures": torch.from_numpy(exp_s),
                "rmt_loadings": torch.from_numpy(rmt_s),
                "modality_mask": torch.from_numpy(mm),
                "modality_age": torch.from_numpy(age),
                "realized_vol": torch.from_numpy(vol_s),
                "adv_usd": torch.from_numpy(adv_s),
                "target_returns": torch.from_numpy(y6),
                "horizon_mask": torch.from_numpy(h_mask),
                "target_valid_mask": torch.from_numpy(y_fin),
            }
        )

    del pt
    gc.collect()
    n_s = len(sessions)
    i_ev = max(1, n_s - int(n_eval_sessions))
    i_ca = max(1, i_ev - int(n_cal_sessions))
    i_va = max(1, i_ca - int(n_val_sessions))
    s0 = sessions[0]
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
    regime_tag = "CN_2013" if market.upper() == "CN" else "US_2013"
    sp = dict(
        regime=regime_tag,
        market=market.upper(),
        enrichment_mode="D3_NP16" if include_noise_purity else "D3",
        dataset_sha256=str(manifest["dataset_sha256"]),
        noise_purity_schema_version=str(manifest.get("noise_purity_schema_version", "")),
        tickers=p_tickers,
        dims=dims,
        train=sessions[:i_va],
        val=sessions[i_va:i_ca],
        cal=sessions[i_ca:i_ev],
        eval=sessions[i_ev:],
    )
    s6._assert_pre2024_and_fm8(sp, market.upper())
    return sp


def run_full_history_noise_purity_suite(
    *,
    markets: Sequence[str],
    multiyear_panel_dir: Path,
    full_d3_dir: Path,
    bw_profile: BlackwellProfile,
    device_str: str,
    hidden_dim: int,
    epochs: int,
    tabm_k: int,
    seed: int,
    n_train_sessions: int,
    out_gz: Path,
    npz_dir: Path,
    master_v8_dir: Path | None = None,
    min_mem_avail_gb: float = 24.0,
    gross_floor: float = MIN_GROSS_EXPOSURE_FLOOR,
) -> dict[str, Any]:
    """Run real multi-year -> 2023 OOS GPU validation of D3 vs +NP16 vs +Wave7A [+MasterV8]."""
    done_map = s6.load_done_gz(out_gz)
    rows: list[dict[str, Any]] = []
    # (arm_label, champion_id, include_noise_purity, use_w7a, use_master_v8)
    arms_list: list[tuple[str, str, bool, bool, bool]] = [
        ("D3_base_F4", "F4_super_champ", False, False, False),
        ("D3_NP16_F4", "F4_super_champ", True, False, False),
        ("D3_NP16_W7A_F4", "F4_super_champ", True, True, False),
        ("D3_base_F5", "F5_super_champ", False, False, False),
        ("D3_NP16_W7A_F5", "F5_apex_noise_disentangled", True, True, False),
    ]
    if master_v8_dir is not None and str(master_v8_dir).strip():
        arms_list.extend(
            [
                ("D3_NP16_MV8_W7A_F4", "F4_super_champ", True, True, True),
                ("D3_NP16_MV8_F5", "F5_super_champ", True, False, True),
                ("D3_NP16_MV8_W7A_F5", "F5_apex_noise_disentangled", True, True, True),
            ]
        )
    slab_modes: list[tuple[bool, bool]] = [(False, False), (True, False)]
    if master_v8_dir is not None and str(master_v8_dir).strip():
        slab_modes.append((True, True))
    for mkt in markets:
        regime_tag = "CN_2013" if mkt.upper() == "CN" else "US_2013"
        panel_pt = multiyear_panel_dir / f"multiyear_panel_{mkt.upper()}_a0_s2100.pt"
        d3_mkt_dir = full_d3_dir / mkt.upper()
        for inc_np, inc_v8 in slab_modes:
            sub_arms = [a for a in arms_list if a[2] is inc_np and a[4] is inc_v8]
            if not sub_arms:
                continue
            assert_ram_headroom(
                min_mem_avail_gb, context=f"full_history load {mkt} np={inc_np} v8={inc_v8}"
            )
            splits = build_full_history_splits_from_panel(
                market=mkt.upper(),
                panel_pt=panel_pt,
                full_d3_mkt_dir=d3_mkt_dir,
                include_noise_purity=inc_np,
                n_train_sessions=int(n_train_sessions),
            )
            if inc_v8 and master_v8_dir is not None:
                splits = s6.attach_master_v8_to_splits(splits, master_v8_dir, market=mkt.upper())
                splits["enrichment_mode"] = f"{splits['enrichment_mode']}+MASTER_V8"
                splits["dataset_sha256"] = hashlib.sha256(
                    f"{splits['dataset_sha256']}|{splits['master_v8_sha256']}".encode()
                ).hexdigest()
            for arm_lbl, cid, _np, w7_flag, _v8 in sub_arms:
                rid = _trial_record_id(
                    prefix="w7fh",
                    champion_id=cid,
                    regime=regime_tag,
                    market=mkt.upper(),
                    precision=bw_profile.precision,
                    hidden_dim=int(hidden_dim),
                    epochs=int(epochs),
                    seed=int(seed),
                    enrichment=str(splits["enrichment_mode"]),
                    tabm_k=int(tabm_k),
                    extra_tag={"fh_arm": arm_lbl, "w7": w7_flag, "ntr": int(n_train_sessions)},
                )
                if rid in done_map and "shaper_eval" in done_map[rid]:
                    rows.append(done_map[rid])
                    continue
                mem_before = assert_ram_headroom(
                    min_mem_avail_gb, context=f"full_history {mkt}/{arm_lbl}"
                )
                raw_rec = s6.run_super_champion_trial(
                    champion_id=cid,
                    regime=regime_tag,
                    splits=splits,
                    bw_profile=bw_profile,
                    device_str=device_str,
                    hidden_dim=int(hidden_dim),
                    epochs=int(epochs),
                    seed=int(seed),
                    n_trials_dsr=len(arms_list),
                    jsonl_path=None,
                    npz_dir=npz_dir,
                    tabm_k=int(tabm_k),
                    record_id_prefix="w7fh",
                    enable_wave7_noise_rejection=w7_flag,
                    gross_floor=float(gross_floor),
                )
                rec = _augment_record_with_gross_audit(raw_rec, gross_floor=gross_floor)
                sh_eval = evaluate_shaper_on_npz(
                    Path(str(rec["npz_path"])), market=mkt.upper(), gross_floor=gross_floor
                )
                rec["record_id"] = rid
                rec["stage"] = "wave7_full_history_2023_oos_gpu_fp32"
                rec["arm_label"] = arm_lbl
                rec["dataset_sha256"] = splits["dataset_sha256"]
                rec["noise_purity_enabled"] = bool(inc_np)
                rec["n_train_sessions"] = len(splits["train"])
                rec["n_eval_sessions"] = len(splits["eval"])
                rec["eval_day_range"] = [
                    int(splits["eval"][0]["day_int"].item()),
                    int(splits["eval"][-1]["day_int"].item()),
                ]
                rec["shaper_eval"] = sh_eval
                rec["mem_available_gib_before"] = mem_before
                rec["mem_available_gib_after"] = round(read_mem_available_gib(), 2)
                s6.append_record_gz(out_gz, rec)
                done_map[rid] = rec
                rows.append(rec)
                print(
                    f"[W7FH][{mkt}][{arm_lbl}] IC={rec['oos_rank_ic']:+.5f} "
                    f"SR1/2={rec['oos_net_sharpe_1x']:+.2f}/{rec['oos_net_sharpe_2x']:+.2f} "
                    f"shSR1/2={sh_eval['shaper_sr1x']:+.2f}/{sh_eval['shaper_sr2x']:+.2f} "
                    f"shDD2x={sh_eval['shaper_max_dd_2x']:.4f} "
                    f"shGross={sh_eval['shaper_mean_gross']:.3f} wall={rec['wall_s']:.1f}s",
                    flush=True,
                )
            del splits
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = dict(
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        stage="wave7_full_history_summary",
        n_runs=len(rows),
        out_gz=str(out_gz),
        results=[
            dict(
                market=r["market"],
                arm=r["arm_label"],
                dataset_sha256=r.get("dataset_sha256"),
                oos_rank_ic=r["oos_rank_ic"],
                oos_sr1x=r["oos_net_sharpe_1x"],
                oos_sr2x=r["oos_net_sharpe_2x"],
                oos_dd2x=r["oos_max_dd_2x"],
                shaper_sr1x=r["shaper_eval"]["shaper_sr1x"],
                shaper_sr2x=r["shaper_eval"]["shaper_sr2x"],
                shaper_dd2x=r["shaper_eval"]["shaper_max_dd_2x"],
                shaper_gross=r["shaper_eval"]["shaper_mean_gross"],
                shaper_trap_acc=r["shaper_eval"]["shaper_trap_noise_rejection_acc"],
                nan_count=r["oos_nan_count"],
            )
            for r in rows
        ],
    )
    sum_p = out_gz.with_name(f"{out_gz.stem.replace('.jsonl', '')}_full_history_summary.json")
    s6._write_json_atomic(sum_p, summary)
    print(json.dumps(s6._json_clean(summary), indent=2, sort_keys=True), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Phase 2C: Strict-FP32 N=6000 Step Latency, Peak VRAM & Zero-Sync Audit (#583)
# ---------------------------------------------------------------------------


def run_perf_n6000_audit(
    *,
    device_str: str,
    bw_profile: BlackwellProfile,
    n_assets: int = 6000,
    hidden_dim: int = 128,
    tabm_k: int = 8,
    out_gz: Path,
    min_mem_avail_gb: float = 24.0,
) -> dict[str, Any]:
    """Benchmark strict-FP32 forward+backward latency, peak VRAM & 0-sync at N=6,000 (#583)."""
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
        ZeroSyncAndCuSolverDispatchGuard,
    )
    from mars_titan.models.mmarrs.granular_heads import infer_horizon_mask
    from mars_titan.ops.blackwell_fp32_profile import (
        apply_blackwell_fp32_profile,
        blackwell_precision_context,
    )

    use_cuda = device_str.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device_str if use_cuda else "cpu")
    is_cuda = dev.type == "cuda"
    apply_blackwell_fp32_profile(bw_profile, apply_env=True, device=dev)

    sp = s6.build_synthetic_regime_splits(
        "US_2013", n_train=2, n_val=1, n_cal=1, n_eval=1, n_assets=int(n_assets), seed=42
    )
    b_dev = s6._session_to_dev(sp["train"][0], dev)
    b_dev["horizon_mask"] = infer_horizon_mask(b_dev["target_returns"], 6)

    cids = (
        "F2_super_champ",
        "F2_holonic_multiscale",
        "F4_super_champ",
        "F4_arsenal32",
        "F5_super_champ",
        "F5_apex_holonic",
        "F5_apex_arsenal32",
        "F5_apex_noise_disentangled",
    )
    rows: list[dict[str, Any]] = []
    for cid in cids:
        assert_ram_headroom(min_mem_avail_gb, context=f"perf_n{n_assets}/{cid}")
        spec = s6.resolve_champion_spec(cid, "US_2013", "US")
        model, _ = s6.build_super_champion_model(
            spec,
            market="US",
            dims=sp["dims"],
            hidden_dim=int(hidden_dim),
            seed=42,
            is_cuda=is_cuda,
            tabm_k=int(tabm_k),
            enable_wave7_noise_rejection=spec.use_extreme_noise_filter,
        )
        model = model.to(dev).train()
        # Warmup 1 step
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
        with blackwell_precision_context(bw_profile, device=dev):
            out_w = s6._forward_model(model, b_dev, None)
            loss_w = out_w["alpha"].float().square().mean()
            if isinstance(out_w.get("extreme_noise_aux_loss"), torch.Tensor):
                loss_w = loss_w + 0.05 * out_w["extreme_noise_aux_loss"].float()
            loss_w.backward()
        model.zero_grad(set_to_none=True)
        if is_cuda:
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)

        t0 = time.perf_counter()
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
            with blackwell_precision_context(bw_profile, device=dev):
                out_m = s6._forward_model(model, b_dev, None)
                loss_m = out_m["alpha"].float().square().mean()
                if isinstance(out_m.get("extreme_noise_aux_loss"), torch.Tensor):
                    loss_m = loss_m + 0.05 * out_m["extreme_noise_aux_loss"].float()
                loss_m.backward()
        if is_cuda:
            torch.cuda.synchronize(dev)
        step_ms = (time.perf_counter() - t0) * 1000.0
        peak_mb = float(torch.cuda.max_memory_allocated(dev) / 1e6) if is_cuda else 0.0
        nan_c = int((~torch.isfinite(out_m["alpha"])).sum().item())
        guard_hits = list(getattr(guard, "hits", getattr(guard, "violations", ())))
        rec = dict(
            record_id=f"w7perf_N{int(n_assets)}_{cid}_{bw_profile.precision}_D{int(hidden_dim)}",
            stage="wave7_perf_n6000_gpu_fp32",
            champion_id=cid,
            device=str(dev),
            precision=bw_profile.precision,
            n_assets=int(n_assets),
            hidden_dim=int(hidden_dim),
            tabm_k=int(tabm_k),
            step_fwbw_ms=round(step_ms, 2),
            peak_vram_mb=round(peak_mb, 1),
            host_or_cusolver_sync_hits=int(len(guard_hits)),
            nan_count=nan_c,
            n_params=int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        )
        s6.append_record_gz(out_gz, rec)
        rows.append(rec)
        print(
            f"[W7PERF][N={n_assets}][{cid}] fwbw={step_ms:.1f}ms peakVRAM={peak_mb:.1f}MB "
            f"syncs={len(guard_hits)} nan={nan_c}",
            flush=True,
        )
        del model, out_w, out_m, loss_w, loss_m
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

    summary = dict(
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        stage="wave7_perf_n6000_summary",
        n_assets=int(n_assets),
        precision=bw_profile.precision,
        out_gz=str(out_gz),
        rows=rows,
    )
    sum_p = out_gz.with_name(f"{out_gz.stem.replace('.jsonl', '')}_perf_n{int(n_assets)}.json")
    s6._write_json_atomic(sum_p, summary)
    return summary


# ---------------------------------------------------------------------------
# Phase 2D: Live Full-Dataset Adaptive-Convergence Training Wave (#605)
# ---------------------------------------------------------------------------

FULL_DATASET_WAVE7_CHAMPIONS: tuple[str, ...] = (
    "F5_apex_ultimate_sota",
    "F1_super_champ",
    "F1_interloop",
    "F2_super_champ",
    "F2_holonic_multiscale",
    "F2_interloop",
    "F3_super_champ",
    "F3_interloop",
    "F4_super_champ",
    "F4_arsenal32",
    "F4_interloop",
    "F5_super_champ",
    "F5_apex_holonic",
    "F5_apex_arsenal32",
    "F5_apex_noise_disentangled",
    "F5_apex_interloop",
    "3MEM_M8_super_crown",
)

INTERLOOP_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("F1_interloop_vs_base", "F1_interloop", "F1_super_champ"),
    ("F2_interloop_vs_base", "F2_interloop", "F2_super_champ"),
    ("F3_interloop_vs_base", "F3_interloop", "F3_super_champ"),
    ("F4_interloop_vs_base", "F4_interloop", "F4_super_champ"),
    ("F5_interloop_vs_apex", "F5_apex_interloop", "F5_super_champ"),
)


def run_wave7f_interloop_ablation_suite(
    *,
    regimes: Sequence[str],
    seeds: Sequence[int],
    bw_profile: BlackwellProfile,
    device_str: str,
    hidden_dim: int,
    epochs_override: int,
    tabm_k: int,
    max_assets: int,
    out_gz: Path,
    npz_dir: Path,
    min_mem_avail_gb: float = 24.0,
    gross_floor: float = MIN_GROSS_EXPOSURE_FLOOR,
) -> dict[str, Any]:
    """Run paired strict-FP32 GPU ablation of Wave-7F `F1..F5` vs `F1..F5_interloop` (#609)."""
    done_map = s6.load_done_gz(out_gz)
    champs = (
        "F1_super_champ",
        "F1_interloop",
        "F2_super_champ",
        "F2_interloop",
        "F3_super_champ",
        "F3_interloop",
        "F4_super_champ",
        "F4_interloop",
        "F5_super_champ",
        "F5_apex_interloop",
    )
    recs_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for regime in regimes:
        assert_ram_headroom(min_mem_avail_gb, context=f"interloop load {regime}")
        splits = s6.load_regime_splits_ro(regime, max_assets=int(max_assets))
        market = str(splits["market"])
        enrich = str(splits.get("enrichment_mode", "D2"))
        ep = int(epochs_override) if int(epochs_override) > 0 else 3
        for cid in champs:
            rlist: list[dict[str, Any]] = []
            for sd in seeds:
                is_il = "interloop" in cid
                rid = _trial_record_id(
                    prefix="w7f",
                    champion_id=cid,
                    regime=regime,
                    market=market,
                    precision=bw_profile.precision,
                    hidden_dim=int(hidden_dim),
                    epochs=ep,
                    seed=int(sd),
                    enrichment=enrich,
                    tabm_k=int(tabm_k),
                    extra_tag={"enable_interloop": True} if is_il else None,
                )
                if rid in done_map and "oos_mean_gross_exposure" in done_map[rid]:
                    rlist.append(done_map[rid])
                    continue
                mem_b = assert_ram_headroom(min_mem_avail_gb, context=f"interloop {regime}/{cid}")
                raw = s6.run_super_champion_trial(
                    champion_id=cid,
                    regime=regime,
                    splits=splits,
                    bw_profile=bw_profile,
                    device_str=device_str,
                    hidden_dim=int(hidden_dim),
                    epochs=ep,
                    seed=int(sd),
                    n_trials_dsr=len(champs) * len(seeds),
                    jsonl_path=None,
                    npz_dir=npz_dir,
                    tabm_k=int(tabm_k),
                    record_id_prefix="w7f",
                    enable_interloop=is_il,
                    gross_floor=float(gross_floor),
                )
                assert raw["allow_tf32"] is False and raw["autocast_enabled"] is False
                rec = _augment_record_with_gross_audit(raw, gross_floor=gross_floor)
                rec["stage"] = "wave7f_interloop_gpu_fp32"
                rec["mem_available_gib_before"] = mem_b
                rec["mem_available_gib_after"] = round(read_mem_available_gib(), 2)
                s6.append_record_gz(out_gz, rec)
                done_map[str(rec["record_id"])] = rec
                rlist.append(rec)
                print(
                    f"[W7F][{regime}][{cid}][s{sd}] IC={rec['oos_rank_ic']:+.5f} "
                    f"SR1/2={rec['oos_net_sharpe_1x']:+.2f}/{rec['oos_net_sharpe_2x']:+.2f} "
                    f"DD1/2={rec['oos_max_dd_1x']:.4f}/{rec['oos_max_dd_2x']:.4f} "
                    f"depth={rec.get('oos_interloop_mean_depth')} "
                    f"lcka={rec.get('oos_interloop_lcka')} "
                    f"ms={rec['ms_per_session']} vram={rec['peak_vram_mb']}MB",
                    flush=True,
                )
            recs_by_key[(regime, cid)] = rlist
        del splits
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    paired: list[dict[str, Any]] = []
    for regime in regimes:
        for plbl, cand_id, base_id in INTERLOOP_PAIRS:
            cr, br = recs_by_key.get((regime, cand_id), []), recs_by_key.get((regime, base_id), [])
            if not cr or not br:
                continue

            def _avg(rs: Sequence[Mapping[str, Any]], k: str) -> float:
                return float(np.mean([float(r[k]) for r in rs]))

            b_ic, c_ic = _avg(br, "oos_rank_ic"), _avg(cr, "oos_rank_ic")
            b_sr1, c_sr1 = _avg(br, "oos_net_sharpe_1x"), _avg(cr, "oos_net_sharpe_1x")
            b_sr2, c_sr2 = _avg(br, "oos_net_sharpe_2x"), _avg(cr, "oos_net_sharpe_2x")
            b_dd2, c_dd2 = _avg(br, "oos_max_dd_2x"), _avg(cr, "oos_max_dd_2x")
            paired.append(
                dict(
                    regime=regime,
                    pair=plbl,
                    baseline=base_id,
                    candidate=cand_id,
                    base_oos_ic=round(b_ic, 5),
                    cand_oos_ic=round(c_ic, 5),
                    delta_oos_ic=round(c_ic - b_ic, 5),
                    oos_ic_pct_change=_safe_pct_delta(c_ic, b_ic),
                    base_sr1x=round(b_sr1, 3),
                    cand_sr1x=round(c_sr1, 3),
                    delta_sr1x=round(c_sr1 - b_sr1, 3),
                    base_sr2x=round(b_sr2, 3),
                    cand_sr2x=round(c_sr2, 3),
                    delta_sr2x=round(c_sr2 - b_sr2, 3),
                    dd2x_reduction_pct=_safe_pct_delta(c_dd2, b_dd2, lower_is_better=True),
                    cand_mean_depth=cr[0].get("oos_interloop_mean_depth"),
                    cand_lcka=cr[0].get("oos_interloop_lcka"),
                    cand_ms_per_session=round(_avg(cr, "ms_per_session"), 2),
                    cand_peak_vram_mb=round(_avg(cr, "peak_vram_mb"), 1),
                    total_nan_count=int(
                        sum(int(r["oos_nan_count"]) for r in cr)
                        + sum(int(r["oos_nan_count"]) for r in br)
                    ),
                )
            )
    summary = dict(
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        stage="wave7f_interloop_summary",
        out_gz=str(out_gz),
        paired_comparisons=paired,
    )
    sum_p = out_gz.with_name(f"{out_gz.stem.replace('.jsonl', '')}_interloop_summary.json")
    s6._write_json_atomic(sum_p, summary)
    print(json.dumps(s6._json_clean(summary), indent=2, sort_keys=True), flush=True)
    return summary


def run_live_full_dataset_wave(
    *,
    markets: Sequence[str],
    champions: Sequence[str],
    multiyear_panel_dir: Path,
    full_d3_dir: Path,
    bw_profile: BlackwellProfile,
    device_str: str,
    hidden_dim: int,
    tabm_k: int,
    seeds: Sequence[int],
    n_train_sessions: int,
    max_epochs_safety: int,
    enable_jepa_pretrain: bool,
    enable_negative_aware: bool,
    enable_wave7_noise_rejection: bool,
    out_gz: Path,
    npz_dir: Path,
    artifact_dir: Path,
    external_multimodal_dir: Path | None = None,
    master_v8_dir: Path | None = None,
    min_mem_avail_gb: float = 24.0,
    gross_floor: float = MIN_GROSS_EXPOSURE_FLOOR,
) -> dict[str, Any]:
    """Run live strict-FP32 full-dataset adaptive-convergence wave on verified D3+NP+W7J+MV8."""
    done_map = s6.load_done_gz(out_gz)
    completed: list[dict[str, Any]] = []
    for mkt in markets:
        mkt_u = mkt.upper()
        regime_tag = "CN_2013" if mkt_u == "CN" else "US_2013"
        panel_pt = multiyear_panel_dir / f"multiyear_panel_{mkt_u}_a0_s2100.pt"
        d3_mkt_dir = full_d3_dir / mkt_u
        mem_load = assert_ram_headroom(min_mem_avail_gb, context=f"live_full_dataset load {mkt_u}")
        splits = build_full_history_splits_from_panel(
            market=mkt_u,
            panel_pt=panel_pt,
            full_d3_mkt_dir=d3_mkt_dir,
            include_noise_purity=True,
            n_train_sessions=int(n_train_sessions),
        )
        sha_parts = [str(splits["dataset_sha256"])]
        if external_multimodal_dir is not None and str(external_multimodal_dir).strip():
            splits = s6.attach_external_multimodal_to_splits(
                splits, external_multimodal_dir, market=mkt_u
            )
            sha_parts.append(str(splits["external_multimodal_sha256"]))
            splits["enrichment_mode"] = f"{splits['enrichment_mode']}+EXT40"
        if master_v8_dir is not None and str(master_v8_dir).strip():
            splits = s6.attach_master_v8_to_splits(splits, master_v8_dir, market=mkt_u)
            sha_parts.append(str(splits["master_v8_sha256"]))
            splits["enrichment_mode"] = f"{splits['enrichment_mode']}+MASTER_V8"
        if len(sha_parts) > 1:
            splits["dataset_sha256"] = hashlib.sha256("|".join(sha_parts).encode()).hexdigest()
        print(
            f"[LIVE-FULL-DATA][{mkt_u}] dataset_sha256={splits['dataset_sha256']} "
            f"ext_sha256={splits.get('external_multimodal_sha256', 'none')} "
            f"master_v8_sha256={splits.get('master_v8_sha256', 'none')} "
            f"schema={splits['noise_purity_schema_version']} "
            f"train={len(splits['train'])} val={len(splits['val'])} "
            f"cal={len(splits['cal'])} eval={len(splits['eval'])} "
            f"phys_dim={splits['dims']['physics_dim']} ram_avail={mem_load:.1f}GiB",
            flush=True,
        )
        rhl = 756 if mkt_u == "CN" else 1260
        for cid in champions:
            for sd in seeds:
                rid = _trial_record_id(
                    prefix="w7live",
                    champion_id=cid,
                    regime=regime_tag,
                    market=mkt_u,
                    precision=bw_profile.precision,
                    hidden_dim=int(hidden_dim),
                    epochs=int(max_epochs_safety),
                    seed=int(sd),
                    enrichment=str(splits["enrichment_mode"]),
                    tabm_k=int(tabm_k),
                    extra_tag={
                        "stop_mode": "adaptive_learning",
                        "w7": bool(enable_wave7_noise_rejection),
                        "neg": bool(enable_negative_aware),
                        "jepa": bool(enable_jepa_pretrain),
                        "sha": str(splits["dataset_sha256"])[:12],
                    },
                )
                if rid in done_map:
                    completed.append(done_map[rid])
                    continue
                mem_b = assert_ram_headroom(
                    min_mem_avail_gb, context=f"live_full_dataset {mkt_u}/{cid}/s{sd}"
                )
                raw_rec = s6.run_super_champion_trial(
                    champion_id=cid,
                    regime=regime_tag,
                    splits=splits,
                    bw_profile=bw_profile,
                    device_str=device_str,
                    hidden_dim=int(hidden_dim),
                    epochs=int(max_epochs_safety),
                    seed=int(sd),
                    n_trials_dsr=len(champions) * len(seeds),
                    jsonl_path=None,
                    npz_dir=npz_dir / mkt_u,
                    tabm_k=int(tabm_k),
                    recency_half_life=rhl,
                    stop_mode="adaptive_learning",
                    min_epochs=4,
                    max_epochs=int(max_epochs_safety),
                    patience=4,
                    warmdown_epochs=3,
                    enable_jepa_pretrain=bool(enable_jepa_pretrain),
                    jepa_min_epochs=2,
                    jepa_max_epochs=6,
                    jepa_patience=2,
                    enable_negative_aware=bool(enable_negative_aware),
                    enable_wave7_noise_rejection=bool(enable_wave7_noise_rejection),
                    gross_floor=float(gross_floor),
                    node_id=f"dgx_gb10_{mkt_u.lower()}",
                    artifact_dir=artifact_dir / mkt_u,
                    record_id_prefix="w7live",
                )
                rec = _augment_record_with_gross_audit(raw_rec, gross_floor=gross_floor)
                rec["record_id"] = rid
                rec["stage"] = "dgx_live_full_dataset_wave7"
                rec["dataset_sha256"] = splits["dataset_sha256"]
                rec["mem_available_gib_before"] = mem_b
                rec["mem_available_gib_after"] = round(read_mem_available_gib(), 2)
                s6.append_record_gz(out_gz, rec)
                done_map[rid] = rec
                completed.append(rec)
                print(
                    f"[LIVE-FULL-DATA][DONE][{mkt_u}][{cid}][s{sd}] ep={rec['epochs_run']} "
                    f"stop={rec['stop_reason']} IC={rec['oos_rank_ic']:+.5f} "
                    f"SR1/2={rec['oos_net_sharpe_1x']:+.2f}/{rec['oos_net_sharpe_2x']:+.2f} "
                    f"gross={rec.get('oos_mean_gross_exposure', 0.0):.3f} "
                    f"vram={rec['peak_vram_mb']:.1f}MB ram={rec['mem_available_gib_after']:.1f}GiB",
                    flush=True,
                )
        del splits
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return dict(n_completed=len(completed), out_gz=str(out_gz))


# ---------------------------------------------------------------------------
# Comprehensive `--smoke-synthetic --device cpu` Self-Test
# ---------------------------------------------------------------------------


def run_smoke_synthetic(
    *,
    device_str: str = "cpu",
    precision: str = "fp32_strict",
) -> dict[str, Any]:
    """Fast end-to-end CPU self-test of all 7 frontier variations + resume + anti-cash-hiding."""
    t0 = time.perf_counter()
    bw_profile = build_blackwell_profile(
        "cpu" if device_str == "cpu" else "auto",
        precision=precision,  # type: ignore[arg-type]
    )
    with tempfile.TemporaryDirectory(prefix="wave7_variants_smoke_") as td:
        tmp = Path(td)
        out_gz = tmp / "wave7_smoke.jsonl.gz"
        npz_dir = tmp / "wave7_preds"
        syn_map = {
            "US_2013": s6.build_synthetic_regime_splits(
                "US_2013", n_train=6, n_val=4, n_cal=6, n_eval=10, n_assets=20, seed=42
            ),
            "CN_2013": s6.build_synthetic_regime_splits(
                "CN_2013", n_train=6, n_val=4, n_cal=6, n_eval=10, n_assets=20, seed=101
            ),
        }
        res1 = run_frontier_variants_suite(
            regimes=("US_2013", "CN_2013"),
            champions=VARIANT_BENCHMARK_CHAMPIONS,
            seeds=(42,),
            bw_profile=bw_profile,
            device_str=device_str,
            hidden_dim=32,
            epochs_override=1,
            tabm_k=4,
            max_assets=0,
            out_gz=out_gz,
            npz_dir=npz_dir,
            min_mem_avail_gb=0.0,
            gross_floor=MIN_GROSS_EXPOSURE_FLOOR,
            synthetic_splits_map=syn_map,
        )
        assert res1["n_pairs_evaluated"] == 8
        for row in res1["paired_comparisons"]:
            assert row["total_nan_count"] == 0, f"NaN in {row}"
            assert row["gross_floor_065_passed"] is True, f"Gross floor failed in {row}"
        done1 = s6.load_done_gz(out_gz)
        assert len(done1) == 14, f"Expected 14 records, got {len(done1)}"

        # Verify RFC-1952 resume idempotency (0 duplicate writes on re-run)
        size_before = out_gz.stat().st_size
        res2 = run_frontier_variants_suite(
            regimes=("US_2013", "CN_2013"),
            champions=VARIANT_BENCHMARK_CHAMPIONS,
            seeds=(42,),
            bw_profile=bw_profile,
            device_str=device_str,
            hidden_dim=32,
            epochs_override=1,
            tabm_k=4,
            max_assets=0,
            out_gz=out_gz,
            npz_dir=npz_dir,
            min_mem_avail_gb=0.0,
            gross_floor=MIN_GROSS_EXPOSURE_FLOOR,
            synthetic_splits_map=syn_map,
        )
        assert out_gz.stat().st_size == size_before, "Resume wrote duplicate rows!"
        assert res2["n_pairs_evaluated"] == 8

    summary = dict(
        smoke_passed=True,
        precision=precision,
        elapsed_s=round(time.perf_counter() - t0, 2),
        champions_verified=list(VARIANT_BENCHMARK_CHAMPIONS),
        n_pairs_verified=8,
        resume_idempotent=True,
    )
    print(json.dumps(s6._json_clean(summary), indent=2, sort_keys=True), flush=True)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Wave-7C Strict-FP32 GPU Frontier Variants & Extreme Noise Rejection Lab"
    )
    ap.add_argument(
        "--part",
        choices=(
            "variants",
            "noise_ablation",
            "full_history",
            "perf_n6000",
            "interloop_ablation",
            "live_full_dataset",
            "all",
        ),
        default="variants",
    )
    ap.add_argument("--smoke-synthetic", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--precision", choices=VALID_PRECISION_MODES, default="fp32_strict")
    ap.add_argument("--hardware-target", choices=("auto", *VALID_HARDWARE_TARGETS), default="auto")
    ap.add_argument("--regimes", default="US_2013,CN_2013,US_2015")
    ap.add_argument("--champions", default=",".join(VARIANT_BENCHMARK_CHAMPIONS))
    ap.add_argument("--seeds", default="42,101")
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=0, help="0 = regime default (US=6, CN=8)")
    ap.add_argument("--tabm-k", type=int, default=0)
    ap.add_argument("--max-assets", type=int, default=0, help="0 = uncapped full universe")
    ap.add_argument("--min-mem-avail-gb", type=float, default=24.0)
    ap.add_argument("--gross-floor", type=float, default=MIN_GROSS_EXPOSURE_FLOOR)
    ap.add_argument("--enrich-dir", default="", help="Optional override for precomputed split dir")
    ap.add_argument("--multiyear-panel-dir", default="", help="Dir containing multiyear_panel_*.pt")
    ap.add_argument("--full-d3-dir", default="", help="Dir containing full_d3_noise_purity/{US,CN}")
    ap.add_argument(
        "--external-multimodal-dir",
        default="",
        help="Optional Wave-7J external_multimodal_data/{US,CN} dir",
    )
    ap.add_argument("--master-v8-dir", default="", help="Optional Wave-8A Master v8 dataset dir")
    ap.add_argument("--full-history-markets", default="CN,US")
    ap.add_argument("--full-history-train-sessions", type=int, default=360)
    ap.add_argument("--perf-n-assets", type=int, default=6000)
    ap.add_argument("--max-epochs-safety", type=int, default=500)
    ap.add_argument("--enable-jepa-pretrain", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--enable-negative-aware", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--enable-wave7-noise-rejection", action=argparse.BooleanOptionalAction, default=True
    )
    ap.add_argument("--artifact-dir", default=str(WORK_DIR / "run_artifacts"))
    ap.add_argument("--out-gz", default=str(DEFAULT_OUT_GZ))
    ap.add_argument("--npz-dir", default=str(DEFAULT_NPZ_DIR))
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ns = parse_args(argv)
    if ns.enrich_dir.strip():
        s6.ENRICH_DIR = Path(ns.enrich_dir.strip())
    if ns.smoke_synthetic:
        run_smoke_synthetic(device_str=ns.device, precision=ns.precision)
        return 0

    bw_profile = build_blackwell_profile(ns.hardware_target, precision=ns.precision)  # type: ignore[arg-type]
    regimes = [r.strip() for r in ns.regimes.split(",") if r.strip()]
    champions = [c.strip() for c in ns.champions.split(",") if c.strip()]
    seeds = [int(x.strip()) for x in ns.seeds.split(",") if x.strip()]
    out_gz = Path(ns.out_gz)
    npz_dir = Path(ns.npz_dir)

    if ns.part in ("variants", "all"):
        run_frontier_variants_suite(
            regimes=regimes,
            champions=champions,
            seeds=seeds,
            bw_profile=bw_profile,
            device_str=ns.device,
            hidden_dim=int(ns.hidden_dim),
            epochs_override=int(ns.epochs),
            tabm_k=int(ns.tabm_k),
            max_assets=int(ns.max_assets),
            out_gz=out_gz,
            npz_dir=npz_dir,
            min_mem_avail_gb=float(ns.min_mem_avail_gb),
            gross_floor=float(ns.gross_floor),
        )
    if ns.part in ("noise_ablation", "all"):
        run_wave7_noise_ablation_suite(
            regimes=regimes,
            seeds=seeds,
            bw_profile=bw_profile,
            device_str=ns.device,
            hidden_dim=int(ns.hidden_dim),
            epochs_override=int(ns.epochs),
            tabm_k=int(ns.tabm_k),
            max_assets=int(ns.max_assets),
            out_gz=out_gz,
            npz_dir=npz_dir,
            min_mem_avail_gb=float(ns.min_mem_avail_gb),
            gross_floor=float(ns.gross_floor),
        )
    if ns.part in ("full_history", "all"):
        if not ns.multiyear_panel_dir.strip() or not ns.full_d3_dir.strip():
            raise ValueError("--part full_history requires --multiyear-panel-dir and --full-d3-dir")
        run_full_history_noise_purity_suite(
            markets=[m.strip().upper() for m in ns.full_history_markets.split(",") if m.strip()],
            multiyear_panel_dir=Path(ns.multiyear_panel_dir.strip()),
            full_d3_dir=Path(ns.full_d3_dir.strip()),
            bw_profile=bw_profile,
            device_str=ns.device,
            hidden_dim=int(ns.hidden_dim),
            epochs=int(ns.epochs) if int(ns.epochs) > 0 else 4,
            tabm_k=int(ns.tabm_k) if int(ns.tabm_k) > 0 else 8,
            seed=seeds[0],
            n_train_sessions=int(ns.full_history_train_sessions),
            out_gz=out_gz,
            npz_dir=npz_dir,
            master_v8_dir=Path(ns.master_v8_dir.strip()) if ns.master_v8_dir.strip() else None,
            min_mem_avail_gb=float(ns.min_mem_avail_gb),
            gross_floor=float(ns.gross_floor),
        )
    if ns.part in ("perf_n6000", "all"):
        run_perf_n6000_audit(
            device_str=ns.device,
            bw_profile=bw_profile,
            n_assets=int(ns.perf_n_assets),
            hidden_dim=int(ns.hidden_dim),
            tabm_k=int(ns.tabm_k) if int(ns.tabm_k) > 0 else 8,
            out_gz=out_gz,
            min_mem_avail_gb=float(ns.min_mem_avail_gb),
        )
    if ns.part == "interloop_ablation":
        run_wave7f_interloop_ablation_suite(
            regimes=regimes,
            seeds=seeds,
            bw_profile=bw_profile,
            device_str=ns.device,
            hidden_dim=int(ns.hidden_dim),
            epochs_override=int(ns.epochs),
            tabm_k=int(ns.tabm_k),
            max_assets=int(ns.max_assets),
            out_gz=out_gz,
            npz_dir=npz_dir,
            min_mem_avail_gb=float(ns.min_mem_avail_gb),
            gross_floor=float(ns.gross_floor),
        )
    if ns.part == "live_full_dataset":
        if not ns.multiyear_panel_dir.strip() or not ns.full_d3_dir.strip():
            raise ValueError(
                "--part live_full_dataset requires --multiyear-panel-dir and --full-d3-dir"
            )
        live_champs = (
            FULL_DATASET_WAVE7_CHAMPIONS
            if ns.champions == ",".join(VARIANT_BENCHMARK_CHAMPIONS)
            else tuple(champions)
        )
        run_live_full_dataset_wave(
            markets=[m.strip().upper() for m in ns.full_history_markets.split(",") if m.strip()],
            champions=live_champs,
            multiyear_panel_dir=Path(ns.multiyear_panel_dir.strip()),
            full_d3_dir=Path(ns.full_d3_dir.strip()),
            bw_profile=bw_profile,
            device_str=ns.device,
            hidden_dim=int(ns.hidden_dim),
            tabm_k=int(ns.tabm_k) if int(ns.tabm_k) > 0 else 8,
            seeds=seeds,
            n_train_sessions=int(ns.full_history_train_sessions),
            max_epochs_safety=int(ns.max_epochs_safety),
            enable_jepa_pretrain=bool(ns.enable_jepa_pretrain),
            enable_negative_aware=bool(ns.enable_negative_aware),
            enable_wave7_noise_rejection=bool(ns.enable_wave7_noise_rejection),
            out_gz=out_gz,
            npz_dir=npz_dir,
            artifact_dir=Path(ns.artifact_dir),
            external_multimodal_dir=(
                Path(ns.external_multimodal_dir.strip())
                if ns.external_multimodal_dir.strip()
                else None
            ),
            master_v8_dir=Path(ns.master_v8_dir.strip()) if ns.master_v8_dir.strip() else None,
            min_mem_avail_gb=float(ns.min_mem_avail_gb),
            gross_floor=float(ns.gross_floor),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

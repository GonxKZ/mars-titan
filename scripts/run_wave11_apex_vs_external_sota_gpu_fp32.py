#!/usr/bin/env python3
"""Wave-11 Unified Apex-Synthesis vs External SOTA Rivals Strict-FP32 Benchmark Orchestrator.

Fail-closed, resumable (``--out-gz``, ``--npz-dir``) GPU/CPU strict IEEE ``FP32`` benchmark
comparing on the **EXACT SAME ``Master v10.1`` zero-leak US & CN panels** and **EXACT SAME
``evaluate_granular_six_dimensions`` evaluator** (``gross_floor >= 0.65``, strict ``< 2024``):

  - **Track A (External & Entregable-2 Competitive SOTA Rivals):**
    ``Zero``, ``Ridge``, ``Boosting`` (``LightGBM`` / ``XGBoost`` / ``HistGBR``), ``DLinear``,
    ``LSTM``, ``GRU``, ``CompactTransformer``, ``MASTER_CrossStock`` — tuned strictly on ``val``.
  - **Track B (Our 5 Families + 3MEM — Parents vs ``*_apex_synthesis`` + Ablations):**
    ``F1..F5`` & ``3MEM_M8`` base champions vs ``*_apex_synthesis`` (importing gracefully from
    ``mars_titan.models.mmarrs.apex_synthesis_sota`` once available), PLUS **equal-parameter**
    and **equal-compute** intermediate-depth ablations, PLUS ``§22.8`` **liquidity/amplitude
    calibration** ablation (``RAW_EXACT``, ``CLIP_2.5s``, ``LIQ_CLIP``, ``LIQ_RANK``), PLUS
    **matched-universe (Dataset A) vs expanded-universe (Dataset B)** attribution!
  - **Track C (Statistical Rigor):**
    Saves full canonical 20-key ``.npz`` OOS emissions for every run and computes **paired
    circular block-bootstrap 95% CIs + p-values** (``block_len=10``, ``B=1000``),
    **multiplicity-adjusted Deflated Sharpe Ratio (DSR)** across all total trials, and an
    explicit honest **win / tie / loss** summary (never hiding losses!).

Hard Invariants:
  - Strict IEEE ``FP32`` (``allow_tf32=False``, ``autocast_enabled=False``).
  - Strictly ``< 2024-01-01`` (``max_epoch_day < 19723``) enforced fail-closed.
  - Hard anti-cash-hiding exposure floor ``gross_floor >= 0.65`` on all active models
    (explicitly documented exemption ONLY for the exact ``Zero`` null benchmark).
  - Zero hardcoded local/user/scratch paths in source code, traces, or summaries.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import faulthandler
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent


def _ensure_paths() -> None:
    for p in (str(REPO_SRC), str(SCRIPTS_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


PRE_2024_DAY_LIMIT: int = 19723
MIN_GROSS_EXPOSURE_FLOOR: float = 0.65

FORBIDDEN_PATH_SUBSTRINGS: tuple[str, ...] = (
    "/home/",
    "/Users/",
    "scratch/",
    ".gemini/",
    "antigravity-cli",
    "/tmp/",
)

TRACK_A_RIVALS: tuple[str, ...] = (
    "Zero",
    "Ridge",
    "Boosting",
    "DLinear",
    "LSTM",
    "GRU",
    "CompactTransformer",
    "MASTER_CrossStock",
)

TRACK_A2_SOTA_2024_2026: tuple[str, ...] = (
    "iTransformer",
    "PatchTST",
    "TimeMixer",
    "MambaStock",
)

TRACK_B_PARENT_TO_APEX: tuple[tuple[str, str], ...] = (
    ("F1_super_champ", "F1_apex_synthesis"),
    ("F2_super_champ", "F2_apex_synthesis"),
    ("F3_super_champ", "F3_apex_synthesis"),
    ("F4_super_champ", "F4_apex_synthesis"),
    ("F5_super_champ", "F5_apex_synthesis"),
    ("3MEM_M8_super_crown", "3MEM_M8_apex_synthesis"),
)

# Optional Track B2: F2_holonic_apex + 6 *_apex_synthesis (ClosedLoopNoise) + OMNI_5FAM_APEX (#37)
TRACK_B2_WAVE11_V2: tuple[tuple[str, str, bool], ...] = (
    ("F2_super_champ", "F2_holonic_apex", False),
    ("F1_super_champ", "F1_apex_synthesis", True),
    ("F2_super_champ", "F2_apex_synthesis", True),
    ("F3_super_champ", "F3_apex_synthesis", True),
    ("F4_super_champ", "F4_apex_synthesis", True),
    ("F5_super_champ", "F5_apex_synthesis", True),
    ("3MEM_M8_super_crown", "3MEM_M8_apex_synthesis", True),
    ("F5_super_champ", "MARS_TITAN_OMNI_5FAM_APEX", False),
)

_APEX_TO_FALLBACK_CHAMP: dict[str, str] = {
    "F1_apex_synthesis": "F1_gauge",
    "F2_apex_synthesis": "F2_gauge",
    "F3_apex_synthesis": "F3_gauge",
    "F4_apex_synthesis": "F4_gauge",
    "F5_apex_synthesis": "F5_apex_gauge",
    "3MEM_M8_apex_synthesis": "3MEM_M8_super_crown",
}


# ---------------------------------------------------------------------------
# Graceful `apex_synthesis_sota` Probe & Trace Helpers
# ---------------------------------------------------------------------------


def probe_apex_synthesis_availability() -> dict[str, Any]:
    """Check gracefully whether ``mars_titan.models.mmarrs.apex_synthesis_sota`` is available."""
    _ensure_paths()
    try:
        import mars_titan.models.mmarrs.apex_synthesis_sota as apex_mod  # type: ignore[import-not-found]

        return {
            "available": True,
            "module": apex_mod,
            "has_builder": hasattr(apex_mod, "build_apex_synthesis_wrapper"),
            "has_wrapper": hasattr(apex_mod, "ApexSynthesisFamilyWrapper"),
            "has_config": hasattr(apex_mod, "ApexSynthesisConfig"),
        }
    except ImportError as exc:
        return {
            "available": False,
            "module": None,
            "has_builder": False,
            "has_wrapper": False,
            "has_config": False,
            "reason": str(exc),
        }


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_round(val: Any, digits: int = 5) -> float | None:
    f = _safe_float(val)
    return None if f is None else round(f, digits)


def _contains_forbidden_path(text: str) -> str | None:
    for tok in FORBIDDEN_PATH_SUBSTRINGS:
        if tok in text:
            return tok
    return None


def _sanitize_record_for_trace(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Strip host-local filesystem paths before writing git-safe compact ``.jsonl.gz`` rows."""
    cleaned: dict[str, Any] = {}
    for k, v in rec.items():
        if k in ("npz_path",) and isinstance(v, str):
            # Store basename only in compact traces so zero /home/ or /tmp/ tokens leak
            cleaned["npz_filename"] = Path(v).name
            continue
        cleaned[k] = v
    serialized = json.dumps(cleaned, sort_keys=True)
    hit = _contains_forbidden_path(serialized)
    if hit is not None:
        raise RuntimeError(f"Forbidden local path token {hit!r} detected in trace record!")
    return cleaned


def load_done_gz(out_gz: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not out_gz.is_file():
        return done
    with gzip.open(out_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            rid = str(rec.get("record_id", ""))
            if rid:
                done[rid] = rec
    return done


def append_record_gz(out_gz: Path, rec: Mapping[str, Any]) -> None:
    """Resume-safe atomic rewrite append into ``.jsonl.gz``."""
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    existing = load_done_gz(out_gz)
    rid = str(rec["record_id"])
    existing[rid] = _sanitize_record_for_trace(rec)
    tmp = out_gz.with_suffix(out_gz.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as fh:
        for key in sorted(existing.keys()):
            fh.write(json.dumps(existing[key], sort_keys=True) + "\n")
    os.replace(tmp, out_gz)


# ---------------------------------------------------------------------------
# Declarative Trial Spec & Campaign Matrix
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave11TrialSpec:
    """Declarative specification for one Wave-11 Track A or Track B benchmark run."""

    track: str  # "A_external_rival" | "B_family_parent" | "B_apex_synthesis" | "B_ablation"
    model_id: str
    parent_model_id: str | None
    dataset_arm: str  # "v10" (Dataset A) or "v10_continuo" (Dataset B)
    market: str  # "US" or "CN"
    regime: str  # "US_2013" or "CN_2013"
    source: str  # "multiyear_2023" | "synthetic_smoke"
    hidden_dim: int = 128
    tabm_k: int = 8
    epochs: int = 3
    seed: int = 42
    n_train_sessions: int = 360
    use_external_40: bool = False
    ablation_kind: str = "none"  # "none" | "equal_param_dense" | "equal_compute_depth"
    extra_depth_layers: int = 0
    max_seq_len: int = 8
    max_pre2000_sessions: int = 1200
    enable_closed_loop_noise_coupling: bool = False


def wave11_record_id(spec: Wave11TrialSpec) -> str:
    payload = dataclasses.asdict(spec)
    # Preserve 100% bit-exact resume IDs for Track A/B runs when closed-loop flag is False
    if not payload.get("enable_closed_loop_noise_coupling", False):
        payload.pop("enable_closed_loop_noise_coupling", None)
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:10]
    cl_suf = "_clnoise" if spec.enable_closed_loop_noise_coupling else ""
    return (
        f"w11__{spec.market}_{spec.dataset_arm}__{spec.model_id}{cl_suf}"
        f"__D{spec.hidden_dim}_s{spec.seed}_{digest}"
    )


def build_wave11_campaign_specs(
    *,
    markets: Sequence[str] = ("US", "CN"),
    dataset_arms: Sequence[str] = ("v10",),
    tracks: Sequence[str] = ("A", "B"),
    hidden_dim: int = 128,
    epochs: int = 3,
    seed: int = 42,
    source: str = "multiyear_2023",
    smoke: bool = False,
) -> list[Wave11TrialSpec]:
    """Build the complete Wave-11 benchmark specification list across Track A & Track B."""
    track_set = {t.strip().upper() for t in tracks if t.strip()}
    mkt_list = [m.strip().upper() for m in markets if m.strip()]
    arm_list = [a.strip().lower() for a in dataset_arms if a.strip()]

    specs: list[Wave11TrialSpec] = []
    for mkt in mkt_list:
        regime = "CN_2013" if mkt == "CN" else "US_2013"
        for arm in arm_list:
            if "A" in track_set:
                for rival in TRACK_A_RIVALS:
                    specs.append(
                        Wave11TrialSpec(
                            track="A_external_rival",
                            model_id=rival,
                            parent_model_id=None,
                            dataset_arm=arm,
                            market=mkt,
                            regime=regime,
                            source=source,
                            hidden_dim=min(hidden_dim, 64) if smoke else hidden_dim,
                            epochs=1 if smoke else epochs,
                            seed=seed,
                            n_train_sessions=12 if smoke else 360,
                            max_seq_len=4 if smoke else 8,
                        )
                    )
            if "A2" in track_set:
                for rival in TRACK_A2_SOTA_2024_2026:
                    specs.append(
                        Wave11TrialSpec(
                            track="A2_sota_2024_2026",
                            model_id=rival,
                            parent_model_id=None,
                            dataset_arm=arm,
                            market=mkt,
                            regime=regime,
                            source=source,
                            hidden_dim=min(hidden_dim, 64) if smoke else hidden_dim,
                            epochs=1 if smoke else epochs,
                            seed=seed,
                            n_train_sessions=12 if smoke else 360,
                            max_seq_len=4 if smoke else 8,
                        )
                    )
            if "B2" in track_set:
                b2_items = (
                    (TRACK_B2_WAVE11_V2[0], TRACK_B2_WAVE11_V2[5], TRACK_B2_WAVE11_V2[7])
                    if smoke
                    else TRACK_B2_WAVE11_V2
                )
                for parent_id, v2_id, use_cl_noise in b2_items:
                    specs.append(
                        Wave11TrialSpec(
                            track="B2_wave11_v2",
                            model_id=v2_id,
                            parent_model_id=parent_id,
                            dataset_arm=arm,
                            market=mkt,
                            regime=regime,
                            source=source,
                            hidden_dim=32 if smoke else hidden_dim,
                            tabm_k=4 if smoke else 8,
                            epochs=1 if smoke else epochs,
                            seed=seed,
                            n_train_sessions=12 if smoke else 360,
                            enable_closed_loop_noise_coupling=bool(use_cl_noise),
                        )
                    )
            if "B" in track_set:
                pairs = (
                    (TRACK_B_PARENT_TO_APEX[4],)  # F5 parent vs apex_synthesis in fast smoke
                    if smoke
                    else TRACK_B_PARENT_TO_APEX
                )
                for parent_id, apex_id in pairs:
                    specs.append(
                        Wave11TrialSpec(
                            track="B_family_parent",
                            model_id=parent_id,
                            parent_model_id=None,
                            dataset_arm=arm,
                            market=mkt,
                            regime=regime,
                            source=source,
                            hidden_dim=32 if smoke else hidden_dim,
                            tabm_k=4 if smoke else 8,
                            epochs=1 if smoke else epochs,
                            seed=seed,
                            n_train_sessions=12 if smoke else 360,
                        )
                    )
                    specs.append(
                        Wave11TrialSpec(
                            track="B_apex_synthesis",
                            model_id=apex_id,
                            parent_model_id=parent_id,
                            dataset_arm=arm,
                            market=mkt,
                            regime=regime,
                            source=source,
                            hidden_dim=32 if smoke else hidden_dim,
                            tabm_k=4 if smoke else 8,
                            epochs=1 if smoke else epochs,
                            seed=seed,
                            n_train_sessions=12 if smoke else 360,
                        )
                    )

                # Equal-parameter & Equal-compute intermediate-depth ablations (against F5)
                wide_d = max(16, int(round(((32 if smoke else hidden_dim) * 1.25) / 8.0)) * 8)
                specs.append(
                    Wave11TrialSpec(
                        track="B_ablation",
                        model_id="F5_equal_param_dense",
                        parent_model_id="F5_super_champ",
                        dataset_arm=arm,
                        market=mkt,
                        regime=regime,
                        source=source,
                        hidden_dim=wide_d,
                        tabm_k=4 if smoke else 8,
                        epochs=1 if smoke else epochs,
                        seed=seed,
                        n_train_sessions=12 if smoke else 360,
                        ablation_kind="equal_param_dense",
                    )
                )
                specs.append(
                    Wave11TrialSpec(
                        track="B_ablation",
                        model_id="F5_equal_compute_depth",
                        parent_model_id="F5_super_champ",
                        dataset_arm=arm,
                        market=mkt,
                        regime=regime,
                        source=source,
                        hidden_dim=32 if smoke else hidden_dim,
                        tabm_k=4 if smoke else 8,
                        epochs=1 if smoke else epochs,
                        seed=seed,
                        n_train_sessions=12 if smoke else 360,
                        ablation_kind="equal_compute_depth",
                        extra_depth_layers=2,
                    )
                )
    return specs


# ---------------------------------------------------------------------------
# Tabular Feature Flattening & Canonical 20-Key NPZ Emission for Track A
# ---------------------------------------------------------------------------


def _flatten_split_tabular(
    sessions: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], dict[str, np.ndarray]]:
    """Flatten canonical session dicts into tabular ``(X, y, bounds, aux_arrays)``."""
    _ensure_paths()
    from mars_titan.models.baselines.master_cross_stock_sota import (
        extract_session_feature_tensors,
    )

    xs, ys, vols, advs, exps, aids, days = [], [], [], [], [], [], []
    bounds: list[tuple[int, int]] = []
    cursor = 0
    for sess in sessions:
        x_t, m_t = extract_session_feature_tensors(sess, device="cpu")
        x_np = x_t.numpy().astype(np.float32)
        m_np = np.repeat(m_t.numpy().astype(np.float32)[None, :], len(x_np), axis=0)
        feat = np.concatenate([x_np, m_np], axis=-1)
        y_t = sess["target_returns"]
        y_np = (y_t[:, 0] if y_t.ndim == 2 else y_t).detach().cpu().numpy().astype(np.float32)
        n = len(feat)
        xs.append(feat)
        ys.append(np.nan_to_num(y_np, nan=0.0, posinf=0.0, neginf=0.0))
        vols.append(sess["realized_vol"].detach().cpu().numpy().astype(np.float32).reshape(-1))
        advs.append(sess["adv_usd"].detach().cpu().numpy().astype(np.float32).reshape(-1))
        exps.append(sess["exposures"].detach().cpu().numpy().astype(np.float32))
        aids.append(sess["asset_ids"].detach().cpu().numpy().astype(np.int64).reshape(-1))
        days.append(np.full((n,), int(sess["day_int"].item()), dtype=np.int64))
        bounds.append((cursor, cursor + n))
        cursor += n

    x_all = np.concatenate(xs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    aux = {
        "y": y_all,
        "vol": np.concatenate(vols, axis=0),
        "adv": np.concatenate(advs, axis=0),
        "exp": np.concatenate(exps, axis=0),
        "aid": np.concatenate(aids, axis=0),
        "day": np.concatenate(days, axis=0),
        "bounds": np.asarray(bounds, dtype=np.int64),
    }
    return x_all, y_all, bounds, aux


def _build_tabular_canonical_arr(
    pred: np.ndarray, aux: Mapping[str, np.ndarray], *, residual_std: float
) -> dict[str, np.ndarray]:
    """Attach calibrated Gaussian 9-quantile spread & confidence to scalar tabular predictions."""
    from mars_titan.models.baselines.master_cross_stock_sota import _QUANTILE_Z_9

    p = np.nan_to_num(np.asarray(pred, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).reshape(
        -1
    )
    sigma = np.maximum(np.asarray(aux["vol"], dtype=np.float32), max(float(residual_std), 1e-4))
    z_q = np.asarray(_QUANTILE_Z_9, dtype=np.float32)[None, :]
    q = p[:, None] + sigma[:, None] * z_q
    conf = np.full_like(p, 0.5, dtype=np.float32)
    return {
        "pred": p,
        "y": aux["y"],
        "q": q.astype(np.float32),
        "vol": aux["vol"],
        "adv": aux["adv"],
        "exp": aux["exp"],
        "aid": aux["aid"],
        "day": aux["day"],
        "bounds": aux["bounds"],
        "conf": conf,
    }


def _audit_npz_wave11(
    npz_path: Path,
    *,
    market: str,
    n_trials_dsr: int,
    gross_floor: float,
    is_null_zero_baseline: bool = False,
) -> dict[str, Any]:
    """Run canonical 6-dimension evaluation + fail-closed seal, NaN, and gross-floor checks."""
    _ensure_paths()
    import run_wave7_noise_and_variants_gpu_fp32 as w7

    from mars_titan.evaluation.granular_evaluator import evaluate_granular_six_dimensions

    mkt = "CN" if market.upper() == "CN" else "US"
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

    nan_count = int(np.sum(~np.isfinite(ev_pred)))
    if nan_count != 0:
        raise RuntimeError(f"Non-finite predictions in {npz_path}: nan_count={nan_count}")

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
        n_trials=max(1, int(n_trials_dsr)),
    )
    d1 = rep["dim1_value"]
    d2 = rep["dim2_ranking"]
    d4 = rep["dim4_uncertainty"]
    d6 = rep["dim6_economics"]
    gross_aud = w7.compute_weights_and_gross_audit(
        ev_pred, ev_y, ev_bounds, market=mkt, gross_floor=gross_floor
    )
    gross_ok = bool(gross_aud["gross_floor_065_passed"])
    if not is_null_zero_baseline and not gross_ok:
        raise RuntimeError(
            f"Anti-cash-hiding gross floor failed on {npz_path.name}: "
            f"mean_gross={gross_aud['oos_mean_gross_exposure']} < {gross_floor}"
        )

    return {
        "oos_mae_bps": _safe_round(d1.get("mae_bps"), 3),
        "oos_r2": _safe_round(d1.get("oos_r2"), 5),
        "oos_rank_ic": _safe_round(d2.get("rank_ic_mean"), 5),
        "oos_pearson_ic": _safe_round(d2.get("pearson_ic_mean"), 5),
        "oos_icir": _safe_round(d2.get("rank_icir"), 4),
        "oos_t_nw": _safe_round(d2.get("rank_ic_t_nw"), 3),
        "oos_sr_0x": _safe_round(d6.get("gross_sharpe"), 3),
        "oos_sr_1x": _safe_round(d6.get("net_sharpe_1x"), 3),
        "oos_sr_2x": _safe_round(d6.get("net_sharpe_2x"), 3),
        "oos_sr_3x": _safe_round(d6.get("net_sharpe_3x"), 3),
        "oos_max_dd_1x": _safe_round(d6.get("max_drawdown_1x"), 5),
        "oos_max_dd_2x": _safe_round(d6.get("max_drawdown_2x"), 5),
        "oos_turnover": _safe_round(d6.get("turnover_mean"), 4),
        "oos_linear_cost_bps": _safe_round(d6.get("linear_cost_bps"), 3),
        "oos_impact_cost_bps": _safe_round(d6.get("impact_cost_bps"), 3),
        "oos_crps": _safe_round(d4.get("crps"), 5),
        "capacity_musd": _safe_round(d6.get("capacity_musd"), 2),
        "dsr_local": _safe_round(d6.get("dsr"), 4),
        "oos_mean_gross": _safe_round(gross_aud["oos_mean_gross_exposure"], 5),
        "oos_min_gross": _safe_round(gross_aud["oos_min_gross_exposure"], 5),
        "gross_floor_target": float(gross_floor),
        "gross_floor_passed": True if is_null_zero_baseline else gross_ok,
        "is_null_zero_baseline": bool(is_null_zero_baseline),
        "oos_nan_count": nan_count,
        "eval_day_range": [int(np.min(ev_day)), int(np.max(ev_day))],
    }


# ---------------------------------------------------------------------------
# §22.8 Liquidity / Amplitude Calibration Ablation (Cal-Only, Zero Eval Leak)
# ---------------------------------------------------------------------------


def _apply_s228_transform(
    pred: np.ndarray,
    adv: np.ndarray,
    bounds: Sequence[tuple[int, int]],
    *,
    mode: str,
    cal_median_adv: float,
    clip_sigma: float = 2.5,
) -> np.ndarray:
    """Apply §22.8 amplitude/liquidity calibration strictly using ``cal``-frozen median ADV."""
    p = np.asarray(pred, dtype=np.float64)
    a = np.maximum(np.asarray(adv, dtype=np.float64), 1e4)
    out = np.zeros_like(p, dtype=np.float64)
    med_adv = max(float(cal_median_adv), 1e4)

    for lo, hi in bounds:
        seg_p = p[lo:hi]
        seg_a = a[lo:hi]
        if len(seg_p) == 0:
            continue
        if mode == "RAW_EXACT":
            out[lo:hi] = seg_p
            continue
        mu = float(np.mean(seg_p))
        sd = float(np.std(seg_p))
        if sd <= 1e-12:
            out[lo:hi] = seg_p
            continue
        z = (seg_p - mu) / sd
        # Smooth tanh clipping suppresses extreme tail amplitude inflation (3.55x)
        z_clip = float(clip_sigma) * np.tanh(z / float(clip_sigma))
        liq_w = np.clip(np.sqrt(seg_a / med_adv), 0.10, 4.0)
        if mode == "CLIP_2.5s":
            out[lo:hi] = mu + z_clip * sd
        elif mode == "LIQ_CLIP":
            adj = z_clip * liq_w
            adj -= float(np.mean(adj))
            out[lo:hi] = mu + adj * sd
        elif mode == "LIQ_RANK":
            ranks = np.argsort(np.argsort(seg_p, kind="stable")).astype(np.float64)
            u = (ranks + 0.5) / float(len(seg_p))
            # Smooth Gaussian-like rank score in [-2, 2]
            r_score = (u - 0.5) * 3.4641016
            adj = r_score * liq_w
            adj -= float(np.mean(adj))
            out[lo:hi] = mu + adj * sd
        else:
            raise ValueError(f"Unknown §22.8 calibration mode={mode!r}")
    return out.astype(np.float32)


def run_s228_liquidity_amplitude_ablation(
    npz_path: Path,
    *,
    market: str,
    gross_floor: float = MIN_GROSS_EXPOSURE_FLOOR,
) -> dict[str, dict[str, Any]]:
    """Run §22.8 calibration ablation (RAW_EXACT, CLIP_2.5s, LIQ_CLIP, LIQ_RANK) on one NPZ."""
    _ensure_paths()
    import run_wave7_noise_and_variants_gpu_fp32 as w7

    from mars_titan.evaluation.granular_evaluator import evaluate_granular_six_dimensions

    mkt = "CN" if market.upper() == "CN" else "US"
    with np.load(str(npz_path), allow_pickle=False) as z:
        cal_adv = np.asarray(z["cal_adv"], dtype=np.float64)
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

    cal_med_adv = float(np.median(np.maximum(cal_adv, 1e4))) if len(cal_adv) else 1e7
    log_adv = np.log1p(np.maximum(ev_adv.astype(np.float64), 1e4))
    out: dict[str, dict[str, Any]] = {}

    for mode in ("RAW_EXACT", "CLIP_2.5s", "LIQ_CLIP", "LIQ_RANK"):
        p_cal = _apply_s228_transform(
            ev_pred, ev_adv, ev_bounds, mode=mode, cal_median_adv=cal_med_adv
        )
        rep = evaluate_granular_six_dimensions(
            y=ev_y,
            pred=p_cal,
            bounds=ev_bounds,
            quantiles=ev_q,
            exposures=ev_exp,
            volatility=ev_vol,
            liquidity=ev_adv,
            asset_ids=ev_aid,
            market=mkt,
            n_trials=1,
        )
        ga = w7.compute_weights_and_gross_audit(
            p_cal, ev_y, ev_bounds, market=mkt, gross_floor=gross_floor
        )
        abs_p = np.abs(p_cal.astype(np.float64))
        if float(np.std(abs_p)) > 1e-12 and float(np.std(log_adv)) > 1e-12:
            corr_liq = float(np.corrcoef(abs_p, log_adv)[0, 1])
        else:
            corr_liq = 0.0
        d2 = rep["dim2_ranking"]
        d6 = rep["dim6_economics"]
        out[mode] = {
            "rank_ic": _safe_round(d2.get("rank_ic_mean"), 5),
            "sr_0x": _safe_round(d6.get("gross_sharpe"), 3),
            "sr_1x": _safe_round(d6.get("net_sharpe_1x"), 3),
            "sr_2x": _safe_round(d6.get("net_sharpe_2x"), 3),
            "impact_cost_bps": _safe_round(d6.get("impact_cost_bps"), 3),
            "linear_cost_bps": _safe_round(d6.get("linear_cost_bps"), 3),
            "turnover": _safe_round(d6.get("turnover_mean"), 4),
            "capacity_musd": _safe_round(d6.get("capacity_musd"), 2),
            "corr_abs_pred_log_adv": _safe_round(corr_liq, 4),
            "mean_gross": _safe_round(ga["oos_mean_gross_exposure"], 4),
            "gross_floor_passed": bool(ga["gross_floor_065_passed"]),
        }
    return out


# ---------------------------------------------------------------------------
# Matched-Universe (Dataset A) vs Expanded-Universe (Dataset B) Attribution
# ---------------------------------------------------------------------------


def compute_matched_vs_expanded_universe_attribution(
    npz_dataset_a: Path,
    npz_dataset_b: Path,
    *,
    market: str,
) -> dict[str, Any]:
    """Decompose Dataset B vs Dataset A delta into matched-cohort training vs universe expansion."""
    _ensure_paths()
    from mars_titan.evaluation.granular_evaluator import evaluate_granular_six_dimensions

    mkt = "CN" if market.upper() == "CN" else "US"
    with np.load(str(npz_dataset_a), allow_pickle=False) as za:
        a_day = np.asarray(za["ev_day"], dtype=np.int64)
        a_aid = np.asarray(za["ev_aid"], dtype=np.int64)
        a_pred = np.asarray(za["ev_pred"], dtype=np.float32)
        a_y = np.asarray(za["ev_y"], dtype=np.float32)
        a_vol = np.asarray(za["ev_vol"], dtype=np.float32)
        a_adv = np.asarray(za["ev_adv"], dtype=np.float32)
        a_exp = np.asarray(za["ev_exp"], dtype=np.float32)
        a_bounds = [(int(r[0]), int(r[1])) for r in np.asarray(za["ev_bounds"], dtype=np.int64)]

    with np.load(str(npz_dataset_b), allow_pickle=False) as zb:
        b_day = np.asarray(zb["ev_day"], dtype=np.int64)
        b_aid = np.asarray(zb["ev_aid"], dtype=np.int64)
        b_pred = np.asarray(zb["ev_pred"], dtype=np.float32)
        b_y = np.asarray(zb["ev_y"], dtype=np.float32)
        b_vol = np.asarray(zb["ev_vol"], dtype=np.float32)
        b_adv = np.asarray(zb["ev_adv"], dtype=np.float32)
        b_exp = np.asarray(zb["ev_exp"], dtype=np.float32)
        b_bounds = [(int(r[0]), int(r[1])) for r in np.asarray(zb["ev_bounds"], dtype=np.int64)]

    # Build exact Dataset A cohort map: day -> set(asset_ids)
    cohort_a_by_day: dict[int, set[int]] = {}
    for lo, hi in a_bounds:
        if hi <= lo:
            continue
        d_i = int(a_day[lo])
        cohort_a_by_day[d_i] = set(int(x) for x in a_aid[lo:hi].tolist())

    # Filter Dataset B strictly to Dataset A's cohort per session
    keep_idx: list[int] = []
    matched_bounds: list[tuple[int, int]] = []
    cursor = 0
    for lo, hi in b_bounds:
        if hi <= lo:
            continue
        d_i = int(b_day[lo])
        allowed = cohort_a_by_day.get(d_i)
        if not allowed:
            continue
        seg_ids = b_aid[lo:hi].tolist()
        local_keep = [lo + j for j, aid in enumerate(seg_ids) if int(aid) in allowed]
        if len(local_keep) >= 5:
            keep_idx.extend(local_keep)
            matched_bounds.append((cursor, cursor + len(local_keep)))
            cursor += len(local_keep)

    rep_a = evaluate_granular_six_dimensions(
        y=a_y,
        pred=a_pred,
        bounds=a_bounds,
        volatility=a_vol,
        liquidity=a_adv,
        exposures=a_exp,
        asset_ids=a_aid,
        market=mkt,
    )
    rep_b_full = evaluate_granular_six_dimensions(
        y=b_y,
        pred=b_pred,
        bounds=b_bounds,
        volatility=b_vol,
        liquidity=b_adv,
        exposures=b_exp,
        asset_ids=b_aid,
        market=mkt,
    )

    def _m(rep: Mapping[str, Any] | None) -> dict[str, float | None]:
        if rep is None:
            return {"rank_ic": None, "sr_1x": None, "sr_2x": None}
        return {
            "rank_ic": _safe_round(rep["dim2_ranking"].get("rank_ic_mean"), 5),
            "sr_1x": _safe_round(rep["dim6_economics"].get("net_sharpe_1x"), 3),
            "sr_2x": _safe_round(rep["dim6_economics"].get("net_sharpe_2x"), 3),
        }

    # E03 fail-closed fix: NEVER fall back to rep_b_full when keep_idx is empty (0 matched rows)!
    matched_cohort_valid = bool(keep_idx)
    if matched_cohort_valid:
        idx = np.asarray(keep_idx, dtype=np.int64)
        rep_b_matched: Mapping[str, Any] | None = evaluate_granular_six_dimensions(
            y=b_y[idx],
            pred=b_pred[idx],
            bounds=matched_bounds,
            volatility=b_vol[idx],
            liquidity=b_adv[idx],
            exposures=b_exp[idx],
            asset_ids=b_aid[idx],
            market=mkt,
        )
    else:
        rep_b_matched = None

    ma, mb_m, mb_f = _m(rep_a), _m(rep_b_matched), _m(rep_b_full)

    def _diff(x: float | None, y: float | None, nd: int) -> float | None:
        return None if (x is None or y is None) else round(x - y, nd)

    return {
        "market": mkt,
        "matched_cohort_valid": matched_cohort_valid,
        "na_reason": None if matched_cohort_valid else "ZERO_MATCHED_ROWS",
        "dataset_a_rows": int(len(a_pred)),
        "dataset_b_full_rows": int(len(b_pred)),
        "dataset_b_matched_rows": int(len(keep_idx)),
        "dataset_a_metrics": ma,
        "dataset_b_matched_cohort_metrics": mb_m,
        "dataset_b_expanded_metrics": mb_f,
        "delta_matched_training_effect": {
            "rank_ic": _diff(mb_m["rank_ic"], ma["rank_ic"], 5),
            "sr_1x": _diff(mb_m["sr_1x"], ma["sr_1x"], 3),
            "sr_2x": _diff(mb_m["sr_2x"], ma["sr_2x"], 3),
        },
        "delta_universe_expansion_effect": {
            "rank_ic": _diff(mb_f["rank_ic"], mb_m["rank_ic"], 5),
            "sr_1x": _diff(mb_f["sr_1x"], mb_m["sr_1x"], 3),
            "sr_2x": _diff(mb_f["sr_2x"], mb_m["sr_2x"], 3),
        },
    }


# ---------------------------------------------------------------------------
# Track C: Paired Circular Block-Bootstrap (block_len=10, B=1000) & Multiplicity DSR
# ---------------------------------------------------------------------------


def extract_session_eval_series(
    npz_path: Path,
    *,
    market: str,
    spread_bps: float | None = None,
    impact_eta: float | None = None,
    aum_musd: float | None = None,
    cn_stamp_tax_bps: float | None = None,
) -> dict[str, np.ndarray]:
    """Compute exact per-session aligned RankIC & 1x/2x net-return series from a 20-key NPZ."""
    _ensure_paths()
    from datetime import date, timedelta

    from mars_titan.evaluation.granular_evaluator import get_market_cost_profile
    from mars_titan.models.baselines.master_cross_stock_sota import _rank_ic_np
    from mars_titan.v15.rl_worlds.exchange_laws import CNAshareExchangeLaw

    mkt_raw = market.strip().upper()
    mkt = "CN" if mkt_raw == "CN" else ("CRYPTO" if mkt_raw == "CRYPTO" else "US")
    prof = get_market_cost_profile(mkt)
    spread_rate = float(prof["spread_bps"] if spread_bps is None else spread_bps) * 1e-4
    eff_impact_eta = float(prof["impact_eta"] if impact_eta is None else impact_eta)
    use_dated_cn_stamp = mkt == "CN" and cn_stamp_tax_bps is None
    fixed_stamp_rate = (
        (float(cn_stamp_tax_bps) * 1e-4)
        if (mkt == "CN" and cn_stamp_tax_bps is not None)
        else 0.0
    )
    aum_usd = float(prof["aum_musd"] if aum_musd is None else aum_musd) * 1e6

    with np.load(str(npz_path), allow_pickle=False) as z:
        pred = np.asarray(z["ev_pred"], dtype=np.float64)
        y = np.asarray(z["ev_y"], dtype=np.float64)
        vol = np.maximum(np.asarray(z["ev_vol"], dtype=np.float64), 1e-4)
        adv = np.maximum(np.asarray(z["ev_adv"], dtype=np.float64), 1e4)
        aid = np.asarray(z["ev_aid"], dtype=np.int64)
        day = np.asarray(z["ev_day"], dtype=np.int64)
        bounds = [(int(r[0]), int(r[1])) for r in np.asarray(z["ev_bounds"], dtype=np.int64)]

    days_out: list[int] = []
    rics_out: list[float] = []
    gross_out: list[float] = []
    net1_out: list[float] = []
    net2_out: list[float] = []
    prev_w: dict[int, float] = {}
    prev_vol: dict[int, float] = {}
    prev_adv: dict[int, float] = {}

    for lo, hi in bounds:
        if hi <= lo:
            continue
        ps = pred[lo:hi]
        ys = y[lo:hi]
        vs = vol[lo:hi]
        advs = adv[lo:hi]
        ids = aid[lo:hi].tolist()
        d_i = int(day[lo])

        z_s = ps - float(np.mean(ps))
        denom = float(np.sum(np.abs(z_s)))
        wt = (z_s / denom) if denom > 1e-12 else np.zeros_like(ps)
        g_ret = float(np.dot(wt, ys))

        # E04 + CUR-07 fix: dated CN stamp duty (10 -> 5 bps on 2023-08-28) + exiting assets
        # pay exact spread, CN stamp tax, and Almgren-Chriss impact!
        if use_dated_cn_stamp:
            sess_dt = date(1970, 1, 1) + timedelta(days=d_i)
            buy_ppb, sell_ppb = CNAshareExchangeLaw.stamp_duty_ppb(sess_dt)
            tr_rate = float(CNAshareExchangeLaw.transfer_fee_ppb(sess_dt)) * 1e-9
            buy_stamp_rate = float(buy_ppb) * 1e-9 + tr_rate
            sell_stamp_rate = float(sell_ppb) * 1e-9 + tr_rate
        else:
            buy_stamp_rate = 0.0
            sell_stamp_rate = fixed_stamp_rate

        curr_id_set = {int(k) for k in ids}
        w_prev_al = np.array([prev_w.get(int(k), 0.0) for k in ids], dtype=np.float64)
        dw = np.abs(wt - w_prev_al)
        sell = np.maximum(w_prev_al - wt, 0.0)
        buy = np.maximum(wt - w_prev_al, 0.0)
        part = np.clip((dw * aum_usd) / advs, 0.0, 1.0)
        c_lin = float(
            np.sum(dw) * spread_rate
            + np.sum(sell) * sell_stamp_rate
            + np.sum(buy) * buy_stamp_rate
        )
        c_imp = float(np.sum(dw * eff_impact_eta * vs * np.sqrt(part)))
        for old_id, old_w in prev_w.items():
            if old_id not in curr_id_set and abs(old_w) > 1e-12:
                exit_dw = abs(old_w)
                exit_sell = max(old_w, 0.0)
                exit_buy = max(-old_w, 0.0)
                exit_v = prev_vol.get(old_id, 0.02)
                exit_adv = prev_adv.get(old_id, 1e7)
                exit_part = min(1.0, max(0.0, (exit_dw * aum_usd) / max(exit_adv, 1e4)))
                c_lin += (
                    exit_dw * spread_rate
                    + exit_sell * sell_stamp_rate
                    + exit_buy * buy_stamp_rate
                )
                c_imp += exit_dw * eff_impact_eta * exit_v * math.sqrt(exit_part)
        c_tot = c_lin + c_imp

        prev_w = {int(k): float(wv) for k, wv in zip(ids, wt, strict=True)}
        for k, vv, av in zip(ids, vs, advs, strict=True):
            prev_vol[int(k)] = float(vv)
            prev_adv[int(k)] = float(av)
        days_out.append(d_i)
        rics_out.append(_rank_ic_np(ps, ys))
        gross_out.append(g_ret)
        net1_out.append(g_ret - c_tot)
        net2_out.append(g_ret - 2.0 * c_tot)

    return {
        "days": np.asarray(days_out, dtype=np.int64),
        "rank_ic": np.asarray(rics_out, dtype=np.float64),
        "gross_ret": np.asarray(gross_out, dtype=np.float64),
        "net_ret_1x": np.asarray(net1_out, dtype=np.float64),
        "net_ret_2x": np.asarray(net2_out, dtype=np.float64),
    }


def _ann_sharpe(r: np.ndarray, periods_per_year: float = 252.0) -> float:
    if len(r) < 2:
        return 0.0
    sd = float(np.std(r, ddof=1))
    return float(np.mean(r) / sd * math.sqrt(periods_per_year)) if sd > 1e-12 else 0.0


def paired_block_bootstrap_comparison(
    npz_candidate: Path,
    npz_reference: Path,
    *,
    market: str,
    block_len: int = 10,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired circular block-bootstrap (``block_len=10``, ``B=1000``) 95% CIs + p-values."""
    _ensure_paths()
    from mars_titan.evaluation.paired_comparisons import circular_block_indices

    s_cand = extract_session_eval_series(npz_candidate, market=market)
    s_ref = extract_session_eval_series(npz_reference, market=market)

    ref_idx_by_day = {int(d): i for i, d in enumerate(s_ref["days"].tolist())}
    c_pos: list[int] = []
    r_pos: list[int] = []
    for ci, d in enumerate(s_cand["days"].tolist()):
        ri = ref_idx_by_day.get(int(d))
        if ri is not None:
            c_pos.append(ci)
            r_pos.append(ri)

    n_days = len(c_pos)
    if n_days < 2:
        raise ValueError(f"Insufficient overlapping OOS sessions ({n_days}) for paired bootstrap")

    ci_arr = np.asarray(c_pos, dtype=np.int64)
    ri_arr = np.asarray(r_pos, dtype=np.int64)
    eff_block = max(1, min(int(block_len), n_days))
    rng = np.random.default_rng(int(seed))
    boot_idx = circular_block_indices(rng, int(n_boot), n_days, eff_block)

    ic_c, ic_r = s_cand["rank_ic"][ci_arr], s_ref["rank_ic"][ri_arr]
    n1_c, n1_r = s_cand["net_ret_1x"][ci_arr], s_ref["net_ret_1x"][ri_arr]
    n2_c, n2_r = s_cand["net_ret_2x"][ci_arr], s_ref["net_ret_2x"][ri_arr]

    def _summarize_delta(point: float, draws: np.ndarray, nd: int = 5) -> dict[str, Any]:
        lo = float(np.quantile(draws, 0.025))
        hi = float(np.quantile(draws, 0.975))
        # Two-sided bootstrap p-value testing H0: delta == 0 (via shifted/sign proportion)
        p_pos = float(np.mean(draws <= 0.0))
        p_neg = float(np.mean(draws >= 0.0))
        p_val = min(1.0, 2.0 * min(p_pos, p_neg))
        if lo > 0.0:
            outcome = "WIN"
        elif hi < 0.0:
            outcome = "LOSS"
        else:
            outcome = "TIE"
        point_dir = "WIN" if point > 1e-12 else ("LOSS" if point < -1e-12 else "TIE")
        return {
            "delta": round(float(point), nd),
            "ci95_lo": round(lo, nd),
            "ci95_hi": round(hi, nd),
            "p_value": round(p_val, 4),
            "ci_outcome": outcome,
            "point_outcome": point_dir,
        }

    # 1. RankIC paired mean delta
    d_ic_series = ic_c - ic_r
    ic_draws = d_ic_series[boot_idx].mean(axis=1)
    ic_stat = _summarize_delta(float(np.mean(d_ic_series)), ic_draws, nd=5)

    # 2. Net Sharpe 1x & 2x paired bootstrap deltas
    def _boot_sharpe_diff(rc: np.ndarray, rr: np.ndarray) -> np.ndarray:
        c_b = rc[boot_idx]
        r_b = rr[boot_idx]
        sd_c = np.std(c_b, axis=1, ddof=1)
        sd_r = np.std(r_b, axis=1, ddof=1)
        ann = math.sqrt(252.0)
        sr_c = np.where(sd_c > 1e-12, np.mean(c_b, axis=1) / np.maximum(sd_c, 1e-12) * ann, 0.0)
        sr_r = np.where(sd_r > 1e-12, np.mean(r_b, axis=1) / np.maximum(sd_r, 1e-12) * ann, 0.0)
        return sr_c - sr_r

    sr1_stat = _summarize_delta(
        _ann_sharpe(n1_c) - _ann_sharpe(n1_r), _boot_sharpe_diff(n1_c, n1_r), nd=3
    )
    sr2_stat = _summarize_delta(
        _ann_sharpe(n2_c) - _ann_sharpe(n2_r), _boot_sharpe_diff(n2_c, n2_r), nd=3
    )

    # 3. Mean daily net 1x return delta (bps)
    d_ret1 = (n1_c - n1_r) * 1e4
    ret1_stat = _summarize_delta(float(np.mean(d_ret1)), d_ret1[boot_idx].mean(axis=1), nd=3)

    return {
        "n_aligned_sessions": n_days,
        "block_len": eff_block,
        "n_boot": int(n_boot),
        "rank_ic": ic_stat,
        "net_sharpe_1x": sr1_stat,
        "net_sharpe_2x": sr2_stat,
        "net_ret_1x_bps": ret1_stat,
    }


def compute_campaign_multiplicity_dsr(
    records: Sequence[Mapping[str, Any]],
    *,
    npz_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Compute multiplicity-adjusted Deflated Sharpe Ratio (DSR) across ALL trials per market."""
    _ensure_paths()
    from mars_titan.evaluation.granular_evaluator import deflated_sharpe_ratio

    by_market: dict[str, list[tuple[str, Path]]] = {}
    for rec in records:
        mkt = str(rec.get("market", "US")).upper()
        rid = str(rec["record_id"])
        npz_name = str(rec.get("npz_filename") or Path(str(rec.get("npz_path", ""))).name)
        cand = npz_dir / mkt / npz_name
        if not cand.is_file():
            cand = npz_dir / npz_name
        if cand.is_file():
            by_market.setdefault(mkt, []).append((rid, cand))

    out: dict[str, dict[str, Any]] = {}
    for mkt, items in by_market.items():
        series_map: dict[str, np.ndarray] = {}
        trial_session_sharpes: list[float] = []
        for rid, p in items:
            s = extract_session_eval_series(p, market=mkt)
            r1 = s["net_ret_1x"]
            series_map[rid] = r1
            sd = float(np.std(r1, ddof=1)) if len(r1) > 1 else 0.0
            trial_session_sharpes.append(float(np.mean(r1) / sd) if sd > 1e-12 else 0.0)

        from mars_titan.evaluation.granular_evaluator import get_market_cost_profile

        mkt_u = str(mkt).strip().upper()
        eff_mkt_k = mkt_u if mkt_u in ("US", "CN", "CRYPTO") else "US"
        ppy = float(get_market_cost_profile(eff_mkt_k)["periods_per_year"])
        n_total = max(2, len(items))
        for rid, r1 in series_map.items():
            dsr_res = deflated_sharpe_ratio(
                r1,
                n_trials=n_total,
                periods_per_year=ppy,
                trial_sharpes=trial_session_sharpes,
                trial_sharpes_annualized=False,
            )
            # E16 fix: deflated_sharpe_ratio ALREADY returns annualized `sr_threshold`;
            # do NOT multiply by sqrt(252) a second time!
            sr_thresh_ann = dsr_res.get("sr_threshold")
            if sr_thresh_ann is None:
                sr_thresh_sess = dsr_res.get("sr_threshold_session")
                sr_thresh_ann = (
                    float(sr_thresh_sess) * math.sqrt(ppy)
                    if sr_thresh_sess is not None
                    else float(dsr_res.get("sr0") or 0.0)
                )
            out[rid] = {
                "market": mkt,
                "n_trials_campaign": n_total,
                "dsr_multiplicity_adjusted": _safe_round(dsr_res.get("dsr"), 4),
                "sr0_threshold_ann": _safe_round(float(sr_thresh_ann), 3),
            }
    return out


# ---------------------------------------------------------------------------
# Single-Trial Execution Engine (Track A & Track B)
# ---------------------------------------------------------------------------


def _load_splits_for_spec(
    spec: Wave11TrialSpec,
    *,
    multiyear_panel_dir: Path | None,
    full_d3_dir: Path | None,
    external_multimodal_dir: Path | None,
    dataset_modern_dir: Path | None,
    dataset_continuous_dir: Path | None,
) -> dict[str, Any]:
    """Load strictly `< 2024` zero-leak splits (real Master v10.1 or synthetic smoke)."""
    _ensure_paths()
    import train_and_certify_5families_fp32 as s6

    mkt = spec.market.upper()
    if spec.source == "synthetic_smoke":
        splits = s6.build_synthetic_regime_splits(
            spec.regime,
            n_train=max(6, min(int(spec.n_train_sessions), 8)),
            n_val=4,
            n_cal=6,
            n_eval=12,
            n_assets=18 if spec.dataset_arm == "v10" else 22,
            seed=spec.seed + (0 if spec.dataset_arm == "v10" else 17),
        )
        # Preserve exact overlapping Dataset A cohort asset_ids [0..23] in Dataset B smoke
        splits["enrichment_mode"] = f"SYNTHETIC_{spec.dataset_arm.upper()}"
        splits["dataset_sha256"] = hashlib.sha256(
            f"w11_smoke|{mkt}|{spec.dataset_arm}|{spec.seed}".encode()
        ).hexdigest()
        splits["master_v8_sha256"] = splits["dataset_sha256"]
        splits["master_v8_schema_version"] = f"smoke_{spec.dataset_arm}"
        return splits

    import run_wave7_noise_and_variants_gpu_fp32 as w7

    if multiyear_panel_dir is None or full_d3_dir is None or dataset_modern_dir is None:
        raise ValueError(
            "Real Master v10.1 trials require --multiyear-panel-dir, --full-d3-dir, "
            "and --dataset-modern-dir"
        )
    if spec.dataset_arm == "v10_continuo" and int(spec.max_pre2000_sessions) > 0:
        os.environ["MARS_TITAN_MAX_PRE2000_SESSIONS"] = str(int(spec.max_pre2000_sessions))

    panel_pt = multiyear_panel_dir / f"multiyear_panel_{mkt}_a0_s2100.pt"
    splits = w7.build_full_history_splits_from_panel(
        market=mkt,
        panel_pt=panel_pt,
        full_d3_mkt_dir=full_d3_dir / mkt,
        include_noise_purity=True,
        n_train_sessions=int(spec.n_train_sessions),
    )
    sha_parts = [str(splits.get("dataset_sha256", ""))]
    if spec.use_external_40:
        if external_multimodal_dir is None:
            raise ValueError("--external-multimodal-dir required when use_external_40=True")
        splits = s6.attach_external_multimodal_to_splits(
            splits, external_multimodal_dir, market=mkt
        )
        sha_parts.append(str(splits["external_multimodal_sha256"]))
        splits["enrichment_mode"] = f"{splits['enrichment_mode']}+EXT40"

    if spec.dataset_arm == "v10_continuo":
        if dataset_continuous_dir is None or not Path(dataset_continuous_dir).exists():
            raise ValueError(
                "M11 fail-closed: dataset_arm='v10_continuo' requires a valid "
                "--dataset-continuous-dir (silent fallback to modern v10 directory is forbidden)."
            )
        target_dir = dataset_continuous_dir
    else:
        target_dir = dataset_modern_dir
    splits = s6.attach_master_v8_to_splits(splits, target_dir, market=mkt)
    sha_parts.append(str(splits["master_v8_sha256"]))
    arm_tag = "MASTER_V10_CONTINUO_1926" if spec.dataset_arm == "v10_continuo" else "MASTER_V10"
    splits["enrichment_mode"] = f"{splits['enrichment_mode']}+{arm_tag}"
    splits["dataset_sha256"] = hashlib.sha256("|".join(sha_parts).encode("utf-8")).hexdigest()
    return splits


@contextmanager
def _closed_loop_noise_coupling_context(enabled: bool) -> Iterator[None]:
    """Reversibly enable ``ClosedLoopNoiseCoupledDualHead`` in ``apex_synthesis_sota`` presets."""
    if not enabled:
        yield
        return
    import mars_titan.models.mmarrs.apex_synthesis_sota as apex_mod

    orig_fn = apex_mod.get_apex_synthesis_family_preset

    def _patched_preset(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("enable_closed_loop_noise_coupling", True)
        return orig_fn(*args, **kwargs)

    apex_mod.get_apex_synthesis_family_preset = _patched_preset  # type: ignore[assignment]
    try:
        yield
    finally:
        apex_mod.get_apex_synthesis_family_preset = orig_fn  # type: ignore[assignment]


def run_single_wave11_trial(
    spec: Wave11TrialSpec,
    *,
    device_str: str,
    hardware_target: str,
    multiyear_panel_dir: Path | None,
    full_d3_dir: Path | None,
    external_multimodal_dir: Path | None,
    dataset_modern_dir: Path | None,
    dataset_continuous_dir: Path | None,
    out_gz: Path,
    npz_dir: Path,
    gross_floor: float = MIN_GROSS_EXPOSURE_FLOOR,
    require_apex_synthesis: bool = False,
) -> dict[str, Any]:
    """Execute ONE strict-FP32 Wave-11 trial (Track A rival or Track B family/ablation)."""
    import torch

    torch.set_num_threads(2)
    _ensure_paths()
    import train_and_certify_5families_fp32 as s6

    from mars_titan.models.baselines.master_cross_stock_sota import (
        BaselineTrainConfig,
        BoostingCrossSectionBaseline,
        RidgeCrossSectionBaseline,
        ZeroBaseline,
        train_pytorch_baseline_on_splits,
    )
    from mars_titan.ops.blackwell_fp32_profile import (
        apply_blackwell_fp32_profile,
        blackwell_precision_context,
        build_blackwell_profile,
    )

    rid = wave11_record_id(spec)
    done_map = load_done_gz(out_gz)
    if rid in done_map:
        return done_map[rid]

    t0 = time.perf_counter()
    bw_profile = build_blackwell_profile(
        "cpu" if device_str == "cpu" else hardware_target,
        precision="fp32_strict",
    )
    apply_blackwell_fp32_profile(bw_profile)

    splits = _load_splits_for_spec(
        spec,
        multiyear_panel_dir=multiyear_panel_dir,
        full_d3_dir=full_d3_dir,
        external_multimodal_dir=external_multimodal_dir,
        dataset_modern_dir=dataset_modern_dir,
        dataset_continuous_dir=dataset_continuous_dir,
    )
    mkt = spec.market.upper()
    npz_path = (npz_dir / mkt / f"{rid}.npz").resolve()
    extra_meta: dict[str, Any] = {}
    is_zero = False

    with blackwell_precision_context(bw_profile):
        if spec.track in ("A_external_rival", "A2_sota_2024_2026"):
            if spec.model_id in ("Zero", "Ridge", "Boosting"):
                x_tr, y_tr, b_tr, _ = _flatten_split_tabular(splits["train"])
                x_va, y_va, b_va, _ = _flatten_split_tabular(splits["val"])
                x_ca, _, _, aux_ca = _flatten_split_tabular(splits["cal"])
                x_ev, _, _, aux_ev = _flatten_split_tabular(splits["eval"])
                y_sd = float(np.std(y_tr))
                if spec.model_id == "Zero":
                    mdl = ZeroBaseline()
                    fit_info = mdl.fit()
                    cal_p = mdl.predict(x_ca)
                    ev_p = mdl.predict(x_ev)
                    is_zero = True
                elif spec.model_id == "Ridge":
                    mdl_r = RidgeCrossSectionBaseline()
                    fit_info = mdl_r.fit(x_tr, y_tr, b_tr, x_va, y_va, b_va)
                    cal_p = mdl_r.predict(x_ca)
                    ev_p = mdl_r.predict(x_ev)
                else:
                    mdl_b = BoostingCrossSectionBaseline(seed=spec.seed)
                    hp_grid = (
                        [{"max_depth": 3, "learning_rate": 0.05, "n_estimators": 20, "l2_reg": 5.0}]
                        if spec.source == "synthetic_smoke"
                        else None
                    )
                    fit_info = mdl_b.fit(x_tr, y_tr, b_tr, x_va, y_va, b_va, hp_grid=hp_grid)
                    cal_p = mdl_b.predict(x_ca)
                    ev_p = mdl_b.predict(x_ev)

                cal_arr = _build_tabular_canonical_arr(cal_p, aux_ca, residual_std=y_sd)
                ev_arr = _build_tabular_canonical_arr(ev_p, aux_ev, residual_std=y_sd)
                s6.save_canonical_20key_npz(
                    npz_path,
                    cal_arr=cal_arr,
                    ev_arr=ev_arr,
                    market=mkt,
                    regime=spec.regime,
                    champion_id=spec.model_id,
                    record_id=rid,
                    precision="fp32_strict",
                )
                extra_meta = {
                    "val_rank_ic": _safe_round(fit_info.get("val_rank_ic"), 5),
                    "backend": str(fit_info.get("backend", "tabular")),
                    "selected_hp": fit_info.get("selected_hp", {}),
                    "param_count": 0 if is_zero else int(x_tr.shape[1]),
                }
            else:
                lr_grid = (1e-3,) if spec.source == "synthetic_smoke" else (5e-4, 1e-3, 2e-3)
                tr_out = train_pytorch_baseline_on_splits(
                    spec.model_id,
                    splits,
                    device=device_str,
                    d_model=int(spec.hidden_dim),
                    max_seq_len=int(spec.max_seq_len),
                    train_cfg=BaselineTrainConfig(
                        epochs=int(spec.epochs),
                        lr=1e-3,
                        weight_decay=1e-3,
                        seed=int(spec.seed),
                    ),
                    lr_grid=lr_grid,
                )
                s6.save_canonical_20key_npz(
                    npz_path,
                    cal_arr=tr_out["cal_arr"],
                    ev_arr=tr_out["ev_arr"],
                    market=mkt,
                    regime=spec.regime,
                    champion_id=spec.model_id,
                    record_id=rid,
                    precision="fp32_strict",
                )
                extra_meta = {
                    "val_rank_ic": _safe_round(tr_out.get("val_rank_ic"), 5),
                    "backend": "pytorch_strict_fp32",
                    "selected_hp": {
                        "lr": tr_out.get("selected_lr"),
                        "best_val_epoch": tr_out.get("best_val_epoch"),
                    },
                    "param_count": int(tr_out.get("param_count", 0)),
                }
        else:
            # Track B: 5 Families + 3MEM, *_apex_synthesis, & Equal-Param / Equal-Compute Ablations
            # All Track B arms route apples-to-apples through `s6.run_super_champion_trial`
            # (identical optimizer, val-checkpointing, causal train step_matured, zero host syncs!).
            apex_probe = probe_apex_synthesis_availability()
            apex_status = "not_applicable"
            run_champion_id = spec.model_id
            enable_apex_flag: bool | None = None

            is_apex_variant = spec.track == "B_apex_synthesis" or (
                spec.track == "B2_wave11_v2" and spec.model_id.endswith("_apex_synthesis")
            )
            if is_apex_variant:
                registered_in_s6 = spec.model_id in s6.EXTENDED_CHAMPION_ORDER
                if apex_probe["available"] and apex_probe["has_builder"] and registered_in_s6:
                    apex_status = (
                        "native_apex_synthesis_v2_closed_loop"
                        if spec.enable_closed_loop_noise_coupling
                        else "native_apex_synthesis_sota"
                    )
                    run_champion_id = spec.model_id
                    enable_apex_flag = True
                else:
                    if require_apex_synthesis:
                        raise ImportError(
                            f"mars_titan.models.mmarrs.apex_synthesis_sota / s6 registry "
                            f"unavailable for {spec.model_id}: {apex_probe.get('reason')}"
                        )
                    apex_status = "pending_fallback_gauge"
                    run_champion_id = _APEX_TO_FALLBACK_CHAMP[spec.model_id]
                    enable_apex_flag = False
            elif spec.ablation_kind in ("equal_param_dense", "equal_compute_depth"):
                run_champion_id = spec.parent_model_id or "F5_super_champ"
                enable_apex_flag = False
            elif spec.model_id == "F2_holonic_apex":
                apex_status = "native_holonic_apex"
                enable_apex_flag = False
            elif spec.model_id == "MARS_TITAN_OMNI_5FAM_APEX":
                apex_status = "native_omni_5fam_apex"
                enable_apex_flag = False

            with _closed_loop_noise_coupling_context(bool(spec.enable_closed_loop_noise_coupling)):
                raw_rec = s6.run_super_champion_trial(
                    champion_id=run_champion_id,
                    regime=spec.regime,
                    splits=splits,
                    bw_profile=bw_profile,
                    device_str=device_str,
                    hidden_dim=int(spec.hidden_dim),
                    epochs=int(spec.epochs),
                    seed=int(spec.seed),
                    n_trials_dsr=1,
                    jsonl_path=None,
                    npz_dir=npz_dir / mkt,
                    tabm_k=int(spec.tabm_k),
                    stop_mode="fixed",
                    min_epochs=int(spec.epochs),
                    max_epochs=int(spec.epochs),
                    enable_jepa_pretrain=False,
                    enable_negative_aware=False,
                    enable_wave7_noise_rejection=False,
                    enable_apex_synthesis=enable_apex_flag,
                    enable_interloop=(
                        False
                        if spec.ablation_kind in ("equal_param_dense", "equal_compute_depth")
                        else None
                    ),
                    backbone_layers=(
                        2 + int(spec.extra_depth_layers) if int(spec.extra_depth_layers) > 0 else 0
                    ),
                    gross_floor=float(gross_floor),
                    node_id=f"w11_{mkt.lower()}_{spec.dataset_arm}",
                    # E01 fix: include track + closed-loop flag + dataset_arm + seed + epochs so
                    # Track B and Track B2 NEVER collide on identical npz_filename!
                    record_id_prefix=(
                        f"w11_{spec.track}_{spec.model_id}_"
                        f"cln{int(bool(spec.enable_closed_loop_noise_coupling))}_"
                        f"{spec.dataset_arm}_e{int(spec.epochs)}_s{int(spec.seed)}"
                    ),
                )
            if (
                raw_rec.get("allow_tf32") is not False
                or raw_rec.get("autocast_enabled") is not False
            ):
                raise RuntimeError("Strict FP32 invariant violated in Track B!")
            if raw_rec.get("strictly_pre_2024") is not True:
                raise RuntimeError("Pre-2024 seal violated in Track B!")
            npz_path = Path(str(raw_rec["npz_path"])).resolve()
            # Estimate parameter/compute parity cleanly for ablation audit
            est_macs = int(spec.hidden_dim) ** 2 * (3 + int(spec.extra_depth_layers))
            extra_meta = {
                "val_rank_ic": _safe_round(raw_rec.get("val_rank_ic"), 5),
                "backend": "mars_titan_s6_strict_fp32",
                "resolved_champion_id": run_champion_id,
                "apex_synthesis_status": apex_status,
                "enable_closed_loop_noise_coupling": bool(spec.enable_closed_loop_noise_coupling),
                "param_count": int(raw_rec.get("n_params", 0)),
                "est_macs_per_asset": est_macs,
            }

    audited = _audit_npz_wave11(
        npz_path,
        market=mkt,
        n_trials_dsr=1,
        gross_floor=float(gross_floor),
        is_null_zero_baseline=is_zero,
    )
    s228_ablation = (
        {}
        if is_zero
        else run_s228_liquidity_amplitude_ablation(npz_path, market=mkt, gross_floor=gross_floor)
    )
    wall_s = round(time.perf_counter() - t0, 2)

    rec: dict[str, Any] = {
        "record_id": rid,
        "track": spec.track,
        "model_id": spec.model_id,
        "parent_model_id": spec.parent_model_id,
        "dataset_arm": spec.dataset_arm,
        "market": mkt,
        "regime": spec.regime,
        "source": spec.source,
        "ablation_kind": spec.ablation_kind,
        "hidden_dim": int(spec.hidden_dim),
        "epochs": int(spec.epochs),
        "seed": int(spec.seed),
        "precision": "fp32_strict",
        "allow_tf32": False,
        "autocast_enabled": False,
        "strictly_pre_2024": True,
        "dataset_sha256": str(splits.get("dataset_sha256", "")),
        "npz_filename": npz_path.name,
        "wall_s": wall_s,
        "generated_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        **extra_meta,
        **audited,
        "s228_calibration_ablation": s228_ablation,
    }
    append_record_gz(out_gz, rec)
    return _sanitize_record_for_trace(rec)


# ---------------------------------------------------------------------------
# Track C Summary & Honest Win / Tie / Loss Synthesis
# ---------------------------------------------------------------------------


def build_track_c_statistical_summary(
    records: Sequence[Mapping[str, Any]],
    *,
    npz_dir: Path,
    block_len: int = 10,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble paired block-bootstrap CIs, multiplicity DSR, matched attribution, & W/T/L."""
    dsr_map = compute_campaign_multiplicity_dsr(records, npz_dir=npz_dir)

    def _resolve_npz(rec: Mapping[str, Any]) -> Path | None:
        mkt = str(rec.get("market", "US")).upper()
        fname = str(rec.get("npz_filename") or Path(str(rec.get("npz_path", ""))).name)
        for p in (npz_dir / mkt / fname, npz_dir / fname):
            if p.is_file():
                return p
        return None

    # E03 fix: cache NPZ series per (path, market), index by unique record_id AND preserve
    # (market, arm, model_id, track) without silently clobbering Track B with Track B2, and
    # compare against ALL 12 external SOTA rivals (`TRACK_A_RIVALS` + `TRACK_A2_SOTA_2024_2026`).
    series_cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    def _get_cached_series(p: Path, mkt: str) -> dict[str, np.ndarray]:
        ck = (str(p.resolve()), mkt)
        if ck not in series_cache:
            series_cache[ck] = extract_session_eval_series(p, market=mkt)
        return series_cache[ck]

    def _paired_boot_cached(p_cand: Path, p_ref: Path, *, market: str) -> dict[str, Any]:
        _ensure_paths()
        from mars_titan.evaluation.paired_comparisons import circular_block_indices

        s_cand = _get_cached_series(p_cand, market)
        s_ref = _get_cached_series(p_ref, market)
        ref_idx_by_day = {int(d): i for i, d in enumerate(s_ref["days"].tolist())}
        c_pos: list[int] = []
        r_pos: list[int] = []
        for ci, d in enumerate(s_cand["days"].tolist()):
            ri = ref_idx_by_day.get(int(d))
            if ri is not None:
                c_pos.append(ci)
                r_pos.append(ri)
        n_days = len(c_pos)
        if n_days < 2:
            raise ValueError(
                f"Insufficient overlapping OOS sessions ({n_days}) for paired bootstrap"
            )
        ci_arr = np.asarray(c_pos, dtype=np.int64)
        ri_arr = np.asarray(r_pos, dtype=np.int64)
        eff_block = max(1, min(int(block_len), n_days))
        rng = np.random.default_rng(int(seed))
        boot_idx = circular_block_indices(rng, int(n_boot), n_days, eff_block)
        ic_c, ic_r = s_cand["rank_ic"][ci_arr], s_ref["rank_ic"][ri_arr]
        n1_c, n1_r = s_cand["net_ret_1x"][ci_arr], s_ref["net_ret_1x"][ri_arr]
        n2_c, n2_r = s_cand["net_ret_2x"][ci_arr], s_ref["net_ret_2x"][ri_arr]

        def _sum_delta(point: float, draws: np.ndarray, nd: int = 5) -> dict[str, Any]:
            lo = float(np.quantile(draws, 0.025))
            hi = float(np.quantile(draws, 0.975))
            p_pos = float(np.mean(draws <= 0.0))
            p_neg = float(np.mean(draws >= 0.0))
            p_val = min(1.0, 2.0 * min(p_pos, p_neg))
            if lo > 0.0:
                outcome, ci_label = "WIN", "WIN_CI95"
            elif hi < 0.0:
                outcome, ci_label = "LOSS", "LOSS_CI95"
            else:
                outcome, ci_label = "TIE", "INCONCLUSIVE_CI95"
            point_dir = "WIN" if point > 1e-12 else ("LOSS" if point < -1e-12 else "TIE")
            return {
                "delta": round(float(point), nd),
                "ci95_lo": round(lo, nd),
                "ci95_hi": round(hi, nd),
                "p_value": round(p_val, 4),
                "ci_outcome": outcome,
                "ci_significance": ci_label,
                "point_outcome": point_dir,
            }

        def _boot_sr(rc: np.ndarray, rr: np.ndarray) -> np.ndarray:
            c_b, r_b = rc[boot_idx], rr[boot_idx]
            sd_c, sd_r = np.std(c_b, axis=1, ddof=1), np.std(r_b, axis=1, ddof=1)
            ann = math.sqrt(252.0)
            sr_c = np.where(sd_c > 1e-12, np.mean(c_b, axis=1) / np.maximum(sd_c, 1e-12) * ann, 0.0)
            sr_r = np.where(sd_r > 1e-12, np.mean(r_b, axis=1) / np.maximum(sd_r, 1e-12) * ann, 0.0)
            return sr_c - sr_r

        d_ic = ic_c - ic_r
        d_ret1 = (n1_c - n1_r) * 1e4
        return {
            "n_aligned_sessions": n_days,
            "block_len": eff_block,
            "n_boot": int(n_boot),
            "rank_ic": _sum_delta(float(np.mean(d_ic)), d_ic[boot_idx].mean(axis=1), nd=5),
            "net_sharpe_1x": _sum_delta(
                _ann_sharpe(n1_c) - _ann_sharpe(n1_r), _boot_sr(n1_c, n1_r), nd=3
            ),
            "net_sharpe_2x": _sum_delta(
                _ann_sharpe(n2_c) - _ann_sharpe(n2_r), _boot_sr(n2_c, n2_r), nd=3
            ),
            "net_ret_1x_bps": _sum_delta(
                float(np.mean(d_ret1)), d_ret1[boot_idx].mean(axis=1), nd=3
            ),
        }

    # Index records uniquely by (market, dataset_arm, model_id, track) AND keep a canonical
    # parent/rival lookup preferring non-B2 baselines for clean parent references.
    by_full_key: dict[tuple[str, str, str, str], Mapping[str, Any]] = {}
    by_key: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for rec in records:
        mkt_k = str(rec.get("market", "US")).upper()
        arm_k = str(rec.get("dataset_arm", "v10")).lower()
        mid_k = str(rec.get("model_id", ""))
        trk_k = str(rec.get("track", ""))
        by_full_key[(mkt_k, arm_k, mid_k, trk_k)] = rec
        # Prefer Track A / A2 / B_family_parent / B_apex_synthesis as canonical reference
        if (mkt_k, arm_k, mid_k) not in by_key or trk_k != "B2_wave11_v2":
            by_key[(mkt_k, arm_k, mid_k)] = rec

    all_external_rivals: tuple[str, ...] = (
        "Zero",
        "Ridge",
        "Boosting",
        "CompactTransformer",
        "PatchTST_Lite",
        "MASTER_CrossStock",
        *TRACK_A2_SOTA_2024_2026,
    )

    paired_comparisons: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str, str, str]] = set()
    wtl_counts = {"WIN": 0, "TIE": 0, "LOSS": 0}
    point_wtl_counts = {"WIN": 0, "TIE": 0, "LOSS": 0}

    # 1. Parent vs *_apex_synthesis and Ablations, plus Track B/B2 vs ALL 12 external SOTA rivals
    for rec in records:
        mkt = str(rec.get("market", "US")).upper()
        arm = str(rec.get("dataset_arm", "v10")).lower()
        mid = str(rec.get("model_id", ""))
        trk = str(rec.get("track", ""))
        cand_rid = str(rec.get("record_id", f"{mkt}:{arm}:{mid}:{trk}"))
        p_cand = _resolve_npz(rec)
        if p_cand is None:
            continue

        ref_ids: list[str] = []
        if rec.get("parent_model_id"):
            ref_ids.append(str(rec["parent_model_id"]))
        if trk in ("B_family_parent", "B_apex_synthesis", "B2_wave11_v2"):
            for rival in all_external_rivals:
                if (mkt, arm, rival) in by_key and rival not in ref_ids:
                    ref_ids.append(rival)

        for ref_id in ref_ids:
            ref_rec = by_key.get((mkt, arm, ref_id))
            if ref_rec is None:
                continue
            ref_rid = str(ref_rec.get("record_id", f"{mkt}:{arm}:{ref_id}"))
            pair_key = (mkt, arm, cand_rid, ref_rid, trk)
            if pair_key in seen_pairs or cand_rid == ref_rid:
                continue
            seen_pairs.add(pair_key)
            p_ref = _resolve_npz(ref_rec)
            if p_ref is None:
                continue
            boot = _paired_boot_cached(p_cand, p_ref, market=mkt)
            ci_out = str(boot["rank_ic"]["ci_outcome"])
            pt_out = str(boot["rank_ic"]["point_outcome"])
            wtl_counts[ci_out] = wtl_counts.get(ci_out, 0) + 1
            point_wtl_counts[pt_out] = point_wtl_counts.get(pt_out, 0) + 1
            paired_comparisons.append(
                {
                    "market": mkt,
                    "dataset_arm": arm,
                    "candidate_track": trk,
                    "candidate_record_id": cand_rid,
                    "candidate": mid,
                    "reference_record_id": ref_rid,
                    "reference": ref_id,
                    "bootstrap": boot,
                }
            )

    # 2. Matched-universe (Dataset A) vs Expanded-universe (Dataset B) attribution
    universe_attributions: list[dict[str, Any]] = []
    seen_models = {(k[0], k[2]) for k in by_key}
    for mkt, mid in sorted(seen_models):
        rec_a = by_key.get((mkt, "v10", mid))
        rec_b = by_key.get((mkt, "v10_continuo", mid))
        if rec_a is not None and rec_b is not None:
            pa, pb = _resolve_npz(rec_a), _resolve_npz(rec_b)
            if pa is not None and pb is not None:
                attr = compute_matched_vs_expanded_universe_attribution(pa, pb, market=mkt)
                attr["model_id"] = mid
                universe_attributions.append(attr)

    summary = {
        "schema_version": "wave11_apex_vs_external_sota_summary_v1",
        "generated_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "apex_synthesis_probe": {
            k: v for k, v in probe_apex_synthesis_availability().items() if k != "module"
        },
        "total_trials": len(records),
        "bootstrap_config": {"block_len": int(block_len), "n_boot": int(n_boot), "seed": int(seed)},
        "win_tie_loss_ci95_rank_ic": wtl_counts,
        "win_tie_loss_point_rank_ic": point_wtl_counts,
        "multiplicity_dsr_by_record": dsr_map,
        "paired_comparisons": paired_comparisons,
        "matched_vs_expanded_universe_attribution": universe_attributions,
        "leaderboard": [
            {
                "record_id": r["record_id"],
                "track": r["track"],
                "market": r["market"],
                "dataset_arm": r["dataset_arm"],
                "model_id": r["model_id"],
                "oos_rank_ic": r.get("oos_rank_ic"),
                "oos_sr_1x": r.get("oos_sr_1x"),
                "oos_sr_2x": r.get("oos_sr_2x"),
                "oos_max_dd_1x": r.get("oos_max_dd_1x"),
                "oos_turnover": r.get("oos_turnover"),
                "oos_mean_gross": r.get("oos_mean_gross"),
                "gross_floor_passed": r.get("gross_floor_passed"),
                "dsr_multiplicity_adjusted": dsr_map.get(str(r["record_id"]), {}).get(
                    "dsr_multiplicity_adjusted"
                ),
            }
            for r in records
        ],
    }
    hit = _contains_forbidden_path(json.dumps(summary, sort_keys=True))
    if hit is not None:
        raise RuntimeError(f"Forbidden local path token {hit!r} leaked into Track C summary!")
    return summary


# ---------------------------------------------------------------------------
# CLI & Orchestration Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Wave-11 Apex-Synthesis vs External SOTA Rivals Strict-FP32 Benchmark"
    )
    p.add_argument(
        "--mode",
        choices=("orchestrator", "single_trial", "summarize"),
        default="orchestrator",
    )
    p.add_argument("--smoke", action="store_true", help="Run fast deterministic CPU FP32 smoke")
    p.add_argument("--tracks", default="A,B,C", help="Comma-separated tracks: A,A2,B,B2,C")
    p.add_argument("--markets", default="US,CN", help="Comma-separated markets: US,CN")
    p.add_argument(
        "--dataset-arms",
        default="v10",
        help="Comma-separated dataset arms: v10 (Dataset A), v10_continuo (Dataset B)",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--hardware-target", default="cpu")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gross-floor", type=float, default=MIN_GROSS_EXPOSURE_FLOOR)
    p.add_argument("--bootstrap-block-len", type=int, default=10)
    p.add_argument("--bootstrap-replicates", type=int, default=1000)
    p.add_argument("--require-apex-synthesis", action="store_true")
    p.add_argument(
        "--trial-timeout-seconds",
        type=int,
        default=1800,
        help="Per-trial watchdog timeout in seconds (0 disables; default 1800s)",
    )
    p.add_argument("--in-process", action="store_true", help="Run trials in-process (CPU smoke)")
    p.add_argument("--trial-spec-json", default="")
    p.add_argument("--multiyear-panel-dir", default="")
    p.add_argument("--full-d3-dir", default="")
    p.add_argument("--external-multimodal-dir", default="")
    p.add_argument("--dataset-modern-dir", default="")
    p.add_argument("--dataset-continuous-dir", default="")
    p.add_argument(
        "--out-gz",
        default=str(REPO_ROOT / "artifacts" / "wave11_sota" / "wave11_sota_results.jsonl.gz"),
    )
    p.add_argument(
        "--npz-dir",
        default=str(REPO_ROOT / "artifacts" / "wave11_sota" / "npz"),
    )
    p.add_argument(
        "--summary-json",
        default=str(REPO_ROOT / "artifacts" / "wave11_sota" / "wave11_track_c_summary.json"),
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ns = parse_args(argv)
    if float(ns.gross_floor) < MIN_GROSS_EXPOSURE_FLOOR:
        raise ValueError(
            f"--gross-floor must be >= {MIN_GROSS_EXPOSURE_FLOOR} (anti-cash-hiding lock)"
        )

    out_gz = Path(ns.out_gz)
    npz_dir = Path(ns.npz_dir)
    summary_json = Path(ns.summary_json)
    panel_dir = Path(ns.multiyear_panel_dir) if str(ns.multiyear_panel_dir).strip() else None
    d3_dir = Path(ns.full_d3_dir) if str(ns.full_d3_dir).strip() else None
    ext_dir = Path(ns.external_multimodal_dir) if str(ns.external_multimodal_dir).strip() else None
    mod_dir = Path(ns.dataset_modern_dir) if str(ns.dataset_modern_dir).strip() else None
    cont_dir = Path(ns.dataset_continuous_dir) if str(ns.dataset_continuous_dir).strip() else None

    if ns.mode == "single_trial":
        if not str(ns.trial_spec_json).strip():
            raise ValueError("--trial-spec-json required in single_trial mode")
        spec = Wave11TrialSpec(**json.loads(ns.trial_spec_json))
        timeout_s = max(0, int(ns.trial_timeout_seconds))
        if timeout_s > 0:
            faulthandler.dump_traceback_later(timeout_s, exit=True)
        try:
            run_single_wave11_trial(
                spec,
                device_str=ns.device,
                hardware_target=ns.hardware_target,
                multiyear_panel_dir=panel_dir,
                full_d3_dir=d3_dir,
                external_multimodal_dir=ext_dir,
                dataset_modern_dir=mod_dir,
                dataset_continuous_dir=cont_dir,
                out_gz=out_gz,
                npz_dir=npz_dir,
                gross_floor=float(ns.gross_floor),
                require_apex_synthesis=bool(ns.require_apex_synthesis),
            )
        finally:
            if timeout_s > 0:
                faulthandler.cancel_dump_traceback_later()
        return 0

    if ns.mode == "summarize":
        done = list(load_done_gz(out_gz).values())
        summary = build_track_c_statistical_summary(
            done,
            npz_dir=npz_dir,
            block_len=int(ns.bootstrap_block_len),
            n_boot=int(ns.bootstrap_replicates),
            seed=int(ns.seed),
        )
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        return 0

    # Orchestrator (or --smoke)
    tracks = [t.strip().upper() for t in str(ns.tracks).split(",") if t.strip()]
    markets = (
        ["US"]
        if ns.smoke and ns.markets == "US,CN"
        else [m.strip().upper() for m in str(ns.markets).split(",") if m.strip()]
    )
    arms = (
        ["v10", "v10_continuo"]
        if ns.smoke and ns.dataset_arms == "v10"
        else [a.strip().lower() for a in str(ns.dataset_arms).split(",") if a.strip()]
    )
    specs = build_wave11_campaign_specs(
        markets=markets,
        dataset_arms=arms,
        tracks=tracks,
        hidden_dim=int(ns.hidden_dim),
        epochs=int(ns.epochs),
        seed=int(ns.seed),
        source="synthetic_smoke" if ns.smoke else "multiyear_2023",
        smoke=bool(ns.smoke),
    )

    run_inline = bool(ns.smoke or ns.in_process or ns.device == "cpu")
    for spec in specs:
        rid = wave11_record_id(spec)
        if rid in load_done_gz(out_gz):
            print(
                f"[W11][RESUME-SKIP] {spec.market}/{spec.dataset_arm}/{spec.model_id}",
                flush=True,
            )
            continue
        if run_inline:
            rec = run_single_wave11_trial(
                spec,
                device_str="cpu" if ns.smoke else ns.device,
                hardware_target="cpu" if ns.smoke else ns.hardware_target,
                multiyear_panel_dir=panel_dir,
                full_d3_dir=d3_dir,
                external_multimodal_dir=ext_dir,
                dataset_modern_dir=mod_dir,
                dataset_continuous_dir=cont_dir,
                out_gz=out_gz,
                npz_dir=npz_dir,
                gross_floor=float(ns.gross_floor),
                require_apex_synthesis=bool(ns.require_apex_synthesis),
            )
            print(
                f"[W11][DONE] {rec['market']}/{rec['dataset_arm']}/{rec['model_id']} "
                f"IC={rec['oos_rank_ic']} SR1x={rec['oos_sr_1x']} SR2x={rec['oos_sr_2x']} "
                f"gross={rec['oos_mean_gross']}",
                flush=True,
            )
        else:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--mode",
                "single_trial",
                "--trial-spec-json",
                json.dumps(dataclasses.asdict(spec), sort_keys=True),
                "--device",
                ns.device,
                "--hardware-target",
                ns.hardware_target,
                "--out-gz",
                str(out_gz),
                "--npz-dir",
                str(npz_dir),
                "--gross-floor",
                str(ns.gross_floor),
            ]
            if ns.require_apex_synthesis:
                cmd.append("--require-apex-synthesis")
            for flag, val in (
                ("--multiyear-panel-dir", ns.multiyear_panel_dir),
                ("--full-d3-dir", ns.full_d3_dir),
                ("--external-multimodal-dir", ns.external_multimodal_dir),
                ("--dataset-modern-dir", ns.dataset_modern_dir),
                ("--dataset-continuous-dir", ns.dataset_continuous_dir),
            ):
                if str(val).strip():
                    cmd.extend([flag, str(val)])
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{REPO_SRC}:{SCRIPTS_DIR}" + (
                f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
            )
            # Bare-metal anti-spin-lock & Inductor cache discipline for child GPU workers
            env.setdefault("OMP_NUM_THREADS", "1")
            env.setdefault("OPENBLAS_NUM_THREADS", "1")
            env.setdefault("MKL_NUM_THREADS", "1")
            env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
            env.setdefault("CUDA_MODULE_LOADING", "LAZY")
            env.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
            env.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
            if int(ns.trial_timeout_seconds) > 0:
                cmd.extend(["--trial-timeout-seconds", str(int(ns.trial_timeout_seconds))])
            timeout_arg = (
                int(ns.trial_timeout_seconds) + 60 if int(ns.trial_timeout_seconds) > 0 else None
            )
            last_rc = 0
            for attempt in range(2):
                try:
                    proc = subprocess.run(cmd, env=env, check=False, timeout=timeout_arg)
                    last_rc = int(proc.returncode)
                except subprocess.TimeoutExpired:
                    last_rc = 124
                if last_rc == 0:
                    break
                if attempt == 0:
                    print(
                        f"[W11][RETRY] {spec.market}/{spec.dataset_arm}/{spec.model_id} "
                        f"attempt=1 failed (exit={last_rc}); retrying once cleanly...",
                        flush=True,
                    )
            if last_rc != 0:
                raise RuntimeError(
                    f"Wave-11 child process failed for {spec.model_id}: exit={last_rc}"
                )

    if "C" in tracks:
        done = list(load_done_gz(out_gz).values())
        summary = build_track_c_statistical_summary(
            done,
            npz_dir=npz_dir,
            block_len=int(ns.bootstrap_block_len),
            n_boot=int(ns.bootstrap_replicates),
            seed=int(ns.seed),
        )
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        print(
            f"[W11][TRACK-C] trials={summary['total_trials']} "
            f"CI95_W/T/L={summary['win_tie_loss_ci95_rank_ic']} "
            f"Point_W/T/L={summary['win_tie_loss_point_rank_ic']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

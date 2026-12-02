#!/usr/bin/env python3
"""Canonical V13 Master 38+ Metrics & 9-Robustness-Protocol Institutional Auditor (Strict FP32).

Strictly post-hoc, CPU-friendly (zero GPU contention), zero-leakage institutional evaluator for
MARS-TITAN V13 (`campaign_v13` + `rivals_v13`) across all 4 market-arms
(`CN/US x moderno/continuo`):

1. Auto-discovers immutable pre-alignment V13 NPZs (`campaign_v13` + `rivals_v13/runs/npz`) with
   fail-closed `< 2024-01-01` (`day < 19723`) seal validation on BOTH `cal` and `eval`, and a
   complete `alignment_manifest` (zero silent drops).
2. Re-aligns EVERY non-Zero model and rival identically on CPU via the fixed, strictly `cal`-only
   `ParetoConformalPostTrainingAligner` (pre-PID static Platt/native probability selection +
   calibrated vol-scale fallback when `q_beta == 0.0`, zero `eval` leakage, zero crossings).
3. Builds strictly `cal`-fitted `MARS_TITAN_GRAND_V13_ENSEMBLE` & `MARS_TITAN_GRAND_V13_RAW_ENS`
   via `GPAlphaDecayEnsembleStacker` (MARS-TITAN models only, zero external rivals).
4. Evaluates ALL 44 institutional metrics (Point, Classification, Calibration/Uncertainty incl.
   causal EWMA VaR05 Kupiec + Christoffersen, Cross-Sectional Alpha, Economics/Risk) + SOTA
   Dominance Scoreboard + HAC Diebold-Mariano significance tests.
5. Executes ALL 9 Robustness Protocols:
   (1) Walk-Forward Analysis (Q1..Q4),
   (2) Out-of-Sample Evaluation (44 metrics + DM HAC),
   (3) Cross-Market & Multi-Arm Generalization (`CN/US x moderno/continuo`),
   (4) Regime Robustness (Bull / Bear / HighVol / LowVol),
   (5) Stress Testing (Worst-5% Crash & Top-5% Vol-Shock Days),
   (6) Cost Sensitivity (0.5x..5.0x + breakeven mult & bps),
   (7) Ablation Testing (architectural variations + `--ablate-blocks` `__NO_<block>` discovery),
   (8) Seed Stability (v13 multi-seed `s42/s101/s7` discovery),
   (9) REAL Data Perturbation — BOTH output perturbation AND true input-`X` feature perturbation
       (`X + Gaussian noise` + random feature dropout via strict-FP32 checkpoint forward pass).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import gzip
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mars_titan.calibration import pareto_conformal_alignment_v12 as _pca_mod  # noqa: E402
from mars_titan.calibration.pareto_conformal_alignment_v12 import (  # noqa: E402
    GPAlphaDecayEnsembleStacker,
    ParetoConformalPostTrainingAligner,
)
from mars_titan.evaluation.granular_evaluator import (  # noqa: E402
    QUANTILE_LEVEL_ATOL,
    reorder_quantiles_to_canonical,
    validate_bool_mask,
    validate_quantile_levels,
)
from mars_titan.evaluation.granular_evaluator import (  # noqa: E402
    QUANTILE_LEVELS_9 as CANONICAL_QUANTILE_LEVELS_9,
)
from mars_titan.evaluation.master_38metrics_robustness_audit_v12 import (  # noqa: E402
    SEALED_HOLDOUT_EPOCH_DAY,
    _compute_session_portfolio_series,
    _parse_scalar_int,
    audit_model_full_38metrics_and_robustness,
    build_sota_dominance_scoreboard,
    diebold_mariano_hac,
    summarize_seed_stability,
)

DEFAULT_CAMPAIGN_ROOT = Path("/home/gpic/.local/state/mars-titan/campaign_v13")
DEFAULT_RIVALS_ROOT = Path("/home/gpic/.local/state/mars-titan/rivals_v13/runs/npz")
DEFAULT_DATA_ROOT = Path("/home/gpic/.local/state/mars-titan/dataset_v14_complete")
DEFAULT_EXCLUDE_TOKENS: tuple[str, ...] = ("smoke", "dryrun", "dry_run", "cpu_checks")
VALID_MARKETS: tuple[str, ...] = ("CN", "US", "CRYPTO")
VALID_ARMS: tuple[str, ...] = ("moderno", "continuo", "window_2020_2023")

REQUIRED_44_METRICS: tuple[str, ...] = (
    # Group A: Point Error (6)
    "session_mae",
    "pooled_mae",
    "rmse",
    "mse",
    "oos_r2",
    "mase",
    # Group B: Classification & Calibration (11)
    "directional_accuracy",
    "precision",
    "recall",
    "f1_score",
    "macro_f1",
    "balanced_accuracy",
    "mcc",
    "auc_roc",
    "log_loss",
    "brier_score",
    "ece",
    # Group C: Cross-Sectional Alpha (4)
    "rank_ic",
    "icir",
    "neutralized_ic",
    "top_quintile_spread_bps",
    # Group D: Economics & Risk (14)
    "sharpe_1x",
    "sharpe_2x",
    "sharpe_3x",
    "max_drawdown",
    "cagr",
    "sortino",
    "win_rate",
    "expectancy_bps",
    "calmar",
    "profit_factor",
    "turnover",
    "net_return_ann",
    "jensens_alpha_ann",
    "cvar_95",
    # Group E: Uncertainty & Tail Backtesting (10 -> 45 total >= 44 required)
    "crps",
    "pinball_mean",
    "pinaw_80",
    "pinaw_90",
    "picp_80",
    "picp_90",
    "var05_rate",
    "var05_kupiec_p",
    "var05_christoffersen_p",
    "var05_cc_p",
)

_SEED_RE = re.compile(r"(?:__|_)(s(\d+))(?:__|_|$)")
_NO_BLOCK_RE = re.compile(r"__NO_([A-Za-z0-9_.-]+?)(?:__|$)")
_ARM_WIN2020_RE = re.compile(r"(?:__|_)((?:v14_)?window_2020_2023)(?:__|_|$)")
_ARM_MODERN_RE = re.compile(
    r"(?:__|_)((?:v13_)?moderno(?:_2000)?|v10_modern_2000|(?:v14_)?crypto_24x7)(?:__|_|$)"
)
_ARM_CONT_RE = re.compile(r"(?:__|_)((?:v13_)?continuo(?:_1926)?|v10_continuo_1926)(?:__|_|$)")


@dataclass(frozen=True)
class DiscoveredRun:
    """Metadata for one discovered pre-alignment V13 NPZ."""

    path: Path
    group: str  # "MARS_TITAN_MODEL" | "EXTERNAL_SOTA_RIVAL"
    market: str  # "CN" | "US"
    arm: str  # "moderno" | "continuo"
    model_id: str
    base_model_id: str
    family: str
    seed: int
    ablated_block: str | None
    source_tag: str
    source_dir: str
    temporal_disclosure: str | None = None
    is_legacy_v10: bool = False


def _detect_market(path: Path) -> str | None:
    parts_up = [p.upper() for p in path.parts]
    for mkt in VALID_MARKETS:
        if mkt in parts_up:
            return mkt
    stem_up = path.stem.upper()
    for mkt in VALID_MARKETS:
        if f"__{mkt}__" in stem_up or f"_{mkt}_" in stem_up:
            return mkt
    return None


def _detect_arm(stem: str) -> tuple[str | None, bool]:
    """Parse canonical arm from designated producer token(s); reject conflicting multi-arm tags."""
    tokens = [t.lower() for t in stem.split("__") if t]
    exact_map: dict[str, tuple[str, bool]] = {
        "window_2020_2023": ("window_2020_2023", False),
        "v14_window_2020_2023": ("window_2020_2023", False),
        "moderno": ("moderno", False),
        "v13_moderno_2000": ("moderno", False),
        "moderno_2000": ("moderno", False),
        "v10_modern_2000": ("moderno", True),
        "crypto_24x7": ("moderno", False),
        "v14_crypto_24x7": ("moderno", False),
        "continuo": ("continuo", False),
        "v13_continuo_1926": ("continuo", False),
        "continuo_1926": ("continuo", False),
        "v10_continuo_1926": ("continuo", True),
    }
    # Check BOTH exact `__`-separated tokens AND legacy regex matches BEFORE returning so
    # conflicting stems like `legacy_US_moderno__s42__window_2020_2023` fail closed!
    matched: list[tuple[int, str, bool]] = []
    for idx, tok in enumerate(tokens):
        if tok in exact_map:
            arm_c, is_v10 = exact_map[tok]
            matched.append((idx, arm_c, is_v10))
    hits: list[tuple[str, bool]] = []
    if _ARM_WIN2020_RE.search(stem):
        hits.append(("window_2020_2023", False))
    if _ARM_MODERN_RE.search(stem):
        hits.append(("moderno", "v10_modern_2000" in stem))
    if _ARM_CONT_RE.search(stem):
        hits.append(("continuo", "v10_continuo_1926" in stem))
    all_distinct = {m[1] for m in matched} | {h[0] for h in hits}
    if len(all_distinct) > 1:
        raise ValueError(
            f"Conflicting dataset arm identities {sorted(all_distinct)} in stem {stem!r} "
            "(fail-closed: tag cannot override designated arm field)"
        )
    if matched:
        # For `RIVAL__<rival>__<arm>__s<seed>[__<tag>]`, verify designated field is not a tag only
        if tokens and tokens[0] == "rival" and len(tokens) >= 3:
            desig = tokens[2]
            if desig in exact_map:
                return exact_map[desig]
            if len(tokens) >= 4 and tokens[3] in exact_map:
                return exact_map[tokens[3]]
        return matched[0][1], any(m[2] for m in matched)
    return hits[0] if hits else (None, False)


def _detect_seed(stem: str) -> int:
    matches = list(_SEED_RE.finditer(stem))
    if matches:
        return int(matches[-1].group(2))
    return 42


def _parse_campaign_stem(stem: str) -> tuple[str, str, str | None]:
    """Return `(family, base_model_id, ablated_block)` from a `campaign_v13` NPZ stem."""
    m_blk = _NO_BLOCK_RE.search(stem)
    ablated_block = m_blk.group(1) if m_blk else None

    tokens = stem.split("__")
    head = tokens[0].lower()

    if head in ("v12_5", "v12_6", "v12_7"):
        family = head.upper()
        tag = tokens[1] if len(tokens) > 1 else stem
        if head == "v12_5" and len(tokens) > 2 and tokens[2] not in VALID_MARKETS:
            # e.g. v12_5__V12_5_BASE_NO_INNOV__S_17M__CN__moderno__jepa0__s42
            size_tok = tokens[2]
            base = f"{tag}__{size_tok}" if tag.startswith("V12_5") else f"V12_5_{tag}__{size_tok}"
        elif head == "v12_6":
            base = tag if tag.startswith("V12_6") else f"V12_6_{tag}"
        else:
            base = tag if tag.startswith("V12_7") else f"V12_7_{tag}"
    elif head in ("f1", "f2", "f3", "f4", "f5", "dgx"):
        # e.g. f5__F5_apex_synthesis__LR_SPEC__CN__moderno__s42__CN_2013__...
        # or   f1__F1_apex_synthesis__CN__moderno__s42__...
        name_parts: list[str] = []
        for tok in tokens[1:]:
            if tok.upper() in VALID_MARKETS:
                break
            if tok in VALID_ARMS or tok.startswith(("v14_", "v13_", "v10_", "crypto_24x7")):
                break
            if re.fullmatch(r"s\d+", tok):
                break
            name_parts.append(tok)
        raw_name = "__".join(name_parts) if name_parts else (tokens[1] if len(tokens) > 1 else stem)
        base = raw_name
        pref = raw_name.split("_", 1)[0].upper()
        if pref in ("F1", "F2", "F3", "F4", "F5", "3MEM"):
            family = pref
        elif "OMNI" in raw_name.upper():
            family = "OMNI"
        elif pref == "MARS":
            family = "OMNI"
        else:
            family = head.upper()
    else:
        family = "OTHER"
        base = tokens[0]

    # Strip `__NO_<block>` from base_model_id so block ablations map cleanly to their champion
    if ablated_block is not None:
        base_clean = re.sub(rf"__NO_{re.escape(ablated_block)}(?=$|__)", "", base)
        return family, base_clean, ablated_block
    return family, base, None


def _source_tag_for(path: Path, root: Path) -> str:
    try:
        rel = path.relative_to(root)
        parts = rel.parts
        if len(parts) >= 2 and parts[0] == "runs":
            return f"runs/{parts[1]}"
        if len(parts) >= 2 and parts[0] == "timing_ab_v127":
            return f"{parts[0]}/{parts[1]}"
        return parts[0] if parts else root.name
    except ValueError:
        return path.parent.name


def _source_priority(source_tag: str) -> tuple[int, str]:
    # Official campaign runs get highest priority (0), then base/ensayos (1), then timing_ab (2)
    if source_tag.startswith("runs/"):
        return (0, source_tag)
    if source_tag.startswith("timing_ab"):
        return (2, source_tag)
    return (1, source_tag)


def discover_v13_npzs(
    *,
    campaign_dirs: Sequence[Path],
    rivals_root: Path | None = None,
    markets: Sequence[str] = VALID_MARKETS,
    arms: Sequence[str] = VALID_ARMS,
    exclude_tokens: Sequence[str] = DEFAULT_EXCLUDE_TOKENS,
    include_legacy_v10: bool = False,
    require_existing_dirs: bool = True,
) -> dict[tuple[str, str], dict[str, list[DiscoveredRun]]]:
    """Auto-discover immutable pre-alignment V13 NPZs grouped by `(market, arm)`."""
    mkt_set = {m.strip().upper() for m in markets if str(m).strip()}
    arm_set = {a.strip().lower() for a in arms if str(a).strip()}
    bad_mkts = sorted(mkt_set - set(VALID_MARKETS))
    if bad_mkts:
        raise ValueError(
            f"Unrecognized market(s) {bad_mkts}; valid markets are {VALID_MARKETS} (fail-closed)"
        )
    bad_arms = sorted(arm_set - set(VALID_ARMS))
    if bad_arms:
        raise ValueError(
            f"Unrecognized arm(s) {bad_arms}; valid arms are {VALID_ARMS} (fail-closed)"
        )
    if not mkt_set or not arm_set:
        raise ValueError("discover_v13_npzs requires at least one market and one arm (fail-closed)")
    excl_low = tuple(t.lower() for t in exclude_tokens if t)

    grouped: dict[tuple[str, str], dict[str, list[DiscoveredRun]]] = {
        (m, a): {"ours": [], "rivals": []} for m in VALID_MARKETS for a in VALID_ARMS
    }

    # 1. Discover campaign_v13 MARS-TITAN pre-alignment NPZs
    raw_ours: list[tuple[tuple[int, str], DiscoveredRun]] = []
    seen_paths: set[Path] = set()
    for c_root in campaign_dirs:
        if not c_root.is_dir():
            if require_existing_dirs:
                raise FileNotFoundError(
                    f"Explicitly supplied campaign root does not exist: {c_root} (fail-closed)"
                )
            continue
        for fp in sorted(c_root.rglob("*.npz")):
            fp_res = fp.resolve()
            if fp_res in seen_paths:
                continue
            seen_paths.add(fp_res)
            low_str = str(fp).lower()
            if "holdout_2024" in low_str or "holdout" in low_str:
                continue
            if fp.name.endswith("__posttrain_aligned.npz"):
                continue
            if any(tok in low_str for tok in excl_low):
                continue
            if fp.name.startswith("RIVAL__"):
                continue
            mkt = _detect_market(fp)
            arm, is_v10 = _detect_arm(fp.stem)
            if mkt not in mkt_set or arm not in arm_set:
                continue
            if is_v10 and not include_legacy_v10:
                continue
            family, base_id, ab_blk = _parse_campaign_stem(fp.stem)
            seed = _detect_seed(fp.stem)
            src_tag = _source_tag_for(fp, c_root)
            model_id = (
                f"{base_id}__NO_{ab_blk}__s{seed}" if ab_blk is not None else f"{base_id}__s{seed}"
            )
            run = DiscoveredRun(
                path=fp,
                group="MARS_TITAN_MODEL",
                market=mkt,
                arm=arm,
                model_id=model_id,
                base_model_id=base_id,
                family=family,
                seed=seed,
                ablated_block=ab_blk,
                source_tag=src_tag,
                source_dir=str(fp.parent),
                is_legacy_v10=is_v10,
            )
            raw_ours.append((_source_priority(src_tag), run))

    # Deterministic priority sorting + collision disambiguation (ZERO silent drops!)
    raw_ours.sort(
        key=lambda item: (item[0], item[1].market, item[1].arm, item[1].model_id, str(item[1].path))
    )
    used_ids: dict[tuple[str, str], set[str]] = defaultdict(set)
    for _, run in raw_ours:
        key = (run.market, run.arm)
        mid = run.model_id
        if mid in used_ids[key]:
            slug = re.sub(r"[^A-Za-z0-9_]+", "_", run.source_tag).strip("_")
            cand = f"{mid}__{slug}"
            idx = 2
            while cand in used_ids[key]:
                cand = f"{mid}__{slug}_{idx}"
                idx += 1
            mid = cand
            run = DiscoveredRun(
                path=run.path,
                group=run.group,
                market=run.market,
                arm=run.arm,
                model_id=mid,
                base_model_id=run.base_model_id,
                family=run.family,
                seed=run.seed,
                ablated_block=run.ablated_block,
                source_tag=run.source_tag,
                source_dir=run.source_dir,
                temporal_disclosure=run.temporal_disclosure,
                is_legacy_v10=run.is_legacy_v10,
            )
        used_ids[key].add(mid)
        grouped[key]["ours"].append(run)

    # 2. Discover rivals_v13 pre-alignment NPZs
    if rivals_root is not None and rivals_root.is_dir():
        for fp in sorted(rivals_root.rglob("RIVAL__*.npz")):
            low_str = str(fp).lower()
            if "holdout" in low_str or fp.name.endswith("__posttrain_aligned.npz"):
                continue
            if any(tok in low_str for tok in excl_low):
                continue
            mkt = _detect_market(fp)
            arm, is_v10 = _detect_arm(fp.stem)
            if mkt not in mkt_set or arm not in arm_set or is_v10:
                continue
            tokens = fp.stem.split("__")
            rival_name = tokens[1] if len(tokens) > 1 else fp.stem
            seed = _detect_seed(fp.stem)
            disclosure = (
                "Kronos foundation model pre-trained through 2024-06 (temporal disclosure)"
                if "kronos" in rival_name.lower()
                else None
            )
            key = (mkt, arm)
            mid = rival_name if seed == 42 else f"{rival_name}__s{seed}"
            if mid in used_ids[key]:
                base_mid = f"{rival_name}__s{seed}"
                cand = base_mid
                idx = 2
                while cand in used_ids[key]:
                    cand = f"{base_mid}_{idx}"
                    idx += 1
                mid = cand
            used_ids[key].add(mid)
            grouped[key]["rivals"].append(
                DiscoveredRun(
                    path=fp,
                    group="EXTERNAL_SOTA_RIVAL",
                    market=mkt,
                    arm=arm,
                    model_id=mid,
                    base_model_id=rival_name,
                    family="RIVAL",
                    seed=seed,
                    ablated_block=None,
                    source_tag="rivals_v13",
                    source_dir=str(fp.parent),
                    temporal_disclosure=disclosure,
                )
            )

    return {k: v for k, v in grouped.items() if k[0] in mkt_set and k[1] in arm_set}


def _filter_split_target_valid(arr: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Filter optional `target_valid` bool mask on V14 NPZ splits (exact no-op on v13 NPZs).

    P0-2: used ONLY on the past `cal` split before fitting the POST aligner (every cal label is
    matured before the first eval decision). NEVER applied to `ev`: dropping eval rows by the
    `t+1`-dependent mask before alignment/centering/weighting is lookahead.
    """
    tv = arr.get("target_valid")
    if tv is None:
        return arr
    # P1-C1: NEVER launder a structurally invalid cal panel before validation!
    if validate_panel_structure(arr, label="cal_filter"):
        return arr
    tv_b = np.asarray(tv, dtype=bool).reshape(-1)
    bounds = np.asarray(arr["bounds"], dtype=np.int64)
    n_tot = int(arr["pred"].shape[0])
    if tv_b.shape[0] != n_tot or bool(tv_b.all()):
        return arr
    sel_parts: list[np.ndarray] = []
    new_b: list[tuple[int, int]] = []
    off = 0
    for lo, hi in bounds:
        idx_s = np.nonzero(tv_b[int(lo) : int(hi)])[0] + int(lo)
        if idx_s.size >= 2:
            sel_parts.append(idx_s)
            new_b.append((off, off + int(idx_s.size)))
            off += int(idx_s.size)
    idx = np.concatenate(sel_parts) if sel_parts else np.zeros(0, dtype=np.int64)
    out: dict[str, np.ndarray] = {}
    for k, v in arr.items():
        if k == "bounds":
            out[k] = np.asarray(new_b, dtype=np.int64).reshape(-1, 2)
        elif (
            k != "quantile_levels"
            and isinstance(v, np.ndarray)
            and v.ndim >= 1
            and int(v.shape[0]) == n_tot
        ):
            out[k] = v[idx]
        else:
            out[k] = v
    return out


def load_and_verify_sealed_npz(
    npz_path: Path,
    *,
    require_quantile_levels: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Load `(cal, ev)` dicts from an NPZ with fail-closed `< 2024` seal check on BOTH splits.

    P0-1: a stored top-level `quantile_levels` grid is validated fail-closed against the canonical
    `QUANTILE_LEVELS_9` (returned in `meta["quantile_levels"]`, never injected into the split
    dicts fed to the aligner). P0-2: `ev` keeps EVERY decision-time row (unresolved labels are
    set to NaN in `y` and flagged by `target_valid`). P0-3: raw producer-side non-finite counts
    are measured BEFORE any filtering or sanitization and include producer `*_raw_nan_count`.
    """
    with np.load(str(npz_path), allow_pickle=False) as z:
        cal = {k[4:]: np.asarray(z[k]) for k in z.files if k.startswith("cal_")}
        ev = {k[3:]: np.asarray(z[k]) for k in z.files if k.startswith("ev_")}
        q_levels_top = (
            np.asarray(z["quantile_levels"], dtype=np.float64)
            if "quantile_levels" in z.files
            else None
        )
    ql_cal = cal.pop("quantile_levels", None)
    ql_ev = ev.pop("quantile_levels", None)
    # P0-1: validate every present split/global grid independently; NEVER apply cal_quantile_levels
    # to ev_q (or vice versa) when global quantile_levels is absent!
    q_top_v = (
        validate_quantile_levels(q_levels_top, context=f"{npz_path} quantile_levels")
        if q_levels_top is not None
        else None
    )
    q_cal_v = (
        validate_quantile_levels(ql_cal, context=f"{npz_path} cal_quantile_levels")
        if ql_cal is not None
        else None
    )
    q_ev_v = (
        validate_quantile_levels(ql_ev, context=f"{npz_path} ev_quantile_levels")
        if ql_ev is not None
        else None
    )
    if q_top_v is not None and q_cal_v is not None:
        if not np.allclose(q_top_v, q_cal_v, rtol=0.0, atol=QUANTILE_LEVEL_ATOL):
            raise ValueError(
                f"{npz_path}: inconsistent quantile_levels vs cal_quantile_levels (fail-closed)"
            )
    if q_top_v is not None and q_ev_v is not None:
        if not np.allclose(q_top_v, q_ev_v, rtol=0.0, atol=QUANTILE_LEVEL_ATOL):
            raise ValueError(
                f"{npz_path}: inconsistent quantile_levels vs ev_quantile_levels (fail-closed)"
            )
    cal_q_levels = q_cal_v if q_cal_v is not None else q_top_v
    ev_q_levels = q_ev_v if q_ev_v is not None else q_top_v
    prod_nan_cal = (
        _parse_scalar_int(cal.pop("raw_nan_count"), name=f"{npz_path}:cal_raw_nan_count")
        if "raw_nan_count" in cal
        else 0
    )
    prod_nan_ev = (
        _parse_scalar_int(ev.pop("raw_nan_count"), name=f"{npz_path}:ev_raw_nan_count")
        if "raw_nan_count" in ev
        else 0
    )

    if "day" not in ev or "bounds" not in ev or "pred" not in ev or "y" not in ev:
        raise ValueError(f"Missing canonical ev_* arrays in {npz_path}")
    if "day" not in cal or "bounds" not in cal or "pred" not in cal or "y" not in cal:
        raise ValueError(f"Missing canonical cal_* arrays in {npz_path}")

    from mars_titan.models.mmarrs.pareto_v12_sota import coerce_strict_pre2024_epoch_days

    cal_days = coerce_strict_pre2024_epoch_days(
        cal["day"],
        day_limit=SEALED_HOLDOUT_EPOCH_DAY,
        exc_cls=ValueError,
        context=f"SEALED 2024 {npz_path}:cal_day",
    )
    ev_days = coerce_strict_pre2024_epoch_days(
        ev["day"],
        day_limit=SEALED_HOLDOUT_EPOCH_DAY,
        exc_cls=ValueError,
        context=f"SEALED 2024 {npz_path}:ev_day",
    )
    cal["day"] = cal_days
    ev["day"] = ev_days
    max_cal_day = int(np.max(cal_days)) if cal_days.size else -1
    max_ev_day = int(np.max(ev_days)) if ev_days.size else -1
    if max_cal_day >= SEALED_HOLDOUT_EPOCH_DAY or max_ev_day >= SEALED_HOLDOUT_EPOCH_DAY:
        raise ValueError(
            f"SEALED 2024+ HOLDOUT VIOLATION in {npz_path}: "
            f"max_cal_day={max_cal_day}, max_ev_day={max_ev_day} >= {SEALED_HOLDOUT_EPOCH_DAY}"
        )

    for split_name, split, sp_levels in (("cal", cal, cal_q_levels), ("ev", ev, ev_q_levels)):
        if "q" in split and sp_levels is None and require_quantile_levels:
            raise ValueError(
                f"{npz_path}: {split_name}_q present without {split_name} quantile_levels metadata "
                "(fail-closed P0-1)"
            )
        if sp_levels is not None:
            if "q" in split:
                q_arr = np.asarray(split["q"])
                if q_arr.ndim != 2 or int(q_arr.shape[1]) != len(sp_levels):
                    raise ValueError(
                        f"{npz_path}: {split_name}_q shape {q_arr.shape} != "
                        f"declared grid {sp_levels}"
                    )
                if not np.allclose(
                    sp_levels, CANONICAL_QUANTILE_LEVELS_9, rtol=0.0, atol=QUANTILE_LEVEL_ATOL
                ):
                    split["q"] = reorder_quantiles_to_canonical(
                        q_arr, sp_levels, context=f"{npz_path} {split_name}_q"
                    ).astype(q_arr.dtype, copy=False)
            split["quantile_levels"] = np.asarray(CANONICAL_QUANTILE_LEVELS_9, dtype=np.float64)
    # Never borrow cal_quantile_levels to mark an undeclared ev_q split as declared!
    q_levels = ev_q_levels

    def _raw_nonfinite(split: Mapping[str, np.ndarray]) -> int:
        tv_m = (
            np.asarray(split["target_valid"], dtype=bool).reshape(-1)
            if "target_valid" in split
            else np.ones(int(np.asarray(split["y"]).shape[0]), dtype=bool)
        )
        y_a = np.asarray(split["y"], dtype=np.float64).reshape(-1)
        n_bad = int(np.sum(~np.isfinite(np.asarray(split["pred"], dtype=np.float64))))
        if tv_m.shape[0] == y_a.shape[0]:
            n_bad += int(np.sum(~np.isfinite(y_a[tv_m])))
        else:
            n_bad += int(np.sum(~np.isfinite(y_a)))
        if "q" in split:
            n_bad += int(np.sum(~np.isfinite(np.asarray(split["q"], dtype=np.float64))))
        if "prob_up" in split:
            pr_a = np.asarray(split["prob_up"], dtype=np.float64)
            n_bad += int(np.sum(~np.isfinite(pr_a) | (pr_a < 0.0) | (pr_a > 1.0)))
        for aux_k in ("vol", "adv", "exp"):
            if aux_k in split:
                n_bad += int(np.sum(~np.isfinite(np.asarray(split[aux_k], dtype=np.float64))))
        return n_bad

    # Raw counts BEFORE any filtering / sanitization (P0-3).
    nan_cal = _raw_nonfinite(cal) + prod_nan_cal
    nan_ev = _raw_nonfinite(ev) + prod_nan_ev
    for sp_name, sp_d in (("cal", cal), ("ev", ev)):
        n_sp = int(np.asarray(sp_d["pred"]).shape[0])
        for mk in ("target_valid", "investable", "is_crypto"):
            if mk in sp_d:
                sp_d[mk] = validate_bool_mask(sp_d[mk], n_sp, name=f"{npz_path}:{sp_name}_{mk}")
    cal = _filter_split_target_valid(cal)
    # Preserve raw finite ev["y"] alongside ev["target_valid"] so CN limit-lock slippage remains
    # exact on ~target_valid rows (online PID masks y[~tv] to NaN right before aligner.transform).
    meta: dict[str, Any] = {
        "max_cal_day": max_cal_day,
        "max_ev_day": max_ev_day,
        "nan_cal": nan_cal,
        "nan_ev": nan_ev,
        "producer_raw_nan_cal": prod_nan_cal,
        "producer_raw_nan_ev": prod_nan_ev,
        # Return CANONICAL grid matching canonicalized ev matrix strictly from ev_q_levels!
        "quantile_levels": (tuple(CANONICAL_QUANTILE_LEVELS_9) if q_levels is not None else None),
        "cal_quantile_levels": (
            tuple(CANONICAL_QUANTILE_LEVELS_9) if cal_q_levels is not None else None
        ),
        "raw_input_quantile_levels": q_levels,
    }
    return cal, ev, meta


def validate_panel_structure(split: Mapping[str, np.ndarray], *, label: str = "ev") -> list[str]:
    """Structural checks of a canonical panel (P0-3): integer contiguous exhaustive bounds,
    positive session lengths, one decision day per session, strictly increasing decision days
    and unique asset IDs per session."""
    probs: list[str] = []
    for req_k in ("bounds", "pred", "day", "aid"):
        if req_k not in split:
            return [f"{label}: missing required field {req_k!r}"]
    bounds_raw = np.asarray(split["bounds"])
    if bounds_raw.ndim != 2 or bounds_raw.shape[1] != 2:
        return [f"{label}: bounds must be 2-D (S, 2), got shape {bounds_raw.shape}"]
    if not np.issubdtype(bounds_raw.dtype, np.integer):
        return [f"{label}: bounds must have integer dtype, got {bounds_raw.dtype}"]
    bounds = bounds_raw.astype(np.int64, copy=False)
    n_rows = int(np.asarray(split["pred"]).shape[0])
    days_raw = np.asarray(split["day"])
    if not np.issubdtype(days_raw.dtype, np.integer):
        return [f"{label}: day must have integer dtype, got {days_raw.dtype}"]
    days = days_raw.astype(np.int64, copy=False).reshape(-1)
    aid = np.asarray(split["aid"]).reshape(-1)
    if bounds.shape[0] == 0:
        return [f"{label}: empty bounds"]
    if np.any(bounds[:, 1] <= bounds[:, 0]):
        probs.append(f"{label}: zero-length or negative-length session in bounds")
    if int(bounds[0, 0]) != 0 or int(bounds[-1, 1]) != n_rows:
        probs.append(
            f"{label}: bounds not exhaustive ({bounds[0, 0]}..{bounds[-1, 1]} vs {n_rows})"
        )
    if np.any(bounds[1:, 0] != bounds[:-1, 1]):
        probs.append(f"{label}: bounds not contiguous / non-monotone")
    if days.shape[0] != n_rows or aid.shape[0] != n_rows:
        probs.append(f"{label}: day/aid length mismatch")
        return probs
    prev_day: int | None = None
    for lo, hi in bounds:
        lo_i, hi_i = int(lo), int(hi)
        if hi_i <= lo_i:
            continue
        d_s = days[lo_i:hi_i]
        if int(d_s.min()) != int(d_s.max()):
            probs.append(f"{label}: session [{lo_i},{hi_i}) spans several days")
            break
        if prev_day is not None and int(d_s[0]) <= prev_day:
            probs.append(f"{label}: decision days not strictly increasing at day {int(d_s[0])}")
            break
        prev_day = int(d_s[0])
        if np.unique(aid[lo_i:hi_i]).size != hi_i - lo_i:
            probs.append(f"{label}: duplicated asset IDs in session day {int(d_s[0])}")
            break
    return probs


def _slice_by_days(arr: dict[str, np.ndarray], keep_days: set[int]) -> dict[str, np.ndarray] | None:
    bounds = np.asarray(arr["bounds"], dtype=np.int64)
    days = np.asarray(arr["day"], dtype=np.int64)
    sel_s: list[int] = []
    for i, (lo, hi) in enumerate(bounds):
        if hi <= lo:
            continue
        d_seg = days[int(lo) : int(hi)]
        if int(d_seg.min()) == int(d_seg.max()) and int(d_seg[0]) in keep_days:
            sel_s.append(i)
    if not sel_s:
        return None
    parts = [np.arange(int(bounds[i, 0]), int(bounds[i, 1]), dtype=np.int64) for i in sel_s]
    idx = np.concatenate(parts)
    new_b: list[tuple[int, int]] = []
    off = 0
    for pt in parts:
        new_b.append((off, off + len(pt)))
        off += len(pt)
    n_tot = int(bounds[-1, 1])
    out: dict[str, np.ndarray] = {}
    for k, v in arr.items():
        if k == "bounds":
            out[k] = np.asarray(new_b, dtype=np.int64)
        elif (
            k != "quantile_levels"
            and isinstance(v, np.ndarray)
            and v.ndim >= 1
            and v.shape[0] == n_tot
        ):
            out[k] = v[idx]
        else:
            out[k] = v
    return out


def _has_mixed_equity_and_crypto(arr: Mapping[str, np.ndarray]) -> bool:
    """True iff `is_crypto` exists, aligns with `pred`, and contains both equity & crypto rows."""
    ic = arr.get("is_crypto")
    if ic is None or "pred" not in arr:
        return False
    ic_b = np.asarray(ic, dtype=bool).reshape(-1)
    n_tot = int(np.asarray(arr["pred"]).shape[0])
    if ic_b.shape[0] != n_tot or n_tot == 0:
        return False
    n_c = int(ic_b.sum())
    return 0 < n_c < n_tot


def _slice_split_by_row_mask(
    arr: Mapping[str, np.ndarray],
    row_mask: np.ndarray,
    *,
    min_assets_per_session: int = 2,
    min_sessions: int = 2,
) -> dict[str, np.ndarray] | None:
    """Slice a canonical split dict by a row-level bool mask, preserving valid session bounds."""
    mask_b = np.asarray(row_mask, dtype=bool).reshape(-1)
    bounds = np.asarray(arr["bounds"], dtype=np.int64)
    n_tot = int(np.asarray(arr["pred"]).shape[0])
    if mask_b.shape[0] != n_tot or bounds.size == 0:
        return None
    sel_parts: list[np.ndarray] = []
    new_b: list[tuple[int, int]] = []
    off = 0
    for lo, hi in bounds:
        idx_s = np.nonzero(mask_b[int(lo) : int(hi)])[0] + int(lo)
        if int(idx_s.size) >= int(min_assets_per_session):
            sel_parts.append(idx_s)
            new_b.append((off, off + int(idx_s.size)))
            off += int(idx_s.size)
    if len(new_b) < int(min_sessions):
        return None
    idx = np.concatenate(sel_parts)
    out: dict[str, np.ndarray] = {}
    for k, v in arr.items():
        if k == "bounds":
            out[k] = np.asarray(new_b, dtype=np.int64).reshape(-1, 2)
        elif (
            k != "quantile_levels"
            and isinstance(v, np.ndarray)
            and v.ndim >= 1
            and int(v.shape[0]) == n_tot
        ):
            out[k] = v[idx]
        else:
            out[k] = v
    return out


_GROUND_TRUTH_FLOAT_KEYS: tuple[str, ...] = ("vol", "adv", "exp")
_GROUND_TRUTH_MASK_KEYS: tuple[str, ...] = ("target_valid", "investable", "is_crypto")


def _ground_truth_mismatches(
    cand: Mapping[str, np.ndarray],
    ref: Mapping[str, np.ndarray],
) -> list[str]:
    """Canonical ground-truth identity by VALUE (P0-3), not merely by shape.

    Checks `bounds`, `day`, `aid` exactly; boolean masks (`target_valid`, `investable`,
    `is_crypto`) exactly when both sides carry them; labels `y` on rows whose target is valid;
    and cost/risk inputs (`vol`, `adv`, `exp`) within FP32 storage tolerance.
    """
    out: list[str] = []
    for k in ("bounds", "aid", "day"):
        if not np.array_equal(np.asarray(cand[k]), np.asarray(ref[k])):
            out.append(f"{k}_mismatch")
    if out:
        return out
    n_rows = int(np.asarray(ref["pred"]).shape[0])
    for k in _GROUND_TRUTH_MASK_KEYS:
        if k in cand and k in ref and cand[k] is not None and ref[k] is not None:
            a_m = np.asarray(cand[k], dtype=bool).reshape(-1)
            b_m = np.asarray(ref[k], dtype=bool).reshape(-1)
            if a_m.shape != b_m.shape or not np.array_equal(a_m, b_m):
                out.append(f"{k}_mismatch")
    tv_ref = (
        np.asarray(ref["target_valid"], dtype=bool).reshape(-1)
        if "target_valid" in ref and ref["target_valid"] is not None
        else np.ones(n_rows, dtype=bool)
    )
    tv_cand = (
        np.asarray(cand["target_valid"], dtype=bool).reshape(-1)
        if "target_valid" in cand and cand["target_valid"] is not None
        else np.ones(n_rows, dtype=bool)
    )
    # P0-2: omitted target_valid or investable means all-True; NEVER let a single contestant drop
    # a disputed label or hijack every other model's investability universe!
    if tv_cand.shape != tv_ref.shape or not np.array_equal(tv_cand, tv_ref):
        if "target_valid_mismatch" not in out:
            out.append("target_valid_mismatch")
    inv_ref = (
        np.asarray(ref["investable"], dtype=bool).reshape(-1)
        if "investable" in ref and ref["investable"] is not None
        else np.ones(n_rows, dtype=bool)
    )
    inv_cand = (
        np.asarray(cand["investable"], dtype=bool).reshape(-1)
        if "investable" in cand and cand["investable"] is not None
        else np.ones(n_rows, dtype=bool)
    )
    if inv_cand.shape != inv_ref.shape or not np.array_equal(inv_cand, inv_ref):
        if "investable_mismatch" not in out:
            out.append("investable_mismatch")
    y_c = np.asarray(cand["y"], dtype=np.float64).reshape(-1)
    y_r = np.asarray(ref["y"], dtype=np.float64).reshape(-1)
    if (
        y_c.shape != y_r.shape
        or not (np.all(np.isfinite(y_c[tv_ref])) and np.all(np.isfinite(y_r[tv_ref])))
        or not np.array_equal(y_c[tv_ref], y_r[tv_ref])
    ):
        out.append("y_mismatch")
    for k in _GROUND_TRUTH_FLOAT_KEYS:
        if k in cand and k in ref and cand[k] is not None and ref[k] is not None:
            a_f = np.asarray(cand[k], dtype=np.float64)
            b_f = np.asarray(ref[k], dtype=np.float64)
            if (
                a_f.shape != b_f.shape
                or not (np.all(np.isfinite(a_f)) and np.all(np.isfinite(b_f)))
                or not np.array_equal(a_f, b_f)
            ):
                out.append(f"{k}_mismatch")
        elif (k in ref) != (k in cand) and k == "exp":
            continue  # legacy producers may omit exposures; canonical copy is verified below
    ql_c = cand.get("quantile_levels")
    ql_r = ref.get("quantile_levels")
    if ql_c is not None and ql_r is not None:
        a_q = np.asarray(ql_c, dtype=np.float64).reshape(-1)
        b_q = np.asarray(ql_r, dtype=np.float64).reshape(-1)
        if a_q.shape != b_q.shape or not np.allclose(a_q, b_q, rtol=0.0, atol=1e-7):
            out.append("quantile_levels_mismatch")
    elif ql_c is not None:
        a_q = np.asarray(ql_c, dtype=np.float64).reshape(-1)
        can_q = np.asarray(CANONICAL_QUANTILE_LEVELS_9, dtype=np.float64)
        if a_q.shape != can_q.shape or not np.allclose(a_q, can_q, rtol=0.0, atol=1e-7):
            out.append("quantile_levels_mismatch")
    return out


def _align_ev_to_ref(
    ev_a: dict[str, np.ndarray],
    ref_ev: dict[str, np.ndarray],
    reasons: list[str] | None = None,
) -> dict[str, np.ndarray] | None:
    """Validate structure, slice to the reference panel, and enforce exact ground-truth parity.

    Structural violations (orphan rows, zero-length/mixed-day sessions, float bounds) are rejected
    BEFORE slicing so slicing can never silently repair malformed panels.
    """
    struct_err = validate_panel_structure(ev_a, label="cand_ev")
    if struct_err:
        if reasons is not None:
            reasons.extend(["structure_invalid", *struct_err])
        return None
    ev_days_set = {int(ref_ev["day"][lo]) for lo, hi in ref_ev["bounds"] if hi > lo}
    e_s = _slice_by_days(ev_a, ev_days_set)
    if e_s is None:
        if reasons is not None:
            reasons.append("no_common_days")
        return None
    mism = _ground_truth_mismatches(e_s, ref_ev)
    if mism:
        if reasons is not None:
            reasons.extend(mism)
        return None
    for k in ("y", *_GROUND_TRUTH_FLOAT_KEYS, *_GROUND_TRUTH_MASK_KEYS, "quantile_levels"):
        if k in ref_ev and ref_ev[k] is not None:
            e_s[k] = np.asarray(ref_ev[k]).copy()
    return e_s


def _eval_dict_from_aligned(
    ev_base: dict[str, np.ndarray],
    aligned_ev: dict[str, np.ndarray],
    *,
    quantile_levels: Sequence[float] | None = None,
    raw_nan_count: int = 0,
    passthrough_raw: bool = False,
) -> dict[str, Any]:
    """Build the master-audit dict: canonical ground truth from `ev_base`, forecasts from aligned.

    `nan_count` = producer/loader raw count + non-finite aligned forecasts and quantiles counted
    BEFORE sanitization (never re-counted on already-sanitized arrays).
    """
    pred = np.asarray(aligned_ev["pred"], dtype=np.float64)
    y = np.asarray(ev_base["y"], dtype=np.float64)
    bounds_arr = np.asarray(ev_base["bounds"], dtype=np.int64)
    days = np.asarray(ev_base["day"], dtype=np.int64)
    q_al = np.asarray(aligned_ev["q"], dtype=np.float64) if "q" in aligned_ev else None
    pr_al = np.asarray(aligned_ev["prob_up"], dtype=np.float64) if "prob_up" in aligned_ev else None
    n_bad = int(np.sum(~np.isfinite(pred)))
    if q_al is not None:
        n_bad += int(np.sum(~np.isfinite(q_al)))
    if pr_al is not None:
        n_bad += int(np.sum(~np.isfinite(pr_al)))
    tv = (
        np.asarray(ev_base["target_valid"], dtype=bool).reshape(-1)
        if "target_valid" in ev_base and ev_base["target_valid"] is not None
        else None
    )
    # Preserve raw finite returns on ~target_valid rows for CN limit-lock slippage; scoring and
    # P&L mask via `out["target_valid"]` downstream.
    y_clean = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    out: dict[str, Any] = {
        "pred": np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0),
        "y": y_clean,
        "q": q_al,
        "prob_up": pr_al,
        "vol": np.asarray(ev_base["vol"], dtype=np.float64),
        "adv": np.asarray(ev_base["adv"], dtype=np.float64),
        "exp": np.asarray(ev_base["exp"], dtype=np.float64) if "exp" in ev_base else None,
        "aid": np.asarray(ev_base["aid"], dtype=np.int64),
        "day": days,
        "bounds": [(int(r[0]), int(r[1])) for r in bounds_arr],
        "nan_count": max(int(raw_nan_count), n_bad)
        if passthrough_raw
        else (int(raw_nan_count) + n_bad),
        "raw_nan_count": int(raw_nan_count),
        "aligned_nan_count": int(n_bad),
        "max_day": int(np.max(days)) if days.size else -1,
    }
    if quantile_levels is not None and q_al is not None:
        out["quantile_levels"] = tuple(float(x) for x in quantile_levels)
    if tv is not None:
        out["target_valid"] = tv
    if "is_crypto" in ev_base and ev_base["is_crypto"] is not None:
        out["is_crypto"] = np.asarray(ev_base["is_crypto"], dtype=bool).reshape(-1)
    if "investable" in ev_base and ev_base["investable"] is not None:
        out["investable"] = np.asarray(ev_base["investable"], dtype=bool).reshape(-1)
    return out


def _aligner_declared_quantile_levels(e_al: Mapping[str, Any]) -> tuple[float, ...]:
    """Grid declared by the POST aligner output (fail-closed on explicit None)."""
    if isinstance(e_al, Mapping) and "quantile_levels" in e_al:
        raw = e_al["quantile_levels"]  # explicit None fails closed (NEVER silently falls back!)
    else:
        raw = getattr(_pca_mod, "QUANTILE_LEVELS_9", None)
    n_cols = int(np.asarray(e_al["q"]).shape[1]) if "q" in e_al else None
    return validate_quantile_levels(raw, n_columns=n_cols, context="POST aligner output")


def _worker_align_and_audit(
    task: tuple[
        str,
        str,
        str,
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        bool,
        dict[str, Any],
        str | None,
    ],
) -> dict[str, Any]:
    """Parallel CPU worker applying IDENTICAL causal V13 aligner + 44-metric & robustness audit."""
    market, group, mid, c_a, e_a, run_rob, meta_extra, save_npz_path = task
    is_zero = mid == "Zero" or mid.startswith("Zero__")
    raw_nan = int(meta_extra.get("raw_nan_count", 0) or 0)
    in_levels = meta_extra.get("input_quantile_levels")
    if is_zero:
        e_al = {k: np.asarray(v).copy() for k, v in e_a.items()}
        if (
            "q" not in e_al
            or np.asarray(e_al["q"]).ndim != 2
            or int(np.asarray(e_al["q"]).shape[1]) != 9
        ):
            # Exact Dirac-delta point distribution at 0.0 for Zero control (CRPS == MAE, 0 NaNs).
            e_al["q"] = np.zeros((int(len(e_a["y"])), 9), dtype=np.float64)
            out_levels: tuple[float, ...] | None = tuple(CANONICAL_QUANTILE_LEVELS_9)
        else:
            # Never falsely stamp an undeclared legacy ev_q grid as declared!
            out_levels = (
                validate_quantile_levels(in_levels, n_columns=9, context=f"{mid} input")
                if in_levels is not None
                else None
            )
        e_dict = _eval_dict_from_aligned(
            e_a, e_al, quantile_levels=out_levels, raw_nan_count=raw_nan, passthrough_raw=True
        )
        cfg_d: dict[str, Any] = {"note": "zero_control_unmodified"}
        if "q" in e_al and np.asarray(e_al["q"]).ndim == 2:
            q_z_arr = np.asarray(e_al["q"], dtype=np.float64)
            q_can_z = (
                reorder_quantiles_to_canonical(q_z_arr, out_levels, context=f"{mid} q_xings")
                if out_levels is not None
                else q_z_arr
            )
            q_xings = int(np.sum(np.diff(q_can_z, axis=-1) < -1e-7))
        else:
            q_xings = 0
    else:
        aligner = ParetoConformalPostTrainingAligner(market=market)
        aligner.fit(c_a)
        # Decision-time universe only: unresolved (t+1-dependent) labels are NaN so the online
        # PID can never consume a fabricated 0.0 outcome; no row is dropped (P0-2).
        e_in = {k: v for k, v in e_a.items() if k != "target_valid"}
        if "target_valid" in e_a:
            tv_in = np.asarray(e_a["target_valid"], dtype=bool).reshape(-1)
            e_in["y"] = np.where(tv_in, np.asarray(e_a["y"], dtype=np.float64), np.nan)
        e_al = aligner.transform(e_in, use_online_pid=True)
        # P0-1: the POST output grid is validated fail-closed and travels with the quantiles.
        out_levels = _aligner_declared_quantile_levels(e_al)
        e_dict = _eval_dict_from_aligned(
            e_a, e_al, quantile_levels=out_levels, raw_nan_count=raw_nan
        )
        cfg_d = aligner.params_.to_dict() if aligner.params_ else {}
        q_can_p = reorder_quantiles_to_canonical(
            np.asarray(e_al["q"], dtype=np.float64), out_levels, context=f"{mid} post_q_xings"
        )
        q_xings = int(np.sum(np.diff(q_can_p, axis=-1) < -1e-7))
        if save_npz_path:
            out_p = Path(save_npz_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            c_in = {k: v for k, v in c_a.items() if k != "target_valid"}
            c_al = aligner.transform(c_in, use_online_pid=False)
            cal_out_levels = _aligner_declared_quantile_levels(c_al)
            payload = {f"cal_{k}": v for k, v in c_al.items() if k != "quantile_levels"}
            payload.update({f"ev_{k}": v for k, v in e_al.items() if k != "quantile_levels"})
            # Canonicalize EACH split's saved quantile columns by its own declared grid so both
            # match the stamped CANONICAL_QUANTILE_LEVELS_9!
            for qk, sp_lv in (("cal_q", cal_out_levels), ("ev_q", out_levels)):
                if (
                    qk in payload
                    and np.asarray(payload[qk]).ndim == 2
                    and not np.allclose(
                        sp_lv, CANONICAL_QUANTILE_LEVELS_9, rtol=0.0, atol=QUANTILE_LEVEL_ATOL
                    )
                ):
                    q_raw = np.asarray(payload[qk])
                    payload[qk] = reorder_quantiles_to_canonical(
                        q_raw, sp_lv, context=f"{mid} save {qk}"
                    ).astype(q_raw.dtype, copy=False)
            # P0: restore canonical masks & preserve finite raw realized returns on unresolved rows
            # (from src_d["y"], NOT NaN-masked e_in["y"]) so CN limit-lock round-trips identically!
            for pref, src_d in (("cal", c_a), ("ev", e_a)):
                for mk in ("target_valid", "investable", "is_crypto"):
                    if mk in src_d and src_d[mk] is not None:
                        payload[f"{pref}_{mk}"] = np.asarray(src_d[mk], dtype=bool).reshape(-1)
                if f"{pref}_target_valid" in payload and "y" in src_d:
                    y_src = np.asarray(src_d["y"], dtype=np.float64)
                    payload[f"{pref}_y"] = np.nan_to_num(
                        y_src, nan=0.0, posinf=0.0, neginf=0.0
                    ).astype(np.float32)
            payload["quantile_levels"] = np.asarray(CANONICAL_QUANTILE_LEVELS_9, dtype=np.float64)
            payload["ev_raw_nan_count"] = np.asarray(int(raw_nan), dtype=np.int64)
            payload["cal_raw_nan_count"] = np.asarray(
                int(meta_extra.get("cal_raw_nan_count", 0) or 0), dtype=np.int64
            )
            tmp_p = out_p.with_name(out_p.name + ".tmp.npz")
            np.savez(str(tmp_p), **payload)
            os.replace(tmp_p, out_p)

    aud = audit_model_full_38metrics_and_robustness(
        e_dict,
        market=market,
        model_id=mid,
        run_robustness=run_rob,
    )
    aud["group"] = group
    aud["quantile_crossings"] = q_xings
    aud["aligner_cfg"] = cfg_d
    aud.update(meta_extra)

    # 3-Way Asset-Class Breakdown (ONLY when mixed equity + crypto rows exist; zero-cost no-op on
    # legacy equity-only or pure 24/7 CRYPTO panels!)
    if _has_mixed_equity_and_crypto(e_a):
        ic_b = np.asarray(e_a["is_crypto"], dtype=bool).reshape(-1)
        sub_slices: dict[str, Any] = {}
        for sk, rmask in (("equities_only", ~ic_b), ("crypto_only", ic_b)):
            e_a_sub = _slice_split_by_row_mask(e_a, rmask)
            e_al_sub = _slice_split_by_row_mask(
                {k: v for k, v in e_al.items() if k != "quantile_levels"}, rmask
            )
            if e_a_sub is None or e_al_sub is None:
                continue
            e_dict_sub = _eval_dict_from_aligned(
                e_a_sub,
                e_al_sub,
                quantile_levels=out_levels,
                raw_nan_count=raw_nan,
                passthrough_raw=is_zero,
            )
            sub_aud = audit_model_full_38metrics_and_robustness(
                e_dict_sub,
                market=market,
                model_id=f"{mid}__{sk}",
                run_robustness=False,
            )
            sub_slices[sk] = {
                "n_sessions": int(e_a_sub["bounds"].shape[0]),
                "n_obs": int(len(e_a_sub["y"])),
                "metrics_42": sub_aud["metrics_42"],
            }
        aud["asset_class_breakdown"] = {
            "has_mixed_equity_crypto": True,
            "n_unified_obs": int(ic_b.size),
            "n_equity_obs": int((~ic_b).sum()),
            "n_crypto_obs": int(ic_b.sum()),
            "slices": sub_slices,
        }
    return aud


def _build_ablation_summary(
    our_audits: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Protocol 7: Architectural variations & `--ablate-blocks` feature-block ablation deltas."""
    delta_keys = ("rank_ic", "sharpe_1x", "sharpe_2x", "crps", "ece", "f1_score", "mcc", "auc_roc")

    def _diff(cand: Mapping[str, Any], base: Mapping[str, Any]) -> dict[str, float]:
        mc = cand["metrics_42"]
        mb = base["metrics_42"]
        out: dict[str, float] = {}
        for k in delta_keys:
            if k in mc and k in mb and math.isfinite(float(mc[k])) and math.isfinite(float(mb[k])):
                out[f"delta_{k}"] = round(float(mc[k]) - float(mb[k]), 6)
        return out

    # 7a. Feature-block ablations (`__NO_<block>` paired with baseline, plus blocks vs no-blocks)
    by_base_seed: dict[tuple[str, int], Mapping[str, Any]] = {}
    block_ablated: list[Mapping[str, Any]] = []
    for a in our_audits:
        if a.get("group") == "MARS_TITAN_GRAND_ENSEMBLE":
            continue
        if a.get("ablated_block"):
            block_ablated.append(a)
        else:
            key = (str(a.get("base_model_id", a["model_id"])), int(a.get("seed", 42)))
            by_base_seed.setdefault(key, a)

    feature_block_ablations: list[dict[str, Any]] = []
    for ab in block_ablated:
        key = (str(ab.get("base_model_id", "")), int(ab.get("seed", 42)))
        base = by_base_seed.get(key)
        entry: dict[str, Any] = {
            "ablated_model_id": ab["model_id"],
            "base_model_id": key[0],
            "seed": key[1],
            "ablated_block": ab["ablated_block"],
            "ablated_metrics": {k: ab["metrics_42"].get(k) for k in delta_keys},
        }
        if base is not None:
            entry["baseline_model_id"] = base["model_id"]
            entry["baseline_metrics"] = {k: base["metrics_42"].get(k) for k in delta_keys}
            # Positive marginal contribution = baseline better than ablated (for higher-is-better)
            entry["delta_ablated_minus_baseline"] = _diff(ab, base)
        feature_block_ablations.append(entry)

    # Detect timing_ab paired block vs no-block runs (`6_bloques` vs `sin_bloques`)
    with_blk = [a for a in our_audits if "6_bloques" in str(a.get("source_tag", ""))]
    no_blk = [a for a in our_audits if "sin_bloques" in str(a.get("source_tag", ""))]
    if with_blk and no_blk:
        feature_block_ablations.append(
            {
                "ablated_model_id": no_blk[0]["model_id"],
                "baseline_model_id": with_blk[0]["model_id"],
                "ablated_block": "ALL_6_V13_FEATURE_BLOCKS",
                "baseline_metrics": {k: with_blk[0]["metrics_42"].get(k) for k in delta_keys},
                "ablated_metrics": {k: no_blk[0]["metrics_42"].get(k) for k in delta_keys},
                "delta_ablated_minus_baseline": _diff(no_blk[0], with_blk[0]),
            }
        )

    # 7b. Architectural variations grouped by family (strictly prefer seed==42 over alt seeds)
    fam_groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    seen_arch: set[tuple[str, str, str]] = set()
    ordered_audits = sorted(
        (
            a
            for a in our_audits
            if a.get("group") != "MARS_TITAN_GRAND_ENSEMBLE" and not a.get("ablated_block")
        ),
        key=lambda a: (
            0 if int(a.get("seed", 42)) == 42 else 1,
            int(a.get("seed", 42)),
            str(a.get("source_tag", "")),
            str(a["model_id"]),
        ),
    )
    for a in ordered_audits:
        fam = str(a.get("family", "OTHER"))
        mid = str(a["model_id"])
        base_id = str(a.get("base_model_id", mid))
        src_tag = str(a.get("source_tag", ""))
        dedup_key = (fam, base_id, src_tag)
        if dedup_key in seen_arch:
            continue
        seen_arch.add(dedup_key)
        fam_groups[fam].append(a)

    arch_variations: dict[str, Any] = {}
    for fam, members in sorted(fam_groups.items()):
        if not members:
            continue
        # Baseline is BASE_NO_INNOV if present, else lowest-ranked or first member alphabetically
        base = next(
            (m for m in members if "BASE_NO_INNOV" in str(m["model_id"])),
            sorted(members, key=lambda x: str(x["model_id"]))[0],
        )
        rows = []
        for m in sorted(members, key=lambda x: -float(x["metrics_42"].get("sharpe_1x", 0.0))):
            rows.append(
                {
                    "model_id": m["model_id"],
                    "base_model_id": m.get("base_model_id"),
                    "source_tag": m.get("source_tag"),
                    "metrics": {k: m["metrics_42"].get(k) for k in delta_keys},
                    "delta_vs_family_baseline": _diff(m, base) if m is not base else {},
                }
            )
        arch_variations[fam] = {
            "baseline_model_id": base["model_id"],
            "n_variants": len(rows),
            "variants": rows,
        }

    return {
        "architectural_variations": arch_variations,
        "feature_block_ablations": feature_block_ablations,
        "n_feature_block_ablations": len(feature_block_ablations),
    }


def _build_seed_stability_summary(
    our_audits: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Protocol 8: Summarize exact multi-seed stability across all v13 models with >= 2 seeds."""
    # Group first by `(source_dir, base_model_id)` so multi-seed experiments stay strictly paired
    by_dir_base: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    by_base_all: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for a in our_audits:
        if a.get("group") == "MARS_TITAN_GRAND_ENSEMBLE" or a.get("ablated_block"):
            continue
        base_id = str(a.get("base_model_id", a["model_id"]))
        src_dir = str(a.get("source_dir", ""))
        seed_tag = f"s{int(a.get('seed', 42))}"
        by_dir_base[(src_dir, base_id)][seed_tag] = a
        by_base_all[base_id].setdefault(seed_tag, a)

    out: dict[str, Any] = {}
    covered_bases: set[str] = set()
    for (src_dir, base_id), smap in sorted(by_dir_base.items()):
        if len(smap) >= 2:
            key = base_id if base_id not in out else f"{base_id}__{Path(src_dir).parent.name}"
            out[key] = summarize_seed_stability(smap)
            covered_bases.add(base_id)

    for base_id, smap in sorted(by_base_all.items()):
        if base_id not in covered_bases and len(smap) >= 2:
            out[base_id] = summarize_seed_stability(smap)
    return out


_SESSION_PERTURB_KEYS: tuple[str, ...] = (
    "prices",
    "fundamentals",
    "macro",
    "news",
    "charts",
    "physics_v4",
    "high_snr_context",
    "exposures",
    "rmt_loadings",
)


def _perturb_feature_tensor(
    x: torch.Tensor,
    *,
    noise_sigma: float,
    drop_rate: float,
    gen: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Apply strict-FP32 cross-sectional Gaussian noise + feature dropout to a feature tensor."""
    xt = torch.nan_to_num(x.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if noise_sigma > 0.0 and xt.numel() > 0:
        # Population SD (correction=0): finite for singleton cross-sections (never NaN scales).
        if xt.ndim >= 2 and int(xt.shape[0]) >= 2:
            col_std = xt.std(dim=0, keepdim=True, correction=0).clamp_min(1e-4)
        else:
            col_std = xt.std(correction=0).clamp_min(1e-4)
        eps = torch.randn(xt.shape, generator=gen, dtype=torch.float32).to(device)
        xt = xt + float(noise_sigma) * col_std * eps
    if drop_rate > 0.0 and xt.numel() > 0:
        keep = (torch.rand(xt.shape, generator=gen, dtype=torch.float32) >= float(drop_rate)).to(
            device=device, dtype=torch.float32
        )
        xt = xt * keep
    return xt


def _validate_horizon_mask(
    hm_raw: Any,
    n_rows: int,
    n_horizons: int | None,
    *,
    name: str = "horizon_mask",
) -> np.ndarray:
    """Strict binary `{0, 1}` + exact-shape validation for Protocol 9b `horizon_mask`.

    Rejects non-finite entries, non-binary values (such as `2` or `0.5`), and width mismatches
    (such as `(4, 3)` vs `(4, 2)` targets) fail-closed instead of silently falling back to col 0.
    """
    arr = hm_raw.detach().cpu().numpy() if isinstance(hm_raw, torch.Tensor) else np.asarray(hm_raw)
    if arr.dtype == np.bool_:
        hm_b = arr
    else:
        hm_f = np.asarray(arr, dtype=np.float64)
        if not np.all(np.isfinite(hm_f)):
            raise ValueError(f"{name}: non-finite horizon_mask (fail-closed)")
        if not np.all((hm_f == 0.0) | (hm_f == 1.0)):
            raise ValueError(
                f"{name}: non-binary horizon_mask values outside {{0, 1}} (fail-closed)"
            )
        hm_b = hm_f > 0.5
    if hm_b.ndim == 2:
        if int(hm_b.shape[0]) != int(n_rows):
            raise ValueError(f"{name}: horizon_mask rows {hm_b.shape[0]} != {n_rows} (fail-closed)")
        if n_horizons is not None and int(hm_b.shape[1]) != int(n_horizons):
            raise ValueError(
                f"{name}: horizon_mask cols {hm_b.shape[1]} != {n_horizons} (fail-closed)"
            )
        return hm_b
    if hm_b.ndim == 1:
        if n_horizons is not None and int(n_horizons) > 1:
            if int(hm_b.size) != int(n_horizons):
                raise ValueError(
                    f"{name}: 1-D horizon_mask len {hm_b.size} != {n_horizons} (fail-closed)"
                )
        elif n_horizons is not None and int(n_horizons) == 1:
            if int(hm_b.size) not in (1, int(n_rows)):
                raise ValueError(
                    f"{name}: 1-D horizon_mask len {hm_b.size} not in {{1, {n_rows}}} (fail-closed)"
                )
        elif int(hm_b.size) != int(n_rows):
            raise ValueError(
                f"{name}: 1-D horizon_mask len {hm_b.size} != {n_rows} rows (fail-closed)"
            )
        return hm_b
    raise ValueError(f"{name}: horizon_mask must be 1-D or 2-D, got ndim={hm_b.ndim} (fail-closed)")


class _SessionDictPerturbAdapter(torch.nn.Module):
    """Protocol 9b strict-FP32 adapter for F1..F5, 3MEM, and OMNI session-dict checkpoints."""

    input_mode = "session_dict"

    def __init__(
        self,
        inner: torch.nn.Module,
        *,
        dims: Mapping[str, int],
        handles: Sequence[Any] = (),
    ) -> None:
        super().__init__()
        self.inner = inner
        self.dims = {str(k): int(v) for k, v in dims.items()}
        self._handles = list(handles)
        self._state: Any = None

    def init_perturbation_state(self) -> None:
        from mars_titan.models.mmarrs.full_history_train import reset_episodic_buffers

        self.inner.eval()
        reset_episodic_buffers(self.inner)
        if hasattr(self.inner, "reset_memory"):
            self.inner.reset_memory()
        self._state = None

    def warmup_session(self, sess: Mapping[str, Any], *, device: torch.device) -> None:
        """Advance stateful episodic/recurrent buffers cleanly across one prior session."""
        self.forward_perturbed_session(
            sess,
            noise_sigma=0.0,
            drop_rate=0.0,
            gen=torch.Generator(device="cpu").manual_seed(0),
            device=device,
        )

    def forward_perturbed_session(
        self,
        sess: Mapping[str, Any],
        *,
        noise_sigma: float,
        drop_rate: float,
        gen: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        from train_and_certify_5families_fp32 import (
            _forward_model,
            _session_to_dev,
            _step_model_matured,
        )

        b = _session_to_dev(sess, device)
        for k in _SESSION_PERTURB_KEYS:
            if k in b and isinstance(b[k], torch.Tensor) and b[k].is_floating_point():
                b[k] = _perturb_feature_tensor(
                    b[k],
                    noise_sigma=noise_sigma,
                    drop_rate=drop_rate,
                    gen=gen,
                    device=device,
                )
        if "physics_v4" in b:
            b["physics"] = b["physics_v4"]
        if "high_snr_context" in b:
            b["context"] = b["high_snr_context"]
        elif "context" in b and isinstance(b["context"], torch.Tensor):
            b["context"] = _perturb_feature_tensor(
                b["context"],
                noise_sigma=noise_sigma,
                drop_rate=drop_rate,
                gen=gen,
                device=device,
            )

        # P1 replay fidelity: NEVER derive forward horizon_mask from t+1 target_returns!
        b_fwd = {k: v for k, v in b.items() if k not in ("target_valid_mask", "target_returns")}
        out = _forward_model(self.inner, b_fwd, self._state)
        alpha = out["alpha"].detach().float()
        pred = alpha[:, 0] if alpha.ndim == 2 else alpha.reshape(-1)
        y_ret = b.get("target_returns")
        if isinstance(y_ret, torch.Tensor):
            n_r = int(pred.shape[0])
            y_clean = torch.nan_to_num(y_ret.clone(), nan=0.0, posinf=0.0, neginf=0.0)
            tvm_raw = sess.get("target_valid_mask")
            if tvm_raw is not None:
                tvm_arr = (
                    tvm_raw.detach().cpu().numpy() if isinstance(tvm_raw, torch.Tensor) else tvm_raw
                )
                tv_np = validate_bool_mask(tvm_arr, n_r, name="session:target_valid_mask")
                tv_t = torch.from_numpy(tv_np).to(device=y_clean.device)
                if y_clean.ndim == 2:
                    y_clean[~tv_t, :] = 0.0
                else:
                    y_clean[~tv_t] = 0.0
            hm_raw = sess.get("horizon_mask")
            if hm_raw is not None:
                n_hor = int(y_clean.shape[1]) if y_clean.ndim == 2 else 1
                hm_b = _validate_horizon_mask(hm_raw, n_r, n_hor, name="session:horizon_mask")
                if hm_b.ndim == 2:
                    hm_ok = torch.from_numpy(hm_b).to(device=y_clean.device)
                    if y_clean.ndim == 2:
                        y_clean[~hm_ok] = 0.0
                    else:
                        y_clean[~hm_ok[:, 0]] = 0.0
                else:
                    hm_ok = torch.from_numpy(hm_b).to(device=y_clean.device)
                    if y_clean.ndim == 2:
                        y_clean[:, ~hm_ok] = 0.0
                    elif int(hm_b.size) == 1:
                        if not bool(hm_b[0]):
                            y_clean[:] = 0.0
                    else:
                        y_clean[~hm_ok] = 0.0
            self._state = _step_model_matured(
                self.inner, out, batch=b_fwd, y_ret=y_clean, keep_grad=False
            )
        return pred


class _RivalWindowPerturbAdapter(torch.nn.Module):
    """Protocol 9b strict-FP32 adapter for `rivals_v13` window-torch & `master_official` ckpts."""

    input_mode = "rivals_v13"

    def __init__(
        self,
        inner: torch.nn.Module,
        *,
        rival_name: str,
        lookback: int,
        input_dim: int,
        market_dim: int,
        mode: str = "window_torch",
        scaler: Any | None = None,
    ) -> None:
        super().__init__()
        self.inner = inner
        self.rival_name = str(rival_name)
        self.lookback = max(1, int(lookback))
        self.input_dim = int(input_dim)
        self.market_dim = int(market_dim)
        self.mode = str(mode)
        # Train-fitted RobustScaler (median/MAD + clip) used by the producer (P1 replay fidelity).
        self.scaler = scaler
        self._history: list[tuple[np.ndarray, torch.Tensor, torch.Tensor]] = []

    def init_perturbation_state(self) -> None:
        self.inner.eval()
        self._history = []

    def _features(
        self, sess: Mapping[str, Any], device: torch.device
    ) -> tuple[np.ndarray, np.ndarray]:
        from mars_titan.models.rivals_v13.data import _extract_feature_and_ctx_arrays

        x_np, ctx_np = _extract_feature_and_ctx_arrays(sess)
        return (
            np.ascontiguousarray(x_np, dtype=np.float32),
            np.ascontiguousarray(ctx_np, dtype=np.float32),
        )

    def _scale(self, x_t: torch.Tensor, ctx_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.scaler is None:
            return x_t, ctx_t
        dev = x_t.device
        x_s = self.scaler.transform_x(x_t.detach().cpu().numpy().astype(np.float32))
        c_s = self.scaler.transform_ctx(ctx_t.detach().cpu().numpy().astype(np.float32))
        return torch.from_numpy(np.ascontiguousarray(x_s)).to(dev), torch.from_numpy(
            np.ascontiguousarray(c_s)
        ).to(dev)

    def warmup_session(self, sess: Mapping[str, Any], *, device: torch.device) -> None:
        """Push one CLEAN prior session into the window history (no forward, no scoring)."""
        x_np, ctx_np = self._features(sess, device)
        x_cur, ctx_cur = self._scale(
            torch.from_numpy(x_np).to(device), torch.from_numpy(ctx_np).to(device)
        )
        if "asset_ids" in sess and isinstance(sess["asset_ids"], torch.Tensor):
            ids_cur = sess["asset_ids"].detach().cpu().numpy().astype(np.int64).reshape(-1)
        else:
            ids_cur = np.arange(int(x_cur.shape[0]), dtype=np.int64)
        self._history.append((ids_cur, x_cur, ctx_cur))
        if len(self._history) > self.lookback:
            self._history = self._history[-self.lookback :]

    def _fit_width(self, t: torch.Tensor, target_dim: int) -> torch.Tensor:
        got = int(t.shape[-1])
        if got == target_dim:
            return t
        if got > target_dim:
            return t[..., :target_dim]
        pad = torch.zeros((*t.shape[:-1], target_dim - got), device=t.device, dtype=t.dtype)
        return torch.cat([t, pad], dim=-1)

    def forward_perturbed_session(
        self,
        sess: Mapping[str, Any],
        *,
        noise_sigma: float,
        drop_rate: float,
        gen: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        x_np, ctx_np = self._features(sess, device)
        x_cur = torch.from_numpy(x_np).to(device)
        ctx_cur = torch.from_numpy(ctx_np).to(device)
        # Perturb the RAW underlying features, then apply the producer's real preprocessing.
        x_cur = _perturb_feature_tensor(
            x_cur, noise_sigma=noise_sigma, drop_rate=drop_rate, gen=gen, device=device
        )
        ctx_cur = _perturb_feature_tensor(
            ctx_cur, noise_sigma=noise_sigma, drop_rate=drop_rate, gen=gen, device=device
        )
        x_cur, ctx_cur = self._scale(x_cur, ctx_cur)
        n_a = int(x_cur.shape[0])
        if "asset_ids" in sess and isinstance(sess["asset_ids"], torch.Tensor):
            ids_cur = sess["asset_ids"].detach().cpu().numpy().astype(np.int64).reshape(-1)
        else:
            ids_cur = np.arange(n_a, dtype=np.int64)

        self._history.append((ids_cur, x_cur, ctx_cur))
        if len(self._history) > self.lookback:
            self._history = self._history[-self.lookback :]

        t_len = len(self._history)
        f_raw = int(x_cur.shape[-1])
        x_win = torch.zeros((t_len, n_a, f_raw + 1), device=device, dtype=torch.float32)
        ctx_list: list[torch.Tensor] = []
        id_to_pos = {int(a): i for i, a in enumerate(ids_cur.tolist())}
        for step_i, (h_ids, h_x, h_ctx) in enumerate(self._history):
            if step_i == t_len - 1:
                x_win[step_i, :, :f_raw] = h_x
                x_win[step_i, :, f_raw] = 1.0
            else:
                src_idx: list[int] = []
                dst_idx: list[int] = []
                for j, aid in enumerate(h_ids.tolist()):
                    dst = id_to_pos.get(int(aid))
                    if dst is not None:
                        src_idx.append(j)
                        dst_idx.append(dst)
                if src_idx:
                    s_t = torch.as_tensor(src_idx, device=device, dtype=torch.long)
                    d_t = torch.as_tensor(dst_idx, device=device, dtype=torch.long)
                    x_win[step_i, d_t, :f_raw] = h_x[s_t]
                    x_win[step_i, d_t, f_raw] = 1.0
            ctx_list.append(h_ctx.reshape(-1))
        ctx_win = torch.stack(ctx_list, dim=0)
        x_win = self._fit_width(x_win, self.input_dim)
        ctx_win = self._fit_width(ctx_win, self.market_dim)

        if self.mode == "master_official":
            stock = x_win.transpose(0, 1)  # [N, T, d_feat]
            mkt_e = ctx_win.unsqueeze(0).expand(stock.shape[0], stock.shape[1], -1)
            pred = self.inner(torch.cat([stock, mkt_e], dim=-1))
            return pred.reshape(-1).float()

        out = self.inner.forward_full(x_win, market_ctx=ctx_win)
        return out["pred"][-1].reshape(-1).float()


class _RivalRidgePerturbAdapter(torch.nn.Module):
    """Protocol 9b strict-FP32 adapter for `rivals_v13` Ridge checkpoints."""

    input_mode = "rivals_v13"

    def __init__(
        self,
        *,
        weights: torch.Tensor,
        intercept: float,
        mean: torch.Tensor,
        std: torch.Tensor,
    ) -> None:
        super().__init__()
        self.register_buffer("weights", weights.float().reshape(-1))
        self.register_buffer("mean", mean.float().reshape(-1))
        self.register_buffer("std", std.float().reshape(-1).clamp_min(1e-6))
        self.intercept = float(intercept)
        self.input_dim = int(self.weights.numel())

    def init_perturbation_state(self) -> None:
        self.eval()

    def forward_perturbed_session(
        self,
        sess: Mapping[str, Any],
        *,
        noise_sigma: float,
        drop_rate: float,
        gen: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        from mars_titan.models.rivals_v13.data import _extract_feature_and_ctx_arrays

        x_np, ctx_np = _extract_feature_and_ctx_arrays(sess)
        x_t = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32)).to(device)
        ctx_t = torch.from_numpy(np.ascontiguousarray(ctx_np, dtype=np.float32)).to(device)
        # Perturb asset features & shared market context ONCE before broadcasting across assets!
        x_t = _perturb_feature_tensor(
            x_t, noise_sigma=noise_sigma, drop_rate=drop_rate, gen=gen, device=device
        )
        ctx_t = _perturb_feature_tensor(
            ctx_t.reshape(1, -1),
            noise_sigma=noise_sigma,
            drop_rate=drop_rate,
            gen=gen,
            device=device,
        )
        ctx_b = ctx_t.expand(x_t.shape[0], -1)
        row = torch.cat([x_t, ctx_b], dim=-1)
        d_req = int(self.weights.numel())
        if int(row.shape[-1]) > d_req:
            row = row[:, :d_req]
        elif int(row.shape[-1]) < d_req:
            pad = torch.zeros((row.shape[0], d_req - int(row.shape[-1])), device=device)
            row = torch.cat([row, pad], dim=-1)
        z = ((row - self.mean) / self.std).clamp(-8.0, 8.0)
        return (z @ self.weights + self.intercept).reshape(-1).float()


def _infer_dims_from_session(sess: Mapping[str, Any]) -> dict[str, int]:
    """Extract canonical `dims` dictionary from a V13/V14 session mapping."""

    def _w(keys: tuple[str, ...], default: int) -> int:
        for k in keys:
            t = sess.get(k)
            if isinstance(t, torch.Tensor) and t.ndim >= 1:
                return int(t.shape[-1])
        return int(default)

    return {
        "prices_dim": _w(("prices",), 24),
        "fundamentals_dim": _w(("fundamentals",), 19),
        "macro_dim": _w(("macro",), 18),
        "news_dim": _w(("news",), 8),
        "charts_dim": _w(("charts",), 16),
        "physics_dim": _w(("physics_v4", "physics"), 48),
        "context_dim": _w(("high_snr_context", "context"), 8),
        "exposures_dim": _w(("exposures",), 4),
        "rmt_dim": _w(("rmt_loadings",), 5),
    }


def _infer_dims_from_super_champion_sd(sd: Mapping[str, Any]) -> dict[str, int]:
    """Best-effort inference of modality input widths from an F1..F5/OMNI state_dict."""
    out: dict[str, int] = {
        "prices_dim": 24,
        "fundamentals_dim": 19,
        "macro_dim": 18,
        "news_dim": 8,
        "charts_dim": 16,
        "physics_dim": 48,
        "context_dim": 8,
        "exposures_dim": 4,
        "rmt_dim": 5,
    }
    patterns: tuple[tuple[str, tuple[str, ...]], ...] = (
        (
            "prices_dim",
            ("price_enc.0.weight", "prices_proj.weight", "modal_encoders.prices.0.weight"),
        ),
        (
            "fundamentals_dim",
            (
                "fund_enc.0.weight",
                "fundamentals_proj.weight",
                "modal_encoders.fundamentals.0.weight",
            ),
        ),
        ("macro_dim", ("macro_enc.0.weight", "macro_proj.weight", "modal_encoders.macro.0.weight")),
        ("news_dim", ("news_enc.0.weight", "news_proj.weight", "modal_encoders.news.0.weight")),
        (
            "charts_dim",
            ("chart_enc.0.weight", "charts_proj.weight", "modal_encoders.charts.0.weight"),
        ),
        (
            "physics_dim",
            ("physics_enc.0.weight", "physics_proj.weight", "modal_encoders.physics.0.weight"),
        ),
        (
            "context_dim",
            ("context_enc.0.weight", "context_proj.weight", "modal_encoders.context.0.weight"),
        ),
    )
    for d_key, suffixes in patterns:
        for k, v in sd.items():
            if not isinstance(v, torch.Tensor) or v.ndim != 2:
                continue
            if any(k.endswith(suf) for suf in suffixes):
                out[d_key] = int(v.shape[1])
                break
    return out


def _infer_rival_dims_from_sd(
    sd: Mapping[str, Any],
    *,
    rival_name: str,
    receipt: Mapping[str, Any] | None,
    ident: Mapping[str, Any],
) -> tuple[int, int, int, float, int]:
    """Return `(input_dim, market_dim, d_model, dropout, lookback)` for a `rivals_v13` ckpt."""
    model_meta = dict(receipt.get("model") or {}) if isinstance(receipt, Mapping) else {}
    lookback = int(model_meta.get("lookback") or ident.get("lookback") or 16)
    d_model = int(model_meta.get("d_model") or ident.get("d_model") or 128)
    dropout = float(
        model_meta.get("dropout")
        if model_meta.get("dropout") is not None
        else (ident.get("dropout") if ident.get("dropout") is not None else 0.1)
    )
    in_dim = model_meta.get("input_dim") or model_meta.get("d_feat")
    mkt_dim = model_meta.get("market_dim") or model_meta.get("d_gate_input")

    if in_dim is None:
        for cand_key in (
            "in_proj.weight",
            "input_proj.weight",
            "feat_proj.weight",
            "embed.weight",
            "patch_proj.weight",
            "layers.0.weight",
            "rnn.weight_ih_l0",
            "temporal_proj.weight",
            "trend_linear.weight",
            "seasonal_linear.weight",
        ):
            if cand_key in sd and isinstance(sd[cand_key], torch.Tensor):
                t = sd[cand_key]
                if cand_key in ("trend_linear.weight", "seasonal_linear.weight"):
                    continue
                if t.ndim == 2:
                    in_dim = int(t.shape[1])
                    if "d_model" not in model_meta and ident.get("d_model") is None:
                        if cand_key == "rnn.weight_ih_l0":
                            mult = 4 if rival_name == "lstm" else 3
                            d_model = max(1, int(t.shape[0]) // mult)
                        else:
                            d_model = int(t.shape[0])
                    break
        if in_dim is None and "feat_head.0.weight" in sd:
            in_dim = int(sd["feat_head.0.weight"].shape[1])
        if in_dim is None and "trend_proj.weight" in sd:
            in_dim = int(sd["trend_proj.weight"].shape[1])
        if in_dim is None:
            for k, v in sd.items():
                if (
                    isinstance(v, torch.Tensor)
                    and v.ndim == 2
                    and any(tok in k for tok in ("in_proj", "input_proj", "feat_proj", "embed"))
                ):
                    in_dim = int(v.shape[1])
                    break
    if in_dim is None:
        raise ValueError(
            f"Cannot infer input_dim for rivals_v13 checkpoint rival={rival_name!r} "
            f"(keys={sorted(sd.keys())[:10]})"
        )
    if mkt_dim is None:
        for mk_key in (
            "market_gate.0.weight",
            "market_proj.weight",
            "gate.transform.weight",
            "ctx_proj.weight",
        ):
            if mk_key in sd and isinstance(sd[mk_key], torch.Tensor) and sd[mk_key].ndim == 2:
                mkt_dim = int(sd[mk_key].shape[1])
                break
    return int(in_dim), int(mkt_dim or 1), int(d_model), float(dropout), int(lookback)


_PRE_HEAD_PARAM_SUFFIXES: dict[str, tuple[str, ...]] = {
    "pre_scale_align": ("head.g_cal",),
    "pre_proper_prob_head": ("head.a_cal_raw", "head.b_cal"),
}


def _v12_pre_head_module(model: torch.nn.Module) -> Any | None:
    """Return the V12 decomposed head carrying the PRE calibration scalars (or None)."""
    trunk = getattr(model, "deep_trunk", None)
    for cand in (getattr(trunk, "head", None), getattr(model, "head", None)):
        if cand is not None and hasattr(cand, "enable_pre_calibration"):
            return cand
    return None


def _resolve_v12_pre_head_flags(
    raw: Any,
    sd: Mapping[str, Any],
    ckpt_path: Path,
    config_path: Path | None,
) -> dict[str, Any]:
    """Recover `pre_scale_align` / `pre_proper_prob_head` from checkpoint, config or state keys.

    Priority: explicit flags stored in the checkpoint payload (`model_cfg`/`config`/top level),
    then a sibling `config.json`, then the presence of the PRE scalar parameters in `sd`. The
    state-dict evidence must agree with any declared flag (fail-closed on contradiction).
    """
    from_sd = {
        flag: any(k.endswith(sfx) for k in sd for sfx in sfxs)
        for flag, sfxs in _PRE_HEAD_PARAM_SUFFIXES.items()
    }
    declared: dict[str, bool] = {}
    source = "state_dict"
    cands: list[Mapping[str, Any]] = []
    if isinstance(raw, Mapping):
        cands.append(raw)
        for key in ("model_cfg", "config", "cfg", "hparams"):
            if isinstance(raw.get(key), Mapping):
                cands.append(raw[key])
    cfg_p = Path(config_path) if config_path is not None else ckpt_path.parent / "config.json"
    if cfg_p.is_file():
        try:
            parsed = json.loads(cfg_p.read_text(encoding="utf-8"))
            if isinstance(parsed, Mapping):
                cands.append(parsed)
                for key in ("model_cfg", "config"):
                    if isinstance(parsed.get(key), Mapping):
                        cands.append(parsed[key])
        except (OSError, ValueError):
            pass
    for c in cands:
        for flag in _PRE_HEAD_PARAM_SUFFIXES:
            if flag in c and flag not in declared:
                declared[flag] = bool(c[flag])
                source = "checkpoint_or_config"
    out: dict[str, Any] = {"source": source}
    for flag in _PRE_HEAD_PARAM_SUFFIXES:
        if flag in declared and declared[flag] != from_sd[flag]:
            raise ValueError(
                f"{ckpt_path}: declared {flag}={declared[flag]} contradicts state_dict "
                f"(PRE parameters present={from_sd[flag]}) (fail-closed)"
            )
        out[flag] = bool(declared.get(flag, from_sd[flag]))
    return out


def _load_rival_train_scaler(ckpt_path: Path, rival_name: str) -> Any | None:
    """Load the producer's train-fitted `RobustScaler` (`<run_dir>/scaler.pt`) when it exists.

    Rivals whose registry spec declares `normalize == "robust_train"` (e.g. official MASTER) MUST
    replay with that scaler: a missing file is a fail-closed error, never raw features.
    """
    from mars_titan.models.rivals_v13.data import RobustScaler

    needs = False
    try:
        from mars_titan.models.rivals_v13.registry import get_spec

        needs = str(getattr(get_spec(rival_name), "normalize", "none")) == "robust_train"
    except Exception:  # noqa: BLE001
        needs = rival_name == "master_official"
    for cand in (ckpt_path.parent / "scaler.pt", ckpt_path.parent.parent / "scaler.pt"):
        if cand.is_file():
            state = torch.load(str(cand), map_location="cpu", weights_only=True)
            return RobustScaler.from_state(state)
    if needs:
        raise FileNotFoundError(
            f"{ckpt_path}: rival {rival_name!r} was trained with a train-fitted RobustScaler but "
            "no scaler.pt was found next to its run (fail-closed: never replay raw features)"
        )
    return None


def load_v13_model_from_checkpoint(
    ckpt_path: Path,
    *,
    device: torch.device,
    config_path: Path | None = None,
    sample_session: Mapping[str, Any] | None = None,
    tools_dir: str | Path | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Reconstruct & load strict-FP32 V12.5/6/7, F1..F5, 3MEM, OMNI, OR `rivals_v13` ckpts."""
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)

    # 1. `rivals_v13` checkpoint (`schema == "rivals_v13_checkpoint_v1"` or identity+rival)
    if isinstance(raw, Mapping) and (
        str(raw.get("schema", "")).startswith("rivals_v13_checkpoint")
        or ("identity" in raw and ("rival" in raw or ("weights" in raw and "mean" in raw)))
    ):
        ident = dict(raw.get("identity") or {})
        rival_name = str(ident.get("rival", "")).strip().lower()
        receipt: dict[str, Any] | None = None
        for receipt_p in (
            ckpt_path.parent / "receipt.json",
            ckpt_path.parent.parent / "receipt.json",
        ):
            if receipt_p.is_file():
                try:
                    receipt = json.loads(receipt_p.read_text(encoding="utf-8"))
                    break
                except Exception:  # noqa: BLE001
                    receipt = None

        if rival_name == "ridge" or ("weights" in raw and "mean" in raw and "std" in raw):
            adapter_r = _RivalRidgePerturbAdapter(
                weights=torch.as_tensor(raw["weights"], dtype=torch.float32),
                intercept=float(raw.get("intercept", 0.0)),
                mean=torch.as_tensor(raw["mean"], dtype=torch.float32),
                std=torch.as_tensor(raw["std"], dtype=torch.float32),
            )
            adapter_r = adapter_r.to(device=device, dtype=torch.float32).eval()
            info_r = {
                "arch": "rivals_v13:ridge",
                "checkpoint_family": "rivals_v13",
                "input_mode": "rivals_v13",
                "rival_name": "ridge",
                "d_in": int(adapter_r.input_dim),
                "d_macro": 0,
                "n_params": int(adapter_r.input_dim + 1),
                "checkpoint": str(ckpt_path),
            }
            return adapter_r, info_r

        rival_state = raw.get("rival")
        if not isinstance(rival_state, Mapping) or "model" not in rival_state:
            raise ValueError(
                f"rivals_v13 checkpoint {ckpt_path} (rival={rival_name!r}) does not contain a "
                "PyTorch neural state_dict under rival['model']"
            )
        sd_riv = rival_state["model"]
        in_dim, mkt_dim, d_model, dropout, lookback = _infer_rival_dims_from_sd(
            sd_riv, rival_name=rival_name, receipt=receipt, ident=ident
        )
        scaler_riv = _load_rival_train_scaler(ckpt_path, rival_name)
        if rival_name == "master_official":
            from mars_titan.models.rivals_v13.master_official import (
                MasterOfficialRival,
                load_official_master,
            )

            t_dir = (
                str(tools_dir)
                if tools_dir is not None
                else "/home/gpic/.local/share/mars-titan/tools"
            )
            official_mod, _ = load_official_master(t_dir)
            beta_raw = (
                (receipt.get("model") or {}).get("beta")
                if isinstance(receipt, Mapping) and isinstance(receipt.get("model"), Mapping)
                else None
            )
            if beta_raw is None:
                beta_raw = (ident.get("options") or {}).get("beta")
            if beta_raw is None:
                beta_raw = MasterOfficialRival.default_beta
            beta = float(beta_raw)
            inner_m: torch.nn.Module = official_mod.MASTER(
                d_feat=in_dim,
                d_model=d_model,
                t_nhead=4,
                s_nhead=2,
                T_dropout_rate=dropout,
                S_dropout_rate=dropout,
                gate_input_start_index=in_dim,
                gate_input_end_index=in_dim + mkt_dim,
                beta=beta,
            )
            inner_m.load_state_dict(sd_riv, strict=True)
            inner_m = inner_m.to(device=device, dtype=torch.float32).eval()
            adapter_w = _RivalWindowPerturbAdapter(
                inner_m,
                rival_name=rival_name,
                lookback=lookback,
                input_dim=in_dim,
                market_dim=mkt_dim,
                mode="master_official",
                scaler=scaler_riv,
            )
        else:
            from mars_titan.models.baselines.master_cross_stock_sota import build_external_baseline
            from mars_titan.models.rivals_v13.registry import get_spec

            spec_riv = get_spec(rival_name)
            if spec_riv.family != "window_torch":
                raise ValueError(
                    f"Unsupported rivals_v13 family={spec_riv.family!r} for Protocol 9b in "
                    f"{ckpt_path}"
                )
            inner_m = build_external_baseline(
                str(spec_riv.defaults["model_name"]),
                input_dim=in_dim,
                market_dim=mkt_dim,
                d_model=d_model,
                max_seq_len=lookback,
                dropout=dropout,
            )
            inner_m.load_state_dict(sd_riv, strict=True)
            inner_m = inner_m.to(device=device, dtype=torch.float32).eval()
            adapter_w = _RivalWindowPerturbAdapter(
                inner_m,
                rival_name=rival_name,
                lookback=lookback,
                input_dim=in_dim,
                market_dim=mkt_dim,
                mode="window_torch",
                scaler=scaler_riv,
            )
        adapter_w = adapter_w.to(device=device, dtype=torch.float32).eval()
        info_w = {
            "arch": f"rivals_v13:{rival_name}",
            "checkpoint_family": "rivals_v13",
            "input_mode": "rivals_v13",
            "rival_name": rival_name,
            "d_in": int(in_dim),
            "d_macro": int(mkt_dim),
            "lookback": int(lookback),
            "n_params": int(sum(p.numel() for p in adapter_w.parameters())),
            "checkpoint": str(ckpt_path),
            "train_scaler_loaded": bool(scaler_riv is not None),
        }
        return adapter_w, info_w

    # Extract state_dict payload for F1..F5/OMNI or V12.5/6/7
    if isinstance(raw, Mapping) and "best_sd" in raw and isinstance(raw["best_sd"], Mapping):
        sd = raw["best_sd"]
    elif (
        isinstance(raw, Mapping)
        and "model_state_dict" in raw
        and isinstance(raw["model_state_dict"], Mapping)
    ):
        sd = raw["model_state_dict"]
    elif isinstance(raw, Mapping) and "model_state" in raw:
        sd = raw["model_state"]
    else:
        sd = raw
    if not isinstance(sd, Mapping):
        raise ValueError(f"Unsupported checkpoint payload in {ckpt_path}: {type(sd)}")

    # 2. `F1..F5` / `3MEM` / `OMNI` super-champion checkpoint (sibling `config.json`)
    cfg_p = Path(config_path) if config_path is not None else (ckpt_path.parent / "config.json")
    cfg_json: dict[str, Any] | None = None
    if cfg_p.is_file():
        try:
            parsed_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            if isinstance(parsed_cfg, dict) and (
                "champion_id" in parsed_cfg or "spec" in parsed_cfg
            ):
                cfg_json = parsed_cfg
        except Exception:  # noqa: BLE001
            cfg_json = None

    if cfg_json is not None:
        from dataclasses import fields as dc_fields

        from train_and_certify_5families_fp32 import (
            SuperChampionSpec,
            build_super_champion_model,
            resolve_champion_spec,
        )

        mkt_cfg = str(cfg_json.get("market") or _detect_market(ckpt_path) or "US").upper()
        spec_dict = cfg_json.get("spec")
        if isinstance(spec_dict, Mapping):
            valid_f = {f.name for f in dc_fields(SuperChampionSpec)}
            spec_kw = {k: v for k, v in spec_dict.items() if k in valid_f}
            spec_obj = SuperChampionSpec(**spec_kw)
        else:
            cid = str(cfg_json["champion_id"])
            reg_cfg = str(cfg_json.get("regime") or f"{mkt_cfg}_2013")
            spec_obj = resolve_champion_spec(cid, reg_cfg, mkt_cfg)

        if isinstance(cfg_json.get("dims"), Mapping):
            dims = {str(k): int(v) for k, v in cfg_json["dims"].items()}
        elif sample_session is not None:
            dims = _infer_dims_from_session(sample_session)
        else:
            dims = _infer_dims_from_super_champion_sd(sd)
        inner_sc, handles = build_super_champion_model(
            spec_obj,
            market=mkt_cfg,
            dims=dims,
            hidden_dim=int(cfg_json.get("hidden_dim", 64)),
            seed=int(cfg_json.get("seed", 42)),
            is_cuda=(device.type == "cuda"),
            tabm_k=int(cfg_json.get("tabm_k", 0)),
            backbone_layers=int(cfg_json.get("backbone_layers", 0)),
            memory_heads=int(cfg_json.get("memory_heads", 0)),
            num_experts=int(cfg_json.get("num_experts", 0)),
            wave6a_innovations=tuple(cfg_json.get("wave6a_innovations") or ()),
            f5_variant_override=cfg_json.get("f5_variant_override"),
            enable_wave7_noise_rejection=bool(cfg_json.get("enable_wave7_noise_rejection", False)),
            enable_interloop=cfg_json.get("enable_interloop"),
            interloop_k=cfg_json.get("interloop_k"),
            enable_conscious=cfg_json.get("enable_conscious"),
            enable_gauge=cfg_json.get("enable_gauge"),
            enable_apex_synthesis=cfg_json.get("enable_apex_synthesis"),
            enable_10tf_fusion=bool(cfg_json.get("enable_10tf_fusion", False)),
            enable_obsessive_quant_toolkit=bool(
                cfg_json.get("enable_obsessive_quant_toolkit", False)
            ),
            gross_floor=float(cfg_json.get("gross_floor", 0.50)),
        )
        inner_sc.load_state_dict(sd, strict=True)
        inner_sc = inner_sc.to(device=device, dtype=torch.float32).eval()
        adapter_sc = _SessionDictPerturbAdapter(inner_sc, dims=dims, handles=handles)
        adapter_sc = adapter_sc.to(device=device, dtype=torch.float32).eval()
        info_sc = {
            "arch": f"{spec_obj.family}:{spec_obj.champion_id}",
            "checkpoint_family": str(spec_obj.family),
            "champion_id": str(spec_obj.champion_id),
            "input_mode": "session_dict",
            "d_in": None,
            "dims": dims,
            "d_macro": int(dims.get("macro_dim", 0)),
            "n_params": int(sum(p.numel() for p in adapter_sc.parameters())),
            "checkpoint": str(ckpt_path),
            "config_path": str(cfg_p),
        }
        return adapter_sc, info_sc

    # 3. Legacy `V12.5` / `V12.6` / `V12.7` flat-X checkpoints
    from run_v12_pareto_arena_and_gpu_train_fp32 import MarsTitanV12ParetoApexNet

    from mars_titan.models.mmarrs.dual_path_orthogonal_symplectic_v12_6 import (
        OrthogonalDualPathSymplecticNet,
    )
    from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (
        CompletePScalingLawConfig,
        MarsTitanScalableMoELoopNet,
    )

    def _infer_moe_cfg(prefix: str) -> tuple[CompletePScalingLawConfig, int, int]:
        d_model, d_in = (int(x) for x in sd[f"{prefix}in_proj.weight"].shape)
        exo_key = f"{prefix}cascade.exo_proj.weight"
        d_macro = int(sd[exo_key].shape[1]) if exo_key in sd else 0
        n_loops = int(sd[f"{prefix}loop_embeds"].shape[0])
        layer_pat = re.compile(rf"^{re.escape(prefix)}layers\.(\d+)\.")
        n_layers = max(int(m.group(1)) for k in sd if (m := layer_pat.match(k))) + 1
        sh_pat = re.compile(rf"^{re.escape(prefix)}layers\.0\.shared_experts\.(\d+)\.")
        n_shared = max(int(m.group(1)) for k in sd if (m := sh_pat.match(k))) + 1
        n_routed = int(sd[f"{prefix}layers.0.router.weight"].shape[0])
        d_ff_shared = int(sd[f"{prefix}layers.0.shared_experts.0.w_down.weight"].shape[1])
        d_ff_expert = int(sd[f"{prefix}layers.0.routed_experts.0.w_down.weight"].shape[1])
        use_symp = any(k.startswith(f"{prefix}symplectic_loop.") for k in sd)
        # Reconstruct use_fisher_shrinkage & top_k from checkpoint/config (NEVER filename!)
        cfg_sources: list[Mapping[str, Any]] = []
        if isinstance(raw, Mapping):
            cfg_sources.append(raw)
            for ck_k in ("model_cfg", "config", "cfg", "hparams"):
                if isinstance(raw.get(ck_k), Mapping):
                    cfg_sources.append(raw[ck_k])
        sib_cfg_p = (
            Path(config_path) if config_path is not None else ckpt_path.parent / "config.json"
        )
        if sib_cfg_p.is_file():
            try:
                parsed_m = json.loads(sib_cfg_p.read_text(encoding="utf-8"))
                if isinstance(parsed_m, Mapping):
                    cfg_sources.append(parsed_m)
                    for ck_k in ("model_cfg", "config", "cfg"):
                        if isinstance(parsed_m.get(ck_k), Mapping):
                            cfg_sources.append(parsed_m[ck_k])
            except (OSError, ValueError):
                pass
        use_fisher_val: bool | None = None
        top_k_val: int | None = None
        for src_m in cfg_sources:
            if use_fisher_val is None and "use_fisher_shrinkage" in src_m:
                use_fisher_val = bool(src_m["use_fisher_shrinkage"])
            if top_k_val is None and "top_k" in src_m and src_m["top_k"] is not None:
                top_k_val = int(src_m["top_k"])
        use_fisher = True if use_fisher_val is None else use_fisher_val
        top_k_cfg = min(int(top_k_val) if top_k_val is not None else 2, n_routed)
        cfg = CompletePScalingLawConfig(
            d_model=d_model,
            d_ff_shared=d_ff_shared,
            d_ff_expert=d_ff_expert,
            n_layers=n_layers,
            n_loops=n_loops,
            n_shared_experts=n_shared,
            n_routed_experts=n_routed,
            top_k=top_k_cfg,
            use_symplectic_loop=use_symp,
            use_fisher_shrinkage=use_fisher,
        )
        return cfg, d_in, d_macro

    if "mem_proj.weight" in sd and "deep_trunk.in_proj.weight" in sd:
        d_mem_proj, d_in = (int(x) for x in sd["mem_proj.weight"].shape)
        cfg, _, d_macro = _infer_moe_cfg("deep_trunk.")
        model: torch.nn.Module = OrthogonalDualPathSymplecticNet(
            d_in=d_in, d_macro=d_macro, cfg=cfg, d_mem_proj=d_mem_proj, drop_path=0.0
        )
        arch_name = "OrthogonalDualPathSymplecticNet"
    elif "loop_embeds" in sd and "layers.0.router.weight" in sd:
        cfg, d_in, d_macro = _infer_moe_cfg("")
        model = MarsTitanScalableMoELoopNet(d_in=d_in, d_macro=d_macro, cfg=cfg, drop_path=0.0)
        arch_name = "MarsTitanScalableMoELoopNet"
    elif "blocks.0.w_gate_up.weight" in sd and "in_proj.weight" in sd:
        d_model, d_in = (int(x) for x in sd["in_proj.weight"].shape)
        d_ff = int(sd["blocks.0.w_down.weight"].shape[1])
        blk_pat = re.compile(r"^blocks\.(\d+)\.")
        n_layers = max(int(m.group(1)) for k in sd if (m := blk_pat.match(k))) + 1
        d_macro = (
            int(sd["cascade.exo_proj.weight"].shape[1]) if "cascade.exo_proj.weight" in sd else 0
        )
        model = MarsTitanV12ParetoApexNet(
            d_in=d_in, d_macro=d_macro, d_model=d_model, d_ff=d_ff, n_layers=n_layers
        )
        arch_name = "MarsTitanV12ParetoApexNet"
    else:
        raise ValueError(
            f"Unrecognized V13 checkpoint architecture in {ckpt_path} "
            f"(sample keys={sorted(sd.keys())[:8]})"
        )

    # P1 replay fidelity: reconstruct Pack B PRE-calibration heads BEFORE strict loading.
    pre_flags = _resolve_v12_pre_head_flags(raw, sd, ckpt_path, config_path)
    head_mod = _v12_pre_head_module(model)
    if (pre_flags["pre_scale_align"] or pre_flags["pre_proper_prob_head"]) and head_mod is None:
        raise ValueError(f"{ckpt_path}: PRE-head flags present but model exposes no PRE head")
    if head_mod is not None and (pre_flags["pre_scale_align"] or pre_flags["pre_proper_prob_head"]):
        head_mod.enable_pre_calibration(
            pre_scale_align=bool(pre_flags["pre_scale_align"]),
            pre_proper_prob_head=bool(pre_flags["pre_proper_prob_head"]),
        )
    model.load_state_dict(sd, strict=True)
    model = model.to(device=device, dtype=torch.float32).eval()
    info = {
        "arch": arch_name,
        "checkpoint_family": "V12",
        "input_mode": "flat_x",
        "d_in": d_in,
        "d_macro": d_macro,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "checkpoint": str(ckpt_path),
        "pre_scale_align": bool(pre_flags["pre_scale_align"]),
        "pre_proper_prob_head": bool(pre_flags["pre_proper_prob_head"]),
        "pre_flags_source": str(pre_flags["source"]),
        "memory_warmup_sessions": 25 if hasattr(model, "init_memory_bank") else 0,
    }
    moe_cfg = getattr(model, "cfg", None) or getattr(
        getattr(model, "deep_trunk", None), "cfg", None
    )
    if moe_cfg is not None:
        info["use_fisher_shrinkage"] = bool(getattr(moe_cfg, "use_fisher_shrinkage", True))
        info["top_k"] = int(getattr(moe_cfg, "top_k", 2))
    return model, info


_FLAT_MODALITY_KEYS: tuple[str, ...] = (
    "prices",
    "fundamentals",
    "macro",
    "news",
    "charts",
    "physics_v4",
)


def _extract_input_x_and_macro(
    sess: Mapping[str, Any],
    device: torch.device,
    *,
    noise_sigma: float = 0.0,
    drop_rate: float = 0.0,
    gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Extract strict-FP32 `(X, macro)` with optional single-keyed raw feature perturbation.

    When raw modality tensors (`prices`, `fundamentals`, `macro`, `news`, `charts`, `physics_v4`)
    are present, each underlying tensor is perturbed ONCE BEFORE `_extract_session_x`, so `macro`
    inside concatenated `X` and the separate `macro` argument share the exact same realization
    while `modality_mask` stays clean/binary.
    """
    perturb = (noise_sigma > 0.0 or drop_rate > 0.0) and gen is not None
    if "x" in sess and isinstance(sess["x"], torch.Tensor):
        x_orig = sess["x"]
        m_orig = sess.get("macro")
        x = torch.nan_to_num(
            x_orig.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(-8.0, 8.0)
        mac = (
            torch.nan_to_num(
                m_orig.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0
            ).clamp(-8.0, 8.0)
            if isinstance(m_orig, torch.Tensor) and m_orig.ndim == 2
            else None
        )
        if perturb and gen is not None:
            mac_col_idx: list[int] | None = None
            if mac is not None and x.ndim == 2 and mac.ndim == 2 and x.shape[0] == mac.shape[0]:
                dm = int(mac.shape[1])
                nx_cols = int(x.shape[1])
                # 1. Explicit slice metadata when supplied (including strided slices!)
                ms_raw = sess.get("macro_slice")
                if isinstance(ms_raw, slice):
                    s0, s1, st = ms_raw.indices(nx_cols)
                    idxs = list(range(s0, s1, st))
                    if len(idxs) == dm:
                        mac_col_idx = idxs
                elif isinstance(ms_raw, (tuple, list)) and len(ms_raw) in (2, 3):
                    s_obj = (
                        slice(int(ms_raw[0]), int(ms_raw[1]))
                        if len(ms_raw) == 2
                        else slice(int(ms_raw[0]), int(ms_raw[1]), int(ms_raw[2]))
                    )
                    s0, s1, st = s_obj.indices(nx_cols)
                    idxs = list(range(s0, s1, st))
                    if len(idxs) == dm:
                        mac_col_idx = idxs
                # 2. Exact PyTorch view / storage-offset + stride binding (contiguous & strided!)
                if (
                    mac_col_idx is None
                    and isinstance(m_orig, torch.Tensor)
                    and x_orig.ndim == 2
                    and m_orig.ndim == 2
                    and x_orig.shape[0] == m_orig.shape[0]
                    and x_orig.untyped_storage().data_ptr() == m_orig.untyped_storage().data_ptr()
                    and int(x_orig.stride(0)) == int(m_orig.stride(0))
                    and int(x_orig.stride(1)) > 0
                    and int(m_orig.stride(1)) > 0
                    and int(m_orig.stride(1)) % int(x_orig.stride(1)) == 0
                ):
                    st1 = int(x_orig.stride(1))
                    step = int(m_orig.stride(1)) // st1
                    delta = int(m_orig.storage_offset()) - int(x_orig.storage_offset())
                    if delta >= 0 and delta % st1 == 0:
                        j_cand = delta // st1
                        last_col = j_cand + (dm - 1) * step if dm > 0 else j_cand
                        if 0 <= j_cand and last_col < nx_cols:
                            mac_col_idx = [j_cand + k * step for k in range(dm)]
                # 3. Fallback to value matching ONLY when the matching column block is UNIQUE
                if mac_col_idx is None and 0 < dm <= nx_cols:
                    matches = [
                        j for j in range(nx_cols - dm + 1) if torch.equal(x[:, j : j + dm], mac)
                    ]
                    if len(matches) == 1:
                        mac_col_idx = list(range(matches[0], matches[0] + dm))
            x = _perturb_feature_tensor(
                x, noise_sigma=noise_sigma, drop_rate=drop_rate, gen=gen, device=device
            )
            if mac is not None:
                if mac_col_idx is not None:
                    mac = x[:, mac_col_idx]
                else:
                    mac = _perturb_feature_tensor(
                        mac, noise_sigma=noise_sigma, drop_rate=drop_rate, gen=gen, device=device
                    )
        return x, mac

    from run_dgx_500m_1b_all_sessions_fp32 import _extract_session_x

    s_eff = dict(sess)
    if perturb and gen is not None:
        for k in _FLAT_MODALITY_KEYS:
            t = s_eff.get(k)
            if isinstance(t, torch.Tensor) and t.ndim == 2 and t.is_floating_point():
                s_eff[k] = _perturb_feature_tensor(
                    t, noise_sigma=noise_sigma, drop_rate=drop_rate, gen=gen, device=device
                )
    x = _extract_session_x(s_eff, device)
    m = s_eff.get("macro")
    mac = (
        torch.nan_to_num(
            m.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(-8.0, 8.0)
        if isinstance(m, torch.Tensor) and m.ndim == 2
        else None
    )
    return x, mac


def _model_forward_pred(
    model: torch.nn.Module,
    x: torch.Tensor,
    macro: torch.Tensor | None,
    sess: Mapping[str, Any],
    mem_bank: Any | None,
) -> torch.Tensor:
    if mem_bank is not None and "asset_ids" in sess:
        aid = sess["asset_ids"].to(device=x.device)
        out = model(x, macro=macro, asset_ids=aid, mem_bank=mem_bank)
    elif macro is not None:
        out = model(x, macro=macro)
    else:
        out = model(x)
    if isinstance(out, Mapping):
        # Canonical deployed-point accessor matching ALL PRE exporters, including V12.6 post-head.
        head_mod = _v12_pre_head_module(model)
        if (
            head_mod is not None
            and getattr(model, "deep_trunk", None) is not None
            and bool(
                getattr(head_mod, "pre_scale_align", False)
                or getattr(head_mod, "pre_proper_prob_head", False)
            )
            and hasattr(head_mod, "apply_post_head_pre_calibration")
        ):
            out = head_mod.apply_post_head_pre_calibration(dict(out))
        try:
            from mars_titan.models.mmarrs.pareto_v12_sota import deployed_point_prediction

            return deployed_point_prediction(out)
        except Exception:  # noqa: BLE001
            return out.get("y_cal", out["y_hat"])
    return out


def _safe_corr_exact(x: np.ndarray, y: np.ndarray) -> float:
    """Scale-relative Pearson correlation without low-variance opposite-sign +1 false positives."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.size < 2 or xa.size != ya.size:
        return float("nan")
    xc = xa - float(np.mean(xa))
    yc = ya - float(np.mean(ya))
    mx = float(np.max(np.abs(xc)))
    my = float(np.max(np.abs(yc)))
    if mx == 0.0 and my == 0.0:
        return 1.0 if np.allclose(xa, ya, rtol=0.0, atol=1e-12) else 0.0
    if mx == 0.0 or my == 0.0:
        return 0.0
    ux = xc / mx
    uy = yc / my
    den = math.sqrt(float(np.dot(ux, ux))) * math.sqrt(float(np.dot(uy, uy)))
    if den <= 0.0:
        return 0.0
    return float(np.clip(float(np.dot(ux, uy)) / den, -1.0, 1.0))


def _load_archived_pre_npz(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Load archived PRE `(ev_day, ev_aid, ev_pred, ev_raw_nan_count)` without dtype coercion."""
    with np.load(str(path), allow_pickle=False) as z_a:
        a_day = np.asarray(z_a["ev_day"])
        a_aid = np.asarray(z_a["ev_aid"])
        a_pred = np.asarray(z_a["ev_pred"], dtype=np.float64)
        raw_nan = (
            _parse_scalar_int(z_a["ev_raw_nan_count"], name=f"{path}:ev_raw_nan_count")
            if "ev_raw_nan_count" in z_a.files
            else 0
        )
    return a_day, a_aid, a_pred, raw_nan


def _unique_ckpt_key(ck_p: Path, all_paths: Sequence[Path], used: set[str]) -> str:
    """Assign a collision-free result key for Protocol 9b checkpoints (never collide stems)."""
    stems = [p.stem for p in all_paths]
    if stems.count(ck_p.stem) == 1 and ck_p.stem not in used:
        used.add(ck_p.stem)
        return ck_p.stem
    parent_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", ck_p.parent.name).strip("_") or "root"
    cand = f"{parent_slug}__{ck_p.stem}"
    if cand in used:
        parts = [re.sub(r"[^A-Za-z0-9_.-]+", "_", p).strip("_") for p in ck_p.parts[-3:-1]]
        cand = "__".join([p for p in parts if p] + [ck_p.stem])
    base = cand
    idx = 2
    while cand in used:
        cand = f"{base}__{idx}"
        idx += 1
    used.add(cand)
    return cand


def run_real_input_x_perturbation(
    model: torch.nn.Module,
    sessions: Sequence[Mapping[str, Any]],
    *,
    market: str,
    device: torch.device,
    noise_sigmas: Sequence[float] = (0.01, 0.05, 0.10),
    dropout_rates: Sequence[float] = (0.05, 0.10, 0.20),
    seed: int = 2026,
    max_sessions: int | None = None,
    warmup_sessions: Sequence[Mapping[str, Any]] | None = None,
    archived_pre: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    archived_raw_nan_count: int = 0,
    replay_min_corr: float = 0.999,
    replay_max_abs_tol: float = 1e-3,
    strict_replay: bool = False,
) -> dict[str, Any]:
    """Protocol 9b: True input-`X` feature perturbation via strict-FP32 model forward inference.

    Replay fidelity (P1): `warmup_sessions` (strictly earlier days) are replayed CLEAN before
    every pass to warm stateful models exactly like the producer (V12.6 memory bank: last 25;
    window rivals: last `lookback - 1`). Flat V12 models perturb BOTH `X` and `macro`. The scorer
    excludes padded/invalid targets (`target_valid_mask`, horizon mask, non-finite). When
    `archived_pre = (day, aid, pred)` is supplied, the clean pass must reproduce the archived PRE
    forecasts on `(day, aid)` (corr >= `replay_min_corr`, full coverage) before perturbations
    are declared interpretable.

    Perturbs raw input feature tensors `X` BEFORE forward inference (Gaussian noise scaled to each
    feature's cross-sectional std + random feature dropout), measuring exact RankIC, Net Sharpe 1x,
    MAE, prediction correlation vs clean pass, retention %, and NaN count.
    Supports V12.5/6/7 flat-X models, F1..F5/3MEM/OMNI session-dict adapters, and `rivals_v13`
    window/official/ridge adapters.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.eval()
    sess_list = list(sessions[:max_sessions] if max_sessions is not None else sessions)
    if not sess_list:
        raise ValueError("run_real_input_x_perturbation requires at least 1 session")

    # Fail-closed < 2024 seal check on every evaluated session (missing day_int is rejected!)
    for idx_s, s in enumerate(sess_list):
        if "day_int" not in s:
            raise ValueError(
                f"SEALED 2024+ HOLDOUT CHECK FAILED: missing 'day_int' in session index {idx_s}"
            )
        d_raw = s["day_int"]
        d_i = int(d_raw.item()) if isinstance(d_raw, torch.Tensor) else int(d_raw)
        if d_i >= SEALED_HOLDOUT_EPOCH_DAY:
            raise ValueError(f"SEALED 2024+ HOLDOUT VIOLATION in input-X session day={d_i}")

    def _day_of(sess_m: Mapping[str, Any]) -> int:
        d_r = sess_m["day_int"]
        return int(d_r.item()) if isinstance(d_r, torch.Tensor) else int(d_r)

    # Chronological order is validated BEFORE any stateful update.
    eval_days = [_day_of(s) for s in sess_list]
    if any(b <= a for a, b in zip(eval_days[:-1], eval_days[1:], strict=True)):
        raise ValueError("Protocol 9b sessions must have strictly increasing day_int")
    warm_list = list(warmup_sessions or [])
    for w_s in warm_list:
        if "day_int" not in w_s:
            raise ValueError("Protocol 9b warmup session missing 'day_int'")
    warm_days = [_day_of(w) for w in warm_list]
    if any(b <= a for a, b in zip(warm_days[:-1], warm_days[1:], strict=True)):
        raise ValueError("Protocol 9b warmup sessions must have strictly increasing day_int")
    if warm_days and warm_days[-1] >= eval_days[0]:
        raise ValueError("Protocol 9b warmup sessions must strictly precede the first eval day")

    ppy = 252.0 if str(market).strip().upper() in ("CN", "US") else 365.0
    use_session_adapter = hasattr(model, "forward_perturbed_session")
    if hasattr(model, "warmup_session") and hasattr(model, "lookback"):
        required_warmup = max(int(getattr(model, "lookback", 1)) - 1, 0)
        warm_used = warm_list[-required_warmup:] if (warm_list and required_warmup > 0) else []
    elif hasattr(model, "warmup_session"):
        # Stateful session-dict adapters honor ALL supplied prior warmup sessions!
        required_warmup = max(int(getattr(model, "required_warmup_sessions", 0) or 0), 0)
        warm_used = list(warm_list)
    elif (not use_session_adapter) and hasattr(model, "init_memory_bank"):
        required_warmup = 25
        warm_used = warm_list[-required_warmup:]
    else:
        required_warmup = 0
        warm_used = []
    warmup_sufficient = len(warm_used) >= required_warmup

    def _run_pass(noise_sigma: float, drop_rate: float, run_seed: int) -> dict[str, Any]:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(run_seed)
        if hasattr(model, "init_perturbation_state"):
            model.init_perturbation_state()
        mem_bank = (
            model.init_memory_bank()
            if (not use_session_adapter and hasattr(model, "init_memory_bank"))
            else None
        )
        with torch.no_grad():
            for w_s in warm_used:
                if hasattr(model, "warmup_session"):
                    model.warmup_session(w_s, device=device)
                elif mem_bank is not None:
                    x_w, mac_w = _extract_input_x_and_macro(w_s, device)
                    _ = _model_forward_pred(model, x_w, mac_w, w_s, mem_bank)
        preds_l, ys_l, vols_l, advs_l, aids_l = [], [], [], [], []
        tvs_l: list[np.ndarray] = []
        days_l: list[np.ndarray] = []
        ics_l: list[np.ndarray] = []
        invs_l: list[np.ndarray] = []
        has_any_ic = False
        has_any_inv = False
        bounds: list[tuple[int, int]] = []
        off = 0
        nan_count = 0
        with torch.no_grad():
            for s in sess_list:
                if use_session_adapter:
                    p_t = model.forward_perturbed_session(
                        s,
                        noise_sigma=float(noise_sigma),
                        drop_rate=float(drop_rate),
                        gen=gen,
                        device=device,
                    )
                else:
                    x, mac = _extract_input_x_and_macro(
                        s,
                        device,
                        noise_sigma=float(noise_sigma),
                        drop_rate=float(drop_rate),
                        gen=gen,
                    )
                    p_t = _model_forward_pred(model, x, mac, s, mem_bank)
                nan_count += int((~torch.isfinite(p_t)).sum().item())
                p_np = (
                    torch.nan_to_num(p_t, nan=0.0)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                    .reshape(-1)
                )
                y_t = s["target_returns"]
                y_np = (
                    (y_t[:, 0] if y_t.ndim == 2 else y_t)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                    .reshape(-1)
                )
                n_a = len(p_np)
                # Scorer validity: fail-closed target_valid_mask + finite label + horizon-1 mask.
                tv_np = np.isfinite(y_np)
                tvm = s.get("target_valid_mask")
                if tvm is not None:
                    tvm_arr = tvm.detach().cpu().numpy() if isinstance(tvm, torch.Tensor) else tvm
                    tv_np &= validate_bool_mask(tvm_arr, n_a, name="p9b:target_valid_mask")
                hm = s.get("horizon_mask")
                if hm is not None:
                    n_hor = int(y_t.shape[1]) if y_t.ndim == 2 else 1
                    hm_b = _validate_horizon_mask(hm, n_a, n_hor, name="p9b:horizon_mask")
                    if hm_b.ndim == 2:
                        tv_np &= hm_b[:, 0]
                    elif y_t.ndim == 2 or int(hm_b.size) == 1:
                        if not bool(hm_b[0]):
                            tv_np &= False
                    else:
                        tv_np &= hm_b
                # Preserve finite raw returns on ~tv_np so CN limit-lock matches the direct path
                # while _compute_session_portfolio_series zeroes unresolved returns for P&L/scoring.
                y_np = np.nan_to_num(y_np, nan=0.0, posinf=0.0, neginf=0.0)
                tvs_l.append(tv_np)
                days_l.append(np.full(n_a, _day_of(s), dtype=np.int64))
                v_np = (
                    s["realized_vol"].detach().cpu().numpy().astype(np.float64).reshape(-1)
                    if "realized_vol" in s
                    else np.full(n_a, 0.02, dtype=np.float64)
                )
                a_np = (
                    s["adv_usd"].detach().cpu().numpy().astype(np.float64).reshape(-1)
                    if "adv_usd" in s
                    else np.full(n_a, 5e7, dtype=np.float64)
                )
                if "asset_ids" in s and s["asset_ids"] is not None:
                    aid_raw = s["asset_ids"]
                    if isinstance(aid_raw, torch.Tensor):
                        if (
                            aid_raw.dtype == torch.bool
                            or aid_raw.is_floating_point()
                            or aid_raw.is_complex()
                        ):
                            raise ValueError(
                                f"Protocol 9b: live asset_ids must have integer dtype, got "
                                f"{aid_raw.dtype} (fail-closed)"
                            )
                        id_np = (
                            aid_raw.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
                        )
                    else:
                        aid_arr = np.asarray(aid_raw)
                        if aid_arr.dtype == np.bool_ or not np.issubdtype(
                            aid_arr.dtype, np.integer
                        ):
                            raise ValueError(
                                f"Protocol 9b: live asset_ids must have integer dtype, got "
                                f"{aid_arr.dtype} (fail-closed)"
                            )
                        id_np = aid_arr.astype(np.int64, copy=False).reshape(-1)
                    if id_np.shape[0] != n_a:
                        raise ValueError(
                            f"Protocol 9b: live asset_ids length {id_np.shape[0]} != {n_a} "
                            "(fail-closed)"
                        )
                else:
                    id_np = np.arange(n_a, dtype=np.int64)
                if "is_crypto" in s and s["is_crypto"] is not None:
                    ic_raw = s["is_crypto"]
                    ic_arr = (
                        ic_raw.detach().cpu().numpy()
                        if isinstance(ic_raw, torch.Tensor)
                        else ic_raw
                    )
                    ic_np = validate_bool_mask(ic_arr, n_a, name="p9b:is_crypto")
                    has_any_ic = True
                else:
                    ic_np = np.zeros(n_a, dtype=bool)
                inv_raw = s.get("is_investable_liq", s.get("investable"))
                if inv_raw is not None:
                    inv_arr = (
                        inv_raw.detach().cpu().numpy()
                        if isinstance(inv_raw, torch.Tensor)
                        else inv_raw
                    )
                    inv_np = validate_bool_mask(inv_arr, n_a, name="p9b:investable")
                    has_any_inv = True
                else:
                    inv_np = np.ones(n_a, dtype=bool)

                preds_l.append(p_np)
                ys_l.append(y_np)
                vols_l.append(v_np)
                advs_l.append(a_np)
                aids_l.append(id_np)
                ics_l.append(ic_np)
                invs_l.append(inv_np)
                bounds.append((off, off + n_a))
                off += n_a

        pred_all = np.concatenate(preds_l)
        y_all = np.concatenate(ys_l)
        vol_all = np.concatenate(vols_l)
        adv_all = np.concatenate(advs_l)
        aid_all = np.concatenate(aids_l)
        inv_all = np.concatenate(invs_l)
        tv_all = np.concatenate(tvs_l)
        port = _compute_session_portfolio_series(
            pred=pred_all,
            y=y_all,
            vol=vol_all,
            adv=adv_all,
            aid=aid_all,
            bounds=bounds,
            market=market,
            is_crypto=np.concatenate(ics_l) if has_any_ic else None,
            investable=inv_all if has_any_inv else None,
            target_valid=tv_all,
        )
        n_scored = int(np.sum(tv_all))
        ic_fin = port["sess_ic"][np.isfinite(port["sess_ic"])]
        ic_m = float(np.mean(ic_fin)) if ic_fin.size else (float("nan") if n_scored == 0 else 0.0)
        sd_r = float(np.std(port["net_1x"], ddof=1)) if len(port["net_1x"]) >= 2 else 0.0
        sr1 = float(np.mean(port["net_1x"]) / sd_r * math.sqrt(ppy)) if sd_r > 1e-12 else 0.0
        mae_fin = port["sess_mae"][np.isfinite(port["sess_mae"])]
        mae = float(np.mean(mae_fin)) if mae_fin.size else float("nan")
        return {
            "pred": pred_all,
            "day": np.concatenate(days_l),
            "aid": aid_all,
            "investable": inv_all,
            "n_scored_obs": n_scored,
            "rank_ic": ic_m,
            "sharpe_1x": sr1,
            "session_mae": mae,
            "nan_count": nan_count,
            "n_sessions": len(bounds),
            "n_obs": len(pred_all),
        }

    arch_raw_nan_int = _parse_scalar_int(
        archived_raw_nan_count, name="Protocol 9b:archived_raw_nan_count"
    )
    clean = _run_pass(0.0, 0.0, seed)
    clean_pred = clean["pred"]
    replay: dict[str, Any] = {"verified": None, "reason": "no_archived_pre_supplied"}
    if archived_pre is not None:
        from scipy import stats as _sp_stats

        a_day_raw, a_aid_raw, a_pred_raw = (np.asarray(v) for v in archived_pre)
        if not np.issubdtype(a_day_raw.dtype, np.integer):
            raise ValueError(
                f"archived_pre day must have integer dtype, got {a_day_raw.dtype} (fail-closed)"
            )
        if not np.issubdtype(a_aid_raw.dtype, np.integer):
            raise ValueError(
                f"archived_pre aid must have integer dtype, got {a_aid_raw.dtype} (fail-closed)"
            )
        a_day = a_day_raw.astype(np.int64, copy=False).reshape(-1)
        a_aid = a_aid_raw.astype(np.int64, copy=False).reshape(-1)
        a_pred = np.asarray(a_pred_raw, dtype=np.float64).reshape(-1)
        if not (a_day.shape == a_aid.shape == a_pred.shape):
            raise ValueError("archived_pre arrays (day, aid, pred) must have identical lengths")
        lut: dict[tuple[int, int], float] = {}
        dup_keys = 0
        for d, a, pv in zip(a_day.tolist(), a_aid.tolist(), a_pred.tolist(), strict=True):
            kk = (int(d), int(a))
            if kk in lut:
                dup_keys += 1
            lut[kk] = float(pv)
        keys = list(zip(clean["day"].tolist(), clean["aid"].tolist(), strict=True))
        replayed_day_set = {int(d) for d, _ in keys}
        arch_day_set = {int(k[0]) for k in lut}
        extra_arch_days = len(arch_day_set - replayed_day_set) if max_sessions is None else 0
        arch_keys_on_days = {k for k in lut if k[0] in replayed_day_set}
        replayed_key_set = set(keys)
        extra_arch = len(arch_keys_on_days - replayed_key_set)
        missing_arch = len(replayed_key_set - arch_keys_on_days)
        hit = np.array([(int(d), int(a)) in lut for d, a in keys], dtype=bool)
        arch_v = np.array([lut.get((int(d), int(a)), np.nan) for d, a in keys], dtype=np.float64)
        n_match = int(hit.sum())
        arch_fin = bool(np.all(np.isfinite(arch_v[hit]))) if n_match else False
        min_daily_pearson = float("nan")
        min_daily_spearman = float("nan")
        min_daily_inv_pearson = float("nan")
        min_daily_inv_spearman = float("nan")
        if n_match >= 2 and arch_fin:
            c_v, a_v = clean_pred[hit], arch_v[hit]
            corr_r = _safe_corr_exact(c_v, a_v)
            max_abs = float(np.max(np.abs(c_v - a_v)))
            # Per-day cross-sectional Pearson & Spearman correlation gate over BOTH all matched
            # rows AND strictly investable rows (rejects investable-pair ranking reversals!).
            day_arr = clean["day"][hit]
            inv_hit = np.asarray(clean["investable"], dtype=bool)[hit]
            daily_p: list[float] = []
            daily_s: list[float] = []
            daily_inv_p: list[float] = []
            daily_inv_s: list[float] = []
            for d_u in sorted(set(day_arr.tolist())):
                dm = day_arr == d_u
                if int(dm.sum()) >= 2:
                    cd_v, ad_v = c_v[dm], a_v[dm]
                    dc_span = float(np.max(np.abs(cd_v - float(np.mean(cd_v)))))
                    da_span = float(np.max(np.abs(ad_v - float(np.mean(ad_v)))))
                    if dc_span > 0.0 or da_span > 0.0:
                        daily_p.append(_safe_corr_exact(cd_v, ad_v))
                        daily_s.append(
                            _safe_corr_exact(_sp_stats.rankdata(cd_v), _sp_stats.rankdata(ad_v))
                        )
                dm_inv = dm & inv_hit
                if int(dm_inv.sum()) >= 2:
                    ci_v, ai_v = c_v[dm_inv], a_v[dm_inv]
                    ic_span = float(np.max(np.abs(ci_v - float(np.mean(ci_v)))))
                    ia_span = float(np.max(np.abs(ai_v - float(np.mean(ai_v)))))
                    if ic_span > 0.0 or ia_span > 0.0:
                        daily_inv_p.append(_safe_corr_exact(ci_v, ai_v))
                        daily_inv_s.append(
                            _safe_corr_exact(_sp_stats.rankdata(ci_v), _sp_stats.rankdata(ai_v))
                        )
            if daily_p:
                min_daily_pearson = float(min(daily_p))
            if daily_s:
                min_daily_spearman = float(min(daily_s))
            if daily_inv_p:
                min_daily_inv_pearson = float(min(daily_inv_p))
            if daily_inv_s:
                min_daily_inv_spearman = float(min(daily_inv_s))
        else:
            corr_r, max_abs = float("nan"), float("nan")
        reasons_r: list[str] = []
        if int(clean["nan_count"]) != 0:
            reasons_r.append(f"nonfinite_clean_predictions({int(clean['nan_count'])})")
        if arch_raw_nan_int != 0:
            reasons_r.append(f"archived_raw_nan_count({arch_raw_nan_int})")
        if dup_keys > 0:
            reasons_r.append(f"duplicate_archive_keys({dup_keys})")
        if len(replayed_key_set) != len(keys):
            reasons_r.append("duplicate_replayed_keys")
        if missing_arch > 0:
            reasons_r.append(f"missing_archive_keys({missing_arch})")
        if extra_arch > 0:
            reasons_r.append(f"extra_archive_keys_on_replayed_days({extra_arch})")
        if extra_arch_days > 0:
            reasons_r.append(f"extra_archive_days({extra_arch_days})")
        if not arch_fin:
            reasons_r.append("nonfinite_archive_predictions")
        if not (math.isfinite(corr_r) and corr_r >= float(replay_min_corr)):
            reasons_r.append(f"corr_below_min({corr_r})")
        if math.isfinite(min_daily_pearson) and min_daily_pearson < float(replay_min_corr):
            reasons_r.append(f"daily_pearson_below_min({min_daily_pearson})")
        if math.isfinite(min_daily_spearman) and min_daily_spearman < float(replay_min_corr):
            reasons_r.append(f"daily_spearman_below_min({min_daily_spearman})")
        if math.isfinite(min_daily_inv_pearson) and min_daily_inv_pearson < float(replay_min_corr):
            reasons_r.append(f"daily_investable_pearson_below_min({min_daily_inv_pearson})")
        if math.isfinite(min_daily_inv_spearman) and min_daily_inv_spearman < float(
            replay_min_corr
        ):
            reasons_r.append(f"daily_investable_spearman_below_min({min_daily_inv_spearman})")
        if not (math.isfinite(max_abs) and max_abs <= float(replay_max_abs_tol)):
            reasons_r.append(f"max_abs_err_above_tol({max_abs}>{replay_max_abs_tol})")
        ok = len(reasons_r) == 0
        replay = {
            "verified": ok,
            "reason": "ok" if ok else "; ".join(reasons_r),
            "n_obs": len(keys),
            "n_matched": n_match,
            "duplicate_archive_keys": dup_keys,
            "extra_archive_keys": extra_arch,
            "extra_archive_days": extra_arch_days,
            "archived_raw_nan_count": arch_raw_nan_int,
            "corr_vs_archived_pre": corr_r,
            "min_daily_pearson_vs_archived_pre": min_daily_pearson,
            "min_daily_spearman_vs_archived_pre": min_daily_spearman,
            "min_daily_investable_pearson_vs_archived_pre": min_daily_inv_pearson,
            "min_daily_investable_spearman_vs_archived_pre": min_daily_inv_spearman,
            "max_abs_diff_vs_archived_pre": max_abs,
            "min_corr_required": float(replay_min_corr),
            "max_abs_tol": float(replay_max_abs_tol),
        }
    no_scored_obs = int(clean["n_scored_obs"]) <= 0
    if not warmup_sufficient or no_scored_obs:
        interpretable: bool | None = False
    elif archived_pre is not None:
        interpretable = bool(replay["verified"])
    else:
        interpretable = None
    if strict_replay and interpretable is not True:
        reason_str = "zero_scored_observations" if no_scored_obs else replay.get("reason")
        raise RuntimeError(
            f"FAIL-CLOSED Protocol 9b strict_replay violation: verified={replay.get('verified')}, "
            f"n_scored_obs={int(clean['n_scored_obs'])}, "
            f"warmup={len(warm_used)}/{required_warmup}, reason={reason_str}"
        )
    base_ic = max(abs(clean["rank_ic"]), 1e-6) if math.isfinite(clean["rank_ic"]) else 1e-6
    base_sr = max(abs(clean["sharpe_1x"]), 1e-6) if math.isfinite(clean["sharpe_1x"]) else 1e-6

    def _summarize(tag_res: dict[str, Any]) -> dict[str, Any]:
        p_cur = tag_res["pred"]
        corr = _safe_corr_exact(clean_pred, p_cur)
        if not math.isfinite(corr):
            corr = 0.0
        return {
            "rank_ic": round(float(tag_res["rank_ic"]), 5),
            "sharpe_1x": round(float(tag_res["sharpe_1x"]), 4),
            "session_mae": round(float(tag_res["session_mae"]), 6),
            "pred_corr_vs_clean": round(corr, 5),
            "ic_retention_pct": round(100.0 * tag_res["rank_ic"] / base_ic, 2)
            if (math.isfinite(clean["rank_ic"]) and clean["rank_ic"] > 0.0)
            else 0.0,
            "sharpe_retention_pct": round(100.0 * tag_res["sharpe_1x"] / base_sr, 2)
            if (math.isfinite(clean["sharpe_1x"]) and clean["sharpe_1x"] > 0.0)
            else 0.0,
            "nan_count": int(tag_res["nan_count"]),
        }

    def _pert_key(prefix: str, val: float, used: set[str]) -> str:
        pct = float(val) * 100.0
        if abs(pct - round(pct)) <= 1e-9:
            cand = f"{prefix}_{int(round(pct))}pct"
        else:
            cand = f"{prefix}_{pct:.6g}pct".replace("-", "m")
        base_c = cand
        dup_i = 2
        while cand in used:
            cand = f"{base_c}__dup{dup_i}"
            dup_i += 1
        used.add(cand)
        return cand

    perturbations: dict[str, Any] = {}
    used_pert_keys: set[str] = set()
    total_pert_nan = 0
    for idx_s, sigma in enumerate(noise_sigmas, start=1):
        res_n = _run_pass(float(sigma), 0.0, seed + 100 * idx_s)
        total_pert_nan += int(res_n["nan_count"])
        perturbations[_pert_key("input_x_gauss", float(sigma), used_pert_keys)] = _summarize(res_n)
    for idx_d, dr in enumerate(dropout_rates, start=1):
        res_d = _run_pass(0.0, float(dr), seed + 1000 + 100 * idx_d)
        total_pert_nan += int(res_d["nan_count"])
        perturbations[_pert_key("input_x_feature_dropout", float(dr), used_pert_keys)] = _summarize(
            res_d
        )

    if total_pert_nan > 0:
        interpretable = False
        if strict_replay:
            raise RuntimeError(
                f"FAIL-CLOSED Protocol 9b strict_replay violation: "
                f"nonfinite_perturbed_predictions({total_pert_nan})"
            )

    return {
        "market": market,
        "device": str(device),
        "strict_fp32": True,
        "n_sessions": clean["n_sessions"],
        "n_obs": clean["n_obs"],
        "n_scored_obs": int(clean["n_scored_obs"]),
        "n_warmup_sessions": len(warm_used),
        "required_warmup_sessions": required_warmup,
        "warmup_sufficient": warmup_sufficient,
        "clean_replay_vs_archived_pre": replay,
        "perturbations_interpretable": interpretable,
        "clean_baseline": {
            "rank_ic": round(float(clean["rank_ic"]), 5),
            "sharpe_1x": round(float(clean["sharpe_1x"]), 4),
            "session_mae": round(float(clean["session_mae"]), 6),
            "nan_count": int(clean["nan_count"]),
        },
        "perturbations": perturbations,
    }


def _load_matching_v13_eval_sessions(
    *,
    market: str,
    arm: str,
    data_root: Path,
    expected_d_in: int | None = None,
    input_mode: str = "flat_x",
    expected_dims: Mapping[str, int] | None = None,
) -> tuple[Any, str]:
    """Load V13/V14 eval sessions matching checkpoint input contract (`verified` vs `none`)."""
    ev_s, mode_label, _ = _load_v13_eval_and_warmup_sessions(
        market=market,
        arm=arm,
        data_root=data_root,
        expected_d_in=expected_d_in,
        input_mode=input_mode,
        expected_dims=expected_dims,
        n_warmup=0,
    )
    return ev_s, mode_label


def _load_v13_eval_and_warmup_sessions(
    *,
    market: str,
    arm: str,
    data_root: Path,
    expected_d_in: int | None = None,
    input_mode: str = "flat_x",
    expected_dims: Mapping[str, int] | None = None,
    n_warmup: int = 25,
) -> tuple[Any, str, list[Any]]:
    """Eval sessions + the `n_warmup` sessions immediately preceding eval (end of `cal`)."""
    from mars_titan.data.dataset_v13 import build_block_transforms, load_v13_splits

    mkt_u = str(market).strip().upper()
    if mkt_u == "CRYPTO":
        arm_ds = "v14_crypto_24x7"
    elif arm == "window_2020_2023":
        arm_ds = "v14_window_2020_2023"
    elif arm == "moderno":
        arm_ds = "v13_moderno_2000"
    else:
        arm_ds = "v13_continuo_1926"

    def _warm(splits_m: Mapping[str, Any]) -> list[Any]:
        if int(n_warmup) <= 0:
            return []
        prev = list(splits_m.get("cal") or [])
        return prev[-int(n_warmup) :]

    for mode_label, transforms in (
        ("verified_blocks", list(build_block_transforms(mkt_u, data_root, dataset_arm=arm_ds))),
        ("no_blocks", []),
    ):
        splits = load_v13_splits(mkt_u, arm_ds, data_root, transforms=transforms)
        ev_s = splits["eval"]
        if len(ev_s) == 0:
            continue
        s0 = ev_s[0]
        if input_mode == "session_dict":
            if expected_dims is not None and "physics_dim" in expected_dims:
                got_dims = _infer_dims_from_session(s0)
                if got_dims["physics_dim"] == int(expected_dims["physics_dim"]):
                    return ev_s, mode_label, _warm(splits)
            else:
                return ev_s, mode_label, _warm(splits)
        elif input_mode == "rivals_v13":
            if expected_d_in is None:
                return ev_s, mode_label, _warm(splits)
            from mars_titan.models.rivals_v13.data import _extract_feature_and_ctx_arrays

            x_np, ctx_np = _extract_feature_and_ctx_arrays(s0)
            f_raw = int(x_np.shape[-1])
            c_raw = int(ctx_np.shape[-1])
            if expected_d_in in (f_raw + 1, f_raw, f_raw + c_raw):
                return ev_s, mode_label, _warm(splits)
        else:
            from run_dgx_500m_1b_all_sessions_fp32 import _extract_session_x

            d_got = int(_extract_session_x(s0, torch.device("cpu")).shape[-1])
            if expected_d_in is None or d_got == int(expected_d_in):
                return ev_s, mode_label, _warm(splits)
    raise ValueError(
        f"Could not match checkpoint (mode={input_mode!r}, d_in={expected_d_in}, "
        f"dims={expected_dims}) for {mkt_u}/{arm_ds} under {data_root}"
    )


def validate_strict_all_models_coverage(
    market_arms_out: Mapping[str, Mapping[str, Any]],
    discovered: Mapping[tuple[str, str], Mapping[str, Sequence[DiscoveredRun]]] | None = None,
    *,
    required_metrics: Sequence[str] = REQUIRED_44_METRICS,
    expected_roster: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Fail-closed 100% 44-metric coverage validator across ALL families/models/variations/rivals.

    P0-3 fail-closed rules: an empty output (`{}`), an empty discovered roster, an arm with zero
    audited models, or an empty `required_metrics` list is a VIOLATION (never a vacuous pass).
    `expected_roster` (`{"<MKT>__<arm>": [model_id, ...]}`) declares the market/arm/model/seed
    roster explicitly; every declared arm and model must be present and audited. A VaR p-value
    may be NaN only when the corresponding `*_testable` flag explicitly declares it unavailable.

    Verifies:
      - Zero skipped models across every discovered `(market, arm)` bucket.
      - 100% of discovered `ours` + `rivals` runs are present in `our_models` / `external_rivals`.
      - Every audited model has 0 NaNs, 0 quantile crossings, and 100% finite values across ALL
        `required_metrics` (45 metrics >= 44 required).
      - On mixed Equity+Crypto arms, ALL 3 views (`unified`, `equities_only`, `crypto_only`) cover
        100% of audited models with 100% finite `required_metrics`.
    """
    violations: list[str] = []
    per_arm_summary: dict[str, Any] = {}
    req = tuple(required_metrics)
    if not req:
        violations.append("empty required_metrics roster (fail-closed)")
    if not market_arms_out:
        violations.append("no market_arm was audited (empty output, fail-closed)")
    if discovered is not None and not any(
        len(b.get("ours", ())) + len(b.get("rivals", ())) for b in discovered.values()
    ):
        violations.append("discovered roster is empty (fail-closed)")
    if expected_roster is not None:
        if not expected_roster:
            violations.append("expected_roster is empty (fail-closed)")
        for arm_key_e, ids_e in sorted(expected_roster.items()):
            if not list(ids_e):
                violations.append(f"{arm_key_e}: expected_roster declares zero models")
            adata_e = market_arms_out.get(arm_key_e)
            if adata_e is None:
                violations.append(f"{arm_key_e}: declared in expected_roster but not audited")
                continue
            got_e = {
                str(r["model_id"])
                for r in list(adata_e.get("our_models") or [])
                + list(adata_e.get("external_rivals") or [])
            }
            miss_e = sorted({str(x) for x in ids_e} - got_e)
            if miss_e:
                violations.append(
                    f"{arm_key_e}: {len(miss_e)} expected_roster model(s) not audited: {miss_e[:8]}"
                )

    # VaR p-values may be NaN ONLY when the producer explicitly declared them untestable.
    _declared_unavailable = {
        "var05_rate": "var05_kupiec_testable",
        "var05_kupiec_p": "var05_kupiec_testable",
        "var05_christoffersen_p": "var05_chr_testable",
        "var05_cc_p": "var05_cc_testable",
    }

    def _check_metrics_dict(
        label: str,
        m42: Mapping[str, Any],
    ) -> int:
        missing_or_nan: list[str] = []
        for mk in req:
            val = m42.get(mk)
            t_key = _declared_unavailable.get(mk)
            declared_unavail = (
                t_key is not None and m42.get(t_key) is not None and not bool(m42[t_key])
            )
            if val is None:
                if declared_unavail:
                    continue
                missing_or_nan.append(mk)
                continue
            fv = float(val)
            if math.isinf(fv):
                missing_or_nan.append(mk)
                continue
            if not math.isfinite(fv):
                if declared_unavail:
                    continue
                missing_or_nan.append(mk)
        if missing_or_nan:
            violations.append(
                f"{label}: missing/non-finite metrics ({len(missing_or_nan)}): {missing_or_nan[:8]}"
            )
        return len(missing_or_nan)

    if discovered is not None:
        for (mkt, arm), buckets in sorted(discovered.items()):
            n_exp = len(buckets.get("ours", ())) + len(buckets.get("rivals", ()))
            arm_key = f"{mkt}__{arm}"
            if n_exp == 0:
                violations.append(
                    f"{arm_key}: requested market_arm discovered 0 runs (fail-closed)"
                )
            if arm_key not in market_arms_out:
                violations.append(
                    f"{arm_key}: discovered {n_exp} runs but market_arm missing from output"
                )

    total_models_checked = 0
    for arm_key, adata in sorted(market_arms_out.items()):
        manifest = adata.get("alignment_manifest") or {}
        skipped = list(manifest.get("skipped") or [])
        if skipped:
            violations.append(
                f"{arm_key}: {len(skipped)} skipped model(s): "
                f"{[s.get('model_id') for s in skipped[:8]]}"
            )

        ours_aud = list(adata.get("our_models") or [])
        riv_aud = list(adata.get("external_rivals") or [])
        all_aud = ours_aud + riv_aud
        total_models_checked += len(all_aud)
        if not all_aud:
            violations.append(f"{arm_key}: zero audited models (fail-closed)")

        audited_ids = {str(r["model_id"]) for r in all_aud}
        if discovered is not None:
            mkt_s = str(adata.get("market") or "").strip()
            arm_s = str(adata.get("arm") or "").strip()
            parts_k = arm_key.split("__", 1)
            if not mkt_s or not arm_s:
                violations.append(
                    f"{arm_key}: missing payload market/arm identity metadata (fail-closed)"
                )
                if len(parts_k) == 2:
                    mkt_s = mkt_s or parts_k[0]
                    arm_s = arm_s or parts_k[1]
            elif len(parts_k) == 2 and (mkt_s != parts_k[0] or arm_s != parts_k[1]):
                violations.append(
                    f"{arm_key}: payload market/arm ({mkt_s!r},{arm_s!r}) disagrees with key"
                )
            disc_b = discovered.get((mkt_s, arm_s))
            if disc_b is not None:
                exp_ids = {
                    str(r.model_id)
                    for r in (list(disc_b.get("ours", ())) + list(disc_b.get("rivals", ())))
                }
                missing_ids = sorted(exp_ids - audited_ids)
                if missing_ids:
                    violations.append(
                        f"{arm_key}: {len(missing_ids)} discovered model(s) not audited: "
                        f"{missing_ids[:8]}"
                    )

        def _is_exact_zero_int(val: Any) -> bool:
            return (
                not isinstance(val, (bool, np.bool_))
                and isinstance(val, (int, np.integer))
                and int(val) == 0
            )

        if not _is_exact_zero_int(adata.get("total_nan_count", 0)):
            violations.append(f"{arm_key}: total_nan_count={adata.get('total_nan_count')!r} != 0")
        for m_ent in list(manifest.get("aligned") or []):
            if "raw_nan_count" in m_ent and m_ent["raw_nan_count"] is not None:
                if not _is_exact_zero_int(m_ent["raw_nan_count"]):
                    violations.append(
                        f"{arm_key}/{m_ent.get('model_id')}: "
                        f"raw_nan_count={m_ent['raw_nan_count']!r} != 0"
                    )
        if not _is_exact_zero_int(adata.get("total_quantile_crossings", 0)):
            tqx = adata.get("total_quantile_crossings")
            violations.append(f"{arm_key}: total_quantile_crossings={tqx!r} != 0")

        arm_bad_metrics = 0
        for row in all_aud:
            mid = str(row["model_id"])
            m42 = row.get("metrics_42") or {}
            if "nan_count" not in m42 or m42["nan_count"] is None:
                violations.append(
                    f"{arm_key}/{mid}: missing explicit metrics_42.nan_count evidence (fail-closed)"
                )
            elif not _is_exact_zero_int(m42["nan_count"]):
                violations.append(
                    f"{arm_key}/{mid}: metrics_42.nan_count={m42['nan_count']!r} != 0"
                )
            if "raw_nan_count" in row and row["raw_nan_count"] is not None:
                if not _is_exact_zero_int(row["raw_nan_count"]):
                    violations.append(
                        f"{arm_key}/{mid}: row raw_nan_count={row['raw_nan_count']!r} != 0"
                    )
            if "quantile_crossings" in row and row["quantile_crossings"] is not None:
                if not _is_exact_zero_int(row["quantile_crossings"]):
                    violations.append(
                        f"{arm_key}/{mid}: quantile_crossings={row['quantile_crossings']!r} != 0"
                    )
            if "quantile_crossings" in m42 and m42["quantile_crossings"] is not None:
                if not _is_exact_zero_int(m42["quantile_crossings"]):
                    qx = m42["quantile_crossings"]
                    violations.append(f"{arm_key}/{mid}: metrics_42.quantile_crossings={qx!r} != 0")
            if m42.get("quantile_levels_declared") is not True:
                violations.append(
                    f"{arm_key}/{mid}: missing/false quantile_levels_declared evidence "
                    "(fail-closed P0-1)"
                )
            arm_bad_metrics += _check_metrics_dict(f"{arm_key}/{mid}[unified]", m42)

        views_checked = ["unified"]
        acb = adata.get("asset_class_breakdown")
        if isinstance(acb, Mapping) and acb.get("has_mixed_equity_crypto"):
            slices = acb.get("slices") or {}
            for sk in ("equities_only", "crypto_only"):
                views_checked.append(sk)
                sdata = slices.get(sk)
                if not isinstance(sdata, Mapping):
                    violations.append(f"{arm_key}: missing mixed-market slice {sk!r}")
                    continue
                s_rows = list(sdata.get("our_models") or []) + list(
                    sdata.get("external_rivals") or []
                )
                s_ids = {str(r["model_id"]) for r in s_rows}
                miss_slice = sorted(audited_ids - s_ids)
                if miss_slice:
                    violations.append(
                        f"{arm_key}/{sk}: {len(miss_slice)} model(s) missing from slice: "
                        f"{miss_slice[:8]}"
                    )
                for row in s_rows:
                    sm42 = row.get("metrics_42") or {}
                    s_mid = str(row["model_id"])
                    if "nan_count" not in sm42 or sm42["nan_count"] is None:
                        violations.append(
                            f"{arm_key}/{s_mid}[{sk}]: missing explicit nan_count evidence "
                            "(fail-closed)"
                        )
                    elif not _is_exact_zero_int(sm42["nan_count"]):
                        violations.append(
                            f"{arm_key}/{s_mid}[{sk}]: nan_count={sm42['nan_count']!r} != 0"
                        )
                    if "quantile_crossings" in sm42 and sm42["quantile_crossings"] is not None:
                        if not _is_exact_zero_int(sm42["quantile_crossings"]):
                            sqx = sm42["quantile_crossings"]
                            violations.append(
                                f"{arm_key}/{s_mid}[{sk}]: quantile_crossings={sqx!r} != 0"
                            )
                    if sm42.get("quantile_levels_declared") is not True:
                        violations.append(
                            f"{arm_key}/{s_mid}[{sk}]: missing/false quantile_levels_declared "
                            "evidence (fail-closed P0-1)"
                        )
                    arm_bad_metrics += _check_metrics_dict(f"{arm_key}/{s_mid}[{sk}]", sm42)

        per_arm_summary[arm_key] = {
            "n_models_checked": len(all_aud),
            "n_skipped": len(skipped),
            "n_required_metrics": len(req),
            "n_metric_failures": arm_bad_metrics,
            "views_checked": views_checked,
        }

    if market_arms_out and total_models_checked == 0:
        violations.append("zero models checked across all market_arms (fail-closed)")
    return {
        "passed": len(violations) == 0 and total_models_checked > 0 and len(req) > 0,
        "n_required_metrics": len(req),
        "total_models_checked": total_models_checked,
        "n_violations": len(violations),
        "violations": violations,
        "per_arm": per_arm_summary,
    }


def audit_v13_market_arm(
    *,
    market: str,
    arm: str,
    ours_runs: Sequence[DiscoveredRun],
    rival_runs: Sequence[DiscoveredRun],
    n_workers: int = 8,
    save_aligned_dir: Path | None = None,
    run_all_robustness: bool = False,
    require_quantile_levels: bool = True,
) -> dict[str, Any] | None:
    """Execute complete 44-metric + robustness certification for one `(market, arm)` panel."""
    if not ours_runs and not rival_runs:
        return None

    manifest_aligned: list[dict[str, Any]] = []
    manifest_skipped: list[dict[str, Any]] = []

    # Reference panel: prefer canonical rival NPZ if present, else first MARS-TITAN NPZ
    ref_run = rival_runs[0] if rival_runs else ours_runs[0]
    ref_cal, ref_ev, _ = load_and_verify_sealed_npz(
        ref_run.path, require_quantile_levels=require_quantile_levels
    )
    struct_probs = validate_panel_structure(ref_ev, label=f"{market}/{arm} reference ev")
    if struct_probs:
        raise ValueError(
            "FAIL-CLOSED canonical evaluation panel structure violation: " + "; ".join(struct_probs)
        )
    if arm == "window_2020_2023":
        from mars_titan.data.dataset_v13 import (
            PRE_2024_EPOCH_DAY,
            WINDOW_2020_CAL_START_DAY,
            WINDOW_2020_EVAL_START_DAY,
        )

        ref_cal_d = np.asarray(ref_cal["day"], dtype=np.int64)
        ref_ev_d = np.asarray(ref_ev["day"], dtype=np.int64)
        if (
            ref_cal_d.size == 0
            or int(ref_cal_d.min()) < WINDOW_2020_CAL_START_DAY
            or int(ref_cal_d.max()) >= WINDOW_2020_EVAL_START_DAY
        ):
            raise ValueError(
                f"FAIL-CLOSED window_2020_2023 cal calendar violation in {ref_run.path}: "
                f"expected [{WINDOW_2020_CAL_START_DAY}, {WINDOW_2020_EVAL_START_DAY}), "
                f"got [{int(ref_cal_d.min()) if ref_cal_d.size else -1}, "
                f"{int(ref_cal_d.max()) if ref_cal_d.size else -1}]"
            )
        if (
            ref_ev_d.size == 0
            or int(ref_ev_d.min()) < WINDOW_2020_EVAL_START_DAY
            or int(ref_ev_d.max()) >= PRE_2024_EPOCH_DAY
        ):
            raise ValueError(
                f"FAIL-CLOSED window_2020_2023 eval calendar violation in {ref_run.path}: "
                f"expected [{WINDOW_2020_EVAL_START_DAY}, {PRE_2024_EPOCH_DAY}), "
                f"got [{int(ref_ev_d.min()) if ref_ev_d.size else -1}, "
                f"{int(ref_ev_d.max()) if ref_ev_d.size else -1}]"
            )
    min_ev_day = int(np.min(ref_ev["day"]))
    run_meta: dict[str, dict[str, Any]] = {}

    # Load and bit-exact align ALL MARS-TITAN runs (ZERO silent drops)
    ours_aligned: list[tuple[DiscoveredRun, dict[str, np.ndarray], dict[str, np.ndarray]]] = []
    ensemble_candidates: list[
        tuple[DiscoveredRun, dict[str, np.ndarray], dict[str, np.ndarray], set[int]]
    ] = []
    for run in ours_runs:
        c_a, e_a, meta = load_and_verify_sealed_npz(
            run.path, require_quantile_levels=require_quantile_levels
        )
        mism_reasons: list[str] = []
        cal_struct = validate_panel_structure(c_a, label=f"{run.model_id} cal")
        if cal_struct:
            manifest_skipped.append(
                {
                    "model_id": run.model_id,
                    "group": run.group,
                    "path": str(run.path),
                    "reason": "cal_panel_structure_invalid",
                    "mismatch_fields": cal_struct,
                }
            )
            continue
        e_s = _align_ev_to_ref(e_a, ref_ev, mism_reasons)
        if e_s is None:
            manifest_skipped.append(
                {
                    "model_id": run.model_id,
                    "group": run.group,
                    "path": str(run.path),
                    "reason": "ev_panel_mismatch",
                    "mismatch_fields": mism_reasons,
                }
            )
            continue
        run_meta[str(run.path)] = {
            "raw_nan_count": int(meta["nan_ev"]),
            "cal_raw_nan_count": int(meta["nan_cal"]),
            "input_quantile_levels": meta.get("quantile_levels"),
        }
        # Verify EVERY row of each selected calibration session strictly precedes min_ev_day!
        c_days = {
            int(c_a["day"][int(lo)])
            for lo, hi in c_a["bounds"]
            if int(hi) > int(lo) and int(np.max(c_a["day"][int(lo) : int(hi)])) < min_ev_day
        }
        c_strict = _slice_by_days(c_a, c_days) if len(c_days) >= 20 else None
        if c_strict is None:
            manifest_skipped.append(
                {
                    "model_id": run.model_id,
                    "group": run.group,
                    "path": str(run.path),
                    "reason": f"insufficient_cal_sessions({len(c_days)})",
                }
            )
            continue
        ours_aligned.append((run, c_strict, e_s))
        manifest_aligned.append(
            {
                "model_id": run.model_id,
                "group": run.group,
                "family": run.family,
                "seed": run.seed,
                "ablated_block": run.ablated_block,
                "source_tag": run.source_tag,
                "path": str(run.path),
                "n_cal_sessions": int(c_strict["bounds"].shape[0]),
                "n_ev_sessions": int(e_s["bounds"].shape[0]),
                "n_ev_obs": int(len(e_s["y"])),
                "max_cal_day": int(np.max(c_strict["day"])),
                "max_ev_day": meta["max_ev_day"],
                "raw_nan_count": meta["nan_cal"] + meta["nan_ev"],
            }
        )
        # Eligible for Grand Ensemble: non-ablated, primary seed s42 (no duplicate seed bias)
        if (
            run.ablated_block is None
            and run.seed == 42
            and not run.source_tag.startswith("timing_ab")
        ):
            ensemble_candidates.append((run, c_strict, e_s, c_days))

    # Load and bit-exact align ALL external SOTA rivals (ZERO silent drops)
    rivals_aligned: list[tuple[DiscoveredRun, dict[str, np.ndarray], dict[str, np.ndarray]]] = []
    for run in rival_runs:
        c_a, e_a, meta = load_and_verify_sealed_npz(
            run.path, require_quantile_levels=require_quantile_levels
        )
        mism_reasons: list[str] = []
        cal_struct = validate_panel_structure(c_a, label=f"{run.model_id} cal")
        if cal_struct:
            manifest_skipped.append(
                {
                    "model_id": run.model_id,
                    "group": run.group,
                    "path": str(run.path),
                    "reason": "cal_panel_structure_invalid",
                    "mismatch_fields": cal_struct,
                }
            )
            continue
        e_s = _align_ev_to_ref(e_a, ref_ev, mism_reasons)
        if e_s is None:
            manifest_skipped.append(
                {
                    "model_id": run.model_id,
                    "group": run.group,
                    "path": str(run.path),
                    "reason": "ev_panel_mismatch",
                    "mismatch_fields": mism_reasons,
                }
            )
            continue
        run_meta[str(run.path)] = {
            "raw_nan_count": int(meta["nan_ev"]),
            "cal_raw_nan_count": int(meta["nan_cal"]),
            "input_quantile_levels": meta.get("quantile_levels"),
        }
        # Verify EVERY row of each selected calibration session strictly precedes min_ev_day!
        c_days = {
            int(c_a["day"][int(lo)])
            for lo, hi in c_a["bounds"]
            if int(hi) > int(lo) and int(np.max(c_a["day"][int(lo) : int(hi)])) < min_ev_day
        }
        is_zero_ctrl = run.model_id == "Zero" or run.model_id.startswith("Zero__")
        min_req_cal = 1 if is_zero_ctrl else 20
        c_strict = _slice_by_days(c_a, c_days) if len(c_days) >= min_req_cal else None
        if c_strict is None:
            manifest_skipped.append(
                {
                    "model_id": run.model_id,
                    "group": run.group,
                    "path": str(run.path),
                    "reason": f"insufficient_cal_sessions({len(c_days)})",
                }
            )
            continue
        rivals_aligned.append((run, c_strict, e_s))
        manifest_aligned.append(
            {
                "model_id": run.model_id,
                "group": run.group,
                "family": run.family,
                "seed": run.seed,
                "source_tag": run.source_tag,
                "temporal_disclosure": run.temporal_disclosure,
                "path": str(run.path),
                "n_cal_sessions": int(c_strict["bounds"].shape[0]),
                "n_ev_sessions": int(e_s["bounds"].shape[0]),
                "n_ev_obs": int(len(e_s["y"])),
                "max_cal_day": int(np.max(c_strict["day"])),
                "max_ev_day": meta["max_ev_day"],
                "raw_nan_count": meta["nan_cal"] + meta["nan_ev"],
            }
        )

    if not ours_aligned and not rivals_aligned:
        return None

    # Propagate canonical `is_crypto` tag across any aligned run on the exact same
    # `(bounds, aid, day)` grid AND fail-closed if two models carry opposing masks!
    canonical_ic: np.ndarray | None = None
    if "is_crypto" in ref_ev and ref_ev["is_crypto"] is not None:
        canonical_ic = np.asarray(ref_ev["is_crypto"], dtype=bool).reshape(-1)
    else:
        for _, _, e_cand in ours_aligned + rivals_aligned:
            if "is_crypto" in e_cand and e_cand["is_crypto"] is not None:
                canonical_ic = np.asarray(e_cand["is_crypto"], dtype=bool).reshape(-1)
                ref_ev["is_crypto"] = canonical_ic.copy()
                break
    if canonical_ic is not None:
        for _, _, e_item in ours_aligned + rivals_aligned:
            if "is_crypto" in e_item and e_item["is_crypto"] is not None:
                if not np.array_equal(
                    np.asarray(e_item["is_crypto"], dtype=bool).reshape(-1), canonical_ic
                ):
                    raise ValueError(
                        f"FAIL-CLOSED {market}/{arm}: is_crypto differs across aligned models"
                    )
            else:
                e_item["is_crypto"] = canonical_ic.copy()

    # One canonical `investable` weighting gate mask for every model on this panel (P0-2 parity):
    # NEVER promote a single contestant's mask over a reference that omitted investable (all-True)!
    n_ref_inv_rows = int(len(ref_ev["y"]))
    has_ref_inv = "investable" in ref_ev and ref_ev["investable"] is not None
    canonical_inv = (
        np.asarray(ref_ev["investable"], dtype=bool).reshape(-1)
        if has_ref_inv
        else np.ones(n_ref_inv_rows, dtype=bool)
    )
    for _, _, e_item in ours_aligned + rivals_aligned:
        item_inv = (
            np.asarray(e_item["investable"], dtype=bool).reshape(-1)
            if "investable" in e_item and e_item["investable"] is not None
            else np.ones(n_ref_inv_rows, dtype=bool)
        )
        if item_inv.shape != canonical_inv.shape or not np.array_equal(item_inv, canonical_inv):
            raise ValueError(
                f"FAIL-CLOSED {market}/{arm}: investable differs across aligned models"
            )
        if has_ref_inv:
            e_item["investable"] = canonical_inv.copy()

    # Propagate & verify canonical `exp` across aligned runs (prevents differing VaR modes!)
    canonical_exp: np.ndarray | None = None
    if "exp" in ref_ev and ref_ev["exp"] is not None:
        canonical_exp = np.asarray(ref_ev["exp"], dtype=np.float64)
    else:
        for _, _, e_cand in ours_aligned + rivals_aligned:
            if "exp" in e_cand and e_cand["exp"] is not None:
                canonical_exp = np.asarray(e_cand["exp"], dtype=np.float64)
                ref_ev["exp"] = canonical_exp.copy()
                break
    if canonical_exp is not None:
        for _, _, e_item in ours_aligned + rivals_aligned:
            if "exp" in e_item and e_item["exp"] is not None:
                ex_f = np.asarray(e_item["exp"], dtype=np.float64)
                if (
                    ex_f.shape != canonical_exp.shape
                    or not (np.all(np.isfinite(ex_f)) and np.all(np.isfinite(canonical_exp)))
                    or not np.array_equal(ex_f, canonical_exp)
                ):
                    raise ValueError(
                        f"FAIL-CLOSED {market}/{arm}: exposures differ across aligned models"
                    )
            else:
                e_item["exp"] = canonical_exp.copy()

    # One canonical label-validity mask for every model on this panel (P0-2/P0-3 parity):
    # NEVER promote a single contestant's mask over models that omitted the mask on finite returns!
    n_ref_rows = int(len(ref_ev["y"]))
    has_ref_tv = "target_valid" in ref_ev and ref_ev["target_valid"] is not None
    canonical_tv = (
        np.asarray(ref_ev["target_valid"], dtype=bool).reshape(-1)
        if has_ref_tv
        else np.ones(n_ref_rows, dtype=bool)
    )
    for _, _, e_item in ours_aligned + rivals_aligned:
        item_tv = (
            np.asarray(e_item["target_valid"], dtype=bool).reshape(-1)
            if "target_valid" in e_item and e_item["target_valid"] is not None
            else np.ones(n_ref_rows, dtype=bool)
        )
        if item_tv.shape != canonical_tv.shape or not np.array_equal(item_tv, canonical_tv):
            raise ValueError(
                f"FAIL-CLOSED {market}/{arm}: target_valid differs across aligned models"
            )
        if has_ref_tv:
            e_item["target_valid"] = canonical_tv.copy()

    # Deduplicate ensemble candidates by `base_model_id` (1 entry per distinct architecture)
    dedup_ens: dict[
        str, tuple[DiscoveredRun, dict[str, np.ndarray], dict[str, np.ndarray], set[int]]
    ] = {}
    for run, c_a, e_s, c_days in ensemble_candidates:
        dedup_ens.setdefault(run.base_model_id, (run, c_a, e_s, c_days))
    common_cal_days = (
        set.intersection(*(v[3] for v in dedup_ens.values())) if len(dedup_ens) >= 2 else set()
    )
    cal_pool: dict[str, dict[str, np.ndarray]] = {}
    ev_pool: dict[str, dict[str, np.ndarray]] = {}
    ens_member_runs: list[DiscoveredRun] = []
    if len(common_cal_days) >= 20:
        for mid, (run_m, c_a, e_s, _) in sorted(dedup_ens.items()):
            c_s = _slice_by_days(c_a, common_cal_days)
            if c_s is not None:
                cal_pool[mid] = c_s
                ev_pool[mid] = e_s
                ens_member_runs.append(run_m)

    print(
        f"[V13-MASTER-AUDIT][{market}/{arm}] aligned={len(ours_aligned)} MARS-TITAN "
        f"(stacking {len(cal_pool)} over {len(common_cal_days)} cal sess < {min_ev_day}) "
        f"vs {len(rivals_aligned)} rivals | skipped={len(manifest_skipped)} | "
        f"ev={ref_ev['bounds'].shape[0]} sess ({len(ref_ev['y']):,} OOS obs)",
        flush=True,
    )

    tasks: list[
        tuple[
            str,
            str,
            str,
            dict[str, np.ndarray],
            dict[str, np.ndarray],
            bool,
            dict[str, Any],
            str | None,
        ]
    ] = []
    grand_weights: dict[str, float] = {}
    grand_raw_weights: dict[str, float] = {}

    # 1. Strictly `cal`-fitted Grand Ensembles (MARS-TITAN only, ZERO rivals!)
    if len(cal_pool) >= 2:
        ens_raw_nan = sum(
            int(run_meta.get(str(rm.path), {}).get("raw_nan_count", 0) or 0)
            for rm in ens_member_runs
        )
        ens_cal_raw_nan = sum(
            int(run_meta.get(str(rm.path), {}).get("cal_raw_nan_count", 0) or 0)
            for rm in ens_member_runs
        )
        stacker = GPAlphaDecayEnsembleStacker(
            market=market, risk_parity_floor=0.05, neutralize_exp=True
        )
        c_ens, e_ens = stacker.fit_and_blend(cal_pool, ev_pool)
        grand_weights = {k: round(float(v), 5) for k, v in stacker.weights_.items()}
        save_p = (
            str(save_aligned_dir / market / arm / "MARS_TITAN_GRAND_V13_ENSEMBLE.npz")
            if save_aligned_dir is not None
            else None
        )
        tasks.append(
            (
                market,
                "MARS_TITAN_GRAND_ENSEMBLE",
                "MARS_TITAN_GRAND_V13_ENSEMBLE",
                c_ens,
                e_ens,
                True,
                {
                    "n_members": len(cal_pool),
                    "family": "GRAND_ENSEMBLE",
                    "base_model_id": "GRAND_V13",
                    "raw_nan_count": ens_raw_nan,
                    "cal_raw_nan_count": ens_cal_raw_nan,
                },
                save_p,
            )
        )
        stacker_raw = GPAlphaDecayEnsembleStacker(
            market=market, risk_parity_floor=0.08, neutralize_exp=False
        )
        c_ens_r, e_ens_r = stacker_raw.fit_and_blend(cal_pool, ev_pool)
        grand_raw_weights = {k: round(float(v), 5) for k, v in stacker_raw.weights_.items()}
        save_pr = (
            str(save_aligned_dir / market / arm / "MARS_TITAN_GRAND_V13_RAW_ENS.npz")
            if save_aligned_dir is not None
            else None
        )
        tasks.append(
            (
                market,
                "MARS_TITAN_GRAND_ENSEMBLE",
                "MARS_TITAN_GRAND_V13_RAW_ENS",
                c_ens_r,
                e_ens_r,
                True,
                {
                    "n_members": len(cal_pool),
                    "family": "GRAND_ENSEMBLE",
                    "base_model_id": "GRAND_V13_RAW",
                    "raw_nan_count": ens_raw_nan,
                    "cal_raw_nan_count": ens_cal_raw_nan,
                },
                save_pr,
            )
        )

    # 2. Queue ALL MARS-TITAN models with identical aligner
    for run, c_a, e_s in ours_aligned:
        run_rob = bool(run_all_robustness or (run.seed == 42 and run.ablated_block is None))
        save_p = (
            str(save_aligned_dir / market / arm / f"{run.model_id}__posttrain_aligned.npz")
            if save_aligned_dir is not None
            else None
        )
        meta_extra = {
            "family": run.family,
            "base_model_id": run.base_model_id,
            "seed": run.seed,
            "ablated_block": run.ablated_block,
            "source_tag": run.source_tag,
            "source_dir": run.source_dir,
            **run_meta.get(str(run.path), {}),
        }
        tasks.append((market, run.group, run.model_id, c_a, e_s, run_rob, meta_extra, save_p))

    # 3. Queue ALL external SOTA rivals with identical aligner
    rob_rivals = {
        "MASTER_Official",
        "MASTER_CrossStock",
        "LightGBM",
        "XGBoost",
        "Ridge",
        "DLinear",
        "PatchTST",
        "TimeMixer",
    }
    for run, c_a, e_s in rivals_aligned:
        run_rob = bool(run_all_robustness or run.base_model_id in rob_rivals)
        save_p = (
            str(save_aligned_dir / market / arm / f"RIVAL__{run.model_id}__posttrain_aligned.npz")
            if save_aligned_dir is not None
            else None
        )
        meta_extra = {
            "family": "RIVAL",
            "base_model_id": run.base_model_id,
            "seed": run.seed,
            "source_tag": run.source_tag,
            "temporal_disclosure": run.temporal_disclosure,
            **run_meta.get(str(run.path), {}),
        }
        tasks.append((market, run.group, run.model_id, c_a, e_s, run_rob, meta_extra, save_p))

    workers = max(1, min(int(n_workers), os.cpu_count() or 4, len(tasks)))
    if workers == 1:
        results_all = [_worker_align_and_audit(t) for t in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            results_all = list(ex.map(_worker_align_and_audit, tasks))

    our_audits = [r for r in results_all if r["group"] != "EXTERNAL_SOTA_RIVAL"]
    rival_audits = [r for r in results_all if r["group"] == "EXTERNAL_SOTA_RIVAL"]

    # Scoreboards (full rivals AND strict pre-2024 clean rivals excluding Kronos if present)
    def _unavailable_scoreboard(reason: str) -> dict[str, Any]:
        return {
            "available": False,
            "reason": reason,
            "total_metrics_compared": 0,
            "wins": 0,
            "ties": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "per_metric": {},
        }

    scoreboard_all: dict[str, Any] = _unavailable_scoreboard("zero_rivals")
    scoreboard_clean: dict[str, Any] = _unavailable_scoreboard("zero_rivals")
    dm_tests: dict[str, Any] = {}
    if our_audits and rival_audits:
        scoreboard_all = build_sota_dominance_scoreboard(
            our_audits=our_audits, rival_audits=rival_audits
        )
        clean_rivals = [r for r in rival_audits if not r.get("temporal_disclosure")]
        if len(clean_rivals) == len(rival_audits):
            scoreboard_clean = scoreboard_all
        elif clean_rivals:
            scoreboard_clean = build_sota_dominance_scoreboard(
                our_audits=our_audits, rival_audits=clean_rivals
            )
        else:
            scoreboard_clean = {
                "available": False,
                "reason": "zero_eligible_clean_rivals",
                "total_metrics_compared": 0,
                "wins": 0,
                "ties": 0,
                "losses": 0,
                "win_rate_pct": 0.0,
                "per_metric": {},
            }

        active_rivals = [
            r
            for r in (clean_rivals or rival_audits)
            if not (str(r["model_id"]) == "Zero" or str(r["model_id"]).startswith("Zero__"))
        ]
        if active_rivals:
            best_rival_ic = max(active_rivals, key=lambda r: float(r["metrics_42"]["rank_ic"]))
            best_rival_sr = max(active_rivals, key=lambda r: float(r["metrics_42"]["sharpe_1x"]))
            champ = max(our_audits, key=lambda r: float(r["metrics_42"]["sharpe_1x"]))
            grand = next(
                (r for r in our_audits if r["model_id"] == "MARS_TITAN_GRAND_V13_ENSEMBLE"),
                champ,
            )
            dm_tests = {
                "reference_our_model": grand["model_id"],
                "our_vs_best_ic_rival_rank_ic": {
                    "rival": best_rival_ic["model_id"],
                    **diebold_mariano_hac(
                        grand["_session_series"]["sess_ic"],
                        best_rival_ic["_session_series"]["sess_ic"],
                        higher_is_better=True,
                    ),
                },
                "our_vs_best_ic_rival_net_1x": {
                    "rival": best_rival_ic["model_id"],
                    **diebold_mariano_hac(
                        grand["_session_series"]["net_1x"],
                        best_rival_ic["_session_series"]["net_1x"],
                        higher_is_better=True,
                    ),
                },
                "our_vs_best_sr_rival_net_1x": {
                    "rival": best_rival_sr["model_id"],
                    **diebold_mariano_hac(
                        grand["_session_series"]["net_1x"],
                        best_rival_sr["_session_series"]["net_1x"],
                        higher_is_better=True,
                    ),
                },
            }

    ablation_p7 = _build_ablation_summary(our_audits)
    seed_p8 = _build_seed_stability_summary(our_audits)

    def _strip(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in it.items() if k != "_session_series"} for it in items]

    total_nans = sum(int(r["metrics_42"].get("nan_count", 0)) for r in results_all)
    total_xings = sum(int(r.get("quantile_crossings", 0)) for r in results_all)

    if scoreboard_clean:
        if (
            scoreboard_clean.get("available") is False
            or int(scoreboard_clean.get("total_metrics_compared", 0)) == 0
        ):
            print(
                f"[V13-MASTER-AUDIT][{market}/{arm}] SCOREBOARD (clean pre-2024): "
                f"N/A (unavailable: {scoreboard_clean.get('reason', 'no_eligible_rivals')}) "
                f"| NaNs={total_nans} Xings={total_xings}",
                flush=True,
            )
        else:
            print(
                f"[V13-MASTER-AUDIT][{market}/{arm}] SCOREBOARD (clean pre-2024): "
                f"{scoreboard_clean['wins']}/{scoreboard_clean['total_metrics_compared']} "
                f"WINS ({scoreboard_clean['win_rate_pct']}%, ties={scoreboard_clean['ties']}, "
                f"losses={scoreboard_clean['losses']}) | NaNs={total_nans} Xings={total_xings}",
                flush=True,
            )

    # 3-Way Asset-Class Breakdown (Unified + Equities-Only + Crypto-Only) ONLY when mixed!
    asset_class_breakdown: dict[str, Any] | None = None
    if _has_mixed_equity_and_crypto(ref_ev):
        ref_ic = np.asarray(ref_ev["is_crypto"], dtype=bool).reshape(-1)
        slices_out: dict[str, Any] = {
            "unified": {
                "n_sessions": int(ref_ev["bounds"].shape[0]),
                "n_obs": int(len(ref_ev["y"])),
                "dominance_scoreboard": scoreboard_all,
                "dominance_scoreboard_clean_pre2024": scoreboard_clean,
            }
        }
        for sk in ("equities_only", "crypto_only"):
            sub_ours: list[dict[str, Any]] = []
            sub_rivals: list[dict[str, Any]] = []
            n_sess_sk = 0
            n_obs_sk = 0
            for r in our_audits:
                sk_d = (r.get("asset_class_breakdown") or {}).get("slices", {}).get(sk)
                if sk_d is None:
                    continue
                n_sess_sk = int(sk_d["n_sessions"])
                n_obs_sk = int(sk_d["n_obs"])
                sub_ours.append(
                    {
                        "model_id": r["model_id"],
                        "group": r["group"],
                        "metrics_42": sk_d["metrics_42"],
                    }
                )
            for r in rival_audits:
                sk_d = (r.get("asset_class_breakdown") or {}).get("slices", {}).get(sk)
                if sk_d is None:
                    continue
                n_sess_sk = n_sess_sk or int(sk_d["n_sessions"])
                n_obs_sk = n_obs_sk or int(sk_d["n_obs"])
                sub_rivals.append(
                    {
                        "model_id": r["model_id"],
                        "group": r["group"],
                        "temporal_disclosure": r.get("temporal_disclosure"),
                        "metrics_42": sk_d["metrics_42"],
                    }
                )
            if not sub_ours and not sub_rivals:
                continue
            sb_sk_all: dict[str, Any] = _unavailable_scoreboard("zero_rivals")
            sb_sk_clean: dict[str, Any] = _unavailable_scoreboard("zero_rivals")
            if sub_ours and sub_rivals:
                sb_sk_all = build_sota_dominance_scoreboard(
                    our_audits=sub_ours, rival_audits=sub_rivals
                )
                clean_sk = [r for r in sub_rivals if not r.get("temporal_disclosure")]
                if len(clean_sk) == len(sub_rivals):
                    sb_sk_clean = sb_sk_all
                elif clean_sk:
                    sb_sk_clean = build_sota_dominance_scoreboard(
                        our_audits=sub_ours, rival_audits=clean_sk
                    )
                else:
                    sb_sk_clean = {
                        "available": False,
                        "reason": "zero_eligible_clean_rivals",
                        "total_metrics_compared": 0,
                        "wins": 0,
                        "ties": 0,
                        "losses": 0,
                        "win_rate_pct": 0.0,
                        "per_metric": {},
                    }
                if (
                    sb_sk_clean.get("available") is False
                    or int(sb_sk_clean.get("total_metrics_compared", 0)) == 0
                ):
                    print(
                        f"[V13-MASTER-AUDIT][{market}/{arm}][{sk.upper()}] SCOREBOARD "
                        f"(clean pre-2024): N/A (unavailable: "
                        f"{sb_sk_clean.get('reason', 'no_eligible_rivals')}) "
                        f"| sess={n_sess_sk} obs={n_obs_sk:,}",
                        flush=True,
                    )
                else:
                    print(
                        f"[V13-MASTER-AUDIT][{market}/{arm}][{sk.upper()}] SCOREBOARD "
                        f"(clean pre-2024): {sb_sk_clean['wins']}/"
                        f"{sb_sk_clean['total_metrics_compared']} WINS "
                        f"({sb_sk_clean['win_rate_pct']}%) | sess={n_sess_sk} obs={n_obs_sk:,}",
                        flush=True,
                    )
            slices_out[sk] = {
                "n_sessions": n_sess_sk,
                "n_obs": n_obs_sk,
                "dominance_scoreboard": sb_sk_all,
                "dominance_scoreboard_clean_pre2024": sb_sk_clean,
                "our_models": sub_ours,
                "external_rivals": sub_rivals,
            }
        asset_class_breakdown = {
            "has_mixed_equity_crypto": True,
            "n_unified_obs": int(ref_ic.size),
            "n_equity_obs": int((~ref_ic).sum()),
            "n_crypto_obs": int(ref_ic.sum()),
            "slices": slices_out,
        }

    out_arm: dict[str, Any] = {
        "market": market,
        "arm": arm,
        "n_our_models": len(our_audits),
        "n_external_rivals": len(rival_audits),
        "n_ev_sessions": int(ref_ev["bounds"].shape[0]),
        "n_ev_obs": int(len(ref_ev["y"])),
        "total_nan_count": total_nans,
        "total_quantile_crossings": total_xings,
        "grand_ensemble_weights": grand_weights,
        "grand_raw_ensemble_weights": grand_raw_weights,
        "dominance_scoreboard": scoreboard_all,
        "dominance_scoreboard_clean_pre2024": scoreboard_clean,
        "diebold_mariano_hac": dm_tests,
        "protocol_7_ablation_testing": ablation_p7,
        "protocol_8_seed_stability": seed_p8,
        "alignment_manifest": {
            "aligned": manifest_aligned,
            "skipped": manifest_skipped,
        },
        "our_models": _strip(our_audits),
        "external_rivals": _strip(rival_audits),
    }
    if asset_class_breakdown is not None:
        out_arm["asset_class_breakdown"] = asset_class_breakdown
    return out_arm


def _render_markdown_summary(payload: Mapping[str, Any]) -> str:
    lines: list[str] = [
        "# MARS-TITAN V13 Master 38+ Metrics & 9 Robustness Protocols Report",
        "",
        f"- **Timestamp (UTC):** `{payload['ts_utc']}`",
        f"- **Strict FP32:** `{payload['strict_fp32']}` (`allow_tf32={payload['allow_tf32']}`)",
        f"- **Sealed `< 2024-01-01` Verified:** `{payload['sealed_holdout_verified_lt_2024']}`",
        "",
    ]
    for arm_key, arm_data in sorted(payload.get("market_arms", {}).items()):
        sb = (
            arm_data.get("dominance_scoreboard_clean_pre2024")
            or arm_data.get("dominance_scoreboard")
            or {}
        )
        lines.append(f"## Market-Arm: `{arm_key}`")
        if sb:
            if sb.get("available") is False or int(sb.get("total_metrics_compared", 0)) == 0:
                lines.append(
                    f"- **SOTA Dominance Scoreboard (Clean Pre-2024):** "
                    f"N/A (unavailable: `{sb.get('reason', 'no_eligible_rivals')}`)"
                )
            else:
                lines.append(
                    f"- **SOTA Dominance Scoreboard (Clean Pre-2024):** "
                    f"**{sb.get('wins', 0)}/{sb.get('total_metrics_compared', 0)} WINS "
                    f"({sb.get('win_rate_pct', 0.0)}%)**, "
                    f"ties={sb.get('ties', 0)}, losses={sb.get('losses', 0)}"
                )
        lines.append(
            f"- **Aligned:** `{arm_data['n_our_models']}` MARS-TITAN vs "
            f"`{arm_data['n_external_rivals']}` rivals | "
            f"`ev={arm_data['n_ev_sessions']} sess ({arm_data['n_ev_obs']:,} obs)` | "
            f"`NaNs={arm_data['total_nan_count']}`, `Xings={arm_data['total_quantile_crossings']}`"
        )
        lines.append("")
        lines.append(
            "| Model | Group | RankIC | SR1x | SR2x | MDD | AUC | LogLoss | "
            "Brier | ECE | CRPS | PICP90 | VaR05 | KupP | ChrP |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        all_rows = list(arm_data.get("our_models", [])) + list(arm_data.get("external_rivals", []))
        all_rows.sort(key=lambda r: -float(r["metrics_42"].get("sharpe_1x", -999.0)))
        for row in all_rows:
            m = row["metrics_42"]
            grp = (
                "ENS"
                if row["group"] == "MARS_TITAN_GRAND_ENSEMBLE"
                else ("OURS" if row["group"] == "MARS_TITAN_MODEL" else "RIVAL")
            )

            def _fmt4(v: Any) -> str:
                if v is None:
                    return "N/A"
                fv = float(v)
                return f"{fv:.4f}" if math.isfinite(fv) else "N/A"

            lines.append(
                f"| `{row['model_id']}` | {grp} | {m.get('rank_ic', 0.0):.5f} | "
                f"{m.get('sharpe_1x', 0.0):+.2f} | {m.get('sharpe_2x', 0.0):+.2f} | "
                f"{m.get('max_drawdown', 0.0):.4f} | {m.get('auc_roc', 0.0):.4f} | "
                f"{m.get('log_loss', 0.0):.5f} | {m.get('brier_score', 0.0):.5f} | "
                f"{m.get('ece', 0.0):.5f} | {m.get('crps', 0.0):.6f} | "
                f"{_fmt4(m.get('picp_90'))} | {_fmt4(m.get('var05_rate'))} | "
                f"{_fmt4(m.get('var05_kupiec_p'))} | {_fmt4(m.get('var05_christoffersen_p'))} |"
            )
        lines.append("")
        acb = arm_data.get("asset_class_breakdown")
        if isinstance(acb, Mapping) and acb.get("has_mixed_equity_crypto"):
            n_u = acb.get("n_unified_obs", 0)
            n_e = acb.get("n_equity_obs", 0)
            n_c = acb.get("n_crypto_obs", 0)
            lines.append(
                f"### Asset-Class Breakdown (Unified `{n_u:,}` = "
                f"Equities `{n_e:,}` + Crypto `{n_c:,}`)"
            )
            for sk, title in (("equities_only", "Equities-Only"), ("crypto_only", "Crypto-Only")):
                sdata = (acb.get("slices") or {}).get(sk)
                if not sdata:
                    continue
                s_sb = (
                    sdata.get("dominance_scoreboard_clean_pre2024")
                    or sdata.get("dominance_scoreboard")
                    or {}
                )
                if s_sb and (
                    s_sb.get("available") is False
                    or int(s_sb.get("total_metrics_compared", 0)) == 0
                ):
                    sb_sfx = f": N/A (unavailable: `{s_sb.get('reason', 'no_eligible_rivals')}`)"
                elif s_sb:
                    sb_sfx = (
                        f": **{s_sb.get('wins', 0)}/{s_sb.get('total_metrics_compared', 0)} WINS "
                        f"({s_sb.get('win_rate_pct', 0.0)}%)**"
                    )
                else:
                    sb_sfx = ""
                lines.append(
                    f"- **{title}** (`sess={sdata.get('n_sessions', 0)}`, "
                    f"`obs={sdata.get('n_obs', 0):,}`){sb_sfx}"
                )
                lines.append("")
                lines.append("| Model | Group | RankIC | SR1x | SR2x | MDD | AUC | ECE | CRPS |")
                lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
                s_rows = list(sdata.get("our_models", [])) + list(sdata.get("external_rivals", []))
                s_rows.sort(key=lambda r: -float(r["metrics_42"].get("sharpe_1x", -999.0)))
                for row in s_rows:
                    m = row["metrics_42"]
                    grp = (
                        "ENS"
                        if row["group"] == "MARS_TITAN_GRAND_ENSEMBLE"
                        else ("OURS" if row["group"] == "MARS_TITAN_MODEL" else "RIVAL")
                    )
                    lines.append(
                        f"| `{row['model_id']}` | {grp} | {m.get('rank_ic', 0.0):.5f} | "
                        f"{m.get('sharpe_1x', 0.0):+.2f} | {m.get('sharpe_2x', 0.0):+.2f} | "
                        f"{m.get('max_drawdown', 0.0):.4f} | {m.get('auc_roc', 0.0):.4f} | "
                        f"{m.get('ece', 0.0):.5f} | {m.get('crps', 0.0):.6f} |"
                    )
                lines.append("")
        p8 = arm_data.get("protocol_8_seed_stability", {})
        if p8:
            lines.append("### Protocol 8 — Seed Stability")
            for k_seed, s_val in sorted(p8.items()):
                md = s_val.get("metric_dispersion", {})
                ic_d = md.get("rank_ic", {})
                sr_d = md.get("sharpe_1x", {})
                lines.append(
                    f"- `{k_seed}` (`n={s_val['n_seeds']}`, seeds={s_val['seeds']}): "
                    f"RankIC={ic_d.get('mean', 0.0):.5f} ± {ic_d.get('std', 0.0):.5f}, "
                    f"SR1x={sr_d.get('mean', 0.0):.2f} ± {sr_d.get('std', 0.0):.2f}"
                )
            lines.append("")

    p9b = payload.get("protocol_9b_real_input_x_perturbation")
    if p9b:
        lines.append(
            "## Protocol 9b — Real Input-`X` Feature Perturbation (Checkpoint Forward Inference)"
        )
        for ck_name, ck_res in sorted(p9b.items()):
            cb = ck_res.get("clean_baseline", {})
            lines.append(
                f"- `{ck_name}` (`{ck_res.get('arch')}`, `{ck_res.get('n_sessions')}` sess, "
                f"clean RankIC={cb.get('rank_ic')}, SR1x={cb.get('sharpe_1x')}, "
                f"NaNs={cb.get('nan_count')}):"
            )
            for p_name, p_val in sorted(ck_res.get("perturbations", {}).items()):
                lines.append(
                    f"  - `{p_name}`: RankIC={p_val['rank_ic']} ({p_val['ic_retention_pct']}%), "
                    f"SR1x={p_val['sharpe_1x']} ({p_val['sharpe_retention_pct']}%), "
                    f"corr={p_val['pred_corr_vs_clean']}, NaNs={p_val['nan_count']}"
                )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    parser = argparse.ArgumentParser(
        description="MARS-TITAN V13 Master 38+ Metrics & 9 Robustness Protocols Auditor"
    )
    parser.add_argument(
        "--campaign-root",
        action="append",
        default=None,
        help="Repeatable campaign_v13 dir (default: ~/.local/state/mars-titan/campaign_v13)",
    )
    parser.add_argument(
        "--rivals-root",
        default=str(DEFAULT_RIVALS_ROOT),
        help="Rivals v13 NPZ dir (default: ~/.local/state/mars-titan/rivals_v13/runs/npz)",
    )
    parser.add_argument(
        "--data-root",
        default=str(DEFAULT_DATA_ROOT),
        help="V13 dataset store root for Protocol 9b real input-X perturbation",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for JSON.GZ, summary JSON, and Markdown table",
    )
    parser.add_argument(
        "--save-aligned-dir",
        default=None,
        help="Optional directory to save re-aligned NPZs (never mutates original pre NPZs)",
    )
    parser.add_argument(
        "--markets", default="CN,US", help="Comma-separated markets (CN,US[,CRYPTO])"
    )
    parser.add_argument("--arms", default="moderno,continuo", help="Comma-separated arms")
    parser.add_argument(
        "--workers", type=int, default=6, help="CPU worker processes for re-alignment"
    )
    parser.add_argument("--run-all-robustness", action="store_true")
    parser.add_argument(
        "--strict-all-models",
        action="store_true",
        help=(
            "Fail-closed assertion requiring 100%% of discovered families/models/variations/"
            "V12/OMNI/rivals to audit with 0 skipped, 0 NaNs, 0 crossings, and all 44+ canonical "
            "metrics finite across Unified + Equities-only + Crypto-only views."
        ),
    )
    parser.add_argument(
        "--perturb-ckpt",
        action="append",
        default=None,
        help="Optional repeatable checkpoint `.pt` path for Protocol 9b real input-X perturbation",
    )
    parser.add_argument(
        "--perturb-market",
        default="CN",
        help="Market for --perturb-ckpt if not inferable from filename (default: CN)",
    )
    parser.add_argument(
        "--perturb-arm",
        default="moderno",
        help="Arm for --perturb-ckpt if not inferable from filename (default: moderno)",
    )
    parser.add_argument(
        "--perturb-archived-npz",
        action="append",
        default=None,
        help=(
            "Optional repeatable archived PRE NPZ paired (by order) with --perturb-ckpt; the clean "
            "Protocol 9b replay must reproduce its ev_pred on (day, aid) before perturbations "
            "are interpretable (fail-closed under --strict-all-models)."
        ),
    )
    parser.add_argument(
        "--allow-legacy-undeclared-quantiles",
        action="store_true",
        help="Allow legacy NPZs lacking quantile_levels metadata (disallowed under strict mode)",
    )
    parser.add_argument(
        "--expected-roster",
        default=None,
        help='Optional JSON file {"<MKT>__<arm>": [model_id, ...]} declaring the roster',
    )
    parser.add_argument(
        "--perturb-max-sessions",
        type=int,
        default=32,
        help="Max eval sessions for Protocol 9b real input-X forward pass (0 = all 252)",
    )
    ns = parser.parse_args(argv)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    campaign_dirs = (
        [Path(p) for p in ns.campaign_root] if ns.campaign_root else [DEFAULT_CAMPAIGN_ROOT]
    )
    rivals_root = Path(ns.rivals_root) if ns.rivals_root else None
    out_dir = Path(ns.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_aligned_dir = Path(ns.save_aligned_dir) if ns.save_aligned_dir else None

    markets = tuple(m.strip().upper() for m in ns.markets.split(",") if m.strip())
    arms = tuple(a.strip().lower() for a in ns.arms.split(",") if a.strip())

    discovered = discover_v13_npzs(
        campaign_dirs=campaign_dirs,
        rivals_root=rivals_root,
        markets=markets,
        arms=arms,
        require_existing_dirs=bool(ns.campaign_root),
    )

    market_arms_out: dict[str, Any] = {}
    for (mkt, arm), buckets in sorted(discovered.items()):
        res = audit_v13_market_arm(
            market=mkt,
            arm=arm,
            ours_runs=buckets["ours"],
            rival_runs=buckets["rivals"],
            n_workers=int(ns.workers),
            save_aligned_dir=save_aligned_dir,
            run_all_robustness=bool(ns.run_all_robustness),
            require_quantile_levels=(
                True
                if bool(ns.strict_all_models)
                else (not bool(ns.allow_legacy_undeclared_quantiles))
            ),
        )
        if res is not None:
            market_arms_out[f"{mkt}__{arm}"] = res

    expected_roster = (
        json.loads(Path(ns.expected_roster).read_text(encoding="utf-8"))
        if ns.expected_roster
        else None
    )
    strict_coverage_audit = validate_strict_all_models_coverage(
        market_arms_out,
        discovered=discovered,
        expected_roster=expected_roster,
    )
    if bool(ns.strict_all_models) and not strict_coverage_audit["passed"]:
        raise RuntimeError(
            "FAIL-CLOSED --strict-all-models COVERAGE VIOLATION "
            f"({strict_coverage_audit['n_violations']} issue(s)): "
            + "; ".join(strict_coverage_audit["violations"][:10])
        )

    # Protocol 3: Cross-Market & Multi-Arm Generalization Summary
    def _p3_scoreboard_fields(sb_d: Mapping[str, Any]) -> dict[str, Any]:
        tot = int(sb_d.get("total_metrics_compared", 0) or 0)
        avail = bool(sb_d) and (sb_d.get("available") is not False) and tot > 0
        out_f: dict[str, Any] = {
            "scoreboard_available": avail,
            "scoreboard_wins": int(sb_d.get("wins", 0)) if avail else 0,
            "scoreboard_total": tot if avail else 0,
            "scoreboard_win_rate_pct": sb_d.get("win_rate_pct") if avail else None,
        }
        if not avail:
            out_f["scoreboard_reason"] = str(sb_d.get("reason", "no_eligible_rivals"))
        return out_f

    cross_market_p3: dict[str, Any] = {}
    for arm_key, adata in sorted(market_arms_out.items()):
        sb = (
            adata.get("dominance_scoreboard_clean_pre2024")
            or adata.get("dominance_scoreboard")
            or {}
        )
        ours_list = adata.get("our_models", [])
        ref_m = next(
            (r for r in ours_list if r["model_id"] == "MARS_TITAN_GRAND_V13_ENSEMBLE"),
            ours_list[0] if ours_list else None,
        )
        m42 = ref_m["metrics_42"] if ref_m else {}
        p3_entry: dict[str, Any] = {
            "reference_model": ref_m["model_id"] if ref_m else None,
            "n_our_models": adata["n_our_models"],
            "n_external_rivals": adata["n_external_rivals"],
            **_p3_scoreboard_fields(sb),
            "rank_ic": m42.get("rank_ic"),
            "f1_score": m42.get("f1_score"),
            "mcc": m42.get("mcc"),
            "auc_roc": m42.get("auc_roc"),
            "ece": m42.get("ece"),
            "crps": m42.get("crps"),
            "sharpe_1x": m42.get("sharpe_1x"),
            "sharpe_2x": m42.get("sharpe_2x"),
            "cagr": m42.get("cagr"),
            "max_drawdown": m42.get("max_drawdown"),
            "var05_rate": m42.get("var05_rate"),
            "var05_kupiec_p": m42.get("var05_kupiec_p"),
            "var05_christoffersen_p": m42.get("var05_christoffersen_p"),
            "var05_cc_p": m42.get("var05_cc_p"),
        }
        acb_a = adata.get("asset_class_breakdown")
        if isinstance(acb_a, Mapping) and acb_a.get("has_mixed_equity_crypto"):
            p3_slices: dict[str, Any] = {}
            for sk in ("equities_only", "crypto_only"):
                sd = (acb_a.get("slices") or {}).get(sk)
                if sd:
                    sb_sk = (
                        sd.get("dominance_scoreboard_clean_pre2024")
                        or sd.get("dominance_scoreboard")
                        or {}
                    )
                    p3_slices[sk] = {
                        "n_sessions": sd.get("n_sessions", 0),
                        "n_obs": sd.get("n_obs", 0),
                        **_p3_scoreboard_fields(sb_sk),
                    }
            p3_entry["asset_class_breakdown"] = p3_slices
        cross_market_p3[arm_key] = p3_entry

    # Protocol 9b: Real Input-`X` Feature Perturbation via Checkpoint Forward Inference
    p9b_out: dict[str, Any] = {}
    if ns.perturb_ckpt:
        data_root = Path(ns.data_root)
        max_s = None if int(ns.perturb_max_sessions) <= 0 else int(ns.perturb_max_sessions)
        archived_list = list(ns.perturb_archived_npz or [])
        if archived_list and len(archived_list) != len(ns.perturb_ckpt):
            raise ValueError("--perturb-archived-npz must pair 1:1 with --perturb-ckpt")
        ck_paths = [Path(s) for s in ns.perturb_ckpt]
        used_p9b_keys: set[str] = set()
        for ck_idx, ck_p in enumerate(ck_paths):
            ck_mkt = _detect_market(ck_p) or str(ns.perturb_market).upper()
            ck_arm_det, _ = _detect_arm(ck_p.stem)
            ck_arm = ck_arm_det or str(ns.perturb_arm).lower()
            model, info = load_v13_model_from_checkpoint(ck_p, device=dev)
            n_warm = max(25, int(info.get("lookback", 0) or 0))
            ev_sessions, blk_mode, warm_sessions = _load_v13_eval_and_warmup_sessions(
                market=ck_mkt,
                arm=ck_arm,
                data_root=data_root,
                expected_d_in=info.get("d_in"),
                input_mode=str(info.get("input_mode", "flat_x")),
                expected_dims=info.get("dims"),
                n_warmup=n_warm,
            )
            archived_pre = None
            arch_raw_nan = 0
            if archived_list:
                a_d, a_a, a_p, arch_raw_nan = _load_archived_pre_npz(Path(archived_list[ck_idx]))
                archived_pre = (a_d, a_a, a_p)
            p9_res = run_real_input_x_perturbation(
                model,
                ev_sessions,
                market=ck_mkt,
                device=dev,
                max_sessions=max_s,
                warmup_sessions=warm_sessions,
                archived_pre=archived_pre,
                archived_raw_nan_count=arch_raw_nan,
                strict_replay=bool(ns.strict_all_models),
            )
            p9_res.update(info)
            p9_res["arm"] = ck_arm
            p9_res["block_mode"] = blk_mode
            ck_key = _unique_ckpt_key(ck_p, ck_paths, used_p9b_keys)
            p9b_out[ck_key] = p9_res
            print(
                f"[V13-MASTER-AUDIT][P9b-INPUT-X] {ck_key} ({info['arch']}, {blk_mode}, "
                f"n_sess={p9_res['n_sessions']}) clean_IC={p9_res['clean_baseline']['rank_ic']} "
                f"clean_SR1x={p9_res['clean_baseline']['sharpe_1x']}",
                flush=True,
            )

    payload: dict[str, Any] = {
        "schema": "mars_titan_v13_master_38metrics_9robustness/1",
        "ts_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "wall_sec": round(time.monotonic() - t0, 2),
        "device": str(dev),
        "strict_fp32": True,
        "allow_tf32": False,
        "sealed_holdout_verified_lt_2024": True,
        "strict_coverage_audit": strict_coverage_audit,
        "protocol_3_cross_market_generalization": cross_market_p3,
        "protocol_9b_real_input_x_perturbation": p9b_out,
        "market_arms": market_arms_out,
    }

    def _json_rfc8259(obj: Any) -> Any:
        """Convert non-finite floats to None so JSON output obeys strict RFC-8259."""
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, np.floating):
            fv = float(obj)
            return fv if math.isfinite(fv) else None
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, Mapping):
            return {str(k): _json_rfc8259(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_json_rfc8259(v) for v in obj]
        return obj

    out_gz = out_dir / "master_38metrics_9robustness_v13_fp32.json.gz"
    tmp_gz = out_gz.with_suffix(".json.gz.tmp")
    with gzip.open(tmp_gz, "wt", encoding="utf-8") as fh:
        json.dump(_json_rfc8259(payload), fh, indent=2, sort_keys=True, allow_nan=False)
    os.replace(tmp_gz, out_gz)

    summary_json = {
        "schema": payload["schema"],
        "ts_utc": payload["ts_utc"],
        "wall_sec": payload["wall_sec"],
        "strict_fp32": True,
        "sealed_holdout_verified_lt_2024": True,
        "strict_coverage_audit": strict_coverage_audit,
        "protocol_3_cross_market_generalization": cross_market_p3,
        "protocol_9b_real_input_x_perturbation": p9b_out,
        "market_arm_scoreboards": {
            k: {
                "dominance_scoreboard_clean_pre2024": v.get("dominance_scoreboard_clean_pre2024"),
                "dominance_scoreboard_all": v.get("dominance_scoreboard"),
                "grand_ensemble_weights": v.get("grand_ensemble_weights"),
                "diebold_mariano_hac": v.get("diebold_mariano_hac"),
                "protocol_7_ablation_testing": v.get("protocol_7_ablation_testing"),
                "protocol_8_seed_stability": v.get("protocol_8_seed_stability"),
                "n_aligned": len(v["alignment_manifest"]["aligned"]),
                "n_skipped": len(v["alignment_manifest"]["skipped"]),
                "total_nan_count": v["total_nan_count"],
                "total_quantile_crossings": v["total_quantile_crossings"],
                **(
                    {
                        "asset_class_breakdown": {
                            "n_unified_obs": v["asset_class_breakdown"]["n_unified_obs"],
                            "n_equity_obs": v["asset_class_breakdown"]["n_equity_obs"],
                            "n_crypto_obs": v["asset_class_breakdown"]["n_crypto_obs"],
                            "slices": {
                                sk: {
                                    "n_sessions": sd["n_sessions"],
                                    "n_obs": sd["n_obs"],
                                    "dominance_scoreboard_clean_pre2024": sd.get(
                                        "dominance_scoreboard_clean_pre2024"
                                    ),
                                }
                                for sk, sd in v["asset_class_breakdown"]["slices"].items()
                            },
                        }
                    }
                    if "asset_class_breakdown" in v
                    else {}
                ),
            }
            for k, v in market_arms_out.items()
        },
    }
    summary_p = out_dir / "summary_report_v13.json"
    summary_p.write_text(
        json.dumps(_json_rfc8259(summary_json), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )

    md_p = out_dir / "summary_table_v13.md"
    md_p.write_text(_render_markdown_summary(payload), encoding="utf-8")

    print(
        f"[V13-MASTER-AUDIT][COMPLETE] wall={payload['wall_sec']}s "
        f"gz={out_gz} summary={summary_p} md={md_p}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

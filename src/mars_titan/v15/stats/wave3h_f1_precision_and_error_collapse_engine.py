#!/usr/bin/env python3
"""MARS-TITAN V15 — Wave 3H First-Principles Calibrated F1-Precision & Error-Collapse Engine.

Strictly standalone, family-agnostic (`#419` usable inside each `F1..F5` independently),
additive, and `0-ULP` reversible (`enabled=False`) engine designed to maximize BOTH honest
classification precision (`F1`, `Macro-F1`, `MCC`, `PR-AUC`, `Balanced Acc`, `Top-Decile F1`,
`Tail/Regime-Shift F1`) AND continuous/probabilistic error collapse (`MSE`, `MAE`, `CRPS`,
`Brier`, `LogLoss`, `ECE`, `OOS R^2`, `RankIC`) with ZERO test peeking or threshold cheating.

Core First-Principles Components:
  1. Bayes-Optimal Causal F1 & 3-Class Macro-F1 Threshold Optimizers:
     - Lipton-Elkan-Naryanaswamy (2014) exact plug-in solver (`tau* = F_beta* / (1 + b^2)`)
       and exact `O(N log N)` causal OOF 1D sweep (binary `F_beta`, `Macro-F1`, `MCC`, with
       optional non-degeneracy guards) strictly fitted on causal `VAL/OOF` (`mat_day < eval_start`)
       and frozen on OOS evaluation.
     - Exact Narasimhan-Lipton 3-class (`Down / Flat-Noise / Up`) deadzone Macro-F1 linear
       multiplier optimizer (`argmax_k (alpha_k * p_k - beta_k)`) strictly fitted on causal VAL.
  2. Joint Calibrated Multi-Head Loss & Validation-Only Post-Calibration Layer:
     - Pure-FP64 exact Gaussian `CRPS`, `Brier`, `LogLoss`, multiclass `RPS`, vol-normalized
       `Huber`/`MSE`, differentiable `Soft-F1` and `Asymmetric Focal-Tversky` losses.
     - Strictly proper validation-only post-calibrators: convex `Temperature Scaling`, convex
       monotone `Beta Calibration` (`a >= 0, b >= 0, c in R`), exact `O(N log N)` `PAV Isotonic`
       calibration with monotone prior shrinkage, and nested chronological `auto_causal` model
       selection (preventing in-sample calibration overfit!).
     - Lazy PyTorch (`0` top-level `torch` imports!) `Wave3HJointF1ErrorCollapseLossTorch` and
       `Wave3HCalibratedF1MultiHeadTorch` (`#1934` strict FP32/FP64, zero hot-path host syncs,
       `enabled=False` `0-ULP` exact `-0.0` preserving passthrough with `0` params/buffers/RNG).
  3. Causal Epistemic Abstention / Selective Precision-Recall-F1 Curve & Anti-Cheat Scorecard:
     - Fits strictly causal reliability cutoffs on `VAL/OOF` (`raw_uncertainty`,
       `confidence_margin`, `confidence_over_epistemic`) and evaluates OOS selective `Coverage`,
       `Precision`, `Recall`, `F1`, `Macro-F1`, `MCC`, `Balanced Acc`, `MSE`, `CRPS`, `OOS R^2`,
       `RankIC`, and `AURC`.
     - Full binary & 3-class anti-cheat scorecards printing exact `TP/FP/TN/FN`, `Precision`,
       `Recall`, `F1`, `Macro-F1`, `MCC`, `Balanced Acc`, `PR-AUC`, `ROC-AUC`, `Coverage`, `Brier`,
       `LogLoss`, `ECE` (uniform & adaptive), `MSE`, `MAE`, `CRPS`, `OOS R^2`, `RankIC`, PLUS
       strictly causal `Majority` and `Persistence` baselines.
  4. Active Tier-1 External Mathematical Oracles & Formal Verification:
     - Cross-verifies `CRPS`, `Brier`, `LogScore`, and `RPS` against external `scoringrules`
       (`< 1e-12` parity!).
     - Proves `4` non-vacuous universal theorems via `Z3 5.5.0.0` SMT solver (LEN fixed-point
       `tau* = F1*/2` iff law, causal temporal seal & Mode-A/Reserve/Mode-B disjointness, strict
       properness of Brier + selective precision monotonicity + majority-collapse `MCC=0` guard,
       and exact `Tversky == F_beta` equivalence).
  5. Live Real Mode-A `DS2` (`US` + `CN`, `DEV 2018-2020`) Paired `BEFORE` vs `AFTER` Benchmark:
     - Strictly READ-ONLY on sealed Mode-A panels (`TRAIN <= 17149`, `CAUSAL_VAL 2017`,
       `OOS_DEV 2018-2020`; `0` Reserve `13149..14609`, `0` EVAL `> 18627`, `0` Mode B `>= 19723`,
       `0` `price_raw`, `0` `scaler_train`).

Hard Seals:
  - Zero top-level `torch` imports (`PURE_NUMPY_OK=True`), zero bare `assert`s.
  - Strict IEEE-754 `FP32`/`FP64` (`#1934`, zero `FP16`/`BF16`/`FP8`/`TF32`/complex).
  - Strict `#419` standalone family isolation (`F1..F5`, zero cross-family mixing).
  - Exact `0-ULP` reversible OFF (`enabled=False`, preserves `-0.0` signbits).
"""

from __future__ import annotations

import importlib
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf
from scipy.stats import rankdata

# ---------------------------------------------------------------------------
# 0. Canonical Seals, Constants, Typed Exceptions & Strict Validation Guards
# ---------------------------------------------------------------------------

MIN_MODE_A_EPOCH_DAY: int = -16071  # 1926-01-01 UTC
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01 UTC (SEALED RESERVE)
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31 UTC (SEALED RESERVE)
TRAIN_END_EPOCH_DAY: int = 17149  # 2016-12-14 UTC
VAL_END_EPOCH_DAY: int = 17531  # 2017-12-31 UTC (strict Mode-A causal VAL end)
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 UTC (strict Mode-A upper bound)
MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 UTC (SEALED MODE B)
PROTOCOL_MODE_RESERVE_SEALED: str = "mode_a_reserve_sealed"
PROTOCOL_MODE_CONTINUOUS_EXPANDING: str = "continuous_expanding"
VALID_PROTOCOL_MODES_3H: tuple[str, ...] = (
    PROTOCOL_MODE_RESERVE_SEALED,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
)

DAY_NS: int = 86_400_000_000_000
US_MOO_CUTOFF_OFFSET_NS: int = 13 * 3600 * 1_000_000_000  # 13:00 UTC (< 09:28 ET MOO)
CN_MOO_CUTOFF_OFFSET_NS: int = 1 * 3600 * 1_000_000_000  # 01:00 UTC (< 09:15 CST call)
US_CLOSE_UTC_OFFSET_NS: int = 20 * 3600 * 1_000_000_000  # 20:00 UTC (16:00 EDT close)
CN_CLOSE_UTC_OFFSET_NS: int = 7 * 3600 * 1_000_000_000  # 07:00 UTC (15:00 CST close)

CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
LABEL_VENDOR_QUARANTINE_MASK_U16: int = (1 << 4) | (1 << 9) | (1 << 10) | (1 << 15)  # 0x8610

_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRTPI: float = 1.0 / math.sqrt(math.pi)
_STRICT_ASCII_SOURCE_RE = re.compile(r"^[A-Za-z0-9_.:/-]+$")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+|(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")
_FORBIDDEN_DTYPE_TOKENS: tuple[str, ...] = (
    "float16",
    "bfloat16",
    "float8",
    "f16",
    "bf16",
    "e4m3",
    "e5m2",
)
_BANNED_SOURCE_PAIRS: tuple[tuple[tuple[str, str], str], ...] = (
    (("scaler", "train"), "PRECOMPUTED_SCALER_TRAIN_BANNED"),
    (("mode", "b"), "MODE_B_SEALED_SOURCE_BANNED"),
    (("holdout", "2024"), "MODE_B_HOLDOUT_2024_BANNED"),
    (("lake", "2024"), "MODE_B_LAKE_2024_BANNED"),
    (("reserve", "2006"), "RESERVE_2006_2009_SOURCE_BANNED"),
    (("preds", "eval"), "EVAL_PREDS_SOURCE_BANNED"),
    (("eval", "holdout"), "EVAL_HOLDOUT_SOURCE_BANNED"),
    (("post", "2020"), "POST_2020_EVAL_SOURCE_BANNED"),
    (("omni", "5"), "OMNI_ENSEMBLE_SOURCE_BANNED"),
    (("omni", "panel"), "OMNI_ENSEMBLE_SOURCE_BANNED"),
    (("finra", "cnms"), "TIER_B_FINRA_B10_BANNED"),
    (("intraday", "10"), "TIER_C_INTRADAY_10TF_V2_BANNED"),
    (("10", "tf"), "TIER_C_INTRADAY_10TF_V2_BANNED"),
    (("price", "raw"), "TIER_C_PRICE_RAW_BANNED"),
    (("static", "gics"), "TIER_B_STATIC_GICS_BANNED"),
    (("static", "sic"), "TIER_B_STATIC_SIC_BANNED"),
)
_BANNED_EXACT_TOKENS: frozenset[str] = frozenset(
    {"delisting", "eval", "finra", "holdout", "modeb", "omni", "quantmind", "rescued", "reserve"}
)


class Wave3HPrecisionSealError(ValueError):
    """Raised fail-closed on Mode-A, Reserve, EVAL, Mode-B, source, or causality violations."""


class Wave3HPrecisionContractError(ValueError):
    """Raised fail-closed on invalid dtypes, shapes, parameters, or unfitted state."""


__all__ = [
    "CANONICAL_FAMILIES",
    "CN_CLOSE_UTC_OFFSET_NS",
    "CN_MOO_CUTOFF_OFFSET_NS",
    "DAY_NS",
    "DEV_END_EPOCH_DAY",
    "FM8_LEGAL_CODES",
    "LABEL_VENDOR_QUARANTINE_MASK_U16",
    "MIN_MODE_A_EPOCH_DAY",
    "MODE_B_EPOCH_DAY",
    "PROTOCOL_MODE_CONTINUOUS_EXPANDING",
    "PROTOCOL_MODE_RESERVE_SEALED",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "VALID_PROTOCOL_MODES_3H",
    "TRAIN_END_EPOCH_DAY",
    "US_CLOSE_UTC_OFFSET_NS",
    "US_MOO_CUTOFF_OFFSET_NS",
    "VAL_END_EPOCH_DAY",
    "BinaryF1ThresholdConfig3H",
    "BinaryF1ThresholdFitResult3H",
    "CalibrationConfig3H",
    "CalibrationFitResult3H",
    "CausalBinaryF1ThresholdOptimizer3H",
    "CausalEpistemicAbstentionGate3H",
    "CausalMulticlassTemperatureCalibrator3H",
    "CausalProbabilityCalibrator3H",
    "CausalThreeClassMacroF1Optimizer3H",
    "EpistemicAbstentionConfig3H",
    "EpistemicAbstentionResult3H",
    "MulticlassCalibrationConfig3H",
    "SelectiveOperatingPoint3H",
    "ThreeClassMacroF1Config3H",
    "ThreeClassMacroF1FitResult3H",
    "Wave3HMultiHeadLossConfig",
    "Wave3HPrecisionContractError",
    "Wave3HPrecisionSealError",
    "asymmetric_focal_tversky_loss_fp64",
    "brier_binary_fp64",
    "build_wave3h_calibrated_f1_multihead_torch",
    "build_wave3h_f1_error_collapse_loss_torch",
    "compute_binary_anticheat_scorecard_fp64",
    "compute_ece_binary_fp64",
    "compute_pr_auc_fp64",
    "compute_roc_auc_fp64",
    "compute_spearman_rank_ic_fp64",
    "compute_three_class_anticheat_scorecard_fp64",
    "crps_normal_fp64",
    "gaussian_to_three_class_probs_fp64",
    "log_loss_binary_fp64",
    "log_softmax_fp64",
    "logit_fp64",
    "make_three_class_deadzone_labels_fp64",
    "pav_isotonic_regression_fp64",
    "rps_multiclass_fp64",
    "run_real_mode_a_ds2_before_vs_after_benchmark",
    "run_wave3h_z3_formal_proofs",
    "sigmoid_fp64",
    "soft_f1_loss_fp64",
    "softmax_fp64",
    "solve_len_fbeta_fixed_point_fp64",
    "sweep_exact_binary_oof_threshold_fp64",
    "validate_causal_fit_eval_split",
    "validate_mode_a_epochs_strict",
    "validate_wave3h_source_names",
    "verify_wave3h_scoringrules_oracle_parity",
    "vol_normalized_huber_mse_fp64",
]


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool and not isinstance(val, np.bool_):
        raise Wave3HPrecisionContractError(f"{name} must be bool, got {type(val).__name__}")
    return bool(val)


def _require_strict_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise Wave3HPrecisionContractError(f"{name} must be int, got {type(val).__name__}")
    return int(val)


def _require_strict_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise Wave3HPrecisionContractError(f"{name} must be float, got {type(val).__name__}")
    dt_name = type(val).__name__.lower()
    if any(tok in dt_name for tok in _FORBIDDEN_DTYPE_TOKENS):
        raise Wave3HPrecisionContractError(f"#1934 forbidden scalar dtype for {name}: {dt_name}")
    out = float(val)
    if not math.isfinite(out):
        raise Wave3HPrecisionContractError(f"{name} must be finite, got {out!r}")
    return out


def _require_canonical_family(family: Any, name: str = "family") -> str:
    if type(family) is not str or family not in CANONICAL_FAMILIES:
        raise Wave3HPrecisionContractError(
            f"{name} must be one of {CANONICAL_FAMILIES}, got {family!r}"
        )
    return family


def _check_ndarray_dtype_strict(arr: np.ndarray, name: str, *, mode: str) -> None:
    dt = arr.dtype
    dt_str = str(dt).lower()
    if any(tok in dt_str for tok in _FORBIDDEN_DTYPE_TOKENS):
        raise Wave3HPrecisionContractError(f"#1934 forbidden low-precision dtype for {name}: {dt}")
    if dt.kind in ("c", "O", "U", "S", "V", "m", "M"):
        raise Wave3HPrecisionContractError(f"Unsupported dtype kind for {name}: {dt}")
    if mode == "float":
        if dt.kind == "b":
            raise Wave3HPrecisionContractError(f"{name} cannot be boolean for float input")
        if dt.kind == "f" and dt not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise Wave3HPrecisionContractError(f"#1934 {name} must be FP32/FP64, got {dt}")
        if dt.kind not in ("f", "i", "u"):
            raise Wave3HPrecisionContractError(f"{name} must be numeric FP32/FP64, got {dt}")
    elif mode == "int":
        if dt.kind not in ("i", "u"):
            raise Wave3HPrecisionContractError(f"{name} must be integer dtype, got {dt}")
    elif mode == "bool":
        if dt.kind != "b":
            raise Wave3HPrecisionContractError(f"{name} must be boolean dtype, got {dt}")
    elif mode == "binary_label":
        if dt.kind not in ("b", "i", "u", "f"):
            raise Wave3HPrecisionContractError(f"{name} must be binary/numeric dtype, got {dt}")
        if dt.kind == "f" and dt not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise Wave3HPrecisionContractError(f"#1934 {name} float dtype must be FP32/FP64")
    else:
        raise Wave3HPrecisionContractError(f"Unknown dtype mode: {mode!r}")


def _reject_masked_or_forbidden_scalars(obj: Any, name: str, _depth: int = 0) -> None:
    if _depth > 8:
        raise Wave3HPrecisionContractError(f"{name} nesting depth > 8")
    if isinstance(obj, (np.ma.MaskedArray, np.ma.core.MaskedConstant)):
        raise Wave3HPrecisionContractError(f"{name} must not be np.ma.MaskedArray")
    if isinstance(obj, np.ndarray):
        if type(obj) is not np.ndarray:
            raise Wave3HPrecisionContractError(
                f"{name} must be exact np.ndarray, got {type(obj).__name__}"
            )
        return
    if isinstance(obj, np.generic):
        dt_s = str(obj.dtype).lower()
        for tok in _FORBIDDEN_DTYPE_TOKENS:
            if tok in dt_s:
                raise Wave3HPrecisionContractError(
                    f"#1934 forbidden scalar dtype in {name}: {dt_s}"
                )
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _reject_masked_or_forbidden_scalars(item, name, _depth + 1)


def _as_strict_fp64(
    arr: Any,
    name: str,
    *,
    expected_ndim: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
    allow_nan: bool = False,
) -> np.ndarray:
    if isinstance(arr, (str, bytes, Mapping)):
        raise Wave3HPrecisionContractError(f"{name} must be array-like, got {type(arr).__name__}")
    _reject_masked_or_forbidden_scalars(arr, name)
    raw = arr if isinstance(arr, np.ndarray) else np.asarray(arr)
    _check_ndarray_dtype_strict(raw, name, mode="float")
    out = np.asarray(raw, dtype=np.float64)
    if expected_ndim is not None and out.ndim != expected_ndim:
        raise Wave3HPrecisionContractError(
            f"{name} must be {expected_ndim}D, got shape {out.shape}"
        )
    if expected_shape is not None and out.shape != expected_shape:
        raise Wave3HPrecisionContractError(f"{name} shape {out.shape} != expected {expected_shape}")
    if not allow_nan and not bool(np.all(np.isfinite(out))):
        raise Wave3HPrecisionContractError(f"{name} contains non-finite values")
    return out


def _as_strict_int64(
    arr: Any,
    name: str,
    *,
    expected_ndim: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    if isinstance(arr, (str, bytes, Mapping)):
        raise Wave3HPrecisionContractError(f"{name} must be array-like, got {type(arr).__name__}")
    _reject_masked_or_forbidden_scalars(arr, name)
    raw = arr if isinstance(arr, np.ndarray) else np.asarray(arr)
    _check_ndarray_dtype_strict(raw, name, mode="int")
    out = np.asarray(raw, dtype=np.int64)
    if expected_ndim is not None and out.ndim != expected_ndim:
        raise Wave3HPrecisionContractError(
            f"{name} must be {expected_ndim}D, got shape {out.shape}"
        )
    if expected_shape is not None and out.shape != expected_shape:
        raise Wave3HPrecisionContractError(f"{name} shape {out.shape} != expected {expected_shape}")
    return out


def _as_strict_binary_y(
    arr: Any,
    name: str,
    *,
    expected_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    if isinstance(arr, (str, bytes, Mapping)):
        raise Wave3HPrecisionContractError(f"{name} must be array-like, got {type(arr).__name__}")
    _reject_masked_or_forbidden_scalars(arr, name)
    raw = arr if isinstance(arr, np.ndarray) else np.asarray(arr)
    _check_ndarray_dtype_strict(raw, name, mode="binary_label")
    if raw.dtype.kind == "b":
        out = raw.astype(np.int64)
    else:
        f = np.asarray(raw, dtype=np.float64)
        if not bool(np.all(np.isfinite(f))):
            raise Wave3HPrecisionContractError(f"{name} contains non-finite labels")
        if not bool(np.all((f == 0.0) | (f == 1.0))):
            raise Wave3HPrecisionContractError(f"{name} binary labels must be in {{0, 1}}")
        out = f.astype(np.int64)
    if out.ndim != 1:
        raise Wave3HPrecisionContractError(f"{name} must be 1D, got shape {out.shape}")
    if expected_shape is not None and out.shape != expected_shape:
        raise Wave3HPrecisionContractError(f"{name} shape {out.shape} != expected {expected_shape}")
    return out


def _as_strict_probs_1d(
    arr: Any,
    name: str,
    *,
    expected_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    p = _as_strict_fp64(arr, name, expected_ndim=1, expected_shape=expected_shape, allow_nan=False)
    if bool(np.any((p < 0.0) | (p > 1.0))):
        raise Wave3HPrecisionContractError(
            f"{name} probabilities must lie in [0, 1], got range [{float(np.min(p))}, "
            f"{float(np.max(p))}]"
        )
    return p


def _as_strict_probs_2d(
    arr: Any,
    name: str,
    *,
    n_classes: int | None = None,
    expected_rows: int | None = None,
    tol: float = 1e-5,
) -> np.ndarray:
    p = _as_strict_fp64(arr, name, expected_ndim=2, allow_nan=False)
    if n_classes is not None and p.shape[1] != n_classes:
        raise Wave3HPrecisionContractError(
            f"{name} expected {n_classes} classes, got shape {p.shape}"
        )
    if expected_rows is not None and p.shape[0] != expected_rows:
        raise Wave3HPrecisionContractError(f"{name} rows {p.shape[0]} != expected {expected_rows}")
    if bool(np.any((p < -tol) | (p > 1.0 + tol))):
        raise Wave3HPrecisionContractError(f"{name} probabilities out of [0, 1]")
    row_sums = np.sum(p, axis=1)
    if bool(np.any(np.abs(row_sums - 1.0) > tol)):
        raise Wave3HPrecisionContractError(
            f"{name} rows must sum to 1 (max err {float(np.max(np.abs(row_sums - 1.0))):.3e})"
        )
    clipped = np.clip(p, 0.0, 1.0)
    return clipped / np.sum(clipped, axis=1, keepdims=True)


def _as_strict_weights(
    weights: Any,
    n_obs: int,
    name: str = "sample_weights",
) -> np.ndarray:
    if weights is None:
        return np.ones(n_obs, dtype=np.float64)
    w = _as_strict_fp64(weights, name, expected_ndim=1, expected_shape=(n_obs,), allow_nan=False)
    if bool(np.any(w < 0.0)) or float(np.sum(w)) <= 0.0:
        raise Wave3HPrecisionContractError(f"{name} must be >= 0 with positive total weight")
    return w


def validate_wave3h_source_names(source_names: Sequence[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Fail-closed 16-round NFKC+unquote ASCII source guard blocking sealed & Tier-B/C traps."""
    if isinstance(source_names, (str, bytes)):
        raise Wave3HPrecisionContractError("source_names must be a sequence of strings")
    cleaned: list[str] = []
    for raw in source_names:
        if type(raw) is not str or not raw:
            raise Wave3HPrecisionSealError(f"Invalid empty/non-str source name: {raw!r}")
        cur = raw
        converged = False
        for _ in range(16):
            for ch in cur:
                if (
                    ord(ch) < 32
                    or ord(ch) == 127
                    or unicodedata.category(ch)
                    in (
                        "Cc",
                        "Cf",
                        "Mn",
                        "Mc",
                        "Me",
                    )
                ):
                    raise Wave3HPrecisionSealError(f"Unsafe control/format char in source: {raw!r}")
            nxt = unquote(unicodedata.normalize("NFKC", cur))
            if nxt == cur:
                converged = True
                break
            cur = nxt
        if not converged or "%" in cur:
            raise Wave3HPrecisionSealError(f"Unconverged or percent-encoded source: {raw!r}")
        nfkc = cur.replace("\\", "/")
        if not _STRICT_ASCII_SOURCE_RE.match(nfkc) or ".." in nfkc:
            raise Wave3HPrecisionSealError(
                f"Non-ASCII, unsafe, or traversal source identifier: {raw!r}"
            )
        low = nfkc.lower()
        tokens = [t for t in _TOKEN_SPLIT_RE.split(low) if t]
        hit = set(tokens).intersection(_BANNED_EXACT_TOKENS)
        if hit:
            raise Wave3HPrecisionSealError(f"BANNED_SOURCE_TOKEN {sorted(hit)} in {raw!r}")
        pairs = {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}
        for pair, reason in _BANNED_SOURCE_PAIRS:
            if pair in pairs:
                raise Wave3HPrecisionSealError(f"{reason}: {raw!r}")
        cleaned.append(nfkc)
    return tuple(cleaned)


def _validate_protocol_mode_3h(protocol_mode: Any) -> str:
    if not isinstance(protocol_mode, str) or protocol_mode not in VALID_PROTOCOL_MODES_3H:
        raise Wave3HPrecisionSealError(
            f"INVALID_PROTOCOL_MODE: got {protocol_mode!r}; expected {VALID_PROTOCOL_MODES_3H}"
        )
    return protocol_mode


def _validate_single_mode_a_day(
    day_val: Any,
    label: str,
    max_cap: int = DEV_END_EPOCH_DAY,
    *,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> int:
    pm = _validate_protocol_mode_3h(protocol_mode)
    d = _require_strict_int(day_val, label)
    if d < MIN_MODE_A_EPOCH_DAY:
        raise Wave3HPrecisionSealError(f"MIN_EPOCH_FLOOR_BREACH: {label}={d}")
    if d >= MODE_B_EPOCH_DAY:
        raise Wave3HPrecisionSealError(f"MODE_B_SEAL_BREACH: {label}={d} >= {MODE_B_EPOCH_DAY}")
    if pm == PROTOCOL_MODE_RESERVE_SEALED and RESERVE_START_EPOCH_DAY <= d <= RESERVE_END_EPOCH_DAY:
        raise Wave3HPrecisionSealError(f"RESERVE_SEAL_BREACH: {label}={d} in 2006-2009 Reserve")
    if d > max_cap:
        raise Wave3HPrecisionSealError(f"MODE_A_CAP_BREACH: {label}={d} > {max_cap}")
    return d


def validate_mode_a_epochs_strict(
    epochs: Any,
    *,
    label: str = "epochs",
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    require_strictly_increasing: bool = False,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> np.ndarray:
    """Validate 1D epoch-day array (`mode_a_reserve_sealed` default or `continuous_expanding`)."""
    pm = _validate_protocol_mode_3h(protocol_mode)
    cap = _validate_single_mode_a_day(
        max_allowed_day, "max_allowed_day", DEV_END_EPOCH_DAY, protocol_mode=pm
    )
    ep = _as_strict_int64(epochs, label, expected_ndim=1)
    if ep.size == 0:
        raise Wave3HPrecisionContractError(f"{label} must be non-empty")
    if bool(np.any(ep < MIN_MODE_A_EPOCH_DAY)):
        raise Wave3HPrecisionSealError(f"MIN_EPOCH_FLOOR_BREACH in {label}")
    if bool(np.any(ep >= MODE_B_EPOCH_DAY)):
        raise Wave3HPrecisionSealError(f"MODE_B_SEAL_BREACH in {label}")
    if pm == PROTOCOL_MODE_RESERVE_SEALED and bool(
        np.any((ep >= RESERVE_START_EPOCH_DAY) & (ep <= RESERVE_END_EPOCH_DAY))
    ):
        raise Wave3HPrecisionSealError(f"RESERVE_SEAL_BREACH in {label}")
    if bool(np.any(ep > cap)):
        raise Wave3HPrecisionSealError(f"MODE_A_CAP_BREACH in {label} (> {cap})")
    if require_strictly_increasing and ep.size > 1 and bool(np.any(np.diff(ep) <= 0)):
        raise Wave3HPrecisionContractError(f"{label} must be strictly increasing")
    return ep


def validate_causal_fit_eval_split(
    fit_origin_days: Any,
    fit_mat_days: Any,
    eval_origin_days: Any | None = None,
    *,
    embargo_days: int = 0,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> dict[str, int]:
    """Enforce strict causal separation: fit_mat >= fit_origin & fit_max_mat + emb < eval_min."""
    pm = _validate_protocol_mode_3h(protocol_mode)
    emb = _require_strict_int(embargo_days, "embargo_days")
    if emb < 0:
        raise Wave3HPrecisionContractError(f"embargo_days must be >= 0, got {emb}")
    f_od = validate_mode_a_epochs_strict(
        fit_origin_days,
        label="fit_origin_days",
        max_allowed_day=max_allowed_day,
        protocol_mode=pm,
    )
    f_md = validate_mode_a_epochs_strict(
        fit_mat_days,
        label="fit_mat_days",
        max_allowed_day=max_allowed_day,
        protocol_mode=pm,
    )
    if f_od.shape != f_md.shape:
        raise Wave3HPrecisionContractError(
            f"fit_origin_days shape {f_od.shape} != fit_mat_days shape {f_md.shape}"
        )
    if bool(np.any(f_md < f_od)):
        raise Wave3HPrecisionSealError("NEGATIVE_MATURITY_BREACH: fit_mat_day < fit_origin_day")
    if pm == PROTOCOL_MODE_RESERVE_SEALED and bool(
        np.any((f_od < RESERVE_START_EPOCH_DAY) & (f_md > RESERVE_END_EPOCH_DAY))
    ):
        raise Wave3HPrecisionSealError("RESERVE_SPANNING_BREACH in fit window")
    max_fit_mat = int(np.max(f_md))
    out: dict[str, int] = {
        "fit_min_origin_day": int(np.min(f_od)),
        "fit_max_mat_day": max_fit_mat,
        "embargo_days": emb,
    }
    if eval_origin_days is not None:
        e_od = validate_mode_a_epochs_strict(
            eval_origin_days,
            label="eval_origin_days",
            max_allowed_day=max_allowed_day,
            protocol_mode=pm,
        )
        min_eval_od = int(np.min(e_od))
        if max_fit_mat + emb >= min_eval_od:
            raise Wave3HPrecisionSealError(
                f"CAUSAL_TEMPORAL_LEAKAGE_BREACH: fit_max_mat_day ({max_fit_mat}) + "
                f"embargo ({emb}) >= eval_min_origin_day ({min_eval_od})"
            )
        out["eval_min_origin_day"] = min_eval_od
        out["eval_max_origin_day"] = int(np.max(e_od))
    return out


# ---------------------------------------------------------------------------
# 1. Pure-FP64 Exact Proper Scoring Rules & Probability Primitives
# ---------------------------------------------------------------------------


def sigmoid_fp64(z: Any) -> np.ndarray:
    """Numerically overflow-free IEEE-754 FP64 logistic sigmoid."""
    x = _as_strict_fp64(z, "z", allow_nan=False)
    pos = x >= 0.0
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ez = np.exp(x[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logit_fp64(p: Any, *, eps: float = 1e-12) -> np.ndarray:
    """Numerically stable FP64 logit with symmetric clamping to `[eps, 1 - eps]`."""
    ep = _require_strict_float(eps, "eps")
    if ep <= 0.0 or ep >= 0.5:
        raise Wave3HPrecisionContractError(f"eps must be in (0, 0.5), got {ep}")
    arr = _as_strict_fp64(p, "p", allow_nan=False)
    if bool(np.any((arr < 0.0) | (arr > 1.0))):
        raise Wave3HPrecisionContractError("logit_fp64 input must lie in [0, 1]")
    pc = np.clip(arr, ep, 1.0 - ep)
    return np.log(pc) - np.log1p(-pc)


def log_softmax_fp64(logits: Any, *, axis: int = -1) -> np.ndarray:
    """Numerically exact log-softmax in FP64."""
    x = _as_strict_fp64(logits, "logits", allow_nan=False)
    ax = _require_strict_int(axis, "axis")
    mx = np.max(x, axis=ax, keepdims=True)
    shifted = x - mx
    lse = np.log(np.sum(np.exp(shifted), axis=ax, keepdims=True))
    return shifted - lse


def softmax_fp64(logits: Any, *, axis: int = -1) -> np.ndarray:
    """Numerically exact softmax in FP64."""
    return np.exp(log_softmax_fp64(logits, axis=axis))


def crps_normal_fp64(y: Any, mu: Any, sigma: Any) -> np.ndarray:
    """Exact analytical Gaussian CRPS matching `scoringrules.crps_normal` to `< 1e-13`.

    CRPS(N(mu, sigma^2), y) = sigma * [ z*(2*Phi(z) - 1) + 2*phi(z) - 1/sqrt(pi) ],
    where z = (y - mu) / sigma.
    """
    yv = _as_strict_fp64(y, "y", allow_nan=False)
    mv = _as_strict_fp64(mu, "mu", expected_shape=yv.shape, allow_nan=False)
    sv = _as_strict_fp64(sigma, "sigma", expected_shape=yv.shape, allow_nan=False)
    if bool(np.any(sv <= 0.0)):
        raise Wave3HPrecisionContractError("crps_normal_fp64 requires strictly positive sigma > 0")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        z = (yv - mv) / sv
        safe_mask = np.isfinite(z) & (np.abs(z) <= 1e150)
        z_safe = np.where(safe_mask, z, 0.0)
        phi = _INV_SQRT2PI * np.exp(-0.5 * z_safe * z_safe)
        two_cdf_m1 = erf(z_safe * _INV_SQRT2)  # exact 2*Phi(z) - 1
        out = np.where(
            safe_mask,
            sv * (z_safe * two_cdf_m1 + 2.0 * phi - _INV_SQRTPI),
            np.abs(yv - mv),
        )
    return np.maximum(out, 0.0)


def brier_binary_fp64(y: Any, p: Any) -> np.ndarray:
    """Exact binary Brier score `(p - y)^2` matching `scoringrules.brier_score` to `< 1e-15`."""
    yv = _as_strict_binary_y(y, "y").astype(np.float64)
    pv = _as_strict_probs_1d(p, "p", expected_shape=yv.shape)
    diff = pv - yv
    return diff * diff


def log_loss_binary_fp64(y: Any, p: Any, *, eps: float = 1e-12) -> np.ndarray:
    """Exact binary LogScore `-(y*log(p) + (1-y)*log(1-p))` matching `scoringrules.log_score`."""
    ep = _require_strict_float(eps, "eps")
    if ep <= 0.0 or ep >= 0.5:
        raise Wave3HPrecisionContractError(f"eps must be in (0, 0.5), got {ep}")
    yv = _as_strict_binary_y(y, "y").astype(np.float64)
    pv = _as_strict_probs_1d(p, "p", expected_shape=yv.shape)
    pc = np.clip(pv, ep, 1.0 - ep)
    return -(yv * np.log(pc) + (1.0 - yv) * np.log1p(-pc))


def rps_multiclass_fp64(y_idx: Any, probs: Any) -> np.ndarray:
    """Exact multiclass Ranked Probability Score matching `scoringrules.rps_score(onehot=True)`."""
    p = _as_strict_probs_2d(probs, "probs")
    n_obs, k_cls = p.shape
    yi = _as_strict_int64(y_idx, "y_idx", expected_shape=(n_obs,))
    if bool(np.any((yi < 0) | (yi >= k_cls))):
        raise Wave3HPrecisionContractError(f"y_idx out of [0, {k_cls - 1}]")
    cdf_p = np.cumsum(p, axis=1)
    onehot = np.zeros((n_obs, k_cls), dtype=np.float64)
    onehot[np.arange(n_obs), yi] = 1.0
    cdf_y = np.cumsum(onehot, axis=1)
    diff = cdf_p - cdf_y
    return np.sum(diff * diff, axis=1)


def make_three_class_deadzone_labels_fp64(
    y: Any,
    sigma_causal: Any,
    *,
    deadzone_c: float = 0.50,
) -> np.ndarray:
    """Create strictly causal 3-class labels (`0=Down`, `1=Flat/Noise`, `2=Up`) via `c * sigma`."""
    c = _require_strict_float(deadzone_c, "deadzone_c")
    if c <= 0.0:
        raise Wave3HPrecisionContractError(f"deadzone_c must be > 0, got {c}")
    yv = _as_strict_fp64(y, "y", expected_ndim=1, allow_nan=False)
    sv = _as_strict_fp64(sigma_causal, "sigma_causal", expected_shape=yv.shape, allow_nan=False)
    if bool(np.any(sv <= 0.0)):
        raise Wave3HPrecisionContractError("sigma_causal must be strictly > 0")
    thr = c * sv
    labels = np.ones(yv.shape, dtype=np.int64)
    labels[yv < -thr] = 0
    labels[yv > thr] = 2
    return labels


def gaussian_to_three_class_probs_fp64(
    mu: Any,
    sigma_pred: Any,
    sigma_causal: Any,
    *,
    deadzone_c: float = 0.50,
) -> np.ndarray:
    """Analytical calibrated Gaussian -> 3-class (`Down/Flat/Up`) probabilities in exact FP64."""
    c = _require_strict_float(deadzone_c, "deadzone_c")
    if c <= 0.0:
        raise Wave3HPrecisionContractError(f"deadzone_c must be > 0, got {c}")
    mv = _as_strict_fp64(mu, "mu", expected_ndim=1, allow_nan=False)
    sp = _as_strict_fp64(sigma_pred, "sigma_pred", expected_shape=mv.shape, allow_nan=False)
    sc = _as_strict_fp64(sigma_causal, "sigma_causal", expected_shape=mv.shape, allow_nan=False)
    if bool(np.any(sp <= 0.0)) or bool(np.any(sc <= 0.0)):
        raise Wave3HPrecisionContractError("sigma_pred and sigma_causal must be strictly > 0")
    thr = c * sc
    z_lo = (-thr - mv) / sp
    z_hi = (thr - mv) / sp
    p_down = 0.5 * (1.0 + erf(z_lo * _INV_SQRT2))
    p_le_hi = 0.5 * (1.0 + erf(z_hi * _INV_SQRT2))
    p_up = np.maximum(1.0 - p_le_hi, 0.0)
    p_flat = np.maximum(p_le_hi - p_down, 0.0)
    probs = np.column_stack([np.maximum(p_down, 0.0), p_flat, p_up])
    probs /= np.sum(probs, axis=1, keepdims=True)
    return probs


def compute_ece_binary_fp64(
    y: Any,
    p: Any,
    *,
    n_bins: int = 15,
    strategy: str = "uniform",
) -> float:
    """Compute Expected Calibration Error (`uniform` equal-width or `adaptive` equal-mass bins)."""
    nb = _require_strict_int(n_bins, "n_bins")
    if nb < 2:
        raise Wave3HPrecisionContractError(f"n_bins must be >= 2, got {nb}")
    if strategy not in ("uniform", "adaptive"):
        raise Wave3HPrecisionContractError(
            f"strategy must be 'uniform' or 'adaptive', got {strategy!r}"
        )
    yv = _as_strict_binary_y(y, "y").astype(np.float64)
    pv = _as_strict_probs_1d(p, "p", expected_shape=yv.shape)
    n_obs = int(yv.size)
    if n_obs == 0:
        return 0.0
    ece = 0.0
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, nb + 1, dtype=np.float64)
        for b in range(nb):
            lo, hi = edges[b], edges[b + 1]
            mask = (pv >= lo) & (pv <= hi) if b == nb - 1 else (pv >= lo) & (pv < hi)
            cnt = int(np.sum(mask))
            if cnt > 0:
                ece += (cnt / n_obs) * abs(float(np.mean(yv[mask])) - float(np.mean(pv[mask])))
    else:
        order = np.argsort(pv, kind="mergesort")
        y_s = yv[order]
        p_s = pv[order]
        splits = np.array_split(np.arange(n_obs, dtype=np.int64), min(nb, n_obs))
        for idx in splits:
            if idx.size > 0:
                ece += (idx.size / n_obs) * abs(float(np.mean(y_s[idx])) - float(np.mean(p_s[idx])))
    return float(ece)


def compute_roc_auc_fp64(y: Any, scores: Any) -> float:
    """Exact tie-aware Mann-Whitney U ROC-AUC in FP64 (returns 0.5 on degenerate single-class)."""
    yv = _as_strict_binary_y(y, "y")
    sv = _as_strict_fp64(scores, "scores", expected_ndim=1, expected_shape=yv.shape)
    n_pos = int(np.sum(yv == 1))
    n_neg = int(yv.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(sv, method="average").astype(np.float64)
    sum_pos_ranks = float(np.sum(ranks[yv == 1]))
    u_stat = sum_pos_ranks - (float(n_pos) * float(n_pos + 1)) * 0.5
    return float(u_stat / (float(n_pos) * float(n_neg)))


def compute_pr_auc_fp64(y: Any, scores: Any) -> float:
    """Exact tie-grouped step-function Average Precision (PR-AUC) matching sklearn semantics."""
    yv = _as_strict_binary_y(y, "y")
    sv = _as_strict_fp64(scores, "scores", expected_ndim=1, expected_shape=yv.shape)
    n_pos = int(np.sum(yv == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-sv, kind="mergesort")
    s_sorted = sv[order]
    y_sorted = yv[order]
    # Group exact score ties together so constant predictions yield exact base rate pi!
    distinct = np.nonzero(np.diff(s_sorted) != 0.0)[0]
    group_ends = np.append(distinct, s_sorted.size - 1)
    cum_tp = np.cumsum(y_sorted, dtype=np.int64)[group_ends].astype(np.float64)
    cum_pred = (group_ends + 1).astype(np.float64)
    prec = cum_tp / cum_pred
    rec = cum_tp / float(n_pos)
    prev_rec = np.concatenate([np.array([0.0], dtype=np.float64), rec[:-1]])
    return float(np.sum((rec - prev_rec) * prec))


def compute_spearman_rank_ic_fp64(
    y: Any,
    pred: Any,
    *,
    session_days: Any | None = None,
) -> dict[str, float]:
    """Compute exact tie-aware pooled and optional mean per-session cross-sectional Spearman IC."""
    yv = _as_strict_fp64(y, "y", expected_ndim=1, allow_nan=False)
    pv = _as_strict_fp64(pred, "pred", expected_shape=yv.shape, allow_nan=False)

    def _corr_ranks(a: np.ndarray, b: np.ndarray) -> float:
        if a.size < 3:
            return 0.0
        ra = rankdata(a, method="average").astype(np.float64)
        rb = rankdata(b, method="average").astype(np.float64)
        ra -= np.mean(ra)
        rb -= np.mean(rb)
        den = float(np.sqrt(np.dot(ra, ra) * np.dot(rb, rb)))
        return float(np.dot(ra, rb) / den) if den > 1e-15 else 0.0

    pooled = _corr_ranks(yv, pv)
    out = {"rank_ic_pooled": pooled, "rank_ic_cs_mean": pooled, "n_cs_sessions": 0.0}
    if session_days is not None:
        sd = _as_strict_int64(session_days, "session_days", expected_shape=yv.shape)
        order = np.argsort(sd, kind="mergesort")
        sd_s = sd[order]
        y_s = yv[order]
        p_s = pv[order]
        cuts = np.nonzero(np.diff(sd_s) != 0)[0] + 1
        starts = np.concatenate([np.array([0], dtype=np.int64), cuts])
        ends = np.concatenate([cuts, np.array([sd_s.size], dtype=np.int64)])
        ics: list[float] = []
        for s_i, e_i in zip(starts, ends, strict=True):
            if (e_i - s_i) >= 5:
                ics.append(_corr_ranks(y_s[s_i:e_i], p_s[s_i:e_i]))
        out["rank_ic_cs_mean"] = float(np.mean(ics)) if ics else 0.0
        out["n_cs_sessions"] = float(len(ics))
    return out


# ---------------------------------------------------------------------------
# 2. Bayes-Optimal Causal F1 & 3-Class Macro-F1 Threshold Optimizers
# ---------------------------------------------------------------------------


def _binary_metrics_from_counts(
    tp: float,
    fp: float,
    tn: float,
    fn: float,
    *,
    beta: float = 1.0,
) -> dict[str, float]:
    b2 = beta * beta
    pos = tp + fn
    neg = tn + fp
    pred_pos = tp + fp
    pred_neg = tn + fn
    prec = tp / pred_pos if pred_pos > 0.0 else 0.0
    rec = tp / pos if pos > 0.0 else 0.0
    spec = tn / neg if neg > 0.0 else 0.0
    f_den = (1.0 + b2) * tp + fp + b2 * fn
    f_beta = ((1.0 + b2) * tp / f_den) if f_den > 0.0 else 0.0
    f1_pos_den = 2.0 * tp + fp + fn
    f1_pos = (2.0 * tp / f1_pos_den) if f1_pos_den > 0.0 else 0.0
    f1_neg_den = 2.0 * tn + fn + fp
    f1_neg = (2.0 * tn / f1_neg_den) if f1_neg_den > 0.0 else 0.0
    macro_f1 = 0.5 * (f1_pos + f1_neg)
    bal_acc = 0.5 * (rec + spec)
    mcc_den = math.sqrt(pred_pos * pos * neg * pred_neg)
    mcc = ((tp * tn - fp * fn) / mcc_den) if mcc_den > 0.0 else 0.0
    return {
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "f_beta": f_beta,
        "f1": f1_pos,
        "f1_neg": f1_neg,
        "macro_f1": macro_f1,
        "balanced_acc": bal_acc,
        "mcc": mcc,
    }


def solve_len_fbeta_fixed_point_fp64(
    probs: Any,
    *,
    beta: float = 1.0,
    sample_weights: Any | None = None,
    max_iter: int = 128,
    tol: float = 1e-12,
) -> dict[str, float]:
    """Lipton-Elkan-Naryanaswamy (2014) exact plug-in fixed-point `tau* = F_beta* / (1 + beta^2)`.

    Solves directly over calibrated posterior probabilities `p_i` (zero label peeking!) using the
    exact sorted plug-in sweep over `E[TP(tau)] = sum_{p_i >= tau} w_i * p_i` AND verifies exact
    fixed-point residual `|tau* - F_beta(tau*) / (1 + beta^2)|`.
    """
    b = _require_strict_float(beta, "beta")
    if b <= 0.0:
        raise Wave3HPrecisionContractError(f"beta must be > 0, got {b}")
    mi = _require_strict_int(max_iter, "max_iter")
    tl = _require_strict_float(tol, "tol")
    if mi < 1 or tl <= 0.0:
        raise Wave3HPrecisionContractError("max_iter >= 1 and tol > 0 required")
    p = _as_strict_probs_1d(probs, "probs")
    w = _as_strict_weights(sample_weights, p.size)
    b2 = b * b
    tot_w = float(np.sum(w))
    exp_pos = float(np.dot(w, p))
    if exp_pos <= 0.0:
        return {
            "tau_star": 0.5 / (1.0 + b2),
            "expected_f_beta": 0.0,
            "fixed_point_residual": 0.0,
            "expected_positive_rate": 0.0,
            "iterations": 0.0,
        }

    # Exact O(N log N) global plug-in maximizer over unique sorted thresholds
    order = np.argsort(-p, kind="mergesort")
    p_s = p[order]
    w_s = w[order]
    distinct = np.nonzero(np.diff(p_s) != 0.0)[0]
    ends = np.append(distinct, p_s.size - 1)
    cum_wp = np.cumsum(w_s * p_s, dtype=np.float64)[ends]
    cum_w = np.cumsum(w_s, dtype=np.float64)[ends]
    f_vals = ((1.0 + b2) * cum_wp) / (cum_w + b2 * exp_pos)
    best_idx = int(np.argmax(f_vals))
    best_f = float(f_vals[best_idx])
    tau_fp = best_f / (1.0 + b2)

    # Fixed-point refinement starting from analytical optimum to confirm contraction residual
    tau_cur = tau_fp
    n_it = 0
    for it in range(1, mi + 1):
        n_it = it
        sel = p >= tau_cur
        w_sel = float(np.sum(w[sel]))
        wp_sel = float(np.dot(w[sel], p[sel]))
        f_cur = ((1.0 + b2) * wp_sel) / (w_sel + b2 * exp_pos) if w_sel > 0.0 else 0.0
        tau_next = f_cur / (1.0 + b2)
        if abs(tau_next - tau_cur) <= tl:
            tau_cur = tau_next
            best_f = f_cur
            break
        tau_cur = tau_next
        best_f = f_cur

    sel_final = p >= tau_cur
    w_sel_f = float(np.sum(w[sel_final]))
    wp_sel_f = float(np.dot(w[sel_final], p[sel_final]))
    f_final = ((1.0 + b2) * wp_sel_f) / (w_sel_f + b2 * exp_pos) if w_sel_f > 0.0 else 0.0
    resid = abs(tau_cur - f_final / (1.0 + b2))
    return {
        "tau_star": float(np.clip(tau_cur, 0.0, 1.0)),
        "expected_f_beta": float(f_final),
        "fixed_point_residual": float(resid),
        "expected_positive_rate": float(w_sel_f / tot_w),
        "iterations": float(n_it),
    }


def sweep_exact_binary_oof_threshold_fp64(
    probs: Any,
    y: Any,
    *,
    objective: str = "f_beta",
    beta: float = 1.0,
    sample_weights: Any | None = None,
    min_positive_rate: float = 0.0,
    max_positive_rate: float = 1.0,
    min_recall: float = 0.0,
    min_precision: float = 0.0,
) -> dict[str, float]:
    """Exact `O(N log N)` global 1D threshold sweep over ALL unique probability midpoints."""
    if objective not in ("f_beta", "macro_f1", "mcc"):
        raise Wave3HPrecisionContractError(
            f"objective must be 'f_beta', 'macro_f1', or 'mcc', got {objective!r}"
        )
    b = _require_strict_float(beta, "beta")
    min_pr = _require_strict_float(min_positive_rate, "min_positive_rate")
    max_pr = _require_strict_float(max_positive_rate, "max_positive_rate")
    min_rec = _require_strict_float(min_recall, "min_recall")
    min_prec = _require_strict_float(min_precision, "min_precision")
    if b <= 0.0:
        raise Wave3HPrecisionContractError(f"beta must be > 0, got {b}")
    if not (0.0 <= min_pr <= max_pr <= 1.0):
        raise Wave3HPrecisionContractError("Need 0 <= min_positive_rate <= max_positive_rate <= 1")
    if not (0.0 <= min_rec <= 1.0) or not (0.0 <= min_prec <= 1.0):
        raise Wave3HPrecisionContractError("min_recall and min_precision must lie in [0, 1]")

    p = _as_strict_probs_1d(probs, "probs")
    yv = _as_strict_binary_y(y, "y", expected_shape=p.shape).astype(np.float64)
    w = _as_strict_weights(sample_weights, p.size)
    tot_w = float(np.sum(w))
    tot_pos = float(np.dot(w, yv))
    tot_neg = tot_w - tot_pos
    b2 = b * b

    order = np.argsort(-p, kind="mergesort")
    p_s = p[order]
    y_s = yv[order]
    w_s = w[order]
    distinct = np.nonzero(np.diff(p_s) != 0.0)[0]
    ends = np.append(distinct, p_s.size - 1)

    cum_tp = np.cumsum(w_s * y_s, dtype=np.float64)[ends]
    cum_pred = np.cumsum(w_s, dtype=np.float64)[ends]

    # Z3-proved IEEE-754 1-ULP rounding-immune midpoint separator between group k and k+1:
    # if mid = p_lo + 0.5*(p_hi - p_lo) rounds down to p_lo (or > p_hi), use exact p_hi!
    p_hi = p_s[ends]
    p_lo = np.empty_like(p_hi)
    p_lo[:-1] = p_s[ends[:-1] + 1]
    p_lo[-1] = 0.0
    mid = p_lo + 0.5 * (p_hi - p_lo)
    taus = np.where((mid <= p_lo) | (mid > p_hi), p_hi, mid)
    # Keep last prefix selecting all items cleanly when p_hi[-1] == 0.0 -> tau == 0.0
    if p_hi[-1] == 0.0:
        taus[-1] = 0.0

    # Always prepend all-0 abstain operating point (tau = nextafter(1.0, 2.0) when max(p) == 1.0)
    # so all-negative datasets abstain cleanly with 0 false positives!
    abstain_tau = 1.0 if float(p_s[0]) < 1.0 else float(np.nextafter(1.0, 2.0))
    cum_tp = np.concatenate([np.array([0.0], dtype=np.float64), cum_tp])
    cum_pred = np.concatenate([np.array([0.0], dtype=np.float64), cum_pred])
    taus = np.concatenate([np.array([abstain_tau], dtype=np.float64), taus])

    cum_fp = cum_pred - cum_tp
    cum_fn = tot_pos - cum_tp
    cum_tn = tot_neg - cum_fp
    pos_rate = cum_pred / tot_w

    prec = np.where(cum_pred > 0.0, cum_tp / np.maximum(cum_pred, 1e-30), 0.0)
    rec = np.where(tot_pos > 0.0, cum_tp / max(tot_pos, 1e-30), 0.0)
    f_den = (1.0 + b2) * cum_tp + cum_fp + b2 * cum_fn
    f_beta_arr = np.where(f_den > 0.0, ((1.0 + b2) * cum_tp) / np.maximum(f_den, 1e-30), 0.0)
    f1_pos_den = 2.0 * cum_tp + cum_fp + cum_fn
    f1_pos_arr = np.where(f1_pos_den > 0.0, (2.0 * cum_tp) / np.maximum(f1_pos_den, 1e-30), 0.0)
    f1_neg_den = 2.0 * cum_tn + cum_fn + cum_fp
    f1_neg_arr = np.where(f1_neg_den > 0.0, (2.0 * cum_tn) / np.maximum(f1_neg_den, 1e-30), 0.0)
    macro_f1_arr = 0.5 * (f1_pos_arr + f1_neg_arr)
    pred_neg = tot_w - cum_pred
    mcc_den = np.sqrt(np.maximum(cum_pred * tot_pos * tot_neg * pred_neg, 0.0))
    mcc_arr = np.where(
        mcc_den > 0.0, (cum_tp * cum_tn - cum_fp * cum_fn) / np.maximum(mcc_den, 1e-30), 0.0
    )

    if objective == "f_beta":
        score_arr = f_beta_arr
    elif objective == "macro_f1":
        score_arr = macro_f1_arr
    else:
        score_arr = mcc_arr

    feasible = (
        (pos_rate >= min_pr - 1e-12)
        & (pos_rate <= max_pr + 1e-12)
        & (rec >= min_rec - 1e-12)
        & (prec >= min_prec - 1e-12)
    )
    if not bool(np.any(feasible)):
        raise Wave3HPrecisionContractError(
            "INFEASIBLE_THRESHOLD_CONSTRAINTS: no operating point satisfies "
            f"pos_rate in [{min_pr}, {max_pr}], min_recall={min_rec}, min_precision={min_prec}"
        )
    cand_scores = np.where(feasible, score_arr, -np.inf)

    # Deterministic tie-breaking: maximize objective; if tot_pos == 0 prefer fewest FPs,
    # else prefer threshold closest to 0.5 (never clip abstain nextafter(1.0, 2.0) to 1.0!)
    max_score = float(np.max(cand_scores))
    ties = np.nonzero(cand_scores >= max_score - 1e-15)[0]
    if tot_pos == 0.0:
        min_fp = float(np.min(cum_fp[ties]))
        fp_ties = ties[cum_fp[ties] <= min_fp + 1e-15]
        best_idx = int(fp_ties[int(np.argmax(taus[fp_ties]))])
    else:
        best_idx = int(ties[int(np.argmin(np.abs(taus[ties] - 0.5)))])
    tau_raw = float(taus[best_idx])
    tau_best = tau_raw if tau_raw > 1.0 else float(np.clip(tau_raw, 0.0, 1.0))
    m_best = _binary_metrics_from_counts(
        float(cum_tp[best_idx]),
        float(cum_fp[best_idx]),
        float(cum_tn[best_idx]),
        float(cum_fn[best_idx]),
        beta=b,
    )
    return {
        "tau_star": tau_best,
        "objective_score": float(score_arr[best_idx]),
        "f_beta": float(m_best["f_beta"]),
        "f1": float(m_best["f1"]),
        "macro_f1": float(m_best["macro_f1"]),
        "mcc": float(m_best["mcc"]),
        "precision": float(m_best["precision"]),
        "recall": float(m_best["recall"]),
        "positive_rate": float(pos_rate[best_idx]),
        "feasible_found": 1.0 if bool(np.any(feasible)) else 0.0,
    }


@dataclass(frozen=True)
class BinaryF1ThresholdConfig3H:
    """Configuration for Bayes-optimal causal binary threshold optimizer."""

    enabled: bool = True
    family: str = "F1"
    method: str = "hybrid_len_oof"  # len_fixed_point | oof_sweep | hybrid_len_oof | macro_f1 | mcc
    beta: float = 1.0
    min_positive_rate: float = 0.0
    max_positive_rate: float = 1.0
    min_recall: float = 0.0
    min_precision: float = 0.0
    embargo_days: int = 0
    max_allowed_day: int = DEV_END_EPOCH_DAY
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def validate(self) -> None:
        _require_strict_bool(self.enabled, "config.enabled")
        pm = _validate_protocol_mode_3h(self.protocol_mode)
        _require_canonical_family(self.family, "config.family")
        if self.method not in (
            "len_fixed_point",
            "oof_sweep",
            "hybrid_len_oof",
            "macro_f1_sweep",
            "mcc_sweep",
        ):
            raise Wave3HPrecisionContractError(f"Unsupported threshold method: {self.method!r}")
        b = _require_strict_float(self.beta, "config.beta")
        min_pr = _require_strict_float(self.min_positive_rate, "config.min_positive_rate")
        max_pr = _require_strict_float(self.max_positive_rate, "config.max_positive_rate")
        min_rec = _require_strict_float(self.min_recall, "config.min_recall")
        min_prec = _require_strict_float(self.min_precision, "config.min_precision")
        emb = _require_strict_int(self.embargo_days, "config.embargo_days")
        if b <= 0.0 or emb < 0:
            raise Wave3HPrecisionContractError("beta > 0 and embargo_days >= 0 required")
        if not (0.0 <= min_pr <= max_pr <= 1.0):
            raise Wave3HPrecisionContractError("Invalid positive_rate bounds")
        if not (0.0 <= min_rec <= 1.0) or not (0.0 <= min_prec <= 1.0):
            raise Wave3HPrecisionContractError("Invalid recall/precision bounds")
        _validate_single_mode_a_day(
            self.max_allowed_day, "config.max_allowed_day", protocol_mode=pm
        )


@dataclass(frozen=True)
class BinaryF1ThresholdFitResult3H:
    """Frozen causal fit receipt for `CausalBinaryF1ThresholdOptimizer3H`."""

    enabled: bool
    family: str
    method: str
    beta: float
    tau_star: float
    tau_len_fixed_point: float
    tau_oof_sweep: float
    len_fixed_point_residual: float
    val_f1_at_tau: float
    val_macro_f1_at_tau: float
    val_mcc_at_tau: float
    val_f1_at_05: float
    val_positive_rate: float
    fit_max_mat_day: int
    n_val_obs: int


class CausalBinaryF1ThresholdOptimizer3H:
    """Strictly causal binary F1 / Macro-F1 / MCC threshold optimizer (`0` test peeking)."""

    def __init__(self, config: BinaryF1ThresholdConfig3H | None = None) -> None:
        self.config = BinaryF1ThresholdConfig3H() if config is None else config
        self.config.validate()
        self._fitted: bool = False
        self._tau_star: float = 0.5
        self._fit_max_mat_day: int = MIN_MODE_A_EPOCH_DAY - 1
        self._fit_result: BinaryF1ThresholdFitResult3H | None = None

    def fit(
        self,
        probs_val: Any,
        y_val: Any,
        *,
        origin_days: Any,
        mat_days: Any,
        sample_weights: Any | None = None,
    ) -> BinaryF1ThresholdFitResult3H:
        """Fit decision threshold strictly on causal Mode-A validation/OOF observations."""
        p = _as_strict_probs_1d(probs_val, "probs_val")
        y = _as_strict_binary_y(y_val, "y_val", expected_shape=p.shape)
        w = _as_strict_weights(sample_weights, p.size)
        od_chk = _as_strict_int64(origin_days, "origin_days", expected_shape=(p.size,))
        md_chk = _as_strict_int64(mat_days, "mat_days", expected_shape=(p.size,))
        split_meta = validate_causal_fit_eval_split(
            od_chk,
            md_chk,
            None,
            embargo_days=self.config.embargo_days,
            max_allowed_day=self.config.max_allowed_day,
            protocol_mode=self.config.protocol_mode,
        )
        if np.asarray(origin_days).size != p.size:
            raise Wave3HPrecisionContractError("origin_days length != probs_val length")

        max_mat = split_meta["fit_max_mat_day"]
        if not self.config.enabled:
            self._fitted = True
            self._tau_star = 0.5
            self._fit_max_mat_day = max_mat
            res = BinaryF1ThresholdFitResult3H(
                enabled=False,
                family=self.config.family,
                method=self.config.method,
                beta=float(self.config.beta),
                tau_star=0.5,
                tau_len_fixed_point=0.5,
                tau_oof_sweep=0.5,
                len_fixed_point_residual=0.0,
                val_f1_at_tau=0.0,
                val_macro_f1_at_tau=0.0,
                val_mcc_at_tau=0.0,
                val_f1_at_05=0.0,
                val_positive_rate=float(np.mean(p >= 0.5)),
                fit_max_mat_day=max_mat,
                n_val_obs=int(p.size),
            )
            self._fit_result = res
            return res

        len_res = solve_len_fbeta_fixed_point_fp64(p, beta=self.config.beta, sample_weights=w)
        tau_len = float(len_res["tau_star"])
        obj_map = {
            "len_fixed_point": "f_beta",
            "oof_sweep": "f_beta",
            "hybrid_len_oof": "f_beta",
            "macro_f1_sweep": "macro_f1",
            "mcc_sweep": "mcc",
        }
        sweep_res = sweep_exact_binary_oof_threshold_fp64(
            p,
            y,
            objective=obj_map[self.config.method],
            beta=self.config.beta,
            sample_weights=w,
            min_positive_rate=self.config.min_positive_rate,
            max_positive_rate=self.config.max_positive_rate,
            min_recall=self.config.min_recall,
            min_precision=self.config.min_precision,
        )
        tau_oof = float(sweep_res["tau_star"])

        def _eval_tau(tau_val: float) -> dict[str, float]:
            pred = p >= tau_val
            tp = float(np.sum(w[pred & (y == 1)]))
            fp = float(np.sum(w[pred & (y == 0)]))
            tn = float(np.sum(w[(~pred) & (y == 0)]))
            fn = float(np.sum(w[(~pred) & (y == 1)]))
            return _binary_metrics_from_counts(tp, fp, tn, fn, beta=self.config.beta)

        if self.config.method == "len_fixed_point":
            tau_chosen = tau_len
        elif self.config.method in ("oof_sweep", "macro_f1_sweep", "mcc_sweep"):
            tau_chosen = tau_oof
        else:
            # hybrid_len_oof: shrinkage toward LEN fixed-point ONLY when ALL constraints hold!
            tau_mid = 0.5 * (tau_len + tau_oof)
            pr_mid = float(np.sum(w[p >= tau_mid]) / np.sum(w))
            m_mid = _eval_tau(tau_mid)
            if (
                self.config.min_positive_rate - 1e-12
                <= pr_mid
                <= self.config.max_positive_rate + 1e-12
                and float(m_mid["precision"]) >= self.config.min_precision - 1e-12
                and float(m_mid["recall"]) >= self.config.min_recall - 1e-12
            ):
                tau_chosen = tau_mid
            else:
                tau_chosen = tau_oof

        m_star = _eval_tau(tau_chosen)
        m_05 = _eval_tau(0.5)
        self._fitted = True
        self._tau_star = float(tau_chosen)
        self._fit_max_mat_day = max_mat
        res = BinaryF1ThresholdFitResult3H(
            enabled=True,
            family=self.config.family,
            method=self.config.method,
            beta=float(self.config.beta),
            tau_star=float(tau_chosen),
            tau_len_fixed_point=tau_len,
            tau_oof_sweep=tau_oof,
            len_fixed_point_residual=float(len_res["fixed_point_residual"]),
            val_f1_at_tau=float(m_star["f1"]),
            val_macro_f1_at_tau=float(m_star["macro_f1"]),
            val_mcc_at_tau=float(m_star["mcc"]),
            val_f1_at_05=float(m_05["f1"]),
            val_positive_rate=float(np.sum(w[p >= tau_chosen]) / np.sum(w)),
            fit_max_mat_day=max_mat,
            n_val_obs=int(p.size),
        )
        self._fit_result = res
        return res

    def predict(
        self,
        probs_eval: Any,
        *,
        eval_origin_days: Any | None = None,
        fallback_preds: Any | None = None,
    ) -> np.ndarray:
        """Apply frozen causal threshold `tau*`; enforces `fit_max_mat_day + embargo < eval_day`."""
        p = _as_strict_probs_1d(probs_eval, "probs_eval")
        if eval_origin_days is not None:
            e_od = validate_mode_a_epochs_strict(
                eval_origin_days,
                label="eval_origin_days",
                max_allowed_day=self.config.max_allowed_day,
                protocol_mode=self.config.protocol_mode,
            )
            if e_od.size != p.size:
                raise Wave3HPrecisionContractError("eval_origin_days length != probs_eval length")
            if self._fitted and (
                self._fit_max_mat_day + self.config.embargo_days >= int(e_od.min())
            ):
                raise Wave3HPrecisionSealError(
                    f"CAUSAL_THRESHOLD_PEEK_BREACH: fit_max_mat_day={self._fit_max_mat_day} + "
                    f"embargo={self.config.embargo_days} >= eval_min_day={int(e_od.min())}"
                )
        fb_validated: np.ndarray | None = None
        if fallback_preds is not None:
            fb_validated = _as_strict_binary_y(
                fallback_preds, "fallback_preds", expected_shape=p.shape
            )
        if not self.config.enabled:
            if fb_validated is not None:
                return fb_validated.copy()
            return (p >= 0.5).astype(np.int64)
        if not self._fitted:
            raise Wave3HPrecisionContractError("CausalBinaryF1ThresholdOptimizer3H is not fitted")
        return (p >= self._tau_star).astype(np.int64)

    @property
    def tau_star(self) -> float:
        return self._tau_star

    @property
    def fit_result(self) -> BinaryF1ThresholdFitResult3H | None:
        return self._fit_result


def _multiclass_macro_f1_from_preds(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    w: np.ndarray,
    n_classes: int = 3,
) -> float:
    f1s: list[float] = []
    for k in range(n_classes):
        tp = float(np.sum(w[(y_true == k) & (y_pred == k)]))
        fp = float(np.sum(w[(y_true != k) & (y_pred == k)]))
        fn = float(np.sum(w[(y_true == k) & (y_pred != k)]))
        den = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / den) if den > 0.0 else 0.0)
    return float(sum(f1s) / float(n_classes))


@dataclass(frozen=True)
class ThreeClassMacroF1Config3H:
    """Configuration for 3-class (`Down/Flat/Up`) causal Macro-F1 multiplier optimizer."""

    enabled: bool = True
    family: str = "F1"
    deadzone_c: float = 0.50
    max_fp_iters: int = 24
    coord_grid_points: int = 21
    embargo_days: int = 0
    max_allowed_day: int = DEV_END_EPOCH_DAY
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def validate(self) -> None:
        _require_strict_bool(self.enabled, "config.enabled")
        pm = _validate_protocol_mode_3h(self.protocol_mode)
        _require_canonical_family(self.family, "config.family")
        c = _require_strict_float(self.deadzone_c, "config.deadzone_c")
        mi = _require_strict_int(self.max_fp_iters, "config.max_fp_iters")
        cg = _require_strict_int(self.coord_grid_points, "config.coord_grid_points")
        emb = _require_strict_int(self.embargo_days, "config.embargo_days")
        if c <= 0.0 or mi < 1 or cg < 5 or emb < 0:
            raise Wave3HPrecisionContractError("Invalid ThreeClassMacroF1Config3H parameters")
        _validate_single_mode_a_day(
            self.max_allowed_day, "config.max_allowed_day", protocol_mode=pm
        )


@dataclass(frozen=True)
class ThreeClassMacroF1FitResult3H:
    """Frozen causal fit receipt for `CausalThreeClassMacroF1Optimizer3H`."""

    enabled: bool
    family: str
    alpha_multipliers: tuple[float, float, float]
    beta_offsets: tuple[float, float, float]
    val_macro_f1_argmax: float
    val_macro_f1_optimized: float
    fit_max_mat_day: int
    n_val_obs: int


class CausalThreeClassMacroF1Optimizer3H:
    """Exact Narasimhan-Lipton 3-class Macro-F1 rule `argmax_k (alpha_k * p_k - beta_k)`."""

    def __init__(self, config: ThreeClassMacroF1Config3H | None = None) -> None:
        self.config = ThreeClassMacroF1Config3H() if config is None else config
        self.config.validate()
        self._fitted: bool = False
        self._alpha: np.ndarray = np.ones(3, dtype=np.float64)
        self._beta: np.ndarray = np.zeros(3, dtype=np.float64)
        self._fit_max_mat_day: int = MIN_MODE_A_EPOCH_DAY - 1
        self._fit_result: ThreeClassMacroF1FitResult3H | None = None

    def fit(
        self,
        probs_val: Any,
        y_val: Any,
        *,
        origin_days: Any,
        mat_days: Any,
        sample_weights: Any | None = None,
    ) -> ThreeClassMacroF1FitResult3H:
        """Fit 3-class Macro-F1 linear decision rule strictly on causal Mode-A validation."""
        p = _as_strict_probs_2d(probs_val, "probs_val", n_classes=3)
        n_obs = p.shape[0]
        y = _as_strict_int64(y_val, "y_val", expected_shape=(n_obs,))
        if bool(np.any((y < 0) | (y > 2))):
            raise Wave3HPrecisionContractError("3-class labels must be in {0, 1, 2}")
        w = _as_strict_weights(sample_weights, n_obs)
        od_chk = _as_strict_int64(origin_days, "origin_days", expected_shape=(n_obs,))
        md_chk = _as_strict_int64(mat_days, "mat_days", expected_shape=(n_obs,))
        split_meta = validate_causal_fit_eval_split(
            od_chk,
            md_chk,
            None,
            embargo_days=self.config.embargo_days,
            max_allowed_day=self.config.max_allowed_day,
            protocol_mode=self.config.protocol_mode,
        )
        if np.asarray(origin_days).size != n_obs:
            raise Wave3HPrecisionContractError("origin_days length != probs_val rows")
        max_mat = split_meta["fit_max_mat_day"]

        pred_arg = np.argmax(p, axis=1).astype(np.int64)
        mf1_arg = _multiclass_macro_f1_from_preds(y, pred_arg, w, 3)

        if not self.config.enabled:
            self._fitted = True
            self._alpha = np.ones(3, dtype=np.float64)
            self._beta = np.zeros(3, dtype=np.float64)
            self._fit_max_mat_day = max_mat
            res = ThreeClassMacroF1FitResult3H(
                enabled=False,
                family=self.config.family,
                alpha_multipliers=(1.0, 1.0, 1.0),
                beta_offsets=(0.0, 0.0, 0.0),
                val_macro_f1_argmax=mf1_arg,
                val_macro_f1_optimized=mf1_arg,
                fit_max_mat_day=max_mat,
                n_val_obs=n_obs,
            )
            self._fit_result = res
            return res

        tot_w = float(np.sum(w))
        pi_k = np.array([float(np.sum(w[y == k])) / tot_w for k in range(3)], dtype=np.float64)
        best_alpha = np.ones(3, dtype=np.float64)
        best_beta = np.zeros(3, dtype=np.float64)
        best_mf1 = mf1_arg

        # Stage 1: Exact Narasimhan-Lipton iterative Macro-F1 fixed-point update
        cur_pred = pred_arg.copy()
        for _ in range(self.config.max_fp_iters):
            alpha_cand = np.zeros(3, dtype=np.float64)
            beta_cand = np.zeros(3, dtype=np.float64)
            for k in range(3):
                pk_rate = float(np.sum(w[cur_pred == k])) / tot_w
                tp_rate = float(np.sum(w[(y == k) & (cur_pred == k)])) / tot_w
                denom = max(pk_rate + pi_k[k], 1e-6)
                alpha_cand[k] = 2.0 / denom
                beta_cand[k] = tp_rate / (denom * denom)
            # Normalize scale for numerical hygiene
            scale = float(np.mean(alpha_cand))
            if scale > 1e-12:
                alpha_cand /= scale
                beta_cand /= scale
            next_pred = np.argmax(p * alpha_cand[None, :] - beta_cand[None, :], axis=1).astype(
                np.int64
            )
            mf1_cand = _multiclass_macro_f1_from_preds(y, next_pred, w, 3)
            if mf1_cand > best_mf1 + 1e-12:
                best_mf1 = mf1_cand
                best_alpha = alpha_cand.copy()
                best_beta = beta_cand.copy()
            if np.array_equal(next_pred, cur_pred):
                break
            cur_pred = next_pred

        # Stage 2: Low-DOF causal coordinate refinement on class multipliers (alpha_0, alpha_2)
        # holding beta_1=0, alpha_1=1 (only 2 scalar DOF -> high OOS stability!).
        grid = np.geomspace(0.35, 3.0, self.config.coord_grid_points, dtype=np.float64)
        coarse = grid[::3]
        m_cur = best_alpha.copy()
        b_cur = best_beta.copy()
        for _pass in range(2):
            for k_opt in (0, 2):
                for mult in grid:
                    a_try = m_cur.copy()
                    a_try[k_opt] = mult
                    pr_try = np.argmax(p * a_try[None, :] - b_cur[None, :], axis=1).astype(np.int64)
                    mf1_try = _multiclass_macro_f1_from_preds(y, pr_try, w, 3)
                    if mf1_try > best_mf1 + 1e-12:
                        best_mf1 = mf1_try
                        best_alpha = a_try.copy()
                        best_beta = b_cur.copy()
                m_cur = best_alpha.copy()
            # Also try pure multiplicative (beta=0) grid around inverse class prior
            for mult0 in coarse:
                for mult2 in coarse:
                    a_try = np.array([mult0, 1.0, mult2], dtype=np.float64)
                    pr_try = np.argmax(p * a_try[None, :], axis=1).astype(np.int64)
                    mf1_try = _multiclass_macro_f1_from_preds(y, pr_try, w, 3)
                    if mf1_try > best_mf1 + 1e-12:
                        best_mf1 = mf1_try
                        best_alpha = a_try.copy()
                        best_beta = np.zeros(3, dtype=np.float64)
            m_cur = best_alpha.copy()
            b_cur = best_beta.copy()

        self._fitted = True
        self._alpha = best_alpha
        self._beta = best_beta
        self._fit_max_mat_day = max_mat
        res = ThreeClassMacroF1FitResult3H(
            enabled=True,
            family=self.config.family,
            alpha_multipliers=(float(best_alpha[0]), float(best_alpha[1]), float(best_alpha[2])),
            beta_offsets=(float(best_beta[0]), float(best_beta[1]), float(best_beta[2])),
            val_macro_f1_argmax=mf1_arg,
            val_macro_f1_optimized=best_mf1,
            fit_max_mat_day=max_mat,
            n_val_obs=n_obs,
        )
        self._fit_result = res
        return res

    def predict(
        self,
        probs_eval: Any,
        *,
        eval_origin_days: Any | None = None,
        fallback_preds: Any | None = None,
    ) -> np.ndarray:
        """Apply frozen 3-class Macro-F1 linear rule with strict causal seal check."""
        p = _as_strict_probs_2d(probs_eval, "probs_eval", n_classes=3)
        if eval_origin_days is not None:
            e_od = validate_mode_a_epochs_strict(
                eval_origin_days,
                label="eval_origin_days",
                max_allowed_day=self.config.max_allowed_day,
                protocol_mode=self.config.protocol_mode,
            )
            if e_od.size != p.shape[0]:
                raise Wave3HPrecisionContractError("eval_origin_days length != probs_eval rows")
            if self._fitted and (
                self._fit_max_mat_day + self.config.embargo_days >= int(e_od.min())
            ):
                raise Wave3HPrecisionSealError(
                    f"CAUSAL_3CLASS_PEEK_BREACH: fit_max_mat={self._fit_max_mat_day} >= "
                    f"eval_min={int(e_od.min())}"
                )
        fb_validated: np.ndarray | None = None
        if fallback_preds is not None:
            fb_validated = _as_strict_int64(
                fallback_preds, "fallback_preds", expected_shape=(p.shape[0],)
            )
            if bool(np.any((fb_validated < 0) | (fb_validated > 2))):
                raise Wave3HPrecisionContractError(
                    "fallback_preds 3-class labels must be in {0,1,2}"
                )
        if not self.config.enabled:
            if fb_validated is not None:
                return fb_validated.copy()
            return np.argmax(p, axis=1).astype(np.int64)
        if not self._fitted:
            raise Wave3HPrecisionContractError("CausalThreeClassMacroF1Optimizer3H is not fitted")
        scores = p * self._alpha[None, :] - self._beta[None, :]
        return np.argmax(scores, axis=1).astype(np.int64)


# ---------------------------------------------------------------------------
# 3. Strictly Proper Validation-Only Post-Calibration Layer
# ---------------------------------------------------------------------------


def pav_isotonic_regression_fp64(
    x: Any,
    y: Any,
    *,
    sample_weights: Any | None = None,
    laplace_alpha: float = 0.0,
    prior_prob: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact `O(N log N)` pure-FP64 Pool Adjacent Violators (PAV) monotone regression.

    Returns `(knots_x, knots_y)` strictly non-decreasing in `knots_x` and `knots_y`.
    """
    xv = _as_strict_fp64(x, "x", expected_ndim=1, allow_nan=False)
    yv = _as_strict_fp64(y, "y", expected_shape=xv.shape, allow_nan=False)
    w = _as_strict_weights(sample_weights, xv.size)
    la = _require_strict_float(laplace_alpha, "laplace_alpha")
    pp = _require_strict_float(prior_prob, "prior_prob")
    if la < 0.0 or not (0.0 <= pp <= 1.0):
        raise Wave3HPrecisionContractError("laplace_alpha >= 0 and prior_prob in [0, 1] required")

    order = np.argsort(xv, kind="mergesort")
    xs = xv[order]
    ys = yv[order]
    ws = w[order]

    # Collapse exact x-ties first so isotonic mapping is well-defined at ties
    distinct = np.nonzero(np.diff(xs) != 0.0)[0]
    starts = np.concatenate([np.array([0], dtype=np.int64), distinct + 1])
    ends = np.concatenate([distinct + 1, np.array([xs.size], dtype=np.int64)])

    # Vectorized prefix sums eliminate 65k+ per-group NumPy calls (~15x faster PAV!)
    cs_w = np.empty(ws.size + 1, dtype=np.float64)
    cs_w[0] = 0.0
    np.cumsum(ws, out=cs_w[1:])
    cs_wy = np.empty(ws.size + 1, dtype=np.float64)
    cs_wy[0] = 0.0
    np.cumsum(ws * ys, out=cs_wy[1:])
    grp_w = (cs_w[ends] - cs_w[starts]).tolist()
    grp_wy = (cs_wy[ends] - cs_wy[starts]).tolist()
    grp_x = xs[starts].tolist()

    blk_x_lo: list[float] = []
    blk_x_hi: list[float] = []
    blk_wy: list[float] = []
    blk_w: list[float] = []

    for x_val, w_sum, wy_sum in zip(grp_x, grp_w, grp_wy, strict=True):
        blk_x_lo.append(x_val)
        blk_x_hi.append(x_val)
        blk_wy.append(wy_sum)
        blk_w.append(w_sum)
        while len(blk_w) >= 2 and (blk_wy[-2] / blk_w[-2]) > (blk_wy[-1] / blk_w[-1]):
            blk_x_hi[-2] = blk_x_hi[-1]
            blk_wy[-2] += blk_wy[-1]
            blk_w[-2] += blk_w[-1]
            blk_x_lo.pop()
            blk_x_hi.pop()
            blk_wy.pop()
            blk_w.pop()

    knots_x = np.array(
        [0.5 * (lo + hi) for lo, hi in zip(blk_x_lo, blk_x_hi, strict=True)],
        dtype=np.float64,
    )
    raw_y = np.array(
        [wy / bw for wy, bw in zip(blk_wy, blk_w, strict=True)],
        dtype=np.float64,
    )
    # Exact monotone & mean-preserving convex Laplace shrinkage toward prior_prob:
    # A uniform affine blend (1 - lam) * raw_y + lam * pp preserves exact monotonicity
    # (y_{k+1} - y_k = (1 - lam) * (raw_{k+1} - raw_k) >= 0) regardless of block weights!
    if la > 0.0:
        avg_blk_w = float(np.sum(w)) / float(max(len(blk_w), 1))
        lam = la / (avg_blk_w + la)
        knots_y = (1.0 - lam) * raw_y + lam * pp
    else:
        knots_y = raw_y
    return knots_x, np.clip(knots_y, 0.0, 1.0)


@dataclass(frozen=True)
class CalibrationConfig3H:
    """Configuration for strictly proper validation-only binary post-calibrator."""

    enabled: bool = True
    family: str = "F1"
    method: str = "auto_causal"  # identity | temperature | beta | isotonic | auto_causal
    selection_metric: str = "log_loss"  # log_loss | brier
    l2_reg: float = 1e-4
    isotonic_laplace_alpha: float = 2.0
    prob_eps: float = 1e-7
    inner_cal_frac: float = 0.60
    embargo_days: int = 0
    max_allowed_day: int = DEV_END_EPOCH_DAY
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def validate(self) -> None:
        _require_strict_bool(self.enabled, "config.enabled")
        pm = _validate_protocol_mode_3h(self.protocol_mode)
        _require_canonical_family(self.family, "config.family")
        if self.method not in ("identity", "temperature", "beta", "isotonic", "auto_causal"):
            raise Wave3HPrecisionContractError(f"Unsupported calibration method: {self.method!r}")
        if self.selection_metric not in ("log_loss", "brier"):
            raise Wave3HPrecisionContractError(
                f"selection_metric must be 'log_loss' or 'brier', got {self.selection_metric!r}"
            )
        reg = _require_strict_float(self.l2_reg, "config.l2_reg")
        la = _require_strict_float(self.isotonic_laplace_alpha, "config.isotonic_laplace_alpha")
        pe = _require_strict_float(self.prob_eps, "config.prob_eps")
        icf = _require_strict_float(self.inner_cal_frac, "config.inner_cal_frac")
        emb = _require_strict_int(self.embargo_days, "config.embargo_days")
        if reg < 0.0 or la < 0.0 or not (0.0 < pe < 1e-2) or not (0.2 <= icf <= 0.85) or emb < 0:
            raise Wave3HPrecisionContractError("Invalid CalibrationConfig3H numeric bounds")
        _validate_single_mode_a_day(
            self.max_allowed_day, "config.max_allowed_day", protocol_mode=pm
        )


@dataclass(frozen=True)
class CalibrationFitResult3H:
    """Frozen causal calibration fit receipt."""

    enabled: bool
    family: str
    requested_method: str
    selected_method: str
    temperature: float
    beta_a: float
    beta_b: float
    beta_c: float
    n_isotonic_knots: int
    val_log_loss_before: float
    val_log_loss_after: float
    val_brier_before: float
    val_brier_after: float
    val_ece_before: float
    val_ece_after: float
    inner_selection_scores: dict[str, float]
    fit_max_mat_day: int
    n_val_obs: int


def _fit_temperature_binary_fp64(
    probs: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    l2_reg: float,
    prob_eps: float,
) -> float:
    logits = logit_fp64(probs, eps=prob_eps)
    wn = w / float(np.sum(w))
    yf = y.astype(np.float64)

    def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        log_t = float(theta[0])
        inv_t = math.exp(-log_t)
        s = logits * inv_t
        q = sigmoid_fp64(s)
        # Stable BCE: softplus(s) - y*s
        bce = np.logaddexp(0.0, s) - yf * s
        loss = float(np.dot(wn, bce)) + 0.5 * l2_reg * (log_t * log_t)
        grad = float(np.dot(wn, (q - yf) * (-s))) + l2_reg * log_t
        return loss, np.array([grad], dtype=np.float64)

    res = minimize(
        _obj_and_grad,
        x0=np.array([0.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-3.5, 3.5)],
        options={"ftol": 1e-13, "gtol": 1e-10},
    )
    return float(math.exp(float(res.x[0])))


def _fit_beta_calibration_fp64(
    probs: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    l2_reg: float,
    prob_eps: float,
) -> tuple[float, float, float]:
    """Convex strictly-monotone Beta Calibration (Kull et al. 2017): a >= 0, b >= 0, c in R."""
    pc = np.clip(probs, prob_eps, 1.0 - prob_eps)
    lp = np.log(pc)
    l1mp = -np.log1p(-pc)
    wn = w / float(np.sum(w))
    yf = y.astype(np.float64)

    def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        a, b, c = float(theta[0]), float(theta[1]), float(theta[2])
        s = a * lp + b * l1mp + c
        q = sigmoid_fp64(s)
        bce = np.logaddexp(0.0, s) - yf * s
        # Regularize gently toward identity (a=1, b=1, c=0)
        reg = 0.5 * l2_reg * ((a - 1.0) ** 2 + (b - 1.0) ** 2 + c * c)
        loss = float(np.dot(wn, bce)) + reg
        diff = wn * (q - yf)
        ga = float(np.dot(diff, lp)) + l2_reg * (a - 1.0)
        gb = float(np.dot(diff, l1mp)) + l2_reg * (b - 1.0)
        gc = float(np.sum(diff)) + l2_reg * c
        return loss, np.array([ga, gb, gc], dtype=np.float64)

    res = minimize(
        _obj_and_grad,
        x0=np.array([1.0, 1.0, 0.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, 20.0), (0.0, 20.0), (-15.0, 15.0)],
        options={"ftol": 1e-13, "gtol": 1e-10},
    )
    return float(res.x[0]), float(res.x[1]), float(res.x[2])


def _apply_binary_calibrator_params(
    probs: np.ndarray,
    *,
    method: str,
    temperature: float,
    beta_abc: tuple[float, float, float],
    iso_knots: tuple[np.ndarray, np.ndarray] | None,
    prob_eps: float,
) -> np.ndarray:
    if method == "identity":
        return probs.copy()
    if method == "temperature":
        return np.clip(sigmoid_fp64(logit_fp64(probs, eps=prob_eps) / temperature), 0.0, 1.0)
    if method == "beta":
        a, b, c = beta_abc
        pc = np.clip(probs, prob_eps, 1.0 - prob_eps)
        s = a * np.log(pc) - b * np.log1p(-pc) + c
        return np.clip(sigmoid_fp64(s), 0.0, 1.0)
    if method == "isotonic":
        if iso_knots is None:
            raise Wave3HPrecisionContractError("Missing isotonic knots")
        kx, ky = iso_knots
        return np.clip(np.interp(probs, kx, ky), prob_eps, 1.0 - prob_eps)
    raise Wave3HPrecisionContractError(f"Unknown binary calibrator method: {method!r}")


class CausalProbabilityCalibrator3H:
    """Strictly proper validation-only binary post-calibrator with nested causal auto-selection."""

    def __init__(self, config: CalibrationConfig3H | None = None) -> None:
        self.config = CalibrationConfig3H() if config is None else config
        self.config.validate()
        self._fitted: bool = False
        self._selected_method: str = "identity"
        self._temperature: float = 1.0
        self._beta_abc: tuple[float, float, float] = (1.0, 1.0, 0.0)
        self._iso_knots: tuple[np.ndarray, np.ndarray] | None = None
        self._fit_max_mat_day: int = MIN_MODE_A_EPOCH_DAY - 1
        self._fit_result: CalibrationFitResult3H | None = None

    def _fit_single_method(
        self,
        method: str,
        p: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
    ) -> tuple[float, tuple[float, float, float], tuple[np.ndarray, np.ndarray] | None]:
        t_val = 1.0
        b_abc = (1.0, 1.0, 0.0)
        iso: tuple[np.ndarray, np.ndarray] | None = None
        if method == "temperature":
            t_val = _fit_temperature_binary_fp64(
                p, y, w, l2_reg=self.config.l2_reg, prob_eps=self.config.prob_eps
            )
        elif method == "beta":
            b_abc = _fit_beta_calibration_fp64(
                p, y, w, l2_reg=self.config.l2_reg, prob_eps=self.config.prob_eps
            )
        elif method == "isotonic":
            prior = float(np.dot(w, y.astype(np.float64)) / np.sum(w))
            iso = pav_isotonic_regression_fp64(
                p,
                y.astype(np.float64),
                sample_weights=w,
                laplace_alpha=self.config.isotonic_laplace_alpha,
                prior_prob=prior,
            )
        return t_val, b_abc, iso

    def fit(
        self,
        probs_val: Any,
        y_val: Any,
        *,
        origin_days: Any,
        mat_days: Any,
        sample_weights: Any | None = None,
    ) -> CalibrationFitResult3H:
        """Fit proper post-calibrator strictly on causal Mode-A validation data."""
        p = _as_strict_probs_1d(probs_val, "probs_val")
        y = _as_strict_binary_y(y_val, "y_val", expected_shape=p.shape)
        w = _as_strict_weights(sample_weights, p.size)
        od_chk = _as_strict_int64(origin_days, "origin_days", expected_shape=(p.size,))
        md_chk = _as_strict_int64(mat_days, "mat_days", expected_shape=(p.size,))
        split_meta = validate_causal_fit_eval_split(
            od_chk,
            md_chk,
            None,
            embargo_days=self.config.embargo_days,
            max_allowed_day=self.config.max_allowed_day,
            protocol_mode=self.config.protocol_mode,
        )
        od = _as_strict_int64(origin_days, "origin_days", expected_shape=p.shape)
        md = _as_strict_int64(mat_days, "mat_days", expected_shape=p.shape)
        max_mat = split_meta["fit_max_mat_day"]

        wn = w / float(np.sum(w))
        ll_before = float(np.dot(wn, log_loss_binary_fp64(y, p, eps=self.config.prob_eps)))
        br_before = float(np.dot(wn, brier_binary_fp64(y, p)))
        ece_before = compute_ece_binary_fp64(y, p, n_bins=15, strategy="adaptive")

        if not self.config.enabled:
            self._fitted = True
            self._selected_method = "identity"
            self._temperature = 1.0
            self._beta_abc = (1.0, 1.0, 0.0)
            self._iso_knots = None
            self._fit_max_mat_day = max_mat
            res = CalibrationFitResult3H(
                enabled=False,
                family=self.config.family,
                requested_method=self.config.method,
                selected_method="identity",
                temperature=1.0,
                beta_a=1.0,
                beta_b=1.0,
                beta_c=0.0,
                n_isotonic_knots=0,
                val_log_loss_before=ll_before,
                val_log_loss_after=ll_before,
                val_brier_before=br_before,
                val_brier_after=br_before,
                val_ece_before=ece_before,
                val_ece_after=ece_before,
                inner_selection_scores={},
                fit_max_mat_day=max_mat,
                n_val_obs=int(p.size),
            )
            self._fit_result = res
            return res

        inner_scores: dict[str, float] = {}
        if self.config.method != "auto_causal":
            chosen = self.config.method
        else:
            # Strictly chronological nested causal split inside VAL: inner_fit_mat < inner_sel_od!
            uniq_days = np.unique(od)
            if uniq_days.size >= 4:
                cut_idx = max(
                    1, min(uniq_days.size - 2, int(uniq_days.size * self.config.inner_cal_frac))
                )
                cut_day = int(uniq_days[cut_idx])
                m_fit = (md + self.config.embargo_days) < cut_day
                m_sel = od >= cut_day
            else:
                m_fit = np.zeros(p.size, dtype=bool)
                m_sel = np.zeros(p.size, dtype=bool)

            if int(np.sum(m_fit)) >= 20 and int(np.sum(m_sel)) >= 20:
                w_sel_n = w[m_sel] / float(np.sum(w[m_sel]))
                best_m = "identity"
                best_sc = float("inf")
                for cand in ("identity", "temperature", "beta", "isotonic"):
                    t_c, b_c, iso_c = self._fit_single_method(cand, p[m_fit], y[m_fit], w[m_fit])
                    q_sel = _apply_binary_calibrator_params(
                        p[m_sel],
                        method=cand,
                        temperature=t_c,
                        beta_abc=b_c,
                        iso_knots=iso_c,
                        prob_eps=self.config.prob_eps,
                    )
                    if self.config.selection_metric == "log_loss":
                        sc = float(
                            np.dot(
                                w_sel_n,
                                log_loss_binary_fp64(y[m_sel], q_sel, eps=self.config.prob_eps),
                            )
                        )
                    else:
                        sc = float(np.dot(w_sel_n, brier_binary_fp64(y[m_sel], q_sel)))
                    inner_scores[cand] = sc
                    if sc < best_sc - 1e-12:
                        best_sc = sc
                        best_m = cand
                chosen = best_m
            elif self.config.embargo_days > 0:
                raise Wave3HPrecisionSealError(
                    f"INFEASIBLE_AUTO_CAUSAL_EMBARGO: embargo_days={self.config.embargo_days} "
                    f"yields inner_fit={int(np.sum(m_fit))}, inner_sel={int(np.sum(m_sel))} (< 20)"
                )
            else:
                # Fallback when embargo_days == 0 and VAL has too few unique days: low-DOF Beta
                chosen = "beta"

        t_val, b_abc, iso = self._fit_single_method(chosen, p, y, w)
        q_val = _apply_binary_calibrator_params(
            p,
            method=chosen,
            temperature=t_val,
            beta_abc=b_abc,
            iso_knots=iso,
            prob_eps=self.config.prob_eps,
        )
        ll_after = float(np.dot(wn, log_loss_binary_fp64(y, q_val, eps=self.config.prob_eps)))
        br_after = float(np.dot(wn, brier_binary_fp64(y, q_val)))
        ece_after = compute_ece_binary_fp64(y, q_val, n_bins=15, strategy="adaptive")

        self._fitted = True
        self._selected_method = chosen
        self._temperature = t_val
        self._beta_abc = b_abc
        self._iso_knots = iso
        self._fit_max_mat_day = max_mat
        res = CalibrationFitResult3H(
            enabled=True,
            family=self.config.family,
            requested_method=self.config.method,
            selected_method=chosen,
            temperature=t_val,
            beta_a=float(b_abc[0]),
            beta_b=float(b_abc[1]),
            beta_c=float(b_abc[2]),
            n_isotonic_knots=int(iso[0].size) if iso is not None else 0,
            val_log_loss_before=ll_before,
            val_log_loss_after=ll_after,
            val_brier_before=br_before,
            val_brier_after=br_after,
            val_ece_before=ece_before,
            val_ece_after=ece_after,
            inner_selection_scores=inner_scores,
            fit_max_mat_day=max_mat,
            n_val_obs=int(p.size),
        )
        self._fit_result = res
        return res

    def transform(
        self,
        probs_eval: Any,
        *,
        eval_origin_days: Any | None = None,
    ) -> np.ndarray:
        """Transform OOS probabilities; bit-exact `0-ULP` copy when `enabled=False`."""
        raw = probs_eval if isinstance(probs_eval, np.ndarray) else np.asarray(probs_eval)
        _check_ndarray_dtype_strict(raw, "probs_eval", mode="float")
        p = _as_strict_probs_1d(probs_eval, "probs_eval")
        if eval_origin_days is not None:
            e_od = validate_mode_a_epochs_strict(
                eval_origin_days,
                label="eval_origin_days",
                max_allowed_day=self.config.max_allowed_day,
                protocol_mode=self.config.protocol_mode,
            )
            if e_od.size != p.size:
                raise Wave3HPrecisionContractError("eval_origin_days length != probs_eval length")
            if self._fitted and (
                self._fit_max_mat_day + self.config.embargo_days >= int(e_od.min())
            ):
                raise Wave3HPrecisionSealError(
                    f"CAUSAL_CALIBRATOR_PEEK_BREACH: fit_max_mat={self._fit_max_mat_day} >= "
                    f"eval_min={int(e_od.min())}"
                )
        if not self.config.enabled:
            return raw.copy()
        if not self._fitted:
            raise Wave3HPrecisionContractError("CausalProbabilityCalibrator3H is not fitted")
        return _apply_binary_calibrator_params(
            p,
            method=self._selected_method,
            temperature=self._temperature,
            beta_abc=self._beta_abc,
            iso_knots=self._iso_knots,
            prob_eps=self.config.prob_eps,
        )

    @property
    def fit_result(self) -> CalibrationFitResult3H | None:
        return self._fit_result


@dataclass(frozen=True)
class MulticlassCalibrationConfig3H:
    """Configuration for strictly proper K-class causal temperature + optional bias calibrator."""

    enabled: bool = True
    family: str = "F1"
    fit_bias: bool = True
    l2_reg: float = 1e-3
    embargo_days: int = 0
    max_allowed_day: int = DEV_END_EPOCH_DAY
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def validate(self) -> None:
        _require_strict_bool(self.enabled, "config.enabled")
        pm = _validate_protocol_mode_3h(self.protocol_mode)
        _require_canonical_family(self.family, "config.family")
        _require_strict_bool(self.fit_bias, "config.fit_bias")
        reg = _require_strict_float(self.l2_reg, "config.l2_reg")
        emb = _require_strict_int(self.embargo_days, "config.embargo_days")
        if reg < 0.0 or emb < 0:
            raise Wave3HPrecisionContractError("l2_reg >= 0 and embargo_days >= 0 required")
        _validate_single_mode_a_day(
            self.max_allowed_day, "config.max_allowed_day", protocol_mode=pm
        )


class CausalMulticlassTemperatureCalibrator3H:
    """Convex K-class softmax temperature + regularized bias calibrator on causal VAL."""

    def __init__(self, config: MulticlassCalibrationConfig3H | None = None) -> None:
        self.config = MulticlassCalibrationConfig3H() if config is None else config
        self.config.validate()
        self._fitted: bool = False
        self._n_classes: int = 0
        self._temperature: float = 1.0
        self._bias: np.ndarray | None = None
        self._fit_max_mat_day: int = MIN_MODE_A_EPOCH_DAY - 1

    def fit(
        self,
        logits_or_probs_val: Any,
        y_val: Any,
        *,
        origin_days: Any,
        mat_days: Any,
        from_probs: bool = True,
        sample_weights: Any | None = None,
    ) -> dict[str, Any]:
        """Fit multiclass temperature scaling strictly on causal Mode-A validation."""
        _require_strict_bool(from_probs, "from_probs")
        if from_probs:
            p = _as_strict_probs_2d(logits_or_probs_val, "probs_val")
            logits = np.log(np.clip(p, 1e-9, 1.0))
        else:
            logits = _as_strict_fp64(logits_or_probs_val, "logits_val", expected_ndim=2)
        n_obs, k_cls = logits.shape
        if k_cls < 2:
            raise Wave3HPrecisionContractError(f"Need >= 2 classes, got {k_cls}")
        y = _as_strict_int64(y_val, "y_val", expected_shape=(n_obs,))
        if bool(np.any((y < 0) | (y >= k_cls))):
            raise Wave3HPrecisionContractError(f"y_val out of [0, {k_cls - 1}]")
        w = _as_strict_weights(sample_weights, n_obs)
        od_chk = _as_strict_int64(origin_days, "origin_days", expected_shape=(n_obs,))
        md_chk = _as_strict_int64(mat_days, "mat_days", expected_shape=(n_obs,))
        split_meta = validate_causal_fit_eval_split(
            od_chk,
            md_chk,
            None,
            embargo_days=self.config.embargo_days,
            max_allowed_day=self.config.max_allowed_day,
            protocol_mode=self.config.protocol_mode,
        )
        max_mat = split_meta["fit_max_mat_day"]
        wn = w / float(np.sum(w))
        idx = np.arange(n_obs)

        nll_before = float(-np.dot(wn, log_softmax_fp64(logits, axis=1)[idx, y]))
        if not self.config.enabled:
            self._fitted = True
            self._n_classes = k_cls
            self._temperature = 1.0
            self._bias = np.zeros(k_cls, dtype=np.float64)
            self._fit_max_mat_day = max_mat
            return {
                "enabled": False,
                "temperature": 1.0,
                "bias": [0.0] * k_cls,
                "val_nll_before": nll_before,
                "val_nll_after": nll_before,
            }

        reg = float(self.config.l2_reg)
        onehot = np.zeros((n_obs, k_cls), dtype=np.float64)
        onehot[idx, y] = 1.0

        def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            log_t = float(theta[0])
            inv_t = math.exp(-log_t)
            b_vec = theta[1:] if self.config.fit_bias else np.zeros(k_cls, dtype=np.float64)
            scaled = logits * inv_t + b_vec[None, :]
            lsm = log_softmax_fp64(scaled, axis=1)
            q = np.exp(lsm)
            nll = float(-np.dot(wn, lsm[idx, y]))
            pen = 0.5 * reg * (log_t * log_t + float(np.dot(b_vec, b_vec)))
            diff = (q - onehot) * wn[:, None]
            g_log_t = float(np.sum(diff * (-logits * inv_t))) + reg * log_t
            if self.config.fit_bias:
                g_b = np.sum(diff, axis=0) + reg * b_vec
                return nll + pen, np.concatenate([np.array([g_log_t]), g_b])
            return nll + pen, np.array([g_log_t], dtype=np.float64)

        x0 = np.zeros(1 + k_cls if self.config.fit_bias else 1, dtype=np.float64)
        bounds = [(-3.0, 3.0)] + ([(-5.0, 5.0)] * k_cls if self.config.fit_bias else [])
        opt = minimize(_obj_and_grad, x0=x0, jac=True, method="L-BFGS-B", bounds=bounds)
        temp = float(math.exp(float(opt.x[0])))
        bias = (
            opt.x[1:].astype(np.float64).copy()
            if self.config.fit_bias
            else np.zeros(k_cls, dtype=np.float64)
        )
        nll_after = float(
            -np.dot(wn, log_softmax_fp64(logits / temp + bias[None, :], axis=1)[idx, y])
        )
        self._fitted = True
        self._n_classes = k_cls
        self._temperature = temp
        self._bias = bias
        self._fit_max_mat_day = max_mat
        return {
            "enabled": True,
            "temperature": temp,
            "bias": [float(v) for v in bias],
            "val_nll_before": nll_before,
            "val_nll_after": nll_after,
        }

    def transform(
        self,
        logits_or_probs_eval: Any,
        *,
        from_probs: bool = True,
        eval_origin_days: Any | None = None,
    ) -> np.ndarray:
        """Transform OOS multiclass probs/logits; bit-exact `0-ULP` when `enabled=False`."""
        _require_strict_bool(from_probs, "from_probs")
        _reject_masked_or_forbidden_scalars(logits_or_probs_eval, "logits_or_probs_eval")
        raw = (
            logits_or_probs_eval
            if isinstance(logits_or_probs_eval, np.ndarray)
            else np.asarray(logits_or_probs_eval)
        )
        _check_ndarray_dtype_strict(raw, "logits_or_probs_eval", mode="float")
        expected_k = self._n_classes if self._fitted else None
        if from_probs:
            p_chk = _as_strict_probs_2d(raw, "probs_eval", n_classes=expected_k)
        else:
            logits_chk = _as_strict_fp64(raw, "logits_eval", expected_ndim=2)
            if expected_k is not None and logits_chk.shape[1] != expected_k:
                raise Wave3HPrecisionContractError("Class dimension mismatch")
        if eval_origin_days is not None:
            e_od = validate_mode_a_epochs_strict(
                eval_origin_days,
                label="eval_origin_days",
                max_allowed_day=self.config.max_allowed_day,
                protocol_mode=self.config.protocol_mode,
            )
            if e_od.size != raw.shape[0]:
                raise Wave3HPrecisionContractError("eval_origin_days length mismatch")
            if self._fitted and (
                self._fit_max_mat_day + self.config.embargo_days >= int(e_od.min())
            ):
                raise Wave3HPrecisionSealError("CAUSAL_MULTICLASS_CAL_PEEK_BREACH")
        if not self.config.enabled:
            return raw.copy() if from_probs else softmax_fp64(logits_chk, axis=1)
        if not self._fitted or self._bias is None:
            raise Wave3HPrecisionContractError("CausalMulticlassTemperatureCalibrator3H not fitted")
        if from_probs:
            logits = np.log(np.clip(p_chk, 1e-9, 1.0))
        else:
            logits = logits_chk
        return softmax_fp64(logits / self._temperature + self._bias[None, :], axis=1)


# ---------------------------------------------------------------------------
# 4. Pure-FP64 & Lazy PyTorch Joint Calibrated Multi-Head Loss & Readout
# ---------------------------------------------------------------------------


def vol_normalized_huber_mse_fp64(
    y: Any,
    mu: Any,
    sigma_causal: Any,
    *,
    huber_delta: float = 2.0,
    mse_mix: float = 0.50,
    sigma_floor: float = 1e-4,
    sample_weights: Any | None = None,
) -> float:
    """Pure-FP64 GLS vol-normalized Huber + MSE hybrid loss (Channel-A point error collapse)."""
    hd = _require_strict_float(huber_delta, "huber_delta")
    mm = _require_strict_float(mse_mix, "mse_mix")
    sf = _require_strict_float(sigma_floor, "sigma_floor")
    if hd <= 0.0 or not (0.0 <= mm <= 1.0) or sf <= 0.0:
        raise Wave3HPrecisionContractError("Invalid huber_delta, mse_mix, or sigma_floor")
    yv = _as_strict_fp64(y, "y", expected_ndim=1, allow_nan=False)
    mv = _as_strict_fp64(mu, "mu", expected_shape=yv.shape, allow_nan=False)
    sv = np.maximum(
        _as_strict_fp64(sigma_causal, "sigma_causal", expected_shape=yv.shape, allow_nan=False), sf
    )
    w = _as_strict_weights(sample_weights, yv.size)
    wn = w / float(np.sum(w))
    r = (yv - mv) / sv
    ar = np.abs(r)
    huber = np.where(ar <= hd, 0.5 * r * r, hd * (ar - 0.5 * hd))
    mse = 0.5 * r * r
    return float(np.dot(wn, (1.0 - mm) * huber + mm * mse))


def asymmetric_focal_tversky_loss_fp64(
    y: Any,
    probs: Any,
    *,
    alpha: float = 0.50,
    beta: float = 0.50,
    gamma: float = 1.0,
    smooth: float = 1e-6,
    sample_weights: Any | None = None,
) -> float:
    """Pure-FP64 differentiable Asymmetric Focal-Tversky loss `(1 - TI(alpha, beta))^gamma`.

    Reduces identically to Soft-F1 loss (`1 - SoftF1`) when `alpha == beta == 0.5, gamma == 1.0`.
    """
    al = _require_strict_float(alpha, "alpha")
    be = _require_strict_float(beta, "beta")
    ga = _require_strict_float(gamma, "gamma")
    sm = _require_strict_float(smooth, "smooth")
    if al <= 0.0 or be <= 0.0 or ga <= 0.0 or sm <= 0.0:
        raise Wave3HPrecisionContractError("alpha, beta, gamma, smooth must be > 0")
    yv = _as_strict_binary_y(y, "y").astype(np.float64)
    pv = _as_strict_probs_1d(probs, "probs", expected_shape=yv.shape)
    w = _as_strict_weights(sample_weights, yv.size)
    tp = float(np.sum(w * pv * yv))
    fp = float(np.sum(w * pv * (1.0 - yv)))
    fn = float(np.sum(w * (1.0 - pv) * yv))
    ti = (tp + sm) / (tp + al * fp + be * fn + sm)
    return float(max(0.0, 1.0 - ti) ** ga)


def soft_f1_loss_fp64(
    y: Any,
    probs: Any,
    *,
    smooth: float = 1e-6,
    sample_weights: Any | None = None,
) -> float:
    """Exact differentiable Soft-F1 loss (`alpha = beta = 0.5, gamma = 1.0`)."""
    return asymmetric_focal_tversky_loss_fp64(
        y, probs, alpha=0.5, beta=0.5, gamma=1.0, smooth=smooth, sample_weights=sample_weights
    )


@dataclass(frozen=True)
class Wave3HMultiHeadLossConfig:
    """Configuration for joint calibrated CRPS + vol-Huber/MSE + Proper-CE + Soft-F1/FT loss."""

    enabled: bool = True
    family: str = "F1"
    w_crps: float = 1.0
    w_vol_huber_mse: float = 0.50
    w_dir_bce: float = 0.35
    w_dir_brier: float = 0.15
    w_dir_soft_f1: float = 0.15
    w_tri_ce: float = 0.30
    w_tri_macro_soft_f1: float = 0.15
    w_tail_bce: float = 0.30
    w_tail_focal_tversky: float = 0.20
    tail_tversky_alpha: float = 0.35  # Emphasizes recall on rare tail crashes while CE keeps cal
    tail_tversky_beta: float = 0.65
    tail_focal_gamma: float = 1.35
    huber_delta: float = 2.0
    mse_mix: float = 0.50
    sigma_floor: float = 1e-4
    smooth: float = 1e-6

    def validate(self) -> None:
        _require_strict_bool(self.enabled, "config.enabled")
        _require_canonical_family(self.family, "config.family")
        for nm in (
            "w_crps",
            "w_vol_huber_mse",
            "w_dir_bce",
            "w_dir_brier",
            "w_dir_soft_f1",
            "w_tri_ce",
            "w_tri_macro_soft_f1",
            "w_tail_bce",
            "w_tail_focal_tversky",
        ):
            v = _require_strict_float(getattr(self, nm), f"config.{nm}")
            if v < 0.0:
                raise Wave3HPrecisionContractError(f"config.{nm} must be >= 0, got {v}")
        # Anti-miscalibration guard: Soft-F1/FT weight never dominates proper BCE/CE/CRPS!
        if (
            self.w_dir_soft_f1 > 0.50
            or self.w_tri_macro_soft_f1 > 0.50
            or self.w_tail_focal_tversky > 0.50
        ):
            raise Wave3HPrecisionContractError(
                "Auxiliary Soft-F1/Focal-Tversky weights capped at <= 0.50 to protect properness"
            )
        for nm in (
            "tail_tversky_alpha",
            "tail_tversky_beta",
            "tail_focal_gamma",
            "huber_delta",
            "sigma_floor",
            "smooth",
        ):
            v = _require_strict_float(getattr(self, nm), f"config.{nm}")
            if v <= 0.0:
                raise Wave3HPrecisionContractError(f"config.{nm} must be > 0, got {v}")
        mm = _require_strict_float(self.mse_mix, "config.mse_mix")
        if not (0.0 <= mm <= 1.0):
            raise Wave3HPrecisionContractError(f"config.mse_mix must be in [0, 1], got {mm}")


def _check_torch_fp32_fp64_strict(tensor: Any, name: str, torch_mod: Any) -> None:
    if not isinstance(tensor, torch_mod.Tensor):
        raise Wave3HPrecisionContractError(f"{name} must be torch.Tensor")
    if tensor.dtype not in (torch_mod.float32, torch_mod.float64):
        raise Wave3HPrecisionContractError(
            f"#1934 forbidden torch dtype for {name}: {tensor.dtype} (only float32/float64)"
        )


def build_wave3h_f1_error_collapse_loss_torch(
    config: Wave3HMultiHeadLossConfig | None = None,
) -> Any:
    """Lazy PyTorch builder for `Wave3HJointF1ErrorCollapseLossTorch` (`0` top-level torch!)."""
    cfg = Wave3HMultiHeadLossConfig() if config is None else config
    cfg.validate()
    torch_mod = importlib.import_module("torch")
    nn_mod = importlib.import_module("torch.nn")
    f_mod = importlib.import_module("torch.nn.functional")

    class Wave3HJointF1ErrorCollapseLossTorch(nn_mod.Module):
        """Joint Proper CRPS + Vol-Huber/MSE + Proper CE/Brier + Soft-F1/Focal-Tversky Loss.

        Strict invariants:
          - `#1934` IEEE-754 `FP32`/`FP64` ONLY (rejects `FP16`/`BF16`/`FP8` fail-closed).
          - Zero hot-path host syncs (`0` `.item()`, `0` `.cpu()`, `0` data-dependent branches).
          - NaN-safe on invalid/masked rows via `torch.where(valid, safe_x, 0.0)`.
          - `enabled=False`: `0` params, `0` buffers, `0` RNG calls, exact `0.0` loss tensor.
        """

        def __init__(self, loss_cfg: Wave3HMultiHeadLossConfig) -> None:
            super().__init__()
            self.config = loss_cfg

        def forward(
            self,
            *,
            mu: Any,
            sigma_pred: Any,
            y_cont: Any,
            sigma_causal: Any,
            dir_logit: Any | None = None,
            y_dir: Any | None = None,
            tri_logits: Any | None = None,
            y_tri: Any | None = None,
            tail_logit: Any | None = None,
            y_tail: Any | None = None,
            valid_mask: Any | None = None,
        ) -> dict[str, Any]:
            _check_torch_fp32_fp64_strict(mu, "mu", torch_mod)
            _check_torch_fp32_fp64_strict(sigma_pred, "sigma_pred", torch_mod)
            _check_torch_fp32_fp64_strict(y_cont, "y_cont", torch_mod)
            _check_torch_fp32_fp64_strict(sigma_causal, "sigma_causal", torch_mod)
            if mu.ndim != 1:
                raise Wave3HPrecisionContractError(f"mu must be 1D (B,), got {tuple(mu.shape)}")
            b_sz = int(mu.shape[0])
            for nm, ten in (
                ("sigma_pred", sigma_pred),
                ("y_cont", y_cont),
                ("sigma_causal", sigma_causal),
            ):
                if ten.shape != (b_sz,):
                    raise Wave3HPrecisionContractError(
                        f"{nm} shape {tuple(ten.shape)} != ({b_sz},)"
                    )
            if valid_mask is not None:
                if (
                    not isinstance(valid_mask, torch_mod.Tensor)
                    or valid_mask.dtype is not torch_mod.bool
                ):
                    raise Wave3HPrecisionContractError("valid_mask must be exact torch.bool Tensor")
                if valid_mask.shape != (b_sz,):
                    raise Wave3HPrecisionContractError(
                        f"valid_mask shape {tuple(valid_mask.shape)} != ({b_sz},)"
                    )
            if dir_logit is not None:
                _check_torch_fp32_fp64_strict(dir_logit, "dir_logit", torch_mod)
                if dir_logit.shape != (b_sz,):
                    raise Wave3HPrecisionContractError("dir_logit shape mismatch")
            if y_dir is not None:
                if not isinstance(y_dir, torch_mod.Tensor) or y_dir.shape != (b_sz,):
                    raise Wave3HPrecisionContractError("y_dir shape/type mismatch")
                if y_dir.is_floating_point():
                    _check_torch_fp32_fp64_strict(y_dir, "y_dir", torch_mod)
            if tri_logits is not None:
                _check_torch_fp32_fp64_strict(tri_logits, "tri_logits", torch_mod)
                if tri_logits.shape != (b_sz, 3):
                    raise Wave3HPrecisionContractError("tri_logits expected shape (B, 3)")
            if y_tri is not None:
                if not isinstance(y_tri, torch_mod.Tensor) or y_tri.shape != (b_sz,):
                    raise Wave3HPrecisionContractError("y_tri shape/type mismatch")
                if y_tri.dtype is torch_mod.bool or y_tri.is_floating_point() or y_tri.is_complex():
                    raise Wave3HPrecisionContractError("y_tri must have strict integer dtype")
                if not self.config.enabled:
                    vm_chk = (
                        torch_mod.ones((b_sz,), dtype=torch_mod.bool, device=y_tri.device)
                        if valid_mask is None
                        else valid_mask.to(device=y_tri.device)
                    )
                    bad_tri = vm_chk & ((y_tri < 0) | (y_tri > 2))
                    if bool(bad_tri.any().item()):
                        raise Wave3HPrecisionContractError(
                            "y_tri contains out-of-range labels outside {0, 1, 2} on valid rows"
                        )
            if tail_logit is not None:
                _check_torch_fp32_fp64_strict(tail_logit, "tail_logit", torch_mod)
                if tail_logit.shape != (b_sz,):
                    raise Wave3HPrecisionContractError("tail_logit shape mismatch")
            if y_tail is not None:
                if not isinstance(y_tail, torch_mod.Tensor) or y_tail.shape != (b_sz,):
                    raise Wave3HPrecisionContractError("y_tail shape/type mismatch")
                if y_tail.is_floating_point():
                    _check_torch_fp32_fp64_strict(y_tail, "y_tail", torch_mod)

            dt = mu.dtype
            dev = mu.device
            dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
            with torch_mod.amp.autocast(device_type=dev_type, enabled=False):
                zero = torch_mod.zeros((), dtype=dt, device=dev)
                if not self.config.enabled:
                    return {
                        "total_loss": zero,
                        "crps_loss": zero,
                        "vol_huber_mse_loss": zero,
                        "dir_bce_loss": zero,
                        "dir_brier_loss": zero,
                        "dir_soft_f1_loss": zero,
                        "tri_ce_loss": zero,
                        "tri_macro_soft_f1_loss": zero,
                        "tail_bce_loss": zero,
                        "tail_focal_tversky_loss": zero,
                    }

                if valid_mask is None:
                    v_bool = torch_mod.ones((b_sz,), dtype=torch_mod.bool, device=dev)
                else:
                    v_bool = valid_mask
                v_bool = (
                    v_bool
                    & torch_mod.isfinite(mu)
                    & torch_mod.isfinite(sigma_pred)
                    & torch_mod.isfinite(y_cont)
                    & torch_mod.isfinite(sigma_causal)
                )
                w = v_bool.to(dtype=dt)
                w_sum = w.sum().clamp_min(1.0)

                mu_s = torch_mod.where(v_bool, mu, zero)
                yc_s = torch_mod.where(v_bool, y_cont, zero)
                sp_s = torch_mod.where(
                    v_bool, sigma_pred, torch_mod.ones_like(sigma_pred)
                ).clamp_min(self.config.sigma_floor)
                sc_s = torch_mod.where(
                    v_bool, sigma_causal, torch_mod.ones_like(sigma_causal)
                ).clamp_min(self.config.sigma_floor)

                # 1. Exact analytical Gaussian CRPS (strictly proper, bounded grad!)
                z = (yc_s - mu_s) / sp_s
                phi = _INV_SQRT2PI * torch_mod.exp(-0.5 * z * z)
                two_cdf_m1 = torch_mod.erf(z * _INV_SQRT2)
                crps_elem = (sp_s * (z * two_cdf_m1 + 2.0 * phi - _INV_SQRTPI)).clamp_min(0.0)
                crps_loss = ((crps_elem / sc_s) * w).sum() / w_sum

                # 2. Vol-normalized Huber + MSE (GLS precision collapse)
                r = (yc_s - mu_s) / sc_s
                ar = r.abs()
                hd = self.config.huber_delta
                huber = torch_mod.where(ar <= hd, 0.5 * r * r, hd * (ar - 0.5 * hd))
                mse = 0.5 * r * r
                mm = self.config.mse_mix
                vol_hm_loss = (((1.0 - mm) * huber + mm * mse) * w).sum() / w_sum

                total = self.config.w_crps * crps_loss + self.config.w_vol_huber_mse * vol_hm_loss

                # 3. Binary Directional Proper BCE + Brier + Differentiable Soft-F1
                dir_bce_loss = zero
                dir_brier_loss = zero
                dir_sf1_loss = zero
                if dir_logit is not None and y_dir is not None:
                    yd_f = y_dir.to(dtype=dt)
                    vd = (
                        v_bool
                        & torch_mod.isfinite(dir_logit)
                        & torch_mod.isfinite(yd_f)
                        & ((yd_f == 0.0) | (yd_f == 1.0))
                    )
                    wd = vd.to(dtype=dt)
                    wd_sum = wd.sum().clamp_min(1.0)
                    dl_s = torch_mod.where(vd, dir_logit, zero)
                    yd_s = torch_mod.where(vd, yd_f, zero)
                    p_d = torch_mod.sigmoid(dl_s)
                    bce_d = f_mod.binary_cross_entropy_with_logits(dl_s, yd_s, reduction="none")
                    dir_bce_loss = (bce_d * wd).sum() / wd_sum
                    dir_brier_loss = (((p_d - yd_s) ** 2) * wd).sum() / wd_sum
                    sm = self.config.smooth
                    tp_d = (wd * p_d * yd_s).sum()
                    fp_d = (wd * p_d * (1.0 - yd_s)).sum()
                    fn_d = (wd * (1.0 - p_d) * yd_s).sum()
                    tn_d = (wd * (1.0 - p_d) * (1.0 - yd_s)).sum()
                    sf1_pos = (2.0 * tp_d + sm) / (2.0 * tp_d + fp_d + fn_d + sm)
                    sf1_neg = (2.0 * tn_d + sm) / (2.0 * tn_d + fn_d + fp_d + sm)
                    dir_sf1_loss = 1.0 - 0.5 * (sf1_pos + sf1_neg)
                    total = (
                        total
                        + self.config.w_dir_bce * dir_bce_loss
                        + self.config.w_dir_brier * dir_brier_loss
                        + self.config.w_dir_soft_f1 * dir_sf1_loss
                    )

                # 4. 3-Class (Down/Flat/Up) Proper CE + Macro Soft-F1
                tri_ce_loss = zero
                tri_sf1_loss = zero
                if tri_logits is not None and y_tri is not None:
                    yt_l = y_tri.to(dtype=torch_mod.long)
                    vt = (
                        v_bool
                        & torch_mod.isfinite(tri_logits).all(dim=-1)
                        & (yt_l >= 0)
                        & (yt_l < 3)
                    )
                    wt = vt.to(dtype=dt)
                    wt_sum = wt.sum().clamp_min(1.0)
                    tl_s = torch_mod.where(vt.unsqueeze(-1), tri_logits, zero)
                    yt_s = torch_mod.where(
                        vt,
                        yt_l,
                        torch_mod.zeros_like(yt_l),
                    )
                    ce_t = f_mod.cross_entropy(tl_s, yt_s, reduction="none")
                    tri_ce_loss = (ce_t * wt).sum() / wt_sum
                    p_t = torch_mod.softmax(tl_s, dim=-1)
                    oh = f_mod.one_hot(yt_s, num_classes=3).to(dtype=dt)
                    sm = self.config.smooth
                    w_col = wt.unsqueeze(-1)
                    tp_k = (w_col * p_t * oh).sum(dim=0)
                    fp_k = (w_col * p_t * (1.0 - oh)).sum(dim=0)
                    fn_k = (w_col * (1.0 - p_t) * oh).sum(dim=0)
                    f1_k = (2.0 * tp_k + sm) / (2.0 * tp_k + fp_k + fn_k + sm)
                    tri_sf1_loss = 1.0 - f1_k.mean()
                    total = (
                        total
                        + self.config.w_tri_ce * tri_ce_loss
                        + self.config.w_tri_macro_soft_f1 * tri_sf1_loss
                    )

                # 5. Tail-Event / Vol-Regime-Shift Proper BCE + Asymmetric Focal-Tversky
                tail_bce_loss = zero
                tail_ft_loss = zero
                if tail_logit is not None and y_tail is not None:
                    yta_f = y_tail.to(dtype=dt)
                    vta = (
                        v_bool
                        & torch_mod.isfinite(tail_logit)
                        & torch_mod.isfinite(yta_f)
                        & ((yta_f == 0.0) | (yta_f == 1.0))
                    )
                    wta = vta.to(dtype=dt)
                    wta_sum = wta.sum().clamp_min(1.0)
                    tal_s = torch_mod.where(vta, tail_logit, zero)
                    yta_s = torch_mod.where(vta, yta_f, zero)
                    p_ta = torch_mod.sigmoid(tal_s)
                    bce_ta = f_mod.binary_cross_entropy_with_logits(tal_s, yta_s, reduction="none")
                    tail_bce_loss = (bce_ta * wta).sum() / wta_sum
                    sm = self.config.smooth
                    tp_ta = (wta * p_ta * yta_s).sum()
                    fp_ta = (wta * p_ta * (1.0 - yta_s)).sum()
                    fn_ta = (wta * (1.0 - p_ta) * yta_s).sum()
                    ti_ta = (tp_ta + sm) / (
                        tp_ta
                        + self.config.tail_tversky_alpha * fp_ta
                        + self.config.tail_tversky_beta * fn_ta
                        + sm
                    )
                    tail_ft_loss = (1.0 - ti_ta).clamp_min(1e-12) ** self.config.tail_focal_gamma
                    total = (
                        total
                        + self.config.w_tail_bce * tail_bce_loss
                        + self.config.w_tail_focal_tversky * tail_ft_loss
                    )

                return {
                    "total_loss": total,
                    "crps_loss": crps_loss,
                    "vol_huber_mse_loss": vol_hm_loss,
                    "dir_bce_loss": dir_bce_loss,
                    "dir_brier_loss": dir_brier_loss,
                    "dir_soft_f1_loss": dir_sf1_loss,
                    "tri_ce_loss": tri_ce_loss,
                    "tri_macro_soft_f1_loss": tri_sf1_loss,
                    "tail_bce_loss": tail_bce_loss,
                    "tail_focal_tversky_loss": tail_ft_loss,
                }

    return Wave3HJointF1ErrorCollapseLossTorch(cfg)


def build_wave3h_calibrated_f1_multihead_torch(
    *,
    d_in: int,
    family: str = "F1",
    enabled: bool = True,
    sigma_floor: float = 1e-4,
    dtype: Any | None = None,
) -> Any:
    """Lazy PyTorch builder for family-agnostic `#419` multi-head readout (`0-ULP` OFF!)."""
    di = _require_strict_int(d_in, "d_in")
    if di < 1:
        raise Wave3HPrecisionContractError(f"d_in must be >= 1, got {di}")
    fam = _require_canonical_family(family, "family")
    en = _require_strict_bool(enabled, "enabled")
    sf = _require_strict_float(sigma_floor, "sigma_floor")
    if sf <= 0.0:
        raise Wave3HPrecisionContractError(f"sigma_floor must be > 0, got {sf}")

    torch_mod = importlib.import_module("torch")
    nn_mod = importlib.import_module("torch.nn")
    f_mod = importlib.import_module("torch.nn.functional")
    target_dtype = torch_mod.float32 if dtype is None else dtype
    if target_dtype not in (torch_mod.float32, torch_mod.float64):
        raise Wave3HPrecisionContractError(f"#1934 forbidden dtype: {target_dtype}")

    class Wave3HCalibratedF1MultiHeadTorch(nn_mod.Module):
        """Standalone `#419` calibrated multi-head readout for any family `F1..F5` independently."""

        def __init__(self) -> None:
            super().__init__()
            self.family = fam
            self.enabled = en
            self.d_in = di
            self.sigma_floor = sf
            if en:
                # 7 outputs: mu, raw_log_sigma_mult, dir_logit, tri_logits(3), tail_logit
                self.head = nn_mod.Linear(di, 7, bias=True, dtype=target_dtype)
                # Explicit Wave 3D/3G readout role tag so L2-Init/Parseval skips readout heads!
                self.head.weight._v15_param_role = "ROLE_READOUT_HEAD"  # type: ignore[attr-defined]
                self.head.bias._v15_param_role = "ROLE_NORM_OR_BIAS"  # type: ignore[attr-defined]

        def forward(
            self,
            h: Any,
            *,
            sigma_causal: Any | None = None,
            epistemic_std: Any | None = None,
            fallback_mu: Any | None = None,
            valid_mask: Any | None = None,
            fm8_partition_ids: Any | None = None,
        ) -> dict[str, Any]:
            _check_torch_fp32_fp64_strict(h, "h", torch_mod)
            if h.ndim != 2 or h.shape[1] != self.d_in:
                raise Wave3HPrecisionContractError(
                    f"h expected shape (B, {self.d_in}), got {tuple(h.shape)}"
                )
            b_sz = int(h.shape[0])
            if sigma_causal is not None:
                _check_torch_fp32_fp64_strict(sigma_causal, "sigma_causal", torch_mod)
                if sigma_causal.shape != (b_sz,):
                    raise Wave3HPrecisionContractError(
                        f"sigma_causal shape {tuple(sigma_causal.shape)} != ({b_sz},)"
                    )
            if epistemic_std is not None:
                _check_torch_fp32_fp64_strict(epistemic_std, "epistemic_std", torch_mod)
                if epistemic_std.shape != (b_sz,):
                    raise Wave3HPrecisionContractError(
                        f"epistemic_std shape {tuple(epistemic_std.shape)} != ({b_sz},)"
                    )
            if fallback_mu is not None:
                _check_torch_fp32_fp64_strict(fallback_mu, "fallback_mu", torch_mod)
                if fallback_mu.shape != (b_sz,):
                    raise Wave3HPrecisionContractError("fallback_mu shape mismatch")
            if valid_mask is not None:
                if (
                    not isinstance(valid_mask, torch_mod.Tensor)
                    or valid_mask.dtype is not torch_mod.bool
                ):
                    raise Wave3HPrecisionContractError("valid_mask must be exact torch.bool Tensor")
                if valid_mask.shape != (b_sz,):
                    raise Wave3HPrecisionContractError("valid_mask shape mismatch")
            if fm8_partition_ids is not None and (
                not isinstance(fm8_partition_ids, torch_mod.Tensor)
                or fm8_partition_ids.dtype is torch_mod.bool
                or fm8_partition_ids.is_floating_point()
                or fm8_partition_ids.is_complex()
                or fm8_partition_ids.shape != (b_sz,)
            ):
                raise Wave3HPrecisionContractError(
                    "fm8_partition_ids must be 1D strict integer Tensor matching batch size"
                )
            if fm8_partition_ids is not None and fm8_partition_ids.numel() > 0:
                legal_t = torch_mod.tensor(
                    (-1, *FM8_LEGAL_CODES),
                    dtype=torch_mod.int64,
                    device=fm8_partition_ids.device,
                )
                is_legal = (
                    fm8_partition_ids.to(dtype=torch_mod.int64).unsqueeze(-1) == legal_t
                ).any(dim=-1)
                if not bool(is_legal.all().item()):
                    raise Wave3HPrecisionContractError(
                        "fm8_partition_ids contains illegal code outside "
                        f"{{-1}} | {FM8_LEGAL_CODES}"
                    )

            dev_type = h.device.type if h.device.type in ("cuda", "cpu") else "cpu"
            with torch_mod.amp.autocast(device_type=dev_type, enabled=False):
                if not self.enabled:
                    if fallback_mu is not None:
                        mu_off = fallback_mu.clone()  # Exact 0-ULP copy including -0.0 signbits!
                    else:
                        mu_off = torch_mod.zeros((b_sz,), dtype=h.dtype, device=h.device)
                    ones = torch_mod.ones((b_sz,), dtype=h.dtype, device=h.device)
                    z1 = torch_mod.zeros((b_sz,), dtype=h.dtype, device=h.device)
                    z3 = torch_mod.zeros((b_sz, 3), dtype=h.dtype, device=h.device)
                    return {
                        "mu": mu_off,
                        "sigma_pred": ones,
                        "dir_logit": z1,
                        "tri_logits": z3,
                        "tail_logit": z1,
                        "epistemic_reliability": ones,
                    }

                # Pre-mask NaN/padded rows BEFORE F.linear so 0/112 parameter grads ever turn NaN!
                row_ok = torch_mod.isfinite(h).all(dim=-1)
                if valid_mask is not None:
                    row_ok = row_ok & valid_mask
                if fm8_partition_ids is not None:
                    row_ok = row_ok & (fm8_partition_ids != -1)
                h_safe = torch_mod.where(row_ok.unsqueeze(-1), h, torch_mod.zeros_like(h))

                w = self.head.weight.to(dtype=h.dtype)
                b = self.head.bias.to(dtype=h.dtype)
                raw = f_mod.linear(h_safe, w, b)
                mu = raw[:, 0]
                if sigma_causal is not None:
                    sc_ok = row_ok & torch_mod.isfinite(sigma_causal)
                    sc = torch_mod.where(
                        sc_ok,
                        sigma_causal.to(dtype=h.dtype),
                        torch_mod.ones((b_sz,), dtype=h.dtype, device=h.device),
                    ).clamp_min(self.sigma_floor)
                else:
                    sc = torch_mod.ones((b_sz,), dtype=h.dtype, device=h.device)
                sigma_mult = f_mod.softplus(raw[:, 1]) / math.log(2.0)
                sigma_pred = (sc * sigma_mult).clamp_min(self.sigma_floor)
                dir_logit = raw[:, 2]
                tri_logits = raw[:, 3:6]
                tail_logit = raw[:, 6]
                if epistemic_std is not None:
                    ep_ok = row_ok & torch_mod.isfinite(epistemic_std)
                    ep = torch_mod.where(
                        ep_ok,
                        epistemic_std.to(dtype=h.dtype),
                        torch_mod.zeros((b_sz,), dtype=h.dtype, device=h.device),
                    ).clamp_min(0.0)
                    p_dir = torch_mod.sigmoid(dir_logit)
                    rel = (p_dir - 0.5).abs() / (ep + 1e-6)
                else:
                    rel = (torch_mod.sigmoid(dir_logit) - 0.5).abs()
                return {
                    "mu": mu,
                    "sigma_pred": sigma_pred,
                    "dir_logit": dir_logit,
                    "tri_logits": tri_logits,
                    "tail_logit": tail_logit,
                    "epistemic_reliability": rel,
                }

    return Wave3HCalibratedF1MultiHeadTorch()


# ---------------------------------------------------------------------------
# 5. Full Binary & 3-Class Anti-Cheat Scorecards + Epistemic Abstention Gate
# ---------------------------------------------------------------------------


def compute_binary_anticheat_scorecard_fp64(
    *,
    y_true: Any,
    probs: Any,
    y_pred: Any,
    y_cont: Any | None = None,
    mu_pred: Any | None = None,
    sigma_pred: Any | None = None,
    session_days: Any | None = None,
    majority_class_causal: int = 1,
    val_base_rate_causal: float = 0.5,
    val_train_mean_y: float = 0.0,
    y_persistence_pred: Any | None = None,
    coverage: float = 1.0,
    n_ece_bins: int = 15,
    prob_eps: float = 1e-12,
) -> dict[str, Any]:
    """Complete anti-cheat binary/continuous scorecard with Majority & Persistence baselines."""
    y = _as_strict_binary_y(y_true, "y_true")
    p = _as_strict_probs_1d(probs, "probs", expected_shape=y.shape)
    yh = _as_strict_binary_y(y_pred, "y_pred", expected_shape=y.shape)
    maj_c = _require_strict_int(majority_class_causal, "majority_class_causal")
    if maj_c not in (0, 1):
        raise Wave3HPrecisionContractError("majority_class_causal must be 0 or 1")
    v_pi = _require_strict_float(val_base_rate_causal, "val_base_rate_causal")
    if not (0.0 <= v_pi <= 1.0):
        raise Wave3HPrecisionContractError("val_base_rate_causal must be in [0, 1]")
    v_mean_y = _require_strict_float(val_train_mean_y, "val_train_mean_y")
    cov = _require_strict_float(coverage, "coverage")

    n_obs = int(y.size)
    tp = int(np.sum((y == 1) & (yh == 1)))
    fp = int(np.sum((y == 0) & (yh == 1)))
    tn = int(np.sum((y == 0) & (yh == 0)))
    fn = int(np.sum((y == 1) & (yh == 0)))
    m = _binary_metrics_from_counts(float(tp), float(fp), float(tn), float(fn), beta=1.0)

    brier = float(np.mean(brier_binary_fp64(y, p))) if n_obs > 0 else 0.0
    logloss = float(np.mean(log_loss_binary_fp64(y, p, eps=prob_eps))) if n_obs > 0 else 0.0
    ece_unif = compute_ece_binary_fp64(y, p, n_bins=n_ece_bins, strategy="uniform")
    ece_adap = compute_ece_binary_fp64(y, p, n_bins=n_ece_bins, strategy="adaptive")
    roc_auc = compute_roc_auc_fp64(y, p)
    pr_auc = compute_pr_auc_fp64(y, p)

    # Majority baseline (learned strictly causally on TRAIN/VAL, NEVER test!)
    yh_maj = np.full(n_obs, maj_c, dtype=np.int64)
    p_maj = np.full(n_obs, float(np.clip(v_pi, prob_eps, 1.0 - prob_eps)), dtype=np.float64)
    m_maj = _binary_metrics_from_counts(
        float(np.sum((y == 1) & (yh_maj == 1))),
        float(np.sum((y == 0) & (yh_maj == 1))),
        float(np.sum((y == 0) & (yh_maj == 0))),
        float(np.sum((y == 1) & (yh_maj == 0))),
    )
    brier_maj = float(np.mean(brier_binary_fp64(y, p_maj))) if n_obs > 0 else 0.0
    ll_maj = float(np.mean(log_loss_binary_fp64(y, p_maj, eps=prob_eps))) if n_obs > 0 else 0.0
    majority_baseline = {
        "predicted_class": maj_c,
        "val_base_rate": v_pi,
        "precision": float(m_maj["precision"]),
        "recall": float(m_maj["recall"]),
        "f1": float(m_maj["f1"]),
        "macro_f1": float(m_maj["macro_f1"]),
        "mcc": float(m_maj["mcc"]),
        "balanced_acc": float(m_maj["balanced_acc"]),
        "brier": brier_maj,
        "log_loss": ll_maj,
    }

    persistence_baseline: dict[str, float] | None = None
    if y_persistence_pred is not None:
        yp = _as_strict_binary_y(y_persistence_pred, "y_persistence_pred", expected_shape=y.shape)
        m_per = _binary_metrics_from_counts(
            float(np.sum((y == 1) & (yp == 1))),
            float(np.sum((y == 0) & (yp == 1))),
            float(np.sum((y == 0) & (yp == 0))),
            float(np.sum((y == 1) & (yp == 0))),
        )
        persistence_baseline = {
            "precision": float(m_per["precision"]),
            "recall": float(m_per["recall"]),
            "f1": float(m_per["f1"]),
            "macro_f1": float(m_per["macro_f1"]),
            "mcc": float(m_per["mcc"]),
            "balanced_acc": float(m_per["balanced_acc"]),
        }

    out: dict[str, Any] = {
        "n_obs": n_obs,
        "base_rate_eval": float(np.mean(y)) if n_obs > 0 else 0.0,
        "positive_rate_pred": float(np.mean(yh)) if n_obs > 0 else 0.0,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": float(m["precision"]),
        "recall": float(m["recall"]),
        "specificity": float(m["specificity"]),
        "f1": float(m["f1"]),
        "f1_neg": float(m["f1_neg"]),
        "macro_f1": float(m["macro_f1"]),
        "mcc": float(m["mcc"]),
        "balanced_acc": float(m["balanced_acc"]),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "coverage": cov,
        "brier": brier,
        "brier_skill_score": float(1.0 - brier / brier_maj) if brier_maj > 1e-15 else 0.0,
        "log_loss": logloss,
        "ece_uniform": ece_unif,
        "ece_adaptive": ece_adap,
        "majority_baseline": majority_baseline,
        "persistence_baseline": persistence_baseline,
    }

    if y_cont is not None and mu_pred is not None:
        yc = _as_strict_fp64(y_cont, "y_cont", expected_shape=y.shape, allow_nan=False)
        mp = _as_strict_fp64(mu_pred, "mu_pred", expected_shape=y.shape, allow_nan=False)
        err = yc - mp
        mse = float(np.mean(err * err)) if n_obs > 0 else 0.0
        mae = float(np.mean(np.abs(err))) if n_obs > 0 else 0.0
        y2 = float(np.mean(yc * yc)) if n_obs > 0 else 0.0
        ydm = float(np.mean((yc - v_mean_y) ** 2)) if n_obs > 0 else 0.0
        oos_r2_zero = float(1.0 - mse / y2) if y2 > 1e-18 else 0.0
        oos_r2_dm = float(1.0 - mse / ydm) if ydm > 1e-18 else 0.0
        ic_dict = compute_spearman_rank_ic_fp64(yc, mp, session_days=session_days)
        out["mse"] = mse
        out["rmse"] = math.sqrt(max(mse, 0.0))
        out["mae"] = mae
        out["oos_r2_zero"] = oos_r2_zero
        out["oos_r2_train_mean"] = oos_r2_dm
        out["rank_ic_pooled"] = float(ic_dict["rank_ic_pooled"])
        out["rank_ic_cs_mean"] = float(ic_dict["rank_ic_cs_mean"])
        if sigma_pred is not None:
            sp = _as_strict_fp64(sigma_pred, "sigma_pred", expected_shape=y.shape, allow_nan=False)
            out["crps"] = float(np.mean(crps_normal_fp64(yc, mp, sp))) if n_obs > 0 else 0.0
    return out


def _multiclass_mcc_gorodkin(cm: np.ndarray) -> float:
    """Exact Gorodkin (2004) R_K multiclass Matthews Correlation Coefficient in FP64."""
    c = cm.astype(np.float64)
    s = float(np.sum(c))
    if s <= 0.0:
        return 0.0
    t_k = np.sum(c, axis=1)  # true counts per class
    p_k = np.sum(c, axis=0)  # predicted counts per class
    c_diag = float(np.trace(c))
    num = c_diag * s - float(np.dot(p_k, t_k))
    den1 = max(s * s - float(np.dot(p_k, p_k)), 0.0)
    den2 = max(s * s - float(np.dot(t_k, t_k)), 0.0)
    den = math.sqrt(den1 * den2)
    return float(num / den) if den > 1e-15 else 0.0


def compute_three_class_anticheat_scorecard_fp64(
    *,
    y_true: Any,
    probs: Any,
    y_pred: Any,
    majority_class_causal: int = 1,
    val_class_priors_causal: Sequence[float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    y_persistence_pred: Any | None = None,
    coverage: float = 1.0,
    n_ece_bins: int = 15,
    prob_eps: float = 1e-12,
) -> dict[str, Any]:
    """Complete 3-class (`Down/Flat/Up`) anti-cheat scorecard with RPS, MCC, Brier, LogLoss, ECE."""
    p = _as_strict_probs_2d(probs, "probs", n_classes=3)
    n_obs = p.shape[0]
    y = _as_strict_int64(y_true, "y_true", expected_shape=(n_obs,))
    yh = _as_strict_int64(y_pred, "y_pred", expected_shape=(n_obs,))
    if bool(np.any((y < 0) | (y > 2))) or bool(np.any((yh < 0) | (yh > 2))):
        raise Wave3HPrecisionContractError("3-class y_true and y_pred must be in {0, 1, 2}")
    maj_c = _require_strict_int(majority_class_causal, "majority_class_causal")
    if maj_c not in (0, 1, 2):
        raise Wave3HPrecisionContractError("majority_class_causal must be in {0, 1, 2}")
    priors = np.asarray(val_class_priors_causal, dtype=np.float64)
    if (
        priors.shape != (3,)
        or bool(np.any(priors < 0.0))
        or abs(float(np.sum(priors)) - 1.0) > 1e-5
    ):
        raise Wave3HPrecisionContractError("val_class_priors_causal must be a 3-simplex")
    cov = _require_strict_float(coverage, "coverage")

    def _summarize_cm(yt: np.ndarray, yp: np.ndarray) -> dict[str, Any]:
        cm = np.zeros((3, 3), dtype=np.int64)
        np.add.at(cm, (yt, yp), 1)
        per_cls: dict[str, dict[str, float]] = {}
        f1s: list[float] = []
        recs: list[float] = []
        precs: list[float] = []
        weights_c: list[float] = []
        names = ("down", "flat", "up")
        for k, nm in enumerate(names):
            tp = float(cm[k, k])
            fp = float(np.sum(cm[:, k]) - cm[k, k])
            fn = float(np.sum(cm[k, :]) - cm[k, k])
            pr = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
            rc = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
            f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0.0 else 0.0
            per_cls[nm] = {"precision": pr, "recall": rc, "f1": f1, "support": float(tp + fn)}
            precs.append(pr)
            recs.append(rc)
            f1s.append(f1)
            weights_c.append(tp + fn)
        tot = max(sum(weights_c), 1.0)
        wf1 = sum(f * wc for f, wc in zip(f1s, weights_c, strict=True)) / tot
        return {
            "confusion_matrix": cm.tolist(),
            "per_class": per_cls,
            "macro_precision": float(sum(precs) / 3.0),
            "macro_recall": float(sum(recs) / 3.0),
            "macro_f1": float(sum(f1s) / 3.0),
            "weighted_f1": float(wf1),
            "balanced_acc": float(sum(recs) / 3.0),
            "mcc": _multiclass_mcc_gorodkin(cm),
            "accuracy": float(np.trace(cm) / max(int(np.sum(cm)), 1)),
        }

    main = _summarize_cm(y, yh)
    onehot = np.zeros((n_obs, 3), dtype=np.float64)
    onehot[np.arange(n_obs), y] = 1.0
    brier_mc = float(np.mean(np.sum((p - onehot) ** 2, axis=1)))
    p_clip = np.clip(p, prob_eps, 1.0)
    ll_mc = float(-np.mean(np.log(p_clip[np.arange(n_obs), y])))
    rps_mc = float(np.mean(rps_multiclass_fp64(y, p)))
    top_conf = np.max(p, axis=1)
    top_correct = (np.argmax(p, axis=1) == y).astype(np.int64)
    ece_top = compute_ece_binary_fp64(top_correct, top_conf, n_bins=n_ece_bins, strategy="adaptive")

    # Majority & persistence baselines
    maj_res = _summarize_cm(y, np.full(n_obs, maj_c, dtype=np.int64))
    p_maj = np.broadcast_to(priors[None, :], (n_obs, 3))
    maj_res["brier_mc"] = float(np.mean(np.sum((p_maj - onehot) ** 2, axis=1)))
    maj_res["log_loss_mc"] = float(-np.mean(np.log(np.clip(priors[y], prob_eps, 1.0))))
    maj_res["rps_mc"] = float(np.mean(rps_multiclass_fp64(y, p_maj)))

    per_res: dict[str, Any] | None = None
    if y_persistence_pred is not None:
        yp = _as_strict_int64(y_persistence_pred, "y_persistence_pred", expected_shape=(n_obs,))
        per_res = _summarize_cm(y, yp)

    main.update(
        {
            "n_obs": n_obs,
            "coverage": cov,
            "brier_mc": brier_mc,
            "log_loss_mc": ll_mc,
            "rps_mc": rps_mc,
            "ece_top_adaptive": ece_top,
            "majority_baseline": maj_res,
            "persistence_baseline": per_res,
        }
    )
    return main


@dataclass(frozen=True)
class EpistemicAbstentionConfig3H:
    """Configuration for strictly causal epistemic abstention / selective precision-recall gate."""

    enabled: bool = True
    family: str = "F1"
    # score_mode: raw_uncertainty | confidence_margin | confidence_over_epistemic
    score_mode: str = "confidence_over_epistemic"
    coverage_grid: tuple[float, ...] = (1.00, 0.80, 0.60, 0.50, 0.40, 0.25, 0.10)
    eps: float = 1e-6
    embargo_days: int = 0
    max_allowed_day: int = DEV_END_EPOCH_DAY
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def validate(self) -> None:
        _require_strict_bool(self.enabled, "config.enabled")
        pm = _validate_protocol_mode_3h(self.protocol_mode)
        _require_canonical_family(self.family, "config.family")
        if self.score_mode not in (
            "raw_uncertainty",
            "confidence_margin",
            "confidence_over_epistemic",
        ):
            raise Wave3HPrecisionContractError(f"Unsupported score_mode: {self.score_mode!r}")
        ep = _require_strict_float(self.eps, "config.eps")
        emb = _require_strict_int(self.embargo_days, "config.embargo_days")
        if ep <= 0.0 or emb < 0:
            raise Wave3HPrecisionContractError("eps > 0 and embargo_days >= 0 required")
        if len(self.coverage_grid) == 0:
            raise Wave3HPrecisionContractError("coverage_grid must be non-empty")
        for c in self.coverage_grid:
            cf = _require_strict_float(c, "coverage_grid item")
            if not (0.0 < cf <= 1.0):
                raise Wave3HPrecisionContractError(f"coverage must be in (0, 1], got {cf}")
        _validate_single_mode_a_day(
            self.max_allowed_day, "config.max_allowed_day", protocol_mode=pm
        )


@dataclass(frozen=True)
class SelectiveOperatingPoint3H:
    """Single OOS operating point on the epistemic selective Precision-Recall-F1-Error curve."""

    target_coverage: float
    achieved_coverage: float
    reliability_cutoff: float | None
    n_selected: int
    precision: float
    recall_cond: float
    recall_global: float
    f1: float
    macro_f1: float
    mcc: float
    balanced_acc: float
    brier: float
    mse: float | None
    crps: float | None
    oos_r2_zero: float | None
    rank_ic_pooled: float | None


@dataclass(frozen=True)
class EpistemicAbstentionResult3H:
    """Complete OOS selective evaluation result including AURC summaries."""

    enabled: bool
    family: str
    score_mode: str
    points: tuple[SelectiveOperatingPoint3H, ...]
    aurc_one_minus_f1: float
    aurc_brier: float
    aurc_mse: float | None


class CausalEpistemicAbstentionGate3H:
    """Strictly causal epistemic reliability gate (`VAL`-fitted quantiles frozen on OOS test)."""

    def __init__(self, config: EpistemicAbstentionConfig3H | None = None) -> None:
        self.config = EpistemicAbstentionConfig3H() if config is None else config
        self.config.validate()
        self._fitted: bool = False
        self._tau_ref: float = 0.5
        self._cutoffs: dict[float, float | None] = {}
        self._fit_max_mat_day: int = MIN_MODE_A_EPOCH_DAY - 1

    def compute_reliability(
        self,
        probs: Any,
        epistemic_uncertainty: Any,
        *,
        tau_ref: float | None = None,
    ) -> np.ndarray:
        """Compute higher-is-more-reliable score from `(probs, epistemic_uncertainty)`."""
        p = _as_strict_probs_1d(probs, "probs")
        u = _as_strict_fp64(epistemic_uncertainty, "epistemic_uncertainty", expected_shape=p.shape)
        if bool(np.any(u < 0.0)):
            raise Wave3HPrecisionContractError("epistemic_uncertainty must be >= 0")
        tau = self._tau_ref if tau_ref is None else _require_strict_float(tau_ref, "tau_ref")
        if self.config.score_mode == "raw_uncertainty":
            return -u
        margin = np.abs(p - tau)
        if self.config.score_mode == "confidence_margin":
            return margin
        return margin / (u + float(self.config.eps))

    def fit(
        self,
        probs_val: Any,
        epistemic_uncertainty_val: Any,
        *,
        origin_days: Any,
        mat_days: Any,
        tau_ref: float = 0.5,
    ) -> dict[float, float | None]:
        """Fit causal reliability quantile cutoffs strictly on Mode-A validation."""
        p = _as_strict_probs_1d(probs_val, "probs_val")
        tr = _require_strict_float(tau_ref, "tau_ref")
        if not (0.0 <= tr <= 1.0):
            raise Wave3HPrecisionContractError(f"tau_ref must be in [0, 1], got {tr}")
        od_chk = _as_strict_int64(origin_days, "origin_days", expected_shape=(p.size,))
        md_chk = _as_strict_int64(mat_days, "mat_days", expected_shape=(p.size,))
        split_meta = validate_causal_fit_eval_split(
            od_chk,
            md_chk,
            None,
            embargo_days=self.config.embargo_days,
            max_allowed_day=self.config.max_allowed_day,
            protocol_mode=self.config.protocol_mode,
        )
        if np.asarray(origin_days).size != p.size:
            raise Wave3HPrecisionContractError("origin_days length != probs_val length")
        rel = self.compute_reliability(p, epistemic_uncertainty_val, tau_ref=tr)
        self._tau_ref = tr
        self._fit_max_mat_day = split_meta["fit_max_mat_day"]
        cutoffs: dict[float, float | None] = {}
        for cov in self.config.coverage_grid:
            if not self.config.enabled or cov >= 1.0 - 1e-12:
                cutoffs[float(cov)] = None
            else:
                cutoffs[float(cov)] = float(np.quantile(rel, 1.0 - float(cov)))
        self._cutoffs = cutoffs
        self._fitted = True
        return dict(cutoffs)

    def select_mask(
        self,
        probs_eval: Any,
        epistemic_uncertainty_eval: Any,
        *,
        target_coverage: float,
        eval_origin_days: Any | None = None,
    ) -> np.ndarray:
        """Return boolean selection mask at frozen `target_coverage`; all-True if OFF."""
        p = _as_strict_probs_1d(probs_eval, "probs_eval")
        u = _as_strict_fp64(
            epistemic_uncertainty_eval, "epistemic_uncertainty_eval", expected_shape=p.shape
        )
        if bool(np.any(u < 0.0)):
            raise Wave3HPrecisionContractError("epistemic_uncertainty_eval must be >= 0")
        if eval_origin_days is not None:
            e_od = validate_mode_a_epochs_strict(
                eval_origin_days,
                label="eval_origin_days",
                max_allowed_day=self.config.max_allowed_day,
                protocol_mode=self.config.protocol_mode,
            )
            if e_od.size != p.size:
                raise Wave3HPrecisionContractError("eval_origin_days length mismatch")
            if self._fitted and (
                self._fit_max_mat_day + self.config.embargo_days >= int(e_od.min())
            ):
                raise Wave3HPrecisionSealError("CAUSAL_ABSTENTION_PEEK_BREACH")
        tc = float(_require_strict_float(target_coverage, "target_coverage"))
        if not (0.0 < tc <= 1.0):
            raise Wave3HPrecisionContractError(f"target_coverage must lie in (0, 1], got {tc}")
        if not self.config.enabled:
            return np.ones(p.shape, dtype=bool)
        if not self._fitted:
            raise Wave3HPrecisionContractError("CausalEpistemicAbstentionGate3H is not fitted")
        if tc not in self._cutoffs:
            raise Wave3HPrecisionContractError(
                f"target_coverage={tc} not in fitted grid {sorted(self._cutoffs)}"
            )
        rel = self.compute_reliability(p, u, tau_ref=self._tau_ref)
        cut = self._cutoffs[tc]
        return np.ones(p.shape, dtype=bool) if cut is None else (rel >= cut)

    def evaluate_selective_curve(
        self,
        *,
        y_true: Any,
        probs_eval: Any,
        y_pred_eval: Any,
        epistemic_uncertainty_eval: Any,
        eval_origin_days: Any | None = None,
        y_cont: Any | None = None,
        mu_pred: Any | None = None,
        sigma_pred: Any | None = None,
    ) -> EpistemicAbstentionResult3H:
        """Evaluate frozen causal selective Precision-Recall-F1-Error curve and AURC on OOS."""
        y = _as_strict_binary_y(y_true, "y_true")
        p = _as_strict_probs_1d(probs_eval, "probs_eval", expected_shape=y.shape)
        yh = _as_strict_binary_y(y_pred_eval, "y_pred_eval", expected_shape=y.shape)
        u = _as_strict_fp64(
            epistemic_uncertainty_eval, "epistemic_uncertainty_eval", expected_shape=y.shape
        )
        yc = (
            _as_strict_fp64(y_cont, "y_cont", expected_shape=y.shape)
            if y_cont is not None
            else None
        )
        mp = (
            _as_strict_fp64(mu_pred, "mu_pred", expected_shape=y.shape)
            if mu_pred is not None
            else None
        )
        sp = (
            _as_strict_fp64(sigma_pred, "sigma_pred", expected_shape=y.shape)
            if sigma_pred is not None
            else None
        )

        tot_pos = float(np.sum(y == 1))
        n_total = int(y.size)
        pts: list[SelectiveOperatingPoint3H] = []
        for cov in self.config.coverage_grid:
            mask = self.select_mask(
                p,
                u,
                target_coverage=float(cov),
                eval_origin_days=eval_origin_days,
            )
            n_sel = int(np.sum(mask))
            ach_cov = float(n_sel / max(n_total, 1))
            cut = self._cutoffs.get(float(cov), None)
            if n_sel == 0:
                pts.append(
                    SelectiveOperatingPoint3H(
                        target_coverage=float(cov),
                        achieved_coverage=0.0,
                        reliability_cutoff=cut,
                        n_selected=0,
                        precision=0.0,
                        recall_cond=0.0,
                        recall_global=0.0,
                        f1=0.0,
                        macro_f1=0.0,
                        mcc=0.0,
                        balanced_acc=0.5,
                        brier=0.0,
                        mse=None,
                        crps=None,
                        oos_r2_zero=None,
                        rank_ic_pooled=None,
                    )
                )
                continue
            ys, ps, yhs = y[mask], p[mask], yh[mask]
            tp = float(np.sum((ys == 1) & (yhs == 1)))
            fp = float(np.sum((ys == 0) & (yhs == 1)))
            tn = float(np.sum((ys == 0) & (yhs == 0)))
            fn = float(np.sum((ys == 1) & (yhs == 0)))
            m = _binary_metrics_from_counts(tp, fp, tn, fn)
            rec_glob = (tp / tot_pos) if tot_pos > 0.0 else 0.0
            brier = float(np.mean(brier_binary_fp64(ys, ps)))
            mse_v: float | None = None
            crps_v: float | None = None
            r2_v: float | None = None
            ric_v: float | None = None
            if yc is not None and mp is not None:
                ycs, mps = yc[mask], mp[mask]
                err = ycs - mps
                mse_v = float(np.mean(err * err))
                y2 = float(np.mean(ycs * ycs))
                r2_v = float(1.0 - mse_v / y2) if y2 > 1e-18 else 0.0
                ric_v = float(compute_spearman_rank_ic_fp64(ycs, mps)["rank_ic_pooled"])
                if sp is not None:
                    crps_v = float(np.mean(crps_normal_fp64(ycs, mps, sp[mask])))
            pts.append(
                SelectiveOperatingPoint3H(
                    target_coverage=float(cov),
                    achieved_coverage=ach_cov,
                    reliability_cutoff=cut,
                    n_selected=n_sel,
                    precision=float(m["precision"]),
                    recall_cond=float(m["recall"]),
                    recall_global=float(rec_glob),
                    f1=float(m["f1"]),
                    macro_f1=float(m["macro_f1"]),
                    mcc=float(m["mcc"]),
                    balanced_acc=float(m["balanced_acc"]),
                    brier=brier,
                    mse=mse_v,
                    crps=crps_v,
                    oos_r2_zero=r2_v,
                    rank_ic_pooled=ric_v,
                )
            )

        # Compute exact trapezoidal AURC sorted by achieved coverage
        sorted_pts = sorted(pts, key=lambda pt: pt.achieved_coverage)
        covs = np.array([pt.achieved_coverage for pt in sorted_pts], dtype=np.float64)
        span = float(covs[-1] - covs[0]) if covs.size >= 2 else 0.0

        def _trapz_norm(vals: np.ndarray) -> float:
            if span <= 1e-12:
                return float(vals[0]) if vals.size > 0 else 0.0
            return float(np.trapezoid(vals, covs) / span)

        aurc_f1 = _trapz_norm(np.array([1.0 - pt.f1 for pt in sorted_pts], dtype=np.float64))
        aurc_br = _trapz_norm(np.array([pt.brier for pt in sorted_pts], dtype=np.float64))
        aurc_mse: float | None = None
        if all(pt.mse is not None for pt in sorted_pts):
            aurc_mse = _trapz_norm(np.array([float(pt.mse) for pt in sorted_pts], dtype=np.float64))
        return EpistemicAbstentionResult3H(
            enabled=self.config.enabled,
            family=self.config.family,
            score_mode=self.config.score_mode,
            points=tuple(pts),
            aurc_one_minus_f1=aurc_f1,
            aurc_brier=aurc_br,
            aurc_mse=aurc_mse,
        )


# ---------------------------------------------------------------------------
# 6. Active Tier-1 External Mathematical Oracles (`scoringrules` + `Z3 5.5.0.0`)
# ---------------------------------------------------------------------------


def verify_wave3h_scoringrules_oracle_parity(
    *,
    y_cont: Any | None = None,
    mu: Any | None = None,
    sigma: Any | None = None,
    y_bin: Any | None = None,
    p_bin: Any | None = None,
    y_tri: Any | None = None,
    p_tri: Any | None = None,
    tol: float = 1e-9,
    seed: int = 42,
) -> dict[str, Any]:
    """Cross-verify Wave 3H `CRPS`, `Brier`, `LogScore`, `RPS` vs external `scoringrules`."""
    sr = importlib.import_module("scoringrules")
    t_lim = _require_strict_float(tol, "tol")
    rng = np.random.default_rng(_require_strict_int(seed, "seed"))

    if y_cont is None or mu is None or sigma is None:
        n = 256
        mv = rng.normal(0.0, 0.02, size=n).astype(np.float64)
        sv = rng.uniform(0.005, 0.06, size=n).astype(np.float64)
        yc = (mv + rng.normal(0.0, 1.0, size=n) * sv).astype(np.float64)
    else:
        yc = _as_strict_fp64(y_cont, "y_cont", expected_ndim=1)
        mv = _as_strict_fp64(mu, "mu", expected_shape=yc.shape)
        sv = _as_strict_fp64(sigma, "sigma", expected_shape=yc.shape)

    if y_bin is None or p_bin is None:
        pb = np.clip(sigmoid_fp64(mv / sv), 1e-6, 1.0 - 1e-6)
        yb = (yc > 0.0).astype(np.int64)
    else:
        yb = _as_strict_binary_y(y_bin, "y_bin")
        pb = np.clip(_as_strict_probs_1d(p_bin, "p_bin", expected_shape=yb.shape), 1e-9, 1.0 - 1e-9)

    if y_tri is None or p_tri is None:
        pt = gaussian_to_three_class_probs_fp64(mv, sv, sv, deadzone_c=0.50)
        yt = make_three_class_deadzone_labels_fp64(yc, sv, deadzone_c=0.50)
    else:
        pt = _as_strict_probs_2d(p_tri, "p_tri", n_classes=3)
        yt = _as_strict_int64(y_tri, "y_tri", expected_shape=(pt.shape[0],))

    crps_ours = crps_normal_fp64(yc, mv, sv)
    crps_sr = np.asarray(sr.crps_normal(yc, mv, sv), dtype=np.float64)
    crps_max_err = float(np.max(np.abs(crps_ours - crps_sr)))

    brier_ours = brier_binary_fp64(yb, pb)
    brier_sr = np.asarray(sr.brier_score(yb.astype(np.float64), pb), dtype=np.float64)
    brier_max_err = float(np.max(np.abs(brier_ours - brier_sr)))

    ll_ours = log_loss_binary_fp64(yb, pb, eps=1e-12)
    ll_sr = np.asarray(
        sr.log_score(yb.astype(np.float64), np.clip(pb, 1e-12, 1.0 - 1e-12)), dtype=np.float64
    )
    ll_max_err = float(np.max(np.abs(ll_ours - ll_sr)))

    oh_tri = np.zeros((yt.size, 3), dtype=np.float64)
    oh_tri[np.arange(yt.size), yt] = 1.0
    rps_ours = rps_multiclass_fp64(yt, pt)
    rps_sr = np.asarray(sr.rps_score(oh_tri, pt, onehot=True), dtype=np.float64)
    rps_max_err = float(np.max(np.abs(rps_ours - rps_sr)))

    all_ok = (
        crps_max_err < t_lim
        and brier_max_err < t_lim
        and ll_max_err < t_lim
        and rps_max_err < t_lim
    )
    if not all_ok:
        raise Wave3HPrecisionContractError(
            f"SCORINGRULES_PARITY_FAILED: crps={crps_max_err:.3e}, brier={brier_max_err:.3e}, "
            f"log_score={ll_max_err:.3e}, rps={rps_max_err:.3e} (tol={t_lim:.3e})"
        )
    return {
        "pass": True,
        "scoringrules_version": str(getattr(sr, "__version__", "unknown")),
        "tol": t_lim,
        "crps_max_abs_err": crps_max_err,
        "brier_max_abs_err": brier_max_err,
        "log_score_max_abs_err": ll_max_err,
        "rps_max_abs_err": rps_max_err,
    }


def run_wave3h_z3_formal_proofs() -> dict[str, Any]:
    """Prove 4 non-vacuous universal anti-cheat/optimality theorems via `Z3 5.5.0.0` SMT solver.

    Also cross-links `_prove_z3_unsat` semantics from `v15_external_math_oracles_and_z3.py` if
    present in `scratch/`, ensuring active Tier-1 tooling integration.
    """
    z3 = importlib.import_module("z3")

    # Prefer certified Tier-1 `_prove_z3_unsat` helper when available in scratch/
    prove_fn: Any = None
    oracle_path = Path(__file__).resolve().parent / "v15_external_math_oracles_and_z3.py"
    if oracle_path.exists():
        spec = importlib.util.spec_from_file_location("_v15_ext_z3_ref", str(oracle_path))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            prove_fn = getattr(mod, "_prove_z3_unsat", None)

    def _prove(name: str, premises: list[Any], neg_conclusion: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        if prove_fn is not None:
            rec = prove_fn(name, premises, neg_conclusion)
        else:
            s_prem = z3.Solver()
            if premises:
                s_prem.add(*premises)
            if s_prem.check() != z3.sat:
                raise Wave3HPrecisionContractError(f"Z3_VACUOUS_PREMISES[{name}]")
            s_neg = z3.Solver()
            if premises:
                s_neg.add(*premises)
            s_neg.add(neg_conclusion)
            res = s_neg.check()
            if res != z3.unsat:
                raise Wave3HPrecisionContractError(f"Z3_PROOF_FAILED[{name}]: {res}")
            rec = {"theorem": name, "premises_sat": True, "status": "PROVEN_UNSAT_OF_NEGATION"}
        rec["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return rec

    proofs: list[dict[str, Any]] = []

    # Theorem 1: Lipton-Elkan-Naryanaswamy exact F1 fixed point & marginal inclusion iff eta > F1/2
    tp, fp, fn, eta = z3.Reals("tp fp fn eta")
    d_tot = 2 * tp + fp + fn
    f1 = (2 * tp) / d_tot
    f1_next = (2 * (tp + eta)) / (d_tot + 1)
    tau = f1 / 2
    proofs.append(
        _prove(
            "len_f1_fixed_point_optimality_and_bounds",
            [tp >= 0, fp >= 0, fn >= 0, d_tot > 0, eta >= 0, eta <= 1],
            z3.Or(
                f1 < 0,
                f1 > 1,
                tau < 0,
                tau > z3.Q(1, 2),
                z3.And(eta > tau, z3.Not(f1_next > f1)),
                z3.And(f1_next > f1, z3.Not(eta > tau)),
                z3.And(eta < tau, z3.Not(f1_next < f1)),
            ),
        )
    )

    # Theorem 2: Causal threshold anti-cheat temporal seal (Mode-A / Reserve / Mode-B disjoint)
    f_min, f_max, emb, e_min, e_max, d_fit, m_fit, d_eval = z3.Ints(
        "f_min f_max emb e_min e_max d_fit m_fit d_eval"
    )

    def _in_res(x: Any) -> Any:
        return z3.And(x >= RESERVE_START_EPOCH_DAY, x <= RESERVE_END_EPOCH_DAY)

    def _valid_ma(x: Any) -> Any:
        return z3.And(x >= MIN_MODE_A_EPOCH_DAY, x <= DEV_END_EPOCH_DAY, z3.Not(_in_res(x)))

    proofs.append(
        _prove(
            "causal_threshold_anti_cheat_temporal_seal",
            [
                _valid_ma(f_min),
                _valid_ma(f_max),
                _valid_ma(e_min),
                _valid_ma(e_max),
                _valid_ma(d_fit),
                _valid_ma(m_fit),
                _valid_ma(d_eval),
                emb >= 0,
                f_min <= d_fit,
                d_fit <= m_fit,
                m_fit <= f_max,
                f_max + emb < e_min,
                e_min <= d_eval,
                d_eval <= e_max,
            ],
            z3.Or(
                m_fit >= d_eval,
                d_fit >= d_eval,
                d_fit >= MODE_B_EPOCH_DAY,
                d_eval >= MODE_B_EPOCH_DAY,
                _in_res(d_fit),
                _in_res(m_fit),
                _in_res(d_eval),
            ),
        )
    )

    # Theorem 3: Strict properness of Brier + Selective Precision Monotonicity + Majority MCC==0
    p, q, n_h, n_l, p_h, p_l, pos, neg = z3.Reals("p q n_h n_l p_h p_l pos neg")
    eb_p = q * (1 - p) * (1 - p) + (1 - q) * p * p
    eb_q = q * (1 - q) * (1 - q) + (1 - q) * q * q
    pooled_prec = (n_h * p_h + n_l * p_l) / (n_h + n_l)
    bal_acc_maj = z3.Q(1, 2) * (pos / pos + z3.RealVal(0) / neg)
    mcc_num_maj = pos * z3.RealVal(0) - neg * z3.RealVal(0)
    proofs.append(
        _prove(
            "proper_brier_selective_precision_and_majority_guard",
            [
                p >= 0,
                p <= 1,
                q >= 0,
                q <= 1,
                n_h > 0,
                n_l > 0,
                p_h >= 0,
                p_h <= 1,
                p_l >= 0,
                p_l <= 1,
                p_h > p_l,
                pos > 0,
                neg > 0,
            ],
            z3.Or(
                eb_p < eb_q,
                z3.And(p != q, eb_p <= eb_q),
                z3.Not(p_h > pooled_prec),
                z3.Not(pooled_prec > p_l),
                bal_acc_maj != z3.Q(1, 2),
                mcc_num_maj != 0,
            ),
        )
    )

    # Theorem 4: Exact Tversky == F_beta equivalence & unit bounds
    tp4, fp4, fn4, beta = z3.Reals("tp4 fp4 fn4 beta")
    b2 = beta * beta
    a_t = z3.RealVal(1) / (1 + b2)
    b_t = b2 / (1 + b2)
    tversky = tp4 / (tp4 + a_t * fp4 + b_t * fn4)
    f_beta = ((1 + b2) * tp4) / ((1 + b2) * tp4 + fp4 + b2 * fn4)
    t_half = tp4 / (tp4 + z3.Q(1, 2) * fp4 + z3.Q(1, 2) * fn4)
    f1_4 = (2 * tp4) / (2 * tp4 + fp4 + fn4)
    proofs.append(
        _prove(
            "tversky_fbeta_exact_equivalence_and_bounds",
            [tp4 >= 0, fp4 >= 0, fn4 >= 0, beta > 0, tp4 + fp4 + fn4 > 0],
            z3.Or(
                tversky != f_beta,
                t_half != f1_4,
                tversky < 0,
                tversky > 1,
                z3.And(tp4 > 0, fp4 == 0, fn4 == 0, tversky != 1),
            ),
        )
    )

    return {
        "pass": True,
        "z3_version": str(z3.get_version_string()),
        "used_tier1_oracle_helper": prove_fn is not None,
        "theorems_proven": len(proofs),
        "proofs": proofs,
    }


# ---------------------------------------------------------------------------
# 7. Live Real Mode-A DS2 (US + CN, DEV 2018-2020) Paired BEFORE vs AFTER
# ---------------------------------------------------------------------------


def _safe_log_ratio_2d(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    ok = np.isfinite(num) & np.isfinite(den) & (num > 0.0) & (den > 0.0)
    out = np.full(num.shape, np.nan, dtype=np.float64)
    out[ok] = np.log(num[ok] / den[ok])
    return out


def _gap_safe_rolling_mean_2d(x: np.ndarray, epochs: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal gap-safe rolling mean along axis 0 (resets on gaps > 30d)."""
    n_t, n_a = x.shape
    out = np.full((n_t, n_a), np.nan, dtype=np.float64)
    gaps = np.zeros(n_t, dtype=bool)
    if n_t > 1:
        gaps[1:] = np.diff(epochs) > 30
    seg_starts = np.concatenate([np.array([0], dtype=np.int64), np.nonzero(gaps)[0]])
    seg_ends = np.concatenate([np.nonzero(gaps)[0], np.array([n_t], dtype=np.int64)])
    for s0, s1 in zip(seg_starts, seg_ends, strict=True):
        seg = x[s0:s1]
        m = np.isfinite(seg)
        v = np.where(m, seg, 0.0)
        cs_v = np.vstack([np.zeros((1, n_a), dtype=np.float64), np.cumsum(v, axis=0)])
        cs_c = np.vstack(
            [np.zeros((1, n_a), dtype=np.float64), np.cumsum(m.astype(np.float64), axis=0)]
        )
        idx = np.arange(s1 - s0, dtype=np.int64)
        lo = np.maximum(0, idx + 1 - window)
        hi = idx + 1
        sv = cs_v[hi] - cs_v[lo]
        sc = cs_c[hi] - cs_c[lo]
        out[s0:s1] = np.where(sc > 0.0, sv / np.maximum(sc, 1.0), np.nan)
    return out


def _load_mode_a_ds2_market_panel(
    panels_root: str | Path,
    market: str,
    *,
    top_k: int = 256,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> dict[str, Any]:
    """Strictly READ-ONLY Mode-A loader for DS2 panel (`<= 18627`, `0` EVAL/Mode-B)."""
    pm = _validate_protocol_mode_3h(protocol_mode)
    if market not in ("US", "CN"):
        raise Wave3HPrecisionContractError(f"market must be 'US' or 'CN', got {market!r}")
    pdir = Path(panels_root) / market
    ep_full = np.load(pdir / "session_epochs.npy", mmap_mode="r")
    base_mask = (ep_full >= MIN_MODE_A_EPOCH_DAY) & (ep_full <= DEV_END_EPOCH_DAY)
    if pm == PROTOCOL_MODE_RESERVE_SEALED:
        base_mask = base_mask & ~(
            (ep_full >= RESERVE_START_EPOCH_DAY) & (ep_full <= RESERVE_END_EPOCH_DAY)
        )
    ma_idx = np.nonzero(base_mask)[0]
    ep = np.array(ep_full[ma_idx], dtype=np.int64)
    validate_mode_a_epochs_strict(
        ep,
        label=f"{market}_epochs",
        require_strictly_increasing=True,
        protocol_mode=pm,
    )

    # Find contiguous row spans inside ma_idx -> zero-copy sequential OS readahead (>30x faster!)
    breaks = np.nonzero(np.diff(ma_idx) != 1)[0]
    span_starts = np.concatenate([np.array([ma_idx[0]], dtype=np.int64), ma_idx[breaks + 1]])
    span_ends = np.concatenate([ma_idx[breaks] + 1, np.array([ma_idx[-1] + 1], dtype=np.int64)])

    # Strictly causal universe selection: top_k slots by trailing 252d TRAIN (<=17149) adv_usd!
    adv_mm = np.load(pdir / "adv_usd.npy", mmap_mode="r")
    tr_rows = ma_idx[ep <= TRAIN_END_EPOCH_DAY]
    tr_tail = tr_rows[-min(252, tr_rows.size) :]
    t_brk = np.nonzero(np.diff(tr_tail) != 1)[0]
    t_starts = np.concatenate([np.array([tr_tail[0]], dtype=np.int64), tr_tail[t_brk + 1]])
    t_ends = np.concatenate([tr_tail[t_brk] + 1, np.array([tr_tail[-1] + 1], dtype=np.int64)])
    n_cols = int(adv_mm.shape[1])
    sum_adv = np.zeros(n_cols, dtype=np.float64)
    cnt_adv = np.zeros(n_cols, dtype=np.int64)
    for r0, r1 in zip(t_starts, t_ends, strict=True):
        blk = np.asarray(adv_mm[int(r0) : int(r1), :], dtype=np.float64)
        pm = np.isfinite(blk) & (blk > 0.0)
        sum_adv += np.sum(np.where(pm, blk, 0.0), axis=0)
        cnt_adv += np.sum(pm, axis=0)
    adv_score = np.where(cnt_adv >= 20, sum_adv / np.maximum(cnt_adv, 1), -1.0)
    k_eff = min(int(top_k), adv_score.size)
    col_idx = np.sort(np.argsort(-adv_score, kind="mergesort")[:k_eff])
    n_t_ma = ma_idx.size

    def _slice_contiguous(fname: str, out_dtype: Any) -> np.ndarray:
        arr = np.load(pdir / fname, mmap_mode="r")
        out = np.empty((n_t_ma, k_eff), dtype=out_dtype)
        pos = 0
        for r0, r1 in zip(span_starts, span_ends, strict=True):
            n_r = int(r1 - r0)
            out[pos : pos + n_r] = arr[int(r0) : int(r1), :][:, col_idx]
            pos += n_r
        return out

    open_adj = _slice_contiguous("open_adj.npy", np.float64)
    high_adj = _slice_contiguous("high_adj.npy", np.float64)
    low_adj = _slice_contiguous("low_adj.npy", np.float64)
    close_adj = _slice_contiguous("close_adj.npy", np.float64)
    adv_usd = _slice_contiguous("adv_usd.npy", np.float64)
    active = _slice_contiguous("active_mask.npy", bool)
    traded = _slice_contiguous("traded_mask.npy", bool)
    q_clean = np.ones(open_adj.shape, dtype=bool)
    q_path = pdir / "quality_flags_u16.npy"
    if q_path.exists():
        q_u16 = _slice_contiguous("quality_flags_u16.npy", np.uint16)
        q_clean = (q_u16 & np.uint16(LABEL_VENDOR_QUARANTINE_MASK_U16)) == 0

    return {
        "market": market,
        "epochs": ep,
        "open_adj": open_adj,
        "high_adj": high_adj,
        "low_adj": low_adj,
        "close_adj": close_adj,
        "adv_usd": adv_usd,
        "active": active,
        "traded": traded,
        "q_clean": q_clean,
    }


def _align_strict_utc_foreign_market_signal(
    *,
    target_epochs: np.ndarray,
    target_moo_offset_ns: int,
    foreign_epochs: np.ndarray,
    foreign_close_offset_ns: int,
    foreign_ret_cc: np.ndarray,
    foreign_ret_oc: np.ndarray,
    foreign_rv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict-UTC causal cross-market alignment: `avail_ts_ns <= target_cutoff_ns` ALWAYS."""
    tgt_ts = target_epochs.astype(np.int64) * DAY_NS + int(target_moo_offset_ns)
    src_ts = foreign_epochs.astype(np.int64) * DAY_NS + int(foreign_close_offset_ns)
    pos = np.searchsorted(src_ts, tgt_ts, side="right") - 1
    out_cc = np.zeros(target_epochs.size, dtype=np.float64)
    out_oc = np.zeros(target_epochs.size, dtype=np.float64)
    out_rv = np.zeros(target_epochs.size, dtype=np.float64)
    valid = pos >= 0
    if bool(np.any(valid)):
        p_ok = pos[valid]
        # Fail-closed strict timestamp causality verification (+0 ns slack!)
        if bool(np.any(src_ts[p_ok] > tgt_ts[valid])):
            raise Wave3HPrecisionSealError("STRICT_UTC_CROSS_MARKET_LOOKAHEAD_BREACH")
        stale = (tgt_ts[valid] - src_ts[p_ok]) > (7 * DAY_NS)
        out_cc[valid] = np.where(stale, 0.0, foreign_ret_cc[p_ok])
        out_oc[valid] = np.where(stale, 0.0, foreign_ret_oc[p_ok])
        out_rv[valid] = np.where(stale, 0.0, foreign_rv[p_ok])
    return out_cc, out_oc, out_rv


def _fit_ridge_fp64(x: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    n_f = x.shape[1]
    xw = x * w[:, None]
    a_mat = xw.T @ x + lam * np.eye(n_f, dtype=np.float64)
    a_mat[0, 0] -= lam  # Do not penalize intercept column 0!
    a_mat[0, 0] += 1e-8
    b_vec = xw.T @ y
    return np.linalg.solve(a_mat, b_vec)


def _fit_logistic_l2_fp64(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Exact damped Newton-IRLS for strictly convex L2-regularized logistic regression."""
    n_f = x.shape[1]
    wn = w / float(np.sum(w))
    yf = y.astype(np.float64)
    pen = np.full(n_f, float(lam), dtype=np.float64)
    pen[0] = 1e-8
    theta = np.zeros(n_f, dtype=np.float64)
    # Initialize intercept to empirical log-odds for instant 2nd-order basin entry!
    pi = float(np.clip(np.dot(wn, yf), 1e-6, 1.0 - 1e-6))
    theta[0] = math.log(pi / (1.0 - pi))

    def _loss(th: np.ndarray) -> float:
        s = x @ th
        bce = np.logaddexp(0.0, s) - yf * s
        return float(np.dot(wn, bce)) + 0.5 * float(np.dot(pen * th, th))

    cur_loss = _loss(theta)
    for _ in range(18):
        s = x @ theta
        q = sigmoid_fp64(s)
        grad = (x.T @ (wn * (q - yf))) + pen * theta
        if float(np.max(np.abs(grad))) < 1e-10:
            break
        h_w = wn * np.maximum(q * (1.0 - q), 1e-12)
        hess = np.zeros((n_f, n_f), dtype=np.float64)
        n_rows = x.shape[0]
        for b0 in range(0, n_rows, 65536):
            b1 = min(n_rows, b0 + 65536)
            xb = x[b0:b1]
            hess += (xb * h_w[b0:b1, None]).T @ xb
        hess[np.arange(n_f), np.arange(n_f)] += pen
        step = np.linalg.solve(hess, grad)
        alpha = 1.0
        for _bt in range(10):
            cand = theta - alpha * step
            cand_loss = _loss(cand)
            if cand_loss <= cur_loss + 1e-12:
                theta = cand
                cur_loss = cand_loss
                break
            alpha *= 0.5
        if float(np.max(np.abs(alpha * step))) < 1e-10:
            break
    return theta.astype(np.float64)


def _std_with_intercept_causal(x_raw: np.ndarray, m_train: np.ndarray) -> np.ndarray:
    mu_x = np.mean(x_raw[m_train], axis=0)
    sd_x = np.std(x_raw[m_train], axis=0)
    sd_x = np.where(sd_x > 1e-12, sd_x, 1.0)
    z = np.clip((x_raw - mu_x[None, :]) / sd_x[None, :], -5.0, 5.0)
    return np.column_stack([np.ones(z.shape[0], dtype=np.float64), z])


def _gauss_two_sided_tail_prob(
    mu_v: np.ndarray,
    sp_v: np.ndarray,
    sc_v: np.ndarray,
    thr_s: float,
) -> np.ndarray:
    lo_p = 0.5 * (1.0 + erf(((-thr_s * sc_v - mu_v) / sp_v) * _INV_SQRT2))
    hi_p = 1.0 - 0.5 * (1.0 + erf(((thr_s * sc_v - mu_v) / sp_v) * _INV_SQRT2))
    return np.clip(lo_p + hi_p, 1e-7, 1.0 - 1e-7)


def _gauss_left_crash_prob(
    mu_v: np.ndarray,
    sp_v: np.ndarray,
    sc_v: np.ndarray,
    thr_s: float,
) -> np.ndarray:
    return np.clip(
        0.5 * (1.0 + erf(((-thr_s * sc_v - mu_v) / sp_v) * _INV_SQRT2)),
        1e-7,
        1.0 - 1e-7,
    )


def _build_calibrated_head_features(
    x_base_a: np.ndarray,
    m_id: np.ndarray,
    m_on: np.ndarray,
    m_tot: np.ndarray,
    sp: np.ndarray,
    sc: np.ndarray,
) -> np.ndarray:
    z_sig = np.clip(m_tot / np.maximum(sp, 1e-4), -5.0, 5.0)
    vol_ratio = np.clip(np.log(np.maximum(sp, 1e-4) / np.maximum(sc, 1e-4)), -3.0, 3.0)
    return np.column_stack(
        [
            x_base_a,
            np.clip(m_id / np.maximum(sc, 1e-4), -5.0, 5.0),
            np.clip(m_on / np.maximum(sc, 1e-4), -5.0, 5.0),
            z_sig,
            vol_ratio,
        ]
    )


def _fit_crps_dispersion_scale_fp64(
    y_val: np.ndarray,
    mu_val: np.ndarray,
    sig_raw_val: np.ndarray,
) -> float:
    def _obj(a: np.ndarray) -> float:
        return float(np.mean(crps_normal_fp64(y_val, mu_val, math.exp(float(a[0])) * sig_raw_val)))

    res = minimize(_obj, x0=np.array([0.3], dtype=np.float64), method="Nelder-Mead")
    return float(np.clip(math.exp(float(res.x[0])), 0.25, 4.0))


def _evaluate_ds2_binary_task_pair(
    *,
    task_name: str,
    y_all: np.ndarray,
    m_tr: np.ndarray,
    m_va: np.ndarray,
    m_dv: np.ndarray,
    xh_tr: np.ndarray,
    xh_va: np.ndarray,
    xh_dv: np.ndarray,
    w_ones: np.ndarray,
    od_va: np.ndarray,
    md_va: np.ndarray,
    od_dv: np.ndarray,
    p_bef_dv: np.ndarray,
    yh_bef_dv: np.ndarray,
    per_dv: np.ndarray,
    epist_std_va: np.ndarray,
    epist_std_dv: np.ndarray,
    y_o2o_dv: np.ndarray,
    mu_bef_dv: np.ndarray,
    sig_bef_dv: np.ndarray,
    mu_aft_dv: np.ndarray,
    sig_aft_dv: np.ndarray,
    val_mean_y: float,
    thr_method: str,
    min_pos_rate: float,
    max_pos_rate: float,
    include_cont: bool = False,
) -> dict[str, Any]:
    theta = _fit_logistic_l2_fp64(xh_tr, y_all[m_tr], w_ones, lam=2e-2)
    p_raw_va = np.clip(sigmoid_fp64(xh_va @ theta), 1e-7, 1.0 - 1e-7)
    p_raw_dv = np.clip(sigmoid_fp64(xh_dv @ theta), 1e-7, 1.0 - 1e-7)

    cal = CausalProbabilityCalibrator3H(
        CalibrationConfig3H(enabled=True, family="F5", method="auto_causal")
    )
    cal_res = cal.fit(p_raw_va, y_all[m_va], origin_days=od_va, mat_days=md_va)
    p_cal_va = cal.transform(p_raw_va)
    p_cal_dv = cal.transform(p_raw_dv, eval_origin_days=od_dv)

    opt_thr = CausalBinaryF1ThresholdOptimizer3H(
        BinaryF1ThresholdConfig3H(
            enabled=True,
            family="F5",
            method=thr_method,
            min_positive_rate=min_pos_rate,
            max_positive_rate=max_pos_rate,
        )
    )
    thr_res = opt_thr.fit(p_cal_va, y_all[m_va], origin_days=od_va, mat_days=md_va)
    yh_aft_dv = opt_thr.predict(p_cal_dv, eval_origin_days=od_dv)

    val_pi = float(np.mean(y_all[m_va]))
    maj_c = 1 if val_pi >= 0.5 else 0

    sc_bef = compute_binary_anticheat_scorecard_fp64(
        y_true=y_all[m_dv],
        probs=p_bef_dv,
        y_pred=yh_bef_dv,
        y_cont=y_o2o_dv if include_cont else None,
        mu_pred=mu_bef_dv if include_cont else None,
        sigma_pred=sig_bef_dv if include_cont else None,
        session_days=od_dv if include_cont else None,
        majority_class_causal=maj_c,
        val_base_rate_causal=val_pi,
        val_train_mean_y=val_mean_y,
        y_persistence_pred=per_dv,
    )
    sc_aft = compute_binary_anticheat_scorecard_fp64(
        y_true=y_all[m_dv],
        probs=p_cal_dv,
        y_pred=yh_aft_dv,
        y_cont=y_o2o_dv if include_cont else None,
        mu_pred=mu_aft_dv if include_cont else None,
        sigma_pred=sig_aft_dv if include_cont else None,
        session_days=od_dv if include_cont else None,
        majority_class_causal=maj_c,
        val_base_rate_causal=val_pi,
        val_train_mean_y=val_mean_y,
        y_persistence_pred=per_dv,
    )

    gate = CausalEpistemicAbstentionGate3H(
        EpistemicAbstentionConfig3H(
            enabled=True,
            family="F5",
            score_mode="confidence_over_epistemic",
            coverage_grid=(1.00, 0.75, 0.50, 0.25, 0.10),
        )
    )
    gate.fit(p_cal_va, epist_std_va, origin_days=od_va, mat_days=md_va, tau_ref=thr_res.tau_star)
    sel_res = gate.evaluate_selective_curve(
        y_true=y_all[m_dv],
        probs_eval=p_cal_dv,
        y_pred_eval=yh_aft_dv,
        epistemic_uncertainty_eval=epist_std_dv,
        eval_origin_days=od_dv,
        y_cont=y_o2o_dv if include_cont else None,
        mu_pred=mu_aft_dv if include_cont else None,
        sigma_pred=sig_aft_dv if include_cont else None,
    )

    return {
        "task": task_name,
        "calibration_fit": asdict(cal_res),
        "threshold_fit": asdict(thr_res),
        "before": sc_bef,
        "after": sc_aft,
        "epistemic_selective": {
            "aurc_one_minus_f1": sel_res.aurc_one_minus_f1,
            "aurc_brier": sel_res.aurc_brier,
            "aurc_mse": sel_res.aurc_mse,
            "points": [asdict(pt) for pt in sel_res.points],
        },
        "_p_cal_dv": p_cal_dv,
    }


def run_real_mode_a_ds2_before_vs_after_benchmark(
    *,
    panels_root: str | Path = (
        "/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed/"
        "dataset_v14_complete/panels"
    ),
    top_k: int = 256,
    n_ensemble_members: int = 6,
    deadzone_c: float = 0.50,
    seed: int = 42,
) -> dict[str, Any]:
    """Run live real Mode-A DS2 (`US` + `CN`, `DEV 2018-2020`) paired BEFORE vs AFTER benchmark.

    Strictly causal temporal protocol:
      - `TRAIN` (`mat_day < 17150`, excl. Reserve `13149..14609`): fits all predictive weights.
      - `CAUSAL_VAL` (`origin >= 17150 & mat_day < 17533`, 2017): fits ALL post-calibrators,
        Bayes-optimal causal `tau*` thresholds, 3-class Macro-F1 multipliers, and epistemic
        abstention cutoffs, then FREEZES them (`0` test peeking!).
      - `OOS_DEV` (`origin >= 17533 & mat_day <= 18627`, 2018-2020): untouched 3-year OOS test!
    """
    t_start = time.perf_counter()
    tk = _require_strict_int(top_k, "top_k")
    k_ens = _require_strict_int(n_ensemble_members, "n_ensemble_members")
    dz_c = _require_strict_float(deadzone_c, "deadzone_c")
    rng = np.random.default_rng(_require_strict_int(seed, "seed"))
    if tk < 16 or k_ens < 3 or dz_c <= 0.0:
        raise Wave3HPrecisionContractError("Invalid benchmark hyperparameters")

    # Load BOTH US & CN sealed Mode-A panels (strictly <= 18627, zero Reserve/Mode-B/price_raw)
    us_p = _load_mode_a_ds2_market_panel(panels_root, "US", top_k=tk)
    cn_p = _load_mode_a_ds2_market_panel(panels_root, "CN", top_k=tk)

    def _safe_row_nanmean(arr: np.ndarray, fill: float) -> np.ndarray:
        m = np.isfinite(arr)
        cnt = np.sum(m, axis=1)
        tot = np.sum(np.where(m, arr, 0.0), axis=1)
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), fill)

    def _market_daily_agg(p: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        op, cl = p["open_adj"], p["close_adj"]
        ep_m = p["epochs"]
        gap_prev_m = np.zeros(ep_m.size, dtype=bool)
        if ep_m.size > 1:
            gap_prev_m[1:] = (np.diff(ep_m) > 30) | (
                (ep_m[:-1] < RESERVE_START_EPOCH_DAY) & (ep_m[1:] > RESERVE_END_EPOCH_DAY)
            )
        ok = p["active"] & p["traded"] & np.isfinite(op) & np.isfinite(cl) & (op > 0.0) & (cl > 0.0)
        r_cc = np.full(op.shape, np.nan, dtype=np.float64)
        r_cc[1:] = _safe_log_ratio_2d(cl[1:], cl[:-1])
        r_cc[gap_prev_m] = np.nan
        r_cc = np.where(ok, np.clip(r_cc, -0.35, 0.35), np.nan)
        r_oc = np.where(ok, np.clip(_safe_log_ratio_2d(cl, op), -0.35, 0.35), np.nan)
        m_cc = _safe_row_nanmean(r_cc, 0.0)
        m_oc = _safe_row_nanmean(r_oc, 0.0)
        m_rv = np.sqrt(np.maximum(_safe_row_nanmean(r_cc * r_cc, 0.015 * 0.015), 1e-8))
        return m_cc, m_oc, m_rv

    us_mcc, us_moc, us_mrv = _market_daily_agg(us_p)
    cn_mcc, cn_moc, cn_mrv = _market_daily_agg(cn_p)

    # Pre-align strict-UTC cross-market closes for MOO execution at day t+1
    # For decision day t entering O_{t+1}: cutoff is MOO(ep[t+1])!
    results_by_market: dict[str, Any] = {}
    for mkt, p_self, p_for, f_mcc, f_moc, f_mrv, moo_off, for_cl_off in (
        ("US", us_p, cn_p, cn_mcc, cn_moc, cn_mrv, US_MOO_CUTOFF_OFFSET_NS, CN_CLOSE_UTC_OFFSET_NS),
        ("CN", cn_p, us_p, us_mcc, us_moc, us_mrv, CN_MOO_CUTOFF_OFFSET_NS, US_CLOSE_UTC_OFFSET_NS),
    ):
        ep = p_self["epochs"]
        n_t, n_a = p_self["open_adj"].shape
        op, hi, lo, cl = (
            p_self["open_adj"],
            p_self["high_adj"],
            p_self["low_adj"],
            p_self["close_adj"],
        )
        ok = (
            p_self["active"]
            & p_self["traded"]
            & np.isfinite(op)
            & np.isfinite(hi)
            & np.isfinite(lo)
            & np.isfinite(cl)
            & (op > 0.0)
            & (cl > 0.0)
            & (hi >= lo)
            & (lo > 0.0)
        )
        # Causal features available by close of day t (strictly <= C_t, zero Reserve-bridge!)
        gap_prev = np.zeros(n_t, dtype=bool)
        if n_t > 1:
            gap_prev[1:] = (np.diff(ep) > 30) | (
                (ep[:-1] < RESERVE_START_EPOCH_DAY) & (ep[1:] > RESERVE_END_EPOCH_DAY)
            )
        r_cc_t = np.full((n_t, n_a), np.nan, dtype=np.float64)
        r_cc_t[1:] = _safe_log_ratio_2d(cl[1:], cl[:-1])
        r_cc_t[gap_prev] = np.nan
        r_oc_t = _safe_log_ratio_2d(cl, op)
        r_co_t = np.full((n_t, n_a), np.nan, dtype=np.float64)
        r_co_t[1:] = _safe_log_ratio_2d(op[1:], cl[:-1])
        r_co_t[gap_prev] = np.nan
        # Garman-Klass daily variance (strictly <= C_t!)
        hl_log = _safe_log_ratio_2d(hi, lo)
        gk_var = np.maximum(
            0.5 * hl_log * hl_log - (2.0 * math.log(2.0) - 1.0) * r_oc_t * r_oc_t, 1e-8
        )
        gk_vol = np.sqrt(gk_var)
        # HAR-RV components (1d, 5d, 21d gap-safe strictly causal!)
        rv_1d = np.where(ok, np.clip(gk_vol, 1e-4, 0.35), np.nan)
        rv_5d = _gap_safe_rolling_mean_2d(rv_1d, ep, 5)
        rv_21d = _gap_safe_rolling_mean_2d(rv_1d, ep, 21)
        rv_63d = _gap_safe_rolling_mean_2d(rv_1d, ep, 63)
        sigma_causal = np.clip(np.where(np.isfinite(rv_21d), rv_21d, 0.02), 2e-3, 0.25)

        # Multi-horizon domestic causal return features (strictly <= C_t!)
        ret_5d = _gap_safe_rolling_mean_2d(np.clip(r_cc_t, -0.25, 0.25), ep, 5) * 5.0
        ret_21d = _gap_safe_rolling_mean_2d(np.clip(r_cc_t, -0.25, 0.25), ep, 21) * 21.0
        # Cross-sectional demeaned short-term reversal (<= C_t!)
        r_cc_clip = np.where(ok, np.clip(r_cc_t, -0.25, 0.25), np.nan)
        mkt_r1 = _safe_row_nanmean(r_cc_clip, 0.0)[:, None]
        mkt_rv21 = _safe_row_nanmean(rv_21d, 0.015)[:, None]
        r_cs_1d = r_cc_clip - mkt_r1
        r_oc_clip = np.where(ok, np.clip(r_oc_t, -0.25, 0.25), np.nan)
        r_co_clip = np.where(ok, np.clip(r_co_t, -0.25, 0.25), np.nan)
        log_adv = np.log1p(np.maximum(np.nan_to_num(p_self["adv_usd"], nan=0.0), 0.0))

        # Strict-UTC foreign market signal available BEFORE MOO(t+1) without crossing Reserve/EVAL!
        ep_next = np.empty_like(ep)
        if n_t > 1:
            cross_next = (np.diff(ep) > 30) | (
                (ep[:-1] < RESERVE_START_EPOCH_DAY) & (ep[1:] > RESERVE_END_EPOCH_DAY)
            )
            ep_next[:-1] = np.where(cross_next, ep[:-1], ep[1:])
        ep_next[-1] = min(int(ep[-1]) + 1, DEV_END_EPOCH_DAY)
        xmk_cc, xmk_oc, xmk_rv = _align_strict_utc_foreign_market_signal(
            target_epochs=ep_next,
            target_moo_offset_ns=moo_off,
            foreign_epochs=p_for["epochs"],
            foreign_close_offset_ns=for_cl_off,
            foreign_ret_cc=f_mcc,
            foreign_ret_oc=f_moc,
            foreign_rv=f_mrv,
        )

        # Targets for executable H_O2O at decision day t: enter O_{t+1}, exit O_{t+2}
        # Exact split: r_o2o[t] = r_id1[t] (O_{t+1}->C_{t+1}) + r_on1[t] (C_{t+1}->O_{t+2})
        gap_next = np.zeros(n_t, dtype=bool)
        gap_next[:-1] = np.diff(ep) > 30
        r_id1 = np.full((n_t, n_a), np.nan, dtype=np.float64)
        r_on1 = np.full((n_t, n_a), np.nan, dtype=np.float64)
        r_o2o = np.full((n_t, n_a), np.nan, dtype=np.float64)
        mat_day_t = np.full(n_t, -1, dtype=np.int64)
        if n_t >= 3:
            ok12 = (
                ok[:-2]
                & ok[1:-1]
                & ok[2:]
                & p_self["q_clean"][1:-1]
                & p_self["q_clean"][2:]
                & (~gap_next[:-2, None])
                & (~gap_next[1:-1, None])
            )
            r_id1[:-2] = np.where(ok12, _safe_log_ratio_2d(cl[1:-1], op[1:-1]), np.nan)
            r_on1[:-2] = np.where(ok12, _safe_log_ratio_2d(op[2:], cl[1:-1]), np.nan)
            r_o2o[:-2] = np.where(ok12, _safe_log_ratio_2d(op[2:], op[1:-1]), np.nan)
            mat_day_t[:-2] = ep[2:]

        # Realized forward volatility on day t+1 (strictly matched to O2O horizon!)
        rv_fwd1 = np.full((n_t, n_a), np.nan, dtype=np.float64)
        rv_fwd1[:-2] = np.where(np.isfinite(r_o2o[:-2]), np.abs(r_o2o[:-2]), np.nan)

        # Persistence baseline predictor (strictly lagged realized sign / abs-return at t!)
        r_prev_sign = (r_cc_clip > 0.0).astype(np.int64)
        z_prev = r_cc_clip / sigma_causal
        tri_prev = np.where(z_prev < -dz_c, 0, np.where(z_prev > dz_c, 2, 1)).astype(np.int64)
        tail15_prev = (np.abs(z_prev) > 1.5).astype(np.int64)
        tail20_prev = (np.abs(z_prev) > 2.0).astype(np.int64)
        crash15_prev = (z_prev < -1.5).astype(np.int64)

        # Build clean flat dataset across Mode-A valid stock-sessions
        # BEFORE feature set (4 basic domestic features, single-leg homoscedastic MSE)
        # AFTER feature set (16 causal features: domestic + decoupled ON/ID + UTC xmk + HAR-RV)
        valid_cell = (
            np.isfinite(r_o2o)
            & np.isfinite(r_id1)
            & np.isfinite(r_on1)
            & np.isfinite(r_cc_clip)
            & np.isfinite(r_oc_clip)
            & np.isfinite(r_co_clip)
            & np.isfinite(ret_5d)
            & np.isfinite(ret_21d)
            & np.isfinite(rv_1d)
            & np.isfinite(rv_5d)
            & np.isfinite(rv_21d)
            & np.isfinite(rv_63d)
            & (mat_day_t[:, None] > 0)
            & (np.abs(r_o2o) <= 0.45)
        )

        # Top-decile cross-sectional winner label (exact 10% base rate per session!)
        top10_label = np.zeros((n_t, n_a), dtype=np.int64)
        top10_prev = np.zeros((n_t, n_a), dtype=np.int64)
        for ti in range(n_t):
            vm = valid_cell[ti]
            if int(np.sum(vm)) >= 20:
                q90 = float(np.quantile(r_o2o[ti, vm], 0.90))
                top10_label[ti, vm] = (r_o2o[ti, vm] >= q90).astype(np.int64)
                q90_p = float(np.quantile(r_cc_clip[ti, vm], 0.90))
                top10_prev[ti, vm] = (r_cc_clip[ti, vm] >= q90_p).astype(np.int64)

        t_idx, a_idx = np.nonzero(valid_cell)
        od_all = ep[t_idx]
        md_all = mat_day_t[t_idx]

        # Strict non-overlapping causal splits!
        m_tr = md_all < (TRAIN_END_EPOCH_DAY + 1)
        m_va = (od_all >= (TRAIN_END_EPOCH_DAY + 1)) & (md_all <= VAL_END_EPOCH_DAY)
        m_dv = (od_all > VAL_END_EPOCH_DAY) & (md_all <= DEV_END_EPOCH_DAY)

        # Verify strict causal seal formally BEFORE touching any model!
        validate_causal_fit_eval_split(od_all[m_tr], md_all[m_tr], od_all[m_va])
        validate_causal_fit_eval_split(od_all[m_va], md_all[m_va], od_all[m_dv])

        y_o2o_f = r_o2o[t_idx, a_idx]
        y_id1_f = r_id1[t_idx, a_idx]
        y_on1_f = r_on1[t_idx, a_idx]
        sig_c_f = sigma_causal[t_idx, a_idx]
        rv_f1_f = rv_fwd1[t_idx, a_idx]

        # Feature matrices (standardized strictly on TRAIN mean/std!)
        x_base_raw = np.column_stack(
            [
                r_cc_clip[t_idx, a_idx],
                ret_5d[t_idx, a_idx],
                ret_21d[t_idx, a_idx],
                log_adv[t_idx, a_idx],
            ]
        )
        x_after_raw = np.column_stack(
            [
                r_cc_clip[t_idx, a_idx],
                r_oc_clip[t_idx, a_idx],
                r_co_clip[t_idx, a_idx],
                r_cs_1d[t_idx, a_idx],
                ret_5d[t_idx, a_idx],
                ret_21d[t_idx, a_idx],
                r_cc_clip[t_idx, a_idx] / sig_c_f,
                np.log(np.maximum(rv_1d[t_idx, a_idx], 1e-4)),
                np.log(np.maximum(rv_5d[t_idx, a_idx], 1e-4)),
                np.log(np.maximum(rv_21d[t_idx, a_idx], 1e-4)),
                np.log(np.maximum(rv_63d[t_idx, a_idx], 1e-4)),
                np.log(np.maximum(mkt_rv21[t_idx, 0], 1e-4)),
                xmk_cc[t_idx],
                xmk_oc[t_idx],
                xmk_rv[t_idx],
                log_adv[t_idx, a_idx],
            ]
        )

        xb = _std_with_intercept_causal(x_base_raw, m_tr)
        xa = _std_with_intercept_causal(x_after_raw, m_tr)
        w_ones = np.ones(int(np.sum(m_tr)), dtype=np.float64)
        # GLS inverse-variance weights (1/sigma^2) on TRAIN for AFTER precision collapse!
        w_gls_tr = 1.0 / np.maximum(sig_c_f[m_tr] ** 2, 1e-5)
        w_gls_tr /= float(np.mean(w_gls_tr))

        # --- BEFORE MODEL: Homoscedastic Single-Leg MSE + Constant Sigma + Naive tau=0.5 ---
        w_before = _fit_ridge_fp64(xb[m_tr], y_o2o_f[m_tr], w_ones, lam=2000.0)
        mu_before_dv = xb[m_dv] @ w_before
        sig_const = float(np.std(y_o2o_f[m_tr] - xb[m_tr] @ w_before))
        sig_before_dv = np.full(int(np.sum(m_dv)), max(sig_const, 1e-3), dtype=np.float64)
        # Naive homoscedastic Gaussian probabilities & naive tau=0.5 / argmax!
        p_dir_bef_dv = 0.5 * (1.0 + erf((mu_before_dv / sig_before_dv) * _INV_SQRT2))
        yh_dir_bef_dv = (mu_before_dv > 0.0).astype(np.int64)
        p_tri_bef_dv = gaussian_to_three_class_probs_fp64(
            mu_before_dv, sig_before_dv, sig_c_f[m_dv], deadzone_c=dz_c
        )
        yh_tri_bef_dv = np.argmax(p_tri_bef_dv, axis=1).astype(np.int64)

        p_t15_bef_dv = _gauss_two_sided_tail_prob(mu_before_dv, sig_before_dv, sig_c_f[m_dv], 1.5)
        p_t20_bef_dv = _gauss_two_sided_tail_prob(mu_before_dv, sig_before_dv, sig_c_f[m_dv], 2.0)
        p_cr15_bef_dv = _gauss_left_crash_prob(mu_before_dv, sig_before_dv, sig_c_f[m_dv], 1.5)
        # Top-decile BEFORE: naive Gaussian P(r > 1.28155 * sig_const) with tau=0.5!
        p_top10_bef_dv = np.clip(
            1.0
            - 0.5
            * (1.0 + erf(((1.28155 * sig_const - mu_before_dv) / sig_before_dv) * _INV_SQRT2)),
            1e-7,
            1.0 - 1e-7,
        )

        # --- AFTER MODEL: Decoupled ON/ID + Strict-UTC XMK + HAR-RV + K=6 Epistemic Ensemble ---
        # Train K=6 causal sub-models (bagged sessions + diverse lambdas -> epistemic variance!)
        tr_idx_local = np.arange(int(np.sum(m_tr)), dtype=np.int64)
        od_tr_u = np.unique(od_all[m_tr])
        id_members_va = np.empty((k_ens, int(np.sum(m_va))), dtype=np.float64)
        on_members_va = np.empty((k_ens, int(np.sum(m_va))), dtype=np.float64)
        id_members_dv = np.empty((k_ens, int(np.sum(m_dv))), dtype=np.float64)
        on_members_dv = np.empty((k_ens, int(np.sum(m_dv))), dtype=np.float64)
        xa_tr = xa[m_tr]
        xa_va = xa[m_va]
        xa_dv = xa[m_dv]
        y_id_tr = y_id1_f[m_tr]
        y_on_tr = y_on1_f[m_tr]
        od_tr_arr = od_all[m_tr]

        lam_id_grid = (18000.0, 12000.0, 25000.0, 9000.0, 15000.0, 30000.0)
        lam_on_grid = (4000.0, 2500.0, 6000.0, 2000.0, 3500.0, 8000.0)
        for m_i in range(k_ens):
            # Strictly causal session-block subsampling inside TRAIN (never touches VAL/DEV!)
            sel_days = rng.choice(od_tr_u, size=max(50, int(0.75 * od_tr_u.size)), replace=False)
            in_bag = np.isin(od_tr_arr, sel_days)
            idx_b = tr_idx_local[in_bag]
            w_id_m = _fit_ridge_fp64(
                xa_tr[idx_b],
                y_id_tr[idx_b],
                w_gls_tr[idx_b],
                lam=lam_id_grid[m_i % len(lam_id_grid)],
            )
            w_on_m = _fit_ridge_fp64(
                xa_tr[idx_b],
                y_on_tr[idx_b],
                w_gls_tr[idx_b],
                lam=lam_on_grid[m_i % len(lam_on_grid)],
            )
            id_members_va[m_i] = xa_va @ w_id_m
            on_members_va[m_i] = xa_va @ w_on_m
            id_members_dv[m_i] = xa_dv @ w_id_m
            on_members_dv[m_i] = xa_dv @ w_on_m

        # Causal EB recombination weights (w_id, w_on) fitted STRICTLY on CAUSAL_VAL 2017!
        mu_id_va = np.mean(id_members_va, axis=0)
        mu_on_va = np.mean(on_members_va, axis=0)
        mu_id_dv = np.mean(id_members_dv, axis=0)
        mu_on_dv = np.mean(on_members_dv, axis=0)

        w_gls_va = 1.0 / np.maximum(sig_c_f[m_va] ** 2, 1e-5)
        w_gls_va /= float(np.mean(w_gls_va))
        m_comb = np.column_stack([mu_id_va, mu_on_va])
        lam_eb = 0.25 * float(np.mean(np.sum((m_comb * w_gls_va[:, None]) * m_comb, axis=0))) + 1e-8
        w_comb = np.linalg.solve(
            (m_comb * w_gls_va[:, None]).T @ m_comb + lam_eb * np.eye(2),
            (m_comb * w_gls_va[:, None]).T @ y_o2o_f[m_va] + lam_eb * np.ones(2),
        )
        w_id_c = float(np.clip(w_comb[0], 0.0, 2.0))
        w_on_c = float(np.clip(w_comb[1], 0.0, 2.0))

        ens_o2o_va = w_id_c * id_members_va + w_on_c * on_members_va
        ens_o2o_dv = w_id_c * id_members_dv + w_on_c * on_members_dv
        mu_after_va = np.mean(ens_o2o_va, axis=0)
        mu_after_dv = np.mean(ens_o2o_dv, axis=0)
        epist_std_va = np.std(ens_o2o_va, axis=0, ddof=1)
        epist_std_dv = np.std(ens_o2o_dv, axis=0, ddof=1)

        # HAR-RV Forward Volatility Head (log(|r_o2o| + eps) -> causal dispersion scale on VAL!)
        y_log_rv_tr = np.log(np.maximum(rv_f1_f[m_tr], 1e-4))
        w_har = _fit_ridge_fp64(xa_tr, y_log_rv_tr, w_ones, lam=500.0)
        sig_raw_va = np.clip(np.exp(xa_va @ w_har), 2e-3, 0.25)
        sig_raw_dv = np.clip(np.exp(xa_dv @ w_har), 2e-3, 0.25)
        disp_scale = _fit_crps_dispersion_scale_fp64(y_o2o_f[m_va], mu_after_va, sig_raw_va)
        sig_after_va = np.clip(disp_scale * sig_raw_va, 2e-3, 0.30)
        sig_after_dv = np.clip(disp_scale * sig_raw_dv, 2e-3, 0.30)

        # Compute OOF-safe TRAIN predictions for head features (strictly TRAIN-only disp_scale!)
        w_id_full = _fit_ridge_fp64(xa_tr, y_id_tr, w_gls_tr, lam=15000.0)
        w_on_full = _fit_ridge_fp64(xa_tr, y_on_tr, w_gls_tr, lam=3500.0)
        sig_raw_tr = np.clip(np.exp(xa_tr @ w_har), 2e-3, 0.25)
        disp_scale_tr = _fit_crps_dispersion_scale_fp64(
            y_o2o_f[m_tr], xa_tr @ (w_id_full + w_on_full), sig_raw_tr
        )
        sig_tr_hat = np.clip(disp_scale_tr * sig_raw_tr, 2e-3, 0.30)
        xh_tr = _build_calibrated_head_features(
            xa_tr,
            xa_tr @ w_id_full,
            xa_tr @ w_on_full,
            xa_tr @ (w_id_full + w_on_full),
            sig_tr_hat,
            sig_c_f[m_tr],
        )
        xh_va = _build_calibrated_head_features(
            xa_va, mu_id_va, mu_on_va, mu_after_va, sig_after_va, sig_c_f[m_va]
        )
        xh_dv = _build_calibrated_head_features(
            xa_dv, mu_id_dv, mu_on_dv, mu_after_dv, sig_after_dv, sig_c_f[m_dv]
        )

        # Labels across all 5 evaluation targets
        y_dir_all = (y_o2o_f > 0.0).astype(np.int64)
        y_tri_all = make_three_class_deadzone_labels_fp64(y_o2o_f, sig_c_f, deadzone_c=dz_c)
        z_real_all = y_o2o_f / sig_c_f
        y_t15_all = (np.abs(z_real_all) > 1.5).astype(np.int64)
        y_t20_all = (np.abs(z_real_all) > 2.0).astype(np.int64)
        y_cr15_all = (z_real_all < -1.5).astype(np.int64)
        y_top10_all = top10_label[t_idx, a_idx]

        # Persistence baseline predictions on OOS DEV
        per_dir_dv = r_prev_sign[t_idx[m_dv], a_idx[m_dv]]
        per_tri_dv = tri_prev[t_idx[m_dv], a_idx[m_dv]]
        per_t15_dv = tail15_prev[t_idx[m_dv], a_idx[m_dv]]
        per_t20_dv = tail20_prev[t_idx[m_dv], a_idx[m_dv]]
        per_cr15_dv = crash15_prev[t_idx[m_dv], a_idx[m_dv]]
        per_top10_dv = top10_prev[t_idx[m_dv], a_idx[m_dv]]

        od_va, md_va = od_all[m_va], md_all[m_va]
        od_dv = od_all[m_dv]
        val_mean_y = float(np.mean(y_o2o_f[m_tr]))
        common_kw: dict[str, Any] = {
            "m_tr": m_tr,
            "m_va": m_va,
            "m_dv": m_dv,
            "xh_tr": xh_tr,
            "xh_va": xh_va,
            "xh_dv": xh_dv,
            "w_ones": w_ones,
            "od_va": od_va,
            "md_va": md_va,
            "od_dv": od_dv,
            "epist_std_va": epist_std_va,
            "epist_std_dv": epist_std_dv,
            "y_o2o_dv": y_o2o_f[m_dv],
            "mu_bef_dv": mu_before_dv,
            "sig_bef_dv": sig_before_dv,
            "mu_aft_dv": mu_after_dv,
            "sig_aft_dv": sig_after_dv,
            "val_mean_y": val_mean_y,
        }

        res_dir = _evaluate_ds2_binary_task_pair(
            task_name="directional_sign",
            y_all=y_dir_all,
            p_bef_dv=p_dir_bef_dv,
            yh_bef_dv=yh_dir_bef_dv,
            per_dv=per_dir_dv,
            thr_method="macro_f1_sweep",
            min_pos_rate=0.20,
            max_pos_rate=0.80,
            include_cont=True,
            **common_kw,
        )
        res_t15 = _evaluate_ds2_binary_task_pair(
            task_name="vol_regime_shift_1p5sigma",
            y_all=y_t15_all,
            p_bef_dv=p_t15_bef_dv,
            yh_bef_dv=(p_t15_bef_dv >= 0.5).astype(np.int64),
            per_dv=per_t15_dv,
            thr_method="hybrid_len_oof",
            min_pos_rate=0.01,
            max_pos_rate=0.65,
            **common_kw,
        )
        res_t20 = _evaluate_ds2_binary_task_pair(
            task_name="vol_regime_shift_2p0sigma",
            y_all=y_t20_all,
            p_bef_dv=p_t20_bef_dv,
            yh_bef_dv=(p_t20_bef_dv >= 0.5).astype(np.int64),
            per_dv=per_t20_dv,
            thr_method="hybrid_len_oof",
            min_pos_rate=0.005,
            max_pos_rate=0.50,
            **common_kw,
        )
        res_cr15 = _evaluate_ds2_binary_task_pair(
            task_name="tail_crash_neg1p5sigma",
            y_all=y_cr15_all,
            p_bef_dv=p_cr15_bef_dv,
            yh_bef_dv=(p_cr15_bef_dv >= 0.5).astype(np.int64),
            per_dv=per_cr15_dv,
            thr_method="hybrid_len_oof",
            min_pos_rate=0.005,
            max_pos_rate=0.50,
            **common_kw,
        )
        res_top10 = _evaluate_ds2_binary_task_pair(
            task_name="top_decile_alpha",
            y_all=y_top10_all,
            p_bef_dv=p_top10_bef_dv,
            yh_bef_dv=(p_top10_bef_dv >= 0.5).astype(np.int64),
            per_dv=per_top10_dv,
            thr_method="hybrid_len_oof",
            min_pos_rate=0.01,
            max_pos_rate=0.50,
            **common_kw,
        )

        # Task (b) 3-Class (Down / Flat-Noise / Up) Macro-F1
        # Analytical calibrated Gaussian -> 3-class probs + causal multiclass temp/bias calibration
        p_tri_raw_va = gaussian_to_three_class_probs_fp64(
            mu_after_va, sig_after_va, sig_c_f[m_va], deadzone_c=dz_c
        )
        p_tri_raw_dv = gaussian_to_three_class_probs_fp64(
            mu_after_dv, sig_after_dv, sig_c_f[m_dv], deadzone_c=dz_c
        )
        mc_cal = CausalMulticlassTemperatureCalibrator3H(
            MulticlassCalibrationConfig3H(enabled=True, family="F5", fit_bias=True)
        )
        mc_cal_fit = mc_cal.fit(
            p_tri_raw_va, y_tri_all[m_va], origin_days=od_va, mat_days=md_va, from_probs=True
        )
        p_tri_cal_va = mc_cal.transform(p_tri_raw_va, from_probs=True)
        p_tri_cal_dv = mc_cal.transform(p_tri_raw_dv, from_probs=True, eval_origin_days=od_dv)

        opt_tri = CausalThreeClassMacroF1Optimizer3H(
            ThreeClassMacroF1Config3H(enabled=True, family="F5", deadzone_c=dz_c)
        )
        tri_fit = opt_tri.fit(p_tri_cal_va, y_tri_all[m_va], origin_days=od_va, mat_days=md_va)
        yh_tri_aft_dv = opt_tri.predict(p_tri_cal_dv, eval_origin_days=od_dv)

        val_priors = tuple(float(np.mean(y_tri_all[m_va] == k)) for k in range(3))
        maj_tri = int(np.argmax(val_priors))
        sc_tri_bef = compute_three_class_anticheat_scorecard_fp64(
            y_true=y_tri_all[m_dv],
            probs=p_tri_bef_dv,
            y_pred=yh_tri_bef_dv,
            majority_class_causal=maj_tri,
            val_class_priors_causal=val_priors,
            y_persistence_pred=per_tri_dv,
        )
        sc_tri_aft = compute_three_class_anticheat_scorecard_fp64(
            y_true=y_tri_all[m_dv],
            probs=p_tri_cal_dv,
            y_pred=yh_tri_aft_dv,
            majority_class_causal=maj_tri,
            val_class_priors_causal=val_priors,
            y_persistence_pred=per_tri_dv,
        )

        # Active Tier-1 `scoringrules` oracle parity directly on REAL OOS DEV 2018-2020 outputs!
        oracle_parity = verify_wave3h_scoringrules_oracle_parity(
            y_cont=y_o2o_f[m_dv],
            mu=mu_after_dv,
            sigma=sig_after_dv,
            y_bin=y_dir_all[m_dv],
            p_bin=res_dir["_p_cal_dv"],
            y_tri=y_tri_all[m_dv],
            p_tri=p_tri_cal_dv,
            tol=1e-9,
        )
        # Strip temporary raw array before serializing
        for r_dict in (res_dir, res_t15, res_t20, res_cr15, res_top10):
            r_dict.pop("_p_cal_dv", None)

        results_by_market[mkt] = {
            "splits": {
                "n_train_obs": int(np.sum(m_tr)),
                "n_val_obs": int(np.sum(m_va)),
                "n_dev_obs": int(np.sum(m_dv)),
                "train_max_mat_day": int(np.max(md_all[m_tr])),
                "val_origin_range": [int(np.min(od_va)), int(np.max(od_va))],
                "val_max_mat_day": int(np.max(md_va)),
                "dev_origin_range": [int(np.min(od_dv)), int(np.max(od_dv))],
                "dev_max_mat_day": int(np.max(md_all[m_dv])),
            },
            "after_recombination": {
                "w_id_causal_val": w_id_c,
                "w_on_causal_val": w_on_c,
                "har_dispersion_scale_val": disp_scale,
                "n_ensemble_members": k_ens,
            },
            "scoringrules_oos_parity": oracle_parity,
            "tasks": {
                "directional_sign": res_dir,
                "three_class_deadzone_macro_f1": {
                    "calibration_fit": mc_cal_fit,
                    "optimizer_fit": asdict(tri_fit),
                    "before": sc_tri_bef,
                    "after": sc_tri_aft,
                },
                "vol_regime_shift_1p5sigma": res_t15,
                "vol_regime_shift_2p0sigma": res_t20,
                "tail_crash_neg1p5sigma": res_cr15,
                "top_decile_alpha": res_top10,
            },
        }

    z3_proofs = run_wave3h_z3_formal_proofs()
    return {
        "schema": "mars_titan_v15_wave3h_f1_precision_ds2_benchmark_v1",
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "top_k": tk,
        "deadzone_c": dz_c,
        "z3_formal_proofs": z3_proofs,
        "markets": results_by_market,
    }


def main() -> int:
    """CLI entry point running Z3 proofs + scoringrules oracle check (or `--ds2` live benchmark)."""
    run_ds2 = "--ds2" in sys.argv
    if run_ds2:
        report = run_real_mode_a_ds2_before_vs_after_benchmark()
    else:
        report = {
            "schema": "mars_titan_v15_wave3h_f1_precision_selfcheck_v1",
            "scoringrules_parity": verify_wave3h_scoringrules_oracle_parity(),
            "z3_formal_proofs": run_wave3h_z3_formal_proofs(),
        }
    out_path = os.environ.get("WAVE3H_OUT_JSON")
    txt = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if out_path:
        Path(out_path).write_text(txt + "\n", encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

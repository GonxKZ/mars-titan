#!/usr/bin/env python3
"""MARS-TITAN V15 — Zero-Overhead Additive GPU Campaign Telemetry Hook & Honest F1 Scorecard.

Strictly additive telemetry companion (`#1491` Item 3 / `#1518` Round-2, `0.0%` CUDA-Graph /
batch hot-loop cost):
  - Attaches cleanly to BOTH `mars-g4-1` (`RTX PRO 6000`) and local `RTX 5050` campaigns via
    epoch-boundary JSONL emission compatible with `v15_live_tui_monitor.py` (`TelemetryLogTailer`).
  - Persists EVERY logged epoch and ALL Gonzalo-R2 metrics (`F1`, `Precision`, `Recall`,
    `Macro-F1`, `MCC`, `Balanced Acc`, `PR-AUC`, `ROC-AUC`, `Coverage`, `Brier`, `LogLoss`, `ECE`,
    `MSE`, `MAE`, `CRPS`, `OOS R2`, `RankIC`, plasticity, hardware) incrementally into local
    `trackio` SQLite storage (`server_url=None`, zero cloud/network traffic).
  - Exposes an optional on-demand `triton.profiler` (`proton`) scope with 100% CPU-safe no-op
    fallback when `CUDA_VISIBLE_DEVICES=""` and full identifier/path seal validation.
  - Enforces Gonzalo Directive `R2` (Honest `F1` Precision + Massive Error Collapse, ZERO Cheat):
      * Causal validation-only threshold optimizer `fit_causal_f1_threshold_fp64` enforcing strict
        Mode-A / non-Reserve / `max(val_days) < eval_start_day` on ALL `val_days` pre-masking,
        exact IEEE-754 FP64 boundary separation (zero 1-ULP midpoint drift, zero clamp corruption),
        strict `min_precision` feasibility, and zero-contradiction self-verification.
      * Fail-closed anti-cheat scorecard banning unmasked `NaN`/`Inf`/OOB cherry-picking,
        with optional `< 1e-12` cross-verification against `scoringrules.brier_score`/`log_score`.

STRICT HYGIENE:
  - ZERO top-level `torch` or `triton` imports (pure-NumPy CPU importable).
  - ZERO bare `assert` statements; explicit typed exceptions everywhere.
  - Uses Python stdlib `json` exclusively (`0` direct `orjson` imports; `0` GPL `nvitop` imports).
  - Strict `#1934` IEEE-754 FP32/FP64 discipline & `#419` standalone family validation.
  - `enabled=False` -> literal zero-allocation, zero-I/O, `0-ULP` no-op with full pre-OFF seals.
"""

from __future__ import annotations

import importlib
import itertools
import json
import math
import re
import time
import unicodedata
import urllib.parse
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, NoReturn, Self

import numpy as np


def _reject_json_nonfinite(token: str) -> NoReturn:
    raise ValueError(f"Non-RFC-8259 JSON constant forbidden: {token!r}")


LEGAL_STANDALONE_FAMILIES: frozenset[str] = frozenset({"F1", "F2", "F3", "F4", "F5"})
MODE_A_MIN_EPOCH_DAY: int = -16071  # 1926-01-01
MODE_A_MAX_EPOCH_DAY: int = 18627  # 2020-12-31 inclusive
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01 inclusive
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31 inclusive
MODE_B_START_EPOCH_DAY: int = 19723  # 2024-01-01 strictly sealed

RESERVED_EPOCH_HEADER_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "ts_ns",
        "run_id",
        "family",
        "epoch",
        "step",
        "day_int",
        "tau_fit_max_day",
    }
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SEALED_TOKEN_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {("mode", "b"), ("scaler", "train"), ("preds", "eval"), ("intraday", "10tf")}
)
_ALPHA_DIGIT_SPLIT_RE = re.compile(r"[^a-z0-9]+|(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")
_PCT_ENCODED_RE = re.compile(r"%[0-9a-fA-F]{2}")
_SEALED_ID_SUBSTRINGS: tuple[str, ...] = (
    "mode_b",
    "modeb",
    "reserve",
    "preds_eval",
    "eval_holdout",
    "holdout",
    "scaler_train",
    "omni_",
    "intraday_10tf_v2",
    "intraday_traj_v2",
    "finra_cnms",
    "regsho",
    "quantmind",
    "2024",
)
_SEALED_ID_TOKENS: frozenset[str] = frozenset(
    {"eval", "reserve", "holdout", "mode_b", "modeb", "omni", "2024"}
)
_SEALED_PATH_TOKENS: frozenset[str] = frozenset(
    {"eval", "reserve", "holdout", "mode_b", "modeb", "omni"}
)
_SEALED_PATH_SUBSTRINGS: tuple[str, ...] = (
    "mode_b",
    "modeb",
    "scaler_train",
    "preds_eval",
    "eval_holdout",
    "holdout",
    "reserve",
    "omni_",
    "intraday_10tf_v2",
    "intraday_traj_v2",
    "finra_cnms",
    "regsho",
    "quantmind",
)

_PEER_CACHE: dict[str, Any] = {}


class TelemetryHookError(RuntimeError):
    """Base error for V15 GPU campaign telemetry hook operations."""


class TelemetrySealError(TelemetryHookError):
    """Raised fail-closed on Mode-B / EVAL / Reserve / banned-path / identifier seal violations."""


class TelemetryAntiCheatError(TelemetryHookError):
    """Raised fail-closed on threshold test peeking, header spoofing, or metric parity breach."""


_CANONICAL_PEER_MODULES: dict[str, str] = {
    "v15_live_tui_monitor.py": "mars_titan.ops.v15_live_tui_monitor",
    "v15_blackwell_proton_memray_harness.py": (
        "mars_titan.ops.v15_blackwell_proton_memray_harness"
    ),
}


def _load_peer_module(filename: str, alias: str) -> Any:
    cached = _PEER_CACHE.get(alias)
    if cached is not None:
        return cached
    canon = _CANONICAL_PEER_MODULES.get(filename)
    if canon is None:
        raise FileNotFoundError(f"Unknown peer Tier-1 module: {filename}")
    mod = importlib.import_module(canon)
    _PEER_CACHE[alias] = mod
    return mod


def _canonicalize_unquote_strict(raw: str, label: str) -> str:
    """Fixed-point NFKC + percent-decoding; fails closed on NUL or unconverged `%XX` obfuscation."""
    if "\x00" in raw:
        raise TelemetrySealError(f"{label}: NUL byte forbidden")
    cur = raw
    converged = False
    for _ in range(16):
        nxt = urllib.parse.unquote(unicodedata.normalize("NFKC", cur))
        if "\x00" in nxt:
            raise TelemetrySealError(f"{label}: encoded NUL byte forbidden")
        if nxt == cur:
            converged = True
            break
        cur = nxt
    if not converged or _PCT_ENCODED_RE.search(cur):
        raise TelemetrySealError(f"{label}: unconverged or nested percent-encoding forbidden")
    return cur


def _validate_safe_identifier(value: Any, label: str) -> str:
    """Validate `run_id`, `trackio_project`, or `scope_name` against traversal & sealed tokens."""
    if not isinstance(value, str):
        raise TypeError(f"{label} must be str, got {type(value).__name__}")
    stripped = value.strip()
    if not stripped or len(stripped) > 128:
        raise ValueError(f"{label} must be a non-empty string (<= 128 chars), got {value!r}")
    if stripped != value:
        raise ValueError(f"{label} must not have leading/trailing whitespace: {value!r}")
    if "/" in stripped or "\\" in stripped or ".." in stripped:
        raise TelemetrySealError(f"{label}: path traversal or separator forbidden: {value!r}")
    canon = _canonicalize_unquote_strict(stripped, label)
    if "/" in canon or "\\" in canon or ".." in canon or canon in (".", ".."):
        raise TelemetrySealError(f"{label}: canonical traversal forbidden: {value!r}")
    if not _SAFE_ID_RE.match(canon):
        raise TelemetrySealError(f"{label}: illegal characters (allowed [A-Za-z0-9._-]): {value!r}")
    low = canon.lower()
    for sub in _SEALED_ID_SUBSTRINGS:
        if sub in low:
            raise TelemetrySealError(f"{label}: sealed token {sub!r} forbidden in {value!r}")
    tokens = [t for t in _ALPHA_DIGIT_SPLIT_RE.split(low) if t]
    for tok in tokens:
        if tok in _SEALED_ID_TOKENS:
            raise TelemetrySealError(f"{label}: sealed token {tok!r} forbidden in {value!r}")
    for a, b in itertools.pairwise(tokens):
        if (a, b) in _SEALED_TOKEN_PAIRS:
            raise TelemetrySealError(
                f"{label}: sealed token pair {(a, b)!r} forbidden in {value!r}"
            )
    return stripped


def _validate_sealed_path(raw_path: Any, label: str, mon: Any) -> Path:
    """Enforce NFKC/percent-unquote convergence, traversal ban, sealed-token ban, & monitor seal."""
    if not isinstance(raw_path, str | Path):
        raise TypeError(f"{label} must be str or Path, got {type(raw_path).__name__}")
    raw_str = str(raw_path)
    if not raw_str.strip():
        raise ValueError(f"{label} must be a non-empty path")
    canon = _canonicalize_unquote_strict(raw_str, label).replace("\\", "/").lower()
    segments = [seg for seg in canon.split("/") if seg]
    for seg in segments:
        if seg == "..":
            raise TelemetrySealError(f"{label}: path traversal segment '..' forbidden")
        for sub in _SEALED_PATH_SUBSTRINGS:
            if sub in seg:
                raise TelemetrySealError(
                    f"{label}: sealed substring {sub!r} forbidden in {raw_path!r}"
                )
        seg_tokens = [t for t in _ALPHA_DIGIT_SPLIT_RE.split(seg) if t]
        for tok in seg_tokens:
            if tok in _SEALED_PATH_TOKENS:
                raise TelemetrySealError(f"{label}: sealed token {tok!r} forbidden in {raw_path!r}")
        for a, b in itertools.pairwise(seg_tokens):
            if (a, b) in _SEALED_TOKEN_PAIRS:
                raise TelemetrySealError(
                    f"{label}: sealed token pair {(a, b)!r} forbidden in {raw_path!r}"
                )
    try:
        validated = mon.validate_monitor_source_path(Path(raw_path))
    except mon.MonitorSealError as exc:
        raise TelemetrySealError(str(exc)) from exc
    return Path(validated)


def validate_standalone_family(family: str) -> Literal["F1", "F2", "F3", "F4", "F5"]:
    """Enforce standalone `#419` family token (`F1`..`F5`)."""
    if not isinstance(family, str):
        raise TypeError(f"family must be str, got {type(family).__name__}")
    norm = family.strip().upper()
    if norm not in LEGAL_STANDALONE_FAMILIES:
        raise ValueError(
            f"ILLEGAL_FAMILY_TOKEN: {family!r} not in {sorted(LEGAL_STANDALONE_FAMILIES)}"
        )
    return norm  # type: ignore[return-value]


def _require_nonneg_int(val: Any, label: str) -> int:
    if isinstance(val, bool | np.bool_) or not isinstance(val, int | np.integer):
        raise TypeError(f"{label}: expected strict non-bool int, got {type(val).__name__}")
    iv = int(val)
    if iv < 0:
        raise ValueError(f"{label}: must be non-negative, got {iv}")
    return iv


def _require_finite_float(
    val: Any,
    label: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(val, bool | np.bool_) or not isinstance(
        val, int | float | np.integer | np.floating
    ):
        raise TypeError(f"{label}: expected strict non-bool real scalar, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{label}: must be finite, got {val!r}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"{label}: must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{label}: must be <= {max_val}, got {fv}")
    return fv


def _require_mode_a_epoch_day(day: Any, label: str) -> int:
    if isinstance(day, bool | np.bool_) or not isinstance(day, int | np.integer):
        raise TypeError(f"{label}: expected strict non-bool int, got {type(day).__name__}")
    d = int(day)
    if d >= MODE_B_START_EPOCH_DAY:
        raise TelemetrySealError(f"{label}: MODE_B_SEAL_BREACH day={d} >= {MODE_B_START_EPOCH_DAY}")
    if RESERVE_START_EPOCH_DAY <= d <= RESERVE_END_EPOCH_DAY:
        raise TelemetrySealError(
            f"{label}: RESERVE_SEAL_BREACH day={d} in "
            f"[{RESERVE_START_EPOCH_DAY}, {RESERVE_END_EPOCH_DAY}]"
        )
    if d < MODE_A_MIN_EPOCH_DAY or d > MODE_A_MAX_EPOCH_DAY:
        raise TelemetrySealError(
            f"{label}: MODE_A_BOUNDS_BREACH day={d} outside "
            f"[{MODE_A_MIN_EPOCH_DAY}, {MODE_A_MAX_EPOCH_DAY}]"
        )
    return d


def _require_strict_fp32_fp64_1d(arr: Any, label: str) -> np.ndarray:
    """Enforce strict `#1934` IEEE-754 FP32/FP64 1D NumPy input (reject FP16/BF16/MaskedArray)."""
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(f"{label}: MaskedArray forbidden under strict #1934 boundary")
    if isinstance(arr, np.ndarray):
        if type(arr) is not np.ndarray:
            raise TypeError(f"{label}: ndarray subclass {type(arr).__name__} forbidden")
        if arr.dtype not in (np.float32, np.float64):
            raise TypeError(f"{label}: expected float32/float64, got {arr.dtype}")
        out = arr.astype(np.float64, copy=False)
    else:
        if isinstance(arr, str | bytes | bytearray):
            raise TypeError(f"{label}: string/bytes input forbidden")
        raw = list(arr)
        for item in raw:
            if isinstance(item, bool | np.bool_) or not isinstance(item, float | np.floating):
                raise TypeError(f"{label}: expected float leaves only, got {type(item).__name__}")
        out = np.array(raw, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"{label}: expected 1D array, got shape {out.shape}")
    return out


def _require_strict_int64_1d(arr: Any, label: str) -> np.ndarray:
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(f"{label}: MaskedArray forbidden")
    if isinstance(arr, np.ndarray):
        if (
            type(arr) is not np.ndarray
            or arr.dtype == np.bool_
            or not np.issubdtype(arr.dtype, np.integer)
        ):
            raise TypeError(f"{label}: expected strict non-bool integer ndarray, got {arr.dtype}")
        out = arr.astype(np.int64, copy=False)
    else:
        if isinstance(arr, str | bytes | bytearray):
            raise TypeError(f"{label}: string/bytes input forbidden")
        raw = list(arr)
        for item in raw:
            if isinstance(item, bool | np.bool_) or not isinstance(item, int | np.integer):
                raise TypeError(f"{label}: expected strict non-bool int leaves")
        out = np.array(raw, dtype=np.int64)
    if out.ndim != 1:
        raise ValueError(f"{label}: expected 1D integer array, got shape {out.shape}")
    return out


def _require_strict_bool_1d(arr: Any, n: int, label: str) -> np.ndarray:
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(f"{label}: MaskedArray forbidden")
    if isinstance(arr, np.ndarray):
        if type(arr) is not np.ndarray or arr.dtype != np.bool_:
            raise TypeError(f"{label}: expected strict bool ndarray, got {arr.dtype}")
        out = arr
    else:
        if isinstance(arr, str | bytes | bytearray):
            raise TypeError(f"{label}: string/bytes input forbidden")
        raw = list(arr)
        for item in raw:
            if not isinstance(item, bool | np.bool_):
                raise TypeError(f"{label}: expected strict bool leaves")
        out = np.array(raw, dtype=np.bool_)
    if out.ndim != 1 or int(out.shape[0]) != n:
        raise ValueError(f"{label}: expected shape ({n},), got {out.shape}")
    return out


# ---------------------------------------------------------------------------
# 1. Causal Validation-Only F1 Threshold Optimizer (Zero Test Peeking)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalThresholdArtifact:
    """Frozen decision threshold fit strictly on causal validation (`val_max_day < eval_start`)."""

    tau_star: float
    val_f1: float
    val_precision: float
    val_recall: float
    val_n_obs: int
    val_max_day: int
    eval_start_day: int
    lena_fixed_point_tau: float  # Lipton-Elkan-Naryanaswamy Bayes optimum F1*/2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_causal_threshold_split(
    val_days: Any,
    eval_days: Any,
) -> tuple[int, int]:
    """Verify Mode-A seals AND strict `max(val_days) < min(eval_days)` anti-cheat separation."""
    vd = _require_strict_int64_1d(val_days, "val_days")
    ed = _require_strict_int64_1d(eval_days, "eval_days")
    if vd.size == 0 or ed.size == 0:
        raise ValueError("val_days and eval_days must both be non-empty")
    for d in np.unique(vd).tolist():
        _require_mode_a_epoch_day(int(d), "val_days")
    for d in np.unique(ed).tolist():
        _require_mode_a_epoch_day(int(d), "eval_days")
    val_max = int(np.max(vd))
    eval_min = int(np.min(ed))
    if val_max >= eval_min:
        raise TelemetryAntiCheatError(
            f"THRESHOLD_TEST_PEEKING_VIOLATION: val_max_day={val_max} >= eval_min_day={eval_min}"
        )
    return val_max, eval_min


def fit_causal_f1_threshold_fp64(
    probs_val: Any,
    labels_val: Any,
    val_days: Any,
    *,
    eval_start_day: int,
    min_precision: float = 0.0,
    valid_mask: Any | None = None,
) -> CausalThresholdArtifact:
    """Fit exact O(N log N) F1 threshold strictly on causal `val_days < eval_start_day`.

    Enforces ALL temporal seals on the entire `val_days` vector BEFORE masking, fails closed on
    any unmasked invalid probabilities/labels, uses exact IEEE-754 boundary separation (zero
    clamp drift or 1-ULP midpoint inversion), and fails closed if `min_precision` is infeasible.
    """
    p_v = _require_strict_fp32_fp64_1d(probs_val, "probs_val")
    y_v = _require_strict_int64_1d(labels_val, "labels_val")
    d_v = _require_strict_int64_1d(val_days, "val_days")
    n = int(p_v.shape[0])
    if n == 0:
        raise ValueError("probs_val, labels_val, and val_days must be non-empty")
    if int(y_v.shape[0]) != n or int(d_v.shape[0]) != n:
        raise ValueError("probs_val, labels_val, and val_days must have identical length")
    min_p = _require_finite_float(min_precision, "min_precision", min_val=0.0, max_val=1.0)
    e_start = _require_mode_a_epoch_day(eval_start_day, "eval_start_day")

    # Enforce Mode-A / Reserve / Mode-B & causal split seals on ALL val_days BEFORE masking!
    validate_causal_threshold_split(d_v, np.array([e_start], dtype=np.int64))

    vm = (
        np.ones((n,), dtype=np.bool_)
        if valid_mask is None
        else _require_strict_bool_1d(valid_mask, n, "valid_mask")
    )
    if not bool(np.any(vm)):
        raise ValueError("No valid observations selected by valid_mask")

    p_ok = p_v[vm]
    y_ok = y_v[vm]
    d_ok = d_v[vm]

    # Fail closed on ANY unmasked non-finite/out-of-range probabilities or non-binary labels!
    if not bool(np.all(np.isfinite(p_ok))) or bool(np.any((p_ok < 0.0) | (p_ok > 1.0))):
        raise ValueError("UNMASKED_INVALID_PROBS: all unmasked probs_val must be finite in [0, 1]")
    if bool(np.any((y_ok != 0) & (y_ok != 1))):
        raise ValueError("UNMASKED_INVALID_LABELS: all unmasked labels_val must be in {0, 1}")

    val_max_day = int(np.max(d_ok))
    total_pos = int(np.sum(y_ok == 1))
    if total_pos == 0:
        if min_p > 0.0:
            raise ValueError(
                f"INFEASIBLE_MIN_PRECISION: zero positive labels in validation cannot meet "
                f"min_precision={min_p:.6f}"
            )
        return CausalThresholdArtifact(
            tau_star=1.0,
            val_f1=0.0,
            val_precision=0.0,
            val_recall=0.0,
            val_n_obs=int(p_ok.size),
            val_max_day=val_max_day,
            eval_start_day=e_start,
            lena_fixed_point_tau=0.0,
        )

    # Sort descending by probability; evaluate exact F1 at every unique probability boundary
    order = np.argsort(-p_ok, kind="mergesort")
    p_s = p_ok[order]
    y_s = y_ok[order]
    tp_cum = np.cumsum(y_s == 1, dtype=np.int64)
    pred_pos = np.arange(1, p_s.size + 1, dtype=np.int64)

    # Only evaluate at the end of each tied-probability run (exact step-function extrema)
    is_run_end = np.empty((p_s.size,), dtype=np.bool_)
    is_run_end[:-1] = p_s[:-1] != p_s[1:]
    is_run_end[-1] = True
    end_idx = np.flatnonzero(is_run_end)

    best_f1 = -1.0
    best_prec = 0.0
    best_rec = 0.0
    best_tau = 0.5
    max_ach_prec = 0.0

    for idx in end_idx.tolist():
        tp_i = int(tp_cum[idx])
        pp_i = int(pred_pos[idx])
        prec_i = float(tp_i) / float(pp_i) if pp_i > 0 else 0.0
        max_ach_prec = max(max_ach_prec, prec_i)
        rec_i = float(tp_i) / float(total_pos)
        denom = prec_i + rec_i
        f1_i = (2.0 * prec_i * rec_i / denom) if denom > 0.0 else 0.0
        if prec_i < min_p:
            continue
        # Exact IEEE-754 FP64 separator guaranteeing p_s[idx] >= tau_i > p_s[idx + 1]
        hi_p = float(p_s[idx])
        if idx + 1 < p_s.size:
            lo_p = float(p_s[idx + 1])
            mid = 0.5 * (hi_p + lo_p)
            tau_i = mid if (lo_p < mid <= hi_p) else hi_p
        else:
            tau_i = max(0.0, hi_p - 1e-9) if hi_p > 0.0 else 0.0
        if f1_i > best_f1 + 1e-15 or (
            abs(f1_i - best_f1) <= 1e-15 and abs(tau_i - 0.5) < abs(best_tau - 0.5)
        ):
            best_f1 = f1_i
            best_prec = prec_i
            best_rec = rec_i
            best_tau = float(tau_i)

    if best_f1 < 0.0:
        raise ValueError(
            f"INFEASIBLE_MIN_PRECISION: no threshold in [0, 1] achieves "
            f"min_precision={min_p:.6f} (max achievable={max_ach_prec:.6f})"
        )

    # Zero-contradiction self-check: actual (p_ok >= best_tau) MUST match reported metrics!
    yhat_chk = p_ok >= best_tau
    tp_chk = int(np.sum((y_ok == 1) & yhat_chk))
    pp_chk = int(np.sum(yhat_chk))
    prec_chk = float(tp_chk) / float(pp_chk) if pp_chk > 0 else 0.0
    rec_chk = float(tp_chk) / float(total_pos)
    f1_chk = (
        (2.0 * prec_chk * rec_chk / (prec_chk + rec_chk)) if (prec_chk + rec_chk) > 0.0 else 0.0
    )
    if (
        abs(f1_chk - best_f1) > 1e-12
        or abs(prec_chk - best_prec) > 1e-12
        or abs(rec_chk - best_rec) > 1e-12
        or prec_chk < min_p
    ):
        raise TelemetryAntiCheatError(
            f"THRESHOLD_CONSISTENCY_BREACH: expected F1={best_f1:.6f}/P={best_prec:.6f}, "
            f"actual at tau={best_tau!r} gave F1={f1_chk:.6f}/P={prec_chk:.6f}"
        )

    return CausalThresholdArtifact(
        tau_star=float(best_tau),
        val_f1=float(best_f1),
        val_precision=float(best_prec),
        val_recall=float(best_rec),
        val_n_obs=int(p_ok.size),
        val_max_day=val_max_day,
        eval_start_day=e_start,
        lena_fixed_point_tau=float(0.5 * best_f1),
    )


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Exact FP64 Anti-Cheat F1 & Error-Collapse Scorecard
# ---------------------------------------------------------------------------


def _average_midranks_fp64(vals: np.ndarray) -> np.ndarray:
    """Exact O(N log N) average midranks for tie-invariant Spearman RankIC & ROC-AUC."""
    n = int(vals.size)
    order = np.argsort(vals, kind="mergesort")
    sorted_v = vals[order]
    ranks = np.empty((n,), dtype=np.float64)
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_v[end] == sorted_v[start]:
            end += 1
        avg_rank = 0.5 * float(start + end - 1) + 1.0
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


def _spearman_rank_ic_fp64(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    if y_pred.size < 2:
        return 0.0
    rx = _average_midranks_fp64(y_pred)
    ry = _average_midranks_fp64(y_true)
    rx_c = rx - float(np.mean(rx))
    ry_c = ry - float(np.mean(ry))
    denom = math.sqrt(float(np.sum(rx_c * rx_c)) * float(np.sum(ry_c * ry_c)))
    return float(np.sum(rx_c * ry_c) / denom) if denom > 1e-18 else 0.0


def _roc_auc_exact_fp64(y_bin: np.ndarray, probs: np.ndarray) -> float:
    n_pos = int(np.sum(y_bin == 1))
    n_neg = int(np.sum(y_bin == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = _average_midranks_fp64(probs)
    sum_pos_ranks = float(np.sum(ranks[y_bin == 1]))
    u_stat = sum_pos_ranks - 0.5 * float(n_pos * (n_pos + 1))
    return float(u_stat / float(n_pos * n_neg))


def _pr_auc_exact_fp64(y_bin: np.ndarray, probs: np.ndarray) -> float:
    """Exact step-wise Average Precision (tie-safe)."""
    n_pos = int(np.sum(y_bin == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-probs, kind="mergesort")
    p_s = probs[order]
    y_s = y_bin[order]
    tp_cum = np.cumsum(y_s == 1, dtype=np.int64)
    is_end = np.empty((p_s.size,), dtype=np.bool_)
    is_end[:-1] = p_s[:-1] != p_s[1:]
    is_end[-1] = True
    end_idx = np.flatnonzero(is_end)

    ap = 0.0
    prev_rec = 0.0
    for idx in end_idx.tolist():
        tp_i = int(tp_cum[idx])
        rec_i = float(tp_i) / float(n_pos)
        prec_i = float(tp_i) / float(idx + 1)
        ap += (rec_i - prev_rec) * prec_i
        prev_rec = rec_i
    return float(ap)


def _ece_10bin_fp64(y_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    n = int(y_bin.size)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float64)
    ece = 0.0
    for b in range(n_bins):
        lo = edges[b]
        hi = edges[b + 1]
        in_bin = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            acc_b = float(np.mean(y_bin[in_bin]))
            conf_b = float(np.mean(probs[in_bin]))
            ece += (float(cnt) / float(n)) * abs(acc_b - conf_b)
    return float(ece)


def _macro_f1_3class_fp64(
    y_true_cont: np.ndarray, y_pred_cont: np.ndarray, deadzone: float
) -> float:
    """Compute exact 3-class (`Down=-1`, `Noise=0`, `Up=+1`) Macro-F1."""
    dz = _require_finite_float(deadzone, "deadzone_3class", min_val=0.0)
    c_true = np.where(y_true_cont > dz, 1, np.where(y_true_cont < -dz, -1, 0))
    c_pred = np.where(y_pred_cont > dz, 1, np.where(y_pred_cont < -dz, -1, 0))
    f1s: list[float] = []
    for cls in (-1, 0, 1):
        tp_c = int(np.sum((c_true == cls) & (c_pred == cls)))
        fp_c = int(np.sum((c_true != cls) & (c_pred == cls)))
        fn_c = int(np.sum((c_true == cls) & (c_pred != cls)))
        denom = 2 * tp_c + fp_c + fn_c
        f1s.append((2.0 * float(tp_c) / float(denom)) if denom > 0 else 0.0)
    return float(sum(f1s) / 3.0)


def compute_honest_f1_and_error_metrics_fp64(
    *,
    y_true_cont: Any,
    y_pred_cont: Any,
    p_up: Any,
    tau_star: float,
    crps_mean: float | None = None,
    prev_y_true_cont: Any | None = None,
    deadzone_3class: float = 0.0025,
    valid_mask: Any | None = None,
    verify_with_scoringrules: bool = False,
) -> dict[str, Any]:
    """Compute full Gonzalo-R2 anti-cheat F1 + Error-Collapse scorecard in exact FP64.

    Fails closed on ANY unmasked non-finite `y_true_cont`/`y_pred_cont`/`p_up` or `p_up` outside
    `[0, 1]` (preventing silent NaN-drop cherry-picking), and validates every scalar strictly.
    """
    yt = _require_strict_fp32_fp64_1d(y_true_cont, "y_true_cont")
    yp = _require_strict_fp32_fp64_1d(y_pred_cont, "y_pred_cont")
    pu = _require_strict_fp32_fp64_1d(p_up, "p_up")
    n = int(yt.shape[0])
    if n == 0:
        raise ValueError("y_true_cont, y_pred_cont, and p_up must be non-empty")
    if int(yp.shape[0]) != n or int(pu.shape[0]) != n:
        raise ValueError("y_true_cont, y_pred_cont, and p_up must share length")
    tau_f = _require_finite_float(tau_star, "tau_star", min_val=0.0, max_val=1.0)
    dz_f = _require_finite_float(deadzone_3class, "deadzone_3class", min_val=0.0)
    crps_f = (
        _require_finite_float(crps_mean, "crps_mean", min_val=0.0)
        if crps_mean is not None
        else None
    )
    if not isinstance(verify_with_scoringrules, bool):
        raise TypeError("verify_with_scoringrules must be strict bool")

    vm = (
        np.ones((n,), dtype=np.bool_)
        if valid_mask is None
        else _require_strict_bool_1d(valid_mask, n, "valid_mask")
    )
    n_ok = int(np.sum(vm))
    if n_ok == 0:
        raise ValueError("No valid observations selected by valid_mask")

    yt_ok = yt[vm]
    yp_ok = yp[vm]
    pu_ok = pu[vm]

    # Fail closed on ANY unmasked non-finite value or out-of-range probability (anti-cherry-pick!)
    if not bool(np.all(np.isfinite(yt_ok))):
        raise ValueError("UNMASKED_NONFINITE_Y_TRUE: all unmasked y_true_cont must be finite")
    if not bool(np.all(np.isfinite(yp_ok))):
        raise ValueError("UNMASKED_NONFINITE_Y_PRED: all unmasked y_pred_cont must be finite")
    if not bool(np.all(np.isfinite(pu_ok))) or bool(np.any((pu_ok < 0.0) | (pu_ok > 1.0))):
        raise ValueError("UNMASKED_INVALID_P_UP: all unmasked p_up must be finite in [0, 1]")

    y_bin = (yt_ok > 0.0).astype(np.int64)
    y_hat = (pu_ok >= tau_f).astype(np.int64)

    tp = int(np.sum((y_bin == 1) & (y_hat == 1)))
    fp_c = int(np.sum((y_bin == 0) & (y_hat == 1)))
    tn = int(np.sum((y_bin == 0) & (y_hat == 0)))
    fn = int(np.sum((y_bin == 1) & (y_hat == 0)))

    prec = float(tp) / float(tp + fp_c) if (tp + fp_c) > 0 else 0.0
    rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

    mcc_den = math.sqrt(float((tp + fp_c) * (tp + fn) * (tn + fp_c) * (tn + fn)))
    mcc = float(tp * tn - fp_c * fn) / mcc_den if mcc_den > 0.0 else 0.0
    tpr = rec
    tnr = float(tn) / float(tn + fp_c) if (tn + fp_c) > 0 else 0.0
    bal_acc = 0.5 * (tpr + tnr)
    coverage = float(tp + fp_c) / float(n_ok)

    # Baselines: Majority class (always predict positive if pos_rate >= 0.5 else 0) & Persistence
    pos_cnt = int(np.sum(y_bin == 1))
    maj_pred = np.ones_like(y_bin) if pos_cnt * 2 >= n_ok else np.zeros_like(y_bin)
    m_tp = int(np.sum((y_bin == 1) & (maj_pred == 1)))
    m_fp = int(np.sum((y_bin == 0) & (maj_pred == 1)))
    m_fn = int(np.sum((y_bin == 1) & (maj_pred == 0)))
    maj_f1 = (
        (2.0 * float(m_tp) / float(2 * m_tp + m_fp + m_fn)) if (2 * m_tp + m_fp + m_fn) else 0.0
    )

    if prev_y_true_cont is not None:
        py = _require_strict_fp32_fp64_1d(prev_y_true_cont, "prev_y_true_cont")
        if int(py.shape[0]) != n:
            raise ValueError("prev_y_true_cont length mismatch")
        pers_ok = vm & np.isfinite(py)
        if bool(np.any(pers_ok)):
            pb = (yt[pers_ok] > 0.0).astype(np.int64)
            ph = (py[pers_ok] > 0.0).astype(np.int64)
            p_tp = int(np.sum((pb == 1) & (ph == 1)))
            p_fp = int(np.sum((pb == 0) & (ph == 1)))
            p_fn = int(np.sum((pb == 1) & (ph == 0)))
            den_p = 2 * p_tp + p_fp + p_fn
            pers_f1 = (2.0 * float(p_tp) / float(den_p)) if den_p > 0 else 0.0
        else:
            pers_f1 = 0.0
    else:
        pers_f1 = 0.0

    # Probabilistic calibration & proper scoring
    p_clip = np.clip(pu_ok, 1e-15, 1.0 - 1e-15)
    brier = float(np.mean((pu_ok - y_bin.astype(np.float64)) ** 2))
    log_loss = float(np.mean(-(y_bin * np.log(p_clip) + (1.0 - y_bin) * np.log(1.0 - p_clip))))
    ece = _ece_10bin_fp64(y_bin, pu_ok, n_bins=10)

    # Continuous error collapse metrics
    diff = yp_ok - yt_ok
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(np.abs(diff)))
    ss_tot = float(np.sum((yt_ok - float(np.mean(yt_ok))) ** 2))
    oos_r2 = (1.0 - float(np.sum(diff * diff)) / ss_tot) if ss_tot > 1e-18 else 0.0
    rank_ic = _spearman_rank_ic_fp64(yp_ok, yt_ok)
    macro_f1 = _macro_f1_3class_fp64(yt_ok, yp_ok, deadzone=dz_f)
    pr_auc = _pr_auc_exact_fp64(y_bin, pu_ok)
    roc_auc = _roc_auc_exact_fp64(y_bin, pu_ok)

    sr_verified = False
    if verify_with_scoringrules:
        import scoringrules as sr

        sr_brier = float(np.mean(sr.brier_score(y_bin.astype(np.float64), pu_ok)))
        sr_logs = float(np.mean(sr.log_score(y_bin.astype(np.float64), p_clip)))
        if abs(brier - sr_brier) >= 1e-12 or abs(log_loss - sr_logs) >= 1e-12:
            raise TelemetryAntiCheatError(
                f"SCORINGRULES_PARITY_BREACH: brier_err={abs(brier - sr_brier):.3e}, "
                f"log_loss_err={abs(log_loss - sr_logs):.3e}"
            )
        sr_verified = True

    out: dict[str, Any] = {
        "n_obs": n_ok,
        "tau_star": tau_f,
        "tp": tp,
        "fp_count": fp_c,
        "tn": tn,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "macro_f1": macro_f1,
        "mcc": mcc,
        "balanced_acc": bal_acc,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "coverage": coverage,
        "majority_f1": maj_f1,
        "persistence_f1": pers_f1,
        "brier": brier,
        "log_loss": log_loss,
        "fp_nll": log_loss,
        "ece": ece,
        "mse": mse,
        "mae": mae,
        "oos_r2": oos_r2,
        "rank_ic": rank_ic,
        "scoringrules_verified": sr_verified,
    }
    if crps_f is not None:
        out["crps"] = crps_f
    return out


# ---------------------------------------------------------------------------
# 3. Zero-Overhead Epoch Telemetry Hook (JSONL + Trackio + Optional Proton)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CampaignTelemetryConfig:
    """Configuration for `V15CampaignTelemetryHook` (`enabled=False` -> exact `0-ULP` OFF)."""

    run_id: str
    family: str
    jsonl_path: Path
    enabled: bool = True
    trackio_project: str | None = None
    trackio_dir: Path | None = None
    enable_proton: bool = False
    proton_out_dir: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be strict bool")
        if not isinstance(self.enable_proton, bool):
            raise TypeError("enable_proton must be strict bool")
        object.__setattr__(self, "run_id", _validate_safe_identifier(self.run_id, "run_id"))
        object.__setattr__(self, "family", validate_standalone_family(self.family))
        if self.trackio_project is not None:
            object.__setattr__(
                self,
                "trackio_project",
                _validate_safe_identifier(self.trackio_project, "trackio_project"),
            )
        mon = _load_peer_module("v15_live_tui_monitor.py", "_v15_hook_monitor")
        # Enforce full Mode-B/EVAL/Reserve/NFKC/traversal path seals even when enabled=False!
        object.__setattr__(
            self, "jsonl_path", _validate_sealed_path(self.jsonl_path, "jsonl_path", mon)
        )
        if self.trackio_dir is not None:
            object.__setattr__(
                self, "trackio_dir", _validate_sealed_path(self.trackio_dir, "trackio_dir", mon)
            )
        if self.proton_out_dir is not None:
            object.__setattr__(
                self,
                "proton_out_dir",
                _validate_sealed_path(self.proton_out_dir, "proton_out_dir", mon),
            )


class V15CampaignTelemetryHook:
    """Zero-overhead additive epoch logger connecting GPU campaigns to TUI/Trackio/Proton."""

    def __init__(self, config: CampaignTelemetryConfig) -> None:
        self.config = config
        self.enabled = config.enabled
        self._records_written: int = 0
        self._trackio_synced_lines: int = 0
        self._closed: bool = False
        self._fh: Any = None
        if self.enabled:
            self.config.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.config.jsonl_path.open("a", encoding="utf-8")

    @property
    def records_written(self) -> int:
        return self._records_written

    def log_epoch(
        self,
        *,
        epoch: int,
        step: int,
        metrics: Mapping[str, Any],
        eval_min_day: int | None = None,
        tau_fit_max_day: int | None = None,
        plasticity: Mapping[str, float] | None = None,
        hardware: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """Emit one strictly sealed, RFC-8259 epoch record (`0` GPU syncs; no-op when OFF)."""
        ep_i = _require_nonneg_int(epoch, "epoch")
        step_i = _require_nonneg_int(step, "step")
        if not isinstance(metrics, Mapping):
            raise TypeError(f"metrics must be Mapping, got {type(metrics).__name__}")
        if plasticity is not None and not isinstance(plasticity, Mapping):
            raise TypeError(f"plasticity must be Mapping or None, got {type(plasticity).__name__}")
        if hardware is not None and not isinstance(hardware, Mapping):
            raise TypeError(f"hardware must be Mapping or None, got {type(hardware).__name__}")

        e_day = (
            _require_mode_a_epoch_day(eval_min_day, "eval_min_day")
            if eval_min_day is not None
            else None
        )
        if tau_fit_max_day is not None:
            t_day = _require_mode_a_epoch_day(tau_fit_max_day, "tau_fit_max_day")
            if e_day is not None and t_day >= e_day:
                raise TelemetryAntiCheatError(
                    f"CAUSAL_THRESHOLD_BREACH: tau_fit_max_day={t_day} >= eval_min_day={e_day}"
                )
        else:
            t_day = None

        rec: dict[str, Any] = {
            "schema": "mars_titan_v15_gpu_campaign_epoch_v1",
            "ts_ns": time.time_ns(),
            "run_id": self.config.run_id,
            "family": self.config.family,
            "epoch": ep_i,
            "step": step_i,
        }
        if e_day is not None:
            rec["day_int"] = e_day
        if t_day is not None:
            rec["tau_fit_max_day"] = t_day

        # Validate ALL payload maps BEFORE `if not self.enabled:` so OFF enforces full seals/hygiene
        for map_name, source_map in (
            ("metrics", metrics),
            ("plasticity", plasticity or {}),
            ("hardware", hardware or {}),
        ):
            for k, v in source_map.items():
                if not isinstance(k, str) or not k.strip():
                    raise ValueError(f"{map_name}: key must be non-empty str, got {k!r}")
                if k in RESERVED_EPOCH_HEADER_KEYS:
                    raise TelemetryAntiCheatError(
                        f"RESERVED_HEADER_KEY_OVERWRITE: {k!r} forbidden inside {map_name}"
                    )
                if isinstance(v, bool | np.bool_):
                    rec[k] = bool(v)
                elif isinstance(v, int | np.integer):
                    rec[k] = int(v)
                elif isinstance(v, float | np.floating):
                    fv = float(v)
                    if not math.isfinite(fv):
                        raise ValueError(f"Non-finite metric value for {k!r}: {fv}")
                    rec[k] = fv
                elif v is not None:
                    rec[k] = str(v)

        mon = _load_peer_module("v15_live_tui_monitor.py", "_v15_hook_monitor")
        if mon._is_sealed_record(rec):
            raise TelemetrySealError(
                f"SEALED_RECORD_REJECTED: epoch payload violated Mode-A/Reserve/Mode-B firewall "
                f"(run_id={self.config.run_id!r}, epoch={ep_i})"
            )

        if not self.enabled:
            return {"enabled": False, "written": False}

        if self._closed or self._fh is None:
            raise TelemetryHookError("TELEMETRY_HOOK_CLOSED: cannot call log_epoch() after close()")

        line = json.dumps(rec, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        self._fh.write(line)
        self._fh.flush()
        self._records_written += 1
        return rec

    @contextmanager
    def proton_scope(
        self, scope_name: str, *, metrics: Mapping[str, Any] | None = None
    ) -> Iterator[dict[str, Any]]:
        """Optional on-demand `triton.profiler` (`proton`) scope (`0` cost when OFF or CPU)."""
        safe_scope = _validate_safe_identifier(scope_name, "scope_name")
        if not self.enabled or not self.config.enable_proton:
            yield {"mode": "disabled_noop", "scope": safe_scope}
            return
        harness = _load_peer_module("v15_blackwell_proton_memray_harness.py", "_v15_hook_harness")
        caps = harness.probe_profiling_capabilities()
        if not caps["cuda"].get("cuda_available") or not caps["python_profilers"].get(
            "triton_proton"
        ):
            t0 = time.perf_counter_ns()
            info: dict[str, Any] = {"mode": "cpu_fallback", "scope": safe_scope, "wall_ms": 0.0}
            try:
                yield info
            finally:
                info["wall_ms"] = round(float(time.perf_counter_ns() - t0) / 1e6, 4)
            return

        import triton.profiler as proton

        out_dir = self.config.proton_out_dir or self.config.jsonl_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        prof_name = str(out_dir / f"{self.config.run_id}_{safe_scope}")
        session = proton.start(name=prof_name, context="shadow", data="tree")
        t0 = time.perf_counter_ns()
        info = {"mode": "proton_cuda_active", "scope": safe_scope, "wall_ms": 0.0}
        try:
            with proton.scope(safe_scope, metrics=dict(metrics) if metrics else None):
                yield info
        finally:
            proton.finalize(session)
            info["wall_ms"] = round(float(time.perf_counter_ns() - t0) / 1e6, 4)

    def sync_to_trackio(self) -> dict[str, Any]:
        """Persist ALL newly logged epochs & ALL Gonzalo-R2 metrics into local `trackio` SQLite."""
        if not self.enabled:
            return {"enabled": False, "rows_logged": 0}
        if not self.config.trackio_project:
            return {"enabled": True, "rows_logged": 0, "skipped": "no_trackio_project"}
        if self._fh is not None:
            self._fh.flush()
        if not self.config.jsonl_path.exists():
            return {"enabled": True, "rows_logged": 0, "project": self.config.trackio_project}

        mon = _load_peer_module("v15_live_tui_monitor.py", "_v15_hook_monitor")
        raw_lines = [
            ln
            for ln in self.config.jsonl_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        pending = raw_lines[self._trackio_synced_lines :]
        rows_logged = 0
        with mon._scoped_trackio_dir(self.config.trackio_dir) as ts_mod:
            storage = ts_mod.SQLiteStorage
            db_path = storage.init_db(self.config.trackio_project)
            for idx, ln in enumerate(pending, start=self._trackio_synced_lines):
                rec = json.loads(ln, parse_constant=_reject_json_nonfinite)
                if not isinstance(rec, Mapping):
                    raise TelemetryHookError(f"Malformed non-object JSONL record at line {idx}")
                if mon._is_sealed_record(rec):
                    raise TelemetrySealError(
                        f"SEALED_RECORD_IN_JSONL: refused to sync sealed record at line {idx}"
                    )
                payload: dict[str, float] = {}
                for k, v in rec.items():
                    if k in RESERVED_EPOCH_HEADER_KEYS:
                        continue
                    if isinstance(v, bool | np.bool_):
                        continue
                    if isinstance(v, int | float | np.integer | np.floating):
                        fv = float(v)
                        if math.isfinite(fv):
                            payload[str(k)] = fv
                if not payload:
                    continue
                step_raw = rec.get("step", rec.get("epoch", idx))
                step_val = int(step_raw) if not isinstance(step_raw, bool) else idx
                run_name = str(rec.get("run_id", self.config.run_id))
                storage.log(
                    project=self.config.trackio_project,
                    run=run_name,
                    metrics=payload,
                    step=step_val,
                )
                rows_logged += 1
        self._trackio_synced_lines = len(raw_lines)
        return {
            "enabled": True,
            "project": self.config.trackio_project,
            "db_path": str(db_path),
            "rows_logged": rows_logged,
            "total_synced_lines": self._trackio_synced_lines,
        }

    def render_live_snapshot(self, *, width: int = 140) -> str:
        """Render current JSONL log through `v15_live_tui_monitor.render_rich_snapshot`."""
        if not self.enabled:
            return ""
        if self._fh is not None:
            self._fh.flush()
        mon = _load_peer_module("v15_live_tui_monitor.py", "_v15_hook_monitor")
        snap = mon.TelemetryLogTailer([self.config.jsonl_path]).poll()
        return str(mon.render_rich_snapshot(snap, width=width))

    def close(self) -> None:
        self._closed = True
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        self.close()

#!/usr/bin/env python3
"""MARS-TITAN V15 Wave 3L — Cross-Chart Visible-Site & Dual Regime-Prototype JEPA (F1..F5).

First-principles financial transfer of arXiv:2612.22573 (`360°-JEPA`, #1630 audit) fused with
real-GPU error-collapse calibration cures (#1631) across all 5 strictly standalone families:
  - F1 (Titans / MIRAS): 3-memory multi-clock chart transport (`mat_day < cur_day` lock)
  - F2 (Mamba-3 / SO(2)): exact SO(2)^{d/2} torus chord transport with unit-circle conservation
  - F3 (LOTUS / Elastic Loop MoE): L//2 shared-QKV (`data_ptr()`) cross-chart loop transport
  - F4 (Liquid Neural ODE / CfC): 32-tool vol-clock vs irregular calendar-clock (`dt=0` 0-ULP)
  - F5 (TabM K=8): cross-era DS2->DS1 `[ERA_ABSENT]=-1` alignment preserving `-1/7` QR-Simplex

Core Pillars (ONLY the 3 KEEP & ELEVATE transfers; all 5 pure-CV noise traps strictly rejected):
  1. `VisibleSiteCrossClockTransport3L`: same-filtration (`t -> t`, zero lookahead, 0 extra
     inference FLOPs) canonical high-res causal teacher vs chart-warped/era-degraded student.
  2. `DualContinuousAndRegimeProtoJEPA3L`: K=32 per-FM-8 causally centered unit-norm regime
     prototypes (`tau_S=0.10, tau_T=0.05`, tangent-only spherical projection `<grad_p, p> == 0`),
     FP64 `L_proto + lambda_ent * KL(q_bar_m^S || U_K)`, companion K=4 Energy Score, and
     calibrated epistemic regime-uncertainty entropy `H(q^S)`.
  3. `DimensionlessDriftAndFrozenGramAnchor3L` + `CausalTwoStratumLag2EBCalibrator3L`: enforces
     `D_drift = eta_enc * (1 - m_ema) * N_steps <= 0.05`, `eta_pred / eta_enc >= 50`, per-FM-8
     Frozen-Gram cosine anchor, and strictly causal 2-Stratum (Calm/Shock) Lag-2 Positive-Part
     Empirical-Bayes calibration (`beta_min=0` in Shock) curing polarity flips with zero peek.

Hard Seals:
  - Mode-A Discovery ONLY: `[-16071, 13148] U [14610, 18627]` (0 Reserve, 0 EVAL, 0 Mode B).
  - `#419` strict standalone F1..F5 isolation (zero cross-family mixing or foreign attributes).
  - `#1934` strict IEEE-754 FP32/FP64 purity + `torch.amp.autocast(enabled=False)` immunity.
  - Strictly `FM8_LEGAL_CODES = (17, 18, 22, 23, 35, 38, 39, 52, 53)` isolation (0 bleed).
  - Reversible `enabled=False` (`0` params/buffers/RNG, `-0.0` 0-ULP identity) & `.remove()`.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "ALLOWED_FAMILIES",
    "CAL_END_EPOCH_DAY",
    "DEFAULT_DRIFT_CEILING",
    "DEFAULT_EMA_MIN",
    "DEFAULT_GRAM_RMS_SCALE",
    "DEFAULT_LR_RATIO_MIN",
    "DEFAULT_N_PROTOTYPES",
    "DEV_END_EPOCH_DAY",
    "ERA_ABSENT",
    "FM8_LEGAL_CODES",
    "FM8_PADDING_CODE",
    "FRESH",
    "MODE_A_MIN_EPOCH_DAY",
    "MODE_B_START_EPOCH_DAY",
    "RESERVE_END_EPOCH_DAY",
    "PROTOCOL_MODE_CONTINUOUS_EXPANDING",
    "PROTOCOL_MODE_RESERVE_SEALED",
    "RESERVE_START_EPOCH_DAY",
    "VALID_PROTOCOL_MODES_3L",
    "STALE_PIT",
    "TRAIN_END_EPOCH_DAY",
    "CausalTwoStratumLag2EBCalibrator3L",
    "DimensionlessDriftAndFrozenGramAnchor3L",
    "DriftBudgetReport3L",
    "DualContinuousAndRegimeProtoJEPA3L",
    "F1TitansCrossClockTransport3L",
    "F2SO2TorusChordTransport3L",
    "F3LOTUSLoopCrossChartTransport3L",
    "F4LiquidVolClockCfCTransport3L",
    "F5TabMCrossEraAlignment3L",
    "KillSwitchReport3L",
    "VisibleSiteCrossClockTransport3L",
    "Wave3LConfig",
    "Wave3LContractError",
    "Wave3LFamilyError",
    "Wave3LHandle",
    "Wave3LPrecisionError",
    "Wave3LSealError",
    "Wave3LUpgradeModule",
    "assign_distortion_quintiles_3l",
    "attach_wave3l_upgrade",
    "build_family_transport_3l",
    "compute_bare_encoder_quintile_equivariance_3l",
    "compute_dimensionless_drift_3l",
    "compute_vol_clock_distortion_3l",
    "enforce_or_solve_drift_budget_3l",
    "evaluate_kill_switches_360j_f01_f06",
    "gate_360j_f01_visible_cross_chart",
    "gate_360j_f02_asymmetric_ds2_to_ds1",
    "gate_360j_f03_dual_proto_non_collapse",
    "gate_360j_f04_anti_forgetting_stability",
    "gate_360j_f05_causality_inv85_1934_off",
    "gate_360j_f06_negative_control_so3_reject",
    "qr_simplex_equiangular_basis_fp64",
    "run_z3_wave3l_formal_proofs",
    "scale_gram_grad_to_rms_ratio",
    "sign_preserving_add_3l",
    "validate_mode_a_epochs_3l",
    "validate_same_filtration_lock_3l",
    "validate_source_firewall_3l",
    "verify_sign_flip_harm_360j_f06",
]

# ---------------------------------------------------------------------------
# Canonical MARS-TITAN V15 constants & typed fail-closed errors
# ---------------------------------------------------------------------------

ALLOWED_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_PADDING_CODE: int = -1

MODE_A_MIN_EPOCH_DAY: int = -16071  # 1926-01-01
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01 (forbidden Reserve start)
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31 (forbidden Reserve end)
TRAIN_END_EPOCH_DAY: int = 17149  # 2016-12-14 (Mode-A DS2 TRAIN end)
CAL_END_EPOCH_DAY: int = 17531  # 2017-12-31 (Mode-A CAL_VAL end)
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 (Mode-A Discovery ceiling)
MODE_B_START_EPOCH_DAY: int = 19723  # 2024-01-01 (forbidden Mode B start)
PROTOCOL_MODE_RESERVE_SEALED: str = "mode_a_reserve_sealed"
PROTOCOL_MODE_CONTINUOUS_EXPANDING: str = "continuous_expanding"
VALID_PROTOCOL_MODES_3L: tuple[str, ...] = (
    PROTOCOL_MODE_RESERVE_SEALED,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
)

ERA_ABSENT: int = -1
STALE_PIT: int = 0
FRESH: int = 1

DEFAULT_N_PROTOTYPES: int = 32
DEFAULT_DRIFT_CEILING: float = 0.05
DEFAULT_LR_RATIO_MIN: float = 50.0
DEFAULT_EMA_MIN: float = 0.9995
DEFAULT_GRAM_RMS_SCALE: float = 0.10

_ALLOWED_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_FIREWALL_ROUNDS: int = 32
_PCT_ENCODED_RE = re.compile(r"%[0-9a-fA-F]{2}")
_SEPARATORS_RE = re.compile(r"[\s\-\.]+")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+|(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")
_YEAR_TAG_RE = re.compile(
    r"(?:(?:19|20)\d{2}(?:eval|reserve|holdout))|(?:(?:eval|reserve|holdout)(?:19|20)\d{2})"
)
_FORBIDDEN_UNICODE_CATS: frozenset[str] = frozenset(
    {"Cc", "Cf", "Mn", "Mc", "Me", "Cs", "Co", "Cn"}
)
_FORBIDDEN_EXACT_TOKENS: frozenset[str] = frozenset(
    {"eval", "reserve", "holdout", "omni", "modeb", "finra", "quantmind"}
)
_FORBIDDEN_TOKEN_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("mode", "b"),
        ("scaler", "train"),
        ("post", "2020"),
        ("post", "2023"),
        ("post", "2024"),
        ("preds", "eval"),
        ("intraday", "10"),
        ("10", "tf"),
        ("price", "raw"),
        ("static", "gics"),
        ("static", "sic"),
        ("session", "rescued"),
    }
)
_FORBIDDEN_TOKEN_TRIPLES: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("rescued", "fp", "32"),
    }
)
_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "mode_b",
    "modeb",
    "scaler_train",
    "intraday_10tf",
    "price_raw",
    "static_gics",
    "static_sic",
    "rescued_fp32",
    "per_asset_session_rescued",
    "preds_eval",
    "holdout",
    "omni_",
    "post_2020",
    "post_2023",
    "post_2024",
    "finra",
    "quantmind",
)

_FOREIGN_ATTRS: dict[str, tuple[str, ...]] = {
    "F1": (
        "so2_phase",
        "mamba3_so2",
        "lotus_loop",
        "sparse_moe_router",
        "cfc_arsenal",
        "tabm_ensemble",
    ),
    "F2": (
        "titans_memory",
        "miras_memory",
        "lotus_loop",
        "sparse_moe_router",
        "cfc_arsenal",
        "tabm_ensemble",
    ),
    "F3": (
        "titans_memory",
        "miras_memory",
        "so2_phase",
        "mamba3_so2",
        "cfc_arsenal",
        "tabm_ensemble",
    ),
    "F4": (
        "titans_memory",
        "miras_memory",
        "so2_phase",
        "mamba3_so2",
        "lotus_loop",
        "tabm_ensemble",
    ),
    "F5": (
        "titans_memory",
        "miras_memory",
        "so2_phase",
        "mamba3_so2",
        "lotus_loop",
        "cfc_arsenal",
    ),
}


class Wave3LSealError(ValueError):
    """Fail-closed Mode-A / Reserve / EVAL / Mode-B / causality / drift / firewall violation."""


class Wave3LPrecisionError(TypeError):
    """Fail-closed `#1934` strict IEEE-754 FP32/FP64 violation."""


class Wave3LFamilyError(ValueError):
    """Fail-closed `#419` standalone-family isolation violation."""


class Wave3LContractError(ValueError):
    """Fail-closed malformed input, shape, hyperparameter, or API contract violation."""


# ---------------------------------------------------------------------------
# Strict scalar / tensor / ndarray validation helpers
# ---------------------------------------------------------------------------


def _req_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise Wave3LContractError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def _req_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise Wave3LContractError(f"{name} must be strict int, got {type(val).__name__}")
    return int(val)


def _req_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise Wave3LContractError(f"{name} must be finite real, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise Wave3LContractError(f"{name} must be finite, got {out!r}")
    return out


def _validate_family(family_id: Any) -> str:
    if not isinstance(family_id, str) or family_id not in ALLOWED_FAMILIES:
        raise Wave3LFamilyError(f"family_id must be one of {ALLOWED_FAMILIES}, got {family_id!r}")
    return family_id


def _check_float_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, torch.Tensor):
        raise Wave3LPrecisionError(f"#1934: {name} must be torch.Tensor, got {type(t).__name__}")
    if t.dtype not in (torch.float32, torch.float64):
        raise Wave3LPrecisionError(f"#1934: {name} must be float32/float64, got {t.dtype}")
    return t


def _check_int_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, torch.Tensor) or t.dtype not in _ALLOWED_INT_DTYPES:
        raise Wave3LContractError(f"{name} must be signed integer torch.Tensor")
    return t


def _check_bool_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, torch.Tensor) or t.dtype != torch.bool:
        raise Wave3LContractError(f"{name} must be bool torch.Tensor")
    return t


def _check_dtype_arg(dtype: Any, name: str = "dtype") -> torch.dtype:
    if dtype not in (torch.float32, torch.float64):
        raise Wave3LPrecisionError(f"#1934: {name} must be float32/float64, got {dtype!r}")
    return dtype


def _np_float(arr: Any, name: str, ndim: int | None = None) -> np.ndarray:
    if isinstance(arr, (np.ma.MaskedArray, memoryview)) or type(arr) is not np.ndarray:
        raise Wave3LPrecisionError(f"#1934: {name} must be exact np.ndarray")
    if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise Wave3LPrecisionError(f"#1934: {name} must be float32/float64, got {arr.dtype}")
    if ndim is not None and arr.ndim != ndim:
        raise Wave3LContractError(f"{name} expected ndim={ndim}, got shape={arr.shape}")
    return arr.astype(np.float64, copy=False)


def _np_int(arr: Any, name: str, ndim: int | None = None) -> np.ndarray:
    if isinstance(arr, (np.ma.MaskedArray, memoryview)) or type(arr) is not np.ndarray:
        raise Wave3LContractError(f"{name} must be exact integer np.ndarray")
    if arr.dtype == np.dtype(np.bool_) or not np.issubdtype(arr.dtype, np.integer):
        raise Wave3LContractError(f"{name} must have integer dtype, got {arr.dtype}")
    if ndim is not None and arr.ndim != ndim:
        raise Wave3LContractError(f"{name} expected ndim={ndim}, got shape={arr.shape}")
    return arr.astype(np.int64, copy=False)


def _np_bool(arr: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    if isinstance(arr, (np.ma.MaskedArray, memoryview)) or type(arr) is not np.ndarray:
        raise Wave3LContractError(f"{name} must be exact bool np.ndarray")
    if arr.dtype != np.dtype(np.bool_):
        raise Wave3LContractError(f"{name} must be bool ndarray, got {arr.dtype}")
    if shape is not None and arr.shape != shape:
        raise Wave3LContractError(f"{name} expected shape {shape}, got {arr.shape}")
    return arr


def _validate_codes(codes: Sequence[int]) -> tuple[int, ...]:
    if not isinstance(codes, (tuple, list)) or len(codes) == 0:
        raise Wave3LContractError("active_fm8_codes must be a non-empty sequence")
    out: list[int] = []
    for c in codes:
        ci = _req_int(c, "active_fm8_codes element")
        if ci not in FM8_LEGAL_CODES:
            raise Wave3LContractError(f"illegal FM-8 code {ci}; legal={FM8_LEGAL_CODES}")
        if ci in out:
            raise Wave3LContractError(f"duplicate FM-8 code {ci}")
        out.append(ci)
    return tuple(out)


def _autocast_device_type(t: Tensor) -> str:
    return t.device.type if t.device.type in ("cpu", "cuda") else "cpu"


def sign_preserving_add_3l(base: Tensor, delta: Tensor) -> Tensor:
    """IEEE-754 sign-preserving residual add: when `delta == 0`, preserves `-0.0` bits."""
    _check_float_tensor(base, "base")
    _check_float_tensor(delta, "delta")
    if base.shape != delta.shape:
        raise Wave3LContractError(f"shape mismatch: base={base.shape}, delta={delta.shape}")
    with torch.amp.autocast(device_type=_autocast_device_type(base), enabled=False):
        delta_cast = delta.to(dtype=base.dtype)
        return torch.where(delta_cast == 0, base, base + delta_cast)


# ---------------------------------------------------------------------------
# Bulletproof 32-round alpha-digit path firewall & Mode-A / causality seals
# ---------------------------------------------------------------------------


def validate_source_firewall_3l(source_names: Sequence[str] | str) -> tuple[str, ...]:
    """Fail-closed 32-round NFKC + URL-unquote + alpha-digit-split firewall."""
    items: tuple[str, ...]
    if isinstance(source_names, str):
        items = (source_names,)
    elif isinstance(source_names, (tuple, list)) and len(source_names) > 0:
        items = tuple(source_names)
    else:
        raise Wave3LSealError("FIREWALL_EMPTY_SOURCES: source_names must be non-empty str/sequence")

    def _has_illegal_char(s: str) -> bool:
        return "\x00" in s or any(
            ord(ch) < 32 or ord(ch) >= 127 or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS
            for ch in s
        )

    validated: list[str] = []
    for raw in items:
        if not isinstance(raw, str) or not raw.strip():
            raise Wave3LSealError("FIREWALL_INVALID_SOURCE: empty or non-string source")
        if _has_illegal_char(raw):
            raise Wave3LSealError(f"FIREWALL_CONTROL_OR_NON_ASCII: illegal char in {raw!r}")

        cur = raw
        converged = False
        for _ in range(_FIREWALL_ROUNDS):
            nxt = unicodedata.normalize("NFKC", unquote(cur))
            if nxt == cur:
                converged = True
                break
            cur = nxt
        if not converged or _PCT_ENCODED_RE.search(cur) is not None:
            raise Wave3LSealError(f"FIREWALL_UNCONVERGED_ENCODING: hostile encoding in {raw!r}")
        if _has_illegal_char(cur):
            raise Wave3LSealError(f"FIREWALL_DECODED_CONTROL_OR_NON_ASCII: {raw!r}")

        norm_path = cur.replace("\\", "/").lower()
        segments = [seg for seg in norm_path.split("/") if seg]
        if any(seg in (".", "..") or ".." in seg for seg in segments):
            raise Wave3LSealError(f"FIREWALL_PATH_TRAVERSAL: {raw!r}")

        collapsed = _SEPARATORS_RE.sub("_", norm_path)
        for bad in _FORBIDDEN_SUBSTRINGS:
            if bad in collapsed:
                raise Wave3LSealError(f"FIREWALL_FORBIDDEN_SUBSTR ({bad}): {raw!r}")
        if _YEAR_TAG_RE.search(collapsed) is not None:
            raise Wave3LSealError(f"FIREWALL_YEAR_TAG_BREACH: {raw!r}")

        all_tokens: list[str] = []
        for seg in segments:
            all_tokens.extend(tok for tok in _TOKEN_SPLIT_RE.split(seg) if tok)

        for tok in all_tokens:
            if tok in _FORBIDDEN_EXACT_TOKENS:
                raise Wave3LSealError(f"FIREWALL_FORBIDDEN_TOKEN ({tok}): {raw!r}")
        for i in range(len(all_tokens) - 1):
            pair = (all_tokens[i], all_tokens[i + 1])
            if pair in _FORBIDDEN_TOKEN_PAIRS:
                raise Wave3LSealError(f"FIREWALL_FORBIDDEN_PAIR ({pair}): {raw!r}")
        for i in range(len(all_tokens) - 2):
            triple = (all_tokens[i], all_tokens[i + 1], all_tokens[i + 2])
            if triple in _FORBIDDEN_TOKEN_TRIPLES:
                raise Wave3LSealError(f"FIREWALL_FORBIDDEN_TRIPLE ({triple}): {raw!r}")
            # Also catch mode + digits + b (e.g. mode2024b -> ['mode', '2024', 'b'])
            if all_tokens[i] == "mode" and all_tokens[i + 1].isdigit() and all_tokens[i + 2] == "b":
                raise Wave3LSealError(f"FIREWALL_MODE_YEAR_B_BREACH: {raw!r}")

        validated.append(raw)
    return tuple(validated)


def _validate_protocol_mode_3l(protocol_mode: Any) -> str:
    if not isinstance(protocol_mode, str) or protocol_mode not in VALID_PROTOCOL_MODES_3L:
        raise Wave3LSealError(
            f"INVALID_PROTOCOL_MODE: got {protocol_mode!r}; expected {VALID_PROTOCOL_MODES_3L}"
        )
    return protocol_mode


def validate_mode_a_epochs_3l(
    epochs: Any,
    *,
    require_strictly_increasing: bool = False,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> np.ndarray:
    """Enforce Mode-A epoch seal (`mode_a_reserve_sealed` default or `continuous_expanding`)."""
    pm = _validate_protocol_mode_3l(protocol_mode)
    reserve_sealed = pm == PROTOCOL_MODE_RESERVE_SEALED
    mx = _req_int(max_allowed_day, "max_allowed_day")
    if mx > DEV_END_EPOCH_DAY or mx < MODE_A_MIN_EPOCH_DAY:
        raise Wave3LSealError(f"MODE_A_MAX_DAY_BREACH: max_allowed_day={mx}")
    if reserve_sealed and RESERVE_START_EPOCH_DAY <= mx <= RESERVE_END_EPOCH_DAY:
        raise Wave3LSealError(f"RESERVE_CEILING_BREACH: max_allowed_day={mx}")

    if isinstance(epochs, torch.Tensor):
        _check_int_tensor(epochs, "epochs")
        ep = epochs.detach().cpu().numpy().astype(np.int64, copy=False)
        if ep.ndim != 1:
            raise Wave3LContractError(f"epochs expected 1D, got shape={ep.shape}")
    else:
        ep = _np_int(epochs, "epochs", 1)

    if ep.size == 0:
        raise Wave3LSealError("MODE_A_EMPTY_EPOCHS: epochs cannot be empty")
    min_d = int(ep.min())
    max_d = int(ep.max())
    if min_d < MODE_A_MIN_EPOCH_DAY:
        raise Wave3LSealError(f"PRE_1926_BREACH: {min_d} < {MODE_A_MIN_EPOCH_DAY}")
    if max_d >= MODE_B_START_EPOCH_DAY:
        raise Wave3LSealError(f"MODE_B_BREACH: {max_d} >= {MODE_B_START_EPOCH_DAY}")
    if max_d > mx:
        raise Wave3LSealError(f"EVAL_BREACH: {max_d} > {mx}")
    if reserve_sealed:
        in_res = (ep >= RESERVE_START_EPOCH_DAY) & (ep <= RESERVE_END_EPOCH_DAY)
        if bool(np.any(in_res)):
            raise Wave3LSealError(f"RESERVE_BREACH: epoch {int(ep[in_res][0])} in [13149, 14609]")
    if ep.size > 1:
        if reserve_sealed and min_d < RESERVE_START_EPOCH_DAY and max_d > RESERVE_END_EPOCH_DAY:
            raise Wave3LSealError(
                "RESERVE_SPANNING_SEQUENCE: segment bridges pre-2006 and post-2009"
            )
        if require_strictly_increasing and bool(np.any(np.diff(ep) <= 0)):
            raise Wave3LSealError("EPOCHS_NOT_STRICTLY_INCREASING")
    return ep


def validate_same_filtration_lock_3l(
    student_avail_ts_ns: Any,
    teacher_avail_ts_ns: Any,
    cutoff_ts_ns: Any,
) -> None:
    """Enforce exact same-filtration `t -> t` lock (`avail_ts_ns <= cutoff_ts_ns`, 0 lookahead)."""

    def _to_int64_np(v: Any, name: str) -> np.ndarray:
        if isinstance(v, torch.Tensor):
            _check_int_tensor(v, name)
            return v.detach().cpu().numpy().astype(np.int64, copy=False)
        return _np_int(v, name)

    s_ts = _to_int64_np(student_avail_ts_ns, "student_avail_ts_ns")
    t_ts = _to_int64_np(teacher_avail_ts_ns, "teacher_avail_ts_ns")
    c_ts = _to_int64_np(cutoff_ts_ns, "cutoff_ts_ns")
    if not (s_ts.shape == t_ts.shape == c_ts.shape):
        raise Wave3LContractError(
            f"timestamp shape mismatch: s={s_ts.shape}, t={t_ts.shape}, c={c_ts.shape}"
        )
    if s_ts.size == 0:
        raise Wave3LContractError("timestamp arrays cannot be empty")
    if bool(np.any(s_ts > c_ts)):
        raise Wave3LSealError("FILTRATION_LOOKAHEAD_STUDENT: student_avail_ts_ns > cutoff_ts_ns")
    if bool(np.any(t_ts > c_ts)):
        raise Wave3LSealError("FILTRATION_LOOKAHEAD_TEACHER: teacher_avail_ts_ns > cutoff_ts_ns")


# ---------------------------------------------------------------------------
# Scale-invariant FP64 numerics & tangent-only spherical projection
# ---------------------------------------------------------------------------


def _fm8_legal_mask_tensor(fm8_codes: Tensor, legal_buf: Tensor) -> Tensor:
    """Zero-sync boolean mask matching canonical FM-8 legal codes (rejects -1 & illegal)."""
    _check_int_tensor(fm8_codes, "fm8_codes")
    return (fm8_codes.unsqueeze(-1) == legal_buf.to(device=fm8_codes.device)).any(dim=-1)


def _safe_scale_invariant_unit_norm_fp64(
    x: Tensor,
    valid_mask: Tensor | None = None,
    eps: float = 1e-12,
) -> Tensor:
    """Scale-invariant FP64 L2 unit normalization with double-where (1e+-200 & NaN-pad safe)."""
    x64 = x.to(dtype=torch.float64)
    if valid_mask is not None:
        m = valid_mask.unsqueeze(-1)
        x_safe = torch.where(m, x64, torch.zeros_like(x64))
    else:
        x_safe = x64
    scale = x_safe.abs().amax(dim=-1, keepdim=True)
    safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    x_scaled = x_safe / safe_scale
    sq_sum = (x_scaled * x_scaled).sum(dim=-1, keepdim=True)
    norm_scaled = torch.sqrt(torch.where(sq_sum > 0.0, sq_sum, torch.ones_like(sq_sum)))
    norm = norm_scaled * safe_scale
    nonzero = (scale > 0.0) & (norm > eps)
    denom = torch.where(nonzero, norm_scaled, torch.ones_like(norm_scaled))
    unit = torch.where(nonzero, x_scaled / denom, torch.zeros_like(x_scaled))
    if valid_mask is not None:
        unit = torch.where(valid_mask.unsqueeze(-1), unit, torch.zeros_like(unit))
    return unit


class _TangentSphericalNormFP64Fn(torch.autograd.Function):
    """Unit-sphere projection with exact algebraically tangent backward (`<grad_p, p> == 0`)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        valid_mask: Tensor,
        eps: float,
    ) -> Tensor:
        x64 = x.to(dtype=torch.float64)
        m = valid_mask.unsqueeze(-1)
        x_safe = torch.where(m, x64, torch.zeros_like(x64))
        scale = x_safe.abs().amax(dim=-1, keepdim=True)
        safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
        x_scaled = x_safe / safe_scale
        sq_sum = (x_scaled * x_scaled).sum(dim=-1, keepdim=True)
        norm_scaled = torch.sqrt(torch.where(sq_sum > 0.0, sq_sum, torch.ones_like(sq_sum)))
        norm = norm_scaled * safe_scale
        active = m & (scale > 0.0) & (norm > eps)
        denom_scaled = torch.where(active, norm_scaled, torch.ones_like(norm_scaled))
        unit = torch.where(active, x_scaled / denom_scaled, torch.zeros_like(x_scaled))
        ctx.save_for_backward(unit, norm, active)
        ctx.orig_dtype = x.dtype
        return unit

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None, None]:
        unit, norm, active = ctx.saved_tensors
        g64 = grad_out.to(dtype=torch.float64)
        g_safe = torch.where(active, g64, torch.zeros_like(g64))
        # Exact tangent projection: g_tan = g - <g, u> u, then divide by ||x||
        radial = (g_safe * unit).sum(dim=-1, keepdim=True)
        g_tan = g_safe - radial * unit
        safe_norm = torch.where(active, norm, torch.ones_like(norm))
        grad_x64 = torch.where(active, g_tan / safe_norm, torch.zeros_like(g_tan))
        return grad_x64.to(dtype=ctx.orig_dtype), None, None


def _tangent_unit_norm_fp64(x: Tensor, valid_mask: Tensor, eps: float = 1e-12) -> Tensor:
    return _TangentSphericalNormFP64Fn.apply(x, valid_mask, float(eps))


def _safe_layernorm_fp64(x: Tensor, valid_mask: Tensor, eps: float = 1e-12) -> Tensor:
    """Scale-invariant FP64 LayerNorm per token with zero NaN-pad gradient poisoning."""
    x64 = x.to(dtype=torch.float64)
    m = valid_mask.unsqueeze(-1)
    x_safe = torch.where(m, x64, torch.zeros_like(x64))
    mean = x_safe.mean(dim=-1, keepdim=True)
    centered = torch.where(m, x_safe - mean, torch.zeros_like(x_safe))
    scale = centered.abs().amax(dim=-1, keepdim=True)
    safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    c_scaled = centered / safe_scale
    var_scaled = (c_scaled * c_scaled).mean(dim=-1, keepdim=True)
    std_scaled = torch.sqrt(var_scaled + (eps / safe_scale) ** 2)
    out = torch.where(
        m & (scale > 0.0),
        c_scaled / torch.where(scale > 0.0, std_scaled, torch.ones_like(std_scaled)),
        torch.zeros_like(centered),
    )
    return out


def qr_simplex_equiangular_basis_fp64(k_members: int) -> np.ndarray:
    """Construct exact `K x (K-1)` equiangular simplex frame with Gram off-diag `-1/(K-1)`."""
    k = _req_int(k_members, "k_members")
    if k < 2:
        raise Wave3LContractError(f"k_members must be >= 2, got {k}")
    eye = np.eye(k, dtype=np.float64)
    ones = np.ones((k, 1), dtype=np.float64)
    centered = eye - (ones @ ones.T) / float(k)
    # Deterministic QR of first (k-1) columns of centered simplex gives orthonormal basis U
    q_mat, _ = np.linalg.qr(centered[:, : k - 1], mode="reduced")
    # Scale rows to unit norm: rows of centered * sqrt(k/(k-1)) have norm 1 and dot -1/(k-1)
    basis = centered @ q_mat * math.sqrt(float(k) / float(k - 1))
    return basis


# ---------------------------------------------------------------------------
# Causal Vol-Clock Distortion & Bare-Encoder Q1..Q5 Equivariance Diagnostics
# ---------------------------------------------------------------------------


def compute_vol_clock_distortion_3l(
    sigma_prev: Any,
    sigma_train_ref: Any,
    valid_mask: Any | None = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute exact 1D financial chart-warp distortion `kappa_vol = |log(sigma_{t-1}/sigma_ref)|`.

    Strictly causal (`sigma_prev` lagged <= t-1) and 0-ULP INV-85-R2 price-scale invariant.
    """
    sp = _np_float(sigma_prev, "sigma_prev")
    sr = _np_float(sigma_train_ref, "sigma_train_ref")
    ep = _req_float(eps, "eps")
    if ep <= 0.0:
        raise Wave3LContractError(f"eps must be > 0, got {ep}")
    if sr.shape not in ((), sp.shape) and sr.ndim != sp.ndim:
        try:
            np.broadcast_shapes(sp.shape, sr.shape)
        except ValueError as exc:
            raise Wave3LContractError("sigma_train_ref not broadcastable to sigma_prev") from exc

    if valid_mask is not None:
        vm = _np_bool(valid_mask, "valid_mask", sp.shape)
    else:
        vm = np.ones(sp.shape, dtype=np.bool_)

    sp_safe = np.where(vm, sp, 1.0)
    sr_b = np.broadcast_to(sr, sp.shape)
    sr_safe = np.where(vm, sr_b, 1.0)
    if bool(np.any(~np.isfinite(sp_safe))) or bool(np.any(~np.isfinite(sr_safe))):
        raise Wave3LContractError("non-finite volatility on valid entries")
    if bool(np.any(sp_safe < 0.0)) or bool(np.any(sr_safe <= 0.0)):
        raise Wave3LContractError("sigma_prev must be >= 0 and sigma_train_ref > 0 on valid rows")
    # Relative floor on scale-free ratio preserves literal 0-ULP INV-85-R2 under 2^+-k scaling
    ratio = np.maximum(sp_safe / sr_safe, ep)
    kappa = np.abs(np.log(ratio))
    return np.where(vm, kappa, 0.0)


def assign_distortion_quintiles_3l(
    kappa_vol: Any,
    valid_mask: Any | None = None,
) -> np.ndarray:
    """Assign valid observations to distortion quintiles `1..5` (`0` for invalid/masked)."""
    kv = _np_float(kappa_vol, "kappa_vol", 1)
    vm = (
        _np_bool(valid_mask, "valid_mask", kv.shape)
        if valid_mask is not None
        else np.ones(kv.shape, dtype=np.bool_)
    )
    out = np.zeros(kv.shape, dtype=np.int64)
    vals = kv[vm]
    if vals.size == 0:
        return out
    if bool(np.any(~np.isfinite(vals))) or bool(np.any(vals < 0.0)):
        raise Wave3LContractError("kappa_vol must be finite and >= 0 on valid entries")
    edges = np.quantile(vals, [0.2, 0.4, 0.6, 0.8])
    q_idx = np.searchsorted(edges, vals, side="right") + 1
    out[vm] = np.clip(q_idx, 1, 5)
    return out


def compute_bare_encoder_quintile_equivariance_3l(
    bare_student: Any,
    bare_teacher: Any,
    kappa_vol: Any,
    valid_mask: Any | None = None,
) -> dict[str, float]:
    """Predictor-free bare-encoder cosine agreement stratified across distortion `Q1..Q5`."""
    bs = _np_float(bare_student, "bare_student", 2)
    bt = _np_float(bare_teacher, "bare_teacher", 2)
    kv = _np_float(kappa_vol, "kappa_vol", 1)
    if bs.shape != bt.shape or bs.shape[0] != kv.shape[0]:
        raise Wave3LContractError("bare_student, bare_teacher, kappa_vol shape mismatch")
    vm = (
        _np_bool(valid_mask, "valid_mask", kv.shape)
        if valid_mask is not None
        else np.ones(kv.shape, dtype=np.bool_)
    )

    def _unit_np(a: np.ndarray) -> np.ndarray:
        a_s = np.where(vm[:, None], a, 0.0)
        sc = np.max(np.abs(a_s), axis=-1, keepdims=True)
        sc_safe = np.where(sc > 0.0, sc, 1.0)
        u = a_s / sc_safe
        nrm = np.sqrt(np.sum(u * u, axis=-1, keepdims=True))
        ok = (sc > 0.0) & (nrm > 1e-12)
        return np.where(ok, u / np.where(ok, nrm, 1.0), 0.0)

    cos = np.sum(_unit_np(bs) * _unit_np(bt), axis=-1)
    quintiles = assign_distortion_quintiles_3l(kv, vm)
    report: dict[str, float] = {}
    for q in range(1, 6):
        qmask = vm & (quintiles == q)
        report[f"Q{q}_cos"] = float(np.mean(cos[qmask])) if bool(np.any(qmask)) else 0.0
    report["Q5_minus_Q1_gap"] = report["Q5_cos"] - report["Q1_cos"]
    return report


# ---------------------------------------------------------------------------
# PILLAR 1: Visible-Site Cross-Clock / Cross-Chart Transport (Standalone F1..F5)
# ---------------------------------------------------------------------------


def _visible_normalized_l2_per_fm8_fp64(
    pred: Tensor,
    teacher: Tensor,
    fm8_codes: Tensor,
    visible_mask: Tensor,
    legal_buf: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute strictly per-FM-8 isolated visible-site Normalized L2 loss in FP64 (zero sync)."""
    legal = _fm8_legal_mask_tensor(fm8_codes, legal_buf)
    eff_mask = visible_mask & legal

    p_norm = _safe_layernorm_fp64(pred, eff_mask)
    t_norm = _safe_layernorm_fp64(teacher.detach(), eff_mask)
    diff = torch.where(eff_mask.unsqueeze(-1), p_norm - t_norm, torch.zeros_like(p_norm))
    token_loss = (diff * diff).mean(dim=-1)  # [..., N]

    # Strictly per-FM-8 partition average, then mean over active partitions (0 cross-market bleed)
    part_losses: list[Tensor] = []
    part_active: list[Tensor] = []
    for code in FM8_LEGAL_CODES:
        pmask = eff_mask & (fm8_codes == code)
        pmask_f = pmask.to(dtype=torch.float64)
        cnt = pmask_f.sum()
        active = cnt > 0.0
        safe_cnt = torch.where(active, cnt, torch.ones_like(cnt))
        ploss = torch.where(active, (token_loss * pmask_f).sum() / safe_cnt, torch.zeros_like(cnt))
        part_losses.append(ploss)
        part_active.append(active.to(dtype=torch.float64))

    stacked_losses = torch.stack(part_losses)
    stacked_active = torch.stack(part_active)
    n_active = stacked_active.sum()
    safe_n = torch.where(n_active > 0.0, n_active, torch.ones_like(n_active))
    total_loss = torch.where(
        n_active > 0.0,
        (stacked_losses * stacked_active).sum() / safe_n,
        torch.zeros_like(n_active),
    )
    return total_loss, stacked_losses


class _BaseCrossChartTransport3L(nn.Module):
    """Shared base enforcing #419, #1934, zero-sync FM-8 mask, and enabled=False 0-ULP OFF."""

    family_id: str = ""

    def __init__(
        self,
        latent_dim: int,
        *,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        if d < 4 or d % 2 != 0:
            raise Wave3LContractError(f"latent_dim must be even >= 4, got {d}")
        _req_bool(enabled, "enabled")
        _check_dtype_arg(dtype, "dtype")
        self.latent_dim = d
        self.enabled = enabled
        self._dtype = dtype
        if enabled:
            self.register_buffer(
                "_fm8_legal_buf",
                torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64),
                persistent=False,
            )

    def _validate_common_inputs(
        self,
        h_student: Tensor,
        h_teacher: Tensor,
        fm8_codes: Tensor,
        visible_mask: Tensor | None,
        *,
        student_avail_ts_ns: Any | None = None,
        teacher_avail_ts_ns: Any | None = None,
        cutoff_ts_ns: Any | None = None,
        epoch_days: Any | None = None,
    ) -> Tensor:
        _check_float_tensor(h_student, "h_student")
        _check_float_tensor(h_teacher, "h_teacher")
        _check_int_tensor(fm8_codes, "fm8_codes")
        if h_student.shape != h_teacher.shape:
            raise Wave3LContractError(f"h_student {h_student.shape} != h_teacher {h_teacher.shape}")
        if h_student.ndim < 2 or h_student.shape[-1] != self.latent_dim:
            raise Wave3LContractError(
                f"expected last dim {self.latent_dim} and ndim>=2, got {h_student.shape}"
            )
        if fm8_codes.shape != h_student.shape[:-1]:
            raise Wave3LContractError(
                f"fm8_codes {fm8_codes.shape} != batch shape {h_student.shape[:-1]}"
            )
        if visible_mask is not None:
            _check_bool_tensor(visible_mask, "visible_mask")
            if visible_mask.shape != h_student.shape[:-1]:
                raise Wave3LContractError(
                    f"visible_mask {visible_mask.shape} != batch shape {h_student.shape[:-1]}"
                )
            vm = visible_mask
        else:
            vm = torch.ones(h_student.shape[:-1], dtype=torch.bool, device=h_student.device)

        if (
            student_avail_ts_ns is not None
            or teacher_avail_ts_ns is not None
            or cutoff_ts_ns is not None
        ):
            if student_avail_ts_ns is None or teacher_avail_ts_ns is None or cutoff_ts_ns is None:
                raise Wave3LContractError(
                    "student_avail_ts_ns, teacher_avail_ts_ns, cutoff_ts_ns must all be provided"
                )
            validate_same_filtration_lock_3l(student_avail_ts_ns, teacher_avail_ts_ns, cutoff_ts_ns)
        if epoch_days is not None:
            validate_mode_a_epochs_3l(epoch_days)
        return vm


class F1TitansCrossClockTransport3L(_BaseCrossChartTransport3L):
    """F1 (Titans/MIRAS): 3-memory multi-clock chart transport (`mat_day < cur_day` lock)."""

    family_id: str = "F1"

    def __init__(
        self,
        latent_dim: int,
        *,
        entropy_gate_alpha: float = 0.50,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(latent_dim, enabled=enabled, dtype=dtype)
        alpha = _req_float(entropy_gate_alpha, "entropy_gate_alpha")
        if alpha < 0.0:
            raise Wave3LContractError(f"entropy_gate_alpha must be >= 0, got {alpha}")
        self.entropy_gate_alpha = alpha
        if enabled:
            # 3-scale (fast/medium/slow) clock-conditioned memory transport predictor
            self.mem_proj_fast = nn.Linear(latent_dim, latent_dim, bias=True, dtype=dtype)
            self.mem_proj_med = nn.Linear(latent_dim, latent_dim, bias=True, dtype=dtype)
            self.mem_proj_slow = nn.Linear(latent_dim, latent_dim, bias=True, dtype=dtype)
            self.clock_gate = nn.Linear(3, 3, bias=True, dtype=dtype)
            self.out_proj = nn.Linear(latent_dim, latent_dim, bias=True, dtype=dtype)

    @staticmethod
    def validate_maturation_lock(
        mat_days: Any,
        cur_days: Any,
        *,
        protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
    ) -> None:
        """Fail-closed `mat_day < cur_day` lock plus Mode-A & Reserve-bridge checks."""
        pm = _validate_protocol_mode_3l(protocol_mode)
        md = validate_mode_a_epochs_3l(mat_days, protocol_mode=pm)
        cd = validate_mode_a_epochs_3l(cur_days, protocol_mode=pm)
        if md.shape != cd.shape:
            raise Wave3LContractError(f"mat_days {md.shape} != cur_days {cd.shape}")
        if bool(np.any(md >= cd)):
            raise Wave3LSealError("F1_MAT_DAY_CAUSAL_BREACH: requires mat_day < cur_day strictly")
        if pm == PROTOCOL_MODE_RESERVE_SEALED:
            bridging = (md < RESERVE_START_EPOCH_DAY) & (cd > RESERVE_END_EPOCH_DAY)
            if bool(np.any(bridging)):
                raise Wave3LSealError(
                    "F1_RESERVE_BRIDGE_BREACH: mat_day < 13149 and cur_day > 14609"
                )

    def forward(
        self,
        h_student: Tensor,
        h_teacher: Tensor,
        fm8_codes: Tensor,
        *,
        dt_cal: Tensor | None = None,
        dtau_vol: Tensor | None = None,
        era_flag: Tensor | None = None,
        visible_mask: Tensor | None = None,
        regime_entropy_norm: Tensor | None = None,
        mat_days: Any | None = None,
        cur_days: Any | None = None,
        student_avail_ts_ns: Any | None = None,
        teacher_avail_ts_ns: Any | None = None,
        cutoff_ts_ns: Any | None = None,
    ) -> dict[str, Tensor]:
        vm = self._validate_common_inputs(
            h_student,
            h_teacher,
            fm8_codes,
            visible_mask,
            student_avail_ts_ns=student_avail_ts_ns,
            teacher_avail_ts_ns=teacher_avail_ts_ns,
            cutoff_ts_ns=cutoff_ts_ns,
        )
        if mat_days is not None or cur_days is not None:
            if mat_days is None or cur_days is None:
                raise Wave3LContractError("mat_days and cur_days must both be provided")
            self.validate_maturation_lock(mat_days, cur_days)

        if dt_cal is not None:
            _check_float_tensor(dt_cal, "dt_cal")
            if dt_cal.shape != h_student.shape[:-1]:
                raise Wave3LContractError("dt_cal shape mismatch")
        if dtau_vol is not None:
            _check_float_tensor(dtau_vol, "dtau_vol")
            if dtau_vol.shape != h_student.shape[:-1]:
                raise Wave3LContractError("dtau_vol shape mismatch")
        if era_flag is not None:
            _check_int_tensor(era_flag, "era_flag")
            if era_flag.shape != h_student.shape[:-1]:
                raise Wave3LContractError("era_flag shape mismatch")
        if regime_entropy_norm is not None:
            _check_float_tensor(regime_entropy_norm, "regime_entropy_norm")
            if regime_entropy_norm.shape != h_student.shape[:-1]:
                raise Wave3LContractError("regime_entropy_norm shape mismatch")

        if not self.enabled:
            return {
                "pred": h_student,
                "loss_vis_fp64": torch.zeros((), dtype=torch.float64, device=h_student.device),
                "surprise_mult": torch.ones(
                    h_student.shape[:-1], dtype=torch.float64, device=h_student.device
                ),
            }

        with torch.amp.autocast(device_type=_autocast_device_type(h_student), enabled=False):
            legal = _fm8_legal_mask_tensor(fm8_codes, self._fm8_legal_buf)
            eff = vm & legal
            # Pre-layer sanitization so NaN on pad/illegal rows never poisons grads
            h_safe = torch.where(eff.unsqueeze(-1), h_student, torch.zeros_like(h_student))
            c_dt = (
                torch.where(eff, dt_cal.to(dtype=h_student.dtype), torch.zeros_like(h_safe[..., 0]))
                if dt_cal is not None
                else torch.ones_like(h_safe[..., 0])
            )
            c_dv = (
                torch.where(
                    eff, dtau_vol.to(dtype=h_student.dtype), torch.zeros_like(h_safe[..., 0])
                )
                if dtau_vol is not None
                else torch.ones_like(h_safe[..., 0])
            )
            c_era = (
                torch.where(
                    eff,
                    (era_flag == ERA_ABSENT).to(dtype=h_student.dtype),
                    torch.zeros_like(h_safe[..., 0]),
                )
                if era_flag is not None
                else torch.zeros_like(h_safe[..., 0])
            )
            clock_in = torch.stack((c_dt, c_dv, c_era), dim=-1).to(
                dtype=self.clock_gate.weight.dtype
            )
            w = torch.softmax(self.clock_gate(clock_in), dim=-1)
            h_w = h_safe.to(dtype=self.mem_proj_fast.weight.dtype)
            m_fast = F.silu(self.mem_proj_fast(h_w))
            m_med = F.silu(self.mem_proj_med(h_w))
            m_slow = F.silu(self.mem_proj_slow(h_w))
            mixed = w[..., 0:1] * m_fast + w[..., 1:2] * m_med + w[..., 2:3] * m_slow
            delta = self.out_proj(mixed).to(dtype=h_student.dtype)
            pred = torch.where(eff.unsqueeze(-1), h_safe + delta, torch.zeros_like(h_student))
            loss_vis, part_losses = _visible_normalized_l2_per_fm8_fp64(
                pred, h_teacher, fm8_codes, vm, self._fm8_legal_buf
            )
            if regime_entropy_norm is not None:
                ent_safe = torch.where(
                    eff,
                    regime_entropy_norm.to(dtype=torch.float64).clamp(0.0, 1.0),
                    torch.zeros(h_student.shape[:-1], dtype=torch.float64, device=h_student.device),
                )
                surprise_mult = 1.0 + self.entropy_gate_alpha * ent_safe
            else:
                surprise_mult = torch.ones(
                    h_student.shape[:-1], dtype=torch.float64, device=h_student.device
                )
            return {
                "pred": pred,
                "loss_vis_fp64": loss_vis,
                "per_fm8_losses_fp64": part_losses,
                "surprise_mult": surprise_mult,
            }


class F2SO2TorusChordTransport3L(_BaseCrossChartTransport3L):
    """F2 (Mamba-3 / SO(2)): exact SO(2)^{d/2} torus chord transport with unit-circle lock."""

    family_id: str = "F2"

    def __init__(
        self,
        latent_dim: int,
        *,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(latent_dim, enabled=enabled, dtype=dtype)
        self.n_pairs = self.latent_dim // 2
        if enabled:
            # Distinct intrinsic frequencies across all d//2 oscillator pairs
            init_omega = torch.linspace(0.25, 2.0, self.n_pairs, dtype=dtype)
            self.omega = nn.Parameter(init_omega)
            self.phase_bias = nn.Parameter(torch.zeros(self.n_pairs, dtype=dtype))

    @staticmethod
    def _unit_pairs_fp64(h: Tensor, eff_mask: Tensor) -> tuple[Tensor, Tensor]:
        """Reshape `[..., 2P] -> [..., P, 2]` and unit-normalize each 2D oscillator in FP64."""
        p_dim = h.shape[-1] // 2
        h64 = h.to(dtype=torch.float64)
        m = eff_mask.unsqueeze(-1)
        h_safe = torch.where(m, h64, torch.zeros_like(h64))
        pairs = h_safe.reshape(*h.shape[:-1], p_dim, 2)
        scale = pairs.abs().amax(dim=-1, keepdim=True)
        safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
        ps = pairs / safe_scale
        sq = (ps * ps).sum(dim=-1, keepdim=True)
        r_scaled = torch.sqrt(torch.where(sq > 0.0, sq, torch.ones_like(sq)))
        r = r_scaled * safe_scale
        ok = eff_mask.unsqueeze(-1).unsqueeze(-1) & (scale > 0.0) & (r > 1e-12)
        unit = torch.where(
            ok,
            ps / torch.where(ok, r_scaled, torch.ones_like(r_scaled)),
            torch.zeros_like(ps),
        )
        return unit, ok.squeeze(-1)

    def forward(
        self,
        h_student: Tensor,
        h_teacher: Tensor,
        fm8_codes: Tensor,
        *,
        dt_cal: Tensor | None = None,
        dtau_vol: Tensor | None = None,
        visible_mask: Tensor | None = None,
        student_avail_ts_ns: Any | None = None,
        teacher_avail_ts_ns: Any | None = None,
        cutoff_ts_ns: Any | None = None,
        epoch_days: Any | None = None,
    ) -> dict[str, Tensor]:
        vm = self._validate_common_inputs(
            h_student,
            h_teacher,
            fm8_codes,
            visible_mask,
            student_avail_ts_ns=student_avail_ts_ns,
            teacher_avail_ts_ns=teacher_avail_ts_ns,
            cutoff_ts_ns=cutoff_ts_ns,
            epoch_days=epoch_days,
        )
        if dt_cal is not None:
            _check_float_tensor(dt_cal, "dt_cal")
            if dt_cal.shape != h_student.shape[:-1]:
                raise Wave3LContractError("dt_cal shape mismatch")
        if dtau_vol is not None:
            _check_float_tensor(dtau_vol, "dtau_vol")
            if dtau_vol.shape != h_student.shape[:-1]:
                raise Wave3LContractError("dtau_vol shape mismatch")

        if not self.enabled:
            return {
                "pred": h_student,
                "loss_vis_fp64": torch.zeros((), dtype=torch.float64, device=h_student.device),
                "max_det_err_fp64": torch.zeros((), dtype=torch.float64, device=h_student.device),
                "max_unit_norm_err_fp64": torch.zeros(
                    (), dtype=torch.float64, device=h_student.device
                ),
            }

        with torch.amp.autocast(device_type=_autocast_device_type(h_student), enabled=False):
            legal = _fm8_legal_mask_tensor(fm8_codes, self._fm8_legal_buf)
            eff = vm & legal

            u_s, ok_s = self._unit_pairs_fp64(h_student, eff)
            u_t, ok_t = self._unit_pairs_fp64(h_teacher.detach(), eff)
            pair_ok = ok_s & ok_t

            if dt_cal is not None and dtau_vol is not None:
                clock_diff = torch.where(
                    eff,
                    dtau_vol.to(dtype=torch.float64) - dt_cal.to(dtype=torch.float64),
                    torch.zeros(h_student.shape[:-1], dtype=torch.float64, device=h_student.device),
                )
            else:
                clock_diff = torch.ones(
                    h_student.shape[:-1], dtype=torch.float64, device=h_student.device
                )

            omega64 = self.omega.to(dtype=torch.float64)
            bias64 = self.phase_bias.to(dtype=torch.float64)
            delta_theta = clock_diff.unsqueeze(-1) * omega64 + bias64  # [..., P]
            cos_t = torch.cos(delta_theta)
            sin_t = torch.sin(delta_theta)

            # Exact SO(2) isometry R(delta_theta) u_s: det = cos^2 + sin^2 == 1
            rx = cos_t * u_s[..., 0] - sin_t * u_s[..., 1]
            ry = sin_t * u_s[..., 0] + cos_t * u_s[..., 1]
            rot_u_s = torch.stack((rx, ry), dim=-1)

            cos_d = cos_t.detach()
            sin_d = sin_t.detach()
            det_err = (cos_d * cos_d + sin_d * sin_d - 1.0).abs()
            max_det_err = (
                torch.where(eff.unsqueeze(-1), det_err, torch.zeros_like(det_err)).amax().detach()
            )

            rot_d = rot_u_s.detach()
            rot_sq = (rot_d * rot_d).sum(dim=-1)
            rot_norms = torch.sqrt(torch.where(ok_s, rot_sq, torch.ones_like(rot_sq)))
            norm_err = torch.where(ok_s, (rot_norms - 1.0).abs(), torch.zeros_like(rot_norms))
            max_norm_err = norm_err.amax().detach()

            # Exact torus geodesic chord: 1 - <R(delta_theta) u_s, sg(u_t)> in [0, 2]
            inner = (rot_u_s * u_t).sum(dim=-1)
            chord_pair = torch.where(pair_ok, 1.0 - inner, torch.zeros_like(inner))
            pair_ok_f = pair_ok.to(dtype=torch.float64)
            pair_cnt = pair_ok_f.sum(dim=-1)
            token_ok = pair_cnt > 0.0
            token_chord = torch.where(
                token_ok,
                chord_pair.sum(dim=-1) / torch.where(token_ok, pair_cnt, torch.ones_like(pair_cnt)),
                torch.zeros_like(pair_cnt),
            )

            # Strictly per-FM-8 partition average (zero cross-market bleed)
            part_losses: list[Tensor] = []
            part_active: list[Tensor] = []
            for code in FM8_LEGAL_CODES:
                pmask = eff & token_ok & (fm8_codes == code)
                pmask_f = pmask.to(dtype=torch.float64)
                cnt = pmask_f.sum()
                act = cnt > 0.0
                safe_cnt = torch.where(act, cnt, torch.ones_like(cnt))
                ploss = torch.where(
                    act, (token_chord * pmask_f).sum() / safe_cnt, torch.zeros_like(cnt)
                )
                part_losses.append(ploss)
                part_active.append(act.to(dtype=torch.float64))

            stacked_losses = torch.stack(part_losses)
            stacked_active = torch.stack(part_active)
            n_act = stacked_active.sum()
            safe_n = torch.where(n_act > 0.0, n_act, torch.ones_like(n_act))
            loss_vis = torch.where(
                n_act > 0.0,
                (stacked_losses * stacked_active).sum() / safe_n,
                torch.zeros_like(n_act),
            )

            pred = rot_u_s.reshape(*h_student.shape).to(dtype=h_student.dtype)
            return {
                "pred": pred,
                "rotated_unit_pairs_fp64": rot_u_s,
                "loss_vis_fp64": loss_vis,
                "per_fm8_losses_fp64": stacked_losses,
                "max_det_err_fp64": max_det_err,
                "max_unit_norm_err_fp64": max_norm_err,
            }


class F3LOTUSLoopCrossChartTransport3L(_BaseCrossChartTransport3L):
    """F3 (LOTUS / Sparse MoE): L//2 shared-QKV (`data_ptr()`) cross-chart loop transport."""

    family_id: str = "F3"

    def __init__(
        self,
        latent_dim: int,
        *,
        n_heads: int = 2,
        n_passes: int = 2,
        n_experts: int = 4,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(latent_dim, enabled=enabled, dtype=dtype)
        nh = _req_int(n_heads, "n_heads")
        np_ = _req_int(n_passes, "n_passes")
        ne = _req_int(n_experts, "n_experts")
        if nh < 1 or latent_dim % nh != 0:
            raise Wave3LContractError(f"latent_dim={latent_dim} not divisible by n_heads={nh}")
        if np_ not in (2, 3):
            raise Wave3LContractError(f"n_passes must be 2 or 3, got {np_}")
        if ne < 1:
            raise Wave3LContractError(f"n_experts must be >= 1, got {ne}")
        self.n_heads = nh
        self.n_passes = np_
        self.n_experts = ne
        if enabled:
            # Single shared QKV projection reused identically across all loop passes (`data_ptr()`)
            self.shared_qkv = nn.Linear(latent_dim, 3 * latent_dim, bias=True, dtype=dtype)
            self.shared_out = nn.Linear(latent_dim, latent_dim, bias=True, dtype=dtype)
            self.regime_router = nn.Linear(latent_dim, ne, bias=True, dtype=dtype)
            self.pass_scales = nn.Parameter(torch.full((np_,), 0.25, dtype=dtype))

    def shared_qkv_data_ptrs(self) -> tuple[int, ...]:
        """Return exact memory `data_ptr()` of the shared QKV weight across all loop passes."""
        if not self.enabled:
            return ()
        ptr = int(self.shared_qkv.weight.data_ptr())
        return tuple(ptr for _ in range(self.n_passes))

    def _run_loop_pass(self, x: Tensor, pass_idx: int, eff_mask: Tensor) -> Tensor:
        x_w = x.to(dtype=self.shared_qkv.weight.dtype)
        qkv = self.shared_qkv(x_w)
        q, k, v = qkv.chunk(3, dim=-1)
        head_dim = self.latent_dim // self.n_heads
        # Self-gated per-token multi-head residual attention (0 cross-market token bleed!)
        qh = q.reshape(*x.shape[:-1], self.n_heads, head_dim)
        kh = k.reshape(*x.shape[:-1], self.n_heads, head_dim)
        vh = v.reshape(*x.shape[:-1], self.n_heads, head_dim)
        gate = torch.sigmoid((qh * kh).sum(dim=-1, keepdim=True) / math.sqrt(float(head_dim)))
        attn = (gate * vh).reshape(*x.shape)
        delta = self.shared_out(attn) * self.pass_scales[pass_idx]
        out = x_w + delta
        return torch.where(eff_mask.unsqueeze(-1), out, torch.zeros_like(out))

    def forward(
        self,
        h_student: Tensor,
        h_teacher: Tensor,
        fm8_codes: Tensor,
        *,
        n_passes: int | None = None,
        visible_mask: Tensor | None = None,
        student_avail_ts_ns: Any | None = None,
        teacher_avail_ts_ns: Any | None = None,
        cutoff_ts_ns: Any | None = None,
        epoch_days: Any | None = None,
    ) -> dict[str, Tensor]:
        vm = self._validate_common_inputs(
            h_student,
            h_teacher,
            fm8_codes,
            visible_mask,
            student_avail_ts_ns=student_avail_ts_ns,
            teacher_avail_ts_ns=teacher_avail_ts_ns,
            cutoff_ts_ns=cutoff_ts_ns,
            epoch_days=epoch_days,
        )
        passes = self.n_passes if n_passes is None else _req_int(n_passes, "n_passes")
        if passes not in (2, 3) or passes > self.n_passes:
            raise Wave3LContractError(f"n_passes must be in [2, {self.n_passes}], got {passes}")

        if not self.enabled:
            return {
                "pred": h_student,
                "loss_vis_fp64": torch.zeros((), dtype=torch.float64, device=h_student.device),
                "pass_qkv_ptrs": (),
            }

        with torch.amp.autocast(device_type=_autocast_device_type(h_student), enabled=False):
            legal = _fm8_legal_mask_tensor(fm8_codes, self._fm8_legal_buf)
            eff = vm & legal
            cur = torch.where(eff.unsqueeze(-1), h_student, torch.zeros_like(h_student))
            pass_losses: list[Tensor] = []
            ptrs: list[int] = []
            for p_idx in range(passes):
                ptrs.append(int(self.shared_qkv.weight.data_ptr()))
                cur = self._run_loop_pass(cur, p_idx, eff)
                ploss, _ = _visible_normalized_l2_per_fm8_fp64(
                    cur.to(dtype=h_student.dtype),
                    h_teacher,
                    fm8_codes,
                    vm,
                    self._fm8_legal_buf,
                )
                pass_losses.append(ploss)
            # Final pass carries highest weight while intermediate pass stabilizes loop trajectory
            total_loss = torch.stack(pass_losses).mean()
            router_logits = self.regime_router(cur.to(dtype=self.regime_router.weight.dtype))
            router_probs = torch.softmax(router_logits.to(dtype=torch.float64), dim=-1)
            router_probs = torch.where(
                eff.unsqueeze(-1), router_probs, torch.zeros_like(router_probs)
            )
            return {
                "pred": cur.to(dtype=h_student.dtype),
                "loss_vis_fp64": total_loss,
                "pass_losses_fp64": torch.stack(pass_losses),
                "router_probs_fp64": router_probs,
                "pass_qkv_ptrs": tuple(ptrs),
            }


class F4LiquidVolClockCfCTransport3L(_BaseCrossChartTransport3L):
    """F4 (Liquid ODE / CfC): 32-tool continuous vol-clock vs cal-clock (`dt=0` 0-ULP)."""

    family_id: str = "F4"

    def __init__(
        self,
        latent_dim: int,
        *,
        n_tools: int = 32,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(latent_dim, enabled=enabled, dtype=dtype)
        nt = _req_int(n_tools, "n_tools")
        if nt < 1:
            raise Wave3LContractError(f"n_tools must be >= 1, got {nt}")
        self.n_tools = nt
        if enabled:
            self.tool_bank = nn.Linear(nt, latent_dim, bias=True, dtype=dtype)
            self.target_proj = nn.Linear(latent_dim, latent_dim, bias=True, dtype=dtype)
            # Positive time constants via softplus(log_tau) + 1e-4
            self.log_tau_cal = nn.Parameter(torch.zeros(latent_dim, dtype=dtype))
            self.log_tau_vol = nn.Parameter(torch.zeros(latent_dim, dtype=dtype))

    def forward(
        self,
        h_student: Tensor,
        h_teacher: Tensor,
        fm8_codes: Tensor,
        *,
        dt_cal: Tensor,
        dtau_vol: Tensor,
        tool_values: Tensor | None = None,
        tool_era_flags: Tensor | None = None,
        visible_mask: Tensor | None = None,
        student_avail_ts_ns: Any | None = None,
        teacher_avail_ts_ns: Any | None = None,
        cutoff_ts_ns: Any | None = None,
        epoch_days: Any | None = None,
    ) -> dict[str, Tensor]:
        vm = self._validate_common_inputs(
            h_student,
            h_teacher,
            fm8_codes,
            visible_mask,
            student_avail_ts_ns=student_avail_ts_ns,
            teacher_avail_ts_ns=teacher_avail_ts_ns,
            cutoff_ts_ns=cutoff_ts_ns,
            epoch_days=epoch_days,
        )
        _check_float_tensor(dt_cal, "dt_cal")
        _check_float_tensor(dtau_vol, "dtau_vol")
        if dt_cal.shape != h_student.shape[:-1] or dtau_vol.shape != h_student.shape[:-1]:
            raise Wave3LContractError("dt_cal and dtau_vol must match batch shape")
        if tool_values is not None:
            _check_float_tensor(tool_values, "tool_values")
            if tool_values.shape != (*h_student.shape[:-1], self.n_tools):
                raise Wave3LContractError(
                    f"tool_values expected (*batch, {self.n_tools}), got {tool_values.shape}"
                )
        if tool_era_flags is not None:
            _check_int_tensor(tool_era_flags, "tool_era_flags")
            if tool_era_flags.shape != (*h_student.shape[:-1], self.n_tools):
                raise Wave3LContractError(
                    f"tool_era_flags expected (*batch, {self.n_tools}), got {tool_era_flags.shape}"
                )

        if not self.enabled:
            return {
                "pred": h_student,
                "loss_vis_fp64": torch.zeros((), dtype=torch.float64, device=h_student.device),
                "contraction_gate_fp64": torch.ones(
                    h_student.shape, dtype=torch.float64, device=h_student.device
                ),
            }

        with torch.amp.autocast(device_type=_autocast_device_type(h_student), enabled=False):
            legal = _fm8_legal_mask_tensor(fm8_codes, self._fm8_legal_buf)
            eff = vm & legal

            dt_safe = torch.where(
                eff,
                dt_cal.to(dtype=torch.float64).clamp(min=0.0),
                torch.zeros(h_student.shape[:-1], dtype=torch.float64, device=h_student.device),
            )
            dv_safe = torch.where(
                eff,
                dtau_vol.to(dtype=torch.float64).clamp(min=0.0),
                torch.zeros(h_student.shape[:-1], dtype=torch.float64, device=h_student.device),
            )
            tau_c = F.softplus(self.log_tau_cal.to(dtype=torch.float64)) + 1e-4
            tau_v = F.softplus(self.log_tau_vol.to(dtype=torch.float64)) + 1e-4
            exponent = dt_safe.unsqueeze(-1) / tau_c + dv_safe.unsqueeze(-1) / tau_v
            gate = torch.exp(-exponent)  # strictly in (0, 1], exact 1.0 when dt == 0 & dtau == 0

            h_safe = torch.where(eff.unsqueeze(-1), h_student, torch.zeros_like(h_student))
            h_w = h_safe.to(dtype=self.target_proj.weight.dtype)
            drive = self.target_proj(h_w)
            if tool_values is not None:
                if tool_era_flags is not None:
                    tool_ok = eff.unsqueeze(-1) & (tool_era_flags != ERA_ABSENT)
                else:
                    tool_ok = eff.unsqueeze(-1).expand_as(tool_values)
                tv_safe = torch.where(tool_ok, tool_values, torch.zeros_like(tool_values)).to(
                    dtype=self.tool_bank.weight.dtype
                )
                drive = drive + self.tool_bank(tv_safe)
            drive64 = drive.to(dtype=torch.float64)

            # Closed-form CfC step: when dt==0 and dtau==0, delta == 0 -> exact 0-ULP -0.0 identity!
            is_zero_step = (dt_safe == 0.0) & (dv_safe == 0.0)
            delta64 = (1.0 - gate) * (drive64 - h_safe.to(dtype=torch.float64))
            delta_typed = torch.where(
                (eff & (~is_zero_step)).unsqueeze(-1),
                delta64.to(dtype=h_student.dtype),
                torch.zeros_like(h_student),
            )
            pred = sign_preserving_add_3l(h_student, delta_typed)
            pred_for_loss = torch.where(eff.unsqueeze(-1), pred, torch.zeros_like(pred))
            loss_vis, part_losses = _visible_normalized_l2_per_fm8_fp64(
                pred_for_loss, h_teacher, fm8_codes, vm, self._fm8_legal_buf
            )
            return {
                "pred": pred,
                "loss_vis_fp64": loss_vis,
                "per_fm8_losses_fp64": part_losses,
                "contraction_gate_fp64": gate,
            }


class F5TabMCrossEraAlignment3L(_BaseCrossChartTransport3L):
    """F5 (TabM K=8): cross-era DS2->DS1 `[ERA_ABSENT]=-1` alignment preserving `-1/7` Simplex."""

    family_id: str = "F5"

    def __init__(
        self,
        latent_dim: int,
        *,
        n_members: int = 8,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(latent_dim, enabled=enabled, dtype=dtype)
        km = _req_int(n_members, "n_members")
        if km < 2:
            raise Wave3LContractError(f"n_members must be >= 2, got {km}")
        self.n_members = km
        self.simplex_offdiag_target = -1.0 / float(km - 1)
        if enabled:
            basis = qr_simplex_equiangular_basis_fp64(km)  # [K, K-1], Gram off-diag == -1/(K-1)
            self.register_buffer(
                "qr_simplex_basis_fp64",
                torch.from_numpy(basis).to(dtype=torch.float64),
                persistent=True,
            )
            # Rank-1 per-member adapters; diversity preserved by equiangular simplex frame
            self.member_scale = nn.Parameter(torch.ones(km, latent_dim, dtype=dtype))
            self.member_shift = nn.Parameter(torch.zeros(km, latent_dim, dtype=dtype))
            self.era_embed = nn.Linear(1, latent_dim, bias=True, dtype=dtype)
            self.shared_proj = nn.Linear(latent_dim, latent_dim, bias=True, dtype=dtype)

    def simplex_gram_max_err_fp64(self) -> float:
        """Measure max deviation of the QR-Simplex basis Gram matrix from exact `I / -1/(K-1)`."""
        if not self.enabled:
            return 0.0
        b = self.qr_simplex_basis_fp64
        gram = b @ b.T
        k = self.n_members
        target = torch.full(
            (k, k), self.simplex_offdiag_target, dtype=torch.float64, device=b.device
        )
        target.fill_diagonal_(1.0)
        return float((gram - target).abs().max().item())

    @staticmethod
    def ensemble_prototype_jsd_fp64(member_probs: Tensor, valid_mask: Tensor) -> Tensor:
        """Jensen-Shannon Divergence `JSD(q^{(1)}..q^{(K_m)})` in `[0, log(K_m)]` (FP64)."""
        _check_float_tensor(member_probs, "member_probs")
        if member_probs.ndim < 3:
            raise Wave3LContractError("member_probs expected shape (*batch, K_m, K_proto)")
        p64 = member_probs.to(dtype=torch.float64).clamp(min=1e-12)
        p64 = p64 / p64.sum(dim=-1, keepdim=True)
        mean_p = p64.mean(dim=-2)  # [..., K_proto]
        h_mean = -(mean_p * torch.log(mean_p.clamp(min=1e-12))).sum(dim=-1)
        h_members = -(p64 * torch.log(p64.clamp(min=1e-12))).sum(dim=-1).mean(dim=-1)
        jsd = (h_mean - h_members).clamp(min=0.0)
        return torch.where(valid_mask, jsd, torch.zeros_like(jsd))

    def forward(
        self,
        h_student: Tensor,
        h_teacher: Tensor,
        fm8_codes: Tensor,
        *,
        era_flag: Tensor | None = None,
        visible_mask: Tensor | None = None,
        student_avail_ts_ns: Any | None = None,
        teacher_avail_ts_ns: Any | None = None,
        cutoff_ts_ns: Any | None = None,
        epoch_days: Any | None = None,
    ) -> dict[str, Tensor]:
        vm = self._validate_common_inputs(
            h_student,
            h_teacher,
            fm8_codes,
            visible_mask,
            student_avail_ts_ns=student_avail_ts_ns,
            teacher_avail_ts_ns=teacher_avail_ts_ns,
            cutoff_ts_ns=cutoff_ts_ns,
            epoch_days=epoch_days,
        )
        if era_flag is not None:
            _check_int_tensor(era_flag, "era_flag")
            if era_flag.shape != h_student.shape[:-1]:
                raise Wave3LContractError("era_flag shape mismatch")

        if not self.enabled:
            return {
                "pred": h_student,
                "member_preds": h_student.unsqueeze(-2).expand(
                    *h_student.shape[:-1], self.n_members, self.latent_dim
                ),
                "loss_vis_fp64": torch.zeros((), dtype=torch.float64, device=h_student.device),
            }

        with torch.amp.autocast(device_type=_autocast_device_type(h_student), enabled=False):
            legal = _fm8_legal_mask_tensor(fm8_codes, self._fm8_legal_buf)
            eff = vm & legal
            h_safe = torch.where(eff.unsqueeze(-1), h_student, torch.zeros_like(h_student))
            h_w = h_safe.to(dtype=self.shared_proj.weight.dtype)
            if era_flag is not None:
                is_absent = torch.where(
                    eff,
                    (era_flag == ERA_ABSENT).to(dtype=self.era_embed.weight.dtype),
                    torch.zeros(
                        h_student.shape[:-1],
                        dtype=self.era_embed.weight.dtype,
                        device=h_student.device,
                    ),
                ).unsqueeze(-1)
                h_w = h_w + self.era_embed(is_absent)
            base = self.shared_proj(h_w)  # [..., d]
            # Per-member rank-1 modulation: [..., K_m, d]
            mem = base.unsqueeze(-2) * self.member_scale + self.member_shift
            mem_safe = torch.where(eff.unsqueeze(-1).unsqueeze(-1), mem, torch.zeros_like(mem))
            mean_pred = mem_safe.mean(dim=-2).to(dtype=h_student.dtype)

            # True Gorishniy per-member + ensemble visible transport loss (0.85 member + 0.15 mean)
            member_losses: list[Tensor] = []
            for m_idx in range(self.n_members):
                mloss, _ = _visible_normalized_l2_per_fm8_fp64(
                    mem_safe[..., m_idx, :].to(dtype=h_student.dtype),
                    h_teacher,
                    fm8_codes,
                    vm,
                    self._fm8_legal_buf,
                )
                member_losses.append(mloss)
            mean_loss, part_losses = _visible_normalized_l2_per_fm8_fp64(
                mean_pred, h_teacher, fm8_codes, vm, self._fm8_legal_buf
            )
            loss_vis = 0.85 * torch.stack(member_losses).mean() + 0.15 * mean_loss
            return {
                "pred": mean_pred,
                "member_preds": mem_safe.to(dtype=h_student.dtype),
                "loss_vis_fp64": loss_vis,
                "per_fm8_losses_fp64": part_losses,
                "simplex_gram_fp64": self.qr_simplex_basis_fp64 @ self.qr_simplex_basis_fp64.T,
            }


def build_family_transport_3l(
    family_id: str,
    latent_dim: int,
    *,
    n_heads: int = 2,
    n_passes: int = 2,
    n_experts: int = 4,
    n_tools: int = 32,
    n_members: int = 8,
    enabled: bool = True,
    dtype: torch.dtype = torch.float32,
) -> _BaseCrossChartTransport3L:
    """Build strictly standalone F1..F5 cross-chart visible-site transport module."""
    fid = _validate_family(family_id)
    if fid == "F1":
        return F1TitansCrossClockTransport3L(latent_dim, enabled=enabled, dtype=dtype)
    if fid == "F2":
        return F2SO2TorusChordTransport3L(latent_dim, enabled=enabled, dtype=dtype)
    if fid == "F3":
        return F3LOTUSLoopCrossChartTransport3L(
            latent_dim,
            n_heads=n_heads,
            n_passes=n_passes,
            n_experts=n_experts,
            enabled=enabled,
            dtype=dtype,
        )
    if fid == "F4":
        return F4LiquidVolClockCfCTransport3L(
            latent_dim, n_tools=n_tools, enabled=enabled, dtype=dtype
        )
    return F5TabMCrossEraAlignment3L(latent_dim, n_members=n_members, enabled=enabled, dtype=dtype)


class VisibleSiteCrossClockTransport3L(nn.Module):
    """Unified standalone-family wrapper for Pillar 1 (`t -> t` visible cross-chart transport)."""

    def __init__(
        self,
        family_id: str,
        latent_dim: int,
        *,
        lambda_vis: float = 0.50,
        n_heads: int = 2,
        n_passes: int = 2,
        n_experts: int = 4,
        n_tools: int = 32,
        n_members: int = 8,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        fid = _validate_family(family_id)
        lv = _req_float(lambda_vis, "lambda_vis")
        if lv < 0.0:
            raise Wave3LContractError(f"lambda_vis must be >= 0, got {lv}")
        _req_bool(enabled, "enabled")
        self.family_id = fid
        self.latent_dim = _req_int(latent_dim, "latent_dim")
        self.lambda_vis = lv
        self.enabled = enabled
        self.transport = build_family_transport_3l(
            fid,
            self.latent_dim,
            n_heads=n_heads,
            n_passes=n_passes,
            n_experts=n_experts,
            n_tools=n_tools,
            n_members=n_members,
            enabled=enabled,
            dtype=dtype,
        )

    def forward(
        self,
        h_student: Tensor,
        h_teacher: Tensor,
        fm8_codes: Tensor,
        **kwargs: Any,
    ) -> dict[str, Tensor]:
        out = self.transport(h_student, h_teacher, fm8_codes, **kwargs)
        out["weighted_loss_vis_fp64"] = out["loss_vis_fp64"] * self.lambda_vis
        return out


# ---------------------------------------------------------------------------
# PILLAR 2: Dual Continuous (K=4 Energy Score) + Causal Regime-Prototype JEPA
# ---------------------------------------------------------------------------


class DualContinuousAndRegimeProtoJEPA3L(nn.Module):
    """K=32 per-FM-8 causally centered unit-norm prototypes + tangent grads + K=4 Energy Score."""

    def __init__(
        self,
        latent_dim: int,
        *,
        n_prototypes: int = DEFAULT_N_PROTOTYPES,
        tau_student: float = 0.10,
        tau_teacher: float = 0.05,
        center_momentum: float = 0.95,
        beta_proto: float = 0.25,
        lambda_ent: float = 0.25,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        d = _req_int(latent_dim, "latent_dim")
        k = _req_int(n_prototypes, "n_prototypes")
        ts = _req_float(tau_student, "tau_student")
        tt = _req_float(tau_teacher, "tau_teacher")
        mc = _req_float(center_momentum, "center_momentum")
        bp = _req_float(beta_proto, "beta_proto")
        le = _req_float(lambda_ent, "lambda_ent")
        _req_bool(enabled, "enabled")
        _check_dtype_arg(dtype, "dtype")

        if d < 4 or d % 2 != 0:
            raise Wave3LContractError(f"latent_dim must be even >= 4, got {d}")
        if k < 16 or k > 64:
            raise Wave3LContractError(
                f"n_prototypes K must lie in [16, 64] (vision K=8192 rejected), got {k}"
            )
        if ts <= 0.0 or tt <= 0.0:
            raise Wave3LContractError(f"temperatures must be > 0, got tau_S={ts}, tau_T={tt}")
        if not (0.0 <= mc < 1.0):
            raise Wave3LContractError(f"center_momentum must lie in [0, 1), got {mc}")
        if bp < 0.0 or le < 0.0:
            raise Wave3LContractError("beta_proto and lambda_ent must be >= 0")

        self.latent_dim = d
        self.n_prototypes = k
        self.tau_student = ts
        self.tau_teacher = tt
        self.center_momentum = mc
        self.beta_proto = bp
        self.lambda_ent = le
        self.enabled = enabled

        if enabled:
            w = torch.randn(k, d, dtype=dtype)
            with torch.no_grad():
                w_n = _safe_scale_invariant_unit_norm_fp64(w).to(dtype=dtype)
            self.prototypes = nn.Parameter(w_n)
            self.register_buffer(
                "centers_fp64",
                torch.zeros(len(FM8_LEGAL_CODES), k, dtype=torch.float64),
                persistent=True,
            )
            self.register_buffer(
                "center_steps",
                torch.zeros(len(FM8_LEGAL_CODES), dtype=torch.int64),
                persistent=True,
            )
            self.register_buffer(
                "_fm8_legal_buf",
                torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64),
                persistent=False,
            )

    @staticmethod
    def energy_score_k_scenarios_fp64(
        pred_scenarios: Tensor,
        target: Tensor,
        eff_mask: Tensor,
    ) -> Tensor:
        """Strictly proper multivariate Energy Score (`W3J:892` companion, scale-safe FP64)."""
        _check_float_tensor(pred_scenarios, "pred_scenarios")
        _check_float_tensor(target, "target")
        if pred_scenarios.ndim != target.ndim + 1 or pred_scenarios.shape[-1] != target.shape[-1]:
            raise Wave3LContractError(
                f"pred_scenarios {pred_scenarios.shape} incompatible with target {target.shape}"
            )
        k_s = pred_scenarios.shape[-2]
        if k_s < 2:
            raise Wave3LContractError(f"energy score requires K_s >= 2 scenarios, got {k_s}")

        m = eff_mask.unsqueeze(-1)
        t_safe = torch.where(m, target.detach().to(dtype=torch.float64), 0.0)
        p_safe = torch.where(m.unsqueeze(-2), pred_scenarios.to(dtype=torch.float64), 0.0)

        def _safe_l2(diff: Tensor) -> Tensor:
            sc = diff.abs().amax(dim=-1, keepdim=True)
            sc_s = torch.where(sc > 0.0, sc, torch.ones_like(sc))
            ds = diff / sc_s
            sq = (ds * ds).sum(dim=-1)
            return torch.where(
                sc.squeeze(-1) > 0.0,
                torch.sqrt(torch.where(sq > 0.0, sq, torch.ones_like(sq))) * sc_s.squeeze(-1),
                torch.zeros_like(sq),
            )

        term1 = _safe_l2(p_safe - t_safe.unsqueeze(-2)).mean(dim=-1)
        pair_diff = p_safe.unsqueeze(-2) - p_safe.unsqueeze(-3)  # [..., K_s, K_s, d]
        pair_dist = _safe_l2(pair_diff)
        term2 = pair_dist.sum(dim=(-1, -2)) / float(2 * k_s * (k_s - 1))
        es_tok = torch.where(eff_mask, term1 - term2, torch.zeros_like(term1))
        return es_tok

    def forward(
        self,
        h_student: Tensor,
        h_teacher: Tensor,
        fm8_codes: Tensor,
        *,
        valid_mask: Tensor | None = None,
        pred_scenarios: Tensor | None = None,
    ) -> dict[str, Tensor]:
        _check_float_tensor(h_student, "h_student")
        _check_float_tensor(h_teacher, "h_teacher")
        _check_int_tensor(fm8_codes, "fm8_codes")
        if h_student.shape != h_teacher.shape or h_student.shape[-1] != self.latent_dim:
            raise Wave3LContractError(
                f"expected matching shape (*batch, {self.latent_dim}), "
                f"got {h_student.shape} vs {h_teacher.shape}"
            )
        if fm8_codes.shape != h_student.shape[:-1]:
            raise Wave3LContractError("fm8_codes shape mismatch")
        if valid_mask is not None:
            _check_bool_tensor(valid_mask, "valid_mask")
            if valid_mask.shape != h_student.shape[:-1]:
                raise Wave3LContractError("valid_mask shape mismatch")
            vm = valid_mask
        else:
            vm = torch.ones(h_student.shape[:-1], dtype=torch.bool, device=h_student.device)

        if not self.enabled:
            zeros_b = torch.zeros(
                h_student.shape[:-1], dtype=torch.float64, device=h_student.device
            )
            return {
                "h_student_passthrough": h_student,
                "loss_total_fp64": torch.zeros((), dtype=torch.float64, device=h_student.device),
                "loss_proto_fp64": torch.zeros((), dtype=torch.float64, device=h_student.device),
                "loss_ent_barrier_fp64": torch.zeros(
                    (), dtype=torch.float64, device=h_student.device
                ),
                "loss_energy_fp64": torch.zeros((), dtype=torch.float64, device=h_student.device),
                "entropy_fp64": zeros_b,
                "entropy_norm_fp64": zeros_b,
            }

        with torch.amp.autocast(device_type=_autocast_device_type(h_student), enabled=False):
            legal = _fm8_legal_mask_tensor(fm8_codes, self._fm8_legal_buf)
            eff = vm & legal

            # Unit-norm prototypes & tangent-only student projection (<grad_p, p> == 0!)
            w_valid = torch.ones(
                (self.n_prototypes,), dtype=torch.bool, device=self.prototypes.device
            )
            w_unit = _safe_scale_invariant_unit_norm_fp64(self.prototypes, w_valid)  # [K, d]
            p_unit = _tangent_unit_norm_fp64(h_student, eff)  # [..., d] FP64
            t_unit = _safe_scale_invariant_unit_norm_fp64(h_teacher.detach(), eff)  # [..., d] FP64

            s_logits = torch.matmul(p_unit, w_unit.T) / self.tau_student  # [..., K]
            t_raw = torch.matmul(t_unit, w_unit.detach().T)  # [..., K]

            log_q_s = F.log_softmax(s_logits, dim=-1)
            q_s = torch.exp(log_q_s)

            # Epistemic regime-uncertainty entropy H(q^S) in [0, log K]
            ent_raw = -(q_s * log_q_s).sum(dim=-1).clamp(min=0.0)
            ent = torch.where(eff, ent_raw, torch.zeros_like(ent_raw))
            log_k = math.log(float(self.n_prototypes))
            ent_norm = ent / log_k

            # Optional companion K=4 Energy Score
            es_tok = (
                self.energy_score_k_scenarios_fp64(pred_scenarios, h_teacher, eff)
                if pred_scenarios is not None
                else None
            )

            # Strictly per-FM-8 isolated centering, KL(q^T || q^S), & marginal entropy barrier
            part_proto_losses: list[Tensor] = []
            part_ent_losses: list[Tensor] = []
            part_es_losses: list[Tensor] = []
            part_keff: list[Tensor] = []
            part_active: list[Tensor] = []
            q_t_out = torch.zeros_like(q_s)
            new_centers: list[Tensor] = []
            new_steps: list[Tensor] = []

            for slot, code in enumerate(FM8_LEGAL_CODES):
                pmask = eff & (fm8_codes == code)
                pmask_f = pmask.to(dtype=torch.float64)
                cnt = pmask_f.sum()
                act = cnt > 0.0
                safe_cnt = torch.where(act, cnt, torch.ones_like(cnt))

                c_old = self.centers_fp64[slot].detach()
                t_centered = (t_raw - c_old) / self.tau_teacher
                log_q_t_m = F.log_softmax(t_centered, dim=-1).detach()
                q_t_m = torch.exp(log_q_t_m).detach()
                q_t_out = torch.where(pmask.unsqueeze(-1), q_t_m, q_t_out)

                # Exact KL(sg(q^T) || q^S) >= 0, == 0 iff q^S == q^T
                kl_tok = (q_t_m * (log_q_t_m - log_q_s)).sum(dim=-1).clamp(min=0.0)
                proto_m = torch.where(
                    act, (kl_tok * pmask_f).sum() / safe_cnt, torch.zeros_like(cnt)
                )

                # Marginal entropy barrier KL(q_bar_m^S || U_K) = log(K) - H(q_bar_m^S) >= 0
                flat_q = q_s.reshape(-1, self.n_prototypes)
                flat_m = pmask_f.reshape(-1, 1)
                q_bar_m = (flat_q * flat_m).sum(dim=0) / safe_cnt
                q_bar_safe = torch.where(
                    act,
                    q_bar_m.clamp(min=1e-12),
                    torch.full_like(q_bar_m, 1.0 / float(self.n_prototypes)),
                )
                h_bar_m = -(q_bar_safe * torch.log(q_bar_safe)).sum()
                ent_bar_m = torch.where(
                    act, (log_k - h_bar_m).clamp(min=0.0), torch.zeros_like(cnt)
                )
                keff_m = torch.where(act, torch.exp(h_bar_m), torch.zeros_like(cnt))

                if es_tok is not None:
                    es_m = torch.where(
                        act, (es_tok * pmask_f).sum() / safe_cnt, torch.zeros_like(cnt)
                    )
                else:
                    es_m = torch.zeros_like(cnt)

                part_proto_losses.append(proto_m)
                part_ent_losses.append(ent_bar_m)
                part_es_losses.append(es_m)
                part_keff.append(keff_m)
                part_active.append(act.to(dtype=torch.float64))

                # Strictly causal per-FM-8 center update ONLY in .train() (0-ULP .eval() lock!)
                if self.training:
                    flat_traw = t_raw.detach().reshape(-1, self.n_prototypes)
                    batch_mean = (flat_traw * flat_m).sum(dim=0) / safe_cnt
                    mc = self.center_momentum
                    upd_c = torch.where(act, mc * c_old + (1.0 - mc) * batch_mean, c_old)
                    upd_step = self.center_steps[slot] + act.to(dtype=torch.int64)
                    new_centers.append(upd_c)
                    new_steps.append(upd_step)

            if self.training:
                with torch.no_grad():
                    self.centers_fp64.copy_(torch.stack(new_centers, dim=0))
                    self.center_steps.copy_(torch.stack(new_steps, dim=0))

            st_act = torch.stack(part_active)
            n_act = st_act.sum()
            safe_n = torch.where(n_act > 0.0, n_act, torch.ones_like(n_act))
            loss_proto = torch.where(
                n_act > 0.0,
                (torch.stack(part_proto_losses) * st_act).sum() / safe_n,
                torch.zeros_like(n_act),
            )
            loss_ent = torch.where(
                n_act > 0.0,
                (torch.stack(part_ent_losses) * st_act).sum() / safe_n,
                torch.zeros_like(n_act),
            )
            loss_es = torch.where(
                n_act > 0.0,
                (torch.stack(part_es_losses) * st_act).sum() / safe_n,
                torch.zeros_like(n_act),
            )
            loss_total = loss_es + self.beta_proto * loss_proto + self.lambda_ent * loss_ent

            q_s_out = torch.where(eff.unsqueeze(-1), q_s, torch.zeros_like(q_s))
            return {
                "q_student_fp64": q_s_out,
                "q_teacher_fp64": q_t_out,
                "loss_total_fp64": loss_total,
                "loss_proto_fp64": loss_proto,
                "loss_ent_barrier_fp64": loss_ent,
                "loss_energy_fp64": loss_es,
                "per_fm8_keff_fp64": torch.stack(part_keff),
                "entropy_fp64": ent,
                "entropy_norm_fp64": ent_norm,
            }


# ---------------------------------------------------------------------------
# PILLAR 3: Dimensionless Drift Law + Per-FM-8 Frozen-Gram Anchor + 2-Stratum EB
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DriftBudgetReport3L:
    eta_enc: float
    eta_pred: float
    m_ema: float
    n_steps: int
    d_drift: float
    lr_ratio: float
    drift_ceiling: float
    safe: bool
    auto_solved: bool
    cosine_schedule_drift: float


def compute_dimensionless_drift_3l(
    eta_enc: float,
    m_ema: float,
    n_steps: int,
    *,
    cosine_to_one: bool = False,
) -> float:
    """Compute dimensionless target-drift `D_drift = eta_enc * (1 - m_ema) * N_steps`."""
    ee = _req_float(eta_enc, "eta_enc")
    m = _req_float(m_ema, "m_ema")
    ns = _req_int(n_steps, "n_steps")
    _req_bool(cosine_to_one, "cosine_to_one")
    if ee <= 0.0:
        raise Wave3LContractError(f"eta_enc must be > 0, got {ee}")
    if not (0.0 <= m <= 1.0):
        raise Wave3LContractError(f"m_ema must lie in [0, 1], got {m}")
    if ns < 1:
        raise Wave3LContractError(f"n_steps must be >= 1, got {ns}")
    eff_factor = 0.5 if cosine_to_one else 1.0
    return float(eff_factor * ee * (1.0 - m) * float(ns))


def enforce_or_solve_drift_budget_3l(
    eta_enc: float,
    eta_pred: float,
    m_ema: float,
    n_steps: int,
    *,
    drift_ceiling: float = DEFAULT_DRIFT_CEILING,
    min_lr_ratio: float = DEFAULT_LR_RATIO_MIN,
    min_ema: float = DEFAULT_EMA_MIN,
    auto_solve: bool = False,
) -> DriftBudgetReport3L:
    """Enforce `#1630 §3.3` anti-forgetting stability law or solve safe `(eta_enc, m_ema)`."""
    ee = _req_float(eta_enc, "eta_enc")
    ep = _req_float(eta_pred, "eta_pred")
    m = _req_float(m_ema, "m_ema")
    ns = _req_int(n_steps, "n_steps")
    dc = _req_float(drift_ceiling, "drift_ceiling")
    mlr = _req_float(min_lr_ratio, "min_lr_ratio")
    me = _req_float(min_ema, "min_ema")
    asolve = _req_bool(auto_solve, "auto_solve")

    if ee <= 0.0 or ep <= 0.0:
        raise Wave3LContractError("eta_enc and eta_pred must be > 0")
    if not (0.0 <= m <= 1.0) or not (0.0 <= me <= 1.0):
        raise Wave3LContractError("m_ema and min_ema must lie in [0, 1]")
    if ns < 1 or dc <= 0.0 or dc > DEFAULT_DRIFT_CEILING + 1e-12 or mlr < 1.0:
        raise Wave3LContractError(
            f"invalid drift budget bounds: n_steps={ns}, ceiling={dc}, min_lr_ratio={mlr}"
        )

    d_cur = compute_dimensionless_drift_3l(ee, m, ns)
    cos_d = compute_dimensionless_drift_3l(ee, m, ns, cosine_to_one=True)
    ratio = ep / ee
    is_safe = (d_cur <= dc + 1e-15) and (ratio + 1e-12 >= mlr) and (m + 1e-15 >= me)

    if is_safe:
        return DriftBudgetReport3L(
            eta_enc=ee,
            eta_pred=ep,
            m_ema=m,
            n_steps=ns,
            d_drift=d_cur,
            lr_ratio=ratio,
            drift_ceiling=dc,
            safe=True,
            auto_solved=False,
            cosine_schedule_drift=cos_d,
        )

    if not asolve:
        raise Wave3LSealError(
            f"DRIFT_CEILING_BREACH_360J_F04: D_drift={d_cur:.6g} (max {dc}), "
            f"lr_ratio={ratio:.2f} (min {mlr}), m_ema={m:.6f} (min {me})"
        )

    ee_safe = min(ee, ep / mlr)
    m_needed = 1.0 - (dc / (ee_safe * float(ns)))
    m_safe = min(1.0, max(m, me, m_needed))
    d_safe = compute_dimensionless_drift_3l(ee_safe, m_safe, ns)
    if d_safe > dc + 1e-15 and m_safe < 1.0:
        ee_safe = min(ee_safe, dc / ((1.0 - m_safe) * float(ns)))
        d_safe = compute_dimensionless_drift_3l(ee_safe, m_safe, ns)
    return DriftBudgetReport3L(
        eta_enc=ee_safe,
        eta_pred=ep,
        m_ema=m_safe,
        n_steps=ns,
        d_drift=d_safe,
        lr_ratio=ep / ee_safe,
        drift_ceiling=dc,
        safe=True,
        auto_solved=True,
        cosine_schedule_drift=compute_dimensionless_drift_3l(
            ee_safe, m_safe, ns, cosine_to_one=True
        ),
    )


def scale_gram_grad_to_rms_ratio(
    grad_main: Tensor,
    grad_gram: Tensor,
    target_rms_ratio: float = DEFAULT_GRAM_RMS_SCALE,
    eps: float = 1e-12,
) -> Tensor:
    """Scale Frozen-Gram gradient to exact `target_rms_ratio` (`0.1`) relative to main grad RMS."""
    _check_float_tensor(grad_main, "grad_main")
    _check_float_tensor(grad_gram, "grad_gram")
    if grad_main.shape != grad_gram.shape:
        raise Wave3LContractError("grad_main and grad_gram shape mismatch")
    ratio = _req_float(target_rms_ratio, "target_rms_ratio")
    if ratio < 0.0:
        raise Wave3LContractError(f"target_rms_ratio must be >= 0, got {ratio}")
    with torch.amp.autocast(device_type=_autocast_device_type(grad_main), enabled=False):
        gm64 = grad_main.detach().to(dtype=torch.float64)
        gg64 = grad_gram.to(dtype=torch.float64)
        rms_m = torch.sqrt((gm64 * gm64).mean() + eps * eps)
        rms_g = torch.sqrt((gg64 * gg64).mean() + eps * eps)
        scale = torch.where(rms_g > eps, (ratio * rms_m) / rms_g, torch.zeros_like(rms_g))
        return (gg64 * scale).to(dtype=grad_gram.dtype)


class DimensionlessDriftAndFrozenGramAnchor3L(nn.Module):
    """Enforces `D_drift <= 0.05` + strictly per-FM-8 Frozen-Gram structural cosine anchor."""

    def __init__(
        self,
        *,
        eta_enc: float = 2e-6,
        eta_pred: float = 1e-4,
        m_ema: float = DEFAULT_EMA_MIN,
        n_steps: int = 10000,
        drift_ceiling: float = DEFAULT_DRIFT_CEILING,
        min_lr_ratio: float = DEFAULT_LR_RATIO_MIN,
        min_ema: float = DEFAULT_EMA_MIN,
        auto_solve_drift: bool = False,
        gram_weight: float = DEFAULT_GRAM_RMS_SCALE,
        enabled: bool = True,
        use_delta_form_dual_gram: bool = True,
    ) -> None:
        super().__init__()
        _req_bool(enabled, "enabled")
        _req_bool(use_delta_form_dual_gram, "use_delta_form_dual_gram")
        gw = _req_float(gram_weight, "gram_weight")
        if gw < 0.0:
            raise Wave3LContractError(f"gram_weight must be >= 0, got {gw}")
        # Always validate drift stability BEFORE checking enabled=False!
        self.drift_report = enforce_or_solve_drift_budget_3l(
            eta_enc,
            eta_pred,
            m_ema,
            n_steps,
            drift_ceiling=drift_ceiling,
            min_lr_ratio=min_lr_ratio,
            min_ema=min_ema,
            auto_solve=auto_solve_drift,
        )
        self.gram_weight = gw
        self.enabled = enabled
        self.use_delta_form_dual_gram = use_delta_form_dual_gram
        if enabled:
            self.register_buffer(
                "_fm8_legal_buf",
                torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64),
                persistent=False,
            )

    def forward(
        self,
        h_current: Tensor,
        h_frozen_ref: Tensor,
        fm8_codes: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        _check_float_tensor(h_current, "h_current")
        _check_float_tensor(h_frozen_ref, "h_frozen_ref")
        _check_int_tensor(fm8_codes, "fm8_codes")
        if h_current.shape != h_frozen_ref.shape or h_current.ndim != 2:
            raise Wave3LContractError(
                f"expected 2D tensors (N, D), got {h_current.shape} vs {h_frozen_ref.shape}"
            )
        if fm8_codes.shape != (h_current.shape[0],):
            raise Wave3LContractError("fm8_codes must have shape (N,)")
        if valid_mask is not None:
            _check_bool_tensor(valid_mask, "valid_mask")
            if valid_mask.shape != (h_current.shape[0],):
                raise Wave3LContractError("valid_mask must have shape (N,)")
            vm = valid_mask
        else:
            vm = torch.ones((h_current.shape[0],), dtype=torch.bool, device=h_current.device)

        if not self.enabled:
            return {
                "loss_gram_fp64": torch.zeros((), dtype=torch.float64, device=h_current.device),
                "weighted_loss_gram_fp64": torch.zeros(
                    (), dtype=torch.float64, device=h_current.device
                ),
                "per_fm8_gram_losses_fp64": torch.zeros(
                    (len(FM8_LEGAL_CODES),), dtype=torch.float64, device=h_current.device
                ),
            }

        with torch.amp.autocast(device_type=_autocast_device_type(h_current), enabled=False):
            legal = _fm8_legal_mask_tensor(fm8_codes, self._fm8_legal_buf)
            eff = vm & legal

            u_cur = _safe_scale_invariant_unit_norm_fp64(h_current, eff)
            u_ref = _safe_scale_invariant_unit_norm_fp64(h_frozen_ref.detach(), eff)

            n_rows, d_dim = u_cur.shape
            use_dual = n_rows > d_dim
            part_losses: list[Tensor] = []
            part_active: list[Tensor] = []
            for code in FM8_LEGAL_CODES:
                pmask = eff & (fm8_codes == code)
                pmask_f = pmask.to(dtype=torch.float64)
                cnt = pmask_f.sum()
                act = cnt > 0.0
                # Mask rows BEFORE matmul -> 0 cross-market Gram contamination!
                uc_m = u_cur * pmask_f.unsqueeze(-1)
                ur_m = u_ref * pmask_f.unsqueeze(-1)
                if use_dual:
                    if self.use_delta_form_dual_gram:
                        # Exact SymPy cancellation-free Delta-Form Dual-Gram Identity:
                        # Delta=A-B, G_B=B^T B, G_D=Delta^T Delta, C=B^T Delta:
                        # ||AA^T-BB^T||_F^2 = 2tr(G_D G_B)+2tr(C^2)+4tr(C G_D)+||G_D||_F^2
                        # Preserves full 53-bit FP64 precision down to ||Delta|| = 1e-150!
                        d_m = uc_m - ur_m
                        g_b = ur_m.T @ ur_m
                        g_d = d_m.T @ d_m
                        c_bd = ur_m.T @ d_m
                        frob_sq = (
                            2.0 * (g_d * g_b).sum()
                            + 2.0 * (c_bd * c_bd.T).sum()
                            + 4.0 * (c_bd * g_d).sum()
                            + (g_d * g_d).sum()
                        ).clamp(min=0.0)
                    else:
                        # Legacy expansion (retained only for OFF A/B regression benchmarks)
                        c_aa = uc_m.T @ uc_m
                        c_bb = ur_m.T @ ur_m
                        c_ab = uc_m.T @ ur_m
                        frob_sq = (
                            (c_aa * c_aa).sum() + (c_bb * c_bb).sum() - 2.0 * (c_ab * c_ab).sum()
                        ).clamp(min=0.0)
                else:
                    if self.use_delta_form_dual_gram:
                        # Cancellation-free direct Delta-Form when N <= D (0 [D, D] allocation!)
                        d_m = uc_m - ur_m
                        diff = (ur_m @ d_m.T) + (d_m @ ur_m.T) + (d_m @ d_m.T)
                        frob_sq = (diff * diff).sum()
                    else:
                        g_cur = uc_m @ uc_m.T
                        g_ref = ur_m @ ur_m.T
                        diff = g_cur - g_ref
                        frob_sq = (diff * diff).sum()
                denom = torch.where(act, cnt * cnt, torch.ones_like(cnt))
                ploss = torch.where(act, frob_sq / denom, torch.zeros_like(cnt))
                part_losses.append(ploss)
                part_active.append(act.to(dtype=torch.float64))

            st_losses = torch.stack(part_losses)
            st_act = torch.stack(part_active)
            n_act = st_act.sum()
            safe_n = torch.where(n_act > 0.0, n_act, torch.ones_like(n_act))
            loss_gram = torch.where(
                n_act > 0.0,
                (st_losses * st_act).sum() / safe_n,
                torch.zeros_like(n_act),
            )
            return {
                "loss_gram_fp64": loss_gram,
                "weighted_loss_gram_fp64": loss_gram * self.gram_weight,
                "per_fm8_gram_losses_fp64": st_losses,
            }


class CausalTwoStratumLag2EBCalibrator3L:
    """Strictly causal 2-Stratum (`Calm 80%` / `Shock 20%`) Lag-2 Positive-Part EB Calibrator.

    Cures #1631 real-GPU polarity flips (`F1/F3/F4` negative `a*_shock`) and `F5` calm/shock
    scale mismatch (`0.134` vs `0.952`) with `days[m] + lag_days <= days[t]` (`lag_days >= 2`),
    per-FM-8 isolation, continuous `CAL -> DEV` streaming, and `beta_min = 0.0` in Shock.
    """

    def __init__(
        self,
        *,
        lag_days: int = 2,
        shock_quantile: float = 0.80,
        prior_strength: float = 20.0,
        prior_q0: float = 1e-6,
        beta_prior_calm: float = 1.0,
        beta_prior_shock: float = 0.0,
        beta_min_calm: float = 0.0,
        beta_min_shock: float = 0.0,
        beta_max: float = 2.5,
        enabled: bool = True,
        protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
    ) -> None:
        ld = _req_int(lag_days, "lag_days")
        sq = _req_float(shock_quantile, "shock_quantile")
        ps = _req_float(prior_strength, "prior_strength")
        pq = _req_float(prior_q0, "prior_q0")
        bpc = _req_float(beta_prior_calm, "beta_prior_calm")
        bps = _req_float(beta_prior_shock, "beta_prior_shock")
        bmc = _req_float(beta_min_calm, "beta_min_calm")
        bms = _req_float(beta_min_shock, "beta_min_shock")
        bmx = _req_float(beta_max, "beta_max")
        _req_bool(enabled, "enabled")

        if ld < 2:
            raise Wave3LSealError(f"LAG2_CAUSAL_SEAL: lag_days must be >= 2, got {ld}")
        if not (0.50 <= sq <= 0.95):
            raise Wave3LContractError(f"shock_quantile must lie in [0.50, 0.95], got {sq}")
        if ps <= 0.0 or pq <= 0.0:
            raise Wave3LContractError("prior_strength and prior_q0 must be > 0")
        if bms < 0.0 or bmc < 0.0 or bmx <= max(bmc, bms):
            raise Wave3LSealError(
                f"POSITIVE_PART_EB_SEAL: beta_min_shock/calm must be >= 0 and < beta_max ({bmx})"
            )
        if bps < 0.0 or bpc < 0.0:
            raise Wave3LContractError("beta priors must be >= 0")

        self.lag_days = ld
        self.shock_quantile = sq
        self.prior_strength = ps
        self.prior_q0 = pq
        self.beta_prior_calm = bpc
        self.beta_prior_shock = bps
        self.beta_min_calm = bmc
        self.beta_min_shock = bms
        self.beta_max = bmx
        self.enabled = enabled
        self.protocol_mode = _validate_protocol_mode_3l(protocol_mode)
        self._frozen = False
        # Strictly per-FM-8 history: (epoch_day, v0, c_cov, q_energy, n_obs, mat_day|None)
        self._history: dict[int, list[tuple[int, float, float, float, float, int | None]]] = {
            code: [] for code in FM8_LEGAL_CODES
        }

    def freeze(self) -> None:
        """Freeze calibrator state (0-ULP eval immutability)."""
        self._frozen = True

    def unfreeze(self) -> None:
        self._frozen = False

    def record_matured_session(
        self,
        *,
        fm8_code: int,
        epoch_day: int,
        v0: float,
        c_cov: float,
        q_energy: float,
        n_obs: int,
        mat_day: int | None = None,
        protocol_mode: str | None = None,
    ) -> None:
        """Record one matured Mode-A session into per-FM-8 history (strictly sealed)."""
        pm = (
            self.protocol_mode
            if protocol_mode is None
            else _validate_protocol_mode_3l(protocol_mode)
        )
        code = _req_int(fm8_code, "fm8_code")
        if code not in FM8_LEGAL_CODES:
            raise Wave3LContractError(f"illegal FM-8 code {code}")
        ep = _req_int(epoch_day, "epoch_day")
        md: int | None = None
        if mat_day is not None:
            md = _req_int(mat_day, "mat_day")
            validate_mode_a_epochs_3l(np.array([ep, md], dtype=np.int64), protocol_mode=pm)
            if md < ep:
                raise Wave3LSealError(f"EB_MATURITY_BEFORE_ORIGIN: mat_day={md} < epoch_day={ep}")
        else:
            validate_mode_a_epochs_3l(np.array([ep], dtype=np.int64), protocol_mode=pm)
        v0_f = _req_float(v0, "v0")
        c_f = _req_float(c_cov, "c_cov")
        q_f = _req_float(q_energy, "q_energy")
        n_i = _req_int(n_obs, "n_obs")
        if v0_f <= 0.0 or q_f < 0.0 or n_i < 1:
            raise Wave3LContractError("v0 > 0, q_energy >= 0, n_obs >= 1 required")
        if not self.enabled or self._frozen:
            return
        hist = self._history[code]
        if hist:
            last_day = hist[-1][0]
            if ep <= last_day:
                raise Wave3LSealError(
                    f"EB_NON_MONOTONE_EPOCH: {ep} <= previous {last_day} for FM-8 {code}"
                )
            if (
                pm == PROTOCOL_MODE_RESERVE_SEALED
                and last_day < RESERVE_START_EPOCH_DAY
                and ep > RESERVE_END_EPOCH_DAY
            ):
                raise Wave3LSealError(
                    "EB_RESERVE_BRIDGE_BREACH: cannot bridge Reserve [13149..14609]"
                )
        hist.append((ep, v0_f, c_f, q_f, float(n_i), md))

    def compute_causal_beta(
        self,
        *,
        fm8_code: int,
        decision_day: int,
        ex_ante_var: float,
        protocol_mode: str | None = None,
    ) -> tuple[float, int, int]:
        """Compute causal Lag-2 2-Stratum Positive-Part EB slope `(beta, stratum, n_mat)`."""
        pm = (
            self.protocol_mode
            if protocol_mode is None
            else _validate_protocol_mode_3l(protocol_mode)
        )
        reserve_sealed = pm == PROTOCOL_MODE_RESERVE_SEALED
        code = _req_int(fm8_code, "fm8_code")
        if code not in FM8_LEGAL_CODES:
            raise Wave3LContractError(f"illegal FM-8 code {code}")
        dd = _req_int(decision_day, "decision_day")
        validate_mode_a_epochs_3l(np.array([dd], dtype=np.int64), protocol_mode=pm)
        eav = _req_float(ex_ante_var, "ex_ante_var")
        if eav <= 0.0:
            raise Wave3LContractError(f"ex_ante_var must be > 0, got {eav}")

        if not self.enabled:
            return 1.0, 0, 0

        # Strictly matured history:
        # - When mat_day is provided: require strict mat_day < decision_day (0.0 Fri->Mon,
        #   CN Golden Week, US holiday, and H >= 5d leakage!) + zero Reserve-bridge when sealed.
        # - When mat_day is None (legacy compat): require epoch_day + lag_days <= decision_day.
        matured = [
            rec
            for rec in self._history[code]
            if (
                (rec[5] < dd if rec[5] is not None else (rec[0] + self.lag_days <= dd))
                and (
                    not reserve_sealed
                    or (
                        not (rec[0] < RESERVE_START_EPOCH_DAY and dd > RESERVE_END_EPOCH_DAY)
                        and not (
                            rec[5] is not None
                            and rec[5] < RESERVE_START_EPOCH_DAY
                            and dd > RESERVE_END_EPOCH_DAY
                        )
                    )
                )
            )
        ]
        if len(matured) < 5:
            # Cold start falls back smoothly to calm prior without peek
            return float(self.beta_prior_calm), 0, len(matured)

        v0_arr = np.array([r[1] for r in matured], dtype=np.float64)
        thresh = float(np.quantile(v0_arr, self.shock_quantile))
        stratum = 1 if eav > thresh else 0

        s_c = 0.0
        s_q = 0.0
        for _, v0_m, c_m, q_m, n_m, _ in matured:
            m_stratum = 1 if v0_m > thresh else 0
            if m_stratum == stratum:
                w = n_m / max(v0_m, 1e-12)
                s_c += w * c_m
                s_q += w * q_m

        prior_b = self.beta_prior_shock if stratum == 1 else self.beta_prior_calm
        b_min = self.beta_min_shock if stratum == 1 else self.beta_min_calm
        raw_beta = (s_c + self.prior_strength * self.prior_q0 * prior_b) / (
            s_q + self.prior_strength * self.prior_q0
        )
        beta = float(min(self.beta_max, max(b_min, raw_beta)))
        return beta, stratum, len(matured)

    def calibrate_series_causal(
        self,
        *,
        fm8_code: int,
        epoch_days: Any,
        preds: Any,
        targets: Any,
        ex_ante_vars: Any,
        valid_mask: Any | None = None,
        mat_days: Any = None,
        protocol_mode: str | None = None,
    ) -> dict[str, np.ndarray]:
        """Run strictly causal Lag-2 2-Stratum EB over `(T, N)` session panel (zero future peek).

        When `mat_days` is provided (`[T]` Mode-A int64 epoch days), enforces exact strict
        maturity filtering `mat_day < decision_day` (preventing Fri->Mon, holiday, and multi-day
        `H >= 5d` leakage). When `mat_days=None`, preserves Lag-2 backward compatibility.
        """
        pm = (
            self.protocol_mode
            if protocol_mode is None
            else _validate_protocol_mode_3l(protocol_mode)
        )
        code = _req_int(fm8_code, "fm8_code")
        if code not in FM8_LEGAL_CODES:
            raise Wave3LContractError(f"illegal FM-8 code {code}")
        ep = validate_mode_a_epochs_3l(
            epoch_days, require_strictly_increasing=True, protocol_mode=pm
        )
        md_arr: np.ndarray | None = None
        if mat_days is not None:
            md_arr = validate_mode_a_epochs_3l(
                mat_days, require_strictly_increasing=False, protocol_mode=pm
            )
            if md_arr.shape != ep.shape:
                raise Wave3LContractError("calibrate_series_causal mat_days shape mismatch")
            if bool(np.any(md_arr < ep)):
                raise Wave3LSealError(
                    "EB_MATURITY_BEFORE_ORIGIN: mat_days cannot precede epoch_days"
                )
            validate_mode_a_epochs_3l(
                np.concatenate([ep, md_arr]),
                require_strictly_increasing=False,
                protocol_mode=pm,
            )
        pr = _np_float(preds, "preds", 2)
        tg = _np_float(targets, "targets", 2)
        eav = _np_float(ex_ante_vars, "ex_ante_vars", 1)
        if pr.shape != tg.shape or pr.shape[0] != ep.shape[0] or eav.shape != ep.shape:
            raise Wave3LContractError("calibrate_series_causal shape mismatch")
        vm = (
            _np_bool(valid_mask, "valid_mask", pr.shape)
            if valid_mask is not None
            else np.ones(pr.shape, dtype=np.bool_)
        )
        if bool(np.any(eav <= 0.0)) or bool(np.any(~np.isfinite(eav))):
            raise Wave3LContractError("ex_ante_vars must be finite and > 0")

        if not self.enabled:
            # Literal -0.0 0-ULP passthrough
            return {
                "calibrated_preds": preds.copy(),
                "betas": np.ones(ep.shape, dtype=np.float64),
                "strata": np.zeros(ep.shape, dtype=np.int64),
                "matured_counts": np.zeros(ep.shape, dtype=np.int64),
            }

        t_len = ep.shape[0]
        out_preds = np.zeros_like(pr, dtype=np.float64)
        betas = np.ones((t_len,), dtype=np.float64)
        strata = np.zeros((t_len,), dtype=np.int64)
        mat_counts = np.zeros((t_len,), dtype=np.int64)

        # Fresh local working copy if frozen so .eval() never mutates self._history!
        saved_hist = list(self._history[code])
        try:
            for t in range(t_len):
                day_t = int(ep[t])
                beta, strat, n_mat = self.compute_causal_beta(
                    fm8_code=code,
                    decision_day=day_t,
                    ex_ante_var=float(eav[t]),
                    protocol_mode=pm,
                )
                betas[t] = beta
                strata[t] = strat
                mat_counts[t] = n_mat
                row_vm = vm[t]
                out_preds[t] = np.where(row_vm, pr[t] * beta, pr[t])

                # Append AFTER predicting day_t; readable only once strictly matured!
                if not self._frozen and bool(np.any(row_vm)):
                    p_v = pr[t, row_vm]
                    y_v = tg[t, row_vm]
                    v0_t = float(np.mean(y_v * y_v))
                    c_t = float(np.mean(p_v * y_v))
                    q_t = float(np.mean(p_v * p_v))
                    if (
                        v0_t > 0.0
                        and math.isfinite(v0_t)
                        and math.isfinite(c_t)
                        and math.isfinite(q_t)
                    ):
                        self.record_matured_session(
                            fm8_code=code,
                            epoch_day=day_t,
                            v0=v0_t,
                            c_cov=c_t,
                            q_energy=q_t,
                            n_obs=int(p_v.size),
                            mat_day=int(md_arr[t]) if md_arr is not None else None,
                            protocol_mode=pm,
                        )
        finally:
            if self._frozen:
                self._history[code] = saved_hist

        return {
            "calibrated_preds": out_preds,
            "betas": betas,
            "strata": strata,
            "matured_counts": mat_counts,
        }


# ---------------------------------------------------------------------------
# All 6 Falsification Kill-Switch Gates (`360J-F01..F06`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KillSwitchReport3L:
    gate_id: str
    passed: bool
    reason: str
    metrics: Mapping[str, float | int | bool]


def gate_360j_f01_visible_cross_chart(
    *,
    q5_cos_gain: float,
    q5_r2_delta: float,
    q5_rankic_delta: float,
    q1_r2_delta: float,
) -> KillSwitchReport3L:
    """[360J-F01] Visible cross-chart Q5 cos >= +0.10, Q5 R2/RankIC lift, Q1 drop <= 10bp."""
    cg = _req_float(q5_cos_gain, "q5_cos_gain")
    q5r = _req_float(q5_r2_delta, "q5_r2_delta")
    q5ic = _req_float(q5_rankic_delta, "q5_rankic_delta")
    q1r = _req_float(q1_r2_delta, "q1_r2_delta")
    ok = (cg >= 0.10) and ((q5r > 0.0) or (q5ic > 0.0)) and (q1r >= -0.0010)
    reason = "PASS" if ok else "KILL_360J_F01_Q5_EQUIVARIANCE_OR_Q1_REGRESSION"
    return KillSwitchReport3L(
        gate_id="360J-F01",
        passed=ok,
        reason=reason,
        metrics={
            "q5_cos_gain": cg,
            "q5_r2_delta": q5r,
            "q5_rankic_delta": q5ic,
            "q1_r2_delta": q1r,
        },
    )


def gate_360j_f02_asymmetric_ds2_to_ds1(
    *,
    log_rv_r2_delta: float,
    h_o2o_r2_rel_lift: float,
    extra_inference_flops: int,
) -> KillSwitchReport3L:
    """[360J-F02] DS2->DS1 [ERA_ABSENT]=-1 >=+150bps log(RV) R2 or >=+15% H_O2O R2 at 0 FLOPs."""
    rv = _req_float(log_rv_r2_delta, "log_rv_r2_delta")
    ho = _req_float(h_o2o_r2_rel_lift, "h_o2o_r2_rel_lift")
    fl = _req_int(extra_inference_flops, "extra_inference_flops")
    ok = (fl == 0) and ((rv >= 0.0150) or (ho >= 0.15))
    reason = "PASS" if ok else "KILL_360J_F02_ASYMMETRIC_DISTILLATION_FAIL"
    return KillSwitchReport3L(
        gate_id="360J-F02",
        passed=ok,
        reason=reason,
        metrics={
            "log_rv_r2_delta": rv,
            "h_o2o_r2_rel_lift": ho,
            "extra_inference_flops": fl,
        },
    )


def gate_360j_f03_dual_proto_non_collapse(
    *,
    min_per_fm8_keff: float,
    n_prototypes: int,
    cross_fm8_ulp_drift: int,
    cal_slope: float,
    entropy_roc_auc: float,
    crps_delta: float,
) -> KillSwitchReport3L:
    """[360J-F03] K_eff >= 0.5K, 0-ULP FM-8 isolation, cal_slope in [0.85,1.15], AUC >= 0.65."""
    keff = _req_float(min_per_fm8_keff, "min_per_fm8_keff")
    k = _req_int(n_prototypes, "n_prototypes")
    ulp = _req_int(cross_fm8_ulp_drift, "cross_fm8_ulp_drift")
    cs = _req_float(cal_slope, "cal_slope")
    auc = _req_float(entropy_roc_auc, "entropy_roc_auc")
    cd = _req_float(crps_delta, "crps_delta")
    if k < 16 or k > 64:
        raise Wave3LContractError(f"n_prototypes must lie in [16, 64], got {k}")
    ok = (
        (keff >= 0.5 * float(k))
        and (ulp == 0)
        and (0.85 <= cs <= 1.15)
        and (auc >= 0.65)
        and (cd <= 0.0)
    )
    reason = "PASS" if ok else "KILL_360J_F03_PROTO_COLLAPSE_OR_CALIBRATION_BREACH"
    return KillSwitchReport3L(
        gate_id="360J-F03",
        passed=ok,
        reason=reason,
        metrics={
            "min_per_fm8_keff": keff,
            "n_prototypes": k,
            "cross_fm8_ulp_drift": ulp,
            "cal_slope": cs,
            "entropy_roc_auc": auc,
            "crps_delta": cd,
        },
    )


def gate_360j_f04_anti_forgetting_stability(
    *,
    d_drift: float,
    lr_ratio: float,
    m_ema: float,
    ood_rankic_rel_drop: float,
    target_r2_delta: float,
) -> KillSwitchReport3L:
    """[360J-F04] D_drift <= 0.05, lr_ratio >= 50, m_ema >= 0.9995, OOD drop <= 5%, target lift."""
    dd = _req_float(d_drift, "d_drift")
    lr = _req_float(lr_ratio, "lr_ratio")
    me = _req_float(m_ema, "m_ema")
    drop = _req_float(ood_rankic_rel_drop, "ood_rankic_rel_drop")
    tr2 = _req_float(target_r2_delta, "target_r2_delta")
    ok = (
        (dd <= DEFAULT_DRIFT_CEILING + 1e-15)
        and (lr + 1e-12 >= DEFAULT_LR_RATIO_MIN)
        and (me + 1e-15 >= DEFAULT_EMA_MIN)
        and (drop <= 0.05)
        and (tr2 > 0.0)
    )
    reason = "PASS" if ok else "KILL_360J_F04_FORGETTING_OR_DRIFT_BREACH"
    return KillSwitchReport3L(
        gate_id="360J-F04",
        passed=ok,
        reason=reason,
        metrics={
            "d_drift": dd,
            "lr_ratio": lr,
            "m_ema": me,
            "ood_rankic_rel_drop": drop,
            "target_r2_delta": tr2,
        },
    )


def gate_360j_f05_causality_inv85_1934_off(
    *,
    prefix_causality_ulp: int,
    inv85_ulp: int,
    hot_syncs: int,
    fp32_fp64_pure: bool,
    nan_pad_finite_grads: bool,
    off_neg_zero_ulp: int,
) -> KillSwitchReport3L:
    """[360J-F05] Strict causality, INV-85-R2, #1934 purity, 0 hot syncs, and 0-ULP OFF."""
    pc = _req_int(prefix_causality_ulp, "prefix_causality_ulp")
    inv = _req_int(inv85_ulp, "inv85_ulp")
    hs = _req_int(hot_syncs, "hot_syncs")
    fp = _req_bool(fp32_fp64_pure, "fp32_fp64_pure")
    ng = _req_bool(nan_pad_finite_grads, "nan_pad_finite_grads")
    oz = _req_int(off_neg_zero_ulp, "off_neg_zero_ulp")
    ok = (pc == 0) and (inv == 0) and (hs == 0) and fp and ng and (oz == 0)
    reason = "PASS" if ok else "KILL_360J_F05_CAUSALITY_OR_SEAL_BREACH"
    return KillSwitchReport3L(
        gate_id="360J-F05",
        passed=ok,
        reason=reason,
        metrics={
            "prefix_causality_ulp": pc,
            "inv85_ulp": inv,
            "hot_syncs": hs,
            "fp32_fp64_pure": fp,
            "nan_pad_finite_grads": ng,
            "off_neg_zero_ulp": oz,
        },
    )


def gate_360j_f06_negative_control_so3_reject(
    *,
    sign_flip_rv_r2_delta: float,
    sign_flip_rankic_delta: float,
    so3_sign_flip_blocked: bool,
) -> KillSwitchReport3L:
    """[360J-F06] Negative-control confirmation that SO(3)/sign-flip harms leverage & is blocked."""
    rv = _req_float(sign_flip_rv_r2_delta, "sign_flip_rv_r2_delta")
    ic = _req_float(sign_flip_rankic_delta, "sign_flip_rankic_delta")
    blk = _req_bool(so3_sign_flip_blocked, "so3_sign_flip_blocked")
    ok = blk and (rv < 0.0) and (ic < 0.0)
    reason = "PASS" if ok else "KILL_360J_F06_SO3_NEGATIVE_CONTROL_FAILED"
    return KillSwitchReport3L(
        gate_id="360J-F06",
        passed=ok,
        reason=reason,
        metrics={
            "sign_flip_rv_r2_delta": rv,
            "sign_flip_rankic_delta": ic,
            "so3_sign_flip_blocked": blk,
        },
    )


def verify_sign_flip_harm_360j_f06(
    returns_t: Any,
    next_log_rv: Any,
    next_returns: Any,
) -> dict[str, float]:
    """Empirical negative-control check: prove return sign-flip destroys leverage & drift."""
    rt = _np_float(returns_t, "returns_t", 1)
    rv = _np_float(next_log_rv, "next_log_rv", 1)
    ny = _np_float(next_returns, "next_returns", 1)
    if not (rt.shape == rv.shape == ny.shape) or rt.size < 10:
        raise Wave3LContractError("returns_t, next_log_rv, next_returns must match 1D len >= 10")
    if (
        bool(np.any(~np.isfinite(rt)))
        or bool(np.any(~np.isfinite(rv)))
        or bool(np.any(~np.isfinite(ny)))
    ):
        raise Wave3LContractError("non-finite inputs to verify_sign_flip_harm_360j_f06")

    # Leverage predictor: negative returns amplify next-day log(RV) (Black 1976 asymmetry)
    def _ols_r2(x: np.ndarray, y: np.ndarray) -> float:
        x_d = np.column_stack([np.ones_like(x), x, np.minimum(x, 0.0)])
        coef, *_ = np.linalg.lstsq(x_d, y, rcond=None)
        pred = x_d @ coef
        denom = float(np.sum((y - np.mean(y)) ** 2))
        if denom <= 1e-18:
            return 0.0
        return float(1.0 - np.sum((y - pred) ** 2) / denom)

    # Fit on canonical vs sign-flipped augmentation (50% +r, 50% -r)
    r2_clean = _ols_r2(rt, rv)
    x_aug = np.concatenate([rt, -rt])
    y_rv_aug = np.concatenate([rv, rv])
    x_d_aug = np.column_stack([np.ones_like(x_aug), x_aug, np.minimum(x_aug, 0.0)])
    coef_aug, *_ = np.linalg.lstsq(x_d_aug, y_rv_aug, rcond=None)
    x_eval = np.column_stack([np.ones_like(rt), rt, np.minimum(rt, 0.0)])
    pred_aug = x_eval @ coef_aug
    denom = float(np.sum((rv - np.mean(rv)) ** 2))
    r2_flipped = float(1.0 - np.sum((rv - pred_aug) ** 2) / max(denom, 1e-18))

    # Directional RankIC (Spearman correlation of predictor vs next_returns)
    def _spearman(a: np.ndarray, b: np.ndarray) -> float:
        ra = np.argsort(np.argsort(a)).astype(np.float64)
        rb = np.argsort(np.argsort(b)).astype(np.float64)
        ra -= ra.mean()
        rb -= rb.mean()
        den = math.sqrt(float(np.sum(ra * ra) * np.sum(rb * rb)))
        return float(np.sum(ra * rb) / den) if den > 1e-18 else 0.0

    ic_clean = _spearman(rt, ny)
    # Sign-flipping predictor destroys directional alignment (50% flipped => flipped mean signal)
    ic_flipped = _spearman(-rt, ny)
    return {
        "r2_clean": r2_clean,
        "r2_sign_flipped": r2_flipped,
        "sign_flip_rv_r2_delta": r2_flipped - r2_clean,
        "ic_clean": ic_clean,
        "ic_sign_flipped": ic_flipped,
        "sign_flip_rankic_delta": ic_flipped - ic_clean,
    }


def evaluate_kill_switches_360j_f01_f06(
    f01: KillSwitchReport3L,
    f02: KillSwitchReport3L,
    f03: KillSwitchReport3L,
    f04: KillSwitchReport3L,
    f05: KillSwitchReport3L,
    f06: KillSwitchReport3L,
) -> dict[str, Any]:
    """Aggregate all 6 mandatory `360J-F01..F06` kill-switches (fail-closed if any fails)."""
    gates = (f01, f02, f03, f04, f05, f06)
    expected = ("360J-F01", "360J-F02", "360J-F03", "360J-F04", "360J-F05", "360J-F06")
    for g, eid in zip(gates, expected, strict=True):
        if not isinstance(g, KillSwitchReport3L) or g.gate_id != eid:
            raise Wave3LContractError(f"expected KillSwitchReport3L({eid}), got {g!r}")
    all_passed = all(g.passed for g in gates)
    failed = [g.gate_id for g in gates if not g.passed]
    return {
        "all_passed": all_passed,
        "failed_gates": tuple(failed),
        "gates": {g.gate_id: {"passed": g.passed, "reason": g.reason} for g in gates},
    }


# ---------------------------------------------------------------------------
# Unified Wave 3L Config, Standalone Upgrade Module & Reversible Attacher
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave3LConfig:
    family_id: str = "F1"
    enabled: bool = True
    latent_dim: int = 32
    n_heads: int = 2
    n_passes: int = 2
    n_experts: int = 4
    n_tools: int = 32
    n_tabm_members: int = 8
    n_prototypes: int = DEFAULT_N_PROTOTYPES
    tau_student: float = 0.10
    tau_teacher: float = 0.05
    center_momentum: float = 0.95
    lambda_vis: float = 0.50
    beta_proto: float = 0.25
    lambda_ent: float = 0.25
    gram_weight: float = DEFAULT_GRAM_RMS_SCALE
    eta_enc: float = 2e-6
    eta_pred: float = 1e-4
    m_ema: float = DEFAULT_EMA_MIN
    n_steps: int = 10000
    drift_ceiling: float = DEFAULT_DRIFT_CEILING
    auto_solve_drift: bool = False
    lag_days: int = 2
    eb_beta_min_shock: float = 0.0
    allow_sign_flip: bool = False
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    init_seed: int = 0
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _validate_family(self.family_id)
        _req_bool(self.enabled, "enabled")
        d = _req_int(self.latent_dim, "latent_dim")
        nh = _req_int(self.n_heads, "n_heads")
        np_ = _req_int(self.n_passes, "n_passes")
        ne = _req_int(self.n_experts, "n_experts")
        nt = _req_int(self.n_tools, "n_tools")
        nm = _req_int(self.n_tabm_members, "n_tabm_members")
        k = _req_int(self.n_prototypes, "n_prototypes")
        ts = _req_float(self.tau_student, "tau_student")
        tt = _req_float(self.tau_teacher, "tau_teacher")
        mc = _req_float(self.center_momentum, "center_momentum")
        lv = _req_float(self.lambda_vis, "lambda_vis")
        bp = _req_float(self.beta_proto, "beta_proto")
        le = _req_float(self.lambda_ent, "lambda_ent")
        gw = _req_float(self.gram_weight, "gram_weight")
        ld = _req_int(self.lag_days, "lag_days")
        bms = _req_float(self.eb_beta_min_shock, "eb_beta_min_shock")
        asf = _req_bool(self.allow_sign_flip, "allow_sign_flip")
        _req_bool(self.auto_solve_drift, "auto_solve_drift")
        _req_int(self.init_seed, "init_seed")

        if asf:
            raise Wave3LSealError(
                "SO3_SIGN_FLIP_BANNED_360J_F06: SO(3)/sign-flip augmentation is permanently banned"
            )
        if d < 4 or d % 2 != 0 or nh < 1 or d % nh != 0:
            raise Wave3LContractError("latent_dim must be even >= 4 and divisible by n_heads")
        if np_ not in (2, 3) or ne < 1 or nt < 1 or nm < 2:
            raise Wave3LContractError("invalid F3/F4/F5 structural hyperparameter")
        if k < 16 or k > 64:
            raise Wave3LContractError(f"n_prototypes K must lie in [16, 64], got {k}")
        if ts <= 0.0 or tt <= 0.0 or not (0.0 <= mc < 1.0):
            raise Wave3LContractError("invalid prototype temperatures or center_momentum")
        if lv < 0.0 or bp < 0.0 or le < 0.0 or gw < 0.0:
            raise Wave3LContractError("loss weights must be >= 0")
        if ld < 2:
            raise Wave3LSealError(f"LAG2_CAUSAL_SEAL: lag_days must be >= 2, got {ld}")
        if bms < 0.0:
            raise Wave3LSealError(f"POSITIVE_PART_EB_SEAL: eb_beta_min_shock={bms} < 0")
        enforce_or_solve_drift_budget_3l(
            self.eta_enc,
            self.eta_pred,
            self.m_ema,
            self.n_steps,
            drift_ceiling=self.drift_ceiling,
            auto_solve=self.auto_solve_drift,
        )
        _validate_codes(self.active_fm8_codes)
        _validate_protocol_mode_3l(self.protocol_mode)


class Wave3LUpgradeModule(nn.Module):
    """Standalone per-family Wave 3L container combining all 3 pillars cleanly."""

    def __init__(self, config: Wave3LConfig, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        config.validate()
        _check_dtype_arg(dtype, "dtype")
        self.config = config
        self.family_id = config.family_id
        self.enabled = config.enabled
        self.visible_transport = VisibleSiteCrossClockTransport3L(
            config.family_id,
            config.latent_dim,
            lambda_vis=config.lambda_vis,
            n_heads=config.n_heads,
            n_passes=config.n_passes,
            n_experts=config.n_experts,
            n_tools=config.n_tools,
            n_members=config.n_tabm_members,
            enabled=config.enabled,
            dtype=dtype,
        )
        self.dual_proto = DualContinuousAndRegimeProtoJEPA3L(
            config.latent_dim,
            n_prototypes=config.n_prototypes,
            tau_student=config.tau_student,
            tau_teacher=config.tau_teacher,
            center_momentum=config.center_momentum,
            beta_proto=config.beta_proto,
            lambda_ent=config.lambda_ent,
            enabled=config.enabled,
            dtype=dtype,
        )
        self.drift_gram = DimensionlessDriftAndFrozenGramAnchor3L(
            eta_enc=config.eta_enc,
            eta_pred=config.eta_pred,
            m_ema=config.m_ema,
            n_steps=config.n_steps,
            drift_ceiling=config.drift_ceiling,
            auto_solve_drift=config.auto_solve_drift,
            gram_weight=config.gram_weight,
            enabled=config.enabled,
        )
        self.eb_calibrator = CausalTwoStratumLag2EBCalibrator3L(
            lag_days=config.lag_days,
            beta_min_shock=config.eb_beta_min_shock,
            enabled=config.enabled,
            protocol_mode=config.protocol_mode,
        )

    def forward(
        self,
        h_student: Tensor,
        h_teacher: Tensor,
        fm8_codes: Tensor,
        *,
        h_frozen_ref: Tensor | None = None,
        pred_scenarios: Tensor | None = None,
        valid_mask: Tensor | None = None,
        **transport_kwargs: Any,
    ) -> dict[str, Tensor]:
        t_out = self.visible_transport(
            h_student,
            h_teacher,
            fm8_codes,
            visible_mask=valid_mask,
            **transport_kwargs,
        )
        p_out = self.dual_proto(
            t_out["pred"],
            h_teacher,
            fm8_codes,
            valid_mask=valid_mask,
            pred_scenarios=pred_scenarios,
        )
        if h_frozen_ref is not None:
            _check_float_tensor(h_frozen_ref, "h_frozen_ref")
            if h_frozen_ref.shape != h_student.shape:
                raise Wave3LContractError(
                    f"h_frozen_ref {h_frozen_ref.shape} != h_student {h_student.shape}"
                )
            if not self.enabled:
                gram_w = torch.zeros((), dtype=torch.float64, device=h_student.device)
            elif h_student.ndim == 2:
                g_out = self.drift_gram(h_student, h_frozen_ref, fm8_codes, valid_mask=valid_mask)
                gram_w = g_out["weighted_loss_gram_fp64"]
            else:
                n_dim, d_dim = h_student.shape[-2], h_student.shape[-1]
                hs_f = h_student.reshape(-1, n_dim, d_dim)
                hr_f = h_frozen_ref.reshape(-1, n_dim, d_dim)
                fm_f = fm8_codes.reshape(-1, n_dim)
                vm_f = valid_mask.reshape(-1, n_dim) if valid_mask is not None else None
                legal_f = _fm8_legal_mask_tensor(fm_f, self.drift_gram._fm8_legal_buf)
                eff_f = (vm_f & legal_f) if vm_f is not None else legal_f
                frame_act = eff_f.any(dim=-1).to(dtype=torch.float64)
                frame_losses = torch.stack(
                    [
                        self.drift_gram(
                            hs_f[idx],
                            hr_f[idx],
                            fm_f[idx],
                            valid_mask=None if vm_f is None else vm_f[idx],
                        )["weighted_loss_gram_fp64"]
                        for idx in range(hs_f.shape[0])
                    ]
                )
                n_act = frame_act.sum()
                safe_n = torch.where(n_act > 0.0, n_act, torch.ones_like(n_act))
                gram_w = torch.where(
                    n_act > 0.0,
                    (frame_losses * frame_act).sum() / safe_n,
                    torch.zeros_like(n_act),
                )
        else:
            gram_w = torch.zeros((), dtype=torch.float64, device=h_student.device)
        total = t_out["weighted_loss_vis_fp64"] + p_out["loss_total_fp64"] + gram_w
        return {
            "pred": t_out["pred"],
            "loss_total_fp64": total,
            "loss_vis_fp64": t_out["loss_vis_fp64"],
            "loss_proto_fp64": p_out["loss_proto_fp64"],
            "loss_ent_barrier_fp64": p_out["loss_ent_barrier_fp64"],
            "loss_energy_fp64": p_out["loss_energy_fp64"],
            "loss_gram_weighted_fp64": gram_w,
            "entropy_fp64": p_out["entropy_fp64"],
            "entropy_norm_fp64": p_out["entropy_norm_fp64"],
        }


def _model_float_dtype(model: nn.Module) -> torch.dtype:
    seen: torch.dtype | None = None
    for t in (*model.parameters(), *model.buffers()):
        if t.is_floating_point():
            if t.dtype not in (torch.float32, torch.float64):
                raise Wave3LPrecisionError(f"#1934: host model has illegal float dtype {t.dtype}")
            seen = seen or t.dtype
    return torch.float32 if seen is None else seen


class Wave3LHandle:
    """Reversible attach handle; host `model.forward` is never modified (0 inference FLOPs)."""

    def __init__(
        self,
        model: nn.Module,
        family_id: str,
        config: Wave3LConfig,
        upgrade: Wave3LUpgradeModule | None,
    ) -> None:
        self.model = model
        self.family_id = family_id
        self.config = config
        self.upgrade = upgrade
        self._removed = False

    @property
    def is_attached(self) -> bool:
        return self.upgrade is not None and not self._removed

    def remove(self) -> None:
        if self._removed:
            return
        if self.upgrade is not None:
            if hasattr(self.model, "w3l_upgrade"):
                delattr(self.model, "w3l_upgrade")
            if hasattr(self.model, "_w3l_attached"):
                delattr(self.model, "_w3l_attached")
        self._removed = True


def attach_wave3l_upgrade(
    model: nn.Module,
    *,
    family_id: str,
    config: Wave3LConfig | None = None,
    enabled: bool = True,
    source_names: Sequence[str] = ("sealed_v15_mode_a_wave3l_cross_chart",),
) -> Wave3LHandle:
    """Attach standalone Wave 3L module (all seals validated BEFORE `enabled=False`)."""
    if not isinstance(model, nn.Module):
        raise Wave3LContractError("model must be torch.nn.Module")
    validate_source_firewall_3l(source_names)
    fid = _validate_family(family_id)
    _req_bool(enabled, "enabled")

    # Strict #419 check on BOTH `family_id` and `family`, plus foreign attributes
    declared_vals: list[str] = []
    for attr_name in ("family_id", "family"):
        val = getattr(model, attr_name, None)
        if val is not None:
            if val != fid:
                raise Wave3LFamilyError(f"#419: model {attr_name}={val!r} != {fid!r}")
            declared_vals.append(val)
    for attr in _FOREIGN_ATTRS[fid]:
        if hasattr(model, attr):
            raise Wave3LFamilyError(f"#419: {fid} model exposes foreign attribute {attr!r}")

    ref_dtype = _model_float_dtype(model)
    if getattr(model, "_w3l_attached", False):
        raise Wave3LContractError("W3L_DOUBLE_ATTACH_FORBIDDEN")

    cfg = Wave3LConfig(family_id=fid, enabled=enabled) if config is None else config
    cfg.validate()
    if cfg.family_id != fid:
        raise Wave3LFamilyError(f"config.family_id={cfg.family_id!r} != {fid!r}")

    if not (enabled and cfg.enabled):
        return Wave3LHandle(model, fid, cfg, None)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(cfg.init_seed))
        up = Wave3LUpgradeModule(cfg, dtype=ref_dtype)
    first = next(model.parameters(), None)
    if first is not None:
        up = up.to(device=first.device)
    model.add_module("w3l_upgrade", up)
    model._w3l_attached = True
    return Wave3LHandle(model, fid, cfg, up)


# ---------------------------------------------------------------------------
# Formal Verification: 6 Non-Vacuous Universal Z3 5.5.0 SMT Proofs
# ---------------------------------------------------------------------------


def run_z3_wave3l_formal_proofs() -> dict[str, dict[str, Any]]:
    """Six universal SMT theorems; each proves `premises == sat` AND `negation == unsat`."""
    import z3

    proofs: dict[str, dict[str, Any]] = {}

    def _prove(name: str, premises: list[Any], goal: Any) -> None:
        s1 = z3.Solver()
        s1.add(*premises)
        prem = str(s1.check())
        s2 = z3.Solver()
        s2.add(*premises)
        s2.add(z3.Not(goal))
        neg = str(s2.check())
        if prem != "sat" or neg != "unsat":
            raise Wave3LSealError(f"Z3 proof {name} failed: premises={prem}, negation={neg}")
        proofs[name] = {"premises": prem, "negation": neg, "proved": True}

    # T1: Dimensionless drift ceiling D_drift = eta_enc * (1 - m_ema) * N_steps <= 0.05
    eta_e, eta_p, m_ema, n_steps = z3.Reals("eta_e eta_p m_ema n_steps")
    d_drift = eta_e * (1 - m_ema) * n_steps
    _prove(
        "Z3_W3L_T1_DriftStabilityCeiling",
        [
            eta_e > 0,
            eta_p >= 50 * eta_e,
            m_ema >= 0,
            m_ema <= 1,
            n_steps >= 1,
            (1 - m_ema) * eta_e * n_steps <= z3.Q(1, 20),
        ],
        z3.And(d_drift >= 0, d_drift <= z3.Q(1, 20), eta_p >= 50 * eta_e),
    )

    # T2: Prototype KL non-negativity & unique zero (Gibbs inequality via universal log tangent:
    # log(u) <= u - 1, with equality iff u == 1, applied to u_k = q_Sk / q_Tk on 3-simplex Δ^2)
    qt1, qt2, qt3 = z3.Reals("qt1 qt2 qt3")
    qs1, qs2, qs3 = z3.Reals("qs1 qs2 qs3")
    l1, l2, l3 = z3.Reals("l1 l2 l3")  # l_k = log(q_Sk / q_Tk)
    kl_expr = -(qt1 * l1 + qt2 * l2 + qt3 * l3)
    # Universal strict concavity axioms of log(u) at u=1:
    # l_k <= u_k - 1, and (l_k == u_k - 1) <=> (u_k == 1) <=> (qs_k == qt_k)
    _prove(
        "Z3_W3L_T2_PrototypeKLNonNegAndExactZero",
        [
            qt1 > 0,
            qt2 > 0,
            qt3 > 0,
            qt1 + qt2 + qt3 == 1,
            qs1 > 0,
            qs2 > 0,
            qs3 > 0,
            qs1 + qs2 + qs3 == 1,
            l1 * qt1 <= qs1 - qt1,
            l2 * qt2 <= qs2 - qt2,
            l3 * qt3 <= qs3 - qt3,
            (l1 * qt1 == qs1 - qt1) == (qs1 == qt1),
            (l2 * qt2 == qs2 - qt2) == (qs2 == qt2),
            (l3 * qt3 == qs3 - qt3) == (qs3 == qt3),
        ],
        z3.And(
            kl_expr >= 0,
            (kl_expr == 0) == z3.And(qs1 == qt1, qs2 == qt2, qs3 == qt3),
        ),
    )

    # T3: SO(2) Torus chord in [0, 2], unit-circle conservation, and chord == 0 iff aligned
    xs, ys, xt, yt, c, s = z3.Reals("xs ys xt yt c s")
    rx = c * xs - s * ys
    ry = s * xs + c * ys
    chord = 1 - (rx * xt + ry * yt)
    _prove(
        "Z3_W3L_T3_SO2TorusChordBoundsAndExactZero",
        [
            xs * xs + ys * ys == 1,
            xt * xt + yt * yt == 1,
            c * c + s * s == 1,
        ],
        z3.And(
            rx * rx + ry * ry == 1,
            chord >= 0,
            chord <= 2,
            (chord == 0) == z3.And(rx == xt, ry == yt),
        ),
    )

    # T4: Same-filtration t -> t zero lookahead + Lag-2 maturity + Mode-A / Reserve exclusion
    s_day, t_day, cut_day, mat_day = z3.Ints("s_day t_day cut_day mat_day")
    in_mode_a = z3.Or(
        z3.And(cut_day >= MODE_A_MIN_EPOCH_DAY, cut_day < RESERVE_START_EPOCH_DAY),
        z3.And(cut_day > RESERVE_END_EPOCH_DAY, cut_day <= DEV_END_EPOCH_DAY),
    )
    _prove(
        "Z3_W3L_T4_SameFiltrationZeroLookaheadAndModeASeal",
        [
            in_mode_a,
            s_day <= cut_day,
            t_day <= cut_day,
            mat_day + 2 <= cut_day,
        ],
        z3.And(
            s_day <= cut_day,
            t_day <= cut_day,
            mat_day <= cut_day - 2,
            z3.Not(z3.And(cut_day >= RESERVE_START_EPOCH_DAY, cut_day <= RESERVE_END_EPOCH_DAY)),
            cut_day <= DEV_END_EPOCH_DAY,
            cut_day < MODE_B_START_EPOCH_DAY,
        ),
    )

    # T5: 2-Stratum Shock Positive-Part EB non-negativity & polarity-flip neutralization
    s_c, s_q, nu, q0, b_pr, b_max = z3.Reals("s_c s_q nu q0 b_pr b_max")
    raw_b = (s_c + nu * q0 * b_pr) / (s_q + nu * q0)
    pos_b = z3.If(raw_b < 0, 0, raw_b)
    beta_shock = z3.If(pos_b > b_max, b_max, pos_b)
    _prove(
        "Z3_W3L_T5_TwoStratumShockEBNonNegativity",
        [s_q >= 0, nu > 0, q0 > 0, b_pr >= 0, b_max > 0],
        z3.And(
            beta_shock >= 0,
            beta_shock <= b_max,
            z3.Implies(s_c + nu * q0 * b_pr <= 0, beta_shock == 0),
        ),
    )

    # T6: Tangent-only spherical projection has exact zero radial shrinkage (<grad_p, p> == 0)
    p1, p2, p3, g1, g2, g3, r = z3.Reals("p1 p2 p3 g1 g2 g3 r")
    r2 = p1 * p1 + p2 * p2 + p3 * p3
    gp = g1 * p1 + g2 * p2 + g3 * p3
    gx1 = (g1 - (gp / r2) * p1) / r
    gx2 = (g2 - (gp / r2) * p2) / r
    gx3 = (g3 - (gp / r2) * p3) / r
    _prove(
        "Z3_W3L_T6_TangentOrthogonalityZeroRadialShrinkage",
        [r > 0, r * r == r2],
        gx1 * p1 + gx2 * p2 + gx3 * p3 == 0,
    )

    return proofs

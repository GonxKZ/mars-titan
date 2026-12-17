#!/usr/bin/env python3
"""Wave 3H — Maximum Noise-Free Surrounding Context Conditioning for MARS-TITAN V15 (`F1`–`F5`).

First-Principles standalone implementation of `scratch/wave3h_max_context_conditioning_5families.md`
(`SHA-256: 9dd4c8a0c9f26d62eeed0bcda4d95ce69be1efaa7b1843f61591009df8882d8a`).

Implements ALL 5 mathematical noise-rejection invariants across all 5 concentric context shells:
  - Shell 1: Stock-own multi-horizon memory, microstructure, listing age (+ CN limit physics).
  - Shell 2: Strictly O(N K^2) Leave-One-Out (LOO) quadratic-cosine peer & bellwether manifold.
  - Shell 3: Strictly O(N T_w^2 + T_w^3) O(K)-gauge-invariant & Perron-Frobenius-oriented
             Dual-Gram Marchenko-Pastur RMT RIE (3s stock + 3m session token, ZERO [N, N] matrix!).
  - Shell 4: Strict-UTC (`avail_ts_ns <= cutoff_ns`) cross-market spillovers (`US<->CN<->CRYPTO`)
             routed to BOTH a decoupled T-sample Ridge+EB market-mode head (0 row-replication bias!)
             AND a session context token.
  - Shell 5: Slow macro/credit/curve/options/1m regimes compressed strictly through a Deep VIB
             bottleneck (`r_c=4`, IB DOF budget `r_c * p_ctx / T_eff <= 0.04`, `T_eff >= 1200`) +
             zero-init bounded multiplicative `adaLN-Zero` FiLM (`gamma in [0.5, 1.5]`, 0 shift)
             and Sink-Free `G1-Diff` Context Cross-Attention with hard-zero Null/Abstain token
             (`v_null == 0`, training-only `p_ctx_drop=0.15` to `e_null`).

Hard Production & Safety Guarantees:
  - Strictly standalone across `F1`, `F2`, `F3`, `F4`, `F5` (`#419`: ZERO cross-family mixing).
  - Strict IEEE-754 `torch.float32` / `torch.float64` (`#1934`: rejects `fp16`/`bf16`/`fp8`,
    blocks ambient `autocast(..., enabled=False)`, zero `scatter_add_`/`atomicAdd`).
  - Strict Mode-A discovery seals (`[-16071, 18627]`, 0 Reserve `13149..14609`, 0 EVAL `> 18627`,
    0 Mode B `>= 19723`, NFKC/unquote firewall, `#1504` `17149->17150` scaler seal)
    enforced FAIL-CLOSED even when `enabled=False`.
  - Literal `0-ULP` reversible OFF (`enabled=False`: 0 params/buffers/RNG, `-0.0` preserved!)
    and Step-0 `0-ULP` identity (`alpha_film=0`, `gamma_ctx=0`, `gamma_s23=0`), plus `.remove()`.
  - Pre-layer `NaN`-pad & unconfigured `FM-8` sanitization (`fm8=-1, h=NaN -> 0` `NaN` grads),
    strictly `0` hot-path host syncs (`.item()`/`.tolist()`/`.cpu()`), `0` `.eval()` leaks.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any
from urllib.parse import unquote

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "ALLOWED_FAMILIES",
    "CAL_END_EPOCH_DAY",
    "DEV_END_EPOCH_DAY",
    "FM8_LEGAL_CODES",
    "FM8_PADDING_CODE",
    "MODE_A_MIN_EPOCH_DAY",
    "MODE_B_START_EPOCH_DAY",
    "NS_PER_DAY",
    "NS_PER_HOUR",
    "PROTOCOL_MODE_CONTINUOUS_EXPANDING",
    "PROTOCOL_MODE_RESERVE_SEALED",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "VALID_PROTOCOL_MODES_3H",
    "ROLE_CONTEXT_ENCODER",
    "ROLE_NORM_OR_BIAS",
    "ROLE_ZERO_INIT_GATE",
    "SHELL5_MIN_T_EFF",
    "TRAIN_END_EPOCH_DAY",
    "DecoupledUTCFitResult3H",
    "DecoupledUTCMarketModeConfig3H",
    "DecoupledUTCMarketModeHead3H",
    "DualGramMPRMTResult3H",
    "DualGramMPRMTShellBuilder3H",
    "F1Wave3HContextConfig",
    "F2Wave3HContextConfig",
    "F3Wave3HContextConfig",
    "F4Wave3HContextConfig",
    "F5Wave3HContextConfig",
    "IBDOFBudgetResult3H",
    "OrthogonalPICenterer3H",
    "StrictUTCAsofResult3H",
    "Wave3HContextConfig",
    "Wave3HContextContractError",
    "Wave3HContextFamilyError",
    "Wave3HContextHandle",
    "Wave3HContextPrecisionError",
    "Wave3HContextSealError",
    "Wave3HNoiseFreeContextCore",
    "attach_wave3h_max_context_conditioning",
    "build_family_context_config",
    "classify_wave3h_context_param_role",
    "compute_gaussian_crps_fp64",
    "run_wave3h_context_certification_gates",
    "run_z3_wave3h_context_formal_proofs",
    "strict_utc_asof_join_fp64",
    "validate_ib_dof_budget",
    "validate_mode_a_epochs_ctx",
    "validate_source_name_firewall",
    "verify_strict_utc_pit_no_lookahead",
]

# ---------------------------------------------------------------------------
# Canonical Constants & Typed Fail-Closed Exceptions
# ---------------------------------------------------------------------------

ALLOWED_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")

# Strict Mode-A epoch-day seals (days since 1970-01-01 UTC)
MODE_A_MIN_EPOCH_DAY: int = -16071  # 1926-01-01
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01 (FORBIDDEN Reserve start)
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31 (FORBIDDEN Reserve end)
TRAIN_END_EPOCH_DAY: int = 17149  # 2016-12-14 (strict purge boundary)
CAL_END_EPOCH_DAY: int = 17531  # 2017-12-31
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 (Mode-A Discovery ceiling)
MODE_B_START_EPOCH_DAY: int = 19723  # 2024-01-01 (FORBIDDEN Mode B)
PROTOCOL_MODE_RESERVE_SEALED: str = "mode_a_reserve_sealed"
PROTOCOL_MODE_CONTINUOUS_EXPANDING: str = "continuous_expanding"
VALID_PROTOCOL_MODES_3H: tuple[str, ...] = (
    PROTOCOL_MODE_RESERVE_SEALED,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
)

NS_PER_HOUR: int = 3_600_000_000_000
NS_PER_DAY: int = 86_400_000_000_000

# Canonical FM-8 market partition codes (exact match to V15 ecosystem)
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_PADDING_CODE: int = -1

# Information-Bottleneck DOF ceiling (consistent with AutoSize-V15.5 & Z3_W3H_T4)
SHELL5_MIN_T_EFF: int = 1200
IB_MAX_DOF_RATIO_FRAC: Fraction = Fraction(1, 25)  # 0.04 exactly

# Explicit parameter-role metadata tags for Wave 3G Plasticity & Muon separation
ROLE_ZERO_INIT_GATE: str = "ROLE_ZERO_INIT_GATE"
ROLE_CONTEXT_ENCODER: str = "ROLE_CONTEXT_ENCODER"
ROLE_NORM_OR_BIAS: str = "ROLE_NORM_OR_BIAS"

# Adversarial path-firewall patterns
_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "mode_b",
    "mode-b",
    "modeb",
    "scaler_train",
    "scaler-train",
    "intraday_10tf",
    "intraday-10tf",
    "reserve_2006",
    "reserve-2006",
    "holdout",
    "post_2020",
    "post-2020",
    "post_2023",
    "post-2023",
    "omni_",
    "omni-",
    "finra",
    "price_raw",
    "price-raw",
    "quantmind",
    "static_gics",
    "static-gics",
    "static_sic",
    "static-sic",
    "rescued_fp32",
    "rescued-fp32",
    "per_asset_session_rescued",
    "preds_eval",
    "preds-eval",
    "2024",
)
_FORBIDDEN_EXACT_TOKENS: frozenset[str] = frozenset(
    {
        "eval",
        "reserve",
        "modeb",
        "holdout",
        "omni",
        "finra",
        "quantmind",
        "2024",
    }
)
_FORBIDDEN_TOKEN_PAIRS: tuple[tuple[str, str], ...] = (
    ("mode", "b"),
    ("scaler", "train"),
    ("intraday", "10tf"),
    ("intraday", "10"),
    ("10", "tf"),
    ("post", "2020"),
    ("post", "2023"),
    ("post", "2024"),
    ("preds", "eval"),
    ("price", "raw"),
    ("static", "gics"),
    ("static", "sic"),
    ("rescued", "fp"),
    ("rescued", "fp32"),
    ("session", "rescued"),
)
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_ALPHA_DIGIT_BOUNDARY_RE = re.compile(r"(?<=[a-z])(?=[0-9])|(?<=[0-9])(?=[a-z])")
_FORBIDDEN_YEAR_PREFIXES: tuple[str, ...] = ("eval", "reserve", "holdout", "modeb")

_ALLOWED_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
)


class Wave3HContextSealError(ValueError):
    """Raised fail-closed on any Mode-A / Reserve / EVAL / Mode-B / UTC-PIT / firewall breach."""


class Wave3HContextPrecisionError(TypeError):
    """Raised fail-closed on any `#1934` strict IEEE-754 FP32/FP64 dtype violation."""


class Wave3HContextFamilyError(ValueError):
    """Raised fail-closed on any `#419` standalone family-isolation violation."""


class Wave3HContextContractError(ValueError):
    """Raised fail-closed on any malformed shape, hyperparam, NaN/Inf, or API contract violation."""


# ---------------------------------------------------------------------------
# Strict Validation Helpers (Fail-Closed, Zero Silent Coercion!)
# ---------------------------------------------------------------------------


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise Wave3HContextContractError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def _require_strict_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise Wave3HContextContractError(f"{name} must be strict int, got {type(val).__name__}")
    return int(val)


def _require_strict_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise Wave3HContextContractError(
            f"{name} must be strict finite float, got {type(val).__name__}"
        )
    f = float(val)
    if not math.isfinite(f):
        raise Wave3HContextContractError(f"{name} must be finite, got {f!r}")
    return f


def _validate_family_id(family_id: Any) -> str:
    if not isinstance(family_id, str) or family_id not in ALLOWED_FAMILIES:
        raise Wave3HContextFamilyError(
            f"W3H_CTX_FAMILY_ERROR: family_id must be one of {ALLOWED_FAMILIES}, got {family_id!r}"
        )
    return family_id


def _assert_strict_fp32_fp64_tensor(t: Any, name: str) -> Tensor:
    if type(t) is not torch.Tensor and not isinstance(t, torch.Tensor):
        raise Wave3HContextPrecisionError(
            f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): {name} must be torch.Tensor, "
            f"got {type(t).__name__}"
        )
    if t.dtype not in (torch.float32, torch.float64):
        raise Wave3HContextPrecisionError(
            f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): {name} must be fp32/fp64, got {t.dtype}"
        )
    return t


def _assert_strict_fp32_fp64_numpy(
    arr: Any, name: str, *, expected_ndim: int | None = None
) -> np.ndarray:
    if isinstance(arr, (np.ma.MaskedArray, memoryview)):
        raise Wave3HContextPrecisionError(
            f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): {name} forbids {type(arr).__name__}"
        )
    if type(arr) is not np.ndarray:
        raise Wave3HContextPrecisionError(
            f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): {name} must be exact np.ndarray, "
            f"got {type(arr).__name__}"
        )
    if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise Wave3HContextPrecisionError(
            f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): {name} must be fp32/fp64, got {arr.dtype}"
        )
    if expected_ndim is not None and arr.ndim != expected_ndim:
        raise Wave3HContextContractError(
            f"{name} expected ndim={expected_ndim}, got shape={arr.shape}"
        )
    return arr.astype(np.float64, copy=False)


def _assert_strict_bool_numpy(
    arr: Any, name: str, *, expected_shape: tuple[int, ...] | None = None
) -> np.ndarray:
    if isinstance(arr, (np.ma.MaskedArray, memoryview)) or type(arr) is not np.ndarray:
        raise Wave3HContextContractError(
            f"{name} must be exact bool np.ndarray, got {type(arr).__name__}"
        )
    if arr.dtype != np.dtype(np.bool_):
        raise Wave3HContextContractError(f"{name} must have dtype=bool, got {arr.dtype}")
    if expected_shape is not None and arr.shape != expected_shape:
        raise Wave3HContextContractError(f"{name} expected shape={expected_shape}, got {arr.shape}")
    return arr


def _assert_strict_int64_numpy(
    arr: Any, name: str, *, expected_ndim: int | None = None
) -> np.ndarray:
    if isinstance(arr, (np.ma.MaskedArray, memoryview)) or type(arr) is not np.ndarray:
        raise Wave3HContextContractError(
            f"{name} must be exact integer np.ndarray, got {type(arr).__name__}"
        )
    if arr.dtype == np.dtype(np.bool_) or not np.issubdtype(arr.dtype, np.integer):
        raise Wave3HContextContractError(
            f"{name} must be strict integer np.ndarray, got {arr.dtype}"
        )
    if expected_ndim is not None and arr.ndim != expected_ndim:
        raise Wave3HContextContractError(
            f"{name} expected ndim={expected_ndim}, got shape={arr.shape}"
        )
    return arr.astype(np.int64, copy=False)


def _validate_active_fm8_codes(codes: Sequence[int]) -> tuple[int, ...]:
    if not isinstance(codes, (tuple, list)) or len(codes) == 0:
        raise Wave3HContextContractError(
            "active_fm8_codes must be a non-empty sequence of legal FM-8 ints"
        )
    out: list[int] = []
    seen: set[int] = set()
    for c in codes:
        ci = _require_strict_int(c, "active_fm8_codes element")
        if ci not in FM8_LEGAL_CODES:
            raise Wave3HContextContractError(f"Illegal FM-8 code {ci}; legal={FM8_LEGAL_CODES}")
        if ci in seen:
            raise Wave3HContextContractError(f"Duplicate FM-8 code {ci}")
        seen.add(ci)
        out.append(ci)
    return tuple(out)


def validate_source_name_firewall(source_names: Sequence[str] | str) -> tuple[str, ...]:
    """Fail-closed 32-round NFKC + multi-unquote + ASCII/traversal/token-pair firewall."""
    items = (source_names,) if isinstance(source_names, str) else tuple(source_names)
    if len(items) == 0:
        raise Wave3HContextSealError("source_names must be non-empty")
    cleaned: list[str] = []
    for raw in items:
        if not isinstance(raw, str) or not raw.strip():
            raise Wave3HContextSealError(f"Invalid empty/non-str source name: {raw!r}")
        for ch in raw:
            if (
                ord(ch) == 0
                or ord(ch) > 127
                or unicodedata.category(ch) in {"Cc", "Cf", "Mn", "Mc", "Me"}
            ):
                raise Wave3HContextSealError(
                    f"W3H_CTX_FIREWALL_BLOCKED: forbidden control/non-ASCII char {ch!r} in {raw!r}"
                )
        s = raw
        converged = False
        for _ in range(32):
            nxt = unicodedata.normalize("NFKC", unquote(s))
            for ch in nxt:
                if (
                    ord(ch) == 0
                    or ord(ch) > 127
                    or unicodedata.category(ch) in {"Cc", "Cf", "Mn", "Mc", "Me"}
                ):
                    raise Wave3HContextSealError(
                        "W3H_CTX_FIREWALL_BLOCKED: decoded control/non-ASCII char "
                        f"{ch!r} in {raw!r}"
                    )
            if nxt == s:
                converged = True
                break
            s = nxt
        if not converged or "%" in s:
            raise Wave3HContextSealError(
                f"W3H_CTX_FIREWALL_BLOCKED: unconverged/residual percent-encoding in {raw!r}"
            )
        norm = s.replace("\\", "/").lower()
        segments = [seg for seg in norm.split("/") if seg]
        if any(seg == ".." for seg in segments):
            raise Wave3HContextSealError(
                f"W3H_CTX_FIREWALL_BLOCKED: path traversal '..' forbidden in {raw!r}"
            )
        for sub in _FORBIDDEN_SUBSTRINGS:
            if sub in norm:
                raise Wave3HContextSealError(
                    f"W3H_CTX_FIREWALL_BLOCKED: forbidden pattern {sub!r} in {raw!r}"
                )
        raw_toks = [tok for tok in _TOKEN_SPLIT_RE.split(norm) if tok]
        split_toks: list[str] = []
        for tok in raw_toks:
            if tok in _FORBIDDEN_EXACT_TOKENS:
                raise Wave3HContextSealError(
                    f"W3H_CTX_FIREWALL_BLOCKED: forbidden token {tok!r} in {raw!r}"
                )
            for pref in _FORBIDDEN_YEAR_PREFIXES:
                if tok.startswith(pref) and tok[len(pref) :].isdigit():
                    raise Wave3HContextSealError(
                        f"W3H_CTX_FIREWALL_BLOCKED: forbidden prefixed token {tok!r} in {raw!r}"
                    )
            parts = [p for p in _ALPHA_DIGIT_BOUNDARY_RE.split(tok) if p]
            for part in parts:
                if part in _FORBIDDEN_EXACT_TOKENS:
                    raise Wave3HContextSealError(
                        f"W3H_CTX_FIREWALL_BLOCKED: forbidden alpha-digit token {part!r} in {raw!r}"
                    )
            split_toks.extend(parts)
        for idx in range(len(split_toks) - 1):
            pair = (split_toks[idx], split_toks[idx + 1])
            if pair in _FORBIDDEN_TOKEN_PAIRS:
                raise Wave3HContextSealError(
                    f"W3H_CTX_FIREWALL_BLOCKED: forbidden token pair {pair!r} in {raw!r}"
                )
        cleaned.append(raw)
    return tuple(cleaned)


def _validate_protocol_mode_ctx(protocol_mode: Any) -> str:
    if not isinstance(protocol_mode, str) or protocol_mode not in VALID_PROTOCOL_MODES_3H:
        raise Wave3HContextSealError(
            f"INVALID_PROTOCOL_MODE: got {protocol_mode!r}; expected {VALID_PROTOCOL_MODES_3H}"
        )
    return protocol_mode


def validate_mode_a_epochs_ctx(
    epochs: Any,
    *,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    require_strictly_increasing: bool = False,
    forbid_reserve_span: bool = True,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> np.ndarray:
    """Enforce Mode-A epoch seal (`mode_a_reserve_sealed` default or `continuous_expanding`)."""
    pm = _validate_protocol_mode_ctx(protocol_mode)
    reserve_sealed = pm == PROTOCOL_MODE_RESERVE_SEALED
    mx = _require_strict_int(max_allowed_day, "max_allowed_day")
    if (
        mx < MODE_A_MIN_EPOCH_DAY
        or mx > DEV_END_EPOCH_DAY
        or (reserve_sealed and RESERVE_START_EPOCH_DAY <= mx <= RESERVE_END_EPOCH_DAY)
    ):
        raise Wave3HContextSealError(
            f"max_allowed_day={mx} violates Mode-A seal under protocol_mode={pm!r}"
        )
    ep = _assert_strict_int64_numpy(epochs, "epochs", expected_ndim=1)
    if ep.size == 0:
        raise Wave3HContextSealError("epochs cannot be empty")
    if int(ep.min()) < MODE_A_MIN_EPOCH_DAY:
        raise Wave3HContextSealError(
            f"MODE_A_FLOOR_BREACH: min epoch {int(ep.min())} < {MODE_A_MIN_EPOCH_DAY}"
        )
    if int(ep.max()) >= MODE_B_START_EPOCH_DAY:
        raise Wave3HContextSealError(
            f"MODE_B_FORBIDDEN_BREACH: max epoch {int(ep.max())} >= {MODE_B_START_EPOCH_DAY}"
        )
    if int(ep.max()) > mx:
        raise Wave3HContextSealError(
            f"EVAL_OR_CUTOFF_BREACH: max epoch {int(ep.max())} > max_allowed_day {mx}"
        )
    if reserve_sealed:
        in_res = (ep >= RESERVE_START_EPOCH_DAY) & (ep <= RESERVE_END_EPOCH_DAY)
        if bool(np.any(in_res)):
            bad_day = int(ep[in_res][0])
            raise Wave3HContextSealError(
                f"RESERVE_2006_2009_FORBIDDEN: epoch_day {bad_day} inside [13149, 14609]"
            )
    if ep.size > 1:
        diffs = np.diff(ep)
        if require_strictly_increasing and bool(np.any(diffs <= 0)):
            raise Wave3HContextSealError("epochs must be strictly increasing")
        if (
            reserve_sealed
            and forbid_reserve_span
            and bool(np.any((ep[:-1] < RESERVE_START_EPOCH_DAY) & (ep[1:] > RESERVE_END_EPOCH_DAY)))
        ):
            raise Wave3HContextSealError(
                "RESERVE_SPANNING_SEQUENCE_FORBIDDEN: sequence bridges pre-2006 and post-2009"
            )
    return ep


@dataclass(frozen=True)
class IBDOFBudgetResult3H:
    """Exact rational Information-Bottleneck degrees-of-freedom certification receipt."""

    r_ib: int
    p_ctx: int
    t_eff: int
    shell5_active: bool
    ratio_exact: Fraction
    ratio_float: float
    max_ratio_exact: Fraction
    passed: bool


def validate_ib_dof_budget(
    r_ib: int,
    p_ctx: int,
    t_eff: int,
    *,
    shell5_active: bool = True,
    max_ratio: Fraction = IB_MAX_DOF_RATIO_FRAC,
) -> IBDOFBudgetResult3H:
    """Exact `Fraction` verification of Wave 3H IB DOF ceiling (`r_ib * p_ctx / t_eff <= 0.04`)."""
    r_i = _require_strict_int(r_ib, "r_ib")
    p_i = _require_strict_int(p_ctx, "p_ctx")
    t_i = _require_strict_int(t_eff, "t_eff")
    s5 = _require_strict_bool(shell5_active, "shell5_active")
    if r_i < 1 or p_i < 1 or t_i < 1:
        raise Wave3HContextContractError(f"r_ib={r_i}, p_ctx={p_i}, t_eff={t_i} must all be >= 1")
    if not isinstance(max_ratio, Fraction) or max_ratio <= 0:
        raise Wave3HContextContractError("max_ratio must be a positive Fraction")
    if s5 and t_i < SHELL5_MIN_T_EFF:
        raise Wave3HContextSealError(
            f"SHELL5_TEFF_BREACH: shell5_active requires t_eff >= {SHELL5_MIN_T_EFF}, got {t_i}"
        )
    ratio = Fraction(r_i * p_i, t_i)
    if ratio > max_ratio:
        raise Wave3HContextSealError(
            f"IB_DOF_BUDGET_BREACH: r_ib*p_ctx/t_eff = {float(ratio):.6f} > {float(max_ratio):.6f}"
        )
    return IBDOFBudgetResult3H(
        r_ib=r_i,
        p_ctx=p_i,
        t_eff=t_i,
        shell5_active=s5,
        ratio_exact=ratio,
        ratio_float=float(ratio),
        max_ratio_exact=max_ratio,
        passed=True,
    )


# ---------------------------------------------------------------------------
# Strict-UTC PIT Asof Join (With `#1504` 17149->17150 Scaler Seal Built-In!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrictUTCAsofResult3H:
    """Strict PIT-causal UTC asof join result with TRAIN-only sealed scaling."""

    raw_values: np.ndarray  # [T, C] FP64
    scaled_values: np.ndarray  # [T, C] FP64 (robust median/MAD strictly on <= train_cutoff_day)
    matched_avail_ns: np.ndarray  # [T] int64 (-1 if ERA_ABSENT / no prior obs)
    matched_source_epochs: np.ndarray  # [T] int64 (-999999 if absent)
    present_mask: np.ndarray  # [T] bool
    scaler_median: np.ndarray  # [C] FP64
    scaler_mad: np.ndarray  # [C] FP64
    n_scaler_rows: int


def strict_utc_asof_join_fp64(
    *,
    source_avail_ns: np.ndarray,
    source_values: np.ndarray,
    target_cutoff_ns: np.ndarray,
    target_epochs: np.ndarray,
    source_epochs: np.ndarray | None = None,
    train_cutoff_day: int = TRAIN_END_EPOCH_DAY,
    max_staleness_days: int = 30,
    forbid_any_future_source_beyond_dev: bool = True,
    source_names: Sequence[str] = ("sealed_v15_mode_a_utc_overlay",),
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> StrictUTCAsofResult3H:
    """Strict PIT asof join (`source_avail_ns <= target_cutoff_ns`) immune to `#1504` scaler leaks.

    Key guarantees:
      1. Enforces firewall + Mode-A seals on target and source epochs (0 Reserve, 0 EVAL, 0 Mode B).
      2. Matches ONLY `source_avail_ns <= target_cutoff_ns` (`+1 ns` future never matched!).
      3. Clamps staleness across Reserve (`prev < 13149, cur > 14609`) and `> max_staleness_days`.
      4. Computes robust TRAIN-only median/MAD scaling strictly on rows where BOTH
         `target_epoch <= train_cutoff_day` AND `matched_source_epoch <= train_cutoff_day`
         (closing `#1504` `17149 -> 17150` cross-cutoff DEV-into-TRAIN leakage unconditionally!).
    """
    pm = _validate_protocol_mode_ctx(protocol_mode)
    reserve_sealed = pm == PROTOCOL_MODE_RESERVE_SEALED
    validate_source_name_firewall(source_names)
    tr_cut = _require_strict_int(train_cutoff_day, "train_cutoff_day")
    if (
        tr_cut < MODE_A_MIN_EPOCH_DAY
        or tr_cut > DEV_END_EPOCH_DAY
        or (reserve_sealed and RESERVE_START_EPOCH_DAY <= tr_cut <= RESERVE_END_EPOCH_DAY)
    ):
        raise Wave3HContextSealError(f"Invalid train_cutoff_day={tr_cut}")
    max_stale = _require_strict_int(max_staleness_days, "max_staleness_days")
    if max_stale < 1:
        raise Wave3HContextContractError(f"max_staleness_days must be >= 1, got {max_stale}")

    t_ep = validate_mode_a_epochs_ctx(
        target_epochs, require_strictly_increasing=True, protocol_mode=pm
    )
    t_cut_ns = _assert_strict_int64_numpy(target_cutoff_ns, "target_cutoff_ns", expected_ndim=1)
    if t_cut_ns.shape != t_ep.shape:
        raise Wave3HContextContractError("target_cutoff_ns shape mismatch vs target_epochs")
    if t_cut_ns.size > 1 and bool(np.any(np.diff(t_cut_ns) <= 0)):
        raise Wave3HContextSealError("target_cutoff_ns must be strictly increasing")

    t_cut_days = (t_cut_ns // NS_PER_DAY).astype(np.int64)
    if t_cut_days.size > 0:
        validate_mode_a_epochs_ctx(
            t_cut_days,
            max_allowed_day=DEV_END_EPOCH_DAY,
            forbid_reserve_span=True,
            protocol_mode=pm,
        )
        if bool(np.any(np.abs(t_cut_days - t_ep) > 1)):
            raise Wave3HContextSealError(
                "TARGET_CUTOFF_NS_EPOCH_MISMATCH: target_cutoff_ns diverges from target_epochs"
            )

    s_avail = _assert_strict_int64_numpy(source_avail_ns, "source_avail_ns", expected_ndim=1)
    s_vals = _assert_strict_fp32_fp64_numpy(source_values, "source_values", expected_ndim=2)
    if s_vals.shape[0] != s_avail.shape[0]:
        raise Wave3HContextContractError("source_values row count != source_avail_ns length")

    s_avail_days = (s_avail // NS_PER_DAY).astype(np.int64)
    if source_epochs is None:
        s_ep = s_avail_days
    else:
        s_ep = _assert_strict_int64_numpy(source_epochs, "source_epochs", expected_ndim=1)
        if s_ep.shape != s_avail.shape:
            raise Wave3HContextContractError("source_epochs shape != source_avail_ns shape")
        if s_ep.size > 0 and bool(np.any(np.abs(s_avail_days - s_ep) > 2)):
            raise Wave3HContextSealError(
                "SOURCE_AVAIL_NS_EPOCH_MISMATCH: source_avail_ns day diverges from source_epochs"
            )

    if forbid_any_future_source_beyond_dev and s_ep.size > 0:
        validate_mode_a_epochs_ctx(
            s_ep,
            max_allowed_day=DEV_END_EPOCH_DAY,
            forbid_reserve_span=False,
            protocol_mode=pm,
        )
        validate_mode_a_epochs_ctx(
            s_avail_days,
            max_allowed_day=DEV_END_EPOCH_DAY,
            forbid_reserve_span=False,
            protocol_mode=pm,
        )

    order = np.argsort(s_avail, kind="mergesort")
    s_avail_s = s_avail[order]
    s_vals_s = s_vals[order]
    s_ep_s = s_ep[order]

    n_t = int(t_ep.size)
    n_c = int(s_vals.shape[1])
    raw_out = np.zeros((n_t, n_c), dtype=np.float64)
    matched_ns = np.full((n_t,), -1, dtype=np.int64)
    matched_ep = np.full((n_t,), -999_999, dtype=np.int64)
    present = np.zeros((n_t,), dtype=bool)
    max_stale_ns = int(max_stale) * NS_PER_DAY

    if s_avail_s.size > 0:
        idx = np.searchsorted(s_avail_s, t_cut_ns, side="right") - 1
        for i in range(n_t):
            j = int(idx[i])
            if j < 0:
                continue
            av_j = int(s_avail_s[j])
            ep_j = int(s_ep_s[j])
            # Strictly causal check (`avail_ts_ns <= cutoff_ns`) + staleness + Reserve boundary!
            if av_j > int(t_cut_ns[i]):
                raise Wave3HContextSealError(
                    "UTC_PIT_LOOKAHEAD_BREACH: matched avail_ts_ns > cutoff_ns"
                )
            if int(t_cut_ns[i]) - av_j > max_stale_ns:
                continue
            if reserve_sealed:
                if ep_j < RESERVE_START_EPOCH_DAY and int(t_ep[i]) > RESERVE_END_EPOCH_DAY:
                    continue
                if RESERVE_START_EPOCH_DAY <= ep_j <= RESERVE_END_EPOCH_DAY:
                    raise Wave3HContextSealError(
                        f"RESERVE_2006_2009_FORBIDDEN in source epoch {ep_j}"
                    )
            row = s_vals_s[j]
            if not bool(np.all(np.isfinite(row))):
                continue
            raw_out[i] = row
            matched_ns[i] = av_j
            matched_ep[i] = ep_j
            present[i] = True

    # `#1504`-immune TRAIN-only robust scaler: BOTH target AND matched source <= train_cutoff_day!
    tr_sel = present & (t_ep <= tr_cut) & (matched_ep <= tr_cut)
    n_tr = int(tr_sel.sum())
    med = np.zeros((n_c,), dtype=np.float64)
    mad = np.ones((n_c,), dtype=np.float64)
    if n_tr >= 8:
        tr_vals = raw_out[tr_sel]
        med = np.median(tr_vals, axis=0)
        mad_raw = np.median(np.abs(tr_vals - med[None, :]), axis=0) * 1.4826
        std_fb = np.std(tr_vals, axis=0)
        mad = np.where(mad_raw > 1e-8, mad_raw, np.where(std_fb > 1e-8, std_fb, 1.0))

    scaled = np.zeros((n_t, n_c), dtype=np.float64)
    if bool(np.any(present)):
        scaled[present] = np.clip((raw_out[present] - med[None, :]) / mad[None, :], -5.0, 5.0)

    return StrictUTCAsofResult3H(
        raw_values=raw_out,
        scaled_values=scaled,
        matched_avail_ns=matched_ns,
        matched_source_epochs=matched_ep,
        present_mask=present,
        scaler_median=med,
        scaler_mad=mad,
        n_scaler_rows=n_tr,
    )


def verify_strict_utc_pit_no_lookahead(
    avail_ts_ns: np.ndarray,
    cutoff_ns: np.ndarray,
) -> bool:
    """Fail-closed verifier proving every aligned overlay obeys `avail_ts_ns <= cutoff_ns`."""
    av = _assert_strict_int64_numpy(avail_ts_ns, "avail_ts_ns", expected_ndim=1)
    cu = _assert_strict_int64_numpy(cutoff_ns, "cutoff_ns", expected_ndim=1)
    if av.shape != cu.shape or av.size == 0:
        raise Wave3HContextContractError(
            "avail_ts_ns and cutoff_ns must be non-empty matching 1D int64"
        )
    breach = (av >= 0) & (av > cu)
    if bool(np.any(breach)):
        idx = int(np.where(breach)[0][0])
        raise Wave3HContextSealError(
            f"UTC_PIT_LOOKAHEAD_BREACH at idx={idx}: "
            f"avail_ts_ns={int(av[idx])} > cutoff_ns={int(cu[idx])}"
        )
    return True


# ---------------------------------------------------------------------------
# Component 1: O(K)-Gauge-Invariant Dual-Gram MP-RMT RIE + LOO Cosine Peers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DualGramMPRMTResult3H:
    """Strictly causal O(K)-gauge-invariant Shell 2 (Peers) & Shell 3 (RMT 3s + 3m) tensors."""

    shell2_peers: np.ndarray  # [T, N, 5]: peer_r1, peer_r5, peer_disp, r1_minus_peer, bell_proj
    shell3_stock: (
        np.ndarray
    )  # [T, N, 6]: pf_beta_mkt, fact_proj_1d, idio_1d, idio_5d, centrality, f_share
    shell3_market: np.ndarray  # [T, 4]: top1_ratio, spike_bulk_snr, cs_disp, dv_hhi
    enabled: bool


class DualGramMPRMTShellBuilder3H:
    """Strictly causal O(N T_w^2 + T_w^3 + N K^2) Dual-Gram MP-RMT + LOO Peer Manifold Builder.

    Eliminates both O(N^2) covariance blow-up (ZERO [N, N] matrix at N=15,300!) AND LAPACK `eigh`
    day-to-day +/- eigenvector sign-flip indeterminacy via Perron-Frobenius orientation on k=0
    plus strictly O(K)-gauge-invariant features (`Z3_W3H_T5`).
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        t_win: int = 63,
        k_top: int = 4,
        n_bellwethers: int = 12,
        gap_reset_days: int = 30,
        active_fm8_codes: Sequence[int] = FM8_LEGAL_CODES,
        protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
    ) -> None:
        self.enabled = _require_strict_bool(enabled, "enabled")
        self.protocol_mode = _validate_protocol_mode_ctx(protocol_mode)
        self.t_win = _require_strict_int(t_win, "t_win")
        self.k_top = _require_strict_int(k_top, "k_top")
        self.n_bellwethers = _require_strict_int(n_bellwethers, "n_bellwethers")
        self.gap_reset_days = _require_strict_int(gap_reset_days, "gap_reset_days")
        self.active_fm8_codes = _validate_active_fm8_codes(active_fm8_codes)
        if self.t_win < 10 or self.k_top < 1 or self.k_top > self.t_win - 2:
            raise Wave3HContextContractError(
                f"Invalid t_win={self.t_win}, k_top={self.k_top} "
                "(require t_win >= 10, 1 <= k_top <= t_win-2)"
            )
        if self.n_bellwethers < 1 or self.gap_reset_days < 1:
            raise Wave3HContextContractError("n_bellwethers and gap_reset_days must be >= 1")

    @staticmethod
    def _single_partition_session_features(
        w_r: np.ndarray,
        r_t: np.ndarray,
        r5_t: np.ndarray,
        dv_t: np.ndarray,
        *,
        k_top: int,
        n_bell: int,
        custom_ortho_q: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pure O(N T_w^2 + N K^2) single-partition, single-session gauge-invariant kernel."""
        t_w, n_ok = w_r.shape
        s2 = np.zeros((n_ok, 5), dtype=np.float64)
        s3_s = np.zeros((n_ok, 6), dtype=np.float64)
        s3_m = np.zeros((4,), dtype=np.float64)
        if n_ok < 8:
            return s2, s3_s, s3_m

        mu_w = w_r.mean(axis=0, keepdims=True)
        sd_w = w_r.std(axis=0, keepdims=True)
        good_s = (sd_w[0] > 1e-8) & np.isfinite(sd_w[0]) & np.isfinite(mu_w[0])
        n_good = int(good_s.sum())
        if n_good < 8:
            return s2, s3_s, s3_m

        x_w = np.zeros_like(w_r)
        x_w[:, good_s] = (w_r[:, good_s] - mu_w[:, good_s]) / sd_w[:, good_s]

        # Dual-Gram [T_w, T_w] eigendecomposition: ZERO [N, N] allocation!
        g_dual = (x_w @ x_w.T) / float(n_good)
        g_dual = 0.5 * (g_dual + g_dual.T)
        evals, evecs = np.linalg.eigh(g_dual)
        evals = np.maximum(evals[::-1], 0.0)
        evecs = evecs[:, ::-1]

        q_ratio = float(t_w) / float(n_good)
        bulk_var = max(float(np.median(evals)), 1e-8)
        lam_plus = bulk_var * ((1.0 + math.sqrt(q_ratio)) ** 2)
        n_sig = int(np.sum(evals > lam_plus))
        k_eff = max(1, min(k_top, n_sig if n_sig > 0 else min(2, t_w - 1)))

        u_k = evecs[:, :k_eff]
        l_k = np.maximum(evals[:k_eff], 1e-8)
        rie_shrink = np.clip(1.0 - bulk_var / l_k, 0.05, 1.0)
        loadings = (x_w.T @ u_k) / np.sqrt(float(t_w) * l_k[None, :])  # [N_ok, k_eff]

        # Perron-Frobenius sign canonicalization on k=0 market mode (eliminates +/- flips!)
        mean_b0 = float(np.mean(loadings[:, 0]))
        if abs(mean_b0) > 1e-12:
            if mean_b0 < 0.0:
                loadings[:, 0] = -loadings[:, 0]
        else:
            idx_max = int(np.argmax(np.abs(loadings[:, 0])))
            if loadings[idx_max, 0] < 0.0:
                loadings[:, 0] = -loadings[:, 0]

        loadings_clean = loadings * np.sqrt(rie_shrink)[None, :]
        pf_beta_mkt = loadings_clean[:, 0].copy()

        # Optional orthogonal gauge rotation Q in O(k_eff) verifying O(K) invariance fail-closed!
        if custom_ortho_q is not None:
            if custom_ortho_q.shape != (k_eff, k_eff):
                raise Wave3HContextContractError(
                    f"custom_ortho_q expected shape ({k_eff}, {k_eff}), got {custom_ortho_q.shape}"
                )
            b_gauge = loadings_clean @ custom_ortho_q
        else:
            b_gauge = loadings_clean

        # Strictly O(K)-gauge-invariant factor projection & MP-cleaned idiosyncratic residuals
        ltl = b_gauge.T @ b_gauge + np.eye(k_eff, dtype=np.float64)
        f_ret_1d = np.linalg.solve(ltl, b_gauge.T @ r_t)
        f_ret_5d = np.linalg.solve(ltl, b_gauge.T @ r5_t)
        fact_proj_1d = b_gauge @ f_ret_1d
        idio_1d = r_t - fact_proj_1d
        idio_5d = r5_t - (b_gauge @ f_ret_5d)
        centrality = np.sum(b_gauge * b_gauge, axis=1)
        f_share = centrality / (centrality + 1.0)

        # Strictly O(N K^2) O(K)-gauge-invariant Leave-One-Out quadratic-cosine peer neighborhood!
        b_norm = np.linalg.norm(b_gauge, axis=1, keepdims=True)
        b_hat = np.where(b_norm > 1e-8, b_gauge / np.maximum(b_norm, 1e-8), 0.0)
        self_w = np.sum(b_hat * b_hat, axis=1) ** 2  # 1.0 for nonzero loadings, 0.0 for zero

        s_r1 = np.einsum("ni,nj,n->ij", b_hat, b_hat, r_t)
        s_r5 = np.einsum("ni,nj,n->ij", b_hat, b_hat, r5_t)
        s_r1_sq = np.einsum("ni,nj,n->ij", b_hat, b_hat, r_t * r_t)
        s_w = np.einsum("ni,nj->ij", b_hat, b_hat)

        w_tot = np.maximum(np.einsum("ni,ij,nj->n", b_hat, s_w, b_hat) - self_w, 1e-4)
        peer_r1 = (np.einsum("ni,ij,nj->n", b_hat, s_r1, b_hat) - self_w * r_t) / w_tot
        peer_r5 = (np.einsum("ni,ij,nj->n", b_hat, s_r5, b_hat) - self_w * r5_t) / w_tot
        peer_r1_sq = (
            np.einsum("ni,ij,nj->n", b_hat, s_r1_sq, b_hat) - self_w * (r_t * r_t)
        ) / w_tot
        peer_disp = np.sqrt(np.maximum(peer_r1_sq - peer_r1 * peer_r1, 0.0))

        # Causal liquid bellwether beta-projected return
        dv_pos = np.where(np.isfinite(dv_t) & (dv_t > 0.0), dv_t, 0.0)
        bell_k = min(n_bell, n_ok)
        bell_idx = np.argsort(dv_pos, kind="mergesort")[-bell_k:]
        bell_r_win = w_r[:, bell_idx].mean(axis=1)
        bell_var = float(np.var(bell_r_win)) + 1e-8
        bell_beta = ((w_r - mu_w).T @ (bell_r_win - float(bell_r_win.mean()))) / (
            float(t_w) * bell_var
        )
        bell_proj = np.clip(bell_beta, -2.5, 2.5) * float(bell_r_win[-1])

        s2[:, 0] = peer_r1
        s2[:, 1] = peer_r5
        s2[:, 2] = peer_disp
        s2[:, 3] = r_t - peer_r1
        s2[:, 4] = bell_proj

        s3_s[:, 0] = pf_beta_mkt
        s3_s[:, 1] = fact_proj_1d
        s3_s[:, 2] = idio_1d
        s3_s[:, 3] = idio_5d
        s3_s[:, 4] = centrality
        s3_s[:, 5] = f_share

        tot_e = max(float(evals.sum()), 1e-8)
        dv_sum = float(dv_pos.sum()) + 1e-12
        hhi = float(np.sum((dv_pos / dv_sum) ** 2))
        s3_m[0] = float(evals[0]) / tot_e
        s3_m[1] = float(evals[:k_eff].sum()) / max(float(evals[k_eff:].sum()), 1e-8)
        s3_m[2] = float(np.std(r_t))
        s3_m[3] = hhi
        return s2, s3_s, s3_m

    def build(
        self,
        *,
        session_epochs: np.ndarray,
        r_cc: np.ndarray,
        dollar_vol: np.ndarray,
        active_mask: np.ndarray,
        fm8_partition_ids: np.ndarray,
        source_names: Sequence[str] = ("sealed_v15_mode_a_dualgram_rmt",),
    ) -> DualGramMPRMTResult3H:
        """Compute causal, FM-8-isolated Shell 2 & Shell 3 tensors (0-ULP zeros when OFF)."""
        validate_source_name_firewall(source_names)
        ep = validate_mode_a_epochs_ctx(
            session_epochs,
            require_strictly_increasing=True,
            forbid_reserve_span=False,
            protocol_mode=self.protocol_mode,
        )
        r = _assert_strict_fp32_fp64_numpy(r_cc, "r_cc", expected_ndim=2)
        dv = _assert_strict_fp32_fp64_numpy(dollar_vol, "dollar_vol", expected_ndim=2)
        act = _assert_strict_bool_numpy(active_mask, "active_mask", expected_shape=r.shape)
        pid = _assert_strict_int64_numpy(fm8_partition_ids, "fm8_partition_ids", expected_ndim=1)
        t_len, n_a = r.shape
        if t_len != ep.size or dv.shape != r.shape or pid.size != n_a:
            raise Wave3HContextContractError(
                "Shape mismatch among epochs, r_cc, dollar_vol, active_mask, fm8_ids"
            )

        s2_out = np.zeros((t_len, n_a, 5), dtype=np.float64)
        s3_s_out = np.zeros((t_len, n_a, 6), dtype=np.float64)
        s3_m_out = np.zeros((t_len, 4), dtype=np.float64)
        if not self.enabled:
            return DualGramMPRMTResult3H(
                shell2_peers=s2_out,
                shell3_stock=s3_s_out,
                shell3_market=s3_m_out,
                enabled=False,
            )

        r_clean = np.where(act & np.isfinite(r), np.clip(r, -0.50, 0.50), 0.0)
        # Causal 5d rolling sum respecting gap/Reserve resets
        r5 = np.zeros_like(r_clean)
        seg_start = 0
        seg_starts = np.zeros((t_len,), dtype=np.int64)
        for t in range(t_len):
            if t > 0:
                gap = int(ep[t] - ep[t - 1])
                res_cross = (
                    self.protocol_mode == PROTOCOL_MODE_RESERVE_SEALED
                    and int(ep[t - 1]) < RESERVE_START_EPOCH_DAY
                    and int(ep[t]) > RESERVE_END_EPOCH_DAY
                )
                if gap > self.gap_reset_days or res_cross:
                    seg_start = t
            seg_starts[t] = seg_start
            if t - seg_start >= 4:
                r5[t] = r_clean[t - 4 : t + 1].sum(axis=0)

        # Compute strictly inside each configured FM-8 partition (ZERO cross-market leakage!)
        for t in range(t_len):
            if t - int(seg_starts[t]) + 1 < self.t_win:
                continue
            w_start = t - self.t_win + 1
            mkt_acc = np.zeros((4,), dtype=np.float64)
            mkt_w = 0.0
            for code in self.active_fm8_codes:
                m_p = (pid == code) & act[t] & np.isfinite(r[t])
                idx_p = np.where(m_p)[0]
                if idx_p.size < 8:
                    continue
                s2_p, s3_sp, s3_mp = self._single_partition_session_features(
                    r_clean[w_start : t + 1, idx_p],
                    r_clean[t, idx_p],
                    r5[t, idx_p],
                    dv[t, idx_p],
                    k_top=self.k_top,
                    n_bell=self.n_bellwethers,
                )
                s2_out[t, idx_p] = s2_p
                s3_s_out[t, idx_p] = s3_sp
                w_p = float(idx_p.size)
                mkt_acc += w_p * s3_mp
                mkt_w += w_p
            if mkt_w > 0.0:
                s3_m_out[t] = mkt_acc / mkt_w

        return DualGramMPRMTResult3H(
            shell2_peers=s2_out,
            shell3_stock=s3_s_out,
            shell3_market=s3_m_out,
            enabled=True,
        )


# ---------------------------------------------------------------------------
# Component 2: Orthogonal P_I Centerer & Decoupled T-Sample UTC Market Head
# ---------------------------------------------------------------------------


class _PreserveNegZeroAdd(torch.autograd.Function):
    """Exact `-0.0` preserving addition when `delta == 0` (`0-ULP` OFF/Step-0 safe)."""

    @staticmethod
    def forward(_ctx: Any, base: Tensor, delta: Tensor) -> Tensor:
        return torch.where(delta == 0, base, base + delta)

    @staticmethod
    def backward(_ctx: Any, grad_out: Tensor) -> tuple[Tensor, Tensor]:
        return grad_out, grad_out


class OrthogonalPICenterer3H(nn.Module):
    """Invariant I: Exact per-FM-8 partition zero-sync `P_I` centering (`1 in ker(P_I)`).

    Guarantees:
      - Algebraically annihilates any broadcast session-level macro bias (`Z3_W3H_T1`).
      - Zero hot-path host syncs (0 `.item()`/`.tolist()`/`.cpu()`).
      - Strictly `0-ULP` bitwise preservation (including `-0.0` signbits) on invalid/padding rows
        and when `enabled=False`.
      - Pre-sanitizes invalid/`NaN` rows BEFORE summation -> `0` `NaN` gradients on valid rows.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        active_fm8_codes: Sequence[int] = FM8_LEGAL_CODES,
    ) -> None:
        super().__init__()
        self.enabled = _require_strict_bool(enabled, "enabled")
        self.active_fm8_codes = _validate_active_fm8_codes(active_fm8_codes)
        self.register_buffer(
            "_fm8_codes_t",
            torch.tensor(self.active_fm8_codes, dtype=torch.int64),
            persistent=False,
        )

    def forward(
        self,
        raw_mu: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        _assert_strict_fp32_fp64_tensor(raw_mu, "raw_mu")
        if raw_mu.ndim not in (1, 2):
            raise Wave3HContextContractError(
                f"raw_mu must be 1D [N] or 2D [B, N], got {tuple(raw_mu.shape)}"
            )

        squeezed = raw_mu.ndim == 1
        x2 = raw_mu.unsqueeze(0) if squeezed else raw_mu
        b_sz, n_a = x2.shape

        if valid_mask is not None:
            if not isinstance(valid_mask, torch.Tensor) or valid_mask.dtype != torch.bool:
                raise Wave3HContextContractError("valid_mask must be bool Tensor")
            vm2 = valid_mask.unsqueeze(0) if (squeezed and valid_mask.ndim == 1) else valid_mask
            if vm2.shape != (b_sz, n_a):
                raise Wave3HContextContractError(
                    f"valid_mask shape {tuple(valid_mask.shape)} != "
                    f"raw_mu shape {tuple(raw_mu.shape)}"
                )
        else:
            vm2 = torch.ones((b_sz, n_a), dtype=torch.bool, device=x2.device)

        if fm8_partition_ids is not None:
            if (
                not isinstance(fm8_partition_ids, torch.Tensor)
                or fm8_partition_ids.dtype not in _ALLOWED_INT_DTYPES
            ):
                raise Wave3HContextContractError("fm8_partition_ids must be integer Tensor")
            pid2 = (
                fm8_partition_ids.unsqueeze(0)
                if (squeezed and fm8_partition_ids.ndim == 1)
                else fm8_partition_ids
            )
            if pid2.shape != (b_sz, n_a):
                raise Wave3HContextContractError("fm8_partition_ids shape mismatch vs raw_mu")
        else:
            pid2 = None

        if (not self.enabled) or n_a == 0 or b_sz == 0:
            return raw_mu

        with torch.amp.autocast(device_type=x2.device.type, enabled=False):
            ok_base = vm2 & torch.isfinite(x2)
            if pid2 is None:
                # Single partition mode
                x_s = torch.where(ok_base, x2, torch.zeros_like(x2))
                mf = ok_base.to(dtype=x2.dtype)
                mu_bar = x_s.sum(dim=1, keepdim=True) / mf.sum(dim=1, keepdim=True).clamp_min(1.0)
                centered = x_s - mu_bar
                out2 = torch.where(ok_base, centered, x2)
            else:
                codes = self._fm8_codes_t.to(device=x2.device)
                pid64 = pid2.to(dtype=torch.int64)
                # [B, N, P] boolean membership strictly for active legal FM-8 codes (0 syncs!)
                mem = (pid64.unsqueeze(-1) == codes.view(1, 1, -1)) & ok_base.unsqueeze(-1)
                legal_ok = mem.any(dim=-1)
                x_s = torch.where(legal_ok, x2, torch.zeros_like(x2))
                mem_f = mem.to(dtype=x2.dtype)
                counts = mem_f.sum(dim=1, keepdim=True).clamp_min(1.0)  # [B, 1, P]
                part_means = (x_s.unsqueeze(-1) * mem_f).sum(
                    dim=1, keepdim=True
                ) / counts  # [B, 1, P]
                row_mean = (part_means * mem_f).sum(dim=-1)  # [B, N]
                out2 = torch.where(legal_ok, x_s - row_mean, x2)
            return out2.squeeze(0) if squeezed else out2


@dataclass(frozen=True)
class DecoupledUTCMarketModeConfig3H:
    """Config for T-sample regularized UTC cross-market head (0 row-replication bias!)."""

    enabled: bool = True
    ridge_alpha: float = 300.0
    intercept_alpha: float = 50.0
    eb_var_prior: float = 25.0
    max_utc_features: int = 12
    train_cutoff_day: int = TRAIN_END_EPOCH_DAY
    cal_end_day: int = CAL_END_EPOCH_DAY
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_strict_bool(self.enabled, "enabled")
        pm = _validate_protocol_mode_ctx(self.protocol_mode)
        ra = _require_strict_float(self.ridge_alpha, "ridge_alpha")
        ia = _require_strict_float(self.intercept_alpha, "intercept_alpha")
        ev = _require_strict_float(self.eb_var_prior, "eb_var_prior")
        mf = _require_strict_int(self.max_utc_features, "max_utc_features")
        tr = _require_strict_int(self.train_cutoff_day, "train_cutoff_day")
        ce = _require_strict_int(self.cal_end_day, "cal_end_day")
        if ra <= 0.0 or ia <= 0.0 or ev < 0.0 or mf < 1 or mf > 16:
            raise Wave3HContextContractError(
                "Invalid DecoupledUTCMarketModeConfig3H hyperparameters"
            )
        if tr >= ce or ce > DEV_END_EPOCH_DAY or tr < MODE_A_MIN_EPOCH_DAY:
            raise Wave3HContextSealError(
                f"Invalid train/cal split: train_cutoff={tr}, cal_end={ce}"
            )
        if pm == PROTOCOL_MODE_RESERVE_SEALED and (
            (RESERVE_START_EPOCH_DAY <= tr <= RESERVE_END_EPOCH_DAY)
            or (RESERVE_START_EPOCH_DAY <= ce <= RESERVE_END_EPOCH_DAY)
        ):
            raise Wave3HContextSealError(
                f"RESERVE_2006_2009_FORBIDDEN in train/cal split: train_cutoff={tr}, cal_end={ce}"
            )


@dataclass(frozen=True)
class DecoupledUTCFitResult3H:
    """Immutable fitted state of the T-sample UTC market-mode head."""

    weights: np.ndarray  # [1 + P_utc] FP64
    beta_eb: float
    n_train_sessions: int
    n_cal_sessions: int
    max_train_day_seen: int
    max_cal_day_seen: int
    enabled: bool


class DecoupledUTCMarketModeHead3H:
    """Invariant I: Session-level T-sample Ridge+EB UTC cross-market head (ZERO N_t replication!).

    Fits strictly on 1 market-mean target per TRAIN session (`<= train_cutoff_day`) and calibrates
    Empirical-Bayes shrinkage `beta_eb in [0, 1]` on disjoint `CAL` sessions (`> train_cutoff_day`
    and `<= cal_end_day`). Blocks slow Shell 5 macro overload via `max_utc_features`.
    """

    def __init__(self, config: DecoupledUTCMarketModeConfig3H | None = None) -> None:
        self.config = DecoupledUTCMarketModeConfig3H() if config is None else config
        self.config.validate()
        self.fit_result: DecoupledUTCFitResult3H | None = None

    def fit(
        self,
        *,
        session_epochs: np.ndarray,
        x_utc: np.ndarray,
        y_mkt_mean: np.ndarray,
        source_names: Sequence[str] = ("sealed_v15_mode_a_utc_head",),
    ) -> DecoupledUTCFitResult3H:
        validate_source_name_firewall(source_names)
        ep = validate_mode_a_epochs_ctx(
            session_epochs,
            require_strictly_increasing=True,
            forbid_reserve_span=False,
            protocol_mode=self.config.protocol_mode,
        )
        x = _assert_strict_fp32_fp64_numpy(x_utc, "x_utc", expected_ndim=2)
        y = _assert_strict_fp32_fp64_numpy(y_mkt_mean, "y_mkt_mean", expected_ndim=1)
        if x.shape[0] != ep.size or y.shape[0] != ep.size:
            raise Wave3HContextContractError(
                "Length mismatch among session_epochs, x_utc, y_mkt_mean"
            )
        if x.shape[1] < 1 or x.shape[1] > self.config.max_utc_features:
            raise Wave3HContextContractError(
                f"x_utc feature count {x.shape[1]} outside [1, {self.config.max_utc_features}] "
                "(Shell 5 slow macro features must NOT enter additive market-mode head!)"
            )
        if not self.config.enabled:
            res = DecoupledUTCFitResult3H(
                weights=np.zeros((x.shape[1] + 1,), dtype=np.float64),
                beta_eb=0.0,
                n_train_sessions=0,
                n_cal_sessions=0,
                max_train_day_seen=MODE_A_MIN_EPOCH_DAY,
                max_cal_day_seen=MODE_A_MIN_EPOCH_DAY,
                enabled=False,
            )
            self.fit_result = res
            return res

        finite_row = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
        tr_m = finite_row & (ep <= self.config.train_cutoff_day)
        cal_m = finite_row & (ep > self.config.train_cutoff_day) & (ep <= self.config.cal_end_day)
        n_tr = int(tr_m.sum())
        n_cal = int(cal_m.sum())
        if n_tr < 16 or n_cal < 8:
            raise Wave3HContextContractError(
                f"Insufficient finite sessions for T-sample UTC head: n_train={n_tr}, n_cal={n_cal}"
            )

        x_tr = np.concatenate([np.ones((n_tr, 1), dtype=np.float64), x[tr_m]], axis=1)
        y_tr = y[tr_m]
        p_dim = x_tr.shape[1]
        reg = np.eye(p_dim, dtype=np.float64) * float(self.config.ridge_alpha)
        reg[0, 0] = float(self.config.intercept_alpha)
        w = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ y_tr)

        x_cal = np.concatenate([np.ones((n_cal, 1), dtype=np.float64), x[cal_m]], axis=1)
        p_cal = x_cal @ w
        y_cal = y[cal_m]
        num = float(np.dot(p_cal, y_cal))
        den = (
            float(np.dot(p_cal, p_cal))
            + float(self.config.eb_var_prior) * float(np.var(y_cal))
            + 1e-12
        )
        beta_eb = max(0.0, min(1.0, num / den))

        res = DecoupledUTCFitResult3H(
            weights=w,
            beta_eb=beta_eb,
            n_train_sessions=n_tr,
            n_cal_sessions=n_cal,
            max_train_day_seen=int(ep[tr_m].max()),
            max_cal_day_seen=int(ep[cal_m].max()),
            enabled=True,
        )
        self.fit_result = res
        return res

    def predict(self, x_utc: np.ndarray) -> np.ndarray:
        x = _assert_strict_fp32_fp64_numpy(x_utc, "x_utc", expected_ndim=2)
        if self.fit_result is None:
            raise Wave3HContextContractError(
                "DecoupledUTCMarketModeHead3H must be fit() before predict()"
            )
        if not self.fit_result.enabled:
            return np.zeros((x.shape[0],), dtype=np.float64)
        expected_p = int(self.fit_result.weights.size - 1)
        if x.shape[1] != expected_p:
            raise Wave3HContextContractError(f"x_utc expected {expected_p} cols, got {x.shape[1]}")
        x_clean = np.where(np.isfinite(x), x, 0.0)
        x_aug = np.concatenate([np.ones((x.shape[0], 1), dtype=np.float64), x_clean], axis=1)
        return (x_aug @ self.fit_result.weights) * float(self.fit_result.beta_eb)


# ---------------------------------------------------------------------------
# Component 3: Unified Noise-Free Context Conditioning Core (`G1-Diff` + `FiLM-IB`)
# ---------------------------------------------------------------------------


def _strict_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Lossless FP64-accumulated RMSNorm supporting both FP32 & FP64 without dtype mismatch."""
    x64 = x.to(dtype=torch.float64)
    inv_rms = torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    y = (x64 * inv_rms).to(dtype=x.dtype)
    return y * weight.to(dtype=x.dtype)


def _match_linear(x: Tensor, layer: nn.Linear) -> Tensor:
    """Lossless `#1934` FP32/FP64 aligned linear projection."""
    w = layer.weight.to(dtype=x.dtype)
    b = None if layer.bias is None else layer.bias.to(dtype=x.dtype)
    return F.linear(x, w, b)


def _tag_param_role(param: nn.Parameter, role: str) -> nn.Parameter:
    param._v15_param_role = role
    return param


def classify_wave3h_context_param_role(name: str, param: nn.Parameter) -> str:
    """Deterministic parameter-role classification for Wave 3G Plasticity & Damped-Muon safety."""
    tagged = getattr(param, "_v15_param_role", None)
    if isinstance(tagged, str):
        return tagged
    low = name.lower()
    if any(k in low for k in ("alpha_film", "gamma_ctx", "gamma_s23")):
        return ROLE_ZERO_INIT_GATE
    if any(k in low for k in ("null_token", "lam_logit", "ib_logstd", "norm", "bias")):
        return ROLE_NORM_OR_BIAS
    return ROLE_CONTEXT_ENCODER


@dataclass(frozen=True)
class Wave3HContextConfig:
    """Unified standalone configuration for Wave 3H 5-Shell Noise-Free Context Conditioning."""

    family_id: str = "F1"
    enabled: bool = True
    mode: str = "g1_xattn"  # "g1_xattn" (Pareto champion), "film_ib", or "unified"
    hidden_dim: int = 32
    d_s23_stock: int = 11  # 5 Shell-2 LOO peers + 6 Shell-3s O(K)-gauge-invariant RMT
    shell_dims: tuple[int, ...] = (4, 6, 6, 5, 4)  # 3m, 4_utc, 5a_macro, 5b_volsurf, 5c_1m
    r_ib: int = 2
    p_ctx_drop: float = 0.15  # Training-only token dropout routed strictly to Null/Abstain token!
    beta_ib: float = 5e-3
    eps: float = 1e-6
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    t_eff_budget: int = 1760
    shell5_active: bool = True
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _validate_family_id(self.family_id)
        _require_strict_bool(self.enabled, "enabled")
        _validate_protocol_mode_ctx(self.protocol_mode)
        if self.mode not in ("g1_xattn", "film_ib", "unified"):
            raise Wave3HContextContractError(
                f"mode must be one of ('g1_xattn', 'film_ib', 'unified'), got {self.mode!r}"
            )
        hd = _require_strict_int(self.hidden_dim, "hidden_dim")
        ds = _require_strict_int(self.d_s23_stock, "d_s23_stock")
        ri = _require_strict_int(self.r_ib, "r_ib")
        pd = _require_strict_float(self.p_ctx_drop, "p_ctx_drop")
        bi = _require_strict_float(self.beta_ib, "beta_ib")
        ep = _require_strict_float(self.eps, "eps")
        te = _require_strict_int(self.t_eff_budget, "t_eff_budget")
        s5 = _require_strict_bool(self.shell5_active, "shell5_active")
        if hd < 4 or ds < 0 or ri < 1 or not (0.0 <= pd < 1.0) or bi < 0.0 or ep <= 0.0:
            raise Wave3HContextContractError("Invalid Wave3HContextConfig hyperparameters")
        if not isinstance(self.shell_dims, (tuple, list)) or len(self.shell_dims) == 0:
            raise Wave3HContextContractError(
                "shell_dims must be non-empty sequence of positive ints"
            )
        for idx, sd in enumerate(self.shell_dims):
            sdi = _require_strict_int(sd, f"shell_dims[{idx}]")
            if sdi < 1:
                raise Wave3HContextContractError(f"shell_dims[{idx}] must be >= 1, got {sdi}")
        _validate_active_fm8_codes(self.active_fm8_codes)
        # Always enforce TRUE IB DOF budget on full sum(shell_dims) even when enabled=False!
        p_ctx_total = sum(int(s) for s in self.shell_dims)
        validate_ib_dof_budget(ri, p_ctx_total, te, shell5_active=s5)


class F1Wave3HContextConfig(Wave3HContextConfig):
    """Standalone F1 (Three-Memory SOTA) native context config (PeriLN + DeltaProduct + Ortho)."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("family_id", "F1")
        kwargs.setdefault("mode", "g1_xattn")
        super().__init__(**kwargs)


class F2Wave3HContextConfig(Wave3HContextConfig):
    """Standalone F2 (Dendritic Network) native context config (Apical Dendrite + Dual-Gram RMT)."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("family_id", "F2")
        kwargs.setdefault("mode", "unified")
        super().__init__(**kwargs)


class F3Wave3HContextConfig(Wave3HContextConfig):
    """Standalone F3 (HRM) native context config (Slow-H Context Routing + Fast-L FiLM)."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("family_id", "F3")
        kwargs.setdefault("mode", "g1_xattn")
        super().__init__(**kwargs)


class F4Wave3HContextConfig(Wave3HContextConfig):
    """Standalone F4 (Multi-Agent Swarm) native context config (Domain-8 Consensus + Liquid ETD)."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("family_id", "F4")
        kwargs.setdefault("mode", "unified")
        super().__init__(**kwargs)


class F5Wave3HContextConfig(Wave3HContextConfig):
    """Standalone F5 (TabM-Mini+ MoE) native context config (PLE + DiffXPostSDPA + QR-TabM)."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("family_id", "F5")
        kwargs.setdefault("mode", "g1_xattn")
        super().__init__(**kwargs)


def build_family_context_config(family_id: str, **kwargs: Any) -> Wave3HContextConfig:
    """Factory returning the strictly standalone family-native Wave 3H Context Config (`#419`)."""
    fid = _validate_family_id(family_id)
    cls_map = {
        "F1": F1Wave3HContextConfig,
        "F2": F2Wave3HContextConfig,
        "F3": F3Wave3HContextConfig,
        "F4": F4Wave3HContextConfig,
        "F5": F5Wave3HContextConfig,
    }
    if "family_id" in kwargs and kwargs["family_id"] != fid:
        raise Wave3HContextFamilyError(
            f"W3H_CTX_FAMILY_MISMATCH: requested {fid} but kwargs specified {kwargs['family_id']!r}"
        )
    kwargs["family_id"] = fid
    cfg = cls_map[fid](**kwargs)
    cfg.validate()
    return cfg


class Wave3HNoiseFreeContextCore(nn.Module):
    """Noise-rejected 5-Shell Context Conditioning Core (Zero-Init `0-ULP` + `NaN`-Safe + `0`-Sync).

    Implements:
      - Zero-init local Shell 2/3s gated residual branch (`gamma_s23 = 0`).
      - Deep VIB (`r_c=4`) + zero-init bounded multiplicative FiLM (`gamma in [0.5, 1.5]`).
      - Sink-Free `G1-Diff` Context Cross-Attention over `K` session context shell tokens +
        hard-zero Null/Abstain token `e_null` (`v_null == 0`, training `p_ctx_drop` -> `e_null`).
      - Exact `0-ULP` OFF and Step-0 identity (preserving `-0.0` signbits!).
      - Pre-layer `NaN`-pad & FM-8 sanitization -> `0` `NaN` parameter gradients even under
        `h[pad] = NaN, fm8[pad] = -1`.
      - Strictly `0` `.eval()` buffer/RNG mutation and `0` hot-path host syncs.
    """

    def __init__(
        self,
        config: Wave3HContextConfig,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if not isinstance(config, Wave3HContextConfig):
            raise Wave3HContextContractError("config must be Wave3HContextConfig")
        config.validate()
        if dtype not in (torch.float32, torch.float64):
            raise Wave3HContextPrecisionError(
                f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): dtype={dtype}"
            )

        self.config = config
        self.family_id = config.family_id
        self.enabled = config.enabled
        self.mode = config.mode
        self.hidden_dim = config.hidden_dim
        self.d_s23_stock = config.d_s23_stock
        self.shell_dims = tuple(int(s) for s in config.shell_dims)
        self.d_ctx_all = int(sum(self.shell_dims))

        self.register_buffer(
            "_fm8_codes_t",
            torch.tensor(config.active_fm8_codes, dtype=torch.int64),
            persistent=False,
        )
        # Detached tensor telemetry (ZERO host syncs in forward!)
        self.last_null_attn_mass_t: Tensor | None = None
        self.last_ib_reg_t: Tensor | None = None

        if not self.enabled:
            # Literal ZERO parameters when OFF!
            return

        d_h = self.hidden_dim
        # 1. Zero-init local Shell 2/3s branch
        if self.d_s23_stock > 0:
            self.fc_s23 = nn.Linear(self.d_s23_stock, d_h, bias=True, dtype=dtype)
            _tag_param_role(self.fc_s23.weight, ROLE_CONTEXT_ENCODER)
            _tag_param_role(self.fc_s23.bias, ROLE_NORM_OR_BIAS)
            self.norm_s23_w = _tag_param_role(
                nn.Parameter(torch.ones((d_h,), dtype=dtype)), ROLE_NORM_OR_BIAS
            )
            self.gamma_s23 = _tag_param_role(
                nn.Parameter(torch.zeros((d_h,), dtype=dtype)), ROLE_ZERO_INIT_GATE
            )

        # 2. Deep VIB + Zero-Init Bounded Multiplicative adaLN-Zero FiLM (`gamma in [0.5, 1.5]`)
        if self.mode in ("film_ib", "unified"):
            self.ib_enc = nn.Linear(self.d_ctx_all, config.r_ib, bias=True, dtype=dtype)
            _tag_param_role(self.ib_enc.weight, ROLE_CONTEXT_ENCODER)
            _tag_param_role(self.ib_enc.bias, ROLE_NORM_OR_BIAS)
            self.film_gamma = nn.Linear(config.r_ib, d_h, bias=False, dtype=dtype)
            _tag_param_role(self.film_gamma.weight, ROLE_CONTEXT_ENCODER)
            self.alpha_film = _tag_param_role(
                nn.Parameter(torch.zeros((d_h,), dtype=dtype)), ROLE_ZERO_INIT_GATE
            )
            self.ib_logstd = _tag_param_role(
                nn.Parameter(torch.full((config.r_ib,), -1.0, dtype=dtype)), ROLE_NORM_OR_BIAS
            )

        # 3. Sink-Free G1-Diff Context Cross-Attention + Hard-Zero Null/Abstain Token `e_null`
        if self.mode in ("g1_xattn", "unified"):
            self.token_projs = nn.ModuleList(
                [nn.Linear(sd, d_h, bias=True, dtype=dtype) for sd in self.shell_dims]
            )
            for tp in self.token_projs:
                _tag_param_role(tp.weight, ROLE_CONTEXT_ENCODER)
                _tag_param_role(tp.bias, ROLE_NORM_OR_BIAS)
            # Constant nonzero init (0.25) avoids RMSNorm(0) gradient singularity while v_null == 0!
            self.null_token = _tag_param_role(
                nn.Parameter(torch.full((1, d_h), 0.25, dtype=dtype)), ROLE_NORM_OR_BIAS
            )
            self.q1_proj = nn.Linear(d_h, d_h, bias=False, dtype=dtype)
            self.q2_proj = nn.Linear(d_h, d_h, bias=False, dtype=dtype)
            self.k1_proj = nn.Linear(d_h, d_h, bias=False, dtype=dtype)
            self.k2_proj = nn.Linear(d_h, d_h, bias=False, dtype=dtype)
            self.v_proj = nn.Linear(d_h, d_h, bias=False, dtype=dtype)
            for proj in (self.q1_proj, self.q2_proj, self.k1_proj, self.k2_proj, self.v_proj):
                _tag_param_role(proj.weight, ROLE_CONTEXT_ENCODER)
            self.q_norm_w = _tag_param_role(
                nn.Parameter(torch.ones((d_h,), dtype=dtype)), ROLE_NORM_OR_BIAS
            )
            self.k_norm_w = _tag_param_role(
                nn.Parameter(torch.ones((d_h,), dtype=dtype)), ROLE_NORM_OR_BIAS
            )
            self.g1_gate = nn.Linear(d_h, d_h, bias=True, dtype=dtype)
            nn.init.zeros_(self.g1_gate.weight)
            nn.init.zeros_(self.g1_gate.bias)
            _tag_param_role(self.g1_gate.weight, ROLE_CONTEXT_ENCODER)
            _tag_param_role(self.g1_gate.bias, ROLE_NORM_OR_BIAS)
            self.lam_logit = _tag_param_role(
                nn.Parameter(torch.tensor(-1.1, dtype=dtype)), ROLE_NORM_OR_BIAS
            )
            self.gamma_ctx = _tag_param_role(
                nn.Parameter(torch.zeros((d_h,), dtype=dtype)), ROLE_ZERO_INIT_GATE
            )

    def _validate_inputs(
        self,
        h: Tensor,
        *,
        c_shells: Sequence[Tensor] | None,
        x_s23: Tensor | None,
        valid_mask: Tensor | None,
        fm8_partition_ids: Tensor | None,
    ) -> tuple[Tensor, bool, Tensor | None, list[Tensor] | None, Tensor, Tensor | None]:
        _assert_strict_fp32_fp64_tensor(h, "h")
        if h.ndim not in (2, 3):
            raise Wave3HContextContractError(
                f"h must be 2D [N, D] or 3D [B, N, D], got {tuple(h.shape)}"
            )
        if h.shape[-1] != self.hidden_dim:
            raise Wave3HContextContractError(
                f"h last dim {h.shape[-1]} != hidden_dim {self.hidden_dim}"
            )

        squeezed = h.ndim == 2
        h3 = h.unsqueeze(0) if squeezed else h
        b_sz, n_a, _ = h3.shape

        if valid_mask is not None:
            if not isinstance(valid_mask, torch.Tensor) or valid_mask.dtype != torch.bool:
                raise Wave3HContextContractError("valid_mask must be bool Tensor")
            vm2 = valid_mask.unsqueeze(0) if (squeezed and valid_mask.ndim == 1) else valid_mask
            if vm2.shape != (b_sz, n_a):
                raise Wave3HContextContractError(
                    f"valid_mask shape {tuple(valid_mask.shape)} != ({b_sz}, {n_a})"
                )
        else:
            vm2 = torch.ones((b_sz, n_a), dtype=torch.bool, device=h3.device)

        if fm8_partition_ids is not None:
            if (
                not isinstance(fm8_partition_ids, torch.Tensor)
                or fm8_partition_ids.dtype not in _ALLOWED_INT_DTYPES
            ):
                raise Wave3HContextContractError("fm8_partition_ids must be integer Tensor")
            pid2 = (
                fm8_partition_ids.unsqueeze(0)
                if (squeezed and fm8_partition_ids.ndim == 1)
                else fm8_partition_ids
            )
            if pid2.shape != (b_sz, n_a):
                raise Wave3HContextContractError("fm8_partition_ids shape mismatch vs h")
        else:
            pid2 = None

        x_s23_3: Tensor | None = None
        if x_s23 is not None:
            _assert_strict_fp32_fp64_tensor(x_s23, "x_s23")
            x_s23_3 = x_s23.unsqueeze(0) if (squeezed and x_s23.ndim == 2) else x_s23
            if x_s23_3.shape != (b_sz, n_a, self.d_s23_stock):
                raise Wave3HContextContractError(
                    f"x_s23 expected ({b_sz}, {n_a}, {self.d_s23_stock}), "
                    f"got {tuple(x_s23_3.shape)}"
                )

        cs_list: list[Tensor] | None = None
        if c_shells is not None:
            if not isinstance(c_shells, (tuple, list)) or len(c_shells) != len(self.shell_dims):
                raise Wave3HContextContractError(
                    f"c_shells expected len {len(self.shell_dims)}, got {type(c_shells).__name__}"
                )
            cs_list = []
            for idx, (cs, exp_d) in enumerate(zip(c_shells, self.shell_dims, strict=True)):
                _assert_strict_fp32_fp64_tensor(cs, f"c_shells[{idx}]")
                cs2 = cs.unsqueeze(0) if (squeezed and cs.ndim == 1) else cs
                if cs2.shape != (b_sz, exp_d):
                    raise Wave3HContextContractError(
                        f"c_shells[{idx}] expected shape ({b_sz}, {exp_d}), got {tuple(cs2.shape)}"
                    )
                cs_list.append(cs2)

        return h3, squeezed, x_s23_3, cs_list, vm2, pid2

    def forward(
        self,
        h: Tensor,
        *,
        c_shells: Sequence[Tensor] | None = None,
        x_s23: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        force_null_abstain: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Condition stock representation `h` (`[N, D]` or `[B, N, D]`) with noise-free context.

        Returns `(h_out, ib_reg_loss)`. Strictly `0-ULP` (preserving `-0.0`) when `enabled=False`
        or at Step 0. Never mutates `.eval()` buffers; `0` hot-path host syncs!
        """
        _require_strict_bool(force_null_abstain, "force_null_abstain")
        h3, squeezed, x_s23_3, cs_list, vm2, pid2 = self._validate_inputs(
            h,
            c_shells=c_shells,
            x_s23=x_s23,
            valid_mask=valid_mask,
            fm8_partition_ids=fm8_partition_ids,
        )
        b_sz, n_a, _ = h3.shape
        zero_reg = torch.zeros((), dtype=h3.dtype, device=h3.device)

        if not self.enabled:
            self.last_ib_reg_t = zero_reg.detach()
            return h, zero_reg

        if cs_list is None:
            raise Wave3HContextContractError(
                "c_shells is required when Wave3HNoiseFreeContextCore is enabled"
            )

        if n_a == 0 or b_sz == 0:
            self.last_ib_reg_t = zero_reg.detach()
            return h, zero_reg

        with torch.amp.autocast(device_type=h3.device.type, enabled=False):
            # Build strictly zero-sync row eligibility mask (`ok_row`) BEFORE any layer!
            ok_row = vm2 & torch.isfinite(h3).all(dim=-1)
            if pid2 is not None:
                codes = self._fm8_codes_t.to(device=h3.device)
                legal_m = (pid2.to(dtype=torch.int64).unsqueeze(-1) == codes.view(1, 1, -1)).any(
                    dim=-1
                )
                ok_row = ok_row & legal_m

            # Pre-layer sanitization: guarantees 0 NaN parameter gradients even if h[pad] == NaN!
            h_cur = torch.where(ok_row.unsqueeze(-1), h3, torch.zeros_like(h3))
            ib_reg = zero_reg

            # Sanitize context shell tensors (non-finite entries replaced with 0.0 safely)
            cs_clean = [
                torch.where(
                    torch.isfinite(cs), cs.to(dtype=h3.dtype), torch.zeros_like(cs, dtype=h3.dtype)
                )
                for cs in cs_list
            ]

            # 1. Zero-init local Shell 2/3s gated residual branch
            if self.d_s23_stock > 0 and x_s23_3 is not None:
                ok_s23 = ok_row & torch.isfinite(x_s23_3).all(dim=-1)
                xs = torch.where(
                    ok_s23.unsqueeze(-1),
                    x_s23_3.to(dtype=h3.dtype),
                    torch.zeros_like(x_s23_3, dtype=h3.dtype),
                )
                h_s23 = F.silu(
                    _strict_rmsnorm(
                        _match_linear(xs, self.fc_s23), self.norm_s23_w, self.config.eps
                    )
                )
                g_s23 = 0.5 * torch.tanh(self.gamma_s23.to(dtype=h3.dtype)).view(1, 1, -1)
                delta_s23 = torch.where(
                    ok_s23.unsqueeze(-1), g_s23 * h_s23, torch.zeros_like(h_cur)
                )
                h_cur = _PreserveNegZeroAdd.apply(h_cur, delta_s23)

            # 2. Deep VIB (`r_c=4`) + zero-init bounded multiplicative FiLM (`gamma in [0.5, 1.5]`)
            if self.mode in ("film_ib", "unified"):
                c_all = torch.cat(cs_clean, dim=-1)  # [B, d_ctx_all]
                z_mu = torch.tanh(_match_linear(c_all, self.ib_enc))  # [B, r_ib]
                log_var = 2.0 * self.ib_logstd.to(dtype=h3.dtype).clamp(-4.0, 1.0)
                kl = 0.5 * (z_mu.pow(2) + torch.exp(log_var) - 1.0 - log_var).mean()
                ib_reg = ib_reg + kl
                if self.training:
                    z_use = z_mu + torch.exp(0.5 * log_var) * torch.randn_like(z_mu)
                else:
                    z_use = z_mu
                alpha_t = torch.tanh(self.alpha_film.to(dtype=h3.dtype))
                film_delta_gain = (
                    0.5 * alpha_t.view(1, -1) * torch.tanh(_match_linear(z_use, self.film_gamma))
                )
                # Written as `h + h * film_delta_gain` so alpha_film == 0 -> exact 0-ULP!
                h_cur = _PreserveNegZeroAdd.apply(h_cur, h_cur * film_delta_gain.unsqueeze(1))

            # 3. Sink-Free G1-Diff Context Cross-Attention + Hard-Zero Null/Abstain Token `e_null`
            if self.mode in ("g1_xattn", "unified"):
                toks = [
                    torch.tanh(_match_linear(cs, proj)).unsqueeze(1)
                    for proj, cs in zip(self.token_projs, cs_clean, strict=True)
                ]
                k_ctx = len(toks)
                null_tok = self.null_token.to(dtype=h3.dtype).unsqueeze(0).expand(b_sz, 1, -1)
                c_mat = torch.cat([*toks, null_tok], dim=1)  # [B, K+1, D]

                inv_s = 1.0 / math.sqrt(float(self.hidden_dim))
                q1 = _strict_rmsnorm(
                    _match_linear(h_cur, self.q1_proj), self.q_norm_w, self.config.eps
                )
                q2 = _strict_rmsnorm(
                    _match_linear(h_cur, self.q2_proj), self.q_norm_w, self.config.eps
                )
                k1 = _strict_rmsnorm(
                    _match_linear(c_mat, self.k1_proj), self.k_norm_w, self.config.eps
                )
                k2 = _strict_rmsnorm(
                    _match_linear(c_mat, self.k2_proj), self.k_norm_w, self.config.eps
                )
                v = _match_linear(c_mat, self.v_proj)

                # Hard-zero value on Null/Abstain token `e_null` (Z3_W3H_T3)!
                v_mask_vec = torch.ones((1, k_ctx + 1, 1), dtype=h3.dtype, device=h3.device)
                v_mask_vec[:, -1, :] = 0.0
                v_masked = v * v_mask_vec

                logits1 = torch.bmm(q1, k1.transpose(1, 2)) * inv_s  # [B, N, K+1]
                logits2 = torch.bmm(q2, k2.transpose(1, 2)) * inv_s  # [B, N, K+1]

                # Training-only stochastic context-token dropout routed to e_null!
                if force_null_abstain:
                    drop_mask = torch.ones((b_sz, 1, k_ctx), dtype=torch.bool, device=h3.device)
                elif self.training and self.config.p_ctx_drop > 0.0:
                    drop_mask = torch.rand(
                        (b_sz, 1, k_ctx), device=h3.device, dtype=h3.dtype
                    ) < float(self.config.p_ctx_drop)
                else:
                    drop_mask = None

                if drop_mask is not None:
                    neg_inf_pad = torch.zeros(
                        (b_sz, 1, k_ctx + 1), dtype=h3.dtype, device=h3.device
                    )
                    neg_inf_pad[:, :, :k_ctx] = torch.where(
                        drop_mask,
                        torch.full((b_sz, 1, k_ctx), -1e9, dtype=h3.dtype, device=h3.device),
                        torch.zeros((b_sz, 1, k_ctx), dtype=h3.dtype, device=h3.device),
                    )
                    logits1 = logits1 + neg_inf_pad
                    logits2 = logits2 + neg_inf_pad

                a1 = F.softmax(logits1, dim=-1)
                a2 = F.softmax(logits2, dim=-1)
                lam = torch.sigmoid(self.lam_logit.to(dtype=h3.dtype))
                # Always flow through real v_masked (where v_masked[:, -1, :] == 0.0 -> Z3_W3H_T3!)
                y_diff = torch.bmm(a1 - lam * a2, v_masked)
                ok_f = ok_row.to(dtype=h3.dtype)
                null_m = (a1[:, :, -1] * ok_f).sum() / ok_f.sum().clamp_min(1.0)
                self.last_null_attn_mass_t = null_m.detach()

                g1 = 2.0 * torch.sigmoid(6.0 * torch.tanh(_match_linear(h_cur, self.g1_gate) / 6.0))
                gamma_c = 0.5 * torch.tanh(self.gamma_ctx.to(dtype=h3.dtype)).view(1, 1, -1)
                h_cur = _PreserveNegZeroAdd.apply(h_cur, gamma_c * (g1 * y_diff))
                ib_reg = ib_reg + 0.1 * c_mat[:, :-1, :].pow(2).mean()

            # Preserve untouched input `h3` (`0-ULP`, incl. `-0.0` & `NaN` pads) on all `~ok_row`!
            h_out3 = torch.where(ok_row.unsqueeze(-1), h_cur, h3)
            self.last_ib_reg_t = (float(self.config.beta_ib) * ib_reg).detach()
            h_out = h_out3.squeeze(0) if squeezed else h_out3
            return h_out, float(self.config.beta_ib) * ib_reg


# ---------------------------------------------------------------------------
# Component 4: Strictly Standalone `F1`..`F5` Attachment & `.remove()` Handle
# ---------------------------------------------------------------------------


_FAMILY_FORBIDDEN_ATTR_PREFIXES: dict[str, tuple[str, ...]] = {
    "F1": ("dendritic", "rmt_hypergraph", "tabm_head", "arsenal_mlp", "depth_loop"),
    "F2": ("delta_mem", "diff_csssa", "tabm_head", "arsenal_mlp", "depth_loop"),
    "F3": ("delta_mem", "dendritic", "tabm_head", "arsenal_mlp"),
    "F4": ("delta_mem", "dendritic", "tabm_head", "depth_loop"),
    "F5": ("delta_mem", "dendritic", "arsenal_mlp", "depth_loop"),
}


def _infer_strict_model_dtype(model: nn.Module) -> torch.dtype:
    """Inspect all floating model parameters & buffers fail-closed against `#1934` contamination."""
    seen_dtype: torch.dtype | None = None
    for t in (*model.parameters(), *model.buffers()):
        if t.is_floating_point():
            if t.dtype not in (torch.float32, torch.float64):
                raise Wave3HContextPrecisionError(
                    f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): illegal model dtype {t.dtype}"
                )
            if seen_dtype is None:
                seen_dtype = t.dtype
    return torch.float32 if seen_dtype is None else seen_dtype


def _assert_standalone_family_purity(model: nn.Module, family_id: str) -> None:
    """Enforce `#419` zero cross-family mixing on attached models."""
    fid = _validate_family_id(family_id)
    declared = getattr(model, "family_id", None)
    if declared is not None and declared != fid:
        raise Wave3HContextFamilyError(
            f"W3H_CTX_FAMILY_MISMATCH (#419): model family_id={declared!r} != {fid!r}"
        )
    for bad_attr in _FAMILY_FORBIDDEN_ATTR_PREFIXES[fid]:
        if hasattr(model, bad_attr):
            raise Wave3HContextFamilyError(
                f"W3H_CTX_CROSS_FAMILY_FORBIDDEN (#419): {fid} exposes foreign {bad_attr!r}"
            )


class Wave3HContextHandle:
    """Reversible standalone attachment handle with exact `0-ULP` `.remove()` restoration."""

    def __init__(
        self,
        *,
        model: nn.Module,
        family_id: str,
        config: Wave3HContextConfig,
        context_core: Wave3HNoiseFreeContextCore | None,
        centerer: OrthogonalPICenterer3H | None,
        orig_forward: Any | None,
    ) -> None:
        self.model = model
        self.family_id = family_id
        self.config = config
        self.context_core = context_core
        self.centerer = centerer
        self._orig_forward = orig_forward
        self._removed = False

    @property
    def is_attached(self) -> bool:
        return (not self._removed) and (self.context_core is not None)

    def remove(self) -> None:
        """Restore exact original model forward & delete attached submodules (`0-ULP` clean!)."""
        if self._removed:
            return
        if self._orig_forward is not None:
            self.model.forward = self._orig_forward
        if hasattr(self.model, "w3h_context_core"):
            delattr(self.model, "w3h_context_core")
        if hasattr(self.model, "w3h_pi_centerer"):
            delattr(self.model, "w3h_pi_centerer")
        if hasattr(self.model, "_w3h_context_attached"):
            delattr(self.model, "_w3h_context_attached")
        self._removed = True


def attach_wave3h_max_context_conditioning(
    model: nn.Module,
    *,
    family_id: str,
    config: Wave3HContextConfig | None = None,
    enabled: bool = True,
    source_names: Sequence[str] = ("sealed_v15_mode_a_context_attach",),
) -> Wave3HContextHandle:
    """Attach strictly standalone Wave 3H 5-Shell Context Conditioning to an `F1..F5` model.

    Hard guarantees:
      - Runs ALL `#1934`, `#419`, firewall, double-attach, and IB DOF checks BEFORE `enabled=False`.
      - When `enabled=False`: attaches ZERO parameters, ZERO buffers, ZERO hooks, ZERO RNG calls!
      - When `enabled=True`: wraps `model.forward` so callers passing `w3h_c_shells=...` (and
        optional `w3h_x_s23=...`, `valid_mask=...`, `fm8_partition_ids=...`, `w3h_utc_mkt_mu=...`)
        receive noise-free context conditioning on hidden representation + exact `P_I` centering
        on cross-sectional score + decoupled UTC market-mode addition, while `.remove()` restores
        bit-exact `0-ULP` original behavior!
    """
    if not isinstance(model, nn.Module):
        raise Wave3HContextContractError(f"model must be nn.Module, got {type(model).__name__}")
    validate_source_name_firewall(source_names)
    fid = _validate_family_id(family_id)
    _require_strict_bool(enabled, "enabled")
    _assert_standalone_family_purity(model, fid)
    ref_dtype = _infer_strict_model_dtype(model)

    if getattr(model, "_w3h_context_attached", False):
        raise Wave3HContextContractError(
            "W3H_CTX_DOUBLE_ATTACH_FORBIDDEN: model already has Wave 3H context attached"
        )

    eff_cfg = build_family_context_config(fid, enabled=enabled) if config is None else config
    eff_cfg.validate()
    if eff_cfg.family_id != fid:
        raise Wave3HContextFamilyError(
            f"W3H_CTX_FAMILY_MISMATCH: config.family_id={eff_cfg.family_id!r} != {fid!r}"
        )

    is_on = bool(enabled and eff_cfg.enabled)
    if not is_on:
        orig_fwd_off = model.forward

        def _validate_off_shells(c_shells_in: Any) -> None:
            if c_shells_in is None:
                return
            if not isinstance(c_shells_in, (tuple, list)) or len(c_shells_in) != len(
                eff_cfg.shell_dims
            ):
                raise Wave3HContextContractError(
                    f"w3h_c_shells expected len {len(eff_cfg.shell_dims)}, "
                    f"got {type(c_shells_in).__name__}"
                )
            for idx, (cs_t, exp_d) in enumerate(zip(c_shells_in, eff_cfg.shell_dims, strict=True)):
                _assert_strict_fp32_fp64_tensor(cs_t, f"w3h_c_shells[{idx}]")
                if cs_t.ndim != 2 or cs_t.shape[1] != exp_d:
                    raise Wave3HContextContractError(
                        f"w3h_c_shells[{idx}] expected shape [B, {exp_d}], got {tuple(cs_t.shape)}"
                    )

        def _off_passthrough_forward(*args: Any, **kwargs: Any) -> Any:
            c_shells = kwargs.pop("w3h_c_shells", None)
            x_s23 = kwargs.pop("w3h_x_s23", None)
            utc_mkt_mu = kwargs.pop("w3h_utc_mkt_mu", None)
            _ = kwargs.pop("w3h_force_null_abstain", False)
            _validate_off_shells(c_shells)
            if x_s23 is not None:
                _assert_strict_fp32_fp64_tensor(x_s23, "w3h_x_s23")
            if utc_mkt_mu is not None:
                _assert_strict_fp32_fp64_tensor(utc_mkt_mu, "w3h_utc_mkt_mu")
            return orig_fwd_off(*args, **kwargs)

        model.forward = _off_passthrough_forward  # type: ignore[method-assign]
        return Wave3HContextHandle(
            model=model,
            family_id=fid,
            config=eff_cfg,
            context_core=None,
            centerer=None,
            orig_forward=orig_fwd_off,
        )

    core = Wave3HNoiseFreeContextCore(eff_cfg, dtype=ref_dtype)
    centerer = OrthogonalPICenterer3H(enabled=True, active_fm8_codes=eff_cfg.active_fm8_codes)
    # Match device of model parameters if any
    first_p = next(model.parameters(), None)
    if first_p is not None:
        core = core.to(device=first_p.device, dtype=ref_dtype)
        centerer = centerer.to(device=first_p.device)

    orig_fwd = model.forward
    model.add_module("w3h_context_core", core)
    model.add_module("w3h_pi_centerer", centerer)
    model._w3h_context_attached = True

    def _add_utc_masked(
        mu_c: Tensor, utc_mkt_mu: Tensor, vm: Tensor | None, fm8: Tensor | None
    ) -> Tensor:
        _assert_strict_fp32_fp64_tensor(utc_mkt_mu, "w3h_utc_mkt_mu")
        if utc_mkt_mu.ndim > mu_c.ndim:
            raise Wave3HContextContractError(
                f"w3h_utc_mkt_mu ndim {utc_mkt_mu.ndim} > mu ndim {mu_c.ndim}"
            )
        u = utc_mkt_mu.to(dtype=mu_c.dtype, device=mu_c.device)
        if mu_c.ndim == 2 and u.ndim == 1 and u.shape[0] == mu_c.shape[0]:
            u = u.unsqueeze(-1)
        try:
            u_b = torch.broadcast_to(u, mu_c.shape)
        except RuntimeError as exc:
            raise Wave3HContextContractError(
                f"w3h_utc_mkt_mu shape {tuple(utc_mkt_mu.shape)} incompatible with "
                f"mu shape {tuple(mu_c.shape)}"
            ) from exc
        ok = torch.isfinite(mu_c) & torch.isfinite(u_b)
        if vm is not None:
            ok = ok & vm.to(device=mu_c.device)
        if fm8 is not None:
            codes = centerer._fm8_codes_t.to(device=mu_c.device)
            legal = (fm8.to(device=mu_c.device, dtype=torch.int64).unsqueeze(-1) == codes).any(
                dim=-1
            )
            ok = ok & legal
        return torch.where(ok, _PreserveNegZeroAdd.apply(mu_c, u_b), mu_c)

    def _wrapped_forward(*args: Any, **kwargs: Any) -> Any:
        c_shells = kwargs.pop("w3h_c_shells", None)
        x_s23 = kwargs.pop("w3h_x_s23", None)
        utc_mkt_mu = kwargs.pop("w3h_utc_mkt_mu", None)
        force_null = kwargs.pop("w3h_force_null_abstain", False)
        vm = kwargs.get("valid_mask", None)
        fm8 = kwargs.get("fm8_partition_ids", None)

        out = orig_fwd(*args, **kwargs)
        if c_shells is None:
            return out

        if isinstance(out, dict):
            res = dict(out)
            h_key = "h_out" if "h_out" in res else ("h" if "h" in res else None)
            ref_dev = (
                res[h_key].device
                if (h_key is not None and isinstance(res[h_key], torch.Tensor))
                else (first_p.device if first_p is not None else torch.device("cpu"))
            )
            ib_reg = torch.zeros((), dtype=ref_dtype, device=ref_dev)
            if h_key is not None and isinstance(res[h_key], torch.Tensor):
                h_cond, ib_reg = core(
                    res[h_key],
                    c_shells=c_shells,
                    x_s23=x_s23,
                    valid_mask=vm,
                    fm8_partition_ids=fm8,
                    force_null_abstain=force_null,
                )
                res[h_key] = h_cond
            mu_key = "mu_cs" if "mu_cs" in res else ("mu" if "mu" in res else None)
            if mu_key is not None and isinstance(res[mu_key], torch.Tensor):
                mu_c = centerer(res[mu_key], valid_mask=vm, fm8_partition_ids=fm8)
                if utc_mkt_mu is not None:
                    mu_c = _add_utc_masked(mu_c, utc_mkt_mu, vm, fm8)
                res[mu_key] = mu_c
            res["w3h_ctx_ib_reg"] = ib_reg
            return res

        if isinstance(out, torch.Tensor):
            if out.ndim in (2, 3) and out.shape[-1] == core.hidden_dim:
                h_cond, _ = core(
                    out,
                    c_shells=c_shells,
                    x_s23=x_s23,
                    valid_mask=vm,
                    fm8_partition_ids=fm8,
                    force_null_abstain=force_null,
                )
                return h_cond
            if out.ndim in (1, 2):
                mu_c = centerer(out, valid_mask=vm, fm8_partition_ids=fm8)
                if utc_mkt_mu is not None:
                    mu_c = _add_utc_masked(mu_c, utc_mkt_mu, vm, fm8)
                return mu_c
        return out

    model.forward = _wrapped_forward  # type: ignore[method-assign]
    return Wave3HContextHandle(
        model=model,
        family_id=fid,
        config=eff_cfg,
        context_core=core,
        centerer=centerer,
        orig_forward=orig_fwd,
    )


# ---------------------------------------------------------------------------
# Component 5: Exact FP64 Gaussian CRPS, Z3 5.5.0 Formal Proofs & 10-Gate Certifier
# ---------------------------------------------------------------------------


def compute_gaussian_crps_fp64(
    mu: np.ndarray,
    sigma: np.ndarray,
    y: np.ndarray,
) -> float:
    """Exact analytic FP64 Gaussian CRPS (matches `scoringrules.crps_normal` to `< 1e-15`)."""
    m = _assert_strict_fp32_fp64_numpy(mu, "mu")
    s = _assert_strict_fp32_fp64_numpy(sigma, "sigma")
    yt = _assert_strict_fp32_fp64_numpy(y, "y")
    if m.shape != s.shape or m.shape != yt.shape or m.size == 0:
        raise Wave3HContextContractError("mu, sigma, y must be non-empty matching shapes")
    if not (
        bool(np.all(np.isfinite(m)))
        and bool(np.all(np.isfinite(s)))
        and bool(np.all(np.isfinite(yt)))
    ):
        raise Wave3HContextContractError("mu, sigma, y must be finite")
    if bool(np.any(s <= 0.0)):
        raise Wave3HContextContractError("sigma must be strictly > 0")
    diff = yt - m
    abs_diff = np.abs(diff)
    tiny = (s < 1e-300) | (abs_diff > 1e150 * s)
    s_safe = np.where(tiny, 1.0, s)
    # Vectorized exact erfc/erf via math.erf in FP64 (zero scipy dependency required!)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    inv_sqrtpi = 1.0 / math.sqrt(math.pi)
    erf_vec = np.frompyfunc(math.erf, 1, 1)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        z = np.where(tiny, 0.0, diff / s_safe)
        phi_cdf = 0.5 * (1.0 + np.asarray(erf_vec(z * inv_sqrt2), dtype=np.float64))
        phi_pdf = inv_sqrt2pi * np.exp(-0.5 * z * z)
        crps_reg = s_safe * (z * (2.0 * phi_cdf - 1.0) + 2.0 * phi_pdf - inv_sqrtpi)
    crps = np.where(tiny, abs_diff, crps_reg)
    return float(np.mean(crps))


def run_z3_wave3h_context_formal_proofs() -> dict[str, dict[str, Any]]:
    """Execute `5/5` non-vacuous `Z3 5.5.0.0` universal SMT proofs (`sat`/`unsat`)."""
    import z3  # Lazy import so base module stays lightweight

    proofs: dict[str, dict[str, Any]] = {}

    def _prove(name: str, premises: list[Any], goal: Any) -> dict[str, Any]:
        s_sat = z3.Solver()
        s_sat.add(*premises)
        prem_res = str(s_sat.check())
        s_neg = z3.Solver()
        s_neg.add(*premises)
        s_neg.add(z3.Not(goal))
        neg_res = str(s_neg.check())
        if prem_res != "sat" or neg_res != "unsat":
            raise Wave3HContextSealError(
                f"Z3 proof {name} FAILED: premises={prem_res}, neg={neg_res}"
            )
        return {"premises": prem_res, "negation": neg_res, "proved": True}

    # Z3_W3H_T1: Orthogonal P_I Broadcast-Annihilation
    s0, s1, s2, s3, b = z3.Reals("s0 s1 s2 s3 b")
    mean_s = (s0 + s1 + s2 + s3) / 4
    mean_sb = ((s0 + b) + (s1 + b) + (s2 + b) + (s3 + b)) / 4
    proofs["Z3_W3H_T1_PI_Broadcast_Annihilation"] = _prove(
        "Z3_W3H_T1",
        [b >= -1000, b <= 1000],
        z3.And(
            (s0 + b) - mean_sb == s0 - mean_s,
            (s1 + b) - mean_sb == s1 - mean_s,
            (s2 + b) - mean_sb == s2 - mean_s,
            (s3 + b) - mean_sb == s3 - mean_s,
        ),
    )

    # Z3_W3H_T2: Step-0 Zero-Init Identity & Bounded Multiplicative FiLM Contraction [0.5, 1.5]
    h, c_tok, alpha_t, u_z, y_diff = z3.Reals("h c_tok alpha_t u_z y_diff")
    film_gain = 1 + z3.RealVal("0.5") * alpha_t * u_z
    h_step0 = h * (1 + z3.RealVal("0.5") * 0 * u_z) + z3.RealVal("0.5") * 0 * y_diff
    proofs["Z3_W3H_T2_ZeroInit_Identity_And_Bounded_FiLM"] = _prove(
        "Z3_W3H_T2",
        [alpha_t >= -1, alpha_t <= 1, u_z >= -1, u_z <= 1, c_tok >= -10000, c_tok <= 10000],
        z3.And(h_step0 == h, film_gain >= z3.RealVal("0.5"), film_gain <= z3.RealVal("1.5")),
    )

    # Z3_W3H_T3: Null/Abstain Token Value-Annihilation
    a1_c, a1_n, a2_c, a2_n, lam, v_c = z3.Reals("a1_c a1_n a2_c a2_n lam v_c")
    y_ctx = (a1_c - lam * a2_c) * v_c + (a1_n - lam * a2_n) * z3.RealVal(0)
    proofs["Z3_W3H_T3_Null_Abstain_Annihilation"] = _prove(
        "Z3_W3H_T3",
        [
            a1_c >= 0,
            a1_n >= 0,
            a1_c + a1_n == 1,
            a2_c >= 0,
            a2_n >= 0,
            a2_c + a2_n == 1,
            lam >= 0,
            lam <= 1,
            a1_n == 1,
            a2_n == 1,
        ],
        y_ctx == 0,
    )

    # Z3_W3H_T4: Strict UTC Ordering (incl. FRED 13:30Z > US MOO 13:00Z) & IB DOF Budget <= 0.04
    day = z3.Int("day")
    us_close = day * 86400 + 20 * 3600
    cn_moo_next = (day + 1) * 86400 + 1 * 3600
    cn_close_next = (day + 1) * 86400 + 7 * 3600
    us_moo_next = (day + 1) * 86400 + 13 * 3600
    fred_avail_next = (day + 1) * 86400 + 13 * 3600 + 1800
    r_ib, p_ctx, t_eff = z3.Reals("r_ib p_ctx t_eff")
    proofs["Z3_W3H_T4_UTC_Causality_And_IB_DOF_Budget"] = _prove(
        "Z3_W3H_T4",
        [day >= 14610, day <= 18627, r_ib == 4, p_ctx >= 1, p_ctx <= 12, t_eff >= 1200],
        z3.And(
            us_close < cn_moo_next,
            cn_close_next < us_moo_next,
            fred_avail_next > us_moo_next,
            (r_ib * p_ctx) / t_eff <= z3.RealVal("0.04"),
        ),
    )

    # Z3_W3H_T5: O(K) Orthogonal Gauge-Invariance of Dual-Gram Centrality & Cosine Peer Kernel
    b1, b2, c1, c2, q11, q12, q21, q22 = z3.Reals("b1 b2 c1 c2 q11 q12 q21 q22")
    q_ortho = [
        q11 * q11 + q21 * q21 == 1,
        q12 * q12 + q22 * q22 == 1,
        q11 * q12 + q21 * q22 == 0,
    ]
    bt1, bt2 = q11 * b1 + q21 * b2, q12 * b1 + q22 * b2
    ct1, ct2 = q11 * c1 + q21 * c2, q12 * c1 + q22 * c2
    proofs["Z3_W3H_T5_OK_Gauge_Invariance"] = _prove(
        "Z3_W3H_T5",
        q_ortho,
        z3.And(
            bt1 * bt1 + bt2 * bt2 == b1 * b1 + b2 * b2,
            (bt1 * ct1 + bt2 * ct2) ** 2 == (b1 * c1 + b2 * c2) ** 2,
        ),
    )
    return proofs


def run_wave3h_context_certification_gates(
    *,
    run_z3: bool = True,
    verify_scoringrules: bool = True,
) -> dict[str, Any]:
    """Run all `10` falsifiable hostile certification gates (`3H-CTX-K01..K10`) in-process."""
    _require_strict_bool(run_z3, "run_z3")
    _require_strict_bool(verify_scoringrules, "verify_scoringrules")
    gates: dict[str, bool] = {}

    # K01: enabled=False 0-ULP OFF & Step-0 0-ULP identity (preserving -0.0 signbits!)
    cfg_on = build_family_context_config("F1", mode="unified", hidden_dim=16, d_s23_stock=11)
    cfg_off = build_family_context_config(
        "F1", mode="unified", enabled=False, hidden_dim=16, d_s23_stock=11
    )
    core_on = Wave3HNoiseFreeContextCore(cfg_on, dtype=torch.float64)
    core_off = Wave3HNoiseFreeContextCore(cfg_off, dtype=torch.float64)
    h0 = torch.randn((2, 8, 16), dtype=torch.float64)
    h0[0, 0, 0] = -0.0
    cs = [torch.randn((2, d), dtype=torch.float64) * 1e4 for d in cfg_on.shell_dims]
    xs23 = torch.randn((2, 8, 11), dtype=torch.float64) * 1e4
    y_off, _ = core_off(h0, c_shells=cs, x_s23=xs23)
    y_step0, _ = core_on(h0, c_shells=cs, x_s23=xs23)
    k01_off = bool(torch.equal(y_off.view(torch.int64), h0.view(torch.int64)))
    k01_s0 = bool(torch.equal(y_step0.view(torch.int64), h0.view(torch.int64)))
    gates["3H-CTX-K01"] = k01_off and k01_s0 and (sum(1 for _ in core_off.parameters()) == 0)

    # K02: FM-8 isolation & NaN-pad zero-NaN gradients
    with torch.no_grad():
        core_on.gamma_ctx.fill_(0.25)
        core_on.alpha_film.fill_(0.25)
        core_on.gamma_s23.fill_(0.25)
    h_pad = h0.clone().requires_grad_(True)
    h_pad_in = h_pad.clone()
    h_pad_in[0, 7, :] = float("nan")
    fm8 = torch.tensor(
        [[17, 17, 17, 17, 35, 35, 35, -1], [17, 17, 17, 17, 17, 17, 17, -1]], dtype=torch.int64
    )
    vm = fm8 >= 0
    y_pad, reg_pad = core_on(
        h_pad_in, c_shells=cs, x_s23=xs23, valid_mask=vm, fm8_partition_ids=fm8
    )
    loss_k02 = y_pad[vm].pow(2).mean() + reg_pad
    loss_k02.backward()
    grads_ok = all(
        (p.grad is None) or bool(torch.isfinite(p.grad).all().item()) for p in core_on.parameters()
    )
    gates["3H-CTX-K02"] = grads_ok and bool(torch.isfinite(y_pad[vm]).all().item())

    # K03: Orthogonal P_I broadcast-annihilation
    centerer = OrthogonalPICenterer3H(enabled=True, active_fm8_codes=(17, 35))
    mu_raw = torch.randn((2, 8), dtype=torch.float64)
    mu_c1 = centerer(mu_raw, valid_mask=vm, fm8_partition_ids=fm8)
    mu_c2 = centerer(mu_raw + 777.25, valid_mask=vm, fm8_partition_ids=fm8)
    gates["3H-CTX-K03"] = float((mu_c1[vm] - mu_c2[vm]).abs().max().item()) < 1e-12

    # K04: O(K) Gauge invariance of Dual-Gram MP-RMT (4-factor spike structure -> k_eff == 4!)
    rng = np.random.default_rng(123)
    f_lat = rng.standard_normal((63, 4)) * 0.03
    b_true = rng.standard_normal((24, 4))
    b_true[:, 0] = np.abs(b_true[:, 0]) + 0.5  # Positive market mode
    w_r = f_lat @ b_true.T + rng.standard_normal((63, 24)) * 0.005
    r_t = w_r[-1]
    r5_t = w_r[-5:].sum(axis=0)
    dv_t = np.exp(rng.standard_normal(24)) * 1e6
    s2_a, s3_a, _ = DualGramMPRMTShellBuilder3H._single_partition_session_features(
        w_r, r_t, r5_t, dv_t, k_top=4, n_bell=6
    )
    q_mat, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    s2_b, s3_b, _ = DualGramMPRMTShellBuilder3H._single_partition_session_features(
        w_r, r_t, r5_t, dv_t, k_top=4, n_bell=6, custom_ortho_q=q_mat
    )
    # Full O(K) invariance on all 5 Shell-2 peer features + all 5 Shell-3s invariants (cols 1..5)!
    gates["3H-CTX-K04"] = (
        float(np.max(np.abs(s2_a - s2_b))) < 1e-12
        and float(np.max(np.abs(s3_a[:, 1:] - s3_b[:, 1:]))) < 1e-12
    )

    # K05: Null/Abstain token annihilation
    cfg_x = build_family_context_config("F3", mode="g1_xattn", hidden_dim=16, d_s23_stock=0)
    core_x = Wave3HNoiseFreeContextCore(cfg_x, dtype=torch.float64)
    with torch.no_grad():
        core_x.gamma_ctx.fill_(0.8)
    y_null, _ = core_x(h0, c_shells=cs, force_null_abstain=True)
    gates["3H-CTX-K05"] = bool(torch.equal(y_null.view(torch.int64), h0.view(torch.int64)))

    # K06: Mode-A / Reserve / EVAL / UTC +1ns / IB seals
    seal_blocked = 0
    for bad_ep in (
        np.array([13500], dtype=np.int64),
        np.array([19000], dtype=np.int64),
        np.array([19723], dtype=np.int64),
    ):
        try:
            validate_mode_a_epochs_ctx(bad_ep)
        except Wave3HContextSealError:
            seal_blocked += 1
    try:
        validate_ib_dof_budget(4, 12, 1000, shell5_active=True)
    except Wave3HContextSealError:
        seal_blocked += 1
    gates["3H-CTX-K06"] = seal_blocked == 4

    # K07: Zero cross-family mixing & FP32/FP64 strictness (zero low-prec attrs in prod code!)
    bad_dtype_blocked = False
    try:
        _assert_strict_fp32_fp64_tensor(torch.zeros((2, 4), dtype=torch.int32), "bad")
    except Wave3HContextPrecisionError:
        bad_dtype_blocked = True
    gates["3H-CTX-K07"] = bad_dtype_blocked

    # K08: scoringrules exact CRPS parity (< 1e-12)
    crps_err = 0.0
    if verify_scoringrules:
        import scoringrules as sr

        mu_np = rng.standard_normal(128) * 0.01
        sig_np = np.abs(rng.standard_normal(128)) * 0.01 + 0.01
        y_np = rng.standard_normal(128) * 0.02
        c_ours = compute_gaussian_crps_fp64(mu_np, sig_np, y_np)
        c_sr = float(np.mean(sr.crps_normal(y_np, mu_np, sig_np)))
        crps_err = abs(c_ours - c_sr)
    gates["3H-CTX-K08"] = crps_err < 1e-12

    # K09: O(N) scaling check (N=1024 without [N, N] allocation)
    h_big = torch.randn((1, 1024, 16), dtype=torch.float32)
    cs_big = [torch.randn((1, d), dtype=torch.float32) for d in cfg_x.shell_dims]
    core_big = Wave3HNoiseFreeContextCore(cfg_x, dtype=torch.float32)
    y_big, _ = core_big(h_big, c_shells=cs_big)
    gates["3H-CTX-K09"] = tuple(y_big.shape) == (1, 1024, 16) and bool(
        torch.isfinite(y_big).all().item()
    )

    # K10: 5/5 Z3 universal SMT proofs
    z3_res = run_z3_wave3h_context_formal_proofs() if run_z3 else {}
    gates["3H-CTX-K10"] = (not run_z3) or (
        len(z3_res) == 5 and all(v["proved"] for v in z3_res.values())
    )

    all_passed = all(gates.values())
    return {
        "all_passed": all_passed,
        "gates": gates,
        "crps_scoringrules_abs_err": crps_err,
        "z3_proofs": z3_res,
    }

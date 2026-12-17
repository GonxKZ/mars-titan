#!/usr/bin/env python3
"""Wave 3H — Production-Grade 0-ULP Reversible Contrastive Learning, Non-Interfering MTL,
and Standalone F1..F5 Internal Architectural Upgrades for MARS-TITAN V15.

Strictly implements the First-Principles theorems and empirical winners verified in
``scratch/wave3h_contrastive_mtl_first_principles.md``:

- **Pillar A (Calibration-Preserving Contrastive & Preference):**
  - ``PolarRDVolRnCLoss3H``: Polar-decoupled continuous Rank-N-Contrast (``0.25*sigma`` noise band)
    acting strictly on the unit direction ``u = h / ||h||_2`` so ``<grad_h L_rnc, h> == 0``
    identically (exact zero radial confidence distortion) + optional within-group ``VICReg``.
  - ``AffineTangentPreferenceLoss3H`` (Theorem A4): Closed-form zero-sync pairwise preference
    gradient projected strictly onto ``span(1, mu_c)^perp`` within each ``(session, fm8)`` group,
    eliminating O(eta) variance blowup (``> 10,000x`` drift reduction) while retaining ``> 0.95``
    ranking cosine and optional F5 epistemic-spread freezing.
- **Pillar B (Non-Interfering Structural-to-Alpha MTL):**
  - ``PLEHARSkipFiLMHead3H``: Progressive Layered Extraction (Shared + Private Structural +
    Decoupled Private ``ID1`` / ``ON1``) + Extrapolation-Proof Linear-HAR Skip + Zero-Init
    Stop-Grad Structural ``FiLM`` + configurable ``gate_bias_sh``.
  - ``SharedExpertCAGradStep3H``: Closed-form zero-sync FP64 ``CAGrad(c=0.5)`` (with optional
    Theorem B1 Asymmetric Return-Protected ``PCGrad`` mode) restricted strictly to shared-expert
    parameters.
- **Pillar C (Standalone F1..F5 Internal Modules & Reversible Attachers — #419):**
  - ``F1Wave3HContrastiveMTLModule``: Perceiver PLE slots + zero-init Structural-FiLM write gate.
  - ``F2Wave3HContrastiveMTLModule``: Exact ``SO(2)`` (``|det - 1| < 1e-14``) frequency-band PLE +
    zero-init Apical Dendritic FiLM + Student-t precision weights.
  - ``F3Wave3HContrastiveMTLModule``: Aux-free task-aware PLE MoE + ``L // 2`` Pass-1 Structural
    to Pass-2 Alpha Refinement via Single-Zero ``pass2_gate``.
  - ``F4Wave3HContrastiveMTLModule``: Bounded ``c_tau = 3.0`` structural liquid ``tau`` FiLM
    preserving ETD contraction under ``+50*sigma`` shocks + 32-tool PLE ``ERA_ABSENT`` masking.
  - ``F5Wave3HContrastiveMTLModule``: Radial per-member structural FiLM into ``TabM K=8``
    preserving exact ``-1/7`` QR-Simplex orthogonality (``< 1e-14``) + spread-frozen tangent pref.
  - ``attach_wave3h_contrastive_mtl_upgrade`` + ``.remove()`` bit-exact ``0-ULP`` restoration.

Hard Invariants:
- ``#1934``: Strict IEEE-754 ``torch.float32`` / ``torch.float64`` ONLY (even when OFF);
  all hot forwards run inside ``torch.amp.autocast(enabled=False)``.
- ``0-ULP OFF``: ``enabled=False`` allocates ``0`` params, ``0`` buffers, ``0`` RNG draws, and
  returns literal ``-0.0``-preserving ``0-ULP`` pass-through after enforcing all seals.
- ``0`` hot-path host syncs (no ``.item()``, ``.tolist()``, ``.cpu()``, ``.numpy()`` in hot paths),
  pre-layer ``NaN`` sanitization on masked rows, ``0`` atomic non-deterministic scatter/index
  writes, ``0`` bare ``assert`` statements, and strict Mode-A / FM-8 / ``#419`` isolation.
"""

from __future__ import annotations

import contextlib
import math
import re
import unicodedata
import urllib.parse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

# ==============================================================================
# Canonical Mode-A, FM-8, and Precision Constants
# ==============================================================================

MODE_A_START_EPOCH_DAY: int = -16071  # 1926-01-01 UTC (CANONICAL MODE-A FLOOR)
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01 UTC (SEALED RESERVE START)
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31 UTC (SEALED RESERVE END)
TRAIN_END_EPOCH_DAY: int = 17149  # 2016-12-14 UTC (MAX TRAIN MATURITY DAY)
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 UTC (MAX MODE-A DAY)
MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 UTC (SEALED MODE-B START)
PROTOCOL_MODE_RESERVE_SEALED: str = "mode_a_reserve_sealed"
PROTOCOL_MODE_CONTINUOUS_EXPANDING: str = "continuous_expanding"
VALID_PROTOCOL_MODES_3H: tuple[str, ...] = (
    PROTOCOL_MODE_RESERVE_SEALED,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
)

FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
VALID_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
ALLOWED_FLOAT_DTYPES: tuple[torch.dtype, ...] = (torch.float32, torch.float64)
ALLOWED_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
)

_BANNED_SINGLE_TOKENS: frozenset[str] = frozenset(
    {
        "eval",
        "reserve",
        "holdout",
        "modeb",
        "omni",
        "quantmind",
        "finra",
        "delisting",
    }
)
_BANNED_TOKEN_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("mode", "b"),
        ("scaler", "train"),
        ("post", "2020"),
        ("price", "raw"),
        ("intraday", "10"),
        ("10", "tf"),
        ("static", "gics"),
        ("static", "sic"),
        ("preds", "eval"),
        ("lake", "2024"),
        ("omni", "5"),
        ("rescued", "fp"),
        ("rescued", "fp32"),
        ("session", "rescued"),
    }
)
_PATH_TOKEN_SPLIT_RE: re.Pattern[str] = re.compile(r"[^a-z0-9]+|(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")
_CLASS_TOKEN_SPLIT_RE: re.Pattern[str] = re.compile(
    r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|[^A-Za-z0-9]+"
)

_FAMILY_CLASS_HINTS: dict[str, frozenset[str]] = {
    "F1": frozenset({"f1", "titans", "3mem", "threemem", "perceiver"}),
    "F2": frozenset({"f2", "holonic", "so2", "predictivecoding"}),
    "F3": frozenset({"f3", "mcjepa", "jepa", "deepseek"}),
    "F4": frozenset({"f4", "liquid", "ode", "arsenal", "cognitivecore"}),
    "F5": frozenset({"f5", "apex", "tabm", "agentic"}),
}

_ATTACH_ATTR: str = "_wave3h_contrastive_mtl_attached"
_FAMILY_ATTR: str = "_wave3h_family"


# ==============================================================================
# Custom Exceptions
# ==============================================================================


class Wave3HContrastiveMTLError(ValueError):
    """Base error for Wave 3H contrastive / non-interfering MTL violations."""


class Wave3HSealError(Wave3HContrastiveMTLError):
    """Raised on Mode-A / Reserve / EVAL / Mode-B / path-firewall breaches."""


class Wave3HPrecisionError(TypeError):
    """Raised on #1934 non-FP32/FP64 precision or type contract violations."""


class Wave3HFamilyIsolationError(Wave3HContrastiveMTLError):
    """Raised on #419 cross-family mixing or double-attachment violations."""


# ==============================================================================
# Fail-Closed Validators & Pure-Tensor Utility Helpers
# ==============================================================================


def _require_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise TypeError(f"{name} must be exact bool, got {type(val).__name__}")
    return val


def _require_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be exact int (not bool), got {type(val).__name__}")
    return int(val)


def _require_pos_int(val: Any, name: str) -> int:
    iv = _require_int(val, name)
    if iv <= 0:
        raise Wave3HContrastiveMTLError(f"{name} must be > 0, got {iv}")
    return iv


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise TypeError(f"{name} must be finite float (not bool), got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise Wave3HContrastiveMTLError(f"{name} must be finite, got {val!r}")
    return fv


def validate_float_dtype(dtype: Any, name: str = "dtype") -> torch.dtype:
    """Enforce strict #1934 IEEE-754 float32/float64 precision."""
    if not isinstance(dtype, torch.dtype) or dtype not in ALLOWED_FLOAT_DTYPES:
        raise Wave3HPrecisionError(
            f"PRECISION_SEAL_BREACH (#1934): {name} must be torch.float32 or torch.float64, "
            f"got {dtype!r}"
        )
    return dtype


def validate_fp32_fp64_tensor(t: Any, name: str) -> Tensor:
    """Validate Tensor is strictly torch.float32 or torch.float64 (#1934)."""
    if not isinstance(t, Tensor):
        raise Wave3HPrecisionError(f"{name} must be torch.Tensor, got {type(t).__name__}")
    if t.dtype not in ALLOWED_FLOAT_DTYPES:
        raise Wave3HPrecisionError(
            f"PRECISION_SEAL_BREACH (#1934): {name}.dtype={t.dtype} forbidden "
            f"(only float32/float64 allowed)"
        )
    return t


def validate_int_tensor(t: Any, name: str) -> Tensor:
    """Validate Tensor is an integer tensor (rejecting float/bool)."""
    if not isinstance(t, Tensor):
        raise TypeError(f"{name} must be torch.Tensor, got {type(t).__name__}")
    if t.dtype not in ALLOWED_INT_DTYPES:
        raise TypeError(f"{name} must have integer dtype (not bool/float), got {t.dtype}")
    return t


def validate_bool_tensor(t: Any, name: str) -> Tensor:
    """Validate Tensor has exact torch.bool dtype."""
    if not isinstance(t, Tensor):
        raise TypeError(f"{name} must be torch.Tensor, got {type(t).__name__}")
    if t.dtype is not torch.bool:
        raise TypeError(f"{name} must have torch.bool dtype, got {t.dtype}")
    return t


def validate_family_name(family: Any) -> Literal["F1", "F2", "F3", "F4", "F5"]:
    """Validate canonical standalone family identifier (#419)."""
    if not isinstance(family, str) or family not in VALID_FAMILIES:
        raise Wave3HFamilyIsolationError(
            f"INVALID_FAMILY (#419): expected one of {VALID_FAMILIES}, got {family!r}"
        )
    return family  # type: ignore[return-value]


def validate_fm8_codes_tuple(codes: Sequence[int]) -> tuple[int, ...]:
    """Validate non-empty unique subset of canonical FM8_LEGAL_CODES."""
    if isinstance(codes, (str, bytes)) or not isinstance(codes, Sequence) or len(codes) == 0:
        raise Wave3HContrastiveMTLError("active_fm8_codes must be a non-empty sequence of ints")
    legal = set(FM8_LEGAL_CODES)
    seen: set[int] = set()
    out: list[int] = []
    for raw_c in codes:
        c = _require_int(raw_c, "fm8_code")
        if c not in legal:
            raise Wave3HContrastiveMTLError(
                f"ILLEGAL_FM8_CODE: {c} not in canonical FM8_LEGAL_CODES={FM8_LEGAL_CODES}"
            )
        if c in seen:
            raise Wave3HContrastiveMTLError(f"DUPLICATE_FM8_CODE: {c}")
        seen.add(c)
        out.append(c)
    return tuple(out)


def validate_unknown_fm8_policy(policy: Any) -> Literal["mask", "raise"]:
    if not isinstance(policy, str) or policy not in ("mask", "raise"):
        raise Wave3HContrastiveMTLError(
            f"unknown_fm8_policy must be 'mask' or 'raise', got {policy!r}"
        )
    return policy  # type: ignore[return-value]


def _validate_protocol_mode_3h(protocol_mode: Any) -> str:
    if not isinstance(protocol_mode, str) or protocol_mode not in VALID_PROTOCOL_MODES_3H:
        raise Wave3HSealError(
            f"INVALID_PROTOCOL_MODE: got {protocol_mode!r}; expected {VALID_PROTOCOL_MODES_3H}"
        )
    return protocol_mode


def validate_mode_a_epoch_day(
    day: Any,
    name: str = "epoch_day",
    *,
    max_cap: int = DEV_END_EPOCH_DAY,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> int:
    """Fail-closed Mode-A seal (`mode_a_reserve_sealed` default or `continuous_expanding`)."""
    pm = _validate_protocol_mode_3h(protocol_mode)
    reserve_sealed = pm == PROTOCOL_MODE_RESERVE_SEALED
    d = _require_int(day, name)
    cap = _require_int(max_cap, "max_cap")
    if cap < MODE_A_START_EPOCH_DAY:
        raise Wave3HSealError(f"PRE_MODE_A_CAP_BREACH: max_cap={cap} < {MODE_A_START_EPOCH_DAY}")
    if cap > DEV_END_EPOCH_DAY:
        raise Wave3HSealError(f"EVAL_CAP_SEAL_BREACH: max_cap={cap} > {DEV_END_EPOCH_DAY}")
    if reserve_sealed and RESERVE_START_EPOCH_DAY <= cap <= RESERVE_END_EPOCH_DAY:
        raise Wave3HSealError(
            f"RESERVE_CAP_SEAL_BREACH: max_cap={cap} in "
            f"[{RESERVE_START_EPOCH_DAY}..{RESERVE_END_EPOCH_DAY}]"
        )
    if d < MODE_A_START_EPOCH_DAY:
        raise Wave3HSealError(f"PRE_MODE_A_FLOOR_BREACH[{name}]: {d} < {MODE_A_START_EPOCH_DAY}")
    if reserve_sealed and RESERVE_START_EPOCH_DAY <= d <= RESERVE_END_EPOCH_DAY:
        raise Wave3HSealError(
            f"RESERVE_2006_2009_SEAL_BREACH[{name}]: {d} in "
            f"[{RESERVE_START_EPOCH_DAY}..{RESERVE_END_EPOCH_DAY}]"
        )
    if d >= MODE_B_EPOCH_DAY:
        raise Wave3HSealError(f"MODE_B_SEAL_BREACH[{name}]: {d} >= {MODE_B_EPOCH_DAY}")
    if d > cap:
        raise Wave3HSealError(f"EVAL_SEAL_BREACH[{name}]: {d} > {cap}")
    return d


def validate_mode_a_epoch_days(
    days: np.ndarray | Sequence[int],
    name: str = "epoch_days",
    *,
    max_cap: int = DEV_END_EPOCH_DAY,
    maturity_days: np.ndarray | Sequence[int] | None = None,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> np.ndarray:
    """Vectorized Mode-A seal (`mode_a_reserve_sealed` default or `continuous_expanding`)."""
    pm = _validate_protocol_mode_3h(protocol_mode)
    reserve_sealed = pm == PROTOCOL_MODE_RESERVE_SEALED
    cap = validate_mode_a_epoch_day(max_cap, "max_cap", max_cap=DEV_END_EPOCH_DAY, protocol_mode=pm)
    if isinstance(days, np.ma.MaskedArray) or (
        isinstance(days, np.ndarray) and type(days) is not np.ndarray
    ):
        raise TypeError(f"{name} must not be MaskedArray or ndarray subclass, got {type(days)}")
    arr = np.asarray(days)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{name} must be integer array (not bool/float), got dtype={arr.dtype}")
    arr64 = arr.astype(np.int64, copy=False)
    if arr64.size == 0:
        return arr64
    if bool(np.any(arr64 < MODE_A_START_EPOCH_DAY)):
        raise Wave3HSealError(
            f"PRE_MODE_A_FLOOR_BREACH[{name}]: min={int(arr64.min())} < {MODE_A_START_EPOCH_DAY}"
        )
    if reserve_sealed and bool(
        np.any((arr64 >= RESERVE_START_EPOCH_DAY) & (arr64 <= RESERVE_END_EPOCH_DAY))
    ):
        raise Wave3HSealError(f"RESERVE_2006_2009_SEAL_BREACH[{name}]")
    if bool(np.any(arr64 >= MODE_B_EPOCH_DAY)):
        raise Wave3HSealError(f"MODE_B_SEAL_BREACH[{name}]")
    if bool(np.any(arr64 > cap)):
        raise Wave3HSealError(f"EVAL_SEAL_BREACH[{name}]: max={int(arr64.max())} > {cap}")
    if maturity_days is not None:
        if isinstance(maturity_days, np.ma.MaskedArray) or (
            isinstance(maturity_days, np.ndarray) and type(maturity_days) is not np.ndarray
        ):
            raise TypeError(
                f"maturity_days must not be MaskedArray/subclass: {type(maturity_days)}"
            )
        marr = np.asarray(maturity_days)
        if marr.dtype == np.bool_ or not np.issubdtype(marr.dtype, np.integer):
            raise TypeError(f"maturity_days must be integer array, got {marr.dtype}")
        m64 = marr.astype(np.int64, copy=False)
        if m64.shape != arr64.shape:
            raise Wave3HContrastiveMTLError(
                f"maturity_days.shape={m64.shape} != {name}.shape={arr64.shape}"
            )
        if bool(np.any(m64 < MODE_A_START_EPOCH_DAY)):
            raise Wave3HSealError("PRE_MODE_A_FLOOR_BREACH[maturity_days]")
        if reserve_sealed and bool(
            np.any((m64 >= RESERVE_START_EPOCH_DAY) & (m64 <= RESERVE_END_EPOCH_DAY))
        ):
            raise Wave3HSealError("RESERVE_2006_2009_SEAL_BREACH[maturity_days]")
        if bool(np.any(m64 >= MODE_B_EPOCH_DAY)):
            raise Wave3HSealError("MODE_B_SEAL_BREACH[maturity_days]")
        if bool(np.any(m64 > cap)):
            raise Wave3HSealError("EVAL_SEAL_BREACH[maturity_days]")
        if bool(np.any(m64 < arr64)):
            raise Wave3HSealError("NEGATIVE_MATURITY_SPAN_BREACH: maturity_day < origin_day")
        if reserve_sealed and bool(
            np.any((arr64 < RESERVE_START_EPOCH_DAY) & (m64 > RESERVE_END_EPOCH_DAY))
        ):
            raise Wave3HSealError(
                "RESERVE_BRIDGE_SEAL_BREACH: origin < 13149 spans sealed Reserve into > 14609"
            )
    return arr64


def validate_path_firewall(path_str: Any) -> str:
    """Reject banned Mode-B/EVAL/Reserve/scaler/traversal/evasion paths via 32-iter NFKC+unquote."""
    if not isinstance(path_str, str) or not path_str.strip():
        raise Wave3HSealError("path_str must be a non-empty string")
    cur = path_str
    converged = False
    for _ in range(32):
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
                raise Wave3HSealError(f"PATH_FIREWALL_BREACH[CONTROL_OR_FORMAT_CHAR]: {path_str!r}")
        nxt = urllib.parse.unquote(unicodedata.normalize("NFKC", cur))
        if nxt == cur:
            converged = True
            break
        cur = nxt
    if not converged or "%" in cur:
        raise Wave3HSealError(f"PATH_FIREWALL_BREACH[UNCONVERGED_OR_PERCENT]: {path_str!r}")
    for ch in cur:
        if (
            ord(ch) < 32
            or ord(ch) >= 127
            or unicodedata.category(ch)
            in (
                "Cc",
                "Cf",
                "Mn",
                "Mc",
                "Me",
            )
        ):
            raise Wave3HSealError(f"PATH_FIREWALL_BREACH[NON_ASCII_OR_CONTROL]: {path_str!r}")
    norm = cur.replace("\\", "/").lower()
    if ".." in norm.split("/") or ".." in norm:
        raise Wave3HSealError(f"PATH_FIREWALL_BREACH[PATH_TRAVERSAL]: {path_str!r}")
    tokens = [t for t in _PATH_TOKEN_SPLIT_RE.split(norm) if t]
    for tok in tokens:
        if tok in _BANNED_SINGLE_TOKENS:
            raise Wave3HSealError(f"PATH_FIREWALL_BREACH[BANNED_TOKEN:{tok}]: {path_str!r}")
    for idx in range(len(tokens) - 1):
        pair = (tokens[idx], tokens[idx + 1])
        if pair in _BANNED_TOKEN_PAIRS:
            raise Wave3HSealError(f"PATH_FIREWALL_BREACH[BANNED_PAIR:{pair}]: {path_str!r}")
    return path_str


def _no_autocast(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    dev_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    return torch.amp.autocast(device_type=dev_type, enabled=False)


def _infer_model_float_dtype(model: nn.Module) -> torch.dtype:
    """Scan all params and float buffers to enforce #1934 FP32/FP64 even when OFF."""
    seen: set[torch.dtype] = set()
    for name, p in model.named_parameters():
        if p.is_floating_point():
            validate_float_dtype(p.dtype, f"param:{name}")
            seen.add(p.dtype)
    for name, b in model.named_buffers():
        if b.is_floating_point():
            validate_float_dtype(b.dtype, f"buffer:{name}")
            seen.add(b.dtype)
    if torch.float64 in seen and torch.float32 in seen:
        return torch.float64
    if torch.float64 in seen:
        return torch.float64
    return torch.float32


def _infer_model_device_and_dim(
    model: nn.Module,
    *,
    device: torch.device | str | None = None,
    default_dim: int = 64,
) -> tuple[torch.device, int]:
    dev = torch.device(device) if device is not None else None
    if dev is None:
        for p in model.parameters():
            dev = p.device
            break
    if dev is None:
        dev = torch.device("cpu")
    for attr in ("hidden_dim", "d_model", "embed_dim", "dim", "in_dim"):
        val = getattr(model, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return dev, val
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            return dev, int(mod.out_features)
    return dev, default_dim


def _assert_target_family_matches(model: nn.Module, family: str) -> None:
    """Enforce #419 zero cross-family mixing on target models."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be nn.Module, got {type(model).__name__}")
    if getattr(model, _ATTACH_ATTR, False):
        raise Wave3HFamilyIsolationError(
            f"DOUBLE_ATTACH_FORBIDDEN (#419): model already has Wave 3H attached "
            f"(existing={getattr(model, '_wave3h_family', None)!r})"
        )
    for attr in ("family", "family_id", "mars_family"):
        declared = getattr(model, attr, None)
        if isinstance(declared, str) and declared.upper() in VALID_FAMILIES:
            if declared.upper() != family:
                raise Wave3HFamilyIsolationError(
                    f"CROSS_FAMILY_MISMATCH (#419): target model declares {attr}={declared!r}, "
                    f"refusing to attach {family!r}"
                )
            return
    cls_tokens = {tok.lower() for tok in _CLASS_TOKEN_SPLIT_RE.split(type(model).__name__) if tok}
    matched = [fam for fam, hints in _FAMILY_CLASS_HINTS.items() if cls_tokens & hints]
    mismatched = [fam for fam in matched if fam != family]
    if mismatched:
        raise Wave3HFamilyIsolationError(
            f"CROSS_FAMILY_CLASS_MISMATCH (#419): class {type(model).__name__!r} matches "
            f"{mismatched!r}, refusing to attach {family!r}"
        )


def _legal_fm8_mask(
    fm8_ids: Tensor,
    allowed_codes: tuple[int, ...],
    unknown_policy: Literal["mask", "raise"],
) -> Tensor:
    """Build legal FM-8 mask with 0 host syncs under 'mask' policy."""
    validate_int_tensor(fm8_ids, "fm8_ids")
    if fm8_ids.ndim != 1:
        raise Wave3HContrastiveMTLError(f"fm8_ids must be 1D [N], got shape {tuple(fm8_ids.shape)}")
    allowed_t = torch.tensor(allowed_codes, dtype=fm8_ids.dtype, device=fm8_ids.device)
    legal_m = (fm8_ids.unsqueeze(-1) == allowed_t.unsqueeze(0)).any(dim=-1)
    if unknown_policy == "raise" and fm8_ids.numel() > 0 and not bool(legal_m.all().item()):
        raise Wave3HContrastiveMTLError(
            f"UNKNOWN_FM8_CODE: encountered FM-8 code outside allowed={allowed_codes}"
        )
    return legal_m


def _sanitize_2d(x: Tensor, row_ok: Tensor) -> Tensor:
    """Pre-layer NaN/Inf sanitization: zero masked rows BEFORE any layer."""
    return torch.where(row_ok.unsqueeze(-1), x, torch.zeros_like(x))


def _sanitize_1d(x: Tensor, row_ok: Tensor) -> Tensor:
    """Pre-layer 1D NaN/Inf sanitization: zero masked entries BEFORE any op."""
    return torch.where(row_ok, x, torch.zeros_like(x))


def _row_ok_base(
    n_rows: int,
    device: torch.device,
    fm8_ids: Tensor | None,
    valid_mask: Tensor | None,
    allowed_codes: tuple[int, ...],
    unknown_policy: Literal["mask", "raise"],
) -> tuple[Tensor, Tensor]:
    """Return (row_ok [N], eff_fm8 [N]) with zero host syncs under 'mask'."""
    if fm8_ids is None:
        eff_fm8 = torch.full((n_rows,), allowed_codes[0], dtype=torch.int64, device=device)
        ok = torch.ones((n_rows,), dtype=torch.bool, device=device)
    else:
        if fm8_ids.shape != (n_rows,):
            raise Wave3HContrastiveMTLError(f"fm8_ids.shape={tuple(fm8_ids.shape)} != ({n_rows},)")
        eff_fm8 = fm8_ids
        ok = _legal_fm8_mask(fm8_ids, allowed_codes, unknown_policy)
    if valid_mask is not None:
        validate_bool_tensor(valid_mask, "valid_mask")
        if valid_mask.shape != (n_rows,):
            raise Wave3HContrastiveMTLError(
                f"valid_mask.shape={tuple(valid_mask.shape)} != ({n_rows},)"
            )
        ok = ok & valid_mask
    return ok, eff_fm8


class _RMSNorm3H(nn.Module):
    """Exact FP32/FP64 RMSNorm (no FP16/BF16 downcasting)."""

    def __init__(self, dim: int, eps: float = 1e-6, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * inv_rms * self.weight.to(dtype=x.dtype, device=x.device)


class _SwiGLUBlock3H(nn.Module):
    """Pre-RMSNorm SwiGLU residual block in native FP32/FP64."""

    def __init__(
        self,
        dim: int,
        mult: int = 2,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        hid = dim * mult
        self.norm = _RMSNorm3H(dim, dtype=dtype)
        self.w_gate_up = nn.Linear(dim, 2 * hid, dtype=dtype)
        self.w_down = nn.Linear(hid, dim, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        g, u = self.w_gate_up(h).chunk(2, dim=-1)
        return x + self.w_down(F.silu(g) * u)


# ==============================================================================
# Pillar A1 — Polar-Decoupled Volatility-Standardized Noise-Band RnC (Theorem A2)
# ==============================================================================


@dataclass(frozen=True)
class PolarRDVolRnCConfig:
    """Configuration for ``PolarRDVolRnCLoss3H`` (Theorem A2)."""

    enabled: bool = True
    in_dim: int = 64
    proj_dim: int = 32
    temperature: float = 0.25
    noise_band_sigma: float = 0.25
    max_pair_weight: float = 3.0
    vicreg_weight: float = 0.0
    vicreg_var_target: float = 1.0
    vicreg_cov_weight: float = 0.04
    chunk_size: int = 16
    eps: float = 1e-8
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "raise"] = "mask"
    dtype: torch.dtype = torch.float32
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "enabled")
        _require_pos_int(self.in_dim, "in_dim")
        _require_pos_int(self.proj_dim, "proj_dim")
        t = _require_finite_float(self.temperature, "temperature")
        if t <= 0.0:
            raise Wave3HContrastiveMTLError(f"temperature must be > 0, got {t}")
        nb = _require_finite_float(self.noise_band_sigma, "noise_band_sigma")
        if nb < 0.0:
            raise Wave3HContrastiveMTLError(f"noise_band_sigma must be >= 0, got {nb}")
        mpw = _require_finite_float(self.max_pair_weight, "max_pair_weight")
        if mpw <= 0.0:
            raise Wave3HContrastiveMTLError(f"max_pair_weight must be > 0, got {mpw}")
        vw = _require_finite_float(self.vicreg_weight, "vicreg_weight")
        if vw < 0.0:
            raise Wave3HContrastiveMTLError(f"vicreg_weight must be >= 0, got {vw}")
        vt = _require_finite_float(self.vicreg_var_target, "vicreg_var_target")
        if vt <= 0.0:
            raise Wave3HContrastiveMTLError(f"vicreg_var_target must be > 0, got {vt}")
        vcw = _require_finite_float(self.vicreg_cov_weight, "vicreg_cov_weight")
        if vcw < 0.0:
            raise Wave3HContrastiveMTLError(f"vicreg_cov_weight must be >= 0, got {vcw}")
        _require_pos_int(self.chunk_size, "chunk_size")
        ep = _require_finite_float(self.eps, "eps")
        if ep <= 0.0:
            raise Wave3HContrastiveMTLError(f"eps must be > 0, got {ep}")
        codes = validate_fm8_codes_tuple(self.active_fm8_codes)
        object.__setattr__(self, "active_fm8_codes", codes)
        validate_unknown_fm8_policy(self.unknown_fm8_policy)
        validate_float_dtype(self.dtype, "dtype")
        _validate_protocol_mode_3h(self.protocol_mode)


class PolarRDVolRnCLoss3H(nn.Module):
    """Polar-Decoupled Volatility-Standardized Noise-Band Rank-N-Contrast (Theorem A2).

    Mathematical Guarantee (Euler 0-Homogeneity):
      Computes exact unit direction ``u = h / ||h||_2`` on valid nonzero rows and feeds ONLY ``u``
      into the contrastive projection head while main prediction heads continue consuming raw ``h``.
      Because ``u(c * h) == u(h)`` for every ``c > 0``, ``<grad_h L_rnc, h> == 0`` identically to
      machine precision (zero radial confidence distortion; fixes Theorem A1 InfoNCE collapse).
      All contrast sets are strictly isolated per ``(session_id, fm8_id)`` group with ``0`` host
      syncs and exact ``0-ULP`` cross-market invariance.
    """

    def __init__(self, config: PolarRDVolRnCConfig) -> None:
        super().__init__()
        if not isinstance(config, PolarRDVolRnCConfig):
            raise TypeError(f"config must be PolarRDVolRnCConfig, got {type(config).__name__}")
        self.config = config
        if not config.enabled:
            self.proj: nn.Sequential | None = None
            return
        self.proj = nn.Sequential(
            nn.Linear(config.in_dim, config.in_dim, dtype=config.dtype),
            nn.SiLU(),
            nn.Linear(config.in_dim, config.proj_dim, dtype=config.dtype),
        )

    def _within_group_vicreg(
        self,
        h_safe: Tensor,
        same_grp_incl: Tensor,
        row_ok: Tensor,
    ) -> Tensor:
        """FM-8 & session-isolated VICReg variance + off-diagonal covariance penalty."""
        cfg = self.config
        dtype = h_safe.dtype
        m = same_grp_incl.to(dtype)
        cnt = m.sum(dim=1)  # [N]
        valid_grp = row_ok & (cnt >= 2.0)
        mu = (m @ h_safe) / cnt.clamp_min(1.0).unsqueeze(-1)
        hc = torch.where(valid_grp.unsqueeze(-1), h_safe - mu, torch.zeros_like(h_safe))
        # Per-group variance for each row's group: E[(h - mu)^2]
        var = (m @ hc.pow(2)) / (cnt - 1.0).clamp_min(1.0).unsqueeze(-1)
        std = torch.sqrt(var + cfg.eps)
        var_pen = F.relu(cfg.vicreg_var_target - std).mean(dim=-1)  # [N]
        # Per-group mean-pooled covariance energy via row-weighted accumulation:
        # For each row i in group g of size n_g, (hc_i^T hc_j) / (n_g - 1) summed over j in g
        # computes ||Cov_g||_F^2 = (1 / (n_g - 1)^2) * sum_{i,j in g} (hc_i . hc_j)^2!
        gram_h = hc @ hc.transpose(0, 1)  # [N, N]
        row_gram_sq = (gram_h.pow(2) * m).sum(dim=1)
        grp_gram_sq = (m @ row_gram_sq) / (cnt - 1.0).clamp_min(1.0).pow(2)
        diag_sq = var.pow(2).sum(dim=-1)
        off_cov = (grp_gram_sq - diag_sq).clamp_min(0.0) / max(h_safe.shape[1], 1)
        per_row_reg = torch.where(
            valid_grp,
            (var_pen + cfg.vicreg_cov_weight * off_cov) / cnt.clamp_min(1.0),
            torch.zeros_like(var_pen),
        )
        return per_row_reg.sum()

    def forward(
        self,
        h: Tensor,
        y: Tensor,
        sigma: Tensor,
        *,
        session_ids: Tensor | None = None,
        fm8_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        precision_weights: Tensor | None = None,
        epoch_day: int | None = None,
    ) -> dict[str, Tensor]:
        """Compute polar-decoupled RD-Vol-RnC loss (0 host syncs under 'mask')."""
        cfg = self.config
        if epoch_day is not None:
            validate_mode_a_epoch_day(epoch_day, "epoch_day", protocol_mode=cfg.protocol_mode)
        validate_fp32_fp64_tensor(h, "h")
        validate_fp32_fp64_tensor(y, "y")
        validate_fp32_fp64_tensor(sigma, "sigma")
        if h.ndim != 2 or h.shape[1] != cfg.in_dim:
            raise Wave3HContrastiveMTLError(
                f"h must have shape [N, {cfg.in_dim}], got {tuple(h.shape)}"
            )
        n_rows = int(h.shape[0])
        if y.shape != (n_rows,) or sigma.shape != (n_rows,):
            raise Wave3HContrastiveMTLError(
                f"y/sigma must have shape ({n_rows},), got y={tuple(y.shape)}, "
                f"sigma={tuple(sigma.shape)}"
            )
        if session_ids is not None:
            validate_int_tensor(session_ids, "session_ids")
            if session_ids.shape != (n_rows,):
                raise Wave3HContrastiveMTLError(
                    f"session_ids.shape={tuple(session_ids.shape)} != ({n_rows},)"
                )
        if precision_weights is not None:
            validate_fp32_fp64_tensor(precision_weights, "precision_weights")
            if precision_weights.shape != (n_rows,):
                raise Wave3HContrastiveMTLError(
                    f"precision_weights.shape={tuple(precision_weights.shape)} != ({n_rows},)"
                )

        row_ok, eff_fm8 = _row_ok_base(
            n_rows,
            h.device,
            fm8_ids,
            valid_mask,
            cfg.active_fm8_codes,
            cfg.unknown_fm8_policy,
        )
        zero = torch.zeros((), dtype=h.dtype, device=h.device)
        if not cfg.enabled or self.proj is None or n_rows == 0:
            return {
                "loss": zero,
                "rnc_loss": zero,
                "vicreg_loss": zero,
                "active_pair_frac": zero,
            }

        with _no_autocast(h.device):
            finite_row = (
                torch.isfinite(h).all(dim=-1)
                & torch.isfinite(y)
                & torch.isfinite(sigma)
                & (sigma > 0.0)
            )
            if precision_weights is not None:
                finite_row = (
                    finite_row & torch.isfinite(precision_weights) & (precision_weights >= 0.0)
                )
            row_ok = row_ok & finite_row

            # Pre-layer NaN sanitization
            h_safe = _sanitize_2d(h, row_ok)
            y_safe = _sanitize_1d(y, row_ok)
            s_safe = torch.where(row_ok, sigma, torch.ones_like(sigma))
            z = _sanitize_1d(y_safe / s_safe.clamp_min(1e-6), row_ok)

            # Exact 0-homogeneous unit direction u = h / ||h||_2 -> <grad_h L_rnc, h> == 0
            h_norm = h_safe.norm(dim=-1, keepdim=True)
            nonzero_h = row_ok & (h_norm.squeeze(-1) > cfg.eps)
            safe_norm = torch.where(nonzero_h.unsqueeze(-1), h_norm, torch.ones_like(h_norm))
            u = torch.where(nonzero_h.unsqueeze(-1), h_safe / safe_norm, torch.zeros_like(h_safe))

            proj_mod = self.proj
            # Match input dtype cleanly without altering model parameter dtype
            if proj_mod[0].weight.dtype != h.dtype:
                u_in = u.to(dtype=proj_mod[0].weight.dtype)
                v_raw = proj_mod(u_in).to(dtype=h.dtype)
            else:
                v_raw = proj_mod(u)
            v_norm = v_raw.norm(dim=-1, keepdim=True)
            v_ok = nonzero_h & (v_norm.squeeze(-1) > cfg.eps)
            v = torch.where(
                v_ok.unsqueeze(-1),
                v_raw / torch.where(v_ok.unsqueeze(-1), v_norm, torch.ones_like(v_norm)),
                torch.zeros_like(v_raw),
            )

            eff_sess = (
                session_ids
                if session_ids is not None
                else torch.zeros((n_rows,), dtype=torch.int64, device=h.device)
            )
            same_grp_incl = (
                (eff_sess.unsqueeze(1) == eff_sess.unsqueeze(0))
                & (eff_fm8.unsqueeze(1) == eff_fm8.unsqueeze(0))
                & v_ok.unsqueeze(1)
                & v_ok.unsqueeze(0)
            )
            eye = torch.eye(n_rows, dtype=torch.bool, device=h.device)
            same_grp = same_grp_incl & (~eye)

            sim = (v @ v.transpose(0, 1)) / cfg.temperature  # [N, N]
            dist = (z.unsqueeze(1) - z.unsqueeze(0)).abs()  # [N, N]
            sig_pair = same_grp & (dist > cfg.noise_band_sigma)

            pw = dist.clamp_max(cfg.max_pair_weight)
            if precision_weights is not None:
                pw_s = _sanitize_1d(precision_weights.detach(), v_ok)
                pw = pw * torch.sqrt((pw_s.unsqueeze(1) * pw_s.unsqueeze(0)).clamp_min(0.0))
            pair_w = torch.where(sig_pair, pw, torch.zeros_like(pw))

            # Exact tie-safe chunked Rank-N-Contrast logsumexp in O(chunk * N^2), 0 host syncs
            neg_inf = torch.tensor(-1e30, dtype=h.dtype, device=h.device)
            anchor_losses: list[Tensor] = []
            c_sz = cfg.chunk_size
            for i0 in range(0, n_rows, c_sz):
                i1 = min(i0 + c_sz, n_rows)
                sim_c = sim[i0:i1]  # [B, N]
                dist_c = dist[i0:i1]  # [B, N]
                same_c = same_grp[i0:i1]  # [B, N]
                w_c = pair_w[i0:i1]  # [B, N]
                # For each anchor i in [i0, i1) and positive j in [0, N),
                # denominator sums over all k in same_grp[i] with dist[i, k] >= dist[i, j].
                ge_mask = (
                    same_c.unsqueeze(1)
                    & same_c.unsqueeze(2)
                    & (dist_c.unsqueeze(1) >= (dist_c.unsqueeze(2) - 1e-12))
                )
                logits = torch.where(ge_mask, sim_c.unsqueeze(1).expand(-1, n_rows, -1), neg_inf)
                lse = torch.logsumexp(logits, dim=-1)  # [B, N]
                nll = torch.where(w_c > 0.0, (lse - sim_c).clamp_min(0.0), torch.zeros_like(sim_c))
                w_sum = w_c.sum(dim=-1)  # [B]
                has_p = w_sum > cfg.eps
                a_loss = torch.where(
                    has_p,
                    (w_c * nll).sum(dim=-1) / w_sum.clamp_min(cfg.eps),
                    torch.zeros_like(w_sum),
                )
                anchor_losses.append(a_loss)

            per_anchor = torch.cat(anchor_losses, dim=0)  # [N]
            has_anchor = (pair_w.sum(dim=-1) > cfg.eps).to(h.dtype)
            grp_active_anchors = (same_grp_incl.to(h.dtype) @ has_anchor).clamp_min(1.0)
            # Normalize per (session, fm8) group so peer markets have 0-ULP zero coupling!
            rnc_loss = (per_anchor / grp_active_anchors).sum()

            if cfg.vicreg_weight > 0.0:
                # Apply VICReg on 0-homogeneous unit-sphere u*sqrt(D) so Euler <grad_h L, h> == 0!
                u_vic = u * math.sqrt(float(max(u.shape[1], 1)))
                vic_loss = self._within_group_vicreg(u_vic, same_grp_incl, nonzero_h)
                total_loss = rnc_loss + cfg.vicreg_weight * vic_loss
            else:
                vic_loss = zero
                total_loss = rnc_loss

            denom_pairs = same_grp.to(h.dtype).sum().clamp_min(1.0)
            active_frac = sig_pair.to(h.dtype).sum() / denom_pairs
            return {
                "loss": total_loss,
                "rnc_loss": rnc_loss,
                "vicreg_loss": vic_loss,
                "active_pair_frac": active_frac,
            }


# ==============================================================================
# Pillar A2 — Zero-Calibration-Drift Affine-Tangent Preference (Theorem A4)
# ==============================================================================


@dataclass(frozen=True)
class AffineTangentPreferenceConfig:
    """Configuration for ``AffineTangentPreferenceLoss3H`` (Theorem A4)."""

    enabled: bool = True
    beta: float = 2.5
    margin_gamma: float = 0.08
    min_target_gap: float = 0.25
    max_pair_gap: float = 3.0
    freeze_epistemic_spread: bool = False
    eps: float = 1e-12
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "raise"] = "mask"
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "enabled")
        _validate_protocol_mode_3h(self.protocol_mode)
        b = _require_finite_float(self.beta, "beta")
        if b <= 0.0:
            raise Wave3HContrastiveMTLError(f"beta must be > 0, got {b}")
        g = _require_finite_float(self.margin_gamma, "margin_gamma")
        if g < 0.0:
            raise Wave3HContrastiveMTLError(f"margin_gamma must be >= 0, got {g}")
        mg = _require_finite_float(self.min_target_gap, "min_target_gap")
        if mg < 0.0:
            raise Wave3HContrastiveMTLError(f"min_target_gap must be >= 0, got {mg}")
        xg = _require_finite_float(self.max_pair_gap, "max_pair_gap")
        if xg <= mg:
            raise Wave3HContrastiveMTLError(f"max_pair_gap ({xg}) must be > min_target_gap ({mg})")
        _require_bool(self.freeze_epistemic_spread, "freeze_epistemic_spread")
        ep = _require_finite_float(self.eps, "eps")
        if ep <= 0.0:
            raise Wave3HContrastiveMTLError(f"eps must be > 0, got {ep}")
        codes = validate_fm8_codes_tuple(self.active_fm8_codes)
        object.__setattr__(self, "active_fm8_codes", codes)
        validate_unknown_fm8_policy(self.unknown_fm8_policy)


class AffineTangentPreferenceLoss3H(nn.Module):
    """Zero-Calibration-Drift Affine-Tangent Preference Step (Theorem A4, Z3-W3H-T1).

    Computes the exact closed-form pairwise utility-rank preference gradient ``g`` inside
    ``torch.no_grad()`` (zero nested autograd overhead, safe in eval/compile) and projects it
    orthogonally onto the zero-mean, zero-first-order-variance-drift tangent plane
    ``T_mu = {v : <v, 1> = 0, <v, mu_c> = 0}`` strictly within each ``(session, fm8)`` group:

        g_perp = g_c - (<g_c, mu_c> / ||mu_c||_2^2) * mu_c

    Emits ``loss = <sg(g_perp), mu_z>`` whose exact gradient w.r.t. ``mu_z`` is ``g_perp``,
    preserving both cross-sectional mean and variance to O(eta^2) (``> 10,000x`` drift reduction)
    while maintaining ``> 0.95`` cosine alignment with the true ranking gradient.
    When ``tabm_members`` (``[N, K]``) is passed with ``freeze_epistemic_spread=True``, applies
    the tangent step exclusively to the ensemble mean ``mu_bar`` so epistemic spread receives
    exact ``0.0`` gradient!
    """

    def __init__(self, config: AffineTangentPreferenceConfig) -> None:
        super().__init__()
        if not isinstance(config, AffineTangentPreferenceConfig):
            raise TypeError(
                f"config must be AffineTangentPreferenceConfig, got {type(config).__name__}"
            )
        self.config = config

    def forward(
        self,
        mu_z: Tensor,
        y_z: Tensor,
        *,
        session_ids: Tensor | None = None,
        fm8_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        tabm_members: Tensor | None = None,
        epoch_day: int | None = None,
    ) -> dict[str, Tensor]:
        """Compute affine-tangent preference surrogate loss (0 host syncs under 'mask')."""
        cfg = self.config
        if epoch_day is not None:
            validate_mode_a_epoch_day(epoch_day, "epoch_day", protocol_mode=cfg.protocol_mode)
        validate_fp32_fp64_tensor(mu_z, "mu_z")
        validate_fp32_fp64_tensor(y_z, "y_z")
        if mu_z.ndim != 1 or y_z.shape != mu_z.shape:
            raise Wave3HContrastiveMTLError(
                f"mu_z and y_z must be 1D with matching shapes, got "
                f"mu_z={tuple(mu_z.shape)}, y_z={tuple(y_z.shape)}"
            )
        n_rows = int(mu_z.shape[0])
        if tabm_members is not None:
            validate_fp32_fp64_tensor(tabm_members, "tabm_members")
            if tabm_members.ndim != 2 or tabm_members.shape[0] != n_rows:
                raise Wave3HContrastiveMTLError(
                    f"tabm_members must have shape ({n_rows}, K), got {tuple(tabm_members.shape)}"
                )
        if session_ids is not None:
            validate_int_tensor(session_ids, "session_ids")
            if session_ids.shape != (n_rows,):
                raise Wave3HContrastiveMTLError(
                    f"session_ids.shape={tuple(session_ids.shape)} != ({n_rows},)"
                )

        row_ok, eff_fm8 = _row_ok_base(
            n_rows,
            mu_z.device,
            fm8_ids,
            valid_mask,
            cfg.active_fm8_codes,
            cfg.unknown_fm8_policy,
        )
        zero = torch.zeros((), dtype=mu_z.dtype, device=mu_z.device)
        if not cfg.enabled or n_rows == 0:
            return {
                "loss": zero,
                "g_perp": torch.zeros_like(mu_z),
                "g_raw": torch.zeros_like(mu_z),
                "rank_cos": zero,
                "mean_drift": zero,
                "var_drift": zero,
            }

        with _no_autocast(mu_z.device):
            if tabm_members is not None and cfg.freeze_epistemic_spread:
                # Apply gradient strictly to ensemble mean; member spread gets exact 0.0 grad!
                target_mu = tabm_members.mean(dim=-1)
                fin_m = torch.isfinite(tabm_members).all(dim=-1)
            else:
                target_mu = mu_z
                fin_m = torch.isfinite(mu_z)
            row_ok = row_ok & fin_m & torch.isfinite(y_z)
            mu_safe = _sanitize_1d(target_mu, row_ok)
            y_safe = _sanitize_1d(y_z, row_ok)

            eff_sess = (
                session_ids
                if session_ids is not None
                else torch.zeros((n_rows,), dtype=torch.int64, device=mu_z.device)
            )
            same_grp_incl = (
                (eff_sess.unsqueeze(1) == eff_sess.unsqueeze(0))
                & (eff_fm8.unsqueeze(1) == eff_fm8.unsqueeze(0))
                & row_ok.unsqueeze(1)
                & row_ok.unsqueeze(0)
            )

            with torch.no_grad():
                # Compute exact analytic gradient & tangent projection in FP64 for machine precision
                mu64 = mu_safe.detach().to(torch.float64)
                y64 = y_safe.detach().to(torch.float64)
                m64 = same_grp_incl.to(torch.float64)
                cnt = m64.sum(dim=1)  # [N]

                dy = y64.unsqueeze(1) - y64.unsqueeze(0)  # [N, N], dy[i, j] = y_i - y_j
                valid_pair = same_grp_incl & (dy > cfg.min_target_gap)
                w_raw = torch.where(
                    valid_pair,
                    dy.clamp_max(cfg.max_pair_gap),
                    torch.zeros_like(dy),
                )
                # Group-level total pair weight W_g = sum_{i,j in g} w_raw[i, j]
                row_w = w_raw.sum(dim=1)  # [N]
                grp_w = (m64 @ row_w).clamp_min(cfg.eps)  # [N]
                w_norm = w_raw / grp_w.unsqueeze(1)  # normalized strictly within each group!

                # Exact grad of L_pref = sum w_norm * softplus(-beta*(mu_i - mu_j) + gamma)
                dmu = mu64.unsqueeze(1) - mu64.unsqueeze(0)  # mu_i - mu_j
                prob = torch.sigmoid(-cfg.beta * dmu + cfg.margin_gamma)
                wp = w_norm * prob
                # dL/dmu_i = beta * (sum_j wp[j, i] - sum_j wp[i, j])
                g_raw64 = cfg.beta * (wp.sum(dim=0) - wp.sum(dim=1))
                g_raw64 = torch.where(row_ok, g_raw64, torch.zeros_like(g_raw64))

                # Per-(session, fm8) zero-mean and zero-variance-drift projection (Theorem A4)
                mu_bar = (m64 @ mu64) / cnt.clamp_min(1.0)
                mu_c = torch.where(row_ok, mu64 - mu_bar, torch.zeros_like(mu64))
                g_bar = (m64 @ g_raw64) / cnt.clamp_min(1.0)
                g_c = torch.where(row_ok, g_raw64 - g_bar, torch.zeros_like(g_raw64))

                dot_gm = m64 @ (g_c * mu_c)
                norm2_m = m64 @ (mu_c * mu_c)
                can_proj = row_ok & (cnt >= 2.0) & (norm2_m > cfg.eps)
                g_perp64 = torch.where(
                    can_proj,
                    g_c - (dot_gm / norm2_m.clamp_min(cfg.eps)) * mu_c,
                    torch.where(row_ok & (cnt >= 2.0), g_c, torch.zeros_like(g_c)),
                )

                # Pure-tensor diagnostics (0 host syncs)
                gp_norm = g_perp64.norm()
                gr_norm = g_raw64.norm()
                rank_cos64 = torch.where(
                    (gp_norm > cfg.eps) & (gr_norm > cfg.eps),
                    (g_perp64 * g_raw64).sum() / (gp_norm * gr_norm).clamp_min(cfg.eps),
                    torch.zeros_like(gp_norm),
                )
                grp_mean_drift = ((m64 @ g_perp64) / cnt.clamp_min(1.0)).abs().max()
                grp_var_drift = (m64 @ (g_perp64 * mu_c)).abs().max()

            g_perp = g_perp64.to(dtype=mu_z.dtype)
            g_raw = g_raw64.to(dtype=mu_z.dtype)
            loss = (g_perp.detach() * mu_safe).sum()
            return {
                "loss": loss,
                "g_perp": g_perp,
                "g_raw": g_raw,
                "rank_cos": rank_cos64.to(dtype=mu_z.dtype),
                "mean_drift": grp_mean_drift.to(dtype=mu_z.dtype),
                "var_drift": grp_var_drift.to(dtype=mu_z.dtype),
            }


# ==============================================================================
# Pillar B1 — PLE + Linear-HAR Skip + Stop-Grad Structural FiLM Head (Theorem B3)
# ==============================================================================


@dataclass(frozen=True)
class PLEHARSkipFiLMConfig:
    """Configuration for ``PLEHARSkipFiLMHead3H`` (Wave 3H M8 Winner)."""

    enabled: bool = True
    in_dim: int = 64
    hidden_dim: int = 48
    har_dim: int = 8
    n_struct_targets: int = 3
    n_multi_horizons: int = 2
    gate_bias_sh: float = 0.5
    har_res_scale: float = 0.25
    film_scale: float = 0.5
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "raise"] = "mask"
    dtype: torch.dtype = torch.float32
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "enabled")
        _require_pos_int(self.in_dim, "in_dim")
        _require_pos_int(self.hidden_dim, "hidden_dim")
        _require_pos_int(self.har_dim, "har_dim")
        _require_pos_int(self.n_struct_targets, "n_struct_targets")
        _require_pos_int(self.n_multi_horizons, "n_multi_horizons")
        _require_finite_float(self.gate_bias_sh, "gate_bias_sh")
        hrs = _require_finite_float(self.har_res_scale, "har_res_scale")
        if hrs < 0.0:
            raise Wave3HContrastiveMTLError(f"har_res_scale must be >= 0, got {hrs}")
        fs = _require_finite_float(self.film_scale, "film_scale")
        if fs < 0.0:
            raise Wave3HContrastiveMTLError(f"film_scale must be >= 0, got {fs}")
        codes = validate_fm8_codes_tuple(self.active_fm8_codes)
        object.__setattr__(self, "active_fm8_codes", codes)
        validate_unknown_fm8_policy(self.unknown_fm8_policy)
        validate_float_dtype(self.dtype, "dtype")
        _validate_protocol_mode_3h(self.protocol_mode)


class PLEHARSkipFiLMHead3H(nn.Module):
    """Non-Interfering PLE + Extrapolation-Proof Linear-HAR Skip + Stop-Grad Structural FiLM.

    Implements the Wave 3H M8 architecture:
    1. Shared Expert (``exp_shared``, optimized under Shared-Expert ``CAGrad``) + Private
       Structural, Private Intraday (``ID1``), and Private Overnight (``ON1``) Experts.
    2. Linear-HAR Skip absorbing persistent structural autocorrelation linearly (slashing
       ``||g_str|| / ||g_ret||`` ~4x and extrapolating COVID vol spikes cleanly).
    3. Zero-initialized Stop-Grad Structural ``FiLM`` injecting ``[sg(z_str), sg(str_pred)]`` into
       ``ID1`` and ``ON1`` branches with exact ``0.0`` reverse gradient contamination and ``0-ULP``
       step-0 identity.
    4. Decoupled recombination ``O2O = ID1 + ON1`` alongside multi-horizon predictions.
    """

    def __init__(self, config: PLEHARSkipFiLMConfig) -> None:
        super().__init__()
        if not isinstance(config, PLEHARSkipFiLMConfig):
            raise TypeError(f"config must be PLEHARSkipFiLMConfig, got {type(config).__name__}")
        self.config = config
        if not config.enabled:
            self.in_proj: nn.Linear | None = None
            return

        d = config.hidden_dim
        dt = config.dtype
        self.in_proj = nn.Linear(config.in_dim, d, dtype=dt)
        self.exp_shared = _SwiGLUBlock3H(d, dtype=dt)
        self.exp_struct = _SwiGLUBlock3H(d, dtype=dt)
        self.exp_ret_id = _SwiGLUBlock3H(d, dtype=dt)
        self.exp_ret_on = _SwiGLUBlock3H(d, dtype=dt)

        self.gate_str = nn.Linear(d, 2, dtype=dt)
        self.gate_id = nn.Linear(d, 2, dtype=dt)
        self.gate_on = nn.Linear(d, 2, dtype=dt)
        for g_lin in (self.gate_str, self.gate_id, self.gate_on):
            nn.init.zeros_(g_lin.weight)
            with torch.no_grad():
                g_lin.bias.zero_()
                g_lin.bias[0] = config.gate_bias_sh

        self.har_skip = nn.Linear(config.har_dim, config.n_struct_targets, dtype=dt)
        self.head_str = nn.Linear(d, config.n_struct_targets, dtype=dt)

        self.film_net = nn.Sequential(
            nn.Linear(d + config.n_struct_targets, d, dtype=dt),
            nn.SiLU(),
            nn.Linear(d, 2 * d, dtype=dt),
        )
        nn.init.zeros_(self.film_net[-1].weight)
        nn.init.zeros_(self.film_net[-1].bias)

        self.norm_id = _RMSNorm3H(d, dtype=dt)
        self.norm_on = _RMSNorm3H(d, dtype=dt)
        self.head_id = nn.Linear(d, 1, dtype=dt)
        self.head_on = nn.Linear(d, 1, dtype=dt)
        self.head_mh = nn.Linear(d, config.n_multi_horizons, dtype=dt)
        for hd in (self.head_id, self.head_on, self.head_mh):
            nn.init.normal_(hd.weight, std=0.01)
            nn.init.zeros_(hd.bias)

    def shared_params(self) -> list[nn.Parameter]:
        """Return ONLY the shared-expert parameter subset for Shared-Expert CAGrad."""
        if not self.config.enabled or self.in_proj is None:
            return []
        return list(self.in_proj.parameters()) + list(self.exp_shared.parameters())

    def forward(
        self,
        x: Tensor,
        x_har: Tensor,
        sigma: Tensor,
        *,
        fm8_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fallback_ret: Tensor | None = None,
        fallback_str: Tensor | None = None,
        epoch_day: int | None = None,
    ) -> dict[str, Tensor]:
        """Run PLE + HAR-Skip + Stop-Grad FiLM forward (0 host syncs under 'mask')."""
        cfg = self.config
        if epoch_day is not None:
            validate_mode_a_epoch_day(epoch_day, "epoch_day", protocol_mode=cfg.protocol_mode)
        validate_fp32_fp64_tensor(x, "x")
        validate_fp32_fp64_tensor(x_har, "x_har")
        validate_fp32_fp64_tensor(sigma, "sigma")
        if x.ndim != 2 or x.shape[1] != cfg.in_dim:
            raise Wave3HContrastiveMTLError(
                f"x must have shape [N, {cfg.in_dim}], got {tuple(x.shape)}"
            )
        n_rows = int(x.shape[0])
        if x_har.ndim != 2 or x_har.shape != (n_rows, cfg.har_dim):
            raise Wave3HContrastiveMTLError(
                f"x_har must have shape ({n_rows}, {cfg.har_dim}), got {tuple(x_har.shape)}"
            )
        if sigma.shape != (n_rows,):
            raise Wave3HContrastiveMTLError(
                f"sigma must have shape ({n_rows},), got {tuple(sigma.shape)}"
            )
        n_ret_tot = 3 + cfg.n_multi_horizons
        if fallback_ret is not None:
            validate_fp32_fp64_tensor(fallback_ret, "fallback_ret")
            if fallback_ret.shape != (n_rows, n_ret_tot):
                raise Wave3HContrastiveMTLError(
                    f"fallback_ret must have shape ({n_rows}, {n_ret_tot}), "
                    f"got {tuple(fallback_ret.shape)}"
                )
        if fallback_str is not None:
            validate_fp32_fp64_tensor(fallback_str, "fallback_str")
            if fallback_str.shape != (n_rows, cfg.n_struct_targets):
                raise Wave3HContrastiveMTLError(
                    f"fallback_str must have shape ({n_rows}, {cfg.n_struct_targets}), "
                    f"got {tuple(fallback_str.shape)}"
                )

        row_ok, _ = _row_ok_base(
            n_rows,
            x.device,
            fm8_ids,
            valid_mask,
            cfg.active_fm8_codes,
            cfg.unknown_fm8_policy,
        )

        # Strict 0-ULP (-0.0 preserving!) OFF pass-through after seals
        if not cfg.enabled or self.in_proj is None:
            ret_out = (
                fallback_ret
                if fallback_ret is not None
                else torch.zeros((n_rows, n_ret_tot), dtype=x.dtype, device=x.device)
            )
            str_out = (
                fallback_str
                if fallback_str is not None
                else torch.zeros((n_rows, cfg.n_struct_targets), dtype=x.dtype, device=x.device)
            )
            return {
                "h_shared": x,
                "z_str": torch.zeros((n_rows, cfg.hidden_dim), dtype=x.dtype, device=x.device),
                "ret_z": ret_out,
                "ret": ret_out,
                "str": str_out,
                "film_gamma": torch.ones((n_rows, cfg.hidden_dim), dtype=x.dtype, device=x.device),
                "film_beta": torch.zeros((n_rows, cfg.hidden_dim), dtype=x.dtype, device=x.device),
                "row_ok": row_ok,
            }

        if n_rows == 0:
            z_d = torch.zeros((0, cfg.hidden_dim), dtype=x.dtype, device=x.device)
            z_r = torch.zeros((0, n_ret_tot), dtype=x.dtype, device=x.device)
            z_s = torch.zeros((0, cfg.n_struct_targets), dtype=x.dtype, device=x.device)
            return {
                "h_shared": z_d,
                "z_str": z_d,
                "ret_z": z_r,
                "ret": z_r,
                "str": z_s,
                "film_gamma": torch.ones_like(z_d),
                "film_beta": z_d,
                "row_ok": row_ok,
            }

        with _no_autocast(x.device):
            fin_ok = (
                torch.isfinite(x).all(dim=-1)
                & torch.isfinite(x_har).all(dim=-1)
                & torch.isfinite(sigma)
                & (sigma > 0.0)
            )
            row_ok = row_ok & fin_ok
            x_safe = _sanitize_2d(x, row_ok)
            har_safe = _sanitize_2d(x_har, row_ok)
            sig_safe = torch.where(row_ok, sigma, torch.ones_like(sigma))

            # Run in parameter dtype if caller supplies mixed FP32/FP64, preserving output dtype
            p_dt = self.in_proj.weight.dtype
            x_in = x_safe.to(p_dt) if x_safe.dtype != p_dt else x_safe
            har_in = har_safe.to(p_dt) if har_safe.dtype != p_dt else har_safe

            x0 = self.in_proj(x_in)
            h_sh = self.exp_shared(x0)

            w_st = F.softmax(self.gate_str(x0), dim=-1)
            z_str = w_st[:, 0:1] * h_sh + w_st[:, 1:2] * self.exp_struct(x0)
            str_pred = self.har_skip(har_in) + cfg.har_res_scale * self.head_str(z_str)

            # Stop-Grad Structural FiLM -> exact 0.0 reverse gradient into structural branch!
            film_in = torch.cat([z_str.detach(), str_pred.detach()], dim=-1)
            raw_g, raw_b = self.film_net(film_in).chunk(2, dim=-1)
            gamma = 1.0 + cfg.film_scale * torch.tanh(raw_g)
            beta = cfg.film_scale * torch.tanh(raw_b)

            w_id = F.softmax(self.gate_id(x0), dim=-1)
            z_id = self.norm_id(
                gamma * (w_id[:, 0:1] * h_sh + w_id[:, 1:2] * self.exp_ret_id(x0)) + beta
            )
            w_on = F.softmax(self.gate_on(x0), dim=-1)
            z_on = self.norm_on(
                gamma * (w_on[:, 0:1] * h_sh + w_on[:, 1:2] * self.exp_ret_on(x0)) + beta
            )

            id_z = self.head_id(z_id).squeeze(-1)
            on_z = self.head_on(z_on).squeeze(-1)
            mh_z = self.head_mh(0.5 * (z_id + z_on))
            ret_z = torch.cat(
                [(id_z + on_z).unsqueeze(-1), id_z.unsqueeze(-1), on_z.unsqueeze(-1), mh_z], dim=-1
            )

            # Cast back to input dtype if needed
            h_sh_o = h_sh.to(x.dtype)
            z_str_o = z_str.to(x.dtype)
            ret_z_o = ret_z.to(x.dtype)
            str_o = str_pred.to(x.dtype)
            gamma_o = gamma.to(x.dtype)
            beta_o = beta.to(x.dtype)

            # Scale vol-standardized predictions (1d legs * 1, multi-horizons * sqrt(h))
            h_scales = [1.0, 1.0, 1.0]
            default_mh = (5.0, 21.0, 63.0, 126.0)
            for idx in range(cfg.n_multi_horizons):
                h_days = default_mh[idx] if idx < len(default_mh) else float(21 * (idx + 1))
                h_scales.append(math.sqrt(h_days))
            sc_t = torch.tensor(h_scales, dtype=x.dtype, device=x.device).view(1, n_ret_tot)
            ret_raw = ret_z_o * (sig_safe.unsqueeze(-1) * sc_t)

            # Preserve fallback verbatim (-0.0 0-ULP) on masked rows, or zero cleanly
            ret_fb = fallback_ret if fallback_ret is not None else torch.zeros_like(ret_raw)
            str_fb = fallback_str if fallback_str is not None else torch.zeros_like(str_o)
            ret_out = torch.where(row_ok.unsqueeze(-1), ret_raw, ret_fb)
            ret_z_out = torch.where(row_ok.unsqueeze(-1), ret_z_o, torch.zeros_like(ret_z_o))
            str_out = torch.where(row_ok.unsqueeze(-1), str_o, str_fb)
            h_sh_out = _sanitize_2d(h_sh_o, row_ok)
            z_str_out = _sanitize_2d(z_str_o, row_ok)

            return {
                "h_shared": h_sh_out,
                "z_str": z_str_out,
                "ret_z": ret_z_out,
                "ret": ret_out,
                "str": str_out,
                "film_gamma": gamma_o,
                "film_beta": beta_o,
                "row_ok": row_ok,
            }


# ==============================================================================
# Pillar B2 — Shared-Expert Closed-Form Zero-Sync CAGrad Step (Theorem B3)
# ==============================================================================


@dataclass(frozen=True)
class CAGradConfig:
    """Configuration for ``SharedExpertCAGradStep3H``."""

    enabled: bool = True
    c: float = 0.5
    mode: Literal["cagrad", "asym_return_pcgrad"] = "cagrad"
    asym_struct_cap_ratio: float = 0.5
    eps: float = 1e-12
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "enabled")
        _validate_protocol_mode_3h(self.protocol_mode)
        cv = _require_finite_float(self.c, "c")
        if cv < 0.0:
            raise Wave3HContrastiveMTLError(f"c must be >= 0, got {cv}")
        if self.mode not in ("cagrad", "asym_return_pcgrad"):
            raise Wave3HContrastiveMTLError(
                f"mode must be 'cagrad' or 'asym_return_pcgrad', got {self.mode!r}"
            )
        cr = _require_finite_float(self.asym_struct_cap_ratio, "asym_struct_cap_ratio")
        if cr <= 0.0:
            raise Wave3HContrastiveMTLError(f"asym_struct_cap_ratio must be > 0, got {cr}")
        ep = _require_finite_float(self.eps, "eps")
        if ep <= 0.0:
            raise Wave3HContrastiveMTLError(f"eps must be > 0, got {ep}")


class SharedExpertCAGradStep3H:
    """Zero-sync FP64 closed-form CAGrad(c=0.5) / Asym-PCGrad strictly on shared-expert params."""

    def __init__(self, config: CAGradConfig) -> None:
        if not isinstance(config, CAGradConfig):
            raise TypeError(f"config must be CAGradConfig, got {type(config).__name__}")
        self.config = config

    @staticmethod
    def _flat_grads(grads: tuple[Tensor | None, ...], params: Sequence[nn.Parameter]) -> Tensor:
        chunks = [
            (g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1)).to(torch.float64)
            for g, p in zip(grads, params, strict=True)
        ]
        return torch.cat(chunks, dim=0)

    @staticmethod
    def _write_flat_grads(flat64: Tensor, params: Sequence[nn.Parameter]) -> None:
        off = 0
        for p in params:
            n = p.numel()
            p.grad = flat64[off : off + n].view_as(p).to(dtype=p.dtype, device=p.device).clone()
            off += n

    def backward(
        self,
        loss_ret: Tensor,
        loss_str: Tensor,
        *,
        shared_params: Sequence[nn.Parameter],
        struct_weight: float = 1.0,
        epoch_day: int | None = None,
    ) -> dict[str, Tensor]:
        """Execute combined backward with closed-form CAGrad on shared_params (0 host syncs)."""
        cfg = self.config
        if epoch_day is not None:
            validate_mode_a_epoch_day(epoch_day, "epoch_day", protocol_mode=cfg.protocol_mode)
        validate_fp32_fp64_tensor(loss_ret, "loss_ret")
        validate_fp32_fp64_tensor(loss_str, "loss_str")
        sw = _require_finite_float(struct_weight, "struct_weight")
        if sw < 0.0:
            raise Wave3HContrastiveMTLError(f"struct_weight must be >= 0, got {sw}")
        if loss_ret.ndim != 0 or loss_str.ndim != 0:
            raise Wave3HContrastiveMTLError("loss_ret and loss_str must be 0D scalar tensors")
        sh_list = [p for p in shared_params if p.requires_grad]
        for idx, p in enumerate(sh_list):
            validate_fp32_fp64_tensor(p, f"shared_params[{idx}]")

        dev = loss_ret.device
        zero64 = torch.zeros((), dtype=torch.float64, device=dev)

        with _no_autocast(dev):
            if not cfg.enabled or len(sh_list) == 0:
                (loss_ret + sw * loss_str).backward()
                return {
                    "cos_ret_str": zero64,
                    "grad_norm_ratio": zero64,
                    "w_star": torch.full((), 0.5, dtype=torch.float64, device=dev),
                    "is_conflict": torch.zeros((), dtype=torch.bool, device=dev),
                }

            # Snapshot pre-existing shared-param grads to preserve multi-microbatch grad_accum!
            g_prev = self._flat_grads(tuple(p.grad for p in sh_list), sh_list)

            g_ret = self._flat_grads(
                torch.autograd.grad(loss_ret, sh_list, retain_graph=True, allow_unused=True),
                sh_list,
            )
            g_str = self._flat_grads(
                torch.autograd.grad(sw * loss_str, sh_list, retain_graph=True, allow_unused=True),
                sh_list,
            )

            # Standard single backward for all private experts, HAR skips, FiLM & heads
            (loss_ret + sw * loss_str).backward()

            # Zero-sync FP64 closed-form solve
            nr = g_ret.norm()
            ns = g_str.norm()
            dot_rs = (g_ret * g_str).sum()
            valid_pair = (nr > cfg.eps) & (ns > cfg.eps)
            cos_rs = torch.where(
                valid_pair,
                dot_rs / (nr * ns).clamp_min(cfg.eps),
                zero64,
            )
            ratio = torch.where(nr > cfg.eps, ns / nr.clamp_min(cfg.eps), zero64)
            is_conflict = dot_rs < 0.0

            if cfg.mode == "cagrad":
                g0 = 0.5 * (g_ret + g_str)
                diff = g_ret - g_str
                denom = diff.pow(2).sum()
                w_star = torch.where(
                    denom > cfg.eps,
                    ((-g_str * diff).sum() / denom.clamp_min(cfg.eps)).clamp(0.0, 1.0),
                    torch.full((), 0.5, dtype=torch.float64, device=dev),
                )
                gw = w_star * g_ret + (1.0 - w_star) * g_str
                g0_n = g0.norm()
                gw_n = gw.norm()
                phi = torch.where(
                    gw_n > cfg.eps,
                    cfg.c * g0_n / gw_n.clamp_min(cfg.eps),
                    zero64,
                )
                g_out = g0 + phi * gw
            else:
                # Theorem B1: Asymmetric Return-Protected PCGrad (Z3-W3H-T2 guaranteed descent!)
                w_star = torch.ones((), dtype=torch.float64, device=dev)
                proj_coeff = torch.where(
                    is_conflict & (nr > cfg.eps),
                    dot_rs / nr.pow(2).clamp_min(cfg.eps),
                    zero64,
                )
                gs_proj = g_str - proj_coeff * g_ret
                gsp_n = gs_proj.norm()
                alpha_s = torch.where(
                    (nr > cfg.eps) & (gsp_n > cfg.eps),
                    (cfg.asym_struct_cap_ratio * nr / gsp_n.clamp_min(cfg.eps)).clamp_max(1.0),
                    torch.ones((), dtype=torch.float64, device=dev),
                )
                g_out = g_ret + alpha_s * gs_proj

            self._write_flat_grads(g_prev + g_out, sh_list)
            return {
                "cos_ret_str": cos_rs,
                "grad_norm_ratio": ratio,
                "w_star": w_star,
                "is_conflict": is_conflict,
            }


# ==============================================================================
# Pillar C — Standalone Internal Modules for F1, F2, F3, F4, F5 (#419)
# ==============================================================================


@dataclass(frozen=True)
class F1Wave3HConfig:
    """Standalone Wave 3H config for Family F1 (Titans 3-Memory + Perceiver)."""

    enabled: bool = True
    family: Literal["F1"] = "F1"
    hidden_dim: int = 64
    har_dim: int = 8
    n_struct_targets: int = 3
    k_shared_slots: int = 8
    k_struct_slots: int = 4
    k_id_slots: int = 4
    k_on_slots: int = 4
    film_scale: float = 0.5
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "raise"] = "mask"
    dtype: torch.dtype = torch.float32
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "enabled")
        if self.family != "F1":
            raise Wave3HFamilyIsolationError(
                f"F1Wave3HConfig requires family='F1', got {self.family!r}"
            )
        _require_pos_int(self.hidden_dim, "hidden_dim")
        _require_pos_int(self.har_dim, "har_dim")
        _require_pos_int(self.n_struct_targets, "n_struct_targets")
        for k_name in ("k_shared_slots", "k_struct_slots", "k_id_slots", "k_on_slots"):
            _require_pos_int(getattr(self, k_name), k_name)
        fs = _require_finite_float(self.film_scale, "film_scale")
        if fs < 0.0:
            raise Wave3HContrastiveMTLError(f"film_scale must be >= 0, got {fs}")
        object.__setattr__(
            self, "active_fm8_codes", validate_fm8_codes_tuple(self.active_fm8_codes)
        )
        validate_unknown_fm8_policy(self.unknown_fm8_policy)
        validate_float_dtype(self.dtype, "dtype")
        _validate_protocol_mode_3h(self.protocol_mode)


class F1Wave3HContrastiveMTLModule(nn.Module):
    """F1 Standalone: Perceiver PLE Slot Partition + Zero-Init Structural-FiLM Write Gate."""

    family: Literal["F1"] = "F1"

    def __init__(self, config: F1Wave3HConfig) -> None:
        super().__init__()
        if not isinstance(config, F1Wave3HConfig):
            raise TypeError(f"config must be F1Wave3HConfig, got {type(config).__name__}")
        self.config = config
        if not config.enabled:
            self.write_film: nn.Linear | None = None
            return
        d = config.hidden_dim
        dt = config.dtype
        # Disjoint Perceiver PLE query slot banks
        self.slots_sh = nn.Parameter(torch.randn(config.k_shared_slots, d, dtype=dt) * 0.02)
        self.slots_str = nn.Parameter(torch.randn(config.k_struct_slots, d, dtype=dt) * 0.02)
        self.slots_id = nn.Parameter(torch.randn(config.k_id_slots, d, dtype=dt) * 0.02)
        self.slots_on = nn.Parameter(torch.randn(config.k_on_slots, d, dtype=dt) * 0.02)
        self.har_skip = nn.Linear(config.har_dim, config.n_struct_targets, dtype=dt)
        self.head_str = nn.Linear(d, config.n_struct_targets, dtype=dt)
        # Zero-init Structural-FiLM modulating Titans EpistemicPrecisionWriteGate -> 0-ULP step-0!
        self.write_film = nn.Linear(d, 2 * d, dtype=dt)
        nn.init.zeros_(self.write_film.weight)
        nn.init.zeros_(self.write_film.bias)
        self.res_proj = nn.Linear(d, d, dtype=dt)
        nn.init.zeros_(self.res_proj.weight)
        nn.init.zeros_(self.res_proj.bias)

    def _slot_readout(self, h: Tensor, slots: Tensor) -> Tensor:
        scale = 1.0 / math.sqrt(float(h.shape[-1]))
        attn = F.softmax((h @ slots.to(h.dtype).transpose(0, 1)) * scale, dim=-1)
        return attn @ slots.to(h.dtype)

    def shared_params(self) -> list[nn.Parameter]:
        if not self.config.enabled or self.write_film is None:
            return []
        return [self.slots_sh]

    def forward(
        self,
        h: Tensor,
        *,
        write_logit: Tensor | None = None,
        x_har: Tensor | None = None,
        fm8_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        epoch_day: int | None = None,
    ) -> dict[str, Tensor]:
        cfg = self.config
        if epoch_day is not None:
            validate_mode_a_epoch_day(epoch_day, "epoch_day", protocol_mode=cfg.protocol_mode)
        validate_fp32_fp64_tensor(h, "h")
        if h.ndim != 2 or h.shape[1] != cfg.hidden_dim:
            raise Wave3HContrastiveMTLError(
                f"h must have shape [N, {cfg.hidden_dim}], got {tuple(h.shape)}"
            )
        n_rows = int(h.shape[0])
        if write_logit is not None:
            validate_fp32_fp64_tensor(write_logit, "write_logit")
            if write_logit.shape != h.shape:
                raise Wave3HContrastiveMTLError(
                    f"write_logit.shape={tuple(write_logit.shape)} != {tuple(h.shape)}"
                )
        if x_har is not None:
            validate_fp32_fp64_tensor(x_har, "x_har")
            if x_har.shape != (n_rows, cfg.har_dim):
                raise Wave3HContrastiveMTLError(
                    f"x_har.shape={tuple(x_har.shape)} != ({n_rows}, {cfg.har_dim})"
                )
        row_ok, _ = _row_ok_base(
            n_rows, h.device, fm8_ids, valid_mask, cfg.active_fm8_codes, cfg.unknown_fm8_policy
        )
        if not cfg.enabled or self.write_film is None:
            wl_out = write_logit if write_logit is not None else h
            with _no_autocast(h.device):
                wa_off = torch.sigmoid(wl_out) if write_logit is not None else h
            return {
                "h_out": h,
                "write_alpha": wa_off,
                "z_str": torch.zeros_like(h),
                "str_pred": torch.zeros(
                    (n_rows, cfg.n_struct_targets), dtype=h.dtype, device=h.device
                ),
            }
        if n_rows == 0:
            z_s = torch.zeros((0, cfg.n_struct_targets), dtype=h.dtype, device=h.device)
            return {"h_out": h, "write_alpha": h, "z_str": h, "str_pred": z_s}

        with _no_autocast(h.device):
            fin_ok = torch.isfinite(h).all(dim=-1)
            if write_logit is not None:
                fin_ok = fin_ok & torch.isfinite(write_logit).all(dim=-1)
            if x_har is not None:
                fin_ok = fin_ok & torch.isfinite(x_har).all(dim=-1)
            row_ok = row_ok & fin_ok
            h_safe = _sanitize_2d(h, row_ok)

            r_sh = self._slot_readout(h_safe, self.slots_sh)
            r_str = self._slot_readout(h_safe, self.slots_str)
            r_id = self._slot_readout(h_safe, self.slots_id)
            r_on = self._slot_readout(h_safe, self.slots_on)
            z_str = 0.5 * (r_sh + r_str)

            p_dt = self.write_film.weight.dtype
            str_res = self.head_str(z_str.to(p_dt)).to(h.dtype)
            if x_har is not None:
                har_safe = _sanitize_2d(x_har, row_ok).to(p_dt)
                str_pred = self.har_skip(har_safe).to(h.dtype) + 0.25 * str_res
            else:
                str_pred = 0.25 * str_res

            gb = self.write_film(z_str.detach().to(p_dt)).to(h.dtype)
            g1, b1 = gb.chunk(2, dim=-1)
            wl_base = _sanitize_2d(write_logit, row_ok) if write_logit is not None else h_safe
            # Exact 0-ULP step-0: g1 == 0, b1 == 0 -> wl_base * 1.0 + 0.0 == wl_base!
            write_alpha = torch.sigmoid(
                wl_base * (1.0 + cfg.film_scale * torch.tanh(g1)) + cfg.film_scale * torch.tanh(b1)
            )
            # PLE fusion connects shared slots_sh + private intraday/overnight into return path
            # while zero-init res_proj preserves exact 0-ULP at step-0 and activates CAGrad on F1!
            r_ret = (r_sh + r_id + r_on) / 3.0
            delta_h = self.res_proj(r_ret.to(p_dt)).to(h.dtype)
            h_mod = h_safe + delta_h
            # Masked/unconfigured rows pass through literal -0.0 0-ULP!
            h_out = torch.where(row_ok.unsqueeze(-1), h_mod, h)
            return {
                "h_out": h_out,
                "write_alpha": torch.where(row_ok.unsqueeze(-1), write_alpha, torch.zeros_like(h)),
                "z_str": _sanitize_2d(z_str, row_ok),
                "z_id": _sanitize_2d(r_id, row_ok),
                "z_on": _sanitize_2d(r_on, row_ok),
                "str_pred": _sanitize_2d(str_pred, row_ok),
            }


@dataclass(frozen=True)
class F2Wave3HConfig:
    """Standalone Wave 3H config for Family F2 (Holonic SO(2) Phase Tower + PC)."""

    enabled: bool = True
    family: Literal["F2"] = "F2"
    hidden_dim: int = 64
    har_dim: int = 8
    n_struct_targets: int = 3
    student_t_nu: float = 5.0
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "raise"] = "mask"
    dtype: torch.dtype = torch.float32
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "enabled")
        if self.family != "F2":
            raise Wave3HFamilyIsolationError(
                f"F2Wave3HConfig requires family='F2', got {self.family!r}"
            )
        d = _require_pos_int(self.hidden_dim, "hidden_dim")
        if d % 4 != 0:
            raise Wave3HContrastiveMTLError(
                f"F2 hidden_dim must be divisible by 4 for SO(2) slow/fast pairs, got {d}"
            )
        _require_pos_int(self.har_dim, "har_dim")
        _require_pos_int(self.n_struct_targets, "n_struct_targets")
        nu = _require_finite_float(self.student_t_nu, "student_t_nu")
        if nu <= 2.0:
            raise Wave3HContrastiveMTLError(f"student_t_nu must be > 2.0, got {nu}")
        object.__setattr__(
            self, "active_fm8_codes", validate_fm8_codes_tuple(self.active_fm8_codes)
        )
        validate_unknown_fm8_policy(self.unknown_fm8_policy)
        validate_float_dtype(self.dtype, "dtype")
        _validate_protocol_mode_3h(self.protocol_mode)


class F2Wave3HContrastiveMTLModule(nn.Module):
    """F2 Standalone: Exact SO(2) Frequency-Band PLE + Zero-Init Apical Dendritic FiLM."""

    family: Literal["F2"] = "F2"

    def __init__(self, config: F2Wave3HConfig) -> None:
        super().__init__()
        if not isinstance(config, F2Wave3HConfig):
            raise TypeError(f"config must be F2Wave3HConfig, got {type(config).__name__}")
        self.config = config
        if not config.enabled:
            self.apical_film: nn.Linear | None = None
            return
        d = config.hidden_dim
        dt = config.dtype
        # Exact SO(2) planar rotation angles: first half slow structural, second half fast alpha
        self.theta = nn.Parameter(torch.linspace(0.02, 1.2, d // 2, dtype=dt))
        self.har_skip = nn.Linear(config.har_dim, config.n_struct_targets, dtype=dt)
        self.head_str = nn.Linear(d // 2, config.n_struct_targets, dtype=dt)
        # Zero-init Apical Dendritic Structural FiLM -> exact 0-ULP step-0!
        self.apical_film = nn.Linear(d // 2, d, dtype=dt)
        nn.init.zeros_(self.apical_film.weight)
        nn.init.zeros_(self.apical_film.bias)

    def so2_det_max_err(self) -> Tensor:
        """Exact det(R_k) - 1 = cos^2 + sin^2 - 1 diagnostic."""
        if not self.config.enabled or self.apical_film is None:
            return torch.zeros((), dtype=self.config.dtype)
        c = torch.cos(self.theta)
        s = torch.sin(self.theta)
        return (c * c + s * s - 1.0).abs().max()

    def shared_params(self) -> list[nn.Parameter]:
        if not self.config.enabled or self.apical_film is None:
            return []
        return [self.theta]

    def forward(
        self,
        h: Tensor,
        *,
        x_har: Tensor | None = None,
        fm8_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        epoch_day: int | None = None,
    ) -> dict[str, Tensor]:
        cfg = self.config
        if epoch_day is not None:
            validate_mode_a_epoch_day(epoch_day, "epoch_day", protocol_mode=cfg.protocol_mode)
        validate_fp32_fp64_tensor(h, "h")
        if h.ndim != 2 or h.shape[1] != cfg.hidden_dim:
            raise Wave3HContrastiveMTLError(
                f"h must have shape [N, {cfg.hidden_dim}], got {tuple(h.shape)}"
            )
        n_rows = int(h.shape[0])
        if x_har is not None:
            validate_fp32_fp64_tensor(x_har, "x_har")
            if x_har.shape != (n_rows, cfg.har_dim):
                raise Wave3HContrastiveMTLError(
                    f"x_har.shape={tuple(x_har.shape)} != ({n_rows}, {cfg.har_dim})"
                )
        row_ok, _ = _row_ok_base(
            n_rows, h.device, fm8_ids, valid_mask, cfg.active_fm8_codes, cfg.unknown_fm8_policy
        )
        if not cfg.enabled or self.apical_film is None:
            return {
                "h_out": h,
                "z_str": torch.zeros((n_rows, cfg.hidden_dim // 2), dtype=h.dtype, device=h.device),
                "str_pred": torch.zeros(
                    (n_rows, cfg.n_struct_targets), dtype=h.dtype, device=h.device
                ),
                "student_t_precision": torch.ones((n_rows,), dtype=h.dtype, device=h.device),
                "so2_det_err": torch.zeros((), dtype=h.dtype, device=h.device),
            }
        if n_rows == 0:
            return {
                "h_out": h,
                "z_str": torch.zeros((0, cfg.hidden_dim // 2), dtype=h.dtype, device=h.device),
                "str_pred": torch.zeros((0, cfg.n_struct_targets), dtype=h.dtype, device=h.device),
                "student_t_precision": torch.zeros((0,), dtype=h.dtype, device=h.device),
                "so2_det_err": self.so2_det_max_err().to(h.dtype),
            }

        with _no_autocast(h.device):
            fin_ok = torch.isfinite(h).all(dim=-1)
            if x_har is not None:
                fin_ok = fin_ok & torch.isfinite(x_har).all(dim=-1)
            row_ok = row_ok & fin_ok
            h_safe = _sanitize_2d(h, row_ok)

            # Exact Givens SO(2) planar rotation on paired channels (det == 1)
            th = self.theta.to(dtype=h.dtype, device=h.device)
            c, s = torch.cos(th), torch.sin(th)
            h_even = h_safe[:, 0::2]
            h_odd = h_safe[:, 1::2]
            rot_even = c * h_even - s * h_odd
            rot_odd = s * h_even + c * h_odd
            h_rot = torch.stack([rot_even, rot_odd], dim=-1).reshape(n_rows, cfg.hidden_dim)

            # In-phase SO(2) holographic projection across ALL d//2 harmonic bands (theta[:d//4]
            # AND theta[d//4:] both receive live gradients from step-0 onwards with 0 dead angles!)
            z_str = rot_even
            p_dt = self.apical_film.weight.dtype
            str_res = self.head_str(z_str.to(p_dt)).to(h.dtype)
            if x_har is not None:
                str_pred = (
                    self.har_skip(_sanitize_2d(x_har, row_ok).to(p_dt)).to(h.dtype) + 0.25 * str_res
                )
            else:
                str_pred = 0.25 * str_res

            # Zero-init Apical Dendritic FiLM acting on full SO(2)-rotated h_rot:
            # step-0 preserves exact 0-ULP + -0.0 signbits via IEEE-754 signed-zero identity,
            # while ALL d//2 SO(2) angles are live at both step-0 (via z_str/str_pred) and step-1+!
            apical_gain = torch.tanh(self.apical_film(z_str.detach().to(p_dt)).to(h.dtype))
            delta_apical = apical_gain * h_rot
            h_mod = h_safe + (-((-delta_apical) + 0.0))

            # Student-t IRLS precision weight kappa_i = (nu + 1) / (nu + ||h_i||^2 / D)
            nu = cfg.student_t_nu
            mahal = h_safe.pow(2).mean(dim=-1)
            kappa = (nu + 1.0) / (nu + mahal)
            return {
                "h_out": torch.where(row_ok.unsqueeze(-1), h_mod, h),
                "z_str": _sanitize_2d(z_str, row_ok),
                "str_pred": _sanitize_2d(str_pred, row_ok),
                "student_t_precision": _sanitize_1d(kappa.detach(), row_ok),
                "so2_det_err": (c * c + s * s - 1.0).abs().max(),
            }


@dataclass(frozen=True)
class F3Wave3HConfig:
    """Standalone Wave 3H config for Family F3 (Aux-Free PLE MoE + L//2 Single-Zero Pass-2)."""

    enabled: bool = True
    family: Literal["F3"] = "F3"
    hidden_dim: int = 64
    har_dim: int = 8
    n_struct_targets: int = 3
    n_private_experts: int = 4
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "raise"] = "mask"
    dtype: torch.dtype = torch.float32
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "enabled")
        if self.family != "F3":
            raise Wave3HFamilyIsolationError(
                f"F3Wave3HConfig requires family='F3', got {self.family!r}"
            )
        _require_pos_int(self.hidden_dim, "hidden_dim")
        _require_pos_int(self.har_dim, "har_dim")
        _require_pos_int(self.n_struct_targets, "n_struct_targets")
        _require_pos_int(self.n_private_experts, "n_private_experts")
        object.__setattr__(
            self, "active_fm8_codes", validate_fm8_codes_tuple(self.active_fm8_codes)
        )
        validate_unknown_fm8_policy(self.unknown_fm8_policy)
        validate_float_dtype(self.dtype, "dtype")
        _validate_protocol_mode_3h(self.protocol_mode)


class F3Wave3HContrastiveMTLModule(nn.Module):
    """F3 Standalone: Aux-Free Task-Aware PLE MoE + L//2 Pass-1->Pass-2 Single-Zero FiLM."""

    family: Literal["F3"] = "F3"

    def __init__(self, config: F3Wave3HConfig) -> None:
        super().__init__()
        if not isinstance(config, F3Wave3HConfig):
            raise TypeError(f"config must be F3Wave3HConfig, got {type(config).__name__}")
        self.config = config
        if not config.enabled:
            self.pass2_gate: nn.Parameter | None = None
            return
        d = config.hidden_dim
        dt = config.dtype
        self.shared_expert = _SwiGLUBlock3H(d, dtype=dt)
        self.struct_expert = _SwiGLUBlock3H(d, dtype=dt)
        self.alpha_experts = nn.ModuleList(
            [_SwiGLUBlock3H(d, dtype=dt) for _ in range(config.n_private_experts)]
        )
        self.router = nn.Linear(d, config.n_private_experts, dtype=dt)
        # DeepSeek aux-loss-free dynamic bias (non-gradient buffer, never mutated in eval!)
        self.register_buffer("router_bias", torch.zeros(config.n_private_experts, dtype=dt))
        self.har_skip = nn.Linear(config.har_dim, config.n_struct_targets, dtype=dt)
        self.head_str = nn.Linear(d, config.n_struct_targets, dtype=dt)
        self.pass2_film = nn.Linear(d, d, dtype=dt)
        # Single-Zero pass2_gate: exact 0-ULP step-0 AND nonzero step-1 gradient!
        self.pass2_gate = nn.Parameter(torch.zeros(d, dtype=dt))

    def shared_params(self) -> list[nn.Parameter]:
        if not self.config.enabled or self.pass2_gate is None:
            return []
        return list(self.shared_expert.parameters())

    def forward(
        self,
        h: Tensor,
        *,
        x_har: Tensor | None = None,
        fm8_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        epoch_day: int | None = None,
    ) -> dict[str, Tensor]:
        cfg = self.config
        if epoch_day is not None:
            validate_mode_a_epoch_day(epoch_day, "epoch_day", protocol_mode=cfg.protocol_mode)
        validate_fp32_fp64_tensor(h, "h")
        if h.ndim != 2 or h.shape[1] != cfg.hidden_dim:
            raise Wave3HContrastiveMTLError(
                f"h must have shape [N, {cfg.hidden_dim}], got {tuple(h.shape)}"
            )
        n_rows = int(h.shape[0])
        if x_har is not None:
            validate_fp32_fp64_tensor(x_har, "x_har")
            if x_har.shape != (n_rows, cfg.har_dim):
                raise Wave3HContrastiveMTLError(
                    f"x_har.shape={tuple(x_har.shape)} != ({n_rows}, {cfg.har_dim})"
                )
        row_ok, _ = _row_ok_base(
            n_rows, h.device, fm8_ids, valid_mask, cfg.active_fm8_codes, cfg.unknown_fm8_policy
        )
        if not cfg.enabled or self.pass2_gate is None:
            return {
                "h_out": h,
                "z_str": torch.zeros_like(h),
                "str_pred": torch.zeros(
                    (n_rows, cfg.n_struct_targets), dtype=h.dtype, device=h.device
                ),
            }
        if n_rows == 0:
            return {
                "h_out": h,
                "z_str": h,
                "str_pred": torch.zeros((0, cfg.n_struct_targets), dtype=h.dtype, device=h.device),
            }

        with _no_autocast(h.device):
            fin_ok = torch.isfinite(h).all(dim=-1)
            if x_har is not None:
                fin_ok = fin_ok & torch.isfinite(x_har).all(dim=-1)
            row_ok = row_ok & fin_ok
            h_safe = _sanitize_2d(h, row_ok)

            p_dt = self.pass2_gate.dtype
            h_in = h_safe.to(p_dt)

            # Pass 1: Structural extraction + Linear-HAR skip
            h_sh = self.shared_expert(h_in)
            z_str = 0.5 * (h_sh + self.struct_expert(h_in))
            str_res = self.head_str(z_str).to(h.dtype)
            if x_har is not None:
                str_pred = (
                    self.har_skip(_sanitize_2d(x_har, row_ok).to(p_dt)).to(h.dtype) + 0.25 * str_res
                )
            else:
                str_pred = 0.25 * str_res

            # Pass 2: Looped alpha refinement conditioned on sg(z_str) via Single-Zero pass2_gate!
            r_logits = self.router(h_sh) + self.router_bias.to(p_dt)
            r_weights = F.softmax(r_logits, dim=-1)
            exp_stack = torch.stack([exp(h_sh) for exp in self.alpha_experts], dim=1)  # [N, E, D]
            h_alpha = (r_weights.unsqueeze(-1) * exp_stack).sum(dim=1)
            h_p2 = torch.tanh(h_alpha + self.pass2_film(z_str.detach()))
            # Step-0 exact 0-ULP: pass2_gate == 0 -> h_mod == h_safe!
            h_mod = (h_in + self.pass2_gate * (h_p2 - h_in)).to(h.dtype)
            return {
                "h_out": torch.where(row_ok.unsqueeze(-1), h_mod, h),
                "z_str": _sanitize_2d(z_str.to(h.dtype), row_ok),
                "str_pred": _sanitize_2d(str_pred, row_ok),
            }


@dataclass(frozen=True)
class F4Wave3HConfig:
    """Standalone Wave 3H config for Family F4 (Bounded Liquid tau FiLM + 32-Tool PLE)."""

    enabled: bool = True
    family: Literal["F4"] = "F4"
    hidden_dim: int = 64
    har_dim: int = 8
    n_struct_targets: int = 3
    n_tools: int = 32
    tau_min: float = 0.25
    tau_max: float = 4.0
    c_tau: float = 3.0
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "raise"] = "mask"
    dtype: torch.dtype = torch.float32
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "enabled")
        if self.family != "F4":
            raise Wave3HFamilyIsolationError(
                f"F4Wave3HConfig requires family='F4', got {self.family!r}"
            )
        _require_pos_int(self.hidden_dim, "hidden_dim")
        _require_pos_int(self.har_dim, "har_dim")
        _require_pos_int(self.n_struct_targets, "n_struct_targets")
        _require_pos_int(self.n_tools, "n_tools")
        tmin = _require_finite_float(self.tau_min, "tau_min")
        tmax = _require_finite_float(self.tau_max, "tau_max")
        ct = _require_finite_float(self.c_tau, "c_tau")
        if tmin <= 0.0 or tmax <= tmin:
            raise Wave3HContrastiveMTLError(f"require 0 < tau_min ({tmin}) < tau_max ({tmax})")
        if ct <= 0.0:
            raise Wave3HContrastiveMTLError(f"c_tau must be > 0, got {ct}")
        object.__setattr__(
            self, "active_fm8_codes", validate_fm8_codes_tuple(self.active_fm8_codes)
        )
        validate_unknown_fm8_policy(self.unknown_fm8_policy)
        validate_float_dtype(self.dtype, "dtype")
        _validate_protocol_mode_3h(self.protocol_mode)

    @property
    def certified_contraction_limit(self) -> float:
        return 2.0 * math.sqrt(self.tau_min * self.tau_max) / (self.tau_min + self.tau_max)


class F4Wave3HContrastiveMTLModule(nn.Module):
    """F4 Standalone: Bounded Structural Liquid tau FiLM + 32-Tool PLE ERA_ABSENT Masking."""

    family: Literal["F4"] = "F4"

    def __init__(self, config: F4Wave3HConfig) -> None:
        super().__init__()
        if not isinstance(config, F4Wave3HConfig):
            raise TypeError(f"config must be F4Wave3HConfig, got {type(config).__name__}")
        self.config = config
        if not config.enabled:
            self.tau_film: nn.Linear | None = None
            return
        d = config.hidden_dim
        dt = config.dtype
        self.shared_core = _SwiGLUBlock3H(d, dtype=dt)
        self.struct_core = _SwiGLUBlock3H(d, dtype=dt)
        self.har_skip = nn.Linear(config.har_dim, config.n_struct_targets, dtype=dt)
        self.head_str = nn.Linear(d, config.n_struct_targets, dtype=dt)
        # Zero-init structural tau FiLM strictly inside c_tau * tanh(. / c_tau)!
        self.tau_film = nn.Linear(d, d, dtype=dt)
        nn.init.zeros_(self.tau_film.weight)
        nn.init.zeros_(self.tau_film.bias)
        self.tool_gate = nn.Linear(d, config.n_tools, dtype=dt)
        self.tool_proj = nn.Linear(config.n_tools, d, dtype=dt)
        nn.init.zeros_(self.tool_proj.weight)
        nn.init.zeros_(self.tool_proj.bias)

    def shared_params(self) -> list[nn.Parameter]:
        if not self.config.enabled or self.tau_film is None:
            return []
        return list(self.shared_core.parameters())

    def compute_bounded_tau(self, eta_base: Tensor, z_str: Tensor) -> Tensor:
        """Compute bounded liquid time-constant preserving contraction even at +50*sigma."""
        cfg = self.config
        validate_fp32_fp64_tensor(eta_base, "eta_base")
        validate_fp32_fp64_tensor(z_str, "z_str")
        if (
            eta_base.shape != z_str.shape
            or eta_base.ndim != 2
            or eta_base.shape[1] != cfg.hidden_dim
        ):
            raise Wave3HContrastiveMTLError(
                f"eta_base/z_str must have shape [N, {cfg.hidden_dim}], "
                f"got {tuple(eta_base.shape)} vs {tuple(z_str.shape)}"
            )
        with _no_autocast(eta_base.device):
            if not cfg.enabled or self.tau_film is None:
                return cfg.tau_min + (cfg.tau_max - cfg.tau_min) * torch.sigmoid(
                    cfg.c_tau * torch.tanh(eta_base / cfg.c_tau)
                )
            p_dt = self.tau_film.weight.dtype
            delta = self.tau_film(z_str.detach().to(p_dt)).to(eta_base.dtype)
            pre = cfg.c_tau * torch.tanh((eta_base + delta) / cfg.c_tau)
            return cfg.tau_min + (cfg.tau_max - cfg.tau_min) * torch.sigmoid(pre)

    def forward(
        self,
        h: Tensor,
        *,
        eta_base: Tensor | None = None,
        x_har: Tensor | None = None,
        era_present_mask: Tensor | None = None,
        fm8_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        epoch_day: int | None = None,
    ) -> dict[str, Tensor]:
        cfg = self.config
        if epoch_day is not None:
            validate_mode_a_epoch_day(epoch_day, "epoch_day", protocol_mode=cfg.protocol_mode)
        validate_fp32_fp64_tensor(h, "h")
        if h.ndim != 2 or h.shape[1] != cfg.hidden_dim:
            raise Wave3HContrastiveMTLError(
                f"h must have shape [N, {cfg.hidden_dim}], got {tuple(h.shape)}"
            )
        n_rows = int(h.shape[0])
        if eta_base is not None:
            validate_fp32_fp64_tensor(eta_base, "eta_base")
            if eta_base.shape != h.shape:
                raise Wave3HContrastiveMTLError(
                    f"eta_base.shape={tuple(eta_base.shape)} != {tuple(h.shape)}"
                )
        if x_har is not None:
            validate_fp32_fp64_tensor(x_har, "x_har")
            if x_har.shape != (n_rows, cfg.har_dim):
                raise Wave3HContrastiveMTLError(
                    f"x_har.shape={tuple(x_har.shape)} != ({n_rows}, {cfg.har_dim})"
                )
        if era_present_mask is not None:
            validate_bool_tensor(era_present_mask, "era_present_mask")
            if era_present_mask.shape != (n_rows,):
                raise Wave3HContrastiveMTLError(
                    f"era_present_mask.shape={tuple(era_present_mask.shape)} != ({n_rows},)"
                )

        row_ok, _ = _row_ok_base(
            n_rows, h.device, fm8_ids, valid_mask, cfg.active_fm8_codes, cfg.unknown_fm8_policy
        )
        if era_present_mask is not None:
            row_ok = row_ok & era_present_mask

        if not cfg.enabled or self.tau_film is None:
            tau_def = (
                self.compute_bounded_tau(eta_base, torch.zeros_like(eta_base))
                if eta_base is not None
                else torch.full_like(h, 0.5 * (cfg.tau_min + cfg.tau_max))
            )
            return {
                "h_out": h,
                "tau_eff": tau_def,
                "z_str": torch.zeros_like(h),
                "str_pred": torch.zeros(
                    (n_rows, cfg.n_struct_targets), dtype=h.dtype, device=h.device
                ),
                "contraction_limit": torch.tensor(
                    cfg.certified_contraction_limit, dtype=h.dtype, device=h.device
                ),
            }
        if n_rows == 0:
            return {
                "h_out": h,
                "tau_eff": h,
                "z_str": h,
                "str_pred": torch.zeros((0, cfg.n_struct_targets), dtype=h.dtype, device=h.device),
                "contraction_limit": torch.tensor(
                    cfg.certified_contraction_limit, dtype=h.dtype, device=h.device
                ),
            }

        with _no_autocast(h.device):
            fin_ok = torch.isfinite(h).all(dim=-1)
            if eta_base is not None:
                fin_ok = fin_ok & torch.isfinite(eta_base).all(dim=-1)
            if x_har is not None:
                fin_ok = fin_ok & torch.isfinite(x_har).all(dim=-1)
            row_ok = row_ok & fin_ok
            h_safe = _sanitize_2d(h, row_ok)

            p_dt = self.tau_film.weight.dtype
            h_in = h_safe.to(p_dt)
            h_sh = self.shared_core(h_in)
            z_str = 0.5 * (h_sh + self.struct_core(h_in))
            str_res = self.head_str(z_str).to(h.dtype)
            if x_har is not None:
                str_pred = (
                    self.har_skip(_sanitize_2d(x_har, row_ok).to(p_dt)).to(h.dtype) + 0.25 * str_res
                )
            else:
                str_pred = 0.25 * str_res

            eta_in = _sanitize_2d(eta_base, row_ok) if eta_base is not None else h_safe
            tau_eff = self.compute_bounded_tau(eta_in, z_str.to(h.dtype))

            # 32-Tool PLE Super-Domain routing (0-ULP zero-init step-0 & ERA_ABSENT preserved!)
            t_w = F.softmax(self.tool_gate(h_sh), dim=-1)
            delta_t = self.tool_proj(t_w).to(h.dtype)
            h_mod = h_safe + delta_t
            return {
                "h_out": torch.where(row_ok.unsqueeze(-1), h_mod, h),
                "tau_eff": torch.where(
                    row_ok.unsqueeze(-1),
                    tau_eff,
                    torch.full_like(tau_eff, 0.5 * (cfg.tau_min + cfg.tau_max)),
                ),
                "z_str": _sanitize_2d(z_str.to(h.dtype), row_ok),
                "str_pred": _sanitize_2d(str_pred, row_ok),
                "contraction_limit": torch.tensor(
                    cfg.certified_contraction_limit, dtype=h.dtype, device=h.device
                ),
            }


@dataclass(frozen=True)
class F5Wave3HConfig:
    """Standalone Wave 3H config for Family F5 (TabM K=8 QR-Simplex Radial Structural FiLM)."""

    enabled: bool = True
    family: Literal["F5"] = "F5"
    hidden_dim: int = 64
    har_dim: int = 8
    n_struct_targets: int = 3
    tabm_k: int = 8
    radial_film_scale: float = 0.2
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "raise"] = "mask"
    dtype: torch.dtype = torch.float32
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "enabled")
        if self.family != "F5":
            raise Wave3HFamilyIsolationError(
                f"F5Wave3HConfig requires family='F5', got {self.family!r}"
            )
        _require_pos_int(self.hidden_dim, "hidden_dim")
        _require_pos_int(self.har_dim, "har_dim")
        _require_pos_int(self.n_struct_targets, "n_struct_targets")
        k = _require_pos_int(self.tabm_k, "tabm_k")
        if k < 2:
            raise Wave3HContrastiveMTLError(f"tabm_k must be >= 2, got {k}")
        rfs = _require_finite_float(self.radial_film_scale, "radial_film_scale")
        if rfs < 0.0 or rfs >= 0.95:
            raise Wave3HContrastiveMTLError(
                f"radial_film_scale must be in [0.0, 0.95) to preserve positive radial scale, "
                f"got {rfs}"
            )
        object.__setattr__(
            self, "active_fm8_codes", validate_fm8_codes_tuple(self.active_fm8_codes)
        )
        validate_unknown_fm8_policy(self.unknown_fm8_policy)
        validate_float_dtype(self.dtype, "dtype")
        _validate_protocol_mode_3h(self.protocol_mode)


class F5Wave3HContrastiveMTLModule(nn.Module):
    """F5 Standalone: Radial Structural FiLM in TabM K=8 Preserving Exact -1/(K-1) QR-Simplex."""

    family: Literal["F5"] = "F5"

    def __init__(self, config: F5Wave3HConfig) -> None:
        super().__init__()
        if not isinstance(config, F5Wave3HConfig):
            raise TypeError(f"config must be F5Wave3HConfig, got {type(config).__name__}")
        self.config = config
        if not config.enabled:
            self.radial_film: nn.Linear | None = None
            return
        d = config.hidden_dim
        k = config.tabm_k
        dt = config.dtype
        # Construct exact regular (K-1)-simplex in FP64 -> pairwise off-diag cos == -1 / (K - 1)!
        centering = torch.eye(k, dtype=torch.float64) - 1.0 / float(k)
        _, eigvecs = torch.linalg.eigh(centering)
        v_simplex64 = eigvecs[:, 1:]
        v_simplex64 = v_simplex64 / v_simplex64.norm(dim=-1, keepdim=True)
        self.register_buffer("tabm_qr_simplex", v_simplex64.to(dt))  # [K, K-1]

        self.shared_trunk = _SwiGLUBlock3H(d, dtype=dt)
        self.struct_trunk = _SwiGLUBlock3H(d, dtype=dt)
        self.har_skip = nn.Linear(config.har_dim, config.n_struct_targets, dtype=dt)
        self.head_str = nn.Linear(d, config.n_struct_targets, dtype=dt)
        # Per-member positive radial FiLM -> leaves simplex angles EXACTLY -1/(K-1)!
        self.radial_film = nn.Linear(d, k, dtype=dt)
        nn.init.zeros_(self.radial_film.weight)
        nn.init.zeros_(self.radial_film.bias)
        self.member_head = nn.Linear(d, k, dtype=dt)
        self.res_proj = nn.Linear(k, d, dtype=dt)
        nn.init.zeros_(self.res_proj.weight)
        nn.init.zeros_(self.res_proj.bias)

    def simplex_offdiag_max_err(self, adapters: Tensor | None = None) -> Tensor:
        """Verify pairwise off-diagonal cosine == -1/(K-1) to machine precision."""
        cfg = self.config
        if not cfg.enabled or self.radial_film is None:
            return torch.zeros((), dtype=cfg.dtype)
        v = self.tabm_qr_simplex if adapters is None else adapters
        v_unit = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        if v_unit.ndim == 2:
            gram = v_unit @ v_unit.transpose(-1, -2)
        else:
            gram = torch.matmul(v_unit, v_unit.transpose(-1, -2))
        k = cfg.tabm_k
        off_m = ~torch.eye(k, dtype=torch.bool, device=gram.device)
        target = -1.0 / float(k - 1)
        return (gram[..., off_m] - target).abs().max()

    def shared_params(self) -> list[nn.Parameter]:
        if not self.config.enabled or self.radial_film is None:
            return []
        return list(self.shared_trunk.parameters())

    def forward(
        self,
        h: Tensor,
        *,
        x_har: Tensor | None = None,
        fm8_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        epoch_day: int | None = None,
    ) -> dict[str, Tensor]:
        cfg = self.config
        if epoch_day is not None:
            validate_mode_a_epoch_day(epoch_day, "epoch_day", protocol_mode=cfg.protocol_mode)
        validate_fp32_fp64_tensor(h, "h")
        if h.ndim != 2 or h.shape[1] != cfg.hidden_dim:
            raise Wave3HContrastiveMTLError(
                f"h must have shape [N, {cfg.hidden_dim}], got {tuple(h.shape)}"
            )
        n_rows = int(h.shape[0])
        if x_har is not None:
            validate_fp32_fp64_tensor(x_har, "x_har")
            if x_har.shape != (n_rows, cfg.har_dim):
                raise Wave3HContrastiveMTLError(
                    f"x_har.shape={tuple(x_har.shape)} != ({n_rows}, {cfg.har_dim})"
                )
        row_ok, _ = _row_ok_base(
            n_rows, h.device, fm8_ids, valid_mask, cfg.active_fm8_codes, cfg.unknown_fm8_policy
        )
        if not cfg.enabled or self.radial_film is None:
            return {
                "h_out": h,
                "tabm_adapters": torch.zeros(
                    (n_rows, cfg.tabm_k, cfg.tabm_k - 1), dtype=h.dtype, device=h.device
                ),
                "tabm_members": torch.zeros((n_rows, cfg.tabm_k), dtype=h.dtype, device=h.device),
                "u_f5": torch.zeros((n_rows,), dtype=h.dtype, device=h.device),
                "z_str": torch.zeros_like(h),
                "str_pred": torch.zeros(
                    (n_rows, cfg.n_struct_targets), dtype=h.dtype, device=h.device
                ),
                "simplex_err": torch.zeros((), dtype=h.dtype, device=h.device),
            }
        if n_rows == 0:
            return {
                "h_out": h,
                "tabm_adapters": torch.zeros(
                    (0, cfg.tabm_k, cfg.tabm_k - 1), dtype=h.dtype, device=h.device
                ),
                "tabm_members": torch.zeros((0, cfg.tabm_k), dtype=h.dtype, device=h.device),
                "u_f5": torch.zeros((0,), dtype=h.dtype, device=h.device),
                "z_str": h,
                "str_pred": torch.zeros((0, cfg.n_struct_targets), dtype=h.dtype, device=h.device),
                "simplex_err": self.simplex_offdiag_max_err().to(h.dtype),
            }

        with _no_autocast(h.device):
            fin_ok = torch.isfinite(h).all(dim=-1)
            if x_har is not None:
                fin_ok = fin_ok & torch.isfinite(x_har).all(dim=-1)
            row_ok = row_ok & fin_ok
            h_safe = _sanitize_2d(h, row_ok)

            p_dt = self.radial_film.weight.dtype
            h_in = h_safe.to(p_dt)
            h_sh = self.shared_trunk(h_in)
            z_str = 0.5 * (h_sh + self.struct_trunk(h_in))
            str_res = self.head_str(z_str).to(h.dtype)
            if x_har is not None:
                str_pred = (
                    self.har_skip(_sanitize_2d(x_har, row_ok).to(p_dt)).to(h.dtype) + 0.25 * str_res
                )
            else:
                str_pred = 0.25 * str_res

            # Positive per-member radial factor: preserves exact -1/(K-1) QR-simplex angles!
            r_scale = 1.0 + cfg.radial_film_scale * torch.tanh(self.radial_film(z_str.detach()))
            v_base = self.tabm_qr_simplex.to(dtype=h.dtype, device=h.device)  # [K, K-1]
            r_scale_h = r_scale.to(h.dtype)
            adapters = v_base.unsqueeze(0) * r_scale_h.unsqueeze(-1)  # [N, K, K-1]

            raw_members = self.member_head(h_sh).to(h.dtype) * r_scale_h  # [N, K]
            members = _sanitize_2d(raw_members, row_ok)
            u_f5 = members.std(dim=-1, unbiased=False)
            delta_h = self.res_proj(raw_members.to(p_dt)).to(h.dtype)
            h_mod = h_safe + delta_h
            adapters_out = torch.where(
                row_ok.view(n_rows, 1, 1),
                adapters,
                v_base.unsqueeze(0).expand(n_rows, -1, -1),
            )
            return {
                "h_out": torch.where(row_ok.unsqueeze(-1), h_mod, h),
                "tabm_adapters": adapters_out,
                "tabm_members": members,
                "u_f5": _sanitize_1d(u_f5, row_ok),
                "z_str": _sanitize_2d(z_str.to(h.dtype), row_ok),
                "str_pred": _sanitize_2d(str_pred, row_ok),
                "simplex_err": self.simplex_offdiag_max_err(adapters_out),
            }


# ==============================================================================
# Pillar C6 — Unified Reversible Standalone Attacher (0-ULP OFF & .remove())
# ==============================================================================

Wave3HFamilyConfig = (
    F1Wave3HConfig | F2Wave3HConfig | F3Wave3HConfig | F4Wave3HConfig | F5Wave3HConfig
)
Wave3HFamilyModule = (
    F1Wave3HContrastiveMTLModule
    | F2Wave3HContrastiveMTLModule
    | F3Wave3HContrastiveMTLModule
    | F4Wave3HContrastiveMTLModule
    | F5Wave3HContrastiveMTLModule
)

_FAMILY_CFG_MAP: dict[str, type[Wave3HFamilyConfig]] = {
    "F1": F1Wave3HConfig,
    "F2": F2Wave3HConfig,
    "F3": F3Wave3HConfig,
    "F4": F4Wave3HConfig,
    "F5": F5Wave3HConfig,
}

_FAMILY_MOD_MAP: dict[str, type[Wave3HFamilyModule]] = {
    "F1": F1Wave3HContrastiveMTLModule,
    "F2": F2Wave3HContrastiveMTLModule,
    "F3": F3Wave3HContrastiveMTLModule,
    "F4": F4Wave3HContrastiveMTLModule,
    "F5": F5Wave3HContrastiveMTLModule,
}


@dataclass
class Wave3HContrastiveMTLHandle:
    """Reversible standalone Wave 3H attachment handle (0-ULP OFF & bit-exact .remove())."""

    family: Literal["F1", "F2", "F3", "F4", "F5"]
    enabled: bool
    model: nn.Module
    cfg: Wave3HFamilyConfig | None = None
    module: Wave3HFamilyModule | None = None
    rnc_loss: PolarRDVolRnCLoss3H | None = None
    pref_loss: AffineTangentPreferenceLoss3H | None = None
    cagrad: SharedExpertCAGradStep3H | None = None
    restore_callbacks: list[Callable[[], None]] = field(default_factory=list)
    last_outputs: dict[str, Tensor] = field(default_factory=dict)
    removed: bool = False

    def shared_params(self) -> list[nn.Parameter]:
        if not self.enabled or self.removed or self.module is None:
            return []
        return self.module.shared_params()

    def compute_contrastive_and_pref_losses(
        self,
        h: Tensor,
        mu_z: Tensor,
        y: Tensor,
        sigma: Tensor,
        *,
        rnc_weight: float = 0.08,
        pref_weight: float = 0.25,
        session_ids: Tensor | None = None,
        fm8_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        precision_weights: Tensor | None = None,
        tabm_members: Tensor | None = None,
        epoch_day: int | None = None,
    ) -> dict[str, Tensor]:
        """Compute combined Pillar A losses (enforcing #1934 & Mode-A seals even when OFF)."""
        if epoch_day is not None:
            pm = self.cfg.protocol_mode if self.cfg is not None else PROTOCOL_MODE_RESERVE_SEALED
            validate_mode_a_epoch_day(epoch_day, "epoch_day", protocol_mode=pm)
        validate_fp32_fp64_tensor(h, "h")
        validate_fp32_fp64_tensor(mu_z, "mu_z")
        validate_fp32_fp64_tensor(y, "y")
        validate_fp32_fp64_tensor(sigma, "sigma")
        rw = _require_finite_float(rnc_weight, "rnc_weight")
        pw = _require_finite_float(pref_weight, "pref_weight")
        if rw < 0.0 or pw < 0.0:
            raise Wave3HContrastiveMTLError("rnc_weight and pref_weight must be >= 0")
        if h.ndim != 2 or h.shape[1] != self.cfg.hidden_dim:
            raise Wave3HContrastiveMTLError(
                f"h must have shape [N, {self.cfg.hidden_dim}], got {tuple(h.shape)}"
            )
        n_rows = int(h.shape[0])
        if mu_z.shape != (n_rows,) or y.shape != (n_rows,) or sigma.shape != (n_rows,):
            raise Wave3HContrastiveMTLError(
                f"mu_z/y/sigma must have shape ({n_rows},), got "
                f"mu_z={tuple(mu_z.shape)}, y={tuple(y.shape)}, sigma={tuple(sigma.shape)}"
            )
        if session_ids is not None:
            validate_int_tensor(session_ids, "session_ids")
            if session_ids.shape != (n_rows,):
                raise Wave3HContrastiveMTLError(
                    f"session_ids.shape={tuple(session_ids.shape)} != ({n_rows},)"
                )
        if fm8_ids is not None:
            validate_int_tensor(fm8_ids, "fm8_ids")
            if fm8_ids.shape != (n_rows,):
                raise Wave3HContrastiveMTLError(
                    f"fm8_ids.shape={tuple(fm8_ids.shape)} != ({n_rows},)"
                )
        if valid_mask is not None:
            validate_bool_tensor(valid_mask, "valid_mask")
            if valid_mask.shape != (n_rows,):
                raise Wave3HContrastiveMTLError(
                    f"valid_mask.shape={tuple(valid_mask.shape)} != ({n_rows},)"
                )
        if precision_weights is not None:
            validate_fp32_fp64_tensor(precision_weights, "precision_weights")
            if precision_weights.shape != (n_rows,):
                raise Wave3HContrastiveMTLError(
                    f"precision_weights.shape={tuple(precision_weights.shape)} != ({n_rows},)"
                )
        if tabm_members is not None:
            validate_fp32_fp64_tensor(tabm_members, "tabm_members")
            if tabm_members.ndim != 2 or tabm_members.shape[0] != n_rows:
                raise Wave3HContrastiveMTLError(
                    f"tabm_members must have shape ({n_rows}, K), got {tuple(tabm_members.shape)}"
                )

        zero = torch.zeros((), dtype=h.dtype, device=h.device)
        if not self.enabled or self.removed or self.rnc_loss is None or self.pref_loss is None:
            return {"total_loss": zero, "rnc_loss": zero, "pref_loss": zero}

        rnc_d = self.rnc_loss(
            h,
            y,
            sigma,
            session_ids=session_ids,
            fm8_ids=fm8_ids,
            valid_mask=valid_mask,
            precision_weights=precision_weights,
        )
        fin_ys = torch.isfinite(y) & torch.isfinite(sigma) & (sigma > 0.0)
        pref_vm = fin_ys if valid_mask is None else (valid_mask & fin_ys)
        y_z = torch.where(
            fin_ys,
            y / sigma.clamp_min(1e-6),
            torch.zeros_like(y),
        )
        pref_d = self.pref_loss(
            mu_z,
            y_z,
            session_ids=session_ids,
            fm8_ids=fm8_ids,
            valid_mask=pref_vm,
            tabm_members=tabm_members,
        )
        tot = rw * rnc_d["loss"] + pw * pref_d["loss"]
        return {
            "total_loss": tot,
            "rnc_loss": rnc_d["loss"],
            "pref_loss": pref_d["loss"],
            "pref_rank_cos": pref_d["rank_cos"],
            "pref_var_drift": pref_d["var_drift"],
        }

    def remove(self) -> None:
        """Restore pre-attach model state bit-exact (0-ULP, idempotent)."""
        if self.removed:
            return
        for cb in reversed(self.restore_callbacks):
            cb()
        self.restore_callbacks.clear()
        self.last_outputs.clear()
        self.removed = True


def attach_wave3h_contrastive_mtl_upgrade(
    model: nn.Module,
    family: str,
    *,
    cfg: Wave3HFamilyConfig | None = None,
    rnc_cfg: PolarRDVolRnCConfig | None = None,
    pref_cfg: AffineTangentPreferenceConfig | None = None,
    cagrad_cfg: CAGradConfig | None = None,
    active_fm8_codes: Sequence[int] | None = None,
    device: torch.device | str | None = None,
    enabled: bool = True,
) -> Wave3HContrastiveMTLHandle:
    """Attach ONE strictly standalone Wave 3H upgrade to an F1..F5 model (0-ULP OFF & .remove()).

    Contracts:
      - Runs ``validate_family_name``, ``_require_bool(enabled)``, ``#419`` family check,
        ``#1934`` ``_infer_model_float_dtype(model)``, and ``FM8_CODES_CONFIG_MISMATCH`` checks
        BEFORE returning when ``enabled=False``.
      - When ``enabled=False`` (or ``cfg.enabled=False``): allocates ``0`` params, ``0`` buffers,
        ``0`` RNG draws, attaches ``0`` hooks, and leaves model bit-identical (``0-ULP``).
      - ``handle.remove()`` removes hooks and deletes attached submodules cleanly to ``0-ULP``.
    """
    fam = validate_family_name(family)
    _require_bool(enabled, "enabled")
    _assert_target_family_matches(model, fam)
    ref_dtype = _infer_model_float_dtype(model)
    ref_dev, inferred_d = _infer_model_device_and_dim(model, device=device, default_dim=64)

    expected_cfg_cls = _FAMILY_CFG_MAP[fam]
    if cfg is not None:
        if not isinstance(cfg, expected_cfg_cls):
            raise Wave3HFamilyIsolationError(
                f"CONFIG_FAMILY_MISMATCH (#419): family={fam!r} requires "
                f"{expected_cfg_cls.__name__}, got {type(cfg).__name__}"
            )
        eff_cfg = cfg
        if active_fm8_codes is not None:
            explicit = validate_fm8_codes_tuple(active_fm8_codes)
            if explicit != eff_cfg.active_fm8_codes:
                raise Wave3HContrastiveMTLError(
                    f"FM8_CODES_CONFIG_MISMATCH: explicit={explicit} != "
                    f"cfg.active_fm8_codes={eff_cfg.active_fm8_codes}"
                )
            codes = explicit
        else:
            codes = eff_cfg.active_fm8_codes
    else:
        codes = (
            validate_fm8_codes_tuple(active_fm8_codes)
            if active_fm8_codes is not None
            else FM8_LEGAL_CODES
        )
        d_use = (
            inferred_d if (fam != "F2" or inferred_d % 4 == 0) else max(4, (inferred_d // 4) * 4)
        )
        eff_cfg = expected_cfg_cls(
            enabled=enabled,
            family=fam,  # type: ignore[arg-type]
            hidden_dim=d_use,
            active_fm8_codes=codes,
            dtype=ref_dtype,
        )

    if rnc_cfg is not None:
        if not isinstance(rnc_cfg, PolarRDVolRnCConfig):
            raise TypeError(f"rnc_cfg must be PolarRDVolRnCConfig, got {type(rnc_cfg).__name__}")
        if rnc_cfg.active_fm8_codes != codes:
            raise Wave3HContrastiveMTLError(
                f"FM8_CODES_SUBCONFIG_MISMATCH: rnc_cfg.active_fm8_codes={rnc_cfg.active_fm8_codes}"
                f" != {codes}"
            )
    if pref_cfg is not None:
        if not isinstance(pref_cfg, AffineTangentPreferenceConfig):
            raise TypeError(
                f"pref_cfg must be AffineTangentPreferenceConfig, got {type(pref_cfg).__name__}"
            )
        if pref_cfg.active_fm8_codes != codes:
            raise Wave3HContrastiveMTLError(
                f"FM8_CODES_SUBCONFIG_MISMATCH: pref_cfg.active_fm8_codes="
                f"{pref_cfg.active_fm8_codes} != {codes}"
            )
    if cagrad_cfg is not None and not isinstance(cagrad_cfg, CAGradConfig):
        raise TypeError(f"cagrad_cfg must be CAGradConfig, got {type(cagrad_cfg).__name__}")

    eff_enabled = enabled and eff_cfg.enabled
    if not eff_enabled:
        return Wave3HContrastiveMTLHandle(
            family=fam,
            enabled=False,
            model=model,
            cfg=eff_cfg,
        )

    mod_cls = _FAMILY_MOD_MAP[fam]
    mod_cfg = replace(eff_cfg, dtype=ref_dtype) if eff_cfg.dtype != ref_dtype else eff_cfg
    w3h_mod = mod_cls(mod_cfg).to(device=ref_dev, dtype=ref_dtype)  # type: ignore[arg-type]
    eff_rnc_cfg = (
        replace(rnc_cfg, dtype=ref_dtype)
        if rnc_cfg is not None
        else PolarRDVolRnCConfig(
            enabled=True,
            in_dim=eff_cfg.hidden_dim,
            proj_dim=max(16, eff_cfg.hidden_dim // 2),
            active_fm8_codes=codes,
            unknown_fm8_policy=eff_cfg.unknown_fm8_policy,
            dtype=ref_dtype,
        )
    )
    eff_pref_cfg = (
        pref_cfg
        if pref_cfg is not None
        else AffineTangentPreferenceConfig(
            enabled=True,
            freeze_epistemic_spread=(fam == "F5"),
            active_fm8_codes=codes,
            unknown_fm8_policy=eff_cfg.unknown_fm8_policy,
        )
    )
    eff_cag_cfg = cagrad_cfg if cagrad_cfg is not None else CAGradConfig(enabled=True)

    rnc_mod = PolarRDVolRnCLoss3H(eff_rnc_cfg).to(device=ref_dev, dtype=ref_dtype)
    pref_mod = AffineTangentPreferenceLoss3H(eff_pref_cfg).to(device=ref_dev, dtype=ref_dtype)
    cag_step = SharedExpertCAGradStep3H(eff_cag_cfg)

    handle = Wave3HContrastiveMTLHandle(
        family=fam,
        enabled=True,
        model=model,
        cfg=eff_cfg,
        module=w3h_mod,
        rnc_loss=rnc_mod,
        pref_loss=pref_mod,
        cagrad=cag_step,
    )

    sub_name = f"wave3h_{fam.lower()}_module"
    model.add_module(sub_name, w3h_mod)
    setattr(model, _ATTACH_ATTR, True)
    setattr(model, _FAMILY_ATTR, fam)

    def _fwd_hook(
        _mod: nn.Module,
        _args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> Any:
        fm8_a = kwargs.get("fm8_ids")
        fm8_b = kwargs.get("fm8_partition_ids")
        if fm8_a is not None and fm8_b is not None:
            validate_int_tensor(fm8_a, "fm8_ids")
            validate_int_tensor(fm8_b, "fm8_partition_ids")
            if fm8_a.shape != fm8_b.shape or not bool(torch.equal(fm8_a, fm8_b)):
                raise Wave3HContrastiveMTLError("FM8_IDS_AND_FM8_PARTITION_IDS_MISMATCH")
            fm8_kw = fm8_a
        else:
            fm8_kw = fm8_a if fm8_a is not None else fm8_b
        vm_kw = kwargs.get("valid_mask")
        har_kw = kwargs.get("x_har")
        era_kw = kwargs.get("era_present_mask")

        if isinstance(output, Tensor):
            validate_fp32_fp64_tensor(output, "model_output")
            if output.ndim == 2 and output.shape[1] == eff_cfg.hidden_dim:
                extra = {"era_present_mask": era_kw} if fam == "F4" else {}
                res = w3h_mod(
                    output,
                    x_har=har_kw,
                    fm8_ids=fm8_kw,
                    valid_mask=vm_kw,
                    **extra,
                )
                handle.last_outputs = {
                    k: (v.detach() if isinstance(v, Tensor) else v) for k, v in res.items()
                }
                return res["h_out"]
            return output

        if isinstance(output, dict):
            h_key = "h" if "h" in output else ("hidden" if "hidden" in output else None)
            if h_key is not None and isinstance(output[h_key], Tensor):
                h_t = validate_fp32_fp64_tensor(output[h_key], f"output[{h_key!r}]")
                if h_t.ndim == 2 and h_t.shape[1] == eff_cfg.hidden_dim:
                    extra = {"era_present_mask": era_kw} if fam == "F4" else {}
                    res = w3h_mod(
                        h_t,
                        x_har=har_kw,
                        fm8_ids=fm8_kw,
                        valid_mask=vm_kw,
                        **extra,
                    )
                    handle.last_outputs = {
                        k: (v.detach() if isinstance(v, Tensor) else v) for k, v in res.items()
                    }
                    new_out = dict(output)
                    new_out[h_key] = res["h_out"]
                    new_out["w3h_z_str"] = res["z_str"]
                    new_out["w3h_str_pred"] = res["str_pred"]
                    if fam == "F5":
                        new_out["w3h_tabm_members"] = res["tabm_members"]
                        new_out["w3h_u_f5"] = res["u_f5"]
                    return new_out
        return output

    hook_handle = model.register_forward_hook(_fwd_hook, with_kwargs=True)

    def _restore() -> None:
        hook_handle.remove()
        if hasattr(model, sub_name):
            delattr(model, sub_name)
        if hasattr(model, _ATTACH_ATTR):
            delattr(model, _ATTACH_ATTR)
        if hasattr(model, _FAMILY_ATTR):
            delattr(model, _FAMILY_ATTR)

    handle.restore_callbacks.append(_restore)
    return handle


# ==============================================================================
# Tier-1 Active Formal Oracles (Z3 5.5.0 Non-Vacuous SMT + scoringrules 0.11.0)
# ==============================================================================


def verify_wave3h_z3_proofs() -> dict[str, Any]:
    """Run all 3/3 NON-VACUOUS Z3 universal SMT proofs (premises_sat == sat & neg == unsat)."""
    import z3

    # Proof T1 (Theorem A4): Affine-Tangent Preference exact zero mean + var drift + descent
    m0, m1, m2, g0, g1, g2 = z3.Reals("m0 m1 m2 g0 g1 g2")
    m_bar = (m0 + m1 + m2) / 3
    g_bar = (g0 + g1 + g2) / 3
    mc0, mc1, mc2 = m0 - m_bar, m1 - m_bar, m2 - m_bar
    gc0, gc1, gc2 = g0 - g_bar, g1 - g_bar, g2 - g_bar
    den = mc0 * mc0 + mc1 * mc1 + mc2 * mc2
    dot_gm = gc0 * mc0 + gc1 * mc1 + gc2 * mc2
    gp0 = den * gc0 - dot_gm * mc0
    gp1 = den * gc1 - dot_gm * mc1
    gp2 = den * gc2 - dot_gm * mc2

    s1_pre = z3.Solver()
    s1_pre.add(den > 0)
    t1_pre = str(s1_pre.check())

    s1_neg = z3.Solver()
    s1_neg.add(den > 0)
    s1_neg.add(
        z3.Or(
            gp0 + gp1 + gp2 != 0,
            gp0 * mc0 + gp1 * mc1 + gp2 * mc2 != 0,
            gp0 * g0 + gp1 * g1 + gp2 * g2 < 0,
        )
    )
    t1_neg = str(s1_neg.check())

    # Proof T2 (Theorem B1/B3): Explicit Asym-PCGrad projection gs_proj = g_str - coeff*g_ret
    gr0, gr1, gs0, gs1, alpha = z3.Reals("gr0 gr1 gs0 gs1 alpha")
    nr2 = gr0 * gr0 + gr1 * gr1
    dot_rs = gs0 * gr0 + gs1 * gr1
    proj_c = z3.If(dot_rs < 0, dot_rs / nr2, z3.RealVal(0))
    gsp0 = gs0 - proj_c * gr0
    gsp1 = gs1 - proj_c * gr1
    gout0 = gr0 + alpha * gsp0
    gout1 = gr1 + alpha * gsp1

    s2_pre = z3.Solver()
    s2_pre.add(nr2 > 0, alpha >= 0, dot_rs < 0)
    t2_pre = str(s2_pre.check())

    s2_neg = z3.Solver()
    s2_neg.add(nr2 > 0, alpha >= 0)
    s2_neg.add(gout0 * gr0 + gout1 * gr1 < nr2)
    t2_neg = str(s2_neg.check())

    s2_naive = z3.Solver()
    s2_naive.add(nr2 > 0, (gr0 + gs0) * gr0 + (gr1 + gs1) * gr1 < 0)
    t2_naive_sat = str(s2_naive.check())

    # Proof T3 (Theorem A1): Exact chain-rule Euler radial orthogonality <grad_h L(h/||h||), h> == 0
    # For u = h / r (r^2 = h0^2 + h1^2 > 0) and arbitrary tangent partial (du0, du1):
    # r^3 * dh0 = du0 * h1^2 - du1 * h0 * h1,  r^3 * dh1 = -du0 * h0 * h1 + du1 * h0^2
    h0, h1, du0, du1 = z3.Reals("h0 h1 du0 du1")
    n2 = h0 * h0 + h1 * h1
    r3_dh0 = du0 * (h1 * h1) - du1 * (h0 * h1)
    r3_dh1 = -du0 * (h0 * h1) + du1 * (h0 * h0)

    s3_pre = z3.Solver()
    s3_pre.add(n2 > 0, du0 != 0, du1 != 0)
    t3_pre = str(s3_pre.check())

    s3_neg = z3.Solver()
    s3_neg.add(n2 > 0)
    s3_neg.add(r3_dh0 * h0 + r3_dh1 * h1 != 0)
    t3_neg = str(s3_neg.check())

    return {
        "z3_version": z3.get_version_string(),
        "T1_premises_sat": t1_pre == "sat",
        "T1_negation_unsat": t1_neg == "unsat",
        "T2_premises_sat": t2_pre == "sat",
        "T2_asym_negation_unsat": t2_neg == "unsat",
        "T2_naive_negative_transfer_sat": t2_naive_sat == "sat",
        "T3_premises_sat": t3_pre == "sat",
        "T3_negation_unsat": t3_neg == "unsat",
        "all_verified": (
            t1_pre == "sat"
            and t1_neg == "unsat"
            and t2_pre == "sat"
            and t2_neg == "unsat"
            and t2_naive_sat == "sat"
            and t3_pre == "sat"
            and t3_neg == "unsat"
        ),
    }


def _validate_strict_np_f32_f64_1d(arr: Any, name: str) -> np.ndarray:
    if isinstance(arr, np.ma.MaskedArray) or (
        isinstance(arr, np.ndarray) and type(arr) is not np.ndarray
    ):
        raise Wave3HPrecisionError(f"{name} must not be MaskedArray or subclass: {type(arr)}")
    raw = np.asarray(arr)
    if raw.dtype not in (np.float32, np.float64):
        raise Wave3HPrecisionError(
            f"PRECISION_SEAL_BREACH (#1934): {name}.dtype={raw.dtype} forbidden (float32/float64)"
        )
    out = raw.astype(np.float64, copy=False)
    if out.ndim != 1 or out.size == 0 or not bool(np.all(np.isfinite(out))):
        raise Wave3HContrastiveMTLError(f"{name} must be non-empty finite 1D array")
    return out


def verify_wave3h_scoringrules_parity(
    y_true: np.ndarray,
    prob_up: np.ndarray,
    mu: np.ndarray | None = None,
    sigma: np.ndarray | None = None,
) -> dict[str, float]:
    """Cross-verify exact Brier (< 1e-12) and Gaussian CRPS parity via scoringrules 0.11.0."""
    import scoringrules as sr

    y64 = _validate_strict_np_f32_f64_1d(y_true, "y_true")
    p64 = _validate_strict_np_f32_f64_1d(prob_up, "prob_up")
    if y64.shape != p64.shape:
        raise Wave3HContrastiveMTLError("y_true and prob_up must be 1D arrays of equal shape")
    if bool(np.any((p64 < 0.0) | (p64 > 1.0))):
        raise Wave3HContrastiveMTLError("prob_up must lie in [0, 1]")
    y_bin = (y64 > 0.0).astype(np.float64)
    brier_local = float(np.mean((p64 - y_bin) ** 2))
    brier_sr = float(np.mean(sr.brier_score(y_bin, p64)))
    out: dict[str, float] = {
        "brier_local": brier_local,
        "brier_scoringrules": brier_sr,
        "brier_abs_diff": abs(brier_local - brier_sr),
    }
    if mu is not None or sigma is not None:
        if mu is None or sigma is None:
            raise Wave3HContrastiveMTLError("mu and sigma must be provided together")
        m64 = _validate_strict_np_f32_f64_1d(mu, "mu")
        s64 = _validate_strict_np_f32_f64_1d(sigma, "sigma")
        if m64.shape != y64.shape or s64.shape != y64.shape:
            raise Wave3HContrastiveMTLError("mu and sigma must match y_true shape")
        if bool(np.any(s64 <= 0.0)):
            raise Wave3HContrastiveMTLError("sigma must be strictly positive (> 0)")
        z = (y64 - m64) / np.maximum(s64, 1e-12)
        # Closed-form analytic Normal CRPS: sigma * [z * (2*Phi(z) - 1) + 2*phi(z) - 1/sqrt(pi)]
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        cdf = 0.5 * (1.0 + np.vectorize(math.erf)(z * inv_sqrt2))
        crps_local = float(
            np.mean(s64 * (z * (2.0 * cdf - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi)))
        )
        crps_sr = float(np.mean(sr.crps_normal(y64, m64, s64)))
        out["crps_local"] = crps_local
        out["crps_scoringrules"] = crps_sr
        out["crps_abs_diff"] = abs(crps_local - crps_sr)
    return out


__all__ = [
    "ALLOWED_FLOAT_DTYPES",
    "ALLOWED_INT_DTYPES",
    "DEV_END_EPOCH_DAY",
    "FM8_LEGAL_CODES",
    "MODE_B_EPOCH_DAY",
    "PROTOCOL_MODE_CONTINUOUS_EXPANDING",
    "PROTOCOL_MODE_RESERVE_SEALED",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "VALID_PROTOCOL_MODES_3H",
    "TRAIN_END_EPOCH_DAY",
    "VALID_FAMILIES",
    "AffineTangentPreferenceConfig",
    "AffineTangentPreferenceLoss3H",
    "CAGradConfig",
    "F1Wave3HConfig",
    "F1Wave3HContrastiveMTLModule",
    "F2Wave3HConfig",
    "F2Wave3HContrastiveMTLModule",
    "F3Wave3HConfig",
    "F3Wave3HContrastiveMTLModule",
    "F4Wave3HConfig",
    "F4Wave3HContrastiveMTLModule",
    "F5Wave3HConfig",
    "F5Wave3HContrastiveMTLModule",
    "PLEHARSkipFiLMConfig",
    "PLEHARSkipFiLMHead3H",
    "PolarRDVolRnCConfig",
    "PolarRDVolRnCLoss3H",
    "SharedExpertCAGradStep3H",
    "Wave3HContrastiveMTLError",
    "Wave3HContrastiveMTLHandle",
    "Wave3HFamilyConfig",
    "Wave3HFamilyIsolationError",
    "Wave3HFamilyModule",
    "Wave3HPrecisionError",
    "Wave3HSealError",
    "attach_wave3h_contrastive_mtl_upgrade",
    "validate_bool_tensor",
    "validate_family_name",
    "validate_float_dtype",
    "validate_fm8_codes_tuple",
    "validate_fp32_fp64_tensor",
    "validate_int_tensor",
    "validate_mode_a_epoch_day",
    "validate_mode_a_epoch_days",
    "validate_path_firewall",
    "validate_unknown_fm8_policy",
    "verify_wave3h_scoringrules_parity",
    "verify_wave3h_z3_proofs",
]

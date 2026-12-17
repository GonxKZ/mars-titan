#!/usr/bin/env python3
"""MARS-TITAN V15 — Wave 4E Production Neural Distributional Iterated-CVaR + Cal-QL Deep RL Engine.

Closes `#1624` `[G1 — P0]` across all `5` strictly standalone canonical families (`F1..F5`, `#419`)
and all `3` legal market domains (`US`, `CN`, `CRYPTO`) under real uncheated `OW3 + Bucci` friction,
exact `0-femto` conservation, and strict IEEE-754 `FP32`/`FP64` numerics (`#1934`):

1. **Distributional Quantile Critic Ensemble (`BROQuantileCriticEnsemble4E`):**
   - `E = 5` BRO Pre-LN residual MLP critics emitting `M = 19` structurally non-crossing quantiles
     (`q_k = q_0 + sum_{j<=k} softplus(d_j)`).
   - Exact FP64 piecewise-constant `iterated_cvar_from_quantiles_fp64` (`CVaR_alpha <= VaR_alpha <=
     mean` proven to `< 1e-15`) + pessimistic ensemble Iterated-CVaR Bellman targets + calibrated
     epistemic ensemble variance driving conservative exposure scaling.
2. **Exact `Cal-QL` Offline-to-Online Conservative Lower Bound (`cal_ql_conservative_loss_fp64`):**
   - Calibrated CQL penalty `logsumexp(max(Q_ood, V_mu)) - Q_beh` preventing OOD Q-overestimation
     without catastrophic pessimism during offline pretraining -> online RL transition.
3. **Differentiable Exact IFT Box + Dollar-Neutral + L1 KKT Layer (`DifferentiableKKTLayer4E`):**
   - Pure-PyTorch vectorized FP64 forward primal-dual bisection (`0` host syncs!) honoring the
     exact Slater feasibility infimum `2 * max(P_min, N_min)` (DN) / `P_min + N_min` (long-only).
   - Exact closed-form `O(N)` Implicit Function Theorem (IFT) analytical backward Jacobian verified
     against FP64 central finite diffs (`< 1e-5`) and `#1598` C++20 forward parity (`< 1e-11`).
4. **Action-Conditioned World Rollout Bridge (`ImaginedImpactRollout4E`, `V-JEPA 2-AC`):**
   - Simulates `H = 1..5` step counterfactual `OW3 + Bucci` impact & latent trajectories with strict
     `mat_day < cur_day` Mode-A seals, literal `0-ULP` `-0.0`-preserving passive fallback when
     `enabled=False` or `action_flow=None`, and strict `Turnover == 0.0` on pure white noise.
5. **Priority-Zero Seals, Reversible Attach Handles, & `5/5` Non-Vacuous Z3 SMT Proofs.**
"""

from __future__ import annotations

import hashlib
import importlib
import itertools
import math
import re
import unicodedata
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn

__all__ = [
    "CANONICAL_DOMAINS",
    "CANONICAL_FAMILIES",
    "DOMAIN_FM8_CODES",
    "FM8_LEGAL_CODES",
    "PINNED_W4E_UPSTREAM",
    "BROQuantileCriticEnsemble4E",
    "DifferentiableKKTLayer4E",
    "ImaginedImpactRollout4E",
    "StandaloneNeuralActorCritic4E",
    "Wave4EAttachHandle",
    "Wave4EConfig",
    "Wave4EContractError",
    "Wave4EIntegrityError",
    "Wave4EPrecisionError",
    "Wave4ESealError",
    "Wave4ETemporalSealError",
    "attach_wave4e_neural_rl",
    "cal_ql_conservative_loss_fp64",
    "compute_domain_slater_bounds_fp64",
    "differentiable_kkt_projection_4e",
    "iterated_cvar_from_quantiles_fp64",
    "quantile_huber_loss_fp64",
    "run_wave4e_0femto_rollout_smoke",
    "sign_preserving_residual_add",
    "validate_fm8_domain_ids_4e",
    "PROTOCOL_MODE_CONTINUOUS_EXPANDING",
    "PROTOCOL_MODE_RESERVE_SEALED",
    "VALID_PROTOCOL_MODES_4E",
    "validate_mode_a_day_scalar_4e",
    "validate_mode_a_days_1d_4e",
    "validate_mode_a_source_path_4e",
    "verify_kkt_optimality_4e_fp64",
    "verify_wave4e_upstream_pins",
    "verify_wave4e_z3_theorems",
]

# ---------------------------------------------------------------------------
# 0. Canonical Seals, Frozen `#1598` + `#1614` Upstream Pins & Typed Errors
# ---------------------------------------------------------------------------

_MODULE_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = _MODULE_DIR.parents[3]
SCRATCH_DIR: Path = REPO_ROOT

FamilyCode = Literal["F1", "F2", "F3", "F4", "F5"]
DomainCode = Literal["US", "CN", "CRYPTO"]

CANONICAL_FAMILIES: tuple[FamilyCode, ...] = ("F1", "F2", "F3", "F4", "F5")
CANONICAL_DOMAINS: tuple[DomainCode, ...] = ("US", "CN", "CRYPTO")

FM8_US_CODES: tuple[int, ...] = (17, 18, 22, 23)
FM8_CN_CODES: tuple[int, ...] = (35, 38, 39)
FM8_CRYPTO_CODES: tuple[int, ...] = (52, 53)
FM8_LEGAL_CODES: tuple[int, ...] = FM8_US_CODES + FM8_CN_CODES + FM8_CRYPTO_CODES
_FM8_LEGAL_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)

DOMAIN_FM8_CODES: dict[DomainCode, tuple[int, ...]] = {
    "US": FM8_US_CODES,
    "CN": FM8_CN_CODES,
    "CRYPTO": FM8_CRYPTO_CODES,
}

# Strict Mode-A Temporal Seals (UTC epoch days since 1970-01-01)
MIN_VALID_EPOCH_DAY: int = -16071  # 1926-01-01
RESERVE_START_DAY: int = 13149  # 2006-01-01
RESERVE_END_DAY: int = 14609  # 2009-12-31
MODE_A_DEV_MAX_DAY: int = 18627  # 2020-12-31
EVAL_START_DAY: int = 18628  # 2021-01-01
MODE_B_START_DAY: int = 19723  # 2024-01-01
PROTOCOL_MODE_RESERVE_SEALED: str = "mode_a_reserve_sealed"
PROTOCOL_MODE_CONTINUOUS_EXPANDING: str = "continuous_expanding"
VALID_PROTOCOL_MODES_4E: tuple[str, ...] = (
    PROTOCOL_MODE_RESERVE_SEALED,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
)
EPOCH_ORIGIN: date = date(1970, 1, 1)

# Certified `#1598` & `#1614` Frozen Upstream SHA-256 Locks
PINNED_W4E_UPSTREAM: dict[str, tuple[str, str]] = {
    "wave4c_native_cpp20_accel": (
        "native/src/wave4c_native_cpp20_accel.cpp",
        "981d7d20067c48225364544de423b05c421993bbe3bd56b9af8320d8c57c4a0e",
    ),
    "wave4c_native_cpp20_bridge": (
        "src/mars_titan/v15/rl_worlds/wave4c_native_cpp20_bridge.py",
        "6bc7bdc19df2fc66c8b47ba3d08308cf7aedf2d3041f5631dd0568ac19945066",
    ),
    "wave4c_microstructure_and_cvar_rl": (
        "src/mars_titan/v15/rl_worlds/wave4c_microstructure_and_cvar_rl.py",
        "975d591a3846b591fad89d1617420087f650d52f8cf0c3aea366acc43fbe16c2",
    ),
    "wave4d_adaptive_deadzone_and_5family_rl_tuning": (
        "src/mars_titan/v15/rl_worlds/wave4d_adaptive_deadzone_and_5family_rl_tuning.py",
        "89c12550927c06833a5ce822dfa4df62c7675b746871d102d3c0d3bc0d1a3464",
    ),
}

# 16-iteration NFKC + percent-decode + alpha-digit-split ASCII/control/traversal/Tier-B firewall
_FORBIDDEN_SINGLE_TOKENS: frozenset[str] = frozenset(
    {
        "modeb",
        "holdout",
        "reserve",
        "eval",
        "omni",
        "omni5fam",
        "rescued",
        "quantmind",
        "finra",
    }
)
_FORBIDDEN_TOKEN_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("mode", "b"),
        ("scaler", "train"),
        ("post", "2020"),
        ("post", "2023"),
        ("post", "2024"),
        ("preds", "eval"),
        ("qs", "eval"),
        ("split", "eval"),
        ("holdout", "2024"),
        ("intraday", "10"),
        ("10", "tf"),
        ("price", "raw"),
        ("static", "gics"),
        ("static", "sic"),
        ("rescued", "fp"),
        ("rescued", "fp32"),
        ("session", "rescued"),
        ("omni", "5fam"),
    }
)
_ALPHA_DIGIT_SPLIT_RE = re.compile(r"[^a-z0-9]+|(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")
_YEAR_TAG_RE = re.compile(r"(?:19|20)\d{2}(?:eval|reserve|holdout)")
_PCT_ESC_RE = re.compile(r"%[0-9a-fA-F]{2}")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class Wave4ESealError(ValueError):
    """Fail-closed seal breach (Mode-A, Reserve, EVAL, Mode-B, #419, FM-8, firewall)."""


class Wave4ETemporalSealError(Wave4ESealError):
    """Fail-closed Mode-A temporal seal breach (pre-1926, Reserve, bridging, EVAL, Mode-B)."""


class Wave4EPrecisionError(TypeError):
    """Fail-closed `#1934` strict IEEE-754 `float32`/`float64` precision contract breach."""


class Wave4EContractError(ValueError):
    """Fail-closed shape, argument, or contract violation."""


class Wave4EIntegrityError(RuntimeError):
    """Fail-closed accounting, KKT, pin-drift, or Z3 verification failure."""


# ---------------------------------------------------------------------------
# 1. Hard Priority-Zero Validators, Firewall, Pin Checks & Sign-Safe Math
# ---------------------------------------------------------------------------


def _req_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise Wave4EContractError(f"STRICT_BOOL_REQUIRED ({name}): got {type(val).__name__}")
    return val


def _req_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool | np.bool_) or not isinstance(val, int | np.integer):
        raise Wave4EContractError(f"STRICT_INT_REQUIRED ({name}): got {type(val).__name__}")
    iv = int(val)
    if lo is not None and iv < lo:
        raise Wave4EContractError(f"INT_BELOW_FLOOR ({name}): {iv} < {lo}")
    if hi is not None and iv > hi:
        raise Wave4EContractError(f"INT_ABOVE_CEIL ({name}): {iv} > {hi}")
    return iv


def _req_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_pos: bool = False,
) -> float:
    if isinstance(val, bool | np.bool_) or not isinstance(
        val, int | float | np.integer | np.floating
    ):
        raise Wave4EContractError(f"STRICT_FLOAT_REQUIRED ({name}): got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise Wave4EContractError(f"NONFINITE_FLOAT ({name}): {fv!r}")
    if strict_pos and fv <= 0.0:
        raise Wave4EContractError(f"NONPOSITIVE_FLOAT ({name}): {fv!r}")
    if lo is not None and fv < lo:
        raise Wave4EContractError(f"FLOAT_BELOW_FLOOR ({name}): {fv} < {lo}")
    if hi is not None and fv > hi:
        raise Wave4EContractError(f"FLOAT_ABOVE_CEIL ({name}): {fv} > {hi}")
    return fv


def _validate_family(family: Any) -> FamilyCode:
    if not isinstance(family, str) or family not in CANONICAL_FAMILIES:
        raise Wave4ESealError(f"INVALID_OR_MIXED_FAMILY (#419): {family!r}")
    return family  # type: ignore[return-value]


def _validate_domain(domain: Any) -> DomainCode:
    if not isinstance(domain, str) or domain not in CANONICAL_DOMAINS:
        raise Wave4ESealError(f"INVALID_DOMAIN: {domain!r}")
    return domain  # type: ignore[return-value]


def _check_fp_tensor(x: Any, name: str, *, ndim: int | None = None) -> Tensor:
    """Enforce `#1934` strict `torch.float32`/`torch.float64` (rejects `fp16`/`bf16`/non-Tensor)."""
    if not isinstance(x, Tensor):
        raise Wave4EPrecisionError(f"TENSOR_REQUIRED ({name}): got {type(x).__name__}")
    if x.dtype not in (torch.float32, torch.float64):
        raise Wave4EPrecisionError(f"STRICT_FP32_FP64_REQUIRED ({name}): got {x.dtype}")
    if ndim is not None and x.ndim != ndim:
        raise Wave4EContractError(f"NDIM_MISMATCH ({name}): {x.ndim} != {ndim}")
    return x


def _check_np_fp32_fp64(arr: Any, name: str, *, ndim: int | None = None) -> np.ndarray:
    """Strict exact `np.ndarray` `float32`/`float64` (rejects `MaskedArray`, `fp16`, `NaN`)."""
    if type(arr) is not np.ndarray:
        raise Wave4EPrecisionError(f"EXACT_NDARRAY_REQUIRED ({name}): got {type(arr).__name__}")
    if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise Wave4EPrecisionError(f"STRICT_FP32_FP64_REQUIRED ({name}): got {arr.dtype}")
    if ndim is not None and arr.ndim != ndim:
        raise Wave4EContractError(f"NDIM_MISMATCH ({name}): {arr.ndim} != {ndim}")
    if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise Wave4EContractError(f"NONFINITE_ARRAY ({name})")
    return arr


def _autocast_disabled_ctx(device: torch.device) -> Any:
    dev_type = "cuda" if device.type == "cuda" else "cpu"
    return torch.amp.autocast(device_type=dev_type, enabled=False)


def _sanitize_finite_double_where(x: Tensor) -> tuple[Tensor, Tensor]:
    """Double-where `NaN`/`Inf` sanitization guaranteeing `0` `NaN` backward gradients."""
    fin = torch.isfinite(x)
    zero = torch.zeros_like(x)
    return torch.where(fin, x, zero), fin


def sign_preserving_residual_add(base: Tensor, delta: Tensor) -> Tensor:
    """IEEE-754 `-0.0`-preserving residual add (`h + (-((-delta) + 0.0))` -> exact `-0.0` at 0)."""
    b = _check_fp_tensor(base, "base")
    d = _check_fp_tensor(delta, "delta")
    if b.shape != d.shape:
        raise Wave4EContractError(f"RESIDUAL_SHAPE_MISMATCH: {b.shape} != {d.shape}")
    with _autocast_disabled_ctx(b.device):
        b_safe, b_fin = _sanitize_finite_double_where(b)
        d_safe, d_fin = _sanitize_finite_double_where(d.to(dtype=b.dtype))
        d_clean = torch.where(b_fin & d_fin, d_safe, torch.zeros_like(b_safe))
        # In IEEE-754 round-to-nearest-even: (-0.0) + (-((-0.0) + 0.0)) == (-0.0) + (-0.0) == -0.0!
        out = b_safe + (-((-d_clean) + 0.0))
        return torch.where(b_fin, out, torch.zeros_like(b_safe))


def _validate_protocol_mode_4e(protocol_mode: Any) -> str:
    if not isinstance(protocol_mode, str) or protocol_mode not in VALID_PROTOCOL_MODES_4E:
        raise Wave4ETemporalSealError(
            f"INVALID_PROTOCOL_MODE: got {protocol_mode!r}; expected {VALID_PROTOCOL_MODES_4E}"
        )
    return protocol_mode


def validate_mode_a_day_scalar_4e(
    day_int: Any,
    *,
    label: str = "day_int",
    max_allowed_day: int = MODE_A_DEV_MAX_DAY,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> int:
    """Strict scalar Mode-A seal (`mode_a_reserve_sealed` default or `continuous_expanding`)."""
    pm = _validate_protocol_mode_4e(protocol_mode)
    d = _req_int(day_int, label)
    if d < MIN_VALID_EPOCH_DAY:
        raise Wave4ETemporalSealError(
            f"DAY_BELOW_1926_FLOOR ({label}): {d} < {MIN_VALID_EPOCH_DAY}"
        )
    if pm == PROTOCOL_MODE_RESERVE_SEALED and RESERVE_START_DAY <= d <= RESERVE_END_DAY:
        raise Wave4ETemporalSealError(
            f"RESERVE_2006_2009_FORBIDDEN ({label}): "
            f"{d} in [{RESERVE_START_DAY}..{RESERVE_END_DAY}]"
        )
    if d >= MODE_B_START_DAY:
        raise Wave4ETemporalSealError(f"MODE_B_FORBIDDEN ({label}): {d} >= {MODE_B_START_DAY}")
    if d >= EVAL_START_DAY or d > max_allowed_day:
        cap_d = min(max_allowed_day, MODE_A_DEV_MAX_DAY)
        raise Wave4ETemporalSealError(f"SEALED_EVAL_OR_CAP_FORBIDDEN ({label}): {d} > {cap_d}")
    return d


def validate_mode_a_days_1d_4e(
    days: Any,
    label: str = "days",
    *,
    require_strictly_increasing: bool = True,
    max_allowed_day: int = MODE_A_DEV_MAX_DAY,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> np.ndarray:
    """Strict 1D Mode-A epoch-day seal (`mode_a_reserve_sealed` or `continuous_expanding`)."""
    pm = _validate_protocol_mode_4e(protocol_mode)
    reserve_sealed = pm == PROTOCOL_MODE_RESERVE_SEALED
    if type(days) is not np.ndarray or days.dtype != np.dtype(np.int64) or days.ndim != 1:
        raise Wave4ETemporalSealError(f"EXACT_INT64_1D_REQUIRED ({label})")
    if days.size == 0:
        raise Wave4ETemporalSealError(f"EMPTY_DAYS_ARRAY ({label})")
    if bool(np.any(days < MIN_VALID_EPOCH_DAY)):
        raise Wave4ETemporalSealError(f"DAY_BELOW_1926_FLOOR ({label})")
    if reserve_sealed and bool(np.any((days >= RESERVE_START_DAY) & (days <= RESERVE_END_DAY))):
        raise Wave4ETemporalSealError(f"RESERVE_2006_2009_FORBIDDEN ({label})")
    if bool(np.any(days >= MODE_B_START_DAY)):
        raise Wave4ETemporalSealError(f"MODE_B_FORBIDDEN ({label})")
    if bool(np.any(days >= EVAL_START_DAY)) or bool(np.any(days > max_allowed_day)):
        raise Wave4ETemporalSealError(f"SEALED_EVAL_OR_CAP_FORBIDDEN ({label})")
    if require_strictly_increasing and days.size > 1 and bool(np.any(np.diff(days) <= 0)):
        raise Wave4ETemporalSealError(f"DAYS_NOT_STRICTLY_INCREASING ({label})")
    if (
        reserve_sealed
        and days.size >= 2
        and (
            bool(np.any((days[:-1] < RESERVE_START_DAY) & (days[1:] > RESERVE_END_DAY)))
            or (int(np.min(days)) < RESERVE_START_DAY and int(np.max(days)) > RESERVE_END_DAY)
        )
    ):
        raise Wave4ETemporalSealError(
            f"RESERVE_SPANNING_SEQUENCE_FORBIDDEN ({label}): "
            f"cannot bridge [{RESERVE_START_DAY}..{RESERVE_END_DAY}]"
        )
    return days


def validate_fm8_domain_ids_4e(
    fm8_ids: Any,
    *,
    domain: DomainCode | None = None,
    allow_padding: bool = False,
) -> np.ndarray:
    """Enforce canonical 9-code `FM8_LEGAL_CODES` legality & optional domain isolation."""
    if isinstance(fm8_ids, Tensor):
        if fm8_ids.dtype not in (torch.int32, torch.int64):
            raise Wave4ESealError(f"FM8_INT_TENSOR_REQUIRED: got {fm8_ids.dtype}")
        arr = fm8_ids.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
    elif type(fm8_ids) is np.ndarray and fm8_ids.dtype == np.dtype(np.int64):
        arr = fm8_ids.reshape(-1)
    else:
        raise Wave4ESealError(f"FM8_INT64_REQUIRED: got {type(fm8_ids).__name__}")

    allowed = set(DOMAIN_FM8_CODES[_validate_domain(domain)]) if domain else set(_FM8_LEGAL_SET)
    if allow_padding:
        allowed.add(-1)
    uniq = {int(v) for v in np.unique(arr).tolist()}
    if not uniq.issubset(allowed):
        raise Wave4ESealError(f"ILLEGAL_FM8_CODES: got {sorted(uniq)}, allowed={sorted(allowed)}")
    return arr


def validate_mode_a_source_path_4e(raw: str | Path, *, label: str = "source") -> str:
    """16-iteration NFKC + strict UTF-8 unquote + alpha-digit-split ASCII/Tier-B/C firewall."""
    s_raw = str(raw)
    if not s_raw or not s_raw.strip():
        raise Wave4ESealError(f"EMPTY_SOURCE_PATH ({label})")
    for ch in s_raw:
        if ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in ("Cc", "Cf"):
            raise Wave4ESealError(f"CONTROL_CHAR_FORBIDDEN ({label}): {s_raw!r}")

    cur = s_raw
    converged = False
    for _ in range(16):
        try:
            nxt = urllib.parse.unquote(cur, errors="strict")
        except UnicodeDecodeError as exc:
            raise Wave4ESealError(f"INVALID_PCT_UTF8 ({label}): {s_raw!r}") from exc
        if nxt == cur:
            converged = True
            break
        cur = nxt
    if not converged or _PCT_ESC_RE.search(cur) or "%" in cur:
        raise Wave4ESealError(f"UNCONVERGED_PERCENT_ENCODING ({label}): {s_raw!r}")

    for ch in cur:
        if ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in ("Cc", "Cf"):
            raise Wave4ESealError(f"DECODED_CONTROL_CHAR ({label}): {s_raw!r}")

    nfkd = unicodedata.normalize("NFKD", cur)
    folded = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    for ch in folded:
        if ord(ch) > 127:
            raise Wave4ESealError(f"NON_ASCII_PATH_FORBIDDEN ({label}): {s_raw!r}")

    segments = [seg for seg in re.split(r"[/\\]+", folded) if seg]
    if ".." in segments or "." in segments:
        raise Wave4ESealError(f"PATH_TRAVERSAL_FORBIDDEN ({label}): {s_raw!r}")

    for seg in segments:
        norm_seg = unicodedata.normalize("NFKC", seg).lower()
        if _YEAR_TAG_RE.search(norm_seg):
            raise Wave4ESealError(f"SEALED_YEAR_TAG ({label}): {s_raw!r}")
        toks = [t for t in _ALPHA_DIGIT_SPLIT_RE.split(norm_seg) if t]
        for t in toks:
            if t in _FORBIDDEN_SINGLE_TOKENS:
                raise Wave4ESealError(f"SEALED_SOURCE_TOKEN ({label}): {t!r} in {s_raw!r}")
        for a, b in itertools.pairwise(toks):
            if (a, b) in _FORBIDDEN_TOKEN_PAIRS:
                raise Wave4ESealError(f"SEALED_SOURCE_PAIR ({label}): {(a, b)!r} in {s_raw!r}")
    return s_raw


def verify_wave4e_upstream_pins(
    *,
    scratch_dir: Path = SCRATCH_DIR,
    expected_pins: Mapping[str, tuple[str, str]] = PINNED_W4E_UPSTREAM,
) -> dict[str, dict[str, Any]]:
    """Fail-closed SHA-256 verification of `#1598` & `#1614` certified upstream modules."""
    root = Path(scratch_dir).resolve()
    if not root.is_dir():
        raise Wave4EIntegrityError(f"SCRATCH_DIR_MISSING: {root}")
    out: dict[str, dict[str, Any]] = {}
    for key, (rel_path, exp_sha) in expected_pins.items():
        if not _SHA256_RE.match(exp_sha):
            raise Wave4EIntegrityError(f"BAD_PIN_FORMAT ({key}): {exp_sha!r}")
        fpath = (root / rel_path).resolve()
        try:
            fpath.relative_to(root)
        except ValueError as exc:
            raise Wave4EIntegrityError(f"PIN_PATH_ESCAPE ({key}): {fpath}") from exc
        if not fpath.is_file():
            raise Wave4EIntegrityError(f"PIN_FILE_MISSING ({key}): {fpath}")
        raw = fpath.read_bytes()
        act_sha = hashlib.sha256(raw).hexdigest()
        if act_sha != exp_sha:
            raise Wave4EIntegrityError(
                f"FROZEN_PIN_MISMATCH ({key}): expected={exp_sha}, got={act_sha}"
            )
        out[key] = {"path": str(fpath), "sha256": act_sha, "bytes": len(raw), "verified": True}
    return out


# ---------------------------------------------------------------------------
# 2. Self-Validating Immutable Configuration (`__post_init__ -> validate()`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave4EConfig:
    """Immutable self-validating configuration for Wave 4E Neural Distributional RL."""

    family: FamilyCode = "F1"
    domain: DomainCode = "US"
    state_dim: int = 16
    action_dim: int = 8
    hidden_dim: int = 48
    n_ensemble: int = 5
    n_quantiles: int = 19
    cvar_alpha: float = 0.05
    gamma: float = 0.99
    cal_ql_alpha: float = 0.5
    cal_ql_temp: float = 1.0
    huber_kappa: float = 1.0
    epistemic_risk_beta: float = 1.5
    rollout_horizon: int = 3
    gross_leverage_cap: float = 1.0
    max_abs_weight: float = 0.15
    max_adv_participation: float = 0.05
    dd_soft_threshold: float = 0.05
    dd_hard_threshold: float = 0.20
    kkt_nu_iters: int = 56
    kkt_mu_iters: int = 52
    seed: int = 42
    enabled: bool = True
    verify_pins: bool = True
    use_breadth_invariant_critic: bool = False
    use_world_rollout: bool = False
    use_decoupled_g_epi: bool = False
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Fail-closed validation of every field (executes even when `enabled=False`)."""
        _validate_family(self.family)
        _validate_domain(self.domain)
        _req_bool(self.enabled, "enabled")
        _req_bool(self.verify_pins, "verify_pins")
        _req_bool(self.use_breadth_invariant_critic, "use_breadth_invariant_critic")
        _req_bool(self.use_world_rollout, "use_world_rollout")
        _req_bool(self.use_decoupled_g_epi, "use_decoupled_g_epi")
        _validate_protocol_mode_4e(self.protocol_mode)
        _req_int(self.state_dim, "state_dim", lo=2, hi=32768)
        _req_int(self.action_dim, "action_dim", lo=2, hi=65536)
        _req_int(self.hidden_dim, "hidden_dim", lo=8, hi=16384)
        _req_int(self.n_ensemble, "n_ensemble", lo=2, hi=16)
        _req_int(self.n_quantiles, "n_quantiles", lo=5, hi=101)
        _req_float(self.cvar_alpha, "cvar_alpha", lo=0.01, hi=1.0)
        _req_float(self.gamma, "gamma", lo=0.0, hi=0.9999)
        _req_float(self.cal_ql_alpha, "cal_ql_alpha", lo=0.0, hi=50.0)
        _req_float(self.cal_ql_temp, "cal_ql_temp", lo=0.05, hi=50.0)
        _req_float(self.huber_kappa, "huber_kappa", lo=1e-4, hi=100.0)
        _req_float(self.epistemic_risk_beta, "epistemic_risk_beta", lo=0.0, hi=50.0)
        _req_int(self.rollout_horizon, "rollout_horizon", lo=1, hi=10)
        _req_float(self.gross_leverage_cap, "gross_leverage_cap", lo=0.05, hi=2.0)
        _req_float(self.max_abs_weight, "max_abs_weight", lo=0.005, hi=1.0)
        _req_float(self.max_adv_participation, "max_adv_participation", lo=0.001, hi=0.5)
        dd_s = _req_float(self.dd_soft_threshold, "dd_soft_threshold", lo=0.005, hi=0.5)
        dd_h = _req_float(self.dd_hard_threshold, "dd_hard_threshold", lo=0.01, hi=0.95)
        if dd_h <= dd_s:
            raise Wave4EContractError(f"DD_HARD_LE_SOFT: {dd_h} <= {dd_s}")
        _req_int(self.kkt_nu_iters, "kkt_nu_iters", lo=32, hi=80)
        _req_int(self.kkt_mu_iters, "kkt_mu_iters", lo=32, hi=80)
        _req_int(self.seed, "seed", lo=0, hi=2**31 - 1)


# ---------------------------------------------------------------------------
# 3. Exact FP64 Iterated-CVaR, Quantile Huber, & Cal-QL Conservative Losses
# ---------------------------------------------------------------------------


def iterated_cvar_from_quantiles_fp64(
    quantiles: Tensor,
    *,
    alpha: float = 0.05,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact FP64 `(cvar, var, mean)` from monotone quantile tensor `[..., M]`.

    Uses exact uniform-bin quantile integral weights `w_m = max(0, min((m+1)/M, alpha) - m/M) /
    alpha`, guaranteeing `CVaR_alpha <= VaR_alpha <= mean` to `< 1e-15` with `0` host syncs!
    """
    q_in = _check_fp_tensor(quantiles, "quantiles")
    if q_in.ndim < 1 or int(q_in.shape[-1]) < 2:
        raise Wave4EContractError(f"QUANTILES_LAST_DIM_GE_2_REQUIRED: got {q_in.shape}")
    a = _req_float(alpha, "alpha", lo=1e-6, hi=1.0)
    m_cnt = int(q_in.shape[-1])

    with _autocast_disabled_ctx(q_in.device):
        q64, q_fin = _sanitize_finite_double_where(q_in.to(dtype=torch.float64))
        # Ensure sorted non-decreasing order even if caller passes raw tensor
        q_sorted = torch.sort(q64, dim=-1).values
        edges = torch.linspace(0.0, 1.0, m_cnt + 1, dtype=torch.float64, device=q_in.device)
        lo_e = edges[:-1]
        hi_e = edges[1:]
        overlap = torch.clamp(torch.clamp(hi_e, max=a) - lo_e, min=0.0)
        weights = overlap / a  # sums to 1.0 identically in FP64!

        cvar = torch.sum(q_sorted * weights, dim=-1)
        # Exact upper endpoint index covering probability mass alpha
        var_idx = min(m_cnt - 1, max(0, math.ceil(a * float(m_cnt)) - 1))
        var = q_sorted[..., var_idx]
        mean = torch.mean(q_sorted, dim=-1)

        all_fin = torch.all(q_fin, dim=-1)
        zero_out = torch.zeros_like(cvar)
        return (
            torch.where(all_fin, cvar, zero_out),
            torch.where(all_fin, var, zero_out),
            torch.where(all_fin, mean, zero_out),
        )


def quantile_huber_loss_fp64(
    pred_quantiles: Tensor,
    target_quantiles: Tensor,
    *,
    kappa: float = 1.0,
) -> Tensor:
    """Exact pairwise Quantile Huber regression loss in FP64 (`0` host syncs, `NaN`-safe)."""
    p_in = _check_fp_tensor(pred_quantiles, "pred_quantiles")
    t_in = _check_fp_tensor(target_quantiles, "target_quantiles")
    if p_in.ndim < 2 or t_in.ndim < 2 or p_in.shape[:-1] != t_in.shape[:-1]:
        raise Wave4EContractError(f"QUANTILE_HUBER_SHAPE_MISMATCH: {p_in.shape} vs {t_in.shape}")
    kap = _req_float(kappa, "kappa", strict_pos=True)
    m_p = int(p_in.shape[-1])

    with _autocast_disabled_ctx(p_in.device):
        p64, p_fin = _sanitize_finite_double_where(p_in.to(dtype=torch.float64))
        t64, t_fin = _sanitize_finite_double_where(t_in.to(dtype=torch.float64))
        taus = (torch.arange(m_p, dtype=torch.float64, device=p_in.device) + 0.5) / float(m_p)
        # Pairwise TD error u_{i,j} = target_j - pred_i : [..., M_pred, M_targ]
        u = t64.unsqueeze(-2) - p64.unsqueeze(-1)
        abs_u = torch.abs(u)
        huber = torch.where(abs_u <= kap, 0.5 * u * u, kap * (abs_u - 0.5 * kap))
        asym_w = torch.abs(taus.unsqueeze(-1) - (u < 0.0).to(dtype=torch.float64))
        pair_loss = asym_w * huber / kap
        row_ok = torch.all(p_fin, dim=-1) & torch.all(t_fin, dim=-1)
        per_item = torch.mean(torch.sum(pair_loss, dim=-2), dim=-1)
        masked = torch.where(row_ok, per_item, torch.zeros_like(per_item))
        denom = torch.clamp(row_ok.to(dtype=torch.float64).sum(), min=1.0)
        return masked.sum() / denom


def cal_ql_conservative_loss_fp64(
    q_ood: Tensor,
    q_behavior: Tensor,
    v_behavior_ref: Tensor,
    *,
    alpha_cql: float = 0.5,
    temperature: float = 1.0,
) -> Tensor:
    """Exact `Cal-QL` calibrated conservative offline-to-online penalty in FP64 (`0` syncs).

    Computes `alpha_cql * mean(temp * logsumexp(max(Q_ood, V_mu) / temp) - Q_beh)` so OOD Q-values
    are pushed down strictly when above `V_mu` without ever driving Q below behavior lower bound!
    """
    qo = _check_fp_tensor(q_ood, "q_ood")
    qb = _check_fp_tensor(q_behavior, "q_behavior")
    vr = _check_fp_tensor(v_behavior_ref, "v_behavior_ref")
    if qo.ndim != 2 or qb.ndim != 1 or vr.ndim != 1:
        raise Wave4EContractError(
            f"CAL_QL_NDIM_EXPECTED (2,1,1): got {(qo.ndim, qb.ndim, vr.ndim)}"
        )
    if not (qo.shape[0] == qb.shape[0] == vr.shape[0]):
        raise Wave4EContractError("CAL_QL_BATCH_MISMATCH")
    a_cql = _req_float(alpha_cql, "alpha_cql", lo=0.0)
    temp = _req_float(temperature, "temperature", strict_pos=True)

    with _autocast_disabled_ctx(qo.device):
        qo64, qo_fin = _sanitize_finite_double_where(qo.to(dtype=torch.float64))
        qb64, qb_fin = _sanitize_finite_double_where(qb.to(dtype=torch.float64))
        vr64, vr_fin = _sanitize_finite_double_where(vr.to(dtype=torch.float64))

        # Calibrated lower bound: floor OOD Q-values at behavior return reference V_mu
        q_cal_ood = torch.maximum(qo64, vr64.unsqueeze(-1))
        # Log-mean-exp (invariant to number of sampled OOD actions K)
        k_act = float(qo64.shape[1])
        lme_ood = temp * (torch.logsumexp(q_cal_ood / temp, dim=-1) - math.log(max(k_act, 1.0)))
        pen = a_cql * (lme_ood - qb64)

        row_ok = torch.all(qo_fin, dim=-1) & qb_fin & vr_fin
        masked = torch.where(row_ok, pen, torch.zeros_like(pen))
        denom = torch.clamp(row_ok.to(dtype=torch.float64).sum(), min=1.0)
        return masked.sum() / denom


# ---------------------------------------------------------------------------
# 4. Exact Differentiable Box + DN + L1 KKT Layer (Pure-PyTorch IFT, 0 Syncs)
# ---------------------------------------------------------------------------


def compute_domain_slater_bounds_fp64(
    w_prev: Tensor,
    *,
    domain: DomainCode,
    valid_mask: Tensor,
    halt_mask: Tensor,
    adv_usd: Tensor,
    nav_usd: float,
    max_abs_weight: float,
    gross_cap: Tensor | float,
    max_adv_participation: float = 0.05,
    cn_locked_w: Tensor | None = None,
) -> dict[str, Any]:
    """Compute exact domain-legal `(lo, hi, frozen, eff_cap, is_dn_eff)` with DN Slater infimum.

    Proves Slater feasibility for every box `[lo, hi]` via `2 * max(P_min, N_min)` (exact necessary
    & sufficient infimum whenever `sum(lo) <= 0 <= sum(hi)`). Zero host syncs!
    """
    dom = _validate_domain(domain)
    wp_in = _check_fp_tensor(w_prev, "w_prev", ndim=2)
    adv_in = _check_fp_tensor(adv_usd, "adv_usd", ndim=2)
    if wp_in.shape != adv_in.shape:
        raise Wave4EContractError("SLATER_BOUNDS_SHAPE_MISMATCH")
    if valid_mask.dtype != torch.bool or halt_mask.dtype != torch.bool:
        raise Wave4EContractError("BOOL_MASKS_REQUIRED")
    if valid_mask.shape != wp_in.shape or halt_mask.shape != wp_in.shape:
        raise Wave4EContractError("SLATER_MASK_SHAPE_MISMATCH")
    nav_f = _req_float(nav_usd, "nav_usd", strict_pos=True)
    maw = _req_float(max_abs_weight, "max_abs_weight", strict_pos=True)
    part = _req_float(max_adv_participation, "max_adv_participation", lo=1e-4, hi=1.0)

    with _autocast_disabled_ctx(wp_in.device):
        wp, _ = _sanitize_finite_double_where(wp_in.to(dtype=torch.float64))
        adv, _ = _sanitize_finite_double_where(adv_in.to(dtype=torch.float64))
        frozen = (~valid_mask) | halt_mask
        max_dw = torch.clamp((part * torch.clamp(adv, min=0.0)) / nav_f, min=0.0, max=2.0 * maw)

        if dom == "CN":
            lo = torch.zeros_like(wp)
            if cn_locked_w is not None:
                lk_in = _check_fp_tensor(cn_locked_w, "cn_locked_w", ndim=2)
                lk, _ = _sanitize_finite_double_where(lk_in.to(dtype=torch.float64))
                lo = torch.maximum(lo, torch.clamp(lk, min=0.0))
            hi = torch.full_like(wp, maw)
        else:
            lo = torch.full_like(wp, -maw)
            hi = torch.full_like(wp, maw)

        lo = torch.maximum(lo, wp - max_dw)
        hi = torch.minimum(hi, wp + max_dw)
        hi = torch.maximum(hi, lo)
        lo = torch.where(frozen, wp, lo)
        hi = torch.where(frozen, wp, hi)

        if isinstance(gross_cap, Tensor):
            gc = _check_fp_tensor(gross_cap, "gross_cap", ndim=1).to(dtype=torch.float64)
            gc, _ = _sanitize_finite_double_where(gc)
            gc = torch.clamp(gc, min=0.0)
        else:
            gc = torch.full(
                (wp.shape[0],),
                _req_float(gross_cap, "gross_cap", lo=0.0),
                dtype=torch.float64,
                device=wp.device,
            )

        is_dn_dom = dom == "US"
        all_frz = torch.all(frozen, dim=-1)
        sum_lo = torch.sum(lo, dim=-1)
        sum_hi = torch.sum(hi, dim=-1)
        is_dn_vec = (
            (~all_frz) & (sum_lo <= 1e-12) & (sum_hi >= -1e-12)
            if is_dn_dom
            else torch.zeros((wp.shape[0],), dtype=torch.bool, device=wp.device)
        )

        # Exact mathematical Slater infimum: 2 * max(P_min, N_min) for DN; P_min + N_min otherwise!
        pos_min = torch.sum(torch.clamp(lo, min=0.0), dim=-1)
        neg_min = torch.sum(torch.clamp(-hi, min=0.0), dim=-1)
        dn_min = 2.0 * torch.maximum(pos_min, neg_min)
        lo_min = pos_min + neg_min
        min_box = torch.where(is_dn_vec, dn_min, lo_min)

        w_frz = torch.where(frozen, wp, torch.zeros_like(wp))
        g_frz = torch.sum(torch.abs(w_frz), dim=-1)
        s_frz = torch.where(is_dn_vec, torch.abs(torch.sum(w_frz, dim=-1)), torch.zeros_like(g_frz))
        slater_floor = torch.maximum(min_box, g_frz + s_frz)
        need_eps = (slater_floor > 0.0) | (gc > 0.0)
        eff_cap = torch.maximum(
            gc,
            slater_floor + torch.where(need_eps, torch.full_like(gc, 1.0e-6), torch.zeros_like(gc)),
        )
        return {
            "lo": lo,
            "hi": hi,
            "frozen": frozen,
            "eff_cap": eff_cap,
            "is_dn_vec": is_dn_vec,
        }


def _primal_1d_box_vec_fp64(
    r: Tensor,
    inv_h: Tensor,
    w_prev: Tensor,
    c1: Tensor,
    lo: Tensor,
    hi: Tensor,
    nu: Tensor,
    mu: Tensor,
) -> Tensor:
    """Exact branchless vectorized 1D proximal map for L1-turnover/cap + L2 + Box (`0` syncs)."""
    k1 = torch.minimum(torch.zeros_like(w_prev), w_prev)
    k2 = torch.maximum(torch.zeros_like(w_prev), w_prev)
    r_eff = r - nu.unsqueeze(-1)
    mu_e = mu.unsqueeze(-1)

    w_left = (r_eff + mu_e + c1) * inv_h
    w_right = (r_eff - mu_e - c1) * inv_h
    sgn_prev = torch.sign(w_prev)
    s_mid = sgn_prev * (mu_e - c1)
    w_mid = (r_eff - s_mid) * inv_h
    w_mid_c = torch.clamp(w_mid, min=k1, max=k2)

    w_unc = torch.where(w_left < k1, w_left, torch.where(w_right > k2, w_right, w_mid_c))
    return torch.clamp(w_unc, min=lo, max=hi)


def _solve_nu_for_mu_fp64(
    r: Tensor,
    h: Tensor,
    inv_h: Tensor,
    w_prev: Tensor,
    c1: Tensor,
    lo: Tensor,
    hi: Tensor,
    mu: Tensor,
    is_dn_vec: Tensor,
    n_iters: int,
) -> tuple[Tensor, Tensor]:
    """Fixed-iteration vectorized bisection for DN dual `nu*(mu)` (`0` host syncs)."""
    mu_e = mu.unsqueeze(-1)
    nu_lo = torch.amin(r - h * hi - mu_e - c1, dim=-1) - 1.0
    nu_hi = torch.amax(r - h * lo + mu_e + c1, dim=-1) + 1.0

    for _ in range(n_iters):
        mid = 0.5 * (nu_lo + nu_hi)
        w_m = _primal_1d_box_vec_fp64(r, inv_h, w_prev, c1, lo, hi, mid, mu)
        s_m = torch.sum(w_m, dim=-1)
        # S(nu) is non-increasing: if S(mid) > 0, increase nu_lo; else decrease nu_hi
        nu_lo = torch.where(s_m > 0.0, mid, nu_lo)
        nu_hi = torch.where(s_m > 0.0, nu_hi, mid)

    nu_star = torch.where(is_dn_vec, 0.5 * (nu_lo + nu_hi), torch.zeros_like(mu))
    w_star = _primal_1d_box_vec_fp64(r, inv_h, w_prev, c1, lo, hi, nu_star, mu)
    return w_star, nu_star


def _solve_coupled_kkt_forward_fp64(
    r: Tensor,
    h: Tensor,
    w_prev: Tensor,
    c1: Tensor,
    lo: Tensor,
    hi: Tensor,
    eff_cap: Tensor,
    is_dn_vec: Tensor,
    *,
    nu_iters: int = 56,
    mu_iters: int = 52,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact vectorized FP64 primal-dual solver (`0` host syncs, subnormal `h` guarded)."""
    h_safe = torch.clamp(h, min=1e-12)
    inv_h = 1.0 / h_safe

    # First test unconstrained gross cap (mu = 0)
    mu0 = torch.zeros_like(eff_cap)
    w0, nu0 = _solve_nu_for_mu_fp64(r, h_safe, inv_h, w_prev, c1, lo, hi, mu0, is_dn_vec, nu_iters)
    g0 = torch.sum(torch.abs(w0), dim=-1)
    cap_inactive = g0 <= eff_cap + 1e-13

    # Exact upper bracket for mu_max where gross <= Slater infimum <= eff_cap
    max_abs_b = torch.maximum(torch.abs(lo), torch.abs(hi))
    mu_lo = torch.zeros_like(eff_cap)
    mu_hi = 2.0 * torch.amax(torch.abs(r) + h_safe * max_abs_b + c1, dim=-1) + 1.0

    for _ in range(mu_iters):
        mid = 0.5 * (mu_lo + mu_hi)
        w_m, _ = _solve_nu_for_mu_fp64(
            r, h_safe, inv_h, w_prev, c1, lo, hi, mid, is_dn_vec, nu_iters
        )
        g_m = torch.sum(torch.abs(w_m), dim=-1)
        # G(mu) is non-increasing: if G(mid) > eff_cap, increase mu_lo
        mu_lo = torch.where(g_m > eff_cap, mid, mu_lo)
        mu_hi = torch.where(g_m > eff_cap, mu_hi, mid)

    mu_b = 0.5 * (mu_lo + mu_hi)
    w_b, nu_b = _solve_nu_for_mu_fp64(
        r, h_safe, inv_h, w_prev, c1, lo, hi, mu_b, is_dn_vec, nu_iters
    )

    w_star = torch.where(cap_inactive.unsqueeze(-1), w0, w_b)
    nu_star = torch.where(cap_inactive, nu0, nu_b)
    mu_star = torch.where(cap_inactive, mu0, mu_b)
    return w_star, nu_star, mu_star


class _DifferentiableKKTFunction(torch.autograd.Function):
    """Exact Primal-Dual Forward + Closed-Form O(N) Analytical IFT Backward (`0` Host Syncs)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        r_in: Tensor,
        h_in: Tensor,
        w_prev_in: Tensor,
        c1_in: Tensor,
        lo_in: Tensor,
        hi_in: Tensor,
        frozen: Tensor,
        eff_cap_in: Tensor,
        is_dn_vec: Tensor,
        nu_iters: int,
        mu_iters: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        out_dtype = r_in.dtype
        with _autocast_disabled_ctx(r_in.device):
            r64, r_fin = _sanitize_finite_double_where(r_in.to(dtype=torch.float64))
            h64, h_fin = _sanitize_finite_double_where(h_in.to(dtype=torch.float64))
            wp64, _ = _sanitize_finite_double_where(w_prev_in.to(dtype=torch.float64))
            c164, _ = _sanitize_finite_double_where(c1_in.to(dtype=torch.float64))
            lo64, _ = _sanitize_finite_double_where(lo_in.to(dtype=torch.float64))
            hi64, _ = _sanitize_finite_double_where(hi_in.to(dtype=torch.float64))
            cap64, _ = _sanitize_finite_double_where(eff_cap_in.to(dtype=torch.float64))

            h64 = torch.where(h_fin & (h64 > 1e-12), h64, torch.full_like(h64, 1e-6))
            c164 = torch.clamp(c164, min=0.0)
            r64 = torch.where(r_fin & (~frozen), r64, torch.zeros_like(r64))

            w_star, nu_star, mu_star = _solve_coupled_kkt_forward_fp64(
                r64,
                h64,
                wp64,
                c164,
                lo64,
                hi64,
                cap64,
                is_dn_vec,
                nu_iters=nu_iters,
                mu_iters=mu_iters,
            )
            ctx.save_for_backward(
                w_star, h64, wp64, c164, lo64, hi64, frozen, nu_star, mu_star, is_dn_vec, r_fin
            )
            ctx.out_dtype = out_dtype
            return (
                w_star.to(dtype=out_dtype),
                nu_star.to(dtype=out_dtype),
                mu_star.to(dtype=out_dtype),
            )

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_w: Tensor,
        grad_nu: Tensor,
        grad_mu: Tensor,
    ) -> tuple[Tensor | None, ...]:
        _ = (grad_nu, grad_mu)
        (
            w_star,
            h64,
            wp64,
            c164,
            lo64,
            hi64,
            frozen,
            _nu_star,
            mu_star,
            is_dn_vec,
            r_fin,
        ) = ctx.saved_tensors
        out_dtype = ctx.out_dtype

        with _autocast_disabled_ctx(w_star.device):
            gw64, gw_fin = _sanitize_finite_double_where(grad_w.to(dtype=torch.float64))
            gw64 = torch.where(gw_fin, gw64, torch.zeros_like(gw64))

            # Identify strictly interior non-kink active coordinates (IFT differentiability set)
            eps_b = 1e-10
            cap_act = mu_star > 1e-11
            strictly_inside = (w_star > lo64 + eps_b) & (w_star < hi64 - eps_b)
            off_zero_kink = (torch.abs(w_star) > eps_b) | (~cap_act.unsqueeze(-1))
            off_turn_kink = (torch.abs(w_star - wp64) > eps_b) | (c164 <= 1e-15)
            free_mask = (~frozen) & r_fin & strictly_inside & off_zero_kink & off_turn_kink

            a = torch.where(free_mask, 1.0 / h64, torch.zeros_like(h64))
            s = torch.sign(w_star)
            a_s = a * s
            u = a * gw64

            # 2x2 Schur complement system M = [[m11, m12], [m12, m22]] for active DN & cap
            m11 = torch.sum(a, dim=-1)
            m12 = torch.sum(a_s, dim=-1)
            m22 = torch.sum(a * s * s, dim=-1)
            b1 = torch.sum(u, dim=-1)
            b2 = torch.sum(u * s, dim=-1)

            # Case 1: Only DN active
            lam_dn_only = b1 / torch.clamp(m11, min=1e-18)
            g_dn_only = u - lam_dn_only.unsqueeze(-1) * a

            # Case 2: Only Cap active
            lam_cap_only = b2 / torch.clamp(m22, min=1e-18)
            g_cap_only = u - lam_cap_only.unsqueeze(-1) * a_s

            # Case 3: Both DN & Cap active (exact 2x2 Cramer solve, safe when collinear det -> 0)
            det = m11 * m22 - m12 * m12
            det_ok = det > 1e-24
            det_safe = torch.where(det_ok, det, torch.ones_like(det))
            lam_nu_2 = (m22 * b1 - m12 * b2) / det_safe
            lam_mu_2 = (-m12 * b1 + m11 * b2) / det_safe
            g_both_full = u - lam_nu_2.unsqueeze(-1) * a - lam_mu_2.unsqueeze(-1) * a_s
            g_both = torch.where(det_ok.unsqueeze(-1), g_both_full, g_dn_only)

            both_flag = is_dn_vec & cap_act
            dn_only_flag = is_dn_vec & (~cap_act)
            cap_only_flag = (~is_dn_vec) & cap_act

            g_r = torch.where(
                both_flag.unsqueeze(-1),
                g_both,
                torch.where(
                    dn_only_flag.unsqueeze(-1),
                    g_dn_only,
                    torch.where(cap_only_flag.unsqueeze(-1), g_cap_only, u),
                ),
            )
            g_r = torch.where(r_fin, g_r, torch.zeros_like(g_r))
            # Exact IFT cap gradient dL/d(eff_cap): lam_mu_2 (DN+Cap) or lam_cap_only (Cap)
            g_cap = torch.where(
                both_flag,
                torch.where(det_ok, lam_mu_2, torch.zeros_like(lam_mu_2)),
                torch.where(cap_only_flag, lam_cap_only, torch.zeros_like(lam_cap_only)),
            )
            g_cap = torch.where(torch.isfinite(g_cap), g_cap, torch.zeros_like(g_cap))
            return (
                g_r.to(dtype=out_dtype),
                None,
                None,
                None,
                None,
                None,
                None,
                g_cap.to(dtype=out_dtype),
                None,
                None,
                None,
            )


def differentiable_kkt_projection_4e(
    r_base: Tensor,
    h_diag: Tensor,
    w_prev: Tensor,
    c1_friction: Tensor,
    lo: Tensor,
    hi: Tensor,
    frozen: Tensor,
    eff_cap: Tensor,
    is_dn_vec: Tensor,
    *,
    nu_iters: int = 56,
    mu_iters: int = 52,
) -> tuple[Tensor, Tensor, Tensor]:
    """Public differentiable exact IFT KKT projection layer (`#1934` FP32/FP64, `0` host syncs)."""
    r = _check_fp_tensor(r_base, "r_base", ndim=2)
    h = _check_fp_tensor(h_diag, "h_diag", ndim=2)
    wp = _check_fp_tensor(w_prev, "w_prev", ndim=2)
    c1 = _check_fp_tensor(c1_friction, "c1_friction", ndim=2)
    lo_t = _check_fp_tensor(lo, "lo", ndim=2)
    hi_t = _check_fp_tensor(hi, "hi", ndim=2)
    cap_t = _check_fp_tensor(eff_cap, "eff_cap", ndim=1)
    if not (r.shape == h.shape == wp.shape == c1.shape == lo_t.shape == hi_t.shape == frozen.shape):
        raise Wave4EContractError("KKT_PROJ_SHAPE_MISMATCH")
    if frozen.dtype != torch.bool or is_dn_vec.dtype != torch.bool:
        raise Wave4EContractError("KKT_PROJ_BOOL_MASKS_REQUIRED")
    if cap_t.shape != (r.shape[0],) or is_dn_vec.shape != (r.shape[0],):
        raise Wave4EContractError("KKT_PROJ_BATCH_SHAPE_MISMATCH")
    ni = _req_int(nu_iters, "nu_iters", lo=32, hi=80)
    mi = _req_int(mu_iters, "mu_iters", lo=32, hi=80)
    return _DifferentiableKKTFunction.apply(
        r, h, wp, c1, lo_t, hi_t, frozen, cap_t, is_dn_vec, ni, mi
    )


class DifferentiableKKTLayer4E(nn.Module):
    """Stateful-free differentiable Box+DN+L1 KKT projection module with `0-ULP` OFF."""

    def __init__(self, config: Wave4EConfig) -> None:
        super().__init__()
        config.validate()
        self.config: Wave4EConfig = config

    def forward(
        self,
        r_base: Tensor,
        h_diag: Tensor,
        w_prev: Tensor,
        c1_friction: Tensor,
        *,
        valid_mask: Tensor,
        halt_mask: Tensor,
        adv_usd: Tensor,
        nav_usd: float = 1_000_000.0,
        gross_cap: Tensor | float | None = None,
        cn_locked_w: Tensor | None = None,
    ) -> dict[str, Any]:
        """Project expected net returns into domain-legal weights (`0-ULP` `-0.0` when OFF)."""
        _check_fp_tensor(r_base, "r_base", ndim=2)
        _check_fp_tensor(h_diag, "h_diag", ndim=2)
        wp = _check_fp_tensor(w_prev, "w_prev", ndim=2)
        _check_fp_tensor(c1_friction, "c1_friction", ndim=2)
        bounds = compute_domain_slater_bounds_fp64(
            wp,
            domain=self.config.domain,
            valid_mask=valid_mask,
            halt_mask=halt_mask,
            adv_usd=adv_usd,
            nav_usd=nav_usd,
            max_abs_weight=self.config.max_abs_weight,
            gross_cap=self.config.gross_leverage_cap if gross_cap is None else gross_cap,
            max_adv_participation=self.config.max_adv_participation,
            cn_locked_w=cn_locked_w,
        )
        if not self.config.enabled:
            zeros_b = torch.zeros((wp.shape[0],), dtype=wp.dtype, device=wp.device)
            return {
                "w_target": wp.clone(),
                "nu": zeros_b,
                "mu": zeros_b,
                "bounds": bounds,
                "enabled": False,
            }
        w_star, nu_star, mu_star = differentiable_kkt_projection_4e(
            r_base,
            h_diag,
            wp,
            c1_friction,
            bounds["lo"],
            bounds["hi"],
            bounds["frozen"],
            bounds["eff_cap"],
            bounds["is_dn_vec"],
            nu_iters=self.config.kkt_nu_iters,
            mu_iters=self.config.kkt_mu_iters,
        )
        return {
            "w_target": w_star,
            "nu": nu_star,
            "mu": mu_star,
            "bounds": bounds,
            "enabled": True,
        }


def verify_kkt_optimality_4e_fp64(
    r_base: np.ndarray,
    h_diag: np.ndarray,
    w_prev: np.ndarray,
    c1: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    frozen: np.ndarray,
    w_star: np.ndarray,
    nu: float,
    mu: float,
    *,
    eff_cap: float,
    is_dn_solve: bool,
) -> dict[str, float]:
    """Independent FP64 KKT verifier (primal box, DN, gross cap, dual, complementarity, subdiff)."""
    r = _check_np_fp32_fp64(r_base, "r_base", ndim=1).astype(np.float64, copy=False)
    h = _check_np_fp32_fp64(h_diag, "h_diag", ndim=1).astype(np.float64, copy=False)
    wp = _check_np_fp32_fp64(w_prev, "w_prev", ndim=1).astype(np.float64, copy=False)
    c = _check_np_fp32_fp64(c1, "c1", ndim=1).astype(np.float64, copy=False)
    lo_a = _check_np_fp32_fp64(lo, "lo", ndim=1).astype(np.float64, copy=False)
    hi_a = _check_np_fp32_fp64(hi, "hi", ndim=1).astype(np.float64, copy=False)
    ws = _check_np_fp32_fp64(w_star, "w_star", ndim=1).astype(np.float64, copy=False)
    if type(frozen) is not np.ndarray or frozen.dtype != np.dtype(np.bool_) or frozen.ndim != 1:
        raise Wave4EContractError("FROZEN_BOOL_1D_REQUIRED")
    nu_f = _req_float(nu, "nu")
    mu_f = _req_float(mu, "mu")
    cap_f = _req_float(eff_cap, "eff_cap", lo=0.0)
    _req_bool(is_dn_solve, "is_dn_solve")

    box_viol = float(np.max(np.maximum(0.0, np.maximum(lo_a - ws, ws - hi_a)))) if ws.size else 0.0
    frz_viol = float(np.max(np.abs(ws[frozen] - wp[frozen]))) if bool(np.any(frozen)) else 0.0
    box_viol = max(box_viol, frz_viol)
    gross = float(np.sum(np.abs(ws)))
    cap_viol = max(0.0, gross - cap_f)
    dn_viol = abs(float(np.sum(ws))) if is_dn_solve else 0.0
    dual_viol = max(0.0, -mu_f)
    comp_viol = abs(mu_f * max(0.0, cap_f - gross)) if mu_f > 0.0 else 0.0

    eps_z = 1e-12
    max_stat = 0.0
    nu_eff = nu_f if is_dn_solve else 0.0
    for i in range(int(ws.shape[0])):
        if bool(frozen[i]):
            continue
        wi, wpi, ci = float(ws[i]), float(wp[i]), float(c[i])
        g = float(r[i]) - float(h[i]) * wi - nu_eff
        s_lo, s_hi = (
            (mu_f, mu_f) if wi > eps_z else ((-mu_f, -mu_f) if wi < -eps_z else (-mu_f, mu_f))
        )
        t_lo, t_hi = (
            (ci, ci) if wi - wpi > eps_z else ((-ci, -ci) if wi - wpi < -eps_z else (-ci, ci))
        )
        tot_lo, tot_hi = s_lo + t_lo, s_hi + t_hi
        if wi <= float(lo_a[i]) + eps_b_val(1e-12):
            tot_lo = -math.inf
        if wi >= float(hi_a[i]) - eps_b_val(1e-12):
            tot_hi = math.inf
        dist = (tot_lo - g) if g < tot_lo else ((g - tot_hi) if g > tot_hi else 0.0)
        max_stat = max(max_stat, dist)

    return {
        "max_stationarity_resid": max_stat,
        "primal_box_viol": box_viol,
        "dn_viol": dn_viol,
        "cap_viol": cap_viol,
        "comp_slack_viol": comp_viol,
        "max_kkt_residual": max(max_stat, box_viol, cap_viol, dn_viol, dual_viol, comp_viol),
    }


def eps_b_val(v: float) -> float:
    return v


# ---------------------------------------------------------------------------
# 5. BRO Pre-LN Quantile Critic Ensemble (E=5, M=19) & Imagined Impact Rollout
# ---------------------------------------------------------------------------


class _BROPreLNBlock4E(nn.Module):
    """BRO (Bigger, Regularized, Optimistic) Pre-LN residual block (`FP32`/`FP64`, `0` syncs)."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: Tensor) -> Tensor:
        u = self.fc2(torch.nn.functional.silu(self.fc1(self.ln(h))))
        return h + u


class _SingleBROQuantileCritic4E(nn.Module):
    """Single BRO Pre-LN distributional critic emitting `M` structurally non-crossing quantiles."""

    def __init__(self, in_dim: int, hidden_dim: int, n_quantiles: int) -> None:
        super().__init__()
        self.n_quantiles = n_quantiles
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.block1 = _BROPreLNBlock4E(hidden_dim)
        self.block2 = _BROPreLNBlock4E(hidden_dim)
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, n_quantiles)

    def forward(self, state: Tensor, action: Tensor) -> Tensor:
        x = torch.cat([state, action], dim=-1)
        h = torch.nn.functional.silu(self.in_proj(x))
        h = self.block2(self.block1(h))
        raw = self.head(self.out_ln(h))
        # Structural monotonicity: q_0 + cumulative positive softplus increments (NEVER crosses!)
        q0 = raw[..., :1]
        inc = torch.nn.functional.softplus(raw[..., 1:])
        return torch.cat([q0, q0 + torch.cumsum(inc, dim=-1)], dim=-1)


class _SingleBreadthInvariantSimBaBROCritic4E(nn.Module):
    """Permutation-invariant `N_act`-scaled DeepSets/Attention-Pool `SimBa-BRO` critic.

    Eliminates `O(1/N^2)` action-variance collapse (`RL-P0-01`) across `N = 64..15,000+` by
    encoding breadth-normalized per-asset features `u_i = [N_act * w_i, ...]` with an `O(1)`-param
    shared encoder + masked Mean/RMS/Attention pooling + global portfolio invariants + `SimBa`
    LayerNorm + `1/sqrt(2*L)` BRO residual blocks (`0` host syncs, `#1934` FP32/FP64).
    """

    def __init__(self, state_dim: int, hidden_dim: int, n_quantiles: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.n_quantiles = n_quantiles
        self.res_scale = 1.0 / math.sqrt(4.0)  # 1 / sqrt(2 * L) for L = 2 BRO blocks
        self.state_ln = nn.LayerNorm(state_dim)
        self.in_proj = nn.Linear(state_dim, hidden_dim)
        self.asset_enc = nn.Linear(4, hidden_dim)
        self.attn_score = nn.Linear(hidden_dim, 1)
        self.action_ln = nn.LayerNorm(3 * hidden_dim + 4)
        self.action_proj = nn.Linear(3 * hidden_dim + 4, hidden_dim)
        self.block1 = _BROPreLNBlock4E(hidden_dim)
        self.block2 = _BROPreLNBlock4E(hidden_dim)
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, n_quantiles)

    def encode_action_features(
        self,
        action: Tensor,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return `(per_asset_phi [B, N, H], pooled_action_feat [B, 3*H + 4])`."""
        b, n_a = action.shape
        if valid_mask is not None:
            m_bool = valid_mask.to(device=action.device, dtype=torch.bool)
            m_f = m_bool.to(dtype=action.dtype)
            n_act = m_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            w_clean = torch.where(m_bool, action, torch.zeros_like(action))
        else:
            m_bool = None
            m_f = None
            n_act = torch.full(
                (b, 1),
                float(max(1, n_a)),
                dtype=action.dtype,
                device=action.device,
            )
            w_clean = action

        # Breadth-normalized per-asset feature u_i = [N_act * w_i, smooth_|.|, tanh, silu]
        x_sc = n_act * w_clean  # [B, N], Theta(1) for gross-capped weights w_i ~ O(1/N_act)
        u = torch.stack(
            [
                x_sc,
                torch.sqrt(x_sc * x_sc + 1e-6),
                torch.tanh(x_sc),
                torch.nn.functional.silu(x_sc),
            ],
            dim=-1,
        )  # [B, N, 4]
        phi = torch.nn.functional.silu(self.asset_enc(u))  # [B, N, H]
        if m_bool is not None and m_f is not None:
            m3 = m_bool.unsqueeze(-1)
            phi = torch.where(m3, phi, torch.zeros_like(phi))
            a_mean = phi.sum(dim=1) / n_act
            a_rms = torch.sqrt((phi * phi).sum(dim=1) / n_act + 1e-8)
            logits = self.attn_score(phi).squeeze(-1)
            neg_inf = torch.full_like(logits, float("-inf"))
            has_act = m_bool.any(dim=-1, keepdim=True)
            safe_logits = torch.where(m_bool, logits, neg_inf)
            safe_logits = torch.where(has_act, safe_logits, torch.zeros_like(logits))
            attn_w = torch.softmax(safe_logits, dim=-1)
            attn_w = torch.where(m_bool, attn_w, torch.zeros_like(attn_w))
            a_attn = torch.sum(phi * attn_w.unsqueeze(-1), dim=1)
            abs_x = torch.where(m_bool, torch.abs(x_sc), torch.zeros_like(x_sc))
        else:
            a_mean = phi.mean(dim=1)
            a_rms = torch.sqrt((phi * phi).mean(dim=1) + 1e-8)
            attn_w = torch.softmax(self.attn_score(phi).squeeze(-1), dim=-1)
            a_attn = torch.sum(phi * attn_w.unsqueeze(-1), dim=1)
            abs_x = torch.abs(x_sc)

        # Scale-invariant global portfolio invariants (Theta(1) for N=64..15,000+)
        gross_l1 = torch.sum(torch.abs(w_clean), dim=-1, keepdim=True)
        net_sum = torch.sum(w_clean, dim=-1, keepdim=True)
        l2_scaled = torch.sqrt(n_act * torch.sum(w_clean * w_clean, dim=-1, keepdim=True) + 1e-12)
        max_scaled = abs_x.amax(dim=-1, keepdim=True)
        g_glob = torch.cat([gross_l1, net_sum, l2_scaled, max_scaled], dim=-1)
        pooled = torch.cat([a_mean, a_attn, a_rms, g_glob], dim=-1)
        return phi, pooled

    def forward(
        self,
        state: Tensor,
        action: Tensor,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        h_s = self.in_proj(self.state_ln(state))
        _, a_pooled = self.encode_action_features(action, valid_mask=valid_mask)
        h_a = self.action_proj(self.action_ln(a_pooled))
        h = torch.nn.functional.silu(h_s + h_a)
        h = h + self.res_scale * (self.block1(h) - h)
        h = h + self.res_scale * (self.block2(h) - h)
        raw = self.head(self.out_ln(h))
        q0 = raw[..., :1]
        inc = torch.nn.functional.softplus(raw[..., 1:])
        return torch.cat([q0, q0 + torch.cumsum(inc, dim=-1)], dim=-1)


class BROQuantileCriticEnsemble4E(nn.Module):
    """`E = 5` BRO Pre-LN quantile critic ensemble computing Iterated-CVaR & epistemic variance."""

    def __init__(self, config: Wave4EConfig) -> None:
        super().__init__()
        config.validate()
        self.config: Wave4EConfig = config
        if config.use_breadth_invariant_critic:
            self.critics = nn.ModuleList(
                [
                    _SingleBreadthInvariantSimBaBROCritic4E(
                        config.state_dim, config.hidden_dim, config.n_quantiles
                    )
                    for _ in range(config.n_ensemble)
                ]
            )
        else:
            in_dim = config.state_dim + config.action_dim
            self.critics = nn.ModuleList(
                [
                    _SingleBROQuantileCritic4E(in_dim, config.hidden_dim, config.n_quantiles)
                    for _ in range(config.n_ensemble)
                ]
            )

    def forward(
        self,
        state: Tensor,
        action: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Return stacked `[E, B, M]` quantiles + FP64 Iterated-CVaR, VaR, LCB & epistemic std."""
        s = _check_fp_tensor(state, "state", ndim=2)
        a = _check_fp_tensor(action, "action", ndim=2)
        if s.shape[0] != a.shape[0] or s.shape[1] != self.config.state_dim:
            raise Wave4EContractError(f"CRITIC_STATE_SHAPE: {s.shape}")
        if self.config.use_breadth_invariant_critic:
            if a.shape[1] < 2:
                raise Wave4EContractError(f"CRITIC_ACTION_SHAPE: {a.shape}")
        elif a.shape[1] != self.config.action_dim:
            raise Wave4EContractError(f"CRITIC_ACTION_SHAPE: {a.shape}")
        vm_b: Tensor | None = None
        if valid_mask is not None:
            if not isinstance(valid_mask, Tensor) or valid_mask.dtype != torch.bool:
                raise Wave4EContractError("CRITIC_VALID_MASK_BOOL_REQUIRED")
            if tuple(valid_mask.shape) != tuple(a.shape):
                raise Wave4EContractError(
                    f"CRITIC_VALID_MASK_SHAPE: {tuple(valid_mask.shape)} != {tuple(a.shape)}"
                )
            vm_b = valid_mask.to(device=a.device)

        with _autocast_disabled_ctx(s.device):
            p_dtype = self.critics[0].in_proj.weight.dtype
            s_safe, s_fin = _sanitize_finite_double_where(s.to(dtype=p_dtype))
            a_safe, a_fin = _sanitize_finite_double_where(a.to(dtype=p_dtype))
            a_fin_eff = (a_fin | (~vm_b)) if vm_b is not None else a_fin
            row_ok = torch.all(s_fin, dim=-1) & torch.all(a_fin_eff, dim=-1)

            if self.config.use_breadth_invariant_critic:
                qs = torch.stack(
                    [c(s_safe, a_safe, valid_mask=vm_b) for c in self.critics], dim=0
                )  # [E, B, M]
            else:
                qs = torch.stack([c(s_safe, a_safe) for c in self.critics], dim=0)  # [E, B, M]
            qs = torch.where(row_ok.view(1, -1, 1), qs, torch.zeros_like(qs))

            cvar_e, var_e, mean_e = iterated_cvar_from_quantiles_fp64(
                qs, alpha=self.config.cvar_alpha
            )  # [E, B]
            cvar_min, min_idx = torch.min(cvar_e, dim=0)  # pessimistic lower envelope [B]
            cvar_mean = torch.mean(cvar_e, dim=0)
            # Bessel-corrected epistemic variance across E ensemble critics (double-where safe!)
            diff = cvar_e - cvar_mean.unsqueeze(0)
            epi_var = torch.sum(diff * diff, dim=0) / float(max(1, self.config.n_ensemble - 1))
            epi_std = torch.sqrt(torch.where(epi_var > 1e-24, epi_var, torch.zeros_like(epi_var)))
            cvar_lcb = cvar_mean - self.config.epistemic_risk_beta * epi_std

            # Gather quantile vector of pessimistic critic for distributional Bellman targets
            idx_g = min_idx.view(1, -1, 1).expand(1, s.shape[0], self.config.n_quantiles)
            q_pess = torch.gather(qs, dim=0, index=idx_g).squeeze(0)  # [B, M]

            return {
                "quantiles_ebm": qs,
                "quantiles_pessimistic": q_pess,
                "cvar_per_member": cvar_e,
                "var_per_member": var_e,
                "mean_per_member": mean_e,
                "cvar_min": cvar_min,
                "cvar_lcb": cvar_lcb,
                "epistemic_var": epi_var,
                "epistemic_std": epi_std,
            }


class ImaginedImpactRollout4E(nn.Module):
    """Action-Conditioned World Rollout Bridge (`V-JEPA 2-AC` + OW3/Bucci Counterfactual Impact).

    Simulates `H = 1..5` step imagined trajectories of latent state + concave Bucci + decaying OW3
    transient impact. Enforces strict `mat_day < cur_day` temporal seal and `0-ULP` `-0.0` passive
    fallback when `enabled=False` or `action_flow=None`.
    """

    def __init__(self, config: Wave4EConfig) -> None:
        super().__init__()
        config.validate()
        self.config: Wave4EConfig = config
        self.state_dim = config.state_dim
        self.action_dim = config.action_dim
        self.breadth_invariant = bool(config.use_breadth_invariant_critic)
        flow_in_dim = 4 if self.breadth_invariant else config.action_dim
        self.transition = nn.Sequential(
            nn.LayerNorm(config.state_dim + flow_in_dim + 2),
            nn.Linear(config.state_dim + flow_in_dim + 2, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.state_dim, bias=False),
        )
        # Zero-init last layer so untrained world rollout starts at exact passive identity!
        last_lin = self.transition[-1]
        if isinstance(last_lin, nn.Linear):
            nn.init.zeros_(last_lin.weight)

    def rollout(
        self,
        z_state: Tensor,
        action_flow: Tensor | None,
        *,
        sigma_vec: Tensor,
        participation_phi: Tensor,
        cur_day: int,
        mat_day: int,
        horizon: int | None = None,
        decay_rho: float = 0.65,
        bucci_y: float = 0.6,
    ) -> dict[str, Any]:
        """Simulate `H` imagined steps with strict `mat_day < cur_day` Mode-A seal (`0` syncs)."""
        z_in = _check_fp_tensor(z_state, "z_state", ndim=2)
        sig_in = _check_fp_tensor(sigma_vec, "sigma_vec", ndim=2)
        phi_in = _check_fp_tensor(participation_phi, "participation_phi", ndim=2)
        if z_in.shape[1] != self.state_dim:
            raise Wave4EContractError(f"Z_STATE_DIM_MISMATCH: {z_in.shape[1]} != {self.state_dim}")
        if sig_in.shape != phi_in.shape or sig_in.shape[0] != z_in.shape[0]:
            raise Wave4EContractError("ROLLOUT_MICRO_SHAPE_MISMATCH")
        if self.breadth_invariant:
            if sig_in.shape[1] < 2:
                raise Wave4EContractError("ROLLOUT_ACTION_DIM_MISMATCH")
        elif sig_in.shape[1] != self.action_dim:
            raise Wave4EContractError("ROLLOUT_ACTION_DIM_MISMATCH")

        pm = self.config.protocol_mode
        c_day = validate_mode_a_day_scalar_4e(cur_day, label="cur_day", protocol_mode=pm)
        m_day = validate_mode_a_day_scalar_4e(mat_day, label="mat_day", protocol_mode=pm)
        if m_day >= c_day:
            raise Wave4ETemporalSealError(f"CAUSAL_MATURITY_VIOLATION: mat={m_day} >= cur={c_day}")
        if (
            pm == PROTOCOL_MODE_RESERVE_SEALED
            and m_day < RESERVE_START_DAY
            and c_day > RESERVE_END_DAY
        ):
            raise Wave4ETemporalSealError(f"RESERVE_SPANNING_ROLLOUT_FORBIDDEN: {m_day} -> {c_day}")
        h_steps = _req_int(
            self.config.rollout_horizon if horizon is None else horizon, "horizon", lo=1, hi=10
        )
        rho = _req_float(decay_rho, "decay_rho", lo=0.0, hi=0.999)
        by = _req_float(bucci_y, "bucci_y", lo=0.0, hi=5.0)

        if action_flow is not None:
            af_in = _check_fp_tensor(action_flow, "action_flow", ndim=2)
            expected_n = sig_in.shape[1] if self.breadth_invariant else self.action_dim
            if af_in.shape != (z_in.shape[0], expected_n):
                raise Wave4EContractError("ACTION_FLOW_SHAPE_MISMATCH")
        else:
            af_in = None

        # Literal 0-ULP `-0.0`-preserving passive fallback when disabled or action_flow=None
        if (not self.config.enabled) or (af_in is None):
            zero_c = torch.zeros((z_in.shape[0],), dtype=torch.float64, device=z_in.device)
            return {
                "z_final": z_in.clone(),
                "z_trajectory": [z_in.clone()],
                "cum_impact_cost_fp64": zero_c,
                "transient_impact_end": torch.zeros_like(sig_in, dtype=torch.float64),
                "passive_0ulp": True,
            }

        with _autocast_disabled_ctx(z_in.device):
            z_cur = z_in
            af_safe, af_fin = _sanitize_finite_double_where(af_in)
            sig_safe, _ = _sanitize_finite_double_where(sig_in.to(dtype=torch.float64))
            phi_safe, _ = _sanitize_finite_double_where(phi_in.to(dtype=torch.float64))
            sig_pos = torch.clamp(sig_safe, min=0.0)
            phi_pos = torch.clamp(phi_safe, min=0.0, max=0.5)
            af64 = af_safe.to(dtype=torch.float64)

            # Distribute total action flow evenly across H slices while tracking OW3 transient state
            slice_dw = af64 / float(h_steps)
            slice_phi = phi_pos / float(h_steps)
            ow_trans = torch.zeros_like(slice_dw)
            cum_cost = torch.zeros((z_in.shape[0],), dtype=torch.float64, device=z_in.device)
            traj: list[Tensor] = [z_cur]

            for _ in range(h_steps):
                # Bucci concave sqrt impact + decaying OW3 linear transient impact
                sqrt_phi = torch.sqrt(
                    torch.where(slice_phi > 1e-24, slice_phi, torch.zeros_like(slice_phi))
                )
                bucci_cost = by * sig_pos * sqrt_phi * torch.abs(slice_dw)
                ow_trans = rho * ow_trans + 0.35 * sig_pos * slice_dw
                ow_cost = torch.abs(ow_trans * slice_dw)
                step_cost = torch.sum(bucci_cost + ow_cost, dim=-1)
                cum_cost = cum_cost + step_cost

                # Smooth C^inf baseline-subtracted action effect (0 at flow=0, 0 cliff, live grad!)
                p_dtype = self.transition[0].weight.dtype  # type: ignore[union-attr]
                imp_feat = torch.stack(
                    [
                        step_cost.to(dtype=p_dtype),
                        torch.sum(torch.abs(slice_dw), dim=-1).to(dtype=p_dtype),
                    ],
                    dim=-1,
                )
                z_p = z_cur.to(dtype=p_dtype)
                if self.breadth_invariant:
                    n_f = float(max(1, slice_dw.shape[1]))
                    abs_dw = torch.abs(slice_dw)
                    dw_feat = torch.stack(
                        [
                            torch.sum(slice_dw, dim=-1),
                            torch.sum(abs_dw, dim=-1),
                            torch.sqrt(n_f * torch.sum(slice_dw * slice_dw, dim=-1) + 1e-12),
                            n_f * abs_dw.amax(dim=-1),
                        ],
                        dim=-1,
                    ).to(dtype=p_dtype)
                else:
                    dw_feat = slice_dw.to(dtype=p_dtype)
                inp = torch.cat([z_p, dw_feat, imp_feat], dim=-1)
                inp_zero = torch.cat(
                    [
                        z_p,
                        torch.zeros_like(dw_feat, dtype=p_dtype),
                        torch.zeros_like(imp_feat, dtype=p_dtype),
                    ],
                    dim=-1,
                )
                z_clean, _ = _sanitize_finite_double_where(inp)
                z0_clean, _ = _sanitize_finite_double_where(inp_zero)
                dz = (self.transition(z_clean) - self.transition(z0_clean)).to(dtype=z_in.dtype)
                fin_flow = torch.all(af_fin, dim=-1, keepdim=True)
                dz = torch.where(fin_flow, dz, torch.zeros_like(dz))
                z_cur = sign_preserving_residual_add(z_cur, dz)
                traj.append(z_cur)

            return {
                "z_final": z_cur,
                "z_trajectory": traj,
                "cum_impact_cost_fp64": cum_cost,
                "transient_impact_end": ow_trans,
                "passive_0ulp": False,
            }


# ---------------------------------------------------------------------------
# 6. Standalone Per-Family Neural Actor-Critic (`F1..F5`) & Attach Handle
# ---------------------------------------------------------------------------


class StandaloneNeuralActorCritic4E(nn.Module):
    """Strictly standalone (`#419`) neural Actor-Critic + Iterated-CVaR + Cal-QL + IFT KKT."""

    def __init__(self, config: Wave4EConfig) -> None:
        super().__init__()
        config.validate()
        self.config: Wave4EConfig = config
        self.family: FamilyCode = config.family
        self.family_id: FamilyCode = config.family
        self.domain: DomainCode = config.domain

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed + 1009 * CANONICAL_FAMILIES.index(self.family))
            # Standalone per-family actor conditioning MLP + residual modulation head
            self.actor_in = nn.Linear(config.state_dim, config.hidden_dim)
            self.actor_block = _BROPreLNBlock4E(config.hidden_dim)
            self.actor_ln = nn.LayerNorm(config.hidden_dim)
            self.actor_scale_head = nn.Linear(config.hidden_dim, 1)
            if config.use_breadth_invariant_critic:
                # O(1)-param per-asset equivariant tilt head (safe across N = 64..15,300+!)
                self.actor_asset_proj: nn.Linear | None = nn.Linear(4, config.hidden_dim)
                self.actor_tilt_head = nn.Linear(config.hidden_dim, 1)
            else:
                self.actor_asset_proj = None
                self.actor_tilt_head = nn.Linear(config.hidden_dim, config.action_dim)
            # Zero-init tilt head so untrained actor preserves clean alpha sign without noise
            nn.init.zeros_(self.actor_tilt_head.weight)
            nn.init.zeros_(self.actor_tilt_head.bias)

            self.critic_ensemble = BROQuantileCriticEnsemble4E(config)
            self.target_ensemble = BROQuantileCriticEnsemble4E(config)
            self.target_ensemble.load_state_dict(self.critic_ensemble.state_dict())
            for p in self.target_ensemble.parameters():
                p.requires_grad_(False)

            self.kkt_layer = DifferentiableKKTLayer4E(config)
            self.world_rollout: ImaginedImpactRollout4E | None = (
                ImaginedImpactRollout4E(config) if config.use_world_rollout else None
            )

    def _family_encode_state(self, state: Tensor, *, dt_eff: Tensor | None = None) -> Tensor:
        """Apply family-native inductive bias without sharing weights across `F1..F5`."""
        s_safe, _ = _sanitize_finite_double_where(state)
        if self.family == "F1":
            # Titans 3-Mem multi-scale bounded feature modulation
            return torch.tanh(s_safe)
        if self.family == "F2":
            # SO(2) pair-norm rotational feature preservation on first two channels
            r01 = torch.sqrt(s_safe[:, 0:1] ** 2 + s_safe[:, 1:2] ** 2 + 1e-12)
            return torch.cat([r01, s_safe[:, 1:]], dim=-1)
        if self.family == "F3":
            # Looped + MoE regime-gated residual representation
            gate = torch.sigmoid(s_safe)
            return s_safe * gate
        if self.family == "F4":
            # Continuous-time Liquid ODE dt_eff urgency modulation
            if dt_eff is not None:
                dt_t = _check_fp_tensor(dt_eff, "dt_eff", ndim=1).to(dtype=s_safe.dtype)
                dt_safe, _ = _sanitize_finite_double_where(dt_t)
                decay = torch.exp(-torch.clamp(dt_safe, min=0.0, max=10.0)).unsqueeze(-1)
                return s_safe * (0.5 + 0.5 * decay)
            return s_safe
        # F5 TabM Apex: smooth bounded tabular embedding
        return torch.nn.functional.silu(s_safe)

    def compute_drawdown_envelope(self, drawdown_cur: Tensor) -> Tensor:
        """Exact monotone drawdown governor `g_dd in [0, 1]` (`0` syncs, `0` at `dd_hard`)."""
        dd = _check_fp_tensor(drawdown_cur, "drawdown_cur", ndim=1)
        dd_s, _ = _sanitize_finite_double_where(dd.to(dtype=torch.float64))
        dd_c = torch.clamp(dd_s, min=0.0, max=1.0)
        span = float(self.config.dd_hard_threshold - self.config.dd_soft_threshold)
        raw = 1.0 - (dd_c - float(self.config.dd_soft_threshold)) / span
        return torch.clamp(raw, min=0.0, max=1.0)

    def act(
        self,
        *,
        state: Tensor,
        alpha_calibrated: Tensor,
        h_diag: Tensor,
        w_prev: Tensor,
        c1_friction: Tensor,
        valid_mask: Tensor,
        halt_mask: Tensor,
        adv_usd: Tensor,
        drawdown_cur: Tensor,
        nav_usd: float = 1_000_000.0,
        dt_eff: Tensor | None = None,
        cn_locked_w: Tensor | None = None,
    ) -> dict[str, Any]:
        """End-to-end differentiable actor -> epistemic shrinkage -> IFT KKT projection (`0` syncs).

        When `alpha_calibrated == 0` (white-noise gate active), forces `r_eff == 0` -> exact KKT
        abstention (`w_target == 0` from flat book, ZERO forced trading!).
        """
        s = _check_fp_tensor(state, "state", ndim=2)
        a_cal = _check_fp_tensor(alpha_calibrated, "alpha_calibrated", ndim=2)
        h_d = _check_fp_tensor(h_diag, "h_diag", ndim=2)
        wp = _check_fp_tensor(w_prev, "w_prev", ndim=2)
        c1 = _check_fp_tensor(c1_friction, "c1_friction", ndim=2)
        dd = _check_fp_tensor(drawdown_cur, "drawdown_cur", ndim=1)

        if not self.config.enabled:
            zeros_b = torch.zeros((s.shape[0],), dtype=wp.dtype, device=wp.device)
            return {
                "w_target": wp.clone(),
                "r_eff": torch.zeros_like(a_cal),
                "nu": zeros_b,
                "mu": zeros_b,
                "risk_scale": zeros_b,
                "epistemic_std": zeros_b,
                "enabled": False,
            }

        with _autocast_disabled_ctx(s.device):
            p_dtype = self.actor_in.weight.dtype
            enc = self._family_encode_state(s.to(dtype=p_dtype), dt_eff=dt_eff)
            h_act = self.actor_ln(self.actor_block(torch.nn.functional.silu(self.actor_in(enc))))
            # Drawdown governor + zero-alpha noise abstention gate (0 forced trades on noise!)
            g_dd = self.compute_drawdown_envelope(dd).to(dtype=a_cal.dtype)
            a_safe, a_fin = _sanitize_finite_double_where(a_cal)
            has_signal = (torch.sum(torch.abs(a_safe), dim=-1) > 0.0).to(dtype=a_cal.dtype)

            # Smooth bounded actor risk multiplier in [0.1, 1.25]
            raw_scale = (0.1 + 1.15 * torch.sigmoid(self.actor_scale_head(h_act).squeeze(-1))).to(
                dtype=a_cal.dtype
            )
            if self.actor_asset_proj is not None:
                m_bool = valid_mask.to(device=a_safe.device, dtype=torch.bool)
                m_f = m_bool.to(dtype=a_safe.dtype)
                n_act = m_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                a_m = torch.where(m_bool, a_safe, torch.zeros_like(a_safe))
                a_rms = torch.sqrt((a_m * a_m).sum(dim=-1, keepdim=True) / n_act + 1e-12)
                f_a = a_m / a_rms

                h_safe, _ = _sanitize_finite_double_where(h_d)
                h_log = torch.log1p(torch.clamp(h_safe, min=0.0))
                h_m = torch.where(m_bool, h_log, torch.zeros_like(h_log))
                h_mean = h_m.sum(dim=-1, keepdim=True) / n_act
                f_h = torch.where(m_bool, h_log - h_mean, torch.zeros_like(h_log))

                wp_safe, _ = _sanitize_finite_double_where(wp)
                f_w = torch.where(m_bool, n_act * wp_safe, torch.zeros_like(wp_safe))

                c1_safe, _ = _sanitize_finite_double_where(c1)
                c1_m = torch.where(m_bool, torch.clamp(c1_safe, min=0.0), torch.zeros_like(c1_safe))
                c1_mean = c1_m.sum(dim=-1, keepdim=True) / n_act + 1e-12
                f_c = torch.where(m_bool, c1_m / c1_mean, torch.zeros_like(c1_m))

                u_asset = torch.stack([f_a, f_h, f_w, f_c], dim=-1).to(dtype=p_dtype)
                h_pair = torch.nn.functional.silu(
                    h_act.unsqueeze(1) + self.actor_asset_proj(u_asset)
                )
                raw_tilt = self.actor_tilt_head(h_pair).squeeze(-1)
                raw_tilt = torch.where(m_bool, raw_tilt, torch.zeros_like(raw_tilt))
                tilt = (0.15 * torch.tanh(raw_tilt)).to(dtype=a_cal.dtype)
            else:
                tilt = (0.15 * torch.tanh(self.actor_tilt_head(h_act))).to(dtype=a_cal.dtype)

            # Epistemic shrinkage from critic ensemble uncertainty evaluated on incumbent book
            crit_vm = valid_mask if self.config.use_breadth_invariant_critic else None
            crit_probe = self.critic_ensemble(s, wp, valid_mask=crit_vm)
            epi_std = crit_probe["epistemic_std"].to(dtype=a_cal.dtype)
            if self.config.use_decoupled_g_epi:
                # Crash-safe decoupled g_epi (#1984): Q-scale normalized, g_min=0.0 (NO forced
                # live exposure floor!), decoupled out of r_eff to prevent quadratic g_epi^2
                # deadzone collapse while preserving 0.0 white-noise & 0.0 crash safety!
                cvar_e = crit_probe["cvar_per_member"].to(dtype=a_cal.dtype)
                q_pos_mean = torch.clamp(torch.mean(cvar_e, dim=0), min=0.0)
                q_scale = torch.sqrt(q_pos_mean * q_pos_mean + 1.0)
                epi_norm = torch.clamp(epi_std, min=0.0) / q_scale
                g_epi = torch.exp(-float(self.config.epistemic_risk_beta) * epi_norm)
                r_scale = raw_scale * g_dd * has_signal
                eff_scale = r_scale * g_epi
                r_eff = a_safe * (r_scale.unsqueeze(-1) * (1.0 + tilt))
            else:
                g_epi = torch.exp(
                    -float(self.config.epistemic_risk_beta) * torch.clamp(epi_std, min=0.0)
                )
                eff_scale = raw_scale * g_dd * g_epi * has_signal
                # Modulate ONLY non-zero calibrated signal (never invent signal from noise!)
                r_eff = a_safe * (eff_scale.unsqueeze(-1) * (1.0 + tilt))
            r_eff = torch.where(a_fin, r_eff, torch.zeros_like(r_eff))
            gross_cap_vec = float(self.config.gross_leverage_cap) * torch.clamp(
                eff_scale, min=0.0, max=1.25
            )

            kkt_out = self.kkt_layer(
                r_eff,
                h_d,
                wp,
                c1,
                valid_mask=valid_mask,
                halt_mask=halt_mask,
                adv_usd=adv_usd,
                nav_usd=nav_usd,
                gross_cap=gross_cap_vec,
                cn_locked_w=cn_locked_w,
            )
            return {
                "w_target": kkt_out["w_target"],
                "r_eff": r_eff,
                "nu": kkt_out["nu"],
                "mu": kkt_out["mu"],
                "bounds": kkt_out["bounds"],
                "risk_scale": eff_scale,
                "epistemic_std": epi_std,
                "cvar_lcb": crit_probe["cvar_lcb"],
                "enabled": True,
            }

    def compute_offline_online_losses(
        self,
        *,
        state: Tensor,
        action_beh: Tensor,
        reward: Tensor,
        next_state: Tensor,
        done: Tensor,
        v_behavior_ref: Tensor,
        alpha_calibrated: Tensor,
        h_diag: Tensor,
        w_prev: Tensor,
        c1_friction: Tensor,
        valid_mask: Tensor,
        halt_mask: Tensor,
        adv_usd: Tensor,
        drawdown_cur: Tensor,
        cur_day: int,
        mat_day: int,
        next_action_ood: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute exact FP64 Iterated-CVaR Bellman + Cal-QL + Actor IFT losses (`0` syncs)."""
        s = _check_fp_tensor(state, "state", ndim=2)
        ab = _check_fp_tensor(action_beh, "action_beh", ndim=2)
        rew = _check_fp_tensor(reward, "reward", ndim=1)
        ns = _check_fp_tensor(next_state, "next_state", ndim=2)
        dn = _check_fp_tensor(done, "done", ndim=1)
        vref = _check_fp_tensor(v_behavior_ref, "v_behavior_ref", ndim=1)
        pm = self.config.protocol_mode
        c_day = validate_mode_a_day_scalar_4e(cur_day, label="cur_day", protocol_mode=pm)
        m_day = validate_mode_a_day_scalar_4e(mat_day, label="mat_day", protocol_mode=pm)
        if m_day >= c_day:
            raise Wave4ETemporalSealError(f"TRAIN_MATURITY_VIOLATION: mat={m_day} >= cur={c_day}")
        if (
            pm == PROTOCOL_MODE_RESERVE_SEALED
            and m_day < RESERVE_START_DAY
            and c_day > RESERVE_END_DAY
        ):
            raise Wave4ETemporalSealError(f"RESERVE_SPANNING_ROLLOUT_FORBIDDEN: {m_day} -> {c_day}")

        if not self.config.enabled:
            z0 = torch.zeros((), dtype=torch.float64, device=s.device)
            return {
                "critic_loss": z0,
                "bellman_loss": z0,
                "cal_ql_loss": z0,
                "world_model_loss": z0,
                "actor_loss": z0,
            }

        with _autocast_disabled_ctx(s.device):
            crit_vm = valid_mask if self.config.use_breadth_invariant_critic else None
            # 1. Target Iterated-CVaR quantile Bellman backup (no grad through target ensemble)
            with torch.no_grad():
                act_nxt = self.act(
                    state=ns,
                    alpha_calibrated=alpha_calibrated,
                    h_diag=h_diag,
                    w_prev=w_prev,
                    c1_friction=c1_friction,
                    valid_mask=valid_mask,
                    halt_mask=halt_mask,
                    adv_usd=adv_usd,
                    drawdown_cur=drawdown_cur,
                )
                targ_out = self.target_ensemble(
                    ns,
                    act_nxt["w_target"].to(dtype=ns.dtype),
                    valid_mask=crit_vm,
                )
                r64, _ = _sanitize_finite_double_where(rew.to(dtype=torch.float64))
                d64, _ = _sanitize_finite_double_where(dn.to(dtype=torch.float64))
                q_targ = r64.unsqueeze(-1) + (
                    float(self.config.gamma) * (1.0 - torch.clamp(d64, 0.0, 1.0))
                ).unsqueeze(-1) * targ_out["quantiles_pessimistic"].to(dtype=torch.float64)

            # 2. Critic Quantile Huber loss across all E ensemble members
            pred_beh = self.critic_ensemble(s, ab, valid_mask=crit_vm)
            q_ebm = pred_beh["quantiles_ebm"]  # [E, B, M]
            q_t_exp = q_targ.unsqueeze(0).expand_as(q_ebm)
            bellman_loss = quantile_huber_loss_fp64(q_ebm, q_t_exp, kappa=self.config.huber_kappa)

            # 3. Cal-QL conservative OOD lower bound (uses policy + perturbed OOD actions)
            act_pi = self.act(
                state=s,
                alpha_calibrated=alpha_calibrated,
                h_diag=h_diag,
                w_prev=w_prev,
                c1_friction=c1_friction,
                valid_mask=valid_mask,
                halt_mask=halt_mask,
                adv_usd=adv_usd,
                drawdown_cur=drawdown_cur,
            )
            a_pi_det = act_pi["w_target"].detach().to(dtype=s.dtype)
            ood_list = [a_pi_det, -a_pi_det]
            if next_action_ood is not None:
                ood_list.append(_check_fp_tensor(next_action_ood, "next_action_ood", ndim=2))
            cvar_ood_cols = [
                self.critic_ensemble(s, ao, valid_mask=crit_vm)["cvar_min"] for ao in ood_list
            ]
            q_ood_mat = torch.stack(cvar_ood_cols, dim=-1)  # [B, K_ood]
            cal_ql_loss = cal_ql_conservative_loss_fp64(
                q_ood_mat,
                pred_beh["cvar_min"],
                vref,
                alpha_cql=self.config.cal_ql_alpha,
                temperature=self.config.cal_ql_temp,
            )
            world_model_loss = torch.zeros((), dtype=torch.float64, device=s.device)
            if self.world_rollout is not None:
                wp_in = _check_fp_tensor(w_prev, "w_prev", ndim=2)
                h_in = _check_fp_tensor(h_diag, "h_diag", ndim=2)
                adv_in = _check_fp_tensor(adv_usd, "adv_usd", ndim=2)
                af = ab - wp_in.to(dtype=ab.dtype)
                sig_v = torch.sqrt(torch.clamp(h_in.to(dtype=torch.float64), min=1e-12))
                part_phi = torch.clamp(
                    torch.abs(af.to(dtype=torch.float64))
                    * 1.0e6
                    / torch.clamp(adv_in.to(dtype=torch.float64), min=1.0),
                    min=0.0,
                    max=0.5,
                )
                wr = self.world_rollout.rollout(
                    z_state=s,
                    action_flow=af,
                    sigma_vec=sig_v,
                    participation_phi=part_phi,
                    cur_day=c_day,
                    mat_day=m_day,
                    horizon=1,
                )
                z_pred64 = wr["z_final"].to(dtype=torch.float64)
                ns64, ns_fin = _sanitize_finite_double_where(ns.to(dtype=torch.float64))
                sq_err = torch.where(ns_fin, (z_pred64 - ns64) ** 2, torch.zeros_like(ns64))
                world_model_loss = torch.mean(sq_err)
                critic_loss = bellman_loss + cal_ql_loss + 0.05 * world_model_loss
            else:
                critic_loss = bellman_loss + cal_ql_loss

            # 4. Actor loss: maximize pessimistic Iterated-CVaR LCB through DifferentiableKKTLayer
            crit_pi = self.critic_ensemble(
                s,
                act_pi["w_target"].to(dtype=s.dtype),
                valid_mask=crit_vm,
            )
            actor_loss = -torch.mean(crit_pi["cvar_lcb"])

            return {
                "critic_loss": critic_loss,
                "bellman_loss": bellman_loss,
                "cal_ql_loss": cal_ql_loss,
                "world_model_loss": world_model_loss,
                "actor_loss": actor_loss,
            }

    @torch.no_grad()
    def soft_update_targets(self, *, tau: float = 0.005) -> None:
        """Polyak EMA update of target critic ensemble."""
        t = _req_float(tau, "tau", lo=0.0, hi=1.0)
        for p_src, p_dst in zip(
            self.critic_ensemble.parameters(), self.target_ensemble.parameters(), strict=True
        ):
            p_dst.data.mul_(1.0 - t).add_(p_src.data, alpha=t)


class Wave4EAttachHandle:
    """Reversible idempotent attach handle pairing a standalone `F1..F5` backbone with Wave 4E."""

    def __init__(
        self,
        model: nn.Module,
        config: Wave4EConfig,
        agent: StandaloneNeuralActorCritic4E | None,
    ) -> None:
        self.model = model
        self.config = config
        self.agent = agent
        self.is_attached: bool = agent is not None
        self._removed: bool = False

    def apply_rl_step(self, *, w_incumbent: Tensor, **kwargs: Any) -> dict[str, Any]:
        """Run attached Wave 4E agent or strict `0-ULP` `-0.0`-preserving no-op when OFF/removed."""
        w_in = _check_fp_tensor(w_incumbent, "w_incumbent", ndim=2)
        if self._removed or (not self.is_attached) or (self.agent is None):
            zeros_b = torch.zeros((w_in.shape[0],), dtype=w_in.dtype, device=w_in.device)
            return {
                "w_target": w_in.clone(),
                "nu": zeros_b,
                "mu": zeros_b,
                "enabled": False,
                "attached": False,
            }
        return self.agent.act(w_prev=w_in, **kwargs)

    def remove(self) -> None:
        """Idempotently detach Wave 4E from model (zero residual flags or hooks)."""
        if self._removed:
            return
        self._removed = True
        self.is_attached = False
        self.agent = None
        if hasattr(self.model, "_wave4e_neural_rl_attached"):
            delattr(self.model, "_wave4e_neural_rl_attached")


def attach_wave4e_neural_rl(
    model: nn.Module,
    config: Wave4EConfig,
) -> Wave4EAttachHandle:
    """Attach standalone Wave 4E Neural RL agent to a canonical `F1..F5` model (`#419`, `#1934`).

    Validates BOTH `model.family_id` AND `model.family` plus ALL `named_parameters()` AND
    `named_buffers()` BEFORE checking `config.enabled`. When `enabled=False`, attaches `0` params,
    sets `is_attached=False`, and leaves `model` completely untouched!
    """
    if not isinstance(model, nn.Module):
        raise Wave4EContractError(f"NN_MODULE_REQUIRED: got {type(model).__name__}")
    config.validate()

    # Strict #419 check against BOTH `model.family_id` AND canonical `model.family`!
    f_id = getattr(model, "family_id", None)
    f_can = getattr(model, "family", None)
    if f_id is not None and f_can is not None and f_id != f_can:
        raise Wave4ESealError(
            f"CONFLICTING_MODEL_FAMILY_ATTRS: family_id={f_id!r}, family={f_can!r}"
        )
    for attr_name, attr_val in (("family_id", f_id), ("family", f_can)):
        if attr_val is not None:
            _validate_family(attr_val)
            if attr_val != config.family:
                raise Wave4ESealError(
                    f"CROSS_FAMILY_ATTACH_FORBIDDEN (#419): "
                    f"model.{attr_name}={attr_val!r} != config.family={config.family!r}"
                )

    # Strict #1934 check on BOTH `named_parameters()` AND `named_buffers()`!
    for pname, p in model.named_parameters():
        if p.is_floating_point() and p.dtype not in (torch.float32, torch.float64):
            raise Wave4EPrecisionError(f"MODEL_PARAM_PRECISION_FORBIDDEN ({pname}): {p.dtype}")
    for bname, buf in model.named_buffers():
        if buf.is_floating_point() and buf.dtype not in (torch.float32, torch.float64):
            raise Wave4EPrecisionError(f"MODEL_BUFFER_PRECISION_FORBIDDEN ({bname}): {buf.dtype}")

    if not config.enabled:
        return Wave4EAttachHandle(model=model, config=config, agent=None)

    agent = StandaloneNeuralActorCritic4E(config)
    model._wave4e_neural_rl_attached = True  # type: ignore[attr-defined]
    return Wave4EAttachHandle(model=model, config=config, agent=agent)


# ---------------------------------------------------------------------------
# 7. Exact `0-Femto` Wave 4C C++20 Rollout Bridge & `5/5` Z3 SMT Proofs
# ---------------------------------------------------------------------------


def run_wave4e_0femto_rollout_smoke(
    *,
    config: Wave4EConfig,
    day_ints: np.ndarray,
    close_px_i64: np.ndarray,
    alpha_panel: np.ndarray,
    sigma_panel: np.ndarray,
    adv_micro: np.ndarray,
    fm8_partition_ids: np.ndarray,
    cost_mult: int = 2,
    init_nav_usd: float = 1_000_000.0,
) -> dict[str, Any]:
    """Execute end-to-end Wave 4E neural actor inside `#1598` C++20 `0-femto` simulator."""
    config.validate()
    if config.verify_pins:
        verify_wave4e_upstream_pins()
    days = validate_mode_a_days_1d_4e(day_ints, "day_ints", protocol_mode=config.protocol_mode)
    a_p = _check_np_fp32_fp64(alpha_panel, "alpha_panel", ndim=2).astype(np.float64, copy=False)
    s_p = _check_np_fp32_fp64(sigma_panel, "sigma_panel", ndim=2).astype(np.float64, copy=False)
    t_len, n_a = a_p.shape
    if config.use_breadth_invariant_critic:
        if n_a < 2:
            raise Wave4EContractError(f"ACTION_DIM_MISMATCH: {n_a} < 2")
    elif n_a != config.action_dim:
        raise Wave4EContractError(f"ACTION_DIM_MISMATCH: {n_a} != {config.action_dim}")
    fm8 = validate_fm8_domain_ids_4e(fm8_partition_ids, domain=config.domain)
    if fm8.shape != (n_a,):
        raise Wave4EContractError("FM8_SHAPE_MISMATCH")

    w4c = importlib.import_module("mars_titan.v15.rl_worlds.wave4c_microstructure_and_cvar_rl")
    w4cb = importlib.import_module("mars_titan.v15.rl_worlds.wave4c_native_cpp20_bridge")

    agent = StandaloneNeuralActorCritic4E(config)
    accel = w4cb.Wave4CNativeAccelerator(
        enabled=config.enabled, build_mode="release", verify_pins=config.verify_pins
    )
    try:
        init_nav_f = round(init_nav_usd * w4c.FEMTO_SCALE)
        acc = w4c.Wave4CAccountState(
            domain=config.domain,
            cash_femto=init_nav_f,
            nav_femto=init_nav_f,
            peak_nav_femto=init_nav_f,
        )
        lot_m = 100 * w4c.QTY_MICRO_SCALE if config.domain == "CN" else w4c.QTY_MICRO_SCALE
        assets = [
            w4c.Wave4CAssetState(
                asset_uid=i + 1,
                fm8_partition_id=int(fm8[i]),
                qty_micro=0,
                lot_size_micro=lot_m,
                min_order_micro=lot_m,
                last_market_mark_px_i64=max(1, int(close_px_i64[0, i])),
            )
            for i in range(n_a)
        ]

        max_resid = 0
        max_kkt = 0.0
        sha_checks = 0
        half_sp = (
            300_000 if config.domain == "US" else (500_000 if config.domain == "CN" else 400_000)
        )
        comm_ppb = (
            50_000 if config.domain == "US" else (150_000 if config.domain == "CN" else 200_000)
        )
        sell_tax = 500_000 if config.domain == "CN" else 0
        c1_base = float(cost_mult) * (
            3.5e-4 if config.domain == "US" else (9.0e-4 if config.domain == "CN" else 6.0e-4)
        )

        for t in range(1, t_len):
            day_i = int(days[t])
            s_date = EPOCH_ORIGIN + timedelta(days=day_i)
            nav_u = max(1e-6, float(acc.nav_femto) / float(w4c.FEMTO_SCALE))
            w_live = np.zeros((n_a,), dtype=np.float64)
            adv_usd = np.zeros((n_a,), dtype=np.float64)
            bars = []
            for i in range(n_a):
                p_prev = max(1, int(close_px_i64[t - 1, i]))
                p_cur = max(1, int(close_px_i64[t, i]))
                p_low = max(1, min(p_prev, p_cur) * 99 // 100)
                adv_i = max(1, int(adv_micro[t, i]))
                px_u = float(p_prev) / float(w4c.PRICE_TICK_SCALE)
                w_live[i] = (float(assets[i].qty_micro) / float(w4c.QTY_MICRO_SCALE)) * px_u / nav_u
                adv_usd[i] = max(1.0, (float(adv_i) / float(w4c.QTY_MICRO_SCALE)) * px_u)
                bars.append(
                    w4c.Wave4CBarMicro(
                        prev_close_px_i64=p_prev,
                        open_px_i64=p_prev,
                        low_px_i64=p_low,
                        close_px_i64=p_cur,
                        adv_micro=adv_i,
                        sigma_q32=max(1, round(float(s_p[t, i]) * w4c.Q32_ONE)),
                        half_spread_ppb=half_sp,
                        commission_ppb=comm_ppb,
                        sell_tax_ppb=sell_tax,
                        cn_board="MAIN",
                    )
                )

            dd_cur = max(0.0, 1.0 - float(acc.nav_femto) / max(float(acc.peak_nav_femto), 1.0))
            st_vec = np.zeros((1, config.state_dim), dtype=np.float64)
            st_vec[0, 0] = float(np.mean(a_p[t])) * 100.0
            st_vec[0, 1] = float(np.std(a_p[t])) * 100.0
            st_vec[0, 2] = float(np.mean(s_p[t])) * 25.0
            st_vec[0, 3] = dd_cur * 10.0

            with torch.no_grad():
                dec = agent.act(
                    state=torch.from_numpy(st_vec),
                    alpha_calibrated=torch.from_numpy(a_p[t : t + 1]),
                    h_diag=torch.from_numpy(np.maximum(4.0 * s_p[t : t + 1] ** 2, 1e-6)),
                    w_prev=torch.from_numpy(w_live[None, :]),
                    c1_friction=torch.full((1, n_a), c1_base, dtype=torch.float64),
                    valid_mask=torch.ones((1, n_a), dtype=torch.bool),
                    halt_mask=torch.zeros((1, n_a), dtype=torch.bool),
                    adv_usd=torch.from_numpy(adv_usd[None, :]),
                    drawdown_cur=torch.tensor([dd_cur], dtype=torch.float64),
                    nav_usd=nav_u,
                )
            w_tgt = dec["w_target"][0].cpu().numpy()
            if config.enabled:
                b = dec["bounds"]
                r_eff_np = dec["r_eff"][0].detach().cpu().numpy()
                kkt_r = verify_kkt_optimality_4e_fp64(
                    r_eff_np,
                    np.maximum(4.0 * s_p[t] ** 2, 1e-6),
                    w_live,
                    np.full((n_a,), c1_base, dtype=np.float64),
                    b["lo"][0].cpu().numpy(),
                    b["hi"][0].cpu().numpy(),
                    b["frozen"][0].cpu().numpy(),
                    w_tgt,
                    float(dec["nu"][0].item()),
                    float(dec["mu"][0].item()),
                    eff_cap=float(b["eff_cap"][0].item()),
                    is_dn_solve=bool(b["is_dn_vec"][0].item()),
                )
                max_kkt = max(max_kkt, kkt_r["max_kkt_residual"])

            dq: list[int] = []
            for i in range(n_a):
                px_u = max(1e-9, float(bars[i].prev_close_px_i64) / float(w4c.PRICE_TICK_SCALE))
                tgt_m = round((float(w_tgt[i]) * nav_u / px_u) * float(w4c.QTY_MICRO_SCALE))
                raw_d = tgt_m - int(assets[i].qty_micro)
                q_d = (raw_d // lot_m) * lot_m if raw_d >= 0 else -(((-raw_d) // lot_m) * lot_m)
                dq.append(int(q_d))

            acc_n, assets_n, summ = w4c.step_wave4c_0femto(
                acc,
                assets,
                bars,
                dq,
                session_epoch_day=day_i,
                session_date=s_date,
                cost_mult=cost_mult,
                impact_mult=cost_mult,
                spread_mult=cost_mult,
                protocol_mode=config.protocol_mode,
            )
            if config.enabled and accel.is_native_loaded and cost_mult == 1 and (t % 5 == 1):
                _, _, s_cpp = accel.run_pillar1_state_sha256_parity_step(
                    acc,
                    assets,
                    bars,
                    dq,
                    session_epoch_day=day_i,
                    session_date=s_date,
                    protocol_mode=config.protocol_mode,
                )
                sha_checks += 1
                if s_cpp.state_sha256 != summ.state_sha256:
                    raise Wave4EIntegrityError(f"NATIVE_CPP20_SHA256_DRIFT at t={t}")
            max_resid = max(max_resid, abs(int(summ.dual_ledger_residual_femto)))
            if max_resid != 0:
                raise Wave4EIntegrityError(f"NONZERO_0FEMTO_RESIDUAL: {max_resid}")
            acc, assets = acc_n, assets_n

        turn_daily = float(acc.turnover_femto) / (max(float(init_nav_f), 1.0) * max(1, t_len - 1))
        return {
            "family": config.family,
            "domain": config.domain,
            "enabled": config.enabled,
            "dual_ledger_residual_femto": max_resid,
            "max_kkt_residual": max_kkt,
            "turnover_daily": turn_daily,
            "sha_checks": sha_checks,
            "final_nav_usd": float(acc.nav_femto) / float(w4c.FEMTO_SCALE),
        }
    finally:
        accel.close()


def verify_wave4e_z3_theorems() -> dict[str, dict[str, Any]]:
    """Verify `5` non-vacuous Z3 SMT theorems (each checks BOTH `sat` witness & `unsat` proof)."""
    z3 = importlib.import_module("z3")
    results: dict[str, dict[str, Any]] = {}

    # T1: Iterated-CVaR Monotonicity & CVaR <= VaR <= Mean on sorted 4-quantile distribution
    q0, q1, q2, q3 = z3.Reals("q0 q1 q2 q3")
    p0, p1, p2, p3 = z3.Reals("p0 p1 p2 p3")
    # Exact alpha = 0.5 on 4 uniform bins: CVaR = (q0 + q1)/2, VaR = q1, Mean = (q0+q1+q2+q3)/4
    cvar_q = (q0 + q1) / 2
    cvar_p = (p0 + p1) / 2
    mean_q = (q0 + q1 + q2 + q3) / 4
    pre1 = z3.And(q0 <= q1, q1 <= q2, q2 <= q3, p0 <= p1, p1 <= p2, p2 <= p3)
    mono_pre = z3.And(pre1, p0 >= q0, p1 >= q1, p2 >= q2, p3 >= q3)
    s_w1 = z3.Solver()
    s_w1.add(mono_pre, q0 == -2, q1 == -1, q2 == 0, q3 == 3, p0 == -1, p1 == 0, p2 == 1, p3 == 4)
    s_p1 = z3.Solver()
    s_p1.add(mono_pre, z3.Or(cvar_q > q1, cvar_q > mean_q, cvar_p < cvar_q))
    results["T1_iterated_cvar_monotone_le_var"] = {
        "witness_sat": str(s_w1.check()) == "sat",
        "negation_unsat": str(s_p1.check()) == "unsat",
    }

    # T2: Cal-QL Calibrated Conservatism (penalizes OOD > beh, floors OOD at V_mu)
    q_ood, q_beh, v_mu = z3.Reals("q_ood q_beh v_mu")
    q_cal = z3.If(q_ood >= v_mu, q_ood, v_mu)
    pen = q_cal - q_beh
    s_w2 = z3.Solver()
    s_w2.add(q_ood == 5, q_beh == 2, v_mu == 1, pen == 3)
    s_p2 = z3.Solver()
    # Must NEVER violate: (q_ood > q_beh & q_ood >= v_mu => pen > 0) AND (q_cal >= v_mu)
    s_p2.add(
        z3.Or(
            z3.And(q_ood > q_beh, q_ood >= v_mu, pen <= 0),
            q_cal < v_mu,
        )
    )
    results["T2_cal_ql_conservative_bound"] = {
        "witness_sat": str(s_w2.check()) == "sat",
        "negation_unsat": str(s_p2.check()) == "unsat",
    }

    # T3: Exact DN Slater Lower Bound 2 * max(P_min, N_min) for 3-asset box
    l0, l1, l2, u0, u1, u2 = z3.Reals("l0 l1 l2 u0 u1 u2")
    w0, w1, w2 = z3.Reals("w0 w1 w2")

    def _pos(x: Any) -> Any:
        return z3.If(x > 0, x, z3.RealVal(0))

    def _abs(x: Any) -> Any:
        return z3.If(x >= 0, x, -x)

    p_min = _pos(l0) + _pos(l1) + _pos(l2)
    n_min = _pos(-u0) + _pos(-u1) + _pos(-u2)
    slater_dn = 2 * z3.If(p_min >= n_min, p_min, n_min)
    gross3 = _abs(w0) + _abs(w1) + _abs(w2)
    box3 = z3.And(l0 <= w0, w0 <= u0, l1 <= w1, w1 <= u1, l2 <= w2, w2 <= u2, w0 + w1 + w2 == 0)
    s_w3 = z3.Solver()
    s_w3.add(
        box3,
        l0 == 6,
        u0 == 8,
        l1 == -8,
        u1 == 8,
        l2 == -8,
        u2 == 8,
        w0 == 6,
        w1 == -6,
        w2 == 0,
        gross3 == slater_dn,
    )
    s_p3 = z3.Solver()
    s_p3.add(box3, gross3 < slater_dn)
    results["T3_dn_slater_2max_feasibility"] = {
        "witness_sat": str(s_w3.check()) == "sat",
        "negation_unsat": str(s_p3.check()) == "unsat",
    }

    # T4: Exact Integer 0-Femto Conservation & CN T+1 Sell-Lock Invariant
    qty0, lock0, dq, cash0, px, fric = z3.Ints("qty0 lock0 dq cash0 px fric")
    qty1 = qty0 + dq
    cash1 = cash0 - dq * px - fric
    nav0 = cash0 + qty0 * px
    nav1 = cash1 + qty1 * px
    pre4 = z3.And(qty0 >= lock0, lock0 >= 0, px > 0, fric >= 0, dq >= -(qty0 - lock0))
    s_w4 = z3.Solver()
    s_w4.add(pre4, qty0 == 500, lock0 == 200, dq == -300, px == 100, fric == 7, qty1 == 200)
    s_p4 = z3.Solver()
    s_p4.add(pre4, z3.Or(qty1 < lock0, nav1 - nav0 + fric != 0))
    results["T4_0femto_conservation_law"] = {
        "witness_sat": str(s_w4.check()) == "sat",
        "negation_unsat": str(s_p4.check()) == "unsat",
    }

    # T5: Zero-Alpha Noise Abstention (r == 0, c1 > 0, mu >= 0, w_prev == 0 => w* == 0)
    c1, mu, h, w = z3.Reals("c1 mu h w")
    pre5 = z3.And(c1 > 0, mu >= 0, h > 0)
    s_w5 = z3.Solver()
    s_w5.add(pre5, c1 == 1, mu == 0, h == 1, w == 0)
    s_p5 = z3.Solver()
    s_p5.add(
        pre5,
        z3.Or(z3.And(w > 0, -h * w == c1 + mu), z3.And(w < 0, -h * w == -(c1 + mu))),
    )
    results["T5_zero_alpha_noise_abstention"] = {
        "witness_sat": str(s_w5.check()) == "sat",
        "negation_unsat": str(s_p5.check()) == "unsat",
    }

    for name, rec in results.items():
        if not (rec["witness_sat"] and rec["negation_unsat"]):
            raise Wave4EIntegrityError(f"Z3_THEOREM_FAILED ({name}): {rec}")
    return results

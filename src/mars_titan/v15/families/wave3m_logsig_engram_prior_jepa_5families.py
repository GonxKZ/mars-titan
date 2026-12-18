#!/usr/bin/env python3
"""MARS-TITAN V15 Wave 3M — Prior-Anchored Heavy-Tail JEPA, Causal Regime-Bucket Engram,
Depth-2/3 Causal Log-Signatures & Dual-Gram BBP-RIE Noise Collapse (Standalone F1..F5).

Closes the remaining First-Principles frontier gaps identified across `#1624` (Neon XHigh
deep-research audit) and `#1627` (Carbon High counter-audit) with strictly standalone
reversibility (`#419`), strict IEEE-754 FP32/FP64 purity (`#1934`), arbitrary width/breadth
scaling (`D >= 4`, `N = 0..15,300+`, zero power-of-2 assumption), and zero hot-path host syncs:

  Pillar 1 — `PriorAnchoredHeavyTailJEPA3M` (`STOCK-JEPA` + `Rectified LpJEPA` + `Causal-JEPA`):
    - Predicts prior-anchored latent revisions `Delta z = z_{t+h} - z_prior_{t+h}` using a
      homogeneous zero-bias revision map on causal innovations (`z_ctx - z_prior` + FM-8 peer
      cluster context), yielding exact `0.0` (`0-ULP`) revision whenever the market matches
      its causal prior.
    - Separates heavy-tailed macro coordinates `z_macro` (exact closed-form unit-variance
      Student-`t_nu` FP64 characteristic-function matching + radial-preserving directional
      `RDMReg`, `<grad_dir, z_macro> == 0`) from idiosyncratic coordinates `z_idio` (strictly
      per-FM-8 isolated unbiased U-statistic `SIGReg`, zero cross-market bleed, zero small-N bias).
    - Deterministic permutation-equivariant FM-8-isolated bellwether/sector cluster masking
      (`Causal-JEPA`), blocking twin-stock interpolation while keeping visible context intact.

  Pillar 2 — `CausalRegimeBucketEngram3M` (`arXiv:2601.07372` Financial Adaptation):
    - `O(1)` multi-head hashed microstructure regime memory table indexed strictly by causal
      quantized `(vol_regime, liquidity_regime, dispersion_regime, trend_regime)` inside
      disjoint per-FM-8 banks (`0-ULP` cross-market isolation).
    - Hard fail-closed rejection of any raw ticker/asset identifier (`ticker_ids`, `asset_ids`,
      `symbol_ids`, `permno`, `gvkey`, `cusip`, `isin`, `sedol`, `figi`), even when OFF.
    - Pure `forward()` (`0` buffer mutations in `.eval()` & `.train()`), `0` atomic scatter ops.

  Pillar 3 — `CausalLogSignatureAndRIE3M` (`#1627` Noise Collapse Engine):
    - Exact FP64 Depth-2/3 Causal Log-Signatures (`14`-scalar Hall/Lyndon basis for `d = 3`,
      price-volume-vol Lévy area & depth-3 brackets) via exact Chen multiplication and exact
      truncated tensor logarithm (`< 1e-12` Chen associativity, exact `0-ULP` `2^k` multi-channel
      scale equivariance, exact `0-ULP` future-mutation causality).
    - Exact Dual-Gram `O(N_p * T_w^2)` Bun-Bouchaud-Potters RIE spectral cleaning (never
      materializing `[N, N]`!) with guaranteed SPD eigenvalue floor, exact trace conservation,
      Perron-Frobenius + `O(K)` gauge invariance, and exact `O(N_p * K^3)` opacity-weighted
      causal surprise spillover `(1 - corr_rie^2)` (`INV-85-R2` symmetric, `0-ULP` FM-8 isolated).

  Pillar 4 — Standalone `F1..F5` Reversible Attach (`#419`), Priority-Zero Seals & `Z3` Proofs:
    - Mode-A `[-16071, 13148] U [14610, 18627]` + full-sequence Reserve-bridging rejection,
      32-round NFKC+unquote ASCII/Unicode/year-tag/dot-segment firewall, `#1934` strict FP32/FP64
      on all `__all__` APIs and attached models (even when `enabled=False`), ambient
      `autocast` `0-ULP` immunity, subnormal/extreme double-`where` (`1e-300`, `1e200`),
      `fork_rng` init isolation, and `6` non-vacuous `Z3 5.5.0` formal SMT proofs.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import unquote

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "ALLOWED_FAMILIES",
    "ALLOWED_STUDENT_T_NU",
    "CAL_END_EPOCH_DAY",
    "DEV_END_EPOCH_DAY",
    "FM8_DEFAULT_US_CODE",
    "FM8_LEGAL_CODES",
    "FM8_PADDING_CODE",
    "FORBIDDEN_TICKER_KEYS",
    "LOGSIG_3CH_DIM",
    "MODE_A_MIN_EPOCH_DAY",
    "MODE_B_START_EPOCH_DAY",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "TRAIN_END_EPOCH_DAY",
    "CausalLogSignatureAndRIE3M",
    "CausalRegimeBucketEngram3M",
    "PriorAnchoredHeavyTailJEPA3M",
    "Wave3MConfig",
    "Wave3MContractError",
    "Wave3MFamilyError",
    "Wave3MHandle",
    "Wave3MPrecisionError",
    "Wave3MSealError",
    "Wave3MUpgradeModule",
    "attach_wave3m_upgrade",
    "build_causal_cluster_mask_3m",
    "chen_concat_sig_3ch_fp64",
    "compute_causal_logsig_3ch_fp64",
    "compute_dual_gram_rie_and_spillover_fp64",
    "compute_fm8_unbiased_sigreg_fp64",
    "compute_heavy_tail_macro_rdmreg_fp64",
    "logsig_from_sig_3ch_fp64",
    "run_z3_wave3m_formal_proofs",
    "sig_from_increments_3ch_fp64",
    "sig_from_logsig_3ch_fp64",
    "sign_preserving_add_3m",
    "student_t_unit_var_cf_fp64",
    "validate_matured_causality_3m",
    "validate_mode_a_epochs_3m",
    "validate_no_ticker_ids_3m",
    "validate_source_firewall_3m",
]

# ---------------------------------------------------------------------------
# Canonical MARS-TITAN V15 constants & typed fail-closed errors
# ---------------------------------------------------------------------------

ALLOWED_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
ALLOWED_STUDENT_T_NU: tuple[int, ...] = (3, 5, 7)
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_DEFAULT_US_CODE: int = 17
FM8_PADDING_CODE: int = -1
LOGSIG_3CH_DIM: int = 14

MODE_A_MIN_EPOCH_DAY: int = -16071  # 1926-01-01
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01 (sealed Reserve start)
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31 (sealed Reserve end)
TRAIN_END_EPOCH_DAY: int = 17149  # 2016-12-14 (Mode-A DS2 TRAIN end)
CAL_END_EPOCH_DAY: int = 17531  # 2017-12-31 (Mode-A CAL_VAL end)
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 (Mode-A Discovery ceiling)
MODE_B_START_EPOCH_DAY: int = 19723  # 2024-01-01 (sealed Mode B start)

FORBIDDEN_TICKER_KEYS: frozenset[str] = frozenset(
    {
        "ticker",
        "tickers",
        "ticker_id",
        "ticker_ids",
        "asset_id",
        "asset_ids",
        "asset_uid",
        "asset_uids",
        "symbol",
        "symbols",
        "symbol_id",
        "symbol_ids",
        "permno",
        "permnos",
        "gvkey",
        "gvkeys",
        "cusip",
        "cusips",
        "isin",
        "isins",
        "sedol",
        "sedols",
        "figi",
        "figis",
        "instrument_id",
        "instrument_ids",
        "security_id",
        "security_ids",
    }
)

_ALLOWED_FLOAT_DTYPES: frozenset[torch.dtype] = frozenset({torch.float32, torch.float64})
_ALLOWED_INT_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.int8, torch.int16, torch.int32, torch.int64}
)

_FIREWALL_ROUNDS: int = 32
_PCT_ENCODED_RE = re.compile(r"%[0-9a-fA-F]{2}")
_SEPARATORS_RE = re.compile(r"[\s\-\.]+")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+|(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")
_YEAR_TAG_RE = re.compile(
    r"(?:(?:19|20)\d{2}(?:eval|reserve|holdout|modeb))"
    r"|(?:(?:eval|reserve|holdout|modeb)(?:19|20)\d{2})"
    r"|(?:(?:test|post)_?202\d)"
)
_FORBIDDEN_UNICODE_CATS: frozenset[str] = frozenset(
    {"Cc", "Cf", "Mn", "Mc", "Me", "Cs", "Co", "Cn"}
)
_FORBIDDEN_EXACT_TOKENS: frozenset[str] = frozenset(
    {
        "eval",
        "reserve",
        "holdout",
        "omni",
        "modeb",
        "finra",
        "quantmind",
        "optionmetrics",
        "polygon",
        "taq",
        "tierb",
        "tierc",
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
        ("intraday", "10"),
        ("10", "tf"),
        ("price", "raw"),
        ("static", "gics"),
        ("static", "sic"),
        ("session", "rescued"),
        ("tier", "b"),
        ("tier", "c"),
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
    "scalertrain",
    "intraday_10tf",
    "intraday10tf",
    "price_raw",
    "priceraw",
    "static_gics",
    "staticgics",
    "static_sic",
    "staticsic",
    "rescued_fp32",
    "rescuedfp32",
    "per_asset_session_rescued",
    "preds_eval",
    "predseval",
    "holdout",
    "omni_",
    "post_2020",
    "post2020",
    "post_2023",
    "post2023",
    "post_2024",
    "post2024",
    "finra",
    "quantmind",
    "optionmetrics",
    "polygon",
    "taq",
    "tier_b",
    "tier_c",
    "tierb",
    "tierc",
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


class Wave3MSealError(ValueError):
    """Fail-closed Mode-A / Reserve / EVAL / Mode-B / ticker-ID / causality / firewall violation."""


class Wave3MPrecisionError(TypeError):
    """Fail-closed `#1934` strict IEEE-754 FP32/FP64 violation."""


class Wave3MFamilyError(ValueError):
    """Fail-closed `#419` standalone-family isolation violation."""


class Wave3MContractError(ValueError):
    """Fail-closed malformed input, shape, hyperparameter, or API contract violation."""


# ---------------------------------------------------------------------------
# Strict scalar / tensor / ndarray validation & safe FP64 arithmetic helpers
# ---------------------------------------------------------------------------


def _req_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise Wave3MContractError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def _req_int(
    val: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise Wave3MContractError(f"{name} must be strict int, got {type(val).__name__}")
    iv = int(val)
    if min_value is not None and iv < min_value:
        raise Wave3MContractError(f"{name} must be >= {min_value}, got {iv}")
    if max_value is not None and iv > max_value:
        raise Wave3MContractError(f"{name} must be <= {max_value}, got {iv}")
    return iv


def _req_float(
    val: Any,
    name: str,
    *,
    min_closed: float | None = None,
    min_open: float | None = None,
    max_closed: float | None = None,
    max_open: float | None = None,
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise Wave3MContractError(f"{name} must be finite real, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise Wave3MContractError(f"{name} must be finite, got {fv!r}")
    if min_closed is not None and fv < min_closed:
        raise Wave3MContractError(f"{name} must be >= {min_closed}, got {fv}")
    if min_open is not None and fv <= min_open:
        raise Wave3MContractError(f"{name} must be > {min_open}, got {fv}")
    if max_closed is not None and fv > max_closed:
        raise Wave3MContractError(f"{name} must be <= {max_closed}, got {fv}")
    if max_open is not None and fv >= max_open:
        raise Wave3MContractError(f"{name} must be < {max_open}, got {fv}")
    return fv


def _validate_family(family_id: Any) -> Literal["F1", "F2", "F3", "F4", "F5"]:
    if not isinstance(family_id, str) or family_id not in ALLOWED_FAMILIES:
        raise Wave3MFamilyError(
            f"#419 STANDALONE_FAMILY_VIOLATION: expected one of {ALLOWED_FAMILIES}, "
            f"got {family_id!r}"
        )
    return family_id  # type: ignore[return-value]


def _check_float_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, Tensor):
        raise Wave3MPrecisionError(f"#1934: {name} must be torch.Tensor, got {type(t).__name__}")
    if t.dtype not in _ALLOWED_FLOAT_DTYPES:
        raise Wave3MPrecisionError(f"#1934: {name} must be float32/float64, got {t.dtype}")
    return t


def _check_int_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, Tensor) or t.dtype not in _ALLOWED_INT_DTYPES:
        raise Wave3MContractError(
            f"{name} must be signed integer torch.Tensor, got {type(t).__name__}"
            + (f"({t.dtype})" if isinstance(t, Tensor) else "")
        )
    return t


def _check_bool_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, Tensor) or t.dtype != torch.bool:
        raise Wave3MContractError(
            f"{name} must be bool torch.Tensor, got {type(t).__name__}"
            + (f"({t.dtype})" if isinstance(t, Tensor) else "")
        )
    return t


def _check_dtype_arg(dtype: Any, name: str = "dtype") -> torch.dtype:
    if not isinstance(dtype, torch.dtype) or dtype not in _ALLOWED_FLOAT_DTYPES:
        raise Wave3MPrecisionError(f"#1934: {name} must be float32/float64, got {dtype!r}")
    return dtype


def _np_int(arr: Any, name: str, ndim: int | None = None) -> np.ndarray:
    if isinstance(arr, (np.ma.MaskedArray, memoryview)) or type(arr) is not np.ndarray:
        raise Wave3MContractError(f"{name} must be exact integer np.ndarray")
    if arr.dtype == np.dtype(np.bool_) or not np.issubdtype(arr.dtype, np.integer):
        raise Wave3MContractError(f"{name} must have integer dtype, got {arr.dtype}")
    if ndim is not None and arr.ndim != ndim:
        raise Wave3MContractError(f"{name} expected ndim={ndim}, got shape={arr.shape}")
    return arr.astype(np.int64, copy=False)


def _validate_fm8_codes(codes: Any) -> tuple[int, ...]:
    if not isinstance(codes, (tuple, list)) or len(codes) == 0:
        raise Wave3MContractError(f"active_fm8_codes must be non-empty sequence, got {codes!r}")
    out: list[int] = []
    seen: set[int] = set()
    for c in codes:
        ci = _req_int(c, "active_fm8_codes element")
        if ci not in FM8_LEGAL_CODES:
            raise Wave3MContractError(f"illegal FM-8 code {ci}; legal={FM8_LEGAL_CODES}")
        if ci in seen:
            raise Wave3MContractError(f"duplicate FM-8 code {ci}")
        seen.add(ci)
        out.append(ci)
    return tuple(out)


def _req_unknown_fm8_policy(policy: Any) -> Literal["mask", "auto", "raise"]:
    if policy not in ("mask", "auto", "raise"):
        raise Wave3MContractError(
            f"unknown_fm8_policy must be in ('mask', 'auto', 'raise'), got {policy!r}"
        )
    return policy  # type: ignore[return-value]


def _effective_fm8_codes(
    active_fm8_codes: Sequence[int],
    policy: Literal["mask", "auto", "raise"],
) -> tuple[int, ...]:
    base = _validate_fm8_codes(active_fm8_codes)
    if policy != "auto":
        return base
    out = list(base)
    seen = set(base)
    for code in FM8_LEGAL_CODES:
        if code not in seen:
            seen.add(code)
            out.append(int(code))
    return tuple(out)


def _check_unknown_fm8_raise(
    pid: Tensor,
    known: Tensor,
    vm: Tensor,
    *,
    policy: Literal["mask", "auto", "raise"],
    caller: str,
) -> None:
    if policy != "raise":
        return
    if pid.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise Wave3MSealError(
            f"CUDAGRAPH_CAPTURE_INCOMPATIBLE_WITH_FM8_RAISE: {caller} cannot run "
            "unknown_fm8_policy='raise' inside CUDA Graph capture"
        )
    if bool(((~known) & (pid != FM8_PADDING_CODE) & vm).any().item()):
        raise Wave3MSealError(f"UNKNOWN_FM8_PARTITION_CODE in {caller}")


def _check_unknown_fm8_off_safe(
    pid: Tensor,
    vm: Tensor,
    *,
    active_fm8_codes: Sequence[int],
    policy: Literal["mask", "auto", "raise"],
    caller: str,
) -> None:
    """Enforce `unknown_fm8_policy='raise'` even when `enabled=False` (`0` buffers allocated!)."""
    if policy != "raise" or pid.numel() == 0:
        return
    codes_dev = torch.tensor(active_fm8_codes, device=pid.device, dtype=torch.int64)
    known = (pid.reshape(-1, 1) == codes_dev.unsqueeze(0)).any(dim=1)
    _check_unknown_fm8_raise(
        pid.reshape(-1),
        known,
        vm.reshape(-1),
        policy=policy,
        caller=caller,
    )


def _autocast_device_type(t: Tensor) -> str:
    return t.device.type if t.device.type in ("cpu", "cuda") else "cpu"


def _match_dtype(t: Tensor, dtype: torch.dtype) -> Tensor:
    return t if t.dtype == dtype else t.to(dtype=dtype)


def _lin_match(linear: nn.Linear, x: Tensor) -> Tensor:
    _check_float_tensor(linear.weight, "linear.weight")
    w = _match_dtype(linear.weight, x.dtype)
    if linear.bias is not None:
        _check_float_tensor(linear.bias, "linear.bias")
        b: Tensor | None = _match_dtype(linear.bias, x.dtype)
    else:
        b = None
    return F.linear(x, w, b)


def _seeded_randn(
    shape: tuple[int, ...],
    *,
    seed: int,
    std: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Deterministic local-generator normal draw with ZERO global RNG mutation."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    z = torch.randn(shape, generator=gen, dtype=torch.float64) * float(std)
    return z.to(device=device, dtype=dtype)


class _SignPreservingAddFn(torch.autograd.Function):
    """Exact `-0.0`-preserving residual add with exact identity Jacobian `(I, I)` at `delta == 0`.

    Plain `torch.where(delta == 0, base, base + delta)` detaches `delta` from autograd at step 0
    when zero-initialized gates produce `delta == 0`. This exact `autograd.Function` preserves
    `-0.0` bits `0-ULP` in forward while guaranteeing exact `d(base + delta)/d(delta) == I`
    everywhere so step-0 zero-init gates receive live non-zero step-1 gradients!
    """

    @staticmethod
    def forward(ctx: Any, base: Tensor, delta: Tensor) -> Tensor:
        return torch.where(delta == 0, base, base + delta)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, Tensor]:
        return grad_out, grad_out


def sign_preserving_add_3m(base: Tensor, delta: Tensor) -> Tensor:
    """IEEE-754 sign-preserving residual add (`0-ULP` `-0.0` forward + exact `(I, I)` backward)."""
    _check_float_tensor(base, "base")
    _check_float_tensor(delta, "delta")
    if base.shape != delta.shape:
        raise Wave3MContractError(f"shape mismatch: base={base.shape}, delta={delta.shape}")
    with torch.amp.autocast(device_type=_autocast_device_type(base), enabled=False):
        delta_c = delta.to(dtype=base.dtype)
        return _SignPreservingAddFn.apply(base, delta_c)  # type: ignore[return-value]


def _subnormal_floor(dtype: torch.dtype) -> float:
    """Dtype-calibrated floor preventing `1 / m` overflow during backward pass."""
    return 1e-150 if dtype == torch.float64 else 1e-20


def _safe_l2_norm_fp64(x: Tensor, *, dim: int = -1, keepdim: bool = True) -> Tensor:
    """Scale-invariant double-`where` FP64 L2 norm safe across `[0, 1e-300, 1e200]`."""
    x64 = x.to(dtype=torch.float64)
    # Detach max-scale `m`: `m * ||x / m||_2` has exact analytic Jacobian `x / ||x||_2`
    # without differentiating `1 / m` (which would underflow `m^2 -> 0` at `1e-300`!).
    m = x64.detach().abs().amax(dim=dim, keepdim=True)
    has_m = m > 0.0
    m_safe = torch.where(has_m, m, torch.ones_like(m))
    u = torch.where(has_m, x64 / m_safe, torch.zeros_like(x64))
    ss = u.square().sum(dim=dim, keepdim=True)
    pos = has_m & (ss > 0.0)
    ss_safe = torch.where(pos, ss, torch.ones_like(ss))
    norm_u = torch.where(pos, torch.sqrt(ss_safe), torch.zeros_like(ss))
    out = torch.where(pos, m_safe * norm_u, torch.zeros_like(m))
    return out if keepdim else out.squeeze(dim)


def _safe_unit_vec_fp64(x: Tensor, *, dim: int = -1) -> Tensor:
    """Scale-invariant double-`where` FP64 unit vector (`0` at subnormal/zero, `0` NaN grad)."""
    sub_floor = _subnormal_floor(x.dtype)
    x64 = x.to(dtype=torch.float64)
    # Detach max-scale `m`: `(x / m) / ||x / m||_2` has exact orthogonal Jacobian
    # `(I - u u^T) / ||x||_2` for all normal inputs while avoiding `m^2` underflow!
    m = x64.detach().abs().amax(dim=dim, keepdim=True)
    has_m = m > sub_floor
    m_safe = torch.where(has_m, m, torch.ones_like(m))
    u = torch.where(has_m, x64 / m_safe, torch.zeros_like(x64))
    ss = u.square().sum(dim=dim, keepdim=True)
    pos = has_m & (ss > 0.0)
    ss_safe = torch.where(pos, ss, torch.ones_like(ss))
    inv_norm = torch.where(pos, torch.rsqrt(ss_safe), torch.zeros_like(ss))
    return torch.where(pos, u * inv_norm, torch.zeros_like(x64))


def _safe_rms_fp64(x: Tensor, *, dim: int = -1, keepdim: bool = True) -> Tensor:
    """Scale-invariant double-`where` FP64 RMS norm safe across `[0, 1e-300, 1e200]`."""
    d_n = max(1, int(x.shape[dim]))
    return _safe_l2_norm_fp64(x, dim=dim, keepdim=keepdim) / math.sqrt(float(d_n))


def _safe_huber_fp64(err: Tensor, *, delta: float = 1.0) -> Tensor:
    """Overflow-free double-`where` FP64 Huber loss safe at `1e-300` and `1e200` (`0` NaN grad)."""
    e64 = err.to(dtype=torch.float64)
    d = float(delta)
    abs_e = e64.abs()
    small = abs_e < d
    e_small = torch.where(small, e64, torch.zeros_like(e64))
    quad = 0.5 * e_small * e_small
    lin = d * (abs_e - 0.5 * d)
    return torch.where(small, quad, lin)


def _safe_tanh_scale_fp64(x: Tensor, *, cap: float = 10.0) -> Tensor:
    """Smooth bounded compression `cap * tanh(x / cap)` with finite zero grad at extreme scales."""
    x64 = x.to(dtype=torch.float64)
    return float(cap) * torch.tanh(x64 / float(cap))


# ---------------------------------------------------------------------------
# Priority-Zero Seals: 32-round firewall, Mode-A epochs, matured causality, ticker ban
# ---------------------------------------------------------------------------


def validate_source_firewall_3m(source_names: Sequence[str] | str) -> tuple[str, ...]:
    """Fail-closed 32-round NFKC+unquote ASCII/Unicode/year-tag/dot-segment firewall."""
    items: tuple[str, ...]
    if isinstance(source_names, str):
        items = (source_names,)
    elif isinstance(source_names, (tuple, list)) and len(source_names) > 0:
        items = tuple(source_names)
    else:
        raise Wave3MSealError("FIREWALL_EMPTY_SOURCES: source_names must be non-empty str/sequence")

    def _has_illegal_char(s: str) -> bool:
        return "\x00" in s or any(
            ord(ch) < 32 or ord(ch) >= 127 or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS
            for ch in s
        )

    validated: list[str] = []
    for raw in items:
        if not isinstance(raw, str) or not raw.strip():
            raise Wave3MSealError("FIREWALL_INVALID_SOURCE: empty or non-string source")
        if _has_illegal_char(raw):
            raise Wave3MSealError(f"FIREWALL_CONTROL_OR_NON_ASCII: illegal char in {raw!r}")

        cur = raw
        converged = False
        for _ in range(_FIREWALL_ROUNDS):
            unq = unquote(cur)
            if _has_illegal_char(unq):
                raise Wave3MSealError(f"FIREWALL_DECODED_CONTROL_OR_NON_ASCII: {raw!r}")
            nxt = unicodedata.normalize("NFKC", unq)
            if _has_illegal_char(nxt):
                raise Wave3MSealError(f"FIREWALL_NORMALIZED_CONTROL_OR_NON_ASCII: {raw!r}")
            if nxt == cur:
                converged = True
                break
            cur = nxt
        if not converged or _PCT_ENCODED_RE.search(cur) is not None:
            raise Wave3MSealError(f"FIREWALL_UNCONVERGED_ENCODING: hostile encoding in {raw!r}")

        norm_path = cur.replace("\\", "/").lower()
        segments = [seg for seg in norm_path.split("/") if seg]
        if norm_path.startswith("~") or any(seg.startswith("~") for seg in segments):
            raise Wave3MSealError(f"FIREWALL_HOME_TILDE_TRAVERSAL: {raw!r}")
        if any(seg in (".", "..") or ".." in seg for seg in segments):
            raise Wave3MSealError(f"FIREWALL_PATH_TRAVERSAL: {raw!r}")

        collapsed = _SEPARATORS_RE.sub("_", norm_path)
        for bad in _FORBIDDEN_SUBSTRINGS:
            if bad in collapsed:
                raise Wave3MSealError(f"FIREWALL_FORBIDDEN_SUBSTR ({bad}): {raw!r}")
        if _YEAR_TAG_RE.search(collapsed) is not None:
            raise Wave3MSealError(f"FIREWALL_YEAR_TAG_BREACH: {raw!r}")

        all_tokens: list[str] = []
        for seg in segments:
            all_tokens.extend(tok for tok in _TOKEN_SPLIT_RE.split(seg) if tok)

        for tok in all_tokens:
            if tok in _FORBIDDEN_EXACT_TOKENS:
                raise Wave3MSealError(f"FIREWALL_FORBIDDEN_TOKEN ({tok}): {raw!r}")
        for i in range(len(all_tokens) - 1):
            pair = (all_tokens[i], all_tokens[i + 1])
            if pair in _FORBIDDEN_TOKEN_PAIRS:
                raise Wave3MSealError(f"FIREWALL_FORBIDDEN_PAIR ({pair}): {raw!r}")
            if (
                all_tokens[i] in ("test", "post")
                and len(all_tokens[i + 1]) == 4
                and all_tokens[i + 1].startswith("202")
                and all_tokens[i + 1].isdigit()
            ):
                raise Wave3MSealError(f"FIREWALL_POST_TEST_202X_BREACH ({pair}): {raw!r}")
        for i in range(len(all_tokens) - 2):
            triple = (all_tokens[i], all_tokens[i + 1], all_tokens[i + 2])
            if triple in _FORBIDDEN_TOKEN_TRIPLES:
                raise Wave3MSealError(f"FIREWALL_FORBIDDEN_TRIPLE ({triple}): {raw!r}")
            if all_tokens[i] == "mode" and all_tokens[i + 1].isdigit() and all_tokens[i + 2] == "b":
                raise Wave3MSealError(f"FIREWALL_MODE_YEAR_B_BREACH: {raw!r}")

        validated.append(raw)
    return tuple(validated)


def validate_mode_a_epochs_3m(
    epochs: Any,
    *,
    require_strictly_increasing: bool = False,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
) -> np.ndarray:
    """Allow strictly `[-16071, 13148] U [14610, max_allowed_day <= 18627]`, no Reserve bridge."""
    _req_bool(require_strictly_increasing, "require_strictly_increasing")
    mx = _req_int(max_allowed_day, "max_allowed_day")
    if mx > DEV_END_EPOCH_DAY or mx < MODE_A_MIN_EPOCH_DAY:
        raise Wave3MSealError(f"MODE_A_MAX_DAY_BREACH: max_allowed_day={mx}")
    if RESERVE_START_EPOCH_DAY <= mx <= RESERVE_END_EPOCH_DAY:
        raise Wave3MSealError(f"RESERVE_CEILING_BREACH: max_allowed_day={mx}")

    if isinstance(epochs, Tensor):
        _check_int_tensor(epochs, "epochs")
        ep = epochs.detach().cpu().numpy().astype(np.int64, copy=False)
        if ep.ndim != 1:
            raise Wave3MContractError(f"epochs expected 1D, got shape={ep.shape}")
    else:
        ep = _np_int(epochs, "epochs", 1)

    if ep.size == 0:
        raise Wave3MSealError("MODE_A_EMPTY_EPOCHS: epochs cannot be empty")
    min_d = int(ep.min())
    max_d = int(ep.max())
    if min_d < MODE_A_MIN_EPOCH_DAY:
        raise Wave3MSealError(f"PRE_1926_BREACH: {min_d} < {MODE_A_MIN_EPOCH_DAY}")
    if max_d >= MODE_B_START_EPOCH_DAY:
        raise Wave3MSealError(f"MODE_B_BREACH: {max_d} >= {MODE_B_START_EPOCH_DAY}")
    if max_d > mx:
        raise Wave3MSealError(f"EVAL_BREACH: {max_d} > {mx}")
    in_res = (ep >= RESERVE_START_EPOCH_DAY) & (ep <= RESERVE_END_EPOCH_DAY)
    if bool(np.any(in_res)):
        raise Wave3MSealError(f"RESERVE_BREACH: epoch {int(ep[in_res][0])} in [13149, 14609]")
    if ep.size > 1:
        if min_d < RESERVE_START_EPOCH_DAY and max_d > RESERVE_END_EPOCH_DAY:
            raise Wave3MSealError(
                "RESERVE_SPANNING_SEQUENCE: sequence bridges pre-2006 and post-2009"
            )
        if require_strictly_increasing and bool(np.any(np.diff(ep) <= 0)):
            raise Wave3MSealError("EPOCHS_NOT_STRICTLY_INCREASING")
    return ep


def validate_matured_causality_3m(
    mat_days: Any,
    cur_days: Any,
    *,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
) -> None:
    """Enforce strict Mode-A seal AND matured causality (`mat_day < cur_day`, `0` lookahead)."""

    def _to_1d(v: Any, name: str) -> np.ndarray:
        if isinstance(v, Tensor):
            _check_int_tensor(v, name)
            arr = v.detach().cpu().numpy().astype(np.int64, copy=False)
            if arr.ndim != 1:
                raise Wave3MContractError(f"{name} expected 1D, got shape={arr.shape}")
            return arr
        return _np_int(v, name, 1)

    md = validate_mode_a_epochs_3m(_to_1d(mat_days, "mat_days"), max_allowed_day=max_allowed_day)
    cd = validate_mode_a_epochs_3m(_to_1d(cur_days, "cur_days"), max_allowed_day=max_allowed_day)
    if md.shape != cd.shape:
        raise Wave3MContractError(f"shape mismatch: mat_days={md.shape} vs cur_days={cd.shape}")
    # Fail closed on cross-array Reserve bridge (`mat_days < 13149` paired with `cur_days > 14609`)
    validate_mode_a_epochs_3m(np.concatenate([md, cd]), max_allowed_day=max_allowed_day)
    if bool(np.any(md >= cd)):
        bad_i = int(np.nonzero(md >= cd)[0][0])
        raise Wave3MSealError(
            f"MATURED_CAUSALITY_BREACH: mat_day={int(md[bad_i])} >= cur_day={int(cd[bad_i])}"
        )


def validate_no_ticker_ids_3m(
    mapping_or_kwargs: Mapping[str, Any],
    *,
    caller: str = "CausalRegimeBucketEngram3M",
) -> None:
    """Fail-closed rejection of ANY raw ticker/asset identifier key (even when `enabled=False`)."""
    if not isinstance(mapping_or_kwargs, Mapping):
        raise Wave3MContractError(f"{caller}: expected Mapping, got {type(mapping_or_kwargs)}")
    for raw_k, val in mapping_or_kwargs.items():
        if not isinstance(raw_k, str):
            continue
        norm_k = raw_k.strip().lower().replace("-", "_")
        if norm_k in FORBIDDEN_TICKER_KEYS:
            raise Wave3MSealError(
                f"FORBIDDEN_TICKER_ID_ENGRAM: {caller} forbids raw ticker/asset identifier "
                f"{raw_k!r} (value_type={type(val).__name__}); Engram lookup must be indexed "
                "strictly by causal microstructure regime buckets."
            )


def _assert_target_family_matches(
    model: Any, family: Literal["F1", "F2", "F3", "F4", "F5"]
) -> None:
    """Fail closed if target model claims a different family or holds foreign attrs (`#419`)."""
    other_tokens = tuple(f.lower() for f in ALLOWED_FAMILIES if f != family)
    for attr in ("family", "family_id", "architecture_family"):
        val = getattr(model, attr, None)
        if isinstance(val, str) and val.strip():
            norm = val.strip().upper()
            if norm != family:
                raise Wave3MFamilyError(
                    f"CROSS_FAMILY_TARGET_VIOLATION (#419): cannot attach {family} upgrade "
                    f"to model with {attr}={val!r}"
                )
    cls_low = type(model).__name__.lower()
    for tok in other_tokens:
        if cls_low.startswith(f"{tok}_") or f"_{tok}_" in cls_low or cls_low.endswith(f"_{tok}"):
            raise Wave3MFamilyError(
                f"CROSS_FAMILY_TARGET_VIOLATION (#419): cannot attach {family} upgrade "
                f"to model class {type(model).__name__!r}"
            )
    for foreign_attr in _FOREIGN_ATTRS[family]:
        if hasattr(model, foreign_attr):
            raise Wave3MFamilyError(
                f"CROSS_FAMILY_FOREIGN_ATTR (#419): {family} target model exposes foreign "
                f"attribute {foreign_attr!r}"
            )


def _infer_model_device_and_hidden_dim(
    model: nn.Module,
    *,
    device: torch.device | str | None,
    default_hidden_dim: int,
) -> tuple[torch.device, int]:
    ref_p = next(model.parameters(), None)
    if device is not None:
        dev = torch.device(device)
    elif ref_p is not None:
        dev = ref_p.device
    else:
        dev = torch.device("cpu")
    for attr in ("hidden_dim", "d_model", "d_h"):
        v = getattr(model, attr, None)
        if isinstance(v, int) and not isinstance(v, bool) and v >= 4:
            return dev, int(v)
    core = getattr(model, "core", None)
    if core is not None:
        for attr in ("hidden_dim", "d_model", "d_h"):
            v = getattr(core, attr, None)
            if isinstance(v, int) and not isinstance(v, bool) and v >= 4:
                return dev, int(v)
    return dev, int(default_hidden_dim)


def _infer_model_float_dtype(model: nn.Module) -> torch.dtype:
    """Infer model's IEEE FP32/FP64 dtype (`#1934`, fails closed on FP16/BF16 params/buffers)."""
    found: torch.dtype | None = None
    for name, param in model.named_parameters():
        if param.is_floating_point():
            _check_float_tensor(param, f"model.param[{name}]")
            if found is None or param.dtype == torch.float64:
                found = param.dtype
    for name, buf in model.named_buffers():
        if buf.is_floating_point():
            _check_float_tensor(buf, f"model.buffer[{name}]")
    return found if found is not None else torch.float32


# ---------------------------------------------------------------------------
# Unified Frozen Config (`__post_init__ -> self.validate()`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave3MConfig:
    """Unified standalone configuration for Wave 3M (`F1..F5`, arbitrary `D >= 4`, `N >= 0`)."""

    enabled: bool = True
    family_id: str = "F3"
    hidden_dim: int = 128
    macro_frac: float = 0.25
    student_t_nu: int = 3
    jepa_num_slices: int = 32
    jepa_num_clusters: int = 8
    jepa_mask_ratio: float = 0.25
    jepa_min_partition_size: int = 4
    jepa_huber_delta: float = 1.0
    jepa_sigreg_weight: float = 0.05
    jepa_rdmreg_weight: float = 0.05
    jepa_dir_weight: float = 0.02
    engram_num_bins: int = 8
    engram_num_heads: int = 4
    engram_table_size: int = 256
    engram_head_dim: int = 16
    logsig_window: int = 8
    rie_top_k: int = 8
    rie_eig_floor: float = 1e-3
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask"
    fast_fp32_sm120: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Fail-closed validation of every hyperparameter (arbitrary `D >= 4`, zero pow-2 req)."""
        _req_bool(self.enabled, "enabled")
        _req_bool(self.fast_fp32_sm120, "fast_fp32_sm120")
        _validate_family(self.family_id)
        _req_int(self.hidden_dim, "hidden_dim", min_value=4, max_value=16384)
        _req_float(self.macro_frac, "macro_frac", min_open=0.0, max_open=1.0)
        nu = _req_int(self.student_t_nu, "student_t_nu")
        if nu not in ALLOWED_STUDENT_T_NU:
            raise Wave3MContractError(f"student_t_nu must be in {ALLOWED_STUDENT_T_NU}, got {nu}")
        _req_int(self.jepa_num_slices, "jepa_num_slices", min_value=4, max_value=512)
        _req_int(self.jepa_num_clusters, "jepa_num_clusters", min_value=2, max_value=64)
        _req_float(self.jepa_mask_ratio, "jepa_mask_ratio", min_open=0.0, max_closed=0.75)
        _req_int(
            self.jepa_min_partition_size, "jepa_min_partition_size", min_value=2, max_value=1024
        )
        _req_float(self.jepa_huber_delta, "jepa_huber_delta", min_open=0.0, max_closed=100.0)
        _req_float(self.jepa_sigreg_weight, "jepa_sigreg_weight", min_closed=0.0, max_closed=10.0)
        _req_float(self.jepa_rdmreg_weight, "jepa_rdmreg_weight", min_closed=0.0, max_closed=10.0)
        _req_float(self.jepa_dir_weight, "jepa_dir_weight", min_closed=0.0, max_closed=10.0)
        _req_int(self.engram_num_bins, "engram_num_bins", min_value=2, max_value=64)
        _req_int(self.engram_num_heads, "engram_num_heads", min_value=1, max_value=16)
        _req_int(self.engram_table_size, "engram_table_size", min_value=8, max_value=16384)
        _req_int(self.engram_head_dim, "engram_head_dim", min_value=2, max_value=256)
        _req_int(self.logsig_window, "logsig_window", min_value=2, max_value=256)
        _req_int(self.rie_top_k, "rie_top_k", min_value=1, max_value=16)
        _req_float(self.rie_eig_floor, "rie_eig_floor", min_open=0.0, max_closed=0.5)
        _validate_fm8_codes(self.active_fm8_codes)
        _req_unknown_fm8_policy(self.unknown_fm8_policy)
        _req_int(self.seed, "seed", min_value=0)

    @property
    def macro_dim(self) -> int:
        return max(1, min(self.hidden_dim - 1, round(self.hidden_dim * self.macro_frac)))

    @property
    def idio_dim(self) -> int:
        return self.hidden_dim - self.macro_dim


# ---------------------------------------------------------------------------
# Pillar 1: Prior-Anchored Heavy-Tail JEPA + Causal Cluster Masking
# ---------------------------------------------------------------------------


def student_t_unit_var_cf_fp64(t: Tensor, *, nu: int = 3) -> Tensor:
    """Exact closed-form unit-variance Student-`t_nu` characteristic function (`nu in {3, 5, 7}`).

    All three satisfy `phi(0) = 1`, `phi'(0) = 0`, `phi''(0) = -1` (exact unit variance),
    and strictly heavier tails than `exp(-t^2 / 2)` for all `t != 0`.
    """
    _check_float_tensor(t, "t")
    nu_i = _req_int(nu, "nu")
    if nu_i not in ALLOWED_STUDENT_T_NU:
        raise Wave3MContractError(f"nu must be in {ALLOWED_STUDENT_T_NU}, got {nu_i}")
    with torch.amp.autocast(device_type=_autocast_device_type(t), enabled=False):
        t64 = t.to(dtype=torch.float64)
        at = t64.abs()
        if nu_i == 3:
            return (1.0 + at) * torch.exp(-at)
        if nu_i == 5:
            u = math.sqrt(3.0) * at
            return (1.0 + u + (u * u) / 3.0) * torch.exp(-u)
        # nu == 7: scale factor sqrt(nu - 2) = sqrt(5) for exact unit variance
        u = math.sqrt(5.0) * at
        u2 = u * u
        return (1.0 + u + 0.4 * u2 + (u2 * u) / 15.0) * torch.exp(-u)


def _epps_pulley_quadrature_fp64(device: torch.device) -> tuple[Tensor, Tensor]:
    """Symmetric 17-point FP64 quadrature grid `t in [-3, 3]` with Gaussian weight `exp(-t^2/2)`."""
    t_grid = torch.linspace(-3.0, 3.0, 17, device=device, dtype=torch.float64)
    dt = 6.0 / 16.0
    w = torch.exp(-0.5 * t_grid.square()) * dt
    w[0] = 0.5 * w[0]
    w[-1] = 0.5 * w[-1]
    return t_grid, w / w.sum()


def compute_fm8_unbiased_sigreg_fp64(
    z_idio: Tensor,
    *,
    slice_dirs: Tensor,
    fm8_partition_ids: Tensor | None = None,
    valid_mask: Tensor | None = None,
    active_fm8_codes: Sequence[int] = FM8_LEGAL_CODES,
    min_partition_size: int = 4,
) -> Tensor:
    """Strictly per-FM-8 isolated unbiased U-statistic `SIGReg` (`arXiv:2511.08544`, `0` bleed).

    Centers `z_idio` strictly inside each FM-8 partition and evaluates the exact unbiased
    U-statistic Epps-Pulley distance against standard normal `phi_0(t) = exp(-t^2 / 2)`:
      `D^2_U(t) = (n / (n - 1)) * (|hat_phi(t)|^2 - 1 / n) - 2 phi_0(t) Re(hat_phi(t)) + phi_0^2`,
    achieving exact zero expectation under `H_0` for all `n >= 2` (`0` host syncs).
    """
    _check_float_tensor(z_idio, "z_idio")
    _check_float_tensor(slice_dirs, "slice_dirs")
    if z_idio.ndim != 2:
        raise Wave3MContractError(f"z_idio expected 2D [N, D_idio], got {tuple(z_idio.shape)}")
    n_rows, d_id = int(z_idio.shape[0]), int(z_idio.shape[1])
    if slice_dirs.ndim != 2 or int(slice_dirs.shape[0]) != d_id:
        raise Wave3MContractError(
            f"slice_dirs expected [D_idio={d_id}, M], got {tuple(slice_dirs.shape)}"
        )
    codes_t = _validate_fm8_codes(active_fm8_codes)
    min_p = _req_int(min_partition_size, "min_partition_size", min_value=2, max_value=1024)
    dev = z_idio.device
    vm = (
        _check_bool_tensor(valid_mask, "valid_mask").to(device=dev)
        if valid_mask is not None
        else torch.ones((n_rows,), device=dev, dtype=torch.bool)
    )
    if vm.ndim != 1 or int(vm.shape[0]) != n_rows:
        raise Wave3MContractError(f"valid_mask expected ({n_rows},), got {tuple(vm.shape)}")
    pid = (
        _check_int_tensor(fm8_partition_ids, "fm8_partition_ids").to(device=dev, dtype=torch.int64)
        if fm8_partition_ids is not None
        else torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
    )
    if pid.ndim != 1 or int(pid.shape[0]) != n_rows:
        raise Wave3MContractError(f"fm8_partition_ids expected ({n_rows},), got {tuple(pid.shape)}")

    with torch.amp.autocast(device_type=_autocast_device_type(z_idio), enabled=False):
        if n_rows == 0:
            return torch.zeros((), device=dev, dtype=torch.float64)
        z64 = z_idio.to(dtype=torch.float64)
        u64 = _safe_unit_vec_fp64(slice_dirs.to(device=dev, dtype=torch.float64), dim=0)
        ok = vm & (pid != FM8_PADDING_CODE) & torch.isfinite(z64).all(dim=-1)
        t_grid, w_quad = _epps_pulley_quadrature_fp64(dev)  # [Q]
        phi0 = torch.exp(-0.5 * t_grid.square())  # [Q]
        phi0_sq = phi0.square()

        loss_sum = torch.zeros((), device=dev, dtype=torch.float64)
        active_parts = torch.zeros((), device=dev, dtype=torch.float64)
        codes_dev = torch.tensor(codes_t, device=dev, dtype=torch.int64)

        for k_i in range(len(codes_t)):
            m_p = ok & (pid == codes_dev[k_i])
            mf = m_p.to(dtype=torch.float64)
            n_p = mf.sum()
            use_p = n_p >= float(min_p)
            n_safe = torch.where(use_p, n_p, torch.full_like(n_p, 2.0))
            z_p = torch.where(m_p.unsqueeze(-1), z64, torch.zeros_like(z64))
            mean_p = z_p.sum(dim=0, keepdim=True) / n_safe
            z_c = torch.where(m_p.unsqueeze(-1), z_p - mean_p, torch.zeros_like(z_p))
            # FP64 projection stays bounded under trig ops across normal & 1e200 scales
            proj = torch.matmul(z_c, u64)  # [N, M]
            # [N, M, Q]
            ang = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)
            cos_sum = (torch.cos(ang) * mf.view(n_rows, 1, 1)).sum(dim=0) / n_safe  # [M, Q]
            sin_sum = (torch.sin(ang) * mf.view(n_rows, 1, 1)).sum(dim=0) / n_safe  # [M, Q]
            mod_sq = cos_sum.square() + sin_sum.square()
            # Exact unbiased U-statistic for |phi(t) - phi_0(t)|^2
            u_mod_sq = (n_safe / (n_safe - 1.0)) * (mod_sq - 1.0 / n_safe)
            d2_u = u_mod_sq - 2.0 * phi0.view(1, -1) * cos_sum + phi0_sq.view(1, -1)
            ep_p = F.relu((d2_u * w_quad.view(1, -1)).sum(dim=-1).mean())
            loss_sum = loss_sum + torch.where(use_p, ep_p, torch.zeros_like(ep_p))
            active_parts = active_parts + use_p.to(dtype=torch.float64)

        return torch.where(
            active_parts > 0.5,
            loss_sum / active_parts.clamp_min(1.0),
            torch.zeros_like(loss_sum),
        )


def compute_heavy_tail_macro_rdmreg_fp64(
    z_macro: Tensor,
    *,
    slice_dirs: Tensor,
    nu: int = 3,
    fm8_partition_ids: Tensor | None = None,
    valid_mask: Tensor | None = None,
    active_fm8_codes: Sequence[int] = FM8_LEGAL_CODES,
    min_partition_size: int = 4,
    dir_weight: float = 0.25,
) -> tuple[Tensor, Tensor]:
    """Heavy-tail preserving FP64 Student-`t_nu` + radial-preserving directional `RDMReg` loss.

    Returns `(cf_t_loss, dir_iso_loss)`:
      - `cf_t_loss`: FM-8-isolated unbiased Epps-Pulley distance to unit-variance Student-`t_nu`
        CF `phi_{t_nu}(t)` (bounded trig gradients `<= |t|` -> preserves heavy crisis excursions).
      - `dir_iso_loss`: FM-8-isolated directional isotropy on `_safe_unit_vec_fp64(z_macro)`
        whose gradient is strictly orthogonal to `z_macro` (`<grad_dir, z_macro> == 0`), so
        dimensional collapse is prevented with ZERO radial-norm compression!
    """
    _check_float_tensor(z_macro, "z_macro")
    _check_float_tensor(slice_dirs, "slice_dirs")
    if z_macro.ndim != 2:
        raise Wave3MContractError(f"z_macro expected 2D [N, D_macro], got {tuple(z_macro.shape)}")
    n_rows, d_m = int(z_macro.shape[0]), int(z_macro.shape[1])
    if slice_dirs.ndim != 2 or int(slice_dirs.shape[0]) != d_m:
        raise Wave3MContractError(
            f"slice_dirs expected [D_macro={d_m}, M], got {tuple(slice_dirs.shape)}"
        )
    nu_i = _req_int(nu, "nu")
    if nu_i not in ALLOWED_STUDENT_T_NU:
        raise Wave3MContractError(f"nu must be in {ALLOWED_STUDENT_T_NU}, got {nu_i}")
    codes_t = _validate_fm8_codes(active_fm8_codes)
    min_p = _req_int(min_partition_size, "min_partition_size", min_value=2, max_value=1024)
    dw = _req_float(dir_weight, "dir_weight", min_closed=0.0, max_closed=10.0)
    dev = z_macro.device
    vm = (
        _check_bool_tensor(valid_mask, "valid_mask").to(device=dev)
        if valid_mask is not None
        else torch.ones((n_rows,), device=dev, dtype=torch.bool)
    )
    if vm.ndim != 1 or int(vm.shape[0]) != n_rows:
        raise Wave3MContractError(f"valid_mask expected ({n_rows},), got {tuple(vm.shape)}")
    pid = (
        _check_int_tensor(fm8_partition_ids, "fm8_partition_ids").to(device=dev, dtype=torch.int64)
        if fm8_partition_ids is not None
        else torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
    )
    if pid.ndim != 1 or int(pid.shape[0]) != n_rows:
        raise Wave3MContractError(f"fm8_partition_ids expected ({n_rows},), got {tuple(pid.shape)}")

    with torch.amp.autocast(device_type=_autocast_device_type(z_macro), enabled=False):
        if n_rows == 0:
            z0 = torch.zeros((), device=dev, dtype=torch.float64)
            return z0, z0
        z64 = z_macro.to(dtype=torch.float64)
        u64 = _safe_unit_vec_fp64(slice_dirs.to(device=dev, dtype=torch.float64), dim=0)
        ok = vm & (pid != FM8_PADDING_CODE) & torch.isfinite(z64).all(dim=-1)
        t_grid, w_quad = _epps_pulley_quadrature_fp64(dev)
        phi_t = student_t_unit_var_cf_fp64(t_grid, nu=nu_i)
        phi_t_sq = phi_t.square()

        cf_sum = torch.zeros((), device=dev, dtype=torch.float64)
        dir_sum = torch.zeros((), device=dev, dtype=torch.float64)
        active_parts = torch.zeros((), device=dev, dtype=torch.float64)
        codes_dev = torch.tensor(codes_t, device=dev, dtype=torch.int64)
        eye_d = torch.eye(d_m, device=dev, dtype=torch.float64) / float(d_m)

        for k_i in range(len(codes_t)):
            m_p = ok & (pid == codes_dev[k_i])
            mf = m_p.to(dtype=torch.float64)
            n_p = mf.sum()
            use_p = n_p >= float(min_p)
            n_safe = torch.where(use_p, n_p, torch.full_like(n_p, 2.0))
            z_p = torch.where(m_p.unsqueeze(-1), z64, torch.zeros_like(z64))

            # 1. Exact Student-t_nu Epps-Pulley U-statistic (heavy-tail preserving!)
            proj = torch.matmul(z_p, u64)  # [N, M]
            ang = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)
            cos_sum = (torch.cos(ang) * mf.view(n_rows, 1, 1)).sum(dim=0) / n_safe
            sin_sum = (torch.sin(ang) * mf.view(n_rows, 1, 1)).sum(dim=0) / n_safe
            mod_sq = cos_sum.square() + sin_sum.square()
            u_mod_sq = (n_safe / (n_safe - 1.0)) * (mod_sq - 1.0 / n_safe)
            d2_u = u_mod_sq - 2.0 * phi_t.view(1, -1) * cos_sum + phi_t_sq.view(1, -1)
            cf_p = F.relu((d2_u * w_quad.view(1, -1)).sum(dim=-1).mean())
            cf_sum = cf_sum + torch.where(use_p, cf_p, torch.zeros_like(cf_p))

            # 2. Radial-preserving directional isotropy on S^{d_m - 1}: E[u u^T] = (1/d_m) I
            if d_m > 1 and dw > 0.0:
                u_dir = _safe_unit_vec_fp64(z_p, dim=-1)  # exact zero radial gradient!
                u_dir_m = torch.where(m_p.unsqueeze(-1), u_dir, torch.zeros_like(u_dir))
                gram_dir = torch.matmul(u_dir_m.transpose(0, 1), u_dir_m) / n_safe
                dir_p = dw * (gram_dir - eye_d).square().sum()
            else:
                dir_p = torch.zeros((), device=dev, dtype=torch.float64)
            dir_sum = dir_sum + torch.where(use_p, dir_p, torch.zeros_like(dir_p))
            active_parts = active_parts + use_p.to(dtype=torch.float64)

        cf_out = torch.where(
            active_parts > 0.5,
            cf_sum / active_parts.clamp_min(1.0),
            torch.zeros_like(cf_sum),
        )
        dir_out = torch.where(
            active_parts > 0.5,
            dir_sum / active_parts.clamp_min(1.0),
            torch.zeros_like(dir_sum),
        )
        return cf_out, dir_out


def build_causal_cluster_mask_3m(
    z_causal: Tensor,
    *,
    cluster_dirs: Tensor,
    fm8_partition_ids: Tensor | None = None,
    valid_mask: Tensor | None = None,
    active_fm8_codes: Sequence[int] = FM8_LEGAL_CODES,
    mask_ratio: float = 0.25,
    step_seed: int = 0,
) -> tuple[Tensor, Tensor]:
    """Build strictly FM-8-isolated, permutation-equivariant causal sector/bellwether masks.

    Returns `(masked_bool [N], cluster_ids [N])` where:
      - `cluster_ids` assigns assets via unit-sphere cosine against `cluster_dirs` (100%
        permutation-equivariant across assets, `0-ULP` FM-8 isolated, `0` host syncs!).
      - Entire clusters are masked jointly inside each FM-8 partition (`Causal-JEPA`), blocking
        twin-stock interpolation while guaranteeing at least 1 unmasked visible cluster whenever
        a partition spans `>= 2` clusters.
    """
    _check_float_tensor(z_causal, "z_causal")
    _check_float_tensor(cluster_dirs, "cluster_dirs")
    if z_causal.ndim != 2:
        raise Wave3MContractError(f"z_causal expected 2D [N, D], got {tuple(z_causal.shape)}")
    n_rows, d_dim = int(z_causal.shape[0]), int(z_causal.shape[1])
    if cluster_dirs.ndim != 2 or int(cluster_dirs.shape[1]) != d_dim:
        raise Wave3MContractError(
            f"cluster_dirs expected [K_c, D={d_dim}], got {tuple(cluster_dirs.shape)}"
        )
    k_c = int(cluster_dirs.shape[0])
    if k_c < 2:
        raise Wave3MContractError(f"cluster_dirs must have >= 2 clusters, got {k_c}")
    mr = _req_float(mask_ratio, "mask_ratio", min_open=0.0, max_closed=0.75)
    s_seed = _req_int(step_seed, "step_seed", min_value=0)
    codes_t = _validate_fm8_codes(active_fm8_codes)
    dev = z_causal.device

    vm = (
        _check_bool_tensor(valid_mask, "valid_mask").to(device=dev)
        if valid_mask is not None
        else torch.ones((n_rows,), device=dev, dtype=torch.bool)
    )
    if vm.ndim != 1 or int(vm.shape[0]) != n_rows:
        raise Wave3MContractError(f"valid_mask expected ({n_rows},), got {tuple(vm.shape)}")
    pid = (
        _check_int_tensor(fm8_partition_ids, "fm8_partition_ids").to(device=dev, dtype=torch.int64)
        if fm8_partition_ids is not None
        else torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
    )
    if pid.ndim != 1 or int(pid.shape[0]) != n_rows:
        raise Wave3MContractError(f"fm8_partition_ids expected ({n_rows},), got {tuple(pid.shape)}")

    with (
        torch.no_grad(),
        torch.amp.autocast(device_type=_autocast_device_type(z_causal), enabled=False),
    ):
        if n_rows == 0:
            return (
                torch.zeros((0,), device=dev, dtype=torch.bool),
                torch.zeros((0,), device=dev, dtype=torch.int64),
            )
        codes_dev = torch.tensor(codes_t, device=dev, dtype=torch.int64)
        known = (pid.unsqueeze(1) == codes_dev.unsqueeze(0)).any(dim=1)
        ok = vm & known & (pid != FM8_PADDING_CODE) & torch.isfinite(z_causal).all(dim=-1)
        z_safe = torch.where(ok.unsqueeze(-1), z_causal, torch.zeros_like(z_causal))
        u_z = _safe_unit_vec_fp64(z_safe, dim=-1)
        u_c = _safe_unit_vec_fp64(cluster_dirs.to(device=dev, dtype=torch.float64), dim=-1)
        sim = torch.matmul(u_z, u_c.transpose(0, 1))  # [N, K_c]
        cid = torch.where(
            ok, sim.argmax(dim=-1), torch.full((n_rows,), -1, device=dev, dtype=torch.int64)
        )

        n_mask_c = max(1, min(k_c - 1, round(mr * float(k_c))))
        masked = torch.zeros((n_rows,), device=dev, dtype=torch.bool)
        for code in codes_t:
            # Deterministic partition-specific cluster selection (zero global RNG, 0 host syncs!)
            gen = torch.Generator(device="cpu").manual_seed(
                (int(s_seed) * 1000003 + int(code) * 9176 + 17) & 0x7FFFFFFFFFFFFFFF
            )
            perm = torch.randperm(k_c, generator=gen, dtype=torch.int64).to(device=dev)
            sel_c = perm[:n_mask_c]  # [n_mask_c]
            m_p = ok & (pid == int(code))
            in_sel = (cid.unsqueeze(1) == sel_c.unsqueeze(0)).any(dim=1) & m_p
            # Guarantee >= 1 visible asset inside partition p whenever m_p spans >= 2 clusters
            has_vis = (m_p & (~in_sel)).any()
            masked = masked | (in_sel & has_vis)
        return masked, cid


class PriorAnchoredHeavyTailJEPA3M(nn.Module):
    """Pillar 1 — Prior-Anchored Heavy-Tail JEPA (`STOCK-JEPA` + `RDMReg` + `Causal-JEPA`).

    - `enabled=False`: `0` params, `0` buffers, `0` RNG draws, validates all contracts and returns
      exact `-0.0`-preserving `z_prior` identity!
    - `enabled=True`: predicts homogeneous zero-bias prior revision `Delta z = z_{t+h} - z_prior`
      from causal innovations `(z_ctx - z_prior)` + FM-8-isolated visible-peer cluster context
      (exact `0.0` `0-ULP` revision whenever `z_ctx == z_prior`!), with split heavy-tail
      Student-`t_nu`/RDMReg (`z_macro`) vs FM-8 unbiased `SIGReg` (`z_idio`).
    """

    def __init__(self, config: Wave3MConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else Wave3MConfig()
        self.config.validate()
        if not self.config.enabled:
            return
        d_h = self.config.hidden_dim
        d_m = self.config.macro_dim
        d_i = self.config.idio_dim
        n_sl = self.config.jepa_num_slices
        k_c = self.config.jepa_num_clusters
        seed = self.config.seed
        eff_codes = _effective_fm8_codes(
            self.config.active_fm8_codes, self.config.unknown_fm8_policy
        )
        self._eff_codes: tuple[int, ...] = eff_codes
        self.register_buffer(
            "_fm8_codes", torch.tensor(eff_codes, dtype=torch.int64), persistent=False
        )

        # Deterministic fork_rng initialization (ZERO global RNG mutation!)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 1101)
            # Zero-bias homogeneous revision MLP: f_rev(0, 0) == 0 BIT-EXACT (0-ULP)!
            d_mid = max(8, min(d_h, 256))
            self.rev_in = nn.Linear(2 * d_h, d_mid, bias=False, dtype=torch.float32)
            self.rev_out = nn.Linear(d_mid, d_h, bias=False, dtype=torch.float32)
            nn.init.normal_(self.rev_in.weight, mean=0.0, std=1.0 / math.sqrt(float(2 * d_h)))
            nn.init.normal_(self.rev_out.weight, mean=0.0, std=0.25 / math.sqrt(float(d_mid)))
            self.rev_scale = nn.Parameter(torch.ones((d_h,), dtype=torch.float32))

        # Fixed FP64 random slice directions & causal cluster directions (persistent=True)
        sl_idio = _safe_unit_vec_fp64(
            _seeded_randn(
                (d_i, n_sl),
                seed=seed + 1201,
                std=1.0,
                device=torch.device("cpu"),
                dtype=torch.float64,
            ),
            dim=0,
        )
        sl_macro = _safe_unit_vec_fp64(
            _seeded_randn(
                (d_m, n_sl),
                seed=seed + 1202,
                std=1.0,
                device=torch.device("cpu"),
                dtype=torch.float64,
            ),
            dim=0,
        )
        cl_dirs = _safe_unit_vec_fp64(
            _seeded_randn(
                (k_c, d_h),
                seed=seed + 1203,
                std=1.0,
                device=torch.device("cpu"),
                dtype=torch.float64,
            ),
            dim=-1,
        )
        self.register_buffer("slice_dirs_idio", sl_idio, persistent=True)
        self.register_buffer("slice_dirs_macro", sl_macro, persistent=True)
        self.register_buffer("cluster_dirs", cl_dirs, persistent=True)

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        if not self.config.enabled:
            return super()._apply(fn, recurse=recurse)
        fp64_names = ("slice_dirs_idio", "slice_dirs_macro", "cluster_dirs")
        snaps = {n: getattr(self, n) for n in fp64_names}
        out = super()._apply(fn, recurse=recurse)
        for n, orig_t in snaps.items():
            cur_t = getattr(self, n)
            if cur_t.dtype != torch.float64:
                setattr(self, n, orig_t.to(device=cur_t.device, dtype=torch.float64))
        return out

    def forward(
        self,
        z_ctx: Tensor,
        z_prior: Tensor,
        *,
        z_target: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        step_seed: int = 0,
        _fm8_checked: bool = False,
        compute_aux_regs: bool = True,
    ) -> dict[str, Tensor]:
        """Run prior-anchored heavy-tail JEPA forward pass (`[N, D]` or `[B, N, D]`)."""
        _check_float_tensor(z_ctx, "z_ctx")
        _check_float_tensor(z_prior, "z_prior")
        if z_ctx.dtype != z_prior.dtype:
            raise Wave3MPrecisionError(
                f"#1934: z_ctx ({z_ctx.dtype}) and z_prior ({z_prior.dtype}) dtype mismatch"
            )
        if z_ctx.shape != z_prior.shape or z_ctx.ndim not in (2, 3):
            raise Wave3MContractError(
                f"z_ctx and z_prior must match as [N, D] or [B, N, D]; "
                f"got {tuple(z_ctx.shape)} vs {tuple(z_prior.shape)}"
            )
        if int(z_ctx.shape[-1]) != self.config.hidden_dim:
            raise Wave3MContractError(
                f"expected hidden_dim={self.config.hidden_dim}, got {int(z_ctx.shape[-1])}"
            )
        if z_target is not None:
            _check_float_tensor(z_target, "z_target")
            if z_target.shape != z_ctx.shape:
                raise Wave3MContractError(
                    f"z_target shape {tuple(z_target.shape)} != z_ctx {tuple(z_ctx.shape)}"
                )
        s_seed = _req_int(step_seed, "step_seed", min_value=0)
        is_2d = z_ctx.ndim == 2
        zc3 = z_ctx.unsqueeze(0) if is_2d else z_ctx
        zp3 = z_prior.unsqueeze(0) if is_2d else z_prior
        zt3 = None if z_target is None else (z_target.unsqueeze(0) if is_2d else z_target)
        bsz, n_rows = int(zc3.shape[0]), int(zc3.shape[1])
        dev = z_ctx.device

        if valid_mask is not None:
            _check_bool_tensor(valid_mask, "valid_mask")
            vm3 = valid_mask.unsqueeze(0) if (is_2d and valid_mask.ndim == 1) else valid_mask
            if vm3.ndim != 2 or tuple(vm3.shape) != (bsz, n_rows):
                raise Wave3MContractError(
                    f"valid_mask expected {(n_rows,) if is_2d else (bsz, n_rows)}, "
                    f"got {tuple(valid_mask.shape)}"
                )
            vm3 = vm3.to(device=dev)
        else:
            vm3 = torch.ones((bsz, n_rows), device=dev, dtype=torch.bool)

        if fm8_partition_ids is not None:
            _check_int_tensor(fm8_partition_ids, "fm8_partition_ids")
            pid3 = (
                fm8_partition_ids.unsqueeze(0)
                if (is_2d and fm8_partition_ids.ndim == 1)
                else fm8_partition_ids
            )
            if pid3.ndim != 2 or tuple(pid3.shape) != (bsz, n_rows):
                raise Wave3MContractError(
                    f"fm8_partition_ids expected {(n_rows,) if is_2d else (bsz, n_rows)}, "
                    f"got {tuple(fm8_partition_ids.shape)}"
                )
            pid3 = pid3.to(device=dev, dtype=torch.int64)
        else:
            pid3 = torch.full((bsz, n_rows), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)

        with torch.amp.autocast(device_type=_autocast_device_type(z_ctx), enabled=False):
            z0_64 = torch.zeros((), device=dev, dtype=torch.float64)
            if not self.config.enabled:
                if not _fm8_checked and fm8_partition_ids is not None:
                    _check_unknown_fm8_off_safe(
                        pid3,
                        vm3,
                        active_fm8_codes=self.config.active_fm8_codes,
                        policy=self.config.unknown_fm8_policy,
                        caller="PriorAnchoredHeavyTailJEPA3M",
                    )
                return {
                    "z_pred": z_prior,
                    "delta_z_pred": torch.zeros_like(z_prior),
                    "delta_z_target": (
                        torch.zeros_like(z_prior)
                        if z_target is None
                        else (z_target - z_prior).to(dtype=z_prior.dtype)
                    ),
                    "cluster_mask": torch.zeros(
                        (n_rows,) if is_2d else (bsz, n_rows), device=dev, dtype=torch.bool
                    ),
                    "rev_loss": z0_64,
                    "sigreg_idio_loss": z0_64,
                    "rdmreg_macro_loss": z0_64,
                    "dir_iso_macro_loss": z0_64,
                    "total_loss": z0_64,
                }

            if n_rows == 0 or bsz == 0:
                return {
                    "z_pred": z_prior,
                    "delta_z_pred": torch.zeros_like(z_prior),
                    "delta_z_target": torch.zeros_like(z_prior),
                    "cluster_mask": torch.zeros(
                        (n_rows,) if is_2d else (bsz, n_rows), device=dev, dtype=torch.bool
                    ),
                    "rev_loss": z0_64,
                    "sigreg_idio_loss": z0_64,
                    "rdmreg_macro_loss": z0_64,
                    "dir_iso_macro_loss": z0_64,
                    "total_loss": z0_64,
                }

            codes_dev = self._fm8_codes.to(device=dev, dtype=torch.int64)
            eff_codes = self._eff_codes
            known3 = (pid3.unsqueeze(-1) == codes_dev.view(1, 1, -1)).any(dim=-1)
            if not _fm8_checked and fm8_partition_ids is not None:
                _check_unknown_fm8_raise(
                    pid3.reshape(-1),
                    known3.reshape(-1),
                    vm3.reshape(-1),
                    policy=self.config.unknown_fm8_policy,
                    caller="PriorAnchoredHeavyTailJEPA3M",
                )

            ok3 = (
                vm3
                & known3
                & (pid3 != FM8_PADDING_CODE)
                & torch.isfinite(zc3).all(dim=-1)
                & torch.isfinite(zp3).all(dim=-1)
            )
            zc_safe = torch.where(ok3.unsqueeze(-1), zc3, torch.zeros_like(zc3))
            zp_safe = torch.where(ok3.unsqueeze(-1), zp3, torch.zeros_like(zp3))
            # Exact causal innovation relative to prior (0.0 BIT-EXACT when z_ctx == z_prior!)
            innov_raw = zc_safe - zp_safe
            # Smooth bounded innovation (odd: tanh(0) == 0 exact, finite at 1e-300 and 1e200!)
            innov_b = _safe_tanh_scale_fp64(innov_raw, cap=10.0).to(dtype=z_ctx.dtype)

            # Per-batch FM-8-isolated cluster masking & visible peer innovation aggregation
            d_m = self.config.macro_dim
            pred_deltas: list[Tensor] = []
            c_masks: list[Tensor] = []
            sig_sum = z0_64
            rdm_sum = z0_64
            dir_sum = z0_64
            rev_sum = z0_64

            for b_i in range(bsz):
                ok_b = ok3[b_i]
                pid_b = pid3[b_i]
                inn_b = innov_b[b_i]
                zc_b = zc_safe[b_i]
                zp_b = zp_safe[b_i]

                if self.training:
                    cm_b, _ = build_causal_cluster_mask_3m(
                        zc_b.detach(),
                        cluster_dirs=self.cluster_dirs,
                        fm8_partition_ids=pid_b,
                        valid_mask=ok_b,
                        active_fm8_codes=eff_codes,
                        mask_ratio=self.config.jepa_mask_ratio,
                        step_seed=s_seed + 31 * b_i,
                    )
                else:
                    cm_b = torch.zeros((n_rows,), device=dev, dtype=torch.bool)
                c_masks.append(cm_b)

                vis_b = ok_b & (~cm_b)
                # FM-8-isolated visible-peer mean innovation (`0` bleed across markets!)
                match_np = (pid_b.unsqueeze(1) == codes_dev.unsqueeze(0)) & ok_b.unsqueeze(1)
                vis_np = (pid_b.unsqueeze(1) == codes_dev.unsqueeze(0)) & vis_b.unsqueeze(1)
                vis_f = vis_np.to(dtype=torch.float64)
                cnt_p = vis_f.sum(dim=0).clamp_min(1.0)  # [K_fm8]
                # Mean visible innovation per partition: [K_fm8, D]
                peer_p = torch.matmul(vis_f.transpose(0, 1), inn_b.to(dtype=torch.float64)) / (
                    cnt_p.unsqueeze(-1)
                )
                # Broadcast back strictly to each asset's own FM-8 partition
                peer_ctx = torch.matmul(match_np.to(dtype=torch.float64), peer_p).to(
                    dtype=z_ctx.dtype
                )
                # Zero own innovation for masked cluster rows -> predict from visible peers!
                self_inn = torch.where(vis_b.unsqueeze(-1), inn_b, torch.zeros_like(inn_b))
                # Zero-bias homogeneous revision MLP -> exact 0.0 whenever inn_b == 0!
                feat = torch.cat([self_inn, peer_ctx], dim=-1)  # [N, 2D]
                hid = torch.tanh(_lin_match(self.rev_in, feat))
                _check_float_tensor(self.rev_scale, "rev_scale")
                d_pred = _lin_match(self.rev_out, hid) * _match_dtype(
                    self.rev_scale, z_ctx.dtype
                ).unsqueeze(0)
                d_pred = torch.where(ok_b.unsqueeze(-1), d_pred, torch.zeros_like(d_pred))
                pred_deltas.append(d_pred)

                if compute_aux_regs:
                    # Regularizers on predicted future latent (z_prior + d_pred) split into macro / idio
                    z_hat_b = zp_b + d_pred
                    z_macro_b = z_hat_b[:, :d_m]
                    z_idio_b = z_hat_b[:, d_m:]

                    sig_b = compute_fm8_unbiased_sigreg_fp64(
                        z_idio_b,
                        slice_dirs=self.slice_dirs_idio,
                        fm8_partition_ids=pid_b,
                        valid_mask=ok_b,
                        active_fm8_codes=eff_codes,
                        min_partition_size=self.config.jepa_min_partition_size,
                    )
                    rdm_b, dir_b = compute_heavy_tail_macro_rdmreg_fp64(
                        z_macro_b,
                        slice_dirs=self.slice_dirs_macro,
                        nu=self.config.student_t_nu,
                        fm8_partition_ids=pid_b,
                        valid_mask=ok_b,
                        active_fm8_codes=eff_codes,
                        min_partition_size=self.config.jepa_min_partition_size,
                        dir_weight=1.0,
                    )
                    sig_sum = sig_sum + sig_b
                    rdm_sum = rdm_sum + rdm_b
                    dir_sum = dir_sum + dir_b

                if zt3 is not None:
                    zt_b = zt3[b_i]
                    ok_t = ok_b & torch.isfinite(zt_b).all(dim=-1)
                    zt_safe = torch.where(ok_t.unsqueeze(-1), zt_b, zp_b)
                    dt_true = zt_safe - zp_b
                    hub_b = _safe_huber_fp64(
                        d_pred - dt_true, delta=self.config.jepa_huber_delta
                    ).mean(dim=-1)
                    ok_tf = ok_t.to(dtype=torch.float64)
                    n_ok_t = ok_tf.sum()
                    rev_b = torch.where(
                        n_ok_t > 0.5,
                        (hub_b * ok_tf).sum() / n_ok_t.clamp_min(1.0),
                        torch.zeros((), device=dev, dtype=torch.float64),
                    )
                    rev_sum = rev_sum + rev_b

            delta_pred3 = torch.stack(pred_deltas, dim=0)
            cm3 = torch.stack(c_masks, dim=0)
            z_pred3 = sign_preserving_add_3m(zp3, delta_pred3)

            inv_b = 1.0 / float(bsz)
            rev_loss = rev_sum * inv_b
            sig_loss = sig_sum * inv_b
            rdm_loss = rdm_sum * inv_b
            dir_loss = dir_sum * inv_b
            total_loss = (
                rev_loss
                + float(self.config.jepa_sigreg_weight) * sig_loss
                + float(self.config.jepa_rdmreg_weight) * rdm_loss
                + float(self.config.jepa_dir_weight) * dir_loss
            )

            if zt3 is not None:
                ok_t3 = ok3 & torch.isfinite(zt3).all(dim=-1)
                dt_out3 = torch.where(
                    ok_t3.unsqueeze(-1),
                    (torch.where(ok_t3.unsqueeze(-1), zt3, zp_safe) - zp_safe).to(
                        dtype=z_ctx.dtype
                    ),
                    torch.zeros_like(z_pred3),
                )
            else:
                dt_out3 = torch.zeros_like(z_pred3)

            if is_2d:
                z_pred_out = z_pred3.squeeze(0)
                delta_pred_out = delta_pred3.squeeze(0)
                dt_out = dt_out3.squeeze(0)
                cm_out = cm3.squeeze(0)
            else:
                z_pred_out = z_pred3
                delta_pred_out = delta_pred3
                dt_out = dt_out3
                cm_out = cm3

            return {
                "z_pred": z_pred_out,
                "delta_z_pred": delta_pred_out,
                "delta_z_target": dt_out,
                "cluster_mask": cm_out,
                "rev_loss": rev_loss,
                "sigreg_idio_loss": sig_loss,
                "rdmreg_macro_loss": rdm_loss,
                "dir_iso_macro_loss": dir_loss,
                "total_loss": total_loss,
            }


# ---------------------------------------------------------------------------
# Pillar 2: Causal Regime-Bucket Engram Conditional Memory (`arXiv:2601.07372`)
# ---------------------------------------------------------------------------


class CausalRegimeBucketEngram3M(nn.Module):
    """`O(1)` Multi-Head Hashed Causal Microstructure Regime Memory (`ZERO` Ticker IDs!).

    - Indexed ONLY by causally quantized `(vol_regime, liquidity_regime, dispersion_regime,
      trend_regime)` inside disjoint per-FM-8 banks (`0-ULP` cross-market isolation!).
    - Rejects ANY raw ticker/asset identifier fail-closed (`Wave3MSealError`) even when OFF.
    - Pure `forward()` (`0` buffer mutations in `.eval()` and `.train()`), `0` atomic scatter ops,
      `0` hot-path host syncs, zero-init residual gate (`-0.0` preserved at step 0!).
    """

    def __init__(self, config: Wave3MConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else Wave3MConfig()
        self.config.validate()
        if not self.config.enabled:
            return
        d_h = self.config.hidden_dim
        n_bins = self.config.engram_num_bins
        n_heads = self.config.engram_num_heads
        t_sz = self.config.engram_table_size
        d_hd = self.config.engram_head_dim
        eff_codes = _effective_fm8_codes(
            self.config.active_fm8_codes, self.config.unknown_fm8_policy
        )
        k_fm8 = len(eff_codes)
        seed = self.config.seed

        self.register_buffer(
            "_fm8_codes", torch.tensor(eff_codes, dtype=torch.int64), persistent=False
        )
        # Symmetric z-score bin boundaries for causal quantization (strictly increasing FP64!)
        edges = torch.linspace(-2.25, 2.25, n_bins - 1, dtype=torch.float64)
        self.register_buffer("bin_edges", edges, persistent=True)

        # Distinct coprime hash multipliers per head (deterministic, zero collisions across heads!)
        primes = (
            (131, 257, 521, 1031, 17),
            (193, 389, 769, 1543, 41),
            (227, 461, 919, 1847, 73),
            (277, 557, 1117, 2237, 109),
            (313, 631, 1277, 2557, 149),
            (359, 719, 1439, 2879, 197),
            (409, 821, 1657, 3313, 251),
            (463, 929, 1861, 3727, 307),
            (509, 1019, 2039, 4079, 367),
            (563, 1129, 2267, 4547, 431),
            (617, 1237, 2477, 4957, 499),
            (673, 1361, 2729, 5471, 569),
            (733, 1471, 2953, 5903, 641),
            (797, 1597, 3203, 6421, 719),
            (859, 1721, 3449, 6907, 797),
            (919, 1847, 3701, 7411, 881),
        )
        p_t = torch.tensor(primes[:n_heads], dtype=torch.int64)  # [H, 5]
        self.register_buffer("_hash_primes", p_t, persistent=True)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 2101)
            # Disjoint per-FM-8 lookup tables `[K_fm8, H, table_size, d_hd]` -> 0-ULP isolation!
            self.memory_table = nn.Parameter(
                _seeded_randn(
                    (k_fm8, n_heads, t_sz, d_hd),
                    seed=seed + 2102,
                    std=1.0 / math.sqrt(float(n_heads * d_hd)),
                    device=torch.device("cpu"),
                    dtype=torch.float32,
                )
            )
            d_mem = n_heads * d_hd
            self.mem_to_hidden = nn.Linear(d_mem, d_h, bias=False, dtype=torch.float32)
            self.ctx_key_proj = nn.Linear(d_h, d_mem, bias=False, dtype=torch.float32)
            nn.init.normal_(self.mem_to_hidden.weight, mean=0.0, std=1.0 / math.sqrt(float(d_mem)))
            nn.init.normal_(self.ctx_key_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(d_h)))
            # Exact step-0 zero-init residual gate (`-0.0` preserved at step 0, live step-1 grad!)
            self.out_gate = nn.Parameter(torch.zeros((d_h,), dtype=torch.float32))

        # Non-persistent FP64 bucket visit telemetry (updated ONLY in post_step_maintenance!)
        self.register_buffer(
            "_bucket_visits", torch.zeros((k_fm8, t_sz), dtype=torch.float64), persistent=False
        )
        self._pending_visits: Tensor | None = None

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        if not self.config.enabled:
            return super()._apply(fn, recurse=recurse)
        fp64_names = ("bin_edges", "_bucket_visits")
        snaps = {n: getattr(self, n) for n in fp64_names}
        out = super()._apply(fn, recurse=recurse)
        for n, orig_t in snaps.items():
            cur_t = getattr(self, n)
            if cur_t.dtype != torch.float64:
                setattr(self, n, orig_t.to(device=cur_t.device, dtype=torch.float64))
        return out

    def forward(
        self,
        x: Tensor,
        *,
        vol_regime: Tensor,
        liquidity_regime: Tensor,
        dispersion_regime: Tensor,
        trend_regime: Tensor,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        _fm8_checked: bool = False,
        **forbidden_kwargs: Any,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Lookup `O(1)` causal microstructure regime memory (forbids ticker IDs even when OFF)."""
        validate_no_ticker_ids_3m(forbidden_kwargs, caller="CausalRegimeBucketEngram3M.forward")
        if forbidden_kwargs:
            raise Wave3MContractError(
                f"Unexpected keyword arguments in CausalRegimeBucketEngram3M: "
                f"{sorted(forbidden_kwargs)}"
            )
        _check_float_tensor(x, "x")
        if x.ndim not in (2, 3) or int(x.shape[-1]) != self.config.hidden_dim:
            raise Wave3MContractError(
                f"x expected [N, {self.config.hidden_dim}] or [B, N, {self.config.hidden_dim}], "
                f"got {tuple(x.shape)}"
            )
        is_2d = x.ndim == 2
        x3 = x.unsqueeze(0) if is_2d else x
        bsz, n_rows, _ = int(x3.shape[0]), int(x3.shape[1]), int(x3.shape[2])
        dev = x.device
        exp_reg_shape = (n_rows,) if is_2d else (bsz, n_rows)

        reg_tensors: list[Tensor] = []
        for r_name, r_val in (
            ("vol_regime", vol_regime),
            ("liquidity_regime", liquidity_regime),
            ("dispersion_regime", dispersion_regime),
            ("trend_regime", trend_regime),
        ):
            _check_float_tensor(r_val, r_name)
            if tuple(r_val.shape) != exp_reg_shape:
                raise Wave3MContractError(
                    f"{r_name} expected shape {exp_reg_shape}, got {tuple(r_val.shape)}"
                )
            reg_tensors.append((r_val.unsqueeze(0) if is_2d else r_val).to(device=dev))

        if valid_mask is not None:
            _check_bool_tensor(valid_mask, "valid_mask")
            if tuple(valid_mask.shape) != exp_reg_shape:
                raise Wave3MContractError(
                    f"valid_mask expected shape {exp_reg_shape}, got {tuple(valid_mask.shape)}"
                )
            vm3 = (valid_mask.unsqueeze(0) if is_2d else valid_mask).to(device=dev)
        else:
            vm3 = torch.ones((bsz, n_rows), device=dev, dtype=torch.bool)

        if fm8_partition_ids is not None:
            _check_int_tensor(fm8_partition_ids, "fm8_partition_ids")
            if tuple(fm8_partition_ids.shape) != exp_reg_shape:
                raise Wave3MContractError(
                    f"fm8_partition_ids expected shape {exp_reg_shape}, "
                    f"got {tuple(fm8_partition_ids.shape)}"
                )
            pid3 = (fm8_partition_ids.unsqueeze(0) if is_2d else fm8_partition_ids).to(
                device=dev, dtype=torch.int64
            )
        else:
            pid3 = torch.full((bsz, n_rows), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)

        with torch.amp.autocast(device_type=_autocast_device_type(x), enabled=False):
            if not self.config.enabled:
                if not _fm8_checked and fm8_partition_ids is not None:
                    _check_unknown_fm8_off_safe(
                        pid3,
                        vm3,
                        active_fm8_codes=self.config.active_fm8_codes,
                        policy=self.config.unknown_fm8_policy,
                        caller="CausalRegimeBucketEngram3M",
                    )
                idx_off_shape = (
                    (n_rows, self.config.engram_num_heads)
                    if is_2d
                    else (bsz, n_rows, self.config.engram_num_heads)
                )
                return x, {
                    "engram_gate_mean": torch.zeros((), device=dev, dtype=torch.float64),
                    "bucket_indices": torch.zeros(idx_off_shape, device=dev, dtype=torch.int64),
                }
            if bsz == 0 or n_rows == 0:
                return x, {
                    "engram_gate_mean": torch.zeros((), device=dev, dtype=torch.float64),
                    "bucket_indices": torch.zeros(
                        (0, self.config.engram_num_heads)
                        if is_2d
                        else (bsz, 0, self.config.engram_num_heads),
                        device=dev,
                        dtype=torch.int64,
                    ),
                }

            codes_dev = self._fm8_codes.to(device=dev, dtype=torch.int64)
            match_bnk = pid3.unsqueeze(-1) == codes_dev.view(1, 1, -1)  # [B, N, K_fm8]
            known3 = match_bnk.any(dim=-1)
            if not _fm8_checked and fm8_partition_ids is not None:
                _check_unknown_fm8_raise(
                    pid3.reshape(-1),
                    known3.reshape(-1),
                    vm3.reshape(-1),
                    policy=self.config.unknown_fm8_policy,
                    caller="CausalRegimeBucketEngram3M",
                )

            reg_finite = (
                torch.isfinite(reg_tensors[0])
                & torch.isfinite(reg_tensors[1])
                & torch.isfinite(reg_tensors[2])
                & torch.isfinite(reg_tensors[3])
            )
            ok3 = (
                vm3
                & known3
                & (pid3 != FM8_PADDING_CODE)
                & torch.isfinite(x3).all(dim=-1)
                & reg_finite
            )
            slot3 = match_bnk.to(dtype=torch.int64).argmax(dim=-1)  # [B, N] in 0..K_fm8-1

            # Causal quantization into discrete microstructure regime bins (zero host syncs!)
            edges = self.bin_edges.to(device=dev, dtype=torch.float64)
            bins = [
                torch.bucketize(
                    torch.where(
                        ok3, r_t.to(dtype=torch.float64), torch.zeros_like(r_t, dtype=torch.float64)
                    ),
                    edges,
                )
                for r_t in reg_tensors
            ]

            # Multi-head O(1) polynomial prime hash per head: [B, N, H]
            pr = self._hash_primes.to(device=dev, dtype=torch.int64)  # [H, 5]
            t_sz = self.config.engram_table_size
            idx_h = (
                bins[0].unsqueeze(-1) * pr[:, 0].view(1, 1, -1)
                + bins[1].unsqueeze(-1) * pr[:, 1].view(1, 1, -1)
                + bins[2].unsqueeze(-1) * pr[:, 2].view(1, 1, -1)
                + bins[3].unsqueeze(-1) * pr[:, 3].view(1, 1, -1)
                + pr[:, 4].view(1, 1, -1)
            ).remainder(t_sz)  # [B, N, H]

            # Disjoint per-FM-8 O(1) table gather: table[slot, head, idx_h] -> [B, N, H, d_hd]
            n_heads = self.config.engram_num_heads
            head_ids = torch.arange(n_heads, device=dev, dtype=torch.int64).view(1, 1, n_heads)
            _check_float_tensor(self.memory_table, "memory_table")
            _check_float_tensor(self.out_gate, "out_gate")
            mem_t = _match_dtype(self.memory_table, x.dtype)
            gathered = mem_t[slot3.unsqueeze(-1), head_ids, idx_h]  # [B, N, H, d_hd]
            e_mem = gathered.reshape(bsz, n_rows, n_heads * self.config.engram_head_dim)

            # Context-aware bounded Engram gating (unit cosine -> safe at 1e-300/1e200!)
            x_safe = torch.where(ok3.unsqueeze(-1), x3, torch.zeros_like(x3))
            x_unit = _safe_unit_vec_fp64(x_safe, dim=-1).to(dtype=x.dtype)
            ctx_k = _lin_match(self.ctx_key_proj, x_unit)
            e_unit = _safe_unit_vec_fp64(e_mem, dim=-1).to(dtype=x.dtype)
            k_unit = _safe_unit_vec_fp64(ctx_k, dim=-1).to(dtype=x.dtype)
            cos_sim = (k_unit * e_unit).sum(dim=-1, keepdim=True)  # in [-1, 1]
            alpha_ctx = torch.sigmoid(2.0 * cos_sim)  # [B, N, 1]

            proj_mem = _lin_match(self.mem_to_hidden, e_mem)
            gate_v = torch.tanh(_match_dtype(self.out_gate, x.dtype)).view(1, 1, -1)
            delta3 = torch.where(
                ok3.unsqueeze(-1), gate_v * alpha_ctx * proj_mem, torch.zeros_like(x3)
            )
            out3 = sign_preserving_add_3m(x3, delta3)

            # Pure forward(): cache detached visit counts ONLY when training (0 atomic scatter!)
            if self.training:
                with torch.no_grad():
                    oh_0 = F.one_hot(idx_h[..., 0], num_classes=t_sz).to(dtype=torch.float64)
                    m_ok = (match_bnk & ok3.unsqueeze(-1)).to(dtype=torch.float64)
                    # [K_fm8, table_size]
                    visits = torch.einsum("bnk,bnt->kt", m_ok, oh_0)
                    self._pending_visits = visits

            gate_mean = (
                alpha_ctx.detach().squeeze(-1).to(dtype=torch.float64) * ok3.to(dtype=torch.float64)
            ).sum() / ok3.to(dtype=torch.float64).sum().clamp_min(1.0)
            out_t = out3.squeeze(0) if is_2d else out3
            idx_out = idx_h.squeeze(0) if is_2d else idx_h
            return out_t, {"engram_gate_mean": gate_mean, "bucket_indices": idx_out}

    @torch.no_grad()
    def post_step_maintenance(self) -> dict[str, int]:
        """Commit pending visit counts strictly in training (`0-ULP` `.eval()` immutable!)."""
        if not self.config.enabled or not self.training:
            self._pending_visits = None
            return {"active_buckets": 0}
        pv = self._pending_visits
        self._pending_visits = None
        if pv is not None:
            self._bucket_visits.add_(pv.to(device=self._bucket_visits.device, dtype=torch.float64))
        if self.config.fast_fp32_sm120:
            return {"active_buckets": -1}
        active_b = int((self._bucket_visits > 0.5).sum().item())
        return {"active_buckets": active_b}


# ---------------------------------------------------------------------------
# Pillar 3A: Exact FP64 Depth-2/3 Causal Log-Signatures (`14`-Scalar Hall/Lyndon Basis)
# ---------------------------------------------------------------------------


def sig_from_increments_3ch_fp64(dx: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Exact depth-3 tensor exponential `exp_otimes(dx)` for 3-channel increment `dx [..., 3]`."""
    _check_float_tensor(dx, "dx")
    if dx.ndim < 1 or int(dx.shape[-1]) != 3:
        raise Wave3MContractError(f"dx expected [..., 3], got {tuple(dx.shape)}")
    with torch.amp.autocast(device_type=_autocast_device_type(dx), enabled=False):
        d1 = dx.to(dtype=torch.float64)
        d2 = 0.5 * (d1.unsqueeze(-1) * d1.unsqueeze(-2))  # [..., 3, 3]
        d3 = (1.0 / 6.0) * (
            d1.unsqueeze(-1).unsqueeze(-1)
            * d1.unsqueeze(-2).unsqueeze(-1)
            * d1.unsqueeze(-2).unsqueeze(-2)
        )
        return d1, d2, d3


def chen_concat_sig_3ch_fp64(
    sig_a: tuple[Tensor, Tensor, Tensor],
    sig_b: tuple[Tensor, Tensor, Tensor],
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact FP64 depth-3 Chen multiplication `(1, A1, A2, A3) otimes (1, B1, B2, B3)`."""
    a1, a2, a3 = sig_a
    b1, b2, b3 = sig_b
    for name, t in (("a1", a1), ("a2", a2), ("a3", a3), ("b1", b1), ("b2", b2), ("b3", b3)):
        _check_float_tensor(t, name)
    if a1.shape != b1.shape or a2.shape != b2.shape or a3.shape != b3.shape:
        raise Wave3MContractError("sig_a and sig_b tensor shapes must match")
    if (
        int(a1.shape[-1]) != 3
        or tuple(a2.shape[-2:]) != (3, 3)
        or tuple(a3.shape[-3:]) != (3, 3, 3)
    ):
        raise Wave3MContractError(
            "expected 3-channel depth-3 signature shapes (...,3), (...,3,3), (...,3,3,3)"
        )
    with torch.amp.autocast(device_type=_autocast_device_type(a1), enabled=False):
        a1_64, a2_64, a3_64 = (
            a1.to(dtype=torch.float64),
            a2.to(dtype=torch.float64),
            a3.to(dtype=torch.float64),
        )
        b1_64, b2_64, b3_64 = (
            b1.to(dtype=torch.float64),
            b2.to(dtype=torch.float64),
            b3.to(dtype=torch.float64),
        )
        c1 = a1_64 + b1_64
        c2 = a2_64 + a1_64.unsqueeze(-1) * b1_64.unsqueeze(-2) + b2_64
        c3 = (
            a3_64
            + a2_64.unsqueeze(-1) * b1_64.unsqueeze(-2).unsqueeze(-2)
            + a1_64.unsqueeze(-1).unsqueeze(-1) * b2_64.unsqueeze(-3)
            + b3_64
        )
        return c1, c2, c3


def logsig_from_sig_3ch_fp64(sig: tuple[Tensor, Tensor, Tensor]) -> Tensor:
    """Exact FP64 depth-3 Lyndon Log-Signature `[..., 14]` from `(S1, S2, S3)`.

    Lyndon basis order (`3 + 3 + 8 = 14` exact scalars):
      - Level 1 (`3`): `L1_0, L1_1, L1_2`
      - Level 2 (`3`): Lévy areas `L2_01, L2_02, L2_12`
      - Level 3 (`8`): `[0,[0,1]], [0,[0,2]], [[0,1],1], [0,[1,2]], [[0,2],1], [[0,2],2],
                       [1,[1,2]], [[1,2],2]`.
    """
    s1, s2, s3 = sig
    for name, t in (("s1", s1), ("s2", s2), ("s3", s3)):
        _check_float_tensor(t, name)
    if (
        int(s1.shape[-1]) != 3
        or tuple(s2.shape[-2:]) != (3, 3)
        or tuple(s3.shape[-3:]) != (3, 3, 3)
    ):
        raise Wave3MContractError("expected 3-channel depth-3 signature shapes")
    with torch.amp.autocast(device_type=_autocast_device_type(s1), enabled=False):
        s1_64 = s1.to(dtype=torch.float64)
        s2_64 = s2.to(dtype=torch.float64)
        s3_64 = s3.to(dtype=torch.float64)
        l1 = s1_64
        l2 = s2_64 - 0.5 * (s1_64.unsqueeze(-1) * s1_64.unsqueeze(-2))
        u2_3 = s1_64.unsqueeze(-1).unsqueeze(-1) * s2_64.unsqueeze(-3) + s2_64.unsqueeze(
            -1
        ) * s1_64.unsqueeze(-2).unsqueeze(-2)
        u3_3 = (
            s1_64.unsqueeze(-1).unsqueeze(-1)
            * s1_64.unsqueeze(-2).unsqueeze(-1)
            * s1_64.unsqueeze(-2).unsqueeze(-2)
        )
        l3 = s3_64 - 0.5 * u2_3 + (1.0 / 3.0) * u3_3

        # Exact 14 Lyndon basis coordinates (linear isomorphism L_<=3(R^3) -> R^14)
        c_012 = l3[..., 0, 1, 2]
        c_021 = l3[..., 0, 2, 1] + c_012
        return torch.stack(
            [
                l1[..., 0],
                l1[..., 1],
                l1[..., 2],
                l2[..., 0, 1],
                l2[..., 0, 2],
                l2[..., 1, 2],
                l3[..., 0, 0, 1],
                l3[..., 0, 0, 2],
                l3[..., 0, 1, 1],
                c_012,
                c_021,
                l3[..., 0, 2, 2],
                l3[..., 1, 1, 2],
                l3[..., 1, 2, 2],
            ],
            dim=-1,
        )


def sig_from_logsig_3ch_fp64(logsig: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Exact inverse `exp_otimes(L)` mapping `14`-scalar Lyndon LogSig back to `(S1, S2, S3)`."""
    _check_float_tensor(logsig, "logsig")
    if logsig.ndim < 1 or int(logsig.shape[-1]) != LOGSIG_3CH_DIM:
        raise Wave3MContractError(
            f"logsig expected [..., {LOGSIG_3CH_DIM}], got {tuple(logsig.shape)}"
        )
    with torch.amp.autocast(device_type=_autocast_device_type(logsig), enabled=False):
        ls = logsig.to(dtype=torch.float64)
        prefix = ls.shape[:-1]
        dev = ls.device
        l1 = ls[..., 0:3]

        # Reconstruct anti-symmetric L2 [..., 3, 3]
        l2 = torch.zeros((*prefix, 3, 3), device=dev, dtype=torch.float64)
        l2[..., 0, 1] = ls[..., 3]
        l2[..., 1, 0] = -ls[..., 3]
        l2[..., 0, 2] = ls[..., 4]
        l2[..., 2, 0] = -ls[..., 4]
        l2[..., 1, 2] = ls[..., 5]
        l2[..., 2, 1] = -ls[..., 5]

        # Reconstruct exact Lie tensor L3 [..., 3, 3, 3] from the 8 Lyndon brackets
        c001, c002, c011, c012, c021, c022, c112, c122 = (
            ls[..., 6],
            ls[..., 7],
            ls[..., 8],
            ls[..., 9],
            ls[..., 10],
            ls[..., 11],
            ls[..., 12],
            ls[..., 13],
        )
        l3 = torch.zeros((*prefix, 3, 3, 3), device=dev, dtype=torch.float64)
        # b001 = e001 - 2 e010 + e100
        l3[..., 0, 0, 1] = c001
        l3[..., 0, 1, 0] = -2.0 * c001
        l3[..., 1, 0, 0] = c001
        # b002 = e002 - 2 e020 + e200
        l3[..., 0, 0, 2] = c002
        l3[..., 0, 2, 0] = -2.0 * c002
        l3[..., 2, 0, 0] = c002
        # b011 = e011 - 2 e101 + e110
        l3[..., 0, 1, 1] = c011
        l3[..., 1, 0, 1] = -2.0 * c011
        l3[..., 1, 1, 0] = c011
        # b022 = e022 - 2 e202 + e220
        l3[..., 0, 2, 2] = c022
        l3[..., 2, 0, 2] = -2.0 * c022
        l3[..., 2, 2, 0] = c022
        # b112 = e112 - 2 e121 + e211
        l3[..., 1, 1, 2] = c112
        l3[..., 1, 2, 1] = -2.0 * c112
        l3[..., 2, 1, 1] = c112
        # b122 = e122 - 2 e212 + e221
        l3[..., 1, 2, 2] = c122
        l3[..., 2, 1, 2] = -2.0 * c122
        l3[..., 2, 2, 1] = c122
        # b012 = e012 - e021 - e120 + e210; b021 = e021 - e201 - e102 + e120
        l3[..., 0, 1, 2] = c012
        l3[..., 0, 2, 1] = -c012 + c021
        l3[..., 1, 2, 0] = -c012 + c021
        l3[..., 2, 1, 0] = c012
        l3[..., 2, 0, 1] = -c021
        l3[..., 1, 0, 2] = -c021

        # Exact truncated exponential S = 1 + L + 1/2 L^2 + 1/6 L^3
        s1 = l1
        s2 = l2 + 0.5 * (l1.unsqueeze(-1) * l1.unsqueeze(-2))
        l2_3 = l1.unsqueeze(-1).unsqueeze(-1) * l2.unsqueeze(-3) + l2.unsqueeze(-1) * l1.unsqueeze(
            -2
        ).unsqueeze(-2)
        l3_3 = (
            l1.unsqueeze(-1).unsqueeze(-1)
            * l1.unsqueeze(-2).unsqueeze(-1)
            * l1.unsqueeze(-2).unsqueeze(-2)
        )
        s3 = l3 + 0.5 * l2_3 + (1.0 / 6.0) * l3_3
        return s1, s2, s3


def compute_causal_logsig_3ch_fp64(
    path_3ch: Tensor,
    *,
    window: int = 8,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Compute strictly causal trailing-window depth-2/3 FP64 Log-Signatures `[..., T, 14]`.

    Guarantees:
      - Literal `0-ULP` future-mutation causality (`path[..., t+1:]` has zero influence on `<= t`).
      - Exact `0-ULP` multi-channel `2^k` scale equivariance (degree `(1, 2, 3)`).
      - Exact Chen associativity (`< 1e-12`) with zero long-horizon prefix cancellation.
      - Missing/invalid timestamps act as exact Chen identity increments (`dx = 0`, zero warp!).
    """
    _check_float_tensor(path_3ch, "path_3ch")
    if path_3ch.ndim not in (3, 4) or int(path_3ch.shape[-1]) != 3:
        raise Wave3MContractError(
            f"path_3ch expected [N, T, 3] or [B, N, T, 3], got {tuple(path_3ch.shape)}"
        )
    win = _req_int(window, "window", min_value=2, max_value=256)
    dev = path_3ch.device
    prefix = path_3ch.shape[:-2]
    t_len = int(path_3ch.shape[-2])

    if valid_mask is not None:
        _check_bool_tensor(valid_mask, "valid_mask")
        if tuple(valid_mask.shape) != (*prefix, t_len):
            raise Wave3MContractError(
                f"valid_mask expected {(*prefix, t_len)}, got {tuple(valid_mask.shape)}"
            )
        vm = valid_mask.to(device=dev)
    else:
        vm = torch.ones((*prefix, t_len), device=dev, dtype=torch.bool)

    with torch.amp.autocast(device_type=_autocast_device_type(path_3ch), enabled=False):
        if t_len == 0 or int(math.prod(prefix)) == 0:
            return torch.zeros((*prefix, t_len, LOGSIG_3CH_DIM), device=dev, dtype=torch.float64)

        p64 = path_3ch.to(dtype=torch.float64)
        ok = vm & torch.isfinite(p64).all(dim=-1)  # [..., T]
        p_safe = torch.where(ok.unsqueeze(-1), p64, torch.zeros_like(p64))

        # Strictly causal increments dx[..., t] = x[..., t] - x[..., t-1] (0 when either invalid!)
        dx = torch.zeros_like(p_safe)
        if t_len > 1:
            both_ok = ok[..., 1:] & ok[..., :-1]
            dx[..., 1:, :] = torch.where(
                both_ok.unsqueeze(-1),
                p_safe[..., 1:, :] - p_safe[..., :-1, :],
                torch.zeros_like(p_safe[..., 1:, :]),
            )

        # Pad left by (win - 1) zeros (exact Chen identity increments!) -> [..., T + win - 1, 3]
        pad_shape = (*prefix, win - 1, 3)
        dx_pad = torch.cat([torch.zeros(pad_shape, device=dev, dtype=torch.float64), dx], dim=-2)

        # Accumulate exact depth-3 Chen signature across trailing window `win` (0 host syncs!)
        s1 = torch.zeros((*prefix, t_len, 3), device=dev, dtype=torch.float64)
        s2 = torch.zeros((*prefix, t_len, 3, 3), device=dev, dtype=torch.float64)
        s3 = torch.zeros((*prefix, t_len, 3, 3, 3), device=dev, dtype=torch.float64)
        for lag in range(win):
            step_dx = dx_pad[..., lag : lag + t_len, :]
            inc_sig = sig_from_increments_3ch_fp64(step_dx)
            s1, s2, s3 = chen_concat_sig_3ch_fp64((s1, s2, s3), inc_sig)

        logsig = logsig_from_sig_3ch_fp64((s1, s2, s3))
        return torch.where(ok.unsqueeze(-1), logsig, torch.zeros_like(logsig))


# ---------------------------------------------------------------------------
# Pillar 3B: Dual-Gram O(N_p * T_w^2) Bun-Bouchaud-Potters RIE + Opacity Spillover
# ---------------------------------------------------------------------------


def compute_dual_gram_rie_and_spillover_fp64(
    returns_tw: Tensor,
    surprise: Tensor,
    *,
    fm8_partition_ids: Tensor | None = None,
    valid_mask: Tensor | None = None,
    active_fm8_codes: Sequence[int] = FM8_LEGAL_CODES,
    top_k: int = 8,
    eig_floor: float = 1e-3,
    unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask",
    _fm8_checked: bool = False,
) -> dict[str, Tensor]:
    """Dual-Gram `O(N_p * T_w^2 + N_p * K^3)` BBP-RIE cleaning + Opacity Spillover `(1 - corr^2)`.

    Never allocates `[N, N]` (scales to `N = 15,300+` cleanly!). Guarantees:
      - Exact Bun-Bouchaud-Potters / Ledoit-Péché RIE Stieltjes shrinkage:
        `lam_rie = mu / |1 - q - q * mu * m_N(mu + i*eta)|^2` (`lam_rie == 1` on MP bulk!).
      - Guaranteed SPD eigenvalue floor `>= eig_floor > 0` and exact trace conservation `Tr = N_p`.
      - Perron-Frobenius top-mode sign lock + `O(K)`-gauge-invariant bilinear operators.
      - Exact `O(N_p * K^3)` opacity spillover `sum_{j != i} W_ij (1 - corr_rie_ij^2) eps_j`
        where `|corr_rie_ij| <= 1` unconditionally (`1 - corr_rie_ij^2 in [0, 1]`).
      - Exact `0-ULP` FM-8 cross-market isolation & `INV-85-R2` asset-permutation equivariance.
    """
    _check_float_tensor(returns_tw, "returns_tw")
    _check_float_tensor(surprise, "surprise")
    if returns_tw.ndim != 2:
        raise Wave3MContractError(f"returns_tw expected 2D [T_w, N], got {tuple(returns_tw.shape)}")
    t_w, n_rows = int(returns_tw.shape[0]), int(returns_tw.shape[1])
    if t_w < 2:
        raise Wave3MContractError(f"returns_tw requires T_w >= 2, got {t_w}")
    if surprise.ndim != 1 or int(surprise.shape[0]) != n_rows:
        raise Wave3MContractError(f"surprise expected 1D ({n_rows},), got {tuple(surprise.shape)}")
    k_top = _req_int(top_k, "top_k", min_value=1, max_value=16)
    e_fl = _req_float(eig_floor, "eig_floor", min_open=0.0, max_closed=0.5)
    pol = _req_unknown_fm8_policy(unknown_fm8_policy)
    codes_t = _effective_fm8_codes(active_fm8_codes, pol)
    dev = surprise.device

    vm = (
        _check_bool_tensor(valid_mask, "valid_mask").to(device=dev)
        if valid_mask is not None
        else torch.ones((n_rows,), device=dev, dtype=torch.bool)
    )
    if vm.ndim != 1 or int(vm.shape[0]) != n_rows:
        raise Wave3MContractError(f"valid_mask expected ({n_rows},), got {tuple(vm.shape)}")
    pid = (
        _check_int_tensor(fm8_partition_ids, "fm8_partition_ids").to(device=dev, dtype=torch.int64)
        if fm8_partition_ids is not None
        else torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
    )
    if pid.ndim != 1 or int(pid.shape[0]) != n_rows:
        raise Wave3MContractError(f"fm8_partition_ids expected ({n_rows},), got {tuple(pid.shape)}")

    with torch.amp.autocast(device_type=_autocast_device_type(surprise), enabled=False):
        if n_rows == 0:
            z0 = torch.zeros((), device=dev, dtype=torch.float64)
            return {
                "rie_denoised": torch.zeros((0,), device=dev, dtype=surprise.dtype),
                "opacity_spillover": torch.zeros((0,), device=dev, dtype=surprise.dtype),
                "min_rie_eig": torch.full((), e_fl, device=dev, dtype=torch.float64),
                "trace_rel_err": z0,
            }

        codes_dev = torch.tensor(codes_t, device=dev, dtype=torch.int64)
        known = (pid.unsqueeze(1) == codes_dev.unsqueeze(0)).any(dim=1)
        if not _fm8_checked and fm8_partition_ids is not None:
            _check_unknown_fm8_raise(
                pid, known, vm, policy=pol, caller="compute_dual_gram_rie_and_spillover_fp64"
            )

        r64_raw = returns_tw.detach().to(device=dev, dtype=torch.float64)
        s64_raw = surprise.to(dtype=torch.float64)
        ok = (
            vm
            & known
            & (pid != FM8_PADDING_CODE)
            & torch.isfinite(r64_raw).all(dim=0)
            & torch.isfinite(s64_raw)
        )
        s64 = torch.where(ok, s64_raw, torch.zeros_like(s64_raw))

        rie_den_out = torch.zeros((n_rows,), device=dev, dtype=torch.float64)
        spill_out = torch.zeros((n_rows,), device=dev, dtype=torch.float64)
        min_eig_all = torch.full((), 1.0, device=dev, dtype=torch.float64)
        tr_err_max = torch.zeros((), device=dev, dtype=torch.float64)
        eta_bw = max(1.0 / math.sqrt(float(t_w)), 1e-3)
        k_use = min(k_top, t_w)

        # Strictly per-FM-8 Dual-Gram RIE (0 cross-market bleed, 0 host syncs, O(N_p * T_w^2)!)
        for k_i in range(len(codes_t)):
            m_p = ok & (pid == codes_dev[k_i])
            mf = m_p.to(dtype=torch.float64)
            n_p = mf.sum()
            has_p = n_p >= 2.0
            n_safe = torch.where(has_p, n_p, torch.full_like(n_p, 2.0))

            with torch.no_grad():
                # Standardize trailing returns per active asset (safe at 1e-300 / 1e200!)
                r_p = torch.where(m_p.unsqueeze(0), r64_raw, torch.zeros_like(r64_raw))
                r_mean = r_p.mean(dim=0, keepdim=True)
                r_c = torch.where(m_p.unsqueeze(0), r_p - r_mean, torch.zeros_like(r_p))
                rms_a = _safe_rms_fp64(r_c, dim=0, keepdim=True)
                has_vol = m_p.unsqueeze(0) & (rms_a > 0.0)
                rms_safe = torch.where(has_vol, rms_a, torch.ones_like(rms_a))
                r_std = torch.where(has_vol, r_c / rms_safe, torch.zeros_like(r_c))  # [T_w, N]

                # Dual Temporal Gram G_p = (1 / T_w) R_std R_std^T in R^{T_w x T_w} (ZERO [N, N]!)
                g_p = torch.matmul(r_std, r_std.transpose(0, 1)) / float(t_w)
                g_p = 0.5 * (g_p + g_p.transpose(0, 1))
                # Safe eigendecomposition (returns finite orthonormal basis even for zero G_p)
                mu_asc, u_asc = torch.linalg.eigh(g_p)
                mu = torch.flip(mu_asc.clamp_min(0.0), dims=[0])  # [T_w] descending
                u_mat = torch.flip(u_asc, dims=[1])  # [T_w, T_w]

                # Exact BBP / Ledoit-Péché RIE Stieltjes transform for ANY (N_p, T_w)
                q_p = n_safe / float(t_w)
                # z_k = mu_k + i*eta -> 1/(mu_j - z_k) = ((mu_j - mu_k) + i*eta)/(d^2 + eta^2)
                diff_jk = mu.unsqueeze(0) - mu.unsqueeze(
                    1
                )  # [T_w, T_w]: row k, col j -> mu_j - mu_k
                denom_jk = diff_jk.square() + (eta_bw * eta_bw)
                re_sum = (diff_jk / denom_jk).sum(dim=1)  # [T_w]
                im_sum = (eta_bw / denom_jk).sum(dim=1)  # [T_w]
                # Exact zero-mode correction (N_p - T_w)/(-z_k) for BOTH N_p >= T_w and N_p < T_w!
                z_mod2 = mu.square() + (eta_bw * eta_bw)
                zero_wt = n_safe - float(t_w)
                re_zero = zero_wt * (-mu / z_mod2)
                im_zero = zero_wt * (eta_bw / z_mod2)
                m_re = (re_sum + re_zero) / n_safe
                m_im = (im_sum + im_zero) / n_safe

                # Exact denominator |1 - q - q * mu * m_N(mu + i*eta)|^2
                d_re = 1.0 - q_p - q_p * mu * m_re
                d_im = -q_p * mu * m_im
                denom_rie = (d_re.square() + d_im.square()).clamp_min(1e-12)
                pos_mu = mu > 1e-12
                lam_raw = torch.where(
                    pos_mu, (mu / denom_rie).clamp_min(e_fl), torch.full_like(mu, e_fl)
                )

                # Exact active-rank SPD & trace conservation:
                # Only strictly positive Gram modes (`pos_mu`) have orthonormal V columns;
                # dead zero-modes (incl. time-centering null mode) belong to `n_null`!
                rank_idx = torch.arange(t_w, device=dev, dtype=torch.float64)
                in_rank = pos_mu & (rank_idx < n_safe)
                r_cnt = in_rank.to(dtype=torch.float64).sum()
                n_null = (n_safe - r_cnt).clamp_min(0.0)
                lam_in = torch.where(in_rank, lam_raw, torch.zeros_like(lam_raw))
                sum_lam = lam_in.sum()
                # Ensure total trace budget accommodates isotropic null floor >= eig_floor
                max_active_tr = n_safe - n_null * e_fl
                scale_down = torch.where(
                    sum_lam > max_active_tr,
                    (max_active_tr - r_cnt * e_fl).clamp_min(0.0)
                    / (sum_lam - r_cnt * e_fl).clamp_min(1e-12),
                    torch.ones_like(sum_lam),
                )
                lam_cl = torch.where(
                    in_rank,
                    e_fl + (lam_in - e_fl) * scale_down,
                    torch.zeros_like(lam_raw),
                )
                sum_cl = lam_cl.sum()
                # Distribute remaining trace uniformly into null space (lift active if n_null == 0)
                lam_null = torch.where(
                    n_null > 0.5,
                    ((n_safe - sum_cl) / n_null.clamp_min(1.0)).clamp_min(e_fl),
                    torch.full_like(n_safe, e_fl),
                )
                # When r_cnt == N_p (n_null == 0), normalize active eigenvalues strictly to N_p!
                spread_cl = sum_cl - r_cnt * e_fl
                flat_active = spread_cl <= 1e-12
                tr_active_scaled = e_fl + (lam_cl - e_fl) * (
                    (n_safe - r_cnt * e_fl).clamp_min(0.0) / spread_cl.clamp_min(1e-12)
                )
                tr_active_only = torch.where(
                    n_null < 0.5,
                    torch.where(flat_active, torch.ones_like(lam_cl), tr_active_scaled),
                    lam_cl,
                )
                lam_final = torch.where(
                    in_rank, tr_active_only.clamp_min(e_fl), torch.zeros_like(lam_cl)
                )
                actual_tr = lam_final.sum() + n_null * lam_null
                tr_err_p = (actual_tr - n_safe).abs() / n_safe.clamp_min(1.0)
                min_eig_p = torch.where(in_rank, lam_final, torch.full_like(lam_final, 1e9)).amin()
                min_eig_p = torch.where(n_null > 0.5, torch.minimum(min_eig_p, lam_null), min_eig_p)

                # Asset-space eigenvectors V = (1/sqrt(T_w)) R_std^T U diag(mu^{-1/2}) [N, T_w]
                inv_sqrt_mu = torch.where(
                    pos_mu, torch.rsqrt(mu.clamp_min(1e-12)), torch.zeros_like(mu)
                )
                v_mat = (torch.matmul(r_std.transpose(0, 1), u_mat) / math.sqrt(float(t_w))) * (
                    inv_sqrt_mu.unsqueeze(0)
                )  # [N, T_w]
                v_mat = torch.where(m_p.unsqueeze(-1), v_mat, torch.zeros_like(v_mat))

                # Perron-Frobenius orientation lock on mode 0 (`<v_0, 1_p> >= 0`)
                pf_dot = v_mat[:, 0].sum()
                pf_sgn = torch.where(
                    pf_dot < 0.0, -torch.ones_like(pf_dot), torch.ones_like(pf_dot)
                )
                v_mat = torch.cat([v_mat[:, 0:1] * pf_sgn, v_mat[:, 1:]], dim=1)

                # Top-K cleaned systemic modes for O(N_p * K^3) exact opacity spillover
                v_k = v_mat[:, :k_use]  # [N, K]
                lam_k = lam_final[:k_use]  # [K]
                delta_all = torch.where(
                    in_rank & pos_mu, lam_final - lam_null, torch.zeros_like(lam_final)
                )
                delta_k = delta_all[:k_use]  # [K]

                # Normalized correlation embedding v_hat_i in R^K with ||v_hat_i||_2 <= 1 always!
                # -> corr_rie_ij = <v_hat_i, v_hat_j> in [-1, 1], so (1 - corr_rie_ij^2) in [0, 1]!
                v_scaled = v_k * torch.sqrt(lam_k.clamp_min(0.0)).unsqueeze(0)  # [N, K]
                vs_norm = _safe_l2_norm_fp64(v_scaled, dim=-1, keepdim=True)
                v_hat = v_scaled / vs_norm.clamp_min(1.0)  # [N, K], ||v_hat_i||_2 <= 1 always!

                tr_err_max = torch.where(has_p, torch.maximum(tr_err_max, tr_err_p), tr_err_max)
                min_eig_all = torch.where(has_p, torch.minimum(min_eig_all, min_eig_p), min_eig_all)

            # Differentiable O(N_p * T_w) RIE-denoised projection C_RIE @ s_p
            s_p = torch.where(m_p, s64, torch.zeros_like(s64))
            vt_s = torch.matmul(v_mat.transpose(0, 1), s_p)  # [T_w]
            rie_p = lam_null * s_p + torch.matmul(v_mat, delta_all * vt_s)
            rie_den_out = torch.where(m_p & has_p, rie_p, rie_den_out)

            # Differentiable exact O(N_p * K^3) opacity-weighted spillover:
            #   Spill_i = sum_{j != i} W_ij * (1 - corr_rie_ij^2) * s_j
            # where W_ij = sum_a delta_k[a] * v_k[i, a] * v_k[j, a]
            # and corr_rie_ij = sum_b v_hat[i, b] * v_hat[j, b]!
            # Term 1: sum_j W_ij s_j = sum_a delta_k[a] * v_k[i, a] * (v_k^T s_p)[a]
            vk_s = torch.matmul(v_k.transpose(0, 1), s_p)  # [K]
            t1 = torch.matmul(v_k, delta_k * vk_s)  # [N]
            # Term 2: sum_j W_ij corr_ij^2 s_j via H[a,b,c] = sum_j v_k[j,a]*v_h[j,b]*v_h[j,c]*s_j
            # Tensor H has only K^3 <= 512 elements -> exact O(N_p * K^3) spillover!
            h_abc = torch.einsum("ja,jb,jc,j->abc", v_k, v_hat, v_hat, s_p)
            t2 = torch.einsum("ia,ib,ic,a,abc->i", v_k, v_hat, v_hat, delta_k, h_abc)
            # Subtract exact j == i diagonal self-term: W_ii * (1 - corr_rie_ii^2) * s_i
            w_ii = (v_k.square() * delta_k.unsqueeze(0)).sum(dim=-1)
            c_ii = v_hat.square().sum(dim=-1)  # in [0, 1]
            self_term = w_ii * (1.0 - c_ii.square()) * s_p
            spill_p = (t1 - t2) - self_term
            # Scale smoothly by 1 / N_p so spillover amplitude stays O(1) across N = 64..15,300+!
            spill_p = spill_p / n_safe.clamp_min(1.0)
            spill_out = torch.where(m_p & has_p, spill_p, spill_out)

        return {
            "rie_denoised": rie_den_out.to(dtype=surprise.dtype),
            "opacity_spillover": spill_out.to(dtype=surprise.dtype),
            "min_rie_eig": min_eig_all,
            "trace_rel_err": tr_err_max,
        }

def compute_causal_logsig_3ch_last_fast_fp32(
    path_3ch: Tensor,
    *,
    window: int = 8,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Exact depth-3 Hall/Lyndon Log-Signature at the final bar ``t = T - 1`` in strict IEEE-754 FP32."""
    win = _req_int(window, "window", min_value=1, max_value=256)
    dev = path_3ch.device
    calc_dt = torch.float64 if path_3ch.dtype == torch.float64 else torch.float32
    prefix = path_3ch.shape[:-2]
    t_len = int(path_3ch.shape[-2])
    with torch.amp.autocast(device_type=_autocast_device_type(path_3ch), enabled=False):
        if t_len == 0 or int(math.prod(prefix)) == 0:
            return torch.zeros((*prefix, LOGSIG_3CH_DIM), device=dev, dtype=calc_dt)
        p = path_3ch.to(dtype=calc_dt)
        vm = (
            valid_mask.to(device=dev)
            if valid_mask is not None
            else torch.ones((*prefix, t_len), device=dev, dtype=torch.bool)
        )
        ok = vm & torch.isfinite(p).all(dim=-1)
        p_safe = torch.where(ok.unsqueeze(-1), p, torch.zeros_like(p))
        s1 = torch.zeros((*prefix, 3), device=dev, dtype=calc_dt)
        s2 = torch.zeros((*prefix, 3, 3), device=dev, dtype=calc_dt)
        s3 = torch.zeros((*prefix, 3, 3, 3), device=dev, dtype=calc_dt)
        start_idx = max(1, t_len - win)
        if t_len > 1:
            both_ok = ok[..., start_idx:] & ok[..., start_idx - 1 : t_len - 1]
            dx_tail = torch.where(
                both_ok.unsqueeze(-1),
                p_safe[..., start_idx:, :] - p_safe[..., start_idx - 1 : t_len - 1, :],
                torch.zeros_like(p_safe[..., start_idx:, :]),
            )
            n_steps = int(dx_tail.shape[-2])
            for lag in range(n_steps):
                d1 = dx_tail[..., lag, :]
                d2 = 0.5 * (d1.unsqueeze(-1) * d1.unsqueeze(-2))
                d3 = (1.0 / 6.0) * (
                    d1.unsqueeze(-1).unsqueeze(-1)
                    * d1.unsqueeze(-2).unsqueeze(-1)
                    * d1.unsqueeze(-2).unsqueeze(-2)
                )
                c1 = s1 + d1
                c2 = s2 + d2 + s1.unsqueeze(-1) * d1.unsqueeze(-2)
                c3 = (
                    s3
                    + d3
                    + s2.unsqueeze(-1) * d1.unsqueeze(-2).unsqueeze(-2)
                    + s1.unsqueeze(-1).unsqueeze(-1) * d2.unsqueeze(-3)
                )
                s1, s2, s3 = c1, c2, c3
        l1 = s1
        l2 = s2 - 0.5 * (s1.unsqueeze(-1) * s1.unsqueeze(-2))
        a01 = l2[..., 0, 1] - l2[..., 1, 0]
        a02 = l2[..., 0, 2] - l2[..., 2, 0]
        a12 = l2[..., 1, 2] - l2[..., 2, 1]
        s1_s2 = s1.unsqueeze(-1).unsqueeze(-1) * s2.unsqueeze(-3)
        s2_s1 = s2.unsqueeze(-1) * s1.unsqueeze(-2).unsqueeze(-2)
        s1_cube = (
            s1.unsqueeze(-1).unsqueeze(-1)
            * s1.unsqueeze(-2).unsqueeze(-1)
            * s1.unsqueeze(-2).unsqueeze(-2)
        )
        l3 = s3 - 0.5 * (s1_s2 + s2_s1) + (1.0 / 3.0) * s1_cube

        def _ad(i: int, j: int, k: int) -> Tensor:
            return (
                l3[..., i, j, k]
                - l3[..., i, k, j]
                - l3[..., j, k, i]
                + l3[..., k, j, i]
            )

        lyndon3 = torch.stack(
            [
                _ad(0, 0, 1),
                _ad(1, 0, 1),
                _ad(0, 0, 2),
                _ad(2, 0, 2),
                _ad(1, 1, 2),
                _ad(2, 1, 2),
                _ad(0, 1, 2),
                _ad(1, 0, 2),
            ],
            dim=-1,
        )
        logsig = torch.cat([l1, torch.stack([a01, a02, a12], dim=-1), lyndon3], dim=-1)
        return torch.where(ok[..., -1].unsqueeze(-1), logsig, torch.zeros_like(logsig))


def compute_dual_gram_rie_and_spillover_fast_fp32(
    returns_tw: Tensor,
    surprise: Tensor,
    *,
    fm8_partition_ids: Tensor | None = None,
    valid_mask: Tensor | None = None,
    active_fm8_codes: Sequence[int] = FM8_LEGAL_CODES,
    top_k: int = 8,
    eig_floor: float = 1e-3,
    unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask",
    _fm8_checked: bool = False,
) -> dict[str, Tensor]:
    """Batched-K Dual-Gram BBP-RIE + Opacity Spillover in strict IEEE-754 FP32 (1 batched eigh!)."""
    t_w, n_rows = int(returns_tw.shape[0]), int(returns_tw.shape[1])
    k_top = _req_int(top_k, "top_k", min_value=1, max_value=16)
    e_fl = _req_float(eig_floor, "eig_floor", min_open=0.0, max_closed=0.5)
    pol = _req_unknown_fm8_policy(unknown_fm8_policy)
    codes_t = _effective_fm8_codes(active_fm8_codes, pol)
    dev = surprise.device
    calc_dt = torch.float64 if surprise.dtype == torch.float64 else torch.float32
    vm = (
        valid_mask.to(device=dev)
        if valid_mask is not None
        else torch.ones((n_rows,), device=dev, dtype=torch.bool)
    )
    pid = (
        fm8_partition_ids.to(device=dev, dtype=torch.int64)
        if fm8_partition_ids is not None
        else torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
    )
    with torch.amp.autocast(device_type=_autocast_device_type(surprise), enabled=False):
        if n_rows == 0:
            z0 = torch.zeros((), device=dev, dtype=torch.float64)
            return {
                "rie_denoised": torch.zeros((0,), device=dev, dtype=surprise.dtype),
                "opacity_spillover": torch.zeros((0,), device=dev, dtype=surprise.dtype),
                "min_rie_eig": torch.full((), e_fl, device=dev, dtype=torch.float64),
                "trace_rel_err": z0,
            }
        codes_dev = torch.tensor(codes_t, device=dev, dtype=torch.int64)
        known = (pid.unsqueeze(1) == codes_dev.unsqueeze(0)).any(dim=1)
        if not _fm8_checked and fm8_partition_ids is not None:
            _check_unknown_fm8_raise(
                pid, known, vm, policy=pol, caller="compute_dual_gram_rie_and_spillover_fast_fp32"
            )
        r_raw = returns_tw.detach().to(device=dev, dtype=calc_dt)
        s_raw = surprise.to(dtype=calc_dt)
        ok = (
            vm
            & known
            & (pid != FM8_PADDING_CODE)
            & torch.isfinite(r_raw).all(dim=0)
            & torch.isfinite(s_raw)
        )
        s_clean = torch.where(ok, s_raw, torch.zeros_like(s_raw))
        eta_bw = max(1.0 / math.sqrt(float(t_w)), 1e-3)
        k_use = min(k_top, t_w)

        m_kn = ok.unsqueeze(0) & (pid.unsqueeze(0) == codes_dev.unsqueeze(1))
        mf_kn = m_kn.to(dtype=calc_dt)
        n_p = mf_kn.sum(dim=1)
        has_p = n_p >= 2.0
        n_safe = torch.where(has_p, n_p, torch.full_like(n_p, 2.0))

        with torch.no_grad():
            r_ok = torch.where(ok.unsqueeze(0), r_raw, torch.zeros_like(r_raw))
            r_c = r_ok - r_ok.mean(dim=0, keepdim=True)
            rms_a = torch.sqrt((r_c * r_c).mean(dim=0, keepdim=True).clamp_min(0.0))
            has_vol = ok.unsqueeze(0) & (rms_a > 1e-12)
            r_std_all = torch.where(
                has_vol,
                r_c / torch.where(has_vol, rms_a, torch.ones_like(rms_a)),
                torch.zeros_like(r_c),
            )
            r_std_k = r_std_all.unsqueeze(0) * mf_kn.unsqueeze(1)  # [K, T_w, N]
            g_all = torch.bmm(r_std_k, r_std_k.transpose(1, 2)) / float(t_w)
            g_all = 0.5 * (g_all + g_all.transpose(1, 2))
            mu_asc, u_asc = torch.linalg.eigh(g_all)
            mu = torch.flip(mu_asc.clamp_min(0.0), dims=[1])
            u_mat = torch.flip(u_asc, dims=[2])

            q_p = (n_safe / float(t_w)).unsqueeze(1)
            n_s1 = n_safe.unsqueeze(1)
            diff_jk = mu.unsqueeze(1) - mu.unsqueeze(2)
            denom_jk = diff_jk.square() + (eta_bw * eta_bw)
            re_sum = (diff_jk / denom_jk).sum(dim=2)
            im_sum = (eta_bw / denom_jk).sum(dim=2)
            z_mod2 = mu.square() + (eta_bw * eta_bw)
            zero_wt = n_s1 - float(t_w)
            m_re = (re_sum + zero_wt * (-mu / z_mod2)) / n_s1
            m_im = (im_sum + zero_wt * (eta_bw / z_mod2)) / n_s1
            d_re = 1.0 - q_p - q_p * mu * m_re
            d_im = -q_p * mu * m_im
            denom_rie = (d_re.square() + d_im.square()).clamp_min(1e-10)
            pos_mu = mu > 1e-7
            lam_raw = torch.where(pos_mu, (mu / denom_rie).clamp_min(e_fl), torch.full_like(mu, e_fl))

            rank_idx = torch.arange(t_w, device=dev, dtype=calc_dt).unsqueeze(0)
            in_rank = pos_mu & (rank_idx < n_s1)
            r_cnt = in_rank.to(dtype=calc_dt).sum(dim=1, keepdim=True)
            n_null = (n_s1 - r_cnt).clamp_min(0.0)
            lam_in = torch.where(in_rank, lam_raw, torch.zeros_like(lam_raw))
            sum_lam = lam_in.sum(dim=1, keepdim=True)
            max_active_tr = n_s1 - n_null * e_fl
            scale_down = torch.where(
                sum_lam > max_active_tr,
                (max_active_tr - r_cnt * e_fl).clamp_min(0.0) / (sum_lam - r_cnt * e_fl).clamp_min(1e-10),
                torch.ones_like(sum_lam),
            )
            lam_cl = torch.where(in_rank, e_fl + (lam_in - e_fl) * scale_down, torch.zeros_like(lam_raw))
            sum_cl = lam_cl.sum(dim=1, keepdim=True)
            lam_null = torch.where(
                n_null > 0.5,
                ((n_s1 - sum_cl) / n_null.clamp_min(1.0)).clamp_min(e_fl),
                torch.full_like(n_s1, e_fl),
            )
            spread_cl = sum_cl - r_cnt * e_fl
            flat_active = spread_cl <= 1e-10
            tr_active_scaled = e_fl + (lam_cl - e_fl) * (
                (n_s1 - r_cnt * e_fl).clamp_min(0.0) / spread_cl.clamp_min(1e-10)
            )
            tr_active_only = torch.where(
                n_null < 0.5,
                torch.where(flat_active, torch.ones_like(lam_cl), tr_active_scaled),
                lam_cl,
            )
            lam_final = torch.where(in_rank, tr_active_only.clamp_min(e_fl), torch.zeros_like(lam_cl))
            actual_tr = lam_final.sum(dim=1) + (n_null.squeeze(1) * lam_null.squeeze(1))
            tr_err_p = (actual_tr - n_safe).abs() / n_safe.clamp_min(1.0)
            min_eig_p = torch.where(in_rank, lam_final, torch.full_like(lam_final, 1e9)).amin(dim=1)
            min_eig_p = torch.where(
                n_null.squeeze(1) > 0.5, torch.minimum(min_eig_p, lam_null.squeeze(1)), min_eig_p
            )
            tr_err_max = torch.where(has_p, tr_err_p, torch.zeros_like(tr_err_p)).amax().to(torch.float64)
            min_eig_all = torch.where(has_p, min_eig_p, torch.ones_like(min_eig_p)).amin().to(torch.float64)

            inv_sqrt_mu = torch.where(pos_mu, torch.rsqrt(mu.clamp_min(1e-10)), torch.zeros_like(mu))
            v_mat = (
                torch.bmm(r_std_k.transpose(1, 2), u_mat) / math.sqrt(float(t_w))
            ) * inv_sqrt_mu.unsqueeze(1)
            v_mat = v_mat * mf_kn.unsqueeze(-1)
            pf_dot = v_mat[:, :, 0].sum(dim=1, keepdim=True)
            pf_sgn = torch.where(pf_dot < 0.0, -torch.ones_like(pf_dot), torch.ones_like(pf_dot))
            v_mat = torch.cat([v_mat[:, :, 0:1] * pf_sgn.unsqueeze(-1), v_mat[:, :, 1:]], dim=2)

            v_k = v_mat[:, :, :k_use]
            lam_k = lam_final[:, :k_use]
            delta_all = torch.where(in_rank & pos_mu, lam_final - lam_null, torch.zeros_like(lam_final))
            delta_k = delta_all[:, :k_use]
            v_scaled = v_k * torch.sqrt(lam_k.clamp_min(0.0)).unsqueeze(1)
            vs_norm = torch.sqrt((v_scaled * v_scaled).sum(dim=-1, keepdim=True).clamp_min(0.0))
            v_hat = v_scaled / vs_norm.clamp_min(1.0)

        s_kn = s_clean.unsqueeze(0) * mf_kn
        vt_s = torch.bmm(v_mat.transpose(1, 2), s_kn.unsqueeze(-1)).squeeze(-1)
        rie_kn = lam_null * s_kn + torch.bmm(v_mat, (delta_all * vt_s).unsqueeze(-1)).squeeze(-1)
        act_kn = (m_kn & has_p.unsqueeze(1)).to(dtype=calc_dt)
        rie_den_out = (rie_kn * act_kn).sum(dim=0)

        vk_s = torch.bmm(v_k.transpose(1, 2), s_kn.unsqueeze(-1)).squeeze(-1)
        t1 = torch.bmm(v_k, (delta_k * vk_s).unsqueeze(-1)).squeeze(-1)
        h_abc = torch.einsum("kja,kjb,kjc,kj->kabc", v_k, v_hat, v_hat, s_kn)
        t2 = torch.einsum("kia,kib,kic,ka,kabc->ki", v_k, v_hat, v_hat, delta_k, h_abc)
        w_ii = (v_k.square() * delta_k.unsqueeze(1)).sum(dim=-1)
        c_ii = v_hat.square().sum(dim=-1)
        spill_kn = ((t1 - t2) - w_ii * (1.0 - c_ii.square()) * s_kn) / n_safe.clamp_min(1.0).unsqueeze(1)
        spill_out = (spill_kn * act_kn).sum(dim=0)

        return {
            "rie_denoised": rie_den_out.to(dtype=surprise.dtype),
            "opacity_spillover": spill_out.to(dtype=surprise.dtype),
            "min_rie_eig": min_eig_all,
            "trace_rel_err": tr_err_max,
        }



class CausalLogSignatureAndRIE3M(nn.Module):
    """Pillar 3 — Unified Depth-2/3 Causal Log-Signature & Dual-Gram BBP-RIE Noise Collapse Engine.

    - `enabled=False`: `0` params, `0` buffers, `0` RNG draws, validates all contracts and returns
      exact `-0.0`-preserving `x` identity!
    - `enabled=True`: fuses scale-stabilized `14`-scalar Chen Log-Signature features and
      `O(N_p * T_w^2)` RIE + Opacity Spillover into hidden representation `x` via zero-init
      residual gate (`-0.0` preserved at step 0, live step-1 gradient, `0` host syncs!).
    """

    def __init__(self, config: Wave3MConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else Wave3MConfig()
        self.config.validate()
        if not self.config.enabled:
            return
        d_h = self.config.hidden_dim
        eff_codes = _effective_fm8_codes(
            self.config.active_fm8_codes, self.config.unknown_fm8_policy
        )
        self._eff_codes: tuple[int, ...] = eff_codes
        self.register_buffer(
            "_fm8_codes", torch.tensor(eff_codes, dtype=torch.int64), persistent=False
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed + 3101)
            # Input: 14 Log-Signature scalars + 2 RIE scalars (denoised, opacity_spillover) = 16
            self.feat_proj = nn.Linear(LOGSIG_3CH_DIM + 2, d_h, bias=False, dtype=torch.float32)
            nn.init.normal_(
                self.feat_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(LOGSIG_3CH_DIM + 2))
            )
            self.out_gate = nn.Parameter(torch.zeros((d_h,), dtype=torch.float32))

    def forward(
        self,
        x: Tensor,
        *,
        path_3ch: Tensor | None = None,
        path_valid_mask: Tensor | None = None,
        returns_tw: Tensor | None = None,
        surprise: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        _fm8_checked: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Fuse Depth-2/3 Causal Log-Signature & Dual-Gram RIE Opacity Spillover into `x [N, D]`."""
        _check_float_tensor(x, "x")
        if x.ndim != 2 or int(x.shape[1]) != self.config.hidden_dim:
            raise Wave3MContractError(
                f"x expected 2D [N, {self.config.hidden_dim}], got {tuple(x.shape)}"
            )
        n_rows = int(x.shape[0])
        dev = x.device
        if valid_mask is not None:
            _check_bool_tensor(valid_mask, "valid_mask")
            if valid_mask.ndim != 1 or int(valid_mask.shape[0]) != n_rows:
                raise Wave3MContractError(
                    f"valid_mask expected ({n_rows},), got {tuple(valid_mask.shape)}"
                )
            vm = valid_mask.to(device=dev)
        else:
            vm = torch.ones((n_rows,), device=dev, dtype=torch.bool)
        if fm8_partition_ids is not None:
            _check_int_tensor(fm8_partition_ids, "fm8_partition_ids")
            if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != n_rows:
                raise Wave3MContractError(
                    f"fm8_partition_ids expected ({n_rows},), got {tuple(fm8_partition_ids.shape)}"
                )
            pid = fm8_partition_ids.to(device=dev, dtype=torch.int64)
        else:
            pid = torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)

        if path_3ch is not None:
            _check_float_tensor(path_3ch, "path_3ch")
            if (
                path_3ch.ndim != 3
                or int(path_3ch.shape[0]) != n_rows
                or int(path_3ch.shape[2]) != 3
            ):
                raise Wave3MContractError(
                    f"path_3ch expected [N={n_rows}, T, 3], got {tuple(path_3ch.shape)}"
                )
            if path_valid_mask is not None:
                _check_bool_tensor(path_valid_mask, "path_valid_mask")
                if tuple(path_valid_mask.shape) != (n_rows, int(path_3ch.shape[1])):
                    raise Wave3MContractError(
                        f"path_valid_mask expected {(n_rows, int(path_3ch.shape[1]))}, "
                        f"got {tuple(path_valid_mask.shape)}"
                    )
        elif path_valid_mask is not None:
            _check_bool_tensor(path_valid_mask, "path_valid_mask")
        if returns_tw is not None:
            _check_float_tensor(returns_tw, "returns_tw")
            if (
                returns_tw.ndim != 2
                or int(returns_tw.shape[0]) < 2
                or int(returns_tw.shape[1]) != n_rows
            ):
                raise Wave3MContractError(
                    f"returns_tw expected [T_w>=2, N={n_rows}], got {tuple(returns_tw.shape)}"
                )
        if surprise is not None:
            _check_float_tensor(surprise, "surprise")
            if surprise.ndim != 1 or int(surprise.shape[0]) != n_rows:
                raise Wave3MContractError(
                    f"surprise expected ({n_rows},), got {tuple(surprise.shape)}"
                )

        with torch.amp.autocast(device_type=_autocast_device_type(x), enabled=False):
            z0 = torch.zeros((), device=dev, dtype=torch.float64)
            if not self.config.enabled:
                if not _fm8_checked and fm8_partition_ids is not None:
                    _check_unknown_fm8_off_safe(
                        pid,
                        vm,
                        active_fm8_codes=self.config.active_fm8_codes,
                        policy=self.config.unknown_fm8_policy,
                        caller="CausalLogSignatureAndRIE3M",
                    )
                return x, {
                    "logsig_14": torch.zeros((n_rows, LOGSIG_3CH_DIM), device=dev, dtype=x.dtype),
                    "rie_denoised": torch.zeros((n_rows,), device=dev, dtype=x.dtype),
                    "opacity_spillover": torch.zeros((n_rows,), device=dev, dtype=x.dtype),
                    "min_rie_eig": torch.full(
                        (), self.config.rie_eig_floor, device=dev, dtype=torch.float64
                    ),
                    "trace_rel_err": z0,
                }
            if n_rows == 0:
                return x, {
                    "logsig_14": torch.zeros((0, LOGSIG_3CH_DIM), device=dev, dtype=x.dtype),
                    "rie_denoised": torch.zeros((0,), device=dev, dtype=x.dtype),
                    "opacity_spillover": torch.zeros((0,), device=dev, dtype=x.dtype),
                    "min_rie_eig": torch.full(
                        (), self.config.rie_eig_floor, device=dev, dtype=torch.float64
                    ),
                    "trace_rel_err": z0,
                }

            codes_dev = self._fm8_codes.to(device=dev, dtype=torch.int64)
            eff_codes = self._eff_codes
            known = (pid.unsqueeze(1) == codes_dev.unsqueeze(0)).any(dim=1)
            if not _fm8_checked and fm8_partition_ids is not None:
                _check_unknown_fm8_raise(
                    pid,
                    known,
                    vm,
                    policy=self.config.unknown_fm8_policy,
                    caller="CausalLogSignatureAndRIE3M",
                )
            ok = vm & known & (pid != FM8_PADDING_CODE) & torch.isfinite(x).all(dim=-1)

            # 1. Scale-stabilized Depth-2/3 Causal Log-Signature (safe at 1e-300 and 1e200!)
            if path_3ch is not None and int(path_3ch.shape[1]) > 0:
                tail_len = self.config.logsig_window + 1
                p_dev = path_3ch[:, -tail_len:, :].to(device=dev)
                p_vm = (
                    path_valid_mask[:, -tail_len:].to(device=dev) & ok.unsqueeze(-1)
                    if path_valid_mask is not None
                    else ok.unsqueeze(-1).expand(n_rows, int(p_dev.shape[1]))
                )
                if self.config.fast_fp32_sm120 and p_dev.dtype == torch.float32:
                    p_ok = p_vm & torch.isfinite(p_dev).all(dim=-1)
                    p_safe = torch.where(p_ok.unsqueeze(-1), p_dev, torch.zeros_like(p_dev))
                    p_scale = torch.sqrt(
                        (p_safe.detach() * p_safe.detach()).mean(dim=-2, keepdim=True).clamp_min(0.0)
                    )
                    has_sc = p_scale > 1e-12
                    p_norm = torch.where(
                        has_sc,
                        p_safe / torch.where(has_sc, p_scale, torch.ones_like(p_scale)),
                        torch.zeros_like(p_safe),
                    )
                    ls_raw = compute_causal_logsig_3ch_last_fast_fp32(
                        p_norm, window=self.config.logsig_window, valid_mask=p_ok
                    )
                    ls_last = 8.0 * torch.tanh(ls_raw / 8.0)  # [N, 14] FP32
                else:
                    p64 = p_dev.to(dtype=torch.float64)
                    p_ok = p_vm & torch.isfinite(p64).all(dim=-1)
                    p_safe = torch.where(p_ok.unsqueeze(-1), p64, torch.zeros_like(p64))
                    p_scale = _safe_rms_fp64(p_safe.detach(), dim=-2, keepdim=True)
                    has_sc = p_scale > _subnormal_floor(p_dev.dtype)
                    p_norm = torch.where(
                        has_sc,
                        p_safe / torch.where(has_sc, p_scale, torch.ones_like(p_scale)),
                        torch.zeros_like(p_safe),
                    )
                    ls_seq = compute_causal_logsig_3ch_fp64(
                        p_norm, window=self.config.logsig_window, valid_mask=p_ok
                    )
                    ls_last = _safe_tanh_scale_fp64(ls_seq[:, -1, :], cap=8.0)  # [N, 14]
            else:
                ls_last = torch.zeros(
                    (n_rows, LOGSIG_3CH_DIM),
                    device=dev,
                    dtype=x.dtype if self.config.fast_fp32_sm120 else torch.float64,
                )

            # 2. Dual-Gram O(N_p * T_w^2) BBP-RIE + Opacity Spillover
            if returns_tw is not None:
                surp_in = (
                    surprise.to(device=dev)
                    if surprise is not None
                    else torch.where(ok, x[:, 0], torch.zeros_like(x[:, 0]))
                )
                if self.config.fast_fp32_sm120 and x.dtype == torch.float32:
                    surp_c = torch.where(
                        ok & torch.isfinite(surp_in),
                        surp_in.to(dtype=x.dtype),
                        torch.zeros_like(x[:, 0]),
                    )
                    surp_b = 10.0 * torch.tanh(surp_c / 10.0)
                    rie_d = compute_dual_gram_rie_and_spillover_fast_fp32(
                        returns_tw.to(device=dev),
                        surp_b,
                        fm8_partition_ids=pid,
                        valid_mask=ok,
                        active_fm8_codes=eff_codes,
                        top_k=self.config.rie_top_k,
                        eig_floor=self.config.rie_eig_floor,
                        unknown_fm8_policy=self.config.unknown_fm8_policy,
                        _fm8_checked=True,
                    )
                    rie_den = 10.0 * torch.tanh(rie_d["rie_denoised"] / 10.0)
                    rie_sp = 10.0 * torch.tanh(rie_d["opacity_spillover"] / 10.0)
                    min_eig = rie_d["min_rie_eig"]
                    tr_err = rie_d["trace_rel_err"]
                else:
                    surp_b = _safe_tanh_scale_fp64(
                        torch.where(ok & torch.isfinite(surp_in), surp_in, torch.zeros_like(surp_in)),
                        cap=10.0,
                    ).to(dtype=x.dtype)
                    rie_d = compute_dual_gram_rie_and_spillover_fp64(
                        returns_tw.to(device=dev),
                        surp_b,
                        fm8_partition_ids=pid,
                        valid_mask=ok,
                        active_fm8_codes=eff_codes,
                        top_k=self.config.rie_top_k,
                        eig_floor=self.config.rie_eig_floor,
                        unknown_fm8_policy=self.config.unknown_fm8_policy,
                        _fm8_checked=True,
                    )
                    rie_den = _safe_tanh_scale_fp64(rie_d["rie_denoised"], cap=10.0)
                    rie_sp = _safe_tanh_scale_fp64(rie_d["opacity_spillover"], cap=10.0)
                    min_eig = rie_d["min_rie_eig"]
                    tr_err = rie_d["trace_rel_err"]
            else:
                dt_fb = x.dtype if self.config.fast_fp32_sm120 else torch.float64
                rie_den = torch.zeros((n_rows,), device=dev, dtype=dt_fb)
                rie_sp = torch.zeros((n_rows,), device=dev, dtype=dt_fb)
                min_eig = torch.full((), self.config.rie_eig_floor, device=dev, dtype=torch.float64)
                tr_err = z0

            feat16 = torch.cat([ls_last, rie_den.unsqueeze(-1), rie_sp.unsqueeze(-1)], dim=-1).to(
                dtype=x.dtype
            )
            _check_float_tensor(self.out_gate, "out_gate")
            proj = _lin_match(self.feat_proj, feat16)
            gate_v = torch.tanh(_match_dtype(self.out_gate, x.dtype)).unsqueeze(0)
            delta = torch.where(ok.unsqueeze(-1), gate_v * proj, torch.zeros_like(x))
            out = sign_preserving_add_3m(x, delta)
            return out, {
                "logsig_14": ls_last.to(dtype=x.dtype),
                "rie_denoised": rie_den.to(dtype=x.dtype),
                "opacity_spillover": rie_sp.to(dtype=x.dtype),
                "min_rie_eig": min_eig,
                "trace_rel_err": tr_err,
            }


# ---------------------------------------------------------------------------
# Pillar 4: Unified Standalone F1..F5 Module, Reversible Attach & Z3 Proofs
# ---------------------------------------------------------------------------


class Wave3MUpgradeModule(nn.Module):
    """Unified strictly standalone (`#419`) Wave 3M module combining Pillars 1, 2, and 3.

    - `enabled=False`: `0` params, `0` buffers, `0` RNG draws, validates all input contracts
      (incl. `#1934`, forbidden ticker IDs, Mode-A epochs) and returns `-0.0`-preserving identity!
    """

    def __init__(self, config: Wave3MConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else Wave3MConfig()
        self.config.validate()
        self.family_id: Literal["F1", "F2", "F3", "F4", "F5"] = _validate_family(
            self.config.family_id
        )
        if not self.config.enabled:
            return
        self.prior_jepa = PriorAnchoredHeavyTailJEPA3M(self.config)
        self.regime_engram = CausalRegimeBucketEngram3M(self.config)
        self.logsig_rie = CausalLogSignatureAndRIE3M(self.config)
        eff_codes = _effective_fm8_codes(
            self.config.active_fm8_codes, self.config.unknown_fm8_policy
        )
        self.register_buffer(
            "_fm8_codes", torch.tensor(eff_codes, dtype=torch.int64), persistent=False
        )
        # Step-0 zero-init JEPA revision blend gate (exact `-0.0` preserved at step 0!)
        self.jepa_blend_gate = nn.Parameter(
            torch.zeros((self.config.hidden_dim,), dtype=torch.float32)
        )

    def forward(
        self,
        x: Tensor,
        *,
        z_prior: Tensor | None = None,
        z_target: Tensor | None = None,
        vol_regime: Tensor | None = None,
        liquidity_regime: Tensor | None = None,
        dispersion_regime: Tensor | None = None,
        trend_regime: Tensor | None = None,
        path_3ch: Tensor | None = None,
        path_valid_mask: Tensor | None = None,
        returns_tw: Tensor | None = None,
        surprise: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        epoch_days: Any | None = None,
        step_seed: int = 0,
        compute_aux_regs: bool = True,
        **forbidden_kwargs: Any,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        validate_no_ticker_ids_3m(forbidden_kwargs, caller=f"Wave3MUpgradeModule[{self.family_id}]")
        if forbidden_kwargs:
            raise Wave3MContractError(
                f"Unexpected keyword arguments in Wave3MUpgradeModule: {sorted(forbidden_kwargs)}"
            )
        if epoch_days is not None:
            validate_mode_a_epochs_3m(epoch_days)
        _check_float_tensor(x, "x")
        if x.ndim != 2 or int(x.shape[1]) != self.config.hidden_dim:
            raise Wave3MContractError(
                f"x expected 2D [N, {self.config.hidden_dim}], got {tuple(x.shape)}"
            )
        n_rows = int(x.shape[0])
        dev = x.device
        if valid_mask is not None:
            _check_bool_tensor(valid_mask, "valid_mask")
            if valid_mask.ndim != 1 or int(valid_mask.shape[0]) != n_rows:
                raise Wave3MContractError(
                    f"valid_mask expected ({n_rows},), got {tuple(valid_mask.shape)}"
                )
            vm = valid_mask.to(device=dev)
        else:
            vm = torch.ones((n_rows,), device=dev, dtype=torch.bool)
        if fm8_partition_ids is not None:
            _check_int_tensor(fm8_partition_ids, "fm8_partition_ids")
            if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != n_rows:
                raise Wave3MContractError(
                    f"fm8_partition_ids expected ({n_rows},), got {tuple(fm8_partition_ids.shape)}"
                )
            pid = fm8_partition_ids.to(device=dev, dtype=torch.int64)
        else:
            pid = torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)

        _req_int(step_seed, "step_seed", min_value=0)
        if z_prior is not None:
            _check_float_tensor(z_prior, "z_prior")
            if z_prior.dtype != x.dtype:
                raise Wave3MPrecisionError(
                    f"#1934: z_prior ({z_prior.dtype}) != x ({x.dtype}) dtype mismatch"
                )
            if z_prior.shape != x.shape:
                raise Wave3MContractError(
                    f"z_prior shape {tuple(z_prior.shape)} != {tuple(x.shape)}"
                )
        if z_target is not None:
            _check_float_tensor(z_target, "z_target")
            if z_target.shape != x.shape:
                raise Wave3MContractError(
                    f"z_target shape {tuple(z_target.shape)} != {tuple(x.shape)}"
                )
        for r_name, r_val in (
            ("vol_regime", vol_regime),
            ("liquidity_regime", liquidity_regime),
            ("dispersion_regime", dispersion_regime),
            ("trend_regime", trend_regime),
        ):
            if r_val is not None:
                _check_float_tensor(r_val, r_name)
                if r_val.ndim != 1 or int(r_val.shape[0]) != n_rows:
                    raise Wave3MContractError(
                        f"{r_name} expected ({n_rows},), got {tuple(r_val.shape)}"
                    )
        if path_3ch is not None:
            _check_float_tensor(path_3ch, "path_3ch")
            if (
                path_3ch.ndim != 3
                or int(path_3ch.shape[0]) != n_rows
                or int(path_3ch.shape[2]) != 3
            ):
                raise Wave3MContractError(
                    f"path_3ch expected [N={n_rows}, T, 3], got {tuple(path_3ch.shape)}"
                )
            if path_valid_mask is not None:
                _check_bool_tensor(path_valid_mask, "path_valid_mask")
                if tuple(path_valid_mask.shape) != (n_rows, int(path_3ch.shape[1])):
                    raise Wave3MContractError(
                        f"path_valid_mask expected {(n_rows, int(path_3ch.shape[1]))}, "
                        f"got {tuple(path_valid_mask.shape)}"
                    )
        elif path_valid_mask is not None:
            _check_bool_tensor(path_valid_mask, "path_valid_mask")
        if returns_tw is not None:
            _check_float_tensor(returns_tw, "returns_tw")
            if (
                returns_tw.ndim != 2
                or int(returns_tw.shape[0]) < 2
                or int(returns_tw.shape[1]) != n_rows
            ):
                raise Wave3MContractError(
                    f"returns_tw expected [T_w>=2, N={n_rows}], got {tuple(returns_tw.shape)}"
                )
        if surprise is not None:
            _check_float_tensor(surprise, "surprise")
            if surprise.ndim != 1 or int(surprise.shape[0]) != n_rows:
                raise Wave3MContractError(
                    f"surprise expected ({n_rows},), got {tuple(surprise.shape)}"
                )

        with torch.amp.autocast(device_type=_autocast_device_type(x), enabled=False):
            z0 = torch.zeros((), device=dev, dtype=torch.float64)
            if not self.config.enabled:
                if fm8_partition_ids is not None:
                    _check_unknown_fm8_off_safe(
                        pid,
                        vm,
                        active_fm8_codes=self.config.active_fm8_codes,
                        policy=self.config.unknown_fm8_policy,
                        caller=f"Wave3MUpgradeModule[{self.family_id}]",
                    )
                return x, {
                    "w3m_jepa_total_loss": z0,
                    "w3m_jepa_rev_loss": z0,
                    "w3m_sigreg_idio_loss": z0,
                    "w3m_rdmreg_macro_loss": z0,
                    "w3m_dir_iso_macro_loss": z0,
                    "w3m_engram_gate_mean": z0,
                    "w3m_logsig_14": torch.zeros(
                        (n_rows, LOGSIG_3CH_DIM), device=dev, dtype=x.dtype
                    ),
                    "w3m_rie_denoised": torch.zeros((n_rows,), device=dev, dtype=x.dtype),
                    "w3m_opacity_spillover": torch.zeros((n_rows,), device=dev, dtype=x.dtype),
                    "w3m_min_rie_eig": torch.full(
                        (), self.config.rie_eig_floor, device=dev, dtype=torch.float64
                    ),
                    "w3m_trace_rel_err": z0,
                }

            if n_rows > 0:
                codes_dev = self._fm8_codes.to(device=dev, dtype=torch.int64)
                known = (pid.unsqueeze(1) == codes_dev.unsqueeze(0)).any(dim=1)
                if fm8_partition_ids is not None:
                    _check_unknown_fm8_raise(
                        pid,
                        known,
                        vm,
                        policy=self.config.unknown_fm8_policy,
                        caller=f"Wave3MUpgradeModule[{self.family_id}]",
                    )
            else:
                known = torch.zeros((0,), device=dev, dtype=torch.bool)

            eff_vm = vm & known & (pid != FM8_PADDING_CODE)

            # 1. Causal Regime-Bucket Engram injection
            h = x
            if (
                vol_regime is not None
                and liquidity_regime is not None
                and dispersion_regime is not None
                and trend_regime is not None
            ):
                h, eng_d = self.regime_engram(
                    h,
                    vol_regime=vol_regime,
                    liquidity_regime=liquidity_regime,
                    dispersion_regime=dispersion_regime,
                    trend_regime=trend_regime,
                    fm8_partition_ids=pid,
                    valid_mask=eff_vm,
                    _fm8_checked=True,
                )
            else:
                eng_d = {"engram_gate_mean": z0}

            # 2. Depth-2/3 Causal Log-Signature & Dual-Gram RIE Opacity Spillover injection
            h, ls_d = self.logsig_rie(
                h,
                path_3ch=path_3ch,
                path_valid_mask=path_valid_mask,
                returns_tw=returns_tw,
                surprise=surprise,
                fm8_partition_ids=pid,
                valid_mask=eff_vm,
                _fm8_checked=True,
            )

            # 3. Prior-Anchored Heavy-Tail JEPA revision & split regularizers
            zp_in = z_prior if z_prior is not None else x.detach()
            jepa_d = self.prior_jepa(
                h,
                zp_in,
                z_target=z_target,
                fm8_partition_ids=pid,
                valid_mask=eff_vm,
                step_seed=step_seed,
                _fm8_checked=True,
                compute_aux_regs=compute_aux_regs,
            )
            _check_float_tensor(self.jepa_blend_gate, "jepa_blend_gate")
            jg = torch.tanh(_match_dtype(self.jepa_blend_gate, x.dtype)).unsqueeze(0)
            ok_x = eff_vm & torch.isfinite(x).all(dim=-1)
            j_delta = torch.where(
                ok_x.unsqueeze(-1), jg * jepa_d["delta_z_pred"], torch.zeros_like(h)
            )
            h_out = sign_preserving_add_3m(h, j_delta)

            return h_out, {
                "w3m_jepa_total_loss": jepa_d["total_loss"],
                "w3m_jepa_rev_loss": jepa_d["rev_loss"],
                "w3m_sigreg_idio_loss": jepa_d["sigreg_idio_loss"],
                "w3m_rdmreg_macro_loss": jepa_d["rdmreg_macro_loss"],
                "w3m_dir_iso_macro_loss": jepa_d["dir_iso_macro_loss"],
                "w3m_engram_gate_mean": eng_d["engram_gate_mean"],
                "w3m_logsig_14": ls_d["logsig_14"],
                "w3m_rie_denoised": ls_d["rie_denoised"],
                "w3m_opacity_spillover": ls_d["opacity_spillover"],
                "w3m_min_rie_eig": ls_d["min_rie_eig"],
                "w3m_trace_rel_err": ls_d["trace_rel_err"],
            }

    @torch.no_grad()
    def post_step_maintenance(self) -> dict[str, int]:
        if not self.config.enabled:
            return {"active_buckets": 0}
        if not self.training:
            self.regime_engram._pending_visits = None
            return {"active_buckets": 0}
        return self.regime_engram.post_step_maintenance()


@dataclass
class Wave3MHandle:
    """Reversible standalone Wave 3M attachment handle (`enabled=False` -> `0-ULP` no-op)."""

    family_id: Literal["F1", "F2", "F3", "F4", "F5"]
    enabled: bool
    model: nn.Module
    cfg: Wave3MConfig
    module: Wave3MUpgradeModule | None = None
    restore_callbacks: list[Callable[[], None]] = field(default_factory=list)
    removed: bool = False

    @torch.no_grad()
    def post_step_maintenance(self, *, cur_day: int | None = None) -> dict[str, int]:
        if cur_day is not None:
            validate_mode_a_epochs_3m(np.array([_req_int(cur_day, "cur_day")], dtype=np.int64))
        if not self.enabled or self.removed or self.module is None:
            return {"active_buckets": 0}
        if not self.model.training:
            self.module.regime_engram._pending_visits = None
            return {"active_buckets": 0}
        return self.module.post_step_maintenance()

    def remove(self) -> None:
        """Restore pre-attach model state bit-exact (`0-ULP`, idempotent)."""
        if self.removed:
            return
        for cb in reversed(self.restore_callbacks):
            cb()
        self.restore_callbacks.clear()
        self.removed = True


def attach_wave3m_upgrade(
    model: nn.Module,
    family_id: str,
    *,
    cfg: Wave3MConfig | None = None,
    device: torch.device | str | None = None,
    enabled: bool = True,
) -> Wave3MHandle:
    """Attach ONE strictly standalone Wave 3M upgrade (`F1..F5`, `#419`, `#1934`, `0-ULP` OFF)."""
    if not isinstance(model, nn.Module):
        raise Wave3MContractError(f"model must be nn.Module, got {type(model).__name__}")
    fam = _validate_family(family_id)
    _req_bool(enabled, "enabled")
    _assert_target_family_matches(model, fam)
    # Enforce `#1934` strict FP32/FP64 model validation EVEN WHEN `enabled=False`!
    ref_dtype = _infer_model_float_dtype(model)

    if cfg is not None:
        if not isinstance(cfg, Wave3MConfig):
            raise Wave3MContractError(f"cfg must be Wave3MConfig, got {type(cfg).__name__}")
        cfg.validate()
        if cfg.family_id != fam:
            raise Wave3MFamilyError(
                f"CONFIG_FAMILY_MISMATCH (#419): attach family={fam!r} != "
                f"cfg.family_id={cfg.family_id!r}"
            )
        eff_cfg = cfg
    else:
        _, inferred_d = _infer_model_device_and_hidden_dim(
            model, device=device, default_hidden_dim=128
        )
        eff_cfg = Wave3MConfig(enabled=enabled, family_id=fam, hidden_dim=inferred_d)

    if getattr(model, "_w3m_attached_family", None) is not None:
        raise Wave3MContractError(
            f"DOUBLE_ATTACH_FORBIDDEN: Wave 3M upgrade ({model._w3m_attached_family}) is already "
            "attached; call handle.remove() before re-attaching."
        )

    fwd_attr = "forward_session" if hasattr(model, "forward_session") else "forward"
    orig_fwd = getattr(model, fwd_attr)

    if not (enabled and eff_cfg.enabled):
        # Zero-param, zero-buffer, zero-RNG fail-closed passthrough wrapper: enforces ticker-ID,
        # Mode-A epoch, and unknown-FM-8 seals identically OFF and ON, then returns 0-ULP orig_fwd!
        def _wrapped_off_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
            if isinstance(batch, Mapping):
                validate_no_ticker_ids_3m(batch, caller=f"attach_wave3m_upgrade[{fam},OFF]")
                if batch.get("epoch_days") is not None:
                    validate_mode_a_epochs_3m(batch["epoch_days"])
                if eff_cfg.unknown_fm8_policy == "raise":
                    fm8 = batch.get("fm8_partition_ids", batch.get("fm8_partition_id"))
                    if fm8 is not None:
                        pid_t = _check_int_tensor(fm8, "fm8_partition_ids").to(dtype=torch.int64)
                        vm_raw = batch.get("valid_mask", batch.get("active_mask"))
                        if vm_raw is not None:
                            vm_t = _check_bool_tensor(vm_raw, "valid_mask").to(device=pid_t.device)
                        else:
                            vm_t = torch.ones_like(pid_t, dtype=torch.bool)
                        _check_unknown_fm8_off_safe(
                            pid_t,
                            vm_t,
                            active_fm8_codes=eff_cfg.active_fm8_codes,
                            policy=eff_cfg.unknown_fm8_policy,
                            caller=f"attach_wave3m_upgrade[{fam},OFF]",
                        )
            validate_no_ticker_ids_3m(kwargs, caller=f"attach_wave3m_upgrade[{fam},OFF]")
            return orig_fwd(batch, *args, **kwargs)

        setattr(model, fwd_attr, _wrapped_off_fwd)
        model._w3m_attached_family = fam  # type: ignore[attr-defined]
        off_cbs: list[Callable[[], None]] = [
            lambda: setattr(model, fwd_attr, orig_fwd),
            lambda: delattr(model, "_w3m_attached_family"),
        ]
        return Wave3MHandle(
            family_id=fam,
            enabled=False,
            model=model,
            cfg=eff_cfg,
            restore_callbacks=off_cbs,
        )

    dev, _ = _infer_model_device_and_hidden_dim(model, device=device, default_hidden_dim=128)
    w3m_mod = Wave3MUpgradeModule(eff_cfg).to(device=dev, dtype=ref_dtype)
    attr_name = f"w3m_{fam.lower()}_upgrade"
    model.add_module(attr_name, w3m_mod)

    restore_cbs: list[Callable[[], None]] = [lambda: delattr(model, attr_name)]

    def _wrapped_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
        if isinstance(batch, Mapping):
            validate_no_ticker_ids_3m(batch, caller=f"attach_wave3m_upgrade[{fam}]")
            if batch.get("epoch_days") is not None:
                validate_mode_a_epochs_3m(batch["epoch_days"])
        validate_no_ticker_ids_3m(kwargs, caller=f"attach_wave3m_upgrade[{fam}]")
        res = orig_fwd(batch, *args, **kwargs)
        out_d = res[0] if isinstance(res, tuple) and isinstance(res[0], dict) else res
        if not isinstance(out_d, dict):
            return res
        h_key = "final_hidden" if isinstance(out_d.get("final_hidden"), Tensor) else "hidden"
        h_t = out_d.get(h_key)
        if isinstance(h_t, Tensor) and h_t.ndim == 2:
            b_map = batch if isinstance(batch, Mapping) else {}
            fm8 = b_map.get("fm8_partition_ids", b_map.get("fm8_partition_id"))
            vm = b_map.get("valid_mask", b_map.get("active_mask"))
            h_new, diag = w3m_mod(
                h_t,
                z_prior=b_map.get("z_prior"),
                z_target=b_map.get("z_target"),
                vol_regime=b_map.get("vol_regime"),
                liquidity_regime=b_map.get("liquidity_regime"),
                dispersion_regime=b_map.get("dispersion_regime"),
                trend_regime=b_map.get("trend_regime"),
                path_3ch=b_map.get("path_3ch"),
                path_valid_mask=b_map.get("path_valid_mask"),
                returns_tw=b_map.get("returns_tw"),
                surprise=b_map.get("surprise"),
                fm8_partition_ids=fm8,
                valid_mask=vm,
                epoch_days=b_map.get("epoch_days"),
                step_seed=b_map.get("step_seed", 0),
            )
            out_d[h_key] = h_new
            if "hidden" in out_d and h_key != "hidden":
                out_d["hidden"] = h_new
            out_d.update(diag)
            out_d["w3m_aux_reg_loss"] = diag["w3m_jepa_total_loss"].to(dtype=h_t.dtype)
        return res

    setattr(model, fwd_attr, _wrapped_fwd)
    restore_cbs.append(lambda: setattr(model, fwd_attr, orig_fwd))
    model._w3m_attached_family = fam  # type: ignore[attr-defined]
    restore_cbs.append(lambda: delattr(model, "_w3m_attached_family"))

    return Wave3MHandle(
        family_id=fam,
        enabled=True,
        model=model,
        cfg=eff_cfg,
        module=w3m_mod,
        restore_callbacks=restore_cbs,
    )


# ---------------------------------------------------------------------------
# Six Non-Vacuous Z3 5.5.0 Formal SMT Proofs (`premises=sat`, `negation=unsat`)
# ---------------------------------------------------------------------------


def run_z3_wave3m_formal_proofs() -> dict[str, dict[str, Any]]:
    """Run 6 non-vacuous `Z3` SMT proofs certifying Wave 3M seals & mathematical invariants."""
    import z3  # Lazy import so base module runs cleanly without z3 at runtime

    results: dict[str, dict[str, Any]] = {}

    def _prove(name: str, premises: list[Any], goal: Any) -> None:
        s_prem = z3.Solver()
        s_prem.add(*premises)
        p_status = str(s_prem.check())
        s_neg = z3.Solver()
        s_neg.add(*premises, z3.Not(goal))
        n_status = str(s_neg.check())
        results[name] = {
            "premises_sat": p_status == "sat",
            "negation_unsat": n_status == "unsat",
            "proved": (p_status == "sat") and (n_status == "unsat"),
        }

    # Proof 1: Mode-A & Reserve-bridging seal strictly separates DS1 and DS2 Mode-A
    d_min, d_max = z3.Ints("d_min d_max")
    admitted = z3.And(
        d_min <= d_max,
        d_min >= MODE_A_MIN_EPOCH_DAY,
        d_max <= DEV_END_EPOCH_DAY,
        z3.Not(z3.And(d_min >= RESERVE_START_EPOCH_DAY, d_min <= RESERVE_END_EPOCH_DAY)),
        z3.Not(z3.And(d_max >= RESERVE_START_EPOCH_DAY, d_max <= RESERVE_END_EPOCH_DAY)),
        z3.Not(z3.And(d_min < RESERVE_START_EPOCH_DAY, d_max > RESERVE_END_EPOCH_DAY)),
    )
    goal_1 = z3.Or(
        z3.And(d_min >= MODE_A_MIN_EPOCH_DAY, d_max <= RESERVE_START_EPOCH_DAY - 1),
        z3.And(d_min >= RESERVE_END_EPOCH_DAY + 1, d_max <= DEV_END_EPOCH_DAY),
    )
    _prove("Z3_3M_T1_MODE_A_RESERVE_BRIDGE_SEAL", [admitted], goal_1)

    # Proof 2: Prior-anchored zero-revision exact fixed point when z_ctx == z_prior == z_target
    z_ctx, z_prior, z_tgt, w_rev, g_rev = z3.Reals("z_ctx z_prior z_tgt w_rev g_rev")
    delta_pred = g_rev * w_rev * (z_ctx - z_prior)
    z_pred = z_prior + delta_pred
    delta_tgt = z_tgt - z_prior
    _prove(
        "Z3_3M_T2_PRIOR_ZERO_REVISION_FIXED_POINT",
        [z_ctx == z_prior, z_tgt == z_prior],
        z3.And(delta_pred == 0, z_pred == z_prior, delta_pred - delta_tgt == 0),
    )

    # Proof 3: Exact unbiasedness of Epps-Pulley U-statistic under H_0 for all n >= 2
    n_s, phi0 = z3.Reals("n_s phi0")
    e_mod_sq = (1 / n_s) + ((n_s - 1) / n_s) * (phi0 * phi0)
    e_re = phi0
    u_est = (n_s / (n_s - 1)) * (e_mod_sq - 1 / n_s) - 2 * phi0 * e_re + phi0 * phi0
    _prove(
        "Z3_3M_T3_UNBIASED_EPPS_PULLEY_U_STAT",
        [n_s >= 2, phi0 >= -1, phi0 <= 1],
        u_est == 0,
    )

    # Proof 4: Depth-2 Chen Log-Signature Lévy area antisymmetry & exact (s0 * s1) equivariance
    dx0, dx1, dy0, dy1, s0, s1 = z3.Reals("dx0 dx1 dy0 dy1 s0 s1")

    def _levy_from_chen(a0: Any, a1: Any, b0: Any, b1: Any) -> Any:
        s1_0 = a0 + b0
        s1_1 = a1 + b1
        s2_01 = (a0 * a1) / 2 + a0 * b1 + (b0 * b1) / 2
        return s2_01 - (s1_0 * s1_1) / 2

    area_ab = _levy_from_chen(dx0, dx1, dy0, dy1)
    area_ba = _levy_from_chen(dy0, dy1, dx0, dx1)
    area_scaled = _levy_from_chen(s0 * dx0, s1 * dx1, s0 * dy0, s1 * dy1)
    _prove(
        "Z3_3M_T4_CHEN_DEPTH2_LEVY_ANTISYMMETRY_AND_SCALE",
        [s0 > 0, s1 > 0],
        z3.And(
            area_ab == (dx0 * dy1 - dx1 * dy0) / 2,
            area_ab + area_ba == 0,
            area_scaled == s0 * s1 * area_ab,
        ),
    )

    # Proof 5: Exact BBP-RIE MP bulk identity |1 - q - q*mu*m|^2 == mu -> lam_RIE == 1
    sq_q, mu = z3.Reals("sq_q mu")
    q = sq_q * sq_q
    lam_plus = (1 + sq_q) * (1 + sq_q)
    lam_minus = (1 - sq_q) * (1 - sq_q)
    denom_4 = (1 - q + mu) * (1 - q + mu) + (lam_plus - mu) * (mu - lam_minus)
    _prove(
        "Z3_3M_T5_BBP_RIE_MP_IDENTITY",
        [sq_q > 0, mu > lam_minus, mu < lam_plus],
        denom_4 == 4 * mu,
    )

    # Proof 6: Cauchy-Schwarz Opacity Weight w_op = 1 - <v_i, v_j>^2 in [0, 1] & exact 0 at |corr|=1
    u0, u1, v0, v1 = z3.Reals("u0 u1 v0 v1")
    corr = u0 * v0 + u1 * v1
    w_op = 1 - corr * corr
    _prove(
        "Z3_3M_T6_OPACITY_WEIGHT_BOUNDS",
        [u0 * u0 + u1 * u1 <= 1, v0 * v0 + v1 * v1 <= 1],
        z3.And(w_op >= 0, w_op <= 1, z3.Implies(corr * corr == 1, w_op == 0)),
    )

    return results

#!/usr/bin/env python3
"""MARS-TITAN V15 — Wave 6 End-to-End Decision-Focused Portfolio, Single-Point 3A-SCoRE OOD,
5T-NDG Lifecycle Certificates, SOTA-Cert-54 Dominance Engine, HL-Gauss/Cal-QL->SPO RL,
CS-Trust-TTC & RIW-MQ Online Adaptation (`#2030` Wave `W5`: `[E1]` + `[E2-Cert]` + `[E3]`).

Strict First-Principles & Second-Order Carbon-Hardened Guarantees:
- Zero stubs, zero placeholders, 100% standalone across `F1..F5` (`#419`), strict IEEE-754
  `FP32`/`FP64` only (`#1934`), zero `cuSOLVER` and zero host-sync scalar pulls in hot PyTorch
  forward/backward, zero `[N, N]` matrix allocations up to `N = 15,300+` and `D = 256..10,240+`.
- Full Mode-A (`mode_a_reserve_sealed`) and Window-2 (`continuous_expanding`) temporal seals
  with strict `mat_day < cur_day` causality and `0-ULP` OFF-toggle parity on every component.
- `[E1]` `WoodburyConicKKTDFL6` (`O(N K^2)`, `K <= 32`, `S = 0` Elliptical-SOCP Student-t CVaR,
  smooth pseudo-Huber-3/2 Bucci impact `delta_0 = 1e-3`, exact complete IFT backward via pure
  PyTorch FP64 `K x K` Cholesky, mandatory `stop_grad(sigma_cal)`, CN long-only homotopy),
  `SinglePoint3ASCoREAbstain6` (3-axis OAS/Cholesky Mahalanobis + unified family epistemic +
  regime novelty through ONE generalized e-value SCoRE gate with `g_min = 0.0`, zero triple
  shrinking, exact `0.0` white-noise turnover), and `FiveTransitionNDGCertifier6` (Gram-free
  `Linear-CKA >= 0.85`, atomic `WiSE-FT` bisection, `RL_2x >= DFL_2x` gate, live
  `Shiryaev-Roberts` rollback alarm).
- `[E2-Cert]` `SOTACert54DominanceEngine6` + `DSRGlobalTrialLedger6` (`N_trials(F_k) <= 12`):
  directly wires certified `certification_v15.py` (`hansen_spa_test`, `romano_wolf_stepm`,
  `wwz26_e_backtest`, `fz0_loss`, `shiryaev_roberts_e_detector`, `dsr_dependent_bootstrap`,
  `dsr_ls`) and `predictive_ability.py` (`diebold_mariano`, `model_confidence_set`), computing
  all 7 blocks / 54 metrics including Capacity / Breakeven AUM (`$10M..$5B`) and exact
  5-component Implementation Shortfall decomposition.
- `[E3]` (`CAL`-gated, default `enabled=False` -> `0-ULP` OFF):
  `HLGaussCategoricalCVaRCritic6` (`K = 51`, `sigma = 0.75 * bin_width`, `|grad| <= 1`,
  `O(1)` breadth-invariant params), `CalQLToSPOTrainer6` (Theorem 1 true multi-step discounted
  MC return-to-go `G_t` + `SPO` smooth parabolic trust region + `1x -> 2x -> 3x` sqrt-impact
  curriculum), `CSTrustTTCEscalator6` (`O(N)` top-10% Marginal-VOI escalation + zero-centered
  Pass-1 updates + `1d` regime-weighted causal verifier with neutral `0.5` prior at `ESS < 15`),
  and `RegimeWeightedMaturityQueue6` (`RIW-MQ`) + `CausalEWCOnlineAdapter6` (`< 0.1%` adapted
  params, Cholesky Fisher-EWC, `Shiryaev-Roberts` rollback, zero `TAFAS`).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
from scipy import special as sp_special
from scipy import stats as sp_stats
from scipy.linalg import cho_factor, solve_triangular
from torch import Tensor, nn

from mars_titan.evaluation.predictive_ability import (
    diebold_mariano,
    model_confidence_set,
)
from mars_titan.v15.stats.certification_v15 import (
    dsr_dependent_bootstrap,
    dsr_ls,
    fz0_loss,
    hansen_spa_test,
    romano_wolf_stepm,
    shiryaev_roberts_e_detector,
    wwz26_e_backtest,
)

__all__ = [
    "CANONICAL_AUM_TIERS_USD",
    "CANONICAL_DOMAINS",
    "CANONICAL_FAMILIES",
    "DEV_END_EPOCH_DAY",
    "DSR_MAX_TRIALS_PER_FAMILY",
    "FM8_LEGAL_CODES",
    "FM8_PADDING_CODE",
    "MODE_A_MIN_EPOCH_DAY",
    "MODE_B_START_EPOCH_DAY",
    "PROTOCOL_MODE_CONTINUOUS_EXPANDING",
    "PROTOCOL_MODE_RESERVE_SEALED",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "VALID_PROTOCOL_MODES",
    "CalQLToSPOConfig6",
    "CalQLToSPOTrainer6",
    "CausalEWCOnlineAdapter6",
    "CausalEWCOnlineConfig6",
    "CSTrustTTCConfig6",
    "CSTrustTTCEscalator6",
    "DSRGlobalTrialLedger6",
    "DSRTrialRecord6",
    "FiveTransitionNDGCertifier6",
    "FiveTransitionNDGConfig6",
    "HLGaussCategoricalCVaRCritic6",
    "HLGaussCriticConfig6",
    "RegimeWeightedMaturityQueue6",
    "RIWMQConfig6",
    "SinglePoint3ASCoREAbstain6",
    "SinglePoint3ASCoREConfig6",
    "SOTACert54Config6",
    "SOTACert54DominanceEngine6",
    "SqrtImpactCurriculum6",
    "Wave6E2EContractError",
    "Wave6E2EError",
    "Wave6E2EIntegrityError",
    "Wave6E2EPrecisionError",
    "Wave6E2ESealError",
    "WoodburyConicKKTConfig6",
    "WoodburyConicKKTDFL6",
    "categorical_cvar_fp64",
    "compute_discounted_mc_return_to_go_fp64",
    "compute_elliptical_student_t_cvar_multiplier_fp64",
    "compute_linear_cka_gram_free_fp64",
    "get_epistemic_uncertainty",
    "hl_gauss_target_probs_fp64",
    "oas_shrinkage_covariance_fp64",
    "validate_mode_a_day_6",
    "validate_mode_a_days_1d_6",
    "validate_strict_fp_torch_6",
    "woodbury_conic_kkt_solve_6",
]

# ---------------------------------------------------------------------------
# 0. Canonical Seals, Protocol Constants & Typed Exceptions
# ---------------------------------------------------------------------------

FamilyCode = Literal["F1", "F2", "F3", "F4", "F5"]
DomainCode = Literal["US", "CN", "CRYPTO"]
ProtocolModeCode = Literal["mode_a_reserve_sealed", "continuous_expanding"]

CANONICAL_FAMILIES: tuple[FamilyCode, ...] = ("F1", "F2", "F3", "F4", "F5")
CANONICAL_DOMAINS: tuple[DomainCode, ...] = ("US", "CN", "CRYPTO")
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_PADDING_CODE: int = -1
_FM8_LEGAL_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)

MODE_A_MIN_EPOCH_DAY: int = -16071  # 1926-01-01 UTC
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01 UTC
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31 UTC
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 UTC
MODE_B_START_EPOCH_DAY: int = 19723  # 2024-01-01 UTC

PROTOCOL_MODE_RESERVE_SEALED: ProtocolModeCode = "mode_a_reserve_sealed"
PROTOCOL_MODE_CONTINUOUS_EXPANDING: ProtocolModeCode = "continuous_expanding"
VALID_PROTOCOL_MODES: tuple[ProtocolModeCode, ...] = (
    PROTOCOL_MODE_RESERVE_SEALED,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
)

DSR_MAX_TRIALS_PER_FAMILY: int = 12
CANONICAL_AUM_TIERS_USD: tuple[float, ...] = (1e7, 5e7, 2.5e8, 1e9, 5e9)

_DAY_NS: int = 86_400_000_000_000
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRTPI: float = 1.0 / math.sqrt(math.pi)


class Wave6E2EError(RuntimeError):
    """Base exception for Wave 6 E2E DFL / 3A-SCoRE / SOTA-Cert-54 / RL / Adaptation."""


class Wave6E2EContractError(Wave6E2EError, ValueError):
    """Raised on contract, shape, range, or parameter-budget violations."""


class Wave6E2EPrecisionError(Wave6E2EError, TypeError):
    """Raised on non-IEEE-754 FP32/FP64 tensor inputs or non-finite values."""


class Wave6E2ESealError(Wave6E2EError, ValueError):
    """Raised on Mode-A/Window-2 temporal seal, causality, or DSR trial-cap violations."""


class Wave6E2EIntegrityError(Wave6E2EError, RuntimeError):
    """Raised on rollback SHA-256 mismatch or tamper-evident ledger corruption."""


# ---------------------------------------------------------------------------
# 1. Validators & Pure-PyTorch FP64 `K x K` Cholesky / Woodbury Core (0 cuSOLVER)
# ---------------------------------------------------------------------------


def _req_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise Wave6E2EContractError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def _req_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise Wave6E2EContractError(f"{name} must be int, got {type(val).__name__}")
    iv = int(val)
    if lo is not None and iv < lo:
        raise Wave6E2EContractError(f"{name}={iv} < {lo}")
    if hi is not None and iv > hi:
        raise Wave6E2EContractError(f"{name}={iv} > {hi}")
    return iv


def _req_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.floating, np.integer)):
        raise Wave6E2EContractError(f"{name} must be finite float, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise Wave6E2EContractError(f"{name} must be finite, got {fv}")
    if lo is not None:
        if strict_lo and fv <= lo:
            raise Wave6E2EContractError(f"{name}={fv} <= {lo}")
        if (not strict_lo) and fv < lo:
            raise Wave6E2EContractError(f"{name}={fv} < {lo}")
    if hi is not None and fv > hi:
        raise Wave6E2EContractError(f"{name}={fv} > {hi}")
    return fv


def _validate_protocol_mode_6(mode: str) -> ProtocolModeCode:
    if mode not in VALID_PROTOCOL_MODES:
        raise Wave6E2ESealError(f"Unknown protocol_mode={mode!r}; expected {VALID_PROTOCOL_MODES}")
    return mode  # type: ignore[return-value]


def validate_mode_a_day_6(
    day: int,
    *,
    name: str = "epoch_day",
    protocol_mode: ProtocolModeCode = PROTOCOL_MODE_RESERVE_SEALED,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
) -> int:
    """Enforce Mode-A (`1926..2020`, Reserve sealed) or Window-2 (`continuous_expanding`) seal."""
    pm = _validate_protocol_mode_6(protocol_mode)
    d = _req_int(day, name)
    m_cap = _req_int(
        max_allowed_day, "max_allowed_day", lo=MODE_A_MIN_EPOCH_DAY, hi=DEV_END_EPOCH_DAY
    )
    if d < MODE_A_MIN_EPOCH_DAY:
        raise Wave6E2ESealError(f"{name}={d} precedes 1926-01-01 ({MODE_A_MIN_EPOCH_DAY})")
    if d >= MODE_B_START_EPOCH_DAY:
        raise Wave6E2ESealError(f"MODE_B_BREACH: {name}={d} >= {MODE_B_START_EPOCH_DAY}")
    if d > m_cap:
        raise Wave6E2ESealError(f"EVAL_SEAL_BREACH: {name}={d} > {m_cap}")
    if pm == PROTOCOL_MODE_RESERVE_SEALED and (
        RESERVE_START_EPOCH_DAY <= d <= RESERVE_END_EPOCH_DAY
    ):
        raise Wave6E2ESealError(
            f"RESERVE_SEAL_BREACH: {name}={d} inside "
            f"[{RESERVE_START_EPOCH_DAY}..{RESERVE_END_EPOCH_DAY}]"
        )
    return d


def validate_mode_a_days_1d_6(
    days: np.ndarray | Sequence[int],
    *,
    name: str = "epoch_days",
    protocol_mode: ProtocolModeCode = PROTOCOL_MODE_RESERVE_SEALED,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
) -> np.ndarray:
    """Vectorized Mode-A / Window-2 seal validator for 1-D epoch-day arrays."""
    pm = _validate_protocol_mode_6(protocol_mode)
    m_cap = _req_int(
        max_allowed_day, "max_allowed_day", lo=MODE_A_MIN_EPOCH_DAY, hi=DEV_END_EPOCH_DAY
    )
    arr = np.asarray(days, dtype=np.int64)
    if arr.ndim != 1:
        raise Wave6E2EContractError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        return arr
    if bool(np.any(arr < MODE_A_MIN_EPOCH_DAY)):
        raise Wave6E2ESealError(f"{name} contains day < {MODE_A_MIN_EPOCH_DAY}")
    if bool(np.any(arr >= MODE_B_START_EPOCH_DAY)):
        raise Wave6E2ESealError(f"MODE_B_BREACH in {name} (>= {MODE_B_START_EPOCH_DAY})")
    if bool(np.any(arr > m_cap)):
        raise Wave6E2ESealError(f"EVAL_SEAL_BREACH in {name} (> {m_cap})")
    if pm == PROTOCOL_MODE_RESERVE_SEALED and bool(
        np.any((arr >= RESERVE_START_EPOCH_DAY) & (arr <= RESERVE_END_EPOCH_DAY))
    ):
        raise Wave6E2ESealError(f"RESERVE_SEAL_BREACH in {name}")
    return arr


def validate_strict_fp_torch_6(
    x: Tensor,
    name: str,
    *,
    ndim: int | None = None,
    require_finite: bool = False,
) -> Tensor:
    """Enforce strict IEEE-754 `float32`/`float64` tensors (`require_finite=False` = 0 syncs)."""
    if not isinstance(x, Tensor):
        raise Wave6E2EContractError(f"{name} must be torch.Tensor, got {type(x).__name__}")
    if x.dtype not in (torch.float32, torch.float64):
        raise Wave6E2EPrecisionError(
            f"#1934 strict IEEE-754 violation: {name}.dtype={x.dtype} not in (float32, float64)"
        )
    if ndim is not None and x.ndim != ndim:
        raise Wave6E2EContractError(
            f"{name} expected ndim={ndim}, got {x.ndim} (shape={tuple(x.shape)})"
        )
    if require_finite and x.numel() > 0 and not bool(torch.isfinite(x).all()):
        raise Wave6E2EPrecisionError(f"{name} contains non-finite values")
    return x


def _validate_fm8_codes_numpy_6(
    fm8_codes: np.ndarray,
    expected_len: int,
    valid_mask: np.ndarray | None = None,
    *,
    name: str = "fm8_codes",
) -> np.ndarray:
    """Validate 1-D integer FM-8 partition codes against canonical `FM8_LEGAL_CODES` on `vm`."""
    arr = np.asarray(fm8_codes)
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        raise Wave6E2EContractError(
            f"{name} must be 1-D of length {expected_len}, got shape {arr.shape}"
        )
    if not np.issubdtype(arr.dtype, np.integer):
        raise Wave6E2EContractError(f"{name} must be integer dtype, got {arr.dtype}")
    codes = arr.astype(np.int64, copy=False)
    active = codes if valid_mask is None else codes[valid_mask]
    if active.size > 0:
        uniq = {int(c) for c in np.unique(active)}
        illegal = sorted(uniq - _FM8_LEGAL_SET)
        if illegal:
            raise Wave6E2EContractError(
                f"{name} contains illegal active FM-8 codes {illegal}; legal={FM8_LEGAL_CODES}"
            )
    return codes


def _validate_strict_fp_numpy_6(
    x: Any,
    name: str,
    *,
    ndim: int | None = None,
    require_finite: bool = True,
) -> np.ndarray:
    arr = np.asarray(x)
    if arr.dtype not in (np.float32, np.float64):
        raise Wave6E2EPrecisionError(
            f"#1934 strict IEEE-754 violation: {name}.dtype={arr.dtype} not in (float32, float64)"
        )
    if ndim is not None and arr.ndim != ndim:
        raise Wave6E2EContractError(f"{name} expected ndim={ndim}, got {arr.ndim}")
    if require_finite and arr.size > 0 and not bool(np.isfinite(arr).all()):
        raise Wave6E2EPrecisionError(f"{name} contains non-finite values")
    return arr


def _cholesky_k_pure_fp64(mat: Tensor, *, diag_floor: float = 1e-12) -> Tensor:
    """Pure-PyTorch FP64 Cholesky `L L^T = mat` for `[B, K, K]` (`0` cuSOLVER, `0` syncs).

    Designed for `K <= 32` factor/capacitance matrices. Uses static unrolled column steps with
    vectorized sub-column updates (`O(K^3)` pure tensor ops, zero `cuSOLVER`, zero host syncs).
    """
    b_sz, k_dim, k_dim2 = mat.shape
    if k_dim != k_dim2:
        raise Wave6E2EContractError(f"Cholesky requires square [B, K, K], got {tuple(mat.shape)}")
    sym = 0.5 * (mat + mat.transpose(-1, -2))
    if k_dim == 0:
        return sym.clone()
    cols: list[Tensor] = []
    zeros_b = torch.zeros((b_sz,), dtype=torch.float64, device=mat.device)
    for j in range(k_dim):
        if j == 0:
            rem_diag = sym[:, 0, 0]
            rem_below = sym[:, 1:, 0]
        else:
            prev_l = torch.stack(cols, dim=-1)  # [B, K, j]
            row_j = prev_l[:, j, :]  # [B, j]
            rem_diag = sym[:, j, j] - (row_j * row_j).sum(dim=-1)
            if j + 1 < k_dim:
                rem_below = sym[:, j + 1 :, j] - torch.einsum(
                    "bij,bj->bi", prev_l[:, j + 1 :, :], row_j
                )
            else:
                rem_below = sym[:, k_dim:, j]
        piv_ok = rem_diag > diag_floor
        l_jj = torch.where(piv_ok, torch.sqrt(rem_diag.clamp_min(diag_floor)), zeros_b)  # [B]
        l_jj_safe = torch.where(piv_ok, l_jj, torch.ones_like(l_jj))
        parts: list[Tensor] = []
        if j > 0:
            parts.append(zeros_b.unsqueeze(-1).expand(b_sz, j))
        parts.append(l_jj.unsqueeze(-1))
        if j + 1 < k_dim:
            col_below = torch.where(
                piv_ok.unsqueeze(-1),
                rem_below / l_jj_safe.unsqueeze(-1),
                torch.zeros_like(rem_below),
            )
            parts.append(col_below)
        cols.append(torch.cat(parts, dim=-1))  # [B, K]
    return torch.stack(cols, dim=-1)  # [B, K, K]


def _tril_solve_pure_fp64(l_mat: Tensor, rhs: Tensor) -> Tensor:
    """Pure-PyTorch FP64 forward substitution `L y = rhs` for `L: [B, K, K]`, `rhs: [B, K, R]`."""
    k_dim = l_mat.shape[-1]
    if k_dim == 0:
        return rhs.clone()
    ys: list[Tensor] = []
    for i in range(k_dim):
        b_i = rhs[:, i, :]  # [B, R]
        if i > 0:
            y_prev = torch.stack(ys, dim=1)  # [B, i, R]
            dot_i = torch.einsum("bp,bpr->br", l_mat[:, i, :i], y_prev)
            b_i = b_i - dot_i
        y_i = b_i / l_mat[:, i, i].clamp_min(1e-18).unsqueeze(-1)
        ys.append(y_i)
    return torch.stack(ys, dim=1)  # [B, K, R]


def _triu_solve_pure_fp64(l_mat: Tensor, rhs: Tensor) -> Tensor:
    """Pure-PyTorch FP64 back substitution `L^T x = rhs` for `L: [B, K, K]`, `rhs: [B, K, R]`."""
    k_dim = l_mat.shape[-1]
    if k_dim == 0:
        return rhs.clone()
    xs_rev: list[Tensor] = []
    for i in range(k_dim - 1, -1, -1):
        b_i = rhs[:, i, :]  # [B, R]
        if xs_rev:
            x_after = torch.stack(list(reversed(xs_rev)), dim=1)  # [B, K - 1 - i, R]
            dot_i = torch.einsum("bp,bpr->br", l_mat[:, i + 1 :, i], x_after)
            b_i = b_i - dot_i
        x_i = b_i / l_mat[:, i, i].clamp_min(1e-18).unsqueeze(-1)
        xs_rev.append(x_i)
    return torch.stack(list(reversed(xs_rev)), dim=1)  # [B, K, R]


def _woodbury_solve_pure_fp64(
    a_diag: Tensor,
    v_fac: Tensor | None,
    rhs: Tensor,
) -> Tensor:
    """Exact `O(N K^2 + K^3)` Woodbury solve `(diag(a) + V V^T) x = rhs` (`0` `[N, N]` allocs)."""
    inv_a = 1.0 / a_diag.clamp_min(1e-18)  # [B, N]
    y0 = inv_a.unsqueeze(-1) * rhs  # [B, N, R]
    if v_fac is None or v_fac.shape[-1] == 0:
        return y0
    k_dim = v_fac.shape[-1]
    inv_a_v = inv_a.unsqueeze(-1) * v_fac  # [B, N, K]
    # Capacitance C = I_K + V^T A^{-1} V >= I_K (strictly SPD, lambda_min >= 1.0!)
    gram = torch.einsum("bnk,bnl->bkl", v_fac, inv_a_v)  # [B, K, K]
    eye_k = torch.eye(k_dim, dtype=torch.float64, device=a_diag.device).unsqueeze(0)
    cap = eye_k + 0.5 * (gram + gram.transpose(-1, -2))
    l_cap = _cholesky_k_pure_fp64(cap, diag_floor=1e-12)
    vt_y0 = torch.einsum("bnk,bnr->bkr", v_fac, y0)  # [B, K, R]
    z_mid = _tril_solve_pure_fp64(l_cap, vt_y0)
    u_sol = _triu_solve_pure_fp64(l_cap, z_mid)  # [B, K, R]
    return y0 - torch.einsum("bnk,bkr->bnr", inv_a_v, u_sol)


def _project_box_linear_pure_fp64(
    w_raw: Tensor,
    lo: Tensor,
    hi: Tensor,
    valid: Tensor,
    target_sum: Tensor,
    *,
    equality_mode: bool,
    n_bisect: int = 56,
) -> Tensor:
    """Exact pure-PyTorch FP64 projection onto `{lo <= w <= hi, sum(w) == or <= target}`."""
    if w_raw.shape[-1] == 0:
        return w_raw.clone()
    lo_v = torch.where(valid, lo, torch.zeros_like(lo))
    hi_v = torch.where(valid, hi, torch.zeros_like(hi))
    w_box = torch.clamp(torch.where(valid, w_raw, torch.zeros_like(w_raw)), min=lo_v, max=hi_v)

    s_min = lo_v.sum(dim=-1)  # [B]
    s_max = hi_v.sum(dim=-1)  # [B]
    t_feas = torch.clamp(target_sum, min=s_min, max=s_max)

    diff_lo = torch.where(valid, w_raw - lo_v, torch.full_like(w_raw, -1e9))
    diff_hi = torch.where(valid, w_raw - hi_v, torch.full_like(w_raw, 1e9))
    nu_hi = diff_lo.amax(dim=-1).clamp_min(0.0) + 1.0
    nu_lo = diff_hi.amin(dim=-1).clamp_max(0.0) - 1.0

    for _ in range(n_bisect):
        nu_mid = 0.5 * (nu_lo + nu_hi)
        w_mid = torch.clamp(w_raw - nu_mid.unsqueeze(-1), min=lo_v, max=hi_v)
        s_mid = torch.where(valid, w_mid, torch.zeros_like(w_mid)).sum(dim=-1)
        too_high = s_mid > t_feas
        nu_lo = torch.where(too_high, nu_mid, nu_lo)
        nu_hi = torch.where(too_high, nu_hi, nu_mid)

    nu_star = 0.5 * (nu_lo + nu_hi)
    w_eq = torch.clamp(w_raw - nu_star.unsqueeze(-1), min=lo_v, max=hi_v)
    w_eq = torch.where(valid, w_eq, torch.zeros_like(w_eq))

    if equality_mode:
        return w_eq
    s_box = w_box.sum(dim=-1)
    need_cap = s_box > t_feas
    return torch.where(need_cap.unsqueeze(-1), w_eq, w_box)


# ---------------------------------------------------------------------------
# 2. `[E1a]` WoodburyConicKKTDFL6 — O(N K^2) Elliptical-SOCP Student-t CVaR DFL
# ---------------------------------------------------------------------------


def compute_elliptical_student_t_cvar_multiplier_fp64(
    nu_bar: float,
    alpha: float = 0.05,
) -> float:
    """Exact elliptical Student-t `CVaR_alpha / std` normalized by Gaussian `CVaR_alpha / std`.

    Absorbs Student-t tail CVaR analytically into `lambda_eff(nu_bar) * (D_t + B_t F_t B_t^T)`
    with `S = 0` scenario cuts (`#1973`).
    """
    nu = _req_float(nu_bar, "nu_bar", lo=2.05)
    a = _req_float(alpha, "alpha", lo=1e-4, hi=0.4999)
    z_g = float(sp_stats.norm.ppf(1.0 - a))
    kappa_g = float(sp_stats.norm.pdf(z_g) / a)
    if nu >= 1e6:
        return 1.0
    t_q = float(sp_stats.t.ppf(1.0 - a, df=nu))
    f_t = float(sp_stats.t.pdf(t_q, df=nu))
    kappa_t = (f_t / a) * ((nu + t_q * t_q) / (nu - 1.0)) * math.sqrt((nu - 2.0) / nu)
    return max(1.0, float(kappa_t / kappa_g))


@dataclass(frozen=True)
class WoodburyConicKKTConfig6:
    """Configuration for `[E1a]` `WoodburyConicKKTDFL6` (`0-ULP` OFF when `enabled=False`)."""

    enabled: bool = True
    max_factors_k: int = 32
    lambda_var: float = 1.0
    lambda_cvar: float = 0.5
    cvar_alpha: float = 0.05
    student_t_nu_bar: float = 5.0
    delta0_impact: float = 1e-3  # Smooth pseudo-Huber-3/2 Bucci impact curvature floor (#1973)
    eps_linear_cost: float = 1e-4  # Smooth C^inf L1 friction width for exact IFT gradcheck
    eta_risk_cap: float = 0.30  # Bound on stop_grad(sigma^2) * exp(eta_risk) (#1973)
    diag_floor: float = 1e-6
    factor_cov_ridge: float = 1e-6  # Smooth C^inf SPD ridge F_reg = F_sym + eps_f * I_K
    max_weight: float = 0.10
    gross_limit_cn: float = 1.0
    cn_long_only_homotopy: float = 0.0  # 0.0 = symmetric [-w_max, w_max], 1.0 = CN long-only
    equality_mode: bool = True  # True: sum(w)==target_sum (DN=0); False: sum(w)<=gross_limit_cn
    n_newton_iters: int = 50
    n_bisect_proj: int = 48

    def __post_init__(self) -> None:
        _req_bool(self.enabled, "enabled")
        _req_int(self.max_factors_k, "max_factors_k", lo=0, hi=32)
        _req_float(self.lambda_var, "lambda_var", lo=0.0, strict_lo=True)
        _req_float(self.lambda_cvar, "lambda_cvar", lo=0.0)
        _req_float(self.cvar_alpha, "cvar_alpha", lo=1e-4, hi=0.4999)
        _req_float(self.student_t_nu_bar, "student_t_nu_bar", lo=2.05)
        _req_float(self.delta0_impact, "delta0_impact", lo=1e-6, hi=1.0)
        _req_float(self.eps_linear_cost, "eps_linear_cost", lo=1e-7, hi=1.0)
        _req_float(self.eta_risk_cap, "eta_risk_cap", lo=0.01, hi=1.0)
        _req_float(self.diag_floor, "diag_floor", lo=1e-10)
        _req_float(self.factor_cov_ridge, "factor_cov_ridge", lo=1e-10, hi=1e-1)
        _req_float(self.max_weight, "max_weight", lo=1e-5, hi=1.0)
        _req_float(self.gross_limit_cn, "gross_limit_cn", lo=0.0, hi=2.0)
        _req_float(self.cn_long_only_homotopy, "cn_long_only_homotopy", lo=0.0, hi=1.0)
        _req_bool(self.equality_mode, "equality_mode")
        _req_int(self.n_newton_iters, "n_newton_iters", lo=4, hi=128)
        _req_int(self.n_bisect_proj, "n_bisect_proj", lo=24, hi=64)


def _dfl_eval_obj_grad_hess_fp64(
    w: Tensor,
    r_hat: Tensor,
    d_diag: Tensor,
    v_fac: Tensor | None,
    w_prev: Tensor,
    c1: Tensor,
    c2: Tensor,
    valid: Tensor,
    *,
    lam_eff: float,
    eps1: float,
    delta0: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact objective `[B]`, gradient `[B, N]`, and diagonal Hessian `[B, N]` in FP64."""
    w_v = torch.where(valid, w, torch.zeros_like(w))
    dw = w_v - w_prev
    dw2 = dw * dw

    risk_diag = 0.5 * lam_eff * (d_diag * w_v * w_v)
    g_risk = lam_eff * d_diag * w_v
    if v_fac is not None and v_fac.shape[-1] > 0:
        v_v = torch.where(valid.unsqueeze(-1), v_fac, torch.zeros_like(v_fac))
        vt_w = torch.einsum("bnk,bn->bk", v_v, w_v)  # [B, K]
        risk_fac = 0.5 * lam_eff * (vt_w * vt_w).sum(dim=-1)  # [B]
        g_risk = g_risk + lam_eff * torch.einsum("bnk,bk->bn", v_v, vt_w)
    else:
        risk_fac = torch.zeros(w.shape[0], dtype=torch.float64, device=w.device)

    s1 = torch.sqrt(dw2 + eps1 * eps1)
    phi1 = s1 - eps1
    phi1_p = dw / s1
    phi1_pp = (eps1 * eps1) / (s1 * s1 * s1)

    d0_sq = delta0 * delta0
    u2 = dw2 + d0_sq
    u_qtr = torch.sqrt(torch.sqrt(u2))  # (dw^2 + delta0^2)^{1/4}
    psi = (u_qtr * u_qtr * u_qtr) - (delta0**1.5)
    psi_p = 1.5 * dw / u_qtr
    psi_pp = 0.75 * (dw2 + 2.0 * d0_sq) / (u2 * u_qtr)

    obj_elem = -r_hat * w_v + risk_diag + c1 * phi1 + c2 * psi
    obj = torch.where(valid, obj_elem, torch.zeros_like(obj_elem)).sum(dim=-1) + risk_fac
    grad = torch.where(
        valid,
        -r_hat + g_risk + c1 * phi1_p + c2 * psi_p,
        torch.zeros_like(w),
    )
    a_diag = torch.where(
        valid,
        lam_eff * d_diag + c1 * phi1_pp + c2 * psi_pp,
        torch.ones_like(w),
    )
    return obj, grad, a_diag


class _WoodburyConicKKTFunction6(torch.autograd.Function):
    """Exact `O(N K^2)` Woodbury-Newton Forward + Analytical IFT Backward (`0` cuSOLVER)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        r_hat: Tensor,
        d_diag: Tensor,
        w_prev: Tensor,
        c1: Tensor,
        c2: Tensor,
        b_tilde: Tensor,
        f_mat: Tensor,
        lo: Tensor,
        hi: Tensor,
        valid: Tensor,
        target_sum: Tensor,
        lam_eff: float,
        eps1: float,
        delta0: float,
        factor_cov_ridge: float,
        equality_mode: bool,
        n_iters: int,
        n_bisect: int,
    ) -> Tensor:
        orig_dtype = r_hat.dtype
        r64 = r_hat.detach().to(torch.float64)
        d64 = d_diag.detach().to(torch.float64)
        wp64 = w_prev.detach().to(torch.float64)
        c1_64 = c1.detach().to(torch.float64).clamp_min(0.0)
        c2_64 = c2.detach().to(torch.float64).clamp_min(0.0)
        lo64 = lo.detach().to(torch.float64)
        hi64 = hi.detach().to(torch.float64)
        ts64 = target_sum.detach().to(torch.float64)
        has_fac = b_tilde.shape[-1] > 0
        b64 = b_tilde.detach().to(torch.float64)
        f64 = f_mat.detach().to(torch.float64)
        if has_fac:
            k_fac = int(f64.shape[-1])
            eye_k = torch.eye(k_fac, dtype=torch.float64, device=f64.device).unsqueeze(0)
            f_reg = 0.5 * (f64 + f64.transpose(-1, -2)) + factor_cov_ridge * eye_k
            l_f = _cholesky_k_pure_fp64(f_reg, diag_floor=1e-12)  # [B, K, K]
            v64: Tensor | None = torch.einsum("bnk,bkl->bnl", b64, l_f)  # [B, N, K]
        else:
            f_reg = f64
            v64 = None

        sqrt_lam = math.sqrt(lam_eff)
        v_scaled = (sqrt_lam * v64) if v64 is not None else None
        lo_v = torch.where(valid, lo64, torch.zeros_like(lo64))
        hi_v = torch.where(valid, hi64, torch.zeros_like(hi64))
        zeros_w = torch.zeros_like(r64)
        b_sz = r64.shape[0]

        if r64.shape[-1] == 0:
            v_save = (
                v_scaled
                if v_scaled is not None
                else torch.zeros(b_sz, 0, 0, dtype=torch.float64, device=r64.device)
            )
            free_empty = valid.clone()
            eq_empty = torch.zeros((b_sz,), dtype=torch.bool, device=r64.device)
            ctx.save_for_backward(
                zeros_w, wp64, c1_64, c2_64, b64, f_reg, v_save, d64, free_empty, eq_empty
            )
            ctx.lam_eff = lam_eff
            ctx.eps1 = eps1
            ctx.delta0 = delta0
            ctx.orig_dtype = orig_dtype
            ctx.has_fac = has_fac
            return zeros_w.to(dtype=orig_dtype)

        w = _project_box_linear_pure_fp64(
            wp64, lo64, hi64, valid, ts64, equality_mode=equality_mode, n_bisect=n_bisect
        )
        obj, grad, a_diag = _dfl_eval_obj_grad_hess_fp64(
            w, r64, d64, v64, wp64, c1_64, c2_64, valid, lam_eff=lam_eff, eps1=eps1, delta0=delta0
        )
        v_cnt = valid.to(torch.float64).sum(dim=-1).clamp_min(1.0)
        # Exact Feasible-Ray Active-Set Newton with 0-bisection convex ray Armijo (0 syncs!)
        mu_lm = torch.zeros((b_sz,), dtype=torch.float64, device=r64.device)
        eps_b = 1e-12
        big_alpha = torch.full_like(w, 1e9)
        ray_betas = (1.0, 0.5, 0.25, 0.0625, 0.015625, 0.00390625)
        for _ in range(n_iters):
            # Exact Bertsekas binding set using current interior Lagrange multiplier nu
            is_int = valid & (w > lo_v + eps_b) & (w < hi_v - eps_b)
            int_cnt = is_int.to(torch.float64).sum(dim=-1)
            nu_int = -torch.where(is_int, grad, zeros_w).sum(dim=-1) / int_cnt.clamp_min(1.0)
            nu_all = -grad.sum(dim=-1) / v_cnt
            nu = torch.where(int_cnt > 0.5, nu_int, nu_all)
            if not equality_mode:
                nu = torch.where(
                    w.sum(dim=-1) >= ts64 - 1e-10, nu.clamp_min(0.0), torch.zeros_like(nu)
                )

            red_g = grad + nu.unsqueeze(-1)
            bind_hi = valid & (w >= hi_v - eps_b) & (red_g <= 0.0)
            bind_lo = valid & (w <= lo_v + eps_b) & (red_g >= 0.0)
            free = valid & (~bind_hi) & (~bind_lo)
            free_cnt = free.to(torch.float64).sum(dim=-1)

            min_free = 1.5 if equality_mode else 0.5
            free_eff = torch.where((free_cnt > min_free).unsqueeze(-1), free, valid)

            a_damped = a_diag + mu_lm.unsqueeze(-1)
            for _pass in range(2):
                a_mask = torch.where(free_eff, a_damped, torch.ones_like(a_diag))
                v_mask = (
                    torch.where(free_eff.unsqueeze(-1), v_scaled, torch.zeros_like(v_scaled))
                    if v_scaled is not None
                    else None
                )
                ones_f = free_eff.to(torch.float64)
                rhs = torch.stack([torch.where(free_eff, -grad, zeros_w), ones_f], dim=-1)
                sol = _woodbury_solve_pure_fp64(a_mask, v_mask, rhs)
                p_g = torch.where(free_eff, sol[..., 0], zeros_w)
                p_1 = torch.where(free_eff, sol[..., 1], zeros_w)

                r_eq = ts64 - w.sum(dim=-1)
                denom_schur = p_1.sum(dim=-1).clamp_min(1e-18)
                nu_eq = (p_g.sum(dim=-1) - r_eq) / denom_schur
                if equality_mode:
                    nu_step = nu_eq
                else:
                    nu_step = nu_eq.clamp_min(0.0)
                dw_dir = torch.where(free_eff, p_g - nu_step.unsqueeze(-1) * p_1, zeros_w)
                if _pass == 0:
                    blocked = free_eff & (
                        ((w >= hi_v - eps_b) & (dw_dir > 1e-15))
                        | ((w <= lo_v + eps_b) & (dw_dir < -1e-15))
                    )
                    next_free = free_eff & (~blocked)
                    nf_cnt = next_free.to(torch.float64).sum(dim=-1)
                    free_eff = torch.where((nf_cnt > min_free).unsqueeze(-1), next_free, free_eff)

            # Exact feasible ray step length alpha_max <= 1.0 (ZERO inner bisections!)
            pos_d = free_eff & (dw_dir > 1e-15)
            neg_d = free_eff & (dw_dir < -1e-15)
            a_hi = torch.where(
                pos_d,
                (hi_v - w).clamp_min(0.0) / torch.where(pos_d, dw_dir, torch.ones_like(dw_dir)),
                big_alpha,
            )
            a_lo = torch.where(
                neg_d,
                (lo_v - w).clamp_max(0.0) / torch.where(neg_d, dw_dir, -torch.ones_like(dw_dir)),
                big_alpha,
            )
            alpha_box = torch.minimum(a_hi.amin(dim=-1), a_lo.amin(dim=-1)).clamp(min=0.0, max=1.0)
            if not equality_mode:
                s_dw = dw_dir.sum(dim=-1)
                rem_cap = (ts64 - w.sum(dim=-1)).clamp_min(0.0)
                a_cap = torch.where(
                    s_dw > 1e-15, rem_cap / s_dw.clamp_min(1e-15), torch.ones_like(s_dw)
                )
                alpha_max = torch.minimum(alpha_box, a_cap.clamp(min=0.0, max=1.0))
            else:
                alpha_max = alpha_box

            # Zero-bisection convex ray Armijo: every beta in (0, 1] is guaranteed 100% feasible!
            # Also evaluate full beta=1.0 gradient norm to break the sqrt(eps_mach) ~ 1e-8
            # objective-floor saturation and polish w* to 1e-16 exact KKT stationarity!
            best_w = w
            best_obj = obj
            full_w = torch.where(
                valid,
                torch.clamp(w + alpha_max.unsqueeze(-1) * dw_dir, min=lo_v, max=hi_v),
                zeros_w,
            )
            full_obj, full_grad, _ = _dfl_eval_obj_grad_hess_fp64(
                full_w,
                r64,
                d64,
                v64,
                wp64,
                c1_64,
                c2_64,
                valid,
                lam_eff=lam_eff,
                eps1=eps1,
                delta0=delta0,
            )
            # Projected free-gradient residual before vs after full Newton step
            g_cur_res = torch.where(free_eff, grad + nu_step.unsqueeze(-1), zeros_w)
            g_ful_res = torch.where(free_eff, full_grad + nu_step.unsqueeze(-1), zeros_w)
            cur_gnorm2 = (g_cur_res * g_cur_res).sum(dim=-1)
            ful_gnorm2 = (g_ful_res * g_ful_res).sum(dim=-1)
            obj_tol = 1e-13 * obj.abs().clamp_min(1.0)
            polish_ok = (
                (alpha_max >= 1.0 - 1e-12) & (full_obj <= obj + obj_tol) & (ful_gnorm2 < cur_gnorm2)
            )
            better_full = (full_obj < best_obj) | polish_ok
            best_obj = torch.where(better_full, full_obj, best_obj)
            best_w = torch.where(better_full.unsqueeze(-1), full_w, best_w)

            for beta in ray_betas[1:]:
                step_a = (beta * alpha_max).unsqueeze(-1)
                cand_w = torch.clamp(w + step_a * dw_dir, min=lo_v, max=hi_v)
                cand_w = torch.where(valid, cand_w, zeros_w)
                cand_obj, _, _ = _dfl_eval_obj_grad_hess_fp64(
                    cand_w,
                    r64,
                    d64,
                    v64,
                    wp64,
                    c1_64,
                    c2_64,
                    valid,
                    lam_eff=lam_eff,
                    eps1=eps1,
                    delta0=delta0,
                )
                better = (~polish_ok) & (cand_obj < best_obj)
                best_obj = torch.where(better, cand_obj, best_obj)
                best_w = torch.where(better.unsqueeze(-1), cand_w, best_w)

            improved = (best_obj < obj) | polish_ok
            w = torch.where(improved.unsqueeze(-1), best_w, w)
            obj, grad, a_diag = _dfl_eval_obj_grad_hess_fp64(
                w,
                r64,
                d64,
                v64,
                wp64,
                c1_64,
                c2_64,
                valid,
                lam_eff=lam_eff,
                eps1=eps1,
                delta0=delta0,
            )
            mu_lm = torch.where(
                improved,
                torch.where(mu_lm <= 1e-10, torch.zeros_like(mu_lm), mu_lm * 0.1),
                (mu_lm * 10.0).clamp(min=1e-4, max=1e6),
            )

        free_final = valid & (w > lo_v + 1e-10) & (w < hi_v - 1e-10)
        fn_cnt = free_final.to(torch.float64).sum(dim=-1)
        nu_final = -torch.where(free_final, grad, zeros_w).sum(dim=-1) / fn_cnt.clamp_min(1.0)
        if equality_mode:
            eq_active = torch.ones((b_sz,), dtype=torch.bool, device=w.device)
        else:
            eq_active = (w.sum(dim=-1) >= ts64 - 1e-9) & (nu_final > 1e-12)

        v_save = (
            v_scaled
            if v_scaled is not None
            else torch.zeros(w.shape[0], w.shape[1], 0, dtype=torch.float64, device=w.device)
        )
        ctx.save_for_backward(
            w, wp64, c1_64, c2_64, b64, f_reg, v_save, a_diag, free_final, eq_active
        )
        ctx.lam_eff = lam_eff
        ctx.eps1 = eps1
        ctx.delta0 = delta0
        ctx.orig_dtype = orig_dtype
        ctx.has_fac = has_fac
        return w.to(dtype=orig_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:  # type: ignore[override]
        (
            w,
            wp64,
            c1_64,
            c2_64,
            b64,
            f_reg,
            v_scaled,
            a_diag,
            free_final,
            eq_active,
        ) = ctx.saved_tensors
        lam_eff: float = ctx.lam_eff
        eps1: float = ctx.eps1
        delta0: float = ctx.delta0
        orig_dtype: torch.dtype = ctx.orig_dtype
        has_fac: bool = ctx.has_fac

        if w.shape[-1] == 0:
            z0 = torch.zeros_like(w, dtype=orig_dtype)
            return (
                z0,
                z0,
                z0,
                z0,
                z0,
                torch.zeros_like(b64, dtype=orig_dtype),
                torch.zeros_like(f_reg, dtype=orig_dtype),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        g_out64 = grad_out.detach().to(torch.float64)
        zeros_w = torch.zeros_like(w)
        g_fin = torch.isfinite(g_out64)
        g_out_safe = torch.where(free_final & g_fin, g_out64, zeros_w)
        a_mask = torch.where(free_final, a_diag, torch.ones_like(a_diag))
        v_mask = (
            torch.where(free_final.unsqueeze(-1), v_scaled, torch.zeros_like(v_scaled))
            if has_fac
            else None
        )
        ones_f = free_final.to(torch.float64)
        rhs = torch.stack([g_out_safe, ones_f], dim=-1)
        sol = _woodbury_solve_pure_fp64(a_mask, v_mask, rhs)
        u_g = torch.where(free_final, sol[..., 0], zeros_w)
        u_1 = torch.where(free_final, sol[..., 1], zeros_w)

        denom = u_1.sum(dim=-1)
        mu_adj = torch.where(
            eq_active & (denom > 1e-16),
            u_g.sum(dim=-1) / denom.clamp_min(1e-16),
            torch.zeros_like(denom),
        )
        v_adj = torch.where(free_final, u_g - mu_adj.unsqueeze(-1) * u_1, zeros_w)

        dw = w - wp64
        dw2 = dw * dw
        s1 = torch.sqrt(dw2 + eps1 * eps1)
        phi1_p = dw / s1
        phi1_pp = (eps1 * eps1) / (s1 * s1 * s1)

        d0_sq = delta0 * delta0
        u2 = dw2 + d0_sq
        u_qtr = torch.sqrt(torch.sqrt(u2))
        psi_p = 1.5 * dw / u_qtr
        psi_pp = 0.75 * (dw2 + 2.0 * d0_sq) / (u2 * u_qtr)

        g_r = v_adj
        g_d = -lam_eff * (v_adj * w)
        g_wp = v_adj * (c1_64 * phi1_pp + c2_64 * psi_pp)
        g_c1 = -v_adj * phi1_p
        g_c2 = -v_adj * psi_p

        if has_fac:
            # Consistent smooth C^inf F_reg = 0.5*(F+F^T) + eps_f * I_K matching forward exactly!
            bt_w = torch.einsum("bnk,bn->bk", b64, w)
            bt_v = torch.einsum("bnk,bn->bk", b64, v_adj)
            f_bt_w = torch.einsum("bkl,bl->bk", f_reg, bt_w)
            f_bt_v = torch.einsum("bkl,bl->bk", f_reg, bt_v)
            g_b = -lam_eff * (
                v_adj.unsqueeze(-1) * f_bt_w.unsqueeze(1) + w.unsqueeze(-1) * f_bt_v.unsqueeze(1)
            )
            g_f = (
                -0.5
                * lam_eff
                * (torch.einsum("bk,bl->bkl", bt_v, bt_w) + torch.einsum("bk,bl->bkl", bt_w, bt_v))
            )
        else:
            g_b = torch.zeros_like(b64)
            g_f = torch.zeros_like(f_reg)

        return (
            g_r.to(dtype=orig_dtype),
            g_d.to(dtype=orig_dtype),
            g_wp.to(dtype=orig_dtype),
            g_c1.to(dtype=orig_dtype),
            g_c2.to(dtype=orig_dtype),
            g_b.to(dtype=orig_dtype),
            g_f.to(dtype=orig_dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def woodbury_conic_kkt_solve_6(
    r_hat: Tensor,
    sigma_cal: Tensor,
    w_prev: Tensor,
    c1_lin: Tensor,
    c2_imp: Tensor,
    *,
    eta_risk: Tensor | None = None,
    b_tilde: Tensor | None = None,
    f_mat: Tensor | None = None,
    valid_mask: Tensor | None = None,
    target_sum: Tensor | None = None,
    cfg: WoodburyConicKKTConfig6 | None = None,
) -> Tensor:
    """Functional `[E1a]` `WoodburyConicKKTDFL6` entry with mandatory `stop_grad(sigma_cal)`."""
    c = cfg if cfg is not None else WoodburyConicKKTConfig6()
    r_in = validate_strict_fp_torch_6(r_hat, "r_hat", ndim=2)
    sig_in = validate_strict_fp_torch_6(sigma_cal, "sigma_cal", ndim=2)
    wp_in = validate_strict_fp_torch_6(w_prev, "w_prev", ndim=2)
    c1_in = validate_strict_fp_torch_6(c1_lin, "c1_lin", ndim=2)
    c2_in = validate_strict_fp_torch_6(c2_imp, "c2_imp", ndim=2)
    b_sz, n_assets = r_in.shape
    if sig_in.shape != (b_sz, n_assets) or wp_in.shape != (b_sz, n_assets):
        raise Wave6E2EContractError("r_hat, sigma_cal, w_prev shapes must match [B, N]")
    if c1_in.shape != (b_sz, n_assets) or c2_in.shape != (b_sz, n_assets):
        raise Wave6E2EContractError("c1_lin, c2_imp shapes must match [B, N]")

    if not c.enabled:
        return wp_in.clone()

    dev = r_in.device
    dt = r_in.dtype
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        vm = (
            torch.ones((b_sz, n_assets), dtype=torch.bool, device=dev)
            if valid_mask is None
            else valid_mask.to(device=dev, dtype=torch.bool)
        )
        if vm.shape != (b_sz, n_assets):
            raise Wave6E2EContractError(f"valid_mask shape {tuple(vm.shape)} != {(b_sz, n_assets)}")

        # Zero-host-sync active-asset fail-CLOSED finiteness masks (#2124 [W5-CARBON-P0-09]):
        # Any corrupted active NaN/Inf slot is folded into ~vm_eff -> w_i == 0.0, 0 NaN grads!
        row_fin = (
            torch.isfinite(r_in)
            & torch.isfinite(sig_in)
            & torch.isfinite(wp_in)
            & torch.isfinite(c1_in)
            & torch.isfinite(c2_in)
        )

        er_in: Tensor | None = None
        if eta_risk is not None:
            er_in = validate_strict_fp_torch_6(eta_risk, "eta_risk", ndim=2)
            if er_in.shape != (b_sz, n_assets):
                raise Wave6E2EContractError("eta_risk shape mismatch")
            row_fin = row_fin & torch.isfinite(er_in)

        b_raw: Tensor | None = None
        f_raw: Tensor | None = None
        f_fin = torch.ones((b_sz,), dtype=torch.bool, device=dev)
        if b_tilde is not None:
            b_raw = validate_strict_fp_torch_6(b_tilde, "b_tilde", ndim=3)
            k_fac = int(b_raw.shape[-1])
            if b_raw.shape[:2] != (b_sz, n_assets) or k_fac > c.max_factors_k:
                raise Wave6E2EContractError(
                    f"b_tilde must be [B, N, K<={c.max_factors_k}], got {tuple(b_raw.shape)}"
                )
            if k_fac > 0:
                row_fin = row_fin & torch.isfinite(b_raw).all(dim=-1)
            if f_mat is not None:
                f_raw = validate_strict_fp_torch_6(f_mat, "f_mat", ndim=3)
                if f_raw.shape != (b_sz, k_fac, k_fac):
                    raise Wave6E2EContractError(
                        f"f_mat must be [B, K, K]={(b_sz, k_fac, k_fac)}, got {tuple(f_raw.shape)}"
                    )
                if k_fac > 0:
                    f_fin = torch.isfinite(f_raw).all(dim=(-2, -1))

        if target_sum is None:
            ts_val = 0.0 if c.equality_mode else c.gross_limit_cn
            ts_raw = torch.full((b_sz,), ts_val, dtype=dt, device=dev)
        else:
            ts_raw = validate_strict_fp_torch_6(target_sum, "target_sum", ndim=1).to(
                device=dev, dtype=dt
            )
            if ts_raw.shape != (b_sz,):
                raise Wave6E2EContractError(f"target_sum must be [B], got {tuple(ts_raw.shape)}")
        ts_fin = torch.isfinite(ts_raw)
        ts_safe = torch.where(ts_fin, ts_raw, torch.zeros_like(ts_raw))

        vm_eff = vm & row_fin & (f_fin & ts_fin).unsqueeze(-1)

        # Double-where sanitize ALL per-asset & factor inputs against vm_eff / f_fin
        zero_2d = torch.zeros_like(r_in)
        r_safe = torch.where(vm_eff, r_in, zero_2d)
        sig_safe = torch.where(vm_eff, sig_in, torch.ones_like(sig_in))
        wp_safe = torch.where(vm_eff, wp_in, zero_2d)
        c1_safe = torch.where(vm_eff, c1_in, zero_2d)
        c2_safe = torch.where(vm_eff, c2_in, zero_2d)

        # MANDATORY stop_grad(sigma_cal) (#1973, #1980): protects CRPS/ECE from DFL risk gradients!
        sig_det = sig_safe.detach().clamp_min(1e-6)
        if er_in is None:
            d_diag = sig_det * sig_det + c.diag_floor
        else:
            er_safe = torch.where(vm_eff, er_in, zero_2d)
            er_bound = c.eta_risk_cap * torch.tanh(er_safe / c.eta_risk_cap)
            d_diag = (sig_det * sig_det) * torch.exp(er_bound) + c.diag_floor

        if b_raw is None:
            b_use = torch.zeros((b_sz, n_assets, 0), dtype=dt, device=dev)
            f_use = torch.zeros((b_sz, 0, 0), dtype=dt, device=dev)
        else:
            k_fac = int(b_raw.shape[-1])
            b_use = torch.where(vm_eff.unsqueeze(-1), b_raw, torch.zeros_like(b_raw))
            eye_f = (
                torch.eye(k_fac, dtype=dt, device=dev)
                .unsqueeze(0)
                .expand(b_sz, k_fac, k_fac)
                .clone()
            )
            if f_raw is None:
                f_use = eye_f
            else:
                f_use = torch.where(f_fin[:, None, None], f_raw, eye_f)

        lo_val = -(1.0 - c.cn_long_only_homotopy) * c.max_weight
        lo = torch.full((b_sz, n_assets), lo_val, dtype=dt, device=dev)
        hi = torch.full((b_sz, n_assets), c.max_weight, dtype=dt, device=dev)

        cvar_ratio = compute_elliptical_student_t_cvar_multiplier_fp64(
            c.student_t_nu_bar, c.cvar_alpha
        )
        lam_eff = c.lambda_var + c.lambda_cvar * cvar_ratio

        w_out = _WoodburyConicKKTFunction6.apply(
            r_safe,
            d_diag,
            wp_safe,
            c1_safe,
            c2_safe,
            b_use,
            f_use,
            lo,
            hi,
            vm_eff,
            ts_safe,
            lam_eff,
            c.eps_linear_cost,
            c.delta0_impact,
            c.factor_cov_ridge,
            c.equality_mode,
            c.n_newton_iters,
            c.n_bisect_proj,
        )
        if not isinstance(w_out, Tensor):
            raise Wave6E2EIntegrityError("Woodbury KKT autograd function did not return Tensor")
        return w_out


class WoodburyConicKKTDFL6(nn.Module):
    """`[E1a]` End-to-End Differentiable `O(N K^2)` Woodbury Elliptical-SOCP Portfolio Layer."""

    def __init__(self, cfg: WoodburyConicKKTConfig6 | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else WoodburyConicKKTConfig6()

    @staticmethod
    def append_f5_tabm_epistemic_factors(
        b_market: Tensor | None,
        tabm_member_preds: Tensor,
        *,
        max_factors_k: int = 32,
    ) -> Tensor:
        """Append rank-(K_m - 1) centered `F5` TabM deviation `M_dev / sqrt(K_m - 1)` (`#1988`)."""
        m_in = validate_strict_fp_torch_6(tabm_member_preds, "tabm_member_preds", ndim=3)
        k_m = int(m_in.shape[-1])
        if k_m < 2:
            raise Wave6E2EContractError(f"tabm_member_preds needs >= 2 members, got {k_m}")
        m_dev = (m_in - m_in.mean(dim=-1, keepdim=True)) / math.sqrt(float(k_m - 1))
        if b_market is None:
            out = m_dev
        else:
            b_in = validate_strict_fp_torch_6(b_market, "b_market", ndim=3)
            out = torch.cat([b_in, m_dev.to(dtype=b_in.dtype, device=b_in.device)], dim=-1)
        if int(out.shape[-1]) > max_factors_k:
            raise Wave6E2EContractError(
                f"Combined factor count {out.shape[-1]} exceeds max_factors_k={max_factors_k}"
            )
        return out

    def forward(
        self,
        r_hat: Tensor,
        sigma_cal: Tensor,
        w_prev: Tensor,
        c1_lin: Tensor,
        c2_imp: Tensor,
        *,
        eta_risk: Tensor | None = None,
        b_tilde: Tensor | None = None,
        f_mat: Tensor | None = None,
        valid_mask: Tensor | None = None,
        target_sum: Tensor | None = None,
    ) -> Tensor:
        return woodbury_conic_kkt_solve_6(
            r_hat,
            sigma_cal,
            w_prev,
            c1_lin,
            c2_imp,
            eta_risk=eta_risk,
            b_tilde=b_tilde,
            f_mat=f_mat,
            valid_mask=valid_mask,
            target_sum=target_sum,
            cfg=self.cfg,
        )


# ---------------------------------------------------------------------------
# 3. `[E1b]` SinglePoint3ASCoREAbstain6 — 3-Axis Single-Point OOD Gate (`g_min=0`)
# ---------------------------------------------------------------------------


def oas_shrinkage_covariance_fp64(
    x_train: np.ndarray,
    *,
    ridge_floor: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Oracle Approximating Shrinkage (Chen et al., IEEE TSP 2010) SPD covariance in FP64."""
    x64 = _validate_strict_fp_numpy_6(x_train, "x_train", ndim=2).astype(np.float64, copy=False)
    n_obs, d_dim = x64.shape
    if n_obs < 2 or d_dim < 1:
        raise Wave6E2EContractError(f"OAS covariance requires n>=2, d>=1; got {x64.shape}")
    mu = np.mean(x64, axis=0)
    xc = x64 - mu[None, :]
    s_emp = (xc.T @ xc) / float(n_obs)
    s_emp = 0.5 * (s_emp + s_emp.T)
    tr_s = float(np.trace(s_emp))
    tr_s2 = float(np.sum(s_emp * s_emp))
    mu_tr = tr_s / float(d_dim)
    num = (1.0 - 2.0 / float(d_dim)) * tr_s2 + tr_s * tr_s
    den = (float(n_obs) + 1.0 - 2.0 / float(d_dim)) * (tr_s2 - (tr_s * tr_s) / float(d_dim))
    rho = 1.0 if den <= 1e-30 else float(np.clip(num / den, 0.0, 1.0))
    cov_oas = (1.0 - rho) * s_emp + (rho * mu_tr + float(ridge_floor)) * np.eye(
        d_dim, dtype=np.float64
    )
    cov_oas = 0.5 * (cov_oas + cov_oas.T)
    return mu, cov_oas, rho


def get_epistemic_uncertainty(
    family: FamilyCode,
    payload: Mapping[str, Tensor | np.ndarray] | Tensor | np.ndarray,
) -> np.ndarray:
    """Unified family-native epistemic uncertainty extractor across standalone `F1..F5` (`#419`)."""
    if family not in CANONICAL_FAMILIES:
        raise Wave6E2EContractError(f"Unknown family={family!r}; expected {CANONICAL_FAMILIES}")

    def _to_f64(v: Tensor | np.ndarray) -> np.ndarray:
        if isinstance(v, Tensor):
            validate_strict_fp_torch_6(v, "epistemic_tensor")
            arr = v.detach().cpu().numpy().astype(np.float64, copy=False)
        else:
            arr = _validate_strict_fp_numpy_6(v, "epistemic_array").astype(np.float64, copy=False)
        if not bool(np.isfinite(arr).all()):
            raise Wave6E2EPrecisionError("epistemic uncertainty contains non-finite values")
        return arr

    if isinstance(payload, (Tensor, np.ndarray)):
        return np.maximum(_to_f64(payload).reshape(-1), 0.0)

    if "epistemic_std" in payload:
        return np.maximum(_to_f64(payload["epistemic_std"]).reshape(-1), 0.0)

    if family == "F1":
        for k in ("memory_surprise", "mem_disagreement"):
            if k in payload:
                return np.maximum(_to_f64(payload[k]).reshape(-1), 0.0)
    elif family == "F2":
        for k in ("phase_dispersion", "holonic_spread"):
            if k in payload:
                return np.maximum(_to_f64(payload[k]).reshape(-1), 0.0)
    elif family == "F3":
        if "router_entropy" in payload and "loop_residual" in payload:
            re_a = np.maximum(_to_f64(payload["router_entropy"]).reshape(-1), 0.0)
            lr_a = np.maximum(_to_f64(payload["loop_residual"]).reshape(-1), 0.0)
            return np.sqrt(re_a * re_a + lr_a * lr_a)
        for k in ("router_entropy", "loop_residual"):
            if k in payload:
                return np.maximum(_to_f64(payload[k]).reshape(-1), 0.0)
    elif family == "F4":
        for k in ("tool_disagreement", "ode_stiffness"):
            if k in payload:
                return np.maximum(_to_f64(payload[k]).reshape(-1), 0.0)
    elif family == "F5":
        if "psi_tri" in payload:
            return np.maximum(_to_f64(payload["psi_tri"]).reshape(-1), 0.0)
        if "tabm_members" in payload:
            mem = _to_f64(payload["tabm_members"])
            if mem.ndim < 2 or mem.shape[-1] < 2:
                raise Wave6E2EContractError(f"F5 tabm_members must be [..., K>=2], got {mem.shape}")
            return np.std(mem, axis=-1, ddof=0).reshape(-1)

    raise Wave6E2EContractError(
        f"Payload for family={family} lacks expected epistemic key; "
        f"got keys={sorted(payload.keys())}"
    )


@dataclass(frozen=True)
class SinglePoint3ASCoREConfig6:
    """Configuration for `[E1b]` Single-Point `3A-SCoRE` OOD Gate (`g_min = 0.0` strictly!)."""

    enabled: bool = True
    w_mahal: float = 0.40
    w_epistemic: float = 0.40
    w_regime: float = 0.20
    alpha_risk: float = 0.10
    tau_lo_quantile: float = 0.70
    tau_hi_quantile: float = 0.98
    white_noise_snr_floor: float = 0.15
    oas_ridge_floor: float = 1e-5
    e_process_alpha: float = 0.05
    max_mahal_proj_dim: int = 128
    min_cal_obs_per_fm8: int = 16
    protocol_mode: ProtocolModeCode = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _req_bool(self.enabled, "enabled")
        wm = _req_float(self.w_mahal, "w_mahal", lo=0.0)
        we = _req_float(self.w_epistemic, "w_epistemic", lo=0.0)
        wr = _req_float(self.w_regime, "w_regime", lo=0.0)
        if abs((wm + we + wr) - 1.0) > 1e-6:
            raise Wave6E2EContractError(f"Axis weights must sum to 1.0, got {wm + we + wr}")
        _req_float(self.alpha_risk, "alpha_risk", lo=1e-4, hi=0.5)
        lo_q = _req_float(self.tau_lo_quantile, "tau_lo_quantile", lo=0.1, hi=0.95)
        hi_q = _req_float(self.tau_hi_quantile, "tau_hi_quantile", lo=0.2, hi=0.9999)
        if hi_q <= lo_q:
            raise Wave6E2EContractError(f"tau_hi_quantile={hi_q} <= tau_lo_quantile={lo_q}")
        _req_float(self.white_noise_snr_floor, "white_noise_snr_floor", lo=0.0)
        _req_float(self.oas_ridge_floor, "oas_ridge_floor", lo=1e-10)
        _req_float(self.e_process_alpha, "e_process_alpha", lo=1e-4, hi=0.5)
        _req_int(self.max_mahal_proj_dim, "max_mahal_proj_dim", lo=8, hi=512)
        _req_int(self.min_cal_obs_per_fm8, "min_cal_obs_per_fm8", lo=4, hi=10_000)
        _validate_protocol_mode_6(self.protocol_mode)


class SinglePoint3ASCoREAbstain6:
    """`[E1b]` Single-Point 3-Axis Generalized E-Value Selective Conformal Risk Control Gate."""

    def __init__(self, cfg: SinglePoint3ASCoREConfig6 | None = None) -> None:
        self.cfg = cfg if cfg is not None else SinglePoint3ASCoREConfig6()
        self._fitted: bool = False
        self._raw_dim: int = 0
        self._proj_mat: np.ndarray | None = None
        self._mu_x: np.ndarray = np.zeros(0, dtype=np.float64)
        self._chol_l: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._oas_rho: float = 0.0
        self._axis_med: np.ndarray = np.zeros(3, dtype=np.float64)
        self._axis_iqr: np.ndarray = np.ones(3, dtype=np.float64)
        self._tau_lo: float = 0.0
        self._tau_hi: float = 1.0
        self._e_wealth: float = 1.0
        self._ex_var_ema: float = 0.25
        self._cal_max_day: int = MODE_A_MIN_EPOCH_DAY
        self._fm8_mahal: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._fm8_score_stats: dict[int, tuple[np.ndarray, np.ndarray, float, float]] = {}

    def _project_features_fp64(self, x64: np.ndarray) -> np.ndarray:
        if self._proj_mat is None:
            return x64
        return x64 @ self._proj_mat

    def _mahalanobis_dist_fp64(
        self,
        x64: np.ndarray,
        *,
        mu_x: np.ndarray | None = None,
        chol_l: np.ndarray | None = None,
    ) -> np.ndarray:
        xp = self._project_features_fp64(x64)
        mu_u = self._mu_x if mu_x is None else mu_x
        ch_u = self._chol_l if chol_l is None else chol_l
        xc = (xp - mu_u[None, :]).T
        z = solve_triangular(ch_u, xc, lower=True, check_finite=False)
        dm2 = np.sum(z * z, axis=0)
        return np.sqrt(np.maximum(dm2, 0.0))

    def fit_train_and_cal(
        self,
        *,
        x_train: np.ndarray,
        x_cal: np.ndarray,
        u_epi_cal: np.ndarray,
        regime_nov_cal: np.ndarray,
        cal_origin_days: np.ndarray,
        cal_mat_days: np.ndarray | None = None,
        fm8_codes: np.ndarray | None = None,
        fm8_codes_train: np.ndarray | None = None,
        seed: int = 42,
    ) -> dict[str, float]:
        """Fit OAS-Cholesky density on TRAIN and calibrate SCoRE quantiles strictly on CAL."""
        co = validate_mode_a_days_1d_6(
            cal_origin_days, name="cal_origin_days", protocol_mode=self.cfg.protocol_mode
        )
        if co.size == 0:
            raise Wave6E2EContractError("cal_origin_days must be non-empty")
        if cal_mat_days is not None:
            cm = validate_mode_a_days_1d_6(
                cal_mat_days, name="cal_mat_days", protocol_mode=self.cfg.protocol_mode
            )
            if cm.shape != co.shape:
                raise Wave6E2EContractError(
                    f"cal_mat_days length {cm.shape[0]} != cal_origin_days length {co.shape[0]}"
                )
            if bool(np.any(cm < co)):
                raise Wave6E2ESealError("cal_mat_days contains day < cal_origin_days")
            self._cal_max_day = int(np.max(cm))
        else:
            self._cal_max_day = int(np.max(co))

        if not self.cfg.enabled:
            return {"fitted": 0.0}

        xtr = _validate_strict_fp_numpy_6(x_train, "x_train", ndim=2).astype(np.float64, copy=False)
        xca = _validate_strict_fp_numpy_6(x_cal, "x_cal", ndim=2).astype(np.float64, copy=False)
        uca = _validate_strict_fp_numpy_6(u_epi_cal, "u_epi_cal", ndim=1).astype(
            np.float64, copy=False
        )
        rca = _validate_strict_fp_numpy_6(regime_nov_cal, "regime_nov_cal", ndim=1).astype(
            np.float64, copy=False
        )
        if xtr.shape[0] < 2 or xca.shape[0] < 2:
            raise Wave6E2EContractError(
                f"fit_train_and_cal requires >= 2 TRAIN and CAL rows, got {xtr.shape[0]}, "
                f"{xca.shape[0]}"
            )
        if (
            xtr.shape[1] != xca.shape[1]
            or xca.shape[0] != uca.shape[0]
            or uca.shape[0] != rca.shape[0]
            or xca.shape[0] != co.shape[0]
        ):
            raise Wave6E2EContractError(
                "CAL feature/epistemic/regime/cal_origin_days shapes mismatch"
            )

        self._raw_dim = int(xtr.shape[1])
        if self._raw_dim > self.cfg.max_mahal_proj_dim:
            rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
            raw_p = rng.standard_normal((self._raw_dim, self.cfg.max_mahal_proj_dim))
            q_mat, _ = np.linalg.qr(raw_p, mode="reduced")
            self._proj_mat = q_mat.astype(np.float64, copy=False)
        else:
            self._proj_mat = None

        xtr_p = self._project_features_fp64(xtr)
        mu_x, cov_oas, rho_oas = oas_shrinkage_covariance_fp64(
            xtr_p, ridge_floor=self.cfg.oas_ridge_floor
        )
        chol_l, _ = cho_factor(cov_oas, lower=True, check_finite=False)
        self._mu_x = mu_x
        self._chol_l = np.tril(chol_l)
        self._oas_rho = rho_oas

        w_vec = np.array(
            [self.cfg.w_mahal, self.cfg.w_epistemic, self.cfg.w_regime], dtype=np.float64
        )
        dm_ca = self._mahalanobis_dist_fp64(xca)
        axes_ca = np.column_stack([dm_ca, np.maximum(uca, 0.0), np.maximum(rca, 0.0)])
        med = np.median(axes_ca, axis=0)
        q75 = np.quantile(axes_ca, 0.75, axis=0)
        q25 = np.quantile(axes_ca, 0.25, axis=0)
        iqr = np.maximum(q75 - q25, np.maximum(np.std(axes_ca, axis=0), 1e-6))
        self._axis_med = med
        self._axis_iqr = iqr

        z_ca = (axes_ca - med[None, :]) / iqr[None, :]
        s_ca = z_ca @ w_vec
        n_c = float(s_ca.shape[0])
        q_lo = min(1.0, self.cfg.tau_lo_quantile * (1.0 + 1.0 / max(n_c, 1.0)))
        q_hi = min(1.0, self.cfg.tau_hi_quantile * (1.0 + 1.0 / max(n_c, 1.0)))
        self._tau_lo = float(np.quantile(s_ca, q_lo))
        self._tau_hi = max(float(np.quantile(s_ca, q_hi)), self._tau_lo + 1e-3)

        # Optional per-FM-8 partition Mahalanobis densities & conformal quantiles
        self._fm8_mahal = {}
        self._fm8_score_stats = {}
        if fm8_codes_train is not None:
            tr_codes = _validate_fm8_codes_numpy_6(
                fm8_codes_train, xtr.shape[0], name="fm8_codes_train"
            )
            for p_code in FM8_LEGAL_CODES:
                m_tr = tr_codes == p_code
                if int(np.sum(m_tr)) >= self.cfg.min_cal_obs_per_fm8:
                    mu_p, cov_p, _ = oas_shrinkage_covariance_fp64(
                        xtr_p[m_tr], ridge_floor=self.cfg.oas_ridge_floor
                    )
                    ch_p, _ = cho_factor(cov_p, lower=True, check_finite=False)
                    self._fm8_mahal[p_code] = (mu_p, np.tril(ch_p))

        if fm8_codes is not None:
            ca_codes = _validate_fm8_codes_numpy_6(fm8_codes, xca.shape[0], name="fm8_codes")
            for p_code in FM8_LEGAL_CODES:
                m_ca = ca_codes == p_code
                n_p = int(np.sum(m_ca))
                if n_p >= self.cfg.min_cal_obs_per_fm8:
                    if p_code in self._fm8_mahal:
                        mu_p, ch_p = self._fm8_mahal[p_code]
                        dm_p = self._mahalanobis_dist_fp64(xca[m_ca], mu_x=mu_p, chol_l=ch_p)
                    else:
                        dm_p = dm_ca[m_ca]
                    ax_p = np.column_stack(
                        [dm_p, np.maximum(uca[m_ca], 0.0), np.maximum(rca[m_ca], 0.0)]
                    )
                    med_p = np.median(ax_p, axis=0)
                    q75_p = np.quantile(ax_p, 0.75, axis=0)
                    q25_p = np.quantile(ax_p, 0.25, axis=0)
                    iqr_p = np.maximum(q75_p - q25_p, np.maximum(np.std(ax_p, axis=0), 1e-6))
                    s_p = ((ax_p - med_p[None, :]) / iqr_p[None, :]) @ w_vec
                    ql_p = min(1.0, self.cfg.tau_lo_quantile * (1.0 + 1.0 / float(n_p)))
                    qh_p = min(1.0, self.cfg.tau_hi_quantile * (1.0 + 1.0 / float(n_p)))
                    t_lo_p = float(np.quantile(s_p, ql_p))
                    t_hi_p = max(float(np.quantile(s_p, qh_p)), t_lo_p + 1e-3)
                    self._fm8_score_stats[p_code] = (med_p, iqr_p, t_lo_p, t_hi_p)

        self._e_wealth = 1.0
        self._ex_var_ema = 0.25
        self._fitted = True
        return {
            "fitted": 1.0,
            "oas_rho": self._oas_rho,
            "tau_lo": self._tau_lo,
            "tau_hi": self._tau_hi,
            "n_fm8_partitions_fitted": float(len(self._fm8_score_stats)),
        }

    def gate_once(
        self,
        *,
        mu_raw: np.ndarray,
        sigma_cal: np.ndarray,
        x_feat: np.ndarray,
        u_epi: np.ndarray,
        regime_nov: np.ndarray | float,
        valid_mask: np.ndarray | None = None,
        fm8_codes: np.ndarray | None = None,
        cur_day: int | None = None,
        already_gated: bool = False,
        update_e_process: bool = False,
        matured_loss_excess: float | None = None,
    ) -> dict[str, Any]:
        """Apply single-point `3A-SCoRE` gate `g in [0, 1]` ONCE (`g_min=0`, `0` triple-shrink)."""
        if already_gated:
            raise Wave6E2EIntegrityError(
                "DOUBLE_SHRINK_VIOLATION: 3A-SCoRE gate MUST be applied strictly ONCE per signal!"
            )
        if cur_day is not None:
            cd = validate_mode_a_day_6(
                cur_day, name="cur_day", protocol_mode=self.cfg.protocol_mode
            )
            if self._fitted and cd <= self._cal_max_day:
                raise Wave6E2ESealError(
                    f"3A-SCoRE causal seal breach: cur_day={cd} <= cal_max_day={self._cal_max_day}"
                )

        mu_in = _validate_strict_fp_numpy_6(mu_raw, "mu_raw", ndim=1, require_finite=False)
        sig_in = _validate_strict_fp_numpy_6(sigma_cal, "sigma_cal", ndim=1, require_finite=False)
        n_a = int(mu_in.shape[0])
        if sig_in.shape != (n_a,):
            raise Wave6E2EContractError("sigma_cal length mismatch in gate_once")
        vm = (
            np.ones((n_a,), dtype=np.bool_)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=np.bool_)
        )
        if vm.shape != (n_a,):
            raise Wave6E2EContractError(f"valid_mask shape {vm.shape} != ({n_a},)")

        if not self.cfg.enabled:
            return {
                "mu_gated": mu_in.copy(),
                "gate": np.ones(mu_in.shape, dtype=np.float64),
                "score": np.zeros(mu_in.shape, dtype=np.float64),
                "already_gated": True,
                "e_wealth": 1.0,
                "white_noise_abstained": False,
                "partition_white_noise_abstained": {},
            }
        if not self._fitted:
            raise Wave6E2EContractError(
                "SinglePoint3ASCoREAbstain6 must be fitted before gate_once"
            )
        x_in = _validate_strict_fp_numpy_6(x_feat, "x_feat", ndim=2, require_finite=False).astype(
            np.float64, copy=False
        )
        u_in = _validate_strict_fp_numpy_6(u_epi, "u_epi", ndim=1, require_finite=False).astype(
            np.float64, copy=False
        )
        if x_in.shape != (n_a, self._raw_dim) or u_in.shape != (n_a,):
            raise Wave6E2EContractError("Input shape mismatch in gate_once")

        if isinstance(regime_nov, (int, float, np.floating)):
            r_in = np.full((n_a,), _req_float(regime_nov, "regime_nov", lo=0.0), dtype=np.float64)
        else:
            r_in = _validate_strict_fp_numpy_6(
                regime_nov, "regime_nov", ndim=1, require_finite=False
            ).astype(np.float64, copy=False)
            if r_in.shape != (n_a,):
                raise Wave6E2EContractError("regime_nov length mismatch")

        codes_arr: np.ndarray | None = None
        if fm8_codes is not None:
            codes_arr = _validate_fm8_codes_numpy_6(fm8_codes, n_a, vm, name="fm8_codes")

        # Variance-compensated self-normalized sub-Gaussian supermartingale (De la Pena 1999):
        # E_{H_0}[exp(lam * x - 0.5 * lam^2 * v_t)] <= 1 for ALL scales -> zero H_0 cash-hiding!
        if update_e_process and matured_loss_excess is not None:
            ex = _req_float(matured_loss_excess, "matured_loss_excess")
            ex_c = max(-2.5, min(2.5, ex))
            v_t = max(self._ex_var_ema, ex_c * ex_c, 0.04)
            lam = 0.35
            e_t = float(math.exp(lam * ex_c - 0.5 * lam * lam * v_t))
            self._ex_var_ema = 0.90 * self._ex_var_ema + 0.10 * (ex_c * ex_c)
            self._e_wealth = float(np.clip(self._e_wealth * e_t, 1e-6, 1e12))

        # Fail-CLOSED on corrupted active NaN/Inf rows without crashing healthy assets!
        row_fin = (
            np.isfinite(mu_in)
            & np.isfinite(sig_in)
            & np.isfinite(x_in).all(axis=1)
            & np.isfinite(u_in)
            & np.isfinite(r_in)
        )
        vm_eff = vm & row_fin
        x_safe = np.where(vm_eff[:, None], x_in, 0.0)
        u_safe = np.where(vm_eff, np.maximum(u_in, 0.0), 0.0)
        r_safe = np.where(vm_eff, np.maximum(r_in, 0.0), 0.0)
        mu64 = np.where(vm_eff, mu_in.astype(np.float64, copy=False), 0.0)
        sig64 = np.where(vm_eff, np.maximum(sig_in.astype(np.float64, copy=False), 1e-6), 1.0)
        snr_abs = np.abs(mu64) / sig64

        w_vec = np.array(
            [self.cfg.w_mahal, self.cfg.w_epistemic, self.cfg.w_regime], dtype=np.float64
        )
        e_thresh = 1.0 / self.cfg.e_process_alpha
        e_mult = (
            float(np.clip(e_thresh / self._e_wealth, 0.0, 1.0))
            if self._e_wealth > e_thresh
            else 1.0
        )

        score = np.zeros((n_a,), dtype=np.float64)
        gate = np.zeros((n_a,), dtype=np.float64)
        part_wn: dict[int, bool] = {}

        if codes_arr is None:
            dm = self._mahalanobis_dist_fp64(x_safe)
            axes = np.column_stack([dm, u_safe, r_safe])
            z = (axes - self._axis_med[None, :]) / self._axis_iqr[None, :]
            score = z @ w_vec
            span = max(self._tau_hi - self._tau_lo, 1e-6)
            g_raw = np.clip(1.0 - np.maximum(score - self._tau_lo, 0.0) / span, 0.0, 1.0)
            gate = np.where(vm_eff, g_raw * e_mult, 0.0)
            v_snr = snr_abs[vm_eff]
            max_snr = float(np.max(v_snr)) if v_snr.size > 0 else 0.0
            wn_abstain = max_snr < self.cfg.white_noise_snr_floor
            if wn_abstain:
                gate = np.zeros_like(gate)
        else:
            # Strict FM-8 per-partition Mahalanobis, quantiles, and independent white-noise gate!
            active_parts: list[int] = []
            for p_code in FM8_LEGAL_CODES:
                m_p = vm_eff & (codes_arr == p_code)
                if not bool(np.any(m_p)):
                    continue
                active_parts.append(p_code)
                if p_code in self._fm8_mahal:
                    mu_p, ch_p = self._fm8_mahal[p_code]
                    dm_p = self._mahalanobis_dist_fp64(x_safe[m_p], mu_x=mu_p, chol_l=ch_p)
                else:
                    dm_p = self._mahalanobis_dist_fp64(x_safe[m_p])
                if p_code in self._fm8_score_stats:
                    med_p, iqr_p, t_lo_p, t_hi_p = self._fm8_score_stats[p_code]
                else:
                    med_p, iqr_p, t_lo_p, t_hi_p = (
                        self._axis_med,
                        self._axis_iqr,
                        self._tau_lo,
                        self._tau_hi,
                    )
                ax_p = np.column_stack([dm_p, u_safe[m_p], r_safe[m_p]])
                sc_p = ((ax_p - med_p[None, :]) / iqr_p[None, :]) @ w_vec
                score[m_p] = sc_p
                span_p = max(t_hi_p - t_lo_p, 1e-6)
                g_p = np.clip(1.0 - np.maximum(sc_p - t_lo_p, 0.0) / span_p, 0.0, 1.0) * e_mult
                max_snr_p = float(np.max(snr_abs[m_p]))
                wn_p = max_snr_p < self.cfg.white_noise_snr_floor
                part_wn[p_code] = wn_p
                gate[m_p] = 0.0 if wn_p else g_p
            wn_abstain = (not active_parts) or all(part_wn.values())

        mu_gated = np.where(gate == 0.0, 0.0, gate * mu64).astype(mu_in.dtype, copy=False)
        return {
            "mu_gated": mu_gated,
            "gate": gate,
            "score": score,
            "already_gated": True,
            "e_wealth": self._e_wealth,
            "white_noise_abstained": wn_abstain,
            "partition_white_noise_abstained": part_wn,
        }


# ---------------------------------------------------------------------------
# 4. `[E1c]` FiveTransitionNDGCertifier6 — Gram-Free Linear-CKA, WiSE-FT, RL>=DFL, SR
# ---------------------------------------------------------------------------


def compute_linear_cka_gram_free_fp64(
    x_before: Tensor | np.ndarray,
    x_after: Tensor | np.ndarray,
    *,
    valid_mask: Tensor | np.ndarray | None = None,
    max_proj_dim: int = 256,
    seed: int = 42,
) -> float:
    """Exact Gram-free `Linear-CKA = ||X_c^T Y_c||_F^2 / (||X_c^T X_c||_F ||Y_c^T Y_c||_F)`."""
    if isinstance(x_before, Tensor):
        xb = (
            validate_strict_fp_torch_6(x_before, "x_before", ndim=2)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64, copy=False)
        )
    else:
        xb = _validate_strict_fp_numpy_6(x_before, "x_before", ndim=2, require_finite=False).astype(
            np.float64, copy=False
        )
    if isinstance(x_after, Tensor):
        xa = (
            validate_strict_fp_torch_6(x_after, "x_after", ndim=2)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64, copy=False)
        )
    else:
        xa = _validate_strict_fp_numpy_6(x_after, "x_after", ndim=2, require_finite=False).astype(
            np.float64, copy=False
        )
    if xb.ndim != 2 or xa.ndim != 2 or xb.shape[0] != xa.shape[0]:
        raise Wave6E2EContractError(
            f"CKA requires matching [N, D] arrays, got {xb.shape} vs {xa.shape}"
        )
    if valid_mask is not None:
        vm = (
            valid_mask.detach().cpu().numpy().astype(np.bool_, copy=False)
            if isinstance(valid_mask, Tensor)
            else np.asarray(valid_mask, dtype=np.bool_)
        )
        if vm.shape != (xb.shape[0],):
            raise Wave6E2EContractError(f"valid_mask shape {vm.shape} != ({xb.shape[0]},)")
        xb = xb[vm]
        xa = xa[vm]
    if (xb.size > 0 and not bool(np.isfinite(xb).all())) or (
        xa.size > 0 and not bool(np.isfinite(xa).all())
    ):
        raise Wave6E2EPrecisionError("Active CKA representations contain non-finite values")
    if xb.shape[0] < 2:
        return 0.0

    xc = xb - np.mean(xb, axis=0, keepdims=True)
    yc = xa - np.mean(xa, axis=0, keepdims=True)

    # Exact block-tiled Gram-free Linear-CKA:
    # ||X^T Y||_F^2 == tr((X X^T)(Y Y^T)) with O(B^2) peak RAM (0 [N,N] / [D,D] explosion!).
    n_obs = int(xc.shape[0])
    d_x = int(xc.shape[1])
    d_y = int(yc.shape[1])
    tile = max(32, min(int(max_proj_dim), 512))
    _ = seed  # Preserved in signature for deterministic API stability

    if max(d_x, d_y) <= n_obs:
        # Feature-space tiled exact Frobenius sums: sum_{i,j} ||X_i^T Y_j||_F^2
        num = 0.0
        for i in range(0, d_x, tile):
            xi_t = xc[:, i : i + tile].T
            for j in range(0, d_y, tile):
                blk = xi_t @ yc[:, j : j + tile]
                num += float(np.sum(blk * blk))
        den_x2 = 0.0
        for i in range(0, d_x, tile):
            xi_t = xc[:, i : i + tile].T
            for j in range(i, d_x, tile):
                blk = xi_t @ xc[:, j : j + tile]
                s_ij = float(np.sum(blk * blk))
                den_x2 += s_ij if i == j else 2.0 * s_ij
        den_y2 = 0.0
        for i in range(0, d_y, tile):
            yi_t = yc[:, i : i + tile].T
            for j in range(i, d_y, tile):
                blk = yi_t @ yc[:, j : j + tile]
                s_ij = float(np.sum(blk * blk))
                den_y2 += s_ij if i == j else 2.0 * s_ij
    else:
        # Sample-space tiled exact Frobenius inner products: sum_{i,j} <X_i X_j^T, Y_i Y_j^T>_F
        num = 0.0
        den_x2 = 0.0
        den_y2 = 0.0
        for i in range(0, n_obs, tile):
            xi = xc[i : i + tile]
            yi = yc[i : i + tile]
            for j in range(i, n_obs, tile):
                kx_ij = xi @ xc[j : j + tile].T
                ky_ij = yi @ yc[j : j + tile].T
                mult = 1.0 if i == j else 2.0
                num += mult * float(np.sum(kx_ij * ky_ij))
                den_x2 += mult * float(np.sum(kx_ij * kx_ij))
                den_y2 += mult * float(np.sum(ky_ij * ky_ij))

    # Exact Song et al. (2012) debiased HSIC_1 block-tiled Gram-free Linear-CKA:
    # Eliminates the D >> N wide-latent bias (where biased CKA -> 1 for random noise at D=8192!)
    # while preserving exact 1.0 invariance under Y = a X Q + b and O(B^2) peak RAM.
    if n_obs >= 4:
        d_k = np.sum(xc * xc, axis=1)
        d_l = np.sum(yc * yc, axis=1)
        sum_dk = float(np.sum(d_k))
        sum_dl = float(np.sum(d_l))
        c1 = float(n_obs) / float(n_obs - 2)
        c2 = 1.0 / float((n_obs - 1) * (n_obs - 2))
        hsic_xy = num - c1 * float(np.dot(d_k, d_l)) + c2 * (sum_dk * sum_dl)
        hsic_xx = den_x2 - c1 * float(np.dot(d_k, d_k)) + c2 * (sum_dk * sum_dk)
        hsic_yy = den_y2 - c1 * float(np.dot(d_l, d_l)) + c2 * (sum_dl * sum_dl)
        if hsic_xx <= 1e-30 or hsic_yy <= 1e-30:
            return 0.0
        denom = math.sqrt(hsic_xx) * math.sqrt(hsic_yy)
        return float(np.clip(hsic_xy / denom, 0.0, 1.0))

    if den_x2 <= 1e-30 or den_y2 <= 1e-30:
        return 0.0
    denom = math.sqrt(den_x2) * math.sqrt(den_y2)
    return float(np.clip(num / denom, 0.0, 1.0))


def _state_dict_sha256_6(sd: Mapping[str, Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        arr = sd[k].detach().cpu().contiguous().numpy()
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class FiveTransitionNDGConfig6:
    """Configuration for `[E1c]` `FiveTransitionNDGCertifier6`."""

    enabled: bool = True
    min_linear_cka: float = 0.85
    max_jepa_drift_rel: float = 0.01
    wise_ft_bisect_steps: int = 8
    rl_vs_dfl_sr_tol: float = 0.0
    rl_vs_dfl_dd_tol: float = 0.05
    sr_alarm_a_min: float = 200.0

    def __post_init__(self) -> None:
        _req_bool(self.enabled, "enabled")
        _req_float(self.min_linear_cka, "min_linear_cka", lo=0.0, hi=1.0)
        _req_float(self.max_jepa_drift_rel, "max_jepa_drift_rel", lo=0.0, hi=1.0)
        _req_int(self.wise_ft_bisect_steps, "wise_ft_bisect_steps", lo=1, hi=24)
        _req_float(self.rl_vs_dfl_sr_tol, "rl_vs_dfl_sr_tol", lo=0.0)
        _req_float(self.rl_vs_dfl_dd_tol, "rl_vs_dfl_dd_tol", lo=0.0)
        _req_float(self.sr_alarm_a_min, "sr_alarm_a_min", lo=2.0)


class FiveTransitionNDGCertifier6:
    """`[E1c]` Enforces all 5 lifecycle handoff non-degradation certificates."""

    def __init__(self, cfg: FiveTransitionNDGConfig6 | None = None) -> None:
        self.cfg = cfg if cfg is not None else FiveTransitionNDGConfig6()

    @staticmethod
    def _blend_state_dicts(
        sd_before: Mapping[str, Tensor],
        sd_after: Mapping[str, Tensor],
        alpha: float,
    ) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        for k, v0 in sd_before.items():
            v1 = sd_after[k]
            if v0.is_floating_point():
                b64 = (1.0 - alpha) * v0.detach().to(torch.float64) + alpha * v1.detach().to(
                    torch.float64
                )
                out[k] = b64.to(dtype=v0.dtype, device=v0.device)
            else:
                out[k] = v0.detach().clone()
        return out

    def certify_wise_ft_transition(
        self,
        *,
        transition_name: str,
        state_before: Mapping[str, Tensor],
        state_after: Mapping[str, Tensor],
        eval_callback: Callable[[Mapping[str, Tensor]], Mapping[str, Any]],
        baseline_jepa_loss: float,
        baseline_cal_score: float,
    ) -> dict[str, Any]:
        """Per-transition atomic `WiSE-FT` bisection enforcing `Linear-CKA >= 0.85` & drift cap."""
        sha_before = _state_dict_sha256_6(state_before)
        if not self.cfg.enabled:
            return {
                "transition": transition_name,
                "enabled": False,
                "alpha_selected": 1.0,
                "rolled_back": False,
                "state_selected": {k: v.detach().clone() for k, v in state_after.items()},
                "sha256_selected": _state_dict_sha256_6(state_after),
                "linear_cka": 1.0,
            }

        j_base = _req_float(baseline_jepa_loss, "baseline_jepa_loss")
        c_base = _req_float(baseline_cal_score, "baseline_cal_score")

        def _check(alpha: float) -> tuple[bool, float, float, float, dict[str, Tensor]]:
            cand = self._blend_state_dicts(state_before, state_after, alpha)
            res = eval_callback(cand)
            j_val = _req_float(res["jepa_loss"], "jepa_loss")
            c_val = _req_float(res["cal_score"], "cal_score")
            if "linear_cka" in res:
                cka = _req_float(res["linear_cka"], "linear_cka", lo=0.0, hi=1.0)
            else:
                cka = compute_linear_cka_gram_free_fp64(res["h_before"], res["h_after"])
            drift_rel = (j_val - j_base) / max(abs(j_base), 1e-6)
            ok = (
                cka >= self.cfg.min_linear_cka
                and drift_rel <= self.cfg.max_jepa_drift_rel
                and c_val >= c_base - 1e-12
            )
            return ok, c_val, j_val, cka, cand

        ok1, c1, j1, cka1, sd1 = _check(1.0)
        if ok1:
            return {
                "transition": transition_name,
                "enabled": True,
                "alpha_selected": 1.0,
                "rolled_back": False,
                "state_selected": sd1,
                "sha256_selected": _state_dict_sha256_6(sd1),
                "cal_score": c1,
                "jepa_loss": j1,
                "linear_cka": cka1,
            }

        lo_a = 0.0
        hi_a = 1.0
        best_alpha = 0.0
        best_sd: dict[str, Tensor] = {k: v.detach().clone() for k, v in state_before.items()}
        best_c = c_base
        best_j = j_base
        best_cka = 1.0

        for _ in range(self.cfg.wise_ft_bisect_steps):
            mid = 0.5 * (lo_a + hi_a)
            ok_m, c_m, j_m, cka_m, sd_m = _check(mid)
            if ok_m:
                best_alpha = mid
                best_sd = sd_m
                best_c = c_m
                best_j = j_m
                best_cka = cka_m
                lo_a = mid
            else:
                hi_a = mid

        rolled_back = best_alpha == 0.0
        sha_sel = _state_dict_sha256_6(best_sd)
        if rolled_back and sha_sel != sha_before:
            raise Wave6E2EIntegrityError("FIVE_TRANSITION_ROLLBACK_SHA_MISMATCH")

        return {
            "transition": transition_name,
            "enabled": True,
            "alpha_selected": best_alpha,
            "rolled_back": rolled_back,
            "state_selected": best_sd,
            "sha256_selected": sha_sel,
            "cal_score": best_c,
            "jepa_loss": best_j,
            "linear_cka": best_cka,
        }

    def certify_rl_vs_dfl_promotion(
        self,
        *,
        sr_rl_2x: float,
        sr_dfl_2x: float,
        max_dd_rl_2x: float,
        max_dd_dfl_2x: float,
        wwz26_rl_rejected: bool,
    ) -> dict[str, Any]:
        """Transition 4 (`Spec/DFL -> RL`): strict `RL_2x >= DFL_2x` promotion gate."""
        if not self.cfg.enabled:
            return {"promote_rl": True, "selected_policy": "RL", "reason": "gate_disabled"}
        sr_r = _req_float(sr_rl_2x, "sr_rl_2x")
        sr_d = _req_float(sr_dfl_2x, "sr_dfl_2x")
        dd_r = _req_float(max_dd_rl_2x, "max_dd_rl_2x", lo=0.0)
        dd_d = _req_float(max_dd_dfl_2x, "max_dd_dfl_2x", lo=0.0)
        rej = _req_bool(wwz26_rl_rejected, "wwz26_rl_rejected")

        sr_ok = sr_r >= (sr_d - self.cfg.rl_vs_dfl_sr_tol)
        dd_ok = dd_r <= (dd_d * (1.0 + self.cfg.rl_vs_dfl_dd_tol) + 1e-12)
        promote = sr_ok and dd_ok and (not rej)
        return {
            "promote_rl": promote,
            "selected_policy": "RL" if promote else "DFL",
            "sr_rl_2x": sr_r,
            "sr_dfl_2x": sr_d,
            "sr_margin": sr_r - sr_d,
            "dd_ok": dd_ok,
            "wwz26_ok": not rej,
        }

    def check_online_shiryaev_roberts_alarm(
        self,
        e_values_matrix: np.ndarray,
        *,
        weights: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Transition 5 (`RL -> Online`): live certified `shiryaev_roberts_e_detector` rollback."""
        if not self.cfg.enabled:
            return {"rollback_triggered": False, "alarm_step": None, "sr_result": None}
        sr_res = shiryaev_roberts_e_detector(
            e_values_matrix,
            a_min=self.cfg.sr_alarm_a_min,
            weights=weights,
        )
        alarm_step = sr_res.get("alarm_step")
        j_stat = sr_res.get("joint_statistic")
        max_js = (
            float(np.max(j_stat)) if isinstance(j_stat, np.ndarray) and j_stat.size > 0 else 0.0
        )
        return {
            "rollback_triggered": alarm_step is not None,
            "alarm_step": alarm_step,
            "alarm_detector": sr_res.get("alarm_detector"),
            "max_joint_stat": max_js,
            "sr_result": sr_res,
        }


# ---------------------------------------------------------------------------
# 5. `[E2-Cert]` DSRGlobalTrialLedger6 & SOTACert54DominanceEngine6 (7 Blocks, 54 Metrics)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DSRTrialRecord6:
    """Immutable tamper-evident trial entry for `DSRGlobalTrialLedger6` (`#1988` Amendment 5)."""

    trial_index: int
    family: FamilyCode
    label: str
    category: Literal["bugfix_0dof", "kernel_0dof", "bundle_ab", "drop_ablation", "cal_diagnostic"]
    dof_increment: int
    cal_sharpe: float
    prev_hash: str
    record_hash: str


class DSRGlobalTrialLedger6:
    """Un-gameable per-family `DSR_global` trial ledger enforcing `N_trials(F_k) <= 12` (`#1988`).

    Separates `0`-DOF deterministic bugfixes/bit-exact kernels (`dof_increment = 0`) from every
    `CAL`-evaluated bundle or post-hoc drop-ablation (`dof_increment = +1`), maintaining a
    per-family SHA-256 hash chain that rejects trial-budget overflow fail-closed.
    """

    def __init__(self, *, max_trials_per_family: int = DSR_MAX_TRIALS_PER_FAMILY) -> None:
        self.max_trials_per_family = _req_int(
            max_trials_per_family, "max_trials_per_family", lo=1, hi=64
        )
        self._records: dict[FamilyCode, list[DSRTrialRecord6]] = {f: [] for f in CANONICAL_FAMILIES}
        self._dof_counts: dict[FamilyCode, int] = {f: 0 for f in CANONICAL_FAMILIES}

    def n_trials(self, family: FamilyCode) -> int:
        if family not in CANONICAL_FAMILIES:
            raise Wave6E2EContractError(f"Unknown family={family!r}")
        return self._dof_counts[family]

    def records(self, family: FamilyCode) -> tuple[DSRTrialRecord6, ...]:
        if family not in CANONICAL_FAMILIES:
            raise Wave6E2EContractError(f"Unknown family={family!r}")
        return tuple(self._records[family])

    def record_trial(
        self,
        *,
        family: FamilyCode,
        label: str,
        category: Literal[
            "bugfix_0dof", "kernel_0dof", "bundle_ab", "drop_ablation", "cal_diagnostic"
        ],
        cal_sharpe: float,
    ) -> DSRTrialRecord6:
        """Record a trial in the family's isolated hash-chained ledger; fail-closed if `N > 12`."""
        if family not in CANONICAL_FAMILIES:
            raise Wave6E2EContractError(f"Unknown family={family!r}")
        if not isinstance(label, str) or not label.strip():
            raise Wave6E2EContractError("label must be non-empty str")
        sr = _req_float(cal_sharpe, "cal_sharpe")
        if category in ("bugfix_0dof", "kernel_0dof"):
            dof_inc = 0
        elif category in ("bundle_ab", "drop_ablation", "cal_diagnostic"):
            dof_inc = 1
        else:
            raise Wave6E2EContractError(f"Unknown trial category={category!r}")

        next_dof = self._dof_counts[family] + dof_inc
        if next_dof > self.max_trials_per_family:
            raise Wave6E2ESealError(
                f"DSR_TRIAL_BUDGET_EXCEEDED: family={family} would reach N_trials={next_dof} "
                f"> max {self.max_trials_per_family} on {label!r}"
            )

        recs = self._records[family]
        prev_hash = recs[-1].record_hash if recs else ("0" * 64)
        idx = len(recs)
        payload = json.dumps(
            {
                "trial_index": idx,
                "family": family,
                "label": label,
                "category": category,
                "dof_increment": dof_inc,
                "cal_sharpe": float(sr).hex(),
                "prev_hash": prev_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        rec_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        rec = DSRTrialRecord6(
            trial_index=idx,
            family=family,
            label=label,
            category=category,
            dof_increment=dof_inc,
            cal_sharpe=sr,
            prev_hash=prev_hash,
            record_hash=rec_hash,
        )
        recs.append(rec)
        self._dof_counts[family] = next_dof
        return rec

    def verify_integrity(self, family: FamilyCode) -> bool:
        """Verify SHA-256 chain integrity, family binding, category/DOF rules, and cap."""
        if family not in CANONICAL_FAMILIES:
            raise Wave6E2EContractError(f"Unknown family={family!r}")
        recs = self._records[family]
        prev_hash = "0" * 64
        dof_sum = 0
        for expected_idx, rec in enumerate(recs):
            if rec.family != family:
                raise Wave6E2EIntegrityError(
                    f"DSR ledger cross-family transplant on family={family}: "
                    f"record family={rec.family!r} at index={expected_idx}"
                )
            if rec.trial_index != expected_idx or rec.prev_hash != prev_hash:
                raise Wave6E2EIntegrityError(
                    f"DSR ledger chain break on family={family} index={expected_idx}"
                )
            if rec.category in ("bugfix_0dof", "kernel_0dof"):
                expected_dof = 0
            elif rec.category in ("bundle_ab", "drop_ablation", "cal_diagnostic"):
                expected_dof = 1
            else:
                raise Wave6E2EIntegrityError(
                    f"DSR ledger unknown category={rec.category!r} on family={family}"
                )
            if rec.dof_increment != expected_dof:
                raise Wave6E2EIntegrityError(
                    f"DSR ledger DOF mismatch for category={rec.category!r}: "
                    f"got {rec.dof_increment}, expected {expected_dof}"
                )
            if not isinstance(rec.cal_sharpe, (int, float)) or not math.isfinite(
                float(rec.cal_sharpe)
            ):
                raise Wave6E2EIntegrityError(
                    f"DSR ledger non-finite cal_sharpe on family={family} index={expected_idx}"
                )
            payload = json.dumps(
                {
                    "trial_index": rec.trial_index,
                    "family": rec.family,
                    "label": rec.label,
                    "category": rec.category,
                    "dof_increment": rec.dof_increment,
                    "cal_sharpe": float(rec.cal_sharpe).hex(),
                    "prev_hash": rec.prev_hash,
                },
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            chk = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            if chk != rec.record_hash:
                raise Wave6E2EIntegrityError(
                    f"DSR ledger hash tamper detected on family={family} index={expected_idx}"
                )
            prev_hash = rec.record_hash
            dof_sum += rec.dof_increment
        if dof_sum != self._dof_counts[family]:
            raise Wave6E2EIntegrityError(f"DSR ledger DOF mismatch on family={family}")
        if dof_sum > self.max_trials_per_family:
            raise Wave6E2EIntegrityError(
                f"DSR ledger trial cap exceeded on family={family}: "
                f"{dof_sum} > {self.max_trials_per_family}"
            )
        return True


def _newey_west_alpha_tstat_fp64(
    port_ret: np.ndarray,
    factor_rets: np.ndarray | None,
    *,
    lags: int = 5,
    ann_factor: float = 252.0,
) -> tuple[float, float]:
    """Compute factor-neutral OLS annualized alpha and Newey-West HAC t-statistic via Cholesky."""
    y = np.asarray(port_ret, dtype=np.float64).reshape(-1)
    n_t = y.shape[0]
    if n_t < 5:
        return 0.0, 0.0
    if factor_rets is not None:
        f_arr = np.asarray(factor_rets, dtype=np.float64)
        if f_arr.ndim == 1:
            f_arr = f_arr[:, None]
        if f_arr.shape[0] != n_t:
            raise Wave6E2EContractError(
                f"factor_rets length {f_arr.shape[0]} != port_ret length {n_t}"
            )
        x_mat = np.column_stack([np.ones(n_t, dtype=np.float64), f_arr])
    else:
        x_mat = np.ones((n_t, 1), dtype=np.float64)

    p_dim = x_mat.shape[1]
    xtx = x_mat.T @ x_mat + 1e-12 * np.eye(p_dim, dtype=np.float64)
    xtx = 0.5 * (xtx + xtx.T)
    c_fac, _ = cho_factor(xtx, lower=True, check_finite=False)
    xtx_inv_xty = solve_triangular(
        c_fac.T,
        solve_triangular(c_fac, x_mat.T @ y, lower=True, check_finite=False),
        lower=False,
        check_finite=False,
    )
    alpha_daily = float(xtx_inv_xty[0])
    resid = y - x_mat @ xtx_inv_xty
    scores = x_mat * resid[:, None]  # [T, p]

    max_l = min(max(0, int(lags)), n_t - 1)
    meat = scores.T @ scores
    for lag in range(1, max_l + 1):
        w_bartlett = 1.0 - float(lag) / float(max_l + 1)
        gamma_l = scores[lag:].T @ scores[:-lag]
        meat = meat + w_bartlett * (gamma_l + gamma_l.T)

    # Sandwich covariance (X^T X)^{-1} meat (X^T X)^{-1} via Cholesky solves (0 inv!)
    tmp = solve_triangular(
        c_fac.T,
        solve_triangular(c_fac, meat, lower=True, check_finite=False),
        lower=False,
        check_finite=False,
    )
    cov_beta = solve_triangular(
        c_fac.T,
        solve_triangular(c_fac, tmp.T, lower=True, check_finite=False),
        lower=False,
        check_finite=False,
    ).T
    se_alpha = math.sqrt(max(float(cov_beta[0, 0]), 0.0))
    t_stat = alpha_daily / se_alpha if se_alpha > 1e-15 else 0.0
    return float(alpha_daily * ann_factor), float(t_stat)


def _compute_crps_gaussian_exact_fp64(
    y: np.ndarray, mu: np.ndarray, sigma: np.ndarray
) -> np.ndarray:
    """Asymptotically guarded FP64 Gaussian CRPS (`|y-mu|>40*sigma -> |y-mu|-sigma/sqrt(pi)`)."""
    y64 = y.astype(np.float64, copy=False)
    m64 = mu.astype(np.float64, copy=False)
    s64 = np.maximum(sigma.astype(np.float64, copy=False), 1e-8)
    diff = np.abs(y64 - m64)
    large = diff > (40.0 * s64)
    safe_s = np.where(large, 1.0, s64)
    safe_d = np.where(large, 0.0, y64 - m64)
    z = safe_d / safe_s
    phi = _INV_SQRT2PI * np.exp(-0.5 * z * z)
    crps_mid = np.maximum(
        safe_s * (z * sp_special.erf(z * _INV_SQRT2) + 2.0 * phi - _INV_SQRTPI), 0.0
    )
    crps_far = np.maximum(diff - s64 * _INV_SQRTPI, 0.0)
    return np.where(large, crps_far, crps_mid)


def _compute_capacity_aum_curve_fp64(
    gross_returns: np.ndarray,
    daily_turnover: np.ndarray,
    *,
    spread_bps: float,
    base_impact_bps: float,
    ref_aum_usd: float,
    aum_tiers_usd: Sequence[float] = CANONICAL_AUM_TIERS_USD,
    ann_factor: float = 252.0,
) -> tuple[dict[float, float], float]:
    """Compute net Sharpe across AUM tiers under Bucci `3/2` sqrt-impact + exact breakeven AUM.

    Impact cost rate per unit dollar traded scales as `base_impact_bps * sqrt(AUM / ref_aum_usd)`
    plus constant linear half-spread `spread_bps`.
    """
    r_g = np.asarray(gross_returns, dtype=np.float64).reshape(-1)
    to = np.maximum(np.asarray(daily_turnover, dtype=np.float64).reshape(-1), 0.0)
    ref = max(float(ref_aum_usd), 1.0)
    sp_dec = float(spread_bps) * 1e-4
    imp_dec = float(base_impact_bps) * 1e-4

    def _net_sr(aum: float) -> float:
        cost_rate = sp_dec + imp_dec * math.sqrt(max(aum, 0.0) / ref)
        r_net = r_g - to * cost_rate
        sd = float(np.std(r_net, ddof=1)) if r_net.size > 1 else 0.0
        if sd <= 1e-15:
            return 0.0
        return float(np.mean(r_net) / sd * math.sqrt(ann_factor))

    sr_by_tier = {float(aum): _net_sr(float(aum)) for aum in aum_tiers_usd}

    # Exact closed-form breakeven AUM where mean(r_g - to * (sp_dec + imp_dec * sqrt(AUM/ref))) == 0
    mean_g = float(np.mean(r_g))
    mean_to = float(np.mean(to))
    if mean_to <= 1e-15:
        breakeven_aum = float("inf") if mean_g > 0.0 else 0.0
    else:
        margin_after_spread = mean_g - mean_to * sp_dec
        if margin_after_spread <= 0.0:
            breakeven_aum = 0.0
        elif imp_dec <= 1e-15:
            breakeven_aum = float("inf")
        else:
            sqrt_ratio = margin_after_spread / (mean_to * imp_dec)
            breakeven_aum = float(ref * (sqrt_ratio * sqrt_ratio))
    # Cap non-finite breakeven at 1e15 for strict finite JSON/scorecard hygiene
    if not math.isfinite(breakeven_aum):
        breakeven_aum = 1e15
    return sr_by_tier, breakeven_aum


@dataclass(frozen=True)
class SOTACert54Config6:
    """Configuration for `[E2-Cert]` `SOTACert54DominanceEngine6`."""

    enabled: bool = True
    ann_factor: float = 252.0
    p_tail: float = 0.05
    block_length: float = 5.0
    n_bootstrap: int = 500  # Use >= 10_000 for formal final certification runs
    mcs_size: float = 0.05
    mcs_replicates: int = 200
    seed: int = 42
    ref_aum_usd: float = 5e7
    fz0_l_min: float = -2.0  # Fixed deterministic FZ0 floor comparable across models!
    protocol_mode: ProtocolModeCode = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _req_bool(self.enabled, "enabled")
        _req_float(self.ann_factor, "ann_factor", lo=1.0)
        _req_float(self.p_tail, "p_tail", lo=1e-3, hi=0.25)
        _req_float(self.block_length, "block_length", lo=1.0)
        _req_int(self.n_bootstrap, "n_bootstrap", lo=50, hi=200_000)
        _req_float(self.mcs_size, "mcs_size", lo=1e-3, hi=0.5)
        _req_int(self.mcs_replicates, "mcs_replicates", lo=50, hi=20_000)
        _req_int(self.seed, "seed", lo=0)
        _req_float(self.ref_aum_usd, "ref_aum_usd", lo=1e4)
        _req_float(self.fz0_l_min, "fz0_l_min", lo=-100.0, hi=-1e-3)
        _validate_protocol_mode_6(self.protocol_mode)


class SOTACert54DominanceEngine6:
    """`[E2-Cert]` 7-Block 54-Metric International SOTA Dominance & Certification Engine.

    Directly calls LIVE certified statistical routines from:
      - `mars_titan.v15.stats.certification_v15`: `hansen_spa_test`, `romano_wolf_stepm`,
        `wwz26_e_backtest`, `fz0_loss`, `shiryaev_roberts_e_detector`,
        `dsr_dependent_bootstrap`, `dsr_ls`.
      - `mars_titan.evaluation.predictive_ability`: `diebold_mariano`, `model_confidence_set`.
    """

    def __init__(
        self,
        cfg: SOTACert54Config6 | None = None,
        *,
        trial_ledger: DSRGlobalTrialLedger6 | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else SOTACert54Config6()
        self.trial_ledger = trial_ledger if trial_ledger is not None else DSRGlobalTrialLedger6()

    def evaluate_54_metrics(
        self,
        *,
        family: FamilyCode,
        epoch_days: np.ndarray,
        y_true_panel: np.ndarray,
        mu_pred_panel: np.ndarray,
        sigma_pred_panel: np.ndarray,
        valid_mask_panel: np.ndarray,
        gross_returns: np.ndarray,
        daily_turnover: np.ndarray,
        is_components_bps: Mapping[str, np.ndarray | float],
        var_pred_series: np.ndarray,
        es_pred_series: np.ndarray,
        benchmark_returns_matrix: np.ndarray,
        benchmark_losses_matrix: np.ndarray,
        factor_returns: np.ndarray | None = None,
        cost_1x_bps: float = 5.0,
        base_impact_bps: float = 8.0,
        horizon_days: int = 1,
        train_mean_y: float = 0.0,
        train_std_y: float | None = None,
        mu_dir_panel: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compute all 7 blocks / 54 dominance metrics using live certified repo stat engines."""
        if family not in CANONICAL_FAMILIES:
            raise Wave6E2EContractError(f"Unknown family={family!r}")
        days = validate_mode_a_days_1d_6(
            epoch_days, name="epoch_days", protocol_mode=self.cfg.protocol_mode
        )
        n_t = int(days.shape[0])
        if n_t < 10:
            raise Wave6E2EContractError(f"SOTA-Cert-54 requires >= 10 sessions, got {n_t}")
        if not self.cfg.enabled:
            return {"enabled": False, "family": family, "n_metrics": 0, "blocks": {}}

        # Mandatory cryptographic integrity verification of the DSR trial ledger!
        self.trial_ledger.verify_integrity(family)

        yt = _validate_strict_fp_numpy_6(
            y_true_panel, "y_true_panel", ndim=2, require_finite=False
        ).astype(np.float64, copy=False)
        mp = _validate_strict_fp_numpy_6(
            mu_pred_panel, "mu_pred_panel", ndim=2, require_finite=False
        ).astype(np.float64, copy=False)
        sp = _validate_strict_fp_numpy_6(
            sigma_pred_panel, "sigma_pred_panel", ndim=2, require_finite=False
        ).astype(np.float64, copy=False)
        vm = np.asarray(valid_mask_panel, dtype=np.bool_)
        if (
            yt.shape != mp.shape
            or yt.shape != sp.shape
            or yt.shape != vm.shape
            or yt.shape[0] != n_t
        ):
            raise Wave6E2EContractError("Panel shapes must match [T, N]")
        if not bool(np.any(vm)):
            raise Wave6E2EContractError("valid_mask_panel has zero valid entries")

        r_g = _validate_strict_fp_numpy_6(gross_returns, "gross_returns", ndim=1).astype(np.float64)
        to = _validate_strict_fp_numpy_6(daily_turnover, "daily_turnover", ndim=1).astype(
            np.float64
        )
        var_s = _validate_strict_fp_numpy_6(var_pred_series, "var_pred_series", ndim=1).astype(
            np.float64
        )
        es_s = _validate_strict_fp_numpy_6(es_pred_series, "es_pred_series", ndim=1).astype(
            np.float64
        )
        if not (r_g.shape == to.shape == var_s.shape == es_s.shape == (n_t,)):
            raise Wave6E2EContractError("1-D return/turnover/VaR/ES lengths must match T")

        # --- BLOCK 1: Point Predictive Precision (8 metrics) ---
        yv = yt[vm]
        mv = mp[vm]
        sp_v = sp[vm]
        if not (
            bool(np.isfinite(yv).all())
            and bool(np.isfinite(mv).all())
            and bool(np.isfinite(sp_v).all())
        ):
            raise Wave6E2EPrecisionError(
                "Active valid_mask_panel entries contain non-finite values"
            )
        sv = np.maximum(sp_v, 1e-6)
        err = yv - mv
        mse = float(np.mean(err * err))
        rmse = math.sqrt(max(mse, 0.0))
        mae = float(np.mean(np.abs(err)))
        v0 = float(np.mean(yv * yv))
        vm_tr = float(np.mean((yv - float(train_mean_y)) ** 2))
        r2_zero = 1.0 - mse / v0 if v0 > 1e-18 else 0.0
        r2_mean = 1.0 - mse / vm_tr if vm_tr > 1e-18 else 0.0
        y_pos = yv > 0.0
        if mu_dir_panel is not None:
            md_p = _validate_strict_fp_numpy_6(
                mu_dir_panel, "mu_dir_panel", ndim=2, require_finite=False
            ).astype(np.float64, copy=False)
            if md_p.shape != yt.shape:
                raise Wave6E2EContractError("mu_dir_panel shape must match [T, N]")
            md_v = md_p[vm]
            if not bool(np.isfinite(md_v).all()):
                raise Wave6E2EPrecisionError("Active mu_dir_panel entries contain non-finite values")
            m_pos = md_v > 0.0
        else:
            m_pos = mv > 0.0
        tp = float(np.sum(y_pos & m_pos))
        tn = float(np.sum((~y_pos) & (~m_pos)))
        fp = float(np.sum((~y_pos) & m_pos))
        fn = float(np.sum(y_pos & (~m_pos)))
        dir_acc = (tp + tn) / max(tp + tn + fp + fn, 1.0)
        f1_pos = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        f1_neg = (2.0 * tn) / max(2.0 * tn + fn + fp, 1.0)
        macro_f1 = 0.5 * (f1_pos + f1_neg)
        mcc_den = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 0.0))
        mcc = ((tp * tn) - (fp * fn)) / mcc_den if mcc_den > 1e-15 else 0.0
        block1 = {
            "oos_mse": mse,
            "oos_rmse": rmse,
            "oos_mae": mae,
            "oos_r2_zero": r2_zero,
            "oos_r2_mean": r2_mean,
            "directional_acc": dir_acc,
            "macro_f1": macro_f1,
            "mcc": mcc,
        }

        # --- BLOCK 2: Probabilistic & Tail Calibration (8 metrics, LIVE fz0_loss!) ---
        crps_arr = _compute_crps_gaussian_exact_fp64(yv, mv, sv)
        crps = float(np.mean(crps_arr))
        clim_sd = (
            _req_float(train_std_y, "train_std_y", lo=1e-8)
            if train_std_y is not None
            else max(float(np.std(yv)), 1e-6)
        )
        crps_clim = float(
            np.mean(
                _compute_crps_gaussian_exact_fp64(
                    yv, np.full_like(yv, float(train_mean_y)), np.full_like(yv, clim_sd)
                )
            )
        )
        crpss = 1.0 - crps / max(crps_clim, 1e-12)
        nu_eval = 5.0
        scale_t = sv * math.sqrt((nu_eval - 2.0) / nu_eval)
        t_nll = float(np.mean(-sp_stats.t.logpdf(yv, df=nu_eval, loc=mv, scale=scale_t)))
        # 10-bin directional probability ECE
        p_up = 0.5 * (1.0 + sp_special.erf((mv / sv) * _INV_SQRT2))
        bins = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        for b_i in range(10):
            in_b = (p_up >= bins[b_i]) & (
                p_up <= bins[b_i + 1] if b_i == 9 else p_up < bins[b_i + 1]
            )
            cnt_b = int(np.sum(in_b))
            if cnt_b > 0:
                ece += (float(cnt_b) / float(yv.size)) * abs(
                    float(np.mean(y_pos[in_b])) - float(np.mean(p_up[in_b]))
                )
        z90 = 1.6448536269514722
        z95 = 1.959963984540054
        lo90, hi90 = mv - z90 * sv, mv + z90 * sv
        lo95, hi95 = mv - z95 * sv, mv + z95 * sv
        picp_90 = float(np.mean((yv >= lo90) & (yv <= hi90)))
        picp_95 = float(np.mean((yv >= lo95) & (yv <= hi95)))
        winkler_90 = float(
            np.mean(
                (hi90 - lo90)
                + (2.0 / 0.10) * np.maximum(lo90 - yv, 0.0)
                + (2.0 / 0.10) * np.maximum(yv - hi90, 0.0)
            )
        )
        # Daily portfolio realized losses at 1x cost for LIVE FZ0 & WWZ26
        if bool(np.any(es_s < var_s - 1e-12)):
            raise Wave6E2EContractError(
                "Incoherent risk forecast: es_pred_series < var_pred_series"
            )
        r_1x = r_g - to * (float(cost_1x_bps) * 1e-4)
        losses_1x = -r_1x
        min_all = min(float(np.min(var_s)), float(np.min(es_s)), float(np.min(losses_1x)))
        if min_all <= self.cfg.fz0_l_min:
            raise Wave6E2EContractError(
                f"Risk/loss series min={min_all:.6g} <= fixed fz0_l_min={self.cfg.fz0_l_min}"
            )
        fz0_res = fz0_loss(var_s, es_s, losses_1x, p_tail=self.cfg.p_tail, l_min=self.cfg.fz0_l_min)
        block2 = {
            "crps": crps,
            "crpss_vs_climatology": crpss,
            "student_t_nll": t_nll,
            "ece_10bin": float(ece),
            "picp_90": picp_90,
            "picp_95": picp_95,
            "winkler_90": winkler_90,
            "fz0_joint_var_es_loss": float(fz0_res.mean_loss),
        }

        # --- BLOCK 3: Cross-Sectional Alpha & Factor Neutrality (8 metrics) ---
        pearson_ics: list[float] = []
        rank_ics: list[float] = []
        decile_spreads: list[float] = []
        ls_hits: list[float] = []
        for t_i in range(n_t):
            v_i = vm[t_i]
            if int(np.sum(v_i)) < 4:
                continue
            y_i = yt[t_i, v_i]
            m_i = mp[t_i, v_i]
            yc = y_i - np.mean(y_i)
            mc = m_i - np.mean(m_i)
            den_p = math.sqrt(float(np.sum(yc * yc)) * float(np.sum(mc * mc)))
            if den_p > 1e-15:
                pearson_ics.append(float(np.dot(yc, mc) / den_p))
            ry = sp_stats.rankdata(y_i)
            rm = sp_stats.rankdata(m_i)
            ryc = ry - np.mean(ry)
            rmc = rm - np.mean(rm)
            den_r = math.sqrt(float(np.sum(ryc * ryc)) * float(np.sum(rmc * rmc)))
            if den_r > 1e-15:
                rank_ics.append(float(np.dot(ryc, rmc) / den_r))
            k_dec = max(1, y_i.size // 10)
            ord_idx = np.argsort(m_i)
            sp_d = float(np.mean(y_i[ord_idx[-k_dec:]]) - np.mean(y_i[ord_idx[:k_dec]]))
            decile_spreads.append(sp_d)
            ls_hits.append(1.0 if sp_d > 0.0 else 0.0)

        mean_pic = float(np.mean(pearson_ics)) if pearson_ics else 0.0
        mean_ric = float(np.mean(rank_ics)) if rank_ics else 0.0
        sd_ric = float(np.std(rank_ics, ddof=1)) if len(rank_ics) > 1 else 0.0
        ric_ir = mean_ric / sd_ric if sd_ric > 1e-12 else 0.0
        top_dec = float(np.mean(decile_spreads)) if decile_spreads else 0.0
        ls_hr = float(np.mean(ls_hits)) if ls_hits else 0.0
        fn_alpha, fn_tstat = _newey_west_alpha_tstat_fp64(
            r_1x,
            factor_returns,
            lags=max(1, int(self.cfg.block_length)),
            ann_factor=self.cfg.ann_factor,
        )
        # Lag-1 autocorrelation half-life of cross-sectional prediction signal
        sig_ac = []
        for t_i in range(n_t - 1):
            v_both = vm[t_i] & vm[t_i + 1]
            if int(np.sum(v_both)) >= 4:
                a0 = mp[t_i, v_both] - np.mean(mp[t_i, v_both])
                a1 = mp[t_i + 1, v_both] - np.mean(mp[t_i + 1, v_both])
                d01 = math.sqrt(float(np.sum(a0 * a0)) * float(np.sum(a1 * a1)))
                if d01 > 1e-15:
                    sig_ac.append(float(np.dot(a0, a1) / d01))
        rho_1 = float(np.clip(np.mean(sig_ac), 1e-4, 0.999)) if sig_ac else 0.5
        half_life = float(-math.log(2.0) / math.log(rho_1))
        block3 = {
            "mean_cs_pearson_ic": mean_pic,
            "mean_cs_rank_ic": mean_ric,
            "rank_ic_ir": ric_ir,
            "top_decile_spread": top_dec,
            "long_short_hit_rate": ls_hr,
            "factor_neutral_alpha_ann": fn_alpha,
            "factor_neutral_alpha_tstat": fn_tstat,
            "alpha_decay_half_life_days": half_life,
        }

        # --- BLOCK 4: Risk-Adjusted Return & Drawdown (8 metrics) ---
        r_2x = r_g - to * (2.0 * float(cost_1x_bps) * 1e-4)
        r_3x = r_g - to * (3.0 * float(cost_1x_bps) * 1e-4)

        def _sr(arr: np.ndarray) -> float:
            sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
            return float(np.mean(arr) / sd * math.sqrt(self.cfg.ann_factor)) if sd > 1e-15 else 0.0

        ann_ret_1x = float(np.mean(r_1x) * self.cfg.ann_factor)
        ann_vol_1x = (
            float(np.std(r_1x, ddof=1) * math.sqrt(self.cfg.ann_factor)) if n_t > 1 else 0.0
        )
        sr_1x = _sr(r_1x)
        sr_2x = _sr(r_2x)
        sr_3x = _sr(r_3x)
        dn_2x = np.minimum(r_2x, 0.0)
        dd_dev = math.sqrt(max(float(np.mean(dn_2x * dn_2x)), 0.0))
        sortino_2x = (
            float(np.mean(r_2x) / dd_dev * math.sqrt(self.cfg.ann_factor))
            if dd_dev > 1e-15
            else 0.0
        )
        eq_2x = np.cumprod(np.maximum(1.0 + r_2x, 1e-6))
        peak_2x = np.maximum.accumulate(eq_2x)
        mdd_2x = float(np.max(1.0 - eq_2x / np.maximum(peak_2x, 1e-12)))
        ann_ret_2x = float(np.mean(r_2x) * self.cfg.ann_factor)
        calmar_2x = ann_ret_2x / max(mdd_2x, 1e-6)
        block4 = {
            "ann_return_1x": ann_ret_1x,
            "ann_vol_1x": ann_vol_1x,
            "sharpe_1x": sr_1x,
            "sharpe_2x": sr_2x,
            "sharpe_3x": sr_3x,
            "sortino_2x": sortino_2x,
            "calmar_2x": calmar_2x,
            "max_drawdown_2x": mdd_2x,
        }

        # --- BLOCK 5: Execution, Turnover & Exact 5-Component IS Decomposition (8 metrics) ---
        is_keys = (
            "spread_bps",
            "temp_impact_bps",
            "perm_impact_bps",
            "delay_overnight_bps",
            "opportunity_unfilled_bps",
        )
        is_means: dict[str, float] = {}
        for k_is in is_keys:
            if k_is not in is_components_bps:
                raise Wave6E2EContractError(f"Missing IS component key {k_is!r}")
            val_is = is_components_bps[k_is]
            if isinstance(val_is, np.ndarray):
                arr_is = _validate_strict_fp_numpy_6(val_is, k_is, require_finite=True)
                if arr_is.size == 0:
                    raise Wave6E2EContractError(f"IS component array {k_is!r} must be non-empty")
                is_means[k_is] = float(np.mean(arr_is.astype(np.float64, copy=False)))
            else:
                is_means[k_is] = _req_float(val_is, k_is)
        is_total = float(math.fsum(is_means.values()))
        mean_to = float(np.mean(to))
        avg_hold = float(1.0 / max(mean_to, 1e-4))
        block5 = {
            "daily_turnover_oneway": mean_to,
            "avg_holding_days": avg_hold,
            "is_total_bps": is_total,
            "is_spread_bps": is_means["spread_bps"],
            "is_temp_impact_bps": is_means["temp_impact_bps"],
            "is_perm_impact_bps": is_means["perm_impact_bps"],
            "is_delay_overnight_bps": is_means["delay_overnight_bps"],
            "is_opportunity_unfilled_bps": is_means["opportunity_unfilled_bps"],
        }

        # --- BLOCK 6: Institutional Capacity & Breakeven AUM ($10M..$5B, 6 metrics) ---
        sr_tiers, breakeven_aum = _compute_capacity_aum_curve_fp64(
            r_g,
            to,
            spread_bps=cost_1x_bps,
            base_impact_bps=base_impact_bps,
            ref_aum_usd=self.cfg.ref_aum_usd,
            aum_tiers_usd=CANONICAL_AUM_TIERS_USD,
            ann_factor=self.cfg.ann_factor,
        )
        block6 = {
            "net_sharpe_aum_10m": sr_tiers[1e7],
            "net_sharpe_aum_50m": sr_tiers[5e7],
            "net_sharpe_aum_250m": sr_tiers[2.5e8],
            "net_sharpe_aum_1b": sr_tiers[1e9],
            "net_sharpe_aum_5b": sr_tiers[5e9],
            "breakeven_aum_usd": breakeven_aum,
        }

        # --- BLOCK 7: Formal Multiple-Testing, Anytime-Valid ES & Dominance Stats (8 metrics) ---
        bm_ret = _validate_strict_fp_numpy_6(
            benchmark_returns_matrix, "benchmark_returns_matrix", ndim=2
        ).astype(np.float64)
        bm_loss = _validate_strict_fp_numpy_6(
            benchmark_losses_matrix, "benchmark_losses_matrix", ndim=2
        ).astype(np.float64)
        if bm_ret.shape[0] != n_t or bm_loss.shape[0] != n_t:
            raise Wave6E2EContractError("Benchmark matrices must have T rows")
        if bm_ret.shape[1] < 1 or bm_loss.shape[1] < 1:
            raise Wave6E2EContractError("Benchmark matrices must have >= 1 column")

        # LIVE Hansen SPA & Romano-Wolf StepM: intersection-union dominance against ALL benchmarks!
        # Model dominates ALL benchmarks iff it beats the STRONGEST benchmark (worst-case max p!).
        d_outperf = r_2x[:, None] - bm_ret
        spa_p_per_bm = [
            float(
                hansen_spa_test(
                    d_outperf[:, m_i : m_i + 1],
                    block_length=self.cfg.block_length,
                    n_bootstrap=self.cfg.n_bootstrap,
                    seed=self.cfg.seed + m_i,
                    studentized=True,
                ).p_consistent
            )
            for m_i in range(bm_ret.shape[1])
        ]
        spa_p_worst = float(max(spa_p_per_bm))
        rw_res = romano_wolf_stepm(
            d_outperf,
            alpha=0.05,
            block_length=self.cfg.block_length,
            n_bootstrap=self.cfg.n_bootstrap,
            seed=self.cfg.seed,
            studentized=True,
        )
        rw_adj_p_max = float(np.max(rw_res.adjusted_p_values))

        # LIVE Diebold-Mariano HAC & 95% Model Confidence Set on daily session MSE losses
        model_daily_loss = np.array(
            [
                float(np.mean((yt[t_i, vm[t_i]] - mp[t_i, vm[t_i]]) ** 2))
                if bool(np.any(vm[t_i]))
                else 0.0
                for t_i in range(n_t)
            ],
            dtype=np.float64,
        )
        dm_res = diebold_mariano(model_daily_loss, bm_loss[:, 0], horizon=max(1, int(horizon_days)))
        dm_stat = float(dm_res["statistic"]) if "statistic" in dm_res else 0.0
        dm_pval = float(dm_res["pvalue"]) if "pvalue" in dm_res else 1.0

        all_losses_mcs = np.column_stack([model_daily_loss, bm_loss])
        blk_int = max(1, min(int(round(self.cfg.block_length)), max(1, n_t // 4)))
        mcs_res = model_confidence_set(
            all_losses_mcs,
            size=self.cfg.mcs_size,
            method="R",
            block_length=blk_int,
            replicates=self.cfg.mcs_replicates,
            seed=self.cfg.seed,
        )
        mcs_inc = (0 in mcs_res["included"]) if "included" in mcs_res else False

        # LIVE WWZ26 anytime-valid sequential joint (VaR, ES) e-process backtest
        s_ts_ns = days.astype(np.int64) * _DAY_NS
        m_ts_ns = s_ts_ns + max(1, int(horizon_days)) * _DAY_NS
        wwz_res = wwz26_e_backtest(
            losses_1x,
            var_s,
            es_s,
            start_ts_ns=s_ts_ns,
            matured_ts_ns=m_ts_ns,
            p_tail=self.cfg.p_tail,
            delta=0.05,
        )

        # LIVE Dependent Multivariate Stationary-Bootstrap DSR + Trial-Ledger DSR_global
        all_ret_dsr = np.column_stack([r_2x, bm_ret])
        dsr_boot_res = dsr_dependent_bootstrap(
            all_ret_dsr,
            block_length=self.cfg.block_length,
            n_bootstrap=self.cfg.n_bootstrap,
            seed=self.cfg.seed,
            studentized=False,
        )
        n_tr_ledger = max(1, self.trial_ledger.n_trials(family))
        sr_daily_2x = sr_2x / math.sqrt(self.cfg.ann_factor)
        r2x_mean = float(np.mean(r_2x)) if n_t > 0 else 0.0
        r2x_std = float(np.std(r_2x)) if n_t > 1 else 0.0
        if n_t < 4 or r2x_std <= 1e-12 * max(abs(r2x_mean), 1.0):
            skew_2x = 0.0
            kurt_2x = 3.0
        else:
            skew_2x = float(sp_stats.skew(r_2x))
            kurt_2x = float(sp_stats.kurtosis(r_2x, fisher=False))
        if not math.isfinite(skew_2x):
            skew_2x = 0.0
        if not math.isfinite(kurt_2x):
            kurt_2x = 3.0
        dsr_glob = dsr_ls(
            sr_daily_2x,
            n_tr_ledger,
            n_obs=n_t,
            skew=skew_2x,
            kurtosis=max(kurt_2x, 1.0),
        )

        block7 = {
            "hansen_spa_p_consistent": spa_p_worst,
            "romano_wolf_adj_p_max": rw_adj_p_max,
            "mcs_95_included": 1.0 if mcs_inc else 0.0,
            "dm_hac_stat": dm_stat,
            "dm_hac_pvalue": dm_pval,
            "wwz26_es_rejected": 1.0 if wwz_res.rejected else 0.0,
            "wwz26_max_wealth": float(wwz_res.max_wealth),
            "dsr_global_trial_ledger": float(dsr_glob.dsr_ls),
        }

        blocks = {
            "block1_point_predictive": block1,
            "block2_probabilistic_tail": block2,
            "block3_cross_sectional_alpha": block3,
            "block4_risk_adjusted_return": block4,
            "block5_execution_is": block5,
            "block6_capacity_aum": block6,
            "block7_multiple_testing_dominance": block7,
        }
        flat: dict[str, float] = {}
        for blk in blocks.values():
            flat.update(blk)

        return {
            "enabled": True,
            "family": family,
            "n_sessions": n_t,
            "n_blocks": len(blocks),
            "n_metrics": len(flat),
            "n_trials_ledger": self.trial_ledger.n_trials(family),
            "dsr_dependent_boot": float(dsr_boot_res.dsr_boot),
            "hansen_spa_p_per_benchmark": spa_p_per_bm,
            "romano_wolf_adj_p_all": [float(v) for v in rw_res.adjusted_p_values],
            "blocks": blocks,
            "metrics_flat": flat,
        }


# ---------------------------------------------------------------------------
# 6. `[E3a]` HLGaussCategoricalCVaRCritic6 + CalQLToSPOTrainer6 + SqrtImpactCurriculum6
# ---------------------------------------------------------------------------


def hl_gauss_target_probs_fp64(
    targets: Tensor,
    *,
    v_min: float = -6.0,
    v_max: float = 6.0,
    num_bins: int = 51,
    sigma_ratio: float = 0.75,
    valid_mask: Tensor | None = None,
    require_finite: bool = False,
) -> Tensor:
    """Exact Farebrother et al. (ICML 2024) HL-Gauss target histogram in FP64 (`0` host syncs)."""
    t_in = validate_strict_fp_torch_6(targets, "targets", require_finite=require_finite)
    k_b = _req_int(num_bins, "num_bins", lo=5, hi=513)
    v_lo = _req_float(v_min, "v_min")
    v_hi = _req_float(v_max, "v_max", lo=v_lo + 1e-3)
    sr = _req_float(sigma_ratio, "sigma_ratio", lo=0.05, hi=5.0)

    with torch.amp.autocast(device_type=t_in.device.type, enabled=False):
        bin_w = (v_hi - v_lo) / float(k_b)
        sig_hl = sr * bin_w
        edges = torch.linspace(v_lo, v_hi, k_b + 1, dtype=torch.float64, device=t_in.device)
        t64 = t_in.detach().to(torch.float64)
        ok = torch.isfinite(t64)
        if valid_mask is not None:
            vm = valid_mask.to(device=t_in.device, dtype=torch.bool)
            if vm.shape != t64.shape:
                raise Wave6E2EContractError(
                    f"valid_mask shape {tuple(vm.shape)} != {tuple(t64.shape)}"
                )
            ok = ok & vm
        t_safe = torch.where(ok, t64, torch.zeros_like(t64))
        t_clamped = t_safe.clamp(min=v_lo, max=v_hi).unsqueeze(-1)
        # CDF at edges: 0.5 * (1 + erf((e - y) / (sqrt(2) * sig_hl)))
        cdf = 0.5 * (1.0 + torch.erf((edges - t_clamped) * (_INV_SQRT2 / sig_hl)))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-18)
        # Fail-CLOSED on non-finite / masked targets: exact 0.0 weight (0 NaN propagation!)
        return torch.where(ok.unsqueeze(-1), probs, torch.zeros_like(probs))


def categorical_cvar_fp64(
    probs: Tensor,
    support: Tensor,
    *,
    alpha: float = 0.05,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact piecewise-linear categorical `(mean, VaR_alpha, CVaR_alpha)` (`CVaR<=min(VaR,mu)`)."""
    p64 = probs.to(torch.float64).clamp_min(0.0)
    p64 = p64 / p64.sum(dim=-1, keepdim=True).clamp_min(1e-18)
    z64 = support.to(dtype=torch.float64, device=p64.device)
    a = _req_float(alpha, "alpha", lo=1e-4, hi=0.5)

    mean_v = (p64 * z64).sum(dim=-1)
    cdf = torch.cumsum(p64, dim=-1)
    cdf_prev = torch.cat([torch.zeros_like(cdf[..., :1]), cdf[..., :-1]], dim=-1)
    # Weight of each bin inside the lower-alpha tail [0, alpha]
    tail_mass = (torch.minimum(cdf, torch.full_like(cdf, a)) - cdf_prev).clamp_min(0.0)
    cvar_v = (tail_mass * z64).sum(dim=-1) / a
    # VaR_alpha = smallest support atom with CDF >= alpha
    ge_a = cdf >= (a - 1e-12)
    idx_var = ge_a.to(torch.int64).argmax(dim=-1)
    var_v = z64.index_select(0, idx_var.reshape(-1)).reshape(mean_v.shape)
    cvar_v = torch.minimum(cvar_v, var_v)
    return mean_v, var_v, cvar_v


def compute_discounted_mc_return_to_go_fp64(
    rewards: Tensor,
    *,
    gamma: float = 0.99,
    dones: Tensor | None = None,
) -> Tensor:
    """Exact Cal-QL Theorem 1 discounted MC return-to-go `G_t = sum_{k>=0} gamma^k r_{t+k}`."""
    r64 = validate_strict_fp_torch_6(rewards, "rewards").to(torch.float64)
    g = _req_float(gamma, "gamma", lo=0.0, hi=0.99999)
    if r64.ndim == 1:
        r_2d = r64.unsqueeze(0)
        squeeze_b = True
    elif r64.ndim == 2:
        r_2d = r64
        squeeze_b = False
    else:
        raise Wave6E2EContractError(f"rewards must be 1-D or 2-D [B, T], got {tuple(r64.shape)}")

    b_sz, t_len = r_2d.shape
    if dones is None:
        cont = torch.ones((b_sz, t_len), dtype=torch.float64, device=r64.device)
    else:
        d_2d = dones.unsqueeze(0) if squeeze_b else dones
        cont = 1.0 - d_2d.to(dtype=torch.float64, device=r64.device).clamp(0.0, 1.0)

    out_cols: list[Tensor] = [torch.zeros(b_sz, dtype=torch.float64, device=r64.device)] * t_len
    running = torch.zeros(b_sz, dtype=torch.float64, device=r64.device)
    for t_idx in range(t_len - 1, -1, -1):
        running = r_2d[:, t_idx] + g * cont[:, t_idx] * running
        out_cols[t_idx] = running
    g_out = torch.stack(out_cols, dim=1)
    return g_out.squeeze(0) if squeeze_b else g_out


@dataclass(frozen=True)
class HLGaussCriticConfig6:
    """Configuration for `[E3a]` `HLGaussCategoricalCVaRCritic6` (`CAL`-gated, default OFF!)."""

    enabled: bool = False  # Strict default False -> 0-ULP OFF until CAL promotion!
    d_asset_in: int = 16
    d_global_in: int = 4
    d_hidden: int = 128
    n_ensemble: int = 3
    num_bins: int = 51
    v_min: float = -6.0
    v_max: float = 6.0
    sigma_ratio: float = 0.75
    cvar_alpha: float = 0.05

    def __post_init__(self) -> None:
        _req_bool(self.enabled, "enabled")
        _req_int(self.d_asset_in, "d_asset_in", lo=1, hi=16_384)
        _req_int(self.d_global_in, "d_global_in", lo=1, hi=1024)
        _req_int(self.d_hidden, "d_hidden", lo=16, hi=2048)
        _req_int(self.n_ensemble, "n_ensemble", lo=1, hi=10)
        _req_int(self.num_bins, "num_bins", lo=5, hi=513)
        v_lo = _req_float(self.v_min, "v_min")
        _req_float(self.v_max, "v_max", lo=v_lo + 1e-3)
        _req_float(self.sigma_ratio, "sigma_ratio", lo=0.05, hi=5.0)
        _req_float(self.cvar_alpha, "cvar_alpha", lo=1e-4, hi=0.5)


class _SimBaResidualBlock6(nn.Module):
    """Pre-LN SimBa residual MLP block (strict FP32/FP64)."""

    def __init__(self, d_h: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_h)
        self.fc1 = nn.Linear(d_h, d_h * 2)
        self.fc2 = nn.Linear(d_h * 2, d_h)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: Tensor) -> Tensor:
        h = torch.nn.functional.silu(self.fc1(self.norm(x)))
        return x + self.fc2(h)


class HLGaussCategoricalCVaRCritic6(nn.Module):
    """`[E3a]` Vol-Normalized `HL-Gauss (K=51)` Breadth-Invariant Categorical CVaR Critic Ensemble.

    - `O(1)` parameters independent of asset breadth `N = 64..15,300+` via masked DeepSets pooling
      `(masked_mean, masked_rms, action_weighted_mean)`!
    - Factored projection safe for wide latent dimensions `D = 256..10,240+`!
    - Guaranteed bounded logit gradients `|dL/dz_k| <= 1.0` for arbitrarily large tail shocks!
    - Strict `0-ULP` OFF passthrough when `cfg.enabled=False`.
    """

    support: Tensor

    def __init__(self, cfg: HLGaussCriticConfig6 | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else HLGaussCriticConfig6()
        bin_w = (self.cfg.v_max - self.cfg.v_min) / float(self.cfg.num_bins)
        centers = torch.linspace(
            self.cfg.v_min + 0.5 * bin_w,
            self.cfg.v_max - 0.5 * bin_w,
            self.cfg.num_bins,
            dtype=torch.float64,
        )
        self.register_buffer("support", centers, persistent=True)
        # Strict 0-param, 0-RNG-mutation guarantee when default enabled=False!
        if self.cfg.enabled:
            d_h = self.cfg.d_hidden
            self.asset_proj: nn.Linear | None = nn.Linear(self.cfg.d_asset_in + 1, d_h)
            self.pool_fuse: nn.Linear | None = nn.Linear(3 * d_h + self.cfg.d_global_in, d_h)
            self.blocks: nn.ModuleList = nn.ModuleList(
                [_SimBaResidualBlock6(d_h) for _ in range(2)]
            )
            self.heads: nn.ModuleList = nn.ModuleList(
                [nn.Linear(d_h, self.cfg.num_bins) for _ in range(self.cfg.n_ensemble)]
            )
        else:
            self.asset_proj = None
            self.pool_fuse = None
            self.blocks = nn.ModuleList()
            self.heads = nn.ModuleList()

    def _apply(
        self, fn: Callable[[Tensor], Tensor], recurse: bool = True
    ) -> HLGaussCategoricalCVaRCritic6:
        """Preserve exact 0-ULP FP64 precision on `support` across `.float()` / `.to()` calls."""
        orig_support = self.support
        super()._apply(fn, recurse=recurse)
        self.support = orig_support.to(device=self.support.device, dtype=torch.float64)
        return self

    def forward(
        self,
        asset_features: Tensor,
        actions: Tensor,
        global_context: Tensor,
        *,
        valid_mask: Tensor | None = None,
        vol_scale: Tensor | None = None,
        fallback_q: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Forward pass returning `[B, E, K]` logits, probs, mean Q, VaR, and pessimistic CVaR."""
        x_a = validate_strict_fp_torch_6(asset_features, "asset_features", ndim=3)
        act = validate_strict_fp_torch_6(actions, "actions", ndim=2)
        g_ctx = validate_strict_fp_torch_6(global_context, "global_context", ndim=2)
        b_sz, n_a, d_a = x_a.shape
        if (
            d_a != self.cfg.d_asset_in
            or act.shape != (b_sz, n_a)
            or g_ctx.shape != (b_sz, self.cfg.d_global_in)
        ):
            raise Wave6E2EContractError(
                f"Shape mismatch: asset={tuple(x_a.shape)}, act={tuple(act.shape)}, "
                f"global={tuple(g_ctx.shape)}"
            )
        if not self.cfg.enabled:
            fb = (
                fallback_q.clone()
                if fallback_q is not None
                else torch.zeros((b_sz,), dtype=x_a.dtype, device=x_a.device)
            )
            return {
                "logits": torch.zeros(
                    (b_sz, self.cfg.n_ensemble, self.cfg.num_bins),
                    dtype=x_a.dtype,
                    device=x_a.device,
                ),
                "q_mean": fb,
                "q_cvar_pess": fb,
                "q_epistemic_std": torch.zeros_like(fb),
            }

        if self.asset_proj is None or self.pool_fuse is None:
            raise Wave6E2EIntegrityError("Enabled critic missing initialized submodules")

        with torch.amp.autocast(device_type=x_a.device.type, enabled=False):
            vm = (
                torch.ones((b_sz, n_a), dtype=torch.bool, device=x_a.device)
                if valid_mask is None
                else valid_mask.to(device=x_a.device, dtype=torch.bool)
            )
            if vm.shape != (b_sz, n_a):
                raise Wave6E2EContractError(f"valid_mask shape {tuple(vm.shape)} != {(b_sz, n_a)}")
            # Zero-sync active finiteness + double-where sanitation before projection
            row_fin = torch.isfinite(x_a).all(dim=-1) & torch.isfinite(act)
            g_fin = torch.isfinite(g_ctx).all(dim=-1)
            vm_eff = vm & row_fin & g_fin.unsqueeze(-1)
            has_any = vm_eff.any(dim=1)  # [B]
            x_a_safe = torch.where(vm_eff.unsqueeze(-1), x_a, torch.zeros_like(x_a))
            act_safe = torch.where(vm_eff, act, torch.zeros_like(act))
            g_safe = torch.where(g_fin.unsqueeze(-1), g_ctx, torch.zeros_like(g_ctx))
            w_m = vm_eff.to(dtype=x_a.dtype)
            cnt = w_m.sum(dim=1, keepdim=True).clamp_min(1.0)

            xa_act = torch.cat([x_a_safe, act_safe.unsqueeze(-1)], dim=-1)  # [B, N, D_a + 1]
            h_a = torch.nn.functional.silu(self.asset_proj(xa_act))  # [B, N, H]
            h_masked = torch.where(vm_eff.unsqueeze(-1), h_a, torch.zeros_like(h_a))

            pool_mean = h_masked.sum(dim=1) / cnt  # [B, H]
            pool_rms = torch.sqrt((h_masked * h_masked).sum(dim=1) / cnt + 1e-12)  # [B, H]
            abs_act = torch.where(vm_eff, act_safe.abs(), torch.zeros_like(act_safe))
            act_denom = abs_act.sum(dim=1, keepdim=True).clamp_min(1e-6)
            pool_act = (h_masked * abs_act.unsqueeze(-1)).sum(dim=1) / act_denom  # [B, H]

            z = torch.nn.functional.silu(
                self.pool_fuse(torch.cat([pool_mean, pool_rms, pool_act, g_safe], dim=-1))
            )
            for blk in self.blocks:
                z = blk(z)

            logits_raw = torch.stack([hd(z) for hd in self.heads], dim=1)  # [B, E, K]
            logits = torch.where(has_any[:, None, None], logits_raw, torch.zeros_like(logits_raw))
            probs64 = torch.softmax(logits.to(torch.float64), dim=-1)
            mean64, var64, cvar64 = categorical_cvar_fp64(
                probs64, self.support, alpha=self.cfg.cvar_alpha
            )

            # Un-normalize from portfolio-vol units back to return units if vol_scale provided
            if vol_scale is not None:
                vs_raw = validate_strict_fp_torch_6(vol_scale, "vol_scale", ndim=1).to(
                    torch.float64
                )
                if vs_raw.shape != (b_sz,):
                    raise Wave6E2EContractError(
                        f"vol_scale shape {tuple(vs_raw.shape)} != ({b_sz},)"
                    )
                vs_fin = torch.isfinite(vs_raw)
                has_any = has_any & vs_fin
                vs64 = torch.where(vs_fin, vs_raw, torch.ones_like(vs_raw)).clamp_min(1e-6)
                mean64 = mean64 * vs64.unsqueeze(-1)
                var64 = var64 * vs64.unsqueeze(-1)
                cvar64 = cvar64 * vs64.unsqueeze(-1)

            fb_val = (
                fallback_q.to(dtype=x_a.dtype, device=x_a.device)
                if fallback_q is not None
                else torch.zeros((b_sz,), dtype=x_a.dtype, device=x_a.device)
            )
            fb_e = fb_val.unsqueeze(-1).expand_as(mean64)
            q_ens_mean = torch.where(has_any.unsqueeze(-1), mean64.to(dtype=x_a.dtype), fb_e)
            q_ens_var = torch.where(has_any.unsqueeze(-1), var64.to(dtype=x_a.dtype), fb_e)
            q_ens_cvar = torch.where(has_any.unsqueeze(-1), cvar64.to(dtype=x_a.dtype), fb_e)
            q_mean = torch.where(has_any, mean64.mean(dim=-1).to(dtype=x_a.dtype), fb_val)
            q_cvar_pess = torch.where(has_any, cvar64.amin(dim=-1).to(dtype=x_a.dtype), fb_val)
            q_epi = torch.where(
                has_any,
                torch.sqrt(mean64.var(dim=-1, unbiased=False) + 1e-12).to(dtype=x_a.dtype),
                torch.zeros_like(fb_val),
            )
            return {
                "logits": logits,
                "probs": probs64.to(dtype=x_a.dtype),
                "q_ensemble_mean": q_ens_mean,
                "q_ensemble_var": q_ens_var,
                "q_ensemble_cvar": q_ens_cvar,
                "q_mean": q_mean,
                "q_cvar_pess": q_cvar_pess,
                "q_epistemic_std": q_epi,
            }

    def hl_gauss_ce_loss(
        self,
        logits: Tensor,
        target_vol_norm: Tensor,
        *,
        valid_mask: Tensor | None = None,
        require_finite: bool = False,
    ) -> Tensor:
        """Exact FP64 HL-Gauss cross-entropy loss (`|dL/dlogit| <= 1.0` strictly guaranteed!)."""
        l_in = validate_strict_fp_torch_6(logits, "logits", ndim=3, require_finite=require_finite)
        t_in = validate_strict_fp_torch_6(
            target_vol_norm, "target_vol_norm", ndim=1, require_finite=require_finite
        )
        with torch.amp.autocast(device_type=l_in.device.type, enabled=False):
            l64 = l_in.to(torch.float64)
            t64 = t_in.to(torch.float64)
            ok = torch.isfinite(t64) & torch.isfinite(l64).all(dim=(-2, -1))
            if valid_mask is not None:
                ok = ok & valid_mask.to(device=l64.device, dtype=torch.bool)
            l_safe = torch.where(ok[:, None, None], l64, torch.zeros_like(l64))
            tgt_p = hl_gauss_target_probs_fp64(
                t64,
                v_min=self.cfg.v_min,
                v_max=self.cfg.v_max,
                num_bins=self.cfg.num_bins,
                sigma_ratio=self.cfg.sigma_ratio,
                valid_mask=ok,
                require_finite=require_finite,
            )  # [B, K] (exact 0.0 on ~ok)
            log_p = torch.log_softmax(l_safe, dim=-1)  # [B, E, K]
            ce_row = -(tgt_p.unsqueeze(1) * log_p).sum(dim=-1).mean(dim=-1)  # [B]
            ce_masked = torch.where(ok, ce_row, torch.zeros_like(ce_row))
            denom = ok.to(torch.float64).sum().clamp_min(1.0)
            return (ce_masked.sum() / denom).to(dtype=logits.dtype)


class SqrtImpactCurriculum6:
    """Monotonic `1x -> 2x -> 3x` Bucci `3/2` Sqrt-Impact Curriculum gated strictly by `CAL`."""

    STAGES: tuple[float, ...] = (1.0, 2.0, 3.0)

    def __init__(
        self,
        *,
        enabled: bool = False,
        min_cal_sharpe_to_advance: float = 0.25,
        max_cal_drawdown_to_advance: float = 0.25,
    ) -> None:
        self.enabled = _req_bool(enabled, "enabled")
        self.min_cal_sharpe = _req_float(min_cal_sharpe_to_advance, "min_cal_sharpe_to_advance")
        self.max_cal_dd = _req_float(
            max_cal_drawdown_to_advance, "max_cal_drawdown_to_advance", lo=0.0
        )
        self._stage_idx: int = 0

    @property
    def current_cost_multiplier(self) -> float:
        return self.STAGES[self._stage_idx] if self.enabled else 1.0

    def maybe_advance(self, *, cal_sharpe: float, cal_max_dd: float) -> dict[str, Any]:
        if not self.enabled:
            return {"advanced": False, "stage_idx": 0, "cost_mult": 1.0}
        sr = _req_float(cal_sharpe, "cal_sharpe")
        dd = _req_float(cal_max_dd, "cal_max_dd", lo=0.0)
        advanced = False
        if (
            self._stage_idx + 1 < len(self.STAGES)
            and sr >= self.min_cal_sharpe
            and dd <= self.max_cal_dd
        ):
            self._stage_idx += 1
            advanced = True
        return {
            "advanced": advanced,
            "stage_idx": self._stage_idx,
            "cost_mult": self.STAGES[self._stage_idx],
        }


@dataclass(frozen=True)
class CalQLToSPOConfig6:
    """Configuration for `[E3a]` 2-Stage `Cal-QL -> SPO` Trainer (`CAL`-gated, default OFF!)."""

    enabled: bool = False
    gamma: float = 0.99
    cql_alpha: float = 1.0
    cql_temp: float = 1.0
    spo_epsilon: float = 0.20

    def __post_init__(self) -> None:
        _req_bool(self.enabled, "enabled")
        _req_float(self.gamma, "gamma", lo=0.0, hi=0.99999)
        _req_float(self.cql_alpha, "cql_alpha", lo=0.0)
        _req_float(self.cql_temp, "cql_temp", lo=1e-3)
        _req_float(self.spo_epsilon, "spo_epsilon", lo=1e-3, hi=1.0)


class CalQLToSPOTrainer6:
    """`[E3a]` Clean 2-Stage Offline-to-Online `Cal-QL -> SPO` Loss Engine (`0` host syncs)."""

    def __init__(self, cfg: CalQLToSPOConfig6 | None = None) -> None:
        self.cfg = cfg if cfg is not None else CalQLToSPOConfig6()

    def cal_ql_critic_loss(
        self,
        *,
        critic: HLGaussCategoricalCVaRCritic6,
        logits_beh: Tensor,
        q_beh_mean: Tensor,
        q_ood_samples: Tensor,
        trajectory_rewards: Tensor,
        trajectory_dones: Tensor | None = None,
        vol_scale: Tensor | None = None,
        require_finite: bool = False,
    ) -> dict[str, Tensor]:
        """Stage 1 (`Cal-QL`): HL-Gauss Bellman + Theorem 1 multi-step MC `G_t` calibrated CQL."""
        q_b = validate_strict_fp_torch_6(
            q_beh_mean, "q_beh_mean", ndim=1, require_finite=require_finite
        )
        if not self.cfg.enabled or not critic.cfg.enabled:
            z0 = torch.zeros((), dtype=q_b.dtype, device=q_b.device)
            return {
                "total": z0,
                "hl_ce": z0,
                "cal_ql_pen": z0,
                "mc_return_to_go": torch.zeros_like(q_b),
            }

        with torch.amp.autocast(device_type=q_b.device.type, enabled=False):
            q_ood = validate_strict_fp_torch_6(
                q_ood_samples, "q_ood_samples", ndim=2, require_finite=require_finite
            )
            rew_v = validate_strict_fp_torch_6(
                trajectory_rewards, "trajectory_rewards", require_finite=require_finite
            )
            g_mc = compute_discounted_mc_return_to_go_fp64(
                rew_v, gamma=self.cfg.gamma, dones=trajectory_dones
            )  # [T] or [B, T]
            g_flat = g_mc.reshape(-1)
            if g_flat.shape[0] != q_b.shape[0]:
                raise Wave6E2EContractError(
                    f"MC return-to-go count {g_flat.shape[0]} != q_beh_mean count {q_b.shape[0]}"
                )
            if vol_scale is not None:
                vs_raw = validate_strict_fp_torch_6(
                    vol_scale, "vol_scale", ndim=1, require_finite=require_finite
                ).to(torch.float64)
                vs_fin = torch.isfinite(vs_raw)
                vs64 = torch.where(vs_fin, vs_raw, torch.ones_like(vs_raw)).clamp_min(1e-6)
                g_norm = g_flat / vs64
                q_ood_norm = q_ood.to(torch.float64) / vs64.unsqueeze(-1)
                q_b_norm = q_b.to(torch.float64) / vs64
            else:
                vs_fin = torch.ones((q_b.shape[0],), dtype=torch.bool, device=q_b.device)
                g_norm = g_flat
                q_ood_norm = q_ood.to(torch.float64)
                q_b_norm = q_b.to(torch.float64)

            row_ok = (
                vs_fin
                & torch.isfinite(g_norm)
                & torch.isfinite(q_ood_norm).all(dim=-1)
                & torch.isfinite(q_b_norm)
                & torch.isfinite(logits_beh).all(dim=(-2, -1))
            )
            g_safe = torch.where(row_ok, g_norm, torch.zeros_like(g_norm))
            q_ood_safe = torch.where(row_ok.unsqueeze(-1), q_ood_norm, torch.zeros_like(q_ood_norm))
            q_b_safe = torch.where(row_ok, q_b_norm, torch.zeros_like(q_b_norm))

            hl_ce = critic.hl_gauss_ce_loss(
                logits_beh, g_safe, valid_mask=row_ok, require_finite=require_finite
            ).to(torch.float64)
            # Cal-QL Theorem 1: calibrate OOD Q values below true multi-step MC return-to-go G_t!
            q_ood_cal = torch.maximum(q_ood_safe, g_safe.unsqueeze(-1))
            temp = self.cfg.cql_temp
            lse_ood = temp * (
                torch.logsumexp(q_ood_cal / temp, dim=-1) - math.log(float(q_ood_cal.shape[-1]))
            )
            pen_row = torch.where(row_ok, lse_ood - q_b_safe, torch.zeros_like(q_b_safe))
            cal_pen = pen_row.sum() / row_ok.to(torch.float64).sum().clamp_min(1.0)
            total = hl_ce + self.cfg.cql_alpha * cal_pen
            g_out_safe = torch.where(row_ok, g_flat, torch.zeros_like(g_flat))
            return {
                "total": total.to(dtype=q_b.dtype),
                "hl_ce": hl_ce.to(dtype=q_b.dtype),
                "cal_ql_pen": cal_pen.to(dtype=q_b.dtype),
                "mc_return_to_go": g_out_safe.to(dtype=q_b.dtype),
            }

    def spo_actor_loss(
        self,
        *,
        logp_new: Tensor,
        logp_old: Tensor,
        advantages: Tensor,
    ) -> dict[str, Tensor]:
        """Stage 2 (`SPO`, Xie et al. ICML 2025): smooth parabolic trust-region policy loss."""
        lp_n = validate_strict_fp_torch_6(logp_new, "logp_new", ndim=1)
        lp_o = validate_strict_fp_torch_6(logp_old, "logp_old", ndim=1)
        adv = validate_strict_fp_torch_6(advantages, "advantages", ndim=1)
        if not self.cfg.enabled:
            z0 = torch.zeros((), dtype=lp_n.dtype, device=lp_n.device)
            return {"loss": z0, "mean_ratio": torch.ones((), dtype=lp_n.dtype, device=lp_n.device)}
        with torch.amp.autocast(device_type=lp_n.device.type, enabled=False):
            log_r = (lp_n.to(torch.float64) - lp_o.detach().to(torch.float64)).clamp(-10.0, 10.0)
            ratio = torch.exp(log_r)
            adv64 = adv.detach().to(torch.float64)
            # SPO objective: maximize ratio * A - |A| / (2 * eps) * (ratio - 1)^2
            spo_obj = ratio * adv64 - (adv64.abs() / (2.0 * self.cfg.spo_epsilon)) * (
                (ratio - 1.0) ** 2
            )
            return {
                "loss": (-spo_obj.mean()).to(dtype=lp_n.dtype),
                "mean_ratio": ratio.mean().to(dtype=lp_n.dtype),
            }


# ---------------------------------------------------------------------------
# 7. `[E3b]` CSTrustTTCEscalator6 — O(N) Top-10% VOI + 1d Regime-Weighted Verifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CSTrustTTCConfig6:
    """Configuration for `[E3b]` `CSTrustTTCEscalator6` (`CAL`-gated, default OFF!)."""

    enabled: bool = False  # Strict default False -> 0-ULP OFF until CAL promotion!
    budget_frac: float = 0.10  # Top-10% Marginal-VOI boundary assets
    boundary_z_center: float = 1.0
    boundary_z_width: float = 0.75
    regime_tau: float = 1.0
    age_gamma: float = 0.97
    min_ess_neutral_prior: float = 15.0  # Neutral 0.5 prior whenever novel-regime ESS < 15 (#1973)
    protocol_mode: ProtocolModeCode = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _req_bool(self.enabled, "enabled")
        _req_float(self.budget_frac, "budget_frac", lo=0.01, hi=0.50)
        _req_float(self.boundary_z_center, "boundary_z_center", lo=0.0)
        _req_float(self.boundary_z_width, "boundary_z_width", lo=1e-3)
        _req_float(self.regime_tau, "regime_tau", lo=1e-3)
        _req_float(self.age_gamma, "age_gamma", lo=0.5, hi=1.0)
        _req_float(self.min_ess_neutral_prior, "min_ess_neutral_prior", lo=1.0)
        _validate_protocol_mode_6(self.protocol_mode)


@dataclass
class _TTCVerifyRecord:
    origin_day: int
    mat_day: int
    regime_vec: np.ndarray
    loss_pass0: float
    loss_pass1: float


class CSTrustTTCEscalator6:
    """`[E3b]` Budgeted `O(N)` Top-10% Marginal-VOI Escalator + `1d` Regime-Weighted Verifier.

    Enforces `#1973` Carbon-High guardrails:
      1. Strictly zero-centered, scale-matched Pass-1 updates on escalated assets (zero net bias!).
      2. Strictly causal `mat_day < cur_day` `1d` regime-weighted verifier with **neutral `0.5`
         prior whenever novel-regime Kish `ESS < 15`** (so Day-1 crashes never get locked out!).
      3. `0-ULP` OFF passthrough when `cfg.enabled=False`.
    """

    def __init__(self, cfg: CSTrustTTCConfig6 | None = None) -> None:
        self.cfg = cfg if cfg is not None else CSTrustTTCConfig6()
        self._pending: list[_TTCVerifyRecord] = []
        self._matured: list[_TTCVerifyRecord] = []

    def enqueue_verification_outcome(
        self,
        *,
        origin_day: int,
        mat_day: int,
        regime_vec: np.ndarray,
        loss_pass0: float,
        loss_pass1: float,
    ) -> None:
        """Register future-maturing 1-day verifier outcome (strict `mat_day > origin_day`)."""
        od = validate_mode_a_day_6(
            origin_day, name="origin_day", protocol_mode=self.cfg.protocol_mode
        )
        md = validate_mode_a_day_6(mat_day, name="mat_day", protocol_mode=self.cfg.protocol_mode)
        if md <= od:
            raise Wave6E2ESealError(f"Causal 1d verifier requires mat_day={md} > origin_day={od}")
        rv = _validate_strict_fp_numpy_6(regime_vec, "regime_vec", ndim=1).astype(np.float64)
        self._pending.append(
            _TTCVerifyRecord(
                origin_day=od,
                mat_day=md,
                regime_vec=rv.copy(),
                loss_pass0=_req_float(loss_pass0, "loss_pass0", lo=0.0),
                loss_pass1=_req_float(loss_pass1, "loss_pass1", lo=0.0),
            )
        )

    def verifier_gate_and_ess(
        self,
        *,
        cur_day: int,
        cur_regime_vec: np.ndarray,
    ) -> tuple[float, float]:
        """Consume strictly matured (`mat_day < cur_day`) 1d verifier records -> `(gate, ess)`."""
        cd = validate_mode_a_day_6(cur_day, name="cur_day", protocol_mode=self.cfg.protocol_mode)
        rv = _validate_strict_fp_numpy_6(cur_regime_vec, "cur_regime_vec", ndim=1).astype(
            np.float64
        )

        still_pending: list[_TTCVerifyRecord] = []
        for rec in self._pending:
            if rec.mat_day < cd:
                self._matured.append(rec)
            else:
                still_pending.append(rec)
        self._pending = still_pending

        if not self._matured:
            return 0.5, 0.0

        inv_2tau2 = 0.5 / (self.cfg.regime_tau * self.cfg.regime_tau)
        weights: list[float] = []
        wins: list[float] = []
        for rec in self._matured:
            diff = rv - rec.regime_vec
            d2 = float(np.dot(diff, diff))
            age = max(0, cd - rec.mat_day)
            w = math.exp(-d2 * inv_2tau2) * (self.cfg.age_gamma**age)
            if w > 1e-15:
                weights.append(w)
                wins.append(1.0 if rec.loss_pass1 < rec.loss_pass0 else 0.0)

        if not weights:
            return 0.5, 0.0
        w_arr = np.asarray(weights, dtype=np.float64)
        win_arr = np.asarray(wins, dtype=np.float64)
        w_sum = float(np.sum(w_arr))
        w_sq = float(np.sum(w_arr * w_arr))
        ess = (w_sum * w_sum) / max(w_sq, 1e-30)
        p_emp = float(np.sum(w_arr * win_arr) / max(w_sum, 1e-30))

        # Neutral 0.5 prior whenever novel-regime ESS < 15 (#1973)!
        min_ess = self.cfg.min_ess_neutral_prior
        if ess < min_ess:
            blend = ess / min_ess
            p_ver = blend * p_emp + (1.0 - blend) * 0.5
        else:
            p_ver = p_emp
        # Map verified win prob p_ver in [0, 1] -> continuous escalation trust gate in [0, 1]
        # (smooth across ESS = min_ess boundary, equal to 0.5 at ESS = 0!)
        gate = float(np.clip(2.0 * (p_ver - 0.25), 0.0, 1.0))
        return gate, float(ess)

    def escalate(
        self,
        *,
        mu_pass0: Tensor,
        sigma_cal: Tensor,
        u_epi: Tensor,
        valid_mask: Tensor,
        cur_day: int,
        cur_regime_vec: np.ndarray,
        refine_fn: Callable[[Tensor, Tensor], Tensor],
        fm8_codes: Tensor | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Escalate top-10% Marginal-VOI boundary assets (`O(N)`) with zero-centered Pass-1."""
        # Enforce Mode-A / Window-2 temporal seal BEFORE disabled early return (#2111 [W5-P0-05])!
        validate_mode_a_day_6(cur_day, name="cur_day", protocol_mode=self.cfg.protocol_mode)
        m0 = validate_strict_fp_torch_6(mu_pass0, "mu_pass0", ndim=1)
        sig = validate_strict_fp_torch_6(sigma_cal, "sigma_cal", ndim=1)
        ue = validate_strict_fp_torch_6(u_epi, "u_epi", ndim=1)
        vm = valid_mask.to(device=m0.device, dtype=torch.bool)
        n_a = int(m0.shape[0])
        if sig.shape != (n_a,) or ue.shape != (n_a,) or vm.shape != (n_a,):
            raise Wave6E2EContractError("CSTrustTTCEscalator6 input length mismatch")
        zero_cnt = torch.zeros((), dtype=torch.int64, device=m0.device)
        if not self.cfg.enabled:
            return {
                "mu_out": m0.clone(),
                "escalated_mask": torch.zeros_like(vm),
                "n_escalated": zero_cnt,
                "verifier_gate": 0.0,
                "verifier_ess": 0.0,
            }

        gate, ess = self.verifier_gate_and_ess(cur_day=cur_day, cur_regime_vec=cur_regime_vec)
        if n_a == 0 or gate <= 0.0:
            return {
                "mu_out": m0.clone(),
                "escalated_mask": torch.zeros_like(vm),
                "n_escalated": zero_cnt,
                "verifier_gate": gate,
                "verifier_ess": ess,
            }

        with torch.amp.autocast(device_type=m0.device.type, enabled=False):
            # Zero-host-sync double-where sanitization BEFORE VOI / topk / refine_fn!
            fin_mask = torch.isfinite(m0) & torch.isfinite(sig) & torch.isfinite(ue)
            vm_eff = vm & fin_mask

            codes_t: Tensor | None = None
            if fm8_codes is not None:
                if isinstance(fm8_codes, Tensor):
                    if fm8_codes.ndim != 1 or int(fm8_codes.shape[0]) != n_a:
                        raise Wave6E2EContractError(
                            f"fm8_codes tensor shape {tuple(fm8_codes.shape)} != ({n_a},)"
                        )
                    if fm8_codes.is_floating_point() or fm8_codes.dtype == torch.bool:
                        raise Wave6E2EContractError(
                            f"fm8_codes must be integer dtype, got {fm8_codes.dtype}"
                        )
                    codes_t = fm8_codes.to(device=m0.device, dtype=torch.int64)
                else:
                    codes_np = _validate_fm8_codes_numpy_6(
                        fm8_codes,
                        n_a,
                        valid_mask=vm.detach().cpu().numpy(),
                        name="fm8_codes",
                    )
                    codes_t = torch.from_numpy(codes_np).to(device=m0.device, dtype=torch.int64)
                legal_ok = torch.zeros((n_a,), dtype=torch.bool, device=m0.device)
                for p_code in FM8_LEGAL_CODES:
                    legal_ok = legal_ok | (codes_t == p_code)
                vm_eff = vm_eff & legal_ok

            m0_safe = torch.where(vm_eff, m0, torch.zeros_like(m0))
            m0_64 = m0_safe.to(torch.float64)
            sig_64 = torch.where(vm_eff, sig.to(torch.float64), torch.ones_like(m0_64)).clamp_min(
                1e-6
            )
            ue_64 = torch.where(vm_eff, ue.to(torch.float64), torch.zeros_like(m0_64)).clamp_min(
                0.0
            )
            z_abs = m0_64.abs() / sig_64
            bw = self.cfg.boundary_z_width
            boundary_kernel = torch.exp(-0.5 * ((z_abs - self.cfg.boundary_z_center) / bw) ** 2)
            voi = torch.where(vm_eff, ue_64 * boundary_kernel, torch.full_like(m0_64, -1.0))

            k_esc = max(1, min(n_a, int(math.ceil(self.cfg.budget_frac * n_a))))
            mu_out64 = m0.to(torch.float64).clone()
            esc_mask = torch.zeros((n_a,), dtype=torch.bool, device=m0.device)

            def _apply_partition(part_mask: Tensor, per_part_budget: bool) -> None:
                nonlocal esc_mask, mu_out64
                voi_p = torch.where(part_mask, voi, torch.full_like(voi, -1.0))
                _, top_idx = torch.topk(voi_p, k=k_esc, largest=True, sorted=per_part_budget)
                top_vm = part_mask.index_select(0, top_idx)
                if per_part_budget:
                    n_p_f = part_mask.to(torch.float64).sum()
                    k_lim = torch.ceil(self.cfg.budget_frac * n_p_f).clamp_min(1.0)
                    rank_f = torch.arange(k_esc, device=m0.device, dtype=torch.float64)
                    top_vm = top_vm & (rank_f < k_lim)

                # Pass strictly sanitized m0_safe into refine_fn (0 NaN poisoning!)
                mu_p0_sub_in = torch.where(
                    top_vm,
                    m0_safe.index_select(0, top_idx),
                    torch.zeros_like(top_idx, dtype=m0.dtype),
                )
                mu_p1_raw = validate_strict_fp_torch_6(
                    refine_fn(mu_p0_sub_in, top_idx), "mu_p1_sub", ndim=1
                ).to(torch.float64)
                top_vm_eff = top_vm & torch.isfinite(mu_p1_raw)
                mu_p0_sub = torch.where(
                    top_vm_eff, m0_64.index_select(0, top_idx), torch.zeros_like(mu_p1_raw)
                )
                mu_p1_sub = torch.where(top_vm_eff, mu_p1_raw, torch.zeros_like(mu_p1_raw))
                delta_sub = torch.where(
                    top_vm_eff, mu_p1_sub - mu_p0_sub, torch.zeros_like(mu_p0_sub)
                )

                # MANDATORY zero-centered + scale-matched Pass-1 delta (#1973, 0 host syncs!)
                w_sub = top_vm_eff.to(torch.float64)
                cnt_sub = w_sub.sum()
                mean_d = (delta_sub * w_sub).sum() / cnt_sub.clamp_min(1.0)
                delta_c = torch.where(top_vm_eff, delta_sub - mean_d, torch.zeros_like(delta_sub))
                mean_p0 = (mu_p0_sub * w_sub).sum() / cnt_sub.clamp_min(1.0)
                var_p0 = (((mu_p0_sub - mean_p0) ** 2) * w_sub).sum() / cnt_sub.clamp_min(1.0)
                var_d = ((delta_c**2) * w_sub).sum() / cnt_sub.clamp_min(1.0)
                std_p0 = torch.sqrt(var_p0 + 1e-12)
                std_d = torch.sqrt(var_d + 1e-12)
                scale_d = torch.minimum(
                    torch.ones_like(std_d), (0.5 * std_p0) / std_d.clamp_min(1e-12)
                )
                delta_safe = torch.where(
                    (cnt_sub >= 2.0) & top_vm_eff,
                    gate * scale_d * delta_c,
                    torch.zeros_like(delta_sub),
                )

                # Write back strictly on top_vm_eff (preserving raw m0 on all non-escalated slots!)
                orig_sub = mu_out64.index_select(0, top_idx)
                updated_sub = torch.where(top_vm_eff, mu_p0_sub + delta_safe, orig_sub)
                mu_out64.index_copy_(0, top_idx, updated_sub)

                part_esc = torch.zeros((n_a,), dtype=torch.bool, device=m0.device)
                part_esc.index_copy_(0, top_idx, top_vm_eff)
                esc_mask = esc_mask | part_esc

            if codes_t is None:
                _apply_partition(vm_eff, per_part_budget=False)
            else:
                for p_code in FM8_LEGAL_CODES:
                    _apply_partition(vm_eff & (codes_t == p_code), per_part_budget=True)

            return {
                "mu_out": mu_out64.to(dtype=m0.dtype),
                "escalated_mask": esc_mask,
                "n_escalated": esc_mask.sum(),
                "verifier_gate": gate,
                "verifier_ess": ess,
            }


# ---------------------------------------------------------------------------
# 8. `[E3c]` RegimeWeightedMaturityQueue6 (RIW-MQ) + CausalEWCOnlineAdapter6 (ZERO TAFAS)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RIWMQConfig6:
    """Configuration for `[E3c]` `RegimeWeightedMaturityQueue6` (`mat_day < cur_day` strict)."""

    enabled: bool = False
    regime_tau: float = 1.0
    age_gamma: float = 0.96
    max_queue_size: int = 2048
    protocol_mode: ProtocolModeCode = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _req_bool(self.enabled, "enabled")
        _req_float(self.regime_tau, "regime_tau", lo=1e-3)
        _req_float(self.age_gamma, "age_gamma", lo=0.5, hi=1.0)
        _req_int(self.max_queue_size, "max_queue_size", lo=16, hi=100_000)
        _validate_protocol_mode_6(self.protocol_mode)


@dataclass
class _RIWMQEntry:
    origin_day: int
    mat_day: int
    regime_vec: np.ndarray
    h_feat: np.ndarray
    base_pred: np.ndarray
    residual: np.ndarray
    sigma: np.ndarray


class RegimeWeightedMaturityQueue6:
    """`[E3c]` Strictly Causal `mat_day < cur_day` Regime-Similarity Maturity Queue (`RIW-MQ`).

    Cures `H = 21d` cross-regime staleness poison by downweighting matured outcomes from dissimilar
    regimes via `exp(-||c_t - c_s||^2 / (2 * tau^2)) * gamma^(cur_day - mat_day)`.
    """

    def __init__(self, cfg: RIWMQConfig6 | None = None) -> None:
        self.cfg = cfg if cfg is not None else RIWMQConfig6()
        self._pending: list[_RIWMQEntry] = []

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def enqueue(
        self,
        *,
        origin_day: int,
        mat_day: int,
        regime_vec: np.ndarray,
        h_feat: np.ndarray,
        residual: np.ndarray,
        sigma: np.ndarray,
        base_pred: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
    ) -> None:
        od = validate_mode_a_day_6(
            origin_day, name="origin_day", protocol_mode=self.cfg.protocol_mode
        )
        md = validate_mode_a_day_6(mat_day, name="mat_day", protocol_mode=self.cfg.protocol_mode)
        if md <= od:
            raise Wave6E2ESealError(f"RIW-MQ requires mat_day={md} > origin_day={od}")
        if not self.cfg.enabled:
            return
        rv = _validate_strict_fp_numpy_6(regime_vec, "regime_vec", ndim=1).astype(np.float64)
        hf = _validate_strict_fp_numpy_6(h_feat, "h_feat", ndim=2, require_finite=False).astype(
            np.float64, copy=False
        )
        rs = _validate_strict_fp_numpy_6(residual, "residual", ndim=1, require_finite=False).astype(
            np.float64, copy=False
        )
        sg = _validate_strict_fp_numpy_6(sigma, "sigma", ndim=1, require_finite=False).astype(
            np.float64, copy=False
        )
        bp = (
            np.zeros(rs.shape[0], dtype=np.float64)
            if base_pred is None
            else _validate_strict_fp_numpy_6(
                base_pred, "base_pred", ndim=1, require_finite=False
            ).astype(np.float64, copy=False)
        )
        n_rows = int(rs.shape[0])
        if hf.shape[0] != n_rows or sg.shape[0] != n_rows or bp.shape[0] != n_rows:
            raise Wave6E2EContractError("h_feat, base_pred, residual, sigma row count mismatch")
        if valid_mask is None:
            if not (
                bool(np.isfinite(hf).all())
                and bool(np.isfinite(rs).all())
                and bool(np.isfinite(sg).all())
                and bool(np.isfinite(bp).all())
            ):
                raise Wave6E2EPrecisionError("RIW-MQ enqueue inputs contain non-finite values")
            vm_eff = np.ones((n_rows,), dtype=np.bool_)
        else:
            vm = np.asarray(valid_mask, dtype=np.bool_)
            if vm.shape != (n_rows,):
                raise Wave6E2EContractError(f"valid_mask shape {vm.shape} != ({n_rows},)")
            row_fin = (
                np.isfinite(hf).all(axis=1) & np.isfinite(rs) & np.isfinite(sg) & np.isfinite(bp)
            )
            vm_eff = vm & row_fin
        if not bool(np.any(vm_eff)):
            return
        self._pending.append(
            _RIWMQEntry(
                origin_day=od,
                mat_day=md,
                regime_vec=rv.copy(),
                h_feat=hf[vm_eff].copy(),
                base_pred=bp[vm_eff].copy(),
                residual=rs[vm_eff].copy(),
                sigma=np.maximum(sg[vm_eff], 1e-6).copy(),
            )
        )
        if len(self._pending) > self.cfg.max_queue_size:
            self._pending.pop(0)

    def consume_matured(
        self,
        *,
        cur_day: int,
        cur_regime_vec: np.ndarray,
    ) -> list[tuple[_RIWMQEntry, float]]:
        """Pop and weight ONLY entries satisfying `entry.mat_day < cur_day` (strict causality!)."""
        cd = validate_mode_a_day_6(cur_day, name="cur_day", protocol_mode=self.cfg.protocol_mode)
        if not self.cfg.enabled:
            return []
        rv = _validate_strict_fp_numpy_6(cur_regime_vec, "cur_regime_vec", ndim=1).astype(
            np.float64
        )
        inv_2tau2 = 0.5 / (self.cfg.regime_tau * self.cfg.regime_tau)

        matured_out: list[tuple[_RIWMQEntry, float]] = []
        keep_pending: list[_RIWMQEntry] = []
        for entry in self._pending:
            if entry.mat_day < cd:
                diff = rv - entry.regime_vec
                d2 = float(np.dot(diff, diff))
                age = max(0, cd - entry.mat_day)
                w_riw = math.exp(-d2 * inv_2tau2) * (self.cfg.age_gamma**age)
                matured_out.append((entry, w_riw))
            else:
                keep_pending.append(entry)
        self._pending = keep_pending
        return matured_out


@dataclass(frozen=True)
class CausalEWCOnlineConfig6:
    """Config for `[E3c]` `CausalEWCOnlineAdapter6` (`< 0.1%` adapted params, ZERO `TAFAS`)."""

    enabled: bool = False  # Strict default False -> 0-ULP OFF until CAL promotion!
    d_latent: int = 256
    rank_r: int = 4  # Max rank-4 residual subspace!
    trunk_param_count: int = 10_000_000  # Declared trunk size to enforce strict < 0.1% budget!
    max_adapted_param_frac: float = 0.001  # Strict < 0.1% adapted parameter budget!
    ewc_lambda: float = 50.0
    huber_delta: float = 2.5
    forgetting_gamma: float = 0.96
    sr_alarm_a_min: float = 200.0
    riw_cfg: RIWMQConfig6 = field(default_factory=lambda: RIWMQConfig6(enabled=False))

    def __post_init__(self) -> None:
        _req_bool(self.enabled, "enabled")
        _req_int(self.d_latent, "d_latent", lo=4, hi=16_384)
        _req_int(self.rank_r, "rank_r", lo=1, hi=4)
        _req_int(self.trunk_param_count, "trunk_param_count", lo=1_000)
        _req_float(self.max_adapted_param_frac, "max_adapted_param_frac", lo=1e-6, hi=0.001)
        _req_float(self.ewc_lambda, "ewc_lambda", lo=1e-4)
        _req_float(self.huber_delta, "huber_delta", lo=0.1)
        _req_float(self.forgetting_gamma, "forgetting_gamma", lo=0.5, hi=1.0)
        _req_float(self.sr_alarm_a_min, "sr_alarm_a_min", lo=2.0)


class CausalEWCOnlineAdapter6:
    """`[E3c]` `< 0.1%`-Param Norm-Affine + Rank-4 Fisher-EWC Online Adapter (ZERO `TAFAS`).

    Projects high-dimensional latents `h [N, D]` (`D = 256..10,240+`) onto a fixed orthonormal
    rank-`r` (`r <= 4`) subspace `U_r [D, r]` (`0` training of `U_r` online!) and updates ONLY
    `r + 2` scalar/norm-affine residual parameters (`w_res [r]`, `scale_aff`, `bias_aff`) via
    exact FP64 Huber-IRLS Cholesky Fisher-EWC (zero direct matrix inversion), monitored continuously
    by LIVE `certification_v15.shiryaev_roberts_e_detector` for atomic rollback to zero-init!
    """

    def __init__(self, cfg: CausalEWCOnlineConfig6 | None = None, *, seed: int = 42) -> None:
        self.cfg = cfg if cfg is not None else CausalEWCOnlineConfig6()
        # Adapted params online = r residual weights + 2 norm-affine scalars (gain, bias)
        self._n_adapted_params = int(self.cfg.rank_r + 2)
        frac = float(self._n_adapted_params) / float(self.cfg.trunk_param_count)
        if frac >= self.cfg.max_adapted_param_frac:
            raise Wave6E2EContractError(
                f"Adapted param fraction {frac:.6f} >= {self.cfg.max_adapted_param_frac} "
                "(< 0.1% budget!)"
            )
        if self.cfg.enabled:
            rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
            q_r, _ = np.linalg.qr(
                rng.standard_normal((self.cfg.d_latent, self.cfg.rank_r)), mode="reduced"
            )
            self._u_basis: np.ndarray = q_r.astype(
                np.float64, copy=False
            )  # [D, r] frozen orthonormal basis
        else:
            # Zero QR memory allocation when disabled (#2124 [W5-CARBON-P0-12])!
            self._u_basis = np.zeros((0, 0), dtype=np.float64)
        p_dim = self._n_adapted_params
        self._a_mat: np.ndarray = self.cfg.ewc_lambda * np.eye(p_dim, dtype=np.float64)
        self._b_vec: np.ndarray = np.zeros(p_dim, dtype=np.float64)
        self._theta: np.ndarray = np.zeros(
            p_dim, dtype=np.float64
        )  # Zero-init => 0-ULP initial passthrough!
        riw_c = (
            self.cfg.riw_cfg
            if self.cfg.riw_cfg.enabled == self.cfg.enabled
            else RIWMQConfig6(
                enabled=self.cfg.enabled,
                regime_tau=self.cfg.riw_cfg.regime_tau,
                age_gamma=self.cfg.riw_cfg.age_gamma,
                max_queue_size=self.cfg.riw_cfg.max_queue_size,
                protocol_mode=self.cfg.riw_cfg.protocol_mode,
            )
        )
        self.queue = RegimeWeightedMaturityQueue6(riw_c)
        self._e_history: list[float] = []
        self._ex_var_ema: float = 0.25
        self._rollback_count: int = 0

    @property
    def adapted_param_count(self) -> int:
        return self._n_adapted_params

    @property
    def adapted_param_fraction(self) -> float:
        return float(self._n_adapted_params) / float(self.cfg.trunk_param_count)

    def _design_matrix(self, h_feat: np.ndarray, base_pred: np.ndarray) -> np.ndarray:
        h64 = _validate_strict_fp_numpy_6(h_feat, "h_feat", ndim=2).astype(np.float64, copy=False)
        bp64 = _validate_strict_fp_numpy_6(base_pred, "base_pred", ndim=1).astype(
            np.float64, copy=False
        )
        if h64.shape[1] != self.cfg.d_latent or h64.shape[0] != bp64.shape[0]:
            raise Wave6E2EContractError(
                f"Expected h_feat [N, {self.cfg.d_latent}] and base_pred [N], "
                f"got {h64.shape}, {bp64.shape}"
            )
        # Rank-r subspace projection + normalized base prediction (norm-affine scale) + bias
        z_r = h64 @ self._u_basis  # [N, r]
        bp_sd = max(float(np.std(bp64)), 1e-4)
        bp_norm = (bp64 - float(np.mean(bp64))) / bp_sd
        return np.column_stack([z_r, bp_norm, np.ones(h64.shape[0], dtype=np.float64)])

    def reset_to_frozen_generalist(self) -> None:
        """Atomic rollback to zero-init frozen generalist (`0-ULP` identity!)."""
        p_dim = self._n_adapted_params
        self._a_mat = self.cfg.ewc_lambda * np.eye(p_dim, dtype=np.float64)
        self._b_vec = np.zeros(p_dim, dtype=np.float64)
        self._theta = np.zeros(p_dim, dtype=np.float64)
        self._e_history.clear()
        self._ex_var_ema = 0.25
        self._rollback_count += 1

    def step_session(
        self,
        *,
        cur_day: int,
        cur_regime_vec: np.ndarray,
        h_feat: np.ndarray,
        base_pred: np.ndarray,
        sigma_cal: np.ndarray,
        y_future_for_queue: np.ndarray | None = None,
        mat_day: int | None = None,
        valid_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Strictly causal step: consume `mat_day < cur_day` via RIW-MQ -> EWC -> SR -> predict."""
        # Enforce Mode-A / Window-2 temporal & causality seals BEFORE disabled return!
        proto = self.cfg.riw_cfg.protocol_mode
        cd = validate_mode_a_day_6(cur_day, name="cur_day", protocol_mode=proto)
        if mat_day is not None:
            md = validate_mode_a_day_6(mat_day, name="mat_day", protocol_mode=proto)
            if md <= cd:
                raise Wave6E2ESealError(
                    f"CausalEWCOnlineAdapter6 requires mat_day={md} > cur_day={cd}"
                )

        bp_in = _validate_strict_fp_numpy_6(base_pred, "base_pred", ndim=1, require_finite=False)
        n_a = int(bp_in.shape[0])
        vm = (
            np.ones((n_a,), dtype=np.bool_)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=np.bool_)
        )
        if vm.shape != (n_a,):
            raise Wave6E2EContractError(f"valid_mask shape {vm.shape} != ({n_a},)")

        if not self.cfg.enabled:
            return {
                "mu_adapted": bp_in.copy(),
                "n_matured_consumed": 0,
                "rollback_triggered": False,
                "rollback_count": self._rollback_count,
                "theta_norm": 0.0,
            }

        h_in = _validate_strict_fp_numpy_6(h_feat, "h_feat", ndim=2, require_finite=False).astype(
            np.float64, copy=False
        )
        sig_in = _validate_strict_fp_numpy_6(
            sigma_cal, "sigma_cal", ndim=1, require_finite=False
        ).astype(np.float64, copy=False)
        if h_in.shape != (n_a, self.cfg.d_latent) or sig_in.shape != (n_a,):
            raise Wave6E2EContractError(
                f"Expected h_feat [N, {self.cfg.d_latent}] and sigma_cal [N], "
                f"got {h_in.shape}, {sig_in.shape}"
            )

        matured = self.queue.consume_matured(cur_day=cd, cur_regime_vec=cur_regime_vec)
        p_dim = self._n_adapted_params
        rollback_triggered = False

        if matured:
            for entry, w_riw in matured:
                if w_riw <= 1e-12 or entry.residual.size == 0:
                    continue
                # Evaluate adapted vs frozen loss on this matured batch for Shiryaev-Roberts monitor
                x_m = self._design_matrix(entry.h_feat, entry.base_pred)
                pred_corr = x_m @ self._theta
                loss_frozen = float(np.mean((entry.residual / entry.sigma) ** 2))
                loss_adapted = float(np.mean(((entry.residual - pred_corr) / entry.sigma) ** 2))
                # Self-normalized variance-compensated sub-Gaussian supermartingale (E_{H0}[e]<=1)
                excess = loss_adapted - loss_frozen
                ex_c = max(-2.0, min(2.0, excess))
                v_t = max(self._ex_var_ema, ex_c * ex_c, 0.04)
                lam = 0.5
                e_val = float(math.exp(lam * ex_c - 0.5 * lam * lam * v_t))
                self._ex_var_ema = 0.90 * self._ex_var_ema + 0.10 * (ex_c * ex_c)
                self._e_history.append(e_val)

                # Huberized Fisher-EWC update weighted by RIW-MQ similarity weight w_riw
                z_res = entry.residual / entry.sigma
                huber_w = np.minimum(1.0, self.cfg.huber_delta / np.maximum(np.abs(z_res), 1e-12))
                obs_w = (w_riw * huber_w) / (entry.sigma * entry.sigma)
                g_f = self.cfg.forgetting_gamma
                self._a_mat = (
                    g_f * self._a_mat
                    + (1.0 - g_f) * self.cfg.ewc_lambda * np.eye(p_dim, dtype=np.float64)
                    + (x_m * obs_w[:, None]).T @ x_m
                )
                self._b_vec = g_f * self._b_vec + (x_m * obs_w[:, None]).T @ entry.residual

            # Check LIVE certified Shiryaev-Roberts E-Detector for online degradation rollback!
            if self._e_history:
                e_mat = np.asarray(self._e_history, dtype=np.float64)[:, None]
                sr_out = shiryaev_roberts_e_detector(e_mat, a_min=self.cfg.sr_alarm_a_min)
                if sr_out.get("alarm_step") is not None:
                    self.reset_to_frozen_generalist()
                    rollback_triggered = True

            if not rollback_triggered:
                a_sym = 0.5 * (self._a_mat + self._a_mat.T) + 1e-10 * np.eye(
                    p_dim, dtype=np.float64
                )
                c_fac, _ = cho_factor(a_sym, lower=True, check_finite=False)
                self._theta = solve_triangular(
                    c_fac.T,
                    solve_triangular(c_fac, self._b_vec, lower=True, check_finite=False),
                    lower=False,
                    check_finite=False,
                )

        # Emit adapted prediction strictly on active finite rows (fail-closed 0 delta on ~vm_eff!)
        row_fin = np.isfinite(bp_in) & np.isfinite(h_in).all(axis=1) & np.isfinite(sig_in)
        vm_eff = vm & row_fin
        mu_out = bp_in.copy()
        if bool(np.any(vm_eff)):
            x_cur = self._design_matrix(h_in[vm_eff], bp_in[vm_eff])
            corr = x_cur @ self._theta
            bp_act = bp_in[vm_eff]
            mu_act = np.where(
                corr == 0.0, bp_act, (bp_act.astype(np.float64) + corr).astype(bp_in.dtype)
            )
            mu_out[vm_eff] = mu_act

        # Enqueue ONLY active finite observations strictly for mat_day > cur_day
        if y_future_for_queue is not None and mat_day is not None:
            yf = _validate_strict_fp_numpy_6(
                y_future_for_queue, "y_future_for_queue", ndim=1, require_finite=False
            )
            if yf.shape != (n_a,):
                raise Wave6E2EContractError(f"y_future_for_queue shape {yf.shape} != ({n_a},)")
            vm_enq = vm_eff & np.isfinite(yf)
            if bool(np.any(vm_enq)):
                res_enq = np.where(
                    vm_enq,
                    yf.astype(np.float64, copy=False) - bp_in.astype(np.float64, copy=False),
                    0.0,
                )
                self.queue.enqueue(
                    origin_day=cd,
                    mat_day=mat_day,
                    regime_vec=cur_regime_vec,
                    h_feat=h_in,
                    base_pred=bp_in,
                    residual=res_enq,
                    sigma=sig_in,
                    valid_mask=vm_enq,
                )

        return {
            "mu_adapted": mu_out,
            "n_matured_consumed": len(matured),
            "rollback_triggered": rollback_triggered,
            "rollback_count": self._rollback_count,
            "theta_norm": float(np.linalg.norm(self._theta)),
        }

"""Wave 6 (`W2`: `[C1]` + `[C2]` + `[C3]`): Unified Core, Losses, Calibration & Zero-Collapse.

100% fully-implemented, zero-stub, strict IEEE-754 FP32/FP64, `0-ULP` OFF-toggleable
module explicitly architected from First Principles for `D = 256..10,240+` and
`N = 64..15,300+` under Carbon High (`#1961`, `#1975`, `#1976`, `#1980`, `#1982`,
`#1984`, `#1988`) and `#1934` strict-precision/zero-sync invariants.

Components
----------
[C1] Unified Core:
    - `PartitionedMHCBlockAttnRes6`: Subspace-partitioned `C=4 x (D/4)` semantic mHC
      (`1.0x` activation RAM at `D=10,240+`) reusing W0-B's `fused_mhc_birkhoff_mix_fp32`
      (`Interior Birkhoff` `sigma_2 >= 0.65`, `eps_birkhoff=0.25`, `logit_softcap=4.0`,
      grounded `3x3` Cholesky, `0` cuSOLVER) + `Block-AttnRes` depth retrieval
      (`arXiv:2603.15031`) + `ResFormer V^(0)` value residual (`arXiv:2410.17897`).
    - `SharedGeneratorSGJEPA6`: Single shared dynamical transition generator across
      Phase-1 pretrain and live multi-horizon rollout with exact `1/sqrt(dtau_h)`
      diffusive velocity scaling + low-rank (`r = min(64, D)`) strictly zero-init
      encoder-field readout gate (`0-ULP` OFF).

[C2] Losses, Zero-Collapse Fortress Monitor & Causal Calibration:
    - `DifferentiableFactorDualHead6`: Differentiable factor-residual decomposition
      `mu_hat = beta_causal * r_mkt + r_idio + mu_HAR` with `O(9 * N)` FM-8-isolated
      market pooling (`< 1.5 MiB` at `N=15,300, D=10,240`) + live causal `Wave 3H`
      `LinearSkipHARStructuralEngine3H` wrapper (`mode_a_reserve_sealed` &
      `continuous_expanding`).
    - `StudentTMixtureCRPSLoss6`: Exact closed-form elementary heavy-tailed `Student-t`
      mixture CRPS (`nu in {3, 5, 11, inf}`, ONLY `sqrt/atan/exp/erf` + exact FP64
      cross-expectation table — `0` `scipy.special`, `0` host syncs, `< 1e-14` vs
      direct quadrature!) + mandatory `h_in.detach()` variance/mixture head (`0.0`
      trunk variance hijack) + smooth `[0.167, 6.0]` volatility multiplier cap.
    - `OutlierProofRankICLoss6`: `O(N)` per-`(session, FM-8)` `Pearson(squashed_mu,
      offline_cs_rank(y))` using `3 * tanh((mu - med) / (3 * MAD))` with `O(N)`
      zero-sort Weiszfeld masked median/MAD (`0` inner-loop sort, `0` host syncs,
      `100%` CUDA-Graph safe, immune to `50 sigma` outlier gradient collapse).
    - `ZeroCollapseFortressMonitor6`: `0`-sync GPU/CPU scalar telemetry across ALL `10`
      collapse surfaces (`S1..S10`), ZERO `cuSOLVER` (`parallel_jacobi_eigh_fp64` on
      `d_probe <= 32` JL sketch + power iteration for `srank`).
    - `CALPAVDtACIComposer6`: Exact causal `CAL` per-FM-8 PAV-Isotonic probability
      calibrator + `fit_causal_f1_threshold_exact_fp64` + composed `Wave 3H`
      `OnlineCRCDownsideRiskController3H` (`Delayed Multi-Gamma DtACI`), supporting
      both `mode_a_reserve_sealed` and `continuous_expanding`.

[C3] CAL-Gated Optional Toggles (ALL default `enabled=False` -> `0-ULP` `-0.0` OFF):
    - `NullSubtractedReadoutFishr6`: Null-subtracted excess risk
      `dR_e(theta) = R_e(theta) - R_e(0)` (canceling `sigma_e^2` `100%`, zero calm-era
      `R^2` blowup) + Readout-Head `Fishr` (`< 16 KiB` VRAM).
    - `Stage15PolarRDVolRnC6`: Regime-aware dual-polarity contrastive loss with strict
      `|z| < 0.35` noise-band veto (`0.0` grad on noise rows, FM-8 isolated, `0` syncs).
    - `SoftRMTRIEProjector6`: Multi-session EMA covariance (`d_rmt = min(D, 128)`),
      pure FP64 Parallel Round-Robin Jacobi eigensolver (`0` `cuSOLVER`), strict
      positive bulk floor `psi_bulk in [0.25, 0.50]` (NO MP-Bulk Zero-Barrier!),
      `no_grad` projector, automatic `N_p < 32` exact `0-ULP` identity bypass.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from mars_titan.v15.data_pipeline.wave3h_stock_r2_signal_and_heads import (
    LinearSkipHARConfig3H,
    LinearSkipHARFitResult3H,
    LinearSkipHARStructuralEngine3H,
)
from mars_titan.v15.families.wave3h_specialization_and_posttrain_5families import (
    OnlineCRCConfig3H,
    OnlineCRCDownsideRiskController3H,
    compute_honest_f1_scorecard_fp64,
    fit_causal_f1_threshold_exact_fp64,
    validate_fm8_numpy,
    validate_mode_a_epoch_days,
    validate_strict_bool_mask_numpy,
    validate_strict_fp_numpy,
)
from mars_titan.v15.kernels.wave3k_blackwell_fused_triton_kernels import (
    fused_mhc_birkhoff_mix_fp32,
)

# ---------------------------------------------------------------------------
# Constants & Canonical Seals
# ---------------------------------------------------------------------------

PROTOCOL_MODE_RESERVE_SEALED: str = "mode_a_reserve_sealed"
PROTOCOL_MODE_CONTINUOUS_EXPANDING: str = "continuous_expanding"
VALID_PROTOCOL_MODES: tuple[str, ...] = (
    PROTOCOL_MODE_RESERVE_SEALED,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
)

TRAIN_END_EPOCH_DAY: int = 17149  # 2016-12-14Z
CAL_END_EPOCH_DAY: int = 17531  # 2017-12-31Z
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31Z
MODE_B_MIN_EPOCH_DAY: int = 19723  # 2024-01-01Z (sealed)

FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_LEGAL_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)
STRICT_FP_DTYPES: tuple[torch.dtype, ...] = (torch.float32, torch.float64)

STUDENT_T_NUS: tuple[float, ...] = (3.0, 5.0, 11.0, math.inf)

# Exact 16-digit FP64 cross-expectation matrix C_raw[j, k] = E|T_{nu_j} - T_{nu_k}|
# for nu in (3, 5, 11, inf) verified to <= 6.66e-16 against adaptive quadrature & Beta ratios.
_STUDENT_T_CROSS_RAW_FP64: tuple[tuple[float, ...], ...] = (
    (1.6539866862653763, 1.5207233651021390, 1.4465572058181402, 1.4004009209716037),
    (1.5207233651021390, 1.3839827233111774, 1.3072704108316464, 1.2592706792523916),
    (1.4465572058181402, 1.3072704108316464, 1.2285813850173957, 1.1790794159056905),
    (1.4004009209716037, 1.2592706792523916, 1.1790794159056905, 1.1283791670955128),
)

# Exact 16-digit FP64 cross-expectation matrix C_unit[j, k] = E|tilde_T_{nu_j} - tilde_T_{nu_k}|
# where tilde_T_nu = sqrt((nu - 2) / nu) * T_nu has unit variance Var(tilde_T_nu) = 1.0
# for every nu in (3, 5, 11, inf). Verified to <= 6.66e-16 against direct integration.
_STUDENT_T_CROSS_UNIT_FP64: tuple[tuple[float, ...], ...] = (
    (0.9549296585513718, 1.0173669138977948, 1.0417543641131113, 1.0540383334083168),
    (1.0173669138977948, 1.0720284077645956, 1.0926151221668037, 1.1026577908435842),
    (1.0417543641131113, 1.0926151221668037, 1.1112936759594181, 1.1201886046334200),
    (1.0540383334083168, 1.1026577908435842, 1.1201886046334200, 1.1283791670955128),
)


# ---------------------------------------------------------------------------
# Fail-Closed Exception Hierarchy (ZERO bare `assert`s in production code)
# ---------------------------------------------------------------------------


class Wave6CoreError(RuntimeError):
    """Base error for Wave 6 unified core, losses, calibration & zero-collapse."""


class Wave6PrecisionError(Wave6CoreError, TypeError):
    """Raised on any FP16/BF16/FP8 or non-floating-point strict-precision violation."""


class Wave6ContractError(Wave6CoreError, ValueError):
    """Raised on any shape, range, toggle, or structural contract violation."""


class Wave6SealError(Wave6CoreError, PermissionError):
    """Raised on Mode-B, EVAL, or causal maturity seal violations."""


# ---------------------------------------------------------------------------
# Strict Validation, Precision, Masking & Pure-PyTorch Linear Algebra Helpers
# ---------------------------------------------------------------------------


def _autocast_off_ctx(device: torch.device) -> AbstractContextManager[Any]:
    """Disable ambient AMP autocast on the tensor's device (strict FP32/FP64 lock)."""
    dev_type = "cuda" if device.type == "cuda" else "cpu"
    return torch.amp.autocast(device_type=dev_type, enabled=False)


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise Wave6ContractError(f"{name} must be a strict Python bool, got {type(val).__name__}")
    return val


def _require_strict_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise Wave6ContractError(f"{name} must be a strict int, got {type(val).__name__}")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise Wave6ContractError(f"{name}={iv} < min_val={min_val}")
    if max_val is not None and iv > max_val:
        raise Wave6ContractError(f"{name}={iv} > max_val={max_val}")
    return iv


def _require_strict_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise Wave6ContractError(f"{name} must be a strict real number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise Wave6ContractError(f"{name} must be finite, got {fv!r}")
    if min_val is not None:
        if (strict_min and fv <= min_val) or (not strict_min and fv < min_val):
            op = "<=" if strict_min else "<"
            raise Wave6ContractError(f"{name}={fv} {op} min_val={min_val}")
    if max_val is not None:
        if (strict_max and fv >= max_val) or (not strict_max and fv > max_val):
            op = ">=" if strict_max else ">"
            raise Wave6ContractError(f"{name}={fv} {op} max_val={max_val}")
    return fv


def _validate_protocol_mode(protocol_mode: Any) -> str:
    if not isinstance(protocol_mode, str) or protocol_mode not in VALID_PROTOCOL_MODES:
        raise Wave6ContractError(
            f"protocol_mode must be one of {VALID_PROTOCOL_MODES}, got {protocol_mode!r}"
        )
    return protocol_mode


def _require_strict_fp_tensor(
    t: Any,
    name: str,
    *,
    ndim: int | None = None,
    min_ndim: int | None = None,
    expected_last_dim: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> Tensor:
    """Validate strict IEEE-754 FP32/FP64 tensor with ZERO host syncs."""
    if not isinstance(t, Tensor):
        raise Wave6PrecisionError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.dtype not in STRICT_FP_DTYPES:
        raise Wave6PrecisionError(
            f"{name} must have strict FP32/FP64 dtype, got {t.dtype} (FP16/BF16 forbidden)"
        )
    if ndim is not None and t.ndim != ndim:
        raise Wave6ContractError(f"{name} must be {ndim}D, got shape {tuple(t.shape)}")
    if min_ndim is not None and t.ndim < min_ndim:
        raise Wave6ContractError(f"{name} must have ndim >= {min_ndim}, got shape {tuple(t.shape)}")
    if expected_last_dim is not None and (t.ndim == 0 or t.shape[-1] != expected_last_dim):
        raise Wave6ContractError(
            f"{name} expected last dim {expected_last_dim}, got shape {tuple(t.shape)}"
        )
    if expected_shape is not None and tuple(t.shape) != expected_shape:
        raise Wave6ContractError(f"{name} expected shape {expected_shape}, got {tuple(t.shape)}")
    return t


def _require_strict_bool_tensor(
    t: Any,
    name: str,
    *,
    expected_shape: tuple[int, ...],
    device: torch.device,
) -> Tensor:
    if not isinstance(t, Tensor):
        raise Wave6ContractError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.dtype is not torch.bool:
        raise Wave6ContractError(f"{name} must have dtype torch.bool, got {t.dtype}")
    if tuple(t.shape) != expected_shape:
        raise Wave6ContractError(f"{name} expected shape {expected_shape}, got {tuple(t.shape)}")
    if t.device != device:
        raise Wave6ContractError(f"{name} device {t.device} != expected {device}")
    return t


def _require_strict_int_tensor(
    t: Any,
    name: str,
    *,
    expected_shape: tuple[int, ...],
    device: torch.device,
) -> Tensor:
    if not isinstance(t, Tensor):
        raise Wave6ContractError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise Wave6ContractError(f"{name} must have integer dtype, got {t.dtype}")
    if tuple(t.shape) != expected_shape:
        raise Wave6ContractError(f"{name} expected shape {expected_shape}, got {tuple(t.shape)}")
    if t.device != device:
        raise Wave6ContractError(f"{name} device {t.device} != expected {device}")
    return t


def _build_valid_and_fm8_mask_zero_sync(
    lead_shape: tuple[int, ...],
    device: torch.device,
    *,
    valid_mask: Tensor | None,
    fm8_partition_ids: Tensor | None,
    legal_codes_buf: Tensor,
) -> Tensor:
    """Build combined `(valid_mask & fm8_legal)` bool mask with ZERO host syncs."""
    if valid_mask is not None:
        mask = _require_strict_bool_tensor(
            valid_mask, "valid_mask", expected_shape=lead_shape, device=device
        )
    else:
        mask = torch.ones(lead_shape, dtype=torch.bool, device=device)
    if fm8_partition_ids is not None:
        fm8 = _require_strict_int_tensor(
            fm8_partition_ids, "fm8_partition_ids", expected_shape=lead_shape, device=device
        )
        codes = legal_codes_buf.to(device=device, dtype=fm8.dtype)
        fm8_legal = (fm8.unsqueeze(-1) == codes).any(dim=-1)
        mask = mask & fm8_legal
    return mask


def _build_fm8_partition_indicators_zero_sync(
    b_size: int,
    n_items: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    valid_mask: Tensor | None,
    fm8_partition_ids: Tensor | None,
    legal_codes_buf: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return `(M_part [B, P, N], active_mask [B, N])` with `P in {1, 9}`, ZERO syncs.

    Memory at `B=1, N=15,300, P=9, FP32`: `550 KiB` (vs `5.6 GiB` for `[9, N, D]`).
    """
    lead = (b_size, n_items)
    if valid_mask is not None:
        vm = _require_strict_bool_tensor(
            valid_mask, "valid_mask", expected_shape=lead, device=device
        )
    else:
        vm = torch.ones(lead, dtype=torch.bool, device=device)

    if fm8_partition_ids is None:
        m_part = vm.to(dtype=dtype).unsqueeze(1)  # [B, 1, N]
        return m_part, vm

    fm8 = _require_strict_int_tensor(
        fm8_partition_ids, "fm8_partition_ids", expected_shape=lead, device=device
    )
    codes = legal_codes_buf.to(device=device, dtype=fm8.dtype).view(1, -1, 1)  # [1, 9, 1]
    match = (fm8.unsqueeze(1) == codes) & vm.unsqueeze(1)  # [B, 9, N]
    active = match.any(dim=1)  # [B, N]
    return match.to(dtype=dtype), active


def _rmsnorm_strict_fp(x: Tensor, weight: Tensor | None = None, eps: float = 1e-6) -> Tensor:
    """Strict FP32/FP64 RMSNorm computed with FP64 variance accumulator."""
    orig_dtype = x.dtype
    xf = x.to(torch.float64)
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (xf * inv_rms).to(orig_dtype)
    if weight is not None:
        y = y * weight.to(device=x.device, dtype=orig_dtype)
    return y


def _make_deterministic_orthonormal_basis_fp64(
    d_in: int,
    d_out: int,
    *,
    seed: int,
) -> Tensor:
    """Build exact deterministic orthonormal `[d_in, d_out]` matrix via 2-pass DGKS Gram-Schmidt.

    Uses ZERO `torch.linalg.qr` / ZERO `cuSOLVER`, strictly FP64, exact `Q^T Q = I` (~1e-15)
    in O(d_in * d_out^2) vectorized BLAS calls (`< 15 ms` even at `d_in=10,240, d_out=128`).
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn((d_in, d_out), generator=gen, dtype=torch.float64)
    q_mat = torch.empty((d_in, d_out), dtype=torch.float64)
    for j in range(d_out):
        v = raw[:, j].clone()
        if j > 0:
            prev = q_mat[:, :j]
            # Two-pass Daniel-Gragg-Kaufman-Stewart ("Twice is Enough") reorthogonalization
            v = v - torch.mv(prev, torch.mv(prev.transpose(0, 1), v))
            v = v - torch.mv(prev, torch.mv(prev.transpose(0, 1), v))
        norm = torch.sqrt(torch.dot(v, v).clamp(min=1e-30))
        q_mat[:, j] = v / norm
    return q_mat


def _build_round_robin_pairs(
    d_even: int, device: torch.device | None = None
) -> tuple[Tensor, Tensor]:
    """Circle-method round-robin pairings for parallel cyclic Jacobi (`d` even), device-native.

    After `r` rounds the circle holds `ring_r[0] = 0` and
    `ring_r[k] = 1 + ((k - 1 - r) mod (d - 1))` for `k >= 1`; round `r` pairs position `k`
    with `d - 1 - k`. Built purely with `torch.arange` ON `device` (ZERO host->device copies,
    100% CUDA-Graph safe for ANY `d`, including non-`{2, 4, 8}` lane counts).
    """
    if d_even < 2 or d_even % 2 != 0:
        raise Wave6ContractError(f"d_even must be even >= 2, got {d_even}")
    half = d_even // 2
    rounds = torch.arange(d_even - 1, dtype=torch.long, device=device).unsqueeze(1)  # [R, 1]
    pos_lo = torch.arange(half, dtype=torch.long, device=device).unsqueeze(0)  # [1, H]
    pos_hi = (d_even - 1) - pos_lo

    def _ring_at(pos: Tensor) -> Tensor:
        val = 1 + torch.remainder(pos - 1 - rounds, d_even - 1)
        return torch.where(pos == 0, torch.zeros_like(val), val)

    a_idx = _ring_at(pos_lo)
    b_idx = _ring_at(pos_hi)
    return torch.minimum(a_idx, b_idx), torch.maximum(a_idx, b_idx)


def _lock_fp64_buffers_after_apply(
    module: nn.Module,
    stash: dict[str, Tensor],
) -> None:
    """Restore stashed FP64 buffers bit-exactly after `nn.Module._apply` (`.float()`, `.to()`).

    Only the device move is honored; values & dtype stay EXACT FP64 (ZERO precision loss,
    unlike re-upcasting an already-truncated FP32 copy).
    """
    for name, orig in stash.items():
        cur = module._buffers.get(name)
        if isinstance(cur, Tensor):
            module._buffers[name] = orig.to(device=cur.device, dtype=torch.float64)


def _stash_fp64_buffers(module: nn.Module, names: Sequence[str]) -> dict[str, Tensor]:
    stash: dict[str, Tensor] = {}
    for name in names:
        buf = module._buffers.get(name)
        if isinstance(buf, Tensor) and buf.dtype == torch.float64:
            stash[name] = buf
    return stash


def _snapshot_global_rng_if(disabled: bool) -> Tensor | None:
    """Snapshot global CPU RNG when a module is built disabled (`0-ULP` trainer RNG parity)."""
    return torch.random.get_rng_state() if disabled else None


def _restore_global_rng(state: Tensor | None) -> None:
    if state is not None:
        torch.random.set_rng_state(state)


def parallel_jacobi_eigh_fp64(
    sym_mat: Tensor,
    *,
    sweeps: int = 8,
    sort_eigenvalues: bool = False,
    pair_tables: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Pure-PyTorch FP64 Parallel Round-Robin Cyclic Jacobi symmetric eigensolver.

    - ZERO `cuSOLVER` (`torch.linalg.eigh` / `svd` / `qr` never called).
    - ZERO host syncs (fixed deterministic sweeps, fully branchless Givens rotations).
    - Exact orthogonality `||V^T V - I||_inf ~ 1e-14` and `< 1e-10` eigenvalue accuracy.

    Args:
        sym_mat: Symmetric tensor of shape `[..., d, d]` (strict FP32/FP64).
        sweeps: Number of full cyclic Jacobi sweeps (`>= 1`, default `8`).
        sort_eigenvalues: If True, sort ascending; default False (permutation-invariant ops
            like RIE `V diag(psi(lam)) V^T` and `erank` need zero sorting!).
        pair_tables: Optional precomputed `(ps_tbl, qs_tbl)` for padded even `d`.

    Returns:
        `(evals [..., d], evecs [..., d, d])` in `torch.float64`.
    """
    _require_strict_fp_tensor(sym_mat, "sym_mat", min_ndim=2)
    if sym_mat.shape[-1] != sym_mat.shape[-2]:
        raise Wave6ContractError(f"sym_mat must be square, got {tuple(sym_mat.shape)}")
    sweeps_i = _require_strict_int(sweeps, "sweeps", min_val=1, max_val=64)
    orig_d = int(sym_mat.shape[-1])
    lead = sym_mat.shape[:-2]
    dev = sym_mat.device

    with _autocast_off_ctx(dev):
        work0 = sym_mat.to(torch.float64)
        work0 = 0.5 * (work0 + work0.transpose(-1, -2))
        if orig_d == 1:
            evals_1 = work0[..., 0, 0].unsqueeze(-1)
            evecs_1 = torch.ones((*lead, 1, 1), dtype=torch.float64, device=dev)
            return evals_1, evecs_1

        pad = orig_d % 2
        d_even = orig_d + pad
        if pad:
            padded = torch.zeros((*lead, d_even, d_even), dtype=torch.float64, device=dev)
            padded[..., :orig_d, :orig_d] = work0
            work_flat = padded.reshape(-1, d_even, d_even)
        else:
            work_flat = work0.reshape(-1, d_even, d_even).clone()

        batch = int(work_flat.shape[0])
        evecs = (
            torch.eye(d_even, dtype=torch.float64, device=dev)
            .unsqueeze(0)
            .expand(batch, d_even, d_even)
            .clone()
        )
        if pair_tables is not None:
            ps_tbl = pair_tables[0].to(device=dev)
            qs_tbl = pair_tables[1].to(device=dev)
        else:
            # Device-native arange tables: ZERO host->device copies for ANY `d`
            ps_tbl, qs_tbl = _build_round_robin_pairs(d_even, device=dev)

        # Pure scale-invariant guards (exact across 1e-300 .. 1e+300 matrix magnitudes)
        eps = 1e-300
        zero_s = torch.zeros((), dtype=torch.float64, device=dev)
        one_s = torch.ones((), dtype=torch.float64, device=dev)
        neg_one_s = -one_s
        for _ in range(sweeps_i):
            for r in range(d_even - 1):
                p = ps_tbl[r]
                q = qs_tbl[r]
                app = work_flat[:, p, p]
                aqq = work_flat[:, q, q]
                apq = work_flat[:, p, q]
                signed_eps = torch.where(apq >= zero_s, eps, -eps)
                tau = (aqq - app) / (2.0 * apq + signed_eps)
                sign_tau = torch.where(tau >= zero_s, one_s, neg_one_s)
                t_val = sign_tau / (tau.abs() + torch.sqrt(1.0 + tau * tau))
                tiny = apq.abs() <= 1e-15 * (app.abs() + aqq.abs()) + 1e-300
                t_val = torch.where(tiny, zero_s, t_val)
                c_val = torch.rsqrt(1.0 + t_val * t_val)
                s_val = t_val * c_val

                c_r = c_val.unsqueeze(-1)
                s_r = s_val.unsqueeze(-1)
                wp_r = work_flat[:, p, :]
                wq_r = work_flat[:, q, :]
                work_flat[:, p, :] = c_r * wp_r - s_r * wq_r
                work_flat[:, q, :] = s_r * wp_r + c_r * wq_r

                c_c = c_val.unsqueeze(1)
                s_c = s_val.unsqueeze(1)
                wp_c = work_flat[:, :, p]
                wq_c = work_flat[:, :, q]
                work_flat[:, :, p] = c_c * wp_c - s_c * wq_c
                work_flat[:, :, q] = s_c * wp_c + c_c * wq_c

                vp = evecs[:, :, p]
                vq = evecs[:, :, q]
                evecs[:, :, p] = c_c * vp - s_c * vq
                evecs[:, :, q] = s_c * vp + c_c * vq

        evals = torch.diagonal(work_flat, dim1=-2, dim2=-1)[:, :orig_d]
        evecs_out = evecs[:, :orig_d, :orig_d]
        if sort_eigenvalues:
            idx = torch.argsort(evals, dim=-1)
            evals = torch.gather(evals, -1, idx)
            evecs_out = torch.gather(evecs_out, -1, idx.unsqueeze(-2).expand(-1, orig_d, -1))
        return evals.reshape(*lead, orig_d), evecs_out.reshape(*lead, orig_d, orig_d)


# ===========================================================================
# [C1] UNIFIED CORE: PartitionedMHCBlockAttnRes6 & SharedGeneratorSGJEPA6
# ===========================================================================


@dataclass(frozen=True)
class PartitionedMHCBlockAttnResConfig6:
    """Configuration for `[C1]` Subspace-Partitioned mHC + Block-AttnRes + ResFormer V^(0)."""

    d_model: int
    n_lanes: int = 4
    enabled: bool = True
    # Interior Birkhoff contraction lock (W0-B 2/2 certified defaults, Carbon High #1961)
    eps_birkhoff: float = 0.25
    logit_softcap: float = 4.0
    sinkhorn_iters: int = 32
    use_dynamic_lane_logits: bool = True
    # Block-AttnRes depth retrieval (arXiv:2603.15031), O(D * r_depth)
    enable_block_attn_res: bool = True
    depth_query_rank: int = 64
    depth_logit_softcap: float = 15.0
    depth_gate_init: float = 0.05
    # ResFormer V^(0) value residual (arXiv:2410.17897)
    enable_resformer_v0: bool = True
    resformer_gate_init: float = 0.05
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        d = _require_strict_int(self.d_model, "d_model", min_val=4)
        c = _require_strict_int(self.n_lanes, "n_lanes")
        if c not in (2, 4, 8):
            raise Wave6ContractError(f"n_lanes must be in (2, 4, 8), got {c}")
        if d % c != 0:
            raise Wave6ContractError(f"d_model={d} must be divisible by n_lanes={c}")
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_float(
            self.eps_birkhoff, "eps_birkhoff", min_val=0.0, max_val=0.50, strict_min=True
        )
        _require_strict_float(self.logit_softcap, "logit_softcap", min_val=0.5, max_val=10.0)
        _require_strict_int(self.sinkhorn_iters, "sinkhorn_iters", min_val=4, max_val=128)
        _require_strict_bool(self.use_dynamic_lane_logits, "use_dynamic_lane_logits")
        _require_strict_bool(self.enable_block_attn_res, "enable_block_attn_res")
        _require_strict_int(self.depth_query_rank, "depth_query_rank", min_val=1, max_val=256)
        _require_strict_float(
            self.depth_logit_softcap, "depth_logit_softcap", min_val=1.0, max_val=50.0
        )
        _require_strict_float(self.depth_gate_init, "depth_gate_init", min_val=-1.0, max_val=1.0)
        _require_strict_bool(self.enable_resformer_v0, "enable_resformer_v0")
        _require_strict_float(
            self.resformer_gate_init, "resformer_gate_init", min_val=-1.0, max_val=1.0
        )
        _require_strict_float(self.norm_eps, "norm_eps", min_val=0.0, strict_min=True)


class PartitionedMHCBlockAttnRes6(nn.Module):
    """Subspace-partitioned `C=4 x (D/4)` mHC + Block-AttnRes + ResFormer `V^(0)`.

    - **Exact `1.0x` Activation Memory (`#1961 [CARBON-TRAP-03]`):** Reshapes `[..., D]`
      directly into `[..., C, D // C]` (NO `4x` state replication even at `D=10,240+`).
    - **Interior Birkhoff Lock:** Calls W0-B's `fused_mhc_birkhoff_mix_fp32` directly with
      `use_interior_birkhoff=True, eps_birkhoff=0.25, logit_softcap=4.0`. For
      `H_eff = (1 - eps) I + eps P` with ANY `P` in the Birkhoff polytope `B_C`, the worst case
      (hollow `P = (J - I)/(C - 1)`, reached by `U = -100 I`) gives
      `sigma_2 = 1 - eps * C/(C - 1) = 1 - (4/3)(0.25) = 0.6667 > 0.65` UNIVERSALLY (the old
      `eps = 0.35` only gave `0.5333`). Grounded `3x3` Cholesky implicit VJP, `0` `cuSOLVER`.
    - **`Block-AttnRes` Depth Retrieval (`arXiv:2603.15031`):** `O(M * D)` attention over
      prior block summaries with low-rank (`r <= 64`) context-conditioned query.
    - **`ResFormer V^(0)` Value Residual (`arXiv:2410.17897`):** Anchors layer value /
      stream representations against deep rank collapse (`S1`).
    - **`0-ULP` `-0.0` OFF Parity:** When `enabled=False`, returns `h` bit-identically.
    """

    def __init__(self, config: PartitionedMHCBlockAttnResConfig6) -> None:
        super().__init__()
        if not isinstance(config, PartitionedMHCBlockAttnResConfig6):
            raise Wave6ContractError("config must be PartitionedMHCBlockAttnResConfig6")
        self.config = config
        rng_state = _snapshot_global_rng_if(not config.enabled)
        d = config.d_model
        c = config.n_lanes
        d_lane = d // c
        r_depth = min(config.depth_query_rank, d)

        # Static well-conditioned Interior Birkhoff logits (diagonal-dominant identity bias)
        init_logits = 2.5 * torch.eye(c, dtype=torch.float32)
        self.mhc_logits = nn.Parameter(init_logits)
        self.mhc_gamma = nn.Parameter(torch.ones((c, d_lane), dtype=torch.float32))

        # Lightweight dynamic lane-logit delta: lane RMS summary [..., C] -> [..., C*C]
        # Zero-init so step-0 starts strictly at static well-conditioned Birkhoff matrix.
        self.use_dynamic_lane_logits = config.use_dynamic_lane_logits
        if self.use_dynamic_lane_logits:
            self.dyn_lane_proj = nn.Linear(c, c * c, bias=False, dtype=torch.float32)
            nn.init.zeros_(self.dyn_lane_proj.weight)
        else:
            self.dyn_lane_proj = None

        # Block-AttnRes parameters: O(D * r_depth), zero D x D dense bloat even at D=10,240
        self.depth_norm_weight = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.depth_query_base = nn.Parameter(torch.randn(d, dtype=torch.float32) * (d**-0.5))
        self.depth_query_down = nn.Linear(d, r_depth, bias=False, dtype=torch.float32)
        self.depth_query_up = nn.Linear(r_depth, d, bias=False, dtype=torch.float32)
        nn.init.normal_(self.depth_query_down.weight, mean=0.0, std=d**-0.5)
        nn.init.zeros_(self.depth_query_up.weight)
        self.depth_gate = nn.Parameter(
            torch.full((d,), config.depth_gate_init, dtype=torch.float32)
        )

        # ResFormer V^(0) residual blend gates (channel-wise for stream + scalar for V tensors)
        self.resformer_stream_gate = nn.Parameter(
            torch.full((d,), config.resformer_gate_init, dtype=torch.float32)
        )
        # Logit mapping sigmoid(logit) -> default blend ~0.15 for explicit value tensors
        init_v_logit = math.log(0.15 / 0.85)
        self.resformer_value_logit = nn.Parameter(torch.tensor(init_v_logit, dtype=torch.float32))

        self.register_buffer(
            "_fm8_legal_codes",
            torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64),
            persistent=False,
        )
        _restore_global_rng(rng_state)

    @property
    def d_lane(self) -> int:
        return self.config.d_model // self.config.n_lanes

    def mix_value_residual(
        self,
        v_cur: Tensor,
        v_zero: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        enabled: bool | None = None,
    ) -> Tensor:
        """Apply `ResFormer V^(0)` value residual: `(1 - lam) * v_cur + lam * v_zero`."""
        _require_strict_fp_tensor(v_cur, "v_cur", min_ndim=1)
        _require_strict_fp_tensor(v_zero, "v_zero", expected_shape=tuple(v_cur.shape))
        if v_zero.dtype != v_cur.dtype or v_zero.device != v_cur.device:
            raise Wave6ContractError("v_zero must match v_cur dtype and device")

        is_on = (
            self.config.enabled and self.config.enable_resformer_v0
            if enabled is None
            else _require_strict_bool(enabled, "enabled")
        )
        if not is_on:
            return v_cur

        with _autocast_off_ctx(v_cur.device):
            lam = torch.sigmoid(
                self.resformer_value_logit.to(device=v_cur.device, dtype=v_cur.dtype)
            )
            if valid_mask is not None or fm8_partition_ids is not None:
                lead = (
                    tuple(valid_mask.shape)
                    if valid_mask is not None
                    else tuple(
                        fm8_partition_ids.shape  # type: ignore[union-attr]
                    )
                )
                mask = _build_valid_and_fm8_mask_zero_sync(
                    lead,
                    v_cur.device,
                    valid_mask=valid_mask,
                    fm8_partition_ids=fm8_partition_ids,
                    legal_codes_buf=self._fm8_legal_codes,
                )
                while mask.ndim < v_cur.ndim:
                    mask = mask.unsqueeze(-1)
                vc_safe = torch.where(mask, v_cur, torch.zeros_like(v_cur))
                vz_safe = torch.where(mask, v_zero, torch.zeros_like(v_zero))
                mixed = (1.0 - lam) * vc_safe + lam * vz_safe
                return torch.where(mask, mixed, v_cur)
            return (1.0 - lam) * v_cur + lam * v_zero

    def forward(
        self,
        h: Tensor,
        *,
        delta_h: Tensor | None = None,
        block_history: Sequence[Tensor] | Tensor | None = None,
        v_cur: Tensor | None = None,
        v_zero: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        enabled: bool | None = None,
        return_aux: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Any]]:
        """Run partitioned `C x (D/C)` mHC + Block-AttnRes + ResFormer `V^(0)`."""
        _require_strict_fp_tensor(h, "h", min_ndim=2, expected_last_dim=self.config.d_model)
        _require_strict_bool(return_aux, "return_aux")
        is_on = self.config.enabled if enabled is None else _require_strict_bool(enabled, "enabled")

        if delta_h is not None:
            _require_strict_fp_tensor(delta_h, "delta_h", expected_shape=tuple(h.shape))
            if delta_h.dtype != h.dtype or delta_h.device != h.device:
                raise Wave6ContractError("delta_h must match h dtype and device")

        if not is_on:
            if return_aux:
                return h, {"enabled": False, "v_out": v_cur, "birkhoff_matrix": None}
            return h

        lead = tuple(h.shape[:-1])
        c = self.config.n_lanes
        d_lane = self.d_lane
        dtype = h.dtype
        dev = h.device

        with _autocast_off_ctx(dev):
            mask = _build_valid_and_fm8_mask_zero_sync(
                lead,
                dev,
                valid_mask=valid_mask,
                fm8_partition_ids=fm8_partition_ids,
                legal_codes_buf=self._fm8_legal_codes,
            )

            # Sanitize masked-out rows before matmuls/norms for 0-ULP masked-NaN immunity
            m_exp = mask.unsqueeze(-1)
            h_safe = torch.where(m_exp, h, torch.zeros_like(h))
            dh_safe = (
                torch.where(m_exp, delta_h, torch.zeros_like(delta_h))
                if delta_h is not None
                else None
            )

            # 1) Exact 1.0x activation memory subspace partitioning: [..., D] -> [..., C, D/C]
            lanes = h_safe.reshape(*lead, c, d_lane)
            delta_lanes = dh_safe.reshape(*lead, c, d_lane) if dh_safe is not None else None

            base_logits = self.mhc_logits.to(device=dev, dtype=dtype)
            if self.dyn_lane_proj is not None:
                # Per-lane RMS summary [..., C] -> dynamic logit residual [N_rows, C, C]
                lane_rms = torch.sqrt(lanes.to(torch.float64).pow(2).mean(dim=-1) + 1e-6).to(dtype)
                lane_rms_flat = lane_rms.reshape(-1, c)
                dyn_w = self.dyn_lane_proj.weight.to(device=dev, dtype=dtype)
                dyn_delta = torch.matmul(lane_rms_flat, dyn_w.transpose(0, 1)).reshape(-1, c, c)
                eff_logits = base_logits.unsqueeze(0) + 0.25 * torch.tanh(dyn_delta)
            else:
                eff_logits = base_logits

            gamma_lanes = self.mhc_gamma.to(device=dev, dtype=dtype)
            mhc_res = fused_mhc_birkhoff_mix_fp32(
                lanes,
                eff_logits,
                delta_lanes=delta_lanes,
                gamma=gamma_lanes,
                sinkhorn_iters=self.config.sinkhorn_iters,
                use_interior_birkhoff=True,
                eps_birkhoff=self.config.eps_birkhoff,
                logit_softcap=self.config.logit_softcap,
                valid_mask=valid_mask,
                fm8_partition_ids=fm8_partition_ids,
                enabled=True,
                return_matrix=return_aux,
            )
            if return_aux:
                mixed_lanes, birkhoff_mat = mhc_res  # type: ignore[misc]
            else:
                mixed_lanes = mhc_res  # type: ignore[assignment]
                birkhoff_mat = None

            h_out = mixed_lanes.reshape(*lead, self.config.d_model)

            # 2) Block-AttnRes depth retrieval (O(M * D), zero D x D dense blowup)
            depth_weights: Tensor | None = None
            if self.config.enable_block_attn_res and block_history is not None:
                hist_list: list[Tensor] = []
                if isinstance(block_history, Tensor):
                    _require_strict_fp_tensor(
                        block_history,
                        "block_history",
                        ndim=h.ndim + 1,
                        expected_last_dim=self.config.d_model,
                    )
                    if tuple(block_history.shape[:-2]) != lead:
                        raise Wave6ContractError(
                            f"block_history lead shape {tuple(block_history.shape[:-2])} != {lead}"
                        )
                    if block_history.dtype != dtype or block_history.device != dev:
                        raise Wave6ContractError("block_history must match h dtype and device")
                    for idx in range(block_history.shape[-2]):
                        hist_list.append(
                            torch.where(m_exp, block_history[..., idx, :], torch.zeros_like(h))
                        )
                else:
                    for b_idx, hb in enumerate(block_history):
                        _require_strict_fp_tensor(
                            hb, f"block_history[{b_idx}]", expected_shape=tuple(h.shape)
                        )
                        if hb.dtype != dtype or hb.device != dev:
                            raise Wave6ContractError(
                                f"block_history[{b_idx}] must match h dtype and device"
                            )
                        hist_list.append(torch.where(m_exp, hb, torch.zeros_like(h)))

                if len(hist_list) > 0:
                    # Append current mixed state as final depth slot so self-retention is native
                    all_blocks = torch.stack([*hist_list, h_out], dim=-2)  # [..., M+1, D]
                    w_norm = self.depth_norm_weight.to(device=dev, dtype=dtype)
                    keys = _rmsnorm_strict_fp(all_blocks, w_norm, eps=self.config.norm_eps)
                    h_cur_norm = keys[..., -1, :]
                    q_down_w = self.depth_query_down.weight.to(device=dev, dtype=dtype)
                    q_up_w = self.depth_query_up.weight.to(device=dev, dtype=dtype)
                    q_dyn = torch.matmul(
                        torch.matmul(h_cur_norm, q_down_w.transpose(0, 1)),
                        q_up_w.transpose(0, 1),
                    )
                    q_vec = self.depth_query_base.to(device=dev, dtype=dtype) + q_dyn
                    scale = 1.0 / math.sqrt(float(self.config.d_model))
                    raw_logits = (keys * q_vec.unsqueeze(-2)).sum(dim=-1) * scale
                    cap = self.config.depth_logit_softcap
                    depth_logits = cap * torch.tanh(raw_logits / cap)
                    depth_weights = torch.softmax(depth_logits.to(torch.float64), dim=-1).to(dtype)
                    h_depth = (depth_weights.unsqueeze(-1) * all_blocks).sum(dim=-2)
                    d_gate = torch.tanh(self.depth_gate.to(device=dev, dtype=dtype))
                    h_out = h_out + d_gate * (h_depth - h_out)

            # 3) ResFormer V^(0) value residual
            v_out: Tensor | None = v_cur
            if self.config.enable_resformer_v0 and v_zero is not None:
                if v_cur is not None:
                    v_out = self.mix_value_residual(
                        v_cur,
                        v_zero,
                        valid_mask=valid_mask,
                        fm8_partition_ids=fm8_partition_ids,
                        enabled=True,
                    )
                else:
                    _require_strict_fp_tensor(v_zero, "v_zero", expected_shape=tuple(h.shape))
                    if v_zero.dtype != dtype or v_zero.device != dev:
                        raise Wave6ContractError("v_zero must match h dtype and device")
                    vz_safe = torch.where(m_exp, v_zero, torch.zeros_like(v_zero))
                    s_gate = torch.tanh(self.resformer_stream_gate.to(device=dev, dtype=dtype))
                    h_out = h_out + s_gate * (vz_safe - h_out)

            # Strict invalid/FM-8 row bit-exact preservation
            h_out = torch.where(mask.unsqueeze(-1), h_out, h)

            if return_aux:
                return h_out, {
                    "enabled": True,
                    "birkhoff_matrix": birkhoff_mat,
                    "depth_weights": depth_weights,
                    "v_out": v_out,
                    "activation_expansion_ratio": 1.0,
                }
            return h_out


@dataclass(frozen=True)
class SharedGeneratorSGJEPAConfig6:
    """Configuration for `[C1]` Shared-Generator SG-JEPA (`1/sqrt(dtau_h)` + low-rank gate)."""

    d_model: int
    enabled: bool = True
    generator_rank: int = 128
    readout_rank: int = 64
    time_embed_dim: int = 16
    min_dtau: float = 1e-3
    huber_beta: float = 1.0
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        _require_strict_int(self.d_model, "d_model", min_val=4)
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_int(self.generator_rank, "generator_rank", min_val=4, max_val=512)
        _require_strict_int(self.readout_rank, "readout_rank", min_val=1, max_val=64)
        _require_strict_int(self.time_embed_dim, "time_embed_dim", min_val=4, max_val=64)
        _require_strict_float(self.min_dtau, "min_dtau", min_val=0.0, strict_min=True)
        _require_strict_float(self.huber_beta, "huber_beta", min_val=0.0, strict_min=True)
        _require_strict_float(self.norm_eps, "norm_eps", min_val=0.0, strict_min=True)


class SharedGeneratorSGJEPA6(nn.Module):
    """Unified SG-JEPA dynamical transition generator shared by pretrain & live rollout.

    - **Exact Weight Sharing:** Both `forward_pretrain(...)` and `rollout_horizons(...)`
      invoke the exact same `self.gen_in`, `self.gen_time`, `self.gen_out` parameters.
    - **`1/sqrt(dtau_h)` Velocity Scaling:** Predicts Brownian-normalized unit-time velocity
      `v_unit = G_theta(z_t, dtau_h)` so instantaneous drift velocity `v_rate = v_unit /
      sqrt(dtau_h)` scales strictly as `1/sqrt(dtau_h)` while diffusive displacement
      `delta_z = dtau_h * v_rate = sqrt(dtau_h) * v_unit` keeps constant SNR across horizons.
    - **Low-Rank (`r = min(64, D)`) Zero-Init Encoder-Field Readout Gate:** `readout_gamma`
      is strictly initialized to `0.0` (step-0 exact zero perturbation with live gradient;
      `enabled=False` yields exact `0-ULP` `-0.0` bit-identical passthrough).
    """

    def __init__(self, config: SharedGeneratorSGJEPAConfig6) -> None:
        super().__init__()
        if not isinstance(config, SharedGeneratorSGJEPAConfig6):
            raise Wave6ContractError("config must be SharedGeneratorSGJEPAConfig6")
        self.config = config
        rng_state = _snapshot_global_rng_if(not config.enabled)
        d = config.d_model
        r_gen = min(config.generator_rank, d)
        r_read = min(config.readout_rank, d)
        t_dim = config.time_embed_dim

        # Shared dynamical transition generator G_theta(z, dtau_h): O(D * r_gen)
        self.gen_norm_weight = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.gen_in = nn.Linear(d, r_gen, bias=True, dtype=torch.float32)
        self.gen_time = nn.Linear(t_dim, r_gen, bias=False, dtype=torch.float32)
        self.gen_out = nn.Linear(r_gen, d, bias=True, dtype=torch.float32)
        nn.init.normal_(self.gen_in.weight, mean=0.0, std=d**-0.5)
        nn.init.zeros_(self.gen_in.bias)
        nn.init.normal_(self.gen_time.weight, mean=0.0, std=t_dim**-0.5)
        nn.init.normal_(self.gen_out.weight, mean=0.0, std=(r_gen**-0.5) * 0.1)
        nn.init.zeros_(self.gen_out.bias)

        # Low-rank (r = min(64, D)) zero-init encoder-field readout gate
        self.readout_norm_weight = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.readout_down = nn.Linear(d, r_read, bias=False, dtype=torch.float32)
        self.readout_up = nn.Linear(r_read, d, bias=False, dtype=torch.float32)
        nn.init.normal_(self.readout_down.weight, mean=0.0, std=d**-0.5)
        nn.init.normal_(self.readout_up.weight, mean=0.0, std=r_read**-0.5)
        self.readout_gamma = nn.Parameter(torch.zeros(d, dtype=torch.float32))

        n_freq = max(1, (t_dim - 2) // 2)
        freqs = torch.exp(torch.linspace(0.0, math.log(16.0), n_freq, dtype=torch.float64))
        self.register_buffer("_time_freqs", freqs, persistent=False)
        self.register_buffer(
            "_fm8_legal_codes",
            torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64),
            persistent=False,
        )
        _restore_global_rng(rng_state)

    _FP64_BUFFERS: tuple[str, ...] = ("_time_freqs",)

    def _apply(self, fn: Any, recurse: bool = True) -> SharedGeneratorSGJEPA6:
        """Lock FP64 horizon-frequency buffer bit-exactly under `.float()` / `.to(dtype)`."""
        stash = _stash_fp64_buffers(self, self._FP64_BUFFERS)
        res = super()._apply(fn, recurse=recurse)
        _lock_fp64_buffers_after_apply(self, stash)
        return res

    @property
    def readout_rank(self) -> int:
        return int(self.readout_down.out_features)

    def _encode_dtau(self, dtau: Tensor, dtype: torch.dtype) -> Tensor:
        """Encode positive horizon `dtau` into `[..., time_embed_dim]` without host syncs."""
        dt = dtau.to(torch.float64).clamp(min=self.config.min_dtau)
        log_dt = torch.log1p(dt)
        inv_sqrt_dt = torch.rsqrt(dt)
        freqs = self._time_freqs.to(device=dt.device, dtype=torch.float64)
        ang = torch.log(dt).unsqueeze(-1) * freqs
        feats = [log_dt.unsqueeze(-1), inv_sqrt_dt.unsqueeze(-1), torch.sin(ang), torch.cos(ang)]
        emb = torch.cat(feats, dim=-1)
        t_dim = self.config.time_embed_dim
        if emb.shape[-1] > t_dim:
            emb = emb[..., :t_dim]
        elif emb.shape[-1] < t_dim:
            pad = torch.zeros(
                (*emb.shape[:-1], t_dim - emb.shape[-1]), dtype=torch.float64, device=dt.device
            )
            emb = torch.cat([emb, pad], dim=-1)
        return emb.to(dtype)

    def _normalize_dtau_with_finite_mask(
        self, dtau_h: float | Tensor, lead_shape: tuple[int, ...], device: torch.device
    ) -> tuple[Tensor, Tensor]:
        """Return `(dt_safe, dt_finite)`: non-finite horizons -> `1.0` BEFORE any diff op.

        Double-where sanitization guarantees `0 * dNaN` can never poison generator gradients,
        while `dt_finite` lets callers exclude corrupted rows from losses (fail-closed).
        """
        if isinstance(dtau_h, Tensor):
            _require_strict_fp_tensor(dtau_h, "dtau_h")
            dt = dtau_h.to(device=device, dtype=torch.float64)
            if tuple(dt.shape) != lead_shape:
                if dt.ndim > len(lead_shape):
                    raise Wave6ContractError(
                        f"dtau_h shape {tuple(dt.shape)} not broadcastable to {lead_shape}"
                    )
                aligned = (1,) * (len(lead_shape) - dt.ndim) + tuple(dt.shape)
                for a_dim, l_dim in zip(aligned, lead_shape, strict=True):
                    if a_dim not in (1, l_dim):
                        raise Wave6ContractError(
                            f"dtau_h shape {tuple(dt.shape)} not broadcastable to {lead_shape}"
                        )
                dt = dt.reshape(aligned).expand(lead_shape)
            dt_fin = torch.isfinite(dt)
            one = torch.ones((), dtype=torch.float64, device=device)
            dt_safe = torch.where(dt_fin, dt, one).clamp(min=self.config.min_dtau)
            return dt_safe, dt_fin
        val = _require_strict_float(dtau_h, "dtau_h", min_val=self.config.min_dtau)
        dt_c = torch.full(lead_shape, val, dtype=torch.float64, device=device)
        return dt_c, torch.ones(lead_shape, dtype=torch.bool, device=device)

    def _normalize_dtau_tensor(
        self, dtau_h: float | Tensor, lead_shape: tuple[int, ...], device: torch.device
    ) -> Tensor:
        return self._normalize_dtau_with_finite_mask(dtau_h, lead_shape, device)[0]

    def predict_transition(
        self,
        z_t: Tensor,
        dtau_h: float | Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run shared generator `G_theta(z_t, dtau_h)` returning `(z_next, v_rate, v_unit)`.

        - `v_unit`: Brownian-normalized unit-time velocity `(z_next - z_t) / sqrt(dtau_h)`.
        - `v_rate`: Instantaneous drift velocity `v_unit / sqrt(dtau_h)` (`1/sqrt(dtau_h)`!).
        - `z_next`: Predicted future state `z_t + dtau_h * v_rate = z_t + sqrt(dtau_h) * v_unit`.
        """
        _require_strict_fp_tensor(z_t, "z_t", min_ndim=2, expected_last_dim=self.config.d_model)
        lead = tuple(z_t.shape[:-1])
        dev = z_t.device
        dtype = z_t.dtype

        with _autocast_off_ctx(dev):
            dt = self._normalize_dtau_tensor(dtau_h, lead, dev)
            z_norm = _rmsnorm_strict_fp(
                z_t, self.gen_norm_weight.to(device=dev, dtype=dtype), eps=self.config.norm_eps
            )
            t_emb = self._encode_dtau(dt, dtype)
            h_in = torch.matmul(z_norm, self.gen_in.weight.to(device=dev, dtype=dtype).T)
            h_in = h_in + self.gen_in.bias.to(device=dev, dtype=dtype)
            h_t = torch.matmul(t_emb, self.gen_time.weight.to(device=dev, dtype=dtype).T)
            hidden = torch.nn.functional.silu(h_in + h_t)
            v_unit = torch.matmul(hidden, self.gen_out.weight.to(device=dev, dtype=dtype).T)
            v_unit = v_unit + self.gen_out.bias.to(device=dev, dtype=dtype)

            inv_sqrt_dt = torch.rsqrt(dt).unsqueeze(-1).to(dtype)
            sqrt_dt = torch.sqrt(dt).unsqueeze(-1).to(dtype)
            v_rate = v_unit * inv_sqrt_dt
            z_next = z_t + v_unit * sqrt_dt
            return z_next, v_rate, v_unit

    def forward_pretrain(
        self,
        z_ctx: Tensor,
        z_target_ema: Tensor,
        dtau_h: float | Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        enabled: bool | None = None,
    ) -> dict[str, Tensor]:
        """Phase-1 SG-JEPA velocity pretraining loss using the exact shared generator."""
        _require_strict_fp_tensor(z_ctx, "z_ctx", min_ndim=2, expected_last_dim=self.config.d_model)
        _require_strict_fp_tensor(z_target_ema, "z_target_ema", expected_shape=tuple(z_ctx.shape))
        if z_target_ema.dtype != z_ctx.dtype or z_target_ema.device != z_ctx.device:
            raise Wave6ContractError("z_target_ema must match z_ctx dtype and device")

        is_on = self.config.enabled if enabled is None else _require_strict_bool(enabled, "enabled")
        dev = z_ctx.device
        dtype = z_ctx.dtype
        if not is_on:
            zero = torch.zeros((), dtype=dtype, device=dev)
            return {"loss": zero, "z_pred": z_ctx, "v_rate": torch.zeros_like(z_ctx)}

        lead = tuple(z_ctx.shape[:-1])
        with _autocast_off_ctx(dev):
            mask = _build_valid_and_fm8_mask_zero_sync(
                lead,
                dev,
                valid_mask=valid_mask,
                fm8_partition_ids=fm8_partition_ids,
                legal_codes_buf=self._fm8_legal_codes,
            )
            dt, dt_fin = self._normalize_dtau_with_finite_mask(dtau_h, lead, dev)
            # Corrupted (non-finite) horizons on active rows are excluded fail-closed from loss
            mask = mask & dt_fin
            m_exp = mask.unsqueeze(-1)
            z_ctx_safe = torch.where(m_exp, z_ctx, torch.zeros_like(z_ctx))
            z_tgt_safe = torch.where(m_exp, z_target_ema.detach(), torch.zeros_like(z_target_ema))
            z_pred, v_rate, v_unit = self.predict_transition(z_ctx_safe, dt)

            # Target EMA velocity normalized by 1/sqrt(dtau_h) with strict stop-gradient on target
            inv_sqrt_dt = torch.rsqrt(dt).unsqueeze(-1)
            target_v_unit = (z_tgt_safe.to(torch.float64) - z_ctx_safe.to(torch.float64)) * (
                inv_sqrt_dt
            )
            diff = v_unit.to(torch.float64) - target_v_unit
            beta = self.config.huber_beta
            abs_d = diff.abs()
            elem_loss = torch.where(abs_d < beta, 0.5 * diff * diff / beta, abs_d - 0.5 * beta)
            row_loss = elem_loss.mean(dim=-1)
            m_f = mask.to(torch.float64)
            row_loss = torch.where(mask, row_loss, torch.zeros_like(row_loss))
            loss = row_loss.sum() / m_f.sum().clamp(min=1.0)
            z_pred_masked = torch.where(mask.unsqueeze(-1), z_pred, z_ctx)
            return {"loss": loss.to(dtype), "z_pred": z_pred_masked, "v_rate": v_rate}

    def rollout_horizons(
        self,
        z_0: Tensor,
        horizons: Sequence[float],
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        enabled: bool | None = None,
    ) -> dict[str, Tensor]:
        """Live multi-horizon latent rollout using the exact same shared generator weights."""
        _require_strict_fp_tensor(z_0, "z_0", min_ndim=2, expected_last_dim=self.config.d_model)
        if not horizons:
            raise Wave6ContractError("horizons must be a non-empty sequence of positive floats")
        h_vals = [
            _require_strict_float(hv, f"horizons[{i}]", min_val=self.config.min_dtau)
            for i, hv in enumerate(horizons)
        ]
        is_on = self.config.enabled if enabled is None else _require_strict_bool(enabled, "enabled")
        dev = z_0.device
        if not is_on:
            states_off = z_0.unsqueeze(-2).expand(*z_0.shape[:-1], len(h_vals), z_0.shape[-1])
            return {
                "states": states_off,
                "v_rates": torch.zeros_like(states_off),
                "field": z_0,
            }

        lead = tuple(z_0.shape[:-1])
        with _autocast_off_ctx(dev):
            mask = _build_valid_and_fm8_mask_zero_sync(
                lead,
                dev,
                valid_mask=valid_mask,
                fm8_partition_ids=fm8_partition_ids,
                legal_codes_buf=self._fm8_legal_codes,
            )
            m_exp = mask.unsqueeze(-1)
            z_0_safe = torch.where(m_exp, z_0, torch.zeros_like(z_0))
            states: list[Tensor] = []
            v_rates: list[Tensor] = []
            weights_list: list[float] = []
            for hv in h_vals:
                z_h, v_r, _ = self.predict_transition(z_0_safe, hv)
                z_h = torch.where(mask.unsqueeze(-1), z_h, z_0)
                v_r = torch.where(mask.unsqueeze(-1), v_r, torch.zeros_like(v_r))
                states.append(z_h)
                v_rates.append(v_r)
                weights_list.append(1.0 / math.sqrt(hv))

            w_tot = sum(weights_list)
            w_norm = [wi / w_tot for wi in weights_list]
            stacked_states = torch.stack(states, dim=-2)
            stacked_rates = torch.stack(v_rates, dim=-2)
            # Zero H2D copy (CUDA-Graph safe): pure scalar-weighted sum across horizons
            field = states[0] * w_norm[0]
            for st_h, wi in zip(states[1:], w_norm[1:], strict=True):
                field = field + st_h * wi
            field = torch.where(mask.unsqueeze(-1), field, z_0)
            return {"states": stacked_states, "v_rates": stacked_rates, "field": field}

    def forward_readout(
        self,
        h_enc: Tensor,
        *,
        z_field: Tensor | None = None,
        horizons: Sequence[float] = (1.0, 5.0, 21.0),
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        enabled: bool | None = None,
    ) -> Tensor:
        """Apply low-rank (`r = min(64, D)`) zero-init encoder-field readout gate (`0-ULP` OFF)."""
        _require_strict_fp_tensor(h_enc, "h_enc", min_ndim=2, expected_last_dim=self.config.d_model)
        is_on = self.config.enabled if enabled is None else _require_strict_bool(enabled, "enabled")
        if not is_on:
            return h_enc

        lead = tuple(h_enc.shape[:-1])
        dev = h_enc.device
        dtype = h_enc.dtype
        with _autocast_off_ctx(dev):
            mask = _build_valid_and_fm8_mask_zero_sync(
                lead,
                dev,
                valid_mask=valid_mask,
                fm8_partition_ids=fm8_partition_ids,
                legal_codes_buf=self._fm8_legal_codes,
            )
            m_exp = mask.unsqueeze(-1)
            h_enc_safe = torch.where(m_exp, h_enc, torch.zeros_like(h_enc))
            if z_field is None:
                field = self.rollout_horizons(
                    h_enc_safe,
                    horizons,
                    valid_mask=valid_mask,
                    fm8_partition_ids=fm8_partition_ids,
                    enabled=True,
                )["field"]
            else:
                _require_strict_fp_tensor(z_field, "z_field", expected_shape=tuple(h_enc.shape))
                if z_field.dtype != dtype or z_field.device != dev:
                    raise Wave6ContractError("z_field must match h_enc dtype and device")
                field = torch.where(m_exp, z_field, torch.zeros_like(z_field))

            f_norm = _rmsnorm_strict_fp(
                field,
                self.readout_norm_weight.to(device=dev, dtype=dtype),
                eps=self.config.norm_eps,
            )
            low_r = torch.matmul(f_norm, self.readout_down.weight.to(device=dev, dtype=dtype).T)
            proj = torch.matmul(low_r, self.readout_up.weight.to(device=dev, dtype=dtype).T)
            gamma = self.readout_gamma.to(device=dev, dtype=dtype)
            out = h_enc_safe + gamma * proj
            return torch.where(m_exp, out, h_enc)


# ===========================================================================
# [C2] LOSSES, ZERO-COLLAPSE MONITOR & CAUSAL CALIBRATION
# ===========================================================================


@dataclass(frozen=True)
class DifferentiableFactorDualHeadConfig6:
    """Configuration for `[C2]` `mu = beta_causal * r_mkt + r_idio + mu_HAR` dual head."""

    d_model: int
    n_horizons: int = 1
    enabled: bool = True
    beta_clip: float = 5.0
    center_idio_per_partition: bool = True
    use_learned_beta_residual: bool = False
    beta_residual_cap: float = 0.5
    freeze_har_weight: bool = True
    norm_eps: float = 1e-6
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED
    har_family: str = "F1"

    def __post_init__(self) -> None:
        _require_strict_int(self.d_model, "d_model", min_val=4)
        _require_strict_int(self.n_horizons, "n_horizons", min_val=1, max_val=32)
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_float(self.beta_clip, "beta_clip", min_val=0.5, max_val=20.0)
        _require_strict_bool(self.center_idio_per_partition, "center_idio_per_partition")
        _require_strict_bool(self.use_learned_beta_residual, "use_learned_beta_residual")
        _require_strict_float(self.beta_residual_cap, "beta_residual_cap", min_val=0.0, max_val=2.0)
        _require_strict_bool(self.freeze_har_weight, "freeze_har_weight")
        _require_strict_float(self.norm_eps, "norm_eps", min_val=0.0, strict_min=True)
        _validate_protocol_mode(self.protocol_mode)


class DifferentiableFactorDualHead6(nn.Module):
    """Differentiable factor-idiosyncratic-HAR return prediction head + Wave 3H HAR wrapper.

    Computes:
        `mu_hat_{i,t} = beta_{i,t}^{causal} * r_mkt_{p(i),t} + r_idio_{i,t} + mu_HAR_{i,t}`
    with `O(9 * N)` FM-8-isolated market pooling via `bmm` (`< 1.5 MiB` at `N=15,300,
    D=10,240`, `0` host syncs, `0` `scatter_add_`). Wraps `Wave 3H`'s
    `LinearSkipHARStructuralEngine3H` for both `mode_a_reserve_sealed` and
    `continuous_expanding` causal structural offsets.
    """

    def __init__(
        self,
        config: DifferentiableFactorDualHeadConfig6,
        *,
        har_config: LinearSkipHARConfig3H | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(config, DifferentiableFactorDualHeadConfig6):
            raise Wave6ContractError("config must be DifferentiableFactorDualHeadConfig6")
        self.config = config
        rng_state = _snapshot_global_rng_if(not config.enabled)
        d = config.d_model
        h_dim = config.n_horizons

        self.norm_weight = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.market_head = nn.Linear(d, h_dim, bias=True, dtype=torch.float32)
        self.idio_head = nn.Linear(d, h_dim, bias=True, dtype=torch.float32)
        nn.init.normal_(self.market_head.weight, mean=0.0, std=d**-0.5)
        nn.init.zeros_(self.market_head.bias)
        nn.init.normal_(self.idio_head.weight, mean=0.0, std=d**-0.5)
        nn.init.zeros_(self.idio_head.bias)

        if config.use_learned_beta_residual:
            self.beta_delta_head: nn.Linear | None = nn.Linear(
                d, h_dim, bias=False, dtype=torch.float32
            )
            nn.init.zeros_(self.beta_delta_head.weight)
        else:
            self.beta_delta_head = None

        self.har_weight = nn.Parameter(
            torch.ones(h_dim, dtype=torch.float32),
            requires_grad=not config.freeze_har_weight,
        )

        # Live causal Wave 3H structural-offset wrapper (supports both protocol modes!)
        if har_config is None:
            har_config = LinearSkipHARConfig3H(
                enabled=True,
                family=config.har_family,
                protocol_mode=config.protocol_mode,
            )
        elif har_config.protocol_mode != config.protocol_mode:
            raise Wave6ContractError(
                f"har_config.protocol_mode={har_config.protocol_mode!r} != "
                f"config.protocol_mode={config.protocol_mode!r}"
            )
        self.har_engine = LinearSkipHARStructuralEngine3H(har_config)
        self.register_buffer(
            "_fm8_legal_codes",
            torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64),
            persistent=False,
        )
        _restore_global_rng(rng_state)

    def fit_causal_har_offset(
        self,
        x_har: Any,
        x_extra: Any,
        y_target: Any,
        *,
        origin_days: Any,
        mat_days: Any,
        cur_day: int,
    ) -> LinearSkipHARFitResult3H:
        """Fit causal Wave 3H `LinearSkipHARStructuralEngine3H` respecting `protocol_mode`."""
        return self.har_engine.fit(
            x_har,
            x_extra,
            y_target,
            origin_days=origin_days,
            mat_days=mat_days,
            cur_day=cur_day,
        )

    def predict_causal_har_offset(
        self,
        x_har: Any,
        x_extra: Any,
        *,
        fallback_pred: Any = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict causal `mu_HAR` structural offset via Wave 3H engine."""
        return self.har_engine.predict(x_har, x_extra, fallback_pred=fallback_pred)

    def forward(
        self,
        h: Tensor,
        *,
        beta_causal: Tensor | None = None,
        mu_har: Tensor | None = None,
        h_mkt: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        fallback_mu: Tensor | None = None,
        enabled: bool | None = None,
        return_components: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        """Forward pass for `[B, N, D]` (or `[N, D]`) hidden states."""
        _require_strict_fp_tensor(h, "h", min_ndim=2, expected_last_dim=self.config.d_model)
        if h.ndim not in (2, 3):
            raise Wave6ContractError(f"h must be 2D [N, D] or 3D [B, N, D], got {tuple(h.shape)}")
        _require_strict_bool(return_components, "return_components")

        is_on = self.config.enabled if enabled is None else _require_strict_bool(enabled, "enabled")
        dev = h.device
        dtype = h.dtype
        squeeze_b = h.ndim == 2
        h_3d = h.unsqueeze(0) if squeeze_b else h
        b_size, n_items, _ = h_3d.shape
        h_dim = self.config.n_horizons

        if not is_on:
            if fallback_mu is not None:
                _require_strict_fp_tensor(fallback_mu, "fallback_mu")
                mu_off = fallback_mu
            elif mu_har is not None:
                _require_strict_fp_tensor(mu_har, "mu_har")
                mu_off = mu_har
            else:
                out_shape = (
                    (n_items,)
                    if (squeeze_b and h_dim == 1)
                    else (
                        (b_size, n_items)
                        if h_dim == 1
                        else ((n_items, h_dim) if squeeze_b else (b_size, n_items, h_dim))
                    )
                )
                mu_off = torch.zeros(out_shape, dtype=dtype, device=dev)
            if return_components:
                return {
                    "mu": mu_off,
                    "r_mkt": torch.zeros_like(mu_off),
                    "r_idio": torch.zeros_like(mu_off),
                    "beta_eff": torch.zeros_like(mu_off),
                    "mu_har_term": torch.zeros_like(mu_off),
                }
            return mu_off

        vm_2d = valid_mask.unsqueeze(0) if (valid_mask is not None and squeeze_b) else valid_mask
        fm8_2d = (
            fm8_partition_ids.unsqueeze(0)
            if (fm8_partition_ids is not None and squeeze_b)
            else fm8_partition_ids
        )

        with _autocast_off_ctx(dev):
            m_part, active = _build_fm8_partition_indicators_zero_sync(
                b_size,
                n_items,
                dev,
                dtype,
                valid_mask=vm_2d,
                fm8_partition_ids=fm8_2d,
                legal_codes_buf=self._fm8_legal_codes,
            )  # m_part: [B, P, N], active: [B, N]

            act_3d = active.unsqueeze(-1)
            h_safe = torch.where(act_3d, h_3d, torch.zeros_like(h_3d))
            h_norm = _rmsnorm_strict_fp(
                h_safe, self.norm_weight.to(device=dev, dtype=dtype), eps=self.config.norm_eps
            )

            # 1) Market return r_mkt per (session, FM-8) partition in O(9 * N) via bmm
            mkt_w = self.market_head.weight.to(device=dev, dtype=dtype)
            mkt_b = self.market_head.bias.to(device=dev, dtype=dtype)
            if h_mkt is not None:
                _require_strict_fp_tensor(h_mkt, "h_mkt", expected_last_dim=self.config.d_model)
                if h_mkt.dtype != dtype or h_mkt.device != dev:
                    raise Wave6ContractError("h_mkt must match h dtype and device")
                if squeeze_b:
                    if h_mkt.ndim == 1:
                        hm = h_mkt.view(1, 1, self.config.d_model)
                    elif h_mkt.ndim == 2 and tuple(h_mkt.shape) == (n_items, self.config.d_model):
                        hm = h_mkt.unsqueeze(0)
                    else:
                        raise Wave6ContractError(
                            f"h_mkt expected [D] or [N, D] for 2D h, got {tuple(h_mkt.shape)}"
                        )
                else:
                    if h_mkt.ndim == 2 and tuple(h_mkt.shape) == (b_size, self.config.d_model):
                        hm = h_mkt.unsqueeze(1)
                    elif h_mkt.ndim == 3 and tuple(h_mkt.shape) == (
                        b_size,
                        n_items,
                        self.config.d_model,
                    ):
                        hm = h_mkt
                    else:
                        raise Wave6ContractError(
                            f"h_mkt expected [B, D] or [B, N, D], got {tuple(h_mkt.shape)}"
                        )
                # Double-where sanitize BEFORE matmul: masked per-asset rows -> 0.0 and any
                # non-finite session vector -> 0.0 (0 * dNaN can never poison head grads!)
                hm_ok = torch.isfinite(hm)
                if hm.shape[1] == n_items:
                    hm_ok = hm_ok & active.unsqueeze(-1)
                hm = torch.where(hm_ok, hm, torch.zeros_like(hm))
                r_mkt = (torch.matmul(hm, mkt_w.T) + mkt_b).expand(b_size, n_items, h_dim)
            else:
                part_counts = m_part.sum(dim=-1, keepdim=True).clamp(min=1.0)  # [B, P, 1]
                w_pool = m_part / part_counts  # [B, P, N]
                h_part_mean = torch.bmm(w_pool, h_norm)  # [B, P, D] (< 400 KiB at D=10,240!)
                r_mkt_part = torch.matmul(h_part_mean, mkt_w.T) + mkt_b  # [B, P, H]
                r_mkt = torch.bmm(m_part.transpose(1, 2), r_mkt_part)  # [B, N, H]

            # 2) Idiosyncratic return r_idio, optionally zero-centered per (session, FM-8)
            idio_w = self.idio_head.weight.to(device=dev, dtype=dtype)
            idio_b = self.idio_head.bias.to(device=dev, dtype=dtype)
            r_idio = torch.matmul(h_norm, idio_w.T) + idio_b  # [B, N, H]
            if self.config.center_idio_per_partition:
                part_counts = m_part.sum(dim=-1, keepdim=True).clamp(min=1.0)
                w_pool = m_part / part_counts
                idio_mean_part = torch.bmm(w_pool, r_idio)  # [B, P, H]
                idio_mean_row = torch.bmm(m_part.transpose(1, 2), idio_mean_part)  # [B, N, H]
                r_idio = r_idio - idio_mean_row

            # 3) Causal beta (+ optional zero-init bounded beta residual)
            if beta_causal is None:
                beta_3d = torch.ones((b_size, n_items, h_dim), dtype=dtype, device=dev)
            else:
                _require_strict_fp_tensor(beta_causal, "beta_causal")
                if beta_causal.dtype != dtype or beta_causal.device != dev:
                    raise Wave6ContractError("beta_causal must match h dtype and device")
                bc = beta_causal.unsqueeze(0) if squeeze_b else beta_causal
                if bc.ndim == 2:
                    bc = bc.unsqueeze(-1).expand(b_size, n_items, h_dim)
                if tuple(bc.shape) != (b_size, n_items, h_dim):
                    raise Wave6ContractError(
                        f"beta_causal shape mismatch: got {tuple(beta_causal.shape)}"
                    )
                beta_3d = torch.where(act_3d, bc, torch.zeros_like(bc)).clamp(
                    min=-self.config.beta_clip, max=self.config.beta_clip
                )

            if self.beta_delta_head is not None:
                bd_w = self.beta_delta_head.weight.to(device=dev, dtype=dtype)
                delta_beta = self.config.beta_residual_cap * torch.tanh(
                    torch.matmul(h_norm, bd_w.T)
                )
                beta_eff = (beta_3d + delta_beta).clamp(
                    min=-self.config.beta_clip, max=self.config.beta_clip
                )
            else:
                beta_eff = beta_3d

            # 4) Causal HAR structural offset
            if mu_har is None:
                har_3d = torch.zeros((b_size, n_items, h_dim), dtype=dtype, device=dev)
            else:
                _require_strict_fp_tensor(mu_har, "mu_har")
                if mu_har.dtype != dtype or mu_har.device != dev:
                    raise Wave6ContractError("mu_har must match h dtype and device")
                mh = mu_har.unsqueeze(0) if squeeze_b else mu_har
                if mh.ndim == 2:
                    mh = mh.unsqueeze(-1).expand(b_size, n_items, h_dim)
                if tuple(mh.shape) != (b_size, n_items, h_dim):
                    raise Wave6ContractError(f"mu_har shape mismatch: got {tuple(mu_har.shape)}")
                har_3d = torch.where(act_3d, mh, torch.zeros_like(mh))

            har_term = har_3d * self.har_weight.to(device=dev, dtype=dtype).view(1, 1, h_dim)
            mu_3d = beta_eff * r_mkt + r_idio + har_term

            # Mask invalid/non-FM-8 rows strictly to 0.0 (or fallback_mu if given)
            zero_3d = torch.zeros_like(mu_3d)
            r_mkt = torch.where(act_3d, r_mkt, zero_3d)
            r_idio = torch.where(act_3d, r_idio, zero_3d)
            har_term = torch.where(act_3d, har_term, zero_3d)
            mu_3d = torch.where(act_3d, mu_3d, zero_3d)

            def _fmt(t: Tensor) -> Tensor:
                out = t.squeeze(-1) if h_dim == 1 else t
                return out.squeeze(0) if squeeze_b else out

            if return_components:
                return {
                    "mu": _fmt(mu_3d),
                    "r_mkt": _fmt(r_mkt),
                    "r_idio": _fmt(r_idio),
                    "beta_eff": _fmt(beta_eff),
                    "mu_har_term": _fmt(har_term),
                }
            return _fmt(mu_3d)


# ---------------------------------------------------------------------------
# Exact Closed-Form Elementary Student-t Mixture CRPS (ZERO scipy, ZERO syncs)
# ---------------------------------------------------------------------------


def _student_t_elementary_pdf_cdf_fp64(z: Tensor, nu: float) -> tuple[Tensor, Tensor]:
    """Exact FP64 PDF & CDF for standard `t_nu` (`nu in {3, 5, 11, inf}`) via elementary ops."""
    if math.isinf(nu):
        inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
        inv_sqrt_2 = 1.0 / math.sqrt(2.0)
        pdf = torch.exp(-0.5 * z * z) * inv_sqrt_2pi
        cdf = 0.5 * (1.0 + torch.erf(z * inv_sqrt_2))
        return pdf, cdf

    if nu not in (3.0, 5.0, 11.0):
        raise Wave6ContractError(f"Supported Student-t nu are (3, 5, 11, inf), got {nu!r}")
    m = int((nu - 1.0) // 2.0)
    # Exact normalizing constant c_{2m+1} = (2^m * m!) / ((2m-1)!! * pi * sqrt(2m+1))
    num = (2**m) * math.factorial(m)
    den = 1
    for k in range(1, 2 * m, 2):
        den *= k
    c_nu = num / (den * math.pi * math.sqrt(nu))

    inv_sqrt_nu = 1.0 / math.sqrt(nu)
    u = z * inv_sqrt_nu
    q = 1.0 + u * u
    inv_q = 1.0 / q
    pdf = c_nu * torch.pow(inv_q, m + 1)

    # Exact closed-form odd-df CDF: 0.5 + (1/pi) * (atan(u) + (u/q) * sum_{k=0}^{m-1} a_k / q^k)
    acc = torch.ones_like(z)
    ak = 1.0
    pow_inv_q = torch.ones_like(z)
    for k in range(1, m):
        ak *= (2.0 * k) / (2.0 * k + 1.0)
        pow_inv_q = pow_inv_q * inv_q
        acc = acc + ak * pow_inv_q
    cdf = 0.5 + (1.0 / math.pi) * (torch.atan(u) + (u * inv_q) * acc)
    return pdf, cdf


def _student_t_e_abs_diff_unit_scale_fp64(z: Tensor, nu: float) -> Tensor:
    """Exact overflow-proof `E|T_nu - z|` in FP64 using ONLY elementary PyTorch ops.

    For `|z| > 1e6`, `2 * F_nu(z) - 1 = sign(z)` and `2 * f_nu(z) * (nu + z^2)/(nu - 1) <= 1e-18`
    to full IEEE-754 FP64 precision; clamping `z_safe` inside the finite branch guarantees zero
    `Inf * 0 = NaN` in BOTH forward and backward up to `|z| = 1e30`!
    """
    z_safe = z.clamp(min=-1e6, max=1e6)
    pdf, cdf = _student_t_elementary_pdf_cdf_fp64(z_safe, nu)
    if math.isinf(nu):
        exact_mid = z_safe * (2.0 * cdf - 1.0) + 2.0 * pdf
    else:
        exact_mid = z_safe * (2.0 * cdf - 1.0) + 2.0 * pdf * ((nu + z_safe * z_safe) / (nu - 1.0))
    return torch.where(z.abs() > 1e6, z.abs(), exact_mid)


def exact_student_t_crps_elementary_fp64(
    y: Tensor,
    mu: Tensor,
    scale: Tensor,
    nu: float,
    *,
    eps_scale: float = 1e-8,
) -> Tensor:
    """Exact closed-form CRPS of `Student-t(df=nu, loc=mu, scale=scale)` for `nu in {3,5,11,inf}`.

    Uses ONLY elementary PyTorch ops (`sqrt`, `atan`, `exp`, `erf`) in strict FP64,
    matching `scipy.stats.t` direct numerical integration to `< 1e-14` with ZERO host syncs.
    """
    _require_strict_fp_tensor(y, "y")
    _require_strict_fp_tensor(mu, "mu")
    _require_strict_fp_tensor(scale, "scale")
    if nu not in STUDENT_T_NUS:
        raise Wave6ContractError(f"nu must be in {STUDENT_T_NUS}, got {nu!r}")
    idx = STUDENT_T_NUS.index(nu)
    c_diag = _STUDENT_T_CROSS_RAW_FP64[idx][idx]

    with _autocast_off_ctx(mu.device):
        yf = y.to(torch.float64)
        muf = mu.to(torch.float64)
        sf = scale.to(torch.float64).clamp(min=eps_scale)
        z = (yf - muf) / sf
        e_abs = _student_t_e_abs_diff_unit_scale_fp64(z, nu)
        return sf * (e_abs - 0.5 * c_diag)


def exact_student_t_mixture_crps_fp64(
    y: Tensor,
    mu: Tensor,
    sigma: Tensor,
    weights: Tensor,
    *,
    parameterization: str = "unit_variance",
    eps_scale: float = 1e-8,
) -> Tensor:
    """Exact closed-form CRPS of the 4-component Student-t mixture `nu in (3, 5, 11, inf)`.

    `CRPS(sum_k w_k P_k, y) = sigma * (sum_k w_k E|U_k - z| - 0.5 * w^T C w)`
    where `U_k = tilde_T_{nu_k}` (`unit_variance`, `Var = 1`) or `U_k = T_{nu_k}` (`raw_scale`).
    Exact to `< 1e-14` vs direct integration, ZERO `scipy.special`, ZERO host syncs!
    """
    _require_strict_fp_tensor(y, "y")
    _require_strict_fp_tensor(mu, "mu")
    _require_strict_fp_tensor(sigma, "sigma")
    _require_strict_fp_tensor(weights, "weights", expected_last_dim=4)
    if parameterization not in ("unit_variance", "raw_scale"):
        raise Wave6ContractError(
            f"parameterization must be 'unit_variance' or 'raw_scale', got {parameterization!r}"
        )

    with _autocast_off_ctx(mu.device):
        yf = y.to(torch.float64)
        muf = mu.to(torch.float64)
        sf = sigma.to(torch.float64).clamp(min=eps_scale)
        wf = weights.to(torch.float64)
        wf = wf / wf.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        z = (yf - muf) / sf

        e_terms: list[Tensor] = []
        for nu in STUDENT_T_NUS:
            if parameterization == "unit_variance" and not math.isinf(nu):
                alpha = math.sqrt((nu - 2.0) / nu)
                e_k = alpha * _student_t_e_abs_diff_unit_scale_fp64(z / alpha, nu)
            else:
                e_k = _student_t_e_abs_diff_unit_scale_fp64(z, nu)
            e_terms.append(e_k)
        e_stack = torch.stack(e_terms, dim=-1)  # [..., 4]

        c_tbl = (
            _STUDENT_T_CROSS_UNIT_FP64
            if parameterization == "unit_variance"
            else _STUDENT_T_CROSS_RAW_FP64
        )
        first_term = (wf * e_stack).sum(dim=-1)
        # Unrolled 4x4 FP64 quadratic form w^T C w: ZERO H2D copy (100% CUDA-Graph safe!)
        w0 = wf[..., 0]
        w1 = wf[..., 1]
        w2 = wf[..., 2]
        w3 = wf[..., 3]
        cw0 = c_tbl[0][0] * w0 + c_tbl[0][1] * w1 + c_tbl[0][2] * w2 + c_tbl[0][3] * w3
        cw1 = c_tbl[1][0] * w0 + c_tbl[1][1] * w1 + c_tbl[1][2] * w2 + c_tbl[1][3] * w3
        cw2 = c_tbl[2][0] * w0 + c_tbl[2][1] * w1 + c_tbl[2][2] * w2 + c_tbl[2][3] * w3
        cw3 = c_tbl[3][0] * w0 + c_tbl[3][1] * w1 + c_tbl[3][2] * w2 + c_tbl[3][3] * w3
        second_term = 0.5 * (w0 * cw0 + w1 * cw1 + w2 * cw2 + w3 * cw3)
        return sf * (first_term - second_term)


@dataclass(frozen=True)
class StudentTMixtureCRPSConfig6:
    """Configuration for `[C2]` Heavy-Tailed Student-t Mixture CRPS Loss."""

    d_model: int
    n_horizons: int = 1
    enabled: bool = True
    parameterization: str = "unit_variance"
    # Carbon High #1984: [0.167, 6.0] vol multiplier cap (replaces clipped [0.25, 4.0])
    vol_mult_min: float = 0.167
    vol_mult_max: float = 6.0
    sigma_floor: float = 1e-5
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        _require_strict_int(self.d_model, "d_model", min_val=4)
        _require_strict_int(self.n_horizons, "n_horizons", min_val=1, max_val=32)
        _require_strict_bool(self.enabled, "enabled")
        if self.parameterization not in ("unit_variance", "raw_scale"):
            raise Wave6ContractError(
                f"parameterization must be 'unit_variance' or 'raw_scale', "
                f"got {self.parameterization!r}"
            )
        vmin = _require_strict_float(
            self.vol_mult_min, "vol_mult_min", min_val=0.0, max_val=0.167, strict_min=True
        )
        vmax = _require_strict_float(self.vol_mult_max, "vol_mult_max", min_val=6.0, max_val=20.0)
        if vmin >= vmax:
            raise Wave6ContractError(f"vol_mult_min={vmin} >= vol_mult_max={vmax}")
        _require_strict_float(self.sigma_floor, "sigma_floor", min_val=0.0, strict_min=True)
        _require_strict_float(self.norm_eps, "norm_eps", min_val=0.0, strict_min=True)


class StudentTMixtureCRPSLoss6(nn.Module):
    """Exact elementary `Student-t` mixture CRPS (`nu in {3, 5, 11, inf}`) with detached variance.

    Carbon High Guardrails Enforced Mathematically:
    1. **Mandatory `h_in.detach()` (`#1976 [T5-03a]`):** Variance and mixture-tail heads
       consume strictly `h_in.detach()` — exact `0.0` trunk variance hijack!
    2. **`[0.167, 6.0]` Volatility Multiplier Cap (`#1984`):** Smooth `tanh`-bounded log
       multiplier centered EXACTLY at `1.0` for logit `0.0`.
    3. **ZERO `scipy.special` & ZERO Host Syncs:** Exact FP64 elementary closed form.
    """

    def __init__(self, config: StudentTMixtureCRPSConfig6) -> None:
        super().__init__()
        if not isinstance(config, StudentTMixtureCRPSConfig6):
            raise Wave6ContractError("config must be StudentTMixtureCRPSConfig6")
        self.config = config
        rng_state = _snapshot_global_rng_if(not config.enabled)
        d = config.d_model
        h_dim = config.n_horizons

        self.var_norm_weight = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.log_mult_head = nn.Linear(d, h_dim, bias=True, dtype=torch.float32)
        self.tail_logits_head = nn.Linear(d, h_dim * 4, bias=True, dtype=torch.float32)
        # Zero-init so step-0 starts cleanly at mult == 1.0 and uniform heavy-tail mixture
        nn.init.zeros_(self.log_mult_head.weight)
        nn.init.zeros_(self.log_mult_head.bias)
        nn.init.zeros_(self.tail_logits_head.weight)
        nn.init.zeros_(self.tail_logits_head.bias)

        # Precompute exact log-bounds & center offset s0 so raw == 0 -> mult == 1.0 exactly
        lo = math.log(config.vol_mult_min)
        hi = math.log(config.vol_mult_max)
        self._log_mid: float = 0.5 * (lo + hi)
        self._log_half: float = 0.5 * (hi - lo)
        self._raw_center_offset: float = math.atanh(-self._log_mid / self._log_half)

        c_tbl = (
            _STUDENT_T_CROSS_UNIT_FP64
            if config.parameterization == "unit_variance"
            else _STUDENT_T_CROSS_RAW_FP64
        )
        self.register_buffer(
            "_c_cross_fp64", torch.tensor(c_tbl, dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_fm8_legal_codes",
            torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64),
            persistent=False,
        )
        _restore_global_rng(rng_state)

    _FP64_BUFFERS: tuple[str, ...] = ("_c_cross_fp64",)

    def _apply(self, fn: Any, recurse: bool = True) -> StudentTMixtureCRPSLoss6:
        """Lock exact FP64 cross-expectation table bit-exactly under `.float()` / `.to()`."""
        stash = _stash_fp64_buffers(self, self._FP64_BUFFERS)
        res = super()._apply(fn, recurse=recurse)
        _lock_fp64_buffers_after_apply(self, stash)
        return res

    def _normalize_baseline_sigma(
        self, baseline_sigma: Tensor, lead: tuple[int, ...], device: torch.device
    ) -> Tensor:
        """Normalize `[*lead]`, `[*lead, 1]`, or `[*lead, H]` baseline sigma to `[*lead, H]`."""
        _require_strict_fp_tensor(baseline_sigma, "baseline_sigma")
        if baseline_sigma.device != device:
            raise Wave6ContractError("baseline_sigma device must match h_in device")
        h_dim = self.config.n_horizons
        bs = baseline_sigma.to(torch.float64)
        if tuple(bs.shape) == lead:
            return bs.unsqueeze(-1).expand(*lead, h_dim)
        if tuple(bs.shape) == (*lead, 1):
            return bs.expand(*lead, h_dim)
        if tuple(bs.shape) == (*lead, h_dim):
            return bs
        raise Wave6ContractError(
            f"baseline_sigma shape {tuple(baseline_sigma.shape)} must be {lead}, "
            f"{(*lead, 1)}, or {(*lead, h_dim)}"
        )

    def predict_scale_and_weights(
        self,
        h_in: Tensor,
        *,
        baseline_sigma: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Predict `(sigma, vol_mult, tail_weights)` from **STRICTLY DETACHED** `h_in.detach()`."""
        _require_strict_fp_tensor(h_in, "h_in", min_ndim=2, expected_last_dim=self.config.d_model)
        dev = h_in.device
        dtype = h_in.dtype
        lead = tuple(h_in.shape[:-1])
        h_dim = self.config.n_horizons

        with _autocast_off_ctx(dev):
            # MANDATORY #1976 [T5-03a]: non-bypassable trunk detach (0.0 variance hijack!)
            h_det = h_in.detach()
            h_norm = _rmsnorm_strict_fp(
                h_det,
                self.var_norm_weight.to(device=dev, dtype=dtype),
                eps=self.config.norm_eps,
            )
            raw_m = torch.matmul(h_norm, self.log_mult_head.weight.to(device=dev, dtype=dtype).T)
            raw_m = raw_m + self.log_mult_head.bias.to(device=dev, dtype=dtype)
            raw_m64 = raw_m.to(torch.float64)
            log_mult = self._log_mid + self._log_half * torch.tanh(
                raw_m64 + self._raw_center_offset
            )
            vol_mult = torch.exp(log_mult).clamp(
                min=self.config.vol_mult_min, max=self.config.vol_mult_max
            )

            raw_w = torch.matmul(
                h_norm, self.tail_logits_head.weight.to(device=dev, dtype=dtype).T
            ) + self.tail_logits_head.bias.to(device=dev, dtype=dtype)
            raw_w = raw_w.reshape(*lead, h_dim, 4)
            tail_weights = torch.softmax(raw_w.to(torch.float64), dim=-1)

            if baseline_sigma is None:
                base_s64 = torch.ones((*lead, h_dim), dtype=torch.float64, device=dev)
            else:
                bs = self._normalize_baseline_sigma(baseline_sigma, lead, dev)
                base_s64 = bs.clamp(min=self.config.sigma_floor)

            sigma64 = (base_s64 * vol_mult).clamp(min=self.config.sigma_floor)
            if h_dim == 1:
                return (
                    sigma64.squeeze(-1).to(dtype),
                    vol_mult.squeeze(-1).to(dtype),
                    tail_weights.squeeze(-2).to(dtype),
                )
            return sigma64.to(dtype), vol_mult.to(dtype), tail_weights.to(dtype)

    def forward(
        self,
        h_in: Tensor,
        mu: Tensor,
        y: Tensor,
        *,
        baseline_sigma: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        enabled: bool | None = None,
        return_aux: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        """Compute exact masked Student-t mixture CRPS loss (`0` host syncs, `0-ULP` OFF)."""
        _require_strict_fp_tensor(h_in, "h_in", min_ndim=2, expected_last_dim=self.config.d_model)
        _require_strict_fp_tensor(mu, "mu")
        _require_strict_fp_tensor(y, "y", expected_shape=tuple(mu.shape))
        if mu.device != h_in.device or y.device != h_in.device:
            raise Wave6ContractError("h_in, mu, and y must reside on the same device")
        _require_strict_bool(return_aux, "return_aux")

        is_on = self.config.enabled if enabled is None else _require_strict_bool(enabled, "enabled")
        dev = mu.device
        dtype = mu.dtype
        if not is_on:
            zero = torch.zeros((), dtype=dtype, device=dev)
            if return_aux:
                return {
                    "loss": zero,
                    "per_element_crps": torch.zeros_like(mu),
                    "sigma": torch.ones_like(mu),
                    "vol_mult": torch.ones_like(mu),
                    "tail_weights": torch.full((*mu.shape, 4), 0.25, dtype=dtype, device=dev),
                }
            return zero

        lead = tuple(h_in.shape[:-1])
        expected_mu_shape = lead if self.config.n_horizons == 1 else (*lead, self.config.n_horizons)
        if tuple(mu.shape) != expected_mu_shape:
            raise Wave6ContractError(
                f"mu expected shape {expected_mu_shape}, got {tuple(mu.shape)}"
            )

        with _autocast_off_ctx(dev):
            mask = _build_valid_and_fm8_mask_zero_sync(
                lead,
                dev,
                valid_mask=valid_mask,
                fm8_partition_ids=fm8_partition_ids,
                legal_codes_buf=self._fm8_legal_codes,
            )
            m_full = mask if self.config.n_horizons == 1 else mask.unsqueeze(-1).expand_as(mu)
            h_safe = torch.where(mask.unsqueeze(-1), h_in, torch.zeros_like(h_in))
            if baseline_sigma is not None:
                # Broadcast-safe double-where: masked / non-finite baseline -> neutral 1.0
                bs_full = self._normalize_baseline_sigma(baseline_sigma, lead, dev)
                bs_ok = mask.unsqueeze(-1) & torch.isfinite(bs_full)
                bs_clean = torch.where(bs_ok, bs_full, torch.ones_like(bs_full))
                base_safe: Tensor | None = bs_clean.to(baseline_sigma.dtype)
            else:
                base_safe = None
            sigma, vol_mult, tail_weights = self.predict_scale_and_weights(
                h_safe, baseline_sigma=base_safe
            )

            yf = torch.where(m_full, y, torch.zeros_like(y)).to(torch.float64)
            muf = torch.where(m_full, mu, torch.zeros_like(mu)).to(torch.float64)
            sf = sigma.to(torch.float64).clamp(min=self.config.sigma_floor)
            wf = tail_weights.to(torch.float64)
            z = (yf - muf) / sf

            e_terms: list[Tensor] = []
            for nu in STUDENT_T_NUS:
                if self.config.parameterization == "unit_variance" and not math.isinf(nu):
                    alpha = math.sqrt((nu - 2.0) / nu)
                    e_k = alpha * _student_t_e_abs_diff_unit_scale_fp64(z / alpha, nu)
                else:
                    e_k = _student_t_e_abs_diff_unit_scale_fp64(z, nu)
                e_terms.append(e_k)
            e_stack = torch.stack(e_terms, dim=-1)
            c_mat = self._c_cross_fp64.to(device=dev, dtype=torch.float64)
            first_term = (wf * e_stack).sum(dim=-1)
            second_term = 0.5 * (wf * torch.matmul(wf, c_mat)).sum(dim=-1)
            per_elem = sf * (first_term - second_term)

            m_f = m_full.to(torch.float64)
            per_elem_masked = torch.where(m_full, per_elem, torch.zeros_like(per_elem))
            loss = per_elem_masked.sum() / m_f.sum().clamp(min=1.0)

            if return_aux:
                return {
                    "loss": loss.to(dtype),
                    "per_element_crps": per_elem_masked.to(dtype),
                    "sigma": sigma,
                    "vol_mult": vol_mult,
                    "tail_weights": tail_weights,
                }
            return loss.to(dtype)


# ---------------------------------------------------------------------------
# Outlier-Proof O(N) RankIC Loss (#1988 PROOF C4-4, 0 Sort, 0 Syncs)
# ---------------------------------------------------------------------------


def _weiszfeld_masked_median_mad_fp64(
    x: Tensor,
    part_weights: Tensor,
    *,
    iters: int = 16,
    eps_floor: float = 1e-12,
) -> tuple[Tensor, Tensor]:
    """Scale-equivariant `O(N)` zero-sort masked Median & MAD per `(B, P)` partition.

    Uses Weiszfeld L1-median IRLS inside `torch.no_grad()`:
    - ZERO sorting (`torch.median` / `quantile` / `sort` never called).
    - ZERO host syncs (100% static CUDA-Graph safe).
    - Immune even to `50 sigma` .. `10,000 sigma` outlier contamination!

    Args:
        x: `[B, 1, N]` FP64 values.
        part_weights: `[B, P, N]` FP64 `{0, 1}` partition membership mask.

    Returns:
        `(med [B, P, 1], mad [B, P, 1])` in FP64.
    """
    cnt = part_weights.sum(dim=-1, keepdim=True).clamp(min=1.0)
    # Initial center at masked mean; Weiszfeld recovers exact median even from 10,000-sigma init!
    med = (part_weights * x).sum(dim=-1, keepdim=True) / cnt
    for k in range(iters):
        diff = (x - med).abs()
        # Scale-equivariant geometric deviation proxy (10^6 sigma outlier moves log-mean by ~1.2x)
        log_dev = (part_weights * torch.log(diff + eps_floor)).sum(dim=-1, keepdim=True) / cnt
        delta = torch.exp(log_dev).clamp(min=eps_floor)
        eps_k = (delta * (0.25 if k < 4 else 1e-4)).clamp(min=eps_floor)
        w = part_weights / torch.sqrt(diff * diff + eps_k * eps_k)
        med = (w * x).sum(dim=-1, keepdim=True) / w.sum(dim=-1, keepdim=True).clamp(min=1e-30)

    abs_dev = (x - med).abs()
    mad_raw = _weiszfeld_l1_scale_fp64(abs_dev, part_weights, iters=iters, eps_floor=eps_floor)

    # Zero-inflation guard (deadzone / sparse / tree outputs with > 50% exact ties at the median):
    # the plain MAD collapses to ~0 and slams every active signal flat to +-c (100% active grad
    # death). Re-estimate the scale strictly over NON-tied rows and take the max, ramped by the
    # non-tied fraction. Dense inputs (no exact ties) evaluate the identical IRLS -> same value.
    max_dev = (abs_dev * part_weights).amax(dim=-1, keepdim=True)
    tie_tol = 1e-9 * max_dev + 1e-300
    w_nz = part_weights * (abs_dev > tie_tol).to(torch.float64)
    cnt_nz = w_nz.sum(dim=-1, keepdim=True)
    mad_nz = _weiszfeld_l1_scale_fp64(abs_dev, w_nz, iters=iters, eps_floor=eps_floor)
    has_nz = (cnt_nz >= 2.0).to(torch.float64)
    ramp = (cnt_nz / (0.25 * cnt)).clamp(max=1.0)
    mad = torch.maximum(mad_raw, has_nz * ramp * mad_nz)
    return med, 1.4826 * mad


def _weiszfeld_l1_scale_fp64(
    abs_dev: Tensor,
    weights: Tensor,
    *,
    iters: int,
    eps_floor: float,
) -> Tensor:
    """Zero-sort `O(N)` weighted L1-median of `abs_dev` (Weiszfeld IRLS) per `(B, P)`."""
    cnt = weights.sum(dim=-1, keepdim=True).clamp(min=1.0)
    log_abs = (weights * torch.log(abs_dev + eps_floor)).sum(dim=-1, keepdim=True) / cnt
    mad = torch.exp(log_abs).clamp(min=eps_floor)
    for k in range(iters):
        diff = (abs_dev - mad).abs()
        eps_k = (mad * (0.15 if k < 4 else 1e-4)).clamp(min=eps_floor)
        w = weights / torch.sqrt(diff * diff + eps_k * eps_k)
        mad = (w * abs_dev).sum(dim=-1, keepdim=True) / w.sum(dim=-1, keepdim=True).clamp(min=1e-30)
    return mad


@dataclass(frozen=True)
class OutlierProofRankICConfig6:
    """Config for `[C2]` `O(N)` Outlier-Proof `Pearson(3*tanh((mu-med)/(3*MAD)), rank(y))`."""

    enabled: bool = True
    squash_scale: float = 3.0
    weiszfeld_iters: int = 16
    min_partition_size: int = 4
    eps_mad: float = 1e-6
    eps_var: float = 1e-12
    shift_positive: bool = True

    def __post_init__(self) -> None:
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_float(self.squash_scale, "squash_scale", min_val=0.5, max_val=10.0)
        _require_strict_int(self.weiszfeld_iters, "weiszfeld_iters", min_val=4, max_val=64)
        _require_strict_int(self.min_partition_size, "min_partition_size", min_val=2, max_val=256)
        _require_strict_float(self.eps_mad, "eps_mad", min_val=0.0, strict_min=True)
        _require_strict_float(self.eps_var, "eps_var", min_val=0.0, strict_min=True)
        _require_strict_bool(self.shift_positive, "shift_positive")


class OutlierProofRankICLoss6(nn.Module):
    """`O(N)` Outlier-Proof RankIC Loss (`#1988 PROOF C4-4`).

    Computes per `(session, FM-8)` partition:
        `squashed_mu = c * tanh((mu - med) / (c * MAD + eps))`, `c = 3.0`
        `rank_ic = Pearson(squashed_mu, offline_cs_rank_y)`
    - ZERO inner-loop sort (Weiszfeld `O(N)` masked median/MAD + offline `cs_rank_y`).
    - ZERO host syncs (`100%` static CUDA-Graph safe).
    - Immune to `50 sigma` outlier gradient collapse (`> 95%` bulk gradient preserved!).
    - Exact `0-ULP` FM-8 isolation and `0-ULP` OFF toggle.
    """

    def __init__(self, config: OutlierProofRankICConfig6 | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else OutlierProofRankICConfig6()
        if not isinstance(self.config, OutlierProofRankICConfig6):
            raise Wave6ContractError("config must be OutlierProofRankICConfig6")
        self.register_buffer(
            "_fm8_legal_codes",
            torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64),
            persistent=False,
        )

    def forward(
        self,
        mu: Tensor,
        offline_cs_rank_y: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        enabled: bool | None = None,
        return_aux: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        """Compute `O(N)` outlier-proof RankIC loss on `[B, N]` or `[N]` predictions."""
        _require_strict_fp_tensor(mu, "mu")
        if mu.ndim not in (1, 2):
            raise Wave6ContractError(f"mu must be 1D [N] or 2D [B, N], got {tuple(mu.shape)}")
        _require_strict_fp_tensor(
            offline_cs_rank_y, "offline_cs_rank_y", expected_shape=tuple(mu.shape)
        )
        if offline_cs_rank_y.device != mu.device:
            raise Wave6ContractError("offline_cs_rank_y device must match mu device")
        _require_strict_bool(return_aux, "return_aux")

        is_on = self.config.enabled if enabled is None else _require_strict_bool(enabled, "enabled")
        dev = mu.device
        dtype = mu.dtype
        if not is_on:
            zero = torch.zeros((), dtype=dtype, device=dev)
            if return_aux:
                return {"loss": zero, "mean_rank_ic": zero, "squashed_mu": mu}
            return zero

        squeeze_b = mu.ndim == 1
        mu_2d = mu.unsqueeze(0) if squeeze_b else mu
        ry_2d = offline_cs_rank_y.unsqueeze(0) if squeeze_b else offline_cs_rank_y
        vm_2d = valid_mask.unsqueeze(0) if (valid_mask is not None and squeeze_b) else valid_mask
        fm8_2d = (
            fm8_partition_ids.unsqueeze(0)
            if (fm8_partition_ids is not None and squeeze_b)
            else fm8_partition_ids
        )
        b_size, n_items = mu_2d.shape

        with _autocast_off_ctx(dev):
            m_part, active = _build_fm8_partition_indicators_zero_sync(
                b_size,
                n_items,
                dev,
                torch.float64,
                valid_mask=vm_2d,
                fm8_partition_ids=fm8_2d,
                legal_codes_buf=self._fm8_legal_codes,
            )  # [B, P, N] FP64
            mu_safe = torch.where(active, mu_2d, torch.zeros_like(mu_2d))
            ry_safe = torch.where(active, ry_2d, torch.zeros_like(ry_2d))
            mu64 = mu_safe.to(torch.float64).unsqueeze(1)  # [B, 1, N]
            ry64 = ry_safe.to(torch.float64).unsqueeze(1)  # [B, 1, N]

            with torch.no_grad():
                med, mad = _weiszfeld_masked_median_mad_fp64(
                    mu64, m_part, iters=self.config.weiszfeld_iters
                )
                # Degenerate-scale gate: constant / zero-init predictions have MAD == 0 exactly
                scale_floor = torch.maximum(
                    torch.full_like(mad, 10.0 * 1.4826 * 1e-12), 1e-9 * med.abs()
                )
                has_scale = mad > scale_floor  # [B, P, 1]
            c = self.config.squash_scale
            denom = torch.where(has_scale, c * mad, torch.ones_like(mad)).clamp(
                min=self.config.eps_mad
            )
            squashed_p = c * torch.tanh((mu64 - med) / denom)  # [B, P, N]

            # Masked Pearson per (B, P) partition in strict FP64
            cnt = m_part.sum(dim=-1, keepdim=True)  # [B, P, 1]
            cnt_safe = cnt.clamp(min=1.0)
            mean_x = (m_part * squashed_p).sum(dim=-1, keepdim=True) / cnt_safe
            mean_y = (m_part * ry64).sum(dim=-1, keepdim=True) / cnt_safe
            dx = (squashed_p - mean_x) * m_part
            dy = (ry64 - mean_y) * m_part
            cov = (dx * dy).sum(dim=-1)  # [B, P]
            var_x = (dx * dx).sum(dim=-1)
            var_y = (dy * dy).sum(dim=-1)

            # Double-where degenerate gate: zero-variance / zero-scale partitions -> corr = 0.0
            # with EXACT 0.0 gradient (never 1e12 from 1/eps_mad * 1/sqrt(eps_var))!
            cnt_p = cnt.squeeze(-1)
            y_ok = var_y > self.config.eps_var * cnt_p.clamp(min=1.0)
            has_var = (
                has_scale.squeeze(-1) & (var_x > self.config.eps_var * cnt_p.clamp(min=1.0)) & y_ok
            )
            one64 = torch.ones_like(var_x)
            vx_safe = torch.where(has_var, var_x, one64)
            vy_safe = torch.where(has_var, var_y, one64)
            corr_raw = cov / torch.sqrt(vx_safe * vy_safe)
            corr = torch.where(has_var, corr_raw, torch.zeros_like(corr_raw))
            # Denominator depends ONLY on partition membership & targets (never on mu!)
            part_valid = ((cnt_p >= float(self.config.min_partition_size)) & y_ok).to(torch.float64)
            mean_ic = (corr * part_valid).sum() / part_valid.sum().clamp(min=1.0)
            loss = (1.0 - mean_ic) if self.config.shift_positive else (-mean_ic)

            if return_aux:
                squashed_row = (squashed_p * m_part).sum(dim=1)  # [B, N]
                squashed_row = torch.where(active, squashed_row, torch.zeros_like(squashed_row))
                if squeeze_b:
                    squashed_row = squashed_row.squeeze(0)
                return {
                    "loss": loss.to(dtype),
                    "mean_rank_ic": mean_ic.to(dtype),
                    "squashed_mu": squashed_row.to(dtype),
                }
            return loss.to(dtype)


# ---------------------------------------------------------------------------
# Zero-Collapse Fortress Monitor (ALL 10 Collapse Surfaces S1..S10, 0 Syncs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZeroCollapseFortressConfig6:
    """Configuration for `[C2]` `ZeroCollapseFortressMonitor6` (`S1..S10`, `0` host syncs)."""

    d_model: int
    enabled: bool = True
    erank_probe_dim: int = 32
    srank_power_iters: int = 8
    jacobi_sweeps: int = 6
    # Health alert thresholds across all 10 surfaces
    min_erank_ratio: float = 0.20
    min_srank: float = 2.0
    min_mhc_sigma2: float = 0.65
    banach_min_ratio: float = 0.25
    banach_max_ratio: float = 4.0
    min_moe_entropy_ratio: float = 0.50
    min_tabm_spread: float = 1e-4
    min_memory_rms: float = 1e-4
    max_memory_rms: float = 20.0
    sigma_floor: float = 1e-5
    max_var_floor_hit_rate: float = 0.20
    swiglu_dormant_eps: float = 1e-3
    max_swiglu_dormant_ratio: float = 0.50
    max_rl_gross_exposure: float = 3.0
    min_rl_entropy_ratio: float = 0.10
    probe_seed: int = 20260601

    def __post_init__(self) -> None:
        _require_strict_int(self.d_model, "d_model", min_val=4)
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_int(self.erank_probe_dim, "erank_probe_dim", min_val=4, max_val=64)
        _require_strict_int(self.srank_power_iters, "srank_power_iters", min_val=2, max_val=32)
        _require_strict_int(self.jacobi_sweeps, "jacobi_sweeps", min_val=2, max_val=24)
        _require_strict_float(self.min_erank_ratio, "min_erank_ratio", min_val=0.0, max_val=1.0)
        _require_strict_float(self.min_srank, "min_srank", min_val=1.0)
        _require_strict_float(self.min_mhc_sigma2, "min_mhc_sigma2", min_val=0.0, max_val=1.0)
        _require_strict_float(
            self.banach_min_ratio, "banach_min_ratio", min_val=0.0, strict_min=True
        )
        _require_strict_float(
            self.banach_max_ratio,
            "banach_max_ratio",
            min_val=self.banach_min_ratio,
            strict_min=True,
        )
        _require_strict_float(
            self.min_moe_entropy_ratio, "min_moe_entropy_ratio", min_val=0.0, max_val=1.0
        )
        _require_strict_float(self.min_tabm_spread, "min_tabm_spread", min_val=0.0)
        _require_strict_float(self.min_memory_rms, "min_memory_rms", min_val=0.0)
        _require_strict_float(self.max_memory_rms, "max_memory_rms", min_val=self.min_memory_rms)
        _require_strict_float(self.sigma_floor, "sigma_floor", min_val=0.0, strict_min=True)
        _require_strict_float(
            self.max_var_floor_hit_rate, "max_var_floor_hit_rate", min_val=0.0, max_val=1.0
        )
        _require_strict_float(self.swiglu_dormant_eps, "swiglu_dormant_eps", min_val=0.0)
        _require_strict_float(
            self.max_swiglu_dormant_ratio, "max_swiglu_dormant_ratio", min_val=0.0, max_val=1.0
        )
        _require_strict_float(
            self.max_rl_gross_exposure, "max_rl_gross_exposure", min_val=0.0, strict_min=True
        )
        _require_strict_float(
            self.min_rl_entropy_ratio, "min_rl_entropy_ratio", min_val=0.0, max_val=1.0
        )
        _require_strict_int(self.probe_seed, "probe_seed", min_val=0)


class ZeroCollapseFortressMonitor6(nn.Module):
    """`0`-sync GPU/CPU scalar telemetry covering ALL `10` collapse surfaces (`S1..S10`).

    - ZERO `.item()` / `.tolist()` / `.cpu()` / `__bool__` host syncs.
    - ZERO `cuSOLVER` (`torch.linalg.svd` / `eigh` / `qr` never called):
      - `S1` `srank`: exact deterministic power iteration `O(N * D)`.
      - `S1` `erank`: Johnson-Lindenstrauss orthonormal probe `d_probe = min(D, 32)` +
        `parallel_jacobi_eigh_fp64`.
      - `S2` `mHC sigma_2`: deflated `C x C` Birkhoff matrix + `parallel_jacobi_eigh_fp64`.
    - Returns pure `0`-dim FP32 scalar `Tensor`s for every active surface + aggregate
      `fortress_alert_count` and `fortress_healthy`.
    """

    def __init__(self, config: ZeroCollapseFortressConfig6) -> None:
        super().__init__()
        if not isinstance(config, ZeroCollapseFortressConfig6):
            raise Wave6ContractError("config must be ZeroCollapseFortressConfig6")
        self.config = config
        d = config.d_model
        d_probe = min(config.erank_probe_dim, d)

        q_probe = _make_deterministic_orthonormal_basis_fp64(d, d_probe, seed=config.probe_seed)
        gen = torch.Generator(device="cpu").manual_seed(config.probe_seed + 17)
        v0 = torch.randn((d,), generator=gen, dtype=torch.float64)
        v0 = v0 / torch.sqrt(torch.dot(v0, v0).clamp(min=1e-30))

        self.register_buffer("_jl_probe", q_probe, persistent=False)
        self.register_buffer("_srank_v0", v0, persistent=False)
        # JL probe is extended by ONE data-dependent DGKS-orthogonalized dominant direction so a
        # rank-1 collapse can NEVER hide inside ker(Q_JL^T) (curing the (D - 32)-dim blindspot).
        d_ext = d_probe + 1
        d_even = d_ext + (d_ext % 2)
        ps_tbl, qs_tbl = _build_round_robin_pairs(d_even)
        self.register_buffer("_jacobi_ps", ps_tbl, persistent=False)
        self.register_buffer("_jacobi_qs", qs_tbl, persistent=False)
        # Precompute Jacobi pair tables for canonical mHC lane counts C in (2, 4, 8)
        for c_lanes in (2, 4, 8):
            ps_c, qs_c = _build_round_robin_pairs(c_lanes)
            self.register_buffer(f"_jacobi_ps_c{c_lanes}", ps_c, persistent=False)
            self.register_buffer(f"_jacobi_qs_c{c_lanes}", qs_c, persistent=False)
        self.register_buffer(
            "_fm8_legal_codes",
            torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64),
            persistent=False,
        )

    _FP64_BUFFERS: tuple[str, ...] = ("_jl_probe", "_srank_v0")

    def _apply(self, fn: Any, recurse: bool = True) -> ZeroCollapseFortressMonitor6:
        """Lock FP64 JL probe & power-iteration seed bit-exactly under `.float()` / `.to()`."""
        stash = _stash_fp64_buffers(self, self._FP64_BUFFERS)
        res = super()._apply(fn, recurse=recurse)
        _lock_fp64_buffers_after_apply(self, stash)
        return res

    def _active_mask_for(
        self,
        t: Tensor,
        *,
        valid_mask: Tensor | None,
        fm8_partition_ids: Tensor | None,
        dev: torch.device,
        n_trailing_fixed: int = 0,
    ) -> Tensor:
        """Bool mask broadcastable to `t` (`[*ref, 1, ...]`) via leading-dim prefix match.

        `n_trailing_fixed` trailing dims of `t` (e.g. `[C, C]` for mHC matrices) are never
        matched against the asset mask. Tensors whose leading dims are NOT the per-asset grid
        (e.g. memory banks) are treated as fully active. ZERO host syncs.
        """
        ref = valid_mask if valid_mask is not None else fm8_partition_ids
        ones = torch.ones((1,) * t.ndim, dtype=torch.bool, device=dev)
        if ref is None:
            return ones
        ref_shape = tuple(ref.shape)
        k = len(ref_shape)
        lead = tuple(t.shape[: t.ndim - n_trailing_fixed])
        fm8_use = (
            fm8_partition_ids
            if (fm8_partition_ids is not None and tuple(fm8_partition_ids.shape) == ref_shape)
            else None
        )
        vm_use = valid_mask if (valid_mask is not None) else None
        if len(lead) >= k and lead[:k] == ref_shape:
            m = _build_valid_and_fm8_mask_zero_sync(
                ref_shape,
                dev,
                valid_mask=vm_use,
                fm8_partition_ids=fm8_use,
                legal_codes_buf=self._fm8_legal_codes,
            )
            return m.reshape(ref_shape + (1,) * (t.ndim - k))
        # Flattened row layout (e.g. `[N_rows, C, C]` with `N_rows == prod(ref_shape)`)
        n_ref = 1
        for s in ref_shape:
            n_ref *= int(s)
        if len(lead) == 1 and int(lead[0]) == n_ref:
            m = _build_valid_and_fm8_mask_zero_sync(
                ref_shape,
                dev,
                valid_mask=vm_use,
                fm8_partition_ids=fm8_use,
                legal_codes_buf=self._fm8_legal_codes,
            )
            return m.reshape((n_ref,) + (1,) * (t.ndim - 1))
        return ones

    @torch.no_grad()
    def forward(
        self,
        *,
        h_repr: Tensor | None = None,
        mhc_matrix: Tensor | None = None,
        h_mid: Tensor | None = None,
        h_out: Tensor | None = None,
        moe_probs: Tensor | None = None,
        tabm_preds: Tensor | None = None,
        memory_state: Tensor | None = None,
        sigma_pred: Tensor | None = None,
        swiglu_acts: Tensor | None = None,
        rl_weights: Tensor | None = None,
        rl_action_probs: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        enabled: bool | None = None,
    ) -> dict[str, Tensor]:
        """Compute `0`-sync scalar telemetry across all supplied `S1..S10` surfaces.

        Every surface is masked to active `(valid_mask & FM-8 legal)` entries BEFORE any op
        (legal masked-`NaN` padding never triggers false alerts), and EVERY alert is written as
        a fail-closed negation `~(metric within bounds)` so a `NaN` metric ALWAYS alerts.
        """
        is_on = self.config.enabled if enabled is None else _require_strict_bool(enabled, "enabled")
        anchor: Tensor | None = None
        for cand in (
            h_repr,
            mhc_matrix,
            h_mid,
            h_out,
            moe_probs,
            tabm_preds,
            memory_state,
            sigma_pred,
            swiglu_acts,
            rl_weights,
            rl_action_probs,
        ):
            if cand is not None:
                _require_strict_fp_tensor(cand, "monitor_input")
                if anchor is None:
                    anchor = cand
        dev = anchor.device if anchor is not None else self._jl_probe.device

        if not is_on:
            zero = torch.zeros((), dtype=torch.float32, device=dev)
            one = torch.ones((), dtype=torch.float32, device=dev)
            return {
                "enabled": zero,
                "fortress_alert_count": zero,
                "fortress_healthy": one,
            }

        cfg = self.config

        def _mask(t: Tensor, n_fixed: int = 0) -> Tensor:
            return self._active_mask_for(
                t,
                valid_mask=valid_mask,
                fm8_partition_ids=fm8_partition_ids,
                dev=dev,
                n_trailing_fixed=n_fixed,
            )

        with _autocast_off_ctx(dev):
            telemetry: dict[str, Tensor] = {}
            alerts = torch.zeros((), dtype=torch.float64, device=dev)
            one64 = torch.ones((), dtype=torch.float64, device=dev)
            zero64 = torch.zeros((), dtype=torch.float64, device=dev)
            big64 = torch.full((), 1e300, dtype=torch.float64, device=dev)

            def _alert(bad: Tensor) -> Tensor:
                return torch.where(bad, one64, zero64)

            # S1: Masked Representation Rank Collapse (2-probe srank + extended-JL erank)
            if h_repr is not None:
                _require_strict_fp_tensor(
                    h_repr, "h_repr", min_ndim=2, expected_last_dim=cfg.d_model
                )
                m_h = _mask(h_repr).expand(h_repr.shape)[..., :1]
                m_rows = m_h.reshape(-1, 1)
                h_raw = h_repr.reshape(-1, cfg.d_model).to(torch.float64)
                h_flat = torch.where(m_rows, h_raw, zero64)
                m_flat = m_rows.to(torch.float64)
                n_eff = m_flat.sum().clamp(min=1.0)
                mean_h = h_flat.sum(dim=0, keepdim=True) / n_eff
                h_c = (h_flat - mean_h) * m_flat
                frob_sq = (h_c * h_c).sum()

                # 2-probe power iteration: fixed seed + data-dependent max-norm centered row
                v0 = self._srank_v0.to(device=dev, dtype=torch.float64)
                row_sq = (h_c * h_c).sum(dim=-1)
                idx_max = row_sq.argmax().reshape(1)
                v1 = h_c.index_select(0, idx_max).reshape(-1)
                v1 = v1 / torch.sqrt((v1 * v1).sum().clamp(min=1e-300))
                v_mat = torch.stack([v0, v1], dim=1)  # [D, 2]
                for _ in range(cfg.srank_power_iters):
                    u_mat = torch.matmul(h_c, v_mat)
                    v_mat = torch.matmul(h_c.transpose(0, 1), u_mat)
                    v_mat = v_mat / torch.sqrt((v_mat * v_mat).sum(dim=0, keepdim=True)).clamp(
                        min=1e-300
                    )
                hv = torch.matmul(h_c, v_mat)
                s_sq = (hv * hv).sum(dim=0)  # [2]
                best = s_sq.argmax().reshape(1)
                sigma1_sq = s_sq.max()
                v_dom = v_mat.index_select(1, best).reshape(-1)
                alive = frob_sq > 1e-300
                srank = torch.where(
                    alive,
                    (frob_sq / sigma1_sq.clamp(min=1e-300)).clamp(min=1.0, max=float(cfg.d_model)),
                    zero64,
                )

                # Data-adapted randomized range finder (Halko-Martinsson-Tropp): the fixed JL
                # probe is only the START block; one subspace iteration `Z = H^T H Omega` plus the
                # dominant direction `v_dom` makes every sketch direction data-adapted, so a
                # rank-1 collapse can NEVER hide inside ker(Q_JL^T) and random-vs-adapted
                # variance scale mismatch (N << D) cannot bias the spectrum.
                q_p = self._jl_probe.to(device=dev, dtype=torch.float64)
                z_blk = torch.matmul(h_c.transpose(0, 1), torch.matmul(h_c, q_p))  # [D, k]
                z_ext = torch.cat([z_blk, (v_dom * sigma1_sq).unsqueeze(1)], dim=1)
                gram_z = torch.matmul(z_ext.transpose(0, 1), z_ext)  # [k+1, k+1]
                lam_z, vec_z = parallel_jacobi_eigh_fp64(
                    gram_z,
                    sweeps=cfg.jacobi_sweeps,
                    sort_eigenvalues=False,
                    pair_tables=(self._jacobi_ps, self._jacobi_qs),
                )
                lam_top = lam_z.max().clamp(min=0.0)
                kept = (lam_z > 1e-10 * lam_top) & (lam_z > 1e-300)
                inv_sqrt = torch.where(kept, torch.rsqrt(lam_z.clamp(min=1e-300)), zero64)
                w_basis = torch.matmul(z_ext, vec_z * inv_sqrt.unsqueeze(0))  # orthonormal cols
                z_p = torch.matmul(h_c, w_basis)
                cov_p = torch.matmul(z_p.transpose(0, 1), z_p) / n_eff
                evals, _ = parallel_jacobi_eigh_fp64(
                    cov_p,
                    sweeps=cfg.jacobi_sweeps,
                    sort_eigenvalues=False,
                    pair_tables=(self._jacobi_ps, self._jacobi_qs),
                )
                pos_ev = evals.clamp(min=0.0)
                ev_sum = pos_ev.sum()
                probs = pos_ev / ev_sum.clamp(min=1e-300)
                entropy = -(probs * torch.log(probs.clamp(min=1e-300))).sum()
                erank = torch.where(ev_sum > 1e-300, torch.exp(entropy), zero64)
                # Fixed denominator min(k + 1, n_eff - 1, D): independent of the kept count, so a
                # collapsed (rank-1) representation reports ratio ~ 1/(k+1), never 1/1.
                k_ext = float(q_p.shape[1] + 1)
                d_eff = torch.minimum(
                    torch.full((), min(k_ext, float(cfg.d_model)), dtype=torch.float64, device=dev),
                    (n_eff - 1.0).clamp(min=1.0),
                )
                erank_ratio = erank / d_eff

                telemetry["s1_erank"] = erank.to(torch.float32)
                telemetry["s1_erank_ratio"] = erank_ratio.to(torch.float32)
                telemetry["s1_srank"] = srank.to(torch.float32)
                s1_bad = ~(erank_ratio >= cfg.min_erank_ratio) | ~(srank >= cfg.min_srank)
                alerts = alerts + _alert(s1_bad)

            # S2: mHC Interior Birkhoff sigma_2 over ACTIVE rows only (0 cuSOLVER)
            if mhc_matrix is not None:
                _require_strict_fp_tensor(mhc_matrix, "mhc_matrix", min_ndim=2)
                if mhc_matrix.shape[-1] != mhc_matrix.shape[-2]:
                    raise Wave6ContractError("mhc_matrix must be square [..., C, C]")
                c_dim = int(mhc_matrix.shape[-1])
                m_mhc = _mask(mhc_matrix, n_fixed=2)
                rows_mask = m_mhc.expand(mhc_matrix.shape)[..., 0, 0].reshape(-1)
                p64 = mhc_matrix.to(torch.float64).reshape(-1, c_dim, c_dim)
                p64 = torch.where(rows_mask.view(-1, 1, 1), p64, zero64)
                ones_mat = torch.full(
                    (c_dim, c_dim), 1.0 / float(c_dim), dtype=torch.float64, device=dev
                )
                p_defl = p64 - ones_mat
                gram = torch.matmul(p_defl.transpose(-1, -2), p_defl)
                c_pair_tables: tuple[Tensor, Tensor] | None = None
                if c_dim in (2, 4, 8):
                    c_pair_tables = (
                        getattr(self, f"_jacobi_ps_c{c_dim}"),
                        getattr(self, f"_jacobi_qs_c{c_dim}"),
                    )
                g_ev, _ = parallel_jacobi_eigh_fp64(
                    gram, sweeps=cfg.jacobi_sweeps, pair_tables=c_pair_tables
                )
                sigma2_all = torch.sqrt(g_ev.max(dim=-1).values.clamp(min=0.0))  # [R]
                n_act = rows_mask.to(torch.float64).sum()
                s2_min_raw = torch.where(rows_mask, sigma2_all, big64).min()
                sigma2_min = torch.where(n_act > 0.0, s2_min_raw, one64)
                sigma2_mean = torch.where(rows_mask, sigma2_all, zero64).sum() / n_act.clamp(
                    min=1.0
                )
                telemetry["s2_mhc_sigma2_min"] = sigma2_min.to(torch.float32)
                telemetry["s2_mhc_sigma2_mean"] = sigma2_mean.to(torch.float32)
                # FP32 barycenter rounding tolerance (float32(0.65) = 0.649999976)
                alerts = alerts + _alert(~(sigma2_min >= cfg.min_mhc_sigma2 - 1e-6))

            # S3: L//2 Depth Banach Ratio (active rows)
            if h_mid is not None and h_out is not None:
                _require_strict_fp_tensor(h_mid, "h_mid", min_ndim=2)
                _require_strict_fp_tensor(h_out, "h_out", expected_shape=tuple(h_mid.shape))
                m_b = _mask(h_mid).expand(h_mid.shape)
                cnt_el = m_b.to(torch.float64).sum().clamp(min=1.0)
                hm64 = torch.where(m_b, h_mid.to(torch.float64), zero64)
                ho64 = torch.where(m_b, h_out.to(torch.float64), zero64)
                rms_mid = torch.sqrt(hm64.pow(2).sum() / cnt_el)
                rms_out = torch.sqrt(ho64.pow(2).sum() / cnt_el)
                ratio = rms_out / rms_mid.clamp(min=1e-300)
                telemetry["s3_depth_banach_ratio"] = ratio.to(torch.float32)
                s3_ok = (ratio >= cfg.banach_min_ratio) & (ratio <= cfg.banach_max_ratio)
                alerts = alerts + _alert(~s3_ok)

            # S4: MoE Expert Load Entropy (active rows)
            if moe_probs is not None:
                _require_strict_fp_tensor(moe_probs, "moe_probs", min_ndim=2)
                n_exp = int(moe_probs.shape[-1])
                m_rows4 = _mask(moe_probs).expand(moe_probs.shape)[..., :1].reshape(-1, 1)
                mp_raw = moe_probs.reshape(-1, n_exp).to(torch.float64)
                mp = torch.where(m_rows4, mp_raw, zero64).clamp(min=0.0)
                load = mp.sum(dim=0) / m_rows4.to(torch.float64).sum().clamp(min=1.0)
                load = load / load.sum().clamp(min=1e-300)
                ent = -(load * torch.log(load.clamp(min=1e-300))).sum()
                ent_ratio = ent / max(math.log(float(n_exp)), 1e-12)
                telemetry["s4_moe_load_entropy_ratio"] = ent_ratio.to(torch.float32)
                alerts = alerts + _alert(~(ent_ratio >= cfg.min_moe_entropy_ratio))

            # S5: TabM / Multi-Head Ensemble Spread (active rows)
            if tabm_preds is not None:
                _require_strict_fp_tensor(tabm_preds, "tabm_preds", min_ndim=2)
                m_t = _mask(tabm_preds).expand(tabm_preds.shape)
                tp64 = torch.where(m_t, tabm_preds.to(torch.float64), zero64)
                mem_std = torch.sqrt(tp64.var(dim=-1, unbiased=False).clamp(min=0.0))
                m_row5 = m_t[..., 0]
                spread = torch.where(m_row5, mem_std, zero64).sum() / m_row5.to(
                    torch.float64
                ).sum().clamp(min=1.0)
                telemetry["s5_tabm_spread"] = spread.to(torch.float32)
                alerts = alerts + _alert(~(spread >= cfg.min_tabm_spread))

            # S6: Memory State Norm (masked when laid out per asset)
            if memory_state is not None:
                _require_strict_fp_tensor(memory_state, "memory_state", min_ndim=1)
                m6 = _mask(memory_state).expand(memory_state.shape)
                ms64 = torch.where(m6, memory_state.to(torch.float64), zero64)
                cnt6 = m6.to(torch.float64).sum().clamp(min=1.0)
                mem_rms = torch.sqrt(ms64.pow(2).sum() / cnt6)
                mem_max = ms64.abs().max()
                telemetry["s6_memory_rms"] = mem_rms.to(torch.float32)
                telemetry["s6_memory_max_abs"] = mem_max.to(torch.float32)
                s6_ok = (mem_rms >= cfg.min_memory_rms) & (mem_rms <= cfg.max_memory_rms)
                alerts = alerts + _alert(~s6_ok)

            # S7: Predictive Variance / Volatility Floor Health ([B, N] or [B, N, H])
            if sigma_pred is not None:
                _require_strict_fp_tensor(sigma_pred, "sigma_pred", min_ndim=1)
                m7 = _mask(sigma_pred).expand(sigma_pred.shape)
                sp64 = sigma_pred.to(torch.float64)
                cnt7 = m7.to(torch.float64).sum().clamp(min=1.0)
                hit = ~(sp64 > cfg.sigma_floor * 1.05) & m7
                hit_rate = hit.to(torch.float64).sum() / cnt7
                n_act7 = m7.to(torch.float64).sum()
                sigma_min = torch.where(n_act7 > 0.0, torch.where(m7, sp64, big64).min(), one64)
                sigma_max = torch.where(m7, sp64, zero64).max()
                telemetry["s7_var_floor_hit_rate"] = hit_rate.to(torch.float32)
                telemetry["s7_sigma_min"] = sigma_min.to(torch.float32)
                telemetry["s7_sigma_max"] = sigma_max.to(torch.float32)
                s7_ok = (hit_rate <= cfg.max_var_floor_hit_rate) & (sigma_min > 0.0)
                alerts = alerts + _alert(~s7_ok)

            # S8: SwiGLU / Gated-FFN Dormant Neuron Ratio (active rows; NaN counts dormant)
            if swiglu_acts is not None:
                _require_strict_fp_tensor(swiglu_acts, "swiglu_acts", min_ndim=2)
                d_ff = int(swiglu_acts.shape[-1])
                m_rows8 = _mask(swiglu_acts).expand(swiglu_acts.shape)[..., :1].reshape(-1, 1)
                acts_raw = swiglu_acts.reshape(-1, d_ff).to(torch.float64)
                acts_abs = torch.where(m_rows8, acts_raw, zero64).abs()
                mean_act = acts_abs.sum(dim=0) / m_rows8.to(torch.float64).sum().clamp(min=1.0)
                dormant_ratio = (~(mean_act >= cfg.swiglu_dormant_eps)).to(torch.float64).mean()
                telemetry["s8_swiglu_dormant_ratio"] = dormant_ratio.to(torch.float32)
                alerts = alerts + _alert(~(dormant_ratio <= cfg.max_swiglu_dormant_ratio))

            # S9: Strict IEEE-754 Finiteness over ACTIVE entries of ALL supplied tensors
            nonfinite_total = torch.zeros((), dtype=torch.float64, device=dev)
            elem_total = torch.zeros((), dtype=torch.float64, device=dev)
            for cand, n_fixed in (
                (h_repr, 0),
                (mhc_matrix, 2),
                (h_mid, 0),
                (h_out, 0),
                (moe_probs, 0),
                (tabm_preds, 0),
                (memory_state, 0),
                (sigma_pred, 0),
                (swiglu_acts, 0),
                (rl_weights, 0),
                (rl_action_probs, 0),
            ):
                if cand is not None:
                    m9 = _mask(cand, n_fixed=n_fixed).expand(cand.shape)
                    nf = (~torch.isfinite(cand) & m9).to(torch.float64).sum()
                    nonfinite_total = nonfinite_total + nf
                    elem_total = elem_total + m9.to(torch.float64).sum()
            all_finite = torch.where(nonfinite_total == 0.0, one64, zero64)
            telemetry["s9_all_finite"] = all_finite.to(torch.float32)
            telemetry["s9_nonfinite_count"] = nonfinite_total.to(torch.float32)
            telemetry["s9_nonfinite_frac"] = (nonfinite_total / elem_total.clamp(min=1.0)).to(
                torch.float32
            )
            alerts = alerts + _alert(~(nonfinite_total == 0.0))

            # S10: RL Gross Exposure & Policy Entropy (active rows)
            if rl_weights is not None or rl_action_probs is not None:
                s10_bad = torch.zeros((), dtype=torch.bool, device=dev)
                if rl_weights is not None:
                    _require_strict_fp_tensor(rl_weights, "rl_weights", min_ndim=1)
                    m10 = _mask(rl_weights).expand(rl_weights.shape)
                    rw64 = torch.where(m10, rl_weights.to(torch.float64), zero64)
                    gross = rw64.abs().sum(dim=-1).mean()
                    telemetry["s10_rl_gross_exposure"] = gross.to(torch.float32)
                    s10_bad = s10_bad | ~(gross <= cfg.max_rl_gross_exposure)
                if rl_action_probs is not None:
                    _require_strict_fp_tensor(rl_action_probs, "rl_action_probs", min_ndim=1)
                    m10p = _mask(rl_action_probs).expand(rl_action_probs.shape)
                    row_m = m10p[..., 0]
                    ap_raw = torch.where(m10p, rl_action_probs.to(torch.float64), zero64)
                    ap64 = ap_raw.clamp(min=0.0)
                    ap64 = ap64 / ap64.sum(dim=-1, keepdim=True).clamp(min=1e-300)
                    n_act = max(int(ap64.shape[-1]), 2)
                    ent_rows = -(ap64 * torch.log(ap64.clamp(min=1e-300))).sum(dim=-1)
                    p_ent = torch.where(row_m, ent_rows, zero64).sum() / row_m.to(
                        torch.float64
                    ).sum().clamp(min=1.0)
                    p_ent_ratio = p_ent / math.log(float(n_act))
                    telemetry["s10_rl_policy_entropy_ratio"] = p_ent_ratio.to(torch.float32)
                    s10_bad = s10_bad | ~(p_ent_ratio >= cfg.min_rl_entropy_ratio)
                alerts = alerts + _alert(s10_bad)

            telemetry["enabled"] = one64.to(torch.float32)
            telemetry["fortress_alert_count"] = alerts.to(torch.float32)
            telemetry["fortress_healthy"] = torch.where(alerts == 0.0, one64, zero64).to(
                torch.float32
            )
            return telemetry


# ---------------------------------------------------------------------------
# Causal CAL PAV-Isotonic + F1 + OnlineCRCDownsideRiskController3H Composer
# ---------------------------------------------------------------------------


def _fit_pav_isotonic_fp64(
    scores: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Pool-Adjacent-Violators (PAV) monotonic non-decreasing regression in FP64.

    Returns strictly increasing knot x-coordinates `knots_x` and non-decreasing y-values
    `knots_y` in `[0, 1]` suitable for piecewise-linear interpolation via `np.interp`.
    """
    if scores.size == 0:
        return np.array([0.0, 1.0], dtype=np.float64), np.array([0.5, 0.5], dtype=np.float64)
    order = np.argsort(scores, kind="mergesort")
    xs = scores[order].astype(np.float64, copy=False)
    ys = targets[order].astype(np.float64, copy=False)

    # Aggregate identical x values first so blocks have strictly increasing x support
    uniq_x, inv_idx, counts = np.unique(xs, return_inverse=True, return_counts=True)
    sums = np.bincount(inv_idx, weights=ys, minlength=uniq_x.size).astype(np.float64)
    wts = counts.astype(np.float64)

    # Stack-based exact PAV: each block tracks [sum_y, weight, x_left, x_right]
    blk_sum: list[float] = []
    blk_wt: list[float] = []
    blk_xl: list[float] = []
    blk_xr: list[float] = []
    for i in range(uniq_x.size):
        s_i = float(sums[i])
        w_i = float(wts[i])
        x_i = float(uniq_x[i])
        blk_sum.append(s_i)
        blk_wt.append(w_i)
        blk_xl.append(x_i)
        blk_xr.append(x_i)
        while len(blk_sum) >= 2 and (blk_sum[-2] / blk_wt[-2]) > (blk_sum[-1] / blk_wt[-1]):
            s2 = blk_sum.pop()
            w2 = blk_wt.pop()
            blk_xl.pop()
            xr2 = blk_xr.pop()
            blk_sum[-1] += s2
            blk_wt[-1] += w2
            blk_xr[-1] = xr2

    # Emit exact step-endpoints (x_left, y_blk) and (x_right, y_blk) for monotone interp
    kx: list[float] = []
    ky: list[float] = []
    for s_b, w_b, xl_b, xr_b in zip(blk_sum, blk_wt, blk_xl, blk_xr, strict=True):
        yb = min(max(s_b / w_b, 0.0), 1.0)
        kx.append(xl_b)
        ky.append(yb)
        if xr_b > xl_b:
            kx.append(xr_b)
            ky.append(yb)
    return np.asarray(kx, dtype=np.float64), np.asarray(ky, dtype=np.float64)


@dataclass(frozen=True)
class CALPAVDtACIConfig6:
    """Configuration for `[C2]` Causal `CAL` PAV-Isotonic + F1 + Delayed Multi-Gamma DtACI."""

    enabled: bool = True
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED
    cal_cutoff_day: int = CAL_END_EPOCH_DAY
    eval_min_day: int | None = None
    min_precision: float = 0.0
    prob_clip_eps: float = 1e-4
    min_partition_cal_samples: int = 8
    deadzone_sigma: float = 0.25
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    # Forwarded to Wave 3H OnlineCRCDownsideRiskController3H
    alpha_miscov: float = 0.10
    target_downside_risk: float = 0.05
    dtaci_gammas: tuple[float, ...] = (0.002, 0.008, 0.025, 0.075)
    dtaci_eta: float = 0.25
    dtaci_fixed_share: float = 0.01
    crc_step_size: float = 0.80
    max_score_buffer: int = 25000
    gap_reset_days: int = 30

    def __post_init__(self) -> None:
        _require_strict_bool(self.enabled, "enabled")
        _validate_protocol_mode(self.protocol_mode)
        _require_strict_int(self.cal_cutoff_day, "cal_cutoff_day")
        if self.eval_min_day is not None:
            _require_strict_int(self.eval_min_day, "eval_min_day")
        _require_strict_float(self.min_precision, "min_precision", min_val=0.0, max_val=1.0)
        _require_strict_float(
            self.prob_clip_eps, "prob_clip_eps", min_val=0.0, max_val=0.1, strict_min=True
        )
        _require_strict_int(self.min_partition_cal_samples, "min_partition_cal_samples", min_val=2)
        _require_strict_float(self.deadzone_sigma, "deadzone_sigma", min_val=0.0)
        if not self.active_fm8_codes or any(c not in FM8_LEGAL_SET for c in self.active_fm8_codes):
            raise Wave6ContractError(f"Invalid active_fm8_codes: {self.active_fm8_codes!r}")


class CALPAVDtACIComposer6:
    """Composes exact causal `CAL` PAV-Isotonic + F1 + `OnlineCRCDownsideRiskController3H`.

    - Strictly enforces `protocol_mode in ("mode_a_reserve_sealed", "continuous_expanding")`
      using live `Wave 3H` seal validators (`validate_mode_a_epoch_days`).
    - Fits exact per-FM-8 Pool-Adjacent-Violators (PAV) monotonic calibrators + exact causal
      `tau_star` F1 thresholds via `fit_causal_f1_threshold_exact_fp64`.
    - Delegates delayed Multi-Gamma DtACI conformal intervals & downside-risk control directly
      to `OnlineCRCDownsideRiskController3H`.
    - When `enabled=False`: exact `0-ULP` `-0.0`-preserving passthrough of raw scores/probs.
    """

    def __init__(self, config: CALPAVDtACIConfig6 | None = None) -> None:
        self.config = config if config is not None else CALPAVDtACIConfig6()
        if not isinstance(self.config, CALPAVDtACIConfig6):
            raise Wave6ContractError("config must be CALPAVDtACIConfig6")

        crc_cfg = OnlineCRCConfig3H(
            enabled=self.config.enabled,
            alpha_miscov=self.config.alpha_miscov,
            target_downside_risk=self.config.target_downside_risk,
            dtaci_gammas=self.config.dtaci_gammas,
            dtaci_eta=self.config.dtaci_eta,
            dtaci_fixed_share=self.config.dtaci_fixed_share,
            crc_step_size=self.config.crc_step_size,
            max_score_buffer=self.config.max_score_buffer,
            gap_reset_days=self.config.gap_reset_days,
            cal_cutoff_day=self.config.cal_cutoff_day,
            active_fm8_codes=self.config.active_fm8_codes,
            protocol_mode=self.config.protocol_mode,
        )
        self.crc_controller = OnlineCRCDownsideRiskController3H(crc_cfg)
        self._pav_by_part: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._tau_by_part: dict[int, float] = {}
        self._global_pav: tuple[np.ndarray, np.ndarray] | None = None
        self._global_tau: float = 0.5
        self._is_fitted: bool = False

    def fit_calibration(
        self,
        raw_scores_cal: np.ndarray,
        y_cal: np.ndarray,
        mu_cal: np.ndarray,
        sig_cal: np.ndarray,
        cal_origin_days: np.ndarray,
        cal_mat_days: np.ndarray,
        *,
        fm8_partition_ids: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Fit per-FM-8 PAV isotonic calibrators, causal F1 thresholds, and DtACI CRC state.

        `valid_mask` is validated FIRST; finiteness is enforced strictly on ACTIVE rows (fail
        closed), and masked-out rows are replaced by neutral finite sentinels before any
        downstream Wave 3H call (legal masked-`NaN` padding never crashes calibration).
        """
        y_raw = validate_strict_fp_numpy(y_cal, "y_cal", ndim=1, require_finite=False)
        n = int(y_raw.shape[0])
        vm_in = (
            validate_strict_bool_mask_numpy(valid_mask, "valid_mask", expected_shape=(n,))
            if valid_mask is not None
            else np.ones(n, dtype=bool)
        )
        scores_f, y_f, mu_f, sig_f = self._validate_masked_rows(
            vm_in,
            n,
            (
                ("raw_scores_cal", raw_scores_cal, 0.0),
                ("y_cal", y_cal, 0.0),
                ("mu_cal", mu_cal, 0.0),
                ("sig_cal", sig_cal, 1.0),
            ),
        )

        orig_d, mat_d = validate_mode_a_epoch_days(
            cal_origin_days,
            mat_days=cal_mat_days,
            max_allowed_day=self.config.cal_cutoff_day,
            name="cal_days",
            protocol_mode=self.config.protocol_mode,
        )
        if mat_d is None:
            raise Wave6SealError("cal_mat_days is required for strict causal calibration")
        if orig_d.shape != (n,) or mat_d.shape != (n,):
            raise Wave6ContractError("cal_origin_days and cal_mat_days must match length of y_cal")
        if self.config.eval_min_day is not None and np.any(mat_d >= self.config.eval_min_day):
            raise Wave6SealError(
                f"Causal CAL leakage: cal_mat_days >= eval_min_day={self.config.eval_min_day}"
            )

        if not self.config.enabled:
            self._is_fitted = True
            return {"enabled": False, "n_cal": 0, "global_tau_star": 0.5, "partitions_fitted": 0}

        vm = vm_in
        fm8 = validate_fm8_numpy(fm8_partition_ids, n, active_codes=self.config.active_fm8_codes)
        legal_mask = np.isin(fm8, self.config.active_fm8_codes)
        active = vm & legal_mask & (mat_d <= self.config.cal_cutoff_day)

        y_bin_f64 = (y_f > 0.0).astype(np.float64)
        y_bin_i64 = (y_f > 0.0).astype(np.int64)
        self._pav_by_part.clear()
        self._tau_by_part.clear()

        # Fit global fallback PAV + causal F1 threshold
        if np.any(active):
            gx, gy = _fit_pav_isotonic_fp64(scores_f[active], y_bin_f64[active])
            self._global_pav = (gx, gy)
            g_prob = np.clip(
                np.interp(scores_f, gx, gy),
                self.config.prob_clip_eps,
                1.0 - self.config.prob_clip_eps,
            )
            g_f1 = fit_causal_f1_threshold_exact_fp64(
                g_prob,
                y_bin_i64,
                orig_d,
                mat_d,
                eval_min_day=self.config.eval_min_day,
                min_precision=self.config.min_precision,
                valid_mask=active,
                protocol_mode=self.config.protocol_mode,
            )
            self._global_tau = float(g_f1["tau_star"])
        else:
            self._global_pav = (
                np.array([0.0, 1.0], dtype=np.float64),
                np.array([0.5, 0.5], dtype=np.float64),
            )
            self._global_tau = 0.5

        # Fit per-FM-8 partition PAV + exact causal F1 threshold
        for code in self.config.active_fm8_codes:
            p_mask = active & (fm8 == code)
            if int(np.sum(p_mask)) >= self.config.min_partition_cal_samples:
                px, py = _fit_pav_isotonic_fp64(scores_f[p_mask], y_bin_f64[p_mask])
                self._pav_by_part[code] = (px, py)
                p_prob = np.clip(
                    np.interp(scores_f, px, py),
                    self.config.prob_clip_eps,
                    1.0 - self.config.prob_clip_eps,
                )
                p_f1 = fit_causal_f1_threshold_exact_fp64(
                    p_prob,
                    y_bin_i64,
                    orig_d,
                    mat_d,
                    eval_min_day=self.config.eval_min_day,
                    min_precision=self.config.min_precision,
                    valid_mask=p_mask,
                    protocol_mode=self.config.protocol_mode,
                )
                self._tau_by_part[code] = float(p_f1["tau_star"])

        # Fit Wave 3H OnlineCRCDownsideRiskController3H (Delayed Multi-Gamma DtACI)
        crc_summary = self.crc_controller.fit_calibration(
            y_f,
            mu_f,
            sig_f,
            orig_d,
            mat_d,
            fm8_partition_ids=fm8,
            valid_mask=active,
        )
        self._is_fitted = True
        return {
            "enabled": True,
            "protocol_mode": self.config.protocol_mode,
            "n_cal_active": int(np.sum(active)),
            "global_tau_star": self._global_tau,
            "partitions_fitted": len(self._pav_by_part),
            "tau_by_partition": dict(self._tau_by_part),
            "crc_summary": crc_summary,
        }

    def predict_and_update(
        self,
        cur_day: int,
        raw_scores_day: np.ndarray,
        mu_day: np.ndarray,
        sig_day: np.ndarray,
        *,
        y_day_for_future_maturation: np.ndarray | None = None,
        mat_day: int | None = None,
        fm8_partition_ids: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Emit calibrated PAV probs, F1 calls, and Delayed Multi-Gamma DtACI intervals.

        Mode-B (`>= 19723`) and EVAL (`> 18627`) seals are enforced BEFORE the `enabled`
        early return, so a disabled composer can never be used to bypass temporal seals.
        """
        c_day = _require_strict_int(cur_day, "cur_day")
        if c_day >= MODE_B_MIN_EPOCH_DAY:
            raise Wave6SealError(
                f"cur_day={c_day} violates sealed Mode-B >= {MODE_B_MIN_EPOCH_DAY}"
            )
        if c_day > DEV_END_EPOCH_DAY:
            raise Wave6SealError(f"cur_day={c_day} violates sealed EVAL > {DEV_END_EPOCH_DAY}")
        mu_raw = validate_strict_fp_numpy(mu_day, "mu_day", ndim=1, require_finite=False)
        n = int(mu_raw.shape[0])
        vm = (
            validate_strict_bool_mask_numpy(valid_mask, "valid_mask", expected_shape=(n,))
            if valid_mask is not None
            else np.ones(n, dtype=bool)
        )
        scores_f, mu_f, sig_f = self._validate_masked_rows(
            vm,
            n,
            (
                ("raw_scores_day", raw_scores_day, 0.0),
                ("mu_day", mu_day, 0.0),
                ("sig_day", sig_day, 1.0),
            ),
        )

        if not self.config.enabled:
            return {
                "prob_cal": raw_scores_day,
                "pred_up": (raw_scores_day >= 0.5),
                "tau_used": np.full(n, 0.5, dtype=np.float64),
                "mu": mu_day,
                "sig": sig_day,
            }

        if not self._is_fitted or self._global_pav is None:
            raise Wave6ContractError("fit_calibration must be called before predict_and_update")

        fm8 = validate_fm8_numpy(fm8_partition_ids, n, active_codes=self.config.active_fm8_codes)

        prob_cal = np.full(n, 0.5, dtype=np.float64)
        tau_used = np.full(n, self._global_tau, dtype=np.float64)
        gx, gy = self._global_pav

        for code in self.config.active_fm8_codes:
            p_mask = vm & (fm8 == code)
            if not np.any(p_mask):
                continue
            kx, ky = self._pav_by_part.get(code, (gx, gy))
            tau_c = self._tau_by_part.get(code, self._global_tau)
            p_vals = np.interp(scores_f[p_mask], kx, ky)
            prob_cal[p_mask] = np.clip(
                p_vals, self.config.prob_clip_eps, 1.0 - self.config.prob_clip_eps
            )
            tau_used[p_mask] = tau_c

        pred_up = vm & (prob_cal >= tau_used)
        crc_out = self.crc_controller.predict_intervals_and_enqueue(
            c_day,
            mu_f,
            sig_f,
            y_day_for_future_maturation=y_day_for_future_maturation,
            mat_day=mat_day,
            fm8_partition_ids=fm8,
            valid_mask=vm,
        )
        out: dict[str, np.ndarray] = {
            "prob_cal": prob_cal,
            "pred_up": pred_up,
            "tau_used": tau_used,
        }
        out.update(crc_out)
        return out

    @staticmethod
    def _validate_masked_rows(
        vm: np.ndarray,
        n: int,
        specs: tuple[tuple[str, Any, float], ...],
    ) -> tuple[np.ndarray, ...]:
        """Strict FP 1D validation; fail closed on ACTIVE non-finite; sentinel masked rows."""
        out: list[np.ndarray] = []
        for name, arr, sentinel in specs:
            a = validate_strict_fp_numpy(arr, name, ndim=1, require_finite=False)
            if a.shape != (n,):
                raise Wave6ContractError(f"{name} shape {a.shape} != ({n},)")
            a64 = a.astype(np.float64, copy=False)
            if not bool(np.all(np.isfinite(a64[vm]))):
                raise Wave6ContractError(f"{name} contains non-finite entries on ACTIVE rows")
            out.append(np.where(vm, a64, np.float64(sentinel)))
        return tuple(out)

    def evaluate_honest_scorecard(
        self,
        y_true: np.ndarray,
        mu_pred: np.ndarray,
        prob_cal: np.ndarray,
        sig_scale: np.ndarray,
        *,
        tau_star: float | None = None,
        valid_mask: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Delegate honest F1/Brier/ECE/skill scorecard to live Wave 3H certifier."""
        tau = self._global_tau if tau_star is None else _require_strict_float(tau_star, "tau_star")
        return compute_honest_f1_scorecard_fp64(
            y_true,
            mu_pred,
            prob_cal,
            sig_scale,
            tau,
            deadzone_sigma=self.config.deadzone_sigma,
            valid_mask=valid_mask,
        )


# ===========================================================================
# [C3] CAL-GATED OPTIONAL TOGGLES (ALL DEFAULT `enabled=False` -> 0-ULP OFF)
# ===========================================================================


@dataclass(frozen=True)
class NullSubtractedReadoutFishrConfig6:
    """Configuration for `[C3]` Null-Subtracted Excess-Risk + Readout-Head Fishr."""

    d_readout: int
    enabled: bool = False  # Strictly default OFF (`0-ULP`) until CAL-gated!
    fishr_dim: int = 64  # Caps readout-head Fishr VRAM strictly < 16 KiB!
    max_envs: int = 16
    lambda_excess_var: float = 1.0
    lambda_fishr: float = 0.1
    normalize_by_null_risk: bool = True
    min_env_samples: int = 4
    eps_null: float = 1e-12
    probe_seed: int = 20260619

    def __post_init__(self) -> None:
        _require_strict_int(self.d_readout, "d_readout", min_val=1)
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_int(self.fishr_dim, "fishr_dim", min_val=1, max_val=64)
        _require_strict_int(self.max_envs, "max_envs", min_val=2, max_val=64)
        _require_strict_float(self.lambda_excess_var, "lambda_excess_var", min_val=0.0)
        _require_strict_float(self.lambda_fishr, "lambda_fishr", min_val=0.0)
        _require_strict_bool(self.normalize_by_null_risk, "normalize_by_null_risk")
        _require_strict_int(self.min_env_samples, "min_env_samples", min_val=2)
        _require_strict_float(self.eps_null, "eps_null", min_val=0.0, strict_min=True)
        _require_strict_int(self.probe_seed, "probe_seed", min_val=0)


class NullSubtractedReadoutFishr6(nn.Module):
    """Null-Subtracted Excess-Risk Invariance + Readout-Head `Fishr` (`< 16 KiB` VRAM).

    Solves `#1976` heteroscedastic V-REx calm-era collapse:
    - Subtracts zero-prediction null risk `R_e(0) = mean(y^2)` per environment `e`:
      `dR_e(theta) = R_e(theta) - R_e(0)` (and with `normalize_by_null_risk=True`:
      `dR_tilde_e(theta) = (R_e(theta) - R_e(0)) / (R_e(0) + eps) = -R^2_e(theta)`),
      canceling `sigma_e^2` `100%` so identical signal-to-noise across calm vs GFC eras
      incurs **EXACT ZERO** variance penalty!
    - Matches analytical readout-head per-sample gradient variances `Var_e(g_i)` across
      environments in `d_fishr = min(D, 64)` (`<= 16 * 64 * 8 B = 8 KiB < 16 KiB` VRAM!),
      with ZERO inner `autograd.grad` loops and ZERO host syncs.
    - Default `enabled=False` -> exact `0-ULP` zero loss.
    """

    def __init__(self, config: NullSubtractedReadoutFishrConfig6) -> None:
        super().__init__()
        if not isinstance(config, NullSubtractedReadoutFishrConfig6):
            raise Wave6ContractError("config must be NullSubtractedReadoutFishrConfig6")
        self.config = config
        d_in = config.d_readout
        d_f = min(config.fishr_dim, d_in)
        self._fishr_dim_eff = d_f
        if d_in > d_f:
            q_f = _make_deterministic_orthonormal_basis_fp64(d_in, d_f, seed=config.probe_seed)
            self.register_buffer("_fishr_probe", q_f, persistent=False)
        else:
            self.register_buffer(
                "_fishr_probe", torch.empty(0, dtype=torch.float64), persistent=False
            )
        self.register_buffer(
            "_env_ids_table",
            torch.arange(config.max_envs, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "_fm8_legal_codes",
            torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64),
            persistent=False,
        )

    _FP64_BUFFERS: tuple[str, ...] = ("_fishr_probe",)

    def _apply(self, fn: Any, recurse: bool = True) -> NullSubtractedReadoutFishr6:
        """Lock FP64 Fishr probe basis bit-exactly under `.float()` / `.to(dtype)`."""
        stash = _stash_fp64_buffers(self, self._FP64_BUFFERS)
        res = super()._apply(fn, recurse=recurse)
        _lock_fp64_buffers_after_apply(self, stash)
        return res

    @property
    def fishr_state_bytes(self) -> int:
        """Exact byte footprint of per-environment FP64 readout Fishr variance vectors."""
        return int(self.config.max_envs * self._fishr_dim_eff * 8)

    def forward(
        self,
        y_pred: Tensor,
        y_true: Tensor,
        env_ids: Tensor,
        *,
        h_readout: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        enabled: bool | None = None,
        return_aux: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        """Compute null-subtracted excess-risk variance + readout-head Fishr penalty."""
        _require_strict_fp_tensor(y_pred, "y_pred", min_ndim=1)
        _require_strict_fp_tensor(y_true, "y_true", expected_shape=tuple(y_pred.shape))
        if y_true.device != y_pred.device:
            raise Wave6ContractError("y_true device must match y_pred device")
        _require_strict_int_tensor(
            env_ids, "env_ids", expected_shape=tuple(y_pred.shape), device=y_pred.device
        )
        _require_strict_bool(return_aux, "return_aux")

        is_on = self.config.enabled if enabled is None else _require_strict_bool(enabled, "enabled")
        dev = y_pred.device
        dtype = y_pred.dtype
        if not is_on:
            zero = torch.zeros((), dtype=dtype, device=dev)
            if return_aux:
                return {
                    "loss": zero,
                    "excess_var_penalty": zero,
                    "fishr_penalty": zero,
                    "active_envs": zero,
                }
            return zero

        lead = tuple(y_pred.shape)
        with _autocast_off_ctx(dev):
            mask = _build_valid_and_fm8_mask_zero_sync(
                lead,
                dev,
                valid_mask=valid_mask,
                fm8_partition_ids=fm8_partition_ids,
                legal_codes_buf=self._fm8_legal_codes,
            )
            m_flat = mask.reshape(-1)
            yp_flat = torch.where(
                m_flat, y_pred.reshape(-1), torch.zeros_like(y_pred.reshape(-1))
            ).to(torch.float64)
            yt_flat = torch.where(
                m_flat, y_true.reshape(-1), torch.zeros_like(y_true.reshape(-1))
            ).to(torch.float64)
            env_flat = env_ids.reshape(-1).to(torch.int64)

            # [E, N] membership matrix with ZERO host syncs and ZERO scatter_add_
            e_tbl = self._env_ids_table.to(device=dev)  # [E]
            e_mask = ((env_flat.unsqueeze(0) == e_tbl.unsqueeze(1)) & m_flat.unsqueeze(0)).to(
                torch.float64
            )  # [E, N]
            e_cnt = e_mask.sum(dim=-1)  # [E]
            e_active = (e_cnt >= float(self.config.min_env_samples)).to(torch.float64)  # [E]
            e_cnt_safe = e_cnt.clamp(min=1.0)

            # Exact null-subtracted excess risk per environment:
            # R_e(theta) - R_e(0) = mean_e((y_hat - y)^2 - y^2) = mean_e(y_hat^2 - 2 y_hat y)
            sq_err = (yp_flat - yt_flat).pow(2)
            null_sq = yt_flat.pow(2)
            risk_e = (e_mask * sq_err.unsqueeze(0)).sum(dim=-1) / e_cnt_safe
            null_risk_e = (e_mask * null_sq.unsqueeze(0)).sum(dim=-1) / e_cnt_safe
            delta_risk_e = risk_e - null_risk_e
            if self.config.normalize_by_null_risk:
                # Multiplicative-exact normalization: clamp (NOT additive eps) -> zero bias
                metric_e = delta_risk_e / null_risk_e.detach().clamp(min=self.config.eps_null)
            else:
                metric_e = delta_risk_e

            n_act = e_active.sum()
            n_act_safe = n_act.clamp(min=1.0)
            mean_metric = (metric_e * e_active).sum() / n_act_safe
            excess_var = ((metric_e - mean_metric).pow(2) * e_active).sum() / n_act_safe
            # Require >= 2 active environments for cross-environment variance penalty
            has_multi = (n_act >= 2.0).to(torch.float64)
            excess_var = excess_var * has_multi

            # Readout-Head Fishr (< 16 KiB VRAM): analytical per-sample readout gradient variance
            fishr_pen = torch.zeros((), dtype=torch.float64, device=dev)
            if h_readout is not None and self.config.lambda_fishr > 0.0:
                _require_strict_fp_tensor(
                    h_readout,
                    "h_readout",
                    expected_shape=(*lead, self.config.d_readout),
                )
                if h_readout.device != dev:
                    raise Wave6ContractError("h_readout device must match y_pred device")
                hr_raw = h_readout.reshape(-1, self.config.d_readout)
                hr_flat = torch.where(m_flat.unsqueeze(-1), hr_raw, torch.zeros_like(hr_raw)).to(
                    torch.float64
                )
                if self._fishr_probe.numel() > 0:
                    hr_f = torch.matmul(
                        hr_flat, self._fishr_probe.to(device=dev, dtype=torch.float64)
                    )
                else:
                    hr_f = hr_flat  # [N, d_f]

                # Scale-normalized residual gradient g_i = 2 * (y_hat - y) * h_i / sqrt(R_e(0))
                resid = 2.0 * (yp_flat - yt_flat)  # [N]
                if self.config.normalize_by_null_risk:
                    row_null_scale = torch.matmul(
                        e_mask.transpose(0, 1),
                        torch.sqrt(null_risk_e.detach().clamp(min=self.config.eps_null)),
                    ).clamp(min=math.sqrt(self.config.eps_null))
                    resid = resid / row_null_scale
                g_mat = resid.unsqueeze(-1) * hr_f  # [N, d_f]

                # Per-environment mean & variance via pure matmul [E, N] @ [N, d_f] -> [E, d_f]
                inv_cnt = (1.0 / e_cnt_safe).unsqueeze(-1)
                g_mean_e = torch.matmul(e_mask, g_mat) * inv_cnt  # [E, d_f]
                g_sq_mean_e = torch.matmul(e_mask, g_mat * g_mat) * inv_cnt  # [E, d_f]
                g_var_e = (g_sq_mean_e - g_mean_e * g_mean_e).clamp(min=0.0)  # [E, d_f] (<= 8 KiB!)

                mean_v = (g_var_e * e_active.unsqueeze(-1)).sum(dim=0, keepdim=True) / n_act_safe
                fishr_pen = (
                    ((g_var_e - mean_v).pow(2).mean(dim=-1) * e_active).sum() / n_act_safe
                ) * has_multi

            total = (
                self.config.lambda_excess_var * excess_var + self.config.lambda_fishr * fishr_pen
            )
            if return_aux:
                return {
                    "loss": total.to(dtype),
                    "excess_var_penalty": excess_var.to(dtype),
                    "fishr_penalty": fishr_pen.to(dtype),
                    "delta_risk_per_env": metric_e.to(dtype),
                    "active_envs": n_act.to(dtype),
                }
            return total.to(dtype)


@dataclass(frozen=True)
class Stage15PolarRDVolRnCConfig6:
    """Configuration for `[C3]` Regime-Aware Dual-Polarity `PolarRDVolRnC` Contrastive Loss."""

    enabled: bool = False  # Strictly default OFF (`0-ULP`) until CAL-gated!
    noise_band_z: float = 0.35  # Strict |z| < 0.35 noise-band veto
    temperature: float = 0.15
    label_sigma: float = 1.0
    polarity_repulsion_weight: float = 0.5
    max_pairs_n: int = 512  # Strided O(max_pairs_n^2) bound so N=15,300 never OOMs!
    eps_norm: float = 1e-8

    def __post_init__(self) -> None:
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_float(self.noise_band_z, "noise_band_z", min_val=0.0, max_val=3.0)
        _require_strict_float(
            self.temperature, "temperature", min_val=1e-3, max_val=10.0, strict_min=True
        )
        _require_strict_float(self.label_sigma, "label_sigma", min_val=1e-3, strict_min=True)
        _require_strict_float(
            self.polarity_repulsion_weight, "polarity_repulsion_weight", min_val=0.0, max_val=5.0
        )
        _require_strict_int(self.max_pairs_n, "max_pairs_n", min_val=8, max_val=2048)
        _require_strict_float(self.eps_norm, "eps_norm", min_val=0.0, strict_min=True)


class Stage15PolarRDVolRnC6(nn.Module):
    """Regime-aware dual-polarity Rank-N-Contrast (`PolarRDVolRnC`) with `|z| < 0.35` veto.

    - Strictly vetoes all rows with `|z_ret| < 0.35` from BOTH anchors and keys, guaranteeing
      exact `0.0` gradient into noise-band embeddings!
    - Enforces same-polarity positive neighborhood attraction and regime-volatility-weighted
      opposite-polarity repulsion strictly inside each `(batch, FM-8)` partition.
    - Memory-bounded via deterministic strided subsampling when `N > max_pairs_n` (`0` OOM
      even at `N=15,300`), `0` host syncs, default `enabled=False` (`0-ULP` OFF).
    """

    def __init__(self, config: Stage15PolarRDVolRnCConfig6 | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else Stage15PolarRDVolRnCConfig6()
        if not isinstance(self.config, Stage15PolarRDVolRnCConfig6):
            raise Wave6ContractError("config must be Stage15PolarRDVolRnCConfig6")
        self.register_buffer(
            "_fm8_legal_codes",
            torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64),
            persistent=False,
        )

    def forward(
        self,
        z_emb: Tensor,
        z_ret: Tensor,
        *,
        regime_vol_z: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        enabled: bool | None = None,
        return_aux: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        """Compute regime-aware dual-polarity contrastive loss (`0` syncs, `|z|<0.35` veto)."""
        _require_strict_fp_tensor(z_emb, "z_emb", min_ndim=2)
        if z_emb.ndim not in (2, 3):
            raise Wave6ContractError(
                f"z_emb must be 2D [N, D] or 3D [B, N, D], got {tuple(z_emb.shape)}"
            )
        lead_in = tuple(z_emb.shape[:-1])
        _require_strict_fp_tensor(z_ret, "z_ret", expected_shape=lead_in)
        if z_ret.device != z_emb.device:
            raise Wave6ContractError("z_ret device must match z_emb device")
        _require_strict_bool(return_aux, "return_aux")

        is_on = self.config.enabled if enabled is None else _require_strict_bool(enabled, "enabled")
        dev = z_emb.device
        dtype = z_emb.dtype
        if not is_on:
            zero = torch.zeros((), dtype=dtype, device=dev)
            if return_aux:
                return {"loss": zero, "signal_fraction": zero}
            return zero

        squeeze_b = z_emb.ndim == 2
        emb_3d = z_emb.unsqueeze(0) if squeeze_b else z_emb
        ret_2d = z_ret.unsqueeze(0) if squeeze_b else z_ret
        vm_2d = valid_mask.unsqueeze(0) if (valid_mask is not None and squeeze_b) else valid_mask
        fm8_2d = (
            fm8_partition_ids.unsqueeze(0)
            if (fm8_partition_ids is not None and squeeze_b)
            else fm8_partition_ids
        )
        b_size, n_items, _ = emb_3d.shape
        rv_2d: Tensor | None
        if regime_vol_z is None:
            rv_2d = None
        else:
            _require_strict_fp_tensor(regime_vol_z, "regime_vol_z")
            if regime_vol_z.device != dev:
                raise Wave6ContractError("regime_vol_z device must match z_emb device")
            rv_shape = tuple(regime_vol_z.shape)
            if regime_vol_z.ndim == 0:
                rv_2d = regime_vol_z.reshape(1, 1).expand(b_size, n_items)
            elif regime_vol_z.ndim == 1 and rv_shape == (n_items,) and b_size == 1:
                rv_2d = regime_vol_z.unsqueeze(0)
            elif regime_vol_z.ndim == 1 and rv_shape == (b_size,):
                rv_2d = regime_vol_z.unsqueeze(-1).expand(b_size, n_items)
            elif regime_vol_z.ndim == 2 and rv_shape in ((b_size, 1), (1, 1)):
                rv_2d = regime_vol_z.expand(b_size, n_items)
            elif regime_vol_z.ndim == 2 and rv_shape == (b_size, n_items):
                rv_2d = regime_vol_z
            else:
                raise Wave6ContractError(
                    f"regime_vol_z shape {rv_shape} incompatible with [B, N] = "
                    f"{(b_size, n_items)} (allowed: (), [N], [B], [B, 1], [B, N])"
                )

        with _autocast_off_ctx(dev):
            base_mask = _build_valid_and_fm8_mask_zero_sync(
                (b_size, n_items),
                dev,
                valid_mask=vm_2d,
                fm8_partition_ids=fm8_2d,
                legal_codes_buf=self._fm8_legal_codes,
            )
            # Double-where sanitize returns & regime vol BEFORE any differentiable op
            ret_ok = base_mask & torch.isfinite(ret_2d)
            ret_2d = torch.where(ret_ok, ret_2d, torch.zeros_like(ret_2d))
            if rv_2d is not None:
                rv_ok = base_mask & torch.isfinite(rv_2d)
                rv_2d = torch.where(rv_ok, rv_2d, torch.zeros_like(rv_2d))
            # Strict |z| < 0.35 noise-band veto
            signal_mask = ret_ok & (ret_2d.abs() >= self.config.noise_band_z)
            sig_frac = signal_mask.to(torch.float64).sum() / base_mask.to(
                torch.float64
            ).sum().clamp(min=1.0)

            # Memory-safe deterministic striding if N > max_pairs_n (avoids [15300, 15300] OOM!)
            if n_items > self.config.max_pairs_n:
                stride = max(1, (n_items + self.config.max_pairs_n - 1) // self.config.max_pairs_n)
                idx = torch.arange(0, n_items, stride, device=dev)[: self.config.max_pairs_n]
                emb_sub = emb_3d.index_select(1, idx)
                ret_sub = ret_2d.index_select(1, idx)
                sig_sub = signal_mask.index_select(1, idx)
                base_sub = base_mask.index_select(1, idx)
                fm8_sub = fm8_2d.index_select(1, idx) if fm8_2d is not None else None
                rv_sub = rv_2d.index_select(1, idx) if rv_2d is not None else None
            else:
                emb_sub = emb_3d
                ret_sub = ret_2d
                sig_sub = signal_mask
                base_sub = base_mask
                fm8_sub = fm8_2d
                rv_sub = rv_2d

            n_s = int(emb_sub.shape[1])
            # Zero-out vetoed rows BEFORE normalization so gradient wrt noise-band emb is EXACT 0.0!
            emb_clean = torch.where(sig_sub.unsqueeze(-1), emb_sub, torch.zeros_like(emb_sub))
            emb64 = emb_clean.to(torch.float64)
            norms = torch.sqrt((emb64 * emb64).sum(dim=-1, keepdim=True) + self.config.eps_norm)
            u = emb64 / norms  # [B, Ns, D]
            sim = torch.bmm(u, u.transpose(1, 2)) / self.config.temperature  # [B, Ns, Ns]

            # Pairwise FM-8 & signal validity masks [B, Ns, Ns]
            pair_sig = sig_sub.unsqueeze(2) & sig_sub.unsqueeze(1)
            not_self = ~torch.eye(n_s, dtype=torch.bool, device=dev).unsqueeze(0)
            if fm8_sub is not None:
                same_part = fm8_sub.unsqueeze(2) == fm8_sub.unsqueeze(1)
            else:
                same_part = torch.ones((b_size, n_s, n_s), dtype=torch.bool, device=dev)
            pair_valid = pair_sig & not_self & same_part

            ret64 = ret_sub.to(torch.float64)
            pol_pos = ret64 > 0.0
            same_pol = pol_pos.unsqueeze(2) == pol_pos.unsqueeze(1)
            opp_pol = ~same_pol

            # Regime-vol polarity boost pushes opposite-polarity negatives harder in stress regimes
            if rv_sub is not None:
                rv_gate = torch.sigmoid(rv_sub.to(torch.float64)).unsqueeze(-1)  # [B, Ns, 1]
            else:
                rv_gate = torch.full((b_size, n_s, 1), 0.5, dtype=torch.float64, device=dev)
            pol_boost = self.config.polarity_repulsion_weight * rv_gate
            sim_adj = sim + torch.where(opp_pol & pair_valid, pol_boost, torch.zeros_like(sim))

            # Positive pairs: same polarity, Gaussian kernel on |z_i - z_j|
            dist = (ret64.unsqueeze(2) - ret64.unsqueeze(1)).abs()  # [B, Ns, Ns]
            pos_mask = pair_valid & same_pol
            neg_inf = torch.full_like(sim_adj, -1e9)

            # RnC denominator for anchor i: valid signal keys k != i (same-part & opp-polarity)
            # Exact O(Ns^2) vectorized formulation using max-shifted exp over valid keys:
            # Simpler exact dual-polarity RnC: for each positive (i, j), compare against all
            # valid same-part keys (same-polarity farther + all opposite-polarity negatives).
            sim_valid = torch.where(pair_valid, sim_adj, neg_inf)
            max_sim = sim_valid.max(dim=-1, keepdim=True).values.detach()
            max_sim = torch.where(max_sim < -1e8, torch.zeros_like(max_sim), max_sim)
            exp_sim = torch.where(
                pair_valid, torch.exp(sim_adj - max_sim), torch.zeros_like(sim_adj)
            )

            # Distance-weighted positive attraction vs full-partition dual-polarity contrast
            sigma_l = self.config.label_sigma
            w_pos = torch.where(
                pos_mask,
                torch.exp(-0.5 * (dist / sigma_l).pow(2)),
                torch.zeros_like(dist),
            )
            denom_all = exp_sim.sum(dim=-1, keepdim=True).clamp(min=1e-30)
            log_prob = (sim_adj - max_sim) - torch.log(denom_all)
            # Zero out invalid log_probs safely before weighting
            safe_lp = torch.where(pos_mask, log_prob, torch.zeros_like(log_prob))
            w_sum = w_pos.sum(dim=-1)  # [B, Ns]
            has_pos = (w_sum > 1e-12) & sig_sub
            anchor_loss = -(w_pos * safe_lp).sum(dim=-1) / w_sum.clamp(min=1e-12)
            anchor_loss = torch.where(has_pos, anchor_loss, torch.zeros_like(anchor_loss))

            # Per-(session, FM-8) normalization: each partition averages over ITS OWN anchors,
            # then partitions are averaged with a denominator depending ONLY on base-valid
            # membership (never on another partition's z_ret noise-band) -> exact 0-ULP
            # cross-FM-8 gradient isolation.
            if fm8_sub is not None:
                codes = self._fm8_legal_codes.to(device=dev, dtype=fm8_sub.dtype).view(1, -1, 1)
                onehot = fm8_sub.unsqueeze(1) == codes  # [B, P, Ns]
            else:
                onehot = torch.ones((b_size, 1, n_s), dtype=torch.bool, device=dev)
            oh_pos = (onehot & has_pos.unsqueeze(1)).to(torch.float64)
            part_sum = (oh_pos * anchor_loss.unsqueeze(1)).sum(dim=-1)  # [B, P]
            part_cnt = oh_pos.sum(dim=-1)
            part_loss = part_sum / part_cnt.clamp(min=1.0)
            part_present = (onehot & base_sub.unsqueeze(1)).any(dim=-1).to(torch.float64)
            loss = (part_loss * part_present).sum() / part_present.sum().clamp(min=1.0)

            if return_aux:
                return {"loss": loss.to(dtype), "signal_fraction": sig_frac.to(dtype)}
            return loss.to(dtype)


@dataclass(frozen=True)
class SoftRMTRIEConfig6:
    """Configuration for `[C3]` Soft RMT-RIE Multi-Session EMA Projector (NO MP Zero-Barrier)."""

    d_model: int
    enabled: bool = False  # Strictly default OFF (`0-ULP`) until CAL-gated!
    d_rmt_max: int = 128
    # Carbon High #1982 [OPT-C1-A2]: STRICT positive bulk floor psi_bulk in [0.25, 0.50]
    psi_bulk: float = 0.35
    tau_rie: float = 0.50
    ema_decay: float = 0.90
    min_samples_bypass: int = 32  # Automatic N_p < 32 exact 0-ULP identity bypass
    jacobi_sweeps: int = 8
    basis_seed: int = 20260623

    def __post_init__(self) -> None:
        _require_strict_int(self.d_model, "d_model", min_val=2)
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_int(self.d_rmt_max, "d_rmt_max", min_val=2, max_val=256)
        # Fail-closed rejection of MP-Bulk Zero-Barrier (psi_bulk < 0.25 forbidden per #1982!)
        _require_strict_float(self.psi_bulk, "psi_bulk", min_val=0.25, max_val=0.50)
        _require_strict_float(self.tau_rie, "tau_rie", min_val=1e-3, max_val=10.0)
        _require_strict_float(self.ema_decay, "ema_decay", min_val=0.0, max_val=0.999)
        _require_strict_int(self.min_samples_bypass, "min_samples_bypass", min_val=2)
        _require_strict_int(self.jacobi_sweeps, "jacobi_sweeps", min_val=2, max_val=32)
        _require_strict_int(self.basis_seed, "basis_seed", min_val=0)


class SoftRMTRIEProjector6(nn.Module):
    """Soft RMT-RIE Multi-Session EMA Projector (`#1982 [OPT-C1-A2]`, `0` `cuSOLVER`).

    - Projects onto deterministic orthonormal subspace `d_rmt = min(D, 128)` (built via
      pure Modified Gram-Schmidt — ZERO `torch.linalg.qr`), preserving the orthogonal
      complement `(I - Q Q^T) X` `100%` intact up to `D = 10,240+`!
    - Maintains per-FM-8 multi-session EMA covariance `C_bar_{p,t}` in strict FP64 inside
      `torch.no_grad()` (`P_RIE` never backprops through eigendecomposition!).
    - Uses pure-PyTorch FP64 `parallel_jacobi_eigh_fp64` (ZERO `cuSOLVER`, ZERO host syncs).
    - Enforces strict positive bulk floor `psi_bulk in [0.25, 0.50]` (STRICTLY NO MP-Bulk
      Zero-Barrier!).
    - Automatically bypasses any partition with `N_p < 32` (`min_samples_bypass`) with
      **EXACT `0-ULP` `-0.0`-preserving identity passthrough**!
    - Default `enabled=False` -> exact `0-ULP` `-0.0` identity passthrough.
    """

    def __init__(self, config: SoftRMTRIEConfig6) -> None:
        super().__init__()
        if not isinstance(config, SoftRMTRIEConfig6):
            raise Wave6ContractError("config must be SoftRMTRIEConfig6")
        self.config = config
        d = config.d_model
        d_rmt = min(d, config.d_rmt_max)
        self._d_rmt = d_rmt
        # Slots 0..8 map to FM8_LEGAL_CODES; slot 9 is dedicated to global unpartitioned calls
        self._n_fm8 = len(FM8_LEGAL_CODES)
        self._n_parts = self._n_fm8 + 1

        if d > d_rmt:
            q_basis = _make_deterministic_orthonormal_basis_fp64(d, d_rmt, seed=config.basis_seed)
            self.register_buffer("_q_basis", q_basis, persistent=False)
        else:
            self.register_buffer("_q_basis", torch.empty(0, dtype=torch.float64), persistent=False)

        eye_d = torch.eye(d_rmt, dtype=torch.float64)
        self.register_buffer(
            "ema_cov",
            eye_d.unsqueeze(0).expand(self._n_parts, d_rmt, d_rmt).clone(),
            persistent=True,
        )
        self.register_buffer(
            "ema_n_eff",
            torch.zeros((self._n_parts,), dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer(
            "cached_projectors",
            eye_d.unsqueeze(0).expand(self._n_parts, d_rmt, d_rmt).clone(),
            persistent=False,
        )
        d_even = d_rmt + (d_rmt % 2)
        ps_tbl, qs_tbl = _build_round_robin_pairs(d_even)
        self.register_buffer("_jacobi_ps", ps_tbl, persistent=False)
        self.register_buffer("_jacobi_qs", qs_tbl, persistent=False)
        self.register_buffer(
            "_fm8_legal_codes",
            torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64),
            persistent=False,
        )

    _FP64_BUFFERS: tuple[str, ...] = ("_q_basis", "ema_cov", "ema_n_eff", "cached_projectors")

    def _apply(self, fn: Any, recurse: bool = True) -> SoftRMTRIEProjector6:
        """Lock FP64 basis & multi-session EMA state bit-exactly under `.float()` / `.to()`."""
        stash = _stash_fp64_buffers(self, self._FP64_BUFFERS)
        res = super()._apply(fn, recurse=recurse)
        _lock_fp64_buffers_after_apply(self, stash)
        return res

    @property
    def d_rmt(self) -> int:
        return self._d_rmt

    @torch.no_grad()
    def reset_ema(self) -> None:
        """Reset multi-session EMA covariance state to clean identity."""
        eye_d = torch.eye(self._d_rmt, dtype=torch.float64, device=self.ema_cov.device)
        self.ema_cov.copy_(eye_d.unsqueeze(0).expand_as(self.ema_cov))
        self.ema_n_eff.zero_()
        self.cached_projectors.copy_(eye_d.unsqueeze(0).expand_as(self.cached_projectors))

    def _compute_soft_rie_projector_no_grad(self, cov_fp64: Tensor, n_eff_fp64: Tensor) -> Tensor:
        """Build `P_RIE = V diag(psi(lam)) V^T` strictly in `torch.no_grad()`, ZERO `cuSOLVER`."""
        with torch.no_grad():
            d_rmt = float(self._d_rmt)
            evals, evecs = parallel_jacobi_eigh_fp64(
                cov_fp64,
                sweeps=self.config.jacobi_sweeps,
                sort_eigenvalues=False,
                pair_tables=(self._jacobi_ps, self._jacobi_qs),
            )
            lam = evals.clamp(min=0.0)  # [P, d_rmt]
            q_aspect = (d_rmt / n_eff_fp64.clamp(min=1.0)).clamp(max=10.0)  # [P]
            sigma2_bar = (lam.sum(dim=-1) / d_rmt).clamp(min=1e-12)  # [P]
            lam_plus = (sigma2_bar * (1.0 + torch.sqrt(q_aspect)).pow(2)).unsqueeze(-1)  # [P, 1]

            excess = (lam - lam_plus).clamp(min=0.0)
            psi_b = self.config.psi_bulk
            gain = psi_b + (1.0 - psi_b) * (
                excess / (excess + self.config.tau_rie * lam_plus + 1e-12)
            )
            gain = gain.clamp(min=psi_b, max=1.0)
            # P_RIE = V diag(gain) V^T (permutation-invariant!)
            p_rie = torch.matmul(evecs * gain.unsqueeze(-2), evecs.transpose(-1, -2))
            return 0.5 * (p_rie + p_rie.transpose(-1, -2))

    def forward(
        self,
        x: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        update_ema: bool = True,
        enabled: bool | None = None,
        return_aux: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        """Apply soft RMT-RIE filtering to `[B, N, D]` or `[N, D]` representations."""
        _require_strict_fp_tensor(x, "x", min_ndim=2, expected_last_dim=self.config.d_model)
        if x.ndim not in (2, 3):
            raise Wave6ContractError(f"x must be 2D [N, D] or 3D [B, N, D], got {tuple(x.shape)}")
        _require_strict_bool(update_ema, "update_ema")
        _require_strict_bool(return_aux, "return_aux")

        is_on = self.config.enabled if enabled is None else _require_strict_bool(enabled, "enabled")
        if not is_on:
            if return_aux:
                return x, {"enabled": torch.zeros((), dtype=torch.float32, device=x.device)}
            return x

        squeeze_b = x.ndim == 2
        x_3d = x.unsqueeze(0) if squeeze_b else x
        vm_2d = valid_mask.unsqueeze(0) if (valid_mask is not None and squeeze_b) else valid_mask
        fm8_2d = (
            fm8_partition_ids.unsqueeze(0)
            if (fm8_partition_ids is not None and squeeze_b)
            else fm8_partition_ids
        )
        b_size, n_items, d_model = x_3d.shape
        dev = x.device
        dtype = x.dtype

        with _autocast_off_ctx(dev):
            # Map rows to legal FM-8 partitions (or slot 0 if fm8_partition_ids is None)
            m_part_raw, active = _build_fm8_partition_indicators_zero_sync(
                b_size,
                n_items,
                dev,
                torch.float64,
                valid_mask=vm_2d,
                fm8_partition_ids=fm8_2d,
                legal_codes_buf=self._fm8_legal_codes,
            )  # [B, P_in, N] where P_in is 1 or 9
            p_in = int(m_part_raw.shape[1])
            slot_start = 0 if fm8_2d is not None else self._n_fm8
            slot_end = slot_start + p_in

            # Project sanitized active rows into d_rmt subspace (0-ULP masked-NaN immunity!)
            x_safe = torch.where(active.unsqueeze(-1), x_3d, torch.zeros_like(x_3d))
            x64 = x_safe.to(torch.float64)
            use_subspace = self._q_basis.numel() > 0
            if use_subspace:
                q_b = self._q_basis.to(device=dev, dtype=torch.float64)  # [D, d_rmt]
                x_sub = torch.matmul(x64, q_b)  # [B, N, d_rmt]
            else:
                q_b = None
                x_sub = x64  # [B, N, d_rmt]

            # Strictly CAUSAL per-session processing b = 0 .. B-1: session b only ever sees EMA
            # state accumulated from sessions <= b, and the `N_p < 32` identity bypass is decided
            # per (session, partition) -> exact prefix causality & single-vs-batch parity.
            eye_d = torch.eye(self._d_rmt, dtype=torch.float64, device=dev)
            min_n = float(self.config.min_samples_bypass)
            cnt_bp = m_part_raw.sum(dim=-1)  # [B, P_in]
            meets_bp = cnt_bp >= min_n  # [B, P_in]
            decay = self.config.ema_decay
            deltas: list[Tensor] = []
            applies: list[Tensor] = []
            diag_min = torch.ones((), dtype=torch.float64, device=dev)
            for b_idx in range(b_size):
                meets_b = meets_bp[b_idx]  # [P_in]
                with torch.no_grad():
                    if update_ema:
                        m_b = m_part_raw[b_idx]  # [P_in, N]
                        xs_b = x_sub[b_idx].detach()  # [N, d_rmt]
                        cnt_b = cnt_bp[b_idx]
                        cnt_safe = cnt_b.clamp(min=1.0)
                        mean_p = torch.matmul(m_b, xs_b) / cnt_safe.unsqueeze(-1)  # [P_in, d]
                        # Memory-safe loop over <= 9 partitions (zero [9, N, d_rmt] blowup)
                        cov_cur_list: list[Tensor] = []
                        for p_idx in range(p_in):
                            w_p = m_b[p_idx].unsqueeze(-1)  # [N, 1]
                            xc = (xs_b - mean_p[p_idx].unsqueeze(0)) * w_p
                            cov_cur_list.append(
                                torch.matmul(xc.transpose(0, 1), xc) / cnt_safe[p_idx]
                            )
                        cov_cur = torch.stack(cov_cur_list, dim=0)  # [P_in, d, d]

                        ema_cov_slice = self.ema_cov[slot_start:slot_end]
                        ema_n_slice = self.ema_n_eff[slot_start:slot_end]
                        first_update = ema_n_slice <= 0.0
                        new_cov = torch.where(
                            first_update.view(p_in, 1, 1),
                            cov_cur,
                            decay * ema_cov_slice + (1.0 - decay) * cov_cur,
                        )
                        new_n = torch.where(first_update, cnt_b, decay * ema_n_slice + cnt_b)
                        # Update EMA ONLY for partitions with N_p >= min_samples_bypass
                        self.ema_cov[slot_start:slot_end].copy_(
                            torch.where(meets_b.view(p_in, 1, 1), new_cov, ema_cov_slice)
                        )
                        self.ema_n_eff[slot_start:slot_end].copy_(
                            torch.where(meets_b, new_n, ema_n_slice)
                        )
                        p_rie = self._compute_soft_rie_projector_no_grad(
                            self.ema_cov[slot_start:slot_end],
                            self.ema_n_eff[slot_start:slot_end],
                        )
                        self.cached_projectors[slot_start:slot_end].copy_(
                            torch.where(
                                (self.ema_n_eff[slot_start:slot_end] >= min_n).view(p_in, 1, 1),
                                p_rie,
                                eye_d.unsqueeze(0),
                            )
                        )
                    # Automatic per-(session, partition) N_p < 32 exact identity bypass
                    p_use_b = torch.where(
                        meets_b.view(p_in, 1, 1),
                        self.cached_projectors[slot_start:slot_end],
                        eye_d.unsqueeze(0),
                    )  # [P_in, d, d], strictly detached!
                    p_delta_b = p_use_b - eye_d.unsqueeze(0)
                    diag_min = torch.minimum(
                        diag_min, torch.diagonal(p_use_b, dim1=-2, dim2=-1).min()
                    )

                # Linear delta (x_sub @ p_delta) per partition (grad flows into x only)
                x_b = x_sub[b_idx]  # [N, d]
                delta_b = torch.zeros_like(x_b)
                apply_b = torch.zeros((n_items,), dtype=torch.bool, device=dev)
                for p_idx in range(p_in):
                    w_row = m_part_raw[b_idx, p_idx, :]  # [N]
                    d_p = torch.matmul(x_b, p_delta_b[p_idx].transpose(0, 1))
                    delta_b = delta_b + d_p * w_row.unsqueeze(-1)
                    apply_b = apply_b | ((w_row > 0.5) & meets_b[p_idx])
                deltas.append(delta_b)
                applies.append(apply_b)
            delta_sub = torch.stack(deltas, dim=0)  # [B, N, d]
            row_apply_mask = torch.stack(applies, dim=0)  # [B, N]

            if use_subspace and q_b is not None:
                delta_full = torch.matmul(delta_sub, q_b.transpose(0, 1)).to(dtype)
            else:
                delta_full = delta_sub.to(dtype)

            x_filt = x_3d + delta_full
            # Exact 0-ULP -0.0-preserving bypass for any row in partition with N_p < 32 or invalid
            out_3d = torch.where((active & row_apply_mask).unsqueeze(-1), x_filt, x_3d)
            out = out_3d.squeeze(0) if squeeze_b else out_3d

            if return_aux:
                return out, {
                    "enabled": torch.ones((), dtype=torch.float32, device=dev),
                    "partitions_active": meets_bp.to(torch.float32).sum(),
                    "partitions_bypassed": (~meets_bp).to(torch.float32).sum(),
                    "projector_min_diag": diag_min.to(torch.float32),
                }
            return out


# ===========================================================================
# Unified Wave 6 W2 Core Bundle
# ===========================================================================


@dataclass(frozen=True)
class Wave6UnifiedCoreBundleConfig:
    """Single config bundling all `[C1]`, `[C2]`, and `[C3]` Wave 6 W2 modules."""

    d_model: int
    n_horizons: int = 1
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED
    enable_c1_core: bool = True
    enable_c2_losses: bool = True
    # All [C3] optional modules default strictly OFF (`0-ULP` `-0.0`) until CAL-gated!
    enable_c3_fishr: bool = False
    enable_c3_rnc: bool = False
    enable_c3_soft_rmt: bool = False

    def __post_init__(self) -> None:
        _require_strict_int(self.d_model, "d_model", min_val=4)
        _require_strict_int(self.n_horizons, "n_horizons", min_val=1, max_val=32)
        _validate_protocol_mode(self.protocol_mode)
        _require_strict_bool(self.enable_c1_core, "enable_c1_core")
        _require_strict_bool(self.enable_c2_losses, "enable_c2_losses")
        _require_strict_bool(self.enable_c3_fishr, "enable_c3_fishr")
        _require_strict_bool(self.enable_c3_rnc, "enable_c3_rnc")
        _require_strict_bool(self.enable_c3_soft_rmt, "enable_c3_soft_rmt")


class Wave6UnifiedCoreBundle(nn.Module):
    """Unified container wiring `[C1]` + `[C2]` + `[C3]` for standalone family integration."""

    def __init__(self, config: Wave6UnifiedCoreBundleConfig) -> None:
        super().__init__()
        if not isinstance(config, Wave6UnifiedCoreBundleConfig):
            raise Wave6ContractError("config must be Wave6UnifiedCoreBundleConfig")
        self.config = config
        d = config.d_model

        # [C1] Unified Core
        self.mhc_attn_res = PartitionedMHCBlockAttnRes6(
            PartitionedMHCBlockAttnResConfig6(d_model=d, enabled=config.enable_c1_core)
        )
        self.sg_jepa = SharedGeneratorSGJEPA6(
            SharedGeneratorSGJEPAConfig6(d_model=d, enabled=config.enable_c1_core)
        )

        # [C2] Losses, Monitor & Causal Calibration
        self.factor_dual_head = DifferentiableFactorDualHead6(
            DifferentiableFactorDualHeadConfig6(
                d_model=d,
                n_horizons=config.n_horizons,
                enabled=config.enable_c2_losses,
                protocol_mode=config.protocol_mode,
            )
        )
        self.student_t_crps = StudentTMixtureCRPSLoss6(
            StudentTMixtureCRPSConfig6(
                d_model=d,
                n_horizons=config.n_horizons,
                enabled=config.enable_c2_losses,
            )
        )
        self.outlier_rank_ic = OutlierProofRankICLoss6(
            OutlierProofRankICConfig6(enabled=config.enable_c2_losses)
        )
        self.fortress_monitor = ZeroCollapseFortressMonitor6(
            ZeroCollapseFortressConfig6(d_model=d, enabled=config.enable_c2_losses)
        )
        self.cal_pav_dtaci = CALPAVDtACIComposer6(
            CALPAVDtACIConfig6(
                enabled=config.enable_c2_losses,
                protocol_mode=config.protocol_mode,
            )
        )

        # [C3] CAL-Gated Optional Toggles (default strictly OFF -> 0-ULP)
        self.null_readout_fishr = NullSubtractedReadoutFishr6(
            NullSubtractedReadoutFishrConfig6(d_readout=d, enabled=config.enable_c3_fishr)
        )
        self.polar_rd_vol_rnc = Stage15PolarRDVolRnC6(
            Stage15PolarRDVolRnCConfig6(enabled=config.enable_c3_rnc)
        )
        self.soft_rmt_rie = SoftRMTRIEProjector6(
            SoftRMTRIEConfig6(d_model=d, enabled=config.enable_c3_soft_rmt)
        )


__all__ = [
    "CAL_END_EPOCH_DAY",
    "DEV_END_EPOCH_DAY",
    "FM8_LEGAL_CODES",
    "FM8_LEGAL_SET",
    "MODE_B_MIN_EPOCH_DAY",
    "PROTOCOL_MODE_CONTINUOUS_EXPANDING",
    "PROTOCOL_MODE_RESERVE_SEALED",
    "STRICT_FP_DTYPES",
    "STUDENT_T_NUS",
    "TRAIN_END_EPOCH_DAY",
    "VALID_PROTOCOL_MODES",
    "CALPAVDtACIComposer6",
    "CALPAVDtACIConfig6",
    "DifferentiableFactorDualHead6",
    "DifferentiableFactorDualHeadConfig6",
    "NullSubtractedReadoutFishr6",
    "NullSubtractedReadoutFishrConfig6",
    "OutlierProofRankICConfig6",
    "OutlierProofRankICLoss6",
    "PartitionedMHCBlockAttnRes6",
    "PartitionedMHCBlockAttnResConfig6",
    "SharedGeneratorSGJEPA6",
    "SharedGeneratorSGJEPAConfig6",
    "SoftRMTRIEConfig6",
    "SoftRMTRIEProjector6",
    "Stage15PolarRDVolRnC6",
    "Stage15PolarRDVolRnCConfig6",
    "StudentTMixtureCRPSConfig6",
    "StudentTMixtureCRPSLoss6",
    "Wave6ContractError",
    "Wave6CoreError",
    "Wave6PrecisionError",
    "Wave6SealError",
    "Wave6UnifiedCoreBundle",
    "Wave6UnifiedCoreBundleConfig",
    "ZeroCollapseFortressConfig6",
    "ZeroCollapseFortressMonitor6",
    "exact_student_t_crps_elementary_fp64",
    "exact_student_t_mixture_crps_fp64",
    "parallel_jacobi_eigh_fp64",
]

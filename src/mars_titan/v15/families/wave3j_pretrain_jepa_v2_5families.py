#!/usr/bin/env python3
"""Wave 3J - World-First Pre-Training JEPA V2 for MARS-TITAN V15 (strictly standalone `F1`-`F5`).

Strictly self-supervised world-model pre-training (ZERO supervised trade labels) built from first
principles on top of the canonical V15 contracts (`LEGAL_FM8_PARTITION_IDS`, `ERA_ABSENT = -1`).

Seven pillars:
  1. `TitansThreeMemJEPACoupler3J` (F1 crown jewel): exact 1-to-1 timescale coupling of the three
     causal Titans memories (Fast 1d-5d, Medium ~1 month, Slow 3 months-1 year) to the short,
     medium and structural JEPA horizons, a calibrated piecewise-linear latent-surprise write gate
     `g_k = clamp((s - tau_k) / w_k, 0, 1)` with `tau_fast < tau_med < tau_slow` so in-spread
     white noise (`s < tau_med`) leaves Medium/Slow memories bit-exact, and orthogonal read roles.
     A shared-weight `L//2` differential (noise-subtracting) causal Transformer encoder feeds a
     Chapman-Kolmogorov consistent latent flow `Phi_dt` (`Phi_0 = id` exactly).
  2. `DistributionalEnergyScoreJEPA3J`: K=4 RNG-free shock-conditioned latent futures (zero-mean
     Sylvester-Hadamard codes) trained with the strictly proper FP64 energy score.
  3. `MaskedCrossSectionalContagionJEPA3J`: O(N K) masked prediction of target stocks strictly from
     unmasked peers of the same legal FM-8 partition (null key: never an empty softmax).
  4. Intrinsic volatility clock: conditioning on calendar `dt` AND causal
     `dtau_vol = dt*(s/s_ref)^2` with exact 0-ULP `2^k` scale equivariance of normalized targets.
  5. `OrthogonalPredictiveSubspaceJEPA3J`: exact cross-sectional split `z = z_macro + z_idio`
     (`P_I` per FM-8 partition), online causal precision weighting, FP64 two-pass VICReg + srank.
  6. `StrictlyProperCRPSFZ0PhysicsHeads3J` + four hidden-physics targets (correlation-breakdown
     velocity, volatility term-structure inversion, signed downside liquidity asymmetry,
     overnight-to-intraday transmission with honest `[ERA_ABSENT] = -1` before 1992) and a
     Fissler-Ziegel FZ0 joint VaR/ES head on volatility-shock tails.
  7. Native standalone `F1..F5` heads + reversible attach handles + non-vacuous Z3 SMT proofs.

Hard guarantees: `#419` zero cross-family mixing, `#1934` strict IEEE-754 FP32/FP64 with ambient
autocast disabled, pre-layer NaN/Inf sanitization, zero hot-path host syncs, Mode-A epoch seals
(`[-16071, 13148] U [14610, 18627]`), 32-round NFKC/unquote path firewall, sign-preserving residual
addition `h + (-((-d) + 0.0))` (exact `-0.0` preservation), and `enabled=False` 0-ULP identity.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "ALLOWED_FAMILIES",
    "DEV_END_EPOCH_DAY",
    "ERA_ABSENT",
    "FM8_LEGAL_CODES",
    "FM8_PADDING_CODE",
    "FRESH",
    "INTRADAY_ERA_START_EPOCH_DAY",
    "JEPA_HORIZONS_DAYS",
    "MEMORY_SCALE_OF_HORIZON",
    "MODE_A_MIN_EPOCH_DAY",
    "MODE_B_START_EPOCH_DAY",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "STALE_PIT",
    "DifferentialCausalTimeBlock3J",
    "DistributionalEnergyScoreJEPA3J",
    "F1TitansJEPAHead3J",
    "F2SO2PhaseVelocityJEPAHead3J",
    "F3SemigroupMoEJEPAHead3J",
    "F4LiquidVolClockJEPAHead3J",
    "F5TabMEnsembleEnergyJEPAHead3J",
    "HiddenPhysicsTargets3J",
    "JEPABatch3J",
    "MaskedCrossSectionalContagionJEPA3J",
    "OrthogonalPredictiveSubspaceJEPA3J",
    "SemigroupLatentPredictor3J",
    "StrictlyProperCRPSFZ0PhysicsHeads3J",
    "TitansThreeMemJEPACoupler3J",
    "Wave3JContractError",
    "Wave3JFamilyError",
    "Wave3JJEPAConfig",
    "Wave3JPrecisionError",
    "Wave3JPretrainHandle",
    "Wave3JSealError",
    "align_future_physics_targets",
    "attach_wave3j_pretrain_jepa_v2",
    "build_family_jepa_head",
    "build_hidden_physics_targets_fp64",
    "build_partition_contagion_mask",
    "compute_vol_clock",
    "cosine_ema_momentum",
    "ema_update_target_",
    "energy_score_fp64",
    "energy_score_numpy_fp64",
    "fm8_partition_center",
    "fz0_loss_fp64",
    "fz0_loss_numpy_fp64",
    "gaussian_crps_fp64",
    "run_wave3j_certification_gates",
    "run_z3_wave3j_formal_proofs",
    "sign_preserving_add",
    "validate_mode_a_epochs_3j",
    "validate_source_firewall_3j",
    "vicreg_srank_fp64",
    "vol_normalize",
]

# ---------------------------------------------------------------------------
# Canonical constants (exactly aligned with mars_titan.v15 contracts) & typed errors
# ---------------------------------------------------------------------------

ALLOWED_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_PADDING_CODE: int = -1

MODE_A_MIN_EPOCH_DAY: int = -16071  # 1926-01-01
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01 (forbidden Reserve start)
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31 (forbidden Reserve end)
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 (Mode-A Discovery ceiling)
MODE_B_START_EPOCH_DAY: int = 19723  # 2024-01-01 (forbidden Mode B)
INTRADAY_ERA_START_EPOCH_DAY: int = 8035  # 1992-01-01 (reliable open prices / intraday era)

ERA_ABSENT: int = -1
STALE_PIT: int = 0
FRESH: int = 1

JEPA_HORIZONS_DAYS: tuple[int, ...] = (1, 5, 21, 63)
MEMORY_SCALE_OF_HORIZON: tuple[int, ...] = (0, 0, 1, 2)  # fast, fast, medium, slow
_CK_PAIRS: tuple[tuple[int, int], ...] = ((1, 4), (5, 16), (21, 42))
_N_PHYSICS: int = 4

_ALLOWED_INT_DTYPES: tuple[torch.dtype, ...] = (torch.int8, torch.int16, torch.int32, torch.int64)
_FIREWALL_ROUNDS: int = 32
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
_FORBIDDEN_EXACT_TOKENS: frozenset[str] = frozenset(
    {"eval", "reserve", "holdout", "omni", "modeb", "finra", "quantmind"}
)
_YEAR_TAG_RE = re.compile(
    r"(?:(?:19|20)\d{2}(?:eval|reserve|holdout))|(?:(?:eval|reserve|holdout)(?:19|20)\d{2})"
)
_SEPARATORS_RE = re.compile(r"[\s\-\.]+")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+|(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")
_LEGAL_PID_NP: np.ndarray = np.array((FM8_PADDING_CODE, *FM8_LEGAL_CODES), dtype=np.int64)


class Wave3JSealError(ValueError):
    """Fail-closed Mode-A / Reserve / EVAL / Mode-B / causality / firewall violation."""


class Wave3JPrecisionError(TypeError):
    """Fail-closed `#1934` strict IEEE-754 FP32/FP64 violation."""


class Wave3JFamilyError(ValueError):
    """Fail-closed `#419` standalone-family violation."""


class Wave3JContractError(ValueError):
    """Fail-closed malformed input, shape, hyperparameter or API contract violation."""


# ---------------------------------------------------------------------------
# Strict scalar / array validation helpers
# ---------------------------------------------------------------------------


def _req_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise Wave3JContractError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def _req_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise Wave3JContractError(f"{name} must be strict int, got {type(val).__name__}")
    return int(val)


def _req_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise Wave3JContractError(f"{name} must be a finite real, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise Wave3JContractError(f"{name} must be finite, got {out!r}")
    return out


def _validate_family(family_id: Any) -> str:
    if not isinstance(family_id, str) or family_id not in ALLOWED_FAMILIES:
        raise Wave3JFamilyError(f"family_id must be one of {ALLOWED_FAMILIES}, got {family_id!r}")
    return family_id


def _check_float_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, torch.Tensor):
        raise Wave3JPrecisionError(f"#1934: {name} must be torch.Tensor, got {type(t).__name__}")
    if t.dtype not in (torch.float32, torch.float64):
        raise Wave3JPrecisionError(f"#1934: {name} must be float32/float64, got {t.dtype}")
    return t


def _check_int_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, torch.Tensor) or t.dtype not in _ALLOWED_INT_DTYPES:
        raise Wave3JContractError(f"{name} must be a signed integer torch.Tensor")
    return t


def _check_bool_tensor(t: Any, name: str) -> Tensor:
    if not isinstance(t, torch.Tensor) or t.dtype != torch.bool:
        raise Wave3JContractError(f"{name} must be a bool torch.Tensor")
    return t


def _np_float(arr: Any, name: str, ndim: int) -> np.ndarray:
    if isinstance(arr, (np.ma.MaskedArray, memoryview)) or type(arr) is not np.ndarray:
        raise Wave3JPrecisionError(f"#1934: {name} must be an exact np.ndarray")
    if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise Wave3JPrecisionError(f"#1934: {name} must be float32/float64, got {arr.dtype}")
    if arr.ndim != ndim:
        raise Wave3JContractError(f"{name} expected ndim={ndim}, got shape={arr.shape}")
    return arr.astype(np.float64, copy=False)


def _np_int(arr: Any, name: str, ndim: int) -> np.ndarray:
    if isinstance(arr, (np.ma.MaskedArray, memoryview)) or type(arr) is not np.ndarray:
        raise Wave3JContractError(f"{name} must be an exact integer np.ndarray")
    if arr.dtype == np.dtype(np.bool_) or not np.issubdtype(arr.dtype, np.integer):
        raise Wave3JContractError(f"{name} must have an integer dtype, got {arr.dtype}")
    if arr.ndim != ndim:
        raise Wave3JContractError(f"{name} expected ndim={ndim}, got shape={arr.shape}")
    return arr.astype(np.int64, copy=False)


def _np_bool(arr: Any, name: str, shape: tuple[int, ...]) -> np.ndarray:
    if isinstance(arr, (np.ma.MaskedArray, memoryview)) or type(arr) is not np.ndarray:
        raise Wave3JContractError(f"{name} must be an exact bool np.ndarray")
    if arr.dtype != np.dtype(np.bool_) or arr.shape != shape:
        raise Wave3JContractError(f"{name} must be bool with shape {shape}")
    return arr


def _validate_codes(codes: Sequence[int]) -> tuple[int, ...]:
    if not isinstance(codes, (tuple, list)) or len(codes) == 0:
        raise Wave3JContractError("active_fm8_codes must be a non-empty sequence")
    out: list[int] = []
    for c in codes:
        ci = _req_int(c, "active_fm8_codes element")
        if ci not in FM8_LEGAL_CODES:
            raise Wave3JContractError(f"illegal FM-8 code {ci}; legal={FM8_LEGAL_CODES}")
        if ci in out:
            raise Wave3JContractError(f"duplicate FM-8 code {ci}")
        out.append(ci)
    return tuple(out)


# ---------------------------------------------------------------------------
# Mode-A epoch seal & 32-round path firewall
# ---------------------------------------------------------------------------


def validate_mode_a_epochs_3j(
    epochs: Any,
    *,
    require_strictly_increasing: bool = False,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
) -> np.ndarray:
    """Allow only `[-16071, 13148] U [14610, max_allowed_day <= 18627]`, never Reserve-spanning."""
    mx = _req_int(max_allowed_day, "max_allowed_day")
    if mx > DEV_END_EPOCH_DAY or mx < MODE_A_MIN_EPOCH_DAY:
        raise Wave3JSealError(f"max_allowed_day={mx} outside Mode-A Discovery")
    ep = _np_int(epochs, "epochs", 1)
    if ep.size == 0:
        raise Wave3JSealError("epochs cannot be empty")
    if int(ep.min()) < MODE_A_MIN_EPOCH_DAY:
        raise Wave3JSealError(f"PRE_1926_BREACH: {int(ep.min())} < {MODE_A_MIN_EPOCH_DAY}")
    if int(ep.max()) >= MODE_B_START_EPOCH_DAY:
        raise Wave3JSealError(f"MODE_B_BREACH: {int(ep.max())} >= {MODE_B_START_EPOCH_DAY}")
    if int(ep.max()) > mx:
        raise Wave3JSealError(f"EVAL_BREACH: {int(ep.max())} > {mx}")
    in_res = (ep >= RESERVE_START_EPOCH_DAY) & (ep <= RESERVE_END_EPOCH_DAY)
    if bool(np.any(in_res)):
        raise Wave3JSealError(f"RESERVE_BREACH: epoch {int(ep[in_res][0])} in [13149, 14609]")
    if ep.size > 1:
        if int(ep.min()) < RESERVE_START_EPOCH_DAY and int(ep.max()) > RESERVE_END_EPOCH_DAY:
            raise Wave3JSealError(
                "RESERVE_SPANNING_SEQUENCE: segment bridges pre-2006 and post-2009"
            )
        if require_strictly_increasing and bool(np.any(np.diff(ep) <= 0)):
            raise Wave3JSealError("epochs must be strictly increasing")
    return ep


def _validate_mode_a_day(day: Any, name: str) -> int:
    """Validate a single scalar epoch day against Mode-A Discovery bounds."""
    d = _req_int(day, name)
    validate_mode_a_epochs_3j(np.array([d], dtype=np.int64))
    return d


def _validate_cpu_active_days(days: Tensor, active_mask: Tensor, ref_days: Sequence[int]) -> None:
    """Validate active/matured epoch-day tensor entries on host CPU via zero-copy NumPy view."""
    if days.device.type != "cpu" or active_mask.device.type != "cpu":
        return
    d_np = days.detach().numpy()
    m_np = active_mask.detach().numpy()
    active_vals = d_np[m_np].reshape(-1)
    if active_vals.size > 0:
        combined = np.concatenate(
            [active_vals.astype(np.int64, copy=False), np.asarray(ref_days, dtype=np.int64)]
        )
        validate_mode_a_epochs_3j(combined)


def _validate_cpu_fm8_ids(pid: Tensor) -> None:
    """Reject any FM-8 partition ID outside `{-1} | set(FM8_LEGAL_CODES)` on host CPU."""
    if pid.device.type != "cpu":
        return
    arr = pid.detach().numpy()
    ok = np.isin(arr, _LEGAL_PID_NP)
    if not bool(ok.all()):
        bad = sorted({int(x) for x in arr[~ok].tolist()})
        raise Wave3JContractError(
            f"illegal fm8_partition_ids {bad}; allowed={(-1, *FM8_LEGAL_CODES)}"
        )


def _mode_a_day_ok_tensor(days: Tensor, ref_day: int) -> Tensor:
    """Pure on-device Mode-A + non-Reserve-bridging boolean mask (0 host syncs)."""
    d = days.to(torch.int64)
    in_bounds = (d >= MODE_A_MIN_EPOCH_DAY) & (d <= DEV_END_EPOCH_DAY)
    not_res = (d < RESERVE_START_EPOCH_DAY) | (d > RESERVE_END_EPOCH_DAY)
    same_side = (
        (d < RESERVE_START_EPOCH_DAY)
        if (ref_day < RESERVE_START_EPOCH_DAY)
        else (d > RESERVE_END_EPOCH_DAY)
    )
    return in_bounds & not_res & same_side


def validate_source_firewall_3j(source_names: Sequence[str] | str) -> tuple[str, ...]:
    """32-round NFKC + unquote firewall: ASCII-only, no control chars, no traversal, no Tier-B/C."""
    items = (source_names,) if isinstance(source_names, str) else tuple(source_names)
    if len(items) == 0:
        raise Wave3JSealError("source_names must be non-empty")
    out: list[str] = []
    for raw in items:
        if not isinstance(raw, str) or not raw.strip():
            raise Wave3JSealError(f"invalid source name {raw!r}")
        s = raw
        for _ in range(_FIREWALL_ROUNDS):
            nxt = unicodedata.normalize("NFKC", unquote(s))
            if nxt == s:
                break
            s = nxt
        else:
            raise Wave3JSealError(f"FIREWALL: decoding did not reach a fixed point for {raw!r}")
        if any((ord(ch) > 126) or (ord(ch) < 32) for ch in s):
            raise Wave3JSealError(f"FIREWALL: non-ASCII or control character in {raw!r}")
        norm = s.replace("\\", "/").lower()
        segs = [seg for seg in norm.split("/") if seg]
        if any(seg in ("..", ".") for seg in segs) or norm.startswith("~"):
            raise Wave3JSealError(f"FIREWALL: path traversal in {raw!r}")
        canon = _SEPARATORS_RE.sub("_", norm)
        for sub in _FORBIDDEN_SUBSTRINGS:
            if sub in canon:
                raise Wave3JSealError(f"FIREWALL: forbidden pattern {sub!r} in {raw!r}")
        if _YEAR_TAG_RE.search(canon.replace("_", "")) is not None:
            raise Wave3JSealError(f"FIREWALL: forbidden year-tagged split in {raw!r}")
        for tok in _TOKEN_SPLIT_RE.split(canon):
            if tok in _FORBIDDEN_EXACT_TOKENS:
                raise Wave3JSealError(f"FIREWALL: forbidden token {tok!r} in {raw!r}")
        out.append(raw)
    return tuple(out)


# ---------------------------------------------------------------------------
# Exact numerical primitives (sync-free)
# ---------------------------------------------------------------------------


def sign_preserving_add(base: Tensor, delta: Tensor) -> Tensor:
    """IEEE-754 sign-exact residual add `base + (-((-delta) + 0.0))`.

    For `delta = +-0.0` the transformed increment is `-0.0`, the additive identity, so `base` is
    returned bit-exactly (including `-0.0`); for every nonzero `delta` the increment equals `delta`
    exactly (proved in Float64 by `Z3_W3J_T1`). Gradient w.r.t. both inputs is exactly 1.
    """
    _check_float_tensor(base, "base")
    _check_float_tensor(delta, "delta")
    return base + (-((-delta) + 0.0))


def _safe_norm(x: Tensor, dim: int = -1, *, keepdim: bool = False) -> Tensor:
    """Pre-scaled double-where Euclidean norm: exact & finite grads across `[1e-300..1e200]`."""
    sc = x.abs().amax(dim=dim, keepdim=True).detach()
    sc_pos = sc > 0
    sc_safe = torch.where(sc_pos, sc, torch.ones_like(sc))
    u = x / sc_safe
    sq = (u * u).sum(dim=dim, keepdim=True)
    pos = sc_pos & (sq > 0)
    out = torch.where(
        pos,
        sc_safe * torch.sqrt(torch.where(pos, sq, torch.ones_like(sq))),
        torch.zeros_like(sq),
    )
    return out if keepdim else out.squeeze(dim)


def _rms(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    x64 = x.to(torch.float64)
    y = x64 * torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return y.to(x.dtype) * weight.to(x.dtype)


def _lin(x: Tensor, layer: nn.Linear) -> Tensor:
    w = layer.weight.to(dtype=x.dtype)
    b = None if layer.bias is None else layer.bias.to(dtype=x.dtype)
    return F.linear(x, w, b)


def _masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    mf = mask.to(dtype=x.dtype)
    return (torch.where(mask, x, torch.zeros_like(x)) * mf).sum() / mf.sum().clamp_min(1.0)


def _fm8_membership(pid: Tensor, codes: Tensor, ok: Tensor) -> Tensor:
    """[B, N, P] boolean membership restricted to configured legal codes and eligible rows."""
    return (pid.to(torch.int64).unsqueeze(-1) == codes.view(1, 1, -1)) & ok.unsqueeze(-1)


def fm8_partition_center(x: Tensor, membership: Tensor) -> tuple[Tensor, Tensor]:
    """Exact `P_I` split per FM-8 partition: returns `(x_macro, x_idio)` with `x = macro + idio`.

    `x`: `[B, N, D]`, `membership`: `[B, N, P]`. Rows outside every partition get zero macro and
    zero idio. Sum over a partition of `macro_i . idio_i` is exactly 0 in real arithmetic.
    """
    _check_float_tensor(x, "x")
    _check_bool_tensor(membership, "membership")
    mf = membership.to(dtype=x.dtype)  # [B, N, P]
    in_any = membership.any(dim=-1, keepdim=True)
    xs = torch.where(in_any, x, torch.zeros_like(x))
    counts = mf.sum(dim=1).clamp_min(1.0)  # [B, P]
    part_mean = torch.einsum("bnp,bnd->bpd", mf, xs) / counts.unsqueeze(-1)  # [B, P, D]
    macro = torch.einsum("bnp,bpd->bnd", mf, part_mean)
    idio = torch.where(in_any, xs - macro, torch.zeros_like(xs))
    return macro, idio


def vol_normalize(x: Tensor, sigma: Tensor) -> Tensor:
    """Causal volatility normalization `x / sigma` (exactly `2^k` scale-equivariant)."""
    _check_float_tensor(x, "x")
    _check_float_tensor(sigma, "sigma")
    return x / sigma.unsqueeze(-1) if x.ndim == sigma.ndim + 1 else x / sigma


def compute_vol_clock(delta_t: Tensor, sigma: Tensor, membership: Tensor) -> Tensor:
    """Intrinsic clock `dtau = dt * (sigma / mean_partition(sigma))^2` (causal sigma <= t).

    Exactly invariant (0-ULP) under `sigma -> 2^k sigma` because sums, means and ratios of values
    sharing an exact power-of-two scale commute with IEEE-754 rounding (no overflow/subnormals).
    """
    _check_float_tensor(delta_t, "delta_t")
    _check_float_tensor(sigma, "sigma")
    _check_bool_tensor(membership, "membership")
    mf = membership.to(dtype=sigma.dtype)
    in_any = membership.any(dim=-1)
    sig = torch.where(in_any, sigma, torch.zeros_like(sigma))
    ref_p = torch.einsum("bnp,bn->bp", mf, sig) / mf.sum(dim=1).clamp_min(1.0)
    ref = torch.einsum("bnp,bp->bn", mf, ref_p)
    safe_ref = torch.where(in_any & (ref > 0), ref, torch.ones_like(ref))
    ratio = torch.where(in_any & (ref > 0), sig / safe_ref, torch.ones_like(sig))
    return delta_t * ratio * ratio


def _hadamard_codes(k: int) -> Tensor:
    """Zero-mean Sylvester-Hadamard shock codes `[K, K-1]` (columns sum to exactly 0)."""
    if k < 2 or (k & (k - 1)) != 0:
        raise Wave3JContractError(f"k_scenarios must be a power of two >= 2, got {k}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < k:
        h = np.block([[h, h], [h, -h]])
    return torch.from_numpy(h[:, 1:].copy())


# ---------------------------------------------------------------------------
# Strictly proper scoring rules (FP64; torch + NumPy oracles)
# ---------------------------------------------------------------------------


def energy_score_fp64(scen: Tensor, y: Tensor, *, estimator: str = "fair") -> Tensor:
    """Per-row energy score `E||X - y|| - 0.5 E||X - X'||` for `scen [M, K, D]`, `y [M, D]`.

    `estimator="nrg"` divides the pair term by `K^2` (matches scoringrules default, always >= 0);
    `estimator="fair"` divides by `K(K-1)` (unbiased). Computed in FP64, returned in input dtype.
    """
    _check_float_tensor(scen, "scen")
    _check_float_tensor(y, "y")
    if estimator not in ("fair", "nrg"):
        raise Wave3JContractError(f"estimator must be 'fair' or 'nrg', got {estimator!r}")
    k = scen.shape[-2]
    if k < 2:
        raise Wave3JContractError("energy score needs at least 2 scenarios")
    s64 = scen.to(torch.float64)
    y64 = y.to(torch.float64)
    term1 = _safe_norm(s64 - y64.unsqueeze(-2), dim=-1).mean(dim=-1)
    iu = torch.triu_indices(k, k, offset=1, device=scen.device)
    pair = _safe_norm(s64[..., iu[0], :] - s64[..., iu[1], :], dim=-1).sum(dim=-1) * 2.0
    denom = float(k * k) if estimator == "nrg" else float(k * (k - 1))
    return (term1 - 0.5 * pair / denom).to(scen.dtype)


def energy_score_numpy_fp64(
    scen: np.ndarray, y: np.ndarray, *, estimator: str = "fair"
) -> np.ndarray:
    """NumPy FP64 oracle of `energy_score_fp64` (all K^2 pairs, explicit loops over K)."""
    s = np.asarray(scen, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    k = s.shape[-2]
    t1 = np.linalg.norm(s - yy[..., None, :], axis=-1).mean(axis=-1)
    acc = np.zeros(s.shape[:-2], dtype=np.float64)
    for a in range(k):
        for b in range(k):
            acc += np.linalg.norm(s[..., a, :] - s[..., b, :], axis=-1)
    denom = float(k * k) if estimator == "nrg" else float(k * (k - 1))
    return t1 - 0.5 * acc / denom


def gaussian_crps_fp64(mu: Tensor, sigma: Tensor, y: Tensor) -> Tensor:
    """Closed-form Gaussian CRPS in FP64 (matches `scoringrules.crps_normal`, subnormal-safe)."""
    m = _check_float_tensor(mu, "mu").to(torch.float64)
    s = _check_float_tensor(sigma, "sigma").to(torch.float64)
    yy = _check_float_tensor(y, "y").to(torch.float64)
    diff = yy - m
    abs_diff = torch.abs(diff)
    tiny = (s < 1.0e-150) | (abs_diff > 1.0e150 * s)
    s_safe = torch.where(tiny, torch.ones_like(s), s)
    z = torch.where(tiny, torch.zeros_like(diff), diff / s_safe)
    cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    pdf = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    crps = s_safe * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi))
    abs_pos = abs_diff > 0
    abs_safe = torch.where(
        abs_pos,
        torch.abs(torch.where(abs_pos, diff, torch.ones_like(diff))),
        torch.zeros_like(diff),
    )
    return torch.where(tiny, abs_safe, crps).to(mu.dtype)


def fz0_loss_fp64(var: Tensor, es: Tensor, y: Tensor, alpha: float) -> Tensor:
    """Fissler-Ziegel FZ0 joint (VaR, ES) loss (Patton-Ziegel-Chen 2019); requires `es < 0`.

    `FZ0 = -(1/(alpha e)) 1{y<=v}(v-y) + v/e + log(-e) - 1`
         `= -QS_alpha(y, v)/(alpha e) + y/e + log(-e) - 1`  (exact identity, `Z3_W3J_T2`).
    """
    a = _req_float(alpha, "alpha")
    if not (0.0 < a < 1.0):
        raise Wave3JContractError(f"alpha must lie in (0, 1), got {a}")
    v = _check_float_tensor(var, "var").to(torch.float64)
    e = _check_float_tensor(es, "es").to(torch.float64)
    yy = _check_float_tensor(y, "y").to(torch.float64)
    ind = (yy <= v).to(torch.float64)
    out = -(ind * (v - yy)) / (float(a) * e) + v / e + torch.log(-e) - 1.0
    return out.to(var.dtype)


def fz0_loss_numpy_fp64(var: np.ndarray, es: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    v = np.asarray(var, dtype=np.float64)
    e = np.asarray(es, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    ind = (yy <= v).astype(np.float64)
    return -(ind * (v - yy)) / (alpha * e) + v / e + np.log(-e) - 1.0


def vicreg_srank_fp64(
    z: Tensor, mask: Tensor, *, eps: float = 1e-4
) -> tuple[Tensor, Tensor, Tensor]:
    """FP64 two-pass VICReg (variance hinge, off-diagonal covariance) + effective rank (srank).

    `z`: `[M, D]`, `mask`: `[M]`. Returns `(var_loss, cov_loss, srank)` with zero host syncs.
    """
    _check_float_tensor(z, "z")
    _check_bool_tensor(mask, "mask")
    e_val = _req_float(eps, "eps")
    if e_val <= 0.0:
        raise Wave3JContractError(f"eps must be > 0, got {e_val}")
    z64 = torch.where(
        mask.unsqueeze(-1), z.to(torch.float64), torch.zeros_like(z, dtype=torch.float64)
    )
    mf = mask.to(torch.float64).unsqueeze(-1)
    n = mf.sum().clamp_min(2.0)
    mu = (z64 * mf).sum(dim=0) / n  # pass 1
    dz = (z64 - mu) * mf  # pass 2
    cov = dz.T @ dz / (n - 1.0)
    var = torch.diagonal(cov)
    std = torch.sqrt(var + float(e_val))
    var_loss = F.relu(1.0 - std).mean()
    d = cov.shape[0]
    off = cov - torch.diag(var)
    cov_loss = (off * off).sum() / float(d)
    ev = torch.linalg.eigvalsh(0.5 * (cov + cov.T)).clamp_min(0.0)
    p = ev / ev.sum().clamp_min(1e-30)
    ent = -(
        torch.where(
            p > 0, p * torch.log(torch.where(p > 0, p, torch.ones_like(p))), torch.zeros_like(p)
        )
    ).sum()
    return var_loss.to(z.dtype), cov_loss.to(z.dtype), torch.exp(ent).to(z.dtype)


# ---------------------------------------------------------------------------
# EMA target encoder utilities
# ---------------------------------------------------------------------------


def cosine_ema_momentum(
    step: int, total_steps: int, *, base: float = 0.996, final: float = 1.0
) -> float:
    """Cosine EMA momentum schedule `base -> final` (JEPA/BYOL standard, recipe 0.996 -> 1.0)."""
    st = _req_int(step, "step")
    tot = _req_int(total_steps, "total_steps")
    b = _req_float(base, "base")
    f = _req_float(final, "final")
    if tot < 1 or st < 0 or not (0.0 < b <= f <= 1.0):
        raise Wave3JContractError("invalid EMA momentum schedule arguments")
    frac = min(1.0, st / float(tot))
    return f - (f - b) * 0.5 * (1.0 + math.cos(math.pi * frac))


@torch.no_grad()
def ema_update_target_(online: nn.Module, target: nn.Module, momentum: float) -> None:
    """In-place EMA `target <- m target + (1 - m) online` over matching float parameters."""
    m = _req_float(momentum, "momentum")
    if not (0.0 <= m <= 1.0):
        raise Wave3JContractError("momentum must lie in [0, 1]")
    on = dict(online.named_parameters())
    for name, p_t in target.named_parameters():
        if name not in on or on[name].shape != p_t.shape:
            raise Wave3JContractError(f"EMA parameter mismatch at {name!r}")
        p_t.mul_(m).add_(on[name].detach().to(p_t.dtype), alpha=1.0 - m)


# ---------------------------------------------------------------------------
# Pillar 1a: shared-weight L//2 differential (noise-subtracting) causal Transformer block
# ---------------------------------------------------------------------------


class DifferentialCausalTimeBlock3J(nn.Module):
    """Pre-RMSNorm causal Differential Attention over the per-asset context window + SwiGLU.

    Cost `O(N L^2 D)` (linear in N). Both residuals use `sign_preserving_add`.
    """

    def __init__(
        self, d: int, n_heads: int, *, mlp_mult: int = 2, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()
        if d % n_heads != 0:
            raise Wave3JContractError(f"latent_dim {d} not divisible by n_heads {n_heads}")
        self.d = d
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.norm1_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.q1 = nn.Linear(d, d, bias=False, dtype=dtype)
        self.q2 = nn.Linear(d, d, bias=False, dtype=dtype)
        self.k1 = nn.Linear(d, d, bias=False, dtype=dtype)
        self.k2 = nn.Linear(d, d, bias=False, dtype=dtype)
        self.v = nn.Linear(d, d, bias=False, dtype=dtype)
        self.out = nn.Linear(d, d, bias=False, dtype=dtype)
        self.lam_raw = nn.Parameter(torch.full((n_heads,), -1.1, dtype=dtype))
        self.norm2_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.w_gate = nn.Linear(d, mlp_mult * d, bias=False, dtype=dtype)
        self.w_up = nn.Linear(d, mlp_mult * d, bias=False, dtype=dtype)
        self.w_down = nn.Linear(mlp_mult * d, d, bias=False, dtype=dtype)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.w_down.weight.mul_(0.5)

    def _heads(self, x: Tensor) -> Tensor:
        m, seq, _ = x.shape
        return x.view(m, seq, self.n_heads, self.dh).transpose(1, 2)

    def forward(self, x: Tensor) -> Tensor:
        m, seq, d = x.shape
        h = _rms(x, self.norm1_w)
        q1, q2 = self._heads(_lin(h, self.q1)), self._heads(_lin(h, self.q2))
        k1, k2 = self._heads(_lin(h, self.k1)), self._heads(_lin(h, self.k2))
        v = self._heads(_lin(h, self.v))
        scale = 1.0 / math.sqrt(float(self.dh))
        future = torch.triu(torch.ones(seq, seq, dtype=torch.bool, device=x.device), diagonal=1)
        neg = torch.finfo(x.dtype).min
        l1 = (q1 @ k1.transpose(-1, -2)) * scale
        l2 = (q2 @ k2.transpose(-1, -2)) * scale
        l1 = l1.masked_fill(future, neg)
        l2 = l2.masked_fill(future, neg)
        lam = torch.sigmoid(self.lam_raw.to(x.dtype)).view(1, -1, 1, 1)
        att = F.softmax(l1, dim=-1) - lam * F.softmax(l2, dim=-1)
        y = (att @ v).transpose(1, 2).reshape(m, seq, d)
        x = sign_preserving_add(x, _lin(y, self.out))
        h2 = _rms(x, self.norm2_w)
        mlp = _lin(F.silu(_lin(h2, self.w_gate)) * _lin(h2, self.w_up), self.w_down)
        return sign_preserving_add(x, mlp)


class SemigroupLatentPredictor3J(nn.Module):
    """Shared-weight `L//2` encoder + Chapman-Kolmogorov consistent latent flow `Phi_(dt, dtau)`.

    `Phi_(0, 0) = id` bit-exactly: the increment is scaled by `-expm1(-dt / tau_flow)` which is
    exactly `+0.0` at `dt = 0`, and `sign_preserving_add` maps a zero increment to the identity.
    """

    def __init__(
        self,
        d: int,
        n_heads: int,
        n_passes: int,
        *,
        tau_flow: float = 21.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if n_passes not in (2, 3):
            raise Wave3JContractError(
                f"n_passes must be 2 (canonical) or 3 (comparative), got {n_passes}"
            )
        self.d = d
        self.n_passes = n_passes
        self.tau_flow = float(tau_flow)
        self.block = DifferentialCausalTimeBlock3J(d, n_heads, dtype=dtype)
        self.emb = nn.Linear(2, d, dtype=dtype)
        self.flow_norm_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.flow_in = nn.Linear(2 * d, 2 * d, dtype=dtype)
        self.flow_out = nn.Linear(d, d, dtype=dtype)

    def encode(self, h_seq: Tensor) -> Tensor:
        """Apply the SAME block `n_passes` times (exact shared storage) and read the last step."""
        x = h_seq
        for _ in range(self.n_passes):
            x = self.block(x)
        return x[:, -1, :]

    def _time_emb(self, dt: Tensor, dtau: Tensor) -> Tensor:
        feats = torch.stack(
            [torch.log1p(dt.clamp_min(0.0)), torch.log1p(dtau.clamp_min(0.0))], dim=-1
        )
        return _lin(feats, self.emb)

    def flow_increment(self, z: Tensor, dt: Tensor, dtau: Tensor) -> Tensor:
        e = self._time_emb(dt, dtau)
        u = _lin(torch.cat([_rms(z, self.flow_norm_w), e], dim=-1), self.flow_in)
        a, b = u.chunk(2, dim=-1)
        return torch.tanh(_lin(F.silu(a) * b, self.flow_out))

    def flow(self, z: Tensor, dt: Tensor, dtau: Tensor) -> Tensor:
        coef = -torch.expm1(-dt.clamp_min(0.0) / self.tau_flow)
        return sign_preserving_add(z, coef.unsqueeze(-1) * self.flow_increment(z, dt, dtau))


# ---------------------------------------------------------------------------
# Pillar 1b: Titans three-memory <-> JEPA timescale coupler
# ---------------------------------------------------------------------------


class TitansThreeMemJEPACoupler3J(nn.Module):
    """Exact 1-to-1 coupling of Fast/Medium/Slow memories to short/medium/structural JEPA.

    Write rule (strictly causal; `mat_day < cur_day` else the write is exactly zero):
      `M_k <- M_k (+) theta_k * g_k(s) * (v - M_k)`, `g_k(s) = clamp((s - tau_k) / w_k, 0, 1)`,
    with `theta_fast >= theta_med >= theta_slow` and `tau_fast < tau_med < tau_slow`. `(+)` is the
    sign-exact add, so any zero gate leaves the memory bit-exact. Reads are zero-init gated.
    """

    def __init__(
        self,
        d: int,
        *,
        taus: tuple[float, float, float] = (0.5, 1.5, 3.0),
        widths: tuple[float, float, float] = (1.0, 1.0, 1.0),
        theta_max_fast: float = 0.5,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if not (0.0 <= taus[0] < taus[1] < taus[2]):
            raise Wave3JContractError(f"taus must satisfy 0 <= fast < med < slow, got {taus}")
        if min(widths) <= 0.0:
            raise Wave3JContractError("widths must be strictly positive")
        if not (0.0 < theta_max_fast <= 1.0):
            raise Wave3JContractError("theta_max_fast must lie in (0, 1]")
        self.d = d
        self.register_buffer("taus", torch.tensor(taus, dtype=dtype), persistent=True)
        self.register_buffer("widths", torch.tensor(widths, dtype=dtype), persistent=True)
        self.theta_max_fast = float(theta_max_fast)
        self.theta_raw = nn.Parameter(torch.tensor([0.0, -1.0, -2.0], dtype=dtype))
        self.read_proj = nn.ModuleList([nn.Linear(d, d, bias=False, dtype=dtype) for _ in range(3)])
        self.mem_head = nn.ModuleList([nn.Linear(d, d, bias=False, dtype=dtype) for _ in range(3)])
        self.gamma_read = nn.Parameter(torch.zeros(d, dtype=dtype))
        self.gamma_mem = nn.Parameter(torch.zeros(3, d, dtype=dtype))

    def write_rates(self) -> Tensor:
        s = torch.sigmoid(self.theta_raw)
        fast = self.theta_max_fast * s[0]
        med = fast * s[1]
        slow = med * s[2]
        return torch.stack([fast, med, slow])

    def gates(self, surprise: Tensor) -> Tensor:
        """`[..., 3]` piecewise-linear gates, monotone ordered `g_slow <= g_med <= g_fast`."""
        s = surprise.unsqueeze(-1)
        return ((s - self.taus.to(s.dtype)) / self.widths.to(s.dtype)).clamp(0.0, 1.0)

    def _write_tensor_step(
        self,
        memories: tuple[Tensor, Tensor, Tensor],
        value: Tensor,
        surprise: Tensor,
        surprise_mat_day: Tensor,
        cd: int,
        row_ok: Tensor,
    ) -> tuple[tuple[Tensor, Tensor, Tensor], Tensor]:
        matured = (surprise_mat_day.to(torch.int64) < cd) & _mode_a_day_ok_tensor(
            surprise_mat_day, cd
        )
        s_ok = row_ok & matured & torch.isfinite(surprise)
        s_clean = torch.where(s_ok, surprise, torch.zeros_like(surprise))
        g = self.gates(s_clean) * s_ok.unsqueeze(-1).to(surprise.dtype)  # [B, N, 3]
        rates = self.write_rates().detach().to(value.dtype)
        v = torch.where(row_ok.unsqueeze(-1), value.detach(), torch.zeros_like(value))
        new: list[Tensor] = []
        for k in range(3):
            mk = memories[k]
            step = (rates[k] * g[..., k]).unsqueeze(-1) * (v - mk)
            step = torch.where(s_ok.unsqueeze(-1), step, torch.zeros_like(step))
            new.append(sign_preserving_add(mk, step).detach())
        return (new[0], new[1], new[2]), g.detach()

    def write(
        self,
        memories: tuple[Tensor, Tensor, Tensor],
        value: Tensor,
        surprise: Tensor,
        surprise_mat_day: Tensor,
        cur_day: int,
        row_ok: Tensor,
    ) -> tuple[tuple[Tensor, Tensor, Tensor], Tensor]:
        cd = _validate_mode_a_day(cur_day, "cur_day")
        _check_int_tensor(surprise_mat_day, "surprise_mat_day")
        _check_bool_tensor(row_ok, "row_ok")
        matured_active = row_ok & (surprise_mat_day.to(torch.int64) < cd)
        _validate_cpu_active_days(surprise_mat_day, matured_active, (cd,))
        return self._write_tensor_step(memories, value, surprise, surprise_mat_day, cd, row_ok)

    def read(self, h: Tensor, memories: tuple[Tensor, Tensor, Tensor]) -> Tensor:
        r = _lin(memories[0], self.read_proj[0])
        r = r + _lin(memories[1], self.read_proj[1])
        r = r + _lin(memories[2], self.read_proj[2])
        return sign_preserving_add(h, self.gamma_read.to(h.dtype) * r)

    def memory_prediction(self, memories: tuple[Tensor, Tensor, Tensor], scale: int) -> Tensor:
        return self.gamma_mem[scale].to(memories[scale].dtype) * _lin(
            memories[scale], self.mem_head[scale]
        )

    def orthogonality_penalty(self) -> Tensor:
        """`sum_{i<j} ||R_i^T R_j||_F^2 / d^2` (orthogonal read-role separation)."""
        w = [p.weight for p in self.read_proj]
        pen = torch.zeros((), dtype=w[0].dtype, device=w[0].device)
        for i in range(3):
            for j in range(i + 1, 3):
                g = w[i].T @ w[j]
                pen = pen + (g * g).sum()
        return pen / float(self.d * self.d)


# ---------------------------------------------------------------------------
# Pillar 2: distributional energy-score JEPA (K RNG-free shock-conditioned futures)
# ---------------------------------------------------------------------------


class DistributionalEnergyScoreJEPA3J(nn.Module):
    """K scenarios `z_k = z_hat + softplus(s(z_hat)) * (A xi_k)` with zero-mean Hadamard codes.

    Codes satisfy `sum_k xi_k = 0`, so the scenario mean equals `z_hat` (up to FP rounding) and the
    learned spread is calibrated purely by the strictly proper energy score. Zero RNG usage.
    """

    def __init__(self, d: int, k_scenarios: int = 4, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        codes = _hadamard_codes(k_scenarios).to(dtype)
        self.k = k_scenarios
        self.register_buffer("codes", codes, persistent=True)  # [K, K-1]
        self.shock = nn.Linear(k_scenarios - 1, d, bias=False, dtype=dtype)
        self.spread_norm_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.spread = nn.Linear(d, d, dtype=dtype)
        with torch.no_grad():
            self.shock.weight.mul_(0.1)
            nn.init.constant_(self.spread.bias, -2.0)

    def scenarios(self, z_hat: Tensor) -> Tensor:
        sig = F.softplus(_lin(_rms(z_hat, self.spread_norm_w), self.spread))  # [..., D]
        dirs = _lin(self.codes.to(z_hat.dtype), self.shock)  # [K, D]
        return z_hat.unsqueeze(-2) + sig.unsqueeze(-2) * dirs

    @staticmethod
    def spread_of(scen: Tensor) -> Tensor:
        k = scen.shape[-2]
        iu = torch.triu_indices(k, k, offset=1, device=scen.device)
        return _safe_norm(scen[..., iu[0], :] - scen[..., iu[1], :], dim=-1).mean(dim=-1)


# ---------------------------------------------------------------------------
# Pillar 3: masked cross-sectional contagion JEPA (O(N K), partition-isolated)
# ---------------------------------------------------------------------------


class MaskedCrossSectionalContagionJEPA3J(nn.Module):
    """Predict masked stocks' future EMA latents purely from unmasked peers of their partition.

    K learned landmark queries pool unmasked valid members of each legal FM-8 partition (plus a
    zero-value null key so a partition without unmasked peers yields an exact zero summary, never
    NaN). A masked stock's own latent never enters its prediction (only a shared mask token and an
    optional caller-provided causal descriptor).
    """

    def __init__(self, d: int, n_landmarks: int = 4, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.d = d
        self.n_landmarks = n_landmarks
        self.land_q = nn.Parameter(torch.randn(n_landmarks, d, dtype=dtype) * 0.1)
        self.k_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.null_k = nn.Parameter(torch.zeros(d, dtype=dtype))
        self.mask_token = nn.Parameter(torch.zeros(d, dtype=dtype))
        self.desc_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.q_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.lk_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.out_norm_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.out = nn.Linear(d, d, dtype=dtype)

    def forward(
        self,
        h: Tensor,
        target_mask: Tensor,
        membership: Tensor,
        *,
        descriptor: Tensor | None = None,
    ) -> Tensor:
        """`h [B,N,D]`, `target_mask [B,N]`, `membership [B,N,P]` -> predictions `[B,N,D]`."""
        b, n, d = h.shape
        scale = 1.0 / math.sqrt(float(d))
        ctx_ok = membership & (~target_mask).unsqueeze(-1)  # unmasked members [B, N, P]
        h_ctx = torch.where(ctx_ok.any(dim=-1, keepdim=True), h, torch.zeros_like(h))
        keys = _lin(h_ctx, self.k_proj)  # [B, N, D]
        vals = _lin(h_ctx, self.v_proj)
        q = self.land_q.to(h.dtype)  # [K, D]
        logits = torch.einsum("kd,bnd->bkn", q, keys) * scale  # [B, K, N]
        neg = torch.finfo(h.dtype).min
        allow = ctx_ok.permute(0, 2, 1)  # [B, P, N]
        lg = logits.unsqueeze(1).expand(b, allow.shape[1], self.n_landmarks, n)
        lg = lg.masked_fill(~allow.unsqueeze(2), neg)
        null_l = (q @ self.null_k.to(h.dtype)) * scale  # [K]
        null_col = null_l.view(1, 1, -1, 1).expand(b, allow.shape[1], self.n_landmarks, 1)
        att = F.softmax(torch.cat([lg, null_col], dim=-1), dim=-1)[..., :n]  # null value = 0
        land = torch.einsum("bpkn,bnd->bpkd", att, vals)  # [B, P, K, D]
        land_i = torch.einsum("bnp,bpkd->bnkd", membership.to(h.dtype), land)  # [B, N, K, D]
        base = self.mask_token.to(h.dtype).expand(b, n, d)
        if descriptor is not None:
            base = base + _lin(
                torch.where(torch.isfinite(descriptor), descriptor, torch.zeros_like(descriptor)),
                self.desc_proj,
            )
        qi = _lin(base, self.q_proj)  # [B, N, D]
        lk = _lin(land_i, self.lk_proj)  # [B, N, K, D]
        a = F.softmax(torch.einsum("bnd,bnkd->bnk", qi, lk) * scale, dim=-1)
        pooled = torch.einsum("bnk,bnkd->bnd", a, land_i)
        return _lin(_rms(pooled, self.out_norm_w), self.out)


def build_partition_contagion_mask(
    fm8_partition_ids: np.ndarray,
    valid_mask: np.ndarray,
    *,
    mask_ratio: float = 0.25,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic per-partition target mask (host-side preprocessing, local RNG only).

    Every legal partition with >= 2 valid members keeps >= 1 unmasked and gets >= 1 masked member.
    """
    pid = _np_int(fm8_partition_ids, "fm8_partition_ids", 2)
    ok_pid = np.isin(pid, _LEGAL_PID_NP)
    if not bool(ok_pid.all()):
        bad = sorted({int(x) for x in pid[~ok_pid].tolist()})
        raise Wave3JContractError(
            f"illegal fm8_partition_ids {bad}; allowed={(-1, *FM8_LEGAL_CODES)}"
        )
    vm = _np_bool(valid_mask, "valid_mask", pid.shape)
    ratio = _req_float(mask_ratio, "mask_ratio")
    if not (0.0 < ratio < 1.0):
        raise Wave3JContractError("mask_ratio must lie in (0, 1)")
    rng = np.random.default_rng(_req_int(seed, "seed"))
    out = np.zeros(pid.shape, dtype=bool)
    for bi in range(pid.shape[0]):
        for code in FM8_LEGAL_CODES:
            idx = np.where((pid[bi] == code) & vm[bi])[0]
            if idx.size < 2:
                continue
            n_mask = int(min(idx.size - 1, max(1, round(ratio * idx.size))))
            out[bi, rng.choice(idx, size=n_mask, replace=False)] = True
    return out


# ---------------------------------------------------------------------------
# Pillar 5: orthogonal predictive subspace with online causal precision weighting
# ---------------------------------------------------------------------------


class OrthogonalPredictiveSubspaceJEPA3J(nn.Module):
    """`z = z_macro + z_idio` (exact `P_I`), precision-weighted JEPA, FP64 VICReg + srank.

    The per-dimension precision buffer is updated ONLY by `update_precision_` (no_grad, training
    mode only, matured errors only) - never inside `forward`, so `.eval()` never mutates state.
    """

    def __init__(
        self,
        d: int,
        *,
        macro_weight: float = 0.5,
        idio_weight: float = 1.0,
        precision_momentum: float = 0.99,
    ) -> None:
        super().__init__()
        self.d = d
        self.macro_weight = float(macro_weight)
        self.idio_weight = float(idio_weight)
        self.precision_momentum = float(precision_momentum)
        self.register_buffer("err_ema", torch.ones(d, dtype=torch.float64), persistent=True)

    def precision_weights(self) -> Tensor:
        w = 1.0 / self.err_ema.clamp_min(1e-12)
        w = w / w.mean()
        return w.clamp(0.1, 10.0)

    @torch.no_grad()
    def update_precision_(self, sq_err: Tensor, matured_mask: Tensor) -> None:
        if not self.training:
            return
        e = torch.where(
            matured_mask.unsqueeze(-1),
            sq_err.to(torch.float64),
            torch.zeros_like(sq_err, dtype=torch.float64),
        )
        cnt = matured_mask.to(torch.float64).sum()
        batch_mean = e.reshape(-1, self.d).sum(dim=0) / cnt.clamp_min(1.0)
        has = cnt > 0
        m = self.precision_momentum
        upd = m * self.err_ema + (1.0 - m) * batch_mean
        self.err_ema.copy_(torch.where(has, upd, self.err_ema))

    def weighted_loss(
        self, pred: Tensor, target: Tensor, membership: Tensor, row_mask: Tensor
    ) -> Tensor:
        """Precision-weighted squared error on the macro and idio subspaces separately."""
        p_mac, p_idi = fm8_partition_center(pred, membership)
        t_mac, t_idi = fm8_partition_center(target, membership)
        w = self.precision_weights().to(pred.dtype)
        l_mac = ((p_mac - t_mac) ** 2 * w).sum(dim=-1)
        l_idi = ((p_idi - t_idi) ** 2 * w).sum(dim=-1)
        per_row = self.macro_weight * l_mac + self.idio_weight * l_idi
        return _masked_mean(per_row / float(self.d), row_mask)


# ---------------------------------------------------------------------------
# Pillar 6: strictly proper CRPS + FZ0 hidden-physics heads and target builder
# ---------------------------------------------------------------------------


class StrictlyProperCRPSFZ0PhysicsHeads3J(nn.Module):
    """Gaussian CRPS heads for 4 hidden-physics targets + FZ0 joint (VaR, ES) volatility-shock head.

    Parameterization guarantees `ES < 0` and `ES <= VaR` (FZ0 well-posed by construction).
    """

    def __init__(
        self, d: int, *, fz_alpha: float = 0.05, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()
        if not (0.0 < fz_alpha < 0.5):
            raise Wave3JContractError("fz_alpha must lie in (0, 0.5)")
        self.fz_alpha = float(fz_alpha)
        self.norm_w = nn.Parameter(torch.ones(d, dtype=dtype))
        self.mu = nn.Linear(d, _N_PHYSICS, dtype=dtype)
        self.log_sigma = nn.Linear(d, _N_PHYSICS, dtype=dtype)
        self.fz = nn.Linear(d, 2, dtype=dtype)

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        h = _rms(z, self.norm_w)
        mu = _lin(h, self.mu)
        sigma = F.softplus(_lin(h, self.log_sigma)) + 1e-4
        raw = _lin(h, self.fz)
        es = -F.softplus(raw[..., 0]) - 1e-4
        var = es + F.softplus(raw[..., 1])
        return mu, sigma, var, es


@dataclass(frozen=True)
class HiddenPhysicsTargets3J:
    """Causal hidden-physics state series and presence flags in `{-1, 0, +1}`."""

    state: np.ndarray  # [T, N, 4] float64
    flags: np.ndarray  # [T, N, 4] int8
    fz_state: np.ndarray  # [T, N] float64 (volatility-shock lower-tail variable)
    fz_flags: np.ndarray  # [T, N] int8


def _segment_ids(ep: np.ndarray, gap_reset_days: int) -> np.ndarray:
    seg = np.zeros(ep.shape, dtype=np.int64)
    for t in range(1, ep.size):
        brk = (ep[t] - ep[t - 1] > gap_reset_days) or (
            ep[t - 1] < RESERVE_START_EPOCH_DAY and ep[t] > RESERVE_END_EPOCH_DAY
        )
        seg[t] = seg[t - 1] + (1 if brk else 0)
    return seg


def _top_eig_share(window: np.ndarray) -> float:
    """Top correlation eigen-share via the `[W, W]` dual Gram (zero `[N, N]` matrix)."""
    sd = window.std(axis=0)
    good = sd > 1e-12
    if int(good.sum()) < 3:
        return float("nan")
    x = (window[:, good] - window[:, good].mean(axis=0)) / sd[good]
    g = (x @ x.T) / float(good.sum())
    ev = np.linalg.eigvalsh(0.5 * (g + g.T))
    tot = float(ev.sum())
    return float(ev[-1]) / tot if tot > 0 else float("nan")


def build_hidden_physics_targets_fp64(
    *,
    session_epochs: np.ndarray,
    open_px: np.ndarray,
    close_px: np.ndarray,
    dollar_vol: np.ndarray,
    active_mask: np.ndarray,
    fm8_partition_ids: np.ndarray,
    window: int = 21,
    lam_lag: int = 5,
    gap_reset_days: int = 30,
    source_names: Sequence[str] = ("sealed_v15_mode_a_hidden_physics",),
) -> HiddenPhysicsTargets3J:
    """Strictly causal (window ending at t) hidden-physics state with honest era flags.

    Channels: 0 correlation-breakdown velocity `lambda1_t - lambda1_{t-lag}` (per FM-8 partition),
    1 volatility term-structure inversion `log RV5 - log RV21`, 2 signed downside liquidity
    asymmetry `(A_down - A_up)/(A_down + A_up)`, 3 overnight-to-intraday transmission
    `corr(r_on, r_id)` (`[ERA_ABSENT] = -1` before 1992-01-01 or without valid opens).
    FZ variable: `-(log RV5_t - log RV5_{t-lag})` (volatility spikes are lower-tail events).
    """
    validate_source_firewall_3j(source_names)
    ep = validate_mode_a_epochs_3j(session_epochs, require_strictly_increasing=True)
    op = _np_float(open_px, "open_px", 2)
    cl = _np_float(close_px, "close_px", 2)
    dv = _np_float(dollar_vol, "dollar_vol", 2)
    t_len, n_a = cl.shape
    act = _np_bool(active_mask, "active_mask", (t_len, n_a))
    pid = _np_int(fm8_partition_ids, "fm8_partition_ids", 1)
    if op.shape != cl.shape or dv.shape != cl.shape or ep.size != t_len or pid.size != n_a:
        raise Wave3JContractError("shape mismatch among epochs/open/close/dollar_vol/active/fm8")
    win = _req_int(window, "window")
    lag = _req_int(lam_lag, "lam_lag")
    gap = _req_int(gap_reset_days, "gap_reset_days")
    if win < 6 or lag < 1 or gap < 1:
        raise Wave3JContractError("window >= 6, lam_lag >= 1, gap_reset_days >= 1 required")

    seg = _segment_ids(ep, gap)
    ok_c = act & np.isfinite(cl) & (cl > 0)
    ok_o = act & np.isfinite(op) & (op > 0)
    r_cc = np.full((t_len, n_a), np.nan)
    r_on = np.full((t_len, n_a), np.nan)
    same = np.zeros(t_len, dtype=bool)
    same[1:] = seg[1:] == seg[:-1]
    for t in range(1, t_len):
        if not same[t]:
            continue
        m = ok_c[t] & ok_c[t - 1]
        r_cc[t, m] = np.log(cl[t, m] / cl[t - 1, m])
        mo = m & ok_o[t]
        r_on[t, mo] = np.log(op[t, mo] / cl[t - 1, mo])
    r_id = np.where(
        ok_c & ok_o, np.log(np.where(ok_c & ok_o, cl / np.where(ok_o, op, 1.0), 1.0)), np.nan
    )

    state = np.zeros((t_len, n_a, _N_PHYSICS), dtype=np.float64)
    flags = np.full((t_len, n_a, _N_PHYSICS), STALE_PIT, dtype=np.int8)
    fz_state = np.zeros((t_len, n_a), dtype=np.float64)
    fz_flags = np.full((t_len, n_a), STALE_PIT, dtype=np.int8)
    lam = np.full((t_len, len(FM8_LEGAL_CODES)), np.nan)
    log_rv5 = np.full((t_len, n_a), np.nan)

    for t in range(t_len):
        if ep[t] < INTRADAY_ERA_START_EPOCH_DAY:
            flags[t, act[t], 3] = ERA_ABSENT  # structurally absent in every pre-1992 session
        start = t - win + 1
        if start < 1 or seg[start - 1] != seg[t]:
            continue
        rw = r_cc[start : t + 1]
        full = np.all(np.isfinite(rw), axis=0) & act[t]
        # Channel 1 + FZ variable
        rv5 = np.sqrt(np.mean(rw[-5:] ** 2, axis=0))
        rv21 = np.sqrt(np.mean(rw**2, axis=0))
        okv = full & (rv5 > 0) & (rv21 > 0)
        log_rv5[t, okv] = np.log(rv5[okv])
        state[t, okv, 1] = np.log(rv5[okv]) - np.log(rv21[okv])
        flags[t, okv, 1] = FRESH
        # Channel 2: signed downside liquidity asymmetry
        dvw = dv[start : t + 1]
        illiq = np.where(
            np.isfinite(dvw) & (dvw > 0),
            np.abs(np.nan_to_num(rw)) / np.where(dvw > 0, dvw, 1.0),
            np.nan,
        )
        down = (rw < 0) & np.isfinite(illiq)
        up = (rw > 0) & np.isfinite(illiq)
        nd = down.sum(axis=0)
        nu = up.sum(axis=0)
        a_dn = np.where(nd > 0, np.where(down, illiq, 0.0).sum(axis=0) / np.maximum(nd, 1), np.nan)
        a_up = np.where(nu > 0, np.where(up, illiq, 0.0).sum(axis=0) / np.maximum(nu, 1), np.nan)
        okl = (
            full
            & (nd >= 3)
            & (nu >= 3)
            & np.isfinite(a_dn)
            & np.isfinite(a_up)
            & ((a_dn + a_up) > 0)
        )
        state[t, okl, 2] = (a_dn[okl] - a_up[okl]) / (a_dn[okl] + a_up[okl])
        flags[t, okl, 2] = FRESH
        # Channel 3: overnight -> intraday transmission (honest ERA_ABSENT pre-1992)
        if ep[t] >= INTRADAY_ERA_START_EPOCH_DAY:
            ro = r_on[start : t + 1]
            ri = r_id[start : t + 1]
            okp = np.all(np.isfinite(ro), axis=0) & np.all(np.isfinite(ri), axis=0) & act[t]
            no_open = act[t] & ~okp & ~np.all(np.isfinite(ro), axis=0)
            flags[t, no_open, 3] = ERA_ABSENT
            if bool(np.any(okp)):
                roc = ro[:, okp] - ro[:, okp].mean(axis=0)
                ric = ri[:, okp] - ri[:, okp].mean(axis=0)
                den = np.sqrt((roc**2).sum(axis=0) * (ric**2).sum(axis=0))
                good = den > 1e-18
                idx = np.where(okp)[0][good]
                state[t, idx, 3] = (roc[:, good] * ric[:, good]).sum(axis=0) / den[good]
                flags[t, idx, 3] = FRESH
        # Channel 0: per-partition top-eigen share (broadcast velocity below)
        for pi, code in enumerate(FM8_LEGAL_CODES):
            members = full & (pid == code)
            if int(members.sum()) >= 3:
                lam[t, pi] = _top_eig_share(rw[:, members])

    for t in range(t_len):
        tl = t - lag
        if tl < 0 or seg[tl] != seg[t]:
            continue
        for pi, code in enumerate(FM8_LEGAL_CODES):
            if np.isfinite(lam[t, pi]) and np.isfinite(lam[tl, pi]):
                members = act[t] & (pid == code)
                state[t, members, 0] = lam[t, pi] - lam[tl, pi]
                flags[t, members, 0] = FRESH
        okz = np.isfinite(log_rv5[t]) & np.isfinite(log_rv5[tl])
        fz_state[t, okz] = -(log_rv5[t, okz] - log_rv5[tl, okz])
        fz_flags[t, okz] = FRESH
    return HiddenPhysicsTargets3J(state=state, flags=flags, fz_state=fz_state, fz_flags=fz_flags)


def align_future_physics_targets(
    targets: HiddenPhysicsTargets3J,
    session_epochs: np.ndarray,
    horizon: int,
    *,
    gap_reset_days: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shift physics state to origin `t` (`target[t] = state[t+h]`) with maturity days.

    Returns `(target, flags, fz_target, fz_flags, mat_day)`; out-of-range or segment-crossing
    targets are `STALE_PIT` (never trainable); `mat_day = epoch[t+h]` (or `INT64_MAX` if absent).
    """
    ep = validate_mode_a_epochs_3j(session_epochs, require_strictly_increasing=True)
    h = _req_int(horizon, "horizon")
    if h < 1:
        raise Wave3JContractError("horizon must be >= 1")
    t_len = targets.state.shape[0]
    if ep.size != t_len:
        raise Wave3JContractError("session_epochs length mismatch")
    seg = _segment_ids(ep, _req_int(gap_reset_days, "gap_reset_days"))
    tgt = np.zeros_like(targets.state)
    flg = np.full(targets.flags.shape, STALE_PIT, dtype=np.int8)
    fz = np.zeros_like(targets.fz_state)
    fzf = np.full(targets.fz_flags.shape, STALE_PIT, dtype=np.int8)
    mat = np.full((t_len,), np.iinfo(np.int64).max, dtype=np.int64)
    for t in range(t_len - h):
        if seg[t + h] != seg[t]:
            continue
        tgt[t] = targets.state[t + h]
        flg[t] = targets.flags[t + h]
        fz[t] = targets.fz_state[t + h]
        fzf[t] = targets.fz_flags[t + h]
        mat[t] = ep[t + h]
    return tgt, flg, fz, fzf, mat


# ---------------------------------------------------------------------------
# Unified batch container & configuration
# ---------------------------------------------------------------------------


@dataclass
class JEPABatch3J:
    """Self-supervised pre-training batch (ZERO supervised trade labels)."""

    h_seq: Tensor  # [B, N, L, D] causal context window ending at t
    z_target: Tensor  # [B, N, H, D] EMA target latents at JEPA_HORIZONS_DAYS
    target_mat_day: Tensor  # [B, N, H] int maturity epoch day of each target
    cutoff_day: int  # targets contribute only if mat_day < cutoff_day
    valid_mask: Tensor  # [B, N] bool
    fm8_partition_ids: Tensor  # [B, N] int
    sigma: Tensor  # [B, N] causal volatility (<= t), > 0
    physics_targets: Tensor | None = None  # [B, N, 4]
    physics_flags: Tensor | None = None  # [B, N, 4] int8 in {-1, 0, 1}
    physics_mat_day: Tensor | None = None  # [B, N] int
    fz_target: Tensor | None = None  # [B, N]
    fz_flag: Tensor | None = None  # [B, N] int8
    memories: tuple[Tensor, Tensor, Tensor] | None = None  # F1 only: 3 x [B, N, D]
    prev_surprise: Tensor | None = None  # [B, N] matured normalized surprise
    prev_surprise_mat_day: Tensor | None = None  # [B, N] int
    cur_day: int | None = None  # session day used for memory writes
    contagion_mask: Tensor | None = None  # [B, N] bool targets to mask
    extras: dict[str, Tensor] = field(default_factory=dict)


@dataclass(frozen=True)
class Wave3JJEPAConfig:
    family_id: str = "F1"
    enabled: bool = True
    latent_dim: int = 32
    n_heads: int = 2
    n_passes: int = 2
    k_scenarios: int = 4
    n_landmarks: int = 4
    n_experts: int = 4
    tau_flow: float = 21.0
    fz_alpha: float = 0.05
    w_jepa: float = 1.0
    w_energy: float = 0.5
    w_ck: float = 0.25
    w_vicreg_var: float = 1.0
    w_vicreg_cov: float = 0.25
    w_physics: float = 0.5
    w_fz: float = 0.1
    w_contagion: float = 0.5
    w_mem_orth: float = 0.01
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    init_seed: int = 0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _validate_family(self.family_id)
        _req_bool(self.enabled, "enabled")
        d = _req_int(self.latent_dim, "latent_dim")
        nh = _req_int(self.n_heads, "n_heads")
        npass = _req_int(self.n_passes, "n_passes")
        k = _req_int(self.k_scenarios, "k_scenarios")
        nl = _req_int(self.n_landmarks, "n_landmarks")
        ne = _req_int(self.n_experts, "n_experts")
        _req_int(self.init_seed, "init_seed")
        if d < 4 or d % 2 != 0 or nh < 1 or d % nh != 0 or npass not in (2, 3):
            raise Wave3JContractError(
                "latent_dim even >= 4, divisible by n_heads; n_passes in {2,3}"
            )
        if k < 2 or (k & (k - 1)) != 0 or nl < 1 or ne < 1:
            raise Wave3JContractError("k_scenarios power of two >= 2; n_landmarks, n_experts >= 1")
        if _req_float(self.tau_flow, "tau_flow") <= 0.0:
            raise Wave3JContractError("tau_flow must be > 0")
        if not (0.0 < _req_float(self.fz_alpha, "fz_alpha") < 0.5):
            raise Wave3JContractError("fz_alpha must lie in (0, 0.5)")
        for name in (
            "w_jepa",
            "w_energy",
            "w_ck",
            "w_vicreg_var",
            "w_vicreg_cov",
            "w_physics",
            "w_fz",
            "w_contagion",
            "w_mem_orth",
        ):
            if _req_float(getattr(self, name), name) < 0.0:
                raise Wave3JContractError(f"{name} must be >= 0")
        _validate_codes(self.active_fm8_codes)


# ---------------------------------------------------------------------------
# Family heads (strictly standalone; shared base provides validation & common losses)
# ---------------------------------------------------------------------------


class _Wave3JHeadBase(nn.Module):
    family_id: str = ""

    def __init__(self, config: Wave3JJEPAConfig, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        config.validate()
        if config.family_id != self.family_id:
            raise Wave3JFamilyError(
                f"{type(self).__name__} requires family {self.family_id}, got {config.family_id}"
            )
        if dtype not in (torch.float32, torch.float64):
            raise Wave3JPrecisionError(f"#1934: head dtype must be float32/float64, got {dtype}")
        self.config = config
        self.d = config.latent_dim
        self.register_buffer(
            "_codes", torch.tensor(config.active_fm8_codes, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "_horizons", torch.tensor(JEPA_HORIZONS_DAYS, dtype=dtype), persistent=False
        )
        d = self.d
        self.predictor = SemigroupLatentPredictor3J(
            d, config.n_heads, config.n_passes, tau_flow=config.tau_flow, dtype=dtype
        )
        self.energy = DistributionalEnergyScoreJEPA3J(d, config.k_scenarios, dtype=dtype)
        self.subspace = OrthogonalPredictiveSubspaceJEPA3J(d)
        self.physics = StrictlyProperCRPSFZ0PhysicsHeads3J(d, fz_alpha=config.fz_alpha, dtype=dtype)
        self.contagion = MaskedCrossSectionalContagionJEPA3J(d, config.n_landmarks, dtype=dtype)

    # -- validation (pre-step host seals, shapes & dtypes; zero hot-path scalar syncs) --
    def _validate_batch(self, batch: JEPABatch3J) -> tuple[int, int, int]:
        if not isinstance(batch, JEPABatch3J):
            raise Wave3JContractError("batch must be JEPABatch3J")
        hs = _check_float_tensor(batch.h_seq, "h_seq")
        if hs.ndim != 4 or hs.shape[-1] != self.d:
            raise Wave3JContractError(f"h_seq must be [B, N, L, {self.d}], got {tuple(hs.shape)}")
        b, n, _, _ = hs.shape
        h_len = len(JEPA_HORIZONS_DAYS)
        zt = _check_float_tensor(batch.z_target, "z_target")
        if tuple(zt.shape) != (b, n, h_len, self.d):
            raise Wave3JContractError(f"z_target must be [{b}, {n}, {h_len}, {self.d}]")
        md = _check_int_tensor(batch.target_mat_day, "target_mat_day")
        if tuple(md.shape) != (b, n, h_len):
            raise Wave3JContractError("target_mat_day shape mismatch")
        cut = _validate_mode_a_day(batch.cutoff_day, "cutoff_day")
        ref_days: list[int] = [cut]
        if batch.cur_day is not None:
            cd = _validate_mode_a_day(batch.cur_day, "cur_day")
            validate_mode_a_epochs_3j(np.array([cd, cut], dtype=np.int64))
            ref_days.append(cd)
        vm = _check_bool_tensor(batch.valid_mask, "valid_mask")
        pid = _check_int_tensor(batch.fm8_partition_ids, "fm8_partition_ids")
        sg = _check_float_tensor(batch.sigma, "sigma")
        if tuple(vm.shape) != (b, n) or tuple(pid.shape) != (b, n) or tuple(sg.shape) != (b, n):
            raise Wave3JContractError("valid_mask / fm8_partition_ids / sigma must be [B, N]")
        _validate_cpu_fm8_ids(pid)
        dts = {hs.dtype, zt.dtype, sg.dtype}
        if len(dts) != 1:
            raise Wave3JPrecisionError(f"#1934: mixed float dtypes in batch: {dts}")
        _validate_cpu_active_days(md, vm.unsqueeze(-1) & (md.to(torch.int64) < cut), ref_days)
        if batch.physics_targets is not None:
            pt = _check_float_tensor(batch.physics_targets, "physics_targets")
            pf = _check_int_tensor(batch.physics_flags, "physics_flags")
            pm = _check_int_tensor(batch.physics_mat_day, "physics_mat_day")
            if (
                tuple(pt.shape) != (b, n, _N_PHYSICS)
                or tuple(pf.shape) != (b, n, _N_PHYSICS)
                or tuple(pm.shape) != (b, n)
            ):
                raise Wave3JContractError("physics_targets/flags/mat_day shape mismatch")
            _validate_cpu_active_days(pm, vm & (pm.to(torch.int64) < cut), ref_days)
            if batch.fz_target is not None:
                fz = _check_float_tensor(batch.fz_target, "fz_target")
                ff = _check_int_tensor(batch.fz_flag, "fz_flag")
                if tuple(fz.shape) != (b, n) or tuple(ff.shape) != (b, n):
                    raise Wave3JContractError("fz_target/fz_flag must be [B, N]")
        if batch.prev_surprise is not None:
            ps = _check_float_tensor(batch.prev_surprise, "prev_surprise")
            pmd = _check_int_tensor(batch.prev_surprise_mat_day, "prev_surprise_mat_day")
            if tuple(ps.shape) != (b, n) or tuple(pmd.shape) != (b, n):
                raise Wave3JContractError("prev_surprise / prev_surprise_mat_day must be [B, N]")
            w_day = batch.cur_day if batch.cur_day is not None else cut
            _validate_cpu_active_days(pmd, vm & (pmd.to(torch.int64) < w_day), (w_day, cut))
        if batch.memories is not None and (
            len(batch.memories) != 3
            or any(
                not isinstance(m, torch.Tensor)
                or tuple(m.shape) != (b, n, self.d)
                or m.dtype != hs.dtype
                for m in batch.memories
            )
        ):
            raise Wave3JContractError("memories must be 3 tensors [B, N, D] of the batch dtype")
        if batch.contagion_mask is not None:
            cm = _check_bool_tensor(batch.contagion_mask, "contagion_mask")
            if tuple(cm.shape) != (b, n):
                raise Wave3JContractError("contagion_mask must be [B, N]")
        return b, n, h_len

    def _rows(self, batch: JEPABatch3J) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Sanitized inputs + eligibility: (h_seq, z_target, sigma, row_ok, membership)."""
        hs, zt, sg = batch.h_seq, batch.z_target, batch.sigma
        legal = (
            batch.fm8_partition_ids.to(torch.int64).unsqueeze(-1) == self._codes.view(1, 1, -1)
        ).any(dim=-1)
        row_ok = (
            batch.valid_mask
            & legal
            & torch.isfinite(hs).all(dim=-1).all(dim=-1)
            & torch.isfinite(sg)
            & (sg > 0)
        )
        hs_s = torch.where(row_ok.view(*row_ok.shape, 1, 1), hs, torch.zeros_like(hs))
        zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt)).detach()
        sg_s = torch.where(row_ok, sg, torch.ones_like(sg))
        mem = _fm8_membership(batch.fm8_partition_ids, self._codes, row_ok)
        return hs_s, zt_s, sg_s, row_ok, mem

    def _target_ok(self, batch: JEPABatch3J, row_ok: Tensor) -> Tensor:
        cut = int(batch.cutoff_day)
        mat = (batch.target_mat_day.to(torch.int64) < cut) & _mode_a_day_ok_tensor(
            batch.target_mat_day, cut
        )
        fin = torch.isfinite(batch.z_target).all(dim=-1)
        return row_ok.unsqueeze(-1) & mat & fin  # [B, N, H]

    def _time_feats(self, sg: Tensor, mem: Tensor) -> tuple[Tensor, Tensor]:
        """Per-horizon calendar dt `[B, N, H]` and causal intrinsic clock `[B, N, H]`."""
        b, n = sg.shape
        dt = self._horizons.to(sg.dtype).view(1, 1, -1).expand(b, n, -1)
        ratio_clock = compute_vol_clock(torch.ones_like(sg), sg, mem)  # (sigma/ref)^2
        return dt, dt * ratio_clock.unsqueeze(-1)

    def _common_losses(
        self,
        batch: JEPABatch3J,
        z_t: Tensor,
        z_hat: Tensor,
        zt: Tensor,
        row_ok: Tensor,
        mem: Tensor,
        tgt_ok: Tensor,
        scen: Tensor | None,
    ) -> dict[str, Tensor]:
        cfg = self.config
        out: dict[str, Tensor] = {}
        h_len = z_hat.shape[2]
        jepa = torch.zeros((), dtype=z_t.dtype, device=z_t.device)
        for hi in range(h_len):
            mem_h = mem & tgt_ok[..., hi].unsqueeze(-1)
            jepa = jepa + self.subspace.weighted_loss(
                z_hat[:, :, hi], zt[:, :, hi], mem_h, tgt_ok[..., hi]
            )
        out["jepa"] = jepa / float(h_len)
        if scen is None:
            scen = self.energy.scenarios(z_hat)
        es = energy_score_fp64(scen, zt, estimator="fair")  # [B, N, H]
        out["energy"] = _masked_mean(es, tgt_ok)
        spread = DistributionalEnergyScoreJEPA3J.spread_of(scen)
        err = _safe_norm(scen.mean(dim=-2) - zt, dim=-1)
        out["surprise"] = (err / (spread + 1e-6)).detach()
        _, idio = fm8_partition_center(z_t, mem)
        var_l, cov_l, srank = vicreg_srank_fp64(idio.reshape(-1, self.d), row_ok.reshape(-1))
        out["vicreg_var"] = var_l
        out["vicreg_cov"] = cov_l
        out["srank"] = srank.detach()
        phys = torch.zeros((), dtype=z_t.dtype, device=z_t.device)
        fzl = torch.zeros((), dtype=z_t.dtype, device=z_t.device)
        if batch.physics_targets is not None:
            mu, sig, var, es_q = self.physics(z_t)
            cut = int(batch.cutoff_day)
            p_mat = (batch.physics_mat_day.to(torch.int64) < cut) & _mode_a_day_ok_tensor(
                batch.physics_mat_day, cut
            )
            p_ok = (
                (batch.physics_flags.to(torch.int64) == FRESH)
                & row_ok.unsqueeze(-1)
                & p_mat.unsqueeze(-1)
            )
            p_ok = p_ok & torch.isfinite(batch.physics_targets)
            y = torch.where(p_ok, batch.physics_targets, torch.zeros_like(batch.physics_targets))
            phys = _masked_mean(gaussian_crps_fp64(mu, sig, y), p_ok)
            if batch.fz_target is not None:
                f_ok = (
                    (batch.fz_flag.to(torch.int64) == FRESH)
                    & row_ok
                    & p_mat
                    & torch.isfinite(batch.fz_target)
                )
                yf = torch.where(f_ok, batch.fz_target, torch.zeros_like(batch.fz_target))
                fzl = _masked_mean(fz0_loss_fp64(var, es_q, yf, cfg.fz_alpha), f_ok)
        out["physics_crps"] = phys
        out["fz0"] = fzl
        ctg = torch.zeros((), dtype=z_t.dtype, device=z_t.device)
        if batch.contagion_mask is not None:
            tmask = batch.contagion_mask & row_ok
            pred = self.contagion(z_t, tmask, mem)
            c_ok = tmask & tgt_ok[..., 0]
            ctg = _masked_mean(((pred - zt[:, :, 0]) ** 2).mean(dim=-1), c_ok)
        out["contagion"] = ctg
        return out

    def _ck_loss(
        self, z_t: Tensor, sg_ratio: Tensor, row_ok: Tensor, ctx: Tensor | None = None
    ) -> Tensor:
        """Chapman-Kolmogorov semigroup consistency `||Phi_(a+b) - Phi_b o Phi_a||^2`."""
        tot = torch.zeros((), dtype=z_t.dtype, device=z_t.device)
        for a, bb in _CK_PAIRS:
            ta = torch.full_like(sg_ratio, float(a))
            tb = torch.full_like(sg_ratio, float(bb))
            direct = self._flow(z_t, ta + tb, (ta + tb) * sg_ratio, ctx)
            comp = self._flow(self._flow(z_t, ta, ta * sg_ratio, ctx), tb, tb * sg_ratio, ctx)
            tot = tot + _masked_mean(((direct - comp) ** 2).mean(dim=-1), row_ok)
        return tot / float(len(_CK_PAIRS))

    def _flow(self, z: Tensor, dt: Tensor, dtau: Tensor, ctx: Tensor | None = None) -> Tensor:
        return self.predictor.flow(z, dt, dtau)

    def _rollout(self, z_t: Tensor, sg_ratio: Tensor, ctx: Tensor | None = None) -> Tensor:
        """Rolling `t -> t+1 -> t+5 -> t+21 -> t+63` predictions `[B, N, H, D]`."""
        preds: list[Tensor] = []
        cur = z_t
        prev = 0.0
        for h in JEPA_HORIZONS_DAYS:
            step = torch.full_like(sg_ratio, float(h) - prev)
            cur = self._flow(cur, step, step * sg_ratio, ctx)
            preds.append(cur)
            prev = float(h)
        return torch.stack(preds, dim=2)

    def _total(self, parts: dict[str, Tensor]) -> Tensor:
        c = self.config
        tot = c.w_jepa * parts["jepa"] + c.w_energy * parts["energy"]
        tot = tot + c.w_ck * parts.get("ck", torch.zeros_like(parts["jepa"]))
        tot = tot + c.w_vicreg_var * parts["vicreg_var"] + c.w_vicreg_cov * parts["vicreg_cov"]
        tot = tot + c.w_physics * parts["physics_crps"] + c.w_fz * parts["fz0"]
        tot = tot + c.w_contagion * parts["contagion"]
        tot = tot + c.w_mem_orth * parts.get("mem_orth", torch.zeros_like(parts["jepa"]))
        return tot

    def _encode(self, hs: Tensor) -> Tensor:
        b, n, seq, d = hs.shape
        return self.predictor.encode(hs.reshape(b * n, seq, d)).reshape(b, n, d)

    def _disabled_outputs(self, batch: JEPABatch3J) -> dict[str, Tensor]:
        b, n, _, _ = batch.h_seq.shape
        dt, dev = batch.h_seq.dtype, batch.h_seq.device
        zero = torch.zeros((), dtype=dt, device=dev)
        return {
            "jepa": zero,
            "energy": zero,
            "surprise": torch.zeros(b, n, len(JEPA_HORIZONS_DAYS), dtype=dt, device=dev),
            "vicreg_var": zero,
            "vicreg_cov": zero,
            "srank": zero,
            "physics_crps": zero,
            "fz0": zero,
            "contagion": zero,
            "ck": zero,
            "total": zero,
        }

    def pretrain_loss(self, batch: JEPABatch3J) -> dict[str, Tensor]:
        self._validate_batch(batch)
        if not self.config.enabled:
            return self._disabled_outputs(batch)
        with torch.amp.autocast(device_type=batch.h_seq.device.type, enabled=False):
            return self._family_loss(batch)

    def _family_loss(self, batch: JEPABatch3J) -> dict[str, Tensor]:
        hs, zt, sg, row_ok, mem = self._rows(batch)
        tgt_ok = self._target_ok(batch, row_ok)
        z_t = self._encode(hs)
        _, dtau = self._time_feats(sg, mem)
        ratio = dtau[..., 0] / self._horizons[0].to(sg.dtype)
        z_hat = self._rollout(z_t, ratio)
        parts = self._common_losses(batch, z_t, z_hat, zt, row_ok, mem, tgt_ok, None)
        parts["ck"] = self._ck_loss(z_t, ratio, row_ok)
        parts["total"] = self._total(parts)
        return parts


class F1TitansJEPAHead3J(_Wave3JHeadBase):
    """F1: Titans 3-memory coupler + DiffX `L//2` semigroup predictor (crown jewel)."""

    family_id = "F1"

    def __init__(self, config: Wave3JJEPAConfig, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__(config, dtype=dtype)
        self.coupler = TitansThreeMemJEPACoupler3J(self.d, dtype=dtype)

    def init_memories(
        self, b: int, n: int, *, dtype: torch.dtype, device: torch.device | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        z = torch.zeros(b, n, self.d, dtype=dtype, device=device)
        return (z, z.clone(), z.clone())

    def _disabled_outputs(self, batch: JEPABatch3J) -> dict[str, Tensor]:
        out = super()._disabled_outputs(batch)
        b, n, _, _ = batch.h_seq.shape
        dt, dev = batch.h_seq.dtype, batch.h_seq.device
        mems = (
            batch.memories
            if batch.memories is not None
            else self.init_memories(b, n, dtype=dt, device=dev)
        )
        out["mem_orth"] = torch.zeros((), dtype=dt, device=dev)
        out["mem_fast"], out["mem_med"], out["mem_slow"] = mems
        out["write_gates"] = torch.zeros(b, n, 3, dtype=dt, device=dev)
        return out

    def _family_loss(self, batch: JEPABatch3J) -> dict[str, Tensor]:
        hs, zt, sg, row_ok, mem = self._rows(batch)
        b, n = row_ok.shape
        tgt_ok = self._target_ok(batch, row_ok)
        memories = batch.memories
        if memories is None:
            memories = self.init_memories(b, n, dtype=hs.dtype, device=hs.device)
        mems = tuple(torch.where(torch.isfinite(m), m, torch.zeros_like(m)) for m in memories)
        z_t = self.coupler.read(self._encode(hs), mems)
        _, dtau = self._time_feats(sg, mem)
        ratio = dtau[..., 0] / self._horizons[0].to(sg.dtype)
        z_roll = self._rollout(z_t, ratio)
        coupled = [
            sign_preserving_add(
                z_roll[:, :, hi], self.coupler.memory_prediction(mems, MEMORY_SCALE_OF_HORIZON[hi])
            )
            for hi in range(len(JEPA_HORIZONS_DAYS))
        ]
        z_hat = torch.stack(coupled, dim=2)
        parts = self._common_losses(batch, z_t, z_hat, zt, row_ok, mem, tgt_ok, None)
        parts["ck"] = self._ck_loss(z_t, ratio, row_ok)
        parts["mem_orth"] = self.coupler.orthogonality_penalty()
        if batch.prev_surprise is not None:
            cd = int(batch.cur_day if batch.cur_day is not None else batch.cutoff_day)
            new_mem, gates = self.coupler._write_tensor_step(
                mems, z_t, batch.prev_surprise, batch.prev_surprise_mat_day, cd, row_ok
            )
        else:
            new_mem, gates = mems, torch.zeros(b, n, 3, dtype=hs.dtype, device=hs.device)
        parts["mem_fast"], parts["mem_med"], parts["mem_slow"] = new_mem
        parts["write_gates"] = gates
        parts["total"] = self._total(parts)
        return parts


class F2SO2PhaseVelocityJEPAHead3J(_Wave3JHeadBase):
    """F2: unit-circle `SO(2)` phase-velocity JEPA over intrinsic time with full `d//2` grads."""

    family_id = "F2"

    def __init__(self, config: Wave3JJEPAConfig, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__(config, dtype=dtype)
        p = self.d // 2
        self.omega0 = nn.Parameter(torch.linspace(-0.2, 0.2, p, dtype=dtype))
        self.omega_norm_w = nn.Parameter(torch.ones(self.d, dtype=dtype))
        self.omega_ctx = nn.Linear(self.d, p, dtype=dtype)

    @staticmethod
    def _unit_pairs(z: Tensor) -> tuple[Tensor, Tensor]:
        pr = z.reshape(*z.shape[:-1], -1, 2)
        nrm = _safe_norm(pr, dim=-1).unsqueeze(-1)
        ok = nrm > 0
        u = torch.where(ok, pr / torch.where(ok, nrm, torch.ones_like(nrm)), torch.zeros_like(pr))
        return u, ok.squeeze(-1)

    def _disabled_outputs(self, batch: JEPABatch3J) -> dict[str, Tensor]:
        out = super()._disabled_outputs(batch)
        out.pop("ck", None)
        out["so2_geodesic"] = torch.zeros((), dtype=batch.h_seq.dtype, device=batch.h_seq.device)
        return out

    def _family_loss(self, batch: JEPABatch3J) -> dict[str, Tensor]:
        hs, zt, sg, row_ok, mem = self._rows(batch)
        tgt_ok = self._target_ok(batch, row_ok)
        z_t = self._encode(hs)
        _, dtau = self._time_feats(sg, mem)
        u, u_ok = self._unit_pairs(z_t)  # [B, N, P, 2]
        omega = self.omega0.to(z_t.dtype) + 0.5 * torch.tanh(
            _lin(_rms(z_t, self.omega_norm_w), self.omega_ctx)
        )
        so2 = torch.zeros((), dtype=z_t.dtype, device=z_t.device)
        rot_all: list[Tensor] = []
        tgt_all: list[Tensor] = []
        for hi in range(len(JEPA_HORIZONS_DAYS)):
            ang = omega * dtau[..., hi].unsqueeze(-1)
            c, s = torch.cos(ang), torch.sin(ang)
            ru = torch.stack([c * u[..., 0] - s * u[..., 1], s * u[..., 0] + c * u[..., 1]], dim=-1)
            ut, ut_ok = self._unit_pairs(zt[:, :, hi])
            cos_pair = (ru * ut).sum(dim=-1)  # [B, N, P]
            pair_ok = u_ok & ut_ok & tgt_ok[..., hi].unsqueeze(-1)
            so2 = so2 + _masked_mean(1.0 - cos_pair, pair_ok)
            rot_all.append(ru.reshape(*z_t.shape))
            tgt_all.append(ut.reshape(*z_t.shape))
        z_hat = torch.stack(rot_all, dim=2)
        zt_unit = torch.stack(tgt_all, dim=2)  # compare on the torus (unit pairs)
        parts = self._common_losses(batch, z_t, z_hat, zt_unit, row_ok, mem, tgt_ok, None)
        parts["so2_geodesic"] = so2 / float(len(JEPA_HORIZONS_DAYS))
        parts["jepa"] = parts["jepa"] + parts["so2_geodesic"]
        parts["total"] = self._total(parts)
        return parts


class F3SemigroupMoEJEPAHead3J(_Wave3JHeadBase):
    """F3: `L//2` semigroup flow with soft regime-routed MoE increments (`Phi_0 = id` exact)."""

    family_id = "F3"

    def __init__(self, config: Wave3JJEPAConfig, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__(config, dtype=dtype)
        d, e = self.d, config.n_experts
        self.router = nn.Linear(2 * d, e, dtype=dtype)
        self.exp_in = nn.ModuleList([nn.Linear(2 * d, 2 * d, dtype=dtype) for _ in range(e)])
        self.exp_out = nn.ModuleList([nn.Linear(d, d, dtype=dtype) for _ in range(e)])

    def _flow(self, z: Tensor, dt: Tensor, dtau: Tensor, ctx: Tensor | None = None) -> Tensor:
        pred = self.predictor
        e = pred._time_emb(dt, dtau)
        x = torch.cat([_rms(z, pred.flow_norm_w), e], dim=-1)
        pi = F.softmax(_lin(x, self.router), dim=-1)  # [..., E]
        inc = torch.zeros_like(z)
        for k in range(len(self.exp_in)):
            a, b = _lin(x, self.exp_in[k]).chunk(2, dim=-1)
            inc = inc + pi[..., k : k + 1] * torch.tanh(_lin(F.silu(a) * b, self.exp_out[k]))
        coef = -torch.expm1(-dt.clamp_min(0.0) / pred.tau_flow)
        return sign_preserving_add(z, coef.unsqueeze(-1) * inc)


class F4LiquidVolClockJEPAHead3J(_Wave3JHeadBase):
    """F4: liquid ODE `dh/dtau = (u - h)/tau_l` integrated exactly over the intrinsic clock.

    `h(dtau) = h + (1 - exp(-dtau/tau_l)) (u - h)` with forcing `u(z_t)` held: an exact semigroup
    (`Z3_W3J_T3`) and a strict contraction (`0 < exp(-dtau/tau_l) <= 1`).
    """

    family_id = "F4"

    def __init__(
        self,
        config: Wave3JJEPAConfig,
        *,
        dtype: torch.dtype = torch.float32,
        tau_min: float = 2.0,
        tau_max: float = 126.0,
    ) -> None:
        super().__init__(config, dtype=dtype)
        if not (0.0 < tau_min < tau_max):
            raise Wave3JContractError("require 0 < tau_min < tau_max")
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.tau_raw = nn.Parameter(torch.zeros(self.d, dtype=dtype))
        self.force_norm_w = nn.Parameter(torch.ones(self.d, dtype=dtype))
        self.force = nn.Linear(self.d, self.d, dtype=dtype)

    def tau_l(self) -> Tensor:
        return self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.tau_raw)

    def forcing(self, z_t: Tensor) -> Tensor:
        return torch.tanh(_lin(_rms(z_t, self.force_norm_w), self.force))

    def _flow(self, z: Tensor, dt: Tensor, dtau: Tensor, ctx: Tensor | None = None) -> Tensor:
        u = self.forcing(z) if ctx is None else ctx
        coef = -torch.expm1(-dtau.clamp_min(0.0).unsqueeze(-1) / self.tau_l().to(z.dtype))
        return sign_preserving_add(z, coef * (u - z))

    def _family_loss(self, batch: JEPABatch3J) -> dict[str, Tensor]:
        hs, zt, sg, row_ok, mem = self._rows(batch)
        tgt_ok = self._target_ok(batch, row_ok)
        z_t = self._encode(hs)
        u = self.forcing(z_t)  # forcing held over the whole rollout (exact semigroup)
        _, dtau = self._time_feats(sg, mem)
        ratio = dtau[..., 0] / self._horizons[0].to(sg.dtype)
        z_hat = self._rollout(z_t, ratio, u)
        parts = self._common_losses(batch, z_t, z_hat, zt, row_ok, mem, tgt_ok, None)
        parts["ck"] = self._ck_loss(z_t, ratio, row_ok, u)
        parts["total"] = self._total(parts)
        return parts


class F5TabMEnsembleEnergyJEPAHead3J(_Wave3JHeadBase):
    """F5: TabM rank-1 ensemble members ARE the K energy-score latent scenarios."""

    family_id = "F5"

    def __init__(self, config: Wave3JJEPAConfig, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__(config, dtype=dtype)
        k, d = config.k_scenarios, self.d
        gen = torch.Generator().manual_seed(int(config.init_seed) + 7)
        signs_r = torch.where(torch.rand(k, d, generator=gen) < 0.5, -1.0, 1.0).to(dtype)
        signs_s = torch.where(torch.rand(k, d, generator=gen) < 0.5, -1.0, 1.0).to(dtype)
        self.member_r = nn.Parameter(signs_r)
        self.member_s = nn.Parameter(signs_s * 0.1)
        self.member_w = nn.Linear(d, d, bias=False, dtype=dtype)
        self.member_b = nn.Parameter(torch.zeros(k, d, dtype=dtype))

    def members(self, z_hat: Tensor) -> Tensor:
        r = self.member_r.to(z_hat.dtype)
        s = self.member_s.to(z_hat.dtype)
        x = z_hat.unsqueeze(-2) * r  # [..., K, D]
        dev = s * _lin(x, self.member_w) + self.member_b.to(z_hat.dtype)
        return z_hat.unsqueeze(-2) + dev

    def _family_loss(self, batch: JEPABatch3J) -> dict[str, Tensor]:
        hs, zt, sg, row_ok, mem = self._rows(batch)
        tgt_ok = self._target_ok(batch, row_ok)
        z_t = self._encode(hs)
        _, dtau = self._time_feats(sg, mem)
        ratio = dtau[..., 0] / self._horizons[0].to(sg.dtype)
        z_roll = self._rollout(z_t, ratio)
        scen = self.members(z_roll)
        z_hat = scen.mean(dim=-2)
        parts = self._common_losses(batch, z_t, z_hat, zt, row_ok, mem, tgt_ok, scen)
        parts["ck"] = self._ck_loss(z_t, ratio, row_ok)
        parts["total"] = self._total(parts)
        return parts


_HEAD_CLASSES: dict[str, type[_Wave3JHeadBase]] = {
    "F1": F1TitansJEPAHead3J,
    "F2": F2SO2PhaseVelocityJEPAHead3J,
    "F3": F3SemigroupMoEJEPAHead3J,
    "F4": F4LiquidVolClockJEPAHead3J,
    "F5": F5TabMEnsembleEnergyJEPAHead3J,
}


def build_family_jepa_head(
    config: Wave3JJEPAConfig, *, dtype: torch.dtype = torch.float32
) -> _Wave3JHeadBase:
    """Build the standalone family head deterministically WITHOUT mutating the global RNG."""
    config.validate()
    if not config.enabled:
        raise Wave3JContractError("build_family_jepa_head requires enabled=True")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(config.init_seed))
        return _HEAD_CLASSES[config.family_id](config, dtype=dtype)


# ---------------------------------------------------------------------------
# Pillar 7: reversible standalone attach handles
# ---------------------------------------------------------------------------

_FOREIGN_ATTRS: dict[str, tuple[str, ...]] = {
    "F1": ("dendritic", "rmt_hypergraph", "tabm_head", "arsenal_mlp", "depth_loop"),
    "F2": ("delta_mem", "diff_csssa", "tabm_head", "arsenal_mlp", "depth_loop"),
    "F3": ("delta_mem", "dendritic", "tabm_head", "arsenal_mlp"),
    "F4": ("delta_mem", "dendritic", "tabm_head", "depth_loop"),
    "F5": ("delta_mem", "dendritic", "arsenal_mlp", "depth_loop"),
}


def _model_float_dtype(model: nn.Module) -> torch.dtype:
    seen: torch.dtype | None = None
    for t in (*model.parameters(), *model.buffers()):
        if t.is_floating_point():
            if t.dtype not in (torch.float32, torch.float64):
                raise Wave3JPrecisionError(f"#1934: model tensor with illegal dtype {t.dtype}")
            seen = seen or t.dtype
    return torch.float32 if seen is None else seen


class Wave3JPretrainHandle:
    """Reversible attach handle; the host model's `forward` is never modified."""

    def __init__(
        self,
        model: nn.Module,
        family_id: str,
        config: Wave3JJEPAConfig,
        head: _Wave3JHeadBase | None,
    ) -> None:
        self.model = model
        self.family_id = family_id
        self.config = config
        self.head = head
        self._removed = False

    @property
    def is_attached(self) -> bool:
        return self.head is not None and not self._removed

    def remove(self) -> None:
        if self._removed:
            return
        if self.head is not None:
            if hasattr(self.model, "w3j_jepa_head"):
                delattr(self.model, "w3j_jepa_head")
            if hasattr(self.model, "_w3j_attached"):
                delattr(self.model, "_w3j_attached")
        self._removed = True


def attach_wave3j_pretrain_jepa_v2(
    model: nn.Module,
    *,
    family_id: str,
    config: Wave3JJEPAConfig | None = None,
    enabled: bool = True,
    source_names: Sequence[str] = ("sealed_v15_mode_a_wave3j_pretrain",),
) -> Wave3JPretrainHandle:
    """Attach a standalone Wave 3J pre-training head (all validation BEFORE `enabled=False`)."""
    if not isinstance(model, nn.Module):
        raise Wave3JContractError("model must be torch.nn.Module")
    validate_source_firewall_3j(source_names)
    fid = _validate_family(family_id)
    _req_bool(enabled, "enabled")
    for attr_name in ("family_id", "family"):
        declared = getattr(model, attr_name, None)
        if declared is not None and declared != fid:
            raise Wave3JFamilyError(f"#419: model {attr_name}={declared!r} != {fid!r}")
    for attr in _FOREIGN_ATTRS[fid]:
        if hasattr(model, attr):
            raise Wave3JFamilyError(f"#419: {fid} model exposes foreign attribute {attr!r}")
    ref_dtype = _model_float_dtype(model)
    if getattr(model, "_w3j_attached", False):
        raise Wave3JContractError("W3J_DOUBLE_ATTACH_FORBIDDEN")
    cfg = Wave3JJEPAConfig(family_id=fid, enabled=enabled) if config is None else config
    cfg.validate()
    if cfg.family_id != fid:
        raise Wave3JFamilyError(f"config.family_id={cfg.family_id!r} != {fid!r}")
    if not (enabled and cfg.enabled):
        return Wave3JPretrainHandle(model, fid, cfg, None)
    head = build_family_jepa_head(cfg, dtype=ref_dtype)
    first = next(model.parameters(), None)
    if first is not None:
        head = head.to(device=first.device)
    model.add_module("w3j_jepa_head", head)
    model._w3j_attached = True
    return Wave3JPretrainHandle(model, fid, cfg, head)


# ---------------------------------------------------------------------------
# Z3 5.5.0.0 non-vacuous SMT proofs & in-process certification gates
# ---------------------------------------------------------------------------


def run_z3_wave3j_formal_proofs() -> dict[str, dict[str, Any]]:
    """Five universal SMT theorems; each requires `premises == sat` AND `negation == unsat`."""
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
            raise Wave3JSealError(f"Z3 proof {name} failed: premises={prem}, negation={neg}")
        proofs[name] = {"premises": prem, "negation": neg, "proved": True}

    # T1: IEEE-754 Float64 sign-preserving residual add (bit-exact identity for zero deltas)
    fsort = z3.Float64()
    rm = z3.RNE()
    x = z3.FP("x", fsort)
    dlt = z3.FP("d", fsort)
    pz = z3.FPVal(0.0, fsort)
    inc = z3.fpNeg(z3.fpAdd(rm, z3.fpNeg(dlt), pz))
    res = z3.fpAdd(rm, x, inc)
    _prove(
        "Z3_W3J_T1_SignPreservingAdd_Float64",
        [z3.Not(z3.fpIsNaN(x)), z3.fpIsZero(dlt)],
        z3.And(
            z3.fpIsNegative(res) == z3.fpIsNegative(x),
            z3.fpIsZero(res) == z3.fpIsZero(x),
            z3.Or(z3.fpIsZero(x), z3.fpEQ(res, x)),
        ),
    )
    _prove(
        "Z3_W3J_T1b_NonzeroIncrementExact_Float64",
        [z3.Not(z3.fpIsNaN(dlt)), z3.Not(z3.fpIsZero(dlt))],
        z3.And(z3.fpEQ(inc, dlt), z3.fpIsNegative(inc) == z3.fpIsNegative(dlt)),
    )

    # T2: FZ0 algebraic identity with the quantile score (e < 0, alpha in (0, 1), I in {0, 1})
    v, e, y, a, ind = z3.Reals("v e y a ind")
    lhs = -(ind * (v - y)) / (a * e) + v / e
    qs = (ind - a) * (v - y)
    rhs = -qs / (a * e) + y / e
    _prove(
        "Z3_W3J_T2_FZ0_QuantileScore_Identity",
        [e < 0, a > 0, a < 1, z3.Or(ind == 0, ind == 1)],
        lhs == rhs,
    )

    # T3: liquid exponential-integrator semigroup (Chapman-Kolmogorov) + contraction
    h, hp, u, ea, eb = z3.Reals("h hp u ea eb")
    h1 = h + (1 - ea) * (u - h)
    h2 = h1 + (1 - eb) * (u - h1)
    hp1 = hp + (1 - ea) * (u - hp)
    hp2 = hp1 + (1 - eb) * (u - hp1)
    dist = h2 - hp2
    _prove(
        "Z3_W3J_T3_LiquidSemigroup_And_Contraction",
        [ea > 0, ea <= 1, eb > 0, eb <= 1],
        z3.And(
            h2 == h + (1 - ea * eb) * (u - h),
            dist * dist <= (h - hp) * (h - hp),
        ),
    )

    # T4: exact cross-sectional orthogonality of the P_I macro/idio split (N = 3)
    z1, z2, z3v = z3.Reals("z1 z2 z3")
    m = (z1 + z2 + z3v) / 3
    _prove(
        "Z3_W3J_T4_PI_Orthogonal_Subspaces",
        [z1 > -1000, z1 < 1000],
        z3.And(
            m * (z1 - m) + m * (z2 - m) + m * (z3v - m) == 0,
            (m + (z1 - m)) == z1,
        ),
    )

    # T5: write-gate ordering and white-noise immunity of Medium/Slow memories
    s_v, tf, tmd, tsl, w = z3.Reals("s tf tmd tsl w")

    def _gate(tau: Any) -> Any:
        raw = (s_v - tau) / w
        return z3.If(raw < 0, z3.RealVal(0), z3.If(raw > 1, z3.RealVal(1), raw))

    _prove(
        "Z3_W3J_T5_WriteGate_Order_WhiteNoiseImmunity",
        [tf >= 0, tf < tmd, tmd < tsl, w > 0, s_v >= 0],
        z3.And(
            _gate(tsl) <= _gate(tmd),
            _gate(tmd) <= _gate(tf),
            z3.Implies(s_v <= tmd, z3.And(_gate(tmd) == 0, _gate(tsl) == 0)),
        ),
    )
    return proofs


def _make_synthetic_batch(
    family_id: str,
    *,
    b: int = 2,
    n: int = 8,
    seq: int = 4,
    d: int = 16,
    dtype: torch.dtype = torch.float64,
    seed: int = 0,
) -> JEPABatch3J:
    gen = torch.Generator().manual_seed(seed)
    h_len = len(JEPA_HORIZONS_DAYS)
    codes = [17, 35, 52, 22]
    pid = torch.tensor(
        [[codes[i % len(codes)] for i in range(n)] for _ in range(b)], dtype=torch.int64
    )
    batch = JEPABatch3J(
        h_seq=torch.randn(b, n, seq, d, generator=gen, dtype=dtype),
        z_target=torch.randn(b, n, h_len, d, generator=gen, dtype=dtype),
        target_mat_day=torch.full((b, n, h_len), 17000, dtype=torch.int64),
        cutoff_day=17150,
        valid_mask=torch.ones(b, n, dtype=torch.bool),
        fm8_partition_ids=pid,
        sigma=torch.rand(b, n, generator=gen, dtype=dtype) * 0.02 + 0.01,
        physics_targets=torch.randn(b, n, _N_PHYSICS, generator=gen, dtype=dtype),
        physics_flags=torch.ones(b, n, _N_PHYSICS, dtype=torch.int8),
        physics_mat_day=torch.full((b, n), 17000, dtype=torch.int64),
        fz_target=torch.randn(b, n, generator=gen, dtype=dtype),
        fz_flag=torch.ones(b, n, dtype=torch.int8),
    )
    if family_id == "F1":
        batch.prev_surprise = torch.rand(b, n, generator=gen, dtype=dtype) * 4.0
        batch.prev_surprise_mat_day = torch.full((b, n), 17100, dtype=torch.int64)
        batch.cur_day = 17101
    return batch


def run_wave3j_certification_gates(
    *, run_z3: bool = True, verify_scoringrules: bool = True
) -> dict[str, Any]:
    """Ten in-process falsifiable gates `3J-K01..K10`."""
    _req_bool(run_z3, "run_z3")
    _req_bool(verify_scoringrules, "verify_scoringrules")
    gates: dict[str, bool] = {}
    # K01: sign-preserving add keeps -0.0 exactly for zero deltas
    base = torch.tensor([-0.0, 0.0, 1.5, -2.25], dtype=torch.float64)
    outp = sign_preserving_add(base, torch.tensor([0.0, -0.0, 0.0, -0.0], dtype=torch.float64))
    gates["3J-K01"] = bool(torch.equal(outp.view(torch.int64), base.view(torch.int64)))
    # K02: all five family heads give finite losses & finite grads with a NaN-padded row
    k02 = True
    for fid in ALLOWED_FAMILIES:
        cfg = Wave3JJEPAConfig(family_id=fid, latent_dim=16)
        head = build_family_jepa_head(cfg, dtype=torch.float64)
        bt = _make_synthetic_batch(fid, d=16)
        bt.h_seq[0, 1] = float("nan")
        bt.valid_mask[0, 1] = False
        bt.fm8_partition_ids[0, 1] = FM8_PADDING_CODE
        loss = head.pretrain_loss(bt)["total"]
        loss.backward()
        k02 = k02 and bool(torch.isfinite(loss).item())
        k02 = k02 and all(
            p.grad is None or bool(torch.isfinite(p.grad).all().item()) for p in head.parameters()
        )
    gates["3J-K02"] = k02
    # K03: Phi_0 identity bit-exact
    head1 = build_family_jepa_head(
        Wave3JJEPAConfig(family_id="F1", latent_dim=16), dtype=torch.float64
    )
    z = torch.randn(3, 16, dtype=torch.float64)
    z[0, 0] = -0.0
    zero = torch.zeros(3, dtype=torch.float64)
    gates["3J-K03"] = bool(
        torch.equal(head1.predictor.flow(z, zero, zero).view(torch.int64), z.view(torch.int64))
    )
    # K04: energy score vs NumPy oracle (and scoringrules when requested)
    rng = np.random.default_rng(3)
    sc = rng.standard_normal((5, 4, 6))
    yy = rng.standard_normal((5, 6))
    ours = energy_score_fp64(torch.from_numpy(sc), torch.from_numpy(yy), estimator="nrg").numpy()
    ok4 = float(np.max(np.abs(ours - energy_score_numpy_fp64(sc, yy, estimator="nrg")))) < 1e-12
    if verify_scoringrules:
        import scoringrules as sr

        ok4 = ok4 and float(np.max(np.abs(ours - sr.es_ensemble(yy, sc)))) < 1e-12
    gates["3J-K04"] = ok4
    # K05: FZ0 identity vs quantile score
    v_ = rng.standard_normal(64) - 1.0
    e_ = v_ - np.abs(rng.standard_normal(64)) - 0.1
    e_ = np.minimum(e_, -1e-3)
    y_ = rng.standard_normal(64)
    qs = ((y_ < v_).astype(np.float64) - 0.05) * (v_ - y_)
    alt = -qs / (0.05 * e_) + y_ / e_ + np.log(-e_) - 1.0
    gates["3J-K05"] = float(np.max(np.abs(fz0_loss_numpy_fp64(v_, e_, y_, 0.05) - alt))) < 1e-9
    # K06: seals
    blocked = 0
    for bad in ([13500], [19000], [19723], [-16072], [13148, 14610]):
        try:
            validate_mode_a_epochs_3j(np.array(bad, dtype=np.int64))
        except Wave3JSealError:
            blocked += 1
    gates["3J-K06"] = blocked == 5
    # K07: firewall blocks a hyphenated Tier-C name and admits a sealed Mode-A name
    fw_ok = True
    try:
        validate_source_firewall_3j("data/price-raw/us.parquet")
        fw_ok = False
    except Wave3JSealError:
        pass
    validate_source_firewall_3j("market_session_1m_rescued_fp64.parquet")
    gates["3J-K07"] = fw_ok
    # K08: vol-clock 2^k scale equivariance (0-ULP)
    sig = torch.rand(2, 6, dtype=torch.float64) + 0.1
    pid = torch.tensor([[17, 17, 35, 35, 52, 52]] * 2)
    memb = _fm8_membership(pid, torch.tensor(FM8_LEGAL_CODES), torch.ones(2, 6, dtype=torch.bool))
    dt = torch.ones_like(sig)
    c1 = compute_vol_clock(dt, sig, memb)
    c2 = compute_vol_clock(dt, sig * 1024.0, memb)
    gates["3J-K08"] = bool(torch.equal(c1, c2))
    # K09: F4 liquid flow is an exact semigroup (fp64 < 1e-12)
    h4 = build_family_jepa_head(
        Wave3JJEPAConfig(family_id="F4", latent_dim=16), dtype=torch.float64
    )
    z4 = torch.randn(5, 16, dtype=torch.float64)
    u4 = torch.tanh(torch.randn(5, 16, dtype=torch.float64))
    one = torch.ones(5, dtype=torch.float64)
    direct = h4._flow(z4, 5 * one, 5 * one, u4)
    comp = h4._flow(h4._flow(z4, one, one, u4), 4 * one, 4 * one, u4)
    gates["3J-K09"] = float((direct - comp).detach().abs().max().item()) < 1e-12
    # K10: Z3
    z3_res = run_z3_wave3j_formal_proofs() if run_z3 else {}
    gates["3J-K10"] = (not run_z3) or (
        len(z3_res) == 6 and all(r["proved"] for r in z3_res.values())
    )
    return {"all_passed": all(gates.values()), "gates": gates, "z3_proofs": z3_res}

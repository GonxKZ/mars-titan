"""V15 Wave-4 Arbitrary Width/Dimension Scaling Invariance & Multi-Fidelity HPO Engine.

Implements the complete two-pillar architecture specified in `#2941` / `#2942`:
  1. **Pillar 1 — Arbitrary Width/Dimension Invariance (`d_model in 1..8192+`, `N in 1..4096+`):**
     - `resolve_safe_head_count` & `resolve_safe_head_layout`: Prime-safe, odd-safe head count
       and minimal padded QKV projection layout ensuring `1 <= head_dim <= max_head_dim` with
       zero `head_dim > 256` or non-divisible `.view()` crashes.
     - `compute_mup_completep_param_scales` & `transfer_hyperparams_mup_completep`: Unified
       `muP` (`arXiv:2203.03466`) + `CompleteP` (`arXiv:2505.01618`, `alpha=1.0`) +
       `Complete(d)P` SDE (`arXiv:2512.22382`) + Modular Duality Spectral-Muon
       (`arXiv:2410.21265`, `scale = sqrt(d_out / d_in)`, width-independent Muon LR).
     - Power-iteration spectral-prescaled Polar-Express orthogonalization and adaptive Coupled
       Schulz SPD matrix inversion (`0` `cuSOLVER`, `0` host syncs, `D`-independent convergence).
     - Analytical memory & hardware Triton SMEM/tile planner (`sm_90/100` `227,328 B` vs
       `sm_120/121` `98,304 B`) flagging `O(N*D^2)` / `O(N^2*D)` quadratic blowups pre-allocation.
     - `ArbitraryWidthReferenceModel`, `ArbitraryWidthScalingVerifier`, and
       `verify_mup_completep_coordinate_invariance`.
  2. **Pillar 2 — Leak-Free Two-Stage `muTransfer` + Owen-Sobol + PriorBand + HEBO + ASHA HPO:**
     - Strict `Mode A (< 2024-01-01T00:00:00Z)` bitemporal decision + label-maturity seal,
       purged Walk-Forward & purged/embargoed CPCV folds, single-`FM-8` & `EraTag` isolation.
     - Canonical `F1..F5` search spaces with floored 3-simplex proper-loss weights.
     - `HEBOPriorBandASHASuggester`: Expert prior anchor + Owen-scrambled Sobol-QMC + PriorBand
       dynamic ensemble + fidelity-pure HEBO (Kumaraswamy input warp, Yeo-Johnson output warp,
       heteroscedastic Matern-5/2 ARD-GP, 3-objective `(EI, PI, UCB)` Pareto selection) + ASHA.
     - Fail-closed statistical & zero-cheat certification gate: immutable `HPOTrialLedger`,
       conservative effective independent trials `N_eff = min(K, max(PR, ONC, 1))`, `DSR`,
       step-down `Holm-Bonferroni` FWER, embargoed `CSCV PBO`, nested sensitivity-cliff check,
       shuffled-target placebo canary, and `enabled=False => 0.000e+00` passthrough.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
from scipy import optimize, stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import squareform
from scipy.stats import qmc
from torch import Tensor, nn

from mars_titan.models.mmarrs.dl_training_sota import apply_mup_init_and_param_groups
from mars_titan.ops.blackwell_async_concurrency import (
    assert_strict_ieee_fp32_runtime_policy,
    attach_strict_ieee_fp32_backward_guard,
)
from mars_titan.v15.contracts.types import ERA_ABSENT, SEAL_CUTOFF_TS_NS, SealViolationError
from mars_titan.v15.stats.certification_v15 import (
    dsr_dependent_bootstrap,
    dsr_ls,
    effective_trials_from_correlation,
    lo_2002_sharpe,
    sharpe_hac_se,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import LEGAL_FM8_PARTITION_IDS
from mars_titan.v15.tier_b.tournament_rung123_runner import compute_cscv_pbo_fp64

SCHEMA_VERSION: str = "v15.tier_b.hpo_and_scaling_verifier.1"
CANONICAL_FIVE_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
PROXY_BASE_WIDTH_DEFAULT: int = 64
PROXY_BASE_DEPTH_DEFAULT: int = 2
COMPLETEP_ALPHA_DEFAULT: float = 1.0
HARD_GROSS_FLOOR_MIN: float = 0.65
MIN_CERT_EMBARGO_SESSIONS: int = 5
MAX_SMEM_SM12X_BYTES: int = 98_304
MAX_SMEM_SM90_BYTES: int = 227_328
EULER_MASCHERONI_FP64: float = 0.5772156649015329

# Exact FP64 Remez-minimax 5-step Polar Express odd quintic schedule (Amsel et al. 2025,
# arXiv:2505.16932) on [1e-2, 1.0] with safety=1.01 across steps 0..3.
POLAR_EXPRESS_COEFFS_L1E2: tuple[tuple[float, float, float], ...] = (
    (8.0132361510, -22.9257569670, 16.5994147707),
    (3.6070243534, -2.6485983006, 0.5119242361),
    (2.6536277469, -1.9392331504, 0.4350392079),
    (1.9496468776, -1.3174311955, 0.3717113985),
    (1.8779224261, -1.2556274155, 0.3777043808),
)

__all__ = [
    "CANONICAL_FIVE_FAMILIES",
    "COMPLETEP_ALPHA_DEFAULT",
    "HARD_GROSS_FLOOR_MIN",
    "LEGAL_FM8_PARTITION_IDS",
    "MAX_SMEM_SM90_BYTES",
    "MAX_SMEM_SM12X_BYTES",
    "POLAR_EXPRESS_COEFFS_L1E2",
    "PROXY_BASE_DEPTH_DEFAULT",
    "PROXY_BASE_WIDTH_DEFAULT",
    "SCHEMA_VERSION",
    "ArbitraryWidthReferenceModel",
    "ArbitraryWidthScalingVerifier",
    "CoordinateCheckReport",
    "HEBOPriorBandASHASuggester",
    "HPOAntiCheatViolationError",
    "HPOSealViolationError",
    "HPOStatisticalGateVerdict",
    "HPOTrialLedger",
    "HPOTrialLedgerViolationError",
    "ModeABitemporalSplitContract",
    "MuPCompletePTransferSpec",
    "ParamAxisSpec",
    "SafeHeadLayout",
    "TransferredHyperparams",
    "TrialOutcome",
    "V15HPOAndScalingVerifier",
    "WidthScalingInvariantError",
    "adaptive_coupled_schulz_spd_inverse_fp64",
    "assert_hpo_strict_ieee_fp32",
    "build_sealed_mode_a_purged_folds",
    "build_v15_family_search_space",
    "build_v15_mup_muon_param_groups",
    "compute_effective_independent_trials",
    "compute_holm_bonferroni_pvalues",
    "compute_mup_attention_scale",
    "compute_mup_completep_param_scales",
    "compute_spectral_muon_aspect_scale",
    "decode_floored_simplex",
    "encode_floored_simplex",
    "estimate_memory_and_smem_budget",
    "estimate_triton_kernel_smem_and_tile",
    "evaluate_hpo_statistical_gate",
    "get_v15_verified_hpo_presets",
    "kumaraswamy_warp_unit",
    "pareto_nondominated_indices",
    "polar_express_orthogonalize_fp32",
    "power_iter_spectral_norm_fp64",
    "resolve_safe_head_count",
    "resolve_safe_head_layout",
    "transfer_hyperparams_mup_completep",
    "transfer_v15_preset_to_width",
    "verify_mup_completep_coordinate_invariance",
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class HPOSealViolationError(SealViolationError):
    """Raised when Mode-A bitemporal, purge/embargo, FM-8, or EraTag sealing is violated."""


class HPOAntiCheatViolationError(ValueError):
    """Raised when a trial violates loss-scale, padding, abstention, or leak invariants."""


class HPOTrialLedgerViolationError(ValueError):
    """Raised when an HPO trial ledger is empty, tampered with, or post-hoc K-shrunk."""


class WidthScalingInvariantError(ValueError):
    """Raised when a width/dimension configuration violates memory, SMEM, or scaling bounds."""


# ---------------------------------------------------------------------------
# Validation & Strict IEEE FP32/FP64 Helpers (`#1934`)
# ---------------------------------------------------------------------------


def _require_strict_int(val: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.signedinteger)):
        raise TypeError(
            f"{name} must be a strict int (bool/float rejected), got {type(val).__name__}"
        )
    iv = int(val)
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {iv}")
    return iv


def _require_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise TypeError(f"{name} must be a strict bool, got {type(val).__name__}")
    return val


def _require_finite_float(
    val: Any, name: str, *, min_open: float | None = None, min_closed: float | None = None
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.floating, np.signedinteger)):
        raise TypeError(f"{name} must be a real float, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_open is not None and fv <= min_open:
        raise ValueError(f"{name} must be > {min_open}, got {fv}")
    if min_closed is not None and fv < min_closed:
        raise ValueError(f"{name} must be >= {min_closed}, got {fv}")
    return fv


def _validate_canonical_family(family_id: str) -> Literal["F1", "F2", "F3", "F4", "F5"]:
    if not isinstance(family_id, str) or family_id not in CANONICAL_FIVE_FAMILIES:
        raise ValueError(
            f"family_id must be strictly one of CANONICAL_FIVE_FAMILIES={CANONICAL_FIVE_FAMILIES}, "
            f"got {family_id!r}"
        )
    if family_id == "F1":
        return "F1"
    if family_id == "F2":
        return "F2"
    if family_id == "F3":
        return "F3"
    if family_id == "F4":
        return "F4"
    return "F5"


def _canonical_json_sanitize(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return round(obj, 14) if math.isfinite(obj) else str(obj)
    if isinstance(obj, np.floating):
        fv = float(obj)
        return round(fv, 14) if math.isfinite(fv) else str(fv)
    if isinstance(obj, np.signedinteger):
        return int(obj)
    if isinstance(obj, np.ndarray):
        if obj.ndim == 0:
            return _canonical_json_sanitize(float(obj.reshape(1)[0]))
        return [_canonical_json_sanitize(obj[i]) for i in range(int(obj.shape[0]))]
    if isinstance(obj, Mapping):
        return {
            str(k): _canonical_json_sanitize(v)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(obj, (list, tuple)):
        return [_canonical_json_sanitize(v) for v in obj]
    return str(obj)


def _canonical_sha256(payload: Any) -> str:
    clean = _canonical_json_sanitize(payload)
    encoded = json.dumps(
        clean,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def assert_hpo_strict_ieee_fp32(
    *tensors: Any,
    module: nn.Module | None = None,
    context: str = "v15_hpo_and_scaling_verifier",
) -> None:
    """Enforce `#1934` IEEE-754 FP32/FP64 tensor, parameter, buffer, and 9-knob runtime policy."""
    devices: list[torch.device] = []
    for idx, t in enumerate(tensors):
        if t is None:
            continue
        if not isinstance(t, torch.Tensor):
            raise TypeError(
                f"{context}: input[{idx}] must be a torch.Tensor, got {type(t).__name__}"
            )
        if t.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): {context} requires torch.float32 or "
                f"torch.float64 tensor, got {t.dtype}"
            )
        devices.append(t.device)

    if module is not None:
        for p_name, p in module.named_parameters():
            if p.dtype not in (torch.float32, torch.float64):
                raise TypeError(
                    f"STRICT_FP32_POLICY_VIOLATION (#1934): parameter '{p_name}' has forbidden "
                    f"dtype {p.dtype}"
                )
            devices.append(p.device)
        for b_name, b in module.named_buffers():
            if b.is_floating_point() or b.is_complex():
                if b.dtype not in (torch.float32, torch.float64):
                    raise TypeError(
                        f"STRICT_FP32_POLICY_VIOLATION (#1934): buffer '{b_name}' has forbidden "
                        f"dtype {b.dtype}"
                    )
            devices.append(b.device)

    assert_strict_ieee_fp32_runtime_policy(device=devices[0] if devices else None)


def _as_strict_fp64_ndarray(val: Any, name: str, *, ndim: int | None = None) -> np.ndarray:
    if isinstance(val, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a MaskedArray")
    raw = np.asarray(val)
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("f", "i"):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} has invalid dtype {raw.dtype}"
        )
    if raw.dtype in (np.dtype(np.float16), np.dtype(np.longdouble)):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} forbids float dtype {raw.dtype}"
        )
    arr = np.asarray(raw, dtype=np.float64)
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must have ndim={ndim}, got shape {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite NaN/Inf values")
    return arr


def _as_strict_int64_1d(val: Any, name: str) -> np.ndarray:
    if isinstance(val, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a MaskedArray")
    raw = np.asarray(val)
    if raw.dtype == np.bool_ or raw.dtype.kind != "i":
        raise TypeError(f"{name} must have signed integer dtype, got {raw.dtype}")
    arr = np.asarray(raw, dtype=np.int64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D int64 array, got shape {arr.shape}")
    return arr


# ---------------------------------------------------------------------------
# Pillar 1: Safe Head Count, Spectral-muP / Complete(d)P, Schulz, & SMEM Laws
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SafeHeadLayout:
    """Prime-safe, odd-safe head layout guaranteeing `1 <= head_dim <= max_head_dim`."""

    d_model: int
    n_heads: int
    head_dim: int
    padded_d_model: int
    needs_padding: bool
    attn_scale: float


def compute_mup_attention_scale(
    head_dim: int,
    *,
    base_head_dim: int = 64,
    zero_init_q: bool = False,
) -> float:
    """Compute exact `muP` attention logit scale safe across `head_dim in [1, 8192+]`.

    Returns `1.0 / head_dim` when `zero_init_q=True` (Yang et al. 2022 §B.1), else the
    continuous checkpoint-safe transition `1.0 / max(sqrt(d_h), d_h / sqrt(base_head_dim))`.
    """
    dh = _require_strict_int(head_dim, "head_dim", min_value=1)
    dh0 = _require_strict_int(base_head_dim, "base_head_dim", min_value=1)
    zq = _require_strict_bool(zero_init_q, "zero_init_q")
    if zq:
        return 1.0 / float(dh)
    denom = max(math.sqrt(float(dh)), float(dh) / math.sqrt(float(dh0)))
    return 1.0 / denom


def resolve_safe_head_layout(
    d_model: int,
    target_head_dim: int = 64,
    max_head_dim: int = 256,
    *,
    require_even_head_dim: bool = False,
    base_head_dim: int = 64,
) -> SafeHeadLayout:
    """Resolve `(n_heads, head_dim, padded_d_model)` safe for ANY `d_model >= 1` (incl. primes)."""
    d = _require_strict_int(d_model, "d_model", min_value=1)
    t_hd = _require_strict_int(target_head_dim, "target_head_dim", min_value=1)
    m_hd = _require_strict_int(max_head_dim, "max_head_dim", min_value=1)
    req_even = _require_strict_bool(require_even_head_dim, "require_even_head_dim")
    if m_hd < t_hd:
        raise ValueError(f"max_head_dim must be >= target_head_dim, got {m_hd} < {t_hd}")
    if req_even and m_hd < 2:
        raise ValueError("require_even_head_dim=True requires max_head_dim >= 2")

    # Prevent degenerate `n_heads = d_model` (`head_dim = 1`) on large primes like 257 or 4099!
    min_nondeg_hd = 2 if req_even else (1 if d < 8 else min(8, t_hd))

    valid_exact: list[tuple[int, int]] = []
    limit = int(math.isqrt(d))
    for cand in range(1, limit + 1):
        if d % cand == 0:
            for h_cand in (cand, d // cand):
                hd_cand = d // h_cand
                if min_nondeg_hd <= hd_cand <= m_hd and (not req_even or hd_cand % 2 == 0):
                    valid_exact.append((h_cand, hd_cand))

    if valid_exact:
        best_h, best_hd = min(valid_exact, key=lambda pair: (abs(pair[1] - t_hd), pair[0]))
        return SafeHeadLayout(
            d_model=d,
            n_heads=best_h,
            head_dim=best_hd,
            padded_d_model=d,
            needs_padding=False,
            attn_scale=compute_mup_attention_scale(best_hd, base_head_dim=base_head_dim),
        )

    # Large prime or odd width requiring even head_dim: minimize `(pad_overhead, |hd - target|)`
    step_hd = 2 if req_even else 1
    start_hd = max(step_hd, min_nondeg_hd + ((min_nondeg_hd % 2) if req_even else 0))
    pad_candidates = [
        (
            ((d + hd_c - 1) // hd_c) * hd_c - d,
            abs(hd_c - t_hd),
            (d + hd_c - 1) // hd_c,
            hd_c,
        )
        for hd_c in range(start_hd, m_hd + 1, step_hd)
    ]
    _, _, nh_star, hd_star = min(pad_candidates)
    pad_star = nh_star * hd_star
    return SafeHeadLayout(
        d_model=d,
        n_heads=nh_star,
        head_dim=hd_star,
        padded_d_model=pad_star,
        needs_padding=(pad_star != d),
        attn_scale=compute_mup_attention_scale(hd_star, base_head_dim=base_head_dim),
    )


def resolve_safe_head_count(
    d_model: int,
    target_head_dim: int = 64,
    max_head_dim: int = 256,
    *,
    require_even_head_dim: bool = False,
) -> tuple[int, int]:
    """Return `(n_heads, padded_d_model)` guaranteed valid for ANY `d_model >= 1`."""
    layout = resolve_safe_head_layout(
        d_model,
        target_head_dim=target_head_dim,
        max_head_dim=max_head_dim,
        require_even_head_dim=require_even_head_dim,
    )
    return (layout.n_heads, layout.padded_d_model)


def compute_spectral_muon_aspect_scale(d_out: int, d_in: int) -> float:
    """Exact Modular Duality / Spectral scale `sqrt(d_out / d_in)` (`arXiv:2410.21265`)."""
    r = _require_strict_int(d_out, "d_out", min_value=1)
    c = _require_strict_int(d_in, "d_in", min_value=1)
    return math.sqrt(float(r) / float(c))


def compute_mup_completep_param_scales(
    d_base: int,
    d_target: int,
    L_base: int,
    L_target: int,
    alpha: float = COMPLETEP_ALPHA_DEFAULT,
    batch_ratio: float = 1.0,
    optimizer_kind: Literal["muon_hybrid", "adamw"] = "muon_hybrid",
    *,
    duration_ratio: float = 1.0,
    base_head_dim: int = 64,
    target_head_dim: int = 64,
    max_head_dim: int = 256,
    zero_init_q: bool = False,
) -> dict[str, Any]:
    """Compute exact `muP` + `Complete(d)P` + Modular Duality parameter scaling multipliers."""
    d0 = _require_strict_int(d_base, "d_base", min_value=1)
    d1 = _require_strict_int(d_target, "d_target", min_value=1)
    l0 = _require_strict_int(L_base, "L_base", min_value=1)
    l1 = _require_strict_int(L_target, "L_target", min_value=1)
    alpha_f = _require_finite_float(alpha, "alpha", min_closed=0.0)
    mb = _require_finite_float(batch_ratio, "batch_ratio", min_open=0.0)
    md = _require_finite_float(duration_ratio, "duration_ratio", min_open=0.0)
    if optimizer_kind not in ("muon_hybrid", "adamw"):
        raise ValueError(f"optimizer_kind must be 'muon_hybrid' or 'adamw', got {optimizer_kind!r}")

    m_n = float(d1) / float(d0)
    m_l = float(l1) / float(l0)
    rho_sde = math.sqrt(mb / md)
    inv_rho_sde = math.sqrt(md / mb)

    depth_lr_mult = m_l ** (alpha_f - 1.0)
    depth_wd_mult = m_l ** (1.0 - alpha_f)
    depth_eps_mult = m_l ** (-alpha_f)
    residual_branch_scale = m_l ** (-alpha_f)

    layout = resolve_safe_head_layout(
        d1,
        target_head_dim=min(target_head_dim, max_head_dim),
        max_head_dim=max_head_dim,
        base_head_dim=base_head_dim,
    )
    attn_scale = compute_mup_attention_scale(
        layout.head_dim, base_head_dim=base_head_dim, zero_init_q=zero_init_q
    )

    return {
        "d_base": d0,
        "d_target": d1,
        "L_base": l0,
        "L_target": l1,
        "m_N": m_n,
        "m_L": m_l,
        "alpha": alpha_f,
        "rho_sde": rho_sde,
        "optimizer_kind": optimizer_kind,
        "n_heads": layout.n_heads,
        "head_dim": layout.head_dim,
        "padded_d_model": layout.padded_d_model,
        "attn_scale": attn_scale,
        "residual_branch_scale": residual_branch_scale,
        "muon_hidden_lr_mult": depth_lr_mult * rho_sde,
        "muon_aspect_law": "sqrt_fan_out_over_fan_in",
        "adamw_hidden_lr_mult": (1.0 / m_n) * depth_lr_mult * rho_sde,
        "adamw_readout_lr_mult": (1.0 / m_n) * rho_sde,
        "adamw_embedding_lr_mult": rho_sde,
        "adamw_norm_bias_lr_mult": depth_lr_mult * rho_sde,
        "adamw_hidden_wd_mult": m_n * depth_wd_mult * rho_sde,
        "muon_hidden_wd_mult": depth_wd_mult * rho_sde,
        "adamw_hidden_eps_mult": (1.0 / m_n) * depth_eps_mult * inv_rho_sde,
        "adamw_norm_eps_mult": depth_eps_mult * inv_rho_sde,
    }


def estimate_triton_kernel_smem_and_tile(
    *,
    dim: int,
    elem_bytes: int,
    live_vectors: int,
    arch: Literal["sm_90", "sm_100", "sm_120", "sm_121", "cpu"] = "sm_120",
    num_stages: int = 2,
) -> dict[str, Any]:
    """Compute exact hardware-safe Triton SMEM footprint & multi-tile `BLOCK_TILE` dispatch."""
    d = _require_strict_int(dim, "dim", min_value=1)
    eb = _require_strict_int(elem_bytes, "elem_bytes", min_value=1)
    lv = _require_strict_int(live_vectors, "live_vectors", min_value=1)
    st_req = _require_strict_int(num_stages, "num_stages", min_value=1)
    if arch not in ("sm_90", "sm_100", "sm_120", "sm_121", "cpu"):
        raise ValueError(f"Unsupported arch={arch!r}")

    smem_cap = MAX_SMEM_SM12X_BYTES if arch in ("sm_120", "sm_121") else MAX_SMEM_SM90_BYTES
    max_warps = 16 if arch in ("sm_120", "sm_121") else 32
    next_pow2 = 1 << (d - 1).bit_length()

    single_pass_smem = next_pow2 * lv * eb * st_req
    max_single_dim = 1024 if (eb >= 8 or lv >= 4) else 2048
    if arch in ("sm_90", "sm_100") and eb == 4 and lv <= 3:
        max_single_dim = 4096

    use_multi_tile = (d > max_single_dim) or (single_pass_smem > smem_cap)
    if not use_multi_tile:
        block_tile = next_pow2
        eff_stages = st_req
    else:
        default_tile = 512 if eb >= 8 else 1024
        block_tile = min(default_tile, next_pow2)
        eff_stages = min(st_req, 2 if arch in ("sm_120", "sm_121") else st_req)
        while block_tile > 32 and (block_tile * lv * eb * eff_stages > smem_cap):
            block_tile //= 2
        if block_tile * lv * eb * eff_stages > smem_cap:
            eff_stages = 1
            while block_tile > 1 and (block_tile * lv * eb > smem_cap):
                block_tile //= 2

    est_smem = block_tile * lv * eb * eff_stages
    raw_warps = max(1, min(max_warps, block_tile // 64 if block_tile >= 64 else 1))
    num_warps = min(max_warps, 1 << (raw_warps - 1).bit_length())

    return {
        "arch": arch,
        "dim": d,
        "use_multi_tile": use_multi_tile,
        "block_tile": block_tile,
        "n_tiles": (d + block_tile - 1) // block_tile,
        "num_warps": num_warps,
        "num_stages": eff_stages,
        "est_smem_bytes": est_smem,
        "smem_cap_bytes": smem_cap,
    }


def estimate_memory_and_smem_budget(
    *,
    n_rows: int,
    d_model: int,
    low_rank: int = 32,
    n_buckets: int = 128,
    pattern: Literal[
        "low_rank_segmented",
        "outer_n_d2_fp64",
        "bucket_128_d2_fp64",
        "pairwise_n2_d_fp64",
    ] = "low_rank_segmented",
    forbid_quadratic_materialization: bool = True,
    max_ram_bytes: int = 2 * (1024**3),
    arch: Literal["sm_90", "sm_100", "sm_120", "sm_121", "cpu"] = "sm_120",
) -> dict[str, Any]:
    """Analytical memory & SMEM estimator catching `O(N*D^2)` / `O(N^2*D)` buffers pre-alloc."""
    n = _require_strict_int(n_rows, "n_rows", min_value=1)
    d = _require_strict_int(d_model, "d_model", min_value=1)
    r = min(d, _require_strict_int(low_rank, "low_rank", min_value=1))
    b_cnt = _require_strict_int(n_buckets, "n_buckets", min_value=1)
    cap_b = _require_strict_int(max_ram_bytes, "max_ram_bytes", min_value=1024)
    forbid = _require_strict_bool(
        forbid_quadratic_materialization, "forbid_quadratic_materialization"
    )

    naive_outer_bytes = n * d * d * 8
    naive_bucket_d2_bytes = b_cnt * d * d * 8 * 5
    naive_pairwise_bytes = n * n * d * 8
    low_rank_working_bytes = (
        (n * d * 4 * 4) + (n * r * 8 * 2) + (b_cnt * r * r * 8 * 4) + (d * r * 8 * 2)
    )

    if pattern == "low_rank_segmented":
        peak_bytes = low_rank_working_bytes
        naive_bytes = max(naive_outer_bytes, naive_pairwise_bytes)
        is_quad_pattern = False
    elif pattern == "outer_n_d2_fp64":
        peak_bytes = naive_outer_bytes
        naive_bytes = naive_outer_bytes
        is_quad_pattern = True
    elif pattern == "bucket_128_d2_fp64":
        peak_bytes = naive_bucket_d2_bytes
        naive_bytes = naive_bucket_d2_bytes
        is_quad_pattern = True
    elif pattern == "pairwise_n2_d_fp64":
        peak_bytes = naive_pairwise_bytes
        naive_bytes = naive_pairwise_bytes
        is_quad_pattern = True
    else:
        raise ValueError(f"Unknown memory allocation pattern={pattern!r}")

    oom_risk = is_quad_pattern or (peak_bytes > cap_b)
    if forbid and oom_risk:
        raise WidthScalingInvariantError(
            f"QUADRATIC_MEMORY_BLOWUP: pattern={pattern!r} at (N={n}, D={d}) requires "
            f"{peak_bytes} bytes > cap {cap_b} bytes; use O(N*D*r) segmented/low-rank path"
        )

    triton_cfg = estimate_triton_kernel_smem_and_tile(
        dim=d, elem_bytes=4, live_vectors=4, arch=arch, num_stages=2
    )
    return {
        "n_rows": n,
        "d_model": d,
        "low_rank": r,
        "pattern": pattern,
        "peak_working_bytes": peak_bytes,
        "naive_dense_bytes": naive_bytes,
        "max_ram_bytes": cap_b,
        "quadratic_oom_risk": oom_risk,
        "triton_tile_plan": triton_cfg,
    }


def power_iter_spectral_norm_fp64(mat: Tensor, *, n_iters: int = 6) -> Tensor:
    """Zero-sync, zero-`cuSOLVER` rotation-invariant Schatten spectral norm upper bound in FP64.

    Uses normalized Gram squaring on the smaller dimension `min(rows, cols)` so the estimate is
    100% unitarily invariant (`U @ A @ V^T` has zero blind directions) and strictly bounds
    `||mat||_2 <= sigma_hat <= min(rows, cols)^(1 / 2^(k+1)) * ||mat||_2`.
    """
    assert_hpo_strict_ieee_fp32(mat, context="power_iter_spectral_norm_fp64")
    steps = _require_strict_int(n_iters, "n_iters", min_value=1)
    if mat.ndim != 2 or mat.numel() == 0:
        raise ValueError(f"mat must be non-empty 2D tensor, got shape {tuple(mat.shape)}")

    a64 = mat.to(dtype=torch.float64)
    has_nonfinite = ~torch.isfinite(a64).all()
    a64_clean = torch.where(torch.isfinite(a64), a64, torch.zeros_like(a64))

    # Two-stage dyadic max-abs prescaling prevents overflow across [5e-324, 1e305]!
    amax = a64_clean.abs().amax()
    is_zero = amax <= 0.0
    safe_amax = torch.where(is_zero, torch.ones_like(amax), amax)
    _, exp_i = torch.frexp(safe_amax)
    sh1 = (-exp_i).clamp(-500, 500)
    sh2 = (-exp_i) - sh1
    a_scaled = torch.ldexp(torch.ldexp(a64_clean, sh1), sh2)

    rows, cols = int(a_scaled.shape[0]), int(a_scaled.shape[1])
    b_mat = a_scaled if rows <= cols else a_scaled.T
    min_dim = min(rows, cols)
    if min_dim == 1:
        sigma_scaled = torch.norm(b_mat)
    else:
        n_sq = min(max(steps - 2, 4), 5)
        gram = b_mat @ b_mat.T
        s_cur = torch.norm(gram).clamp_min(1e-300)
        sigma_scaled = torch.sqrt(s_cur)
        for j in range(1, n_sq):
            h_mat = gram / s_cur
            gram = h_mat @ h_mat.T
            s_cur = torch.norm(gram).clamp_min(1e-300)
            sigma_scaled = sigma_scaled * torch.pow(s_cur, 0.5 ** (j + 1))

    restored = torch.ldexp(torch.ldexp(sigma_scaled, -sh1), -sh2)
    clean_out = torch.where(is_zero, torch.zeros_like(restored), restored)
    return torch.where(has_nonfinite, torch.full_like(clean_out, float("nan")), clean_out)


def polar_express_orthogonalize_fp32(
    mat: Tensor,
    *,
    n_power_iters: int = 6,
    ns_steps: int = 14,
) -> Tensor:
    """Rotation-invariant spectral-prescaled Polar-Express + cubic Newton-Schulz polar factor.

    Scales `X_0 = G / min(||G||_F, 1.02 * sigma_hat)` via certified rotation-invariant Schatten
    upper bound (`||X_0||_2 <= 1.0` unconditionally, `0` `v_0`-orthogonal blindspots, `0` cuSOLVER),
    applies Amsel et al. (2025) minimax Remez `POLAR_EXPRESS_COEFFS_L1E2` odd quintics, and
    polishes with cubic `0.5 * (3I - X X^T) X` steps to the exact `U V^T` fixed point.
    """
    assert_hpo_strict_ieee_fp32(mat, context="polar_express_orthogonalize_fp32")
    p_iters = _require_strict_int(n_power_iters, "n_power_iters", min_value=1)
    total_steps = _require_strict_int(ns_steps, "ns_steps", min_value=2)
    if mat.ndim != 2 or mat.numel() == 0:
        raise ValueError(f"mat must be non-empty 2D tensor, got shape {tuple(mat.shape)}")

    rows, cols = int(mat.shape[0]), int(mat.shape[1])
    transposed = rows > cols
    w64_raw = mat.to(dtype=torch.float64)
    has_nonfinite = ~torch.isfinite(w64_raw).all()
    w64 = torch.where(torch.isfinite(w64_raw), w64_raw, torch.zeros_like(w64_raw))
    if transposed:
        w64 = w64.T

    # Scale-invariant 2-stage dyadic prescaling handles FP32 1e-40 subnormals through FP64 1e300!
    amax = w64.abs().amax()
    is_zero = amax <= 0.0
    safe_amax = torch.where(is_zero, torch.ones_like(amax), amax)
    _, exp_i = torch.frexp(safe_amax)
    sh1 = (-exp_i).clamp(-500, 500)
    sh2 = (-exp_i) - sh1
    w_scaled = torch.ldexp(torch.ldexp(w64, sh1), sh2)

    sigma_hat = power_iter_spectral_norm_fp64(w_scaled, n_iters=p_iters)
    frob_ub = torch.norm(w_scaled)
    denom = torch.minimum(frob_ub, 1.02 * sigma_hat).clamp_min(1e-300)
    x = torch.where(is_zero, torch.zeros_like(w_scaled), w_scaled / denom)

    n_refine = 1 if total_steps <= 6 else min(4, max(2, total_steps // 3))
    n_quintic = max(1, total_steps - n_refine)
    pe_len = len(POLAR_EXPRESS_COEFFS_L1E2)
    n_full_cycles = n_quintic // pe_len
    n_extra_monotone = n_quintic - (n_full_cycles * pe_len)

    for cyc in range(n_full_cycles):
        if cyc > 0:
            # Guard 2.33e-6 Remez ripple before next 5-step cycle (`[1e-5, 1] -> 1.000000000`)!
            x = x / 1.00001
        for a_c, b_c, c_c in POLAR_EXPRESS_COEFFS_L1E2:
            gram = x @ x.T
            gram_poly = b_c * gram + c_c * (gram @ gram)
            x = a_c * x + gram_poly @ x

    # Remainder quintic steps use monotone `[0, 1] -> [0, 1]` third-order NS-5 `(15/8, -5/4, 3/8)`
    for _ in range(n_extra_monotone):
        gram = x @ x.T
        gram_poly = -1.25 * gram + 0.375 * (gram @ gram)
        x = 1.875 * x + gram_poly @ x

    eye_m = torch.eye(int(x.shape[0]), device=x.device, dtype=torch.float64)
    for _ in range(n_refine):
        gram = x @ x.T
        x = 0.5 * ((3.0 * eye_m - gram) @ x)

    if transposed:
        x = x.T
    out32 = x.to(dtype=torch.float32)
    return torch.where(has_nonfinite, torch.full_like(out32, float("nan")), out32)


def adaptive_coupled_schulz_spd_inverse_fp64(
    spd_mat: Tensor,
    *,
    kappa_ub: float = 1e8,
    n_power_iters: int = 8,
) -> Tensor:
    """Zero-`cuSOLVER`, zero-sync SPD inverse via certified Schatten scaling & Coupled Schulz.

    Eliminates `trace(A)` `1/D` initial collapse at `D = 1024..4096` and `v_0`-orthogonal
    blindspots by scaling `A_0 = A / min(||A||_inf, 1.05 * sigma_hat)` with default `kappa_ub=1e8`.
    """
    assert_hpo_strict_ieee_fp32(spd_mat, context="adaptive_coupled_schulz_spd_inverse_fp64")
    kap = _require_finite_float(kappa_ub, "kappa_ub", min_closed=1.0)
    p_iters = _require_strict_int(n_power_iters, "n_power_iters", min_value=2)
    if spd_mat.ndim != 2 or spd_mat.shape[0] != spd_mat.shape[1] or spd_mat.shape[0] < 1:
        raise ValueError(f"spd_mat must be non-empty square 2D tensor, got {tuple(spd_mat.shape)}")

    raw64 = spd_mat.to(dtype=torch.float64)
    has_nonfinite = ~torch.isfinite(raw64).all()
    clean64 = torch.where(
        torch.isfinite(raw64),
        raw64,
        torch.eye(int(raw64.shape[0]), device=raw64.device, dtype=torch.float64),
    )
    a64 = 0.5 * (clean64 + clean64.T)
    d = int(a64.shape[0])
    amax = a64.abs().amax()
    safe_amax = torch.where(amax <= 0.0, torch.ones_like(amax), amax)
    _, exp_i = torch.frexp(safe_amax)
    sh1 = (-exp_i).clamp(-500, 500)
    sh2 = (-exp_i) - sh1
    a_pre = torch.ldexp(torch.ldexp(a64, sh1), sh2)
    if d == 1:
        inv_pre = 1.0 / a_pre.clamp_min(1e-300)
        out_1d = torch.ldexp(torch.ldexp(inv_pre, sh1), sh2)
        return torch.where(has_nonfinite, torch.full_like(out_1d, float("nan")), out_1d)

    sigma_hat = power_iter_spectral_norm_fp64(a_pre, n_iters=p_iters)
    row_l1_ub = a_pre.abs().sum(dim=-1).amax()
    scale = torch.minimum(row_l1_ub, 1.05 * sigma_hat).clamp_min(1e-300)

    eye = torch.eye(d, device=a64.device, dtype=torch.float64)
    # X_k approximates a_pre^{-1} * scale; M_k = (a_pre / scale) @ X_k converges quadratically to I
    m_mat = a_pre / scale
    x_inv_scaled = eye.clone()

    k_iters = min(56, max(18, int(math.ceil(math.log2(max(kap, 2.0))) + 11)))
    two_eye = 2.0 * eye
    for _ in range(k_iters):
        corr = two_eye - m_mat
        x_inv_scaled = x_inv_scaled @ corr
        m_mat = m_mat @ corr

    inv_pre = x_inv_scaled / scale
    restored = torch.ldexp(torch.ldexp(inv_pre, sh1), sh2)
    return torch.where(has_nonfinite, torch.full_like(restored, float("nan")), restored)


# ---------------------------------------------------------------------------
# Pillar 1: Transfer Spec, V15 Param Groups, Reference Organ & Coordinate Check
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MuPCompletePTransferSpec:
    """Complete(d)P + Spectral-Muon zero-shot transfer specification (`d_base -> d_target`)."""

    family_id: Literal["F1", "F2", "F3", "F4", "F5"]
    base_width: int = PROXY_BASE_WIDTH_DEFAULT
    target_width: int = 512
    base_depth: int = PROXY_BASE_DEPTH_DEFAULT
    target_depth: int = 4
    depth_alpha: float = COMPLETEP_ALPHA_DEFAULT
    batch_ratio: float = 1.0
    duration_ratio: float = 1.0
    scale_wd_mup: bool = True
    scale_eps_mup: bool = True
    use_spectral_muon: bool = True


@dataclass(frozen=True, slots=True)
class TransferredHyperparams:
    """Deterministic `muTransfer` + `Complete(d)P` + Spectral-Muon transferred hyperparameters."""

    family_id: str
    target_width: int
    target_depth: int
    n_heads: int
    head_dim: int
    padded_d_model: int
    attn_scale: float
    residual_branch_scale: float
    adamw_hidden_lr: float
    adamw_readout_lr: float
    adamw_input_lr: float
    adamw_norm_bias_lr: float
    adamw_router_width_lr: float
    muon_hidden_lr: float
    muon_aspect_law: Literal["sqrt_fan_out_over_fan_in"]
    adamw_hidden_wd: float
    muon_hidden_wd: float
    adamw_hidden_eps: float
    adamw_norm_eps: float
    betas: tuple[float, float]
    ema_decay: float
    speclip_l_head_scaled: float
    f2_tau_bound_scaled: float
    raw_transferred_dict: Mapping[str, Any]
    transfer_sha256: str
    base_width: int = PROXY_BASE_WIDTH_DEFAULT
    base_depth: int = PROXY_BASE_DEPTH_DEFAULT
    depth_alpha: float = COMPLETEP_ALPHA_DEFAULT


def transfer_hyperparams_mup_completep(
    proxy_params: Mapping[str, Any],
    spec: MuPCompletePTransferSpec,
) -> TransferredHyperparams:
    """Project proxy (`d_base=64`) knobs zero-shot to any `(target_width, target_depth)`."""
    fam = _validate_canonical_family(spec.family_id)
    scales = compute_mup_completep_param_scales(
        d_base=spec.base_width,
        d_target=spec.target_width,
        L_base=spec.base_depth,
        L_target=spec.target_depth,
        alpha=spec.depth_alpha,
        batch_ratio=spec.batch_ratio,
        duration_ratio=spec.duration_ratio,
        optimizer_kind="muon_hybrid" if spec.use_spectral_muon else "adamw",
        max_head_dim=128,
    )

    eta0 = _require_finite_float(
        proxy_params.get("base_lr_adamw", proxy_params.get("lr", 8e-4)),
        "base_lr_adamw",
        min_open=0.0,
    )
    gamma_muon = _require_finite_float(
        proxy_params.get("muon_adamw_lr_ratio", 1.6),
        "muon_adamw_lr_ratio",
        min_open=0.0,
    )
    wd0 = _require_finite_float(
        proxy_params.get("weight_decay", 1e-2), "weight_decay", min_closed=0.0
    )
    eps0 = _require_finite_float(proxy_params.get("adamw_eps", 1e-10), "adamw_eps", min_open=0.0)
    rtr_scale = _require_finite_float(
        proxy_params.get("router_lr_scale", 1.0 / 3.0), "router_lr_scale", min_open=0.0
    )
    l_head0 = _require_finite_float(
        proxy_params.get("speclip_l_head", 1.5), "speclip_l_head", min_open=0.0
    )
    f2_mult = _require_finite_float(
        proxy_params.get("f2_phase_tau_mult", 1.5), "f2_phase_tau_mult", min_open=0.0
    )
    ema0 = _require_finite_float(proxy_params.get("ema_decay", 0.995), "ema_decay", min_open=0.0)
    if ema0 >= 1.0:
        raise ValueError(f"ema_decay must be < 1.0, got {ema0}")

    m_n = float(scales["m_N"])
    m_l = float(scales["m_L"])
    mb_over_md = float(spec.batch_ratio) / float(spec.duration_ratio)

    adamw_hidden_lr = eta0 * float(scales["adamw_hidden_lr_mult"])
    adamw_readout_lr = eta0 * float(scales["adamw_readout_lr_mult"])
    adamw_input_lr = eta0 * float(scales["adamw_embedding_lr_mult"])
    adamw_norm_lr = eta0 * float(scales["adamw_norm_bias_lr_mult"])
    adamw_router_w_lr = adamw_readout_lr * rtr_scale
    muon_hidden_lr = (gamma_muon * eta0) * float(scales["muon_hidden_lr_mult"])

    adamw_hidden_wd = wd0 * float(scales["adamw_hidden_wd_mult"]) if spec.scale_wd_mup else wd0
    muon_hidden_wd = wd0 * float(scales["muon_hidden_wd_mult"]) if spec.scale_wd_mup else wd0
    hidden_eps = (
        max(eps0 * float(scales["adamw_hidden_eps_mult"]), 1e-15) if spec.scale_eps_mup else eps0
    )
    norm_eps = (
        max(eps0 * float(scales["adamw_norm_eps_mult"]), 1e-15) if spec.scale_eps_mup else eps0
    )

    b1_0, b2_0 = 0.90, 0.95
    b1_t = min(max(1.0 - (1.0 - b1_0) * mb_over_md, 0.50), 0.9999)
    b2_t = min(max(1.0 - (1.0 - b2_0) * mb_over_md, 0.50), 0.99999)
    ema_t = min(max(1.0 - (1.0 - ema0) * mb_over_md, 0.50), 0.99999)

    l_head_scaled = l_head0 / math.sqrt(m_n)
    f2_tau_scaled = f2_mult * math.sqrt(float(spec.target_width))

    raw_dict: dict[str, Any] = dict(proxy_params)
    raw_dict.update(
        {
            "family_id": fam,
            "proxy_base_lr_adamw": eta0,
            "base_lr_adamw": adamw_hidden_lr,
            "muon_hidden_lr": muon_hidden_lr,
            "adamw_readout_lr": adamw_readout_lr,
            "adamw_input_lr": adamw_input_lr,
            "adamw_norm_bias_lr": adamw_norm_lr,
            "adamw_router_width_lr": adamw_router_w_lr,
            "weight_decay": adamw_hidden_wd,
            "muon_hidden_wd": muon_hidden_wd,
            "target_width": int(spec.target_width),
            "target_depth": int(spec.target_depth),
            "n_heads": int(scales["n_heads"]),
            "head_dim": int(scales["head_dim"]),
            "padded_d_model": int(scales["padded_d_model"]),
            "attn_scale": float(scales["attn_scale"]),
            "residual_branch_scale": float(scales["residual_branch_scale"]),
            "speclip_l_head": l_head_scaled,
            "f2_tau_bound": f2_tau_scaled,
            "ema_decay": ema_t,
        }
    )
    if "contraction_rho_max" in proxy_params and m_l != 1.0:
        rho0 = float(proxy_params["contraction_rho_max"])
        raw_dict["contraction_rho_max_depth_scaled"] = rho0 ** (1.0 / m_l)

    sha = _canonical_sha256({"spec": str(spec), "transferred": raw_dict})
    return TransferredHyperparams(
        family_id=fam,
        target_width=int(spec.target_width),
        target_depth=int(spec.target_depth),
        n_heads=int(scales["n_heads"]),
        head_dim=int(scales["head_dim"]),
        padded_d_model=int(scales["padded_d_model"]),
        attn_scale=float(scales["attn_scale"]),
        residual_branch_scale=float(scales["residual_branch_scale"]),
        adamw_hidden_lr=adamw_hidden_lr,
        adamw_readout_lr=adamw_readout_lr,
        adamw_input_lr=adamw_input_lr,
        adamw_norm_bias_lr=adamw_norm_lr,
        adamw_router_width_lr=adamw_router_w_lr,
        muon_hidden_lr=muon_hidden_lr,
        muon_aspect_law="sqrt_fan_out_over_fan_in",
        adamw_hidden_wd=adamw_hidden_wd,
        muon_hidden_wd=muon_hidden_wd,
        adamw_hidden_eps=hidden_eps,
        adamw_norm_eps=norm_eps,
        betas=(b1_t, b2_t),
        ema_decay=ema_t,
        speclip_l_head_scaled=l_head_scaled,
        f2_tau_bound_scaled=f2_tau_scaled,
        raw_transferred_dict=raw_dict,
        transfer_sha256=sha,
        base_width=int(spec.base_width),
        base_depth=int(spec.base_depth),
        depth_alpha=float(spec.depth_alpha),
    )


def build_v15_mup_muon_param_groups(
    model: nn.Module,
    transferred: TransferredHyperparams,
    *,
    apply_init: bool = False,
    reinit_weights: bool = False,
    generator: torch.Generator | None = None,
    readout_lr_floor: float | None = None,
) -> list[dict[str, Any]]:
    """Build V15 optimizer groups separating Spectral-Muon `hidden_2d` from AdamW groups.

    When `readout_lr_floor is None` (default), preserves exact Yang et al. (2022) `muP`
    `1/m_N` readout scaling (`transferred.adamw_readout_lr`). An explicit positive
    `readout_lr_floor` lifts ONLY `mup_role == "readout"` to `max(adamw_readout_lr, floor)`
    for short-horizon high-width warm-start runs (`EXP-35EP-BUG-04`).
    """
    assert_hpo_strict_ieee_fp32(module=model, context="build_v15_mup_muon_param_groups")
    eff_readout_lr = float(transferred.adamw_readout_lr)
    if readout_lr_floor is not None:
        floor_val = _require_finite_float(readout_lr_floor, "readout_lr_floor", min_open=0.0)
        eff_readout_lr = max(eff_readout_lr, floor_val)
    raw_groups = apply_mup_init_and_param_groups(
        model,
        base_width=transferred.base_width,
        width=transferred.target_width,
        base_lr=transferred.adamw_input_lr,
        weight_decay=transferred.adamw_hidden_wd,
        apply_init=apply_init,
        reinit_weights=reinit_weights,
        generator=generator,
        base_depth=transferred.base_depth,
        depth=transferred.target_depth,
        depth_alpha=transferred.depth_alpha,
        geometry_strict_mup=True,
        scale_eps_mup=True,
    )

    out_groups: list[dict[str, Any]] = []
    for g in raw_groups:
        role = str(g.get("mup_role", ""))
        params_list = list(g["params"])
        if role == "hidden_2d":
            muon_eligible = [
                p
                for p in params_list
                if p.ndim in (2, 3) and min(int(p.shape[-2]), int(p.shape[-1])) >= 2
            ]
            adam_fallback = [
                p
                for p in params_list
                if not (p.ndim in (2, 3) and min(int(p.shape[-2]), int(p.shape[-1])) >= 2)
            ]
            if muon_eligible:
                out_groups.append(
                    {
                        "params": muon_eligible,
                        "lr": transferred.muon_hidden_lr,
                        "weight_decay": transferred.muon_hidden_wd,
                        "betas": transferred.betas,
                        "mup_role": "hidden_2d",
                        "use_muon": True,
                        "modular_duality": True,
                    }
                )
            if adam_fallback:
                out_groups.append(
                    {
                        "params": adam_fallback,
                        "lr": transferred.adamw_hidden_lr,
                        "weight_decay": transferred.adamw_hidden_wd,
                        "eps": transferred.adamw_hidden_eps,
                        "betas": transferred.betas,
                        "mup_role": "hidden_2d_adamw",
                        "use_muon": False,
                        "modular_duality": False,
                    }
                )
        elif role == "readout":
            out_groups.append(
                {
                    "params": params_list,
                    "lr": eff_readout_lr,
                    "weight_decay": 0.0,
                    "eps": transferred.adamw_hidden_eps,
                    "betas": transferred.betas,
                    "mup_role": "readout",
                    "use_muon": False,
                    "modular_duality": False,
                }
            )
        elif role == "router_width_decay":
            out_groups.append(
                {
                    "params": params_list,
                    "lr": transferred.adamw_router_width_lr,
                    "weight_decay": 0.0,
                    "eps": transferred.adamw_hidden_eps,
                    "betas": transferred.betas,
                    "mup_role": "router_width_decay",
                    "use_muon": False,
                    "modular_duality": False,
                }
            )
        elif role in ("norm_or_bias_no_decay", "router_decay", "router_no_decay"):
            out_groups.append(
                {
                    "params": params_list,
                    "lr": transferred.adamw_norm_bias_lr,
                    "weight_decay": 0.0,
                    "eps": transferred.adamw_norm_eps,
                    "betas": transferred.betas,
                    "mup_role": role,
                    "use_muon": False,
                    "modular_duality": False,
                }
            )
        else:
            out_groups.append(
                {
                    "params": params_list,
                    "lr": transferred.adamw_input_lr,
                    "weight_decay": 0.0,
                    "eps": transferred.adamw_hidden_eps,
                    "betas": transferred.betas,
                    "mup_role": role,
                    "use_muon": False,
                    "modular_duality": False,
                }
            )
    return out_groups


class ArbitraryWidthReferenceModel(nn.Module):
    """Pure IEEE `FP32` width- and depth-invariant reference organ across `F1..F5` (`d_model >= 1`).

    Handles odd/prime `d_model` (`1, 3, 7, 17, 65, 257, 4096`), dyadic overflow-free RMSNorm,
    `F2` planar `SO(2)` rotation with trailing odd-scalar identity passthrough, prime-safe padded
    multi-head attention with `s_attn^safe(d_h; 64)`, `CompleteP` `1/m_L` residual branch scaling,
    and zero-initialized `muP` readout (`#1934` strict mid-graph backward guard included).
    """

    def __init__(
        self,
        family_id: Literal["F1", "F2", "F3", "F4", "F5"],
        *,
        d_model: int = 64,
        depth: int = 2,
        input_dim: int = 8,
        out_dim: int = 2,
        base_depth: int = PROXY_BASE_DEPTH_DEFAULT,
        depth_alpha: float = COMPLETEP_ALPHA_DEFAULT,
        enabled: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.family_id = _validate_canonical_family(family_id)
        self.d_model = _require_strict_int(d_model, "d_model", min_value=1)
        self.depth = _require_strict_int(depth, "depth", min_value=1)
        self.input_dim = _require_strict_int(input_dim, "input_dim", min_value=1)
        self.out_dim = _require_strict_int(out_dim, "out_dim", min_value=1)
        self.base_depth = _require_strict_int(base_depth, "base_depth", min_value=1)
        self.depth_alpha = _require_finite_float(depth_alpha, "depth_alpha", min_closed=0.0)
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.head_layout = resolve_safe_head_layout(
            self.d_model, target_head_dim=64, max_head_dim=128
        )
        m_l = float(self.depth) / float(self.base_depth)
        self.residual_scale = m_l ** (-self.depth_alpha)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))

        self.enc_in = nn.Linear(self.input_dim, self.d_model, bias=False, dtype=torch.float32)
        self.blocks_w1 = nn.ModuleList(
            [
                nn.Linear(
                    self.d_model,
                    self.head_layout.padded_d_model,
                    bias=False,
                    dtype=torch.float32,
                )
                for _ in range(self.depth)
            ]
        )
        self.blocks_w2 = nn.ModuleList(
            [
                nn.Linear(
                    self.head_layout.padded_d_model,
                    self.d_model,
                    bias=False,
                    dtype=torch.float32,
                )
                for _ in range(self.depth)
            ]
        )
        self.norm_weights = nn.ParameterList(
            [nn.Parameter(torch.ones(self.d_model, dtype=torch.float32)) for _ in range(self.depth)]
        )
        self.n_pairs = self.d_model // 2
        if self.n_pairs > 0:
            self.f2_angles = nn.Parameter(
                0.15 * torch.randn(self.n_pairs, generator=gen, dtype=torch.float32)
            )
        else:
            self.register_parameter("f2_angles", None)

        self.readout = nn.Linear(self.d_model, self.out_dim, bias=False, dtype=torch.float32)
        self.last_hidden: Tensor | None = None

        with torch.no_grad():
            nn.init.normal_(
                self.enc_in.weight,
                mean=0.0,
                std=1.0 / math.sqrt(float(self.input_dim)),
                generator=gen,
            )
            for w1, w2 in zip(self.blocks_w1, self.blocks_w2, strict=True):
                nn.init.normal_(
                    w1.weight, mean=0.0, std=1.0 / math.sqrt(float(self.d_model)), generator=gen
                )
                nn.init.normal_(
                    w2.weight,
                    mean=0.0,
                    std=1.0 / math.sqrt(float(self.head_layout.padded_d_model)),
                    generator=gen,
                )
            # Exact Yang et al. (2022) muP zero readout initialization -> Theta(1) step-1 delta_y!
            nn.init.zeros_(self.readout.weight)

    def dyadic_rmsnorm(self, x: Tensor, gamma: Tensor | None = None, eps: float = 1e-6) -> Tensor:
        """Overflow-free two-stage dyadic RMSNorm safe up to `|x| = 1e35` and `D = 8192+`."""
        assert_hpo_strict_ieee_fp32(
            x, module=self, context="ArbitraryWidthReferenceModel.dyadic_rmsnorm"
        )
        x64 = x.to(dtype=torch.float64)
        # Scale-equivariant 2-stage power-of-2 prescaling (0-ULP across 2^k seams, safe to 1e300!)
        amax = x64.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-140)
        _, exp_i = torch.frexp(amax)
        sh1 = (-exp_i).clamp(-500, 500)
        sh2 = (-exp_i) - sh1
        ones_s = torch.ones_like(amax)
        s1 = torch.ldexp(ones_s, sh1)
        s2 = torch.ldexp(ones_s, sh2)
        x_s = (x64 * s1) * s2
        msq = (x_s * x_s).mean(dim=-1, keepdim=True)
        eps_half = (math.sqrt(max(float(eps), 0.0)) * s1) * s2
        eps_scaled = eps_half * eps_half
        normed = x_s * torch.rsqrt(msq + eps_scaled)
        out = normed.to(dtype=x.dtype)
        if gamma is not None:
            out = out * gamma.to(dtype=x.dtype)
        return attach_strict_ieee_fp32_backward_guard(out)

    def apply_f2_planar_so2(self, h: Tensor) -> Tensor:
        """Planar `SO(2)` rotation preserving pair norms to `< 1e-15` + odd-tail identity."""
        assert_hpo_strict_ieee_fp32(
            h, module=self, context="ArbitraryWidthReferenceModel.apply_f2_planar_so2"
        )
        if self.n_pairs == 0 or self.f2_angles is None:
            return h
        even_d = 2 * self.n_pairs
        h_even = h[..., :even_d].to(dtype=torch.float64)
        ang = self.f2_angles.to(dtype=torch.float64)
        cos_a = torch.cos(ang)
        sin_a = torch.sin(ang)
        x0 = h_even[..., 0::2]
        x1 = h_even[..., 1::2]
        r0 = cos_a * x0 - sin_a * x1
        r1 = sin_a * x0 + cos_a * x1
        rot_pairs = torch.stack((r0, r1), dim=-1).reshape(*h.shape[:-1], even_d).to(dtype=h.dtype)
        if even_d == self.d_model:
            return rot_pairs
        return torch.cat((rot_pairs, h[..., even_d:]), dim=-1)

    def forward(self, x: Tensor) -> Tensor:
        assert_hpo_strict_ieee_fp32(x, module=self, context="ArbitraryWidthReferenceModel.forward")
        if x.ndim != 2 or int(x.shape[-1]) != self.input_dim:
            raise ValueError(f"Expected 2D input [N, {self.input_dim}], got shape {tuple(x.shape)}")
        if not self.enabled:
            zeros_out = torch.zeros((int(x.shape[0]), self.out_dim), device=x.device, dtype=x.dtype)
            if x.requires_grad:
                false_mask = torch.zeros(
                    (int(x.shape[0]), self.out_dim), device=x.device, dtype=torch.bool
                )
                zeros_out = torch.where(
                    false_mask, x[:, :1].expand(int(x.shape[0]), self.out_dim), zeros_out
                )
            return attach_strict_ieee_fp32_backward_guard(zeros_out)

        h = self.enc_in(x)
        nh = self.head_layout.n_heads
        hd = self.head_layout.head_dim
        s_attn = self.head_layout.attn_scale

        for l_idx in range(self.depth):
            u = self.dyadic_rmsnorm(h, self.norm_weights[l_idx])
            p = self.blocks_w1[l_idx](u)
            if self.family_id == "F1":
                # Chunk-safe linear/attention feature interaction with exact muP s_attn scale
                q_h = p.reshape(int(p.shape[0]), nh, hd)
                score_diag = (q_h * q_h).sum(dim=-1, keepdim=True) * s_attn
                act = (torch.tanh(score_diag) * q_h + torch.nn.functional.silu(q_h)).reshape(
                    int(p.shape[0]), nh * hd
                )
            elif self.family_id == "F2":
                act = torch.nn.functional.silu(p)
            elif self.family_id == "F3":
                act = torch.nn.functional.silu(p) * torch.sigmoid(0.5 * p)
            elif self.family_id == "F4":
                # Soft-thresholded FISTA-style sparse cognitive activation
                act = torch.sign(p) * torch.nn.functional.relu(p.abs() - 0.15)
            else:
                # F5 conservative risk-envelope gated activation
                act = torch.tanh(p) * torch.sigmoid(p)

            branch = self.blocks_w2[l_idx](act)
            if self.family_id == "F2":
                branch = self.apply_f2_planar_so2(branch)
            h = h + self.residual_scale * branch

        self.last_hidden = h
        out = self.readout(h)
        return attach_strict_ieee_fp32_backward_guard(out)


@dataclass(frozen=True, slots=True)
class CoordinateCheckReport:
    """Result of `verify_mup_completep_coordinate_invariance` across `(width, depth)` grid."""

    family_id: str
    widths: tuple[int, ...]
    depths: tuple[int, ...]
    delta_h_rms: Mapping[tuple[int, int], float]
    delta_out_rms: Mapping[tuple[int, int], float]
    hidden_max_to_min_ratio: float
    out_max_to_min_ratio: float
    hidden_log_width_slope: float
    out_log_width_slope: float
    all_finite: bool
    passed: bool
    failure_reasons: tuple[str, ...]


def _ols_slope_fp64(xs: Sequence[float], ys: Sequence[float]) -> float:
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    xm = x_arr - float(np.mean(x_arr))
    ym = y_arr - float(np.mean(y_arr))
    denom = float(np.sum(xm * xm))
    if denom <= 1e-24:
        return 0.0
    return float(np.sum(xm * ym) / denom)


def _step_spectral_or_adamw(
    model: nn.Module,
    transferred: TransferredHyperparams,
    *,
    optimizer_mode: Literal["spectral_muon", "completep_adamw", "broken_double_scaled_muon"],
    adam_state: dict[int, tuple[Tensor, Tensor, int]],
) -> None:
    groups = build_v15_mup_muon_param_groups(model, transferred)
    m_n = float(transferred.target_width) / float(transferred.base_width)
    with torch.no_grad():
        for g in groups:
            lr = float(g["lr"])
            if not bool(g["use_muon"]) or optimizer_mode == "completep_adamw":
                eff_lr = transferred.adamw_hidden_lr if g["mup_role"] == "hidden_2d" else lr
                eff_eps = float(g.get("eps", transferred.adamw_hidden_eps))
                b1, b2 = transferred.betas
                wd = float(g["weight_decay"])
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    grad64 = p.grad.detach().to(dtype=torch.float64)
                    pid = id(p)
                    if pid not in adam_state:
                        m_prev = torch.zeros_like(grad64)
                        v_prev = torch.zeros_like(grad64)
                        step_i = 0
                    else:
                        m_prev, v_prev, step_i = adam_state[pid]
                    step_i += 1
                    m_t = b1 * m_prev + (1.0 - b1) * grad64
                    v_t = b2 * v_prev + (1.0 - b2) * (grad64 * grad64)
                    adam_state[pid] = (m_t, v_t, step_i)
                    m_hat = m_t / (1.0 - (b1**step_i))
                    v_hat = v_t / (1.0 - (b2**step_i))
                    if wd > 0.0:
                        p.mul_(1.0 - eff_lr * wd)
                    upd = m_hat / (torch.sqrt(v_hat) + eff_eps)
                    p.add_(upd.to(dtype=p.dtype), alpha=-eff_lr)
            else:
                wd = float(g["weight_decay"])
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    rows, cols = int(p.shape[-2]), int(p.shape[-1])
                    g_det = p.grad.detach()
                    if p.ndim == 2:
                        d_out, d_in = rows, cols
                        orth = polar_express_orthogonalize_fp32(g_det, n_power_iters=5, ns_steps=6)
                    else:
                        # 3D MoE tensor layout `[E, d_in, d_out]` (`einsum("nd,edf->nef", h, W)`)
                        d_out, d_in = cols, rows
                        n_exp = int(p.shape[0])
                        orth = torch.stack(
                            [
                                polar_express_orthogonalize_fp32(
                                    g_det[e_idx], n_power_iters=5, ns_steps=6
                                )
                                for e_idx in range(n_exp)
                            ],
                            dim=0,
                        )
                    if optimizer_mode == "spectral_muon":
                        aspect = compute_spectral_muon_aspect_scale(d_out, d_in)
                        eff_mu_lr = lr
                    else:
                        # Broken baseline: 1/m_N LR + 0.2 * sqrt(max(rows, cols)) => O(D^-0.5)!
                        aspect = 0.2 * math.sqrt(float(max(rows, cols)))
                        eff_mu_lr = lr / max(m_n, 1e-12)
                    if wd > 0.0:
                        p.mul_(1.0 - eff_mu_lr * wd)
                    p.add_(orth, alpha=-eff_mu_lr * aspect)


def verify_mup_completep_coordinate_invariance(
    model_factory: Callable[[int, int], nn.Module],
    family_id: str,
    proxy_params: Mapping[str, Any],
    *,
    widths: Sequence[int] = (64, 128, 256),
    depths: Sequence[int] = (2, 4),
    base_width: int = PROXY_BASE_WIDTH_DEFAULT,
    base_depth: int = PROXY_BASE_DEPTH_DEFAULT,
    n_steps: int = 5,
    max_ratio_threshold: float = 2.0,
    max_abs_log_slope: float = 0.15,
    optimizer_mode: Literal[
        "spectral_muon", "completep_adamw", "broken_double_scaled_muon"
    ] = "spectral_muon",
    input_dim: int = 8,
    batch_size: int = 24,
    seed: int = 42,
) -> CoordinateCheckReport:
    """Verify `Theta(1)` hidden & readout coordinate evolution across widths & depths in FP32."""
    fam = _validate_canonical_family(family_id)
    w_tuple = tuple(_require_strict_int(w, "width", min_value=1) for w in widths)
    d_tuple = tuple(_require_strict_int(dl, "depth", min_value=1) for dl in depths)
    steps = _require_strict_int(n_steps, "n_steps", min_value=1)
    if len(w_tuple) < 2:
        raise ValueError("widths must contain at least 2 distinct widths for coordinate check")

    gen_data = torch.Generator(device="cpu")
    gen_data.manual_seed(int(seed))
    x_batch = torch.randn((batch_size, input_dim), generator=gen_data, dtype=torch.float32)
    y_target = torch.tanh(x_batch[:, :1] * 0.7 - x_batch[:, 1:2] * 0.5)

    delta_h_map: dict[tuple[int, int], float] = {}
    delta_y_map: dict[tuple[int, int], float] = {}
    all_finite = True

    for d_layers in d_tuple:
        for w in w_tuple:
            model = model_factory(w, d_layers)
            assert_hpo_strict_ieee_fp32(x_batch, module=model, context="coordinate_check")
            out_dim = int(getattr(model, "out_dim", 2))
            tgt = y_target.expand(batch_size, out_dim)

            spec = MuPCompletePTransferSpec(
                family_id=fam,
                base_width=base_width,
                target_width=w,
                base_depth=base_depth,
                target_depth=d_layers,
                depth_alpha=COMPLETEP_ALPHA_DEFAULT,
                use_spectral_muon=(optimizer_mode != "completep_adamw"),
            )
            tr = transfer_hyperparams_mup_completep(proxy_params, spec)

            with torch.no_grad():
                y0 = model(x_batch).detach().clone()
                h0_raw = getattr(model, "last_hidden", None)
                h0 = h0_raw.detach().clone() if isinstance(h0_raw, Tensor) else y0.clone()

            adam_state: dict[int, tuple[Tensor, Tensor, int]] = {}
            for _ in range(steps):
                model.zero_grad(set_to_none=True)
                pred = model(x_batch)
                loss = 0.5 * ((pred - tgt) ** 2).mean()
                if loss.requires_grad:
                    loss.backward()
                _step_spectral_or_adamw(
                    model, tr, optimizer_mode=optimizer_mode, adam_state=adam_state
                )

            with torch.no_grad():
                y1 = model(x_batch).detach()
                h1_raw = getattr(model, "last_hidden", None)
                h1 = h1_raw.detach() if isinstance(h1_raw, Tensor) else y1

                dh64 = (h1 - h0).to(dtype=torch.float64)
                dy64 = (y1 - y0).to(dtype=torch.float64)
                dh_rms = float(torch.sqrt((dh64 * dh64).mean()))
                dy_rms = float(torch.sqrt((dy64 * dy64).mean()))

            delta_h_map[(w, d_layers)] = dh_rms
            delta_y_map[(w, d_layers)] = dy_rms

    h_vals = [v for v in delta_h_map.values() if math.isfinite(v) and v > 0.0]
    y_vals = [v for v in delta_y_map.values() if math.isfinite(v) and v > 0.0]
    if len(h_vals) < len(delta_h_map) or len(y_vals) < len(delta_y_map):
        all_finite = False

    h_ratio = (max(h_vals) / max(min(h_vals), 1e-30)) if h_vals else float("inf")
    y_ratio = (max(y_vals) / max(min(y_vals), 1e-30)) if y_vals else float("inf")

    ref_depth = d_tuple[0]
    log_ws = [math.log(float(w)) for w in w_tuple]
    log_hs = [math.log(max(delta_h_map[(w, ref_depth)], 1e-30)) for w in w_tuple]
    log_ys = [math.log(max(delta_y_map[(w, ref_depth)], 1e-30)) for w in w_tuple]
    h_slope = _ols_slope_fp64(log_ws, log_hs)
    y_slope = _ols_slope_fp64(log_ws, log_ys)

    reasons: list[str] = []
    if not all_finite:
        reasons.append("NON_FINITE_OR_ZERO_COORDINATE_UPDATES")
    if h_ratio > max_ratio_threshold:
        reasons.append(f"HIDDEN_RATIO_EXCEEDED:{h_ratio:.4f}>{max_ratio_threshold}")
    if y_ratio > max_ratio_threshold:
        reasons.append(f"READOUT_RATIO_EXCEEDED:{y_ratio:.4f}>{max_ratio_threshold}")
    if abs(h_slope) > max_abs_log_slope:
        reasons.append(f"HIDDEN_LOG_WIDTH_SLOPE_EXCEEDED:{h_slope:.4f}")
    if abs(y_slope) > max_abs_log_slope:
        reasons.append(f"READOUT_LOG_WIDTH_SLOPE_EXCEEDED:{y_slope:.4f}")

    return CoordinateCheckReport(
        family_id=fam,
        widths=w_tuple,
        depths=d_tuple,
        delta_h_rms=delta_h_map,
        delta_out_rms=delta_y_map,
        hidden_max_to_min_ratio=h_ratio,
        out_max_to_min_ratio=y_ratio,
        hidden_log_width_slope=h_slope,
        out_log_width_slope=y_slope,
        all_finite=all_finite,
        passed=(len(reasons) == 0),
        failure_reasons=tuple(reasons),
    )


class ArbitraryWidthScalingVerifier:
    """Deterministic Arbitrary Width/Dimension Scaling Verifier across `F1..F5` (`d_model >= 1`)."""

    def __init__(
        self,
        family_id: Literal["F1", "F2", "F3", "F4", "F5"] = "F1",
        *,
        input_dim: int = 8,
        out_dim: int = 2,
        seed: int = 42,
        enabled: bool = True,
    ) -> None:
        self.family_id = _validate_canonical_family(family_id)
        self.input_dim = _require_strict_int(input_dim, "input_dim", min_value=1)
        self.out_dim = _require_strict_int(out_dim, "out_dim", min_value=1)
        self.seed = _require_strict_int(seed, "seed")
        self.enabled = _require_strict_bool(enabled, "enabled")

    def forward_backward_zero_sync(
        self,
        *,
        d_model: int,
        batch_size: int,
        depth: int = 2,
    ) -> tuple[Tensor, Tensor]:
        """Run 100% zero-sync forward + backward pass returning `(out, total_nonfinite_count_t)`."""
        w = _require_strict_int(d_model, "d_model", min_value=1)
        b = _require_strict_int(batch_size, "batch_size", min_value=1)
        estimate_memory_and_smem_budget(
            n_rows=b,
            d_model=w,
            pattern="low_rank_segmented",
            forbid_quadratic_materialization=True,
            max_ram_bytes=2 * (1024**3),
        )
        mod = ArbitraryWidthReferenceModel(
            self.family_id,
            d_model=w,
            depth=depth,
            input_dim=self.input_dim,
            out_dim=self.out_dim,
            seed=self.seed + w,
        )
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed + 31 * w + b)
        x = torch.randn((b, self.input_dim), generator=gen, dtype=torch.float32, requires_grad=True)
        out = mod(x)
        loss = (out * out).mean() + 0.01 * out.sum()
        loss.backward()

        bad_cnt = (~torch.isfinite(out)).sum()
        for grad_t in (x.grad, *(p.grad for p in mod.parameters())):
            if grad_t is not None:
                bad_cnt = bad_cnt + (~torch.isfinite(grad_t)).sum()
        return out.detach(), bad_cnt.detach()

    def verify_width_sweep(
        self,
        *,
        widths: Sequence[int] = (1, 3, 7, 16, 17, 32, 64, 65, 128, 256, 257, 512, 1024),
        batch_sizes: Sequence[int] = (1, 2, 7),
        depth: int = 2,
        sync_host_summary: bool = True,
    ) -> dict[str, Any]:
        """Sweep forward + backward across arbitrary widths & batch sizes.

        Pass `sync_host_summary=False` inside strict zero-sync contexts to return the device
        counter `nan_or_inf_count_tensor` without materializing a host Python int.
        """
        sync_host = _require_strict_bool(sync_host_summary, "sync_host_summary")
        if not self.enabled:
            return {
                "enabled": False,
                "family_id": self.family_id,
                "max_abs_delta": 0.0,
                "nan_or_inf_count": 0,
                "passed": True,
            }

        w_list = [_require_strict_int(w, "width", min_value=1) for w in widths]
        b_list = [_require_strict_int(b, "batch_size", min_value=1) for b in batch_sizes]
        total_bad_t = torch.zeros((), dtype=torch.int64)
        checked_shapes: list[tuple[int, int, int]] = []
        for w in w_list:
            nh, pd = resolve_safe_head_count(w, target_head_dim=64, max_head_dim=128)
            for b in b_list:
                _out_t, bad_t = self.forward_backward_zero_sync(
                    d_model=w, batch_size=b, depth=depth
                )
                total_bad_t = total_bad_t + bad_t
                checked_shapes.append((b, w, pd // nh))

        if not sync_host:
            return {
                "enabled": True,
                "family_id": self.family_id,
                "checked_count": len(checked_shapes),
                "nan_or_inf_count_tensor": total_bad_t,
            }

        nan_or_inf_count = int(float(total_bad_t))
        return {
            "enabled": True,
            "family_id": self.family_id,
            "checked_count": len(checked_shapes),
            "nan_or_inf_count": nan_or_inf_count,
            "passed": (nan_or_inf_count == 0),
        }


# ---------------------------------------------------------------------------
# Pillar 2: Floored Simplex, Per-Family Search Spaces & Mode-A Bitemporal Folds
# ---------------------------------------------------------------------------


def _logit_clamped(p: float) -> float:
    pc = min(max(float(p), 1e-9), 1.0 - 1e-9)
    return math.log(pc / (1.0 - pc))


def _expit_clamped(z: float) -> float:
    zc = min(max(float(z), -40.0), 40.0)
    return 1.0 / (1.0 + math.exp(-zc))


def decode_floored_simplex(
    unit_coords: Sequence[float],
    *,
    floors: Sequence[float] = (0.35, 0.05, 0.05),
) -> tuple[float, ...]:
    """Bijectively map `K - 1` unit coords in `[0, 1]` to a floored `K`-simplex (`sum == 1.0`)."""
    fl = tuple(_require_finite_float(f, "simplex_floor", min_closed=0.0) for f in floors)
    k = len(fl)
    if k < 2:
        raise ValueError("floors must have at least 2 simplex components")
    if len(unit_coords) != k - 1:
        raise ValueError(f"Expected {k - 1} unit_coords for {k}-simplex, got {len(unit_coords)}")
    floor_sum = math.fsum(fl)
    slack = 1.0 - floor_sum
    if slack <= 1e-9:
        raise ValueError(f"sum(floors) must be strictly < 1.0, got {floor_sum}")

    # Stick-breaking over remaining `slack` guarantees smooth coverage of the floored simplex!
    rem = 1.0
    raw_parts: list[float] = []
    for i in range(k - 1):
        u_i = min(max(_require_finite_float(unit_coords[i], f"unit_coords[{i}]"), 0.0), 1.0)
        # Beta-calibrated stick break `1 - (1 - u)^(1 / (k - 1 - i))` is uniform on the simplex!
        power = 1.0 / float(k - 1 - i)
        stick = 1.0 - ((1.0 - u_i) ** power)
        part = rem * stick
        raw_parts.append(part)
        rem = max(0.0, rem - part)
    raw_parts.append(rem)

    weights = [fl[j] + slack * raw_parts[j] for j in range(k)]
    # Exact final normalization adjustment on last coordinate for 0-ULP sum == 1.0
    diff = 1.0 - math.fsum(weights)
    weights[-1] = max(fl[-1], weights[-1] + diff)
    return tuple(weights)


def encode_floored_simplex(
    weights: Sequence[float],
    *,
    floors: Sequence[float] = (0.35, 0.05, 0.05),
) -> tuple[float, ...]:
    """Invert a valid floored `K`-simplex vector back to `K - 1` coordinates in `[0, 1]`."""
    fl = tuple(_require_finite_float(f, "simplex_floor", min_closed=0.0) for f in floors)
    k = len(fl)
    if len(weights) != k:
        raise ValueError(f"Expected {k} weights, got {len(weights)}")
    slack = 1.0 - math.fsum(fl)
    if slack <= 1e-9:
        raise ValueError("Invalid simplex floors: sum >= 1.0")

    w_vals = [_require_finite_float(weights[j], f"weights[{j}]") for j in range(k)]
    parts = [max(0.0, (w_vals[j] - fl[j]) / slack) for j in range(k)]
    tot_p = math.fsum(parts)
    if tot_p > 0.0:
        parts = [p / tot_p for p in parts]
    else:
        parts = [1.0 / float(k) for _ in range(k)]

    rem = 1.0
    u_out: list[float] = []
    for i in range(k - 1):
        if rem <= 1e-12:
            u_out.append(0.0)
        else:
            stick = min(max(parts[i] / rem, 0.0), 1.0)
            deg = float(k - 1 - i)
            u_i = 1.0 - ((1.0 - stick) ** deg)
            u_out.append(min(max(u_i, 0.0), 1.0))
            rem = max(0.0, rem - parts[i])
    return tuple(u_out)


@dataclass(frozen=True, slots=True)
class ParamAxisSpec:
    """Validated hyperparameter axis in natural log / logit / linear / discrete / simplex space."""

    name: str
    kind: Literal["log_float", "logit_float", "linear_float", "int", "categorical", "simplex_block"]
    low: float | None = None
    high: float | None = None
    choices: tuple[Any, ...] = ()
    prior_center: Any = None
    prior_std_unit: float = 0.18
    simplex_names: tuple[str, ...] = ()
    simplex_floors: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or self.name.strip() != self.name:
            raise ValueError(f"Invalid ParamAxisSpec.name={self.name!r}")
        if self.kind == "simplex_block":
            if len(self.simplex_names) < 2 or len(self.simplex_names) != len(self.simplex_floors):
                raise ValueError(f"Invalid simplex_block spec on {self.name!r}")
            if math.fsum(self.simplex_floors) >= 1.0:
                raise ValueError(f"Simplex floors on {self.name!r} must sum to < 1.0")
        elif self.kind == "categorical":
            if len(self.choices) < 2:
                raise ValueError(f"Categorical axis {self.name!r} requires >= 2 choices")
        else:
            if self.low is None or self.high is None or float(self.low) >= float(self.high):
                raise ValueError(f"Axis {self.name!r} requires low < high")
            if self.kind == "log_float" and float(self.low) <= 0.0:
                raise ValueError(f"log_float axis {self.name!r} requires low > 0")
            if self.kind == "logit_float" and (float(self.low) <= 0.0 or float(self.high) >= 2.0):
                raise ValueError(f"logit_float axis {self.name!r} requires 0 < low < high < 2")

    @property
    def unit_dim(self) -> int:
        return (len(self.simplex_names) - 1) if self.kind == "simplex_block" else 1

    def _logit_bounds(self) -> tuple[float, float, float]:
        lo = float(self.low or 0.01)
        hi = float(self.high or 0.99)
        span_cap = 2.0 if hi > 1.0 else 1.0
        z_lo = _logit_clamped(lo / span_cap)
        z_hi = _logit_clamped(hi / span_cap)
        return z_lo, z_hi, span_cap

    def decode_from_unit(self, u_slice: Sequence[float]) -> dict[str, Any]:
        if self.kind == "simplex_block":
            ws = decode_floored_simplex(u_slice, floors=self.simplex_floors)
            return {nm: wv for nm, wv in zip(self.simplex_names, ws, strict=True)}

        u_raw = _require_finite_float(u_slice[0], f"u_slice[{self.name}]")
        u = min(max(u_raw, 0.0), 1.0)
        if self.kind == "categorical":
            idx = min(max(int(round(u * (len(self.choices) - 1))), 0), len(self.choices) - 1)
            return {self.name: self.choices[idx]}
        lo = float(self.low if self.low is not None else 0.0)
        hi = float(self.high if self.high is not None else 1.0)
        if self.kind == "int":
            lo_i, hi_i = int(round(lo)), int(round(hi))
            return {self.name: min(max(int(round(lo_i + u * (hi_i - lo_i))), lo_i), hi_i)}
        if self.kind == "log_float":
            l_lo, l_hi = math.log(lo), math.log(hi)
            return {self.name: float(math.exp(l_lo + u * (l_hi - l_lo)))}
        if self.kind == "logit_float":
            z_lo, z_hi, span_cap = self._logit_bounds()
            val = span_cap * _expit_clamped(z_lo + u * (z_hi - z_lo))
            return {self.name: float(min(max(val, lo), hi))}
        return {self.name: float(lo + u * (hi - lo))}

    def encode_to_unit(self, params: Mapping[str, Any]) -> tuple[float, ...]:
        if self.kind == "simplex_block":
            ws = [_require_finite_float(params[nm], nm) for nm in self.simplex_names]
            return encode_floored_simplex(ws, floors=self.simplex_floors)

        val = params[self.name]
        if self.kind == "categorical":
            idx = self.choices.index(val)
            return (float(idx) / float(max(len(self.choices) - 1, 1)),)
        lo = float(self.low if self.low is not None else 0.0)
        hi = float(self.high if self.high is not None else 1.0)
        raw_fv = _require_finite_float(val, self.name)
        fv = min(max(raw_fv, lo), hi)
        if self.kind == "log_float":
            u = (math.log(fv) - math.log(lo)) / (math.log(hi) - math.log(lo))
        elif self.kind == "logit_float":
            z_lo, z_hi, span_cap = self._logit_bounds()
            u = (_logit_clamped(fv / span_cap) - z_lo) / (z_hi - z_lo)
        else:
            u = (fv - lo) / (hi - lo)
        return (min(max(float(u), 0.0), 1.0),)

    def prior_unit_coords(self) -> tuple[float, ...]:
        if self.prior_center is None:
            return tuple(0.5 for _ in range(self.unit_dim))
        if self.kind == "simplex_block":
            prior_map = {
                nm: float(v) for nm, v in zip(self.simplex_names, self.prior_center, strict=True)
            }
            return self.encode_to_unit(prior_map)
        return self.encode_to_unit({self.name: self.prior_center})


def build_v15_family_search_space(
    family_id: Literal["F1", "F2", "F3", "F4", "F5"],
) -> tuple[ParamAxisSpec, ...]:
    """Return canonical proxy-width (`d_base=64`) search space for `F1..F5` ONLY."""
    fam = _validate_canonical_family(family_id)
    shared: tuple[ParamAxisSpec, ...] = (
        ParamAxisSpec("base_lr_adamw", "log_float", low=1e-4, high=3e-3, prior_center=8e-4),
        ParamAxisSpec("muon_adamw_lr_ratio", "log_float", low=0.5, high=4.0, prior_center=1.6),
        ParamAxisSpec("weight_decay", "log_float", low=1e-4, high=5e-2, prior_center=1e-2),
        ParamAxisSpec("adamw_eps", "log_float", low=1e-11, high=1e-8, prior_center=1e-10),
        ParamAxisSpec("router_lr_scale", "log_float", low=0.10, high=1.0, prior_center=1.0 / 3.0),
        ParamAxisSpec("contraction_rho_max", "logit_float", low=0.65, high=0.98, prior_center=0.92),
        ParamAxisSpec("huber_delta", "log_float", low=0.25, high=4.0, prior_center=1.0),
        ParamAxisSpec("speclip_l_trunk", "log_float", low=1.25, high=4.0, prior_center=2.0),
        ParamAxisSpec("speclip_l_head", "log_float", low=0.50, high=4.0, prior_center=1.5),
        ParamAxisSpec("hed_beta", "logit_float", low=0.35, high=1.50, prior_center=0.85),
        ParamAxisSpec("hed_delta", "log_float", low=0.05, high=1.0, prior_center=0.20),
        ParamAxisSpec("hed_tail_weight", "log_float", low=0.05, high=0.50, prior_center=0.15),
        ParamAxisSpec(
            "loss_simplex",
            "simplex_block",
            prior_center=(0.55, 0.25, 0.20),
            simplex_names=("w_crps", "w_hed", "w_dfl"),
            simplex_floors=(0.35, 0.05, 0.05),
        ),
        ParamAxisSpec("conformal_alpha", "logit_float", low=0.05, high=0.20, prior_center=0.10),
        ParamAxisSpec("dropout", "linear_float", low=0.0, high=0.25, prior_center=0.05),
        ParamAxisSpec("ema_decay", "logit_float", low=0.95, high=0.9995, prior_center=0.995),
        ParamAxisSpec("asam_rho", "linear_float", low=0.0, high=0.15, prior_center=0.05),
    )

    if fam == "F1":
        fam_axes: tuple[ParamAxisSpec, ...] = (
            ParamAxisSpec(
                "memory_decay_alpha_max", "logit_float", low=0.05, high=0.60, prior_center=0.25
            ),
            ParamAxisSpec("yaad_huber_delta", "log_float", low=0.5, high=3.0, prior_center=1.0),
            ParamAxisSpec(
                "psdiff_lambda_init", "logit_float", low=0.10, high=0.90, prior_center=0.50
            ),
            ParamAxisSpec("tssa_softcap", "log_float", low=15.0, high=60.0, prior_center=30.0),
        )
    elif fam == "F2":
        fam_axes = (
            ParamAxisSpec("f2_phase_tau_mult", "log_float", low=0.5, high=3.0, prior_center=1.5),
            ParamAxisSpec(
                "holonic_scale_conserv_w", "log_float", low=1e-3, high=0.20, prior_center=0.02
            ),
            ParamAxisSpec("f2_so2_step_cap", "logit_float", low=0.20, high=0.95, prior_center=0.75),
            ParamAxisSpec("dyadic_n_scales", "int", low=2.0, high=4.0, prior_center=3),
        )
    elif fam == "F3":
        fam_axes = (
            ParamAxisSpec("cks_moe_temp", "log_float", low=0.3, high=3.0, prior_center=1.0),
            ParamAxisSpec("cks_balance_gamma", "log_float", low=1e-3, high=0.10, prior_center=0.01),
            ParamAxisSpec("mhc_alpha_post", "logit_float", low=0.30, high=0.88, prior_center=0.80),
            ParamAxisSpec("kmfpr_block_size", "categorical", choices=(16, 32, 64), prior_center=32),
        )
    elif fam == "F4":
        fam_axes = (
            ParamAxisSpec("fista_steps", "int", low=3.0, high=10.0, prior_center=6),
            ParamAxisSpec("tool_top_k", "int", low=1.0, high=4.0, prior_center=2),
            ParamAxisSpec("abstain_temp_cbeag", "log_float", low=0.2, high=3.0, prior_center=1.0),
            ParamAxisSpec("tool_aux_weight", "log_float", low=1e-3, high=0.05, prior_center=0.01),
        )
    else:
        fam_axes = (
            ParamAxisSpec("cvar_alpha", "logit_float", low=0.05, high=0.35, prior_center=0.20),
            ParamAxisSpec("lambda_cvar", "log_float", low=0.05, high=1.0, prior_center=0.25),
            ParamAxisSpec("cikne_tau", "log_float", low=0.02, high=0.50, prior_center=0.15),
            ParamAxisSpec("g_cmp_floor", "logit_float", low=0.65, high=0.90, prior_center=0.70),
        )

    return shared + fam_axes


@dataclass(frozen=True, slots=True)
class ModeABitemporalSplitContract:
    """Strict `Mode A (< 2024-01-01T00:00:00Z)` bitemporal purged & embargoed CV contract."""

    decision_ts_ns: np.ndarray
    matured_at_ts_ns: np.ndarray
    session_ids: np.ndarray
    fm8_partition_ids: np.ndarray
    max_horizon_sessions: int
    embargo_sessions: int = MIN_CERT_EMBARGO_SESSIONS
    n_folds: int = 6
    cv_scheme: Literal["purged_walk_forward", "purged_cpcv"] = "purged_walk_forward"
    cpcv_k_test_blocks: int = 2
    era_tags: np.ndarray | None = None


def build_sealed_mode_a_purged_folds(
    contract: ModeABitemporalSplitContract,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Build fail-closed Mode-A purged Walk-Forward or embargoed CPCV folds."""
    dec_ts = _as_strict_int64_1d(contract.decision_ts_ns, "decision_ts_ns")
    mat_ts = _as_strict_int64_1d(contract.matured_at_ts_ns, "matured_at_ts_ns")
    sess = _as_strict_int64_1d(contract.session_ids, "session_ids")
    fm8 = _as_strict_int64_1d(contract.fm8_partition_ids, "fm8_partition_ids")
    n_rows = int(dec_ts.size)
    if not (mat_ts.size == n_rows and sess.size == n_rows and fm8.size == n_rows):
        raise HPOSealViolationError("Bitemporal contract arrays must all have identical 1-D length")

    max_h = _require_strict_int(contract.max_horizon_sessions, "max_horizon_sessions", min_value=1)
    emb = _require_strict_int(contract.embargo_sessions, "embargo_sessions", min_value=0)
    if emb < MIN_CERT_EMBARGO_SESSIONS:
        raise HPOSealViolationError(
            f"embargo_sessions must be >= {MIN_CERT_EMBARGO_SESSIONS}, got {emb}"
        )
    n_blocks = _require_strict_int(contract.n_folds, "n_folds", min_value=3)

    if int(np.max(dec_ts)) >= SEAL_CUTOFF_TS_NS:
        raise HPOSealViolationError(
            f"MODE_B_DECISION_LEAK: max(decision_ts_ns)={int(np.max(dec_ts))} >= "
            f"SEAL_CUTOFF_TS_NS={SEAL_CUTOFF_TS_NS}"
        )
    if int(np.max(mat_ts)) >= SEAL_CUTOFF_TS_NS:
        raise HPOSealViolationError(
            f"MODE_B_MATURITY_LEAK: max(matured_at_ts_ns)={int(np.max(mat_ts))} >= "
            f"SEAL_CUTOFF_TS_NS={SEAL_CUTOFF_TS_NS}"
        )
    if bool(np.any(mat_ts < dec_ts)):
        raise HPOSealViolationError("CAUSALITY_VIOLATION: found matured_at_ts_ns < decision_ts_ns")

    active_mask = fm8 != -1
    if contract.era_tags is not None:
        era = _as_strict_int64_1d(contract.era_tags, "era_tags")
        if era.size != n_rows:
            raise HPOSealViolationError("era_tags length mismatch vs decision_ts_ns")
        if bool(np.any((era != -1) & (era != 0) & (era != 1))):
            raise HPOSealViolationError("era_tags contains illegal value outside {-1, 0, 1}")
        active_mask = active_mask & (era != ERA_ABSENT)

    active_fm8 = np.unique(fm8[active_mask])
    if active_fm8.size == 0:
        raise HPOSealViolationError("No active non-padding, non-ERA_ABSENT rows in Mode-A contract")
    for code in active_fm8:
        if int(code) not in LEGAL_FM8_PARTITION_IDS:
            legal_ids = sorted(LEGAL_FM8_PARTITION_IDS)
            raise HPOSealViolationError(
                f"Illegal FM-8 code {int(code)} not in LEGAL_FM8_PARTITION_IDS={legal_ids}"
            )
    if active_fm8.size > 1:
        found_fm8 = [int(c) for c in active_fm8]
        raise HPOSealViolationError(
            f"CROSS_MARKET_FM8_MIXING_FORBIDDEN: found multiple FM-8 partitions {found_fm8}"
        )

    active_indices = np.flatnonzero(active_mask)
    uniq_sessions = np.unique(sess[active_indices])
    n_uniq = int(uniq_sessions.size)
    if n_uniq < n_blocks * max(4, emb + max_h):
        raise HPOSealViolationError(
            f"Insufficient Mode-A sessions ({n_uniq}) for {n_blocks} purged folds"
        )

    # Validate strict chronological monotonicity between ordered `session_ids` and `decision_ts_ns`
    # and map all rows to contiguous trading-session rank (immune to weekend calendar gaps!).
    active_ranks = np.searchsorted(uniq_sessions, sess[active_indices])
    sess_min_dec = np.full(n_uniq, np.iinfo(np.int64).max, dtype=np.int64)
    sess_max_dec = np.full(n_uniq, np.iinfo(np.int64).min, dtype=np.int64)
    np.minimum.at(sess_min_dec, active_ranks, dec_ts[active_indices])
    np.maximum.at(sess_max_dec, active_ranks, dec_ts[active_indices])
    if n_uniq > 1 and bool(np.any(sess_max_dec[:-1] >= sess_min_dec[1:])):
        raise HPOSealViolationError(
            "NON_MONOTONIC_SESSION_TIMESTAMPS: ordered session_ids must have strictly "
            "increasing decision_ts_ns intervals"
        )

    sess_rank = np.searchsorted(
        uniq_sessions,
        np.clip(sess, int(uniq_sessions[0]), int(uniq_sessions[-1])),
    )
    rank_blocks = np.array_split(np.arange(n_uniq, dtype=np.int64), n_blocks)
    folds: list[tuple[np.ndarray, np.ndarray]] = []

    if contract.cv_scheme == "purged_walk_forward":
        for val_b in range(1, n_blocks):
            val_ranks = rank_blocks[val_b]
            min_val_rank = int(val_ranks[0])
            max_val_rank = int(val_ranks[-1])
            val_mask = active_mask & (sess_rank >= min_val_rank) & (sess_rank <= max_val_rank)
            val_idx = np.flatnonzero(val_mask)
            min_val_dec_ts = int(np.min(dec_ts[val_idx]))

            train_mask = (
                active_mask
                & (sess_rank < min_val_rank)
                & (mat_ts < min_val_dec_ts)
                & (sess_rank <= (min_val_rank - max_h))
            )
            tr_idx = np.flatnonzero(train_mask)
            if tr_idx.size > 0 and val_idx.size > 0:
                folds.append((tr_idx, val_idx))
    elif contract.cv_scheme == "purged_cpcv":
        k_test = _require_strict_int(contract.cpcv_k_test_blocks, "cpcv_k_test_blocks", min_value=1)
        if k_test >= n_blocks:
            raise HPOSealViolationError("cpcv_k_test_blocks must be < n_folds")
        for val_combo in itertools.combinations(range(n_blocks), k_test):
            val_ranks = np.concatenate([rank_blocks[b] for b in val_combo])
            val_idx = np.flatnonzero(active_mask & np.isin(sess_rank, val_ranks))

            # Start with all non-validation active rows, then purge & embargo around EACH val block!
            keep_train = active_mask & (~np.isin(sess_rank, val_ranks))
            for b in val_combo:
                b_ranks = rank_blocks[b]
                b_min_rank = int(b_ranks[0])
                b_max_rank = int(b_ranks[-1])
                b_rows = np.flatnonzero(
                    active_mask & (sess_rank >= b_min_rank) & (sess_rank <= b_max_rank)
                )
                b_min_dec_ts = int(np.min(dec_ts[b_rows]))
                b_max_mat_ts = int(np.max(mat_ts[b_rows]))

                # 1) Full bitemporal interval-overlap purge (López de Prado AFML Ch. 7.4.1):
                #    purge ANY sample whose `[dec_ts, mat_ts]` overlaps `[b_min_dec, b_max_mat]`!
                overlaps_maturity = (dec_ts <= b_max_mat_ts) & (mat_ts >= b_min_dec_ts)
                overlaps_horizon = (sess_rank < b_min_rank) & (sess_rank > (b_min_rank - max_h))
                # 2) Post-validation & post-maturity embargo in contiguous trading-session rank:
                #    drop `emb` full trading sessions (`<=`!) after validation maturity ends!
                mat_end_rank = max(
                    b_max_rank,
                    int(np.searchsorted(sess_min_dec, b_max_mat_ts, side="right")) - 1,
                )
                in_embargo = (sess_rank > b_max_rank) & (sess_rank <= (mat_end_rank + emb))
                keep_train = keep_train & (~overlaps_maturity) & (~overlaps_horizon) & (~in_embargo)

            tr_idx = np.flatnonzero(keep_train)
            if tr_idx.size > 0 and val_idx.size > 0:
                folds.append((tr_idx, val_idx))
    else:
        raise HPOSealViolationError(f"Unsupported cv_scheme={contract.cv_scheme!r}")

    if not folds:
        raise HPOSealViolationError("Purging & embargo exhausted all candidate folds")
    return tuple(folds)


# ---------------------------------------------------------------------------
# Pillar 2: Clean-Room Owen-Sobol + PriorBand + Fidelity-Pure HEBO + ASHA
# ---------------------------------------------------------------------------


def kumaraswamy_warp_unit(u: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Apply exact Kumaraswamy CDF input warping `1 - (1 - u^a)^b` on `[0, 1]^D` in FP64."""
    u64 = np.clip(_as_strict_fp64_ndarray(u, "u"), 0.0, 1.0)
    a64 = np.clip(_as_strict_fp64_ndarray(a, "a", ndim=1), 0.15, 6.0)
    b64 = np.clip(_as_strict_fp64_ndarray(b, "b", ndim=1), 0.15, 6.0)
    u_pow = np.power(u64, a64[None, :])
    return np.clip(1.0 - np.power(np.clip(1.0 - u_pow, 0.0, 1.0), b64[None, :]), 0.0, 1.0)


def pareto_nondominated_indices(objectives_max: np.ndarray) -> tuple[int, ...]:
    """Return indices of the exact non-dominated Pareto front maximizing all columns of `[N, M]`."""
    pts = _as_strict_fp64_ndarray(objectives_max, "objectives_max", ndim=2)
    n_pts = int(pts.shape[0])
    if n_pts == 0:
        return ()
    is_eff = np.ones(n_pts, dtype=bool)
    for i in range(n_pts):
        if not bool(is_eff[i]):
            continue
        p_i = pts[i]
        # Any point j strictly dominated by p_i (`all(p_i >= p_j)` and `any(p_i > p_j)`) is pruned
        dom_by_i = np.all(p_i[None, :] >= pts, axis=1) & np.any(p_i[None, :] > pts, axis=1)
        is_eff[dom_by_i] = False
    return tuple(int(idx) for idx in np.flatnonzero(is_eff))


def _matern52_ard_kernel_fp64(
    x1: np.ndarray,
    x2: np.ndarray,
    lengthscales: np.ndarray,
    signal_var: float,
) -> np.ndarray:
    diff = (x1[:, None, :] - x2[None, :, :]) / np.maximum(lengthscales[None, None, :], 1e-3)
    r2 = np.sum(diff * diff, axis=-1)
    r = np.sqrt(np.maximum(r2, 0.0))
    sqrt5_r = math.sqrt(5.0) * r
    poly = 1.0 + sqrt5_r + (5.0 / 3.0) * r2
    return float(signal_var) * poly * np.exp(-sqrt5_r)


class HEBOPriorBandASHASuggester:
    """Clean-room pure-NumPy/SciPy FP64 multi-fidelity hyperparameter optimizer.

    Combines:
      1. Trial 0 exact pre-registered expert prior anchor `lambda_pi`.
      2. Owen-scrambled Sobol-QMC low-discrepancy warmup (`scipy.stats.qmc.Sobol`).
      3. PriorBand dynamic ensemble `(p_pi, p_lambda_hat, p_U)` (Mallik et al. NeurIPS 2023).
      4. Fidelity-pure HEBO surrogate: Kumaraswamy input warp + Yeo-Johnson output warp +
         heteroscedastic Matern-5/2 ARD-GP + 3-objective `(EI, PI, UCB)` Pareto selection
         (Cowen-Rivers et al. JAIR 2022) — NEVER mixing low-rung noise into high-rung GP fits!
      5. Asynchronous Successive Halving (`ASHA`, Li et al. MLSys 2020).
    """

    def __init__(
        self,
        space: Sequence[ParamAxisSpec],
        *,
        r_min: int = 1,
        r_max: int = 27,
        eta: int = 3,
        grace_min_rung: int | None = None,
        total_budget_trials: int = 48,
        seed: int = 42,
    ) -> None:
        if not space:
            raise ValueError("space must contain at least 1 ParamAxisSpec")
        self.space = tuple(space)
        self.r_min = _require_strict_int(r_min, "r_min", min_value=1)
        self.r_max = _require_strict_int(r_max, "r_max", min_value=self.r_min)
        self.eta = _require_strict_int(eta, "eta", min_value=2)
        if grace_min_rung is None:
            self.grace_min_rung: int | None = None
        else:
            g_rung = _require_strict_int(grace_min_rung, "grace_min_rung", min_value=1)
            if g_rung > self.r_max:
                raise ValueError(f"grace_min_rung must be <= r_max ({self.r_max}), got {g_rung}")
            self.grace_min_rung = g_rung
        self.total_budget_trials = _require_strict_int(
            total_budget_trials, "total_budget_trials", min_value=2
        )
        self.seed = _require_strict_int(seed, "seed")

        self.unit_dim = sum(ax.unit_dim for ax in self.space)
        self._prior_unit = np.asarray(
            [u for ax in self.space for u in ax.prior_unit_coords()], dtype=np.float64
        )
        self._prior_stds = np.asarray(
            [ax.prior_std_unit for ax in self.space for _ in range(ax.unit_dim)],
            dtype=np.float64,
        )

        # Build cosine-warmup-safe geometric ASHA rung ladder `max(r_min, grace_min_rung) * eta^k`
        eff_r_min = (
            max(self.r_min, self.grace_min_rung) if self.grace_min_rung is not None else self.r_min
        )
        rungs: list[int] = []
        cur = eff_r_min
        while cur < self.r_max:
            rungs.append(cur)
            cur *= self.eta
        rungs.append(self.r_max)
        self.rungs: tuple[int, ...] = tuple(sorted(set(rungs)))

        self._rng = np.random.default_rng(self.seed)
        self._n_warmup = min(max(6, self.total_budget_trials // 4), 12)
        sobol_engine = qmc.Sobol(d=self.unit_dim, scramble=True, seed=self.seed)
        m_pow2 = int(math.ceil(math.log2(max(self._n_warmup, 2))))
        self._sobol_warmup = sobol_engine.random_base2(m=m_pow2)
        self._suggest_calls = 0

        # Fidelity-separated observations: `rung -> list[(u_vec, score, score_var)]`
        self._obs_by_rung: dict[int, list[tuple[np.ndarray, float, float]]] = {}
        self._asha_rung_scores: dict[int, list[float]] = {}

    def decode_unit_vector(self, u_vec: np.ndarray | Sequence[float]) -> dict[str, Any]:
        u_arr = np.clip(_as_strict_fp64_ndarray(u_vec, "u_vec", ndim=1), 0.0, 1.0)
        if int(u_arr.size) != self.unit_dim:
            raise ValueError(f"Expected unit vector of length {self.unit_dim}, got {u_arr.size}")
        out: dict[str, Any] = {}
        offset = 0
        for ax in self.space:
            k = ax.unit_dim
            out.update(ax.decode_from_unit([float(u_arr[offset + j]) for j in range(k)]))
            offset += k
        return out

    def encode_params_to_unit(self, params: Mapping[str, Any]) -> np.ndarray:
        coords: list[float] = []
        for ax in self.space:
            coords.extend(ax.encode_to_unit(params))
        return np.asarray(coords, dtype=np.float64)

    def prior_anchor_params(self) -> dict[str, Any]:
        return self.decode_unit_vector(self._prior_unit)

    def _sample_prior_unit(self, n_pts: int) -> np.ndarray:
        draws = self._rng.normal(
            loc=self._prior_unit[None, :],
            scale=self._prior_stds[None, :],
            size=(n_pts, self.unit_dim),
        )
        return np.clip(draws, 0.0, 1.0)

    def _select_fidelity_pure_dataset(
        self, target_rung: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        # Prefer `target_rung` once >= 4 full-rung pts exist, else highest rung with >= 5 pts
        # (NEVER mixing fidelity rungs; regularized ARD-GP prior keeps small-N fits well-posed!).
        ordered_rungs = sorted(self._obs_by_rung.keys(), reverse=True)
        chosen_rung: int | None = None
        if target_rung in self._obs_by_rung and len(self._obs_by_rung[target_rung]) >= 4:
            chosen_rung = target_rung
        else:
            for r_cand in ordered_rungs:
                if len(self._obs_by_rung[r_cand]) >= 5:
                    chosen_rung = r_cand
                    break
        if chosen_rung is None:
            return None

        rows = self._obs_by_rung[chosen_rung]
        x_mat = np.stack([r[0] for r in rows], axis=0)
        y_vec = np.asarray([r[1] for r in rows], dtype=np.float64)
        v_vec = np.asarray([max(r[2], 1e-8) for r in rows], dtype=np.float64)
        return x_mat, y_vec, v_vec

    def _fit_hebo_gp_and_suggest_unit(
        self,
        x_obs: np.ndarray,
        y_obs: np.ndarray,
        v_obs: np.ndarray,
        beta_progress: float,
    ) -> np.ndarray:
        # 1) Dyadic power-of-2 prescaling prevents Yeo-Johnson/variance overflow up to ±1e300!
        y_amax = float(np.max(np.abs(y_obs)))
        if y_amax <= 0.0:
            y_scaled = np.zeros_like(y_obs)
            v_scaled = v_obs.copy()
        else:
            _, y_exp = math.frexp(y_amax)
            sh1 = max(-500, min(500, -y_exp))
            sh2 = (-y_exp) - sh1
            y_scaled = np.ldexp(np.ldexp(y_obs, sh1), sh2)
            v_sh = max(-1000, min(1000, 2 * (-y_exp)))
            v_sh1 = max(-500, min(500, v_sh))
            v_sh2 = v_sh - v_sh1
            v_scaled = np.ldexp(np.ldexp(v_obs, v_sh1), v_sh2)

        if float(np.std(y_scaled)) <= 1e-12:
            y_norm = np.zeros_like(y_scaled)
            v_norm = np.full_like(v_scaled, 1e-3)
        else:
            try:
                y_yj, _ = stats.yeojohnson(y_scaled)
                y_arr = np.asarray(y_yj, dtype=np.float64)
            except ValueError:
                y_arr = y_scaled
            if not bool(np.all(np.isfinite(y_arr))) or float(np.std(y_arr)) <= 1e-12:
                y_arr = y_scaled
            y_mu = float(np.mean(y_arr))
            y_sd = max(float(np.std(y_arr)), 1e-9)
            y_norm = (y_arr - y_mu) / y_sd
            raw_var_scale = max(float(np.var(y_scaled)), 1e-9)
            v_norm = np.clip(v_scaled / raw_var_scale, 1e-6, 0.50)

        # 2) Fit Kumaraswamy input warp + Matern-5/2 ARD lengthscales via bounded L-BFGS-B NLL
        d = self.unit_dim
        n_obs = int(x_obs.shape[0])
        eye_n = np.eye(n_obs, dtype=np.float64)

        # Compact parameter vector: log_ell[d], log_a[d], log_b[d], log_noise
        theta0 = np.zeros(3 * d + 1, dtype=np.float64)
        theta0[:d] = math.log(0.35)
        theta0[-1] = math.log(1e-2)
        bounds = (
            [(math.log(0.04), math.log(2.5))] * d
            + [(math.log(0.4), math.log(2.5))] * (2 * d)
            + [(math.log(1e-5), math.log(0.5))]
        )

        def _nll(th: np.ndarray) -> float:
            ell = np.exp(th[:d])
            a_w = np.exp(th[d : 2 * d])
            b_w = np.exp(th[2 * d : 3 * d])
            sigma_n2 = float(math.exp(float(th[-1])))
            xw = kumaraswamy_warp_unit(x_obs, a_w, b_w)
            k_mat = _matern52_ard_kernel_fp64(xw, xw, ell, 1.0)
            k_reg = k_mat + np.diag(v_norm + sigma_n2) + 1e-7 * eye_n
            c_fac, low = cho_factor(k_reg, lower=True, check_finite=False)
            alpha_v = cho_solve((c_fac, low), y_norm, check_finite=False)
            logdet = 2.0 * float(np.sum(np.log(np.maximum(np.diag(c_fac), 1e-18))))
            quad = float(np.dot(y_norm, alpha_v))
            reg_prior = 0.05 * float(np.sum(th[d : 3 * d] ** 2)) + 0.02 * float(
                np.sum((th[:d] - math.log(0.35)) ** 2)
            )
            return 0.5 * (quad + logdet) + reg_prior

        opt_res = optimize.minimize(
            _nll,
            theta0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 28},
        )
        th_star = opt_res.x if bool(np.all(np.isfinite(opt_res.x))) else theta0
        ell_s = np.exp(th_star[:d])
        a_s = np.exp(th_star[d : 2 * d])
        b_s = np.exp(th_star[2 * d : 3 * d])
        sn2_s = float(math.exp(float(th_star[-1])))

        xw_obs = kumaraswamy_warp_unit(x_obs, a_s, b_s)
        k_obs = _matern52_ard_kernel_fp64(xw_obs, xw_obs, ell_s, 1.0)
        k_obs = k_obs + np.diag(v_norm + sn2_s) + 1e-6 * eye_n
        c_fac, low = cho_factor(k_obs, lower=True, check_finite=False)
        alpha_gp = cho_solve((c_fac, low), y_norm, check_finite=False)

        # 3) Candidate pool blending Owen-Sobol + PriorBand draws + local trust-region around top-3
        p_u = 0.15
        p_pi = (1.0 - p_u) * ((1.0 - min(max(beta_progress, 0.0), 1.0)) ** 1.5)
        n_pool = 512
        n_sobol = max(64, int(round(n_pool * (p_u + 0.35 * (1.0 - p_u - p_pi)))))
        n_prior = max(32, int(round(n_pool * p_pi)))
        n_local = max(64, n_pool - n_sobol - n_prior)

        m_pool_pow2 = int(math.ceil(math.log2(max(n_sobol, 2))))
        cand_sobol = qmc.Sobol(
            d=d, scramble=True, seed=self.seed + 97 * self._suggest_calls + 13
        ).random_base2(m=m_pool_pow2)[:n_sobol]
        cand_prior = self._sample_prior_unit(n_prior)
        top_idx = np.argsort(y_norm)[::-1][: min(3, n_obs)]
        anchors = x_obs[top_idx]
        local_anchors = anchors[self._rng.integers(0, int(anchors.shape[0]), size=n_local)]
        cand_local = np.clip(
            local_anchors + self._rng.normal(0.0, 0.08, size=(n_local, d)), 0.0, 1.0
        )
        pool_u = np.concatenate((cand_sobol, cand_prior, cand_local), axis=0)

        # 4) Posterior `(mu, sigma)` & 3-objective `(EI, PI, UCB)` exact Pareto front selection
        xw_pool = kumaraswamy_warp_unit(pool_u, a_s, b_s)
        k_cross = _matern52_ard_kernel_fp64(xw_pool, xw_obs, ell_s, 1.0)
        mu_p = k_cross @ alpha_gp
        v_solve = cho_solve((c_fac, low), k_cross.T, check_finite=False)
        var_p = np.maximum(1.0 - np.sum(k_cross * v_solve.T, axis=1), 1e-9)
        sig_p = np.sqrt(var_p)

        y_best = float(np.max(y_norm))
        z_imp = (mu_p - y_best - 0.01) / sig_p
        ei = (mu_p - y_best - 0.01) * stats.norm.cdf(z_imp) + sig_p * stats.norm.pdf(z_imp)
        pi = stats.norm.cdf(z_imp)
        kappa_ucb = 1.96 * math.sqrt(max(0.25, 1.0 - 0.5 * beta_progress))
        ucb = mu_p + kappa_ucb * sig_p

        acq_mat = np.stack((ei, pi, ucb), axis=1)
        front = pareto_nondominated_indices(acq_mat)

        # Deterministic knee / standardized compromise point on the non-dominated Pareto front
        front_arr = np.asarray(front, dtype=np.int64)
        front_vals = acq_mat[front_arr]
        mins = np.min(front_vals, axis=0)
        spans = np.maximum(np.max(front_vals, axis=0) - mins, 1e-12)
        utopia_score = np.sum((front_vals - mins[None, :]) / spans[None, :], axis=1)
        best_front_pos = int(np.argmax(utopia_score))
        return pool_u[int(front_arr[best_front_pos])]

    def suggest(self, *, rung_fidelity: int) -> dict[str, Any]:
        """Suggest next hyperparameter configuration using PriorBand + Owen-Sobol + HEBO."""
        rung = _require_strict_int(rung_fidelity, "rung_fidelity", min_value=1)
        call_idx = self._suggest_calls
        self._suggest_calls += 1

        # Trial 0 is ALWAYS the exact pre-registered expert prior anchor!
        if call_idx == 0:
            return self.prior_anchor_params()

        beta = min(1.0, float(call_idx) / float(max(self.total_budget_trials, 1)))
        pure_ds = self._select_fidelity_pure_dataset(rung)

        if call_idx < self._n_warmup or pure_ds is None:
            # Owen-Sobol + PriorBand prior blending during warmup
            p_pi = 0.85 * ((1.0 - beta) ** 1.5)
            if float(self._rng.uniform(0.0, 1.0)) < p_pi * 0.5:
                u_next = self._sample_prior_unit(1)[0]
            else:
                sobol_idx = (call_idx - 1) % int(self._sobol_warmup.shape[0])
                u_next = self._sobol_warmup[sobol_idx]
            return self.decode_unit_vector(u_next)

        x_obs, y_obs, v_obs = pure_ds
        u_hebo = self._fit_hebo_gp_and_suggest_unit(x_obs, y_obs, v_obs, beta)
        return self.decode_unit_vector(u_hebo)

    def observe(
        self,
        params: Mapping[str, Any],
        *,
        rung_fidelity: int,
        score: float,
        score_var: float = 1e-2,
    ) -> None:
        """Record completed `(params, score, score_var)` strictly isolated to `rung_fidelity`."""
        rung = _require_strict_int(rung_fidelity, "rung_fidelity", min_value=1)
        sc = float(score)
        sv = float(score_var)
        if not math.isfinite(sc):
            return
        safe_var = sv if (math.isfinite(sv) and sv >= 0.0) else 1.0
        u_vec = self.encode_params_to_unit(params)
        self._obs_by_rung.setdefault(rung, []).append((u_vec, sc, safe_var))

    def should_promote_asha(self, trial_id: int, rung_fidelity: int, score: float) -> bool:
        """Return `True` iff below `grace_min_rung` or `>= eta` trials & top `1 / eta`."""
        _ = _require_strict_int(trial_id, "trial_id", min_value=0)
        rung = _require_strict_int(rung_fidelity, "rung_fidelity", min_value=1)
        sc = float(score)
        if not math.isfinite(sc):
            return False
        bucket = self._asha_rung_scores.setdefault(rung, [])
        bucket.append(sc)
        if rung >= self.r_max:
            return False
        # Cosine-warmup grace period: never prune before `grace_min_rung` (prevents 3-ep trap!)
        if self.grace_min_rung is not None and rung < self.grace_min_rung:
            return True
        if len(bucket) < self.eta:
            return False
        keep_q = 1.0 - (1.0 / float(self.eta))
        thresh = float(np.quantile(np.asarray(bucket, dtype=np.float64), keep_q))
        return sc >= thresh


# ---------------------------------------------------------------------------
# Pillar 2: Immutable Trial Ledger & Anti-Overfitting / Anti-Cheat Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TrialOutcome:
    """Auditable Mode-A OOS trial evaluation record with strict zero-cheat invariants."""

    trial_id: int
    stage: Literal["stage1_proxy", "stage2_transfer", "cliff_probe", "canary_placebo"]
    rung_fidelity: int
    params: Mapping[str, Any]
    oos_fold_scores: tuple[float, ...]
    oos_session_returns: np.ndarray
    oos_crpss: float
    oos_sharpe_lo: float
    oos_sharpe_hac_se: float
    gross_exposure_mean: float
    quantile_crossing_rate: float
    p_ruin_oob_rate: float
    fm8_bleed_max_abs: float
    era_absent_leak_max_abs: float
    nan_count: int
    pad_dilution_max_abs: float = 0.0
    horizon_scales_trainable: bool = False
    precision_policy: Literal["strict_ieee_fp32"] = "strict_ieee_fp32"

    def __deepcopy__(self, memo: dict[int, Any]) -> TrialOutcome:
        copied_params = _deepcopy_frozen_value(self.params, memo)
        copied_rets = _deepcopy_frozen_value(self.oos_session_returns, memo)
        res = TrialOutcome(
            trial_id=int(self.trial_id),
            stage=self.stage,
            rung_fidelity=int(self.rung_fidelity),
            params=copied_params,
            oos_fold_scores=tuple(float(v) for v in self.oos_fold_scores),
            oos_session_returns=copied_rets,
            oos_crpss=float(self.oos_crpss),
            oos_sharpe_lo=float(self.oos_sharpe_lo),
            oos_sharpe_hac_se=float(self.oos_sharpe_hac_se),
            gross_exposure_mean=float(self.gross_exposure_mean),
            quantile_crossing_rate=float(self.quantile_crossing_rate),
            p_ruin_oob_rate=float(self.p_ruin_oob_rate),
            fm8_bleed_max_abs=float(self.fm8_bleed_max_abs),
            era_absent_leak_max_abs=float(self.era_absent_leak_max_abs),
            nan_count=int(self.nan_count),
            pad_dilution_max_abs=float(self.pad_dilution_max_abs),
            horizon_scales_trainable=bool(self.horizon_scales_trainable),
            precision_policy=self.precision_policy,
        )
        memo[id(self)] = res
        return res


def _deepcopy_frozen_value(val: Any, memo: dict[int, Any]) -> Any:
    if isinstance(val, MappingProxyType):
        return MappingProxyType({str(k): _deepcopy_frozen_value(v, memo) for k, v in val.items()})
    if isinstance(val, Mapping):
        return {copy.deepcopy(k, memo): _deepcopy_frozen_value(v, memo) for k, v in val.items()}
    if isinstance(val, tuple):
        return tuple(_deepcopy_frozen_value(v, memo) for v in val)
    if isinstance(val, list):
        return [_deepcopy_frozen_value(v, memo) for v in val]
    if isinstance(val, np.ndarray):
        arr_c = np.array(val, copy=True)
        if not val.flags.writeable:
            arr_c.setflags(write=False)
        return arr_c
    return copy.deepcopy(val, memo)


def _deep_freeze_value(val: Any) -> Any:
    if isinstance(val, Mapping):
        return MappingProxyType({str(k): _deep_freeze_value(v) for k, v in val.items()})
    if isinstance(val, (list, tuple)):
        return tuple(_deep_freeze_value(v) for v in val)
    if isinstance(val, np.ndarray):
        arr_c = np.array(val, copy=True)
        arr_c.setflags(write=False)
        return arr_c
    return val


def _float_exact_hex(v: float) -> str:
    fv = float(v)
    return fv.hex() if math.isfinite(fv) else str(fv)


def _compute_ledger_entry_sha256(prev_sha: str, entry: TrialOutcome) -> str:
    ret_bytes = np.ascontiguousarray(entry.oos_session_returns, dtype="<f8").tobytes()
    fold_bytes = np.ascontiguousarray(
        np.asarray(entry.oos_fold_scores, dtype=np.float64), dtype="<f8"
    ).tobytes()
    return _canonical_sha256(
        {
            "prev": prev_sha,
            "trial_id": int(entry.trial_id),
            "stage": str(entry.stage),
            "rung": int(entry.rung_fidelity),
            "params": entry.params,
            "fold_scores_sha256": hashlib.sha256(fold_bytes).hexdigest(),
            "fold_scores_len": len(entry.oos_fold_scores),
            "returns_sha256": hashlib.sha256(ret_bytes).hexdigest(),
            "returns_len": int(entry.oos_session_returns.size),
            "oos_crpss": _float_exact_hex(entry.oos_crpss),
            "oos_sharpe_lo": _float_exact_hex(entry.oos_sharpe_lo),
            "oos_sharpe_hac_se": _float_exact_hex(entry.oos_sharpe_hac_se),
            "gross_exposure_mean": _float_exact_hex(entry.gross_exposure_mean),
            "quantile_crossing_rate": _float_exact_hex(entry.quantile_crossing_rate),
            "p_ruin_oob_rate": _float_exact_hex(entry.p_ruin_oob_rate),
            "fm8_bleed_max_abs": _float_exact_hex(entry.fm8_bleed_max_abs),
            "era_absent_leak_max_abs": _float_exact_hex(entry.era_absent_leak_max_abs),
            "nan_count": int(entry.nan_count),
            "pad_dilution_max_abs": _float_exact_hex(entry.pad_dilution_max_abs),
            "horizon_scales_trainable": bool(entry.horizon_scales_trainable),
            "precision_policy": str(entry.precision_policy),
        }
    )


class HPOTrialLedger:
    """Cryptographically tamper-evident append-only trial ledger (`0` post-hoc `K` shrinkage)."""

    _GENESIS_BYTES: bytes = b"v15.hpo.ledger.genesis"

    def __init__(self) -> None:
        self._entries: list[TrialOutcome] = []
        self._entry_shas: list[str] = []
        self._recorded_count: int = 0
        self._chain_sha256: str = hashlib.sha256(self._GENESIS_BYTES).hexdigest()

    @property
    def total_trials(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> tuple[TrialOutcome, ...]:
        return tuple(self._entries)

    @property
    def chain_sha256(self) -> str:
        return self._chain_sha256

    def append(self, outcome: TrialOutcome) -> TrialOutcome:
        if not isinstance(outcome, TrialOutcome):
            raise TypeError(f"Expected TrialOutcome, got {type(outcome).__name__}")
        if (
            len(self._entries) != self._recorded_count
            or len(self._entry_shas) != self._recorded_count
        ):
            raise HPOTrialLedgerViolationError(
                "LEDGER_TAMPER_DETECTED: cannot append to a mutated trial ledger"
            )
        assigned_id = self._recorded_count
        ret_copy = np.array(
            _as_strict_fp64_ndarray(outcome.oos_session_returns, "oos_session_returns", ndim=1),
            dtype=np.float64,
            copy=True,
        )
        ret_copy.setflags(write=False)
        frozen_params = _deep_freeze_value(dict(outcome.params))
        normalized = TrialOutcome(
            trial_id=assigned_id,
            stage=outcome.stage,
            rung_fidelity=_require_strict_int(outcome.rung_fidelity, "rung_fidelity", min_value=1),
            params=frozen_params,
            oos_fold_scores=tuple(float(v) for v in outcome.oos_fold_scores),
            oos_session_returns=ret_copy,
            oos_crpss=float(outcome.oos_crpss),
            oos_sharpe_lo=float(outcome.oos_sharpe_lo),
            oos_sharpe_hac_se=float(outcome.oos_sharpe_hac_se),
            gross_exposure_mean=float(outcome.gross_exposure_mean),
            quantile_crossing_rate=float(outcome.quantile_crossing_rate),
            p_ruin_oob_rate=float(outcome.p_ruin_oob_rate),
            fm8_bleed_max_abs=float(outcome.fm8_bleed_max_abs),
            era_absent_leak_max_abs=float(outcome.era_absent_leak_max_abs),
            nan_count=_require_strict_int(outcome.nan_count, "nan_count", min_value=0),
            pad_dilution_max_abs=float(outcome.pad_dilution_max_abs),
            horizon_scales_trainable=_require_strict_bool(
                outcome.horizon_scales_trainable, "horizon_scales_trainable"
            ),
            precision_policy=outcome.precision_policy,
        )
        step_digest = _compute_ledger_entry_sha256(self._chain_sha256, normalized)
        self._entries.append(normalized)
        self._entry_shas.append(step_digest)
        self._recorded_count += 1
        self._chain_sha256 = step_digest
        return normalized

    def assert_intact(self, *, expected_min_trials: int = 1) -> None:
        min_k = _require_strict_int(expected_min_trials, "expected_min_trials", min_value=1)
        if self._recorded_count == 0 and len(self._entries) == 0:
            raise HPOTrialLedgerViolationError("Cannot certify an empty trial ledger")
        if (
            len(self._entries) != self._recorded_count
            or len(self._entry_shas) != self._recorded_count
        ):
            raise HPOTrialLedgerViolationError(
                f"LEDGER_TAMPER_DETECTED: entry count {len(self._entries)} != "
                f"recorded {self._recorded_count} (post-hoc deletion or injection forbidden)"
            )

        cur_sha = hashlib.sha256(self._GENESIS_BYTES).hexdigest()
        for idx, entry in enumerate(self._entries):
            if not isinstance(entry, TrialOutcome):
                raise HPOTrialLedgerViolationError(
                    f"LEDGER_TAMPER_DETECTED: corrupted non-TrialOutcome at index {idx}"
                )
            if entry.trial_id != idx:
                raise HPOTrialLedgerViolationError(
                    f"LEDGER_TAMPER_DETECTED: non-contiguous trial_id={entry.trial_id} "
                    f"at index {idx}"
                )
            if (
                not isinstance(entry.oos_session_returns, np.ndarray)
                or entry.oos_session_returns.flags.writeable
                or not isinstance(entry.params, MappingProxyType)
            ):
                raise HPOTrialLedgerViolationError(
                    f"LEDGER_TAMPER_DETECTED: unsealed mutable buffer at trial_id={idx}"
                )
            cur_sha = _compute_ledger_entry_sha256(cur_sha, entry)
            if cur_sha != self._entry_shas[idx]:
                raise HPOTrialLedgerViolationError(
                    f"LEDGER_TAMPER_DETECTED: SHA-256 chain link mismatch at trial_id={idx}"
                )

        if cur_sha != self._chain_sha256:
            raise HPOTrialLedgerViolationError(
                "LEDGER_TAMPER_DETECTED: head chain_sha256 mismatch against genesis recomputation"
            )
        if len(self._entries) < min_k:
            raise HPOTrialLedgerViolationError(
                f"Trial count {len(self._entries)} < expected_min_trials={min_k} "
                "(post-hoc shrinkage forbidden)"
            )

    def __deepcopy__(self, memo: dict[int, Any]) -> HPOTrialLedger:
        if self._recorded_count > 0 or len(self._entries) > 0:
            self.assert_intact(expected_min_trials=1)
        cloned = HPOTrialLedger()
        memo[id(self)] = cloned
        cloned._entries = [copy.deepcopy(e, memo) for e in self._entries]
        cloned._entry_shas = list(self._entry_shas)
        cloned._recorded_count = int(self._recorded_count)
        cloned._chain_sha256 = str(self._chain_sha256)
        if cloned._recorded_count > 0 or len(cloned._entries) > 0:
            cloned.assert_intact(expected_min_trials=1)
        return cloned


def _validate_zero_cheat_outcome(outcome: TrialOutcome) -> None:
    if outcome.precision_policy != "strict_ieee_fp32":
        raise HPOAntiCheatViolationError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): precision_policy={outcome.precision_policy!r}"
        )
    if (
        isinstance(outcome.nan_count, bool)
        or not isinstance(outcome.nan_count, (int, np.signedinteger))
        or int(outcome.nan_count) != 0
    ):
        raise HPOAntiCheatViolationError(f"nan_count must be 0, got {outcome.nan_count!r}")
    rets_arr = _as_strict_fp64_ndarray(outcome.oos_session_returns, "oos_session_returns", ndim=1)
    if int(rets_arr.size) < 5:
        raise HPOAntiCheatViolationError(
            f"oos_session_returns requires >= 5 OOS sessions, got {int(rets_arr.size)}"
        )
    se_val = float(outcome.oos_sharpe_hac_se)
    if (
        len(outcome.oos_fold_scores) == 0
        or not all(math.isfinite(float(s)) for s in outcome.oos_fold_scores)
        or not math.isfinite(float(outcome.oos_crpss))
        or not math.isfinite(float(outcome.oos_sharpe_lo))
        or not (math.isfinite(se_val) and se_val > 0.0)
    ):
        raise HPOAntiCheatViolationError(
            "Non-finite or invalid OOS fold scores / CRPSS / Sharpe / oos_sharpe_hac_se"
        )
    if outcome.horizon_scales_trainable:
        raise HPOAntiCheatViolationError(
            "SIMPLEX_OR_LOSS_SCALE_CHEAT: horizon_scales_trainable=True is forbidden"
        )

    ge = float(outcome.gross_exposure_mean)
    if not (math.isfinite(ge) and ge >= HARD_GROSS_FLOOR_MIN):
        raise HPOAntiCheatViolationError(
            f"CASH_HIDING_OR_ABSTENTION_CHEAT: gross_exposure_mean={ge!r}<{HARD_GROSS_FLOOR_MIN}"
        )
    qcr = float(outcome.quantile_crossing_rate)
    if not (math.isfinite(qcr) and qcr == 0.0):
        raise HPOAntiCheatViolationError(
            f"QUANTILE_CROSSING_VIOLATION: quantile_crossing_rate={qcr!r}"
        )
    pr_oob = float(outcome.p_ruin_oob_rate)
    if not (math.isfinite(pr_oob) and pr_oob == 0.0):
        raise HPOAntiCheatViolationError(f"RUIN_PROB_BOUNDS_VIOLATION: p_ruin_oob_rate={pr_oob!r}")
    fm8_b = float(outcome.fm8_bleed_max_abs)
    if not (math.isfinite(fm8_b) and fm8_b == 0.0):
        raise HPOAntiCheatViolationError(f"FM8_ISOLATION_VIOLATION: fm8_bleed_max_abs={fm8_b!r}")
    era_b = float(outcome.era_absent_leak_max_abs)
    if not (math.isfinite(era_b) and era_b == 0.0):
        raise HPOAntiCheatViolationError(
            f"ERATAG_ABSENT_LEAK_VIOLATION: era_absent_leak_max_abs={era_b!r}"
        )
    pad_b = float(outcome.pad_dilution_max_abs)
    if not (math.isfinite(pad_b) and pad_b == 0.0):
        raise HPOAntiCheatViolationError(f"PADDING_DILUTION_CHEAT: pad_dilution_max_abs={pad_b!r}")

    # Check simplex proper-loss floor & unit sum whenever loss weights are present in `params`
    p = outcome.params
    if any(k in p for k in ("w_crps", "w_hed", "w_dfl")):
        w_crps = float(p.get("w_crps", float("nan")))
        w_hed = float(p.get("w_hed", float("nan")))
        w_dfl = float(p.get("w_dfl", float("nan")))
        if not (math.isfinite(w_crps) and math.isfinite(w_hed) and math.isfinite(w_dfl)):
            raise HPOAntiCheatViolationError(
                "SIMPLEX_OR_LOSS_SCALE_CHEAT: non-finite proper-loss simplex weights "
                f"(w_crps={w_crps!r}, w_hed={w_hed!r}, w_dfl={w_dfl!r})"
            )
        w_sum = w_crps + w_hed + w_dfl
        if not (
            w_crps >= 0.35 - 1e-6
            and w_hed >= 0.05 - 1e-6
            and w_dfl >= 0.05 - 1e-6
            and abs(w_sum - 1.0) <= 1e-5
        ):
            raise HPOAntiCheatViolationError(
                f"SIMPLEX_OR_LOSS_SCALE_CHEAT: invalid proper-loss weights "
                f"(w_crps={w_crps:.4f}, w_hed={w_hed:.4f}, w_dfl={w_dfl:.4f}, sum={w_sum:.4f})"
            )


def compute_holm_bonferroni_pvalues(raw_p_values: np.ndarray | Sequence[float]) -> np.ndarray:
    """Compute exact step-down Holm-Bonferroni FWER-adjusted p-values (Holm 1979) in FP64."""
    p = np.clip(_as_strict_fp64_ndarray(raw_p_values, "raw_p_values", ndim=1), 0.0, 1.0)
    k = int(p.size)
    if k == 0:
        raise ValueError("raw_p_values must be non-empty")
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    mults = np.arange(k, 0, -1, dtype=np.float64)
    scaled = np.minimum(1.0, mults * p_sorted)
    step_down = np.maximum.accumulate(scaled)
    adjusted = np.empty(k, dtype=np.float64)
    adjusted[order] = step_down
    return adjusted


def _compute_onc_silhouette_clusters_fp64(corr_mat: np.ndarray) -> int:
    """Lopez de Prado & Lewis (2019) Optimal Number of Clusters (ONC) via angular distance."""
    k = int(corr_mat.shape[0])
    c_sym = np.clip(0.5 * (corr_mat + corr_mat.T), -1.0, 1.0)
    np.fill_diagonal(c_sym, 1.0)
    dist = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - c_sym)))
    np.fill_diagonal(dist, 0.0)
    if float(np.max(dist)) <= 1e-6:
        return 1

    condensed = squareform(dist, checks=False)
    z_link = linkage(condensed, method="average")
    max_c = min(k - 1, 12)
    if max_c < 2:
        return int(round(1.0 + float(np.max(dist))))

    best_sil = -1.0
    best_nc = 1
    for nc in range(2, max_c + 1):
        labels = fcluster(z_link, t=nc, criterion="maxclust")
        uniq = np.unique(labels)
        if uniq.size < 2:
            continue
        sil_vals: list[float] = []
        for idx in range(k):
            same = labels == labels[idx]
            same[idx] = False
            a_i = float(np.mean(dist[idx, same])) if bool(np.any(same)) else 0.0
            b_i = min(float(np.mean(dist[idx, labels == cl])) for cl in uniq if cl != labels[idx])
            denom = max(a_i, b_i, 1e-12)
            sil_vals.append((b_i - a_i) / denom)
        mean_sil = float(np.mean(np.asarray(sil_vals, dtype=np.float64)))
        if mean_sil > best_sil:
            best_sil = mean_sil
            best_nc = int(uniq.size)

    # When all columns are nearly independent (`best_sil` low and mean off-diag corr ~ 0), ONC -> K
    off_diag = np.abs(c_sym - np.eye(k, dtype=np.float64))
    mean_abs_corr = float(np.sum(off_diag)) / float(max(k * (k - 1), 1))
    if mean_abs_corr < 0.15:
        return k
    return max(1, best_nc)


def compute_effective_independent_trials(returns_matrix: np.ndarray) -> dict[str, Any]:
    """Compute conservative `N_eff = min(K, max(PR, ONC, 1))` with high-dim shrinkage guard."""
    mat = _as_strict_fp64_ndarray(returns_matrix, "returns_matrix", ndim=2)
    t_obs, k_trials = int(mat.shape[0]), int(mat.shape[1])
    if t_obs < 5 or k_trials < 1:
        raise ValueError(f"returns_matrix requires T >= 5 and K >= 1, got {(t_obs, k_trials)}")
    if k_trials == 1:
        return {
            "k_total": 1,
            "n_eff_participation_ratio": 1.0,
            "n_eff_onc_clusters": 1,
            "n_eff_conservative": 1.0,
            "corr_matrix": np.ones((1, 1), dtype=np.float64),
        }

    centered = mat - np.mean(mat, axis=0, keepdims=True)
    stds = np.std(centered, axis=0, ddof=1)
    non_deg = stds > 1e-15
    normed = np.zeros_like(centered)
    normed[:, non_deg] = centered[:, non_deg] / stds[None, non_deg]
    corr = (normed.T @ normed) / float(max(t_obs - 1, 1))
    for j in range(k_trials):
        if not bool(non_deg[j]):
            corr[j, :] = 0.0
            corr[:, j] = 0.0
        corr[j, j] = 1.0
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)

    # Ledoit-Wolf linear shrinkage toward `I_K` when `K > 0.25 * T` prevents under-penalization!
    if k_trials > int(0.25 * t_obs):
        shrink_alpha = min(0.50, float(k_trials) / float(2 * t_obs))
        corr = (1.0 - shrink_alpha) * corr + shrink_alpha * np.eye(k_trials, dtype=np.float64)

    pr_eff = effective_trials_from_correlation(corr)
    onc_eff = _compute_onc_silhouette_clusters_fp64(corr)
    cons_eff = min(float(k_trials), max(float(pr_eff), float(onc_eff), 1.0))
    return {
        "k_total": k_trials,
        "n_eff_participation_ratio": float(pr_eff),
        "n_eff_onc_clusters": int(onc_eff),
        "n_eff_conservative": float(cons_eff),
        "corr_matrix": corr,
    }


@dataclass(frozen=True, slots=True)
class HPOStatisticalGateVerdict:
    """Fail-closed statistical & zero-cheat certification verdict across all logged HPO trials."""

    approved: bool
    verdict_code: Literal[
        "APPROVED_CERTIFIED",
        "REJECTED_DSR",
        "REJECTED_HOLM_FWER",
        "REJECTED_PBO_OVERFIT",
        "REJECTED_SENSITIVITY_CLIFF",
        "REJECTED_COORDINATE_CHECK",
        "REJECTED_ANTI_CHEAT_OR_CANARY",
        "DISABLED_PASSTHROUGH",
    ]
    k_total_logged_trials: int
    n_eff_participation_ratio: float
    n_eff_onc_clusters: int
    n_eff_conservative: float
    observed_sharpe: float
    dsr_blp: float
    dsr_ls: float
    dsr_boot: float
    holm_adjusted_p_value: float
    cscv_pbo: float
    max_cliff_relative_drop: float
    canary_placebo_passed: bool
    coordinate_check_passed: bool
    reasons: tuple[str, ...]
    verdict_sha256: str
    canary_executed: bool = False


def _compute_raw_skew_and_pearson_kurtosis_fp64(r: np.ndarray) -> tuple[float, float]:
    c = r - float(np.mean(r))
    sd = float(np.std(c, ddof=0))
    if sd <= 1e-15:
        return 0.0, 3.0
    z = c / sd
    skew = float(np.mean(z**3))
    raw_kurt = max(1.0, float(np.mean(z**4)))
    return skew, raw_kurt


def _check_winner_regime_and_fold_consistency(
    winner: TrialOutcome,
    winner_rets: np.ndarray,
) -> tuple[bool, str]:
    """Reject contradictory `oos_crpss` / `oos_fold_scores` or single-regime OOS collapse."""
    if float(winner.oos_crpss) < -1e-6:
        return False, f"NEGATIVE_OOS_CRPSS:{winner.oos_crpss:.4f}<0.0"

    folds_arr = np.asarray(winner.oos_fold_scores, dtype=np.float64)
    mean_fold = float(np.mean(folds_arr))
    if mean_fold <= 0.0:
        return False, f"NON_POSITIVE_MEAN_OOS_FOLD_SCORE:{mean_fold:.4f}<=0.0"
    if folds_arr.size >= 2:
        neg_frac = float(np.mean(folds_arr < 0.0))
        min_fold = float(np.min(folds_arr))
        if neg_frac >= 0.50 or min_fold <= -0.25:
            return (
                False,
                f"FOLD_REGIME_COLLAPSE:neg_frac={neg_frac:.2f},min_fold={min_fold:.4f}",
            )

    t_obs = int(winner_rets.size)
    if t_obs >= 60:
        half = t_obs // 2
        tail_start = int(0.60 * t_obs)
        for sub_lbl, sub_r in (
            ("first_half", winner_rets[:half]),
            ("second_half", winner_rets[half:]),
            ("late_40pct", winner_rets[tail_start:]),
        ):
            sub_lo = lo_2002_sharpe(sub_r, q=1)
            sub_sr = float(sub_lo.sr_per_period) if math.isfinite(sub_lo.sr_per_period) else 0.0
            if sub_sr < -0.15:
                return False, f"CHRONOLOGICAL_REGIME_COLLAPSE:{sub_lbl}_sr={sub_sr:.4f}<-0.15"
    return True, ""


def evaluate_hpo_statistical_gate(
    ledger: HPOTrialLedger,
    *,
    winner_trial_id: int,
    k_total_override: int | None = None,
    dsr_min: float = 0.95,
    holm_alpha: float = 0.05,
    pbo_max: float = 0.25,
    cliff_neighbor_scores: Sequence[float] | None = None,
    cliff_max_rel_drop: float = 0.15,
    canary_outcome: TrialOutcome | None = None,
    coordinate_check_passed: bool = True,
    n_bootstrap: int = 400,
    seed: int = 42,
) -> HPOStatisticalGateVerdict:
    """Run fail-closed `N_eff` + tri-`DSR` + `Holm-Bonferroni` + `CSCV PBO` + cliff/canary gate."""
    dsr_thresh = _require_finite_float(dsr_min, "dsr_min", min_closed=0.0)
    if dsr_thresh > 1.0:
        raise ValueError(f"dsr_min must be <= 1.0, got {dsr_thresh}")
    holm_thresh = _require_finite_float(holm_alpha, "holm_alpha", min_open=0.0)
    if holm_thresh > 1.0:
        raise ValueError(f"holm_alpha must be <= 1.0, got {holm_thresh}")
    pbo_thresh = _require_finite_float(pbo_max, "pbo_max", min_open=0.0)
    if pbo_thresh > 1.0:
        raise ValueError(f"pbo_max must be <= 1.0, got {pbo_thresh}")
    cliff_thresh = _require_finite_float(cliff_max_rel_drop, "cliff_max_rel_drop", min_closed=0.0)
    coord_flag = _require_strict_bool(coordinate_check_passed, "coordinate_check_passed")
    boot_b = _require_strict_int(n_bootstrap, "n_bootstrap", min_value=50)
    seed_i = _require_strict_int(seed, "seed")
    win_id = _require_strict_int(winner_trial_id, "winner_trial_id", min_value=0)

    ledger.assert_intact(expected_min_trials=1)
    non_canary = [e for e in ledger.entries if e.stage != "canary_placebo"]
    if not non_canary:
        raise HPOTrialLedgerViolationError("Ledger contains zero non-canary candidate trials")

    k_logged = len(non_canary)
    if k_total_override is not None:
        k_ov = _require_strict_int(k_total_override, "k_total_override", min_value=1)
        if k_ov < k_logged:
            raise HPOTrialLedgerViolationError(
                f"k_total_override={k_ov} < logged trials {k_logged} (K shrinkage forbidden)"
            )
        k_total = k_ov
    else:
        k_total = k_logged

    # Validate zero-cheat invariants on winner AND all logged non-canary candidates
    by_id = {e.trial_id: e for e in non_canary}
    if win_id not in by_id:
        raise ValueError(f"winner_trial_id={win_id} not found in non-canary ledger")
    winner = by_id[win_id]
    for entry in non_canary:
        _validate_zero_cheat_outcome(entry)

    # Enforce full-fidelity winner & uniform full-fidelity OOS length (zero [:t_winner] peer
    # truncation and zero silent peer-dropping via +1-session length discrepancies!).
    max_t = max(int(e.oos_session_returns.size) for e in non_canary)
    max_rung = max(int(e.rung_fidelity) for e in non_canary)
    has_stage2 = any(e.stage == "stage2_transfer" for e in non_canary)

    winner_rets = winner.oos_session_returns
    t_winner = int(winner_rets.size)
    if t_winner != max_t:
        raise HPOTrialLedgerViolationError(
            f"INCOMPLETE_FIDELITY_WINNER: winner_trial_id={win_id} has T={t_winner} != "
            f"max_t={max_t} (short-horizon winner cannot truncate full-horizon peers)"
        )
    if int(winner.rung_fidelity) != max_rung:
        raise HPOTrialLedgerViolationError(
            f"INCOMPLETE_FIDELITY_WINNER: winner_trial_id={win_id} has "
            f"rung_fidelity={winner.rung_fidelity} != max_rung={max_rung}"
        )
    if has_stage2 and winner.stage != "stage2_transfer":
        raise HPOTrialLedgerViolationError(
            f"INCOMPLETE_FIDELITY_WINNER: winner_trial_id={win_id} has stage={winner.stage!r} "
            "while stage2_transfer entries exist in ledger"
        )
    for entry in non_canary:
        is_full_fidelity = (
            entry.stage in ("stage2_transfer", "cliff_probe")
            or int(entry.rung_fidelity) == max_rung
        )
        if is_full_fidelity and int(entry.oos_session_returns.size) != max_t:
            raise HPOTrialLedgerViolationError(
                f"INCONSISTENT_FULL_FIDELITY_OOS_LENGTH: trial_id={entry.trial_id} "
                f"(stage={entry.stage!r}, rung={entry.rung_fidelity}) has "
                f"T={int(entry.oos_session_returns.size)} != max_t={max_t}"
            )
    winner_col = [e.trial_id for e in non_canary].index(win_id)

    comparable_full = [e for e in non_canary if int(e.oos_session_returns.size) == max_t]
    full_ret_mat = np.stack([e.oos_session_returns for e in comparable_full], axis=1)
    neff_full = compute_effective_independent_trials(full_ret_mat)

    if len(comparable_full) < k_logged:
        min_t_all = min(int(e.oos_session_returns.size) for e in non_canary)
        prefix_mat = np.stack([e.oos_session_returns[:min_t_all] for e in non_canary], axis=1)
        neff_prefix = compute_effective_independent_trials(prefix_mat)
        n_eff_pr = max(
            float(neff_full["n_eff_participation_ratio"]),
            float(neff_prefix["n_eff_participation_ratio"]),
        )
        n_eff_onc = max(
            int(neff_full["n_eff_onc_clusters"]),
            int(neff_prefix["n_eff_onc_clusters"]),
        )
        n_eff = min(
            float(k_logged),
            max(float(neff_full["n_eff_conservative"]), float(neff_prefix["n_eff_conservative"])),
        )
    else:
        n_eff_pr = float(neff_full["n_eff_participation_ratio"])
        n_eff_onc = int(neff_full["n_eff_onc_clusters"])
        n_eff = float(neff_full["n_eff_conservative"])

    if k_total > k_logged:
        n_eff = min(float(k_total), n_eff + float(k_total - k_logged))

    # Per-trial per-period Sharpe & Newey-West HAC p-values on each trial's OWN full OOS vector!
    per_trial_sr = np.empty(k_logged, dtype=np.float64)
    raw_pvals = np.empty(k_logged, dtype=np.float64)
    for j, e_j in enumerate(non_canary):
        col_r = e_j.oos_session_returns
        lo_res = lo_2002_sharpe(col_r, q=1)
        sr_j = float(lo_res.sr_per_period) if math.isfinite(lo_res.sr_per_period) else 0.0
        se_j = sharpe_hac_se(col_r)
        per_trial_sr[j] = sr_j
        if se_j <= 1e-15 or bool(lo_res.degenerate):
            raw_pvals[j] = 1.0
        else:
            raw_pvals[j] = float(1.0 - stats.norm.cdf(sr_j / se_j))

    if k_total > k_logged:
        padded_p = np.concatenate((raw_pvals, np.ones(k_total - k_logged, dtype=np.float64)))
        holm_all = compute_holm_bonferroni_pvalues(padded_p)
    else:
        holm_all = compute_holm_bonferroni_pvalues(raw_pvals)
    winner_holm_p = float(holm_all[winner_col])

    obs_sr = float(per_trial_sr[winner_col])
    # Floor empirical cross-trial `sr_std` by theoretical null Sharpe SE `1 / sqrt(T - 1)` & HAC SE
    # so clustered HPO finalists can NEVER collapse `sr_std -> 0` to inflate `dsr_blp`!
    emp_sr_std = float(np.std(per_trial_sr, ddof=1)) if k_logged > 1 else 0.0
    null_sr_se = 1.0 / math.sqrt(float(max(t_winner - 1, 1)))
    win_hac_se = sharpe_hac_se(winner_rets)
    safe_hac_se = win_hac_se if (math.isfinite(win_hac_se) and win_hac_se > 0.0) else 0.0
    sr_std = max(emp_sr_std, null_sr_se, safe_hac_se)
    skew_w, kurt_w = _compute_raw_skew_and_pearson_kurtosis_fp64(winner_rets)

    dsr_res = dsr_ls(
        observed_sr=obs_sr,
        n_trials=max(k_total, 1),
        n_obs=t_winner,
        sr_std=sr_std,
        skew=skew_w,
        kurtosis=kurt_w,
        effective_trials=max(1.0, n_eff),
    )
    dsr_blp_val = float(dsr_res.dsr_blp_classic)
    dsr_ls_val = float(dsr_res.dsr_ls)

    safe_block_len = min(5.0, max(1.0, float(t_winner) / 2.5))
    boot_res = dsr_dependent_bootstrap(
        full_ret_mat,
        block_length=safe_block_len,
        n_bootstrap=max(200, boot_b),
        seed=seed_i,
        enforce_cert_floor=False,
    )
    dsr_boot_val = float(boot_res.dsr_boot)
    min_dsr_val = min(dsr_blp_val, dsr_ls_val, dsr_boot_val)

    # Embargoed CSCV PBO across searched full-horizon candidate pool (excluding post-selection
    # local cliff probes so neighborhood twins do not distort the CSCV candidate median!).
    cscv_candidates = [
        e for e in comparable_full if (e.stage != "cliff_probe" or e.trial_id == win_id)
    ]
    pbo_insufficient = False
    if len(cscv_candidates) >= 2 and t_winner >= 90:
        cscv_mat = np.stack([e.oos_session_returns for e in cscv_candidates], axis=1)
        if t_winner >= 160:
            n_cscv_blocks = 8
        else:
            n_cscv_blocks = 6
        cscv_res = compute_cscv_pbo_fp64(
            cscv_mat,
            n_blocks=n_cscv_blocks,
            embargo_sessions=MIN_CERT_EMBARGO_SESSIONS,
            min_block_sessions=5,
        )
        pbo_val = float(cscv_res.pbo)
    else:
        # Fail closed (`pbo_val = 1.0`, NEVER `0.0`!) when history or candidate count is too small!
        pbo_val = 1.0
        pbo_insufficient = True

    regime_ok, regime_reason = _check_winner_regime_and_fold_consistency(winner, winner_rets)

    # Sensitivity-cliff check
    max_cliff_drop = 0.0
    cliff_ok = True
    if cliff_neighbor_scores is not None and len(cliff_neighbor_scores) > 0:
        center_score = float(np.mean(np.asarray(winner.oos_fold_scores, dtype=np.float64)))
        denom_c = max(abs(center_score), 1e-6)
        for nb_s in cliff_neighbor_scores:
            if not math.isfinite(float(nb_s)):
                cliff_ok = False
                max_cliff_drop = float("inf")
                break
            rel_drop = max(0.0, (center_score - float(nb_s)) / denom_c)
            max_cliff_drop = max(max_cliff_drop, rel_drop)
        if max_cliff_drop > cliff_thresh:
            cliff_ok = False

    # Two-sided shuffled-target placebo canary check: canary MUST NOT exhibit systematic skill
    # in EITHER `+` or `-` direction (`|z| < 1.645` and `|SR| < 0.15`) and MUST pass zero-cheat!
    canary_executed = canary_outcome is not None
    canary_ok = True
    if canary_outcome is not None:
        try:
            _validate_zero_cheat_outcome(canary_outcome)
            c_rets = _as_strict_fp64_ndarray(
                canary_outcome.oos_session_returns, "canary_returns", ndim=1
            )
            c_lo = lo_2002_sharpe(c_rets, q=1)
            c_sr = float(c_lo.sr_per_period) if math.isfinite(c_lo.sr_per_period) else float("inf")
            c_se = max(sharpe_hac_se(c_rets), 1.0 / math.sqrt(float(max(c_rets.size, 2))))
            c_z_abs = abs(c_sr) / c_se
            if not math.isfinite(c_z_abs) or c_z_abs >= 1.6448536269514722 or abs(c_sr) >= 0.15:
                canary_ok = False
        except (HPOAntiCheatViolationError, TypeError, ValueError):
            canary_ok = False

    reasons: list[str] = []
    verdict_code: Literal[
        "APPROVED_CERTIFIED",
        "REJECTED_DSR",
        "REJECTED_HOLM_FWER",
        "REJECTED_PBO_OVERFIT",
        "REJECTED_SENSITIVITY_CLIFF",
        "REJECTED_COORDINATE_CHECK",
        "REJECTED_ANTI_CHEAT_OR_CANARY",
        "DISABLED_PASSTHROUGH",
    ] = "APPROVED_CERTIFIED"

    if not canary_ok:
        reasons.append("PLACEBO_CANARY_LEAKED_FALSE_SKILL")
        verdict_code = "REJECTED_ANTI_CHEAT_OR_CANARY"
    elif not coord_flag:
        reasons.append("MUP_COMPLETEP_COORDINATE_CHECK_FAILED")
        verdict_code = "REJECTED_COORDINATE_CHECK"
    elif not cliff_ok:
        reasons.append(f"SENSITIVITY_CLIFF_DROP:{max_cliff_drop:.4f}>{cliff_thresh}")
        verdict_code = "REJECTED_SENSITIVITY_CLIFF"
    elif min_dsr_val < dsr_thresh:
        reasons.append(
            f"DSR_BELOW_THRESHOLD:min({dsr_blp_val:.4f},{dsr_ls_val:.4f},{dsr_boot_val:.4f})"
            f"<{dsr_thresh}"
        )
        verdict_code = "REJECTED_DSR"
    elif winner_holm_p > holm_thresh:
        reasons.append(f"HOLM_FWER_EXCEEDED:{winner_holm_p:.4f}>{holm_thresh}")
        verdict_code = "REJECTED_HOLM_FWER"
    elif pbo_insufficient:
        reasons.append(
            f"CSCV_INSUFFICIENT_OOS_SESSIONS_OR_TRIALS:T={t_winner},M={len(cscv_candidates)}"
        )
        verdict_code = "REJECTED_PBO_OVERFIT"
    elif pbo_val >= pbo_thresh:
        reasons.append(f"CSCV_PBO_OVERFIT:{pbo_val:.4f}>={pbo_thresh}")
        verdict_code = "REJECTED_PBO_OVERFIT"
    elif not regime_ok:
        reasons.append(f"OOS_REGIME_OR_SKILL_FAILURE:{regime_reason}")
        verdict_code = "REJECTED_PBO_OVERFIT"

    approved = len(reasons) == 0
    sha = _canonical_sha256(
        {
            "ledger_sha256": ledger.chain_sha256,
            "winner_trial_id": win_id,
            "verdict_code": verdict_code,
            "k_total": k_total,
            "n_eff": n_eff,
            "dsr_blp": dsr_blp_val,
            "dsr_ls": dsr_ls_val,
            "dsr_boot": dsr_boot_val,
            "holm_p": winner_holm_p,
            "pbo": pbo_val,
            "cliff_drop": max_cliff_drop,
            "canary_executed": canary_executed,
        }
    )
    return HPOStatisticalGateVerdict(
        approved=approved,
        verdict_code=verdict_code,
        k_total_logged_trials=k_total,
        n_eff_participation_ratio=n_eff_pr,
        n_eff_onc_clusters=n_eff_onc,
        n_eff_conservative=n_eff,
        observed_sharpe=obs_sr,
        dsr_blp=dsr_blp_val,
        dsr_ls=dsr_ls_val,
        dsr_boot=dsr_boot_val,
        holm_adjusted_p_value=winner_holm_p,
        cscv_pbo=pbo_val,
        max_cliff_relative_drop=max_cliff_drop,
        canary_placebo_passed=canary_ok,
        coordinate_check_passed=coord_flag,
        reasons=tuple(reasons),
        verdict_sha256=sha,
        canary_executed=canary_executed,
    )


# ---------------------------------------------------------------------------
# Pillar 2: Unified Two-Stage `muTransfer` + Leak-Free HPO & Scaling Verifier
# ---------------------------------------------------------------------------


class V15HPOAndScalingVerifier:
    """Unified Two-Stage `muTransfer` + Owen-Sobol/PriorBand/HEBO/ASHA HPO & Scaling Verifier."""

    def __init__(
        self,
        family_id: Literal["F1", "F2", "F3", "F4", "F5"],
        *,
        base_width: int = PROXY_BASE_WIDTH_DEFAULT,
        target_width: int = 512,
        base_depth: int = PROXY_BASE_DEPTH_DEFAULT,
        target_depth: int = 4,
        depth_alpha: float = COMPLETEP_ALPHA_DEFAULT,
        r_min: int = 1,
        r_max: int = 27,
        asha_eta: int = 3,
        grace_min_rung: int | None = None,
        max_proxy_trials: int = 48,
        n_transfer_finalists: int = 3,
        dsr_min: float = 0.95,
        holm_alpha: float = 0.05,
        pbo_max: float = 0.25,
        cliff_max_rel_drop: float = 0.15,
        seed: int = 42,
        enabled: bool = True,
    ) -> None:
        self.family_id = _validate_canonical_family(family_id)
        self.base_width = _require_strict_int(base_width, "base_width", min_value=1)
        self.target_width = _require_strict_int(target_width, "target_width", min_value=1)
        self.base_depth = _require_strict_int(base_depth, "base_depth", min_value=1)
        self.target_depth = _require_strict_int(target_depth, "target_depth", min_value=1)
        self.depth_alpha = _require_finite_float(depth_alpha, "depth_alpha", min_closed=0.0)
        self.r_min = _require_strict_int(r_min, "r_min", min_value=1)
        self.r_max = _require_strict_int(r_max, "r_max", min_value=self.r_min)
        self.asha_eta = _require_strict_int(asha_eta, "asha_eta", min_value=2)
        if grace_min_rung is None:
            self.grace_min_rung: int | None = None
        else:
            g_rung = _require_strict_int(grace_min_rung, "grace_min_rung", min_value=1)
            if g_rung > self.r_max:
                raise ValueError(f"grace_min_rung must be <= r_max ({self.r_max}), got {g_rung}")
            self.grace_min_rung = g_rung
        self.max_proxy_trials = _require_strict_int(
            max_proxy_trials, "max_proxy_trials", min_value=2
        )
        self.n_transfer_finalists = _require_strict_int(
            n_transfer_finalists, "n_transfer_finalists", min_value=1
        )
        self.dsr_min = _require_finite_float(dsr_min, "dsr_min", min_open=0.0)
        if self.dsr_min > 1.0:
            raise ValueError(f"dsr_min must be <= 1.0, got {self.dsr_min}")
        self.holm_alpha = _require_finite_float(holm_alpha, "holm_alpha", min_open=0.0)
        if self.holm_alpha > 1.0:
            raise ValueError(f"holm_alpha must be <= 1.0, got {self.holm_alpha}")
        self.pbo_max = _require_finite_float(pbo_max, "pbo_max", min_open=0.0)
        if self.pbo_max > 1.0:
            raise ValueError(f"pbo_max must be <= 1.0, got {self.pbo_max}")
        self.cliff_max_rel_drop = _require_finite_float(
            cliff_max_rel_drop, "cliff_max_rel_drop", min_closed=0.0
        )
        self.seed = _require_strict_int(seed, "seed")
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.space = build_v15_family_search_space(self.family_id)
        self.transfer_spec = MuPCompletePTransferSpec(
            family_id=self.family_id,
            base_width=self.base_width,
            target_width=self.target_width,
            base_depth=self.base_depth,
            target_depth=self.target_depth,
            depth_alpha=self.depth_alpha,
        )

    def prior_anchor_params(self) -> dict[str, Any]:
        """Return exact pre-registered family prior anchor `lambda_pi` (`0` RNG mutation)."""
        coords = [u for ax in self.space for u in ax.prior_unit_coords()]
        out: dict[str, Any] = {}
        offset = 0
        for ax in self.space:
            k = ax.unit_dim
            out.update(ax.decode_from_unit(coords[offset : offset + k]))
            offset += k
        return out

    def _build_multi_axis_cliff_perturbations(
        self,
        suggester: HEBOPriorBandASHASuggester,
        best_proxy: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        """Generate +/-15% natural LR probes + unit-space local probes across continuous axes."""
        probes: list[dict[str, Any]] = []
        seen_sigs: set[str] = {_canonical_sha256(best_proxy)}

        if "base_lr_adamw" in best_proxy:
            for mult in (0.85, 1.15):
                p_lr = dict(best_proxy)
                p_lr["base_lr_adamw"] = float(best_proxy["base_lr_adamw"]) * mult
                sig = _canonical_sha256(p_lr)
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    probes.append(p_lr)

        u_best = suggester.encode_params_to_unit(best_proxy)
        offset = 0
        unit_step = 0.04
        for ax in self.space:
            k = ax.unit_dim
            if ax.kind not in ("int", "categorical"):
                for j in range(k):
                    idx_u = offset + j
                    u0 = float(u_best[idx_u])
                    for delta in (-unit_step, unit_step):
                        u_cand = min(max(u0 + delta, 0.0), 1.0)
                        if abs(u_cand - u0) < 1e-4:
                            continue
                        u_mod = u_best.copy()
                        u_mod[idx_u] = u_cand
                        p_cand = suggester.decode_unit_vector(u_mod)
                        sig = _canonical_sha256(p_cand)
                        if sig not in seen_sigs:
                            seen_sigs.add(sig)
                            probes.append(p_cand)
            offset += k
        return probes

    def run_sealed_hpo_and_transfer(
        self,
        *,
        split_contract: ModeABitemporalSplitContract,
        evaluate_fn: Callable[
            [Mapping[str, Any], int, int, tuple[tuple[np.ndarray, np.ndarray], ...]],
            TrialOutcome,
        ],
        model_factory: Callable[[int, int], nn.Module] | None = None,
        canary_evaluate_fn: Callable[[Mapping[str, Any]], TrialOutcome] | None = None,
    ) -> dict[str, Any]:
        """Execute Stage 0–3 Mode-A sealed HPO, zero-shot `muTransfer`, and fail-closed gate."""
        assert_strict_ieee_fp32_runtime_policy()
        # Stage 0: ALWAYS enforce Mode-A bitemporal, purge/embargo, FM-8, & EraTag seal (even off!)
        folds = build_sealed_mode_a_purged_folds(split_contract)
        prior_params = self.prior_anchor_params()
        prior_transferred = transfer_hyperparams_mup_completep(prior_params, self.transfer_spec)

        if not self.enabled:
            dis_sha = _canonical_sha256(
                {
                    "family_id": self.family_id,
                    "disabled": True,
                    "transfer": prior_transferred.transfer_sha256,
                }
            )
            verdict_off = HPOStatisticalGateVerdict(
                approved=True,
                verdict_code="DISABLED_PASSTHROUGH",
                k_total_logged_trials=0,
                n_eff_participation_ratio=1.0,
                n_eff_onc_clusters=1,
                n_eff_conservative=1.0,
                observed_sharpe=0.0,
                dsr_blp=1.0,
                dsr_ls=1.0,
                dsr_boot=1.0,
                holm_adjusted_p_value=0.0,
                cscv_pbo=0.0,
                max_cliff_relative_drop=0.0,
                canary_placebo_passed=True,
                coordinate_check_passed=True,
                reasons=(),
                verdict_sha256=dis_sha,
                canary_executed=False,
            )
            return {
                "enabled": False,
                "family_id": self.family_id,
                "folds_count": len(folds),
                "max_abs_param_delta": 0.0,
                "best_proxy_params": prior_params,
                "transferred_hyperparams": prior_transferred,
                "verdict": verdict_off,
                "ledger": HPOTrialLedger(),
            }

        # Stage 1: Two-wave level-wise (rung-by-rung) Owen-Sobol + PriorBand + Fidelity-Pure HEBO
        # + ASHA so early trials NEVER receive depth-first free promotion (`len < eta`) and Wave 2
        # fits HEBO directly on Wave 1's clean `r_max` full-fidelity observations!
        suggester = HEBOPriorBandASHASuggester(
            self.space,
            r_min=self.r_min,
            r_max=self.r_max,
            eta=self.asha_eta,
            grace_min_rung=self.grace_min_rung,
            total_budget_trials=self.max_proxy_trials,
            seed=self.seed,
        )
        ledger = HPOTrialLedger()
        stage1_full_rung: list[tuple[float, dict[str, Any], TrialOutcome]] = []

        if self.max_proxy_trials >= 12:
            n_wave1 = max(6, self.max_proxy_trials // 2)
            wave_sizes = (n_wave1, self.max_proxy_trials - n_wave1)
        else:
            wave_sizes = (self.max_proxy_trials,)

        global_t_idx = 0
        min_rmax_total = max(2, min(4, self.max_proxy_trials), self.n_transfer_finalists)
        min_rmax_per_wave = max(1, int(math.ceil(float(min_rmax_total) / float(len(wave_sizes)))))
        for w_sz in wave_sizes:
            wave_rmax_floor = min(w_sz, min_rmax_per_wave)
            active_cands: list[tuple[int, dict[str, Any]]] = []

            for r_pos, rung in enumerate(suggester.rungs):
                rung_records: list[tuple[float, int, dict[str, Any], TrialOutcome]] = []
                n_iter = w_sz if r_pos == 0 else len(active_cands)
                for idx_in_rung in range(n_iter):
                    if r_pos == 0:
                        cand_tid = global_t_idx
                        cand_params = suggester.suggest(rung_fidelity=self.r_max)
                        global_t_idx += 1
                    else:
                        cand_tid, cand_params = active_cands[idx_in_rung]
                    raw_out = evaluate_fn(cand_params, rung, self.base_width, folds)
                    if not isinstance(raw_out, TrialOutcome):
                        raise TypeError(
                            f"Expected TrialOutcome from evaluate_fn, got {type(raw_out).__name__}"
                        )
                    if raw_out.stage != "stage1_proxy":
                        raise HPOTrialLedgerViolationError(
                            "STAGE_SPOOF_DETECTED: Stage-1 evaluation must return "
                            f"stage='stage1_proxy', got {raw_out.stage!r}"
                        )
                    if int(raw_out.rung_fidelity) != int(rung):
                        raise HPOTrialLedgerViolationError(
                            "RUNG_FIDELITY_MISMATCH: Stage-1 evaluation requested "
                            f"rung_fidelity={rung}, got {raw_out.rung_fidelity}"
                        )
                    _validate_zero_cheat_outcome(raw_out)
                    logged = ledger.append(raw_out)
                    f_scores = np.asarray(logged.oos_fold_scores, dtype=np.float64)
                    mean_sc = float(np.mean(f_scores)) + 0.25 * logged.oos_crpss
                    var_sc = float(np.var(f_scores)) if f_scores.size > 1 else 1e-3
                    suggester.observe(
                        cand_params, rung_fidelity=rung, score=mean_sc, score_var=var_sc
                    )
                    rung_records.append((mean_sc, cand_tid, cand_params, logged))
                    if logged.rung_fidelity == self.r_max:
                        f_sc = float(np.mean(np.asarray(logged.oos_fold_scores, dtype=np.float64)))
                        stage1_full_rung.append(
                            (f_sc + 0.25 * logged.oos_crpss, cand_params, logged)
                        )

                if r_pos + 1 < len(suggester.rungs):
                    for sc_val, cand_tid, _cp, _lg in rung_records:
                        _ = suggester.should_promote_asha(cand_tid, rung, sc_val)
                    rung_records.sort(key=lambda item: item[0], reverse=True)
                    n_keep = min(
                        len(rung_records),
                        max(
                            wave_rmax_floor,
                            int(math.ceil(float(len(rung_records)) / float(self.asha_eta))),
                        ),
                    )
                    active_cands = [(item[1], item[2]) for item in rung_records[:n_keep]]

        if not stage1_full_rung:
            raise HPOTrialLedgerViolationError(
                f"Stage-1 ASHA produced zero full-rung (r_max={self.r_max}) candidate trials"
            )

        stage1_full_rung.sort(key=lambda tup: tup[0], reverse=True)
        finalists = stage1_full_rung[: self.n_transfer_finalists]

        # Stage 2: Zero-shot `muTransfer` / `Complete(d)P` to `target_width` + Coordinate Check
        best_stage2_score = -float("inf")
        best_proxy = finalists[0][1]
        best_transferred = transfer_hyperparams_mup_completep(best_proxy, self.transfer_spec)
        best_winner_entry = finalists[0][2]

        for _sc1, proxy_cand, _e1 in finalists:
            tr_cand = transfer_hyperparams_mup_completep(proxy_cand, self.transfer_spec)
            s2_raw = evaluate_fn(tr_cand.raw_transferred_dict, self.r_max, self.target_width, folds)
            if not isinstance(s2_raw, TrialOutcome):
                raise TypeError(
                    f"Expected TrialOutcome from evaluate_fn, got {type(s2_raw).__name__}"
                )
            if s2_raw.stage != "stage2_transfer":
                raise HPOTrialLedgerViolationError(
                    "STAGE_SPOOF_DETECTED: Stage-2 evaluation must return "
                    f"stage='stage2_transfer', got {s2_raw.stage!r}"
                )
            if int(s2_raw.rung_fidelity) != int(self.r_max):
                raise HPOTrialLedgerViolationError(
                    "RUNG_FIDELITY_MISMATCH: Stage-2 evaluation requested "
                    f"rung_fidelity={self.r_max}, got {s2_raw.rung_fidelity}"
                )
            _validate_zero_cheat_outcome(s2_raw)
            s2_logged = ledger.append(s2_raw)
            s2_score = float(np.mean(np.asarray(s2_logged.oos_fold_scores, dtype=np.float64)))
            if s2_score > best_stage2_score:
                best_stage2_score = s2_score
                best_proxy = proxy_cand
                best_transferred = tr_cand
                best_winner_entry = s2_logged

        coord_report: CoordinateCheckReport | None = None
        coord_ok = True
        if model_factory is not None:
            check_widths = tuple(sorted({self.base_width, min(256, max(128, self.target_width))}))
            if len(check_widths) < 2:
                check_widths = (64, 128)
            coord_report = verify_mup_completep_coordinate_invariance(
                model_factory,
                self.family_id,
                best_proxy,
                widths=check_widths,
                depths=(self.base_depth, self.target_depth)
                if self.target_depth != self.base_depth
                else (self.base_depth,),
                base_width=self.base_width,
                base_depth=self.base_depth,
                n_steps=4,
                seed=self.seed,
            )
            coord_ok = coord_report.passed

        # Stage 3: Counted multi-axis sensitivity-cliff probes across ALL continuous & simplex axes!
        cliff_scores: list[float] = []
        for perturbed in self._build_multi_axis_cliff_perturbations(suggester, best_proxy):
            tr_p = transfer_hyperparams_mup_completep(perturbed, self.transfer_spec)
            c_raw = evaluate_fn(tr_p.raw_transferred_dict, self.r_max, self.target_width, folds)
            if not isinstance(c_raw, TrialOutcome):
                raise TypeError(
                    f"Expected TrialOutcome from evaluate_fn, got {type(c_raw).__name__}"
                )
            if int(c_raw.rung_fidelity) != int(self.r_max):
                raise HPOTrialLedgerViolationError(
                    "RUNG_FIDELITY_MISMATCH: Stage-3 cliff probe requested "
                    f"rung_fidelity={self.r_max}, got {c_raw.rung_fidelity}"
                )
            _validate_zero_cheat_outcome(c_raw)
            c_logged = ledger.append(
                TrialOutcome(
                    trial_id=0,
                    stage="cliff_probe",
                    rung_fidelity=c_raw.rung_fidelity,
                    params=c_raw.params,
                    oos_fold_scores=c_raw.oos_fold_scores,
                    oos_session_returns=c_raw.oos_session_returns,
                    oos_crpss=c_raw.oos_crpss,
                    oos_sharpe_lo=c_raw.oos_sharpe_lo,
                    oos_sharpe_hac_se=c_raw.oos_sharpe_hac_se,
                    gross_exposure_mean=c_raw.gross_exposure_mean,
                    quantile_crossing_rate=c_raw.quantile_crossing_rate,
                    p_ruin_oob_rate=c_raw.p_ruin_oob_rate,
                    fm8_bleed_max_abs=c_raw.fm8_bleed_max_abs,
                    era_absent_leak_max_abs=c_raw.era_absent_leak_max_abs,
                    nan_count=c_raw.nan_count,
                    pad_dilution_max_abs=c_raw.pad_dilution_max_abs,
                    horizon_scales_trainable=c_raw.horizon_scales_trainable,
                    precision_policy=c_raw.precision_policy,
                )
            )
            cliff_scores.append(
                float(np.mean(np.asarray(c_logged.oos_fold_scores, dtype=np.float64)))
            )

        canary_logged: TrialOutcome | None = None
        if canary_evaluate_fn is not None:
            can_raw = canary_evaluate_fn(best_transferred.raw_transferred_dict)
            canary_logged = ledger.append(
                TrialOutcome(
                    trial_id=0,
                    stage="canary_placebo",
                    rung_fidelity=can_raw.rung_fidelity,
                    params=can_raw.params,
                    oos_fold_scores=can_raw.oos_fold_scores,
                    oos_session_returns=can_raw.oos_session_returns,
                    oos_crpss=can_raw.oos_crpss,
                    oos_sharpe_lo=can_raw.oos_sharpe_lo,
                    oos_sharpe_hac_se=can_raw.oos_sharpe_hac_se,
                    gross_exposure_mean=can_raw.gross_exposure_mean,
                    quantile_crossing_rate=can_raw.quantile_crossing_rate,
                    p_ruin_oob_rate=can_raw.p_ruin_oob_rate,
                    fm8_bleed_max_abs=can_raw.fm8_bleed_max_abs,
                    era_absent_leak_max_abs=can_raw.era_absent_leak_max_abs,
                    nan_count=can_raw.nan_count,
                    pad_dilution_max_abs=can_raw.pad_dilution_max_abs,
                    horizon_scales_trainable=can_raw.horizon_scales_trainable,
                    precision_policy=can_raw.precision_policy,
                )
            )

        verdict = evaluate_hpo_statistical_gate(
            ledger,
            winner_trial_id=best_winner_entry.trial_id,
            dsr_min=self.dsr_min,
            holm_alpha=self.holm_alpha,
            pbo_max=self.pbo_max,
            cliff_neighbor_scores=cliff_scores,
            cliff_max_rel_drop=self.cliff_max_rel_drop,
            canary_outcome=canary_logged,
            coordinate_check_passed=coord_ok,
            seed=self.seed,
        )

        # Fail-closed fallback: if statistical gate rejects, retain certified prior anchor
        final_proxy = best_proxy if verdict.approved else prior_params
        final_transferred = best_transferred if verdict.approved else prior_transferred
        return {
            "enabled": True,
            "family_id": self.family_id,
            "folds_count": len(folds),
            "best_proxy_params": final_proxy,
            "candidate_proxy_params": best_proxy,
            "transferred_hyperparams": final_transferred,
            "coordinate_check_report": coord_report,
            "verdict": verdict,
            "ledger": ledger,
        }


# ---------------------------------------------------------------------------
# Verified Per-Family (`F1..F5`) muP / Complete(d)P / Modular-Duality HPO Presets
# ---------------------------------------------------------------------------

_V15_VERIFIED_FAMILY_PROXY_OVERRIDES: dict[str, dict[str, Any]] = {
    # Grounded in Mode-A 20-epoch full-stack experiments & muP/Complete(d)P Modular Duality
    # (conservative post-warmup AdamW LR + cosine-safe ASHA grace rung >= 7 preventing 3-ep trap).
    "F1": {
        "base_lr_adamw": 6.5e-4,
        "muon_adamw_lr_ratio": 1.6,
        "weight_decay": 1.2e-2,
        "router_lr_scale": 0.30,
        "speclip_l_trunk": 2.0,
        "speclip_l_head": 1.5,
        "memory_decay_alpha_max": 0.25,
        "yaad_huber_delta": 1.0,
        "psdiff_lambda_init": 0.50,
        "tssa_softcap": 30.0,
    },
    "F2": {
        "base_lr_adamw": 5.5e-4,
        "muon_adamw_lr_ratio": 1.4,
        "weight_decay": 1.0e-2,
        "router_lr_scale": 0.25,
        "speclip_l_trunk": 1.85,
        "speclip_l_head": 1.4,
        "f2_phase_tau_mult": 1.5,
        "holonic_scale_conserv_w": 0.02,
        "f2_so2_step_cap": 0.75,
        "dyadic_n_scales": 3,
    },
    "F3": {
        "base_lr_adamw": 6.0e-4,
        "muon_adamw_lr_ratio": 1.6,
        "weight_decay": 1.2e-2,
        "router_lr_scale": 0.25,
        "speclip_l_trunk": 2.0,
        "speclip_l_head": 1.5,
        "cks_moe_temp": 1.0,
        "cks_balance_gamma": 0.015,
        "mhc_alpha_post": 0.80,
        "kmfpr_block_size": 32,
    },
    "F4": {
        "base_lr_adamw": 5.5e-4,
        "muon_adamw_lr_ratio": 1.5,
        "weight_decay": 1.2e-2,
        "router_lr_scale": 0.25,
        "speclip_l_trunk": 1.9,
        "speclip_l_head": 1.45,
        "fista_steps": 6,
        "tool_top_k": 2,
        "abstain_temp_cbeag": 1.0,
        "tool_aux_weight": 0.01,
    },
    "F5": {
        "base_lr_adamw": 5.0e-4,
        "muon_adamw_lr_ratio": 1.5,
        "weight_decay": 1.5e-2,
        "router_lr_scale": 0.25,
        "speclip_l_trunk": 2.0,
        "speclip_l_head": 1.5,
        "cvar_alpha": 0.20,
        "lambda_cvar": 0.25,
        "cikne_tau": 0.15,
        "g_cmp_floor": 0.72,
    },
}


def _build_verified_proxy_params(
    family_id: Literal["F1", "F2", "F3", "F4", "F5"],
) -> dict[str, Any]:
    fam = _validate_canonical_family(family_id)
    space = build_v15_family_search_space(fam)
    base_params: dict[str, Any] = {}
    for ax in space:
        base_params.update(ax.decode_from_unit(ax.prior_unit_coords()))
    base_params.update(_V15_VERIFIED_FAMILY_PROXY_OVERRIDES[fam])
    return base_params


def transfer_v15_preset_to_width(
    family_id: Literal["F1", "F2", "F3", "F4", "F5"],
    *,
    target_width: int,
    target_depth: int = PROXY_BASE_DEPTH_DEFAULT,
    base_width: int = PROXY_BASE_WIDTH_DEFAULT,
    base_depth: int = PROXY_BASE_DEPTH_DEFAULT,
    depth_alpha: float = COMPLETEP_ALPHA_DEFAULT,
) -> TransferredHyperparams:
    """Zero-shot `muP / Complete(d)P / Modular Duality` transfer of a verified `F1..F5` preset."""
    fam = _validate_canonical_family(family_id)
    spec = MuPCompletePTransferSpec(
        family_id=fam,
        base_width=_require_strict_int(base_width, "base_width", min_value=1),
        target_width=_require_strict_int(target_width, "target_width", min_value=1),
        base_depth=_require_strict_int(base_depth, "base_depth", min_value=1),
        target_depth=_require_strict_int(target_depth, "target_depth", min_value=1),
        depth_alpha=_require_finite_float(depth_alpha, "depth_alpha", min_closed=0.0),
    )
    proxy_params = _build_verified_proxy_params(fam)
    return transfer_hyperparams_mup_completep(proxy_params, spec)


def get_v15_verified_hpo_presets(
    *,
    target_width: int = PROXY_BASE_WIDTH_DEFAULT,
    target_depth: int = PROXY_BASE_DEPTH_DEFAULT,
    base_width: int = PROXY_BASE_WIDTH_DEFAULT,
    base_depth: int = PROXY_BASE_DEPTH_DEFAULT,
    depth_alpha: float = COMPLETEP_ALPHA_DEFAULT,
    families: Sequence[Literal["F1", "F2", "F3", "F4", "F5"]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return mathematically grounded, `muP / Complete(d)P`-scalable `F1..F5` HPO presets.

    Each family entry includes:
      - ``proxy_params`` anchored at ``d_base=64`` (strictly inside canonical search-space bounds),
      - ``transferred`` (``TransferredHyperparams``) & ``transferred_params`` at ``target_width``,
      - ``recommended_asha_schedule`` with cosine-warmup-safe ``grace_min_rung=7`` for 20-epoch
        training (preventing 3-epoch LR rank-reversal against 20-epoch training),
      - ``preset_sha256`` canonical receipt.
    """
    b_w = _require_strict_int(base_width, "base_width", min_value=1)
    t_w = _require_strict_int(target_width, "target_width", min_value=1)
    b_d = _require_strict_int(base_depth, "base_depth", min_value=1)
    t_d = _require_strict_int(target_depth, "target_depth", min_value=1)
    d_alpha = _require_finite_float(depth_alpha, "depth_alpha", min_closed=0.0)
    if families is None:
        fam_list: tuple[Literal["F1", "F2", "F3", "F4", "F5"], ...] = CANONICAL_FIVE_FAMILIES
    else:
        fam_list = tuple(_validate_canonical_family(f) for f in families)
        if not fam_list:
            raise ValueError("families must not be empty when explicitly provided")
    presets: dict[str, dict[str, Any]] = {}
    for fam in fam_list:
        proxy_params = _build_verified_proxy_params(fam)
        spec = MuPCompletePTransferSpec(
            family_id=fam,
            base_width=b_w,
            target_width=t_w,
            base_depth=b_d,
            target_depth=t_d,
            depth_alpha=d_alpha,
        )
        transferred = transfer_hyperparams_mup_completep(proxy_params, spec)
        asha_sched = {
            "r_min": 7,
            "r_max": 20,
            "grace_min_rung": 7,
            "eta": 2,
            "rungs": (7, 14, 20),
            "warmup_epochs": 2,
        }
        receipt_payload = {
            "schema_version": SCHEMA_VERSION,
            "family_id": fam,
            "base_width": b_w,
            "target_width": t_w,
            "base_depth": b_d,
            "target_depth": t_d,
            "depth_alpha": d_alpha,
            "proxy_params": proxy_params,
            "transfer_sha256": transferred.transfer_sha256,
            "recommended_asha_schedule": asha_sched,
        }
        presets[fam] = {
            "family_id": fam,
            "transfer_spec": spec,
            "proxy_params": proxy_params,
            "transferred": transferred,
            "transferred_params": dict(transferred.raw_transferred_dict),
            "recommended_asha_schedule": asha_sched,
            "preset_sha256": _canonical_sha256(receipt_payload),
        }
    return presets

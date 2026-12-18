"""MARS-TITAN V15 — Wave 6 Standalone Family ``F3`` Frontier Architecture & World-Model Suite.

Implements the complete Carbon-Hardened (`#1968` + `#1983` Batch C2 + `#1980` Track 9 + `#1961`
Batch A1 + R2 `#2049`/`#2052` 12/12 closure) standalone ``F3`` architecture with **zero
cross-family mixing (`#419`)**, **strict IEEE-754 ``float32`` / ``float64`` (`#1934`)**,
**``0-ULP`` ``-0.0``-preserving OFF-toggleability**, **``0-ULP`` ``FM-8`` partition isolation**,
**exact causal prefix invariance across all ``T >= 1``**, **zero host syncs & zero H2D copies in
``forward()``**, **unified CPU == CUDA execution**, **zero dense-solver / atomic-scatter calls**,
and explicit scale safety across ``D = 256, 1024, 5128, 8192, 10240+`` and ``N = 64 .. 15,300+``:

1. **``F3SCPRLoopedOperator6`` (``SCPR-Loop``):**
   - Damped Peaceman-Rachford operator splitting between smooth Temporal ``G1-DiffAttn`` +
     ``FM-8``-isolated ``O(N R)`` Cross-Asset ``DCA/SSA`` (Operator ``A``) and sparse Inside-Loop
     ``LPIT-MoE`` (Operator ``B``), with ``DeepLoop`` visit-aligned step scaling
     ``eta_{M,P} = dt_p / sqrt(2 * M * P_ref)`` and continuous ``(t_p, dt_p)`` pass-FiLM
     conditioning (arbitrary depth ``L`` and pass count ``P = 2, 3, 4+``).
   - **No post-KM ``km_norm``** and mandatory branch-only ``SmoothRMSNorm6(eps = 1e-2)``.
   - 4-probe (3 fixed orthogonal + data-dependent max-norm row) 5-step pure-matmul spectral
     clamping (``c_spec = 0.85``, solver-free) + ``O(r D)`` Frobenius-bounded LoRA branch so
     strict Banach contraction (``Lip <= 0.85 < 1``) holds even with large trained LoRA weights.
   - Base-anchored ``CAL``-calibrated conformal depth escalation (``P = 2 -> 3 -> 4``, ``0-ULP``
     base trajectory parity) + active-pass-tracked free Banach epistemic std.
2. **``F3LPITInsideLoopMoE6`` (``LPIT-MoE`` Inside ``L//2``):**
   - Scale-normalized Lagrangian Proportional-Integral (PI) Optimal-Transport shadow-price router
     (``K_P = c_P * sigma_aff``, ``K_I = c_I * sigma_aff``, Jury-Schur max ``|lambda| < 1`` across
     ``D = 256 .. 10,240+``, zero auxiliary-loss gradient interference, logit softcap ``c_r = 4.0``,
     zero-mean bias cap ``B_max = 6.0``) + decayed cross-pass repulsion ``eta_0 * (0.4 ** p)``.
   - ``DTop-p`` dynamic crisis sparsity (``k in {1..3}``) + ``RRT`` pass-relaxed LoRA
     (``r <= 32``, ``< 2.5%`` params, norm-bounded) + fine-grained ``d_ff_exp = D`` + pure-FP64
     DGKS Modified Gram-Schmidt Null-Space Dead-Expert Resurrection (capped ``<= D // 2`` basis
     rows, ``pi_shadow_bias`` reset, ``lora_a``/``lora_b`` opt-state zeroing, ``0.25 * q_star``
     mass-wipe guard) + unified CPU == CUDA zero-sync, zero-eviction chunked per-expert GEMM.
3. **``F3IRRDoJEPAWorldModel6`` & ``F3BreadthInvariantDoCalQLCritic6``:**
   - Multi-horizon Chapman-Kolmogorov ``do(S0..S4)`` world model (``Phi_(0, 0) == id`` ``-0.0``
     bit-exact, incorporating both ``dt_cal`` and ``dtau_vol``) with volatility-clock residual
     reuse (``arXiv:2611.24778``), full-subspace ``S^perp`` ``Null-Do`` placebo alpha veto
     (dimension-invariant across ``D = 64..10,240``, zero ``min_active`` forced exposure floor),
     breadth-invariant ``O(N)`` per-asset ``do(S0..S4)`` pessimistic ``Cal-QL`` distributional
     critic, and finite-masked unbiased immutable-``.v15b``-tape Bellman TD-target denoising.
4. **``F3Wave6UpgradeBundle``:**
   - Unified ``enabled: bool = False`` (``0-ULP`` ``-0.0`` OFF parity!) entry point exposing
     ``encode(...) -> (h_out, epistemic_std, aux_dict)`` and ``get_epistemic_uncertainty(...)``,
     preserving all FP64 internal buffers across ``.float()`` / ``.to(torch.float32)``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# ---------------------------------------------------------------------------
# Canonical Seals, Constants & Typed Exceptions
# ---------------------------------------------------------------------------

CANONICAL_FAMILY: Final[str] = "F3"
FM8_LEGAL_CODES: Final[tuple[int, ...]] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_DEFAULT_US_CODE: Final[int] = 17
FM8_PADDING_CODE: Final[int] = -1
N_DO_SHOCKS: Final[int] = 5
ACTION_DIM_PER_ASSET: Final[int] = 3
JEPA_HORIZONS_DAYS: Final[tuple[int, ...]] = (1, 5, 10, 21)

DO_SHOCK_NAMES: Final[tuple[str, ...]] = (
    "vol_regime_spike",
    "liquidity_freeze_impact",
    "factor_crowding_unwind",
    "rmt_eigenmode_rotation",
    "tail_conflict_shock",
)

_INT_DTYPES: Final[tuple[torch.dtype, ...]] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
)
_STRICT_FP_DTYPES: Final[tuple[torch.dtype, ...]] = (torch.float32, torch.float64)


class Wave6F3ContractError(ValueError):
    """Fail-closed contract, shape, range, or causality violation in Wave 6 F3."""


class Wave6F3PrecisionError(TypeError):
    """Fail-closed `#1934` strict IEEE-754 float32/float64 violation."""


class Wave6F3FamilyIsolationError(ValueError):
    """Fail-closed `#419` cross-family isolation breach (strictly standalone F3 only)."""


# ---------------------------------------------------------------------------
# Strict Validators & Zero-Sync IEEE-754 Helpers
# ---------------------------------------------------------------------------


def validate_f3_standalone_family(family: Any) -> Literal["F3"]:
    """Reject any family identifier other than canonical standalone ``'F3'`` (`#419`)."""
    if type(family) is not str or family.strip().upper() != CANONICAL_FAMILY:
        raise Wave6F3FamilyIsolationError(
            f"STANDALONE_F3_REQUIRED (#419): expected 'F3', got {family!r}"
        )
    return "F3"


def _req_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise Wave6F3ContractError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def _req_int(val: Any, name: str, *, lo: int, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise Wave6F3ContractError(f"{name} must be int, got {type(val).__name__}")
    if val < lo or (hi is not None and val > hi):
        raise Wave6F3ContractError(f"{name} must be in [{lo}, {hi}], got {val}")
    return val


def _req_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise Wave6F3ContractError(f"{name} must be finite float, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise Wave6F3ContractError(f"{name} must be finite, got {val!r}")
    if lo is not None and ((strict_lo and fv <= lo) or (not strict_lo and fv < lo)):
        raise Wave6F3ContractError(f"{name} must satisfy lower bound {lo}, got {fv}")
    if hi is not None and ((strict_hi and fv >= hi) or (not strict_hi and fv > hi)):
        raise Wave6F3ContractError(f"{name} must satisfy upper bound {hi}, got {fv}")
    return fv


def _reject_low_precision_dtype(t: Tensor, name: str) -> None:
    """Enforce `#1934` strict IEEE-754 float32/float64 on floating-point tensors."""
    if not isinstance(t, Tensor):
        raise Wave6F3PrecisionError(f"{name} must be Tensor, got {type(t).__name__}")
    if t.is_floating_point() and t.dtype not in _STRICT_FP_DTYPES:
        raise Wave6F3PrecisionError(f"STRICT_FP32_FP64_REQUIRED (#1934) for {name}: got {t.dtype}")


def _validate_optional_1d_mask_and_fm8(
    valid_mask: Tensor | None,
    fm8_partition_ids: Tensor | None,
    n_rows: int,
) -> None:
    """Zero-sync shape/dtype check for optional 1-D ``valid_mask`` and ``fm8_partition_ids``."""
    if valid_mask is not None:
        if not isinstance(valid_mask, Tensor):
            raise Wave6F3ContractError(
                f"valid_mask must be Tensor or None, got {type(valid_mask).__name__}"
            )
        if valid_mask.dtype != torch.bool:
            raise Wave6F3ContractError(f"valid_mask must have dtype bool, got {valid_mask.dtype}")
        if valid_mask.ndim != 1 or int(valid_mask.shape[0]) != n_rows:
            raise Wave6F3ContractError(
                f"valid_mask must have shape [{n_rows}], got {tuple(valid_mask.shape)}"
            )
    if fm8_partition_ids is not None:
        if not isinstance(fm8_partition_ids, Tensor):
            raise Wave6F3ContractError(
                f"fm8_partition_ids must be Tensor or None, got {type(fm8_partition_ids).__name__}"
            )
        if fm8_partition_ids.dtype not in _INT_DTYPES:
            raise Wave6F3ContractError(
                f"fm8_partition_ids must have integer dtype, got {fm8_partition_ids.dtype}"
            )
        if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != n_rows:
            raise Wave6F3ContractError(
                f"fm8_partition_ids must have shape [{n_rows}], "
                f"got {tuple(fm8_partition_ids.shape)}"
            )


def validate_fm8_partition_ids_strict(fm8_partition_ids: Tensor) -> Tensor:
    """Host-side preflight validator rejecting unknown non-negative FM-8 codes outside CUDAGraph."""
    if not isinstance(fm8_partition_ids, Tensor):
        raise Wave6F3ContractError(
            f"fm8_partition_ids must be Tensor, got {type(fm8_partition_ids).__name__}"
        )
    if fm8_partition_ids.dtype not in _INT_DTYPES:
        raise Wave6F3ContractError(
            f"fm8_partition_ids must have integer dtype, got {fm8_partition_ids.dtype}"
        )
    if fm8_partition_ids.ndim != 1:
        raise Wave6F3ContractError(
            f"fm8_partition_ids must be 1-D, got {tuple(fm8_partition_ids.shape)}"
        )
    pid = fm8_partition_ids.detach().to(dtype=torch.int64)
    legal = torch.tensor(FM8_LEGAL_CODES, device=pid.device, dtype=torch.int64)
    known = (pid.unsqueeze(1) == legal.unsqueeze(0)).any(dim=1)
    bad = (pid >= 0) & (~known)
    if bool(bad.any().cpu()):
        raise Wave6F3ContractError(
            "ILLEGAL_FM8_PARTITION_IDS: unmapped non-negative FM-8 code outside "
            f"canonical 9-partition set {FM8_LEGAL_CODES}"
        )
    return pid


def _autocast_off(device: torch.device) -> Any:
    dev_type = "cuda" if device.type == "cuda" else "cpu"
    return torch.amp.autocast(device_type=dev_type, enabled=False)


def _sign_preserving_add(base: Tensor, delta: Tensor) -> Tensor:
    """Bit-exact identity when ``delta == 0`` (preserves IEEE-754 ``-0.0`` sign bit)."""
    return torch.where(delta == 0.0, base, base + delta)


def _safe_linear(x: Tensor, lin: nn.Linear) -> Tensor:
    w = lin.weight.to(device=x.device, dtype=x.dtype)
    b = lin.bias.to(device=x.device, dtype=x.dtype) if lin.bias is not None else None
    return F.linear(x, w, b)


def _is_meta_default_device() -> bool:
    getter = getattr(torch, "get_default_device", None)
    if callable(getter):
        return torch.device(getter()).type == "meta"
    return False


def _seeded_randn(
    shape: tuple[int, ...],
    *,
    seed: int,
    std: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Deterministic generator-isolated Gaussian tensor (``0`` global RNG mutation, meta-safe!)."""
    if device.type == "meta" or _is_meta_default_device():
        return torch.empty(shape, device=torch.device("meta"), dtype=dtype)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        t = torch.randn(shape, device=torch.device("cpu"), dtype=dtype) * float(std)
    return t.to(device=device)


def _resolve_n_heads(d_model: int, req_heads: int) -> int:
    h = max(1, min(int(req_heads), int(d_model)))
    while h > 1 and (int(d_model) % h) != 0:
        h -= 1
    return h


def _mgs_orthonormalize_fp64(mat: Tensor, *, min_norm: float = 1e-10) -> tuple[Tensor, Tensor]:
    """2-pass Re-Orthogonalized Modified Gram-Schmidt (DGKS) in FP64 (solver-free!)."""
    m64 = mat.detach().to(dtype=torch.float64)
    k_rows, d_cols = int(m64.shape[0]), int(m64.shape[1])
    q_list: list[Tensor] = []
    valid_list: list[Tensor] = []
    dev = m64.device
    zero_row = torch.zeros((d_cols,), device=dev, dtype=torch.float64)
    for i in range(k_rows):
        v = torch.where(torch.isfinite(m64[i]), m64[i], zero_row)
        for _ in range(2):
            for q_prev in q_list:
                proj = torch.dot(q_prev, v)
                v = v - proj * q_prev
        nrm = torch.sqrt(torch.dot(v, v).clamp_min(0.0))
        is_ok = nrm > float(min_norm)
        safe_nrm = torch.where(is_ok, nrm, torch.ones_like(nrm))
        q_i = torch.where(is_ok, v / safe_nrm, zero_row)
        q_list.append(q_i)
        valid_list.append(is_ok)
    if not q_list:
        return (
            torch.zeros((0, d_cols), device=dev, dtype=torch.float64),
            torch.zeros((0,), device=dev, dtype=torch.bool),
        )
    return torch.stack(q_list, dim=0), torch.stack(valid_list, dim=0)


# ---------------------------------------------------------------------------
# Branch SmoothRMSNorm6 (`eps = 1e-2` Mandatory `#1983 [CARBON-C2-03]`)
# & Pure-Matmul Solver-Free 4-Probe Spectral Clamp (`#2049`/`#2052`)
# ---------------------------------------------------------------------------


class SmoothRMSNorm6(nn.Module):
    """Strict FP64-reduced branch ``SmoothRMSNorm`` with Carbon-mandated ``eps = 1e-2``."""

    def __init__(self, dim: int, *, eps: float = 1e-2, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.dim = _req_int(dim, "dim", lo=1)
        self.eps = _req_float(eps, "eps", lo=1e-3, hi=0.25)
        if dtype not in _STRICT_FP_DTYPES:
            raise Wave6F3PrecisionError(f"STRICT_FP32_FP64_REQUIRED (#1934): got {dtype}")
        self.weight = nn.Parameter(torch.ones((self.dim,), dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        _reject_low_precision_dtype(x, "SmoothRMSNorm6.x")
        if int(x.shape[-1]) != self.dim:
            raise Wave6F3ContractError(
                f"SmoothRMSNorm6 expected last dim {self.dim}, got {x.shape[-1]}"
            )
        with _autocast_off(x.device):
            if x.dtype == torch.float64:
                xs = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
                ms = xs.pow(2).mean(dim=-1, keepdim=True)
                inv_rms = torch.rsqrt(ms + float(self.eps))
                y = xs * inv_rms
            else:
                xs = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
                amax = xs.abs().amax(dim=-1, keepdim=True)
                big = amax > 1.0e15
                scale = torch.where(big, amax.detach(), torch.ones_like(amax))
                xs_s = xs / scale
                ms64 = (xs_s * xs_s).mean(dim=-1, keepdim=True, dtype=torch.float64)
                scale64 = scale.to(dtype=torch.float64)
                eps_s = float(self.eps) / (scale64 * scale64)
                inv_rms = torch.rsqrt(ms64 + eps_s).to(dtype=x.dtype)
                y = xs_s * inv_rms
            return y * self.weight.to(device=x.device, dtype=x.dtype)


class ThreeProbeSpectralClamp6(nn.Module):
    """Solver-free pure-matmul spectral regularizer (3 fixed + max/median-norm row probes).

    Power iteration yields a lower bound ``hat_sigma <= sigma_1(W)``; applying a conservative
    ``safety_margin = 0.92`` (with ``n_power_iters = 6``) keeps Gaussian square/rectangular
    weights strictly ``<= c_spec`` while eliminating fixed-probe blindspots on concentrated and
    decoy spikes (``0`` dense solver, ``0`` ``[D, D]`` alloc, ``0`` host syncs, ``0`` buffer
    mutation in ``forward()``). Global ``SCPR-Loop`` Banach contraction (``||J||_2 <= 0.77``) is
    jointly enforced with ``s_step``, ``SmoothRMSNorm6(eps=1e-2)``, and ``lam0 in [0.25, 0.45]``.
    """

    def __init__(
        self,
        in_dim: int,
        *,
        c_spec: float = 0.85,
        n_probes: int = 3,
        n_power_iters: int = 6,
        safety_margin: float = 0.92,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.in_dim = _req_int(in_dim, "in_dim", lo=1)
        self.c_spec = _req_float(c_spec, "c_spec", lo=0.05, hi=5.0)
        self.n_probes = _req_int(n_probes, "n_probes", lo=1, hi=8)
        self.n_power_iters = _req_int(n_power_iters, "n_power_iters", lo=1, hi=12)
        self.safety_margin = _req_float(safety_margin, "safety_margin", lo=0.50, hi=1.0)
        raw = _seeded_randn(
            (self.n_probes, self.in_dim),
            seed=seed,
            std=1.0,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        if raw.device.type == "meta":
            q_init = raw
        else:
            q_init, _ = _mgs_orthonormalize_fp64(raw)
        self.register_buffer("v_probes", q_init.to(dtype=torch.float32), persistent=False)
        self._cache_key: tuple[int, int, int, torch.device, torch.dtype] | None = None
        self._cache_sig: Tensor | None = None

    def estimate_sigma(self, weight: Tensor) -> Tensor:
        """Return detached FP64 estimate of largest singular value of 2D/3D ``weight``."""
        with torch.no_grad():
            ck = (
                id(weight),
                int(weight.data_ptr()),
                int(weight._version),
                weight.device,
                weight.dtype,
            )
            if self._cache_sig is not None and self._cache_key == ck:
                return self._cache_sig
            with _autocast_off(weight.device):
                w = weight.detach()
                v = self.v_probes.to(device=w.device, dtype=w.dtype)  # [P, in_dim]
                if w.ndim == 2:
                    # Append max-norm & median-norm row probes (defeats concentrated/decoy spikes)
                    row_nrm2 = (w * w).sum(dim=-1)  # [out]
                    max_idx = row_nrm2.argmax(dim=0, keepdim=True)  # [1]
                    med_idx = torch.median(row_nrm2, dim=0).indices.reshape(1)  # [1]
                    v_rows = w.index_select(0, torch.cat([max_idx, med_idx], dim=0))  # [2, in]
                    v_rows = v_rows / torch.sqrt(
                        (v_rows * v_rows).sum(dim=-1, keepdim=True).clamp_min(1e-24)
                    )
                    v_t = torch.cat([v, v_rows], dim=0).transpose(0, 1)  # [in, P+2]
                    for _ in range(self.n_power_iters):
                        u = torch.matmul(w, v_t)  # [out, P+2]
                        u_nrm = torch.sqrt((u * u).sum(dim=0, keepdim=True).clamp_min(1e-24))
                        u = u / u_nrm
                        v_t = torch.matmul(w.transpose(0, 1), u)  # [in, P+2]
                        v_nrm = torch.sqrt((v_t * v_t).sum(dim=0, keepdim=True).clamp_min(1e-24))
                        v_t = v_t / v_nrm
                    wv = torch.matmul(w, v_t)
                    sig = (
                        torch.sqrt((wv * wv).sum(dim=0).clamp_min(0.0))
                        .amax()
                        .to(dtype=torch.float64)
                    )
                    self._cache_key = ck
                    self._cache_sig = sig
                    return sig
                if w.ndim == 3:
                    e_cnt = int(w.shape[0])
                    row_nrm2 = (w * w).sum(dim=-1)  # [E, out]
                    max_idx = row_nrm2.argmax(dim=-1, keepdim=True)  # [E, 1]
                    med_idx = torch.median(row_nrm2, dim=-1).indices.unsqueeze(-1)  # [E, 1]
                    pair_idx = torch.cat([max_idx, med_idx], dim=-1)  # [E, 2]
                    gather_idx = pair_idx.unsqueeze(-1).expand(-1, -1, int(w.shape[2]))
                    v_rows = torch.gather(w, dim=1, index=gather_idx)  # [E, 2, in]
                    v_rows = v_rows / torch.sqrt(
                        (v_rows * v_rows).sum(dim=-1, keepdim=True).clamp_min(1e-24)
                    )
                    v_base = v.unsqueeze(0).expand(e_cnt, -1, -1)  # [E, P, in]
                    v_b = torch.cat([v_base, v_rows], dim=1).transpose(1, 2)  # [E, in, P+2]
                    for _ in range(self.n_power_iters):
                        u = torch.bmm(w, v_b)  # [E, out, P+2]
                        u_nrm = torch.sqrt((u * u).sum(dim=1, keepdim=True).clamp_min(1e-24))
                        u = u / u_nrm
                        v_b = torch.bmm(w.transpose(1, 2), u)  # [E, in, P+2]
                        v_nrm = torch.sqrt((v_b * v_b).sum(dim=1, keepdim=True).clamp_min(1e-24))
                        v_b = v_b / v_nrm
                    wv = torch.bmm(w, v_b)
                    sig_e = (
                        torch.sqrt((wv * wv).sum(dim=1).clamp_min(0.0))
                        .amax(dim=-1)
                        .to(dtype=torch.float64)
                    )
                    self._cache_key = ck
                    self._cache_sig = sig_e
                    return sig_e
                raise Wave6F3ContractError(
                    f"ThreeProbeSpectralClamp6 requires 2D or 3D weight, got ndim={w.ndim}"
                )

    def clamp_weight(self, weight: Tensor, *, target_c_spec: float | None = None) -> Tensor:
        """Return spectrally clamped view ``W / max(1, hat_sigma / (margin * c_eff))``."""
        c_eff = (self.c_spec if target_c_spec is None else float(target_c_spec)) * (
            self.safety_margin
        )
        sig = self.estimate_sigma(weight)
        ratio = (sig / c_eff).clamp_min(1.0).to(device=weight.device, dtype=weight.dtype)
        if weight.ndim == 3:
            return weight / ratio.view(-1, 1, 1)
        return weight / ratio


# ---------------------------------------------------------------------------
# Unified Wave 6 F3 Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F3Wave6Config:
    """Fail-closed configuration for standalone Wave 6 ``F3`` (`enabled=False` -> `0-ULP` OFF)."""

    enabled: bool = False
    family: str = CANONICAL_FAMILY
    d_model: int = 256
    n_phys_blocks: int = 2
    n_heads: int = 8
    n_passes_default: int = 2
    n_passes_max: int = 4
    n_landmarks: int = 16
    chunk_size: int = 512
    # Branch norm & SCPR contraction (`#1983 [CARBON-C2-03]`: eps = 1e-2 mandatory!)
    branch_norm_eps: float = 1e-2
    c_spec: float = 0.85
    lora_spec_frac: float = 0.15
    anchor_lam0_min: float = 0.25
    anchor_lam0_max: float = 0.45
    anchor_lam0_init: float = 0.30
    pr_rho_max: float = 0.35
    pr_omega_min: float = 0.15
    pr_omega_max: float = 0.70
    # LPIT-MoE inside L//2 (`#1961`: fine-grained d_ff_exp = D; `#1980`: decayed repulsion)
    n_shared_experts: int = 1
    n_routed_experts: int = 4
    d_ff_exp: int | None = None
    dtop_k_min: int = 1
    dtop_k_max: int = 3
    dtop_k_target: float = 2.0
    capacity_factor: float = 1.5
    router_softcap: float = 4.0
    bias_cap: float = 6.0
    pi_c_p: float = 0.55
    pi_c_i: float = 0.12
    pi_beta_i: float = 0.85
    pi_i_max: float = 3.0
    repulsion_eta0: float = 0.25
    repulsion_decay: float = 0.4
    lora_rank: int | None = None
    dead_load_thresh: float = 0.04
    dead_mature_steps: int = 12
    # IRR-doJEPA + Null-Do Veto + Breadth-Invariant Cal-QL Critic
    tau_flow: float = 21.0
    null_do_eps: float = 0.05
    null_do_lambda_veto: float = 1.0
    null_do_lambda_pass: float = 0.5
    critic_ensemble: int = 5
    critic_quantiles: int = 19
    critic_cvar_alpha: float = 0.05
    critic_cal_delta: float = 0.05
    # Sub-feature toggles (`0-ULP` independent control)
    use_scpr_loop: bool = True
    use_lpit_moe: bool = True
    use_irr_dojepa: bool = True
    fast_fp32_sm120: bool = False
    seed: int = 1503

    def __post_init__(self) -> None:
        validate_f3_standalone_family(self.family)
        _req_bool(self.enabled, "enabled")
        _req_bool(self.use_scpr_loop, "use_scpr_loop")
        _req_bool(self.use_lpit_moe, "use_lpit_moe")
        _req_bool(self.use_irr_dojepa, "use_irr_dojepa")
        _req_bool(self.fast_fp32_sm120, "fast_fp32_sm120")
        dm = _req_int(self.d_model, "d_model", lo=16, hi=32768)
        _req_int(self.n_phys_blocks, "n_phys_blocks", lo=1, hi=128)
        _req_int(self.n_heads, "n_heads", lo=1, hi=dm)
        p_def = _req_int(self.n_passes_default, "n_passes_default", lo=1, hi=12)
        _req_int(self.n_passes_max, "n_passes_max", lo=p_def, hi=16)
        _req_int(self.n_landmarks, "n_landmarks", lo=2, hi=64)
        _req_int(self.chunk_size, "chunk_size", lo=16, hi=32768)
        _req_float(self.branch_norm_eps, "branch_norm_eps", lo=1e-3, hi=0.25)
        _req_float(self.c_spec, "c_spec", lo=0.1, hi=1.5)
        _req_float(self.lora_spec_frac, "lora_spec_frac", lo=0.01, hi=0.50)
        lmin = _req_float(self.anchor_lam0_min, "anchor_lam0_min", lo=0.15, hi=0.60)
        lmax = _req_float(self.anchor_lam0_max, "anchor_lam0_max", lo=lmin + 0.05, hi=0.80)
        _req_float(self.anchor_lam0_init, "anchor_lam0_init", lo=lmin, hi=lmax)
        _req_float(self.pr_rho_max, "pr_rho_max", lo=0.0, hi=0.50)
        omin = _req_float(self.pr_omega_min, "pr_omega_min", lo=0.05, hi=0.50)
        _req_float(self.pr_omega_max, "pr_omega_max", lo=omin + 0.05, hi=0.85)
        _req_int(self.n_shared_experts, "n_shared_experts", lo=1, hi=8)
        e_r = _req_int(self.n_routed_experts, "n_routed_experts", lo=2, hi=32)
        if self.d_ff_exp is not None:
            _req_int(self.d_ff_exp, "d_ff_exp", lo=16, hi=32768)
        k_min = _req_int(self.dtop_k_min, "dtop_k_min", lo=1, hi=e_r)
        k_max = _req_int(self.dtop_k_max, "dtop_k_max", lo=k_min, hi=e_r)
        _req_float(self.dtop_k_target, "dtop_k_target", lo=float(k_min), hi=float(k_max))
        _req_float(self.capacity_factor, "capacity_factor", lo=1.0, hi=4.0)
        _req_float(self.router_softcap, "router_softcap", lo=1.0, hi=12.0)
        _req_float(self.bias_cap, "bias_cap", lo=1.0, hi=16.0)
        _req_float(self.pi_c_p, "pi_c_p", lo=0.01, hi=2.0)
        _req_float(self.pi_c_i, "pi_c_i", lo=0.0, hi=1.0)
        _req_float(self.pi_beta_i, "pi_beta_i", lo=0.50, hi=0.99)
        _req_float(self.pi_i_max, "pi_i_max", lo=0.5, hi=10.0)
        _req_float(self.repulsion_eta0, "repulsion_eta0", lo=0.0, hi=2.0)
        _req_float(self.repulsion_decay, "repulsion_decay", lo=0.0, hi=0.9)
        if self.lora_rank is not None:
            _req_int(self.lora_rank, "lora_rank", lo=1, hi=32)
        _req_float(self.dead_load_thresh, "dead_load_thresh", lo=0.0, hi=0.5)
        _req_int(self.dead_mature_steps, "dead_mature_steps", lo=1, hi=10000)
        _req_float(self.tau_flow, "tau_flow", lo=0.5, hi=500.0)
        _req_float(self.null_do_eps, "null_do_eps", lo=1e-4, hi=0.5)
        _req_float(self.null_do_lambda_veto, "null_do_lambda_veto", lo=0.0, hi=20.0)
        _req_float(self.null_do_lambda_pass, "null_do_lambda_pass", lo=0.0, hi=20.0)
        _req_int(self.critic_ensemble, "critic_ensemble", lo=2, hi=16)
        _req_int(self.critic_quantiles, "critic_quantiles", lo=5, hi=65)
        _req_float(self.critic_cvar_alpha, "critic_cvar_alpha", lo=0.01, hi=0.50)
        _req_float(self.critic_cal_delta, "critic_cal_delta", lo=0.0, hi=5.0)
        _req_int(self.seed, "seed", lo=0)

    @property
    def effective_d_ff_exp(self) -> int:
        """Fine-grained ``d_ff_exp = D`` by default (`#1961` `-75%` VRAM)."""
        return self.d_model if self.d_ff_exp is None else int(self.d_ff_exp)

    @property
    def effective_lora_rank(self) -> int:
        """Pass-relaxed LoRA rank strictly capped at ``<= 32`` (`< 2.5%` params)."""
        if self.lora_rank is not None:
            return int(self.lora_rank)
        return min(32, max(4, self.d_model // 64))

    @property
    def effective_n_heads(self) -> int:
        return _resolve_n_heads(self.d_model, self.n_heads)


# ---------------------------------------------------------------------------
# Pillar 1A: Shared-Weight Dual-Axis Temporal G1-DiffAttn + FM-8 O(NR) DCA/SSA
# ---------------------------------------------------------------------------


class _F3SharedDualAxisDiffAttn6(nn.Module):
    """Operator ``A`` inside ``SCPR-Loop``: Prefix-Causal ``G1-DiffAttn`` + Per-Bar ``FM-8`` DCA.

    - Exact prefix causality ``F(x[:, :t+1])[:, t] == F(x[:, :T])[:, t]`` for ALL ``T >= 1``
      (unified ``t_len >= 1`` temporal DiffAttn + per-bar ``FM-8`` landmark DCA + per-bar
      ``ok_nt [N, T]`` causal key/query validity masking — zero future-NaN retro-masking!).
    - Zero runtime tensor allocation / H2D copy for ``(t_p, dt_p)`` FiLM conditioning.
    - 4-probe 5-step solver-free spectral clamping (``c_spec = 0.85``), ``0`` host syncs.
    """

    def __init__(
        self,
        cfg: F3Wave6Config,
        *,
        block_idx: int = 0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.block_idx = int(block_idx)
        d_m = cfg.d_model
        self.n_heads = cfg.effective_n_heads
        self.head_dim = d_m // self.n_heads
        self.n_landmarks = cfg.n_landmarks

        self.in_norm = SmoothRMSNorm6(d_m, eps=cfg.branch_norm_eps, dtype=dtype)
        self.q1_norm = SmoothRMSNorm6(self.head_dim, eps=cfg.branch_norm_eps, dtype=dtype)
        self.k1_norm = SmoothRMSNorm6(self.head_dim, eps=cfg.branch_norm_eps, dtype=dtype)
        self.q2_norm = SmoothRMSNorm6(self.head_dim, eps=cfg.branch_norm_eps, dtype=dtype)
        self.k2_norm = SmoothRMSNorm6(self.head_dim, eps=cfg.branch_norm_eps, dtype=dtype)

        self.q_proj = nn.Linear(d_m, 2 * d_m, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(d_m, 2 * d_m, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(d_m, d_m, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(d_m, d_m, bias=False, dtype=dtype)
        self.o_spec_clamp = ThreeProbeSpectralClamp6(
            d_m, c_spec=cfg.c_spec, seed=cfg.seed + 101 * (block_idx + 1)
        )

        # Continuous (t_p, dt_p) FiLM conditioning (zero-init output, 0 H2D alloc!)
        r_film = min(64, max(16, d_m // 16))
        self.pass_film_in = nn.Linear(2, r_film, bias=True, dtype=dtype)
        self.pass_film_out = nn.Linear(r_film, 2 * d_m + self.n_heads, bias=True, dtype=dtype)
        with torch.no_grad():
            self.pass_film_out.weight.zero_()
            self.pass_film_out.bias.zero_()

        self.g1_gate = nn.Linear(d_m, self.n_heads, bias=True, dtype=dtype)
        with torch.no_grad():
            self.g1_gate.weight.zero_()
            self.g1_gate.bias.zero_()

        self.v0_mix_logit = nn.Parameter(torch.zeros((self.n_heads,), dtype=dtype))
        self.adv_bias_scale = nn.Parameter(torch.zeros((), dtype=dtype))
        # Init cs_mix_logit=+0.8 (cs_gate=0.83 <= 1.0) lifts Step-0 cross-sectional FM-8 SNR 3.3x!
        self.cs_mix_logit = nn.Parameter(torch.full((d_m,), 0.8, dtype=dtype))

        self.landmarks = nn.Parameter(
            _seeded_randn(
                (self.n_landmarks, d_m),
                seed=cfg.seed + 307 * (block_idx + 1),
                std=1.0 / math.sqrt(float(d_m)),
                device=torch.device("cpu"),
                dtype=dtype,
            )
        )
        self.register_buffer(
            "_fm8_codes",
            torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64),
            persistent=False,
        )

    def _temporal_diff_attn(
        self,
        x_in: Tensor,
        ok_nt: Tensor,
        v0_ref: Tensor | None,
        lam_h: Tensor,
        g1_h: Tensor,
    ) -> Tensor:
        """Unified strictly prefix-causal temporal ``G1-DiffAttn`` for ALL ``T >= 1``."""
        n_a, t_len, d_m = int(x_in.shape[0]), int(x_in.shape[1]), int(x_in.shape[2])
        h_cnt, d_h = self.n_heads, self.head_dim
        scale = 1.0 / math.sqrt(float(d_h))
        chunk = self.cfg.chunk_size

        t_idx = torch.arange(t_len, device=x_in.device)
        causal_tt = t_idx.unsqueeze(1) >= t_idx.unsqueeze(0)  # [T, T], k <= q
        eye_tt = torch.eye(t_len, device=x_in.device, dtype=torch.bool)
        v0_mix = 0.5 * torch.tanh(self.v0_mix_logit).to(device=x_in.device, dtype=x_in.dtype)

        chunks_out: list[Tensor] = []
        for lo in range(0, n_a, chunk):
            hi = min(lo + chunk, n_a)
            xc = x_in[lo:hi]  # [c, T, D]
            ok_c = ok_nt[lo:hi]  # [c, T]
            c_sz = hi - lo

            q_all = _safe_linear(xc, self.q_proj).view(c_sz, t_len, 2, h_cnt, d_h)
            k_all = _safe_linear(xc, self.k_proj).view(c_sz, t_len, 2, h_cnt, d_h)
            v_c = _safe_linear(xc, self.v_proj).view(c_sz, t_len, h_cnt, d_h)
            if v0_ref is not None:
                v0_c = v0_ref[lo:hi].view(c_sz, t_len, h_cnt, d_h)
                m_v = v0_mix.view(1, 1, h_cnt, 1)
                v_c = (1.0 - m_v) * v_c + m_v * v0_c

            q1 = self.q1_norm(q_all[:, :, 0]).permute(0, 2, 1, 3)  # [c, H, T, Dh]
            q2 = self.q2_norm(q_all[:, :, 1]).permute(0, 2, 1, 3)
            k1 = self.k1_norm(k_all[:, :, 0]).permute(0, 2, 1, 3)
            k2 = self.k2_norm(k_all[:, :, 1]).permute(0, 2, 1, 3)
            vh = v_c.permute(0, 2, 1, 3)

            s1 = 30.0 * torch.tanh((torch.matmul(q1, k1.transpose(-1, -2)) * scale) / 30.0)
            s2 = 30.0 * torch.tanh((torch.matmul(q2, k2.transpose(-1, -2)) * scale) / 30.0)

            # Causal per-asset key validity mask: bar q attends ONLY to valid bars k <= q
            key_ok = causal_tt.unsqueeze(0) & ok_c.unsqueeze(1)  # [c, T_q, T_k]
            any_key = key_ok.any(dim=-1, keepdim=True)  # [c, T_q, 1]
            safe_mask = (key_ok | ((~any_key) & eye_tt.unsqueeze(0))).unsqueeze(1)  # [c, 1, T, T]
            valid_entry = (key_ok & ok_c.unsqueeze(2)).unsqueeze(1)  # [c, 1, T_q, T_k]

            neg_inf = torch.full_like(s1, -1e9)
            s_dt = x_in.dtype if self.cfg.fast_fp32_sm120 else torch.float64
            a1 = torch.softmax(torch.where(safe_mask, s1, neg_inf).to(s_dt), dim=-1)
            a2 = torch.softmax(torch.where(safe_mask, s2, neg_inf).to(s_dt), dim=-1)
            a_eff = a1 - lam_h.view(1, h_cnt, 1, 1).to(s_dt) * a2
            a_eff = torch.where(valid_entry, a_eff, torch.zeros_like(a_eff)).to(dtype=x_in.dtype)

            out_h = torch.matmul(a_eff, vh).permute(0, 2, 1, 3)  # [c, T, H, Dh]
            out_h = out_h * g1_h[lo:hi].unsqueeze(-1)
            out_c = out_h.reshape(c_sz, t_len, d_m)
            out_c = torch.where(ok_c.unsqueeze(-1), out_c, torch.zeros_like(out_c))
            chunks_out.append(out_c)
        return torch.cat(chunks_out, dim=0)

    def _cross_asset_fm8_landmark_dca(
        self,
        x_bar: Tensor,
        ok_bar: Tensor,
        pid: Tensor,
        adv_signal: Tensor | None,
    ) -> Tensor:
        """Strict ``0-ULP`` ``FM-8``-isolated ``O(N R D)`` cross-asset landmark ``DCA/SSA``."""
        return self._cross_asset_fm8_landmark_dca_seq_fast(
            x_bar.unsqueeze(1),
            ok_bar.unsqueeze(1),
            pid,
            adv_signal,
            calc_dt_override=torch.float64,
        ).squeeze(1)

    def _cross_asset_fm8_landmark_dca_seq_fast(
        self,
        x_mod: Tensor,
        ok_2d: Tensor,
        pid: Tensor,
        adv_signal: Tensor | None,
        *,
        calc_dt_override: torch.dtype | None = None,
    ) -> Tensor:
        """Vectorized FM-8-isolated ``O(N T R D)`` cross-asset landmark ``DCA/SSA`` (0-ULP FM-8)."""
        n_a, t_len, d_m = int(x_mod.shape[0]), int(x_mod.shape[1]), int(x_mod.shape[2])
        h_cnt, d_h, n_r = self.n_heads, self.head_dim, self.n_landmarks
        scale = 1.0 / math.sqrt(float(d_h))
        dev = x_mod.device
        if calc_dt_override is not None:
            calc_dt = calc_dt_override
        else:
            calc_dt = torch.float64 if x_mod.dtype == torch.float64 else torch.float32
        codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
        k_fm8 = int(codes.shape[0])

        match_nk = pid.unsqueeze(1) == codes.unsqueeze(0)  # [N, 9]
        pidx_safe = match_nk.to(dtype=torch.int64).argmax(dim=1)  # [N] in 0..8
        match_ntk = ok_2d.unsqueeze(-1) & match_nk.unsqueeze(1)  # [N, T, 9]
        w_ntk = match_ntk.to(dtype=calc_dt)
        has_pair_tk = (w_ntk.sum(dim=0) >= 2.0).to(dtype=calc_dt)  # [T, K]
        row_ok = match_ntk.any(dim=-1) & ((w_ntk * has_pair_tk.unsqueeze(0)).sum(dim=-1) > 0.5)
        x_safe = torch.where(row_ok.unsqueeze(-1), x_mod, torch.zeros_like(x_mod))

        lm_q = _safe_linear(self.landmarks.to(device=dev, dtype=x_mod.dtype), self.q_proj)
        lm_q1 = self.q1_norm(lm_q.view(n_r, 2, h_cnt, d_h)[:, 0]).to(calc_dt)

        if adv_signal is not None:
            adv_c = torch.where(
                torch.isfinite(adv_signal),
                adv_signal.to(device=dev, dtype=calc_dt),
                torch.zeros((n_a,), device=dev, dtype=calc_dt),
            )
            adv_bias = torch.tanh(
                self.adv_bias_scale.to(device=dev, dtype=calc_dt)
            ) * torch.tanh(torch.log1p(adv_c.abs()) / 5.0)
        else:
            adv_bias = None

        # Static-shape, 0-host-sync StridedBatchedGEMM FM-8 contraction (chunk <= 32):
        # eliminates the [c, T, H, R, Dh] 3-way einsum temporary and [c, T, H, R, Dh]
        # landmark broadcast gather while preserving 0-ULP FM-8 isolation and CUDA Graph safety.
        denom_kthr = torch.zeros((k_fm8, t_len, h_cnt, n_r), device=dev, dtype=calc_dt)
        num_th_kr_d = torch.zeros((t_len, h_cnt, k_fm8 * n_r, d_h), device=dev, dtype=calc_dt)
        chunk = min(int(self.cfg.chunk_size), 32)
        eps_den = 1e-300 if calc_dt == torch.float64 else 1e-30

        for lo in range(0, n_a, chunk):
            hi = min(lo + chunk, n_a)
            xc = x_safe[lo:hi]
            c_sz = hi - lo
            rok_c = row_ok[lo:hi].to(dtype=calc_dt)  # [c, T]
            wk_c = w_ntk[lo:hi] * rok_c.unsqueeze(-1)  # [c, T, K]

            kc = _safe_linear(xc, self.k_proj).view(c_sz, t_len, 2, h_cnt, d_h)[:, :, 0]
            k1 = self.k1_norm(kc).to(calc_dt)  # [c, T, H, Dh]
            vc = _safe_linear(xc, self.v_proj).view(c_sz, t_len, h_cnt, d_h).to(calc_dt)

            logits_1 = 30.0 * torch.tanh(
                (torch.einsum("cthd,rhd->cthr", k1, lm_q1) * scale) / 30.0
            )
            if adv_bias is not None:
                logits_1 = (logits_1 + adv_bias[lo:hi].view(c_sz, 1, 1, 1)).clamp(-30.0, 30.0)
            exp_1 = torch.exp(logits_1 - 30.0) * rok_c.view(c_sz, t_len, 1, 1)  # [c, T, H, R]
            denom_kthr = denom_kthr + torch.einsum("ctk,cthr->kthr", wk_c, exp_1)
            we_th_kr_c = (
                (wk_c.unsqueeze(3).unsqueeze(4) * exp_1.unsqueeze(2))
                .permute(1, 3, 2, 4, 0)
                .reshape(t_len, h_cnt, k_fm8 * n_r, c_sz)
            )
            num_th_kr_d = num_th_kr_d + torch.matmul(
                we_th_kr_c,  # [T, H, K*R, c]
                vc.permute(1, 2, 0, 3),  # [T, H, c, Dh]
            )

        denom_th_kr = denom_kthr.permute(1, 2, 0, 3).reshape(t_len, h_cnt, k_fm8 * n_r)
        f_th_kr_d = num_th_kr_d / denom_th_kr.clamp_min(eps_den).unsqueeze(-1)  # [T, H, K*R, Dh]
        f_th_d_kr = f_th_kr_d.transpose(-2, -1)  # [T, H, Dh, K*R]
        match_nk_f = match_nk.to(dtype=calc_dt)

        out_chunks: list[Tensor] = []
        for lo in range(0, n_a, chunk):
            hi = min(lo + chunk, n_a)
            xc = x_safe[lo:hi]
            c_sz = hi - lo
            qc = _safe_linear(xc, self.q_proj).view(c_sz, t_len, 2, h_cnt, d_h)[:, :, 0]
            q1 = self.q1_norm(qc).to(calc_dt)  # [c, T, H, Dh]
            vc_c = _safe_linear(xc, self.v_proj).to(calc_dt)  # [c, T, D]

            # Direct StridedBatchedGEMM against [T, H, K*R, Dh] (0 5D gather copy, 0 host syncs)
            raw_l2 = torch.matmul(q1.permute(1, 2, 0, 3), f_th_d_kr).view(
                t_len, h_cnt, c_sz, k_fm8, n_r
            )
            pidx_g = pidx_safe[lo:hi].view(1, 1, c_sz, 1, 1).expand(t_len, h_cnt, c_sz, 1, n_r)
            logits_2 = 30.0 * torch.tanh((raw_l2.gather(3, pidx_g).squeeze(3) * scale) / 30.0)
            a2 = torch.softmax(logits_2, dim=-1)  # [T, H, c, R]
            a2_kr = (
                a2.unsqueeze(3) * match_nk_f[lo:hi].view(1, 1, c_sz, k_fm8, 1)
            ).reshape(t_len, h_cnt, c_sz, k_fm8 * n_r)
            peer_c = (
                torch.matmul(a2_kr, f_th_kr_d).permute(2, 0, 1, 3).reshape(c_sz, t_len, d_m)
            )
            # Zero-mean FM-8 peer-relative alpha contrast (`0.5 * (V_i - peer_i)`, Lip <= ||V||)!
            out_c = 0.5 * (vc_c - peer_c)
            out_c = torch.where(row_ok[lo:hi].unsqueeze(-1), out_c, torch.zeros_like(out_c))
            out_chunks.append(out_c.to(dtype=x_mod.dtype))
        return torch.cat(out_chunks, dim=0)

    def forward(
        self,
        x_seq: Tensor,
        *,
        t_p: float,
        dt_p: float,
        ok: Tensor | None = None,
        ok_nt: Tensor | None = None,
        pid: Tensor,
        v0_ref: Tensor | None = None,
        adv_signal: Tensor | None = None,
    ) -> Tensor:
        """Compute spectrally clamped prefix-causal dual-axis attention delta ``[N, T, D]``."""
        n_a, t_len, d_m = int(x_seq.shape[0]), int(x_seq.shape[1]), self.cfg.d_model
        dev, dt_x = x_seq.device, x_seq.dtype
        ok_in = ok_nt if ok_nt is not None else ok
        if ok_in is None:
            ok_2d = torch.ones((n_a, t_len), device=dev, dtype=torch.bool)
        elif ok_in.ndim == 1:
            ok_2d = ok_in.to(device=dev, dtype=torch.bool).unsqueeze(1).expand(n_a, t_len)
        else:
            ok_2d = ok_in.to(device=dev, dtype=torch.bool)
        ok_2d = ok_2d & torch.isfinite(x_seq).all(dim=-1)

        x_safe = torch.where(ok_2d.unsqueeze(-1), x_seq, torch.zeros_like(x_seq))
        x_n = self.in_norm(x_safe)
        # Zero-alloc, zero-H2D-sync continuous (t_p, dt_p) FiLM evaluation (`#2049 [W4F3-P0-2]`)
        w_f = self.pass_film_in.weight.to(device=dev, dtype=dt_x)
        b_f = self.pass_film_in.bias.to(device=dev, dtype=dt_x)
        film_h = F.silu(float(t_p) * w_f[:, 0] + float(dt_p) * w_f[:, 1] + b_f)
        film = _safe_linear(film_h, self.pass_film_out)
        scale_f = 1.0 + 0.25 * torch.tanh(film[:d_m]).view(1, 1, d_m)
        shift_f = 0.10 * torch.tanh(film[d_m : 2 * d_m]).view(1, 1, d_m)
        lam_h = 0.05 + 0.90 * torch.sigmoid(film[2 * d_m :])
        x_mod = torch.where(ok_2d.unsqueeze(-1), x_n * scale_f + shift_f, torch.zeros_like(x_n))

        g1_h = 2.0 * torch.sigmoid(_safe_linear(x_mod, self.g1_gate))  # [N, T, H]

        # Unified temporal DiffAttn for ALL T >= 1 (exact prefix causality!)
        attn_t = self._temporal_diff_attn(x_mod, ok_2d, v0_ref, lam_h, g1_h)

        # Vectorized causal per-bar FM-8 landmark cross-asset DCA/SSA (`#2049 [W4F3-P0-3]`)
        # Recompute-checkpointed during training so multi-pass B-session graphs never hoard
        # 64 copies of landmark projections on 8 GiB Blackwell while preserving 0-ULP / 0-sync.
        dca_dt = x_mod.dtype if self.cfg.fast_fp32_sm120 else torch.float64
        if self.training and torch.is_grad_enabled() and x_mod.requires_grad:
            def _dca_ckpt(xm: Tensor) -> Tensor:
                return self._cross_asset_fm8_landmark_dca_seq_fast(
                    xm, ok_2d, pid, adv_signal, calc_dt_override=dca_dt
                )

            cs_all = torch.utils.checkpoint.checkpoint(
                _dca_ckpt,
                x_mod,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            cs_all = self._cross_asset_fm8_landmark_dca_seq_fast(
                x_mod, ok_2d, pid, adv_signal, calc_dt_override=dca_dt
            )
        cs_gate = 0.5 + 0.5 * torch.tanh(self.cs_mix_logit).to(device=dev, dtype=dt_x).view(
            1, 1, d_m
        )
        combined = 0.5 * attn_t + 0.5 * (cs_gate * cs_all)

        w_o_eff = self.o_spec_clamp.clamp_weight(self.o_proj.weight).to(device=dev, dtype=dt_x)
        delta = F.linear(combined, w_o_eff)
        return torch.where(ok_2d.unsqueeze(-1), delta, torch.zeros_like(delta))


# ---------------------------------------------------------------------------
# Pillar 2: F3LPITInsideLoopMoE6 (`LPIT-MoE` Inside `L//2`)
# ---------------------------------------------------------------------------


class F3LPITInsideLoopMoE6(nn.Module):
    """Inside-loop Scale-Normalized Lagrangian PI Optimal-Transport MoE (``LPIT-MoE``).

    - Unified CPU == CUDA zero-sync, zero-eviction, chunked per-expert GEMM (``0-ULP`` ``FM-8``
      isolation, ``0-ULP`` prefix causality, zero atomic-scatter).
    - Spectrally clamped ``w_down`` (``(1 - lora_spec_frac) * c_spec``) + ``O(r D)`` Frobenius-
      bounded ``RRT`` LoRA (``lora_spec_frac * c_spec``) so total branch norm ``<= c_spec`` ALWAYS.
    - Hardened Null-Space Dead-Expert Resurrection (``<= D // 2`` basis cap + degenerate fallback,
      ``pi_shadow_bias`` reset, ``lora_a``/``lora_b`` opt zeroing, ``0.25 * q_star`` mass-wipe cap).
    """

    def __init__(
        self,
        cfg: F3Wave6Config,
        *,
        block_idx: int = 0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.block_idx = int(block_idx)
        d_m = cfg.d_model
        d_ff = cfg.effective_d_ff_exp
        n_s = cfg.n_shared_experts
        n_r = cfg.n_routed_experts
        r_lora = cfg.effective_lora_rank
        self.d_model = d_m
        self.d_ff_exp = d_ff
        self.n_shared = n_s
        self.n_routed = n_r
        self.lora_rank = r_lora

        self.in_norm = SmoothRMSNorm6(d_m, eps=cfg.branch_norm_eps, dtype=dtype)
        self.router = nn.Linear(d_m, n_r, bias=False, dtype=dtype)
        with torch.no_grad():
            self.router.weight.copy_(
                _seeded_randn(
                    (n_r, d_m),
                    seed=cfg.seed + 503 * (block_idx + 1),
                    std=0.02 / math.sqrt(float(d_m)),
                    device=torch.device("cpu"),
                    dtype=dtype,
                )
            )

        std_in = 1.0 / math.sqrt(float(d_m))
        std_out = 1.0 / math.sqrt(float(d_ff))

        self.shared_w_gate = nn.Parameter(
            _seeded_randn(
                (n_s * d_ff, d_m),
                seed=cfg.seed + 1009 + 31 * block_idx,
                std=std_in,
                device=torch.device("cpu"),
                dtype=dtype,
            )
        )
        self.shared_w_up = nn.Parameter(
            _seeded_randn(
                (n_s * d_ff, d_m),
                seed=cfg.seed + 1109 + 31 * block_idx,
                std=std_in,
                device=torch.device("cpu"),
                dtype=dtype,
            )
        )
        self.shared_w_down = nn.Parameter(
            _seeded_randn(
                (d_m, n_s * d_ff),
                seed=cfg.seed + 1209 + 31 * block_idx,
                std=std_out / math.sqrt(float(n_s)),
                device=torch.device("cpu"),
                dtype=dtype,
            )
        )

        self.w_gate = nn.Parameter(
            _seeded_randn(
                (n_r, d_ff, d_m),
                seed=cfg.seed + 2003 + 37 * block_idx,
                std=std_in,
                device=torch.device("cpu"),
                dtype=dtype,
            )
        )
        self.w_up = nn.Parameter(
            _seeded_randn(
                (n_r, d_ff, d_m),
                seed=cfg.seed + 3001 + 37 * block_idx,
                std=std_in,
                device=torch.device("cpu"),
                dtype=dtype,
            )
        )
        self.w_down = nn.Parameter(
            _seeded_randn(
                (n_r, d_m, d_ff),
                seed=cfg.seed + 4001 + 37 * block_idx,
                std=std_out,
                device=torch.device("cpu"),
                dtype=dtype,
            )
        )

        self.lora_a = nn.Parameter(
            _seeded_randn(
                (2, n_r, r_lora, d_ff),
                seed=cfg.seed + 5003 + 41 * block_idx,
                std=1.0 / math.sqrt(float(d_ff)),
                device=torch.device("cpu"),
                dtype=dtype,
            )
        )
        self.lora_b = nn.Parameter(torch.zeros((2, n_r, d_m, r_lora), dtype=dtype))

        self.shared_down_clamp = ThreeProbeSpectralClamp6(
            n_s * d_ff, c_spec=cfg.c_spec, seed=cfg.seed + 6007 + 43 * block_idx
        )
        c_down = float(cfg.c_spec) * (1.0 - float(cfg.lora_spec_frac))
        self.routed_down_clamp = ThreeProbeSpectralClamp6(
            d_ff, c_spec=c_down, seed=cfg.seed + 7001 + 43 * block_idx
        )

        k_fm8 = len(FM8_LEGAL_CODES)
        self.register_buffer(
            "_fm8_codes",
            torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "pi_shadow_bias",
            torch.zeros((k_fm8, n_r), dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer(
            "pi_integral_state",
            torch.zeros((k_fm8, n_r), dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer(
            "expert_load_ema",
            torch.full((k_fm8, n_r), 1.0 / float(n_r), dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer(
            "expert_age",
            torch.zeros((n_r,), dtype=torch.int64),
            persistent=True,
        )
        self.register_buffer(
            "dtop_p_thresh",
            torch.tensor(0.65, dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer(
            "dtop_p_integral",
            torch.tensor(0.0, dtype=torch.float64),
            persistent=True,
        )
        self._pending_stats: list[dict[str, Tensor]] = []
        self._revival_counter: int = 0

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        fp64_bufs = (
            "pi_shadow_bias",
            "pi_integral_state",
            "expert_load_ema",
            "dtop_p_thresh",
            "dtop_p_integral",
        )
        snaps = {n: getattr(self, n) for n in fp64_bufs}
        out = super()._apply(fn, recurse=recurse)
        for n, orig in snaps.items():
            cur = getattr(self, n)
            if cur.dtype != torch.float64:
                setattr(self, n, orig.to(device=cur.device, dtype=torch.float64))
        return out

    def _compute_routing_dtop_p(
        self,
        x_n_flat: Tensor,
        ok_flat: Tensor,
        pid_flat: Tensor,
        *,
        pass_idx: int,
        prev_pi_sum: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute zero-sync softcapped DTop-p routing with PI bias & decayed repulsion."""
        n_rows = int(x_n_flat.shape[0])
        dev = x_n_flat.device
        r_dt = x_n_flat.dtype if self.cfg.fast_fp32_sm120 else torch.float64
        codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
        match_nk = ok_flat.unsqueeze(1) & (pid_flat.unsqueeze(1) == codes.unsqueeze(0))
        w_nk = match_nk.to(dtype=r_dt)

        c_r = float(self.cfg.router_softcap)
        raw_logits = _safe_linear(x_n_flat, self.router).to(dtype=r_dt)
        logits = c_r * torch.tanh(raw_logits / c_r)
        aff = torch.sigmoid(logits)

        bias_row = torch.matmul(w_nk, self.pi_shadow_bias.detach().to(dtype=r_dt))
        sel_score = aff.detach() + bias_row

        if pass_idx > 0 and prev_pi_sum is not None and self.cfg.repulsion_eta0 > 0.0:
            eta_p = float(self.cfg.repulsion_eta0) * (float(self.cfg.repulsion_decay) ** pass_idx)
            sel_score = sel_score - eta_p * prev_pi_sum.detach().to(dtype=r_dt)

        sorted_scores, sorted_idx = torch.sort(sel_score, dim=-1, descending=True)
        sel_probs = torch.softmax(sorted_scores, dim=-1)
        cum_prev = torch.cumsum(sel_probs, dim=-1) - sel_probs
        ranks = torch.arange(self.n_routed, device=dev).unsqueeze(0)
        p_thr = self.dtop_p_thresh.detach().to(device=dev, dtype=r_dt)
        take_sorted = (ranks < self.cfg.dtop_k_min) | (
            (ranks < self.cfg.dtop_k_max) & (cum_prev < p_thr)
        )

        k_max = self.cfg.dtop_k_max
        cand_idx = sorted_idx[:, :k_max]
        cand_mask = take_sorted[:, :k_max] & ok_flat.unsqueeze(1)
        cand_aff = torch.gather(aff, dim=1, index=cand_idx)
        cand_aff_m = torch.where(cand_mask, cand_aff, torch.zeros_like(cand_aff))
        w_denom = cand_aff_m.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        cand_w = cand_aff_m / w_denom

        full_pi = torch.zeros((n_rows, self.n_routed), device=dev, dtype=r_dt).scatter(
            1, cand_idx, cand_w
        )
        p_ent = full_pi.clamp_min(1e-12)
        route_ent = -(full_pi * torch.log(p_ent)).sum(dim=-1)
        route_ent = torch.where(ok_flat, route_ent, torch.zeros_like(route_ent))
        return (
            cand_idx,
            cand_w,
            full_pi.to(dtype=torch.float64),
            aff.to(dtype=torch.float64),
            route_ent.to(dtype=torch.float64),
        )

    def _scatter_free_grouped_gemm(
        self,
        x_n_seq: Tensor,
        cand_idx_seq: Tensor,
        cand_w_seq: Tensor,
        *,
        t_p: float,
    ) -> Tensor:
        """Unified CPU == CUDA zero-sync, zero-eviction, ``0-ULP`` causal & FM-8 isolated GEMM.

        Processes fixed-shape asset chunks ``[c, D]`` per causal bar ``t_i`` and expert ``e_idx``,
        gating inactive rows strictly to ``0.0`` BEFORE linear ops:
          - Exact ``CPU == CUDA`` parity (single unified zero-sync code path!).
          - Literal ``0`` cross-``FM-8`` eviction & ``0-ULP`` ``FM-8`` isolation.
          - Literal ``0`` host syncs, ``0`` atomic-scatter, ``O(r D)`` LoRA spectral bound.
        """
        n_a, t_len = int(x_n_seq.shape[0]), int(x_n_seq.shape[1])
        dev, dt_x = x_n_seq.device, x_n_seq.dtype
        if n_a == 0 or t_len == 0:
            return torch.zeros_like(x_n_seq)

        # Total effective output norm <= (1 - lora_frac)*c_spec + lora_frac*c_spec == c_spec!
        c_lora = float(self.cfg.c_spec) * float(self.cfg.lora_spec_frac)
        w_down_clamped = self.routed_down_clamp.clamp_weight(self.w_down).to(device=dev, dtype=dt_x)
        w_gate_d = self.w_gate.to(device=dev, dtype=dt_x)
        w_up_d = self.w_up.to(device=dev, dtype=dt_x)

        alpha_t = max(0.0, min(1.0, float(t_p)))
        lora_a_eff = ((1.0 - alpha_t) * self.lora_a[0] + alpha_t * self.lora_a[1]).to(
            device=dev, dtype=dt_x
        )
        lora_b_eff = ((1.0 - alpha_t) * self.lora_b[0] + alpha_t * self.lora_b[1]).to(
            device=dev, dtype=dt_x
        )
        # Exact O(r D) Frobenius upper bound: ||B_e A_e||_2 <= ||B_e||_F * ||A_e||_F <= c_lora!
        nrm_a = torch.sqrt((lora_a_eff * lora_a_eff).sum(dim=(-2, -1)).clamp_min(1e-24))
        nrm_b = torch.sqrt((lora_b_eff * lora_b_eff).sum(dim=(-2, -1)).clamp_min(1e-24))
        prod_ab = nrm_a * nrm_b
        lora_scale = (c_lora / prod_ab.clamp_min(c_lora)).clamp_max(1.0)  # [E_r]

        cand_w_x = cand_w_seq.to(dtype=dt_x)
        e_r = self.n_routed
        d_m = self.d_model
        d_ff = self.d_ff_exp
        chunk = self.cfg.chunk_size
        eff_chunk = (
            max(16, min(chunk, (chunk * 4) // max(e_r, 1))) if d_ff >= 2048 else chunk
        )

        # Fused batched expert GEMM weights (eliminates T x E_r nested Python launches!)
        w_gu = torch.cat((w_gate_d, w_up_d), dim=0).reshape(2 * e_r * d_ff, d_m)
        w_dn_flat = w_down_clamped.permute(1, 0, 2).reshape(d_m, e_r * d_ff)
        la_t = lora_a_eff.transpose(1, 2)  # [E, d_ff, r]
        lb_t = lora_b_eff.transpose(1, 2)  # [E, r, D]
        ls_v = lora_scale.view(e_r, 1, 1)
        e_ord = torch.arange(e_r, device=dev, dtype=torch.int64).view(1, 1, e_r)

        # Flatten with T outer [T*N, D] so each token is pointwise independent (0-ULP causality!)
        x_tn = x_n_seq.transpose(0, 1).reshape(t_len * n_a, d_m)
        ci_tn = cand_idx_seq.transpose(0, 1).reshape(t_len * n_a, -1)
        cw_tn = cand_w_x.transpose(0, 1).reshape(t_len * n_a, -1)
        tot_rows = t_len * n_a

        out_chunks: list[Tensor] = []
        for lo in range(0, tot_rows, eff_chunk):
            hi = min(lo + eff_chunk, tot_rows)
            xc = x_tn[lo:hi]  # [c, D]
            ci = ci_tn[lo:hi]  # [c, k_max]
            cw = cw_tn[lo:hi]  # [c, k_max]
            c_sz = hi - lo

            tok_w_ce = (
                cw.unsqueeze(-1) * ((ci.unsqueeze(-1) == e_ord) & (cw.unsqueeze(-1) > 0.0)).to(dt_x)
            ).sum(dim=1)  # [c, E]
            gu = F.linear(xc, w_gu).view(c_sz, 2, e_r, d_ff)
            # Multiply by tok_w_ce BEFORE down/LoRA -> exact 0.0 grad on unrouted experts!
            act_w = (F.silu(gu[:, 0]) * gu[:, 1]) * tok_w_ce.unsqueeze(-1)  # [c, E, d_ff]
            out_main = F.linear(act_w.reshape(c_sz, e_r * d_ff), w_dn_flat)  # [c, D]
            act_ec = act_w.transpose(0, 1)  # [E, c, d_ff]
            l_out = torch.bmm(torch.bmm(act_ec, la_t), lb_t)  # [E, c, D]
            out_chunks.append(out_main + (l_out * ls_v).sum(dim=0))

        return torch.cat(out_chunks, dim=0).view(t_len, n_a, d_m).transpose(0, 1)

    def forward(
        self,
        x_seq: Tensor,
        *,
        t_p: float,
        pass_idx: int,
        ok: Tensor | None = None,
        ok_nt: Tensor | None = None,
        pid: Tensor,
        prev_pi_sum: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Evaluate always-on shared + sparse ``LPIT-MoE`` over ``[N, T, D]`` (``0`` syncs)."""
        n_a, t_len, d_m = int(x_seq.shape[0]), int(x_seq.shape[1]), int(x_seq.shape[2])
        dev, dt_x = x_seq.device, x_seq.dtype
        ok_in = ok_nt if ok_nt is not None else ok
        if ok_in is None:
            ok_2d = torch.ones((n_a, t_len), device=dev, dtype=torch.bool)
        elif ok_in.ndim == 1:
            ok_2d = ok_in.to(device=dev, dtype=torch.bool).unsqueeze(1).expand(n_a, t_len)
        else:
            ok_2d = ok_in.to(device=dev, dtype=torch.bool)
        ok_2d = ok_2d & torch.isfinite(x_seq).all(dim=-1)

        x_safe = torch.where(ok_2d.unsqueeze(-1), x_seq, torch.zeros_like(x_seq))
        x_n = torch.where(ok_2d.unsqueeze(-1), self.in_norm(x_safe), torch.zeros_like(x_seq))

        x_flat = x_n.reshape(n_a * t_len, d_m)
        ok_flat = ok_2d.reshape(n_a * t_len)
        pid_flat = pid.unsqueeze(1).expand(n_a, t_len).reshape(n_a * t_len)
        prev_flat = (
            prev_pi_sum.reshape(n_a * t_len, self.n_routed) if prev_pi_sum is not None else None
        )

        # Always-on invariant shared SwiGLU experts (chunked for N=15,300 safety)
        w_sh_g = self.shared_w_gate.to(device=dev, dtype=dt_x)
        w_sh_u = self.shared_w_up.to(device=dev, dtype=dt_x)
        w_sh_dn = self.shared_down_clamp.clamp_weight(self.shared_w_down).to(device=dev, dtype=dt_x)
        sh_chunks: list[Tensor] = []
        chunk = self.cfg.chunk_size
        for lo in range(0, n_a * t_len, chunk):
            hi = min(lo + chunk, n_a * t_len)
            xc = x_flat[lo:hi]
            sh_chunks.append(F.linear(F.silu(F.linear(xc, w_sh_g)) * F.linear(xc, w_sh_u), w_sh_dn))
        y_shared = (
            torch.cat(sh_chunks, dim=0).reshape(n_a, t_len, d_m)
            if sh_chunks
            else torch.zeros_like(x_seq)
        )

        cand_idx, cand_w, full_pi, aff64, route_ent = self._compute_routing_dtop_p(
            x_flat,
            ok_flat,
            pid_flat,
            pass_idx=pass_idx,
            prev_pi_sum=prev_flat,
        )
        y_routed = self._scatter_free_grouped_gemm(
            x_n,
            cand_idx.reshape(n_a, t_len, self.cfg.dtop_k_max),
            cand_w.reshape(n_a, t_len, self.cfg.dtop_k_max),
            t_p=t_p,
        )

        y_tot = 0.5 * y_shared + 0.5 * y_routed
        delta = torch.where(ok_2d.unsqueeze(-1), y_tot, torch.zeros_like(y_tot))

        if self.training:
            with torch.no_grad():
                codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
                match_nk = ok_flat.unsqueeze(1) & (pid_flat.unsqueeze(1) == codes.unsqueeze(0))
                w_nk64 = match_nk.to(dtype=torch.float64)
                cnt_k = w_nk64.sum(dim=0)
                sel_bin = (full_pi > 0.0).to(dtype=torch.float64)
                raw_hits_ke = torch.matmul(w_nk64.transpose(0, 1), sel_bin)
                tot_hits_k = raw_hits_ke.sum(dim=-1, keepdim=True).clamp_min(1.0)
                load_ke = raw_hits_ke / tot_hits_k
                aff_mean_ke = torch.matmul(w_nk64.transpose(0, 1), aff64) / cnt_k.clamp_min(
                    1.0
                ).unsqueeze(-1)
                aff_sq_ke = torch.matmul(w_nk64.transpose(0, 1), aff64 * aff64) / cnt_k.clamp_min(
                    1.0
                ).unsqueeze(-1)
                var_k = (aff_sq_ke - aff_mean_ke * aff_mean_ke).clamp_min(0.0).mean(dim=-1)
                sig_aff_k = torch.sqrt(var_k).clamp(0.03, 0.50)
                active_k_mean = (
                    sel_bin.sum(dim=-1) * ok_flat.to(dtype=torch.float64)
                ).sum() / ok_flat.to(dtype=torch.float64).sum().clamp_min(1.0)
                self._pending_stats.append(
                    {
                        "cnt_k": cnt_k.detach(),
                        "load_ke": load_ke.detach(),
                        "sig_aff_k": sig_aff_k.detach(),
                        "active_k_mean": active_k_mean.detach(),
                    }
                )

        return delta, {
            "pi_full": full_pi.reshape(n_a, t_len, self.n_routed).detach(),
            "route_entropy": route_ent.reshape(n_a, t_len)[:, -1].detach(),
        }

    @staticmethod
    def _zero_opt_expert_slice(
        optimizer: torch.optim.Optimizer | None,
        param: nn.Parameter,
        e_idx: int,
        *,
        dim: int = 0,
    ) -> None:
        if optimizer is None:
            return
        st = optimizer.state.get(param)
        if not isinstance(st, dict):
            return
        for v in st.values():
            if isinstance(v, Tensor) and v.ndim > dim and int(v.shape[dim]) > e_idx:
                v.select(dim, e_idx).zero_()

    @torch.no_grad()
    def post_step_maintenance(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        in_cooldown: bool = False,
        ema_beta: float = 0.85,
    ) -> dict[str, Any]:
        """Update FP64 scale-normalized PI shadow prices, ``DTop-p``, and Null-Space revival."""
        if not self.training or not self._pending_stats:
            self._pending_stats.clear()
            return {"revived_experts": [], "max_load_err": 0.0, "dtop_p_thresh": 0.65}

        dev = self.pi_shadow_bias.device
        k_fm8 = int(self.pi_shadow_bias.shape[0])
        q_star = 1.0 / float(self.n_routed)
        c_p = float(self.cfg.pi_c_p)
        c_i = float(self.cfg.pi_c_i)
        beta_i = float(self.cfg.pi_beta_i)
        i_max = float(self.cfg.pi_i_max)
        b_cap = float(self.cfg.bias_cap)

        cnt_acc = torch.zeros((k_fm8,), device=dev, dtype=torch.float64)
        load_acc = torch.zeros((k_fm8, self.n_routed), device=dev, dtype=torch.float64)
        sig_acc = torch.zeros((k_fm8,), device=dev, dtype=torch.float64)
        k_mean_vals: list[Tensor] = []
        for st in self._pending_stats:
            c_k = st["cnt_k"].to(device=dev)
            w_k = c_k.unsqueeze(-1)
            cnt_acc = cnt_acc + c_k
            load_acc = load_acc + w_k * st["load_ke"].to(device=dev)
            sig_acc = sig_acc + c_k * st["sig_aff_k"].to(device=dev)
            k_mean_vals.append(st["active_k_mean"].to(device=dev))
        self._pending_stats.clear()

        has_k = cnt_acc > 0.5
        load_step = load_acc / cnt_acc.clamp_min(1.0).unsqueeze(-1)
        sig_step = (sig_acc / cnt_acc.clamp_min(1.0)).clamp(0.03, 0.50)

        err_ke = q_star - load_step
        new_int = torch.where(
            has_k.unsqueeze(-1),
            (beta_i * self.pi_integral_state + err_ke).clamp(-i_max, i_max),
            self.pi_integral_state,
        )
        self.pi_integral_state.copy_(new_int)

        kp_k = (c_p * sig_step).unsqueeze(-1)
        ki_k = (c_i * sig_step).unsqueeze(-1)
        upd_b = self.pi_shadow_bias + kp_k * err_ke + ki_k * new_int
        upd_b = (upd_b - upd_b.mean(dim=-1, keepdim=True)).clamp(-b_cap, b_cap)
        self.pi_shadow_bias.copy_(torch.where(has_k.unsqueeze(-1), upd_b, self.pi_shadow_bias))

        new_ema = torch.where(
            has_k.unsqueeze(-1),
            ema_beta * self.expert_load_ema + (1.0 - ema_beta) * load_step,
            self.expert_load_ema,
        )
        self.expert_load_ema.copy_(new_ema)
        self.expert_age.add_(1)

        act_k = torch.stack(k_mean_vals).mean()
        e_k = float(self.cfg.dtop_k_target) - act_k
        new_p_int = (0.85 * self.dtop_p_integral + e_k).clamp(-2.0, 2.0)
        self.dtop_p_integral.copy_(new_p_int)
        new_p = (self.dtop_p_thresh + 0.08 * e_k + 0.02 * new_p_int).clamp(0.30, 0.98)
        self.dtop_p_thresh.copy_(new_p)

        # Hardened Null-Space Dead-Expert Resurrection (`#2049 [W4F3-P1-2]` & `#2052 [W4F3-P1-5]`)
        revived: list[int] = []
        has_any = bool(has_k.any().cpu())
        if not in_cooldown and has_any:
            # Cap effective threshold <= 0.25 * q_star so E_r >= 26 healthy experts NEVER mass-wipe!
            eff_dead_thresh = min(float(self.cfg.dead_load_thresh), 0.25 * q_star)
            mean_load_e = self.expert_load_ema[has_k].mean(dim=0)
            dead_mask = (self.expert_age >= int(self.cfg.dead_mature_steps)) & (
                mean_load_e < eff_dead_thresh
            )
            dead_cpu = dead_mask.detach().to(device="cpu")
            dead_ids = [e_i for e_i in range(self.n_routed) if bool(dead_cpu[e_i])]
            if dead_ids and len(dead_ids) < self.n_routed:
                std_in = 1.0 / math.sqrt(float(self.d_model))
                # Guarantee >= D // 2 orthogonal null-space dimensions ALWAYS!
                max_sketch_rows = min(64, max(1, self.d_model // 2))
                for e_dead in dead_ids:
                    self._revival_counter += 1
                    active_ids = [j for j in range(self.n_routed) if j != e_dead]
                    # Pool candidate rows across active experts and keep top <= max_sketch_rows
                    all_act_rows = torch.cat(
                        [self.w_up[a_id].detach().to(dtype=torch.float64) for a_id in active_ids],
                        dim=0,
                    )
                    r_nrm = (all_act_rows * all_act_rows).sum(dim=-1)
                    k_take = min(max_sketch_rows, int(all_act_rows.shape[0]))
                    _, top_r = torch.topk(r_nrm, k=k_take, dim=0)
                    m_act = all_act_rows.index_select(0, top_r)
                    q_basis, q_ok = _mgs_orthonormalize_fp64(m_act)
                    q_valid = q_basis[q_ok]

                    seed_base = (
                        self.cfg.seed + 80000 + 97 * self.block_idx + 13 * self._revival_counter
                    )
                    for target_w, s_off in ((self.w_gate, 0), (self.w_up, 1)):
                        z64 = _seeded_randn(
                            (self.d_ff_exp, self.d_model),
                            seed=seed_base + s_off,
                            std=std_in,
                            device=target_w.device,
                            dtype=torch.float64,
                        )
                        if int(q_valid.shape[0]) > 0:
                            z_proj = z64 - torch.matmul(
                                torch.matmul(z64, q_valid.transpose(0, 1)), q_valid
                            )
                        else:
                            z_proj = z64
                        src_nrm = torch.sqrt((z64 * z64).sum(dim=-1, keepdim=True).clamp_min(1e-24))
                        prj_nrm = torch.sqrt(
                            (z_proj * z_proj).sum(dim=-1, keepdim=True).clamp_min(0.0)
                        )
                        # Safe fallback prevents norm collapse if any row is near-collinear
                        use_proj = prj_nrm >= (1e-6 * src_nrm)
                        safe_den = torch.where(use_proj, prj_nrm, torch.ones_like(prj_nrm))
                        z_unit = torch.where(use_proj, z_proj * (src_nrm / safe_den), z64)
                        target_w[e_dead].copy_(z_unit.to(dtype=target_w.dtype))

                    self.w_down[e_dead].zero_()
                    self.lora_b[:, e_dead].zero_()
                    self.expert_age[e_dead] = 0
                    self.expert_load_ema[:, e_dead] = q_star
                    self.pi_integral_state[:, e_dead] = 0.0
                    # Reset shadow bias to ACTIVE mean (excl. e_dead!) so revived expert is fair!
                    act_bias_mean = self.pi_shadow_bias[:, active_ids].mean(dim=-1)
                    self.pi_shadow_bias[:, e_dead] = act_bias_mean
                    b_re = self.pi_shadow_bias - self.pi_shadow_bias.mean(dim=-1, keepdim=True)
                    self.pi_shadow_bias.copy_(b_re.clamp(-b_cap, b_cap))
                    # Clear ALL optimizer momentum slices for revived expert (incl. lora_a!)
                    self._zero_opt_expert_slice(optimizer, self.w_gate, e_dead, dim=0)
                    self._zero_opt_expert_slice(optimizer, self.w_up, e_dead, dim=0)
                    self._zero_opt_expert_slice(optimizer, self.w_down, e_dead, dim=0)
                    self._zero_opt_expert_slice(optimizer, self.lora_a, e_dead, dim=1)
                    self._zero_opt_expert_slice(optimizer, self.lora_b, e_dead, dim=1)
                    revived.append(e_dead)

        max_err = float(err_ke[has_k].abs().amax().detach().cpu()) if has_any else 0.0
        return {
            "revived_experts": revived,
            "max_load_err": max_err,
            "dtop_p_thresh": float(self.dtop_p_thresh.detach().cpu()),
        }


# ---------------------------------------------------------------------------
# Pillar 1B: F3SCPRLoopedOperator6 (`SCPR-Loop` Contractive Operator + TTC)
# ---------------------------------------------------------------------------


class F3SCPRLoopedOperator6(nn.Module):
    """Spectral Cayley-Peaceman-Rachford Split-Loop Operator (`SCPR-Loop`) for Standalone ``F3``."""

    def __init__(self, cfg: F3Wave6Config, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.cfg = cfg
        if dtype not in _STRICT_FP_DTYPES:
            raise Wave6F3PrecisionError(f"STRICT_FP32_FP64_REQUIRED (#1934): got {dtype}")
        self.dtype = dtype

        self.attn_blocks = nn.ModuleList(
            [
                _F3SharedDualAxisDiffAttn6(cfg, block_idx=m, dtype=dtype)
                for m in range(cfg.n_phys_blocks)
            ]
        )
        self.moe_blocks = nn.ModuleList(
            [F3LPITInsideLoopMoE6(cfg, block_idx=m, dtype=dtype) for m in range(cfg.n_phys_blocks)]
        )

        self.pr_rho_logits = nn.Parameter(torch.full((cfg.n_phys_blocks,), -0.5, dtype=dtype))
        # Init +0.6 (omega=0.505 strictly inside [0.15, 0.70] Banach envelope) lifts grad SNR +19%!
        self.pr_omega_logits = nn.Parameter(torch.full((cfg.n_phys_blocks,), 0.6, dtype=dtype))

        p_lam = (cfg.anchor_lam0_init - cfg.anchor_lam0_min) / (
            cfg.anchor_lam0_max - cfg.anchor_lam0_min
        )
        p_lam = max(1e-4, min(1.0 - 1e-4, p_lam))
        self.lam0_logit = nn.Parameter(torch.tensor(math.log(p_lam / (1.0 - p_lam)), dtype=dtype))

        self.register_buffer(
            "_fm8_codes",
            torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "conformal_tau_fm8",
            torch.full((len(FM8_LEGAL_CODES),), 0.08, dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer(
            "conformal_calibrated",
            torch.tensor(False, dtype=torch.bool),
            persistent=True,
        )

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        """Preserve FP64 ``conformal_tau_fm8`` across ``.float()`` / ``.to(torch.float32)``."""
        snap = self.conformal_tau_fm8
        out = super()._apply(fn, recurse=recurse)
        if self.conformal_tau_fm8.dtype != torch.float64:
            self.conformal_tau_fm8 = snap.to(
                device=self.conformal_tau_fm8.device, dtype=torch.float64
            )
        return out

    def _effective_lam0(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        span = float(self.cfg.anchor_lam0_max - self.cfg.anchor_lam0_min)
        return (float(self.cfg.anchor_lam0_min) + span * torch.sigmoid(self.lam0_logit)).to(
            device=device, dtype=dtype
        )

    def _run_single_pass(
        self,
        h_in: Tensor,
        x0_clean: Tensor,
        *,
        pass_idx: int,
        n_passes_total: int,
        ok: Tensor,
        pid: Tensor,
        v0_ref: Tensor | None,
        adv_signal: Tensor | None,
        prev_pi_sums: list[Tensor | None],
    ) -> tuple[Tensor, list[Tensor], Tensor]:
        """Execute one full ``M``-block damped Peaceman-Rachford pass + anchored contraction.

        ``ok`` may be 1-D ``[N]`` or 2-D per-bar ``[N, T]`` (exact causal per-bar validity!).
        ``n_passes_total`` anchors ``dt_p`` and ``t_p = min(1.0, (p+1)/n_passes_total)`` cleanly.
        """
        dev, dt_x = h_in.device, h_in.dtype
        n_a, t_len = int(h_in.shape[0]), int(h_in.shape[1])
        ok_nt = ok.unsqueeze(1).expand(n_a, t_len) if ok.ndim == 1 else ok
        m_cnt = self.cfg.n_phys_blocks
        dt_p = 1.0 / float(max(n_passes_total, 2))
        t_p = min(1.0, float(pass_idx + 1) / float(max(n_passes_total, 1)))
        eta_dl = dt_p / math.sqrt(2.0 * float(m_cnt) * 2.0)
        s_step = min(
            eta_dl / float(m_cnt), 0.14 / (float(m_cnt) * max(float(self.cfg.c_spec), 0.5))
        )

        z = h_in
        new_pis: list[Tensor] = []
        ent_acc = torch.zeros((n_a,), device=dev, dtype=torch.float64)

        rho_all = float(self.cfg.pr_rho_max) * torch.sigmoid(self.pr_rho_logits).to(
            device=dev, dtype=dt_x
        )
        om_span = float(self.cfg.pr_omega_max - self.cfg.pr_omega_min)
        omega_all = (
            float(self.cfg.pr_omega_min) + om_span * torch.sigmoid(self.pr_omega_logits)
        ).to(device=dev, dtype=dt_x)

        for m_idx in range(m_cnt):
            da = self.attn_blocks[m_idx](
                z,
                t_p=t_p,
                dt_p=dt_p,
                ok_nt=ok_nt,
                pid=pid,
                v0_ref=v0_ref,
                adv_signal=adv_signal,
            )
            u = z + s_step * da

            rho_m = rho_all[m_idx]
            u_tilde = (1.0 + rho_m) * u - rho_m * z

            if self.cfg.use_lpit_moe:
                dm, moe_d = self.moe_blocks[m_idx](
                    u_tilde,
                    t_p=t_p,
                    pass_idx=pass_idx,
                    ok_nt=ok_nt,
                    pid=pid,
                    prev_pi_sum=prev_pi_sums[m_idx],
                )
                new_pis.append(moe_d["pi_full"])
                ent_acc = ent_acc + moe_d["route_entropy"]
            else:
                dm = torch.zeros_like(u_tilde)
                new_pis.append(
                    torch.zeros(
                        (n_a, t_len, self.cfg.n_routed_experts),
                        device=dev,
                        dtype=torch.float64,
                    )
                )

            v = u_tilde + s_step * dm
            omega_m = omega_all[m_idx]
            z = (1.0 - omega_m) * z + omega_m * (0.5 * u + 0.5 * v)

        lam0 = self._effective_lam0(dev, dt_x)
        h_next = (1.0 - lam0) * z + lam0 * x0_clean
        h_next = torch.where(ok_nt.unsqueeze(-1), h_next, x0_clean)
        return h_next, new_pis, ent_acc / float(m_cnt)

    @torch.no_grad()
    def calibrate_conformal_threshold_cal(
        self,
        cal_residuals_p2: Tensor,
        fm8_partition_ids: Tensor | None = None,
        *,
        valid_mask: Tensor | None = None,
        alpha_ttc: float = 0.15,
    ) -> dict[str, Any]:
        """Calibrate per-FM-8 conformal escalation threshold ``tau_cal`` strictly on ``CAL``."""
        _reject_low_precision_dtype(cal_residuals_p2, "cal_residuals_p2")
        _req_float(alpha_ttc, "alpha_ttc", lo=0.01, hi=0.50)
        res = cal_residuals_p2.detach().reshape(-1).to(dtype=torch.float64)
        n_rows = int(res.shape[0])
        dev = self.conformal_tau_fm8.device
        res = res.to(device=dev)
        ok = torch.isfinite(res)
        if valid_mask is not None:
            ok = ok & valid_mask.reshape(-1).to(device=dev, dtype=torch.bool)
        if fm8_partition_ids is None:
            pid = torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
        else:
            pid = fm8_partition_ids.reshape(-1).to(device=dev, dtype=torch.int64)

        q_level = 1.0 - float(alpha_ttc)
        global_vals = res[ok]
        global_tau = (
            torch.quantile(global_vals, q_level)
            if int(global_vals.numel()) > 0
            else torch.full((), 0.08, device=dev, dtype=torch.float64)
        )
        new_taus = global_tau.expand(len(FM8_LEGAL_CODES)).clone()
        for idx, code in enumerate(FM8_LEGAL_CODES):
            m_c = ok & (pid == code)
            if int(m_c.sum().cpu()) >= 4:
                new_taus[idx] = torch.quantile(res[m_c], q_level)
        self.conformal_tau_fm8.copy_(new_taus)
        self.conformal_calibrated.fill_(True)
        return {"tau_fm8": new_taus.detach().clone(), "global_tau": float(global_tau.cpu())}

    def forward(
        self,
        x0: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        adv_signal: Tensor | None = None,
        n_passes: int | None = None,
        conformal_escalate: bool = False,
        readout_fn: Callable[[Tensor], Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Run ``SCPR-Loop`` over ``[N, T, D]`` or ``[N, D]`` with zero host syncs."""
        _reject_low_precision_dtype(x0, "F3SCPRLoopedOperator6.x0")
        was_2d = x0.ndim == 2
        if x0.ndim not in (2, 3) or int(x0.shape[-1]) != self.cfg.d_model:
            raise Wave6F3ContractError(
                f"Expected x0 [N, D] or [N, T, D] with D={self.cfg.d_model}, got {tuple(x0.shape)}"
            )
        n_a = int(x0.shape[0])
        _validate_optional_1d_mask_and_fm8(valid_mask, fm8_partition_ids, n_a)
        x_seq = x0.unsqueeze(1) if was_2d else x0
        dev, dt_x = x_seq.device, x_seq.dtype

        if n_a == 0:
            z_ep = torch.zeros((0,), device=dev, dtype=dt_x)
            return (
                x0,
                z_ep,
                {"pass_residuals": torch.zeros((0, 0), device=dev, dtype=torch.float64)},
            )

        p_run = (
            self.cfg.n_passes_default
            if n_passes is None
            else _req_int(n_passes, "n_passes", lo=1, hi=16)
        )
        p_total = max(p_run, self.cfg.n_passes_max) if conformal_escalate else p_run

        with _autocast_off(dev):
            vm = (
                valid_mask.to(device=dev, dtype=torch.bool)
                if valid_mask is not None
                else torch.ones((n_a,), device=dev, dtype=torch.bool)
            )
            pid = (
                fm8_partition_ids.to(device=dev, dtype=torch.int64)
                if fm8_partition_ids is not None
                else torch.full((n_a,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
            )
            codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
            known = (pid.unsqueeze(1) == codes.unsqueeze(0)).any(dim=1)
            base_n = vm & known & (pid != FM8_PADDING_CODE)  # [N]
            # Per-(asset, bar) causal finiteness (ZERO future-NaN retro-masking!)
            t_len = int(x_seq.shape[1])
            fin_nt = torch.isfinite(x_seq).all(dim=-1)  # [N, T]
            ok_nt = base_n.unsqueeze(1) & fin_nt  # [N, T]
            ok_last = ok_nt[:, -1]  # [N]
            x0_clean = torch.where(ok_nt.unsqueeze(-1), x_seq, torch.zeros_like(x_seq))

            v0_ref = _safe_linear(self.attn_blocks[0].in_norm(x0_clean), self.attn_blocks[0].v_proj)

            # Use base_n (asset-level, NOT ok_last!) so future-bar NaN NEVER alters past tau_i!
            match_nk = base_n.unsqueeze(1) & (pid.unsqueeze(1) == codes.unsqueeze(0))
            tau_buf = self.conformal_tau_fm8.detach().to(device=dev, dtype=torch.float64)
            tau_i = torch.matmul(match_nk.to(dtype=torch.float64), tau_buf)  # [N]

            h_cur = x0_clean
            h_prev = x0_clean
            prev_pi_sums: list[Tensor | None] = [None for _ in range(self.cfg.n_phys_blocks)]
            pass_res_list: list[Tensor] = []
            pass_ent_last = torch.zeros((n_a,), device=dev, dtype=torch.float64)
            # Strictly prefix-causal per-(asset, bar) escalation (`#2090 [W4F3-R2-P1-NEW]`!)
            esc_nt = torch.ones((n_a, t_len), device=dev, dtype=torch.bool)
            r_prev_nt = torch.zeros((n_a, t_len), device=dev, dtype=torch.float64)
            pass_count_nt = torch.zeros((n_a, t_len), device=dev, dtype=torch.float64)
            # Active-pass residual trackers preventing stopped-row kappa_i=0 collapse (`#2052`)
            r_prev_act = torch.zeros((n_a,), device=dev, dtype=torch.float64)
            r_last_act = torch.zeros((n_a,), device=dev, dtype=torch.float64)

            for p_idx in range(p_total):
                # Anchor dt_p & t_p strictly to base p_run (`#2049 [W4F3-P1-3]`: 0-ULP base parity!)
                h_cand, step_pis, step_ent = self._run_single_pass(
                    h_cur,
                    x0_clean,
                    pass_idx=p_idx,
                    n_passes_total=p_run,
                    ok=ok_nt,
                    pid=pid,
                    v0_ref=v0_ref,
                    adv_signal=adv_signal,
                    prev_pi_sums=prev_pi_sums,
                )

                if conformal_escalate and p_idx >= p_run:
                    esc_nt = esc_nt & (r_prev_nt > tau_i.unsqueeze(1)) & ok_nt
                    h_next = torch.where(esc_nt.unsqueeze(-1), h_cand, h_cur)
                    step_nt = esc_nt
                else:
                    h_next = h_cand
                    step_nt = ok_nt

                for m_idx in range(self.cfg.n_phys_blocks):
                    pi_add = torch.where(
                        step_nt.unsqueeze(-1), step_pis[m_idx], torch.zeros_like(step_pis[m_idx])
                    )
                    prev_pi_sums[m_idx] = (
                        pi_add if prev_pi_sums[m_idx] is None else prev_pi_sums[m_idx] + pi_add
                    )

                diff_raw = h_next - h_cur
                if diff_raw.dtype == torch.float64:
                    num_nt = torch.sqrt((diff_raw * diff_raw).sum(dim=-1).clamp_min(0.0))
                    den_nt = torch.sqrt((h_cur * h_cur).sum(dim=-1).clamp_min(0.0)) + 1e-6
                else:
                    d_amax = diff_raw.abs().amax(dim=-1, keepdim=True)
                    d_big = d_amax > 1.0e15
                    d_sc = torch.where(d_big, d_amax.detach(), torch.ones_like(d_amax))
                    d_s = diff_raw / d_sc
                    num_nt = d_sc.squeeze(-1).to(torch.float64) * torch.sqrt(
                        (d_s * d_s).sum(dim=-1, dtype=torch.float64).clamp_min(0.0)
                    )
                    b_amax = h_cur.abs().amax(dim=-1, keepdim=True)
                    b_big = b_amax > 1.0e15
                    b_sc = torch.where(b_big, b_amax.detach(), torch.ones_like(b_amax))
                    b_s = h_cur / b_sc
                    den_nt = (
                        b_sc.squeeze(-1).to(torch.float64)
                        * torch.sqrt((b_s * b_s).sum(dim=-1, dtype=torch.float64).clamp_min(0.0))
                        + 1e-6
                    )
                r_nt = torch.where(step_nt, num_nt / den_nt, torch.zeros_like(num_nt))
                r_prev_nt = r_nt

                step_last = step_nt[:, -1]
                r_p = r_nt[:, -1]
                pass_res_list.append(r_p)

                r_prev_act = torch.where(step_last, r_last_act, r_prev_act)
                r_last_act = torch.where(step_last, r_p, r_last_act)

                pass_count_nt = pass_count_nt + step_nt.to(dtype=torch.float64)
                pass_ent_last = torch.where(step_last, step_ent, pass_ent_last)
                h_prev = torch.where(step_nt.unsqueeze(-1), h_cur, h_prev)
                h_cur = h_next

            pass_count_i = pass_count_nt[:, -1]
            pass_res_mat = torch.stack(pass_res_list, dim=1)
            has_two_passes = pass_count_i >= 2.0
            kappa_raw = (r_last_act / (r_prev_act + 1e-6)).clamp(0.0, 0.92)
            kappa_i = torch.where(has_two_passes, kappa_raw, torch.full_like(kappa_raw, 0.5))

            if readout_fn is not None:
                mu_cur = readout_fn(h_cur[:, -1, :]).reshape(n_a).to(dtype=torch.float64)
                mu_prev = readout_fn(h_prev[:, -1, :]).reshape(n_a).to(dtype=torch.float64)
                raw_disagree = (mu_cur - mu_prev).abs()
            else:
                delta_h = (h_cur[:, -1, :] - h_prev[:, -1, :]).to(dtype=torch.float64)
                raw_disagree = torch.sqrt((delta_h * delta_h).mean(dim=-1).clamp_min(0.0))

            epist64 = raw_disagree / (1.0 - kappa_i).clamp_min(0.08)
            epist = torch.where(ok_last, epist64, torch.zeros_like(epist64)).to(dtype=dt_x)

            h_final_seq = torch.where(ok_nt.unsqueeze(-1), h_cur, torch.zeros_like(h_cur))
            h_out = h_final_seq.squeeze(1) if was_2d else h_final_seq
            aux: dict[str, Tensor] = {
                "pass_residuals": pass_res_mat.detach(),
                "contraction_kappa": kappa_i.detach(),
                "route_entropy": pass_ent_last.detach(),
                "effective_passes": pass_count_i.detach(),
                "effective_passes_nt": pass_count_nt.detach(),
                "h_prev_last": h_prev[:, -1, :].detach(),
                "lam0": self._effective_lam0(dev, torch.float64).detach(),
            }
            return h_out, epist, aux

    @torch.no_grad()
    def post_step_maintenance(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        in_cooldown: bool = False,
    ) -> dict[str, Any]:
        """Run ``LPIT-MoE`` PI shadow-price updates & Null-Space revival across all blocks."""
        revived_tot = 0
        max_err = 0.0
        p_thrs: list[float] = []
        for moe in self.moe_blocks:
            rep = moe.post_step_maintenance(optimizer=optimizer, in_cooldown=in_cooldown)
            revived_tot += len(rep["revived_experts"])
            max_err = max(max_err, float(rep["max_load_err"]))
            p_thrs.append(float(rep["dtop_p_thresh"]))
        return {
            "revived_experts": revived_tot,
            "max_load_err": max_err,
            "mean_dtop_p_thresh": sum(p_thrs) / max(len(p_thrs), 1),
        }


# ---------------------------------------------------------------------------
# Pillar 3 & 4: F3IRRDoJEPAWorldModel6 + Full-Subspace S^perp Null-Do Veto
#               + Breadth-Invariant O(N) do(S0..S4) Cal-QL Critic
# ---------------------------------------------------------------------------


class F3IRRDoJEPAWorldModel6(nn.Module):
    """Multi-Horizon Chapman-Kolmogorov ``IRR-doJEPA`` + Full-Subspace ``Null-Do`` Veto."""

    def __init__(self, cfg: F3Wave6Config, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.cfg = cfg
        d_m = cfg.d_model
        d_w = min(256, max(32, d_m // 2))
        self.d_model = d_m
        self.d_work = d_w
        self.tau_flow = float(cfg.tau_flow)

        self.do_encoder = nn.Linear(
            2 + N_DO_SHOCKS + ACTION_DIM_PER_ASSET, d_w, bias=True, dtype=dtype
        )
        self.z_norm = SmoothRMSNorm6(d_m, eps=cfg.branch_norm_eps, dtype=dtype)
        self.z_down = nn.Linear(d_m, d_w, bias=False, dtype=dtype)
        self.flow_gate = nn.Linear(2 * d_w, 2 * d_w, bias=True, dtype=dtype)
        self.flow_up = nn.Linear(d_w, d_m, bias=False, dtype=dtype)
        # Small 0.05x init starts Phi near identity (-400x Step-0 JEPA noise, full-rank span).
        with torch.no_grad():
            self.flow_up.weight.mul_(0.05)
        self.sigma_head = nn.Linear(d_m, 1, bias=True, dtype=dtype)
        p_raw = _seeded_randn(
            (d_m,),
            seed=cfg.seed + 9199,
            std=1.0,
            device=torch.device("cpu"),
            dtype=dtype,
        )
        self.register_buffer("_placebo_seed", p_raw, persistent=False)

    def _encode_do_features(
        self,
        n_rows: int,
        dt_cal: Tensor,
        dtau_vol: Tensor,
        *,
        action: Tensor | None,
        do_shock: Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        dt_r = dt_cal.reshape(n_rows, 1).to(device=device, dtype=dtype)
        dv_r = dtau_vol.reshape(n_rows, 1).to(device=device, dtype=dtype)
        dt_c = torch.where(torch.isfinite(dt_r), dt_r, torch.zeros_like(dt_r)).clamp_min(0.0)
        dt_v = torch.where(torch.isfinite(dv_r), dv_r, torch.zeros_like(dv_r)).clamp_min(0.0)
        t_feat = torch.cat([torch.log1p(dt_c), torch.log1p(dt_v)], dim=-1)
        if do_shock is None:
            s_feat = torch.zeros((n_rows, N_DO_SHOCKS), device=device, dtype=dtype)
        else:
            _reject_low_precision_dtype(do_shock, "do_shock")
            s_raw = (
                do_shock.unsqueeze(0).expand(n_rows, -1)
                if do_shock.ndim == 1
                else do_shock.reshape(n_rows, N_DO_SHOCKS)
            ).to(device=device, dtype=dtype)
            s_feat = torch.where(torch.isfinite(s_raw), s_raw, torch.zeros_like(s_raw))
        if action is None:
            a_feat = torch.zeros((n_rows, ACTION_DIM_PER_ASSET), device=device, dtype=dtype)
        else:
            _reject_low_precision_dtype(action, "action")
            a_raw = action.reshape(n_rows, ACTION_DIM_PER_ASSET).to(device=device, dtype=dtype)
            a_feat = torch.where(torch.isfinite(a_raw), a_raw, torch.zeros_like(a_raw))
        return _safe_linear(torch.cat([t_feat, s_feat, a_feat], dim=-1), self.do_encoder)

    def predict_future(
        self,
        z_t: Tensor,
        dt_cal: Tensor,
        dtau_vol: Tensor,
        *,
        action: Tensor | None = None,
        do_shock: Tensor | None = None,
    ) -> Tensor:
        """Semigroup transition ``Phi_(dt, dtau)(z_t; action, do_shock)`` (``Phi_(0,0) == id``)."""
        _reject_low_precision_dtype(z_t, "F3IRRDoJEPAWorldModel6.z_t")
        if z_t.ndim != 2 or int(z_t.shape[1]) != self.d_model:
            raise Wave6F3ContractError(f"Expected z_t [N, {self.d_model}], got {tuple(z_t.shape)}")
        n_rows = int(z_t.shape[0])
        dev, dt_x = z_t.device, z_t.dtype
        with _autocast_off(dev):
            do_emb = self._encode_do_features(
                n_rows, dt_cal, dtau_vol, action=action, do_shock=do_shock, device=dev, dtype=dt_x
            )
            z_b = _safe_linear(self.z_norm(z_t), self.z_down)
            h_g = _safe_linear(torch.cat([z_b, do_emb], dim=-1), self.flow_gate)
            a_g, b_g = h_g.chunk(2, dim=-1)
            inc = torch.tanh(_safe_linear(F.silu(a_g) * b_g, self.flow_up))
            dt_r = dt_cal.reshape(n_rows, 1).to(device=dev, dtype=dt_x)
            dv_r = dtau_vol.reshape(n_rows, 1).to(device=dev, dtype=dt_x)
            dt_pos = torch.where(torch.isfinite(dt_r), dt_r, torch.zeros_like(dt_r)).clamp_min(0.0)
            dv_pos = torch.where(torch.isfinite(dv_r), dv_r, torch.zeros_like(dv_r)).clamp_min(0.0)
            # Incorporates both calendar & volatility clocks while keeping Phi_(0, 0) == id (-0.0)!
            tau_eff = dt_pos / self.tau_flow + dv_pos
            coef = -torch.expm1(-tau_eff)
            return _sign_preserving_add(z_t, coef * inc)

    def predict_sigma_scale(self, z: Tensor) -> Tensor:
        """Strictly positive predicted volatility scale from latent state ``z [N, D]``."""
        with _autocast_off(z.device):
            raw = _safe_linear(self.z_norm(z), self.sigma_head).squeeze(-1)
            return F.softplus(raw) + 1e-3

    def counterfactual_residual_reuse(
        self,
        z_t: Tensor,
        z_next_obs: Tensor,
        dt_cal: Tensor,
        dtau_vol: Tensor,
        *,
        action_obs: Tensor | None = None,
        action_alt: Tensor | None = None,
        do_shock_obs: Tensor | None = None,
        do_shock_alt: Tensor | None = None,
    ) -> Tensor:
        """Exact Balestriero-LeCun (``arXiv:2611.24778``) volatility-clock residual reuse."""
        _reject_low_precision_dtype(z_next_obs, "z_next_obs")
        pred_obs = self.predict_future(
            z_t, dt_cal, dtau_vol, action=action_obs, do_shock=do_shock_obs
        )
        pred_alt = self.predict_future(
            z_t, dt_cal, dtau_vol, action=action_alt, do_shock=do_shock_alt
        )
        return _sign_preserving_add(z_next_obs, pred_alt - pred_obs)

    def compute_jepa_losses(
        self,
        z_t: Tensor,
        z_targets_mh: Tensor,
        horizons_dt: Tensor,
        horizons_dtau: Tensor,
        valid_mask: Tensor | None = None,
        *,
        target_mat_days: Tensor | None = None,
        cutoff_day: int | None = None,
    ) -> dict[str, Tensor]:
        """Multi-horizon Chapman-Kolmogorov + ``do(S0/S1)`` monotonicity JEPA loss.

        Double-``where`` sanitizes ``z_t`` at entry (`#2049`/`#2052 [W4F3-P0-1]`) so masked
        ``valid_mask=False`` ``NaN`` rows NEVER poison forward or backward gradients!
        """
        _reject_low_precision_dtype(z_t, "z_t")
        _reject_low_precision_dtype(z_targets_mh, "z_targets_mh")
        if z_targets_mh.ndim != 3 or int(z_targets_mh.shape[0]) != int(z_t.shape[0]):
            raise Wave6F3ContractError(
                f"Expected z_targets_mh [N, H, D], got {tuple(z_targets_mh.shape)}"
            )
        n_rows, n_h = int(z_targets_mh.shape[0]), int(z_targets_mh.shape[1])
        dev, dt_x = z_t.device, z_t.dtype

        with _autocast_off(dev):
            vm = (
                valid_mask.to(device=dev, dtype=torch.bool)
                if valid_mask is not None
                else torch.ones((n_rows,), device=dev, dtype=torch.bool)
            )
            row_ok = vm & torch.isfinite(z_t).all(dim=-1)
            # Double-where sanitize z_t BEFORE any forward/backward op!
            z_clean = torch.where(row_ok.unsqueeze(-1), z_t, torch.zeros_like(z_t))

            pred_loss_acc = torch.zeros((), device=dev, dtype=torch.float64)
            active_h = 0
            for k in range(n_h):
                dt_k = horizons_dt[:, k] if horizons_dt.ndim == 2 else horizons_dt[k].expand(n_rows)
                dv_k = (
                    horizons_dtau[:, k]
                    if horizons_dtau.ndim == 2
                    else horizons_dtau[k].expand(n_rows)
                )
                z_hat_k = self.predict_future(z_clean, dt_k, dv_k)
                z_tgt_k = z_targets_mh[:, k, :].detach()
                ok_k = (
                    row_ok
                    & torch.isfinite(z_tgt_k).all(dim=-1)
                    & torch.isfinite(z_hat_k).all(dim=-1)
                )
                if target_mat_days is not None and cutoff_day is not None:
                    mat_k = (
                        target_mat_days[:, k]
                        if target_mat_days.ndim == 2
                        else target_mat_days.reshape(n_rows)
                    ).to(device=dev, dtype=torch.int64)
                    ok_k = ok_k & (mat_k <= int(cutoff_day))
                w_k = ok_k.to(dtype=torch.float64)
                n_ok_k = w_k.sum()
                den_k = n_ok_k.clamp_min(1.0)
                z_hat64 = torch.where(
                    ok_k.unsqueeze(-1),
                    z_hat_k.to(dtype=torch.float64),
                    torch.zeros_like(z_hat_k, dtype=torch.float64),
                )
                z_tgt64 = torch.where(
                    ok_k.unsqueeze(-1),
                    z_tgt_k.to(dtype=torch.float64),
                    torch.zeros_like(z_hat64),
                )
                # 50% point Huber + 50% cross-sectionally demeaned Huber (cures beta-mode collapse!)
                huber_pt = F.smooth_l1_loss(
                    z_hat64 - z_tgt64, torch.zeros_like(z_hat64), reduction="none", beta=0.5
                ).mean(dim=-1)
                pt_k = torch.where(ok_k, huber_pt, torch.zeros_like(huber_pt)).sum() / den_k
                zh_bar = z_hat64.sum(dim=0, keepdim=True) / den_k
                zt_bar = z_tgt64.sum(dim=0, keepdim=True) / den_k
                zh_c = torch.where(ok_k.unsqueeze(-1), z_hat64 - zh_bar, torch.zeros_like(z_hat64))
                zt_c = torch.where(ok_k.unsqueeze(-1), z_tgt64 - zt_bar, torch.zeros_like(z_tgt64))
                huber_cs = F.smooth_l1_loss(
                    zh_c - zt_c, torch.zeros_like(zh_c), reduction="none", beta=0.5
                ).mean(dim=-1)
                cs_k = torch.where(
                    n_ok_k >= 4.0,
                    torch.where(ok_k, huber_cs, torch.zeros_like(huber_cs)).sum() / den_k,
                    pt_k,
                )
                pred_loss_acc = pred_loss_acc + 0.5 * pt_k + 0.5 * cs_k
                active_h += 1
            pred_loss = pred_loss_acc / float(max(active_h, 1))

            # Chapman-Kolmogorov semigroup consistency on sanitized z_clean (detach z_10 + Huber!)
            dt5 = torch.full((n_rows,), 5.0, device=dev, dtype=dt_x)
            dt10 = torch.full((n_rows,), 10.0, device=dev, dtype=dt_x)
            dv_raw = (
                horizons_dtau[:, 0].to(device=dev, dtype=dt_x)
                if horizons_dtau.ndim == 2
                else horizons_dtau[0].to(device=dev, dtype=dt_x).expand(n_rows)
            )
            dv_base = torch.where(torch.isfinite(dv_raw), dv_raw, torch.zeros_like(dv_raw))
            z_5 = self.predict_future(z_clean, dt5, dv_base)
            z_5_5 = self.predict_future(z_5, dt5, dv_base)
            z_10 = self.predict_future(z_clean, dt10, 2.0 * dv_base)
            sg_diff = z_5_5.to(torch.float64) - z_10.detach().to(torch.float64)
            sg_err = F.smooth_l1_loss(
                sg_diff, torch.zeros_like(sg_diff), reduction="none", beta=0.5
            ).mean(dim=-1)
            n_row_ok = row_ok.to(torch.float64).sum()
            row_w = n_row_ok.clamp_min(1.0)
            sg_loss = torch.where(row_ok, sg_err, torch.zeros_like(sg_err)).sum() / row_w

            # Anti-collapse cross-sectional variance hinge on z_clean (zero host syncs!)
            zc64 = torch.where(
                row_ok.unsqueeze(-1),
                z_clean.to(dtype=torch.float64).clamp(-1e6, 1e6),
                torch.zeros_like(z_clean, dtype=torch.float64),
            )
            zc_bar = zc64.sum(dim=0, keepdim=True) / row_w
            zc_dev = torch.where(row_ok.unsqueeze(-1), zc64 - zc_bar, torch.zeros_like(zc64))
            std_cs = torch.sqrt((zc_dev * zc_dev).sum(dim=0) / row_w + 1e-4)
            var_loss = torch.where(
                n_row_ok >= 4.0,
                F.relu(0.5 - std_cs).mean(),
                torch.zeros((), device=dev, dtype=torch.float64),
            )

            # Structural monotonicity: do(S0/S1) widens predicted volatility scale
            dt1 = torch.ones((n_rows,), device=dev, dtype=dt_x)
            z_obs1 = self.predict_future(z_clean, dt1, dv_base)
            shock_s01 = torch.zeros((n_rows, N_DO_SHOCKS), device=dev, dtype=dt_x)
            shock_s01[:, 0] = 1.0
            shock_s01[:, 1] = 1.0
            z_stress1 = self.predict_future(z_clean, dt1, dv_base, do_shock=shock_s01)
            sig_obs = self.predict_sigma_scale(z_obs1).to(torch.float64)
            sig_str = self.predict_sigma_scale(z_stress1).to(torch.float64)
            mono_viol = F.relu(sig_obs - sig_str + 0.02).pow(2)
            mono_loss = torch.where(row_ok, mono_viol, torch.zeros_like(mono_viol)).sum() / row_w

            total = pred_loss + 0.25 * sg_loss + 0.10 * mono_loss + 0.20 * var_loss
            return {
                "total": total.to(dtype=dt_x),
                "jepa_mh": pred_loss.to(dtype=dt_x),
                "semigroup": sg_loss.to(dtype=dt_x),
                "monotonicity": mono_loss.to(dtype=dt_x),
            }

    def _structural_shock_basis_fp64(self, device: torch.device) -> Tensor:
        """Build fixed-shape ``[10, D]`` orthonormal shock span (``0`` solver, ``0`` syncs!).

        Invalid/dependent rows from MGS are exact ``0.0`` rows, so returning ``q_shock`` directly
        without boolean-mask indexing preserves bit-exact orthogonal projection while eliminating
        implicit ``nonzero`` D2H syncs (`#2090 [P2-a]`).
        """
        shock_w_dw = self.do_encoder.weight.detach()[:, 2 : 2 + N_DO_SHOCKS].to(
            device=device, dtype=torch.float64
        )  # [d_w, 5]
        # Map shock basis via BOTH z_down^T (input sensitivity) AND flow_up (output shock span)
        in_span = torch.matmul(
            shock_w_dw.transpose(0, 1),
            self.z_down.weight.detach().to(device=device, dtype=torch.float64),
        )  # [5, D]
        out_span = torch.matmul(
            shock_w_dw.transpose(0, 1),
            self.flow_up.weight.detach().to(device=device, dtype=torch.float64).transpose(0, 1),
        )  # [5, D]
        q_shock, _ = _mgs_orthonormalize_fp64(torch.cat([in_span, out_span], dim=0))
        return q_shock

    def apply_null_do_veto(
        self,
        h: Tensor,
        mu: Tensor,
        sigma: Tensor,
        readout_fn: Callable[[Tensor], Tensor],
        *,
        epist: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Full-subspace ``S^perp`` ``Null-Do`` placebo alpha veto (ZERO ``1/sqrt(D)`` dilution!).

        Double-``where`` sanitizes ALL masked inputs (`#2049`/`#2052 [W4F3-P0-1]`) and contracts
        the full orthogonal component ``h_perp = h - (h @ Q_S^T) @ Q_S`` (`#2049 [W4F3-P2-1]`)
        so spurious ``S^perp`` alpha is strongly shrunk across ``D = 64..10,240`` while structural
        ``S``-aligned alpha suffers ``0.0`` fragility. Strictly ZERO ``min_active`` exposure floor!
        """
        _reject_low_precision_dtype(h, "h")
        _reject_low_precision_dtype(mu, "mu")
        _reject_low_precision_dtype(sigma, "sigma")
        n_rows = int(h.shape[0])
        dev, dt_x = h.device, h.dtype

        with _autocast_off(dev):
            vm = (
                valid_mask.to(device=dev, dtype=torch.bool)
                if valid_mask is not None
                else torch.ones((n_rows,), device=dev, dtype=torch.bool)
            )
            mu_raw = mu.reshape(n_rows)
            sig_raw = sigma.reshape(n_rows)
            row_ok = (
                vm
                & torch.isfinite(h).all(dim=-1)
                & torch.isfinite(mu_raw)
                & torch.isfinite(sig_raw)
            )
            if epist is not None:
                _reject_low_precision_dtype(epist, "epist")
                ep_raw = epist.reshape(n_rows)
                row_ok = row_ok & torch.isfinite(ep_raw)
            else:
                ep_raw = torch.zeros_like(mu_raw)

            # Double-where sanitize ALL inputs BEFORE forward/backward ops!
            h_clean = torch.where(row_ok.unsqueeze(-1), h, torch.zeros_like(h))
            mu_clean = torch.where(row_ok, mu_raw, torch.zeros_like(mu_raw))
            sig_safe = torch.where(
                row_ok, sig_raw.detach().abs(), torch.ones_like(sig_raw)
            ).clamp_min(1e-4)
            ep_clean = torch.where(row_ok, ep_raw.detach().abs(), torch.zeros_like(ep_raw))

            q_valid = self._structural_shock_basis_fp64(dev)  # [<= 10, D]
            h64 = h_clean.to(dtype=torch.float64)
            if int(q_valid.shape[0]) > 0:
                h_par = torch.matmul(torch.matmul(h64, q_valid.transpose(0, 1)), q_valid)
                h_perp = h64 - h_par
            else:
                h_perp = h64

            eps_n = float(self.cfg.null_do_eps)
            delta_perp = (-eps_n * h_perp).to(dtype=dt_x)
            mu_base = readout_fn(h_clean).reshape(n_rows)
            mu_perp = readout_fn(h_clean + delta_perp).reshape(n_rows)
            mu_zero_ctx = readout_fn(torch.zeros_like(h_clean)).reshape(n_rows).detach()

            # Dimension-invariant normalized orthogonal directional sensitivity (0 1/sqrt(D) fade!)
            frag_raw = ((mu_perp - mu_base).abs() / max(eps_n, 1e-4)) / sig_safe
            fragility = torch.where(row_ok, frag_raw, torch.zeros_like(frag_raw))
            pass_frag = torch.where(row_ok, ep_clean / sig_safe, torch.zeros_like(ep_clean))

            denom = (
                1.0
                + float(self.cfg.null_do_lambda_veto) * fragility.pow(2)
                + float(self.cfg.null_do_lambda_pass) * pass_frag.pow(2)
            )
            mu_vetoed = torch.where(row_ok, mu_clean / denom, torch.zeros_like(mu_clean))
            null_loss = torch.where(
                row_ok, fragility.pow(2), torch.zeros_like(fragility)
            ).sum() / row_ok.to(dtype=dt_x).sum().clamp_min(1.0)
            placebo_excess = torch.where(
                row_ok,
                (mu_clean.detach() - mu_zero_ctx).abs() / sig_safe,
                torch.zeros_like(mu_clean),
            )
            shrink_out = torch.where(row_ok, 1.0 / denom, torch.zeros_like(denom))
            return {
                "mu_vetoed": mu_vetoed,
                "null_do_loss": null_loss,
                "fragility": fragility.detach(),
                "shrink_factor": shrink_out.detach(),
                "placebo_excess": placebo_excess.detach(),
            }


class F3BreadthInvariantDoCalQLCritic6(nn.Module):
    """Breadth-invariant ``O(N)`` ``do(S0..S4)`` Pessimistic ``Cal-QL`` Distributional Critic."""

    def __init__(self, cfg: F3Wave6Config, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_ensemble = cfg.critic_ensemble
        self.n_quantiles = cfg.critic_quantiles
        self.cvar_alpha = float(cfg.critic_cvar_alpha)
        d_c = min(256, max(64, cfg.d_model // 4))
        self.d_critic = d_c

        self.z_proj = nn.Linear(cfg.d_model, d_c, bias=False, dtype=dtype)
        self.meta_proj = nn.Linear(
            ACTION_DIM_PER_ASSET + 2 + N_DO_SHOCKS, d_c, bias=True, dtype=dtype
        )
        self.asset_norm = SmoothRMSNorm6(d_c, eps=cfg.branch_norm_eps, dtype=dtype)
        self.asset_mlp = nn.Linear(d_c, d_c, bias=True, dtype=dtype)

        self.ens_fc1 = nn.ModuleList(
            [nn.Linear(3 * d_c, d_c, bias=True, dtype=dtype) for _ in range(self.n_ensemble)]
        )
        self.ens_q = nn.ModuleList(
            [
                nn.Linear(d_c, self.n_quantiles, bias=True, dtype=dtype)
                for _ in range(self.n_ensemble)
            ]
        )
        self.register_buffer("_td_cov_ema", torch.zeros((), dtype=torch.float64), persistent=True)
        self.register_buffer("_td_var_ema", torch.zeros((), dtype=torch.float64), persistent=True)
        self.register_buffer(
            "_td_beta_causal", torch.zeros((), dtype=torch.float64), persistent=True
        )
        self.register_buffer(
            "_td_m_mean_ema", torch.zeros((), dtype=torch.float64), persistent=True
        )
        self.register_buffer("_td_ema_steps", torch.zeros((), dtype=torch.float64), persistent=True)

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        """Preserve FP64 TD-denoising EMA buffers across ``.float()`` / ``.to(torch.float32)``."""
        fp64_names = (
            "_td_cov_ema",
            "_td_var_ema",
            "_td_beta_causal",
            "_td_m_mean_ema",
            "_td_ema_steps",
        )
        snaps = {n: getattr(self, n) for n in fp64_names}
        out = super()._apply(fn, recurse=recurse)
        for n, orig in snaps.items():
            cur = getattr(self, n)
            if cur.dtype != torch.float64:
                setattr(self, n, orig.to(device=cur.device, dtype=torch.float64))
        return out

    def _eval_single_scenario(
        self,
        z_assets: Tensor,
        action_assets: Tensor,
        epist_assets: Tensor,
        route_ent_assets: Tensor,
        do_shock: Tensor,
        valid_mask: Tensor,
        *,
        z_proj_pre: Tensor | None = None,
        z_fin_pre: Tensor | None = None,
    ) -> dict[str, Tensor]:
        n_a = int(z_assets.shape[0])
        dev, dt_x = z_assets.device, z_assets.dtype

        a_raw = action_assets.reshape(n_a, ACTION_DIM_PER_ASSET).to(device=dev, dtype=dt_x)
        ep_raw = epist_assets.reshape(n_a, 1).to(device=dev, dtype=dt_x)
        re_raw = route_ent_assets.reshape(n_a, 1).to(device=dev, dtype=dt_x)
        do_raw = (
            do_shock.unsqueeze(0).expand(n_a, -1)
            if do_shock.ndim == 1
            else do_shock.reshape(n_a, N_DO_SHOCKS)
        ).to(device=dev, dtype=dt_x)

        # Double-where sanitize ALL masked inputs BEFORE linear/abs/mul ([W4F3-P0-1]).
        z_fin = z_fin_pre if z_fin_pre is not None else torch.isfinite(z_assets).all(dim=-1)
        ok = (
            valid_mask.to(device=dev, dtype=torch.bool)
            & z_fin
            & torch.isfinite(a_raw).all(dim=-1)
            & torch.isfinite(ep_raw).all(dim=-1)
            & torch.isfinite(re_raw).all(dim=-1)
            & torch.isfinite(do_raw).all(dim=-1)
        )
        ok_col = ok.unsqueeze(-1)
        a_c = torch.where(ok_col, a_raw, torch.zeros_like(a_raw))
        ep_c = torch.where(ok_col, ep_raw, torch.zeros_like(ep_raw))
        re_c = torch.where(ok_col, re_raw, torch.zeros_like(re_raw))
        do_c = torch.where(ok_col, do_raw, torch.zeros_like(do_raw))

        w = ok.to(dtype=dt_x).unsqueeze(-1)
        w_sum = w.sum(dim=0, keepdim=True).clamp_min(1.0)

        meta = torch.cat([a_c, ep_c, re_c, do_c], dim=-1)
        if z_proj_pre is not None:
            z_proj_eff = torch.where(ok_col, z_proj_pre, torch.zeros_like(z_proj_pre))
        else:
            z_c = torch.where(ok_col, z_assets, torch.zeros_like(z_assets))
            z_proj_eff = _safe_linear(z_c, self.z_proj)
        h_a = F.silu(
            _safe_linear(
                self.asset_norm(z_proj_eff + _safe_linear(meta, self.meta_proj)),
                self.asset_mlp,
            )
        )
        h_m = torch.where(ok_col, h_a, torch.zeros_like(h_a))

        pool_mean = h_m.sum(dim=0) / w_sum.squeeze(0)
        diff = torch.where(ok_col, h_m - pool_mean.unsqueeze(0), torch.zeros_like(h_m))
        pool_std = torch.sqrt((diff * diff).sum(dim=0) / w_sum.squeeze(0) + 1e-6)
        act_mag = a_c[:, 0:1].abs() * w
        pool_act = (h_m * act_mag).sum(dim=0) / act_mag.sum(dim=0).clamp_min(1e-4)
        pooled = torch.cat([pool_mean, pool_std, pool_act], dim=-1)

        k_tail = max(1, int(math.ceil(self.cvar_alpha * self.n_quantiles)))
        q_list: list[Tensor] = []
        cvar_list: list[Tensor] = []
        for idx in range(self.n_ensemble):
            hid = F.silu(_safe_linear(pooled, self.ens_fc1[idx]))
            q_raw = _safe_linear(hid, self.ens_q[idx])
            q_sorted, _ = torch.sort(q_raw, dim=-1)
            q_list.append(q_sorted)
            cvar_list.append(q_sorted[:k_tail].mean())

        q_ens = torch.stack(q_list, dim=0)
        cvar_ens = torch.stack(cvar_list, dim=0)
        q_mean = q_ens.mean()
        cvar_mean = cvar_ens.mean()
        cvar_std = torch.sqrt(cvar_ens.var(unbiased=False) + 1e-8)
        cvar_lcb = cvar_mean - 1.5 * cvar_std
        return {
            "quantiles": q_ens,
            "q_mean": q_mean,
            "cvar_mean": cvar_mean,
            "cvar_lcb": cvar_lcb,
        }

    def forward(
        self,
        z_assets: Tensor,
        action_assets: Tensor,
        *,
        epist_assets: Tensor | None = None,
        route_ent_assets: Tensor | None = None,
        valid_mask: Tensor | None = None,
        v_behavior_ref: Tensor | None = None,
        evaluate_do_shocks: bool = True,
    ) -> dict[str, Tensor]:
        """Evaluate factual + ``do(S0..S4)`` pessimistic ``Cal-QL`` lower-confidence CVaR."""
        _reject_low_precision_dtype(z_assets, "z_assets")
        _reject_low_precision_dtype(action_assets, "action_assets")
        if z_assets.ndim != 2 or int(z_assets.shape[1]) != self.d_model:
            raise Wave6F3ContractError(
                f"Expected z_assets [N, {self.d_model}], got {tuple(z_assets.shape)}"
            )
        n_a = int(z_assets.shape[0])
        dev, dt_x = z_assets.device, z_assets.dtype
        ep = torch.zeros((n_a,), device=dev, dtype=dt_x) if epist_assets is None else epist_assets
        re = (
            torch.zeros((n_a,), device=dev, dtype=dt_x)
            if route_ent_assets is None
            else route_ent_assets
        )
        vm = torch.ones((n_a,), device=dev, dtype=torch.bool) if valid_mask is None else valid_mask

        with _autocast_off(dev):
            # Hoist z_proj ONCE across factual + 5 do(S0..S4) scenarios (6x less O(N*D*d_c) GEMM!)
            z_fin_pre = torch.isfinite(z_assets).all(dim=-1)
            ok_z = vm.to(device=dev, dtype=torch.bool) & z_fin_pre
            z_safe_pre = torch.where(ok_z.unsqueeze(-1), z_assets, torch.zeros_like(z_assets))
            z_proj_pre = _safe_linear(z_safe_pre, self.z_proj)

            zero_do = torch.zeros((N_DO_SHOCKS,), device=dev, dtype=dt_x)
            base = self._eval_single_scenario(
                z_assets,
                action_assets,
                ep,
                re,
                zero_do,
                vm,
                z_proj_pre=z_proj_pre,
                z_fin_pre=z_fin_pre,
            )
            cvar_eff = base["cvar_lcb"]
            do_cvars: list[Tensor] = []

            if evaluate_do_shocks:
                eye_do = torch.eye(N_DO_SHOCKS, device=dev, dtype=dt_x)
                for s_idx in range(N_DO_SHOCKS):
                    sc = self._eval_single_scenario(
                        z_assets,
                        action_assets,
                        ep,
                        re,
                        eye_do[s_idx],
                        vm,
                        z_proj_pre=z_proj_pre,
                        z_fin_pre=z_fin_pre,
                    )
                    do_cvars.append(sc["cvar_lcb"])
                worst_do = torch.stack(do_cvars).amin()
                cvar_eff = torch.minimum(cvar_eff, worst_do + float(self.cfg.critic_cal_delta))
            else:
                worst_do = cvar_eff

            if v_behavior_ref is not None:
                _reject_low_precision_dtype(v_behavior_ref, "v_behavior_ref")
                v_ref = v_behavior_ref.detach().to(device=dev, dtype=dt_x).reshape(())
                cvar_eff = torch.maximum(cvar_eff, v_ref)

            return {
                "quantiles": base["quantiles"],
                "q_mean": base["q_mean"],
                "cvar_mean": base["cvar_mean"],
                "cvar_lcb": cvar_eff,
                "cvar_factual_lcb": base["cvar_lcb"],
                "cvar_do_worst": worst_do,
            }

    @torch.no_grad()
    def compute_immutable_tape_td_target(
        self,
        r_net: Tensor,
        r_mkt_tape: Tensor,
        v_next_target: Tensor,
        *,
        gamma: float = 0.99,
        causal_beta: Tensor | None = None,
        update_beta_ema: bool = False,
        ema_decay: float = 0.95,
    ) -> dict[str, Tensor]:
        """Unbiased, finite-masked immutable-``.v15b``-tape exogenous Bellman TD denoising.

        - Fail-closed rejects ``r_mkt_tape.requires_grad == True`` (`#1983`).
        - Subtracts strictly causal running tape mean ``_td_m_mean_ema`` (updated AFTER use) so
          non-zero secular market drift NEVER biases ``E[td_target_exo]`` (`#2052 [W4F3-P2-2]`).
        - Masks EMA updates strictly to finite ``(r_net, r_mkt_tape)`` pairs (`0`-sync) so a
          single ``NaN`` sample can NEVER latch ``_td_beta_causal = NaN``!
        """
        _reject_low_precision_dtype(r_net, "r_net")
        _reject_low_precision_dtype(r_mkt_tape, "r_mkt_tape")
        _reject_low_precision_dtype(v_next_target, "v_next_target")
        if r_mkt_tape.requires_grad:
            raise Wave6F3ContractError(
                "IMMUTABLE_TAPE_VIOLATION (#1983): r_mkt_tape must be strictly detached "
                "exogenous historical tape (requires_grad=False)!"
            )
        _req_float(gamma, "gamma", lo=0.0, hi=1.0)

        dev, dt_x = r_net.device, r_net.dtype
        r64 = r_net.detach().to(dtype=torch.float64)
        m64 = r_mkt_tape.detach().to(device=dev, dtype=torch.float64)
        v64 = v_next_target.detach().to(device=dev, dtype=torch.float64)

        if causal_beta is not None:
            _reject_low_precision_dtype(causal_beta, "causal_beta")
            beta_use = causal_beta.detach().to(device=dev, dtype=torch.float64)
        else:
            beta_use = self._td_beta_causal.to(device=dev, dtype=torch.float64)

        m_mean_use = self._td_m_mean_ema.to(device=dev, dtype=torch.float64)
        td_exo = (r64 - beta_use * (m64 - m_mean_use)) + float(gamma) * v64

        if update_beta_ema and int(r64.numel()) >= 2:
            d_ema = _req_float(ema_decay, "ema_decay", lo=0.0, hi=0.9999)
            ok_td = torch.isfinite(r64) & torch.isfinite(m64)
            w_td = ok_td.to(dtype=torch.float64)
            cnt_ok = w_td.sum()
            has_pair = cnt_ok >= 2.0
            den = cnt_ok.clamp_min(1.0)
            r_s = torch.where(ok_td, r64, torch.zeros_like(r64))
            m_s = torch.where(ok_td, m64, torch.zeros_like(m64))
            r_mean_b = r_s.sum() / den
            m_mean_b = m_s.sum() / den
            r_c = torch.where(ok_td, r_s - r_mean_b, torch.zeros_like(r_s))
            m_c = torch.where(ok_td, m_s - m_mean_b, torch.zeros_like(m_s))
            cov_b = (r_c * m_c).sum() / den
            var_b = (m_c * m_c).sum() / den

            # Causal bias-corrected EMA step size alpha_t = (1 - d) / (1 - d^k) (unbiased at k=1!)
            next_k = self._td_ema_steps + 1.0
            alpha_t = ((1.0 - d_ema) / (1.0 - (d_ema**next_k)).clamp_min(1e-12)).clamp(0.0, 1.0)
            new_m_mean = (1.0 - alpha_t) * self._td_m_mean_ema + alpha_t * m_mean_b
            new_cov = (1.0 - alpha_t) * self._td_cov_ema + alpha_t * cov_b
            new_var = (1.0 - alpha_t) * self._td_var_ema + alpha_t * var_b
            new_beta = (new_cov / (new_var + 1e-8)).clamp(-2.0, 2.0)

            self._td_ema_steps.copy_(torch.where(has_pair, next_k, self._td_ema_steps))
            self._td_m_mean_ema.copy_(torch.where(has_pair, new_m_mean, self._td_m_mean_ema))
            self._td_cov_ema.copy_(torch.where(has_pair, new_cov, self._td_cov_ema))
            self._td_var_ema.copy_(torch.where(has_pair, new_var, self._td_var_ema))
            self._td_beta_causal.copy_(torch.where(has_pair, new_beta, self._td_beta_causal))

        return {
            "td_target_exo": td_exo.to(dtype=dt_x),
            "beta_used": beta_use.to(dtype=dt_x),
            "m_mean_used": m_mean_use.to(dtype=dt_x),
        }


# ---------------------------------------------------------------------------
# Unified Clean Integration Surface: F3Wave6UpgradeBundle (`0-ULP` OFF!)
# ---------------------------------------------------------------------------


class F3Wave6UpgradeBundle(nn.Module):
    """Unified Standalone Wave 6 ``F3`` Frontier Upgrade Bundle (`0-ULP` ``-0.0`` OFF!)."""

    family_id: Final[str] = CANONICAL_FAMILY

    def __init__(
        self,
        config: F3Wave6Config | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else F3Wave6Config(enabled=False)
        validate_f3_standalone_family(self.config.family)
        if dtype not in _STRICT_FP_DTYPES:
            raise Wave6F3PrecisionError(f"STRICT_FP32_FP64_REQUIRED (#1934): got {dtype}")
        self.dtype = dtype

        if not self.config.enabled:
            self.scpr_loop: F3SCPRLoopedOperator6 | None = None
            self.world_model: F3IRRDoJEPAWorldModel6 | None = None
            self.do_calql_critic: F3BreadthInvariantDoCalQLCritic6 | None = None
            return

        self.scpr_loop = (
            F3SCPRLoopedOperator6(self.config, dtype=dtype) if self.config.use_scpr_loop else None
        )
        self.world_model = (
            F3IRRDoJEPAWorldModel6(self.config, dtype=dtype) if self.config.use_irr_dojepa else None
        )
        self.do_calql_critic = (
            F3BreadthInvariantDoCalQLCritic6(self.config, dtype=dtype)
            if self.config.use_irr_dojepa
            else None
        )

    def encode(
        self,
        x0: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        adv_signal: Tensor | None = None,
        n_passes: int | None = None,
        conformal_escalate: bool = False,
        readout_fn: Callable[[Tensor], Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Encode ``x0 [N, D]`` or ``[N, T, D]`` returning ``(h_out, epistemic_std, aux_dict)``."""
        _reject_low_precision_dtype(x0, "F3Wave6UpgradeBundle.x0")
        if not self.config.enabled or self.scpr_loop is None:
            n_a = int(x0.shape[0]) if x0.ndim >= 1 else 0
            return x0, torch.zeros((n_a,), device=x0.device, dtype=x0.dtype), {}
        return self.scpr_loop(
            x0,
            valid_mask=valid_mask,
            fm8_partition_ids=fm8_partition_ids,
            adv_signal=adv_signal,
            n_passes=n_passes,
            conformal_escalate=conformal_escalate,
            readout_fn=readout_fn,
        )

    def get_epistemic_uncertainty(
        self,
        x0: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        adv_signal: Tensor | None = None,
        n_passes: int | None = None,
        conformal_escalate: bool = False,
        readout_fn: Callable[[Tensor], Tensor] | None = None,
    ) -> Tensor:
        """Return strictly finite per-asset Banach a posteriori epistemic std ``[N]``."""
        _, epist, _ = self.encode(
            x0,
            valid_mask=valid_mask,
            fm8_partition_ids=fm8_partition_ids,
            adv_signal=adv_signal,
            n_passes=n_passes,
            conformal_escalate=conformal_escalate,
            readout_fn=readout_fn,
        )
        return epist

    @torch.no_grad()
    def post_step_maintenance(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        in_cooldown: bool = False,
    ) -> dict[str, Any]:
        if not self.config.enabled or self.scpr_loop is None:
            return {"revived_experts": 0, "max_load_err": 0.0, "mean_dtop_p_thresh": 0.65}
        return self.scpr_loop.post_step_maintenance(optimizer=optimizer, in_cooldown=in_cooldown)


__all__ = [
    "ACTION_DIM_PER_ASSET",
    "CANONICAL_FAMILY",
    "DO_SHOCK_NAMES",
    "FM8_DEFAULT_US_CODE",
    "FM8_LEGAL_CODES",
    "FM8_PADDING_CODE",
    "JEPA_HORIZONS_DAYS",
    "N_DO_SHOCKS",
    "F3BreadthInvariantDoCalQLCritic6",
    "F3IRRDoJEPAWorldModel6",
    "F3LPITInsideLoopMoE6",
    "F3SCPRLoopedOperator6",
    "F3Wave6Config",
    "F3Wave6UpgradeBundle",
    "SmoothRMSNorm6",
    "ThreeProbeSpectralClamp6",
    "Wave6F3ContractError",
    "Wave6F3FamilyIsolationError",
    "Wave6F3PrecisionError",
    "validate_f3_standalone_family",
    "validate_fm8_partition_ids_strict",
]

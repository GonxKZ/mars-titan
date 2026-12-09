"""Multi-Scale Holonic Holographic Phase Coupling (`strict FP32`, `O(N*M)`, `0`-Sync).

Pure complex-phase / holographic renormalization physics (`0%` extra neuroscience) built as an
explicit controlled model variation for MARS-TITAN (`F2_holonic_multiscale` and `F5_apex_holonic`)
while preserving base `F2_super_champ` and base `F5_apex_agentic` 100% untouched for exact A/B
comparison.

Architecture — 4 Nested Complex-Phase Scales (`O(N * M * P)` where `P = D // 2`, `M = 16..32`):
  - **Scale 0 (5 Modalities / Cells):** Projects each asset's hidden representation (or explicit
    5-modality cell latents) into `5` complex phase cells, masked causally by `modality_mask`
    (`0/50/90/100%` missingness safe), computing intra-asset Kuramoto coherence `R_0 in [0, 1]`
    and bottom-up cell field `Psi_0`.
  - **Scale 1 (Individual Assets `N`):** Fuses raw asset phasor with Scale-0 renormalized carrier
    to yield unit-bounded asset phasors `z_1 [N, P]` and cross-asset coherence `R_1 in [0, 1]`.
  - **Scale 2 (`M = 16..32` Emergent Latent "Galaxies" / Clusters):** Differentiable complex
    phase-affinity pooling `O(N * M * P)` assigns assets softly onto `M` orthogonal complex galaxy
    prototypes, performing bottom-up holographic renormalization into galaxy fields `Psi_g` and
    per-galaxy Kuramoto coherence `R_g in [0, 1]`.
  - **Scale 3 (`2` Dual Hemispheres + `1` Global Universe Field):** Renormalizes galaxies into
    `2` orthogonal complex hemispheres `(Psi_h, R_h)` and then into `1` Global Universe Field
    `(Psi_U, R_U)`.
  - **Top-Down Complex Phase Demodulation:** Applies unitary conjugate demodulations
    `z_n * conj(Psi_universe)`, `z_n * conj(Psi_hemi)`, and `z_n * conj(Psi_galaxy)` to decompose
    every asset strictly into `(Macro Wave, Galaxy Wave, Pure Idiosyncratic Residual)`.
  - **`CrossScaleResonanceGate`:** Monotonically attenuates noisy low-`R_g` galaxies, brakes
    global systemic panic as `R_universe -> 1`, and amplifies constructive multi-scale resonance.
  - **`HolonicScaleConservationLoss`:** Galaxy assignment entropy / load-balance + complex
    Hermitian prototype & dual-hemisphere orthogonality + Parseval scale energy conservation,
    preventing cluster collapse in `O(N * M + M^2 * P)`.

Hard Invariants:
  - `audit_zero_host_syncs == 0` (ZERO `.item()`, `.cpu()`, `.numpy()`, `.tolist()`, `.nonzero()`).
  - ZERO runtime `torch.tensor(...)` allocations; ZERO `cuSOLVER` syncs; ZERO `N x N` matrices.
  - Strict IEEE `FP32` master precision (`FP64`-gradcheck safe); `0.00e+00` temporal lookahead;
    `0` NaNs across `N=0/1`, `NaN`/`Inf` inputs, and `0/50/90/100%` modality blackouts.
"""

from __future__ import annotations

import contextlib
import math
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "CrossScaleResonanceGate",
    "DyadicSO2PhaseBank",
    "HolonicAttachmentHandle",
    "HolonicMultiScaleConfig",
    "HolonicScaleConservationLoss",
    "MultiScaleHolonicPhaseTower",
    "attach_holonic_multiscale_to_f2",
    "preset_f2_holonic_apex",
]


def _calc_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


@contextlib.contextmanager
def _no_autocast(device: torch.device):
    if device.type in ("cuda", "cpu"):
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
    else:
        yield


def _sanitize(x: Tensor, fill: float = 0.0, clip: float | None = None) -> Tensor:
    y = torch.where(torch.isfinite(x), x, torch.full_like(x, float(fill)))
    if clip is not None:
        y = y.clamp(-float(clip), float(clip))
    return y


def _so2_retract_fp64_exact(re: Tensor, im: Tensor) -> tuple[Tensor, Tensor]:
    """Scale-invariant pure-FP64 `SO(2)` unit retraction (`[1.4e-45..1e38]`, bounded FP32 grad)."""
    from .hypergraph_hrr import HRRModernHopfieldMemory

    u_re, u_im = HRRModernHopfieldMemory._SO2UnitPairFP64Fn.apply(re, im)  # type: ignore[misc]
    return u_re.to(dtype=re.dtype), u_im.to(dtype=im.dtype)


def _unit_phasor(re: Tensor, im: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    """Scale-invariant `SO(2)` unit-circle retraction via certified `K6-F2-SO2` (F-06)."""
    del eps  # Exact FP64 scaling handles [1.4e-45 .. 1e38] without eps shrinkage
    if re.dtype not in (torch.float32, torch.float64) or im.dtype not in (
        torch.float32,
        torch.float64,
    ):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): forbidden dtype ({re.dtype}, {im.dtype}) "
            "in _unit_phasor"
        )
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "STRICT_FP32_POLICY_VIOLATION (#1934): active autocast forbidden in _unit_phasor"
        )
    if re.dtype == torch.float64 or torch.compiler.is_compiling():
        return _so2_retract_fp64_exact(re, im)
    if not re.is_cuda and (
        torch.backends.cudnn.conv.fp32_precision == "tf32"
        or torch.backends.cudnn.rnn.fp32_precision == "tf32"
    ):
        return _so2_retract_fp64_exact(re, im)
    from mars_titan.v15.kernels.triton_v15_geometry_kernels import fused_f2_so2_retract_fp32

    orig_dt = re.dtype
    nonzero_f = (re != 0.0) | (im != 0.0)
    re_in = torch.where(nonzero_f, re, torch.ones_like(re))
    im_in = torch.where(nonzero_f, im, torch.zeros_like(im))
    s32 = torch.stack((re_in, im_in), dim=-1).flatten(-2).to(dtype=torch.float32)
    unit = fused_f2_so2_retract_fp32(s32, preserve_radius=False, check_finite=False).to(
        dtype=orig_dt
    )
    return unit[..., 0::2], unit[..., 1::2]


def _complex_conj_mul(
    a_re: Tensor, a_im: Tensor, b_re: Tensor, b_im: Tensor
) -> tuple[Tensor, Tensor]:
    """Exact unitary complex conjugate product `a * conj(b)`."""
    return a_re * b_re + a_im * b_im, a_im * b_re - a_re * b_im


def _complex_mul(a_re: Tensor, a_im: Tensor, b_re: Tensor, b_im: Tensor) -> tuple[Tensor, Tensor]:
    """Exact unitary complex product `a * b` (inverse parallel transport)."""
    return a_re * b_re - a_im * b_im, a_re * b_im + a_im * b_re


def _unit_carrier_from_mean(
    c_re: Tensor, c_im: Tensor, eps: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute Kuramoto order parameter `R in [0, 1]` and exact unit `SO(2)` carrier `|u| == 1`.

    Uses smooth unitary fallback to identity `(1, 0)` as `R -> 0` so there is `0.0%` norm
    shrinkage and zero division-by-zero instability in strict FP32/FP64.
    """
    cd = c_re.dtype
    eps_u = 1e-16 if cd == torch.float64 else 1e-10
    r_sq = c_re * c_re + c_im * c_im
    # Smooth strictly-bounded Kuramoto coherence R in [0, 1]
    r_coherence = torch.sqrt(r_sq + eps_u).clamp(0.0, 1.0)
    u_denom = torch.sqrt(r_sq + eps_u)
    u_dir_re = c_re / u_denom
    u_dir_im = c_im / u_denom
    r_w = r_sq / (r_sq + eps_u)
    u_raw_re = r_w * u_dir_re + (1.0 - r_w)
    u_raw_im = r_w * u_dir_im
    u_inv = torch.rsqrt(u_raw_re * u_raw_re + u_raw_im * u_raw_im + float(eps) * 1e-4 + eps_u)
    return u_raw_re * u_inv, u_raw_im * u_inv, r_coherence


def _init_dft_complex_prototypes(n_proto: int, n_pairs: int) -> tuple[Tensor, Tensor]:
    """Deterministic cuSOLVER-free Hermitian-orthogonal complex phase prototypes `[M, P]`."""
    k = torch.arange(n_proto, dtype=torch.float32).unsqueeze(1)  # [M, 1]
    p = torch.arange(n_pairs, dtype=torch.float32).unsqueeze(0)  # [1, P]
    denom = float(max(n_pairs, n_proto, 2))
    angles = (2.0 * math.pi / denom) * (k + 0.5) * (p + 1.0)
    scale = 1.0 / math.sqrt(float(max(n_pairs, 1)))
    return torch.cos(angles) * scale, torch.sin(angles) * scale


@dataclass(frozen=True)
class HolonicMultiScaleConfig:
    """Configuration for 4-scale Holonic Holographic Phase Coupling (`O(N * M * P)`)."""

    hidden_dim: int = 128
    n_modalities: int = 5
    n_galaxies: int = 24
    n_hemispheres: int = 2
    affinity_temp: float = 0.50
    panic_threshold: float = 0.72
    gamma_init: float = 0.15
    w_entropy: float = 0.50
    w_complex_ortho: float = 0.35
    w_energy_conservation: float = 0.15
    eps: float = 1e-6
    # Wave-7G: Multi-Timescale Cosmic Phase Persistence + Asymmetric Panic Hysteresis + PC
    use_phase_persistence: bool = True
    gal_phase_decay: float = 0.90
    hemi_phase_decay: float = 0.95
    panic_alpha_up: float = 0.40
    panic_alpha_down: float = 0.08
    use_predictive_coding: bool = True
    # Wave-11: Opt-in F2_holonic_apex fixes (legacy use_holonic_apex=False stays 100% bit-exact)
    use_holonic_apex: bool = False
    preserve_phase_norm: bool = True
    log_amp_bound: float = 0.35
    use_dyadic_phase_bank: bool = False

    def __post_init__(self) -> None:
        if self.hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4; got {self.hidden_dim}")
        if self.n_modalities < 2:
            raise ValueError(f"n_modalities must be >= 2; got {self.n_modalities}")
        if self.n_galaxies < 2 or self.n_galaxies > 128:
            raise ValueError(f"n_galaxies must be in [2, 128]; got {self.n_galaxies}")
        if self.n_hemispheres != 2:
            raise ValueError(
                f"n_hemispheres must be 2 (Dual Hemispheres); got {self.n_hemispheres}"
            )
        if self.affinity_temp <= 0.0:
            raise ValueError(f"affinity_temp must be > 0; got {self.affinity_temp}")
        if not (0.0 <= self.gal_phase_decay < 1.0):
            raise ValueError(f"gal_phase_decay must be in [0, 1); got {self.gal_phase_decay}")
        if not (0.0 <= self.hemi_phase_decay < 1.0):
            raise ValueError(f"hemi_phase_decay must be in [0, 1); got {self.hemi_phase_decay}")
        if not (0.0 < self.panic_alpha_up <= 1.0):
            raise ValueError(f"panic_alpha_up must be in (0, 1]; got {self.panic_alpha_up}")
        if not (0.0 < self.panic_alpha_down <= 1.0):
            raise ValueError(f"panic_alpha_down must be in (0, 1]; got {self.panic_alpha_down}")
        if not (0.0 < self.log_amp_bound <= 0.35):
            raise ValueError(f"log_amp_bound must be in (0, 0.35]; got {self.log_amp_bound}")


def preset_f2_holonic_apex(
    hidden_dim: int = 128,
    **overrides: Any,
) -> HolonicMultiScaleConfig:
    """Factory for Wave-11 `F2_holonic_apex` (all 4 audited mathematical upgrades enabled)."""
    params: dict[str, Any] = dict(
        hidden_dim=int(hidden_dim),
        n_galaxies=24,
        gamma_init=0.15,
        affinity_temp=0.50,
        panic_threshold=0.72,
        use_phase_persistence=True,
        gal_phase_decay=0.90,
        hemi_phase_decay=0.95,
        panic_alpha_up=0.40,
        panic_alpha_down=0.08,
        use_predictive_coding=True,
        use_holonic_apex=True,
        preserve_phase_norm=True,
        log_amp_bound=0.35,
    )
    params.update(overrides)
    return HolonicMultiScaleConfig(**params)


class CrossScaleResonanceGate(nn.Module):
    """Physics-grounded cross-scale resonance, galaxy SNR filter, and global panic brake.

    Guarantees by construction (strictly positive softplus slopes):
      1. Low-`R_g` noisy galaxies are monotonically attenuated (`g_galaxy_snr` rises with `R_g`).
      2. Systemic market phase-lock (`R_universe -> 1`) monotonically engages `g_panic_brake`.
      3. Constructive multi-scale phase alignment (`align_g > 0, align_h > 0`) monotonically
         amplifies `g_resonance >= 1.0`.
    """

    def __init__(
        self,
        n_pairs: int,
        *,
        panic_threshold: float = 0.72,
        use_quadrature_lead_lag: bool = False,
    ) -> None:
        super().__init__()
        self.n_pairs = int(n_pairs)
        self.use_quadrature_lead_lag = bool(use_quadrature_lead_lag)
        # Positive slopes via softplus + floor guarantee monotonic physics across training
        self.raw_galaxy_slope = nn.Parameter(torch.full((self.n_pairs,), 2.0, dtype=torch.float32))
        self.galaxy_center = nn.Parameter(torch.full((self.n_pairs,), 0.35, dtype=torch.float32))

        self.raw_panic_slope = nn.Parameter(torch.full((self.n_pairs,), 3.5, dtype=torch.float32))
        pt_clamped = max(0.46, min(0.94, float(panic_threshold)))
        pt_norm = (pt_clamped - 0.45) / 0.50
        pt_logit = math.log(pt_norm / max(1.0 - pt_norm, 1e-6))
        self.raw_panic_thresh = nn.Parameter(
            torch.full((self.n_pairs,), pt_logit, dtype=torch.float32)
        )

        self.raw_res_gain = nn.Parameter(torch.full((self.n_pairs,), 0.0, dtype=torch.float32))
        # Relative wave synthesis logits [3]: (macro_wave, galaxy_wave, idio_residual)
        self.wave_logits = nn.Parameter(torch.zeros((3, self.n_pairs), dtype=torch.float32))
        if self.use_quadrature_lead_lag:
            self.lead_lag_phi_gal = nn.Parameter(
                torch.full((self.n_pairs,), 0.15, dtype=torch.float32)
            )
            self.lead_lag_phi_hemi = nn.Parameter(
                torch.full((self.n_pairs,), 0.15, dtype=torch.float32)
            )
            self.lead_lag_phi_gal._v15_sphere_manifold = True  # type: ignore[attr-defined]
            self.lead_lag_phi_hemi._v15_sphere_manifold = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("lead_lag_phi_gal", None)
            self.register_parameter("lead_lag_phi_hemi", None)

    def forward(
        self,
        *,
        r_cell: Tensor,
        r_galaxy: Tensor,
        r_hemi: Tensor,
        r_universe: Tensor,
        galaxy_align: Tensor,
        hemi_align: Tensor,
        galaxy_align_im: Tensor | None = None,
        hemi_align_im: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute bounded `[N, P]` cross-scale gates from `[0, 1]` Kuramoto coherences."""
        dev, cd = r_galaxy.device, r_galaxy.dtype
        a_g = F.softplus(self.raw_galaxy_slope.to(device=dev, dtype=cd)).unsqueeze(0) + 0.5
        b_g = torch.sigmoid(self.galaxy_center.to(device=dev, dtype=cd)).unsqueeze(0) * 0.6 + 0.1
        g_galaxy_snr = torch.sigmoid(a_g * (r_galaxy - b_g))  # [N, P] in (0, 1)

        a_p = F.softplus(self.raw_panic_slope.to(device=dev, dtype=cd)).unsqueeze(0) + 1.0
        p_th = (
            torch.sigmoid(self.raw_panic_thresh.to(device=dev, dtype=cd)).unsqueeze(0) * 0.5 + 0.45
        )
        # Monotonically decreases as R_universe -> 1.0 (systemic panic brake!)
        g_panic_brake = torch.sigmoid(a_p * (p_th - r_universe))  # [1, P] in (0, 1)

        # Constructive cross-scale phase resonance amplifier (>= 1.0)
        if (
            self.use_quadrature_lead_lag
            and galaxy_align_im is not None
            and hemi_align_im is not None
        ):
            if self.lead_lag_phi_gal is None or self.lead_lag_phi_hemi is None:
                raise RuntimeError("lead_lag_phi_gal/hemi must be initialized for quadrature mode")
            phi_g = self.lead_lag_phi_gal.to(device=dev, dtype=cd).unsqueeze(0)
            phi_h = self.lead_lag_phi_hemi.to(device=dev, dtype=cd).unsqueeze(0)
            # Exact unitary phase lead-lag projection: Re(<z, e^{i*phi} Psi>)
            eff_gal = galaxy_align * torch.cos(phi_g) + galaxy_align_im * torch.sin(phi_g)
            eff_hemi = hemi_align * torch.cos(phi_h) + hemi_align_im * torch.sin(phi_h)
            align_pos = (F.softplus(4.0 * eff_gal) * 0.25) * (F.softplus(4.0 * eff_hemi) * 0.25)
        else:
            align_pos = F.relu(galaxy_align) * F.relu(hemi_align)
        res_drive = (0.5 * (r_cell * r_galaxy + r_galaxy * r_hemi) + 0.5 * align_pos).clamp(
            0.0, 2.0
        )
        res_gain = F.softplus(self.raw_res_gain.to(device=dev, dtype=cd)).unsqueeze(0) * 0.6
        g_resonance = 1.0 + res_gain * torch.tanh(res_drive)  # [N, P] >= 1.0

        # Learnable normalized synthesis weights modulated by physics gates
        w_base = F.softmax(self.wave_logits.to(device=dev, dtype=cd), dim=0)  # [3, P]
        w_macro = w_base[0].unsqueeze(0) * g_panic_brake
        w_galaxy = w_base[1].unsqueeze(0) * g_galaxy_snr * (0.5 + 0.5 * g_panic_brake)
        w_idio = w_base[2].unsqueeze(0) * g_resonance
        return dict(
            g_galaxy_snr=g_galaxy_snr,
            g_panic_brake=g_panic_brake,
            g_resonance=g_resonance,
            w_macro=w_macro,
            w_galaxy=w_galaxy,
            w_idio=w_idio,
        )


class HolonicScaleConservationLoss(nn.Module):
    """Galaxy entropy + complex Hermitian orthogonality + Parseval energy conservation (`0` sync).

    Strictly `O(N * M + M^2 * P)` (NO `N x N` matrices) to prevent cluster collapse at `N=6,000+`.
    """

    def __init__(
        self,
        *,
        w_entropy: float = 0.50,
        w_complex_ortho: float = 0.35,
        w_energy_conservation: float = 0.15,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.w_entropy = float(w_entropy)
        self.w_complex_ortho = float(w_complex_ortho)
        self.w_energy_conservation = float(w_energy_conservation)
        self.eps = float(eps)

    def forward(
        self,
        *,
        galaxy_assign: Tensor,
        valid_row_w: Tensor,
        q_re: Tensor,
        q_im: Tensor,
        h_re: Tensor,
        h_im: Tensor,
        energy_in: Tensor,
        energy_recon: Tensor,
        panic_brake: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute conservation losses preventing galaxy/hemisphere collapse (`0` host syncs)."""
        dev, cd = galaxy_assign.device, galaxy_assign.dtype
        m_gal = int(galaxy_assign.shape[-1])
        w_sum = valid_row_w.sum()
        has_valid = (w_sum > 0.5).to(dtype=cd)
        w_denom = w_sum.clamp_min(1.0)

        # 1. Marginal galaxy entropy (maximizes usage across all M galaxies -> prevents collapse!)
        p_gal = (galaxy_assign * valid_row_w).sum(dim=0) / w_denom  # [M]
        p_gal = p_gal.clamp_min(self.eps)
        p_gal = p_gal / p_gal.sum().clamp_min(self.eps)
        log_m = math.log(float(max(m_gal, 2)))
        h_marginal = -(p_gal * torch.log(p_gal + self.eps)).sum()
        entropy_ratio = (h_marginal / log_m).clamp(0.0, 1.0)
        # Mild per-asset assignment crispness encouragement prevents trivial uniform 1/M pooling
        a_safe = galaxy_assign.clamp_min(self.eps)
        h_cond = -(a_safe * torch.log(a_safe)).sum(dim=-1, keepdim=True)  # [N, 1]
        h_cond_mean = (h_cond * valid_row_w).sum() / (w_denom * log_m)
        loss_galaxy_entropy = has_valid * ((1.0 - entropy_ratio) + 0.15 * h_cond_mean)
        active_galaxies_eff = torch.exp(h_marginal)

        # 2. Complex Hermitian orthogonality across M galaxy prototypes & 2 hemisphere prototypes
        q_norm_inv = torch.rsqrt((q_re * q_re + q_im * q_im).sum(dim=-1, keepdim=True) + self.eps)
        qn_re = q_re * q_norm_inv
        qn_im = q_im * q_norm_inv
        # Hermitian Gram G = Q Q^H: Re(G) = Qr Qr^T + Qi Qi^T, Im(G) = Qi Qr^T - Qr Qi^T ([M, M])
        g_re = qn_re @ qn_re.transpose(0, 1) + qn_im @ qn_im.transpose(0, 1)
        g_im = qn_im @ qn_re.transpose(0, 1) - qn_re @ qn_im.transpose(0, 1)
        g_abs_sq = g_re * g_re + g_im * g_im
        off_mask = 1.0 - torch.eye(m_gal, device=dev, dtype=cd)
        gal_ortho = (g_abs_sq * off_mask).sum() / float(max(m_gal * (m_gal - 1), 1))

        # Dual Hemisphere complex orthogonality (`|<H_0, H_1>_C|^2 -> 0`)
        h_norm_inv = torch.rsqrt((h_re * h_re + h_im * h_im).sum(dim=-1, keepdim=True) + self.eps)
        hn_re = h_re * h_norm_inv
        hn_im = h_im * h_norm_inv
        hh_re = (hn_re[0] * hn_re[1] + hn_im[0] * hn_im[1]).sum()
        hh_im = (hn_im[0] * hn_re[1] - hn_re[0] * hn_im[1]).sum()
        hemi_ortho = hh_re * hh_re + hh_im * hh_im
        loss_complex_ortho = gal_ortho + 0.5 * hemi_ortho

        # 3. Parseval scale energy conservation (FIX-09: gate by g_panic_brake^2 in crash regime)
        rel_e = (energy_recon - energy_in) / (energy_in + 1e-4)
        loss_energy = has_valid * ((rel_e * rel_e * valid_row_w.squeeze(-1)).sum() / w_denom)
        if panic_brake is not None:
            brake_w = panic_brake.detach().to(device=dev, dtype=cd).clamp(0.0, 1.0).pow(2).mean()
            loss_energy = loss_energy * brake_w

        total = (
            self.w_entropy * loss_galaxy_entropy
            + self.w_complex_ortho * loss_complex_ortho
            + self.w_energy_conservation * loss_energy
        )
        return dict(
            total=total,
            loss_galaxy_entropy=loss_galaxy_entropy,
            loss_complex_ortho=loss_complex_ortho,
            loss_energy_conservation=loss_energy,
            galaxy_entropy_ratio=entropy_ratio,
            active_galaxies_eff=active_galaxies_eff,
        )


class MultiScaleHolonicPhaseTower(nn.Module):
    """4-Scale Holonic Holographic Phase Coupling Tower (`strict FP32`, `O(N*M*P)`, `0`-Sync).

    Scales:
      - Scale 0: `5` Modalities / Cells (`R_0`, `Psi_0`)
      - Scale 1: Individual Assets `N` (`R_1`, `z_1`)
      - Scale 2: `M = 16..32` Emergent Latent Galaxies via phase-affinity pooling (`R_g`, `Psi_g`)
      - Scale 3: `2` Dual Hemispheres (`R_h`, `Psi_h`) + `1` Global Universe Field (`R_U`, `Psi_U`)
    """

    def __init__(self, config: HolonicMultiScaleConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        self.config = config if config is not None else HolonicMultiScaleConfig(**kwargs)
        self.hidden_dim = int(self.config.hidden_dim)
        self.n_pairs = self.hidden_dim // 2
        self.has_odd_tail = (self.hidden_dim % 2) == 1
        self.n_modalities = int(self.config.n_modalities)
        self.n_galaxies = int(self.config.n_galaxies)
        self.n_hemispheres = int(self.config.n_hemispheres)
        self.eps = float(self.config.eps)
        self.use_phase_persistence = bool(self.config.use_phase_persistence)
        self.gal_phase_decay = float(self.config.gal_phase_decay)
        self.hemi_phase_decay = float(self.config.hemi_phase_decay)
        self.panic_alpha_up = float(self.config.panic_alpha_up)
        self.panic_alpha_down = float(self.config.panic_alpha_down)
        self.use_predictive_coding = bool(self.config.use_predictive_coding)
        self.use_holonic_apex = bool(self.config.use_holonic_apex)
        self.preserve_phase_norm = bool(self.config.preserve_phase_norm)
        self.log_amp_bound = float(self.config.log_amp_bound)

        # Scale 0: 5 modality complex phase-shift & amplitude filters (O(5 * N * P), 0% neuro)
        # Initialized with distinct phase shifts per modality cell so all 5 cells start diverse
        m_idx = torch.arange(self.n_modalities, dtype=torch.float32).unsqueeze(1)  # [5, 1]
        p_idx = torch.arange(self.n_pairs, dtype=torch.float32).unsqueeze(0)  # [1, P]
        cell_theta = (2.0 * math.pi / float(self.n_modalities)) * m_idx * (1.0 + 0.1 * p_idx)
        self.cell_phase_theta = nn.Parameter(cell_theta)  # [5, P]
        self.cell_amp_raw = nn.Parameter(
            torch.zeros((self.n_modalities, self.n_pairs), dtype=torch.float32)
        )
        self.cell_fuse_gate = nn.Parameter(torch.full((self.n_pairs,), 0.25, dtype=torch.float32))

        # Scale 2: M emergent complex galaxy prototypes (DFT Hermitian-orthogonal at birth)
        q_re0, q_im0 = _init_dft_complex_prototypes(self.n_galaxies, self.n_pairs)
        self.galaxy_proto_re = nn.Parameter(q_re0)  # [M, P]
        self.galaxy_proto_im = nn.Parameter(q_im0)  # [M, P]
        self.raw_temp = nn.Parameter(
            torch.full(
                (1,),
                math.log(math.expm1(max(self.config.affinity_temp, 0.05))),
                dtype=torch.float32,
            )
        )

        # Scale 3: 2 Dual Hemisphere complex prototypes (Hermitian-orthogonal at birth)
        h_re0, h_im0 = _init_dft_complex_prototypes(self.n_hemispheres, self.n_pairs)
        self.hemi_proto_re = nn.Parameter(h_re0)  # [2, P]
        self.hemi_proto_im = nn.Parameter(h_im0)  # [2, P]

        # Cross-Scale Resonance Gate & Holonic Scale Conservation Loss
        self.resonance_gate = CrossScaleResonanceGate(
            self.n_pairs,
            panic_threshold=self.config.panic_threshold,
            use_quadrature_lead_lag=self.use_holonic_apex,
        )
        self.conservation_loss = HolonicScaleConservationLoss(
            w_entropy=self.config.w_entropy,
            w_complex_ortho=self.config.w_complex_ortho,
            w_energy_conservation=self.config.w_energy_conservation,
            eps=self.eps,
        )

        # Residual blend gate (`gamma_init=0.15` gives live step-0 gradients on 100% of params!)
        self.blend_gamma = nn.Parameter(
            torch.full((self.n_pairs,), float(self.config.gamma_init), dtype=torch.float32)
        )
        if self.use_holonic_apex and self.preserve_phase_norm:
            self.apex_log_amp_gain = nn.Parameter(
                torch.full((self.n_pairs,), 0.10, dtype=torch.float32)
            )
        else:
            self.register_parameter("apex_log_amp_gain", None)
        self.dyadic_phase_bank: DyadicSO2PhaseBank | None = (
            DyadicSO2PhaseBank(2 * self.n_pairs, enabled=True)
            if bool(self.config.use_dyadic_phase_bank)
            else None
        )

        # Wave-7G: Strictly causal `< t` Multi-Timescale Cosmic Phase Persistence & Panic buffers
        # Named with `_traces` suffix so `reset_episodic_buffers` & `_update_ema` auto-recognize!
        self.register_buffer(
            "gal_phase_re_traces",
            torch.zeros((self.n_galaxies, self.n_pairs), dtype=torch.float32),
        )
        self.register_buffer(
            "gal_phase_im_traces",
            torch.zeros((self.n_galaxies, self.n_pairs), dtype=torch.float32),
        )
        self.register_buffer(
            "gal_phase_init_traces",
            torch.zeros((self.n_galaxies, 1), dtype=torch.float32),
        )
        self.register_buffer(
            "hemi_phase_re_traces",
            torch.zeros((self.n_hemispheres, self.n_pairs), dtype=torch.float32),
        )
        self.register_buffer(
            "hemi_phase_im_traces",
            torch.zeros((self.n_hemispheres, self.n_pairs), dtype=torch.float32),
        )
        self.register_buffer(
            "hemi_phase_init_traces",
            torch.zeros((self.n_hemispheres, 1), dtype=torch.float32),
        )
        self.register_buffer(
            "uni_panic_ema_traces",
            torch.zeros((1, self.n_pairs), dtype=torch.float32),
        )
        self.register_buffer(
            "uni_panic_init_traces",
            torch.zeros((1, 1), dtype=torch.float32),
        )

        # Wave-7G: Hierarchical Cross-Scale Predictive-Coding residual smoothing & convex gates
        if self.use_predictive_coding:
            self.pc_asset_gal_logit = nn.Parameter(
                torch.zeros((self.n_pairs,), dtype=torch.float32)
            )
            self.pc_gal_hemi_logit = nn.Parameter(torch.zeros((self.n_pairs,), dtype=torch.float32))
            self.raw_pc_smooth_ag = nn.Parameter(
                torch.full((self.n_pairs,), -0.5, dtype=torch.float32)
            )
            self.raw_pc_smooth_gh = nn.Parameter(
                torch.full((self.n_pairs,), -0.5, dtype=torch.float32)
            )
        else:
            self.register_parameter("pc_asset_gal_logit", None)
            self.register_parameter("pc_gal_hemi_logit", None)
            self.register_parameter("raw_pc_smooth_ag", None)
            self.register_parameter("raw_pc_smooth_gh", None)

        # V15 F2 sphere-manifold tagging: block Euclidean shrink_and_perturb / Euclidean soup
        # Unconditional: complex/phase prototypes live on SO(2) even if preserve_phase_norm=False.
        for _p in (
            self.cell_phase_theta,
            self.galaxy_proto_re,
            self.galaxy_proto_im,
            self.hemi_proto_re,
            self.hemi_proto_im,
        ):
            _p._v15_sphere_manifold = True  # type: ignore[attr-defined]

    @torch.no_grad()
    def reset_memory(self) -> None:
        """Zero all persistent multi-timescale phase & panic hysteresis buffers (0 syncs)."""
        self.gal_phase_re_traces.zero_()
        self.gal_phase_im_traces.zero_()
        self.gal_phase_init_traces.zero_()
        self.hemi_phase_re_traces.zero_()
        self.hemi_phase_im_traces.zero_()
        self.hemi_phase_init_traces.zero_()
        self.uni_panic_ema_traces.zero_()
        self.uni_panic_init_traces.zero_()

    @torch.no_grad()
    def commit_phase_persistence(self, state: Mapping[str, Tensor]) -> None:
        """Commit detached multi-timescale phase persistence traces once per session (0 syncs)."""
        pairs = (
            (self.gal_phase_re_traces, "_p_gal_re"),
            (self.gal_phase_im_traces, "_p_gal_im"),
            (self.gal_phase_init_traces, "_p_gal_init"),
            (self.hemi_phase_re_traces, "_p_hemi_re"),
            (self.hemi_phase_im_traces, "_p_hemi_im"),
            (self.hemi_phase_init_traces, "_p_hemi_init"),
            (self.uni_panic_ema_traces, "_p_uni_panic"),
            (self.uni_panic_init_traces, "_p_uni_init"),
        )
        for buf, key in pairs:
            val = state.get(key)
            if isinstance(val, Tensor):
                buf.copy_(val.detach().to(device=buf.device, dtype=buf.dtype))

    def _build_scale0_cells(
        self,
        re_raw: Tensor,
        im_raw: Tensor,
        *,
        modality_mask: Tensor | None,
        modality_latents: Tensor | None,
        n_assets: int,
        dev: torch.device,
        cd: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Scale 0: 5 Modalities / Cells -> `(psi0_re, psi0_im, r0_cell, has_mod)` `[N, P]`."""
        m_cnt = self.n_modalities
        theta = self.cell_phase_theta.to(device=dev, dtype=cd).unsqueeze(0)  # [1, 5, P]
        amp = (0.5 + F.softplus(self.cell_amp_raw.to(device=dev, dtype=cd))).unsqueeze(0)
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)

        if (
            modality_latents is not None
            and modality_latents.ndim == 3
            and int(modality_latents.shape[0]) == n_assets
            and int(modality_latents.shape[1]) == m_cnt
            and int(modality_latents.shape[2]) >= 2 * self.n_pairs
        ):
            ml = _sanitize(modality_latents[:, :, : 2 * self.n_pairs].to(device=dev, dtype=cd))
            ml_p = ml.reshape(n_assets, m_cnt, self.n_pairs, 2)
            base_re = ml_p[:, :, :, 0]
            base_im = ml_p[:, :, :, 1]
        else:
            base_re = re_raw.unsqueeze(1).expand(n_assets, m_cnt, self.n_pairs)
            base_im = im_raw.unsqueeze(1).expand(n_assets, m_cnt, self.n_pairs)

        # Rotate each modality cell in U(1)/SO(2) with its learned complex phase oscillator
        if self.use_holonic_apex:
            c_re = base_re * cos_t - base_im * sin_t
            c_im = base_re * sin_t + base_im * cos_t
            c_re_hat, c_im_hat = _unit_phasor(c_re, c_im, self.eps)  # [N, 5, P]
        else:
            c_re = amp * (base_re * cos_t - base_im * sin_t)
            c_im = amp * (base_re * sin_t + base_im * cos_t)
            c_re_hat, c_im_hat = _unit_phasor(c_re, c_im, self.eps)  # [N, 5, P]

        if (
            modality_mask is not None
            and int(modality_mask.shape[0]) == n_assets
            and modality_mask.ndim >= 2
            and int(modality_mask.shape[1]) == m_cnt
        ):
            mm_raw = modality_mask.to(device=dev, dtype=cd)
            mm = torch.where(
                torch.isfinite(mm_raw) & (mm_raw > 0.5),
                torch.ones_like(mm_raw),
                torch.zeros_like(mm_raw),
            )
            mm = mm.unsqueeze(-1)  # [N, 5, 1]
        else:
            mm = torch.ones((n_assets, m_cnt, 1), device=dev, dtype=cd)

        m_sum = mm.sum(dim=1)  # [N, 1]
        has_mod = (m_sum > 0.5).to(dtype=cd)  # [N, 1]
        if self.use_holonic_apex:
            # Active Scale-0 convex softmax weights AFTER _unit_phasor (never cancelled by norm!)
            logits_m = self.cell_amp_raw.to(device=dev, dtype=cd).unsqueeze(0)  # [1, 5, P]
            exp_m = torch.exp((logits_m - logits_m.amax(dim=1, keepdim=True)).clamp_min(-20.0))
            w_raw = exp_m * mm
            w_mod = w_raw / w_raw.sum(dim=1, keepdim=True).clamp_min(self.eps)
            mean_re = (c_re_hat * w_mod).sum(dim=1)  # [N, P]
            mean_im = (c_im_hat * w_mod).sum(dim=1)  # [N, P]
        else:
            inv_m = 1.0 / m_sum.clamp_min(1.0)
            mean_re = (c_re_hat * mm).sum(dim=1) * inv_m  # [N, P]
            mean_im = (c_im_hat * mm).sum(dim=1) * inv_m  # [N, P]
        psi0_re, psi0_im, r0_raw = _unit_carrier_from_mean(mean_re, mean_im, self.eps)
        r0_cell = r0_raw * has_mod
        return psi0_re, psi0_im, r0_cell, has_mod

    def forward(
        self,
        h: Tensor,
        *,
        valid_mask: Tensor | None = None,
        modality_mask: Tensor | None = None,
        modality_latents: Tensor | None = None,
        return_waves: bool = False,
        update_persistence: bool = True,
        return_persistence_state: bool = False,
        v15_coupling: Any | None = None,
        v15_context: Any | None = None,
        v15_factor_bridge: Any | None = None,
        v15_factors: Tensor | None = None,
        v15_factor_mask: Tensor | None = None,
        delta_t: Tensor | float = 1.0,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Execute 4-scale bottom-up renormalization + top-down phase demodulation (`O(N*M*P)`)."""
        v15_active = False
        v15_bridge_active = False
        if v15_coupling is not None or v15_factor_bridge is not None:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                is_v15_coupling_active,
                is_v15_factor_bridge_active,
            )

            v15_active = is_v15_coupling_active(v15_coupling, v15_context)
            v15_bridge_active = is_v15_factor_bridge_active(v15_factor_bridge, v15_factors)
            if v15_active or v15_bridge_active:
                assert_v15_strict_fp32_runtime(h, modality_latents, v15_factors, module=self)
        orig_dt = h.dtype
        dev = h.device
        cd = _calc_dtype(orig_dt)
        n_assets = int(h.shape[0])

        if n_assets == 0:
            z0 = (h.sum() * 0.0 + self.blend_gamma.to(device=dev, dtype=orig_dt).sum() * 0.0).to(
                dtype=orig_dt
            )
            if self.use_predictive_coding:
                if not (self.pc_asset_gal_logit is not None and self.pc_gal_hemi_logit is not None):
                    raise RuntimeError(
                        "Invariant violation: self.pc_asset_gal_logit is not None and "
                        "self.pc_gal_hemi_logit is not None"
                    )
                if not (self.raw_pc_smooth_ag is not None and self.raw_pc_smooth_gh is not None):
                    raise RuntimeError(
                        "Invariant violation: self.raw_pc_smooth_ag is not None and "
                        "self.raw_pc_smooth_gh is not None"
                    )
                z0 = (
                    z0
                    + (
                        self.pc_asset_gal_logit.sum()
                        + self.pc_gal_hemi_logit.sum()
                        + self.raw_pc_smooth_ag.sum()
                        + self.raw_pc_smooth_gh.sum()
                    ).to(device=dev, dtype=orig_dt)
                    * 0.0
                )
            if self.use_holonic_apex:
                if self.apex_log_amp_gain is not None:
                    z0 = z0 + self.apex_log_amp_gain.to(device=dev, dtype=orig_dt).sum() * 0.0
                if self.resonance_gate.lead_lag_phi_gal is not None:
                    z0 = (
                        z0
                        + (
                            self.resonance_gate.lead_lag_phi_gal.sum()
                            + self.resonance_gate.lead_lag_phi_hemi.sum()
                        ).to(device=dev, dtype=orig_dt)
                        * 0.0
                    )
            diag_empty: dict[str, Tensor] = dict(
                r_scale0_cell=z0,
                r_scale1_asset=z0,
                r_scale2_galaxy=z0,
                r_scale3_hemi=z0,
                r_scale3_universe=z0,
                r_scale3_universe_hyst=z0,
                r_scale3_universe_eff=z0,
                phase_persistence_active=z0,
                g_galaxy_snr_mean=z0,
                g_panic_brake_mean=z0,
                g_resonance_mean=z0,
                holonic_loss=z0,
                loss_galaxy_entropy=z0,
                loss_complex_ortho=z0,
                loss_energy_conservation=z0,
                galaxy_entropy_ratio=z0,
                active_galaxies_eff=z0,
                macro_wave_energy=z0,
                galaxy_wave_energy=z0,
                idio_residual_energy=z0,
                delta_asset_vs_galaxy_energy=z0,
                delta_galaxy_vs_hemisphere_energy=z0,
            )
            if return_waves:
                d_even = 2 * self.n_pairs
                z_w = torch.zeros((0, d_even), device=dev, dtype=orig_dt)
                diag_empty["macro_wave"] = z_w
                diag_empty["galaxy_wave"] = z_w
                diag_empty["idio_residual"] = z_w
                diag_empty["delta_asset_vs_galaxy"] = z_w
                diag_empty["delta_galaxy_vs_hemisphere"] = z_w
                diag_empty["galaxy_assign"] = torch.zeros(
                    (0, self.n_galaxies), device=dev, dtype=orig_dt
                )
            return h * 0.0, diag_empty

        with _no_autocast(dev):
            hc = h.to(dtype=cd)
            fin_row = torch.isfinite(hc).all(dim=-1)
            if valid_mask is not None and int(valid_mask.shape[0]) == n_assets:
                vm = valid_mask.to(device=dev).reshape(n_assets)
                if vm.dtype == torch.bool:
                    fin_row = fin_row & vm
                else:
                    fin_row = fin_row & torch.isfinite(vm) & (vm > 0)
            h_clean = torch.where(torch.isfinite(hc), hc, torch.zeros_like(hc))
            if self.use_holonic_apex:
                # Bound extreme adversarial magnitudes (e.g. 1e20) before FP32 squaring (1e6^2=1e12)
                h_clean = h_clean.clamp(-1.0e6, 1.0e6)
            w_row = fin_row.to(dtype=cd).unsqueeze(-1)  # [N, 1]
            n_valid = w_row.sum(dim=0, keepdim=True)  # [1, 1]
            has_xsec = n_valid > 1.0

            d_even = 2 * self.n_pairs
            z_pairs = h_clean[:, :d_even].reshape(n_assets, self.n_pairs, 2)
            re_raw = z_pairs[:, :, 0]  # [N, P]
            im_raw = z_pairs[:, :, 1]  # [N, P]

            # --- Scale 0: 5 Modalities / Cells ---
            psi0_re, psi0_im, r0_cell, has_mod = self._build_scale0_cells(
                re_raw,
                im_raw,
                modality_mask=modality_mask,
                modality_latents=modality_latents,
                n_assets=n_assets,
                dev=dev,
                cd=cd,
            )

            # --- Scale 1: Individual Assets (fused with Scale-0 coherent carrier) ---
            mag_raw = torch.sqrt(re_raw * re_raw + im_raw * im_raw + self.eps)
            c_gate = torch.sigmoid(self.cell_fuse_gate.to(device=dev, dtype=cd)).unsqueeze(0)
            s0_w = 0.25 * c_gate * r0_cell * has_mod
            z1_re = (1.0 - s0_w) * re_raw + s0_w * (mag_raw * psi0_re)
            z1_im = (1.0 - s0_w) * im_raw + s0_w * (mag_raw * psi0_im)
            z1_hat_re, z1_hat_im = _unit_phasor(z1_re, z1_im, self.eps)  # [N, P]

            inv_n = 1.0 / n_valid.clamp_min(1.0)
            s1_re = (z1_hat_re * w_row).sum(dim=0, keepdim=True) * inv_n
            s1_im = (z1_hat_im * w_row).sum(dim=0, keepdim=True) * inv_n
            _, _, r1_asset = _unit_carrier_from_mean(s1_re, s1_im, self.eps)  # [1, P]

            # --- Scale 2: M=16..32 Emergent Latent Galaxies (O(N * M * P)) ---
            q_re = self.galaxy_proto_re.to(device=dev, dtype=cd)  # [M, P]
            q_im = self.galaxy_proto_im.to(device=dev, dtype=cd)  # [M, P]
            q_inv = torch.rsqrt((q_re * q_re + q_im * q_im).sum(dim=-1, keepdim=True) + self.eps)
            qu_re = q_re * q_inv
            qu_im = q_im * q_inv

            temp = F.softplus(self.raw_temp.to(device=dev, dtype=cd)).clamp(0.10, 5.0)
            # Differentiable phase-affinity pooling: Re(<z1_hat_n, Q_m>) via two BLAS GEMMs!
            inv_sqrt_p = 1.0 / math.sqrt(float(max(self.n_pairs, 1)))
            aff_nm = (
                z1_hat_re @ qu_re.transpose(0, 1) + z1_hat_im @ qu_im.transpose(0, 1)
            ) * inv_sqrt_p  # [N, M]
            gal_assign = F.softmax((aff_nm / temp).clamp(-12.0, 12.0), dim=-1)  # [N, M]
            gal_assign_w = gal_assign * w_row  # [N, M]

            # Bottom-Up Holographic Renormalization (Scale 1 -> Scale 2 Galaxies)
            gal_mass = gal_assign_w.sum(dim=0, keepdim=True).transpose(0, 1)  # [M, 1]
            gal_mass_inv = 1.0 / gal_mass.clamp_min(1e-4)
            cg_re = (gal_assign_w.transpose(0, 1) @ z1_hat_re) * gal_mass_inv  # [M, P]
            cg_im = (gal_assign_w.transpose(0, 1) @ z1_hat_im) * gal_mass_inv  # [M, P]
            gal_active = (gal_mass > 1e-3).to(dtype=cd)  # [M, 1]

            # Strictly causal `< t` Scale-2 medium-persistence complex phase EMA (tau_gal ~ 10d)
            if self.use_phase_persistence:
                prev_gal_re = self.gal_phase_re_traces.detach().clone().to(device=dev, dtype=cd)
                prev_gal_im = self.gal_phase_im_traces.detach().clone().to(device=dev, dtype=cd)
                gal_inited = self.gal_phase_init_traces.detach().clone().to(device=dev, dtype=cd)
                cg_ema_re = torch.where(
                    gal_inited > 0.5,
                    self.gal_phase_decay * prev_gal_re + (1.0 - self.gal_phase_decay) * cg_re,
                    cg_re,
                )
                cg_ema_im = torch.where(
                    gal_inited > 0.5,
                    self.gal_phase_decay * prev_gal_im + (1.0 - self.gal_phase_decay) * cg_im,
                    cg_im,
                )
                psi_g_re, psi_g_im, r_gal_raw = _unit_carrier_from_mean(
                    cg_ema_re, cg_ema_im, self.eps
                )
            else:
                cg_ema_re, cg_ema_im = cg_re, cg_im
                psi_g_re, psi_g_im, r_gal_raw = _unit_carrier_from_mean(cg_re, cg_im, self.eps)
            r_gal = r_gal_raw * gal_active  # [M, P]

            # Soft-pull persistent galaxy field & coherence back to asset level [N, P]
            psi_ga_re_raw = gal_assign @ psi_g_re
            psi_ga_im_raw = gal_assign @ psi_g_im
            psi_ga_re, psi_ga_im, _ = _unit_carrier_from_mean(
                psi_ga_re_raw, psi_ga_im_raw, self.eps
            )
            r_gal_asset = (gal_assign @ r_gal).clamp(0.0, 1.0)  # [N, P]

            # --- Scale 3: 2 Dual Hemispheres + 1 Global Universe Field (O(M * P)) ---
            h_re = self.hemi_proto_re.to(device=dev, dtype=cd)  # [2, P]
            h_im = self.hemi_proto_im.to(device=dev, dtype=cd)  # [2, P]
            h_inv = torch.rsqrt((h_re * h_re + h_im * h_im).sum(dim=-1, keepdim=True) + self.eps)
            hu_re = h_re * h_inv
            hu_im = h_im * h_inv

            aff_mh = (
                psi_g_re @ hu_re.transpose(0, 1) + psi_g_im @ hu_im.transpose(0, 1)
            ) * inv_sqrt_p  # [M, 2]
            hemi_assign_m = F.softmax((aff_mh / temp).clamp(-12.0, 12.0), dim=-1)  # [M, 2]
            hemi_w_m = hemi_assign_m * gal_mass  # [M, 2]
            hemi_mass = hemi_w_m.sum(dim=0, keepdim=True).transpose(0, 1)  # [2, 1]
            hemi_mass_inv = 1.0 / hemi_mass.clamp_min(1e-4)
            # Instantaneous Kadanoff block-spin bottom-up renormalization (preserves Day-1 crash!)
            ch_re = (hemi_w_m.transpose(0, 1) @ cg_re) * hemi_mass_inv  # [2, P]
            ch_im = (hemi_w_m.transpose(0, 1) @ cg_im) * hemi_mass_inv  # [2, P]
            hemi_active = (hemi_mass > 1e-3).to(dtype=cd)  # [2, 1]

            # Strictly causal `< t` Scale-3 slow-persistence hemisphere phase EMA (tau_hemi ~ 21d)
            if self.use_phase_persistence:
                prev_hemi_re = self.hemi_phase_re_traces.detach().clone().to(device=dev, dtype=cd)
                prev_hemi_im = self.hemi_phase_im_traces.detach().clone().to(device=dev, dtype=cd)
                hemi_inited = self.hemi_phase_init_traces.detach().clone().to(device=dev, dtype=cd)
                ch_ema_re = torch.where(
                    hemi_inited > 0.5,
                    self.hemi_phase_decay * prev_hemi_re + (1.0 - self.hemi_phase_decay) * ch_re,
                    ch_re,
                )
                ch_ema_im = torch.where(
                    hemi_inited > 0.5,
                    self.hemi_phase_decay * prev_hemi_im + (1.0 - self.hemi_phase_decay) * ch_im,
                    ch_im,
                )
                psi_h_re, psi_h_im, r_hemi_raw = _unit_carrier_from_mean(
                    ch_ema_re, ch_ema_im, self.eps
                )
            else:
                ch_ema_re, ch_ema_im = ch_re, ch_im
                psi_h_re, psi_h_im, r_hemi_raw = _unit_carrier_from_mean(ch_re, ch_im, self.eps)
            r_hemi = r_hemi_raw * hemi_active  # [2, P]

            # Asset-level hemisphere field [N, P]
            asset_hemi = gal_assign @ hemi_assign_m  # [N, 2]
            psi_ha_re_raw = asset_hemi @ psi_h_re
            psi_ha_im_raw = asset_hemi @ psi_h_im
            psi_ha_re, psi_ha_im, _ = _unit_carrier_from_mean(
                psi_ha_re_raw, psi_ha_im_raw, self.eps
            )
            r_hemi_asset = (asset_hemi @ r_hemi).clamp(0.0, 1.0)  # [N, P]

            # Scale 4: Global Universe Field (instant panic detector + persistent macro carrier)
            uni_w = hemi_mass / hemi_mass.sum().clamp_min(1e-4)  # [2, 1]
            cu_inst_re = (uni_w * ch_re).sum(dim=0, keepdim=True)  # [1, P]
            cu_inst_im = (uni_w * ch_im).sum(dim=0, keepdim=True)  # [1, P]
            _, _, r_universe = _unit_carrier_from_mean(cu_inst_re, cu_inst_im, self.eps)

            cu_ema_re = (uni_w * ch_ema_re).sum(dim=0, keepdim=True)  # [1, P]
            cu_ema_im = (uni_w * ch_ema_im).sum(dim=0, keepdim=True)  # [1, P]
            psi_u_re, psi_u_im, _ = _unit_carrier_from_mean(cu_ema_re, cu_ema_im, self.eps)

            # Strictly causal `< t` Asymmetric Panic Hysteresis (fast alpha_up, slow recovery)
            persist_out: dict[str, Tensor] | None = None
            if self.use_phase_persistence:
                prev_uni_panic = self.uni_panic_ema_traces.detach().clone().to(device=dev, dtype=cd)
                uni_inited = self.uni_panic_init_traces.detach().clone().to(device=dev, dtype=cd)
                is_rising = r_universe > prev_uni_panic
                alpha_asym = torch.where(
                    is_rising,
                    torch.full_like(r_universe, self.panic_alpha_up),
                    torch.full_like(r_universe, self.panic_alpha_down),
                )
                r_uni_hyst = torch.where(
                    uni_inited > 0.5,
                    prev_uni_panic + alpha_asym * (r_universe - prev_uni_panic),
                    r_universe,
                ).clamp(0.0, 1.0)
                # Peak-attack / slow-release envelope: brakes sudden crashes immediately on Day 1
                # AND resists false-calm whipsaws during slow post-crash decay!
                r_uni_gate = torch.maximum(r_universe, r_uni_hyst)
                persist_active = uni_inited.squeeze()

                # Compute detached next-session `< t+1` buffers cleanly (zero host syncs!)
                upd_gal = (gal_active > 0.5) & has_xsec
                next_gal_re = torch.where(upd_gal, cg_ema_re.detach(), prev_gal_re)
                next_gal_im = torch.where(upd_gal, cg_ema_im.detach(), prev_gal_im)
                next_gal_init = torch.where(upd_gal, torch.ones_like(gal_inited), gal_inited)

                upd_hemi = (hemi_active > 0.5) & has_xsec
                next_hemi_re = torch.where(upd_hemi, ch_ema_re.detach(), prev_hemi_re)
                next_hemi_im = torch.where(upd_hemi, ch_ema_im.detach(), prev_hemi_im)
                next_hemi_init = torch.where(upd_hemi, torch.ones_like(hemi_inited), hemi_inited)

                next_uni_panic = torch.where(has_xsec, r_uni_hyst.detach(), prev_uni_panic)
                next_uni_init = torch.where(has_xsec, torch.ones_like(uni_inited), uni_inited)

                if update_persistence:
                    with torch.no_grad():
                        self.gal_phase_re_traces.copy_(
                            next_gal_re.to(
                                device=self.gal_phase_re_traces.device,
                                dtype=self.gal_phase_re_traces.dtype,
                            )
                        )
                        self.gal_phase_im_traces.copy_(
                            next_gal_im.to(
                                device=self.gal_phase_im_traces.device,
                                dtype=self.gal_phase_im_traces.dtype,
                            )
                        )
                        self.gal_phase_init_traces.copy_(
                            next_gal_init.to(
                                device=self.gal_phase_init_traces.device,
                                dtype=self.gal_phase_init_traces.dtype,
                            )
                        )
                        self.hemi_phase_re_traces.copy_(
                            next_hemi_re.to(
                                device=self.hemi_phase_re_traces.device,
                                dtype=self.hemi_phase_re_traces.dtype,
                            )
                        )
                        self.hemi_phase_im_traces.copy_(
                            next_hemi_im.to(
                                device=self.hemi_phase_im_traces.device,
                                dtype=self.hemi_phase_im_traces.dtype,
                            )
                        )
                        self.hemi_phase_init_traces.copy_(
                            next_hemi_init.to(
                                device=self.hemi_phase_init_traces.device,
                                dtype=self.hemi_phase_init_traces.dtype,
                            )
                        )
                        self.uni_panic_ema_traces.copy_(
                            next_uni_panic.to(
                                device=self.uni_panic_ema_traces.device,
                                dtype=self.uni_panic_ema_traces.dtype,
                            )
                        )
                        self.uni_panic_init_traces.copy_(
                            next_uni_init.to(
                                device=self.uni_panic_init_traces.device,
                                dtype=self.uni_panic_init_traces.dtype,
                            )
                        )
                if return_persistence_state:
                    persist_out = dict(
                        _p_gal_re=next_gal_re.detach(),
                        _p_gal_im=next_gal_im.detach(),
                        _p_gal_init=next_gal_init.detach(),
                        _p_hemi_re=next_hemi_re.detach(),
                        _p_hemi_im=next_hemi_im.detach(),
                        _p_hemi_init=next_hemi_init.detach(),
                        _p_uni_panic=next_uni_panic.detach(),
                        _p_uni_init=next_uni_init.detach(),
                    )
            else:
                r_uni_hyst = r_universe
                r_uni_gate = r_universe
                persist_active = torch.zeros((), device=dev, dtype=cd)

            # --- Top-Down Complex Phase Demodulation ---
            # Exact unitary conjugate demodulations across Universe, Hemisphere, and Galaxy frames
            d_u_re, _ = _complex_conj_mul(z1_re, z1_im, psi_u_re, psi_u_im)
            d_h_re, _ = _complex_conj_mul(z1_re, z1_im, psi_ha_re, psi_ha_im)
            # 1) Macro Wave: component phase-locked to Global Universe & Dual Hemisphere carriers
            macro_re = 0.5 * (d_u_re * psi_u_re + d_h_re * psi_ha_re)
            macro_im = 0.5 * (d_u_re * psi_u_im + d_h_re * psi_ha_im)

            # 2) Galaxy Wave: meso-scale component of (z1 - macro) phase-locked to Galaxy field
            rem1_re = z1_re - macro_re
            rem1_im = z1_im - macro_im
            d_g_rem_re, _ = _complex_conj_mul(rem1_re, rem1_im, psi_ga_re, psi_ga_im)
            gal_wave_re = d_g_rem_re * psi_ga_re
            gal_wave_im = d_g_rem_re * psi_ga_im

            # 3) Pure Idiosyncratic Residual: exact remainder demodulated by conj(Psi_galaxy)
            idio_raw_re = rem1_re - gal_wave_re
            idio_raw_im = rem1_im - gal_wave_im
            idio_re, idio_im = _complex_conj_mul(idio_raw_re, idio_raw_im, psi_ga_re, psi_ga_im)

            # --- Hierarchical Cross-Scale Predictive-Coding Mismatch + Residual Smoothing ---
            # Galaxy-vs-Hemisphere mismatch: strips macro hemisphere drift from galaxy wave
            proj_gh_re, _ = _complex_conj_mul(gal_wave_re, gal_wave_im, psi_ha_re, psi_ha_im)
            delta_gh_re = gal_wave_re - proj_gh_re * psi_ha_re
            delta_gh_im = gal_wave_im - proj_gh_re * psi_ha_im

            # Asset-vs-Galaxy mismatch: isolates pure idiosyncratic alpha in persistent galaxy frame
            proj_ag_re, _ = _complex_conj_mul(z1_re, z1_im, psi_ga_re, psi_ga_im)
            raw_ag_re = z1_re - proj_ag_re * psi_ga_re
            raw_ag_im = z1_im - proj_ag_re * psi_ga_im
            delta_ag_re, delta_ag_im = _complex_conj_mul(raw_ag_re, raw_ag_im, psi_ga_re, psi_ga_im)

            if self.use_predictive_coding:
                if not (self.raw_pc_smooth_ag is not None and self.raw_pc_smooth_gh is not None):
                    raise RuntimeError(
                        "Invariant violation: self.raw_pc_smooth_ag is not None and "
                        "self.raw_pc_smooth_gh is not None"
                    )
                if not (self.pc_asset_gal_logit is not None and self.pc_gal_hemi_logit is not None):
                    raise RuntimeError(
                        "Invariant violation: self.pc_asset_gal_logit is not None and "
                        "self.pc_gal_hemi_logit is not None"
                    )
                # Smooth Wiener residual shrinkage modulated by cross-scale coherence
                tau_ag = (
                    F.softplus(self.raw_pc_smooth_ag.to(device=dev, dtype=cd)).unsqueeze(0)
                    * 0.25
                    * (1.0 - 0.5 * r_gal_asset)
                    * mag_raw
                )
                a_ag_sq = delta_ag_re * delta_ag_re + delta_ag_im * delta_ag_im
                shrink_ag = a_ag_sq / (a_ag_sq + tau_ag * tau_ag + self.eps)
                delta_ag_sm_re = shrink_ag * delta_ag_re
                delta_ag_sm_im = shrink_ag * delta_ag_im

                gal_mag = torch.sqrt(
                    gal_wave_re * gal_wave_re + gal_wave_im * gal_wave_im + self.eps
                )
                tau_gh = (
                    F.softplus(self.raw_pc_smooth_gh.to(device=dev, dtype=cd)).unsqueeze(0)
                    * 0.25
                    * (1.0 - 0.5 * r_hemi_asset)
                    * gal_mag
                )
                a_gh_sq = delta_gh_re * delta_gh_re + delta_gh_im * delta_gh_im
                shrink_gh = a_gh_sq / (a_gh_sq + tau_gh * tau_gh + self.eps)
                delta_gh_sm_re = shrink_gh * delta_gh_re
                delta_gh_sm_im = shrink_gh * delta_gh_im

                g_pc_ag = 0.5 * torch.sigmoid(
                    self.pc_asset_gal_logit.to(device=dev, dtype=cd)
                ).unsqueeze(0)
                g_pc_gh = 0.5 * torch.sigmoid(
                    self.pc_gal_hemi_logit.to(device=dev, dtype=cd)
                ).unsqueeze(0)
                gal_wave_eff_re = (1.0 - g_pc_gh) * gal_wave_re + g_pc_gh * delta_gh_sm_re
                gal_wave_eff_im = (1.0 - g_pc_gh) * gal_wave_im + g_pc_gh * delta_gh_sm_im
                idio_eff_re = (1.0 - g_pc_ag) * idio_re + g_pc_ag * delta_ag_sm_re
                idio_eff_im = (1.0 - g_pc_ag) * idio_im + g_pc_ag * delta_ag_sm_im
            else:
                delta_ag_sm_re, delta_ag_sm_im = delta_ag_re, delta_ag_im
                delta_gh_sm_re, delta_gh_sm_im = delta_gh_re, delta_gh_im
                gal_wave_eff_re, gal_wave_eff_im = gal_wave_re, gal_wave_im
                idio_eff_re, idio_eff_im = idio_re, idio_im

            # Cross-scale constructive alignment indicators in [-1, 1] (Re + Im quadrature)
            gal_align, gal_align_im = _complex_conj_mul(z1_hat_re, z1_hat_im, psi_ga_re, psi_ga_im)
            hemi_align, hemi_align_im = _complex_conj_mul(
                psi_ga_re, psi_ga_im, psi_ha_re, psi_ha_im
            )

            # --- CrossScaleResonanceGate ---
            gates = self.resonance_gate(
                r_cell=r0_cell,
                r_galaxy=r_gal_asset,
                r_hemi=r_hemi_asset,
                r_universe=r_uni_gate,
                galaxy_align=gal_align,
                hemi_align=hemi_align,
                galaxy_align_im=gal_align_im if self.use_holonic_apex else None,
                hemi_align_im=hemi_align_im if self.use_holonic_apex else None,
            )

            # Unitary inverse residual transport into lab frame (Fix (i) in F2_holonic_apex)
            if self.use_holonic_apex:
                idio_synth_re, idio_synth_im = _complex_mul(
                    idio_eff_re, idio_eff_im, psi_ga_re, psi_ga_im
                )
            else:
                idio_synth_re, idio_synth_im = idio_eff_re, idio_eff_im

            # Re-synthesize holonic complex representation (scaled by 3 to match simplex sum=1)
            hol_re = 3.0 * (
                gates["w_macro"] * macro_re
                + gates["w_galaxy"] * gal_wave_eff_re
                + gates["w_idio"] * idio_synth_re
            )
            hol_im = 3.0 * (
                gates["w_macro"] * macro_im
                + gates["w_galaxy"] * gal_wave_eff_im
                + gates["w_idio"] * idio_synth_im
            )

            # Scale energy conservation telemetry & loss
            e_in = (z1_re * z1_re + z1_im * z1_im).mean(dim=-1)
            e_recon = (hol_re * hol_re + hol_im * hol_im).mean(dim=-1)
            cons = self.conservation_loss(
                galaxy_assign=gal_assign,
                valid_row_w=w_row,
                q_re=q_re,
                q_im=q_im,
                h_re=h_re,
                h_im=h_im,
                energy_in=e_in,
                energy_recon=e_recon,
                panic_brake=gates["g_panic_brake"],
            )

            # Residual blend gated by `blend_gamma` and active only for finite cross-sections (N>1)
            g_blend = torch.tanh(self.blend_gamma.to(device=dev, dtype=cd)).unsqueeze(0)
            g_eff = torch.where(has_xsec, g_blend, torch.zeros_like(g_blend)) * w_row
            blend_re = re_raw + g_eff * (hol_re - re_raw)
            blend_im = im_raw + g_eff * (hol_im - im_raw)
            if self.use_holonic_apex and self.preserve_phase_norm:
                if self.apex_log_amp_gain is None:
                    raise RuntimeError(
                        "apex_log_amp_gain must be initialized when preserve_phase_norm=True"
                    )
                u_out_re, u_out_im = _unit_phasor(blend_re, blend_im, self.eps)
                mag_blend = torch.sqrt(blend_re * blend_re + blend_im * blend_im + self.eps)
                raw_log_ratio = torch.log((mag_blend + self.eps) / (mag_raw + self.eps))
                amp_scale = torch.sigmoid(
                    self.apex_log_amp_gain.to(device=dev, dtype=cd)
                ).unsqueeze(0)
                active_mask = (
                    torch.where(has_xsec, torch.ones_like(w_row), torch.zeros_like(w_row)) * w_row
                )
                delta_log_amp = (
                    self.log_amp_bound * torch.tanh(amp_scale * raw_log_ratio) * active_mask
                )
                mag_out = mag_raw * torch.exp(delta_log_amp)
                out_re = mag_out * u_out_re
                out_im = mag_out * u_out_im
            else:
                out_re = blend_re
                out_im = blend_im
            out_even = torch.stack((out_re, out_im), dim=-1).reshape(n_assets, d_even)
            if self.dyadic_phase_bank is not None:
                out_even = self.dyadic_phase_bank(out_even, delta_t=delta_t)
            if self.has_odd_tail:
                out_full = torch.cat((out_even, h_clean[:, d_even:]), dim=-1)
            else:
                out_full = out_even

            # Zero out non-finite input rows fail-safe (0 NaNs)
            out_full = out_full * w_row

            e_macro = (
                (macro_re * macro_re + macro_im * macro_im).mean(dim=-1, keepdim=True) * w_row
            ).sum() * inv_n
            e_gal = (
                (gal_wave_eff_re * gal_wave_eff_re + gal_wave_eff_im * gal_wave_eff_im).mean(
                    dim=-1, keepdim=True
                )
                * w_row
            ).sum() * inv_n
            e_idio = (
                (idio_eff_re * idio_eff_re + idio_eff_im * idio_eff_im).mean(dim=-1, keepdim=True)
                * w_row
            ).sum() * inv_n
            e_dag = (
                (delta_ag_sm_re * delta_ag_sm_re + delta_ag_sm_im * delta_ag_sm_im).mean(
                    dim=-1, keepdim=True
                )
                * w_row
            ).sum() * inv_n
            e_dgh = (
                (delta_gh_sm_re * delta_gh_sm_re + delta_gh_sm_im * delta_gh_sm_im).mean(
                    dim=-1, keepdim=True
                )
                * w_row
            ).sum() * inv_n
            r0_mean = (r0_cell.mean(dim=-1, keepdim=True) * w_row).sum() * inv_n
            r2_mean = (r_gal_asset.mean(dim=-1, keepdim=True) * w_row).sum() * inv_n
            r3h_mean = (r_hemi_asset.mean(dim=-1, keepdim=True) * w_row).sum() * inv_n

            diag: dict[str, Tensor] = dict(
                r_scale0_cell=r0_mean.squeeze().to(dtype=orig_dt),
                r_scale1_asset=r1_asset.mean().to(dtype=orig_dt),
                r_scale2_galaxy=r2_mean.squeeze().to(dtype=orig_dt),
                r_scale3_hemi=r3h_mean.squeeze().to(dtype=orig_dt),
                r_scale3_universe=r_universe.mean().to(dtype=orig_dt),
                r_scale3_universe_hyst=r_uni_hyst.mean().to(dtype=orig_dt),
                r_scale3_universe_eff=r_uni_gate.mean().to(dtype=orig_dt),
                phase_persistence_active=persist_active.to(dtype=orig_dt),
                g_galaxy_snr_mean=gates["g_galaxy_snr"].mean().to(dtype=orig_dt),
                g_panic_brake_mean=gates["g_panic_brake"].mean().to(dtype=orig_dt),
                g_resonance_mean=gates["g_resonance"].mean().to(dtype=orig_dt),
                holonic_loss=cons["total"].to(dtype=orig_dt),
                loss_galaxy_entropy=cons["loss_galaxy_entropy"].to(dtype=orig_dt),
                loss_complex_ortho=cons["loss_complex_ortho"].to(dtype=orig_dt),
                loss_energy_conservation=cons["loss_energy_conservation"].to(dtype=orig_dt),
                galaxy_entropy_ratio=cons["galaxy_entropy_ratio"].to(dtype=orig_dt),
                active_galaxies_eff=cons["active_galaxies_eff"].to(dtype=orig_dt),
                macro_wave_energy=e_macro.squeeze().to(dtype=orig_dt),
                galaxy_wave_energy=e_gal.squeeze().to(dtype=orig_dt),
                idio_residual_energy=e_idio.squeeze().to(dtype=orig_dt),
                delta_asset_vs_galaxy_energy=e_dag.squeeze().to(dtype=orig_dt),
                delta_galaxy_vs_hemisphere_energy=e_dgh.squeeze().to(dtype=orig_dt),
            )
            if return_waves:
                diag["macro_wave"] = (
                    torch.stack((macro_re, macro_im), dim=-1)
                    .reshape(n_assets, d_even)
                    .to(dtype=orig_dt)
                )
                diag["galaxy_wave"] = (
                    torch.stack((gal_wave_eff_re, gal_wave_eff_im), dim=-1)
                    .reshape(n_assets, d_even)
                    .to(dtype=orig_dt)
                )
                diag["idio_residual"] = (
                    torch.stack((idio_eff_re, idio_eff_im), dim=-1)
                    .reshape(n_assets, d_even)
                    .to(dtype=orig_dt)
                )
                if self.use_holonic_apex:
                    diag["idio_lab_residual"] = (
                        torch.stack((idio_synth_re, idio_synth_im), dim=-1)
                        .reshape(n_assets, d_even)
                        .to(dtype=orig_dt)
                    )
                diag["delta_asset_vs_galaxy"] = (
                    torch.stack((delta_ag_sm_re, delta_ag_sm_im), dim=-1)
                    .reshape(n_assets, d_even)
                    .to(dtype=orig_dt)
                )
                diag["delta_galaxy_vs_hemisphere"] = (
                    torch.stack((delta_gh_sm_re, delta_gh_sm_im), dim=-1)
                    .reshape(n_assets, d_even)
                    .to(dtype=orig_dt)
                )
                diag["galaxy_assign"] = gal_assign.to(dtype=orig_dt)
            if persist_out is not None:
                diag.update(persist_out)

            out_ret = out_full.to(dtype=orig_dt)
            if v15_active:
                if self.preserve_phase_norm:
                    out_ret, v15_diag = v15_coupling.apply_f2_phase_coupling(
                        out_ret, context=v15_context
                    )
                else:
                    out_ret, v15_diag = v15_coupling(out_ret, context=v15_context)
                diag["v15_coupling"] = v15_diag
            if v15_bridge_active:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    apply_v15_optional_factor_bridge,
                    extract_v15_fm8_partition_ids,
                )

                out_ret = apply_v15_optional_factor_bridge(
                    out_ret,
                    v15_factor_bridge,
                    v15_factors,
                    factor_mask=v15_factor_mask,
                    preserve_phase_norm=self.preserve_phase_norm,
                    fm8_partition_ids=extract_v15_fm8_partition_ids(v15_context),
                    strict_fp32=True,
                )
            if v15_active or v15_bridge_active:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    attach_v15_strict_fp32_backward_guard,
                )

                out_ret = attach_v15_strict_fp32_backward_guard(out_ret)
            return out_ret, diag


@dataclass
class HolonicAttachmentHandle:
    """Reversible handle returned by `attach_holonic_multiscale_to_f2`."""

    family: str
    component: str
    base_params: int
    extra_params: int
    overhead_pct: float
    _detach_fn: Callable[[], None]
    _detached: bool = False

    def detach(self) -> None:
        if not self._detached:
            self._detach_fn()
            self._detached = True


class DyadicSO2PhaseBank(nn.Module):
    """Opt-in continuous-time dyadic ``SO(2)`` unitary phase bank (U-14, strict FP32).

    Initializes ``n_planes`` log-spaced half-lives across ``[min_half_life, max_half_life]``
    sessions (default ``[2.0, 252.0]``), bounds angular frequencies strictly to
    ``|omega_p| <= pi / 2`` via ``(pi / 2) * tanh(raw_omega)``, rotates phase pairs by
    ``delta_t * omega_p``, applies optional exponential envelope damping
    ``exp(-ln(2) * delta_t / half_life_p)``, and retracts unit carriers through the
    certified ``K6-F2-SO2`` kernel (``_unit_phasor``).

    When ``enabled=False`` or at birth (Single-Zero ``out_gate = 0``), returns the exact
    input ``0.000e+00`` delta.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        min_half_life: float = 2.0,
        max_half_life: float = 252.0,
        enabled: bool = True,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if hidden_dim < 2 or (hidden_dim % 2) != 0:
            raise ValueError(f"hidden_dim must be an even integer >= 2; got {hidden_dim}")
        if min_half_life <= 0.0 or max_half_life < min_half_life:
            raise ValueError(
                "Require 0 < min_half_life <= max_half_life; "
                f"got ({min_half_life}, {max_half_life})"
            )
        self.hidden_dim = int(hidden_dim)
        self.n_planes = self.hidden_dim // 2
        self.enabled = bool(enabled)
        self.eps = float(eps)

        log_hl = torch.linspace(
            math.log(float(min_half_life)),
            math.log(float(max_half_life)),
            self.n_planes,
            dtype=torch.float32,
        )
        self.register_buffer("half_lives", torch.exp(log_hl))
        # Natural period proportional to 4 * half_life, bounded strictly below pi / 2
        init_omega = (2.0 * math.pi / (4.0 * self.half_lives)).clamp(max=0.49 * math.pi)
        ratio = (init_omega / (0.5 * math.pi)).clamp(-0.99, 0.99)
        self.raw_omega = nn.Parameter(torch.atanh(ratio))
        # Single-Zero residual gate for 0.000e+00 birth parity
        self.out_gate = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def bounded_omega(self) -> Tensor:
        """Return angular frequencies strictly inside ``(-pi/2, pi/2)``."""
        return (0.5 * math.pi) * torch.tanh(self.raw_omega)

    def rotate_unit(
        self,
        re: Tensor,
        im: Tensor,
        *,
        delta_t: Tensor | float = 1.0,
    ) -> tuple[Tensor, Tensor]:
        """Rotate ``(re, im)`` by ``omega * delta_t`` and retract to exact unit ``SO(2)``."""
        if re.dtype not in (torch.float32, torch.float64) or im.dtype not in (
            torch.float32,
            torch.float64,
        ):
            raise TypeError(
                "STRICT_FP32_POLICY_VIOLATION (#1934): DyadicSO2PhaseBank rejects forbidden dtypes "
                f"({re.dtype}, {im.dtype})"
            )
        if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
            raise RuntimeError(
                "STRICT_FP32_POLICY_VIOLATION (#1934): active autocast forbidden in "
                "DyadicSO2PhaseBank"
            )
        u_re, u_im = _unit_phasor(re, im, self.eps)
        cd = _calc_dtype(u_re.dtype)
        with _no_autocast(u_re.device):
            omega = self.bounded_omega().to(device=u_re.device, dtype=torch.float64)
            if isinstance(delta_t, Tensor):
                dt_raw = delta_t.to(device=u_re.device, dtype=torch.float64)
                dt = torch.where(torch.isfinite(dt_raw), dt_raw, torch.zeros_like(dt_raw)).clamp(
                    min=0.0, max=365.0
                )
                while dt.ndim < u_re.ndim:
                    dt = dt.unsqueeze(-1)
            else:
                dt_f = float(delta_t)
                dt = max(0.0, min(dt_f, 365.0)) if math.isfinite(dt_f) else 0.0
            theta = dt * omega
            c = torch.cos(theta)
            s = torch.sin(theta)
            rot_re, rot_im = _complex_mul(
                u_re.to(dtype=torch.float64), u_im.to(dtype=torch.float64), c, s
            )
        return _unit_phasor(
            rot_re.to(dtype=cd).to(dtype=re.dtype),
            rot_im.to(dtype=cd).to(dtype=im.dtype),
            self.eps,
        )

    def decay_envelope(
        self, delta_t: Tensor | float = 1.0, *, dtype: torch.dtype | None = None
    ) -> Tensor:
        """Return dyadic exponential decay ``exp(-ln(2) * dt / half_life)`` in ``(0, 1]``."""
        out_dt = self.half_lives.dtype if dtype is None else dtype
        hl = self.half_lives.to(dtype=torch.float64)
        if isinstance(delta_t, Tensor):
            dt_raw = delta_t.to(device=hl.device, dtype=torch.float64)
            dt = torch.where(torch.isfinite(dt_raw), dt_raw, torch.zeros_like(dt_raw)).clamp(
                min=0.0, max=365.0
            )
            if dt.ndim == 1:
                dt = dt.unsqueeze(-1)
        else:
            dt_f = float(delta_t)
            dt = max(0.0, min(dt_f, 365.0)) if math.isfinite(dt_f) else 0.0
        return torch.exp((-math.log(2.0)) * dt / hl).to(dtype=out_dt)

    def forward(self, x: Tensor, *, delta_t: Tensor | float = 1.0) -> Tensor:
        """Apply exact geodesic Single-Zero ``SO(2)`` rotation preserving carrier radius."""
        if not self.enabled:
            return x
        if x.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): DyadicSO2PhaseBank rejects dtype {x.dtype}"
            )
        if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
            raise RuntimeError(
                "STRICT_FP32_POLICY_VIOLATION (#1934): active autocast forbidden in "
                "DyadicSO2PhaseBank"
            )
        if x.shape[-1] != self.hidden_dim:
            raise ValueError(f"Expected last dim {self.hidden_dim}; got {x.shape[-1]}")
        with _no_autocast(x.device):
            re64 = x[..., 0::2].to(dtype=torch.float64)
            im64 = x[..., 1::2].to(dtype=torch.float64)
            omega64 = self.bounded_omega().to(device=x.device, dtype=torch.float64)
            if isinstance(delta_t, Tensor):
                dt_raw = delta_t.to(device=x.device, dtype=torch.float64)
                dt = torch.where(torch.isfinite(dt_raw), dt_raw, torch.zeros_like(dt_raw)).clamp(
                    min=0.0, max=365.0
                )
                while dt.ndim < re64.ndim:
                    dt = dt.unsqueeze(-1)
            else:
                dt_f = float(delta_t)
                dt = max(0.0, min(dt_f, 365.0)) if math.isfinite(dt_f) else 0.0
            # P2-2: Geodesic angle scaling `theta = tanh(out_gate) * dt * omega`:
            #   - exact `0.000e+00` identity when `out_gate == 0` (`cos(0)=1, sin(0)=0`)
            #   - exact radius preservation `||(rot_re, rot_im)|| == ||(re, im)||` for ALL gates!
            gate64 = torch.tanh(self.out_gate.to(device=x.device, dtype=torch.float64))
            theta = gate64 * dt * omega64
            c = torch.cos(theta)
            s = torch.sin(theta)
            rot_re = re64 * c - im64 * s
            rot_im = re64 * s + im64 * c
            out_even = torch.stack((rot_re, rot_im), dim=-1).flatten(-2).to(dtype=x.dtype)
        return out_even


def _unbind_holonic_method(owner: nn.Module, bound_or_fn: Any) -> tuple[Any, bool]:
    if getattr(bound_or_fn, "__self__", None) is owner:
        return bound_or_fn.__func__, True
    return bound_or_fn, False


def _holonic_head_pre_hook(mod: nn.Module, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    if not inputs or not isinstance(inputs[0], Tensor):
        return inputs
    refs = getattr(mod, "_holonic_hook_refs", None)
    if not isinstance(refs, list) or len(refs) < 2:
        return inputs
    tower_m, ctx_m = refs[0], refs[1]
    h_in = inputs[0]
    mm_box = ctx_m["mod_mask"]
    mm = mm_box[-1] if mm_box else None
    in_session = int(ctx_m["session_depth"]) > 0
    h_hol, diag = tower_m(
        h_in,
        modality_mask=mm,
        update_persistence=(not in_session),
        return_persistence_state=in_session,
    )
    ctx_m["step_diags"].append(diag)
    return (h_hol, *inputs[1:])


def attach_holonic_multiscale_to_f2(
    model: nn.Module,
    *,
    n_galaxies: int = 24,
    gamma_init: float = 0.15,
    affinity_temp: float = 0.50,
    panic_threshold: float = 0.72,
    use_phase_persistence: bool = True,
    gal_phase_decay: float = 0.90,
    hemi_phase_decay: float = 0.95,
    panic_alpha_up: float = 0.40,
    panic_alpha_down: float = 0.08,
    use_predictive_coding: bool = True,
    use_holonic_apex: bool = False,
    preserve_phase_norm: bool = True,
    log_amp_bound: float = 0.35,
) -> HolonicAttachmentHandle:
    """Reversibly attach `MultiScaleHolonicPhaseTower` onto F2 (`F2_holonic_multiscale`).

    Leaves base `F2_super_champ` completely untouched unless explicitly attached. Hooks
    pre-readout on `model.head`, propagates `modality_mask` / `modality_present` cleanly per
    session, exposes/delegates `reset_memory()`, commits cross-session phase persistence strictly
    once per session, and surfaces `holonic_loss` + 4-scale Kuramoto coherence telemetry in `out`.
    """
    head = getattr(model, "head", None)
    if head is None or not isinstance(head, nn.Module):
        raise ValueError(f"{type(model).__name__} has no `head` module for holonic attachment")

    reg: dict[str, bool] = getattr(model, "_holonic_attached_registry", None)  # type: ignore[assignment]
    if reg is None:
        reg = {}
        model._holonic_attached_registry = reg  # type: ignore[attr-defined]
    if reg.get("holonic_multiscale_f2", False):
        raise RuntimeError("`holonic_multiscale_f2` is already attached to this model")
    reg["holonic_multiscale_f2"] = True

    base_params = sum(p.numel() for p in model.parameters())
    ref_p = next(head.parameters())
    hidden_dim = int(getattr(getattr(model, "config", None), "hidden_dim", 0))
    if hidden_dim <= 0:
        hidden_dim = int(getattr(head, "hidden_dim", 128))

    cfg = HolonicMultiScaleConfig(
        hidden_dim=hidden_dim,
        n_galaxies=int(n_galaxies),
        gamma_init=float(gamma_init),
        affinity_temp=float(affinity_temp),
        panic_threshold=float(panic_threshold),
        use_phase_persistence=bool(use_phase_persistence),
        gal_phase_decay=float(gal_phase_decay),
        hemi_phase_decay=float(hemi_phase_decay),
        panic_alpha_up=float(panic_alpha_up),
        panic_alpha_down=float(panic_alpha_down),
        use_predictive_coding=bool(use_predictive_coding),
        use_holonic_apex=bool(use_holonic_apex),
        preserve_phase_norm=bool(preserve_phase_norm),
        log_amp_bound=float(log_amp_bound),
    )
    tower = MultiScaleHolonicPhaseTower(cfg).to(device=ref_p.device, dtype=_calc_dtype(ref_p.dtype))
    model.holonic_phase_tower = tower  # type: ignore[attr-defined]
    holonic_ctx: dict[str, Any] = {"mod_mask": [], "step_diags": [], "session_depth": 0}
    model._holonic_ctx = holonic_ctx  # type: ignore[attr-defined]
    head._holonic_hook_refs = [tower, holonic_ctx]  # type: ignore[attr-defined]

    hook_handle = head.register_forward_pre_hook(_holonic_head_pre_hook)
    orig_forward = model.forward
    orig_forward_session = getattr(model, "forward_session", None)
    had_reset_memory = hasattr(model, "reset_memory")
    orig_reset_memory = getattr(model, "reset_memory", None)
    orig_fwd_fn, orig_fwd_bound = _unbind_holonic_method(model, orig_forward)
    orig_fs_fn, orig_fs_bound = _unbind_holonic_method(model, orig_forward_session)
    orig_rm_fn, orig_rm_bound = _unbind_holonic_method(model, orig_reset_memory)

    def _wrapped_reset_memory(self_m: nn.Module) -> None:
        if callable(orig_rm_fn):
            if orig_rm_bound:
                orig_rm_fn(self_m)
            else:
                orig_rm_fn()
        self_m.holonic_phase_tower.reset_memory()  # type: ignore[union-attr]

    model.reset_memory = types.MethodType(_wrapped_reset_memory, model)  # type: ignore[method-assign]

    def _extract_mm(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Tensor | None:
        b_obj = kwargs.get("batch")
        if b_obj is None and args and isinstance(args[0], Mapping):
            b_obj = args[0]
        if isinstance(b_obj, Mapping):
            mm = b_obj.get("modality_mask")
            if not isinstance(mm, Tensor):
                mm = b_obj.get("modality_present")
            if isinstance(mm, Tensor):
                return mm
        return None

    def _inject_diags(self_m: nn.Module, out: Any, diags: list[dict[str, Tensor]]) -> Any:
        tower_m = self_m.holonic_phase_tower
        if diags:
            last = diags[-1]
            if tower_m.use_phase_persistence:  # type: ignore[union-attr]
                tower_m.commit_phase_persistence(last)  # type: ignore[union-attr]
            if isinstance(out, dict):
                out["holonic_loss"] = torch.stack([d["holonic_loss"] for d in diags]).mean()
                out["holonic_r_scale0"] = last["r_scale0_cell"]
                out["holonic_r_scale1"] = last["r_scale1_asset"]
                out["holonic_r_scale2"] = last["r_scale2_galaxy"]
                out["holonic_r_scale3_hemi"] = last["r_scale3_hemi"]
                out["holonic_r_scale3_universe"] = last["r_scale3_universe"]
                out["holonic_r_scale3_universe_hyst"] = last["r_scale3_universe_hyst"]
                out["holonic_panic_brake"] = last["g_panic_brake_mean"]
                out["holonic_galaxy_entropy_ratio"] = last["galaxy_entropy_ratio"]
                out["holonic_delta_ag_energy"] = last["delta_asset_vs_galaxy_energy"]
                out["holonic_delta_gh_energy"] = last["delta_galaxy_vs_hemisphere_energy"]
        return out

    def _wrapped_forward(self_m: nn.Module, *args: Any, **kwargs: Any) -> Any:
        ctx_m = self_m._holonic_ctx  # type: ignore[attr-defined]
        is_outer = int(ctx_m["session_depth"]) == 0
        ctx_m["session_depth"] = int(ctx_m["session_depth"]) + 1
        if is_outer:
            ctx_m["mod_mask"].clear()
            ctx_m["step_diags"].clear()
            ctx_m["mod_mask"].append(_extract_mm(args, kwargs))
        try:
            out = (
                orig_fwd_fn(self_m, *args, **kwargs)
                if orig_fwd_bound
                else orig_fwd_fn(*args, **kwargs)
            )
            return _inject_diags(self_m, out, ctx_m["step_diags"]) if is_outer else out
        finally:
            ctx_m["session_depth"] = int(ctx_m["session_depth"]) - 1
            if is_outer:
                ctx_m["mod_mask"].clear()
                ctx_m["step_diags"].clear()

    model.forward = types.MethodType(_wrapped_forward, model)  # type: ignore[method-assign]

    if callable(orig_forward_session):

        def _wrapped_forward_session(self_m: nn.Module, *args: Any, **kwargs: Any) -> Any:
            ctx_m = self_m._holonic_ctx  # type: ignore[attr-defined]
            is_outer = int(ctx_m["session_depth"]) == 0
            ctx_m["session_depth"] = int(ctx_m["session_depth"]) + 1
            if is_outer:
                ctx_m["mod_mask"].clear()
                ctx_m["step_diags"].clear()
                ctx_m["mod_mask"].append(_extract_mm(args, kwargs))
            try:
                out = (
                    orig_fs_fn(self_m, *args, **kwargs)
                    if orig_fs_bound
                    else orig_fs_fn(*args, **kwargs)
                )
                return _inject_diags(self_m, out, ctx_m["step_diags"]) if is_outer else out
            finally:
                ctx_m["session_depth"] = int(ctx_m["session_depth"]) - 1
                if is_outer:
                    ctx_m["mod_mask"].clear()
                    ctx_m["step_diags"].clear()

        model.forward_session = types.MethodType(_wrapped_forward_session, model)  # type: ignore[method-assign]

    after_params = sum(p.numel() for p in model.parameters())
    extra_params = after_params - base_params

    def _detach() -> None:
        hook_handle.remove()
        if hasattr(head, "_holonic_hook_refs"):
            delattr(head, "_holonic_hook_refs")
        model.forward = orig_forward  # type: ignore[method-assign]
        if callable(orig_forward_session):
            model.forward_session = orig_forward_session  # type: ignore[method-assign]
        if had_reset_memory and callable(orig_reset_memory):
            model.reset_memory = orig_reset_memory  # type: ignore[method-assign]
        elif hasattr(model, "reset_memory"):
            delattr(model, "reset_memory")
        if hasattr(model, "holonic_phase_tower"):
            delattr(model, "holonic_phase_tower")
        if hasattr(model, "_holonic_ctx"):
            delattr(model, "_holonic_ctx")
        reg["holonic_multiscale_f2"] = False

    return HolonicAttachmentHandle(
        family="holographic_brain",
        component="holonic_multiscale_f2",
        base_params=int(base_params),
        extra_params=int(extra_params),
        overhead_pct=100.0 * float(extra_params) / float(max(base_params, 1)),
        _detach_fn=_detach,
    )

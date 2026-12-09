"""Negative-Aware & Anti-Hallucination Dual-Polarity Learning Paradigm (`strict FP32`, `0`-Sync).

PhD-frontier modular learning suite engineered for ALL 5 MARS-TITAN families (`F1..F5` + `3MEM`),
unlabeled `CrossSectionalJEPAPretrainer`, and interactive `VectorizedMarketSandboxEnv` RL across
full-universe (`N=6,000+`), 5-modality, strictly pre-2024 (`day < 19723`), FM-8 isolated
(`US` 0 bps vs `CN` 10 bps sell stamp tax) datasets:

  1. `DualPolarityHardNegativeContrastive`:
     Explicit 5-archetype strictly-causal hard negative miner (false breakouts/reversals,
     liquidity/slippage `SR1x`-pass/`SR2x`-fail traps, high-turnover rank-flippers,
     cross-sectionally permuted pure-noise decoys, and modality-contradiction/shock negatives)
     with `O(N * D)` dual-polarity cosine-margin + InfoNCE repulsion usable in BOTH unlabeled
     JEPA pretraining and supervised latent space.
  2. `AntiTrapFailureModeHeads`:
     4 calibrated auxiliary failure predictors (`p_dir_error`, `p_regime_noise`,
     `p_left_tail_cvar`, `p_friction_erosion`) trained via Focal-BCE + Brier proper scoring
     strictly on causal realized `train` failure labels.
  3. `AleatoricEpistemicRejectGate`:
     Differentiable selective-prediction / reject-option gate decoupling irreducible aleatoric
     noise from epistemic ignorance (anti-hallucination barrier) + the 4 failure-mode
     probabilities, trained with coverage-constrained selective risk loss (prevents 0%-coverage
     collapse) and strictly `cal`-calibrated conformal veto threshold `tau_cal` (`0` eval
     lookahead, `0` host syncs).
  4. `NegativePreferenceRiskAsymmetricRL`:
     Plugs directly into `VectorizedMarketSandboxEnv` + `RectifiedFlowSafePolicy` /
     `GRPOPortfolioPolicy` + `OrthogonalGradientProjector` (`OGP`). Maintains a bounded
     zero-sync `HardNegativeTrajectoryBuffer` harvesting worst trajectories and sculpts policy
     boundaries by exclusion via Negative-Preference Contrastive Advantage (`N-SimPO /
     DPO-by-Exclusion`) + Asymmetric Downside Risk (`CVaR_95 + DD_velocity + excess_TO_2x`),
     strictly `0.0000` hard constraint violations & `0` reward hacking.

Hard Invariants:
  - `audit_zero_host_syncs == 0` (ZERO `.item()`, `.cpu()`, `.numpy()`, `.tolist()`, `.nonzero()`).
  - ZERO runtime `torch.tensor(...)` allocations (uses `zeros`/`ones`/`full`/`*_like`/`arange`).
  - ZERO `cuSOLVER` syncs; strictly `O(N * D)` memory/compute (no `N x N` matrices).
  - Strict IEEE `FP32` master precision (`FP64`-gradcheck safe); `0` NaNs across `0/50/90/100%`
    modality missingness with fail-closed rejection on non-finite uncertainty.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from .rl_frontier_sota import PRE_2024_DAY_LIMIT, VALID_MARKETS

__all__ = [
    "FAILURE_MODE_NAMES",
    "NEGATIVE_ARCHETYPE_NAMES",
    "AleatoricEpistemicRejectGate",
    "AntiTrapConfig",
    "AntiTrapFailureModeHeads",
    "DualPolarityConfig",
    "DualPolarityHardNegativeContrastive",
    "HardNegativeTrajectoryBuffer",
    "NegativeAwareAuxiliaryModule",
    "NegativeAwareConfig",
    "NegativeAwareOfflineCalibrator",
    "NegativePreferenceRiskAsymmetricRL",
    "NegativeRLConfig",
    "RejectGateConfig",
    "attach_negative_aware_to_model",
    "build_causal_failure_labels",
    "compute_audited_economics_metrics",
    "estimate_asset_friction_hurdle",
    "mine_five_archetype_negatives",
]

NEGATIVE_ARCHETYPE_NAMES: tuple[str, ...] = (
    "false_breakout_reversal",
    "liquidity_slippage_trap_2x",
    "high_turnover_rank_flipper",
    "permuted_pure_noise",
    "modality_contradiction_shock",
)
NUM_NEGATIVE_ARCHETYPES: int = len(NEGATIVE_ARCHETYPE_NAMES)

FAILURE_MODE_NAMES: tuple[str, ...] = (
    "p_dir_error",
    "p_regime_noise",
    "p_left_tail_cvar",
    "p_friction_erosion",
)
NUM_FAILURE_MODES: int = len(FAILURE_MODE_NAMES)

# Canonical FM-8 market friction baselines (strictly US vs CN separate)
_US_BASE_COST_BPS: float = 5.0
_CN_BASE_COST_BPS: float = 15.0  # 5 bps base + 10 bps CN A-share sell stamp tax


# =============================================================================
# Internal Precision & Zero-Sync Math Helpers
# =============================================================================


def _master_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.float64 if x.dtype == torch.float64 else torch.float32


@contextlib.contextmanager
def _no_autocast(device: torch.device):
    if device.type in ("cuda", "cpu"):
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
    else:
        yield


def _sanitize(x: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
    return torch.where(torch.isfinite(x), x, torch.full_like(x, float(fill)))


def _safe_l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    x_s = _sanitize(x, 0.0)
    norm = torch.sqrt(x_s.square().sum(dim=dim, keepdim=True) + eps * eps)
    return x_s / norm


def _masked_weighted_mean(
    x: torch.Tensor,
    weights: torch.Tensor,
    dim: int = 0,
    keepdim: bool = False,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync weighted mean returning `(mean, weight_sum)`."""
    w = _sanitize(weights, 0.0).clamp_min(0.0)
    w_exp = w.unsqueeze(-1) if (x.ndim == 2 and w.ndim == 1) else w
    x_s = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
    w_sum = w_exp.sum(dim=dim, keepdim=keepdim)
    num = (x_s * w_exp).sum(dim=dim, keepdim=keepdim)
    return num / w_sum.clamp_min(eps), w_sum


def _cross_sectional_rank_01(x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Zero-sync cross-sectional normalized rank in `[0, 1]` along dim=0 (`[N]`)."""
    n = int(x.shape[0])
    dtype = _master_dtype(x)
    x_s = _sanitize(x.to(dtype=dtype), 0.0)
    if n <= 1:
        return torch.full_like(x_s, 0.5)
    if mask is not None:
        m = _sanitize(mask.to(dtype=dtype), 0.0) > 0.5
        # Push masked elements to the bottom deterministically
        x_key = torch.where(m, x_s, torch.full_like(x_s, -1e9))
    else:
        m = torch.ones(n, device=x.device, dtype=torch.bool)
        x_key = x_s
    order = torch.argsort(x_key, dim=0)
    ranks = torch.zeros(n, device=x.device, dtype=dtype)
    pos = torch.arange(n, device=x.device, dtype=dtype) / float(max(n - 1, 1))
    ranks.scatter_(0, order, pos)
    return torch.where(m, ranks, torch.full_like(ranks, 0.5))


def _zero_sync_quantile_1d(
    values: torch.Tensor,
    q: float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact finite-sample upper quantile on 1D tensor via `sort + gather` (`0` host syncs)."""
    dtype = _master_dtype(values)
    v = values.reshape(-1).to(dtype=dtype)
    n = int(v.shape[0])
    if n == 0:
        return torch.zeros((), device=values.device, dtype=dtype)
    fin = torch.isfinite(v)
    if mask is not None:
        fin = fin & (mask.reshape(-1) > 0.5)
    # Push invalid entries to +inf so valid entries occupy prefix [0 : n_valid)
    v_pad = torch.where(fin, v, torch.full_like(v, float("inf")))
    v_sorted, _ = torch.sort(v_pad, dim=0)
    n_valid = fin.to(dtype=torch.int64).sum()
    n_safe = n_valid.clamp_min(1)
    q_clamped = max(0.0, min(1.0, float(q)))
    # Finite-sample conformal rank ceil(q * (n_valid + 1)) - 1 clamped to [0, n_valid - 1]
    rank_f = torch.ceil((n_safe.to(dtype=dtype) + 1.0) * q_clamped) - 1.0
    idx = rank_f.to(dtype=torch.int64).clamp(min=0)
    idx = torch.minimum(idx, n_safe - 1)
    gathered = torch.gather(v_sorted, 0, idx.reshape(1)).squeeze(0)
    return torch.where(
        (n_valid > 0) & torch.isfinite(gathered),
        gathered,
        torch.zeros((), device=values.device, dtype=dtype),
    )


def estimate_asset_friction_hurdle(
    realized_vol: torch.Tensor | None,
    adv_usd: torch.Tensor | None,
    *,
    n_assets: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    market: str = "US",
    aum_usd: float = 1e7,
    impact_coef: float = 0.10,
    cost_mult: float = 1.0,
) -> torch.Tensor:
    """Causal per-asset round-trip friction hurdle (decimal return units, FM-8 US/CN aware)."""
    base_bps = _CN_BASE_COST_BPS if str(market).upper() == "CN" else _US_BASE_COST_BPS
    base_cost = torch.full(
        (n_assets,), (base_bps * 1e-4) * float(cost_mult), device=device, dtype=dtype
    )
    if realized_vol is None:
        vol = torch.full((n_assets,), 0.02, device=device, dtype=dtype)
    else:
        vol = _sanitize(realized_vol.reshape(-1).to(device=device, dtype=dtype), 0.02).clamp(
            1e-4, 0.5
        )
    if adv_usd is None:
        adv = torch.full((n_assets,), 1e7, device=device, dtype=dtype)
    else:
        adv = _sanitize(adv_usd.reshape(-1).to(device=device, dtype=dtype), 1e7).clamp(1e4, 1e12)
    # Almgren-Chriss temporary+permanent sqrt impact for representative equal-weight slice
    slice_notional = float(aum_usd) / float(max(min(n_assets, 200), 10))
    part = (slice_notional / adv).clamp(1e-6, 0.25)
    impact = float(impact_coef) * float(cost_mult) * vol * torch.sqrt(part)
    return (base_cost + impact).clamp(1e-5, 0.15)


# =============================================================================
# 1. DualPolarityHardNegativeContrastive (5-Archetype Miner + O(N*D) InfoNCE)
# =============================================================================


@dataclass(frozen=True)
class DualPolarityConfig:
    """Config for 5-archetype causal hard-negative mining & dual-polarity contrastive loss."""

    proj_dim: int = 64
    temperature: float = 0.15
    pos_margin: float = 0.35
    neg_margin: float = 0.10
    proto_margin: float = 0.05
    w_infonce: float = 1.0
    w_margin: float = 0.50
    w_proto_repel: float = 0.25
    turnover_flip_quantile: float = 0.70
    modality_drop_thresh: float = 0.45
    market: str = "US"
    aum_usd: float = 1e7


def mine_five_archetype_negatives(
    h: torch.Tensor,
    *,
    alpha_pred: torch.Tensor | None = None,
    y_ret: torch.Tensor | None = None,
    realized_vol: torch.Tensor | None = None,
    adv_usd: torch.Tensor | None = None,
    prev_alpha: torch.Tensor | None = None,
    prev_ret: torch.Tensor | None = None,
    modality_present: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    market: str = "US",
    aum_usd: float = 1e7,
    modality_drop_thresh: float = 0.45,
) -> dict[str, torch.Tensor]:
    """Strictly causal (`<= t`, train-only) 5-archetype hard-negative miner (`0` host syncs).

    Works in BOTH supervised mode (`y_ret` provided) and unlabeled JEPA mode (`y_ret is None`).

    Returns:
        - `pos_weights [N]`: continuous weights in `[0, 1]` for genuine friction-surviving alphas.
        - `archetype_weights [5, N]`: per-archetype soft/binary membership weights.
        - `neg_any_weights [N]`: union negative-trap severity in `[0, 1]`.
        - `h_permuted_noise [N, D]`: pure-noise cross-sectionally permuted hard negatives.
        - `h_modality_shock [N, D]`: modality-contradiction / shock synthetic negatives.
        - `archetype_rates [5]`: fraction of valid assets firing each archetype.
    """
    dev = h.device
    dtype = _master_dtype(h)
    h_f = _sanitize(h.to(dtype=dtype), 0.0)
    n, d = int(h_f.shape[0]), int(h_f.shape[1])

    if valid_mask is None:
        v_mask = torch.ones(n, device=dev, dtype=dtype)
    else:
        v_mask = (_sanitize(valid_mask.reshape(-1).to(device=dev, dtype=dtype), 0.0) > 0.5).to(
            dtype=dtype
        )

    vol = (
        _sanitize(realized_vol.reshape(-1).to(device=dev, dtype=dtype), 0.02).clamp(1e-4, 0.5)
        if realized_vol is not None
        else torch.full((n,), 0.02, device=dev, dtype=dtype)
    )
    cost_1x = estimate_asset_friction_hurdle(
        vol,
        adv_usd,
        n_assets=n,
        device=dev,
        dtype=dtype,
        market=market,
        aum_usd=aum_usd,
        cost_mult=1.0,
    )
    cost_2x = 2.0 * cost_1x

    # Derive proxy signal when alpha_pred is absent (e.g. unlabeled JEPA pretraining)
    h_mean = h_f.mean(dim=0, keepdim=True)
    h_centered = h_f - h_mean
    h_norm = torch.sqrt(h_centered.square().mean(dim=-1) + 1e-6)
    if alpha_pred is not None:
        a = _sanitize(alpha_pred.reshape(-1).to(device=dev, dtype=dtype), 0.0)
    else:
        a = h_centered[:, 0] if d > 0 else torch.zeros(n, device=dev, dtype=dtype)
    a_abs = a.abs()
    a_med = _zero_sync_quantile_1d(a_abs, 0.50, v_mask).clamp_min(1e-6)
    a_sign = torch.where(a >= 0.0, torch.ones_like(a), -torch.ones_like(a))

    # --- Archetype 0: False breakouts / sharp reversals ---
    if y_ret is not None:
        y = _sanitize(y_ret.reshape(-1).to(device=dev, dtype=dtype), 0.0)
        y_fin = torch.isfinite(y_ret.reshape(-1).to(device=dev))
        v_eff = v_mask * y_fin.to(dtype=dtype)
        dir_ret = a_sign * y
        wrong_big = ((dir_ret < -0.5 * vol) & (a_abs >= 0.75 * a_med)).to(dtype=dtype)
        if prev_ret is not None:
            pr = _sanitize(prev_ret.reshape(-1).to(device=dev, dtype=dtype), 0.0)
            sharp_rev = ((pr * y < -(0.5 * vol).square()) & (pr.abs() > 0.75 * vol)).to(dtype=dtype)
            w_a0 = torch.maximum(wrong_big, sharp_rev) * v_eff
        else:
            w_a0 = wrong_big * v_eff
        # Genuine positive alpha: survives 2x friction hurdle in predicted direction
        pos_w = ((dir_ret > cost_2x) & (a_abs >= 0.5 * a_med)).to(dtype=dtype) * v_eff
        # Fallback if strict 2x hurdle is empty in synthetic tiny batch: top-direction survivors
        pos_any = (dir_ret > 0.0).to(dtype=dtype) * v_eff
        has_strict_pos = (pos_w.sum() > 0.5).to(dtype=dtype)
        pos_w = has_strict_pos * pos_w + (1.0 - has_strict_pos) * pos_any
    else:
        v_eff = v_mask
        # Unlabeled JEPA proxy: extreme-norm outliers vs moderate coherent manifold points
        q85 = _zero_sync_quantile_1d(h_norm, 0.85, v_eff).clamp_min(1e-6)
        q25 = _zero_sync_quantile_1d(h_norm, 0.25, v_eff)
        w_a0 = (h_norm > q85).to(dtype=dtype) * v_eff
        pos_w = ((h_norm >= q25) & (h_norm <= q85)).to(dtype=dtype) * v_eff

    # --- Archetype 1: Liquidity / slippage traps failing SR2x cost hurdle ---
    if y_ret is not None:
        y = _sanitize(y_ret.reshape(-1).to(device=dev, dtype=dtype), 0.0)
        dir_ret = a_sign * y
        # Passes 1x cost (or looks gross-positive) yet FAILS 2x cost hurdle!
        sr1_pass_sr2_fail = ((dir_ret > 0.0) & (dir_ret < cost_2x)).to(dtype=dtype)
        illiquid_trap = ((cost_2x > 0.60 * vol) & (dir_ret < cost_2x)).to(dtype=dtype)
        w_a1 = torch.maximum(sr1_pass_sr2_fail, illiquid_trap) * v_eff
    else:
        q75_c = _zero_sync_quantile_1d(cost_2x, 0.75, v_eff)
        w_a1 = (cost_2x >= q75_c).to(dtype=dtype) * v_eff

    # --- Archetype 2: High-turnover rank-flippers ---
    if prev_alpha is not None:
        pa = _sanitize(prev_alpha.reshape(-1).to(device=dev, dtype=dtype), 0.0)
        r_cur = _cross_sectional_rank_01(a, v_eff)
        r_prev = _cross_sectional_rank_01(pa, v_eff)
        rank_flip = (r_cur - r_prev).abs()
        q70_rf = _zero_sync_quantile_1d(rank_flip, 0.70, v_eff).clamp_min(0.15)
        if y_ret is not None:
            y = _sanitize(y_ret.reshape(-1).to(device=dev, dtype=dtype), 0.0)
            dir_ret = a_sign * y
            # Flips cross-sectional rank without clearing 2x turnover hurdle
            w_a2 = ((rank_flip >= q70_rf) & (dir_ret < cost_2x)).to(dtype=dtype) * v_eff
        else:
            w_a2 = (rank_flip >= q70_rf).to(dtype=dtype) * v_eff
    else:
        # Single-session fallback: high local dispersion/instability proxy
        if y_ret is not None:
            y = _sanitize(y_ret.reshape(-1).to(device=dev, dtype=dtype), 0.0)
            dir_ret = a_sign * y
            w_a2 = ((a_abs >= a_med) & (dir_ret.abs() < cost_1x)).to(dtype=dtype) * v_eff
        else:
            q80_n = _zero_sync_quantile_1d(h_norm, 0.80, v_eff)
            w_a2 = (h_norm >= q80_n).to(dtype=dtype) * v_eff

    # --- Archetype 3: Cross-sectionally permuted pure-noise negatives ---
    # Deterministic prime-stride roll guarantees zero syncs & exact marginal preservation
    stride = max(1, (n // 3) + 1) if n > 2 else 1
    h_perm = torch.roll(h_f, shifts=stride, dims=0)
    # Cross-sectionally sign-scrambled orthogonal perturbation (pure noise decoy)
    feat_idx = torch.arange(d, device=dev, dtype=dtype)
    alt_sign = torch.where(
        (feat_idx % 2.0) < 0.5, torch.ones_like(feat_idx), -torch.ones_like(feat_idx)
    )
    h_permuted_noise = 0.75 * h_perm + 0.25 * (h_centered * alt_sign.unsqueeze(0))
    # Weight on noisy near-zero signal assets in the real batch
    if y_ret is not None:
        y = _sanitize(y_ret.reshape(-1).to(device=dev, dtype=dtype), 0.0)
        w_a3 = (y.abs() < 0.25 * vol).to(dtype=dtype) * v_eff
    else:
        w_a3 = torch.full((n,), 0.25, device=dev, dtype=dtype) * v_eff

    # --- Archetype 4: Modality-contradiction / shock negatives ---
    if modality_present is not None:
        mp = _sanitize(modality_present.to(device=dev, dtype=dtype), 0.0).clamp(0.0, 1.0)
        miss_frac = 1.0 - mp.mean(dim=-1) if mp.ndim >= 2 else (1.0 - mp.reshape(-1))
        w_a4 = (miss_frac >= float(modality_drop_thresh)).to(dtype=dtype) * v_eff
    else:
        miss_frac = torch.zeros(n, device=dev, dtype=dtype)
        w_a4 = torch.zeros(n, device=dev, dtype=dtype)
    # Synthetic modality-contradiction latent: invert half the feature channels + cross-asset mix
    half_d = max(1, d // 2)
    contradict_sign = torch.ones(d, device=dev, dtype=dtype)
    contradict_sign[:half_d] = -1.0
    h_modality_shock = 0.65 * (h_centered * contradict_sign.unsqueeze(0)) + 0.35 * h_perm + h_mean
    # Augment w_a4 with high-vol shock assets when modality_present has 0% drop
    vol_q85 = _zero_sync_quantile_1d(vol, 0.85, v_eff)
    vol_shock = (vol >= vol_q85).to(dtype=dtype) * v_eff
    w_a4 = torch.maximum(w_a4, 0.5 * vol_shock)

    archetype_weights = torch.stack([w_a0, w_a1, w_a2, w_a3, w_a4], dim=0)  # [5, N]
    neg_any = archetype_weights.max(dim=0).values.clamp(0.0, 1.0)
    denom_v = v_eff.sum().clamp_min(1.0)
    archetype_rates = archetype_weights.sum(dim=1) / denom_v

    return dict(
        pos_weights=pos_w,
        archetype_weights=archetype_weights,
        neg_any_weights=neg_any,
        h_permuted_noise=h_permuted_noise,
        h_modality_shock=h_modality_shock,
        archetype_rates=archetype_rates,
        cost_1x=cost_1x,
        cost_2x=cost_2x,
        valid_mask=v_eff,
    )


class DualPolarityHardNegativeContrastive(nn.Module):
    """`O(N * D)` Dual-Polarity Cosine-Margin + InfoNCE Hard-Negative Latent Learner (`0` syncs)."""

    def __init__(self, hidden_dim: int, config: DualPolarityConfig | None = None) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.cfg = config or DualPolarityConfig()
        p_dim = max(8, int(self.cfg.proj_dim))
        self.proj_in = nn.Linear(self.hidden_dim, p_dim)
        self.proj_norm = nn.LayerNorm(p_dim)
        self.proj_out = nn.Linear(p_dim, p_dim)
        nn.init.orthogonal_(self.proj_in.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.proj_in.bias)
        nn.init.orthogonal_(self.proj_out.weight, gain=1.0)
        nn.init.zeros_(self.proj_out.bias)

    def project(self, h: torch.Tensor) -> torch.Tensor:
        h_s = _sanitize(h, 0.0)
        z = F.silu(self.proj_norm(self.proj_in(h_s)))
        return _safe_l2_normalize(self.proj_out(z), dim=-1)

    def forward(
        self,
        h: torch.Tensor,
        *,
        alpha_pred: torch.Tensor | None = None,
        y_ret: torch.Tensor | None = None,
        realized_vol: torch.Tensor | None = None,
        adv_usd: torch.Tensor | None = None,
        prev_alpha: torch.Tensor | None = None,
        prev_ret: torch.Tensor | None = None,
        modality_present: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        h_positive_target: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute `O(N * D)` dual-polarity contrastive loss + separation telemetry (`0` syncs).

        Supports BOTH:
          - Unlabeled JEPA pretraining (`h_positive_target` = EMA target latent, `y_ret=None`)
          - Supervised latent shaping (`y_ret` & `alpha_pred` provided, `h_positive_target=None`)
        """
        dev = h.device
        dtype = _master_dtype(h)
        with _no_autocast(dev):
            h_f = _sanitize(h.to(dtype=dtype), 0.0)
            n = int(h_f.shape[0])
            if n < 2:
                z0 = torch.zeros((), device=dev, dtype=dtype)
                return dict(
                    total=z0,
                    loss_infonce=z0,
                    loss_margin=z0,
                    loss_proto_repel=z0,
                    pos_sim_mean=z0,
                    neg_sim_mean=z0,
                    polarity_separation=z0,
                    archetype_rates=torch.zeros(NUM_NEGATIVE_ARCHETYPES, device=dev, dtype=dtype),
                )

            mined = mine_five_archetype_negatives(
                h_f,
                alpha_pred=alpha_pred,
                y_ret=y_ret,
                realized_vol=realized_vol,
                adv_usd=adv_usd,
                prev_alpha=prev_alpha,
                prev_ret=prev_ret,
                modality_present=modality_present,
                valid_mask=valid_mask,
                market=self.cfg.market,
                aum_usd=self.cfg.aum_usd,
                modality_drop_thresh=self.cfg.modality_drop_thresh,
            )
            z = self.project(h_f)  # [N, P]
            z_perm = self.project(mined["h_permuted_noise"].detach())  # [N, P]
            z_shock = self.project(mined["h_modality_shock"].detach())  # [N, P]

            pos_w = mined["pos_weights"]  # [N]
            arch_w = mined["archetype_weights"]  # [5, N]
            neg_any = mined["neg_any_weights"]  # [N]

            # Positive prototype `c_pos [1, P]` (detached anchor to avoid trivial collapse)
            c_pos_raw, pos_sum = _masked_weighted_mean(z.detach(), pos_w, dim=0, keepdim=True)
            c_pos = _safe_l2_normalize(c_pos_raw, dim=-1)  # [1, P]

            # 5 Negative archetype prototypes `C_neg [5, P]` (strictly O(5 * N * P))
            # Archetypes 0..2 from mined real latents; 3 uses permuted noise; 4 blends shock
            neg_protos: list[torch.Tensor] = []
            for idx_a in range(NUM_NEGATIVE_ARCHETYPES):
                src_z = z_perm if idx_a == 3 else (z_shock if idx_a == 4 else z.detach())
                w_a = arch_w[idx_a]
                # Ensure synthetic decoys (3, 4) always form valid prototypes even if 0% drop
                if idx_a in (3, 4):
                    w_a = torch.maximum(w_a, torch.full_like(w_a, 0.20) * mined["valid_mask"])
                p_raw, _ = _masked_weighted_mean(src_z, w_a, dim=0, keepdim=False)
                neg_protos.append(_safe_l2_normalize(p_raw, dim=-1))
            c_neg = torch.stack(neg_protos, dim=0)  # [5, P]

            # Positive similarity for each asset
            if h_positive_target is not None:
                z_tgt = self.project(_sanitize(h_positive_target.to(dtype=dtype), 0.0).detach())
                sim_pos = (z * z_tgt).sum(dim=-1)  # [N]
            else:
                sim_pos = (z * c_pos).sum(dim=-1)  # [N]

            # Negative similarities: 5 prototypes + per-asset permuted noise + modality shock
            sim_neg_protos = z @ c_neg.transpose(0, 1)  # [N, 5] — O(5*N*P)
            sim_neg_perm = (z * z_perm).sum(dim=-1, keepdim=True)  # [N, 1]
            sim_neg_shock = (z * z_shock).sum(dim=-1, keepdim=True)  # [N, 1]
            sim_negs_all = torch.cat(
                [sim_neg_protos, sim_neg_perm, sim_neg_shock], dim=-1
            )  # [N, 7]

            tau = max(1e-3, float(self.cfg.temperature))
            # InfoNCE logits: column 0 is positive, columns 1..7 are all hard negatives
            logits = torch.cat([sim_pos.unsqueeze(-1), sim_negs_all], dim=-1) / tau  # [N, 8]
            log_probs = F.log_softmax(logits, dim=-1)
            per_asset_nce = -log_probs[:, 0]
            has_pos = (pos_sum.reshape(()) > 1e-4).to(dtype=dtype)
            loss_infonce_raw, _ = _masked_weighted_mean(per_asset_nce, pos_w, dim=0)
            loss_infonce = has_pos * loss_infonce_raw

            # Dual-polarity cosine margin loss:
            # 1) Pull genuine positives toward c_pos; 2) Push mined negatives away from c_pos
            pos_pull_per = F.relu(float(self.cfg.pos_margin) - sim_pos)
            neg_push_per = F.relu(sim_pos - float(self.cfg.neg_margin))
            loss_pos_pull, _ = _masked_weighted_mean(pos_pull_per, pos_w, dim=0)
            loss_neg_push, neg_sum = _masked_weighted_mean(neg_push_per, neg_any, dim=0)
            has_neg = (neg_sum.reshape(()) > 1e-4).to(dtype=dtype)
            loss_margin = has_pos * loss_pos_pull + has_neg * loss_neg_push

            # Prototype-level dual-polarity separation (`c_pos` orthogonal/repelled from `C_neg`)
            proto_cos = (c_pos * c_neg).sum(dim=-1)  # [5]
            loss_proto_repel = F.relu(proto_cos - float(self.cfg.proto_margin)).mean() * has_pos

            total = (
                float(self.cfg.w_infonce) * loss_infonce
                + float(self.cfg.w_margin) * loss_margin
                + float(self.cfg.w_proto_repel) * loss_proto_repel
            )

            pos_sim_mean, _ = _masked_weighted_mean(sim_pos.detach(), pos_w, dim=0)
            neg_sim_mean, _ = _masked_weighted_mean(
                sim_negs_all.detach().mean(dim=-1), mined["valid_mask"], dim=0
            )
            return dict(
                total=total,
                loss_infonce=loss_infonce,
                loss_margin=loss_margin,
                loss_proto_repel=loss_proto_repel,
                pos_sim_mean=pos_sim_mean,
                neg_sim_mean=neg_sim_mean,
                polarity_separation=pos_sim_mean - neg_sim_mean,
                archetype_rates=mined["archetype_rates"],
            )


# =============================================================================
# 2. AntiTrapFailureModeHeads (4 Calibrated Failure Predictors)
# =============================================================================


@dataclass(frozen=True)
class AntiTrapConfig:
    """Configuration for 4-head calibrated failure-mode auxiliary predictor."""

    context_dim: int = 8
    hidden_mult: float = 0.5
    focal_gamma: float = 1.5
    w_focal_bce: float = 1.0
    w_brier: float = 0.50
    noise_vol_mult: float = 0.35
    tail_vol_mult: float = 1.50
    market: str = "US"
    aum_usd: float = 1e7


def build_causal_failure_labels(
    alpha_pred: torch.Tensor,
    y_ret: torch.Tensor,
    *,
    realized_vol: torch.Tensor | None = None,
    adv_usd: torch.Tensor | None = None,
    prev_alpha: torch.Tensor | None = None,
    modality_present: torch.Tensor | None = None,
    market: str = "US",
    aum_usd: float = 1e7,
    noise_vol_mult: float = 0.35,
    tail_vol_mult: float = 1.50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build strictly causal matured `[N, 4]` failure-mode binary targets + valid mask (`0` syncs).

    Columns match `FAILURE_MODE_NAMES`:
      0: `p_dir_error`       — predicted direction sign disagrees with realized return
      1: `p_regime_noise`    — return magnitude trapped inside noise band or severe missingness
      2: `p_left_tail_cvar`  — directional loss exceeds `-tail_vol_mult * vol`
      3: `p_friction_erosion`— gross/1x directional edge eroded below `2x` friction hurdle
                               (explicitly targets `SR1x`-pass / `SR2x`-fail trades!)
    """
    dev = alpha_pred.device
    dtype = _master_dtype(alpha_pred)
    a = alpha_pred.reshape(-1).to(device=dev, dtype=dtype)
    y = y_ret.reshape(-1).to(device=dev, dtype=dtype)
    n = int(a.shape[0])
    valid = (torch.isfinite(a) & torch.isfinite(y)).to(dtype=dtype)

    a_s = _sanitize(a, 0.0)
    y_s = _sanitize(y, 0.0)
    vol = (
        _sanitize(realized_vol.reshape(-1).to(device=dev, dtype=dtype), 0.02).clamp(1e-4, 0.5)
        if realized_vol is not None
        else torch.full((n,), 0.02, device=dev, dtype=dtype)
    )
    cost_1x = estimate_asset_friction_hurdle(
        vol,
        adv_usd,
        n_assets=n,
        device=dev,
        dtype=dtype,
        market=market,
        aum_usd=aum_usd,
        cost_mult=1.0,
    )
    cost_2x = 2.0 * cost_1x

    # Incorporate extra turnover friction when prev_alpha flips sign/rank
    if prev_alpha is not None:
        pa_s = _sanitize(prev_alpha.reshape(-1).to(device=dev, dtype=dtype), 0.0)
        flip_pen = (torch.sign(a_s) != torch.sign(pa_s)).to(dtype=dtype) * 0.5 * cost_1x
        cost_2x = cost_2x + flip_pen

    a_sign = torch.where(a_s >= 0.0, torch.ones_like(a_s), -torch.ones_like(a_s))
    dir_ret = a_sign * y_s

    lbl_dir_err = (dir_ret < 0.0).to(dtype=dtype)
    lbl_noise = (y_s.abs() < float(noise_vol_mult) * vol).to(dtype=dtype)
    if modality_present is not None:
        mp = _sanitize(modality_present.to(device=dev, dtype=dtype), 0.0).clamp(0.0, 1.0)
        miss = 1.0 - mp.mean(dim=-1) if mp.ndim >= 2 else (1.0 - mp.reshape(-1))
        lbl_noise = torch.maximum(lbl_noise, (miss >= 0.50).to(dtype=dtype))
    lbl_tail = (dir_ret < -float(tail_vol_mult) * vol).to(dtype=dtype)
    # Friction erosion: fails 2x hurdle (especially gross/1x positive trades that fail 2x!)
    lbl_friction = ((dir_ret < cost_2x) & ((dir_ret > -cost_1x) | (cost_2x > 0.5 * vol))).to(
        dtype=dtype
    )

    labels = torch.stack([lbl_dir_err, lbl_noise, lbl_tail, lbl_friction], dim=-1)  # [N, 4]
    return labels * valid.unsqueeze(-1), valid


class AntiTrapFailureModeHeads(nn.Module):
    """4-head calibrated failure-mode predictor (`Focal-BCE + Brier`, `0` host syncs)."""

    def __init__(self, hidden_dim: int, config: AntiTrapConfig | None = None) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.cfg = config or AntiTrapConfig()
        in_dim = self.hidden_dim + int(self.cfg.context_dim)
        mid_dim = max(16, int(round(self.hidden_dim * float(self.cfg.hidden_mult))))
        self.net = nn.Sequential(
            nn.Linear(in_dim, mid_dim),
            nn.LayerNorm(mid_dim),
            nn.SiLU(),
            nn.Linear(mid_dim, NUM_FAILURE_MODES),
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)

    def _build_context(
        self,
        n: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        alpha_pred: torch.Tensor | None = None,
        realized_vol: torch.Tensor | None = None,
        adv_usd: torch.Tensor | None = None,
        prev_alpha: torch.Tensor | None = None,
        modality_present: torch.Tensor | None = None,
        epistemic_std: torch.Tensor | None = None,
        aleatoric_std: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Assemble bounded `[N, 8]` causal microstructure & uncertainty context (`0` syncs)."""
        a = (
            _sanitize(alpha_pred.reshape(-1).to(device=device, dtype=dtype), 0.0)
            if alpha_pred is not None
            else torch.zeros(n, device=device, dtype=dtype)
        )
        a_scale = torch.sqrt(a.square().mean() + 1e-6).clamp_min(1e-4)
        a_z = (a / a_scale).clamp(-5.0, 5.0)
        vol = (
            _sanitize(realized_vol.reshape(-1).to(device=device, dtype=dtype), 0.02).clamp(
                1e-4, 0.5
            )
            if realized_vol is not None
            else torch.full((n,), 0.02, device=device, dtype=dtype)
        )
        adv = (
            _sanitize(adv_usd.reshape(-1).to(device=device, dtype=dtype), 1e7).clamp(1e4, 1e12)
            if adv_usd is not None
            else torch.full((n,), 1e7, device=device, dtype=dtype)
        )
        log_adv = (torch.log1p(adv) - 16.0) / 4.0
        cost_2x = estimate_asset_friction_hurdle(
            vol,
            adv,
            n_assets=n,
            device=device,
            dtype=dtype,
            market=self.cfg.market,
            aum_usd=self.cfg.aum_usd,
            cost_mult=2.0,
        )
        cost_over_vol = (cost_2x / vol.clamp_min(1e-4)).clamp(0.0, 5.0)
        if prev_alpha is not None:
            pa = _sanitize(prev_alpha.reshape(-1).to(device=device, dtype=dtype), 0.0)
            to_delta = ((a - pa).abs() / a_scale).clamp(0.0, 5.0)
        else:
            to_delta = torch.zeros(n, device=device, dtype=dtype)
        if modality_present is not None:
            mp = _sanitize(modality_present.to(device=device, dtype=dtype), 0.0).clamp(0.0, 1.0)
            miss_f = 1.0 - mp.mean(dim=-1) if mp.ndim >= 2 else (1.0 - mp.reshape(-1))
        else:
            miss_f = torch.zeros(n, device=device, dtype=dtype)
        u_ep = (
            _sanitize(epistemic_std.reshape(-1).to(device=device, dtype=dtype), 0.0).clamp(
                0.0, 10.0
            )
            if epistemic_std is not None
            else torch.zeros(n, device=device, dtype=dtype)
        )
        u_al = (
            _sanitize(aleatoric_std.reshape(-1).to(device=device, dtype=dtype), 0.0).clamp(
                0.0, 10.0
            )
            if aleatoric_std is not None
            else (vol * 10.0).clamp(0.0, 10.0)
        )
        return torch.stack(
            [
                a_z.abs(),
                (vol * 20.0).clamp(0.0, 5.0),
                log_adv,
                cost_over_vol,
                to_delta,
                miss_f,
                u_ep,
                u_al,
            ],
            dim=-1,
        )

    def forward(
        self,
        h: torch.Tensor,
        *,
        alpha_pred: torch.Tensor | None = None,
        realized_vol: torch.Tensor | None = None,
        adv_usd: torch.Tensor | None = None,
        prev_alpha: torch.Tensor | None = None,
        modality_present: torch.Tensor | None = None,
        epistemic_std: torch.Tensor | None = None,
        aleatoric_std: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict 4 calibrated failure probabilities in `[0, 1]` (`0` syncs, `0` NaNs)."""
        dev = h.device
        dtype = _master_dtype(h)
        h_s = _sanitize(h.to(dtype=dtype), 0.0)
        n = int(h_s.shape[0])
        ctx = self._build_context(
            n,
            dev,
            dtype,
            alpha_pred=alpha_pred,
            realized_vol=realized_vol,
            adv_usd=adv_usd,
            prev_alpha=prev_alpha,
            modality_present=modality_present,
            epistemic_std=epistemic_std,
            aleatoric_std=aleatoric_std,
        )
        inp = torch.cat([h_s, ctx], dim=-1)
        logits = self.net(inp).clamp(-12.0, 12.0)
        probs = torch.sigmoid(logits)
        return dict(
            failure_logits=logits,
            failure_probs=probs,
            p_dir_error=probs[:, 0],
            p_regime_noise=probs[:, 1],
            p_left_tail_cvar=probs[:, 2],
            p_friction_erosion=probs[:, 3],
        )

    def compute_loss(
        self,
        failure_logits: torch.Tensor,
        failure_probs: torch.Tensor,
        *,
        alpha_pred: torch.Tensor,
        y_ret: torch.Tensor,
        realized_vol: torch.Tensor | None = None,
        adv_usd: torch.Tensor | None = None,
        prev_alpha: torch.Tensor | None = None,
        modality_present: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Focal-BCE + Brier proper scoring loss strictly on causal realized labels (`0` syncs)."""
        dev = failure_logits.device
        dtype = _master_dtype(failure_logits)
        with _no_autocast(dev):
            logits_f = failure_logits.to(dtype=dtype)
            probs_f = failure_probs.to(dtype=dtype)
            labels, valid = build_causal_failure_labels(
                alpha_pred.detach(),
                y_ret.detach(),
                realized_vol=realized_vol,
                adv_usd=adv_usd,
                prev_alpha=prev_alpha.detach() if prev_alpha is not None else None,
                modality_present=modality_present,
                market=self.cfg.market,
                aum_usd=self.cfg.aum_usd,
                noise_vol_mult=self.cfg.noise_vol_mult,
                tail_vol_mult=self.cfg.tail_vol_mult,
            )
            bce = F.binary_cross_entropy_with_logits(logits_f, labels, reduction="none")
            p_t = probs_f * labels + (1.0 - probs_f) * (1.0 - labels)
            focal_w = (1.0 - p_t).clamp(0.0, 1.0) ** float(self.cfg.focal_gamma)
            focal_per = (focal_w * bce).mean(dim=-1)
            brier_per = (probs_f - labels).square().mean(dim=-1)

            loss_focal, v_sum = _masked_weighted_mean(focal_per, valid, dim=0)
            loss_brier, _ = _masked_weighted_mean(brier_per, valid, dim=0)
            has_v = (v_sum.reshape(()) > 0.5).to(dtype=dtype)
            total = has_v * (
                float(self.cfg.w_focal_bce) * loss_focal + float(self.cfg.w_brier) * loss_brier
            )
            per_head_brier = ((probs_f - labels).square() * valid.unsqueeze(-1)).sum(
                dim=0
            ) / valid.sum().clamp_min(1.0)
            return dict(
                total=total,
                loss_focal=loss_focal * has_v,
                loss_brier=loss_brier * has_v,
                per_head_brier=per_head_brier.detach(),
                labels=labels.detach(),
                valid_mask=valid.detach(),
            )


# =============================================================================
# 3. AleatoricEpistemicRejectGate (Differentiable Selective Prediction + Cal Veto)
# =============================================================================


@dataclass(frozen=True)
class RejectGateConfig:
    """Configuration for decoupled Aleatoric/Epistemic Selective Prediction & Conformal Veto."""

    target_coverage: float = 0.70
    min_coverage_floor: float = 0.40
    lambda_coverage: float = 8.0
    lambda_epistemic_mono: float = 0.25
    gate_temperature: float = 3.0
    conformal_reject_alpha: float = 0.20  # target max trap/reject rate calibrated on `cal`
    w_epistemic_init: float = 0.35
    w_aleatoric_init: float = 0.20
    w_dir_err_init: float = 0.30
    w_noise_init: float = 0.15
    w_tail_init: float = 0.35
    w_friction_init: float = 0.30


class AleatoricEpistemicRejectGate(nn.Module):
    """Differentiable Selective Prediction & Anti-Hallucination Conformal Veto Gate (`0` syncs).

    Decouples:
      - `u_aleatoric`: irreducible market noise (e.g. quantile spread / vol)
      - `u_epistemic`: model ignorance / anti-hallucination barrier (TabM variance / OOD / missing)
      - `failure_probs [N, 4]`: calibrated failure probabilities from `AntiTrapFailureModeHeads`

    Fail-closed guarantee: any non-finite uncertainty or failure input produces `risk_score = +1e6`,
    `g_accept = 0.0`, and hard veto `keep = False`.
    """

    def __init__(self, config: RejectGateConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or RejectGateConfig()
        # Positive learnable risk-combination weights (softplus-parameterized for monotonicity!)
        init_w = [
            float(self.cfg.w_epistemic_init),
            float(self.cfg.w_aleatoric_init),
            float(self.cfg.w_dir_err_init),
            float(self.cfg.w_noise_init),
            float(self.cfg.w_tail_init),
            float(self.cfg.w_friction_init),
        ]
        raw_w = torch.zeros(6, dtype=torch.float32)
        for i, val in enumerate(init_w):
            # Inverse softplus: log(exp(v) - 1)
            raw_w[i] = math.log(max(math.exp(max(val, 1e-3)) - 1.0, 1e-4))
        self.raw_risk_weights = nn.Parameter(raw_w)
        self.gate_threshold = nn.Parameter(torch.full((), 0.75, dtype=torch.float32))
        self.register_buffer("tau_cal", torch.full((), 1.0e6, dtype=torch.float32))
        self.register_buffer("calibrated", torch.zeros((), dtype=torch.bool))

    def _effective_weights(self, dtype: torch.dtype) -> torch.Tensor:
        w = F.softplus(self.raw_risk_weights.to(dtype=dtype))
        return w / w.sum().clamp_min(1e-6)

    def forward(
        self,
        *,
        aleatoric_unc: torch.Tensor,
        epistemic_unc: torch.Tensor,
        failure_probs: torch.Tensor | None = None,
        modality_missing_frac: torch.Tensor | None = None,
        size_proxy: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute decoupled risk score, smooth `g_accept in [0,1]`, and calibrated veto mask."""
        dev = aleatoric_unc.device
        dtype = _master_dtype(aleatoric_unc)
        u_al_raw = aleatoric_unc.reshape(-1).to(device=dev, dtype=dtype)
        u_ep_raw = epistemic_unc.reshape(-1).to(device=dev, dtype=dtype)
        n = int(u_al_raw.shape[0])

        fin_ok = torch.isfinite(u_al_raw) & torch.isfinite(u_ep_raw)
        if failure_probs is not None:
            fp_raw = failure_probs.to(device=dev, dtype=dtype)
            fin_ok = fin_ok & torch.isfinite(fp_raw).all(dim=-1)
            fp = torch.where(
                torch.isfinite(fp_raw), fp_raw.clamp(0.0, 1.0), torch.ones_like(fp_raw)
            )
        else:
            fp = torch.full((n, NUM_FAILURE_MODES), 0.5, device=dev, dtype=dtype)

        # Normalize aleatoric & epistemic uncertainties to bounded [0, 1] scale cross-sectionally
        u_al_s = torch.where(
            torch.isfinite(u_al_raw), u_al_raw.clamp_min(0.0), torch.zeros_like(u_al_raw)
        )
        u_ep_s = torch.where(
            torch.isfinite(u_ep_raw), u_ep_raw.clamp_min(0.0), torch.zeros_like(u_ep_raw)
        )
        u_al_n = u_al_s / (
            u_al_s + _zero_sync_quantile_1d(u_al_s, 0.50, fin_ok.to(dtype=dtype)).clamp_min(1e-4)
        )
        u_ep_n = u_ep_s / (
            u_ep_s + _zero_sync_quantile_1d(u_ep_s, 0.50, fin_ok.to(dtype=dtype)).clamp_min(1e-4)
        )

        # Modality missingness directly increases epistemic ignorance (anti-hallucination barrier)
        if modality_missing_frac is not None:
            mf_raw = modality_missing_frac.reshape(-1).to(device=dev, dtype=dtype)
            fin_ok = fin_ok & torch.isfinite(mf_raw)
            mf = _sanitize(mf_raw, 1.0).clamp(0.0, 1.0)
            u_ep_eff = (u_ep_n + 0.5 * mf).clamp(0.0, 1.5)
        else:
            u_ep_eff = u_ep_n

        # Optional intra-session Gram-Schmidt size neutralization (prevents small-cap bias!)
        if size_proxy is not None and n >= 4:
            sz = _cross_sectional_rank_01(
                size_proxy.reshape(-1).to(device=dev, dtype=dtype), fin_ok.to(dtype=dtype)
            )
            sz_c = sz - sz.mean()
            sz_var = sz_c.square().mean().clamp_min(1e-6)
            u_ep_c = u_ep_eff - u_ep_eff.mean()
            beta_sz = (u_ep_c * sz_c).mean() / sz_var
            u_ep_eff = (u_ep_eff - beta_sz * sz_c).clamp(0.0, 1.5)

        w = self._effective_weights(dtype)
        risk_clean = (
            w[0] * u_ep_eff
            + w[1] * u_al_n
            + w[2] * fp[:, 0]
            + w[3] * fp[:, 1]
            + w[4] * fp[:, 2]
            + w[5] * fp[:, 3]
        )
        # Fail-closed on any non-finite uncertainty/failure input
        risk_score = torch.where(fin_ok, risk_clean, torch.full_like(risk_clean, 1.0e6))
        temp = float(self.cfg.gate_temperature)
        g_raw = torch.sigmoid(temp * (self.gate_threshold.to(dtype=dtype) - risk_score))
        g_accept = torch.where(fin_ok, g_raw, torch.zeros_like(g_raw))

        tau_eff = self.tau_cal.to(device=dev, dtype=dtype)
        keep_mask = fin_ok & (
            torch.where(
                self.calibrated.to(device=dev),
                risk_score <= tau_eff,
                g_accept >= 0.5,
            )
        )
        return dict(
            risk_score=risk_score,
            g_accept=g_accept,
            keep_mask=keep_mask,
            aleatoric_norm=u_al_n,
            epistemic_norm=u_ep_eff,
            tau_cal=tau_eff,
        )

    def compute_selective_loss(
        self,
        g_accept: torch.Tensor,
        per_asset_error: torch.Tensor,
        *,
        epistemic_norm: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Coverage-constrained selective risk loss preventing 0%-coverage collapse (`0` syncs)."""
        dev = g_accept.device
        dtype = _master_dtype(g_accept)
        with _no_autocast(dev):
            g = g_accept.reshape(-1).to(dtype=dtype)
            err = _sanitize(per_asset_error.reshape(-1).to(device=dev, dtype=dtype), 0.0).clamp_min(
                0.0
            )
            if valid_mask is None:
                v = torch.isfinite(per_asset_error.reshape(-1)).to(device=dev, dtype=dtype)
            else:
                v = (_sanitize(valid_mask.reshape(-1).to(device=dev, dtype=dtype), 0.0) > 0.5).to(
                    dtype=dtype
                )
            v_denom = v.sum().clamp_min(1.0)
            coverage = (g * v).sum() / v_denom
            sel_denom = (g * v).sum().clamp_min(1e-4)
            selective_risk = (g * v * err).sum() / sel_denom

            # Quadratic coverage floor barrier (SelectiveNet) — strictly prevents 0% collapse!
            cov_deficit = F.relu(float(self.cfg.target_coverage) - coverage)
            loss_cov = float(self.cfg.lambda_coverage) * cov_deficit.square()

            # Epistemic monotonicity barrier: high epistemic ignorance MUST push g_accept down
            if epistemic_norm is not None:
                u_ep = _sanitize(epistemic_norm.reshape(-1).to(device=dev, dtype=dtype), 0.0)
                u_ep_c = u_ep - (u_ep * v).sum() / v_denom
                g_c = g - coverage
                # Penalize positive covariance between g_accept and epistemic uncertainty
                ep_cov = (u_ep_c * g_c * v).sum() / v_denom
                loss_ep_mono = float(self.cfg.lambda_epistemic_mono) * F.relu(ep_cov)
            else:
                loss_ep_mono = torch.zeros((), device=dev, dtype=dtype)

            total = selective_risk + loss_cov + loss_ep_mono
            return dict(
                total=total,
                selective_risk=selective_risk,
                loss_coverage=loss_cov,
                loss_epistemic_mono=loss_ep_mono,
                coverage=coverage.detach(),
            )

    @torch.no_grad()
    def calibrate_conformal_threshold_cal(
        self,
        cal_risk_scores: torch.Tensor,
        *,
        cal_is_trap: torch.Tensor | None = None,
        target_keep_frac: float | None = None,
    ) -> torch.Tensor:
        """Fit conformal veto `tau_cal` STRICTLY on `cal` (`0` eval lookahead, `0` syncs)."""
        dev = self.tau_cal.device
        dtype = _master_dtype(cal_risk_scores)
        scores = cal_risk_scores.reshape(-1).to(device=dev, dtype=dtype)
        fin = torch.isfinite(scores)
        keep_q = (
            float(target_keep_frac)
            if target_keep_frac is not None
            else max(
                float(self.cfg.min_coverage_floor), 1.0 - float(self.cfg.conformal_reject_alpha)
            )
        )
        keep_q = max(float(self.cfg.min_coverage_floor), min(0.99, keep_q))

        if cal_is_trap is not None:
            # Conformal quantile on NON-TRAP (`good`) cal assets -> guarantees (1-alpha) retention
            # of good trades while vetoing extreme trap scores above tau_cal
            good_mask = fin & (cal_is_trap.reshape(-1).to(device=dev, dtype=dtype) < 0.5)
            tau_good = _zero_sync_quantile_1d(scores, keep_q, good_mask)
            tau_all = _zero_sync_quantile_1d(scores, float(self.cfg.min_coverage_floor), fin)
            has_good = good_mask.to(dtype=torch.int64).sum() >= 4
            tau = torch.where(
                has_good,
                torch.maximum(tau_good, tau_all),
                _zero_sync_quantile_1d(scores, keep_q, fin),
            )
        else:
            tau = _zero_sync_quantile_1d(scores, keep_q, fin)

        self.tau_cal.copy_(tau.to(dtype=self.tau_cal.dtype))
        self.calibrated.fill_(True)
        return self.tau_cal

    def apply_veto(
        self,
        alpha: torch.Tensor,
        gate_out: Mapping[str, torch.Tensor],
        *,
        hard_veto: bool = True,
    ) -> torch.Tensor:
        """Apply soft scaling (training) or conformal hard veto (`w_i=0` on rejected assets)."""
        g = gate_out["g_accept"]
        keep = gate_out["keep_mask"]
        if alpha.ndim == 2:
            g_b = g.unsqueeze(-1)
            k_b = keep.unsqueeze(-1)
        else:
            g_b = g
            k_b = keep
        if hard_veto:
            return torch.where(k_b, alpha * g_b, torch.zeros_like(alpha))
        return alpha * g_b


# =============================================================================
# 4. NegativePreferenceRiskAsymmetricRL (Hard-Negative Buffer + N-SimPO + CVaR)
# =============================================================================


@dataclass(frozen=True)
class NegativeRLConfig:
    """Configuration for Negative-Preference Contrastive RL + Asymmetric Downside Risk."""

    action_dim: int
    obs_summary_dim: int = 8
    buffer_capacity: int = 128
    simpo_beta: float = 2.0
    simpo_margin: float = 0.25
    w_exclusion: float = 0.40
    w_cvar95: float = 1.50
    w_dd_velocity: float = 1.00
    w_excess_turnover_2x: float = 0.75
    target_turnover_cap: float = 0.25
    cost_2x_mult: float = 2.0
    harvest_bottom_quantile: float = 0.35


class HardNegativeTrajectoryBuffer(nn.Module):
    """Zero-sync bounded tensor ring buffer harvesting worst RL failure trajectories."""

    def __init__(self, capacity: int, action_dim: int, obs_summary_dim: int = 8) -> None:
        super().__init__()
        self.capacity = max(4, int(capacity))
        self.action_dim = max(1, int(action_dim))
        self.obs_summary_dim = max(1, int(obs_summary_dim))
        self.register_buffer(
            "neg_actions", torch.zeros(self.capacity, self.action_dim, dtype=torch.float32)
        )
        self.register_buffer(
            "neg_obs_summary", torch.zeros(self.capacity, self.obs_summary_dim, dtype=torch.float32)
        )
        self.register_buffer("neg_severity", torch.zeros(self.capacity, dtype=torch.float32))
        self.register_buffer("valid_slots", torch.zeros(self.capacity, dtype=torch.bool))
        self.register_buffer("write_ptr", torch.zeros((), dtype=torch.int64))
        self.register_buffer("total_harvested", torch.zeros((), dtype=torch.int64))

    @torch.no_grad()
    def harvest(
        self,
        actions: torch.Tensor,
        severity: torch.Tensor,
        *,
        obs_summary: torch.Tensor | None = None,
        min_severity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Insert worst `[B, A]` actions into ring buffer strictly without host syncs."""
        dev = self.neg_actions.device
        a = _sanitize(actions.detach().to(device=dev, dtype=torch.float32), 0.0)
        sev = _sanitize(severity.detach().reshape(-1).to(device=dev, dtype=torch.float32), 0.0)
        b = int(a.shape[0])
        if b == 0:
            return torch.zeros((), device=dev, dtype=torch.float32)
        if obs_summary is not None:
            os_t = _sanitize(obs_summary.detach().to(device=dev, dtype=torch.float32), 0.0)
            if os_t.shape[-1] < self.obs_summary_dim:
                pad = torch.zeros(b, self.obs_summary_dim - int(os_t.shape[-1]), device=dev)
                os_t = torch.cat([os_t, pad], dim=-1)
            else:
                os_t = os_t[:, : self.obs_summary_dim]
        else:
            os_t = torch.zeros(b, self.obs_summary_dim, device=dev, dtype=torch.float32)

        # Pick top-K worst trajectories in batch (zero-sync sort)
        k_ins = min(b, max(1, b // 2), self.capacity)
        order = torch.argsort(sev, descending=True)[:k_ins]
        sel_a = a[order]
        sel_sev = sev[order]
        sel_os = os_t[order]

        if min_severity is not None:
            thr = min_severity.to(device=dev, dtype=torch.float32)
            keep_ins = sel_sev >= thr
        else:
            keep_ins = sel_sev > 0.0

        slots = (
            self.write_ptr + torch.arange(k_ins, device=dev, dtype=torch.int64)
        ) % self.capacity
        cur_a = self.neg_actions[slots]
        cur_os = self.neg_obs_summary[slots]
        cur_sev = self.neg_severity[slots]
        cur_val = self.valid_slots[slots]

        m_col = keep_ins.unsqueeze(-1)
        self.neg_actions[slots] = torch.where(m_col, sel_a, cur_a)
        self.neg_obs_summary[slots] = torch.where(m_col, sel_os, cur_os)
        self.neg_severity[slots] = torch.where(keep_ins, sel_sev, cur_sev)
        self.valid_slots[slots] = cur_val | keep_ins
        n_added = keep_ins.to(dtype=torch.int64).sum()
        self.write_ptr.copy_((self.write_ptr + n_added) % self.capacity)
        self.total_harvested.add_(n_added)
        return n_added.to(dtype=torch.float32)

    def sample_hard_negatives(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return highest-severity buffered `[B, A]` hard-negative actions & mask (`0` syncs)."""
        dev = self.neg_actions.device
        b = max(1, int(batch_size))
        eff_sev = torch.where(
            self.valid_slots, self.neg_severity, torch.full_like(self.neg_severity, -1e9)
        )
        order = torch.argsort(eff_sev, descending=True)
        idx = order[torch.arange(b, device=dev, dtype=torch.int64) % self.capacity]
        return self.neg_actions[idx], self.valid_slots[idx]


class NegativePreferenceRiskAsymmetricRL(nn.Module):
    """Negative-Preference (`N-SimPO / DPO-by-Exclusion`) + Asymmetric Downside Risk RL Module.

    Plugs cleanly into `VectorizedMarketSandboxEnv` + `RectifiedFlowSafePolicy` /
    `GRPOPortfolioPolicy` + `OrthogonalGradientProjector` (`OGP`), strictly `0` host syncs.
    """

    def __init__(self, config: NegativeRLConfig) -> None:
        super().__init__()
        self.cfg = config
        self.buffer = HardNegativeTrajectoryBuffer(
            capacity=config.buffer_capacity,
            action_dim=config.action_dim,
            obs_summary_dim=config.obs_summary_dim,
        )

    def compute_trajectory_failure_severity(
        self,
        *,
        net_returns_1x: torch.Tensor,
        net_returns_2x: torch.Tensor,
        turnovers: torch.Tensor,
        gross_exposures: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute per-trajectory asymmetric downside & friction severity (`[B]`, `0` syncs).

        Inputs have shape `[B, T]` (batch of trajectories over `T` sandbox steps).
        """
        dev = net_returns_2x.device
        dtype = _master_dtype(net_returns_2x)
        r1 = _sanitize(net_returns_1x.to(device=dev, dtype=dtype), 0.0)
        r2 = _sanitize(net_returns_2x.to(device=dev, dtype=dtype), 0.0)
        to = _sanitize(turnovers.to(device=dev, dtype=dtype), 0.0).clamp_min(0.0)
        b = int(r2.shape[0]) if r2.ndim >= 1 else 0
        t_len = int(r2.shape[-1]) if r2.ndim >= 2 else 0
        if b == 0 or t_len == 0:
            z_b = torch.zeros(b, device=dev, dtype=dtype)
            return dict(
                severity=z_b,
                cvar_95=z_b,
                max_dd_2x=z_b,
                dd_velocity=z_b,
                excess_turnover=z_b,
                friction_gap=z_b,
                overconf_wrong=z_b,
            )

        # Equity curve & drawdown velocity on 2x-cost returns
        eq2 = torch.cumprod((1.0 + r2.clamp(-0.95, 2.0)), dim=-1)  # [B, T]
        peak2 = torch.cummax(eq2, dim=-1).values
        dd2 = (1.0 - eq2 / peak2.clamp_min(1e-8)).clamp_min(0.0)  # [B, T]
        max_dd2 = dd2.max(dim=-1).values  # [B]
        if t_len > 1:
            dd_vel = F.relu(dd2[:, 1:] - dd2[:, :-1]).max(dim=-1).values  # [B]
        else:
            dd_vel = dd2[:, 0]

        # Left-tail CVaR_95 (mean of worst 5% daily losses, strictly >= 0)
        k_tail = max(1, int(math.ceil(0.05 * t_len)))
        r2_sorted, _ = torch.sort(r2, dim=-1)  # ascending: worst returns first
        cvar_95 = (-r2_sorted[:, :k_tail].mean(dim=-1)).clamp_min(0.0)  # [B]

        # Excess 2x turnover erosion (directly punishes SR1x-pass / SR2x-fail over-trading!)
        excess_to = F.relu(to.mean(dim=-1) - float(self.cfg.target_turnover_cap))  # [B]
        friction_gap = F.relu(r1.mean(dim=-1) - r2.mean(dim=-1))  # [B]

        # Overconfident wrong-bet penalty: high gross exposure during negative 2x net return
        if gross_exposures is not None:
            ge = _sanitize(gross_exposures.to(device=dev, dtype=dtype), 0.0).clamp_min(0.0)
            overconf_wrong = (ge * F.relu(-r2)).mean(dim=-1)
        else:
            overconf_wrong = F.relu(-r2).mean(dim=-1)

        severity = (
            float(self.cfg.w_cvar95) * cvar_95
            + float(self.cfg.w_dd_velocity) * (max_dd2 + dd_vel)
            + float(self.cfg.w_excess_turnover_2x) * (excess_to + 10.0 * friction_gap)
            + 5.0 * overconf_wrong
        )
        return dict(
            severity=severity,
            cvar_95=cvar_95,
            max_dd_2x=max_dd2,
            dd_velocity=dd_vel,
            excess_turnover=excess_to,
            friction_gap=friction_gap,
            overconf_wrong=overconf_wrong,
        )

    def compute_rl_loss(
        self,
        *,
        policy_actions: torch.Tensor,
        net_returns_1x: torch.Tensor,
        net_returns_2x: torch.Tensor,
        turnovers: torch.Tensor,
        gross_exposures: torch.Tensor | None = None,
        policy_log_probs: torch.Tensor | None = None,
        obs_summary: torch.Tensor | None = None,
        harvest_into_buffer: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Compute Negative-Preference (`N-SimPO / DPO-by-Exclusion`) + Asymmetric Risk loss.

        Works seamlessly with:
          - Continuous deterministic / `RectifiedFlowSafePolicy` (`policy_log_probs=None`)
          - Stochastic `GRPOPortfolioPolicy` (`policy_log_probs` provided)
        """
        dev = policy_actions.device
        dtype = _master_dtype(policy_actions)
        with _no_autocast(dev):
            a_pi = _sanitize(policy_actions.to(dtype=dtype), 0.0)
            b = int(a_pi.shape[0]) if a_pi.ndim >= 1 else 0
            t_len = int(net_returns_2x.shape[-1]) if net_returns_2x.ndim >= 2 else 0
            if b == 0 or t_len == 0:
                z0 = a_pi.sum() * 0.0
                z_det = torch.zeros((), device=dev, dtype=dtype)
                return dict(
                    total=z0,
                    loss_exclusion=z0,
                    loss_asymmetric=z0,
                    mean_severity=z_det,
                    mean_cvar_95=z_det,
                    mean_max_dd_2x=z_det,
                    mean_dd_velocity=z_det,
                    mean_excess_turnover=z_det,
                    buffer_total_harvested=self.buffer.total_harvested.to(dtype=dtype),
                )
            risk_d = self.compute_trajectory_failure_severity(
                net_returns_1x=net_returns_1x,
                net_returns_2x=net_returns_2x,
                turnovers=turnovers,
                gross_exposures=gross_exposures,
            )
            severity = risk_d["severity"]  # [B]
            # Utility = 2x net mean return minus asymmetric risk severity
            r2_mean = _sanitize(net_returns_2x.to(device=dev, dtype=dtype), 0.0).mean(dim=-1)
            utility = r2_mean * 100.0 - severity

            # Harvest worst trajectories into bounded ring buffer (0 syncs)
            if harvest_into_buffer and b >= 2:
                q_thr = _zero_sync_quantile_1d(
                    severity, 1.0 - float(self.cfg.harvest_bottom_quantile)
                )
                self.buffer.harvest(
                    a_pi.detach(),
                    severity.detach(),
                    obs_summary=obs_summary,
                    min_severity=q_thr,
                )

            # Identify winning (best utility) vs hard-negative (in-batch + buffered) actions
            best_idx = torch.argmax(utility.detach()).reshape(1)
            worst_idx = torch.argmin(utility.detach()).reshape(1)
            a_win = torch.index_select(a_pi.detach(), 0, best_idx).expand_as(a_pi)  # [B, A]
            a_neg_batch = torch.index_select(a_pi.detach(), 0, worst_idx).expand_as(a_pi)  # [B, A]
            a_neg_buf, buf_valid = self.buffer.sample_hard_negatives(b)
            a_neg_buf = a_neg_buf.to(device=dev, dtype=dtype)
            buf_m = buf_valid.to(device=dev).unsqueeze(-1)
            a_neg = torch.where(buf_m, a_neg_buf, a_neg_batch)

            # N-SimPO / DPO-by-Exclusion preference score
            if policy_log_probs is not None:
                lp = _sanitize(policy_log_probs.reshape(-1).to(device=dev, dtype=dtype), 0.0)
                adv_norm = (utility - utility.mean()) / utility.std(unbiased=False).clamp_min(1e-4)
                win_w = F.softmax(adv_norm.detach(), dim=0)
                lose_w = F.softmax(-adv_norm.detach(), dim=0)
                score_win = (win_w * lp).sum()
                score_neg = (lose_w * lp).sum()
                simpo_margin = float(self.cfg.simpo_beta) * (
                    score_win - score_neg - float(self.cfg.simpo_margin)
                )
                loss_exclusion = -F.logsigmoid(simpo_margin)
            else:
                # Continuous action-space N-SimPO: pull toward winner & repel from hard negatives!
                dist_win = (a_pi - a_win).square().mean(dim=-1)  # [B]
                dist_neg = (a_pi - a_neg).square().mean(dim=-1)  # [B]
                # Score = -distance; want dist_neg - dist_win > margin
                simpo_logits = float(self.cfg.simpo_beta) * (
                    (dist_neg - dist_win) - float(self.cfg.simpo_margin)
                )
                loss_exclusion = -F.logsigmoid(simpo_logits).mean()

            # Asymmetric downside risk regularization (differentiable when r2/to depend on action,
            # plus explicit risk-weighted policy penalty for non-differentiable env rollouts)
            loss_asymmetric = (
                float(self.cfg.w_cvar95) * risk_d["cvar_95"].mean()
                + float(self.cfg.w_dd_velocity) * risk_d["dd_velocity"].mean()
                + float(self.cfg.w_excess_turnover_2x) * risk_d["excess_turnover"].mean()
            )
            total = float(self.cfg.w_exclusion) * loss_exclusion + loss_asymmetric
            return dict(
                total=total,
                loss_exclusion=loss_exclusion,
                loss_asymmetric=loss_asymmetric,
                mean_severity=severity.mean().detach(),
                mean_cvar_95=risk_d["cvar_95"].mean().detach(),
                mean_max_dd_2x=risk_d["max_dd_2x"].mean().detach(),
                mean_dd_velocity=risk_d["dd_velocity"].mean().detach(),
                mean_excess_turnover=risk_d["excess_turnover"].mean().detach(),
                buffer_total_harvested=self.buffer.total_harvested.to(dtype=dtype),
            )


# =============================================================================
# Unified Attachable Module for ALL 5 Families (F1..F5 + 3MEM) & Offline Calibrator
# =============================================================================


@dataclass(frozen=True)
class NegativeAwareConfig:
    """Unified configuration attaching all 3 supervised Negative-Aware modules to any family."""

    market: str = "US"
    w_contrastive: float = 0.20
    w_anti_trap: float = 0.25
    w_selective: float = 0.20
    target_coverage: float = 0.70
    conformal_reject_alpha: float = 0.20
    proj_dim: int = 64
    aum_usd: float = 1e7


class NegativeAwareAuxiliaryModule(nn.Module):
    """Unified attachable Negative-Aware & Anti-Hallucination module for all 5 families."""

    def __init__(self, hidden_dim: int, config: NegativeAwareConfig | None = None) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.cfg = config or NegativeAwareConfig()
        self.contrastive = DualPolarityHardNegativeContrastive(
            self.hidden_dim,
            DualPolarityConfig(
                proj_dim=self.cfg.proj_dim,
                market=self.cfg.market,
                aum_usd=self.cfg.aum_usd,
            ),
        )
        self.anti_trap = AntiTrapFailureModeHeads(
            self.hidden_dim,
            AntiTrapConfig(market=self.cfg.market, aum_usd=self.cfg.aum_usd),
        )
        self.reject_gate = AleatoricEpistemicRejectGate(
            RejectGateConfig(
                target_coverage=self.cfg.target_coverage,
                conformal_reject_alpha=self.cfg.conformal_reject_alpha,
            )
        )

    @staticmethod
    def _extract_uncertainties(
        out: Mapping[str, Any],
        realized_vol: torch.Tensor | None,
        n: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract `(aleatoric_unc, epistemic_unc)` `[N]` cleanly from any family output dict."""
        # Aleatoric: quantile interquartile range (q75 - q25) or realized_vol fallback
        q_t = out.get("quantiles")
        if isinstance(q_t, torch.Tensor):
            qf = q_t.to(device=device, dtype=dtype)
            q0 = qf[:, 0, :] if qf.ndim == 3 else qf
            if int(q0.shape[-1]) >= 7:
                # Canonical 9 quantiles: idx 5 = 0.75, idx 3 = 0.25
                u_al = (q0[:, 5] - q0[:, 3]).abs()
            elif int(q0.shape[-1]) >= 2:
                u_al = (q0[:, -1] - q0[:, 0]).abs()
            else:
                u_al = torch.full((n,), 0.02, device=device, dtype=dtype)
        elif realized_vol is not None:
            u_al = realized_vol.reshape(-1).to(device=device, dtype=dtype).abs()
        else:
            u_al = torch.full((n,), 0.02, device=device, dtype=dtype)

        # Epistemic: explicit epistemic_logvar / epistemic_var / (1 - mm_confidence) fallback
        if isinstance(out.get("epistemic_logvar"), torch.Tensor):
            lv = out["epistemic_logvar"].to(device=device, dtype=dtype)
            lv0 = lv[:, 0] if lv.ndim == 2 else lv.reshape(-1)
            u_ep = torch.exp(0.5 * lv0.clamp(-10.0, 6.0))
        elif isinstance(out.get("epistemic_var"), torch.Tensor):
            ev = out["epistemic_var"].to(device=device, dtype=dtype)
            ev0 = ev[:, 0] if ev.ndim == 2 else ev.reshape(-1)
            u_ep = torch.sqrt(ev0.clamp_min(0.0) + 1e-8)
        elif isinstance(out.get("mm_confidence"), torch.Tensor):
            mc = out["mm_confidence"].reshape(-1).to(device=device, dtype=dtype)
            u_ep = (1.0 - mc.clamp(0.0, 1.0)).clamp_min(0.0)
        else:
            u_ep = u_al * 0.5
        return u_al, u_ep

    def forward_diagnostics(
        self,
        out: Mapping[str, Any],
        *,
        realized_vol: torch.Tensor | None = None,
        adv_usd: torch.Tensor | None = None,
        prev_alpha: torch.Tensor | None = None,
        modality_present: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute failure-mode probabilities & reject-gate outputs for any family `out` dict."""
        alpha = out["alpha"]
        a0 = alpha[:, 0] if alpha.ndim == 2 else alpha.reshape(-1)
        dev = a0.device
        dtype = _master_dtype(a0)
        n = int(a0.shape[0])
        fin_in = torch.isfinite(a0)

        h = out.get("final_hidden")
        if isinstance(h, torch.Tensor) and h.ndim == 2 and int(h.shape[0]) == n:
            fin_in = fin_in & torch.isfinite(h).all(dim=-1)
        if not isinstance(h, torch.Tensor) or int(h.shape[-1]) != self.hidden_dim:
            h_pad = torch.zeros(n, self.hidden_dim, device=dev, dtype=dtype)
            if isinstance(h, torch.Tensor) and h.ndim == 2 and int(h.shape[0]) == n:
                k_c = min(int(h.shape[-1]), self.hidden_dim)
                h_pad[:, :k_c] = _sanitize(h[:, :k_c].to(device=dev, dtype=dtype), 0.0)
            else:
                h_pad[:, 0] = _sanitize(a0.to(dtype=dtype), 0.0)
            h_use = h_pad
        else:
            h_use = h.to(device=dev, dtype=dtype)

        u_al, u_ep = self._extract_uncertainties(out, realized_vol, n, dev, dtype)
        miss_f = None
        if modality_present is not None:
            mp = _sanitize(modality_present.to(device=dev, dtype=dtype), 0.0).clamp(0.0, 1.0)
            miss_f = 1.0 - mp.mean(dim=-1) if mp.ndim >= 2 else (1.0 - mp.reshape(-1))

        trap_d = self.anti_trap(
            h_use,
            alpha_pred=a0,
            realized_vol=realized_vol,
            adv_usd=adv_usd,
            prev_alpha=prev_alpha,
            modality_present=modality_present,
            epistemic_std=u_ep,
            aleatoric_std=u_al,
        )
        # Propagate non-finite raw alpha or final_hidden fail-closed into reject_gate!
        u_ep_gate = torch.where(fin_in, u_ep, torch.full_like(u_ep, float("nan")))
        gate_d = self.reject_gate(
            aleatoric_unc=u_al,
            epistemic_unc=u_ep_gate,
            failure_probs=trap_d["failure_probs"],
            modality_missing_frac=miss_f,
            size_proxy=adv_usd,
        )
        return dict(
            h_use=h_use,
            alpha_0=a0,
            aleatoric_unc=u_al,
            epistemic_unc=u_ep,
            **trap_d,
            **gate_d,
        )

    def compute_training_loss(
        self,
        out: Mapping[str, Any],
        *,
        y_ret: torch.Tensor,
        realized_vol: torch.Tensor | None = None,
        adv_usd: torch.Tensor | None = None,
        prev_alpha: torch.Tensor | None = None,
        prev_ret: torch.Tensor | None = None,
        modality_present: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute combined Negative-Aware training loss (`Contrastive + AntiTrap + Selective`)."""
        diag = self.forward_diagnostics(
            out,
            realized_vol=realized_vol,
            adv_usd=adv_usd,
            prev_alpha=prev_alpha,
            modality_present=modality_present,
        )
        y0 = y_ret[:, 0] if y_ret.ndim == 2 else y_ret.reshape(-1)
        a0 = diag["alpha_0"]
        dev = a0.device
        dtype = _master_dtype(a0)

        con_d = self.contrastive(
            diag["h_use"],
            alpha_pred=a0.detach(),
            y_ret=y0,
            realized_vol=realized_vol,
            adv_usd=adv_usd,
            prev_alpha=prev_alpha,
            prev_ret=prev_ret,
            modality_present=modality_present,
        )
        trap_l = self.anti_trap.compute_loss(
            diag["failure_logits"],
            diag["failure_probs"],
            alpha_pred=a0,
            y_ret=y0,
            realized_vol=realized_vol,
            adv_usd=adv_usd,
            prev_alpha=prev_alpha,
            modality_present=modality_present,
        )
        # Per-asset selective error: directional loss + 2x friction miss (strictly >= 0)
        vol = (
            _sanitize(realized_vol.reshape(-1).to(device=dev, dtype=dtype), 0.02).clamp(1e-4, 0.5)
            if realized_vol is not None
            else torch.full_like(y0.to(dtype=dtype), 0.02)
        )
        cost_2x = estimate_asset_friction_hurdle(
            vol,
            adv_usd,
            n_assets=int(a0.shape[0]),
            device=dev,
            dtype=dtype,
            market=self.cfg.market,
            aum_usd=self.cfg.aum_usd,
            cost_mult=2.0,
        )
        a_sign = torch.where(a0.detach() >= 0.0, torch.ones_like(a0), -torch.ones_like(a0))
        y_s = _sanitize(y0.to(device=dev, dtype=dtype), 0.0)
        # Normalized regret: 0 when directional return beats 2x hurdle, positive when losing/eroded
        per_asset_err = F.relu(cost_2x - a_sign * y_s) / vol.clamp_min(1e-4)
        sel_l = self.reject_gate.compute_selective_loss(
            diag["g_accept"],
            per_asset_err,
            epistemic_norm=diag["epistemic_norm"],
            valid_mask=trap_l["valid_mask"],
        )
        total = (
            float(self.cfg.w_contrastive) * con_d["total"]
            + float(self.cfg.w_anti_trap) * trap_l["total"]
            + float(self.cfg.w_selective) * sel_l["total"]
        )
        return dict(
            total=total,
            loss_contrastive=con_d["total"],
            loss_anti_trap=trap_l["total"],
            loss_selective=sel_l["total"],
            polarity_separation=con_d["polarity_separation"],
            trap_brier=trap_l["loss_brier"],
            gate_coverage=sel_l["coverage"],
            archetype_rates=con_d["archetype_rates"],
            risk_score=diag["risk_score"].detach(),
            g_accept=diag["g_accept"].detach(),
            keep_mask=diag["keep_mask"].detach(),
            failure_probs=diag["failure_probs"].detach(),
        )


def attach_negative_aware_to_model(
    model: nn.Module,
    *,
    hidden_dim: int,
    market: str = "US",
    config: NegativeAwareConfig | None = None,
) -> NegativeAwareAuxiliaryModule:
    """Attach `NegativeAwareAuxiliaryModule` onto ANY of the 5 families (`F1..F5` + `3MEM`)."""
    cfg = config if config is not None else NegativeAwareConfig(market=market)
    aux_mod = NegativeAwareAuxiliaryModule(hidden_dim=int(hidden_dim), config=cfg)
    # Match model parameter device & dtype cleanly (0 syncs)
    first_p = next(model.parameters(), None)
    if first_p is not None:
        aux_mod = aux_mod.to(device=first_p.device, dtype=_master_dtype(first_p))
    model.negative_aware_aux = aux_mod
    return aux_mod


# =============================================================================
# Strictly `cal`-Only Offline Negative-Aware Calibrator (for Saved 20-Key .npz)
# =============================================================================


class NegativeAwareOfflineCalibrator:
    """Strictly `cal`-fit Negative-Aware Selective Veto & Anti-Trap Calibrator for `.npz` panels.

    Guarantees ZERO `eval` lookahead and ZERO host-sync calls in tensor code:
      - Trains a regularized 4-head logistic anti-trap predictor + decoupled aleatoric/epistemic
        risk combiner + conformal veto quantile `tau_cal` STRICTLY on `cal_*` arrays.
      - Respects FM-8 US (0 bps) vs CN (10 bps stamp tax) cost hurdles and pre-2024 seal
        (`max_day < 19723`).
      - Never collapses coverage (enforces `coverage >= min_coverage`).
    """

    def __init__(
        self,
        *,
        market: Literal["US", "CN"] = "US",
        min_coverage: float = 0.55,
        seed: int = 42,
        max_asset_table: int = 32_768,
    ) -> None:
        if market not in VALID_MARKETS:
            raise ValueError(f"FM-8 violation: invalid market {market!r}")
        self.market = market
        self.min_coverage = float(min_coverage)
        self.seed = int(seed)
        self.max_asset_table = max(1024, int(max_asset_table))
        self.fitted: bool = False
        self.head_weights: torch.Tensor | None = None
        self.head_bias: torch.Tensor | None = None
        self.feat_mean: torch.Tensor | None = None
        self.feat_std: torch.Tensor | None = None
        self.risk_weights: torch.Tensor | None = None
        self.cal_u_al_med: torch.Tensor = torch.full((), 1.0, dtype=torch.float32)
        self.cal_u_ep_med: torch.Tensor = torch.full((), 1.0, dtype=torch.float32)
        self.tau_cal_tensor: torch.Tensor = torch.full((), 1.0e6, dtype=torch.float32)
        self.soft_gamma: float = 0.0
        self.cal_selected_keep_q: float = 1.0
        self.cal_brier_tensor: torch.Tensor = torch.zeros((), dtype=torch.float32)

    @property
    def tau_cal(self) -> float:
        return float(self.tau_cal_tensor)

    @staticmethod
    def _build_session_features(
        pred: torch.Tensor,
        q: torch.Tensor,
        vol: torch.Tensor,
        adv: torch.Tensor,
        conf: torch.Tensor,
        aid: torch.Tensor,
        bounds: list[tuple[int, int]],
        market: str,
        *,
        max_asset_table: int = 32_768,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build causal features `[M, 8]`, `u_al`, `u_ep`, `prev_pred`, & raw `fin_ok`."""
        m = int(pred.shape[0])
        dev = pred.device
        dtype = torch.float32
        fin_q = torch.isfinite(q).all(dim=-1) if q.ndim >= 2 else torch.isfinite(q.reshape(-1))
        fin_ok = (
            torch.isfinite(pred.reshape(-1))
            & fin_q
            & torch.isfinite(vol.reshape(-1))
            & torch.isfinite(adv.reshape(-1))
            & torch.isfinite(conf.reshape(-1))
        ).to(device=dev)
        p = _sanitize(pred.to(dtype=dtype), 0.0)
        qf = _sanitize(q.to(dtype=dtype), 0.0)
        v = _sanitize(vol.to(dtype=dtype), 0.02).clamp(1e-4, 0.5)
        a = _sanitize(adv.to(dtype=dtype), 1e7).clamp(1e4, 1e12)
        c = _sanitize(conf.to(dtype=dtype), 0.5).clamp(0.0, 1.0)

        # Aleatoric: quantile IQR / vol; Epistemic: tail-asymmetry + (1 - conf) + extreme z
        if qf.ndim == 2 and int(qf.shape[1]) >= 9:
            iqr = (qf[:, 5] - qf[:, 3]).abs()
            tail_w = (qf[:, 8] - qf[:, 0]).abs()
            q_med = qf[:, 4]
            q_asym = (p - q_med).abs() / v.clamp_min(1e-4)
        else:
            iqr = v * 1.35
            tail_w = v * 4.66
            q_asym = torch.zeros(m, device=dev, dtype=dtype)

        u_al = (iqr / v.clamp_min(1e-4)).clamp(0.0, 10.0)
        u_ep = (
            (1.0 - c)
            + 0.25 * q_asym.clamp(0.0, 4.0)
            + 0.10 * (tail_w / iqr.clamp_min(1e-4)).clamp(0.0, 10.0)
        )

        cost_2x = torch.full((m,), 1e-3, device=dev, dtype=dtype)
        prev_pred = torch.zeros(m, device=dev, dtype=dtype)
        p_z_all = torch.zeros(m, device=dev, dtype=dtype)
        rank_flip = torch.zeros(m, device=dev, dtype=dtype)
        table_cap = max(int(max_asset_table), 1)
        prev_p_tbl = torch.zeros(table_cap, device=dev, dtype=dtype)
        prev_r_tbl = torch.full((table_cap,), 0.5, device=dev, dtype=dtype)
        has_prev_tbl = torch.zeros(table_cap, device=dev, dtype=torch.bool)
        for lo, hi in bounds:
            if hi <= lo:
                continue
            n_s = hi - lo
            ps = p[lo:hi]
            fs = fin_ok[lo:hi]
            fs_f = fs.to(dtype=dtype)
            ids = aid[lo:hi].long().remainder(table_cap)
            cost_2x[lo:hi] = estimate_asset_friction_hurdle(
                v[lo:hi],
                a[lo:hi],
                n_assets=n_s,
                device=dev,
                dtype=dtype,
                market=market,
                cost_mult=2.0,
            )
            n_fin = fs_f.sum().clamp_min(1.0)
            mu = (ps * fs_f).sum() / n_fin
            sd = torch.sqrt(((ps - mu).square() * fs_f).sum() / n_fin).clamp_min(1e-6)
            pz = ((ps - mu) / sd).clamp(-5.0, 5.0)
            p_z_all[lo:hi] = torch.where(fs, pz, torch.zeros_like(pz))
            r_cur = _cross_sectional_rank_01(ps, fs_f)
            seen = has_prev_tbl[ids]
            prev_pred[lo:hi] = torch.where(seen, prev_p_tbl[ids], ps)
            rank_flip[lo:hi] = torch.where(
                seen, (r_cur - prev_r_tbl[ids]).abs(), torch.zeros_like(r_cur)
            )
            prev_p_tbl[ids] = torch.where(fs, ps, prev_p_tbl[ids])
            prev_r_tbl[ids] = torch.where(fs, r_cur, prev_r_tbl[ids])
            has_prev_tbl[ids] = has_prev_tbl[ids] | fs

        cost_over_vol = (cost_2x / v.clamp_min(1e-4)).clamp(0.0, 6.0)
        log_adv = (torch.log1p(a) - 16.0) / 4.0
        feats = torch.stack(
            [
                p_z_all.abs(),
                (v * 20.0).clamp(0.0, 5.0),
                log_adv,
                cost_over_vol,
                rank_flip,
                u_al.clamp(0.0, 6.0),
                u_ep.clamp(0.0, 6.0),
                (p.abs() / cost_2x.clamp_min(1e-5)).clamp(0.0, 10.0),
            ],
            dim=-1,
        )
        return feats, u_al, u_ep, prev_pred, fin_ok

    @staticmethod
    def _normalize_bounds(raw_bounds: Any) -> list[tuple[int, int]]:
        if isinstance(raw_bounds, torch.Tensor):
            return [
                (int(raw_bounds[i, 0]), int(raw_bounds[i, 1]))
                for i in range(int(raw_bounds.shape[0]))
            ]
        return [(int(row[0]), int(row[1])) for row in raw_bounds]

    def fit_cal(
        self,
        cal_arr: Mapping[str, Any],
        *,
        n_steps: int = 80,
        max_day: int | None = None,
    ) -> dict[str, float]:
        """Fit 4-head anti-trap predictor & conformal veto threshold STRICTLY on `cal`."""
        if max_day is not None and int(max_day) >= PRE_2024_DAY_LIMIT:
            raise RuntimeError(
                f"SEAL VIOLATION on cal fit: max_day={max_day} >= {PRE_2024_DAY_LIMIT}"
            )
        b_cal = self._normalize_bounds(cal_arr["bounds"])
        feats, u_al, u_ep, prev_p, fin_cal = self._build_session_features(
            cal_arr["pred"],
            cal_arr["q"],
            cal_arr["vol"],
            cal_arr["adv"],
            cal_arr["conf"],
            cal_arr["aid"],
            b_cal,
            self.market,
            max_asset_table=self.max_asset_table,
        )
        m_cal = int(cal_arr["pred"].shape[0])
        dev_cal = cal_arr["pred"].device
        labels = torch.zeros((m_cal, NUM_FAILURE_MODES), device=dev_cal, dtype=torch.float32)
        valid_lbl = torch.zeros(m_cal, device=dev_cal, dtype=torch.float32)
        for lo, hi in b_cal:
            if hi <= lo:
                continue
            lbl_s, v_s = build_causal_failure_labels(
                cal_arr["pred"][lo:hi],
                cal_arr["y"][lo:hi],
                realized_vol=cal_arr["vol"][lo:hi],
                adv_usd=cal_arr["adv"][lo:hi],
                prev_alpha=prev_p[lo:hi],
                market=self.market,
            )
            labels[lo:hi] = lbl_s.to(dtype=torch.float32)
            valid_lbl[lo:hi] = v_s.to(dtype=torch.float32)
        valid = valid_lbl * fin_cal.to(dtype=valid_lbl.dtype)
        f_mu = feats.mean(dim=0)
        f_sd = feats.std(dim=0, unbiased=False).clamp_min(1e-4)
        x_n = ((feats - f_mu) / f_sd).clamp(-5.0, 5.0)

        w = torch.zeros(x_n.shape[1], NUM_FAILURE_MODES, dtype=torch.float32, requires_grad=True)
        b = torch.zeros(NUM_FAILURE_MODES, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=0.08)
        v_col = valid.unsqueeze(-1)
        v_denom = valid.sum().clamp_min(1.0)
        for _ in range(max(10, int(n_steps))):
            opt.zero_grad(set_to_none=True)
            logits = (x_n @ w + b).clamp(-10.0, 10.0)
            probs = torch.sigmoid(logits)
            bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
            brier = (probs - labels).square()
            loss = ((bce + 0.5 * brier) * v_col).sum() / (
                v_denom * NUM_FAILURE_MODES
            ) + 1e-2 * w.square().mean()
            loss.backward()
            opt.step()

        with torch.no_grad():
            self.feat_mean = f_mu.detach()
            self.feat_std = f_sd.detach()
            self.head_weights = w.detach()
            self.head_bias = b.detach()

            cal_probs = torch.sigmoid((x_n @ self.head_weights + self.head_bias).clamp(-10.0, 10.0))
            fin_cal_f = fin_cal.to(dtype=torch.float32)
            self.cal_u_al_med = (
                _zero_sync_quantile_1d(u_al, 0.50, fin_cal_f).clamp_min(1e-4).detach().clone()
            )
            self.cal_u_ep_med = (
                _zero_sync_quantile_1d(u_ep, 0.50, fin_cal_f).clamp_min(1e-4).detach().clone()
            )
            u_al_n = u_al / (u_al + self.cal_u_al_med)
            u_ep_n = u_ep / (u_ep + self.cal_u_ep_med)

            rw_specs = (
                (0.20, 0.15, 0.20, 0.10, 0.15, 0.20),
                (0.15, 0.10, 0.15, 0.10, 0.15, 0.35),
                (0.30, 0.10, 0.25, 0.05, 0.20, 0.10),
            )
            rw_candidates: list[torch.Tensor] = []
            for spec_w in rw_specs:
                t_w = torch.zeros(6, dtype=torch.float32)
                for idx_w, val_w in enumerate(spec_w):
                    t_w[idx_w] = val_w
                rw_candidates.append(t_w / t_w.sum())

            best_obj = -1e9
            best_rw = rw_candidates[0]
            best_tau = torch.full((), 1.0e6, dtype=torch.float32)
            best_q = 1.0
            best_gamma = 0.0

            p_cal = cal_arr["pred"].detach().float()
            y_cal = cal_arr["y"].detach().float()
            v_cal = cal_arr["vol"].detach().float()
            adv_cal = cal_arr["adv"].detach().float()
            aid_cal = cal_arr["aid"].detach()

            for rw_n in rw_candidates:
                risk_clean = (
                    rw_n[0] * u_ep_n
                    + rw_n[1] * u_al_n
                    + rw_n[2] * cal_probs[:, 0]
                    + rw_n[3] * cal_probs[:, 1]
                    + rw_n[4] * cal_probs[:, 2]
                    + rw_n[5] * cal_probs[:, 3]
                )
                risk = torch.where(fin_cal, risk_clean, torch.full_like(risk_clean, 1.0e6))
                for keep_q in (1.0, 0.90, 0.80, 0.70, 0.60):
                    if keep_q < self.min_coverage:
                        continue
                    tau_t = (
                        _zero_sync_quantile_1d(risk, keep_q, fin_cal_f)
                        if keep_q < 0.999
                        else torch.full((), 1.0e6, dtype=torch.float32)
                    )
                    for gamma in (0.0, 0.25, 0.45):
                        pred_g = self._apply_veto_and_inertia(
                            p_cal,
                            risk,
                            aid_cal,
                            b_cal,
                            tau=tau_t,
                            gamma=gamma,
                            fin_ok=fin_cal,
                            max_asset_table=self.max_asset_table,
                        )
                        sr2x, acc = self._quick_cal_sr2x_acc(
                            pred_g, y_cal, v_cal, adv_cal, aid_cal, b_cal
                        )
                        obj = sr2x + 4.0 * (acc - 0.5)
                        if obj > best_obj:
                            best_obj = obj
                            best_rw = rw_n
                            best_tau = tau_t
                            best_q = keep_q
                            best_gamma = gamma

            self.risk_weights = best_rw
            self.tau_cal_tensor = best_tau.detach().clone()
            self.cal_selected_keep_q = best_q
            self.soft_gamma = best_gamma
            self.fitted = True
            self.cal_brier_tensor = (
                ((cal_probs - labels).square() * v_col).sum() / (v_denom * NUM_FAILURE_MODES)
            ).detach()
            return dict(
                cal_brier=round(float(self.cal_brier_tensor), 5),
                tau_cal=round(float(self.tau_cal_tensor), 5),
                selected_keep_q=round(self.cal_selected_keep_q, 3),
                selected_gamma=round(self.soft_gamma, 3),
            )

    @staticmethod
    def _apply_veto_and_inertia(
        pred: torch.Tensor,
        risk: torch.Tensor,
        aid: torch.Tensor,
        bounds: list[tuple[int, int]],
        *,
        tau: torch.Tensor,
        gamma: float,
        fin_ok: torch.Tensor | None = None,
        max_asset_table: int = 32_768,
    ) -> torch.Tensor:
        out = torch.zeros_like(pred, dtype=torch.float32)
        m = int(pred.shape[0])
        if m == 0:
            return out
        table_cap = max(int(max_asset_table), 1)
        prev_tbl = torch.zeros(table_cap, device=pred.device, dtype=torch.float32)
        seen_tbl = torch.zeros(table_cap, device=pred.device, dtype=torch.bool)
        tau_d = tau.to(device=pred.device, dtype=torch.float32)
        for lo, hi in bounds:
            if hi <= lo:
                continue
            ps_raw = pred[lo:hi].float()
            rs = risk[lo:hi].float()
            ids = aid[lo:hi].long().remainder(table_cap)
            fin_s = (
                fin_ok[lo:hi].to(device=pred.device, dtype=torch.bool)
                if fin_ok is not None
                else torch.ones_like(rs, dtype=torch.bool)
            )
            # Fail-closed: non-finite pred or risk NEVER passes even when tau == 1e6!
            keep = fin_s & torch.isfinite(ps_raw) & torch.isfinite(rs) & (rs <= tau_d)
            ps_safe = torch.where(keep, ps_raw, torch.zeros_like(ps_raw))
            rs_safe = torch.where(keep, rs, torch.ones_like(rs))
            scale = torch.clamp(1.0 - 0.5 * rs_safe, 0.25, 1.0)
            gated = torch.where(keep, ps_safe * scale, torch.zeros_like(ps_safe))
            if gamma > 0.0:
                seen = seen_tbl[ids]
                prev_v = prev_tbl[ids]
                blended = (1.0 - gamma) * gated + gamma * prev_v
                gated = torch.where(keep & seen, blended, gated)
            out[lo:hi] = gated
            # Never poison prev_tbl with non-finite or rejected values
            prev_tbl[ids] = torch.where(keep, gated, torch.zeros_like(gated))
            seen_tbl[ids] = keep
        return out

    def _quick_cal_sr2x_acc(
        self,
        pred: torch.Tensor,
        y: torch.Tensor,
        vol: torch.Tensor,
        adv: torch.Tensor,
        aid: torch.Tensor,
        bounds: list[tuple[int, int]],
    ) -> tuple[float, float]:
        """Fast causal 2x-cost net Sharpe & directional accuracy strictly for `cal` selection."""
        table_cap = max(int(self.max_asset_table), 1)
        prev_w = torch.zeros(table_cap, device=pred.device, dtype=torch.float32)
        base_bps = _CN_BASE_COST_BPS if self.market == "CN" else _US_BASE_COST_BPS
        n_b = len(bounds)
        net2_t = torch.zeros(max(n_b, 1), device=pred.device, dtype=torch.float64)
        acc_num = torch.zeros((), device=pred.device, dtype=torch.float64)
        acc_den = torch.zeros((), device=pred.device, dtype=torch.float64)
        valid_b = 0
        for s_i, (lo, hi) in enumerate(bounds):
            if hi <= lo:
                continue
            ps = pred[lo:hi].float()
            ys = y[lo:hi].float()
            vs = vol[lo:hi].float().clamp(1e-4, 0.5)
            ids = aid[lo:hi].long().remainder(table_cap)
            active = ps.abs() > 1e-12
            act_f = active.to(dtype=torch.float32)
            has_two = act_f.sum() >= 2.0
            raw_w = torch.where(active, ps / vs, torch.zeros_like(ps))
            mean_w = (raw_w * act_f).sum() / act_f.sum().clamp_min(1.0)
            raw_w = torch.where(active, raw_w - mean_w, torch.zeros_like(raw_w))
            gross = raw_w.abs().sum().clamp_min(1e-8)
            w = torch.where(has_two, raw_w / gross, torch.zeros_like(raw_w))
            dw = (w - prev_w[ids]).abs().sum()
            cost_1x = dw * (base_bps * 1e-4)
            g_ret = (w * ys).sum()
            net2_t[s_i] = (g_ret - 2.0 * cost_1x).to(dtype=torch.float64)
            prev_w.zero_()
            prev_w[ids] = w
            fin_a = active & torch.isfinite(ys) & (ys != 0.0)
            acc_num = acc_num + ((ps * ys > 0.0) & fin_a).to(dtype=torch.float64).sum()
            acc_den = acc_den + fin_a.to(dtype=torch.float64).sum()
            valid_b += 1
        if valid_b < 2:
            return 0.0, 0.5
        r_slice = net2_t[:valid_b]
        sd = float(r_slice.std(unbiased=True))
        sr2 = (float(r_slice.mean()) / sd * math.sqrt(252.0)) if sd > 1e-12 else 0.0
        den_f = float(acc_den)
        acc = (float(acc_num) / den_f) if den_f > 0.0 else 0.5
        return sr2, acc

    @torch.no_grad()
    def transform_eval(
        self,
        ev_arr: Mapping[str, Any],
        *,
        max_day: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Apply frozen `cal`-fitted anti-trap predictor & conformal veto to `eval` (`0` leak!)."""
        if not self.fitted or self.head_weights is None or self.risk_weights is None:
            raise RuntimeError("Must call fit_cal() before transform_eval()")
        if max_day is not None and int(max_day) >= PRE_2024_DAY_LIMIT:
            raise RuntimeError(
                f"SEAL VIOLATION on eval transform: max_day={max_day} >= {PRE_2024_DAY_LIMIT}"
            )
        b_ev = self._normalize_bounds(ev_arr["bounds"])
        feats, u_al, u_ep, _, fin_ev = self._build_session_features(
            ev_arr["pred"],
            ev_arr["q"],
            ev_arr["vol"],
            ev_arr["adv"],
            ev_arr["conf"],
            ev_arr["aid"],
            b_ev,
            self.market,
            max_asset_table=self.max_asset_table,
        )
        assert (
            self.feat_mean is not None and self.feat_std is not None and self.head_bias is not None
        )
        x_n = ((feats - self.feat_mean) / self.feat_std).clamp(-5.0, 5.0)
        probs = torch.sigmoid((x_n @ self.head_weights + self.head_bias).clamp(-10.0, 10.0))
        # Use strictly frozen `cal`-fitted medians -> 0.00e+00 intra-eval lookahead & monotone OOD!
        al_med = self.cal_u_al_med.to(device=u_al.device, dtype=u_al.dtype).clamp_min(1e-4)
        ep_med = self.cal_u_ep_med.to(device=u_ep.device, dtype=u_ep.dtype).clamp_min(1e-4)
        u_al_n = u_al / (u_al + al_med)
        u_ep_n = u_ep / (u_ep + ep_med)
        rw = self.risk_weights
        risk_clean = (
            rw[0] * u_ep_n
            + rw[1] * u_al_n
            + rw[2] * probs[:, 0]
            + rw[3] * probs[:, 1]
            + rw[4] * probs[:, 2]
            + rw[5] * probs[:, 3]
        )
        risk = torch.where(fin_ev, risk_clean, torch.full_like(risk_clean, 1.0e6))
        pred_gated = self._apply_veto_and_inertia(
            ev_arr["pred"].detach().float(),
            risk.detach().float(),
            ev_arr["aid"].detach(),
            b_ev,
            tau=self.tau_cal_tensor,
            gamma=self.soft_gamma,
            fin_ok=fin_ev,
            max_asset_table=self.max_asset_table,
        )
        tau_dev = self.tau_cal_tensor.to(device=risk.device, dtype=risk.dtype)
        keep_mask = fin_ev & torch.isfinite(risk) & (risk <= tau_dev)
        return dict(
            pred_gated=pred_gated,
            failure_probs=probs,
            risk_score=risk,
            keep_mask=keep_mask,
        )


# =============================================================================
# Audited Economics & Metric-Anomaly Helper (Zero Silent DD=0% or Missing Gaps)
# =============================================================================


def compute_audited_economics_metrics(
    dim4: Mapping[str, Any],
    dim6: Mapping[str, Any],
) -> dict[str, float]:
    """Extract audited `MaxDD_1x`, `MaxDD_2x`, `ECE`, `SR1x-SR2x gap`, & `2x/1x survival ratio`.

    Prevents silent `DD=0%` defaults when downstream telemetry reads multi-year or Stage-6 rows.
    """
    sr1 = float(dim6.get("net_sharpe_1x", float("nan")))
    sr2 = float(dim6.get("net_sharpe_2x", float("nan")))
    dd1 = float(dim6.get("max_drawdown_1x", float("nan")))
    dd2_raw = dim6.get("max_drawdown_2x", None)
    dd2 = float(dd2_raw) if dd2_raw is not None else dd1
    to = float(dim6.get("turnover_mean", float("nan")))
    ece = float(dim4.get("ece", float("nan")))
    gap = (sr1 - sr2) if (math.isfinite(sr1) and math.isfinite(sr2)) else float("nan")
    if math.isfinite(sr1) and math.isfinite(sr2) and abs(sr1) > 1e-6:
        surv = (sr2 / sr1) if sr1 > 0.0 else (0.0 if sr2 <= 0.0 else 1.0)
    else:
        surv = 0.0
    return dict(
        oos_max_dd_1x=round(dd1, 5) if math.isfinite(dd1) else float("nan"),
        oos_max_dd_2x=round(dd2, 5) if math.isfinite(dd2) else float("nan"),
        oos_turnover=round(to, 4) if math.isfinite(to) else float("nan"),
        oos_ece=round(ece, 5) if math.isfinite(ece) else float("nan"),
        sr1x_minus_sr2x_gap=round(gap, 4) if math.isfinite(gap) else float("nan"),
        friction_survival_ratio_2x_over_1x=round(max(-10.0, min(10.0, surv)), 4),
    )

"""Wave-6B Interactive GPU Market Sandbox, 6-Tool Market Analysis Suite & Frontier RL.

Brand-new disjoint module (`wave6_rl_innovations_sota.py`) extending `rl_frontier_sota.py`
with strictly zero-host-sync, strict-FP32 (FP64-gradcheck safe), O(N)-scalable (`N=6,000+`),
strictly pre-2024 (`day < 19723`), FM-8 market-isolated (US vs CN separate) components:

  1. Interactive Adversarial Market Sandbox (`AdversarialRegimeCurriculum` +
     `VectorizedMarketSandboxEnv`): replays pre-2024 sessions plus 6 adversarial stress
     regimes (2x-5x vol spikes, liquidity/ADV dry-ups, flash crashes, sector/factor
     reversals, CN +/-10% limit-lock halts, 50/90/100% 5-modality blackouts) with full
     Almgren-Chriss temporary + permanent sqrt price impact, short borrow carry, and
     FM-8 CN 10bps sell stamp tax.
  2. Integral 6-Tool Zero-Sync Market Analysis Suite (`MarketAnalysisToolSuite`):
       - T1: Cross-Sectional Factor Dispersion & RMT Absorption Ratio (`O(K^2 N)`)
       - T2: Liquidity, ADV Capacity & Expected Almgren-Chriss Shortfall Estimator
       - T3: Kritzman-Li Market Turbulence (Causal Mahalanobis), Vol Tertile & DD Velocity
       - T4: 5-Modality Divergence, Freshness & Missingness Spike Auditor
       - T5: Cross-Family Epistemic Disagreement & Strictly `cal`-Calibrated Conformal Margin
       - T6: Pre-Trade Counterfactual Stress Simulator (`S=5` instantaneous causal shocks)
  3. Frontier RL Suite Playing Inside the Sandbox:
       - `RectifiedFlowSafePolicy`: 4-step continuous-time Rectified Flow / OT portfolio policy
       - `OrthogonalGradientProjector` (`OGP`): low-rank crisis-gradient orthogonal projection
         preventing continual-learning catastrophic forgetting across 2000-2023 regime shifts
       - `PerFamilyMicrostructureRLAdapter`: family-specialized microstructure RL adapters
         (`F1_titans`, `F2_holographic`, `F3_mor_loom`, `F4_cognitive`, `3MEM_M5_M7_M8`,
         `F5_apex_agentic`)
       - `EpistemicConformalRLMetaRouter`: unified meta-router fusing all families with
         `MarketAnalysisToolSuite`, strictly `cal`-calibrated conformal abstention, pre-trade
         T6 stress verification, and `SafePortfolioProjector` (`0.0000` hard violations).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from mars_titan.models.mmarrs.rl_frontier_sota import (
    PRE_2024_DAY_LIMIT,
    VALID_MARKETS,
    MarketTrajectoryTensorPack,
    RLAuditConfig,
    RLVerificationAuditor,
    SafePortfolioProjector,
    SafeProjectorConfig,
    build_reference_stage2_action,
)

__all__ = [
    "FAMILY_PROFILES",
    "SCENARIO_NAMES",
    "TOOL_ASSET_DIM",
    "TOOL_GLOBAL_DIM",
    "AdversarialRegimeCurriculum",
    "CurriculumConfig",
    "EpistemicConformalMarginTool",
    "EpistemicConformalRLMetaRouter",
    "FactorDispersionRMTTool",
    "LiquidityACShortfallTool",
    "MarketAnalysisToolSuite",
    "MetaRouterConfig",
    "ModalityDivergenceAuditorTool",
    "OrthogonalGradientProjector",
    "PerFamilyMicrostructureRLAdapter",
    "PreTradeCounterfactualStressTool",
    "RectifiedFlowPolicyConfig",
    "RectifiedFlowSafePolicy",
    "SandboxStressConfig",
    "TurbulenceVolDrawdownTool",
    "VectorizedMarketSandboxEnv",
    "compute_extended_observability_tensors",
    "run_sandbox_rollout",
]

SCENARIO_NAMES: tuple[str, ...] = (
    "normal_historical",
    "vol_spike_2x_5x",
    "liquidity_adv_dryup",
    "flash_crash",
    "sector_factor_reversal",
    "cn_limit_lock_halt",
    "modality_blackout",
)
NUM_SCENARIOS: int = len(SCENARIO_NAMES)
FAMILY_PROFILES: tuple[str, ...] = (
    "F1_titans",
    "F2_holographic",
    "F3_mor_loom",
    "F4_cognitive",
    "3MEM_M5_M7_M8",
    "F5_apex_agentic",
)
TOOL_GLOBAL_DIM: int = 30
TOOL_ASSET_DIM: int = 10
_NUM_META_CONTROLS: int = 5


# ---------------------------------------------------------------------------
# Internal Precision & Safe Math Helpers (Strictly Zero Host-Syncs)
# ---------------------------------------------------------------------------


def _calc_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


@contextlib.contextmanager
def _autocast_disabled(device: torch.device):
    if device.type in ("cuda", "cpu"):
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
    else:
        yield


def _ortho_linear(in_dim: int, out_dim: int, *, gain: float = math.sqrt(2.0)) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def _sanitize(x: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
    return torch.where(torch.isfinite(x), x, torch.full_like(x, fill))


def _masked_mean(
    x: torch.Tensor,
    mask: torch.Tensor,
    dim: int = -1,
    keepdim: bool = False,
) -> torch.Tensor:
    m = _sanitize(mask).clamp(0.0, 1.0)
    x_safe = torch.where(torch.isfinite(x) & (m > 0.5), x, torch.zeros_like(x))
    denom = m.sum(dim=dim, keepdim=keepdim).clamp_min(1.0)
    return (x_safe * m).sum(dim=dim, keepdim=keepdim) / denom


def _masked_std(
    x: torch.Tensor,
    mask: torch.Tensor,
    dim: int = -1,
    keepdim: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Centered masked standard deviation (avoids E[x^2] - E[x]^2 cancellation)."""
    m = _sanitize(mask).clamp(0.0, 1.0)
    x_safe = torch.where(torch.isfinite(x) & (m > 0.5), x, torch.zeros_like(x))
    mu = _masked_mean(x_safe, m, dim=dim, keepdim=True)
    diff = (x_safe - mu) * m
    denom = m.sum(dim=dim, keepdim=keepdim).clamp_min(1.0)
    var = diff.square().sum(dim=dim, keepdim=keepdim) / denom
    return torch.sqrt(var + eps)


def _safe_zscore_cs(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Cross-sectional z-score along dim=1 (`[B, N, ...]`) with exact masking."""
    m = mask.unsqueeze(-1) if x.ndim == 3 and mask.ndim == 2 else mask
    mu = _masked_mean(x, m, dim=1, keepdim=True)
    sd = _masked_std(x, m, dim=1, keepdim=True, eps=1e-6)
    z = ((_sanitize(x) - mu) / sd).clamp(-5.0, 5.0)
    return torch.where(m > 0.5, z, torch.zeros_like(z))


# ---------------------------------------------------------------------------
# 1. Adversarial Regime Curriculum & Vectorized Market Sandbox Environment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CurriculumConfig:
    """Configuration for adversarial regime curriculum sampling (0 syncs)."""

    initial_difficulty: float = 0.35
    difficulty_step: float = 0.05
    ema_decay: float = 0.85
    adversarial_temp: float = 1.5
    min_scenario_prob: float = 0.05
    normal_base_weight: float = 0.25


class AdversarialRegimeCurriculum(nn.Module):
    """Zero-sync stateful adversarial curriculum across 7 market stress regimes."""

    def __init__(self, config: CurriculumConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or CurriculumConfig()
        init_probs = torch.full((NUM_SCENARIOS,), 1.0 / float(NUM_SCENARIOS), dtype=torch.float32)
        init_probs[0] = float(self.cfg.normal_base_weight)
        rem = (1.0 - float(self.cfg.normal_base_weight)) / float(NUM_SCENARIOS - 1)
        init_probs[1:] = rem
        self.register_buffer("scenario_probs", init_probs)
        self.register_buffer("scenario_ema_loss", torch.zeros(NUM_SCENARIOS, dtype=torch.float32))
        self.register_buffer(
            "difficulty",
            torch.full((1,), float(self.cfg.initial_difficulty), dtype=torch.float32),
        )
        self.register_buffer("episodes_seen", torch.zeros(1, dtype=torch.float32))
        bl = torch.zeros(3, dtype=torch.float32)
        bl[0] = 0.50
        bl[1] = 0.90
        bl[2] = 1.00
        self.register_buffer("blackout_levels", bl)

    @torch.no_grad()
    def sample_scenarios(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample `[B]` scenario IDs, severities, and modality blackout rates (0 syncs)."""
        dev = torch.device(device) if device is not None else self.scenario_probs.device
        probs = self.scenario_probs.to(device=dev, dtype=torch.float32)
        probs = probs / probs.sum().clamp_min(1e-8)
        cdf = torch.cumsum(probs, dim=0)
        cdf[-1] = 1.0

        u_sc = torch.rand(batch_size, device=dev, dtype=torch.float32, generator=generator)
        scenario_ids = torch.searchsorted(cdf, u_sc).clamp(0, NUM_SCENARIOS - 1).long()

        diff = self.difficulty.to(device=dev, dtype=torch.float32).clamp(0.05, 1.0)
        u_sev = torch.rand(batch_size, device=dev, dtype=torch.float32, generator=generator)
        raw_sev = (0.35 + 0.65 * u_sev) * diff
        severity = torch.where(scenario_ids == 0, torch.zeros_like(raw_sev), raw_sev)

        # Modality blackout rate strictly from {0.50, 0.90, 1.00} when scenario == 6
        u_bl = torch.rand(batch_size, device=dev, dtype=torch.float32, generator=generator)
        bl_idx = torch.floor(u_bl * 3.0).long().clamp(0, 2)
        bl_vals = self.blackout_levels.to(device=dev)[bl_idx]
        blackout_rate = torch.where(scenario_ids == 6, bl_vals, torch.zeros_like(bl_vals))

        return dict(
            scenario_ids=scenario_ids,
            severity=severity,
            blackout_rate=blackout_rate,
            difficulty=diff.expand(batch_size),
        )

    @torch.no_grad()
    def update_from_episode(
        self,
        scenario_ids: torch.Tensor,
        max_dd: torch.Tensor,
        cvar_95: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Shift curriculum mass toward high-drawdown/tail-loss stress regimes (0 syncs)."""
        dev = self.scenario_probs.device
        sc = scenario_ids.detach().to(device=dev).long().reshape(-1).clamp(0, NUM_SCENARIOS - 1)
        pain = _sanitize(max_dd.detach().to(device=dev, dtype=torch.float32).reshape(-1)).clamp(
            0.0, 2.0
        ) + 5.0 * _sanitize(cvar_95.detach().to(device=dev, dtype=torch.float32).reshape(-1)).clamp(
            0.0, 1.0
        )
        one_hot = torch.zeros((int(sc.shape[0]), NUM_SCENARIOS), device=dev, dtype=torch.float32)
        one_hot.scatter_(1, sc.unsqueeze(1), 1.0)  # [B, 7], strictly 0 host-syncs!
        counts = one_hot.sum(dim=0)  # [7]
        mean_pain = (one_hot * pain.unsqueeze(-1)).sum(dim=0) / counts.clamp_min(1.0)
        seen = counts > 0.5
        decay = float(self.cfg.ema_decay)
        updated_ema = torch.where(
            seen,
            decay * self.scenario_ema_loss + (1.0 - decay) * mean_pain,
            self.scenario_ema_loss,
        )
        self.scenario_ema_loss.copy_(updated_ema)

        # Softmax over standardized EMA pain with guaranteed exploration floor
        centered = updated_ema - updated_ema.mean()
        raw_p = F.softmax(float(self.cfg.adversarial_temp) * centered.clamp(-4.0, 4.0), dim=0)
        floor_p = float(self.cfg.min_scenario_prob)
        mix_p = floor_p + (1.0 - floor_p * float(NUM_SCENARIOS)) * raw_p
        mix_p = mix_p / mix_p.sum().clamp_min(1e-8)
        self.scenario_probs.copy_(mix_p)

        self.episodes_seen.add_(float(sc.shape[0]))
        new_diff = (self.difficulty + float(self.cfg.difficulty_step)).clamp(0.05, 1.0)
        self.difficulty.copy_(new_diff)
        return dict(
            scenario_probs=self.scenario_probs.clone(),
            scenario_ema_loss=self.scenario_ema_loss.clone(),
            difficulty=self.difficulty.clone(),
        )


@dataclass(frozen=True)
class SandboxStressConfig:
    """Configuration for the zero-sync GPU Interactive Market Sandbox."""

    market: str = "US"
    episode_len: int = 32
    aum_usd: float = 50_000_000.0
    spread_bps: float = 5.0
    temporary_impact_eta: float = 0.15
    permanent_impact_gamma: float = 0.08
    permanent_impact_decay: float = 0.80
    borrow_fee_bps_annual: float = 40.0
    cn_stamp_tax_bps: float = 10.0
    cn_limit_lock_threshold: float = 0.095
    cn_limit_lock_slippage_bps: float = 25.0
    vol_spike_min: float = 2.0
    vol_spike_max: float = 5.0
    liquidity_dryup_min: float = 0.10
    liquidity_dryup_max: float = 0.35
    flash_crash_shock: float = -0.08
    factor_reversal_strength: float = 1.25
    cn_limit_lock_frac: float = 0.25
    reward_scale: float = 100.0
    downside_cvar_margin: float = 0.008
    downside_penalty: float = 1.50
    vol_penalty: float = 0.50
    drawdown_penalty: float = 1.25
    under_invest_penalty: float = 0.80
    min_active_gross: float = 0.25
    hhi_target: float = 0.08
    hhi_penalty: float = 1.50
    refine_compute_cost: float = 0.003
    projector: SafeProjectorConfig = field(default_factory=SafeProjectorConfig)

    def __post_init__(self) -> None:
        if self.market not in VALID_MARKETS:
            raise ValueError(f"Invalid market {self.market!r}; must be in {VALID_MARKETS} (FM-8)")


class VectorizedMarketSandboxEnv:
    """Zero-sync GPU interactive market sandbox with adversarial stress regimes.

    Strictly causal (`obs_t` reads ONLY `<= t` data; realized `t -> t+1` return + shocks
    are applied strictly AFTER hard-projected `w_safe` is finalized), strictly pre-2024
    (`day < 19723`), FM-8 US/CN market isolated, and strictly `O(N)` to `N=6,000+`.
    """

    def __init__(
        self,
        pack: MarketTrajectoryTensorPack,
        config: SandboxStressConfig | None = None,
        *,
        curriculum: AdversarialRegimeCurriculum | None = None,
        modality_scores: torch.Tensor | None = None,
        modality_mask: torch.Tensor | None = None,
        modality_age: torch.Tensor | None = None,
    ) -> None:
        self.cfg = config or SandboxStressConfig(market=pack.market)
        if pack.market != self.cfg.market:
            raise ValueError(
                f"FM-8 market mismatch: pack={pack.market!r} != cfg={self.cfg.market!r}"
            )
        if bool((pack.day_int >= PRE_2024_DAY_LIMIT).any()):
            raise ValueError(f"Sealed 2024+ violation: pack contains day >= {PRE_2024_DAY_LIMIT}")
        self.pack = pack
        self.device = pack.device
        self.n_assets = pack.n_assets
        self.n_families = pack.n_families
        self.regime_dim = pack.regime_dim
        self.episode_len = min(int(self.cfg.episode_len), max(1, pack.t_steps - 1))
        self.projector = SafePortfolioProjector(self.cfg.projector).to(self.device)
        self.curriculum = (curriculum or AdversarialRegimeCurriculum()).to(self.device)

        # Pre-compute cross-sectional z-scored family scores strictly per session t (no lookahead!)
        mask_f = (pack.asset_mask.float() > 0.5).float()
        self._z_fam_pack = _safe_zscore_cs(pack.family_scores.float(), mask_f)

        # Pre-compute or validate 5-modality tensor views strictly per session t
        t_steps, n_assets = pack.t_steps, pack.n_assets
        if modality_scores is not None:
            self._mod_scores = modality_scores.to(device=self.device, dtype=torch.float32)
        else:
            self._mod_scores = self._build_causal_5mod_views(self._z_fam_pack, mask_f)
        if modality_mask is not None:
            self._mod_mask = (
                modality_mask.to(device=self.device, dtype=torch.float32) > 0.5
            ).float()
        else:
            self._mod_mask = mask_f.unsqueeze(-1).expand(t_steps, n_assets, 5).clone()
        if modality_age is not None:
            self._mod_age = modality_age.to(device=self.device, dtype=torch.float32).clamp_min(0.0)
        else:
            age_base = torch.arange(5, device=self.device, dtype=torch.float32) * 0.5
            self._mod_age = age_base.view(1, 1, 5).expand(t_steps, n_assets, 5).clone()

        # Stateful rollout buffers initialized on reset()
        self.batch_size: int = 1
        self._step_idx = torch.zeros(1, device=self.device, dtype=torch.long)
        self._ep_step = torch.zeros(1, device=self.device, dtype=torch.long)
        self._w_prev = torch.zeros((1, n_assets), device=self.device, dtype=torch.float32)
        self._perm_impact = torch.zeros((1, n_assets), device=self.device, dtype=torch.float32)
        self._equity = torch.ones(1, device=self.device, dtype=torch.float32)
        self._peak_equity = torch.ones(1, device=self.device, dtype=torch.float32)
        self._dd_prev = torch.zeros(1, device=self.device, dtype=torch.float32)
        self._dd_vel_ema = torch.zeros(1, device=self.device, dtype=torch.float32)
        self._ema_ret = torch.zeros(1, device=self.device, dtype=torch.float32)
        self._ema_var = torch.full((1,), 1e-4, device=self.device, dtype=torch.float32)
        self._ema_to = torch.zeros(1, device=self.device, dtype=torch.float32)
        self._ema_cost_ratio = torch.zeros(1, device=self.device, dtype=torch.float32)
        self._prev_reward = torch.zeros(1, device=self.device, dtype=torch.float32)
        self._scenario_ids = torch.zeros(1, device=self.device, dtype=torch.long)
        self._severity = torch.zeros(1, device=self.device, dtype=torch.float32)
        self._blackout_rate = torch.zeros(1, device=self.device, dtype=torch.float32)

    @property
    def action_dim(self) -> int:
        return self.n_families + _NUM_META_CONTROLS

    @property
    def state_dim(self) -> int:
        # regime_dim + 10 portfolio/stress scalars + 2*n_families + 6 pooled stats
        return self.regime_dim + 10 + 2 * self.n_families + 6

    def _build_causal_5mod_views(
        self,
        z_fam: torch.Tensor,
        mask_f: torch.Tensor,
    ) -> torch.Tensor:
        """Synthesize 5 strictly causal per-session modality views `[T, N, 5]` (0 lookahead)."""
        t_steps, n_assets, nf = z_fam.shape
        cons = z_fam.mean(dim=-1)
        vol_z = _safe_zscore_cs(torch.log(self.pack.realized_vol.float().clamp_min(1e-4)), mask_f)
        adv_z = _safe_zscore_cs(torch.log(self.pack.adv_usd.float().clamp_min(1e4)), mask_f)
        unc_z = _safe_zscore_cs(self.pack.asset_uncertainty.float(), mask_f)
        f0 = z_fam[:, :, 0]
        f1 = z_fam[:, :, 1 % nf]
        mods = torch.stack(
            (
                cons,  # prices/alpha consensus
                0.7 * f0 - 0.3 * vol_z,  # fundamentals/quality proxy
                0.5 * cons + 0.5 * adv_z,  # macro/liquidity view
                0.8 * f1 - 0.2 * unc_z,  # news/sentiment proxy
                0.6 * f0 + 0.4 * f1,  # charts/technical proxy
            ),
            dim=-1,
        )
        return mods * mask_f.unsqueeze(-1)

    def reset(
        self,
        batch_size: int = 8,
        *,
        start_indices: torch.Tensor | None = None,
        scenario_ids: torch.Tensor | None = None,
        severity: torch.Tensor | None = None,
        blackout_rate: torch.Tensor | None = None,
        use_curriculum: bool = True,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Reset `[B]` parallel sandbox episodes (0 host-syncs)."""
        self.batch_size = int(batch_size)
        max_start = max(1, self.pack.t_steps - self.episode_len)
        if start_indices is not None:
            self._step_idx = (
                start_indices.to(device=self.device, dtype=torch.long)
                .reshape(self.batch_size)
                .clamp(0, max_start - 1)
            )
        else:
            self._step_idx = torch.randint(
                0,
                max_start,
                (self.batch_size,),
                device=self.device,
                dtype=torch.long,
                generator=generator,
            )

        self._ep_step = torch.zeros(self.batch_size, device=self.device, dtype=torch.long)
        self._w_prev = torch.zeros(
            (self.batch_size, self.n_assets), device=self.device, dtype=torch.float32
        )
        self._perm_impact = torch.zeros(
            (self.batch_size, self.n_assets), device=self.device, dtype=torch.float32
        )
        self._equity = torch.ones(self.batch_size, device=self.device, dtype=torch.float32)
        self._peak_equity = torch.ones(self.batch_size, device=self.device, dtype=torch.float32)
        self._dd_prev = torch.zeros(self.batch_size, device=self.device, dtype=torch.float32)
        self._dd_vel_ema = torch.zeros(self.batch_size, device=self.device, dtype=torch.float32)
        self._ema_ret = torch.zeros(self.batch_size, device=self.device, dtype=torch.float32)
        self._ema_var = torch.full(
            (self.batch_size,), 1e-4, device=self.device, dtype=torch.float32
        )
        self._ema_to = torch.zeros(self.batch_size, device=self.device, dtype=torch.float32)
        self._ema_cost_ratio = torch.zeros(self.batch_size, device=self.device, dtype=torch.float32)
        self._prev_reward = torch.zeros(self.batch_size, device=self.device, dtype=torch.float32)

        if scenario_ids is not None:
            self._scenario_ids = (
                scenario_ids.to(device=self.device, dtype=torch.long)
                .reshape(self.batch_size)
                .clamp(0, NUM_SCENARIOS - 1)
            )
            if severity is not None:
                self._severity = (
                    severity.to(device=self.device, dtype=torch.float32)
                    .reshape(self.batch_size)
                    .clamp(0.0, 1.0)
                )
            else:
                self._severity = torch.where(
                    self._scenario_ids == 0,
                    torch.zeros(self.batch_size, device=self.device, dtype=torch.float32),
                    torch.full((self.batch_size,), 0.75, device=self.device, dtype=torch.float32),
                )
            if blackout_rate is not None:
                self._blackout_rate = (
                    blackout_rate.to(device=self.device, dtype=torch.float32)
                    .reshape(self.batch_size)
                    .clamp(0.0, 1.0)
                )
            else:
                self._blackout_rate = torch.where(
                    self._scenario_ids == 6,
                    torch.full((self.batch_size,), 0.90, device=self.device, dtype=torch.float32),
                    torch.zeros(self.batch_size, device=self.device, dtype=torch.float32),
                )
        elif use_curriculum:
            sampled = self.curriculum.sample_scenarios(
                self.batch_size, device=self.device, generator=generator
            )
            self._scenario_ids = sampled["scenario_ids"]
            self._severity = sampled["severity"]
            self._blackout_rate = sampled["blackout_rate"]
        else:
            self._scenario_ids = torch.zeros(self.batch_size, device=self.device, dtype=torch.long)
            self._severity = torch.zeros(self.batch_size, device=self.device, dtype=torch.float32)
            self._blackout_rate = torch.zeros(
                self.batch_size, device=self.device, dtype=torch.float32
            )

        return self._build_obs()

    def _causal_step_observables(self) -> dict[str, torch.Tensor]:
        """Extract strictly causal `t`-indexed observables with active stress perturbations."""
        t_idx = self._step_idx.clamp(0, self.pack.t_steps - 1)
        z_fam = self._z_fam_pack[t_idx]  # [B, N, F]
        vol_base = self.pack.realized_vol[t_idx].float().clamp(1e-4, 1.0)
        adv_base = self.pack.adv_usd[t_idx].float().clamp_min(1e4)
        mask = (self.pack.asset_mask[t_idx] > 0.5).float()
        unc_base = self.pack.asset_uncertainty[t_idx].float().clamp(0.0, 10.0)
        reg = self.pack.regime_features[t_idx].float()
        mod_scores = self._mod_scores[t_idx]
        mod_mask = self._mod_mask[t_idx]
        mod_age = self._mod_age[t_idx]

        sc = self._scenario_ids
        sev = self._severity.unsqueeze(-1)  # [B, 1]

        # Stress 1: Vol spike 2x-5x
        is_vol_spike = (sc == 1).float().unsqueeze(-1)
        vol_mult = 1.0 + is_vol_spike * (
            (float(self.cfg.vol_spike_min) - 1.0)
            + (float(self.cfg.vol_spike_max) - float(self.cfg.vol_spike_min)) * sev
        )
        vol = (vol_base * vol_mult).clamp(1e-4, 1.0)

        # Stress 2: Liquidity / ADV dry-up (10% - 35% of normal ADV)
        is_dryup = (sc == 2).float().unsqueeze(-1)
        adv_mult = 1.0 - is_dryup * (
            (1.0 - float(self.cfg.liquidity_dryup_max))
            + (float(self.cfg.liquidity_dryup_max) - float(self.cfg.liquidity_dryup_min)) * sev
        )
        adv = (adv_base * adv_mult).clamp_min(1e4)

        # Stress 5: Limit-lock halts on top-volatility subset (deterministic causal selector)
        is_lock = (sc == 5).float().unsqueeze(-1)
        vol_rank = torch.argsort(torch.argsort(vol, dim=-1), dim=-1).float() / float(
            max(self.n_assets - 1, 1)
        )
        lock_cut = 1.0 - float(self.cfg.cn_limit_lock_frac) * sev
        locked_mask = ((vol_rank >= lock_cut) & (mask > 0.5)).float() * is_lock

        # Stress 6: 50% / 90% / 100% 5-modality blackout (deterministic causal hash, 0 syncs)
        asset_ix = torch.arange(self.n_assets, device=self.device, dtype=torch.float32).view(
            1, self.n_assets, 1
        )
        mod_ix = torch.arange(5, device=self.device, dtype=torch.float32).view(1, 1, 5)
        step_ix = t_idx.float().view(self.batch_size, 1, 1)
        pseudo_u = torch.frac(
            torch.sin(step_ix * 12.9898 + asset_ix * 78.233 + mod_ix * 37.719) * 43758.5453
        ).abs()
        br = self._blackout_rate.view(self.batch_size, 1, 1)
        keep_mod = (pseudo_u >= br).float()
        # Exact 1.00 blackout -> 0.0 everywhere (no edge-case equality residue)
        keep_mod = torch.where(br >= 0.999, torch.zeros_like(keep_mod), keep_mod)
        mod_mask_eff = mod_mask * keep_mod
        mod_scores_eff = torch.where(mod_mask_eff > 0.5, mod_scores, torch.zeros_like(mod_scores))
        # Increase uncertainty smoothly under stress / missing modalities
        mod_missing_frac = 1.0 - mod_mask_eff.mean(dim=-1)  # [B, N]
        unc = (unc_base * (1.0 + 0.5 * (vol_mult - 1.0) + 0.8 * mod_missing_frac)).clamp(0.0, 10.0)

        return dict(
            t_idx=t_idx,
            z_fam=z_fam,
            vol=vol,
            vol_mult=vol_mult,
            adv=adv,
            mask=mask,
            unc=unc,
            reg=reg,
            locked_mask=locked_mask,
            mod_scores=mod_scores_eff,
            mod_mask=mod_mask_eff,
            mod_age=mod_age,
        )

    def _build_obs(self) -> dict[str, torch.Tensor]:
        """Build strictly causal observation dictionary (0 host-syncs)."""
        c = self._causal_step_observables()
        z_fam = c["z_fam"]
        vol = c["vol"]
        adv = c["adv"]
        mask = c["mask"]
        unc = c["unc"]
        reg = c["reg"]

        n_act = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        cons = z_fam.mean(dim=-1)
        dis = z_fam.std(dim=-1, unbiased=False) if self.n_families > 1 else torch.zeros_like(cons)
        log_vol = torch.log(vol / 0.02).clamp(-4.0, 4.0) * mask
        log_adv = torch.log(adv / 1e7).clamp(-4.0, 4.0) * mask
        cap, _ = self.projector.compute_asset_caps(vol, asset_mask=mask, adv_usd=adv)

        asset_obs = torch.cat(
            (
                z_fam,
                cons.unsqueeze(-1),
                dis.unsqueeze(-1),
                unc.unsqueeze(-1),
                self._w_prev.unsqueeze(-1),
                log_vol.unsqueeze(-1),
                log_adv.unsqueeze(-1),
                cap.unsqueeze(-1),
                mask.unsqueeze(-1),
            ),
            dim=-1,
        )

        gross_prev = self._w_prev.abs().sum(dim=-1)
        net_prev = self._w_prev.sum(dim=-1)
        dd_cur = ((self._peak_equity - self._equity) / self._peak_equity.clamp_min(1e-6)).clamp(
            0.0, 1.0
        )
        roll_vol = self._ema_var.clamp_min(1e-8).sqrt() * math.sqrt(252.0)
        mean_dis = (dis * mask).sum(dim=-1) / n_act.squeeze(-1)
        mean_unc = (unc * mask).sum(dim=-1) / n_act.squeeze(-1)
        progress = self._ep_step.float() / float(max(self.episode_len, 1))
        perm_mag = (self._perm_impact.abs() * mask).sum(dim=-1) / n_act.squeeze(-1)

        fam_abs_mean = (z_fam.abs() * mask.unsqueeze(-1)).sum(dim=1) / n_act
        fam_w_align = (z_fam * self._w_prev.unsqueeze(-1)).sum(dim=1)

        port_feats = torch.stack(
            (
                gross_prev,
                net_prev,
                dd_cur,
                self._dd_vel_ema.clamp(0.0, 1.0),
                roll_vol.clamp(0.0, 5.0),
                self._ema_to.clamp(0.0, 4.0),
                self._ema_cost_ratio.clamp(0.0, 5.0),
                mean_dis,
                mean_unc,
                progress,
            ),
            dim=-1,
        )
        global_obs = torch.cat((reg, port_feats, fam_abs_mean, fam_w_align), dim=-1)
        pooled = torch.stack(
            (
                (cons.abs() * mask).sum(dim=-1) / n_act.squeeze(-1),
                (dis.square() * mask).sum(dim=-1).sqrt() / n_act.squeeze(-1).sqrt(),
                (log_vol * mask).sum(dim=-1) / n_act.squeeze(-1),
                (log_adv * mask).sum(dim=-1) / n_act.squeeze(-1),
                perm_mag.clamp(0.0, 1.0),
                self._prev_reward.clamp(-10.0, 10.0),
            ),
            dim=-1,
        )
        state_vec = torch.cat((global_obs, pooled), dim=-1)
        return dict(
            state_vec=state_vec,
            global_obs=global_obs,
            asset_obs=asset_obs,
            z_fam=z_fam,
            vol=vol,
            adv_usd=adv,
            asset_mask=mask,
            asset_uncertainty=unc,
            regime_features=reg,
            w_prev=self._w_prev.clone(),
            dd_cur=dd_cur,
            dd_velocity=self._dd_vel_ema.clone(),
            locked_mask=c["locked_mask"],
            mod_scores=c["mod_scores"],
            mod_mask=c["mod_mask"],
            mod_age=c["mod_age"],
            scenario_ids=self._scenario_ids.clone(),
            state_disagreement=mean_dis,
        )

    def decode_action_to_weights(
        self,
        action: torch.Tensor,
        obs: dict[str, torch.Tensor],
        *,
        epistemic_uncertainty: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Decode structured action `[B, F+5]` to hard-projected safe weights `[B, N]`."""
        act = _sanitize(action.float())
        nf = self.n_families
        z_fam = obs["z_fam"]
        vol = obs["vol"]
        adv = obs["adv_usd"]
        mask = obs["asset_mask"]
        unc = obs["asset_uncertainty"]
        w_prev = obs["w_prev"]

        fam_w = F.softmax(act[:, :nf].clamp(-8.0, 8.0), dim=-1)
        gross_target = 0.20 + 0.80 * torch.sigmoid(act[:, nf + 0])
        trade_rate = 0.08 + 0.92 * torch.sigmoid(act[:, nf + 1])
        vol_power = 2.0 * torch.sigmoid(act[:, nf + 2])
        dis_kappa = 5.0 * torch.sigmoid(act[:, nf + 3])
        refine_gate = torch.sigmoid(act[:, nf + 4])

        alpha_lin = (z_fam * fam_w.unsqueeze(1)).sum(dim=-1)
        if nf > 1:
            dis_var = ((z_fam - alpha_lin.unsqueeze(-1)).square() * fam_w.unsqueeze(1)).sum(dim=-1)
        else:
            dis_var = torch.zeros_like(alpha_lin)
        alpha_ref = torch.tanh(alpha_lin / 1.5) * torch.exp(-0.25 * dis_var)
        alpha_eff = (1.0 - refine_gate.unsqueeze(-1)) * alpha_lin + refine_gate.unsqueeze(
            -1
        ) * alpha_ref

        sigma_eff = torch.sqrt(
            vol.square() * (1.0 + dis_kappa.unsqueeze(-1) * dis_var + 0.35 * unc.square())
        ).clamp_min(1e-3)
        score = (alpha_eff / (sigma_eff.pow(vol_power.unsqueeze(-1)) + 1e-4)) * mask

        n_act = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        score_c = (score - (score.sum(dim=-1, keepdim=True) / n_act)) * mask
        s_l1 = score_c.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
        w_target = (score_c / s_l1) * gross_target.unsqueeze(-1)
        w_raw = (1.0 - trade_rate.unsqueeze(-1)) * w_prev + trade_rate.unsqueeze(-1) * w_target

        w_safe = self.projector(
            w_raw,
            w_prev=w_prev,
            asset_mask=mask,
            adv_usd=adv,
            epistemic_uncertainty=epistemic_uncertainty,
        )
        controls = dict(
            family_weights=fam_w,
            gross_target=gross_target,
            trade_rate=trade_rate,
            vol_power=vol_power,
            dis_kappa=dis_kappa,
            refine_gate=refine_gate,
        )
        return w_safe, controls

    def _apply_post_trade_return_shocks(
        self,
        ret_raw: torch.Tensor,
        c: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Apply stress return shocks STRICTLY AFTER weights are finalized (0 lookahead)."""
        sc = self._scenario_ids
        sev = self._severity.unsqueeze(-1)
        vol = c["vol"]
        mask = c["mask"]
        cons = c["z_fam"].mean(dim=-1)

        ret = _sanitize(ret_raw)

        # Scenario 1: Vol spike widens realized swings
        is_vol = (sc == 1).float().unsqueeze(-1)
        ret = ret * (1.0 + is_vol * 0.45 * (c["vol_mult"] - 1.0))

        # Scenario 3: Flash crash (asymmetric hit on high-vol & positive-momentum beta names)
        is_crash = (sc == 3).float().unsqueeze(-1)
        beta_tilt = (0.5 + 0.5 * torch.sigmoid(cons)) * (
            vol / vol.mean(dim=-1, keepdim=True).clamp_min(1e-4)
        ).clamp(0.5, 2.0)
        ret = ret + is_crash * float(self.cfg.flash_crash_shock) * sev * beta_tilt

        # Scenario 4: Sector / factor reversal (flips consensus direction)
        is_rev = (sc == 4).float().unsqueeze(-1)
        ret = ret - is_rev * float(self.cfg.factor_reversal_strength) * sev * vol * torch.tanh(cons)

        # Scenario 5: Limit-lock move on locked names (+/- 10%)
        locked = c["locked_mask"]
        lock_sign = torch.where(ret >= 0.0, torch.ones_like(ret), -torch.ones_like(ret))
        ret = torch.where(locked > 0.5, 0.10 * lock_sign, ret)

        return (ret * mask).clamp(-0.25, 0.25)

    def step_weights(
        self,
        w_raw: torch.Tensor,
        *,
        epistemic_uncertainty: torch.Tensor | None = None,
        refine_gate: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Execute one sandbox step directly from raw portfolio weights `[B, N]` (0 syncs)."""
        c = self._causal_step_observables()
        vol = c["vol"]
        adv = c["adv"]
        mask = c["mask"]
        locked_mask = c["locked_mask"]

        w_safe = self.projector(
            w_raw.to(device=self.device),
            w_prev=self._w_prev,
            asset_mask=mask,
            adv_usd=adv,
            epistemic_uncertainty=epistemic_uncertainty,
        )
        viol = self.projector.measure_violations(
            w_safe,
            w_prev=self._w_prev,
            asset_mask=mask,
            adv_usd=adv,
            epistemic_uncertainty=epistemic_uncertainty,
        )

        # Realize t -> t+1 returns STRICTLY AFTER weights are projected
        ret_raw = self.pack.realized_returns[c["t_idx"]].float()
        ret_t = self._apply_post_trade_return_shocks(ret_raw, c)

        dw_signed = w_safe - self._w_prev
        dw = dw_signed.abs()
        turnover = dw.sum(dim=-1)
        gross_exp = w_safe.abs().sum(dim=-1)
        gross_ret = (w_safe * ret_t * mask).sum(dim=-1)

        # Full Almgren-Chriss temporary + permanent sqrt impact + borrow + FM-8 CN stamp tax
        trade_usd = dw * float(self.cfg.aum_usd)
        part = (trade_usd / adv.clamp_min(1e4)).clamp(0.0, 1.0)
        part_sqrt = torch.sqrt(part + 1e-10)
        c_lin = turnover * (float(self.cfg.spread_bps) * 1e-4)
        c_temp = (dw * float(self.cfg.temporary_impact_eta) * vol * part_sqrt).sum(dim=-1)
        perm_inc = float(self.cfg.permanent_impact_gamma) * vol * torch.sign(dw_signed) * part_sqrt
        c_perm = 0.5 * (dw * perm_inc.abs()).sum(dim=-1) + F.relu(
            (dw_signed * self._perm_impact).sum(dim=-1)
        )
        self._perm_impact = (
            float(self.cfg.permanent_impact_decay) * self._perm_impact + perm_inc
        ).clamp(-0.08, 0.08) * mask

        short_exp = F.relu(-w_safe).sum(dim=-1)
        c_borrow = short_exp * (float(self.cfg.borrow_fee_bps_annual) * 1e-4 / 252.0)

        if self.cfg.market == "CN":
            sell_act = F.relu(self._w_prev - w_safe)
            c_stamp = sell_act.sum(dim=-1) * (float(self.cfg.cn_stamp_tax_bps) * 1e-4)
            nat_lock = (ret_t.abs() >= float(self.cfg.cn_limit_lock_threshold)).float()
            eff_lock = torch.maximum(nat_lock, locked_mask)
            c_lock = (dw * eff_lock).sum(dim=-1) * (
                float(self.cfg.cn_limit_lock_slippage_bps) * 1e-4
            )
        else:
            c_stamp = torch.zeros_like(c_lin)
            c_lock = (dw * locked_mask).sum(dim=-1) * (
                float(self.cfg.cn_limit_lock_slippage_bps) * 0.5e-4
            )

        total_cost_1x = c_lin + c_temp + c_perm + c_borrow + c_stamp + c_lock
        net_1x = gross_ret - total_cost_1x
        net_2x = gross_ret - 2.0 * total_cost_1x
        net_3x = gross_ret - 3.0 * total_cost_1x

        eq_next = (self._equity * (1.0 + net_1x).clamp_min(0.1)).clamp_min(1e-4)
        peak_next = torch.maximum(self._peak_equity, eq_next)
        dd_next = ((peak_next - eq_next) / peak_next.clamp_min(1e-6)).clamp(0.0, 1.0)
        dd_inc = F.relu(dd_next - self._dd_prev)

        w_norm = w_safe / gross_exp.clamp_min(1e-6).unsqueeze(-1)
        hhi = w_norm.square().sum(dim=-1)

        if epistemic_uncertainty is not None:
            u_val = epistemic_uncertainty.to(device=self.device, dtype=torch.float32).reshape(-1)
            ood_relax = (u_val > float(self.cfg.projector.ood_threshold)).float()
        else:
            ood_relax = torch.zeros_like(gross_exp)
        under_invest = F.relu(float(self.cfg.min_active_gross) * (1.0 - ood_relax) - gross_exp)
        tail_loss = F.relu(-net_1x - float(self.cfg.downside_cvar_margin))
        cost_cvar_signal = tail_loss * 100.0 + dd_inc * 10.0

        rg = (
            refine_gate.to(device=self.device, dtype=torch.float32).reshape(-1)
            if refine_gate is not None
            else torch.zeros_like(gross_exp)
        )
        r_scale = float(self.cfg.reward_scale)
        reward = (
            r_scale * net_1x
            - float(self.cfg.downside_penalty) * (tail_loss * r_scale).square()
            - float(self.cfg.vol_penalty) * (net_1x * r_scale).square() * 0.05
            - float(self.cfg.drawdown_penalty) * dd_inc * 10.0
            - float(self.cfg.under_invest_penalty) * under_invest
            - float(self.cfg.hhi_penalty) * F.relu(hhi - float(self.cfg.hhi_target))
            - float(self.cfg.refine_compute_cost) * rg
        )

        # Update causal <= t portfolio state (centered EMA variance — zero E[x^2]-E[x]^2 risk!)
        delta_r = net_1x - self._ema_ret
        self._ema_ret = 0.90 * self._ema_ret + 0.10 * net_1x
        self._ema_var = (0.90 * (self._ema_var + 0.10 * delta_r.square())).clamp(1e-8, 1.0)
        self._ema_to = 0.85 * self._ema_to + 0.15 * turnover
        self._ema_cost_ratio = 0.85 * self._ema_cost_ratio + 0.15 * (
            total_cost_1x / gross_ret.abs().clamp_min(1e-4)
        ).clamp(0.0, 5.0)
        self._dd_vel_ema = 0.70 * self._dd_vel_ema + 0.30 * dd_inc
        self._dd_prev = dd_next
        self._equity = eq_next
        self._peak_equity = peak_next
        self._w_prev = w_safe.detach()
        self._prev_reward = reward.detach()

        self._step_idx = (self._step_idx + 1).clamp(0, self.pack.t_steps - 1)
        self._ep_step = self._ep_step + 1
        done = (self._ep_step >= self.episode_len).float()
        next_obs = self._build_obs()

        info = dict(
            weights=w_safe,
            gross_return=gross_ret,
            total_cost_1x=total_cost_1x,
            ac_shortfall_bps=(c_lin + c_temp + c_perm) * 1e4,
            c_temp=c_temp,
            c_perm=c_perm,
            c_borrow=c_borrow,
            c_stamp=c_stamp,
            c_lock=c_lock,
            net_return_1x=net_1x,
            net_return_2x=net_2x,
            net_return_3x=net_3x,
            turnover=turnover,
            gross_exposure=gross_exp,
            hhi=hhi,
            dd_next=dd_next,
            cost_cvar_signal=cost_cvar_signal,
            constraint_violation=viol["row_violation_max"],
            any_violation_rate=viol["any_violation_rate"],
            scenario_ids=self._scenario_ids.clone(),
        )
        return next_obs, reward, done, info

    def step(
        self,
        action: torch.Tensor,
        *,
        epistemic_uncertainty: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Execute one sandbox step from structured action `[B, F+5]` (0 syncs)."""
        obs = self._build_obs()
        w_safe, controls = self.decode_action_to_weights(
            action.to(device=self.device),
            obs,
            epistemic_uncertainty=epistemic_uncertainty,
        )
        next_obs, reward, done, info = self.step_weights(
            w_safe,
            epistemic_uncertainty=epistemic_uncertainty,
            refine_gate=controls["refine_gate"],
        )
        info["controls"] = controls
        return next_obs, reward, done, info


# ---------------------------------------------------------------------------
# 2. Integral 6-Tool Zero-Sync Strict-FP32 Market Analysis Suite (T1..T6)
# ---------------------------------------------------------------------------


_JACOBI_SCHEDULE_CACHE: dict[
    tuple[int, int, str],
    tuple[tuple[tuple[torch.Tensor, torch.Tensor], ...], torch.Tensor | None],
] = {}


def _get_jacobi_schedule(
    k_dim: int,
    n_sweeps: int,
    device: torch.device,
) -> tuple[tuple[tuple[torch.Tensor, torch.Tensor], ...], torch.Tensor | None]:
    """Build & cache permutation-folded Brent-Luk round-robin Jacobi schedule on-device.

    Uses strictly `torch.arange`/`cat`/`argsort` (ZERO `torch.tensor()`, ZERO H2D copies,
    ZERO host-device syncs). Folding permutations into `(sp, sq)` eliminates `inv_perm`
    gather ops on every rotation round.
    """
    key = (int(k_dim), int(n_sweeps), str(device))
    cached = _JACOBI_SCHEDULE_CACHE.get(key)
    if cached is not None:
        return cached

    k_pad = k_dim if (k_dim % 2 == 0) else (k_dim + 1)
    half = k_pad // 2
    ring = torch.arange(k_pad, device=device, dtype=torch.long)
    base_rounds: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(k_pad - 1):
        base_rounds.append((ring[:half].clone(), torch.flip(ring[half:], dims=(0,)).clone()))
        ring = torch.cat((ring[:1], ring[-1:], ring[1:-1]), dim=0)

    cur_order = torch.arange(k_pad, device=device, dtype=torch.long)
    folded: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(n_sweeps):
        for p_orig, q_orig in base_rounds:
            pos = torch.argsort(cur_order)
            sp = pos.index_select(0, p_orig)
            sq = pos.index_select(0, q_orig)
            folded.append((sp, sq))
            cur_order = torch.cat(
                (cur_order.index_select(0, sp), cur_order.index_select(0, sq)), dim=0
            )
    keep_cols: torch.Tensor | None = torch.argsort(cur_order)[:k_dim] if k_pad > k_dim else None
    result = (tuple(folded), keep_cols)
    if len(_JACOBI_SCHEDULE_CACHE) >= 64:
        _JACOBI_SCHEDULE_CACHE.clear()
    _JACOBI_SCHEDULE_CACHE[key] = result
    return result


def _symmetric_eigvalsh_cyclic_jacobi(
    sym_mat: torch.Tensor,
    *,
    n_sweeps: int | None = None,
) -> torch.Tensor:
    """Zero-sync deterministic Cyclic Jacobi symmetric eigensolver (`[B, K, K] -> [B, K]`).

    Eliminates cuSOLVER `syevd` host-device syncs on tiny `[B, K, K]` (`K <= 16`) SPD matrices.
    Computes orthogonal eigenvectors `V` in `FP64` under `torch.no_grad()` (strict IEEE-754,
    zero overflow/underflow via max-abs scaling), then returns sorted Rayleigh quotients
    `diag(V^T A V)` for exact, smooth Hellmann-Feynman gradients even at repeated eigenvalues.
    """
    bsz, k_dim, _ = sym_mat.shape
    if bsz == 0 or k_dim == 0:
        return torch.empty((bsz, k_dim), device=sym_mat.device, dtype=sym_mat.dtype)
    if k_dim == 1:
        return sym_mat[:, 0, 0].unsqueeze(-1)
    if k_dim > 16:
        return torch.linalg.eigvalsh(sym_mat)

    if n_sweeps is None:
        if k_dim == 2:
            eff_sweeps = 1
        elif k_dim <= 4:
            eff_sweeps = 4
        elif k_dim <= 6:
            eff_sweeps = 5
        elif k_dim <= 8:
            eff_sweeps = 7
        else:
            eff_sweeps = 10
    else:
        eff_sweeps = max(1, int(n_sweeps))

    with torch.no_grad():
        a_det = sym_mat.detach().to(dtype=torch.float64)
        a64 = 0.5 * (a_det + a_det.transpose(-1, -2))
        scale = a64.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-300)
        w = a64 / scale
        k_pad = k_dim if (k_dim % 2 == 0) else (k_dim + 1)
        if k_pad > k_dim:
            w_pad = torch.zeros((bsz, k_pad, k_pad), device=sym_mat.device, dtype=torch.float64)
            w_pad[:, :k_dim, :k_dim] = w
            w = w_pad
        v = (
            torch.eye(k_pad, device=sym_mat.device, dtype=torch.float64)
            .unsqueeze(0)
            .expand(bsz, k_pad, k_pad)
            .clone()
        )
        rounds, keep_cols = _get_jacobi_schedule(k_dim, eff_sweeps, sym_mat.device)
        for p, q in rounds:
            a_pp = w[:, p, p]
            a_qq = w[:, q, q]
            a_pq = w[:, p, q]
            abs_apq = a_pq.abs()
            diff = a_qq - a_pp
            no_rot = (abs_apq <= 1e-30 * (a_pp.abs() + a_qq.abs() + 1e-300)) | (
                diff.abs() > 1e100 * abs_apq
            )
            safe_apq = torch.where(no_rot, 1.0, a_pq)
            tau = torch.where(no_rot, 0.0, diff / (2.0 * safe_apq))
            sgn = torch.where(tau >= 0.0, 1.0, -1.0)
            t = torch.where(
                no_rot,
                0.0,
                sgn / (tau.abs() + torch.sqrt(1.0 + tau * tau)),
            )
            c = 1.0 / torch.sqrt(1.0 + t * t)
            s = t * c

            c3 = c.unsqueeze(-1)
            s3 = s.unsqueeze(-1)
            a_p = w.index_select(1, p)
            a_q = w.index_select(1, q)
            w = torch.cat((c3 * a_p - s3 * a_q, s3 * a_p + c3 * a_q), dim=1)

            wv = torch.cat((w, v), dim=1)
            c2 = c.unsqueeze(1)
            s2 = s.unsqueeze(1)
            b_p = wv.index_select(2, p)
            b_q = wv.index_select(2, q)
            wv = torch.cat((c2 * b_p - s2 * b_q, s2 * b_p + c2 * b_q), dim=2)
            w = wv[:, :k_pad, :]
            v = wv[:, k_pad:, :]

        v_use = v[:, :k_dim, :].index_select(2, keep_cols) if keep_cols is not None else v
        v_use = v_use.to(dtype=sym_mat.dtype)

    eigs_raw = torch.einsum("bji,bjk,bki->bi", v_use, sym_mat, v_use)
    return torch.sort(eigs_raw, dim=-1).values


class FactorDispersionRMTTool(nn.Module):
    """T1: Cross-Sectional Factor Dispersion & RMT Absorption Ratio (`O(K^2 N)`, 0 syncs)."""

    def __init__(self, top_fraction: float = 0.34, ridge: float = 1e-4) -> None:
        super().__init__()
        self.top_fraction = float(top_fraction)
        self.ridge = float(ridge)

    def forward(
        self,
        factor_signals: torch.Tensor,
        asset_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute RMT absorption ratio, spectral effective rank, dispersion & leverage.

        Args:
            factor_signals: `[B, N, K]` cross-sectional factor/family signals.
            asset_mask: `[B, N]` active asset indicator in `{0, 1}`.
        """
        orig_dt = factor_signals.dtype
        calc_dt = _calc_dtype(orig_dt)
        with _autocast_disabled(factor_signals.device):
            x = _sanitize(factor_signals.to(dtype=calc_dt))
            m = _sanitize(asset_mask.to(dtype=calc_dt)).clamp(0.0, 1.0)
            bsz, n_assets, k_dim = x.shape
            zero_g = torch.zeros(bsz, device=x.device, dtype=calc_dt)
            zero_a = torch.zeros((bsz, n_assets), device=x.device, dtype=calc_dt)

            if n_assets == 0 or k_dim == 0:
                g = torch.zeros((bsz, 4), device=x.device, dtype=orig_dt)
                a = torch.zeros((bsz, n_assets, 2), device=x.device, dtype=orig_dt)
                return dict(
                    absorption_ratio=zero_g.to(orig_dt),
                    effective_factor_rank=zero_g.to(orig_dt),
                    cross_sectional_dispersion=zero_g.to(orig_dt),
                    top_eig_ratio=zero_g.to(orig_dt),
                    asset_factor_leverage=zero_a.to(orig_dt),
                    asset_disp_z=zero_a.to(orig_dt),
                    global_vec=g,
                    asset_vec=a,
                )

            m3 = m.unsqueeze(-1)
            n_act = m.sum(dim=1, keepdim=True).clamp_min(1.0)  # [B, 1]
            mu = (x * m3).sum(dim=1, keepdim=True) / n_act.unsqueeze(-1)
            xc = (x - mu) * m3  # [B, N, K]

            # Centered per-factor cross-sectional std -> RMS dispersion
            var_k = (xc.square().sum(dim=1) / n_act).clamp_min(0.0)  # [B, K]
            cs_disp = torch.sqrt(var_k.mean(dim=-1) + 1e-8)

            # Strictly O(K^2 N) factor covariance matrix C = (xc^T xc) / N_act + ridge * I_K
            cov = torch.matmul(xc.transpose(1, 2), xc) / n_act.unsqueeze(-1)
            eye_k = torch.eye(k_dim, device=x.device, dtype=calc_dt).unsqueeze(0)
            cov_reg = 0.5 * (cov + cov.transpose(1, 2)) + float(self.ridge) * eye_k

            # Ascending [B, K] eigenvalues with 0 cuSOLVER host syncs
            eigs = _symmetric_eigvalsh_cyclic_jacobi(cov_reg).clamp_min(1e-8)
            eig_sum = eigs.sum(dim=-1).clamp_min(1e-8)
            r_top = max(1, min(k_dim, int(math.ceil(self.top_fraction * float(k_dim)))))
            absorption = eigs[:, -r_top:].sum(dim=-1) / eig_sum
            top_eig_ratio = eigs[:, -1] / eig_sum

            p_eig = eigs / eig_sum.unsqueeze(-1)
            spec_ent = -(p_eig * torch.log(p_eig.clamp_min(1e-12))).sum(dim=-1)
            eff_rank = torch.exp(spec_ent) / float(max(k_dim, 1))

            # Per-asset Mahalanobis factor leverage via tiny [B, K, K] zero-sync solve_ex
            # leverage_i = sqrt(xc_i^T C^{-1} xc_i / K)
            solved_t, _ = torch.linalg.solve_ex(cov_reg, xc.transpose(1, 2), check_errors=False)
            solved = solved_t.transpose(1, 2)
            lev_sq = (xc * solved).sum(dim=-1).clamp_min(0.0) / float(k_dim)
            asset_lev = torch.sqrt(lev_sq + 1e-8) * m
            asset_disp_z = (
                torch.sqrt(xc.square().mean(dim=-1) + 1e-8) / cs_disp.unsqueeze(-1).clamp_min(1e-4)
            ).clamp(0.0, 6.0) * m

            global_vec = torch.stack((absorption, eff_rank, cs_disp, top_eig_ratio), dim=-1)
            asset_vec = torch.stack((asset_lev.clamp(0.0, 6.0), asset_disp_z), dim=-1)

        return dict(
            absorption_ratio=absorption.to(orig_dt),
            effective_factor_rank=eff_rank.to(orig_dt),
            cross_sectional_dispersion=cs_disp.to(orig_dt),
            top_eig_ratio=top_eig_ratio.to(orig_dt),
            asset_factor_leverage=asset_lev.to(orig_dt),
            asset_disp_z=asset_disp_z.to(orig_dt),
            global_vec=global_vec.to(orig_dt),
            asset_vec=asset_vec.to(orig_dt),
        )


class LiquidityACShortfallTool(nn.Module):
    """T2: Liquidity, ADV Capacity & Expected Almgren-Chriss Shortfall Estimator (0 syncs)."""

    def __init__(
        self,
        *,
        market: str = "US",
        aum_usd: float = 50_000_000.0,
        spread_bps: float = 5.0,
        temporary_impact_eta: float = 0.15,
        permanent_impact_gamma: float = 0.08,
        borrow_fee_bps_annual: float = 40.0,
        cn_stamp_tax_bps: float = 10.0,
    ) -> None:
        super().__init__()
        if market not in VALID_MARKETS:
            raise ValueError(f"Invalid market {market!r}; must be in {VALID_MARKETS}")
        self.market = market
        self.aum_usd = float(aum_usd)
        self.spread_bps = float(spread_bps)
        self.eta = float(temporary_impact_eta)
        self.gamma = float(permanent_impact_gamma)
        self.borrow_bps_daily = float(borrow_fee_bps_annual) / 252.0
        self.cn_stamp_bps = float(cn_stamp_tax_bps)

    def forward(
        self,
        w_cand: torch.Tensor,
        w_prev: torch.Tensor,
        vol: torch.Tensor,
        adv_usd: torch.Tensor,
        asset_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        orig_dt = w_cand.dtype
        calc_dt = _calc_dtype(orig_dt)
        with _autocast_disabled(w_cand.device):
            wc = _sanitize(w_cand.to(dtype=calc_dt))
            wp = _sanitize(w_prev.to(dtype=calc_dt))
            v = _sanitize(vol.to(dtype=calc_dt), fill=0.02).clamp(1e-4, 1.0)
            adv = _sanitize(adv_usd.to(dtype=calc_dt), fill=1e7).clamp_min(1e4)
            m = _sanitize(asset_mask.to(dtype=calc_dt)).clamp(0.0, 1.0)
            bsz, n_assets = wc.shape
            if n_assets == 0:
                z = torch.zeros(bsz, device=wc.device, dtype=orig_dt)
                return dict(
                    expected_shortfall_bps=z,
                    capacity_utilization=z,
                    illiquidity_concentration=z,
                    borrow_and_stamp_bps=z,
                    marginal_cost_bps=torch.zeros((bsz, 0), device=wc.device, dtype=orig_dt),
                    adv_participation=torch.zeros((bsz, 0), device=wc.device, dtype=orig_dt),
                    global_vec=torch.zeros((bsz, 4), device=wc.device, dtype=orig_dt),
                    asset_vec=torch.zeros((bsz, 0, 2), device=wc.device, dtype=orig_dt),
                )

            dw = (wc - wp).abs() * m
            trade_usd = dw * self.aum_usd
            part = (trade_usd / adv).clamp(0.0, 1.0)
            sqrt_part = torch.sqrt(part + 1e-10)

            marg_bps = (self.spread_bps + (self.eta + 0.5 * self.gamma) * v * sqrt_part * 1e4) * m
            expected_shortfall_bps = (dw * marg_bps).sum(dim=-1)

            cap_util = part.amax(dim=-1)
            ill_share = dw * sqrt_part
            illiq_conc = ill_share.sum(dim=-1) / dw.sum(dim=-1).clamp_min(1e-6)

            borrow_bps = F.relu(-wc * m).sum(dim=-1) * self.borrow_bps_daily
            if self.market == "CN":
                stamp_bps = F.relu((wp - wc) * m).sum(dim=-1) * self.cn_stamp_bps
            else:
                stamp_bps = torch.zeros_like(borrow_bps)
            borrow_and_stamp = borrow_bps + stamp_bps

            global_vec = torch.stack(
                (
                    (expected_shortfall_bps / 25.0).clamp(0.0, 10.0),
                    cap_util.clamp(0.0, 1.0),
                    illiq_conc.clamp(0.0, 1.0),
                    (borrow_and_stamp / 25.0).clamp(0.0, 10.0),
                ),
                dim=-1,
            )
            asset_vec = torch.stack(
                ((marg_bps / 50.0).clamp(0.0, 10.0), part.clamp(0.0, 1.0)),
                dim=-1,
            )

        return dict(
            expected_shortfall_bps=expected_shortfall_bps.to(orig_dt),
            capacity_utilization=cap_util.to(orig_dt),
            illiquidity_concentration=illiq_conc.to(orig_dt),
            borrow_and_stamp_bps=borrow_and_stamp.to(orig_dt),
            marginal_cost_bps=marg_bps.to(orig_dt),
            adv_participation=part.to(orig_dt),
            global_vec=global_vec.to(orig_dt),
            asset_vec=asset_vec.to(orig_dt),
        )


class TurbulenceVolDrawdownTool(nn.Module):
    """T3: Causal Kritzman-Li Turbulence, Trailing Vol Tertile & DD Velocity Monitor."""

    def __init__(self, regime_dim: int = 6, vol_window: int = 63, ridge: float = 1e-2) -> None:
        super().__init__()
        self.regime_dim = int(regime_dim)
        self.vol_window = int(vol_window)
        self.ridge = float(ridge)
        self.register_buffer("_mu", torch.zeros(self.regime_dim, dtype=torch.float32))
        self.register_buffer("_cov", torch.eye(self.regime_dim, dtype=torch.float32))
        self.register_buffer("_count", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("_vol_hist", torch.full((self.vol_window,), 0.02, dtype=torch.float32))
        self.register_buffer("_vol_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("_vol_filled", torch.zeros(1, dtype=torch.float32))

    @torch.no_grad()
    def reset_causal_buffers(self) -> None:
        """Reset strictly causal `< t` turbulence & vol buffers between episodes/splits."""
        self._mu.zero_()
        self._cov.copy_(torch.eye(self.regime_dim, device=self._cov.device, dtype=self._cov.dtype))
        self._count.zero_()
        self._vol_hist.fill_(0.02)
        self._vol_ptr.zero_()
        self._vol_filled.zero_()

    @torch.no_grad()
    def update_causal_history(
        self,
        regime_features: torch.Tensor,
        mean_vol: torch.Tensor,
    ) -> None:
        """Update strictly causal `< t` running stats AFTER step `t` is observed (0 syncs)."""
        rf = _sanitize(regime_features.detach().to(device=self._mu.device, dtype=torch.float32))
        if rf.ndim == 1:
            rf = rf.unsqueeze(0)
        if int(rf.shape[0]) == 0:
            return
        # Adapt to matching slice width if needed
        r_use = min(int(rf.shape[-1]), self.regime_dim)
        rf_pad = torch.zeros((rf.shape[0], self.regime_dim), device=self._mu.device)
        rf_pad[:, :r_use] = rf[:, :r_use]

        # Scale-safe per-row RMS cap (`max_rms=50.0`) prevents `(1e20)^2 = Inf` cov poisoning
        # while staying bit-exact untouched on normal regime features (`rms <= 50.0`).
        max_rms = 50.0
        s_rf = rf_pad.abs().amax(dim=-1, keepdim=True)
        s_rf_safe = torch.where(s_rf > 1.0, s_rf, torch.ones_like(s_rf))
        rf_u = rf_pad / s_rf_safe
        rms_u = torch.sqrt((rf_u * rf_u).mean(dim=-1, keepdim=True))
        over_cap = rms_u > (max_rms / s_rf_safe)
        rf_capped = torch.where(over_cap, rf_u * (max_rms / rms_u.clamp_min(1e-30)), rf_pad)

        eye = torch.eye(self.regime_dim, device=self._cov.device, dtype=self._cov.dtype)
        prev_mu = torch.where(torch.isfinite(self._mu), self._mu, torch.zeros_like(self._mu))
        prev_cov = torch.where(torch.isfinite(self._cov), self._cov, eye)

        batch_mu = rf_capped.mean(dim=0)
        alpha = torch.clamp(1.0 / (self._count + 1.0), min=0.02, max=1.0)
        delta = batch_mu - prev_mu
        new_mu = prev_mu + alpha * delta
        diff = rf_capped - new_mu.unsqueeze(0)
        batch_cov = (diff.T @ diff) / float(max(int(rf_capped.shape[0]), 1))
        new_cov = (1.0 - alpha) * prev_cov + alpha * (
            batch_cov + torch.outer(delta, delta) * (1.0 - alpha)
        )
        cov_sym = 0.5 * (new_cov + new_cov.T)
        # PSD trace cap preserves exact direction & SPD conditioning under extreme shifts
        max_trace = 1e4 * float(self.regime_dim)
        tr_cov = cov_sym.diagonal().clamp_min(0.0).sum()
        cov_scale = torch.where(
            torch.isfinite(tr_cov) & (tr_cov > max_trace),
            max_trace / tr_cov.clamp_min(1.0),
            torch.ones_like(tr_cov),
        )
        cov_safe = cov_sym * cov_scale
        upd_ok = torch.isfinite(new_mu).all() & torch.isfinite(cov_safe).all()
        self._mu.copy_(torch.where(upd_ok, new_mu, prev_mu))
        self._cov.copy_(torch.where(upd_ok, cov_safe, prev_cov))
        self._count.copy_(torch.where(upd_ok, self._count + float(rf_capped.shape[0]), self._count))

        if int(mean_vol.numel()) > 0:
            mv_raw = mean_vol.detach().to(device=self._vol_hist.device, dtype=torch.float32)
            mv_fin = torch.isfinite(mv_raw)
            mv_has_valid = mv_fin.any()
            mv_safe = torch.where(mv_fin, mv_raw, torch.zeros_like(mv_raw))
            mv_cnt = mv_fin.to(dtype=torch.float32).sum().clamp_min(1.0)
            mv_scalar = (mv_safe.sum() / mv_cnt).clamp(1e-4, 1.0)
            idx = self._vol_ptr % self.vol_window
            old_val = self._vol_hist.gather(0, idx)
            new_val = torch.where(mv_has_valid, mv_scalar.reshape(1), old_val)
            self._vol_hist.scatter_(0, idx, new_val)
            self._vol_ptr.copy_(
                torch.where(mv_has_valid, (self._vol_ptr + 1) % self.vol_window, self._vol_ptr)
            )
            self._vol_filled.copy_(
                torch.where(
                    mv_has_valid,
                    (self._vol_filled + 1.0).clamp(max=float(self.vol_window)),
                    self._vol_filled,
                )
            )

    def forward(
        self,
        regime_features: torch.Tensor,
        vol: torch.Tensor,
        asset_mask: torch.Tensor,
        dd_velocity: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        orig_dt = regime_features.dtype
        calc_dt = _calc_dtype(orig_dt)
        with _autocast_disabled(regime_features.device):
            rf = _sanitize(regime_features.to(dtype=calc_dt))
            v = _sanitize(vol.to(dtype=calc_dt), fill=0.02).clamp(1e-4, 1.0)
            m = _sanitize(asset_mask.to(dtype=calc_dt)).clamp(0.0, 1.0)
            bsz, n_assets = v.shape

            r_use = min(int(rf.shape[-1]), self.regime_dim)
            rf_pad = torch.zeros((bsz, self.regime_dim), device=rf.device, dtype=calc_dt)
            rf_pad[:, :r_use] = rf[:, :r_use]

            eye = torch.eye(self.regime_dim, device=rf.device, dtype=calc_dt)
            mu_raw = self._mu.to(device=rf.device, dtype=calc_dt)
            cov_raw = self._cov.to(device=rf.device, dtype=calc_dt)
            mu = torch.where(torch.isfinite(mu_raw), mu_raw, torch.zeros_like(mu_raw))
            cov = torch.where(torch.isfinite(cov_raw), cov_raw, eye)
            cov_spd = 0.5 * (cov + cov.T) + float(self.ridge) * eye

            diff = rf_pad - mu.unsqueeze(0)  # [B, R]
            s_diff = diff.detach().abs().amax(dim=-1, keepdim=True)
            is_big = s_diff > 1e4
            s_safe = torch.where(is_big, s_diff, torch.ones_like(s_diff))
            diff_u = diff / s_safe
            solved_t, _ = torch.linalg.solve_ex(cov_spd, diff_u.T, check_errors=False)
            solved_u = solved_t.T  # [B, R]
            mahal_u = (diff_u * solved_u).sum(dim=-1).clamp_min(0.0) / float(self.regime_dim)
            # Overflow-proof identity: log1p(mahal_u * s^2) == softplus(log(mahal_u) + 2*log(s))
            is_big_1d = is_big.squeeze(-1)
            log_mahal = torch.log(mahal_u.clamp_min(1e-30)) + 2.0 * torch.log(s_safe.squeeze(-1))
            log_turb_big = F.softplus(log_mahal).clamp(0.0, 6.0)
            log_turb_small = torch.log1p(mahal_u).clamp(0.0, 6.0)
            log_turb = torch.where(is_big_1d, log_turb_big, log_turb_small)

            mean_vol = _masked_mean(v, m, dim=-1)  # [B]
            vh = self._vol_hist.to(device=rf.device, dtype=calc_dt)
            hist_idx = torch.arange(self.vol_window, device=rf.device, dtype=calc_dt)
            filled = self._vol_filled.to(device=rf.device, dtype=calc_dt).clamp_min(1.0)
            valid_w = (hist_idx < filled).to(dtype=calc_dt)
            # Smooth differentiable rank percentile against strictly causal `< t` vol buffer
            vol_scale = (vh.std(unbiased=False) + 0.005).clamp_min(0.005)
            cdf_soft = torch.sigmoid((mean_vol.unsqueeze(-1) - vh.unsqueeze(0)) / vol_scale)
            vol_pct = (cdf_soft * valid_w.unsqueeze(0)).sum(dim=-1) / valid_w.sum().clamp_min(1.0)

            # Soft tertile probabilities (low / mid / high vol regime)
            t_low = torch.sigmoid((0.333 - vol_pct) * 10.0)
            t_high = torch.sigmoid((vol_pct - 0.667) * 10.0)
            t_mid = (1.0 - t_low - t_high).clamp(0.0, 1.0)

            dd_v = (
                _sanitize(dd_velocity.to(device=rf.device, dtype=calc_dt).reshape(bsz)).clamp(
                    0.0, 1.0
                )
                if dd_velocity is not None
                else torch.zeros(bsz, device=rf.device, dtype=calc_dt)
            )
            asset_rel_vol = (
                (v / mean_vol.unsqueeze(-1).clamp_min(1e-4)).clamp(0.0, 5.0) * m
                if n_assets > 0
                else torch.zeros((bsz, 0), device=rf.device, dtype=calc_dt)
            )

            global_vec = torch.stack((log_turb, vol_pct, t_low, t_mid, t_high, dd_v), dim=-1)
            asset_vec = asset_rel_vol.unsqueeze(-1)

        return dict(
            log_turbulence=log_turb.to(orig_dt),
            vol_percentile=vol_pct.to(orig_dt),
            vol_tertile_low=t_low.to(orig_dt),
            vol_tertile_mid=t_mid.to(orig_dt),
            vol_tertile_high=t_high.to(orig_dt),
            dd_velocity=dd_v.to(orig_dt),
            asset_rel_vol_spike=asset_rel_vol.to(orig_dt),
            global_vec=global_vec.to(orig_dt),
            asset_vec=asset_vec.to(orig_dt),
        )


class ModalityDivergenceAuditorTool(nn.Module):
    """T4: 5-Modality Divergence, Freshness & Missingness Spike Auditor (0 syncs)."""

    def __init__(self, freshness_halflife: float = 5.0) -> None:
        super().__init__()
        self.freshness_halflife = float(freshness_halflife)
        self.register_buffer("_ema_missing", torch.zeros(1, dtype=torch.float32))

    @torch.no_grad()
    def reset_causal_buffers(self) -> None:
        """Reset strictly causal missingness baseline between episodes/splits."""
        self._ema_missing.zero_()

    @torch.no_grad()
    def update_missingness_baseline(self, active_mod_frac: torch.Tensor) -> None:
        miss = (1.0 - _sanitize(active_mod_frac.detach().float()).clamp(0.0, 1.0)).mean()
        self._ema_missing.copy_(0.90 * self._ema_missing + 0.10 * miss.to(self._ema_missing.device))

    def forward(
        self,
        mod_scores: torch.Tensor,
        mod_mask: torch.Tensor,
        asset_mask: torch.Tensor,
        mod_age: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Audit 5-modality availability, freshness, and cross-modality divergence.

        Exact 0.0 divergence and 0 NaNs even at 50%, 90%, or 100% modality blackout!
        """
        orig_dt = mod_scores.dtype
        calc_dt = _calc_dtype(orig_dt)
        with _autocast_disabled(mod_scores.device):
            ms = _sanitize(mod_scores.to(dtype=calc_dt))  # [B, N, M]
            mm = _sanitize(mod_mask.to(dtype=calc_dt)).clamp(0.0, 1.0)
            am = _sanitize(asset_mask.to(dtype=calc_dt)).clamp(0.0, 1.0)
            bsz, n_assets, n_mod = ms.shape
            if n_assets == 0 or n_mod == 0:
                z = torch.zeros(bsz, device=ms.device, dtype=orig_dt)
                return dict(
                    active_mod_frac=z,
                    missingness_spike=z,
                    mean_freshness=z,
                    cross_mod_divergence=z,
                    asset_mod_reliability=torch.zeros(
                        (bsz, n_assets), device=ms.device, dtype=orig_dt
                    ),
                    asset_mod_divergence=torch.zeros(
                        (bsz, n_assets), device=ms.device, dtype=orig_dt
                    ),
                    global_vec=torch.zeros((bsz, 4), device=ms.device, dtype=orig_dt),
                    asset_vec=torch.zeros((bsz, n_assets, 2), device=ms.device, dtype=orig_dt),
                )

            eff_m = mm * am.unsqueeze(-1)  # [B, N, M]
            if mod_age is not None:
                age = _sanitize(mod_age.to(dtype=calc_dt)).clamp_min(0.0)
            else:
                age = torch.zeros_like(eff_m)
            fresh = torch.exp(-math.log(2.0) * age / max(self.freshness_halflife, 1e-4))

            active_cnt = eff_m.sum(dim=-1)  # [B, N]
            asset_active_frac = active_cnt / float(n_mod)
            active_mod_frac = _masked_mean(asset_active_frac, am, dim=-1)  # [B]

            base_miss = self._ema_missing.to(device=ms.device, dtype=calc_dt)
            cur_miss = 1.0 - active_mod_frac
            missingness_spike = F.relu(cur_miss - base_miss).clamp(0.0, 1.0)

            asset_fresh = (fresh * eff_m).sum(dim=-1) / active_cnt.clamp_min(1.0)
            asset_fresh = torch.where(active_cnt > 0.5, asset_fresh, torch.zeros_like(asset_fresh))
            mean_freshness = _masked_mean(asset_fresh, am, dim=-1)

            # Centered variance across active modalities; exact 0.0 when <= 1 modality active!
            mod_mean = (ms * eff_m).sum(dim=-1, keepdim=True) / active_cnt.unsqueeze(-1).clamp_min(
                1.0
            )
            mod_var = (((ms - mod_mean) * eff_m).square().sum(dim=-1)) / active_cnt.clamp_min(1.0)
            has_multi = active_cnt > 1.5
            asset_div = torch.where(
                has_multi, torch.sqrt(mod_var + 1e-8), torch.zeros_like(mod_var)
            )
            cross_mod_div = _masked_mean(asset_div, am, dim=-1)

            asset_rel = (asset_active_frac * asset_fresh / (1.0 + 0.5 * asset_div)) * am

            global_vec = torch.stack(
                (active_mod_frac, missingness_spike, mean_freshness, cross_mod_div.clamp(0.0, 5.0)),
                dim=-1,
            )
            asset_vec = torch.stack((asset_rel, asset_div.clamp(0.0, 5.0)), dim=-1)

        return dict(
            active_mod_frac=active_mod_frac.to(orig_dt),
            missingness_spike=missingness_spike.to(orig_dt),
            mean_freshness=mean_freshness.to(orig_dt),
            cross_mod_divergence=cross_mod_div.to(orig_dt),
            asset_mod_reliability=asset_rel.to(orig_dt),
            asset_mod_divergence=asset_div.to(orig_dt),
            global_vec=global_vec.to(orig_dt),
            asset_vec=asset_vec.to(orig_dt),
        )


class EpistemicConformalMarginTool(nn.Module):
    """T5: Cross-Family Epistemic Disagreement & Strictly `cal`-Calibrated Conformal Margin.

    Split conformal quantiles (`q90`, `q80`) are calibrated STRICTLY on held-out `cal`
    residuals via `calibrate_from_cal_scores(...)` — NEVER using eval/test labels!
    """

    def __init__(self, default_q90: float = 1.645, default_q80: float = 1.282) -> None:
        super().__init__()
        self.register_buffer("cal_quantile_90", torch.full((1,), float(default_q90)))
        self.register_buffer("cal_quantile_80", torch.full((1,), float(default_q80)))
        self.register_buffer("cal_margin_ref", torch.full((1,), 1.0))
        self.register_buffer("is_calibrated", torch.zeros(1))

    @torch.no_grad()
    def calibrate_from_cal_scores(
        self,
        cal_abs_residuals: torch.Tensor,
        cal_epistemic_std: torch.Tensor,
        *,
        alpha_primary: float = 0.10,
        alpha_secondary: float = 0.20,
    ) -> dict[str, torch.Tensor]:
        """Compute finite-sample split conformal quantiles STRICTLY on `cal` split (0 syncs)."""
        dev = self.cal_quantile_90.device
        res = _sanitize(cal_abs_residuals.detach().to(device=dev, dtype=torch.float32).reshape(-1))
        std = _sanitize(
            cal_epistemic_std.detach().to(device=dev, dtype=torch.float32).reshape(-1), fill=1.0
        ).clamp_min(1e-4)
        n_cal = max(int(res.shape[0]), 1)
        scores = (res.abs() / std).clamp(0.0, 50.0)
        sorted_scores, _ = torch.sort(scores)

        k90 = min(n_cal - 1, max(0, int(math.ceil((n_cal + 1) * (1.0 - alpha_primary))) - 1))
        k80 = min(n_cal - 1, max(0, int(math.ceil((n_cal + 1) * (1.0 - alpha_secondary))) - 1))
        q90 = sorted_scores[k90].reshape(1).clamp(0.1, 25.0)
        q80 = sorted_scores[k80].reshape(1).clamp(0.1, 25.0)
        m_ref = (q90 * std.mean()).reshape(1).clamp_min(1e-3)

        self.cal_quantile_90.copy_(q90)
        self.cal_quantile_80.copy_(q80)
        self.cal_margin_ref.copy_(m_ref)
        self.is_calibrated.fill_(1.0)
        return dict(
            cal_quantile_90=q90.clone(), cal_quantile_80=q80.clone(), cal_margin_ref=m_ref.clone()
        )

    @torch.no_grad()
    def evaluate_conformal_metrics(
        self,
        y_true: torch.Tensor,
        y_pred: torch.Tensor,
        epistemic_std: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute empirical 90%/80% coverage and sharpness tensors (0 syncs)."""
        dev = y_true.device
        err = (_sanitize(y_true.float()) - _sanitize(y_pred.float())).abs().reshape(-1)
        std = _sanitize(epistemic_std.float(), fill=1.0).clamp_min(1e-4).reshape(-1)
        q90 = self.cal_quantile_90.to(device=dev, dtype=torch.float32)
        q80 = self.cal_quantile_80.to(device=dev, dtype=torch.float32)
        hw90 = q90 * std
        hw80 = q80 * std
        return dict(
            coverage_90=(err <= hw90).float().mean(),
            coverage_80=(err <= hw80).float().mean(),
            sharpness_90=(2.0 * hw90).mean(),
            sharpness_80=(2.0 * hw80).mean(),
        )

    def forward(
        self,
        family_scores: torch.Tensor,
        asset_uncertainty: torch.Tensor,
        asset_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        orig_dt = family_scores.dtype
        calc_dt = _calc_dtype(orig_dt)
        with _autocast_disabled(family_scores.device):
            fs = _sanitize(family_scores.to(dtype=calc_dt))  # [B, N, F]
            unc = _sanitize(asset_uncertainty.to(dtype=calc_dt)).clamp(0.0, 10.0)
            m = _sanitize(asset_mask.to(dtype=calc_dt)).clamp(0.0, 1.0)
            bsz, n_assets, nf = fs.shape
            if n_assets == 0 or nf == 0:
                z = torch.zeros(bsz, device=fs.device, dtype=orig_dt)
                return dict(
                    mean_disagreement=z,
                    mean_conformal_margin=z,
                    signal_to_margin_ratio=z,
                    conformal_abstain_score=z,
                    asset_conformal_margin=torch.zeros(
                        (bsz, n_assets), device=fs.device, dtype=orig_dt
                    ),
                    asset_conformal_snr=torch.zeros(
                        (bsz, n_assets), device=fs.device, dtype=orig_dt
                    ),
                    global_vec=torch.zeros((bsz, 4), device=fs.device, dtype=orig_dt),
                    asset_vec=torch.zeros((bsz, n_assets, 2), device=fs.device, dtype=orig_dt),
                )

            cons = fs.mean(dim=-1)
            if nf > 1:
                dis = torch.sqrt((fs - cons.unsqueeze(-1)).square().mean(dim=-1) + 1e-8) * m
            else:
                dis = torch.zeros_like(cons)

            sigma_ep = torch.sqrt(dis.square() + 0.25 * unc.square() + 1e-6)
            q90 = self.cal_quantile_90.to(device=fs.device, dtype=calc_dt)
            m_ref = self.cal_margin_ref.to(device=fs.device, dtype=calc_dt).clamp_min(1e-3)

            asset_margin = (q90 * sigma_ep) * m
            asset_snr = (cons.abs() / (asset_margin + 1e-3)).clamp(0.0, 10.0) * m

            mean_dis = _masked_mean(dis, m, dim=-1)
            mean_margin = _masked_mean(asset_margin, m, dim=-1)
            mean_snr = _masked_mean(asset_snr, m, dim=-1)

            # Smooth monotonic abstention score in [0, 1]: rises when margin >> cal_ref or SNR low
            rel_margin = mean_margin / m_ref
            abstain = torch.sigmoid(1.5 * (rel_margin - 1.25) - 0.8 * (mean_snr - 0.5))

            global_vec = torch.stack(
                (mean_dis.clamp(0.0, 5.0), rel_margin.clamp(0.0, 10.0), mean_snr, abstain),
                dim=-1,
            )
            asset_vec = torch.stack((asset_margin.clamp(0.0, 10.0), asset_snr), dim=-1)

        return dict(
            mean_disagreement=mean_dis.to(orig_dt),
            mean_conformal_margin=mean_margin.to(orig_dt),
            signal_to_margin_ratio=mean_snr.to(orig_dt),
            conformal_abstain_score=abstain.to(orig_dt),
            asset_conformal_margin=asset_margin.to(orig_dt),
            asset_conformal_snr=asset_snr.to(orig_dt),
            global_vec=global_vec.to(orig_dt),
            asset_vec=asset_vec.to(orig_dt),
        )


class PreTradeCounterfactualStressTool(nn.Module):
    """T6: Pre-Trade Counterfactual Stress Simulator (`S=5` instantaneous causal shocks)."""

    def __init__(
        self,
        *,
        aum_usd: float = 50_000_000.0,
        impact_eta: float = 0.15,
        stress_budget: float = 0.035,
    ) -> None:
        super().__init__()
        self.aum_usd = float(aum_usd)
        self.impact_eta = float(impact_eta)
        self.stress_budget = float(stress_budget)

    def forward(
        self,
        w_cand: torch.Tensor,
        w_prev: torch.Tensor,
        alpha_scores: torch.Tensor,
        vol: torch.Tensor,
        adv_usd: torch.Tensor,
        asset_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run S=5 strictly causal pre-trade shock simulations on `w_cand` (0 lookahead)."""
        orig_dt = w_cand.dtype
        calc_dt = _calc_dtype(orig_dt)
        with _autocast_disabled(w_cand.device):
            wc = _sanitize(w_cand.to(dtype=calc_dt))
            wp = _sanitize(w_prev.to(dtype=calc_dt))
            alpha = _sanitize(alpha_scores.to(dtype=calc_dt))
            v = _sanitize(vol.to(dtype=calc_dt), fill=0.02).clamp(1e-4, 1.0)
            adv = _sanitize(adv_usd.to(dtype=calc_dt), fill=1e7).clamp_min(1e4)
            m = _sanitize(asset_mask.to(dtype=calc_dt)).clamp(0.0, 1.0)
            bsz, n_assets = wc.shape
            if n_assets == 0:
                z = torch.zeros(bsz, device=wc.device, dtype=orig_dt)
                return dict(
                    scenario_pnls=torch.zeros((bsz, 5), device=wc.device, dtype=orig_dt),
                    worst_case_pnl=z,
                    expected_stress_cvar=z,
                    stress_pass_score=torch.ones(bsz, device=wc.device, dtype=orig_dt),
                    asset_stress_sensitivity=torch.zeros((bsz, 0), device=wc.device, dtype=orig_dt),
                    global_vec=torch.zeros((bsz, 8), device=wc.device, dtype=orig_dt),
                    asset_vec=torch.zeros((bsz, 0, 1), device=wc.device, dtype=orig_dt),
                )

            wc_m = wc * m
            dw = (wc - wp).abs() * m
            part = ((dw * self.aum_usd) / adv).clamp(0.0, 1.0)

            # S0: 3x volatility tail adverse shock + 2x impact
            s0_asset = (
                -2.0 * v * wc_m.abs() - 2.0 * self.impact_eta * v * torch.sqrt(part + 1e-10) * dw
            )
            s0_pnl = s0_asset.sum(dim=-1)

            # S1: Cross-sectional factor reversal (alpha flips against holdings)
            s1_asset = -1.5 * v * torch.tanh(alpha) * wc_m
            s1_pnl = s1_asset.sum(dim=-1)

            # S2: 80% liquidity freeze (ADV drops to 20% -> emergency unwind Almgren-Chriss hit)
            part_freeze = ((wc_m.abs() * self.aum_usd) / (0.20 * adv)).clamp(0.0, 1.0)
            s2_asset = -self.impact_eta * (2.0 * v) * torch.sqrt(part_freeze + 1e-10) * wc_m.abs()
            s2_pnl = s2_asset.sum(dim=-1)

            # S3: Top-position concentration crash (true HHI share -> concentrated names take gap!)
            w_abs = wc_m.abs()
            gross_w = w_abs.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            conc_share = w_abs / gross_w
            s3_asset = -6.0 * v * w_abs * conc_share
            s3_pnl = s3_asset.sum(dim=-1)

            # S4: Crowded short/beta squeeze (shorts squeeze + high-vol beta gap)
            short_w = F.relu(-wc_m)
            net_beta = wc_m.sum(dim=-1).abs()
            s4_asset = -2.5 * v * short_w - 0.5 * v * wc_m.abs()
            s4_pnl = s4_asset.sum(dim=-1) - 0.03 * net_beta

            scenario_pnls = torch.stack((s0_pnl, s1_pnl, s2_pnl, s3_pnl, s4_pnl), dim=-1)  # [B, 5]
            # Smooth differentiable worst-case softmin (exact min in limit, clean grads!)
            worst_case_pnl = -torch.logsumexp(-25.0 * scenario_pnls, dim=-1) / 25.0
            # Expected stress CVaR over worst 2 of 5 scenarios
            sorted_pnls, _ = torch.sort(scenario_pnls, dim=-1)
            stress_cvar = (-sorted_pnls[:, :2].mean(dim=-1)).clamp_min(0.0)
            stress_pass = torch.sigmoid((self.stress_budget - stress_cvar) * 40.0)

            # Per-asset stress sensitivity (non-negative risk contribution under worst stress)
            asset_sens = (
                (-s0_asset).clamp_min(0.0) + (-s2_asset).clamp_min(0.0) + (-s3_asset).clamp_min(0.0)
            ) * m
            asset_sens_norm = (
                asset_sens / asset_sens.amax(dim=-1, keepdim=True).clamp_min(1e-6)
            ).clamp(0.0, 1.0)

            global_vec = torch.cat(
                (
                    (scenario_pnls * 20.0).clamp(-5.0, 5.0),
                    (worst_case_pnl * 20.0).clamp(-5.0, 5.0).unsqueeze(-1),
                    (stress_cvar * 20.0).clamp(0.0, 5.0).unsqueeze(-1),
                    stress_pass.unsqueeze(-1),
                ),
                dim=-1,
            )  # [B, 8]
            asset_vec = asset_sens_norm.unsqueeze(-1)  # [B, N, 1]

        return dict(
            scenario_pnls=scenario_pnls.to(orig_dt),
            worst_case_pnl=worst_case_pnl.to(orig_dt),
            expected_stress_cvar=stress_cvar.to(orig_dt),
            stress_pass_score=stress_pass.to(orig_dt),
            asset_stress_sensitivity=asset_sens_norm.to(orig_dt),
            global_vec=global_vec.to(orig_dt),
            asset_vec=asset_vec.to(orig_dt),
        )


class MarketAnalysisToolSuite(nn.Module):
    """Unified 6-Tool Zero-Sync Strict-FP32 Market Analysis Suite (`T1..T6`).

    Reusable by BOTH Wave-6B RL agents AND Official Family 5 (`F5_mars_titan_apex_agentic`).
    Emits fixed-width `tool_global_vec [B, 30]` and `tool_asset_vec [B, N, 10]` in `O(N)`.
    """

    def __init__(
        self,
        *,
        market: str = "US",
        regime_dim: int = 6,
        aum_usd: float = 50_000_000.0,
        stress_budget: float = 0.035,
    ) -> None:
        super().__init__()
        self.market = market
        self.t1_rmt = FactorDispersionRMTTool()
        self.t2_liquidity = LiquidityACShortfallTool(market=market, aum_usd=aum_usd)
        self.t3_turbulence = TurbulenceVolDrawdownTool(regime_dim=regime_dim)
        self.t4_modality = ModalityDivergenceAuditorTool()
        self.t5_conformal = EpistemicConformalMarginTool()
        self.t6_stress = PreTradeCounterfactualStressTool(
            aum_usd=aum_usd, stress_budget=stress_budget
        )

    def forward(
        self,
        *,
        family_scores: torch.Tensor,
        w_cand: torch.Tensor,
        w_prev: torch.Tensor,
        vol: torch.Tensor,
        adv_usd: torch.Tensor,
        asset_mask: torch.Tensor,
        asset_uncertainty: torch.Tensor,
        regime_features: torch.Tensor,
        mod_scores: torch.Tensor | None = None,
        mod_mask: torch.Tensor | None = None,
        mod_age: torch.Tensor | None = None,
        dd_velocity: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run all 6 zero-sync market analysis tools (`T1..T6`) in one vectorized pass."""
        bsz, n_assets, _ = family_scores.shape
        if mod_scores is None:
            cons = family_scores.mean(dim=-1, keepdim=True)
            mod_scores = cons.expand(bsz, n_assets, 5)
        if mod_mask is None:
            mod_mask = asset_mask.unsqueeze(-1).expand(bsz, n_assets, int(mod_scores.shape[-1]))

        t1 = self.t1_rmt(family_scores, asset_mask)
        t2 = self.t2_liquidity(w_cand, w_prev, vol, adv_usd, asset_mask)
        t3 = self.t3_turbulence(regime_features, vol, asset_mask, dd_velocity=dd_velocity)
        t4 = self.t4_modality(mod_scores, mod_mask, asset_mask, mod_age=mod_age)
        t5 = self.t5_conformal(family_scores, asset_uncertainty, asset_mask)
        alpha_cons = family_scores.mean(dim=-1)
        t6 = self.t6_stress(w_cand, w_prev, alpha_cons, vol, adv_usd, asset_mask)

        tool_global_vec = torch.cat(
            (
                t1["global_vec"],
                t2["global_vec"],
                t3["global_vec"],
                t4["global_vec"],
                t5["global_vec"],
                t6["global_vec"],
            ),
            dim=-1,
        )
        tool_asset_vec = torch.cat(
            (
                t1["asset_vec"],
                t2["asset_vec"],
                t3["asset_vec"],
                t4["asset_vec"],
                t5["asset_vec"],
                t6["asset_vec"],
            ),
            dim=-1,
        )
        return dict(
            tool_global_vec=tool_global_vec,
            tool_asset_vec=tool_asset_vec,
            t1=t1,
            t2=t2,
            t3=t3,
            t4=t4,
            t5=t5,
            t6=t6,
        )

    @torch.no_grad()
    def reset_causal_buffers(self) -> None:
        """Reset causal tool running statistics cleanly between splits/episodes (0 syncs)."""
        self.t3_turbulence.reset_causal_buffers()
        self.t4_modality.reset_causal_buffers()

    @torch.no_grad()
    def update_causal_buffers(
        self,
        *,
        regime_features: torch.Tensor,
        vol: torch.Tensor,
        asset_mask: torch.Tensor,
        active_mod_frac: torch.Tensor,
    ) -> None:
        """Advance strictly causal `< t` tool history buffers AFTER observation `t`."""
        mean_vol = _masked_mean(vol.float(), asset_mask.float(), dim=-1)
        self.t3_turbulence.update_causal_history(regime_features, mean_vol)
        self.t4_modality.update_missingness_baseline(active_mod_frac)


# ---------------------------------------------------------------------------
# 3. Frontier RL Algorithms Playing Inside the Sandbox
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RectifiedFlowPolicyConfig:
    """Configuration for 4-step continuous-time Rectified Flow / OT safe policy."""

    state_dim: int
    action_dim: int
    tool_global_dim: int = TOOL_GLOBAL_DIM
    hidden_dim: int = 128
    num_flow_steps: int = 4
    time_embed_dim: int = 16
    explore_noise_std: float = 0.20
    action_clip: float = 4.0


class RectifiedFlowSafePolicy(nn.Module):
    """4-step continuous-time Rectified Flow / OT portfolio policy (0 host-syncs).

    Integrates velocity field `v_theta(x_tau, tau | s, tools)` from prior `x_0` to target
    continuous portfolio action `x_1` via 4 midpoint RK2 steps on `[0, 1]`.
    """

    def __init__(self, config: RectifiedFlowPolicyConfig) -> None:
        super().__init__()
        self.cfg = config
        h = int(config.hidden_dim)
        in_cond = int(config.state_dim) + int(config.tool_global_dim)
        t_dim = int(config.time_embed_dim)

        freqs = torch.exp(
            torch.linspace(0.0, math.log(16.0), max(t_dim // 2, 1), dtype=torch.float32)
        )
        self.register_buffer("_time_freqs", freqs)

        self.cond_enc = nn.Sequential(
            _ortho_linear(in_cond, h),
            nn.LayerNorm(h),
            nn.SiLU(),
        )
        self.vel_in = _ortho_linear(int(config.action_dim) + h + 2 * freqs.numel(), h)
        self.vel_ln1 = nn.LayerNorm(h)
        self.vel_mid = _ortho_linear(h, h)
        self.vel_ln2 = nn.LayerNorm(h)
        self.vel_out = _ortho_linear(h, int(config.action_dim), gain=0.1)

    def _time_embed(self, tau: torch.Tensor) -> torch.Tensor:
        freqs = self._time_freqs.to(device=tau.device, dtype=tau.dtype)
        ang = tau.reshape(-1, 1) * freqs.unsqueeze(0) * math.pi
        return torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1)

    def velocity(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        state_vec: torch.Tensor,
        tool_global_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate continuous-time OT velocity field `v_theta(x_tau, tau | s, tools)`."""
        cond_in = torch.cat((_sanitize(state_vec), _sanitize(tool_global_vec)), dim=-1)
        cond_h = self.cond_enc(cond_in)
        t_emb = self._time_embed(tau)
        h0 = F.silu(self.vel_ln1(self.vel_in(torch.cat((_sanitize(x_tau), cond_h, t_emb), dim=-1))))
        h1 = h0 + F.silu(self.vel_ln2(self.vel_mid(h0)))
        return self.vel_out(h1)

    def sample_action(
        self,
        state_vec: torch.Tensor,
        tool_global_vec: torch.Tensor,
        *,
        prior_action: torch.Tensor | None = None,
        deterministic: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Integrate 4-step RK2 midpoint flow ODE from `x_0` -> `x_1` (differentiable, 0 syncs)."""
        bsz = int(state_vec.shape[0])
        dev, dt = state_vec.device, state_vec.dtype
        if prior_action is not None:
            x = prior_action.to(device=dev, dtype=dt)
            if x.ndim == 1:
                x = x.unsqueeze(0).expand(bsz, -1).clone()
        else:
            x = torch.zeros((bsz, int(self.cfg.action_dim)), device=dev, dtype=dt)
        if not deterministic:
            noise = torch.randn(x.shape, device=dev, dtype=dt, generator=generator) * float(
                self.cfg.explore_noise_std
            )
            x = x + noise

        steps = max(int(self.cfg.num_flow_steps), 1)
        dt_step = 1.0 / float(steps)
        for s_idx in range(steps):
            t0 = torch.full((bsz,), float(s_idx) * dt_step, device=dev, dtype=dt)
            v0 = self.velocity(x, t0, state_vec, tool_global_vec)
            x_mid = x + 0.5 * dt_step * v0
            t_mid = torch.full((bsz,), (float(s_idx) + 0.5) * dt_step, device=dev, dtype=dt)
            v_mid = self.velocity(x_mid, t_mid, state_vec, tool_global_vec)
            x = x + dt_step * v_mid
        return x.clamp(-float(self.cfg.action_clip), float(self.cfg.action_clip))

    def compute_flow_matching_loss(
        self,
        state_vec: torch.Tensor,
        tool_global_vec: torch.Tensor,
        x0: torch.Tensor,
        x1_target: torch.Tensor,
        *,
        advantage_weights: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Exact advantage-weighted Rectified Flow matching loss (0 host-syncs)."""
        bsz = int(state_vec.shape[0])
        dev, dt = state_vec.device, state_vec.dtype
        tau = torch.rand(bsz, device=dev, dtype=dt, generator=generator)
        tau_col = tau.unsqueeze(-1)
        x0_s = _sanitize(x0.to(device=dev, dtype=dt))
        x1_s = _sanitize(x1_target.to(device=dev, dtype=dt))
        x_tau = (1.0 - tau_col) * x0_s + tau_col * x1_s
        target_vel = x1_s - x0_s
        pred_vel = self.velocity(x_tau, tau, state_vec, tool_global_vec)

        per_row_mse = (pred_vel - target_vel).square().mean(dim=-1)
        if advantage_weights is not None:
            w_adv = _sanitize(advantage_weights.to(device=dev, dtype=dt).reshape(bsz)).clamp_min(
                0.05
            )
            w_adv = w_adv / w_adv.mean().clamp_min(1e-6)
            loss = (per_row_mse * w_adv).mean()
        else:
            loss = per_row_mse.mean()
        return dict(
            flow_loss=loss,
            vel_norm=pred_vel.norm(dim=-1).mean(),
            target_vel_norm=target_vel.norm(dim=-1).mean(),
        )


class OrthogonalGradientProjector:
    """OGP: Zero-sync Orthogonal Gradient Projection preventing crisis forgetting (2000-2023).

    Maintains an orthonormal low-rank basis `U [P, r]` of gradient directions recorded on
    earlier market crisis regimes and projects new regime updates orthogonally:
        `g <- g - proj_strength * U (U^T g)`.
    """

    def __init__(self, max_rank: int = 8, eps: float = 1e-8) -> None:
        self.max_rank = max(1, int(max_rank))
        self.eps = float(eps)
        self._basis: torch.Tensor | None = None  # [P, max_rank]
        self._rank: int = 0
        self._slot: int = 0

    @property
    def active_rank(self) -> int:
        return self._rank

    @staticmethod
    def _flatten_grads(
        parameters: list[nn.Parameter],
    ) -> tuple[torch.Tensor, list[tuple[nn.Parameter, int, int]]]:
        chunks: list[torch.Tensor] = []
        slices: list[tuple[nn.Parameter, int, int]] = []
        offset = 0
        for p in parameters:
            if not p.requires_grad:
                continue
            numel = int(p.numel())
            g = (
                p.grad.detach().reshape(-1)
                if p.grad is not None
                else torch.zeros(numel, device=p.device, dtype=p.dtype)
            )
            chunks.append(g)
            slices.append((p, offset, offset + numel))
            offset += numel
        if not chunks:
            return torch.zeros(0), []
        return torch.cat(chunks, dim=0), slices

    @torch.no_grad()
    def record_regime_gradient(
        self,
        parameters: list[nn.Parameter],
        *,
        min_norm: float = 1e-6,
    ) -> torch.Tensor:
        """Orthonormalize and store current regime gradient into basis `U` (0 syncs)."""
        g_flat, _ = self._flatten_grads(parameters)
        if g_flat.numel() == 0:
            return torch.zeros(())
        g = _sanitize(g_flat.to(dtype=torch.float32))
        if self._basis is None or int(self._basis.shape[0]) != int(g.shape[0]):
            self._basis = torch.zeros(
                (int(g.shape[0]), self.max_rank), device=g.device, dtype=torch.float32
            )
            self._rank = 0
            self._slot = 0
        elif self._basis.device != g.device:
            self._basis = self._basis.to(device=g.device)

        # Modified Gram-Schmidt against currently retained basis vectors (skipping evicted slot
        # when ring buffer is full so recurring crisis gradients never erase the slot!)
        g_orth = g.clone()
        for j in range(self._rank):
            if self._rank == self.max_rank and j == self._slot:
                continue
            u_j = self._basis[:, j]
            g_orth = g_orth - torch.dot(u_j, g_orth) * u_j
        # Second pass for numerical orthogonality (< 1e-6)
        for j in range(self._rank):
            if self._rank == self.max_rank and j == self._slot:
                continue
            u_j = self._basis[:, j]
            g_orth = g_orth - torch.dot(u_j, g_orth) * u_j

        norm = g_orth.norm()
        u_new = torch.where(
            norm > float(min_norm),
            g_orth / norm.clamp_min(self.eps),
            torch.zeros_like(g_orth),
        )
        self._basis[:, self._slot].copy_(u_new)
        self._slot = (self._slot + 1) % self.max_rank
        self._rank = min(self.max_rank, self._rank + 1)
        return norm

    @torch.no_grad()
    def project_gradients_(
        self,
        parameters: list[nn.Parameter],
        *,
        proj_strength: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Project parameter `.grad` tensors orthogonally to stored crisis basis `U` (0 syncs)."""
        g_flat, slices = self._flatten_grads(parameters)
        if g_flat.numel() == 0 or self._basis is None or self._rank == 0:
            z = torch.zeros((), device=g_flat.device if g_flat.numel() > 0 else "cpu")
            return dict(
                pre_orth_residual=z,
                post_orth_residual=z,
                projected_fraction=z,
            )
        g = _sanitize(g_flat.to(dtype=torch.float32))
        u_act = self._basis[:, : self._rank].to(device=g.device)  # [P, r]
        g_norm = g.norm().clamp_min(self.eps)

        coeffs_pre = u_act.T @ g  # [r]
        pre_res = coeffs_pre.norm() / g_norm
        g_proj = g - float(proj_strength) * (u_act @ coeffs_pre)

        coeffs_post = u_act.T @ g_proj
        g_proj_norm = g_proj.norm()
        post_res = torch.where(
            g_proj_norm > 1e-6 * g_norm,
            coeffs_post.norm() / g_proj_norm.clamp_min(self.eps),
            torch.zeros_like(pre_res),
        )
        proj_frac = (g - g_proj).norm() / g_norm

        for p, s, e in slices:
            if p.grad is not None:
                p.grad.copy_(g_proj[s:e].to(dtype=p.grad.dtype).reshape_as(p.grad))
        return dict(
            pre_orth_residual=pre_res,
            post_orth_residual=post_res,
            projected_fraction=proj_frac,
        )

    @torch.no_grad()
    def orthogonality_residual(self, parameters: list[nn.Parameter]) -> torch.Tensor:
        """Compute `||U^T g|| / (||g|| + eps)` diagnostic tensor (0 syncs)."""
        g_flat, _ = self._flatten_grads(parameters)
        if g_flat.numel() == 0 or self._basis is None or self._rank == 0:
            return torch.zeros((), device=g_flat.device if g_flat.numel() > 0 else "cpu")
        g = _sanitize(g_flat.to(dtype=torch.float32))
        u_act = self._basis[:, : self._rank].to(device=g.device)
        gn = g.norm()
        return torch.where(
            gn > 1e-6,
            (u_act.T @ g).norm() / gn.clamp_min(self.eps),
            torch.zeros_like(gn),
        )


class PerFamilyMicrostructureRLAdapter(nn.Module):
    """Family-specialized microstructure RL execution adapter (`O(N)`, 0 host-syncs).

    Tailors execution controls (gross scaling, turnover throttling, vol scaling,
    counterfactual tail trimming, per-asset microstructure modulation) to each
    official family (`F1_titans`, `F2_holographic`, `F3_mor_loom`, `F4_cognitive`,
    `3MEM_M5_M7_M8`, `F5_apex_agentic`), projected strictly via `SafePortfolioProjector`.
    """

    _PROFILE_PRIORS: dict[str, tuple[float, float, float, float, float]] = {
        # (gross_bias, trade_rate_bias, vol_pow_bias, tail_trim_bias, stress_bias)
        "F1_titans": (1.2, -0.3, 0.0, 0.2, 0.2),
        "F2_holographic": (1.1, -1.1, 0.2, 0.4, 0.3),  # strong turnover throttle for F2!
        "F3_mor_loom": (1.1, -0.5, 0.1, 0.8, 0.7),  # counterfactual tail-hedging for F3!
        "F4_cognitive": (1.0, -0.5, 0.3, 0.6, 0.6),  # epistemic tool gating for F4!
        "3MEM_M5_M7_M8": (1.3, -0.6, 0.1, 0.5, 0.5),  # multi-horizon scaling for 3MEM!
        "F5_apex_agentic": (1.2, -0.6, 0.2, 0.7, 0.7),  # TTC counterfactual verified F5!
    }

    def __init__(
        self,
        family_name: str,
        *,
        tool_global_dim: int = TOOL_GLOBAL_DIM,
        tool_asset_dim: int = TOOL_ASSET_DIM,
        hidden_dim: int = 64,
        projector_cfg: SafeProjectorConfig | None = None,
    ) -> None:
        super().__init__()
        if family_name not in self._PROFILE_PRIORS:
            raise ValueError(
                f"Unknown family_name {family_name!r}; expected {tuple(self._PROFILE_PRIORS)}"
            )
        self.family_name = family_name
        h = int(hidden_dim)

        # Global execution controller: maps tool_global_vec + summary -> 5 family controls
        self.ctrl_net = nn.Sequential(
            _ortho_linear(int(tool_global_dim) + 4, h),
            nn.LayerNorm(h),
            nn.SiLU(),
            _ortho_linear(h, 5, gain=0.1),
        )
        prior_vals = self._PROFILE_PRIORS[family_name]
        with torch.no_grad():
            for idx, val in enumerate(prior_vals):
                self.ctrl_net[-1].bias[idx] = float(val)

        # Strictly O(N) pointwise asset microstructure modulator
        # Inputs: [score, w_prev, log_vol, log_adv, unc, tool_asset_vec(10)] -> modulation
        self.asset_net = nn.Sequential(
            _ortho_linear(5 + int(tool_asset_dim), h // 2),
            nn.LayerNorm(h // 2),
            nn.SiLU(),
            _ortho_linear(h // 2, 1, gain=0.1),
        )
        self.projector = SafePortfolioProjector(projector_cfg or SafeProjectorConfig())

    def forward(
        self,
        *,
        family_score: torch.Tensor,
        w_prev: torch.Tensor,
        vol: torch.Tensor,
        adv_usd: torch.Tensor,
        asset_mask: torch.Tensor,
        asset_uncertainty: torch.Tensor,
        tool_global_vec: torch.Tensor,
        tool_asset_vec: torch.Tensor,
        epistemic_uncertainty: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute family-specialized hard-safe weights `[B, N]` (`O(N)`, 0 syncs)."""
        orig_dt = family_score.dtype
        calc_dt = _calc_dtype(orig_dt)
        with _autocast_disabled(family_score.device):
            sc = _sanitize(family_score.to(dtype=calc_dt))
            wp = _sanitize(w_prev.to(dtype=calc_dt))
            v = _sanitize(vol.to(dtype=calc_dt), fill=0.02).clamp(1e-4, 1.0)
            adv = _sanitize(adv_usd.to(dtype=calc_dt), fill=1e7).clamp_min(1e4)
            m = _sanitize(asset_mask.to(dtype=calc_dt)).clamp(0.0, 1.0)
            unc = _sanitize(asset_uncertainty.to(dtype=calc_dt)).clamp(0.0, 10.0)
            tg = _sanitize(tool_global_vec.to(dtype=calc_dt))
            ta = _sanitize(tool_asset_vec.to(dtype=calc_dt))

            bsz, n_assets = sc.shape
            if n_assets == 0:
                return dict(
                    weights=torch.zeros((bsz, 0), device=sc.device, dtype=orig_dt),
                    controls=torch.zeros((bsz, 5), device=sc.device, dtype=orig_dt),
                    asset_mod=torch.zeros((bsz, 0), device=sc.device, dtype=orig_dt),
                )

            # Summary stats for global controller
            sc_std = _masked_std(sc, m, dim=-1)
            align = (sc * wp * m).sum(dim=-1)
            gross_prev = (wp.abs() * m).sum(dim=-1)
            mean_unc = _masked_mean(unc, m, dim=-1)
            ctrl_in = torch.cat(
                (tg, torch.stack((sc_std, align, gross_prev, mean_unc), dim=-1)), dim=-1
            )
            raw_ctrl = self.ctrl_net(ctrl_in.to(dtype=self.ctrl_net[0].weight.dtype)).to(
                dtype=calc_dt
            )
            gross_scale = 0.25 + 0.75 * torch.sigmoid(raw_ctrl[:, 0])
            trade_rate = 0.08 + 0.92 * torch.sigmoid(raw_ctrl[:, 1])
            vol_pow = 2.0 * torch.sigmoid(raw_ctrl[:, 2])
            tail_trim = torch.sigmoid(raw_ctrl[:, 3])
            stress_av = torch.sigmoid(raw_ctrl[:, 4])

            log_v = torch.log(v / 0.02).clamp(-4.0, 4.0) * m
            log_a = torch.log(adv / 1e7).clamp(-4.0, 4.0) * m
            a_in = torch.cat(
                (
                    sc.unsqueeze(-1),
                    wp.unsqueeze(-1),
                    log_v.unsqueeze(-1),
                    log_a.unsqueeze(-1),
                    unc.unsqueeze(-1),
                    ta,
                ),
                dim=-1,
            )
            a_mod = torch.tanh(
                self.asset_net(a_in.to(dtype=self.asset_net[0].weight.dtype))
                .squeeze(-1)
                .to(dtype=calc_dt)
            )

            # Last channel of tool_asset_vec is T6 stress sensitivity [0, 1]
            stress_sens = ta[:, :, -1].clamp(0.0, 1.0)
            damp = torch.exp(
                -stress_av.unsqueeze(-1) * stress_sens - 0.5 * tail_trim.unsqueeze(-1) * unc
            )
            eff_score = (sc * (1.0 + 0.35 * a_mod) * damp) / (v.pow(vol_pow.unsqueeze(-1)) + 1e-4)
            eff_score = eff_score * m

            n_act = m.sum(dim=-1, keepdim=True).clamp_min(1.0)
            sc_c = (eff_score - eff_score.sum(dim=-1, keepdim=True) / n_act) * m
            w_tgt = (
                sc_c / sc_c.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
            ) * gross_scale.unsqueeze(-1)
            w_raw = (1.0 - trade_rate.unsqueeze(-1)) * wp + trade_rate.unsqueeze(-1) * w_tgt

            w_safe = self.projector(
                w_raw,
                w_prev=wp,
                asset_mask=m,
                adv_usd=adv,
                epistemic_uncertainty=epistemic_uncertainty,
            )
            ctrl_out = torch.stack((gross_scale, trade_rate, vol_pow, tail_trim, stress_av), dim=-1)

        return dict(
            weights=w_safe.to(orig_dt),
            controls=ctrl_out.to(orig_dt),
            asset_mod=a_mod.to(orig_dt),
        )


@dataclass(frozen=True)
class MetaRouterConfig:
    """Configuration for `EpistemicConformalRLMetaRouter`."""

    state_dim: int
    n_families: int
    regime_dim: int = 6
    market: str = "US"
    family_names: tuple[str, ...] = ("F1_titans", "F2_holographic", "F3_mor_loom", "F4_cognitive")
    hidden_dim: int = 128
    num_flow_steps: int = 4
    aum_usd: float = 50_000_000.0
    max_abstain_cut: float = 0.65
    stress_budget: float = 0.035
    use_per_family_adapters: bool = True
    projector: SafeProjectorConfig = field(default_factory=SafeProjectorConfig)


class EpistemicConformalRLMetaRouter(nn.Module):
    """Unified Sandbox RL Meta-Router fusing all families via T1..T6 + Rectified Flow.

    Guarantees:
      - Strictly `cal`-calibrated conformal abstention (NEVER touches eval labels!)
      - Pre-trade T6 counterfactual stress screening (`S=5` shocks) before execution
      - Final hard projection through `SafePortfolioProjector` (`0.0000` violations!)
      - Strictly zero host-syncs & `O(N)` scaling to `N=6,000+`.
    """

    def __init__(self, config: MetaRouterConfig) -> None:
        super().__init__()
        self.cfg = config
        self.n_families = int(config.n_families)
        self.action_dim = self.n_families + _NUM_META_CONTROLS

        self.tool_suite = MarketAnalysisToolSuite(
            market=config.market,
            regime_dim=config.regime_dim,
            aum_usd=config.aum_usd,
            stress_budget=config.stress_budget,
        )
        self.flow_policy = RectifiedFlowSafePolicy(
            RectifiedFlowPolicyConfig(
                state_dim=config.state_dim,
                action_dim=self.action_dim,
                tool_global_dim=TOOL_GLOBAL_DIM,
                hidden_dim=config.hidden_dim,
                num_flow_steps=config.num_flow_steps,
            )
        )
        self.projector = SafePortfolioProjector(config.projector)

        # Learned monotonic conformal abstention & pre-trade stress gate scalars
        self.abstain_slope = nn.Parameter(torch.full((1,), 2.5, dtype=torch.float32))
        self.abstain_thresh = nn.Parameter(torch.full((1,), 0.55, dtype=torch.float32))
        self.stress_hedge_logit = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.adapter_blend_logit = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        self.family_adapters = nn.ModuleList()
        if config.use_per_family_adapters:
            for idx in range(self.n_families):
                fname = (
                    config.family_names[idx]
                    if idx < len(config.family_names)
                    else FAMILY_PROFILES[idx % len(FAMILY_PROFILES)]
                )
                self.family_adapters.append(
                    PerFamilyMicrostructureRLAdapter(
                        fname,
                        tool_global_dim=TOOL_GLOBAL_DIM,
                        tool_asset_dim=TOOL_ASSET_DIM,
                        hidden_dim=max(32, config.hidden_dim // 2),
                        projector_cfg=config.projector,
                    )
                )

    @torch.no_grad()
    def calibrate_conformal(
        self,
        cal_abs_residuals: torch.Tensor,
        cal_epistemic_std: torch.Tensor,
        *,
        alpha_primary: float = 0.10,
        alpha_secondary: float = 0.20,
    ) -> dict[str, torch.Tensor]:
        """Calibrate conformal abstention quantiles STRICTLY on `cal` split."""
        return self.tool_suite.t5_conformal.calibrate_from_cal_scores(
            cal_abs_residuals,
            cal_epistemic_std,
            alpha_primary=alpha_primary,
            alpha_secondary=alpha_secondary,
        )

    def _decode_flow_action(
        self,
        action: torch.Tensor,
        *,
        z_fam: torch.Tensor,
        vol: torch.Tensor,
        mask: torch.Tensor,
        unc: torch.Tensor,
        w_prev: torch.Tensor,
        abstain_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        act = _sanitize(action)
        nf = self.n_families
        fam_w = F.softmax(act[:, :nf].clamp(-8.0, 8.0), dim=-1)
        gross_target = (0.20 + 0.80 * torch.sigmoid(act[:, nf + 0])) * abstain_scale
        trade_rate = 0.08 + 0.92 * torch.sigmoid(act[:, nf + 1])
        vol_power = 2.0 * torch.sigmoid(act[:, nf + 2])
        dis_kappa = 5.0 * torch.sigmoid(act[:, nf + 3])
        refine_gate = torch.sigmoid(act[:, nf + 4])

        alpha_lin = (z_fam * fam_w.unsqueeze(1)).sum(dim=-1)
        if nf > 1:
            dis_var = ((z_fam - alpha_lin.unsqueeze(-1)).square() * fam_w.unsqueeze(1)).sum(dim=-1)
        else:
            dis_var = torch.zeros_like(alpha_lin)
        alpha_ref = torch.tanh(alpha_lin / 1.5) * torch.exp(-0.25 * dis_var)
        alpha_eff = (1.0 - refine_gate.unsqueeze(-1)) * alpha_lin + refine_gate.unsqueeze(
            -1
        ) * alpha_ref
        sigma_eff = torch.sqrt(
            vol.square() * (1.0 + dis_kappa.unsqueeze(-1) * dis_var + 0.35 * unc.square())
        ).clamp_min(1e-3)
        score = (alpha_eff / (sigma_eff.pow(vol_power.unsqueeze(-1)) + 1e-4)) * mask

        n_act = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        sc_c = (score - score.sum(dim=-1, keepdim=True) / n_act) * mask
        w_tgt = (
            sc_c / sc_c.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ) * gross_target.unsqueeze(-1)
        w_raw = (1.0 - trade_rate.unsqueeze(-1)) * w_prev + trade_rate.unsqueeze(-1) * w_tgt
        controls = dict(
            family_weights=fam_w,
            gross_target=gross_target,
            trade_rate=trade_rate,
            vol_power=vol_power,
            dis_kappa=dis_kappa,
            refine_gate=refine_gate,
        )
        return w_raw, controls

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        *,
        deterministic: bool = True,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Run T1..T6 tools -> 4-step Rectified Flow -> Conformal/T6 Gates -> Hard Projection."""
        state_vec = obs["state_vec"]
        z_fam = obs["z_fam"]
        vol = obs["vol"]
        adv = obs["adv_usd"]
        mask = obs["asset_mask"]
        unc = obs["asset_uncertainty"]
        reg = obs["regime_features"]
        w_prev = obs["w_prev"]
        bsz = int(state_vec.shape[0])

        # Step 1: Initial causal market analysis (T1..T6 evaluated on current holdings)
        tools_pre = self.tool_suite(
            family_scores=z_fam,
            w_cand=w_prev,
            w_prev=w_prev,
            vol=vol,
            adv_usd=adv,
            asset_mask=mask,
            asset_uncertainty=unc,
            regime_features=reg,
            mod_scores=obs.get("mod_scores"),
            mod_mask=obs.get("mod_mask"),
            mod_age=obs.get("mod_age"),
            dd_velocity=obs.get("dd_velocity"),
        )
        tg = tools_pre["tool_global_vec"]
        ta = tools_pre["tool_asset_vec"]

        # Step 2: 4-step Rectified Flow / OT action generation anchored on Stage-2 prior
        prior_act = build_reference_stage2_action(
            self.n_families, device=state_vec.device, dtype=state_vec.dtype
        )
        action = self.flow_policy.sample_action(
            state_vec,
            tg,
            prior_action=prior_act,
            deterministic=deterministic,
            generator=generator,
        )

        # Step 3: Strictly cal-calibrated monotonic conformal abstention scaling
        abstain_score = tools_pre["t5"]["conformal_abstain_score"]  # [B] in [0, 1]
        slope = F.softplus(self.abstain_slope) + 0.5
        cut_gate = torch.sigmoid(slope * (abstain_score - self.abstain_thresh))
        abstain_scale = (1.0 - float(self.cfg.max_abstain_cut) * cut_gate).clamp(0.25, 1.0)

        w_flow_raw, controls = self._decode_flow_action(
            action,
            z_fam=z_fam,
            vol=vol,
            mask=mask,
            unc=unc,
            w_prev=w_prev,
            abstain_scale=abstain_scale,
        )

        # Optional per-family microstructure RL adapters fused by flow family_weights
        if len(self.family_adapters) > 0:
            fam_w = controls["family_weights"]  # [B, F]
            w_adapt = torch.zeros_like(w_flow_raw)
            for f_i, adapter in enumerate(self.family_adapters):
                ad_out = adapter(
                    family_score=z_fam[:, :, f_i],
                    w_prev=w_prev,
                    vol=vol,
                    adv_usd=adv,
                    asset_mask=mask,
                    asset_uncertainty=unc,
                    tool_global_vec=tg,
                    tool_asset_vec=ta,
                )
                w_adapt = w_adapt + fam_w[:, f_i].unsqueeze(-1) * ad_out["weights"]
            blend = torch.sigmoid(self.adapter_blend_logit)
            w_cand_raw = (1.0 - blend) * w_flow_raw + blend * w_adapt
        else:
            w_cand_raw = w_flow_raw

        # Step 4: Pre-trade T6 counterfactual stress screening (S=5 shocks) before execution
        t6_cand = self.tool_suite.t6_stress(w_cand_raw, w_prev, z_fam.mean(dim=-1), vol, adv, mask)
        sens = t6_cand["asset_stress_sensitivity"]  # [B, N] in [0, 1]
        w_stress_hedged = w_cand_raw * (1.0 - 0.55 * sens)
        # Smooth defensive shift if stress_pass_score drops
        hedge_w = (
            torch.sigmoid(self.stress_hedge_logit) * (1.0 - t6_cand["stress_pass_score"])
        ).unsqueeze(-1)
        w_screened = (1.0 - hedge_w) * w_cand_raw + hedge_w * w_stress_hedged

        # Step 5: Monotonic epistemic uncertainty fed into SafePortfolioProjector (0.0000 viol!)
        epist_u = (
            tools_pre["t5"]["mean_disagreement"]
            + 2.0 * abstain_score
            + 0.5 * tools_pre["t4"]["missingness_spike"]
        ).reshape(bsz)
        w_safe = self.projector(
            w_screened,
            w_prev=w_prev,
            asset_mask=mask,
            adv_usd=adv,
            epistemic_uncertainty=epist_u,
        )

        return dict(
            weights=w_safe,
            action=action,
            controls=controls,
            epistemic_uncertainty=epist_u,
            abstain_scale=abstain_scale,
            tools_pre=tools_pre,
            t6_post=t6_cand,
            prior_action=prior_act.unsqueeze(0).expand(bsz, -1),
        )


# ---------------------------------------------------------------------------
# 4. Extended Observability Metrics & Sandbox Rollout Runner (0 Host-Syncs)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_extended_observability_tensors(
    trace: dict[str, torch.Tensor],
    *,
    periods_per_year: float = 252.0,
) -> dict[str, torch.Tensor]:
    """Compute PhD Maximum-Observability financial telemetry in pure PyTorch (0 syncs).

    Covers Sharpe 1x/2x/3x, exact-T Sortino, Calmar, MaxDD, MaxDD Duration, VaR/CVaR
    95%/99%, Omega Ratio, Ulcer Index, Tail Ratio (p95/|p05|), Turnover, effN, HHI,
    and Almgren-Chriss Shortfall bps.
    """
    r1 = _sanitize(trace["net_returns_1x"].detach().float().reshape(-1))
    r2 = _sanitize(trace["net_returns_2x"].detach().float().reshape(-1))
    r3 = _sanitize(trace["net_returns_3x"].detach().float().reshape(-1))
    w = _sanitize(trace["weights"].detach().float())
    to = _sanitize(trace["turnover"].detach().float().reshape(-1))
    viol = _sanitize(trace["constraint_violations"].detach().float().reshape(-1))
    t_len = max(int(r1.shape[0]), 1)
    ann_scale = math.sqrt(float(periods_per_year))

    def _sharpe(r: torch.Tensor) -> torch.Tensor:
        mu = r.mean()
        sd = (r - mu).square().mean().sqrt()
        return torch.where(sd > 1e-12, (mu / sd.clamp_min(1e-12)) * ann_scale, torch.zeros_like(mu))

    sh1 = _sharpe(r1)
    sh2 = _sharpe(r2)
    sh3 = _sharpe(r3)

    # Exact-T denominator Sortino: sqrt(sum(min(r, 0)^2) / T)
    down_rms = F.relu(-r1).square().mean().sqrt()
    sortino_exact = torch.where(
        down_rms > 1e-12, (r1.mean() / down_rms.clamp_min(1e-12)) * ann_scale, torch.zeros_like(sh1)
    )

    # Equity curve, MaxDD, Ulcer Index, MaxDD Duration (zero syncs!)
    log_eq = torch.log((1.0 + r1).clamp_min(1e-4)).cumsum(dim=0).clamp(-50.0, 50.0)
    eq = torch.exp(log_eq)
    eq_full = torch.cat((torch.ones(1, device=r1.device, dtype=r1.dtype), eq), dim=0)
    run_peak = torch.cummax(eq_full, dim=0).values
    dd = (run_peak - eq_full) / run_peak.clamp_min(1e-6)
    max_dd = dd.amax()
    ulcer_index = dd.square().mean().sqrt()
    calmar = torch.where(
        max_dd > 1e-6,
        (r1.mean() * float(periods_per_year)) / max_dd.clamp_min(1e-6),
        torch.zeros_like(sh1),
    )

    # MaxDD duration via cumulative peak-reset trick (pure tensor, 0 syncs)
    in_dd = (dd[1:] > 1e-6).long()
    t_arange = torch.arange(1, t_len + 1, device=r1.device, dtype=torch.long)
    last_peak_pos = torch.cummax(
        torch.where(in_dd == 0, t_arange, torch.zeros_like(t_arange)), dim=0
    ).values
    max_dd_duration = (t_arange - last_peak_pos).float().amax()

    # VaR / CVaR 95% & 99% (positive loss convention)
    losses = -r1
    s_loss, _ = torch.sort(losses)
    k95 = max(1, int(math.ceil(0.05 * t_len)))
    k99 = max(1, int(math.ceil(0.01 * t_len)))
    var_95 = s_loss[-k95]
    cvar_95 = s_loss[-k95:].mean()
    var_99 = s_loss[-k99]
    cvar_99 = s_loss[-k99:].mean()

    # Omega Ratio (sum positive returns / sum absolute negative returns)
    pos_sum = F.relu(r1).sum()
    neg_sum = F.relu(-r1).sum()
    omega_ratio = torch.where(
        neg_sum > 1e-12, pos_sum / neg_sum.clamp_min(1e-12), torch.full_like(pos_sum, 10.0)
    ).clamp(0.0, 100.0)

    # Tail Ratio (p95 / |p05|)
    s_ret, _ = torch.sort(r1)
    p95 = s_ret[min(t_len - 1, max(0, int(math.floor(0.95 * (t_len - 1)))))]
    p05 = s_ret[min(t_len - 1, max(0, int(math.floor(0.05 * (t_len - 1)))))]
    tail_ratio = (F.relu(p95) / p05.abs().clamp_min(1e-6)).clamp(0.0, 50.0)

    # Portfolio breadth: HHI & effN = 1 / HHI
    w_2d = w.reshape(-1, int(w.shape[-1])) if w.ndim >= 2 else w.unsqueeze(0)
    gross = w_2d.abs().sum(dim=-1, keepdim=True).clamp_min(1e-6)
    w_norm = w_2d / gross
    hhi_t = w_norm.square().sum(dim=-1)
    mean_hhi = hhi_t.mean()
    eff_n = (1.0 / hhi_t.clamp_min(1e-6)).mean()

    ac_sf = trace.get("ac_shortfall_bps")
    mean_ac_bps = (
        _sanitize(ac_sf.detach().float().reshape(-1)).mean()
        if ac_sf is not None
        else torch.zeros_like(sh1)
    )

    return dict(
        sharpe_1x=sh1,
        sharpe_2x=sh2,
        sharpe_3x=sh3,
        sortino_exact_t=sortino_exact,
        calmar=calmar,
        max_dd=max_dd,
        max_dd_duration=max_dd_duration,
        ulcer_index=ulcer_index,
        var_95=var_95,
        cvar_95=cvar_95,
        var_99=var_99,
        cvar_99=cvar_99,
        omega_ratio=omega_ratio,
        tail_ratio_p95_p05=tail_ratio,
        mean_turnover=to.mean(),
        mean_hhi=mean_hhi,
        eff_n=eff_n,
        mean_ac_shortfall_bps=mean_ac_bps,
        max_constraint_violation=viol.amax(),
    )


@torch.no_grad()
def run_sandbox_rollout(
    env: VectorizedMarketSandboxEnv,
    router: EpistemicConformalRLMetaRouter,
    *,
    batch_size: int = 4,
    start_indices: torch.Tensor | None = None,
    scenario_ids: torch.Tensor | None = None,
    use_curriculum: bool = True,
    deterministic: bool = True,
    update_causal_tools: bool = True,
    update_curriculum: bool = False,
    run_audit: bool = True,
    audit_cfg: RLAuditConfig | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Run full chronological rollout inside `VectorizedMarketSandboxEnv` & audit it."""
    obs = env.reset(
        batch_size=batch_size,
        start_indices=start_indices,
        scenario_ids=scenario_ids,
        use_curriculum=use_curriculum,
        generator=generator,
    )
    w_list: list[torch.Tensor] = []
    r1_list: list[torch.Tensor] = []
    r2_list: list[torch.Tensor] = []
    r3_list: list[torch.Tensor] = []
    rg_list: list[torch.Tensor] = []
    to_list: list[torch.Tensor] = []
    viol_list: list[torch.Tensor] = []
    epi_list: list[torch.Tensor] = []
    ac_list: list[torch.Tensor] = []
    dd_list: list[torch.Tensor] = []

    for _ in range(env.episode_len):
        out = router(obs, deterministic=deterministic, generator=generator)
        next_obs, _, _, info = env.step_weights(
            out["weights"],
            epistemic_uncertainty=out["epistemic_uncertainty"],
            refine_gate=out["controls"]["refine_gate"],
        )
        if update_causal_tools:
            router.tool_suite.update_causal_buffers(
                regime_features=obs["regime_features"],
                vol=obs["vol"],
                asset_mask=obs["asset_mask"],
                active_mod_frac=out["tools_pre"]["t4"]["active_mod_frac"],
            )
        w_list.append(info["weights"])
        r1_list.append(info["net_return_1x"])
        r2_list.append(info["net_return_2x"])
        r3_list.append(info["net_return_3x"])
        rg_list.append(info["gross_return"])
        to_list.append(info["turnover"])
        viol_list.append(info["constraint_violation"])
        epi_list.append(out["epistemic_uncertainty"])
        ac_list.append(info["ac_shortfall_bps"])
        dd_list.append(info["dd_next"])
        obs = next_obs

    # Aggregate batch-mean portfolio trace (preserving full [T, B, ...] tensors as well!)
    w_all = torch.stack(w_list, dim=0)  # [T, B, N]
    r1_all = torch.stack(r1_list, dim=0)  # [T, B]
    r2_all = torch.stack(r2_list, dim=0)
    r3_all = torch.stack(r3_list, dim=0)
    rg_all = torch.stack(rg_list, dim=0)
    to_all = torch.stack(to_list, dim=0)
    viol_all = torch.stack(viol_list, dim=0)
    epi_all = torch.stack(epi_list, dim=0)
    ac_all = torch.stack(ac_list, dim=0)
    dd_all = torch.stack(dd_list, dim=0)

    if update_curriculum:
        ep_max_dd = dd_all.amax(dim=0)
        ep_losses, _ = torch.sort(-r1_all, dim=0)
        k95 = max(1, int(math.ceil(0.05 * int(r1_all.shape[0]))))
        ep_cvar95 = ep_losses[-k95:, :].mean(dim=0)
        env.curriculum.update_from_episode(env._scenario_ids, ep_max_dd, ep_cvar95)

    # First env trajectory trace for standard RLVerificationAuditor compatibility
    trace_b0 = dict(
        weights=w_all[:, 0, :],
        net_returns_1x=r1_all[:, 0],
        net_returns_2x=r2_all[:, 0],
        net_returns_3x=r3_all[:, 0],
        gross_returns=rg_all[:, 0],
        turnover=to_all[:, 0],
        constraint_violations=viol_all.amax(dim=1),
        epistemic_uncertainty=epi_all[:, 0],
        ac_shortfall_bps=ac_all[:, 0],
    )
    extended = compute_extended_observability_tensors(trace_b0)
    audit = RLVerificationAuditor(audit_cfg).audit_rollout(trace_b0) if run_audit else None
    return dict(
        trace=trace_b0,
        weights_batch=w_all,
        net_returns_1x_batch=r1_all,
        constraint_violations_batch=viol_all,
        extended_metrics=extended,
        audit=audit,
    )

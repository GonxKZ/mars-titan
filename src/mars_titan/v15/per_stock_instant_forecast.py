"""Per-Stock, Per-Instant Multi-Horizon Forecast Adapter, Coherence Auditor & §16 Metrics.

Implements the companion §02-§03 & §16 capability for MARS-TITAN V15 without adding a
6th model family:
  1. `PerStockInstantForecastAdapter`:
     - Unified lightweight adapter attaching to the shared `hidden` representation of ANY
       canonical family (`F1..F5`), strictly OFF by default (`enabled=False` -> literal
       `0-ULP` zero-touch pass-through).
     - Strict IEEE-754 FP32 parameters/projections (`torch.autocast(..., enabled=False)`,
       rejects FP16/BF16/FP8 fail-closed) + FP64 internal probability, variance, and
       decision-economics math; `CUDAGraph`-safe (`0` host syncs) and `0*NaN`-immune.
     - Single nested competing-risks hazard chain (`FirstPassageHazardHead`) over base
       steps projecting nested canonical horizons (e.g., `15m / 30m / 1h / 4h`) with
       exact `< 1e-15` mass conservation and guaranteed monotone survival & cumulative
       first-passage curves.
     - Causal linear-factor decomposition of expected return into
       `(market_component, sector_component, idiosyncratic_component)` + incremental
       residual over known causal factors.
     - Explicit Law-of-Total-Variance `epistemic_uncertainty` vs `aleatoric_uncertainty`
       separation, monotone path `adverse_excursion` (MAE) & `favorable_excursion` (MFE)
       conditional bounds, and calibrated `(reversal, continuation, false_breakout,
       extreme_vol)` probabilities.
     - Explicit decision economics `(ev_act_now, ev_wait, ev_abstain)` net of expected
       execution cost and `signal_half_life_steps`.
  2. `audit_multihorizon_coherence`:
     - Audits survival monotonicity, cumulative hit monotonicity, probability conservation,
       MAE/MFE horizon monotonicity, and explicitly flags illegal linear/`sqrt(h)`
       quantile-sum fabrication and covariance-ignoring variance-sum assumptions.
  3. `compute_per_stock_instant_metrics`:
     - Additive §16 per-stock / per-instant metric suite (preserving all 45 canonical
       metrics untouched): temporal precision, time-to-event error, MAE/MFE calibration,
       false alerts/hour, signal duration/decay, regime-conditioned error, abstention
       quality, and post-execution utility — NEVER replacing undefined metrics with `0.0`
       (always returns explicit `MetricValue(value=None, defined=False, reason=...)`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mars_titan.v15.canonical_horizons_and_first_passage import (
    CanonicalHorizonSpec,
    FirstPassageDistribution,
    FirstPassageHazardHead,
    FirstPassageOutcome,
    first_passage_censored_nll,
    partial_id_advantage_bounds,
    partial_id_brier_bounds,
    resolve_canonical_horizon,
)

__all__ = [
    "CANONICAL_FAMILY_IDS",
    "DEFAULT_INTRADAY_NESTED_HORIZONS",
    "DecisionAction",
    "DecisionEconomicsOutput",
    "FactorDecompositionOutput",
    "MetricValue",
    "MultiHorizonCoherenceAudit",
    "NestedHorizonPlan",
    "PerStockInstantForecastAdapter",
    "PerStockInstantForecastOutput",
    "StructuralEventProbs",
    "UncertaintyDecompositionOutput",
    "audit_multihorizon_coherence",
    "build_nested_horizon_plan",
    "compute_per_stock_instant_metrics",
    "per_stock_instant_forecast_loss",
]

CANONICAL_FAMILY_IDS: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
DEFAULT_INTRADAY_NESTED_HORIZONS: tuple[str, ...] = ("15m", "30m", "1h", "4h")

_ALLOWED_FLOAT_DTYPES = (torch.float32, torch.float64)


class DecisionAction(IntEnum):
    """Explicit three-way execution decision."""

    ABSTAIN = 0
    ACT_NOW = 1
    WAIT = 2


def _check_allowed_float(t: torch.Tensor, name: str) -> None:
    if t.dtype not in _ALLOWED_FLOAT_DTYPES:
        raise TypeError(
            f"{name} must be strict IEEE-754 float32 or float64 (zero BF16/FP16/FP8), got {t.dtype}"
        )


def _expand_mask(valid_mask: torch.Tensor, target_ndim: int, ref_shape: torch.Size) -> torch.Tensor:
    if valid_mask.dtype != torch.bool:
        raise TypeError(f"valid_mask must have dtype torch.bool, got {valid_mask.dtype}")
    if valid_mask.shape != ref_shape[: valid_mask.ndim]:
        raise ValueError(
            f"valid_mask shape {tuple(valid_mask.shape)} does not match prefix of "
            f"{tuple(ref_shape)}"
        )
    return valid_mask.view(valid_mask.shape + (1,) * (target_ndim - valid_mask.ndim))


def _horizon_comparable_minutes(spec: CanonicalHorizonSpec) -> int:
    """Convert a canonical horizon spec to comparable active minutes for nesting validation."""
    if spec.units == "minutes":
        return int(spec.span)
    if spec.units == "sessions":
        # Standard equity RTH session = 390 active minutes (strictly ordered with intraday!)
        return int(spec.span) * 390
    if spec.units == "civil_days":
        # 7 civil days ~= 5 trading sessions (1950 active min) for nesting order validation
        return max(1, (int(spec.span) * 5 * 390) // 7)
    raise ValueError(f"unsupported horizon units: {spec.units!r}")


def _coerce_nonneg_scalar_exec_cost(execution_cost: int | float) -> float:
    """Validate and coerce a scalar execution cost (non-bool, finite, >= 0.0)."""
    if isinstance(execution_cost, bool):
        raise TypeError("execution_cost must be a finite non-negative float or Tensor, got bool")
    val = float(execution_cost)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"execution_cost must be finite and >= 0, got {execution_cost!r}")
    return val


@dataclass(frozen=True)
class NestedHorizonPlan:
    """Validated strictly increasing nested horizon schedule from `CANONICAL_HORIZON_REGISTRY`."""

    specs: tuple[CanonicalHorizonSpec, ...]
    codes: tuple[str, ...]
    base_step_minutes: int
    step_indices: tuple[int, ...]  # 0-based index into base hazard chain [0 .. num_base_steps-1]
    step_counts: tuple[int, ...]  # 1-based step counts (step_indices[m] + 1)
    num_base_steps: int


def build_nested_horizon_plan(
    horizons: Sequence[str | CanonicalHorizonSpec] = DEFAULT_INTRADAY_NESTED_HORIZONS,
    *,
    base_step_horizon: str | CanonicalHorizonSpec | None = None,
) -> NestedHorizonPlan:
    """Build a strictly nested multi-horizon plan validated against `CANONICAL_HORIZON_REGISTRY`.

    Rejects `O20 <-> O2O` conflation, ambiguous strings (`H_1M`/`1M`), duplicate horizons,
    non-increasing horizon order, `base_step_horizon > horizons[0]`, and non-divisible
    explicit `base_step_horizon`. When `base_step_horizon is None`, uses exact `math.gcd`
    across comparable minutes so every horizon checkpoint maps to an exact proportional step.
    """
    if len(horizons) == 0:
        raise ValueError("horizons must be non-empty")
    specs = tuple(resolve_canonical_horizon(h) for h in horizons)
    codes = tuple(s.code for s in specs)
    if len(set(codes)) != len(codes):
        raise ValueError(f"duplicate horizons in nested plan: {codes}")

    mins = tuple(_horizon_comparable_minutes(s) for s in specs)
    for i in range(len(mins) - 1):
        if mins[i + 1] <= mins[i]:
            raise ValueError(
                f"nested horizons must be strictly increasing, got {codes[i]} ({mins[i]}m) "
                f">= {codes[i + 1]} ({mins[i + 1]}m)"
            )

    if base_step_horizon is not None:
        base_spec = resolve_canonical_horizon(base_step_horizon)
        base_min = _horizon_comparable_minutes(base_spec)
        if base_min <= 0:
            raise ValueError(f"invalid base step minutes: {base_min}")
        if base_min > mins[0]:
            raise ValueError(
                f"base_step_horizon {base_spec.code!r} ({base_min}m) cannot exceed shortest "
                f"horizon {codes[0]!r} ({mins[0]}m)"
            )
        if not all(m % base_min == 0 for m in mins):
            raise ValueError(
                f"horizons {codes} ({mins}m) are not exact integer multiples of "
                f"base_step_horizon {base_spec.code!r} ({base_min}m)"
            )
    else:
        base_min = math.gcd(*mins)
        if base_min <= 0:
            raise ValueError(f"invalid base step minutes: {base_min}")

    step_counts = tuple(m // base_min for m in mins)
    step_indices = tuple(sc - 1 for sc in step_counts)
    return NestedHorizonPlan(
        specs=specs,
        codes=codes,
        base_step_minutes=base_min,
        step_indices=step_indices,
        step_counts=step_counts,
        num_base_steps=step_counts[-1],
    )


# ---------------------------------------------------------------------------
# Structured FP64 Internal Outputs (with FP32 Public Views)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FactorDecompositionOutput:
    """Causal linear-factor decomposition of expected return (exact additive conservation)."""

    expected_total_return: torch.Tensor  # [..., H] float64
    market_component: torch.Tensor  # [..., H] float64
    sector_component: torch.Tensor  # [..., H] float64
    idiosyncratic_component: torch.Tensor  # [..., H] float64
    incremental_residual: torch.Tensor  # [..., H] float64 (residual over known causal factors)
    idiosyncratic_share: torch.Tensor  # [..., H] float64 in [0, 1]
    beta_market: torch.Tensor  # [...] float64
    beta_sector: torch.Tensor  # [...] float64

    @property
    def max_decomposition_residual(self) -> torch.Tensor:
        recon = self.market_component + self.sector_component + self.idiosyncratic_component
        return (self.expected_total_return - recon).abs().max()


@dataclass(frozen=True)
class UncertaintyDecompositionOutput:
    """Exact Law-of-Total-Variance epistemic vs aleatoric uncertainty separation."""

    mean_return: torch.Tensor  # [..., H] float64
    aleatoric_variance: torch.Tensor  # [..., H] float64 (> 0)
    epistemic_variance: torch.Tensor  # [..., H] float64 (>= 0)
    total_variance: torch.Tensor  # [..., H] float64 (= aleatoric + epistemic)
    aleatoric_uncertainty: torch.Tensor  # [..., H] float64 (std)
    epistemic_uncertainty: torch.Tensor  # [..., H] float64 (std)
    total_uncertainty: torch.Tensor  # [..., H] float64 (std)
    epistemic_fraction: torch.Tensor  # [..., H] float64 in [0, 1]
    member_means: torch.Tensor  # [..., E, H] float64
    member_variances: torch.Tensor  # [..., E, H] float64


@dataclass(frozen=True)
class StructuralEventProbs:
    """Calibrated path/regime structural event probabilities in (0, 1)."""

    prob_reversal: torch.Tensor  # [..., H] float64
    prob_continuation: torch.Tensor  # [..., H] float64
    prob_false_breakout: torch.Tensor  # [..., H] float64
    prob_extreme_vol: torch.Tensor  # [..., H] float64


@dataclass(frozen=True)
class DecisionEconomicsOutput:
    """Explicit net decision economics `(ev_act_now, ev_wait, ev_abstain)` & signal half-life."""

    ev_act_now: torch.Tensor  # [..., H] float64
    ev_wait: torch.Tensor  # [..., H] float64
    ev_abstain: torch.Tensor  # [..., H] float64 (exact 0.0 reference)
    recommended_action: torch.Tensor  # [..., H] int64 in DecisionAction (0=ABSTAIN, 1=ACT, 2=WAIT)
    signal_half_life_steps: torch.Tensor  # [...] float64 (> 0)
    one_step_decay_factor: torch.Tensor  # [...] float64 in (0, 1)
    expected_exec_cost: torch.Tensor  # [..., H] float64 (>= 0)
    ev_advantage_over_abstain: torch.Tensor  # [..., H] float64


@dataclass(frozen=True)
class PerStockInstantForecastOutput:
    """Complete per-stock, per-instant multi-horizon probabilistic & decision forecast."""

    family_id: str
    horizon_plan: NestedHorizonPlan
    base_first_passage: FirstPassageDistribution  # [..., J_max]
    horizon_survival: torch.Tensor  # [..., H] float64 monotone non-increasing in H
    horizon_cum_p_up: torch.Tensor  # [..., H] float64 monotone non-decreasing in H
    horizon_cum_p_down: torch.Tensor  # [..., H] float64 monotone non-decreasing in H
    horizon_cum_p_hit: torch.Tensor  # [..., H] float64 monotone non-decreasing in H
    horizon_probs_3way: torch.Tensor  # [..., H, 3] float64 (SURVIVE, UP_FIRST, DOWN_FIRST)
    factor_decomp: FactorDecompositionOutput
    uncertainty: UncertaintyDecompositionOutput
    adverse_excursion_expected: torch.Tensor  # [..., H] float64 MAE mean >= 0 monotone in H
    adverse_excursion_median: torch.Tensor  # [..., H] float64 MAE q50 >= 0 monotone in H
    adverse_excursion_upper_q90: torch.Tensor  # [..., H] float64 >= median, monotone in H
    favorable_excursion_expected: torch.Tensor  # [..., H] float64 MFE mean >= 0 monotone in H
    favorable_excursion_median: torch.Tensor  # [..., H] float64 MFE q50 >= 0 monotone in H
    favorable_excursion_upper_q90: torch.Tensor  # [..., H] float64 >= median, monotone in H
    structural_events: StructuralEventProbs
    decision_economics: DecisionEconomicsOutput

    def to_fp32_dict(self) -> dict[str, torch.Tensor]:
        """Return pure IEEE-754 FP32 public views (plus int64 action) for downstream consumers."""
        return {
            "horizon_survival": self.horizon_survival.to(torch.float32),
            "horizon_cum_p_up": self.horizon_cum_p_up.to(torch.float32),
            "horizon_cum_p_down": self.horizon_cum_p_down.to(torch.float32),
            "horizon_cum_p_hit": self.horizon_cum_p_hit.to(torch.float32),
            "horizon_probs_3way": self.horizon_probs_3way.to(torch.float32),
            "expected_total_return": self.factor_decomp.expected_total_return.to(torch.float32),
            "market_component": self.factor_decomp.market_component.to(torch.float32),
            "sector_component": self.factor_decomp.sector_component.to(torch.float32),
            "idiosyncratic_component": self.factor_decomp.idiosyncratic_component.to(torch.float32),
            "incremental_residual": self.factor_decomp.incremental_residual.to(torch.float32),
            "epistemic_uncertainty": self.uncertainty.epistemic_uncertainty.to(torch.float32),
            "aleatoric_uncertainty": self.uncertainty.aleatoric_uncertainty.to(torch.float32),
            "total_uncertainty": self.uncertainty.total_uncertainty.to(torch.float32),
            "adverse_excursion_expected": self.adverse_excursion_expected.to(torch.float32),
            "adverse_excursion_median": self.adverse_excursion_median.to(torch.float32),
            "adverse_excursion_upper_q90": self.adverse_excursion_upper_q90.to(torch.float32),
            "favorable_excursion_expected": self.favorable_excursion_expected.to(torch.float32),
            "favorable_excursion_median": self.favorable_excursion_median.to(torch.float32),
            "favorable_excursion_upper_q90": self.favorable_excursion_upper_q90.to(torch.float32),
            "prob_reversal": self.structural_events.prob_reversal.to(torch.float32),
            "prob_continuation": self.structural_events.prob_continuation.to(torch.float32),
            "prob_false_breakout": self.structural_events.prob_false_breakout.to(torch.float32),
            "prob_extreme_vol": self.structural_events.prob_extreme_vol.to(torch.float32),
            "ev_act_now": self.decision_economics.ev_act_now.to(torch.float32),
            "ev_wait": self.decision_economics.ev_wait.to(torch.float32),
            "ev_abstain": self.decision_economics.ev_abstain.to(torch.float32),
            "recommended_action": self.decision_economics.recommended_action,
            "signal_half_life_steps": self.decision_economics.signal_half_life_steps.to(
                torch.float32
            ),
        }


# ---------------------------------------------------------------------------
# 5-Family Unified Adapter (OFF by Default -> Literal 0-ULP Parity, ZERO 6th Family)
# ---------------------------------------------------------------------------


class PerStockInstantForecastAdapter(nn.Module):
    """Unified per-stock, per-instant multi-horizon forecast adapter for ANY `F1..F5` family.

    Attaches to the shared `[..., D]` hidden state of `F1, F2, F3, F4, or F5` (NEVER a 6th
    model family). Defaults to `enabled=False` so `maybe_forward(...)` returns `None` with
    literal `0-ULP` zero-touch parity on frozen baselines.
    """

    def __init__(
        self,
        in_dim: int,
        *,
        family_id: str = "F1",
        horizons: Sequence[str | CanonicalHorizonSpec] = DEFAULT_INTRADAY_NESTED_HORIZONS,
        base_step_horizon: str | CanonicalHorizonSpec | None = None,
        hidden_dim: int = 32,
        n_ensemble: int = 4,
        enabled: bool = False,
        default_exec_cost_bps: float = 2.0,
        risk_aversion: float = 0.25,
        wait_cost_discount: float = 0.75,
        wait_epistemic_relief: float = 0.35,
    ) -> None:
        super().__init__()
        if family_id not in CANONICAL_FAMILY_IDS:
            raise ValueError(
                f"family_id must be one of canonical families {CANONICAL_FAMILY_IDS} "
                f"(ZERO 6th family permitted!), got {family_id!r}"
            )
        if in_dim < 1:
            raise ValueError(f"in_dim must be >= 1, got {in_dim}")
        if hidden_dim < 0:
            raise ValueError(f"hidden_dim must be >= 0, got {hidden_dim}")
        if n_ensemble < 2:
            raise ValueError(f"n_ensemble must be >= 2 for epistemic separation, got {n_ensemble}")
        if default_exec_cost_bps < 0.0:
            raise ValueError(f"default_exec_cost_bps must be >= 0, got {default_exec_cost_bps}")

        self.family_id = str(family_id)
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_ensemble = int(n_ensemble)
        self.enabled = bool(enabled)
        self.default_exec_cost = float(default_exec_cost_bps) * 1e-4
        self.risk_aversion = float(risk_aversion)
        self.wait_cost_discount = float(wait_cost_discount)
        self.wait_epistemic_relief = float(wait_epistemic_relief)

        self.horizon_plan = build_nested_horizon_plan(horizons, base_step_horizon=base_step_horizon)
        self.num_horizons = len(self.horizon_plan.codes)
        self.register_buffer(
            "_horizon_step_idx",
            torch.tensor(self.horizon_plan.step_indices, dtype=torch.int64),
            persistent=False,
        )

        # Shared strict-FP32 feature trunk (optional lightweight LayerNorm + MLP)
        trunk_dim = self.hidden_dim if self.hidden_dim > 0 else self.in_dim
        if self.hidden_dim > 0:
            self.trunk_norm: nn.Module = nn.LayerNorm(self.in_dim)
            self.trunk_fc: nn.Linear | None = nn.Linear(self.in_dim, self.hidden_dim)
        else:
            self.trunk_norm = nn.Identity()
            self.trunk_fc = None

        # 1) Nested competing-risks first-passage hazard head over J_max base steps
        self.first_passage_head = FirstPassageHazardHead(
            in_dim=trunk_dim,
            num_steps=self.horizon_plan.num_base_steps,
            hidden_dim=0,
        )

        # 2) Causal linear-factor decomposition heads:
        #    default betas [2] (market, sector), factor moves [2*H], idiosyncratic alpha [H]
        self.factor_beta_head = nn.Linear(trunk_dim, 2)
        self.factor_move_head = nn.Linear(trunk_dim, 2 * self.num_horizons)
        self.idio_alpha_head = nn.Linear(trunk_dim, self.num_horizons)

        # 3) Epistemic / Aleatoric ensemble head: E members x (mean_h, raw_var_h)
        self.ensemble_mean_head = nn.Linear(trunk_dim, self.n_ensemble * self.num_horizons)
        self.ensemble_var_head = nn.Linear(trunk_dim, self.n_ensemble * self.num_horizons)

        # 4) Monotone path MAE & MFE excursion increment heads (6 channels x H:
        #    mae_med_inc, mae_q90_gap, mae_mean_inc, mfe_med_inc, mfe_q90_gap, mfe_mean_inc)
        #    Decouples conditional mean from q90 (mean > q90 is valid on right-skewed excursions!)
        #    while strictly preserving q90 >= median >= 0 and horizon monotonicity.
        self.excursion_head = nn.Linear(trunk_dim, 6 * self.num_horizons)

        # 5) Structural event logits (4 events x H: reversal, continuation, false_breakout, ext_vol)
        self.event_head = nn.Linear(trunk_dim, 4 * self.num_horizons)

        # 6) Signal half-life head (scalar > 0 per instant)
        self.half_life_head = nn.Linear(trunk_dim, 1)

    def maybe_forward(
        self,
        hidden: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        factor_exposures: torch.Tensor | None = None,
        factor_expected_returns: torch.Tensor | None = None,
        execution_cost: float | torch.Tensor | None = None,
    ) -> PerStockInstantForecastOutput | None:
        """Return `None` with `0-ULP` zero-touch when `enabled=False`, else full forecast."""
        if not self.enabled:
            return None
        return self.forward(
            hidden,
            valid_mask=valid_mask,
            factor_exposures=factor_exposures,
            factor_expected_returns=factor_expected_returns,
            execution_cost=execution_cost,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        factor_exposures: torch.Tensor | None = None,
        factor_expected_returns: torch.Tensor | None = None,
        execution_cost: float | torch.Tensor | None = None,
    ) -> PerStockInstantForecastOutput:
        """Compute exact FP64-internal multi-horizon per-stock/per-instant forecast (`0` syncs)."""
        _check_allowed_float(hidden, "hidden")
        _check_allowed_float(self.idio_alpha_head.weight, "self.idio_alpha_head.weight")
        if self.trunk_fc is not None:
            _check_allowed_float(self.trunk_fc.weight, "self.trunk_fc.weight")
        if isinstance(self.trunk_norm, nn.LayerNorm) and self.trunk_norm.weight is not None:
            _check_allowed_float(self.trunk_norm.weight, "self.trunk_norm.weight")
        if hidden.ndim < 1 or hidden.shape[-1] != self.in_dim:
            raise ValueError(
                f"hidden must have shape [..., {self.in_dim}], got {tuple(hidden.shape)}"
            )

        lead = hidden.shape[:-1]
        param_dtype = self.idio_alpha_head.weight.dtype
        x_in = hidden if hidden.dtype == param_dtype else hidden.to(param_dtype)

        # Build effective finite + valid_mask BEFORE LayerNorm/Linear (0 syncs, 0*NaN-immune
        # even if caller omits valid_mask in forward and applies it only in the loss!).
        fin_x = torch.isfinite(x_in).all(dim=-1)
        if valid_mask is not None:
            vm_lead = _expand_mask(valid_mask, len(lead), lead).expand(lead)
            eff_valid = vm_lead & fin_x
        else:
            eff_valid = fin_x

        if factor_exposures is not None:
            _check_allowed_float(factor_exposures, "factor_exposures")
            if factor_exposures.shape != (*lead, 2):
                raise ValueError(
                    f"factor_exposures must have shape {(*lead, 2)}, "
                    f"got {tuple(factor_exposures.shape)}"
                )
            eff_valid = eff_valid & torch.isfinite(factor_exposures).all(dim=-1)

        if factor_expected_returns is not None:
            _check_allowed_float(factor_expected_returns, "factor_expected_returns")
            if factor_expected_returns.shape != (*lead, 2, self.num_horizons):
                raise ValueError(
                    f"factor_expected_returns must have shape {(*lead, 2, self.num_horizons)}, "
                    f"got {tuple(factor_expected_returns.shape)}"
                )
            eff_valid = eff_valid & torch.isfinite(factor_expected_returns).all(dim=(-2, -1))

        # Double-where input sanitization BEFORE LayerNorm / Linear eliminates 0*NaN poison
        m_in = _expand_mask(eff_valid, x_in.ndim, x_in.shape)
        x_in = torch.where(m_in, x_in, torch.zeros_like(x_in))

        with torch.autocast(device_type=x_in.device.type, enabled=False):
            z = self.trunk_norm(x_in)
            if self.trunk_fc is not None:
                z = F.silu(self.trunk_fc(z))
            m_z = _expand_mask(eff_valid, z.ndim, z.shape)
            z = torch.where(m_z, z, torch.zeros_like(z))

            fp_logits = self.first_passage_head.forward_logits(z, valid_mask=eff_valid)
            raw_beta = self.factor_beta_head(z)
            raw_fmove = self.factor_move_head(z)
            raw_idio = self.idio_alpha_head(z)
            raw_ens_mean = self.ensemble_mean_head(z)
            raw_ens_var = self.ensemble_var_head(z)
            raw_exc = self.excursion_head(z)
            raw_evt = self.event_head(z)
            raw_hl = self.half_life_head(z)

        # ---- All probabilistic, factor, variance, and decision math in strict FP64 ----
        base_fp = FirstPassageDistribution.from_logits(fp_logits, valid_mask=eff_valid)
        idx = self._horizon_step_idx  # [H]

        h_surv = torch.index_select(base_fp.survival_after, dim=-1, index=idx)
        h_up = torch.index_select(base_fp.cum_p_up, dim=-1, index=idx)
        h_dn = torch.index_select(base_fp.cum_p_down, dim=-1, index=idx)
        h_hit = torch.index_select(base_fp.cum_p_hit, dim=-1, index=idx)
        h_3way = torch.stack((h_surv, h_up, h_dn), dim=-1)

        # 2) Causal linear-factor decomposition: total = beta_m * f_m + beta_s * f_s + idio
        if factor_exposures is not None:
            betas_64 = factor_exposures.to(torch.float64)
        else:
            betas_64 = raw_beta.to(torch.float64)
        betas_64 = torch.where(
            _expand_mask(eff_valid, betas_64.ndim, betas_64.shape),
            betas_64,
            torch.zeros_like(betas_64),
        )

        if factor_expected_returns is not None:
            fmoves_64 = factor_expected_returns.to(torch.float64)
        else:
            fmoves_64 = raw_fmove.to(torch.float64).view(*lead, 2, self.num_horizons) * 1e-2
        fmoves_64 = torch.where(
            _expand_mask(eff_valid, fmoves_64.ndim, fmoves_64.shape),
            fmoves_64,
            torch.zeros_like(fmoves_64),
        )

        beta_m = betas_64[..., 0]
        beta_s = betas_64[..., 1]
        mkt_comp = beta_m.unsqueeze(-1) * fmoves_64[..., 0, :]
        sec_comp = beta_s.unsqueeze(-1) * fmoves_64[..., 1, :]
        idio_comp = raw_idio.to(torch.float64) * 1e-2
        total_ret = mkt_comp + sec_comp + idio_comp

        m_h = _expand_mask(eff_valid, total_ret.ndim, total_ret.shape)
        mkt_comp = torch.where(m_h, mkt_comp, torch.zeros_like(mkt_comp))
        sec_comp = torch.where(m_h, sec_comp, torch.zeros_like(sec_comp))
        idio_comp = torch.where(m_h, idio_comp, torch.zeros_like(idio_comp))
        total_ret = torch.where(m_h, total_ret, torch.zeros_like(total_ret))

        denom_share = mkt_comp.abs() + sec_comp.abs() + idio_comp.abs() + 1e-12
        idio_share = torch.where(m_h, idio_comp.abs() / denom_share, torch.zeros_like(total_ret))

        factor_decomp = FactorDecompositionOutput(
            expected_total_return=total_ret,
            market_component=mkt_comp,
            sector_component=sec_comp,
            idiosyncratic_component=idio_comp,
            incremental_residual=idio_comp,
            idiosyncratic_share=idio_share,
            beta_market=beta_m,
            beta_sector=beta_s,
        )

        # 3) Exact Law-of-Total-Variance epistemic vs aleatoric separation
        ens_mean = (
            raw_ens_mean.to(torch.float64).view(*lead, self.n_ensemble, self.num_horizons) * 1e-2
        )
        ens_var = (
            F.softplus(raw_ens_var.to(torch.float64)).view(
                *lead, self.n_ensemble, self.num_horizons
            )
            * 1e-4
            + 1e-10
        )
        mean_ret = ens_mean.mean(dim=-2)
        aleat_var = ens_var.mean(dim=-2)
        centered = ens_mean - mean_ret.unsqueeze(-2)
        epist_var = (centered * centered).mean(dim=-2)
        tot_var = aleat_var + epist_var

        aleat_std = torch.sqrt(aleat_var)
        epist_std = torch.sqrt(epist_var + 1e-18)
        tot_std = torch.sqrt(tot_var)
        epist_frac = epist_var / tot_var.clamp_min(1e-18)

        uncertainty = UncertaintyDecompositionOutput(
            mean_return=mean_ret,
            aleatoric_variance=aleat_var,
            epistemic_variance=epist_var,
            total_variance=tot_var,
            aleatoric_uncertainty=aleat_std,
            epistemic_uncertainty=epist_std,
            total_uncertainty=tot_std,
            epistemic_fraction=epist_frac,
            member_means=ens_mean,
            member_variances=ens_var,
        )

        # 4) Monotone cumulative path excursions:
        #    - median (q50) >= 0 and q90 >= median (valid for ALL distributions, monotone in H)
        #    - expected (mean) >= 0 decoupled from q90 (on right-skewed tails, mean > q90 is valid!)
        #    Shift -4.6 gives softplus(-4.6) ~= 0.010 at init with unit gradient slope at scale.
        exc_64 = F.softplus(raw_exc.to(torch.float64) - 4.6).view(*lead, 6, self.num_horizons)
        mae_med = torch.where(
            m_h, torch.cumsum(exc_64[..., 0, :], dim=-1), torch.zeros_like(total_ret)
        )
        s_mae = torch.cumsum(exc_64[..., 1, :], dim=-1)
        s_mae_prev = F.pad(s_mae[..., :-1], (1, 0))
        mae_q90 = torch.where(
            m_h,
            s_mae + torch.cummax(mae_med - s_mae_prev, dim=-1).values,
            torch.zeros_like(total_ret),
        )
        mae_exp = torch.where(
            m_h, torch.cumsum(exc_64[..., 2, :], dim=-1), torch.zeros_like(total_ret)
        )
        mfe_med = torch.where(
            m_h, torch.cumsum(exc_64[..., 3, :], dim=-1), torch.zeros_like(total_ret)
        )
        s_mfe = torch.cumsum(exc_64[..., 4, :], dim=-1)
        s_mfe_prev = F.pad(s_mfe[..., :-1], (1, 0))
        mfe_q90 = torch.where(
            m_h,
            s_mfe + torch.cummax(mfe_med - s_mfe_prev, dim=-1).values,
            torch.zeros_like(total_ret),
        )
        mfe_exp = torch.where(
            m_h, torch.cumsum(exc_64[..., 5, :], dim=-1), torch.zeros_like(total_ret)
        )

        # 5) Structural event probabilities in (0, 1)
        evt_p = torch.sigmoid(raw_evt.to(torch.float64)).view(*lead, 4, self.num_horizons)
        events = StructuralEventProbs(
            prob_reversal=evt_p[..., 0, :],
            prob_continuation=evt_p[..., 1, :],
            prob_false_breakout=evt_p[..., 2, :],
            prob_extreme_vol=evt_p[..., 3, :],
        )

        # 6) Explicit decision economics: (ev_act_now, ev_wait, ev_abstain) + signal half-life
        half_life = F.softplus(raw_hl.to(torch.float64).squeeze(-1)) + 0.25  # > 0 steps
        decay_1step = torch.exp(-math.log(2.0) / half_life)  # in (0, 1)

        if execution_cost is None:
            exec_cost = torch.full_like(total_ret, self.default_exec_cost)
            ec_valid = torch.ones_like(total_ret, dtype=torch.bool)
        elif isinstance(execution_cost, (int, float)):
            ec_scalar = _coerce_nonneg_scalar_exec_cost(execution_cost)
            exec_cost = torch.full_like(total_ret, ec_scalar)
            ec_valid = torch.ones_like(total_ret, dtype=torch.bool)
        else:
            _check_allowed_float(execution_cost, "execution_cost")
            ec64 = execution_cost.to(torch.float64)
            if ec64.ndim == total_ret.ndim - 1:
                ec64 = ec64.unsqueeze(-1).expand_as(total_ret)
            elif ec64.shape != total_ret.shape:
                ec64 = ec64.expand_as(total_ret)
            ec_valid = torch.isfinite(ec64) & (ec64 >= 0.0)
            exec_cost = torch.where(ec_valid, ec64, torch.zeros_like(ec64))

        action_valid = m_h & ec_valid

        # Unified signed expected PnL consistent with evaluator's executed_action = (p_up - p_dn):
        # E[a * R] = (h_up - h_dn) * total_ret. On left-skew crash stocks where (h_up > h_dn)
        # but total_ret < 0, signed_edge < 0 -> edge_mag = 0 (NEVER flips loss into fake gain!).
        # When signed_pos == 0, `has_dir` masks act/wait to -inf so 0==0 ties strictly ABSTAIN.
        signed_pos = h_up - h_dn
        signed_edge = signed_pos * total_ret
        edge_mag = F.relu(signed_edge)
        has_dir = signed_pos.abs() > 0.0
        ev_abstain = torch.zeros_like(edge_mag)
        ev_act_now_raw = edge_mag - exec_cost - self.risk_aversion * tot_std

        # Waiting decays expected alpha by 2^(-1/half_life), reduces execution/epistemic drag
        # by wait_cost_discount & wait_epistemic_relief, while exposing residual aleatoric risk.
        wait_var = aleat_var + ((1.0 - self.wait_epistemic_relief) ** 2) * epist_var
        wait_std = torch.sqrt(wait_var)
        ev_wait_raw = (
            decay_1step.unsqueeze(-1) * edge_mag
            - self.wait_cost_discount * exec_cost
            - self.risk_aversion * wait_std
        )

        # Fail-closed action selection: non-finite, invalid, or zero-position rows strictly ABSTAIN.
        neg_inf = torch.full_like(ev_abstain, float("-inf"))
        act_score = torch.where(
            action_valid & has_dir & torch.isfinite(ev_act_now_raw), ev_act_now_raw, neg_inf
        )
        wait_score = torch.where(
            action_valid & has_dir & torch.isfinite(ev_wait_raw), ev_wait_raw, neg_inf
        )
        ev_stack = torch.stack((ev_abstain, act_score, wait_score), dim=-1)  # [..., H, 3]
        rec_action = torch.where(
            action_valid,
            torch.argmax(ev_stack, dim=-1),
            torch.zeros(total_ret.shape, dtype=torch.int64, device=total_ret.device),
        )
        ev_act_now = torch.where(action_valid, ev_act_now_raw, torch.zeros_like(ev_act_now_raw))
        ev_wait = torch.where(action_valid, ev_wait_raw, torch.zeros_like(ev_wait_raw))
        exec_cost = torch.where(action_valid, exec_cost, torch.zeros_like(exec_cost))
        ev_adv = torch.where(
            action_valid,
            torch.maximum(ev_act_now, ev_wait) - ev_abstain,
            torch.zeros_like(ev_abstain),
        )

        decision_econ = DecisionEconomicsOutput(
            ev_act_now=ev_act_now,
            ev_wait=ev_wait,
            ev_abstain=ev_abstain,
            recommended_action=rec_action,
            signal_half_life_steps=half_life,
            one_step_decay_factor=decay_1step,
            expected_exec_cost=exec_cost,
            ev_advantage_over_abstain=ev_adv,
        )

        return PerStockInstantForecastOutput(
            family_id=self.family_id,
            horizon_plan=self.horizon_plan,
            base_first_passage=base_fp,
            horizon_survival=h_surv,
            horizon_cum_p_up=h_up,
            horizon_cum_p_down=h_dn,
            horizon_cum_p_hit=h_hit,
            horizon_probs_3way=h_3way,
            factor_decomp=factor_decomp,
            uncertainty=uncertainty,
            adverse_excursion_expected=mae_exp,
            adverse_excursion_median=mae_med,
            adverse_excursion_upper_q90=mae_q90,
            favorable_excursion_expected=mfe_exp,
            favorable_excursion_median=mfe_med,
            favorable_excursion_upper_q90=mfe_q90,
            structural_events=events,
            decision_economics=decision_econ,
        )


def per_stock_instant_forecast_loss(
    out: PerStockInstantForecastOutput,
    *,
    fp_outcome: torch.Tensor,
    fp_hit_step: torch.Tensor,
    realized_returns: torch.Tensor,
    realized_mae: torch.Tensor,
    realized_mfe: torch.Tensor,
    realized_events: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    w_fp: float = 1.0,
    w_return: float = 10.0,
    w_uncertainty: float = 0.25,
    w_excursion: float = 10.0,
    w_events: float = 0.25,
) -> torch.Tensor:
    """Strictly proper joint FP64 training loss (`CUDAGraph`-safe, `0*NaN`-immune)."""
    lead = out.base_first_passage.batch_shape
    h_cnt = out.horizon_survival.shape[-1]

    if realized_returns.shape != (*lead, h_cnt):
        raise ValueError(
            f"realized_returns shape {tuple(realized_returns.shape)} != {(*lead, h_cnt)}"
        )
    if realized_mae.shape != (*lead, h_cnt) or realized_mfe.shape != (*lead, h_cnt):
        raise ValueError("realized_mae and realized_mfe must match realized_returns shape")

    # 1) Exact censored first-passage negative log-likelihood
    loss_fp = first_passage_censored_nll(
        out.base_first_passage, fp_outcome, fp_hit_step, valid_mask=valid_mask, reduction="mean"
    )

    y_ret = realized_returns.to(torch.float64)
    y_mae = realized_mae.to(torch.float64)
    y_mfe = realized_mfe.to(torch.float64)

    if valid_mask is not None:
        m_h = _expand_mask(valid_mask, y_ret.ndim, y_ret.shape)
        y_ret = torch.where(m_h, y_ret, torch.zeros_like(y_ret))
        y_mae = torch.where(m_h, y_mae, torch.zeros_like(y_mae))
        y_mfe = torch.where(m_h, y_mfe, torch.zeros_like(y_mfe))
        denom_h = m_h.to(torch.float64).expand_as(y_ret).sum().clamp_min(1.0)
    else:
        m_h = torch.ones_like(y_ret, dtype=torch.bool)
        denom_h: float | torch.Tensor = max(1.0, float(y_ret.numel()))

    # 2) Factor-decomposed return MSE (pre-sanitized double-where eliminates 0*NaN VJP poison)
    pred_ret = torch.where(m_h, out.factor_decomp.expected_total_return, torch.zeros_like(y_ret))
    ret_sq = (pred_ret - y_ret) ** 2
    loss_ret = torch.where(m_h, ret_sq, torch.zeros_like(ret_sq)).sum() / denom_h

    # 3) Proper Gaussian NLL per ensemble member (preserves genuine epistemic disagreement!)
    y_ens = y_ret.unsqueeze(-2)  # [..., 1, H]
    m_ens = m_h.unsqueeze(-2)
    pred_ens_mean = torch.where(
        m_ens, out.uncertainty.member_means, torch.zeros_like(out.uncertainty.member_means)
    )
    pred_ens_var = torch.where(
        m_ens, out.uncertainty.member_variances, torch.ones_like(out.uncertainty.member_variances)
    ).clamp_min(1e-10)
    ens_err_sq = (pred_ens_mean - y_ens) ** 2
    ens_nll = 0.5 * (torch.log(pred_ens_var) + ens_err_sq / pred_ens_var)
    loss_unc = torch.where(m_ens, ens_nll, torch.zeros_like(ens_nll)).sum() / (
        denom_h * float(out.uncertainty.member_means.shape[-2])
    )

    # 4) Strictly proper excursion elicitation:
    #    - expected (mean): squared error (strictly mean-consistent!)
    #    - median (q50): L1 absolute error (strictly median-consistent!)
    #    - upper_q90: 90th-percentile pinball loss (strictly q90-consistent!)
    def _pinball_q90(pred_q: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = target - pred_q
        return torch.maximum(0.90 * diff, (0.90 - 1.0) * diff)

    pred_mae_e = torch.where(m_h, out.adverse_excursion_expected, torch.zeros_like(y_mae))
    pred_mfe_e = torch.where(m_h, out.favorable_excursion_expected, torch.zeros_like(y_mfe))
    pred_mae_m = torch.where(m_h, out.adverse_excursion_median, torch.zeros_like(y_mae))
    pred_mfe_m = torch.where(m_h, out.favorable_excursion_median, torch.zeros_like(y_mfe))
    pred_mae_q = torch.where(m_h, out.adverse_excursion_upper_q90, torch.zeros_like(y_mae))
    pred_mfe_q = torch.where(m_h, out.favorable_excursion_upper_q90, torch.zeros_like(y_mfe))
    exc_elem = (
        (pred_mae_e - y_mae) ** 2
        + (pred_mfe_e - y_mfe) ** 2
        + (pred_mae_m - y_mae).abs()
        + (pred_mfe_m - y_mfe).abs()
        + _pinball_q90(pred_mae_q, y_mae)
        + _pinball_q90(pred_mfe_q, y_mfe)
    )
    loss_exc = torch.where(m_h, exc_elem, torch.zeros_like(exc_elem)).sum() / denom_h

    # 5) Optional structural event binary cross-entropy
    if realized_events is not None:
        if realized_events.shape != (*lead, 4, h_cnt):
            raise ValueError(
                f"realized_events shape {tuple(realized_events.shape)} != {(*lead, 4, h_cnt)}"
            )
        y_evt = realized_events.to(torch.float64)
        m_evt = m_h.unsqueeze(-2).expand_as(y_evt)
        y_evt = torch.where(m_evt, y_evt, torch.zeros_like(y_evt))
        p_evt_raw = torch.stack(
            (
                out.structural_events.prob_reversal,
                out.structural_events.prob_continuation,
                out.structural_events.prob_false_breakout,
                out.structural_events.prob_extreme_vol,
            ),
            dim=-2,
        )
        p_evt = torch.where(m_evt, p_evt_raw, torch.full_like(p_evt_raw, 0.5)).clamp(
            1e-12, 1.0 - 1e-12
        )
        bce = -(y_evt * torch.log(p_evt) + (1.0 - y_evt) * torch.log(1.0 - p_evt))
        loss_evt = torch.where(m_evt, bce, torch.zeros_like(bce)).sum() / (denom_h * 4.0)
    else:
        loss_evt = torch.zeros_like(loss_fp)

    return (
        float(w_fp) * loss_fp
        + float(w_return) * loss_ret
        + float(w_uncertainty) * loss_unc
        + float(w_excursion) * loss_exc
        + float(w_events) * loss_evt
    )


# ---------------------------------------------------------------------------
# Multi-Horizon Temporal Coherence Auditor (§02-§03)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultiHorizonCoherenceAudit:
    """Comprehensive temporal-coherence audit across nested canonical horizons."""

    passed: bool
    horizon_codes: tuple[str, ...]
    max_mass_conservation_err: float
    max_survival_monotonicity_violation: float
    max_cum_up_monotonicity_violation: float
    max_cum_down_monotonicity_violation: float
    max_cum_hit_monotonicity_violation: float
    max_mae_monotonicity_violation: float
    max_mfe_monotonicity_violation: float
    n_survival_violations: int
    n_mass_violations: int
    illegal_quantile_sum_flagged: bool
    illegal_sqrt_h_quantile_flagged: bool
    illegal_variance_sum_flagged: bool
    flags: tuple[str, ...]
    diagnostic_warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "horizon_codes": list(self.horizon_codes),
            "max_mass_conservation_err": float(self.max_mass_conservation_err),
            "max_survival_monotonicity_violation": float(self.max_survival_monotonicity_violation),
            "max_cum_up_monotonicity_violation": float(self.max_cum_up_monotonicity_violation),
            "max_cum_down_monotonicity_violation": float(self.max_cum_down_monotonicity_violation),
            "max_cum_hit_monotonicity_violation": float(self.max_cum_hit_monotonicity_violation),
            "max_mae_monotonicity_violation": float(self.max_mae_monotonicity_violation),
            "max_mfe_monotonicity_violation": float(self.max_mfe_monotonicity_violation),
            "n_survival_violations": int(self.n_survival_violations),
            "n_mass_violations": int(self.n_mass_violations),
            "illegal_quantile_sum_flagged": bool(self.illegal_quantile_sum_flagged),
            "illegal_sqrt_h_quantile_flagged": bool(self.illegal_sqrt_h_quantile_flagged),
            "illegal_variance_sum_flagged": bool(self.illegal_variance_sum_flagged),
            "flags": list(self.flags),
            "diagnostic_warnings": list(self.diagnostic_warnings),
        }


def _to_np64(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)


def audit_multihorizon_coherence(
    horizons: Sequence[str | CanonicalHorizonSpec],
    *,
    survival_probs: torch.Tensor | np.ndarray,
    cum_p_up: torch.Tensor | np.ndarray,
    cum_p_down: torch.Tensor | np.ndarray,
    mae_bounds: torch.Tensor | np.ndarray | None = None,
    mfe_bounds: torch.Tensor | np.ndarray | None = None,
    quantiles: torch.Tensor | np.ndarray | None = None,
    variances: torch.Tensor | np.ndarray | None = None,
    empirical_lag1_autocorr: float | None = None,
    tol: float = 1e-12,
    fabrication_rtol: float = 1e-4,
) -> MultiHorizonCoherenceAudit:
    """Audit temporal coherence across nested horizons and flag illegal scaling/sum shortcuts.

    Checks:
      1. Canonical horizon registry validation (`O20 != O2O`) & strictly increasing spans.
      2. Exact probability conservation: `|cum_p_up + cum_p_down + survival - 1| <= tol`.
      3. Nested survival monotonicity: `survival[..., m+1] <= survival[..., m] + tol`.
      4. Nested cumulative hit monotonicity: `cum_p_{up,down,hit}[..., m+1] >= cum_p[m] - tol`.
      5. Optional MAE / MFE path-extrema monotonicity across horizons.
      6. Illegal quantile-sum (`Q(h) == (h/h_0) * Q(h_0)`) and illegal `sqrt(h)` quantile
         fabrication (`Q(h) == sqrt(h/h_0) * Q(h_0)`) detection.
      7. Covariance-ignoring variance-sum detection (`Var(h) == (h/h_0) * Var(h_0)` across all
         rows, especially when `empirical_lag1_autocorr` is non-zero or exact IID ratio holds).
    """
    plan = build_nested_horizon_plan(horizons)
    h_cnt = len(plan.codes)

    surv = _to_np64(survival_probs)
    cup = _to_np64(cum_p_up)
    cdn = _to_np64(cum_p_down)
    if (
        surv.ndim < 1
        or surv.shape[-1] != h_cnt
        or cup.shape != surv.shape
        or cdn.shape != surv.shape
    ):
        raise ValueError(
            f"expected survival/cum_p_up/cum_p_down shape [..., {h_cnt}], "
            f"got {surv.shape}, {cup.shape}, {cdn.shape}"
        )
    if surv.size == 0:
        raise ValueError("audit_multihorizon_coherence requires non-empty input arrays")
    if empirical_lag1_autocorr is not None and not math.isfinite(float(empirical_lag1_autocorr)):
        raise ValueError(f"empirical_lag1_autocorr must be finite, got {empirical_lag1_autocorr!r}")

    def _finite_max(arr: np.ndarray) -> float:
        fin = arr[np.isfinite(arr)]
        return float(np.max(fin)) if fin.size > 0 else 0.0

    chit = cup + cdn
    flags: list[str] = []

    probs_finite = bool(
        np.all(np.isfinite(surv)) and np.all(np.isfinite(cup)) and np.all(np.isfinite(cdn))
    )
    if not probs_finite:
        flags.append("NON_FINITE_PROBABILITIES")

    if (
        np.any(surv[np.isfinite(surv)] < -tol)
        or np.any(cup[np.isfinite(cup)] < -tol)
        or np.any(cdn[np.isfinite(cdn)] < -tol)
    ):
        flags.append("NEGATIVE_PROBABILITY")

    mass_err = np.abs(cup + cdn + surv - 1.0)
    max_mass_err = _finite_max(mass_err)
    n_mass_viol = int(np.sum((~np.isfinite(mass_err)) | (mass_err > tol)))
    if n_mass_viol > 0:
        flags.append("MASS_CONSERVATION_VIOLATION")

    if h_cnt > 1:
        surv_inc = np.diff(surv, axis=-1)
        max_surv_viol = _finite_max(np.maximum(surv_inc, 0.0))
        n_surv_viol = int(np.sum((~np.isfinite(surv_inc)) | (surv_inc > tol)))

        up_dec = -np.diff(cup, axis=-1)
        dn_dec = -np.diff(cdn, axis=-1)
        hit_dec = -np.diff(chit, axis=-1)
        max_up_viol = _finite_max(np.maximum(up_dec, 0.0))
        max_dn_viol = _finite_max(np.maximum(dn_dec, 0.0))
        max_hit_viol = _finite_max(np.maximum(hit_dec, 0.0))
        if n_surv_viol > 0:
            flags.append("SURVIVAL_MONOTONICITY_VIOLATION")
        if max_up_viol > tol or not np.all(np.isfinite(up_dec)):
            flags.append("CUM_UP_MONOTONICITY_VIOLATION")
        if max_dn_viol > tol or not np.all(np.isfinite(dn_dec)):
            flags.append("CUM_DOWN_MONOTONICITY_VIOLATION")
        if max_hit_viol > tol or not np.all(np.isfinite(hit_dec)):
            flags.append("CUM_HIT_MONOTONICITY_VIOLATION")
    else:
        max_surv_viol = max_up_viol = max_dn_viol = max_hit_viol = 0.0
        n_surv_viol = 0

    max_mae_viol = 0.0
    if mae_bounds is not None:
        mae = _to_np64(mae_bounds)
        if mae.ndim < 1 or mae.shape[-1] != h_cnt:
            raise ValueError(f"mae_bounds last dim must be {h_cnt}, got {mae.shape}")
        if mae.size == 0:
            raise ValueError("mae_bounds must be non-empty")
        if not np.all(np.isfinite(mae)):
            flags.append("NON_FINITE_MAE_BOUNDS")
        if np.any(mae[np.isfinite(mae)] < -tol):
            flags.append("NEGATIVE_MAE_BOUNDS")
        if h_cnt > 1:
            max_mae_viol = _finite_max(np.maximum(-np.diff(mae, axis=-1), 0.0))
            if max_mae_viol > tol:
                flags.append("MAE_MONOTONICITY_VIOLATION")

    max_mfe_viol = 0.0
    if mfe_bounds is not None:
        mfe = _to_np64(mfe_bounds)
        if mfe.ndim < 1 or mfe.shape[-1] != h_cnt:
            raise ValueError(f"mfe_bounds last dim must be {h_cnt}, got {mfe.shape}")
        if mfe.size == 0:
            raise ValueError("mfe_bounds must be non-empty")
        if not np.all(np.isfinite(mfe)):
            flags.append("NON_FINITE_MFE_BOUNDS")
        if np.any(mfe[np.isfinite(mfe)] < -tol):
            flags.append("NEGATIVE_MFE_BOUNDS")
        if h_cnt > 1:
            max_mfe_viol = _finite_max(np.maximum(-np.diff(mfe, axis=-1), 0.0))
            if max_mfe_viol > tol:
                flags.append("MFE_MONOTONICITY_VIOLATION")

    # Detect illegal quantile-sum (Q(h) = k * Q(h_0)) and illegal sqrt(h) fabrication
    # Note (Codex #4): exact zero-autocorrelation i.i.d. Gaussian increments legitimately scale
    # quantiles as sqrt(h) and variance as h -> gate hard failure on `autocorr_nonzero` and record
    # non-fatal diagnostic trace when `empirical_lag1_autocorr` is explicitly proven ~= 0!
    autocorr_nonzero = (
        empirical_lag1_autocorr is None
        or not math.isfinite(float(empirical_lag1_autocorr))
        or abs(float(empirical_lag1_autocorr)) > 1e-3
    )
    diagnostic_warnings: list[str] = []
    illegal_q_sum = False
    illegal_q_sqrt = False
    if quantiles is not None:
        q = _to_np64(quantiles)
        if q.ndim < 2 or q.shape[-2] != h_cnt:
            raise ValueError(f"quantiles must have shape [..., {h_cnt}, Q], got {q.shape}")
        if q.size == 0:
            raise ValueError("quantiles must be non-empty")
        if not np.all(np.isfinite(q)):
            flags.append("NON_FINITE_QUANTILES")
        elif h_cnt > 1:
            mins = np.array([_horizon_comparable_minutes(s) for s in plan.specs], dtype=np.float64)
            ratios = mins / mins[0]
            sqrt_ratios = np.sqrt(ratios)
            q0 = q[..., :1, :]
            q_scale = float(np.max(np.abs(q)))
            if q_scale > 1e-10:
                linear_pred = q0 * ratios.reshape((1,) * (q.ndim - 2) + (h_cnt, 1))
                if float(np.max(np.abs(q - linear_pred))) / q_scale <= fabrication_rtol:
                    illegal_q_sum = True
                    flags.append("ILLEGAL_QUANTILE_SUM_ASSUMPTION")
                sqrt_pred = q0 * sqrt_ratios.reshape((1,) * (q.ndim - 2) + (h_cnt, 1))
                if float(np.max(np.abs(q - sqrt_pred))) / q_scale <= fabrication_rtol:
                    if autocorr_nonzero:
                        illegal_q_sqrt = True
                        flags.append("ILLEGAL_SQRT_H_QUANTILE_FABRICATION")
                    else:
                        diagnostic_warnings.append("DIAGNOSTIC_SQRT_H_IID_ORACLE_SHAPE")

    # Detect covariance-ignoring IID variance-sum: Var(h_m) == (h_m / h_0) * Var(h_0)
    illegal_var_sum = False
    if variances is not None:
        v = _to_np64(variances)
        if v.ndim < 1 or v.shape[-1] != h_cnt:
            raise ValueError(f"variances last dim must be {h_cnt}, got {v.shape}")
        if v.size == 0:
            raise ValueError("variances must be non-empty")
        if not np.all(np.isfinite(v)):
            flags.append("NON_FINITE_VARIANCES")
        else:
            if np.any(v < -tol):
                flags.append("NEGATIVE_VARIANCE")
            if h_cnt > 1:
                v_raw_max = float(np.max(np.abs(v)))
                if v_raw_max > 1e-12:
                    mins = np.array(
                        [_horizon_comparable_minutes(s) for s in plan.specs], dtype=np.float64
                    )
                    ratios = mins / mins[0]
                    v0 = v[..., :1]
                    iid_pred = v0 * ratios.reshape((1,) * (v.ndim - 1) + (h_cnt,))
                    rel_iid_err = float(np.max(np.abs(v - iid_pred))) / v_raw_max
                    if rel_iid_err <= fabrication_rtol:
                        if autocorr_nonzero:
                            illegal_var_sum = True
                            flags.append("ILLEGAL_COVARIANCE_IGNORING_VARIANCE_SUM")
                        else:
                            diagnostic_warnings.append("DIAGNOSTIC_LINEAR_H_IID_VARIANCE_SHAPE")

    return MultiHorizonCoherenceAudit(
        passed=(len(flags) == 0),
        horizon_codes=plan.codes,
        max_mass_conservation_err=max_mass_err,
        max_survival_monotonicity_violation=max_surv_viol,
        max_cum_up_monotonicity_violation=max_up_viol,
        max_cum_down_monotonicity_violation=max_dn_viol,
        max_cum_hit_monotonicity_violation=max_hit_viol,
        max_mae_monotonicity_violation=max_mae_viol,
        max_mfe_monotonicity_violation=max_mfe_viol,
        n_survival_violations=n_surv_viol,
        n_mass_violations=n_mass_viol,
        illegal_quantile_sum_flagged=illegal_q_sum,
        illegal_sqrt_h_quantile_flagged=illegal_q_sqrt,
        illegal_variance_sum_flagged=illegal_var_sum,
        flags=tuple(flags),
        diagnostic_warnings=tuple(diagnostic_warnings),
    )


# ---------------------------------------------------------------------------
# §16 Complementary Per-Stock / Per-Instant Metrics (ZERO Undefined -> 0.0!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricValue:
    """Explicitly nullable metric wrapper — NEVER replaces undefined metrics with `0.0`."""

    value: float | None
    defined: bool
    n_samples: int
    reason: str | None = None

    @classmethod
    def ok(cls, val: float, n_samples: int) -> MetricValue:
        if not math.isfinite(val):
            return cls(
                value=None, defined=False, n_samples=int(n_samples), reason="non_finite_result"
            )
        return cls(value=float(val), defined=True, n_samples=int(n_samples), reason=None)

    @classmethod
    def undef(cls, reason: str, n_samples: int = 0) -> MetricValue:
        return cls(value=None, defined=False, n_samples=int(n_samples), reason=str(reason))

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "defined": bool(self.defined),
            "n_samples": int(self.n_samples),
            "reason": self.reason,
        }


def _compute_signal_decay_stats(signal_1d: np.ndarray, active_1d: np.ndarray) -> dict[str, Any]:
    """Compute consecutive signal duration, lag-1 autocorrelation, and empirical half-life."""
    s = np.asarray(signal_1d, dtype=np.float64)
    act = np.asarray(active_1d, dtype=bool)
    n = s.size

    # Mean consecutive active-signal run length (bars)
    runs: list[int] = []
    cur = 0
    for flag in act:
        if flag:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)

    if len(runs) == 0:
        dur_mv = MetricValue.undef("no_active_signal_runs", n_samples=0)
    else:
        dur_mv = MetricValue.ok(float(np.mean(runs)), n_samples=len(runs))

    # Lag-1 autocorrelation & empirical half-life = -ln(2) / ln(rho_1)
    if n < 3:
        rho_mv = MetricValue.undef("insufficient_series_length_lt_3", n_samples=n)
        hl_mv = MetricValue.undef("insufficient_series_length_lt_3", n_samples=n)
    else:
        x0 = s[:-1] - np.mean(s[:-1])
        x1 = s[1:] - np.mean(s[1:])
        denom = float(np.sqrt(np.sum(x0 * x0) * np.sum(x1 * x1)))
        if denom <= 1e-15:
            rho_mv = MetricValue.undef("constant_signal_zero_variance", n_samples=n - 1)
            hl_mv = MetricValue.undef("constant_signal_zero_variance", n_samples=n - 1)
        else:
            rho1 = float(np.sum(x0 * x1) / denom)
            rho_mv = MetricValue.ok(rho1, n_samples=n - 1)
            if rho1 <= 0.0:
                hl_mv = MetricValue.undef("non_positive_lag1_autocorr", n_samples=n - 1)
            elif rho1 >= 1.0 - 1e-12:
                hl_mv = MetricValue.undef("unit_root_lag1_autocorr_ge_1", n_samples=n - 1)
            else:
                hl_mv = MetricValue.ok(float(-math.log(2.0) / math.log(rho1)), n_samples=n - 1)

    return {
        "signal_duration_bars": dur_mv.as_dict(),
        "signal_autocorr_lag1": rho_mv.as_dict(),
        "empirical_signal_half_life_bars": hl_mv.as_dict(),
    }


def compute_per_stock_instant_metrics(
    *,
    symbols: Sequence[str] | np.ndarray,
    timestamps_ns: np.ndarray,
    probs_3way: np.ndarray,
    predicted_hit_time_steps: np.ndarray,
    predicted_mae_expected: np.ndarray,
    predicted_mae_q90: np.ndarray,
    predicted_mfe_expected: np.ndarray,
    predicted_mfe_q90: np.ndarray,
    ev_act_now: np.ndarray,
    recommended_action: np.ndarray,
    realized_outcome: np.ndarray,
    realized_hit_step: np.ndarray,
    realized_mae: np.ndarray,
    realized_mfe: np.ndarray,
    realized_terminal_return: np.ndarray,
    barrier_up_log: float | np.ndarray,
    barrier_down_log: float | np.ndarray,
    regime_labels: Sequence[str] | np.ndarray | None = None,
    execution_cost: float = 0.0002,
    alert_prob_threshold: float = 0.50,
    observed_hours_per_symbol: float | None = None,
    num_steps: int = 4,
) -> dict[str, Any]:
    """Compute all §16 complementary per-stock / per-instant metrics (additive to 45 canonical).

    Strict anti-fabrication contract:
      - NEVER fills undefined metrics with `0.0` — emits explicit `MetricValue(value=None,
        defined=False, reason=...)`.
      - Preserves partial-identification `[lower, upper]` bounds whenever OHLC
        `AMBIGUOUS_BOTH_TOUCHED` bars exist!
    """
    sym_arr = np.asarray(symbols, dtype=object)
    ts = np.asarray(timestamps_ns, dtype=np.int64)
    p3 = np.asarray(probs_3way, dtype=np.float64)
    pred_tau = np.asarray(predicted_hit_time_steps, dtype=np.float64)
    p_mae_e = np.asarray(predicted_mae_expected, dtype=np.float64)
    p_mae_q = np.asarray(predicted_mae_q90, dtype=np.float64)
    p_mfe_e = np.asarray(predicted_mfe_expected, dtype=np.float64)
    p_mfe_q = np.asarray(predicted_mfe_q90, dtype=np.float64)
    ev_act = np.asarray(ev_act_now, dtype=np.float64)
    rec_act = np.asarray(recommended_action, dtype=np.int64)
    out = np.asarray(realized_outcome, dtype=np.int64)
    hs = np.asarray(realized_hit_step, dtype=np.int64)
    r_mae = np.asarray(realized_mae, dtype=np.float64)
    r_mfe = np.asarray(realized_mfe, dtype=np.float64)
    r_term = np.asarray(realized_terminal_return, dtype=np.float64)

    n = int(out.size)
    if n == 0:
        return {
            "n_total": 0,
            "temporal_precision_bounds": MetricValue.undef("empty_sample").as_dict(),
            "time_to_event_mae_all_steps": MetricValue.undef("empty_sample").as_dict(),
            "time_to_event_rmse_all_steps": MetricValue.undef("empty_sample").as_dict(),
            "time_to_event_mae_hits_steps": MetricValue.undef("empty_sample").as_dict(),
            "mae_q90_calibration_coverage": MetricValue.undef("empty_sample").as_dict(),
            "mfe_q90_calibration_coverage": MetricValue.undef("empty_sample").as_dict(),
            "false_alerts_per_hour_bounds": MetricValue.undef("empty_sample").as_dict(),
            "signal_decay": _compute_signal_decay_stats(np.zeros(0), np.zeros(0, dtype=bool)),
            "abstention_quality": {
                "abstention_rate": MetricValue.undef("empty_sample").as_dict(),
                "acted_utility_bps_bounds": None,
                "abstained_counterfactual_utility_bps_bounds": None,
                "abstention_value_added_bps_bounds": None,
            },
            "post_execution_utility_bps_bounds": None,
            "regime_conditioned": {},
            "per_stock": {},
        }

    b_up = np.broadcast_to(np.asarray(barrier_up_log, dtype=np.float64), (n,))
    b_dn = np.broadcast_to(np.asarray(barrier_down_log, dtype=np.float64), (n,))

    # Alert definition: directional barrier probability >= alert_prob_threshold
    p_up = p3[:, 1]
    p_dn = p3[:, 2]
    alert_up = (p_up >= alert_prob_threshold) & (p_up >= p_dn)
    alert_dn = (p_dn >= alert_prob_threshold) & (p_dn > p_up)
    alert_any = alert_up | alert_dn

    is_surv = out == int(FirstPassageOutcome.SURVIVE)
    is_up = out == int(FirstPassageOutcome.UP_HIT)
    is_dn = out == int(FirstPassageOutcome.DOWN_HIT)
    is_amb = out == int(FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED)

    def _alert_precision_and_fa(mask: np.ndarray, obs_hours: float | None) -> dict[str, Any]:
        al = alert_any & mask
        n_al = int(np.sum(al))
        if n_al == 0:
            prec_info: dict[str, Any] = MetricValue.undef("no_alerts_fired", n_samples=0).as_dict()
            if obs_hours is None or obs_hours <= 0.0:
                fa_info: dict[str, Any] = MetricValue.undef(
                    "zero_observed_hours", n_samples=0
                ).as_dict()
            else:
                fa_info = {
                    "defined": True,
                    "lower": 0.0,
                    "upper": 0.0,
                    "n_alerts": 0,
                    "observed_hours": float(obs_hours),
                    "reason": None,
                }
            return {"precision": prec_info, "false_alerts_per_hour": fa_info}

        tp_certain = (alert_up & is_up & mask) | (alert_dn & is_dn & mask)
        tp_amb = al & is_amb
        n_tp_lo = int(np.sum(tp_certain))
        n_tp_hi = int(np.sum(tp_certain | tp_amb))
        prec_info = {
            "defined": True,
            "lower": float(n_tp_lo / n_al),
            "upper": float(n_tp_hi / n_al),
            "n_alerts": n_al,
            "n_ambiguous_alerts": int(np.sum(tp_amb)),
            "reason": None,
        }
        if obs_hours is None or obs_hours <= 0.0:
            fa_info = MetricValue.undef("zero_observed_hours", n_samples=n_al).as_dict()
        else:
            fa_lo = float((n_al - n_tp_hi) / obs_hours)
            fa_hi = float((n_al - n_tp_lo) / obs_hours)
            fa_info = {
                "defined": True,
                "lower": fa_lo,
                "upper": fa_hi,
                "n_alerts": n_al,
                "observed_hours": float(obs_hours),
                "reason": None,
            }
        return {"precision": prec_info, "false_alerts_per_hour": fa_info}

    def _finite_mean_mv(vals: np.ndarray, reason: str = "no_finite_samples") -> MetricValue:
        fin = np.isfinite(vals)
        cnt = int(np.sum(fin))
        if cnt == 0:
            return MetricValue.undef(reason, n_samples=0)
        return MetricValue.ok(float(np.mean(vals[fin])), cnt)

    def _finite_rmse_mv(vals: np.ndarray, reason: str = "no_finite_samples") -> MetricValue:
        fin = np.isfinite(vals)
        cnt = int(np.sum(fin))
        if cnt == 0:
            return MetricValue.undef(reason, n_samples=0)
        v = vals[fin]
        return MetricValue.ok(float(np.sqrt(np.mean(v * v))), cnt)

    def _finite_cov_mv(
        realized: np.ndarray,
        pred_q: np.ndarray,
        reason: str = "no_finite_samples",
    ) -> MetricValue:
        fin = np.isfinite(realized) & np.isfinite(pred_q)
        cnt = int(np.sum(fin))
        if cnt == 0:
            return MetricValue.undef(reason, n_samples=0)
        return MetricValue.ok(float(np.mean(realized[fin] <= pred_q[fin])), cnt)

    # Compute per-symbol observed hours FIRST so disjoint symbol time spans are summed
    # accurately instead of inflating by (global_max_ts - global_min_ts) * n_symbols!
    unique_syms = sorted({str(s) for s in sym_arr.tolist()})
    sym_orders: dict[str, np.ndarray] = {}
    sym_hours_map: dict[str, float | None] = {}
    valid_sym_hours: list[float] = []
    for sym in unique_syms:
        idx_s = np.flatnonzero(sym_arr == sym)
        order = idx_s[np.argsort(ts[idx_s], kind="mergesort")]
        sym_orders[sym] = order
        if observed_hours_per_symbol is not None:
            sh: float | None = float(observed_hours_per_symbol)
        else:
            sp_s = int(ts[order[-1]] - ts[order[0]]) if int(order.size) >= 2 else 0
            sh = float(sp_s) / 3_600_000_000_000.0 if sp_s > 0 else None
        sym_hours_map[sym] = sh
        if sh is not None and sh > 0.0:
            valid_sym_hours.append(sh)

    total_obs_hours: float | None = float(sum(valid_sym_hours)) if valid_sym_hours else None

    all_mask = np.ones(n, dtype=bool)
    global_alert = _alert_precision_and_fa(all_mask, total_obs_hours)

    # Time-to-event error (realized truncated passage step: hit_step + 1 if hit else num_steps + 1)
    # Note: AMBIGUOUS_BOTH_TOUCHED is 100% point-identified for hitting STEP (hit_step + 1)!
    real_tau = np.where(is_surv, float(num_steps + 1), hs.astype(np.float64) + 1.0)
    tau_err = pred_tau - real_tau
    tte_mae_all = _finite_mean_mv(np.abs(tau_err))
    tte_rmse_all = _finite_rmse_mv(tau_err)
    tte_bias_all = _finite_mean_mv(tau_err)

    hit_mask = ~is_surv
    n_hits = int(np.sum(hit_mask))
    if n_hits == 0:
        tte_mae_hits = MetricValue.undef("no_barrier_hits_observed", n_samples=0)
    else:
        tte_mae_hits = _finite_mean_mv(np.abs(tau_err[hit_mask]), "no_finite_hit_samples")

    # Path MAE & MFE calibration (90% upper envelope coverage + expected L1 error; filter NaNs!)
    mae_cov = _finite_cov_mv(r_mae, p_mae_q)
    mfe_cov = _finite_cov_mv(r_mfe, p_mfe_q)
    mae_l1 = _finite_mean_mv(np.abs(p_mae_e - r_mae))
    mfe_l1 = _finite_mean_mv(np.abs(p_mfe_e - r_mfe))

    # Directional signed action: act_now executes sign(p_up - p_dn) * |p_up - p_dn|, else 0
    # Strictly distinguish ABSTAIN (0), ACT_NOW (1), and WAIT (2)!
    valid_actions = (
        (rec_act == int(DecisionAction.ABSTAIN))
        | (rec_act == int(DecisionAction.ACT_NOW))
        | (rec_act == int(DecisionAction.WAIT))
    )
    if not np.all(valid_actions):
        raise ValueError("recommended_action contains invalid DecisionAction codes")

    raw_dir_action = p_up - p_dn
    act_mask = rec_act == int(DecisionAction.ACT_NOW)
    abstain_mask = rec_act == int(DecisionAction.ABSTAIN)
    wait_mask = rec_act == int(DecisionAction.WAIT)
    executed_action = np.where(act_mask, raw_dir_action, 0.0)

    post_exec_util = partial_id_advantage_bounds(
        executed_action,
        out,
        barrier_up_payoff=b_up,
        barrier_down_payoff=b_dn,
        survive_return=r_term,
        cost_per_abs_action=execution_cost,
    )

    # Abstention & wait quality (explicitly None + reason if 0% or 100%!)
    n_acted = int(np.sum(act_mask))
    n_abstained = int(np.sum(abstain_mask))
    n_waited = int(np.sum(wait_mask))
    abst_rate = MetricValue.ok(float(n_abstained / n), n)
    wait_rate = MetricValue.ok(float(n_waited / n), n)

    if n_acted == 0:
        acted_util_dict: dict[str, Any] = MetricValue.undef(
            "all_instants_abstained" if n_waited == 0 else "no_instants_acted",
            n_samples=0,
        ).as_dict()
    else:
        au = partial_id_advantage_bounds(
            raw_dir_action[act_mask],
            out[act_mask],
            barrier_up_payoff=b_up[act_mask],
            barrier_down_payoff=b_dn[act_mask],
            survive_return=r_term[act_mask],
            cost_per_abs_action=execution_cost,
        )
        acted_util_dict = {
            "defined": True,
            "lower_bps": 1e4 * au.lower,
            "upper_bps": 1e4 * au.upper,
            "n_samples": n_acted,
            "reason": None,
        }

    if n_abstained == 0:
        abst_cf_dict: dict[str, Any] = MetricValue.undef(
            "zero_instants_abstained", n_samples=0
        ).as_dict()
    else:
        cf = partial_id_advantage_bounds(
            raw_dir_action[abstain_mask],
            out[abstain_mask],
            barrier_up_payoff=b_up[abstain_mask],
            barrier_down_payoff=b_dn[abstain_mask],
            survive_return=r_term[abstain_mask],
            cost_per_abs_action=execution_cost,
        )
        abst_cf_dict = {
            "defined": True,
            "lower_bps": 1e4 * cf.lower,
            "upper_bps": 1e4 * cf.upper,
            "n_samples": n_abstained,
            "reason": None,
        }

    if n_acted == n:
        abst_va_dict: dict[str, Any] = MetricValue.undef(
            "zero_instants_abstained", n_samples=0
        ).as_dict()
    else:
        # Value added by selective policy (ABSTAIN + WAIT) over always-act baseline
        va = partial_id_advantage_bounds(
            executed_action,
            out,
            barrier_up_payoff=b_up,
            barrier_down_payoff=b_dn,
            survive_return=r_term,
            action_baseline=raw_dir_action,
            cost_per_abs_action=execution_cost,
        )
        abst_va_dict = {
            "defined": True,
            "lower_bps": 1e4 * va.lower,
            "upper_bps": 1e4 * va.upper,
            "n_samples": n,
            "reason": None,
        }

    # Regime-conditioned error breakdown (strict finite MetricValue dicts -> RFC-8259 JSON safe!)
    regime_out: dict[str, Any] = {}
    if regime_labels is not None:
        reg_arr = np.asarray(regime_labels, dtype=object)
        for reg_name in sorted({str(r) for r in reg_arr.tolist()}):
            rmask = reg_arr == reg_name
            rn = int(np.sum(rmask))
            if rn == 0:
                regime_out[reg_name] = MetricValue.undef("empty_regime", n_samples=0).as_dict()
                continue
            rb3 = partial_id_brier_bounds(p3[rmask], out[rmask], mode="3way")
            regime_out[reg_name] = {
                "n_samples": rn,
                "brier_3way_bounds": rb3.as_dict(),
                "time_to_event_mae_steps": _finite_mean_mv(np.abs(tau_err[rmask])).as_dict(),
                "mae_q90_coverage": _finite_cov_mv(r_mae[rmask], p_mae_q[rmask]).as_dict(),
                "mfe_q90_coverage": _finite_cov_mv(r_mfe[rmask], p_mfe_q[rmask]).as_dict(),
                "mean_ev_act_now_bps": _finite_mean_mv(1e4 * ev_act[rmask]).as_dict(),
            }

    # Per-stock breakdown & per-stock signal decay (sorted by timestamp within each stock!)
    per_stock: dict[str, Any] = {}
    decay_runs: list[float] = []
    decay_rhos: list[float] = []
    decay_hls: list[float] = []
    for sym in unique_syms:
        smask = sym_arr == sym
        order = sym_orders[sym]
        n_s = int(order.size)
        sym_hours = sym_hours_map[sym]

        sal = _alert_precision_and_fa(smask, sym_hours)
        sb3 = partial_id_brier_bounds(p3[order], out[order], mode="3way")
        s_util = partial_id_advantage_bounds(
            executed_action[order],
            out[order],
            barrier_up_payoff=b_up[order],
            barrier_down_payoff=b_dn[order],
            survive_return=r_term[order],
            cost_per_abs_action=execution_cost,
        )
        s_decay = _compute_signal_decay_stats(raw_dir_action[order], alert_any[order])
        if s_decay["signal_duration_bars"]["defined"]:
            decay_runs.append(float(s_decay["signal_duration_bars"]["value"]))
        if s_decay["signal_autocorr_lag1"]["defined"]:
            decay_rhos.append(float(s_decay["signal_autocorr_lag1"]["value"]))
        if s_decay["empirical_signal_half_life_bars"]["defined"]:
            decay_hls.append(float(s_decay["empirical_signal_half_life_bars"]["value"]))

        per_stock[sym] = {
            "n_samples": n_s,
            "brier_3way_bounds": sb3.as_dict(),
            "temporal_precision": sal["precision"],
            "false_alerts_per_hour": sal["false_alerts_per_hour"],
            "time_to_event_mae_steps": _finite_mean_mv(np.abs(tau_err[order])).as_dict(),
            "mae_q90_coverage": _finite_cov_mv(r_mae[order], p_mae_q[order]).as_dict(),
            "mfe_q90_coverage": _finite_cov_mv(r_mfe[order], p_mfe_q[order]).as_dict(),
            "signal_decay": s_decay,
            "post_execution_utility_bps_bounds": {
                "lower_bps": 1e4 * s_util.lower,
                "upper_bps": 1e4 * s_util.upper,
                "width_bps": 1e4 * s_util.width,
            },
        }

    agg_decay = {
        "signal_duration_bars": (
            MetricValue.ok(float(np.mean(decay_runs)), len(decay_runs)).as_dict()
            if decay_runs
            else MetricValue.undef("no_stock_with_active_runs", 0).as_dict()
        ),
        "signal_autocorr_lag1": (
            MetricValue.ok(float(np.mean(decay_rhos)), len(decay_rhos)).as_dict()
            if decay_rhos
            else MetricValue.undef("no_stock_with_defined_autocorr", 0).as_dict()
        ),
        "empirical_signal_half_life_bars": (
            MetricValue.ok(float(np.mean(decay_hls)), len(decay_hls)).as_dict()
            if decay_hls
            else MetricValue.undef("no_stock_with_defined_half_life", 0).as_dict()
        ),
    }

    return {
        "n_total": n,
        "n_symbols": len(unique_syms),
        "temporal_precision_bounds": global_alert["precision"],
        "false_alerts_per_hour_bounds": global_alert["false_alerts_per_hour"],
        "time_to_event_mae_all_steps": tte_mae_all.as_dict(),
        "time_to_event_rmse_all_steps": tte_rmse_all.as_dict(),
        "time_to_event_bias_all_steps": tte_bias_all.as_dict(),
        "time_to_event_mae_hits_steps": tte_mae_hits.as_dict(),
        "mae_q90_calibration_coverage": mae_cov.as_dict(),
        "mfe_q90_calibration_coverage": mfe_cov.as_dict(),
        "mae_expected_l1": mae_l1.as_dict(),
        "mfe_expected_l1": mfe_l1.as_dict(),
        "signal_decay": agg_decay,
        "abstention_quality": {
            "abstention_rate": abst_rate.as_dict(),
            "wait_rate": wait_rate.as_dict(),
            "acted_utility_bps_bounds": acted_util_dict,
            "abstained_counterfactual_utility_bps_bounds": abst_cf_dict,
            "abstention_value_added_bps_bounds": abst_va_dict,
        },
        "post_execution_utility_bps_bounds": {
            "lower_bps": 1e4 * post_exec_util.lower,
            "upper_bps": 1e4 * post_exec_util.upper,
            "width_bps": 1e4 * post_exec_util.width,
            "n_ambiguous": post_exec_util.n_ambiguous,
            "ambiguous_fraction": post_exec_util.ambiguous_fraction,
        },
        "regime_conditioned": regime_out,
        "per_stock": per_stock,
    }

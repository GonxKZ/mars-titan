"""V15 Tier B (Mejora F — Muro 5): Capacity-Aware Liquidity-Tier Edge Router.

Exploits the structural capacity advantage of agile portfolios (`$100k`, `$1M`, `$10M`)
versus `$50B+` institutional giants by:
1. Classifying every asset causally by CPI-deflated `ADV_21d` liquidity tier:
   `MEGA_EFFICIENT`, `LARGE`, `MID_ALPHA`, `SMALL_NICHE`, `MICRO_ILLIQUID`, or fail-closed
   `INDETERMINATE`.
2. Computing exact impact-adjusted net alpha and the 3-tier capacity bounds
   (`Q_breakeven`, `Q_marg`, `Q_max`, `q_star_rec`) via locked Tier A
   `mars_titan.v15.contracts.indifference.compute_indifference_bounds`.
3. Solving exact concave water-filling capital allocation conditioned on the exact
   `target_aum_base`, strictly routing capital into positive net-of-impact niches and
   failing closed (`0.0` allocation, `SIZE_INDETERMINATE`) whenever ADV, liquidity provenance,
   or short/perp carry is missing.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from mars_titan.v15.contracts.asset_uid import ASSET_UID_MASK_62
from mars_titan.v15.contracts.indifference import (
    HedgeLegSpec,
    IndifferenceBoundsInput,
    IndifferenceBoundsResult,
    compute_indifference_bounds,
)
from mars_titan.v15.contracts.types import (
    CapKind,
    FxMode,
    InstrumentType,
    LiquidityOrigin,
    MarketId,
    RawReturnCurrency,
    ReturnKind,
    assert_finite_fp64,
    assert_utc_ns_int64,
)

# P1-B4-New1: Canonical market/instrument legality table matching Tier A LEGAL_FM8_PARTITION_IDS
_LEGAL_MARKET_INSTRUMENT_PAIRS: frozenset[tuple[MarketId, InstrumentType]] = frozenset(
    {
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
        (MarketId.US_EQ, InstrumentType.CRSP_PORTFOLIO_1926),
        (MarketId.US_EQ, InstrumentType.INDEX_ETF_HEDGE),
        (MarketId.US_EQ, InstrumentType.INDEX_FUTURE_HEDGE),
        (MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN),
        (MarketId.CN_A, InstrumentType.INDEX_ETF_HEDGE),
        (MarketId.CN_A, InstrumentType.INDEX_FUTURE_HEDGE),
        (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT),
        (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_PERP),
    }
)

__all__ = [
    "CANONICAL_AUM_TIERS_USD",
    "DEFAULT_CPI_REFERENCE_BASE",
    "DEFAULT_TIER_THRESHOLDS_USD",
    "AUMCapacityComparisonReport",
    "AssetCapacityAssessment",
    "CapacityAwareLiquidityRouter",
    "CapacityCandidateAsset",
    "CapacityRoutingResult",
    "LiquidityTier",
    "LiquidityTierThresholds",
    "classify_cpi_deflated_adv_tier",
]

DEFAULT_CPI_REFERENCE_BASE: float = 310.0  # Constant 2024 CPI-U reference anchor
CANONICAL_AUM_TIERS_USD: tuple[float, ...] = (
    100_000.0,
    1_000_000.0,
    10_000_000.0,
    50_000_000_000.0,
)


class LiquidityTier(StrEnum):
    """Causal CPI-deflated 21-day ADV liquidity tier classification."""

    MEGA_EFFICIENT = "MEGA_EFFICIENT"
    LARGE = "LARGE"
    MID_ALPHA = "MID_ALPHA"
    SMALL_NICHE = "SMALL_NICHE"
    MICRO_ILLIQUID = "MICRO_ILLIQUID"
    INDETERMINATE = "INDETERMINATE"


@dataclass(frozen=True, slots=True)
class LiquidityTierThresholds:
    """Constant-dollar (CPI-deflated) ADV_21d cutoffs in base currency."""

    mega_min_usd: float = 500_000_000.0
    large_min_usd: float = 100_000_000.0
    mid_alpha_min_usd: float = 15_000_000.0
    small_niche_min_usd: float = 2_000_000.0

    def __post_init__(self) -> None:
        vals = (
            assert_finite_fp64(self.small_niche_min_usd, "small_niche_min_usd"),
            assert_finite_fp64(self.mid_alpha_min_usd, "mid_alpha_min_usd"),
            assert_finite_fp64(self.large_min_usd, "large_min_usd"),
            assert_finite_fp64(self.mega_min_usd, "mega_min_usd"),
        )
        if vals[0] <= 0.0 or not (vals[0] < vals[1] < vals[2] < vals[3]):
            raise ValueError(
                f"LiquidityTierThresholds must be strictly positive and increasing, got {vals}"
            )


DEFAULT_TIER_THRESHOLDS_USD: LiquidityTierThresholds = LiquidityTierThresholds()


def classify_cpi_deflated_adv_tier(
    adv_21d_nominal: float | None,
    *,
    cpi_as_of: float | None = None,
    cpi_reference_base: float = DEFAULT_CPI_REFERENCE_BASE,
    liquidity_origin: LiquidityOrigin = LiquidityOrigin.REAL_DOLLAR_VOL,
    thresholds: LiquidityTierThresholds = DEFAULT_TIER_THRESHOLDS_USD,
) -> tuple[LiquidityTier, float]:
    """Classify an asset causally by CPI-deflated `ADV_21d` (fail-closed `INDETERMINATE`).

    Returns `(tier, adv_21d_real_usd)`. Whenever `adv_21d_nominal` or `cpi_as_of` is missing,
    non-positive, or non-finite, or `liquidity_origin != REAL_DOLLAR_VOL`, returns
    `(LiquidityTier.INDETERMINATE, 0.0)`.
    """
    if liquidity_origin != LiquidityOrigin.REAL_DOLLAR_VOL:
        return LiquidityTier.INDETERMINATE, 0.0
    if adv_21d_nominal is None or isinstance(adv_21d_nominal, (bool, np.bool_)):
        return LiquidityTier.INDETERMINATE, 0.0
    if isinstance(adv_21d_nominal, np.floating) and adv_21d_nominal.dtype not in (
        np.dtype(np.float32),
        np.dtype(np.float64),
    ):
        raise TypeError(f"adv_21d_nominal must be IEEE FP32/FP64, got {adv_21d_nominal.dtype}")
    if isinstance(adv_21d_nominal, (np.timedelta64, np.datetime64)):
        return LiquidityTier.INDETERMINATE, 0.0
    if not isinstance(adv_21d_nominal, (int, float)):
        return LiquidityTier.INDETERMINATE, 0.0
    try:
        adv_nom = float(adv_21d_nominal)
    except OverflowError:
        return LiquidityTier.INDETERMINATE, 0.0
    if not math.isfinite(adv_nom) or adv_nom <= 0.0:
        return LiquidityTier.INDETERMINATE, 0.0

    if cpi_as_of is None or isinstance(cpi_as_of, (bool, np.bool_)):
        return LiquidityTier.INDETERMINATE, 0.0
    if isinstance(cpi_as_of, np.floating) and cpi_as_of.dtype not in (
        np.dtype(np.float32),
        np.dtype(np.float64),
    ):
        raise TypeError(f"cpi_as_of must be IEEE FP32/FP64, got {cpi_as_of.dtype}")
    if isinstance(cpi_as_of, (np.timedelta64, np.datetime64)):
        return LiquidityTier.INDETERMINATE, 0.0
    if not isinstance(cpi_as_of, (int, float)):
        return LiquidityTier.INDETERMINATE, 0.0
    try:
        cpi_cur = float(cpi_as_of)
    except OverflowError:
        return LiquidityTier.INDETERMINATE, 0.0
    if not math.isfinite(cpi_cur):
        return LiquidityTier.INDETERMINATE, 0.0
    cpi_ref = assert_finite_fp64(cpi_reference_base, "cpi_reference_base")
    if cpi_cur <= 0.0 or cpi_ref <= 0.0:
        return LiquidityTier.INDETERMINATE, 0.0

    adv_real = adv_nom * (cpi_ref / cpi_cur)
    if not math.isfinite(adv_real) or adv_real <= 0.0:
        return LiquidityTier.INDETERMINATE, 0.0

    if adv_real >= thresholds.mega_min_usd:
        return LiquidityTier.MEGA_EFFICIENT, adv_real
    if adv_real >= thresholds.large_min_usd:
        return LiquidityTier.LARGE, adv_real
    if adv_real >= thresholds.mid_alpha_min_usd:
        return LiquidityTier.MID_ALPHA, adv_real
    if adv_real >= thresholds.small_niche_min_usd:
        return LiquidityTier.SMALL_NICHE, adv_real
    return LiquidityTier.MICRO_ILLIQUID, adv_real


@dataclass(frozen=True, slots=True)
class CapacityCandidateAsset:
    """Strictly causal candidate asset signal + liquidity/cost/carry attributes."""

    asset_uid: int
    symbol: str
    market_id: MarketId
    instrument_type: InstrumentType
    decision_ts_ns: int
    p_mid_primary: float
    r_hat_cons_long: float
    r_hat_cons_short: float
    adv_21d_nominal: float | None
    sigma_daily: float
    adv_avail_ts_ns: int | None = None
    cpi_as_of: float | None = None
    cpi_avail_ts_ns: int | None = None
    c_entry_spread: float = 0.0005  # 5 bps half-spread
    c_exit_spread: float = 0.0005
    c_exit_impact: float = 0.0
    c_fixed_fee: float = 0.0002  # 2 bps explicit fees/taxes
    delta_hurdle: float = 0.0
    y_impact: float = 0.60  # Square-root Almgren-Chriss/Barra impact constant
    eta_quad: float = 0.05  # Quadratic temporary impact coefficient
    phi_max: float = 0.05  # Hard ADV participation ceiling (5% ADV)
    holding_years: float = 5.0 / 252.0
    # P1-B4-10: NEVER fabricate borrow/funding rates or availability clocks; missing fails closed!
    stock_borrow_rate_annual: float | None = None
    stock_borrow_avail_ts_ns: int | None = None
    perp_funding_rate_annual: float | None = None
    perp_funding_avail_ts_ns: int | None = None
    liquidity_origin: LiquidityOrigin = LiquidityOrigin.REAL_DOLLAR_VOL
    is_intraday_order: bool = False
    has_l1_l2_book: bool = True
    q_book_cap: float = 1e12
    q_risk_cap: float = 1e12
    base_currency_id: int = 840
    primary_currency_id: int = 840
    fx_mode: FxMode = FxMode.FX_HEDGED_FROZEN
    fx_in_primary: float = 1.0
    fx_out_scen_primary: float = 1.0
    beta_t: float = 0.0
    hedge_leg: HedgeLegSpec | None = None
    # P1-B4-10: Explicit availability clocks for hedge-leg liquidity & carry quotes
    hedge_adv_avail_ts_ns: int | None = None
    hedge_borrow_avail_ts_ns: int | None = None
    hedge_funding_avail_ts_ns: int | None = None

    def __post_init__(self) -> None:
        # P1-B4-11: Enforce canonical 62-bit integer UID at admission (reject bool/str/out-of-range)
        uid = self.asset_uid
        if (
            isinstance(uid, (bool, np.bool_, np.timedelta64, np.datetime64))
            or type(uid) is not int
            or uid < 0
            or uid > ASSET_UID_MASK_62
        ):
            if isinstance(uid, int) and not isinstance(uid, bool) and uid.bit_length() > 128:
                uid_repr = f"<int bit_length={uid.bit_length()}>"
            else:
                uid_repr = repr(uid)
            raise ValueError(
                f"INVALID_ASSET_UID: asset_uid must be a canonical 62-bit int in "
                f"[0, {ASSET_UID_MASK_62}], got {uid_repr} ({type(uid).__name__})"
            )
        # Strict bool enforcement on admission flags (reject truthy strings like "false")
        if type(self.is_intraday_order) is not bool:
            raise TypeError(
                f"is_intraday_order must be strict bool, "
                f"got {type(self.is_intraday_order).__name__}"
            )
        if type(self.has_l1_l2_book) is not bool:
            raise TypeError(
                f"has_l1_l2_book must be strict bool, got {type(self.has_l1_l2_book).__name__}"
            )
        # #1934: Fail-closed TypeError on reduced/extended precision float or timedelta64 scalars
        for f_name, f_val in (
            ("p_mid_primary", self.p_mid_primary),
            ("r_hat_cons_long", self.r_hat_cons_long),
            ("r_hat_cons_short", self.r_hat_cons_short),
            ("adv_21d_nominal", self.adv_21d_nominal),
            ("sigma_daily", self.sigma_daily),
            ("cpi_as_of", self.cpi_as_of),
            ("c_entry_spread", self.c_entry_spread),
            ("c_exit_spread", self.c_exit_spread),
            ("c_exit_impact", self.c_exit_impact),
            ("c_fixed_fee", self.c_fixed_fee),
            ("delta_hurdle", self.delta_hurdle),
            ("y_impact", self.y_impact),
            ("eta_quad", self.eta_quad),
            ("phi_max", self.phi_max),
            ("holding_years", self.holding_years),
            ("stock_borrow_rate_annual", self.stock_borrow_rate_annual),
            ("perp_funding_rate_annual", self.perp_funding_rate_annual),
            ("q_book_cap", self.q_book_cap),
            ("q_risk_cap", self.q_risk_cap),
            ("fx_in_primary", self.fx_in_primary),
            ("fx_out_scen_primary", self.fx_out_scen_primary),
            ("beta_t", self.beta_t),
        ):
            if f_val is None:
                continue
            if isinstance(f_val, (np.timedelta64, np.datetime64, np.complexfloating, complex)):
                raise TypeError(
                    f"{f_name} must be IEEE FP32/FP64 scalar, got {type(f_val).__name__}"
                )
            if isinstance(f_val, np.floating) and f_val.dtype not in (
                np.dtype(np.float32),
                np.dtype(np.float64),
            ):
                raise TypeError(
                    f"{f_name} must be IEEE FP32/FP64 scalar (reduced/extended precision "
                    f"forbidden), got {f_val.dtype}"
                )
            if type(f_val).__name__ in ("bfloat16", "float8_e4m3fn", "float8_e5m2"):
                raise TypeError(
                    f"{f_name} must be IEEE FP32/FP64 scalar, got {type(f_val).__name__}"
                )
            if isinstance(f_val, int) and not isinstance(f_val, bool):
                try:
                    float(f_val)
                except OverflowError as exc:
                    raise ValueError(
                        f"{f_name} overflows IEEE FP64 (<int bit_length={f_val.bit_length()}>)"
                    ) from exc
        # P1-B4-New1: Enforce canonical market_id x instrument_type legality at admission!
        if type(self.market_id) is not MarketId or type(self.instrument_type) is not InstrumentType:
            raise ValueError(
                f"ILLEGAL_MARKET_INSTRUMENT_PAIR: expected exact MarketId and InstrumentType "
                f"enums, got ({self.market_id!r}, {self.instrument_type!r})"
            )
        if (self.market_id, self.instrument_type) not in _LEGAL_MARKET_INSTRUMENT_PAIRS:
            raise ValueError(
                f"ILLEGAL_MARKET_INSTRUMENT_PAIR: ({self.market_id.name}, "
                f"{self.instrument_type.name}) is not a legal V15 FM-8 market/instrument pair"
            )
        # NEW-P1-B4-8: Enforce FM-8 market x instrument legality on hedge_leg too!
        if self.hedge_leg is not None:
            h_inst = self.hedge_leg.instrument_type
            if type(h_inst) is not InstrumentType or (
                (self.market_id, h_inst) not in _LEGAL_MARKET_INSTRUMENT_PAIRS
            ):
                raise ValueError(
                    f"ILLEGAL_HEDGE_MARKET_INSTRUMENT_PAIR: ({self.market_id.name}, "
                    f"{h_inst!r}) is not a legal V15 FM-8 market/instrument pair"
                )
        dec = assert_utc_ns_int64(self.decision_ts_ns, "decision_ts_ns")
        for field_name, ts_val in (
            ("adv_avail_ts_ns", self.adv_avail_ts_ns),
            ("cpi_avail_ts_ns", self.cpi_avail_ts_ns),
            ("stock_borrow_avail_ts_ns", self.stock_borrow_avail_ts_ns),
            ("perp_funding_avail_ts_ns", self.perp_funding_avail_ts_ns),
            ("hedge_adv_avail_ts_ns", self.hedge_adv_avail_ts_ns),
            ("hedge_borrow_avail_ts_ns", self.hedge_borrow_avail_ts_ns),
            ("hedge_funding_avail_ts_ns", self.hedge_funding_avail_ts_ns),
        ):
            if ts_val is not None:
                clk = assert_utc_ns_int64(ts_val, field_name)
                if clk > dec:
                    raise ValueError(
                        f"CAUSALITY_VIOLATION: {field_name} ({clk}) > decision_ts_ns ({dec}) "
                        f"for asset {self.asset_uid}"
                    )


@dataclass(frozen=True, slots=True)
class AssetCapacityAssessment:
    """Per-asset capacity ceiling, liquidity tier, indifference audit, and routed allocation."""

    asset_uid: int
    symbol: str
    liquidity_tier: LiquidityTier
    adv_21d_nominal: float | None
    adv_21d_real_usd: float
    side: int  # +1 LONG, -1 SHORT, 0 BLOCKED / ABSTAIN
    # "ROUTED" | "SIZE_INDETERMINATE" | "BLOCKED_MICRO_ILLIQUID"
    # | "NO_NET_EDGE" | "BUDGET_CONSTRAINED"
    status: str
    size_indeterminate: bool
    indeterminate_reason: str
    slack: float
    b_sqrt_eff: float
    a_quad_eff: float
    cap_kind_breakeven: CapKind
    q_breakeven: float
    q_marg: float
    q_max: float
    q_star_rec: float
    routed_notional_base: float
    routed_weight: float
    participation_rate: float
    impact_cost_bps: float
    net_alpha_bps: float
    expected_surplus_base: float
    safety_margin: float
    bucci_linear_regime: bool = False  # True when 0 < Q/ADV < 1e-3 (Bucci et al. PRL 2019)


@dataclass(frozen=True, slots=True)
class CapacityRoutingResult:
    """Complete portfolio routing result conditioned on exact `target_aum_base`."""

    target_aum_base: float
    total_routed_notional_base: float
    utilization_ratio: float
    unallocated_cash_ratio: float
    routed_portfolio_net_alpha_bps: float
    routed_deployed_net_alpha_bps: float
    total_expected_surplus_base: float
    forced_full_deployment_net_alpha_bps: float
    forced_full_deployment_surplus_base: float
    marginal_shadow_alpha_bps: float
    n_routed_assets: int
    n_indeterminate_assets: int
    tier_allocated_weights: dict[str, float]
    assessments: tuple[AssetCapacityAssessment, ...]


@dataclass(frozen=True, slots=True)
class AUMCapacityComparisonReport:
    """Multi-AUM structural capacity contrast report (e.g., `$100k`, `$1M`, `$10M`, `$50B`)."""

    aum_grid: tuple[float, ...]
    results_by_aum: dict[float, CapacityRoutingResult]
    routed_net_alpha_bps_by_aum: tuple[float, ...]
    forced_net_alpha_bps_by_aum: tuple[float, ...]
    utilization_by_aum: tuple[float, ...]
    is_monotonically_degrading_routed: bool
    is_monotonically_degrading_forced: bool
    agile_vs_giant_spread_routed_bps: float
    agile_vs_giant_spread_forced_bps: float


def _add_float_and_scaled(base: float, m_d: float, e_d: int) -> tuple[float, int]:
    """Exact full-53-bit `(m, e)` sum of `base >= 0` and `m_d * 2^e_d > 0`."""
    if base <= 0.0:
        return m_d, e_d
    m_b, e_b = math.frexp(base)
    if e_b >= e_d:
        shift = e_d - e_b
        m_tot = m_b + (math.ldexp(m_d, shift) if shift >= -100 else 0.0)
        m_n, e_n = math.frexp(m_tot)
        return m_n, e_b + e_n
    shift = e_b - e_d
    m_tot = m_d + (math.ldexp(m_b, shift) if shift >= -100 else 0.0)
    m_n, e_n = math.frexp(m_tot)
    return m_n, e_d + e_n


def _solve_sqrt_quad_root_q_scaled(
    *,
    c_sqrt: float,
    c_quad: float,
    m_r: float,
    e_r: int,
    sqrt_mult: float = 1.0,
    quad_mult: float = 1.0,
) -> float:
    """Overflow/underflow-safe root Q of `q_m*c_quad*Q + s_m*c_sqrt*sqrt(Q) = m_r * 2^e_r`."""
    if math.isnan(c_sqrt) or math.isnan(c_quad) or math.isnan(m_r):
        raise ValueError("INVALID_SQRT_QUAD_INPUT: NaN coefficient or rhs")
    if c_sqrt < 0.0 or c_quad < 0.0:
        raise ValueError(
            f"INVALID_SQRT_QUAD_INPUT: c_sqrt ({c_sqrt}) and c_quad ({c_quad}) must be >= 0"
        )
    if (
        not math.isfinite(sqrt_mult)
        or not math.isfinite(quad_mult)
        or sqrt_mult <= 0.0
        or quad_mult <= 0.0
    ):
        raise ValueError("INVALID_SQRT_QUAD_INPUT: multipliers must be finite and > 0")
    if m_r <= 0.0:
        return 0.0
    if not math.isfinite(m_r):
        if not math.isfinite(c_sqrt) or not math.isfinite(c_quad):
            raise ValueError("INVALID_SQRT_QUAD_INPUT: indeterminate inf / inf")
        return math.inf
    if not math.isfinite(c_sqrt) or not math.isfinite(c_quad):
        return 0.0
    if c_sqrt == 0.0 and c_quad == 0.0:
        return math.inf
    # P2-1 (Pass 7B): Normalize arbitrary positive finite m_r so direct unnormalized calls
    # (e.g. m_r=1e308, e_r=0) NEVER overflow `4.0 * m_c * m_r`!
    m_r, e_rm = math.frexp(m_r)
    e_r += e_rm
    if c_sqrt == 0.0:
        m_c, e_c = math.frexp(c_quad)
        if quad_mult != 1.0:
            m_c, e_cm = math.frexp(m_c * quad_mult)
            e_c += e_cm
        exp_diff = e_r - e_c
        if exp_diff > 1030:
            return math.inf
        if exp_diff < -1080:
            return 0.0
        try:
            return math.ldexp(m_r / m_c, exp_diff)
        except OverflowError:
            return math.inf
    if c_quad == 0.0:
        m_s, e_s = math.frexp(c_sqrt)
        if sqrt_mult != 1.0:
            m_s, e_sm = math.frexp(m_s * sqrt_mult)
            e_s += e_sm
        r_mant = m_r / m_s
        q_exp = 2 * (e_r - e_s)
        if q_exp > 1030:
            return math.inf
        if q_exp < -1080:
            return 0.0
        try:
            return math.ldexp(r_mant * r_mant, q_exp)
        except OverflowError:
            return math.inf

    m_c, e_c = math.frexp(c_quad)
    if quad_mult != 1.0:
        m_c, e_cm = math.frexp(m_c * quad_mult)
        e_c += e_cm
    m_s, e_s = math.frexp(c_sqrt)
    if sqrt_mult != 1.0:
        m_s, e_sm = math.frexp(m_s * sqrt_mult)
        e_s += e_sm
    e_sum = e_c + e_r
    if (e_sum & 1) == 0:
        e_rad = e_sum // 2
        m_rad = math.sqrt(4.0 * m_c * m_r)
    else:
        e_rad = (e_sum - 1) // 2
        m_rad = math.sqrt(8.0 * m_c * m_r)

    e_max = e_s if e_s >= e_rad else e_rad
    ss = math.ldexp(m_s, e_s - e_max) if (e_s - e_max) >= -1075 else 0.0
    srad = math.ldexp(m_rad, e_rad - e_max) if (e_rad - e_max) >= -1075 else 0.0
    s_den = ss + math.hypot(ss, srad)
    r_mant = (2.0 * m_r) / s_den
    q_exp = 2 * (e_r - e_max)
    # NEW-P2-B4-6: Allow q_exp up to 1030 so small r_mant^2 * 2^q_exp < DBL_MAX stays finite!
    if q_exp > 1030:
        return math.inf
    if q_exp < -1080:
        return 0.0
    try:
        return math.ldexp(r_mant * r_mant, q_exp)
    except OverflowError:
        return math.inf


def _solve_sqrt_quad_root_q(
    *,
    c_sqrt: float,
    c_quad: float,
    rhs: float,
    sqrt_mult: float = 1.0,
    quad_mult: float = 1.0,
) -> float:
    """Exact overflow/underflow-safe positive root Q of `c_quad * Q + c_sqrt * sqrt(Q) = rhs`."""
    if math.isnan(rhs) or math.isnan(c_sqrt) or math.isnan(c_quad):
        raise ValueError("INVALID_SQRT_QUAD_INPUT: NaN rhs or coefficient")
    if c_sqrt < 0.0 or c_quad < 0.0:
        raise ValueError(
            f"INVALID_SQRT_QUAD_INPUT: c_sqrt ({c_sqrt}) and c_quad ({c_quad}) must be >= 0"
        )
    if (
        not math.isfinite(sqrt_mult)
        or not math.isfinite(quad_mult)
        or sqrt_mult <= 0.0
        or quad_mult <= 0.0
    ):
        raise ValueError("INVALID_SQRT_QUAD_INPUT: multipliers must be finite and > 0")
    if rhs <= 0.0:
        return 0.0
    if not math.isfinite(rhs):
        if not math.isfinite(c_sqrt) or not math.isfinite(c_quad):
            raise ValueError("INVALID_SQRT_QUAD_INPUT: indeterminate inf / inf")
        return math.inf
    if not math.isfinite(c_sqrt) or not math.isfinite(c_quad):
        return 0.0
    if c_sqrt == 0.0 and c_quad == 0.0:
        return math.inf
    m_r, e_r = math.frexp(rhs)
    return _solve_sqrt_quad_root_q_scaled(
        c_sqrt=c_sqrt,
        c_quad=c_quad,
        m_r=m_r,
        e_r=e_r,
        sqrt_mult=sqrt_mult,
        quad_mult=quad_mult,
    )


def _concave_asset_q_at_gap(
    *,
    gap: float,
    b_sqrt: float,
    a_quad: float,
    q_cap: float,
) -> float:
    """Exact unique maximizer of `Q * (gap - b*sqrt(Q) - a*Q)` on `[0, q_cap]`."""
    if q_cap <= 0.0 or gap <= 0.0:
        return 0.0
    if b_sqrt == 0.0 and a_quad == 0.0:
        return q_cap
    q_opt = _solve_sqrt_quad_root_q(
        c_sqrt=b_sqrt, c_quad=a_quad, rhs=gap, sqrt_mult=1.5, quad_mult=2.0
    )
    return min(q_cap, q_opt)


def _concave_asset_q_at_lambda(
    *,
    slack: float,
    b_sqrt: float,
    a_quad: float,
    q_cap: float,
    lam: float,
) -> float:
    """Exact unique maximizer of `Q * (slack - b*sqrt(Q) - a*Q) - lam * Q` on `[0, q_cap]`."""
    return _concave_asset_q_at_gap(gap=slack - lam, b_sqrt=b_sqrt, a_quad=a_quad, q_cap=q_cap)


def _safety_margin_cap_q(
    *,
    gross_edge: float,
    c_linear: float,
    b_sqrt: float,
    a_quad: float,
    min_safety_margin: float,
) -> float:
    """Max notional Q keeping `gross_edge / (c_linear + b*sqrt(Q) + a*Q) >= min_safety_margin`."""
    if min_safety_margin <= 1.0:
        return math.inf
    if gross_edge <= 0.0:
        return 0.0
    max_total_cost = gross_edge / min_safety_margin
    rem_impact_budget = max_total_cost - c_linear
    if rem_impact_budget <= 0.0:
        return 0.0
    if b_sqrt == 0.0 and a_quad == 0.0:
        return math.inf
    return _solve_sqrt_quad_root_q(c_sqrt=b_sqrt, c_quad=a_quad, rhs=rem_impact_budget)


class CapacityAwareLiquidityRouter:
    """Capacity-aware liquidity-tier router built on Tier A `contracts.indifference`.

    Routes capital strictly into positive net-of-impact niches conditioned on the exact
    `target_aum_base`, failing closed (`0.0` allocation, `SIZE_INDETERMINATE`) on missing
    ADV, non-real liquidity provenance, or missing carry.
    """

    def __init__(
        self,
        *,
        thresholds: LiquidityTierThresholds = DEFAULT_TIER_THRESHOLDS_USD,
        cpi_reference_base: float = DEFAULT_CPI_REFERENCE_BASE,
        max_single_weight: float = 0.15,
        allow_micro_illiquid: bool = False,
        micro_max_weight: float = 0.01,
        min_safety_margin: float = 1.0,
        min_net_alpha_bps: float = 0.0,
    ) -> None:
        if not (0.0 < max_single_weight <= 1.0):
            raise ValueError(f"max_single_weight must lie in (0, 1], got {max_single_weight}")
        if not (0.0 <= micro_max_weight <= max_single_weight):
            raise ValueError("micro_max_weight must lie in [0, max_single_weight]")
        if min_safety_margin < 1.0 or not math.isfinite(min_safety_margin):
            raise ValueError(
                f"min_safety_margin must be finite and >= 1.0, got {min_safety_margin}"
            )
        if min_net_alpha_bps < 0.0 or not math.isfinite(min_net_alpha_bps):
            raise ValueError("min_net_alpha_bps must be finite and >= 0")

        self.thresholds = thresholds
        self.cpi_reference_base = assert_finite_fp64(cpi_reference_base, "cpi_reference_base")
        if self.cpi_reference_base <= 0.0:
            raise ValueError("cpi_reference_base must be > 0")
        self.max_single_weight = float(max_single_weight)
        self.allow_micro_illiquid = bool(allow_micro_illiquid)
        self.micro_max_weight = float(micro_max_weight)
        self.min_safety_margin = float(min_safety_margin)
        self.min_net_alpha_bps = float(min_net_alpha_bps)

    def _assess_candidate_raw(
        self,
        cand: CapacityCandidateAsset,
        target_aum_base: float,
    ) -> tuple[LiquidityTier, float, IndifferenceBoundsResult | None, str]:
        """Run causal CPI tiering + Tier A `compute_indifference_bounds` (fail-closed)."""
        # P1-B4-10: Require explicit availability clocks for observed ADV and CPI (fail-closed!)
        if cand.adv_21d_nominal is not None and cand.adv_avail_ts_ns is None:
            return LiquidityTier.INDETERMINATE, 0.0, None, "MISSING_ADV_AVAIL_CLOCK"
        if cand.cpi_as_of is None:
            return LiquidityTier.INDETERMINATE, 0.0, None, "MISSING_CPI_OBSERVATION"
        if cand.cpi_avail_ts_ns is None:
            return LiquidityTier.INDETERMINATE, 0.0, None, "MISSING_CPI_AVAIL_CLOCK"

        tier, adv_real = classify_cpi_deflated_adv_tier(
            cand.adv_21d_nominal,
            cpi_as_of=cand.cpi_as_of,
            cpi_reference_base=self.cpi_reference_base,
            liquidity_origin=cand.liquidity_origin,
            thresholds=self.thresholds,
        )
        # Validate numeric finiteness before calling Tier A contract
        try:
            p_mid = assert_finite_fp64(cand.p_mid_primary, "p_mid_primary")
            c_es = assert_finite_fp64(cand.c_entry_spread, "c_entry_spread")
            sig = assert_finite_fp64(cand.sigma_daily, "sigma_daily")
            assert_finite_fp64(cand.r_hat_cons_long, "r_hat_cons_long")
            assert_finite_fp64(cand.r_hat_cons_short, "r_hat_cons_short")
            if p_mid <= 0.0 or c_es < 0.0 or c_es >= 1.0 or sig < 0.0:
                return LiquidityTier.INDETERMINATE, 0.0, None, "INVALID_MARKET_INPUTS"
        except (TypeError, ValueError):
            return LiquidityTier.INDETERMINATE, 0.0, None, "NON_FINITE_INPUTS"

        if tier == LiquidityTier.INDETERMINATE:
            reason = (
                "MISSING_REAL_DOLLAR_VOL"
                if cand.liquidity_origin != LiquidityOrigin.REAL_DOLLAR_VOL
                else "MISSING_PRIMARY_ADV"
            )
            return tier, 0.0, None, reason

        p_ask = p_mid * (1.0 + c_es)
        p_bid = p_mid * (1.0 - c_es)
        if p_bid <= 0.0 or p_bid > p_ask:
            return LiquidityTier.INDETERMINATE, 0.0, None, "INVALID_SPREAD_QUOTE"

        # P1-B4-10: Strip unclocked primary AND hedge borrow/funding/liquidity quotes so any leg
        # requiring them fails closed as SIZE_INDETERMINATE with an explicit missing-clock reason!
        unclocked_borrow = (
            cand.stock_borrow_rate_annual is not None and cand.stock_borrow_avail_ts_ns is None
        )
        unclocked_funding = (
            cand.perp_funding_rate_annual is not None and cand.perp_funding_avail_ts_ns is None
        )
        eff_borrow = None if unclocked_borrow else cand.stock_borrow_rate_annual
        eff_funding = None if unclocked_funding else cand.perp_funding_rate_annual

        eff_hedge_leg = cand.hedge_leg
        if cand.beta_t != 0.0 and cand.hedge_leg is not None:
            hl = cand.hedge_leg
            if hl.adv_base_hedge is not None and cand.hedge_adv_avail_ts_ns is None:
                return LiquidityTier.INDETERMINATE, adv_real, None, "MISSING_HEDGE_ADV_AVAIL_CLOCK"
            if hl.stock_borrow_rate_annual is not None and cand.hedge_borrow_avail_ts_ns is None:
                return (
                    LiquidityTier.INDETERMINATE,
                    adv_real,
                    None,
                    "MISSING_HEDGE_BORROW_AVAIL_CLOCK",
                )
            if hl.perp_funding_rate_annual is not None and cand.hedge_funding_avail_ts_ns is None:
                return (
                    LiquidityTier.INDETERMINATE,
                    adv_real,
                    None,
                    "MISSING_HEDGE_FUNDING_AVAIL_CLOCK",
                )

        ret_kind = ReturnKind.BETA_HEDGED_SIMPLE if cand.beta_t != 0.0 else ReturnKind.RAW_SIMPLE
        inp = IndifferenceBoundsInput(
            base_currency_id=cand.base_currency_id,
            primary_currency_id=cand.primary_currency_id,
            primary_instrument_type=cand.instrument_type,
            return_kind=ret_kind,
            raw_return_currency=RawReturnCurrency.LOCAL_PRIMARY_CCY,
            fx_mode=cand.fx_mode,
            p_mid_primary=p_mid,
            p_ask_primary=p_ask,
            p_bid_primary=p_bid,
            r_hat_cons_long=cand.r_hat_cons_long,
            r_hat_cons_short=cand.r_hat_cons_short,
            reference_notional_base=max(1.0, min(target_aum_base, cand.adv_21d_nominal or 1.0)),
            holding_years=cand.holding_years,
            beta_t=cand.beta_t,
            fx_in_primary=cand.fx_in_primary,
            fx_out_scen_primary=cand.fx_out_scen_primary,
            c_entry_spread_primary=c_es,
            c_exit_spread_primary=cand.c_exit_spread,
            c_exit_impact_primary=cand.c_exit_impact,
            c_fixed_fee_primary=cand.c_fixed_fee,
            delta_hurdle=cand.delta_hurdle,
            stock_borrow_rate_primary_annual=eff_borrow,
            perp_funding_rate_primary_annual=eff_funding,
            adv_base_primary=cand.adv_21d_nominal,
            sigma_daily_primary=sig,
            y_impact_primary=cand.y_impact,
            eta_quad_primary=cand.eta_quad,
            phi_max_primary=cand.phi_max,
            q_book_cap=cand.q_book_cap,
            q_risk_cap=min(cand.q_risk_cap, self.max_single_weight * target_aum_base),
            liquidity_origin_primary=cand.liquidity_origin,
            is_intraday_order=cand.is_intraday_order,
            has_l1_l2_book=cand.has_l1_l2_book,
            hedge_leg=eff_hedge_leg,
        )
        res = compute_indifference_bounds(inp)
        reason = res.indeterminate_reason
        if res.size_indeterminate:
            r_up = reason.upper()
            if unclocked_borrow and ("BORROW" in r_up or "CARRY" in r_up):
                reason = "MISSING_BORROW_AVAIL_CLOCK"
            elif unclocked_funding and ("FUNDING" in r_up or "CARRY" in r_up):
                reason = "MISSING_FUNDING_AVAIL_CLOCK"
        return tier, adv_real, res, reason

    def route_capital(
        self,
        candidates: Sequence[CapacityCandidateAsset],
        target_aum_base: float,
        *,
        portfolio_decision_ts_ns: int | None = None,
    ) -> CapacityRoutingResult:
        """Compute exact concave capacity-aware capital routing for `target_aum_base`."""
        aum = assert_finite_fp64(target_aum_base, "target_aum_base")
        if aum <= 0.0:
            raise ValueError(f"target_aum_base must be > 0, got {aum}")
        if not candidates:
            raise ValueError("candidates must be non-empty")

        # P1-B4-11: Bind routing strictly to ONE portfolio decision_ts_ns and unique asset_uids!
        cutoff_ts = (
            assert_utc_ns_int64(portfolio_decision_ts_ns, "portfolio_decision_ts_ns")
            if portfolio_decision_ts_ns is not None
            else candidates[0].decision_ts_ns
        )
        seen_uids: set[int] = set()
        for cand in candidates:
            if cand.decision_ts_ns != cutoff_ts:
                raise ValueError(
                    f"MIXED_DECISION_TIMESTAMPS: candidate asset_uid={cand.asset_uid} has "
                    f"decision_ts_ns={cand.decision_ts_ns} != portfolio cutoff {cutoff_ts}"
                )
            if cand.asset_uid in seen_uids:
                raise ValueError(
                    f"DUPLICATE_ASSET_UID: duplicate asset_uid={cand.asset_uid} forbidden in "
                    "portfolio capacity routing"
                )
            seen_uids.add(cand.asset_uid)

        min_alpha_dec = self.min_net_alpha_bps * 1e-4

        # Stage 1: evaluate every candidate via Tier A indifference contract
        raw_records: list[
            tuple[
                CapacityCandidateAsset,
                LiquidityTier,
                float,
                IndifferenceBoundsResult | None,
                str,
                float,  # q_cap
                float,  # gross_edge
                float,  # c_lin
            ]
        ] = []

        for cand in candidates:
            tier, adv_real, ind_res, indet_reason = self._assess_candidate_raw(cand, aum)
            if ind_res is None or ind_res.size_indeterminate:
                raw_records.append((cand, tier, adv_real, ind_res, indet_reason, 0.0, 0.0, 0.0))
                continue

            if tier == LiquidityTier.MICRO_ILLIQUID and not self.allow_micro_illiquid:
                raw_records.append((cand, tier, adv_real, ind_res, "", 0.0, 0.0, 0.0))
                continue

            ch = ind_res.chosen_sizes
            if ind_res.side == 0 or ch.slack <= min_alpha_dec:
                raw_records.append((cand, tier, adv_real, ind_res, "", 0.0, 0.0, 0.0))
                continue

            c_lin = ind_res.c_lin_eff_long if ind_res.side > 0 else ind_res.c_lin_eff_short
            gross_edge = ch.slack + c_lin + cand.delta_hurdle

            # Enforce safety margin cap & single-asset weight cap & Q_marg / Q_max ceiling
            wt_cap = (
                self.micro_max_weight
                if tier == LiquidityTier.MICRO_ILLIQUID
                else self.max_single_weight
            ) * aum
            sm_cap = _safety_margin_cap_q(
                gross_edge=gross_edge,
                c_linear=c_lin,
                b_sqrt=ch.b_sqrt_eff,
                a_quad=ch.a_quad_eff,
                min_safety_margin=self.min_safety_margin,
            )
            # Also enforce net_alpha(Q) >= min_alpha_dec using overflow/underflow-safe root solve!
            if min_alpha_dec > 0.0 and (ch.b_sqrt_eff > 0.0 or ch.a_quad_eff > 0.0):
                alpha_cap = _solve_sqrt_quad_root_q(
                    c_sqrt=ch.b_sqrt_eff,
                    c_quad=ch.a_quad_eff,
                    rhs=ch.slack - min_alpha_dec,
                )
            else:
                alpha_cap = math.inf

            q_cap = min(ch.q_marg_math, ch.q_max, wt_cap, sm_cap, alpha_cap)
            q_cap = 0.0 if (not math.isfinite(q_cap) or q_cap <= 0.0) else q_cap
            raw_records.append((cand, tier, adv_real, ind_res, "", q_cap, gross_edge, c_lin))

        # Stage 2: exact interval-relative (s_ref, delta) concave water-filling (fsum(Q) <= AUM)
        # P0-B4-1: Represent dual price as lambda = s_ref - delta within each slack interval so
        # ultra-small impact offsets (e.g. b ~ 2e-24 < 1 ULP(slack)) NEVER collapse into slack!
        total_cap = math.fsum(rec[5] for rec in raw_records)
        if total_cap <= aum or total_cap <= 0.0:
            lam_star = 0.0
            routed_qs = [rec[5] for rec in raw_records]
        else:
            active_entries: list[tuple[int, float, float, float, float, bool]] = []
            slack_set: set[float] = set()
            for idx_r, rec in enumerate(raw_records):
                q_cap_i = rec[5]
                ind_r = rec[3]
                if q_cap_i <= 0.0 or ind_r is None:
                    continue
                ch = ind_r.chosen_sizes
                b_s = ch.b_sqrt_eff
                a_q = ch.a_quad_eff
                sl = ch.slack
                is_zero = b_s == 0.0 and a_q == 0.0
                active_entries.append((idx_r, sl, b_s, a_q, q_cap_i, is_zero))
                slack_set.add(sl)

            def _gap_at(sl: float, s_ref: float, delta: float) -> float:
                if sl == s_ref:
                    return delta
                if sl > s_ref:
                    return (sl - s_ref) + delta
                return delta - (s_ref - sl)

            def _eval_bounds_rel(s_ref: float, delta: float) -> tuple[float, float]:
                gt_parts: list[float] = []
                ge_parts: list[float] = []
                for _, sl, b_s, a_q, q_c, is_z in active_entries:
                    g = _gap_at(sl, s_ref, delta)
                    if is_z:
                        if g > 0.0:
                            gt_parts.append(q_c)
                            ge_parts.append(q_c)
                        elif g == 0.0:
                            ge_parts.append(q_c)
                    else:
                        q_v = _concave_asset_q_at_gap(gap=g, b_sqrt=b_s, a_quad=a_q, q_cap=q_c)
                        gt_parts.append(q_v)
                        ge_parts.append(q_v)
                return math.fsum(gt_parts), math.fsum(ge_parts)

            # Distinct slacks descending ending at 0.0: sum_ge(levels[k], 0.0) is non-decreasing!
            levels = [*sorted(slack_set, reverse=True), 0.0]
            lo_k = 0
            hi_k = len(levels) - 1
            while lo_k < hi_k:
                mid_k = (lo_k + hi_k) // 2
                _, s_ge_m = _eval_bounds_rel(levels[mid_k], 0.0)
                if s_ge_m >= aum:
                    hi_k = mid_k
                else:
                    lo_k = mid_k + 1

            k_hit = lo_k
            s_hit = levels[k_hit]
            s_gt_hit, s_ge_hit = _eval_bounds_rel(s_hit, 0.0)
            routed_qs = [0.0] * len(raw_records)

            if s_gt_hit <= aum <= s_ge_hit:
                # Exact tie at lambda = s_hit: split ONLY genuine exact zero-impact ties!
                lam_star = s_hit
                tied_zero_impact: list[tuple[int, float]] = []
                for idx_r, sl, b_s, a_q, q_c, is_z in active_entries:
                    if not is_z:
                        routed_qs[idx_r] = _concave_asset_q_at_gap(
                            gap=_gap_at(sl, s_hit, 0.0), b_sqrt=b_s, a_quad=a_q, q_cap=q_c
                        )
                    elif sl > s_hit:
                        routed_qs[idx_r] = q_c
                    elif sl == s_hit:
                        tied_zero_impact.append((idx_r, q_c))
                allocated_so_far = math.fsum(routed_qs)
                rem_budget = max(0.0, aum - allocated_so_far)
                if rem_budget > 0.0 and tied_zero_impact:
                    tie_total_cap = math.fsum(cap_i for _, cap_i in tied_zero_impact)
                    if tie_total_cap > 0.0:
                        fill_frac = min(1.0, rem_budget / tie_total_cap)
                        for idx_r, cap_i in tied_zero_impact:
                            routed_qs[idx_r] = cap_i * fill_frac
            else:
                # Continuous root lies strictly in open interval (levels[k_hit], levels[k_hit-1])
                s_ref = levels[k_hit - 1]
                span = s_ref - s_hit
                # P0-1 (Pass 6B): Trigger full-53-bit `(m_d, e_d)` scaled bisection for EVERY
                # subnormal or sub-subnormal `delta* < sys.float_info.min (2^-1022)` so subnormal
                # ULP quantization (`[2^-1074, 2^-1022)`) NEVER causes under-deployment!
                d_min_norm = sys.float_info.min
                d_probe = d_min_norm if d_min_norm < span else span
                s_sub_gt, _ = _eval_bounds_rel(s_ref, d_probe)

                if s_sub_gt > aum or span <= d_min_norm:
                    # Solve exact KKT root in full-53-bit `(m_d, e_d)` space (covering ALL
                    # subnormal `[2^-1074, 2^-1022)` AND sub-subnormal `< 2^-1074` offsets!).
                    def _eval_sub_scaled(m_d: float, e_d: int) -> list[tuple[int, float]]:
                        out_q: list[tuple[int, float]] = []
                        for idx_r, sl, b_s, a_q, q_c, is_z in active_entries:
                            if is_z:
                                out_q.append((idx_r, q_c if sl >= s_ref else 0.0))
                            elif sl > s_ref:
                                m_g, e_g = _add_float_and_scaled(sl - s_ref, m_d, e_d)
                                q_v = _solve_sqrt_quad_root_q_scaled(
                                    c_sqrt=b_s,
                                    c_quad=a_q,
                                    m_r=m_g,
                                    e_r=e_g,
                                    sqrt_mult=1.5,
                                    quad_mult=2.0,
                                )
                                out_q.append((idx_r, min(q_c, q_v)))
                            elif sl == s_ref:
                                q_v = _solve_sqrt_quad_root_q_scaled(
                                    c_sqrt=b_s,
                                    c_quad=a_q,
                                    m_r=m_d,
                                    e_r=e_d,
                                    sqrt_mult=1.5,
                                    quad_mult=2.0,
                                )
                                out_q.append((idx_r, min(q_c, q_v)))
                            else:
                                out_q.append((idx_r, 0.0))
                        return out_q

                    m_p, e_p = math.frexp(d_probe)
                    found_bracket = False
                    if math.fsum(q for _, q in _eval_sub_scaled(0.5, e_p)) <= aum:
                        # Root already bracketed inside `[0.5 * 2^e_p, m_p * 2^e_p]`!
                        e_lo = e_p
                        m_lo, m_hi = 0.5, m_p
                        found_bracket = True
                    else:
                        e_hi = e_p
                        e_lo = e_p - 1
                        step_e = 1
                        while e_lo > -20_000:
                            if math.fsum(q for _, q in _eval_sub_scaled(0.5, e_lo)) <= aum:
                                break
                            step_e *= 2
                            e_lo -= step_e
                        if math.fsum(q for _, q in _eval_sub_scaled(0.5, e_lo)) <= aum:
                            while e_hi - e_lo > 1:
                                e_mid = (e_lo + e_hi) // 2
                                if math.fsum(q for _, q in _eval_sub_scaled(0.5, e_mid)) <= aum:
                                    e_lo = e_mid
                                else:
                                    e_hi = e_mid
                            m_lo, m_hi = 0.5, 1.0
                            found_bracket = True

                    if found_bracket:
                        for _ in range(64):
                            m_mid = 0.5 * (m_lo + m_hi)
                            if m_mid == m_lo or m_mid == m_hi:
                                break
                            if math.fsum(q for _, q in _eval_sub_scaled(m_mid, e_lo)) <= aum:
                                m_lo = m_mid
                            else:
                                m_hi = m_mid
                        delta_approx = math.ldexp(m_lo, e_lo) if e_lo >= -1074 else 0.0
                        lam_star = max(0.0, s_ref - delta_approx)
                        for idx_r, q_v in _eval_sub_scaled(m_lo, e_lo):
                            routed_qs[idx_r] = q_v
                    else:
                        # Ultimate exact sub-ULP tie fallback (proportional across q_cap)
                        lam_star = s_ref
                        tied_sub: list[tuple[int, float]] = []
                        for idx_r, sl, b_s, a_q, q_c, is_z in active_entries:
                            if sl > s_ref:
                                routed_qs[idx_r] = (
                                    q_c
                                    if is_z
                                    else _concave_asset_q_at_gap(
                                        gap=sl - s_ref, b_sqrt=b_s, a_quad=a_q, q_cap=q_c
                                    )
                                )
                            elif sl == s_ref:
                                tied_sub.append((idx_r, q_c))
                        rem_b = max(0.0, aum - math.fsum(routed_qs))
                        cap_s = math.fsum(c_i for _, c_i in tied_sub)
                        if rem_b > 0.0 and cap_s > 0.0:
                            frac_s = min(1.0, rem_b / cap_s)
                            for idx_r, c_i in tied_sub:
                                routed_qs[idx_r] = c_i * frac_s
                else:
                    # Root lies strictly in normal-float band `[d_min_norm, span]` (full 53-bit!).
                    delta_bp_set: set[float] = {d_min_norm, span}
                    for _, sl, b_s, a_q, q_c, is_z in active_entries:
                        if is_z or sl < s_ref:
                            continue
                        d_full = 1.5 * b_s * math.sqrt(q_c) + 2.0 * a_q * q_c
                        d_sat = d_full if sl == s_ref else (d_full - (sl - s_ref))
                        if d_min_norm < d_sat < span:
                            delta_bp_set.add(d_sat)
                    delta_bps = sorted(delta_bp_set)

                    # Binary search delta_bps for first index where sum(s_ref, delta_bps[j]) >= aum
                    d_lo_i = 0
                    d_hi_i = len(delta_bps) - 1
                    while d_lo_i < d_hi_i:
                        d_mid_i = (d_lo_i + d_hi_i) // 2
                        s_dm, _ = _eval_bounds_rel(s_ref, delta_bps[d_mid_i])
                        if s_dm >= aum:
                            d_hi_i = d_mid_i
                        else:
                            d_lo_i = d_mid_i + 1

                    d_hi = delta_bps[d_lo_i]
                    d_lo = delta_bps[d_lo_i - 1] if d_lo_i > 0 else d_min_norm
                    # Exponent-halving + bisection across normal FP64 `[d_min_norm, span]`
                    for _ in range(160):
                        _, e_l = math.frexp(d_lo)
                        _, e_h = math.frexp(d_hi)
                        if e_h - e_l > 2:
                            d_mid = math.ldexp(1.0, (e_l + e_h) // 2)
                        else:
                            d_mid = 0.5 * (d_lo + d_hi)
                        if d_mid <= d_lo or d_mid >= d_hi:
                            break
                        s_mid, _ = _eval_bounds_rel(s_ref, d_mid)
                        if s_mid <= aum:
                            d_lo = d_mid
                        else:
                            d_hi = d_mid
                        if d_hi - d_lo <= 1e-15 * d_hi:
                            break
                    delta_star = d_lo
                    lam_star = max(0.0, s_ref - delta_star)
                    for idx_r, sl, b_s, a_q, q_c, is_z in active_entries:
                        if not is_z:
                            routed_qs[idx_r] = _concave_asset_q_at_gap(
                                gap=_gap_at(sl, s_ref, delta_star),
                                b_sqrt=b_s,
                                a_quad=a_q,
                                q_cap=q_c,
                            )
                        elif sl >= s_ref:
                            routed_qs[idx_r] = q_c

            # Enforce LITERAL fsum(routed_qs) <= aum (zero floating-point overhang!)
            tot_alloc = math.fsum(routed_qs)
            if tot_alloc > aum:
                if tot_alloc <= aum * (1.0 + 1e-9):
                    scale_down = aum / tot_alloc
                    routed_qs = [q * scale_down for q in routed_qs]
                else:
                    raise RuntimeError(
                        f"Water-filling AUM bound violation: allocated {tot_alloc} > AUM {aum}"
                    )
            # Symmetric ULP shave preserves exact tie symmetry while enforcing literal fsum <= aum
            shave_iters = 0
            while math.fsum(routed_qs) > aum and shave_iters < 16:
                routed_qs = [math.nextafter(q, 0.0) if q > 0.0 else 0.0 for q in routed_qs]
                shave_iters += 1
            final_tot = math.fsum(routed_qs)
            if final_tot > aum:
                raise RuntimeError(
                    f"Water-filling final AUM postcondition violated: {final_tot} > {aum}"
                )
            if final_tot < aum * (1.0 - 1e-9):
                raise RuntimeError(
                    f"Water-filling budget deployment postcondition violated: "
                    f"allocated {final_tot} << AUM {aum} (total_cap={total_cap})"
                )

        # Stage 3: build detailed per-asset assessments & compute naive forced-deployment benchmark
        assessments: list[AssetCapacityAssessment] = []
        tier_weights: dict[str, float] = {t.value: 0.0 for t in LiquidityTier}
        total_routed = 0.0
        total_surplus = 0.0
        n_routed = 0
        n_indet = 0

        # Naive signal-proportional forced deployment across positive-slack assets (ignoring cap!)
        # P2-1 (Pass 7B): Scale positive slacks by max before math.fsum to prevent OverflowError
        # on synthetic astronomical slacks (e.g. 1.2e308 + 1.2e308 > DBL_MAX)!
        pos_slacks = [
            rec[3].chosen_sizes.slack
            for rec in raw_records
            if rec[3] is not None
            and (not rec[3].size_indeterminate)
            and rec[3].side != 0
            and rec[3].chosen_sizes.slack > 0.0
        ]
        pos_slack_scale = max(pos_slacks) if pos_slacks else 0.0
        pos_slack_scaled_sum = (
            math.fsum(s / pos_slack_scale for s in pos_slacks) if pos_slack_scale > 0.0 else 0.0
        )
        forced_surplus = 0.0

        for rec, q_alloc in zip(raw_records, routed_qs, strict=True):
            cand, tier, adv_real, ind_res, indet_reason, q_cap, gross_edge, c_lin = rec
            if ind_res is None or ind_res.size_indeterminate:
                n_indet += 1
                assessments.append(
                    AssetCapacityAssessment(
                        asset_uid=cand.asset_uid,
                        symbol=cand.symbol,
                        liquidity_tier=tier,
                        adv_21d_nominal=cand.adv_21d_nominal,
                        adv_21d_real_usd=adv_real,
                        side=0,
                        status="SIZE_INDETERMINATE",
                        size_indeterminate=True,
                        indeterminate_reason=indet_reason or "SIZE_INDETERMINATE",
                        slack=0.0,
                        b_sqrt_eff=0.0,
                        a_quad_eff=0.0,
                        cap_kind_breakeven=CapKind.FINITE,
                        q_breakeven=0.0,
                        q_marg=0.0,
                        q_max=0.0,
                        q_star_rec=0.0,
                        routed_notional_base=0.0,
                        routed_weight=0.0,
                        participation_rate=0.0,
                        impact_cost_bps=0.0,
                        net_alpha_bps=0.0,
                        expected_surplus_base=0.0,
                        safety_margin=0.0,
                    )
                )
                continue

            ch = ind_res.chosen_sizes
            if pos_slack_scaled_sum > 0.0 and ind_res.side != 0 and ch.slack > 0.0:
                q_forced = aum * ((ch.slack / pos_slack_scale) / pos_slack_scaled_sum)
                net_a_forced = (
                    ch.slack - ch.b_sqrt_eff * math.sqrt(q_forced) - ch.a_quad_eff * q_forced
                )
                forced_surplus += q_forced * net_a_forced

            if tier == LiquidityTier.MICRO_ILLIQUID and not self.allow_micro_illiquid:
                status = "BLOCKED_MICRO_ILLIQUID"
            elif ind_res.side == 0 or ch.slack <= min_alpha_dec or q_cap <= 0.0:
                status = "NO_NET_EDGE"
            elif q_alloc > 0.0:
                status = "ROUTED"
                n_routed += 1
            else:
                status = "BUDGET_CONSTRAINED"

            impact_dec = (
                ch.b_sqrt_eff * math.sqrt(q_alloc) + ch.a_quad_eff * q_alloc
                if q_alloc > 0.0
                else 0.0
            )
            net_alpha_dec = (ch.slack - impact_dec) if q_alloc > 0.0 else 0.0
            surplus = q_alloc * net_alpha_dec
            weight = q_alloc / aum
            part_rate = (
                (q_alloc / float(cand.adv_21d_nominal))
                if (cand.adv_21d_nominal is not None and cand.adv_21d_nominal > 0.0)
                else 0.0
            )
            tot_cost = c_lin + impact_dec
            sm = (gross_edge / tot_cost) if (q_alloc > 0.0 and tot_cost > 0.0) else 0.0

            total_routed += q_alloc
            total_surplus += surplus
            tier_weights[tier.value] += weight

            assessments.append(
                AssetCapacityAssessment(
                    asset_uid=cand.asset_uid,
                    symbol=cand.symbol,
                    liquidity_tier=tier,
                    adv_21d_nominal=cand.adv_21d_nominal,
                    adv_21d_real_usd=adv_real,
                    side=ind_res.side if q_alloc > 0.0 else 0,
                    status=status,
                    size_indeterminate=False,
                    indeterminate_reason="",
                    slack=ch.slack,
                    b_sqrt_eff=ch.b_sqrt_eff,
                    a_quad_eff=ch.a_quad_eff,
                    cap_kind_breakeven=ch.cap_kind_breakeven,
                    q_breakeven=ch.q_breakeven_math,
                    q_marg=ch.q_marg_math,
                    q_max=ch.q_max,
                    q_star_rec=ch.q_star_rec,
                    routed_notional_base=q_alloc,
                    routed_weight=weight,
                    participation_rate=part_rate,
                    impact_cost_bps=impact_dec * 1e4,
                    net_alpha_bps=net_alpha_dec * 1e4,
                    expected_surplus_base=surplus,
                    safety_margin=sm,
                    bucci_linear_regime=(0.0 < part_rate < 1e-3),
                )
            )

        total_routed = math.fsum(a.routed_notional_base for a in assessments)
        try:
            total_surplus = math.fsum(a.expected_surplus_base for a in assessments)
        except OverflowError:
            total_surplus = sum(a.expected_surplus_base for a in assessments)
        util = total_routed / aum
        routed_port_bps = (total_surplus / aum) * 1e4
        routed_dep_bps = ((total_surplus / total_routed) * 1e4) if total_routed > 0.0 else 0.0
        forced_port_bps = (forced_surplus / aum) * 1e4

        return CapacityRoutingResult(
            target_aum_base=aum,
            total_routed_notional_base=total_routed,
            utilization_ratio=util,
            unallocated_cash_ratio=max(0.0, 1.0 - util),
            routed_portfolio_net_alpha_bps=routed_port_bps,
            routed_deployed_net_alpha_bps=routed_dep_bps,
            total_expected_surplus_base=total_surplus,
            forced_full_deployment_net_alpha_bps=forced_port_bps,
            forced_full_deployment_surplus_base=forced_surplus,
            marginal_shadow_alpha_bps=lam_star * 1e4,
            n_routed_assets=n_routed,
            n_indeterminate_assets=n_indet,
            tier_allocated_weights=tier_weights,
            assessments=tuple(assessments),
        )

    def compare_aum_tiers(
        self,
        candidates: Sequence[CapacityCandidateAsset],
        aum_grid: Sequence[float] = CANONICAL_AUM_TIERS_USD,
        *,
        portfolio_decision_ts_ns: int | None = None,
    ) -> AUMCapacityComparisonReport:
        """Compare exact routed & forced net alpha across increasing AUM tiers (`$100k`..`$50B`)."""
        grid = tuple(float(assert_finite_fp64(a, "aum")) for a in aum_grid)
        if len(grid) < 2:
            raise ValueError("aum_grid must contain at least 2 AUM points")
        for i in range(len(grid) - 1):
            if grid[i] <= 0.0 or grid[i] >= grid[i + 1]:
                raise ValueError(f"aum_grid must be strictly positive and increasing, got {grid}")

        results: dict[float, CapacityRoutingResult] = {}
        routed_bps: list[float] = []
        forced_bps: list[float] = []
        utils: list[float] = []
        for aum in grid:
            r = self.route_capital(
                candidates, aum, portfolio_decision_ts_ns=portfolio_decision_ts_ns
            )
            results[aum] = r
            routed_bps.append(r.routed_portfolio_net_alpha_bps)
            forced_bps.append(r.forced_full_deployment_net_alpha_bps)
            utils.append(r.utilization_ratio)

        tol = 1e-9
        mono_routed = all(
            routed_bps[i] >= routed_bps[i + 1] - tol for i in range(len(routed_bps) - 1)
        )
        mono_forced = all(
            forced_bps[i] >= forced_bps[i + 1] - tol for i in range(len(forced_bps) - 1)
        )
        return AUMCapacityComparisonReport(
            aum_grid=grid,
            results_by_aum=results,
            routed_net_alpha_bps_by_aum=tuple(routed_bps),
            forced_net_alpha_bps_by_aum=tuple(forced_bps),
            utilization_by_aum=tuple(utils),
            is_monotonically_degrading_routed=mono_routed,
            is_monotonically_degrading_forced=mono_forced,
            agile_vs_giant_spread_routed_bps=routed_bps[0] - routed_bps[-1],
            agile_vs_giant_spread_forced_bps=forced_bps[0] - forced_bps[-1],
        )

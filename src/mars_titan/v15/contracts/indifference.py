"""V15 FP64 IndifferenceBounds: FX_out/FX_in, Carry/Borrow, Raw vs Hedged & 3-Size Separation.

Implements §12.7 #2 (L631-648, Astra Pass #2-#5 P0-2 closure):
  - Explicit currency/FX contract (`FX_HEDGED_FROZEN` vs `UNHEDGED_SEPARATE_EXIT_FX`,
    ex-ante scenario FX vs ex-post realized FX, `LOCAL_PRIMARY_CCY` vs `BASE_PORTFOLIO_CCY`).
  - Both sides (`LONG d=+1`, `SHORT d=-1`) with each side's own signed conservative return
    estimate and instrument-specific carry (equity short borrow on EVERY leg with `q_leg < 0`,
    including hedge legs when `-d * beta_t < 0` for both `beta_t > 0` and `beta_t < 0`!;
    perp funding / futures carry on derivative legs).
  - Exact Raw equilibrium (`100 -> 80` witness under `FX_in=1.0, FX_out=0.8` unhedged local).
  - Exact Hedged joint equilibrium (`residual <= 1e-12`) separating `projected_gross_exit_price`
    (`112.0`) from `hedged_economic_equivalent_price` (`102.0`, NEVER `RAW_ENTRY_LIMIT`!).
  - Exact economic separation of 3 sizes:
      1. Total break-even `Q_breakeven` (`S(Q) = 0`: `1.0` for `slack=b=1, a=0`)
      2. Marginal optimum `Q_marg` (`S'(Q) = 0`: `4/9` for `slack=b=1, a=0`)
      3. Hard operational cap `Q_max` and risk-adjusted `q_star_rec <= min(Q_marg, Q_max)`
    with `CapKind.UNBOUNDED_ZERO_IMPACT` when `slack > 0, a = b = 0` (encoding `0.0` on wire,
    never `+Inf`!) and fail-closed `SIZE_INDETERMINATE` when required inputs are absent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from mars_titan.v15.contracts.types import (
    CapKind,
    FxMode,
    InstrumentType,
    LiquidityOrigin,
    RawReturnCurrency,
    ReturnKind,
    assert_finite_fp64,
)

__all__ = [
    "EQUITY_BORROW_INSTRUMENTS",
    "FUNDING_CARRY_INSTRUMENTS",
    "CapacitySizes",
    "HedgeLegSpec",
    "IndifferenceBoundsInput",
    "IndifferenceBoundsResult",
    "compute_capacity_sizes",
    "compute_indifference_bounds",
    "compute_leg_carry_rate",
    "verify_joint_equilibrium_residual",
]

EQUITY_BORROW_INSTRUMENTS: frozenset[InstrumentType] = frozenset(
    {
        InstrumentType.SINGLE_STOCK_US,
        InstrumentType.SINGLE_STOCK_CN,
        InstrumentType.INDEX_ETF_HEDGE,
        InstrumentType.CRYPTO_SPOT,
    }
)
FUNDING_CARRY_INSTRUMENTS: frozenset[InstrumentType] = frozenset(
    {
        InstrumentType.CRYPTO_PERP,
        InstrumentType.INDEX_FUTURE_HEDGE,
    }
)


def compute_leg_carry_rate(
    instrument_type: InstrumentType,
    leg_sign: int,
    *,
    holding_years: float,
    stock_borrow_rate_annual: float | None = None,
    perp_funding_rate_annual: float | None = None,
) -> float | None:
    """Compute dimensionless carry cost rate (>0 = cost paid by position) over `holding_years`.

    Returns `None` when a short equity leg lacks a known borrow rate (triggering
    fail-closed `SIZE_INDETERMINATE[MISSING_SHORT_CARRY]`).
    """
    if leg_sign not in (-1, 0, 1):
        raise ValueError(f"leg_sign must be -1, 0, or +1, got {leg_sign}")
    dt_y = assert_finite_fp64(holding_years, "holding_years")
    if dt_y < 0.0:
        raise ValueError(f"holding_years must be >= 0, got {dt_y}")
    if leg_sign == 0:
        return 0.0

    if instrument_type in FUNDING_CARRY_INSTRUMENTS:
        if perp_funding_rate_annual is None:
            return None
        fr = assert_finite_fp64(perp_funding_rate_annual, "perp_funding_rate_annual")
        # Positive funding rate is paid by longs (+1) and received by shorts (-1)
        return float(leg_sign) * fr * dt_y

    if instrument_type in EQUITY_BORROW_INSTRUMENTS:
        if leg_sign < 0:
            if stock_borrow_rate_annual is None:
                return None
            br = assert_finite_fp64(stock_borrow_rate_annual, "stock_borrow_rate_annual")
            if br < 0.0:
                raise ValueError(f"stock_borrow_rate_annual must be >= 0, got {br}")
            return br * dt_y
        return 0.0

    # CRSP_PORTFOLIO_1926 has no executable borrow market
    return None if leg_sign < 0 else 0.0


@dataclass(frozen=True, slots=True)
class HedgeLegSpec:
    """Live hedge leg specification required whenever `beta_t != 0` (§12.7 #2 Case B)."""

    hedge_currency_id: int
    instrument_type: InstrumentType
    p_mid_hedge: float
    p_in_hedge: float
    r_mkt_scen: float
    fx_in_hedge: float = 1.0
    fx_out_scen_hedge: float = 1.0
    contract_mult_hedge: float = 1.0
    c_entry_spread_hedge: float = 0.0
    c_exit_spread_hedge: float = 0.0
    c_exit_impact_hedge: float = 0.0
    c_fixed_fee_hedge: float = 0.0
    fx_hedge_cost_hedge: float = 0.0
    stock_borrow_rate_annual: float | None = None
    perp_funding_rate_annual: float | None = None
    adv_base_hedge: float | None = None
    sigma_daily_hedge: float = 0.0
    y_impact_hedge: float = 0.0
    eta_quad_hedge: float = 0.0
    phi_max_hedge: float = 0.10
    liquidity_origin: LiquidityOrigin = LiquidityOrigin.REAL_DOLLAR_VOL
    fx_out_realized_hedge: float | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.hedge_currency_id, bool)
            or not isinstance(self.hedge_currency_id, int)
            or not (0 <= self.hedge_currency_id <= 65535)
        ):
            raise TypeError(
                f"hedge_currency_id must be non-bool uint16 int, got "
                f"{type(self.hedge_currency_id).__name__} ({self.hedge_currency_id!r})"
            )
        if not isinstance(self.instrument_type, InstrumentType):
            raise TypeError("hedge instrument_type must be InstrumentType")
        if assert_finite_fp64(self.p_mid_hedge, "p_mid_hedge") <= 0.0:
            raise ValueError("p_mid_hedge must be > 0")
        if assert_finite_fp64(self.p_in_hedge, "p_in_hedge") <= 0.0:
            raise ValueError("p_in_hedge must be > 0")
        assert_finite_fp64(self.r_mkt_scen, "r_mkt_scen")
        if assert_finite_fp64(self.fx_in_hedge, "fx_in_hedge") <= 0.0:
            raise ValueError("fx_in_hedge must be > 0")
        if assert_finite_fp64(self.fx_out_scen_hedge, "fx_out_scen_hedge") <= 0.0:
            raise ValueError("fx_out_scen_hedge must be > 0")
        if assert_finite_fp64(self.contract_mult_hedge, "contract_mult_hedge") <= 0.0:
            raise ValueError("contract_mult_hedge must be > 0")
        for nm in (
            "c_entry_spread_hedge",
            "c_exit_spread_hedge",
            "c_exit_impact_hedge",
            "c_fixed_fee_hedge",
            "fx_hedge_cost_hedge",
            "sigma_daily_hedge",
            "y_impact_hedge",
            "eta_quad_hedge",
            "phi_max_hedge",
        ):
            val = assert_finite_fp64(getattr(self, nm), nm)
            if val < 0.0:
                raise ValueError(f"{nm} must be >= 0, got {val}")
        if self.adv_base_hedge is not None:
            if assert_finite_fp64(self.adv_base_hedge, "adv_base_hedge") <= 0.0:
                raise ValueError("adv_base_hedge must be > 0 when provided")
        if self.fx_out_realized_hedge is not None:
            if assert_finite_fp64(self.fx_out_realized_hedge, "fx_out_realized_hedge") <= 0.0:
                raise ValueError("fx_out_realized_hedge must be > 0 when provided")


@dataclass(frozen=True, slots=True)
class CapacitySizes:
    """Exact separation of Q_breakeven vs Q_marg vs Q_max vs q_star_rec (§12.7 #2 L639-648)."""

    slack: float
    b_sqrt_eff: float
    a_quad_eff: float
    cap_kind_breakeven: CapKind
    q_breakeven_wire: float  # 0.0 when UNBOUNDED_ZERO_IMPACT (NEVER +Inf in wire bytes!)
    cap_kind_marg: CapKind
    q_marg_wire: float  # 0.0 when UNBOUNDED_ZERO_IMPACT
    q_max: float
    q_star_rec: float

    @property
    def q_breakeven_math(self) -> float:
        return (
            math.inf
            if self.cap_kind_breakeven == CapKind.UNBOUNDED_ZERO_IMPACT
            else self.q_breakeven_wire
        )

    @property
    def q_marg_math(self) -> float:
        return math.inf if self.cap_kind_marg == CapKind.UNBOUNDED_ZERO_IMPACT else self.q_marg_wire


def compute_capacity_sizes(
    *,
    slack: float,
    b_sqrt_eff: float,
    a_quad_eff: float,
    q_participation_cap: float = math.inf,
    q_book_cap: float = math.inf,
    q_risk_cap: float = math.inf,
    requested_risk_notional: float | None = None,
) -> CapacitySizes:
    """Solve exact total break-even Q_breakeven, marginal optimum Q_marg, Q_max, and q_star_rec.

    Total expected surplus:  S(Q)  = Q * (slack - b*sqrt(Q) - a*Q)
    Marginal surplus:        S'(Q) = slack - (3/2)*b*sqrt(Q) - 2*a*Q

    Mandatory verification witness (§12.7 L645):
      slack = 1.0, b = 1.0, a = 0.0  =>  Q_breakeven = 1.0,  Q_marg = 4/9 = 0.444444444...
    """
    sl = assert_finite_fp64(slack, "slack")
    b = assert_finite_fp64(b_sqrt_eff, "b_sqrt_eff")
    a = assert_finite_fp64(a_quad_eff, "a_quad_eff")
    if b < 0.0:
        raise ValueError(f"b_sqrt_eff must be >= 0, got {b}")
    if a < 0.0:
        raise ValueError(f"a_quad_eff must be >= 0, got {a}")

    if sl <= 0.0:
        cap_be = CapKind.FINITE
        q_be_wire = 0.0
        q_be_eff = 0.0
        cap_mg = CapKind.FINITE
        q_mg_wire = 0.0
        q_mg_eff = 0.0
    elif a == 0.0 and b == 0.0:
        cap_be = CapKind.UNBOUNDED_ZERO_IMPACT
        q_be_wire = 0.0
        q_be_eff = math.inf
        cap_mg = CapKind.UNBOUNDED_ZERO_IMPACT
        q_mg_wire = 0.0
        q_mg_eff = math.inf
    else:
        # 11A-P1-2: Use overflow/underflow-safe math.hypot AND map non-finite q_be_eff / q_mg_eff
        # to CapKind.UNBOUNDED_ZERO_IMPACT with wire value 0.0 so tiny positive b_eff (e.g. 1e-200)
        # NEVER emits +inf into finite-only MT15 wire payloads!
        denom_be = b + math.hypot(b, 2.0 * math.sqrt(a * sl))
        s_be = (2.0 * sl) / denom_be if denom_be > 0.0 else math.inf
        q_be_eff = s_be * s_be if math.isfinite(s_be) else math.inf
        if math.isfinite(q_be_eff):
            cap_be = CapKind.FINITE
            q_be_wire = q_be_eff
        else:
            cap_be = CapKind.UNBOUNDED_ZERO_IMPACT
            q_be_eff = math.inf
            q_be_wire = 0.0

        b_m = 1.5 * b
        denom_mg = b_m + math.hypot(b_m, math.sqrt(8.0 * a * sl))
        s_mg = (2.0 * sl) / denom_mg if denom_mg > 0.0 else math.inf
        q_mg_eff = s_mg * s_mg if math.isfinite(s_mg) else math.inf
        if math.isfinite(q_mg_eff):
            cap_mg = CapKind.FINITE
            q_mg_wire = q_mg_eff
        else:
            cap_mg = CapKind.UNBOUNDED_ZERO_IMPACT
            q_mg_eff = math.inf
            q_mg_wire = 0.0

    for nm, cap_v in (
        ("q_participation_cap", q_participation_cap),
        ("q_book_cap", q_book_cap),
        ("q_risk_cap", q_risk_cap),
    ):
        if math.isnan(cap_v) or cap_v < 0.0:
            raise ValueError(f"{nm} must be >= 0 (or +inf), got {cap_v!r}")

    q_max_raw = min(q_be_eff, q_participation_cap, q_book_cap, q_risk_cap)
    # Operational Q_max must be finite when finite risk/book/participation caps apply;
    # if truly unbounded on all caps, wire representation still rejects +Inf upstream.
    q_max = 0.0 if q_max_raw <= 0.0 else float(q_max_raw)

    upper_rec = min(q_mg_eff, q_max)
    if requested_risk_notional is None:
        q_rec = upper_rec if math.isfinite(upper_rec) else 0.0
    else:
        req = assert_finite_fp64(requested_risk_notional, "requested_risk_notional")
        if req < 0.0:
            raise ValueError(f"requested_risk_notional must be >= 0, got {req}")
        q_rec = min(req, upper_rec)

    return CapacitySizes(
        slack=max(0.0, sl),
        b_sqrt_eff=b,
        a_quad_eff=a,
        cap_kind_breakeven=cap_be,
        q_breakeven_wire=0.0 if q_be_wire == 0.0 else q_be_wire,
        cap_kind_marg=cap_mg,
        q_marg_wire=0.0 if q_mg_wire == 0.0 else q_mg_wire,
        q_max=0.0 if q_max == 0.0 else q_max,
        q_star_rec=0.0 if q_rec == 0.0 else q_rec,
    )


@dataclass(frozen=True, slots=True)
class IndifferenceBoundsInput:
    """Complete FP64 economic contract inputs for `compute_indifference_bounds` (§12.7 #2)."""

    base_currency_id: int
    primary_currency_id: int
    primary_instrument_type: InstrumentType
    return_kind: ReturnKind
    raw_return_currency: RawReturnCurrency
    fx_mode: FxMode
    p_mid_primary: float
    p_ask_primary: float
    p_bid_primary: float
    r_hat_cons_long: float
    r_hat_cons_short: float
    reference_notional_base: float
    holding_years: float = 1.0 / 252.0
    beta_t: float = 0.0
    fx_in_primary: float = 1.0
    fx_out_scen_primary: float = 1.0
    fx_out_realized_primary: float | None = None
    contract_mult_primary: float = 1.0
    c_entry_spread_primary: float = 0.0
    c_exit_spread_primary: float = 0.0
    c_exit_impact_primary: float = 0.0
    c_fixed_fee_primary: float = 0.0
    fx_hedge_cost_primary: float = 0.0
    delta_hurdle: float = 0.0
    stock_borrow_rate_primary_annual: float | None = None
    perp_funding_rate_primary_annual: float | None = None
    adv_base_primary: float | None = None
    sigma_daily_primary: float = 0.0
    y_impact_primary: float = 0.0
    eta_quad_primary: float = 0.0
    phi_max_primary: float = 0.10
    q_book_cap: float = 1e12
    q_risk_cap: float = 1e12
    requested_risk_notional: float | None = None
    liquidity_origin_primary: LiquidityOrigin = LiquidityOrigin.REAL_DOLLAR_VOL
    is_intraday_order: bool = False
    has_l1_l2_book: bool = True
    hedge_leg: HedgeLegSpec | None = None

    def __post_init__(self) -> None:
        # 11A-P1-1: Strictly validate boolean gates and non-bool uint16 currency IDs!
        if not isinstance(self.is_intraday_order, bool):
            raise TypeError(
                f"is_intraday_order must be bool, got "
                f"{type(self.is_intraday_order).__name__} ({self.is_intraday_order!r}) (11A-P1-1)"
            )
        if not isinstance(self.has_l1_l2_book, bool):
            raise TypeError(
                f"has_l1_l2_book must be bool, got "
                f"{type(self.has_l1_l2_book).__name__} ({self.has_l1_l2_book!r}) (11A-P1-1)"
            )
        for ccy_nm in ("base_currency_id", "primary_currency_id"):
            ccy_v = getattr(self, ccy_nm)
            if isinstance(ccy_v, bool) or not isinstance(ccy_v, int) or not (0 <= ccy_v <= 65535):
                raise TypeError(
                    f"{ccy_nm} must be non-bool uint16 int, got {type(ccy_v).__name__} ({ccy_v!r})"
                )
        if assert_finite_fp64(self.p_mid_primary, "p_mid_primary") <= 0.0:
            raise ValueError("p_mid_primary must be > 0")
        if assert_finite_fp64(self.p_ask_primary, "p_ask_primary") <= 0.0:
            raise ValueError("p_ask_primary must be > 0")
        if assert_finite_fp64(self.p_bid_primary, "p_bid_primary") <= 0.0:
            raise ValueError("p_bid_primary must be > 0")
        if self.p_bid_primary > self.p_ask_primary:
            raise ValueError(
                f"crossed quote: p_bid_primary ({self.p_bid_primary}) "
                f"> p_ask_primary ({self.p_ask_primary})"
            )
        assert_finite_fp64(self.r_hat_cons_long, "r_hat_cons_long")
        assert_finite_fp64(self.r_hat_cons_short, "r_hat_cons_short")
        if assert_finite_fp64(self.reference_notional_base, "reference_notional_base") <= 0.0:
            raise ValueError("reference_notional_base must be > 0")
        if assert_finite_fp64(self.holding_years, "holding_years") < 0.0:
            raise ValueError("holding_years must be >= 0")
        assert_finite_fp64(self.beta_t, "beta_t")
        if assert_finite_fp64(self.fx_in_primary, "fx_in_primary") <= 0.0:
            raise ValueError("fx_in_primary must be > 0")
        if assert_finite_fp64(self.fx_out_scen_primary, "fx_out_scen_primary") <= 0.0:
            raise ValueError("fx_out_scen_primary must be > 0")
        if assert_finite_fp64(self.contract_mult_primary, "contract_mult_primary") <= 0.0:
            raise ValueError("contract_mult_primary must be > 0")
        if self.fx_out_realized_primary is not None:
            if assert_finite_fp64(self.fx_out_realized_primary, "fx_out_realized_primary") <= 0.0:
                raise ValueError("fx_out_realized_primary must be > 0")
        for nm in (
            "c_entry_spread_primary",
            "c_exit_spread_primary",
            "c_exit_impact_primary",
            "c_fixed_fee_primary",
            "fx_hedge_cost_primary",
            "delta_hurdle",
            "sigma_daily_primary",
            "y_impact_primary",
            "eta_quad_primary",
            "phi_max_primary",
            "q_book_cap",
            "q_risk_cap",
        ):
            val = assert_finite_fp64(getattr(self, nm), nm)
            if val < 0.0:
                raise ValueError(f"{nm} must be >= 0, got {val}")
        if self.adv_base_primary is not None:
            if assert_finite_fp64(self.adv_base_primary, "adv_base_primary") <= 0.0:
                raise ValueError("adv_base_primary must be > 0 when provided")


@dataclass(frozen=True, slots=True)
class IndifferenceBoundsResult:
    """Complete FP64 output of `compute_indifference_bounds`."""

    side: int  # +1 LONG, -1 SHORT, 0 NEITHER_VIABLE
    p_indiff_long: float
    p_indiff_short: float
    long_viable: bool
    short_viable: bool
    price_tag: str  # "RAW_ENTRY_LIMIT" or "HEDGED_ECONOMIC_EQUIVALENT_PRICE"
    projected_gross_exit_price_long: float
    projected_gross_exit_price_short: float
    hedged_economic_equivalent_price_long: float | None
    hedged_economic_equivalent_price_short: float | None
    c_lin_eff_long: float
    c_lin_eff_short: float
    long_sizes: CapacitySizes
    short_sizes: CapacitySizes
    chosen_sizes: CapacitySizes
    size_indeterminate: bool
    indeterminate_reason: str
    equilibrium_residual_long: float
    equilibrium_residual_short: float
    long_carry_missing: bool = False
    short_carry_missing: bool = False


def verify_joint_equilibrium_residual(
    *,
    side: int,
    p_in_primary: float,
    p_out_primary: float,
    fx_in_primary: float,
    fx_out_scen_primary: float,
    mult_primary: float,
    reference_notional_base: float,
    total_post_cost_rate: float,
    beta_t: float = 0.0,
    p_in_hedge: float = 1.0,
    p_out_hedge: float = 1.0,
    fx_in_hedge: float = 1.0,
    fx_out_scen_hedge: float = 1.0,
    mult_hedge: float = 1.0,
) -> float:
    """Directly evaluate the joint two-leg economic equilibrium residual (§12.7 L637) in FP64."""
    if p_in_primary <= 0.0:
        raise ValueError(f"p_in_primary must be > 0, got {p_in_primary}")
    d = float(side)
    n_ref = float(reference_notional_base)
    q_i = d * n_ref / (p_in_primary * mult_primary * fx_in_primary)
    pnl_i = (
        q_i * mult_primary * (p_out_primary * fx_out_scen_primary - p_in_primary * fx_in_primary)
    )
    pnl_m = 0.0
    if beta_t != 0.0:
        q_m = -d * beta_t * n_ref / (p_in_hedge * mult_hedge * fx_in_hedge)
        pnl_m = q_m * mult_hedge * (p_out_hedge * fx_out_scen_hedge - p_in_hedge * fx_in_hedge)
    return (pnl_i + pnl_m - total_post_cost_rate * n_ref) / n_ref


def compute_indifference_bounds(inp: IndifferenceBoundsInput) -> IndifferenceBoundsResult:
    """Compute unified FP64 raw or hedged indifference entry limits & 3-tier capacity bounds."""
    is_hedged = inp.beta_t != 0.0 or inp.return_kind == ReturnKind.BETA_HEDGED_SIMPLE
    if inp.beta_t == 0.0:
        # §12.7: beta == 0 omits hedge leg even if a stale HedgeLegSpec was passed
        is_hedged = False

    def _indeterminate_result(reason: str) -> IndifferenceBoundsResult:
        zero_sz = CapacitySizes(
            slack=0.0,
            b_sqrt_eff=0.0,
            a_quad_eff=0.0,
            cap_kind_breakeven=CapKind.FINITE,
            q_breakeven_wire=0.0,
            cap_kind_marg=CapKind.FINITE,
            q_marg_wire=0.0,
            q_max=0.0,
            q_star_rec=0.0,
        )
        return IndifferenceBoundsResult(
            side=0,
            p_indiff_long=0.0,
            p_indiff_short=0.0,
            long_viable=False,
            short_viable=False,
            price_tag="HEDGED_ECONOMIC_EQUIVALENT_PRICE" if is_hedged else "RAW_ENTRY_LIMIT",
            projected_gross_exit_price_long=inp.p_mid_primary,
            projected_gross_exit_price_short=inp.p_mid_primary,
            hedged_economic_equivalent_price_long=None,
            hedged_economic_equivalent_price_short=None,
            c_lin_eff_long=0.0,
            c_lin_eff_short=0.0,
            long_sizes=zero_sz,
            short_sizes=zero_sz,
            chosen_sizes=zero_sz,
            size_indeterminate=True,
            indeterminate_reason=reason,
            equilibrium_residual_long=0.0,
            equilibrium_residual_short=0.0,
        )

    if is_hedged and inp.hedge_leg is None:
        return _indeterminate_result("MISSING_HEDGE_LEG")

    # Compute instrument-specific carry on primary leg PER SIDE (P0-12: NEVER default unknown to 0!)
    carry_prim_long = compute_leg_carry_rate(
        inp.primary_instrument_type,
        +1,
        holding_years=inp.holding_years,
        stock_borrow_rate_annual=inp.stock_borrow_rate_primary_annual,
        perp_funding_rate_annual=inp.perp_funding_rate_primary_annual,
    )
    carry_prim_short = compute_leg_carry_rate(
        inp.primary_instrument_type,
        -1,
        holding_years=inp.holding_years,
        stock_borrow_rate_annual=inp.stock_borrow_rate_primary_annual,
        perp_funding_rate_annual=inp.perp_funding_rate_primary_annual,
    )

    zero_sz = CapacitySizes(
        slack=0.0,
        b_sqrt_eff=0.0,
        a_quad_eff=0.0,
        cap_kind_breakeven=CapKind.FINITE,
        q_breakeven_wire=0.0,
        cap_kind_marg=CapKind.FINITE,
        q_marg_wire=0.0,
        q_max=0.0,
        q_star_rec=0.0,
    )

    # Effective scenario FX ratio for primary leg
    fx_out_prim = (
        inp.fx_in_primary if inp.fx_mode == FxMode.FX_HEDGED_FROZEN else inp.fx_out_scen_primary
    )
    rho_fx_i = (
        fx_out_prim / inp.fx_in_primary
        if (
            inp.raw_return_currency == RawReturnCurrency.LOCAL_PRIMARY_CCY
            and inp.fx_mode == FxMode.UNHEDGED_SEPARATE_EXIT_FX
        )
        else 1.0
    )

    c_base_prim = (
        inp.c_exit_spread_primary
        + inp.c_exit_impact_primary
        + inp.c_fixed_fee_primary
        + inp.fx_hedge_cost_primary
    )

    long_carry_missing = carry_prim_long is None
    short_carry_missing = carry_prim_short is None

    if not is_hedged:
        h_leg = None
        p_out_long = inp.p_mid_primary * (1.0 + inp.r_hat_cons_long)
        p_out_short = inp.p_mid_primary * (1.0 + inp.r_hat_cons_short)
        eff_fx_out_check = inp.fx_in_primary * rho_fx_i
        exp_ret_long_base = rho_fx_i * (1.0 + inp.r_hat_cons_long) - 1.0
        exp_ret_short_base = rho_fx_i * (1.0 + inp.r_hat_cons_short) - 1.0

        if not long_carry_missing:
            if carry_prim_long is None:
                raise RuntimeError(
                    "carry_prim_long unexpectedly None when long_carry_missing is False"
                )
            c_post_long = c_base_prim + carry_prim_long + inp.delta_hurdle
            if 1.0 + c_post_long <= 0.0:
                raise ValueError(f"invalid 1 + c_post_long = {1.0 + c_post_long} <= 0")
            p_indiff_long = (inp.p_mid_primary * rho_fx_i * (1.0 + inp.r_hat_cons_long)) / (
                1.0 + c_post_long
            )
            res_long = (
                0.0
                if p_indiff_long <= 0.0
                else verify_joint_equilibrium_residual(
                    side=+1,
                    p_in_primary=p_indiff_long,
                    p_out_primary=p_out_long,
                    fx_in_primary=inp.fx_in_primary,
                    fx_out_scen_primary=eff_fx_out_check,
                    mult_primary=inp.contract_mult_primary,
                    reference_notional_base=inp.reference_notional_base,
                    total_post_cost_rate=c_post_long,
                )
            )
            c_lin_long = inp.c_entry_spread_primary + c_base_prim + carry_prim_long
            slack_long = max(0.0, (+1.0) * exp_ret_long_base - inp.delta_hurdle - c_lin_long)
        else:
            p_indiff_long = float("nan")
            res_long = float("nan")
            c_lin_long = float("nan")
            slack_long = 0.0

        if not short_carry_missing:
            if carry_prim_short is None:
                raise RuntimeError(
                    "carry_prim_short unexpectedly None when short_carry_missing is False"
                )
            c_post_short = c_base_prim + carry_prim_short + inp.delta_hurdle
            if c_post_short >= 1.0:
                raise ValueError(f"c_post_short ({c_post_short}) must be < 1.0")
            p_indiff_short = (inp.p_mid_primary * rho_fx_i * (1.0 + inp.r_hat_cons_short)) / (
                1.0 - c_post_short
            )
            res_short = (
                0.0
                if p_indiff_short <= 0.0
                else verify_joint_equilibrium_residual(
                    side=-1,
                    p_in_primary=p_indiff_short,
                    p_out_primary=p_out_short,
                    fx_in_primary=inp.fx_in_primary,
                    fx_out_scen_primary=eff_fx_out_check,
                    mult_primary=inp.contract_mult_primary,
                    reference_notional_base=inp.reference_notional_base,
                    total_post_cost_rate=c_post_short,
                )
            )
            c_lin_short = inp.c_entry_spread_primary + c_base_prim + carry_prim_short
            slack_short = max(0.0, (-1.0) * exp_ret_short_base - inp.delta_hurdle - c_lin_short)
        else:
            p_indiff_short = float("nan")
            res_short = float("nan")
            c_lin_short = float("nan")
            slack_short = 0.0

        hedged_equiv_long = None
        hedged_equiv_short = None
        price_tag = "RAW_ENTRY_LIMIT"
    else:
        if inp.hedge_leg is None:
            raise RuntimeError("inp.hedge_leg unexpectedly None when is_hedged is True")
        h_leg = inp.hedge_leg
        abs_beta = abs(inp.beta_t)

        # Sign of hedge leg: q_m has sign(-d * beta_t)
        sign_hedge_for_long = -1 if inp.beta_t > 0.0 else +1
        sign_hedge_for_short = +1 if inp.beta_t > 0.0 else -1
        carry_hedge_long = compute_leg_carry_rate(
            h_leg.instrument_type,
            sign_hedge_for_long,
            holding_years=inp.holding_years,
            stock_borrow_rate_annual=h_leg.stock_borrow_rate_annual,
            perp_funding_rate_annual=h_leg.perp_funding_rate_annual,
        )
        carry_hedge_short = compute_leg_carry_rate(
            h_leg.instrument_type,
            sign_hedge_for_short,
            holding_years=inp.holding_years,
            stock_borrow_rate_annual=h_leg.stock_borrow_rate_annual,
            perp_funding_rate_annual=h_leg.perp_funding_rate_annual,
        )
        long_carry_missing = long_carry_missing or (carry_hedge_long is None)
        short_carry_missing = short_carry_missing or (carry_hedge_short is None)

        fx_out_h = (
            h_leg.fx_in_hedge if inp.fx_mode == FxMode.FX_HEDGED_FROZEN else h_leg.fx_out_scen_hedge
        )
        rho_fx_h = fx_out_h / h_leg.fx_in_hedge
        p_out_h = h_leg.p_mid_hedge * (1.0 + h_leg.r_mkt_scen)
        hedge_ret_base = (p_out_h * rho_fx_h) / h_leg.p_in_hedge - 1.0

        c_base_hedge = abs_beta * (
            h_leg.c_entry_spread_hedge
            + h_leg.c_exit_spread_hedge
            + h_leg.c_exit_impact_hedge
            + h_leg.c_fixed_fee_hedge
            + h_leg.fx_hedge_cost_hedge
        )
        # Projected GROSS exit price of primary stock = P_mid * (1 + beta * r_mkt + r_resid_cons)
        p_out_long = inp.p_mid_primary * (1.0 + inp.beta_t * h_leg.r_mkt_scen + inp.r_hat_cons_long)
        p_out_short = inp.p_mid_primary * (
            1.0 + inp.beta_t * h_leg.r_mkt_scen + inp.r_hat_cons_short
        )
        pnl_h_long_ratio = -inp.beta_t * hedge_ret_base
        pnl_h_short_ratio = inp.beta_t * hedge_ret_base
        fx_ratio_prim_eff = fx_out_prim / inp.fx_in_primary

        if not long_carry_missing:
            if carry_prim_long is None or carry_hedge_long is None:
                raise RuntimeError("hedged long carry rate unexpectedly None")
            c_post_long = (
                c_base_prim
                + carry_prim_long
                + c_base_hedge
                + abs_beta * carry_hedge_long
                + inp.delta_hurdle
            )
            denom_long = 1.0 - pnl_h_long_ratio + c_post_long
            if denom_long <= 0.0:
                raise ValueError(f"hedged long denominator <= 0: {denom_long}")
            p_indiff_long = (p_out_long * fx_ratio_prim_eff) / denom_long
            res_long = (
                0.0
                if p_indiff_long <= 0.0
                else verify_joint_equilibrium_residual(
                    side=+1,
                    p_in_primary=p_indiff_long,
                    p_out_primary=p_out_long,
                    fx_in_primary=inp.fx_in_primary,
                    fx_out_scen_primary=fx_out_prim,
                    mult_primary=inp.contract_mult_primary,
                    reference_notional_base=inp.reference_notional_base,
                    total_post_cost_rate=c_post_long,
                    beta_t=inp.beta_t,
                    p_in_hedge=h_leg.p_in_hedge,
                    p_out_hedge=p_out_h,
                    fx_in_hedge=h_leg.fx_in_hedge,
                    fx_out_scen_hedge=fx_out_h,
                    mult_hedge=h_leg.contract_mult_hedge,
                )
            )
            c_lin_long = (
                inp.c_entry_spread_primary
                + c_base_prim
                + carry_prim_long
                + c_base_hedge
                + abs_beta * carry_hedge_long
            )
            net_hedged_ret_long = (
                p_out_long * fx_ratio_prim_eff / inp.p_mid_primary - 1.0
            ) + pnl_h_long_ratio
            slack_long = max(0.0, net_hedged_ret_long - inp.delta_hurdle - c_lin_long)
        else:
            p_indiff_long = float("nan")
            res_long = float("nan")
            c_lin_long = float("nan")
            slack_long = 0.0

        if not short_carry_missing:
            if carry_prim_short is None or carry_hedge_short is None:
                raise RuntimeError("hedged short carry rate unexpectedly None")
            c_post_short = (
                c_base_prim
                + carry_prim_short
                + c_base_hedge
                + abs_beta * carry_hedge_short
                + inp.delta_hurdle
            )
            denom_short = 1.0 + pnl_h_short_ratio - c_post_short
            if denom_short <= 0.0:
                raise ValueError(f"hedged short denominator <= 0: {denom_short}")
            p_indiff_short = (p_out_short * fx_ratio_prim_eff) / denom_short
            res_short = (
                0.0
                if p_indiff_short <= 0.0
                else verify_joint_equilibrium_residual(
                    side=-1,
                    p_in_primary=p_indiff_short,
                    p_out_primary=p_out_short,
                    fx_in_primary=inp.fx_in_primary,
                    fx_out_scen_primary=fx_out_prim,
                    mult_primary=inp.contract_mult_primary,
                    reference_notional_base=inp.reference_notional_base,
                    total_post_cost_rate=c_post_short,
                    beta_t=inp.beta_t,
                    p_in_hedge=h_leg.p_in_hedge,
                    p_out_hedge=p_out_h,
                    fx_in_hedge=h_leg.fx_in_hedge,
                    fx_out_scen_hedge=fx_out_h,
                    mult_hedge=h_leg.contract_mult_hedge,
                )
            )
            c_lin_short = (
                inp.c_entry_spread_primary
                + c_base_prim
                + carry_prim_short
                + c_base_hedge
                + abs_beta * carry_hedge_short
            )
            net_hedged_ret_short = (
                1.0 - p_out_short * fx_ratio_prim_eff / inp.p_mid_primary
            ) + pnl_h_short_ratio
            slack_short = max(0.0, net_hedged_ret_short - inp.delta_hurdle - c_lin_short)
        else:
            p_indiff_short = float("nan")
            res_short = float("nan")
            c_lin_short = float("nan")
            slack_short = 0.0

        hedged_equiv_long = inp.p_mid_primary * (1.0 + inp.r_hat_cons_long) * fx_ratio_prim_eff
        hedged_equiv_short = inp.p_mid_primary * (1.0 + inp.r_hat_cons_short) * fx_ratio_prim_eff
        price_tag = "HEDGED_ECONOMIC_EQUIVALENT_PRICE"

    # Check fail-closed SIZE_INDETERMINATE conditions (§12.7 L648, P0-12):
    # Require observed ADV for EVERY participation-limited leg (NEVER fall back to 1e12!).
    size_indeterminate = False
    indet_reason = ""
    primary_needs_adv = (
        inp.phi_max_primary > 0.0 or inp.y_impact_primary > 0.0 or inp.eta_quad_primary > 0.0
    )
    hedge_needs_adv = h_leg is not None and (
        h_leg.phi_max_hedge > 0.0 or h_leg.y_impact_hedge > 0.0 or h_leg.eta_quad_hedge > 0.0
    )
    if inp.liquidity_origin_primary != LiquidityOrigin.REAL_DOLLAR_VOL:
        size_indeterminate = True
        indet_reason = "MISSING_REAL_DOLLAR_VOL"
    elif inp.is_intraday_order and not inp.has_l1_l2_book:
        size_indeterminate = True
        indet_reason = "MISSING_INTRADAY_L1_L2_BOOK"
    elif primary_needs_adv and inp.adv_base_primary is None:
        size_indeterminate = True
        indet_reason = "MISSING_PRIMARY_ADV"
    elif h_leg is not None and (
        h_leg.liquidity_origin != LiquidityOrigin.REAL_DOLLAR_VOL
        or (hedge_needs_adv and h_leg.adv_base_hedge is None)
    ):
        size_indeterminate = True
        indet_reason = "MISSING_HEDGE_LIQUIDITY"

    # Compute effective impact coefficients b and a (§12.7 L640)
    b_eff = 0.0
    a_eff = 0.0
    part_cap = math.inf
    if not size_indeterminate:
        # P0-12: phi_max == 0.0 enforces a hard 0.0 participation ceiling even when ADV is omitted!
        if inp.phi_max_primary == 0.0:
            part_cap = 0.0
        if inp.adv_base_primary is not None:
            v_i = inp.adv_base_primary
            b_eff += (inp.y_impact_primary * inp.sigma_daily_primary) / math.sqrt(v_i)
            a_eff += inp.eta_quad_primary / v_i
            part_cap = min(part_cap, inp.phi_max_primary * v_i)
        if h_leg is not None:
            if h_leg.phi_max_hedge == 0.0:
                part_cap = 0.0
            if h_leg.adv_base_hedge is not None:
                v_m = h_leg.adv_base_hedge
                abs_b = abs(inp.beta_t)
                b_eff += (
                    (abs_b**1.5) * (h_leg.y_impact_hedge * h_leg.sigma_daily_hedge) / math.sqrt(v_m)
                )
                a_eff += (abs_b * abs_b) * (h_leg.eta_quad_hedge / v_m)
                part_cap = min(part_cap, (h_leg.phi_max_hedge * v_m) / abs_b)

        sz_long = (
            zero_sz
            if long_carry_missing
            else compute_capacity_sizes(
                slack=slack_long,
                b_sqrt_eff=b_eff,
                a_quad_eff=a_eff,
                q_participation_cap=part_cap,
                q_book_cap=inp.q_book_cap,
                q_risk_cap=inp.q_risk_cap,
                requested_risk_notional=inp.requested_risk_notional,
            )
        )
        sz_short = (
            zero_sz
            if short_carry_missing
            else compute_capacity_sizes(
                slack=slack_short,
                b_sqrt_eff=b_eff,
                a_quad_eff=a_eff,
                q_participation_cap=part_cap,
                q_book_cap=inp.q_book_cap,
                q_risk_cap=inp.q_risk_cap,
                requested_risk_notional=inp.requested_risk_notional,
            )
        )
    else:
        sz_long = zero_sz
        sz_short = zero_sz

    # 8A-P1-5: Both viable sides require strictly positive finite entry limit (> 0.0) so any
    # selected side cleanly satisfies MT15 wire invariants without ZeroDivisionError or rejection!
    long_viable = (
        (not long_carry_missing)
        and math.isfinite(p_indiff_long)
        and (p_indiff_long > 0.0)
        and (inp.p_ask_primary < p_indiff_long)
    )
    short_viable = (
        (not short_carry_missing)
        and math.isfinite(p_indiff_short)
        and (p_indiff_short > 0.0)
        and (inp.p_bid_primary > p_indiff_short)
    )
    if long_carry_missing and short_carry_missing:
        size_indeterminate = True
        indet_reason = indet_reason or "MISSING_CARRY_BOTH_SIDES"
    elif (not long_viable and short_carry_missing) or (not short_viable and long_carry_missing):
        # The non-blocked side is not viable, while the other side lacks carry provenance
        if not size_indeterminate:
            size_indeterminate = True
            indet_reason = (
                "MISSING_SHORT_SIDE_CARRY" if short_carry_missing else "MISSING_LONG_SIDE_CARRY"
            )

    if size_indeterminate:
        side = 0
        chosen = zero_sz
    elif long_viable and (not short_viable or slack_long >= slack_short):
        side = +1
        chosen = sz_long
    elif short_viable:
        side = -1
        chosen = sz_short
    else:
        side = 0
        chosen = CapacitySizes(
            slack=0.0,
            b_sqrt_eff=b_eff,
            a_quad_eff=a_eff,
            cap_kind_breakeven=CapKind.FINITE,
            q_breakeven_wire=0.0,
            cap_kind_marg=CapKind.FINITE,
            q_marg_wire=0.0,
            q_max=0.0,
            q_star_rec=0.0,
        )

    return IndifferenceBoundsResult(
        side=side,
        p_indiff_long=p_indiff_long,
        p_indiff_short=p_indiff_short,
        long_viable=long_viable,
        short_viable=short_viable,
        price_tag=price_tag,
        projected_gross_exit_price_long=p_out_long,
        projected_gross_exit_price_short=p_out_short,
        hedged_economic_equivalent_price_long=hedged_equiv_long,
        hedged_economic_equivalent_price_short=hedged_equiv_short,
        c_lin_eff_long=c_lin_long,
        c_lin_eff_short=c_lin_short,
        long_sizes=sz_long,
        short_sizes=sz_short,
        chosen_sizes=chosen,
        size_indeterminate=size_indeterminate,
        indeterminate_reason=indet_reason,
        equilibrium_residual_long=res_long,
        equilibrium_residual_short=res_short,
        long_carry_missing=long_carry_missing,
        short_carry_missing=short_carry_missing,
    )

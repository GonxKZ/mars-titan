"""Multi-Market Exchange Law Engines for V15 GTA-VI RL Worlds (CN / US / Crypto).

All rules are primary-source reconciled with `src/mars_titan/simulation/market_rules.py`,
`src/mars_titan/data/multires_10tf_vectorized_v13.py` (52 NYSE half-days), and V15 §§12, 17.5.3.
Strict FM-8 isolation: each jurisdiction carries its own ledger, calendar, fee, and risk rules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from fractions import Fraction
from numbers import Integral, Real
from typing import Literal

from .exact_math_py import (
    FEMTO_SCALE,
    I128_MAX,
    PRICE_TICK_SCALE,
    QTY_MICRO_SCALE,
    RATE_PPB_SCALE,
    V15_CN_BOARD_CHINEXT,
    V15_CN_BOARD_IPO_UNLIMITED,
    V15_CN_BOARD_MAIN,
    V15_CN_BOARD_ST,
    V15_CN_BOARD_STAR,
    V15_SIM_OK,
    cn_causal_fen_limits_py,
    cn_sellable_qty_micro_py,
    mul_div_i128_ppb,
    mul_div_u128_ppb,
    philox4x32_10_world_py,
)

# ---------------------------------------------------------------------------
# Exact 52 Verified NYSE/Nasdaq 13:00 ET Early-Close Dates (2000-2023)
# Cross-checked against `multires_10tf_vectorized_v13.py:213-225` and XNYS
# ---------------------------------------------------------------------------
US_NYSE_HALF_DAYS_52: frozenset[str] = frozenset(
    {
        "2000-07-03",
        "2000-11-24",
        "2001-07-03",
        "2001-11-23",
        "2001-12-24",
        "2002-07-05",
        "2002-11-29",
        "2002-12-24",
        "2003-07-03",
        "2003-11-28",
        "2003-12-24",
        "2003-12-26",
        "2004-11-26",
        "2005-11-25",
        "2006-07-03",
        "2006-11-24",
        "2007-07-03",
        "2007-11-23",
        "2007-12-24",
        "2008-07-03",
        "2008-11-28",
        "2008-12-24",
        "2009-11-27",
        "2009-12-24",
        "2010-11-26",
        "2011-11-25",
        "2012-07-03",
        "2012-11-23",
        "2012-12-24",
        "2013-07-03",
        "2013-11-29",
        "2013-12-24",
        "2014-07-03",
        "2014-11-28",
        "2014-12-24",
        "2015-11-27",
        "2015-12-24",
        "2016-11-25",
        "2017-07-03",
        "2017-11-24",
        "2018-07-03",
        "2018-11-23",
        "2018-12-24",
        "2019-07-03",
        "2019-11-29",
        "2019-12-24",
        "2020-11-27",
        "2020-12-24",
        "2021-11-26",
        "2022-11-25",
        "2023-07-03",
        "2023-11-24",
    }
)
if len(US_NYSE_HALF_DAYS_52) != 52:
    raise RuntimeError(
        f"US_NYSE_HALF_DAYS_52 invariant violated: got {len(US_NYSE_HALF_DAYS_52)} entries"
    )


# ---------------------------------------------------------------------------
# 1. CN A-Shares Exchange Law (T+1, 100-Lot / Odd-Lot Exit, Fen Limits, Stamp)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CNOrderValidationResult:
    allowed: bool
    executable_delta_micro: int
    blocked_qty_micro: int
    reason: str
    upper_limit_px_i64: int
    lower_limit_px_i64: int


@dataclass
class CNTPlusOneLotLedger:
    """Authoritative CN A-share T+1 lot ledger (`sellable_start = max(0, total - locked_today)`)."""

    qty_total_micro: int = 0
    locked_buy_today_micro: int = 0

    def _validate_state(self) -> None:
        # 10B-P1-3: Never allow negative holdings, negative locks, or locked > total!
        if isinstance(self.qty_total_micro, bool) or not isinstance(self.qty_total_micro, int):
            raise ValueError(f"qty_total_micro must be int, got {self.qty_total_micro!r}")
        if isinstance(self.locked_buy_today_micro, bool) or not isinstance(
            self.locked_buy_today_micro, int
        ):
            raise ValueError(
                f"locked_buy_today_micro must be int, got {self.locked_buy_today_micro!r}"
            )
        if self.qty_total_micro < 0 or self.locked_buy_today_micro < 0:
            raise ValueError(
                f"CN T+1 lot ledger forbids negative balances: total={self.qty_total_micro}, "
                f"locked={self.locked_buy_today_micro}"
            )
        if self.locked_buy_today_micro > self.qty_total_micro:
            raise ValueError(
                f"CN T+1 lot ledger invariant breach: locked={self.locked_buy_today_micro} > "
                f"total={self.qty_total_micro}"
            )

    def __post_init__(self) -> None:
        self._validate_state()

    @property
    def sellable_start_micro(self) -> int:
        self._validate_state()
        return self.qty_total_micro - self.locked_buy_today_micro

    def on_new_session_day(self) -> None:
        self._validate_state()
        self.locked_buy_today_micro = 0

    def apply_fill(self, signed_fill_micro: int) -> None:
        self._validate_state()
        if isinstance(signed_fill_micro, bool) or not isinstance(signed_fill_micro, int):
            raise ValueError(f"signed_fill_micro must be int, got {signed_fill_micro!r}")
        if signed_fill_micro > 0:
            self.qty_total_micro += signed_fill_micro
            self.locked_buy_today_micro += signed_fill_micro
        elif signed_fill_micro < 0:
            sell_amt = -signed_fill_micro
            if sell_amt > self.sellable_start_micro:
                raise ValueError(
                    f"CN T+1 invariant breach: selling {sell_amt} > sellable_start "
                    f"{self.sellable_start_micro}"
                )
            self.qty_total_micro -= sell_amt


class CNAshareExchangeLaw:
    """Primary-source verified CN A-share rules (SSE/SZSE Main, ChiNext, STAR, ST)."""

    CHINEXT_20PCT_DATE: date = date(2020, 8, 24)
    STAR_LAUNCH_DATE: date = date(2019, 7, 22)
    TRANSFER_FEE_CUT_DATE: date = date(2022, 4, 29)

    @classmethod
    def effective_board_code(
        cls,
        board: Literal["main", "chinext", "star", "st", "ipo_unlimited"],
        session_date: date,
    ) -> int:
        if board == "ipo_unlimited":
            return V15_CN_BOARD_IPO_UNLIMITED
        if board == "st":
            return V15_CN_BOARD_ST
        if board == "star":
            return V15_CN_BOARD_STAR
        if board == "chinext":
            return (
                V15_CN_BOARD_CHINEXT
                if session_date >= cls.CHINEXT_20PCT_DATE
                else V15_CN_BOARD_MAIN
            )
        return V15_CN_BOARD_MAIN

    @classmethod
    def lot_and_min_order_micro(
        cls, board: Literal["main", "chinext", "star", "st", "ipo_unlimited"]
    ) -> tuple[int, int]:
        """Board lot & min buy order in micro-shares (STAR: lot=1, min=200; others: lot=100)."""
        if board == "star":
            return QTY_MICRO_SCALE, 200 * QTY_MICRO_SCALE
        return 100 * QTY_MICRO_SCALE, 0

    @classmethod
    def stamp_duty_ppb(cls, session_date: date) -> tuple[int, int]:
        """Historical CN stamp duty `(buy_ppb, sell_ppb)` matching `market_rules.py:52-58`."""
        if session_date < date(2005, 1, 24):
            return 2_000_000, 2_000_000  # 0.20% bilateral historical pre-2005
        if session_date < date(2007, 5, 30):
            return 1_000_000, 1_000_000  # 0.10% bilateral
        if session_date < date(2008, 4, 24):
            return 3_000_000, 3_000_000  # 0.30% bilateral (2007-05-30 .. 2008-04-23)
        if session_date < date(2008, 9, 19):
            return 1_000_000, 1_000_000  # 0.10% bilateral
        if session_date < date(2023, 8, 28):
            return 0, 1_000_000  # 0.10% sell-only
        return 0, 500_000  # 0.05% sell-only (from 2023-08-28)

    @classmethod
    def transfer_fee_ppb(cls, session_date: date) -> int:
        """CSDC transfer fee (0.001% = 10,000 ppb from 2022-04-29; 0.002% prior)."""
        return 10_000 if session_date >= cls.TRANSFER_FEE_CUT_DATE else 20_000

    @classmethod
    def price_limits_i64(
        cls,
        prev_close_px_i64: int,
        board: Literal["main", "chinext", "star", "st", "ipo_unlimited"],
        session_date: date,
    ) -> tuple[int, int]:
        """Exact `ROUND_HALF_UP` to the fen (0.01 CNY) daily limits in `1e-9` ticks."""
        code = cls.effective_board_code(board, session_date)
        return cn_causal_fen_limits_py(prev_close_px_i64, code)

    @classmethod
    def queue_rationing_fill_micro(
        cls,
        desired_abs_micro: int,
        at_limit_same_direction: bool,
        queue_fill_ratio_ppb: int = 0,
    ) -> int:
        """Causal limit-up/limit-down queue rationing (0 fill if queue locked with ratio=0)."""
        if desired_abs_micro <= 0:
            return 0
        if not at_limit_same_direction:
            return desired_abs_micro
        if queue_fill_ratio_ppb <= 0:
            return 0
        clamped = min(queue_fill_ratio_ppb, RATE_PPB_SCALE)
        ok, filled = mul_div_u128_ppb(desired_abs_micro, clamped)
        return filled if ok else 0

    @classmethod
    def validate_order(
        cls,
        *,
        ledger: CNTPlusOneLotLedger,
        desired_delta_micro: int,
        prev_close_px_i64: int,
        causal_open_px_i64: int,
        board: Literal["main", "chinext", "star", "st", "ipo_unlimited"],
        session_date: date,
        halted: bool = False,
        odd_lot_exit: bool = True,
        queue_fill_ratio_ppb: int = 0,
        contra_depth_micro: int | None = None,
    ) -> CNOrderValidationResult:
        """Strictly causal CN order check (NEVER reads future `close_px` / `ret_cc`!).

        Distinguishes a locked limit queue (`contra_depth_micro is None or <= 0` and
        `queue_fill_ratio_ppb == 0`) from a price-band touch with executable contra-side depth.
        """
        upper, lower = cls.price_limits_i64(prev_close_px_i64, board, session_date)
        if desired_delta_micro == 0:
            return CNOrderValidationResult(True, 0, 0, "NO_ORDER", upper, lower)
        if halted or causal_open_px_i64 <= 0:
            return CNOrderValidationResult(
                False, 0, abs(desired_delta_micro), "HALTED", upper, lower
            )

        lot_micro, min_order_micro = cls.lot_and_min_order_micro(board)

        if desired_delta_micro > 0:
            # Causal limit-up check on opening price ONLY
            if causal_open_px_i64 >= upper:
                if contra_depth_micro is not None and contra_depth_micro > 0:
                    cap_q = min(desired_delta_micro, contra_depth_micro)
                    filled = (cap_q // lot_micro) * lot_micro
                    if filled < min_order_micro:
                        filled = 0
                    return CNOrderValidationResult(
                        filled > 0,
                        filled,
                        desired_delta_micro - filled,
                        "LIMIT_UP_TOUCH_FILLED" if filled > 0 else "LOT_OR_MIN_REJECT",
                        upper,
                        lower,
                    )
                rationed = cls.queue_rationing_fill_micro(
                    desired_delta_micro, True, queue_fill_ratio_ppb
                )
                rationed = (rationed // lot_micro) * lot_micro
                if rationed < min_order_micro:
                    rationed = 0
                return CNOrderValidationResult(
                    rationed > 0,
                    rationed,
                    desired_delta_micro - rationed,
                    "LIMIT_UP_BLOCKED" if rationed == 0 else "LIMIT_UP_RATIONED",
                    upper,
                    lower,
                )
            rounded = (desired_delta_micro // lot_micro) * lot_micro
            if rounded < min_order_micro or rounded == 0:
                return CNOrderValidationResult(
                    False, 0, desired_delta_micro, "LOT_OR_MIN_REJECT", upper, lower
                )
            return CNOrderValidationResult(
                True, rounded, desired_delta_micro - rounded, "OK", upper, lower
            )

        # SELL side
        want_sell = -desired_delta_micro
        if causal_open_px_i64 <= lower:
            if contra_depth_micro is not None and contra_depth_micro > 0:
                want_sell = min(want_sell, contra_depth_micro)
            else:
                rationed = cls.queue_rationing_fill_micro(want_sell, True, queue_fill_ratio_ppb)
                if rationed == 0:
                    return CNOrderValidationResult(
                        False, 0, want_sell, "LIMIT_DOWN_BLOCKED", upper, lower
                    )
                want_sell = rationed

        sellable = ledger.sellable_start_micro
        t1_violation = want_sell > sellable
        capped = min(want_sell, sellable)
        lot_sold = cn_sellable_qty_micro_py(
            capped,
            sellable,
            lot_micro,
            min_order_micro,
            1 if odd_lot_exit else 0,
        )
        blocked = (-desired_delta_micro) - lot_sold
        if t1_violation:
            return CNOrderValidationResult(False, -lot_sold, blocked, "CN_T1_LOCKED", upper, lower)
        if lot_sold == 0:
            return CNOrderValidationResult(
                False, 0, -desired_delta_micro, "LOT_OR_MIN_REJECT", upper, lower
            )
        return CNOrderValidationResult(True, -lot_sold, blocked, "OK", upper, lower)

    @classmethod
    def compute_fees_femto(
        cls,
        notional_femto_abs: int,
        *,
        is_sell: bool,
        session_date: date,
        commission_ppb: int = 250_000,
    ) -> tuple[int, int, int]:
        """Return `(stamp_femto, transfer_femto, commission_femto)` in exact `i128`."""
        buy_stamp_ppb, sell_stamp_ppb = cls.stamp_duty_ppb(session_date)
        st_ppb = sell_stamp_ppb if is_sell else buy_stamp_ppb
        tr_ppb = cls.transfer_fee_ppb(session_date)
        # 9B-P1-17: Never swallow arithmetic overflow or exceed signed i128!
        if (
            isinstance(notional_femto_abs, bool)
            or not isinstance(notional_femto_abs, int)
            or notional_femto_abs < 0
            or isinstance(commission_ppb, bool)
            or not isinstance(commission_ppb, int)
            or commission_ppb < 0
        ):
            raise ValueError("CN fee inputs must be non-negative integers")
        ok_s, f_stamp = mul_div_u128_ppb(notional_femto_abs, st_ppb)
        ok_t, f_trans = mul_div_u128_ppb(notional_femto_abs, tr_ppb)
        ok_c, f_comm = mul_div_u128_ppb(notional_femto_abs, commission_ppb)
        if (
            not (ok_s and ok_t and ok_c)
            or f_stamp > I128_MAX
            or f_trans > I128_MAX
            or f_comm > I128_MAX
            or (f_stamp + f_trans + f_comm) > I128_MAX
        ):
            raise OverflowError("CN fee computation overflowed i128")
        return f_stamp, f_trans, f_comm

    @staticmethod
    def active_session_minutes() -> int:
        """SSE/SZSE continuous trading excludes 11:30-13:00 CST lunch -> 240 active minutes."""
        return 240


# ---------------------------------------------------------------------------
# 2. US Equities Exchange Law (Reg-T, PM, SSR Rule 201, Borrow/Recall, 52 Half-Days, PDT, Tick)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class USMarginReport:
    equity_femto: int
    gross_notional_femto: int
    initial_req_femto: int
    maintenance_req_femto: int
    initial_ok: bool
    maintenance_ok: bool
    liquidation_required_femto: int


class USEquityExchangeLaw:
    """US Equities law: Reg-T, Portfolio Margin, SEC Rule 201 SSR, 52 half-days, PDT, ticks."""

    US_T1_SETTLEMENT_START: date = date(2024, 5, 28)
    US_T2_SETTLEMENT_START: date = date(2017, 9, 5)
    PDT_MIN_EQUITY_FEMTO: int = 25_000 * FEMTO_SCALE
    PENNY_TICK_I64: int = 10_000_000  # $0.01 in 1e-9 scale
    SUB_PENNY_TICK_I64: int = 100_000  # $0.0001 in 1e-9 scale
    ONE_DOLLAR_I64: int = 1 * PRICE_TICK_SCALE

    @classmethod
    def is_half_day(cls, session_date: date | str) -> bool:
        iso = session_date.isoformat() if isinstance(session_date, date) else str(session_date)[:10]
        return iso in US_NYSE_HALF_DAYS_52

    @classmethod
    def session_minutes(cls, session_date: date | str) -> int:
        """390 minutes regular (09:30-16:00 ET), 210 minutes on NYSE 13:00 ET half-days."""
        return 210 if cls.is_half_day(session_date) else 390

    @classmethod
    def settlement_cycle_days(cls, session_date: date) -> int:
        if session_date >= cls.US_T1_SETTLEMENT_START:
            return 1
        if session_date >= cls.US_T2_SETTLEMENT_START:
            return 2
        return 3

    @classmethod
    def tick_size_i64(cls, price_px_i64: int) -> int:
        """SEC Rule 612: $0.01 for prices >= $1.00, $0.0001 sub-penny for prices < $1.00."""
        return cls.PENNY_TICK_I64 if price_px_i64 >= cls.ONE_DOLLAR_I64 else cls.SUB_PENNY_TICK_I64

    @classmethod
    def is_valid_tick(cls, price_px_i64: int) -> bool:
        if price_px_i64 <= 0:
            return False
        return (price_px_i64 % cls.tick_size_i64(price_px_i64)) == 0

    @classmethod
    def check_ssr_trigger(cls, prev_close_px_i64: int, intraday_low_px_i64: int) -> bool:
        """SEC Rule 201 circuit breaker triggers on >= 10% decline from prior close."""
        if prev_close_px_i64 <= 0 or intraday_low_px_i64 <= 0:
            return False
        return intraday_low_px_i64 * 10 <= prev_close_px_i64 * 9

    @classmethod
    def check_ssr_short_allowed(
        cls,
        *,
        ssr_active: bool,
        order_limit_px_i64: int,
        nbbo_best_bid_i64: int,
        is_short_exempt: bool = False,
    ) -> bool:
        """Under SEC Rule 201 SSR, short sale must be strictly above NBBO best bid (or exempt)."""
        if not ssr_active or is_short_exempt:
            return True
        return order_limit_px_i64 > nbbo_best_bid_i64

    @classmethod
    def check_pdt_allowed(
        cls,
        *,
        account_equity_femto: int,
        rolling_5bd_day_trades: int,
        is_margin_account: bool = True,
    ) -> bool:
        """FINRA Rule 4210 PDT: < $25k margin account capped at 3 day trades per 5 business days."""
        if not is_margin_account:
            return True
        if account_equity_femto >= cls.PDT_MIN_EQUITY_FEMTO:
            return True
        return rolling_5bd_day_trades < 4

    @classmethod
    def check_margin(
        cls,
        *,
        equity_femto: int,
        long_notional_femto: int,
        short_notional_femto: int,
        portfolio_margin: bool = False,
    ) -> USMarginReport:
        """Reg-T (50% init, 25% long / 30% short maint) vs Portfolio Margin (15% stress)."""
        gross = long_notional_femto + short_notional_femto
        if portfolio_margin:
            # Portfolio margin: 15% stress on net + 5% basis on hedged offset
            net = abs(long_notional_femto - short_notional_femto)
            hedged = min(long_notional_femto, short_notional_femto)
            init_req = (net * 15 + hedged * 10) // 100
            maint_req = (net * 15 + hedged * 10) // 100
        else:
            # Reg-T initial = 50% of gross; FINRA maintenance = 25% long + 30% short
            init_req = gross // 2
            maint_req = (long_notional_femto * 25 + short_notional_femto * 30) // 100
        deficit = max(0, maint_req - equity_femto)
        # Deleveraging required to restore maintenance margin (~4x deficit under 25% maint)
        liq_notional = deficit * 4 if not portfolio_margin else deficit * 7
        return USMarginReport(
            equity_femto=equity_femto,
            gross_notional_femto=gross,
            initial_req_femto=init_req,
            maintenance_req_femto=maint_req,
            initial_ok=equity_femto >= init_req,
            maintenance_ok=equity_femto >= maint_req,
            liquidation_required_femto=liq_notional,
        )

    @classmethod
    def daily_borrow_fee_femto(
        cls,
        short_notional_femto: int,
        *,
        annual_borrow_bps: float = 35.0,
        htb_multiplier: float = 1.0,
        calendar_days: int = 1,
    ) -> int:
        """Exact `i128` daily short borrow fee accrual (ACT/360 convention)."""
        # 11B-P2-3: Fail closed on negative/non-finite/bool borrow inputs (never clamp to 0!)
        if isinstance(short_notional_femto, bool) or not isinstance(short_notional_femto, int):
            raise ValueError(f"short_notional_femto must be int, got {short_notional_femto!r}")
        if short_notional_femto < 0:
            raise ValueError(f"short_notional_femto must be >= 0, got {short_notional_femto}")
        if isinstance(calendar_days, bool) or not isinstance(calendar_days, int):
            raise ValueError(f"calendar_days must be int, got {calendar_days!r}")
        if calendar_days < 0:
            raise ValueError(f"calendar_days must be >= 0, got {calendar_days}")
        for name, val in (
            ("annual_borrow_bps", annual_borrow_bps),
            ("htb_multiplier", htb_multiplier),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) < 0.0
            ):
                raise ValueError(f"{name} must be finite >= 0.0, got {val!r}")
        if (
            short_notional_femto == 0
            or annual_borrow_bps == 0.0
            or htb_multiplier == 0.0
            or calendar_days == 0
        ):
            return 0
        rate_ppb = int(
            round(
                (annual_borrow_bps * htb_multiplier * 1e-4 / 360.0) * calendar_days * RATE_PPB_SCALE
            )
        )
        ok_b, fee = mul_div_u128_ppb(short_notional_femto, rate_ppb)
        if not ok_b or fee > I128_MAX:
            raise OverflowError("US daily borrow fee computation overflowed i128")
        return fee

    @classmethod
    def check_short_recall(
        cls,
        *,
        world_seed: int,
        env_id: int,
        step_idx: int,
        asset_uid: int,
        daily_recall_prob_ppb: int,
    ) -> bool:
        """Deterministic Philox4x32-10 short recall event (`event_kind=7`)."""
        if daily_recall_prob_ppb <= 0:
            return False
        if daily_recall_prob_ppb >= RATE_PPB_SCALE:
            return True
        st, words = philox4x32_10_world_py(world_seed, env_id, step_idx, asset_uid, 7, 0)
        if st != V15_SIM_OK:
            # 9B-P1-18: Fail closed on COUNTER_EXHAUSTED (never convert to False!)
            raise OverflowError(f"Philox4x32-10 short recall PRNG failed with status={st}")
        # Compare uniform uint32 against threshold in [0, 2^32)
        thresh = (daily_recall_prob_ppb * (1 << 32)) // RATE_PPB_SCALE
        return words[0] < thresh


# ---------------------------------------------------------------------------
# 3. Crypto Perpetuals & Spot Exchange Law (8h Funding, Tiered Fees, Liq/Bank, ADL)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CryptoLiquidationResult:
    liquidation_price: float
    bankruptcy_price: float
    is_liquidated: bool
    is_bankrupt_adl: bool
    partial_close_qty_micro: int
    adl_haircut_notional_femto: int


class CryptoExchangeLaw:
    """24/7 UTC Crypto Perpetual & Spot engine with exact isolated linear liq/bankruptcy + ADL."""

    # Maintenance margin tiers: (max_notional_usd, mmr_fraction)
    MMR_TIERS: tuple[tuple[float, float], ...] = (
        (50_000.0, 0.004),
        (250_000.0, 0.005),
        (1_000_000.0, 0.010),
        (5_000_000.0, 0.025),
        (float("inf"), 0.050),
    )

    # VIP Fee tiers: (maker_bps, taker_bps)
    FEE_TIERS_BPS: dict[int, tuple[float, float]] = {
        0: (2.0, 5.0),
        1: (1.6, 4.0),
        2: (1.2, 3.5),
        3: (0.0, 2.5),
    }

    @staticmethod
    def is_session_open(_ts_ns: int) -> bool:
        """Crypto operates 24/7/365 UTC without halts or market close."""
        return True

    @staticmethod
    def is_funding_timestamp(ts_ns: int, interval_hours: int = 8) -> bool:
        """True on exact funding settlement timestamps (default 00:00, 08:00, 16:00 UTC)."""
        if interval_hours <= 0 or (24 % interval_hours) != 0:
            raise ValueError(f"Invalid crypto funding interval_hours={interval_hours}")
        sec = ts_ns // 1_000_000_000
        if (ts_ns % 1_000_000_000) != 0:
            return False
        dt = datetime.fromtimestamp(sec, tz=UTC)
        return dt.minute == 0 and dt.second == 0 and (dt.hour % interval_hours) == 0

    @classmethod
    def fee_rates_ppb(cls, vip_tier: int = 0) -> tuple[int, int]:
        """Return `(maker_ppb, taker_ppb)` for VIP tier."""
        mk_bps, tk_bps = cls.FEE_TIERS_BPS.get(vip_tier, cls.FEE_TIERS_BPS[0])
        return int(round(mk_bps * 100_000)), int(round(tk_bps * 100_000))

    @classmethod
    def funding_payment_femto(
        cls,
        signed_qty_micro: int,
        mark_px_i64: int,
        funding_rate_ppb: int,
    ) -> int:
        """Signed funding payment in `i128` femto-currency (>0 trader pays, <0 trader receives)."""
        if signed_qty_micro == 0 or mark_px_i64 <= 0 or funding_rate_ppb == 0:
            return 0
        signed_notional = signed_qty_micro * mark_px_i64
        ok, pay = mul_div_i128_ppb(signed_notional, funding_rate_ppb)
        if not ok:
            raise OverflowError("Funding payment overflowed i128")
        return pay

    @classmethod
    def maintenance_margin_rate(cls, notional_usd: float) -> float:
        for cap, mmr in cls.MMR_TIERS:
            if notional_usd <= cap:
                return mmr
        return cls.MMR_TIERS[-1][1]

    @staticmethod
    def _require_finite_real(
        val: int | float | Decimal | Fraction,
        name: str,
        *,
        positive: bool = False,
        nonnegative: bool = False,
    ) -> Fraction:
        if isinstance(val, bool):
            raise ValueError(f"{name} must be a finite real number, not bool")
        if isinstance(val, Fraction):
            f_val = val
        elif isinstance(val, Decimal):
            if not val.is_finite():
                raise ValueError(f"{name} must be finite, got {val!r}")
            f_val = Fraction(val)
        elif isinstance(val, int):
            f_val = Fraction(val, 1)
        elif isinstance(val, float):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val!r}")
            f_val = Fraction(Decimal(str(val)))
        else:
            raise ValueError(f"{name} must be a finite real number, got {type(val).__name__}")
        if positive and f_val <= 0:
            raise ValueError(f"{name} must be strictly positive, got {val!r}")
        if nonnegative and f_val < 0:
            raise ValueError(f"{name} must be non-negative, got {val!r}")
        return f_val

    @staticmethod
    def _round_half_up_to_tick(val_f: Fraction, tick_f: Fraction) -> float:
        q = val_f / tick_f
        if q >= 0:
            n, d = q.numerator, q.denominator
            k = (2 * n + d) // (2 * d)
        else:
            n, d = -q.numerator, q.denominator
            k = -((2 * n + d) // (2 * d))
        return _safe_float_display(Fraction(k, 1) * tick_f)

    @classmethod
    def _isolated_linear_liq_and_bankruptcy_exact(
        cls,
        *,
        entry_price: int | float | Decimal | Fraction,
        leverage: int | float | Decimal | Fraction,
        side: Literal[1, -1],
        funding_paid_per_unit: int | float | Decimal | Fraction = 0.0,
        mmr: int | float | Decimal | Fraction = 0.005,
        c_liq: int | float | Decimal | Fraction = 0.005,
    ) -> tuple[Fraction, Fraction]:
        ep_f = cls._require_finite_real(entry_price, "entry_price", positive=True)
        lev_f = cls._require_finite_real(leverage, "leverage", positive=True)
        fund_f = cls._require_finite_real(funding_paid_per_unit, "funding_paid_per_unit")
        mmr_f = cls._require_finite_real(mmr, "mmr", nonnegative=True)
        cliq_f = cls._require_finite_real(c_liq, "c_liq", nonnegative=True)
        if isinstance(side, bool) or side not in (1, -1):
            raise ValueError("side must be +1 (long) or -1 (short)")
        mc_f = mmr_f + cliq_f
        if side == 1:
            denom_f = Fraction(1, 1) - mc_f
            if denom_f <= 0:
                raise ValueError(
                    "Non-positive long liquidation denominator: 1 - mmr - c_liq = "
                    f"{_safe_float_display(denom_f)}"
                )
            p_bank_f = ep_f * (Fraction(1, 1) - Fraction(1, 1) / lev_f) + fund_f
            p_liq_f = p_bank_f / denom_f
        else:
            denom_f = Fraction(1, 1) + mc_f
            p_bank_f = ep_f * (Fraction(1, 1) + Fraction(1, 1) / lev_f) - fund_f
            p_liq_f = p_bank_f / denom_f
        return p_liq_f, p_bank_f

    @classmethod
    def isolated_linear_liq_and_bankruptcy(
        cls,
        *,
        entry_price: float,
        leverage: float,
        side: Literal[1, -1],
        funding_paid_per_unit: float = 0.0,
        mmr: float = 0.005,
        c_liq: float = 0.005,
        tick_size: float | None = None,
    ) -> tuple[float, float]:
        """Exact V15 Spec §17.5.3 isolated linear perpetual liquidation & bankruptcy prices.

        Witness check (`P0=100, L=10, F=1, mmr+c_liq=0.01`):
        - Long:  P_liq = 91 / 0.99 = 91.919191919..., P_bank = 91.0
        - Short: P_liq = 109 / 1.01 = 107.920792079..., P_bank = 109.0
        """
        # 9B-P1-13 + 10B-P1-4: Exact rational computation & strict finite validation!
        tick_f: Fraction | None = None
        if tick_size is not None:
            tick_f = cls._require_finite_real(tick_size, "tick_size", positive=True)
        p_liq_f, p_bank_f = cls._isolated_linear_liq_and_bankruptcy_exact(
            entry_price=entry_price,
            leverage=leverage,
            side=side,
            funding_paid_per_unit=funding_paid_per_unit,
            mmr=mmr,
            c_liq=c_liq,
        )
        if tick_f is not None:
            return (
                cls._round_half_up_to_tick(p_liq_f, tick_f),
                cls._round_half_up_to_tick(p_bank_f, tick_f),
            )
        # 12B-P2-3: Safe IEEE-754 display cast prevents OverflowError on extreme 1e308 shorts!
        return _safe_float_display(p_liq_f), _safe_float_display(p_bank_f)

    @classmethod
    def evaluate_liquidation_and_adl(
        cls,
        *,
        entry_price: float,
        mark_price: float,
        signed_qty_micro: int,
        leverage: float,
        funding_paid_per_unit: float = 0.0,
        mmr: float | None = None,
        c_liq: float = 0.005,
        partial_liq_fraction: float = 0.25,
        insurance_fund_femto: int = 0,
    ) -> CryptoLiquidationResult:
        """Evaluate liquidation trigger, size-tiered MMR, partial close, and ADL guard."""
        if isinstance(signed_qty_micro, bool) or not isinstance(signed_qty_micro, int):
            raise ValueError(f"signed_qty_micro must be int, got {signed_qty_micro!r}")
        if isinstance(insurance_fund_femto, bool) or not isinstance(insurance_fund_femto, int):
            raise ValueError(f"insurance_fund_femto must be int, got {insurance_fund_femto!r}")
        if signed_qty_micro == 0:
            return CryptoLiquidationResult(0.0, 0.0, False, False, 0, 0)

        # 9B-P1-12 + 10B-P1-4 + 11B-P1-3: Fail closed on invalid inputs & compare in exact Fraction!
        mark_f = cls._require_finite_real(mark_price, "mark_price", positive=True)
        ep_f = cls._require_finite_real(entry_price, "entry_price", positive=True)
        frac_in_f = cls._require_finite_real(
            partial_liq_fraction, "partial_liq_fraction", positive=True
        )
        abs_qty = abs(signed_qty_micro)

        # 10B-P1-5: Default mmr=None selects size-tiered maintenance_margin_rate from MMR_TIERS!
        if mmr is None:
            notional_f = Fraction(abs_qty, QTY_MICRO_SCALE) * ep_f
            notional_usd = _safe_float_display(notional_f)
            eff_mmr_f = cls._require_finite_real(
                cls.maintenance_margin_rate(notional_usd), "mmr", nonnegative=True
            )
        else:
            eff_mmr_f = cls._require_finite_real(mmr, "mmr", nonnegative=True)

        side: Literal[1, -1] = 1 if signed_qty_micro > 0 else -1
        p_liq_f, p_bank_f = cls._isolated_linear_liq_and_bankruptcy_exact(
            entry_price=ep_f,
            leverage=leverage,
            side=side,
            funding_paid_per_unit=funding_paid_per_unit,
            mmr=eff_mmr_f,
            c_liq=c_liq,
        )
        # 12B-P2-3: Safe IEEE-754 display cast prevents OverflowError at extreme prices (1e308)!
        p_liq = _safe_float_display(p_liq_f)
        p_bank = _safe_float_display(p_bank_f)
        # 11B-P1-3: Compare mark_f against exact rational p_liq_f / p_bank_f (zero float rounding)!
        is_liq = (mark_f <= p_liq_f) if side == 1 else (mark_f >= p_liq_f)
        is_bank = (mark_f <= p_bank_f) if side == 1 else (mark_f >= p_bank_f)
        if not is_liq:
            return CryptoLiquidationResult(p_liq, p_bank, False, False, 0, 0)

        if is_bank:
            # Bankruptcy: full close; deficit exceeding insurance fund triggers ADL!
            close_qty = abs_qty
            gap_f = abs(mark_f - p_bank_f)
            deficit_femto = int(round(gap_f * PRICE_TICK_SCALE)) * abs_qty
            adl_haircut = max(0, deficit_femto - max(0, insurance_fund_femto))
            return CryptoLiquidationResult(
                p_liq, p_bank, True, adl_haircut > 0, close_qty, adl_haircut
            )

        # 10B-P1-14: Exact Fraction partial liquidation strictly bounded in [1, abs_qty]!
        frac_f = min(max(frac_in_f, Fraction(1, 20)), Fraction(1, 1))
        close_qty = min(abs_qty, max(1, int(round(Fraction(abs_qty, 1) * frac_f))))
        return CryptoLiquidationResult(p_liq, p_bank, True, False, close_qty, 0)


# ---------------------------------------------------------------------------
# 4. Production Risk-Envelope & Triple-Barrier Policy Law (§17.9 Gate G_RL_5A)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class TripleBarrierGateDecision:
    """Production admission decision for triple-barrier TP/SL risk envelopes."""

    tp_pct: float
    sl_pct: float
    reward_risk_ratio: float
    min_reward_risk_ratio: float
    approved: bool
    reason: str


SEALED_MIN_REWARD_RISK_RATIO: float = 1.0


ExactBarrierNumber = int | float | Fraction | Decimal


def _to_exact_fraction(value: ExactBarrierNumber) -> Fraction | None:
    """Convert int/Fraction/Decimal/binary64 to exact Fraction of plain Python ints (P0-8)."""
    if isinstance(value, bool):
        raise TypeError(f"Boolean is not a valid barrier value: {value!r}")
    if isinstance(value, Fraction):
        num = value.numerator
        den = value.denominator
        if isinstance(num, bool) or isinstance(den, bool):
            raise TypeError(f"Boolean component in Fraction is invalid: {value!r}")
        return Fraction(int(num), int(den))
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return Fraction(value)
    # 7B-P0-8: Reject extended-precision floats (e.g. np.longdouble / float128 > binary64)
    # fail-closed instead of truncating to binary64! Allow lossless binary16/32/64 only.
    if isinstance(value, Real):
        dt = getattr(value, "dtype", None)
        if (
            dt is not None
            and getattr(dt, "kind", None) == "f"
            and getattr(dt, "itemsize", 99) <= 8
            and type(value).__name__ != "longdouble"
        ):
            fval = float(value)
            if not math.isfinite(fval):
                return None
            return Fraction(fval)
        raise TypeError(
            f"Extended-precision or unsupported Real type {type(value).__name__} cannot be "
            f"losslessly converted to exact binary64 Fraction: {value!r}"
        )
    raise TypeError(f"Unsupported barrier numeric type {type(value).__name__}: {value!r}")


def _safe_float_display(q: Fraction) -> float:
    """8B-P2-1: Exact IEEE-754 float display across full finite range without OverflowError."""
    num = int(q.numerator)
    if num == 0:
        return 0.0
    neg = num < 0
    try:
        return float(q)
    except OverflowError:
        return -math.inf if neg else math.inf


class RiskEnvelopeLaw:
    """Production exchange/risk-envelope validator enforcing non-asymmetric TP/SL barriers."""

    @staticmethod
    def validate_triple_barrier_policy(
        *,
        tp_pct: ExactBarrierNumber,
        sl_pct: ExactBarrierNumber,
        min_reward_risk_ratio: ExactBarrierNumber = SEALED_MIN_REWARD_RISK_RATIO,
    ) -> TripleBarrierGateDecision:
        """Reject asymmetric barrier-gaming envelopes (`R = TP / SL < min_reward_risk_ratio`).

        P0-8: Enforces hard sealed §17.9 floor `min_reward_risk_ratio >= 1.0` in exact rational
        arithmetic (ZERO float64 narrowing on int/Fraction/Decimal and ZERO 1e-12 relaxation!).
        """
        min_r_q = _to_exact_fraction(min_reward_risk_ratio)
        if min_r_q is None or min_r_q < Fraction(1, 1):
            raise ValueError(
                f"Sealed §17.9 triple-barrier floor violation: "
                f"min_reward_risk_ratio={min_reward_risk_ratio!r} < {SEALED_MIN_REWARD_RISK_RATIO}"
            )
        min_r_disp = _safe_float_display(min_r_q)
        tp_q = _to_exact_fraction(tp_pct)
        sl_q = _to_exact_fraction(sl_pct)
        if tp_q is None or sl_q is None:
            # 9B-P2-3: Handle Decimal("sNaN") without raising ValueError during float display!
            def _nonfinite_disp(raw: ExactBarrierNumber) -> float:
                if isinstance(raw, Decimal) and raw.is_snan():
                    return float("nan")
                return float(raw)

            tp_d = _nonfinite_disp(tp_pct) if tp_q is None else _safe_float_display(tp_q)
            sl_d = _nonfinite_disp(sl_pct) if sl_q is None else _safe_float_display(sl_q)
            return TripleBarrierGateDecision(
                tp_d, sl_d, 0.0, min_r_disp, False, "NON_FINITE_BARRIER"
            )
        tp_d = _safe_float_display(tp_q)
        sl_d = _safe_float_display(sl_q)
        if tp_q <= 0 or sl_q <= 0:
            return TripleBarrierGateDecision(
                tp_d, sl_d, 0.0, min_r_disp, False, "NON_POSITIVE_BARRIER"
            )
        ratio = _safe_float_display(tp_q / sl_q)
        # Exact rational inequality (zero float64 narrowing, zero 1e-12 relaxation!): tp/sl >= min_r
        approved = tp_q >= sl_q * min_r_q
        reason = "OK" if approved else "ASYMMETRIC_BARRIER_R_BELOW_MIN"
        return TripleBarrierGateDecision(tp_d, sl_d, ratio, min_r_disp, approved, reason)


def evaluate_triple_barrier_policy(
    *,
    tp_pct: ExactBarrierNumber,
    sl_pct: ExactBarrierNumber,
    min_reward_risk_ratio: ExactBarrierNumber = SEALED_MIN_REWARD_RISK_RATIO,
) -> TripleBarrierGateDecision:
    """Canonical production entrypoint for §17.9 `R >= 1.0` triple-barrier admission."""
    return RiskEnvelopeLaw.validate_triple_barrier_policy(
        tp_pct=tp_pct,
        sl_pct=sl_pct,
        min_reward_risk_ratio=min_reward_risk_ratio,
    )

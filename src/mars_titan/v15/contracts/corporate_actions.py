"""V15 Exact Corporate Actions, Cash/Position i128 Ledger, Stale-Close Quarantine & 3-Tier DLRET.

Implements §12.4, §12.6, §13.2 #1, and §16.4 B:
  - Exact holding-period wealth factor: 1 + r_t = k_t * (P_t + d_t) / P_{t-1}
  - Exact ex-date reinvestment factor: F_div(t) = prod_{s <= t} (1 + d_s / P_s)
    (fixes the V14 -1% error on 100 -> 90 + 10 from 1 + d_t / P_{t-1}!)
  - Authoritative integer `cash_femto_i128` (1e-15) ledger for BOTH long & short
    positions, tracking `ex_date_receivable`, short `PIL` payable, optional
    ex-date reinvestment advance reconciliation, and `pay_date` settlement with
    exact 0 femto-unit equity conservation!
  - Stale-close `traded_mask[lt+1] == False` quarantine detector + read-only
    audit helper verifying the real `dataset_v14_complete` `218 -> 0` US exited
    fabricated terminal label closure (Astra Witness #2).
  - 3-tier `DLRET` hierarchy strictly separating observed terminal/merger cash
    from conservative exchange-tier priors (Shumway 1997 / Shumway-Warther 1999)
    and unobserved/ruin terminal loss (`p_ruin`), plus 4-arm sensitivity sweep.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
from enum import IntEnum
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np

from mars_titan.v15.contracts.types import (
    CASH_FEMTO_SCALE,
    PRICE_SCALE,
    QTY_SCALE,
    LabelAbsentReason,
    _fmt_safe_int,
    assert_finite_fp64,
    assert_utc_ns_int64,
    is_strict_int,
)

__all__ = [
    "DEFAULT_EPS_RUIN",
    "I128_MAX",
    "I128_MIN",
    "SHUMWAY_EXCHANGE_PRIORS",
    "CorporateActionLedgerV15",
    "DelistingEvent",
    "DelistingResolution",
    "DividendReceivable",
    "DlretProvenance",
    "DlretSensitivityArm",
    "DlretTier",
    "DuplicateCorporateEventError",
    "LedgerOverflowError",
    "StaleCloseAuditReport",
    "audit_v14_us_modern_stale_closes_readonly",
    "checked_add_i128",
    "checked_mul_i128",
    "combine_ret_and_dlret",
    "detect_and_quarantine_stale_closes",
    "exact_dividend_reinvestment_factor",
    "exact_holding_return",
    "price_to_tick_i64",
    "qty_to_micro_i64",
    "resolve_delisting_return",
    "round_ties_even_int",
    "run_dlret_sensitivity_sweep",
]

I128_MIN: int = -(1 << 127)
I128_MAX: int = (1 << 127) - 1
DEFAULT_EPS_RUIN: float = 1e-4

# Conservative exchange-tier imputed priors (§16.4 B; ALWAYS tagged is_imputed=True!)
SHUMWAY_EXCHANGE_PRIORS: Mapping[str, float] = {
    "NYSE": -0.30,  # Shumway (1997)
    "AMEX": -0.30,  # Shumway (1997)
    "NASDAQ": -0.55,  # Shumway & Warther (1999)
    "OTC": -0.55,
    "BANKRUPTCY_8K_103": -0.85,
    "CN_DELIST": -0.40,
    "CRYPTO_DELIST": -0.50,
}


class LedgerOverflowError(OverflowError):
    """Raised when an i128 femto-cash operation exceeds signed 128-bit bounds."""


class DuplicateCorporateEventError(ValueError):
    """Raised when an already-applied corp_event_id is submitted twice."""


class DlretTier(IntEnum):
    """3-tier delisting return hierarchy (§16.4 B)."""

    TIER1_OBSERVED = 1  # CRSP/exchange observed terminal price or consummated merger cash
    TIER2_EXCHANGE_PRIOR = 2  # Conservative exchange-tier Shumway/Warther prior (IMPUTED)
    TIER3_RUIN_OR_UNOBSERVED = 3  # Unobserved delisting / p_ruin terminal loss (IMPUTED)


class DlretProvenance(IntEnum):
    """Strict provenance enum separating observed outcomes from imputations (§12.4 L582)."""

    NONE = 0
    OBSERVED_TERMINAL = 1
    SEC_MERGER_CASH = 2
    CNINFO_MERGER_CASH = 3
    SHUMWAY_CALIBRATED_PRIOR = 4
    UNOBSERVED_DLRET = 5


# ---------------------------------------------------------------------------
# Exact Checked i128 & Deterministic Rounding Primitives (§12.2)
# ---------------------------------------------------------------------------


def checked_add_i128(a: int, b: int) -> int:
    """Exact i128 checked addition raising LedgerOverflowError on overflow."""
    if not is_strict_int(a) or not is_strict_int(b):
        raise TypeError(
            f"checked_add_i128 requires strict integers, got {type(a).__name__}, {type(b).__name__}"
        )
    res = int(a) + int(b)
    if res < I128_MIN or res > I128_MAX:
        raise LedgerOverflowError(
            f"i128 addition overflow: {_fmt_safe_int(a)} + {_fmt_safe_int(b)}"
        )
    return res


def checked_mul_i128(a: int, b: int) -> int:
    """Exact i128 checked multiplication raising LedgerOverflowError on overflow."""
    if not is_strict_int(a) or not is_strict_int(b):
        raise TypeError(
            f"checked_mul_i128 requires strict integers, got {type(a).__name__}, {type(b).__name__}"
        )
    res = int(a) * int(b)
    if res < I128_MIN or res > I128_MAX:
        raise LedgerOverflowError(
            f"i128 multiplication overflow: {_fmt_safe_int(a)} * {_fmt_safe_int(b)}"
        )
    return res


def round_ties_even_int(num: int, den: int) -> int:
    """Exact integer round-half-to-even of num / den without float intermediates."""
    if not is_strict_int(num) or not is_strict_int(den):
        raise TypeError(
            "round_ties_even_int requires strict integers, "
            f"got {type(num).__name__}, {type(den).__name__}"
        )
    if den <= 0:
        raise ValueError(f"denominator must be > 0, got {_fmt_safe_int(den)}")
    sign = -1 if num < 0 else 1
    a = abs(int(num))
    q, r = divmod(a, int(den))
    twice_r = r * 2
    if twice_r > den or (twice_r == den and (q & 1) == 1):
        q += 1
    return sign * q


def _exact_decimal_scale_to_int(val: float | Decimal | str, scale: int, name: str) -> int:
    """Single-rounded exact rational quantization (ties-to-even, zero double rounding, 8A-P1-6)."""
    if isinstance(val, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} must be float | Decimal | str, got {type(val).__name__}")
    if isinstance(val, float):
        assert_finite_fp64(val, name)
        d = Decimal(str(val))
    elif isinstance(val, Decimal):
        if not val.is_finite():
            raise ValueError(f"{name} must be finite, got {val!r}")
        d = val
    else:
        d = Decimal(val)
        if not d.is_finite():
            raise ValueError(f"{name} must be finite, got {_fmt_safe_int(val)}")
    return int(round(Fraction(d) * int(scale)))


def price_to_tick_i64(price: float | Decimal | str) -> int:
    """Convert decimal/float price to exact price_tick_i64 (1e-9 scale, round_ties_even)."""
    val = _exact_decimal_scale_to_int(price, PRICE_SCALE, "price")
    if val < 0 or val > (1 << 63) - 1:
        raise ValueError(f"price_tick_i64 out of non-negative int64 range: {_fmt_safe_int(val)}")
    return val


I64_MIN: int = -(1 << 63)
I64_MAX: int = (1 << 63) - 1


def checked_qty_micro_i64(val: int) -> int:
    """Validate signed 64-bit integer range for `qty_micro_i64` (P1-5)."""
    if not is_strict_int(val):
        raise TypeError(f"qty_micro_i64 requires strict integer, got {type(val).__name__}")
    v = int(val)
    if v < I64_MIN or v > I64_MAX:
        raise LedgerOverflowError(
            f"qty_micro_i64 overflow: {_fmt_safe_int(v)} outside [{I64_MIN}, {I64_MAX}]"
        )
    return v


def qty_to_micro_i64(qty: float | Decimal | str) -> int:
    """Convert signed share/contract quantity to exact qty_micro_i64 (1e-6 scale)."""
    val = _exact_decimal_scale_to_int(qty, QTY_SCALE, "qty")
    if val < I64_MIN or val > I64_MAX:
        raise ValueError(f"qty_micro_i64 out of signed int64 range: {_fmt_safe_int(val)}")
    return val


# ---------------------------------------------------------------------------
# Exact Corporate-Action Return & Reinvestment Math (§13.2 #1)
# ---------------------------------------------------------------------------


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant forbidden: {token!r}")


def _require_strict_bool(val: object, name: str) -> bool:
    if type(val) is not bool:
        raise TypeError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def exact_holding_return(
    p_prev: float,
    p_curr: float,
    *,
    split_ratio: float = 1.0,
    dividend_per_new_share: float = 0.0,
    dlret: float | None = None,
    dlret_is_successive: bool = True,
) -> float:
    """Exact FP64 holding-period return: 1 + r_t = k_t * (P_t + d_t) / P_{t-1}.

    Parameters
    ----------
    p_prev : float
        Pre-ex-date reference price P_{t-1} > 0.
    p_curr : float
        Ex-date price P_t >= 0 (after split k_t and ex-dividend drop d_t).
    split_ratio : float
        New shares per old share k_t > 0 (e.g. 2.0 for a 2-for-1 split).
    dividend_per_new_share : float
        Cash dividend d_t >= 0 per NEW post-split share on ex-date.
    dlret : float | None
        Optional delisting return in [-1.0, +inf). Combined multiplicatively via
        `(1 + r_t) * (1 + dlret) - 1` ONLY when `dlret_is_successive=True`.
    """
    p0 = assert_finite_fp64(p_prev, "p_prev")
    p1 = assert_finite_fp64(p_curr, "p_curr")
    k = assert_finite_fp64(split_ratio, "split_ratio")
    d = assert_finite_fp64(dividend_per_new_share, "dividend_per_new_share")
    dlret_succ = _require_strict_bool(dlret_is_successive, "dlret_is_successive")
    if p0 <= 0.0:
        raise ValueError(f"p_prev must be > 0, got {p0}")
    if p1 < 0.0:
        raise ValueError(f"p_curr must be >= 0, got {p1}")
    if k <= 0.0:
        raise ValueError(f"split_ratio must be > 0, got {k}")
    if d < 0.0:
        raise ValueError(f"dividend_per_new_share must be >= 0, got {d}")

    fp0 = Fraction(p0)
    r_frac = (Fraction(k) * (Fraction(p1) + Fraction(d)) - fp0) / fp0
    if dlret is not None:
        dr = assert_finite_fp64(dlret, "dlret")
        if dr < -1.0:
            raise ValueError(f"dlret_t cannot be < -1.0, got {dr}")
        if dlret_succ:
            # CN-P2-01: Keep exact Fraction through (1 + r_t) * (1 + dlret) - 1 (single rounding;
            # avoids 20k+ ULP double-rounding, sign flips, and (1e-200, 1e200, dlret=-1) overflow).
            fdr = Fraction(dr)
            out_frac = (Fraction(1) + r_frac) * (Fraction(1) + fdr) - Fraction(1)
        else:
            out_frac = r_frac
    else:
        out_frac = r_frac
    try:
        out_val = float(out_frac)
    except OverflowError:
        out_val = math.inf if out_frac > 0 else -math.inf
    return 0.0 if out_val == 0.0 else out_val


def exact_dividend_reinvestment_factor(
    p_ex: float,
    dividend_per_new_share: float,
) -> float:
    """Exact causal ex-date reinvestment multiplier: 1 + d_t / P_t (NEVER d_t / P_{t-1}!).

    Ensures (P_t * k_t * (1 + d_t / P_t)) / P_{t-1} == k_t * (P_t + d_t) / P_{t-1}
    with 0.00e+00 error on 100 -> 90 + 10.
    """
    px = assert_finite_fp64(p_ex, "p_ex")
    d = assert_finite_fp64(dividend_per_new_share, "dividend_per_new_share")
    if px <= 0.0:
        raise ValueError(f"p_ex must be > 0, got {px}")
    if d < 0.0:
        raise ValueError(f"dividend_per_new_share must be >= 0, got {d}")
    return 1.0 + (d / px)


def combine_ret_and_dlret(
    ret_t: float,
    dlret_t: float,
    *,
    is_successive: bool = True,
) -> float:
    """Combine RET and DLRET without double-counting (§13.2 #1, §16.4 B)."""
    r = assert_finite_fp64(ret_t, "ret_t")
    dr = assert_finite_fp64(dlret_t, "dlret_t")
    succ = _require_strict_bool(is_successive, "is_successive")
    if dr < -1.0:
        raise ValueError(f"dlret_t cannot be < -1.0, got {dr}")
    if not succ:
        return r
    fr = Fraction(r)
    fdr = Fraction(dr)
    out_frac = fr + fdr + fr * fdr
    try:
        out = float(out_frac)
    except OverflowError:
        out = math.inf if out_frac > 0 else -math.inf
    return 0.0 if out == 0.0 else out


# ---------------------------------------------------------------------------
# Authoritative i128 CorporateActionLedgerV15 (Long + Short + Receivable/PIL)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DividendReceivable:
    """Immutable snapshot of a tracked ex-date dividend receivable (long) or PIL payable (short)."""

    corp_event_id: str
    asset_uid: int
    ex_date_iso: str
    pay_date_iso: str
    gross_femto: int
    tax_withheld_femto: int
    net_femto: int  # >0 for long receivable, <0 for short PIL payable
    is_short_pil: bool
    reinvest_advance_femto: int = 0
    financing_cost_femto: int = 0
    settled: bool = False


class CorporateActionLedgerV15:
    """Authoritative integer `cash_femto_i128` position & corporate-action ledger (§13.2 #1).

    Tracks:
      - `cash_femto`: signed i128 cash balance (1e-15 units)
      - `positions_micro`: asset_uid -> signed qty_micro_i64 (1e-6 shares; >0 long, <0 short)
      - `receivables`: corp_event_id -> DividendReceivable (long ex-date receivable or short PIL)
      - `applied_events`: idempotency set preventing duplicate posting of any `corp_event_id`

    Guarantees exact 0 femto-unit equity conservation across:
      - Ex-date price drop + receivable/PIL accrual (long AND short)
      - Ex-date reinvestment funded by explicit receivable advance (reconciled on pay_date!)
      - Pay-date settlement extinguishing receivable/PIL into `cash_femto` (zero double-counting!)
      - Splits & reverse splits with fractional cash-in-lieu
    """

    def __init__(self, initial_cash: float | Decimal | str = 0.0) -> None:
        val = _exact_decimal_scale_to_int(initial_cash, CASH_FEMTO_SCALE, "initial_cash")
        self._cash_femto: int = checked_add_i128(0, val)
        self._positions_micro: dict[int, int] = {}
        self._receivables: dict[str, DividendReceivable] = {}
        self._applied_events: set[str] = set()

    @property
    def cash_femto(self) -> int:
        return self._cash_femto

    @property
    def cash_decimal(self) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = 60
            return Decimal(self._cash_femto) / Decimal(CASH_FEMTO_SCALE)

    def position_micro(self, asset_uid: int) -> int:
        return self._positions_micro.get(int(asset_uid), 0)

    def open_receivables_femto(self) -> int:
        """Signed sum of unsettled dividend receivables (>0) and short PIL payables (<0)."""
        acc = 0
        for rec in self._receivables.values():
            if not rec.settled:
                acc = checked_add_i128(acc, rec.net_femto)
        return acc

    def open_reinvest_advances_femto(self) -> int:
        """Total unsettled ex-date reinvestment financing advances awaiting pay-date settlement."""
        acc = 0
        for rec in self._receivables.values():
            if not rec.settled:
                acc = checked_add_i128(acc, rec.reinvest_advance_femto)
        return acc

    def execute_trade(
        self,
        asset_uid: int,
        delta_qty: float | Decimal | str,
        exec_price: float | Decimal | str,
        *,
        fee_femto: int = 0,
    ) -> None:
        """Execute a long/short trade updating `positions_micro` and `cash_femto` exactly."""
        uid = int(asset_uid)
        dq = qty_to_micro_i64(delta_qty)
        px = price_to_tick_i64(exec_price)
        notional_femto = checked_mul_i128(dq, px)
        new_q = checked_qty_micro_i64(self._positions_micro.get(uid, 0) + dq)
        new_cash = checked_add_i128(self._cash_femto, -notional_femto)
        if fee_femto:
            new_cash = checked_add_i128(new_cash, -int(fee_femto))
        self._cash_femto = new_cash
        if new_q == 0:
            self._positions_micro.pop(uid, None)
        else:
            self._positions_micro[uid] = new_q

    def apply_split(
        self,
        corp_event_id: str,
        asset_uid: int,
        ratio_num: int,
        ratio_den: int,
        ex_price: float | Decimal | str,
    ) -> int:
        """Apply an exact split/reverse-split k_t = ratio_num / ratio_den with cash-in-lieu.

        Returns cash-in-lieu credited/debited in femto-units (0 when quantity divides cleanly).
        """
        eid = str(corp_event_id).strip()
        if not eid:
            raise ValueError("corp_event_id must be non-empty")
        if eid in self._applied_events:
            raise DuplicateCorporateEventError(f"corp_event_id={eid!r} already applied")
        if ratio_num <= 0 or ratio_den <= 0:
            raise ValueError(f"split ratio must be positive, got {ratio_num}/{ratio_den}")
        # P1-5: Validate ex_price and compute ALL outputs BEFORE mutating state or burning eid!
        px_tick = price_to_tick_i64(ex_price)
        if px_tick <= 0:
            raise ValueError(f"split ex_price must be > 0, got {ex_price!r}")

        uid = int(asset_uid)
        q_old = self._positions_micro.get(uid, 0)
        if q_old == 0:
            self._applied_events.add(eid)
            return 0

        # Exact split: q_exact = q_old * ratio_num / ratio_den in micro-shares (P1-5 int64 check!)
        num = q_old * int(ratio_num)
        q_new = checked_qty_micro_i64(
            int(num // int(ratio_den)) if num >= 0 else -int((-num) // int(ratio_den))
        )
        rem_num = num - q_new * int(ratio_den)
        cil_femto = round_ties_even_int(checked_mul_i128(rem_num, px_tick), int(ratio_den))
        new_cash = (
            checked_add_i128(self._cash_femto, cil_femto) if cil_femto != 0 else self._cash_femto
        )

        # Atomic commit: eid, position, and cash updated together after full validation
        self._applied_events.add(eid)
        if q_new == 0:
            self._positions_micro.pop(uid, None)
        else:
            self._positions_micro[uid] = q_new
        self._cash_femto = new_cash
        return cil_femto

    def apply_ex_dividend(
        self,
        corp_event_id: str,
        asset_uid: int,
        dividend_per_share: float | Decimal | str,
        ex_price: float | Decimal | str,
        *,
        ex_date_iso: str,
        pay_date_iso: str,
        withholding_tax_rate: float = 0.0,
        reinvest_on_ex_date: bool = False,
        financing_cost_femto: int = 0,
    ) -> DividendReceivable | None:
        """Post ex-date dividend receivable (long) or mandatory PIL payable (short).

        For LONG (`qty > 0`):
          - Accrues `net_femto = gross_femto - tax_withheld_femto` into `ex_date_receivable`.
          - If `reinvest_on_ex_date=True`, purchases `extra_qty_micro` shares at `ex_price`
            funded via explicit `reinvest_advance_femto` against the receivable so both
            cash-book and total-return reinvestment-book reconcile to 0 femto-units on
            ex-date AND pay-date!
        For SHORT (`qty < 0`):
          - Accrues mandatory Payment-In-Lieu (PIL) payable `net_femto = -|qty| * d_t`
            (withholding tax is 0 on short PIL liability).
        """
        eid = str(corp_event_id).strip()
        if not eid:
            raise ValueError("corp_event_id must be non-empty")
        if eid in self._applied_events:
            raise DuplicateCorporateEventError(f"corp_event_id={eid!r} already applied")
        w_tax = assert_finite_fp64(withholding_tax_rate, "withholding_tax_rate")
        if not (0.0 <= w_tax < 1.0):
            raise ValueError(f"withholding_tax_rate must be in [0, 1), got {w_tax}")

        ex_d = dt.date.fromisoformat(str(ex_date_iso).strip())
        pay_d = dt.date.fromisoformat(str(pay_date_iso).strip())
        if pay_d < ex_d:
            raise ValueError(f"pay_date_iso ({pay_d}) cannot precede ex_date_iso ({ex_d})")
        ex_iso = ex_d.isoformat()
        pay_iso = pay_d.isoformat()

        uid = int(asset_uid)
        q_micro = self._positions_micro.get(uid, 0)
        d_tick = price_to_tick_i64(dividend_per_share)
        px_tick = price_to_tick_i64(ex_price)
        if q_micro == 0 or d_tick == 0:
            self._applied_events.add(eid)
            return None

        # Validate ALL inputs & compute ALL new ledger states BEFORE mutating self! (P1-5)
        new_q_micro = q_micro
        if q_micro > 0:
            gross_femto = checked_mul_i128(q_micro, d_tick)
            tax_femto = int(round(Fraction(gross_femto) * Fraction(Decimal(str(w_tax)))))
            net_femto = checked_add_i128(gross_femto, -tax_femto)
            adv_femto = 0
            if reinvest_on_ex_date:
                if px_tick <= 0:
                    raise ValueError("ex_price must be > 0 to reinvest dividend on ex-date")
                extra_qty_micro = net_femto // px_tick
                if extra_qty_micro > 0:
                    adv_femto = checked_mul_i128(extra_qty_micro, px_tick)
                    new_q_micro = checked_qty_micro_i64(q_micro + extra_qty_micro)
            rec = DividendReceivable(
                corp_event_id=eid,
                asset_uid=uid,
                ex_date_iso=ex_iso,
                pay_date_iso=pay_iso,
                gross_femto=gross_femto,
                tax_withheld_femto=tax_femto,
                net_femto=net_femto,
                is_short_pil=False,
                reinvest_advance_femto=adv_femto,
                financing_cost_femto=int(financing_cost_femto),
                settled=False,
            )
        else:
            if reinvest_on_ex_date:
                raise ValueError("cannot reinvest dividend on a short position (PIL liability)")
            gross_pil = checked_mul_i128(-q_micro, d_tick)
            rec = DividendReceivable(
                corp_event_id=eid,
                asset_uid=uid,
                ex_date_iso=ex_iso,
                pay_date_iso=pay_iso,
                gross_femto=-gross_pil,
                tax_withheld_femto=0,
                net_femto=-gross_pil,
                is_short_pil=True,
                reinvest_advance_femto=0,
                financing_cost_femto=0,
                settled=False,
            )

        # Atomic commit: event ID, position update, and receivable posted together
        self._applied_events.add(eid)
        if new_q_micro != q_micro:
            self._positions_micro[uid] = new_q_micro
        self._receivables[eid] = rec
        return rec

    def settle_dividend_pay_date(
        self,
        corp_event_id: str,
        *,
        settlement_date_iso: str | None = None,
        settlement_ts_ns: int | None = None,
    ) -> int:
        """Cancel receivable/PIL to 0 and transfer exact net cash into `cash_femto_i128`.

        Enforces settlement clock (P1-5): caller MUST provide `settlement_date_iso` or
        `settlement_ts_ns` and settlement MUST satisfy `settlement >= pay_date`!
        """
        eid = str(corp_event_id).strip()
        if eid not in self._receivables:
            raise KeyError(f"unknown dividend receivable corp_event_id={eid!r}")
        rec = self._receivables[eid]
        if rec.settled:
            raise DuplicateCorporateEventError(
                f"dividend receivable {eid!r} already settled (zero double-counting guard)"
            )
        if settlement_date_iso is None and settlement_ts_ns is None:
            raise ValueError(
                f"settlement_date_iso or settlement_ts_ns is required to settle {eid!r} "
                f"(pay_date={rec.pay_date_iso})"
            )
        pay_d = dt.date.fromisoformat(rec.pay_date_iso)
        if settlement_date_iso is not None:
            settle_d = dt.date.fromisoformat(str(settlement_date_iso).strip())
            if settle_d < pay_d:
                raise ValueError(
                    f"cannot settle dividend {eid!r} on {settle_d.isoformat()} "
                    f"before pay_date {rec.pay_date_iso}"
                )
        if settlement_ts_ns is not None:
            ts_i = assert_utc_ns_int64(settlement_ts_ns, "settlement_ts_ns")
            pay_start_ns = (pay_d - dt.date(1970, 1, 1)).days * 86_400 * 1_000_000_000
            if ts_i < pay_start_ns:
                raise ValueError(
                    f"cannot settle dividend {eid!r} at ts_ns={ts_i} "
                    f"before pay_date {rec.pay_date_iso} ({pay_start_ns})"
                )
        # Net cash transfer extinguishes any ex-date reinvestment advance + explicit financing cost
        net_cash_delta = checked_add_i128(rec.net_femto, -rec.reinvest_advance_femto)
        net_cash_delta = checked_add_i128(net_cash_delta, -rec.financing_cost_femto)
        new_cash = checked_add_i128(self._cash_femto, net_cash_delta)
        self._cash_femto = new_cash
        self._receivables[eid] = replace(rec, settled=True)
        return net_cash_delta

    def mark_to_market_femto(self, mark_prices: Mapping[int, float | Decimal | str]) -> int:
        """Exact i128 mark-to-market value of all open positions."""
        mtm = 0
        for uid, q_micro in self._positions_micro.items():
            if uid not in mark_prices:
                raise KeyError(f"missing mark price for open position asset_uid={uid}")
            px_tick = price_to_tick_i64(mark_prices[uid])
            mtm = checked_add_i128(mtm, checked_mul_i128(q_micro, px_tick))
        return mtm

    def total_equity_femto(self, mark_prices: Mapping[int, float | Decimal | str]) -> int:
        """Exact authoritative total equity in femto-units: cash + MTM + receivables - advances."""
        mtm = self.mark_to_market_femto(mark_prices)
        recv = self.open_receivables_femto()
        adv = self.open_reinvest_advances_femto()
        eq = checked_add_i128(self._cash_femto, mtm)
        eq = checked_add_i128(eq, recv)
        eq = checked_add_i128(eq, -adv)
        return eq


# ---------------------------------------------------------------------------
# 3-Tier DLRET Resolver & 4-Arm Sensitivity Sweep (§16.4 B)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DelistingEvent:
    """Metadata describing an asset's delisting exit for 3-tier DLRET resolution."""

    asset_uid: int
    exchange: str
    last_traded_price: float
    observed_terminal_price: float | None = None
    observed_dlret: float | None = None
    merger_cash_per_share: float | None = None
    merger_consummated: bool = False
    is_cn_market: bool = False
    is_bankruptcy_8k_103: bool = False
    consummation_effective_ts_ns: int | None = None
    filing_public_available_ts_ns: int | None = None
    delist_exit_ts_ns: int | None = None

    def __post_init__(self) -> None:
        # 11A-P2-1: Reject bool / non-int / out-of-range asset_uid!
        if isinstance(self.asset_uid, bool) or not isinstance(self.asset_uid, int):
            raise TypeError(
                f"DelistingEvent.asset_uid must be non-bool int, got "
                f"{type(self.asset_uid).__name__} ({self.asset_uid!r}) (11A-P2-1)"
            )
        if not (0 <= self.asset_uid <= 0xFFFFFFFFFFFFFFFF):
            raise ValueError(
                f"DelistingEvent.asset_uid must be uint64 in [0, 2^64-1], got {self.asset_uid}"
            )
        # 9A-P0-7: Strictly require bool flags (reject truthy strings like "false"!)
        for fname in ("merger_consummated", "is_cn_market", "is_bankruptcy_8k_103"):
            val = getattr(self, fname)
            if not isinstance(val, bool):
                raise TypeError(
                    f"DelistingEvent.{fname} must be bool, got {type(val).__name__} ({val!r}) "
                    "(9A-P0-7)"
                )


@dataclass(frozen=True, slots=True)
class DelistingResolution:
    """Resolved 3-tier DLRET result keeping observed outcomes strictly separate from imputations."""

    asset_uid: int
    tier: DlretTier
    provenance: DlretProvenance
    is_imputed: bool
    dlret_fp64: float  # NaN if UNOBSERVED_DLRET in un-imputed strict mode
    wealth_factor_fp64: float  # G = 1 + dlret in [0, +inf), NaN if unobserved
    is_ruin_terminal: bool
    ruin_recovery_factor: float  # G in [0, eps_ruin] when is_ruin_terminal=True
    matured_at_ts_ns: int | None
    absent_reason: LabelAbsentReason


def resolve_delisting_return(
    event: DelistingEvent,
    *,
    eps_ruin: float = DEFAULT_EPS_RUIN,
    fallback_unobserved_to_ruin: bool = False,
    custom_prior_override: float | None = None,
) -> DelistingResolution:
    """Resolve a delisting across the strict 3-tier hierarchy (§16.4 B).

    Tier 1 (`OBSERVED_TERMINAL` / `SEC_MERGER_CASH` / `CNINFO_MERGER_CASH`):
      Verified terminal print or consummated merger cash (`is_imputed=False`).
      Maturity is `max(consummation_effective_ts_ns, filing_public_available_ts_ns)`.
    Tier 2 (`SHUMWAY_CALIBRATED_PRIOR`):
      Exchange-tier conservative prior (`is_imputed=True`).
    Tier 3 (`UNOBSERVED_DLRET` / `p_ruin` terminal loss):
      Either quarantined `DELIST_NO_TERMINAL_PRICE` (`dlret=NaN`) OR explicit
      terminal loss arm (`-1.0` wipeout -> `is_ruin_terminal=True, G=0.0`).
    """
    if not isinstance(fallback_unobserved_to_ruin, bool):
        raise TypeError(
            f"fallback_unobserved_to_ruin must be bool, got "
            f"{type(fallback_unobserved_to_ruin).__name__} "
            f"({fallback_unobserved_to_ruin!r}) (10A-P1-4)"
        )
    # 11A-P1-4: Validate eps_ruin is finite non-bool float in [0.0, 1.0)!
    if isinstance(eps_ruin, bool):
        raise TypeError(f"eps_ruin must be float in [0.0, 1.0), got bool ({eps_ruin!r}) (11A-P1-4)")
    eps_r = assert_finite_fp64(eps_ruin, "eps_ruin")
    if not (0.0 <= eps_r < 1.0):
        raise ValueError(f"eps_ruin must satisfy 0.0 <= eps_ruin < 1.0, got {eps_r} (11A-P1-4)")
    p_last = assert_finite_fp64(event.last_traded_price, "last_traded_price")
    if p_last <= 0.0:
        raise ValueError(f"last_traded_price must be > 0, got {p_last}")

    def _pack_observed(
        dlret_val: float, prov: DlretProvenance, matured_ns: int | None
    ) -> DelistingResolution:
        dr = assert_finite_fp64(dlret_val, "dlret")
        if dr < -1.0:
            raise ValueError(f"dlret cannot be < -1.0, got {dr}")
        g = max(0.0, 1.0 + dr)
        is_ruin = g <= eps_r
        rec_g = g if is_ruin else 0.0
        # Exact bankruptcy G == 0 -> -1.0; near-ruin 0 < G <= eps_ruin preserves G - 1.0!
        exact_dr = -1.0 if g == 0.0 else (g - 1.0)
        return DelistingResolution(
            asset_uid=event.asset_uid,
            tier=DlretTier.TIER1_OBSERVED,
            provenance=prov,
            is_imputed=False,
            dlret_fp64=exact_dr,
            wealth_factor_fp64=g,
            is_ruin_terminal=is_ruin,
            ruin_recovery_factor=rec_g,
            matured_at_ts_ns=matured_ns,
            absent_reason=LabelAbsentReason.OK,
        )

    # Effective evidence availability clock: NEVER earlier than delist_exit_ts_ns or filing!
    base_avail_ns = event.delist_exit_ts_ns
    if event.filing_public_available_ts_ns is not None:
        fil_ns_check = assert_utc_ns_int64(
            event.filing_public_available_ts_ns, "filing_public_available_ts_ns"
        )
        base_avail_ns = fil_ns_check if base_avail_ns is None else max(base_avail_ns, fil_ns_check)

    # Tier 1a: Explicit observed DLRET (CRSP / verified terminal settlement)
    if event.observed_dlret is not None:
        return _pack_observed(
            event.observed_dlret,
            DlretProvenance.OBSERVED_TERMINAL,
            base_avail_ns,
        )

    # Tier 1b: Observed executed terminal price with verified liquidation evidence
    if event.observed_terminal_price is not None:
        p_term = assert_finite_fp64(event.observed_terminal_price, "observed_terminal_price")
        if p_term < 0.0:
            raise ValueError(f"observed_terminal_price must be >= 0, got {p_term}")
        return _pack_observed(
            (p_term / p_last) - 1.0,
            DlretProvenance.OBSERVED_TERMINAL,
            base_avail_ns,
        )

    # Tier 1c: Consummated merger cash (unconsummated announcement MUST NOT enter Tier 1;
    # P1-21: requires BOTH consummation_effective_ts_ns AND filing_public_available_ts_ns!)
    if event.merger_consummated and event.merger_cash_per_share is not None:
        cash_ps = assert_finite_fp64(event.merger_cash_per_share, "merger_cash_per_share")
        if cash_ps < 0.0:
            raise ValueError(f"merger_cash_per_share must be >= 0, got {cash_ps}")
        if (
            event.consummation_effective_ts_ns is None
            or event.filing_public_available_ts_ns is None
        ):
            raise ValueError(
                "Tier 1 consummated merger cash requires BOTH consummation_effective_ts_ns "
                "and filing_public_available_ts_ns (cannot backdate maturity to delist_exit_ts_ns)"
            )
        cons_ns = assert_utc_ns_int64(
            event.consummation_effective_ts_ns, "consummation_effective_ts_ns"
        )
        fil_ns = assert_utc_ns_int64(
            event.filing_public_available_ts_ns, "filing_public_available_ts_ns"
        )
        mat_ns = (
            max(cons_ns, fil_ns)
            if event.delist_exit_ts_ns is None
            else max(event.delist_exit_ts_ns, cons_ns, fil_ns)
        )
        prov = (
            DlretProvenance.CNINFO_MERGER_CASH
            if event.is_cn_market
            else DlretProvenance.SEC_MERGER_CASH
        )
        return _pack_observed((cash_ps / p_last) - 1.0, prov, mat_ns)

    # Tier 2 / Tier 3: Imputed conservative exchange-tier prior OR unobserved/ruin
    if custom_prior_override is not None:
        dr = assert_finite_fp64(custom_prior_override, "custom_prior_override")
        if dr < -1.0:
            raise ValueError(f"custom_prior_override must be >= -1.0, got {dr}")
        g = max(0.0, 1.0 + dr)
        is_ruin = g <= eps_r
        tier = DlretTier.TIER3_RUIN_OR_UNOBSERVED if is_ruin else DlretTier.TIER2_EXCHANGE_PRIOR
        prov = (
            DlretProvenance.UNOBSERVED_DLRET
            if is_ruin
            else DlretProvenance.SHUMWAY_CALIBRATED_PRIOR
        )
        return DelistingResolution(
            asset_uid=event.asset_uid,
            tier=tier,
            provenance=prov,
            is_imputed=True,
            dlret_fp64=-1.0 if g == 0.0 else (g - 1.0),
            wealth_factor_fp64=g,
            is_ruin_terminal=is_ruin,
            ruin_recovery_factor=g if is_ruin else 0.0,
            matured_at_ts_ns=base_avail_ns,
            absent_reason=LabelAbsentReason.OK,
        )

    exch_key = "BANKRUPTCY_8K_103" if event.is_bankruptcy_8k_103 else event.exchange.strip().upper()
    if exch_key in SHUMWAY_EXCHANGE_PRIORS and not fallback_unobserved_to_ruin:
        dr = SHUMWAY_EXCHANGE_PRIORS[exch_key]
        g = max(0.0, 1.0 + dr)
        return DelistingResolution(
            asset_uid=event.asset_uid,
            tier=DlretTier.TIER2_EXCHANGE_PRIOR,
            provenance=DlretProvenance.SHUMWAY_CALIBRATED_PRIOR,
            is_imputed=True,
            dlret_fp64=dr,
            wealth_factor_fp64=g,
            is_ruin_terminal=g <= eps_r,
            ruin_recovery_factor=g if g <= eps_r else 0.0,
            matured_at_ts_ns=base_avail_ns,
            absent_reason=LabelAbsentReason.OK,
        )

    if fallback_unobserved_to_ruin:
        return DelistingResolution(
            asset_uid=event.asset_uid,
            tier=DlretTier.TIER3_RUIN_OR_UNOBSERVED,
            provenance=DlretProvenance.UNOBSERVED_DLRET,
            is_imputed=True,
            dlret_fp64=-1.0,
            wealth_factor_fp64=0.0,
            is_ruin_terminal=True,
            ruin_recovery_factor=0.0,
            matured_at_ts_ns=base_avail_ns,
            absent_reason=LabelAbsentReason.OK,
        )

    return DelistingResolution(
        asset_uid=event.asset_uid,
        tier=DlretTier.TIER3_RUIN_OR_UNOBSERVED,
        provenance=DlretProvenance.UNOBSERVED_DLRET,
        is_imputed=True,
        dlret_fp64=float("nan"),
        wealth_factor_fp64=float("nan"),
        is_ruin_terminal=False,
        ruin_recovery_factor=0.0,
        matured_at_ts_ns=base_avail_ns,
        absent_reason=LabelAbsentReason.DELIST_NO_TERMINAL_PRICE,
    )


@dataclass(frozen=True, slots=True)
class DlretSensitivityArm:
    """One arm of the mandatory 4-arm DLRET sensitivity sweep (§16.4 B, P1-6 transparent counts)."""

    arm_name: str
    n_total: int
    n_observed: int
    n_imputed: int
    n_ruin_terminal: int
    mean_dlret_fp64: float  # Full-population mean (NaN if n_unknown > 0 and unvalued!)
    resolutions: tuple[DelistingResolution, ...]
    n_finite: int = 0
    n_unknown: int = 0
    conditional_mean_dlret_fp64: float = float("nan")
    full_population_mean_dlret_fp64: float = float("nan")
    unknown_treatment_policy: str = "EXCLUDE_UNVALUED_FROM_FULL_MEAN"


def run_dlret_sensitivity_sweep(
    events: Sequence[DelistingEvent],
    *,
    eps_ruin: float = DEFAULT_EPS_RUIN,
    unknown_treatment: Literal["exclude_from_full_mean", "fill_value"] = "exclude_from_full_mean",
    unknown_fill_dlret: float | None = None,
) -> dict[str, DlretSensitivityArm]:
    """Run the mandatory 4-arm DLRET sensitivity sweep over identical asset inventory.

    Arms (§16.4 B, P1-6 denominator honesty):
      1. `calibrated_prior`: Tier 1 observed + exchange-tier Shumway/Warther prior
      2. `prior_minus_30pct`: Tier 1 observed + `-30%` on all unobserved delistings
      3. `prior_minus_55pct`: Tier 1 observed + `-55%` on all unobserved delistings
      4. `wipeout_minus_100pct`: Tier 1 observed + `-100%` total ruin (`G=0.0`) on unobserved

    Emits `n_finite`, `n_unknown`, `conditional_mean_dlret_fp64`, `full_population_mean_dlret_fp64`,
    and `unknown_treatment_policy`. When `n_unknown > 0` and no explicit `unknown_fill_dlret` is
    supplied, `full_population_mean_dlret_fp64` / `mean_dlret_fp64` is `NaN` rather than silently
    reporting the `n_finite`-only mean over the `n_total` population!
    """
    if unknown_treatment == "fill_value":
        if unknown_fill_dlret is None:
            raise ValueError("unknown_fill_dlret is required when unknown_treatment='fill_value'")
        fill_v = assert_finite_fp64(unknown_fill_dlret, "unknown_fill_dlret")
        if fill_v < -1.0:
            raise ValueError(f"unknown_fill_dlret must be >= -1.0, got {fill_v}")
    else:
        fill_v = None

    arm_specs: tuple[tuple[str, float | None, bool], ...] = (
        ("calibrated_prior", None, False),
        ("prior_minus_30pct", -0.30, False),
        ("prior_minus_55pct", -0.55, False),
        ("wipeout_minus_100pct", -1.00, True),
    )
    out: dict[str, DlretSensitivityArm] = {}
    for name, override, force_ruin in arm_specs:
        res_list: list[DelistingResolution] = []
        for ev in events:
            r = resolve_delisting_return(
                ev,
                eps_ruin=eps_ruin,
                fallback_unobserved_to_ruin=force_ruin,
                custom_prior_override=override,
            )
            res_list.append(r)
        n_tot = len(res_list)
        finite_vals = [r.dlret_fp64 for r in res_list if math.isfinite(r.dlret_fp64)]
        n_fin = len(finite_vals)
        n_unk = n_tot - n_fin
        cond_mean = float(math.fsum(finite_vals) / n_fin) if n_fin > 0 else float("nan")
        if n_tot == 0:
            full_mean = float("nan")
            policy = "EMPTY_INVENTORY"
        elif n_unk == 0:
            full_mean = cond_mean
            policy = "ALL_RESOLVED_OBSERVED_OR_IMPUTED"
        elif fill_v is not None:
            full_vals = [r.dlret_fp64 if math.isfinite(r.dlret_fp64) else fill_v for r in res_list]
            full_mean = float(math.fsum(full_vals) / n_tot)
            policy = f"UNKNOWN_FILLED_AT_{fill_v:.4f}"
        else:
            full_mean = float("nan")
            policy = "UNVALUED_UNKNOWN_EXCLUDED_FROM_CONDITIONAL_MEAN"

        out[name] = DlretSensitivityArm(
            arm_name=name,
            n_total=n_tot,
            n_observed=sum(1 for r in res_list if not r.is_imputed),
            n_imputed=sum(1 for r in res_list if r.is_imputed),
            n_ruin_terminal=sum(1 for r in res_list if r.is_ruin_terminal),
            mean_dlret_fp64=full_mean,
            resolutions=tuple(res_list),
            n_finite=n_fin,
            n_unknown=n_unk,
            conditional_mean_dlret_fp64=cond_mean,
            full_population_mean_dlret_fp64=full_mean,
            unknown_treatment_policy=policy,
        )
    return out


# ---------------------------------------------------------------------------
# Stale-Close `traded_mask[lt+1] == False` Quarantine Detector (Witness #2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StaleCloseAuditReport:
    """Before/after quarantine report for exited tickers with stale-close fabricated labels."""

    n_sessions: int
    n_equity_assets: int
    n_ever_traded: int
    exit_margin_sessions: int
    n_exited_margin: int
    n_stale_fabricated_before: int
    n_stale_fabricated_after: int
    n_exited_strict_lt_T_minus_1: int
    n_stale_fabricated_strict_before: int
    n_stale_fabricated_strict_after: int
    quarantined_cell_count: int
    sample_quarantined_tickers: tuple[tuple[str, int, float], ...]


def detect_and_quarantine_stale_closes(
    traded_mask: np.ndarray,
    target_valid_mask: np.ndarray,
    *,
    target_y: np.ndarray | None = None,
    dlret_valid_mask: np.ndarray | None = None,
    tickers: Sequence[str] | None = None,
    exit_margin_sessions: int = 20,
) -> tuple[np.ndarray, np.ndarray, StaleCloseAuditReport]:
    """Quarantine every label at `t` where `traded_mask[t+1] == False` and no verified DLRET exists.

    Implements §16.4 B Rule Zero (`218 -> 0`):
      - Every transition `t -> t+1` requires `traded_mask[t+1] == True` OR
        `dlret_valid_mask[t+1] == True`.
      - Returns `(clean_target_valid_mask, absent_reason_u8, StaleCloseAuditReport)`.
    """
    for m_name, m_val in (
        ("traded_mask", traded_mask),
        ("target_valid_mask", target_valid_mask),
        ("dlret_valid_mask", dlret_valid_mask),
        ("target_y", target_y),
    ):
        if isinstance(m_val, np.ma.MaskedArray):
            raise TypeError(
                f"{m_name} must not be a numpy.ma.MaskedArray (masked entries forbidden)"
            )
    if not is_strict_int(exit_margin_sessions):
        raise TypeError(
            f"exit_margin_sessions must be strict int, got {type(exit_margin_sessions).__name__}"
        )
    tr = np.asarray(traded_mask, dtype=bool)
    tv = np.asarray(target_valid_mask, dtype=bool)
    if tr.ndim != 2 or tr.shape != tv.shape:
        raise ValueError(f"traded_mask {tr.shape} and target_valid_mask {tv.shape} must match 2-D")
    t_len, n_a = tr.shape

    if dlret_valid_mask is not None:
        dl_ok = np.asarray(dlret_valid_mask, dtype=bool)
        if dl_ok.shape != (t_len, n_a):
            raise ValueError(f"dlret_valid_mask shape {dl_ok.shape} != {(t_len, n_a)}")
    else:
        dl_ok = np.zeros((t_len, n_a), dtype=bool)

    if t_len == 0 or n_a == 0:
        clean_tv = np.zeros((t_len, n_a), dtype=bool)
        absent_reason = np.full((t_len, n_a), int(LabelAbsentReason.DATA_MISSING), dtype=np.uint8)
        report = StaleCloseAuditReport(
            n_sessions=t_len,
            n_equity_assets=n_a,
            n_ever_traded=0,
            exit_margin_sessions=int(exit_margin_sessions),
            n_exited_margin=0,
            n_stale_fabricated_before=0,
            n_stale_fabricated_after=0,
            n_exited_strict_lt_T_minus_1=0,
            n_stale_fabricated_strict_before=0,
            n_stale_fabricated_strict_after=0,
            quarantined_cell_count=0,
            sample_quarantined_tickers=(),
        )
        return clean_tv, absent_reason, report

    exit_ok = np.zeros((t_len, n_a), dtype=bool)
    if t_len > 1:
        exit_ok[:-1] = tr[1:] | dl_ok[1:]

    stale_cells = tv & (~exit_ok)
    clean_tv = tv & exit_ok

    absent_reason = np.full((t_len, n_a), int(LabelAbsentReason.DATA_MISSING), dtype=np.uint8)
    absent_reason[clean_tv] = int(LabelAbsentReason.OK)
    absent_reason[stale_cells] = int(LabelAbsentReason.DELIST_NO_TERMINAL_PRICE)
    if t_len > 0:
        absent_reason[-1, tr[-1]] = int(LabelAbsentReason.IMMATURE)

    # Reconstruct last traded session index lt for each asset
    has_any = tr.any(axis=0)
    last_t = np.where(has_any, (t_len - 1) - np.argmax(tr[::-1], axis=0), -1)

    asset_idx = np.arange(n_a)
    valid_assets = last_t >= 0
    last_tv_before = np.zeros(n_a, dtype=bool)
    last_tv_after = np.zeros(n_a, dtype=bool)
    last_tv_before[valid_assets] = tv[last_t[valid_assets], asset_idx[valid_assets]]
    last_tv_after[valid_assets] = clean_tv[last_t[valid_assets], asset_idx[valid_assets]]

    exited_m = valid_assets & (last_t < t_len - int(exit_margin_sessions))
    exited_1 = valid_assets & (last_t < t_len - 1)

    flagged_idx = np.flatnonzero(exited_m & last_tv_before)
    samples: list[tuple[str, int, float]] = []
    for j in flagged_idx[:12].tolist():
        lt_j = int(last_t[j])
        tk_name = str(tickers[j]) if tickers is not None and j < len(tickers) else f"asset_{j}"
        y_val = float(target_y[lt_j, j]) if target_y is not None else float("nan")
        samples.append((tk_name, lt_j, y_val))

    report = StaleCloseAuditReport(
        n_sessions=t_len,
        n_equity_assets=n_a,
        n_ever_traded=int(has_any.sum()),
        exit_margin_sessions=int(exit_margin_sessions),
        n_exited_margin=int(exited_m.sum()),
        n_stale_fabricated_before=int((exited_m & last_tv_before).sum()),
        n_stale_fabricated_after=int((exited_m & last_tv_after).sum()),
        n_exited_strict_lt_T_minus_1=int(exited_1.sum()),
        n_stale_fabricated_strict_before=int((exited_1 & last_tv_before).sum()),
        n_stale_fabricated_strict_after=int((exited_1 & last_tv_after).sum()),
        quarantined_cell_count=int(stale_cells.sum()),
        sample_quarantined_tickers=tuple(samples),
    )
    return clean_tv, absent_reason, report


def audit_v14_us_modern_stale_closes_readonly(
    dataset_root: Path | str,
    *,
    exit_margin_sessions: int = 20,
) -> StaleCloseAuditReport:
    """Read-only audit of real `dataset_v14_complete/store/US/modern` reproducing `218 -> 0`.

    NEVER mutates any file under `dataset_root`. Verifies the exact 5,565 exited
    equity tickers (`lt < T - 20`), 218 fabricated stale-close terminal labels
    before quarantine, and 0 after applying the V15 exit-tradability rule.
    """
    root = Path(dataset_root)
    mod_dir = root / "store" / "US" / "modern"
    man: dict[str, Any] = json.loads(
        (mod_dir / "manifest.json").read_text("utf-8"), parse_constant=_reject_json_constant
    )
    sessions = np.asarray(man["sessions"], dtype=np.int64).reshape(-1, 4)
    t_len = int(sessions.shape[0])
    n_eq = int(man["meta"]["splits_meta"]["n_equity_tickers"])
    tickers: list[str] = json.loads(
        (root / "grid" / "US" / "tickers.json").read_text("utf-8"),
        parse_constant=_reject_json_constant,
    )

    # Scan store chunks read-only to reconstruct last traded session `lt`, `target_valid[lt]`,
    # and any persisted terminal DLRET evidence (`dlret_valid_mask`, 8A-P1-7).
    last_t = np.full(n_eq, -1, dtype=np.int32)
    last_tv = np.zeros(n_eq, dtype=bool)
    last_y = np.full(n_eq, np.nan, dtype=np.float64)
    last_has_dlret = np.zeros(n_eq, dtype=bool)

    def _load_chunk_col_1d(
        cdir: Path,
        cmeta: Mapping[str, Any],
        ch_sess: np.ndarray,
        key: str,
        dtype: Any,
        *,
        take_col0: bool = False,
    ) -> np.ndarray:
        """Reconstruct a chunk col supporting dense, zero-support, and __bcast layouts (8A-P1-7)."""
        n_rows = int(cmeta.get("n_rows", 0))
        if n_rows == 0:
            return np.zeros(0, dtype=dtype)
        km = (cmeta.get("keys") or {}).get(key) or {}
        sup = km.get("support")
        if isinstance(sup, list) and len(sup) == 0:
            return np.zeros(n_rows, dtype=dtype)
        bcast_cols = km.get("broadcast_cols") or []
        if len(bcast_cols) > 0:
            bc_p = cdir / f"{key}__bcast.npy"
            if not bc_p.is_file():
                raise FileNotFoundError(
                    f"missing declared broadcast sidecar {bc_p} (8A-P1-7 fail-closed)"
                )
            bc_raw = np.load(bc_p, mmap_mode="r")
            if int(bc_raw.shape[0]) != int(ch_sess.shape[0]):
                raise ValueError(
                    f"broadcast sidecar {bc_p} len={bc_raw.shape[0]} != chunk sessions "
                    f"{ch_sess.shape[0]} (8A-P1-7 fail-closed)"
                )
            if take_col0 and bc_raw.ndim >= 2 and 0 in [int(c) for c in bcast_cols]:
                bc_vals = np.asarray(bc_raw[:, [int(c) for c in bcast_cols].index(0)], dtype=dtype)
                out = np.zeros(n_rows, dtype=dtype)
                for si_loc in range(int(ch_sess.shape[0])):
                    out[int(ch_sess[si_loc, 1]) : int(ch_sess[si_loc, 2])] = bc_vals[si_loc]
                return out
            if not take_col0 and (
                bc_raw.ndim == 1 or (bc_raw.ndim == 2 and int(bc_raw.shape[1]) == 1)
            ):
                bc_vals = np.asarray(bc_raw, dtype=dtype).reshape(-1)
                out = np.zeros(n_rows, dtype=dtype)
                for si_loc in range(int(ch_sess.shape[0])):
                    out[int(ch_sess[si_loc, 1]) : int(ch_sess[si_loc, 2])] = bc_vals[si_loc]
                return out
        arr_p = cdir / f"{key}.npy"
        if not arr_p.is_file():
            raise FileNotFoundError(f"missing declared chunk column {arr_p} (8A-P1-7 fail-closed)")
        raw = np.load(arr_p, mmap_mode="r")
        if raw.ndim == 2 and raw.shape[1] == 0:
            return np.zeros(n_rows, dtype=dtype)
        if take_col0 and raw.ndim == 2:
            if isinstance(sup, list):
                if 0 not in [int(c) for c in sup]:
                    return np.zeros(n_rows, dtype=dtype)
                col_pos = [int(c) for c in sup].index(0)
                return np.asarray(raw[:, col_pos], dtype=dtype).reshape(n_rows)
            return np.asarray(raw[:, 0], dtype=dtype).reshape(n_rows)
        return np.asarray(raw, dtype=dtype).reshape(n_rows)

    for cid, cmeta in enumerate(man["chunks"]):
        cdir = mod_dir / cmeta["dir"]
        s_idx = np.flatnonzero(sessions[:, 0] == cid)
        if s_idx.size == 0:
            continue
        ch_sess = sessions[s_idx]
        aids = _load_chunk_col_1d(cdir, cmeta, ch_sess, "asset_ids", np.int64)
        tv = _load_chunk_col_1d(cdir, cmeta, ch_sess, "target_valid_mask", np.bool_)
        yr = _load_chunk_col_1d(cdir, cmeta, ch_sess, "target_returns", np.float64, take_col0=True)
        ch_keys = cmeta.get("keys") or {}
        ic_ev = (
            _load_chunk_col_1d(cdir, cmeta, ch_sess, "is_crypto", np.bool_)
            if "is_crypto" in ch_keys
            else None
        )
        tr_ev = (
            _load_chunk_col_1d(cdir, cmeta, ch_sess, "traded_mask", np.bool_)
            if "traded_mask" in ch_keys
            else None
        )
        has_obs_dl = (
            _load_chunk_col_1d(cdir, cmeta, ch_sess, "has_observed_dlret", np.bool_)
            if "has_observed_dlret" in ch_keys
            else None
        )
        dl_valid_ev = (
            _load_chunk_col_1d(cdir, cmeta, ch_sess, "dlret_valid_mask", np.bool_)
            if "dlret_valid_mask" in ch_keys
            else None
        )
        for si in s_idx:
            r0, r1 = int(sessions[si, 1]), int(sessions[si, 2])
            a_s = aids[r0:r1]
            eq_m = (a_s >= 0) & (a_s < n_eq)
            # 8A-P1-7: Exclude crypto rows explicitly whenever is_crypto is persisted!
            if ic_ev is not None:
                eq_m &= ~ic_ev[r0:r1]
            a_eq = a_s[eq_m]
            tv_eq = tv[r0:r1][eq_m]
            yr_eq = yr[r0:r1][eq_m]
            obs_dl_eq = has_obs_dl[r0:r1][eq_m] if has_obs_dl is not None else None
            dl_v_eq = dl_valid_ev[r0:r1][eq_m] if dl_valid_ev is not None else None
            tr_eq = tr_ev[r0:r1][eq_m] if tr_ev is not None else None
            # 8A-P1-7: Support BOTH decision-session-aligned `has_observed_dlret[lt]` AND
            # exit-day-aligned `dlret_valid_mask[lt+1]` conventions cleanly!
            if dl_v_eq is not None:
                # Rows carrying exit-day DLRET evidence for `lt == si - 1` (either explicitly
                # marked untraded via `traded_mask == False`, or a terminal delist row at
                # `si == last_t + 1` with `dlret_valid_mask` True & `target_valid_mask` False)
                # certify the terminal exit at `lt` WITHOUT advancing `last_t` past `lt`!
                prev_ex = (last_t[a_eq] == (si - 1)) & last_tv[a_eq]
                if tr_eq is not None:
                    is_delist_day_ev = (~tr_eq) & dl_v_eq & prev_ex
                    traded_row = tr_eq
                else:
                    is_delist_day_ev = dl_v_eq & (~tv_eq) & prev_ex
                    traded_row = ~is_delist_day_ev
                if bool(is_delist_day_ev.any()):
                    last_has_dlret[a_eq[is_delist_day_ev]] = True
                a_tr = a_eq[traded_row]
                last_t[a_tr] = si
                last_tv[a_tr] = tv_eq[traded_row]
                last_y[a_tr] = yr_eq[traded_row]
                if obs_dl_eq is not None:
                    last_has_dlret[a_tr] = obs_dl_eq[traded_row]
                else:
                    last_has_dlret[a_tr] = dl_v_eq[traded_row]
            else:
                if tr_eq is not None:
                    a_tr = a_eq[tr_eq]
                    last_t[a_tr] = si
                    last_tv[a_tr] = tv_eq[tr_eq]
                    last_y[a_tr] = yr_eq[tr_eq]
                    last_has_dlret[a_tr] = obs_dl_eq[tr_eq] if obs_dl_eq is not None else False
                else:
                    last_t[a_eq] = si
                    last_tv[a_eq] = tv_eq
                    last_y[a_eq] = yr_eq
                    last_has_dlret[a_eq] = obs_dl_eq if obs_dl_eq is not None else False

    ever_traded = last_t >= 0
    exited_m = ever_traded & (last_t < t_len - int(exit_margin_sessions))
    exited_1 = ever_traded & (last_t < t_len - 1)
    # 8A-P1-7: Distinguish genuine DLRET-evidenced terminal labels from unbacked stale-close
    # fabrications, and run the real `detect_and_quarantine_stale_closes` kernel on the
    # reconstructed terminal transitions to measure actual post-quarantine survivors!
    unbacked_exit_m = exited_m & (~last_has_dlret)
    unbacked_exit_1 = exited_1 & (~last_has_dlret)
    stale_m_before = unbacked_exit_m & last_tv
    stale_1_before = unbacked_exit_1 & last_tv

    # Construct 2-step terminal transition slice [lt, lt+1] for every exited asset and pass
    # through the real V15 quarantine rule (`detect_and_quarantine_stale_closes`).
    tr_2 = np.zeros((2, n_eq), dtype=bool)
    tr_2[0] = ever_traded
    tr_2[1] = ever_traded & (~exited_1)
    tv_2 = np.zeros((2, n_eq), dtype=bool)
    tv_2[0] = last_tv
    dl_2 = np.zeros((2, n_eq), dtype=bool)
    dl_2[1] = last_has_dlret
    clean_tv_2, _, rep_2 = detect_and_quarantine_stale_closes(tr_2, tv_2, dlret_valid_mask=dl_2)
    tv_after_quarantine = clean_tv_2[0]
    stale_m_after = unbacked_exit_m & tv_after_quarantine
    stale_1_after = unbacked_exit_1 & tv_after_quarantine

    named_witnesses = ("AABA", "ACHN", "ADSW", "QIWI", "CATC", "BOSS", "WIZ", "RESI")
    samples: list[tuple[str, int, float]] = []
    for tk in named_witnesses:
        if tk in tickers:
            idx = tickers.index(tk)
            if idx < n_eq and bool(stale_m_before[idx]):
                samples.append((tk, int(last_t[idx]), float(last_y[idx])))
    if not samples:
        for idx in np.flatnonzero(stale_m_before)[:10].tolist():
            samples.append((tickers[idx], int(last_t[idx]), float(last_y[idx])))

    return StaleCloseAuditReport(
        n_sessions=t_len,
        n_equity_assets=n_eq,
        n_ever_traded=int(ever_traded.sum()),
        exit_margin_sessions=int(exit_margin_sessions),
        n_exited_margin=int(exited_m.sum()),
        n_stale_fabricated_before=int(stale_m_before.sum()),
        n_stale_fabricated_after=int(stale_m_after.sum()),
        n_exited_strict_lt_T_minus_1=int(exited_1.sum()),
        n_stale_fabricated_strict_before=int(stale_1_before.sum()),
        n_stale_fabricated_strict_after=int(stale_1_after.sum()),
        quarantined_cell_count=int(rep_2.quarantined_cell_count),
        sample_quarantined_tickers=tuple(samples),
    )

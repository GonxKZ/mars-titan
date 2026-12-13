"""Independent Dual i128 / FP64 Double-Entry Accounting Verifier (`RL-02` / `RL-04`).

Independently verifies portfolio balance sheet, double-entry cash/position/dividend/fee/funding/
ruin conservation (`0` femto exact `int` + `math.fsum` FP64), monotonic non-negative fees,
absorbing bankruptcy, stale/delisted fill blocking, and insolvent cash-buy rejection.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .exact_math_py import (
    FEMTO_SCALE,
    Q32_ONE,
    TRAD_BIT_HALTED,
    V15_EXEC_BANKRUPT_HALT,
    V15_EXEC_MARGIN_LIQUIDATION,
    V15_MARGIN_AUTO,
    V15_MARGIN_CASH,
    V15_MARGIN_PORTFOLIO,
    V15_MARKET_CN_A,
    V15_MARKET_CRYPTO_24X7,
    AccountStateV3Py,
    AssetStateV3Py,
    BarInputV3Py,
    TradeOutputV3Py,
    _compute_portfolio_margin_reqs_py,
    _resolve_asset_margin_mode_py,
    mul_div_i128_ppb,
    mul_div_u128_ppb,
)


class AccountingViolationError(RuntimeError):
    """Fail-closed exception raised on any double-entry or solvency invariant breach."""


@dataclass(frozen=True, slots=True)
class DoubleEntryStepAudit:
    """Immutable per-step audit record returned by `DoubleEntryAccountingVerifier`."""

    step_idx: int
    nav_femto: int
    expected_nav_femto: int
    residual_femto: int
    fp64_nav: float
    fp64_expected_nav: float
    fp64_residual: float
    delta_mtm_femto: int
    delta_trade_pnl_femto: int
    delta_div_femto: int
    delta_fees_femto: int
    delta_funding_femto: int
    delta_ruin_writeoff_femto: int


def _resolve_mark_i64(asset: AssetStateV3Py, bar: BarInputV3Py | None = None) -> int:
    if bar is not None and bar.close_px_i64 > 0:
        return int(bar.close_px_i64)
    return int(asset.last_valid_mark_px_i64)


def _sum_unsettled_receivables(assets: Sequence[AssetStateV3Py]) -> int:
    return sum(
        int(slot.amount_femto)
        for a in assets
        for slot in a.div_receivables
        if slot.corp_event_id != 0 and slot.settled == 0
    )


class DoubleEntryAccountingVerifier:
    """Independent exact-integer (`i128` femto) + IEEE-754 `float64` double-entry ledger."""

    def __init__(
        self,
        initial_cash_femto: int,
        initial_assets: Sequence[AssetStateV3Py],
        initial_mark_prices_i64: Sequence[int] | None = None,
        *,
        initial_receivable_femto: int | None = None,
        initial_fees_femto: int = 0,
        initial_funding_pnl_femto: int = 0,
        initial_div_cash_femto: int = 0,
        initial_ruin_writeoff_femto: int = 0,
        margin_mode: int = V15_MARGIN_AUTO,
        fp64_rel_tol: float = 1e-9,
    ) -> None:
        self.margin_mode: int = int(margin_mode)
        self.fp64_rel_tol: float = float(fp64_rel_tol)
        self._marks: list[int] = [
            int(initial_mark_prices_i64[idx])
            if initial_mark_prices_i64 is not None
            else int(a.last_valid_mark_px_i64)
            for idx, a in enumerate(initial_assets)
        ]
        for a, px in zip(initial_assets, self._marks, strict=True):
            if a.qty_micro != 0 and px <= 0:
                raise AccountingViolationError(
                    f"UNVALUED_INITIAL_HOLDING: uid={a.asset_uid} qty={a.qty_micro} mark={px}"
                )
        self._qtys: list[int] = [int(a.qty_micro) for a in initial_assets]
        self._delisted: list[int] = [int(a.delisted_permanently) for a in initial_assets]
        recv0 = (
            _sum_unsettled_receivables(initial_assets)
            if initial_receivable_femto is None
            else int(initial_receivable_femto)
        )
        mtm0 = sum(q * m for q, m in zip(self._qtys, self._marks, strict=True) if q != 0)
        self.initial_nav_femto: int = int(initial_cash_femto) + recv0 + mtm0
        self.prev_nav_femto: int = self.initial_nav_femto
        self.prev_fees_femto: int = int(initial_fees_femto)
        self.prev_funding_femto: int = int(initial_funding_pnl_femto)
        self.prev_div_femto: int = int(initial_div_cash_femto)
        self.prev_ruin_writeoff_femto: int = int(initial_ruin_writeoff_femto)
        self.fp64_nav: float = float(self.initial_nav_femto) / float(FEMTO_SCALE)
        self.saw_ruin: bool = self.initial_nav_femto <= 0
        self.step_count: int = 0
        self.audits: list[DoubleEntryStepAudit] = []

    def verify_step(
        self,
        prev_assets: Sequence[AssetStateV3Py],
        bars: Sequence[BarInputV3Py],
        next_assets: Sequence[AssetStateV3Py],
        next_account: AccountStateV3Py,
        trades: Sequence[TradeOutputV3Py],
    ) -> DoubleEntryStepAudit:
        """Audit one transition; raises `AccountingViolationError` on any violation."""
        n = len(next_assets)
        if not (len(prev_assets) == len(bars) == len(trades) == len(self._qtys) == n):
            raise AccountingViolationError("ASSET_LENGTH_MISMATCH")

        # 1. Monotonic non-negative fees, fee floor & absorbing bankruptcy / phantom-rebound guard
        if next_account.fees_femto < 0:
            raise AccountingViolationError(f"NEGATIVE_FEES: fees_femto={next_account.fees_femto}")
        if next_account.fees_femto < self.prev_fees_femto:
            raise AccountingViolationError(
                f"NON_MONOTONIC_FEES: {self.prev_fees_femto} -> {next_account.fees_femto}"
            )
        delta_fees = int(next_account.fees_femto) - self.prev_fees_femto
        trade_fee_sum = sum(int(t.fee_femto) for t in trades)
        if next_account.cfg_enforce_margin_and_bankruptcy != 0 and delta_fees < trade_fee_sum:
            raise AccountingViolationError(
                f"FEE_TAMPERING: delta_fees={delta_fees} < sum(trade.fee)={trade_fee_sum}"
            )
        if self.saw_ruin:
            if any(t.exec_qty_micro != 0 for t in trades):
                raise AccountingViolationError("POST_BANKRUPTCY_ZOMBIE_TRADE")
            if next_account.nav_femto > 0:
                raise AccountingViolationError(
                    f"PHANTOM_REBOUND_AFTER_RUIN: nav_femto={next_account.nav_femto}"
                )

        # 2. Stale/delisted voluntary fill & insolvent cash-buy / negative-NAV guards
        all_cash_only = self.margin_mode == V15_MARGIN_CASH or (
            self.margin_mode == V15_MARGIN_AUTO
            and all(a.market_id == V15_MARKET_CN_A for a in next_assets)
        )
        for i, t in enumerate(trades):
            if t.exec_qty_micro != 0:
                q_prev_i = self._qtys[i]
                q_next_i = int(next_assets[i].qty_micro)
                is_stale_or_delisted = (
                    next_assets[i].mark_is_stale != 0
                    or prev_assets[i].delisted_permanently != 0
                    or next_assets[i].delisted_permanently != 0
                )
                if t.reason == V15_EXEC_MARGIN_LIQUIDATION:
                    if next_account.margin_call_active == 0 and next_account.is_bankrupt == 0:
                        raise AccountingViolationError(f"SPOOFED_LIQUIDATION_REASON: idx={i}")
                    if is_stale_or_delisted and not (
                        next_account.is_bankrupt != 0 and q_next_i == 0
                    ):
                        raise AccountingViolationError(
                            f"STALE_OR_DELISTED_FILL: idx={i} uid={next_assets[i].asset_uid}"
                        )
                    # Reject spoofed liquidation on purely risk-increasing trades!
                    tgt_d = int(bars[i].target_delta_qty_micro)
                    if (
                        (
                            q_prev_i >= 0
                            and t.exec_qty_micro > 0
                            and t.exec_qty_micro >= max(0, tgt_d)
                        )
                        or (
                            q_prev_i <= 0
                            and t.exec_qty_micro < 0
                            and t.exec_qty_micro <= min(0, tgt_d)
                        )
                    ):
                        raise AccountingViolationError(f"SPOOFED_LIQUIDATION_REASON: idx={i}")
                    if tgt_d == 0 and t.notional_femto != t.exec_qty_micro * t.exec_px_i64:
                        raise AccountingViolationError(f"TRADE_NOTIONAL_MISMATCH: idx={i}")
                elif t.reason == V15_EXEC_BANKRUPT_HALT:
                    if next_account.is_bankrupt == 0 or q_next_i != 0:
                        raise AccountingViolationError(f"SPOOFED_LIQUIDATION_REASON: idx={i}")
                else:
                    if is_stale_or_delisted:
                        raise AccountingViolationError(
                            f"STALE_OR_DELISTED_FILL: idx={i} uid={next_assets[i].asset_uid}"
                        )
                    if t.notional_femto != t.exec_qty_micro * t.exec_px_i64:
                        raise AccountingViolationError(f"TRADE_NOTIONAL_MISMATCH: idx={i}")
        if (
            all_cash_only
            and any(t.exec_qty_micro > 0 for t in trades)
            and next_account.cash_femto < 0
        ):
            raise AccountingViolationError(f"INSOLVENT_CASH_BUY: cash={next_account.cash_femto}")
        if next_account.cfg_enforce_margin_and_bankruptcy != 0 and next_account.nav_femto < 0:
            raise AccountingViolationError(f"INSOLVENT_NEGATIVE_NAV: nav={next_account.nav_femto}")

        # 3. Exact Balance Sheet Identity (i128 + FP64)
        live_recv = _sum_unsettled_receivables(next_assets)
        if next_account.receivable_femto != live_recv:
            raise AccountingViolationError(
                f"RECEIVABLE_MISMATCH: account={next_account.receivable_femto} != slots={live_recv}"
            )
        next_marks: list[int] = []
        mtm_femto = 0
        fp64_mtm_terms: list[float] = []
        for a_next, bar in zip(next_assets, bars, strict=True):
            m_px = _resolve_mark_i64(a_next, bar)
            if a_next.qty_micro != 0 and m_px <= 0:
                raise AccountingViolationError(f"UNVALUED_HOLDING: uid={a_next.asset_uid}")
            next_marks.append(m_px)
            if a_next.qty_micro != 0:
                pv = int(a_next.qty_micro) * m_px
                mtm_femto += pv
                fp64_mtm_terms.append(float(pv) / float(FEMTO_SCALE))
        bs_nav = int(next_account.cash_femto) + int(next_account.receivable_femto) + mtm_femto
        if bs_nav != int(next_account.nav_femto):
            raise AccountingViolationError(
                f"BALANCE_SHEET_MISMATCH: cash+recv+mtm={bs_nav} != nav={next_account.nav_femto}"
            )
        if next_account.cfg_enforce_margin_and_bankruptcy != 0 and next_account.is_bankrupt == 0:
            long_mkt = [0, 0, 0, 0]
            short_mkt = [0, 0, 0, 0]
            liq_long_mkt = [False, False, False, False]
            liq_short_mkt = [False, False, False, False]
            has_actionable_liquid = False
            for a_next, bar, m_px in zip(next_assets, bars, next_marks, strict=True):
                if a_next.qty_micro > 0:
                    long_mkt[a_next.market_id] += int(a_next.qty_micro) * m_px
                elif a_next.qty_micro < 0:
                    short_mkt[a_next.market_id] += abs(int(a_next.qty_micro) * m_px)
                am = _resolve_asset_margin_mode_py(int(next_account.margin_mode), a_next.market_id)
                if (
                    am != V15_MARGIN_CASH
                    and a_next.qty_micro != 0
                    and a_next.delisted_permanently == 0
                    and (a_next.tradability_bits & TRAD_BIT_HALTED) == 0
                    and bar.close_px_i64 > 0
                    and a_next.mark_is_stale == 0
                    and not (
                        a_next.market_id == V15_MARKET_CN_A and a_next.sellable_start_micro <= 0
                    )
                ):
                    if a_next.qty_micro > 0:
                        liq_long_mkt[a_next.market_id] = True
                    else:
                        liq_short_mkt[a_next.market_id] = True
                    if am != V15_MARGIN_PORTFOLIO:
                        has_actionable_liquid = True
            for mk in range(4):
                am = _resolve_asset_margin_mode_py(int(next_account.margin_mode), mk)
                if am == V15_MARGIN_PORTFOLIO:
                    l_n, s_n = long_mkt[mk], short_mkt[mk]
                    if (
                        (liq_long_mkt[mk] and liq_short_mkt[mk])
                        or (l_n > s_n and liq_long_mkt[mk])
                        or (s_n > l_n and liq_short_mkt[mk])
                    ):
                        has_actionable_liquid = True
            ok_mr, _init_req, maint_req = _compute_portfolio_margin_reqs_py(
                int(next_account.margin_mode),
                int(next_account.max_leverage_x),
                long_mkt,
                short_mkt,
            )
            if (
                ok_mr
                and int(next_account.nav_femto) < maint_req
                and (next_account.margin_call_active == 0 or has_actionable_liquid)
            ):
                raise AccountingViolationError(
                    f"INSOLVENT_UNDERMARGINED: nav={next_account.nav_femto} < maint={maint_req}"
                )

        # 4. Independent Double-Entry Flow Conservation + Anti-Tamper Checks
        delta_mtm_femto = 0
        delta_trade_pnl_femto = 0
        expected_funding = 0
        fp64_flow_terms: list[float] = [self.fp64_nav]
        for i in range(n):
            q_prev, m_prev = self._qtys[i], self._marks[i]
            q_next = int(next_assets[i].qty_micro)
            just_delisted = (
                self._delisted[i] == 0 and int(next_assets[i].delisted_permanently) != 0
            )
            p_eff = max(0, int(bars[i].delist_recovery_px_i64)) if just_delisted else next_marks[i]
            if q_prev != 0:
                mtm_i = q_prev * (p_eff - m_prev)
                delta_mtm_femto += mtm_i
                fp64_flow_terms.append(float(mtm_i) / float(FEMTO_SCALE))
            dq_trade = int(trades[i].exec_qty_micro)
            if not just_delisted and q_next != q_prev + dq_trade:
                raise AccountingViolationError(f"POSITION_CONSERVATION_MISMATCH: idx={i}")
            if dq_trade != 0 or trades[i].notional_femto != 0:
                tpnl_i = dq_trade * p_eff - int(trades[i].notional_femto)
                delta_trade_pnl_femto += tpnl_i
                fp64_flow_terms.append(float(tpnl_i) / float(FEMTO_SCALE))
            if (
                next_account.is_bankrupt == 0
                and next_account.margin_call_active == 0
                and next_assets[i].market_id == V15_MARKET_CRYPTO_24X7
                and q_next != 0
                and bars[i].funding_rate_ppb != 0
                and p_eff > 0
            ):
                ok_f, f_i = mul_div_i128_ppb(q_next * p_eff, int(bars[i].funding_rate_ppb))
                if not ok_f:
                    raise AccountingViolationError("FUNDING_OVERFLOW")
                expected_funding += f_i

        delta_div = int(next_account.div_cash_femto) - self.prev_div_femto
        delta_funding = int(next_account.funding_pnl_femto) - self.prev_funding_femto
        delta_ruin = int(next_account.realized_ruin_writeoff_femto) - self.prev_ruin_writeoff_femto
        if delta_div != 0 and all(b.dividend_px_i64 == 0 for b in bars):
            raise AccountingViolationError(f"PHANTOM_DIVIDEND_INJECTION: delta_div={delta_div}")
        if delta_ruin != 0 and next_account.is_bankrupt == 0:
            raise AccountingViolationError(f"PHANTOM_RUIN_WRITEOFF: delta_ruin={delta_ruin}")
        if (
            next_account.cfg_enforce_margin_and_bankruptcy != 0
            and next_account.is_bankrupt == 0
            and next_account.margin_call_active == 0
            and delta_funding != expected_funding
        ):
            raise AccountingViolationError(
                f"FUNDING_MISMATCH: delta={delta_funding} != expected={expected_funding}"
            )

        eff_delta_funding = (
            delta_funding if next_account.cfg_enforce_margin_and_bankruptcy != 0 else 0
        )
        expected_nav = (
            self.prev_nav_femto
            + delta_mtm_femto
            + delta_trade_pnl_femto
            + delta_div
            - delta_fees
            - eff_delta_funding
            + delta_ruin
        )
        residual_femto = int(next_account.nav_femto) - expected_nav
        if residual_femto != 0:
            raise AccountingViolationError(
                f"DOUBLE_ENTRY_FLOW_MISMATCH: residual_femto={residual_femto} "
                f"(actual={next_account.nav_femto}, expected={expected_nav})"
            )

        fp64_flow_terms.extend(
            [
                float(delta_div) / float(FEMTO_SCALE),
                -float(delta_fees) / float(FEMTO_SCALE),
                -float(eff_delta_funding) / float(FEMTO_SCALE),
                float(delta_ruin) / float(FEMTO_SCALE),
            ]
        )
        fp64_expected = math.fsum(fp64_flow_terms)
        fp64_actual = math.fsum(
            [
                float(next_account.cash_femto) / float(FEMTO_SCALE),
                float(next_account.receivable_femto) / float(FEMTO_SCALE),
                *fp64_mtm_terms,
            ]
        )
        fp64_residual = fp64_actual - fp64_expected
        scale_usd = max(1.0, abs(float(self.initial_nav_femto) / float(FEMTO_SCALE)))
        if not math.isfinite(fp64_residual) or abs(fp64_residual) > self.fp64_rel_tol * scale_usd:
            raise AccountingViolationError(
                f"FP64_CONSERVATION_DRIFT: residual={fp64_residual:.3e}"
            )

        audit = DoubleEntryStepAudit(
            step_idx=self.step_count,
            nav_femto=int(next_account.nav_femto),
            expected_nav_femto=expected_nav,
            residual_femto=residual_femto,
            fp64_nav=fp64_actual,
            fp64_expected_nav=fp64_expected,
            fp64_residual=fp64_residual,
            delta_mtm_femto=delta_mtm_femto,
            delta_trade_pnl_femto=delta_trade_pnl_femto,
            delta_div_femto=delta_div,
            delta_fees_femto=delta_fees,
            delta_funding_femto=eff_delta_funding,
            delta_ruin_writeoff_femto=delta_ruin,
        )
        self.audits.append(audit)
        self._qtys = [int(a.qty_micro) for a in next_assets]
        self._marks = next_marks
        self._delisted = [int(a.delisted_permanently) for a in next_assets]
        self.prev_nav_femto = int(next_account.nav_femto)
        self.prev_fees_femto = int(next_account.fees_femto)
        self.prev_funding_femto = int(next_account.funding_pnl_femto)
        self.prev_div_femto = int(next_account.div_cash_femto)
        self.prev_ruin_writeoff_femto = int(next_account.realized_ruin_writeoff_femto)
        self.fp64_nav = fp64_actual
        self.saw_ruin = (
            self.saw_ruin or (next_account.is_bankrupt != 0) or (next_account.nav_femto <= 0)
        )
        self.step_count += 1
        return audit

    @staticmethod
    def estimate_terminal_liquidation_cost_femto(
        assets: Sequence[AssetStateV3Py],
        bars: Sequence[BarInputV3Py],
        *,
        impact_lambda_q32: int = Q32_ONE // 4,
    ) -> int:
        """Exact `i128` terminal exit liquidation cost (fees + taxes + sqrt impact)."""
        total_cost = 0
        for a, b in zip(assets, bars, strict=True):
            if a.qty_micro == 0:
                continue
            px = _resolve_mark_i64(a, b)
            if px <= 0:
                raise AccountingViolationError(f"UNVALUED_TERMINAL_HOLDING: uid={a.asset_uid}")
            abs_not = abs(int(a.qty_micro) * px)
            exit_tax = int(b.sell_tax_ppb) if a.qty_micro > 0 else int(b.buy_tax_ppb)
            ok_f, fee_cost = mul_div_u128_ppb(abs_not, max(0, int(b.commission_ppb) + exit_tax))
            if not ok_f:
                raise AccountingViolationError("TERMINAL_FEE_OVERFLOW")
            imp_cost = 0
            if b.adv_micro > 0 and b.sigma_q32 > 0 and impact_lambda_q32 > 0:
                part_ratio = math.sqrt(float(abs(a.qty_micro)) / float(b.adv_micro))
                imp_cost = max(
                    1,
                    int(
                        round(
                            abs_not
                            * (float(b.sigma_q32) / float(Q32_ONE))
                            * (float(impact_lambda_q32) / float(Q32_ONE))
                            * part_ratio
                        )
                    ),
                )
            total_cost += fee_cost + imp_cost
        return total_cost


__all__ = [
    "AccountingViolationError",
    "DoubleEntryAccountingVerifier",
    "DoubleEntryStepAudit",
]

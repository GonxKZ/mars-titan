"""GTA-VI-Fidelity Deterministic Multi-Asset World Stepper V3 (`WorldStepperV3`).

Features:
- Unbounded `N` assets (tested up to `N >= 10,370` & `12,289`) with zero hardcoded `4096/8192` caps.
- Dual-backend execution: `"cpp"` (bare-metal C++20 `libv15_world_sim_core.so`), `"python"`
  (arbitrary-precision exact mirror), and `"verify_parity"` (asserts literal 0-bit SHA-256 equality
  between C++20 and Python at every single step!).
- Endogenous `(side, price_tick_i64)` 10-level LOB depletion + Level-33 conservative overflow
  bucket + Obizhaeva-Wang exponential resilience decay.
- Multi-horizon PnL accounting in authoritative `cash_femto_i128` + `DD64Py` continuous sums.
- Strict zero-lookahead causal observation wall (`obs_t` strictly `<= decision_ts_ns`).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from typing import Literal

import numpy as np

from mars_titan.v15.contracts.types import _fmt_safe_int
from mars_titan.v15.stats.certification_v15 import StatCertificationEngineV15
from mars_titan.v15.stats.purged_scaler_v15 import _safe_std_fp64

from .double_entry_ledger import DoubleEntryAccountingVerifier
from .exact_math_py import (
    FEMTO_SCALE,
    LN2_Q32,
    PRICE_TICK_SCALE,
    Q32_ONE,
    QTY_MICRO_SCALE,
    V15_MARGIN_AUTO,
    V15_MARGIN_CRYPTO_PERP,
    V15_OW_IMPACT_LEGACY_SQRT,
    V15_OW_IMPACT_LINEAR_GATHERAL,
    V15_SIM_OK,
    AccountStateV3Py,
    AssetStateV3Py,
    BarInputV3Py,
    DD64Py,
    FlatBookL2Py,
    StepConfigV3Py,
    TradeOutputV3Py,
    V15NativeWorldSimBridge,
    dd64_sum_py,
    sha256_state_digest_py,
    step_world_v3_py,
)
from .exchange_laws import RiskEnvelopeLaw, TripleBarrierGateDecision


@dataclass(frozen=True, slots=True)
class WorldRolloutCertificationDecision:
    """Production Tier A rollout certification decision via `StatCertificationEngineV15`."""

    certified: bool
    n_sessions: int
    n_effective: int
    min_effective_samples: int
    naive_ann_sharpe: float
    lo_ann_sharpe: float
    sr_se_effective: float
    dsr_eo: float
    dsr_threshold: float
    reason: str


def _require_strict_int(val: object, name: str) -> int:
    if isinstance(val, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(val, int):
        raise ValueError(
            f"{name} must be a strict int (not bool/float/NaN), got {_fmt_safe_int(val)}"
        )
    return val


@dataclass(frozen=True, slots=True)
class CausalMarketEvent:
    """Point-in-time market observation stamped with exact event & availability timestamps."""

    asset_uid: int
    event_ts_ns: int
    avail_ts_ns: int
    price_px_i64: int
    volume_micro: int
    feature_values: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        # 10B-P0-3: Reject NaN/float/bool timestamps at construction so NaN can never bypass filter!
        _require_strict_int(self.asset_uid, "CausalMarketEvent.asset_uid")
        _require_strict_int(self.event_ts_ns, "CausalMarketEvent.event_ts_ns")
        _require_strict_int(self.avail_ts_ns, "CausalMarketEvent.avail_ts_ns")
        _require_strict_int(self.price_px_i64, "CausalMarketEvent.price_px_i64")
        _require_strict_int(self.volume_micro, "CausalMarketEvent.volume_micro")


@dataclass(frozen=True, slots=True)
class WorldStepReceipt:
    """Immutable receipt returned after each deterministic world transition."""

    step_idx: int
    status: int
    decision_ts_ns: int
    open_ts_ns: int
    close_ts_ns: int
    account: AccountStateV3Py
    trades: tuple[TradeOutputV3Py, ...]
    step_sha256: str
    nav_delta_femto: int
    gross_exposure_notional_femto: int
    net_exposure_notional_femto: int

    @property
    def state_sha256(self) -> str:
        return self.step_sha256

    @property
    def cash_end_femto(self) -> int:
        return int(self.account.cash_femto)

    @property
    def nav_end_femto(self) -> int:
        return int(self.account.nav_femto)


@dataclass
class WorldStepperConfig:
    world_seed: int = 42
    env_id: int = 0
    rho_ow_step_q32: int = LN2_Q32
    rho_refill_q32: int = Q32_ONE // 10
    ow_lambda_trans_q32: int = Q32_ONE // 4
    ow_lambda_perm_q32: int = Q32_ONE // 8
    strict_depl_overflow: bool = False
    backend: Literal["cpp", "python", "verify_parity"] = "cpp"
    pnl_horizons: tuple[int, ...] = (1, 5, 21, 63, 252)
    enforce_margin_and_bankruptcy: bool = True
    margin_mode: int = V15_MARGIN_AUTO
    max_leverage_x: int = 0
    ow_impact_mode: int = V15_OW_IMPACT_LEGACY_SQRT
    verify_double_entry: bool = False


@dataclass
class MultiHorizonPnLTracker:
    """Exact femto-cash NAV ledger + exact session & cumulative PnL accounting."""

    nav_history_femto: list[int] = field(default_factory=list)
    step_returns_fp64: list[float] = field(default_factory=list)
    # 10B-P0-1: Aggregate intraday steps onto distinct UTC sessions (day_id, close_nav, saw_nonpos).
    session_close_navs: list[tuple[int, int, bool]] = field(default_factory=list)

    def record(self, nav_femto: int, *, session_day_id: int | None = None) -> int:
        prev = self.nav_history_femto[-1] if self.nav_history_femto else nav_femto
        delta = nav_femto - prev
        # 9B-P1-16: Preserve EVERY transition across non-positive NAV (emit NaN, never drop!).
        if self.nav_history_femto:
            if prev > 0:
                self.step_returns_fp64.append(float(Fraction(delta, prev)))
            else:
                self.step_returns_fp64.append(float("nan"))
            if session_day_id is not None:
                day_i = _require_strict_int(session_day_id, "session_day_id")
                hit_nonpos = nav_femto <= 0 or prev <= 0
                if self.session_close_navs and self.session_close_navs[-1][0] == day_i:
                    _, _, prev_nonpos = self.session_close_navs[-1]
                    self.session_close_navs[-1] = (day_i, nav_femto, prev_nonpos or hit_nonpos)
                else:
                    self.session_close_navs.append((day_i, nav_femto, hit_nonpos))
        self.nav_history_femto.append(nav_femto)
        return delta

    def session_returns_fp64(self) -> list[float]:
        """Exact session-aggregated returns (one return per distinct UTC trading session)."""
        if not self.session_close_navs:
            return list(self.step_returns_fp64)
        if not self.nav_history_femto:
            return []
        prev_nav = self.nav_history_femto[0]
        out: list[float] = []
        for _day_id, close_nav, saw_nonpos in self.session_close_navs:
            if prev_nav <= 0 or saw_nonpos:
                out.append(float("nan"))
            else:
                out.append(float(Fraction(close_nav - prev_nav, prev_nav)))
            prev_nav = close_nav
        return out

    def horizon_pnl_femto(self, horizon: int) -> int | None:
        if horizon <= 0 or len(self.nav_history_femto) <= horizon:
            return None
        return self.nav_history_femto[-1] - self.nav_history_femto[-1 - horizon]

    def summary(
        self, horizons: Sequence[int] = (1, 5, 21, 63, 252)
    ) -> dict[str, float | int | None]:
        # 9B-P2-1: Exact rational telescoping cumulative return (nav[-1]/nav[0] - 1) on strictly
        # positive NAV trajectories so round trips like 2^54 -> 1 -> 2^54 return exact 0.0!
        if not self.step_returns_fp64:
            cum_ret = 0.0
        elif any(n <= 0 for n in self.nav_history_femto[:-1]):
            cum_ret = float("nan")
        else:
            cum_ret = float(
                Fraction(
                    self.nav_history_femto[-1] - self.nav_history_femto[0],
                    self.nav_history_femto[0],
                )
            )
        out: dict[str, float | int | None] = {
            "steps_recorded": max(0, len(self.nav_history_femto) - 1),
            "current_nav_femto": self.nav_history_femto[-1] if self.nav_history_femto else 0,
            "dd64_cum_return": cum_ret,
        }
        for h in horizons:
            out[f"pnl_h{h}_femto"] = self.horizon_pnl_femto(h)
        return out


class WorldStepperV3:
    """Multi-asset deterministic GTA-VI world simulator with 0-bit C++20 <-> Python parity."""

    def __init__(
        self,
        initial_assets: Sequence[AssetStateV3Py],
        initial_cash_femto: int,
        *,
        config: WorldStepperConfig | None = None,
        initial_books: Sequence[FlatBookL2Py] | None = None,
        bridge: V15NativeWorldSimBridge | None = None,
        initial_mark_prices_i64: Sequence[int] | None = None,
        initial_account: AccountStateV3Py | None = None,
    ) -> None:
        if len(initial_assets) == 0:
            raise ValueError("WorldStepperV3 requires at least 1 asset")
        # 4B-P1-2 + 5B-P2-1: Enforce strict {0,1} boolean wire flags, restore committed WorldConfig
        # from initial_account when omitted (preserving pnl_horizons/backend when supplied),
        # and fail closed if an explicit config conflicts with initial_account's committed config!
        if config is not None and not (
            isinstance(config.strict_depl_overflow, bool)
            or (
                isinstance(config.strict_depl_overflow, int)
                and config.strict_depl_overflow in (0, 1)
            )
        ):
            raise ValueError(
                f"4B-P1-2 strict_depl_overflow must be bool or 0/1, got "
                f"{config.strict_depl_overflow!r}"
            )
        if config is not None:
            if not (
                isinstance(config.enforce_margin_and_bankruptcy, bool)
                or (
                    isinstance(config.enforce_margin_and_bankruptcy, int)
                    and config.enforce_margin_and_bankruptcy in (0, 1)
                )
            ):
                raise ValueError(
                    f"enforce_margin_and_bankruptcy must be bool or 0/1, got "
                    f"{config.enforce_margin_and_bankruptcy!r}"
                )
            mm = _require_strict_int(config.margin_mode, "config.margin_mode")
            if not (0 <= mm <= V15_MARGIN_CRYPTO_PERP):
                raise ValueError(f"config.margin_mode must be in 0..4, got {mm}")
            ml = _require_strict_int(config.max_leverage_x, "config.max_leverage_x")
            if not (0 <= ml <= 125):
                raise ValueError(f"config.max_leverage_x must be in 0..125, got {ml}")
            om = _require_strict_int(config.ow_impact_mode, "config.ow_impact_mode")
            if om not in (V15_OW_IMPACT_LEGACY_SQRT, V15_OW_IMPACT_LINEAR_GATHERAL):
                raise ValueError(f"config.ow_impact_mode must be in {{0, 1}}, got {om}")
        if initial_account is not None:
            for flg_name, flg_val in (
                ("has_committed_avail_ts", initial_account.has_committed_avail_ts),
                ("cfg_strict_depl_overflow", initial_account.cfg_strict_depl_overflow),
                ("cfg_ow_impact_mode", initial_account.cfg_ow_impact_mode),
            ):
                if not isinstance(flg_val, bool) and (
                    not isinstance(flg_val, int) or flg_val not in (0, 1)
                ):
                    raise ValueError(
                        f"4B-P1-2 initial_account.{flg_name} must be in {{0, 1}}, got {flg_val!r}"
                    )
        if initial_account is not None and initial_account.has_committed_avail_ts != 0:
            committed_cfg = WorldStepperConfig(
                world_seed=int(initial_account.cfg_world_seed),
                env_id=int(initial_account.cfg_env_id),
                rho_ow_step_q32=int(initial_account.cfg_rho_ow_step_q32),
                rho_refill_q32=int(initial_account.cfg_rho_refill_q32),
                ow_lambda_trans_q32=int(initial_account.cfg_ow_lambda_trans_q32),
                ow_lambda_perm_q32=int(initial_account.cfg_ow_lambda_perm_q32),
                strict_depl_overflow=bool(initial_account.cfg_strict_depl_overflow),
                backend=config.backend if config is not None else "verify_parity",
                pnl_horizons=(
                    tuple(config.pnl_horizons)
                    if config is not None
                    else WorldStepperConfig().pnl_horizons
                ),
                enforce_margin_and_bankruptcy=bool(
                    initial_account.cfg_enforce_margin_and_bankruptcy
                ),
                margin_mode=int(initial_account.margin_mode),
                max_leverage_x=int(initial_account.max_leverage_x),
                ow_impact_mode=int(initial_account.cfg_ow_impact_mode),
                verify_double_entry=(
                    bool(config.verify_double_entry) if config is not None else False
                ),
            )
            if config is not None:
                mismatches = []
                for fname in (
                    "world_seed",
                    "env_id",
                    "rho_ow_step_q32",
                    "rho_refill_q32",
                    "ow_lambda_trans_q32",
                    "ow_lambda_perm_q32",
                    "strict_depl_overflow",
                    "enforce_margin_and_bankruptcy",
                    "margin_mode",
                    "max_leverage_x",
                    "ow_impact_mode",
                ):
                    lhs = getattr(config, fname)
                    rhs = getattr(committed_cfg, fname)
                    if fname in ("strict_depl_overflow", "enforce_margin_and_bankruptcy"):
                        lhs = bool(lhs)
                    if lhs != rhs:
                        mismatches.append(f"{fname}: config={lhs!r} != committed={rhs!r}")
                if mismatches:
                    raise ValueError(
                        "4B-P1-2 checkpoint config mismatch against committed initial_account: "
                        + ", ".join(mismatches)
                    )
            self.config = committed_cfg
        else:
            if (
                initial_account is not None
                and initial_account.cfg_ow_impact_mode != 0
                and config is not None
                and config.ow_impact_mode != initial_account.cfg_ow_impact_mode
            ):
                raise ValueError(
                    "4B-P1-2 uncommitted initial_account.cfg_ow_impact_mode="
                    f"{initial_account.cfg_ow_impact_mode} mismatches "
                    f"config.ow_impact_mode={config.ow_impact_mode}"
                )
            if (
                initial_account is not None
                and initial_account.cfg_ow_impact_mode != 0
                and config is None
            ):
                self.config = WorldStepperConfig(
                    ow_impact_mode=int(initial_account.cfg_ow_impact_mode)
                )
            else:
                self.config = config or WorldStepperConfig()
        self.assets: list[AssetStateV3Py] = [a.clone() for a in initial_assets]
        # 10B-P1-7: Enforce unique asset_uid across the world!
        seen_uids: set[int] = set()
        for a in self.assets:
            uid = _require_strict_int(a.asset_uid, "asset.asset_uid")
            if uid in seen_uids:
                raise ValueError(f"Duplicate asset_uid={uid} is forbidden in WorldStepperV3")
            seen_uids.add(uid)
        self.books: list[FlatBookL2Py] | None = (
            [b.clone() for b in initial_books] if initial_books is not None else None
        )
        if self.books is not None and len(self.books) != len(self.assets):
            raise ValueError("initial_books length must match initial_assets length")

        if initial_mark_prices_i64 is not None and len(initial_mark_prices_i64) != len(self.assets):
            raise ValueError("initial_mark_prices_i64 length must match initial_assets length")

        init_recv = sum(
            slot.amount_femto
            for a in self.assets
            for slot in a.div_receivables
            if slot.corp_event_id != 0 and slot.settled == 0
        )

        # P1-4 + 2B-P0-5: ALWAYS resolve and reconcile opening mark prices for ALL held inventory
        # (including when `initial_account` is supplied — NEVER allow unvalued inventory to bypass!)
        opening_marks: list[int] = []
        if initial_mark_prices_i64 is not None:
            for a, raw_px in zip(self.assets, initial_mark_prices_i64, strict=True):
                px_i = int(raw_px)
                if px_i < 0:
                    raise ValueError("initial_mark_prices_i64 must be non-negative")
                if a.qty_micro != 0 and px_i <= 0:
                    raise ValueError(
                        f"P1-4/2B-P0-5 invariant: held asset uid={a.asset_uid} requires positive "
                        f"opening mark price, got {px_i}"
                    )
                if px_i > 0:
                    a.last_valid_mark_px_i64 = px_i
                opening_marks.append(px_i)
        else:
            for a in self.assets:
                if a.qty_micro != 0:
                    if a.last_valid_mark_px_i64 <= 0:
                        raise ValueError(
                            "P1-4 invariant: initial_mark_prices_i64 (or positive "
                            "asset.last_valid_mark_px_i64) is required whenever initializing "
                            "WorldStepperV3 with non-zero inventory"
                        )
                    opening_marks.append(int(a.last_valid_mark_px_i64))
                else:
                    opening_marks.append(0)

        init_mtm = sum(
            a.qty_micro * px
            for a, px in zip(self.assets, opening_marks, strict=True)
            if a.qty_micro != 0
        )

        if initial_account is not None:
            self.account = initial_account.clone()
            if self.account.receivable_femto != init_recv:
                raise ValueError(
                    f"initial_account.receivable_femto={self.account.receivable_femto} does not "
                    f"reconcile with per-asset pending receivables={init_recv}"
                )
            expected_nav = self.account.cash_femto + self.account.receivable_femto + init_mtm
            if self.account.nav_femto != expected_nav:
                raise ValueError(
                    f"P1-4 invariant: initial_account.nav_femto={self.account.nav_femto} does not "
                    f"reconcile with cash+receivable+mtm={expected_nav}"
                )
        else:
            init_nav = initial_cash_femto + init_recv + init_mtm
            self.account = AccountStateV3Py(
                cash_femto=initial_cash_femto,
                receivable_femto=init_recv,
                fees_femto=0,
                turnover_femto=0,
                nav_femto=init_nav,
                realized_impact_femto=0,
            )

        self.initial_nav_femto: int = self.account.nav_femto
        # P1-1: Preserve next_philox_step_idx when restoring a checkpointed initial_account!
        self.step_idx: int = (
            int(self.account.next_philox_step_idx) if initial_account is not None else 0
        )
        self.last_decision_ts_ns: int | None = None
        self.last_committed_avail_ts_ns: int | None = (
            self.account.last_committed_avail_ts_ns
            if self.account.has_committed_avail_ts != 0
            else None
        )
        self._traj_hasher = hashlib.sha256()
        self.pnl_tracker = MultiHorizonPnLTracker()
        self.pnl_tracker.record(self.account.nav_femto)
        self.receipts: list[WorldStepReceipt] = []

        self._bridge: V15NativeWorldSimBridge | None = bridge
        if self.config.backend in ("cpp", "verify_parity") and self._bridge is None:
            self._bridge = V15NativeWorldSimBridge()
        self._double_entry_verifier: DoubleEntryAccountingVerifier | None = (
            DoubleEntryAccountingVerifier(
                self.account.cash_femto,
                self.assets,
                opening_marks,
                initial_receivable_femto=self.account.receivable_femto,
                initial_fees_femto=self.account.fees_femto,
                initial_funding_pnl_femto=self.account.funding_pnl_femto,
                initial_div_cash_femto=self.account.div_cash_femto,
                initial_ruin_writeoff_femto=self.account.realized_ruin_writeoff_femto,
                margin_mode=int(self.config.margin_mode),
            )
            if self.config.verify_double_entry
            else None
        )

    @property
    def n_assets(self) -> int:
        return len(self.assets)

    @property
    def double_entry_verifier(self) -> DoubleEntryAccountingVerifier | None:
        return self._double_entry_verifier

    def trajectory_sha256_hex(self) -> str:
        return self._traj_hasher.copy().hexdigest()

    def build_causal_observation(
        self,
        decision_ts_ns: int,
        events: Sequence[CausalMarketEvent],
    ) -> dict[int, CausalMarketEvent]:
        """Strict zero-lookahead filter: retains ONLY events with `avail_ts_ns <= decision_ts_ns`.

        Also rejects any event violating `event_ts_ns <= avail_ts_ns`.
        """
        dec_ts = _require_strict_int(decision_ts_ns, "decision_ts_ns")
        latest: dict[int, CausalMarketEvent] = {}
        for ev in events:
            # 10B-P0-3: Validate strict int event fields even for duck-typed/mutated objects!
            uid = _require_strict_int(ev.asset_uid, "ev.asset_uid")
            ev_ts = _require_strict_int(ev.event_ts_ns, "ev.event_ts_ns")
            av_ts = _require_strict_int(ev.avail_ts_ns, "ev.avail_ts_ns")
            if ev_ts > av_ts:
                raise ValueError(
                    f"Causal timestamp inversion for asset {uid}: "
                    f"event_ts_ns={ev_ts} > avail_ts_ns={av_ts}"
                )
            if av_ts > dec_ts:
                # Strictly invisible at decision_ts_ns -> zero lookahead!
                continue
            prev = latest.get(uid)
            if prev is None or (av_ts, ev_ts) >= (
                prev.avail_ts_ns,
                prev.event_ts_ns,
            ):
                latest[uid] = ev
        return latest

    def step(
        self,
        bars: Sequence[BarInputV3Py],
        *,
        decision_ts_ns: int,
        open_ts_ns: int,
        close_ts_ns: int,
    ) -> WorldStepReceipt:
        """Execute one atomic, deterministic multi-asset transition."""
        decision_ts_ns = _require_strict_int(decision_ts_ns, "decision_ts_ns")
        open_ts_ns = _require_strict_int(open_ts_ns, "open_ts_ns")
        close_ts_ns = _require_strict_int(close_ts_ns, "close_ts_ns")
        if len(bars) != self.n_assets:
            raise ValueError(f"Expected {self.n_assets} bars, got {len(bars)}")
        if open_ts_ns < decision_ts_ns or close_ts_ns < open_ts_ns:
            raise ValueError(
                f"Non-monotonic step timestamps: decision={decision_ts_ns}, "
                f"open={open_ts_ns}, close={close_ts_ns}"
            )
        if self.last_decision_ts_ns is not None and decision_ts_ns < self.last_decision_ts_ns:
            raise ValueError(
                f"Decision clock moved backwards: {decision_ts_ns} < {self.last_decision_ts_ns}"
            )
        if self.last_committed_avail_ts_ns is not None:
            if decision_ts_ns < self.last_committed_avail_ts_ns:
                raise ValueError(
                    f"P0-6 overlapping transition forbidden: decision_ts_ns={decision_ts_ns} < "
                    f"last_committed_avail_ts_ns={self.last_committed_avail_ts_ns}"
                )
            if close_ts_ns <= self.last_committed_avail_ts_ns:
                raise ValueError(
                    f"10B-P0-2 zero-advance transition forbidden: close_ts_ns={close_ts_ns} <= "
                    f"last_committed_avail_ts_ns={self.last_committed_avail_ts_ns}"
                )

        if not (
            isinstance(self.config.strict_depl_overflow, bool)
            or (
                isinstance(self.config.strict_depl_overflow, int)
                and self.config.strict_depl_overflow in (0, 1)
            )
        ):
            raise ValueError(
                f"4B-P1-2 strict_depl_overflow must be bool or 0/1, got "
                f"{self.config.strict_depl_overflow!r}"
            )

        step_cfg = StepConfigV3Py(
            decision_ts_ns=decision_ts_ns,
            open_ts_ns=open_ts_ns,
            close_ts_ns=close_ts_ns,
            world_seed=self.config.world_seed,
            env_id=self.config.env_id,
            step_idx=self.step_idx,
            rho_ow_step_q32=self.config.rho_ow_step_q32,
            rho_refill_q32=self.config.rho_refill_q32,
            ow_lambda_trans_q32=self.config.ow_lambda_trans_q32,
            ow_lambda_perm_q32=self.config.ow_lambda_perm_q32,
            strict_depl_overflow=1 if self.config.strict_depl_overflow else 0,
            enforce_margin_and_bankruptcy=1 if self.config.enforce_margin_and_bankruptcy else 0,
            margin_mode=int(self.config.margin_mode),
            max_leverage_x=int(self.config.max_leverage_x),
            ow_impact_mode=int(self.config.ow_impact_mode),
        )

        if self.config.backend == "python":
            st, next_assets, next_acc, trades = step_world_v3_py(
                step_cfg, self.assets, bars, self.account, self.books
            )
            if st != V15_SIM_OK:
                raise RuntimeError(f"WorldStepperV3 python step failed with status {st}")
            step_digest = sha256_state_digest_py(next_assets, next_acc, trades, self.books)
        elif self.config.backend == "cpp":
            if self._bridge is None:
                raise RuntimeError("WorldStepperV3 C++20 bridge is not initialized")
            st, next_assets, next_acc, trades, step_digest = self._bridge.step_world_v3(
                step_cfg, self.assets, bars, self.account, self.books
            )
            if st != V15_SIM_OK:
                raise RuntimeError(f"WorldStepperV3 C++20 step failed with status {st}")
        else:
            # Literal 0-bit parity lockstep mode: run BOTH C++20 and Python and verify SHA-256!
            if self._bridge is None:
                raise RuntimeError("WorldStepperV3 C++20 bridge is not initialized for parity mode")
            books_py = [b.clone() for b in self.books] if self.books is not None else None
            books_cc = [b.clone() for b in self.books] if self.books is not None else None

            st_py, assets_py, acc_py, trades_py = step_world_v3_py(
                step_cfg, self.assets, bars, self.account, books_py
            )
            st_cc, assets_cc, acc_cc, trades_cc, digest_cc = self._bridge.step_world_v3(
                step_cfg, self.assets, bars, self.account, books_cc
            )
            if st_py != st_cc:
                raise AssertionError(f"C++20/Python status divergence: cpp={st_cc} vs py={st_py}")
            if st_cc != V15_SIM_OK:
                raise RuntimeError(f"WorldStepperV3 parity step failed with status {st_cc}")
            digest_py = sha256_state_digest_py(assets_py, acc_py, trades_py, books_py)
            if digest_py != digest_cc:
                raise AssertionError(
                    f"0-bit parity violation at step {self.step_idx}: "
                    f"cpp={digest_cc.hex()} vs py={digest_py.hex()}"
                )
            if books_py is not None and books_cc is not None:
                for idx, (bp, bc) in enumerate(zip(books_py, books_cc, strict=True)):
                    if bp != bc:
                        raise AssertionError(
                            f"Book L2 parity divergence at step {self.step_idx}, asset {idx}"
                        )
            next_assets, next_acc, trades, step_digest = assets_cc, acc_cc, trades_cc, digest_cc
            self.books = books_cc

        gross_femto = 0
        net_femto = 0
        for a, b in zip(next_assets, bars, strict=True):
            if a.qty_micro != 0:
                eff_px = b.close_px_i64 if b.close_px_i64 > 0 else a.last_valid_mark_px_i64
                if eff_px <= 0:
                    raise RuntimeError(
                        f"2B-P0-5 invariant: unvalued held position on uid={a.asset_uid}"
                    )
                val = a.qty_micro * eff_px
                gross_femto += abs(val)
                net_femto += val

        if self._double_entry_verifier is not None:
            self._double_entry_verifier.verify_step(
                self.assets, bars, next_assets, next_acc, trades
            )
        self.assets = next_assets
        self.account = next_acc
        self.last_decision_ts_ns = decision_ts_ns
        self.last_committed_avail_ts_ns = close_ts_ns
        self._traj_hasher.update(step_digest)
        # 10B-P0-1: Tag step with authoritative UTC session day so intraday sub-steps coalesce!
        nav_delta = self.pnl_tracker.record(
            next_acc.nav_femto, session_day_id=close_ts_ns // 86_400_000_000_000
        )

        receipt = WorldStepReceipt(
            step_idx=self.step_idx,
            status=V15_SIM_OK,
            decision_ts_ns=decision_ts_ns,
            open_ts_ns=open_ts_ns,
            close_ts_ns=close_ts_ns,
            account=next_acc.clone(),
            trades=tuple(trades),
            step_sha256=step_digest.hex(),
            nav_delta_femto=nav_delta,
            gross_exposure_notional_femto=gross_femto,
            net_exposure_notional_femto=net_femto,
        )
        self.receipts.append(receipt)
        self.step_idx += 1
        return receipt

    @staticmethod
    def validate_barrier_envelope(
        *,
        tp_pct: int | float | Fraction | Decimal,
        sl_pct: int | float | Fraction | Decimal,
        min_reward_risk_ratio: int | float | Fraction | Decimal = 1.0,
    ) -> TripleBarrierGateDecision:
        """Production risk-envelope check delegating to `RiskEnvelopeLaw`."""
        return RiskEnvelopeLaw.validate_triple_barrier_policy(
            tp_pct=tp_pct,
            sl_pct=sl_pct,
            min_reward_risk_ratio=min_reward_risk_ratio,
        )

    def certify_rollout(
        self,
        *,
        n_trials: int = 200,
        min_effective_samples: int = 30,
        dsr_threshold: float = 0.95,
        periods_per_year: float = 252.0,
        seed: int = 42,
    ) -> WorldRolloutCertificationDecision:
        """Production Tier A statistical rollout gate (`N_eff >= N_min` + `DSR-EO`).

        Evaluates the world's session-aggregated `pnl_tracker.session_returns_fp64()` directly
        through `StatCertificationEngineV15` (`lo_sharpe`, `sharpe_se_hac`, `dsr_eo`) with an
        explicit discrete zero-return abstention atom and effective active sample count `N_eff`.
        """
        # 10B-P1-13: Fail closed on invalid statistical gate hyperparameters!
        n_trials_i = _require_strict_int(n_trials, "n_trials")
        min_eff_i = _require_strict_int(min_effective_samples, "min_effective_samples")
        if n_trials_i < 1:
            raise ValueError(f"n_trials must be >= 1, got {_fmt_safe_int(n_trials)}")
        if min_eff_i < 1:
            raise ValueError(
                f"min_effective_samples must be >= 1, got {_fmt_safe_int(min_effective_samples)}"
            )
        if isinstance(
            dsr_threshold, (bool, np.bool_, np.timedelta64, np.datetime64)
        ) or not isinstance(dsr_threshold, (int, float)):
            raise ValueError(
                f"dsr_threshold must be finite in (0, 1], got {_fmt_safe_int(dsr_threshold)}"
            )
        try:
            dsr_thr_f = float(dsr_threshold)
        except OverflowError:
            raise ValueError(
                f"dsr_threshold must be finite in (0, 1], got {_fmt_safe_int(dsr_threshold)}"
            ) from None
        if not math.isfinite(dsr_thr_f) or not (0.0 < dsr_thr_f <= 1.0):
            raise ValueError(
                f"dsr_threshold must be finite in (0, 1], got {_fmt_safe_int(dsr_threshold)}"
            )
        if isinstance(
            periods_per_year, (bool, np.bool_, np.timedelta64, np.datetime64)
        ) or not isinstance(periods_per_year, (int, float)):
            raise ValueError(
                f"periods_per_year must be finite >= 1.0, got {_fmt_safe_int(periods_per_year)}"
            )
        try:
            ppy_f = float(periods_per_year)
        except OverflowError:
            raise ValueError(
                f"periods_per_year must be finite >= 1.0, got {_fmt_safe_int(periods_per_year)}"
            ) from None
        if not math.isfinite(ppy_f) or ppy_f < 1.0:
            raise ValueError(
                f"periods_per_year must be finite >= 1.0, got {_fmt_safe_int(periods_per_year)}"
            )

        # 10B-P0-1: Evaluate strictly on distinct UTC sessions (intraday bars coalesce)!
        rets = np.asarray(self.pnl_tracker.session_returns_fp64(), dtype=np.float64)
        n_sessions = int(rets.size)
        if n_sessions == 0 or not bool(np.isfinite(rets).all()):
            return WorldRolloutCertificationDecision(
                certified=False,
                n_sessions=n_sessions,
                n_effective=0,
                min_effective_samples=min_eff_i,
                naive_ann_sharpe=0.0,
                lo_ann_sharpe=0.0,
                sr_se_effective=float("inf"),
                dsr_eo=0.0,
                dsr_threshold=float(dsr_threshold),
                reason="EMPTY_OR_NONFINITE_RETURNS",
            )

        active_mask = np.abs(rets) > 1e-12
        n_eff = int(np.sum(active_mask))
        cert_engine = StatCertificationEngineV15(seed=seed)

        has_nonzero_var = n_sessions >= 3 and _safe_std_fp64(rets) > 0.0
        if has_nonzero_var:
            lo_res = cert_engine.lo_sharpe(rets, q=int(round(ppy_f)))
            sr_daily = float(lo_res.sr_per_period)
            naive_ann = float(lo_res.sharpe_naive)
            lo_ann = float(lo_res.sharpe_lo)
            se_hac_all = float(cert_engine.sharpe_se_hac(rets))
        else:
            sr_daily = 0.0
            naive_ann = 0.0
            lo_ann = 0.0
            se_hac_all = float("inf")

        # Effective-sample SE floor prevents zero-padded abstention rows from shrinking SE!
        se_neff_floor = math.hypot(1.0, math.sqrt(0.5) * sr_daily) / math.sqrt(float(max(n_eff, 1)))
        sr_se_eff = max(se_hac_all, se_neff_floor)
        neff_ok = n_eff >= min_eff_i
        finite_se_ok = (
            has_nonzero_var
            and math.isfinite(sr_daily)
            and math.isfinite(sr_se_eff)
            and sr_se_eff > 0.0
        )

        # 3B-P1-4: Return clean structured rejection receipt BEFORE calling dsr_eo on
        # insufficient N_eff, constant returns, or non-finite/zero variance (NEVER crash!).
        if not neff_ok or not finite_se_ok:
            reason = "N_EFF_BELOW_MIN" if not neff_ok else "ZERO_VARIANCE_OR_NONFINITE_SE"
            return WorldRolloutCertificationDecision(
                certified=False,
                n_sessions=n_sessions,
                n_effective=n_eff,
                min_effective_samples=min_eff_i,
                naive_ann_sharpe=naive_ann,
                lo_ann_sharpe=lo_ann,
                sr_se_effective=sr_se_eff,
                dsr_eo=0.0,
                dsr_threshold=float(dsr_threshold),
                reason=reason,
            )

        zero_mass = max(0.0, float(n_sessions - n_eff) / float(n_sessions))
        atoms = [(0.0, zero_mass)] if zero_mass > 0.0 else None
        dsr_res = cert_engine.dsr_eo(
            observed_sr=sr_daily,
            n_trials=n_trials_i,
            sr_se=sr_se_eff,
            discrete_atoms=atoms,
        )
        dsr_ok = float(dsr_res.dsr_eo) >= float(dsr_threshold)
        certified = neff_ok and dsr_ok
        reason = "CERTIFIED" if certified else "DSR_EO_BELOW_THRESHOLD"
        return WorldRolloutCertificationDecision(
            certified=certified,
            n_sessions=n_sessions,
            n_effective=n_eff,
            min_effective_samples=min_eff_i,
            naive_ann_sharpe=naive_ann,
            lo_ann_sharpe=lo_ann,
            sr_se_effective=sr_se_eff,
            dsr_eo=float(dsr_res.dsr_eo),
            dsr_threshold=float(dsr_threshold),
            reason=reason,
        )

    def verify_accounting_conservation(self, initial_cash_femto: int | None = None) -> bool:
        """Exact `|net| <= gross` & zero-leak `cash+receivable+mtm == nav` check."""
        live_net = 0
        live_gross = 0
        live_recv = 0
        for a in self.assets:
            for slot in a.div_receivables:
                if slot.corp_event_id != 0 and slot.settled == 0:
                    live_recv += slot.amount_femto
            if a.qty_micro != 0:
                if a.last_valid_mark_px_i64 <= 0:
                    return False
                val = a.qty_micro * a.last_valid_mark_px_i64
                live_net += val
                live_gross += abs(val)

        if self.account.receivable_femto != live_recv:
            return False
        if abs(live_net) > live_gross:
            return False

        last = self.receipts[-1] if self.receipts else None
        if last is None:
            if initial_cash_femto is not None and self.account.cash_femto != initial_cash_femto:
                return False
            return (
                self.account.cash_femto + self.account.receivable_femto + live_net
                == self.account.nav_femto
            )

        if abs(last.net_exposure_notional_femto) > last.gross_exposure_notional_femto:
            return False
        if (
            last.net_exposure_notional_femto != live_net
            or last.gross_exposure_notional_femto != live_gross
        ):
            return False
        # 10B-P1-11: Live account & full serialized state MUST match the committed receipt!
        if self.account != last.account:
            return False
        try:
            live_digest = sha256_state_digest_py(
                self.assets, self.account, last.trades, self.books
            ).hex()
        except (OverflowError, ValueError):
            return False
        if live_digest != last.step_sha256:
            return False
        recomputed_nav = (
            self.account.cash_femto
            + self.account.receivable_femto
            + last.net_exposure_notional_femto
        )
        return recomputed_nav == self.account.nav_femto


def compute_dd64_cross_sectional_mean(values: Sequence[float]) -> float:
    """Helper computing exact DD64 double-double mean over cross-sectional returns/stats."""
    if not values:
        return 0.0
    acc: DD64Py = dd64_sum_py(values)
    return acc.to_float() / float(len(values))


__all__ = [
    "FEMTO_SCALE",
    "PRICE_TICK_SCALE",
    "QTY_MICRO_SCALE",
    "CausalMarketEvent",
    "MultiHorizonPnLTracker",
    "WorldRolloutCertificationDecision",
    "WorldStepReceipt",
    "WorldStepperConfig",
    "WorldStepperV3",
    "compute_dd64_cross_sectional_mean",
]

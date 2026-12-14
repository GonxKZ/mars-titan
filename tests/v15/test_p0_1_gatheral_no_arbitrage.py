"""P0-1 Gatheral (2010) No-Dynamic-Arbitrage & Versioned `ow_impact_mode` Regression Suite.

Certifies across ALL THREE engines (C++20 scalar `WorldStepperV3`, C++20 OpenMP
`WorldStepperV3SoA`, and pure-Python exact oracle `step_world_v3_py`):
  1. `ow_impact_mode=0` (`V15_OW_IMPACT_LEGACY_SQRT`, default): literal `0`-bit SHA-256 parity
     with frozen historical baseline (`2b3e3102`/`f4508c0f`) replays, AND unchanged C ABI layout.
  2. `ow_impact_mode=1` (`V15_OW_IMPACT_LINEAR_GATHERAL`): eliminates flat-price round-trip
     arbitrage across the 34-step perm-only fixture, 126-step RL-default (`1x/2x/3x`) fixtures,
     `WorldStepperConfig` defaults, near-unit decay (`delta ~ 0.99`), randomized asymmetric
     round-trips, target-weight SoA rollouts, and margin buying-power binary search, while
     preserving `0`-femto conservation and literal `0`-bit Python <-> C++20 <-> SoA parity.
  3. Fail-closed validation, checkpoint commit/restore, mid-episode tamper rejection
     (`0->1`, `1->0`), and UBSan clean execution.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.v15.contracts.types import DataMode
from mars_titan.v15.rl_worlds.exact_math_py import (
    LN2_Q32,
    PRICE_TICK_SCALE,
    Q32_ONE,
    QTY_MICRO_SCALE,
    TRAD_BITS_DEFAULT_OPEN,
    V15_MARGIN_REG_T,
    V15_MARKET_US_EQ,
    V15_OW_IMPACT_LEGACY_SQRT,
    V15_OW_IMPACT_LINEAR_GATHERAL,
    V15_SIM_INVALID_ARGUMENT,
    V15_SIM_OK,
    AccountStateV3Py,
    AssetStateV3Py,
    BarInputV3Py,
    StepConfigV3Py,
    V15NativeWorldSimBridge,
    build_v15_native_library,
    step_world_v3_py,
)
from mars_titan.v15.rl_worlds.rollout_soa_bridge import (
    V15RolloutSoABridge,
    WorldStepperV3SoA,
    build_v15_rollout_soa_library,
)
from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig, WorldStepperV3

BASE_TS_NS: int = 1_577_836_800_000_000_000  # 2020-01-01T00:00:00Z (Mode A)
DAY_NS: int = 86_400_000_000_000
INIT_CASH_FEMTO: int = 1_000_000 * PRICE_TICK_SCALE * QTY_MICRO_SCALE
PX_128_I64: int = 128 * PRICE_TICK_SCALE
ADV_1024_MICRO: int = 1024 * QTY_MICRO_SCALE
SIGMA_1_16_Q32: int = Q32_ONE // 16

ORDERS_34: list[int] = [1] * 16 + [-16] + [-1] * 16 + [16]
ORDERS_126: list[int] = [1] * 49 + [-49] + [-1] * 49 + [49] + [0] * 26
# §05 Long-only counterexamples (strictly Q_t >= 0 at every step — zero shorts!)
ORDERS_LONG_ONLY_36: list[int] = [16] + [1] * 16 + [-16] + [-1] * 16 + [16, -16]
ORDERS_LONG_ONLY_324: list[int] = [144] + [1] * 144 + [-144] + [-1] * 144 + [144, -144] + [0] * 32

# Frozen pre-patch baseline SHA-256 digests certified on commit f4508c0f (ow_impact_mode=0).
LEGACY_34STEP_GOLDEN_SHA256: str = (
    "1100fee4064a4f9978ab93e9b7a994d0017beeb77f40119a528f810d41f8312f"
)
LEGACY_126STEP_1X_GOLDEN_SHA256: str = (
    "6790de85c4dfed543f3e13650e16bc6c85400053a3ed6deb2096f5f4b4ea6549"
)


def _build_flat_bars(
    orders_shares: list[int],
    *,
    px_i64: int = PX_128_I64,
    adv_micro: int = ADV_1024_MICRO,
    sigma_q32: int = SIGMA_1_16_Q32,
    commission_ppb: int = 0,
) -> tuple[list[list[BarInputV3Py]], np.ndarray, np.ndarray, np.ndarray]:
    t_cnt = len(orders_shares)
    bars_by_step: list[list[BarInputV3Py]] = []
    dec = np.empty((t_cnt,), dtype=np.int64)
    opn = np.empty((t_cnt,), dtype=np.int64)
    cls = np.empty((t_cnt,), dtype=np.int64)
    for t, u in enumerate(orders_shares):
        day_start = BASE_TS_NS + (t + 1) * DAY_NS
        dec[t] = day_start + 34_200_000_000_000
        opn[t] = day_start + 34_200_000_000_000
        cls[t] = day_start + 57_600_000_000_000
        bars_by_step.append(
            [
                BarInputV3Py(
                    prev_close_px_i64=px_i64,
                    open_px_i64=px_i64,
                    close_px_i64=px_i64,
                    adv_micro=adv_micro,
                    sigma_q32=sigma_q32,
                    commission_ppb=commission_ppb,
                    target_delta_qty_micro=int(u) * QTY_MICRO_SCALE,
                    max_part_qty_micro=0,
                    bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                    uptick_flag=1,
                    new_session_day=1,
                    has_book_l2=0,
                    currency_id=0,
                )
            ]
        )
    return bars_by_step, dec, opn, cls


_CORE_BRIDGE_CACHE: dict[bool, V15NativeWorldSimBridge] = {}


def _get_core_bridge(*, sanitize_ubsan: bool = False) -> V15NativeWorldSimBridge:
    br = _CORE_BRIDGE_CACHE.get(sanitize_ubsan)
    if br is None:
        br = V15NativeWorldSimBridge(sanitize_ubsan=sanitize_ubsan)
        _CORE_BRIDGE_CACHE[sanitize_ubsan] = br
    return br


def _run_all_three_engines(
    orders_shares: list[int],
    *,
    ow_impact_mode: int,
    ow_lambda_trans_q32: int,
    ow_lambda_perm_q32: int,
    rho_ow_step_q32: int = LN2_Q32,
    commission_ppb: int = 0,
    adv_micro: int = ADV_1024_MICRO,
    sigma_q32: int = SIGMA_1_16_Q32,
    sanitize_ubsan: bool = False,
) -> dict[str, object]:
    bars_by_step, dec, opn, cls = _build_flat_bars(
        orders_shares,
        adv_micro=adv_micro,
        sigma_q32=sigma_q32,
        commission_ppb=commission_ppb,
    )
    init_asset = AssetStateV3Py(
        asset_uid=1001,
        qty_micro=0,
        lot_size_micro=QTY_MICRO_SCALE,
        tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        market_id=V15_MARKET_US_EQ,
        last_valid_mark_px_i64=PX_128_I64,
    )
    bridge = _get_core_bridge(sanitize_ubsan=sanitize_ubsan)
    cfg = WorldStepperConfig(
        world_seed=42,
        env_id=0,
        rho_ow_step_q32=rho_ow_step_q32,
        rho_refill_q32=0,
        ow_lambda_trans_q32=ow_lambda_trans_q32,
        ow_lambda_perm_q32=ow_lambda_perm_q32,
        ow_impact_mode=ow_impact_mode,
        backend="verify_parity",
        enforce_margin_and_bankruptcy=True,
        verify_double_entry=True,
    )
    stepper = WorldStepperV3(
        initial_assets=[init_asset],
        initial_cash_femto=INIT_CASH_FEMTO,
        config=cfg,
        bridge=bridge,
        initial_mark_prices_i64=[PX_128_I64],
    )
    last_rec = None
    for t, step_bars in enumerate(bars_by_step):
        last_rec = stepper.step(
            bars=step_bars,
            decision_ts_ns=int(dec[t]),
            open_ts_ns=int(opn[t]),
            close_ts_ns=int(cls[t]),
        )
    assert last_rec is not None
    assert stepper.double_entry_verifier is not None
    assert all(a.residual_femto == 0 for a in stepper.double_entry_verifier.audits)

    # Also execute compiled C++20 OpenMP SoA engine and assert 0-bit parity
    cfg_soa = WorldStepperConfig(
        world_seed=42,
        env_id=0,
        rho_ow_step_q32=rho_ow_step_q32,
        rho_refill_q32=0,
        ow_lambda_trans_q32=ow_lambda_trans_q32,
        ow_lambda_perm_q32=ow_lambda_perm_q32,
        ow_impact_mode=ow_impact_mode,
        backend="cpp",
        enforce_margin_and_bankruptcy=True,
        verify_double_entry=False,
    )
    soa = WorldStepperV3SoA(
        initial_assets=[init_asset],
        initial_cash_femto=INIT_CASH_FEMTO,
        n_worlds=2,
        config=cfg_soa,
        initial_mark_prices_i64=[PX_128_I64],
        data_mode=DataMode.MODE_A_PRE2024,
        enforce_fm8_single_market=True,
        sanitize_ubsan=sanitize_ubsan,
    )
    soa_res = soa.rollout_from_bars(
        bars_by_step,
        decision_ts_ns=dec,
        open_ts_ns=opn,
        close_ts_ns=cls,
        omp_num_threads=2,
        compute_sha256=True,
        record_trades=True,
        return_final_states=True,
    )
    assert soa_res.final_accounts is not None and soa_res.final_assets is not None
    soa_acc = soa_res.final_accounts[0]
    soa_asset = soa_res.final_assets[0][0]
    assert soa_acc.cash_femto == stepper.account.cash_femto
    assert soa_acc.nav_femto == stepper.account.nav_femto
    assert soa_acc.fees_femto == stepper.account.fees_femto
    assert soa_acc.realized_impact_femto == stepper.account.realized_impact_femto
    assert soa_acc.cfg_ow_impact_mode == ow_impact_mode
    assert soa_asset.qty_micro == stepper.assets[0].qty_micro
    assert soa_asset.ow_trans_q32 == stepper.assets[0].ow_trans_q32
    assert soa_asset.ow_perm_q32 == stepper.assets[0].ow_perm_q32
    assert soa_res.final_accounts[1].cash_femto == soa_acc.cash_femto
    assert soa_res.trajectory_sha256_hex(0) == soa_res.trajectory_sha256_hex(1)

    return {
        "cash_delta_femto": int(stepper.account.cash_femto - INIT_CASH_FEMTO),
        "nav_delta_femto": int(stepper.account.nav_femto - INIT_CASH_FEMTO),
        "realized_impact_femto": int(stepper.account.realized_impact_femto),
        "fees_femto": int(stepper.account.fees_femto),
        "final_qty_micro": int(stepper.assets[0].qty_micro),
        "final_ow_trans_q32": int(stepper.assets[0].ow_trans_q32),
        "final_ow_perm_q32": int(stepper.assets[0].ow_perm_q32),
        "final_step_sha256": last_rec.step_sha256,
        "cfg_ow_impact_mode": int(stepper.account.cfg_ow_impact_mode),
        "soa_trajectory_sha256": soa_res.trajectory_sha256_hex(0),
    }


def test_compiled_so_and_abi_layout_preserved() -> None:
    so_core = build_v15_native_library()
    so_soa = build_v15_rollout_soa_library()
    assert so_core.exists() and so_soa.exists()

    core_lay = _get_core_bridge().abi_layout
    soa_lay = V15RolloutSoABridge.get_default().abi_layout
    assert core_lay["sizeof_account_state"] == 160
    assert core_lay["sizeof_step_config"] == 80
    assert soa_lay["sizeof_world_config"] == 64


def test_mode0_legacy_sqrt_0bit_baseline_parity() -> None:
    r34 = _run_all_three_engines(
        ORDERS_34,
        ow_impact_mode=V15_OW_IMPACT_LEGACY_SQRT,
        ow_lambda_trans_q32=0,
        ow_lambda_perm_q32=Q32_ONE // 2,
        commission_ppb=0,
    )
    assert r34["final_qty_micro"] == 0
    assert r34["cash_delta_femto"] == 14_000_000_000_000_000
    assert r34["final_step_sha256"] == LEGACY_34STEP_GOLDEN_SHA256
    assert r34["cfg_ow_impact_mode"] == V15_OW_IMPACT_LEGACY_SQRT

    r126 = _run_all_three_engines(
        ORDERS_126,
        ow_impact_mode=V15_OW_IMPACT_LEGACY_SQRT,
        ow_lambda_trans_q32=Q32_ONE // 8,
        ow_lambda_perm_q32=Q32_ONE // 16,
        commission_ppb=50_000,
    )
    assert r126["final_qty_micro"] == 0
    assert r126["cash_delta_femto"] == 211_143_749_997_000
    assert r126["final_step_sha256"] == LEGACY_126STEP_1X_GOLDEN_SHA256


def test_mode1_gatheral_34step_eliminates_arbitrage_0bit_parity() -> None:
    r34 = _run_all_three_engines(
        ORDERS_34,
        ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL,
        ow_lambda_trans_q32=0,
        ow_lambda_perm_q32=Q32_ONE // 2,
        commission_ppb=0,
    )
    assert r34["final_qty_micro"] == 0
    assert r34["final_ow_trans_q32"] == 0
    assert r34["final_ow_perm_q32"] == 0
    assert r34["cfg_ow_impact_mode"] == V15_OW_IMPACT_LINEAR_GATHERAL
    # Exact analytical linear permanent impact cost:
    # sum(q_t * P * (lambda_P * sigma / ADV) * Q_t) = $1.0625 -> -1,062,500,000,000,000 femto!
    assert r34["cash_delta_femto"] == -1_062_500_000_000_000
    assert r34["nav_delta_femto"] == -1_062_500_000_000_000
    assert r34["realized_impact_femto"] == 1_062_500_000_000_000
    assert r34["final_step_sha256"] != LEGACY_34STEP_GOLDEN_SHA256


def test_mode1_gatheral_126step_rl_defaults_1x_2x_3x_and_config_defaults() -> None:
    pnls: list[int] = []
    for cm in (1, 2, 3):
        res = _run_all_three_engines(
            ORDERS_126,
            ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL,
            ow_lambda_trans_q32=(Q32_ONE // 8) * cm,
            ow_lambda_perm_q32=(Q32_ONE // 16) * cm,
            rho_ow_step_q32=LN2_Q32,
            commission_ppb=50_000 * cm,
        )
        assert res["final_qty_micro"] == 0
        assert res["final_ow_trans_q32"] == 0
        assert res["final_ow_perm_q32"] == 0
        assert int(res["cash_delta_femto"]) < 0
        assert int(res["realized_impact_femto"]) > 0
        pnls.append(int(res["cash_delta_femto"]))
    # Higher cost multiplier MUST strictly increase total execution loss (never increase profit!)
    assert pnls[2] < pnls[1] < pnls[0] < 0

    # WorldStepperConfig class defaults (lambda_T=1/4, lambda_P=1/8, comm=0.5 bp)
    r_cfg = _run_all_three_engines(
        ORDERS_126,
        ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL,
        ow_lambda_trans_q32=Q32_ONE // 4,
        ow_lambda_perm_q32=Q32_ONE // 8,
        rho_ow_step_q32=LN2_Q32,
        commission_ppb=50_000,
    )
    assert r_cfg["final_qty_micro"] == 0
    assert int(r_cfg["cash_delta_femto"]) < 0
    assert int(r_cfg["realized_impact_femto"]) > 0


def test_mode1_gatheral_near_unit_decay_and_randomized_roundtrips() -> None:
    # Near-unit decay (delta ~ 0.99): concave transient impact ALSO arbitrages here,
    # whereas Gatheral linear transient+permanent propagator stays strictly PSD!
    rho_slow = int(round(-math.log(0.99) * Q32_ONE))
    orders_slow = [1] * 100 + [-100] + [-1] * 100 + [100]
    r_slow_lin = _run_all_three_engines(
        orders_slow,
        ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL,
        ow_lambda_trans_q32=Q32_ONE // 4,
        ow_lambda_perm_q32=0,
        rho_ow_step_q32=rho_slow,
        commission_ppb=0,
    )
    assert r_slow_lin["final_qty_micro"] == 0
    assert int(r_slow_lin["cash_delta_femto"]) < 0
    assert int(r_slow_lin["realized_impact_femto"]) > 0

    # Verify legacy mode 0 DOES arbitrage on pure transient impact at delta ~ 0.99!
    r_slow_leg = _run_all_three_engines(
        orders_slow,
        ow_impact_mode=V15_OW_IMPACT_LEGACY_SQRT,
        ow_lambda_trans_q32=Q32_ONE // 4,
        ow_lambda_perm_q32=0,
        rho_ow_step_q32=rho_slow,
        commission_ppb=0,
    )
    assert r_slow_leg["final_qty_micro"] == 0
    assert int(r_slow_leg["cash_delta_femto"]) > 0

    # 12 randomized asymmetric round-trips on flat price: EVERY closed cycle has PnL <= 0
    rng = np.random.default_rng(2026)
    for _ in range(12):
        raw = rng.integers(-25, 26, size=24).tolist()
        raw.append(-int(sum(raw)))  # close inventory cleanly to 0
        if all(x == 0 for x in raw):
            raw[0], raw[-1] = 10, -10
        r_rnd = _run_all_three_engines(
            raw,
            ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL,
            ow_lambda_trans_q32=Q32_ONE // 4,
            ow_lambda_perm_q32=Q32_ONE // 8,
            rho_ow_step_q32=LN2_Q32,
            commission_ppb=0,
        )
        assert r_rnd["final_qty_micro"] == 0
        assert int(r_rnd["cash_delta_femto"]) <= 0


def test_mode1_checkpoint_resume_and_fail_closed_tamper_guards() -> None:
    # Invalid ow_impact_mode rejected fail-closed in WorldStepperV3 & WorldStepperV3SoA
    init_asset = AssetStateV3Py(
        asset_uid=1001,
        lot_size_micro=QTY_MICRO_SCALE,
        tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        market_id=V15_MARKET_US_EQ,
        last_valid_mark_px_i64=PX_128_I64,
    )
    for bad_mode in (-1, 2, 255, True, 1.0):
        bad_cfg = WorldStepperConfig(ow_impact_mode=bad_mode)  # type: ignore[arg-type]
        with pytest.raises((TypeError, ValueError)):
            WorldStepperV3([init_asset], INIT_CASH_FEMTO, config=bad_cfg)
        with pytest.raises((TypeError, ValueError)):
            WorldStepperV3SoA([init_asset], INIT_CASH_FEMTO, n_worlds=1, config=bad_cfg)

    # Checkpoint commit + resume parity & mid-episode tamper rejection (1 -> 0 and 0 -> 1)
    bars, dec, opn, cls = _build_flat_bars([1, 1, -2])
    cfg_m1 = WorldStepperConfig(
        ow_lambda_trans_q32=Q32_ONE // 8,
        ow_lambda_perm_q32=Q32_ONE // 4,
        ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL,
        backend="verify_parity",
        enforce_margin_and_bankruptcy=True,
    )
    ws = WorldStepperV3(
        [init_asset], INIT_CASH_FEMTO, config=cfg_m1, initial_mark_prices_i64=[PX_128_I64]
    )
    rec0 = ws.step(
        bars[0],
        decision_ts_ns=int(dec[0]),
        open_ts_ns=int(opn[0]),
        close_ts_ns=int(cls[0]),
    )
    assert rec0.account.cfg_ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL

    # Resuming without explicit config restores ow_impact_mode=1 cleanly
    ws_resumed = WorldStepperV3(
        [a.clone() for a in ws.assets],
        rec0.account.cash_femto,
        initial_account=rec0.account.clone(),
        initial_mark_prices_i64=[PX_128_I64],
    )
    assert ws_resumed.config.ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL

    # Resuming with conflicting ow_impact_mode=0 MUST fail closed
    cfg_m0 = WorldStepperConfig(
        ow_lambda_trans_q32=Q32_ONE // 8,
        ow_lambda_perm_q32=Q32_ONE // 4,
        ow_impact_mode=V15_OW_IMPACT_LEGACY_SQRT,
        backend="verify_parity",
        enforce_margin_and_bankruptcy=True,
    )
    with pytest.raises(ValueError, match="ow_impact_mode"):
        WorldStepperV3(
            [a.clone() for a in ws.assets],
            rec0.account.cash_femto,
            config=cfg_m0,
            initial_account=rec0.account.clone(),
            initial_mark_prices_i64=[PX_128_I64],
        )
    with pytest.raises(ValueError, match="ow_impact_mode"):
        WorldStepperV3SoA(
            [a.clone() for a in ws.assets],
            n_worlds=1,
            config=cfg_m0,
            initial_accounts=[rec0.account.clone()],
            initial_mark_prices_i64=[PX_128_I64],
        )

    # Low-level C++20 AND Python oracle BOTH reject mid-episode 1 -> 0 downgrade
    step_cfg_downgrade = StepConfigV3Py(
        decision_ts_ns=int(dec[1]),
        open_ts_ns=int(opn[1]),
        close_ts_ns=int(cls[1]),
        world_seed=42,
        env_id=0,
        step_idx=1,
        rho_ow_step_q32=LN2_Q32,
        ow_lambda_trans_q32=Q32_ONE // 8,
        ow_lambda_perm_q32=Q32_ONE // 4,
        enforce_margin_and_bankruptcy=1,
        ow_impact_mode=V15_OW_IMPACT_LEGACY_SQRT,
    )
    st_py, _, _, _ = step_world_v3_py(step_cfg_downgrade, ws.assets, bars[1], rec0.account)
    st_cc, _, _, _, _ = _get_core_bridge().step_world_v3(
        step_cfg_downgrade, ws.assets, bars[1], rec0.account
    )
    assert st_py == V15_SIM_INVALID_ARGUMENT
    assert st_cc == V15_SIM_INVALID_ARGUMENT

    # Step 0 with corrupt ow_impact_mode=2 rejected in both Python & C++20
    bad_step_cfg = StepConfigV3Py(
        decision_ts_ns=int(dec[0]),
        open_ts_ns=int(opn[0]),
        close_ts_ns=int(cls[0]),
        ow_impact_mode=2,
    )
    st_b_py, _, _, _ = step_world_v3_py(
        bad_step_cfg, [init_asset], bars[0], AccountStateV3Py(cash_femto=INIT_CASH_FEMTO)
    )
    st_b_cc, _, _, _, _ = _get_core_bridge().step_world_v3(
        bad_step_cfg, [init_asset], bars[0], AccountStateV3Py(cash_femto=INIT_CASH_FEMTO)
    )
    assert st_b_py == V15_SIM_INVALID_ARGUMENT
    assert st_b_cc == V15_SIM_INVALID_ARGUMENT


def test_mode1_ubsan_clean_and_margin_buying_power_parity() -> None:
    # Compile & run UBSan builds for BOTH scalar core and OpenMP SoA under ow_impact_mode=1
    build_v15_native_library(sanitize_ubsan=True)
    build_v15_rollout_soa_library(sanitize_ubsan=True)
    r34_ub = _run_all_three_engines(
        ORDERS_34,
        ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL,
        ow_lambda_trans_q32=0,
        ow_lambda_perm_q32=Q32_ONE // 2,
        commission_ppb=0,
        sanitize_ubsan=True,
    )
    assert r34_ub["cash_delta_femto"] == -1_062_500_000_000_000

    # Exercise Reg-T buying-power binary search with ow_impact_mode=1 (0-bit C++ <-> Python parity)
    tight_cash = 1_000 * PRICE_TICK_SCALE * QTY_MICRO_SCALE  # $1,000 (~15 shares max under 2x)
    bars, dec, opn, cls = _build_flat_bars([100, -10])
    init_asset = AssetStateV3Py(
        asset_uid=2002,
        lot_size_micro=QTY_MICRO_SCALE,
        tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        market_id=V15_MARKET_US_EQ,
        last_valid_mark_px_i64=PX_128_I64,
    )
    cfg_bp = WorldStepperConfig(
        ow_lambda_trans_q32=Q32_ONE // 4,
        ow_lambda_perm_q32=Q32_ONE // 4,
        ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL,
        backend="verify_parity",
        enforce_margin_and_bankruptcy=True,
        margin_mode=V15_MARGIN_REG_T,
        verify_double_entry=True,
    )
    ws_bp = WorldStepperV3(
        [init_asset], tight_cash, config=cfg_bp, initial_mark_prices_i64=[PX_128_I64]
    )
    for t in range(len(bars)):
        rec = ws_bp.step(
            bars[t],
            decision_ts_ns=int(dec[t]),
            open_ts_ns=int(opn[t]),
            close_ts_ns=int(cls[t]),
        )
        assert rec.status == V15_SIM_OK
    assert ws_bp.double_entry_verifier is not None
    assert all(a.residual_femto == 0 for a in ws_bp.double_entry_verifier.audits)


def test_mode1_soa_target_weights_and_python_refs_parity() -> None:
    """Verify SoA TARGET_WEIGHT rollout & `make_matching_python_refs()` keep `ow_impact_mode=1`."""
    t_cnt = 12
    dec = np.array(
        [BASE_TS_NS + (t + 1) * DAY_NS + 34_200_000_000_000 for t in range(t_cnt)], dtype=np.int64
    )
    opn = dec.copy()
    cls = dec + 23_400_000_000_000
    px = np.full((t_cnt, 1), PX_128_I64, dtype=np.int64)
    adv = np.full((t_cnt, 1), ADV_1024_MICRO, dtype=np.int64)
    sigma = np.full((t_cnt, 1), SIGMA_1_16_Q32, dtype=np.int64)

    # Gradual ramp-up in target weights followed by abrupt exit to 0.0 (flat $128 price)
    tw = np.zeros((1, t_cnt, 1), dtype=np.float64)
    for t in range(10):
        tw[0, t, 0] = 0.01 * (t + 1)
    tw[0, 10:, 0] = 0.0

    init_asset = AssetStateV3Py(
        asset_uid=3003,
        lot_size_micro=QTY_MICRO_SCALE,
        tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        market_id=V15_MARKET_US_EQ,
        last_valid_mark_px_i64=PX_128_I64,
    )
    cfg = WorldStepperConfig(
        world_seed=77,
        env_id=0,
        rho_ow_step_q32=LN2_Q32,
        ow_lambda_trans_q32=Q32_ONE // 8,
        ow_lambda_perm_q32=Q32_ONE // 2,
        ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL,
        backend="cpp",
        enforce_margin_and_bankruptcy=True,
    )
    soa = WorldStepperV3SoA(
        initial_assets=[init_asset],
        initial_cash_femto=INIT_CASH_FEMTO,
        n_worlds=1,
        config=cfg,
        initial_mark_prices_i64=[PX_128_I64],
        data_mode=DataMode.MODE_A_PRE2024,
        enforce_fm8_single_market=True,
    )
    refs = soa.make_matching_python_refs()
    assert len(refs) == 1
    assert refs[0].config.ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL

    res = soa.rollout_soa(
        decision_ts_ns=dec,
        open_ts_ns=opn,
        close_ts_ns=cls,
        prev_close_px_i64=px,
        open_px_i64=px,
        close_px_i64=px,
        adv_micro=adv,
        sigma_q32=sigma,
        target_weights=tw,
        max_abs_weight=0.5,
        gross_leverage_cap=1.0,
        compute_sha256=True,
        record_trades=True,
        return_final_states=True,
    )
    assert res.final_accounts is not None and res.final_assets is not None
    acc = res.final_accounts[0]
    asset = res.final_assets[0][0]
    assert acc.cfg_ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL
    assert asset.qty_micro == 0
    assert acc.cash_femto - INIT_CASH_FEMTO < 0
    assert acc.realized_impact_femto > 0

    # Replay executed quantities through Python ref and verify 0-bit parity!
    eq = res.out_exec_qty_micro[0]
    for t in range(t_cnt):
        bar = BarInputV3Py(
            prev_close_px_i64=PX_128_I64,
            open_px_i64=PX_128_I64,
            close_px_i64=PX_128_I64,
            adv_micro=ADV_1024_MICRO,
            sigma_q32=SIGMA_1_16_Q32,
            target_delta_qty_micro=int(eq[t, 0]),
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            uptick_flag=1,
            new_session_day=1,
        )
        refs[0].step(
            [bar],
            decision_ts_ns=int(dec[t]),
            open_ts_ns=int(opn[t]),
            close_ts_ns=int(cls[t]),
        )
    assert refs[0].account.cash_femto == acc.cash_femto
    assert refs[0].account.nav_femto == acc.nav_femto
    assert refs[0].account.realized_impact_femto == acc.realized_impact_femto
    assert refs[0].account.cfg_ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL


def test_section05_long_only_gatheral_counterexamples_eliminated() -> None:
    """§05 Long-only (`Q_t >= 0` always, zero shorts!) counterexamples:
    1) 36-step (`comm=0, ADV=1024, lam_P=1/2, lam_T=0`): legacy `+$6.00` -> mode 1 `< 0`.
    2) 324-step (`comm=0.5bp, ADV=4096, lam_P=1/16, lam_T=1/8, delta=0.5`, max 3.52% ADV):
       legacy `+$14.40468058875` -> mode 1 `< 0` (`Q_T=0, I_T^P=0, I_T^T=0`).
    """
    for seq in (ORDERS_LONG_ONLY_36, ORDERS_LONG_ONLY_324):
        inv = 0
        for q in seq:
            inv += q
            assert inv >= 0
        assert inv == 0

    # 1) Long-only 36-step (comm=0)
    r36_leg = _run_all_three_engines(
        ORDERS_LONG_ONLY_36,
        ow_impact_mode=V15_OW_IMPACT_LEGACY_SQRT,
        ow_lambda_trans_q32=0,
        ow_lambda_perm_q32=Q32_ONE // 2,
        commission_ppb=0,
        adv_micro=1024 * QTY_MICRO_SCALE,
    )
    assert r36_leg["final_qty_micro"] == 0
    assert r36_leg["final_ow_perm_q32"] == 0
    assert r36_leg["cash_delta_femto"] == 6_000_000_000_000_000

    r36_lin = _run_all_three_engines(
        ORDERS_LONG_ONLY_36,
        ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL,
        ow_lambda_trans_q32=0,
        ow_lambda_perm_q32=Q32_ONE // 2,
        commission_ppb=0,
        adv_micro=1024 * QTY_MICRO_SCALE,
    )
    assert r36_lin["final_qty_micro"] == 0
    assert r36_lin["final_ow_perm_q32"] == 0
    assert r36_lin["final_ow_trans_q32"] == 0
    assert int(r36_lin["cash_delta_femto"]) < 0
    assert int(r36_lin["realized_impact_femto"]) > 0

    # 2) Long-only 324-step with 0.5 bps commission (ADV=4096, max 144/4096 = 3.515625% ADV)
    r324_leg = _run_all_three_engines(
        ORDERS_LONG_ONLY_324,
        ow_impact_mode=V15_OW_IMPACT_LEGACY_SQRT,
        ow_lambda_trans_q32=Q32_ONE // 8,
        ow_lambda_perm_q32=Q32_ONE // 16,
        rho_ow_step_q32=LN2_Q32,
        commission_ppb=50_000,
        adv_micro=4096 * QTY_MICRO_SCALE,
    )
    assert r324_leg["final_qty_micro"] == 0
    assert r324_leg["final_ow_perm_q32"] == 0
    assert r324_leg["final_ow_trans_q32"] == 0
    assert r324_leg["cash_delta_femto"] == 14_404_680_588_750_000

    r324_lin = _run_all_three_engines(
        ORDERS_LONG_ONLY_324,
        ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL,
        ow_lambda_trans_q32=Q32_ONE // 8,
        ow_lambda_perm_q32=Q32_ONE // 16,
        rho_ow_step_q32=LN2_Q32,
        commission_ppb=50_000,
        adv_micro=4096 * QTY_MICRO_SCALE,
    )
    assert r324_lin["final_qty_micro"] == 0
    assert r324_lin["final_ow_perm_q32"] == 0
    assert r324_lin["final_ow_trans_q32"] == 0
    assert int(r324_lin["cash_delta_femto"]) < 0
    assert int(r324_lin["nav_delta_femto"]) < 0
    assert int(r324_lin["realized_impact_femto"]) > 0


@settings(max_examples=40, deadline=None, derandomize=True)
@given(
    raw_orders=st.lists(st.integers(min_value=-40, max_value=40), min_size=2, max_size=20),
    lam_t_shift=st.sampled_from((0, 2, 3, 4)),
    lam_p_shift=st.sampled_from((0, 1, 2, 4)),
    rho_mode=st.sampled_from(("half_life", "slow_095", "fast_010")),
)
def test_section05_hypothesis_closed_trajectory_no_dynamic_arbitrage_fuzz(
    raw_orders: list[int],
    lam_t_shift: int,
    lam_p_shift: int,
    rho_mode: str,
) -> None:
    """Deterministic Hypothesis closed-trajectory fuzz test (`Q_0 = Q_T = 0, I_0 = I_T = 0`).

    Proves ZERO admissible closed trajectories on a flat external price increase net equity
    under `ow_impact_mode=1` (`V15_OW_IMPACT_LINEAR_GATHERAL`) across C++20 and Python!
    """
    orders = list(raw_orders) + [-int(sum(raw_orders))]
    lam_t = 0 if lam_t_shift == 0 else (Q32_ONE >> lam_t_shift)
    lam_p = 0 if lam_p_shift == 0 else (Q32_ONE >> lam_p_shift)
    if rho_mode == "half_life":
        rho_q32 = LN2_Q32
        wait_steps = 34
    elif rho_mode == "slow_095":
        rho_q32 = int(round(-math.log(0.95) * Q32_ONE))
        wait_steps = 0
    else:
        rho_q32 = int(round(-math.log(0.10) * Q32_ONE))
        wait_steps = 12
    full_orders = orders + [0] * wait_steps

    bars_by_step, dec, opn, cls = _build_flat_bars(
        full_orders,
        adv_micro=1024 * QTY_MICRO_SCALE,
        sigma_q32=SIGMA_1_16_Q32,
        commission_ppb=0,
    )
    init_asset = AssetStateV3Py(
        asset_uid=4004,
        qty_micro=0,
        lot_size_micro=QTY_MICRO_SCALE,
        tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        market_id=V15_MARKET_US_EQ,
        last_valid_mark_px_i64=PX_128_I64,
    )
    cfg = WorldStepperConfig(
        world_seed=101,
        env_id=0,
        rho_ow_step_q32=rho_q32,
        rho_refill_q32=0,
        ow_lambda_trans_q32=lam_t,
        ow_lambda_perm_q32=lam_p,
        ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL,
        backend="verify_parity",
        enforce_margin_and_bankruptcy=True,
        verify_double_entry=True,
    )
    ws = WorldStepperV3(
        [init_asset],
        INIT_CASH_FEMTO,
        config=cfg,
        bridge=_get_core_bridge(),
        initial_mark_prices_i64=[PX_128_I64],
    )
    for t, step_bars in enumerate(bars_by_step):
        ws.step(
            step_bars,
            decision_ts_ns=int(dec[t]),
            open_ts_ns=int(opn[t]),
            close_ts_ns=int(cls[t]),
        )
    assert ws.assets[0].qty_micro == 0
    assert ws.assets[0].ow_perm_q32 == 0
    if wait_steps > 0:
        assert ws.assets[0].ow_trans_q32 == 0
    assert ws.account.cash_femto <= INIT_CASH_FEMTO
    assert ws.account.nav_femto <= INIT_CASH_FEMTO
    assert ws.account.realized_impact_femto >= 0
    assert ws.double_entry_verifier is not None
    assert all(a.residual_femto == 0 for a in ws.double_entry_verifier.audits)


def test_mode1_kills_all_345_q32_quantization_counterexamples_at_zero_commission() -> None:
    """Verify #345 Q32 quantization counterexamples (AAPL/SPY, BTC, c=0.51) all yield <= 0 femto."""

    def _run_parity(
        orders_micro: list[int],
        *,
        adv_micro: int,
        sigma_q32: int,
        lam_p_q32: int,
        lam_t_q32: int,
        rho_q32: int,
        px_i64: int,
        lot_micro: int,
    ) -> WorldStepperV3:
        t_cnt = len(orders_micro)
        dec = [BASE_TS_NS + (t + 1) * DAY_NS + 34_200_000_000_000 for t in range(t_cnt)]
        opn = list(dec)
        cls = [d + 23_400_000_000_000 for d in dec]
        bars = [
            [
                BarInputV3Py(
                    prev_close_px_i64=px_i64,
                    open_px_i64=px_i64,
                    close_px_i64=px_i64,
                    adv_micro=adv_micro,
                    sigma_q32=sigma_q32,
                    commission_ppb=0,
                    target_delta_qty_micro=int(dq),
                    bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                    new_session_day=1,
                )
            ]
            for dq in orders_micro
        ]
        init_asset = AssetStateV3Py(
            asset_uid=5005,
            qty_micro=0,
            lot_size_micro=lot_micro,
            tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            market_id=V15_MARKET_US_EQ,
            last_valid_mark_px_i64=px_i64,
        )
        cfg = WorldStepperConfig(
            world_seed=345,
            env_id=0,
            rho_ow_step_q32=rho_q32,
            rho_refill_q32=0,
            ow_lambda_trans_q32=lam_t_q32,
            ow_lambda_perm_q32=lam_p_q32,
            ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL,
            backend="verify_parity",
            enforce_margin_and_bankruptcy=False,
            verify_double_entry=True,
        )
        init_cash = 10_000_000 * PRICE_TICK_SCALE * QTY_MICRO_SCALE
        ws = WorldStepperV3(
            [init_asset],
            init_cash,
            config=cfg,
            bridge=_get_core_bridge(),
            initial_mark_prices_i64=[px_i64],
        )
        for t in range(t_cnt):
            rec = ws.step(bars[t], decision_ts_ns=dec[t], open_ts_ns=opn[t], close_ts_ns=cls[t])
            assert rec.status == V15_SIM_OK
        assert ws.assets[0].qty_micro == 0
        assert ws.assets[0].ow_perm_q32 == 0
        assert ws.account.cash_femto <= init_cash
        assert ws.account.nav_femto <= init_cash
        assert ws.account.realized_impact_femto >= 0
        assert ws.double_entry_verifier is not None
        assert all(a.residual_femto == 0 for a in ws.double_entry_verifier.audits)
        return ws

    m = QTY_MICRO_SCALE
    px_1000 = 1_000 * PRICE_TICK_SCALE
    adv_aapl = 100_000_000 * m
    sig_aapl = int(round(0.0117 * Q32_ONE))
    lp_aapl = int(round(0.501 * Q32_ONE))
    orders_34_m = [q * m for q in ORDERS_34]

    # 1) AAPL/SPY 2-stage: 1-cycle, 10-cycle, long-only 36-step, N=256, and reverse 2-vs-1
    _run_parity(
        orders_34_m,
        adv_micro=adv_aapl,
        sigma_q32=sig_aapl,
        lam_p_q32=lp_aapl,
        lam_t_q32=0,
        rho_q32=LN2_Q32,
        px_i64=px_1000,
        lot_micro=m,
    )
    _run_parity(
        orders_34_m * 10,
        adv_micro=adv_aapl,
        sigma_q32=sig_aapl,
        lam_p_q32=lp_aapl,
        lam_t_q32=0,
        rho_q32=LN2_Q32,
        px_i64=px_1000,
        lot_micro=m,
    )
    _run_parity(
        [1 * m] * 16 + [-16 * m] + [1 * m] * 16 + [-16 * m],
        adv_micro=adv_aapl,
        sigma_q32=sig_aapl,
        lam_p_q32=lp_aapl,
        lam_t_q32=0,
        rho_q32=LN2_Q32,
        px_i64=px_1000,
        lot_micro=m,
    )
    _run_parity(
        [1 * m] * 256 + [-256 * m] + [-1 * m] * 256 + [256 * m],
        adv_micro=adv_aapl,
        sigma_q32=sig_aapl,
        lam_p_q32=lp_aapl,
        lam_t_q32=0,
        rho_q32=LN2_Q32,
        px_i64=px_1000,
        lot_micro=m,
    )
    _run_parity(
        [2 * m] * 50 + [-1 * m] * 100 + [-2 * m] * 50 + [1 * m] * 100,
        adv_micro=adv_aapl,
        sigma_q32=sig_aapl,
        lam_p_q32=lp_aapl,
        lam_t_q32=0,
        rho_q32=LN2_Q32,
        px_i64=px_1000,
        lot_micro=m,
    )

    # 2) BTC 3-stage microshare fixture
    _run_parity(
        [1] * 16 + [-16] + [-1] * 16 + [16],
        adv_micro=8_590 * m,
        sigma_q32=int(round(0.500002 * Q32_ONE)),
        lam_p_q32=int(round(0.500002 * Q32_ONE)),
        lam_t_q32=0,
        rho_q32=LN2_Q32,
        px_i64=50_000 * PRICE_TICK_SCALE,
        lot_micro=1,
    )

    # 3) Single-stage c = 0.51 Q32 ticks/share (permanent, transient delta=0.999, transient rho=0)
    adv_c051 = int(round(m * Q32_ONE / 0.51))
    rho_d999 = int(round(-math.log(0.999) * Q32_ONE))
    c051_cycle = [1 * m] * 20 + [-2 * m] * 10 + [-1 * m] * 20 + [2 * m] * 10
    c051_rev = [2 * m] * 20 + [-1 * m] * 40 + [-2 * m] * 20 + [1 * m] * 40
    _run_parity(
        c051_cycle,
        adv_micro=adv_c051,
        sigma_q32=Q32_ONE,
        lam_p_q32=Q32_ONE,
        lam_t_q32=0,
        rho_q32=LN2_Q32,
        px_i64=px_1000,
        lot_micro=m,
    )
    _run_parity(
        c051_cycle,
        adv_micro=adv_c051,
        sigma_q32=Q32_ONE,
        lam_p_q32=0,
        lam_t_q32=Q32_ONE,
        rho_q32=rho_d999,
        px_i64=px_1000,
        lot_micro=m,
    )
    _run_parity(
        c051_rev,
        adv_micro=adv_c051,
        sigma_q32=Q32_ONE,
        lam_p_q32=0,
        lam_t_q32=Q32_ONE,
        rho_q32=rho_d999,
        px_i64=px_1000,
        lot_micro=m,
    )
    _run_parity(
        c051_cycle,
        adv_micro=adv_c051,
        sigma_q32=Q32_ONE,
        lam_p_q32=0,
        lam_t_q32=Q32_ONE,
        rho_q32=0,
        px_i64=px_1000,
        lot_micro=m,
    )

    # 4) 3-way Python <-> C++20 scalar <-> C++20 SoA parity on AAPL/SPY 34-step fixture
    r_aapl_3way = _run_all_three_engines(
        ORDERS_34,
        ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL,
        ow_lambda_trans_q32=0,
        ow_lambda_perm_q32=lp_aapl,
        commission_ppb=0,
        adv_micro=adv_aapl,
        sigma_q32=sig_aapl,
    )
    assert r_aapl_3way["cash_delta_femto"] <= 0
    assert r_aapl_3way["final_qty_micro"] == 0
    assert r_aapl_3way["final_ow_perm_q32"] == 0


def test_uncommitted_initial_account_mode_mismatch_fails_closed() -> None:
    """Verify #345 Defect 2: uncommitted initial_account mode conflict fails closed on Step 0."""
    bars, dec, opn, cls = _build_flat_bars([1, -1])
    init_asset = AssetStateV3Py(
        asset_uid=6006,
        lot_size_micro=QTY_MICRO_SCALE,
        tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        market_id=V15_MARKET_US_EQ,
        last_valid_mark_px_i64=PX_128_I64,
    )
    uncommitted_mode1_acc = AccountStateV3Py(
        cash_femto=INIT_CASH_FEMTO,
        nav_femto=INIT_CASH_FEMTO,
        has_committed_avail_ts=0,
        cfg_ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL,
    )

    # 1) WorldStepperV3 & WorldStepperV3SoA reject uncommitted cfg_ow_impact_mode=1 vs config=0
    with pytest.raises(ValueError, match="cfg_ow_impact_mode"):
        WorldStepperV3(
            [init_asset],
            INIT_CASH_FEMTO,
            config=WorldStepperConfig(ow_impact_mode=V15_OW_IMPACT_LEGACY_SQRT),
            initial_account=uncommitted_mode1_acc,
            initial_mark_prices_i64=[PX_128_I64],
        )
    with pytest.raises(ValueError, match="cfg_ow_impact_mode"):
        WorldStepperV3SoA(
            [init_asset],
            n_worlds=1,
            config=WorldStepperConfig(ow_impact_mode=V15_OW_IMPACT_LEGACY_SQRT),
            initial_accounts=[uncommitted_mode1_acc.clone()],
            initial_mark_prices_i64=[PX_128_I64],
        )

    # 2) Low-level step_world_v3 rejects Step 0 conflict fail-closed in BOTH Python & C++20
    cfg_m0 = StepConfigV3Py(
        decision_ts_ns=int(dec[0]),
        open_ts_ns=int(opn[0]),
        close_ts_ns=int(cls[0]),
        ow_impact_mode=V15_OW_IMPACT_LEGACY_SQRT,
    )
    st_py, _, _, _ = step_world_v3_py(cfg_m0, [init_asset], bars[0], uncommitted_mode1_acc)
    st_cc, _, _, _, _ = _get_core_bridge().step_world_v3(
        cfg_m0, [init_asset], bars[0], uncommitted_mode1_acc
    )
    assert st_py == V15_SIM_INVALID_ARGUMENT
    assert st_cc == V15_SIM_INVALID_ARGUMENT

    # 3) Matching config=None or config(ow_impact_mode=1) succeeds cleanly across Step 0 AND Step 1!
    for cfg_ok in (
        None,
        WorldStepperConfig(ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL, backend="verify_parity"),
    ):
        ws_ok = WorldStepperV3(
            [init_asset],
            INIT_CASH_FEMTO,
            config=cfg_ok,
            bridge=_get_core_bridge(),
            initial_account=uncommitted_mode1_acc,
            initial_mark_prices_i64=[PX_128_I64],
        )
        assert ws_ok.config.ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL
        for t in range(2):
            rec = ws_ok.step(
                bars[t],
                decision_ts_ns=int(dec[t]),
                open_ts_ns=int(opn[t]),
                close_ts_ns=int(cls[t]),
            )
            assert rec.status == V15_SIM_OK
            assert rec.account.cfg_ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL

    # 4) WorldStepperV3SoA inherits cfg_ow_impact_mode=1 on config=None & matches config(mode=1)
    for cfg_soa_ok in (
        None,
        WorldStepperConfig(ow_impact_mode=V15_OW_IMPACT_LINEAR_GATHERAL, backend="cpp"),
    ):
        soa_ok = WorldStepperV3SoA(
            [init_asset],
            n_worlds=1,
            config=cfg_soa_ok,
            initial_accounts=[uncommitted_mode1_acc.clone()],
            initial_mark_prices_i64=[PX_128_I64],
            data_mode=DataMode.MODE_A_PRE2024,
            enforce_fm8_single_market=True,
        )
        assert soa_ok.configs[0].ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL
        assert soa_ok.initial_accounts[0].cfg_ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL
        soa_res = soa_ok.rollout_from_bars(
            bars,
            decision_ts_ns=dec,
            open_ts_ns=opn,
            close_ts_ns=cls,
            omp_num_threads=1,
            return_final_states=True,
        )
        assert soa_res.final_accounts is not None
        assert soa_res.final_accounts[0].cfg_ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL

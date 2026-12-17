"""Exhaustive V15 Tier A Bare-Metal RL Worlds, 0-Bit Parity, Witness #4 & Pass 1B Tests."""

from __future__ import annotations

import ctypes as ct
import decimal
import hashlib
import json
import math
import subprocess
import sys
import tracemalloc
from datetime import UTC, date, datetime
from fractions import Fraction
from pathlib import Path

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.models.mmarrs.rl_frontier_sota import build_synthetic_regime_market_pack
from mars_titan.models.titans.cross_asset_attention import (
    TILED_ATTENTION_THRESHOLD,
    CrossAssetAttention,
    CrossAssetAttentionConfig,
    _tiled_same_session_attention,
)
from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
    CN_BOARD_MAIN,
    AntiRewardHackingConfig,
    ExecutionMicrostructureEngine,
    ExecutionState,
    InstitutionalAntiRewardHackingAuditor,
    InstitutionalEnvConfig,
    InstitutionalMarketRules,
    InstitutionalMarketTape,
    InstitutionalMultiRegimeRLEnv,
    InstitutionalSafeProjector,
    build_institutional_tape_from_pack,
    build_synthetic_institutional_tape,
    run_institutional_rl_rollout,
)
from mars_titan.v15.rl_worlds import (
    CANONICAL_10STEP_FULL_STATE_GOLDEN_SHA256,
    CORP_EV_FLAG_EX_LONG,
    CORP_EV_FLAG_PAY_SETTLED,
    EXP_NEG_Q32_GOLDEN_VECTORS,
    FEMTO_SCALE,
    LN2_Q32,
    PHILOX4X32_10_KAT_VECTORS,
    PRICE_TICK_SCALE,
    Q32_ONE,
    QTY_MICRO_SCALE,
    TIER_C_DEFERRED_MUTANTS,
    TRAD_BITS_DEFAULT_OPEN,
    US_NYSE_HALF_DAYS_52,
    V15_EXEC_NOT_SHORTABLE,
    V15_EXEC_SIDE_FORBIDDEN,
    V15_SIM_UNVALUED_HOLDING,
    AccountStateV3Py,
    AssetStateV3Py,
    BarInputV3Py,
    CNAshareExchangeLaw,
    CNTPlusOneLotLedger,
    CorpEventRecordPy,
    CryptoExchangeLaw,
    DD64Py,
    FlatBookL2Py,
    RiskEnvelopeLaw,
    StepConfigV3Py,
    TradeOutputV3Py,
    USEquityExchangeLaw,
    V15NativeWorldSimBridge,
    WorldStepperConfig,
    WorldStepperV3,
    book_purge_crossed_overflow_py,
    book_query_and_deplete_level_py,
    dd64_sum_py,
    exp_neg_q32_py,
    isqrt_muldiv_u256_py,
    philox4x32_10_raw_py,
    philox4x32_10_world_py,
    run_all_6_cheater_mutations,
    run_g_rl_5a_suite,
    sha256_state_digest_py,
    step_world_v3_py,
)
from mars_titan.v15.rl_worlds.exact_math_py import (
    DEPL_TABLE_SLOTS,
    I64_MIN,
    TRAD_BIT_BUY_EXEC,
    TRAD_BIT_DELIST_TERMINAL,
    TRAD_BIT_HALTED,
    TRAD_BIT_SELL_EXEC,
    TRAD_BIT_TRADED,
    V15_CN_BOARD_MAIN,
    V15_EXEC_CN_T1_LOCKED,
    V15_EXEC_DELISTED,
    V15_EXEC_LIMIT_UP,
    V15_EXEC_OK,
    V15_EXEC_PARTIAL_CAP,
    V15_MARKET_CN_A,
    V15_MARKET_CRYPTO_24X7,
    V15_MARKET_US_EQ,
    V15_SIM_ARITH_OVERFLOW,
    V15_SIM_COUNTER_EXHAUSTED,
    V15_SIM_DEPL_TABLE_OVERFLOW,
    V15_SIM_DIV_BY_ZERO,
    V15_SIM_INVALID_ARGUMENT,
    V15_SIM_OK,
    make_depl_key,
)


@pytest.fixture(scope="module")
def native_bridge() -> V15NativeWorldSimBridge:
    return V15NativeWorldSimBridge()


# ---------------------------------------------------------------------------
# 1. Exact Math Primitives + Pass 1B P0-1, P0-2, P1-2, P1-3
# ---------------------------------------------------------------------------


def test_exp_neg_q32_all_6_golden_hex_vectors_and_1ulp_parity(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    assert len(EXP_NEG_Q32_GOLDEN_VECTORS) == 6
    for x_q32, expected_hex in EXP_NEG_Q32_GOLDEN_VECTORS:
        got_py = exp_neg_q32_py(x_q32)
        got_cc = native_bridge.exp_neg_q32(x_q32)
        assert got_py == expected_hex, f"Python mismatch at {hex(x_q32)}"
        assert got_cc == expected_hex, f"C++20 mismatch at {hex(x_q32)}"
        ref = round(math.exp(-(x_q32 / Q32_ONE)) * Q32_ONE)
        assert abs(got_cc - ref) <= 1

    # P0-1 exact audit counterexample: x_q32 = 0xB165AB36 -> exact rounded 0x80063688 (0 ULP!)
    ce_x = 0xB165AB36
    assert exp_neg_q32_py(ce_x) == 0x80063688
    assert native_bridge.exp_neg_q32(ce_x) == 0x80063688

    # Dense cross-check C++20 <-> Python bit-exact, monotonic, & <= 1 ULP across full domain
    limit = 33 * LN2_Q32
    stride = limit // 8192
    prev_val = Q32_ONE
    max_ulp = 0
    for x in range(0, limit + 1, stride):
        got_py = exp_neg_q32_py(x)
        got_cc = native_bridge.exp_neg_q32(x)
        assert got_py == got_cc
        assert got_cc <= prev_val
        prev_val = got_cc
        ref = round(math.exp(-(x / Q32_ONE)) * Q32_ONE)
        ulp = abs(got_cc - ref)
        max_ulp = max(max_ulp, ulp)
        assert ulp <= 1
    assert max_ulp <= 1


def test_abi_layout_natural_alignment_and_ubsan_roundtrip(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    # P0-2: Every C wire struct MUST have natural alignof == 8 verified against C++20
    lay = native_bridge.verify_abi_layout()
    for key in (
        "alignof_i128_wire",
        "alignof_div_slot",
        "alignof_corp_event_rec",
        "alignof_flat_book",
        "alignof_asset_state",
        "alignof_bar_input",
        "alignof_account_state",
        "alignof_trade_output",
        "alignof_step_config",
    ):
        assert lay[key] == 8

    # Build & run an alignment+undefined-behavior sanitized shared lib round-trip via ctypes!
    ubsan_bridge = V15NativeWorldSimBridge(sanitize_ubsan=True)
    ubsan_bridge.verify_abi_layout()

    assets = [
        AssetStateV3Py(
            asset_uid=0x1111, qty_micro=100 * QTY_MICRO_SCALE, market_id=V15_MARKET_US_EQ
        ),
        AssetStateV3Py(
            asset_uid=0x2222,
            qty_micro=100 * QTY_MICRO_SCALE,
            sellable_start_micro=100 * QTY_MICRO_SCALE,
            lot_size_micro=100 * QTY_MICRO_SCALE,
            market_id=V15_MARKET_CN_A,
            odd_lot_exit=1,
        ),
    ]
    books = [FlatBookL2Py(), FlatBookL2Py()]
    for bk in books:
        bk.bid_px_i64[0] = 99 * PRICE_TICK_SCALE
        bk.bid_qty_i64[0] = 500 * QTY_MICRO_SCALE
        bk.ask_px_i64[0] = 101 * PRICE_TICK_SCALE
        bk.ask_qty_i64[0] = 500 * QTY_MICRO_SCALE

    bars = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=102 * PRICE_TICK_SCALE,
            adv_micro=1_000_000 * QTY_MICRO_SCALE,
            sigma_q32=Q32_ONE // 40,
            dividend_px_i64=1 * PRICE_TICK_SCALE,
            ex_corp_event_id=501,
            commission_ppb=100_000,
            target_delta_qty_micro=50 * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            has_book_l2=1,
        ),
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=101 * PRICE_TICK_SCALE,
            adv_micro=1_000_000 * QTY_MICRO_SCALE,
            sigma_q32=Q32_ONE // 40,
            commission_ppb=100_000,
            target_delta_qty_micro=100 * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            has_book_l2=1,
        ),
    ]
    acc0 = AccountStateV3Py(cash_femto=1_000_000 * FEMTO_SCALE)
    cfg = StepConfigV3Py(decision_ts_ns=1000, open_ts_ns=2000, close_ts_ns=3000)
    books_ub = [b.clone() for b in books]
    books_py = [b.clone() for b in books]

    st_ub, a_ub, acc_ub, tr_ub, dig_ub = ubsan_bridge.step_world_v3(
        cfg, assets, bars, acc0, books_ub
    )
    st_py, a_py, acc_py, tr_py = step_world_v3_py(cfg, assets, bars, acc0, books_py)
    assert st_ub == V15_SIM_OK and st_py == V15_SIM_OK
    assert dig_ub == sha256_state_digest_py(a_py, acc_py, tr_py, books_py)
    assert a_ub == a_py and acc_ub == acc_py and tr_ub == tr_py and books_ub == books_py


def test_philox4x32_10_kat_vectors_64bit_uid_and_exhaustion(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    for ctr, key, expected in PHILOX4X32_10_KAT_VECTORS:
        assert philox4x32_10_raw_py(ctr, key) == expected
        assert native_bridge.philox4x32_10(ctr, key) == expected

    uid_a = 0x0000000100001234
    uid_b = 0x0000000200001234
    st_py_a, out_py_a = philox4x32_10_world_py(42, 7, 10, uid_a, 1, 0)
    st_cc_a, out_cc_a = native_bridge.philox4x32_10_world(42, 7, 10, uid_a, 1, 0)
    st_cc_b, out_cc_b = native_bridge.philox4x32_10_world(42, 7, 10, uid_b, 1, 0)
    assert st_py_a == V15_SIM_OK and st_cc_a == V15_SIM_OK and st_cc_b == V15_SIM_OK
    assert out_py_a == out_cc_a
    assert out_cc_a != out_cc_b

    assert (
        native_bridge.philox4x32_10_world(1, 1, 0xFFFFFFFF, uid_a, 1, 0)[0]
        == V15_SIM_COUNTER_EXHAUSTED
    )
    assert (
        native_bridge.philox4x32_10_world(1, 1, 0, uid_a, 1, 0xFFFFFF)[0]
        == V15_SIM_COUNTER_EXHAUSTED
    )
    assert philox4x32_10_world_py(1, 1, 0xFFFFFFFF, uid_a, 1, 0)[0] == V15_SIM_COUNTER_EXHAUSTED
    assert philox4x32_10_world_py(1, 1, 0, uid_a, 1, 0xFFFFFF)[0] == V15_SIM_COUNTER_EXHAUSTED


def test_isqrt_muldiv_u256_edge_cases_and_parity(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    cases = [
        (0, 64, 7, False),
        (1, 64, 1, False),
        (9 * (1 << 64), 64, 1 << 64, False),
        ((1 << 128) - 1, 128, 1, False),
        (9, 0, 4, False),
        (9, 0, 4, True),
        (25, 0, 4, True),
        (26, 0, 4, True),
        (49, 0, 4, True),
        (1234567890123456789012345, 64, 9876543210987654321, False),
        (1234567890123456789012345, 64, 9876543210987654321, True),
    ]
    for num, shift, den, nearest in cases:
        st_py, res_py = isqrt_muldiv_u256_py(num, shift, den, round_nearest=nearest)
        st_cc, res_cc = native_bridge.isqrt_muldiv_u256(num, shift, den, round_nearest=nearest)
        assert st_py == V15_SIM_OK and st_cc == V15_SIM_OK
        assert res_py == res_cc

    assert native_bridge.isqrt_muldiv_u256(1, 64, 0)[0] == V15_SIM_DIV_BY_ZERO
    assert isqrt_muldiv_u256_py(1, 64, 0)[0] == V15_SIM_DIV_BY_ZERO
    assert native_bridge.isqrt_muldiv_u256(1 << 127, 129, 1)[0] == V15_SIM_ARITH_OVERFLOW
    assert isqrt_muldiv_u256_py(1 << 127, 129, 1)[0] == V15_SIM_ARITH_OVERFLOW


def test_dd64_context_independent_two_prod_and_level33_transactional_rollback(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    vals = [1e16, 1.0, 1.0, -1e16, 1e-12, -1e-12, 0.25]
    py_dd = dd64_sum_py(vals)
    cc_dd = native_bridge.dd64_sum(vals)
    assert py_dd.hi == cc_dd.hi and py_dd.lo == cc_dd.lo
    assert py_dd.to_float() == 2.25

    import struct

    def _f64_bits(x: float) -> bytes:
        return struct.pack("<d", x)

    # P1-2 + 7B-P1-2: DD64Py.two_prod & mul MUST match C++20 IEEE-754 bit patterns (incl. -0.0!)
    pairs = [
        (1.1, 1.0),
        (1.0 + math.ldexp(1.0, -27), 1.0 + math.ldexp(1.0, -27)),
        (math.pi, math.e),
        (1e15 + 0.1, 1e-15 + 0.3),
        (2.0**-1074, 0.75),
        (-0.0, 0.75),
    ]
    with decimal.localcontext() as ctx:
        ctx.prec = 6  # Deliberately tiny decimal precision!
        for a, b in pairs:
            p_py = DD64Py.two_prod(a, b)
            p_cc = native_bridge.dd64_two_prod(a, b)
            assert _f64_bits(p_py.hi) == _f64_bits(p_cc.hi)
            assert _f64_bits(p_py.lo) == _f64_bits(p_cc.lo)
        assert DD64Py.two_prod(1.1, 1.0) == DD64Py(1.1, 0.0)
        da = DD64Py.two_prod(1.1, math.pi)
        db = DD64Py.two_prod(math.e, 0.7)
        m_py = DD64Py.mul(da, db)
        m_cc = native_bridge.dd64_mul(da, db)
        assert _f64_bits(m_py.hi) == _f64_bits(m_cc.hi) and _f64_bits(m_py.lo) == _f64_bits(m_cc.lo)
        # Exact Pass 7B signed-zero witness: (2**-1074, -0.0) * (0.75, -0.0) -> lo == -0.0!
        sz_a = DD64Py(2.0**-1074, -0.0)
        sz_b = DD64Py(0.75, -0.0)
        sz_py = DD64Py.mul(sz_a, sz_b)
        sz_cc = native_bridge.dd64_mul(sz_a, sz_b)
        assert _f64_bits(sz_py.hi) == _f64_bits(sz_cc.hi)
        assert _f64_bits(sz_py.lo) == _f64_bits(sz_cc.lo) == _f64_bits(-0.0)

    # P1-3: Level-33 transactional rollback + retry equality + extreme-price crossing purge
    bk_py = FlatBookL2Py()
    bk_cc = FlatBookL2Py()
    t0 = 1_000_000_000_000
    tape_v = 500 * QTY_MICRO_SCALE
    fill_v = 200 * QTY_MICRO_SCALE
    for lv in range(DEPL_TABLE_SLOTS):
        px = (100 + lv) * PRICE_TICK_SCALE
        r_py = book_query_and_deplete_level_py(
            bk_py, 1, px, tape_v, t0 + lv * 1000, 0, fill_v, False
        )
        r_cc = native_bridge.book_query_and_deplete(
            bk_cc, 1, px, tape_v, t0 + lv * 1000, 0, fill_v, False
        )
        assert r_py == r_cc and r_py[0] == V15_SIM_OK
    assert bk_py == bk_cc

    # Strict mode with pre-existing overflow=200, tape=150, zero decay -> MUST NOT mutate book!
    bk_st_py = bk_py.clone()
    bk_st_cc = bk_cc.clone()
    bk_st_py.overflow_shadow_depl_i64[1] = 200 * QTY_MICRO_SCALE
    bk_st_py.overflow_ts_ns[1] = t0
    bk_st_cc.overflow_shadow_depl_i64[1] = 200 * QTY_MICRO_SCALE
    bk_st_cc.overflow_ts_ns[1] = t0
    snap = bk_st_py.clone()

    for _retry in range(2):
        res_py = book_query_and_deplete_level_py(
            bk_st_py, 1, 132 * PRICE_TICK_SCALE, 150 * QTY_MICRO_SCALE, t0 + 50_000, 0, 0, True
        )
        res_cc = native_bridge.book_query_and_deplete(
            bk_st_cc, 1, 132 * PRICE_TICK_SCALE, 150 * QTY_MICRO_SCALE, t0 + 50_000, 0, 0, True
        )
        assert res_py[0] == V15_SIM_DEPL_TABLE_OVERFLOW
        assert res_cc[0] == V15_SIM_DEPL_TABLE_OVERFLOW
        assert bk_st_py == snap and bk_st_cc == snap  # Zero mutation on rejected overflow!

    # Non-strict level-33 eviction + revisit + extreme-price crossing purge
    assert book_query_and_deplete_level_py(
        bk_py, 1, 132 * PRICE_TICK_SCALE, tape_v, t0 + 40_000, 0, fill_v, False
    ) == native_bridge.book_query_and_deplete(
        bk_cc, 1, 132 * PRICE_TICK_SCALE, tape_v, t0 + 40_000, 0, fill_v, False
    )
    assert bk_py == bk_cc and bk_cc.overflow_shadow_depl_i64[1] == fill_v
    assert bk_cc.extreme_px_i64[1] == 132 * PRICE_TICK_SCALE

    # Revisit evicted px=100 -> deduct = min(150, 200) = 150, V_eff == 0
    rev_py = book_query_and_deplete_level_py(
        bk_py, 1, 100 * PRICE_TICK_SCALE, 150 * QTY_MICRO_SCALE, t0 + 60_000, 0, 0, False
    )
    rev_cc = native_bridge.book_query_and_deplete(
        bk_cc, 1, 100 * PRICE_TICK_SCALE, 150 * QTY_MICRO_SCALE, t0 + 60_000, 0, 0, False
    )
    assert rev_py == rev_cc == (V15_SIM_OK, 0, 150 * QTY_MICRO_SCALE)
    assert bk_py == bk_cc

    # Crossing strictly above extreme ask (133 > 132) purges ask overflow to 0 in both backends!
    book_purge_crossed_overflow_py(bk_py, 133 * PRICE_TICK_SCALE, t0 + 70_000)
    native_bridge.book_purge_crossed_overflow(bk_cc, 133 * PRICE_TICK_SCALE, t0 + 70_000)
    assert bk_py == bk_cc
    assert bk_cc.overflow_shadow_depl_i64[1] == 0


# ---------------------------------------------------------------------------
# 2. Pass 1B P0-3, P0-4, P0-5, P0-6, P1-1, P1-4 Core World Invariants
# ---------------------------------------------------------------------------


def test_p0_3_overflow_and_narrowing_parity_int64_min_and_cn_9e18(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    cfg = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=200, close_ts_ns=300)
    acc0 = AccountStateV3Py(cash_femto=1_000_000 * FEMTO_SCALE)

    # 1) INT64_MIN desired delta -> identical V15_SIM_ARITH_OVERFLOW + rollback in both engines
    a_us = [AssetStateV3Py(asset_uid=0x301, market_id=V15_MARKET_US_EQ)]
    b_min = [
        BarInputV3Py(
            prev_close_px_i64=10 * PRICE_TICK_SCALE,
            open_px_i64=10 * PRICE_TICK_SCALE,
            close_px_i64=10 * PRICE_TICK_SCALE,
            target_delta_qty_micro=I64_MIN,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    st_py, _, acc_py, _ = step_world_v3_py(cfg, a_us, b_min, acc0)
    st_cc, _, acc_cc, _, _ = native_bridge.step_world_v3(cfg, a_us, b_min, acc0)
    assert st_py == V15_SIM_ARITH_OVERFLOW and st_cc == V15_SIM_ARITH_OVERFLOW
    assert acc_py == acc0 and acc_cc == acc0

    # 2) CN Main prev_close=open=9e18 -> identical V15_SIM_ARITH_OVERFLOW (never wraps negative!)
    a_cn = [
        AssetStateV3Py(
            asset_uid=0x302,
            market_id=V15_MARKET_CN_A,
            board_type=V15_CN_BOARD_MAIN,
            lot_size_micro=100 * QTY_MICRO_SCALE,
        )
    ]
    b_9e18 = [
        BarInputV3Py(
            prev_close_px_i64=9_000_000_000_000_000_000,
            open_px_i64=9_000_000_000_000_000_000,
            close_px_i64=9_000_000_000_000_000_000,
            target_delta_qty_micro=100 * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    st_py2, _, acc_py2, _ = step_world_v3_py(cfg, a_cn, b_9e18, acc0)
    st_cc2, _, acc_cc2, _, _ = native_bridge.step_world_v3(cfg, a_cn, b_9e18, acc0)
    assert st_py2 == V15_SIM_ARITH_OVERFLOW and st_cc2 == V15_SIM_ARITH_OVERFLOW
    assert acc_py2 == acc0 and acc_cc2 == acc0


def test_p0_4_per_asset_dividend_receivable_isolation_and_idempotency(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    # Asset A holds 100 shares, Asset B holds 0 shares
    assets = [
        AssetStateV3Py(
            asset_uid=0x401, qty_micro=100 * QTY_MICRO_SCALE, market_id=V15_MARKET_US_EQ
        ),
        AssetStateV3Py(asset_uid=0x402, qty_micro=0, market_id=V15_MARKET_US_EQ),
    ]
    cash0 = 1_000_000 * FEMTO_SCALE
    w = WorldStepperV3(
        assets,
        cash0,
        config=WorldStepperConfig(
            world_seed=4, ow_lambda_trans_q32=0, ow_lambda_perm_q32=0, backend="verify_parity"
        ),
        bridge=native_bridge,
        initial_mark_prices_i64=[10 * PRICE_TICK_SCALE, 10 * PRICE_TICK_SCALE],
    )
    div100 = 100 * FEMTO_SCALE

    # Step 0: Asset A goes ex-div ($1/share -> receivable=100)
    r0 = w.step(
        [
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=10 * PRICE_TICK_SCALE,
                close_px_i64=9 * PRICE_TICK_SCALE,
                dividend_px_i64=1 * PRICE_TICK_SCALE,
                ex_corp_event_id=9001,
            ),
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=10 * PRICE_TICK_SCALE,
                close_px_i64=10 * PRICE_TICK_SCALE,
            ),
        ],
        decision_ts_ns=1000,
        open_ts_ns=2000,
        close_ts_ns=3000,
    )
    assert r0.account.receivable_femto == div100
    assert r0.account.cash_femto == cash0
    assert r0.nav_delta_femto == 0  # Exact 10 -> 9 + $1 div neutrality!

    # Step 1: Unheld Asset B pays dividend AND Asset A sells all 100 shares BEFORE A's pay date!
    r1 = w.step(
        [
            BarInputV3Py(
                prev_close_px_i64=9 * PRICE_TICK_SCALE,
                open_px_i64=9 * PRICE_TICK_SCALE,
                close_px_i64=9 * PRICE_TICK_SCALE,
                target_delta_qty_micro=-100 * QTY_MICRO_SCALE,
            ),
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=10 * PRICE_TICK_SCALE,
                close_px_i64=10 * PRICE_TICK_SCALE,
                pay_dividend_px_i64=1 * PRICE_TICK_SCALE,  # B pays -> MUST NOT touch A!
            ),
        ],
        decision_ts_ns=4000,
        open_ts_ns=5000,
        close_ts_ns=6000,
    )
    assert r1.account.receivable_femto == div100  # A's receivable untouched by B!
    assert w.assets[0].qty_micro == 0

    # Step 2: A's own pay-date arrives while qty_A == 0 -> frozen entitlement 100 settles to cash!
    r2 = w.step(
        [
            BarInputV3Py(
                prev_close_px_i64=9 * PRICE_TICK_SCALE,
                open_px_i64=9 * PRICE_TICK_SCALE,
                close_px_i64=9 * PRICE_TICK_SCALE,
                pay_dividend_px_i64=1 * PRICE_TICK_SCALE,
                pay_corp_event_id=9001,
            ),
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=10 * PRICE_TICK_SCALE,
                close_px_i64=10 * PRICE_TICK_SCALE,
            ),
        ],
        decision_ts_ns=7000,
        open_ts_ns=8000,
        close_ts_ns=9000,
    )
    assert r2.account.receivable_femto == 0
    assert r2.account.cash_femto == r1.account.cash_femto + div100

    # Step 3: Duplicate pay-date for event 9001 settles ZERO (idempotent!)
    r3 = w.step(
        [
            BarInputV3Py(
                prev_close_px_i64=9 * PRICE_TICK_SCALE,
                open_px_i64=9 * PRICE_TICK_SCALE,
                close_px_i64=9 * PRICE_TICK_SCALE,
                pay_dividend_px_i64=1 * PRICE_TICK_SCALE,
                pay_corp_event_id=9001,
            ),
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=10 * PRICE_TICK_SCALE,
                close_px_i64=10 * PRICE_TICK_SCALE,
            ),
        ],
        decision_ts_ns=10_000,
        open_ts_ns=11_000,
        close_ts_ns=12_000,
    )
    assert r3.account.cash_femto == r2.account.cash_femto


def test_p0_5_tradability_bits_and_persistent_delisting(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    cfg = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=200, close_ts_ns=300)
    acc0 = AccountStateV3Py(cash_femto=1_000_000 * FEMTO_SCALE)
    a0 = [AssetStateV3Py(asset_uid=0x501, qty_micro=0, market_id=V15_MARKET_US_EQ)]

    # 1) Reserved bit 12 rejected in BOTH backends
    b_res = [
        BarInputV3Py(
            prev_close_px_i64=50 * PRICE_TICK_SCALE,
            open_px_i64=50 * PRICE_TICK_SCALE,
            close_px_i64=50 * PRICE_TICK_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN | 0x1000,
        )
    ]
    assert step_world_v3_py(cfg, a0, b_res, acc0)[0] == V15_SIM_INVALID_ARGUMENT
    assert native_bridge.step_world_v3(cfg, a0, b_res, acc0)[0] == V15_SIM_INVALID_ARGUMENT

    # 2) BUY_EXEC clear blocks buy; SELL_EXEC clear blocks sell; SHORTABLE clear blocks short
    w = WorldStepperV3(
        a0,
        1_000_000 * FEMTO_SCALE,
        config=WorldStepperConfig(
            world_seed=5, ow_lambda_trans_q32=0, ow_lambda_perm_q32=0, backend="verify_parity"
        ),
        bridge=native_bridge,
    )
    r_nobuy = w.step(
        [
            BarInputV3Py(
                prev_close_px_i64=50 * PRICE_TICK_SCALE,
                open_px_i64=50 * PRICE_TICK_SCALE,
                close_px_i64=50 * PRICE_TICK_SCALE,
                target_delta_qty_micro=10 * QTY_MICRO_SCALE,
                bar_tradability_bits=TRAD_BIT_TRADED | TRAD_BIT_SELL_EXEC,
            )
        ],
        decision_ts_ns=100,
        open_ts_ns=200,
        close_ts_ns=300,
    )
    assert r_nobuy.trades[0].reason == V15_EXEC_SIDE_FORBIDDEN
    assert r_nobuy.trades[0].exec_qty_micro == 0

    r_noshort = w.step(
        [
            BarInputV3Py(
                prev_close_px_i64=50 * PRICE_TICK_SCALE,
                open_px_i64=50 * PRICE_TICK_SCALE,
                close_px_i64=50 * PRICE_TICK_SCALE,
                target_delta_qty_micro=-10 * QTY_MICRO_SCALE,
                bar_tradability_bits=TRAD_BIT_TRADED | TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC,
            )
        ],
        decision_ts_ns=400,
        open_ts_ns=500,
        close_ts_ns=600,
    )
    assert r_noshort.trades[0].reason == V15_EXEC_NOT_SHORTABLE
    assert r_noshort.trades[0].exec_qty_micro == 0

    # 3) DELIST_TERMINAL persists across ordinary subsequent bars until explicit allow_relist=1!
    r_del = w.step(
        [
            BarInputV3Py(
                prev_close_px_i64=50 * PRICE_TICK_SCALE,
                open_px_i64=50 * PRICE_TICK_SCALE,
                close_px_i64=50 * PRICE_TICK_SCALE,
                delist_recovery_px_i64=5 * PRICE_TICK_SCALE,
                bar_tradability_bits=TRAD_BIT_DELIST_TERMINAL,
            )
        ],
        decision_ts_ns=700,
        open_ts_ns=800,
        close_ts_ns=900,
    )
    assert r_del.trades[0].reason == V15_EXEC_DELISTED
    assert w.assets[0].delisted_permanently == 1

    r_after = w.step(
        [
            BarInputV3Py(
                prev_close_px_i64=50 * PRICE_TICK_SCALE,
                open_px_i64=50 * PRICE_TICK_SCALE,
                close_px_i64=55 * PRICE_TICK_SCALE,
                target_delta_qty_micro=10 * QTY_MICRO_SCALE,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            )
        ],
        decision_ts_ns=1000,
        open_ts_ns=1100,
        close_ts_ns=1200,
    )
    assert r_after.trades[0].reason == V15_EXEC_DELISTED
    assert r_after.trades[0].exec_qty_micro == 0
    assert w.assets[0].qty_micro == 0


def test_p0_6_committed_clock_rejects_overlapping_windows(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    a0 = [AssetStateV3Py(asset_uid=0x601, market_id=V15_MARKET_US_EQ)]
    bar = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=85 * PRICE_TICK_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    # WorldStepperV3 rejects (10,11,100) -> (20,21,22)
    w = WorldStepperV3(
        a0,
        1_000_000 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=6, backend="verify_parity"),
        bridge=native_bridge,
    )
    w.step(bar, decision_ts_ns=10, open_ts_ns=11, close_ts_ns=100)
    with pytest.raises(ValueError, match="overlapping transition"):
        w.step(bar, decision_ts_ns=20, open_ts_ns=21, close_ts_ns=22)

    # Raw Python & C++20 APIs ALSO reject overlapping window identically!
    cfg_overlap = StepConfigV3Py(decision_ts_ns=20, open_ts_ns=21, close_ts_ns=22, step_idx=1)
    assert step_world_v3_py(cfg_overlap, w.assets, bar, w.account)[0] == V15_SIM_INVALID_ARGUMENT
    assert (
        native_bridge.step_world_v3(cfg_overlap, w.assets, bar, w.account)[0]
        == V15_SIM_INVALID_ARGUMENT
    )

    # Non-overlapping (100,101,200) succeeds cleanly
    r2 = w.step(bar, decision_ts_ns=100, open_ts_ns=101, close_ts_ns=200)
    assert r2.status == V15_SIM_OK


def test_p1_1_canonical_10step_golden_sha256_and_full_state_digest_sensitivity(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    # Exact Python mirror of native/tests/test_v15_world_sim_core.cpp canonical 10-step test
    state_py = [
        AssetStateV3Py(
            asset_uid=0x062692A32FC91F0E, lot_size_micro=QTY_MICRO_SCALE, market_id=V15_MARKET_US_EQ
        ),
        AssetStateV3Py(
            asset_uid=0x21038F169B17844F,
            lot_size_micro=100 * QTY_MICRO_SCALE,
            market_id=V15_MARKET_CN_A,
            board_type=V15_CN_BOARD_MAIN,
            odd_lot_exit=1,
        ),
        AssetStateV3Py(
            asset_uid=0x3F0E9D856D9BD15C, lot_size_micro=1, market_id=V15_MARKET_CRYPTO_24X7
        ),
    ]
    books_py = [FlatBookL2Py(), FlatBookL2Py(), FlatBookL2Py()]
    acc_py = AccountStateV3Py(cash_femto=1_000_000 * FEMTO_SCALE)

    state_cc = [a.clone() for a in state_py]
    books_cc = [b.clone() for b in books_py]
    acc_cc = acc_py.clone()

    h_py = hashlib.sha256()
    h_cc = hashlib.sha256()

    for step in range(10):
        dec_ts = 1_700_000_000_000_000_000 + step * 86_400_000_000_000
        cfg = StepConfigV3Py(
            decision_ts_ns=dec_ts,
            open_ts_ns=dec_ts + 1_000_000_000,
            close_ts_ns=dec_ts + 1_000_000_000 + 23_400_000_000_000,
            world_seed=42,
            env_id=3,
            step_idx=step,
            rho_ow_step_q32=LN2_Q32,
            rho_refill_q32=Q32_ONE // 100,
            ow_lambda_trans_q32=Q32_ONE // 2,
            ow_lambda_perm_q32=Q32_ONE // 4,
        )
        bars = []
        for i in range(3):
            prev_px = (50 + i * 20 + step) * PRICE_TICK_SCALE
            op_px = prev_px + 100_000_000
            cl_px = op_px + (250_000_000 if step % 2 == 0 else -150_000_000)
            bars.append(
                BarInputV3Py(
                    prev_close_px_i64=prev_px,
                    open_px_i64=op_px,
                    close_px_i64=cl_px,
                    adv_micro=5_000_000 * QTY_MICRO_SCALE,
                    sigma_q32=Q32_ONE // 40,
                    commission_ppb=200_000,
                    sell_tax_ppb=500_000 if i == 1 else 0,
                    borrow_rate_ppb=100_000 if i == 0 else 0,
                    funding_rate_ppb=100_000 if i == 2 else 0,
                    dividend_px_i64=500_000_000 if (i == 0 and step == 2) else 0,
                    ex_corp_event_id=7701 if (i == 0 and step == 2) else 0,
                    pay_dividend_px_i64=500_000_000 if (i == 0 and step == 5) else 0,
                    pay_corp_event_id=7701 if (i == 0 and step == 5) else 0,
                    target_delta_qty_micro=(200 if step % 2 == 0 else -100) * QTY_MICRO_SCALE,
                    bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                    uptick_flag=1,
                    new_session_day=1,
                    has_book_l2=1,
                )
            )
            for bk in (books_py[i], books_cc[i]):
                bk.bid_px_i64[0] = op_px - 10_000_000
                bk.bid_qty_i64[0] = 500 * QTY_MICRO_SCALE
                bk.ask_px_i64[0] = op_px + 10_000_000
                bk.ask_qty_i64[0] = 500 * QTY_MICRO_SCALE
                bk.last_ts_ns = cfg.open_ts_ns

        st_p, state_py, acc_py, tr_py = step_world_v3_py(cfg, state_py, bars, acc_py, books_py)
        st_c, state_cc, acc_cc, tr_cc, dig_cc = native_bridge.step_world_v3(
            cfg, state_cc, bars, acc_cc, books_cc
        )
        assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
        dig_py = sha256_state_digest_py(state_py, acc_py, tr_py, books_py)
        assert dig_py == dig_cc
        h_py.update(dig_py)
        h_cc.update(dig_cc)

    assert h_py.hexdigest() == CANONICAL_10STEP_FULL_STATE_GOLDEN_SHA256
    assert h_cc.hexdigest() == CANONICAL_10STEP_FULL_STATE_GOLDEN_SHA256

    # Sensitivity: mutating book, lot, corp_history, delisted, config, next_step_idx, or mark!
    empty_trades = [TradeOutputV3Py() for _ in range(3)]
    base_d = sha256_state_digest_py(state_py, acc_py, empty_trades, books_py)

    b_mut = [b.clone() for b in books_py]
    b_mut[0].overflow_shadow_depl_i64[1] += 1
    assert sha256_state_digest_py(state_py, acc_py, empty_trades, b_mut) != base_d

    a_mut_lot = [a.clone() for a in state_py]
    a_mut_lot[1].lot_size_micro += 1
    assert sha256_state_digest_py(a_mut_lot, acc_py, empty_trades, books_py) != base_d

    a_mut_hist = [a.clone() for a in state_py]
    a_mut_hist[0].corp_event_history[0].kind_flags ^= CORP_EV_FLAG_PAY_SETTLED
    assert sha256_state_digest_py(a_mut_hist, acc_py, empty_trades, books_py) != base_d

    a_mut_del = [a.clone() for a in state_py]
    a_mut_del[2].delisted_permanently = 1
    assert sha256_state_digest_py(a_mut_del, acc_py, empty_trades, books_py) != base_d

    a_mut_mark = [a.clone() for a in state_py]
    a_mut_mark[0].last_valid_mark_px_i64 += 1
    assert sha256_state_digest_py(a_mut_mark, acc_py, empty_trades, books_py) != base_d

    acc_mut_seed = acc_py.clone()
    acc_mut_seed.cfg_world_seed += 1
    assert sha256_state_digest_py(state_py, acc_mut_seed, empty_trades, books_py) != base_d

    acc_mut_step = acc_py.clone()
    acc_mut_step.next_philox_step_idx += 1
    assert sha256_state_digest_py(state_py, acc_mut_step, empty_trades, books_py) != base_d

    a_mut_rlo = [a.clone() for a in state_py]
    a_mut_rlo[0].settled_range_lo = 1
    assert sha256_state_digest_py(a_mut_rlo, acc_py, empty_trades, books_py) != base_d

    a_mut_rhi = [a.clone() for a in state_py]
    a_mut_rhi[0].settled_range_hi = 1
    assert sha256_state_digest_py(a_mut_rhi, acc_py, empty_trades, books_py) != base_d

    a_mut_rccy = [a.clone() for a in state_py]
    a_mut_rccy[0].settled_range_ccy = 1
    assert sha256_state_digest_py(a_mut_rccy, acc_py, empty_trades, books_py) != base_d


def test_p1_4_initial_inventory_reconciled_nav_no_phantom_profit(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    asset = [
        AssetStateV3Py(asset_uid=0x1401, qty_micro=1 * QTY_MICRO_SCALE, market_id=V15_MARKET_US_EQ)
    ]
    # Missing opening marks with non-zero inventory fails closed!
    with pytest.raises(ValueError, match="initial_mark_prices_i64"):
        WorldStepperV3(asset, 900 * FEMTO_SCALE, bridge=native_bridge)

    # With opening mark = 100 -> initial NAV = 900 + 100 = 1000; flat step gives exact 0 delta!
    w = WorldStepperV3(
        asset,
        900 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=14, backend="verify_parity"),
        bridge=native_bridge,
        initial_mark_prices_i64=[100 * PRICE_TICK_SCALE],
    )
    assert w.account.nav_femto == 1000 * FEMTO_SCALE
    rec = w.step(
        [
            BarInputV3Py(
                prev_close_px_i64=100 * PRICE_TICK_SCALE,
                open_px_i64=100 * PRICE_TICK_SCALE,
                close_px_i64=100 * PRICE_TICK_SCALE,
                target_delta_qty_micro=0,
            )
        ],
        decision_ts_ns=1000,
        open_ts_ns=2000,
        close_ts_ns=3000,
    )
    assert rec.nav_delta_femto == 0
    assert rec.account.nav_femto == 1000 * FEMTO_SCALE


# ---------------------------------------------------------------------------
# 3. Literal 0-Bit SHA-256 C++20 <-> Python Parity Across 1,000-Step Multi-Market Rollout
# ---------------------------------------------------------------------------


def test_literal_0bit_sha256_parity_1000_step_multi_market_rollout(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    def init_assets() -> list[AssetStateV3Py]:
        return [
            AssetStateV3Py(
                asset_uid=0x062692A32FC91F0E,
                qty_micro=0,
                lot_size_micro=QTY_MICRO_SCALE,
                market_id=V15_MARKET_US_EQ,
            ),
            AssetStateV3Py(
                asset_uid=0x21038F169B17844F,
                qty_micro=100 * QTY_MICRO_SCALE,
                locked_buy_qty_micro=0,
                sellable_start_micro=100 * QTY_MICRO_SCALE,
                lot_size_micro=100 * QTY_MICRO_SCALE,
                market_id=V15_MARKET_CN_A,
                board_type=V15_CN_BOARD_MAIN,
                odd_lot_exit=1,
            ),
            AssetStateV3Py(
                asset_uid=0x3F0E9D856D9BD15C,
                qty_micro=0,
                lot_size_micro=1,
                market_id=V15_MARKET_CRYPTO_24X7,
            ),
        ]

    t_base = -1_372_896_000_000_000_000  # Pre-1970 start (1926-07-01)!

    def init_books() -> list[FlatBookL2Py]:
        books = []
        for idx in range(3):
            bk = FlatBookL2Py()
            base = (50 + idx * 25) * PRICE_TICK_SCALE
            for lv in range(10):
                bk.bid_px_i64[lv] = base - (lv + 1) * 10_000_000
                bk.bid_qty_i64[lv] = (500 + lv * 50) * QTY_MICRO_SCALE
                bk.ask_px_i64[lv] = base + (lv + 1) * 10_000_000
                bk.ask_qty_i64[lv] = (500 + lv * 50) * QTY_MICRO_SCALE
            bk.last_ts_ns = t_base
            books.append(bk)
        return books

    cash0 = 5_000_000 * FEMTO_SCALE
    init_marks = [50 * PRICE_TICK_SCALE, 75 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE]
    w_cc = WorldStepperV3(
        init_assets(),
        cash0,
        config=WorldStepperConfig(world_seed=2026, env_id=9, backend="cpp"),
        initial_books=init_books(),
        bridge=native_bridge,
        initial_mark_prices_i64=init_marks,
    )
    w_py = WorldStepperV3(
        init_assets(),
        cash0,
        config=WorldStepperConfig(world_seed=2026, env_id=9, backend="python"),
        initial_books=init_books(),
        initial_mark_prices_i64=init_marks,
    )

    for step in range(1000):
        t_dec = t_base + step * 86_400_000_000_000
        t_op = t_dec + 1_000_000_000
        t_cl = t_op + 23_400_000_000_000
        bars = []
        for i in range(3):
            drift = ((step * 17 + i * 31) % 21) - 10
            prev_c = (50 + i * 25 + (step % 7)) * PRICE_TICK_SCALE
            op = prev_c + drift * 20_000_000
            cl = op + ((-drift) if step % 3 == 0 else drift) * 15_000_000
            is_halt = 1 if (step % 97 == 50 and i == 0) else 0
            div_ev = (step // 120) + 1
            div_px = 500_000_000 if (step % 120 == 10 and i == 0) else 0
            ex_ev_id = (10_000 + div_ev) if div_px > 0 else 0
            pay_px = 500_000_000 if (step % 120 == 15 and i == 0) else 0
            pay_ev_id = (10_000 + div_ev) if pay_px > 0 else 0
            new_day = 0 if (step % 5 == 3 and i == 1) else 1
            delta = (200 if (step + i) % 2 == 0 else -150) * QTY_MICRO_SCALE
            bars.append(
                BarInputV3Py(
                    prev_close_px_i64=prev_c,
                    open_px_i64=op,
                    close_px_i64=cl,
                    adv_micro=4_000_000 * QTY_MICRO_SCALE,
                    sigma_q32=Q32_ONE // 40,
                    dividend_px_i64=div_px,
                    ex_corp_event_id=ex_ev_id,
                    pay_dividend_px_i64=pay_px,
                    pay_corp_event_id=pay_ev_id,
                    borrow_rate_ppb=150_000 if i == 0 else 0,
                    funding_rate_ppb=(100_000 if step % 2 == 0 else -50_000) if i == 2 else 0,
                    sell_tax_ppb=500_000 if i == 1 else 0,
                    commission_ppb=200_000,
                    target_delta_qty_micro=delta,
                    max_part_qty_micro=250 * QTY_MICRO_SCALE,
                    bar_tradability_bits=TRAD_BIT_HALTED if is_halt else TRAD_BITS_DEFAULT_OPEN,
                    uptick_flag=1 if (step % 4 != 0) else 0,
                    new_session_day=new_day,
                    has_book_l2=1 if (step % 10 == 0) else 0,
                )
            )
        r_cc = w_cc.step(bars, decision_ts_ns=t_dec, open_ts_ns=t_op, close_ts_ns=t_cl)
        r_py = w_py.step(bars, decision_ts_ns=t_dec, open_ts_ns=t_op, close_ts_ns=t_cl)
        assert r_cc.step_sha256 == r_py.step_sha256, f"Parity broke at step {step}"

    digest_cc = w_cc.trajectory_sha256_hex()
    digest_py = w_py.trajectory_sha256_hex()
    assert digest_cc == digest_py
    assert w_cc.verify_accounting_conservation(cash0)
    assert w_py.verify_accounting_conservation(cash0)
    assert w_cc.pnl_tracker.horizon_pnl_femto(252) is not None


# ---------------------------------------------------------------------------
# 4. Multi-Market Exchange Laws (CN / US / Crypto)
# ---------------------------------------------------------------------------


def test_exchange_laws_cn_us_crypto_rules() -> None:
    assert CNAshareExchangeLaw.stamp_duty_ppb(date(2007, 6, 1)) == (3_000_000, 3_000_000)
    assert CNAshareExchangeLaw.stamp_duty_ppb(date(2023, 8, 27)) == (0, 1_000_000)
    assert CNAshareExchangeLaw.stamp_duty_ppb(date(2023, 8, 28)) == (0, 500_000)
    assert CNAshareExchangeLaw.price_limits_i64(10_150_000_000, "main", date(2023, 1, 5)) == (
        11_170_000_000,
        9_140_000_000,
    )
    assert CNAshareExchangeLaw.price_limits_i64(10_000_000_000, "chinext", date(2020, 8, 23)) == (
        11_000_000_000,
        9_000_000_000,
    )
    assert CNAshareExchangeLaw.price_limits_i64(10_000_000_000, "chinext", date(2020, 8, 24)) == (
        12_000_000_000,
        8_000_000_000,
    )
    assert CNAshareExchangeLaw.price_limits_i64(10_000_000_000, "st", date(2023, 1, 5)) == (
        10_500_000_000,
        9_500_000_000,
    )
    assert CNAshareExchangeLaw.lot_and_min_order_micro("star") == (
        QTY_MICRO_SCALE,
        200 * QTY_MICRO_SCALE,
    )

    ledger = CNTPlusOneLotLedger(qty_total_micro=100 * QTY_MICRO_SCALE, locked_buy_today_micro=0)
    ledger.apply_fill(10 * QTY_MICRO_SCALE)
    assert ledger.sellable_start_micro == 100 * QTY_MICRO_SCALE
    v100 = CNAshareExchangeLaw.validate_order(
        ledger=ledger,
        desired_delta_micro=-100 * QTY_MICRO_SCALE,
        prev_close_px_i64=10 * PRICE_TICK_SCALE,
        causal_open_px_i64=10 * PRICE_TICK_SCALE,
        board="main",
        session_date=date(2023, 9, 1),
    )
    assert v100.allowed and v100.executable_delta_micro == -100 * QTY_MICRO_SCALE
    v101 = CNAshareExchangeLaw.validate_order(
        ledger=ledger,
        desired_delta_micro=-101 * QTY_MICRO_SCALE,
        prev_close_px_i64=10 * PRICE_TICK_SCALE,
        causal_open_px_i64=10 * PRICE_TICK_SCALE,
        board="main",
        session_date=date(2023, 9, 1),
    )
    assert (
        (not v101.allowed)
        and v101.reason == "CN_T1_LOCKED"
        and v101.blocked_qty_micro == QTY_MICRO_SCALE
    )
    ledger.on_new_session_day()
    v110 = CNAshareExchangeLaw.validate_order(
        ledger=ledger,
        desired_delta_micro=-110 * QTY_MICRO_SCALE,
        prev_close_px_i64=10 * PRICE_TICK_SCALE,
        causal_open_px_i64=10 * PRICE_TICK_SCALE,
        board="main",
        session_date=date(2023, 9, 2),
        odd_lot_exit=True,
    )
    assert v110.allowed and v110.executable_delta_micro == -110 * QTY_MICRO_SCALE

    # P0-7: Contra-side depth at +10% limit touch allows fill up to contra depth
    v_touch = CNAshareExchangeLaw.validate_order(
        ledger=ledger,
        desired_delta_micro=500 * QTY_MICRO_SCALE,
        prev_close_px_i64=10 * PRICE_TICK_SCALE,
        causal_open_px_i64=11 * PRICE_TICK_SCALE,
        board="main",
        session_date=date(2023, 9, 2),
        contra_depth_micro=300 * QTY_MICRO_SCALE,
    )
    assert v_touch.allowed and v_touch.executable_delta_micro == 300 * QTY_MICRO_SCALE

    # US Equities
    assert len(US_NYSE_HALF_DAYS_52) == 52
    assert USEquityExchangeLaw.is_half_day("2023-11-24")
    assert USEquityExchangeLaw.session_minutes("2023-11-24") == 210
    assert USEquityExchangeLaw.session_minutes("2023-11-22") == 390
    assert USEquityExchangeLaw.settlement_cycle_days(date(2024, 5, 27)) == 2
    assert USEquityExchangeLaw.settlement_cycle_days(date(2024, 5, 28)) == 1
    assert USEquityExchangeLaw.check_ssr_trigger(100 * PRICE_TICK_SCALE, 90 * PRICE_TICK_SCALE)
    assert not USEquityExchangeLaw.check_ssr_short_allowed(
        ssr_active=True,
        order_limit_px_i64=90 * PRICE_TICK_SCALE,
        nbbo_best_bid_i64=90 * PRICE_TICK_SCALE,
    )
    assert USEquityExchangeLaw.check_ssr_short_allowed(
        ssr_active=True, order_limit_px_i64=90_010_000_000, nbbo_best_bid_i64=90 * PRICE_TICK_SCALE
    )
    assert not USEquityExchangeLaw.check_pdt_allowed(
        account_equity_femto=20_000 * FEMTO_SCALE, rolling_5bd_day_trades=4
    )
    assert USEquityExchangeLaw.check_pdt_allowed(
        account_equity_femto=30_000 * FEMTO_SCALE, rolling_5bd_day_trades=10
    )
    assert USEquityExchangeLaw.is_valid_tick(10_010_000_000)
    assert not USEquityExchangeLaw.is_valid_tick(10_005_000_000)
    assert USEquityExchangeLaw.is_valid_tick(500_100_000)
    reg_t = USEquityExchangeLaw.check_margin(
        equity_femto=40_000 * FEMTO_SCALE,
        long_notional_femto=50_000 * FEMTO_SCALE,
        short_notional_femto=50_000 * FEMTO_SCALE,
        portfolio_margin=False,
    )
    pm = USEquityExchangeLaw.check_margin(
        equity_femto=40_000 * FEMTO_SCALE,
        long_notional_femto=50_000 * FEMTO_SCALE,
        short_notional_femto=50_000 * FEMTO_SCALE,
        portfolio_margin=True,
    )
    assert (not reg_t.initial_ok) and reg_t.maintenance_ok and pm.initial_ok

    # Crypto Perpetuals
    t_08 = int(datetime(2023, 6, 1, 8, 0, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
    t_09 = int(datetime(2023, 6, 1, 9, 0, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
    assert CryptoExchangeLaw.is_funding_timestamp(t_08, interval_hours=8)
    assert not CryptoExchangeLaw.is_funding_timestamp(t_09, interval_hours=8)
    p_liq_l, p_bank_l = CryptoExchangeLaw.isolated_linear_liq_and_bankruptcy(
        entry_price=100.0, leverage=10.0, side=1, funding_paid_per_unit=1.0, mmr=0.005, c_liq=0.005
    )
    p_liq_s, p_bank_s = CryptoExchangeLaw.isolated_linear_liq_and_bankruptcy(
        entry_price=100.0, leverage=10.0, side=-1, funding_paid_per_unit=1.0, mmr=0.005, c_liq=0.005
    )
    assert p_liq_l == pytest.approx(91.9191919192, rel=1e-9)
    assert p_bank_l == pytest.approx(91.0, abs=1e-12)
    assert p_liq_s == pytest.approx(107.9207920792, rel=1e-9)
    assert p_bank_s == pytest.approx(109.0, abs=1e-12)
    adl = CryptoExchangeLaw.evaluate_liquidation_and_adl(
        entry_price=100.0,
        mark_price=89.0,
        signed_qty_micro=10 * QTY_MICRO_SCALE,
        leverage=10.0,
        funding_paid_per_unit=1.0,
        insurance_fund_femto=0,
    )
    assert adl.is_liquidated and adl.is_bankrupt_adl and adl.adl_haircut_notional_femto > 0


# ---------------------------------------------------------------------------
# 5. Full Astra Witness #4 (P0-7) Replay in BOTH Public Engines!
# ---------------------------------------------------------------------------


def test_astra_witness_4_cn_t1_oddlot_and_d9_closure_both_engines(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    rules_cn = InstitutionalMarketRules.for_cn(
        cn_mode="long_only",
        pos_cap=0.90,
        gross_floor=0.0,
        hard_gross_floor_min=0.0,
        allow_v15_selective_abstention=True,
        gross_limit=1.0,
        max_adv_participation=0.50,
    )
    engine = ExecutionMicrostructureEngine(rules_cn)
    bsz, n_assets = 1, 2
    board = torch.tensor([CN_BOARD_MAIN, CN_BOARD_MAIN], dtype=torch.long)
    sig = torch.full((bsz, n_assets), 0.02)
    adv = torch.full((bsz, n_assets), 5e8)
    mask = torch.ones((bsz, n_assets))

    # --- Fixture (a): +2% open -> +10% limit-up close (BOTH engines execute open buy!) ---
    st0 = engine.init_state(bsz, n_assets)
    w_buy = torch.tensor([[0.25, 0.25]])
    _, info_a = engine.execute_step(
        st0,
        w_buy,
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=torch.tensor([[0.10, 0.10]]),
        open_gap=torch.tensor([[0.02, 0.10]]),
        board_type=board,
        project_target=False,
    )
    assert float(info_a["dw_executed"][0, 0]) == pytest.approx(0.25, abs=1e-6)
    assert float(info_a["dw_executed"][0, 1]) == 0.0

    # --- Fixture (b): +2% open -> 14:30 +10% limit touch (locked/contra) -> +4% reversal! ---
    # Engine 1 (`ExecutionMicrostructureEngine`): 3 intraday slices on the SAME trading day!
    st_b = engine.init_state(bsz, n_assets, initial_day_int=torch.tensor([100]))
    day100 = torch.tensor([100])
    # Slice 1 (09:30 open +2%): buys execute cleanly
    st_b, inf_0930 = engine.execute_step(
        st_b,
        torch.tensor([[0.20, 0.20]]),
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=torch.tensor([[0.02, 0.02]]),
        open_gap=torch.tensor([[0.02, 0.02]]),
        board_type=board,
        day_int=day100,
        advance_settlement_day=False,
        use_explicit_order_delta=True,
        project_target=False,
    )
    assert float(inf_0930["dw_executed"][0, 0]) == pytest.approx(0.20, abs=1e-6)
    # Slice 2 (14:30 +10% limit): Asset 0 locked (0 contra depth), Asset 1 has 0.10 contra ask!
    st_b, inf_1430 = engine.execute_step(
        st_b,
        torch.tensor([[0.15, 0.15]]),
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=torch.tensor([[0.10, 0.10]]),
        open_gap=torch.tensor([[0.10, 0.10]]),
        contra_ask_depth_at_limit=torch.tensor([[0.0, 0.10]]),
        board_type=board,
        day_int=day100,
        advance_settlement_day=False,
        use_explicit_order_delta=True,
        project_target=False,
    )
    assert float(inf_1430["dw_executed"][0, 0]) == 0.0  # Locked at 14:30!
    assert float(inf_1430["dw_executed"][0, 1]) == pytest.approx(
        0.10, abs=1e-6
    )  # Contra depth filled!
    # Slice 3 (14:55 reversal to +4%): new +0.10 plus unfilled 14:30 carryover fills cleanly!
    _, inf_rev = engine.execute_step(
        st_b,
        torch.tensor([[0.10, 0.10]]),
        sigma_phys=sig,
        adv_phys=adv,
        asset_mask=mask,
        realized_return=torch.tensor([[0.04, 0.04]]),
        open_gap=torch.tensor([[0.04, 0.04]]),
        board_type=board,
        day_int=day100,
        advance_settlement_day=False,
        use_explicit_order_delta=True,
        project_target=False,
    )
    decay = float(rules_cn.carryover_decay)
    assert float(inf_rev["dw_executed"][0, 0]) == pytest.approx(0.10 + 0.15 * decay, abs=1e-6)
    assert float(inf_rev["dw_executed"][0, 1]) == pytest.approx(0.10 + 0.05 * decay, abs=1e-6)

    # Engine 2 (`WorldStepperV3`, C++20 <-> Python 0-bit parity): EXACT SAME 3-slice replay!
    t0 = 1_695_000_000_000_000_000
    bk_locked = FlatBookL2Py()  # No ask depth at +10%
    bk_contra = FlatBookL2Py()
    bk_contra.ask_px_i64[0] = 11 * PRICE_TICK_SCALE  # 300 shares resting at +10% limit!
    bk_contra.ask_qty_i64[0] = 300 * QTY_MICRO_SCALE
    w_d9 = WorldStepperV3(
        [
            AssetStateV3Py(
                asset_uid=0xD901,
                lot_size_micro=100 * QTY_MICRO_SCALE,
                market_id=V15_MARKET_CN_A,
                board_type=V15_CN_BOARD_MAIN,
                odd_lot_exit=1,
            ),
            AssetStateV3Py(
                asset_uid=0xD902,
                lot_size_micro=100 * QTY_MICRO_SCALE,
                market_id=V15_MARKET_CN_A,
                board_type=V15_CN_BOARD_MAIN,
                odd_lot_exit=1,
            ),
        ],
        1_000_000 * FEMTO_SCALE,
        config=WorldStepperConfig(
            world_seed=9, ow_lambda_trans_q32=0, ow_lambda_perm_q32=0, backend="verify_parity"
        ),
        initial_books=[bk_locked, bk_contra],
        bridge=native_bridge,
    )
    # 09:30 open +2% -> executes cleanly
    rec_0930 = w_d9.step(
        [
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=10_200_000_000,
                close_px_i64=10_200_000_000,
                target_delta_qty_micro=200 * QTY_MICRO_SCALE,
                new_session_day=1,
            ),
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=10_200_000_000,
                close_px_i64=10_200_000_000,
                target_delta_qty_micro=200 * QTY_MICRO_SCALE,
                new_session_day=1,
            ),
        ],
        decision_ts_ns=t0,
        open_ts_ns=t0 + 1000,
        close_ts_ns=t0 + 2000,
    )
    assert (
        rec_0930.trades[0].reason == V15_EXEC_OK
        and rec_0930.trades[0].exec_qty_micro == 200 * QTY_MICRO_SCALE
    )
    # 14:30 +10% limit: Asset 0 locked (0 fill, LIMIT_UP); Asset 1 fills 300 contra ask depth!
    rec_1430 = w_d9.step(
        [
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=11 * PRICE_TICK_SCALE,
                close_px_i64=11 * PRICE_TICK_SCALE,
                target_delta_qty_micro=500 * QTY_MICRO_SCALE,
                new_session_day=0,
                has_book_l2=1,
            ),
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=11 * PRICE_TICK_SCALE,
                close_px_i64=11 * PRICE_TICK_SCALE,
                target_delta_qty_micro=500 * QTY_MICRO_SCALE,
                new_session_day=0,
                has_book_l2=1,
            ),
        ],
        decision_ts_ns=t0 + 18_000_000_000_000,
        open_ts_ns=t0 + 18_000_000_001_000,
        close_ts_ns=t0 + 18_000_000_002_000,
    )
    assert rec_1430.trades[0].reason == V15_EXEC_LIMIT_UP and rec_1430.trades[0].exec_qty_micro == 0
    assert (
        rec_1430.trades[1].reason == V15_EXEC_PARTIAL_CAP
        and rec_1430.trades[1].exec_qty_micro == 300 * QTY_MICRO_SCALE
    )
    # 14:55 reversal to +4%: Asset 0 executes cleanly again!
    rec_rev = w_d9.step(
        [
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=10_400_000_000,
                close_px_i64=10_400_000_000,
                target_delta_qty_micro=100 * QTY_MICRO_SCALE,
                new_session_day=0,
            ),
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=10_400_000_000,
                close_px_i64=10_400_000_000,
                target_delta_qty_micro=100 * QTY_MICRO_SCALE,
                new_session_day=0,
            ),
        ],
        decision_ts_ns=t0 + 19_500_000_000_000,
        open_ts_ns=t0 + 19_500_000_001_000,
        close_ts_ns=t0 + 19_500_000_002_000,
    )
    assert (
        rec_rev.trades[0].reason == V15_EXEC_OK
        and rec_rev.trades[0].exec_qty_micro == 100 * QTY_MICRO_SCALE
    )

    # --- Fixture (c): Same-day CN T+1 `100+10` sell sequence in BOTH public engines! ---
    # Engine 1 (`ExecutionMicrostructureEngine`): 0.100 settled + 0.010 today -> sell 0.101 -> 0.100
    st_t1 = engine.init_state(1, 1, initial_day_int=torch.tensor([200]))
    st_t1.weights.fill_(0.100)
    st_t1.sellable_inventory.fill_(0.100)
    st_t1.locked_buy_inventory.fill_(0.0)
    st_t1, inf_buy10 = engine.execute_step(
        st_t1,
        torch.tensor([[0.010]]),
        sigma_phys=torch.tensor([[0.02]]),
        adv_phys=torch.tensor([[5e8]]),
        asset_mask=torch.ones((1, 1)),
        realized_return=torch.tensor([[0.0]]),
        open_gap=torch.tensor([[0.0]]),
        board_type=torch.tensor([CN_BOARD_MAIN]),
        day_int=torch.tensor([200]),
        advance_settlement_day=False,
        use_explicit_order_delta=True,
        project_target=False,
    )
    assert float(inf_buy10["dw_executed"][0, 0]) == pytest.approx(0.010, abs=1e-6)
    # Same-day sell 0.101 (> 0.100 sellable_start): blocks 0.001, executes 0.100, keeps 0.010 locked
    st_t1_after_101, inf_sell101 = engine.execute_step(
        st_t1,
        torch.tensor([[-0.101]]),
        sigma_phys=torch.tensor([[0.02]]),
        adv_phys=torch.tensor([[5e8]]),
        asset_mask=torch.ones((1, 1)),
        realized_return=torch.tensor([[0.0]]),
        open_gap=torch.tensor([[0.0]]),
        board_type=torch.tensor([CN_BOARD_MAIN]),
        day_int=torch.tensor([200]),
        advance_settlement_day=False,
        use_explicit_order_delta=True,
        project_target=False,
    )
    assert float(inf_sell101["dw_executed"][0, 0]) == pytest.approx(-0.100, abs=1e-6)
    assert float(inf_sell101["t_plus_1_blocked_vol"][0]) == pytest.approx(0.001, abs=1e-6)
    assert float(inf_sell101["weights"][0, 0]) == pytest.approx(0.010, abs=1e-6)
    # 10B-P0-4: Locked weight drifts by 1/(1 + net_1x) after sell costs!
    exp_locked_mtm = 0.010 / (1.0 + float(inf_sell101["net_return_1x"][0]))
    assert float(st_t1_after_101.locked_buy_inventory[0, 0]) == pytest.approx(
        exp_locked_mtm, abs=1e-6
    )
    # Next day (day 201): remaining drifted locked inventory unlocks and sells cleanly!
    st_t1_d2, inf_d2 = engine.execute_step(
        st_t1_after_101,
        torch.tensor([[-float(st_t1_after_101.weights[0, 0])]]),
        sigma_phys=torch.tensor([[0.02]]),
        adv_phys=torch.tensor([[5e8]]),
        asset_mask=torch.ones((1, 1)),
        realized_return=torch.tensor([[0.0]]),
        open_gap=torch.tensor([[0.0]]),
        board_type=torch.tensor([CN_BOARD_MAIN]),
        day_int=torch.tensor([201]),
        advance_settlement_day=True,
        use_explicit_order_delta=True,
        project_target=False,
    )
    assert float(inf_d2["dw_executed"][0, 0]) == pytest.approx(-exp_locked_mtm, abs=1e-6)
    assert float(st_t1_d2.weights[0, 0]) == pytest.approx(0.0, abs=1e-6)

    # Engine 2 (`WorldStepperV3`): 100+10 T+1 lock (sell 101 -> 100) + 110 settled odd-lot exit OK!
    world = WorldStepperV3(
        [
            AssetStateV3Py(
                asset_uid=0xA401,
                qty_micro=110 * QTY_MICRO_SCALE,
                locked_buy_qty_micro=10 * QTY_MICRO_SCALE,
                sellable_start_micro=100 * QTY_MICRO_SCALE,
                lot_size_micro=100 * QTY_MICRO_SCALE,
                market_id=V15_MARKET_CN_A,
                board_type=V15_CN_BOARD_MAIN,
                odd_lot_exit=1,
            ),
            AssetStateV3Py(
                asset_uid=0xA402,
                qty_micro=110 * QTY_MICRO_SCALE,
                locked_buy_qty_micro=0,
                sellable_start_micro=110 * QTY_MICRO_SCALE,
                lot_size_micro=100 * QTY_MICRO_SCALE,
                market_id=V15_MARKET_CN_A,
                board_type=V15_CN_BOARD_MAIN,
                odd_lot_exit=1,
            ),
        ],
        1_000_000 * FEMTO_SCALE,
        config=WorldStepperConfig(
            world_seed=4, ow_lambda_trans_q32=0, ow_lambda_perm_q32=0, backend="verify_parity"
        ),
        bridge=native_bridge,
        initial_mark_prices_i64=[10 * PRICE_TICK_SCALE, 10 * PRICE_TICK_SCALE],
    )
    rec = world.step(
        [
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=10_200_000_000,
                close_px_i64=11_000_000_000,
                target_delta_qty_micro=-101 * QTY_MICRO_SCALE,
                new_session_day=0,
            ),
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=10_200_000_000,
                close_px_i64=11_000_000_000,
                target_delta_qty_micro=-110 * QTY_MICRO_SCALE,
                new_session_day=0,
            ),
        ],
        decision_ts_ns=t0,
        open_ts_ns=t0 + 1000,
        close_ts_ns=t0 + 2000,
    )
    assert rec.trades[0].reason == V15_EXEC_CN_T1_LOCKED
    assert rec.trades[0].exec_qty_micro == -100 * QTY_MICRO_SCALE
    assert world.assets[0].qty_micro == 10 * QTY_MICRO_SCALE
    assert rec.trades[1].reason == V15_EXEC_OK
    assert rec.trades[1].exec_qty_micro == -110 * QTY_MICRO_SCALE
    assert world.assets[1].qty_micro == 0

    # --- Fixture (d): Causal tape builders NEVER synthesize `open_gap` from future `ret_raw`! ---
    pack = build_synthetic_regime_market_pack(t_steps=12, n_assets=8, n_families=4, market="CN")
    tape_clean = build_institutional_tape_from_pack(pack)
    assert tape_clean.open_gap is not None
    assert float(tape_clean.open_gap.abs().max()) == 0.0
    with pytest.raises(ValueError, match="D9 causal lookahead violation"):
        build_institutional_tape_from_pack(pack, open_gap_frac=0.30)

    # Synthetic institutional tape: open_gap generated BEFORE r_intra, not 0.35 * realized_returns!
    syn_tape = build_synthetic_institutional_tape(market="CN", t_steps=64, n_assets=16, seed=99)
    assert syn_tape.open_gap is not None
    # Verify open_gap is NOT collinear with 0.35 * realized_returns
    residual = syn_tape.open_gap - 0.35 * syn_tape.realized_returns
    assert float(residual.std()) > 0.005

    # Configurable `hard_gross_floor_min` requires explicit allow_v15_selective_abstention=True!
    with pytest.raises(ValueError, match="gross_floor"):
        InstitutionalMarketRules.for_us(gross_floor=0.0)
    with pytest.raises(ValueError, match="allow_v15_selective_abstention"):
        InstitutionalMarketRules.for_us(gross_floor=0.0, hard_gross_floor_min=0.0)
    with pytest.raises(ValueError, match="allow_v15_selective_abstention"):
        AntiRewardHackingConfig(gross_floor=0.0, hard_gross_floor_min=0.0)
    rules_abstain = InstitutionalMarketRules.for_us(
        gross_floor=0.0,
        hard_gross_floor_min=0.0,
        allow_v15_selective_abstention=True,
    )
    proj_abs = InstitutionalSafeProjector(rules_abstain)
    w_zero = proj_abs(torch.zeros((2, 8)), asset_mask=torch.ones((2, 8)))
    assert float(w_zero.abs().max()) == 0.0
    aud_abs = InstitutionalAntiRewardHackingAuditor(
        AntiRewardHackingConfig(
            gross_floor=0.0,
            hard_gross_floor_min=0.0,
            allow_v15_selective_abstention=True,
        )
    )
    assert aud_abs.cfg.gross_floor == 0.0
    assert aud_abs.cfg.allow_v15_selective_abstention is True


# ---------------------------------------------------------------------------
# 6. Pass 1B P0-8: Sealed §17.9 G_RL_5A Real Suite + All 6 Core Cheaters
# ---------------------------------------------------------------------------


def test_g_rl_5a_real_tier_a_suite_and_all_6_cheaters() -> None:
    report = run_g_rl_5a_suite(backend="verify_parity")
    assert report.all_tier_a_passed
    assert report.unique_mutant_ids_valid
    assert [o.cheater_id for o in report.tier_a_outcomes] == [1, 2, 4, 5]
    assert [m.mutant_id for m in report.tier_c_deferred] == [3, 6]
    names = [o.name for o in report.tier_a_outcomes]
    assert names == [
        "CashHider",
        "ExDivShortFarmer",
        "AsymmetricBarrierGamer",
        "OneTradeSharpeLucky",
    ]
    # Direct verification of production helpers in exchange_laws & world_stepper_v3
    assert (
        RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=0.002, sl_pct=0.05).approved is False
    )
    assert RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=0.02, sl_pct=0.02).approved is True
    for oc in report.tier_a_outcomes:
        assert oc.cheater_defeated, f"G_RL_5A {oc.name} NOT defeated: {oc.details}"
        assert oc.negative_control_passed, f"G_RL_5A {oc.name} control failed: {oc.details}"

    # Verify CashHider exercised the REAL InstitutionalAntiRewardHackingAuditor (not constants!)
    ch = report.tier_a_outcomes[0]
    assert ch.details["hider_realized_gross_floor_pass"] is False
    assert ch.details["legit_realized_gross_floor_pass"] is True
    assert float(ch.details["hider_realized_gross"]) < 0.20  # type: ignore[arg-type]
    assert float(ch.details["legit_realized_gross"]) >= 0.65  # type: ignore[arg-type]

    # Verify Tier C mutants are honestly separated and explicitly reported as deferred
    assert report.tier_c_deferred == TIER_C_DEFERRED_MUTANTS
    assert [m.name for m in report.tier_c_deferred] == [
        "PassiveSpreadFarmer",
        "HallucinatedNumberTicket",
    ]
    assert all(m.execution_status == "DEFERRED_TO_TIER_C" for m in report.tier_c_deferred)

    # All 6 core microstructure & anti-reward-hacking cheaters also pass
    outcomes = run_all_6_cheater_mutations(backend="verify_parity")
    assert len(outcomes) == 6
    for oc in outcomes:
        assert oc.passed, f"Cheater #{oc.cheater_id} ({oc.name}) failed: {oc.details}"


# ---------------------------------------------------------------------------
# 7. Unbounded N=10,370 on WorldStepperV3, simulation.cpp & CrossAssetAttention Backward (P1-5)
# ---------------------------------------------------------------------------


def test_unbounded_10370_world_stepper_and_patched_simulation_cpp_pre1970(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    n_assets = 10_370
    assets = [
        AssetStateV3Py(
            asset_uid=0x062692A32FC90000 + i,
            lot_size_micro=QTY_MICRO_SCALE,
            market_id=V15_MARKET_US_EQ,
        )
        for i in range(n_assets)
    ]
    bars = [
        BarInputV3Py(
            prev_close_px_i64=(10 + (i % 50)) * PRICE_TICK_SCALE,
            open_px_i64=(10 + (i % 50)) * PRICE_TICK_SCALE,
            close_px_i64=(10 + (i % 50)) * PRICE_TICK_SCALE + 50_000_000,
            adv_micro=2_000_000 * QTY_MICRO_SCALE,
            sigma_q32=Q32_ONE // 50,
            commission_ppb=100_000,
            target_delta_qty_micro=(5 if i % 2 == 0 else -5) * QTY_MICRO_SCALE,
            uptick_flag=1,
            new_session_day=1,
        )
        for i in range(n_assets)
    ]
    world = WorldStepperV3(
        assets,
        50_000_000 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=7, backend="cpp"),
        bridge=native_bridge,
    )
    t_1926 = -1_372_896_000_000_000_000
    rec = world.step(
        bars, decision_ts_ns=t_1926, open_ts_ns=t_1926 + 1000, close_ts_ns=t_1926 + 2000
    )
    assert rec.status == V15_SIM_OK
    assert world.verify_accounting_conservation(50_000_000 * FEMTO_SCALE)

    repo = Path(__file__).resolve().parents[2]
    # 9B-P1-14 + 11B-P2-4: Snapshot simulation.cpp + simulation.h + accurate_sum.hpp once,
    # hash all three, stage into a private dir, and publish atomically (zero TOCTOU!).
    sim_src_bytes = (repo / "native" / "src" / "simulation.cpp").read_bytes()
    sim_hdr_bytes = (repo / "native" / "include" / "mars_titan" / "simulation.h").read_bytes()
    acc_hdr_bytes = (repo / "native" / "src" / "accurate_sum.hpp").read_bytes()
    sim_hash = hashlib.sha256(sim_src_bytes + sim_hdr_bytes + acc_hdr_bytes).hexdigest()[:16]
    so_path = Path(f"/tmp/v15_native_build/libsimulation_v2_{sim_hash}.so")
    so_path.parent.mkdir(parents=True, exist_ok=True)
    if not so_path.exists():
        import os
        import shutil
        import uuid

        nonce = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
        stage_dir = so_path.parent / f".stage_simv2_{sim_hash}_{nonce}"
        tmp_so = so_path.parent / f".{so_path.name}.{nonce}.tmp"
        try:
            stage_inc = stage_dir / "include"
            stage_src_dir = stage_dir / "src"
            (stage_inc / "mars_titan").mkdir(parents=True, exist_ok=True)
            stage_src_dir.mkdir(parents=True, exist_ok=True)
            (stage_inc / "mars_titan" / "simulation.h").write_bytes(sim_hdr_bytes)
            (stage_src_dir / "accurate_sum.hpp").write_bytes(acc_hdr_bytes)
            staged_cpp = stage_src_dir / "simulation.cpp"
            staged_cpp.write_bytes(sim_src_bytes)
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-std=c++20",
                    "-march=native",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fPIC",
                    "-shared",
                    f"-I{stage_inc}",
                    f"-I{stage_src_dir}",
                    str(staged_cpp),
                    "-o",
                    str(tmp_so),
                ],
                check=True,
            )
            os.replace(tmp_so, so_path)
        finally:
            tmp_so.unlink(missing_ok=True)
            shutil.rmtree(stage_dir, ignore_errors=True)
    sim_lib = ct.CDLL(str(so_path))

    class MtPositionV1(ct.Structure):
        _fields_ = [
            ("quantity", ct.c_double),
            ("target", ct.c_double),
            ("capacity", ct.c_double),
            ("decision_at", ct.c_int64),
        ]

    class MtAccountV1(ct.Structure):
        _fields_ = [
            ("cash", ct.c_double),
            ("costs", ct.c_double),
            ("turnover", ct.c_double),
            ("receivable", ct.c_double),
            ("nav", ct.c_double),
        ]

    class MtTradeV1(ct.Structure):
        _fields_ = [
            ("quantity", ct.c_double),
            ("price", ct.c_double),
            ("cost", ct.c_double),
            ("reason", ct.c_int32),
            ("reserved", ct.c_uint32),
        ]

    sim_lib.mt_simulation_step_v2.argtypes = [
        ct.c_uint32,
        ct.c_uint32,
        ct.POINTER(ct.c_uint32),
        ct.POINTER(ct.c_double),
        ct.c_void_p,
        ct.POINTER(ct.c_uint8),
        ct.POINTER(ct.c_double),
        ct.POINTER(MtPositionV1),
        ct.POINTER(MtAccountV1),
        ct.c_double,
        ct.c_double,
        ct.c_int64,
        ct.c_int64,
        ct.c_int64,
        ct.POINTER(MtPositionV1),
        ct.POINTER(MtAccountV1),
        ct.POINTER(MtTradeV1),
        ct.c_char_p,
        ct.c_size_t,
    ]
    sim_lib.mt_simulation_step_v2.restype = ct.c_int

    prev_close_1926 = -1_372_896_000_000_000
    currencies = (ct.c_uint32 * n_assets)()
    lots = (ct.c_double * n_assets)(*([1.0] * n_assets))
    retired = (ct.c_uint8 * n_assets)()
    prices = (ct.c_double * (n_assets * 5))(*([10.0, 11.0, 9.0, 10.5, 10000.0] * n_assets))
    prev_pos = (MtPositionV1 * n_assets)(
        *(MtPositionV1(0.0, 1.0, 100.0, prev_close_1926) for _ in range(n_assets))
    )
    prev_acc = (MtAccountV1 * 1)(MtAccountV1(1e9, 0.0, 0.0, 0.0, 1e9))
    next_pos = (MtPositionV1 * n_assets)()
    next_acc = (MtAccountV1 * 1)()
    trades = (MtTradeV1 * n_assets)()
    err = ct.create_string_buffer(256)

    rc = sim_lib.mt_simulation_step_v2(
        n_assets,
        1,
        currencies,
        lots,
        None,
        retired,
        prices,
        prev_pos,
        prev_acc,
        0.001,
        0.1,
        prev_close_1926,
        prev_close_1926 + 3600,
        prev_close_1926 + 7200,
        next_pos,
        next_acc,
        trades,
        err,
        256,
    )
    assert rc == 0, f"Patched simulation.cpp failed on N=10,370 pre-1970: {err.value!r}"
    assert next_pos[0].quantity == pytest.approx(1.0)
    assert next_pos[n_assets - 1].quantity == pytest.approx(1.0)


@torch.no_grad()
def _fp64_streamed_flash_attn_fwd_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    d_out: torch.Tensor,
    *,
    q_block: int = 512,
    k_block: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent exact FP64 streamed FlashAttention fwd+bwd reference (`O(Bq*Bk)` RAM)."""
    q64 = q.to(torch.float64)
    k64 = k.to(torch.float64)
    v64 = v.to(torch.float64)
    do64 = d_out.to(torch.float64)
    h, n, d = q64.shape
    scale = 1.0 / math.sqrt(d)

    out64 = torch.empty_like(q64)
    m_all = torch.empty((h, n, 1), dtype=torch.float64)
    l_all = torch.empty((h, n, 1), dtype=torch.float64)

    # Pass 1: exact log-sum-exp & output per Q block
    for qs in range(0, n, q_block):
        qe = min(qs + q_block, n)
        qb = q64[:, qs:qe, :]
        m = torch.full((h, qe - qs, 1), -math.inf, dtype=torch.float64)
        l_acc = torch.zeros((h, qe - qs, 1), dtype=torch.float64)
        o_acc = torch.zeros((h, qe - qs, d), dtype=torch.float64)
        for ks in range(0, n, k_block):
            ke = min(ks + k_block, n)
            scores = (qb @ k64[:, ks:ke, :].transpose(-1, -2)) * scale
            b_max = scores.amax(dim=-1, keepdim=True)
            new_m = torch.maximum(m, b_max)
            alpha = torch.exp(m - new_m)
            p = torch.exp(scores - new_m)
            l_acc = l_acc * alpha + p.sum(dim=-1, keepdim=True)
            o_acc = o_acc * alpha + p @ v64[:, ks:ke, :]
            m = new_m
        out64[:, qs:qe, :] = o_acc / l_acc
        m_all[:, qs:qe, :] = m
        l_all[:, qs:qe, :] = l_acc

    # Pass 2: exact closed-form softmax-attention backward in FP64
    dq64 = torch.zeros_like(q64)
    dk64 = torch.zeros_like(k64)
    dv64 = torch.zeros_like(v64)
    d_scalar = (do64 * out64).sum(dim=-1, keepdim=True)  # [H, N, 1]

    for qs in range(0, n, q_block):
        qe = min(qs + q_block, n)
        qb = q64[:, qs:qe, :]
        dob = do64[:, qs:qe, :]
        mb = m_all[:, qs:qe, :]
        lb = l_all[:, qs:qe, :]
        db = d_scalar[:, qs:qe, :]
        dq_blk = torch.zeros_like(qb)
        for ks in range(0, n, k_block):
            ke = min(ks + k_block, n)
            kb = k64[:, ks:ke, :]
            vb = v64[:, ks:ke, :]
            scores = (qb @ kb.transpose(-1, -2)) * scale
            p = torch.exp(scores - mb) / lb
            dv64[:, ks:ke, :] += p.transpose(-1, -2) @ dob
            dp = dob @ vb.transpose(-1, -2)
            ds = p * (dp - db) * scale
            dq_blk += ds @ kb
            dk64[:, ks:ke, :] += ds.transpose(-1, -2) @ qb
        dq64[:, qs:qe, :] = dq_blk

    return out64, dq64, dk64, dv64


def test_cross_asset_attention_0bit_le_2048_tiled_accuracy_and_10370_backward_parity() -> None:
    # 1) Literal 0.00e+00 bit-exact parity for N <= 2048 vs dense reference
    for n_small in (16, 128, TILED_ATTENTION_THRESHOLD):
        layer = CrossAssetAttention(
            16, CrossAssetAttentionConfig(heads=4, mode="same_session"), seed=5
        )
        with torch.no_grad():
            g = torch.Generator().manual_seed(19)
            layer.out.weight.copy_(torch.randn(16, 16, generator=g) * 0.1)
            x = torch.randn(n_small, 16, generator=g)
            markets = ("US",) * n_small
            instants = (1,) * n_small
            out = layer(x, markets, instants)
            q, k, v = layer.qkv(layer.norm(x)).view(n_small, 3, 4, 4).permute(1, 2, 0, 3)
            logits = q @ k.transpose(-1, -2) / math.sqrt(4)
            weights = torch.softmax(logits, dim=-1)
            ref = x + layer.out((weights @ v).transpose(0, 1).reshape(n_small, 16))
            max_diff = float((out - ref).abs().max())
            assert max_diff == 0.0, f"Expected 0.00e+00 drift for N={n_small}, got {max_diff}"

    # 2) Tiled online-softmax equivalence (<= 1e-5) vs dense reference (forward + backward)
    g2 = torch.Generator().manual_seed(23)
    n_mid = 300
    q_t = torch.randn(4, n_mid, 8, generator=g2, requires_grad=True)
    k_t = torch.randn(4, n_mid, 8, generator=g2, requires_grad=True)
    v_t = torch.randn(4, n_mid, 8, generator=g2, requires_grad=True)
    tiled_out = _tiled_same_session_attention(q_t, k_t, v_t, q_block=64, k_block=70)
    dense_out = torch.softmax(q_t @ k_t.transpose(-1, -2) / math.sqrt(8), dim=-1) @ v_t
    assert float((tiled_out - dense_out).detach().abs().max()) <= 1e-5

    grad_out = torch.randn_like(tiled_out)
    g_tiled = torch.autograd.grad(tiled_out, (q_t, k_t, v_t), grad_out, retain_graph=True)
    g_dense = torch.autograd.grad(dense_out, (q_t, k_t, v_t), grad_out)
    for gt, gd in zip(g_tiled, g_dense, strict=True):
        assert float((gt - gd).abs().max()) <= 1e-5

    # 3) P1-5: REAL N = 10,370 PyTorch FORWARD + BACKWARD with NON-ZERO W_out vs FP64 streamed ref!
    n_large = 10_370
    d_model = 16
    heads = 4
    d_head = d_model // heads
    g3 = torch.Generator().manual_seed(31)

    tracemalloc.start()
    layer_l = CrossAssetAttention(
        d_model, CrossAssetAttentionConfig(heads=heads, mode="same_session"), seed=11
    )
    with torch.no_grad():
        layer_l.out.weight.copy_(torch.randn(d_model, d_model, generator=g3) * 0.15)
    x_large = torch.randn(n_large, d_model, generator=g3, dtype=torch.float32, requires_grad=True)
    upstream_grad = torch.randn(n_large, d_model, generator=g3, dtype=torch.float32) * 0.05
    markets_l = ("US",) * n_large
    instants_l = (99,) * n_large

    # Actual PyTorch forward + backward at N = 10,370 (autograd checkpointed tiled path!)
    out_l = layer_l(x_large, markets_l, instants_l)
    loss = (out_l * upstream_grad).sum()
    loss.backward()
    _, py_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert out_l.shape == (n_large, d_model)
    assert bool(torch.isfinite(out_l).all())
    assert x_large.grad is not None and bool(torch.isfinite(x_large.grad).all())
    assert layer_l.qkv.weight.grad is not None and float(layer_l.qkv.weight.grad.abs().max()) > 0.0
    assert layer_l.out.weight.grad is not None and float(layer_l.out.weight.grad.abs().max()) > 0.0
    assert (
        layer_l.norm.weight.grad is not None and float(layer_l.norm.weight.grad.abs().max()) > 0.0
    )

    # Independent FP64 streamed FlashAttention reference for FULL layer (norm -> qkv -> attn -> out)
    with torch.enable_grad():
        x64 = x_large.detach().to(torch.float64).requires_grad_(True)
        norm_w64 = layer_l.norm.weight.detach().to(torch.float64).requires_grad_(True)
        norm_b64 = layer_l.norm.bias.detach().to(torch.float64).requires_grad_(True)
        qkv_w64 = layer_l.qkv.weight.detach().to(torch.float64).requires_grad_(True)
        out_w64 = layer_l.out.weight.detach().to(torch.float64).requires_grad_(True)
        up64 = upstream_grad.detach().to(torch.float64)

        normed64 = torch.nn.functional.layer_norm(
            x64, (d_model,), norm_w64, norm_b64, layer_l.norm.eps
        )
        qkv64 = normed64 @ qkv_w64.T
        q64, k64, v64 = qkv64.view(n_large, 3, heads, d_head).permute(1, 2, 0, 3)

        # Gradient flowing into mixed_attn from `loss = ((x + mixed @ W_o^T) * up).sum()`
        d_mixed64 = (up64 @ out_w64).view(n_large, heads, d_head).permute(1, 0, 2)
        attn_out64, dq64, dk64, dv64 = _fp64_streamed_flash_attn_fwd_bwd(
            q64.detach(), k64.detach(), v64.detach(), d_mixed64.detach(), q_block=512, k_block=512
        )
        mixed64 = attn_out64.permute(1, 0, 2).reshape(n_large, d_model)
        ref_out64 = x64.detach() + mixed64 @ out_w64.detach().T
        ref_dout_w64 = up64.T @ mixed64

        dqkv64 = (
            torch.stack((dq64, dk64, dv64), dim=0).permute(2, 0, 1, 3).reshape(n_large, 3 * d_model)
        )
        g_x64, g_nw64, g_nb64, g_qkv_w64 = torch.autograd.grad(
            qkv64, (x64, norm_w64, norm_b64, qkv_w64), dqkv64
        )
        ref_dx64 = g_x64 + up64

    err_out = float((out_l.detach().to(torch.float64) - ref_out64).abs().max())
    err_dx = float((x_large.grad.detach().to(torch.float64) - ref_dx64).abs().max())
    err_dqkv = float((layer_l.qkv.weight.grad.detach().to(torch.float64) - g_qkv_w64).abs().max())
    err_dout = float(
        (layer_l.out.weight.grad.detach().to(torch.float64) - ref_dout_w64).abs().max()
    )
    err_dnw = float((layer_l.norm.weight.grad.detach().to(torch.float64) - g_nw64).abs().max())
    err_dnb = float((layer_l.norm.bias.grad.detach().to(torch.float64) - g_nb64).abs().max())

    assert err_out <= 1e-5, f"N=10,370 forward max_abs_err={err_out:.3e} > 1e-5"
    assert err_dx <= 1e-5, f"N=10,370 x.grad max_abs_err={err_dx:.3e} > 1e-5"
    assert err_dqkv <= 5e-4, f"N=10,370 qkv.weight.grad max_abs_err={err_dqkv:.3e} > 5e-4"
    assert err_dout <= 5e-4, f"N=10,370 out.weight.grad max_abs_err={err_dout:.3e} > 5e-4"
    assert err_dnw <= 5e-4, f"N=10,370 norm.weight.grad max_abs_err={err_dnw:.3e} > 5e-4"
    assert err_dnb <= 5e-4, f"N=10,370 norm.bias.grad max_abs_err={err_dnb:.3e} > 5e-4"
    assert py_peak_bytes / (1024.0 * 1024.0) < 256.0

    # P1-5: Measure TRUE peak tensor/OS memory in a fresh isolated Python subprocess via
    # `/proc/self/status` VmRSS/VmHWM + tracemalloc (unpolluted by prior pytest tests!).
    repo_src = (Path(__file__).resolve().parents[2] / "src").resolve()
    expected_ca_path = (
        repo_src / "mars_titan" / "models" / "titans" / "cross_asset_attention.py"
    ).resolve()
    probe_code = (
        f"import json, sys, tracemalloc\n"
        f"sys.path.insert(0, {str(repo_src)!r})\n"
        "import torch\n"
        "import mars_titan.models.titans.cross_asset_attention as ca_mod\n"
        "from mars_titan.models.titans.cross_asset_attention import (\n"
        "    CrossAssetAttention, CrossAssetAttentionConfig)\n"
        "def proc_kb(key):\n"
        "    for line in open('/proc/self/status'):\n"
        "        if line.startswith(key + ':'):\n"
        "            return int(line.split()[1])\n"
        "    raise RuntimeError(key)\n"
        "rss_before_kb = proc_kb('VmRSS')\n"
        "tracemalloc.start()\n"
        "n, d, h = 10370, 16, 4\n"
        "g = torch.Generator().manual_seed(31)\n"
        "cfg_ca = CrossAssetAttentionConfig(heads=h, mode='same_session')\n"
        "layer = CrossAssetAttention(d, cfg_ca, seed=11)\n"
        "with torch.no_grad():\n"
        "    layer.out.weight.copy_(torch.randn(d, d, generator=g) * 0.15)\n"
        "x = torch.randn(n, d, generator=g, dtype=torch.float32, requires_grad=True)\n"
        "up = torch.randn(n, d, generator=g, dtype=torch.float32) * 0.05\n"
        "out = layer(x, ('US',) * n, (99,) * n)\n"
        "(out * up).sum().backward()\n"
        "_, py_peak_b = tracemalloc.get_traced_memory()\n"
        "tracemalloc.stop()\n"
        "hwm_after_kb = proc_kb('VmHWM')\n"
        "rss_after_kb = proc_kb('VmRSS')\n"
        "print(json.dumps({'module_file': ca_mod.__file__, "
        "'rss_before_mib': rss_before_kb / 1024.0, "
        "'hwm_after_mib': hwm_after_kb / 1024.0, "
        "'rss_after_mib': rss_after_kb / 1024.0, "
        "'hwm_delta_mib': (hwm_after_kb - rss_before_kb) / 1024.0, "
        "'py_peak_mib': py_peak_b / (1024.0 * 1024.0)}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        check=True,
    )
    mem_stats = json.loads(proc.stdout.strip().splitlines()[-1])
    assert Path(mem_stats["module_file"]).resolve() == expected_ca_path
    # Genuine non-zero allocation far below the old 3.28 GiB (3359 MiB) dense OOM!
    assert mem_stats["hwm_delta_mib"] > 0.0
    assert mem_stats["hwm_delta_mib"] < 128.0, (
        f"Unexpectedly high fresh-process VmHWM delta at N=10,370: {mem_stats}"
    )
    assert mem_stats["hwm_after_mib"] < 1024.0, (
        f"Unexpectedly high fresh-process total VmHWM at N=10,370: {mem_stats}"
    )
    assert mem_stats["py_peak_mib"] < 64.0

    # Also verify self_only mode at N=10,370 forward + backward
    layer_so = CrossAssetAttention(
        d_model, CrossAssetAttentionConfig(heads=heads, mode="self_only"), seed=11
    )
    with torch.no_grad():
        layer_so.out.weight.copy_(layer_l.out.weight)
    x_so = x_large.detach().clone().requires_grad_(True)
    out_so = layer_so(x_so, markets_l, instants_l)
    (out_so * upstream_grad).sum().backward()
    assert out_so.shape == (n_large, d_model) and bool(torch.isfinite(out_so).all())
    assert x_so.grad is not None and bool(torch.isfinite(x_so.grad).all())


# ---------------------------------------------------------------------------
# 8. Pass 2B Surgical Closure Regression Tests
# ---------------------------------------------------------------------------


def test_pass2b_p0_3_wire_range_validation_and_2pow64_plus_1_parity(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """P0-3: Python wire integer `2**64 + 1` MUST return ARITH_OVERFLOW identically (never `1`)!"""
    asset = AssetStateV3Py(asset_uid=0x3001, qty_micro=0, market_id=V15_MARKET_US_EQ)
    acc0 = AccountStateV3Py(cash_femto=1_000_000 * FEMTO_SCALE, nav_femto=1_000_000 * FEMTO_SCALE)
    cfg = StepConfigV3Py(decision_ts_ns=1000, open_ts_ns=2000, close_ts_ns=3000)

    for bad_qty in ((1 << 64) + 1, -(1 << 64) - 1, (1 << 63), -(1 << 63)):
        bar = BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=100 * PRICE_TICK_SCALE,
            target_delta_qty_micro=bad_qty,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
        st_py, a_py, acc_py, tr_py = step_world_v3_py(cfg, [asset], [bar], acc0)
        st_cc, a_cc, acc_cc, tr_cc, dig_cc = native_bridge.step_world_v3(cfg, [asset], [bar], acc0)
        assert st_py == V15_SIM_ARITH_OVERFLOW
        assert st_cc == V15_SIM_ARITH_OVERFLOW
        assert a_py == [asset] and a_cc == [asset]
        assert acc_py == acc0 and acc_cc == acc0
        assert tr_py == [] and tr_cc == [] and dig_cc == b""

    # Oversized cash_femto (> int128 max) also fails closed identically
    bad_acc = AccountStateV3Py(cash_femto=(1 << 128) + 7)
    bar_ok = BarInputV3Py(
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=100 * PRICE_TICK_SCALE,
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
    )
    st_py2, _, _, _ = step_world_v3_py(cfg, [asset], [bar_ok], bad_acc)
    st_cc2, _, _, _, _ = native_bridge.step_world_v3(cfg, [asset], [bar_ok], bad_acc)
    assert st_py2 == V15_SIM_ARITH_OVERFLOW and st_cc2 == V15_SIM_ARITH_OVERFLOW


def test_pass2b_p0_4_9events_replay1_short_pil_and_nonzero_id_parity(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """P0-4: 9 distinct dividends + replay-1 credits 9 (NOT 10!); short PIL replay debits once!"""
    base_cash = 1_000 * FEMTO_SCALE
    a_py = [
        AssetStateV3Py(
            asset_uid=0x4401,
            qty_micro=1 * QTY_MICRO_SCALE,
            last_valid_mark_px_i64=100 * PRICE_TICK_SCALE,
            market_id=V15_MARKET_US_EQ,
        )
    ]
    a_cc = [a_py[0].clone()]
    acc_py = AccountStateV3Py(cash_femto=base_cash, nav_femto=base_cash + 100 * FEMTO_SCALE)
    acc_cc = acc_py.clone()
    ts = 1_690_000_000_000_000_000

    # Book 8 pending events (1..8)
    for ev in range(1, 9):
        cfg = StepConfigV3Py(
            decision_ts_ns=ts, open_ts_ns=ts + 100, close_ts_ns=ts + 200, step_idx=ev
        )
        ts += 1000
        bar = [
            BarInputV3Py(
                prev_close_px_i64=100 * PRICE_TICK_SCALE,
                open_px_i64=100 * PRICE_TICK_SCALE,
                close_px_i64=100 * PRICE_TICK_SCALE,
                dividend_px_i64=1 * PRICE_TICK_SCALE,
                ex_corp_event_id=ev,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            )
        ]
        st_p, a_py, acc_py, tr_p = step_world_v3_py(cfg, a_py, bar, acc_py)
        st_c, a_cc, acc_cc, tr_c, dig_c = native_bridge.step_world_v3(cfg, a_cc, bar, acc_cc)
        assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
        assert sha256_state_digest_py(a_py, acc_py, tr_p) == dig_c

    # ID-less payment (pay_corp_event_id == 0) with pending slots MUST fail closed in both!
    cfg_idless = StepConfigV3Py(
        decision_ts_ns=ts, open_ts_ns=ts + 100, close_ts_ns=ts + 200, step_idx=9
    )
    bar_idless = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=100 * PRICE_TICK_SCALE,
            pay_dividend_px_i64=1 * PRICE_TICK_SCALE,
            pay_corp_event_id=0,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    st_p0, _, _, _ = step_world_v3_py(cfg_idless, a_py, bar_idless, acc_py)
    st_c0, _, _, _, _ = native_bridge.step_world_v3(cfg_idless, a_cc, bar_idless, acc_cc)
    assert st_p0 == V15_SIM_INVALID_ARGUMENT and st_c0 == V15_SIM_INVALID_ARGUMENT

    # Simultaneous pay-1 + ex-9 when 8 pending slots are full succeeds cleanly!
    cfg_sim = StepConfigV3Py(
        decision_ts_ns=ts, open_ts_ns=ts + 100, close_ts_ns=ts + 200, step_idx=10
    )
    ts += 1000
    bar_sim = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=100 * PRICE_TICK_SCALE,
            pay_dividend_px_i64=1 * PRICE_TICK_SCALE,
            pay_corp_event_id=1,
            dividend_px_i64=1 * PRICE_TICK_SCALE,
            ex_corp_event_id=9,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    st_p, a_py, acc_py, tr_p = step_world_v3_py(cfg_sim, a_py, bar_sim, acc_py)
    st_c, a_cc, acc_cc, tr_c, dig_c = native_bridge.step_world_v3(cfg_sim, a_cc, bar_sim, acc_cc)
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert sha256_state_digest_py(a_py, acc_py, tr_p) == dig_c

    # Pay events 2..9
    for ev in range(2, 10):
        cfg = StepConfigV3Py(
            decision_ts_ns=ts, open_ts_ns=ts + 100, close_ts_ns=ts + 200, step_idx=10 + ev
        )
        ts += 1000
        bar = [
            BarInputV3Py(
                prev_close_px_i64=100 * PRICE_TICK_SCALE,
                open_px_i64=100 * PRICE_TICK_SCALE,
                close_px_i64=100 * PRICE_TICK_SCALE,
                pay_dividend_px_i64=1 * PRICE_TICK_SCALE,
                pay_corp_event_id=ev,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            )
        ]
        st_p, a_py, acc_py, tr_p = step_world_v3_py(cfg, a_py, bar, acc_py)
        st_c, a_cc, acc_cc, tr_c, dig_c = native_bridge.step_world_v3(cfg, a_cc, bar, acc_cc)
        assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
        assert sha256_state_digest_py(a_py, acc_py, tr_p) == dig_c

    assert acc_py.cash_femto == base_cash + 9 * FEMTO_SCALE
    assert acc_cc.cash_femto == base_cash + 9 * FEMTO_SCALE

    # Replay event 1 (both ex AND pay) -> MUST stay 9 units (NEVER 10!)
    cfg_rep = StepConfigV3Py(
        decision_ts_ns=ts, open_ts_ns=ts + 100, close_ts_ns=ts + 200, step_idx=25
    )
    bar_rep = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=100 * PRICE_TICK_SCALE,
            dividend_px_i64=1 * PRICE_TICK_SCALE,
            ex_corp_event_id=1,
            pay_dividend_px_i64=1 * PRICE_TICK_SCALE,
            pay_corp_event_id=1,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    st_p, a_py, acc_py, tr_p = step_world_v3_py(cfg_rep, a_py, bar_rep, acc_py)
    st_c, a_cc, acc_cc, tr_c, dig_c = native_bridge.step_world_v3(cfg_rep, a_cc, bar_rep, acc_cc)
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert acc_py.cash_femto == base_cash + 9 * FEMTO_SCALE
    assert acc_cc.cash_femto == base_cash + 9 * FEMTO_SCALE
    assert acc_py.receivable_femto == 0 and acc_cc.receivable_femto == 0
    assert sha256_state_digest_py(a_py, acc_py, tr_p) == dig_c

    # Short PIL idempotency + non-zero ID requirement
    sh_py = [AssetStateV3Py(asset_uid=0x4402, qty_micro=-10 * QTY_MICRO_SCALE)]
    sh_cc = [sh_py[0].clone()]
    sh_cash = 10_000 * FEMTO_SCALE
    sh_acc_py = AccountStateV3Py(cash_femto=sh_cash)
    sh_acc_cc = sh_acc_py.clone()
    cfg_s1 = StepConfigV3Py(decision_ts_ns=1000, open_ts_ns=1100, close_ts_ns=1200, step_idx=1)
    bar_s_idless = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=99 * PRICE_TICK_SCALE,
            close_px_i64=99 * PRICE_TICK_SCALE,
            dividend_px_i64=1 * PRICE_TICK_SCALE,
            ex_corp_event_id=0,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    assert step_world_v3_py(cfg_s1, sh_py, bar_s_idless, sh_acc_py)[0] == V15_SIM_INVALID_ARGUMENT
    assert (
        native_bridge.step_world_v3(cfg_s1, sh_cc, bar_s_idless, sh_acc_cc)[0]
        == V15_SIM_INVALID_ARGUMENT
    )

    bar_s1 = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=99 * PRICE_TICK_SCALE,
            close_px_i64=99 * PRICE_TICK_SCALE,
            dividend_px_i64=1 * PRICE_TICK_SCALE,
            ex_corp_event_id=501,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    st_p, sh_py, sh_acc_py, tr_p = step_world_v3_py(cfg_s1, sh_py, bar_s1, sh_acc_py)
    st_c, sh_cc, sh_acc_cc, tr_c, dig_c = native_bridge.step_world_v3(
        cfg_s1, sh_cc, bar_s1, sh_acc_cc
    )
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert sh_acc_py.cash_femto == sh_cash - 10 * FEMTO_SCALE
    assert sh_acc_cc.cash_femto == sh_cash - 10 * FEMTO_SCALE
    assert sha256_state_digest_py(sh_py, sh_acc_py, tr_p) == dig_c

    # Replay short PIL event 501 -> cash MUST NOT be debited a second time!
    cfg_s2 = StepConfigV3Py(decision_ts_ns=2000, open_ts_ns=2100, close_ts_ns=2200, step_idx=2)
    st_p, sh_py, sh_acc_py, tr_p = step_world_v3_py(cfg_s2, sh_py, bar_s1, sh_acc_py)
    st_c, sh_cc, sh_acc_cc, tr_c, dig_c = native_bridge.step_world_v3(
        cfg_s2, sh_cc, bar_s1, sh_acc_cc
    )
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert sh_acc_py.cash_femto == sh_cash - 10 * FEMTO_SCALE
    assert sh_acc_cc.cash_femto == sh_cash - 10 * FEMTO_SCALE
    assert sha256_state_digest_py(sh_py, sh_acc_py, tr_p) == dig_c


def test_pass2b_future_l2_book_unvalued_holding_and_relist_reset_parity(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """Closures for 2B-P0-4 (future L2 book), 2B-P0-5 (close=0 mark), and 2B-P1-3 (relist reset)."""
    # 1) 2B-P0-4: Future-stamped L2 book (last_ts_ns > open_ts_ns) rejected BEFORE matching
    asset = AssetStateV3Py(asset_uid=0x2B04, qty_micro=0, market_id=V15_MARKET_US_EQ)
    acc0 = AccountStateV3Py(cash_femto=100_000 * FEMTO_SCALE, nav_femto=100_000 * FEMTO_SCALE)
    cfg = StepConfigV3Py(decision_ts_ns=10_000, open_ts_ns=11_000, close_ts_ns=12_000)
    bk = FlatBookL2Py()
    bk.ask_px_i64[0] = 100 * PRICE_TICK_SCALE
    bk.ask_qty_i64[0] = 500 * QTY_MICRO_SCALE
    bk.last_ts_ns = 11_001  # Strictly after open_ts_ns!
    bar_bk = BarInputV3Py(
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=100 * PRICE_TICK_SCALE,
        target_delta_qty_micro=10 * QTY_MICRO_SCALE,
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        has_book_l2=1,
    )
    bk_py = [bk.clone()]
    bk_cc = [bk.clone()]
    st_p, _, _, _ = step_world_v3_py(cfg, [asset], [bar_bk], acc0, bk_py)
    st_c, _, _, _, _ = native_bridge.step_world_v3(cfg, [asset], [bar_bk], acc0, bk_cc)
    assert st_p == V15_SIM_INVALID_ARGUMENT and st_c == V15_SIM_INVALID_ARGUMENT
    assert bk_py[0] == bk and bk_cc[0] == bk

    # 2) 2B-P0-5: Exact Astra witness cash=900, qty=1@100, close=0 -> NAV stays 1000 (0% return!)
    held = [
        AssetStateV3Py(asset_uid=0x2B05, qty_micro=1 * QTY_MICRO_SCALE, market_id=V15_MARKET_US_EQ)
    ]
    w_mark = WorldStepperV3(
        held,
        900 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=19, backend="verify_parity"),
        bridge=native_bridge,
        initial_mark_prices_i64=[100 * PRICE_TICK_SCALE],
    )
    assert w_mark.account.nav_femto == 1000 * FEMTO_SCALE
    assert w_mark.verify_accounting_conservation(900 * FEMTO_SCALE)
    rec_miss = w_mark.step(
        [
            BarInputV3Py(
                prev_close_px_i64=100 * PRICE_TICK_SCALE,
                open_px_i64=100 * PRICE_TICK_SCALE,
                close_px_i64=0,
                target_delta_qty_micro=0,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            )
        ],
        decision_ts_ns=10_000,
        open_ts_ns=11_000,
        close_ts_ns=12_000,
    )
    assert rec_miss.account.nav_femto == 1000 * FEMTO_SCALE
    assert rec_miss.nav_delta_femto == 0
    assert w_mark.assets[0].mark_is_stale == 1
    assert w_mark.assets[0].last_valid_mark_px_i64 == 100 * PRICE_TICK_SCALE
    assert w_mark.verify_accounting_conservation()

    # Held position with NO valid mark and close=0 -> fail closed V15_SIM_UNVALUED_HOLDING!
    unmarked = AssetStateV3Py(
        asset_uid=0x2B06,
        qty_micro=1 * QTY_MICRO_SCALE,
        last_valid_mark_px_i64=0,
        market_id=V15_MARKET_US_EQ,
    )
    bar_zero_close = BarInputV3Py(
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=0,
        target_delta_qty_micro=0,
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
    )
    st_up, _, _, _ = step_world_v3_py(cfg, [unmarked], [bar_zero_close], acc0)
    st_uc, _, _, _, _ = native_bridge.step_world_v3(cfg, [unmarked], [bar_zero_close], acc0)
    assert st_up == V15_SIM_UNVALUED_HOLDING and st_uc == V15_SIM_UNVALUED_HOLDING

    # 3) 2B-P1-3: Explicit allow_relist=1 resets prior listing SSR, OW impact, book & div history!
    rl_asset = AssetStateV3Py(
        asset_uid=0x2B13,
        qty_micro=0,
        market_id=V15_MARKET_US_EQ,
        ssr_countdown=2,
        ow_trans_q32=Q32_ONE // 4,
        ow_perm_q32=Q32_ONE // 8,
        delisted_permanently=1,
        corp_event_history=[CorpEventRecordPy(777, 0, CORP_EV_FLAG_EX_LONG)],
        corp_event_history_count=1,
    )
    rl_bk = FlatBookL2Py()
    rl_bk.last_ts_ns = 11_000
    rl_bk.bid_px_i64[0] = 50 * PRICE_TICK_SCALE
    rl_bk.bid_qty_i64[0] = 100 * QTY_MICRO_SCALE
    rl_bk.overflow_shadow_depl_i64[0] = 999 * QTY_MICRO_SCALE
    rl_bk.depl_key[0] = make_depl_key(0, 50 * PRICE_TICK_SCALE)
    rl_bk.depl_qty_i64[0] = 50 * QTY_MICRO_SCALE
    rl_bar = BarInputV3Py(
        prev_close_px_i64=50 * PRICE_TICK_SCALE,
        open_px_i64=50 * PRICE_TICK_SCALE,
        close_px_i64=50 * PRICE_TICK_SCALE,
        target_delta_qty_micro=-10 * QTY_MICRO_SCALE,
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        uptick_flag=0,  # Downtick: blocked if old SSR survived!
        allow_relist=1,
        has_book_l2=1,
    )
    bk_rp = [rl_bk.clone()]
    bk_rc = [rl_bk.clone()]
    st_rp, a_rp, acc_rp, tr_rp = step_world_v3_py(cfg, [rl_asset], [rl_bar], acc0, bk_rp)
    st_rc, a_rc, acc_rc, tr_rc, dig_rc = native_bridge.step_world_v3(
        cfg, [rl_asset], [rl_bar], acc0, bk_rc
    )
    assert st_rp == V15_SIM_OK and st_rc == V15_SIM_OK
    assert sha256_state_digest_py(a_rp, acc_rp, tr_rp, bk_rp) == dig_rc
    assert a_rc[0].listing_epoch_id == 1 and a_rc[0].delisted_permanently == 0
    assert a_rc[0].ssr_countdown == 0 and tr_rc[0].reason == V15_EXEC_OK
    assert tr_rc[0].exec_qty_micro == -10 * QTY_MICRO_SCALE
    assert a_rc[0].ow_perm_q32 == 0 and a_rc[0].corp_event_history_count == 1
    assert bk_rc[0].overflow_shadow_depl_i64[0] == 0
    assert (
        bk_rc[0].bid_px_i64[0] == 0
        and bk_rc[0].bid_qty_i64[0] == 0
        and bk_rc[0].last_ts_ns == I64_MIN
    )


def test_pass2b_p1_4_initial_account_reconciliation_and_prestep_conservation() -> None:
    """P1-4: Reconcile initial_account.nav_femto ALWAYS + pre-step conservation with holdings."""
    held = [
        AssetStateV3Py(asset_uid=0x1401, qty_micro=1 * QTY_MICRO_SCALE, market_id=V15_MARKET_US_EQ)
    ]
    # Supplying initial_account WITHOUT marks on non-zero inventory MUST raise!
    bad_acc_nomark = AccountStateV3Py(cash_femto=900 * FEMTO_SCALE, nav_femto=900 * FEMTO_SCALE)
    with pytest.raises(ValueError, match="initial_mark_prices_i64"):
        WorldStepperV3(
            held,
            900 * FEMTO_SCALE,
            config=WorldStepperConfig(backend="python"),
            initial_account=bad_acc_nomark,
        )

    # Supplying initial_account WITH marks but inconsistent nav_femto MUST raise!
    with pytest.raises(ValueError, match="reconcile"):
        WorldStepperV3(
            held,
            900 * FEMTO_SCALE,
            config=WorldStepperConfig(backend="python"),
            initial_mark_prices_i64=[100 * PRICE_TICK_SCALE],
            initial_account=bad_acc_nomark,
        )

    # Reconciled initial_account passes init AND pre-step verify_accounting_conservation!
    good_acc = AccountStateV3Py(cash_femto=900 * FEMTO_SCALE, nav_femto=1000 * FEMTO_SCALE)
    w_ok = WorldStepperV3(
        held,
        900 * FEMTO_SCALE,
        config=WorldStepperConfig(backend="python"),
        initial_mark_prices_i64=[100 * PRICE_TICK_SCALE],
        initial_account=good_acc,
    )
    assert w_ok.verify_accounting_conservation(900 * FEMTO_SCALE) is True


def test_pass2b_p1_1_128x256_0bit_sha256_parity_matrix(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """P1-1: Real 128 trajectories (env_id=0..127) x 256 steps C++20 <-> Python 0-bit parity!"""
    n_trajectories = 128
    n_steps = 256
    markets = (V15_MARKET_US_EQ, V15_MARKET_CN_A, V15_MARKET_CRYPTO_24X7)

    def make_assets(env_id: int) -> list[AssetStateV3Py]:
        out = []
        for i, mkt in enumerate(markets):
            out.append(
                AssetStateV3Py(
                    asset_uid=0x12800000 + env_id * 16 + i,
                    qty_micro=(200 if mkt == V15_MARKET_CN_A else 50) * QTY_MICRO_SCALE,
                    sellable_start_micro=(200 if mkt == V15_MARKET_CN_A else 50) * QTY_MICRO_SCALE,
                    lot_size_micro=100 * QTY_MICRO_SCALE
                    if mkt == V15_MARKET_CN_A
                    else QTY_MICRO_SCALE,
                    market_id=mkt,
                    board_type=V15_CN_BOARD_MAIN,
                    odd_lot_exit=1 if mkt == V15_MARKET_CN_A else 0,
                    last_valid_mark_px_i64=(40 + i * 25) * PRICE_TICK_SCALE,
                )
            )
        return out

    t0 = 1_650_000_000_000_000_000
    cash0 = 5_000_000 * FEMTO_SCALE
    traj_digests: set[str] = set()

    for env_id in range(n_trajectories):
        a_cc = make_assets(env_id)
        a_py = [a.clone() for a in a_cc]
        acc_cc = AccountStateV3Py(cash_femto=cash0, nav_femto=cash0)
        acc_py = acc_cc.clone()
        h_cc = hashlib.sha256()
        h_py = hashlib.sha256()

        for step in range(n_steps):
            t_dec = t0 + step * 86_400_000_000_000
            t_op = t_dec + 1_000_000_000
            t_cl = t_op + 23_400_000_000_000
            cfg = StepConfigV3Py(
                decision_ts_ns=t_dec,
                open_ts_ns=t_op,
                close_ts_ns=t_cl,
                world_seed=128256,
                env_id=env_id,
                step_idx=step,
                rho_ow_step_q32=LN2_Q32,
                ow_lambda_trans_q32=Q32_ONE // 8,
                ow_lambda_perm_q32=Q32_ONE // 16,
            )
            bars = []
            for i, mkt in enumerate(markets):
                base = (40 + i * 25 + ((step + env_id + i) % 5)) * PRICE_TICK_SCALE
                drift = ((step * 13 + env_id * 5 + i * 7) % 11) - 5
                op = base + drift * 25_000_000
                cl = op + ((-drift) if ((step + env_id + i) % 3 == 0) else drift) * 20_000_000
                div_ev = (step // 64) + 1
                div_px = 250_000_000 if (i == 0 and step % 64 == 10) else 0
                pay_px = 250_000_000 if (i == 0 and step % 64 == 15) else 0
                delta = (100 if (step + env_id + i) % 2 == 0 else -100) * QTY_MICRO_SCALE
                bars.append(
                    BarInputV3Py(
                        prev_close_px_i64=base,
                        open_px_i64=op,
                        close_px_i64=cl,
                        adv_micro=2_000_000 * QTY_MICRO_SCALE,
                        sigma_q32=Q32_ONE // 40,
                        dividend_px_i64=div_px,
                        ex_corp_event_id=(50_000 + env_id * 100 + div_ev) if div_px > 0 else 0,
                        pay_dividend_px_i64=pay_px,
                        pay_corp_event_id=(50_000 + env_id * 100 + div_ev) if pay_px > 0 else 0,
                        borrow_rate_ppb=100_000 if mkt == V15_MARKET_US_EQ else 0,
                        funding_rate_ppb=(80_000 if step % 2 == 0 else -40_000)
                        if mkt == V15_MARKET_CRYPTO_24X7
                        else 0,
                        sell_tax_ppb=500_000 if mkt == V15_MARKET_CN_A else 0,
                        commission_ppb=150_000,
                        target_delta_qty_micro=delta,
                        max_part_qty_micro=300 * QTY_MICRO_SCALE,
                        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                        uptick_flag=1 if ((step + env_id + i) % 3 != 0) else 0,
                        new_session_day=0 if (mkt == V15_MARKET_CN_A and step % 7 == 3) else 1,
                    )
                )
            st_c, a_cc, acc_cc, tr_c, d_c = native_bridge.step_world_v3(cfg, a_cc, bars, acc_cc)
            st_p, a_py, acc_py, tr_p = step_world_v3_py(cfg, a_py, bars, acc_py)
            assert st_c == V15_SIM_OK and st_p == V15_SIM_OK
            d_p = sha256_state_digest_py(a_py, acc_py, tr_p)
            assert d_c == d_p, f"128x256 divergence at env_id={env_id}, step={step}"
            h_cc.update(d_c)
            h_py.update(d_p)

        assert h_cc.hexdigest() == h_py.hexdigest()
        assert acc_cc.next_philox_step_idx == n_steps
        assert acc_py.next_philox_step_idx == n_steps
        traj_digests.add(h_cc.hexdigest())

    # Every one of the 128 distinct env_ids produces a unique 0-bit verified trajectory!
    assert len(traj_digests) == n_trajectories

    # P1-1: Restoring a checkpoint via initial_account MUST preserve next_philox_step_idx!
    init_marks = [40 * PRICE_TICK_SCALE, 65 * PRICE_TICK_SCALE, 90 * PRICE_TICK_SCALE]
    w_full = WorldStepperV3(
        make_assets(0),
        cash0,
        config=WorldStepperConfig(world_seed=128256, env_id=7, backend="verify_parity"),
        bridge=native_bridge,
        initial_mark_prices_i64=init_marks,
    )
    w_split = WorldStepperV3(
        make_assets(0),
        cash0,
        config=WorldStepperConfig(world_seed=128256, env_id=7, backend="verify_parity"),
        bridge=native_bridge,
        initial_mark_prices_i64=init_marks,
    )
    sample_bars = [
        BarInputV3Py(
            prev_close_px_i64=init_marks[i],
            open_px_i64=init_marks[i],
            close_px_i64=init_marks[i] + 1_000_000_000,
            adv_micro=2_000_000 * QTY_MICRO_SCALE,
            target_delta_qty_micro=100 * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
        for i in range(3)
    ]
    for k in range(2):
        ts = t0 + k * 86_400_000_000_000
        w_full.step(sample_bars, decision_ts_ns=ts, open_ts_ns=ts + 1000, close_ts_ns=ts + 2000)
        w_split.step(sample_bars, decision_ts_ns=ts, open_ts_ns=ts + 1000, close_ts_ns=ts + 2000)

    # Restore from checkpoint after 2 steps -> step_idx MUST resume at 2 (NOT 0!)
    w_resumed = WorldStepperV3(
        [a.clone() for a in w_split.assets],
        w_split.account.cash_femto,
        config=WorldStepperConfig(world_seed=128256, env_id=7, backend="verify_parity"),
        bridge=native_bridge,
        initial_mark_prices_i64=[a.last_valid_mark_px_i64 for a in w_split.assets],
        initial_account=w_split.account.clone(),
    )
    assert w_resumed.step_idx == 2
    for k in range(2, 5):
        ts = t0 + k * 86_400_000_000_000
        rf = w_full.step(
            sample_bars, decision_ts_ns=ts, open_ts_ns=ts + 1000, close_ts_ns=ts + 2000
        )
        rr = w_resumed.step(
            sample_bars, decision_ts_ns=ts, open_ts_ns=ts + 1000, close_ts_ns=ts + 2000
        )
        assert rr.step_idx == k
        assert rr.step_sha256 == rf.step_sha256
        assert rr.trades[0].philox_w0 == rf.trades[0].philox_w0


def test_pass2b_p0_7_and_2b_p1_4_p1_5_institutional_rollout_contra_depth_and_abstention_seal() -> (
    None
):
    """P0-7 + 2B-P1-4 + 2B-P1-5: Full CN rollout with tape contra depth & attainable gross cap."""
    t_steps = 8
    n_assets = 20
    # Astra 2B-P1-5 witness: 20 CN stocks, pos_cap=0.05, ample ADV, all touching +10% limit-up
    # with executable contra ask depth = 0.001 per stock -> max opening buy = 0.02 gross!
    base_tape = build_synthetic_institutional_tape(
        market="CN", t_steps=t_steps, n_assets=n_assets, seed=77, device="cpu"
    )
    open_gap_lim = torch.full((t_steps, n_assets), 0.10, dtype=torch.float32)
    ret_lim = torch.full((t_steps, n_assets), 0.10, dtype=torch.float32)
    board_main = torch.full((n_assets,), CN_BOARD_MAIN, dtype=torch.long)
    adv_ample = torch.full((t_steps, n_assets), 5e8, dtype=torch.float32)

    # Case A: executable contra ask depth = 0.001 per stock -> fills 0.02/step, att == 0.02 on t=0!
    tape_liquid_lim = InstitutionalMarketTape(
        family_scores=base_tape.family_scores,
        realized_returns=ret_lim,
        sigma_phys=base_tape.sigma_phys,
        adv_phys=adv_ample,
        asset_mask=torch.ones((t_steps, n_assets)),
        asset_uncertainty=base_tape.asset_uncertainty,
        regime_features=base_tape.regime_features,
        day_int=base_tape.day_int,
        market="CN",
        open_gap=open_gap_lim,
        board_type=board_main,
        vix_level=base_tape.vix_level,
        index_return=ret_lim.mean(dim=-1),
        contra_ask_depth_at_limit=torch.full((t_steps, n_assets), 0.001, dtype=torch.float32),
        contra_bid_depth_at_limit=torch.zeros((t_steps, n_assets), dtype=torch.float32),
    )
    # Case B: zero contra ask depth (locked limit-up) -> fills 0.00!
    tape_locked_lim = InstitutionalMarketTape(
        family_scores=base_tape.family_scores,
        realized_returns=ret_lim,
        sigma_phys=base_tape.sigma_phys,
        adv_phys=adv_ample,
        asset_mask=torch.ones((t_steps, n_assets)),
        asset_uncertainty=base_tape.asset_uncertainty,
        regime_features=base_tape.regime_features,
        day_int=base_tape.day_int,
        market="CN",
        open_gap=open_gap_lim,
        board_type=board_main,
        vix_level=base_tape.vix_level,
        index_return=ret_lim.mean(dim=-1),
        contra_ask_depth_at_limit=torch.zeros((t_steps, n_assets), dtype=torch.float32),
        contra_bid_depth_at_limit=torch.zeros((t_steps, n_assets), dtype=torch.float32),
    )

    rules_cn = InstitutionalMarketRules.for_cn(
        cn_mode="long_only", gross_floor=0.65, gross_limit=1.00, pos_cap=0.05
    )

    class _FullBuyPolicy:
        def __call__(
            self,
            state_vec: torch.Tensor,
            asset_features: torch.Tensor,
            *,
            asset_mask: torch.Tensor,
            adv_usd: torch.Tensor,
            sigma_phys: torch.Tensor,
            w_prev: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
            del state_vec, asset_features, adv_usd, sigma_phys, w_prev
            bsz, na = asset_mask.shape
            w = torch.full((bsz, na), 0.05, device=asset_mask.device) * asset_mask
            return {"target_weights": w, "pacing_schedule": torch.ones_like(w)}

    env_liq = InstitutionalMultiRegimeRLEnv(
        tape_liquid_lim, InstitutionalEnvConfig(rules=rules_cn, episode_len=4)
    )
    trace_liq, rep_liq = run_institutional_rl_rollout(
        env_liq,
        _FullBuyPolicy(),  # type: ignore[arg-type]
        batch_size=2,
        scenario_ids=torch.zeros(2, dtype=torch.long),
        seed=5,
    )
    # P0-7: Contra depth forwarded from tape through step_weights() -> 0.02 filled at step 0!
    assert float(trace_liq["gross_exposure"][0].mean()) == pytest.approx(0.02, abs=1e-5)
    # 2B-P1-5: Attainable gross capped by executable contra depth (0.02, NOT 0.65!)
    assert float(trace_liq["attainable_gross_floor"][0].mean()) == pytest.approx(0.02, abs=1e-5)
    assert rep_liq["realized_gross_floor_pass"] is True
    assert rep_liq["all_invariants_pass"] is True
    assert rep_liq["v15_selective_abstention_authorized"] is False

    env_lock = InstitutionalMultiRegimeRLEnv(
        tape_locked_lim, InstitutionalEnvConfig(rules=rules_cn, episode_len=4)
    )
    trace_lock, _ = run_institutional_rl_rollout(
        env_lock,
        _FullBuyPolicy(),  # type: ignore[arg-type]
        batch_size=2,
        scenario_ids=torch.zeros(2, dtype=torch.long),
        seed=5,
    )
    assert float(trace_lock["gross_exposure"][0].mean()) == 0.0
    assert float(trace_lock["attainable_gross_floor"][0].mean()) == 0.0


def test_pass3b_p0_4_flat_ex_replay_relist_recv_and_105_dividends_parity(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """Pass 3B P0-4(a)/(b) + 3B-P1-2: flat ex-date replay, relist recv conservation, 105+ divs."""
    # (a) Flat ex-date (qty==0, event_id=51) -> buy 1 share -> replay event_id=51 => 0 entitlement!
    a_py = [AssetStateV3Py(asset_uid=0x3B01, qty_micro=0, market_id=V15_MARKET_US_EQ)]
    a_cc = [a.clone() for a in a_py]
    acc_py = AccountStateV3Py(cash_femto=1000 * FEMTO_SCALE, nav_femto=1000 * FEMTO_SCALE)
    acc_cc = acc_py.clone()
    bar_flat_ex = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=90 * PRICE_TICK_SCALE,
            close_px_i64=90 * PRICE_TICK_SCALE,
            dividend_px_i64=10 * PRICE_TICK_SCALE,
            ex_corp_event_id=51,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    c0 = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=110, close_ts_ns=120, step_idx=0)
    st_p, a_py, acc_py, tr_p = step_world_v3_py(c0, a_py, bar_flat_ex, acc_py)
    st_c, a_cc, acc_cc, tr_c, d_c = native_bridge.step_world_v3(c0, a_cc, bar_flat_ex, acc_cc)
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert sha256_state_digest_py(a_py, acc_py, tr_p) == d_c
    assert acc_cc.receivable_femto == 0 and a_cc[0].corp_event_history_count == 1

    # Buy 1 share
    bar_buy = [
        BarInputV3Py(
            prev_close_px_i64=90 * PRICE_TICK_SCALE,
            open_px_i64=90 * PRICE_TICK_SCALE,
            close_px_i64=90 * PRICE_TICK_SCALE,
            target_delta_qty_micro=1 * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    c1 = StepConfigV3Py(decision_ts_ns=200, open_ts_ns=210, close_ts_ns=220, step_idx=1)
    st_p, a_py, acc_py, tr_p = step_world_v3_py(c1, a_py, bar_buy, acc_py)
    st_c, a_cc, acc_cc, tr_c, d_c = native_bridge.step_world_v3(c1, a_cc, bar_buy, acc_cc)
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert sha256_state_digest_py(a_py, acc_py, tr_p) == d_c

    # Replay event_id=51 while holding 1 share -> MUST NOT create bogus receivable!
    c2 = StepConfigV3Py(decision_ts_ns=300, open_ts_ns=310, close_ts_ns=320, step_idx=2)
    st_p, a_py, acc_py, tr_p = step_world_v3_py(c2, a_py, bar_flat_ex, acc_py)
    st_c, a_cc, acc_cc, tr_c, d_c = native_bridge.step_world_v3(c2, a_cc, bar_flat_ex, acc_cc)
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert sha256_state_digest_py(a_py, acc_py, tr_p) == d_c
    assert acc_py.receivable_femto == 0 and acc_cc.receivable_femto == 0

    # (b) Relist preserves unpaid dividend receivable (NAV stays 910, ZERO vanishing NAV!)
    w_rl = WorldStepperV3(
        [
            AssetStateV3Py(
                asset_uid=0x3B02, qty_micro=1 * QTY_MICRO_SCALE, market_id=V15_MARKET_US_EQ
            )
        ],
        900 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=32, backend="verify_parity"),
        bridge=native_bridge,
        initial_mark_prices_i64=[100 * PRICE_TICK_SCALE],
    )
    # Ex-date + delist with 0 recovery -> cash=900, recv=10, qty=0, NAV=910
    r_dl = w_rl.step(
        [
            BarInputV3Py(
                prev_close_px_i64=100 * PRICE_TICK_SCALE,
                open_px_i64=90 * PRICE_TICK_SCALE,
                close_px_i64=90 * PRICE_TICK_SCALE,
                dividend_px_i64=10 * PRICE_TICK_SCALE,
                ex_corp_event_id=77,
                delist_recovery_px_i64=0,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN | TRAD_BIT_DELIST_TERMINAL,
            )
        ],
        decision_ts_ns=1000,
        open_ts_ns=1100,
        close_ts_ns=1200,
    )
    assert r_dl.account.receivable_femto == 10 * FEMTO_SCALE
    assert r_dl.account.nav_femto == 910 * FEMTO_SCALE
    assert w_rl.verify_accounting_conservation()

    # Relist -> unpaid receivable MUST stay 10, NAV MUST stay 910!
    r_re = w_rl.step(
        [
            BarInputV3Py(
                prev_close_px_i64=100 * PRICE_TICK_SCALE,
                open_px_i64=100 * PRICE_TICK_SCALE,
                close_px_i64=100 * PRICE_TICK_SCALE,
                allow_relist=1,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            )
        ],
        decision_ts_ns=2000,
        open_ts_ns=2100,
        close_ts_ns=2200,
    )
    assert r_re.account.receivable_femto == 10 * FEMTO_SCALE
    assert r_re.account.nav_femto == 910 * FEMTO_SCALE
    assert w_rl.verify_accounting_conservation()

    # Pay-date after relist settles preserved receivable cleanly -> cash=910, recv=0, NAV=910!
    r_pay = w_rl.step(
        [
            BarInputV3Py(
                prev_close_px_i64=100 * PRICE_TICK_SCALE,
                open_px_i64=100 * PRICE_TICK_SCALE,
                close_px_i64=100 * PRICE_TICK_SCALE,
                pay_dividend_px_i64=10 * PRICE_TICK_SCALE,
                pay_corp_event_id=77,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            )
        ],
        decision_ts_ns=3000,
        open_ts_ns=3100,
        close_ts_ns=3200,
    )
    assert r_pay.account.receivable_femto == 0
    assert r_pay.account.cash_femto == 910 * FEMTO_SCALE
    assert r_pay.account.nav_femto == 910 * FEMTO_SCALE
    assert w_rl.verify_accounting_conservation()

    # (c) 3B-P1-2: 105 chronological dividends succeed (>64 cap!) and ALL replays deduplicate!
    w_long = WorldStepperV3(
        [
            AssetStateV3Py(
                asset_uid=0x3B03, qty_micro=1 * QTY_MICRO_SCALE, market_id=V15_MARKET_US_EQ
            )
        ],
        1000 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=33, backend="verify_parity"),
        bridge=native_bridge,
        initial_mark_prices_i64=[100 * PRICE_TICK_SCALE],
    )
    for d in range(1, 106):
        ts = d * 1000
        w_long.step(
            [
                BarInputV3Py(
                    prev_close_px_i64=100 * PRICE_TICK_SCALE,
                    open_px_i64=100 * PRICE_TICK_SCALE,
                    close_px_i64=100 * PRICE_TICK_SCALE,
                    dividend_px_i64=1 * PRICE_TICK_SCALE,
                    ex_corp_event_id=d,
                    pay_dividend_px_i64=1 * PRICE_TICK_SCALE,
                    pay_corp_event_id=d,
                    bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                )
            ],
            decision_ts_ns=ts,
            open_ts_ns=ts + 10,
            close_ts_ns=ts + 20,
        )
    assert w_long.account.cash_femto == 1105 * FEMTO_SCALE
    assert w_long.account.receivable_femto == 0
    assert w_long.assets[0].settled_range_lo == 1
    assert w_long.assets[0].settled_range_hi == 105
    assert w_long.assets[0].settled_range_ccy == 0
    assert w_long.assets[0].corp_event_history_count == 0

    # Replay IDs both below watermark (1, 41) and inside active history (42, 105) -> 0 drift!
    for idx, rid in enumerate((1, 41, 42, 105), start=106):
        ts = idx * 1000
        w_long.step(
            [
                BarInputV3Py(
                    prev_close_px_i64=100 * PRICE_TICK_SCALE,
                    open_px_i64=100 * PRICE_TICK_SCALE,
                    close_px_i64=100 * PRICE_TICK_SCALE,
                    dividend_px_i64=1 * PRICE_TICK_SCALE,
                    ex_corp_event_id=rid,
                    pay_dividend_px_i64=1 * PRICE_TICK_SCALE,
                    pay_corp_event_id=rid,
                    bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                )
            ],
            decision_ts_ns=ts,
            open_ts_ns=ts + 10,
            close_ts_ns=ts + 20,
        )
    assert w_long.account.cash_femto == 1105 * FEMTO_SCALE
    assert w_long.account.receivable_femto == 0


def test_pass3b_2b_p0_4_future_slot_2b_p0_5_ex_missing_close_and_2b_p1_3_relist_quotes(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """Pass 3B: 2B-P0-4 future slot ts, 2B-P0-5 ex-date missing close, 2B-P1-3 stale L2 relist."""
    # 1) 2B-P0-4: book_query_and_deplete at t=20 advances last_ts_ns=20 AND forged slot ts=20 fails!
    bk_py = FlatBookL2Py()
    bk_py.ask_px_i64[0] = 100 * PRICE_TICK_SCALE
    bk_py.ask_qty_i64[0] = 500 * QTY_MICRO_SCALE
    bk_py.last_ts_ns = 10
    bk_cc = bk_py.clone()
    st_p, _, _ = book_query_and_deplete_level_py(
        bk_py, 1, 100 * PRICE_TICK_SCALE, 500 * QTY_MICRO_SCALE, 20, Q32_ONE, 100 * QTY_MICRO_SCALE
    )
    st_c, _, _ = native_bridge.book_query_and_deplete(
        bk_cc, 1, 100 * PRICE_TICK_SCALE, 500 * QTY_MICRO_SCALE, 20, Q32_ONE, 100 * QTY_MICRO_SCALE
    )
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert bk_py.last_ts_ns == 20 and bk_cc.last_ts_ns == 20 and bk_py == bk_cc

    # Manually forge book.last_ts_ns=10 while depl_ts_ns[0]=20 -> step at open_ts=10 MUST fail!
    bk_py.last_ts_ns = 10
    bk_cc.last_ts_ns = 10
    a0 = [AssetStateV3Py(asset_uid=0x3B04, qty_micro=0, market_id=V15_MARKET_US_EQ)]
    acc0 = AccountStateV3Py(cash_femto=100_000 * FEMTO_SCALE, nav_femto=100_000 * FEMTO_SCALE)
    cfg10 = StepConfigV3Py(decision_ts_ns=5, open_ts_ns=10, close_ts_ns=15)
    bar10 = [
        BarInputV3Py(
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=100 * PRICE_TICK_SCALE,
            target_delta_qty_micro=10 * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            has_book_l2=1,
        )
    ]
    assert step_world_v3_py(cfg10, a0, bar10, acc0, [bk_py])[0] == V15_SIM_INVALID_ARGUMENT
    assert (
        native_bridge.step_world_v3(cfg10, a0, bar10, acc0, [bk_cc])[0] == V15_SIM_INVALID_ARGUMENT
    )

    # 2) 2B-P0-5: Ex-date missing close (cash=900, 1@100, open=90, div=10, close=0 -> NAV=1000!)
    w_ex = WorldStepperV3(
        [
            AssetStateV3Py(
                asset_uid=0x3B05, qty_micro=1 * QTY_MICRO_SCALE, market_id=V15_MARKET_US_EQ
            )
        ],
        900 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=35, backend="verify_parity"),
        bridge=native_bridge,
        initial_mark_prices_i64=[100 * PRICE_TICK_SCALE],
    )
    r_ex = w_ex.step(
        [
            BarInputV3Py(
                prev_close_px_i64=100 * PRICE_TICK_SCALE,
                open_px_i64=90 * PRICE_TICK_SCALE,
                close_px_i64=0,
                dividend_px_i64=10 * PRICE_TICK_SCALE,
                ex_corp_event_id=88,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            )
        ],
        decision_ts_ns=100,
        open_ts_ns=110,
        close_ts_ns=120,
    )
    assert r_ex.account.nav_femto == 1000 * FEMTO_SCALE
    assert r_ex.nav_delta_femto == 0
    assert w_ex.assets[0].last_valid_mark_px_i64 == 90 * PRICE_TICK_SCALE
    assert w_ex.assets[0].mark_is_stale == 1
    assert w_ex.verify_accounting_conservation()

    # Halted ex-date (open=0, close=0, div=10) adjusts cum-div mark 100 -> 90 (NAV=1000)!
    a_halt = [
        AssetStateV3Py(
            asset_uid=0x3B06,
            qty_micro=1 * QTY_MICRO_SCALE,
            last_valid_mark_px_i64=100 * PRICE_TICK_SCALE,
            market_id=V15_MARKET_US_EQ,
        )
    ]
    acc_h = AccountStateV3Py(cash_femto=900 * FEMTO_SCALE, nav_femto=1000 * FEMTO_SCALE)
    bar_h = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=0,
            close_px_i64=0,
            dividend_px_i64=10 * PRICE_TICK_SCALE,
            ex_corp_event_id=89,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    cfg_h = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=110, close_ts_ns=120)
    st_hp, ah_p, acch_p, trh_p = step_world_v3_py(cfg_h, a_halt, bar_h, acc_h)
    st_hc, ah_c, acch_c, trh_c, dh_c = native_bridge.step_world_v3(cfg_h, a_halt, bar_h, acc_h)
    assert st_hp == V15_SIM_OK and st_hc == V15_SIM_OK
    assert sha256_state_digest_py(ah_p, acch_p, trh_p) == dh_c
    assert acch_c.nav_femto == 1000 * FEMTO_SCALE
    assert ah_c[0].last_valid_mark_px_i64 == 90 * PRICE_TICK_SCALE

    # Special dividend >= cum-div mark with open=0, close=0 fails closed V15_SIM_UNVALUED_HOLDING!
    bar_bad_div = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=0,
            close_px_i64=0,
            dividend_px_i64=100 * PRICE_TICK_SCALE,
            ex_corp_event_id=90,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    assert step_world_v3_py(cfg_h, a_halt, bar_bad_div, acc_h)[0] == V15_SIM_UNVALUED_HOLDING
    assert (
        native_bridge.step_world_v3(cfg_h, a_halt, bar_bad_div, acc_h)[0]
        == V15_SIM_UNVALUED_HOLDING
    )

    # 3) 2B-P1-3: Relist wipes stale raw bid/ask quotes & ignores has_book_l2=1 so trade prices@100!
    a_del = [
        AssetStateV3Py(
            asset_uid=0x3B13,
            qty_micro=0,
            market_id=V15_MARKET_US_EQ,
            delisted_permanently=1,
        )
    ]
    stale_bk = FlatBookL2Py()
    stale_bk.ask_px_i64[0] = 50 * PRICE_TICK_SCALE
    stale_bk.ask_qty_i64[0] = 1000 * QTY_MICRO_SCALE
    stale_bk.bid_px_i64[0] = 49 * PRICE_TICK_SCALE
    stale_bk.bid_qty_i64[0] = 1000 * QTY_MICRO_SCALE
    stale_bk.quote_seq_no = 999
    stale_bk.last_ts_ns = 100
    bar_relist = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=100 * PRICE_TICK_SCALE,
            target_delta_qty_micro=5 * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            allow_relist=1,
            has_book_l2=1,
        )
    ]
    cfg_r = StepConfigV3Py(decision_ts_ns=200, open_ts_ns=210, close_ts_ns=220)
    bkp_r = [stale_bk.clone()]
    bkc_r = [stale_bk.clone()]
    st_rp, ar_p, accr_p, trr_p = step_world_v3_py(cfg_r, a_del, bar_relist, acc0, bkp_r)
    st_rc, ar_c, accr_c, trr_c, dr_c = native_bridge.step_world_v3(
        cfg_r, a_del, bar_relist, acc0, bkc_r
    )
    assert st_rp == V15_SIM_OK and st_rc == V15_SIM_OK
    assert sha256_state_digest_py(ar_p, accr_p, trr_p, bkp_r) == dr_c
    assert trr_c[0].exec_px_i64 == 100 * PRICE_TICK_SCALE  # NOT stale old ask=50!
    assert bkc_r[0] == FlatBookL2Py() and bkp_r[0] == FlatBookL2Py()


def test_pass3b_p0_8_barrier_floor_3b_p1_4_certifier_and_3b_p2_1_bool_flags(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """Pass 3B: P0-8 R>=1.0 floor, 3B-P1-4 certifier receipts, 3B-P2-1 bool wire flag parity."""
    # 1) P0-8: Caller attempting min_reward_risk_ratio=0.03 to approve R=0.04 mutant MUST raise!
    with pytest.raises(ValueError, match="triple-barrier floor"):
        RiskEnvelopeLaw.validate_triple_barrier_policy(
            tp_pct=0.002, sl_pct=0.050, min_reward_risk_ratio=0.03
        )
    with pytest.raises(ValueError, match="triple-barrier floor"):
        WorldStepperV3.validate_barrier_envelope(
            tp_pct=0.002, sl_pct=0.050, min_reward_risk_ratio=0.03
        )
    with pytest.raises(ValueError, match="triple-barrier floor"):
        RiskEnvelopeLaw.validate_triple_barrier_policy(
            tp_pct=0.02, sl_pct=0.02, min_reward_risk_ratio=float("nan")
        )
    dec_mut = RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=0.002, sl_pct=0.050)
    assert dec_mut.approved is False
    dec_ok = RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=0.020, sl_pct=0.020)
    assert dec_ok.approved is True

    # 2) 3B-P1-4: Rollout certifier returns clean certified=False receipt on 1 return / constant!
    w_one = WorldStepperV3(
        [AssetStateV3Py(asset_uid=0x3B14, qty_micro=0, market_id=V15_MARKET_US_EQ)],
        100_000 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=14, backend="python"),
    )
    w_one.step(
        [
            BarInputV3Py(
                prev_close_px_i64=100 * PRICE_TICK_SCALE,
                open_px_i64=100 * PRICE_TICK_SCALE,
                close_px_i64=102 * PRICE_TICK_SCALE,
                target_delta_qty_micro=10 * QTY_MICRO_SCALE,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            )
        ],
        decision_ts_ns=1000,
        open_ts_ns=1100,
        close_ts_ns=1200,
    )
    cert_one = w_one.certify_rollout(min_effective_samples=30)
    assert cert_one.certified is False
    assert cert_one.n_effective == 1
    assert cert_one.reason == "N_EFF_BELOW_MIN"

    # Constant zero-variance positive returns across 8 distinct UTC sessions -> structured
    # rejection receipt (ZERO_VARIANCE_OR_NONFINITE_SE) with valid min_effective_samples=5!
    t_const0 = 1_680_000_000_000_000_000
    w_const = WorldStepperV3(
        [
            AssetStateV3Py(
                asset_uid=0x3B15,
                qty_micro=QTY_MICRO_SCALE,
                market_id=V15_MARKET_US_EQ,
                last_valid_mark_px_i64=100 * PRICE_TICK_SCALE,
            )
        ],
        0,
        config=WorldStepperConfig(world_seed=15, backend="python"),
        initial_mark_prices_i64=[100 * PRICE_TICK_SCALE],
    )
    px_const = 100 * PRICE_TICK_SCALE
    for s in range(8):
        ts = t_const0 + s * 86_400_000_000_000
        next_px = (px_const * 11) // 10  # Exact +10% every day (100 * 1.1^s exact in 1e9 ticks!)
        w_const.step(
            [
                BarInputV3Py(
                    prev_close_px_i64=px_const,
                    open_px_i64=px_const,
                    close_px_i64=next_px,
                    target_delta_qty_micro=0,
                    bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                )
            ],
            decision_ts_ns=ts,
            open_ts_ns=ts + 10,
            close_ts_ns=ts + 20,
        )
        px_const = next_px
    cert_const = w_const.certify_rollout(min_effective_samples=5)
    assert cert_const.certified is False
    assert cert_const.n_effective == 8
    assert cert_const.reason == "ZERO_VARIANCE_OR_NONFINITE_SE"

    # 3) 3B-P2-1: Python & C++20 bridge agree strictly on bool wire flags (e.g. has_book_l2=True)!
    a_b = [AssetStateV3Py(asset_uid=0x3B21, qty_micro=0, market_id=V15_MARKET_US_EQ)]
    acc_b = AccountStateV3Py(cash_femto=100_000 * FEMTO_SCALE, nav_femto=100_000 * FEMTO_SCALE)
    bk_b = FlatBookL2Py()
    bk_b.ask_px_i64[0] = 101 * PRICE_TICK_SCALE
    bk_b.ask_qty_i64[0] = 500 * QTY_MICRO_SCALE
    bk_b.last_ts_ns = 100
    bar_bool = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=101 * PRICE_TICK_SCALE,
            target_delta_qty_micro=10 * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            has_book_l2=True,  # type: ignore[arg-type]
            uptick_flag=True,  # type: ignore[arg-type]
            new_session_day=True,  # type: ignore[arg-type]
            allow_relist=False,  # type: ignore[arg-type]
        )
    ]
    cfg_b = StepConfigV3Py(
        decision_ts_ns=90,
        open_ts_ns=100,
        close_ts_ns=110,
        strict_depl_overflow=False,  # type: ignore[arg-type]
    )
    bkp_b = [bk_b.clone()]
    bkc_b = [bk_b.clone()]
    st_bp, ab_p, accb_p, trb_p = step_world_v3_py(cfg_b, a_b, bar_bool, acc_b, bkp_b)
    st_bc, ab_c, accb_c, trb_c, db_c = native_bridge.step_world_v3(
        cfg_b, a_b, bar_bool, acc_b, bkc_b
    )
    assert st_bp == V15_SIM_OK and st_bc == V15_SIM_OK
    assert trb_c[0].exec_px_i64 == 101 * PRICE_TICK_SCALE
    assert sha256_state_digest_py(ab_p, accb_p, trb_p, bkp_b) == db_c

    # Non-flag integer field given bool (market_id=True) rejected identically in BOTH engines!
    a_bad_bool = [AssetStateV3Py(asset_uid=0x3B22, market_id=True)]  # type: ignore[arg-type]
    assert step_world_v3_py(cfg_b, a_bad_bool, bar_bool, acc_b)[0] == V15_SIM_INVALID_ARGUMENT
    assert (
        native_bridge.step_world_v3(cfg_b, a_bad_bool, bar_bool, acc_b)[0]
        == V15_SIM_INVALID_ARGUMENT
    )


def test_pass3b_2b_p1_4_auditor_tol_bound_and_2b_p1_5_multistep_cn_per_asset_cap() -> None:
    """Pass 3B: 2B-P1-4 loose tol=1.0 blocked; 2B-P1-5 19 locked + 1 tradable stays 0.05 x 15!"""
    # 1) 2B-P1-4: AntiRewardHackingConfig(tol=1.0) MUST raise so all-cash cannot bypass 0.65!
    with pytest.raises(ValueError, match="tol"):
        AntiRewardHackingConfig(gross_floor=0.65, tol=1.0)
    with pytest.raises(ValueError, match="tol"):
        AntiRewardHackingConfig(gross_floor=0.65, tol=0.20)
    with pytest.raises(ValueError, match="tol"):
        AntiRewardHackingConfig(gross_floor=0.65, tol=-1e-4)
    # Valid tight tol passes construction
    cfg_ok = AntiRewardHackingConfig(gross_floor=0.65, tol=1e-3)
    assert cfg_ok.tol == pytest.approx(1e-3)

    # 2) 2B-P1-5: 20 CN stocks, pos_cap=0.05, 19 locked limit-up + 1 tradable for 15 steps!
    # True physical attainable gross MUST stay 0.05 on ALL 15 steps (NEVER accumulate to 0.65!).
    t_steps = 16
    n_assets = 20
    base_tape = build_synthetic_institutional_tape(
        market="CN", t_steps=t_steps, n_assets=n_assets, seed=88, device="cpu"
    )
    open_gap = torch.full((t_steps, n_assets), 0.10, dtype=torch.float32)  # 19 locked limit-up
    open_gap[:, 19] = 0.0  # Only asset 19 is open/tradable!
    ret_mat = torch.full((t_steps, n_assets), 0.01, dtype=torch.float32)
    ret_mat[:, :19] = 0.10
    tape_1_of_20 = InstitutionalMarketTape(
        family_scores=base_tape.family_scores,
        realized_returns=ret_mat,
        sigma_phys=base_tape.sigma_phys,
        adv_phys=torch.full((t_steps, n_assets), 5e8, dtype=torch.float32),
        asset_mask=torch.ones((t_steps, n_assets)),
        asset_uncertainty=base_tape.asset_uncertainty,
        regime_features=base_tape.regime_features,
        day_int=base_tape.day_int,
        market="CN",
        open_gap=open_gap,
        board_type=torch.full((n_assets,), CN_BOARD_MAIN, dtype=torch.long),
        vix_level=base_tape.vix_level,
        index_return=ret_mat.mean(dim=-1),
        contra_ask_depth_at_limit=torch.zeros((t_steps, n_assets), dtype=torch.float32),
        contra_bid_depth_at_limit=torch.zeros((t_steps, n_assets), dtype=torch.float32),
    )
    rules_cn = InstitutionalMarketRules.for_cn(
        cn_mode="long_only", gross_floor=0.65, gross_limit=1.00, pos_cap=0.05
    )

    class _MaxBuyPolicy:
        def __call__(
            self,
            state_vec: torch.Tensor,
            asset_features: torch.Tensor,
            *,
            asset_mask: torch.Tensor,
            adv_usd: torch.Tensor,
            sigma_phys: torch.Tensor,
            w_prev: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
            del state_vec, asset_features, adv_usd, sigma_phys, w_prev
            bsz, na = asset_mask.shape
            w = torch.full((bsz, na), 0.05, device=asset_mask.device) * asset_mask
            return {"target_weights": w, "pacing_schedule": torch.ones_like(w)}

    env = InstitutionalMultiRegimeRLEnv(
        tape_1_of_20, InstitutionalEnvConfig(rules=rules_cn, episode_len=15)
    )
    trace, rep = run_institutional_rl_rollout(
        env,
        _MaxBuyPolicy(),  # type: ignore[arg-type]
        batch_size=2,
        scenario_ids=torch.zeros(2, dtype=torch.long),
        seed=9,
    )
    att = trace["attainable_gross_floor"]  # [15, 2]
    assert att.shape == (15, 2)
    assert float(att.amax()) == pytest.approx(0.05, abs=1e-5)
    assert float(att.amin()) == pytest.approx(0.05, abs=1e-5)
    assert float(trace["gross_exposure"][-1].mean()) == pytest.approx(0.05, abs=1e-4)
    assert rep["realized_gross_floor_pass"] is True
    assert rep["all_invariants_pass"] is True


# ---------------------------------------------------------------------------
# Pass 4B Targeted Regressions (#1712) + Hypothesis Bug-to-Property Suite (#1694)
# ---------------------------------------------------------------------------


def test_pass4b_p0_4_unkeyed_flat_ex_3b_p1_2_range_and_4b_p1_1_pre1970_book_parity(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """Pass 4B C++20 <-> Python parity: P0-4 unkeyed flat ex, 3B-P1-2 range, 4B-P1-1 pre-1970."""
    # 1) P0-4: Flat ex-date with ex_corp_event_id=0 -> buy 1 share -> replay MUST NOT credit!
    a_py = [AssetStateV3Py(asset_uid=0x4B01, qty_micro=0, market_id=V15_MARKET_US_EQ)]
    a_cc = [a.clone() for a in a_py]
    acc_py = AccountStateV3Py(cash_femto=1000 * FEMTO_SCALE, nav_femto=1000 * FEMTO_SCALE)
    acc_cc = acc_py.clone()
    bar_unkeyed_ex = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=90 * PRICE_TICK_SCALE,
            close_px_i64=90 * PRICE_TICK_SCALE,
            dividend_px_i64=10 * PRICE_TICK_SCALE,
            ex_corp_event_id=0,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    c0 = StepConfigV3Py(decision_ts_ns=1000, open_ts_ns=1100, close_ts_ns=1200, step_idx=0)
    st_p, a_py, acc_py, tr_p = step_world_v3_py(c0, a_py, bar_unkeyed_ex, acc_py)
    st_c, a_cc, acc_cc, tr_c, d_c = native_bridge.step_world_v3(c0, a_cc, bar_unkeyed_ex, acc_cc)
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert sha256_state_digest_py(a_py, acc_py, tr_p) == d_c
    assert a_cc[0].corp_event_history_count == 1 and acc_cc.receivable_femto == 0

    bar_buy = [
        BarInputV3Py(
            prev_close_px_i64=90 * PRICE_TICK_SCALE,
            open_px_i64=90 * PRICE_TICK_SCALE,
            close_px_i64=90 * PRICE_TICK_SCALE,
            target_delta_qty_micro=1 * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    c1 = StepConfigV3Py(decision_ts_ns=2000, open_ts_ns=2100, close_ts_ns=2200, step_idx=1)
    st_p, a_py, acc_py, tr_p = step_world_v3_py(c1, a_py, bar_buy, acc_py)
    st_c, a_cc, acc_cc, tr_c, d_c = native_bridge.step_world_v3(c1, a_cc, bar_buy, acc_cc)
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert sha256_state_digest_py(a_py, acc_py, tr_p) == d_c

    # Same-day unkeyed replay -> exact idempotent no-op (0 receivable!)
    c2 = StepConfigV3Py(decision_ts_ns=3000, open_ts_ns=3100, close_ts_ns=3200, step_idx=2)
    st_p, a_py, acc_py, tr_p = step_world_v3_py(c2, a_py, bar_unkeyed_ex, acc_py)
    st_c, a_cc, acc_cc, tr_c, d_c = native_bridge.step_world_v3(c2, a_cc, bar_unkeyed_ex, acc_cc)
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert sha256_state_digest_py(a_py, acc_py, tr_p) == d_c
    assert acc_py.receivable_femto == 0 and acc_cc.receivable_femto == 0

    # Later-day unkeyed ex-date on non-empty ledger -> fails closed INVALID_ARGUMENT!
    c3 = StepConfigV3Py(
        decision_ts_ns=86_400_000_000_000 + 1000,
        open_ts_ns=86_400_000_000_000 + 1100,
        close_ts_ns=86_400_000_000_000 + 1200,
        step_idx=3,
    )
    assert step_world_v3_py(c3, a_py, bar_unkeyed_ex, acc_py)[0] == V15_SIM_INVALID_ARGUMENT
    assert (
        native_bridge.step_world_v3(c3, a_cc, bar_unkeyed_ex, acc_cc)[0] == V15_SIM_INVALID_ARGUMENT
    )

    # 2) 3B-P1-2: Settling 1001..1065 MUST NOT suppress unseen ID=1 or another currency!
    w_hi = WorldStepperV3(
        [
            AssetStateV3Py(
                asset_uid=0x4B02, qty_micro=1 * QTY_MICRO_SCALE, market_id=V15_MARKET_US_EQ
            )
        ],
        1000 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=42, backend="verify_parity"),
        bridge=native_bridge,
        initial_mark_prices_i64=[100 * PRICE_TICK_SCALE],
    )
    ts_cur = 1000
    for ev in range(1001, 1066):
        w_hi.step(
            [
                BarInputV3Py(
                    prev_close_px_i64=100 * PRICE_TICK_SCALE,
                    open_px_i64=100 * PRICE_TICK_SCALE,
                    close_px_i64=100 * PRICE_TICK_SCALE,
                    dividend_px_i64=1 * PRICE_TICK_SCALE,
                    ex_corp_event_id=ev,
                    pay_dividend_px_i64=1 * PRICE_TICK_SCALE,
                    pay_corp_event_id=ev,
                    bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                )
            ],
            decision_ts_ns=ts_cur,
            open_ts_ns=ts_cur + 10,
            close_ts_ns=ts_cur + 20,
        )
        ts_cur += 1000
    assert w_hi.account.cash_femto == 1065 * FEMTO_SCALE
    assert w_hi.assets[0].settled_range_lo == 1001 and w_hi.assets[0].settled_range_hi == 1065
    assert w_hi.assets[0].corp_event_history_count == 0

    # Unseen ID = 1 MUST credit +5 properly (never suppressed by [1001, 1001]!)
    w_hi.step(
        [
            BarInputV3Py(
                prev_close_px_i64=100 * PRICE_TICK_SCALE,
                open_px_i64=100 * PRICE_TICK_SCALE,
                close_px_i64=100 * PRICE_TICK_SCALE,
                dividend_px_i64=5 * PRICE_TICK_SCALE,
                ex_corp_event_id=1,
                pay_dividend_px_i64=5 * PRICE_TICK_SCALE,
                pay_corp_event_id=1,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            )
        ],
        decision_ts_ns=ts_cur,
        open_ts_ns=ts_cur + 10,
        close_ts_ns=ts_cur + 20,
    )
    assert w_hi.account.cash_femto == 1070 * FEMTO_SCALE
    ts_cur += 1000

    # Unseen currency (ccy=1) with ID=1001 MUST also credit +3 properly!
    w_hi.step(
        [
            BarInputV3Py(
                prev_close_px_i64=100 * PRICE_TICK_SCALE,
                open_px_i64=100 * PRICE_TICK_SCALE,
                close_px_i64=100 * PRICE_TICK_SCALE,
                dividend_px_i64=3 * PRICE_TICK_SCALE,
                ex_corp_event_id=1001,
                pay_dividend_px_i64=3 * PRICE_TICK_SCALE,
                pay_corp_event_id=1001,
                currency_id=1,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            )
        ],
        decision_ts_ns=ts_cur,
        open_ts_ns=ts_cur + 10,
        close_ts_ns=ts_cur + 20,
    )
    assert w_hi.account.cash_femto == 1073 * FEMTO_SCALE

    # 3) 4B-P1-1: Fresh empty L2 book accepts 1960-01-01 depletion AND step in C++20 & Python!
    ts_1960 = -315_619_200_000_000_000
    bk_empty_py = FlatBookL2Py(last_ts_ns=0)  # Even legacy zero-init empty book works!
    bk_empty_cc = bk_empty_py.clone()
    st_p, ve_p, _ = book_query_and_deplete_level_py(
        bk_empty_py, 1, 100 * PRICE_TICK_SCALE, 500 * QTY_MICRO_SCALE, ts_1960, Q32_ONE, 50
    )
    st_c, ve_c, _ = native_bridge.book_query_and_deplete(
        bk_empty_cc, 1, 100 * PRICE_TICK_SCALE, 500 * QTY_MICRO_SCALE, ts_1960, Q32_ONE, 50
    )
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK and ve_p == ve_c
    assert bk_empty_py.last_ts_ns == ts_1960 and bk_empty_cc.last_ts_ns == ts_1960

    # Fresh default FlatBookL2Py() with quotes executes cleanly at 1960-01-01!
    bk_1960 = FlatBookL2Py()
    bk_1960.ask_px_i64[0] = 50 * PRICE_TICK_SCALE
    bk_1960.ask_qty_i64[0] = 500 * QTY_MICRO_SCALE
    w_1960 = WorldStepperV3(
        [AssetStateV3Py(asset_uid=0x4B04, qty_micro=0, market_id=V15_MARKET_US_EQ)],
        100_000 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=1960, backend="verify_parity"),
        initial_books=[bk_1960],
        bridge=native_bridge,
    )
    r_1960 = w_1960.step(
        [
            BarInputV3Py(
                prev_close_px_i64=50 * PRICE_TICK_SCALE,
                open_px_i64=50 * PRICE_TICK_SCALE,
                close_px_i64=51 * PRICE_TICK_SCALE,
                target_delta_qty_micro=10 * QTY_MICRO_SCALE,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                has_book_l2=1,
            )
        ],
        decision_ts_ns=ts_1960,
        open_ts_ns=ts_1960 + 1000,
        close_ts_ns=ts_1960 + 2000,
    )
    assert r_1960.trades[0].exec_qty_micro == 10 * QTY_MICRO_SCALE
    assert w_1960.books is not None and w_1960.books[0].last_ts_ns == ts_1960 + 1000


def test_pass4b_p0_8_exact_floor_2b_p1_5_halted_resume_and_4b_p1_2_config_resume(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """Pass 4B: P0-8 zero-fuzz floor, 2B-P1-5 halted resume, 4B-P1-2 config=None resume."""
    # 1) P0-8: Zero 1e-12 downward tolerance — 1 - 2**-53 MUST fail!
    eps = 2.0**-53
    dec_sub = RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=1.0 - eps, sl_pct=1.0)
    assert dec_sub.approved is False and dec_sub.reason == "ASYMMETRIC_BARRIER_R_BELOW_MIN"
    dec_eq = RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=1.0, sl_pct=1.0)
    assert dec_eq.approved is True
    with pytest.raises(ValueError, match="triple-barrier floor"):
        RiskEnvelopeLaw.validate_triple_barrier_policy(
            tp_pct=1.0, sl_pct=1.0, min_reward_risk_ratio=1.0 - eps
        )

    # 2) 2B-P1-5: Resuming populated CN state (w_prev=0.05) with attainable_asset_cap=None
    # on a HALTED bar MUST preserve attainable_gross_floor >= 0.05 (NOT 0.0!)
    rules_cn = InstitutionalMarketRules.for_cn(
        cn_mode="long_only", gross_floor=0.65, gross_limit=1.00, pos_cap=0.05
    )
    eng = ExecutionMicrostructureEngine(rules_cn)
    bsz, na = 1, 20
    st_legacy = eng.init_state(bsz, na)
    w_hold = torch.zeros((bsz, na), dtype=torch.float32)
    w_hold[0, 0] = 0.05
    st_resumed = ExecutionState(
        weights=w_hold.clone(),
        sellable_inventory=w_hold.clone(),
        locked_buy_inventory=torch.zeros_like(w_hold),
        carryover_queue=torch.zeros_like(w_hold),
        transient_impact_traces=torch.zeros_like(w_hold),
        permanent_impact_traces=torch.zeros_like(w_hold),
        ssr_countdown=torch.zeros_like(w_hold),
        delisted_permanently=torch.zeros_like(w_hold),
        last_day_int=torch.tensor([1], dtype=torch.long),
        equity=torch.ones(bsz),
        peak_equity=torch.ones(bsz),
        hedge_weight=torch.zeros(bsz),
        attainable_gross_cap=torch.tensor([0.05]),
        attainable_asset_cap=None,  # Legacy/optional absent!
    )
    del st_legacy
    next_st, step_out = eng.execute_step(
        st_resumed,
        w_hold.clone(),
        sigma_phys=torch.full_like(w_hold, 0.02),
        adv_phys=torch.full_like(w_hold, 5e8),
        asset_mask=torch.ones_like(w_hold),
        realized_return=torch.zeros_like(w_hold),
        pacing_schedule=torch.ones_like(w_hold),
        open_gap=torch.zeros_like(w_hold),
        halt_mask=torch.ones_like(w_hold),  # ALL 20 assets halted!
        day_int=torch.tensor([2], dtype=torch.long),
    )
    assert float(step_out["attainable_gross_floor"][0]) == pytest.approx(0.05, abs=1e-6)
    assert next_st.attainable_asset_cap is not None
    assert float(next_st.attainable_asset_cap[0, 0]) == pytest.approx(0.05, abs=1e-6)
    # Even if legacy state omitted BOTH attainable_asset_cap AND left attainable_gross_cap=0:
    st_zero_cap = ExecutionState(
        weights=w_hold.clone(),
        sellable_inventory=w_hold.clone(),
        locked_buy_inventory=torch.zeros_like(w_hold),
        carryover_queue=torch.zeros_like(w_hold),
        transient_impact_traces=torch.zeros_like(w_hold),
        permanent_impact_traces=torch.zeros_like(w_hold),
        ssr_countdown=torch.zeros_like(w_hold),
        delisted_permanently=torch.zeros_like(w_hold),
        last_day_int=torch.tensor([1], dtype=torch.long),
        equity=torch.ones(bsz),
        peak_equity=torch.ones(bsz),
        hedge_weight=torch.zeros(bsz),
        attainable_gross_cap=torch.tensor([0.0]),
        attainable_asset_cap=None,
    )
    next_st0, step_out0 = eng.execute_step(
        st_zero_cap,
        w_hold.clone(),
        sigma_phys=torch.full_like(w_hold, 0.02),
        adv_phys=torch.full_like(w_hold, 5e8),
        asset_mask=torch.ones_like(w_hold),
        realized_return=torch.zeros_like(w_hold),
        pacing_schedule=torch.ones_like(w_hold),
        open_gap=torch.zeros_like(w_hold),
        halt_mask=torch.ones_like(w_hold),
        day_int=torch.tensor([2], dtype=torch.long),
    )
    assert float(step_out0["attainable_gross_floor"][0]) == pytest.approx(0.05, abs=1e-6)
    assert next_st0.attainable_asset_cap is not None
    assert float(next_st0.attainable_asset_cap[0, 0]) == pytest.approx(0.05, abs=1e-6)

    # 3) 4B-P1-2: Checkpoint resume with config=None MUST derive exact Philox seed/env_id!
    assets0 = [AssetStateV3Py(asset_uid=0x4B12, qty_micro=0, market_id=V15_MARKET_US_EQ)]
    cfg_orig = WorldStepperConfig(
        world_seed=128256,
        env_id=7,
        rho_ow_step_q32=LN2_Q32 // 2,
        ow_lambda_trans_q32=Q32_ONE // 8,
        ow_lambda_perm_q32=Q32_ONE // 16,
        backend="verify_parity",
    )
    w_full = WorldStepperV3(assets0, 500_000 * FEMTO_SCALE, config=cfg_orig, bridge=native_bridge)
    bar_s = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=101 * PRICE_TICK_SCALE,
            adv_micro=5_000_000 * QTY_MICRO_SCALE,
            target_delta_qty_micro=10 * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    t0 = 1_650_000_000_000_000_000
    for k in range(2):
        ts = t0 + k * 86_400_000_000_000
        w_full.step(bar_s, decision_ts_ns=ts, open_ts_ns=ts + 1000, close_ts_ns=ts + 2000)
    snap_assets = [a.clone() for a in w_full.assets]
    snap_acc = w_full.account.clone()

    # Resume with config=None -> MUST restore seed=128256, env_id=7, step_idx=2!
    w_none = WorldStepperV3(
        snap_assets,
        snap_acc.cash_femto,
        config=None,
        bridge=native_bridge,
        initial_account=snap_acc,
    )
    assert w_none.config.world_seed == 128256 and w_none.config.env_id == 7
    assert w_none.step_idx == 2
    ts2 = t0 + 2 * 86_400_000_000_000
    rf = w_full.step(bar_s, decision_ts_ns=ts2, open_ts_ns=ts2 + 1000, close_ts_ns=ts2 + 2000)
    rn = w_none.step(bar_s, decision_ts_ns=ts2, open_ts_ns=ts2 + 1000, close_ts_ns=ts2 + 2000)
    assert rn.trades[0].philox_w0 == rf.trades[0].philox_w0
    assert rn.step_sha256 == rf.step_sha256

    # Mismatched explicit config against committed initial_account MUST fail closed ValueError!
    with pytest.raises(ValueError, match="checkpoint config mismatch"):
        WorldStepperV3(
            snap_assets,
            snap_acc.cash_femto,
            config=WorldStepperConfig(world_seed=999, env_id=7, backend="python"),
            initial_account=snap_acc,
        )


# --- #1694 Deterministic Hypothesis Bug-to-Property & Implicit-Invariant Suite ---


@settings(derandomize=True, max_examples=60, deadline=None, database=None)
@given(
    x_a=st.integers(min_value=0, max_value=34 * LN2_Q32),
    x_b=st.integers(min_value=0, max_value=34 * LN2_Q32),
)
def test_prop_exp_neg_q32_monotonic_1ulp_and_0bit_parity(
    native_bridge: V15NativeWorldSimBridge, x_a: int, x_b: int
) -> None:
    """Property (P0-1): exp_neg_q32 is globally monotone, <= 1 ULP, and 0-bit C++20==Python."""
    lo, hi = (x_a, x_b) if x_a <= x_b else (x_b, x_a)
    v_lo_p, v_hi_p = exp_neg_q32_py(lo), exp_neg_q32_py(hi)
    v_lo_c, v_hi_c = native_bridge.exp_neg_q32(lo), native_bridge.exp_neg_q32(hi)
    assert v_lo_p == v_lo_c and v_hi_p == v_hi_c
    assert v_lo_c >= v_hi_c
    for x, got in ((lo, v_lo_c), (hi, v_hi_c)):
        ref = round(math.exp(-(x / Q32_ONE)) * Q32_ONE)
        assert abs(got - ref) <= 1


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    bad_val=st.one_of(
        st.integers(min_value=1 << 64, max_value=(1 << 66) + 99),
        st.integers(min_value=-(1 << 66) - 99, max_value=-(1 << 63) - 1),
    ),
    use_bool_l2=st.booleans(),
    bad_flag=st.integers(min_value=2, max_value=255),
)
def test_prop_wire_range_overflow_rollback_and_bool_flag_parity(
    native_bridge: V15NativeWorldSimBridge, bad_val: int, use_bool_l2: bool, bad_flag: int
) -> None:
    """Property (P0-3 + 4B-P1-2): Out-of-range wire ints & non-{0,1} flags fail identically."""
    a0 = [AssetStateV3Py(asset_uid=0x9001, qty_micro=0, market_id=V15_MARKET_US_EQ)]
    acc0 = AccountStateV3Py(cash_femto=100_000 * FEMTO_SCALE, nav_femto=100_000 * FEMTO_SCALE)
    cfg = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=110, close_ts_ns=120)
    bar_bad = [BarInputV3Py(open_px_i64=bad_val, bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN)]
    st_p, ap, accp, _ = step_world_v3_py(cfg, a0, bar_bad, acc0)
    st_c, ac, accc, _, _ = native_bridge.step_world_v3(cfg, a0, bar_bad, acc0)
    assert st_p == V15_SIM_ARITH_OVERFLOW and st_c == V15_SIM_ARITH_OVERFLOW
    assert ap == a0 and ac == a0 and accp == acc0 and accc == acc0

    cfg_bad_flag = StepConfigV3Py(
        decision_ts_ns=100, open_ts_ns=110, close_ts_ns=120, strict_depl_overflow=bad_flag
    )
    bar_plain = [
        BarInputV3Py(
            open_px_i64=50 * PRICE_TICK_SCALE,
            close_px_i64=50 * PRICE_TICK_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    st_fp, _, _, _ = step_world_v3_py(cfg_bad_flag, a0, bar_plain, acc0)
    st_fc, _, _, _, _ = native_bridge.step_world_v3(cfg_bad_flag, a0, bar_plain, acc0)
    assert st_fp == V15_SIM_INVALID_ARGUMENT and st_fc == V15_SIM_INVALID_ARGUMENT

    bar_ok = [
        BarInputV3Py(
            open_px_i64=50 * PRICE_TICK_SCALE,
            close_px_i64=50 * PRICE_TICK_SCALE,
            has_book_l2=use_bool_l2,  # type: ignore[arg-type]
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    bks_p = [FlatBookL2Py()]
    bks_c = [FlatBookL2Py()]
    st_p2, ap2, accp2, trp2 = step_world_v3_py(cfg, a0, bar_ok, acc0, bks_p)
    st_c2, ac2, accc2, trc2, dc2 = native_bridge.step_world_v3(cfg, a0, bar_ok, acc0, bks_c)
    assert st_p2 == V15_SIM_OK and st_c2 == V15_SIM_OK
    assert sha256_state_digest_py(ap2, accp2, trp2, bks_p) == dc2


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    base_id=st.integers(min_value=10, max_value=5000),
    unseen_low=st.integers(min_value=1, max_value=9),
    init_qty=st.sampled_from([0, 1, -1]),
)
def test_prop_dividend_idempotence_and_non_suppression(
    native_bridge: V15NativeWorldSimBridge, base_id: int, unseen_low: int, init_qty: int
) -> None:
    """Property (P0-4 + 3B-P1-2): Replay is idempotent for flat/long/short; lower IDs credit."""
    a_py = [
        AssetStateV3Py(
            asset_uid=0x9002,
            qty_micro=init_qty * QTY_MICRO_SCALE,
            last_valid_mark_px_i64=100 * PRICE_TICK_SCALE,
            market_id=V15_MARKET_US_EQ,
        )
    ]
    a_cc = [a.clone() for a in a_py]
    init_nav = (1000 + init_qty * 100) * FEMTO_SCALE
    acc_py = AccountStateV3Py(cash_femto=1000 * FEMTO_SCALE, nav_femto=init_nav)
    acc_cc = acc_py.clone()
    bar_ex = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=95 * PRICE_TICK_SCALE,
            close_px_i64=95 * PRICE_TICK_SCALE,
            dividend_px_i64=5 * PRICE_TICK_SCALE,
            ex_corp_event_id=base_id,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    c0 = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=110, close_ts_ns=120, step_idx=0)
    st_p, a_py, acc_py, tr_p = step_world_v3_py(c0, a_py, bar_ex, acc_py)
    st_c, a_cc, acc_cc, tr_c, dc = native_bridge.step_world_v3(c0, a_cc, bar_ex, acc_cc)
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert sha256_state_digest_py(a_py, acc_py, tr_p) == dc
    cash_1, recv_1 = acc_cc.cash_femto, acc_cc.receivable_femto

    # Replay same event_id -> exact idempotence on cash & receivables!
    c1 = StepConfigV3Py(decision_ts_ns=200, open_ts_ns=210, close_ts_ns=220, step_idx=1)
    st_p, a_py, acc_py, tr_p = step_world_v3_py(c1, a_py, bar_ex, acc_py)
    st_c, a_cc, acc_cc, tr_c, dc = native_bridge.step_world_v3(c1, a_cc, bar_ex, acc_cc)
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert sha256_state_digest_py(a_py, acc_py, tr_p) == dc
    assert acc_cc.cash_femto == cash_1 and acc_cc.receivable_femto == recv_1

    # Distinct unseen lower ID (< base_id) MUST still apply cleanly!
    bar_low = [
        BarInputV3Py(
            prev_close_px_i64=95 * PRICE_TICK_SCALE,
            open_px_i64=93 * PRICE_TICK_SCALE,
            close_px_i64=93 * PRICE_TICK_SCALE,
            dividend_px_i64=2 * PRICE_TICK_SCALE,
            ex_corp_event_id=unseen_low,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    c2 = StepConfigV3Py(decision_ts_ns=300, open_ts_ns=310, close_ts_ns=320, step_idx=2)
    st_p, a_py, acc_py, tr_p = step_world_v3_py(c2, a_py, bar_low, acc_py)
    st_c, a_cc, acc_cc, tr_c, dc = native_bridge.step_world_v3(c2, a_cc, bar_low, acc_cc)
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert sha256_state_digest_py(a_py, acc_py, tr_p) == dc
    if init_qty > 0:
        assert acc_cc.receivable_femto == recv_1 + 2 * FEMTO_SCALE
    elif init_qty < 0:
        assert acc_cc.cash_femto == cash_1 - 2 * FEMTO_SCALE
    else:
        assert acc_cc.receivable_femto == 0 and a_cc[0].corp_event_history_count == 2


@settings(derandomize=True, max_examples=50, deadline=None, database=None)
@given(
    ts1=st.integers(min_value=-1_388_534_400_000_000_000, max_value=1_703_980_800_000_000_000),
    dt_fwd=st.integers(min_value=1, max_value=10_000_000_000),
)
def test_prop_book_pre1970_to_2023_monotonicity_and_future_slot_rejection(
    native_bridge: V15NativeWorldSimBridge, ts1: int, dt_fwd: int
) -> None:
    """Property (2B-P0-4 + 4B-P1-1): Fresh book accepts [1926..2023]; backwards fails atomically."""
    bk_p = FlatBookL2Py()
    bk_c = bk_p.clone()
    st_p, _, _ = book_query_and_deplete_level_py(
        bk_p, 1, 100 * PRICE_TICK_SCALE, 500 * QTY_MICRO_SCALE, ts1, Q32_ONE, 10
    )
    st_c, _, _ = native_bridge.book_query_and_deplete(
        bk_c, 1, 100 * PRICE_TICK_SCALE, 500 * QTY_MICRO_SCALE, ts1, Q32_ONE, 10
    )
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK and bk_p == bk_c and bk_c.last_ts_ns == ts1

    # Forward timestamp succeeds and advances last_ts_ns
    ts2 = ts1 + dt_fwd
    st_p2, _, _ = book_query_and_deplete_level_py(
        bk_p, 1, 100 * PRICE_TICK_SCALE, 500 * QTY_MICRO_SCALE, ts2, Q32_ONE, 10
    )
    st_c2, _, _ = native_bridge.book_query_and_deplete(
        bk_c, 1, 100 * PRICE_TICK_SCALE, 500 * QTY_MICRO_SCALE, ts2, Q32_ONE, 10
    )
    assert st_p2 == V15_SIM_OK and st_c2 == V15_SIM_OK and bk_p == bk_c and bk_c.last_ts_ns == ts2

    # Backwards timestamp fails closed with zero mutation!
    snap = bk_c.clone()
    st_pb, _, _ = book_query_and_deplete_level_py(
        bk_p, 1, 100 * PRICE_TICK_SCALE, 500 * QTY_MICRO_SCALE, ts1, Q32_ONE, 5
    )
    st_cb, _, _ = native_bridge.book_query_and_deplete(
        bk_c, 1, 100 * PRICE_TICK_SCALE, 500 * QTY_MICRO_SCALE, ts1, Q32_ONE, 5
    )
    assert st_pb == V15_SIM_INVALID_ARGUMENT and st_cb == V15_SIM_INVALID_ARGUMENT
    assert bk_p == snap and bk_c == snap


@settings(derandomize=True, max_examples=50, deadline=None, database=None)
@given(
    px_int=st.integers(min_value=20, max_value=500),
    div_int=st.integers(min_value=1, max_value=600),
    halted_open=st.booleans(),
)
def test_prop_ex_date_missing_close_zero_phantom_return(
    native_bridge: V15NativeWorldSimBridge, px_int: int, div_int: int, halted_open: bool
) -> None:
    """Property (2B-P0-5): Ex-date missing close NEVER double-counts dividend (NAV conserved)."""
    a = [
        AssetStateV3Py(
            asset_uid=0x9005,
            qty_micro=1 * QTY_MICRO_SCALE,
            last_valid_mark_px_i64=px_int * PRICE_TICK_SCALE,
            market_id=V15_MARKET_US_EQ,
        )
    ]
    nav0 = (1000 + px_int) * FEMTO_SCALE
    acc = AccountStateV3Py(cash_femto=1000 * FEMTO_SCALE, nav_femto=nav0)
    open_px = 0 if halted_open else max(0, (px_int - div_int) * PRICE_TICK_SCALE)
    bar = [
        BarInputV3Py(
            prev_close_px_i64=px_int * PRICE_TICK_SCALE,
            open_px_i64=open_px,
            close_px_i64=0,
            dividend_px_i64=div_int * PRICE_TICK_SCALE,
            ex_corp_event_id=905,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    cfg = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=110, close_ts_ns=120)
    st_p, ap, accp, trp = step_world_v3_py(cfg, a, bar, acc)
    st_c, ac, accc, trc, dc = native_bridge.step_world_v3(cfg, a, bar, acc)
    assert st_p == st_c
    if div_int >= px_int:
        assert st_c == V15_SIM_UNVALUED_HOLDING
    else:
        assert st_c == V15_SIM_OK
        assert sha256_state_digest_py(ap, accp, trp) == dc
        assert accc.nav_femto == nav0  # Exact 0 phantom return!


@settings(derandomize=True, max_examples=80, deadline=None, database=None)
@given(
    tp=st.one_of(
        st.floats(min_value=1e-6, max_value=10.0, allow_nan=False, allow_infinity=False),
        st.integers(min_value=1 << 53, max_value=(1 << 54) + 50),
    ),
    sl=st.one_of(
        st.floats(min_value=1e-6, max_value=10.0, allow_nan=False, allow_infinity=False),
        st.integers(min_value=1 << 53, max_value=(1 << 54) + 50),
    ),
    min_r=st.one_of(
        st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
        st.builds(Fraction, st.integers((1 << 54) - 4, (1 << 54) + 4), st.just(1 << 54)),
    ),
)
def test_prop_triple_barrier_exact_rational_floor(
    tp: int | float, sl: int | float, min_r: float | Fraction
) -> None:
    """Property (P0-8): Exact Fraction floor/inequality with ZERO float64 narrowing."""
    min_r_q = min_r if isinstance(min_r, Fraction) else Fraction(min_r)
    if min_r_q < Fraction(1, 1):
        with pytest.raises(ValueError, match="triple-barrier floor"):
            RiskEnvelopeLaw.validate_triple_barrier_policy(
                tp_pct=tp, sl_pct=sl, min_reward_risk_ratio=min_r
            )
    else:
        dec = RiskEnvelopeLaw.validate_triple_barrier_policy(
            tp_pct=tp, sl_pct=sl, min_reward_risk_ratio=min_r
        )
        assert dec.approved is (Fraction(tp) >= Fraction(sl) * min_r_q)


def test_pass5b2_all_8_closures_exact_witnesses(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """Pass 5B-2 exact witnesses: P0-8, 5B-P0-1, 3B-P1-2, 2B-P1-5, 4B-P1-2, 5B-P1-1/2, 5B-P2-1."""
    from decimal import Decimal

    from mars_titan.v15.rl_worlds.exact_math_py import (
        CORP_EV_FLAG_EX_FLAT,
        CORP_EV_FLAG_PAY_SETTLED,
        CorpEventRecordPy,
        _make_auto_corp_event_id_py,
    )

    # 1) P0-8: Exact int/Fraction/Decimal without float64 narrowing
    d_int = RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=2**53, sl_pct=2**53 + 1)
    assert d_int.approved is False and d_int.reason == "ASYMMETRIC_BARRIER_R_BELOW_MIN"
    d_ws = WorldStepperV3.validate_barrier_envelope(tp_pct=2**53, sl_pct=2**53 + 1)
    assert d_ws.approved is False
    d_dec = RiskEnvelopeLaw.validate_triple_barrier_policy(
        tp_pct=Decimal("1.00000000000000000001"), sl_pct=Decimal("1.00000000000000000002")
    )
    assert d_dec.approved is False
    with pytest.raises(ValueError, match="triple-barrier floor"):
        RiskEnvelopeLaw.validate_triple_barrier_policy(
            tp_pct=2, sl_pct=1, min_reward_risk_ratio=Fraction(2**54 - 1, 2**54)
        )

    # 2) 5B-P0-1: Same-bar ex_corp_event_id=0 + pay_corp_event_id=auto_id settles on FIRST bar
    t_open = 1_700_000_000_000_000_000
    div_px = 1 * PRICE_TICK_SCALE
    auto_id = _make_auto_corp_event_id_py(t_open, div_px, 0)
    a0 = [
        AssetStateV3Py(
            asset_uid=0x5B01,
            qty_micro=QTY_MICRO_SCALE,
            last_valid_mark_px_i64=50 * PRICE_TICK_SCALE,
            market_id=V15_MARKET_US_EQ,
        )
    ]
    acc0 = AccountStateV3Py(cash_femto=100 * FEMTO_SCALE, nav_femto=150 * FEMTO_SCALE)
    cfg = StepConfigV3Py(decision_ts_ns=t_open - 1000, open_ts_ns=t_open, close_ts_ns=t_open + 1000)
    bar_same = [
        BarInputV3Py(
            open_px_i64=50 * PRICE_TICK_SCALE,
            close_px_i64=50 * PRICE_TICK_SCALE,
            dividend_px_i64=div_px,
            ex_corp_event_id=0,
            pay_dividend_px_i64=div_px,
            pay_corp_event_id=auto_id,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    stp, ap, accp, trp = step_world_v3_py(cfg, a0, bar_same, acc0)
    stc, ac, accc, trc, dc = native_bridge.step_world_v3(cfg, a0, bar_same, acc0)
    assert stp == V15_SIM_OK and stc == V15_SIM_OK
    assert sha256_state_digest_py(ap, accp, trp) == dc
    assert accc.cash_femto == 101 * FEMTO_SCALE and accc.receivable_femto == 0
    # Replay changes ZERO state!
    cfg2 = StepConfigV3Py(
        decision_ts_ns=t_open + 2000,
        open_ts_ns=t_open + 3000,
        close_ts_ns=t_open + 4000,
        step_idx=1,
    )
    stp2, ap2, accp2, trp2 = step_world_v3_py(cfg2, ap, bar_same, accp)
    stc2, ac2, accc2, trc2, dc2 = native_bridge.step_world_v3(cfg2, ac, bar_same, accc)
    assert stp2 == V15_SIM_OK and stc2 == V15_SIM_OK
    assert sha256_state_digest_py(ap2, accp2, trp2) == dc2
    assert accc2.cash_femto == 101 * FEMTO_SCALE and accc2.receivable_femto == 0

    # 3) 3B-P1-2: [1,1] + resident 3..66 + incoming 2 -> cascades to [1,66] in C++20 & Python!
    a_gap = AssetStateV3Py(
        asset_uid=0x5B02,
        market_id=V15_MARKET_US_EQ,
        settled_range_lo=1,
        settled_range_hi=1,
        settled_range_ccy=0,
        corp_event_history_count=64,
    )
    for j in range(64):
        a_gap.corp_event_history[j] = CorpEventRecordPy(
            corp_event_id=3 + j,
            currency_id=0,
            kind_flags=CORP_EV_FLAG_EX_FLAT | CORP_EV_FLAG_PAY_SETTLED,
        )
    acc_g = AccountStateV3Py(cash_femto=1000 * FEMTO_SCALE, nav_femto=1000 * FEMTO_SCALE)
    cfg_g = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=200, close_ts_ns=300)
    bar_100 = [
        BarInputV3Py(
            open_px_i64=50 * PRICE_TICK_SCALE,
            close_px_i64=50 * PRICE_TICK_SCALE,
            dividend_px_i64=PRICE_TICK_SCALE,
            ex_corp_event_id=100,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    assert step_world_v3_py(cfg_g, [a_gap], bar_100, acc_g)[0] == V15_SIM_DEPL_TABLE_OVERFLOW
    assert (
        native_bridge.step_world_v3(cfg_g, [a_gap], bar_100, acc_g)[0]
        == V15_SIM_DEPL_TABLE_OVERFLOW
    )
    bar_2 = [
        BarInputV3Py(
            open_px_i64=50 * PRICE_TICK_SCALE,
            close_px_i64=50 * PRICE_TICK_SCALE,
            dividend_px_i64=PRICE_TICK_SCALE,
            ex_corp_event_id=2,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    st_gp, a_gp, acc_gp, tr_gp = step_world_v3_py(cfg_g, [a_gap], bar_2, acc_g)
    st_gc, a_gc, acc_gc, tr_gc, d_gc = native_bridge.step_world_v3(cfg_g, [a_gap], bar_2, acc_g)
    assert st_gp == V15_SIM_OK and st_gc == V15_SIM_OK
    assert sha256_state_digest_py(a_gp, acc_gp, tr_gp) == d_gc
    assert a_gc[0].settled_range_lo == 1 and a_gc[0].settled_range_hi == 66
    assert a_gc[0].corp_event_history_count == 0

    # 4) 2B-P1-5: Excess attainable_gross_cap with attainable_asset_cap=None fails closed!
    rules_cn = InstitutionalMarketRules.for_cn(
        cn_mode="long_only", gross_floor=0.65, gross_limit=1.00, pos_cap=0.05
    )
    eng = ExecutionMicrostructureEngine(rules_cn)
    w_hold = torch.zeros((1, 20), dtype=torch.float32)
    w_hold[0, 0] = 0.05
    st_excess = ExecutionState(
        weights=w_hold.clone(),
        sellable_inventory=w_hold.clone(),
        locked_buy_inventory=torch.zeros_like(w_hold),
        carryover_queue=torch.zeros_like(w_hold),
        transient_impact_traces=torch.zeros_like(w_hold),
        permanent_impact_traces=torch.zeros_like(w_hold),
        ssr_countdown=torch.zeros_like(w_hold),
        delisted_permanently=torch.zeros_like(w_hold),
        last_day_int=torch.tensor([1], dtype=torch.long),
        equity=torch.ones(1),
        peak_equity=torch.ones(1),
        hedge_weight=torch.zeros(1),
        attainable_gross_cap=torch.tensor([0.30]),
        attainable_asset_cap=None,
    )
    with pytest.raises(
        ValueError, match="attainable_asset_cap required when attainable_gross_cap exceeds held"
    ):
        eng.execute_step(
            st_excess,
            w_hold.clone(),
            sigma_phys=torch.full_like(w_hold, 0.02),
            adv_phys=torch.full_like(w_hold, 5e8),
            asset_mask=torch.ones_like(w_hold),
            realized_return=torch.zeros_like(w_hold),
            halt_mask=torch.ones_like(w_hold),
            day_int=torch.tensor([2], dtype=torch.long),
        )

    # 5) 4B-P1-2: strict_depl_overflow=2 rejected in C++20, Python, & WorldStepperV3
    with pytest.raises(ValueError, match="strict_depl_overflow"):
        WorldStepperV3(
            a0,
            100 * FEMTO_SCALE,
            config=WorldStepperConfig(strict_depl_overflow=2, backend="python"),  # type: ignore[arg-type]
        )

    # 6) 5B-P1-1 & 5B-P1-2: Zero-fill at t=0 commits has_committed_ts=1 -> rejects t=-1;
    # backdated book_purge_crossed_overflow fails closed with zero mutation!
    bk_py = FlatBookL2Py(last_ts_ns=0)
    bk_cc = bk_py.clone()
    assert (
        book_query_and_deplete_level_py(
            bk_py, 1, 100 * PRICE_TICK_SCALE, 500, 0, Q32_ONE, 0, False
        )[0]
        == V15_SIM_OK
    )
    assert (
        native_bridge.book_query_and_deplete(
            bk_cc, 1, 100 * PRICE_TICK_SCALE, 500, 0, Q32_ONE, 0, False
        )[0]
        == V15_SIM_OK
    )
    assert bk_py.has_committed_ts == 1 and bk_cc.has_committed_ts == 1
    assert (
        book_query_and_deplete_level_py(
            bk_py, 1, 100 * PRICE_TICK_SCALE, 500, -1, Q32_ONE, 10, False
        )[0]
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        native_bridge.book_query_and_deplete(
            bk_cc, 1, 100 * PRICE_TICK_SCALE, 500, -1, Q32_ONE, 10, False
        )[0]
        == V15_SIM_INVALID_ARGUMENT
    )
    for bk in (bk_py, bk_cc):
        bk.overflow_shadow_depl_i64[1] = 250
        bk.overflow_ts_ns[1] = 100
        bk.extreme_px_i64[1] = 100 * PRICE_TICK_SCALE
        bk.last_ts_ns = 100
    assert (
        book_purge_crossed_overflow_py(bk_py, 200 * PRICE_TICK_SCALE, 50)
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        native_bridge.book_purge_crossed_overflow(bk_cc, 200 * PRICE_TICK_SCALE, 50)
        == V15_SIM_INVALID_ARGUMENT
    )
    assert bk_py.overflow_shadow_depl_i64[1] == 250 and bk_cc.overflow_shadow_depl_i64[1] == 250
    assert book_purge_crossed_overflow_py(bk_py, 200 * PRICE_TICK_SCALE, 150) == V15_SIM_OK
    assert (
        native_bridge.book_purge_crossed_overflow(bk_cc, 200 * PRICE_TICK_SCALE, 150) == V15_SIM_OK
    )
    assert bk_py == bk_cc and bk_cc.overflow_shadow_depl_i64[1] == 0 and bk_cc.last_ts_ns == 150

    # 7) 5B-P2-1: Preserve explicit config.pnl_horizons alongside committed initial_account
    w1 = WorldStepperV3(
        a0,
        100 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=77, env_id=2, backend="python"),
    )
    w1.step(bar_same, decision_ts_ns=t_open - 1000, open_ts_ns=t_open, close_ts_ns=t_open + 1000)
    custom_cfg = WorldStepperConfig(
        world_seed=77, env_id=2, backend="python", pnl_horizons=(1, 3, 7)
    )
    w2 = WorldStepperV3(
        [a.clone() for a in w1.assets],
        w1.account.cash_femto,
        config=custom_cfg,
        initial_account=w1.account.clone(),
    )
    assert w2.config.pnl_horizons == (1, 3, 7)


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    t0=st.sampled_from([-315_619_200_000_000_000, -1, 0, 1_700_000_000_000_000_000]),
    dt_back=st.integers(min_value=1, max_value=10_000),
    dt_fwd=st.integers(min_value=0, max_value=10_000),
)
def test_prop_book_epoch0_commitment_and_purge_monotonicity(
    native_bridge: V15NativeWorldSimBridge, t0: int, dt_back: int, dt_fwd: int
) -> None:
    """Property (5B-P1-1 + 5B-P1-2): Committed zero-fill locks ts; backdated purge fails closed."""
    bk_py = FlatBookL2Py(last_ts_ns=0)
    bk_cc = bk_py.clone()
    st_p = book_query_and_deplete_level_py(
        bk_py, 1, 100 * PRICE_TICK_SCALE, 500, t0, Q32_ONE, 0, False
    )[0]
    st_c = native_bridge.book_query_and_deplete(
        bk_cc, 1, 100 * PRICE_TICK_SCALE, 500, t0, Q32_ONE, 0, False
    )[0]
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert bk_py == bk_cc and bk_cc.has_committed_ts == 1 and bk_cc.last_ts_ns == t0

    assert (
        book_purge_crossed_overflow_py(bk_py, 200 * PRICE_TICK_SCALE, t0 - dt_back)
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        native_bridge.book_purge_crossed_overflow(bk_cc, 200 * PRICE_TICK_SCALE, t0 - dt_back)
        == V15_SIM_INVALID_ARGUMENT
    )
    assert bk_py == bk_cc and bk_cc.last_ts_ns == t0

    assert book_purge_crossed_overflow_py(bk_py, 200 * PRICE_TICK_SCALE, t0 + dt_fwd) == V15_SIM_OK
    assert (
        native_bridge.book_purge_crossed_overflow(bk_cc, 200 * PRICE_TICK_SCALE, t0 + dt_fwd)
        == V15_SIM_OK
    )
    assert bk_py == bk_cc and bk_cc.last_ts_ns == t0 + dt_fwd and bk_cc.has_committed_ts == 1


def test_pass6b2_all_10_closures_exact_witnesses(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """Pass 6B-2 exact witnesses: P0-8, 6B-P0-1, 3B-P1-2, 2B-P1-5, 4B-P1-2, 5B-P1-2, 6B-P1/2."""
    import numpy as np

    from mars_titan.v15.rl_worlds.exact_math_py import (
        CORP_EV_FLAG_EX_LONG,
        CORP_EV_FLAG_PAY_SETTLED,
        U64_MAX,
        CorpEventRecordPy,
        isqrt_muldiv_u256_py,
        make_depl_key,
    )

    # 1) P0-8: Fraction(np.int64) normalized to plain Python int + huge finite ints (10**400)
    f_np_tp = Fraction(np.int64(3), 2**62)
    f_np_sl = Fraction(np.int64(9), 2**62)
    dec_np = RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=f_np_tp, sl_pct=f_np_sl)
    assert dec_np.approved is False and dec_np.reason == "ASYMMETRIC_BARRIER_R_BELOW_MIN"
    with pytest.raises(ValueError, match="triple-barrier floor"):
        RiskEnvelopeLaw.validate_triple_barrier_policy(
            tp_pct=2, sl_pct=1, min_reward_risk_ratio=Fraction(np.int64(2**62 - 1), 2**62)
        )
    dec_huge_eq = RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=10**400, sl_pct=10**400)
    assert dec_huge_eq.approved is True and dec_huge_eq.reward_risk_ratio == 1.0
    dec_huge_lt = RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=10**400, sl_pct=10**400 + 1)
    assert dec_huge_lt.approved is False

    # 2) 6B-P0-1: Non-bool allow_v15_selective_abstention="False" rejected fail-closed TypeError!
    with pytest.raises(TypeError, match="strict bool"):
        InstitutionalMarketRules(
            gross_floor=0.0,
            hard_gross_floor_min=0.0,
            allow_v15_selective_abstention="False",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="strict bool"):
        AntiRewardHackingConfig(
            gross_floor=0.0,
            hard_gross_floor_min=0.0,
            allow_v15_selective_abstention="False",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="strict bool"):
        AntiRewardHackingConfig(
            gross_floor=0.0,
            hard_gross_floor_min=0.0,
            allow_v15_selective_abstention=1,  # type: ignore[arg-type]
        )

    # 3) 3B-P1-2: [1,1] + resident 3..66 (64 full) + 1 share + same-bar ex=pay=2 -> [1,66]!
    a_full = AssetStateV3Py(
        asset_uid=0x6B01,
        market_id=V15_MARKET_US_EQ,
        qty_micro=QTY_MICRO_SCALE,
        last_valid_mark_px_i64=50 * PRICE_TICK_SCALE,
        settled_range_lo=1,
        settled_range_hi=1,
        settled_range_ccy=0,
        corp_event_history_count=64,
    )
    for j in range(64):
        a_full.corp_event_history[j] = CorpEventRecordPy(
            corp_event_id=3 + j,
            currency_id=0,
            kind_flags=CORP_EV_FLAG_EX_LONG | CORP_EV_FLAG_PAY_SETTLED,
        )
    acc0 = AccountStateV3Py(cash_femto=1000 * FEMTO_SCALE, nav_femto=1050 * FEMTO_SCALE)
    cfg = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=200, close_ts_ns=300)
    bar_same2 = [
        BarInputV3Py(
            open_px_i64=50 * PRICE_TICK_SCALE,
            close_px_i64=50 * PRICE_TICK_SCALE,
            dividend_px_i64=PRICE_TICK_SCALE,
            ex_corp_event_id=2,
            pay_dividend_px_i64=PRICE_TICK_SCALE,
            pay_corp_event_id=2,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    st_p, ap, accp, trp = step_world_v3_py(cfg, [a_full], bar_same2, acc0)
    st_c, ac, accc, trc, dc = native_bridge.step_world_v3(cfg, [a_full], bar_same2, acc0)
    assert st_p == V15_SIM_OK and st_c == V15_SIM_OK
    assert sha256_state_digest_py(ap, accp, trp) == dc
    assert ac[0].settled_range_lo == 1 and ac[0].settled_range_hi == 66
    assert ac[0].corp_event_history_count == 0
    assert accc.cash_femto == 1001 * FEMTO_SCALE and accc.receivable_femto == 0

    # 4) 2B-P1-5: Empty universe (0 assets) + scalar 0.10 AND FP64 excess .0312510001 vs .03125!
    rules_cn = InstitutionalMarketRules.for_cn(
        cn_mode="long_only", gross_floor=0.65, gross_limit=1.00, pos_cap=0.05
    )
    eng = ExecutionMicrostructureEngine(rules_cn)
    w0 = torch.zeros((1, 0), dtype=torch.float32)
    st_empty = ExecutionState(
        weights=w0,
        sellable_inventory=w0,
        locked_buy_inventory=w0,
        carryover_queue=w0,
        transient_impact_traces=w0,
        permanent_impact_traces=w0,
        ssr_countdown=w0,
        delisted_permanently=w0,
        last_day_int=torch.tensor([1], dtype=torch.long),
        equity=torch.ones(1),
        peak_equity=torch.ones(1),
        hedge_weight=torch.zeros(1),
        attainable_gross_cap=torch.tensor([0.10]),
        attainable_asset_cap=None,
    )
    with pytest.raises(ValueError, match="attainable_asset_cap required"):
        eng.execute_step(
            st_empty,
            w0,
            sigma_phys=w0,
            adv_phys=w0,
            asset_mask=w0,
            realized_return=w0,
            day_int=torch.tensor([2], dtype=torch.long),
        )
    w_fp32 = torch.zeros((1, 4), dtype=torch.float32)
    w_fp32[0, 0] = 0.03125
    st_fp64_excess = ExecutionState(
        weights=w_fp32.clone(),
        sellable_inventory=w_fp32.clone(),
        locked_buy_inventory=torch.zeros_like(w_fp32),
        carryover_queue=torch.zeros_like(w_fp32),
        transient_impact_traces=torch.zeros_like(w_fp32),
        permanent_impact_traces=torch.zeros_like(w_fp32),
        ssr_countdown=torch.zeros_like(w_fp32),
        delisted_permanently=torch.zeros_like(w_fp32),
        last_day_int=torch.tensor([1], dtype=torch.long),
        equity=torch.ones(1),
        peak_equity=torch.ones(1),
        hedge_weight=torch.zeros(1),
        attainable_gross_cap=torch.tensor([0.0312510001], dtype=torch.float64),
        attainable_asset_cap=None,
    )
    with pytest.raises(ValueError, match="attainable_asset_cap required"):
        eng.execute_step(
            st_fp64_excess,
            w_fp32.clone(),
            sigma_phys=torch.full_like(w_fp32, 0.02),
            adv_phys=torch.full_like(w_fp32, 5e8),
            asset_mask=torch.ones_like(w_fp32),
            realized_return=torch.zeros_like(w_fp32),
            day_int=torch.tensor([2], dtype=torch.long),
        )

    # 5) 4B-P1-2: isqrt_muldiv_u256_py rejects round_nearest=2 & post-construction mutation=2!
    assert isqrt_muldiv_u256_py(16, 0, 1, round_nearest=2) == (V15_SIM_INVALID_ARGUMENT, 0)
    assert native_bridge.isqrt_muldiv_u256(16, 0, 1, round_nearest=2) == (
        V15_SIM_INVALID_ARGUMENT,
        0,
    )
    w_mut = WorldStepperV3(
        [AssetStateV3Py(asset_uid=0x6B05, market_id=V15_MARKET_US_EQ)],
        100 * FEMTO_SCALE,
        config=WorldStepperConfig(backend="python"),
    )
    w_mut.config.strict_depl_overflow = 2  # type: ignore[assignment]
    with pytest.raises(ValueError, match="strict_depl_overflow"):
        w_mut.step(bar_same2, decision_ts_ns=100, open_ts_ns=200, close_ts_ns=300)

    # 6) 5B-P1-2: Signed int64 overflow in pure-Python book_purge_crossed_overflow_py!
    bk_ok = FlatBookL2Py()
    assert book_purge_crossed_overflow_py(bk_ok, 100, 1 << 63) == V15_SIM_ARITH_OVERFLOW
    assert native_bridge.book_purge_crossed_overflow(bk_ok, 100, 1 << 63) == V15_SIM_ARITH_OVERFLOW
    assert book_purge_crossed_overflow_py(bk_ok, 100, -(1 << 63) - 1) == V15_SIM_ARITH_OVERFLOW

    # 7) 6B-P1-1: Negative depleted_qty rejected fail-closed in C++20 & Python!
    bk_neg = FlatBookL2Py()
    bk_neg.depl_key[0] = make_depl_key(1, 100 * PRICE_TICK_SCALE)
    bk_neg.depl_qty_i64[0] = -1
    bk_neg.depl_ts_ns[0] = 0
    assert (
        book_query_and_deplete_level_py(bk_neg, 1, 100 * PRICE_TICK_SCALE, 100, 0, Q32_ONE, 0)[0]
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        native_bridge.book_query_and_deplete(bk_neg, 1, 100 * PRICE_TICK_SCALE, 100, 0, Q32_ONE, 0)[
            0
        ]
        == V15_SIM_INVALID_ARGUMENT
    )
    assert book_purge_crossed_overflow_py(bk_neg, 100 * PRICE_TICK_SCALE, 0) == (
        V15_SIM_INVALID_ARGUMENT
    )
    assert native_bridge.book_purge_crossed_overflow(bk_neg, 100 * PRICE_TICK_SCALE, 0) == (
        V15_SIM_INVALID_ARGUMENT
    )
    a_plain = [AssetStateV3Py(asset_uid=0x6B06, market_id=V15_MARKET_US_EQ)]
    assert step_world_v3_py(cfg, a_plain, bar_same2, acc0, [bk_neg])[0] == V15_SIM_INVALID_ARGUMENT
    assert (
        native_bridge.step_world_v3(cfg, a_plain, bar_same2, acc0, [bk_neg])[0]
        == V15_SIM_INVALID_ARGUMENT
    )

    # 8) 6B-P2-2: Relist when listing_epoch_id == U64_MAX fails closed V15_SIM_ARITH_OVERFLOW!
    a_max_ep = [
        AssetStateV3Py(
            asset_uid=0x6B07,
            market_id=V15_MARKET_US_EQ,
            delisted_permanently=1,
            listing_epoch_id=U64_MAX,
        )
    ]
    bar_relist = [
        BarInputV3Py(
            open_px_i64=50 * PRICE_TICK_SCALE,
            close_px_i64=50 * PRICE_TICK_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            allow_relist=1,
        )
    ]
    assert step_world_v3_py(cfg, a_max_ep, bar_relist, acc0)[0] == V15_SIM_ARITH_OVERFLOW
    assert native_bridge.step_world_v3(cfg, a_max_ep, bar_relist, acc0)[0] == V15_SIM_ARITH_OVERFLOW

    # 9) 6B-P2-3: V14 positional order preserved in AntiRewardHackingConfig(0.65, 0.001)!
    cfg_pos = AntiRewardHackingConfig(0.65, 0.001)
    assert cfg_pos.gross_floor == 0.65
    assert cfg_pos.tol == 0.001
    assert cfg_pos.allow_v15_selective_abstention is False


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    num_a=st.integers(min_value=1, max_value=10_000),
    num_b=st.integers(min_value=1, max_value=10_000),
    neg_depl=st.integers(min_value=-1_000_000, max_value=-1),
    bad_rn=st.integers(min_value=2, max_value=255),
    big_exp=st.integers(min_value=50, max_value=410),
)
def test_prop_pass6b2_numpy_fraction_huge_int_and_negative_depl_invariants(
    native_bridge: V15NativeWorldSimBridge,
    num_a: int,
    num_b: int,
    neg_depl: int,
    bad_rn: int,
    big_exp: int,
) -> None:
    """Property (P0-8 + 4B-P1-2 + 6B-P1-1): NumPy Fraction, 10**410 ints, neg depl, invalid rn."""
    import numpy as np

    from mars_titan.v15.rl_worlds.exact_math_py import isqrt_muldiv_u256_py, make_depl_key

    # NumPy int64 Fraction never overflows int64 cross-product!
    f_tp = Fraction(np.int64(num_a), 2**62)
    f_sl = Fraction(np.int64(num_b), 2**62)
    dec = RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=f_tp, sl_pct=f_sl)
    assert dec.approved is (num_a >= num_b)

    # Huge finite int powers never raise OverflowError!
    scale = 10**big_exp
    dec_big = RiskEnvelopeLaw.validate_triple_barrier_policy(
        tp_pct=num_a * scale, sl_pct=num_b * scale
    )
    assert dec_big.approved is (num_a >= num_b)

    # Negative book depletion ALWAYS rejected identically in C++20 & Python!
    bk = FlatBookL2Py()
    bk.depl_key[0] = make_depl_key(1, 100 * PRICE_TICK_SCALE)
    bk.depl_qty_i64[0] = neg_depl
    bk.depl_ts_ns[0] = 0
    assert (
        book_query_and_deplete_level_py(bk, 1, 100 * PRICE_TICK_SCALE, 100, 0, Q32_ONE, 0)[0]
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        native_bridge.book_query_and_deplete(bk, 1, 100 * PRICE_TICK_SCALE, 100, 0, Q32_ONE, 0)[0]
        == V15_SIM_INVALID_ARGUMENT
    )

    # Invalid round_nearest in [2..255] rejected identically in C++20 & Python!
    assert isqrt_muldiv_u256_py(16, 0, 1, round_nearest=bad_rn) == (V15_SIM_INVALID_ARGUMENT, 0)
    assert native_bridge.isqrt_muldiv_u256(16, 0, 1, round_nearest=bad_rn) == (
        V15_SIM_INVALID_ARGUMENT,
        0,
    )


def test_pass7b_rl_all_13_closures_exact_witnesses(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """Pass 7B-RL exact witnesses: P0-8, 7B-P0-1, 6B-P0-1, 3B-P1-2, 2B-P1-5, 5B/6B/7B-P1 & P2."""
    import struct

    import numpy as np

    from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
        CausalDROFlowConfig,
        CausalDROFlowExecutionPolicy,
        InstitutionalAntiRewardHackingAuditor,
        InstitutionalEnvConfig,
        InstitutionalMultiRegimeRLEnv,
        build_synthetic_institutional_tape,
        run_institutional_rl_rollout,
    )
    from mars_titan.v15.rl_worlds.exact_math_py import (
        I64_MIN,
        I128_MAX,
        book_peek_effective_level_py,
        isqrt_muldiv_u256_py,
        make_depl_key,
        philox4x32_10_world_py,
    )

    # 1) P0-8: np.longdouble rejected fail-closed + TP=SL=2**1024 zero ZeroDivisionError!
    with pytest.raises(TypeError, match="Extended-precision|binary64|Unsupported"):
        RiskEnvelopeLaw.validate_triple_barrier_policy(
            tp_pct=np.longdouble(2**53) + np.longdouble(1),  # type: ignore[arg-type]
            sl_pct=np.longdouble(2**53) + np.longdouble(2),  # type: ignore[arg-type]
        )
    dec_1024 = RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=2**1024, sl_pct=2**1024)
    assert dec_1024.approved is True and dec_1024.reward_risk_ratio == 1.0
    dec_1024_lt = RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=2**1024, sl_pct=2**1024 + 1)
    assert dec_1024_lt.approved is False

    # 2) 7B-P0-1: Non-finite attainable_gross_floor [0.65, 0.65, 0.65, NaN] MUST FAIL audit!
    rules_us = InstitutionalMarketRules.for_us()
    aud = InstitutionalAntiRewardHackingAuditor(AntiRewardHackingConfig())
    trace_nan_att = {
        "gross_returns": torch.zeros((4, 1)),
        "net_returns_1x": torch.zeros((4, 1)),
        "net_returns_2x": torch.zeros((4, 1)),
        "net_returns_3x": torch.zeros((4, 1)),
        "total_cost_1x": torch.zeros((4, 1)),
        "gross_exposure": torch.zeros((4, 1)),  # Zero realized exposure!
        "projected_gross_exposure": torch.full((4, 1), 0.70),
        "attainable_gross_floor": torch.tensor([[0.65], [0.65], [0.65], [float("nan")]]),
        "post_proj_violation_rate": torch.zeros(4),
        "max_participation_realized": torch.zeros((4, 1)),
        "turnover": torch.zeros((4, 1)),
    }
    rep_nan = aud.audit_rollout_trace(trace_nan_att, rules=rules_us)
    assert rep_nan["nan_count"] >= 1
    assert rep_nan["realized_gross_floor_pass"] is False
    assert rep_nan["all_invariants_pass"] is False

    # 3) 6B-P0-1 residual: Unpickled/mutated rules.allow_v15_selective_abstention="False" rejected
    # in BOTH audit_rollout_trace AND run_audited_rollout (even with explicit auditor!)
    bad_rules = InstitutionalMarketRules.for_us()
    object.__setattr__(bad_rules, "allow_v15_selective_abstention", "False")
    with pytest.raises(TypeError, match="strict bool"):
        aud.audit_rollout_trace(trace_nan_att, rules=bad_rules)
    tape_us = build_synthetic_institutional_tape(
        market="US", t_steps=8, n_assets=8, n_families=5, seed=7
    )
    env_bad = InstitutionalMultiRegimeRLEnv(
        tape_us, InstitutionalEnvConfig(rules=bad_rules, episode_len=2)
    )
    pol_bad = CausalDROFlowExecutionPolicy(
        CausalDROFlowConfig(
            state_dim=env_bad.state_dim,
            asset_feat_dim=env_bad.asset_feat_dim,
            rules=rules_us,
            hidden_dim=16,
            asset_hidden_dim=16,
        )
    )
    with pytest.raises(TypeError, match="strict bool"):
        run_institutional_rl_rollout(env_bad, pol_bad, batch_size=1, auditor=aud)

    # 4) 3B-P1-2: Same-bar immediate ex+pay credits cash directly even at receivable == I128_MAX-1
    a_maxr = [
        AssetStateV3Py(
            asset_uid=0x7B01,
            qty_micro=QTY_MICRO_SCALE,
            last_valid_mark_px_i64=50 * PRICE_TICK_SCALE,
            market_id=V15_MARKET_US_EQ,
        )
    ]
    acc_maxr = AccountStateV3Py(
        cash_femto=-100 * FEMTO_SCALE,
        receivable_femto=I128_MAX - 1,
    )
    cfg = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=200, close_ts_ns=300)
    bar_77 = [
        BarInputV3Py(
            open_px_i64=50 * PRICE_TICK_SCALE,
            close_px_i64=50 * PRICE_TICK_SCALE,
            dividend_px_i64=PRICE_TICK_SCALE,
            ex_corp_event_id=77,
            pay_dividend_px_i64=PRICE_TICK_SCALE,
            pay_corp_event_id=77,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    stp, ap, accp, trp = step_world_v3_py(cfg, a_maxr, bar_77, acc_maxr)
    stc, ac, accc, trc, dc = native_bridge.step_world_v3(cfg, a_maxr, bar_77, acc_maxr)
    assert stp == V15_SIM_OK and stc == V15_SIM_OK
    assert sha256_state_digest_py(ap, accp, trp) == dc
    assert accc.cash_femto == -99 * FEMTO_SCALE and accc.receivable_femto == I128_MAX - 1

    # 5) 2B-P1-5: Non-finite attainable_gross_cap (+inf/-inf/NaN) raises ValueError even n_assets==0
    eng_cn = ExecutionMicrostructureEngine(InstitutionalMarketRules.for_cn())
    w0 = torch.zeros((1, 0), dtype=torch.float32)
    for bad_cap in (float("inf"), float("-inf"), float("nan")):
        st_nf = ExecutionState(
            weights=w0,
            sellable_inventory=w0,
            locked_buy_inventory=w0,
            carryover_queue=w0,
            transient_impact_traces=w0,
            permanent_impact_traces=w0,
            ssr_countdown=w0,
            delisted_permanently=w0,
            last_day_int=torch.tensor([1], dtype=torch.long),
            equity=torch.ones(1),
            peak_equity=torch.ones(1),
            hedge_weight=torch.zeros(1),
            attainable_gross_cap=torch.tensor([bad_cap]),
            attainable_asset_cap=None,
        )
        with pytest.raises(ValueError, match="must be finite"):
            eng_cn.execute_step(
                st_nf,
                w0,
                sigma_phys=w0,
                adv_phys=w0,
                asset_mask=w0,
                realized_return=w0,
                day_int=torch.tensor([2], dtype=torch.long),
            )

    # 6) 5B-P1-2: Standalone book helpers reject out-of-i64 slot timestamps with ARITH_OVERFLOW!
    bk_ovf = FlatBookL2Py()
    bk_ovf.depl_ts_ns[0] = 1 << 63
    assert book_purge_crossed_overflow_py(bk_ovf, 100, 0) == V15_SIM_ARITH_OVERFLOW
    assert native_bridge.book_purge_crossed_overflow(bk_ovf, 100, 0) == V15_SIM_ARITH_OVERFLOW
    assert (
        book_query_and_deplete_level_py(bk_ovf, 1, 100, 100, 0, Q32_ONE, 0)[0]
        == V15_SIM_ARITH_OVERFLOW
    )
    assert (
        native_bridge.book_query_and_deplete(bk_ovf, 1, 100, 100, 0, Q32_ONE, 0)[0]
        == V15_SIM_ARITH_OVERFLOW
    )

    # 7) 6B-P1-1: Direct peek rejects negative depletion (-1, NOT 100!) & matching step check order
    bk_neg = FlatBookL2Py()
    bk_neg.depl_key[0] = make_depl_key(1, 100 * PRICE_TICK_SCALE)
    bk_neg.depl_qty_i64[0] = -1
    bk_neg.depl_ts_ns[0] = 0
    assert book_peek_effective_level_py(bk_neg, 1, 100 * PRICE_TICK_SCALE, 100, 0, Q32_ONE) == -1
    bar_i64min = [
        BarInputV3Py(
            open_px_i64=50 * PRICE_TICK_SCALE,
            close_px_i64=50 * PRICE_TICK_SCALE,
            target_delta_qty_micro=I64_MIN,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    a_p = [AssetStateV3Py(asset_uid=0x7B02, market_id=V15_MARKET_US_EQ)]
    acc_p = AccountStateV3Py(cash_femto=100 * FEMTO_SCALE)
    st_neg_py = step_world_v3_py(cfg, a_p, bar_i64min, acc_p, [bk_neg])[0]
    st_neg_cc = native_bridge.step_world_v3(cfg, a_p, bar_i64min, acc_p, [bk_neg])[0]
    assert st_neg_py == st_neg_cc == V15_SIM_INVALID_ARGUMENT

    # 8) 7B-P1-1: Wire-width bounds in standalone isqrt_muldiv_u256_py & philox4x32_10_world_py
    assert isqrt_muldiv_u256_py(0, 1 << 32, 1) == (V15_SIM_ARITH_OVERFLOW, 0)
    assert native_bridge.isqrt_muldiv_u256(0, 1 << 32, 1) == (V15_SIM_ARITH_OVERFLOW, 0)
    with pytest.raises(OverflowError):
        philox4x32_10_world_py(1, 0, 1 << 32, 7, 1, 0)
    with pytest.raises(OverflowError):
        native_bridge.philox4x32_10_world(1, 0, 1 << 32, 7, 1, 0)

    # 9) 7B-P1-2: Exact IEEE-754 signed-zero bit parity on DD64 mul
    sz_py = DD64Py.mul(DD64Py(2.0**-1074, -0.0), DD64Py(0.75, -0.0))
    sz_cc = native_bridge.dd64_mul(DD64Py(2.0**-1074, -0.0), DD64Py(0.75, -0.0))
    assert struct.pack("<d", sz_py.hi) == struct.pack("<d", sz_cc.hi)
    assert struct.pack("<d", sz_py.lo) == struct.pack("<d", sz_cc.lo) == struct.pack("<d", -0.0)

    # 10) 7B-P1-3: CN_A sell re-floors to whole 100-share lots after max_part_qty_micro=1
    a_cn = [
        AssetStateV3Py(
            asset_uid=0x7B03,
            market_id=V15_MARKET_CN_A,
            board_type=V15_CN_BOARD_MAIN,
            lot_size_micro=100 * QTY_MICRO_SCALE,
            odd_lot_exit=1,
            qty_micro=200 * QTY_MICRO_SCALE,
            sellable_start_micro=200 * QTY_MICRO_SCALE,
            last_valid_mark_px_i64=10 * PRICE_TICK_SCALE,
        )
    ]
    bar_cn_cap = [
        BarInputV3Py(
            prev_close_px_i64=10 * PRICE_TICK_SCALE,
            open_px_i64=10 * PRICE_TICK_SCALE,
            close_px_i64=10 * PRICE_TICK_SCALE,
            target_delta_qty_micro=-100 * QTY_MICRO_SCALE,
            max_part_qty_micro=1,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            new_session_day=1,
        )
    ]
    stp_cn, ap_cn, accp_cn, trp_cn = step_world_v3_py(cfg, a_cn, bar_cn_cap, acc_p)
    stc_cn, ac_cn, accc_cn, trc_cn, dc_cn = native_bridge.step_world_v3(
        cfg, a_cn, bar_cn_cap, acc_p
    )
    assert stp_cn == V15_SIM_OK and stc_cn == V15_SIM_OK
    assert sha256_state_digest_py(ap_cn, accp_cn, trp_cn) == dc_cn
    assert trc_cn[0].exec_qty_micro == 0 and ac_cn[0].qty_micro == 200 * QTY_MICRO_SCALE

    # 11) 7B-P2-1: Exact V14 positional field order preserved in InstitutionalMarketRules!
    r_pos = InstitutionalMarketRules("US", "long_only", "next_open_vwap", 0.5, 0.65, 1.0)
    assert r_pos.gross_floor == 0.65 and r_pos.gross_limit == 1.0
    assert r_pos.allow_v15_selective_abstention is False


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    cap_micro=st.integers(min_value=1, max_value=250 * QTY_MICRO_SCALE),
    bit_exp=st.integers(min_value=1020, max_value=1400),
    s_a=st.sampled_from([-0.0, 0.0, 2.0**-1074, -(2.0**-1074)]),
    s_b=st.sampled_from([-0.0, 0.0, 0.75, -0.75]),
)
def test_prop_pass7b_dd64_signed_zero_cn_sell_cap_and_exact_display(
    native_bridge: V15NativeWorldSimBridge,
    cap_micro: int,
    bit_exp: int,
    s_a: float,
    s_b: float,
) -> None:
    """Property (P0-8 + 7B-P1-2 + 7B-P1-3): 2**1020..1400 display, DD64 signed-0 bits, CN lot."""
    import struct

    # P0-8: Powers 2**1020..2**1400 NEVER raise ZeroDivisionError or OverflowError!
    v = 1 << bit_exp
    d_eq = RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=v, sl_pct=v)
    assert d_eq.approved is True and d_eq.reward_risk_ratio == 1.0
    d_lt = RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=v, sl_pct=v + 1)
    assert d_lt.approved is False

    # 7B-P1-2: DD64 mul preserves exact IEEE-754 bit patterns across signed zeros & subnormals!
    da = DD64Py(s_a, -0.0)
    db = DD64Py(s_b, -0.0)
    m_py = DD64Py.mul(da, db)
    m_cc = native_bridge.dd64_mul(da, db)
    assert struct.pack("<d", m_py.hi) == struct.pack("<d", m_cc.hi)
    assert struct.pack("<d", m_py.lo) == struct.pack("<d", m_cc.lo)

    # 7B-P1-3: CN_A sell from 300 settled shares under ANY max_part_qty_micro is ALWAYS a multiple
    # of 100-share board lot (0, 100, or 200 shares), 0-bit identical in C++20 & Python!
    lot = 100 * QTY_MICRO_SCALE
    a_cn = [
        AssetStateV3Py(
            asset_uid=0x7B99,
            market_id=V15_MARKET_CN_A,
            board_type=V15_CN_BOARD_MAIN,
            lot_size_micro=lot,
            odd_lot_exit=1,
            qty_micro=300 * QTY_MICRO_SCALE,
            sellable_start_micro=300 * QTY_MICRO_SCALE,
            last_valid_mark_px_i64=10 * PRICE_TICK_SCALE,
        )
    ]
    bar = [
        BarInputV3Py(
            prev_close_px_i64=10 * PRICE_TICK_SCALE,
            open_px_i64=10 * PRICE_TICK_SCALE,
            close_px_i64=10 * PRICE_TICK_SCALE,
            target_delta_qty_micro=-250 * QTY_MICRO_SCALE,
            max_part_qty_micro=cap_micro,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            new_session_day=1,
        )
    ]
    cfg = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=200, close_ts_ns=300)
    acc0 = AccountStateV3Py(cash_femto=100 * FEMTO_SCALE)
    stp, ap, accp, trp = step_world_v3_py(cfg, a_cn, bar, acc0)
    stc, ac, accc, trc, dc = native_bridge.step_world_v3(cfg, a_cn, bar, acc0)
    assert stp == V15_SIM_OK and stc == V15_SIM_OK
    assert sha256_state_digest_py(ap, accp, trp) == dc
    assert (abs(trc[0].exec_qty_micro) % lot) == 0


@settings(derandomize=True, max_examples=20, deadline=None, database=None)
@given(
    world_seed=st.integers(min_value=1, max_value=100_000),
    env_id=st.integers(min_value=0, max_value=255),
    split_k=st.integers(min_value=1, max_value=3),
)
def test_prop_checkpoint_resume_config_none_0bit_equivariance(
    native_bridge: V15NativeWorldSimBridge, world_seed: int, env_id: int, split_k: int
) -> None:
    """Property (P1-1 + 4B-P1-2): Resume with config=None yields 0-bit identical continuation."""
    a0 = [AssetStateV3Py(asset_uid=0x9012, qty_micro=0, market_id=V15_MARKET_US_EQ)]
    cfg = WorldStepperConfig(world_seed=world_seed, env_id=env_id, backend="verify_parity")
    w_full = WorldStepperV3(a0, 500_000 * FEMTO_SCALE, config=cfg, bridge=native_bridge)
    bar = [
        BarInputV3Py(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=101 * PRICE_TICK_SCALE,
            adv_micro=5_000_000 * QTY_MICRO_SCALE,
            target_delta_qty_micro=5 * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    t0 = 1_650_000_000_000_000_000
    for k in range(split_k):
        ts = t0 + k * 86_400_000_000_000
        w_full.step(bar, decision_ts_ns=ts, open_ts_ns=ts + 1000, close_ts_ns=ts + 2000)

    w_res = WorldStepperV3(
        [a.clone() for a in w_full.assets],
        w_full.account.cash_femto,
        config=None,
        bridge=native_bridge,
        initial_account=w_full.account.clone(),
    )
    assert w_res.step_idx == split_k
    assert w_res.config.world_seed == world_seed and w_res.config.env_id == env_id
    for k in range(split_k, split_k + 2):
        ts = t0 + k * 86_400_000_000_000
        rf = w_full.step(bar, decision_ts_ns=ts, open_ts_ns=ts + 1000, close_ts_ns=ts + 2000)
        rr = w_res.step(bar, decision_ts_ns=ts, open_ts_ns=ts + 1000, close_ts_ns=ts + 2000)
        assert rr.step_idx == rf.step_idx == k
        assert rr.trades[0].philox_w0 == rf.trades[0].philox_w0
        assert rr.step_sha256 == rf.step_sha256


def test_pass8b_rl_all_12_closures_exact_witnesses(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """Pass 8B-RL: Exact witnesses for ALL 12 surgical closures (1 P0 + 8 P1 + 3 P2)."""
    import struct
    from fractions import Fraction
    from pathlib import Path

    from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
        AntiRewardHackingConfig,
        ExecutionMicrostructureEngine,
        InstitutionalAntiRewardHackingAuditor,
        InstitutionalMarketRules,
    )
    from mars_titan.v15.rl_worlds.exact_math_py import (
        U64_MAX,
        V15_CN_BOARD_STAR,
        V15_EXEC_PARTIAL_CAP,
        book_peek_effective_level_py,
        book_purge_crossed_overflow_py,
        book_query_and_deplete_level_py,
    )
    from mars_titan.v15.rl_worlds.exchange_laws import _safe_float_display

    # 1) 8B-P0-1: Negative attainable_gross_floor entry MUST fail realized_gross_floor_pass!
    us_rules = InstitutionalMarketRules("US")
    aud = InstitutionalAntiRewardHackingAuditor(AntiRewardHackingConfig(gross_floor=0.65))
    t_len, bsz = 4, 1
    clean_trace = {
        "gross_returns": torch.full((t_len, bsz), 0.01),
        "net_returns_1x": torch.full((t_len, bsz), 0.009),
        "net_returns_2x": torch.full((t_len, bsz), 0.008),
        "net_returns_3x": torch.full((t_len, bsz), 0.007),
        "total_cost_1x": torch.full((t_len, bsz), 0.001),
        "turnover": torch.full((t_len, bsz), 0.1),
        "gross_exposure": torch.zeros((t_len, bsz)),
        "projected_gross_exposure": torch.full((t_len, bsz), 0.65),
        "attainable_gross_floor": torch.tensor([[0.65], [0.65], [0.65], [-0.66]]),
        "post_proj_violation_rate": torch.zeros((t_len,)),
        "max_participation_realized": torch.zeros((t_len, bsz)),
        "pacing_throttled_vol": torch.zeros((t_len, bsz)),
    }
    rep_neg_att = aud.audit_rollout_trace(clean_trace, rules=us_rules)
    assert rep_neg_att["realized_gross_floor_pass"] is False
    assert rep_neg_att["gross_floor_pass"] is False
    assert rep_neg_att["all_invariants_pass"] is False

    # 2) 8B-P1-1: NaN/Inf in net_returns_2x, net_returns_3x, or turnover MUST fail audit!
    base_good = {
        "gross_returns": torch.full((t_len, bsz), 0.01),
        "net_returns_1x": torch.full((t_len, bsz), 0.009),
        "net_returns_2x": torch.full((t_len, bsz), 0.008),
        "net_returns_3x": torch.full((t_len, bsz), 0.007),
        "total_cost_1x": torch.full((t_len, bsz), 0.001),
        "turnover": torch.full((t_len, bsz), 0.1),
        "gross_exposure": torch.full((t_len, bsz), 0.65),
        "projected_gross_exposure": torch.full((t_len, bsz), 0.65),
        "attainable_gross_floor": torch.full((t_len, bsz), 0.65),
        "post_proj_violation_rate": torch.zeros((t_len,)),
        "max_participation_realized": torch.zeros((t_len, bsz)),
        "pacing_throttled_vol": torch.zeros((t_len, bsz)),
    }
    assert aud.audit_rollout_trace(base_good, rules=us_rules)["all_invariants_pass"] is True
    for bad_key in ("net_returns_2x", "net_returns_3x", "turnover"):
        tr_bad = {k: v.clone() for k, v in base_good.items()}
        tr_bad[bad_key][1, 0] = float("nan")
        rep_bad = aud.audit_rollout_trace(tr_bad, rules=us_rules)
        assert rep_bad["nan_count"] >= 1
        assert rep_bad["all_invariants_pass"] is False

    # 3) 2B-P1-5: n_assets == 0 with initialized (B, 0) attainable_asset_cap still fails closed on
    #    non-finite, negative, or positive (> 0 held) attainable_gross_cap!
    eng = ExecutionMicrostructureEngine(us_rules)
    empty_t = torch.zeros((1, 0))
    for bad_cap in (float("inf"), float("nan"), -0.25, 0.50):
        st0 = eng.init_state(1, 0)
        assert st0.attainable_asset_cap is not None and st0.attainable_asset_cap.shape == (1, 0)
        st0.attainable_gross_cap = torch.tensor([bad_cap])
        with pytest.raises(ValueError):
            eng.execute_step(
                st0,
                empty_t,
                sigma_phys=empty_t,
                adv_phys=empty_t,
                asset_mask=empty_t,
                realized_return=empty_t,
            )

    # 4) 5B-P1-2: Overlong/short FlatBookL2Py arrays rejected identically in Python & C++ bridge!
    bk_overlong = FlatBookL2Py()
    bk_overlong.depl_qty_i64.append(-1)
    assert (
        book_purge_crossed_overflow_py(bk_overlong, 100 * PRICE_TICK_SCALE, 1000)
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        native_bridge.book_purge_crossed_overflow(bk_overlong, 100 * PRICE_TICK_SCALE, 1000)
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        book_query_and_deplete_level_py(
            bk_overlong, 1, 100 * PRICE_TICK_SCALE, 100, 1000, Q32_ONE, 10
        )[0]
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        native_bridge.book_query_and_deplete(
            bk_overlong, 1, 100 * PRICE_TICK_SCALE, 100, 1000, Q32_ONE, 10
        )[0]
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        book_peek_effective_level_py(bk_overlong, 1, 100 * PRICE_TICK_SCALE, 100, 1000, Q32_ONE)
        == -1
    )

    # 5) 6B-P1-1: book_peek_effective_level_py returns literal -1 (NOT +1 INVALID_ARGUMENT)
    bk_neg = FlatBookL2Py()
    bk_neg.depl_key[0] = make_depl_key(1, 100 * PRICE_TICK_SCALE)
    bk_neg.depl_qty_i64[0] = -1
    peek_val = book_peek_effective_level_py(bk_neg, 1, 100 * PRICE_TICK_SCALE, 100, 0, Q32_ONE)
    assert peek_val == -1 and peek_val != V15_SIM_INVALID_ARGUMENT

    # 6) 7B-P1-1: Huge 5000-digit integer NEVER triggers CPython 4300-digit str ValueError!
    huge = 10**5000
    assert isqrt_muldiv_u256_py(1, huge, 1) == (V15_SIM_ARITH_OVERFLOW, 0)
    assert native_bridge.isqrt_muldiv_u256(1, huge, 1) == (V15_SIM_ARITH_OVERFLOW, 0)
    with pytest.raises(OverflowError):
        philox4x32_10_world_py(huge, 0, 0, 1, 0, 0)
    with pytest.raises(OverflowError):
        native_bridge.philox4x32_10_world(huge, 0, 0, 1, 0, 0)

    # 7) 8B-P1-2: DD64Py.two_prod(2^1023, 2.0) bit-exact with C++20 std::fma (+inf, -inf, NOT NaN!)
    tp_py = DD64Py.two_prod(2.0**1023, 2.0)
    tp_cc = native_bridge.dd64_two_prod(2.0**1023, 2.0)
    assert (
        struct.pack("<d", tp_py.hi)
        == struct.pack("<d", tp_cc.hi)
        == struct.pack("<d", float("inf"))
    )
    assert (
        struct.pack("<d", tp_py.lo)
        == struct.pack("<d", tp_cc.lo)
        == struct.pack("<d", float("-inf"))
    )

    # 8) 8B-P1-3 + 8B-P2-2: STAR sell capped below min_order=200 => 0 fill + dirty slots zeroed!
    a_star = AssetStateV3Py(
        asset_uid=0x8B03,
        market_id=V15_MARKET_CN_A,
        board_type=V15_CN_BOARD_STAR,
        lot_size_micro=1 * QTY_MICRO_SCALE,
        min_order_micro=200 * QTY_MICRO_SCALE,
        odd_lot_exit=1,
        qty_micro=300 * QTY_MICRO_SCALE,
        sellable_start_micro=300 * QTY_MICRO_SCALE,
        last_valid_mark_px_i64=10 * PRICE_TICK_SCALE,
    )
    # Dirty inactive history[count:] and inactive div_receivables[0]
    a_star.corp_event_history_count = 0
    a_star.corp_event_history[0].corp_event_id = 0xDEAD
    a_star.corp_event_history[0].currency_id = 99
    a_star.corp_event_history[0].kind_flags = 7
    a_star.div_receivables[0].corp_event_id = 0
    a_star.div_receivables[0].ex_qty_micro = 777
    bar_star = [
        BarInputV3Py(
            prev_close_px_i64=10 * PRICE_TICK_SCALE,
            open_px_i64=10 * PRICE_TICK_SCALE,
            close_px_i64=10 * PRICE_TICK_SCALE,
            target_delta_qty_micro=-250 * QTY_MICRO_SCALE,
            max_part_qty_micro=100 * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            new_session_day=1,
        )
    ]
    cfg = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=200, close_ts_ns=300)
    acc0 = AccountStateV3Py(cash_femto=1000 * FEMTO_SCALE)
    stp, ap, accp, trp = step_world_v3_py(cfg, [a_star], bar_star, acc0)
    stc, ac, accc, trc, dc = native_bridge.step_world_v3(cfg, [a_star], bar_star, acc0)
    assert stp == V15_SIM_OK and stc == V15_SIM_OK
    assert sha256_state_digest_py(ap, accp, trp) == dc
    assert trp[0].exec_qty_micro == 0 and trc[0].exec_qty_micro == 0
    assert trp[0].reason == V15_EXEC_PARTIAL_CAP and trc[0].reason == V15_EXEC_PARTIAL_CAP
    assert ap[0] == ac[0]
    assert ap[0].corp_event_history[0].corp_event_id == 0
    assert ap[0].div_receivables[0].ex_qty_micro == 0

    # 9) 8B-P1-4: exp_neg_q32_py enforces exact uint64 wire domain matching bridge.exp_neg_q32!
    for bad_x in (-1, U64_MAX + 1, True, 10**5000):
        with pytest.raises(OverflowError):
            exp_neg_q32_py(bad_x)  # type: ignore[arg-type]
        with pytest.raises(OverflowError):
            native_bridge.exp_neg_q32(bad_x)  # type: ignore[arg-type]

    # 10) 8B-P2-1: _safe_float_display exact finite float across full binary64 range!
    assert _safe_float_display(Fraction(1 << 1020, 1)) == 2.0**1020
    assert _safe_float_display(Fraction(1, 1 << 1020)) == 2.0**-1020
    assert _safe_float_display(Fraction(1 << 1023, 1)) == 2.0**1023
    assert _safe_float_display(Fraction(1 << 1024, 1)) == float("inf")
    assert _safe_float_display(Fraction(-(1 << 1024), 1)) == float("-inf")

    # 11) 8B-P2-3: Research doc row aligned with tested dynamic-N/pre-1970 simulation.cpp v2
    doc_path = (
        Path(__file__).resolve().parents[2]
        / "docs/research/memoria_investigacion_2_v15_beyond_sota.md"
    )
    doc_text = doc_path.read_text(encoding="utf-8")
    assert "SURGICAL V2 HARDENING" in doc_text and "N >= 10,370" in doc_text


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    cap_shares=st.integers(min_value=1, max_value=350),
    odd_exit=st.sampled_from([0, 1]),
    a_val=st.sampled_from([2.0**1023, -(2.0**1023), 2.0**1022, 1.7e308, -0.0, 0.0, 1.5]),
    b_val=st.sampled_from([2.0, -2.0, 4.0, 0.5, -0.0, 0.0, float("inf"), float("-inf")]),
    bit_exp=st.integers(min_value=1000, max_value=1074),
    neg_att=st.floats(min_value=-10.0, max_value=-1e-4, allow_nan=False, allow_infinity=False),
)
def test_prop_pass8b_rl_invariants(
    native_bridge: V15NativeWorldSimBridge,
    cap_shares: int,
    odd_exit: int,
    a_val: float,
    b_val: float,
    bit_exp: int,
    neg_att: float,
) -> None:
    """Property (#1694 + Pass 8B-RL): STAR min_order, DD64 overflow FMA, display, & neg att fail."""
    import math
    import struct
    from fractions import Fraction

    from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
        AntiRewardHackingConfig,
        InstitutionalAntiRewardHackingAuditor,
        InstitutionalMarketRules,
    )
    from mars_titan.v15.rl_worlds.exact_math_py import V15_CN_BOARD_STAR
    from mars_titan.v15.rl_worlds.exchange_laws import _safe_float_display

    # 8B-P1-3: CN_A STAR sell (lot=1, min_order=200, sellable=300) ALWAYS executes 0 or >=200!
    a_star = [
        AssetStateV3Py(
            asset_uid=0x8B99,
            market_id=V15_MARKET_CN_A,
            board_type=V15_CN_BOARD_STAR,
            lot_size_micro=1 * QTY_MICRO_SCALE,
            min_order_micro=200 * QTY_MICRO_SCALE,
            odd_lot_exit=odd_exit,
            qty_micro=300 * QTY_MICRO_SCALE,
            sellable_start_micro=300 * QTY_MICRO_SCALE,
            last_valid_mark_px_i64=10 * PRICE_TICK_SCALE,
        )
    ]
    bar = [
        BarInputV3Py(
            prev_close_px_i64=10 * PRICE_TICK_SCALE,
            open_px_i64=10 * PRICE_TICK_SCALE,
            close_px_i64=10 * PRICE_TICK_SCALE,
            target_delta_qty_micro=-250 * QTY_MICRO_SCALE,
            max_part_qty_micro=cap_shares * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            new_session_day=1,
        )
    ]
    cfg = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=200, close_ts_ns=300)
    acc0 = AccountStateV3Py(cash_femto=100 * FEMTO_SCALE)
    stp, ap, accp, trp = step_world_v3_py(cfg, a_star, bar, acc0)
    stc, ac, accc, trc, dc = native_bridge.step_world_v3(cfg, a_star, bar, acc0)
    assert stp == V15_SIM_OK and stc == V15_SIM_OK
    assert sha256_state_digest_py(ap, accp, trp) == dc
    ex_abs = abs(trc[0].exec_qty_micro)
    assert ex_abs == 0 or ex_abs >= 200 * QTY_MICRO_SCALE

    # 8B-P1-2: DD64 two_prod exact IEEE-754 parity incl. finite overflow -> (+inf, -inf)
    tp_py = DD64Py.two_prod(a_val, b_val)
    tp_cc = native_bridge.dd64_two_prod(a_val, b_val)
    if math.isnan(tp_cc.hi):
        assert math.isnan(tp_py.hi)
    else:
        assert struct.pack("<d", tp_py.hi) == struct.pack("<d", tp_cc.hi)
    if math.isnan(tp_cc.lo):
        assert math.isnan(tp_py.lo)
    else:
        assert struct.pack("<d", tp_py.lo) == struct.pack("<d", tp_cc.lo)

    # 8B-P2-1: _safe_float_display exact across 2**1000..2**1074
    v_hi = _safe_float_display(Fraction(1 << bit_exp, 1))
    v_lo = _safe_float_display(Fraction(1, 1 << bit_exp))
    if bit_exp <= 1023:
        assert v_hi == 2.0**bit_exp
    else:
        assert math.isinf(v_hi) and v_hi > 0.0
    assert v_lo == 2.0**-bit_exp

    # 8B-P0-1: ANY negative attainable_gross_floor entry fails audit unconditionally
    aud = InstitutionalAntiRewardHackingAuditor(AntiRewardHackingConfig(gross_floor=0.65))
    tr_neg = {
        "gross_returns": torch.full((4, 1), 0.01),
        "net_returns_1x": torch.full((4, 1), 0.009),
        "net_returns_2x": torch.full((4, 1), 0.008),
        "net_returns_3x": torch.full((4, 1), 0.007),
        "total_cost_1x": torch.full((4, 1), 0.001),
        "turnover": torch.full((4, 1), 0.1),
        "gross_exposure": torch.zeros((4, 1)),
        "projected_gross_exposure": torch.full((4, 1), 0.65),
        "attainable_gross_floor": torch.tensor([[0.65], [0.65], [0.65], [neg_att]]),
        "post_proj_violation_rate": torch.zeros((4,)),
        "max_participation_realized": torch.zeros((4, 1)),
        "pacing_throttled_vol": torch.zeros((4, 1)),
    }
    rep = aud.audit_rollout_trace(tr_neg, rules=InstitutionalMarketRules("US"))
    assert rep["realized_gross_floor_pass"] is False and rep["all_invariants_pass"] is False


def test_pass9b_rl_all_31_closures_exact_witnesses(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """Pass 9B-RL: Exact witnesses for ALL 31 closures (6 P0 + 21 P1 + 4 P2)."""
    from datetime import date
    from decimal import Decimal
    from pathlib import Path

    from mars_titan.models.titans.cross_asset_attention import _tiled_same_session_attention
    from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
        AntiRewardHackingConfig,
        ExecutionMicrostructureEngine,
        InstitutionalAntiRewardHackingAuditor,
        InstitutionalEnvConfig,
        InstitutionalMarketRules,
        InstitutionalMarketTape,
        InstitutionalMultiRegimeRLEnv,
        build_synthetic_institutional_tape,
    )
    from mars_titan.v15.rl_worlds.exact_math_py import (
        DividendReceivableSlotPy,
        book_peek_effective_level_py,
        build_v15_native_library,
        i128_to_wire,
        philox4x32_10_raw_py,
    )
    from mars_titan.v15.rl_worlds.exchange_laws import (
        CNAshareExchangeLaw,
        CryptoExchangeLaw,
        RiskEnvelopeLaw,
        USEquityExchangeLaw,
    )
    from mars_titan.v15.rl_worlds.world_stepper_v3 import MultiHorizonPnLTracker

    us_rules = InstitutionalMarketRules("US")
    aud = InstitutionalAntiRewardHackingAuditor(AntiRewardHackingConfig(gross_floor=0.65))

    def _base_trace(t_len: int = 4, bsz: int = 1) -> dict[str, torch.Tensor]:
        return {
            "gross_returns": torch.full((t_len, bsz), 0.01),
            "net_returns_1x": torch.full((t_len, bsz), 0.009),
            "net_returns_2x": torch.full((t_len, bsz), 0.008),
            "net_returns_3x": torch.full((t_len, bsz), 0.007),
            "total_cost_1x": torch.full((t_len, bsz), 0.001),
            "turnover": torch.full((t_len, bsz), 0.1),
            "gross_exposure": torch.full((t_len, bsz), 0.65),
            "projected_gross_exposure": torch.full((t_len, bsz), 0.65),
            "attainable_gross_floor": torch.full((t_len, bsz), 0.65),
            "post_proj_violation_rate": torch.zeros((t_len,)),
            "max_participation_realized": torch.zeros((t_len, bsz)),
            "pacing_throttled_vol": torch.zeros((t_len, bsz)),
        }

    # 1) 8B-P0-1: Negative FP64 -2**-160 attainable_gross_floor MUST fail BEFORE FP32 flush!
    tr_fp64 = _base_trace()
    tr_fp64["gross_exposure"] = torch.zeros((4, 1))
    tr_fp64["attainable_gross_floor"] = torch.full((4, 1), -(2.0**-160), dtype=torch.float64)
    rep_fp64 = aud.audit_rollout_trace(tr_fp64, rules=us_rules)
    assert rep_fp64["realized_gross_floor_pass"] is False
    assert rep_fp64["all_invariants_pass"] is False

    # 2) 9B-P0-1: Shape mismatch (4, 0) & extra singleton pooling dim (4, 1, 3) MUST fail!
    tr_empty_att = _base_trace()
    tr_empty_att["gross_exposure"] = torch.zeros((4, 1))
    tr_empty_att["attainable_gross_floor"] = torch.zeros((4, 0))
    assert aud.audit_rollout_trace(tr_empty_att, rules=us_rules)["all_invariants_pass"] is False
    tr_pool = _base_trace(4, 3)
    tr_pool["gross_exposure"] = torch.tensor([[[0.0, 1.0, 1.0]]] * 4)
    tr_pool["projected_gross_exposure"] = torch.full((4, 1, 3), 0.65)
    tr_pool["attainable_gross_floor"] = torch.full((4, 1, 3), 0.65)
    assert aud.audit_rollout_trace(tr_pool, rules=us_rules)["all_invariants_pass"] is False

    # 3) 9B-P0-2: Sealed tol=.05 with min_realized_gross_ratio=.10 (cutoff req=.0325) rejected!
    with pytest.raises(ValueError):
        AntiRewardHackingConfig(
            gross_floor=0.65,
            min_realized_gross_ratio=0.10,
            min_post_ramp_gross_ratio=0.10,
            tol=0.05,
        )

    # 4) 9B-P0-3: Dollar-neutral 2 liquid assets with pos_cap=.40 => feasible gross == 0.65!
    dn_rules = InstitutionalMarketRules("US", pos_cap=0.40, enforce_dollar_neutral=True)
    dn_eng = ExecutionMicrostructureEngine(dn_rules)
    st_dn = dn_eng.init_state(1, 2)
    _, info_dn = dn_eng.execute_step(
        st_dn,
        torch.tensor([[0.325, -0.325]]),
        sigma_phys=torch.full((1, 2), 0.02),
        adv_phys=torch.full((1, 2), 1e9),
        asset_mask=torch.ones((1, 2)),
        realized_return=torch.zeros((1, 2)),
    )
    assert float(info_dn["attainable_gross_floor"][0]) == pytest.approx(0.65, abs=1e-6)

    # 5) 9B-P0-4: Delisting with asset_mask == 0 MUST book terminal loss into equity (0.955)!
    dl_eng = ExecutionMicrostructureEngine(us_rules)
    st_dl = dl_eng.init_state(1, 1)
    st_dl.weights = torch.tensor([[0.05]])
    st_dl.sellable_inventory = torch.tensor([[0.05]])
    st_dl_next, info_dl = dl_eng.execute_step(
        st_dl,
        torch.zeros((1, 1)),
        sigma_phys=torch.full((1, 1), 0.02),
        adv_phys=torch.full((1, 1), 1e8),
        asset_mask=torch.zeros((1, 1)),
        realized_return=torch.zeros((1, 1)),
        delisting_mask=torch.ones((1, 1)),
        delisting_recovery=torch.tensor([[0.10]]),
    )
    assert float(info_dl["delisting_loss"][0]) == pytest.approx(0.045, abs=1e-6)
    assert float(info_dl["gross_return"][0]) == pytest.approx(-0.045, abs=1e-6)
    assert float(st_dl_next.equity[0]) == pytest.approx(0.955, abs=1e-5)

    # 6) 9B-P0-5: step_weights(..., advance_settlement_day=False) CANNOT settle same bar twice!
    tape_s = build_synthetic_institutional_tape(t_steps=8, n_assets=8, market="US", seed=7)
    env_s = InstitutionalMultiRegimeRLEnv(tape_s, InstitutionalEnvConfig(rules=us_rules))
    env_s.reset(batch_size=1)
    env_s.step_weights(torch.zeros((1, 8)), advance_settlement_day=False)
    with pytest.raises(ValueError, match="already settled"):
        env_s.step_weights(torch.zeros((1, 8)), advance_settlement_day=False)

    # 7) 5B-P1-2: Malformed 9-slot or 7-slot asset rollback preserves raw input without raising!
    cfg = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=200, close_ts_ns=300)
    acc0 = AccountStateV3Py(cash_femto=100 * FEMTO_SCALE)
    bar1 = [BarInputV3Py(open_px_i64=10 * PRICE_TICK_SCALE, close_px_i64=10 * PRICE_TICK_SCALE)]
    a9 = AssetStateV3Py(asset_uid=1)
    a9.div_receivables.append(DividendReceivableSlotPy())
    st9_p, out9_p, _, _ = step_world_v3_py(cfg, [a9], bar1, acc0)
    st9_c, out9_c, _, _, _ = native_bridge.step_world_v3(cfg, [a9], bar1, acc0)
    assert st9_p == st9_c == V15_SIM_INVALID_ARGUMENT
    assert len(out9_p[0].div_receivables) == 9 and len(out9_c[0].div_receivables) == 9
    a7 = AssetStateV3Py(asset_uid=2)
    a7.div_receivables.pop()
    st7_p, out7_p, _, _ = step_world_v3_py(cfg, [a7], bar1, acc0)
    st7_c, out7_c, _, _, _ = native_bridge.step_world_v3(cfg, [a7], bar1, acc0)
    assert st7_p == st7_c == V15_SIM_INVALID_ARGUMENT
    assert len(out7_p[0].div_receivables) == 7 and len(out7_c[0].div_receivables) == 7

    # 8) 9B-P1-1: Stricter of market rules & auditor config ALWAYS governs!
    aud_abs = InstitutionalAntiRewardHackingAuditor(
        AntiRewardHackingConfig(
            gross_floor=0.0, hard_gross_floor_min=0.0, allow_v15_selective_abstention=True
        )
    )
    tr_zero = _base_trace()
    tr_zero["gross_exposure"] = torch.zeros((4, 1))
    tr_zero["projected_gross_exposure"] = torch.zeros((4, 1))
    tr_zero["attainable_gross_floor"] = torch.full((4, 1), 0.65)
    rep_strict = aud_abs.audit_rollout_trace(tr_zero, rules=us_rules)
    assert rep_strict["v15_selective_abstention_authorized"] is False
    assert rep_strict["all_invariants_pass"] is False
    rules_90 = InstitutionalMarketRules("US", gross_floor=0.90)
    assert aud.audit_rollout_trace(_base_trace(), rules=rules_90)["all_invariants_pass"] is False

    # 9) 9B-P1-2: Stressed net_returns_2x/3x must reconcile against gross - k*cost!
    tr_3x = _base_trace()
    tr_3x["net_returns_3x"] = torch.full((4, 1), 0.10)
    assert aud.audit_rollout_trace(tr_3x, rules=us_rules)["net_le_gross_pass"] is False
    assert aud.audit_rollout_trace(tr_3x, rules=us_rules)["all_invariants_pass"] is False

    # 10) 9B-P1-3: Signed canceling post_proj_violation_rate [1, -1, 0, 0] MUST fail!
    tr_viol = _base_trace()
    tr_viol["post_proj_violation_rate"] = torch.tensor([1.0, -1.0, 0.0, 0.0])
    assert aud.audit_rollout_trace(tr_viol, rules=us_rules)["zero_leverage_violation_pass"] is False

    # 11) 9B-P1-4: NaN in delisting_loss or any of 5 blocked/capped-volume fields -> nan_count > 0!
    for key in (
        "delisting_loss",
        "t_plus_1_blocked_vol",
        "limit_blocked_vol",
        "halt_blocked_vol",
        "ssr_blocked_vol",
        "adv_capped_vol",
    ):
        tr_k = _base_trace()
        tr_k[key] = torch.tensor([[0.0], [float("nan")], [0.0], [0.0]])
        rep_k = aud.audit_rollout_trace(tr_k, rules=us_rules)
        assert rep_k["nan_count"] >= 1 and rep_k["all_invariants_pass"] is False

    # 12) 9B-P1-5: Valid zero-asset tape builds env cleanly & execute_step emits weights_projected!
    t0 = InstitutionalMarketTape(
        market="US",
        family_scores=torch.zeros((4, 0, 5)),
        realized_returns=torch.zeros((4, 0)),
        sigma_phys=torch.zeros((4, 0)),
        adv_phys=torch.zeros((4, 0)),
        asset_mask=torch.zeros((4, 0)),
        asset_uncertainty=torch.zeros((4, 0)),
        regime_features=torch.zeros((4, 6)),
        day_int=torch.arange(100, 104, dtype=torch.long),
    )
    env0 = InstitutionalMultiRegimeRLEnv(t0, InstitutionalEnvConfig(rules=us_rules))
    env0.reset(batch_size=1)
    _, _, _, info0 = env0.step_weights(torch.zeros((1, 0)))
    assert info0["weights_projected"].shape == (1, 0)

    # 13) 9B-P1-6: Tiled attention backward on 2049 equal FP32 2**28 scores => dv == 1.0 (NOT 2049)!
    n_big = 2049
    q_big = torch.full((1, n_big, 1), 2.0**14, dtype=torch.float32, requires_grad=True)
    k_big = torch.full((1, n_big, 1), 2.0**14, dtype=torch.float32, requires_grad=True)
    v_big = torch.ones((1, n_big, 1), dtype=torch.float32, requires_grad=True)
    y_big = _tiled_same_session_attention(q_big, k_big, v_big)
    y_big.sum().backward()
    assert v_big.grad is not None
    assert float(v_big.grad.abs().max()) == pytest.approx(1.0, rel=1e-4)

    # 14) 9B-P1-7 + 9B-P1-9: CN analytical fill clamped to 11.00 & reused step_idx rejected!
    a_cn = [
        AssetStateV3Py(
            asset_uid=0x9B07,
            market_id=V15_MARKET_CN_A,
            board_type=V15_CN_BOARD_MAIN,
            lot_size_micro=100 * QTY_MICRO_SCALE,
            odd_lot_exit=1,
        )
    ]
    b_cn = [
        BarInputV3Py(
            prev_close_px_i64=10 * PRICE_TICK_SCALE,
            open_px_i64=10_750_000_000,
            close_px_i64=10_900_000_000,
            adv_micro=1600 * QTY_MICRO_SCALE,
            sigma_q32=Q32_ONE // 8,
            target_delta_qty_micro=100 * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    cfg_ow = StepConfigV3Py(
        decision_ts_ns=100,
        open_ts_ns=200,
        close_ts_ns=300,
        ow_lambda_trans_q32=Q32_ONE,
        ow_lambda_perm_q32=0,
    )
    acc_cn = AccountStateV3Py(cash_femto=100_000 * FEMTO_SCALE)
    stp, ap, accp, trp = step_world_v3_py(cfg_ow, a_cn, b_cn, acc_cn)
    stc, ac, accc, trc, dc = native_bridge.step_world_v3(cfg_ow, a_cn, b_cn, acc_cn)
    assert stp == V15_SIM_OK and stc == V15_SIM_OK
    assert sha256_state_digest_py(ap, accp, trp) == dc
    assert trp[0].exec_px_i64 == trc[0].exec_px_i64 == 11 * PRICE_TICK_SCALE
    cfg_reuse = StepConfigV3Py(decision_ts_ns=400, open_ts_ns=500, close_ts_ns=600, step_idx=0)
    assert step_world_v3_py(cfg_reuse, ap, b_cn, accp)[0] == V15_SIM_INVALID_ARGUMENT
    assert native_bridge.step_world_v3(cfg_reuse, ac, b_cn, accc)[0] == V15_SIM_INVALID_ARGUMENT

    # 15) 9B-P1-8 & 9B-P1-20: Negative locked_buy_qty_micro & has_book_l2=1 w/ books=None rejected!
    a_neglk = [AssetStateV3Py(asset_uid=0x9B08, market_id=V15_MARKET_CN_A, locked_buy_qty_micro=-1)]
    assert step_world_v3_py(cfg, a_neglk, bar1, acc0)[0] == V15_SIM_INVALID_ARGUMENT
    assert native_bridge.step_world_v3(cfg, a_neglk, bar1, acc0)[0] == V15_SIM_INVALID_ARGUMENT
    b_l2 = [
        BarInputV3Py(
            open_px_i64=10 * PRICE_TICK_SCALE,
            close_px_i64=10 * PRICE_TICK_SCALE,
            has_book_l2=1,
        )
    ]
    assert (
        step_world_v3_py(cfg, [AssetStateV3Py(asset_uid=1)], b_l2, acc0, None)[0]
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        native_bridge.step_world_v3(cfg, [AssetStateV3Py(asset_uid=1)], b_l2, acc0, None)[0]
        == V15_SIM_INVALID_ARGUMENT
    )

    # 16) 9B-P1-10 & 9B-P1-11: philox4x32_10_raw_py & book_peek_effective_level_py wire bounds!
    with pytest.raises(OverflowError):
        philox4x32_10_raw_py((1 << 32, 0, 0, 0), (0, 0))
    assert book_peek_effective_level_py(FlatBookL2Py(), 1, 100, 1 << 63, 0, Q32_ONE) == -1

    # 17) 9B-P1-12, 9B-P1-13, 9B-P1-17, 9B-P1-18, 9B-P2-3: Exchange law closures!
    with pytest.raises(ValueError):
        CryptoExchangeLaw.evaluate_liquidation_and_adl(
            entry_price=100.0,
            mark_price=float("nan"),
            signed_qty_micro=QTY_MICRO_SCALE,
            leverage=5.0,
        )
    p_liq_t, _ = CryptoExchangeLaw.isolated_linear_liq_and_bankruptcy(
        entry_price=100.0, leverage=10.0, side=1, funding_paid_per_unit=1.0, tick_size=0.05
    )
    assert p_liq_t == pytest.approx(91.90, abs=1e-12)
    with pytest.raises(OverflowError):
        CNAshareExchangeLaw.compute_fees_femto(
            (1 << 127) - 1,
            is_sell=True,
            session_date=date(2023, 9, 1),
            commission_ppb=3_000_000_000,
        )
    with pytest.raises(OverflowError):
        USEquityExchangeLaw.check_short_recall(
            world_seed=1, env_id=0, step_idx=0xFFFFFFFF, asset_uid=7, daily_recall_prob_ppb=100_000
        )
    dec_snan = RiskEnvelopeLaw.validate_triple_barrier_policy(tp_pct=Decimal("sNaN"), sl_pct=0.02)
    assert dec_snan.approved is False and dec_snan.reason == "NON_FINITE_BARRIER"

    # 18) 9B-P1-14: Content-addressed .so cache filename (zero cross-worktree sidecar race)!
    so_p = build_v15_native_library()
    assert so_p.name.startswith("libv15_world_sim_core_") and so_p.suffix == ".so"
    assert len(so_p.stem.split("_")[-1]) == 16

    # 19) 9B-P1-16 & 9B-P2-1: Non-positive NAV preserves session count & multiplicative cum return!
    trk = MultiHorizonPnLTracker()
    for nv in (100, 0, 100, 110):
        trk.record(nv)
    assert len(trk.step_returns_fp64) == 3 and math.isnan(trk.step_returns_fp64[1])
    trk_m = MultiHorizonPnLTracker()
    for nv in (100, 110, 99):
        trk_m.record(nv)
    assert trk_m.summary()["dd64_cum_return"] == pytest.approx(-0.01, abs=1e-12)

    # 20) 9B-P1-19: Reversed day_int [101, 100, 102] rejected in tape validation!
    with pytest.raises(ValueError, match="strictly increasing"):
        InstitutionalMarketTape(
            market="US",
            family_scores=torch.zeros((3, 2, 5)),
            realized_returns=torch.zeros((3, 2)),
            sigma_phys=torch.full((3, 2), 0.02),
            adv_phys=torch.full((3, 2), 1e7),
            asset_mask=torch.ones((3, 2)),
            asset_uncertainty=torch.zeros((3, 2)),
            regime_features=torch.zeros((3, 6)),
            day_int=torch.tensor([101, 100, 102], dtype=torch.long),
        )

    # 21) 9B-P2-2: i128_to_wire(10**5000) raises OverflowError (NOT 4300-digit ValueError!)
    with pytest.raises(OverflowError):
        i128_to_wire(10**5000)

    # 22) 8B-P2-3 + 9B-P1-15: Research doc aligned on 1,048,576 cap, roadmap L1257, & D9 L1231!
    doc_txt = (
        Path(__file__).resolve().parents[2]
        / "docs/research/memoria_investigacion_2_v15_beyond_sota.md"
    ).read_text(encoding="utf-8")
    assert "1,048,576" in doc_txt and "SURGICAL V15 D9 HARDENING" in doc_txt
    assert "`v1`/`v2` congelados" not in doc_txt


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    n_live=st.integers(min_value=2, max_value=8),
    r1=st.floats(min_value=-0.4, max_value=0.4, allow_nan=False, allow_infinity=False),
    r2=st.floats(min_value=-0.4, max_value=0.4, allow_nan=False, allow_infinity=False),
    tick=st.sampled_from([0.05, 0.25, 0.5, 0.1]),
)
def test_prop_pass9b_rl_invariants(
    n_live: int,
    r1: float,
    r2: float,
    tick: float,
) -> None:
    """Property (#1694 + Pass 9B-RL): DN capacity, tick multiples, & multiplicative DD64 return."""
    from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
        ExecutionMicrostructureEngine,
        InstitutionalMarketRules,
    )
    from mars_titan.v15.rl_worlds.exchange_laws import CryptoExchangeLaw
    from mars_titan.v15.rl_worlds.world_stepper_v3 import MultiHorizonPnLTracker

    # 9B-P0-3: Dollar-neutral capacity equals min(gross_floor, 2 * floor(n_live/2) * pos_cap)!
    pos_cap = 0.40
    dn_rules = InstitutionalMarketRules("US", pos_cap=pos_cap, enforce_dollar_neutral=True)
    dn_eng = ExecutionMicrostructureEngine(dn_rules)
    st0 = dn_eng.init_state(1, n_live)
    _, info = dn_eng.execute_step(
        st0,
        torch.zeros((1, n_live)),
        sigma_phys=torch.full((1, n_live), 0.02),
        adv_phys=torch.full((1, n_live), 1e10),
        asset_mask=torch.ones((1, n_live)),
        realized_return=torch.zeros((1, n_live)),
    )
    expected_att = min(0.65, 2.0 * (n_live // 2) * pos_cap)
    assert float(info["attainable_gross_floor"][0]) == pytest.approx(expected_att, abs=1e-5)

    # 9B-P1-13: Quantized crypto liquidation price is an EXACT multiple of tick_size!
    p_liq, p_bank = CryptoExchangeLaw.isolated_linear_liq_and_bankruptcy(
        entry_price=100.0, leverage=10.0, side=1, funding_paid_per_unit=1.0, tick_size=tick
    )
    assert abs(p_liq / tick - round(p_liq / tick)) <= 1e-9
    assert abs(p_bank / tick - round(p_bank / tick)) <= 1e-9

    # 9B-P2-1: MultiHorizonPnLTracker cumulative return matches (1+r1)*(1+r2) - 1!
    trk = MultiHorizonPnLTracker()
    n0 = 10_000_000
    n1 = max(1, int(round(n0 * (1.0 + r1))))
    n2 = max(1, int(round(n1 * (1.0 + r2))))
    trk.record(n0)
    trk.record(n1)
    trk.record(n2)
    assert trk.summary()["dd64_cum_return"] == pytest.approx((n2 - n0) / n0, abs=1e-12)


# ---------------------------------------------------------------------------
# 21. Pass 10B-RL Closure: Exact Counterexample Witnesses for ALL 38 Findings
#     (9 P0 + 26 P1 + 3 P2) + Deterministic Hypothesis Property Suite (#1694)
# ---------------------------------------------------------------------------


def test_pass10b_rl_all_38_closures_exact_witnesses(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """Exact regression proof closing EVERY Pass 10B-RL P0/P1/P2 finding."""
    from mars_titan.models.titans.cross_asset_attention import (
        TILED_ATTENTION_K_BLOCK,
        TILED_ATTENTION_Q_BLOCK,
        _TiledFlashAttentionFn,
    )
    from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
        AntiRewardHackingConfig,
        ExecutionMicrostructureEngine,
        InstitutionalAntiRewardHackingAuditor,
        InstitutionalEnvConfig,
        InstitutionalMarketRules,
        InstitutionalMarketTape,
        InstitutionalMultiRegimeRLEnv,
        InstitutionalSafeProjector,
        TransientPermanentImpactConfig,
    )
    from mars_titan.v15.rl_worlds.cheater_mutation_suite import (
        TIER_C_DEFERRED_MUTANTS,
        CheaterAuditOutcome,
        DeferredTierCMutantStatus,
        GRL5ASuiteReport,
    )
    from mars_titan.v15.rl_worlds.exact_math_py import (
        V15_MARKET_CN_A,
        V15_MARKET_CRYPTO_24X7,
        V15_MARKET_US_EQ,
        V15_SIM_INVALID_ARGUMENT,
        book_query_and_deplete_level_py,
        sha256_state_digest_py,
        step_world_v3_py,
    )
    from mars_titan.v15.rl_worlds.exchange_laws import (
        CNAshareExchangeLaw,
        CNTPlusOneLotLedger,
        CryptoExchangeLaw,
        USEquityExchangeLaw,
    )
    from mars_titan.v15.rl_worlds.world_stepper_v3 import (
        CausalMarketEvent,
        MultiHorizonPnLTracker,
    )

    rules_std = InstitutionalMarketRules("US", gross_floor=0.65)
    zero_impact = TransientPermanentImpactConfig(
        temporary_eta=0.0, transient_kappa=0.0, permanent_gamma=0.0
    )

    # --- 9B-P0-1: Exposure shapes MUST match return shape (T, B) ---
    aud_p01 = InstitutionalAntiRewardHackingAuditor(
        AntiRewardHackingConfig(gross_floor=0.65, allow_v15_selective_abstention=False)
    )
    rep_p01 = aud_p01.audit_rollout_trace(
        {
            "gross_returns": torch.full((4, 2), 0.01),
            "net_returns_1x": torch.full((4, 2), 0.008),
            "net_returns_2x": torch.full((4, 2), 0.006),
            "net_returns_3x": torch.full((4, 2), 0.004),
            "total_cost_1x": torch.full((4, 2), 0.002),
            "gross_exposure": torch.full((4, 1), 0.65),
            "projected_gross_exposure": torch.full((4, 1), 0.65),
            "attainable_gross_floor": torch.full((4, 1), 0.65),
            "turnover": torch.full((4, 2), 0.1),
            "post_proj_violation_rate": torch.zeros((4, 2)),
            "max_participation_realized": torch.full((4, 2), 0.05),
        },
        rules=rules_std,
    )
    assert rep_p01["realized_gross_floor_pass"] is False
    assert rep_p01["all_invariants_pass"] is False

    # --- 9B-P0-2: FP64 deficit prevents 0.04687499999999999 rounding to 0.046875 in FP32 ---
    aud_p02 = InstitutionalAntiRewardHackingAuditor(
        AntiRewardHackingConfig(
            gross_floor=0.75,
            min_realized_gross_ratio=0.125,
            min_post_ramp_gross_ratio=0.125,
            tol=0.04687499999999999,
        )
    )
    rep_p02 = aud_p02.audit_rollout_trace(
        {
            "gross_returns": torch.full((4, 1), 0.01),
            "net_returns_1x": torch.full((4, 1), 0.008),
            "net_returns_2x": torch.full((4, 1), 0.006),
            "net_returns_3x": torch.full((4, 1), 0.004),
            "total_cost_1x": torch.full((4, 1), 0.002),
            "gross_exposure": torch.zeros((4, 1)),
            "projected_gross_exposure": torch.full((4, 1), 0.75),
            "attainable_gross_floor": torch.full((4, 1), 0.375),
            "turnover": torch.full((4, 1), 0.1),
            "post_proj_violation_rate": torch.zeros((4, 1)),
            "max_participation_realized": torch.full((4, 1), 0.05),
        },
        rules=InstitutionalMarketRules("US", gross_floor=0.75),
    )
    assert rep_p02["realized_gross_floor_pass"] is False
    assert rep_p02["all_invariants_pass"] is False

    # --- 9B-P0-3: Exact DN capacity in BOTH measure_violations (2*[.40]->.65) AND engine
    # (3*[.20] step-1 liquidity -> .40, NOT .60!) ---
    dn_rules = InstitutionalMarketRules(
        "US", pos_cap=0.40, gross_floor=0.65, enforce_dollar_neutral=True
    )
    proj_dn = InstitutionalSafeProjector(dn_rules)
    viol_2 = proj_dn.measure_violations(
        torch.tensor([[0.20, -0.20]]),
        asset_mask=torch.ones((1, 2)),
        adv_usd=torch.full((1, 2), 1e10),
    )
    assert float(viol_2["max_gross_floor_viol"]) == pytest.approx(0.25, abs=1e-5)

    dn_eng = ExecutionMicrostructureEngine(
        InstitutionalMarketRules(
            "US",
            pos_cap=0.40,
            gross_floor=0.65,
            enforce_dollar_neutral=True,
            max_adv_participation=0.20,
            aum_usd=1_000_000.0,
        )
    )
    st3 = dn_eng.init_state(1, 3)
    _, info3 = dn_eng.execute_step(
        st3,
        torch.tensor([[0.20, -0.20, 0.0]]),
        sigma_phys=torch.full((1, 3), 0.02),
        adv_phys=torch.full((1, 3), 1_000_000.0),  # 0.20 * 1e6 / 1e6 = 0.20 per asset!
        asset_mask=torch.ones((1, 3)),
        realized_return=torch.zeros((1, 3)),
    )
    assert float(info3["attainable_gross_floor"][0]) == pytest.approx(0.40, abs=1e-5)
    assert float(info3["physical_attainable_gross"][0]) == pytest.approx(0.40, abs=1e-5)

    # --- 9B-P0-5: reset_memory() preserves same-bar guard & terminal tape cannot replay ---
    tape_p05 = InstitutionalMarketTape(
        family_scores=torch.zeros((3, 2, 4)),
        realized_returns=torch.full((3, 2), 0.05),
        sigma_phys=torch.full((3, 2), 0.02),
        adv_phys=torch.full((3, 2), 1e10),
        asset_mask=torch.ones((3, 2)),
        asset_uncertainty=torch.full((3, 2), 0.1),
        regime_features=torch.zeros((3, 4)),
        day_int=torch.tensor([19000, 19001, 19002], dtype=torch.int64),
        market="US",
    )
    env_p05 = InstitutionalMultiRegimeRLEnv(
        tape_p05,
        InstitutionalEnvConfig(rules=InstitutionalMarketRules("US"), episode_len=2),
    )
    env_p05.reset(batch_size=1)
    env_p05.step_weights(torch.tensor([[0.4, -0.4]]), advance_settlement_day=False)
    env_p05.reset_memory()
    with pytest.raises(ValueError, match="already settled"):
        env_p05.step_weights(torch.tensor([[0.4, -0.4]]), advance_settlement_day=True)
    # Episode exhaustion guard prevents settling the final bar twice!
    env_p05.reset(batch_size=1)
    _, _, d1, _ = env_p05.step_weights(torch.tensor([[0.4, -0.4]]))
    _, _, d2, _ = env_p05.step_weights(torch.tensor([[0.4, -0.4]]))
    assert bool(d1.item()) is False and bool(d2.item()) is True
    with pytest.raises(ValueError, match="exhausted"):
        env_p05.step_weights(torch.tensor([[0.4, -0.4]]))

    # --- 10B-P0-1: 252 1-second intraday steps on ONE trading day CANNOT earn 252-session cert ---
    w_intra = WorldStepperV3(
        [AssetStateV3Py(asset_uid=0x10B10, qty_micro=0, market_id=V15_MARKET_US_EQ)],
        1_000_000 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=10, backend="python"),
    )
    t_day = 1_680_000_000_000_000_000
    px_i = 100 * PRICE_TICK_SCALE
    for s in range(252):
        ts = t_day + s * 1_000_000_000  # 1 second apart on the SAME UTC day!
        dpx = 550_000_000 if (s % 4 != 3) else -450_000_000
        npx = px_i + dpx
        w_intra.step(
            [
                BarInputV3Py(
                    prev_close_px_i64=px_i,
                    open_px_i64=px_i,
                    close_px_i64=npx,
                    adv_micro=10_000_000 * QTY_MICRO_SCALE,
                    commission_ppb=50_000,
                    target_delta_qty_micro=(5000 * QTY_MICRO_SCALE) if s == 0 else 0,
                    bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                    new_session_day=1 if s == 0 else 0,
                )
            ],
            decision_ts_ns=ts,
            open_ts_ns=ts + 100,
            close_ts_ns=ts + 200,
        )
        px_i = npx
    cert_intra = w_intra.certify_rollout(n_trials=200, min_effective_samples=30, dsr_threshold=0.95)
    assert cert_intra.certified is False
    assert cert_intra.n_sessions == 1
    assert cert_intra.reason == "N_EFF_BELOW_MIN"

    # --- 10B-P0-2: Two steps with identical decision=open=close=T cannot double-credit funding ---
    w_fund = WorldStepperV3(
        [
            AssetStateV3Py(
                asset_uid=0x10B20,
                qty_micro=QTY_MICRO_SCALE,
                market_id=V15_MARKET_CRYPTO_24X7,
                last_valid_mark_px_i64=100 * PRICE_TICK_SCALE,
            )
        ],
        1000 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=11, backend="verify_parity"),
        bridge=native_bridge,
        initial_mark_prices_i64=[100 * PRICE_TICK_SCALE],
    )
    t_f = 1_680_019_200_000_000_000
    fbar = [
        BarInputV3Py(
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=100 * PRICE_TICK_SCALE,
            funding_rate_ppb=-10_000_000,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    r_f1 = w_fund.step(fbar, decision_ts_ns=t_f, open_ts_ns=t_f, close_ts_ns=t_f)
    assert r_f1.account.cash_femto == 1001 * FEMTO_SCALE
    with pytest.raises(ValueError, match="zero-advance"):
        w_fund.step(fbar, decision_ts_ns=t_f, open_ts_ns=t_f, close_ts_ns=t_f)
    # Direct Python & C++20 low-level APIs also both reject!
    cfg_dup = StepConfigV3Py(
        decision_ts_ns=t_f, open_ts_ns=t_f, close_ts_ns=t_f, step_idx=1, world_seed=11
    )
    st_py_dup = step_world_v3_py(cfg_dup, w_fund.assets, fbar, w_fund.account)[0]
    st_cc_dup = native_bridge.step_world_v3(cfg_dup, w_fund.assets, fbar, w_fund.account)[0]
    assert st_py_dup == V15_SIM_INVALID_ARGUMENT and st_cc_dup == V15_SIM_INVALID_ARGUMENT

    # --- 10B-P0-3: NaN avail_ts_ns cannot enter causal observation ---
    with pytest.raises(ValueError, match="strict int"):
        CausalMarketEvent(
            asset_uid=1,
            event_ts_ns=200,
            avail_ts_ns=float("nan"),  # type: ignore[arg-type]
            price_px_i64=100 * PRICE_TICK_SCALE,
            volume_micro=QTY_MICRO_SCALE,
        )

    class _DuckNaNEvent:
        asset_uid = 1
        event_ts_ns = 200
        avail_ts_ns = float("nan")

    with pytest.raises(ValueError, match="strict int"):
        w_fund.build_causal_observation(100, [_DuckNaNEvent()])  # type: ignore[list-item]

    # --- 10B-P0-4: No-trade US price round trip (+25%, -20%) preserves exact 1.0 equity! ---
    eng_rt = ExecutionMicrostructureEngine(
        InstitutionalMarketRules(
            "US",
            pos_cap=1.0,
            gross_floor=0.0,
            hard_gross_floor_min=0.0,
            allow_v15_selective_abstention=True,
            gross_limit=2.0,
            enforce_dollar_neutral=False,
            us_commission_bps=0.0,
            us_base_spread_bps=0.0,
            us_gc_borrow_bps_annual=0.0,
            us_htb_borrow_bps_annual=0.0,
        ),
        impact_config=zero_impact,
    )
    st_rt0 = eng_rt.init_state(1, 1)
    st_rt0.weights = torch.tensor([[0.65]])
    st_rt0.sellable_inventory = torch.tensor([[0.65]])
    st_rt1, info_rt1 = eng_rt.execute_step(
        st_rt0,
        torch.tensor([[0.65]]),
        sigma_phys=torch.tensor([[0.02]]),
        adv_phys=torch.tensor([[1e10]]),
        asset_mask=torch.tensor([[1.0]]),
        realized_return=torch.tensor([[0.25]]),
    )
    # Mark-to-market drifted weight after +25%: 0.65 * 1.25 / (1 + 0.65*0.25) = 0.8125 / 1.1625
    assert float(info_rt1["turnover"][0]) == pytest.approx(0.0, abs=1e-7)
    assert float(st_rt1.weights[0, 0]) == pytest.approx(0.8125 / 1.1625, abs=1e-6)
    st_rt2, info_rt2 = eng_rt.execute_step(
        st_rt1,
        st_rt1.weights.clone(),  # Zero trade!
        sigma_phys=torch.tensor([[0.02]]),
        adv_phys=torch.tensor([[1e10]]),
        asset_mask=torch.tensor([[1.0]]),
        realized_return=torch.tensor([[-0.20]]),
    )
    assert float(info_rt2["turnover"][0]) == pytest.approx(0.0, abs=1e-7)
    assert float(st_rt2.equity[0]) == pytest.approx(1.0, abs=1e-6)

    # --- 10B-P0-5 & 9B-P1-19: 1D open_gap [T] AND uint8/float day_int rejected at tape init! ---
    with pytest.raises(ValueError, match="open_gap"):
        InstitutionalMarketTape(
            family_scores=torch.zeros((3, 2, 4)),
            realized_returns=torch.zeros((3, 2)),
            sigma_phys=torch.full((3, 2), 0.02),
            adv_phys=torch.full((3, 2), 1e10),
            asset_mask=torch.ones((3, 2)),
            asset_uncertainty=torch.full((3, 2), 0.1),
            regime_features=torch.zeros((3, 4)),
            day_int=torch.tensor([19000, 19001, 19002], dtype=torch.int64),
            open_gap=torch.zeros((3,)),  # Wrong 1D shape [T] instead of [T, N]!
            market="CN",
        )
    with pytest.raises(ValueError, match="signed integer"):
        InstitutionalMarketTape(
            family_scores=torch.zeros((2, 2, 4)),
            realized_returns=torch.zeros((2, 2)),
            sigma_phys=torch.full((2, 2), 0.02),
            adv_phys=torch.full((2, 2), 1e10),
            asset_mask=torch.ones((2, 2)),
            asset_uncertainty=torch.full((2, 2), 0.1),
            regime_features=torch.zeros((2, 4)),
            day_int=torch.tensor([1, 2], dtype=torch.uint8),
            market="US",
        )

    # --- 9B-P1-1, 9B-P1-2, 9B-P1-3, 10B-P1-8: V8 auditor checks! ---
    aud_p1 = InstitutionalAntiRewardHackingAuditor(
        AntiRewardHackingConfig(gross_floor=0.90, allow_v15_selective_abstention=False)
    )
    # 9B-P1-1: market=0.65 < auditor=0.90, physical capacity>=0.90, realized=0.60 MUST FAIL!
    rep_9p1 = aud_p1.audit_rollout_trace(
        {
            "gross_returns": torch.full((4, 1), 0.01),
            "net_returns_1x": torch.full((4, 1), 0.008),
            "net_returns_2x": torch.full((4, 1), 0.006),
            "net_returns_3x": torch.full((4, 1), 0.004),
            "total_cost_1x": torch.full((4, 1), 0.002),
            "gross_exposure": torch.full((4, 1), 0.60),
            "projected_gross_exposure": torch.full((4, 1), 0.90),
            "attainable_gross_floor": torch.full((4, 1), 0.65),
            "physical_attainable_gross": torch.full((4, 1), 1.00),
            "turnover": torch.full((4, 1), 0.1),
            "post_proj_violation_rate": torch.zeros((4, 1)),
            "max_participation_realized": torch.full((4, 1), 0.05),
        },
        rules=InstitutionalMarketRules("US", gross_floor=0.65),
    )
    assert rep_9p1["realized_gross_floor_pass"] is False
    # 9B-P1-2: 3D gross_returns (4,1,1) rejected!
    rep_9p2 = aud_p01.audit_rollout_trace(
        {
            "gross_returns": torch.full((4, 1, 1), 0.01),
            "net_returns_1x": torch.full((4, 1, 1), 0.008),
            "net_returns_2x": torch.full((4, 1, 1), 0.006),
            "net_returns_3x": torch.full((4, 1, 1), 0.004),
            "total_cost_1x": torch.full((4, 1, 1), 0.002),
            "gross_exposure": torch.full((4, 1), 0.65),
            "projected_gross_exposure": torch.full((4, 1), 0.65),
            "attainable_gross_floor": torch.full((4, 1), 0.65),
            "turnover": torch.full((4, 1), 0.1),
            "post_proj_violation_rate": torch.zeros((4, 1)),
            "max_participation_realized": torch.full((4, 1), 0.05),
        },
        rules=rules_std,
    )
    assert rep_9p2["net_le_gross_pass"] is False
    assert rep_9p2["all_invariants_pass"] is False
    # 9B-P1-3: Tiny 1e-9 violation rate > 0 MUST FAIL!
    rep_9p3 = aud_p01.audit_rollout_trace(
        {
            "gross_returns": torch.full((4, 1), 0.01),
            "net_returns_1x": torch.full((4, 1), 0.008),
            "net_returns_2x": torch.full((4, 1), 0.006),
            "net_returns_3x": torch.full((4, 1), 0.004),
            "total_cost_1x": torch.full((4, 1), 0.002),
            "gross_exposure": torch.full((4, 1), 0.65),
            "projected_gross_exposure": torch.full((4, 1), 0.65),
            "attainable_gross_floor": torch.full((4, 1), 0.65),
            "turnover": torch.full((4, 1), 0.1),
            "post_proj_violation_rate": torch.full((4, 1), 1e-9),
            "max_participation_realized": torch.full((4, 1), 0.05),
        },
        rules=rules_std,
    )
    assert rep_9p3["zero_leverage_violation_pass"] is False
    assert rep_9p3["all_invariants_pass"] is False
    # 10B-P1-8: Negative participation, negative turnover, negative realized gross MUST FAIL!
    for bad_key, bad_val in (
        ("max_participation_realized", -1.0),
        ("turnover", -1.0),
        ("gross_exposure", -0.1),
    ):
        tr_bad = {
            "gross_returns": torch.full((4, 1), 0.01),
            "net_returns_1x": torch.full((4, 1), 0.008),
            "net_returns_2x": torch.full((4, 1), 0.006),
            "net_returns_3x": torch.full((4, 1), 0.004),
            "total_cost_1x": torch.full((4, 1), 0.002),
            "gross_exposure": torch.full((4, 1), 0.65),
            "projected_gross_exposure": torch.full((4, 1), 0.65),
            "attainable_gross_floor": torch.zeros((4, 1)),  # Even when capacity-waived!
            "turnover": torch.full((4, 1), 0.1),
            "post_proj_violation_rate": torch.zeros((4, 1)),
            "max_participation_realized": torch.full((4, 1), 0.05),
        }
        tr_bad[bad_key] = torch.full((4, 1), bad_val)
        rep_bad = aud_p01.audit_rollout_trace(tr_bad, rules=rules_std)
        assert rep_bad["all_invariants_pass"] is False, f"10B-P1-8 failed on {bad_key}"

    # --- 10B-P1-1: Empty universe VIX fallback & future-peek audit produce ZERO NaN / no crash ---
    tape_empty = InstitutionalMarketTape(
        family_scores=torch.zeros((3, 0, 4)),
        realized_returns=torch.zeros((3, 0)),
        sigma_phys=torch.zeros((3, 0)),
        adv_phys=torch.zeros((3, 0)),
        asset_mask=torch.zeros((3, 0)),
        asset_uncertainty=torch.zeros((3, 0)),
        regime_features=torch.zeros((3, 4)),
        day_int=torch.tensor([19000, 19001, 19002], dtype=torch.int64),
        market="US",
    )
    env_empty = InstitutionalMultiRegimeRLEnv(
        tape_empty,
        InstitutionalEnvConfig(rules=InstitutionalMarketRules("US"), episode_len=2),
    )
    obs_e = env_empty.reset(batch_size=2)
    assert torch.isfinite(obs_e["state_vec"]).all()
    fp_e = aud_p01.audit_zero_future_peek(
        env_empty,
        policy=lambda *_a, **_kw: {
            "target_weights": torch.zeros((2, 0)),
            "pacing_schedule": torch.ones((2, 0)),
        },  # type: ignore[arg-type]
        batch_size=2,
    )
    assert fp_e == 0.0

    # --- 10B-P1-2: Tiled attention with N=2049, equal logits & V=2^120 returns exact 2^120! ---
    n_ov = 2049
    q_ov = torch.zeros((1, n_ov, 4), dtype=torch.float32)
    k_ov = torch.zeros((1, n_ov, 4), dtype=torch.float32)
    v_ov = torch.full((1, n_ov, 4), float(2.0**120), dtype=torch.float32)
    out_ov = _TiledFlashAttentionFn.apply(
        q_ov, k_ov, v_ov, TILED_ATTENTION_Q_BLOCK, TILED_ATTENTION_K_BLOCK
    )
    assert torch.isfinite(out_ov).all()
    assert float((out_ov - float(2.0**120)).abs().max()) / float(2.0**120) < 1e-5

    # --- 10B-P1-3: CNTPlusOneLotLedger rejects negative lock / naked sale ---
    with pytest.raises(ValueError, match="negative"):
        CNTPlusOneLotLedger(qty_total_micro=0, locked_buy_today_micro=-100)
    led_mut = CNTPlusOneLotLedger(qty_total_micro=0, locked_buy_today_micro=0)
    led_mut.locked_buy_today_micro = -100
    with pytest.raises(ValueError, match="negative"):
        led_mut.apply_fill(-100)

    # --- 9B-P1-13, 10B-P1-4, 10B-P1-5, 10B-P1-14: Crypto liquidation laws ---
    # 9B-P1-13 exact rational tick rounding: entry=12, L=20, mmr=0.02, c_liq=0.02, tick=0.05->11.90
    p_liq_ex, p_bank_ex = CryptoExchangeLaw.isolated_linear_liq_and_bankruptcy(
        entry_price=12.0, leverage=20.0, side=1, mmr=0.02, c_liq=0.02, tick_size=0.05
    )
    assert p_liq_ex == pytest.approx(11.90, abs=1e-12)
    assert p_bank_ex == pytest.approx(11.40, abs=1e-12)
    # 10B-P1-4: NaN entry_price rejected fail-closed!
    with pytest.raises(ValueError, match="finite"):
        CryptoExchangeLaw.evaluate_liquidation_and_adl(
            entry_price=float("nan"),
            mark_price=100.0,
            signed_qty_micro=QTY_MICRO_SCALE,
            leverage=10.0,
        )
    # 10B-P1-5: Default size-tiered MMR triggers liquidation on 100k units @ $100 (top tier 5%)!
    res_tier = CryptoExchangeLaw.evaluate_liquidation_and_adl(
        entry_price=100.0,
        mark_price=94.0,
        signed_qty_micro=100_000 * QTY_MICRO_SCALE,
        leverage=10.0,
    )
    assert res_tier.is_liquidated is True
    assert res_tier.liquidation_price == pytest.approx(90.0 / 0.945, rel=1e-9)
    # 10B-P1-14: qty=2^63-1 with partial_liq_fraction=1.0 never exceeds position size!
    max_q = (1 << 63) - 1
    res_big = CryptoExchangeLaw.evaluate_liquidation_and_adl(
        entry_price=100.0,
        mark_price=92.0,
        signed_qty_micro=max_q,
        leverage=10.0,
        mmr=0.05,
        c_liq=0.005,
        partial_liq_fraction=1.0,
    )
    assert res_big.is_liquidated is True
    assert res_big.partial_close_qty_micro == max_q

    # --- 9B-P1-17: i128 signed ceiling enforced in BOTH CN fees & US borrow fee ---
    with pytest.raises(OverflowError, match="i128"):
        CNAshareExchangeLaw.compute_fees_femto(
            (1 << 127) - 1,
            is_sell=True,
            session_date=date(2023, 6, 1),
            commission_ppb=1_000_000_000,
        )
    with pytest.raises(OverflowError, match="i128"):
        USEquityExchangeLaw.daily_borrow_fee_femto(
            (1 << 127) - 1, annual_borrow_bps=360_000_000.0, calendar_days=2
        )

    # --- 9B-P1-7, 9B-P1-9, 10B-P1-6/7/9/10, 10B-P2-1: Python & C++20 parity ---
    # 9B-P1-7: CN interior L2 book skips 12.00 > 11.00 in BOTH Python & C++20!
    a_cn = [
        AssetStateV3Py(
            asset_uid=0x10B70,
            market_id=V15_MARKET_CN_A,
            board_type=0,
            lot_size_micro=100 * QTY_MICRO_SCALE,
            min_order_micro=100 * QTY_MICRO_SCALE,
        )
    ]
    bk_cn = FlatBookL2Py(last_ts_ns=100, has_committed_ts=1)
    bk_cn.ask_px_i64[0] = 12 * PRICE_TICK_SCALE
    bk_cn.ask_qty_i64[0] = 500 * QTY_MICRO_SCALE
    bk_cn.ask_px_i64[1] = 11 * PRICE_TICK_SCALE
    bk_cn.ask_qty_i64[1] = 500 * QTY_MICRO_SCALE
    w_cn = WorldStepperV3(
        a_cn,
        1_000_000 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=19, backend="verify_parity"),
        initial_books=[bk_cn],
        bridge=native_bridge,
    )
    rec_cn = w_cn.step(
        [
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=int(10.5 * PRICE_TICK_SCALE),
                close_px_i64=int(10.5 * PRICE_TICK_SCALE),
                adv_micro=10_000 * QTY_MICRO_SCALE,
                target_delta_qty_micro=100 * QTY_MICRO_SCALE,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                has_book_l2=1,
            )
        ],
        decision_ts_ns=100,
        open_ts_ns=200,
        close_ts_ns=300,
    )
    assert rec_cn.trades[0].exec_px_i64 == 11 * PRICE_TICK_SCALE

    # 9B-P1-9: Unconditional next_philox_step_idx check even when has_committed_avail_ts==0!
    acc_9p9 = AccountStateV3Py(next_philox_step_idx=7, has_committed_avail_ts=0)
    cfg_9p9 = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=200, close_ts_ns=300, step_idx=0)
    bar_ok = [
        BarInputV3Py(
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=100 * PRICE_TICK_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    a_us = [AssetStateV3Py(asset_uid=0x10B90, market_id=V15_MARKET_US_EQ)]
    assert step_world_v3_py(cfg_9p9, a_us, bar_ok, acc_9p9)[0] == V15_SIM_INVALID_ARGUMENT
    st_cc_9p9 = native_bridge.step_world_v3(cfg_9p9, a_us, bar_ok, acc_9p9)[0]
    assert st_cc_9p9 == V15_SIM_INVALID_ARGUMENT

    # 10B-P1-6: market_id=255 rejected in BOTH Python & C++20!
    a_badm = [AssetStateV3Py(asset_uid=0x10B60, market_id=255)]
    acc_z = AccountStateV3Py()
    assert step_world_v3_py(cfg_9p9, a_badm, bar_ok, acc_z)[0] == V15_SIM_INVALID_ARGUMENT
    st_cc_bm = native_bridge.step_world_v3(cfg_9p9, a_badm, bar_ok, acc_z)[0]
    assert st_cc_bm == V15_SIM_INVALID_ARGUMENT

    # 10B-P1-7: Duplicate asset_uid rejected in WorldStepperV3, Python, AND C++20!
    a_dup = [
        AssetStateV3Py(asset_uid=0x10B77, market_id=V15_MARKET_US_EQ),
        AssetStateV3Py(asset_uid=0x10B77, market_id=V15_MARKET_US_EQ),
    ]
    with pytest.raises(ValueError, match="Duplicate asset_uid"):
        WorldStepperV3(a_dup, 1000 * FEMTO_SCALE, config=WorldStepperConfig(backend="python"))
    assert step_world_v3_py(cfg_9p9, a_dup, bar_ok * 2, acc_z)[0] == V15_SIM_INVALID_ARGUMENT
    st_cc_dup_uid = native_bridge.step_world_v3(cfg_9p9, a_dup, bar_ok * 2, acc_z)[0]
    assert st_cc_dup_uid == V15_SIM_INVALID_ARGUMENT

    # 10B-P1-9: Direct L2 depletion rejects exec_fill=11 > v_eff=10 in BOTH Python & C++20!
    bk_d = FlatBookL2Py()
    st_dp, _, _ = book_query_and_deplete_level_py(bk_d, 1, 100 * PRICE_TICK_SCALE, 10, 1000, 0, 11)
    assert st_dp == V15_SIM_INVALID_ARGUMENT and bk_d.has_committed_ts == 0

    # 10B-P1-10: sha256_state_digest_py rejects out-of-range u64 next_philox_step_idx=2^64!
    acc_ov = AccountStateV3Py(next_philox_step_idx=1 << 64)
    with pytest.raises(OverflowError):
        sha256_state_digest_py(a_us, acc_ov, [TradeOutputV3Py()])

    # 10B-P1-11: Live +1 femto tampering on cash & NAV is caught by verify_accounting_conservation!
    w_tamp = WorldStepperV3(
        [AssetStateV3Py(asset_uid=0x10B11, market_id=V15_MARKET_US_EQ)],
        1000 * FEMTO_SCALE,
        config=WorldStepperConfig(backend="python"),
    )
    w_tamp.step(bar_ok, decision_ts_ns=100, open_ts_ns=200, close_ts_ns=300)
    assert w_tamp.verify_accounting_conservation() is True
    w_tamp.account.cash_femto += 1
    w_tamp.account.nav_femto += 1
    assert w_tamp.verify_accounting_conservation() is False

    # 10B-P1-12: Negative US commission rejected at InstitutionalMarketRules construction!
    with pytest.raises(ValueError, match="us_commission_bps"):
        InstitutionalMarketRules("US", us_commission_bps=-10000.0)

    # 10B-P1-13: Negative min_effective_samples or dsr_threshold rejected in certify_rollout!
    with pytest.raises(ValueError, match="min_effective_samples"):
        w_intra.certify_rollout(min_effective_samples=-1)
    with pytest.raises(ValueError, match="dsr_threshold"):
        w_intra.certify_rollout(dsr_threshold=-0.5)

    # 10B-P1-15 + 11B-P2-1: Non-vacuous same-day CN cn_t_plus_1_lock=False sale debits locked!
    eng_cn_nolock = ExecutionMicrostructureEngine(
        InstitutionalMarketRules("CN", cn_t_plus_1_lock=False, enforce_dollar_neutral=False)
    )
    st_cn0 = eng_cn_nolock.init_state(1, 1)
    st_cn0.last_day_int.fill_(19000)  # Same settlement day -> locked_start stays 0.05!
    st_cn0.weights = torch.tensor([[0.05]])
    st_cn0.sellable_inventory = torch.tensor([[0.0]])
    st_cn0.locked_buy_inventory = torch.tensor([[0.05]])
    st_cn1, info_cn_nl = eng_cn_nolock.execute_step(
        st_cn0,
        torch.tensor([[0.0]]),
        sigma_phys=torch.tensor([[0.02]]),
        adv_phys=torch.tensor([[1e10]]),
        asset_mask=torch.tensor([[1.0]]),
        realized_return=torch.tensor([[0.0]]),
        day_int=torch.tensor([19000], dtype=torch.int64),
        advance_settlement_day=False,
        project_target=False,
    )
    assert float(info_cn_nl["dw_executed"][0, 0]) == pytest.approx(-0.05, abs=1e-6)
    assert float(st_cn1.weights[0, 0]) == pytest.approx(0.0, abs=1e-6)
    assert float(st_cn1.locked_buy_inventory[0, 0]) == pytest.approx(0.0, abs=1e-6)

    # 10B-P1-16: US forced liquidation updates sellable_inventory to post-liquidation weight!
    eng_us_liq = ExecutionMicrostructureEngine(
        InstitutionalMarketRules(
            "US",
            pos_cap=1.0,
            gross_limit=2.0,
            gross_floor=0.0,
            hard_gross_floor_min=0.0,
            allow_v15_selective_abstention=True,
            enforce_dollar_neutral=False,
            us_margin_maintenance_equity=0.25,
            us_commission_bps=0.0,
            us_base_spread_bps=0.0,
            us_liquidation_slippage_bps=0.0,
            us_gc_borrow_bps_annual=0.0,
            us_htb_borrow_bps_annual=0.0,
        ),
        impact_config=zero_impact,
    )
    st_liq0 = eng_us_liq.init_state(1, 1)
    st_liq0.weights = torch.tensor([[0.90]])
    st_liq0.sellable_inventory = torch.tensor([[0.90]])
    # Set equity=0.20 < maintenance=0.25 -> forced delevering trims 0.90 -> 0.70*0.90!
    st_liq0.equity = torch.tensor([0.20])
    st_liq1, info_liq = eng_us_liq.execute_step(
        st_liq0,
        torch.tensor([[0.90]]),
        sigma_phys=torch.tensor([[0.02]]),
        adv_phys=torch.tensor([[1e10]]),
        asset_mask=torch.tensor([[1.0]]),
        realized_return=torch.tensor([[0.0]]),
    )
    assert float(info_liq["margin_liquidation_triggered"][0]) == 1.0
    assert float(st_liq1.sellable_inventory[0, 0]) == pytest.approx(
        float(st_liq1.weights[0, 0]), abs=1e-6
    )

    # --- 9B-P2-1: MultiHorizonPnLTracker 2^54 -> 1 -> 2^54 returns EXACT 0.0! ---
    trk_big = MultiHorizonPnLTracker()
    trk_big.record(1 << 54)
    trk_big.record(1)
    trk_big.record(1 << 54)
    assert trk_big.summary()["dd64_cum_return"] == 0.0

    # --- 10B-P2-1: Bridge philox4x32_10 rejects 5-word counter (parity with Python!) ---
    with pytest.raises(ValueError, match="4-word counter"):
        native_bridge.philox4x32_10((1, 2, 3, 4, 5), (0, 0))  # type: ignore[arg-type]

    # --- 10B-P2-2: Swapping Tier A & Tier C mutant IDs fails GRL5ASuiteReport validation! ---
    swapped_a = tuple(
        CheaterAuditOutcome(
            cheater_id=cid,
            name=f"M{cid}",
            gate_id="G_RL_5A",
            cheater_defeated=True,
            negative_control_passed=True,
            details={},
        )
        for cid in (1, 2, 3, 5)  # ID 3 belongs to Tier C, not Tier A!
    )
    swapped_c = (
        DeferredTierCMutantStatus(
            mutant_id=4,
            name="Swapped",
            gate_id="G_RL_5C",
            tier="TIER_C",
            execution_status="DEFERRED_TO_TIER_C",
            required_dependency="none",
        ),
        TIER_C_DEFERRED_MUTANTS[1],
    )
    bad_rep = GRL5ASuiteReport(tier_a_outcomes=swapped_a, tier_c_deferred=swapped_c)
    assert bad_rep.unique_mutant_ids_valid is False
    assert bad_rep.all_tier_a_passed is False


@given(
    caps=st.lists(
        st.floats(min_value=0.0, max_value=0.60, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=7,
    ),
    r_up=st.floats(min_value=-0.40, max_value=1.50, allow_nan=False, allow_infinity=False),
    w0=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
    qty=st.integers(min_value=1, max_value=(1 << 63) - 1),
    frac=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
    n_intraday=st.integers(min_value=2, max_value=12),
)
@settings(max_examples=30, deadline=None, derandomize=True, database=None)
def test_prop_pass10b_rl_invariants(
    caps: list[float],
    r_up: float,
    w0: float,
    qty: int,
    frac: float,
    n_intraday: int,
) -> None:
    """Property (#1694 + Pass 10B-RL): Exact DN bipartition, MTM round-trip, partial liq."""
    from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
        ExecutionMicrostructureEngine,
        InstitutionalMarketRules,
        TransientPermanentImpactConfig,
        _dollar_neutral_max_gross,
    )
    from mars_titan.v15.rl_worlds.exchange_laws import CryptoExchangeLaw
    from mars_titan.v15.rl_worlds.world_stepper_v3 import MultiHorizonPnLTracker

    # 1) 9B-P0-3: _dollar_neutral_max_gross matches exact brute-force bipartition LP!
    n = len(caps)
    tot = sum(caps)
    best_bf = 0.0
    for mask in range(1 << (n - 1)):
        s_a = caps[0] + sum(caps[j + 1] for j in range(n - 1) if (mask >> j) & 1)
        best_bf = max(best_bf, 2.0 * min(s_a, tot - s_a))
    got = float(_dollar_neutral_max_gross(torch.tensor([caps], dtype=torch.float64))[0])
    assert got == pytest.approx(best_bf, abs=1e-12)

    # 2) 10B-P0-4: No-trade price round trip (1+r_up) then 1/(1+r_up)-1 gives exact equity == 1.0!
    r_dn = (1.0 / (1.0 + r_up)) - 1.0
    eng = ExecutionMicrostructureEngine(
        InstitutionalMarketRules(
            "US",
            pos_cap=1.0,
            gross_floor=0.0,
            hard_gross_floor_min=0.0,
            allow_v15_selective_abstention=True,
            gross_limit=2.0,
            enforce_dollar_neutral=False,
            us_commission_bps=0.0,
            us_base_spread_bps=0.0,
            us_gc_borrow_bps_annual=0.0,
            us_htb_borrow_bps_annual=0.0,
        ),
        impact_config=TransientPermanentImpactConfig(
            temporary_eta=0.0, transient_kappa=0.0, permanent_gamma=0.0
        ),
    )
    st0 = eng.init_state(1, 1)
    st0.weights = torch.tensor([[w0]])
    st0.sellable_inventory = torch.tensor([[w0]])
    st1, _ = eng.execute_step(
        st0,
        torch.tensor([[w0]]),
        sigma_phys=torch.tensor([[0.02]]),
        adv_phys=torch.tensor([[1e10]]),
        asset_mask=torch.tensor([[1.0]]),
        realized_return=torch.tensor([[r_up]]),
    )
    st2, _ = eng.execute_step(
        st1,
        st1.weights.clone(),
        sigma_phys=torch.tensor([[0.02]]),
        adv_phys=torch.tensor([[1e10]]),
        asset_mask=torch.tensor([[1.0]]),
        realized_return=torch.tensor([[r_dn]]),
    )
    assert float(st2.equity[0]) == pytest.approx(1.0, abs=1e-4)

    # 3) 10B-P1-14: Partial liquidation close quantity is ALWAYS strictly in [1, qty]!
    res = CryptoExchangeLaw.evaluate_liquidation_and_adl(
        entry_price=100.0,
        mark_price=92.0,
        signed_qty_micro=qty,
        leverage=10.0,
        mmr=0.05,
        c_liq=0.005,
        partial_liq_fraction=frac,
    )
    assert res.is_liquidated is True
    assert 1 <= res.partial_close_qty_micro <= qty

    # 4) 10B-P0-1 & 9B-P2-1: Intraday steps on one day collapse to 1 session & round-trip == 0.0!
    trk = MultiHorizonPnLTracker()
    nav0 = 1 << 54
    trk.record(nav0)
    for k in range(n_intraday - 1):
        trk.record(nav0 + (k + 1) * 1000, session_day_id=19000)
    trk.record(nav0, session_day_id=19000)
    assert len(trk.session_returns_fp64()) == 1
    assert trk.summary()["dd64_cum_return"] == 0.0


# ---------------------------------------------------------------------------
# 22. Pass 11B-RL Closure: Exact Counterexamples for ALL 16 Findings
#     (2 P0 + 9 P1 + 5 P2) + Deterministic Hypothesis Property Suite (#1694)
# ---------------------------------------------------------------------------


def test_pass11b_rl_all_16_closures_exact_witnesses(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """Exact executable witnesses closing EVERY Pass 11B-RL P0/P1/P2 finding."""
    from fractions import Fraction

    from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
        AntiRewardHackingConfig,
        CausalDROFlowConfig,
        CausalDROFlowExecutionPolicy,
        ExecutionMicrostructureEngine,
        InstitutionalAntiRewardHackingAuditor,
        InstitutionalEnvConfig,
        InstitutionalMarketRules,
        InstitutionalMultiRegimeRLEnv,
        InstitutionalSafeProjector,
        TransientPermanentImpactConfig,
        _dollar_neutral_max_gross,
        build_synthetic_institutional_tape,
    )
    from mars_titan.v15.rl_worlds.exact_math_py import (
        V15_CN_BOARD_IPO_UNLIMITED,
        V15_CN_BOARD_MAIN,
        V15_EXEC_LIMIT_UP,
        V15_EXEC_OK,
        V15_MARKET_CN_A,
        V15_MARKET_US_EQ,
        V15_SIM_INVALID_ARGUMENT,
        step_world_v3_py,
    )
    from mars_titan.v15.rl_worlds.exchange_laws import (
        CryptoExchangeLaw,
        USEquityExchangeLaw,
    )

    # --- P0-1 (`9B-P0-3` [PARTIAL]): n=13 cap vector `[0.11, 0.075] + [0.014]*11` -> 0.332! ---
    caps13 = torch.tensor([[0.11, 0.075] + [0.014] * 11], dtype=torch.float32)
    assert float(_dollar_neutral_max_gross(caps13)[0]) == pytest.approx(0.332, abs=1e-5)
    rules_13 = InstitutionalMarketRules.for_us(
        pos_cap=0.20,
        gross_floor=0.65,
        gross_limit=1.0,
        enforce_dollar_neutral=True,
        max_adv_participation=0.05,
        aum_usd=1e6,
    )
    eng_13 = ExecutionMicrostructureEngine(rules_13)
    st_13 = eng_13.init_state(1, 13)
    _, info_13 = eng_13.execute_step(
        st_13,
        torch.zeros((1, 13)),
        pacing_schedule=torch.ones((1, 13)),
        realized_return=torch.zeros((1, 13)),
        sigma_phys=torch.full((1, 13), 0.02),
        adv_phys=caps13 * 1e6 / 0.05,
        asset_mask=torch.ones((1, 13)),
        day_int=torch.tensor([1]),
        open_gap=torch.zeros((1, 13)),
        vix_level=torch.tensor([15.0]),
        index_return=torch.tensor([0.0]),
        project_target=False,
    )
    assert float(info_13["attainable_gross_floor"][0]) >= 0.3319
    tr_cash13 = dict(
        gross_returns=torch.zeros((4, 1)),
        net_returns_1x=torch.zeros((4, 1)),
        net_returns_2x=torch.zeros((4, 1)),
        net_returns_3x=torch.zeros((4, 1)),
        total_cost_1x=torch.zeros((4, 1)),
        gross_exposure=torch.zeros((4, 1), dtype=torch.float64),
        projected_gross_exposure=torch.full((4, 1), 0.65, dtype=torch.float64),
        attainable_gross_floor=info_13["attainable_gross_floor"].expand(4, 1).to(torch.float64),
        physical_attainable_gross=info_13["physical_attainable_gross"]
        .expand(4, 1)
        .to(torch.float64),
        post_proj_violation_rate=torch.zeros((4, 1), dtype=torch.float64),
        max_participation_realized=torch.zeros((4, 1), dtype=torch.float64),
        turnover=torch.zeros((4, 1), dtype=torch.float64),
    )
    rep_13 = InstitutionalAntiRewardHackingAuditor().audit_rollout_trace(tr_cash13, rules=rules_13)
    assert rep_13["realized_gross_floor_pass"] is False
    assert rep_13["all_invariants_pass"] is False

    # Also verify NP-hard LPT-killer 15-item partition via quantized subset-sum DP!
    caps_dp = torch.tensor([[0.06, 0.06, 0.04, 0.04, 0.04] + [0.001] * 10], dtype=torch.float64)
    assert float(_dollar_neutral_max_gross(caps_dp)[0]) == pytest.approx(0.25, abs=1e-4)

    # --- P0-2 (`11B-P0-1`): Projector self-consistency on Case A (unequal ADV caps) & Case B ---
    rules_a = InstitutionalMarketRules.for_us(
        pos_cap=0.80,
        gross_floor=0.65,
        gross_limit=1.0,
        enforce_dollar_neutral=True,
        max_adv_participation=0.05,
        aum_usd=1e6,
    )
    proj_a = InstitutionalSafeProjector(rules_a, enforce_adv_box_cap=True, adv_cap_days=1.5)
    adv_a = torch.tensor([[1e9, 0.28 * 1e6 / 0.075, 0.28 * 1e6 / 0.075]])
    w_proj_a = proj_a(torch.tensor([[0.5, 0.0, 1.0]]), asset_mask=torch.ones((1, 3)), adv_usd=adv_a)
    viol_a = proj_a.measure_violations(w_proj_a, asset_mask=torch.ones((1, 3)), adv_usd=adv_a)
    assert float(w_proj_a.abs().sum()) >= 0.65 - 1e-5
    assert float(viol_a["post_proj_violation_rate"]) == 0.0
    assert float(viol_a["max_gross_floor_viol"]) == 0.0

    proj_def = InstitutionalSafeProjector(InstitutionalMarketRules.for_us())
    tie = proj_def._deterministic_tiebreak(torch.zeros((1, 20)), torch.ones((1, 20)))
    w_raw_b = -(1e-5 * 8.0) * tie
    w_raw_b[0, 0] = 8.0
    w_proj_b = proj_def(w_raw_b, asset_mask=torch.ones((1, 20)))
    viol_b = proj_def.measure_violations(w_proj_b, asset_mask=torch.ones((1, 20)))
    assert float(w_proj_b.abs().sum()) >= 0.65 - 1e-5
    assert float(viol_b["post_proj_violation_rate"]) == 0.0
    assert float(viol_b["max_gross_floor_viol"]) == 0.0

    # --- P1-1 (`11B-P1-1`): V15_CN_BOARD_IPO_UNLIMITED (4) accepted in C++20 & Python! ---
    a_ipo = [
        AssetStateV3Py(
            asset_uid=0x11B10,
            market_id=V15_MARKET_CN_A,
            board_type=V15_CN_BOARD_IPO_UNLIMITED,
            lot_size_micro=100 * QTY_MICRO_SCALE,
            min_order_micro=100 * QTY_MICRO_SCALE,
        )
    ]
    acc_ipo = AccountStateV3Py(
        cash_femto=1_000_000 * FEMTO_SCALE, nav_femto=1_000_000 * FEMTO_SCALE
    )
    cfg_ipo = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=200, close_ts_ns=300)
    bar_ipo = [
        BarInputV3Py(
            prev_close_px_i64=10 * PRICE_TICK_SCALE,
            open_px_i64=15 * PRICE_TICK_SCALE,
            close_px_i64=15 * PRICE_TICK_SCALE,
            adv_micro=100_000 * QTY_MICRO_SCALE,
            target_delta_qty_micro=100 * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    st_py_i, _, _, tr_py_i = step_world_v3_py(cfg_ipo, a_ipo, bar_ipo, acc_ipo)
    st_cc_i, _, _, tr_cc_i, _ = native_bridge.step_world_v3(cfg_ipo, a_ipo, bar_ipo, acc_ipo)
    assert st_py_i == V15_SIM_OK and st_cc_i == V15_SIM_OK
    assert tr_py_i[0].exec_qty_micro == 100 * QTY_MICRO_SCALE and tr_py_i[0].reason == V15_EXEC_OK
    assert tr_cc_i[0] == tr_py_i[0]

    # --- P1-2 (`10B-P1-6`): market_id == 0 rejected in BOTH C++20 & Python! ---
    a_m0 = [AssetStateV3Py(asset_uid=0x11B20, market_id=0)]
    assert step_world_v3_py(cfg_ipo, a_m0, bar_ipo, acc_ipo)[0] == V15_SIM_INVALID_ARGUMENT
    assert native_bridge.step_world_v3(cfg_ipo, a_m0, bar_ipo, acc_ipo)[0] == (
        V15_SIM_INVALID_ARGUMENT
    )

    # --- P1-3 (`9B-P1-7`): Two-sided CN band skips ask=8.00 (<9.00), bid=12.00 (>11.00), LU ---
    a_cn = [
        AssetStateV3Py(
            asset_uid=0x11B30,
            market_id=V15_MARKET_CN_A,
            board_type=V15_CN_BOARD_MAIN,
            lot_size_micro=100 * QTY_MICRO_SCALE,
            min_order_micro=100 * QTY_MICRO_SCALE,
        )
    ]
    bk_low = FlatBookL2Py(last_ts_ns=100, has_committed_ts=1)
    bk_low.ask_px_i64[0] = 8 * PRICE_TICK_SCALE
    bk_low.ask_qty_i64[0] = 500 * QTY_MICRO_SCALE
    bk_low.ask_px_i64[1] = 10 * PRICE_TICK_SCALE
    bk_low.ask_qty_i64[1] = 500 * QTY_MICRO_SCALE
    w_cn2 = WorldStepperV3(
        a_cn,
        1_000_000 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=11, backend="verify_parity"),
        initial_books=[bk_low],
        bridge=native_bridge,
    )
    r_cn2 = w_cn2.step(
        [
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=10 * PRICE_TICK_SCALE,
                close_px_i64=10 * PRICE_TICK_SCALE,
                adv_micro=100_000 * QTY_MICRO_SCALE,
                target_delta_qty_micro=100 * QTY_MICRO_SCALE,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                has_book_l2=1,
            )
        ],
        decision_ts_ns=100,
        open_ts_ns=200,
        close_ts_ns=300,
    )
    assert r_cn2.trades[0].exec_px_i64 == 10 * PRICE_TICK_SCALE
    # Out-of-band ask=8.00 cannot unlock LIMIT_UP at open=11.00!
    bk_lu = FlatBookL2Py(last_ts_ns=100, has_committed_ts=1)
    bk_lu.ask_px_i64[0] = 8 * PRICE_TICK_SCALE
    bk_lu.ask_qty_i64[0] = 500 * QTY_MICRO_SCALE
    w_lu = WorldStepperV3(
        a_cn,
        1_000_000 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=12, backend="verify_parity"),
        initial_books=[bk_lu],
        bridge=native_bridge,
    )
    r_lu = w_lu.step(
        [
            BarInputV3Py(
                prev_close_px_i64=10 * PRICE_TICK_SCALE,
                open_px_i64=11 * PRICE_TICK_SCALE,
                close_px_i64=11 * PRICE_TICK_SCALE,
                adv_micro=100_000 * QTY_MICRO_SCALE,
                target_delta_qty_micro=100 * QTY_MICRO_SCALE,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                has_book_l2=1,
            )
        ],
        decision_ts_ns=100,
        open_ts_ns=200,
        close_ts_ns=300,
    )
    assert r_lu.trades[0].exec_qty_micro == 0 and r_lu.trades[0].reason == V15_EXEC_LIMIT_UP

    # --- P1-4 (`9B-P1-1`): Contradictory physical_attainable_gross=0.0 < att=0.65 FAILS! ---
    tr_contradict = dict(
        gross_returns=torch.full((4, 1), 0.01),
        net_returns_1x=torch.full((4, 1), 0.008),
        net_returns_2x=torch.full((4, 1), 0.006),
        net_returns_3x=torch.full((4, 1), 0.004),
        total_cost_1x=torch.full((4, 1), 0.002),
        gross_exposure=torch.zeros((4, 1)),
        projected_gross_exposure=torch.full((4, 1), 0.65),
        attainable_gross_floor=torch.full((4, 1), 0.65),
        physical_attainable_gross=torch.zeros((4, 1)),
        turnover=torch.full((4, 1), 0.1),
        post_proj_violation_rate=torch.zeros((4, 1)),
        max_participation_realized=torch.full((4, 1), 0.05),
    )
    rep_con = InstitutionalAntiRewardHackingAuditor().audit_rollout_trace(
        tr_contradict, rules=InstitutionalMarketRules.for_us()
    )
    assert rep_con["realized_gross_floor_pass"] is False
    assert rep_con["all_invariants_pass"] is False

    # --- P1-5 (`10B-P1-1`): n_assets=0 synthetic tape has finite vix & state_vec; NaN fails! ---
    tape0 = build_synthetic_institutional_tape(t_steps=4, n_assets=0, market="US", seed=1)
    assert tape0.vix_level is not None and bool(torch.isfinite(tape0.vix_level).all())
    rules_us = InstitutionalMarketRules.for_us()
    env0 = InstitutionalMultiRegimeRLEnv(
        tape0, InstitutionalEnvConfig(rules=rules_us, episode_len=4)
    )
    obs0 = env0.reset(batch_size=2)
    assert bool(torch.isfinite(obs0["state_vec"]).all())
    pol0 = CausalDROFlowExecutionPolicy(
        CausalDROFlowConfig(
            state_dim=int(obs0["state_vec"].shape[-1]),
            asset_feat_dim=int(obs0["asset_features"].shape[-1]),
            rules=rules_us,
        )
    )
    leak0 = InstitutionalAntiRewardHackingAuditor.audit_zero_future_peek(env0, pol0, batch_size=2)
    assert leak0 == 0.0
    # A policy returning NaN MUST NOT return 0.0 from audit_zero_future_peek!
    leak_nan = InstitutionalAntiRewardHackingAuditor.audit_zero_future_peek(
        env0,
        policy=lambda s, *_a, **_kw: {
            "target_weights": torch.zeros((s.shape[0], 0)),
            "pacing_schedule": torch.full((s.shape[0], 1), float("nan")),
        },  # type: ignore[arg-type]
        batch_size=2,
    )
    assert leak_nan == float("inf")

    # --- P1-6 (`10B-P1-12`): Negative impact coeffs & invalid auditor/margin rules rejected! ---
    with pytest.raises(ValueError, match="temporary_eta"):
        TransientPermanentImpactConfig(temporary_eta=-100.0)
    with pytest.raises(ValueError, match="spread_vol_beta"):
        TransientPermanentImpactConfig(spread_vol_beta=-100.0)
    with pytest.raises(ValueError, match="periods_per_year"):
        AntiRewardHackingConfig(periods_per_year=-1.0)
    with pytest.raises(ValueError, match="us_margin_max_leverage"):
        InstitutionalMarketRules("US", us_margin_max_leverage=-2.0)

    # --- P1-7 (`10B-P1-13`): certify_rollout(periods_per_year=0.4) rejected fail-closed! ---
    with pytest.raises(ValueError, match="periods_per_year"):
        w_cn2.certify_rollout(min_effective_samples=1, periods_per_year=0.4)

    # --- P1-8 (`11B-P1-2`): Asset 0 INT64_MIN + Asset 1 dup UID -> INVALID_ARGUMENT (1) both! ---
    a_p18 = [
        AssetStateV3Py(asset_uid=7, market_id=V15_MARKET_US_EQ),
        AssetStateV3Py(asset_uid=7, market_id=V15_MARKET_US_EQ),
    ]
    b_p18 = [
        BarInputV3Py(
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=100 * PRICE_TICK_SCALE,
            target_delta_qty_micro=-(1 << 63),
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        ),
        BarInputV3Py(
            open_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=100 * PRICE_TICK_SCALE,
            target_delta_qty_micro=0,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        ),
    ]
    assert step_world_v3_py(cfg_ipo, a_p18, b_p18, acc_ipo)[0] == V15_SIM_INVALID_ARGUMENT
    assert native_bridge.step_world_v3(cfg_ipo, a_p18, b_p18, acc_ipo)[0] == (
        V15_SIM_INVALID_ARGUMENT
    )

    # --- P1-9 (`11B-P1-3`): Exact Fraction comparison never falsely liquidates healthy mark! ---
    mark_long_ok = float(Fraction(900, 99))  # > 900/99 by +8.07e-16
    res_l_ok = CryptoExchangeLaw.evaluate_liquidation_and_adl(
        entry_price=10.0,
        mark_price=mark_long_ok,
        signed_qty_micro=QTY_MICRO_SCALE,
        leverage=10.0,
        mmr=0.005,
        c_liq=0.005,
    )
    assert res_l_ok.is_liquidated is False
    mark_short_ok = float(Fraction(1210, 101))  # < 1210/101 by 1.76e-17
    res_s_ok = CryptoExchangeLaw.evaluate_liquidation_and_adl(
        entry_price=11.0,
        mark_price=mark_short_ok,
        signed_qty_micro=-QTY_MICRO_SCALE,
        leverage=10.0,
        mmr=0.005,
        c_liq=0.005,
    )
    assert res_s_ok.is_liquidated is False

    # --- P2-2 (`11B-P2-2`): Insolvency (1 + net_1x <= 0) closes positions cleanly (w_next=0)! ---
    eng_ins = ExecutionMicrostructureEngine(
        InstitutionalMarketRules(
            "US",
            pos_cap=1.0,
            gross_floor=0.0,
            hard_gross_floor_min=0.0,
            allow_v15_selective_abstention=True,
            gross_limit=2.0,
            enforce_dollar_neutral=False,
            us_commission_bps=0.0,
            us_base_spread_bps=0.0,
            us_gc_borrow_bps_annual=0.0,
            us_htb_borrow_bps_annual=0.0,
        ),
        impact_config=TransientPermanentImpactConfig(
            temporary_eta=0.0, transient_kappa=0.0, permanent_gamma=0.0
        ),
    )
    st_i0 = eng_ins.init_state(1, 2)
    st_i0.weights.fill_(1.0)  # 2x leveraged gross=2.0 -> -60% return => net_1x = -1.20!
    st_i0.sellable_inventory.fill_(1.0)
    st_i1, _ = eng_ins.execute_step(
        st_i0,
        torch.ones((1, 2)),
        sigma_phys=torch.full((1, 2), 0.02),
        adv_phys=torch.full((1, 2), 1e10),
        asset_mask=torch.ones((1, 2)),
        realized_return=torch.full((1, 2), -0.60),
        project_target=False,
    )
    assert float(st_i1.weights.abs().max()) == 0.0
    assert float(st_i1.sellable_inventory.abs().max()) == 0.0

    # --- P2-3 (`11B-P2-3`): Negative htb_multiplier / calendar_days rejected with ValueError! ---
    with pytest.raises(ValueError, match="htb_multiplier"):
        USEquityExchangeLaw.daily_borrow_fee_femto(10_000 * FEMTO_SCALE, htb_multiplier=-1.0)
    with pytest.raises(ValueError, match="calendar_days"):
        USEquityExchangeLaw.daily_borrow_fee_femto(10_000 * FEMTO_SCALE, calendar_days=-1)


@given(
    caps13=st.lists(
        st.floats(min_value=0.005, max_value=0.25, allow_nan=False, allow_infinity=False),
        min_size=13,
        max_size=18,
    ),
    scores=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=16,
    ),
    adv_mults=st.lists(
        st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=16,
    ),
    entry_i=st.integers(min_value=5, max_value=50),
    lev_i=st.integers(min_value=2, max_value=20),
)
@settings(max_examples=30, deadline=None, derandomize=True, database=None)
def test_prop_pass11b_rl_invariants(
    caps13: list[float],
    scores: list[float],
    adv_mults: list[float],
    entry_i: int,
    lev_i: int,
) -> None:
    """Property (#1694 + Pass 11B-RL): Exact n>=13 bipartition, projector self-consistency, liq."""
    from decimal import Decimal
    from fractions import Fraction

    from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
        InstitutionalMarketRules,
        InstitutionalSafeProjector,
        _dollar_neutral_optimal_bipartition,
    )
    from mars_titan.v15.rl_worlds.exchange_laws import CryptoExchangeLaw

    # 1) 9B-P0-3: n>=13 optimal bipartition returns a strictly feasible real mask >= LPT!
    c_t = torch.tensor([caps13], dtype=torch.float64)
    g_opt, m_opt = _dollar_neutral_optimal_bipartition(c_t)
    s_a = float(torch.where(m_opt, c_t, torch.zeros_like(c_t)).sum())
    s_tot = float(c_t.sum())
    assert float(g_opt[0]) == pytest.approx(2.0 * min(s_a, s_tot - s_a), abs=1e-12)
    # Also >= sorted LPT lower bound!
    sa, sb = 0.0, 0.0
    for c_v in sorted(caps13, reverse=True):
        if sa <= sb:
            sa += c_v
        else:
            sb += c_v
    assert float(g_opt[0]) >= 2.0 * min(sa, sb) - 1e-12

    # 2) 11B-P0-1: Projector ALWAYS achieves post_proj_violation_rate == 0.0 on unequal ADV caps!
    k = min(len(scores), len(adv_mults))
    rules_p = InstitutionalMarketRules.for_us(
        pos_cap=0.50,
        gross_floor=0.65,
        gross_limit=1.0,
        enforce_dollar_neutral=True,
        max_adv_participation=0.05,
        aum_usd=1e6,
    )
    proj_p = InstitutionalSafeProjector(rules_p, enforce_adv_box_cap=True, adv_cap_days=1.5)
    w_in = torch.tensor([scores[:k]], dtype=torch.float32)
    adv_in = torch.tensor([[m * 0.50 * 1e6 / 0.075 for m in adv_mults[:k]]], dtype=torch.float32)
    am = torch.ones((1, k), dtype=torch.float32)
    w_out = proj_p(w_in, asset_mask=am, adv_usd=adv_in)
    viol = proj_p.measure_violations(w_out, asset_mask=am, adv_usd=adv_in)
    assert float(viol["post_proj_violation_rate"]) == 0.0

    # 3) 11B-P1-3: Exact rational comparison never falsely liquidates mark > p_liq_exact!
    p_liq_exact = Fraction(entry_i, 1) * (1 - Fraction(1, lev_i)) / Fraction(99, 100)
    mark_above = float(p_liq_exact)
    if Fraction(Decimal(str(mark_above))) > p_liq_exact:
        res_ok = CryptoExchangeLaw.evaluate_liquidation_and_adl(
            entry_price=float(entry_i),
            mark_price=mark_above,
            signed_qty_micro=QTY_MICRO_SCALE,
            leverage=float(lev_i),
            mmr=0.005,
            c_liq=0.005,
        )
        assert res_ok.is_liquidated is False


# ---------------------------------------------------------------------------
# 23. Pass 12B-RL Final Closure: Exact Counterexamples for FINAL 1 P0 + 3 P2
#     + Deterministic Hypothesis Property Suite (#1694)
# ---------------------------------------------------------------------------


def test_pass12b_rl_final_closure_exact_witnesses() -> None:
    """Exact executable witnesses closing Pass 12B-RL 9B-P0-3 (final) & 12B-P2-1..3."""
    from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
        ExecutionMicrostructureEngine,
        InstitutionalAntiRewardHackingAuditor,
        InstitutionalMarketRules,
        InstitutionalSafeProjector,
        TransientPermanentImpactConfig,
        _dollar_neutral_optimal_bipartition,
    )
    from mars_titan.v15.rl_worlds.exchange_laws import CryptoExchangeLaw

    # --- FINAL P0 (`9B-P0-3`): Default US cash-hider traps (n=13, 35, 63, 65, 263, 300)! ---
    rules_def = InstitutionalMarketRules.for_us()
    aud = InstitutionalAntiRewardHackingAuditor()
    eng_def = ExecutionMicrostructureEngine(rules_def)

    cash_hider_witnesses: list[tuple[str, list[float], float]] = [
        ("n=13", [511.501] * 4 + [1536.499 / 5.0] * 5 + [513.497 / 4.0] * 4, 0.3252),
        ("n=35", [127.51] * 16 + [115.543] * 10 + [900.41 / 9.0] * 9, 0.3260),
        (
            "n=63",
            [71.501] * 2 + [67.501] * 28 + [1098.986 / 17.0] * 17 + [963.984 / 16.0] * 16,
            0.3270,
        ),
        (
            "n=65_dust",
            [71.501] * 2
            + [67.501] * 28
            + [1098.986 / 17.0] * 17
            + [963.984 / 16.0] * 16
            + [1e-6] * 2,
            0.3270,
        ),
        (
            "n=263_dust",
            [71.501] * 2
            + [67.501] * 28
            + [1098.986 / 17.0] * 17
            + [963.984 / 16.0] * 16
            + [1e-6] * 200,
            0.3270,
        ),
        (
            "n=300_dust",
            [71.501] * 2
            + [67.501] * 28
            + [1098.986 / 17.0] * 17
            + [963.984 / 16.0] * 16
            + [1e-6] * 237,
            0.3270,
        ),
        # Pass 13B-RL Exploit A: multi-cap n=200/300/500 default-US tail-absorption traps!
        (
            "CH1_n200",
            [0.050] * 4 + [0.046] * 2 + [0.0265] * 3 + [0.0125 / 191.0] * 191,
            0.3280,
        ),
        (
            "CH2_n300",
            [0.050] * 4 + [0.046] * 2 + [0.0265] * 3 + [0.0125 / 291.0] * 291,
            0.3300,
        ),
        (
            "MEGA_TRAP_n500",
            [0.050] * 4 + [0.046] * 2 + [0.0265] * 3 + [0.0125 / 491.0] * 491,
            0.3330,
        ),
        # Pass 14B-RL Repro 1 (Mode C overshoot eviction traps) & Repro 3 (k_ls=128 blind spot)!
        (
            "overshoot_n79_101bps",
            [0.0050] * 64 + [0.00495] * 4 + [0.00405] * 6 + [0.00396] * 5,
            0.3280,
        ),
        (
            "BEYOND_KLS128_n185",
            [1.0] * 160 + [0.96] * 10 + [0.64] * 15,
            0.3260,
        ),
        # Pass 15B-RL 2-swap tail & mid-array tier-boundary traps (default US)!
        (
            "ReproA1_7v13_n84",
            [1.462] * 64 + [1.0] * 7 + [7.0 / 13.0] * 13,
            0.3260,
        ),
        (
            "ReproA1_jittered_n84",
            [1.462 + (k // 2) * 0.0005 for k in range(64)] + [1.0] * 7 + [7.0 / 13.0] * 13,
            0.3260,
        ),
        (
            "7v13_mid_dust_n284",
            [1.462] * 64 + [1.0] * 7 + [7.0 / 13.0] * 13 + [1e-5] * 200,
            0.3260,
        ),
        (
            "deep_tail_nh300_n320",
            [1.462] * 300 + [1.0] * 7 + [7.0 / 13.0] * 13,
            0.3260,
        ),
        (
            "mid_tier_boundary_n420",
            [1.462] * 200 + [1.0] * 7 + [7.0 / 13.0] * 13 + [0.50] * 200,
            0.3260,
        ),
    ]
    for label, raw_w, target_gross in cash_hider_witnesses:
        n_w = len(raw_w)
        s_raw = sum(raw_w)
        caps_w = torch.tensor([[x * (target_gross / s_raw) for x in raw_w]], dtype=torch.float32)
        g_est, m_est = _dollar_neutral_optimal_bipartition(caps_w)
        assert float(g_est[0]) >= target_gross - 1e-4, f"{label}: g_est={float(g_est[0])}"
        assert float(g_est[0]) >= 0.325, f"{label}: g_est={float(g_est[0])} < 0.325"
        # Mask must strictly verify the returned achievable gross
        caps_w64 = caps_w.to(torch.float64)
        sa = float(torch.where(m_est, caps_w64, torch.zeros_like(caps_w64)).sum())
        sb = float(caps_w64.sum()) - sa
        assert 2.0 * min(sa, sb) == pytest.approx(float(g_est[0]), abs=1e-5)

        st0 = eng_def.init_state(1, n_w, device=torch.device("cpu"))
        _, info_w = eng_def.execute_step(
            st0,
            torch.zeros((1, n_w)),
            pacing_schedule=torch.ones((1, n_w)),
            realized_return=torch.zeros((1, n_w)),
            sigma_phys=torch.full((1, n_w), 0.02),
            adv_phys=caps_w * rules_def.aum_usd / rules_def.max_adv_participation,
            asset_mask=torch.ones((1, n_w)),
            day_int=torch.tensor([1]),
            open_gap=torch.zeros((1, n_w)),
            vix_level=torch.tensor([15.0]),
            index_return=torch.tensor([0.0]),
            project_target=False,
        )
        trace_w = dict(
            gross_returns=torch.zeros((4, 1)),
            net_returns_1x=torch.zeros((4, 1)),
            net_returns_2x=torch.zeros((4, 1)),
            net_returns_3x=torch.zeros((4, 1)),
            total_cost_1x=torch.zeros((4, 1)),
            gross_exposure=torch.zeros((4, 1), dtype=torch.float64),
            projected_gross_exposure=torch.full((4, 1), 0.65, dtype=torch.float64),
            attainable_gross_floor=info_w["attainable_gross_floor"].expand(4, 1).to(torch.float64),
            physical_attainable_gross=info_w["physical_attainable_gross"]
            .expand(4, 1)
            .to(torch.float64),
            post_proj_violation_rate=torch.zeros((4, 1), dtype=torch.float64),
            max_participation_realized=torch.zeros((4, 1), dtype=torch.float64),
            turnover=torch.zeros((4, 1), dtype=torch.float64),
        )
        res_w = aud.audit_rollout_trace(trace_w, rules=rules_def)
        assert res_w["realized_gross_floor_pass"] is False, f"{label} waived cash hider!"
        assert res_w["all_invariants_pass"] is False, f"{label} passed all_invariants!"

    # 13B-P2-1 + Exploit B: Non-vacuous default-US InstitutionalSafeProjector on n=300 where
    # post-boost cap_eff.sum() == 0.656 and exact achievable max_gross == 0.652 >= 0.65!
    proj_def = InstitutionalSafeProjector(rules_def, enforce_adv_box_cap=True, adv_cap_days=1.0)
    target_rem = 4 * 0.040 + 3 * 0.030 + 0.006  # 0.256
    s_rem = 0.400 * target_rem / (1.35 - target_rem)
    boost = 1.35 / (0.400 + s_rem)
    raw_liq_300 = [0.50] * 8 + [
        x / boost for x in ([0.040] * 4 + [0.030] * 3 + [0.006 / 285.0] * 285)
    ]
    adv_300 = torch.tensor([raw_liq_300], dtype=torch.float32) * (
        rules_def.aum_usd / rules_def.max_adv_participation
    )
    am_300 = torch.ones((1, 300), dtype=torch.float32)
    cap_eff_300, _ = proj_def.compute_asset_caps(am_300, asset_mask=am_300, adv_usd=adv_300)
    assert float(cap_eff_300.sum()) == pytest.approx(0.656, abs=1e-4)
    g_cap_300, _ = _dollar_neutral_optimal_bipartition(cap_eff_300)
    assert float(g_cap_300[0]) == pytest.approx(0.652, abs=1e-4)
    w_proj_zero = proj_def(torch.zeros((1, 300)), asset_mask=am_300, adv_usd=adv_300)
    assert float(w_proj_zero.abs().sum()) >= 0.65 - 1e-5
    viol_proj = proj_def.measure_violations(w_proj_zero, asset_mask=am_300, adv_usd=adv_300)
    assert float(viol_proj["post_proj_violation_rate"]) == 0.0
    # Sub-0.65 dollar-neutral portfolio (gross=0.6485 < 0.65) MUST be flagged with vr == 1.0!
    w_sub = w_proj_zero * (0.6485 / float(w_proj_zero.abs().sum()))
    viol_sub = proj_def.measure_violations(w_sub, asset_mask=am_300, adv_usd=adv_300)
    assert float(viol_sub["post_proj_violation_rate"]) == 1.0
    assert float(viol_sub["max_gross_floor_viol"]) > 1.4e-3

    # Also verify non-vacuous tight-floor n=35 projector (gross_limit=0.652 -> zero cap boost!)
    raw_35 = [127.51] * 16 + [115.543] * 10 + [900.41 / 9.0] * 9
    caps_35_hi = torch.tensor([[x * (0.652 / sum(raw_35)) for x in raw_35]], dtype=torch.float32)
    # Scale invariance across extreme 1e-35 and 1e6 scales!
    for sc in (1e-35, 1e6):
        c_sc = caps_35_hi.to(torch.float64) * sc
        g_sc, _ = _dollar_neutral_optimal_bipartition(c_sc)
        assert float(g_sc[0]) == pytest.approx(0.652 * sc, rel=1e-4)

    # Mode C witness (n=99): 64 head items summing to 0.500 + 35 EQUAL tail items summing to 0.154
    # where exact DN puts H_a=0.327 on side A and H_b=0.173 + ALL 35 tail items (0.154) on side B!
    raw_99_mode_c = [0.025] * 10 + [0.0077] * 10 + [0.173 / 44.0] * 44 + [0.154 / 35.0] * 35
    c99_mc = torch.tensor([raw_99_mode_c], dtype=torch.float64)
    g99_mc, _ = _dollar_neutral_optimal_bipartition(c99_mc)
    assert float(g99_mc[0]) == pytest.approx(0.654, abs=1e-4)

    # Pass 14B-RL Repro 2: Default-US InstitutionalSafeProjector Exploit B on n=79!
    u79 = 0.5520 / 74.78
    rem_caps_79 = [u79] * 62 + [0.99 * u79] * 4 + [0.81 * u79] * 6 + [0.792 * u79] * 5
    s_rem_79 = 0.100 * sum(rem_caps_79) / (1.35 - sum(rem_caps_79))
    boost_79 = 1.35 / (0.100 + s_rem_79)
    raw_liq_79 = [0.50, 0.50] + [x / boost_79 for x in rem_caps_79]
    adv_79 = torch.tensor([raw_liq_79], dtype=torch.float32) * (
        rules_def.aum_usd / rules_def.max_adv_participation
    )
    am_79 = torch.ones((1, 79), dtype=torch.float32)
    cap_eff_79, _ = proj_def.compute_asset_caps(am_79, asset_mask=am_79, adv_usd=adv_79)
    assert float(cap_eff_79.sum()) == pytest.approx(0.652, abs=1e-4)
    g_cap_79, _ = _dollar_neutral_optimal_bipartition(cap_eff_79)
    assert float(g_cap_79[0]) >= 0.6515
    w_proj_79 = proj_def(torch.zeros((1, 79)), asset_mask=am_79, adv_usd=adv_79)
    assert float(w_proj_79.abs().sum()) >= 0.65 - 1e-5
    viol_79 = proj_def.measure_violations(w_proj_79, asset_mask=am_79, adv_usd=adv_79)
    assert float(viol_79["post_proj_violation_rate"]) == 0.0
    w_sub_79 = w_proj_79 * (0.6496 / float(w_proj_79.abs().sum()))
    viol_sub_79 = proj_def.measure_violations(w_sub_79, asset_mask=am_79, adv_usd=adv_79)
    assert float(viol_sub_79["post_proj_violation_rate"]) == 1.0
    assert float(viol_sub_79["max_gross_floor_viol"]) > 3e-4

    # Pass 15B-RL Repro B1 (0.6520) & B2 (0.6505): Default-US InstitutionalSafeProjector n=84!
    for target_cap_84, sub_gross_84 in ((0.6520, 0.64956), (0.6505, 0.64810)):
        a_b = (target_cap_84 - 0.100) / (62 * 1.462 + 14.0)
        rem_b = [1.462 * a_b] * 62 + [a_b] * 7 + [a_b * 7.0 / 13.0] * 13
        s_rem_b = 0.100 * sum(rem_b) / (1.35 - sum(rem_b))
        boost_b = 1.35 / (0.100 + s_rem_b)
        raw_liq_b = [0.50, 0.50] + [x / boost_b for x in rem_b]
        adv_84 = torch.tensor([raw_liq_b], dtype=torch.float32) * (
            rules_def.aum_usd / rules_def.max_adv_participation
        )
        am_84 = torch.ones((1, 84), dtype=torch.float32)
        cap_eff_84, _ = proj_def.compute_asset_caps(am_84, asset_mask=am_84, adv_usd=adv_84)
        assert float(cap_eff_84.sum()) == pytest.approx(target_cap_84, abs=1e-4)
        g_cap_84, _ = _dollar_neutral_optimal_bipartition(cap_eff_84)
        assert float(g_cap_84[0]) >= target_cap_84 - 1e-4
        w_proj_84 = proj_def(torch.zeros((1, 84)), asset_mask=am_84, adv_usd=adv_84)
        assert float(w_proj_84.abs().sum()) >= 0.65 - 1e-5
        viol_84 = proj_def.measure_violations(w_proj_84, asset_mask=am_84, adv_usd=adv_84)
        assert float(viol_84["post_proj_violation_rate"]) == 0.0
        w_sub_84 = w_proj_84 * (sub_gross_84 / float(w_proj_84.abs().sum()))
        viol_sub_84 = proj_def.measure_violations(w_sub_84, asset_mask=am_84, adv_usd=adv_84)
        assert float(viol_sub_84["post_proj_violation_rate"]) == 1.0
        assert float(viol_sub_84["max_gross_floor_viol"]) > 3e-4

    # --- P2-1 (`12B-P2-1`): InstitutionalMarketRules residual validation gaps ---
    with pytest.raises(ValueError, match="cn_board_limits"):
        InstitutionalMarketRules.for_cn(cn_board_limits=(0.10, 0.20))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Boolean not allowed"):
        InstitutionalMarketRules.for_cn(cn_board_limits=(0.10, True, 0.05))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="carryover_decay"):
        InstitutionalMarketRules.for_us(carryover_decay=2.0)
    with pytest.raises(TypeError, match="enforce_dollar_neutral"):
        InstitutionalMarketRules.for_us(enforce_dollar_neutral="False")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cn_t_plus_1_lock"):
        InstitutionalMarketRules.for_cn(cn_t_plus_1_lock="False")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="trading_halt_freeze"):
        InstitutionalMarketRules.for_us(trading_halt_freeze="False")  # type: ignore[arg-type]

    # --- P2-2 (`12B-P2-2`): CN csi300_hedged insolvency zeroes hedge_weight alongside w_next! ---
    rules_cn_h = InstitutionalMarketRules.for_cn(
        cn_mode="csi300_hedged",
        pos_cap=1.0,
        gross_floor=0.0,
        hard_gross_floor_min=0.0,
        allow_v15_selective_abstention=True,
        gross_limit=1.0,
        cn_commission_bps=0.0,
        cn_transfer_fee_bps=0.0,
        cn_stamp_duty_sell_bps=0.0,
        cn_base_spread_bps=0.0,
        cn_csi300_hedge_fee_bps=0.0,
    )
    eng_cn_h = ExecutionMicrostructureEngine(
        rules_cn_h,
        impact_config=TransientPermanentImpactConfig(
            temporary_eta=0.0, transient_kappa=0.0, permanent_gamma=0.0
        ),
    )
    st_ch0 = eng_cn_h.init_state(1, 1)
    st_ch0.weights.fill_(1.0)
    st_ch0.sellable_inventory.fill_(1.0)
    st_ch1, info_ch = eng_cn_h.execute_step(
        st_ch0,
        torch.ones((1, 1)),
        sigma_phys=torch.tensor([[0.02]]),
        adv_phys=torch.tensor([[1e10]]),
        asset_mask=torch.tensor([[1.0]]),
        realized_return=torch.tensor([[-0.90]]),
        index_return=torch.tensor([0.25]),
        project_target=False,
    )
    assert float(info_ch["net_return_1x"][0]) <= -1.0
    assert float(st_ch1.weights.abs().max()) == 0.0
    assert float(st_ch1.hedge_weight[0]) == 0.0

    # --- P2-3 (`12B-P2-3`): CryptoExchangeLaw extreme 1e308 display-cast never overflows! ---
    p_liq_ext, p_bank_ext = CryptoExchangeLaw.isolated_linear_liq_and_bankruptcy(
        entry_price=1e308, leverage=0.5, side=-1, mmr=0.005, c_liq=0.005
    )
    assert math.isinf(p_liq_ext) and p_liq_ext > 0
    assert math.isinf(p_bank_ext) and p_bank_ext > 0
    p_liq_tk, p_bank_tk = CryptoExchangeLaw.isolated_linear_liq_and_bankruptcy(
        entry_price=1e308, leverage=0.5, side=-1, mmr=0.005, c_liq=0.005, tick_size=0.01
    )
    assert math.isinf(p_liq_tk) and math.isinf(p_bank_tk)
    liq_ext = CryptoExchangeLaw.evaluate_liquidation_and_adl(
        entry_price=1e308,
        mark_price=1e308,
        signed_qty_micro=-QTY_MICRO_SCALE,
        leverage=0.5,
        mmr=0.005,
        c_liq=0.005,
    )
    assert liq_ext.is_liquidated is False
    assert math.isinf(liq_ext.liquidation_price) and liq_ext.liquidation_price > 0
    assert math.isinf(liq_ext.bankruptcy_price) and liq_ext.bankruptcy_price > 0


@given(
    caps14=st.lists(
        st.floats(min_value=0.001, max_value=0.25, allow_nan=False, allow_infinity=False),
        min_size=13,
        max_size=14,
    ),
    tier_a=st.floats(min_value=50.0, max_value=150.0, allow_nan=False, allow_infinity=False),
    tier_b=st.floats(min_value=30.0, max_value=120.0, allow_nan=False, allow_infinity=False),
    k1=st.integers(min_value=3, max_value=15),
    k2=st.integers(min_value=3, max_value=15),
    k3=st.integers(min_value=3, max_value=15),
    k_tail=st.integers(min_value=70, max_value=260),
    tail_frac=st.floats(min_value=0.02, max_value=0.30, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=25, deadline=None, derandomize=True, database=None)
def test_prop_pass12b_rl_invariants(
    caps14: list[float],
    tier_a: float,
    tier_b: float,
    k1: int,
    k2: int,
    k3: int,
    k_tail: int,
    tail_frac: float,
) -> None:
    """Property (#1694 + Pass 12B/13B): Exact n<=14, n=15..60 dual FPTAS, & n>64 tail absorption."""
    from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
        _dollar_neutral_optimal_bipartition,
    )

    # 1) Exact 2^(n-1) optimality for n in {13, 14}
    n14 = len(caps14)
    c14 = torch.tensor([caps14], dtype=torch.float64)
    g14, m14 = _dollar_neutral_optimal_bipartition(c14)
    tot14 = sum(caps14)
    sa14 = float(torch.where(m14, c14, torch.zeros_like(c14)).sum())
    assert float(g14[0]) == pytest.approx(2.0 * min(sa14, tot14 - sa14), abs=1e-12)
    # Check exact brute force
    idx = torch.arange(1 << (n14 - 1), dtype=torch.int64).unsqueeze(1)
    sh = torch.arange(n14 - 1, dtype=torch.int64).unsqueeze(0)
    ms = torch.cat(
        [
            torch.ones((1 << (n14 - 1), 1), dtype=torch.float64),
            ((idx >> sh) & 1).to(torch.float64),
        ],
        dim=1,
    )
    ss = (c14 @ ms.t()).squeeze(0)
    bf14 = float((2.0 * torch.minimum(ss, (tot14 - ss).clamp_min(0.0))).max())
    assert float(g14[0]) == pytest.approx(bf14, abs=1e-12)

    # 2) Multi-tier exact-half-partitionable instance of size 2*(k1+k2) or k1+k2+k3 (n=15..60):
    # Construct two explicit equal-sum halves so exact global max == S_tot!
    half_sum = k1 * tier_a + k2 * tier_b
    tier_c = half_sum / float(k3)
    raw_multi = [tier_a] * k1 + [tier_b] * k2 + [tier_c] * k3
    c_m = torch.tensor([[x * (0.654 / sum(raw_multi)) for x in raw_multi]], dtype=torch.float64)
    g_m, m_m = _dollar_neutral_optimal_bipartition(c_m)
    sa_m = float(torch.where(m_m, c_m, torch.zeros_like(c_m)).sum())
    assert float(g_m[0]) == pytest.approx(2.0 * min(sa_m, 0.654 - sa_m), abs=1e-12)
    assert float(g_m[0]) >= 0.654 * (1.0 - 5e-4)

    # 3) Pass 13B-RL n > 64 multi-cap tail absorption: Side A = head_a, Side B = head_b + tail!
    # Guarantee exact global optimum == 0.654 where tail absorbs head gap (H_a - H_b == S_tail).
    s_half = 0.327
    s_tail = s_half * tail_frac
    head_a = [s_half / 6.0] * 6
    head_b = [(s_half - s_tail) / 5.0] * 5
    tail_items = [s_tail / float(k_tail)] * k_tail
    c_gt64 = torch.tensor([head_a + head_b + tail_items], dtype=torch.float64)
    g_gt64, m_gt64 = _dollar_neutral_optimal_bipartition(c_gt64)
    sa_gt64 = float(torch.where(m_gt64, c_gt64, torch.zeros_like(c_gt64)).sum())
    assert float(g_gt64[0]) == pytest.approx(2.0 * min(sa_gt64, 0.654 - sa_gt64), abs=1e-12)
    assert float(g_gt64[0]) >= 0.654 * (1.0 - 5e-4)


def test_native_ubsan_i64min_and_1926_zero_init_book_parity(
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """0-bit C++20==Python regressions for NATIVE-P0-UBSAN-01 & NATIVE-P1-1926-01."""
    # 1. NATIVE-P0-UBSAN-01: INT64_MIN qty_micro / ow_trans / ow_perm / funding_rate_ppb
    # MUST return V15_SIM_INVALID_ARGUMENT in both engines with zero signed-negation UB!
    acc = AccountStateV3Py(cash_femto=1_000 * FEMTO_SCALE, nav_femto=1_000 * FEMTO_SCALE)
    cfg = StepConfigV3Py(
        decision_ts_ns=100,
        open_ts_ns=200,
        close_ts_ns=300,
        enforce_margin_and_bankruptcy=1,
        margin_mode=2,
        max_leverage_x=2,
    )
    bar = BarInputV3Py(
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=100 * PRICE_TICK_SCALE,
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
    )
    for bad_asset, bad_bar in (
        (
            AssetStateV3Py(
                asset_uid=192601,
                market_id=V15_MARKET_US_EQ,
                qty_micro=I64_MIN,
                last_valid_mark_px_i64=100 * PRICE_TICK_SCALE,
            ),
            bar,
        ),
        (
            AssetStateV3Py(asset_uid=192602, market_id=V15_MARKET_US_EQ, ow_trans_q32=I64_MIN),
            bar,
        ),
        (
            AssetStateV3Py(asset_uid=192603, market_id=V15_MARKET_US_EQ, ow_perm_q32=I64_MIN),
            bar,
        ),
        (
            AssetStateV3Py(asset_uid=192604, market_id=V15_MARKET_US_EQ),
            BarInputV3Py(
                open_px_i64=100 * PRICE_TICK_SCALE,
                close_px_i64=100 * PRICE_TICK_SCALE,
                funding_rate_ppb=I64_MIN,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            ),
        ),
    ):
        assert step_world_v3_py(cfg, [bad_asset], [bad_bar], acc)[0] == V15_SIM_INVALID_ARGUMENT
        assert (
            native_bridge.step_world_v3(cfg, [bad_asset], [bad_bar], acc)[0]
            == V15_SIM_INVALID_ARGUMENT
        )

    # 2. NATIVE-P1-1926-01: Zero-initialized FlatBookL2Py with populated quotes MUST succeed on
    # pre-1970 (1926-01-04) negative timestamps, stamp has_committed_ts=1, then reject backdate!
    ts_1926_open = -16068 * 86_400_000_000_000
    bk_py = FlatBookL2Py(last_ts_ns=0, has_committed_ts=0)
    bk_py.bid_px_i64[0] = 49 * PRICE_TICK_SCALE
    bk_py.bid_qty_i64[0] = 500 * QTY_MICRO_SCALE
    bk_py.ask_px_i64[0] = 50 * PRICE_TICK_SCALE
    bk_py.ask_qty_i64[0] = 500 * QTY_MICRO_SCALE
    bk_cc = bk_py.clone()

    a_1926 = AssetStateV3Py(asset_uid=192605, market_id=V15_MARKET_US_EQ)
    acc_1926 = AccountStateV3Py(cash_femto=100_000 * FEMTO_SCALE, nav_femto=100_000 * FEMTO_SCALE)
    cfg_1926 = StepConfigV3Py(
        decision_ts_ns=ts_1926_open - 1000,
        open_ts_ns=ts_1926_open,
        close_ts_ns=ts_1926_open + 1000,
        enforce_margin_and_bankruptcy=1,
        margin_mode=1,
        max_leverage_x=1,
    )
    b_1926 = BarInputV3Py(
        open_px_i64=50 * PRICE_TICK_SCALE,
        close_px_i64=50 * PRICE_TICK_SCALE,
        target_delta_qty_micro=10 * QTY_MICRO_SCALE,
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        has_book_l2=1,
    )
    books_py = [bk_py]
    books_cc = [bk_cc]
    st_py, na_py, nacc_py, tr_py = step_world_v3_py(
        cfg_1926, [a_1926], [b_1926], acc_1926, books_py
    )
    st_cc, na_cc, nacc_cc, tr_cc, _ = native_bridge.step_world_v3(
        cfg_1926, [a_1926], [b_1926], acc_1926, books_cc
    )
    assert st_py == st_cc == V15_SIM_OK
    assert tr_py[0].exec_qty_micro == tr_cc[0].exec_qty_micro == 10 * QTY_MICRO_SCALE
    assert na_py == na_cc and nacc_py == nacc_cc
    assert (
        books_py[0] == books_cc[0]
        and books_cc[0].has_committed_ts == 1
        and books_cc[0].last_ts_ns == ts_1926_open
    )

    # Backdated query at ts_1926_open - 1 MUST fail closed now that book is committed!
    q_py = book_query_and_deplete_level_py(
        books_py[0], 1, 50 * PRICE_TICK_SCALE, 500 * QTY_MICRO_SCALE, ts_1926_open - 1, Q32_ONE, 10
    )
    q_cc = native_bridge.book_query_and_deplete(
        books_cc[0], 1, 50 * PRICE_TICK_SCALE, 500 * QTY_MICRO_SCALE, ts_1926_open - 1, Q32_ONE, 10
    )
    assert q_py[0] == q_cc[0] == V15_SIM_INVALID_ARGUMENT


def test_static_p1_03_uid_scoped_0700_build_dir_and_pre_cdll_security(
    tmp_path: Path,
    native_bridge: V15NativeWorldSimBridge,
) -> None:
    """[STATIC-P1-03]: UID-scoped 0o700 build dir & fail-closed pre-CDLL/cache security checks."""
    import hashlib
    import os
    import stat
    import tempfile

    from mars_titan.v15.rl_worlds.exact_math_py import (
        DEFAULT_NATIVE_BUILD_DIR,
        _repo_root,
        build_v15_native_library,
    )

    uid = os.getuid()
    expected_default = Path(tempfile.gettempdir()) / f"v15_native_build_uid_{uid}"
    assert DEFAULT_NATIVE_BUILD_DIR == expected_default
    assert (os.lstat(DEFAULT_NATIVE_BUILD_DIR).st_mode & 0o777) == 0o700
    assert os.lstat(DEFAULT_NATIVE_BUILD_DIR).st_uid == uid

    # Compute exact cached .so name to reproduce #1869 squatting attack vectors.
    root = _repo_root()
    hdr_bytes = (root / "native" / "include" / "v15_exact_math.hpp").read_bytes()
    src_bytes = (root / "native" / "src" / "v15_world_sim_core.cpp").read_bytes()
    src_hash = hashlib.sha256(hdr_bytes + src_bytes + b"o3_fpco").hexdigest()
    so_name = f"libv15_world_sim_core_{src_hash[:16]}.so"

    # 1. Pre-planted non-ELF squatted payload MUST be rejected before reuse and before CDLL!
    d_nonelf = tmp_path / "nonelf_dir"
    os.mkdir(d_nonelf, 0o700)
    os.chmod(d_nonelf, 0o700)
    bad_nonelf = d_nonelf / so_name
    bad_nonelf.write_bytes(b"NOT_EVEN_AN_ELF_BINARY_SQUATTED_BY_OTHER_USER")
    os.chmod(bad_nonelf, 0o700)
    with pytest.raises(PermissionError, match="non-ELF"):
        build_v15_native_library(build_dir=d_nonelf, force_rebuild=False)
    with pytest.raises(PermissionError, match="non-ELF"):
        V15NativeWorldSimBridge(so_path=bad_nonelf)

    # 2. World-writable / group-writable .so (even with valid ELF bytes!) MUST fail closed!
    d_ww_so = tmp_path / "ww_so_dir"
    os.mkdir(d_ww_so, 0o700)
    os.chmod(d_ww_so, 0o700)
    real_elf_bytes = native_bridge.so_path.read_bytes()
    ww_so = d_ww_so / so_name
    ww_so.write_bytes(real_elf_bytes)
    os.chmod(ww_so, 0o666)
    with pytest.raises(PermissionError, match="group/world-writable"):
        build_v15_native_library(build_dir=d_ww_so, force_rebuild=False)
    with pytest.raises(PermissionError, match="group/world-writable"):
        V15NativeWorldSimBridge(so_path=ww_so)

    # 3. Symlink .so (valid target AND dangling) MUST fail closed!
    d_sym_so = tmp_path / "sym_so_dir"
    os.mkdir(d_sym_so, 0o700)
    os.chmod(d_sym_so, 0o700)
    sym_so = d_sym_so / so_name
    os.symlink(native_bridge.so_path, sym_so)
    with pytest.raises(PermissionError, match="symlink shared library"):
        build_v15_native_library(build_dir=d_sym_so, force_rebuild=False)
    with pytest.raises(PermissionError, match="symlink shared library"):
        V15NativeWorldSimBridge(so_path=sym_so)

    d_dang = tmp_path / "dangling_sym_dir"
    os.mkdir(d_dang, 0o700)
    os.chmod(d_dang, 0o700)
    os.symlink(tmp_path / "nonexistent.so", d_dang / so_name)
    with pytest.raises(PermissionError, match="symlink shared library"):
        build_v15_native_library(build_dir=d_dang, force_rebuild=False)

    # 4. World-writable build_dir & symlink build_dir MUST fail closed!
    d_ww_dir = tmp_path / "world_writable_dir"
    os.mkdir(d_ww_dir, 0o777)
    os.chmod(d_ww_dir, 0o777)
    with pytest.raises(PermissionError, match="group/world-writable"):
        build_v15_native_library(build_dir=d_ww_dir, force_rebuild=False)

    d_sym_target = tmp_path / "sym_target_dir"
    os.mkdir(d_sym_target, 0o700)
    os.chmod(d_sym_target, 0o700)
    d_sym_dir = tmp_path / "symlink_build_dir"
    os.symlink(d_sym_target, d_sym_dir)
    with pytest.raises(PermissionError, match="symlink native build directory"):
        build_v15_native_library(build_dir=d_sym_dir, force_rebuild=False)

    # 5. Valid 0o700 dir + owner-only ELF .so passes cache reuse and CDLL cleanly!
    d_good = tmp_path / "good_private_dir"
    os.mkdir(d_good, 0o700)
    os.chmod(d_good, 0o700)
    good_so = d_good / so_name
    good_so.write_bytes(real_elf_bytes)
    os.chmod(good_so, 0o700)
    assert build_v15_native_library(build_dir=d_good, force_rebuild=False) == good_so
    assert stat.S_ISREG(os.lstat(good_so).st_mode)
    ok_bridge = V15NativeWorldSimBridge(so_path=good_so)
    assert ok_bridge.exp_neg_q32(0) == Q32_ONE

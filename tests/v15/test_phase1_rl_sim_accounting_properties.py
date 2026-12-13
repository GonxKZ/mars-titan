"""Phase 1 (P0.0 + P0.5) Permanent Red-Green Property & Accounting Suite.

Locks:
- BUILD-01: x86-64 C++20 `-Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` clean build,
  unused-variable regression mutant kill, and 0-ULP bit-exact `v15_native_soa9_clean_and_sort_f64`
  SIMD vs portable scalar parity.
- RL-02: Real CN cash (1x), US Reg-T (2x / 25%-30%), US Portfolio Margin (15% net + 10% hedged),
  and Crypto Perp tiered MMR (0.4%-5.0% + 0.5% liquidation fee) buying-power clipping, margin debit
  interest, maintenance liquidation, absorbing bankruptcy (`nav=0` forever, both overnight gap &
  intraday close crash), risk-reducing order allowance, and 0-bit C++20 <-> Python <-> OpenMP SoA
  SHA-256 parity.
- RL-04: Intraday -10% SEC Rule 201 SSR (`low_px_i64` + open -10% gap, exact trigger day + 1 next
  trading day), separated signed `funding_pnl_femto` vs monotonic non-negative `fees_femto`,
  independent dual `i128`/FP64 `DoubleEntryAccountingVerifier` (0-femto conservation + 15 hostile
  tamper kills), terminal liquidation cost estimation, and Exp A4.1-A4.7 golden fixtures.

Governance:
- 100% CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero Mode B timestamps (`< 2024-01-01T00:00:00Z`).
- Deterministic Hypothesis profiles (`derandomize=True, database=None, deadline=None`).
- Explicit `match=` regex on 100% of `pytest.raises(...)`.
- Non-vacuous positive controls paired with every rejection invariant.
"""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from mars_titan.v15.rl_worlds.double_entry_ledger import (
    AccountingViolationError,
    DoubleEntryAccountingVerifier,
)
from mars_titan.v15.rl_worlds.exact_math_py import (
    CRYPTO_LIQ_FEE_PPB,
    DEFAULT_MARGIN_DEBIT_DAILY_PPB,
    FEMTO_SCALE,
    PRICE_TICK_SCALE,
    Q32_ONE,
    QTY_MICRO_SCALE,
    TRAD_BIT_HALTED,
    TRAD_BITS_DEFAULT_OPEN,
    V15_EXEC_BANKRUPT_HALT,
    V15_EXEC_INSUFFICIENT_BUYING_POWER,
    V15_EXEC_MARGIN_LIQUIDATION,
    V15_EXEC_OK,
    V15_EXEC_SSR_BLOCKED,
    V15_MARGIN_AUTO,
    V15_MARGIN_CASH,
    V15_MARGIN_CRYPTO_PERP,
    V15_MARGIN_PORTFOLIO,
    V15_MARGIN_REG_T,
    V15_MARKET_CN_A,
    V15_MARKET_CRYPTO_24X7,
    V15_MARKET_US_EQ,
    V15_SIM_INVALID_ARGUMENT,
    V15_SIM_OK,
    AccountStateV3Py,
    AssetStateV3Py,
    BarInputV3Py,
    StepConfigV3Py,
    TradeOutputV3Py,
    V15NativeWorldSimBridge,
    _compute_portfolio_margin_reqs_py,
    step_world_v3_py,
)
from mars_titan.v15.rl_worlds.rollout_soa_bridge import (
    WorldStepperV3SoA,
    build_v15_rollout_soa_library,
)
from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig, WorldStepperV3

REPO_ROOT = Path(__file__).resolve().parents[2]
MODE_A_BASE_TS_NS = 1_685_577_600_000_000_000  # 2023-06-01T00:00:00Z (strictly Mode A < 2024)
DAY_NS = 86_400_000_000_000
OPEN_OFFSET_NS = 34_200_000_000_000  # +09:30
CLOSE_OFFSET_NS = 57_600_000_000_000  # +16:00

FAST_SETTINGS = settings(derandomize=True, max_examples=25, deadline=None, database=None)
MED_SETTINGS = settings(derandomize=True, max_examples=12, deadline=None, database=None)


def _step_ts(step_idx: int) -> tuple[int, int, int]:
    dec = MODE_A_BASE_TS_NS + step_idx * DAY_NS
    return dec, dec + OPEN_OFFSET_NS, dec + CLOSE_OFFSET_NS


def _run_step(stepper: WorldStepperV3, step_idx: int, bars: list[BarInputV3Py]):
    dec, op, cl = _step_ts(step_idx)
    return stepper.step(bars, decision_ts_ns=dec, open_ts_ns=op, close_ts_ns=cl)


def _px(dollars: float) -> int:
    return int(round(dollars * PRICE_TICK_SCALE))


def _sh(shares: float) -> int:
    return int(round(shares * QTY_MICRO_SCALE))


def _usd(dollars: float) -> int:
    return int(round(dollars * FEMTO_SCALE))


# ---------------------------------------------------------------------------
# 1. BUILD-01: x86-64 C++20 -Werror Clean Build + Mutant Kill + SoA9 SIMD Parity
# ---------------------------------------------------------------------------


def test_build01_x86_64_werror_compile_and_unused_var_mutant_kill(tmp_path: Path) -> None:
    """BUILD-01: Generic x86-64 C++20 `-Wall -Wextra -Werror` compiles cleanly; mutant fails."""
    core_cpp = REPO_ROOT / "native" / "src" / "v15_world_sim_core.cpp"
    inc_dir = REPO_ROOT / "native" / "include"
    hdr_path = inc_dir / "v15_exact_math.hpp"
    obj_scalar = tmp_path / "v15_world_sim_core_scalar.o"

    # Generic x86-64 scalar build (forces #else branch in native_soa9_tile_simd -> BUILD-01 bug!)
    res_scalar = subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-mno-avx2",
            "-mno-avx512f",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fno-fast-math",
            "-ffp-contract=off",
            f"-I{inc_dir}",
            "-c",
            str(core_cpp),
            "-o",
            str(obj_scalar),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_scalar.returncode == 0, f"BUILD-01 x86-64 -Werror failed: {res_scalar.stderr}"
    assert res_scalar.stderr.strip() == ""
    assert obj_scalar.exists() and obj_scalar.stat().st_size > 0

    # Native ISA build (-Werror=unused-variable verifies SIMD branches also have 0 unused vars)
    obj_native = tmp_path / "v15_world_sim_core_native.o"
    res_native = subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror=unused-variable",
            "-fno-fast-math",
            "-ffp-contract=off",
            f"-I{inc_dir}",
            "-c",
            str(core_cpp),
            "-o",
            str(obj_native),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_native.returncode == 0, f"Native ISA compile failed: {res_native.stderr}"

    # Mutation kill: hoisting `in0` outside `#if defined(__aarch64__) ...` MUST fail -Werror!
    mut_inc = tmp_path / "mut_include"
    mut_inc.mkdir()
    orig_hdr = hdr_path.read_text(encoding="utf-8")
    guard_line = (
        "#if defined(__aarch64__) || defined(_M_ARM64) "
        "|| defined(__AVX512F__) || defined(__AVX2__)"
    )
    assert guard_line in orig_hdr
    mut_hdr = orig_hdr.replace(
        guard_line,
        "    const double *__restrict in0_mutant_probe = q_in + 0U * stride;\n" + guard_line,
        1,
    )
    (mut_inc / "v15_exact_math.hpp").write_text(mut_hdr, encoding="utf-8")
    res_mut = subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-mno-avx2",
            "-mno-avx512f",
            "-Wall",
            "-Wextra",
            "-Werror=unused-variable",
            "-fno-fast-math",
            "-ffp-contract=off",
            f"-I{mut_inc}",
            "-c",
            str(core_cpp),
            "-o",
            str(tmp_path / "mut.o"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_mut.returncode != 0
    assert "unused variable" in res_mut.stderr


@FAST_SETTINGS
@given(
    n_rows=st.integers(min_value=1, max_value=73),
    fixed_q50=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
@example(n_rows=1, fixed_q50=False, seed=0)
@example(n_rows=17, fixed_q50=True, seed=42)
@example(n_rows=64, fixed_q50=False, seed=99)
def test_prop_build01_soa9_simd_vs_portable_scalar_bit_exact(
    n_rows: int, fixed_q50: bool, seed: int
) -> None:
    """BUILD-01: `v15_native_soa9_clean_and_sort_f64` SIMD vs portable scalar 0-ULP parity."""
    lib_path = build_v15_rollout_soa_library(sanitize_ubsan=False)
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.v15_native_soa9_clean_and_sort_f64
    fn.argtypes = [
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint8,
    ]
    fn.restype = ctypes.c_int32

    rng = np.random.default_rng(seed)
    q_in = np.ascontiguousarray(rng.standard_normal((9, n_rows)), dtype=np.float64)
    # Inject adversarial NaN / +Inf / -Inf / -0.0 / subnormal edge cases
    q_in[0, 0] = np.nan
    q_in[4, 0] = -0.0
    if n_rows >= 2:
        q_in[8, 1] = np.inf
        q_in[2, 1] = -np.inf
        q_in[4, 1] = 1e-310

    out_simd = np.empty_like(q_in)
    out_port = np.empty_like(q_in)
    p_in = q_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    st_simd = fn(
        n_rows, p_in, out_simd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), int(fixed_q50), 1, 0
    )
    st_port = fn(
        n_rows, p_in, out_port.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), int(fixed_q50), 1, 1
    )
    assert st_simd == V15_SIM_OK
    assert st_port == V15_SIM_OK
    assert np.all(np.isfinite(out_simd))
    # Exact bit-for-bit IEEE-754 identity between SIMD and portable scalar
    assert out_simd.tobytes() == out_port.tobytes()
    # Monotonic non-decreasing across the 9 quantiles for every row
    assert np.all(np.diff(out_simd, axis=0) >= 0.0)
    if fixed_q50:
        clean_q50 = np.where(np.isfinite(q_in[4]), q_in[4], 0.0)
        np.testing.assert_array_equal(out_simd[4], clean_q50)


# ---------------------------------------------------------------------------
# 2. RL-02: Buying Power, Margin Modes, Debit Interest, Liquidation & Bankruptcy
# ---------------------------------------------------------------------------


def test_rl02_cn_a_cash_buying_power_and_positive_control() -> None:
    """Exp A4.1 + RL-02: CN_A 1x cash blocks $1k->$1M insolvent buy; legal 0.5x buy passes."""
    asset = AssetStateV3Py(
        asset_uid=101,
        market_id=V15_MARKET_CN_A,
        lot_size_micro=100 * QTY_MICRO_SCALE,
        min_order_micro=100 * QTY_MICRO_SCALE,
    )
    # Case 1: $1,000 CN_A requesting $1M (10,000 shares @ $100) -> 0 lots affordable (lot=100)
    stepper = WorldStepperV3(
        [asset],
        _usd(1_000.0),
        config=WorldStepperConfig(backend="verify_parity", verify_double_entry=True),
    )
    dec, op, cl = _step_ts(0)
    bar_insolvent = BarInputV3Py(
        prev_close_px_i64=_px(100.0),
        open_px_i64=_px(100.0),
        low_px_i64=_px(99.0),
        close_px_i64=_px(100.0),
        adv_micro=_sh(1_000_000.0),
        sigma_q32=0,
        commission_ppb=300_000,
        sell_tax_ppb=500_000,
        target_delta_qty_micro=_sh(10_000.0),
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        uptick_flag=1,
        new_session_day=1,
    )
    rc = _run_step(stepper, 0, [bar_insolvent])
    assert rc.status == V15_SIM_OK
    assert rc.trades[0].exec_qty_micro == 0
    assert rc.trades[0].reason == V15_EXEC_INSUFFICIENT_BUYING_POWER
    assert rc.cash_end_femto == _usd(1_000.0)
    assert rc.nav_end_femto == _usd(1_000.0)
    assert rc.state_sha256 == rc.step_sha256

    # Case 2: $15,000 CN_A requesting $1,000,000 -> clipped cleanly to 100 shares (1 lot), cash >= 0
    stepper_clip = WorldStepperV3(
        [asset],
        _usd(15_000.0),
        config=WorldStepperConfig(backend="verify_parity", verify_double_entry=True),
    )
    rc_clip = _run_step(stepper_clip, 0, [bar_insolvent])
    assert rc_clip.trades[0].exec_qty_micro == _sh(100.0)
    assert rc_clip.trades[0].reason == V15_EXEC_INSUFFICIENT_BUYING_POWER
    assert rc_clip.cash_end_femto >= 0
    assert stepper_clip.assets[0].qty_micro == _sh(100.0)

    # Positive control: $20k CN_A requesting 100 shares ($10k = 0.5x) fills cleanly V15_EXEC_OK
    stepper_ok = WorldStepperV3(
        [asset],
        _usd(20_000.0),
        config=WorldStepperConfig(backend="verify_parity", verify_double_entry=True),
    )
    bar_legal = BarInputV3Py(
        prev_close_px_i64=_px(100.0),
        open_px_i64=_px(100.0),
        low_px_i64=_px(99.0),
        close_px_i64=_px(101.0),
        adv_micro=_sh(1_000_000.0),
        sigma_q32=0,
        commission_ppb=300_000,
        sell_tax_ppb=500_000,
        target_delta_qty_micro=_sh(100.0),
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        uptick_flag=1,
        new_session_day=1,
    )
    rc_ok = _run_step(stepper_ok, 0, [bar_legal])
    assert rc_ok.trades[0].exec_qty_micro == _sh(100.0)
    assert rc_ok.trades[0].reason == V15_EXEC_OK
    assert rc_ok.cash_end_femto > 0
    assert rc_ok.nav_end_femto > _usd(20_000.0)


def test_rl02_us_reg_t_portfolio_margin_debit_interest_and_risk_reducing() -> None:
    """Exp A4.2/A4.3 + RL-02: Reg-T 2x clip, debit interest, PM hedged leverage & risk reduction."""
    us_a = AssetStateV3Py(asset_uid=201, market_id=V15_MARKET_US_EQ, lot_size_micro=QTY_MICRO_SCALE)
    us_b = AssetStateV3Py(asset_uid=202, market_id=V15_MARKET_US_EQ, lot_size_micro=QTY_MICRO_SCALE)

    # 1. Reg-T ($10k requesting $100k = 1000 sh @ $100) clipped to <= 2x ($20k)
    reg_t = WorldStepperV3(
        [us_a],
        _usd(10_000.0),
        config=WorldStepperConfig(
            backend="verify_parity",
            margin_mode=V15_MARGIN_REG_T,
            verify_double_entry=True,
        ),
    )
    dec0, op0, cl0 = _step_ts(0)
    bar0 = BarInputV3Py(
        prev_close_px_i64=_px(100.0),
        open_px_i64=_px(100.0),
        low_px_i64=_px(98.0),
        close_px_i64=_px(100.0),
        adv_micro=_sh(5_000_000.0),
        sigma_q32=0,
        commission_ppb=100_000,
        target_delta_qty_micro=_sh(1_000.0),
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        uptick_flag=1,
        new_session_day=1,
    )
    rc0 = _run_step(reg_t, 0, [bar0])
    assert rc0.trades[0].reason == V15_EXEC_INSUFFICIENT_BUYING_POWER
    filled_sh = rc0.trades[0].exec_qty_micro // QTY_MICRO_SCALE
    assert 195 <= filled_sh <= 200  # ~2x leverage minus commission
    assert reg_t.account.cash_femto < 0
    assert reg_t.account.margin_interest_femto > 0  # New session day debit interest accrued!

    # 2. Step 1: price drops from $100 -> $70 (equity ~$4k < 50% init req ~$7k, > 25% maint ~$3.5k)
    #    Verify risk-reducing sell (-50 shares) is ALWAYS allowed during initial-margin deficit!
    dec1, op1, cl1 = _step_ts(1)
    bar_reduce = BarInputV3Py(
        prev_close_px_i64=_px(100.0),
        open_px_i64=_px(70.0),
        low_px_i64=_px(70.0),
        close_px_i64=_px(70.0),
        adv_micro=_sh(5_000_000.0),
        sigma_q32=0,
        commission_ppb=100_000,
        target_delta_qty_micro=_sh(-50.0),
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        uptick_flag=1,
        new_session_day=1,
    )
    fees_before = reg_t.account.fees_femto
    mi_before = reg_t.account.margin_interest_femto
    rc1 = _run_step(reg_t, 1, [bar_reduce])
    assert rc1.trades[0].exec_qty_micro == _sh(-50.0)
    assert rc1.trades[0].reason == V15_EXEC_OK
    assert reg_t.account.margin_interest_femto > mi_before
    assert reg_t.account.fees_femto > fees_before
    # Exact debit interest rate sanity check (~1.5 bps/day)
    assert DEFAULT_MARGIN_DEBIT_DAILY_PPB == 150_000

    # 3. Portfolio Margin: hedged +$40k long / -$40k short on $10k equity is PERMITTED
    #    (Reg-T would reject/clip >$20k gross; PM 10% hedged req = $4k <= $10k!)
    pm = WorldStepperV3(
        [us_a, us_b],
        _usd(10_000.0),
        config=WorldStepperConfig(
            backend="verify_parity",
            margin_mode=V15_MARGIN_PORTFOLIO,
            max_leverage_x=10,
            verify_double_entry=True,
        ),
    )
    bar_long = BarInputV3Py(
        prev_close_px_i64=_px(100.0),
        open_px_i64=_px(100.0),
        low_px_i64=_px(99.0),
        close_px_i64=_px(100.0),
        adv_micro=_sh(5_000_000.0),
        sigma_q32=0,
        commission_ppb=0,
        target_delta_qty_micro=_sh(400.0),  # +$40k
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        uptick_flag=1,
        new_session_day=1,
    )
    bar_short = BarInputV3Py(
        prev_close_px_i64=_px(100.0),
        open_px_i64=_px(100.0),
        low_px_i64=_px(99.0),
        close_px_i64=_px(100.0),
        adv_micro=_sh(5_000_000.0),
        sigma_q32=0,
        commission_ppb=0,
        target_delta_qty_micro=_sh(-400.0),  # -$40k
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        uptick_flag=1,
        new_session_day=1,
    )
    rc_pm = _run_step(pm, 0, [bar_long, bar_short])
    assert rc_pm.trades[0].exec_qty_micro == _sh(400.0)
    assert rc_pm.trades[1].exec_qty_micro == _sh(-400.0)
    assert rc_pm.trades[0].reason == V15_EXEC_OK
    assert rc_pm.trades[1].reason == V15_EXEC_OK


def test_rl02_crypto_perp_tiered_mmr_liquidation_and_fee() -> None:
    """RL-02: Crypto Perp enforces leverage cap + tiered MMR liquidation + 0.5% liq fee."""
    btc = AssetStateV3Py(asset_uid=301, market_id=V15_MARKET_CRYPTO_24X7, lot_size_micro=1)
    stepper = WorldStepperV3(
        [btc],
        _usd(10_000.0),
        config=WorldStepperConfig(
            backend="verify_parity",
            margin_mode=V15_MARGIN_CRYPTO_PERP,
            max_leverage_x=10,
            verify_double_entry=True,
        ),
    )
    dec0, op0, cl0 = _step_ts(0)
    # Request $150k (15x) on $10k with max_leverage_x=10 -> clipped to <= 10x ($100k = 1000 units)
    bar_entry = BarInputV3Py(
        prev_close_px_i64=_px(100.0),
        open_px_i64=_px(100.0),
        low_px_i64=_px(99.0),
        close_px_i64=_px(100.0),
        adv_micro=_sh(5_000_000.0),
        sigma_q32=0,
        commission_ppb=0,
        target_delta_qty_micro=_sh(1_500.0),
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        uptick_flag=1,
        new_session_day=1,
    )
    rc0 = _run_step(stepper, 0, [bar_entry])
    assert rc0.trades[0].reason == V15_EXEC_INSUFFICIENT_BUYING_POWER
    assert rc0.trades[0].exec_qty_micro == _sh(1_000.0)  # Exact 10x cap ($100k)

    # Step 1: Close crashes to $90.20 (equity = $200 < tiered MMR 0.5% of $90.2k = $451, > 0!)
    # -> Triggers deterministic partial maintenance liquidation + 0.5% liquidation fee!
    dec1, op1, cl1 = _step_ts(1)
    bar_drop = BarInputV3Py(
        prev_close_px_i64=_px(100.0),
        open_px_i64=_px(99.0),
        low_px_i64=_px(90.0),
        close_px_i64=_px(90.20),
        adv_micro=_sh(5_000_000.0),
        sigma_q32=0,
        commission_ppb=0,
        target_delta_qty_micro=0,
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        uptick_flag=1,
        new_session_day=1,
    )
    fees_before = stepper.account.fees_femto
    rc1 = _run_step(stepper, 1, [bar_drop])
    assert stepper.account.margin_call_active == 1
    assert rc1.trades[0].reason == V15_EXEC_MARGIN_LIQUIDATION
    assert rc1.trades[0].exec_qty_micro < 0  # Position forcibly reduced
    assert stepper.account.fees_femto > fees_before  # 0.5% CRYPTO_LIQ_FEE_PPB charged
    assert CRYPTO_LIQ_FEE_PPB == 5_000_000


def test_rl02_absorbing_bankruptcy_intraday_crash_and_overnight_gap() -> None:
    """Exp A4.6 + RL-02: Both intraday close crash AND overnight open gap enforce nav=0 forever."""
    us = AssetStateV3Py(asset_uid=401, market_id=V15_MARKET_US_EQ, lot_size_micro=QTY_MICRO_SCALE)

    # Case A (Exp A4.6 exact fixture): $10k buys 180 sh @ $100, day 2 crashes to $20, day 3 buys 10
    st_close = WorldStepperV3(
        [us],
        _usd(10_000.0),
        config=WorldStepperConfig(
            backend="verify_parity",
            margin_mode=V15_MARGIN_REG_T,
            verify_double_entry=True,
        ),
    )
    dec0, op0, cl0 = _step_ts(0)
    rc0 = _run_step(
        st_close,
        0,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(100.0),
                open_px_i64=_px(100.0),
                low_px_i64=_px(99.0),
                close_px_i64=_px(100.0),
                adv_micro=_sh(5_000_000.0),
                target_delta_qty_micro=_sh(180.0),
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=1,
                new_session_day=1,
            )
        ],
    )
    assert rc0.trades[0].exec_qty_micro == _sh(180.0)

    dec1, op1, cl1 = _step_ts(1)
    rc1 = _run_step(
        st_close,
        1,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(100.0),
                open_px_i64=_px(95.0),
                low_px_i64=_px(19.0),
                close_px_i64=_px(20.0),
                adv_micro=_sh(5_000_000.0),
                target_delta_qty_micro=0,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=1,
                new_session_day=1,
            )
        ],
    )
    assert st_close.account.is_bankrupt == 1
    assert rc1.nav_end_femto == 0
    assert rc1.cash_end_femto == 0
    assert st_close.assets[0].qty_micro == 0
    assert st_close.account.realized_ruin_writeoff_femto > 0

    # Day 3: attempt zombie trade + price rebound to $200 -> MUST stay nav=0, qty=0, BANKRUPT_HALT!
    dec2, op2, cl2 = _step_ts(2)
    rc2 = _run_step(
        st_close,
        2,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(20.0),
                open_px_i64=_px(200.0),
                low_px_i64=_px(190.0),
                close_px_i64=_px(200.0),
                adv_micro=_sh(5_000_000.0),
                target_delta_qty_micro=_sh(10.0),
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=1,
                new_session_day=1,
            )
        ],
    )
    assert rc2.trades[0].reason == V15_EXEC_BANKRUPT_HALT
    assert rc2.trades[0].exec_qty_micro == 0
    assert rc2.nav_end_femto == 0
    assert rc2.cash_end_femto == 0
    assert st_close.assets[0].qty_micro == 0

    # Case B (Overnight open gap wipeout): open gaps to $30 (equity=-$2.6k <= 0) then rebounds $90
    # Phase A.5 MUST absorb bankruptcy at open so the dead account NEVER rebounds at $90 close!
    st_gap = WorldStepperV3(
        [us],
        _usd(10_000.0),
        config=WorldStepperConfig(
            backend="verify_parity",
            margin_mode=V15_MARGIN_REG_T,
            verify_double_entry=True,
        ),
    )
    _run_step(
        st_gap,
        0,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(100.0),
                open_px_i64=_px(100.0),
                low_px_i64=_px(99.0),
                close_px_i64=_px(100.0),
                adv_micro=_sh(5_000_000.0),
                target_delta_qty_micro=_sh(180.0),
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=1,
                new_session_day=1,
            )
        ],
    )
    rc_gap = _run_step(
        st_gap,
        1,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(100.0),
                open_px_i64=_px(30.0),
                low_px_i64=_px(30.0),
                close_px_i64=_px(90.0),
                adv_micro=_sh(5_000_000.0),
                target_delta_qty_micro=_sh(10.0),
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=1,
                new_session_day=1,
            )
        ],
    )
    assert st_gap.account.is_bankrupt == 1
    assert rc_gap.nav_end_femto == 0
    assert st_gap.assets[0].qty_micro == 0


@FAST_SETTINGS
@given(
    market_id=st.sampled_from([V15_MARKET_CN_A, V15_MARKET_US_EQ, V15_MARKET_CRYPTO_24X7]),
    margin_mode=st.sampled_from(
        [V15_MARGIN_AUTO, V15_MARGIN_CASH, V15_MARGIN_REG_T, V15_MARGIN_PORTFOLIO]
    ),
    init_cash_usd=st.integers(min_value=1_000, max_value=50_000),
    deltas=st.lists(st.integers(min_value=-500, max_value=500), min_size=4, max_size=4),
    shocks_pct=st.lists(st.integers(min_value=-85, max_value=80), min_size=4, max_size=4),
)
@example(
    market_id=V15_MARKET_CN_A,
    margin_mode=V15_MARGIN_AUTO,
    init_cash_usd=1_000,
    deltas=[10_000, 0, 100, -100],
    shocks_pct=[0, -5, 5, 0],
)
@example(
    market_id=V15_MARKET_US_EQ,
    margin_mode=V15_MARGIN_REG_T,
    init_cash_usd=10_000,
    deltas=[180, 0, 50, 10],
    shocks_pct=[0, -80, 50, 10],
)
def test_prop_rl02_hypothesis_solvency_bankruptcy_and_soa_zero_bit_parity(
    market_id: int,
    margin_mode: int,
    init_cash_usd: int,
    deltas: list[int],
    shocks_pct: list[int],
) -> None:
    """RL-02 Property: Solvency, absorbing bankruptcy, 0-femto ledger & 0-bit OpenMP SoA parity."""
    lot = 100 * QTY_MICRO_SCALE if market_id == V15_MARKET_CN_A else QTY_MICRO_SCALE
    asset = AssetStateV3Py(
        asset_uid=500 + market_id,
        market_id=market_id,
        lot_size_micro=lot,
        min_order_micro=lot if market_id == V15_MARKET_CN_A else 0,
    )
    cfg = WorldStepperConfig(
        backend="verify_parity",
        enforce_margin_and_bankruptcy=True,
        margin_mode=margin_mode,
        max_leverage_x=5 if market_id == V15_MARKET_CRYPTO_24X7 else 0,
        verify_double_entry=True,
    )
    stepper = WorldStepperV3([asset], _usd(float(init_cash_usd)), config=cfg)

    bars_by_step: list[list[BarInputV3Py]] = []
    dec_arr = np.empty(4, dtype=np.int64)
    op_arr = np.empty(4, dtype=np.int64)
    cl_arr = np.empty(4, dtype=np.int64)

    px = 100.0
    was_bankrupt = False
    for s in range(4):
        dec, op, cl = _step_ts(s)
        dec_arr[s], op_arr[s], cl_arr[s] = dec, op, cl
        next_px = max(5.0, round(px * (1.0 + shocks_pct[s] / 100.0), 2))
        bar = BarInputV3Py(
            prev_close_px_i64=_px(px),
            open_px_i64=_px(px),
            close_px_i64=_px(next_px),
            adv_micro=_sh(5_000_000.0),
            sigma_q32=0,
            commission_ppb=200_000,
            sell_tax_ppb=500_000 if market_id == V15_MARKET_CN_A else 0,
            borrow_rate_ppb=50_000 if market_id == V15_MARKET_US_EQ else 0,
            funding_rate_ppb=-200_000 if market_id == V15_MARKET_CRYPTO_24X7 else 0,
            target_delta_qty_micro=_sh(float(deltas[s])),
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            uptick_flag=1,
            new_session_day=1,
        )
        bars_by_step.append([bar])
        rc = stepper.step([bar], decision_ts_ns=dec, open_ts_ns=op, close_ts_ns=cl)
        assert rc.status == V15_SIM_OK
        assert rc.nav_end_femto >= 0
        if was_bankrupt:
            assert rc.nav_end_femto == 0
            assert rc.cash_end_femto == 0
            assert stepper.assets[0].qty_micro == 0
            assert rc.trades[0].exec_qty_micro == 0
            assert rc.trades[0].reason == V15_EXEC_BANKRUPT_HALT
        if stepper.account.is_bankrupt != 0:
            was_bankrupt = True
            assert rc.nav_end_femto == 0
        px = next_px

    # Exact 0-bit parity with C++20 OpenMP WorldStepperV3SoA!
    soa = WorldStepperV3SoA(
        [asset],
        _usd(float(init_cash_usd)),
        n_worlds=2,
        config=WorldStepperConfig(
            backend="cpp",
            enforce_margin_and_bankruptcy=True,
            margin_mode=margin_mode,
            max_leverage_x=5 if market_id == V15_MARKET_CRYPTO_24X7 else 0,
        ),
    )
    res_soa = soa.rollout_from_bars(
        bars_by_step,
        decision_ts_ns=dec_arr,
        open_ts_ns=op_arr,
        close_ts_ns=cl_arr,
        omp_num_threads=2,
        compute_sha256=True,
        return_final_states=True,
    )
    assert res_soa.status == V15_SIM_OK
    assert res_soa.trajectory_sha256_hex(0) == stepper.trajectory_sha256_hex()
    assert res_soa.trajectory_sha256_hex(1) == stepper.trajectory_sha256_hex()
    assert res_soa.final_accounts is not None
    assert res_soa.final_assets is not None
    assert res_soa.final_accounts[0].nav_femto == stepper.account.nav_femto
    assert res_soa.final_accounts[0].cash_femto == stepper.account.cash_femto
    assert res_soa.final_accounts[0].is_bankrupt == stepper.account.is_bankrupt
    assert res_soa.final_assets[0][0].qty_micro == stepper.assets[0].qty_micro


# ---------------------------------------------------------------------------
# 3. RL-04: Intraday SEC Rule 201 SSR, Monotonic Fees vs Funding, Double-Entry
# ---------------------------------------------------------------------------


def test_rl04_intraday_ssr_rule201_trigger_and_exact_1day_duration() -> None:
    """Exp A4.5 + RL-04: Intraday -10% low triggers SSR for remainder + 1 day; releases day t+2."""
    us = AssetStateV3Py(asset_uid=601, market_id=V15_MARKET_US_EQ, lot_size_micro=QTY_MICRO_SCALE)

    # 1. Intraday low -15% ($85) rebounding to -9% close ($91) -> MUST trigger ssr_countdown == 1!
    stepper = WorldStepperV3(
        [us],
        _usd(100_000.0),
        config=WorldStepperConfig(backend="verify_parity", verify_double_entry=True),
    )
    dec0, op0, cl0 = _step_ts(0)
    rc0 = _run_step(
        stepper,
        0,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(100.0),
                open_px_i64=_px(99.0),
                low_px_i64=_px(85.0),
                close_px_i64=_px(91.0),
                adv_micro=_sh(5_000_000.0),
                target_delta_qty_micro=0,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=0,
                new_session_day=1,
            )
        ],
    )
    assert rc0.status == V15_SIM_OK
    assert stepper.assets[0].ssr_countdown == 1

    # Day t+1: downtick short MUST be blocked (V15_EXEC_SSR_BLOCKED), then countdown -> 0
    dec1, op1, cl1 = _step_ts(1)
    rc1 = _run_step(
        stepper,
        1,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(91.0),
                open_px_i64=_px(91.0),
                low_px_i64=_px(90.0),
                close_px_i64=_px(91.0),
                adv_micro=_sh(5_000_000.0),
                target_delta_qty_micro=_sh(-10.0),
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=0,
                new_session_day=1,
            )
        ],
    )
    assert rc1.trades[0].reason == V15_EXEC_SSR_BLOCKED
    assert rc1.trades[0].exec_qty_micro == 0
    assert stepper.assets[0].ssr_countdown == 0

    # Day t+2: SSR released -> downtick short MUST succeed cleanly (V15_EXEC_OK)!
    dec2, op2, cl2 = _step_ts(2)
    rc2 = _run_step(
        stepper,
        2,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(91.0),
                open_px_i64=_px(91.0),
                low_px_i64=_px(90.0),
                close_px_i64=_px(91.0),
                adv_micro=_sh(5_000_000.0),
                target_delta_qty_micro=_sh(-10.0),
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=0,
                new_session_day=1,
            )
        ],
    )
    assert rc2.trades[0].reason == V15_EXEC_OK
    assert rc2.trades[0].exec_qty_micro == _sh(-10.0)

    # 2. Same-day open -10% gap ($89 <= 0.90 * $100) blocks downtick short IMMEDIATELY on day t!
    st_open = WorldStepperV3(
        [us],
        _usd(100_000.0),
        config=WorldStepperConfig(backend="verify_parity", verify_double_entry=True),
    )
    rc_open = _run_step(
        st_open,
        0,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(100.0),
                open_px_i64=_px(89.0),
                low_px_i64=_px(88.0),
                close_px_i64=_px(95.0),
                adv_micro=_sh(5_000_000.0),
                target_delta_qty_micro=_sh(-10.0),
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=0,
                new_session_day=1,
            )
        ],
    )
    assert rc_open.trades[0].reason == V15_EXEC_SSR_BLOCKED
    assert rc_open.trades[0].exec_qty_micro == 0
    assert st_open.assets[0].ssr_countdown == 1

    # Positive control: intraday low -9.9% ($90.10 > $90.00) does NOT trigger SSR
    st_no_ssr = WorldStepperV3(
        [us],
        _usd(100_000.0),
        config=WorldStepperConfig(backend="verify_parity", verify_double_entry=True),
    )
    _run_step(
        st_no_ssr,
        0,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(100.0),
                open_px_i64=_px(99.0),
                low_px_i64=_px(90.10),
                close_px_i64=_px(92.0),
                adv_micro=_sh(5_000_000.0),
                target_delta_qty_micro=0,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=0,
                new_session_day=1,
            )
        ],
    )
    assert st_no_ssr.assets[0].ssr_countdown == 0


def test_rl04_negative_and_positive_crypto_funding_separated_from_monotonic_fees() -> None:
    """Exp A4.4 + RL-04: Signed funding_pnl_femto never decrements monotonic fees_femto."""
    btc = AssetStateV3Py(asset_uid=701, market_id=V15_MARKET_CRYPTO_24X7, lot_size_micro=1)
    stepper = WorldStepperV3(
        [btc],
        _usd(50_000.0),
        config=WorldStepperConfig(backend="verify_parity", verify_double_entry=True),
    )
    dec0, op0, cl0 = _step_ts(0)
    # Enter 100 units @ $100 ($10,000 notional) with 10 bps commission = $10 fee
    rc0 = _run_step(
        stepper,
        0,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(100.0),
                open_px_i64=_px(100.0),
                low_px_i64=_px(99.0),
                close_px_i64=_px(100.0),
                adv_micro=_sh(5_000_000.0),
                commission_ppb=1_000_000,
                funding_rate_ppb=0,
                target_delta_qty_micro=_sh(100.0),
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=1,
                new_session_day=1,
            )
        ],
    )
    assert rc0.trades[0].exec_qty_micro == _sh(100.0)
    fees_after_entry = stepper.account.fees_femto
    cash_after_entry = stepper.account.cash_femto
    assert fees_after_entry == _usd(10.0)

    # Step 1: Negative funding (-1_000_000 ppb = -10 bps -> long RECEIVES +$10 cash!)
    dec1, op1, cl1 = _step_ts(1)
    _run_step(
        stepper,
        1,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(100.0),
                open_px_i64=_px(100.0),
                low_px_i64=_px(100.0),
                close_px_i64=_px(100.0),
                adv_micro=_sh(5_000_000.0),
                commission_ppb=1_000_000,
                funding_rate_ppb=-1_000_000,
                target_delta_qty_micro=0,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=1,
                new_session_day=1,
            )
        ],
    )
    assert stepper.account.cash_femto == cash_after_entry + _usd(10.0)
    assert stepper.account.funding_pnl_femto == -_usd(10.0)
    assert stepper.account.fees_femto == fees_after_entry  # Strictly monotonic, NEVER decremented!

    # Step 2 (Positive control): Positive funding (+500_000 ppb = +5 bps -> long PAYS -$5 cash!)
    dec2, op2, cl2 = _step_ts(2)
    cash_before_pos = stepper.account.cash_femto
    _run_step(
        stepper,
        2,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(100.0),
                open_px_i64=_px(100.0),
                low_px_i64=_px(100.0),
                close_px_i64=_px(100.0),
                adv_micro=_sh(5_000_000.0),
                commission_ppb=1_000_000,
                funding_rate_ppb=500_000,
                target_delta_qty_micro=0,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=1,
                new_session_day=1,
            )
        ],
    )
    assert stepper.account.cash_femto == cash_before_pos - _usd(5.0)
    assert stepper.account.funding_pnl_femto == -_usd(5.0)
    assert stepper.account.fees_femto == fees_after_entry


def test_rl04_double_entry_ledger_kills_all_15_tamper_vectors_and_terminal_cost() -> None:
    """Exp A4.7 + RL-04: Independent double-entry verifier kills all 15 accounting tamper modes."""
    us = AssetStateV3Py(asset_uid=801, market_id=V15_MARKET_US_EQ, lot_size_micro=QTY_MICRO_SCALE)
    cn = AssetStateV3Py(
        asset_uid=802,
        market_id=V15_MARKET_CN_A,
        lot_size_micro=100 * QTY_MICRO_SCALE,
        min_order_micro=100 * QTY_MICRO_SCALE,
    )
    btc = AssetStateV3Py(asset_uid=803, market_id=V15_MARKET_CRYPTO_24X7, lot_size_micro=1)

    # Positive control: clean step produces exact 0-femto residual & finite FP64 residual
    acc0 = AccountStateV3Py(
        cash_femto=_usd(50_000.0),
        nav_femto=_usd(50_000.0),
        cfg_enforce_margin_and_bankruptcy=1,
    )
    dec0, op0, cl0 = _step_ts(0)
    cfg0 = StepConfigV3Py(
        decision_ts_ns=dec0,
        open_ts_ns=op0,
        close_ts_ns=cl0,
        enforce_margin_and_bankruptcy=1,
    )
    bar_us = BarInputV3Py(
        prev_close_px_i64=_px(100.0),
        open_px_i64=_px(100.0),
        low_px_i64=_px(98.0),
        close_px_i64=_px(102.0),
        adv_micro=_sh(2_000_000.0),
        sigma_q32=Q32_ONE // 50,
        commission_ppb=200_000,
        target_delta_qty_micro=_sh(100.0),
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        uptick_flag=1,
        new_session_day=1,
    )
    st, a1, acc1, tr1 = step_world_v3_py(cfg0, [us], [bar_us], acc0)
    assert st == V15_SIM_OK
    ledger = DoubleEntryAccountingVerifier(acc0.cash_femto, [us])
    audit = ledger.verify_step([us], [bar_us], a1, acc1, tr1)
    assert audit.residual_femto == 0
    assert abs(audit.fp64_residual) < 1e-11

    # Terminal liquidation cost: 0 when flat, strictly > 0 with open inventory
    flat_cost = DoubleEntryAccountingVerifier.estimate_terminal_liquidation_cost_femto(
        [us], [bar_us]
    )
    assert flat_cost == 0
    term_cost = DoubleEntryAccountingVerifier.estimate_terminal_liquidation_cost_femto(a1, [bar_us])
    assert term_cost > 0

    def _fresh_ledger() -> DoubleEntryAccountingVerifier:
        return DoubleEntryAccountingVerifier(acc0.cash_femto, [us])

    # Tamper 1: Cash hiding / unrecorded cash injection (cash += 1_000, nav += 1_000)
    bad = acc1.clone()
    bad.cash_femto += 1_000
    bad.nav_femto += 1_000
    with pytest.raises(AccountingViolationError, match=r"DOUBLE_ENTRY_FLOW_MISMATCH"):
        _fresh_ledger().verify_step([us], [bar_us], a1, bad, tr1)

    # Tamper 2: Balance sheet desync (nav += 1 without backing cash/MTM)
    bad = acc1.clone()
    bad.nav_femto += 1
    with pytest.raises(AccountingViolationError, match=r"BALANCE_SHEET_MISMATCH"):
        _fresh_ledger().verify_step([us], [bar_us], a1, bad, tr1)

    # Tamper 3: Receivable desync (receivable_femto != sum of asset slots)
    bad = acc1.clone()
    bad.receivable_femto += 1
    bad.nav_femto += 1
    with pytest.raises(AccountingViolationError, match=r"RECEIVABLE_MISMATCH"):
        _fresh_ledger().verify_step([us], [bar_us], a1, bad, tr1)

    # Tamper 4: Negative cumulative fees
    bad = acc1.clone()
    bad.fees_femto = -1
    with pytest.raises(AccountingViolationError, match=r"NEGATIVE_FEES"):
        _fresh_ledger().verify_step([us], [bar_us], a1, bad, tr1)

    # Tamper 5: Non-monotonic fee tampering (fees decrease on step 1)
    bad_mono = acc1.clone()
    bad_mono.fees_femto = max(0, acc1.fees_femto - 1)
    with pytest.raises(AccountingViolationError, match=r"NON_MONOTONIC_FEES"):
        ledger.verify_step(
            a1,
            [bar_us],
            a1,
            bad_mono,
            [TradeOutputV3Py()],
        )

    # Tamper 6: Under-reported fee tampering (delta_fees < sum(trade.fee_femto))
    bad = acc1.clone()
    bad.fees_femto = tr1[0].fee_femto - 1
    with pytest.raises(AccountingViolationError, match=r"FEE_TAMPERING"):
        _fresh_ledger().verify_step([us], [bar_us], a1, bad, tr1)

    # Tamper 7: Stale-mark voluntary fill
    a_stale = [a1[0].clone()]
    a_stale[0].mark_is_stale = 1
    with pytest.raises(AccountingViolationError, match=r"STALE_OR_DELISTED_FILL"):
        _fresh_ledger().verify_step([us], [bar_us], a_stale, acc1, tr1)

    # Tamper 8: Delisted voluntary fill
    a_delist = [a1[0].clone()]
    a_delist[0].delisted_permanently = 1
    with pytest.raises(AccountingViolationError, match=r"STALE_OR_DELISTED_FILL"):
        _fresh_ledger().verify_step([us], [bar_us], a_delist, acc1, tr1)

    # Tamper 9: Spoofed liquidation reason on non-margin-call voluntary trade
    tr_spoof = [
        TradeOutputV3Py(
            exec_qty_micro=tr1[0].exec_qty_micro,
            exec_px_i64=tr1[0].exec_px_i64,
            notional_femto=tr1[0].notional_femto,
            fee_femto=tr1[0].fee_femto,
            reason=V15_EXEC_MARGIN_LIQUIDATION,
        )
    ]
    with pytest.raises(AccountingViolationError, match=r"SPOOFED_LIQUIDATION_REASON"):
        _fresh_ledger().verify_step([us], [bar_us], a1, acc1, tr_spoof)

    # Tamper 10: Insolvent CN_A cash buy (cash < 0 after positive buy in cash mode)
    cn_ledger = DoubleEntryAccountingVerifier(_usd(1_000.0), [cn], margin_mode=V15_MARGIN_CASH)
    cn_next = cn.clone()
    cn_next.qty_micro = _sh(100.0)
    cn_next.last_valid_mark_px_i64 = _px(100.0)
    cn_acc_bad = AccountStateV3Py(
        cash_femto=-_usd(9_000.0),
        nav_femto=_usd(1_000.0),
        cfg_enforce_margin_and_bankruptcy=1,
        margin_mode=V15_MARGIN_CASH,
    )
    cn_tr = TradeOutputV3Py(
        exec_qty_micro=_sh(100.0),
        exec_px_i64=_px(100.0),
        notional_femto=_usd(10_000.0),
        fee_femto=0,
        reason=V15_EXEC_OK,
    )
    with pytest.raises(AccountingViolationError, match=r"INSOLVENT_CASH_BUY"):
        cn_ledger.verify_step([cn], [bar_us], [cn_next], cn_acc_bad, [cn_tr])

    # Tamper 11: Insolvent under-margined US Reg-T fill ($10k buys $1M, maint=$250k > $10k!)
    um_ledger = DoubleEntryAccountingVerifier(_usd(10_000.0), [us], margin_mode=V15_MARGIN_REG_T)
    us_um = us.clone()
    us_um.qty_micro = _sh(10_000.0)
    us_um.last_valid_mark_px_i64 = _px(100.0)
    um_acc = AccountStateV3Py(
        cash_femto=-_usd(990_000.0),
        nav_femto=_usd(10_000.0),
        cfg_enforce_margin_and_bankruptcy=1,
        margin_mode=V15_MARGIN_REG_T,
    )
    um_tr = TradeOutputV3Py(
        exec_qty_micro=_sh(10_000.0),
        exec_px_i64=_px(100.0),
        notional_femto=_usd(1_000_000.0),
        fee_femto=0,
        reason=V15_EXEC_OK,
    )
    bar_flat = BarInputV3Py(
        prev_close_px_i64=_px(100.0),
        open_px_i64=_px(100.0),
        close_px_i64=_px(100.0),
    )
    with pytest.raises(AccountingViolationError, match=r"INSOLVENT_UNDERMARGINED"):
        um_ledger.verify_step([us], [bar_flat], [us_um], um_acc, [um_tr])

    # Tamper 12: Post-bankruptcy zombie trade AND Tamper 13: Phantom NAV rebound after ruin
    dead_ledger = DoubleEntryAccountingVerifier(0, [us])
    assert dead_ledger.saw_ruin is True
    with pytest.raises(AccountingViolationError, match=r"POST_BANKRUPTCY_ZOMBIE_TRADE"):
        dead_ledger.verify_step([us], [bar_flat], a1, acc1, tr1)
    rebound_acc = AccountStateV3Py(
        cash_femto=_usd(100.0),
        nav_femto=_usd(100.0),
        cfg_enforce_margin_and_bankruptcy=1,
    )
    with pytest.raises(AccountingViolationError, match=r"PHANTOM_REBOUND_AFTER_RUIN"):
        dead_ledger.verify_step([us], [bar_flat], [us], rebound_acc, [TradeOutputV3Py()])

    # Tamper 14: Phantom dividend injection (div_cash_femto > 0 when dividend_px_i64 == 0)
    bad = acc1.clone()
    bad.div_cash_femto += _usd(50.0)
    bad.cash_femto += _usd(50.0)
    bad.nav_femto += _usd(50.0)
    with pytest.raises(AccountingViolationError, match=r"PHANTOM_DIVIDEND_INJECTION"):
        _fresh_ledger().verify_step([us], [bar_us], a1, bad, tr1)

    # Tamper 15: Phantom ruin write-off while is_bankrupt == 0 & Crypto funding mismatch
    bad = acc1.clone()
    bad.realized_ruin_writeoff_femto += _usd(50.0)
    bad.cash_femto += _usd(50.0)
    bad.nav_femto += _usd(50.0)
    with pytest.raises(AccountingViolationError, match=r"PHANTOM_RUIN_WRITEOFF"):
        _fresh_ledger().verify_step([us], [bar_us], a1, bad, tr1)

    btc_acc0 = AccountStateV3Py(
        cash_femto=_usd(50_000.0),
        nav_femto=_usd(50_000.0),
        cfg_enforce_margin_and_bankruptcy=1,
    )
    bar_btc = BarInputV3Py(
        prev_close_px_i64=_px(100.0),
        open_px_i64=_px(100.0),
        close_px_i64=_px(100.0),
        adv_micro=_sh(5_000_000.0),
        funding_rate_ppb=-500_000,
        target_delta_qty_micro=_sh(100.0),
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        uptick_flag=1,
        new_session_day=1,
    )
    st_b, b1, bacc1, btr1 = step_world_v3_py(cfg0, [btc], [bar_btc], btc_acc0)
    assert st_b == V15_SIM_OK
    bacc_tamper = bacc1.clone()
    bacc_tamper.funding_pnl_femto += 1_000
    bacc_tamper.cash_femto -= 1_000
    bacc_tamper.nav_femto -= 1_000
    btc_ledger = DoubleEntryAccountingVerifier(btc_acc0.cash_femto, [btc])
    with pytest.raises(AccountingViolationError, match=r"FUNDING_MISMATCH"):
        btc_ledger.verify_step([btc], [bar_btc], b1, bacc_tamper, btr1)


@MED_SETTINGS
@given(
    us_deltas=st.lists(st.integers(min_value=-150, max_value=150), min_size=5, max_size=5),
    btc_deltas=st.lists(st.integers(min_value=-100, max_value=100), min_size=5, max_size=5),
    funding_ppb=st.integers(min_value=-1_000_000, max_value=1_000_000),
    borrow_ppb=st.integers(min_value=0, max_value=200_000),
    div_cents=st.integers(min_value=0, max_value=250),
)
@example(
    us_deltas=[100, -50, 0, -100, 20],
    btc_deltas=[50, 0, -25, 0, 10],
    funding_ppb=-500_000,
    borrow_ppb=100_000,
    div_cents=150,
)
def test_prop_rl04_hypothesis_multi_market_div_borrow_funding_zero_bit_conservation(
    us_deltas: list[int],
    btc_deltas: list[int],
    funding_ppb: int,
    borrow_ppb: int,
    div_cents: int,
) -> None:
    """RL-04 Property: Multi-market dividends + borrow + funding 0-bit parity & 0-femto ledger."""
    assets = [
        AssetStateV3Py(asset_uid=901, market_id=V15_MARKET_US_EQ, lot_size_micro=QTY_MICRO_SCALE),
        AssetStateV3Py(asset_uid=902, market_id=V15_MARKET_CRYPTO_24X7, lot_size_micro=1),
    ]
    stepper = WorldStepperV3(
        assets,
        _usd(80_000.0),
        config=WorldStepperConfig(
            backend="verify_parity",
            enforce_margin_and_bankruptcy=True,
            verify_double_entry=True,
        ),
    )
    us_px, btc_px = 100.0, 200.0
    prev_fees = 0
    for s in range(5):
        dec, op, cl = _step_ts(s)
        us_cl = max(20.0, us_px + (3.0 if s % 2 == 0 else -4.0))
        us_lo = min(us_px, us_cl) * (0.88 if s == 1 else 0.99)
        btc_cl = max(40.0, btc_px + (-8.0 if s % 2 == 0 else 6.0))
        div_px = int(div_cents * (PRICE_TICK_SCALE // 100))
        b_us = BarInputV3Py(
            prev_close_px_i64=_px(us_px),
            open_px_i64=_px(us_px),
            low_px_i64=_px(us_lo),
            close_px_i64=_px(us_cl),
            adv_micro=_sh(5_000_000.0),
            sigma_q32=Q32_ONE // 60,
            commission_ppb=150_000,
            borrow_rate_ppb=borrow_ppb,
            dividend_px_i64=div_px if (s == 1 and div_px > 0) else 0,
            ex_corp_event_id=9901 if (s == 1 and div_px > 0) else 0,
            pay_dividend_px_i64=div_px if (s == 3 and div_px > 0) else 0,
            pay_corp_event_id=9901 if (s == 3 and div_px > 0) else 0,
            target_delta_qty_micro=_sh(float(us_deltas[s])),
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            uptick_flag=1 if s % 2 == 0 else 0,
            new_session_day=1,
        )
        b_btc = BarInputV3Py(
            prev_close_px_i64=_px(btc_px),
            open_px_i64=_px(btc_px),
            low_px_i64=_px(min(btc_px, btc_cl)),
            close_px_i64=_px(btc_cl),
            adv_micro=_sh(5_000_000.0),
            sigma_q32=Q32_ONE // 60,
            commission_ppb=250_000,
            funding_rate_ppb=funding_ppb,
            target_delta_qty_micro=_sh(float(btc_deltas[s])),
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            uptick_flag=1,
            new_session_day=1,
        )
        rc = stepper.step([b_us, b_btc], decision_ts_ns=dec, open_ts_ns=op, close_ts_ns=cl)
        assert rc.status == V15_SIM_OK
        assert stepper.account.fees_femto >= prev_fees >= 0
        prev_fees = stepper.account.fees_femto
        us_px, btc_px = us_cl, btc_cl

    assert stepper.double_entry_verifier is not None
    assert len(stepper.double_entry_verifier.audits) == 5
    assert all(a.residual_femto == 0 for a in stepper.double_entry_verifier.audits)


# ---------------------------------------------------------------------------
# 4. Verifier-Neon-2 (#109) Regression Locks: D1 Causal Split, D2 Iterative
#    Liquidation, D3 Committed Config Immutability, D4 Spoofed MC Bypass Kills
# ---------------------------------------------------------------------------


def test_rl02_d1_multi_asset_open_execution_causal_invariance_to_future_close() -> None:
    """D1 (#109): Asset j's close_px (funding/borrow) has 0-bit effect on Asset i's open fill."""
    # Repro 1a: Asset 0 Crypto Perp funding vs Asset 1 CN-A open buy
    btc_init = AssetStateV3Py(
        asset_uid=1101,
        market_id=V15_MARKET_CRYPTO_24X7,
        lot_size_micro=1,
        qty_micro=_sh(100.0),
        sellable_start_micro=_sh(100.0),
        last_valid_mark_px_i64=_px(100.0),
    )
    cn_init = AssetStateV3Py(
        asset_uid=1102,
        market_id=V15_MARKET_CN_A,
        lot_size_micro=QTY_MICRO_SCALE,
        min_order_micro=QTY_MICRO_SCALE,
    )
    open_trades_funding: list[tuple[int, int, int, int, int]] = []
    for close0 in (10.0, 50.0, 100.0, 500.0):
        st = WorldStepperV3(
            [btc_init.clone(), cn_init.clone()],
            _usd(9_500.0),
            config=WorldStepperConfig(backend="verify_parity", verify_double_entry=True),
        )
        rc = _run_step(
            st,
            0,
            [
                BarInputV3Py(
                    prev_close_px_i64=_px(100.0),
                    open_px_i64=_px(100.0),
                    low_px_i64=_px(min(100.0, close0)),
                    close_px_i64=_px(close0),
                    adv_micro=_sh(5_000_000.0),
                    funding_rate_ppb=-50_000_000,
                    target_delta_qty_micro=0,
                    bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                    uptick_flag=1,
                    new_session_day=1,
                ),
                BarInputV3Py(
                    prev_close_px_i64=_px(100.0),
                    open_px_i64=_px(100.0),
                    low_px_i64=_px(100.0),
                    close_px_i64=_px(100.0),
                    adv_micro=_sh(5_000_000.0),
                    target_delta_qty_micro=_sh(100.0),
                    bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                    uptick_flag=1,
                    new_session_day=1,
                ),
            ],
        )
        tr1 = rc.trades[1]
        open_trades_funding.append(
            (tr1.exec_qty_micro, tr1.exec_px_i64, tr1.notional_femto, tr1.fee_femto, tr1.reason)
        )
    # Asset 1's open fill MUST be bit-identical regardless of Asset 0's future close_px!
    assert len(set(open_trades_funding)) == 1
    assert open_trades_funding[0][0] == _sh(95.0)
    assert open_trades_funding[0][4] == V15_EXEC_INSUFFICIENT_BUYING_POWER

    # Repro 1b: Asset 0 US short borrow fee vs Asset 1 CN-A open buy
    us_short = AssetStateV3Py(
        asset_uid=1103,
        market_id=V15_MARKET_US_EQ,
        lot_size_micro=QTY_MICRO_SCALE,
        qty_micro=_sh(-100.0),
        sellable_start_micro=_sh(-100.0),
        last_valid_mark_px_i64=_px(100.0),
    )
    open_trades_borrow: list[tuple[int, int, int, int, int]] = []
    for close0 in (50.0, 100.0, 140.0):
        st = WorldStepperV3(
            [us_short.clone(), cn_init.clone()],
            _usd(19_500.0),
            config=WorldStepperConfig(backend="verify_parity", verify_double_entry=True),
        )
        rc = _run_step(
            st,
            0,
            [
                BarInputV3Py(
                    prev_close_px_i64=_px(100.0),
                    open_px_i64=_px(100.0),
                    low_px_i64=_px(min(100.0, close0)),
                    close_px_i64=_px(close0),
                    adv_micro=_sh(5_000_000.0),
                    borrow_rate_ppb=50_000_000,
                    target_delta_qty_micro=0,
                    bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                    uptick_flag=1,
                    new_session_day=1,
                ),
                BarInputV3Py(
                    prev_close_px_i64=_px(100.0),
                    open_px_i64=_px(100.0),
                    low_px_i64=_px(100.0),
                    close_px_i64=_px(100.0),
                    adv_micro=_sh(5_000_000.0),
                    target_delta_qty_micro=_sh(200.0),
                    bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                    uptick_flag=1,
                    new_session_day=1,
                ),
            ],
        )
        tr1 = rc.trades[1]
        open_trades_borrow.append(
            (tr1.exec_qty_micro, tr1.exec_px_i64, tr1.notional_femto, tr1.fee_femto, tr1.reason)
        )
    assert len(set(open_trades_borrow)) == 1
    assert open_trades_borrow[0][0] == _sh(195.0)
    assert open_trades_borrow[0][4] == V15_EXEC_INSUFFICIENT_BUYING_POWER


def test_rl02_d2_iterative_liquidation_restores_solvency_all_3_margin_modes() -> None:
    """D2 (#109): Iterative liquidation restores nav >= maint (or bankruptcy) across all 3 modes."""
    # Repro 2a: US Reg-T with 50 bps exit commission
    us_a = AssetStateV3Py(
        asset_uid=1201,
        market_id=V15_MARKET_US_EQ,
        lot_size_micro=QTY_MICRO_SCALE,
        qty_micro=_sh(1_000.0),
        sellable_start_micro=_sh(1_000.0),
        last_valid_mark_px_i64=_px(100.0),
    )
    st_regt = WorldStepperV3(
        [us_a],
        -_usd(76_000.0),
        config=WorldStepperConfig(
            backend="verify_parity",
            margin_mode=V15_MARGIN_REG_T,
            verify_double_entry=True,
        ),
    )
    rc_regt = _run_step(
        st_regt,
        0,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(100.0),
                open_px_i64=_px(100.0),
                low_px_i64=_px(100.0),
                close_px_i64=_px(100.0),
                adv_micro=_sh(5_000_000.0),
                commission_ppb=5_000_000,
                target_delta_qty_micro=0,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=1,
                new_session_day=0,
            )
        ],
    )
    assert rc_regt.status == V15_SIM_OK
    assert st_regt.account.is_bankrupt == 0
    assert st_regt.account.margin_call_active == 1
    rem_not = abs(st_regt.assets[0].qty_micro * _px(100.0))
    ok_mr, _, maint_regt = _compute_portfolio_margin_reqs_py(
        V15_MARGIN_REG_T, 0, [0, rem_not, 0, 0], [0, 0, 0, 0]
    )
    assert ok_mr and st_regt.account.nav_femto >= maint_regt

    # Repro 2b-1: Crypto-Perp Tier-1 (0.4% MMR < 0.5% liq fee) -> full close -> bankruptcy!
    btc_t1 = AssetStateV3Py(
        asset_uid=1202,
        market_id=V15_MARKET_CRYPTO_24X7,
        lot_size_micro=1,
        qty_micro=_sh(500.0),
        sellable_start_micro=_sh(500.0),
        last_valid_mark_px_i64=_px(100.0),
    )
    st_ct1 = WorldStepperV3(
        [btc_t1],
        -_usd(45_000.0),
        config=WorldStepperConfig(
            backend="verify_parity",
            margin_mode=V15_MARGIN_CRYPTO_PERP,
            max_leverage_x=20,
            verify_double_entry=True,
        ),
    )
    rc_ct1 = _run_step(
        st_ct1,
        0,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(100.0),
                open_px_i64=_px(95.0),
                low_px_i64=_px(90.36),
                close_px_i64=_px(90.36),
                adv_micro=_sh(5_000_000.0),
                commission_ppb=0,
                target_delta_qty_micro=0,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=1,
                new_session_day=0,
            )
        ],
    )
    assert rc_ct1.status == V15_SIM_OK
    assert st_ct1.account.is_bankrupt == 1
    assert st_ct1.account.nav_femto == 0
    assert st_ct1.assets[0].qty_micro == 0

    # Repro 2b-2: Crypto-Perp Tier-3 (1.0% MMR > 0.5% liq fee) -> partial liq restores solvency!
    btc_t3 = AssetStateV3Py(
        asset_uid=1203,
        market_id=V15_MARKET_CRYPTO_24X7,
        lot_size_micro=1,
        qty_micro=_sh(10_000.0),
        sellable_start_micro=_sh(10_000.0),
        last_valid_mark_px_i64=_px(100.0),
    )
    st_ct3 = WorldStepperV3(
        [btc_t3],
        -_usd(991_000.0),  # nav = $9,000 < 1.0% Tier-3 MMR = $10,000
        config=WorldStepperConfig(
            backend="verify_parity",
            margin_mode=V15_MARGIN_CRYPTO_PERP,
            max_leverage_x=20,
            verify_double_entry=True,
        ),
    )
    rc_ct3 = _run_step(
        st_ct3,
        0,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(100.0),
                open_px_i64=_px(100.0),
                low_px_i64=_px(100.0),
                close_px_i64=_px(100.0),
                adv_micro=_sh(50_000_000.0),
                commission_ppb=0,
                target_delta_qty_micro=0,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=1,
                new_session_day=0,
            )
        ],
    )
    assert rc_ct3.status == V15_SIM_OK
    assert st_ct3.account.is_bankrupt == 0
    assert st_ct3.account.margin_call_active == 1
    assert st_ct3.assets[0].qty_micro > 0
    rem_c = abs(st_ct3.assets[0].qty_micro * _px(100.0))
    ok_mc, _, maint_c = _compute_portfolio_margin_reqs_py(
        V15_MARGIN_CRYPTO_PERP, 20, [0, 0, 0, rem_c], [0, 0, 0, 0]
    )
    assert ok_mc and st_ct3.account.nav_femto >= maint_c

    # Repro 2c: US PM Hedged pair (long 10k A @ $98.5 + short 10k B @ $101.0, cash=$120k)
    pm_a = AssetStateV3Py(
        asset_uid=1204,
        market_id=V15_MARKET_US_EQ,
        lot_size_micro=QTY_MICRO_SCALE,
        qty_micro=_sh(10_000.0),
        sellable_start_micro=_sh(10_000.0),
        last_valid_mark_px_i64=_px(100.0),
    )
    pm_b = AssetStateV3Py(
        asset_uid=1205,
        market_id=V15_MARKET_US_EQ,
        lot_size_micro=QTY_MICRO_SCALE,
        qty_micro=_sh(-10_000.0),
        sellable_start_micro=_sh(-10_000.0),
        last_valid_mark_px_i64=_px(100.0),
    )
    st_pm = WorldStepperV3(
        [pm_a, pm_b],
        _usd(120_000.0),
        config=WorldStepperConfig(
            backend="verify_parity",
            margin_mode=V15_MARGIN_PORTFOLIO,
            max_leverage_x=10,
            verify_double_entry=True,
        ),
    )
    rc_pm = _run_step(
        st_pm,
        0,
        [
            BarInputV3Py(
                prev_close_px_i64=_px(100.0),
                open_px_i64=_px(100.0),
                low_px_i64=_px(98.5),
                close_px_i64=_px(98.5),
                adv_micro=_sh(50_000_000.0),
                commission_ppb=100_000,
                target_delta_qty_micro=0,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=1,
                new_session_day=0,
            ),
            BarInputV3Py(
                prev_close_px_i64=_px(100.0),
                open_px_i64=_px(100.0),
                low_px_i64=_px(100.0),
                close_px_i64=_px(101.0),
                adv_micro=_sh(50_000_000.0),
                commission_ppb=100_000,
                target_delta_qty_micro=0,
                bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                uptick_flag=1,
                new_session_day=0,
            ),
        ],
    )
    assert rc_pm.status == V15_SIM_OK
    assert st_pm.account.is_bankrupt == 0
    assert st_pm.account.margin_call_active == 1
    # Verify surgical ~3.6% hedged step-down (NEVER nukes the $2M portfolio via 1-share ping-pong!)
    assert abs(st_pm.assets[0].qty_micro) > _sh(8_000.0)
    assert abs(st_pm.assets[1].qty_micro) > _sh(8_000.0)
    l_pm = abs(st_pm.assets[0].qty_micro * _px(98.5))
    s_pm = abs(st_pm.assets[1].qty_micro * _px(101.0))
    ok_mp, _, maint_pm = _compute_portfolio_margin_reqs_py(
        V15_MARGIN_PORTFOLIO, 10, [0, l_pm, 0, 0], [0, s_pm, 0, 0]
    )
    assert ok_mp and st_pm.account.nav_femto >= maint_pm


def test_rl02_d3_direct_abi_rejects_mid_episode_margin_config_mutation() -> None:
    """D3 (#109): Both C++20 and Python direct ABI reject mid-episode margin config mutations."""
    bridge = V15NativeWorldSimBridge()
    us = AssetStateV3Py(asset_uid=1301, market_id=V15_MARKET_US_EQ, lot_size_micro=QTY_MICRO_SCALE)
    acc0 = AccountStateV3Py(cash_femto=_usd(10_000.0), nav_femto=_usd(10_000.0))
    dec0, op0, cl0 = _step_ts(0)
    bar0 = BarInputV3Py(
        prev_close_px_i64=_px(100.0),
        open_px_i64=_px(100.0),
        close_px_i64=_px(100.0),
        adv_micro=_sh(5_000_000.0),
        target_delta_qty_micro=0,
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        uptick_flag=1,
        new_session_day=1,
    )
    cfg0 = StepConfigV3Py(
        decision_ts_ns=dec0,
        open_ts_ns=op0,
        close_ts_ns=cl0,
        enforce_margin_and_bankruptcy=1,
        margin_mode=V15_MARGIN_CASH,
        max_leverage_x=1,
    )
    st_py0, a1, acc1, _ = step_world_v3_py(cfg0, [us], [bar0], acc0)
    st_c0, a1_c, acc1_c, _, _ = bridge.step_world_v3(cfg0, [us], [bar0], acc0)
    assert st_py0 == V15_SIM_OK and st_c0 == V15_SIM_OK
    assert acc1.has_committed_avail_ts == 1
    assert acc1.margin_mode == V15_MARGIN_CASH and acc1.max_leverage_x == 1
    assert acc1_c.margin_mode == V15_MARGIN_CASH and acc1_c.max_leverage_x == 1

    # Step 1: Attempt mid-episode hijack to CRYPTO_PERP + 50x leverage -> MUST fail closed!
    dec1, op1, cl1 = _step_ts(1)
    bar1 = BarInputV3Py(
        prev_close_px_i64=_px(100.0),
        open_px_i64=_px(100.0),
        close_px_i64=_px(100.0),
        adv_micro=_sh(5_000_000.0),
        target_delta_qty_micro=_sh(400.0),
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        uptick_flag=1,
        new_session_day=1,
    )
    cfg_hijack = StepConfigV3Py(
        step_idx=1,
        decision_ts_ns=dec1,
        open_ts_ns=op1,
        close_ts_ns=cl1,
        enforce_margin_and_bankruptcy=1,
        margin_mode=V15_MARGIN_CRYPTO_PERP,
        max_leverage_x=50,
    )
    st_hp, _, _, _ = step_world_v3_py(cfg_hijack, a1, [bar1], acc1)
    st_hc, _, _, _, _ = bridge.step_world_v3(cfg_hijack, a1_c, [bar1], acc1_c)
    assert st_hp == V15_SIM_INVALID_ARGUMENT
    assert st_hc == V15_SIM_INVALID_ARGUMENT

    # Also reject flipping committed legacy enforce=0 -> strict enforce=1 mid-episode
    cfg_leg0 = StepConfigV3Py(decision_ts_ns=dec0, open_ts_ns=op0, close_ts_ns=cl0)
    st_l0, al1, accl1, _ = step_world_v3_py(cfg_leg0, [us], [bar0], acc0)
    assert st_l0 == V15_SIM_OK and accl1.cfg_enforce_margin_and_bankruptcy == 0
    cfg_flip = StepConfigV3Py(
        step_idx=1,
        decision_ts_ns=dec1,
        open_ts_ns=op1,
        close_ts_ns=cl1,
        enforce_margin_and_bankruptcy=1,
    )
    assert step_world_v3_py(cfg_flip, al1, [bar1], accl1)[0] == V15_SIM_INVALID_ARGUMENT
    assert bridge.step_world_v3(cfg_flip, al1, [bar1], accl1)[0] == V15_SIM_INVALID_ARGUMENT

    # Positive control: zero-initialized cfg (SoA inheritance) succeeds & keeps CASH(1) / lev=1!
    cfg_inherit = StepConfigV3Py(step_idx=1, decision_ts_ns=dec1, open_ts_ns=op1, close_ts_ns=cl1)
    st_ip, _, acc_ip, tr_ip = step_world_v3_py(cfg_inherit, a1, [bar1], acc1)
    st_ic, _, acc_ic, tr_ic, _ = bridge.step_world_v3(cfg_inherit, a1_c, [bar1], acc1_c)
    assert st_ip == V15_SIM_OK and st_ic == V15_SIM_OK
    assert acc_ip.margin_mode == V15_MARGIN_CASH and acc_ic.margin_mode == V15_MARGIN_CASH
    assert tr_ip[0].exec_qty_micro == _sh(100.0) and tr_ic[0].exec_qty_micro == _sh(100.0)


def test_rl04_d4_double_entry_ledger_kills_spoofed_margin_call_active_bypasses() -> None:
    """D4 (#109): Verifier rejects spoofed margin_call_active=1 stale, risk-inc & undermargined."""
    us0 = AssetStateV3Py(
        asset_uid=1401,
        market_id=V15_MARKET_US_EQ,
        lot_size_micro=QTY_MICRO_SCALE,
        qty_micro=_sh(100.0),
        sellable_start_micro=_sh(100.0),
        last_valid_mark_px_i64=_px(100.0),
    )
    bar_flat = BarInputV3Py(
        prev_close_px_i64=_px(100.0),
        open_px_i64=_px(100.0),
        close_px_i64=_px(100.0),
        bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
    )

    # Bypass 4a-1: margin_call_active=1 + V15_EXEC_MARGIN_LIQUIDATION on stale risk-increasing BUY
    led_a = DoubleEntryAccountingVerifier(_usd(10_000.0), [us0])
    us_stale = us0.clone()
    us_stale.qty_micro = _sh(150.0)
    us_stale.mark_is_stale = 1
    acc_stale = AccountStateV3Py(
        cash_femto=_usd(5_000.0),
        nav_femto=_usd(20_000.0),
        cfg_enforce_margin_and_bankruptcy=1,
        margin_mode=V15_MARGIN_REG_T,
        margin_call_active=1,
    )
    tr_spoof = TradeOutputV3Py(
        exec_qty_micro=_sh(50.0),
        exec_px_i64=_px(100.0),
        notional_femto=_usd(5_000.0),
        fee_femto=0,
        reason=V15_EXEC_MARGIN_LIQUIDATION,
    )
    with pytest.raises(AccountingViolationError, match=r"STALE_OR_DELISTED_FILL"):
        led_a.verify_step([us0], [bar_flat], [us_stale], acc_stale, [tr_spoof])

    # Bypass 4a-2: margin_call_active=1 + V15_EXEC_MARGIN_LIQUIDATION on non-stale risk-inc BUY
    us_nonstale = us_stale.clone()
    us_nonstale.mark_is_stale = 0
    with pytest.raises(AccountingViolationError, match=r"SPOOFED_LIQUIDATION_REASON"):
        led_a.verify_step([us0], [bar_flat], [us_nonstale], acc_stale, [tr_spoof])

    # Bypass 4b: margin_call_active=1 with zero trades on liquid under-margined US Reg-T portfolio
    us_big = AssetStateV3Py(
        asset_uid=1402,
        market_id=V15_MARKET_US_EQ,
        lot_size_micro=QTY_MICRO_SCALE,
        qty_micro=_sh(1_000.0),
        sellable_start_micro=_sh(1_000.0),
        last_valid_mark_px_i64=_px(100.0),
    )
    led_b = DoubleEntryAccountingVerifier(-_usd(85_000.0), [us_big], margin_mode=V15_MARGIN_REG_T)
    acc_um = AccountStateV3Py(
        cash_femto=-_usd(85_000.0),
        nav_femto=_usd(15_000.0),  # < 25% maint = $25,000!
        cfg_enforce_margin_and_bankruptcy=1,
        margin_mode=V15_MARGIN_REG_T,
        margin_call_active=1,
    )
    with pytest.raises(AccountingViolationError, match=r"INSOLVENT_UNDERMARGINED"):
        led_b.verify_step([us_big], [bar_flat], [us_big], acc_um, [TradeOutputV3Py()])

    # Positive control: halted position (cannot be liquidated) with margin_call_active=1 passes!
    us_halted = us_big.clone()
    us_halted.tradability_bits = TRAD_BIT_HALTED
    us_halted.mark_is_stale = 1
    bar_halt = BarInputV3Py(
        prev_close_px_i64=_px(100.0),
        open_px_i64=0,
        close_px_i64=0,
        bar_tradability_bits=TRAD_BIT_HALTED,
    )
    audit_halt = led_b.verify_step([us_big], [bar_halt], [us_halted], acc_um, [TradeOutputV3Py()])
    assert audit_halt.residual_femto == 0

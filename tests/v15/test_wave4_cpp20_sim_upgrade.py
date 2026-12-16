"""MARS-TITAN V15 — Wave 4 Pillar A Hostile Verification & Deterministic Hypothesis Property Suite.

Verifies:
- AST hygiene (`bare_asserts == 0`, `top_level_torch == 0` in production module)
- Exact Stage-1 (`0`-byte V3 wire break) & Stage-2 (`V3Ex`) ABI layouts + live C++20 handshake
- Lock 1: `OW2` (`mode=2`) `0-bit` C++20 <-> Python parity (Hypothesis), single decay, unconditional
  `E1`, exact `E_OW2_USD` femto, exact pre-trade overhang, Step-0/mid-episode provenance guards,
  and legacy `mode=0/1` `0-bit` delegation
- Lock 2: `P27` (`SIM-REAL-04b`) zero closed-cycle arbitrage + `SIM-REAL-05b` `0-femto` telescoping
  `3/2` child-order splitting invariance (Hypothesis)
- Lock 3: `P26` (`SIM-REAL-03b`) exact `S* = 113` (`max_lev=20`) & `S* = 105` (`max_lev=10` valley),
  `B01` `120/120` permutation `0-bit` SHA-256 invariance, duplicate-UID fail-closed
- Lock 4: Causal `pre_mark_v`, zero self-marking, Shumway `-30%/-55%/-100%`, locate/recall queue,
  intraday `-10%` SEC Rule 201 SSR, segregated short proceeds + 3-rate calendar accrual, realistic
  forced liquidation (`P15/P17`), absorbing bankruptcy, multi-step SoA `0-bit` `traj_sha256` parity,
  `.v15b` unclipped `terminal_events` (`-0.90`), structural `DecisionView[t]`/`ExecutionView[t+1]`
  `0-ULP` forward-perturbation barrier, causal `<= t-1` 21d `EDGE` half-spread, and hard
  Mode-A / Reserve / Mode-B pre-materialization seals.
"""

from __future__ import annotations

import ast
import itertools
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import mars_titan.v15.rl_worlds.wave4_sim_exact_math_v3_upgrade as w4  # noqa: E402

_WAVE4_MOD = w4  # Ensures deterministic import order across repo-root and scratch/ ruff configs.
from mars_titan.v15.rl_worlds.exact_math_py import (  # noqa: E402
    FEMTO_SCALE,
    I64_MAX,
    I64_MIN,
    PRICE_TICK_SCALE,
    Q32_ONE,
    QTY_MICRO_SCALE,
    TRAD_BIT_BUY_EXEC,
    TRAD_BIT_DELIST_TERMINAL,
    TRAD_BIT_HALTED,
    TRAD_BIT_SELL_EXEC,
    TRAD_BIT_SHORTABLE,
    V15_EXEC_BANKRUPT_HALT,
    V15_EXEC_SSR_BLOCKED,
    V15_MARGIN_AUTO,
    V15_MARGIN_CASH,
    V15_MARGIN_PORTFOLIO,
    V15_MARGIN_REG_T,
    V15_MARKET_CN_A,
    V15_MARKET_CRYPTO_24X7,
    V15_MARKET_US_EQ,
    V15_SIM_INVALID_ARGUMENT,
    V15_SIM_OK,
    CTypesAccountStateV3,
    CTypesAssetStateV3,
    CTypesBarInputV3,
    CTypesFlatBookL2,
    CTypesI128Wire,
    CTypesStepConfigV3,
)

# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _px(dollars: int) -> int:
    return int(dollars) * PRICE_TICK_SCALE


def _qty(shares: int) -> int:
    return int(shares) * QTY_MICRO_SCALE


def _usd(dollars: int) -> int:
    return int(dollars) * FEMTO_SCALE


def _make_asset(uid: int, market_id: int, qty_micro: int, last_mark: int) -> CTypesAssetStateV3:
    a = CTypesAssetStateV3()
    a.asset_uid = uid
    a.market_id = market_id
    a.qty_micro = qty_micro
    a.sellable_start_micro = 0 if (market_id == V15_MARKET_CN_A and qty_micro < 0) else qty_micro
    a.last_valid_mark_px_i64 = last_mark
    a.lot_size_micro = QTY_MICRO_SCALE if market_id == V15_MARKET_CN_A else 1
    a.min_order_micro = a.lot_size_micro
    a.tradability_bits = TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC | TRAD_BIT_SHORTABLE
    return a


def _make_bar(prev_close: int, open_px: int, close_px: int, target_delta: int) -> CTypesBarInputV3:
    b = CTypesBarInputV3()
    b.prev_close_px_i64 = prev_close
    b.open_px_i64 = open_px
    b.close_px_i64 = close_px
    b.adv_micro = _qty(1_000_000)
    b.sigma_q32 = Q32_ONE // 50
    b.target_delta_qty_micro = target_delta
    b.bar_tradability_bits = TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC | TRAD_BIT_SHORTABLE
    b.new_session_day = 1
    return b


def _make_account(
    cash_femto: int,
    margin_mode: int,
    max_lev: int,
    ow_mode: int = w4.V15_OW_IMPACT_GATHERAL_Q64_OW2,
) -> CTypesAccountStateV3:
    acc = CTypesAccountStateV3()
    acc.cash_femto = CTypesI128Wire.from_int(cash_femto)
    acc.nav_femto = CTypesI128Wire.from_int(cash_femto)
    acc.margin_mode = margin_mode
    acc.max_leverage_x = max_lev
    acc.cfg_ow_impact_mode = ow_mode
    acc.cfg_enforce_margin_and_bankruptcy = 1
    return acc


def _make_cfg(
    n_assets: int,
    margin_mode: int,
    max_lev: int,
    ow_mode: int = w4.V15_OW_IMPACT_GATHERAL_Q64_OW2,
    step_idx: int = 0,
) -> CTypesStepConfigV3:
    cfg = CTypesStepConfigV3()
    cfg.n_assets = n_assets
    cfg.decision_ts_ns = 1_700_000_000_000_000_000 + step_idx * 86_400_000_000_000
    cfg.open_ts_ns = cfg.decision_ts_ns + 1_000_000_000
    cfg.close_ts_ns = cfg.open_ts_ns + 23_400_000_000_000
    cfg.step_idx = step_idx
    cfg.margin_mode = margin_mode
    cfg.max_leverage_x = max_lev
    cfg.margin_mode = margin_mode
    cfg.ow_impact_mode = ow_mode
    cfg.enforce_margin_and_bankruptcy = 1
    cfg.rho_ow_step_q32 = Q32_ONE // 4
    cfg.ow_lambda_trans_q32 = Q32_ONE // 10
    cfg.ow_lambda_perm_q32 = Q32_ONE // 20
    return cfg


@pytest.fixture(scope="module")
def native_lib() -> w4.Wave4NativeLib:
    return w4.Wave4NativeLib()


# ---------------------------------------------------------------------------
# 1. AST Hygiene & ABI Handshake
# ---------------------------------------------------------------------------


def test_ast_hygiene_and_abi_handshake(native_lib: w4.Wave4NativeLib) -> None:
    prod_path = (
        Path(__file__).resolve().parents[2]
        / "src/mars_titan/v15/rl_worlds/wave4_sim_exact_math_v3_upgrade.py"
    )
    tree = ast.parse(prod_path.read_text(encoding="utf-8"))
    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Bare asserts found in production module: {bare_asserts}"

    top_level_torch = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch" or alias.name.startswith("torch."):
                    top_level_torch.append(node.lineno)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and (node.module == "torch" or node.module.startswith("torch."))
        ):
            top_level_torch.append(node.lineno)
    assert top_level_torch == [], f"Top-level torch imports forbidden: {top_level_torch}"

    py_sizes = w4.verify_wave4_ctypes_abi_layout()
    cpp_sizes = native_lib.verify_native_abi_handshake()
    for k, cpp_sz in cpp_sizes.items():
        assert py_sizes[k] == cpp_sz == w4.EXPECTED_ABI_SIZES[k]


# ---------------------------------------------------------------------------
# 2. Lock 1: OW2 0-Bit C++20 <-> Python Parity (Hypothesis) + Guards
# ---------------------------------------------------------------------------


@settings(max_examples=120, derandomize=True, database=None)
@given(
    jp=st.integers(min_value=-(10**12), max_value=10**12),
    jt=st.integers(min_value=-(10**12), max_value=10**12),
    open_px=st.sampled_from([1, 1000, _px(1), _px(50), _px(1000), _px(500_000)]),
    adv_micro=st.sampled_from([1, 1000, _qty(1_000), _qty(1_000_000), _qty(10**9)]),
    sigma_q32=st.sampled_from([0, 1, Q32_ONE // 100, Q32_ONE // 8, Q32_ONE - 1]),
    lam_p=st.sampled_from([0, 1, Q32_ONE // 20, Q32_ONE // 4]),
    lam_t=st.sampled_from([0, 1, Q32_ONE // 10, Q32_ONE // 2]),
    q_filled=st.integers(min_value=-_qty(500_000), max_value=_qty(500_000)),
    gamma_q32=st.sampled_from([0, 1, Q32_ONE // 2, Q32_ONE - 1, Q32_ONE]),
    tight_band=st.booleans(),
)
def test_lock1_ow2_hypothesis_0bit_cpp_vs_python_parity(
    native_lib: w4.Wave4NativeLib,
    jp: int,
    jt: int,
    open_px: int,
    adv_micro: int,
    sigma_q32: int,
    lam_p: int,
    lam_t: int,
    q_filled: int,
    gamma_q32: int,
    tight_band: bool,
) -> None:
    if tight_band:
        lo_px = max(1, (open_px * 9) // 10)
        hi_px = min(I64_MAX, max(open_px, (open_px * 11) // 10))
    else:
        lo_px = 1
        hi_px = I64_MAX

    c_res = native_lib.ow2_step_bar_standalone(
        jp, jt, open_px, adv_micro, sigma_q32, lam_p, lam_t, q_filled, gamma_q32, lo_px, hi_px
    )
    p_res = w4.ow2_step_bar_standalone_py(
        jp, jt, open_px, adv_micro, sigma_q32, lam_p, lam_t, q_filled, gamma_q32, lo_px, hi_px
    )
    assert c_res == p_res
    st_code, new_jp, new_jt, exec_px, work = c_res
    assert st_code == V15_SIM_OK
    assert lo_px <= exec_px <= hi_px

    # Unconditional E1 energy postcondition check:
    ht = int((jt * gamma_q32) / Q32_ONE) if jt >= 0 else -int(((-jt) * gamma_q32) / Q32_ONE)
    old_e = jp * jp + ht * ht
    new_e = new_jp * new_jp + new_jt * new_jt
    assert (new_e - old_e) * FEMTO_SCALE <= (work << 65)


def test_lock1_energy_overhang_single_decay_and_provenance(native_lib: w4.Wave4NativeLib) -> None:
    a = _make_asset(11, V15_MARKET_US_EQ, _qty(500), _px(100))
    a.ow_trans_q32 = 123 * Q32_ONE
    a.ow_perm_q32 = -45 * Q32_ONE
    b = _make_bar(_px(100), _px(100), _px(101), _qty(2_000))
    acc = _make_account(_usd(2_000_000), V15_MARGIN_REG_T, 2)
    cfg = _make_cfg(1, V15_MARGIN_REG_T, 2)
    cfg.rho_ow_step_q32 = Q32_ONE // 2

    c_step = native_lib.step_world_v3_wave4(cfg, [a], [b], acc)
    p_step = w4.step_world_v3_wave4_py(cfg, [a], [b], acc)
    assert c_step.status == V15_SIM_OK
    assert p_step.status == V15_SIM_OK
    assert c_step.state_sha256 == p_step.state_sha256

    # Exact E_OW2_USD femto parity & pre-trade overhang 0-ULP parity
    st_e, te_c, ae_c = native_lib.ow2_energy_femto(c_step.next_assets)
    te_p, ae_p = w4.ow2_compute_energy_femto_py(c_step.next_assets)
    assert st_e == V15_SIM_OK
    assert te_c == te_p == c_step.next_w4_ext.ow2_energy_trans_femto.to_int()
    assert ae_c == ae_p == c_step.next_w4_ext.ow2_energy_total_femto.to_int()

    gamma = w4.exp_neg_q32_py(int(cfg.rho_ow_step_q32))
    st_oc, ov_c = native_lib.ow2_pretrade_overhang(
        int(c_step.next_assets[0].ow_perm_q32),
        int(c_step.next_assets[0].ow_trans_q32),
        _px(100),
        int(b.adv_micro),
        int(b.sigma_q32),
        int(cfg.ow_lambda_perm_q32),
        int(cfg.ow_lambda_trans_q32),
        gamma,
    )
    st_op, ov_p = w4.ow2_pretrade_overhang_py(
        int(c_step.next_assets[0].ow_perm_q32),
        int(c_step.next_assets[0].ow_trans_q32),
        _px(100),
        int(b.adv_micro),
        int(b.sigma_q32),
        int(cfg.ow_lambda_perm_q32),
        int(cfg.ow_lambda_trans_q32),
        gamma,
    )
    assert st_oc == st_op == V15_SIM_OK
    assert ov_c == ov_p

    # Step-0 provenance veto (entering mode=2 with nonzero OW state from mode=0)
    acc_m0 = _make_account(_usd(2_000_000), V15_MARGIN_REG_T, 2, ow_mode=0)
    assert native_lib.step_world_v3_wave4(cfg, [a], [b], acc_m0).status == V15_SIM_INVALID_ARGUMENT
    assert w4.step_world_v3_wave4_py(cfg, [a], [b], acc_m0).status == V15_SIM_INVALID_ARGUMENT


# ---------------------------------------------------------------------------
# 3. Lock 2: 3/2 Telescoping (Hypothesis) & P27 L2+OW2 Closed-Cycle Zero-Arb
# ---------------------------------------------------------------------------


@settings(max_examples=80, derandomize=True, database=None)
@given(
    ref_px=st.sampled_from([_px(1), _px(17) + 123_456, _px(187) + 987_654, _px(50_000)]),
    r_ppb=st.sampled_from([0, 100_000, 1_500_000, 10_000_000]),
    adv_micro=st.sampled_from([_qty(10_000), _qty(1_000_000), _qty(25_000_000)]),
    parts=st.lists(st.integers(min_value=1, max_value=_qty(20_000)), min_size=2, max_size=8),
)
def test_lock2_3_2_telescoping_0femto_hypothesis(
    native_lib: w4.Wave4NativeLib,
    ref_px: int,
    r_ppb: int,
    adv_micro: int,
    parts: list[int],
) -> None:
    total_q = sum(parts)
    st_c_tot, w_c_tot = native_lib.temp_impact_3_2_delta_work_femto(
        ref_px, r_ppb, adv_micro, 0, total_q
    )
    st_p_tot, w_p_tot = w4.temp_impact_3_2_delta_work_femto_py(ref_px, r_ppb, adv_micro, 0, total_q)
    assert st_c_tot == st_p_tot == V15_SIM_OK
    assert w_c_tot == w_p_tot

    v_used = 0
    sum_c = 0
    sum_p = 0
    for qk in parts:
        sc, dc = native_lib.temp_impact_3_2_delta_work_femto(ref_px, r_ppb, adv_micro, v_used, qk)
        sp, dp = w4.temp_impact_3_2_delta_work_femto_py(ref_px, r_ppb, adv_micro, v_used, qk)
        assert sc == sp == V15_SIM_OK
        assert dc == dp >= 0
        sum_c += dc
        sum_p += dp
        v_used += qk
    # EXACT 0-femto telescoping split invariance!
    assert sum_c == w_c_tot
    assert sum_p == w_p_tot


def test_lock2_p27_l2_ow2_closed_cycle_zero_arb_and_parity(native_lib: w4.Wave4NativeLib) -> None:
    p0 = _px(101) + 17
    q = 12_345
    a = _make_asset(1, V15_MARKET_US_EQ, 0, p0)
    acc = _make_account(_usd(10_000_000), V15_MARGIN_REG_T, 2)
    bk = CTypesFlatBookL2()
    bk.ask_px_i64[0] = p0
    bk.ask_qty_i64[0] = 4_000
    bk.ask_px_i64[1] = p0 + 11
    bk.ask_qty_i64[1] = 4_000
    bk.bid_px_i64[0] = p0
    bk.bid_qty_i64[0] = 4_000
    bk.bid_px_i64[1] = p0 - 11
    bk.bid_qty_i64[1] = 4_000

    b1 = _make_bar(p0, p0, p0, q)
    b1.has_book_l2 = 1
    b1_ex = w4.CTypesBarInputV3Ex(
        base=b1, half_spread_ppb=500_000, temp_impact_r_ppb=1_000_000, session_id=1
    )
    cfg1 = _make_cfg(1, V15_MARGIN_REG_T, 2, step_idx=0)
    cfg1.rho_ow_step_q32 = 0
    cfg1_ex = w4.CTypesStepConfigV3Ex(
        base=cfg1,
        wave4_flags=w4.W4_FLAG_TEMP_3_2_IMPACT
        | w4.W4_FLAG_3PIECE_PM_BISECTION
        | w4.W4_FLAG_REALISTIC_FORCED_LIQ,
    )

    c1 = native_lib.step_world_v3_wave4(
        cfg1, [a], [b1], acc, books=[bk], cfg_ex=cfg1_ex, bars_ex=[b1_ex]
    )
    p1 = w4.step_world_v3_wave4_py(
        cfg1, [a], [b1], acc, books=[bk], cfg_ex=cfg1_ex, bars_ex=[b1_ex]
    )
    assert c1.status == p1.status == V15_SIM_OK
    assert c1.state_sha256 == p1.state_sha256

    b2 = _make_bar(p0, p0, p0, -q)
    b2.has_book_l2 = 1
    b2_ex = w4.CTypesBarInputV3Ex(
        base=b2, half_spread_ppb=500_000, temp_impact_r_ppb=1_000_000, session_id=2
    )
    cfg2 = _make_cfg(1, V15_MARGIN_REG_T, 2, step_idx=1)
    cfg2.rho_ow_step_q32 = 0
    cfg2_ex = w4.CTypesStepConfigV3Ex(base=cfg2, wave4_flags=cfg1_ex.wave4_flags)

    c2 = native_lib.step_world_v3_wave4(
        cfg2,
        c1.next_assets,
        [b2],
        c1.next_account,
        prev_ext=c1.next_ext,
        books=c1.next_books,
        cfg_ex=cfg2_ex,
        prev_assets_ex=c1.next_assets_ex,
        bars_ex=[b2_ex],
        prev_w4_ext=c1.next_w4_ext,
    )
    p2 = w4.step_world_v3_wave4_py(
        cfg2,
        p1.next_assets,
        [b2],
        p1.next_account,
        prev_ext=p1.next_ext,
        books=p1.next_books,
        cfg_ex=cfg2_ex,
        prev_assets_ex=p1.next_assets_ex,
        bars_ex=[b2_ex],
        prev_w4_ext=p1.next_w4_ext,
    )
    assert c2.status == p2.status == V15_SIM_OK
    assert c2.state_sha256 == p2.state_sha256
    assert c2.next_assets[0].qty_micro == 0
    assert c2.next_account.cash_femto.to_int() < acc.cash_femto.to_int()
    assert w4.verify_0femto_double_entry_conservation(c2.next_assets, [p0], c2.next_account) == 0


# ---------------------------------------------------------------------------
# 4. Lock 3: P26 Exact S*=113 & Valley S*=105 + B01 120-Perm Invariance
# ---------------------------------------------------------------------------


def test_lock3_p26_exact_pm_s113_and_b01_120_permutations(native_lib: w4.Wave4NativeLib) -> None:
    # P26: L=100, S=0, E=12, d_B=-240, max_lev=20 => EXACT S* = 113!
    assets = [
        _make_asset(10, V15_MARKET_US_EQ, 100, _px(1)),
        _make_asset(20, V15_MARKET_US_EQ, 0, _px(1)),
    ]
    bars = [_make_bar(_px(1), _px(1), _px(1), 0), _make_bar(_px(1), _px(1), _px(1), -240)]
    acc = _make_account(-88 * PRICE_TICK_SCALE, V15_MARGIN_PORTFOLIO, 20)
    cfg = _make_cfg(2, V15_MARGIN_PORTFOLIO, 20)
    cfg.ow_lambda_trans_q32 = 0
    cfg.ow_lambda_perm_q32 = 0

    c_res = native_lib.step_world_v3_wave4(cfg, assets, bars, acc)
    p_res = w4.step_world_v3_wave4_py(cfg, assets, bars, acc)
    assert c_res.status == p_res.status == V15_SIM_OK
    assert c_res.trades[1].exec_qty_micro == -113
    assert p_res.trades[1].exec_qty_micro == -113
    assert c_res.state_sha256 == p_res.state_sha256
    assert (
        w4.verify_0femto_double_entry_conservation(
            c_res.next_assets, [_px(1), _px(1)], c_res.next_account
        )
        == 0
    )

    # B01: 5! = 120 permutations -> 0-bit identical SHA-256!
    base_a = [
        _make_asset(501, V15_MARKET_US_EQ, _qty(200), _px(100)),
        _make_asset(102, V15_MARKET_US_EQ, -_qty(50), _px(80)),
        _make_asset(303, V15_MARKET_CRYPTO_24X7, _qty(10), _px(2000)),
        _make_asset(204, V15_MARKET_US_EQ, 0, _px(50)),
        _make_asset(405, V15_MARKET_CN_A, _qty(300), _px(20)),
    ]
    base_b = [
        _make_bar(_px(100), _px(101), _px(103), _qty(500)),
        _make_bar(_px(80), _px(79), _px(77), -_qty(600)),
        _make_bar(_px(2000), _px(2010), _px(1980), _qty(30)),
        _make_bar(_px(50), _px(51), _px(52), _qty(900)),
        _make_bar(_px(20), _px(20), _px(21), -_qty(100)),
    ]
    base_b[0].commission_ppb = 100_000
    base_b[1].borrow_rate_ppb = 500_000
    base_b[2].funding_rate_ppb = 200_000
    b_acc = _make_account(_usd(40_000), V15_MARGIN_AUTO, 0)
    b_cfg = _make_cfg(5, V15_MARGIN_AUTO, 0)

    golden_sha = w4.step_world_v3_wave4_py(b_cfg, base_a, base_b, b_acc).state_sha256
    for perm in itertools.permutations(range(5)):
        pa = [base_a[i] for i in perm]
        pb = [base_b[i] for i in perm]
        res = native_lib.step_world_v3_wave4(b_cfg, pa, pb, b_acc)
        assert res.status == V15_SIM_OK
        assert res.state_sha256 == golden_sha

    # Duplicate asset_uid must fail closed!
    dup_a = [
        _make_asset(7, V15_MARKET_US_EQ, 0, _px(10)),
        _make_asset(7, V15_MARKET_US_EQ, 0, _px(10)),
    ]
    dup_b = [_make_bar(_px(10), _px(10), _px(10), 0), _make_bar(_px(10), _px(10), _px(10), 0)]
    dup_cfg = _make_cfg(2, V15_MARGIN_REG_T, 2)
    assert (
        native_lib.step_world_v3_wave4(dup_cfg, dup_a, dup_b, b_acc).status
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        w4.step_world_v3_wave4_py(dup_cfg, dup_a, dup_b, b_acc).status == V15_SIM_INVALID_ARGUMENT
    )


# ---------------------------------------------------------------------------
# 5. Lock 4: Full Stage-2 Realism + Multi-Step SoA 0-Bit C++ <-> Python Parity
# ---------------------------------------------------------------------------


def test_lock4_stage2_realism_and_soa_0bit_parity(native_lib: w4.Wave4NativeLib) -> None:
    t_steps = 8
    n_assets = 3
    init_a = [
        _make_asset(10, V15_MARKET_US_EQ, _qty(80), _px(100)),
        _make_asset(20, V15_MARKET_US_EQ, -_qty(50), _px(50)),
        _make_asset(30, V15_MARKET_CRYPTO_24X7, _qty(5), _px(1000)),
    ]
    init_acc = _make_account(_usd(30_000), V15_MARGIN_AUTO, 0)
    cfgs: list[CTypesStepConfigV3] = []
    cfgs_ex: list[w4.CTypesStepConfigV3Ex] = []
    bars_tn: list[CTypesBarInputV3] = []
    bars_ex_tn: list[w4.CTypesBarInputV3Ex] = []

    for t in range(t_steps):
        c = _make_cfg(n_assets, V15_MARGIN_AUTO, 0, step_idx=t)
        cex = w4.CTypesStepConfigV3Ex(
            base=c,
            credit_rate_ppb=36_500_000,
            debit_rate_ppb=73_000_000,
            short_collateral_rate_ppb=18_250_000,
            calendar_days_accrual=3 if t == 4 else 1,
            wave4_flags=(
                w4.W4_FLAG_TEMP_3_2_IMPACT
                | w4.W4_FLAG_SEGREGATED_SHORT_PROCEEDS
                | w4.W4_FLAG_3PIECE_PM_BISECTION
                | w4.W4_FLAG_LOCATE_RECALL_QUEUE
                | w4.W4_FLAG_REALISTIC_FORCED_LIQ
            ),
            stale_haircut_ppb=10_000_000,  # 1% stale haircut
        )
        cfgs.append(c)
        cfgs_ex.append(cex)

        p0 = _px(100 + t * 2)
        p1 = _px(50 - t)
        p2 = _px(1000 + (t % 3 - 1) * 40)

        b0 = _make_bar(p0, p0, p0 + _px(1), _qty(15) if t % 2 == 0 else -_qty(10))
        b0.commission_ppb = 100_000
        b0.max_part_qty_micro = _qty(40)
        b1 = _make_bar(p1, p1, 0 if t == 3 else p1 - _px(1), -_qty(30) if t == 1 else 0)
        b1.borrow_rate_ppb = 300_000
        b1.max_part_qty_micro = _qty(25)
        b2 = _make_bar(p2, p2, p2 - _px(10), _qty(2) if t == 2 else -_qty(1))
        b2.funding_rate_ppb = 150_000 if t % 2 == 0 else -100_000

        b0_ex = w4.CTypesBarInputV3Ex(
            base=b0,
            low_px_i64=p0 - _px(12) if t == 2 else p0 - _px(1),  # Trigger SSR on t=2!
            half_spread_ppb=400_000,
            temp_impact_r_ppb=900_000,
            locate_cap_micro=_qty(100),
            recall_qty_micro=0,
            session_id=t + 1,
            phase_flags=w4.W4_PHASE_AUCTION_OPEN,
        )
        b1_ex = w4.CTypesBarInputV3Ex(
            base=b1,
            low_px_i64=p1 - _px(1),
            half_spread_ppb=600_000,
            temp_impact_r_ppb=1_200_000,
            locate_cap_micro=_qty(15),  # Tight locate cap on t=1!
            recall_qty_micro=_qty(35) if t == 4 else 0,  # Mandatory recall + carryover!
            session_id=t + 1,
            phase_flags=w4.W4_PHASE_CONTINUOUS,
        )
        b2_ex = w4.CTypesBarInputV3Ex(
            base=b2,
            low_px_i64=p2 - _px(20),
            half_spread_ppb=300_000,
            temp_impact_r_ppb=700_000,
            locate_cap_micro=-1,
            recall_qty_micro=0,
            session_id=t + 1,
            phase_flags=w4.W4_PHASE_CONTINUOUS,
        )
        bars_tn.extend([b0, b1, b2])
        bars_ex_tn.extend([b0_ex, b1_ex, b2_ex])

    c_roll = native_lib.rollout_v3_wave4_soa(
        cfgs, bars_tn, init_a, init_acc, step_cfgs_ex=cfgs_ex, bars_ex_tn=bars_ex_tn
    )
    p_roll = w4.rollout_v3_wave4_soa_py(
        cfgs, bars_tn, init_a, init_acc, step_cfgs_ex=cfgs_ex, bars_ex_tn=bars_ex_tn
    )
    assert c_roll.status == p_roll.status == V15_SIM_OK
    assert c_roll.traj_sha256 == p_roll.traj_sha256
    assert c_roll.out_nav_femto == p_roll.out_nav_femto
    assert c_roll.out_cash_femto == p_roll.out_cash_femto
    assert c_roll.out_fees_femto == p_roll.out_fees_femto
    assert c_roll.out_impact_femto == p_roll.out_impact_femto
    assert c_roll.final_w4_ext.temp_impact_femto.to_int() > 0
    assert c_roll.final_w4_ext.spread_cost_femto.to_int() > 0

    # Verify absorbing bankruptcy (once bankrupt, NAV stays 0 forever & orders reject)
    a_ruin = _make_asset(1, V15_MARKET_US_EQ, _qty(1000), _px(100))
    b_crash = _make_bar(_px(100), _px(100), _px(30), 0)
    acc_lev = _make_account(-_usd(50_000), V15_MARGIN_REG_T, 2)
    cfg_r = _make_cfg(1, V15_MARGIN_REG_T, 2, step_idx=0)
    r1_c = native_lib.step_world_v3_wave4(cfg_r, [a_ruin], [b_crash], acc_lev)
    r1_p = w4.step_world_v3_wave4_py(cfg_r, [a_ruin], [b_crash], acc_lev)
    assert r1_c.status == r1_p.status == V15_SIM_OK
    assert r1_c.state_sha256 == r1_p.state_sha256
    assert r1_c.next_account.is_bankrupt == 1
    assert r1_c.next_account.nav_femto.to_int() == 0
    assert r1_c.next_ext.realized_ruin_writeoff_femto.to_int() > 0

    b_next = _make_bar(_px(30), _px(30), _px(50), _qty(100))
    cfg_r2 = _make_cfg(1, V15_MARGIN_REG_T, 2, step_idx=1)
    r2_c = native_lib.step_world_v3_wave4(
        cfg_r2, r1_c.next_assets, [b_next], r1_c.next_account, prev_ext=r1_c.next_ext
    )
    assert r2_c.status == V15_SIM_OK
    assert r2_c.next_account.is_bankrupt == 1
    assert r2_c.next_account.nav_femto.to_int() == 0
    assert r2_c.trades[0].reason == V15_EXEC_BANKRUPT_HALT
    assert r2_c.trades[0].exec_qty_micro == 0


# ---------------------------------------------------------------------------
# 6. `.v15b` Unclipped `terminal_events` (-0.90), Causal Views, EDGE & Seals
# ---------------------------------------------------------------------------


def test_v15b_unclipped_terminal_events_causal_views_edge_and_seals(
    native_lib: w4.Wave4NativeLib,
) -> None:
    # 6A. Hard Pre-Materialization Seals
    with pytest.raises(w4.Wave4SealError, match="MODE_B_SEAL_BREACH"):
        w4.validate_wave4_epoch_days_fail_closed(
            np.array([18000, w4.MODE_B_EPOCH_DAY], dtype=np.int64)
        )
    with pytest.raises(w4.Wave4SealError, match="DISCOVERY_SEAL_BREACH"):
        w4.validate_wave4_epoch_days_fail_closed(
            np.array([18000, w4.MODE_A_DISCOVERY_MAX_DAY + 1], dtype=np.int64)
        )
    with pytest.raises(w4.Wave4SealError, match="RESERVE_2006_2009_BREACH"):
        w4.validate_wave4_epoch_days_fail_closed(np.array([13000, 14000, 15000], dtype=np.int64))
    with pytest.raises(w4.Wave4SealError, match="MASKED_EPOCH_DAYS_FORBIDDEN"):
        w4.validate_wave4_epoch_days_fail_closed(np.ma.array([17000, 19723], mask=[False, True]))
    with pytest.raises(w4.Wave4SealError, match="NON_INTEGER_EPOCH_DAYS_DTYPE"):
        w4.validate_wave4_epoch_days_fail_closed(np.array([17000.0, 17001.0], dtype=np.float64))
    with pytest.raises(w4.Wave4SealError, match="MODE_B_SEAL_BREACH"):
        w4.validate_wave4_epoch_days_fail_closed(np.array([17000, (1 << 63) + 5], dtype=">u8"))

    # 6B. Construct clean Mode-A `.v15b` `cpu_eval_tape` + `-0.90` unclipped `terminal_events`
    t_len = 30
    n_assets = 2
    days = np.arange(17500, 17500 + t_len, dtype=np.int64)
    uids = np.array([101, 202], dtype=np.int64)
    rng = np.random.default_rng(2026)
    base_c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(t_len, n_assets)), axis=0))
    # Inject deterministic bid-ask bounce into asset 0 so EDGE half-spread > floor_ppb
    bounce = np.where((np.arange(t_len) % 2) == 0, 1.008, 0.992)[:, None]
    close_f = base_c * np.hstack([bounce, np.ones((t_len, 1))])
    open_f = base_c.copy()
    high_f = np.maximum(open_f, close_f) * 1.005
    low_f = np.minimum(open_f, close_f) * 0.995
    trad = np.full(
        (t_len, n_assets),
        TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC | TRAD_BIT_SHORTABLE,
        dtype=np.uint16,
    )

    tape = {
        "open_px_fp64": open_f,
        "high_px_fp64": high_f,
        "low_px_fp64": low_f,
        "close_px_fp64": close_f,
        "tradability_bits": trad,
        # Unclipped -0.90 terminal bankruptcy event on session 28 for asset 202!
        "terminal_event_session_idx": np.array([28], dtype=np.int64),
        "terminal_event_asset_id": np.array([202], dtype=np.int64),
        "terminal_event_return_fp64": np.array([-0.90], dtype=np.float64),
    }

    dec_clean, exe_clean = w4.build_wave4_views_from_v15b_slab(days, uids, tape)
    assert len(dec_clean) == t_len - 1
    assert len(exe_clean) == t_len - 1
    assert dec_clean[27].causal_half_spread_ppb[0] > 50_000  # Detected genuine bid-ask bounce!

    # Verify exact -0.90 preservation (ZERO ±0.35 amputation!)
    ex28 = exe_clean[27]  # ExecutionView for session 28 (t=27 -> t+1=28)
    assert ex28.session_idx == 28
    assert ex28.terminal_event_return_fp64[1] == pytest.approx(-0.90, abs=0.0)
    assert (int(ex28.exec_tradability_bits[1]) & TRAD_BIT_DELIST_TERMINAL) != 0
    expected_rec = int(round(0.10 * float(dec_clean[27].close_px_i64[1])))
    assert int(ex28.delist_recovery_px_i64[1]) == expected_rec

    # Feed unclipped -0.90 ExecutionView[28] straight into C++20 simulator -> exact -90% NAV loss!
    a_del = _make_asset(202, V15_MARKET_US_EQ, _qty(100), int(dec_clean[27].close_px_i64[1]))
    b_del = _make_bar(int(dec_clean[27].close_px_i64[1]), 0, 0, 0)
    b_del.bar_tradability_bits = int(ex28.exec_tradability_bits[1])
    b_del.delist_recovery_px_i64 = int(ex28.delist_recovery_px_i64[1])
    acc_del = _make_account(0, V15_MARGIN_CASH, 1)
    cfg_del = _make_cfg(1, V15_MARGIN_CASH, 1)
    res_del = native_lib.step_world_v3_wave4(cfg_del, [a_del], [b_del], acc_del)
    assert res_del.status == V15_SIM_OK
    assert res_del.next_assets[0].delisted_permanently == 1
    assert res_del.next_account.nav_femto.to_int() == _qty(100) * expected_rec

    # 6C. Forward-Perturbation 0-ULP Barrier: corrupt t+1 open/high/low/close/halt by +10^6!
    tape_pert = {k: v.copy() for k, v in tape.items()}
    for k in ("open_px_fp64", "high_px_fp64", "low_px_fp64", "close_px_fp64"):
        tape_pert[k][26:] *= 1_000_000.0
    tape_pert["tradability_bits"][26:] = np.uint16(TRAD_BIT_HALTED)
    dec_pert, _ = w4.build_wave4_views_from_v15b_slab(days, uids, tape_pert)

    # Every DecisionView[0..25] MUST remain 0-ULP bit-identical!
    for t_chk in range(26):
        assert np.array_equal(dec_clean[t_chk].prev_close_px_i64, dec_pert[t_chk].prev_close_px_i64)
        assert np.array_equal(dec_clean[t_chk].close_px_i64, dec_pert[t_chk].close_px_i64)
        assert np.array_equal(
            dec_clean[t_chk].causal_half_spread_ppb, dec_pert[t_chk].causal_half_spread_ppb
        )
        assert np.array_equal(
            dec_clean[t_chk].causal_tradability_bits, dec_pert[t_chk].causal_tradability_bits
        )
    # Even at t=26 itself, EDGE half-spread MUST depend strictly on <= 25 (0-ULP invariant to t=26)!
    assert np.array_equal(dec_clean[26].causal_half_spread_ppb, dec_pert[26].causal_half_spread_ppb)


# ---------------------------------------------------------------------------
# 7. Full Multi-Asset Stage-2 Step Deterministic Hypothesis 0-Bit Parity
# ---------------------------------------------------------------------------


@settings(max_examples=40, derandomize=True, database=None)
@given(
    q0=st.integers(min_value=-200, max_value=200),
    q1=st.integers(min_value=-200, max_value=200),
    d0=st.integers(min_value=-300, max_value=300),
    d1=st.integers(min_value=-300, max_value=300),
    cash_k=st.integers(min_value=5, max_value=500),
    hs0=st.sampled_from([0, 250_000, 1_500_000]),
    r0=st.sampled_from([0, 500_000, 2_000_000]),
    cdays=st.sampled_from([0, 1, 3]),
    margin_mode=st.sampled_from([V15_MARGIN_REG_T, V15_MARGIN_PORTFOLIO, V15_MARGIN_AUTO]),
)
def test_hypothesis_0bit_cpp_py_full_step_and_conservation(
    native_lib: w4.Wave4NativeLib,
    q0: int,
    q1: int,
    d0: int,
    d1: int,
    cash_k: int,
    hs0: int,
    r0: int,
    cdays: int,
    margin_mode: int,
) -> None:
    a0 = _make_asset(10, V15_MARKET_US_EQ, _qty(q0), _px(100))
    a1 = _make_asset(20, V15_MARKET_CRYPTO_24X7, _qty(q1), _px(50))
    b0 = _make_bar(_px(100), _px(102), _px(97), _qty(d0))
    b0.commission_ppb = 100_000
    b0.borrow_rate_ppb = 400_000
    b0.max_part_qty_micro = _qty(150)
    b1 = _make_bar(_px(50), _px(49), _px(52), _qty(d1))
    b1.funding_rate_ppb = 200_000
    b1.max_part_qty_micro = _qty(150)

    b0_ex = w4.CTypesBarInputV3Ex(
        base=b0,
        low_px_i64=_px(96),
        half_spread_ppb=hs0,
        temp_impact_r_ppb=r0,
        locate_cap_micro=-1,
        session_id=1,
    )
    b1_ex = w4.CTypesBarInputV3Ex(
        base=b1,
        low_px_i64=_px(48),
        half_spread_ppb=hs0,
        temp_impact_r_ppb=r0,
        locate_cap_micro=-1,
        session_id=1,
    )

    acc = _make_account(_usd(cash_k * 1_000), margin_mode, 0)
    cfg = _make_cfg(2, margin_mode, 0)
    cfg_ex = w4.CTypesStepConfigV3Ex(
        base=cfg,
        credit_rate_ppb=30_000_000,
        debit_rate_ppb=60_000_000,
        short_collateral_rate_ppb=15_000_000,
        calendar_days_accrual=cdays,
        wave4_flags=(
            w4.W4_FLAG_TEMP_3_2_IMPACT
            | w4.W4_FLAG_SEGREGATED_SHORT_PROCEEDS
            | w4.W4_FLAG_3PIECE_PM_BISECTION
            | w4.W4_FLAG_REALISTIC_FORCED_LIQ
        ),
    )

    c_res = native_lib.step_world_v3_wave4(
        cfg, [a0, a1], [b0, b1], acc, cfg_ex=cfg_ex, bars_ex=[b0_ex, b1_ex]
    )
    p_res = w4.step_world_v3_wave4_py(
        cfg, [a0, a1], [b0, b1], acc, cfg_ex=cfg_ex, bars_ex=[b0_ex, b1_ex]
    )
    assert c_res.status == p_res.status == V15_SIM_OK
    assert c_res.state_sha256 == p_res.state_sha256
    assert (
        w4.verify_0femto_double_entry_conservation(
            c_res.next_assets, [int(b0.close_px_i64), int(b1.close_px_i64)], c_res.next_account
        )
        == 0
    )


# ---------------------------------------------------------------------------
# 8. Hostile Bounds, Segregated Short Proceeds & Seal Bypass Kills
# ---------------------------------------------------------------------------


def test_hostile_bounds_segregated_short_and_seal_bypasses(
    native_lib: w4.Wave4NativeLib,
) -> None:
    acc = _make_account(_usd(10_000), V15_MARGIN_REG_T, 2)
    cfg = _make_cfg(1, V15_MARGIN_REG_T, 2)
    ok_a = _make_asset(1, V15_MARKET_US_EQ, _qty(10), _px(100))
    ok_b = _make_bar(_px(100), _px(100), _px(100), 0)

    # 8A. OOB market_id, I64_MIN, upper tradability bits 0x1000, bad Shumway tier, negative rates
    for bad_mk in (0, 4, 255):
        bad_a = w4.clone_ctype_struct(ok_a)
        bad_a.market_id = bad_mk
        assert (
            native_lib.step_world_v3_wave4(cfg, [bad_a], [ok_b], acc).status
            == V15_SIM_INVALID_ARGUMENT
        )
        assert (
            w4.step_world_v3_wave4_py(cfg, [bad_a], [ok_b], acc).status == V15_SIM_INVALID_ARGUMENT
        )

    bad_qty = w4.clone_ctype_struct(ok_a)
    bad_qty.qty_micro = -(1 << 63)
    assert (
        native_lib.step_world_v3_wave4(cfg, [bad_qty], [ok_b], acc).status
        == V15_SIM_INVALID_ARGUMENT
    )
    assert w4.step_world_v3_wave4_py(cfg, [bad_qty], [ok_b], acc).status == V15_SIM_INVALID_ARGUMENT

    bad_bits = w4.clone_ctype_struct(ok_b)
    bad_bits.bar_tradability_bits = 0x1000
    assert (
        native_lib.step_world_v3_wave4(cfg, [ok_a], [bad_bits], acc).status
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        w4.step_world_v3_wave4_py(cfg, [ok_a], [bad_bits], acc).status == V15_SIM_INVALID_ARGUMENT
    )

    bad_bex = w4.CTypesBarInputV3Ex(base=ok_b, half_spread_ppb=-1, delist_shumway_tier=0)
    assert (
        native_lib.step_world_v3_wave4(cfg, [ok_a], [ok_b], acc, bars_ex=[bad_bex]).status
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        w4.step_world_v3_wave4_py(cfg, [ok_a], [ok_b], acc, bars_ex=[bad_bex]).status
        == V15_SIM_INVALID_ARGUMENT
    )

    bad_tier = w4.CTypesBarInputV3Ex(base=ok_b, delist_shumway_tier=4)
    assert (
        native_lib.step_world_v3_wave4(cfg, [ok_a], [ok_b], acc, bars_ex=[bad_tier]).status
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        w4.step_world_v3_wave4_py(cfg, [ok_a], [ok_b], acc, bars_ex=[bad_tier]).status
        == V15_SIM_INVALID_ARGUMENT
    )

    bad_cfgx = w4.CTypesStepConfigV3Ex(base=cfg, stale_haircut_ppb=PRICE_TICK_SCALE)
    assert (
        native_lib.step_world_v3_wave4(cfg, [ok_a], [ok_b], acc, cfg_ex=bad_cfgx).status
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        w4.step_world_v3_wave4_py(cfg, [ok_a], [ok_b], acc, cfg_ex=bad_cfgx).status
        == V15_SIM_INVALID_ARGUMENT
    )

    # 8B. Segregated short proceeds: blocks cash-mode buys & preserves other assets on cover
    sp_a = [
        _make_asset(1, V15_MARKET_US_EQ, _qty(200), _px(100)),
        _make_asset(2, V15_MARKET_US_EQ, -_qty(100), _px(100)),
        _make_asset(3, V15_MARKET_CN_A, 0, _px(100)),
    ]
    sp_b = [
        _make_bar(_px(100), _px(100), _px(100), 0),
        _make_bar(_px(100), _px(100), _px(100), 0),
        _make_bar(_px(100), _px(100), _px(100), _qty(50)),
    ]
    sp_acc = _make_account(_usd(10_000), V15_MARGIN_AUTO, 0)
    sp_w4 = w4.CTypesAccountWave4Ext(short_proceeds_femto=CTypesI128Wire.from_int(_usd(10_000)))
    sp_cfg = _make_cfg(3, V15_MARGIN_AUTO, 0)
    sp_cfg.ow_lambda_trans_q32 = 0
    sp_cfg.ow_lambda_perm_q32 = 0
    sp_cfgx = w4.CTypesStepConfigV3Ex(
        base=sp_cfg,
        wave4_flags=w4.W4_FLAG_SEGREGATED_SHORT_PROCEEDS | w4.W4_FLAG_3PIECE_PM_BISECTION,
    )
    c_sp = native_lib.step_world_v3_wave4(
        sp_cfg, sp_a, sp_b, sp_acc, cfg_ex=sp_cfgx, prev_w4_ext=sp_w4
    )
    p_sp = w4.step_world_v3_wave4_py(sp_cfg, sp_a, sp_b, sp_acc, cfg_ex=sp_cfgx, prev_w4_ext=sp_w4)
    assert c_sp.status == p_sp.status == V15_SIM_OK
    assert c_sp.state_sha256 == p_sp.state_sha256
    assert c_sp.next_account.is_bankrupt == 0
    assert c_sp.trades[2].exec_qty_micro == 0
    assert c_sp.trades[2].reason == w4.V15_EXEC_INSUFFICIENT_BUYING_POWER

    # Contrast: without segregation flag, same $5k CN cash buy fills cleanly in both C++ & Python!
    sp_cfgx_off = w4.CTypesStepConfigV3Ex(base=sp_cfg, wave4_flags=w4.W4_FLAG_3PIECE_PM_BISECTION)
    c_sp2 = native_lib.step_world_v3_wave4(
        sp_cfg, sp_a, sp_b, sp_acc, cfg_ex=sp_cfgx_off, prev_w4_ext=sp_w4
    )
    p_sp2 = w4.step_world_v3_wave4_py(
        sp_cfg, sp_a, sp_b, sp_acc, cfg_ex=sp_cfgx_off, prev_w4_ext=sp_w4
    )
    assert c_sp2.status == p_sp2.status == V15_SIM_OK
    assert c_sp2.state_sha256 == p_sp2.state_sha256
    assert c_sp2.trades[2].exec_qty_micro == _qty(50)

    # Multi-asset short cover: A=-100 ($10k), B=-100 ($10k) -> cover A -> B's $10k stays locked!
    ma_a = [
        _make_asset(1, V15_MARKET_US_EQ, -_qty(100), _px(100)),
        _make_asset(2, V15_MARKET_US_EQ, -_qty(100), _px(100)),
    ]
    ma_b = [
        _make_bar(_px(100), _px(100), _px(100), _qty(100)),
        _make_bar(_px(100), _px(100), _px(100), 0),
    ]
    ma_acc = _make_account(_usd(30_000), V15_MARGIN_REG_T, 2)
    ma_w4 = w4.CTypesAccountWave4Ext(short_proceeds_femto=CTypesI128Wire.from_int(_usd(20_000)))
    ma_cfg = _make_cfg(2, V15_MARGIN_REG_T, 2)
    ma_cfg.ow_lambda_trans_q32 = 0
    ma_cfg.ow_lambda_perm_q32 = 0
    ma_cfgx = w4.CTypesStepConfigV3Ex(
        base=ma_cfg,
        wave4_flags=w4.W4_FLAG_SEGREGATED_SHORT_PROCEEDS | w4.W4_FLAG_3PIECE_PM_BISECTION,
    )
    c_ma = native_lib.step_world_v3_wave4(
        ma_cfg, ma_a, ma_b, ma_acc, cfg_ex=ma_cfgx, prev_w4_ext=ma_w4
    )
    p_ma = w4.step_world_v3_wave4_py(ma_cfg, ma_a, ma_b, ma_acc, cfg_ex=ma_cfgx, prev_w4_ext=ma_w4)
    assert c_ma.status == p_ma.status == V15_SIM_OK
    assert c_ma.state_sha256 == p_ma.state_sha256
    assert c_ma.next_w4_ext.short_proceeds_femto.to_int() == _usd(10_000)

    # 8C. Seal bypass attempts & NaN/Inf EDGE resilience
    with pytest.raises(w4.Wave4SealError, match="DISCOVERY_SEALS_REQUIRED"):
        w4.validate_wave4_epoch_days_fail_closed(np.array([17000, 17001]), max_allowed_day=19000)
    with pytest.raises(w4.Wave4SealError, match="RESERVE_EXCLUSION_REQUIRED"):
        w4.validate_wave4_epoch_days_fail_closed(np.array([17000, 17001]), forbid_reserve=False)
    with pytest.raises(w4.Wave4SealError, match="NON_INTEGER_EPOCH_DAYS_DTYPE"):
        w4.validate_wave4_epoch_days_fail_closed(np.array([True, False], dtype=np.bool_))
    with pytest.raises(w4.Wave4SealError, match="NON_INTEGER_EPOCH_DAYS_DTYPE"):
        w4.validate_wave4_epoch_days_fail_closed([True, 17000])
    with pytest.raises(w4.Wave4SealError, match="MASKED_EPOCH_DAYS_FORBIDDEN"):
        w4.validate_wave4_epoch_days_fail_closed(np.ma.array([17000, 17001], mask=[False, True]))

    nan_ohlc = np.full((12, 2), np.nan, dtype=np.float64)
    nan_ohlc[2:5, 0] = np.inf
    nan_ohlc[6:8, 1] = -10.0
    edge_nan = w4.estimate_causal_edge_half_spread_ppb(nan_ohlc, nan_ohlc, nan_ohlc, nan_ohlc)
    assert edge_nan.shape == (12, 2)
    assert bool(np.all(edge_nan == 50_000))


# ---------------------------------------------------------------------------
# 9. Round-2 Neon #1024 & Carbon #1029 Unified P0 Kill-Tests (0-Bit C++ <-> Py)
# ---------------------------------------------------------------------------


def test_round2_p0_01_legacy_mode_0_1_delegation_and_stage2_veto(
    native_lib: w4.Wave4NativeLib,
) -> None:
    a = _make_asset(1, V15_MARKET_US_EQ, _qty(100), _px(100))
    b = _make_bar(_px(100), _px(100), _px(100), _qty(500))

    # Both legacy mode=0 (LEGACY_SQRT) & mode=1 (LINEAR_GATHERAL) achieve 0-bit C++ <-> Py parity!
    for legacy_mode in (0, 1):
        acc = _make_account(_usd(1_000_000), V15_MARGIN_REG_T, 2, ow_mode=legacy_mode)
        cfg = _make_cfg(1, V15_MARGIN_REG_T, 2, ow_mode=legacy_mode)
        c_res = native_lib.step_world_v3_wave4(cfg, [a], [b], acc)
        p_res = w4.step_world_v3_wave4_py(cfg, [a], [b], acc)
        assert c_res.status == p_res.status == V15_SIM_OK
        assert c_res.state_sha256 == p_res.state_sha256
        assert c_res.next_assets[0].ow_trans_q32 == p_res.next_assets[0].ow_trans_q32
        assert c_res.next_account.nav_femto.to_int() == p_res.next_account.nav_femto.to_int()

        # Stage-2 inputs paired with non-OW2 mode MUST fail closed in both C++20 and Python!
        cfg_ex = w4.CTypesStepConfigV3Ex(base=cfg)
        assert (
            native_lib.step_world_v3_wave4(cfg, [a], [b], acc, cfg_ex=cfg_ex).status
            == V15_SIM_INVALID_ARGUMENT
        )
        assert (
            w4.step_world_v3_wave4_py(cfg, [a], [b], acc, cfg_ex=cfg_ex).status
            == V15_SIM_INVALID_ARGUMENT
        )


def test_round2_p0_02_06_atomic_sign_crossing_recall_pov_and_phase_c_limits(
    native_lib: w4.Wave4NativeLib,
) -> None:
    acc = _make_account(_usd(500_000), V15_MARGIN_REG_T, 2)
    cfg = _make_cfg(1, V15_MARGIN_REG_T, 2)

    # 9A. Atomic single-commit sign-crossing: +100 -> -100 equals 0 -> -200 (no 25% OW2 discount!)
    a_cross = _make_asset(1, V15_MARKET_US_EQ, _qty(100), _px(100))
    a_flat = _make_asset(1, V15_MARKET_US_EQ, 0, _px(100))
    b_s200 = _make_bar(_px(100), _px(100), _px(100), -_qty(200))
    c_cr = native_lib.step_world_v3_wave4(cfg, [a_cross], [b_s200], acc)
    p_cr = w4.step_world_v3_wave4_py(cfg, [a_cross], [b_s200], acc)
    c_fl = native_lib.step_world_v3_wave4(cfg, [a_flat], [b_s200], acc)
    p_fl = w4.step_world_v3_wave4_py(cfg, [a_flat], [b_s200], acc)
    assert c_cr.status == p_cr.status == c_fl.status == p_fl.status == V15_SIM_OK
    assert c_cr.state_sha256 == p_cr.state_sha256
    assert c_fl.state_sha256 == p_fl.state_sha256
    assert (
        c_cr.next_account.realized_impact_femto.to_int()
        == c_fl.next_account.realized_impact_femto.to_int()
    )
    assert c_cr.next_assets[0].ow_trans_q32 == c_fl.next_assets[0].ow_trans_q32
    assert c_cr.trades[0].exec_px_i64 == c_fl.trades[0].exec_px_i64

    # 9B. Recall + positive cover dedup (no +60 long flip!) + odd-lot recall alignment
    a_rec = _make_asset(2, V15_MARKET_US_EQ, -_qty(100), _px(100))
    a_rec.lot_size_micro = _qty(10)
    b_rec = _make_bar(_px(100), _px(100), _px(100), _qty(100))
    b_recx = w4.CTypesBarInputV3Ex(base=b_rec, recall_qty_micro=_qty(60), session_id=1)
    cfg_recx = w4.CTypesStepConfigV3Ex(
        base=cfg, wave4_flags=w4.W4_FLAG_LOCATE_RECALL_QUEUE | w4.W4_FLAG_3PIECE_PM_BISECTION
    )
    c_r = native_lib.step_world_v3_wave4(
        cfg, [a_rec], [b_rec], acc, cfg_ex=cfg_recx, bars_ex=[b_recx]
    )
    p_r = w4.step_world_v3_wave4_py(cfg, [a_rec], [b_rec], acc, cfg_ex=cfg_recx, bars_ex=[b_recx])
    assert c_r.status == p_r.status == V15_SIM_OK
    assert c_r.state_sha256 == p_r.state_sha256
    assert c_r.next_assets[0].qty_micro == 0
    assert c_r.trades[0].exec_qty_micro == _qty(100)
    assert c_r.next_assets_ex is not None and p_r.next_assets_ex is not None
    # Unconditional session volume tracking even with W4_FLAG_TEMP_3_2_IMPACT == 0!
    assert c_r.next_assets_ex[0].v_used_session_micro == _qty(100)

    # Odd-lot recall (25 shares with lot=10 on -100 short -> fills 20, leaves 5 pending)
    b_odd = _make_bar(_px(100), _px(100), _px(100), 0)
    b_oddx = w4.CTypesBarInputV3Ex(base=b_odd, recall_qty_micro=_qty(25), session_id=1)
    c_od = native_lib.step_world_v3_wave4(
        cfg, [a_rec], [b_odd], acc, cfg_ex=cfg_recx, bars_ex=[b_oddx]
    )
    p_od = w4.step_world_v3_wave4_py(cfg, [a_rec], [b_odd], acc, cfg_ex=cfg_recx, bars_ex=[b_oddx])
    assert c_od.status == p_od.status == V15_SIM_OK
    assert c_od.state_sha256 == p_od.state_sha256
    assert c_od.trades[0].exec_qty_micro == _qty(20)
    assert c_od.next_assets_ex is not None
    assert c_od.next_assets_ex[0].recall_pending_micro == _qty(5)

    # 9C. Combined open + Phase C forced liquidation POV <= 1x + cumulative RNE exec_px
    a_pov = _make_asset(3, V15_MARKET_US_EQ, _qty(1_000), _px(100))
    b_pov = _make_bar(_px(100), _px(100), _px(52), -_qty(250))
    b_pov.max_part_qty_micro = _qty(250)
    acc_pov = _make_account(-_usd(55_000), V15_MARGIN_REG_T, 2)
    c_pv = native_lib.step_world_v3_wave4(cfg, [a_pov], [b_pov], acc_pov)
    p_pv = w4.step_world_v3_wave4_py(cfg, [a_pov], [b_pov], acc_pov)
    assert c_pv.status == p_pv.status == V15_SIM_OK
    assert c_pv.state_sha256 == p_pv.state_sha256
    assert c_pv.trades[0].exec_qty_micro == -_qty(250)

    # Multi-fill open + Phase C cumulative RNE exec_px parity
    b_two = _make_bar(_px(100), _px(100), _px(55), -_qty(100))
    b_two.max_part_qty_micro = _qty(500)
    acc_two = _make_account(-_usd(50_000), V15_MARGIN_REG_T, 2)
    c_two = native_lib.step_world_v3_wave4(cfg, [a_pov], [b_two], acc_two)
    p_two = w4.step_world_v3_wave4_py(cfg, [a_pov], [b_two], acc_two)
    assert c_two.status == p_two.status == V15_SIM_OK
    assert c_two.state_sha256 == p_two.state_sha256
    assert abs(c_two.trades[0].exec_qty_micro) > _qty(100)
    assert abs(c_two.trades[0].exec_qty_micro) <= _qty(500)
    # Cumulative VWAP exec_px lies strictly between close ($55) and open ($100)
    assert _px(55) < c_two.trades[0].exec_px_i64 < _px(100)

    # 9D. Explicit -1 zero-POV sentinel freezes trading; -2 fails closed!
    b_z = _make_bar(_px(100), _px(100), _px(100), _qty(50))
    b_z.max_part_qty_micro = w4.V15_POV_CAP_ZERO_SENTINEL
    c_z = native_lib.step_world_v3_wave4(cfg, [a_flat], [b_z], acc)
    p_z = w4.step_world_v3_wave4_py(cfg, [a_flat], [b_z], acc)
    assert c_z.status == p_z.status == V15_SIM_OK
    assert c_z.state_sha256 == p_z.state_sha256
    assert c_z.trades[0].exec_qty_micro == 0
    b_z.max_part_qty_micro = -2
    assert (
        native_lib.step_world_v3_wave4(cfg, [a_flat], [b_z], acc).status == V15_SIM_INVALID_ARGUMENT
    )
    assert w4.step_world_v3_wave4_py(cfg, [a_flat], [b_z], acc).status == V15_SIM_INVALID_ARGUMENT

    # 9E. Phase C forced liq respects SELL_EXEC == 0 (limit-down locked long NOT illegally sold!)
    a_ld = _make_asset(4, V15_MARKET_US_EQ, _qty(1_000), _px(100))
    b_ld = _make_bar(_px(100), _px(100), _px(58), 0)
    b_ld.bar_tradability_bits = TRAD_BIT_BUY_EXEC  # SELL_EXEC == 0
    acc_ld = _make_account(-_usd(48_000), V15_MARGIN_REG_T, 2)
    c_ld = native_lib.step_world_v3_wave4(cfg, [a_ld], [b_ld], acc_ld)
    p_ld = w4.step_world_v3_wave4_py(cfg, [a_ld], [b_ld], acc_ld)
    assert c_ld.status == p_ld.status == V15_SIM_OK
    assert c_ld.state_sha256 == p_ld.state_sha256
    assert c_ld.next_account.margin_call_active == 1
    assert c_ld.trades[0].exec_qty_micro == 0


def test_round2_p0_03_segregated_short_proceeds_mtm_and_delisting(
    native_lib: w4.Wave4NativeLib,
) -> None:
    cfg1 = _make_cfg(1, V15_MARGIN_REG_T, 2)
    cfg1.ow_lambda_trans_q32 = 0
    cfg1.ow_lambda_perm_q32 = 0
    cfg1x = w4.CTypesStepConfigV3Ex(
        base=cfg1,
        credit_rate_ppb=50_000_000,
        debit_rate_ppb=80_000_000,
        short_collateral_rate_ppb=10_000_000,
        calendar_days_accrual=1,
        wave4_flags=w4.W4_FLAG_SEGREGATED_SHORT_PROCEEDS | w4.W4_FLAG_3PIECE_PM_BISECTION,
    )

    # Terminal short delisting releases short_proceeds_femto -> 0 BEFORE 3-rate financing!
    a_sd = _make_asset(1, V15_MARKET_US_EQ, -_qty(100), _px(100))
    b_sd = _make_bar(_px(100), 0, 0, 0)
    b_sd.bar_tradability_bits = TRAD_BIT_HALTED | TRAD_BIT_DELIST_TERMINAL
    b_sd.delist_recovery_px_i64 = 0
    acc_sd = _make_account(_usd(20_000), V15_MARGIN_REG_T, 2)
    w4_in = w4.CTypesAccountWave4Ext(short_proceeds_femto=CTypesI128Wire.from_int(_usd(10_000)))
    c_sd = native_lib.step_world_v3_wave4(
        cfg1, [a_sd], [b_sd], acc_sd, cfg_ex=cfg1x, prev_w4_ext=w4_in
    )
    p_sd = w4.step_world_v3_wave4_py(cfg1, [a_sd], [b_sd], acc_sd, cfg_ex=cfg1x, prev_w4_ext=w4_in)
    assert c_sd.status == p_sd.status == V15_SIM_OK
    assert c_sd.state_sha256 == p_sd.state_sha256
    assert c_sd.next_w4_ext.short_proceeds_femto.to_int() == 0

    # 2x rally cover on A (-100 @ $200) keeps B's (-100 @ $100) $10,000 collateral locked!
    cfg2 = _make_cfg(2, V15_MARGIN_REG_T, 2)
    cfg2.ow_lambda_trans_q32 = 0
    cfg2.ow_lambda_perm_q32 = 0
    cfg2x = w4.CTypesStepConfigV3Ex(
        base=cfg2,
        wave4_flags=w4.W4_FLAG_SEGREGATED_SHORT_PROCEEDS | w4.W4_FLAG_3PIECE_PM_BISECTION,
    )
    a_2x = [
        _make_asset(1, V15_MARKET_US_EQ, -_qty(100), _px(100)),
        _make_asset(2, V15_MARKET_US_EQ, -_qty(100), _px(100)),
    ]
    b_2x = [
        _make_bar(_px(100), _px(200), _px(200), _qty(100)),
        _make_bar(_px(100), _px(100), _px(100), 0),
    ]
    acc_2x = _make_account(_usd(50_000), V15_MARGIN_REG_T, 2)
    w4_2x = w4.CTypesAccountWave4Ext(short_proceeds_femto=CTypesI128Wire.from_int(_usd(20_000)))
    c_2x = native_lib.step_world_v3_wave4(cfg2, a_2x, b_2x, acc_2x, cfg_ex=cfg2x, prev_w4_ext=w4_2x)
    p_2x = w4.step_world_v3_wave4_py(cfg2, a_2x, b_2x, acc_2x, cfg_ex=cfg2x, prev_w4_ext=w4_2x)
    assert c_2x.status == p_2x.status == V15_SIM_OK
    assert c_2x.state_sha256 == p_2x.state_sha256
    assert c_2x.next_w4_ext.short_proceeds_femto.to_int() == _usd(10_000)

    # 0.5x profitable drop cover frees ALL $10,000 proceeds (0 trapped!)
    b_half = _make_bar(_px(100), _px(50), _px(50), _qty(100))
    c_hf = native_lib.step_world_v3_wave4(
        cfg1, [a_sd], [b_half], acc_sd, cfg_ex=cfg1x, prev_w4_ext=w4_in
    )
    p_hf = w4.step_world_v3_wave4_py(
        cfg1, [a_sd], [b_half], acc_sd, cfg_ex=cfg1x, prev_w4_ext=w4_in
    )
    assert c_hf.status == p_hf.status == V15_SIM_OK
    assert c_hf.state_sha256 == p_hf.state_sha256
    assert c_hf.next_w4_ext.short_proceeds_femto.to_int() == 0

    # Negative prev short_proceeds_femto MUST fail closed!
    w4_neg = w4.CTypesAccountWave4Ext(short_proceeds_femto=CTypesI128Wire.from_int(-_usd(100)))
    assert (
        native_lib.step_world_v3_wave4(
            cfg1, [a_sd], [b_half], acc_sd, cfg_ex=cfg1x, prev_w4_ext=w4_neg
        ).status
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        w4.step_world_v3_wave4_py(
            cfg1, [a_sd], [b_half], acc_sd, cfg_ex=cfg1x, prev_w4_ext=w4_neg
        ).status
        == V15_SIM_INVALID_ARGUMENT
    )


def test_round2_p0_04_ssr_zero_init_pm_impact_cliff_and_uniform_stale_haircut(
    native_lib: w4.Wave4NativeLib,
) -> None:
    cfg1 = _make_cfg(1, V15_MARGIN_REG_T, 2)
    acc = _make_account(_usd(100_000), V15_MARGIN_REG_T, 2)

    # 9F. Zero-initialized V3Ex + session_id=0 MUST NOT trigger phantom SSR!
    a_z = _make_asset(1, V15_MARKET_US_EQ, 0, _px(100))
    ax_z = w4.CTypesAssetStateV3Ex(base=a_z)  # ssr_until_session_id == 0
    b_z = _make_bar(_px(100), _px(100), _px(100), -_qty(10))
    bx_z = w4.CTypesBarInputV3Ex(base=b_z, low_px_i64=_px(99), session_id=0)
    c_z = native_lib.step_world_v3_wave4(
        cfg1, [a_z], [b_z], acc, prev_assets_ex=[ax_z], bars_ex=[bx_z]
    )
    p_z = w4.step_world_v3_wave4_py(cfg1, [a_z], [b_z], acc, prev_assets_ex=[ax_z], bars_ex=[bx_z])
    assert c_z.status == p_z.status == V15_SIM_OK
    assert c_z.state_sha256 == p_z.state_sha256
    assert c_z.trades[0].exec_qty_micro == -_qty(10)

    # NATIVE-P1-1926-02: Valid pre-1970 session_ids (-16071..-1) succeed with 0-bit parity,
    # while pre-1926 (< -16071) and INT64_MIN sentinels fail closed!
    for ok_sid in (-16071, -1):
        bx_pre = w4.CTypesBarInputV3Ex(base=b_z, low_px_i64=_px(99), session_id=ok_sid)
        c_pre = native_lib.step_world_v3_wave4(
            cfg1, [a_z], [b_z], acc, prev_assets_ex=[ax_z], bars_ex=[bx_pre]
        )
        p_pre = w4.step_world_v3_wave4_py(
            cfg1, [a_z], [b_z], acc, prev_assets_ex=[ax_z], bars_ex=[bx_pre]
        )
        assert c_pre.status == p_pre.status == V15_SIM_OK
        assert c_pre.state_sha256 == p_pre.state_sha256
        assert c_pre.trades[0].exec_qty_micro == -_qty(10)
    for bad_sid in (-16072, I64_MIN):
        bx_neg = w4.CTypesBarInputV3Ex(base=b_z, low_px_i64=_px(99), session_id=bad_sid)
        assert (
            native_lib.step_world_v3_wave4(cfg1, [a_z], [b_z], acc, bars_ex=[bx_neg]).status
            == V15_SIM_INVALID_ARGUMENT
        )
        assert (
            w4.step_world_v3_wave4_py(cfg1, [a_z], [b_z], acc, bars_ex=[bx_neg]).status
            == V15_SIM_INVALID_ARGUMENT
        )

    # 9G. Pass 1b PM OW2 impact cliff: q=-100 infeasible, convex ternary+binary recovers >= 60!
    pm_a = [
        _make_asset(10, V15_MARKET_US_EQ, _qty(100), _px(100)),
        _make_asset(20, V15_MARKET_US_EQ, 0, _px(100)),
    ]
    pm_b = [
        _make_bar(_px(100), _px(100), _px(100), 0),
        _make_bar(_px(100), _px(100), _px(100), -_qty(100)),
    ]
    pm_b[1].adv_micro = _qty(200)
    pm_b[1].sigma_q32 = Q32_ONE // 5
    pm_acc = _make_account(-_usd(8_600), V15_MARGIN_PORTFOLIO, 20)
    pm_cfg = _make_cfg(2, V15_MARGIN_PORTFOLIO, 20)
    pm_cfg.ow_lambda_trans_q32 = Q32_ONE // 20
    pm_cfg.ow_lambda_perm_q32 = (Q32_ONE * 4) // 10
    c_pm = native_lib.step_world_v3_wave4(pm_cfg, pm_a, pm_b, pm_acc)
    p_pm = w4.step_world_v3_wave4_py(pm_cfg, pm_a, pm_b, pm_acc)
    assert c_pm.status == p_pm.status == V15_SIM_OK
    assert c_pm.state_sha256 == p_pm.state_sha256
    assert -_qty(100) < c_pm.trades[1].exec_qty_micro <= -_qty(60)
    assert c_pm.next_account.margin_call_active == 0

    # 9H. Uniform stale haircut (Phase A & B2, incl. prev_close fallback, adverse for both L & S)
    sh_a = [
        _make_asset(1, V15_MARKET_US_EQ, _qty(100), 0),  # falls back to prev_close!
        _make_asset(2, V15_MARKET_US_EQ, -_qty(100), 0),  # short falls back to prev_close!
    ]
    sh_b = [
        _make_bar(_px(100), 0, 0, 0),
        _make_bar(_px(100), 0, 0, 0),
    ]
    sh_cfg = _make_cfg(2, V15_MARGIN_REG_T, 2)
    sh_cfgx = w4.CTypesStepConfigV3Ex(base=sh_cfg, stale_haircut_ppb=100_000_000)  # 10%
    sh_acc = _make_account(_usd(20_000), V15_MARGIN_REG_T, 2)
    c_sh = native_lib.step_world_v3_wave4(sh_cfg, sh_a, sh_b, sh_acc, cfg_ex=sh_cfgx)
    p_sh = w4.step_world_v3_wave4_py(sh_cfg, sh_a, sh_b, sh_acc, cfg_ex=sh_cfgx)
    assert c_sh.status == p_sh.status == V15_SIM_OK
    assert c_sh.state_sha256 == p_sh.state_sha256
    # Long marked at $90 ($9k), Short marked at $110 (-$11k) => NAV = $20k + $9k - $11k = $18k!
    assert c_sh.next_account.nav_femto.to_int() == _usd(18_000)


def test_round2_p0_05_sha256_completeness_margin_off_and_soa_transactional(
    native_lib: w4.Wave4NativeLib,
) -> None:
    a0 = _make_asset(1, V15_MARKET_CN_A, _qty(100), _px(100))
    ax0 = w4.CTypesAssetStateV3Ex(
        base=a0,
        last_market_mark_px_i64=_px(100),
        v_used_session_micro=_qty(10),
        recall_pending_micro=_qty(2),
        ssr_until_session_id=5,
    )
    acc0 = _make_account(_usd(10_000), V15_MARGIN_REG_T, 2)
    tr0 = w4.CTypesTradeOutputV3()

    base_c = native_lib.sha256_state_digest([a0], acc0, None, [tr0], None, [ax0])
    base_p = w4.wave4_sha256_state_digest_py([a0], acc0, None, [tr0], None, [ax0])
    assert base_c == base_p

    # Perturbing EVERY previously unhashed field MUST change SHA-256 identically in C++ & Python!
    for field_target, attr, val in (
        ("a", "locked_buy_qty_micro", 1),
        ("a", "sellable_start_micro", _qty(50)),
        ("ax", "last_market_mark_px_i64", _px(101)),
        ("ax", "v_used_session_micro", _qty(11)),
        ("ax", "recall_pending_micro", _qty(3)),
        ("ax", "ssr_until_session_id", 6),
    ):
        a_m = w4.clone_ctype_struct(a0)
        ax_m = w4.clone_ctype_struct(ax0)
        if field_target == "a":
            setattr(a_m, attr, val)
        else:
            setattr(ax_m, attr, val)
        dc = native_lib.sha256_state_digest([a_m], acc0, None, [tr0], None, [ax_m])
        dp = w4.wave4_sha256_state_digest_py([a_m], acc0, None, [tr0], None, [ax_m])
        assert dc == dp
        assert dc != base_c

    # enforce_margin_and_bankruptcy == 0 survives negative cash cleanly
    off_cfg = _make_cfg(1, V15_MARGIN_REG_T, 2)
    off_cfg.enforce_margin_and_bankruptcy = 0
    neg_acc = _make_account(-_usd(100), V15_MARGIN_REG_T, 2)
    a_flat = _make_asset(1, V15_MARKET_US_EQ, 0, _px(100))
    b_hold = _make_bar(_px(100), _px(100), _px(100), 0)
    c_off = native_lib.step_world_v3_wave4(off_cfg, [a_flat], [b_hold], neg_acc)
    p_off = w4.step_world_v3_wave4_py(off_cfg, [a_flat], [b_hold], neg_acc)
    assert c_off.status == p_off.status == V15_SIM_OK
    assert c_off.state_sha256 == p_off.state_sha256
    assert c_off.next_account.is_bankrupt == 0
    assert c_off.next_account.cash_femto.to_int() == -_usd(100)

    # Invalid prev_account.margin_mode == 99 fails closed
    bad_acc = w4.clone_ctype_struct(acc0)
    bad_acc.margin_mode = 99
    cfg1 = _make_cfg(1, V15_MARGIN_REG_T, 2)
    assert (
        native_lib.step_world_v3_wave4(cfg1, [a_flat], [b_hold], bad_acc).status
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        w4.step_world_v3_wave4_py(cfg1, [a_flat], [b_hold], bad_acc).status
        == V15_SIM_INVALID_ARGUMENT
    )

    # SoA per-step n_assets mismatch fails closed cleanly (zero OOB read!)
    cfg_ok = _make_cfg(1, V15_MARGIN_REG_T, 2, step_idx=0)
    cfg_bad = _make_cfg(2, V15_MARGIN_REG_T, 2, step_idx=1)  # n_assets=2 != 1!
    c_soa = native_lib.rollout_v3_wave4_soa([cfg_ok, cfg_bad], [b_hold, b_hold], [a_flat], acc0)
    p_soa = w4.rollout_v3_wave4_soa_py([cfg_ok, cfg_bad], [b_hold, b_hold], [a_flat], acc0)
    assert c_soa.status == p_soa.status == V15_SIM_INVALID_ARGUMENT


def test_round2_p0_06_07_v15b_seals_edge_reserve_reset_and_pov_view() -> None:
    # Float64 -> int64 saturation ceiling MUST emit ZERO RuntimeWarning under -W error!
    big_ticks = w4._fp64_px_to_i64_ticks(np.array([1e20, 1e300, 100.0], dtype=np.float64))
    assert big_ticks[0] > 0 and big_ticks[0] <= I64_MAX
    assert big_ticks[2] == _px(100)

    # MIN_VALID_EPOCH_DAY = -16071 (1926-01-01) blocks INT64_MIN & pre-1926, accepts -16071!
    ok_1926 = w4.validate_wave4_epoch_days_fail_closed(np.array([-16071, -16070], dtype=np.int64))
    assert int(ok_1926[0]) == -16071
    with pytest.raises(w4.Wave4SealError, match="PRE_1926_EPOCH_DAY_FORBIDDEN"):
        w4.validate_wave4_epoch_days_fail_closed(np.array([-(1 << 63), 17000], dtype=np.int64))
    with pytest.raises(w4.Wave4SealError, match="PRE_1926_EPOCH_DAY_FORBIDDEN"):
        w4.validate_wave4_epoch_days_fail_closed(np.array([-16072, 17000], dtype=np.int64))

    # Reserve gap (13148 -> 14610) resets EDGE rolling window AND zeros DecisionView.prev_close!
    pre_days = np.arange(13128, 13149, dtype=np.int64)  # 21 pre-2006 days
    post_days = np.arange(14610, 14620, dtype=np.int64)  # 10 post-2009 days
    days = np.concatenate([pre_days, post_days])
    t_len = int(days.size)
    op = np.full((t_len, 2), 100.0, dtype=np.float64)
    # Give pre-2006 wide high/low bid-ask bounce so EDGE >> floor_ppb before the gap
    hi = np.full((t_len, 2), 104.0, dtype=np.float64)
    lo = np.full((t_len, 2), 96.0, dtype=np.float64)
    cl = np.repeat(np.where((np.arange(t_len)[:, None] % 2) == 0, 103.5, 96.5), 2, axis=1).astype(
        np.float64
    )
    # Sub-lot microcap on asset 1 (adv=10 shares, lot=1 share -> 5% = 0.5 < 1 -> -1 freeze!)
    adv = np.tile(np.array([[_qty(1_000), _qty(10)]], dtype=np.int64), (t_len, 1))
    tape = {
        "open_px_fp64": op,
        "high_px_fp64": hi,
        "low_px_fp64": lo,
        "close_px_fp64": cl,
        "adv_micro": adv,
    }
    decs, execs = w4.build_wave4_views_from_v15b_slab(
        days, np.array([10, 20], dtype=np.int64), tape, lot_size_micro=_qty(1)
    )
    gap_idx = int(pre_days.size)  # index of epoch_day == 14610
    assert decs[gap_idx - 1].causal_half_spread_ppb[0] > 50_000
    assert decs[gap_idx].causal_half_spread_ppb[0] == 50_000  # Reset across Reserve gap!
    assert decs[gap_idx + 1].causal_half_spread_ppb[0] == 50_000  # Zero pre-2006 bleed!
    assert int(decs[gap_idx].prev_close_px_i64[0]) == 0  # Zero 2005->2010 prev_close bridge!
    assert int(execs[0].max_part_qty_micro_i64[0]) == _qty(50)  # 5% of 1000 = 50 shares
    assert (
        int(execs[0].max_part_qty_micro_i64[1]) == w4.V15_POV_CAP_ZERO_SENTINEL
    )  # Sub-lot freeze!

    # #1934 strict FP32/FP64 rejects float16 OHLC & float16 terminal returns!
    with pytest.raises(w4.Wave4SimError, match="STRICT_FP32_FP64_VIOLATION"):
        w4.estimate_causal_edge_half_spread_ppb(op.astype(np.float16), hi, lo, cl)

    # Inverted OHLC envelope fails closed!
    bad_hi = hi.copy()
    bad_hi[3, 0] = 95.0  # high < low!
    with pytest.raises(w4.Wave4SimError, match="EDGE_OHLC_ENVELOPE_VIOLATION"):
        w4.estimate_causal_edge_half_spread_ppb(op, bad_hi, lo, cl)

    # Unphysical terminal return < -1.0 fails closed!
    bad_tape_ret = dict(tape)
    bad_tape_ret["terminal_event_session_idx"] = np.array([2], dtype=np.int64)
    bad_tape_ret["terminal_event_asset_id"] = np.array([10], dtype=np.int64)
    bad_tape_ret["terminal_event_return_fp64"] = np.array([-1.5], dtype=np.float64)
    with pytest.raises(w4.Wave4SimError, match="TERMINAL_EVENTS_RETURN_BELOW_MINUS_ONE"):
        w4.build_wave4_views_from_v15b_slab(days, np.array([10, 20], dtype=np.int64), bad_tape_ret)

    # >u8 unsigned overflow & mixed Python bools & shape mismatch fail closed!
    with pytest.raises(w4.Wave4SimError, match="UNSIGNED_INT64_OVERFLOW"):
        w4.build_wave4_views_from_v15b_slab(days, np.array([(1 << 63) + 5, 20], dtype=">u8"), tape)
    with pytest.raises(w4.Wave4SimError, match="NON_INTEGER_ASSET_UIDS_DTYPE"):
        w4.build_wave4_views_from_v15b_slab(days, [True, 20], tape)
    bad_adv_tape = dict(tape)
    bad_adv_tape["adv_micro"] = np.ones((t_len, 1), dtype=np.int64)
    with pytest.raises(w4.Wave4SimError, match="ADV_MICRO_SHAPE_MISMATCH"):
        w4.build_wave4_views_from_v15b_slab(days, np.array([10, 20], dtype=np.int64), bad_adv_tape)


# ---------------------------------------------------------------------------
# 10. Round-3 Neon #1086 Residual P0 Kill-Tests (W4A-R2-NEON-P0-01..03)
# ---------------------------------------------------------------------------


def test_round3_neon_p0_01_02_03_edge_seals_cn_star_min_order_and_soa_carry(
    native_lib: w4.Wave4NativeLib,
) -> None:
    # 10A. W4A-R2-NEON-P0-01: Direct public estimate_causal_edge_half_spread_ppb seals!
    op6 = np.full((6, 1), 100.0, dtype=np.float64)
    hi6 = np.full((6, 1), 101.0, dtype=np.float64)
    lo6 = np.full((6, 1), 99.0, dtype=np.float64)
    cl6 = np.full((6, 1), 100.5, dtype=np.float64)
    for bad_days, pattern in (
        (np.arange(19723, 19729, dtype=np.int64), "MODE_B_SEAL_BREACH"),
        (np.arange(14000, 14006, dtype=np.int64), "RESERVE_2006_2009_BREACH"),
        (np.arange(-20000, -19994, dtype=np.int64), "PRE_1926_EPOCH_DAY_FORBIDDEN"),
        (np.arange(18628, 18634, dtype=np.int64), "DISCOVERY_SEAL_BREACH"),
    ):
        with pytest.raises(w4.Wave4SealError, match=pattern):
            w4.estimate_causal_edge_half_spread_ppb(op6, hi6, lo6, cl6, epoch_days=bad_days)
    # Even empty N=0 array MUST still fail closed on Mode-B epoch_days!
    empty6 = np.empty((6, 0), dtype=np.float64)
    with pytest.raises(w4.Wave4SealError, match="MODE_B_SEAL_BREACH"):
        w4.estimate_causal_edge_half_spread_ppb(
            empty6, empty6, empty6, empty6, epoch_days=np.arange(19723, 19729, dtype=np.int64)
        )

    # 10B. W4A-R2-NEON-P0-02: CN STAR min_order=200 enforced under POV, Pass 2 bisection & top-up!
    star = _make_asset(77, V15_MARKET_CN_A, 0, _px(100))
    star.lot_size_micro = _qty(1)
    star.min_order_micro = _qty(200)
    cn_cfg = _make_cfg(1, V15_MARGIN_CASH, 1)
    cn_cfg.ow_lambda_trans_q32 = 0
    cn_cfg.ow_lambda_perm_q32 = 0

    # (i) POV cap 150 < 200 min_order => 0 executed in both C++ & Python
    b_pov150 = _make_bar(_px(100), _px(100), _px(100), _qty(500))
    b_pov150.max_part_qty_micro = _qty(150)
    acc_100k = _make_account(_usd(100_000), V15_MARGIN_CASH, 1)
    c_p1 = native_lib.step_world_v3_wave4(cn_cfg, [star], [b_pov150], acc_100k)
    p_p1 = w4.step_world_v3_wave4_py(cn_cfg, [star], [b_pov150], acc_100k)
    assert c_p1.status == p_p1.status == V15_SIM_OK
    assert c_p1.state_sha256 == p_p1.state_sha256
    assert c_p1.trades[0].exec_qty_micro == 0
    assert c_p1.trades[0].reason == w4.V15_EXEC_LOT_OR_MIN_REJECT

    # (ii) Pass 2 bisection with cash=$15,000 (affords 150 < 200) => 0 executed!
    b_buy500 = _make_bar(_px(100), _px(100), _px(100), _qty(500))
    acc_15k = _make_account(_usd(15_000), V15_MARGIN_CASH, 1)
    c_p2 = native_lib.step_world_v3_wave4(cn_cfg, [star], [b_buy500], acc_15k)
    p_p2 = w4.step_world_v3_wave4_py(cn_cfg, [star], [b_buy500], acc_15k)
    assert c_p2.status == p_p2.status == V15_SIM_OK
    assert c_p2.state_sha256 == p_p2.state_sha256
    assert c_p2.trades[0].exec_qty_micro == 0

    # (iii) Pass 2 remainder top-up with cash=$150 (affords 1 < 200) => 0 executed!
    acc_150 = _make_account(_usd(150), V15_MARGIN_CASH, 1)
    c_p3 = native_lib.step_world_v3_wave4(cn_cfg, [star], [b_buy500], acc_150)
    p_p3 = w4.step_world_v3_wave4_py(cn_cfg, [star], [b_buy500], acc_150)
    assert c_p3.status == p_p3.status == V15_SIM_OK
    assert c_p3.state_sha256 == p_p3.state_sha256
    assert c_p3.trades[0].exec_qty_micro == 0

    # (iv) Cash=$25,000 (affords 250 >= 200) cleanly executes 250 shares!
    acc_25k = _make_account(_usd(25_000), V15_MARGIN_CASH, 1)
    c_ok = native_lib.step_world_v3_wave4(cn_cfg, [star], [b_buy500], acc_25k)
    p_ok = w4.step_world_v3_wave4_py(cn_cfg, [star], [b_buy500], acc_25k)
    assert c_ok.status == p_ok.status == V15_SIM_OK
    assert c_ok.state_sha256 == p_ok.state_sha256
    assert c_ok.trades[0].exec_qty_micro == _qty(250)

    # 10C. W4A-R2-NEON-P0-03: Stage-1 OW2 SoA rollout carries v_used_session_micro across t >= 1!
    s_a = _make_asset(1, V15_MARKET_US_EQ, 0, _px(100))
    s_acc = _make_account(_usd(100_000), V15_MARGIN_REG_T, 2)
    s_cfgs = [
        _make_cfg(1, V15_MARGIN_REG_T, 2, step_idx=0),
        _make_cfg(1, V15_MARGIN_REG_T, 2, step_idx=1),
    ]
    b0 = _make_bar(_px(100), _px(100), _px(100), _qty(10))
    b1 = _make_bar(_px(100), _px(100), _px(100), _qty(20))
    b1.new_session_day = 0  # Same trading session!
    c_soa = native_lib.rollout_v3_wave4_soa(s_cfgs, [b0, b1], [s_a], s_acc)
    p_soa = w4.rollout_v3_wave4_soa_py(s_cfgs, [b0, b1], [s_a], s_acc)
    assert c_soa.status == p_soa.status == V15_SIM_OK
    assert c_soa.traj_sha256 == p_soa.traj_sha256
    assert c_soa.final_assets_ex is not None and p_soa.final_assets_ex is not None
    assert c_soa.final_assets_ex[0].v_used_session_micro == _qty(30)
    assert p_soa.final_assets_ex[0].v_used_session_micro == _qty(30)


# ---------------------------------------------------------------------------
# 11. Round-4 Codex Team #5 Turn-03 All 9 Live-Reproduced Defect Kill-Tests
# ---------------------------------------------------------------------------


def test_round4_codex_team5_turn03_all_9_defects(native_lib: w4.Wave4NativeLib) -> None:
    import ctypes as ct
    import time

    # 11.1 Defect #1: O(N^2) -> O(N) Partial-Buy Top-Up Scaling & 0-Bit C++20 == Python Parity!
    # Verify O(N) fill evaluation count in Python (strictly < 40 * N at N=128 vs 20,736 O(N^2)!)
    # AND live C++20 N=15,000 partial=1 latency strictly < 200 ms (vs 41,664.59 ms!).
    orig_sim = w4._simulate_fill_wave4_py
    fill_calls = 0

    def _counting_sim(*args: object, **kwargs: object) -> object:
        nonlocal fill_calls
        fill_calls += 1
        return orig_sim(*args, **kwargs)  # type: ignore[arg-type]

    n_small = 128
    a_sm = [_make_asset(i + 1, V15_MARKET_US_EQ, 0, _px(100)) for i in range(n_small)]
    for as0 in a_sm:
        as0.lot_size_micro = _qty(1)
    b_sm = [_make_bar(_px(100), _px(100), _px(100), _qty(5)) for _ in range(n_small)]
    cfg_sm = _make_cfg(n_small, V15_MARGIN_CASH, 1)
    acc_sm = _make_account(_usd(27_000), V15_MARGIN_CASH, 1)
    c_sm = native_lib.step_world_v3_wave4(cfg_sm, a_sm, b_sm, acc_sm)
    w4._simulate_fill_wave4_py = _counting_sim  # type: ignore[assignment]
    try:
        p_sm = w4.step_world_v3_wave4_py(cfg_sm, a_sm, b_sm, acc_sm)
    finally:
        w4._simulate_fill_wave4_py = orig_sim
    assert c_sm.status == p_sm.status == V15_SIM_OK
    assert c_sm.state_sha256 == p_sm.state_sha256
    assert fill_calls < 40 * n_small, f"Expected O(N) fills < {40 * n_small}, got {fill_calls}"
    assert any(tr.exec_qty_micro == _qty(3) for tr in c_sm.trades)
    assert any(tr.exec_qty_micro == _qty(2) for tr in c_sm.trades)

    n_big = 15_000
    a_big = (CTypesAssetStateV3 * n_big)(
        *[
            CTypesAssetStateV3(
                asset_uid=i + 1,
                market_id=V15_MARKET_US_EQ,
                qty_micro=0,
                lot_size_micro=_qty(1),
                last_valid_mark_px_i64=_px(100),
                tradability_bits=TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC | TRAD_BIT_SHORTABLE,
            )
            for i in range(n_big)
        ]
    )
    b_big = (CTypesBarInputV3 * n_big)(
        *[_make_bar(_px(100), _px(100), _px(100), _qty(10)) for _ in range(n_big)]
    )
    na_big = (CTypesAssetStateV3 * n_big)()
    tr_big = (w4.CTypesTradeOutputV3 * n_big)()
    nacc_big = CTypesAccountStateV3()
    next_big = w4.CTypesAccountExtV3()
    cfg_big = _make_cfg(n_big, V15_MARGIN_CASH, 1)
    cfg_big.ow_lambda_trans_q32 = 0
    cfg_big.ow_lambda_perm_q32 = 0
    acc_big = _make_account(_usd(n_big * 500), V15_MARGIN_CASH, 1)
    # Warm touch na_big/tr_big pages once, then measure exact C++20 CPU & wall latency!
    st_warm = int(
        native_lib._lib.v15_step_world_v3_wave4(
            ct.byref(cfg_big),
            a_big,
            b_big,
            None,
            ct.byref(acc_big),
            None,
            None,
            na_big,
            ct.byref(nacc_big),
            ct.byref(next_big),
            tr_big,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    )
    assert st_warm == V15_SIM_OK
    t0_cpu = time.process_time()
    t0_wall = time.perf_counter()
    st_big = int(
        native_lib._lib.v15_step_world_v3_wave4(
            ct.byref(cfg_big),
            a_big,
            b_big,
            None,
            ct.byref(acc_big),
            None,
            None,
            na_big,
            ct.byref(nacc_big),
            ct.byref(next_big),
            tr_big,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    )
    cpu_ms = (time.process_time() - t0_cpu) * 1000.0
    wall_ms = (time.perf_counter() - t0_wall) * 1000.0
    assert st_big == V15_SIM_OK
    assert nacc_big.cash_femto.to_int() >= 0
    assert tr_big[0].exec_qty_micro == _qty(5) and tr_big[n_big - 1].exec_qty_micro == _qty(5)
    assert cpu_ms < 200.0, (
        f"N=15,000 native C++20 L109 partial=1 cpu={cpu_ms:.1f}ms wall={wall_ms:.1f}ms"
    )

    # 11.2 Defect #2: Mandatory Recall Preservation Against Same-Bar Sell/Short (0-bit C++ == Py!)
    a_sh = _make_asset(1, V15_MARKET_US_EQ, _qty(-50), _px(100))
    a_sh.lot_size_micro = _qty(1)
    acc_sh = _make_account(_usd(20_000), V15_MARGIN_REG_T, 2)
    acc_sh.nav_femto = CTypesI128Wire.from_int(_usd(15_000))
    cfg_sh = _make_cfg(1, V15_MARGIN_REG_T, 2)
    cex_sh = w4.CTypesStepConfigV3Ex(base=cfg_sh, wave4_flags=28)
    for user_sell in (_qty(-25), _qty(-35)):
        b_sh = _make_bar(_px(100), _px(100), _px(100), user_sell)
        bex_sh = w4.CTypesBarInputV3Ex(
            base=b_sh, session_id=1, recall_qty_micro=_qty(25), locate_cap_micro=-1
        )
        cr = native_lib.step_world_v3_wave4(
            cfg_sh, [a_sh], [b_sh], acc_sh, cfg_ex=cex_sh, bars_ex=[bex_sh]
        )
        pr = w4.step_world_v3_wave4_py(
            cfg_sh, [a_sh], [b_sh], acc_sh, cfg_ex=cex_sh, bars_ex=[bex_sh]
        )
        assert cr.status == pr.status == V15_SIM_OK
        assert cr.state_sha256 == pr.state_sha256
        assert cr.trades[0].exec_qty_micro == _qty(25)
        assert cr.next_assets[0].qty_micro == _qty(-25)
        assert cr.next_assets_ex is not None and cr.next_assets_ex[0].recall_pending_micro == 0
        assert cr.trades[0].reason == w4.V15_EXEC_MARGIN_LIQUIDATION

    # 11.3 Defect #3: Cumulative Same-Session Daily POV Cap (40 + 40 under cap=50 => 40 + 10 = 50!)
    a_pov = _make_asset(1, V15_MARKET_US_EQ, 0, _px(100))
    acc_pov = _make_account(_usd(100_000), V15_MARGIN_REG_T, 2)
    c_p0 = _make_cfg(1, V15_MARGIN_REG_T, 2, step_idx=0)
    b_p0 = _make_bar(_px(100), _px(100), _px(100), _qty(40))
    b_p0.max_part_qty_micro = _qty(50)
    bx_p0 = w4.CTypesBarInputV3Ex(base=b_p0, session_id=17)
    r0_c = native_lib.step_world_v3_wave4(c_p0, [a_pov], [b_p0], acc_pov, bars_ex=[bx_p0])
    r0_p = w4.step_world_v3_wave4_py(c_p0, [a_pov], [b_p0], acc_pov, bars_ex=[bx_p0])
    assert r0_c.status == r0_p.status == V15_SIM_OK
    assert r0_c.state_sha256 == r0_p.state_sha256
    assert r0_c.trades[0].exec_qty_micro == _qty(40)

    c_p1 = _make_cfg(1, V15_MARGIN_REG_T, 2, step_idx=1)
    b_p1 = _make_bar(_px(100), _px(100), _px(100), _qty(40))
    b_p1.max_part_qty_micro = _qty(50)
    b_p1.new_session_day = 0  # Same trading session!
    bx_p1 = w4.CTypesBarInputV3Ex(base=b_p1, session_id=17)
    r1_c = native_lib.step_world_v3_wave4(
        c_p1,
        r0_c.next_assets,
        [b_p1],
        r0_c.next_account,
        prev_ext=r0_c.next_ext,
        prev_assets_ex=r0_c.next_assets_ex,
        bars_ex=[bx_p1],
        prev_w4_ext=r0_c.next_w4_ext,
    )
    r1_p = w4.step_world_v3_wave4_py(
        c_p1,
        r0_p.next_assets,
        [b_p1],
        r0_p.next_account,
        prev_ext=r0_p.next_ext,
        prev_assets_ex=r0_p.next_assets_ex,
        bars_ex=[bx_p1],
        prev_w4_ext=r0_p.next_w4_ext,
    )
    assert r1_c.status == r1_p.status == V15_SIM_OK
    assert r1_c.state_sha256 == r1_p.state_sha256
    assert r1_c.trades[0].exec_qty_micro == _qty(10)
    assert r1_c.trades[0].reason == w4.V15_EXEC_PARTIAL_CAP
    assert r1_c.next_assets_ex is not None and r1_c.next_assets_ex[0].v_used_session_micro == _qty(
        50
    )

    # 11.4 Defect #4: Complete Canonical SHA-256 Digest — ZERO omitted fields across all 6 structs!
    a_dig = _make_asset(1, V15_MARKET_US_EQ, _qty(10), _px(100))
    acc_dig = _make_account(_usd(10_000), V15_MARGIN_REG_T, 1)
    ext_dig = w4.CTypesAccountExtV3()
    tr_dig = w4.CTypesTradeOutputV3()
    w4_dig = w4.CTypesAccountWave4Ext()
    ax_dig = w4.CTypesAssetStateV3Ex(base=a_dig, last_market_mark_px_i64=_px(100))
    base_objs = [a_dig, acc_dig, ext_dig, tr_dig, w4_dig, ax_dig]

    def _dig(objs: list[ct.Structure]) -> bytes:
        aa, ac, ex, tr, ww, xx = objs
        d_c = native_lib.sha256_state_digest([aa], ac, ex, [tr], ww, [xx])  # type: ignore[list-item,arg-type]
        d_p = w4.wave4_sha256_state_digest_py([aa], ac, ex, [tr], ww, [xx])  # type: ignore[list-item,arg-type]
        assert d_c == d_p
        return d_c

    d_gold = _dig(base_objs)
    for j, st_obj in enumerate(base_objs):
        for fld, _ in st_obj._fields_:
            if fld in ("base", "reserved"):
                continue
            mut = [w4.clone_ctype_struct(o) for o in base_objs]
            off = getattr(type(mut[j]), fld).offset
            byte_ptr = ct.c_ubyte.from_address(ct.addressof(mut[j]) + off)
            byte_ptr.value ^= 1
            assert _dig(mut) != d_gold, f"SHA-256 collision on {type(st_obj).__name__}.{fld}"

    # 11.5 Defect #5: EDGE Pre-Materialization Causal Seal + np.True_ + Reserve max_allowed_day!
    with pytest.raises(w4.Wave4SealError, match="boolean element forbidden"):
        w4.validate_wave4_epoch_days_fail_closed([np.True_, 17000])  # type: ignore[list-item]

    class _TrapPanel:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.calls = 0

        def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
            self.calls += 1
            return self._arr if dtype is None else self._arr.astype(dtype)

    base_mat = np.full((1, 1), 100.0, dtype=np.float64)
    for bad_days, kw in (
        ([13149], {}),
        ([18628], {}),
        ([19723], {}),
        ([17000], {"forbid_reserve": False}),
        ([17000], {"max_allowed_day": 19723}),
        ([17000], {"max_allowed_day": 13149}),
        ([17000], {"max_allowed_day": 14609}),
        (None, {"forbid_reserve": False}),
        (None, {"max_allowed_day": 19723}),
        (None, {"max_allowed_day": 13149}),
    ):
        traps = [_TrapPanel(base_mat) for _ in range(4)]
        with pytest.raises(w4.Wave4SealError):
            w4.estimate_causal_edge_half_spread_ppb(
                traps[0],  # type: ignore[arg-type]
                traps[1],  # type: ignore[arg-type]
                traps[2],  # type: ignore[arg-type]
                traps[3],  # type: ignore[arg-type]
                epoch_days=bad_days,
                **kw,  # type: ignore[arg-type]
            )
        assert sum(tp.calls for tp in traps) == 0, f"Materialized OHLC on bad seal {bad_days} {kw}"

    # 11.6 Defect #6: Non-Unimodal Portfolio-Margin Search (all 3 Astra L111 witnesses!)
    lam_pm = Q32_ONE // 4
    nsigma_pm = Q32_ONE // 10
    for v1, v2, offset in (
        (1, 1, -2_500_000_015_000_000 + 1),
        (2, 1, -3_750_000_013_000_000 + 1),
        (3, 1, -4_166_666_679_000_000 + 1),
    ):
        cfg_pm = _make_cfg(3, V15_MARGIN_PORTFOLIO, 20)
        cfg_pm.ow_lambda_trans_q32 = lam_pm
        cfg_pm.ow_lambda_perm_q32 = 0
        assets_pm = [
            _make_asset(1, V15_MARKET_US_EQ, _qty(100), _px(100)),
            _make_asset(2, V15_MARKET_US_EQ, 0, _px(100)),
            _make_asset(3, V15_MARKET_US_EQ, 0, _px(100)),
        ]
        for as0 in assets_pm:
            as0.lot_size_micro = _qty(1)
        bars_pm = [
            _make_bar(_px(100), _px(100), _px(100), 0),
            _make_bar(_px(100), _px(100), _px(100), _qty(-2)),
            _make_bar(_px(100), _px(100), _px(100), _qty(-5)),
        ]
        for v_adv, b_pm in zip((1000, v1, v2), bars_pm, strict=True):
            b_pm.adv_micro = _qty(v_adv)
            b_pm.sigma_q32 = nsigma_pm
        bars_pm[0].bar_tradability_bits = TRAD_BIT_BUY_EXEC
        acc_pm = _make_account(0, V15_MARGIN_PORTFOLIO, 20)
        acc_pm.cash_femto = CTypesI128Wire.from_int(_usd(-8_500) + offset)
        acc_pm.nav_femto = CTypesI128Wire.from_int(_usd(1_500) + offset)
        cp_pm = native_lib.step_world_v3_wave4(cfg_pm, assets_pm, bars_pm, acc_pm)
        pp_pm = w4.step_world_v3_wave4_py(cfg_pm, assets_pm, bars_pm, acc_pm)
        assert cp_pm.status == pp_pm.status == V15_SIM_OK
        assert cp_pm.state_sha256 == pp_pm.state_sha256
        assert cp_pm.next_account.margin_call_active == 0

    # 11.7 Defect #7 (4 C++20 <-> Python overflow/bounds/rollback parity cases)
    # (a) decision_ts_ns == INT64_MIN + 1 -> status=1 identically in C++ & Py
    a_ts = _make_asset(1, V15_MARKET_US_EQ, 0, _px(100))
    b_ts = _make_bar(_px(100), _px(100), _px(100), _qty(1))
    acc_ts = _make_account(_usd(10_000), V15_MARGIN_REG_T, 2)
    cfg_ts = _make_cfg(1, V15_MARGIN_REG_T, 2)
    cfg_ts.decision_ts_ns = w4.I64_MIN + 1
    assert (
        native_lib.step_world_v3_wave4(cfg_ts, [a_ts], [b_ts], acc_ts).status
        == w4.step_world_v3_wave4_py(cfg_ts, [a_ts], [b_ts], acc_ts).status
        == V15_SIM_INVALID_ARGUMENT
    )

    # (b) recall_pending = INT64_MAX + recall_qty = 1 -> status=2 identically (no int64 wrap!)
    a_rc = _make_asset(1, V15_MARKET_US_EQ, _qty(-1), _px(100))
    b_rc = _make_bar(_px(100), _px(100), _px(100), 0)
    acc_rc = _make_account(_usd(10_000), V15_MARGIN_REG_T, 2)
    cfg_rc = _make_cfg(1, V15_MARGIN_REG_T, 2)
    ax_rc = w4.CTypesAssetStateV3Ex(
        base=a_rc, last_market_mark_px_i64=_px(100), recall_pending_micro=I64_MAX
    )
    bx_rc = w4.CTypesBarInputV3Ex(base=b_rc, recall_qty_micro=1, locate_cap_micro=-1, session_id=1)
    cx_rc = w4.CTypesStepConfigV3Ex(base=cfg_rc, wave4_flags=28)
    assert (
        native_lib.step_world_v3_wave4(
            cfg_rc, [a_rc], [b_rc], acc_rc, cfg_ex=cx_rc, prev_assets_ex=[ax_rc], bars_ex=[bx_rc]
        ).status
        == w4.step_world_v3_wave4_py(
            cfg_rc, [a_rc], [b_rc], acc_rc, cfg_ex=cx_rc, prev_assets_ex=[ax_rc], bars_ex=[bx_rc]
        ).status
        == w4.V15_SIM_ARITH_OVERFLOW
    )

    # (c) Near-I128_MAX cash intermediate overflow parity (both enforce=1 and enforce=0!)
    for enforce_flag in (1, 0):
        a_ov = _make_asset(1, V15_MARKET_US_EQ, 0, _px(100))
        b_ov = _make_bar(_px(100), _px(100), _px(100), -1)
        b_ov.commission_ppb = 1
        cfg_ov = _make_cfg(1, V15_MARGIN_REG_T, 2)
        cfg_ov.ow_lambda_trans_q32 = 0
        cfg_ov.ow_lambda_perm_q32 = 0
        cfg_ov.enforce_margin_and_bankruptcy = enforce_flag
        acc_ov = _make_account(0, V15_MARGIN_REG_T, 2)
        near_max = (1 << 127) - _px(100)
        acc_ov.cash_femto = CTypesI128Wire.from_int(near_max)
        acc_ov.nav_femto = CTypesI128Wire.from_int(near_max)
        c_ov = native_lib.step_world_v3_wave4(cfg_ov, [a_ov], [b_ov], acc_ov)
        p_ov = w4.step_world_v3_wave4_py(cfg_ov, [a_ov], [b_ov], acc_ov)
        assert c_ov.status == p_ov.status
        assert c_ov.state_sha256 == p_ov.state_sha256
        assert c_ov.trades[0].exec_qty_micro == p_ov.trades[0].exec_qty_micro
        assert c_ov.trades[0].reason == p_ov.trades[0].reason

    # (d) ow2_step_bar_standalone error-path rollback (jt stays 10, never leaks decayed 5!)
    for bad_args in (
        (3, 10, 100, 0, 1, 1, 1, 1, Q32_ONE // 2, 1, 200),
        (3, 10, 100, 1, 1, 1, 1, 1, Q32_ONE // 2, 101, 200),
        (3, 10, 100, 1, 1, 1, 1, w4.I64_MIN, Q32_ONE // 2, 1, 200),
        (3, 10, 100, 1, 1, 1, 1, 1, Q32_ONE + 1, 1, 200),
    ):
        c_ow = native_lib.ow2_step_bar_standalone(*bad_args)
        p_ow = w4.ow2_step_bar_standalone_py(*bad_args)
        assert c_ow == p_ow == (V15_SIM_INVALID_ARGUMENT, 3, 10, 0, 0)

    # 11.8 Defect #8: Transactional Rollout Failure Parity (empty trajectory + pristine state!)
    a_r = _make_asset(1, V15_MARKET_US_EQ, 0, _px(100))
    acc_r = _make_account(_usd(10_000), V15_MARGIN_REG_T, 2)
    c_r0 = _make_cfg(1, V15_MARGIN_REG_T, 2, step_idx=0)
    c_r1 = _make_cfg(1, V15_MARGIN_REG_T, 2, step_idx=1)
    b_r0 = _make_bar(_px(100), _px(100), _px(100), _qty(10))
    b_r1 = _make_bar(_px(100), _px(100), _px(100), _qty(20))
    b_r1.max_part_qty_micro = -2  # Fails on step 1!
    rc_f = native_lib.rollout_v3_wave4_soa([c_r0, c_r1], [b_r0, b_r1], [a_r], acc_r)
    rp_f = w4.rollout_v3_wave4_soa_py([c_r0, c_r1], [b_r0, b_r1], [a_r], acc_r)
    assert rc_f.status == rp_f.status == V15_SIM_INVALID_ARGUMENT
    assert rc_f.out_nav_femto == rp_f.out_nav_femto == []
    assert rc_f.out_cash_femto == rp_f.out_cash_femto == []
    assert rc_f.out_fees_femto == rp_f.out_fees_femto == []
    assert rc_f.out_impact_femto == rp_f.out_impact_femto == []
    assert rc_f.traj_sha256 == rp_f.traj_sha256 == b""
    assert rc_f.final_assets[0].qty_micro == rp_f.final_assets[0].qty_micro == 0

    # 11.9 Defect #9: Zero-ADV Freeze Sentinel (-1) & Extreme half_spread_ppb >= 1e9 Veto!
    pov_zero = w4._compute_pov_cap_5pct_row(np.array([0, -100, 1000], dtype=np.int64), 1000)
    assert int(pov_zero[0]) == w4.V15_POV_CAP_ZERO_SENTINEL == -1
    assert int(pov_zero[1]) == w4.V15_POV_CAP_ZERO_SENTINEL == -1
    assert int(pov_zero[2]) == w4.V15_POV_CAP_ZERO_SENTINEL == -1

    a_sp = _make_asset(1, V15_MARKET_US_EQ, _qty(5), _px(100))
    b_sp = _make_bar(_px(100), _px(100), _px(100), _qty(-5))
    b_sp_zero = _make_bar(_px(100), _px(100), _px(100), 0)
    acc_sp = _make_account(_usd(10_000), V15_MARGIN_REG_T, 2)
    cfg_sp = _make_cfg(1, V15_MARGIN_REG_T, 2)
    for bad_hs in (PRICE_TICK_SCALE, 2 * PRICE_TICK_SCALE):
        for b_use in (b_sp, b_sp_zero):
            bx_sp = w4.CTypesBarInputV3Ex(base=b_use, half_spread_ppb=bad_hs)
            assert (
                native_lib.step_world_v3_wave4(
                    cfg_sp, [a_sp], [b_use], acc_sp, bars_ex=[bx_sp]
                ).status
                == w4.step_world_v3_wave4_py(
                    cfg_sp, [a_sp], [b_use], acc_sp, bars_ex=[bx_sp]
                ).status
                == V15_SIM_INVALID_ARGUMENT
            )

    # 11.10 [W4A-R4-NEON-P0-01]: Nested MaskedArray, memoryview, float16 leaf & deep nesting seals!
    from collections import deque

    for bad_ed in (
        (np.ma.array(17000, mask=False), 17001),
        [np.ma.array(17000, mask=True), 17001],
        deque([np.ma.array(17000, mask=False), 17001]),
        np.array([np.ma.array(17000, mask=False)], dtype=object),
        memoryview(np.ma.array([17000, 17001], mask=[True, False])),
    ):
        with pytest.raises(w4.Wave4SealError, match="MASKED_EPOCH_DAYS_FORBIDDEN"):
            w4.validate_wave4_epoch_days_fail_closed(bad_ed)  # type: ignore[arg-type]

    nested_ma_panel = [np.ma.array([100.0, 101.0], mask=[True, False]), [102.0, 103.0]]
    clean_2x2 = np.array([[100.0, 101.0], [102.0, 103.0]], dtype=np.float64)
    with pytest.raises(w4.Wave4SealError, match="MASKED_FLOAT_FORBIDDEN"):
        w4.estimate_causal_edge_half_spread_ppb(
            nested_ma_panel,  # type: ignore[arg-type]
            clean_2x2,
            clean_2x2,
            clean_2x2,
            epoch_days=np.array([17000, 17001], dtype=np.int64),
        )
    with pytest.raises(w4.Wave4SealError, match="MASKED_FLOAT_FORBIDDEN"):
        w4._validate_strict_fp32_fp64_array(
            memoryview(np.ma.array([100.0, 101.0], mask=[True, False])), "open_px"
        )
    with pytest.raises(w4.Wave4SimError, match="float16 element forbidden"):
        w4._validate_strict_fp32_fp64_array([np.float16(100.0), 101.0], "open_px")

    # Nested MaskedArray inside cpu_eval_tape blocked pre-materialization!
    with pytest.raises(w4.Wave4SealError, match="MASKED_CPU_EVAL_TAPE_FORBIDDEN"):
        w4.build_wave4_views_from_v15b_slab(
            np.array([17000, 17001], dtype=np.int64),
            np.array([1, 2], dtype=np.int64),
            {
                "open_px_fp64": nested_ma_panel,  # type: ignore[dict-item]
                "high_px_fp64": clean_2x2,
                "low_px_fp64": clean_2x2,
                "close_px_fp64": clean_2x2,
            },
        )

    # Nesting depth > 8 fails closed cleanly (zero silent depth bailout!)
    deep: object = np.ma.array(17000, mask=True)
    for _ in range(10):
        deep = [deep]
    with pytest.raises(w4.Wave4SealError, match="nesting exceeds"):
        w4.validate_wave4_epoch_days_fail_closed(deep)  # type: ignore[arg-type]


def test_native_ubsan_1926_day0_clock_sentinel_parity(native_lib: w4.Wave4NativeLib) -> None:
    """0-bit C++20==Python regressions for NATIVE-P1-1926-01/02, DAY0-03, CLOCK-04, SENTINEL-05."""
    # 1. NATIVE-P1-DAY0-03 + NATIVE-P1-1926-02: Intraday Rule 201 SSR across -16071, -1, 0
    # holds on BOTH morning (new_session_day=1) and afternoon (new_session_day=0) of T+1,
    # and expires cleanly on T+2 with exact 0-bit C++20 == Python SHA-256 parity!
    day_ns = 86_400_000_000_000
    for trig_sid in (-16071, -1, 0):
        a0 = _make_asset(201, V15_MARKET_US_EQ, 0, _px(100))
        ax0 = w4.CTypesAssetStateV3Ex(base=a0)  # zero-init: ssr_until_session_id == 0
        acc0 = _make_account(_usd(100_000), V15_MARGIN_REG_T, 2)
        base_ts = trig_sid * day_ns

        def _mk_ts_cfg(step_idx: int, off_ns: int, _base: int = base_ts) -> CTypesStepConfigV3:
            c = _make_cfg(1, V15_MARGIN_REG_T, 2, step_idx=step_idx)
            c.decision_ts_ns = _base + off_ns
            c.open_ts_ns = c.decision_ts_ns + 1_000_000_000
            c.close_ts_ns = c.open_ts_ns + 3_600_000_000_000
            return c

        # Day T: intraday low=89 <= 0.9*100 -> triggers SSR through T+1
        c0 = _mk_ts_cfg(0, 0)
        b0 = _make_bar(_px(100), _px(100), _px(98), 0)
        bx0 = w4.CTypesBarInputV3Ex(base=b0, low_px_i64=_px(89), session_id=trig_sid)
        cr0 = native_lib.step_world_v3_wave4(
            c0, [a0], [b0], acc0, prev_assets_ex=[ax0], bars_ex=[bx0]
        )
        pr0 = w4.step_world_v3_wave4_py(c0, [a0], [b0], acc0, prev_assets_ex=[ax0], bars_ex=[bx0])
        assert cr0.status == pr0.status == V15_SIM_OK
        assert cr0.state_sha256 == pr0.state_sha256
        assert cr0.next_assets[0].ssr_countdown == 1
        assert cr0.next_assets_ex is not None
        assert cr0.next_assets_ex[0].ssr_until_session_id == trig_sid + 1

        # Day T+1 morning (new_session_day=1): downtick short BLOCKED, countdown -> 0
        c1 = _mk_ts_cfg(1, day_ns)
        b1 = _make_bar(_px(98), _px(98), _px(98), -_qty(25))
        b1.uptick_flag = 0
        b1.new_session_day = 1
        bx1 = w4.CTypesBarInputV3Ex(base=b1, low_px_i64=_px(97), session_id=trig_sid + 1)
        cr1 = native_lib.step_world_v3_wave4(
            c1,
            cr0.next_assets,
            [b1],
            cr0.next_account,
            prev_ext=cr0.next_ext,
            prev_assets_ex=cr0.next_assets_ex,
            bars_ex=[bx1],
            prev_w4_ext=cr0.next_w4_ext,
        )
        pr1 = w4.step_world_v3_wave4_py(
            c1,
            pr0.next_assets,
            [b1],
            pr0.next_account,
            prev_ext=pr0.next_ext,
            prev_assets_ex=pr0.next_assets_ex,
            bars_ex=[bx1],
            prev_w4_ext=pr0.next_w4_ext,
        )
        assert cr1.status == pr1.status == V15_SIM_OK
        assert cr1.state_sha256 == pr1.state_sha256
        assert cr1.trades[0].exec_qty_micro == 0
        assert cr1.trades[0].reason == V15_EXEC_SSR_BLOCKED
        assert cr1.next_assets[0].ssr_countdown == 0

        # Day T+1 afternoon (new_session_day=0): STILL BLOCKED via ssr_until_session_id!
        c2 = _mk_ts_cfg(2, day_ns + 10_000_000_000_000)
        b2 = _make_bar(_px(98), _px(98), _px(98), -_qty(25))
        b2.uptick_flag = 0
        b2.new_session_day = 0
        bx2 = w4.CTypesBarInputV3Ex(base=b2, low_px_i64=_px(97), session_id=trig_sid + 1)
        cr2 = native_lib.step_world_v3_wave4(
            c2,
            cr1.next_assets,
            [b2],
            cr1.next_account,
            prev_ext=cr1.next_ext,
            prev_assets_ex=cr1.next_assets_ex,
            bars_ex=[bx2],
            prev_w4_ext=cr1.next_w4_ext,
        )
        pr2 = w4.step_world_v3_wave4_py(
            c2,
            pr1.next_assets,
            [b2],
            pr1.next_account,
            prev_ext=pr1.next_ext,
            prev_assets_ex=pr1.next_assets_ex,
            bars_ex=[bx2],
            prev_w4_ext=pr1.next_w4_ext,
        )
        assert cr2.status == pr2.status == V15_SIM_OK
        assert cr2.state_sha256 == pr2.state_sha256
        assert cr2.trades[0].exec_qty_micro == 0
        assert cr2.trades[0].reason == V15_EXEC_SSR_BLOCKED

        # Day T+2 morning: SSR expired -> short executes!
        c3 = _mk_ts_cfg(3, 2 * day_ns)
        b3 = _make_bar(_px(98), _px(98), _px(98), -_qty(25))
        b3.uptick_flag = 0
        b3.new_session_day = 1
        bx3 = w4.CTypesBarInputV3Ex(base=b3, low_px_i64=_px(97), session_id=trig_sid + 2)
        cr3 = native_lib.step_world_v3_wave4(
            c3,
            cr2.next_assets,
            [b3],
            cr2.next_account,
            prev_ext=cr2.next_ext,
            prev_assets_ex=cr2.next_assets_ex,
            bars_ex=[bx3],
            prev_w4_ext=cr2.next_w4_ext,
        )
        pr3 = w4.step_world_v3_wave4_py(
            c3,
            pr2.next_assets,
            [b3],
            pr2.next_account,
            prev_ext=pr2.next_ext,
            prev_assets_ex=pr2.next_assets_ex,
            bars_ex=[bx3],
            prev_w4_ext=pr2.next_w4_ext,
        )
        assert cr3.status == pr3.status == V15_SIM_OK
        assert cr3.state_sha256 == pr3.state_sha256
        assert cr3.trades[0].exec_qty_micro == -_qty(25)

    # 2. NATIVE-P1-CLOCK-04 & NATIVE-P1-SENTINEL-05: Non-advancing 0->0->0 & committed sentinels
    a_clk = _make_asset(404, V15_MARKET_US_EQ, 0, _px(100))
    b_clk = _make_bar(_px(100), _px(100), _px(100), 0)
    acc_clk = _make_account(_usd(10_000), V15_MARGIN_REG_T, 2)
    cfg_z0 = _make_cfg(1, V15_MARGIN_REG_T, 2, step_idx=0)
    cfg_z0.decision_ts_ns = 0
    cfg_z0.open_ts_ns = 0
    cfg_z0.close_ts_ns = 0
    cr_z0 = native_lib.step_world_v3_wave4(cfg_z0, [a_clk], [b_clk], acc_clk)
    pr_z0 = w4.step_world_v3_wave4_py(cfg_z0, [a_clk], [b_clk], acc_clk)
    assert cr_z0.status == pr_z0.status == V15_SIM_OK
    assert cr_z0.state_sha256 == pr_z0.state_sha256

    cfg_z1 = _make_cfg(1, V15_MARGIN_REG_T, 2, step_idx=1)
    cfg_z1.decision_ts_ns = 0
    cfg_z1.open_ts_ns = 0
    cfg_z1.close_ts_ns = 0
    assert (
        native_lib.step_world_v3_wave4(
            cfg_z1, cr_z0.next_assets, [b_clk], cr_z0.next_account
        ).status
        == V15_SIM_INVALID_ARGUMENT
    )
    assert (
        w4.step_world_v3_wave4_py(cfg_z1, pr_z0.next_assets, [b_clk], pr_z0.next_account).status
        == V15_SIM_INVALID_ARGUMENT
    )

    cfg_ok = _make_cfg(1, V15_MARGIN_REG_T, 2, step_idx=1)
    for bad_ts in (I64_MIN, I64_MIN + 1):
        bad_acc = w4.clone_ctype_struct(cr_z0.next_account)
        bad_acc.has_committed_avail_ts = 1
        bad_acc.last_committed_avail_ts_ns = bad_ts
        assert (
            native_lib.step_world_v3_wave4(cfg_ok, cr_z0.next_assets, [b_clk], bad_acc).status
            == V15_SIM_INVALID_ARGUMENT
        )
        assert (
            w4.step_world_v3_wave4_py(cfg_ok, pr_z0.next_assets, [b_clk], bad_acc).status
            == V15_SIM_INVALID_ARGUMENT
        )

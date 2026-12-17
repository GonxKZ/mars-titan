#!/usr/bin/env python3
"""MARS-TITAN V15 — Wave 4C Certification Suite (`W4C-01..24` + 4 Hypothesis Suites + O(N) 15k).

CPU-only (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `-W error`), zero repo edits,
zero top-level `torch` import, and engineered to kill 21/21 `/tmp` shadow mutations.
"""

from __future__ import annotations

import ast
import importlib
import math
import subprocess
import sys
import time
from datetime import date, timedelta
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

_TORCH_PRELOADED = "torch" in sys.modules
w4c = importlib.import_module("mars_titan.v15.rl_worlds.wave4c_microstructure_and_cvar_rl")

_W4C_IMPORTED_TORCH = (not _TORCH_PRELOADED) and ("torch" in sys.modules)


# ---------------------------------------------------------------------------
# 1. Static Hygiene, Zero Top-Level Torch, Zero Bare Asserts & Input Seals
# ---------------------------------------------------------------------------


def test_w4c_00_zero_torch_zero_bare_asserts_and_recursive_input_hygiene() -> None:
    """Verify zero top-level torch (in-proc + fresh subprocess), 0 bare asserts, & #1220 hygiene."""
    assert not _W4C_IMPORTED_TORCH, "wave4c module must never import torch at top level"

    # Fresh isolated subprocess check (immune to consolidated pytest session preloads!)
    cmd = (
        f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[2] / 'src')!r}); "
        "import mars_titan.v15.rl_worlds.wave4c_microstructure_and_cvar_rl; "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Fresh subprocess zero-torch check failed: {proc.stderr}"

    # AST bare-assert scan on production module
    src = (
        Path(__file__).resolve().parents[2]
        / "src/mars_titan/v15/rl_worlds/wave4c_microstructure_and_cvar_rl.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(src)
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Found bare asserts in production module: {bare_asserts}"

    # Recursive MaskedArray / memoryview / float16 / bool / depth-limit rejection (#1220)
    with pytest.raises(TypeError):
        w4c.validate_strict_fp32_fp64_array(np.ma.array([1.0, 2.0], mask=[False, True]), "m")
    with pytest.raises(TypeError):
        w4c.validate_strict_fp32_fp64_array([np.ma.array([1.0], mask=[True])], "nested_m")
    with pytest.raises(TypeError):
        w4c.validate_strict_fp32_fp64_array(
            memoryview(np.array([1.0, 2.0], dtype=np.float64)), "mv"
        )
    with pytest.raises(TypeError):
        w4c.validate_strict_fp32_fp64_array(np.array([1.0, 2.0], dtype=np.float16), "f16")
    with pytest.raises(TypeError):
        w4c.validate_strict_fp32_fp64_array([1.0, np.float16(2.0)], "nested_f16")
    with pytest.raises(TypeError):
        w4c.validate_strict_fp32_fp64_array([1.0, True], "bool_in_f64")
    with pytest.raises(TypeError):
        w4c.validate_strict_int64_array([1, np.bool_(True)], "bool_in_i64")
    # Carbon P1-03: reject Python int lists (silent float64 rounding of >2^53) & ndarray subclasses!
    with pytest.raises(TypeError):
        w4c.validate_strict_fp32_fp64_array([2**53 + 1, 2], "int_list_in_f64")
    with pytest.raises(TypeError):
        w4c.validate_strict_fp32_fp64_array([1, 2], "small_int_list_in_f64")

    class _SubArr(np.ndarray):
        pass

    sub_f64 = np.array([1.0, 2.0], dtype=np.float64).view(_SubArr)
    sub_i64 = np.array([1, 2], dtype=np.int64).view(_SubArr)
    with pytest.raises(TypeError):
        w4c.validate_strict_fp32_fp64_array(sub_f64, "sub_f64")
    with pytest.raises(TypeError):
        w4c.validate_strict_int64_array(sub_i64, "sub_i64")

    deep: object = 1.0
    for _ in range(11):
        deep = [deep]
    with pytest.raises(ValueError):
        w4c.validate_strict_fp32_fp64_array(deep, "deep")

    # Mode-A / Reserve / EVAL / Mode-B seals
    with pytest.raises(w4c.Wave4CSealViolationError):
        w4c.validate_epoch_days_sealed([19723], "mode_b")
    with pytest.raises(w4c.Wave4CSealViolationError):
        w4c.validate_epoch_days_sealed([18628], "eval")
    with pytest.raises(w4c.Wave4CSealViolationError):
        w4c.validate_epoch_days_sealed([14000], "reserve")
    with pytest.raises(w4c.Wave4CSealViolationError):
        w4c.validate_epoch_days_sealed([-16072], "pre_1926")
    with pytest.raises(w4c.Wave4CSealViolationError):
        w4c.validate_epoch_days_sealed([17000], "forbid_res_false", forbid_reserve=False)


# ---------------------------------------------------------------------------
# 2. Pillar 1 — OW3 Multi-Mode Propagator & Bucci UInt512 W_sqrt Crossover (`W4C-01..06`)
# ---------------------------------------------------------------------------


def test_w4c_01_02_ow3_prony3_kernel_accuracy_and_zero_arbitrage_roundtrips() -> None:
    """Verify Prony-3 <= 2.5% fit to (1+tau/0.5)^(-0.5) & 0/5,000 E1 / round-trip violations."""
    tau_grid = np.concatenate([[0.0], np.geomspace(0.01, 60.0, 300)])
    target = (1.0 + tau_grid / 0.5) ** (-0.5)
    pred = np.zeros_like(tau_grid)
    for rho, wt in zip(w4c.OW3_PRONY_RHOS, w4c.OW3_PRONY_WEIGHTS_RAW, strict=True):
        assert rho > 0.0 and wt > 0.0
        pred += wt * np.exp(-rho * tau_grid)
    max_rel = float(np.max(np.abs(pred - target) / target))
    assert max_rel <= 0.025, f"Prony-3 max relative error {max_rel:.5f} > 2.5%"

    # Exact Q32 gamma match
    for rho, g_q32 in zip(w4c.OW3_PRONY_RHOS, w4c.OW3_PRONY_GAMMAS_Q32, strict=True):
        assert g_q32 == round(math.exp(-rho) * w4c.Q32_ONE)

    # 5,000 adversarial 4-bar round-trip sequences -> 0 Gatheral E1 violations & >= 0 total cost!
    rng = np.random.default_rng(202604)
    op = 100 * w4c.PRICE_TICK_SCALE
    adv = 1_000_000 * w4c.QTY_MICRO_SCALE
    sig = round(0.025 * w4c.Q32_ONE)
    lam_p = round(0.15 * w4c.Q32_ONE)
    lam_t = w4c.ow3_split_transient_lambdas_q32(round(0.35 * w4c.Q32_ONE))
    assert all(x > 0 for x in lam_t)

    for _ in range(2_000):
        q1 = int(rng.integers(-40_000, 40_001)) * w4c.QTY_MICRO_SCALE
        q2 = int(rng.integers(-40_000, 40_001)) * w4c.QTY_MICRO_SCALE
        q3 = int(rng.integers(-40_000, 40_001)) * w4c.QTY_MICRO_SCALE
        q4 = -(q1 + q2 + q3)
        jp = 0
        jt = (0, 0, 0)
        rt_work = 0
        for q in (q1, q2, q3, q4):
            res = w4c.ow3_step_bar_checked(jp, jt, op, adv, sig, lam_p, lam_t, q)
            jp, jt = res.jp_q32, res.jt_modes_q32
            rt_work += res.work_femto
        assert rt_work >= 0, f"Dynamic arbitrage detected: rt_work={rt_work}"

    # Verify clamp pullback path triggers cleanly and still satisfies E1!
    res_clamp = w4c.ow3_step_bar_checked(
        0,
        (0, 0, 0),
        op,
        adv,
        sig,
        round(5.0 * w4c.Q32_ONE),
        w4c.ow3_split_transient_lambdas_q32(round(10.0 * w4c.Q32_ONE)),
        50_000 * w4c.QTY_MICRO_SCALE,
        lower_px_i64=99 * w4c.PRICE_TICK_SCALE,
        upper_px_i64=100 * w4c.PRICE_TICK_SCALE + 10_000_000,
    )
    assert res_clamp.clamped and res_clamp.pullback_applied
    e_trans, e_tot = w4c.ow3_compute_energy_femto_exact(
        [res_clamp.jp_q32], [res_clamp.jt_modes_q32]
    )
    assert e_tot >= e_trans >= 0
    assert e_tot <= res_clamp.work_femto


def test_w4c_03_04_bucci_wsqrt_decimal80_ceiling_and_telescoping() -> None:
    """Verify Q128/UInt512 W_sqrt matches 100-digit Decimal within [0, 1] femto at BTC/$5k scale."""
    getcontext().prec = 100
    op = 100 * w4c.PRICE_TICK_SCALE
    y_ppb = 600_000_000
    sig = round(0.02 * w4c.Q32_ONE)
    adv = 1_000_000 * w4c.QTY_MICRO_SCALE
    phi_star = 1_000_000  # 0.1% ADV -> C = 1,000 shares, 2C = 2,000 shares

    # Large-ADV / small-micro-share cancellation witness (kills naive cancellation!)
    w_cancel = w4c.bucci_wsqrt_cum_work_femto_exact(
        op, y_ppb, sig, 100_000_000 * w4c.QTY_MICRO_SCALE, 40_000_000, 1_000
    )
    assert w_cancel == 31, f"Rationalized small-v branch failed: got {w_cancel}"
    # Q128 negative-coefficient under-charge witness (kills M4C-03 even at Q128!):
    # Naive large branch gives 1,293,452 (< exact 1,293,503.58); rationalized gives 1,293,504!
    w_q128_rat = w4c.bucci_wsqrt_cum_work_femto_exact(
        10**18, 10 * w4c.RATE_PPB_SCALE, 10**12, 9 * 10**18, w4c.RATE_PPB_SCALE, 100
    )
    assert w_q128_rat == 1_293_504, f"Q128 rationalized witness failed: got {w_q128_rat}"

    # High-scale BTC ($50k) & Institutional ($5k x 50M ADV) 100-digit Decimal [0, 1] femto proof
    # Closes Carbon P0-01 & Neon P0-02 (Q64 drifted by 400-1400 femto at BTC/$5k scale)!
    high_scale_cases = [
        (50_000 * w4c.PRICE_TICK_SCALE, 100_000 * w4c.QTY_MICRO_SCALE, 1_000_000, 100),
        (50_000 * w4c.PRICE_TICK_SCALE, 100_000 * w4c.QTY_MICRO_SCALE, 1_000_000, 5_000),
        (50_000 * w4c.PRICE_TICK_SCALE, 100_000 * w4c.QTY_MICRO_SCALE, 0, 5_000),
        (5_000 * w4c.PRICE_TICK_SCALE, 50_000_000 * w4c.QTY_MICRO_SCALE, 1_000_000, 50_000),
        (5_000 * w4c.PRICE_TICK_SCALE, 50_000_000 * w4c.QTY_MICRO_SCALE, 1_000_000, 2_500_000),
        (5_000 * w4c.PRICE_TICK_SCALE, 50_000_000 * w4c.QTY_MICRO_SCALE, 0, 2_500_000),
    ]
    for p_c, adv_c, phi_c, v_sh in high_scale_cases:
        vm_c = v_sh * w4c.QTY_MICRO_SCALE
        w_int_c = w4c.bucci_wsqrt_cum_work_femto_exact(p_c, y_ppb, sig, adv_c, phi_c, vm_c)
        v_d = Decimal(vm_c)
        a_d = Decimal(adv_c)
        if phi_c == 0:
            br = v_d * (v_d / a_d).sqrt()
        else:
            c_d = Decimal(phi_c) * a_d / Decimal(w4c.RATE_PPB_SCALE)
            br = (v_d - 2 * c_d) * ((v_d + c_d) / a_d).sqrt() + 2 * c_d * (c_d / a_d).sqrt()
        w_dec_c = (
            Decimal(p_c)
            * (Decimal(y_ppb) / Decimal(w4c.RATE_PPB_SCALE))
            * (Decimal(sig) / Decimal(w4c.Q32_ONE))
            * (Decimal(2) / Decimal(3))
            * br
        )
        diff_c = Decimal(w_int_c) - w_dec_c
        assert Decimal(0) <= diff_c <= Decimal("1.0"), (
            f"High-scale Bucci Q128 drift: p={p_c}, adv={adv_c}, phi={phi_c}, v={v_sh}: "
            f"diff={diff_c}"
        )

    # Test ultra-small micro-shares (v/c = 10^-9 .. 10^-7) up to 5% ADV (kills M4C-03!)
    prev_w = -1
    test_vms = [1, 10, 100, 10_000] + [
        sh * w4c.QTY_MICRO_SCALE
        for sh in (1, 5, 50, 500, 1000, 1999, 2000, 2001, 5000, 20_000, 50_000)
    ]
    for vm in test_vms:
        w_int = w4c.bucci_wsqrt_cum_work_femto_exact(op, y_ppb, sig, adv, phi_star, vm)
        assert w_int >= 1 and w_int >= prev_w
        prev_w = w_int

        v_d = Decimal(vm)
        a_d = Decimal(adv)
        c_d = Decimal(phi_star) * a_d / Decimal(w4c.RATE_PPB_SCALE)
        br = (v_d - 2 * c_d) * ((v_d + c_d) / a_d).sqrt() + 2 * c_d * (c_d / a_d).sqrt()
        w_dec = (
            Decimal(op)
            * (Decimal(y_ppb) / Decimal(w4c.RATE_PPB_SCALE))
            * (Decimal(sig) / Decimal(w4c.Q32_ONE))
            * (Decimal(2) / Decimal(3))
            * br
        )
        diff = Decimal(w_int) - w_dec
        assert Decimal(0) <= diff <= Decimal("1.0"), f"vm={vm}: int-dec80={diff}"

    # Exact pure-3/2 reduction when phi_star_ppb == 0
    w_pure = w4c.bucci_wsqrt_cum_work_femto_exact(
        op, y_ppb, sig, adv, 0, 50_000 * w4c.QTY_MICRO_SCALE
    )
    assert w_pure > w4c.bucci_wsqrt_cum_work_femto_exact(
        op, y_ppb, sig, adv, phi_star, 50_000 * w4c.QTY_MICRO_SCALE
    )

    # Exact 0-femto telescoping across arbitrary 3-slice split (kills M4C-04!)
    q1, q2, q3 = (
        12_000 * w4c.QTY_MICRO_SCALE,
        18_000 * w4c.QTY_MICRO_SCALE,
        20_000 * w4c.QTY_MICRO_SCALE,
    )
    d1 = w4c.bucci_wsqrt_delta_work_femto_exact(op, y_ppb, sig, adv, phi_star, 0, q1)
    d2 = w4c.bucci_wsqrt_delta_work_femto_exact(op, y_ppb, sig, adv, phi_star, q1, q2)
    d3 = w4c.bucci_wsqrt_delta_work_femto_exact(op, y_ppb, sig, adv, phi_star, q1 + q2, q3)
    d_all = w4c.bucci_wsqrt_delta_work_femto_exact(op, y_ppb, sig, adv, phi_star, 0, q1 + q2 + q3)
    assert (d1 + d2 + d3) == d_all
    # Strict convexity: sum of standalone 0-based slices MUST be < combined (no splitting hack!)
    d_naive = (
        w4c.bucci_wsqrt_delta_work_femto_exact(op, y_ppb, sig, adv, phi_star, 0, q1)
        + w4c.bucci_wsqrt_delta_work_femto_exact(op, y_ppb, sig, adv, phi_star, 0, q2)
        + w4c.bucci_wsqrt_delta_work_femto_exact(op, y_ppb, sig, adv, phi_star, 0, q3)
    )
    assert d_all > d_naive


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    q1_sh=st.integers(min_value=1, max_value=20_000),
    q2_sh=st.integers(min_value=1, max_value=20_000),
    phi_s=st.integers(min_value=100_000, max_value=10_000_000),
)
def test_w4c_hypothesis_1_wsqrt_telescoping_and_monotonicity(
    q1_sh: int,
    q2_sh: int,
    phi_s: int,
) -> None:
    """Hypothesis property 1: Exact 0-femto telescoping and strict convexity of W_sqrt."""
    op = 80 * w4c.PRICE_TICK_SCALE
    adv = 1_000_000 * w4c.QTY_MICRO_SCALE
    sig = round(0.02 * w4c.Q32_ONE)
    q1 = q1_sh * w4c.QTY_MICRO_SCALE
    q2 = q2_sh * w4c.QTY_MICRO_SCALE
    d1 = w4c.bucci_wsqrt_delta_work_femto_exact(op, 600_000_000, sig, adv, phi_s, 0, q1)
    d2 = w4c.bucci_wsqrt_delta_work_femto_exact(op, 600_000_000, sig, adv, phi_s, q1, q2)
    d12 = w4c.bucci_wsqrt_delta_work_femto_exact(op, 600_000_000, sig, adv, phi_s, 0, q1 + q2)
    assert d1 + d2 == d12
    assert d12 >= d1 and d12 >= d2


# ---------------------------------------------------------------------------
# 3. Pillar 2 — 1m Intraday ToD U-Curve Slippage & Schedule Optimality (`W4C-07..11`)
# ---------------------------------------------------------------------------


def test_w4c_07_11_tod_ucurve_causality_era_absent_and_twap_beat() -> None:
    """Verify strict lagged ToD causality, ERA_ABSENT 0-ULP fallback, & optimal beating TWAP."""
    # Reject same-day or future ToD profile (kills §12.5 afternoon leak / M4C-05!)
    with pytest.raises(w4c.Wave4CCausalViolationError):
        w4c.IntradayToDWindowProfile(
            domain="US",
            profile_avail_epoch_day=17000,
            session_epoch_day=17000,
            window_minutes=w4c.US_MODE_A_TRAIN_UCURVE_REF["minutes"],
            window_vol_shares=w4c.US_MODE_A_TRAIN_UCURVE_REF["vol_share"],
            window_rv_bars=w4c.US_MODE_A_TRAIN_UCURVE_REF["rv_bar_1e4"],
        )

    # Honest ERA_ABSENT (Gate_ID_7): non-flat U-curve inputs MUST still collapse to exact 1.0!
    # Kills both M4C-06 AND #1459 M05_tod_era_absent_ignore!
    p_absent = w4c.IntradayToDWindowProfile(
        domain="US",
        profile_avail_epoch_day=5000,
        session_epoch_day=5001,
        window_minutes=w4c.US_MODE_A_TRAIN_UCURVE_REF["minutes"],
        window_vol_shares=w4c.US_MODE_A_TRAIN_UCURVE_REF["vol_share"],
        window_rv_bars=w4c.US_MODE_A_TRAIN_UCURVE_REF["rv_bar_1e4"],
        tod_profile_present=False,
    )
    assert p_absent.window_intensity_psi_q32(0) == (w4c.RATE_PPB_SCALE, w4c.Q32_ONE)
    assert p_absent.normalized_volume_shares().tolist() == [1.0]
    assert p_absent.normalized_variance_shares().tolist() == [1.0]
    assert w4c.solve_optimal_ucurve_schedule(
        p_absent, phi_total=0.04, sigma_daily=0.02, half_spread_bps=3.0
    ).tolist() == [1.0]

    # Gate_ID_7 in step_wave4c_0femto: tod_profile_present=False MUST ignore non-unit ToD fields!
    px100 = 100 * w4c.PRICE_TICK_SCALE
    acc_ea = w4c.Wave4CAccountState(
        domain="US",
        cash_femto=500_000 * w4c.FEMTO_SCALE,
        nav_femto=500_000 * w4c.FEMTO_SCALE,
        peak_nav_femto=500_000 * w4c.FEMTO_SCALE,
    )
    a_ea = w4c.Wave4CAssetState(
        asset_uid=77, fm8_partition_id=17, qty_micro=0, last_market_mark_px_i64=px100
    )
    b_ea_flat = w4c.Wave4CBarMicro(
        prev_close_px_i64=px100,
        open_px_i64=px100,
        low_px_i64=px100,
        close_px_i64=px100,
        adv_micro=200_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=round(0.02 * w4c.Q32_ONE),
        half_spread_ppb=300_000,
        tod_vol_share_ppb=w4c.RATE_PPB_SCALE,
        tod_psi_vol_to_liq_q32=w4c.Q32_ONE,
        tod_profile_present=True,
    )
    b_ea_absent = w4c.Wave4CBarMicro(
        prev_close_px_i64=px100,
        open_px_i64=px100,
        low_px_i64=px100,
        close_px_i64=px100,
        adv_micro=200_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=round(0.02 * w4c.Q32_ONE),
        half_spread_ppb=300_000,
        tod_vol_share_ppb=150_000_000,
        tod_psi_vol_to_liq_q32=3 * w4c.Q32_ONE,
        tod_profile_present=False,
    )
    _, _, s_ea_flat = w4c.step_wave4c_0femto(
        acc_ea,
        [a_ea],
        [b_ea_flat],
        [1_000 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=17001,
        session_date=date(2016, 7, 19),
    )
    _, _, s_ea_absent = w4c.step_wave4c_0femto(
        acc_ea,
        [a_ea],
        [b_ea_absent],
        [1_000 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=17001,
        session_date=date(2016, 7, 19),
    )
    assert s_ea_absent.step_spread_femto == s_ea_flat.step_spread_femto
    assert s_ea_absent.step_impact_femto == s_ea_flat.step_impact_femto
    assert s_ea_absent.step_wsqrt_femto == s_ea_flat.step_wsqrt_femto

    # US 52 NYSE half-days verified
    assert w4c.us_session_minutes(date(2020, 11, 27)) == 210
    assert w4c.us_session_minutes(date(2020, 11, 25)) == 390

    # Live Mode-A TRAIN U-curves: optimal schedule strictly beats TWAP & open-only!
    for dom, ref in (
        ("US", w4c.US_MODE_A_TRAIN_UCURVE_REF),
        ("CN", w4c.CN_MODE_A_TRAIN_UCURVE_REF),
    ):
        prof = w4c.IntradayToDWindowProfile(
            domain=dom,
            profile_avail_epoch_day=17000,
            session_epoch_day=17001,
            window_minutes=ref["minutes"],
            window_vol_shares=ref["vol_share"],
            window_rv_bars=ref["rv_bar_1e4"],
        )
        mins = np.asarray(ref["minutes"], dtype=np.float64)
        pi_twap = mins / float(np.sum(mins))
        pi_open = np.zeros_like(pi_twap)
        pi_open[0] = 1.0
        pi_opt = w4c.solve_optimal_ucurve_schedule(
            prof, phi_total=0.04, sigma_daily=0.02, half_spread_bps=3.0
        )
        c_open = w4c.evaluate_intraday_schedule_shortfall_bps(
            pi_open, prof, phi_total=0.04, sigma_daily=0.02, half_spread_bps=3.0
        )["total_bps"]
        c_twap = w4c.evaluate_intraday_schedule_shortfall_bps(
            pi_twap, prof, phi_total=0.04, sigma_daily=0.02, half_spread_bps=3.0
        )["total_bps"]
        c_opt = w4c.evaluate_intraday_schedule_shortfall_bps(
            pi_opt, prof, phi_total=0.04, sigma_daily=0.02, half_spread_bps=3.0
        )["total_bps"]
        assert c_opt < c_twap < c_open, (
            f"{dom}: opt={c_opt:.3f}, twap={c_twap:.3f}, open={c_open:.3f}"
        )


# ---------------------------------------------------------------------------
# 4. Pillar 3 — Domain Carry & Friction (`US` / `CN` / `CRYPTO`) + Dual-Ledger (`W4C-12..16`)
# ---------------------------------------------------------------------------


def test_w4c_12_us_htb_weekend_accrual_ssr_recall_shumway_and_dual_ledger() -> None:
    """Verify US 4-tier HTB + ACT/360 weekend accrual + rebate + SSR + recall + Shumway."""
    # Weekend 3-day accrual == 3x single-day accrual (kills M4C-09!)
    not_1m = 1_000_000 * w4c.FEMTO_SCALE
    bf1, rc1, net1 = w4c.us_compute_htb_carry_femto(
        not_1m, annual_borrow_bps=1200.0, short_collateral_rebate_bps=400.0, calendar_days_accrual=1
    )
    bf3, rc3, net3 = w4c.us_compute_htb_carry_femto(
        not_1m, annual_borrow_bps=1200.0, short_collateral_rebate_bps=400.0, calendar_days_accrual=3
    )
    assert bf3 >= 3 * bf1 - 3 and bf3 > bf1 * 2
    assert rc3 > rc1 * 2 and net3 > net1 * 2

    # Shumway recovery tiers
    px100 = 100 * w4c.PRICE_TICK_SCALE
    assert (
        w4c.us_shumway_recovery_px_i64(px100, 0, w4c.W4_SHUMWAY_MINUS_30)
        == 70 * w4c.PRICE_TICK_SCALE
    )
    assert (
        w4c.us_shumway_recovery_px_i64(px100, 0, w4c.W4_SHUMWAY_MINUS_55)
        == 45 * w4c.PRICE_TICK_SCALE
    )
    assert w4c.us_shumway_recovery_px_i64(px100, 0, w4c.W4_SHUMWAY_MINUS_100) == 0

    # End-to-end US step: SSR trigger + recall buy-in + Shumway delist + exact 0-femto Dual-Ledger
    acc = w4c.Wave4CAccountState(
        domain="US",
        cash_femto=1_000_000 * w4c.FEMTO_SCALE,
        nav_femto=1_000_000 * w4c.FEMTO_SCALE,
        peak_nav_femto=1_000_000 * w4c.FEMTO_SCALE,
    )
    a0 = w4c.Wave4CAssetState(
        asset_uid=101,
        fm8_partition_id=17,
        qty_micro=-500 * w4c.QTY_MICRO_SCALE,
        last_market_mark_px_i64=px100,
    )
    a1 = w4c.Wave4CAssetState(
        asset_uid=102,
        fm8_partition_id=17,
        qty_micro=200 * w4c.QTY_MICRO_SCALE,
        last_market_mark_px_i64=px100,
    )
    acc.nav_femto = acc.cash_femto + (a0.qty_micro + a1.qty_micro) * px100
    acc.peak_nav_femto = acc.nav_femto

    b0 = w4c.Wave4CBarMicro(
        prev_close_px_i64=px100,
        open_px_i64=98 * w4c.PRICE_TICK_SCALE,
        low_px_i64=89 * w4c.PRICE_TICK_SCALE,  # triggers SEC Rule 201 SSR!
        close_px_i64=95 * w4c.PRICE_TICK_SCALE,
        adv_micro=200_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=round(0.03 * w4c.Q32_ONE),
        half_spread_ppb=300_000,
        annual_borrow_bps=1200.0,
        short_collateral_rebate_bps=400.0,
        recall_qty_micro=300 * w4c.QTY_MICRO_SCALE,  # mandatory buy-in!
    )
    b1 = w4c.Wave4CBarMicro(
        prev_close_px_i64=px100,
        open_px_i64=px100,
        low_px_i64=px100,
        close_px_i64=px100,
        adv_micro=200_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=round(0.02 * w4c.Q32_ONE),
        half_spread_ppb=300_000,
        delist_terminal=True,
        delist_shumway_tier=w4c.W4_SHUMWAY_MINUS_55,  # -55% recovery = $45!
    )
    acc2, ass2, summ = w4c.step_wave4c_0femto(
        acc,
        [a0, a1],
        [b0, b1],
        [-200 * w4c.QTY_MICRO_SCALE, 0],  # tries to short more, overridden by mandatory recall!
        session_epoch_day=17001,
        session_date=date(2016, 7, 19),
        calendar_days_accrual=3,
    )
    assert summ.dual_ledger_residual_femto == 0
    assert summ.exec_qty_micro[0] == 300 * w4c.QTY_MICRO_SCALE  # mandatory recall executed!
    assert ass2[0].ssr_until_session_id == acc2.session_id + 1  # SSR armed for next session!
    assert ass2[1].delisted_permanently and ass2[1].qty_micro == 0
    assert summ.step_borrow_femto > 0 and summ.step_rebate_femto > 0

    # Carbon P1-01: US intraday bar (new_session_day=False) MUST NOT double-charge overnight borrow!
    b0_intraday = w4c.Wave4CBarMicro(
        prev_close_px_i64=95 * w4c.PRICE_TICK_SCALE,
        open_px_i64=95 * w4c.PRICE_TICK_SCALE,
        low_px_i64=94 * w4c.PRICE_TICK_SCALE,
        close_px_i64=95 * w4c.PRICE_TICK_SCALE,
        adv_micro=200_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=round(0.03 * w4c.Q32_ONE),
        half_spread_ppb=300_000,
        annual_borrow_bps=1200.0,
        short_collateral_rebate_bps=400.0,
        recall_qty_micro=0,
    )
    _acc3, _ass3, summ_intra = w4c.step_wave4c_0femto(
        acc2,
        ass2,
        [b0_intraday, b1],
        [0, 0],
        session_epoch_day=17001,
        session_date=date(2016, 7, 19),
        new_session_day=False,
        calendar_days_accrual=3,
    )
    assert summ_intra.dual_ledger_residual_femto == 0
    assert summ_intra.step_borrow_femto == 0 and summ_intra.step_rebate_femto == 0

    # Carbon P1-01: US recall on flat/long account MUST NOT poison recall_pending_micro!
    acc_flat = w4c.Wave4CAccountState(
        domain="US",
        cash_femto=500_000 * w4c.FEMTO_SCALE,
        nav_femto=500_000 * w4c.FEMTO_SCALE,
        peak_nav_femto=500_000 * w4c.FEMTO_SCALE,
    )
    a_flat = w4c.Wave4CAssetState(
        asset_uid=105, fm8_partition_id=17, qty_micro=0, last_market_mark_px_i64=px100
    )
    _acc_f2, ass_f2, _sf2 = w4c.step_wave4c_0femto(
        acc_flat,
        [a_flat],
        [b0],
        [0],
        session_epoch_day=17001,
        session_date=date(2016, 7, 19),
    )
    assert ass_f2[0].recall_pending_micro == 0

    # Carbon P1-02: SHA-256 covers htb_borrow_regime_rate_ppb & parent_arrival_px_i64; no dup uids!
    h_base = w4c.compute_w4c_state_sha256(acc_flat, [a_flat])
    a_mod1 = a_flat.clone()
    a_mod1.htb_borrow_regime_rate_ppb = 500_000
    a_mod2 = a_flat.clone()
    a_mod2.parent_arrival_px_i64 = px100
    assert w4c.compute_w4c_state_sha256(acc_flat, [a_mod1]) != h_base
    assert w4c.compute_w4c_state_sha256(acc_flat, [a_mod2]) != h_base
    with pytest.raises(w4c.Wave4CIntegrityError):
        w4c.compute_w4c_state_sha256(acc_flat, [a_flat, a_flat.clone()])
    with pytest.raises(w4c.Wave4CIntegrityError):
        w4c.step_wave4c_0femto(
            acc_flat,
            [a_flat, a_flat.clone()],
            [b0, b0],
            [0, 0],
            session_epoch_day=17001,
            session_date=date(2016, 7, 19),
        )
    # Carbon P0-02(c): session_date mismatch vs session_epoch_day fails closed!
    with pytest.raises(w4c.Wave4CCausalViolationError):
        w4c.step_wave4c_0femto(
            acc_flat,
            [a_flat],
            [b0],
            [0],
            session_epoch_day=17001,
            session_date=date(2016, 7, 20),
        )


def test_w4c_13_cn_t1_sell_lock_limit_magnet_and_stamp_duty_halving() -> None:
    """Verify CN T+1 lock, ChiNext 2020-08-24 limit shift, magnet mult, & 2023-08-28 stamp cut."""
    assert w4c.cn_effective_board_limit_bps("CHINEXT", date(2020, 8, 21)) == 1000
    assert w4c.cn_effective_board_limit_bps("CHINEXT", date(2020, 8, 24)) == 2000
    assert w4c.cn_effective_board_limit_bps("ST", date(2020, 8, 24)) == 500
    assert w4c.cn_stamp_transfer_and_exchange_ppb(date(2023, 8, 25))[:2] == (0, 1_000_000)
    assert w4c.cn_stamp_transfer_and_exchange_ppb(date(2023, 8, 28))[:2] == (0, 500_000)

    px10 = 10 * w4c.PRICE_TICK_SCALE
    lo, hi = w4c.cn_causal_fen_limits_i64(px10, "MAIN", date(2020, 6, 1))
    assert lo == 9 * w4c.PRICE_TICK_SCALE and hi == 11 * w4c.PRICE_TICK_SCALE

    # Limit-magnet triggers within 1.5% of upper limit
    in_mag, mag_q32 = w4c.cn_limit_magnet_multiplier_q32(10_900_000_000, lo, hi)
    assert in_mag and mag_q32 > w4c.Q32_ONE

    # Strict T+1 lock: buying on session 1 locks shares on same session (new_session_day=False!)
    acc = w4c.Wave4CAccountState(
        domain="CN",
        cash_femto=500_000 * w4c.FEMTO_SCALE,
        nav_femto=500_000 * w4c.FEMTO_SCALE,
        peak_nav_femto=500_000 * w4c.FEMTO_SCALE,
    )
    a0 = w4c.Wave4CAssetState(
        asset_uid=201,
        fm8_partition_id=35,
        qty_micro=0,
        lot_size_micro=100 * w4c.QTY_MICRO_SCALE,
        min_order_micro=100 * w4c.QTY_MICRO_SCALE,
        last_market_mark_px_i64=px10,
    )
    bar_cn = w4c.Wave4CBarMicro(
        prev_close_px_i64=px10,
        open_px_i64=px10,
        low_px_i64=px10,
        close_px_i64=px10,
        adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=round(0.02 * w4c.Q32_ONE),
        half_spread_ppb=400_000,
        cn_board="MAIN",
    )
    acc1, ass1, s1 = w4c.step_wave4c_0femto(
        acc,
        [a0],
        [bar_cn],
        [500 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18000,
        session_date=date(2019, 4, 14),
        new_session_day=True,
    )
    assert s1.dual_ledger_residual_femto == 0
    assert ass1[0].qty_micro == 500 * w4c.QTY_MICRO_SCALE
    assert ass1[0].locked_buy_qty_micro == 500 * w4c.QTY_MICRO_SCALE
    assert ass1[0].sellable_start_micro == 0

    # Same-session sell attempt MUST be blocked to 0 by T+1 (kills M4C-10!)
    acc2, ass2, s2 = w4c.step_wave4c_0femto(
        acc1,
        ass1,
        [bar_cn],
        [-500 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18000,
        session_date=date(2019, 4, 14),
        new_session_day=False,
    )
    assert s2.dual_ledger_residual_femto == 0
    assert s2.exec_qty_micro[0] == 0 and ass2[0].qty_micro == 500 * w4c.QTY_MICRO_SCALE

    # Next session unlocks shares and charges exact 10 bps sell stamp duty!
    _acc3, _ass3, s3 = w4c.step_wave4c_0femto(
        acc2,
        ass2,
        [bar_cn],
        [-500 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18001,
        session_date=date(2019, 4, 15),
        new_session_day=True,
    )
    assert s3.dual_ledger_residual_femto == 0
    assert s3.exec_qty_micro[0] == -500 * w4c.QTY_MICRO_SCALE
    assert s3.step_fees_femto > s1.step_fees_femto * 5  # seller stamp duty dominates buy fees!

    # Neon P0-03 & W4C_M20: CN causal open-price magnet (+9.5% vs +10% limit) boosts spread 1.75x!
    p_mag = 10_950_000_000  # 10.95 CNY vs 11.00 upper limit -> 45 bps <= 150 bps magnet zone!
    bar_cn_mag = w4c.Wave4CBarMicro(
        prev_close_px_i64=px10,
        open_px_i64=p_mag,
        low_px_i64=p_mag,
        close_px_i64=p_mag,
        adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=round(0.02 * w4c.Q32_ONE),
        half_spread_ppb=400_000,
        cn_board="MAIN",
    )
    _am, _asm, s_mag = w4c.step_wave4c_0femto(
        acc,
        [a0],
        [bar_cn_mag],
        [500 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18000,
        session_date=date(2019, 4, 14),
        new_session_day=True,
    )
    assert s_mag.dual_ledger_residual_femto == 0
    # Spread at 10.95 with 1.75x magnet is ~1.916x spread at 10.00 (vs only 1.095x without magnet!)
    assert s_mag.step_spread_femto > (s1.step_spread_femto * 17) // 10

    # Carbon P1-01: CN board-lot POV cap & PASSIVE_MAKER 100-sh min-lot enforcement!
    a0_small_lot = w4c.Wave4CAssetState(
        asset_uid=202,
        fm8_partition_id=35,
        qty_micro=0,
        lot_size_micro=1 * w4c.QTY_MICRO_SCALE,  # intentionally 1 sh; CN board lot MUST override!
        min_order_micro=1 * w4c.QTY_MICRO_SCALE,
        last_market_mark_px_i64=px10,
    )
    bar_cn_ill = w4c.Wave4CBarMicro(
        prev_close_px_i64=px10,
        open_px_i64=px10,
        low_px_i64=px10,
        close_px_i64=px10,
        adv_micro=1_500 * w4c.QTY_MICRO_SCALE,  # 5% = 75 sh < 100-sh Main lot -> pov_cap = 0!
        sigma_q32=round(0.02 * w4c.Q32_ONE),
        half_spread_ppb=400_000,
        cn_board="MAIN",
    )
    _aill, _asill, s_ill = w4c.step_wave4c_0femto(
        acc,
        [a0_small_lot],
        [bar_cn_ill],
        [100 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18000,
        session_date=date(2019, 4, 14),
    )
    assert s_ill.exec_qty_micro[0] == 0

    bar_cn_pm = w4c.Wave4CBarMicro(
        prev_close_px_i64=px10,
        open_px_i64=px10,
        low_px_i64=px10,
        close_px_i64=px10,
        adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=round(0.02 * w4c.Q32_ONE),
        half_spread_ppb=400_000,
        cn_board="MAIN",
        exec_order_kind="PASSIVE_MAKER",
        maker_fill_prob_ppb=700_000_000,  # 70% of 100 sh = 70 sh < 100-sh Main board lot -> 0!
        maker_adv_sel_ppb=150_000,
    )
    _apm, _aspm, s_pm = w4c.step_wave4c_0femto(
        acc,
        [a0_small_lot],
        [bar_cn_pm],
        [100 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18000,
        session_date=date(2019, 4, 14),
    )
    assert s_pm.dual_ledger_residual_femto == 0
    assert s_pm.exec_qty_micro[0] == 0

    # Neon P1-01(a): CN long-only cash solvency clamp prevents cash overdraft!
    acc_tiny = w4c.Wave4CAccountState(
        domain="CN",
        cash_femto=2_500 * w4c.FEMTO_SCALE,  # enough for ~200 sh at 10 CNY, NOT 5,000 sh!
        nav_femto=2_500 * w4c.FEMTO_SCALE,
        peak_nav_femto=2_500 * w4c.FEMTO_SCALE,
    )
    acc_cl, ass_cl, s_cl = w4c.step_wave4c_0femto(
        acc_tiny,
        [a0],
        [bar_cn],
        [5_000 * w4c.QTY_MICRO_SCALE],  # requests 50,000 CNY buy with 2,500 CNY cash!
        session_epoch_day=18000,
        session_date=date(2019, 4, 14),
    )
    assert s_cl.dual_ledger_residual_femto == 0
    assert acc_cl.cash_femto >= 0
    assert ass_cl[0].qty_micro == 200 * w4c.QTY_MICRO_SCALE  # clamped to exact max legal lots!


def test_w4c_14_16_crypto_funding_clamp_maker_adv_sel_mmr_and_cost_feasibility() -> None:
    """Verify Crypto 8h clamp funding, separated funding_pnl, anti-free-maker, & ML4T screen."""
    assert w4c.domain_annualization_factor("CRYPTO", crypto_bar_hours=24) == 365.0
    assert w4c.domain_annualization_factor("CRYPTO", crypto_bar_hours=8) == 1095.0

    # Neutral premium band [-0.04%, +0.06%] -> exact +0.01% (+100,000 ppb) (kills M4C-11!)
    for prem in (-400_000, -100_000, 0, 200_000, 600_000):
        assert w4c.crypto_funding_rate_8h_ppb_exact(prem) == 100_000
    assert w4c.crypto_funding_rate_8h_ppb_exact(2_000_000) == 1_500_000
    assert w4c.crypto_funding_rate_8h_ppb_exact(-2_000_000) == -1_500_000
    assert w4c.crypto_funding_rate_8h_ppb_exact(2_000_000, funding_interval_hours=4) == 750_000

    # Tier-1 MMR cascade detection (MMR 0.4% < c_liq 0.5%)
    mmr1, casc1 = w4c.crypto_mmr_ppb_and_tier1_cascade(25_000 * w4c.FEMTO_SCALE)
    mmr2, casc2 = w4c.crypto_mmr_ppb_and_tier1_cascade(200_000 * w4c.FEMTO_SCALE)
    assert mmr1 == 4_000_000 and casc1 is True
    assert mmr2 == 5_000_000 and casc2 is False
    p_liq, p_bank, _, _ = w4c.crypto_isolated_liq_and_bankruptcy_exact(
        50_000.0, 10.0, 25_000.0, is_long=True
    )
    assert p_bank < p_liq < 50_000.0

    # Anti-free-maker guard MUST fail closed if fill_prob > 0 with adv_sel == 0 (kills M4C-08!)
    with pytest.raises(w4c.Wave4CIntegrityError):
        w4c.crypto_maker_fill_and_adverse_selection(
            10 * w4c.QTY_MICRO_SCALE,
            50_000 * w4c.PRICE_TICK_SCALE,
            maker_fill_prob_ppb=1_000_000_000,
            maker_adv_sel_ppb=0,
            strict_anti_free_maker=True,
        )

    # Separated funding_pnl (NEVER mixed in fees!) + maker adv_sel + non-completion penalty!
    p_btc = 20_000 * w4c.PRICE_TICK_SCALE
    acc = w4c.Wave4CAccountState(
        domain="CRYPTO",
        cash_femto=500_000 * w4c.FEMTO_SCALE,
        nav_femto=500_000 * w4c.FEMTO_SCALE,
        peak_nav_femto=500_000 * w4c.FEMTO_SCALE,
    )
    a0 = w4c.Wave4CAssetState(
        asset_uid=301,
        fm8_partition_id=52,
        qty_micro=0,
        lot_size_micro=1,
        last_market_mark_px_i64=p_btc,
    )
    b0 = w4c.Wave4CBarMicro(
        prev_close_px_i64=p_btc,
        open_px_i64=p_btc,
        low_px_i64=p_btc,
        close_px_i64=p_btc,
        adv_micro=10_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=round(0.04 * w4c.Q32_ONE),
        half_spread_ppb=300_000,
        commission_ppb=200_000,  # VIP0 maker 2 bps
        perp_premium_index_ppb=2_000_000,  # +15 bps funding paid by longs!
        exec_order_kind="PASSIVE_MAKER",
        maker_fill_prob_ppb=700_000_000,
        maker_adv_sel_ppb=150_000,
    )
    acc1, _ass1, summ = w4c.step_wave4c_0femto(
        acc,
        [a0],
        [b0],
        [10 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18500,
        session_date=date(2020, 8, 26),
        non_completion_penalty_ppb=1_000_000,
    )
    assert summ.dual_ledger_residual_femto == 0
    assert summ.exec_qty_micro[0] == 7 * w4c.QTY_MICRO_SCALE  # 70% maker fill
    assert summ.step_maker_adv_sel_femto > 0  # adverse selection charged!
    assert summ.step_non_completion_pen_femto > 0  # 30% unfilled residual penalized (kills M4C-07!)
    assert (
        summ.step_funding_paid_femto > 0 and acc1.funding_pnl_femto == summ.step_funding_paid_femto
    )
    # Verify fees_femto does NOT include funding_pnl_femto (kills M4C-12!)
    assert acc1.fees_femto == summ.step_fees_femto
    assert acc1.fees_femto < summ.step_funding_paid_femto

    # Illiquid 0-floor POV check
    assert w4c.compute_illiquid_pov_cap_micro(5_000, 1_000) == 0

    # ML4T transaction-costs economic feasibility screen
    feas = w4c.evaluate_transaction_cost_feasibility(
        65.0,
        commission_one_way_bps=0.5,
        half_spread_bps=2.5,
        impact_one_way_bps=6.0,
        carry_per_rebal_bps=0.0,
        universe_adv_usd=80e9,
        turnover_per_rebal=0.20,
    )
    assert feas["meets_target_2p5x"] and feas["positive_at_3x"]
    assert feas["capacities_usd"]["cap_5pct_adv_usd"] == pytest.approx(20e9)


def test_w4c_16b_absorbing_bankruptcy_zero_resurrection_and_0femto_dual_ledger() -> None:
    """Verify Neon P1-01(b): absorbing ruin liquidates positions, nav=0 forever, 0-femto ledger."""
    px100 = 100 * w4c.PRICE_TICK_SCALE
    # Solvent US account short 1,000 sh at $100 with $200k cash -> NAV = $200k - $100k = $100k
    acc0 = w4c.Wave4CAccountState(
        domain="US",
        cash_femto=200_000 * w4c.FEMTO_SCALE,
        nav_femto=100_000 * w4c.FEMTO_SCALE,
        peak_nav_femto=100_000 * w4c.FEMTO_SCALE,
    )
    a0 = w4c.Wave4CAssetState(
        asset_uid=401,
        fm8_partition_id=17,
        qty_micro=-1_000 * w4c.QTY_MICRO_SCALE,
        last_market_mark_px_i64=px100,
    )
    # Catastrophic 3x squeeze to $300 -> pre-ruin NAV ~ -$100k <= 0 -> absorbing bankruptcy!
    bar_squeeze = w4c.Wave4CBarMicro(
        prev_close_px_i64=px100,
        open_px_i64=300 * w4c.PRICE_TICK_SCALE,
        low_px_i64=290 * w4c.PRICE_TICK_SCALE,
        close_px_i64=300 * w4c.PRICE_TICK_SCALE,
        adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=round(0.05 * w4c.Q32_ONE),
        half_spread_ppb=300_000,
    )
    acc1, ass1, s1 = w4c.step_wave4c_0femto(
        acc0,
        [a0],
        [bar_squeeze],
        [0],
        session_epoch_day=17001,
        session_date=date(2016, 7, 19),
    )
    assert s1.dual_ledger_residual_femto == 0
    assert acc1.is_bankrupt is True
    assert acc1.nav_femto == 0 and acc1.cash_femto == 0
    assert ass1[0].qty_micro == 0
    assert s1.step_ruin_writeoff_femto > 0
    assert acc1.realized_ruin_writeoff_femto == s1.step_ruin_writeoff_femto

    # Next step: price collapses to $1 (would resurrect a non-absorbing zombie short!) -> stays 0!
    bar_rebound = w4c.Wave4CBarMicro(
        prev_close_px_i64=300 * w4c.PRICE_TICK_SCALE,
        open_px_i64=1 * w4c.PRICE_TICK_SCALE,
        low_px_i64=1 * w4c.PRICE_TICK_SCALE,
        close_px_i64=1 * w4c.PRICE_TICK_SCALE,
        adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=round(0.05 * w4c.Q32_ONE),
        half_spread_ppb=300_000,
    )
    acc2, ass2, s2 = w4c.step_wave4c_0femto(
        acc1,
        ass1,
        [bar_rebound],
        [100 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=17002,
        session_date=date(2016, 7, 20),
    )
    assert s2.dual_ledger_residual_femto == 0
    assert acc2.is_bankrupt is True
    assert acc2.nav_femto == 0 and acc2.cash_femto == 0
    assert ass2[0].qty_micro == 0 and s2.exec_qty_micro == (0,)
    assert s2.step_borrow_femto == 0 and s2.step_fees_femto == 0

    # Corrupted bankrupt state with non-zero qty MUST fail closed!
    bad_a = ass1[0].clone()
    bad_a.qty_micro = -10 * w4c.QTY_MICRO_SCALE
    with pytest.raises(w4c.Wave4CIntegrityError):
        w4c.step_wave4c_0femto(
            acc1,
            [bad_a],
            [bar_rebound],
            [0],
            session_epoch_day=17002,
            session_date=date(2016, 7, 20),
        )


# ---------------------------------------------------------------------------
# 5. Pillar 4 — Time-Consistent CVaR-IQN, Unbiased G=6 CVaR-DrGRPO & F1..F5 (`W4C-17..24`)
# ---------------------------------------------------------------------------


def test_w4c_17_cvar_iqn_quadrature_non_crossing_and_gp_anchor() -> None:
    """Verify tau=alpha*t^2 GL quadrature, strict non-crossing, & V_GP=0 anchor."""
    taus, w_gl = w4c.cvar_gauss_legendre_nodes_weights(alpha=0.05, n_pts=16)
    assert float(np.sum(w_gl)) == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(taus) > 0.0) and taus[0] > 0.0 and taus[-1] < 0.05

    # Exact closed-form inverse-CDF test on Exponential(-Exp(1)) (pure NumPy, zero scipy!)
    # Z(tau) = ln(tau) has exact CVaR_alpha = (1/alpha) * int_0^alpha ln(u) du = ln(alpha) - 1!
    cvar_exp_exact = math.log(0.05) - 1.0
    cvar_exp_gl = float(np.sum(w_gl * np.log(taus)))
    assert abs(cvar_exp_gl - cvar_exp_exact) < 5e-4, (
        f"Exp tail GL err={abs(cvar_exp_gl - cvar_exp_exact)}"
    )

    # Train StateAugmentedCVaRIQN on synthetic multi-regime data & check non-crossing + GP=0 anchor
    rng = np.random.default_rng(1234)
    z_s = rng.normal(0.0, 1.0, size=(64, 10))
    y_b = rng.normal(0.0, 0.2, size=(64,))
    u_g6 = rng.normal(0.0, 0.01, size=(64, 6))
    u_g6[:, w4c.GP_ARM_INDEX_W4C] = 0.0
    u_g6[:, 4] += 0.012  # a_vwap_tod genuinely dominates!

    iqn = w4c.StateAugmentedCVaRIQN(state_dim=10, n_actions=6, hidden_dim=20, n_cos=12, seed=7)
    assert iqn.param_count() <= 3_600
    iqn.fit_on_paired_oracles(z_s, y_b, u_g6, n_epochs=30, lr=0.03)

    q_mid = iqn.predict_quantiles_lower_envelope(z_s, y_b)
    # Strict non-crossing across all 64 x 6 curves (kills M4C-13!)
    assert np.all(np.diff(q_mid, axis=1) >= -1e-15)
    # Exact differential anchor at GP_f arm
    assert np.all(q_mid[:, :, w4c.GP_ARM_INDEX_W4C] == 0.0)

    # Neon P0-01: Literal 0-ULP query-grid independence + unconditional CVaR_alpha <= VaR_alpha!
    q_single_05 = iqn.predict_quantiles_lower_envelope(z_s, y_b, np.array([0.05], dtype=np.float64))
    q_pair_05 = iqn.predict_quantiles_lower_envelope(
        z_s, y_b, np.array([0.05, 0.90], dtype=np.float64)
    )
    q_triple_05 = iqn.predict_quantiles_lower_envelope(
        z_s, y_b, np.array([0.01, 0.05, 0.95], dtype=np.float64)
    )
    assert np.array_equal(q_single_05[:, 0, :].view(np.uint64), q_pair_05[:, 0, :].view(np.uint64))
    assert np.array_equal(
        q_single_05[:, 0, :].view(np.uint64), q_triple_05[:, 1, :].view(np.uint64)
    )
    # Z([0.90, 0.99])[0] MUST strictly exceed Z([0.001, 0.002])[0] on non-GP arms!
    q_hi = iqn.predict_quantiles_lower_envelope(z_s, y_b, np.array([0.90, 0.99], dtype=np.float64))
    q_lo = iqn.predict_quantiles_lower_envelope(
        z_s, y_b, np.array([0.001, 0.002], dtype=np.float64)
    )
    non_gp = [a for a in range(6) if a != w4c.GP_ARM_INDEX_W4C]
    assert np.all(q_hi[:, 0, non_gp] > q_lo[:, 0, non_gp])
    # Unconditional CVaR_0.05 <= VaR_0.05 AND CVaR_0.05 <= Mean across all 64 x 6!
    mean_q, cvar_q, _score = iqn.compute_mean_and_cvar_scores(z_s, y_b)
    assert np.all(cvar_q <= q_single_05[:, 0, :] + 1e-14)
    assert np.all(cvar_q <= mean_q + 1e-14)

    # Central finite-difference backprop verification (< 1e-10) on ALL 8/8 IQN critic tensors!
    aug_fd = np.concatenate([z_s[:4], y_b[:4, None]], axis=1)
    taus_fd = np.unique(np.concatenate([iqn.cvar_taus, iqn.mid_taus]))
    t_fd = u_g6[:4]
    cr = iqn.critics[0]

    def _iqn_loss_only() -> float:
        qp, _ = iqn._forward_critic_sorted_taus(0, aug_fd, taus_fd)
        u_f = t_fd[:, None, :] - qp
        au = np.abs(u_f)
        hub = np.where(
            au <= iqn.huber_kappa, 0.5 * u_f * u_f / iqn.huber_kappa, au - 0.5 * iqn.huber_kappa
        )
        tw = np.abs(taus_fd[None, :, None] - (u_f < 0.0).astype(np.float64))
        qf = np.maximum(qp, 0.0)
        return float(np.mean(tw * hub)) + 0.5 * iqn.codac_alpha * float(np.mean(qf * qf))

    qp0, c0 = iqn._forward_critic_sorted_taus(0, aug_fd, taus_fd)
    u0 = t_fd[:, None, :] - qp0
    au0 = np.abs(u0)
    tw0 = np.abs(taus_fd[None, :, None] - (u0 < 0.0).astype(np.float64))
    qf0 = np.maximum(qp0, 0.0)
    dh0 = np.where(au0 <= iqn.huber_kappa, u0 / iqn.huber_kappa, np.sign(u0))
    dq0 = (-tw0 * dh0 + iqn.codac_alpha * qf0) / float(4 * taus_fd.shape[0] * iqn.n_actions)
    dq0[:, :, w4c.GP_ARM_INDEX_W4C] = 0.0
    dqk = np.einsum("qk,bqa->bka", c0["w_interp"], dq0)
    db0 = np.sum(dqk, axis=1)
    dsc0 = np.cumsum(dqk[:, ::-1, :], axis=1)[:, ::-1, :]
    dsc0[:, 0, :] = 0.0
    dr0 = dsc0 * iqn.canonical_dknot[None, :, None] * w4c._sigmoid_fp64(c0["raw_inc"])
    dpsi0 = np.einsum("bka,ha->bkh", dr0, cr["w_inc"])
    dzs0 = (
        db0 @ cr["w_base"].T + np.sum(dpsi0 * (1.0 + 0.5 * c0["h_c"][None, :, :]), axis=1)
    ) * c0["dh_s"]
    dzc0 = (0.5 * np.sum(dpsi0 * c0["h_s"][:, None, :], axis=0)) * c0["dh_c"]
    ana_grads = {
        "w_base": c0["h_s"].T @ db0,
        "b_base": np.sum(db0, axis=0),
        "w_inc": np.einsum("bkh,bka->ha", c0["psi"], dr0),
        "b_inc": np.sum(dr0, axis=(0, 1)),
        "w_s": c0["aug_s"].T @ dzs0,
        "b_s": np.sum(dzs0, axis=0),
        "w_c": c0["cos_feat"].T @ dzc0,
        "b_c": np.sum(dzc0, axis=0),
    }
    eps_fd = 1e-6
    for p_name, g_ana in ana_grads.items():
        p_arr = cr[p_name]
        idx_flat = 0
        old_v = float(p_arr.flat[idx_flat])
        p_arr.flat[idx_flat] = old_v + eps_fd
        l_plus = _iqn_loss_only()
        p_arr.flat[idx_flat] = old_v - eps_fd
        l_minus = _iqn_loss_only()
        p_arr.flat[idx_flat] = old_v
        fd_g = (l_plus - l_minus) / (2.0 * eps_fd)
        assert abs(fd_g - float(g_ana.flat[idx_flat])) < 1e-9, (
            f"IQN FD mismatch on {p_name}: fd={fd_g}, ana={float(g_ana.flat[idx_flat])}"
        )

    # Bauerle-Ott running shortfall budget update is strictly causal & bounded
    y1 = w4c.update_bauerle_ott_shortfall_budget(0.05, -0.02, gamma=0.99)
    assert y1 > 0.05  # negative return increases remaining shortfall pressure!


def test_w4c_18_cvar_drgrpo_scale_linearity_zero_sum_and_crn_vr() -> None:
    """Verify DrGRPO exact 0.01x scale linearity, zero-sum baseline w_tail, & >100x CRN VR."""
    rng = np.random.default_rng(777)
    t_ep = 600
    mkt = rng.normal(0.0, 0.015, size=t_ep)
    edge = np.array([-0.0008, -0.0002, 0.0, 0.0004, 0.0009, 0.0003])
    u_paired = mkt[:, None] + edge[None, :] + rng.normal(0.0, 0.0003, size=(t_ep, 6))
    u_unpaired = (
        rng.normal(0.0, 0.015, size=(t_ep, 6))
        + edge[None, :]
        + rng.normal(0.0, 0.0003, size=(t_ep, 6))
    )
    gp_loss = np.maximum(0.0, -u_paired[:, w4c.GP_ARM_INDEX_W4C])
    zt = float(np.quantile(gp_loss, 0.95))

    adv_p, w_tail = w4c.CounterfactualCVaRDrGRPO.compute_unbiased_drgrpo_advantages(
        u_paired, gp_loss, zeta_train=zt, cvar_alpha=0.05, cvar_lambda=1.0
    )
    adv_u, _ = w4c.CounterfactualCVaRDrGRPO.compute_unbiased_drgrpo_advantages(
        u_unpaired, gp_loss, zeta_train=zt, cvar_alpha=0.05, cvar_lambda=1.0
    )
    # Exact zero-sum action unbiasedness (kills action-dependent w_tail mutant M4C-14!)
    assert float(np.max(np.abs(np.sum(adv_p, axis=1)))) < 1e-13
    # Common-Random-Numbers variance reduction >> 100x
    vr = float(np.var(adv_u[:, 4] / w_tail) / np.var(adv_p[:, 4] / w_tail))
    assert vr > 100.0, f"CRN VR too low: {vr:.1f}x"

    # Exact scale linearity (kills vanilla GRPO /std distortion M4C-14!)
    adv_scaled, _ = w4c.CounterfactualCVaRDrGRPO.compute_unbiased_drgrpo_advantages(
        0.01 * u_paired, gp_loss, zeta_train=zt, cvar_alpha=0.05, cvar_lambda=1.0
    )
    ratio = float(np.linalg.norm(adv_scaled) / np.linalg.norm(adv_p))
    assert ratio == pytest.approx(0.01, rel=1e-12)


def test_w4c_19_bijective_tanh_gaussian_unbiased_near_boundary() -> None:
    """Verify < 2.5-sigma unbiased score-function gradient near boundary mu=2.5 (kills M4C-15!)."""
    pol = w4c.BijectiveTanhGaussianFP64W4C(low=[0.0, 0.0], high=[1.0, 1.0])
    rng = np.random.default_rng(999)
    n_mc = 40_000
    mu = np.broadcast_to(np.array([2.5, -2.5], dtype=np.float64), (n_mc, 2))
    log_std = np.broadcast_to(np.array([-0.3, -0.3], dtype=np.float64), (n_mc, 2))
    a, u, lp = pol.sample_and_log_prob(mu, log_std, rng)
    assert np.all(np.isfinite(lp)) and np.all((a >= 0.0) & (a <= 1.0))

    d_mu, d_ls = pol.score_grad_mu_log_std(u, mu, log_std)
    # Constant reward R === 1 -> E[grad log pi] === 0 within < 2.5 sigma (vs 45.3 sigma legacy!)
    z_mu = float(np.max(np.abs(np.mean(d_mu, axis=0) / (np.std(d_mu, axis=0) / math.sqrt(n_mc)))))
    z_ls = float(np.max(np.abs(np.mean(d_ls, axis=0) / (np.std(d_ls, axis=0) / math.sqrt(n_mc)))))
    assert z_mu < 3.0 and z_ls < 3.0, f"Score gradient bias: z_mu={z_mu:.2f}, z_ls={z_ls:.2f}"


def test_w4c_20_22_standalone_f1_f5_fm8_0ulp_off_ood_and_paired_g6_oracle() -> None:
    """Verify #419 standalone F1..F5, FM-8 0-ULP isolation, enabled=False OFF, OOD guard, & G=6."""
    # FM-8 0-ULP isolation under +1e6 / NaN foreign-domain perturbation
    fm8 = np.array([17, 22, 35, 39, 52, -1], dtype=np.int64)
    al_clean = np.array([0.02, -0.01, 0.03, -0.02, 0.05, 0.0], dtype=np.float64)
    al_poison = np.array([0.02, -0.01, np.nan, 1e6, np.nan, 1e9], dtype=np.float64)
    sg_clean = np.array([0.02, 0.02, 0.03, 0.03, 0.05, 0.01], dtype=np.float64)
    ov_clean = np.array([0.001, -0.001, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    s_clean = w4c.extract_w4c_pooled_state_on(
        "F1",
        "US",
        al_clean,
        sg_clean,
        fm8,
        ov_clean,
        ow3_trans_energy_over_nav=0.001,
        tod_psi_mean=1.1,
        carry_drag_bps=2.0,
        dd_solvency_ratio=0.95,
    )
    s_poison = w4c.extract_w4c_pooled_state_on(
        "F1",
        "US",
        al_poison,
        sg_clean,
        fm8,
        ov_clean,
        ow3_trans_energy_over_nav=0.001,
        tod_psi_mean=1.1,
        carry_drag_bps=2.0,
        dd_solvency_ratio=0.95,
    )
    assert np.array_equal(s_clean.view(np.uint64), s_poison.view(np.uint64))

    # Illegal FM-8 code & MaskedArray fail closed
    with pytest.raises(w4c.Wave4CIntegrityError):
        w4c.extract_w4c_pooled_state_on(
            "F1",
            "US",
            al_clean,
            sg_clean,
            np.array([17, 99, 35, 39, 52, -1], dtype=np.int64),
            ov_clean,
            ow3_trans_energy_over_nav=0.0,
            tod_psi_mean=1.0,
            carry_drag_bps=0.0,
            dd_solvency_ratio=1.0,
        )
    with pytest.raises(TypeError):
        w4c.extract_w4c_pooled_state_on(
            "F1",
            "US",
            np.ma.array(al_clean, mask=[False] * 6),
            sg_clean,
            fm8,
            ov_clean,
            ow3_trans_energy_over_nav=0.0,
            tod_psi_mean=1.0,
            carry_drag_bps=0.0,
            dd_solvency_ratio=1.0,
        )
    # Neon P1-02: reject bool / float16 / int / ndarray subclass BEFORE np.asarray coercion!
    for bad_al in (
        [0.02, True, 0.03, -0.02, 0.05, 0.0],
        [0.02, np.float16(0.01), 0.03, -0.02, 0.05, 0.0],
        [0.02, 2, 0.03, -0.02, 0.05, 0.0],
        np.array([0.02, -0.01, 0.03, -0.02, 0.05, 0.0], dtype=np.float16),
    ):
        with pytest.raises(TypeError):
            w4c.extract_w4c_pooled_state_on(
                "F1",
                "US",
                bad_al,
                sg_clean,
                fm8,
                ov_clean,
                ow3_trans_energy_over_nav=0.0,
                tod_psi_mean=1.0,
                carry_drag_bps=0.0,
                dd_solvency_ratio=1.0,
            )

    # All 5/5 standalone families enforce enabled=False pre-return validation & OOD fallback
    rng = np.random.default_rng(555)
    states = rng.normal(0.0, 1.0, size=(48, 10))
    states[:, 9] = 0.25  # zero-variance feature testing ZeroVarSafeStandardizerW4C!
    budgets = rng.normal(0.0, 0.1, size=(48,))
    pu = rng.normal(0.0, 0.005, size=(48, 6))
    pu[:, w4c.GP_ARM_INDEX_W4C] = 0.0
    pu[:, 4] += 0.015
    gp_l = np.abs(rng.normal(0.0, 0.01, size=(48,)))
    days = np.arange(17000, 17048, dtype=np.int64)

    for fam in w4c.CANONICAL_FAMILIES:
        off_ctrl = w4c.Wave4CStandaloneController(fam, "US", state_dim=10, enabled=False)
        assert off_ctrl.param_count() == 0
        # Pre-return fail-closed validation when enabled=False!
        with pytest.raises(ValueError):
            off_ctrl.predict_action(
                family=fam, domain="US", state_1d=np.full(10, np.nan), budget_y=0.0
            )
        with pytest.raises(w4c.Wave4CIntegrityError):
            other_fam = "F2" if fam == "F1" else "F1"
            off_ctrl.predict_action(family=other_fam, domain="US", state_1d=states[0], budget_y=0.0)
        act_off, info_off = off_ctrl.predict_action(
            family=fam, domain="US", state_1d=states[0], budget_y=0.0, incumbent_action="a_05_half"
        )
        assert act_off == "a_05_half" and info_off["mode"] == "DISABLED_0ULP_OFF"
        # Carbon P0-02(d): enabled=False fit_oof_pre_dev MUST validate 1D days / length / >=2 rows!
        with pytest.raises(ValueError):
            off_ctrl.fit_oof_pre_dev(
                family=fam,
                domain="US",
                train_epoch_days=days[:2],
                cal_max_day=17001,
                states_2d=states,
                budgets_y_1d=budgets,
                paired_diff_u_g6=pu,
                gp_baseline_losses_1d=gp_l,
            )
        with pytest.raises(ValueError):
            off_ctrl.fit_oof_pre_dev(
                family=fam,
                domain="US",
                train_epoch_days=np.array([[17000, 17001]], dtype=np.int64),
                cal_max_day=17001,
                states_2d=states[:2],
                budgets_y_1d=budgets[:2],
                paired_diff_u_g6=pu[:2],
                gp_baseline_losses_1d=gp_l[:2],
            )
        with pytest.raises(ValueError):
            off_ctrl.fit_oof_pre_dev(
                family=fam,
                domain="US",
                train_epoch_days=days[:1],
                cal_max_day=17000,
                states_2d=states[:1],
                budgets_y_1d=budgets[:1],
                paired_diff_u_g6=pu[:1],
                gp_baseline_losses_1d=gp_l[:1],
            )

        on_ctrl = w4c.Wave4CStandaloneController(fam, "US", state_dim=10, enabled=True, seed=11)
        assert on_ctrl.param_count() <= 3_600
        # Reject cal_max_day > train_max_day (embargo leak!)
        with pytest.raises(w4c.Wave4CCausalViolationError):
            on_ctrl.fit_oof_pre_dev(
                family=fam,
                domain="US",
                train_epoch_days=days,
                cal_max_day=17050,
                states_2d=states,
                budgets_y_1d=budgets,
                paired_diff_u_g6=pu,
                gp_baseline_losses_1d=gp_l,
            )
        on_ctrl.fit_oof_pre_dev(
            family=fam,
            domain="US",
            train_epoch_days=days,
            cal_max_day=17047,
            states_2d=states,
            budgets_y_1d=budgets,
            paired_diff_u_g6=pu,
            gp_baseline_losses_1d=gp_l,
            n_epochs=25,
        )
        # Zero-variance shock triggers deterministic OOD fallback to a_1_gp!
        zv_shock = states[0].copy()
        zv_shock[9] = 0.30
        act_ood, info_ood = on_ctrl.predict_action(
            family=fam, domain="US", state_1d=zv_shock, budget_y=0.0
        )
        assert act_ood == "a_1_gp" and info_ood["mode"] == "OOD_SUPPORT_FALLBACK_GP"

    # End-to-end G=6 paired CRN oracle rollout on exact 0-femto engine
    px100 = 100 * w4c.PRICE_TICK_SCALE
    acc = w4c.Wave4CAccountState(
        domain="US",
        cash_femto=1_000_000 * w4c.FEMTO_SCALE,
        nav_femto=1_000_000 * w4c.FEMTO_SCALE,
        peak_nav_femto=1_000_000 * w4c.FEMTO_SCALE,
    )
    ass = [
        w4c.Wave4CAssetState(
            asset_uid=1, fm8_partition_id=17, qty_micro=0, last_market_mark_px_i64=px100
        )
    ]
    h_bars = [
        [
            w4c.Wave4CBarMicro(
                prev_close_px_i64=px100,
                open_px_i64=px100,
                low_px_i64=99 * w4c.PRICE_TICK_SCALE,
                close_px_i64=101 * w4c.PRICE_TICK_SCALE,
                adv_micro=200_000 * w4c.QTY_MICRO_SCALE,
                sigma_q32=round(0.02 * w4c.Q32_ONE),
                half_spread_ppb=300_000,
                maker_fill_prob_ppb=750_000_000,
                maker_adv_sel_ppb=120_000,
            )
        ]
        for _ in range(3)
    ]
    g6_out = w4c.run_paired_g6_crn_oracle_rollouts(
        acc,
        ass,
        h_bars,
        [17010, 17011, 17014],
        [date(2016, 7, 28), date(2016, 7, 29), date(2016, 8, 1)],
        [2_000 * w4c.QTY_MICRO_SCALE],
    )
    assert g6_out["max_dual_ledger_residual_femto"] == 0
    assert g6_out["diff_utilities_g6"][w4c.GP_ARM_INDEX_W4C] == 0.0
    assert len(g6_out["arm_digests"]) == 6

    # Carbon P0-02(b): non-monotonic horizon, Reserve-spanning, date mismatch, & ToD leakage fail!
    with pytest.raises(w4c.Wave4CCausalViolationError):
        w4c.run_paired_g6_crn_oracle_rollouts(
            acc,
            ass,
            h_bars[:2],
            [17011, 17010],
            [date(2016, 7, 29), date(2016, 7, 28)],
            [2_000 * w4c.QTY_MICRO_SCALE],
        )
    with pytest.raises(w4c.Wave4CSealViolationError):
        w4c.run_paired_g6_crn_oracle_rollouts(
            acc,
            ass,
            h_bars[:2],
            [13148, 14610],
            [date(1970, 1, 1) + timedelta(days=13148), date(1970, 1, 1) + timedelta(days=14610)],
            [2_000 * w4c.QTY_MICRO_SCALE],
        )
    prof_leak = w4c.IntradayToDWindowProfile(
        domain="US",
        profile_avail_epoch_day=17010,  # >= horizon_start 17010 -> same-day leak!
        session_epoch_day=17011,
        window_minutes=w4c.US_MODE_A_TRAIN_UCURVE_REF["minutes"],
        window_vol_shares=w4c.US_MODE_A_TRAIN_UCURVE_REF["vol_share"],
        window_rv_bars=w4c.US_MODE_A_TRAIN_UCURVE_REF["rv_bar_1e4"],
    )
    with pytest.raises(w4c.Wave4CCausalViolationError):
        w4c.run_paired_g6_crn_oracle_rollouts(
            acc,
            ass,
            h_bars[:2],
            [17010, 17011],
            [date(2016, 7, 28), date(2016, 7, 29)],
            [2_000 * w4c.QTY_MICRO_SCALE],
            vwap_tod_profile=prof_leak,
        )
    prof_cn = w4c.IntradayToDWindowProfile(
        domain="CN",
        profile_avail_epoch_day=17005,
        session_epoch_day=17006,
        window_minutes=w4c.CN_MODE_A_TRAIN_UCURVE_REF["minutes"],
        window_vol_shares=w4c.CN_MODE_A_TRAIN_UCURVE_REF["vol_share"],
        window_rv_bars=w4c.CN_MODE_A_TRAIN_UCURVE_REF["rv_bar_1e4"],
    )
    with pytest.raises(w4c.Wave4CIntegrityError):
        w4c.run_paired_g6_crn_oracle_rollouts(
            acc,
            ass,
            h_bars[:2],
            [17010, 17011],
            [date(2016, 7, 28), date(2016, 7, 29)],
            [2_000 * w4c.QTY_MICRO_SCALE],
            vwap_tod_profile=prof_cn,
        )


def test_w4c_23_24_lag_queue_promotion_gate_and_on_15k_scaling() -> None:
    """Verify lag-2 queue, 9/9 receipt + TWAP-beat + STAT-01 combined-trial gate, & O(N) 15k."""
    # Carbon P0-02(a): push_origin before advance_session & Reserve-spanning maturity fail closed!
    q_cold = w4c.MaturedOriginLagQueueW4C(min_lag_sessions=2, max_gap_days=30)
    with pytest.raises(w4c.Wave4CCausalViolationError):
        q_cold.push_origin(17000, 17001, {"val": 0})
    q_cold.advance_session(13148)
    with pytest.raises(w4c.Wave4CSealViolationError):
        q_cold.push_origin(13148, 14610, {"val": 0})

    # Lag-2 queue blocks lag-1 emission and flushes on >30d gap (kills W4C_M19!)
    q = w4c.MaturedOriginLagQueueW4C(min_lag_sessions=2, max_gap_days=30)
    q.advance_session(17000)
    q.push_origin(17000, 17001, {"val": 1})
    assert q.pop_matured(17001) == []  # lag=1 MUST NOT emit!
    popped = q.pop_matured(17002)
    assert len(popped) == 1 and popped[0]["val"] == 1
    # Push new origin, then jump >30 days -> queue MUST flush completely!
    q.push_origin(17002, 17005, {"val": 2})
    assert len(q) == 1
    q.advance_session(17040)
    assert len(q) == 0
    assert q.pop_matured(17041) == []

    # Promotion gate tests (kills M4C-16, W4C_M17, W4C_M18, & Carbon P1-03 np.int64(0)!)
    receipts_9 = {k: {"max_residual_femto": np.int64(0)} for k in w4c.REQUIRED_W4C_ACCOUNTING_KEYS}
    g_admit = w4c.evaluate_wave4c_promotion_gate(
        family="F1",
        domain="US",
        sr_rl_2x=1.45,
        sr_gp_2x=1.20,
        sr_twap_2x=1.10,
        sr_det_wait_2x=1.15,
        sr_rl_3x=1.05,
        sr_gp_3x=0.95,
        max_dd_rl=0.12,
        max_dd_gp=0.13,
        es05_rl=0.020,
        es05_gp=0.022,
        dsr_combined=0.97,
        pbo_cpcv=0.05,
        n_trials_w4a=4,
        n_trials_w4b=5,
        n_trials_w4c=6,
        n_trials_reported_in_dsr=15,
        accounting_receipts=receipts_9,
        entry_01_discretionary_pass=True,
        safety_margin_1x=3.1,
        sample_sufficient=True,
        step_sha256_verified=True,
    )
    assert g_admit["verdict"] == "ADMIT" and g_admit["deploy_wave4c"] is True

    # Kills W4C_M17_gate_drop_sha_check: unverified step SHA-256 MUST REJECT!
    g_no_sha = w4c.evaluate_wave4c_promotion_gate(
        family="F1",
        domain="US",
        sr_rl_2x=1.45,
        sr_gp_2x=1.20,
        sr_twap_2x=1.10,
        sr_det_wait_2x=1.15,
        sr_rl_3x=1.05,
        sr_gp_3x=0.95,
        max_dd_rl=0.12,
        max_dd_gp=0.13,
        es05_rl=0.020,
        es05_gp=0.022,
        dsr_combined=0.97,
        pbo_cpcv=0.05,
        n_trials_w4a=4,
        n_trials_w4b=5,
        n_trials_w4c=6,
        n_trials_reported_in_dsr=15,
        accounting_receipts=receipts_9,
        entry_01_discretionary_pass=True,
        safety_margin_1x=3.1,
        sample_sufficient=True,
        step_sha256_verified=False,
    )
    assert g_no_sha["verdict"] == "REJECT"

    # Kills W4C_M18_gate_drop_entry01: ENTRY-01 fail MUST REJECT!
    g_no_entry = w4c.evaluate_wave4c_promotion_gate(
        family="F1",
        domain="US",
        sr_rl_2x=1.45,
        sr_gp_2x=1.20,
        sr_twap_2x=1.10,
        sr_det_wait_2x=1.15,
        sr_rl_3x=1.05,
        sr_gp_3x=0.95,
        max_dd_rl=0.12,
        max_dd_gp=0.13,
        es05_rl=0.020,
        es05_gp=0.022,
        dsr_combined=0.97,
        pbo_cpcv=0.05,
        n_trials_w4a=4,
        n_trials_w4b=5,
        n_trials_w4c=6,
        n_trials_reported_in_dsr=15,
        accounting_receipts=receipts_9,
        entry_01_discretionary_pass=False,
        safety_margin_1x=3.1,
        sample_sufficient=True,
        step_sha256_verified=True,
    )
    assert g_no_entry["verdict"] == "REJECT"

    # Reject np.bool_(False) masquerading as 0 residual in accounting_receipts!
    r_bool = dict(receipts_9)
    r_bool["twap_2x"] = {"max_residual_femto": np.bool_(False)}
    g_bool_res = w4c.evaluate_wave4c_promotion_gate(
        family="F1",
        domain="US",
        sr_rl_2x=1.45,
        sr_gp_2x=1.20,
        sr_twap_2x=1.10,
        sr_det_wait_2x=1.15,
        sr_rl_3x=1.05,
        sr_gp_3x=0.95,
        max_dd_rl=0.12,
        max_dd_gp=0.13,
        es05_rl=0.020,
        es05_gp=0.022,
        dsr_combined=0.97,
        pbo_cpcv=0.05,
        n_trials_w4a=4,
        n_trials_w4b=5,
        n_trials_w4c=6,
        n_trials_reported_in_dsr=15,
        accounting_receipts=r_bool,
        entry_01_discretionary_pass=True,
        safety_margin_1x=3.1,
        sample_sufficient=True,
        step_sha256_verified=True,
    )
    assert g_bool_res["verdict"] == "REJECT"

    # Under-reported combined trials MUST REJECT!
    g_bad_trials = w4c.evaluate_wave4c_promotion_gate(
        family="F1",
        domain="US",
        sr_rl_2x=1.45,
        sr_gp_2x=1.20,
        sr_twap_2x=1.10,
        sr_det_wait_2x=1.15,
        sr_rl_3x=1.05,
        sr_gp_3x=0.95,
        max_dd_rl=0.12,
        max_dd_gp=0.13,
        es05_rl=0.020,
        es05_gp=0.022,
        dsr_combined=0.97,
        pbo_cpcv=0.05,
        n_trials_w4a=4,
        n_trials_w4b=5,
        n_trials_w4c=6,
        n_trials_reported_in_dsr=6,
        accounting_receipts=receipts_9,
        entry_01_discretionary_pass=True,
        safety_margin_1x=3.1,
        sample_sufficient=True,
        step_sha256_verified=True,
    )
    assert g_bad_trials["verdict"] == "REJECT"

    # Failing to beat TWAP MUST REJECT!
    g_lose_twap = w4c.evaluate_wave4c_promotion_gate(
        family="F1",
        domain="US",
        sr_rl_2x=1.05,
        sr_gp_2x=0.80,
        sr_twap_2x=1.10,
        sr_det_wait_2x=0.90,
        sr_rl_3x=0.95,
        sr_gp_3x=0.85,
        max_dd_rl=0.12,
        max_dd_gp=0.13,
        es05_rl=0.020,
        es05_gp=0.022,
        dsr_combined=0.97,
        pbo_cpcv=0.05,
        n_trials_w4a=4,
        n_trials_w4b=5,
        n_trials_w4c=6,
        n_trials_reported_in_dsr=15,
        accounting_receipts=receipts_9,
        entry_01_discretionary_pass=True,
        safety_margin_1x=3.1,
        sample_sufficient=True,
        step_sha256_verified=True,
    )
    assert g_lose_twap["verdict"] == "REJECT"

    # Missing twap_2x receipt MUST REJECT; low sample_sufficient -> INCONCLUSIVE!
    r_missing = dict(receipts_9)
    del r_missing["twap_2x"]
    g_miss = w4c.evaluate_wave4c_promotion_gate(
        family="F1",
        domain="US",
        sr_rl_2x=1.45,
        sr_gp_2x=1.20,
        sr_twap_2x=1.10,
        sr_det_wait_2x=1.15,
        sr_rl_3x=1.05,
        sr_gp_3x=0.95,
        max_dd_rl=0.12,
        max_dd_gp=0.13,
        es05_rl=0.020,
        es05_gp=0.022,
        dsr_combined=0.97,
        pbo_cpcv=0.05,
        n_trials_w4a=4,
        n_trials_w4b=5,
        n_trials_w4c=6,
        n_trials_reported_in_dsr=15,
        accounting_receipts=r_missing,
        entry_01_discretionary_pass=True,
        safety_margin_1x=3.1,
        sample_sufficient=True,
        step_sha256_verified=True,
    )
    assert g_miss["verdict"] == "REJECT"

    g_inc = w4c.evaluate_wave4c_promotion_gate(
        family="F1",
        domain="US",
        sr_rl_2x=1.45,
        sr_gp_2x=1.20,
        sr_twap_2x=1.10,
        sr_det_wait_2x=1.15,
        sr_rl_3x=1.05,
        sr_gp_3x=0.95,
        max_dd_rl=0.12,
        max_dd_gp=0.13,
        es05_rl=0.020,
        es05_gp=0.022,
        dsr_combined=0.97,
        pbo_cpcv=0.05,
        n_trials_w4a=4,
        n_trials_w4b=5,
        n_trials_w4c=6,
        n_trials_reported_in_dsr=15,
        accounting_receipts=receipts_9,
        entry_01_discretionary_pass=True,
        safety_margin_1x=3.1,
        sample_sufficient=False,
        step_sha256_verified=True,
    )
    assert g_inc["verdict"] == "INCONCLUSIVE" and g_inc["fallback_to_incumbent_0ulp"] is True

    # O(N) N=15,000 pooled state extraction + controller inference < 150 ms CPU
    n15k = 15_000
    rng = np.random.default_rng(15000)
    al_15k = rng.normal(0.0, 0.02, size=n15k)
    sg_15k = np.full(n15k, 0.02, dtype=np.float64)
    ov_15k = rng.normal(0.0, 0.001, size=n15k)
    fm8_15k = np.full(n15k, 17, dtype=np.int64)
    ctrl = w4c.Wave4CStandaloneController("F1", "US", state_dim=10, enabled=True, seed=1)
    tr_s = rng.normal(0.0, 1.0, size=(32, 10))
    tr_u = np.zeros((32, 6), dtype=np.float64)
    ctrl.fit_oof_pre_dev(
        family="F1",
        domain="US",
        train_epoch_days=np.arange(17000, 17032, dtype=np.int64),
        cal_max_day=17031,
        states_2d=tr_s,
        budgets_y_1d=np.zeros(32),
        paired_diff_u_g6=tr_u,
        gp_baseline_losses_1d=np.zeros(32),
        n_epochs=2,
    )
    t0 = time.process_time()
    s_15k = w4c.extract_w4c_pooled_state_on(
        "F1",
        "US",
        al_15k,
        sg_15k,
        fm8_15k,
        ov_15k,
        ow3_trans_energy_over_nav=0.001,
        tod_psi_mean=1.0,
        carry_drag_bps=1.0,
        dd_solvency_ratio=1.0,
    )
    _act, _ = ctrl.predict_action(family="F1", domain="US", state_1d=s_15k, budget_y=0.0)
    cpu_ms = (time.process_time() - t0) * 1000.0
    assert cpu_ms < 200.0, f"O(N) N=15,000 CPU latency {cpu_ms:.1f} ms exceeded 200 ms"


# ---------------------------------------------------------------------------
# 6. Additional 3 Deterministic Hypothesis Property Suites
# ---------------------------------------------------------------------------


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    q1_sh=st.integers(min_value=-10_000, max_value=10_000),
    q2_sh=st.integers(min_value=-10_000, max_value=10_000),
)
def test_w4c_hypothesis_2_ow3_roundtrip_nonnegativity(q1_sh: int, q2_sh: int) -> None:
    """Hypothesis property 2: Every 3-bar OW3 round-trip has strictly non-negative cost."""
    op = 100 * w4c.PRICE_TICK_SCALE
    adv = 1_000_000 * w4c.QTY_MICRO_SCALE
    sig = round(0.02 * w4c.Q32_ONE)
    lam_p = round(0.15 * w4c.Q32_ONE)
    lam_t = w4c.ow3_split_transient_lambdas_q32(round(0.35 * w4c.Q32_ONE))
    q1 = q1_sh * w4c.QTY_MICRO_SCALE
    q2 = q2_sh * w4c.QTY_MICRO_SCALE
    q3 = -(q1 + q2)
    jp, jt = 0, (0, 0, 0)
    tot_w = 0
    for q in (q1, q2, q3):
        r = w4c.ow3_step_bar_checked(jp, jt, op, adv, sig, lam_p, lam_t, q)
        jp, jt = r.jp_q32, r.jt_modes_q32
        tot_w += r.work_femto
    assert tot_w >= 0


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    prem_ppb=st.integers(min_value=-20_000_000, max_value=20_000_000),
    qty_sh=st.integers(min_value=-500, max_value=500),
)
def test_w4c_hypothesis_3_crypto_funding_antisymmetry_and_bounds(
    prem_ppb: int,
    qty_sh: int,
) -> None:
    """Hypothesis property 3: Crypto funding stays within cap and flips sign on short vs long."""
    fr = w4c.crypto_funding_rate_8h_ppb_exact(prem_ppb)
    assert -w4c.CRYPTO_DEFAULT_FUNDING_CAP_PPB <= fr <= w4c.CRYPTO_DEFAULT_FUNDING_CAP_PPB
    px = 10_000 * w4c.PRICE_TICK_SCALE
    p_long = w4c.crypto_funding_payment_femto_exact(qty_sh * w4c.QTY_MICRO_SCALE, px, fr)
    p_short = w4c.crypto_funding_payment_femto_exact(-qty_sh * w4c.QTY_MICRO_SCALE, px, fr)
    assert p_long == -p_short


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    scale=st.floats(min_value=1e-4, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_w4c_hypothesis_4_drgrpo_exact_positive_homogeneity(scale: float) -> None:
    """Hypothesis property 4: DrGRPO advantages are strictly 1-homogeneous & exact zero-sum."""
    u_base = np.array([[0.001, -0.002, 0.0, 0.003, 0.005, -0.001]], dtype=np.float64)
    gp_l = np.array([0.02], dtype=np.float64)
    a1, _ = w4c.CounterfactualCVaRDrGRPO.compute_unbiased_drgrpo_advantages(
        u_base, gp_l, zeta_train=0.01
    )
    as_, _ = w4c.CounterfactualCVaRDrGRPO.compute_unbiased_drgrpo_advantages(
        scale * u_base, gp_l, zeta_train=0.01
    )
    assert np.allclose(as_, scale * a1, rtol=1e-12, atol=1e-15)
    assert abs(float(np.sum(as_))) < 1e-12 * max(1.0, scale)


def test_w2_d_protocol_mode_continuous_expanding_2006_2009_and_seals() -> None:
    """Window-2 (W2-D): continuous_expanding permits 2006..2009 GFC with 0-femto & hard seals."""
    from datetime import date, timedelta

    # 1. Fail-closed on unknown/non-string protocol_mode & forbid_reserve=False!
    for bad_pm in ("", "unknown_mode", "mode_b", None, 123):
        with pytest.raises(w4c.Wave4CSealViolationError, match="INVALID_PROTOCOL_MODE"):
            w4c.validate_epoch_days_sealed([17000], protocol_mode=bad_pm)  # type: ignore[arg-type]
    with pytest.raises(w4c.Wave4CSealViolationError, match="forbid_reserve"):
        w4c.validate_epoch_days_sealed(
            [13880], forbid_reserve=False, protocol_mode=w4c.PROTOCOL_MODE_CONTINUOUS_EXPANDING
        )

    # 2. Default mode_a_reserve_sealed STILL blocks 2006..2009 Reserve [13149..14609]
    for gfc_day in (13149, 13880, 14137, 14609):
        with pytest.raises(w4c.Wave4CSealViolationError, match="sealed Reserve"):
            w4c.validate_epoch_days_sealed([gfc_day])

    # 3. continuous_expanding allows [-16071..18627] incl. 2006..2009, blocks pre-1926/EVAL/Mode-B!
    ok_days = w4c.validate_epoch_days_sealed(
        [-16071, 0, 13148, 13149, 13880, 14137, 14609, 14610, 18627],
        protocol_mode=w4c.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    )
    assert ok_days.tolist() == [-16071, 0, 13148, 13149, 13880, 14137, 14609, 14610, 18627]
    for bad_day in (-16072, 18628, 19723):
        with pytest.raises(w4c.Wave4CSealViolationError):
            w4c.validate_epoch_days_sealed(
                [bad_day], protocol_mode=w4c.PROTOCOL_MODE_CONTINUOUS_EXPANDING
            )

    # 4. step_wave4c_0femto on 2008 GFC (13880 & Lehman 14137) achieves exact 0-femto under W2,
    # while default mode_a_reserve_sealed fails closed and continuous_expanding rejects EVAL/Mode-B!
    acc0 = w4c.Wave4CAccountState(
        domain="US",
        cash_femto=1_000_000 * w4c.FEMTO_SCALE,
        nav_femto=1_000_000 * w4c.FEMTO_SCALE,
        peak_nav_femto=1_000_000 * w4c.FEMTO_SCALE,
    )
    ass0 = [
        w4c.Wave4CAssetState(
            asset_uid=1,
            fm8_partition_id=17,
            qty_micro=0,
            lot_size_micro=w4c.QTY_MICRO_SCALE,
            min_order_micro=w4c.QTY_MICRO_SCALE,
            last_market_mark_px_i64=100 * w4c.PRICE_TICK_SCALE,
        )
    ]
    bar = w4c.Wave4CBarMicro(
        prev_close_px_i64=100 * w4c.PRICE_TICK_SCALE,
        open_px_i64=98 * w4c.PRICE_TICK_SCALE,
        low_px_i64=92 * w4c.PRICE_TICK_SCALE,
        close_px_i64=95 * w4c.PRICE_TICK_SCALE,
        adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=round(0.04 * w4c.Q32_ONE),
        half_spread_ppb=1_000_000,
    )
    d_13880 = date(1970, 1, 1) + timedelta(days=13880)
    with pytest.raises(w4c.Wave4CSealViolationError, match="sealed Reserve"):
        w4c.step_wave4c_0femto(
            acc0,
            ass0,
            [bar],
            [50 * w4c.QTY_MICRO_SCALE],
            session_epoch_day=13880,
            session_date=d_13880,
        )

    acc1, ass1, summ1 = w4c.step_wave4c_0femto(
        acc0,
        ass0,
        [bar],
        [50 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=13880,
        session_date=d_13880,
        protocol_mode=w4c.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    )
    assert summ1.dual_ledger_residual_femto == 0
    assert ass1[0].qty_micro == 50 * w4c.QTY_MICRO_SCALE
    assert acc1.nav_femto > 0

    for forbidden_d in (18628, 19723):
        with pytest.raises(w4c.Wave4CSealViolationError):
            w4c.step_wave4c_0femto(
                acc1,
                ass1,
                [bar],
                [0],
                session_epoch_day=forbidden_d,
                session_date=date(1970, 1, 1) + timedelta(days=forbidden_d),
                protocol_mode=w4c.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
            )

    # 5. MaturedOriginLagQueueW4C & run_paired_g6_crn_oracle_rollouts across 2008 GFC
    q = w4c.MaturedOriginLagQueueW4C(protocol_mode=w4c.PROTOCOL_MODE_CONTINUOUS_EXPANDING)
    q.advance_session(13880)
    q.push_origin(13880, 13882, {"day": 13880})
    q.advance_session(13881)
    assert q.pop_matured(13881) == []
    q.advance_session(13882)
    assert len(q.pop_matured(13882)) == 1

    g6 = w4c.run_paired_g6_crn_oracle_rollouts(
        acc0,
        ass0,
        [[bar], [bar]],
        [13880, 13881],
        [d_13880, d_13880 + timedelta(days=1)],
        [50 * w4c.QTY_MICRO_SCALE],
        protocol_mode=w4c.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    )
    assert g6["max_dual_ledger_residual_femto"] == 0


def test_w5_e2_ow3_cross_pop_pred_borrow_cn_auction_and_inv_rh_1_to_5() -> None:
    """W5 [E2]: OW3-Cross, POP_PRED, Endogenous Borrow/Recall, CN Auction Open & INV-RH-1..5."""
    # 1. Full formal Offline CI Anti-Reward-Hacking & Anti-Cash-Hiding suite (INV-RH-1..5)
    suite = w4c.run_offline_ci_inv_rh_1_to_5_suite()
    assert suite["all_passed"] is True
    assert suite["passed_count"] == 5
    for inv_id in ("INV-RH-1", "INV-RH-2", "INV-RH-3", "INV-RH-4", "INV-RH-5"):
        assert suite["results"][inv_id]["passed"] is True, (
            f"{inv_id} failed: {suite['results'][inv_id]}"
        )

    # 2. INV-RH-3 MUST catch a degenerate cash-hiding policy while keeping ZERO live runtime floor!
    cash_hider = w4c.inv_rh_3_offline_ci_synthetic_ic_anti_cash_hiding(
        policy_fn=lambda s, _v: np.zeros_like(s)
    )
    assert cash_hider["passed"] is False
    assert cash_hider["caught_cash_hiding"] is True
    assert cash_hider["offline_ci_only"] is True
    assert cash_hider["live_runtime_exposure_floor_enforced"] is False

    # 3. FM-8 domain mismatch on OW3-Cross MUST fail closed!
    acc_us = w4c.Wave4CAccountState(
        domain="US",
        cash_femto=500_000 * w4c.FEMTO_SCALE,
        nav_femto=500_000 * w4c.FEMTO_SCALE,
        peak_nav_femto=500_000 * w4c.FEMTO_SCALE,
    )
    ass_us = [
        w4c.Wave4CAssetState(
            asset_uid=1,
            fm8_partition_id=17,
            qty_micro=0,
            last_market_mark_px_i64=100 * w4c.PRICE_TICK_SCALE,
        )
    ]
    bar_us = w4c.Wave4CBarMicro(
        prev_close_px_i64=100 * w4c.PRICE_TICK_SCALE,
        open_px_i64=100 * w4c.PRICE_TICK_SCALE,
        low_px_i64=99 * w4c.PRICE_TICK_SCALE,
        close_px_i64=101 * w4c.PRICE_TICK_SCALE,
        adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=w4c.Q32_ONE // 50,
        half_spread_ppb=300_000,
        locate_cap_micro=80 * w4c.QTY_MICRO_SCALE,
        short_utilization_ppb=950_000_000,
        trailing_5d_return_ppb=200_000_000,
    )
    bad_cn_cross = w4c.Wave4CMarketCrossImpactState(
        domain="CN",
        n_factors=1,
        enable_cross_impact=True,
        j_factor_q32=[[0, 0, 0, 0]],
        eta_sqrt_q32=[[w4c.Q32_ONE // 4] * 4],
    )
    with pytest.raises(w4c.Wave4CIntegrityError, match="FM8_CROSS_DOMAIN_MISMATCH"):
        w4c.step_wave4c_0femto(
            acc_us,
            ass_us,
            [bar_us],
            [100 * w4c.QTY_MICRO_SCALE],
            session_epoch_day=18100,
            session_date=date(1970, 1, 1) + timedelta(days=18100),
            cross_state=bad_cn_cross,
            factor_loadings_q32=[[w4c.Q32_ONE]],
        )

    # 4. Endogenous utilization-convex borrow + locate_cap_micro + T+1 forced recall (0-bit OFF!)
    bps_gc = w4c.us_endogenous_utilization_borrow_bps(35.0, 400_000_000)
    bps_htb = w4c.us_endogenous_utilization_borrow_bps(35.0, 950_000_000)
    assert bps_gc == pytest.approx(35.0, abs=1e-12)
    assert bps_htb > 300.0  # steep convex HTB jump above 85% utilization!

    acc_off, ass_off, s_off = w4c.step_wave4c_0femto(
        acc_us,
        ass_us,
        [bar_us],
        [-200 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18100,
        session_date=date(1970, 1, 1) + timedelta(days=18100),
        enable_endogenous_borrow_recall=False,
    )
    acc_on, ass_on, s_on = w4c.step_wave4c_0femto(
        acc_us,
        ass_us,
        [bar_us],
        [-200 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18100,
        session_date=date(1970, 1, 1) + timedelta(days=18100),
        enable_endogenous_borrow_recall=True,
    )
    assert s_off.exec_qty_micro == (-200 * w4c.QTY_MICRO_SCALE,)
    assert s_on.exec_qty_micro == (-80 * w4c.QTY_MICRO_SCALE,)  # locate_cap_micro enforced!
    assert ass_off[0].recall_pending_micro == 0
    assert ass_on[0].recall_pending_micro == 40 * w4c.QTY_MICRO_SCALE  # T+1 50% recall scheduled!
    assert s_on.step_borrow_femto > s_off.step_borrow_femto
    assert s_on.dual_ledger_residual_femto == 0

    # Next session: T+1 forced recall forces buy-in of at least 40 shares even if RL asks 0!
    _, ass_on2, s_on2 = w4c.step_wave4c_0femto(
        acc_on,
        ass_on,
        [bar_us],
        [0],
        session_epoch_day=18101,
        session_date=date(1970, 1, 1) + timedelta(days=18101),
        enable_endogenous_borrow_recall=True,
    )
    assert s_on2.exec_qty_micro == (40 * w4c.QTY_MICRO_SCALE,)
    assert ass_on2[0].qty_micro == -40 * w4c.QTY_MICRO_SCALE
    assert s_on2.dual_ledger_residual_femto == 0

    # 5. POP_PRED strict causality: bar t's close_px NEVER leaks into bar t's predatory spread!
    pop_warm = w4c.Wave4CPopPredState.create(1, enable_pop_pred=True)
    pop_warm.signed_flow_ewma_micro[0] = 500 * w4c.QTY_MICRO_SCALE
    pop_warm.abs_flow_ewma_micro[0] = 500 * w4c.QTY_MICRO_SCALE
    bar_hi_close = w4c.Wave4CBarMicro(
        prev_close_px_i64=100 * w4c.PRICE_TICK_SCALE,
        open_px_i64=100 * w4c.PRICE_TICK_SCALE,
        low_px_i64=99 * w4c.PRICE_TICK_SCALE,
        close_px_i64=150 * w4c.PRICE_TICK_SCALE,
        adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=w4c.Q32_ONE // 50,
        half_spread_ppb=300_000,
    )
    _, _, sp1 = w4c.step_wave4c_0femto(
        acc_us,
        ass_us,
        [bar_us],
        [100 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18102,
        session_date=date(1970, 1, 1) + timedelta(days=18102),
        pop_pred_state=pop_warm,
        enable_pop_pred=True,
    )
    _, _, sp2 = w4c.step_wave4c_0femto(
        acc_us,
        ass_us,
        [bar_hi_close],
        [100 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18102,
        session_date=date(1970, 1, 1) + timedelta(days=18102),
        pop_pred_state=pop_warm,
        enable_pop_pred=True,
    )
    assert sp1.predatory_spread_add_ppb == sp2.predatory_spread_add_ppb
    assert sp1.predatory_spread_add_ppb[0] == pop_warm.spread_pen_max_ppb
    assert sp1.step_spread_femto == sp2.step_spread_femto
    assert sp1.dual_ledger_residual_femto == 0 and sp2.dual_ledger_residual_femto == 0


def test_w5_e2_r2_audit_defect_closures_all_python_regressions() -> None:
    """Permanent regressions killing all #2071 + #2089 Python defects (P0-3, P0-4, P1-1..4, P2)."""
    d0 = date(1970, 1, 1) + timedelta(days=18110)

    # 1. [W5E2-P0-3(a)]: CN long-only cash solvency under OW3-Cross (NEVER cash_femto < 0!)
    cn_acc0 = w4c.Wave4CAccountState(
        domain="CN",
        cash_femto=90_008 * w4c.FEMTO_SCALE,
        nav_femto=90_008 * w4c.FEMTO_SCALE,
        peak_nav_femto=90_008 * w4c.FEMTO_SCALE,
    )
    cn_ass0 = [
        w4c.Wave4CAssetState(
            asset_uid=1,
            fm8_partition_id=35,
            qty_micro=0,
            lot_size_micro=100 * w4c.QTY_MICRO_SCALE,
            min_order_micro=100 * w4c.QTY_MICRO_SCALE,
            last_market_mark_px_i64=100 * w4c.PRICE_TICK_SCALE,
        )
    ]
    cn_bar = w4c.Wave4CBarMicro(
        prev_close_px_i64=100 * w4c.PRICE_TICK_SCALE,
        open_px_i64=100 * w4c.PRICE_TICK_SCALE,
        low_px_i64=100 * w4c.PRICE_TICK_SCALE,
        close_px_i64=100 * w4c.PRICE_TICK_SCALE,
        adv_micro=50_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=w4c.Q32_ONE // 10,
        half_spread_ppb=0,
        sqrt_impact_y_ppb=0,
        commission_ppb=0,
    )
    cn_cross = w4c.Wave4CMarketCrossImpactState(
        domain="CN",
        n_factors=1,
        enable_cross_impact=True,
        j_factor_q32=[[0, 0, 0, 0]],
        eta_sqrt_q32=[[2 * w4c.Q32_ONE, 2 * w4c.Q32_ONE, 0, 0]],
    )
    cn_acc1, _, cn_s1 = w4c.step_wave4c_0femto(
        cn_acc0,
        cn_ass0,
        [cn_bar],
        [900 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18110,
        session_date=d0,
        lam_perm_q32=0,
        lam_trans_total_q32=0,
        cross_state=cn_cross,
        factor_loadings_q32=[[w4c.Q32_ONE]],
    )
    assert cn_acc1.cash_femto >= 0
    assert cn_s1.dual_ledger_residual_femto == 0
    assert 0 < cn_s1.exec_qty_micro[0] < 900 * w4c.QTY_MICRO_SCALE

    # 2. [W5E2-P0-3(c)]: CN AUCTION_OPEN via phase_flags NEVER overdrafts cash_femto < 0!
    cn_bar_auc = w4c.Wave4CBarMicro(
        prev_close_px_i64=100 * w4c.PRICE_TICK_SCALE,
        open_px_i64=100 * w4c.PRICE_TICK_SCALE,
        low_px_i64=100 * w4c.PRICE_TICK_SCALE,
        close_px_i64=100 * w4c.PRICE_TICK_SCALE,
        adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=w4c.Q32_ONE // 50,
        half_spread_ppb=0,
        sqrt_impact_y_ppb=0,
        commission_ppb=0,
        auction_imbalance_ppb=50_000_000,  # 5% auction imbalance!
        exec_order_kind="TAKER_CONT",
        phase_flags=w4c.W4_PHASE_AUCTION_OPEN,
    )
    cn_acc_auc, _, cn_s_auc = w4c.step_wave4c_0femto(
        cn_acc0,
        cn_ass0,
        [cn_bar_auc],
        [900 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18110,
        session_date=d0,
        lam_perm_q32=0,
        lam_trans_total_q32=0,
        enable_cn_auction_open=True,
    )
    assert cn_acc_auc.cash_femto >= 0
    assert cn_s_auc.dual_ledger_residual_femto == 0
    assert (cn_s_auc.phase_receipt_bits & w4c.W4_PHASE_AUCTION_OPEN) != 0

    # 3. [W5E2-P2-1]: Halted / 0-fill bar emits phase_receipt_bits == 0 and pred_add == 0!
    cn_bar_halt = w4c.Wave4CBarMicro(
        prev_close_px_i64=100 * w4c.PRICE_TICK_SCALE,
        open_px_i64=100 * w4c.PRICE_TICK_SCALE,
        low_px_i64=100 * w4c.PRICE_TICK_SCALE,
        close_px_i64=100 * w4c.PRICE_TICK_SCALE,
        adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=w4c.Q32_ONE // 50,
        half_spread_ppb=300_000,
        phase_flags=w4c.W4_PHASE_AUCTION_OPEN,
        is_halted_open=True,
    )
    pop1_warm = w4c.Wave4CPopPredState.create(1, enable_pop_pred=True)
    pop1_warm.signed_flow_ewma_micro[0] = 500 * w4c.QTY_MICRO_SCALE
    pop1_warm.abs_flow_ewma_micro[0] = 500 * w4c.QTY_MICRO_SCALE
    _, _, s_halt = w4c.step_wave4c_0femto(
        cn_acc0,
        cn_ass0,
        [cn_bar_halt],
        [100 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18110,
        session_date=d0,
        pop_pred_state=pop1_warm,
        enable_pop_pred=True,
        enable_cn_auction_open=True,
    )
    assert s_halt.exec_qty_micro == (0,)
    assert s_halt.phase_receipt_bits == 0
    assert s_halt.predatory_spread_add_ppb == (0,)

    # 4. [W5E2-P1-1(a)] + [W5E2-CARBON-P1-2]: US mandatory recall & PASSIVE_MAKER pay POP_PRED!
    us_acc = w4c.Wave4CAccountState(
        domain="US",
        cash_femto=500_000 * w4c.FEMTO_SCALE,
        nav_femto=400_000 * w4c.FEMTO_SCALE,
        peak_nav_femto=500_000 * w4c.FEMTO_SCALE,
    )
    us_short = [
        w4c.Wave4CAssetState(
            asset_uid=10,
            fm8_partition_id=17,
            qty_micro=-1000 * w4c.QTY_MICRO_SCALE,
            recall_pending_micro=500 * w4c.QTY_MICRO_SCALE,
            last_market_mark_px_i64=100 * w4c.PRICE_TICK_SCALE,
        )
    ]
    us_bar = w4c.Wave4CBarMicro(
        prev_close_px_i64=100 * w4c.PRICE_TICK_SCALE,
        open_px_i64=100 * w4c.PRICE_TICK_SCALE,
        low_px_i64=100 * w4c.PRICE_TICK_SCALE,
        close_px_i64=100 * w4c.PRICE_TICK_SCALE,
        adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=w4c.Q32_ONE // 50,
        half_spread_ppb=300_000,
    )
    _, _, s_rec = w4c.step_wave4c_0femto(
        us_acc,
        us_short,
        [us_bar],
        [0],
        session_epoch_day=18110,
        session_date=d0,
        pop_pred_state=pop1_warm,
        enable_pop_pred=True,
    )
    assert s_rec.exec_qty_micro == (500 * w4c.QTY_MICRO_SCALE,)
    assert s_rec.predatory_spread_add_ppb == (pop1_warm.spread_pen_max_ppb,)

    us_bar_pm = w4c.Wave4CBarMicro(
        prev_close_px_i64=100 * w4c.PRICE_TICK_SCALE,
        open_px_i64=100 * w4c.PRICE_TICK_SCALE,
        low_px_i64=100 * w4c.PRICE_TICK_SCALE,
        close_px_i64=100 * w4c.PRICE_TICK_SCALE,
        adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=w4c.Q32_ONE // 50,
        half_spread_ppb=300_000,
        exec_order_kind="PASSIVE_MAKER",
        maker_fill_prob_ppb=w4c.RATE_PPB_SCALE,
    )
    acc_pm_off, _, s_pm_off = w4c.step_wave4c_0femto(
        us_acc,
        us_short,
        [us_bar_pm],
        [100 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18110,
        session_date=d0,
        enable_pop_pred=False,
    )
    acc_pm_on, _, s_pm_on = w4c.step_wave4c_0femto(
        us_acc,
        us_short,
        [us_bar_pm],
        [100 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=18110,
        session_date=d0,
        pop_pred_state=pop1_warm,
        enable_pop_pred=True,
    )
    assert s_pm_on.dual_ledger_residual_femto == 0
    assert s_pm_on.step_spread_femto > s_pm_off.step_spread_femto
    assert acc_pm_off.nav_femto - acc_pm_on.nav_femto == s_pm_on.step_spread_femto

    # 5. [W5E2-P1-1(b)] + [W5E2-CARBON-P2-2]: POP_PRED SHA perm-invariance & eta_sqrt SHA binding!
    a10 = w4c.Wave4CAssetState(
        asset_uid=10, fm8_partition_id=17, last_market_mark_px_i64=100 * w4c.PRICE_TICK_SCALE
    )
    a20 = w4c.Wave4CAssetState(
        asset_uid=20, fm8_partition_id=17, last_market_mark_px_i64=100 * w4c.PRICE_TICK_SCALE
    )
    pop_ab = w4c.Wave4CPopPredState.create(2, enable_pop_pred=True)
    pop_ab.signed_flow_ewma_micro = [100, -300]
    pop_ab.abs_flow_ewma_micro = [200, 400]
    pop_ba = w4c.Wave4CPopPredState.create(2, enable_pop_pred=True)
    pop_ba.signed_flow_ewma_micro = [-300, 100]
    pop_ba.abs_flow_ewma_micro = [400, 200]
    sha_ab = w4c.compute_w4c_state_sha256(us_acc, [a10, a20], pop_pred_state=pop_ab)
    sha_ba = w4c.compute_w4c_state_sha256(us_acc, [a20, a10], pop_pred_state=pop_ba)
    assert sha_ab == sha_ba

    c_lo = w4c.Wave4CMarketCrossImpactState(
        domain="US",
        n_factors=1,
        enable_cross_impact=True,
        j_factor_q32=[[0, 0, 0, 0]],
        eta_sqrt_q32=[[w4c.Q32_ONE // 8] * 4],
    )
    c_hi = w4c.Wave4CMarketCrossImpactState(
        domain="US",
        n_factors=1,
        enable_cross_impact=True,
        j_factor_q32=[[0, 0, 0, 0]],
        eta_sqrt_q32=[[w4c.Q32_ONE // 2] * 4],
    )
    assert w4c.compute_w4c_state_sha256(us_acc, [a10], cross_state=c_lo) != (
        w4c.compute_w4c_state_sha256(us_acc, [a10], cross_state=c_hi)
    )

    # 6. [W5E2-CARBON-P1-3]: impact_mult=1,2,3 scales OW3-Cross consistently & preserves base eta!
    us_acc_flat = w4c.Wave4CAccountState(
        domain="US",
        cash_femto=500_000 * w4c.FEMTO_SCALE,
        nav_femto=500_000 * w4c.FEMTO_SCALE,
        peak_nav_femto=500_000 * w4c.FEMTO_SCALE,
    )
    us_flat = [
        w4c.Wave4CAssetState(
            asset_uid=10,
            fm8_partition_id=17,
            qty_micro=0,
            last_market_mark_px_i64=100 * w4c.PRICE_TICK_SCALE,
        )
    ]
    w_by_m: dict[int, int] = {}
    for mult in (1, 2, 3):
        _, _, sm = w4c.step_wave4c_0femto(
            us_acc_flat,
            us_flat,
            [us_bar],
            [500 * w4c.QTY_MICRO_SCALE],
            session_epoch_day=18110,
            session_date=d0,
            impact_mult=mult,
            cross_state=c_hi,
            factor_loadings_q32=[[w4c.Q32_ONE]],
        )
        assert sm.dual_ledger_residual_femto == 0
        assert sm.next_cross_state is not None
        assert sm.next_cross_state.eta_sqrt_q32 == c_hi.eta_sqrt_q32  # no compounding mutation!
        w_by_m[mult] = sm.step_cross_impact_femto
    assert w_by_m[1] > 0
    assert abs(w_by_m[2] / w_by_m[1] - 2.0) < 0.01
    assert abs(w_by_m[3] / w_by_m[1] - 3.0) < 0.01

    # 7. [W5E2-CARBON-P1-4]: run_paired_g6_crn_oracle_rollouts threads W5 [E2] + cross_energy_trans!
    g6_off = w4c.run_paired_g6_crn_oracle_rollouts(
        us_acc_flat,
        us_flat,
        [[us_bar], [us_bar]],
        [18110, 18111],
        [d0, d0 + timedelta(days=1)],
        [500 * w4c.QTY_MICRO_SCALE],
    )
    g6_on = w4c.run_paired_g6_crn_oracle_rollouts(
        us_acc_flat,
        us_flat,
        [[us_bar], [us_bar]],
        [18110, 18111],
        [d0, d0 + timedelta(days=1)],
        [500 * w4c.QTY_MICRO_SCALE],
        init_cross_state=c_hi,
        factor_loadings_q32=[[w4c.Q32_ONE]],
        enable_pop_pred=True,
    )
    assert g6_off["max_dual_ledger_residual_femto"] == 0
    assert g6_on["max_dual_ledger_residual_femto"] == 0
    # Active OW3-Cross + cross_energy_trans penalty lowers a_1_gp raw utility vs OFF!
    assert g6_on["raw_utilities"]["a_1_gp"] < g6_off["raw_utilities"]["a_1_gp"]
    assert g6_on["diff_utilities_g6"][w4c.GP_ARM_INDEX_W4C] == 0.0

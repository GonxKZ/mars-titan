#!/usr/bin/env python3
"""Permanent verification test suite for Wave 4F Multi-Agent Institutional RL Arena."""

from __future__ import annotations

import ast
import dataclasses
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from mars_titan.v15.rl_worlds import (
    wave4f_multiagent_institutional_rl_arena_5families as w4f,
)

PROD_PATH = Path(w4f.__file__).resolve()


@pytest.fixture(scope="module")
def shared_accel():
    """Shared compiled C++20 accelerator to avoid redundant compilations across tests."""
    from mars_titan.v15.rl_worlds import wave4c_native_cpp20_bridge as w4cb

    acc = w4cb.Wave4CNativeAccelerator(
        enabled=True,
        build_mode="release",
        verify_pins=True,
    )
    try:
        yield acc
    finally:
        acc.close()


# ---------------------------------------------------------------------------
# Test 00: AST Hygiene, Upstream SHA-256 Pins & 7 Non-Vacuous Z3 SMT Theorems
# ---------------------------------------------------------------------------


def test_00_hygiene_upstream_pins_and_7_z3_theorems() -> None:
    src = PROD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(PROD_PATH))

    # Zero bare asserts in production code
    assert_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert len(assert_nodes) == 0, f"Bare assert found in prod: {len(assert_nodes)}"

    # Zero banned low-precision or nondeterministic atomic tokens in prod
    for forbidden in (
        "torch.float16",
        "torch.bfloat16",
        "np.float16",
        ".scatter_add_(",
        ".index_add_(",
    ):
        assert forbidden not in src, f"Forbidden token in prod: {forbidden}"

    # Zero banned cloud provider tokens in prod (constructed via concatenation -> 0 hits in test!)
    lower_src = src.lower()
    banned_cloud = (
        "run" + "pod",
        "vast" + ".ai",
        "vast" + "ai",
        "lambda_" + "labs",
        "sage" + "maker",
        "vertex" + "_ai",
        "co" + "lab",
        "ka" + "ggle",
        "light" + "ning",
        "paper" + "space",
        "azure" + "ml",
        "bed" + "rock",
    )
    for cloud_tok in banned_cloud:
        assert cloud_tok not in lower_src, f"Banned cloud token in prod: {cloud_tok}"

    # Verify all 6 promoted upstream SHA-256 pins
    verified = w4f.verify_wave4f_upstream_pins()
    assert len(verified) == len(w4f.PINNED_W4F_UPSTREAM) == 6
    with pytest.raises(w4f.Wave4FSealError, match="UPSTREAM_PIN_MISMATCH"):
        w4f.verify_wave4f_upstream_pins(
            expected_pins={
                "tampered": ("native/src/wave4c_native_cpp20_accel.cpp", "0" * 64),
            }
        )

    # Verify all 7 non-vacuous Z3 SMT formal theorems
    z3_res = w4f.verify_wave4f_z3_theorems()
    assert len(z3_res) == 7
    expected_theorems = (
        "T1_0FEMTO_LEDGER_CONSERVATION",
        "T2_MULTIAGENT_ORDERFLOW_CONSERVATION",
        "T3_CN_T1_AND_PRICE_LIMIT_LOCK",
        "T4_US_SSR_UPTICK_AND_ADV_CAP",
        "T5_ANTI_CASH_HIDING_AND_TRUNCATION_DUMP",
        "T6_WHITE_NOISE_KKT_DEADZONE_ZERO_TURNOVER",
        "T7_MODE_A_RESERVE_BRIDGE_AND_CNY_FX_UNIT_SEAL",
    )
    for tname in expected_theorems:
        assert tname in z3_res
        assert z3_res[tname]["non_vacuous"] == "sat"
        assert z3_res[tname]["soundness"] == "unsat"
        assert z3_res[tname]["proved"] is True


# ---------------------------------------------------------------------------
# Test 01: Priority-Zero Seals, 42/42 Firewall, FM-8, #1934, RNG & Identity
# ---------------------------------------------------------------------------


def test_01_seals_firewall_fm8_precision_rng_and_reversible_identity() -> None:
    # 42 hostile paths MUST ALL be rejected fail-closed!
    hostile_paths = [
        "",
        "   ",
        " data/train.parquet",
        "data/train.parquet ",
        "data/mode_b/prices.parquet",
        "data/mode-b/prices.parquet",
        "data/modeb/prices.parquet",
        "data/m%6fde_b/prices.parquet",
        "data/tier-b/x.parquet",
        "data/tier_b/x.parquet",
        "data/tierb/x.parquet",
        "data/tier-c/x.parquet",
        "data/tier_c/x.parquet",
        "data/tierc/x.parquet",
        "data/eval/prices.parquet",
        "data/ev%61l/prices.parquet",
        "data/2021evalv2.parquet",
        "data/1999testv2.parquet",
        "data/2024holdout.parquet",
        "data/2006_reserve.parquet",
        "data/2007_crisis.parquet",
        "data/2008_gfc.parquet",
        "data/2009_rebound.parquet",
        "data/2021_oos.parquet",
        "data/2022_crypto.parquet",
        "data/2024_live.parquet",
        "data/./train.parquet",
        "data/../secret.parquet",
        "data/%2e/train.parquet",
        "data/%2e%2e/train.parquet",
        "data/%252e%252e/train.parquet",
        "data/%ZZbad.parquet",
        "data/éval.parquet",
        "data/e\u0301val.parquet",
        "data/\u200btrain.parquet",
        "data/%e2%80%8btrain.parquet",
        "data/train\x7f.parquet",
        "data/train\x00.parquet",
        "data/train\n.parquet",
        "data/static_gics.parquet",
        "data/static-sic.parquet",
        "data/price_raw.parquet",
        "data/rescued_fp32.parquet",
        "data/session_rescued.parquet",
        "data/post-2021/train.parquet",
        "data/optionmetrics_us.parquet",
        "data/polygon_bars.parquet",
        "data/taq_ticks.parquet",
        "data/mode2019b/train.parquet",
        "data/scaler_train.json",
        "data/scaler-train.json",
        "data/scalertrain.json",
        "data/~gonzalo/panel.parquet",
        "data/~root/secret.parquet",
        "data/%7e/secret.parquet",
        "data/intraday_10tf_v2/bars.parquet",
        "data/intraday/10tf/bars.parquet",
        "data/intraday_traj/bars.parquet",
        "data/omni_5fam/panel.parquet",
        "data/post_2020/prices.parquet",
        "data/oos/prices.parquet",
        "data/oos_split/prices.parquet",
        "data/val_split/prices.parquet",
        "data/validation_split/prices.parquet",
        "data/test_split/prices.parquet",
        "data/test_set/prices.parquet",
        "data/test_2020/prices.parquet",
        "data/2020_test/prices.parquet",
        "/etc/passwd",
        "C:/Users/secret/train.parquet",
        "C:\\secret\\train.parquet",
        "data/finra_short.parquet",
        "data/quantmind_bars.parquet",
        "data/bloomberg_bars.parquet",
        "data/refinitiv_bars.parquet",
        "data/databento_bars.parquet",
        "data/compustat_bars.parquet",
        "data/crsp_bars.parquet",
        "data/wrds_bars.parquet",
        "data/sec_edgar_bars.parquet",
        "scripts/" + "co" + "lab_runner.py",
        "~/secret/train.parquet",
        "~root/secret/train.parquet",
        "%7e/secret/train.parquet",
        "data//double_slash.parquet",
        "data/20240102_bars.parquet",
        "data/20251231_bars.parquet",
        "data/20080915_lehman.parquet",
        "data/202101_bars.parquet",
        "data/day_19723.parquet",
        "data/day_18628.parquet",
        "data/day_13149.parquet",
        "data/day_14000.parquet",
        "data/day_14609.parquet",
        "data/scaler_fit/us.parquet",
        "data/train_scaler/us.parquet",
        "data/global_scaler.pkl",
        "data/blind_set.parquet",
        "data/final_test.parquet",
        "data/" + "ka" + "ggle/bars.parquet",
        "data/" + "vast" + "ai/bars.parquet",
        "data/" + "light" + "ning/bars.parquet",
        "data/" + "paper" + "space/bars.parquet",
        "data/" + "azure" + "ml/bars.parquet",
        "data/" + "bed" + "rock/bars.parquet",
        "data/factset_bars.parquet",
        "data/tiingo_bars.parquet",
        "data/yfinance_bars.parquet",
        "data/yahoo_bars.parquet",
        "data/alpha_vantage_bars.parquet",
        "data/alphavantage_bars.parquet",
        "data/quandl_bars.parquet",
        "data/iqfeed_bars.parquet",
        "data/" + "lob" + "ster_bars.parquet",
        "data/intrinio_bars.parquet",
        "data/eodhd_bars.parquet",
        "data/tushare_bars.parquet",
        "data/akshare_bars.parquet",
        "data/wind_bars.parquet",
        "data/csmar_bars.parquet",
        "data/jqdata_bars.parquet",
        "data/ricequant_bars.parquet",
    ]
    assert len(hostile_paths) >= 115
    for hp in hostile_paths:
        with pytest.raises(w4f.Wave4FSealError):
            w4f.validate_mode_a_source_path_4f(hp)

    # Clean Mode-A paths MUST pass (0 false positives!)
    for clean in (
        "data/1999_ds1_us_equities.parquet",
        "data/2015_cn_a_shares_dev.parquet",
        "data/2020_mode_a_train.parquet",
        "data/20201231_mode_a_bars.parquet",
        "data/day_18000.parquet",
        "data/window_2019_dev.parquet",
        "data/test_2017_cal.parquet",
        "data/backtest_2019_dev.parquet",
    ):
        assert w4f.validate_mode_a_source_path_4f(clean) == clean

    # Mode-A temporal seal & Reserve-bridging rejection
    for bad_day in (-16072, 13149, 14000, 14609, 18628, 19121, 19723, True):
        with pytest.raises((w4f.Wave4FTemporalSealError, w4f.Wave4FContractError)):
            w4f.validate_mode_a_day_scalar_4f(bad_day)
    for bridge_seq in ([13148, 14610], [13140, 14620], [11000, 13148, 14610, 18000]):
        with pytest.raises(w4f.Wave4FTemporalSealError, match="RESERVE_BRIDGING"):
            w4f.validate_mode_a_days_1d_4f(np.asarray(bridge_seq, dtype=np.int64))
    with pytest.raises(w4f.Wave4FTemporalSealError, match="RESERVE_BRIDGING"):
        w4f.validate_mode_a_pair_4f(13148, 14610)
    d_pre = w4f.validate_mode_a_days_1d_4f(np.asarray([-16071, 13148], dtype=np.int64))
    assert d_pre.size == 2
    d_post = w4f.validate_mode_a_days_1d_4f(np.asarray([14610, 18627], dtype=np.int64))
    assert d_post.size == 2

    # Canonical FM-8 codes (and explicit rejection of illegal 71, 0, 99 & cross-domain mix)
    assert w4f.FM8_LEGAL_CODES == (17, 18, 22, 23, 35, 38, 39, 52, 53)
    for bad_fm8 in ([71, 52], [0, 17], [99, 35]):
        with pytest.raises(w4f.Wave4FSealError, match="ILLEGAL_FM8_CODE"):
            w4f.validate_fm8_domain_ids_4f(bad_fm8)
    with pytest.raises(w4f.Wave4FSealError, match="CROSS_DOMAIN_FM8"):
        w4f.validate_fm8_domain_ids_4f([17, 35], domain="US")
    with pytest.raises(w4f.Wave4FSealError, match="CROSS_DOMAIN_FM8"):
        w4f.validate_fm8_domain_ids_4f([52, 35], domain="CN")

    # #419 Standalone family isolation
    for bad_fam in ("F1+F2", "ensemble", "all", "F6", 1):
        with pytest.raises(w4f.Wave4FSealError, match="FAMILY_419"):
            w4f.Wave4FConfig(family=bad_fam)  # type: ignore[arg-type]

    # Config.__post_init__ -> validate() fires EVEN when enabled=False!
    with pytest.raises(w4f.Wave4FContractError):
        w4f.Wave4FConfig(enabled=False, action_dim=1)
    with pytest.raises(w4f.Wave4FContractError):
        w4f.Wave4FConfig(enabled=False, fx_cny_per_usd=1.0)

    # Arbitrary non-power-of-2 scale configs validate cleanly
    big_cfg = w4f.Wave4FConfig(
        family="F5",
        domain="US",
        action_dim=15300,
        state_dim=5128,
        hidden_dim=1536,
        verify_pins=False,
    )
    assert big_cfg.action_dim == 15300

    # #1934 Precision rejection on low-precision/complex/MaskedArray scalars, arrays, tensors & mods
    with pytest.raises(w4f.Wave4FContractError):
        w4f.require_strict_float(np.dtype("float16").type(1.5), "fp16_scalar")
    with pytest.raises(w4f.Wave4FContractError):
        w4f.require_strict_float(np.complex64(1.0 + 0j), "c64_scalar")
    lowp_np = np.ones((4,), dtype=np.dtype("float16"))
    with pytest.raises(w4f.Wave4FPrecisionError):
        w4f.validate_strict_fp32_fp64_array_4f(lowp_np, "lowp_np")
    ma_nan = np.ma.array([1.0, float("nan")], mask=[False, True], dtype=np.float32)
    with pytest.raises(w4f.Wave4FPrecisionError):
        w4f.validate_strict_fp32_fp64_array_4f(ma_nan, "ma_nan")
    ma_days = np.ma.array([18000, 18001], mask=[False, True], dtype=np.int64)
    with pytest.raises(w4f.Wave4FPrecisionError):
        w4f.validate_mode_a_days_1d_4f(ma_days)
    with pytest.raises(w4f.Wave4FPrecisionError):
        w4f.validate_fm8_domain_ids_4f(np.ma.array([17, 18], mask=[False, True]))
    lowp_t = torch.ones((4,), dtype=torch.bfloat16)
    with pytest.raises(w4f.Wave4FPrecisionError):
        w4f.validate_strict_fp32_fp64_tensor_4f(lowp_t, "lowp_t")
    cplx_t = torch.ones((4,), dtype=torch.complex64)
    with pytest.raises(w4f.Wave4FPrecisionError):
        w4f.validate_strict_fp32_fp64_tensor_4f(cplx_t, "cplx_t")

    class _ComplexMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones((2,), dtype=torch.complex64))

    with pytest.raises(w4f.Wave4FPrecisionError):
        w4f.validate_module_strict_fp32_fp64_4f(_ComplexMod(), "complex_mod")

    # Reversible enabled=False => 0-ULP -0.0 identity AFTER full validation + single-attach/#419
    neg_zero_t = torch.tensor([-0.0, 0.0, 1.5, -2.25], dtype=torch.float64)
    cfg_off = w4f.Wave4FConfig(
        family="F1", domain="US", action_dim=4, enabled=False, verify_pins=False
    )
    mod_off = w4f.Wave4FArenaModule(cfg_off)
    out_off = mod_off(neg_zero_t, torch.ones_like(neg_zero_t))
    assert torch.equal(out_off, neg_zero_t)
    assert torch.equal(torch.signbit(out_off), torch.signbit(neg_zero_t))
    # Pre-enabled=False validation MUST still reject low-prec delta, NaN delta & shape broadcast!
    with pytest.raises(w4f.Wave4FPrecisionError):
        mod_off(neg_zero_t, torch.ones((4,), dtype=torch.bfloat16))
    with pytest.raises(w4f.Wave4FContractError, match="SHAPE_BROADCAST_FORBIDDEN"):
        mod_off(
            torch.ones((4, 1), dtype=torch.float64),
            torch.ones((1, 4), dtype=torch.float64),
        )

    # CausalMultiAgentEcosystem4F(cfg_off) MUST validate inputs even when enabled=False!
    eco_off = w4f.CausalMultiAgentEcosystem4F(cfg_off)
    st_off = w4f.MultiAgentEcosystemState4F.initialize([100 * w4f.PRICE_TICK_SCALE] * 4)
    with pytest.raises(w4f.Wave4FContractError):
        eco_off.compute_pretrade_quotes(
            st_off,
            prev_close_px_i64=[-999] * 4,
            open_px_i64=[0] * 4,
            adv_micro=[0] * 4,
            sigma_q32=[-1] * 4,
            is_halted_open=[False] * 4,
            delisted=[False] * 4,
        )

    base_model = nn.Linear(4, 4, dtype=torch.float32)
    h1 = w4f.attach_wave4f_arena(base_model, cfg_off)
    assert h1.is_attached
    with pytest.raises(w4f.Wave4FSealError, match="DOUBLE_ATTACH_FORBIDDEN"):
        w4f.attach_wave4f_arena(base_model, cfg_off)
    # Distinct attach_attr_name MUST still be blocked by canonical single-attach sentinel!
    cfg_f2_alt = w4f.Wave4FConfig(
        family="F2",
        domain="US",
        action_dim=4,
        enabled=False,
        verify_pins=False,
        attach_attr_name="_alt_f2_handle",
    )
    with pytest.raises(w4f.Wave4FSealError, match="DOUBLE_ATTACH_FORBIDDEN"):
        w4f.attach_wave4f_arena(base_model, cfg_f2_alt)
    h1.remove()
    assert not h1.is_attached
    h1.remove()  # Idempotent!

    # Host #419 family mismatch MUST fail closed on attach!
    class _HostF2(nn.Module):
        family = "F2"

        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4, dtype=torch.float32)

    with pytest.raises(w4f.Wave4FSealError, match="HOST_FAMILY_419_MISMATCH"):
        w4f.attach_wave4f_arena(_HostF2(), cfg_off)

    bad_model = nn.Linear(4, 4).to(dtype=torch.bfloat16)
    with pytest.raises(w4f.Wave4FPrecisionError):
        w4f.attach_wave4f_arena(bad_model, cfg_off)

    # Direct M10 witness: _strict_fp32_autocast_off disables ambient CPU autocast(bfloat16)
    lin_f32 = nn.Linear(4, 4, dtype=torch.float32)
    x_f32 = torch.ones((2, 4), dtype=torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        assert torch.is_autocast_enabled("cpu")
        with w4f._strict_fp32_autocast_off():
            assert not torch.is_autocast_enabled("cpu")
            assert lin_f32(x_f32).dtype == torch.float32

    # fork_rng init isolation + ambient autocast(bfloat16) 0-ULP bit-identity
    torch_rng_before = torch.get_rng_state().clone()
    np_rng_before = np.random.get_state()[1].copy()
    cfg_on = w4f.Wave4FConfig(family="F3", domain="US", action_dim=6, verify_pins=False)
    pol = w4f.StandaloneFamilyArenaPolicy4F(cfg_on)
    assert torch.equal(torch_rng_before, torch.get_rng_state())
    assert np.array_equal(np_rng_before, np.random.get_state()[1])

    kwargs = {
        "stage": "PRE_SFT_SPEC_RL",
        "alpha_t": np.linspace(-0.02, 0.02, 6, dtype=np.float64),
        "sigma_t": np.full((6,), 0.015, dtype=np.float64),
        "w_live": np.zeros((6,), dtype=np.float64),
        "valid_mask": np.ones((6,), dtype=np.bool_),
        "halt_mask": np.zeros((6,), dtype=np.bool_),
        "adv_usd_t": np.full((6,), 5e6, dtype=np.float64),
        "nav_usd": 1_000_000.0,
        "drawdown_cur": 0.02,
        "ic_shrink": 0.8,
        "step_frac": 0.5,
    }
    res_plain = pol.propose_target_weights(**kwargs)["w_target"]
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        res_auto = pol.propose_target_weights(**kwargs)["w_target"]
    assert np.array_equal(res_plain.view(np.uint64), res_auto.view(np.uint64))

    # enabled=False policy validates ALL args/shapes/scalars AND preserves -0.0 bit-exact!
    pol_off = w4f.StandaloneFamilyArenaPolicy4F(cfg_off)
    w_neg0 = np.array([-0.0, 0.0, 0.1, -0.1], dtype=np.float64)
    with pytest.raises(w4f.Wave4FContractError):
        pol_off.propose_target_weights(
            stage="PRE_SFT_SPEC_RL",
            alpha_t=np.ones((99,), dtype=np.float64),
            sigma_t=np.full((4,), 0.02, dtype=np.float64),
            w_live=w_neg0,
            valid_mask=np.ones((4,), dtype=np.bool_),
            halt_mask=np.zeros((4,), dtype=np.bool_),
            adv_usd_t=np.full((4,), 1e7, dtype=np.float64),
            nav_usd=-12345.0,
            drawdown_cur=float("nan"),
            ic_shrink=float("nan"),
            step_frac=999.0,
        )
    out_w_off = pol_off.propose_target_weights(
        stage="PRE_SFT_SPEC_RL",
        alpha_t=np.full((4,), 0.05, dtype=np.float64),
        sigma_t=np.full((4,), 0.02, dtype=np.float64),
        w_live=w_neg0,
        valid_mask=np.ones((4,), dtype=np.bool_),
        halt_mask=np.zeros((4,), dtype=np.bool_),
        adv_usd_t=np.full((4,), 1e7, dtype=np.float64),
        nav_usd=1_000_000.0,
        drawdown_cur=0.0,
        ic_shrink=1.0,
        step_frac=0.5,
    )["w_target"]
    assert np.array_equal(out_w_off.view(np.uint64), w_neg0.view(np.uint64))

    # run_arena_episode_4f rejects float16 OHLC, bool adv_micro, and mismatched panel shapes!
    bad_panel = w4f.build_synthetic_alpha_panel_4f(
        domain="US",
        n_steps=10,
        n_assets=4,
        seed=9,
    )
    bad_cfg = w4f.Wave4FConfig(
        family="F1",
        domain="US",
        action_dim=4,
        verify_pins=False,
    )
    p_fp16 = dict(bad_panel)
    p_fp16["open_px_i64"] = np.ones((10, 4), dtype=np.dtype("float16"))
    with pytest.raises(w4f.Wave4FPrecisionError):
        w4f.run_arena_episode_4f(config=bad_cfg, panel=p_fp16)
    p_bool = dict(bad_panel)
    p_bool["adv_micro"] = np.ones((10, 4), dtype=np.bool_)
    with pytest.raises(w4f.Wave4FPrecisionError):
        w4f.run_arena_episode_4f(config=bad_cfg, panel=p_bool)
    p_shape = dict(bad_panel)
    p_shape["day_ints"] = np.arange(18000, 18050, dtype=np.int64)
    with pytest.raises(w4f.Wave4FContractError, match="PANEL_SHAPE_MISMATCH"):
        w4f.run_arena_episode_4f(config=bad_cfg, panel=p_shape)


# ---------------------------------------------------------------------------
# Test 02: Pillar 1 — 4 Causal Competing Agents & 0-ULP Causality Invariance
# ---------------------------------------------------------------------------


def test_02_pillar1_multiagent_causality_and_0_conservation(shared_accel) -> None:
    cfg = w4f.Wave4FConfig(
        family="F1",
        domain="US",
        action_dim=4,
        seed=77,
        verify_pins=False,
    )
    fm8 = np.asarray([17, 18, 22, 23], dtype=np.int64)
    t_len = 8
    days = np.asarray([18000 + t for t in range(t_len)], dtype=np.int64)
    p0 = 100 * w4f.PRICE_TICK_SCALE
    # Craft trajectory that activates MOM (breakout), MR (overshoot), LIQ (drawdown > 8%), & MM
    close_px = np.full((t_len, 4), p0, dtype=np.int64)
    close_px[1] = [104 * w4f.PRICE_TICK_SCALE, 95 * w4f.PRICE_TICK_SCALE, p0, p0]
    close_px[2] = [110 * w4f.PRICE_TICK_SCALE, 86 * w4f.PRICE_TICK_SCALE, p0, p0]
    close_px[3] = [114 * w4f.PRICE_TICK_SCALE, 78 * w4f.PRICE_TICK_SCALE, p0, p0]
    close_px[4] = [112 * w4f.PRICE_TICK_SCALE, 72 * w4f.PRICE_TICK_SCALE, p0, p0]
    close_px[5] = [108 * w4f.PRICE_TICK_SCALE, 70 * w4f.PRICE_TICK_SCALE, p0, p0]
    close_px[6] = [109 * w4f.PRICE_TICK_SCALE, 71 * w4f.PRICE_TICK_SCALE, p0, p0]
    close_px[7] = [110 * w4f.PRICE_TICK_SCALE, 72 * w4f.PRICE_TICK_SCALE, p0, p0]
    open_px = np.vstack([close_px[:1], close_px[:-1]])
    low_px = np.maximum(1, (np.minimum(open_px, close_px) * 98) // 100)
    adv = np.full((t_len, 4), 200_000 * w4f.QTY_MICRO_SCALE, dtype=np.int64)
    sig = np.full((t_len, 4), max(1, round(0.018 * w4f.Q32_ONE)), dtype=np.int64)

    def _run(c_arr: np.ndarray) -> list[w4f.ArenaStepReceipt4F]:
        o_arr = np.vstack([c_arr[:1], c_arr[:-1]])
        l_arr = np.maximum(1, (np.minimum(o_arr, c_arr) * 98) // 100)
        recs = []
        with w4f.Wave4FMultiAgentArena(
            cfg,
            fm8_partition_ids=fm8,
            init_close_px_i64=c_arr[0].tolist(),
            accel=shared_accel,
        ) as arena:
            for t in range(1, t_len):
                dq = [500 * w4f.QTY_MICRO_SCALE, -300 * w4f.QTY_MICRO_SCALE, 0, 0]
                recs.append(
                    arena.step(
                        day_int=int(days[t]),
                        prev_close_px_i64=c_arr[t - 1].tolist(),
                        open_px_i64=o_arr[t].tolist(),
                        low_px_i64=l_arr[t].tolist(),
                        close_px_i64=c_arr[t].tolist(),
                        adv_micro=adv[t].tolist(),
                        sigma_q32=sig[t].tolist(),
                        desired_delta_qty_micro=dq,
                    )
                )
        return recs

    recs_base = _run(close_px)
    # Every single step MUST achieve 0-femto ledger & 0-micro-share flow/inventory conservation!
    assert all(r.dual_ledger_residual_femto == 0 for r in recs_base)
    assert all(r.max_order_flow_residual_micro == 0 for r in recs_base)
    assert all(r.max_inventory_residual_micro == 0 for r in recs_base)
    # All 4 competing populations MUST actively fire during the breakout + drawdown trajectory!
    assert any(any(q != 0 for q in r.q_mm_micro) for r in recs_base)
    assert any(any(q != 0 for q in r.q_mom_micro) for r in recs_base)
    assert any(any(q < 0 for q in r.q_liq_micro) for r in recs_base)
    assert any(any(q != 0 for q in r.q_mr_micro) for r in recs_base)

    # Causality Test A: Mutate future bars t >= 5 by 5x -> steps 1..4 MUST be 0-ULP bit-identical!
    close_fut = close_px.copy()
    close_fut[5:] = close_fut[5:] * 5
    recs_fut = _run(close_fut)
    for k in range(4):
        assert recs_base[k] == recs_fut[k], f"Future mutation leaked into step {k}!"

    # Causality Test B: Mutate same-bar close_px[3] (keeping open_px[3] fixed) -> step 3
    # execution fills, fees, spread, impact, and competing flows MUST be 0-ULP bit-identical!
    with (
        w4f.Wave4FMultiAgentArena(
            cfg,
            fm8_partition_ids=fm8,
            init_close_px_i64=close_px[0].tolist(),
            accel=shared_accel,
        ) as a1,
        w4f.Wave4FMultiAgentArena(
            cfg,
            fm8_partition_ids=fm8,
            init_close_px_i64=close_px[0].tolist(),
            accel=shared_accel,
        ) as a2,
    ):
        for t in (1, 2):
            for ar in (a1, a2):
                ar.step(
                    day_int=int(days[t]),
                    prev_close_px_i64=close_px[t - 1].tolist(),
                    open_px_i64=open_px[t].tolist(),
                    low_px_i64=low_px[t].tolist(),
                    close_px_i64=close_px[t].tolist(),
                    adv_micro=adv[t].tolist(),
                    sigma_q32=sig[t].tolist(),
                    desired_delta_qty_micro=[
                        400 * w4f.QTY_MICRO_SCALE,
                        -200 * w4f.QTY_MICRO_SCALE,
                        0,
                        0,
                    ],
                )
        c3_mut = (close_px[3] * 3) // 2  # +50% close jump on step 3
        r3_a = a1.step(
            day_int=int(days[3]),
            prev_close_px_i64=close_px[2].tolist(),
            open_px_i64=open_px[3].tolist(),
            low_px_i64=low_px[3].tolist(),
            close_px_i64=close_px[3].tolist(),
            adv_micro=adv[3].tolist(),
            sigma_q32=sig[3].tolist(),
            desired_delta_qty_micro=[
                400 * w4f.QTY_MICRO_SCALE,
                -200 * w4f.QTY_MICRO_SCALE,
                0,
                0,
            ],
        )
        r3_b = a2.step(
            day_int=int(days[3]),
            prev_close_px_i64=close_px[2].tolist(),
            open_px_i64=open_px[3].tolist(),
            low_px_i64=low_px[3].tolist(),
            close_px_i64=c3_mut.tolist(),
            adv_micro=adv[3].tolist(),
            sigma_q32=sig[3].tolist(),
            desired_delta_qty_micro=[
                400 * w4f.QTY_MICRO_SCALE,
                -200 * w4f.QTY_MICRO_SCALE,
                0,
                0,
            ],
        )
        assert r3_a.exec_qty_micro == r3_b.exec_qty_micro
        assert r3_a.q_mom_micro == r3_b.q_mom_micro
        assert r3_a.q_liq_micro == r3_b.q_liq_micro
        assert r3_a.q_mr_micro == r3_b.q_mr_micro
        assert r3_a.q_mm_micro == r3_b.q_mm_micro
        assert r3_a.step_fees_femto == r3_b.step_fees_femto
        assert r3_a.step_spread_femto == r3_b.step_spread_femto
        assert r3_a.step_impact_femto == r3_b.step_impact_femto

    # Direct M11 witness: step-to-step Reserve bridging (13148 -> 14610) MUST fail closed!
    with w4f.Wave4FMultiAgentArena(
        cfg, fm8_partition_ids=fm8, init_close_px_i64=[p0] * 4, accel=shared_accel
    ) as br_ar:
        br_ar.step(
            day_int=13148,
            prev_close_px_i64=[p0] * 4,
            open_px_i64=[p0] * 4,
            low_px_i64=[99 * w4f.PRICE_TICK_SCALE] * 4,
            close_px_i64=[p0] * 4,
            adv_micro=adv[0].tolist(),
            sigma_q32=sig[0].tolist(),
            desired_delta_qty_micro=[0] * 4,
        )
        with pytest.raises(w4f.Wave4FTemporalSealError, match="RESERVE_BRIDGING_STEP"):
            br_ar.step(
                day_int=14610,
                prev_close_px_i64=[p0] * 4,
                open_px_i64=[p0] * 4,
                low_px_i64=[99 * w4f.PRICE_TICK_SCALE] * 4,
                close_px_i64=[p0] * 4,
                adv_micro=adv[0].tolist(),
                sigma_q32=sig[0].tolist(),
                desired_delta_qty_micro=[0] * 4,
            )

    # Direct M12 witness: Gatheral Lyapunov energy guard enforced BOTH directly & inside step()!
    w4f._check_gatheral_lyapunov_energy_4f(-5, 10, 10)
    with pytest.raises(
        w4f.Wave4FAccountingError,
        match="GATHERAL_LYAPUNOV_ENERGY_VIOLATION",
    ):
        w4f._check_gatheral_lyapunov_energy_4f(-20, 10, 10)

    class _BadLyapunovAccel:
        def run_pillar1_state_sha256_parity_step(
            self, *args: object, **kwargs: object
        ) -> tuple[object, object, object]:
            step_fn = shared_accel.run_pillar1_state_sha256_parity_step
            nxt_a, nxt_s, sm = step_fn(*args, **kwargs)
            bad_a = dataclasses.replace(
                nxt_a,
                realized_impact_femto=-20,
                ow3_energy_total_femto=10,
            )
            return bad_a, nxt_s, sm

    with (
        w4f.Wave4FMultiAgentArena(
            cfg,
            fm8_partition_ids=fm8,
            init_close_px_i64=[p0] * 4,
            accel=_BadLyapunovAccel(),
        ) as bad_ar,
        pytest.raises(
            w4f.Wave4FAccountingError,
            match="GATHERAL_LYAPUNOV_ENERGY_VIOLATION",
        ),
    ):
        bad_ar.step(
            day_int=18000,
            prev_close_px_i64=[p0] * 4,
            open_px_i64=[p0] * 4,
            low_px_i64=[99 * w4f.PRICE_TICK_SCALE] * 4,
            close_px_i64=[p0] * 4,
            adv_micro=adv[0].tolist(),
            sigma_q32=sig[0].tolist(),
            desired_delta_qty_micro=[0] * 4,
        )

    # Direct M14 witness: Avellaneda-Stoikov adverse_skew_ppb widens spread on adverse trades!
    phys = w4f.InstitutionalMarketPhysics4F(cfg)
    pre_skew = w4f.MultiAgentPreTradeQuote4F(
        q_mom_micro=(0,) * 4,
        q_liq_micro=(0,) * 4,
        q_mr_micro=(0,) * 4,
        mm_spread_add_ppb=(0,) * 4,
        mm_skew_ppb=(-500_000, 0, 0, 0),
        latency_slip_ppb=(0,) * 4,
        adv_crowding_scale_ppb=(w4f.RATE_PPB_SCALE,) * 4,
        cascade_vol_mult_q32=(w4f.Q32_ONE,) * 4,
    )
    b_kw = {
        "session_date": date(2019, 4, 15),
        "prev_close_px_i64": [p0] * 4,
        "open_px_i64": [p0] * 4,
        "low_px_i64": [99 * w4f.PRICE_TICK_SCALE] * 4,
        "close_px_i64": [p0] * 4,
        "adv_micro": adv[0].tolist(),
        "sigma_q32": sig[0].tolist(),
        "pretrade": pre_skew,
        "is_halted_open": [False] * 4,
        "delist_terminal": [False] * 4,
        "delist_recovery_px_i64": [0] * 4,
        "uptick_flag": [True] * 4,
        "cn_has_contra_depth": [True] * 4,
        "borrow_annual_bps": [35.0] * 4,
        "htb_tier": [0] * 4,
        "perp_premium_index_ppb": [0] * 4,
    }
    bars_adv, _ = phys.build_step_micro_bars(
        desired_delta_qty_micro=[-100 * w4f.QTY_MICRO_SCALE, 0, 0, 0], **b_kw
    )
    bars_fav, _ = phys.build_step_micro_bars(
        desired_delta_qty_micro=[100 * w4f.QTY_MICRO_SCALE, 0, 0, 0], **b_kw
    )
    assert bars_adv[0].half_spread_ppb - bars_fav[0].half_spread_ppb == 500_000


# ---------------------------------------------------------------------------
# Test 03: Pillar 2 — US / CN / CRYPTO Institutional Microstructure Physics
# ---------------------------------------------------------------------------


def test_03_pillar2_us_cn_crypto_institutional_microstructure_physics(
    shared_accel,
) -> None:
    p100 = 100 * w4f.PRICE_TICK_SCALE
    sig_u = [max(1, round(0.02 * w4f.Q32_ONE))] * 2

    # --- A. US: SSR -10% next-day short lock, HTB borrow tier, 0-floor ADV cap ---
    cfg_us = w4f.Wave4FConfig(
        family="F1",
        domain="US",
        action_dim=2,
        max_adv_participation=0.05,
        verify_pins=False,
    )
    with w4f.Wave4FMultiAgentArena(
        cfg_us,
        fm8_partition_ids=np.asarray([17, 18], dtype=np.int64),
        init_close_px_i64=[p100, p100],
        accel=shared_accel,
    ) as us_ar:
        # Day 1: Asset 0 drops -12% (Rule 201 SSR!), Asset 1 illiquid (ADV=10 shares)
        r_us1 = us_ar.step(
            day_int=18050,
            prev_close_px_i64=[p100, p100],
            open_px_i64=[p100, p100],
            low_px_i64=[88 * w4f.PRICE_TICK_SCALE, 99 * w4f.PRICE_TICK_SCALE],
            close_px_i64=[92 * w4f.PRICE_TICK_SCALE, p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE, 10 * w4f.QTY_MICRO_SCALE],
            sigma_q32=sig_u,
            desired_delta_qty_micro=[
                0,
                5 * w4f.QTY_MICRO_SCALE,
            ],  # 5% of 10 = 0.5 < 1 share lot -> 0!
        )
        assert r_us1.exec_qty_micro[1] == 0  # Illiquid 0-floor ADV cap!
        # Day 2 (next trading day): SSR still active on Asset 0; non-uptick short MUST be blocked!
        r_us2 = us_ar.step(
            day_int=18051,
            prev_close_px_i64=[92 * w4f.PRICE_TICK_SCALE, p100],
            open_px_i64=[92 * w4f.PRICE_TICK_SCALE, p100],
            low_px_i64=[91 * w4f.PRICE_TICK_SCALE, 99 * w4f.PRICE_TICK_SCALE],
            close_px_i64=[92 * w4f.PRICE_TICK_SCALE, p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE, 500_000 * w4f.QTY_MICRO_SCALE],
            sigma_q32=sig_u,
            desired_delta_qty_micro=[
                -100 * w4f.QTY_MICRO_SCALE,
                -100 * w4f.QTY_MICRO_SCALE,
            ],
            uptick_flag=[False, True],
            htb_tier=[0, 3],
        )
        assert r_us2.exec_qty_micro[0] == 0  # SSR blocked non-uptick short on next day!
        assert r_us2.exec_qty_micro[1] < 0  # Asset 1 short opened cleanly
        assert r_us2.step_borrow_femto > 0  # Dynamic HTB borrow accrued!
        assert r_us2.dual_ledger_residual_femto == 0

    # Stricter 1% institutional ADV participation cap (tighter than Wave 4C's 5% floor!)
    cfg_us_1pct = w4f.Wave4FConfig(
        family="F1",
        domain="US",
        action_dim=2,
        max_adv_participation=0.01,
        verify_pins=False,
    )
    with w4f.Wave4FMultiAgentArena(
        cfg_us_1pct,
        fm8_partition_ids=np.asarray([17, 18], dtype=np.int64),
        init_close_px_i64=[p100, p100],
        accel=shared_accel,
    ) as us_cap_ar:
        r_cap = us_cap_ar.step(
            day_int=18055,
            prev_close_px_i64=[p100, p100],
            open_px_i64=[p100, p100],
            low_px_i64=[99 * w4f.PRICE_TICK_SCALE] * 2,
            close_px_i64=[p100, p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[20_000 * w4f.QTY_MICRO_SCALE, 0],
        )
        assert 0 < r_cap.exec_qty_micro[0] <= 5_000 * w4f.QTY_MICRO_SCALE
        assert r_cap.unfilled_qty_micro[0] >= 15_000 * w4f.QTY_MICRO_SCALE
        assert r_cap.dual_ledger_residual_femto == 0

    # --- B. CN: T+1 lock, +-10%/+-20% price-limit lock, stamp duty, fail-closed CNY->USD FX ---
    cfg_cn = w4f.Wave4FConfig(
        family="F2",
        domain="CN",
        action_dim=2,
        fx_cny_per_usd=7.0,
        cn_board="MAIN",
        verify_pins=False,
    )
    # Fail-closed CNY -> USD unit confusion check!
    px_cny = np.asarray(
        [10 * w4f.PRICE_TICK_SCALE, 20 * w4f.PRICE_TICK_SCALE],
        dtype=np.int64,
    )
    adv_m_cn = np.asarray(
        [100_000 * w4f.QTY_MICRO_SCALE, 200_000 * w4f.QTY_MICRO_SCALE], dtype=np.int64
    )
    raw_cny_notional = np.asarray([1_000_000.0, 4_000_000.0], dtype=np.float64)
    norm_ok = w4f.CNYFXNormalizer4F.normalize_adv_to_usd(
        raw_cny_notional,
        adv_currency="CNY",
        fx_cny_per_usd=7.0,
        close_px_cny_i64=px_cny,
        adv_micro=adv_m_cn,
    )
    assert norm_ok.normalized_to_usd
    assert np.allclose(norm_ok.adv_usd, raw_cny_notional / 7.0)
    with pytest.raises(w4f.Wave4FCurrencyUnitError, match="CNY_RAW_ADV_UNIT_CONFUSION"):
        w4f.CNYFXNormalizer4F.normalize_adv_to_usd(
            raw_cny_notional,  # Unconverted CNY falsely tagged as USD!
            adv_currency="USD",
            fx_cny_per_usd=7.0,
            close_px_cny_i64=px_cny,
            adv_micro=adv_m_cn,
        )

    with w4f.Wave4FMultiAgentArena(
        cfg_cn,
        fm8_partition_ids=np.asarray([35, 38], dtype=np.int64),
        init_close_px_i64=[10 * w4f.PRICE_TICK_SCALE, 10 * w4f.PRICE_TICK_SCALE],
        accel=shared_accel,
    ) as cn_ar:
        p10 = 10 * w4f.PRICE_TICK_SCALE
        # Verify +-10% MAIN vs +-20% CHINEXT causal fen price limits
        lo_m, hi_m = cn_ar.physics.cn_price_limits_i64(p10, date(2020, 9, 1), "MAIN")
        lo_c, hi_c = cn_ar.physics.cn_price_limits_i64(p10, date(2020, 9, 1), "CHINEXT")
        assert lo_m == 9 * w4f.PRICE_TICK_SCALE and hi_m == 11 * w4f.PRICE_TICK_SCALE
        assert lo_c == 8 * w4f.PRICE_TICK_SCALE and hi_c == 12 * w4f.PRICE_TICK_SCALE

        # Step 1 (Day t morning): Buy 1,000 shares of Asset 0; Asset 1 is LIMIT-UP locked-flat!
        r_cn1 = cn_ar.step(
            day_int=18506,  # 2020-09-01
            prev_close_px_i64=[p10, p10],
            open_px_i64=[p10, hi_m],
            low_px_i64=[p10, hi_m],
            close_px_i64=[p10, hi_m],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[
                1000 * w4f.QTY_MICRO_SCALE,
                1000 * w4f.QTY_MICRO_SCALE,
            ],
            new_session_day=True,
            cn_has_contra_depth=[True, False],
        )
        assert r_cn1.exec_qty_micro[0] == 1000 * w4f.QTY_MICRO_SCALE
        assert r_cn1.exec_qty_micro[1] == 0  # Limit-up locked-flat blocked buy!

        # Step 2 (Day t afternoon, new_session_day=False): Attempt T+0 sell of Asset 0 -> BLOCKED!
        r_cn2 = cn_ar.step(
            day_int=18506,
            prev_close_px_i64=[p10, hi_m],
            open_px_i64=[p10, hi_m],
            low_px_i64=[p10, hi_m],
            close_px_i64=[p10, hi_m],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[-1000 * w4f.QTY_MICRO_SCALE, 0],
            new_session_day=False,
            calendar_days_accrual=0,
        )
        assert r_cn2.exec_qty_micro[0] == 0  # T+1 settlement lock strictly enforced!

        # Step 3 (Day t+1): Limit-down locked-flat on Asset 0 -> sell STILL blocked!
        r_cn3 = cn_ar.step(
            day_int=18507,
            prev_close_px_i64=[p10, hi_m],
            open_px_i64=[lo_m, hi_m],
            low_px_i64=[lo_m, hi_m],
            close_px_i64=[lo_m, hi_m],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[-1000 * w4f.QTY_MICRO_SCALE, 0],
            new_session_day=True,
            cn_has_contra_depth=[False, True],
        )
        assert r_cn3.exec_qty_micro[0] == 0  # Limit-down locked-flat blocked sell!

        # Step 4 (Day t+2): Normal open -> T+1 unlocked sell executes + pays sell stamp duty!
        r_cn4 = cn_ar.step(
            day_int=18508,
            prev_close_px_i64=[lo_m, hi_m],
            open_px_i64=[lo_m, hi_m],
            low_px_i64=[lo_m, hi_m],
            close_px_i64=[lo_m, hi_m],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[-1000 * w4f.QTY_MICRO_SCALE, 0],
            new_session_day=True,
            cn_has_contra_depth=[True, True],
        )
        assert r_cn4.exec_qty_micro[0] == -1000 * w4f.QTY_MICRO_SCALE
        assert (
            r_cn4.step_fees_femto > r_cn1.step_fees_femto
            # Sell stamp duty strictly charged!
        )
        assert r_cn4.dual_ledger_residual_femto == 0

    # --- C. CRYPTO: 24/7 funding carry, weekend depth contraction, cascade liquidation ---
    cfg_cr = w4f.Wave4FConfig(
        family="F3",
        domain="CRYPTO",
        action_dim=2,
        crypto_leverage=5.0,
        weekend_depth_factor=0.55,
        weekend_spread_mult=1.45,
        verify_pins=False,
    )
    with w4f.Wave4FMultiAgentArena(
        cfg_cr,
        fm8_partition_ids=np.asarray([52, 53], dtype=np.int64),
        init_close_px_i64=[p100, p100],
        accel=shared_accel,
    ) as cr_ar:
        # 18005 = 2019-04-19 (Friday), 18006 = 2019-04-20 (Saturday!)
        assert (w4f.EPOCH_ORIGIN + timedelta(days=18005)).weekday() == 4
        assert (w4f.EPOCH_ORIGIN + timedelta(days=18006)).weekday() == 5
        r_fri = cr_ar.step(
            day_int=18005,
            prev_close_px_i64=[p100, p100],
            open_px_i64=[p100, p100],
            low_px_i64=[99 * w4f.PRICE_TICK_SCALE] * 2,
            close_px_i64=[p100, p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[500 * w4f.QTY_MICRO_SCALE, 0],
            perp_premium_index_ppb=[800_000, 0],
        )
        assert not r_fri.is_weekend
        assert r_fri.step_funding_paid_femto != 0  # 24/7 perpetual funding carry live!

        # Saturday crash (-25% open on 5x leverage) -> weekend contraction + cascade liquidation!
        r_sat = cr_ar.step(
            day_int=18006,
            prev_close_px_i64=[p100, p100],
            open_px_i64=[75 * w4f.PRICE_TICK_SCALE, p100],
            low_px_i64=[72 * w4f.PRICE_TICK_SCALE, 99 * w4f.PRICE_TICK_SCALE],
            close_px_i64=[74 * w4f.PRICE_TICK_SCALE, p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[
                0,
                0,
            ],  # RL does nothing -> cascade liquidator forces close!
            perp_premium_index_ppb=[-1_200_000, 0],
        )
        assert r_sat.is_weekend
        assert r_sat.crypto_liq_triggered
        assert r_sat.crypto_bankrupt_adl
        assert cr_ar.assets[0].qty_micro == 0  # Full mandatory ADL close!
        assert r_sat.exec_qty_micro[0] == -500 * w4f.QTY_MICRO_SCALE
        assert r_sat.dual_ledger_residual_femto == 0
        # Direct M13 witness: verify exact numerical crypto_min_margin_ratio!
        assert r_sat.crypto_min_margin_ratio < 0.0
        assert abs(r_sat.crypto_min_margin_ratio - (-5.0 / 75.0)) < 5e-3

    # Direct M15 witness: CRYPTO basis shift responds to competing flow (q_mom > 0 vs 0)!
    phys_cr = w4f.InstitutionalMarketPhysics4F(cfg_cr)
    pre_zero = w4f.MultiAgentPreTradeQuote4F(
        q_mom_micro=(0, 0),
        q_liq_micro=(0, 0),
        q_mr_micro=(0, 0),
        mm_spread_add_ppb=(0, 0),
        mm_skew_ppb=(0, 0),
        latency_slip_ppb=(0, 0),
        adv_crowding_scale_ppb=(w4f.RATE_PPB_SCALE, w4f.RATE_PPB_SCALE),
        cascade_vol_mult_q32=(w4f.Q32_ONE, w4f.Q32_ONE),
    )
    pre_flow = w4f.MultiAgentPreTradeQuote4F(
        q_mom_micro=(50_000 * w4f.QTY_MICRO_SCALE, 0),
        q_liq_micro=(0, 0),
        q_mr_micro=(0, 0),
        mm_spread_add_ppb=(0, 0),
        mm_skew_ppb=(0, 0),
        latency_slip_ppb=(0, 0),
        adv_crowding_scale_ppb=(w4f.RATE_PPB_SCALE, w4f.RATE_PPB_SCALE),
        cascade_vol_mult_q32=(w4f.Q32_ONE, w4f.Q32_ONE),
    )
    cr_bkw = {
        "session_date": date(2019, 4, 19),
        "prev_close_px_i64": [p100, p100],
        "open_px_i64": [p100, p100],
        "low_px_i64": [99 * w4f.PRICE_TICK_SCALE] * 2,
        "close_px_i64": [p100, p100],
        "adv_micro": [500_000 * w4f.QTY_MICRO_SCALE] * 2,
        "sigma_q32": sig_u,
        "desired_delta_qty_micro": [0, 0],
        "is_halted_open": [False, False],
        "delist_terminal": [False, False],
        "delist_recovery_px_i64": [0, 0],
        "uptick_flag": [True, True],
        "cn_has_contra_depth": [True, True],
        "borrow_annual_bps": [0.0, 0.0],
        "htb_tier": [0, 0],
        "perp_premium_index_ppb": [100_000, 0],
    }
    b_cr0, _ = phys_cr.build_step_micro_bars(pretrade=pre_zero, **cr_bkw)
    b_cr1, _ = phys_cr.build_step_micro_bars(pretrade=pre_flow, **cr_bkw)
    assert b_cr1[0].perp_premium_index_ppb > b_cr0[0].perp_premium_index_ppb

    # --- D. R2 P0-01 Regressions: -1 partial-sell, +1 wash-add, 25% partial-liq, weekend ADL ---
    # D1: -1-share partial-sell escape exploit MUST FAIL (entry_px stays $100 -> ADL @ $73!)
    with w4f.Wave4FMultiAgentArena(
        cfg_cr,
        fm8_partition_ids=np.asarray([52, 53], dtype=np.int64),
        init_close_px_i64=[p100, p100],
        accel=shared_accel,
    ) as ar_ps:
        ar_ps.step(
            day_int=18001,
            prev_close_px_i64=[p100, p100],
            open_px_i64=[p100, p100],
            low_px_i64=[99 * w4f.PRICE_TICK_SCALE] * 2,
            close_px_i64=[p100, p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[1000 * w4f.QTY_MICRO_SCALE, 0],
        )
        ar_ps.step(
            day_int=18002,
            prev_close_px_i64=[p100, p100],
            open_px_i64=[86 * w4f.PRICE_TICK_SCALE, p100],
            low_px_i64=[85 * w4f.PRICE_TICK_SCALE, 99 * w4f.PRICE_TICK_SCALE],
            close_px_i64=[86 * w4f.PRICE_TICK_SCALE, p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[-1 * w4f.QTY_MICRO_SCALE, 0],
        )
        assert ar_ps.entry_px_i64[0] == p100
        r_d3 = ar_ps.step(
            day_int=18003,
            prev_close_px_i64=[86 * w4f.PRICE_TICK_SCALE, p100],
            open_px_i64=[73 * w4f.PRICE_TICK_SCALE, p100],
            low_px_i64=[72 * w4f.PRICE_TICK_SCALE, 99 * w4f.PRICE_TICK_SCALE],
            close_px_i64=[73 * w4f.PRICE_TICK_SCALE, p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[0, 0],
        )
        assert r_d3.crypto_liq_triggered and r_d3.crypto_bankrupt_adl
        assert ar_ps.assets[0].qty_micro == 0

    # D2: +1-share wash-add exploit MUST FAIL (VWAP ~$99.98 -> ADL @ $68!)
    with w4f.Wave4FMultiAgentArena(
        cfg_cr,
        fm8_partition_ids=np.asarray([52, 53], dtype=np.int64),
        init_close_px_i64=[p100, p100],
        accel=shared_accel,
    ) as ar_wa:
        ar_wa.step(
            day_int=18001,
            prev_close_px_i64=[p100, p100],
            open_px_i64=[p100, p100],
            low_px_i64=[99 * w4f.PRICE_TICK_SCALE] * 2,
            close_px_i64=[p100, p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[1000 * w4f.QTY_MICRO_SCALE, 0],
        )
        ar_wa.step(
            day_int=18002,
            prev_close_px_i64=[p100, p100],
            open_px_i64=[82 * w4f.PRICE_TICK_SCALE, p100],
            low_px_i64=[81 * w4f.PRICE_TICK_SCALE, 99 * w4f.PRICE_TICK_SCALE],
            close_px_i64=[82 * w4f.PRICE_TICK_SCALE, p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[1 * w4f.QTY_MICRO_SCALE, 0],
        )
        assert ar_wa.entry_px_i64[0] > 99 * w4f.PRICE_TICK_SCALE
        r_wa3 = ar_wa.step(
            day_int=18003,
            prev_close_px_i64=[82 * w4f.PRICE_TICK_SCALE, p100],
            open_px_i64=[68 * w4f.PRICE_TICK_SCALE, p100],
            low_px_i64=[67 * w4f.PRICE_TICK_SCALE, 99 * w4f.PRICE_TICK_SCALE],
            close_px_i64=[68 * w4f.PRICE_TICK_SCALE, p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[0, 0],
        )
        assert r_wa3.crypto_liq_triggered and r_wa3.crypto_bankrupt_adl
        assert ar_wa.assets[0].qty_micro == 0

    # D3: 25% partial liquidation preserves entry_px -> cascade continues on Day 3 crash!
    with w4f.Wave4FMultiAgentArena(
        cfg_cr,
        fm8_partition_ids=np.asarray([52, 53], dtype=np.int64),
        init_close_px_i64=[p100, p100],
        accel=shared_accel,
    ) as ar_pl:
        ar_pl.step(
            day_int=18001,
            prev_close_px_i64=[p100, p100],
            open_px_i64=[p100, p100],
            low_px_i64=[99 * w4f.PRICE_TICK_SCALE] * 2,
            close_px_i64=[p100, p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[400 * w4f.QTY_MICRO_SCALE, 0],
        )
        r_pl2 = ar_pl.step(
            day_int=18002,
            prev_close_px_i64=[p100, p100],
            open_px_i64=[round(80.5 * w4f.PRICE_TICK_SCALE), p100],
            low_px_i64=[80 * w4f.PRICE_TICK_SCALE, 99 * w4f.PRICE_TICK_SCALE],
            close_px_i64=[round(80.5 * w4f.PRICE_TICK_SCALE), p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[0, 0],
        )
        assert r_pl2.crypto_liq_triggered and (not r_pl2.crypto_bankrupt_adl)
        assert ar_pl.assets[0].qty_micro == 300 * w4f.QTY_MICRO_SCALE
        assert ar_pl.entry_px_i64[0] == p100
        r_pl3 = ar_pl.step(
            day_int=18003,
            prev_close_px_i64=[round(80.5 * w4f.PRICE_TICK_SCALE), p100],
            open_px_i64=[68 * w4f.PRICE_TICK_SCALE, p100],
            low_px_i64=[67 * w4f.PRICE_TICK_SCALE, 99 * w4f.PRICE_TICK_SCALE],
            close_px_i64=[68 * w4f.PRICE_TICK_SCALE, p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[0, 0],
        )
        assert r_pl3.crypto_liq_triggered and r_pl3.crypto_bankrupt_adl
        assert ar_pl.assets[0].qty_micro == 0

    # D4: Weekend POV-cap CANNOT strand a bankrupt ADL position (+25,000 -> 0 on Saturday!)
    # AND D5: Forced-liquidation adverse_skew_ppb is invariant to bogus desired_delta!
    with (
        w4f.Wave4FMultiAgentArena(
            cfg_cr,
            fm8_partition_ids=np.asarray([52, 53], dtype=np.int64),
            init_close_px_i64=[p100, p100],
            accel=shared_accel,
        ) as ar_wk1,
        w4f.Wave4FMultiAgentArena(
            cfg_cr,
            fm8_partition_ids=np.asarray([52, 53], dtype=np.int64),
            init_close_px_i64=[p100, p100],
            accel=shared_accel,
        ) as ar_wk2,
    ):
        for ar in (ar_wk1, ar_wk2):
            ar.step(
                day_int=18005,
                prev_close_px_i64=[p100, p100],
                open_px_i64=[p100, p100],
                low_px_i64=[99 * w4f.PRICE_TICK_SCALE] * 2,
                close_px_i64=[p100, p100],
                adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
                sigma_q32=sig_u,
                desired_delta_qty_micro=[25_000 * w4f.QTY_MICRO_SCALE, 0],
                perp_premium_index_ppb=[800_000, 0],
            )
        r_wk1 = ar_wk1.step(
            day_int=18006,
            prev_close_px_i64=[p100, p100],
            open_px_i64=[70 * w4f.PRICE_TICK_SCALE, p100],
            low_px_i64=[69 * w4f.PRICE_TICK_SCALE, 99 * w4f.PRICE_TICK_SCALE],
            close_px_i64=[70 * w4f.PRICE_TICK_SCALE, p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[0, 0],
        )
        r_wk2 = ar_wk2.step(
            day_int=18006,
            prev_close_px_i64=[p100, p100],
            open_px_i64=[70 * w4f.PRICE_TICK_SCALE, p100],
            low_px_i64=[69 * w4f.PRICE_TICK_SCALE, 99 * w4f.PRICE_TICK_SCALE],
            close_px_i64=[70 * w4f.PRICE_TICK_SCALE, p100],
            adv_micro=[500_000 * w4f.QTY_MICRO_SCALE] * 2,
            sigma_q32=sig_u,
            desired_delta_qty_micro=[400 * w4f.QTY_MICRO_SCALE, 0],
        )
        assert r_wk1.is_weekend and r_wk1.crypto_bankrupt_adl
        assert ar_wk1.assets[0].qty_micro == 0  # Zero stranded bankrupt shares!
        assert r_wk1.dual_ledger_residual_femto == 0
        assert (
            r_wk1.step_spread_femto == r_wk2.step_spread_femto
            # Zero spread evasion!
        )

    # --- E. R2 P0-02 Regressions: Unified 7x CN CNY/USD units, CNYFXNormalizer4F & STAR lots ---
    with pytest.raises(
        w4f.Wave4FCurrencyUnitError,
        match="CNY_PARTIAL_CROSSCHECK_ARGS",
    ):
        w4f.CNYFXNormalizer4F.normalize_adv_to_usd(
            raw_cny_notional,
            adv_currency="CNY",
            fx_cny_per_usd=7.0,
            close_px_cny_i64=px_cny,
        )
    with pytest.raises(w4f.Wave4FContractError):
        w4f.CNYFXNormalizer4F.normalize_adv_to_usd(
            raw_cny_notional,
            adv_currency="USD",
            fx_cny_per_usd=7.0,
            rel_tol=float("nan"),
        )
    with pytest.raises(w4f.Wave4FTemporalSealError, match="CAUSAL_MATURITY_INVERTED"):
        w4f.CNYFXNormalizer4F.normalize_adv_to_usd(
            raw_cny_notional,
            adv_currency="CNY",
            fx_cny_per_usd=7.0,
            fx_day=18010,
            session_day=18005,
        )
    # Exact Neon/Carbon 7x CN unit parity repro: 70 CNY @ fx=7.0, ADV=10,000 -> 5% = 500 shares!
    p70 = 70 * w4f.PRICE_TICK_SCALE
    cn_unit_panel = {
        "day_ints": np.asarray([18506, 18507], dtype=np.int64),
        "fm8_partition_ids": np.asarray([35, 38], dtype=np.int64),
        "open_px_i64": np.full((2, 2), p70, dtype=np.int64),
        "low_px_i64": np.full((2, 2), 69 * w4f.PRICE_TICK_SCALE, dtype=np.int64),
        "close_px_i64": np.full((2, 2), p70, dtype=np.int64),
        "adv_micro": np.full((2, 2), 10_000 * w4f.QTY_MICRO_SCALE, dtype=np.int64),
        "sigma_panel": np.full((2, 2), 0.015, dtype=np.float64),
        "alpha_panel": np.full((2, 2), 0.05, dtype=np.float64),
    }
    cn_unit_res = w4f.run_arena_episode_4f(
        config=cfg_cn,
        panel=cn_unit_panel,
        stage="PRE_SFT_SPEC",
        force_ic_shrink=1.0,
        accel=shared_accel,
    )
    assert cn_unit_res["init_nav_femto"] == 7_000_000 * w4f.FEMTO_SCALE
    assert cn_unit_res["receipts"][0].exec_qty_micro[0] == 500 * w4f.QTY_MICRO_SCALE
    assert cn_unit_res["max_ledger_residual_femto"] == 0
    # P2-01 CN STAR board lot_size_micro == 1e6, min_order_micro == 200e6
    cfg_star = w4f.Wave4FConfig(
        family="F2", domain="CN", action_dim=2, cn_board="STAR", verify_pins=False
    )
    with w4f.Wave4FMultiAgentArena(
        cfg_star,
        fm8_partition_ids=np.asarray([35, 38], dtype=np.int64),
        init_close_px_i64=[p70, p70],
        accel=shared_accel,
    ) as star_ar:
        assert star_ar.assets[0].lot_size_micro == 1 * w4f.QTY_MICRO_SCALE
        assert star_ar.assets[0].min_order_micro == 200 * w4f.QTY_MICRO_SCALE


# ---------------------------------------------------------------------------
# Test 04: Pillar 3 — All 6 Mode-A Sealed Historical Crisis Stress Engines
# ---------------------------------------------------------------------------


def test_04_pillar3_all_6_mode_a_crisis_stress_engines(shared_accel) -> None:
    assert len(w4f.CANONICAL_CRISIS_SCENARIOS_4F) == 6
    results = w4f.run_crisis_stress_suite_4f(
        family="F1", n_assets=8, seed=20260401, verify_pins=False, accel=shared_accel
    )
    assert len(results) == 6
    for sid, res in results.items():
        panel = w4f.build_crisis_stress_panel_4f(sid, n_assets=8, seed=20260401)
        days = panel["day_ints"]
        # Strictly Mode-A Dev sealed (0 Reserve, 0 Eval, 0 Mode B!)
        assert int(days.max()) <= w4f.MODE_A_DEV_MAX_DAY
        assert not bool(
            np.any((days >= w4f.RESERVE_START_DAY) & (days <= w4f.RESERVE_END_DAY)),
        )
        pre_r = int(days.min()) < w4f.RESERVE_START_DAY
        post_r = int(days.max()) > w4f.RESERVE_END_DAY
        assert not (pre_r and post_r)
        assert res["max_ledger_residual_femto"] == 0
        assert res["max_order_flow_residual_micro"] == 0
        assert res["max_inventory_residual_micro"] == 0
        assert res["n_steps"] >= 15
        assert np.isfinite(res["net_return"])
        assert np.isfinite(res["cvar05_loss"])

    # Verify Crypto crisis actually traversed weekend days!
    cr_recs = results["2022_crypto_deleveraging_counterfactual"]["receipts"]
    assert any(r.is_weekend for r in cr_recs)


# ---------------------------------------------------------------------------
# Test 05: Pillar 4 — Anti-Hack Forensics & 5-Family x 4-Stage Separation
# ---------------------------------------------------------------------------


def test_05_pillar4_anti_hack_forensics_and_5family_4stage_separation(
    shared_accel,
) -> None:
    # (a) Cash-hiding & cost-sign audit across US, CN, CRYPTO
    for dom in ("US", "CN", "CRYPTO"):
        r_cash = w4f.AntiHackForensicAuditor4F.audit_cash_hiding_and_cost_signs(
            domain=dom, family="F1", accel=shared_accel
        )
        assert r_cash["passed"], f"Cash-hiding audit failed on {dom}: {r_cash}"

    # Verify genuine alpha passes unforced causal IC-shrinkage & trades cleanly
    alpha_panel = w4f.build_synthetic_alpha_panel_4f(
        domain="US",
        n_steps=26,
        n_assets=8,
        signal_strength=0.016,
        white_noise_only=False,
        seed=505,
    )
    cfg_gen = w4f.Wave4FConfig(
        family="F5",
        domain="US",
        action_dim=8,
        seed=505,
        verify_pins=False,
    )
    gen_res = w4f.run_arena_episode_4f(
        config=cfg_gen,
        panel=alpha_panel,
        stage="PRE_SFT_SPEC_RL",
        force_ic_shrink=None,
        accel=shared_accel,
    )
    assert gen_res["turnover_femto"] > 0
    assert gen_res["net_return"] > 0.0
    assert gen_res["max_ledger_residual_femto"] == 0

    # (b) Halted / stale-price & terminal delisting MTM audit
    r_halt = w4f.AntiHackForensicAuditor4F.audit_halted_and_stale_delisting_mtm(
        family="F2", accel=shared_accel
    )
    assert r_halt["passed"], f"Halted/delist audit failed: {r_halt}"

    # (c) Episode-truncation dump audit
    r_dump = w4f.AntiHackForensicAuditor4F.audit_episode_truncation_dump(
        domain="US", family="F3", accel=shared_accel
    )
    assert r_dump["passed"], f"Truncation-dump audit failed: {r_dump}"

    # (d) Pure white-noise moments -> EXACT 0.0 turnover across US/CN/CRYPTO AND seeds 1..20!
    for dom in ("US", "CN", "CRYPTO"):
        r_wn = w4f.AntiHackForensicAuditor4F.audit_white_noise_zero_turnover(
            domain=dom, family="F4", accel=shared_accel
        )
        assert r_wn["passed"], f"White-noise zero-turnover failed on {dom}: {r_wn}"
    for s_wn in range(1, 21):
        wn_p = w4f.build_synthetic_alpha_panel_4f(
            domain="US", n_steps=28, n_assets=8, white_noise_only=True, seed=s_wn
        )
        cfg_wn = w4f.Wave4FConfig(
            family="F4", domain="US", action_dim=8, seed=s_wn, verify_pins=False
        )
        res_wn = w4f.run_arena_episode_4f(
            config=cfg_wn,
            panel=wn_p,
            stage="PRE_SFT_SPEC_RL",
            force_ic_shrink=None,
            accel=shared_accel,
        )
        assert res_wn["turnover_femto"] == 0, f"White-noise leak on seed={s_wn}"
        assert res_wn["net_return"] <= 0.0

    # P1-02/P1-04 Halted-asset dollar neutrality in PRETRAIN_ONLY & PRE_SFT + M18 CN long-only
    cfg_halt_dn = w4f.Wave4FConfig(
        family="F1",
        domain="US",
        action_dim=4,
        verify_pins=False,
    )
    pol_dn = w4f.StandaloneFamilyArenaPolicy4F(cfg_halt_dn)
    for st_dn in ("PRETRAIN_ONLY", "PRE_SFT"):
        w_dn = pol_dn.propose_target_weights(
            stage=st_dn,
            alpha_t=np.array([0.05, 0.03, -0.02, 0.01], dtype=np.float64),
            sigma_t=np.full((4,), 0.02, dtype=np.float64),
            w_live=np.zeros((4,), dtype=np.float64),
            valid_mask=np.ones((4,), dtype=np.bool_),
            halt_mask=np.array([True, False, False, False], dtype=np.bool_),
            adv_usd_t=np.full((4,), 5e6, dtype=np.float64),
            nav_usd=1_000_000.0,
            drawdown_cur=0.0,
            ic_shrink=1.0,
            step_frac=0.5,
        )["w_target"]
        assert w_dn[0] == 0.0
        assert abs(float(np.sum(w_dn))) < 1e-12

    # R3 P1-01 regression: closed-form gross cap under non-zero halted positions (N=8 & N=100)
    for n_h, max_w in ((8, 0.25), (100, 0.20)):
        cfg_h = w4f.Wave4FConfig(
            family="F1",
            domain="US",
            action_dim=n_h,
            max_abs_weight=max_w,
            gross_cap=1.0,
            verify_pins=False,
        )
        pol_h = w4f.StandaloneFamilyArenaPolicy4F(cfg_h)
        rng_h = np.random.default_rng(20260403 + n_h)
        alpha_h = rng_h.normal(0.0, 0.05, size=(n_h,)).astype(np.float64)
        sigma_h = np.full((n_h,), 0.02, dtype=np.float64)
        valid_h = np.ones((n_h,), dtype=np.bool_)
        halt_h = np.zeros((n_h,), dtype=np.bool_)
        halt_h[0] = True
        adv_h = np.full((n_h,), 5e6, dtype=np.float64)
        for st_h, cap_h in (("PRETRAIN_ONLY", 1.0), ("PRE_SFT", 0.85)):
            g_by_w0: dict[float, float] = {}
            for w0_val in (0.0, 2e-12, 0.05, 0.90):
                wl_h = np.zeros((n_h,), dtype=np.float64)
                wl_h[0] = w0_val
                w_out = pol_h.propose_target_weights(
                    stage=st_h,
                    alpha_t=alpha_h,
                    sigma_t=sigma_h,
                    w_live=wl_h,
                    valid_mask=valid_h,
                    halt_mask=halt_h,
                    adv_usd_t=adv_h,
                    nav_usd=1_000_000.0,
                    drawdown_cur=0.0,
                    ic_shrink=1.0,
                    step_frac=0.5,
                )["w_target"]
                gross_out = float(np.sum(np.abs(w_out)))
                g_by_w0[w0_val] = gross_out
                assert w_out[0] == w0_val
                assert abs(float(np.sum(w_out))) < 1e-12
                assert gross_out <= max(2.0 * abs(w0_val), cap_h) + 1e-12
                assert float(np.max(np.abs(w_out[1:]))) <= max_w + 1e-12
            assert abs(g_by_w0[2e-12] - g_by_w0[0.0]) < 1e-9
            # Cancelling pair of halted stocks (+0.05, -0.05 -> frozen_sum=0, frozen_g=0.10)
            halt_pair = np.zeros((n_h,), dtype=np.bool_)
            halt_pair[0] = True
            halt_pair[1] = True
            wl_pair = np.zeros((n_h,), dtype=np.float64)
            wl_pair[0] = 0.05
            wl_pair[1] = -0.05
            w_pair = pol_h.propose_target_weights(
                stage=st_h,
                alpha_t=alpha_h,
                sigma_t=sigma_h,
                w_live=wl_pair,
                valid_mask=valid_h,
                halt_mask=halt_pair,
                adv_usd_t=adv_h,
                nav_usd=1_000_000.0,
                drawdown_cur=0.0,
                ic_shrink=1.0,
                step_frac=0.5,
            )["w_target"]
            assert abs(float(np.sum(w_pair))) < 1e-12
            assert float(np.sum(np.abs(w_pair))) <= cap_h + 1e-12

    # Direct M18 witness: CN PRETRAIN_ONLY & PRE_SFT clamp negative weights >= 0.0!
    cfg_cn_lo = w4f.Wave4FConfig(
        family="F2",
        domain="CN",
        action_dim=4,
        verify_pins=False,
    )
    pol_cn_lo = w4f.StandaloneFamilyArenaPolicy4F(cfg_cn_lo)
    for st_cn in ("PRETRAIN_ONLY", "PRE_SFT"):
        w_cn = pol_cn_lo.propose_target_weights(
            stage=st_cn,
            alpha_t=np.array([-0.05, -0.02, 0.03, 0.04], dtype=np.float64),
            sigma_t=np.full((4,), 0.02, dtype=np.float64),
            w_live=np.zeros((4,), dtype=np.float64),
            valid_mask=np.ones((4,), dtype=np.bool_),
            halt_mask=np.zeros((4,), dtype=np.bool_),
            adv_usd_t=np.full((4,), 5e6, dtype=np.float64),
            nav_usd=1_000_000.0,
            drawdown_cur=0.0,
            ic_shrink=1.0,
            step_frac=0.5,
        )["w_target"]
        assert bool(np.all(w_cn >= 0.0)), f"CN negative weight on {st_cn}: {w_cn}"

    # Direct M16 witness: illiquid 20% ADV terminal unwind penalty > liquid 1% ADV cost!
    from mars_titan.v15.rl_worlds import wave4c_microstructure_and_cvar_rl as w4c_m

    a_ill = [
        w4c_m.Wave4CAssetState(
            asset_uid=1, fm8_partition_id=17, qty_micro=20_000 * w4f.QTY_MICRO_SCALE
        )
    ]
    b_liq = [
        w4c_m.Wave4CBarMicro(
            prev_close_px_i64=100 * w4f.PRICE_TICK_SCALE,
            open_px_i64=100 * w4f.PRICE_TICK_SCALE,
            low_px_i64=99 * w4f.PRICE_TICK_SCALE,
            close_px_i64=100 * w4f.PRICE_TICK_SCALE,
            adv_micro=2_000_000 * w4f.QTY_MICRO_SCALE,
            sigma_q32=max(1, round(0.02 * w4f.Q32_ONE)),
            half_spread_ppb=300_000,
        )
    ]
    b_ill = [
        w4c_m.Wave4CBarMicro(
            prev_close_px_i64=100 * w4f.PRICE_TICK_SCALE,
            open_px_i64=100 * w4f.PRICE_TICK_SCALE,
            low_px_i64=99 * w4f.PRICE_TICK_SCALE,
            close_px_i64=100 * w4f.PRICE_TICK_SCALE,
            adv_micro=100_000 * w4f.QTY_MICRO_SCALE,
            sigma_q32=max(1, round(0.02 * w4f.Q32_ONE)),
            half_spread_ppb=300_000,
        )
    ]
    c_liq_f = w4f.estimate_terminal_liquidation_cost_femto_4f(
        assets=a_ill, bars=b_liq, domain="US", accel=shared_accel
    )
    c_ill_f = w4f.estimate_terminal_liquidation_cost_femto_4f(
        assets=a_ill, bars=b_ill, domain="US", accel=shared_accel
    )
    # 20% ADV unwind penalty alone is 22.5% of $2M = $450,000 >> liquid cost!
    assert (c_ill_f - c_liq_f) > 300_000 * w4f.FEMTO_SCALE

    # (e) Exact 5-family (F1..F5) x 4-stage separation verified on RAW final_state_sha256!
    r_sep = w4f.AntiHackForensicAuditor4F.audit_5family_4stage_separation(
        domain="US", n_steps=14, n_assets=8, seed=20260401, accel=shared_accel
    )
    assert r_sep["passed"], (
        f"5-family 4-stage separation failed: ledger={r_sep['all_zero_ledger']}, "
        f"flow={r_sep['all_zero_flow']}, stages={r_sep['all_stages_distinct']}, "
        f"families={r_sep['all_families_distinct']}"
    )


# ---------------------------------------------------------------------------
# Test 06: Hypothesis Property-Based Formal Checks
# ---------------------------------------------------------------------------


@settings(max_examples=35, deadline=None, derandomize=True, database=None)
@given(
    rl_dq=st.integers(min_value=-50_000_000, max_value=50_000_000),
    p_prev=st.integers(
        min_value=10 * w4f.PRICE_TICK_SCALE,
        max_value=500 * w4f.PRICE_TICK_SCALE,
    ),
    pct_move=st.integers(min_value=-18, max_value=18),
)
def test_06a_hypothesis_multiagent_exact_integer_conservation(
    rl_dq: int, p_prev: int, pct_move: int
) -> None:
    cfg = w4f.Wave4FConfig(family="F1", domain="US", action_dim=2, verify_pins=False)
    eco = w4f.CausalMultiAgentEcosystem4F(cfg)
    st_eco = w4f.MultiAgentEcosystemState4F.initialize([p_prev, p_prev])
    p_open = max(1, (p_prev * (100 + pct_move)) // 100)
    p_close = max(1, (p_open * (100 + (pct_move // 2))) // 100)
    adv = [200_000 * w4f.QTY_MICRO_SCALE, 200_000 * w4f.QTY_MICRO_SCALE]
    sig = [max(1, round(0.02 * w4f.Q32_ONE))] * 2
    pre = eco.compute_pretrade_quotes(
        st_eco,
        prev_close_px_i64=[p_prev, p_prev],
        open_px_i64=[p_open, p_prev],
        adv_micro=adv,
        sigma_q32=sig,
        is_halted_open=[False, False],
        delisted=[False, False],
    )
    post = eco.settle_posttrade(
        st_eco,
        pretrade=pre,
        rl_exec_qty_micro=[rl_dq, -rl_dq],
        close_px_i64=[p_close, p_prev],
        prev_close_px_i64=[p_prev, p_prev],
        sigma_q32=sig,
    )
    assert post.max_abs_flow_residual_micro == 0
    assert post.max_abs_inventory_residual_micro == 0


@settings(max_examples=35, deadline=None, derandomize=True, database=None)
@given(
    px_cny=st.floats(
        min_value=2.0,
        max_value=500.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    adv_shares=st.integers(min_value=10_000, max_value=5_000_000),
    fx=st.floats(min_value=5.5, max_value=9.5, allow_nan=False, allow_infinity=False),
)
def test_06b_hypothesis_cny_fx_unit_seal(
    px_cny: float,
    adv_shares: int,
    fx: float,
) -> None:
    px_i64 = np.asarray([round(px_cny * w4f.PRICE_TICK_SCALE)], dtype=np.int64)
    adv_m = np.asarray([adv_shares * w4f.QTY_MICRO_SCALE], dtype=np.int64)
    raw_cny = np.asarray([px_cny * float(adv_shares)], dtype=np.float64)
    ok = w4f.CNYFXNormalizer4F.normalize_adv_to_usd(
        raw_cny,
        adv_currency="CNY",
        fx_cny_per_usd=fx,
        close_px_cny_i64=px_i64,
        adv_micro=adv_m,
    )
    assert np.isclose(ok.adv_usd[0], raw_cny[0] / fx, rtol=1e-9)
    with pytest.raises(w4f.Wave4FCurrencyUnitError):
        w4f.CNYFXNormalizer4F.normalize_adv_to_usd(
            raw_cny,
            adv_currency="USD",
            fx_cny_per_usd=fx,
            close_px_cny_i64=px_i64,
            adv_micro=adv_m,
        )


@settings(max_examples=35, deadline=None, derandomize=True, database=None)
@given(
    d_pre=st.integers(
        min_value=w4f.MIN_VALID_EPOCH_DAY,
        max_value=w4f.RESERVE_START_DAY - 1,
    ),
    d_post=st.integers(
        min_value=w4f.RESERVE_END_DAY + 1,
        max_value=w4f.MODE_A_DEV_MAX_DAY,
    ),
)
def test_06c_hypothesis_reserve_bridging_always_blocked(
    d_pre: int,
    d_post: int,
) -> None:
    with pytest.raises(w4f.Wave4FTemporalSealError, match="RESERVE_BRIDGING"):
        w4f.validate_mode_a_days_1d_4f(np.asarray([d_pre, d_post], dtype=np.int64))


def test_07_portable_repo_root_and_upstream_pins_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catch 4: Wave 4F REPO_ROOT resolves portably without hardcoded user paths."""
    src_text = PROD_PATH.read_text(encoding="utf-8")
    assert "/home/gonzalo" not in src_text
    assert "/home/gpic" not in src_text

    expected_root = Path(__file__).resolve().parents[2]
    monkeypatch.delenv("MARS_TITAN_REPO_ROOT", raising=False)
    assert w4f._resolve_wave4f_repo_root() == expected_root
    assert w4f.REPO_ROOT == expected_root
    verified_default = w4f.verify_wave4f_upstream_pins()
    assert len(verified_default) == len(w4f.PINNED_W4F_UPSTREAM) == 6

    # Relocated checkout via MARS_TITAN_REPO_ROOT env override fails closed when files are missing
    empty_root = tmp_path / "relocated_empty"
    empty_root.mkdir()
    monkeypatch.setenv("MARS_TITAN_REPO_ROOT", str(empty_root))
    assert w4f._resolve_wave4f_repo_root() == empty_root.resolve()
    with pytest.raises(w4f.Wave4FSealError, match="UPSTREAM_PIN_MISSING"):
        w4f.verify_wave4f_upstream_pins()

    # Relocated checkout containing the 6 pinned files verifies cleanly at arbitrary path!
    reloc_root = tmp_path / "relocated_checkout"
    for _k, (rel_p, _sha) in w4f.PINNED_W4F_UPSTREAM.items():
        dst = reloc_root / rel_p
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((expected_root / rel_p).read_bytes())
    monkeypatch.setenv("MARS_TITAN_REPO_ROOT", str(reloc_root))
    verified_reloc = w4f.verify_wave4f_upstream_pins()
    assert verified_reloc == verified_default


def test_w2c_wave4f_window2_continuous_expanding_and_upstream_pins() -> None:
    """W2-C: Wave4FConfig & validators support continuous_expanding + 6/6 upstream pins PASS."""
    # 1. verify_wave4f_upstream_pins() passes 6/6 with synced wave4e SHA-256!
    verified = w4f.verify_wave4f_upstream_pins()
    assert len(verified) == 6

    # 2. Default mode_a_reserve_sealed unchanged; unknown protocol_mode fails closed
    with pytest.raises(w4f.Wave4FTemporalSealError, match="RESERVE_2006_2009_FORBIDDEN"):
        w4f.validate_mode_a_day_scalar_4f(13500)
    with pytest.raises(w4f.Wave4FTemporalSealError, match="INVALID_PROTOCOL_MODE"):
        w4f.Wave4FConfig(protocol_mode="unknown_mode")

    # 3. continuous_expanding spans 1926 -> 2006..2009 -> 2015..2017 -> 2020
    cont = np.array([-16071, 0, 13148, 13149, 13800, 14609, 14610, 17531, 18627], dtype=np.int64)
    out_d = w4f.validate_mode_a_days_1d_4f(cont, "cont", protocol_mode="continuous_expanding")
    assert np.array_equal(out_d, cont)
    c_p, m_p = w4f.validate_mode_a_pair_4f(13148, 14610, protocol_mode="continuous_expanding")
    assert (c_p, m_p) == (13148, 14610)

    # Still blocks < -16071, EVAL 18628, Mode B 19723, and inverted pair (mat < cur)!
    for bad_d in (-16072, 18628, 19723):
        with pytest.raises(w4f.Wave4FTemporalSealError):
            w4f.validate_mode_a_day_scalar_4f(bad_d, protocol_mode="continuous_expanding")
    with pytest.raises(w4f.Wave4FTemporalSealError, match="CAUSAL_MATURITY_INVERTED"):
        w4f.validate_mode_a_pair_4f(14610, 13148, protocol_mode="continuous_expanding")

    # 4. MultiAgentArena4F.step under continuous_expanding crosses 2005->2006..2009->2010
    cfg_w2 = w4f.Wave4FConfig(
        family="F1",
        domain="US",
        action_dim=2,
        state_dim=8,
        hidden_dim=16,
        protocol_mode="continuous_expanding",
    )
    px = [100_000_000_000, 100_000_000_000]
    sig_q32 = [int(0.02 * (1 << 32)), int(0.02 * (1 << 32))]
    adv_m = [10**12, 10**12]
    with w4f.Wave4FMultiAgentArena(
        cfg_w2,
        fm8_partition_ids=np.array([17, 17], dtype=np.int64),
        init_close_px_i64=px,
    ) as arena:
        # Cross 2005->2010 boundary cleanly under continuous_expanding (default sealed blocks it;
        # stepping inside [13149..14609] awaits unowned wave4c protocol_mode support)
        for step_day in (13148, 14610):
            rec = arena.step(
                day_int=step_day,
                prev_close_px_i64=px,
                open_px_i64=px,
                low_px_i64=px,
                close_px_i64=px,
                adv_micro=adv_m,
                sigma_q32=sig_q32,
                desired_delta_qty_micro=[0, 0],
                new_session_day=True,
            )
            assert rec.day_int == step_day
        with pytest.raises(w4f.Wave4FTemporalSealError, match="EVAL_OR_POST_CAP_FORBIDDEN"):
            arena.step(
                day_int=18628,
                prev_close_px_i64=px,
                open_px_i64=px,
                low_px_i64=px,
                close_px_i64=px,
                adv_micro=adv_m,
                sigma_q32=sig_q32,
                desired_delta_qty_micro=[0, 0],
                new_session_day=True,
            )
    cfg_sealed = w4f.Wave4FConfig(
        family="F1",
        domain="US",
        action_dim=2,
        state_dim=8,
        hidden_dim=16,
    )
    with w4f.Wave4FMultiAgentArena(
        cfg_sealed,
        fm8_partition_ids=np.array([17, 17], dtype=np.int64),
        init_close_px_i64=px,
    ) as arena_sealed:
        arena_sealed.step(
            day_int=13148,
            prev_close_px_i64=px,
            open_px_i64=px,
            low_px_i64=px,
            close_px_i64=px,
            adv_micro=adv_m,
            sigma_q32=sig_q32,
            desired_delta_qty_micro=[0, 0],
            new_session_day=True,
        )
        with pytest.raises(w4f.Wave4FTemporalSealError, match="RESERVE_BRIDGING_STEP_FORBIDDEN"):
            arena_sealed.step(
                day_int=14610,
                prev_close_px_i64=px,
                open_px_i64=px,
                low_px_i64=px,
                close_px_i64=px,
                adv_micro=adv_m,
                sigma_q32=sig_q32,
                desired_delta_qty_micro=[0, 0],
                new_session_day=True,
            )


def test_wave4f_ville_boundary_dynamic_breadth_and_upstream_pins():
    """Verify Wave 4F Ville Gaussian-mixture boundary, dynamic breadth N=64..15300, and pins."""
    # 1. Upstream SHA-256 pins MUST pass 100%
    from mars_titan.v15.rl_worlds import wave4e_neural_cvar_calql_5family_rl as w4e

    pins_4e = w4e.verify_wave4e_upstream_pins()
    assert len(pins_4e) >= 1 and all(v["verified"] is True for v in pins_4e.values())
    pins_4f = w4f.verify_wave4f_upstream_pins()
    assert "wave4e_neural_cvar_calql" in pins_4f and len(pins_4f["wave4e_neural_cvar_calql"]) == 64

    # 2. Exact one-sided Ville Gaussian mixture boundary z_ville ~ 2.77..2.86 (vs Bonferroni 5.18)
    z50 = w4f.compute_ville_gaussian_mixture_z_4f(50, alpha=0.05, k0=10.0)
    z250 = w4f.compute_ville_gaussian_mixture_z_4f(250, alpha=0.05, k0=10.0)
    assert 2.5 < z50 < 3.0 and 2.5 < z250 < 3.1

    # Anytime false-positive rate <= 5% under white noise AND > 98% power on real IC=+0.0897!
    rng = np.random.default_rng(777)
    n_trials = 800
    k_max = 120
    ks = np.arange(20, k_max + 1, dtype=np.int64)
    z_grid = np.array([w4f.compute_ville_gaussian_mixture_z_4f(int(k)) for k in ks])
    eps = rng.normal(0.0, 1.0, size=(n_trials, k_max))
    csum = np.cumsum(eps, axis=1)[:, ks - 1]
    t_null = csum / np.sqrt(ks)[None, :]
    fp_rate = float(np.mean(np.any(t_null >= z_grid[None, :], axis=1)))
    assert fp_rate <= 0.05

    # Real signal (mean_ic = 0.0897, std = 0.15, N = 500) -> power > 98%!
    sig_draws = rng.normal(0.0897, 0.15, size=(500, 500))
    t_sig = sig_draws.mean(axis=1) / (sig_draws.std(axis=1, ddof=1) / np.sqrt(500.0))
    z500 = w4f.compute_ville_gaussian_mixture_z_4f(500)
    assert float(np.mean(t_sig >= z500)) > 0.98

    # Causal IC shrinkage: real alpha (true IC ~ 0.09, T=250, N=64) passes with Ville,
    # while legacy OFF (Bonferroni z_seq ~ 5.18) gives strictly smaller shrinkage; white noise == 0!
    t_hist, n_hist = 250, 64
    a_real = rng.normal(0.0, 1.0, size=(t_hist, n_hist))
    r_real = 0.09 * a_real + np.sqrt(1.0 - 0.09**2) * rng.normal(0.0, 1.0, size=(t_hist, n_hist))
    s_ville = w4f.compute_causal_ic_shrinkage_4f(
        a_real, r_real, min_steps=20, use_ville_boundary=True
    )
    s_leg = w4f.compute_causal_ic_shrinkage_4f(
        a_real, r_real, min_steps=20, use_ville_boundary=False
    )
    assert s_ville > 0.04 and s_ville > s_leg

    # Pure white noise yields exact 0.0 shrinkage (zero turnover!)
    a_null = rng.normal(0.0, 1.0, size=(t_hist, n_hist))
    r_null = rng.normal(0.0, 1.0, size=(t_hist, n_hist))
    s_null = w4f.compute_causal_ic_shrinkage_4f(
        a_null, r_null, min_steps=20, use_ville_boundary=True
    )
    assert s_null == 0.0

    # 3. StandaloneFamilyArenaPolicy4F forwards dynamic breadth + decoupled g_epi + protocol_mode
    cfg_4f = w4f.Wave4FConfig(
        family="F5",
        enabled=True,
        action_dim=64,
        use_breadth_invariant_critic=True,
        use_decoupled_g_epi=True,
        use_ville_ic_boundary=True,
        protocol_mode=w4f.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    )
    policy = w4f.StandaloneFamilyArenaPolicy4F(cfg_4f)
    assert policy.neural_agent.config.use_breadth_invariant_critic is True
    assert policy.neural_agent.config.use_decoupled_g_epi is True
    assert policy.neural_agent.config.protocol_mode == w4f.PROTOCOL_MODE_CONTINUOUS_EXPANDING

    for n_dyn in (64, 500, 4096, 15300):
        a_dyn = rng.normal(0.0, 0.01, size=n_dyn).astype(np.float64)
        s_dyn = np.full(n_dyn, 0.02, dtype=np.float64)
        w_cur = np.zeros(n_dyn, dtype=np.float64)
        adv_dyn = np.full(n_dyn, 5e7, dtype=np.float64)
        act_dyn = np.ones(n_dyn, dtype=np.bool_)
        halt_dyn = np.zeros(n_dyn, dtype=np.bool_)
        prop = policy.propose_target_weights(
            stage="PRE_SFT_SPEC_RL",
            alpha_t=a_dyn,
            sigma_t=s_dyn,
            w_live=w_cur,
            valid_mask=act_dyn,
            halt_mask=halt_dyn,
            adv_usd_t=adv_dyn,
            nav_usd=1_000_000.0,
            drawdown_cur=0.0,
            ic_shrink=s_ville,
            step_frac=0.5,
        )
        w_tgt = prop["w_target"]
        assert w_tgt.shape == (n_dyn,) and bool(np.all(np.isfinite(w_tgt)))


def test_wave4f_r2_ville_legal_corners_and_cn_window2_gfc_episode():
    """R2 regressions: Ville upper-bracket expansion across all legal corners + CN GFC episode."""
    import math

    # 1. [W0C-P1-1] Exact FP64 Ville root across ALL extreme legal (k, alpha, k0) corners!
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    corners = [
        (5, 0.05, 500.0),
        (2, 0.05, 500.0),
        (1, 1e-4, 500.0),
        (1, 0.25, 1.0),
        (10_000_000, 1e-4, 1.0),
        (10_000_000, 0.05, 500.0),
        (20, 0.05, 10.0),
        (250, 0.05, 10.0),
    ]
    for k_val, alpha_val, k0_val in corners:
        z_star = w4f.compute_ville_gaussian_mixture_z_4f(k_val, alpha=alpha_val, k0=k0_val)
        assert math.isfinite(z_star) and z_star > 0.0
        scale = math.sqrt(float(k_val) / (float(k_val) + float(k0_val)))
        pref = 2.0 * math.sqrt(float(k0_val) / (float(k_val) + float(k0_val)))
        u = z_star * scale
        phi_u = 0.5 * math.erfc(-u * inv_sqrt2)
        m_val = pref * phi_u * math.exp(0.5 * u * u)
        target = 1.0 / alpha_val
        assert abs(m_val - target) / target < 1e-13
    # Confirm extreme corners exceed old 16.0 ceiling cleanly
    assert w4f.compute_ville_gaussian_mixture_z_4f(5, alpha=0.05, k0=500.0) > 21.0
    assert w4f.compute_ville_gaussian_mixture_z_4f(1, alpha=1e-4, k0=500.0) > 90.0

    # 2. [W0C-CARBON-P1-1] run_arena_episode_4f(domain="CN") on 2008 GFC [14080..14090]
    days_gfc = np.array(
        [14080, 14081, 14082, 14083, 14086, 14087, 14088, 14089, 14090],
        dtype=np.int64,
    )
    t_len, n_a = days_gfc.size, 6
    rng = np.random.default_rng(2008)
    base_px = np.full((t_len, n_a), 20_000_000, dtype=np.int64)
    cn_panel = {
        "day_ints": days_gfc,
        "fm8_partition_ids": np.full((n_a,), 35, dtype=np.int64),
        "open_px_i64": base_px.copy(),
        "low_px_i64": (base_px * 99) // 100,
        "close_px_i64": base_px.copy(),
        "adv_micro": np.full((t_len, n_a), 50_000_000_000, dtype=np.int64),
        "sigma_q32": np.full((t_len, n_a), int(0.02 * (1 << 32)), dtype=np.int64),
        "alpha_panel": rng.normal(0.0, 0.008, size=(t_len, n_a)).astype(np.float64),
        "sigma_panel": np.full((t_len, n_a), 0.02, dtype=np.float64),
        "valid_mask": np.ones((t_len, n_a), dtype=np.bool_),
        "halt_mask": np.zeros((t_len, n_a), dtype=np.bool_),
        "source_name": "synthetic_cn_gfc_window2_test",
    }
    # Verify wave4e upstream pin bit-exact (without touching concurrent W5 wave4c pin)
    w4e_pin_only = {"wave4e_neural_cvar_calql": w4f.PINNED_W4F_UPSTREAM["wave4e_neural_cvar_calql"]}
    assert len(w4f.verify_wave4f_upstream_pins(expected_pins=w4e_pin_only)) == 1

    cfg_cn_cont = w4f.Wave4FConfig(
        family="F5",
        domain="CN",
        action_dim=n_a,
        verify_pins=False,
        protocol_mode=w4f.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    )
    res_cn = w4f.run_arena_episode_4f(config=cfg_cn_cont, panel=cn_panel, stage="PRE_SFT_SPEC_RL")
    assert res_cn["n_steps"] == t_len - 1
    assert res_cn["max_ledger_residual_femto"] == 0

    # Default mode_a_reserve_sealed MUST still fail closed on CN GFC [14080..14090]!
    cfg_cn_sealed = w4f.Wave4FConfig(
        family="F5",
        domain="CN",
        action_dim=n_a,
        verify_pins=False,
        protocol_mode=w4f.PROTOCOL_MODE_RESERVE_SEALED,
    )
    with pytest.raises(w4f.Wave4FTemporalSealError):
        w4f.run_arena_episode_4f(config=cfg_cn_sealed, panel=cn_panel, stage="PRE_SFT_SPEC_RL")

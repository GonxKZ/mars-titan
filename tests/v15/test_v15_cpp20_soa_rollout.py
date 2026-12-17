"""Comprehensive Verification Suite for V15 Commit 3A C++20 SoA Multi-Step Rollout Engine.

Validates:
1. C ABI layout & alignment + UBSan shared-library roundtrip (`sanitize_ubsan=True`).
2. Literal 0-bit SHA-256 parity on the canonical 3-market 10-step golden rollout
   (`08152b1b39337f940b8b9426778da1e31e140e376241565ee6d422eb0de2fd77`) across B=1 & B=8 worlds.
3. OpenMP thread-count determinism (`OMP_NUM_THREADS=1` vs `8`, both in-process & subprocess).
4. Pure IEEE-754 `FP32`/`FP64` enforcement (`#1934`), rejecting sub-FP32 floats & active autocast.
5. `Mode A` (`< 2024-01-01T00:00:00Z`) hard seal, `FM-8` zero cross-market bleed, & zero lookahead.
6. Fail-closed zero-copy buffer aliasing/non-contiguity/NaN/Inf/overflow & atomic rollback.
7. Deterministic Hypothesis (`derandomize=True`, `#1694`) property tests against `WorldStepperV3`.
8. Real measured `µs/step` wall-clock speedup (`>= 20x`, `<= 10 µs/step`) vs `WorldStepperV3`.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from enum import IntEnum
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.v15.contracts.types import SEAL_CUTOFF_TS_NS, DataMode, SealViolationError
from mars_titan.v15.rl_worlds.exact_math_py import (
    CANONICAL_10STEP_FULL_STATE_GOLDEN_SHA256,
    FEMTO_SCALE,
    I64_MIN,
    LN2_Q32,
    PRICE_TICK_SCALE,
    Q32_ONE,
    QTY_MICRO_SCALE,
    TRAD_BITS_DEFAULT_OPEN,
    V15_CN_BOARD_MAIN,
    V15_MARKET_CN_A,
    V15_MARKET_CRYPTO_24X7,
    V15_MARKET_US_EQ,
    V15_SIM_ARITH_OVERFLOW,
    V15_SIM_OK,
    AssetStateV3Py,
    BarInputV3Py,
    FlatBookL2Py,
)
from mars_titan.v15.rl_worlds.rollout_soa_bridge import (
    V15_ROLLOUT_BUFFER_ALIASING,
    V15_ROLLOUT_FM8_VIOLATION,
    V15_ROLLOUT_MAX_THREADS,
    V15_ROLLOUT_SEAL_VIOLATION,
    V15RolloutSoABridge,
    WorldStepperV3SoA,
    build_v15_rollout_soa_library,
)
from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig, WorldStepperV3


def _build_canonical_10step_fixture() -> tuple[
    list[AssetStateV3Py],
    list[FlatBookL2Py],
    WorldStepperConfig,
    list[list[BarInputV3Py]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]:
    """Exact canonical 3-market 10-step rollout matching sealed golden SHA-256."""
    assets = [
        AssetStateV3Py(
            asset_uid=0x062692A32FC91F0E,
            lot_size_micro=QTY_MICRO_SCALE,
            market_id=V15_MARKET_US_EQ,
        ),
        AssetStateV3Py(
            asset_uid=0x21038F169B17844F,
            lot_size_micro=100 * QTY_MICRO_SCALE,
            market_id=V15_MARKET_CN_A,
            board_type=V15_CN_BOARD_MAIN,
            odd_lot_exit=1,
        ),
        AssetStateV3Py(
            asset_uid=0x3F0E9D856D9BD15C,
            lot_size_micro=1,
            market_id=V15_MARKET_CRYPTO_24X7,
        ),
    ]
    books = [FlatBookL2Py(), FlatBookL2Py(), FlatBookL2Py()]
    cfg = WorldStepperConfig(
        world_seed=42,
        env_id=3,
        rho_ow_step_q32=LN2_Q32,
        rho_refill_q32=Q32_ONE // 100,
        ow_lambda_trans_q32=Q32_ONE // 2,
        ow_lambda_perm_q32=Q32_ONE // 4,
        backend="cpp",
        enforce_margin_and_bankruptcy=False,  # Legacy ABI for frozen 08152b1b golden SHA
    )
    t_cnt, n_cnt = 10, 3
    dec_ts = np.empty(t_cnt, dtype=np.int64)
    open_ts = np.empty(t_cnt, dtype=np.int64)
    close_ts = np.empty(t_cnt, dtype=np.int64)
    bid_px = np.empty((t_cnt, n_cnt), dtype=np.int64)
    bid_qty = np.empty((t_cnt, n_cnt), dtype=np.int64)
    ask_px = np.empty((t_cnt, n_cnt), dtype=np.int64)
    ask_qty = np.empty((t_cnt, n_cnt), dtype=np.int64)

    bars_by_step: list[list[BarInputV3Py]] = []
    for step in range(t_cnt):
        dec_ts[step] = 1_700_000_000_000_000_000 + step * 86_400_000_000_000
        open_ts[step] = dec_ts[step] + 1_000_000_000
        close_ts[step] = open_ts[step] + 23_400_000_000_000
        row: list[BarInputV3Py] = []
        for i in range(n_cnt):
            prev_px = (50 + i * 20 + step) * PRICE_TICK_SCALE
            op_px = prev_px + 100_000_000
            cl_px = op_px + (250_000_000 if step % 2 == 0 else -150_000_000)
            row.append(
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
            bid_px[step, i] = op_px - 10_000_000
            bid_qty[step, i] = 500 * QTY_MICRO_SCALE
            ask_px[step, i] = op_px + 10_000_000
            ask_qty[step, i] = 500 * QTY_MICRO_SCALE
        bars_by_step.append(row)

    return (
        assets,
        books,
        cfg,
        bars_by_step,
        dec_ts,
        open_ts,
        close_ts,
        (
            bid_px,
            bid_qty,
            ask_px,
            ask_qty,
        ),
    )


def test_abi_layout_openmp_and_ubsan_roundtrip() -> None:
    bridge = V15RolloutSoABridge.get_default(sanitize_ubsan=False)
    lay = bridge.verify_abi_layout()
    assert lay["sizeof_world_config"] == 64
    assert lay["alignof_world_config"] == 8
    assert lay["sizeof_exec_params"] == 24
    assert lay["openmp_enabled"] == 1

    # Full UBSan-instrumented shared library roundtrip on canonical 10-step golden rollout!
    ubsan_bridge = V15RolloutSoABridge.get_default(sanitize_ubsan=True)
    ubsan_lay = ubsan_bridge.verify_abi_layout()
    assert ubsan_lay["openmp_enabled"] == 1

    assets, books, cfg, bars_by_step, dec_ts, open_ts, close_ts, quotes = (
        _build_canonical_10step_fixture()
    )
    soa = WorldStepperV3SoA(
        assets,
        1_000_000 * FEMTO_SCALE,
        n_worlds=4,
        config=cfg,
        initial_books=books,
        bridge=ubsan_bridge,
    )
    res = soa.rollout_from_bars(
        bars_by_step,
        decision_ts_ns=dec_ts,
        open_ts_ns=open_ts,
        close_ts_ns=close_ts,
        book_top_quotes=quotes,
        omp_num_threads=4,
        compute_sha256=True,
        return_final_states=True,
    )
    assert res.status == V15_SIM_OK
    for w in range(4):
        assert res.trajectory_sha256_hex(w) == CANONICAL_10STEP_FULL_STATE_GOLDEN_SHA256


def test_canonical_10step_golden_sha256_and_world_stepper_v3_parity() -> None:
    assets, books, cfg, bars_by_step, dec_ts, open_ts, close_ts, quotes = (
        _build_canonical_10step_fixture()
    )
    soa = WorldStepperV3SoA(
        assets,
        1_000_000 * FEMTO_SCALE,
        n_worlds=8,
        config=cfg,
        initial_books=books,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    parity = soa.verify_parity_with_world_stepper(
        bars_by_step,
        decision_ts_ns=dec_ts.tolist(),
        open_ts_ns=open_ts.tolist(),
        close_ts_ns=close_ts.tolist(),
        book_top_quotes=quotes,
        world_idx=0,
    )
    assert parity["parity_ok"] is True
    assert parity["trajectory_sha256"] == CANONICAL_10STEP_FULL_STATE_GOLDEN_SHA256
    assert parity["n_steps"] == 10

    # All 8 parallel worlds match sealed golden SHA-256 bit-for-bit!
    res_b8 = soa.rollout_from_bars(
        bars_by_step,
        decision_ts_ns=dec_ts,
        open_ts_ns=open_ts,
        close_ts_ns=close_ts,
        book_top_quotes=quotes,
        omp_num_threads=8,
        return_final_states=True,
    )
    for w in range(8):
        assert res_b8.trajectory_sha256_hex(w) == CANONICAL_10STEP_FULL_STATE_GOLDEN_SHA256

    # Checkpoint-split resumption: steps 0..4 -> checkpoint -> steps 5..9 matches 10-step bit-exact!
    soa_p1 = WorldStepperV3SoA(
        assets, 1_000_000 * FEMTO_SCALE, n_worlds=2, config=cfg, initial_books=books
    )
    q_p1 = tuple(arr[:5].copy() for arr in quotes)
    r_p1 = soa_p1.rollout_from_bars(
        bars_by_step[:5],
        decision_ts_ns=dec_ts[:5],
        open_ts_ns=open_ts[:5],
        close_ts_ns=close_ts[:5],
        book_top_quotes=q_p1,
        return_final_states=True,
    )
    assert (
        r_p1.final_assets is not None
        and r_p1.final_accounts is not None
        and r_p1.final_books is not None
    )
    # Pending dividend booked at step 2 MUST carry across checkpoint and settle at step 5!
    assert r_p1.final_accounts[0].receivable_femto > 0
    soa_p2 = WorldStepperV3SoA(
        r_p1.final_assets,
        initial_accounts=r_p1.final_accounts,
        config=cfg,
        initial_books=r_p1.final_books,
    )
    q_p2 = tuple(arr[5:].copy() for arr in quotes)
    r_p2 = soa_p2.rollout_from_bars(
        bars_by_step[5:],
        decision_ts_ns=dec_ts[5:],
        open_ts_ns=open_ts[5:],
        close_ts_ns=close_ts[5:],
        book_top_quotes=q_p2,
        return_final_states=True,
    )
    assert r_p2.final_accounts is not None and res_b8.final_accounts is not None
    assert r_p2.final_accounts[0].receivable_femto == 0
    assert r_p2.final_accounts[0] == res_b8.final_accounts[0]
    assert np.array_equal(r_p2.out_nav[0], res_b8.out_nav[0, 5:])
    assert np.array_equal(r_p2.out_positions[0], res_b8.out_positions[0, 5:])


def test_omp_num_threads_1_vs_8_invariance_inprocess_and_subprocess() -> None:
    b_cnt, t_cnt, n_cnt, f_cnt = 16, 48, 6, 4
    rng = np.random.default_rng(2026)

    base_assets = [
        AssetStateV3Py(
            asset_uid=10_000 + i,
            lot_size_micro=100 * QTY_MICRO_SCALE if (i % 3 == 1) else QTY_MICRO_SCALE,
            market_id=[V15_MARKET_US_EQ, V15_MARKET_CN_A, V15_MARKET_CRYPTO_24X7][i % 3],
            board_type=V15_CN_BOARD_MAIN if (i % 3 == 1) else 0,
            odd_lot_exit=1 if (i % 3 == 1) else 0,
        )
        for i in range(n_cnt)
    ]
    cfgs = [WorldStepperConfig(world_seed=100 + w, env_id=w) for w in range(b_cnt)]
    soa = WorldStepperV3SoA(
        base_assets,
        [1_000_000 * FEMTO_SCALE + w * 50_000 * FEMTO_SCALE for w in range(b_cnt)],
        n_worlds=b_cnt,
        config=cfgs,
    )

    dec_ts = 1_600_000_000_000_000_000 + np.arange(t_cnt, dtype=np.int64) * 86_400_000_000_000
    open_ts = dec_ts + 1_000_000_000
    close_ts = open_ts + 23_400_000_000_000
    prev_px = rng.integers(40, 150, size=(t_cnt, n_cnt), dtype=np.int64) * PRICE_TICK_SCALE
    open_px = prev_px + 50_000_000
    close_px = open_px + rng.integers(-200, 201, size=(t_cnt, n_cnt), dtype=np.int64) * 1_000_000
    adv = np.full((t_cnt, n_cnt), 5_000_000 * QTY_MICRO_SCALE, dtype=np.int64)
    sigma = np.full((t_cnt, n_cnt), Q32_ONE // 40, dtype=np.int64)
    comm = np.full((t_cnt, n_cnt), 150_000, dtype=np.int64)

    # Test ALL 3 action modes under omp_num_threads=1 vs 8
    qty = rng.integers(-200, 201, size=(b_cnt, t_cnt, n_cnt), dtype=np.int64) * QTY_MICRO_SCALE
    tw = rng.uniform(-0.3, 0.3, size=(b_cnt, t_cnt, n_cnt)).astype(np.float64)
    feats = rng.normal(0.0, 1.0, size=(t_cnt, n_cnt, f_cnt)).astype(np.float32)
    pw = rng.normal(0.0, 0.25, size=(b_cnt, f_cnt)).astype(np.float32)
    pb = rng.normal(0.0, 0.05, size=(b_cnt,)).astype(np.float32)

    for kwargs in (
        {"target_delta_qty_micro": qty},
        {"target_weights": tw, "max_abs_weight": 0.25, "gross_leverage_cap": 0.8},
        {
            "features": feats,
            "policy_weights": pw,
            "policy_bias": pb,
            "max_abs_weight": 0.25,
            "gross_leverage_cap": 0.8,
            "use_softsign": True,
        },
    ):
        r1 = soa.rollout_soa(
            decision_ts_ns=dec_ts,
            open_ts_ns=open_ts,
            close_ts_ns=close_ts,
            prev_close_px_i64=prev_px,
            open_px_i64=open_px,
            close_px_i64=close_px,
            adv_micro=adv,
            sigma_q32=sigma,
            commission_ppb=comm,
            omp_num_threads=1,
            compute_sha256=True,
            **kwargs,
        )
        r8 = soa.rollout_soa(
            decision_ts_ns=dec_ts,
            open_ts_ns=open_ts,
            close_ts_ns=close_ts,
            prev_close_px_i64=prev_px,
            open_px_i64=open_px,
            close_px_i64=close_px,
            adv_micro=adv,
            sigma_q32=sigma,
            commission_ppb=comm,
            omp_num_threads=8,
            compute_sha256=True,
            **kwargs,
        )
        assert np.array_equal(r1.out_nav, r8.out_nav)
        assert np.array_equal(r1.out_cash, r8.out_cash)
        assert np.array_equal(r1.out_positions, r8.out_positions)
        assert np.array_equal(r1.out_step_costs, r8.out_step_costs)
        assert r1.out_sha256_per_world is not None and r8.out_sha256_per_world is not None
        assert np.array_equal(r1.out_sha256_per_world, r8.out_sha256_per_world)

    # Subprocess OMP_NUM_THREADS=1 vs OMP_NUM_THREADS=8 invariance (omp_num_threads=0 inherits env!)
    script = (
        "import numpy as np\n"
        "from mars_titan.v15.rl_worlds.exact_math_py import ("
        "FEMTO_SCALE, PRICE_TICK_SCALE, QTY_MICRO_SCALE, V15_MARKET_US_EQ, AssetStateV3Py)\n"
        "from mars_titan.v15.rl_worlds.rollout_soa_bridge import WorldStepperV3SoA\n"
        "rng = np.random.default_rng(77)\n"
        "B, T, N, F = 16, 32, 4, 3\n"
        "assets = [AssetStateV3Py(asset_uid=i+1, market_id=V15_MARKET_US_EQ) for i in range(N)]\n"
        "soa = WorldStepperV3SoA(assets, 1_000_000 * FEMTO_SCALE, n_worlds=B)\n"
        "dec = 1_600_000_000_000_000_000 + np.arange(T, dtype=np.int64) * 86_400_000_000_000\n"
        "px = rng.integers(50, 120, size=(T, N), dtype=np.int64) * PRICE_TICK_SCALE\n"
        "feats = rng.normal(0.0, 1.0, size=(T, N, F)).astype(np.float64)\n"
        "pw = rng.normal(0.0, 0.2, size=(B, F)).astype(np.float64)\n"
        "res = soa.rollout_soa(decision_ts_ns=dec, open_ts_ns=dec+1000, close_ts_ns=dec+2000, "
        "prev_close_px_i64=px, open_px_i64=px, close_px_i64=px+1000000, "
        "features=feats, policy_weights=pw, use_softsign=True, omp_num_threads=0)\n"
        "print('|'.join(res.trajectory_sha256_hex(w) for w in range(B)))\n"
    )
    digests = []
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    for n_thr in ("1", "8"):
        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{repo_src}{os.pathsep}{existing_pp}" if existing_pp else repo_src
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = n_thr
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        digests.append(proc.stdout.strip())
    assert digests[0] == digests[1] and len(digests[0].split("|")) == 16


def test_1934_pure_ieee_fp32_fp64_and_autocast_rejection() -> None:
    b_cnt, t_cnt, n_cnt, f_cnt = 2, 4, 2, 3
    assets = [AssetStateV3Py(asset_uid=i + 1, market_id=V15_MARKET_US_EQ) for i in range(n_cnt)]
    soa = WorldStepperV3SoA(assets, 1_000_000 * FEMTO_SCALE, n_worlds=b_cnt)
    dec = 1_600_000_000_000_000_000 + np.arange(t_cnt, dtype=np.int64) * 86_400_000_000_000
    px = np.full((t_cnt, n_cnt), 100 * PRICE_TICK_SCALE, dtype=np.int64)
    base_kw = {
        "decision_ts_ns": dec,
        "open_ts_ns": dec + 1000,
        "close_ts_ns": dec + 2000,
        "prev_close_px_i64": px,
        "open_px_i64": px,
        "close_px_i64": px,
    }

    # 1. Pure IEEE FP32 Torch & NumPy accepted and 0-bit identical to explicit float64 promotion
    tw_f32_np = np.full((b_cnt, t_cnt, n_cnt), 0.15, dtype=np.float32)
    tw_f32_pt = torch.from_numpy(tw_f32_np.copy())
    tw_f64_np = tw_f32_np.astype(np.float64)
    r_np32 = soa.rollout_soa(**base_kw, target_weights=tw_f32_np)
    r_pt32 = soa.rollout_soa(**base_kw, target_weights=tw_f32_pt)
    r_np64 = soa.rollout_soa(**base_kw, target_weights=tw_f64_np)
    assert np.array_equal(r_np32.out_positions, r_pt32.out_positions)
    assert np.array_equal(r_np32.out_positions, r_np64.out_positions)
    assert r_np32.trajectory_sha256_hex(0) == r_pt32.trajectory_sha256_hex(0)

    # 2. Sub-FP32 floats (np.float16, torch.float16, torch.bfloat16) & bool/int fail-closed!
    for bad_tw in (
        np.full((b_cnt, t_cnt, n_cnt), 0.1, dtype=np.float16),
        torch.full((b_cnt, t_cnt, n_cnt), 0.1, dtype=torch.float16),
        torch.full((b_cnt, t_cnt, n_cnt), 0.1, dtype=torch.bfloat16),
        torch.ones((b_cnt, t_cnt, n_cnt), dtype=torch.bool),
        np.ones((b_cnt, t_cnt, n_cnt), dtype=np.int32),
    ):
        with pytest.raises(TypeError, match="#1934"):
            soa.rollout_soa(**base_kw, target_weights=bad_tw)

    # Sub-FP32 features / policy_weights / scalar max_abs_weight rejected!
    good_f = np.ones((t_cnt, n_cnt, f_cnt), dtype=np.float32)
    good_w = np.ones((b_cnt, f_cnt), dtype=np.float32) * 0.1
    with pytest.raises(TypeError, match="#1934"):
        soa.rollout_soa(
            **base_kw,
            features=torch.ones((t_cnt, n_cnt, f_cnt), dtype=torch.bfloat16),
            policy_weights=good_w,
        )
    with pytest.raises(TypeError, match="#1934"):
        soa.rollout_soa(
            **base_kw,
            features=good_f,
            policy_weights=torch.ones((b_cnt, f_cnt), dtype=torch.float16),
        )
    with pytest.raises(TypeError, match="#1934"):
        soa.rollout_soa(
            **base_kw,
            target_weights=tw_f64_np,
            max_abs_weight=np.float16(0.5),  # type: ignore[arg-type]
        )

    # 3. Active torch.amp.autocast("cpu", dtype=torch.bfloat16) REJECTED fail-closed (#1934)!
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            soa.rollout_soa(**base_kw, target_weights=tw_f64_np)
        with pytest.raises(RuntimeError, match="#1934"):
            soa.rollout_soa(
                **base_kw,
                target_delta_qty_micro=np.zeros((t_cnt, n_cnt), dtype=np.int64),
            )


def test_mode_a_seal_fm8_isolation_and_zero_lookahead() -> None:
    t_cnt, n_cnt, f_cnt = 4, 2, 2
    mixed_assets = [
        AssetStateV3Py(asset_uid=101, market_id=V15_MARKET_US_EQ),
        AssetStateV3Py(asset_uid=202, market_id=V15_MARKET_CRYPTO_24X7, lot_size_micro=1),
    ]

    # Foreign DataMode enum rejected fail-closed!
    class ForeignMode(IntEnum):
        MODE_A_PRE2024 = 0

    with pytest.raises(TypeError, match="DataMode"):
        WorldStepperV3SoA(
            mixed_assets,
            1_000_000 * FEMTO_SCALE,
            data_mode=ForeignMode.MODE_A_PRE2024,  # type: ignore[arg-type]
        )

    # FM-8 single-market enforcement rejects mixed market world at construction
    with pytest.raises(ValueError, match="FM-8"):
        WorldStepperV3SoA(
            mixed_assets,
            1_000_000 * FEMTO_SCALE,
            enforce_fm8_single_market=True,
        )

    # Mode A seal rejects timestamps >= 2024-01-01T00:00:00Z with SealViolationError
    soa_a = WorldStepperV3SoA(
        mixed_assets, 1_000_000 * FEMTO_SCALE, n_worlds=2, data_mode=DataMode.MODE_A_PRE2024
    )
    dec_post2024 = SEAL_CUTOFF_TS_NS + np.arange(t_cnt, dtype=np.int64) * 86_400_000_000_000
    px = np.full((t_cnt, n_cnt), 100 * PRICE_TICK_SCALE, dtype=np.int64)
    qty = np.zeros((t_cnt, n_cnt), dtype=np.int64)
    with pytest.raises(SealViolationError):
        soa_a.rollout_soa(
            decision_ts_ns=dec_post2024,
            open_ts_ns=dec_post2024 + 1000,
            close_ts_ns=dec_post2024 + 2000,
            prev_close_px_i64=px,
            open_px_i64=px,
            close_px_i64=px,
            target_delta_qty_micro=qty,
        )

    # Mode B accepts post-2024 timestamps cleanly!
    soa_b = WorldStepperV3SoA(
        mixed_assets, 1_000_000 * FEMTO_SCALE, n_worlds=2, data_mode=DataMode.MODE_B_LIVE_T0
    )
    res_b = soa_b.rollout_soa(
        decision_ts_ns=dec_post2024,
        open_ts_ns=dec_post2024 + 1000,
        close_ts_ns=dec_post2024 + 2000,
        prev_close_px_i64=px,
        open_px_i64=px,
        close_px_i64=px,
        target_delta_qty_micro=qty,
    )
    assert res_b.status == V15_SIM_OK

    # FM-8 zero cross-market bleed & zero-lookahead causality under LINEAR_POLICY & TARGET_WEIGHT
    dec_a = 1_650_000_000_000_000_000 + np.arange(t_cnt, dtype=np.int64) * 86_400_000_000_000
    feats = np.full((t_cnt, n_cnt, f_cnt), 0.4, dtype=np.float64)
    pw = np.full((2, f_cnt), 0.5, dtype=np.float64)
    r_base = soa_a.rollout_soa(
        decision_ts_ns=dec_a,
        open_ts_ns=dec_a + 1000,
        close_ts_ns=dec_a + 2000,
        prev_close_px_i64=px,
        open_px_i64=px,
        close_px_i64=px,
        features=feats,
        policy_weights=pw,
        max_abs_weight=0.8,
        gross_leverage_cap=0.5,
        use_softsign=True,
        record_trades=True,
    )
    feats_shock = feats.copy()
    feats_shock[0, 1, :] = 1000.0  # Shock CRYPTO_24X7 at t=0
    r_shock = soa_a.rollout_soa(
        decision_ts_ns=dec_a,
        open_ts_ns=dec_a + 1000,
        close_ts_ns=dec_a + 2000,
        prev_close_px_i64=px,
        open_px_i64=px,
        close_px_i64=px,
        features=feats_shock,
        policy_weights=pw,
        max_abs_weight=0.8,
        gross_leverage_cap=0.5,
        use_softsign=True,
        record_trades=True,
    )
    assert r_base.out_exec_qty_micro is not None and r_shock.out_exec_qty_micro is not None
    # US_EQ (asset 0) step-0 executed quantity is 0-bit invariant to 1000x Crypto shock!
    assert np.array_equal(r_base.out_exec_qty_micro[:, 0, 0], r_shock.out_exec_qty_micro[:, 0, 0])
    assert int(r_base.out_exec_qty_micro[0, 0, 0]) != 0

    # Zero-lookahead: 10x close_px shock at t=0 has 0-bit effect on step-0 execution!
    close_shock = px.copy()
    close_shock[0, :] = 1000 * PRICE_TICK_SCALE
    r_cl = soa_a.rollout_soa(
        decision_ts_ns=dec_a,
        open_ts_ns=dec_a + 1000,
        close_ts_ns=dec_a + 2000,
        prev_close_px_i64=px,
        open_px_i64=px,
        close_px_i64=close_shock,
        features=feats,
        policy_weights=pw,
        max_abs_weight=0.8,
        gross_leverage_cap=0.5,
        use_softsign=True,
        record_trades=True,
    )
    assert r_cl.out_exec_qty_micro is not None
    assert np.array_equal(r_base.out_exec_qty_micro[:, 0, :], r_cl.out_exec_qty_micro[:, 0, :])


def test_fail_closed_aliasing_readonly_nan_overflow_and_zero_copy_reuse() -> None:
    b_cnt, t_cnt, n_cnt = 4, 5, 2
    assets = [AssetStateV3Py(asset_uid=i + 1, market_id=V15_MARKET_US_EQ) for i in range(n_cnt)]
    soa = WorldStepperV3SoA(assets, 1_000_000 * FEMTO_SCALE, n_worlds=b_cnt)
    dec = 1_600_000_000_000_000_000 + np.arange(t_cnt, dtype=np.int64) * 86_400_000_000_000
    px = np.full((t_cnt, n_cnt), 100 * PRICE_TICK_SCALE, dtype=np.int64)
    qty = np.full((b_cnt, t_cnt, n_cnt), 10 * QTY_MICRO_SCALE, dtype=np.int64)

    # 1. Zero-copy pre-allocated output buffer reuse (exact object & pointer identity!)
    pre_nav = np.empty((b_cnt, t_cnt), dtype=np.float64)
    pre_cash = np.empty((b_cnt, t_cnt), dtype=np.float64)
    pre_pos = np.empty((b_cnt, t_cnt, n_cnt), dtype=np.int64)
    pre_cost = np.empty((b_cnt, t_cnt), dtype=np.float64)
    pre_sha = np.empty((b_cnt, 32), dtype=np.uint8)
    res = soa.rollout_soa(
        decision_ts_ns=dec,
        open_ts_ns=dec + 1000,
        close_ts_ns=dec + 2000,
        prev_close_px_i64=px,
        open_px_i64=px,
        close_px_i64=px,
        target_delta_qty_micro=qty,
        out_nav=pre_nav,
        out_cash=pre_cash,
        out_positions=pre_pos,
        out_step_costs=pre_cost,
        out_sha256_per_world=pre_sha,
    )
    assert res.out_nav is pre_nav
    assert res.out_cash is pre_cash
    assert res.out_positions is pre_pos
    assert res.out_step_costs is pre_cost
    assert res.out_sha256_per_world is pre_sha

    # 2. Overlapping C-contiguous views rejected fail-closed with ZERO mutation!
    flat = np.full(b_cnt * t_cnt + 2, -123.5, dtype=np.float64)
    v_nav = flat[: b_cnt * t_cnt].reshape(b_cnt, t_cnt)
    v_cash = flat[1 : b_cnt * t_cnt + 1].reshape(b_cnt, t_cnt)
    res_alias = soa.rollout_soa(
        decision_ts_ns=dec,
        open_ts_ns=dec + 1000,
        close_ts_ns=dec + 2000,
        prev_close_px_i64=px,
        open_px_i64=px,
        close_px_i64=px,
        target_delta_qty_micro=qty,
        out_nav=v_nav,
        out_cash=v_cash,
        raise_on_error=False,
    )
    assert res_alias.status == V15_ROLLOUT_BUFFER_ALIASING
    assert bool(np.all(flat == -123.5))

    # 3. Read-only & non-C-contiguous outputs rejected cleanly
    ro = np.empty((b_cnt, t_cnt), dtype=np.float64)
    ro.setflags(write=False)
    with pytest.raises(ValueError, match="writable"):
        soa.rollout_soa(
            decision_ts_ns=dec,
            open_ts_ns=dec + 1000,
            close_ts_ns=dec + 2000,
            prev_close_px_i64=px,
            open_px_i64=px,
            close_px_i64=px,
            target_delta_qty_micro=qty,
            out_nav=ro,
        )
    f_order = np.asfortranarray(np.empty((b_cnt, t_cnt), dtype=np.float64))
    with pytest.raises(ValueError, match="C-contiguous"):
        soa.rollout_soa(
            decision_ts_ns=dec,
            open_ts_ns=dec + 1000,
            close_ts_ns=dec + 2000,
            prev_close_px_i64=px,
            open_px_i64=px,
            close_px_i64=px,
            target_delta_qty_micro=qty,
            out_nav=f_order,
        )

    # 4. NaN / Inf policy inputs rejected cleanly
    tw_nan = np.zeros((b_cnt, t_cnt, n_cnt), dtype=np.float64)
    tw_nan[2, 3, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        soa.rollout_soa(
            decision_ts_ns=dec,
            open_ts_ns=dec + 1000,
            close_ts_ns=dec + 2000,
            prev_close_px_i64=px,
            open_px_i64=px,
            close_px_i64=px,
            target_weights=tw_nan,
        )

    # 5. Mid-rollout overflow triggers atomic rollback (sentinels preserved!)
    bad_qty = qty.copy()
    bad_qty[1, 3, 0] = I64_MIN
    sentinel_nav = np.full((b_cnt, t_cnt), -999.0, dtype=np.float64)
    res_ovf = soa.rollout_soa(
        decision_ts_ns=dec,
        open_ts_ns=dec + 1000,
        close_ts_ns=dec + 2000,
        prev_close_px_i64=px,
        open_px_i64=px,
        close_px_i64=px,
        target_delta_qty_micro=bad_qty,
        out_nav=sentinel_nav,
        raise_on_error=False,
    )
    assert res_ovf.status == V15_SIM_ARITH_OVERFLOW
    assert int(res_ovf.world_statuses[0]) == V15_SIM_OK
    assert int(res_ovf.world_statuses[1]) == V15_SIM_ARITH_OVERFLOW
    assert bool(np.all(sentinel_nav == -999.0))


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    n_steps=st.integers(min_value=1, max_value=8),
    n_assets=st.integers(min_value=1, max_value=4),
    seed=st.integers(min_value=0, max_value=10_000),
    use_books=st.booleans(),
)
def test_hypothesis_0bit_parity_against_world_stepper_v3(
    n_steps: int, n_assets: int, seed: int, use_books: bool
) -> None:
    rng = np.random.default_rng(seed)
    markets = [V15_MARKET_US_EQ, V15_MARKET_CN_A, V15_MARKET_CRYPTO_24X7]
    assets = [
        AssetStateV3Py(
            asset_uid=5000 + i,
            lot_size_micro=100 * QTY_MICRO_SCALE
            if markets[i % 3] == V15_MARKET_CN_A
            else QTY_MICRO_SCALE,
            market_id=markets[i % 3],
            board_type=V15_CN_BOARD_MAIN if markets[i % 3] == V15_MARKET_CN_A else 0,
            odd_lot_exit=1 if markets[i % 3] == V15_MARKET_CN_A else 0,
        )
        for i in range(n_assets)
    ]
    books = [FlatBookL2Py() for _ in range(n_assets)] if use_books else None
    cfg = WorldStepperConfig(world_seed=seed, env_id=1, backend="cpp")
    dec_ts = [1_600_000_000_000_000_000 + t * 86_400_000_000_000 for t in range(n_steps)]
    open_ts = [d + 1_000_000_000 for d in dec_ts]
    close_ts = [o + 23_400_000_000_000 for o in open_ts]

    bars_by_step: list[list[BarInputV3Py]] = []
    bid_px = np.empty((n_steps, n_assets), dtype=np.int64)
    bid_qty = np.empty((n_steps, n_assets), dtype=np.int64)
    ask_px = np.empty((n_steps, n_assets), dtype=np.int64)
    ask_qty = np.empty((n_steps, n_assets), dtype=np.int64)
    for t in range(n_steps):
        row: list[BarInputV3Py] = []
        for i in range(n_assets):
            p0 = int(rng.integers(20, 200)) * PRICE_TICK_SCALE
            op = p0 + int(rng.integers(-50, 51)) * 1_000_000
            cl = max(PRICE_TICK_SCALE, op + int(rng.integers(-100, 101)) * 1_000_000)
            dq = int(rng.integers(-300, 301)) * QTY_MICRO_SCALE
            row.append(
                BarInputV3Py(
                    prev_close_px_i64=p0,
                    open_px_i64=op,
                    close_px_i64=cl,
                    adv_micro=2_000_000 * QTY_MICRO_SCALE,
                    sigma_q32=Q32_ONE // 50,
                    commission_ppb=100_000,
                    target_delta_qty_micro=dq,
                    bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                    uptick_flag=1,
                    new_session_day=1,
                    has_book_l2=1 if use_books else 0,
                )
            )
            bid_px[t, i] = max(PRICE_TICK_SCALE, op - 10_000_000)
            bid_qty[t, i] = 400 * QTY_MICRO_SCALE
            ask_px[t, i] = op + 10_000_000
            ask_qty[t, i] = 400 * QTY_MICRO_SCALE
        bars_by_step.append(row)

    soa = WorldStepperV3SoA(
        assets,
        1_000_000 * FEMTO_SCALE,
        n_worlds=2,
        config=cfg,
        initial_books=books,
    )
    parity = soa.verify_parity_with_world_stepper(
        bars_by_step,
        decision_ts_ns=dec_ts,
        open_ts_ns=open_ts,
        close_ts_ns=close_ts,
        book_top_quotes=(bid_px, bid_qty, ask_px, ask_qty) if use_books else None,
        world_idx=0,
    )
    assert parity["parity_ok"] is True


@settings(max_examples=15, deadline=None, derandomize=True, database=None)
@given(
    n_worlds=st.integers(min_value=2, max_value=8),
    n_steps=st.integers(min_value=2, max_value=8),
    use_softsign=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_hypothesis_linear_policy_omp_invariance_and_fm8_isolation(
    n_worlds: int, n_steps: int, use_softsign: bool, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    n_assets, n_feat = 2, 3
    assets = [
        AssetStateV3Py(asset_uid=11, market_id=V15_MARKET_US_EQ),
        AssetStateV3Py(asset_uid=22, market_id=V15_MARKET_CRYPTO_24X7, lot_size_micro=1),
    ]
    soa = WorldStepperV3SoA(assets, 1_000_000 * FEMTO_SCALE, n_worlds=n_worlds)
    dec = 1_600_000_000_000_000_000 + np.arange(n_steps, dtype=np.int64) * 86_400_000_000_000
    px = rng.integers(50, 150, size=(n_steps, n_assets), dtype=np.int64) * PRICE_TICK_SCALE
    feats = rng.normal(0.0, 1.0, size=(n_steps, n_assets, n_feat)).astype(np.float64)
    pw = rng.normal(0.0, 0.25, size=(n_worlds, n_feat)).astype(np.float64)

    r1 = soa.rollout_soa(
        decision_ts_ns=dec,
        open_ts_ns=dec + 1000,
        close_ts_ns=dec + 2000,
        prev_close_px_i64=px,
        open_px_i64=px,
        close_px_i64=px,
        features=feats,
        policy_weights=pw,
        max_abs_weight=0.5,
        gross_leverage_cap=0.4,
        use_softsign=use_softsign,
        omp_num_threads=1,
        record_trades=True,
    )
    r4 = soa.rollout_soa(
        decision_ts_ns=dec,
        open_ts_ns=dec + 1000,
        close_ts_ns=dec + 2000,
        prev_close_px_i64=px,
        open_px_i64=px,
        close_px_i64=px,
        features=feats,
        policy_weights=pw,
        max_abs_weight=0.5,
        gross_leverage_cap=0.4,
        use_softsign=use_softsign,
        omp_num_threads=4,
        record_trades=True,
    )
    assert np.array_equal(r1.out_positions, r4.out_positions)
    assert r1.out_sha256_per_world is not None and r4.out_sha256_per_world is not None
    assert np.array_equal(r1.out_sha256_per_world, r4.out_sha256_per_world)

    # FM-8: shocking Crypto features at t=0 has 0-bit effect on US_EQ step-0 execution!
    feats_mut = feats.copy()
    feats_mut[0, 1, :] += 500.0
    r_mut = soa.rollout_soa(
        decision_ts_ns=dec,
        open_ts_ns=dec + 1000,
        close_ts_ns=dec + 2000,
        prev_close_px_i64=px,
        open_px_i64=px,
        close_px_i64=px,
        features=feats_mut,
        policy_weights=pw,
        max_abs_weight=0.5,
        gross_leverage_cap=0.4,
        use_softsign=use_softsign,
        omp_num_threads=4,
        record_trades=True,
    )
    assert r4.out_exec_qty_micro is not None and r_mut.out_exec_qty_micro is not None
    assert np.array_equal(r4.out_exec_qty_micro[:, 0, 0], r_mut.out_exec_qty_micro[:, 0, 0])


def test_real_measured_speedup_vs_world_stepper_v3() -> None:
    """Measure real wall-clock µs/step speedup vs per-step `WorldStepperV3(backend='cpp')`."""
    b_cnt, t_cnt, n_cnt = 16, 252, 3
    assets = [
        AssetStateV3Py(
            asset_uid=1000 + i,
            lot_size_micro=100 * QTY_MICRO_SCALE if i == 1 else QTY_MICRO_SCALE,
            market_id=[V15_MARKET_US_EQ, V15_MARKET_CN_A, V15_MARKET_CRYPTO_24X7][i],
            board_type=V15_CN_BOARD_MAIN if i == 1 else 0,
            odd_lot_exit=1 if i == 1 else 0,
        )
        for i in range(n_cnt)
    ]
    cfg = WorldStepperConfig(world_seed=42, env_id=0, backend="cpp")
    dec_ts = 1_600_000_000_000_000_000 + np.arange(t_cnt, dtype=np.int64) * 86_400_000_000_000
    open_ts = dec_ts + 1_000_000_000
    close_ts = open_ts + 23_400_000_000_000
    prev_px = np.empty((t_cnt, n_cnt), dtype=np.int64)
    open_px = np.empty((t_cnt, n_cnt), dtype=np.int64)
    close_px = np.empty((t_cnt, n_cnt), dtype=np.int64)
    qty = np.empty((t_cnt, n_cnt), dtype=np.int64)
    adv = np.full((t_cnt, n_cnt), 5_000_000 * QTY_MICRO_SCALE, dtype=np.int64)
    sigma = np.full((t_cnt, n_cnt), Q32_ONE // 40, dtype=np.int64)
    comm = np.full((t_cnt, n_cnt), 200_000, dtype=np.int64)

    bars_by_step: list[list[BarInputV3Py]] = []
    for t in range(t_cnt):
        row: list[BarInputV3Py] = []
        for i in range(n_cnt):
            p = (50 + i * 20 + (t % 10)) * PRICE_TICK_SCALE
            op = p + 100_000_000
            cl = op + (250_000_000 if t % 2 == 0 else -150_000_000)
            dq = (200 if t % 2 == 0 else -100) * QTY_MICRO_SCALE
            prev_px[t, i] = p
            open_px[t, i] = op
            close_px[t, i] = cl
            qty[t, i] = dq
            row.append(
                BarInputV3Py(
                    prev_close_px_i64=p,
                    open_px_i64=op,
                    close_px_i64=cl,
                    adv_micro=5_000_000 * QTY_MICRO_SCALE,
                    sigma_q32=Q32_ONE // 40,
                    commission_ppb=200_000,
                    target_delta_qty_micro=dq,
                    bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                    uptick_flag=1,
                    new_session_day=1,
                    has_book_l2=0,
                )
            )
        bars_by_step.append(row)

    # Baseline: warmed-up median of 3 runs through per-step WorldStepperV3(backend="cpp") (P2-3)
    def _run_ws_once() -> tuple[float, str]:
        ws = WorldStepperV3(assets, 1_000_000 * FEMTO_SCALE, config=cfg)
        t0 = time.perf_counter_ns()
        for t in range(t_cnt):
            ws.step(
                bars_by_step[t],
                decision_ts_ns=int(dec_ts[t]),
                open_ts_ns=int(open_ts[t]),
                close_ts_ns=int(close_ts[t]),
            )
        elapsed_us = (time.perf_counter_ns() - t0) / 1e3 / float(t_cnt)
        return elapsed_us, ws.trajectory_sha256_hex()

    _, ws_sha = _run_ws_once()  # Warmup baseline
    ws_times = []
    for _ in range(3):
        elapsed, sha_i = _run_ws_once()
        assert sha_i == ws_sha
        ws_times.append(elapsed)
    ws_us_per_step = float(np.median(ws_times))

    # Zero-copy C++20 SoA batch rollout across B=16 worlds, T=252 steps (4,032 world-steps)
    soa = WorldStepperV3SoA(assets, 1_000_000 * FEMTO_SCALE, n_worlds=b_cnt, config=cfg)
    out_nav = np.empty((b_cnt, t_cnt), dtype=np.float64)
    out_cash = np.empty((b_cnt, t_cnt), dtype=np.float64)
    out_pos = np.empty((b_cnt, t_cnt, n_cnt), dtype=np.int64)
    out_cost = np.empty((b_cnt, t_cnt), dtype=np.float64)
    out_sha = np.empty((b_cnt, 32), dtype=np.uint8)

    # Warmup
    res_sha = soa.rollout_soa(
        decision_ts_ns=dec_ts,
        open_ts_ns=open_ts,
        close_ts_ns=close_ts,
        prev_close_px_i64=prev_px,
        open_px_i64=open_px,
        close_px_i64=close_px,
        adv_micro=adv,
        sigma_q32=sigma,
        commission_ppb=comm,
        target_delta_qty_micro=qty,
        omp_num_threads=8,
        compute_sha256=True,
        out_nav=out_nav,
        out_cash=out_cash,
        out_positions=out_pos,
        out_step_costs=out_cost,
        out_sha256_per_world=out_sha,
    )
    assert res_sha.trajectory_sha256_hex(0) == ws_sha

    # Measure SHA-256 audit path (median of 3 runs)
    sha_times = []
    for _ in range(3):
        ts0 = time.perf_counter_ns()
        soa.rollout_soa(
            decision_ts_ns=dec_ts,
            open_ts_ns=open_ts,
            close_ts_ns=close_ts,
            prev_close_px_i64=prev_px,
            open_px_i64=open_px,
            close_px_i64=close_px,
            adv_micro=adv,
            sigma_q32=sigma,
            commission_ppb=comm,
            target_delta_qty_micro=qty,
            omp_num_threads=8,
            compute_sha256=True,
            out_nav=out_nav,
            out_cash=out_cash,
            out_positions=out_pos,
            out_step_costs=out_cost,
            out_sha256_per_world=out_sha,
        )
        sha_times.append((time.perf_counter_ns() - ts0) / 1e3 / float(b_cnt * t_cnt))
    soa_sha_us = float(np.median(sha_times))

    # Measure fast RL rollout path (compute_sha256=False, median of 5 runs)
    fast_times = []
    for _ in range(5):
        tf0 = time.perf_counter_ns()
        soa.rollout_soa(
            decision_ts_ns=dec_ts,
            open_ts_ns=open_ts,
            close_ts_ns=close_ts,
            prev_close_px_i64=prev_px,
            open_px_i64=open_px,
            close_px_i64=close_px,
            adv_micro=adv,
            sigma_q32=sigma,
            commission_ppb=comm,
            target_delta_qty_micro=qty,
            omp_num_threads=8,
            compute_sha256=False,
            out_nav=out_nav,
            out_cash=out_cash,
            out_positions=out_pos,
            out_step_costs=out_cost,
        )
        fast_times.append((time.perf_counter_ns() - tf0) / 1e3 / float(b_cnt * t_cnt))
    soa_fast_us = float(np.median(fast_times))

    speedup_sha = ws_us_per_step / soa_sha_us
    speedup_fast = ws_us_per_step / soa_fast_us
    assert soa_sha_us <= 20.0, f"Expected SoA+SHA <= 20 us/step, got {soa_sha_us:.3f}"
    assert soa_fast_us <= 10.0, f"Expected SoA fast RL <= 10 us/step, got {soa_fast_us:.3f}"
    assert speedup_sha >= 15.0, f"Expected >= 15x speedup with SHA, got {speedup_sha:.1f}x"
    assert speedup_fast >= 50.0, f"Expected >= 50x fast RL speedup, got {speedup_fast:.1f}x"


def test_pass2_p0_causality_fm8_threads_and_cache_security(tmp_path: Path) -> None:
    """Regression suite for Pass 1 P0-1, P0-2, P0-3, P0-4 & P2-2."""
    # P0-1: Holding 1000 shares @ prev_close=100 (10% of $1M NAV), decision_ts < open_ts:
    # Future open_px=50 vs 100 vs 150 MUST yield exec_qty == 0 in TARGET_WEIGHT & LINEAR_POLICY!
    held = [
        AssetStateV3Py(
            asset_uid=501,
            market_id=V15_MARKET_US_EQ,
            qty_micro=1000 * QTY_MICRO_SCALE,
            last_valid_mark_px_i64=100 * PRICE_TICK_SCALE,
        )
    ]
    soa_p01 = WorldStepperV3SoA(held, 900_000 * FEMTO_SCALE, n_worlds=2)
    dec = np.array([1_600_000_000_000_000_000, 1_600_086_400_000_000_000], dtype=np.int64)
    opn = dec + 60_000_000_000
    cls = opn + 23_400_000_000_000
    prev = np.full((2, 1), 100 * PRICE_TICK_SCALE, dtype=np.int64)
    tw = np.full((2, 2, 1), 0.10, dtype=np.float64)
    feats = np.full((2, 1, 1), 0.20, dtype=np.float64)
    pw = np.full((2, 1), 0.50, dtype=np.float64)

    for open_dollars in (50, 100, 150):
        op_px = np.array(
            [[open_dollars * PRICE_TICK_SCALE], [100 * PRICE_TICK_SCALE]], dtype=np.int64
        )
        r_tw = soa_p01.rollout_soa(
            decision_ts_ns=dec,
            open_ts_ns=opn,
            close_ts_ns=cls,
            prev_close_px_i64=prev,
            open_px_i64=op_px,
            close_px_i64=prev,
            target_weights=tw,
            record_trades=True,
        )
        r_lin = soa_p01.rollout_soa(
            decision_ts_ns=dec,
            open_ts_ns=opn,
            close_ts_ns=cls,
            prev_close_px_i64=prev,
            open_px_i64=op_px,
            close_px_i64=prev,
            features=feats,
            policy_weights=pw,
            record_trades=True,
        )
        assert r_tw.out_exec_qty_micro is not None and r_lin.out_exec_qty_micro is not None
        assert np.all(r_tw.out_exec_qty_micro[:, 0, 0] == 0)
        assert np.all(r_lin.out_exec_qty_micro[:, 0, 0] == 0)

    # Contrast: when open_ts_ns == decision_ts_ns (open_avail=True), open_px=50 DOES resize!
    op_px_50 = np.array([[50 * PRICE_TICK_SCALE], [100 * PRICE_TICK_SCALE]], dtype=np.int64)
    opn_now = np.array([dec[0], opn[1]], dtype=np.int64)
    r_avail = soa_p01.rollout_soa(
        decision_ts_ns=dec,
        open_ts_ns=opn_now,
        close_ts_ns=cls,
        prev_close_px_i64=prev,
        open_px_i64=op_px_50,
        close_px_i64=prev,
        target_weights=tw,
        record_trades=True,
    )
    assert r_avail.out_exec_qty_micro is not None
    assert np.all(r_avail.out_exec_qty_micro[:, 0, 0] == 1000 * QTY_MICRO_SCALE)

    # P0-2: fm8_partition_ids merging US_EQ+CRYPTO rejected even if enforce_fm8_single_market=False
    mixed = [
        AssetStateV3Py(asset_uid=10, market_id=V15_MARKET_US_EQ),
        AssetStateV3Py(asset_uid=20, market_id=V15_MARKET_CRYPTO_24X7, lot_size_micro=1),
    ]
    soa_p02 = WorldStepperV3SoA(
        mixed, 1_000_000 * FEMTO_SCALE, n_worlds=2, enforce_fm8_single_market=False
    )
    px2 = np.full((2, 2), 100 * PRICE_TICK_SCALE, dtype=np.int64)
    tw2 = np.full((2, 2, 2), 0.25, dtype=np.float64)
    bad_parts = np.array([7, 7], dtype=np.int32)
    with pytest.raises(ValueError, match="FM-8"):
        soa_p02.rollout_soa(
            decision_ts_ns=dec,
            open_ts_ns=opn,
            close_ts_ns=cls,
            prev_close_px_i64=px2,
            open_px_i64=px2,
            close_px_i64=px2,
            target_weights=tw2,
            fm8_partition_ids=bad_parts,
        )
    res_fm8 = soa_p02.rollout_soa(
        decision_ts_ns=dec,
        open_ts_ns=opn,
        close_ts_ns=cls,
        prev_close_px_i64=px2,
        open_px_i64=px2,
        close_px_i64=px2,
        target_weights=tw2,
        fm8_partition_ids=bad_parts,
        raise_on_error=False,
    )
    assert res_fm8.status == V15_ROLLOUT_FM8_VIOLATION
    assert res_fm8.world_statuses.tolist() == [V15_ROLLOUT_FM8_VIOLATION, V15_ROLLOUT_FM8_VIOLATION]

    # P0-3: omp_num_threads rejects bool/float (TypeError) and out-of-range/wraparound (ValueError)
    qty2 = np.zeros((2, 2), dtype=np.int64)
    for bad_type_nt in (True, 1.9, "4"):
        with pytest.raises(TypeError, match="omp_num_threads"):
            soa_p02.rollout_soa(
                decision_ts_ns=dec,
                open_ts_ns=opn,
                close_ts_ns=cls,
                prev_close_px_i64=px2,
                open_px_i64=px2,
                close_px_i64=px2,
                target_delta_qty_micro=qty2,
                omp_num_threads=bad_type_nt,  # type: ignore[arg-type]
            )
    for bad_val_nt in (-1, V15_ROLLOUT_MAX_THREADS + 1, 100_000, 0x80000000):
        with pytest.raises(ValueError, match="omp_num_threads"):
            soa_p02.rollout_soa(
                decision_ts_ns=dec,
                open_ts_ns=opn,
                close_ts_ns=cls,
                prev_close_px_i64=px2,
                open_px_i64=px2,
                close_px_i64=px2,
                target_delta_qty_micro=qty2,
                omp_num_threads=bad_val_nt,
            )
    res_max_nt = soa_p02.rollout_soa(
        decision_ts_ns=dec,
        open_ts_ns=opn,
        close_ts_ns=cls,
        prev_close_px_i64=px2,
        open_px_i64=px2,
        close_px_i64=px2,
        target_delta_qty_micro=qty2,
        omp_num_threads=V15_ROLLOUT_MAX_THREADS,
    )
    assert res_max_nt.status == V15_SIM_OK

    # P0-4 + P2-2: Symlink & group/world-writable build_dir/.so rejected fail-closed
    real_target = tmp_path / "real_target"
    real_target.mkdir()
    os.chmod(real_target, 0o700)
    sym_dir = tmp_path / "sym_build_dir"
    sym_dir.symlink_to(real_target)
    with pytest.raises(PermissionError, match="symlink"):
        build_v15_rollout_soa_library(build_dir=sym_dir)

    grp_dir = tmp_path / "group_writable_dir"
    grp_dir.mkdir()
    os.chmod(grp_dir, 0o775)
    with pytest.raises(PermissionError, match="writable"):
        build_v15_rollout_soa_library(build_dir=grp_dir)

    world_dir = tmp_path / "world_writable_dir"
    world_dir.mkdir()
    os.chmod(world_dir, 0o777)
    with pytest.raises(PermissionError, match="writable"):
        build_v15_rollout_soa_library(build_dir=world_dir)

    # Clean 0o700 build succeeds under uid_<uid> and rejects poisoned symlink/permissions!
    clean_base = tmp_path / "clean_cache"
    so_path = build_v15_rollout_soa_library(build_dir=clean_base)
    assert so_path.parent.name == f"uid_{os.getuid()}"
    assert (os.lstat(clean_base).st_mode & 0o777) == 0o700
    assert (os.lstat(so_path.parent).st_mode & 0o777) == 0o700
    assert (os.lstat(so_path).st_mode & 0o777) == 0o700
    assert V15RolloutSoABridge(so_path=so_path).abi_layout["openmp_enabled"] == 1

    # Weakening .so permissions to 0o666 fails both reuse and V15RolloutSoABridge(so_path=...)!
    os.chmod(so_path, 0o666)
    with pytest.raises(PermissionError, match="writable"):
        build_v15_rollout_soa_library(build_dir=clean_base)
    with pytest.raises(PermissionError, match="writable"):
        V15RolloutSoABridge(so_path=so_path)

    # Replacing .so with symlink fails both reuse and direct V15RolloutSoABridge(so_path=...)!
    poison_target = tmp_path / "poison_payload.so"
    poison_target.write_bytes(b"NOT_AN_ELF_POISONED")
    os.chmod(poison_target, 0o700)
    so_path.unlink()
    so_path.symlink_to(poison_target)
    with pytest.raises(PermissionError, match="symlink"):
        build_v15_rollout_soa_library(build_dir=clean_base)
    with pytest.raises(PermissionError, match="symlink"):
        V15RolloutSoABridge(so_path=so_path)


def test_pass2_p1_checkpoint_books_status_validation_and_1934() -> None:
    """Regression suite for Pass 1 P1-2, P1-3, P1-4, P1-5, and P1-6."""
    # P1-2: Checkpoint config restoration & mismatch fail-closed (4B-P1-2 / 5B-P2-1 parity!)
    assets1 = [AssetStateV3Py(asset_uid=1, market_id=V15_MARKET_US_EQ)]
    custom_cfg = WorldStepperConfig(
        world_seed=777, env_id=9, strict_depl_overflow=True, backend="cpp"
    )
    ws = WorldStepperV3(assets1, 1_000_000 * FEMTO_SCALE, config=custom_cfg)
    bar0 = BarInputV3Py(
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        open_px_i64=100 * PRICE_TICK_SCALE,
        close_px_i64=101 * PRICE_TICK_SCALE,
        target_delta_qty_micro=10 * QTY_MICRO_SCALE,
    )
    ws.step(
        [bar0],
        decision_ts_ns=1_600_000_000_000_000_000,
        open_ts_ns=1_600_000_001_000_000_000,
        close_ts_ns=1_600_000_002_000_000_000,
    )
    restored = WorldStepperV3SoA([ws.assets], initial_accounts=[ws.account], config=None)
    assert restored.configs[0].world_seed == 777
    assert restored.configs[0].env_id == 9
    assert restored.configs[0].strict_depl_overflow is True

    with pytest.raises(ValueError, match="4B-P1-2 checkpoint config mismatch"):
        WorldStepperV3SoA(
            [ws.assets],
            initial_accounts=[ws.account],
            config=WorldStepperConfig(world_seed=9999, env_id=9, strict_depl_overflow=True),
        )

    # P1-3: Pre-1970 (1938) books + top quotes + book_update_last_ts=False AND has_book_l2=0 gating
    soa_bk = WorldStepperV3SoA(
        assets1, 1_000_000 * FEMTO_SCALE, n_worlds=1, initial_books=[FlatBookL2Py()]
    )
    dec_1938 = np.array(
        [-1_009_843_200_000_000_000 + t * 86_400_000_000_000 for t in range(3)], dtype=np.int64
    )
    opn_1938 = dec_1938 + 1_000_000_000
    cls_1938 = opn_1938 + 23_400_000_000_000
    px3 = np.full((3, 1), 100 * PRICE_TICK_SCALE, dtype=np.int64)
    qty3 = np.full((3, 1), 5 * QTY_MICRO_SCALE, dtype=np.int64)
    res_1938 = soa_bk.rollout_soa(
        decision_ts_ns=dec_1938,
        open_ts_ns=opn_1938,
        close_ts_ns=cls_1938,
        prev_close_px_i64=px3,
        open_px_i64=px3,
        close_px_i64=px3,
        target_delta_qty_micro=qty3,
        has_book_l2=np.ones((3, 1), dtype=np.uint8),
        book_top_bid_px_i64=np.full((3, 1), 99 * PRICE_TICK_SCALE, dtype=np.int64),
        book_top_bid_qty_i64=np.full((3, 1), 500 * QTY_MICRO_SCALE, dtype=np.int64),
        book_top_ask_px_i64=np.full((3, 1), 101 * PRICE_TICK_SCALE, dtype=np.int64),
        book_top_ask_qty_i64=np.full((3, 1), 500 * QTY_MICRO_SCALE, dtype=np.int64),
        book_update_last_ts=False,
        return_final_states=True,
    )
    assert res_1938.status == V15_SIM_OK
    assert res_1938.final_books is not None
    assert res_1938.final_books[0][0].last_ts_ns == int(opn_1938[-1])

    future_bk = FlatBookL2Py()
    future_bk.bid_px_i64[0] = 77 * PRICE_TICK_SCALE
    future_bk.last_ts_ns = int(opn_1938[0]) + 999_999_999_999
    future_bk.has_committed_ts = 1
    soa_nobk = WorldStepperV3SoA(
        assets1, 1_000_000 * FEMTO_SCALE, n_worlds=1, initial_books=[future_bk]
    )
    res_nobk = soa_nobk.rollout_soa(
        decision_ts_ns=dec_1938,
        open_ts_ns=opn_1938,
        close_ts_ns=cls_1938,
        prev_close_px_i64=px3,
        open_px_i64=px3,
        close_px_i64=px3,
        target_delta_qty_micro=qty3,
        has_book_l2=np.zeros((3, 1), dtype=np.uint8),
        book_top_bid_px_i64=np.full((3, 1), 99 * PRICE_TICK_SCALE, dtype=np.int64),
        book_top_bid_qty_i64=np.full((3, 1), 500 * QTY_MICRO_SCALE, dtype=np.int64),
        book_top_ask_px_i64=np.full((3, 1), 101 * PRICE_TICK_SCALE, dtype=np.int64),
        book_top_ask_qty_i64=np.full((3, 1), 500 * QTY_MICRO_SCALE, dtype=np.int64),
        return_final_states=True,
    )
    assert res_nobk.status == V15_SIM_OK
    assert res_nobk.final_books is not None
    assert res_nobk.final_books[0][0].bid_px_i64[0] == 77 * PRICE_TICK_SCALE

    # P1-4: Per-world preflight Mode A seal failure populates world_statuses deterministically!
    soa_2w = WorldStepperV3SoA(assets1, 1_000_000 * FEMTO_SCALE, n_worlds=2)
    dec_2w = np.array(
        [
            [1_600_000_000_000_000_000, 1_600_086_400_000_000_000],
            [1_600_000_000_000_000_000, SEAL_CUTOFF_TS_NS],
        ],
        dtype=np.int64,
    )
    px2 = np.full((2, 1), 100 * PRICE_TICK_SCALE, dtype=np.int64)
    qty2 = np.zeros((2, 1), dtype=np.int64)
    sent_nav = np.full((2, 2), -321.5, dtype=np.float64)
    res_seal = soa_2w.rollout_soa(
        decision_ts_ns=dec_2w,
        open_ts_ns=dec_2w + 1000,
        close_ts_ns=dec_2w + 2000,
        prev_close_px_i64=px2,
        open_px_i64=px2,
        close_px_i64=px2,
        target_delta_qty_micro=qty2,
        out_nav=sent_nav,
        raise_on_error=False,
    )
    assert res_seal.status == V15_ROLLOUT_SEAL_VIOLATION
    assert res_seal.world_statuses.tolist() == [V15_SIM_OK, V15_ROLLOUT_SEAL_VIOLATION]
    assert bool(np.all(sent_nav == -321.5))

    # P1-5: Unsigned wraparound, strict_depl_overflow=2, bool/float coercion & mark shapes rejected!
    with pytest.raises(OverflowError):
        WorldStepperV3SoA(
            assets1, 1_000_000 * FEMTO_SCALE, config=WorldStepperConfig(world_seed=-1)
        )
    with pytest.raises(OverflowError):
        WorldStepperV3SoA(assets1, 1_000_000 * FEMTO_SCALE, config=WorldStepperConfig(env_id=-5))
    with pytest.raises(OverflowError):
        WorldStepperV3SoA(
            assets1, 1_000_000 * FEMTO_SCALE, config=WorldStepperConfig(rho_ow_step_q32=-1)
        )
    with pytest.raises(ValueError, match="strict_depl_overflow"):
        WorldStepperV3SoA(
            assets1,
            1_000_000 * FEMTO_SCALE,
            config=WorldStepperConfig(strict_depl_overflow=2),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="initial_cash_femto"):
        WorldStepperV3SoA(assets1, [True, False], n_worlds=2)
    with pytest.raises(TypeError, match="initial_cash_femto"):
        WorldStepperV3SoA(assets1, [1.5, 2.5], n_worlds=2)  # type: ignore[arg-type]

    assets2 = [
        AssetStateV3Py(asset_uid=1, market_id=V15_MARKET_US_EQ),
        AssetStateV3Py(asset_uid=2, market_id=V15_MARKET_US_EQ),
    ]
    with pytest.raises(ValueError, match="n_assets"):
        WorldStepperV3SoA(
            assets2,
            1_000_000 * FEMTO_SCALE,
            n_worlds=2,
            initial_mark_prices_i64=[
                [100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE],
                [100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE, 100 * PRICE_TICK_SCALE],
            ],
        )
    # 1D numpy int64 mark prices accepted cleanly!
    soa_np_marks = WorldStepperV3SoA(
        assets2,
        1_000_000 * FEMTO_SCALE,
        n_worlds=2,
        initial_mark_prices_i64=np.array(
            [100 * PRICE_TICK_SCALE, 120 * PRICE_TICK_SCALE], dtype=np.int64
        ),
    )
    assert soa_np_marks.initial_assets[1][1].last_valid_mark_px_i64 == 120 * PRICE_TICK_SCALE

    dec_ok = np.array([1_600_000_000_000_000_000, 1_600_086_400_000_000_000], dtype=np.int64)
    for bad_sidx in ([True, False], [1.9, 2.0], True, 1.9):
        with pytest.raises(TypeError, match="initial_step_idx"):
            soa_2w.rollout_soa(
                decision_ts_ns=dec_ok,
                open_ts_ns=dec_ok + 1000,
                close_ts_ns=dec_ok + 2000,
                prev_close_px_i64=px2,
                open_px_i64=px2,
                close_px_i64=px2,
                target_delta_qty_micro=qty2,
                initial_step_idx=bad_sidx,  # type: ignore[arg-type]
            )
    with pytest.raises(TypeError, match="decision_ts_ns"):
        soa_2w.rollout_from_bars(
            [[bar0]],
            decision_ts_ns=[1_600_000_000_000_000_000.9],  # type: ignore[list-item]
            open_ts_ns=[1_600_000_001_000_000_000],
            close_ts_ns=[1_600_000_002_000_000_000],
        )

    # P1-6: #1934 enforced on unused kwargs & np.float32 policy_bias scalar accepted!
    with pytest.raises(TypeError, match="#1934"):
        soa_2w.rollout_soa(
            decision_ts_ns=dec_ok,
            open_ts_ns=dec_ok + 1000,
            close_ts_ns=dec_ok + 2000,
            prev_close_px_i64=px2,
            open_px_i64=px2,
            close_px_i64=px2,
            target_delta_qty_micro=qty2,
            max_abs_weight=np.float16(0.5),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="#1934"):
        soa_2w.rollout_soa(
            decision_ts_ns=dec_ok,
            open_ts_ns=dec_ok + 1000,
            close_ts_ns=dec_ok + 2000,
            prev_close_px_i64=px2,
            open_px_i64=px2,
            close_px_i64=px2,
            target_delta_qty_micro=qty2,
            policy_bias=torch.tensor([0.1, 0.1], dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="LINEAR_POLICY"):
        soa_2w.rollout_soa(
            decision_ts_ns=dec_ok,
            open_ts_ns=dec_ok + 1000,
            close_ts_ns=dec_ok + 2000,
            prev_close_px_i64=px2,
            open_px_i64=px2,
            close_px_i64=px2,
            target_delta_qty_micro=qty2,
            policy_bias=0.1,
        )
    feats1 = np.ones((2, 1, 1), dtype=np.float64) * 0.2
    pw1 = np.ones((2, 1), dtype=np.float64) * 0.5
    r_b32 = soa_2w.rollout_soa(
        decision_ts_ns=dec_ok,
        open_ts_ns=dec_ok + 1000,
        close_ts_ns=dec_ok + 2000,
        prev_close_px_i64=px2,
        open_px_i64=px2,
        close_px_i64=px2,
        features=feats1,
        policy_weights=pw1,
        policy_bias=np.float32(0.1),
    )
    r_b64 = soa_2w.rollout_soa(
        decision_ts_ns=dec_ok,
        open_ts_ns=dec_ok + 1000,
        close_ts_ns=dec_ok + 2000,
        prev_close_px_i64=px2,
        open_px_i64=px2,
        close_px_i64=px2,
        features=feats1,
        policy_weights=pw1,
        policy_bias=float(np.float32(0.1)),
    )
    assert np.array_equal(r_b32.out_positions, r_b64.out_positions)
    assert r_b32.trajectory_sha256_hex(0) == r_b64.trajectory_sha256_hex(0)

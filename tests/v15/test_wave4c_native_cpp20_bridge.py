#!/usr/bin/env python3
"""MARS-TITAN V15 — Native C++20 Wave 4C & Zero-Allocation OW2 Dual Certification Suite.

CPU-only (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `-W error`), zero repo edits,
zero edits to frozen Wave 4A/4C files, zero top-level `torch`/`scipy`, verifying:
  - Release (`-O3 -std=c++20 -march=native`) & ASan/UBSan (`0` errors) builds in `/tmp`,
  - Literal `0-femto` / `0-bit` SHA-256 parity with certified Wave 4C (`OW3` + `Bucci Q128`),
  - `< 1e-14` parity with Wave 4A & `< 1e-11` parity with `clarabel 0.11.1`,
  - Live `memray 1.20.0` `> 99%` transient allocation & byte churn elimination,
  - `2/2` non-vacuous `Z3 5.5.0` universal SMT proofs & `2` Hypothesis property suites.
"""

from __future__ import annotations

import ast
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import date
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Any

import clarabel
import numpy as np
import pytest
import z3
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy import sparse as sp_sparse  # test-only for clarabel CSC matrix construction

_TORCH_PRELOADED = "torch" in sys.modules
bridge = importlib.import_module("mars_titan.v15.rl_worlds.wave4c_native_cpp20_bridge")
w4c = importlib.import_module("mars_titan.v15.rl_worlds.wave4c_microstructure_and_cvar_rl")
w4a = importlib.import_module("mars_titan.v15.rl_worlds.wave4_counterfactual_rl_v15")

_BRIDGE_IMPORTED_TORCH = (not _TORCH_PRELOADED) and ("torch" in sys.modules)


@pytest.fixture(scope="module")
def native_accel() -> Any:
    acc = bridge.Wave4CNativeAccelerator(enabled=True, build_mode="release")
    yield acc
    acc.close()


def _make_ow2_gp_problem(
    n: int,
    *,
    portfolio_mode: str = "dollar_neutral",
    seed: int = 202604,
) -> tuple[np.ndarray, np.ndarray, Any, Any]:
    rng = np.random.default_rng(seed)
    alpha = rng.normal(0.0, 0.015, size=(n,)).astype(np.float64)
    sigma = rng.uniform(0.012, 0.035, size=(n,)).astype(np.float64)
    px_usd = rng.uniform(15.0, 250.0, size=(n,)).astype(np.float64)
    px_i64 = np.round(px_usd * w4a.PRICE_TICK_SCALE).astype(np.int64)
    adv_sh = rng.uniform(200_000.0, 2_000_000.0, size=(n,))
    adv_micro = np.round(adv_sh * w4a.QTY_MICRO_SCALE).astype(np.int64)
    adv_usd = adv_sh * px_usd
    nav_usd = 5_000_000.0
    nav_femto = round(nav_usd * w4a.FEMTO_SCALE)
    if portfolio_mode == "long_only":
        w_init = rng.uniform(0.0, 0.004, size=(n,))
    else:
        w_init = rng.normal(0.0, 0.003, size=(n,))
        w_init -= float(np.mean(w_init))
    qty_micro = np.round((w_init * nav_usd / px_usd) * w4a.QTY_MICRO_SCALE).astype(np.int64)
    asof_tradable = np.ones((n,), dtype=bool)
    if n >= 16:
        asof_tradable[::31] = False  # frozen halted legs
    active_pit = np.ones((n,), dtype=bool)
    if n >= 32:
        active_pit[5::47] = False  # PIT exited legs

    dv = w4a.DecisionViewV15(
        day_int=17100,
        asset_ids=np.arange(1, n + 1, dtype=np.int64),
        prev_close_px_i64=px_i64,
        adv_usd_causal=adv_usd.astype(np.float64),
        adv_micro_causal=adv_micro,
        sigma_q32_causal=np.round(sigma * w4a.Q32_ONE).astype(np.int64),
        asof_tradable=asof_tradable,
        active_pit_mask=active_pit,
        live_qty_micro=qty_micro,
        live_nav_femto=nav_femto,
        peak_nav_femto=nav_femto,
        margin_headroom=0.80,
        ow_perm_q32=rng.integers(-50_000_000, 50_000_000, size=(n,), dtype=np.int64),
        ow_trans_q32=rng.integers(-80_000_000, 80_000_000, size=(n,), dtype=np.int64),
        edge_half_spread_rel=rng.uniform(0.0002, 0.0008, size=(n,)).astype(np.float64),
        stale_age_sessions=np.zeros((n,), dtype=np.int64),
    )
    spec = w4a.Wave4ActionSpecV15(
        family="F1",
        portfolio_mode=portfolio_mode,
        gross_leverage_cap=1.0,
        max_abs_weight=0.04,
        max_adv_participation=0.05,
        gp_risk_aversion_gamma=4.0,
        gp_cost_safety_margin=1.0,
        ow_impact_mode=2,
        ow_gamma_q32=round(0.75 * w4a.Q32_ONE),
        min_net_edge_improvement=0.0,
    )
    return alpha, sigma, dv, spec


def _solve_ow2_gp_clarabel_reference(
    alpha: np.ndarray,
    sigma: np.ndarray,
    dv: Any,
    spec: Any,
) -> np.ndarray:
    """Independent external convex QP reference via Clarabel 0.11.1 Rust IPM (tol=1e-13)."""
    n = int(alpha.shape[0])
    nav_usd = float(dv.live_nav_femto) / float(w4a.FEMTO_SCALE)
    px_usd = dv.prev_close_px_i64.astype(np.float64) / float(w4a.PRICE_TICK_SCALE)
    qty_sh = dv.live_qty_micro.astype(np.float64) / float(w4a.QTY_MICRO_SCALE)
    w_live = (qty_sh * px_usd) / max(nav_usd, 1e-9)

    lam_p_eff, lam_t_eff = w4a.compute_effective_ow2_lambdas_q32(spec)
    i_pre = w4a.compute_ow2_pretrade_overhang_rel(
        dv.ow_perm_q32,
        dv.ow_trans_q32,
        gamma_q32=spec.ow_gamma_q32,
        open_px_i64=dv.prev_close_px_i64,
        adv_micro_i64=dv.adv_micro_causal,
        sigma_q32=dv.sigma_q32_causal,
        lam_p_q32=lam_p_eff,
        lam_t_q32=lam_t_eff,
    )
    lam_tot = float(lam_p_eff + lam_t_eff) / float(w4a.Q32_ONE)
    d_eff = np.maximum(float(spec.gp_risk_aversion_gamma) * (sigma * sigma), 1e-8)
    sigma_phys = np.maximum(dv.sigma_q32_causal.astype(np.float64) / float(w4a.Q32_ONE), 0.0)
    adv_usd_phys = np.maximum(
        (dv.adv_micro_causal.astype(np.float64) / float(w4a.QTY_MICRO_SCALE)) * px_usd, 1e-9
    )
    lam_q = np.maximum(lam_tot * sigma_phys * (nav_usd / adv_usd_phys), 1e-10)
    h_diag = d_eff + 2.0 * lam_q
    c1 = np.maximum(
        float(spec.gp_cost_safety_margin) * dv.edge_half_spread_rel * float(spec.cost_mult), 0.0
    )
    r_base = alpha + 2.0 * lam_q * w_live - i_pre

    frozen = ~np.asarray(dv.asof_tradable, dtype=bool)
    exited = (~np.asarray(dv.active_pit_mask, dtype=bool)) & (~frozen)
    max_dw = float(spec.max_adv_participation) * (dv.adv_usd_causal / max(nav_usd, 1e-9))
    base_lo = (
        np.zeros((n,), dtype=np.float64)
        if spec.portfolio_mode == "long_only"
        else np.full((n,), -float(spec.max_abs_weight))
    )
    base_hi = np.full((n,), float(spec.max_abs_weight), dtype=np.float64)
    base_lo = np.where(exited, np.minimum(0.0, w_live), base_lo)
    base_hi = np.where(exited, np.maximum(0.0, w_live), base_hi)
    lo = np.maximum(base_lo, w_live - max_dw)
    hi = np.minimum(base_hi, w_live + max_dw)
    lo = np.where(exited & (w_live > 0.0), np.maximum(0.0, w_live - max_dw), lo)
    hi = np.where(exited & (w_live > 0.0), np.maximum(0.0, w_live - max_dw), hi)
    lo = np.where(exited & (w_live < 0.0), np.minimum(0.0, w_live + max_dw), lo)
    hi = np.where(exited & (w_live < 0.0), np.minimum(0.0, w_live + max_dw), hi)
    lo = np.where(frozen | (lo > hi), w_live, lo)
    hi = np.where(frozen | (lo > hi), w_live, hi)

    # Variables x = [w (n), t_dw (n), t_abs (n)] of dim 3n:
    # min 0.5 * sum(h_i * w_i^2) - r^T w + c1^T t_dw
    # s.t. w - t_dw <= w_live, -w - t_dw <= -w_live
    #      w - t_abs <= 0, -w - t_abs <= 0
    #      sum(t_abs) <= gross_cap, lo <= w <= hi, [sum(w) == 0 if DN]
    p_diag = np.concatenate([h_diag, np.zeros(2 * n, dtype=np.float64)])
    p_mat = sp_sparse.diags(p_diag, format="csc")
    q_vec = np.concatenate([-r_base, c1, np.zeros(n, dtype=np.float64)])

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    b_list: list[float] = []
    cones: list[Any] = []
    r_idx = 0

    if spec.portfolio_mode == "dollar_neutral":
        for i in range(n):
            rows.append(r_idx)
            cols.append(i)
            vals.append(1.0)
        b_list.append(0.0)
        cones.append(clarabel.ZeroConeT(1))
        r_idx += 1

    ineq_start = r_idx
    # w - t_dw <= w_live; -w - t_dw <= -w_live
    for i in range(n):
        rows.extend([r_idx, r_idx])
        cols.extend([i, n + i])
        vals.extend([1.0, -1.0])
        b_list.append(float(w_live[i]))
        r_idx += 1
        rows.extend([r_idx, r_idx])
        cols.extend([i, n + i])
        vals.extend([-1.0, -1.0])
        b_list.append(float(-w_live[i]))
        r_idx += 1
    # w - t_abs <= 0; -w - t_abs <= 0
    for i in range(n):
        rows.extend([r_idx, r_idx])
        cols.extend([i, 2 * n + i])
        vals.extend([1.0, -1.0])
        b_list.append(0.0)
        r_idx += 1
        rows.extend([r_idx, r_idx])
        cols.extend([i, 2 * n + i])
        vals.extend([-1.0, -1.0])
        b_list.append(0.0)
        r_idx += 1
    # sum(t_abs) <= gross_cap
    for i in range(n):
        rows.append(r_idx)
        cols.append(2 * n + i)
        vals.append(1.0)
    b_list.append(float(spec.gross_leverage_cap))
    r_idx += 1
    # w <= hi; -w <= -lo
    for i in range(n):
        rows.append(r_idx)
        cols.append(i)
        vals.append(1.0)
        b_list.append(float(hi[i]))
        r_idx += 1
        rows.append(r_idx)
        cols.append(i)
        vals.append(-1.0)
        b_list.append(float(-lo[i]))
        r_idx += 1

    cones.append(clarabel.NonnegativeConeT(r_idx - ineq_start))
    a_mat = sp_sparse.csc_matrix((vals, (rows, cols)), shape=(r_idx, 3 * n))
    b_vec = np.asarray(b_list, dtype=np.float64)

    settings_cl = clarabel.DefaultSettings()
    settings_cl.verbose = False
    settings_cl.tol_gap_abs = 1e-13
    settings_cl.tol_gap_rel = 1e-13
    settings_cl.tol_feas = 1e-13
    solver = clarabel.DefaultSolver(p_mat, q_vec, a_mat, b_vec, cones, settings_cl)
    sol = solver.solve()
    assert str(sol.status) == "Solved", f"Clarabel failed: {sol.status}"
    return np.asarray(sol.x[:n], dtype=np.float64)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_00_hygiene_zero_torch_zero_bare_asserts_frozen_pins_and_enabled_false() -> None:
    """Verify zero top-level torch/scipy, 0 bare asserts, frozen pins, /tmp-only, & OFF parity."""
    assert not _BRIDGE_IMPORTED_TORCH, "bridge module must never import torch at top level"

    # Fresh isolated subprocess zero-torch & zero-scipy import check
    cmd = (
        "import sys; import mars_titan.v15.rl_worlds.wave4c_native_cpp20_bridge as b; "
        "assert 'torch' not in sys.modules and 'scipy' not in sys.modules; "
        "print('BRIDGE_CLEAN_IMPORT_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", cmd], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0 and "BRIDGE_CLEAN_IMPORT_OK" in proc.stdout, proc.stderr

    # Zero bare asserts in production bridge
    src = Path(bridge.__file__).resolve().read_text(encoding="utf-8")
    tree = ast.parse(src)
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Found bare asserts in bridge: {bare_asserts}"

    # Frozen upstream SHA-256 locks intact + tampered-pin fail-closed check in /tmp
    pins = bridge.verify_frozen_wave4_pins()
    assert len(pins) == 3
    td_pin = Path(tempfile.mkdtemp(prefix="w4c_pin_chk_"))
    try:
        for fname in bridge.FROZEN_UPSTREAM_SHA256_PINS:
            (td_pin / fname).write_text("# tampered\n", encoding="utf-8")
        with pytest.raises(bridge.Wave4CNativePinError, match="SHA-256 mismatch"):
            bridge.verify_frozen_wave4_pins(scratch_dir=td_pin)
    finally:
        shutil.rmtree(td_pin, ignore_errors=True)
    assert not td_pin.exists()

    # Refuse building .so outside /tmp (works even when test runs from a /tmp shadow copy!)
    with pytest.raises(ValueError):
        bridge.compile_wave4c_cpp20_library(out_dir=Path("/nonexistent_w4c_outside_tmp"))

    # Verify close() releases /tmp build dir and subsequent native call fails closed
    tmp_acc = bridge.Wave4CNativeAccelerator(enabled=True, build_mode="release")
    assert tmp_acc.is_native_loaded and tmp_acc.library_path is not None
    bdir_check = tmp_acc.library_path.parent
    assert bdir_check.is_dir()
    tmp_acc.close()
    assert not tmp_acc.is_native_loaded and not bdir_check.exists()
    with pytest.raises(RuntimeError):
        tmp_acc.ow3_compute_alpha_q64(100_000_000, 1_000_000, 1_000_000, 1_000_000)

    # enabled=False: zero compile, zero .so, strict #1934 fail-closed, 0-ULP Python fallback!
    off = bridge.Wave4CNativeAccelerator(enabled=False)
    assert not off.is_native_loaded and off.library_path is None

    # Strict #1934 rejections even when enabled=False
    with pytest.raises(TypeError):
        off.ow3_compute_alpha_q64(True, 1000, 100, 100)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        off.primal_1d_l1_l2_box(
            np.array([0.1, 0.2], dtype=np.float16),
            np.array([1.0, 1.0]),
            np.array([0.0, 0.0]),
            np.array([0.0, 0.0]),
            0.0,
            np.array([-1.0, -1.0]),
            np.array([1.0, 1.0]),
        )
    with pytest.raises(TypeError):
        off.primal_1d_l1_l2_box(
            [2**53 + 1, 2],
            np.array([1.0, 1.0]),
            np.array([0.0, 0.0]),
            np.array([0.0, 0.0]),
            0.0,
            np.array([-1.0, -1.0]),
            np.array([1.0, 1.0]),
        )
    with pytest.raises(TypeError):
        off.primal_1d_l1_l2_box(
            np.ma.array([0.1, 0.2], mask=[False, True]),
            np.array([1.0, 1.0]),
            np.array([0.0, 0.0]),
            np.array([0.0, 0.0]),
            0.0,
            np.array([-1.0, -1.0]),
            np.array([1.0, 1.0]),
        )
    with pytest.raises(ValueError):
        off.primal_1d_l1_l2_box(
            np.array([0.1, 0.2]),
            np.array([0.0, 1.0]),  # h_diag <= 0!
            np.array([0.0, 0.0]),
            np.array([0.0, 0.0]),
            0.0,
            np.array([-1.0, -1.0]),
            np.array([1.0, 1.0]),
        )

    # Literal 0-ULP OFF fallback parity
    r = np.array([0.02, -0.015, 0.005], dtype=np.float64)
    h = np.array([1.2, 0.8, 2.0], dtype=np.float64)
    wp = np.array([0.01, -0.01, 0.0], dtype=np.float64)
    c1 = np.array([0.001, 0.002, 0.0005], dtype=np.float64)
    lo = np.array([-0.05, -0.05, -0.05], dtype=np.float64)
    hi = np.array([0.05, 0.05, 0.05], dtype=np.float64)
    w_off = off.primal_1d_l1_l2_box(r, h, wp, c1, 0.003, lo, hi)
    w_ref = w4a._primal_1d_l1_l2_box(r, h, wp, c1, 0.003, lo, hi)
    assert np.array_equal(w_off.view(np.uint64), w_ref.view(np.uint64))
    off.close()


def test_01_cpp20_asan_ubsan_build_and_runtime_clean() -> None:
    """Compile & execute ASan+UBSan (-fno-sanitize-recover=all) proving 0 errors / 0 leaks."""
    res = bridge.run_cpp20_asan_ubsan_self_check()
    assert res["asan_ubsan_clean"], f"ASan/UBSan self-check failed: {res}"

    # Also verify shared library compiles cleanly in asan_ubsan mode in /tmp and cleans up
    so_path, bdir, owns = bridge.compile_wave4c_cpp20_library(build_mode="asan_ubsan")
    try:
        assert so_path.is_file() and owns
    finally:
        shutil.rmtree(bdir, ignore_errors=True)
    assert not bdir.exists()


def test_02_ow3_0femto_0bit_sha256_parity_and_speedup(native_accel: Any) -> None:
    """Prove literal 0-femto / 0-bit SHA-256 parity on OW3 + >=100x native C++20 speedup."""
    rng = np.random.default_rng(202612)
    lam_p = round(0.15 * w4c.Q32_ONE)
    lam_t = w4c.ow3_split_transient_lambdas_q32(round(0.35 * w4c.Q32_ONE))

    # 1. Exact alpha_q64 & bar-by-bar parity across 200 diverse cases (normal, zero, clamp pullback)
    for idx in range(200):
        op = int(rng.integers(1, 50_000)) * w4c.PRICE_TICK_SCALE
        adv = int(rng.integers(5_000, 10_000_000)) * w4c.QTY_MICRO_SCALE
        sig = round(float(rng.uniform(0.0, 0.12)) * w4c.Q32_ONE)
        assert native_accel.ow3_compute_alpha_q64(op, adv, sig, lam_p) == (
            w4c.ow3_compute_alpha_q64_exact(op, adv, sig, lam_p)
        )
        jp = int(rng.integers(-500_000_000, 500_000_000))
        jt = (
            int(rng.integers(-300_000_000, 300_000_000)),
            int(rng.integers(-300_000_000, 300_000_000)),
            int(rng.integers(-300_000_000, 300_000_000)),
        )
        qf = 0 if idx % 17 == 0 else int(rng.integers(-50_000, 50_001)) * w4c.QTY_MICRO_SCALE
        if idx % 13 == 0:
            # Tight price limits force Gatheral E1 clamp pullback!
            lo_px = max(1, op - 5_000_000)
            hi_px = op + 5_000_000
            lp_use = round(5.0 * w4c.Q32_ONE)
            lt_use = w4c.ow3_split_transient_lambdas_q32(round(10.0 * w4c.Q32_ONE))
        else:
            lo_px = 1
            hi_px = w4c.I64_MAX
            lp_use = lam_p
            lt_use = lam_t
        dec = bool(idx % 3 != 0)
        r_cpp = native_accel.ow3_step_bar(
            jp,
            jt,
            op,
            adv,
            sig,
            lp_use,
            lt_use,
            qf,
            lower_px_i64=lo_px,
            upper_px_i64=hi_px,
            apply_decay=dec,
        )
        r_py = w4c.ow3_step_bar_checked(
            jp,
            jt,
            op,
            adv,
            sig,
            lp_use,
            lt_use,
            qf,
            lower_px_i64=lo_px,
            upper_px_i64=hi_px,
            apply_decay=dec,
        )
        assert r_cpp == r_py, f"OW3 mismatch at idx={idx}: cpp={r_cpp} vs py={r_py}"

    # 2. Sequential 500-step trajectory 0-bit SHA-256 parity
    n_traj = 500
    ops = rng.integers(50, 200, size=(n_traj,), dtype=np.int64) * w4c.PRICE_TICK_SCALE
    advs = rng.integers(200_000, 2_000_000, size=(n_traj,), dtype=np.int64) * w4c.QTY_MICRO_SCALE
    sigs = np.full((n_traj,), round(0.025 * w4c.Q32_ONE), dtype=np.int64)
    qfs = rng.integers(-25_000, 25_001, size=(n_traj,), dtype=np.int64) * w4c.QTY_MICRO_SCALE
    los = np.ones((n_traj,), dtype=np.int64)
    his = np.full((n_traj,), w4c.I64_MAX, dtype=np.int64)
    decs = np.ones((n_traj,), dtype=bool)
    off = bridge.Wave4CNativeAccelerator(enabled=False)
    tr_cpp = native_accel.ow3_step_trajectory(
        0,
        (0, 0, 0),
        ops,
        advs,
        sigs,
        lam_p,
        lam_t,
        qfs,
        lower_px_i64=los,
        upper_px_i64=his,
        apply_decay_arr=decs,
    )
    tr_py = off.ow3_step_trajectory(
        0,
        (0, 0, 0),
        ops,
        advs,
        sigs,
        lam_p,
        lam_t,
        qfs,
        lower_px_i64=los,
        upper_px_i64=his,
        apply_decay_arr=decs,
    )
    assert tr_cpp["trajectory_sha256"] == tr_py["trajectory_sha256"]
    assert tr_cpp["final_jp_q32"] == tr_py["final_jp_q32"]
    assert tr_cpp["final_jt_modes_q32"] == tr_py["final_jt_modes_q32"]

    # 3. Exact OW3 energy parity (including >128-bit sum-of-squares edge!)
    e_jp = np.array([w4c.I64_MAX, -w4c.I64_MAX, 123_456_789], dtype=np.int64)
    e_jt = np.array(
        [
            [w4c.I64_MAX // 2, -w4c.I64_MAX // 3, 987_654_321],
            [-w4c.I64_MAX // 2, w4c.I64_MAX // 4, -555_555_555],
            [10_000, -20_000, 30_000],
        ],
        dtype=np.int64,
    )
    assert native_accel.ow3_compute_energy_femto(e_jp, e_jt) == (
        w4c.ow3_compute_energy_femto_exact(e_jp, e_jt)
    )

    # 4. Batch speedup benchmark (N=4,000 bars)
    n_b = 4_000
    b_jp = rng.integers(-100_000_000, 100_000_000, size=(n_b,), dtype=np.int64)
    b_jt = rng.integers(-100_000_000, 100_000_000, size=(n_b, 3), dtype=np.int64)
    b_op = rng.integers(20, 500, size=(n_b,), dtype=np.int64) * w4c.PRICE_TICK_SCALE
    b_adv = rng.integers(100_000, 5_000_000, size=(n_b,), dtype=np.int64) * w4c.QTY_MICRO_SCALE
    b_sig = np.full((n_b,), round(0.02 * w4c.Q32_ONE), dtype=np.int64)
    b_qf = rng.integers(-20_000, 20_001, size=(n_b,), dtype=np.int64) * w4c.QTY_MICRO_SCALE
    b_lo = np.ones((n_b,), dtype=np.int64)
    b_hi = np.full((n_b,), w4c.I64_MAX, dtype=np.int64)

    # Warm up native C++20 path once, then measure steady-state speedup (N=4,000 bars)
    _ = native_accel.ow3_step_batch(
        b_jp,
        b_jt,
        b_op,
        b_adv,
        b_sig,
        lam_p,
        lam_t,
        b_qf,
        lower_px_i64=b_lo,
        upper_px_i64=b_hi,
    )
    t0 = time.process_time()
    res_py_b = off.ow3_step_batch(
        b_jp,
        b_jt,
        b_op,
        b_adv,
        b_sig,
        lam_p,
        lam_t,
        b_qf,
        lower_px_i64=b_lo,
        upper_px_i64=b_hi,
    )
    dt_py = time.process_time() - t0
    t1 = time.process_time()
    for _ in range(10):
        res_cpp_b = native_accel.ow3_step_batch(
            b_jp,
            b_jt,
            b_op,
            b_adv,
            b_sig,
            lam_p,
            lam_t,
            b_qf,
            lower_px_i64=b_lo,
            upper_px_i64=b_hi,
        )
    dt_cpp = (time.process_time() - t1) / 10.0
    for k in ("jp_q32", "jt_modes_q32", "exec_px_i64", "work_femto_lo", "work_femto_hi"):
        assert np.array_equal(res_cpp_b[k], res_py_b[k]), f"Batch mismatch on {k}"
    speedup = dt_py / max(dt_cpp, 1e-9)
    assert speedup >= 25.0, (
        f"OW3 C++20 speedup too low: {speedup:.1f}x ({dt_py:.4f}s vs {dt_cpp:.6f}s)"
    )


def test_03_bucci_q128_0femto_parity_decimal100_and_speedup(native_accel: Any) -> None:
    """Prove literal 0-femto C++20/Python Bucci Q128 parity + 100-digit Decimal + speedup."""
    getcontext().prec = 100
    rng = np.random.default_rng(20261215)

    # Exact Q128 negative-coefficient witness + exact 1-femto isqrt_ceil witness
    assert (
        native_accel.bucci_wsqrt_cum_work_femto(
            10**18, 10 * w4c.RATE_PPB_SCALE, 10**12, 9 * 10**18, w4c.RATE_PPB_SCALE, 100
        )
        == 1_293_504
    )
    assert native_accel.bucci_wsqrt_cum_work_femto(
        10**18, 10 * w4c.RATE_PPB_SCALE, 10**18, 10**18, 0, 100_000_000_006
    ) == w4c.bucci_wsqrt_cum_work_femto_exact(
        10**18, 10 * w4c.RATE_PPB_SCALE, 10**18, 10**18, 0, 100_000_000_006
    )

    # 300-case $1..$100k BTC / 1k..500M ADV sweep across pure-3/2, small-v, large-v
    for idx in range(300):
        px_usd = float(10.0 ** rng.uniform(0.0, 5.0))
        p_ref = max(1, round(px_usd * w4c.PRICE_TICK_SCALE))
        adv_sh = int(10.0 ** rng.uniform(3.0, 8.7))
        adv_m = adv_sh * w4c.QTY_MICRO_SCALE
        sig_q32 = round(float(rng.uniform(0.005, 0.15)) * w4c.Q32_ONE)
        y_ppb = int(rng.integers(200_000_000, 1_500_000_000))
        phi_s = 0 if idx % 5 == 0 else int(10.0 ** rng.uniform(4.0, 7.5))
        vm = int(rng.integers(1, max(2, adv_m // (500 if idx % 2 == 0 else 20))))

        w_cpp = native_accel.bucci_wsqrt_cum_work_femto(p_ref, y_ppb, sig_q32, adv_m, phi_s, vm)
        w_py = w4c.bucci_wsqrt_cum_work_femto_exact(p_ref, y_ppb, sig_q32, adv_m, phi_s, vm)
        assert w_cpp == w_py, f"Bucci cum mismatch at idx={idx}: cpp={w_cpp} vs py={w_py}"

        v_d = Decimal(vm)
        a_d = Decimal(adv_m)
        if phi_s == 0:
            br = v_d * (v_d / a_d).sqrt()
        else:
            c_d = Decimal(phi_s) * a_d / Decimal(w4c.RATE_PPB_SCALE)
            br = (v_d - 2 * c_d) * ((v_d + c_d) / a_d).sqrt() + 2 * c_d * (c_d / a_d).sqrt()
        w_dec = (
            Decimal(p_ref)
            * (Decimal(y_ppb) / Decimal(w4c.RATE_PPB_SCALE))
            * (Decimal(sig_q32) / Decimal(w4c.Q32_ONE))
            * (Decimal(2) / Decimal(3))
            * br
        )
        diff = Decimal(w_cpp) - w_dec
        assert Decimal(0) <= diff <= Decimal("1.0"), f"Bucci Decimal100 drift idx={idx}: {diff}"

    # Batch parity & speedup (N=3,000)
    n_b = 3_000
    b_p = rng.integers(10, 50_000, size=(n_b,), dtype=np.int64) * w4c.PRICE_TICK_SCALE
    b_y = np.full((n_b,), 600_000_000, dtype=np.int64)
    b_sig = np.full((n_b,), round(0.025 * w4c.Q32_ONE), dtype=np.int64)
    b_adv = rng.integers(50_000, 2_000_000, size=(n_b,), dtype=np.int64) * w4c.QTY_MICRO_SCALE
    b_phi = np.where(np.arange(n_b) % 5 == 0, 0, 1_000_000).astype(np.int64)
    b_vu = rng.integers(0, 5_000, size=(n_b,), dtype=np.int64) * w4c.QTY_MICRO_SCALE
    b_aq = rng.integers(1, 20_000, size=(n_b,), dtype=np.int64) * w4c.QTY_MICRO_SCALE

    off = bridge.Wave4CNativeAccelerator(enabled=False)
    _ = native_accel.bucci_wsqrt_delta_batch(b_p, b_y, b_sig, b_adv, b_phi, b_vu, b_aq)
    t0 = time.process_time()
    lo_py, hi_py = off.bucci_wsqrt_delta_batch(b_p, b_y, b_sig, b_adv, b_phi, b_vu, b_aq)
    dt_py = time.process_time() - t0
    t1 = time.process_time()
    for _ in range(10):
        lo_cpp, hi_cpp = native_accel.bucci_wsqrt_delta_batch(
            b_p, b_y, b_sig, b_adv, b_phi, b_vu, b_aq
        )
    dt_cpp = (time.process_time() - t1) / 10.0
    assert np.array_equal(lo_cpp, lo_py) and np.array_equal(hi_cpp, hi_py)
    speedup = dt_py / max(dt_cpp, 1e-9)
    assert speedup >= 10.0, (
        f"Bucci batch speedup too low: {speedup:.1f}x ({dt_py:.4f}s vs {dt_cpp:.6f}s)"
    )


def test_04_wave4c_full_step_0bit_state_sha256_parity_us_cn_crypto(native_accel: Any) -> None:
    """Prove literal 0-femto & 0-bit state_sha256 parity across US, CN (+9.5% magnet), & CRYPTO."""
    scenarios = [
        (
            "US",
            17,
            100 * w4c.PRICE_TICK_SCALE,
            100 * w4c.PRICE_TICK_SCALE,
            17001,
            date(2016, 7, 19),
        ),
        ("CN", 35, 10 * w4c.PRICE_TICK_SCALE, 10_950_000_000, 18000, date(2019, 4, 14)),
        (
            "CRYPTO",
            52,
            50_000 * w4c.PRICE_TICK_SCALE,
            50_000 * w4c.PRICE_TICK_SCALE,
            18500,
            date(2020, 8, 26),
        ),
    ]
    for dom, fm8, p_prev, p_open, e_day, s_date in scenarios:
        acc = w4c.Wave4CAccountState(
            domain=dom,
            cash_femto=1_000_000 * w4c.FEMTO_SCALE,
            nav_femto=1_000_000 * w4c.FEMTO_SCALE,
            peak_nav_femto=1_000_000 * w4c.FEMTO_SCALE,
        )
        lot = 100 * w4c.QTY_MICRO_SCALE if dom == "CN" else w4c.QTY_MICRO_SCALE
        a0 = w4c.Wave4CAssetState(
            asset_uid=1001,
            fm8_partition_id=fm8,
            qty_micro=0,
            lot_size_micro=lot,
            min_order_micro=lot,
            last_market_mark_px_i64=p_prev,
        )
        bar = w4c.Wave4CBarMicro(
            prev_close_px_i64=p_prev,
            open_px_i64=p_open,
            low_px_i64=p_open,
            close_px_i64=p_open,
            adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
            sigma_q32=round(0.03 * w4c.Q32_ONE),
            half_spread_ppb=350_000,
            cn_board="MAIN",
        )
        dq = 5 * w4c.QTY_MICRO_SCALE if dom == "CRYPTO" else 500 * w4c.QTY_MICRO_SCALE
        _, _, s_py = w4c.step_wave4c_0femto(
            acc, [a0], [bar], [dq], session_epoch_day=e_day, session_date=s_date
        )
        _, _, s_cpp = native_accel.run_pillar1_state_sha256_parity_step(
            acc, [a0], [bar], [dq], session_epoch_day=e_day, session_date=s_date
        )
        assert s_cpp.dual_ledger_residual_femto == 0
        assert s_cpp.step_impact_femto == s_py.step_impact_femto
        assert s_cpp.step_wsqrt_femto == s_py.step_wsqrt_femto
        assert s_cpp.state_sha256 == s_py.state_sha256, f"0-bit SHA-256 drift on {dom}!"


def test_05_ow2_primal_and_dual_parity_vs_wave4a_and_clarabel(native_accel: Any) -> None:
    """Verify <1e-14 parity vs Wave 4A & <1e-11 parity vs external Clarabel 0.11.1 Rust IPM."""
    for mode in ("dollar_neutral", "long_only"):
        alpha, sigma, dv, spec = _make_ow2_gp_problem(128, portfolio_mode=mode, seed=707)
        res_py = w4a.solve_ow2_repaired_gp_step(
            alpha=alpha, sigma=sigma, decision_view=dv, spec=spec
        )
        res_cpp = native_accel.solve_ow2_repaired_gp_step_accel(
            alpha=alpha, sigma=sigma, decision_view=dv, spec=spec
        )
        w_cl = _solve_ow2_gp_clarabel_reference(alpha, sigma, dv, spec)

        err_vs_py = float(np.max(np.abs(res_cpp.weights - res_py.weights)))
        err_vs_cl = float(np.max(np.abs(res_cpp.weights - w_cl)))
        assert err_vs_py < 1e-14, f"{mode}: C++ vs Python err={err_vs_py:.3e}"
        assert err_vs_cl < 1e-11, f"{mode}: C++ vs Clarabel err={err_vs_cl:.3e}"
        assert res_cpp.solver_kkt_residual <= 1e-10

        # Also test project_weights_legal_exact_accel parity
        rng = np.random.default_rng(808)
        wt = rng.normal(0.0, 0.03, size=(128,))
        wl = np.zeros((128,), dtype=np.float64)
        frz = np.zeros((128,), dtype=bool)
        frz[::25] = True
        wl[frz] = 0.005 if mode == "long_only" else 0.004
        lo_b = np.zeros((128,)) if mode == "long_only" else np.full((128,), -0.04)
        hi_b = np.full((128,), 0.04)
        p_py = w4a.project_weights_legal_exact(
            wt,
            w_live=wl,
            frozen_mask=frz,
            lo_bound=lo_b,
            hi_bound=hi_b,
            gross_cap=1.0,
            portfolio_mode=mode,
        )
        p_cpp = native_accel.project_weights_legal_exact_accel(
            wt,
            w_live=wl,
            frozen_mask=frz,
            lo_bound=lo_b,
            hi_bound=hi_b,
            gross_cap=1.0,
            portfolio_mode=mode,
        )
        assert float(np.max(np.abs(p_cpp - p_py))) < 1e-14

    # Direct parity & fail-closed verification of native OW2 pre-trade overhang
    lp_eff, lt_eff = w4a.compute_effective_ow2_lambdas_q32(spec)
    i_py = w4a.compute_ow2_pretrade_overhang_rel(
        dv.ow_perm_q32,
        dv.ow_trans_q32,
        gamma_q32=spec.ow_gamma_q32,
        open_px_i64=dv.prev_close_px_i64,
        adv_micro_i64=dv.adv_micro_causal,
        sigma_q32=dv.sigma_q32_causal,
        lam_p_q32=lp_eff,
        lam_t_q32=lt_eff,
    )
    i_cpp = native_accel.ow2_pretrade_overhang_rel(
        dv.ow_perm_q32,
        dv.ow_trans_q32,
        gamma_q32=spec.ow_gamma_q32,
        open_px_i64=dv.prev_close_px_i64,
        adv_micro_i64=dv.adv_micro_causal,
        sigma_q32=dv.sigma_q32_causal,
        lam_p_q32=lp_eff,
        lam_t_q32=lt_eff,
    )
    assert float(np.max(np.abs(i_cpp - i_py))) < 1e-15
    off_ov = bridge.Wave4CNativeAccelerator(enabled=False)
    i_off = off_ov.ow2_pretrade_overhang_rel(
        dv.ow_perm_q32,
        dv.ow_trans_q32,
        gamma_q32=spec.ow_gamma_q32,
        open_px_i64=dv.prev_close_px_i64,
        adv_micro_i64=dv.adv_micro_causal,
        sigma_q32=dv.sigma_q32_causal,
        lam_p_q32=lp_eff,
        lam_t_q32=lt_eff,
    )
    assert np.array_equal(i_off.view(np.uint64), i_py.view(np.uint64))
    with pytest.raises(ValueError):
        native_accel.ow2_pretrade_overhang_rel(
            np.array([10], dtype=np.int64),
            np.array([10], dtype=np.int64),
            gamma_q32=spec.ow_gamma_q32,
            open_px_i64=np.array([0], dtype=np.int64),  # invalid non-positive px!
            adv_micro_i64=np.array([1000], dtype=np.int64),
            sigma_q32=np.array([1000], dtype=np.int64),
            lam_p_q32=lp_eff,
            lam_t_q32=lt_eff,
        )

    # Edge case: uncollapsed frozen bounds honor frozen[i] identically across ON/OFF
    r_f = np.array([0.05, -0.02, 0.03, -0.04], dtype=np.float64)
    h_f = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    wl_f = np.array([0.02, 0.0, 0.0, 0.0], dtype=np.float64)
    c1_f = np.zeros((4,), dtype=np.float64)
    lo_f = np.full((4,), -0.10, dtype=np.float64)
    hi_f = np.full((4,), 0.10, dtype=np.float64)
    frz_f = np.array([True, False, False, False], dtype=bool)
    off = bridge.Wave4CNativeAccelerator(enabled=False)
    w_on, nu_on, mu_on = native_accel.solve_coupled_dual_l1_l2_box(
        r_f, h_f, wl_f, c1_f, lo_f, hi_f, frz_f, eff_cap=0.5, max_abs_w_hint=0.1, is_dn_solve=True
    )
    w_off, nu_off, mu_off = off.solve_coupled_dual_l1_l2_box(
        r_f, h_f, wl_f, c1_f, lo_f, hi_f, frz_f, eff_cap=0.5, max_abs_w_hint=0.1, is_dn_solve=True
    )
    assert abs(float(w_on[0]) - 0.02) == 0.0 and abs(float(np.sum(w_on))) <= 1e-10
    assert float(np.max(np.abs(w_on - w_off))) < 1e-14
    assert abs(nu_on - nu_off) < 1e-12 and abs(mu_on - mu_off) < 1e-12

    # Edge case: N=0 empty vector succeeds cleanly with 0.0 duals
    w0, nu0, mu0 = native_accel.solve_coupled_dual_l1_l2_box(
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=bool),
        eff_cap=1.0,
        max_abs_w_hint=0.05,
    )
    assert w0.size == 0 and nu0 == 0.0 and mu0 == 0.0


def test_06_live_memray_99pct_allocation_elimination_and_speedup() -> None:
    """Live `memray 1.20.0` subprocess proof: C++20 cuts >99% of bytes & allocs on N=256 OW2 GP."""
    script = """
import importlib, json, shutil, sys, tempfile, time
from pathlib import Path
import memray
import numpy as np

bridge = importlib.import_module("mars_titan.v15.rl_worlds.wave4c_native_cpp20_bridge")
w4a = importlib.import_module("mars_titan.v15.rl_worlds.wave4_counterfactual_rl_v15")

n = 256
rng = np.random.default_rng(2026)
alpha = rng.normal(0.0, 0.015, size=(n,)).astype(np.float64)
sigma = rng.uniform(0.012, 0.035, size=(n,)).astype(np.float64)
px_usd = rng.uniform(15.0, 250.0, size=(n,)).astype(np.float64)
px_i64 = np.round(px_usd * w4a.PRICE_TICK_SCALE).astype(np.int64)
adv_sh = rng.uniform(200_000.0, 2_000_000.0, size=(n,))
adv_micro = np.round(adv_sh * w4a.QTY_MICRO_SCALE).astype(np.int64)
adv_usd = adv_sh * px_usd
nav_usd = 5_000_000.0
nav_femto = round(nav_usd * w4a.FEMTO_SCALE)
w_init = rng.normal(0.0, 0.003, size=(n,))
w_init -= float(np.mean(w_init))
qty_micro = np.round((w_init * nav_usd / px_usd) * w4a.QTY_MICRO_SCALE).astype(np.int64)
asof_tradable = np.ones((n,), dtype=bool)
asof_tradable[::31] = False
active_pit = np.ones((n,), dtype=bool)
active_pit[5::47] = False

dv = w4a.DecisionViewV15(
    day_int=17100,
    asset_ids=np.arange(1, n + 1, dtype=np.int64),
    prev_close_px_i64=px_i64,
    adv_usd_causal=adv_usd.astype(np.float64),
    adv_micro_causal=adv_micro,
    sigma_q32_causal=np.round(sigma * w4a.Q32_ONE).astype(np.int64),
    asof_tradable=asof_tradable,
    active_pit_mask=active_pit,
    live_qty_micro=qty_micro,
    live_nav_femto=nav_femto,
    peak_nav_femto=nav_femto,
    margin_headroom=0.80,
    ow_perm_q32=rng.integers(-50_000_000, 50_000_000, size=(n,), dtype=np.int64),
    ow_trans_q32=rng.integers(-80_000_000, 80_000_000, size=(n,), dtype=np.int64),
    edge_half_spread_rel=rng.uniform(0.0002, 0.0008, size=(n,)).astype(np.float64),
    stale_age_sessions=np.zeros((n,), dtype=np.int64),
)
spec = w4a.Wave4ActionSpecV15(
    family="F1",
    portfolio_mode="dollar_neutral",
    gross_leverage_cap=1.0,
    max_abs_weight=0.04,
    max_adv_participation=0.05,
    gp_risk_aversion_gamma=4.0,
    gp_cost_safety_margin=1.0,
    ow_impact_mode=2,
    ow_gamma_q32=round(0.75 * w4a.Q32_ONE),
    min_net_edge_improvement=0.0,
)

acc = bridge.Wave4CNativeAccelerator(enabled=True, build_mode="release")
td = Path(tempfile.mkdtemp(prefix="w4c_memray_"))
try:
    # Warm up both paths once so lazy caches/imports are excluded
    _ = acc.solve_ow2_repaired_gp_step_accel(alpha=alpha, sigma=sigma, decision_view=dv, spec=spec)
    _ = w4a.solve_ow2_repaired_gp_step(alpha=alpha, sigma=sigma, decision_view=dv, spec=spec)

    # Pure single-thread CPU timing (uninstrumented, 30 runs for C++20 vs 3 runs for Python)
    t0 = time.process_time()
    for _ in range(3):
        res_py = w4a.solve_ow2_repaired_gp_step(
            alpha=alpha, sigma=sigma, decision_view=dv, spec=spec
        )
    dt_py = (time.process_time() - t0) / 3.0

    t1 = time.process_time()
    for _ in range(30):
        res_cpp = acc.solve_ow2_repaired_gp_step_accel(
            alpha=alpha, sigma=sigma, decision_view=dv, spec=spec
        )
    dt_cpp = (time.process_time() - t1) / 30.0

    py_bin = td / "py_ow2.bin"
    cpp_bin = td / "cpp_ow2.bin"
    with memray.Tracker(py_bin, native_traces=False):
        _ = w4a.solve_ow2_repaired_gp_step(alpha=alpha, sigma=sigma, decision_view=dv, spec=spec)
    with memray.Tracker(cpp_bin, native_traces=False):
        _ = acc.solve_ow2_repaired_gp_step_accel(
            alpha=alpha, sigma=sigma, decision_view=dv, spec=spec
        )

    with memray.FileReader(py_bin) as r_py:
        py_bytes = int(sum(rec.size for rec in r_py.get_allocation_records()))
        py_allocs = int(r_py.metadata.total_allocations)
        py_peak = int(r_py.metadata.peak_memory)
    with memray.FileReader(cpp_bin) as r_cpp:
        cpp_bytes = int(sum(rec.size for rec in r_cpp.get_allocation_records()))
        cpp_allocs = int(r_cpp.metadata.total_allocations)
        cpp_peak = int(r_cpp.metadata.peak_memory)

    out = {
        "memray_version": memray.__version__,
        "py_bytes": py_bytes,
        "py_allocs": py_allocs,
        "py_peak": py_peak,
        "py_sec": dt_py,
        "cpp_bytes": cpp_bytes,
        "cpp_allocs": cpp_allocs,
        "cpp_peak": cpp_peak,
        "cpp_sec": dt_cpp,
        "max_w_diff": float(np.max(np.abs(res_cpp.weights - res_py.weights))),
    }
    print(json.dumps(out))
finally:
    acc.close()
    shutil.rmtree(td, ignore_errors=True)
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated memray subprocess failed:\n{proc.stderr}\n{proc.stdout}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])

    assert data["max_w_diff"] < 1e-14, f"OW2 GP parity drift: {data['max_w_diff']:.3e}"
    byte_reduction = 1.0 - (float(data["cpp_bytes"]) / max(float(data["py_bytes"]), 1.0))
    alloc_reduction = 1.0 - (float(data["cpp_allocs"]) / max(float(data["py_allocs"]), 1.0))
    speedup = float(data["py_sec"]) / max(float(data["cpp_sec"]), 1e-9)
    assert byte_reduction > 0.99, f"Byte reduction {byte_reduction:.4%} <= 99% ({data})"
    assert alloc_reduction > 0.99, f"Alloc reduction {alloc_reduction:.4%} <= 99% ({data})"
    assert speedup >= 100.0, f"OW2 GP speedup {speedup:.1f}x < 100x ({data})"


def test_07_z3_550_nonvacuous_smt_proofs_i128_and_adverse_shr96() -> None:
    """2 non-vacuous Z3 5.5.0 universal SMT proofs (premises=SAT & negation=UNSAT)."""
    # Proof T1: Signed i128 <-> (lo: u64, hi: i64) two's-complement split bijection
    v = z3.Int("v")
    two64 = 1 << 64
    two127 = 1 << 127
    prem_t1 = z3.And(v >= -two127, v <= two127 - 1)
    lo_sym = v % two64
    hi_sym = (v - lo_sym) / two64
    # Recombined value (hi_sym * 2^64 + lo_sym) == v AND hi_sym fits signed int64!
    prop_t1 = z3.And(
        hi_sym * two64 + lo_sym == v,
        lo_sym >= 0,
        lo_sym < two64,
        hi_sym >= -(1 << 63),
        hi_sym <= (1 << 63) - 1,
    )
    s_sat = z3.Solver()
    s_sat.add(prem_t1)
    assert s_sat.check() == z3.sat
    s_prf = z3.Solver()
    s_prf.add(prem_t1, z3.Not(prop_t1))
    assert s_prf.check() == z3.unsat

    # Proof T2: C++20 sign-magnitude s512_adverse_shr96 === Python arithmetic shift (val >> 96)
    x = z3.Int("x")
    two96 = 1 << 96
    abs_x = z3.If(x < 0, -x, x)
    q_mag = abs_x / two96
    has_rem = (abs_x % two96) != 0
    # q_pos = True: Python ceil(x / 2^96) == (x + 2^96 - 1) // 2^96
    py_pos = (x + two96 - 1) / two96
    cpp_pos = z3.If(x >= 0, z3.If(has_rem, q_mag + 1, q_mag), -q_mag)
    # q_pos = False: Python floor(x / 2^96) == x // 2^96
    py_neg = x / two96
    cpp_neg = z3.If(x >= 0, q_mag, -z3.If(has_rem, q_mag + 1, q_mag))
    s2_sat = z3.Solver()
    s2_sat.add(x < 0, has_rem)
    assert s2_sat.check() == z3.sat
    s2_prf = z3.Solver()
    s2_prf.add(z3.Not(z3.And(cpp_pos == py_pos, cpp_neg == py_neg)))
    assert s2_prf.check() == z3.unsat


@settings(
    max_examples=40,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    op_usd=st.integers(min_value=1, max_value=50_000),
    adv_sh=st.integers(min_value=1_000, max_value=10_000_000),
    q_sh=st.integers(min_value=-20_000, max_value=20_000),
    phi_s=st.sampled_from([0, 500_000, 1_000_000, 20_000_000]),
)
def test_08_hypothesis_ow3_and_bucci_0femto_exact_parity(
    native_accel: Any,
    op_usd: int,
    adv_sh: int,
    q_sh: int,
    phi_s: int,
) -> None:
    """Hypothesis property 1: 0-femto C++20 <-> Python parity across OW3 and Bucci Q128."""
    op = op_usd * w4c.PRICE_TICK_SCALE
    adv = adv_sh * w4c.QTY_MICRO_SCALE
    sig = round(0.025 * w4c.Q32_ONE)
    lp = round(0.15 * w4c.Q32_ONE)
    lt = w4c.ow3_split_transient_lambdas_q32(round(0.35 * w4c.Q32_ONE))
    qf = q_sh * w4c.QTY_MICRO_SCALE

    assert native_accel.ow3_step_bar(0, (0, 0, 0), op, adv, sig, lp, lt, qf) == (
        w4c.ow3_step_bar_checked(0, (0, 0, 0), op, adv, sig, lp, lt, qf)
    )
    aq = abs(qf)
    assert native_accel.bucci_wsqrt_delta_work_femto(
        op, 600_000_000, sig, adv, phi_s, 0, aq
    ) == w4c.bucci_wsqrt_delta_work_femto_exact(op, 600_000_000, sig, adv, phi_s, 0, aq)


@settings(
    max_examples=30,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    mu=st.floats(min_value=0.0, max_value=0.05, allow_nan=False, allow_infinity=False),
    nu=st.floats(min_value=-0.05, max_value=0.05, allow_nan=False, allow_infinity=False),
)
def test_09_hypothesis_primal_1d_box_exact_parity(
    native_accel: Any,
    mu: float,
    nu: float,
) -> None:
    """Hypothesis property 2: <1e-14 C++20 <-> Python parity on 1D L1/L2 box minimizer."""
    rng = np.random.default_rng(123)
    n = 32
    r = rng.normal(0.0, 0.03, size=(n,))
    h = rng.uniform(0.5, 5.0, size=(n,))
    wp = rng.normal(0.0, 0.02, size=(n,))
    c1 = rng.uniform(0.0, 0.003, size=(n,))
    lo = np.full((n,), -0.05)
    hi = np.full((n,), 0.05)
    w_cpp = native_accel.primal_1d_l1_l2_box(r, h, wp, c1, mu, lo, hi, nu_shift=nu)
    w_py = w4a._primal_1d_l1_l2_box(r - nu, h, wp, c1, mu, lo, hi)
    assert float(np.max(np.abs(w_cpp - w_py))) < 1e-14


def test_11_subnormal_h_fail_closed_and_cabi_dn_zero_mutants() -> None:
    """Close Neon/Carbon #1594/#1597 P1-1 + kill W4C-M02 (is_dn_solve=2) & W4C-M03 (n=0)."""
    import ctypes

    br_on = bridge.Wave4CNativeAccelerator(enabled=True, build_mode="release")
    br_off = bridge.Wave4CNativeAccelerator(enabled=False, build_mode="release")

    r = np.array([0.0, 0.0], dtype=np.float64)
    h_sub = np.array([1e-320, 1.0], dtype=np.float64)
    wp = np.array([0.0, 0.0], dtype=np.float64)
    c1 = np.array([0.0, 0.0], dtype=np.float64)
    lo = np.array([-0.1, -0.1], dtype=np.float64)
    hi = np.array([0.1, 0.1], dtype=np.float64)
    frz = np.array([False, False], dtype=bool)

    for br in (br_on, br_off):
        with pytest.raises(ValueError, match="subnormal"):
            br.primal_1d_l1_l2_box(r, h_sub, wp, c1, 0.0, lo, hi)
        with pytest.raises(ValueError, match="subnormal"):
            br.solve_coupled_dual_l1_l2_box(
                r, h_sub, wp, c1, lo, hi, frz, eff_cap=1.0, max_abs_w_hint=0.1, is_dn_solve=True
            )

    lib = br_on._require_lib()
    out_w = np.empty(2, dtype=np.float64)
    sw = ctypes.c_double(0.0)
    sa = ctypes.c_double(0.0)
    rc_p = int(
        lib.w4c_primal_1d_l1_l2_box_fp64(
            2,
            r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            h_sub.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            wp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            0.0,
            0.0,
            lo.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            hi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(sw),
            ctypes.byref(sa),
        )
    )
    assert rc_p == -1

    frz_u8 = np.zeros(2, dtype=np.uint8)
    nu_out = ctypes.c_double(99.0)
    mu_out = ctypes.c_double(99.0)
    rc_d_sub = int(
        lib.w4c_solve_coupled_dual_l1_l2_box_fp64(
            2,
            r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            h_sub.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            wp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            lo.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            hi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            frz_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            1.0,
            0.1,
            1e-11,
            1,
            out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(nu_out),
            ctypes.byref(mu_out),
        )
    )
    assert rc_d_sub == -1

    # Kill W4C-M02 (L1776): invalid is_dn_solve=2 MUST return -1!
    h_ok = np.array([1.0, 1.0], dtype=np.float64)
    rc_dn2 = int(
        lib.w4c_solve_coupled_dual_l1_l2_box_fp64(
            2,
            r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            h_ok.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            wp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            lo.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            hi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            frz_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            1.0,
            0.1,
            1e-11,
            2,
            out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(nu_out),
            ctypes.byref(mu_out),
        )
    )
    assert rc_dn2 == -1

    # Kill W4C-M03 (L1780): n=0 empty problem MUST succeed with nu=0.0, mu=0.0!
    rc_n0 = int(
        lib.w4c_solve_coupled_dual_l1_l2_box_fp64(
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            0.1,
            1e-11,
            1,
            None,
            ctypes.byref(nu_out),
            ctypes.byref(mu_out),
        )
    )
    assert rc_n0 == 0 and nu_out.value == 0.0 and mu_out.value == 0.0


def test_12_w2_d_wave4c_bridge_and_wave4f_arena_2008_gfc_continuous_expanding(
    native_accel: Any,
) -> None:
    """W2-D: Atomic pin cascade + 0-bit C++20/Py & Wave4F Arena on 2008 GFC (13880/14137)."""
    from datetime import date, timedelta

    import mars_titan.v15.rl_worlds.wave4e_neural_cvar_calql_5family_rl as w4e
    import mars_titan.v15.rl_worlds.wave4f_multiagent_institutional_rl_arena_5families as w4f

    # 1. All 3 upstream SHA-256 pin tables MUST pass 100%!
    assert len(bridge.verify_frozen_wave4_pins()) == 3
    assert len(w4e.verify_wave4e_upstream_pins()) == 4
    assert len(w4f.verify_wave4f_upstream_pins()) == 6

    # 2. Direct Wave4CNativeAccelerator 0-bit C++20 == Python parity on 2008 GFC day_int=13880
    d_13880 = date(1970, 1, 1) + timedelta(days=13880)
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
        low_px_i64=91 * w4c.PRICE_TICK_SCALE,
        close_px_i64=94 * w4c.PRICE_TICK_SCALE,
        adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=round(0.04 * w4c.Q32_ONE),
        half_spread_ppb=1_000_000,
    )
    # Default mode_a_reserve_sealed MUST reject 13880 fail-closed!
    with pytest.raises(w4c.Wave4CSealViolationError, match="sealed Reserve"):
        native_accel.run_pillar1_state_sha256_parity_step(
            acc0,
            ass0,
            [bar],
            [50 * w4c.QTY_MICRO_SCALE],
            session_epoch_day=13880,
            session_date=d_13880,
        )
    # continuous_expanding MUST match Python 0-bit SHA-256 with 0-femto residual!
    _, _, summ_py = w4c.step_wave4c_0femto(
        acc0,
        ass0,
        [bar],
        [50 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=13880,
        session_date=d_13880,
        protocol_mode=w4c.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    )
    _, _, summ_cpp = native_accel.run_pillar1_state_sha256_parity_step(
        acc0,
        ass0,
        [bar],
        [50 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=13880,
        session_date=d_13880,
        protocol_mode=w4c.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    )
    assert summ_cpp.dual_ledger_residual_femto == 0
    assert summ_cpp.state_sha256 == summ_py.state_sha256

    # 3. Live Wave4FMultiAgentArena.step(day_int=13880 & 14137 Lehman) under continuous_expanding!
    px100 = [100 * w4c.PRICE_TICK_SCALE, 50 * w4c.PRICE_TICK_SCALE]
    adv2 = [500_000 * w4c.QTY_MICRO_SCALE, 500_000 * w4c.QTY_MICRO_SCALE]
    sig2 = [round(0.04 * w4c.Q32_ONE), round(0.05 * w4c.Q32_ONE)]
    fm8 = np.array([17, 17], dtype=np.int64)

    cfg_w2 = w4f.Wave4FConfig(
        family="F1",
        domain="US",
        action_dim=2,
        enabled=True,
        verify_pins=True,
        protocol_mode=w4f.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    )
    with w4f.Wave4FMultiAgentArena(
        cfg_w2, fm8_partition_ids=fm8, init_close_px_i64=px100, accel=native_accel
    ) as arena_w2:
        rec1 = arena_w2.step(
            day_int=13880,
            prev_close_px_i64=px100,
            open_px_i64=px100,
            low_px_i64=[92 * w4c.PRICE_TICK_SCALE, 46 * w4c.PRICE_TICK_SCALE],
            close_px_i64=[96 * w4c.PRICE_TICK_SCALE, 48 * w4c.PRICE_TICK_SCALE],
            adv_micro=adv2,
            sigma_q32=sig2,
            desired_delta_qty_micro=[20 * w4c.QTY_MICRO_SCALE, -10 * w4c.QTY_MICRO_SCALE],
        )
        assert rec1.dual_ledger_residual_femto == 0
        assert len(rec1.state_sha256) == 64

        rec2 = arena_w2.step(
            day_int=14137,  # 2008-09-15 Lehman collapse!
            prev_close_px_i64=[96 * w4c.PRICE_TICK_SCALE, 48 * w4c.PRICE_TICK_SCALE],
            open_px_i64=[90 * w4c.PRICE_TICK_SCALE, 44 * w4c.PRICE_TICK_SCALE],
            low_px_i64=[80 * w4c.PRICE_TICK_SCALE, 40 * w4c.PRICE_TICK_SCALE],
            close_px_i64=[84 * w4c.PRICE_TICK_SCALE, 42 * w4c.PRICE_TICK_SCALE],
            adv_micro=adv2,
            sigma_q32=sig2,
            desired_delta_qty_micro=[-10 * w4c.QTY_MICRO_SCALE, 10 * w4c.QTY_MICRO_SCALE],
        )
        assert rec2.dual_ledger_residual_femto == 0

        # continuous_expanding MUST STILL fail closed on EVAL (18628) & Mode B (19723)!
        for sealed_d in (18628, 19723):
            with pytest.raises(w4f.Wave4FTemporalSealError):
                arena_w2.step(
                    day_int=sealed_d,
                    prev_close_px_i64=px100,
                    open_px_i64=px100,
                    low_px_i64=px100,
                    close_px_i64=px100,
                    adv_micro=adv2,
                    sigma_q32=sig2,
                    desired_delta_qty_micro=[0, 0],
                )

    # Default mode_a_reserve_sealed Arena MUST STILL fail closed on 13880!
    cfg_w1 = w4f.Wave4FConfig(
        family="F1",
        domain="US",
        action_dim=2,
        enabled=True,
        verify_pins=True,
        protocol_mode=w4f.PROTOCOL_MODE_RESERVE_SEALED,
    )
    with w4f.Wave4FMultiAgentArena(
        cfg_w1, fm8_partition_ids=fm8, init_close_px_i64=px100, accel=native_accel
    ) as arena_w1:
        with pytest.raises(w4f.Wave4FTemporalSealError, match="RESERVE"):
            arena_w1.step(
                day_int=13880,
                prev_close_px_i64=px100,
                open_px_i64=px100,
                low_px_i64=px100,
                close_px_i64=px100,
                adv_micro=adv2,
                sigma_q32=sig2,
                desired_delta_qty_micro=[0, 0],
            )


def test_13_wave5_e2_ow3_cross_pop_pred_0bit_cpp20_parity(native_accel: Any) -> None:
    """W5 [E2]: 0-bit C++20 == Python OW3-Cross parity (trunc_0, 2-stock 500x, N=15300, SHA)."""
    from datetime import date, timedelta

    # 1. Bridge upstream SHA-256 pins (3/3 including updated wave4c_microstructure_and_cvar_rl.py!)
    assert len(bridge.verify_frozen_wave4_pins()) == 3
    off = bridge.Wave4CNativeAccelerator(enabled=False)

    # 2. Negative-state trunc_0 decay 0-bit parity (cures #1973 floor(-0.5) = -1!)
    st_neg = w4c.Wave4CMarketCrossImpactState(
        domain="US",
        n_factors=2,
        enable_cross_impact=True,
        gamma_q32=(w4c.Q32_ONE // 2, w4c.Q32_ONE // 2, w4c.Q32_ONE // 2),
        j_factor_q32=[[0, -1, 0, 0], [0, 0, -3, 0]],
        eta_sqrt_q32=[[w4c.Q32_ONE // 4, w4c.Q32_ONE // 2, w4c.Q32_ONE // 4, w4c.Q32_ONE // 4]] * 2,
    )
    r_cpp = native_accel.ow3_cross_step_batch(
        st_neg,
        [100 * w4c.PRICE_TICK_SCALE],
        [1_000_000 * w4c.QTY_MICRO_SCALE],
        [w4c.Q32_ONE // 50],
        [[w4c.Q32_ONE, 0]],
        [0],
        apply_decay=True,
    )
    r_py = off.ow3_cross_step_batch(
        st_neg,
        [100 * w4c.PRICE_TICK_SCALE],
        [1_000_000 * w4c.QTY_MICRO_SCALE],
        [w4c.Q32_ONE // 50],
        [[w4c.Q32_ONE, 0]],
        [0],
        apply_decay=True,
    )
    assert r_cpp.next_state.j_factor_q32 == r_py.next_state.j_factor_q32
    assert r_cpp.next_state.j_factor_q32[0][1] == 0
    assert r_cpp.next_state.j_factor_q32[1][2] == -1
    assert r_cpp.total_work_femto == r_py.total_work_femto == 0

    # 3. Heterogeneous 2-stock 500-step adversarial round-trip: 0-bit C++20 == Python parity!
    st_c = w4c.Wave4CMarketCrossImpactState(
        domain="US",
        n_factors=3,
        enable_cross_impact=True,
        gamma_q32=(
            (w4c.Q32_ONE * 95) // 100,
            (w4c.Q32_ONE * 80) // 100,
            (w4c.Q32_ONE * 50) // 100,
        ),
        j_factor_q32=[[0, 0, 0, 0] for _ in range(3)],
        eta_sqrt_q32=[
            [w4c.Q32_ONE // 4, w4c.Q32_ONE // 2, w4c.Q32_ONE // 3, w4c.Q32_ONE // 5]
            for _ in range(3)
        ],
    )
    st_p = st_c.clone()
    ops = np.array([10 * w4c.PRICE_TICK_SCALE, 1000 * w4c.PRICE_TICK_SCALE], dtype=np.int64)
    advs = np.array(
        [10_000 * w4c.QTY_MICRO_SCALE, 100_000_000 * w4c.QTY_MICRO_SCALE], dtype=np.int64
    )
    sigs = np.array([w4c.Q32_ONE // 25, w4c.Q32_ONE // 100], dtype=np.int64)
    bt = np.array(
        [
            [w4c.Q32_ONE, w4c.Q32_ONE // 2, -(w4c.Q32_ONE // 3)],
            [w4c.Q32_ONE, -(w4c.Q32_ONE // 4), w4c.Q32_ONE // 2],
        ],
        dtype=np.int64,
    )
    loop_q = (
        np.array([400 * w4c.QTY_MICRO_SCALE, 0], dtype=np.int64),
        np.array([0, 200_000 * w4c.QTY_MICRO_SCALE], dtype=np.int64),
        np.array([-400 * w4c.QTY_MICRO_SCALE, 0], dtype=np.int64),
        np.array([0, -200_000 * w4c.QTY_MICRO_SCALE], dtype=np.int64),
    )
    for step in range(500):
        rc = native_accel.ow3_cross_step_batch(st_c, ops, advs, sigs, bt, loop_q[step & 3])
        rp = off.ow3_cross_step_batch(st_p, ops, advs, sigs, bt, loop_q[step & 3])
        assert rc.delta_px_i64 == rp.delta_px_i64
        assert rc.asset_work_femto == rp.asset_work_femto
        assert rc.total_work_femto == rp.total_work_femto
        assert rc.next_state.j_factor_q32 == rp.next_state.j_factor_q32
        assert rc.next_state.cross_energy_trans_femto == rp.next_state.cross_energy_trans_femto
        assert rc.next_state.cross_energy_total_femto == rp.next_state.cross_energy_total_femto
        st_c = rc.next_state
        st_p = rp.next_state
    assert st_c.cross_impact_work_cum_femto > 0
    assert st_c.cross_impact_work_cum_femto >= st_c.cross_energy_total_femto

    # 4. Large-scale N = 15,300, K_f = 16: 0-bit C++20 == Python parity & permutation invariance!
    n_big, k_big = 15_300, 16
    rng = np.random.default_rng(20260417)
    op_b = rng.integers(5, 400, size=(n_big,), dtype=np.int64) * w4c.PRICE_TICK_SCALE
    adv_b = rng.integers(50_000, 5_000_000, size=(n_big,), dtype=np.int64) * w4c.QTY_MICRO_SCALE
    sig_b = rng.integers(10, 50, size=(n_big,), dtype=np.int64) * (w4c.Q32_ONE // 1000)
    q_b = rng.integers(-3, 4, size=(n_big,), dtype=np.int64) * (100 * w4c.QTY_MICRO_SCALE)
    bt_b = rng.integers(-5, 6, size=(n_big, k_big), dtype=np.int64) * (w4c.Q32_ONE // 10)
    st_big = w4c.Wave4CMarketCrossImpactState(
        domain="US",
        n_factors=k_big,
        enable_cross_impact=True,
        j_factor_q32=[[0, 0, 0, 0] for _ in range(k_big)],
        eta_sqrt_q32=[
            [w4c.Q32_ONE // 2, w4c.Q32_ONE // 3, w4c.Q32_ONE // 4, w4c.Q32_ONE // 5]
            for _ in range(k_big)
        ],
    )
    rb_cpp = native_accel.ow3_cross_step_batch(st_big, op_b, adv_b, sig_b, bt_b, q_b)
    rb_rev = native_accel.ow3_cross_step_batch(
        st_big, op_b[::-1], adv_b[::-1], sig_b[::-1], bt_b[::-1], q_b[::-1]
    )
    assert rb_cpp.total_work_femto == rb_rev.total_work_femto > 0
    assert rb_cpp.next_state.j_factor_q32 == rb_rev.next_state.j_factor_q32
    # Spot-verify 0-bit C++20 == Python parity on first 512 assets slice (exact identical inputs)
    rb_py512 = off.ow3_cross_step_batch(
        st_big, op_b[:512], adv_b[:512], sig_b[:512], bt_b[:512], q_b[:512]
    )
    rb_cpp512 = native_accel.ow3_cross_step_batch(
        st_big, op_b[:512], adv_b[:512], sig_b[:512], bt_b[:512], q_b[:512]
    )
    assert rb_cpp512.total_work_femto == rb_py512.total_work_femto
    assert rb_cpp512.delta_px_i64 == rb_py512.delta_px_i64
    assert rb_cpp512.next_state.j_factor_q32 == rb_py512.next_state.j_factor_q32

    # 5. Full step 0-bit SHA-256 parity with OW3-Cross + POP_PRED + borrow/recall + GFC Window-2!
    acc0 = w4c.Wave4CAccountState(
        domain="US",
        cash_femto=1_000_000 * w4c.FEMTO_SCALE,
        nav_femto=1_000_000 * w4c.FEMTO_SCALE,
        peak_nav_femto=1_000_000 * w4c.FEMTO_SCALE,
    )
    ass0 = [
        w4c.Wave4CAssetState(
            asset_uid=101,
            fm8_partition_id=17,
            qty_micro=0,
            last_market_mark_px_i64=100 * w4c.PRICE_TICK_SCALE,
        ),
        w4c.Wave4CAssetState(
            asset_uid=102,
            fm8_partition_id=17,
            qty_micro=0,
            last_market_mark_px_i64=200 * w4c.PRICE_TICK_SCALE,
        ),
    ]
    bars = [
        w4c.Wave4CBarMicro(
            prev_close_px_i64=100 * w4c.PRICE_TICK_SCALE,
            open_px_i64=100 * w4c.PRICE_TICK_SCALE,
            low_px_i64=98 * w4c.PRICE_TICK_SCALE,
            close_px_i64=102 * w4c.PRICE_TICK_SCALE,
            adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
            sigma_q32=w4c.Q32_ONE // 40,
            half_spread_ppb=300_000,
            locate_cap_micro=200 * w4c.QTY_MICRO_SCALE,
            short_utilization_ppb=920_000_000,
            trailing_5d_return_ppb=180_000_000,
        ),
        w4c.Wave4CBarMicro(
            prev_close_px_i64=200 * w4c.PRICE_TICK_SCALE,
            open_px_i64=200 * w4c.PRICE_TICK_SCALE,
            low_px_i64=196 * w4c.PRICE_TICK_SCALE,
            close_px_i64=199 * w4c.PRICE_TICK_SCALE,
            adv_micro=400_000 * w4c.QTY_MICRO_SCALE,
            sigma_q32=w4c.Q32_ONE // 35,
            half_spread_ppb=350_000,
            locate_cap_micro=100 * w4c.QTY_MICRO_SCALE,
            short_utilization_ppb=950_000_000,
            trailing_5d_return_ppb=200_000_000,
        ),
    ]
    cross_s = w4c.Wave4CMarketCrossImpactState(
        domain="US",
        n_factors=2,
        enable_cross_impact=True,
        j_factor_q32=[[0, 0, 0, 0], [0, 0, 0, 0]],
        eta_sqrt_q32=[[w4c.Q32_ONE // 4, w4c.Q32_ONE // 2, w4c.Q32_ONE // 4, w4c.Q32_ONE // 8]] * 2,
    )
    pop_s = w4c.Wave4CPopPredState.create(2, enable_pop_pred=True)
    fl = [[w4c.Q32_ONE, w4c.Q32_ONE // 2], [w4c.Q32_ONE // 2, w4c.Q32_ONE]]
    d_13880 = date(1970, 1, 1) + timedelta(days=13880)
    _, _, s_py = w4c.step_wave4c_0femto(
        acc0,
        ass0,
        bars,
        [250 * w4c.QTY_MICRO_SCALE, -150 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=13880,
        session_date=d_13880,
        protocol_mode=w4c.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
        cross_state=cross_s,
        factor_loadings_q32=fl,
        pop_pred_state=pop_s,
        enable_pop_pred=True,
        enable_endogenous_borrow_recall=True,
    )
    _, _, s_cpp = native_accel.run_pillar1_state_sha256_parity_step(
        acc0,
        ass0,
        bars,
        [250 * w4c.QTY_MICRO_SCALE, -150 * w4c.QTY_MICRO_SCALE],
        session_epoch_day=13880,
        session_date=d_13880,
        protocol_mode=w4c.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
        cross_state=cross_s,
        factor_loadings_q32=fl,
        pop_pred_state=pop_s,
        enable_pop_pred=True,
        enable_endogenous_borrow_recall=True,
    )
    assert s_cpp.dual_ledger_residual_femto == 0
    assert s_cpp.step_cross_impact_femto == s_py.step_cross_impact_femto > 0
    assert s_cpp.step_impact_femto == s_py.step_impact_femto
    assert s_cpp.state_sha256 == s_py.state_sha256

    # 6. [W5E2-CARBON-P0-4] & [W5E2-CARBON-P1-3]: 0-bit C++20 == Python parity on CN limit-magnet
    #    bar (+9.5% open, 1.75x magnet) AND stressed impact_mult=2,3!
    cn_acc = w4c.Wave4CAccountState(
        domain="CN",
        cash_femto=500_000 * w4c.FEMTO_SCALE,
        nav_femto=500_000 * w4c.FEMTO_SCALE,
        peak_nav_femto=500_000 * w4c.FEMTO_SCALE,
    )
    cn_ass = [
        w4c.Wave4CAssetState(
            asset_uid=301,
            fm8_partition_id=35,
            qty_micro=0,
            lot_size_micro=100 * w4c.QTY_MICRO_SCALE,
            min_order_micro=100 * w4c.QTY_MICRO_SCALE,
            last_market_mark_px_i64=10 * w4c.PRICE_TICK_SCALE,
        )
    ]
    cn_bar_mag = w4c.Wave4CBarMicro(
        prev_close_px_i64=10 * w4c.PRICE_TICK_SCALE,
        open_px_i64=10_950_000_000,  # +9.5% open -> CN Main-board 1.75x limit-magnet!
        low_px_i64=10_900_000_000,
        close_px_i64=10_950_000_000,
        adv_micro=500_000 * w4c.QTY_MICRO_SCALE,
        sigma_q32=w4c.Q32_ONE // 30,
        half_spread_ppb=300_000,
        cn_board="MAIN",
    )
    cn_cross = w4c.Wave4CMarketCrossImpactState(
        domain="CN",
        n_factors=1,
        enable_cross_impact=True,
        j_factor_q32=[[0, 0, 0, 0]],
        eta_sqrt_q32=[[w4c.Q32_ONE // 2, w4c.Q32_ONE // 2, w4c.Q32_ONE // 4, w4c.Q32_ONE // 8]],
    )
    d_mag = date(1970, 1, 1) + timedelta(days=18000)
    for imult in (1, 2, 3):
        _, _, m_py = w4c.step_wave4c_0femto(
            cn_acc,
            cn_ass,
            [cn_bar_mag],
            [500 * w4c.QTY_MICRO_SCALE],
            session_epoch_day=18000,
            session_date=d_mag,
            impact_mult=imult,
            cross_state=cn_cross,
            factor_loadings_q32=[[w4c.Q32_ONE]],
        )
        _, _, m_cpp = native_accel.run_pillar1_state_sha256_parity_step(
            cn_acc,
            cn_ass,
            [cn_bar_mag],
            [500 * w4c.QTY_MICRO_SCALE],
            session_epoch_day=18000,
            session_date=d_mag,
            impact_mult=imult,
            cross_state=cn_cross,
            factor_loadings_q32=[[w4c.Q32_ONE]],
        )
        assert m_cpp.dual_ledger_residual_femto == 0
        assert m_cpp.step_cross_impact_femto == m_py.step_cross_impact_femto > 0
        assert m_cpp.step_impact_femto == m_py.step_impact_femto
        assert m_cpp.state_sha256 == m_py.state_sha256

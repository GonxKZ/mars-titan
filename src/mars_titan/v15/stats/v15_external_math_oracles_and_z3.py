#!/usr/bin/env python3
"""MARS-TITAN V15 — External Independent Math Oracles, Z3 SMT Proofs & Stateful Fuzzers.

Strictly additive verification suite (`#1394` Tier-1 pack, `0.0%` production hot-loop bloat):
  1. `scoringrules` CRPS Oracle vs frozen Wave 3C Gaussian CRPS & Wave 3E/3F piecewise-linear
     Gasthaus `CRPS_PL` (`SHARED.CRPS.PL9.V1`).
  2. `arch` Hansen Superior Predictive Ability (`SPA`) & Model Confidence Set (`MCS`) Oracle
     vs frozen Wave 3C paired Newey-West DM-HAC + 6-block Ibragimov-Muller test.
  3. `clarabel` Rust Interior-Point QP Oracle vs frozen Wave 4 `O(N)` `OW2`-repaired GP-Gatheral
     KKT solver (`solve_ow2_repaired_gp_step`) & `project_weights_legal_exact` (both
     `dollar_neutral` w/ frozen legs and `long_only`).
  4. `Z3` Formal SMT Mathematical Proofs (`unsat` of negation over ALL integers — NOT sampling!):
       - Mode-A (`<= 18627`) / Reserve (`13149..14609`) / Mode-B (`>= 19723`) strict disjointness.
       - `.v15b` 64-byte alignment & strictly non-overlapping slab layout arithmetic.
       - Exact integer `OW2` quadratic-impact telescoping (`0`-femto order-splitting residual) &
         `E1` Gatheral energy round-trip non-arbitrage (`W1 + W2 >= 0`).
       - `MaturedOriginQueue` lag-2 calendar + trading-session causality soundness.
  5. `Hypothesis` `RuleBasedStateMachine` Stateful Causality Fuzzers exercising the REAL frozen
     `MaturedOriginQueue` (`wave3c_reliability_ortho_and_fp.py`) and `CausalO2OVolClock3F`
     (`wave3f_vol_crps_eb_mtl_core.py`), including adversarial seal attacks & 0-ULP Core/Tail
     isolation (`3F-K05`).
  6. `pandera.polars` + `beartype` + `jaxtyping` test-boundary schema & strict FP32/FP64 contract
     verification (`0` runtime decorators in production CUDA-Graph loops).

STRICT HYGIENE:
  - `0` edits to frozen modules or `/home/gonzalo/mars-titan`.
  - `0` bare `assert` statements (explicit typed `OracleParityError` / `ValueError` everywhere).
  - Strict IEEE-754 FP32/FP64 only (`#1934`); `0` Mode-B / EVAL / Reserve reads.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from types import ModuleType
from typing import Any

import numpy as np
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    rule,
    run_state_machine_as_test,
)
from scipy import sparse

try:
    import clarabel
except ImportError:  # pragma: no cover - optional dev-verify group
    clarabel = None  # type: ignore[assignment]

_SAVED_PANDERA_ENV: dict[str, str | None] = {
    k: os.environ.get(k) for k in ("PYARROW_IGNORE_TIMEZONE", "SPARK_LOCAL_IP")
}
try:
    import pandera.polars as pa
except ImportError:  # pragma: no cover - optional dev-verify group
    pa = None  # type: ignore[assignment]
finally:
    # Pandera's pyspark hook unconditionally sets PYARROW_IGNORE_TIMEZONE="1" at import
    # time, which silently strips tzinfo in PyArrow C++ writes (Mode-A/Mode-B boundary hazard).
    for _k, _prev in _SAVED_PANDERA_ENV.items():
        if _prev is None:
            os.environ.pop(_k, None)
        else:
            os.environ[_k] = _prev

try:
    import polars as pl
except ImportError:  # pragma: no cover - optional data extra
    pl = None  # type: ignore[assignment]

try:
    import scoringrules as sr
except ImportError:  # pragma: no cover - optional reference group
    sr = None  # type: ignore[assignment]

try:
    import z3
except ImportError:  # pragma: no cover - optional dev-verify group
    z3 = None  # type: ignore[assignment]

try:
    from arch.bootstrap import MCS, SPA
except ImportError:  # pragma: no cover - optional research extra
    MCS = None  # type: ignore[assignment]
    SPA = None  # type: ignore[assignment]

try:
    from beartype import beartype
except ImportError:  # pragma: no cover - optional dev-verify group

    def beartype(fn: Any) -> Any:  # type: ignore[misc]
        return fn


try:
    from jaxtyping import Float64
except ImportError:  # pragma: no cover - optional dev-verify group
    Float64 = Any  # type: ignore[assignment,misc]

# ---------------------------------------------------------------------------
# Constants, Exceptions & Canonical V15 Module Loader
# ---------------------------------------------------------------------------

MODE_A_MAX_DAY: int = 18627
RESERVE_START_DAY: int = 13149
RESERVE_END_DAY: int = 14609
MODE_B_START_DAY: int = 19723
V15B_ALIGNMENT_BYTES: int = 64
V15B_HEADER_BYTES: int = 64

_CANONICAL_V15_MODULES: dict[str, str] = {
    "wave3c_reliability_ortho_and_fp.py": "mars_titan.v15.stats.wave3c_reliability_ortho_and_fp",
    "wave3e_sft_calibration_antiforgetting.py": (
        "mars_titan.v15.stats.wave3e_sft_calibration_antiforgetting"
    ),
    "wave3f_vol_crps_eb_mtl_core.py": "mars_titan.v15.stats.wave3f_vol_crps_eb_mtl_core",
    "wave4_counterfactual_rl_v15.py": "mars_titan.v15.rl_worlds.wave4_counterfactual_rl_v15",
}
_MODULE_CACHE: dict[str, ModuleType] = {}


class OracleParityError(RuntimeError):
    """Raised fail-closed when an external mathematical oracle detects a discrepancy."""


def _load_frozen_scratch_module(filename: str, alias: str) -> ModuleType:
    """Resolve and import a canonical promoted V15 module cleanly (zero scratch paths)."""
    cached = _MODULE_CACHE.get(alias)
    if cached is not None:
        return cached
    canon = _CANONICAL_V15_MODULES.get(filename)
    if canon is None:
        raise FileNotFoundError(f"Unknown V15 module filename: {filename}")
    mod = importlib.import_module(canon)
    _MODULE_CACHE[alias] = mod
    return mod


def _require_condition(cond: bool, message: str) -> None:
    if not cond:
        raise OracleParityError(message)


# ---------------------------------------------------------------------------
# 1. External Oracle: `scoringrules` vs Wave 3C / 3E / 3F Exact CRPS
# ---------------------------------------------------------------------------


@beartype
def _check_fp64_1d_contract(arr: Float64[np.ndarray, "n"]) -> float:  # noqa: F821, UP037
    """Test-harness boundary check combining `beartype` + `jaxtyping` (`0` prod overhead)."""
    if not bool(np.all(np.isfinite(arr))):
        raise OracleParityError("NON_FINITE_FP64_ARRAY_AT_ORACLE_BOUNDARY")
    return float(np.mean(arr))


def verify_crps_against_scoringrules(*, seed: int = 42) -> dict[str, Any]:
    """Cross-verify Wave 3C Gaussian CRPS & Wave 3E/3F `CRPS_PL` against `scoringrules`."""
    import torch
    from scipy.stats import norm

    w3c = _load_frozen_scratch_module(
        "wave3c_reliability_ortho_and_fp.py", "_v15_oracle_wave3c_rel"
    )
    w3e = _load_frozen_scratch_module(
        "wave3e_sft_calibration_antiforgetting.py", "_v15_oracle_wave3e_sft"
    )
    w3f = _load_frozen_scratch_module("wave3f_vol_crps_eb_mtl_core.py", "_v15_oracle_wave3f_core")

    rng = np.random.default_rng(seed)
    n = 128
    mu = rng.normal(0.0, 0.03, size=n).astype(np.float64)
    sigma = rng.uniform(0.005, 0.08, size=n).astype(np.float64)
    y = (mu + rng.normal(0.0, 1.0, size=n) * sigma).astype(np.float64)

    # (A) Exact analytical Gaussian CRPS: Wave 3C vs `scoringrules.crps_normal` (mean & elementwise)
    w3c_gauss_out = w3c.compute_crps_gaussian_exact_fp64(y, mu, sigma)
    w3c_gauss_mean = float(w3c_gauss_out["crps_gaussian_exact"])
    sr_gauss = np.asarray(sr.crps_normal(y, mu, sigma), dtype=np.float64)
    sr_gauss_mean = _check_fp64_1d_contract(sr_gauss)
    gauss_mean_abs_err = abs(w3c_gauss_mean - sr_gauss_mean)
    w3c_gauss_elem = np.array(
        [
            float(
                w3c.compute_crps_gaussian_exact_fp64(y[i : i + 1], mu[i : i + 1], sigma[i : i + 1])[
                    "crps_gaussian_exact"
                ]
            )
            for i in range(n)
        ],
        dtype=np.float64,
    )
    gauss_elem_max_abs_err = float(np.max(np.abs(w3c_gauss_elem - sr_gauss)))
    _require_condition(
        gauss_mean_abs_err < 1e-12 and gauss_elem_max_abs_err < 1e-12,
        f"GAUSSIAN_CRPS_ORACLE_MISMATCH: mean_err={gauss_mean_abs_err:.3e}, "
        f"elem_max_err={gauss_elem_max_abs_err:.3e} >= 1e-12",
    )

    # (B) Dense Gaussian quantile grid (K=99): Wave 3F NumPy & Wave 3E Torch vs `scoringrules`
    taus_dense = np.linspace(0.01, 0.99, 99, dtype=np.float64)
    z_dense = norm.ppf(taus_dense)
    q_dense = mu[:, None] + sigma[:, None] * z_dense[None, :]

    w3f_dense = np.asarray(
        w3f.compute_crps_pl_np_fp64(y, q_dense, quantile_levels=taus_dense)["crps_per_obs"],
        dtype=np.float64,
    )
    w3e_dense = (
        w3e.crps_piecewise_linear_exact_fp64(
            torch.from_numpy(q_dense),
            torch.from_numpy(y),
            quantile_levels=taus_dense,
        )
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    w3e_vs_w3f_max_abs = float(np.max(np.abs(w3e_dense - w3f_dense)))
    pl_vs_sr_gauss_max_abs = float(np.max(np.abs(w3f_dense - sr_gauss)))
    sr_ens_dense = np.asarray(
        sr.crps_ensemble(y, q_dense, estimator="nrg", sorted_ensemble=True), dtype=np.float64
    )
    pl_vs_sr_ens_mean_abs = float(np.mean(np.abs(w3f_dense - sr_ens_dense)))
    _require_condition(
        w3e_vs_w3f_max_abs < 1e-13,
        f"W3E_W3F_CRPS_DIVERGENCE: max_abs={w3e_vs_w3f_max_abs:.3e}",
    )
    _require_condition(
        pl_vs_sr_gauss_max_abs < 1e-3,
        f"CRPS_PL_DENSE_VS_NORMAL_EXCESS: max_abs={pl_vs_sr_gauss_max_abs:.3e}",
    )

    # (C) Canonical 9-quantile grid (`SHARED.CRPS.PL9.V1`) vs `scoringrules.crps_quantile`
    taus_9 = np.asarray(w3f.QUANTILE_LEVELS_9, dtype=np.float64)
    q_9 = mu[:, None] + sigma[:, None] * norm.ppf(taus_9)[None, :]
    w3f_pl9 = np.asarray(
        w3f.compute_crps_pl_np_fp64(y, q_9, quantile_levels=taus_9)["crps_per_obs"],
        dtype=np.float64,
    )
    sr_q9 = np.asarray(sr.crps_quantile(y, q_9, taus_9), dtype=np.float64)
    pl9_vs_sr_q9_corr = float(np.corrcoef(w3f_pl9, sr_q9)[0, 1])
    _require_condition(
        pl9_vs_sr_q9_corr > 0.99,
        f"CRPS_PL9_VS_SCORINGRULES_QUANTILE_LOW_CORR: corr={pl9_vs_sr_q9_corr:.6f}",
    )

    # (D) Degenerate point-mass identity: CRPS(delta_c, y) == |y - c|
    q_point = np.repeat(mu[:, None], taus_9.size, axis=1)
    w3f_point = np.asarray(
        w3f.compute_crps_pl_np_fp64(y, q_point, quantile_levels=taus_9)["crps_per_obs"],
        dtype=np.float64,
    )
    sr_point = np.asarray(sr.crps_ensemble(y, q_point, estimator="nrg"), dtype=np.float64)
    exact_mae = np.abs(y - mu)
    point_err_w3f = float(np.max(np.abs(w3f_point - exact_mae)))
    point_err_sr = float(np.max(np.abs(sr_point - exact_mae)))
    _require_condition(
        point_err_w3f < 1e-13 and point_err_sr < 1e-13,
        f"POINT_MASS_CRPS_ERR: w3f={point_err_w3f:.3e}, sr={point_err_sr:.3e}",
    )

    return {
        "pass": True,
        "n_obs": n,
        "gaussian_exact_mean_abs_err": gauss_mean_abs_err,
        "gaussian_exact_max_abs_err": gauss_elem_max_abs_err,
        "w3e_torch_vs_w3f_np_max_abs_err": w3e_vs_w3f_max_abs,
        "pl99_vs_sr_crps_normal_max_abs_err": pl_vs_sr_gauss_max_abs,
        "pl99_vs_sr_crps_ensemble_mean_abs_err": pl_vs_sr_ens_mean_abs,
        "pl9_vs_sr_crps_quantile_corr": pl9_vs_sr_q9_corr,
        "point_mass_w3f_max_abs_err": point_err_w3f,
        "point_mass_sr_max_abs_err": point_err_sr,
    }


# ---------------------------------------------------------------------------
# 2. External Oracle: `arch` Hansen SPA & MCS vs Wave 3C DM-HAC / 6-Block IM
# ---------------------------------------------------------------------------


def verify_stats_against_arch_spa_mcs(*, seed: int = 123) -> dict[str, Any]:
    """Cross-verify Wave 3C paired DM-HAC + 6-block IM against `arch` SPA & MCS."""
    w3c = _load_frozen_scratch_module(
        "wave3c_reliability_ortho_and_fp.py", "_v15_oracle_wave3c_rel"
    )
    rng = np.random.default_rng(seed)
    t_len = 360

    # Autocorrelated AR(1) common shock to exercise HAC & stationary block bootstrap properly
    eps = rng.normal(0.0, 0.015, size=t_len)
    common = np.zeros((t_len,), dtype=np.float64)
    for idx in range(1, t_len):
        common[idx] = 0.35 * common[idx - 1] + eps[idx]

    bench_loss = 0.25 + common + rng.normal(0.0, 0.01, size=t_len)
    strong_cand = bench_loss - 0.012 + rng.normal(0.0, 0.008, size=t_len)
    null_cand = bench_loss + rng.normal(0.0, 0.008, size=t_len)
    weak_cand = bench_loss + 0.015 + rng.normal(0.0, 0.008, size=t_len)

    # Frozen Wave 3C paired DM-HAC + 6-block Ibragimov-Muller tests
    dm_strong = w3c._paired_dm_hac_and_6block_im(strong_cand, bench_loss, n_blocks=6)
    dm_null = w3c._paired_dm_hac_and_6block_im(null_cand, bench_loss, n_blocks=6)

    # Independent `arch.bootstrap.SPA` (Hansen 2005) — lower loss is better!
    spa_with_strong = SPA(
        bench_loss,
        np.column_stack([strong_cand, null_cand, weak_cand]),
        block_size=10,
        reps=500,
        seed=seed,
    )
    spa_with_strong.compute()
    p_spa_strong = float(spa_with_strong.pvalues["consistent"])

    spa_null_only = SPA(
        bench_loss,
        np.column_stack([null_cand, weak_cand]),
        block_size=10,
        reps=500,
        seed=seed + 1,
    )
    spa_null_only.compute()
    p_spa_null = float(spa_null_only.pvalues["consistent"])

    # Independent `arch.bootstrap.MCS` (Hansen-Lunde-Nason 2011)
    # Column indices: 0=strong, 1=bench, 2=null, 3=weak
    loss_matrix = np.column_stack([strong_cand, bench_loss, null_cand, weak_cand])
    mcs = MCS(loss_matrix, size=0.05, reps=500, block_size=10, seed=seed + 2)
    mcs.compute()
    mcs_included = [int(i) for i in mcs.included]
    mcs_excluded = [int(i) for i in mcs.excluded]

    _require_condition(
        float(dm_strong["dm_t_stat"]) < -3.0 and float(dm_strong["im_t_stat"]) < -3.0,
        f"DM_STRONG_FAILED_TO_DETECT_EDGE: {dm_strong}",
    )
    _require_condition(
        abs(float(dm_null["dm_t_stat"])) < 2.5,
        f"DM_NULL_FALSE_POSITIVE: {dm_null}",
    )
    _require_condition(
        p_spa_strong < 0.01,
        f"ARCH_SPA_STRONG_NOT_SIGNIFICANT: p={p_spa_strong:.5f}",
    )
    _require_condition(
        p_spa_null > 0.10,
        f"ARCH_SPA_NULL_FALSE_REJECTION: p={p_spa_null:.5f}",
    )
    _require_condition(
        0 in mcs_included and 3 in mcs_excluded,
        f"ARCH_MCS_RANKING_MISMATCH: included={mcs_included}, excluded={mcs_excluded}",
    )

    return {
        "pass": True,
        "t_obs": t_len,
        "dm_strong_t": float(dm_strong["dm_t_stat"]),
        "im_strong_t": float(dm_strong["im_t_stat"]),
        "dm_null_t": float(dm_null["dm_t_stat"]),
        "arch_spa_p_with_strong": p_spa_strong,
        "arch_spa_p_null_only": p_spa_null,
        "arch_mcs_included_cols": mcs_included,
        "arch_mcs_excluded_cols": mcs_excluded,
    }


# ---------------------------------------------------------------------------
# 3. External Oracle: `clarabel` Rust IPM QP vs Frozen `O(N)` `OW2` KKT Solver
# ---------------------------------------------------------------------------


def _solve_ow2_qp_with_clarabel(
    *,
    h_diag: np.ndarray,
    r_base: np.ndarray,
    w_live: np.ndarray,
    c1: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    gross_cap: float,
    dollar_neutral: bool,
) -> tuple[np.ndarray, float, str]:
    """Formulate and solve the exact OW2 GP-Gatheral L1/L2 box-gross-net QP in Clarabel."""
    n = int(h_diag.shape[0])
    # Decision vector x = [w (n), t (n), g (n)] where t_i >= |w_i - w_live_i|, g_i >= |w_i|
    n_var = 3 * n

    p_diag = np.concatenate([h_diag, np.zeros((2 * n,), dtype=np.float64)])
    p_mat = sparse.diags(p_diag, format="csc")
    q_vec = np.concatenate([-r_base, c1, np.zeros((n,), dtype=np.float64)])

    rows_a: list[np.ndarray] = []
    cols_a: list[np.ndarray] = []
    vals_a: list[np.ndarray] = []
    b_parts: list[np.ndarray] = []
    cones: list[Any] = []
    row_cursor = 0

    def _add_rows(
        r_idx: np.ndarray, c_idx: np.ndarray, v_arr: np.ndarray, b_arr: np.ndarray
    ) -> None:
        nonlocal row_cursor
        rows_a.append(r_idx + row_cursor)
        cols_a.append(c_idx)
        vals_a.append(v_arr)
        b_parts.append(b_arr)
        row_cursor += int(b_arr.size)

    idx = np.arange(n, dtype=np.int64)

    # Equality cone: sum(w_i) == 0 (dollar_neutral)
    if dollar_neutral:
        _add_rows(
            np.zeros((n,), dtype=np.int64),
            idx,
            np.ones((n,), dtype=np.float64),
            np.zeros((1,), dtype=np.float64),
        )
        cones.append(clarabel.ZeroConeT(1))

    # Nonnegative cone inequalities (A x + s = b, s >= 0 <=> A x <= b):
    # 1) w_i - t_i <= w_live_i
    _add_rows(
        np.concatenate([idx, idx]),
        np.concatenate([idx, n + idx]),
        np.concatenate([np.ones(n), -np.ones(n)]),
        w_live.astype(np.float64),
    )
    # 2) -w_i - t_i <= -w_live_i
    _add_rows(
        np.concatenate([idx, idx]),
        np.concatenate([idx, n + idx]),
        np.concatenate([-np.ones(n), -np.ones(n)]),
        (-w_live).astype(np.float64),
    )
    # 3) w_i - g_i <= 0
    _add_rows(
        np.concatenate([idx, idx]),
        np.concatenate([idx, 2 * n + idx]),
        np.concatenate([np.ones(n), -np.ones(n)]),
        np.zeros((n,), dtype=np.float64),
    )
    # 4) -w_i - g_i <= 0
    _add_rows(
        np.concatenate([idx, idx]),
        np.concatenate([idx, 2 * n + idx]),
        np.concatenate([-np.ones(n), -np.ones(n)]),
        np.zeros((n,), dtype=np.float64),
    )
    # 5) sum(g_i) <= gross_cap
    _add_rows(
        np.zeros((n,), dtype=np.int64),
        2 * n + idx,
        np.ones((n,), dtype=np.float64),
        np.array([float(gross_cap)], dtype=np.float64),
    )
    # 6) w_i <= hi_i
    _add_rows(idx, idx, np.ones((n,), dtype=np.float64), hi.astype(np.float64))
    # 7) -w_i <= -lo_i
    _add_rows(idx, idx, -np.ones((n,), dtype=np.float64), (-lo).astype(np.float64))

    cones.append(clarabel.NonnegativeConeT(6 * n + 1))

    a_mat = sparse.csc_matrix(
        (np.concatenate(vals_a), (np.concatenate(rows_a), np.concatenate(cols_a))),
        shape=(row_cursor, n_var),
    )
    b_vec = np.concatenate(b_parts)

    cfg = clarabel.DefaultSettings()
    cfg.verbose = False
    cfg.tol_gap_abs = 1e-12
    cfg.tol_gap_rel = 1e-12
    cfg.tol_feas = 1e-12
    cfg.max_iter = 200

    solver = clarabel.DefaultSolver(p_mat, q_vec, a_mat, b_vec, cones, cfg)
    sol = solver.solve()
    w_sol = np.asarray(sol.x[:n], dtype=np.float64)
    return w_sol, float(sol.obj_val), str(sol.status)


def verify_ow2_kkt_against_clarabel(*, seed: int = 77) -> dict[str, Any]:
    """Cross-verify frozen Wave 4 `O(N)` OW2 KKT & legal projection against Clarabel IPM."""
    w4 = _load_frozen_scratch_module("wave4_counterfactual_rl_v15.py", "_v15_oracle_wave4_rl")
    rng = np.random.default_rng(seed)
    n = 16

    results: dict[str, Any] = {}
    for mode in ("dollar_neutral", "long_only"):
        nav_usd = 10_000_000.0
        px_usd = rng.uniform(25.0, 250.0, size=n)
        px_i64 = np.round(px_usd * float(w4.PRICE_TICK_SCALE)).astype(np.int64)
        w_init = (
            rng.uniform(-0.08, 0.08, size=n)
            if mode == "dollar_neutral"
            else rng.uniform(0.0, 0.09, size=n)
        )
        if mode == "dollar_neutral":
            w_init -= np.mean(w_init)
        qty_sh = (w_init * nav_usd) / px_usd
        qty_micro = np.round(qty_sh * float(w4.QTY_MICRO_SCALE)).astype(np.int64)
        adv_usd = rng.uniform(25_000_000.0, 90_000_000.0, size=n)
        adv_micro = np.round((adv_usd / px_usd) * float(w4.QTY_MICRO_SCALE)).astype(np.int64)
        sigma_daily = rng.uniform(0.012, 0.035, size=n)
        sigma_q32 = np.round(sigma_daily * float(w4.Q32_ONE)).astype(np.int64)

        asof_tradable = np.ones((n,), dtype=bool)
        if mode == "dollar_neutral":
            # Freeze one active leg to verify coupled (nu, mu) dual handling!
            asof_tradable[0] = False

        dv = w4.DecisionViewV15(
            day_int=18000,
            asset_ids=np.arange(1, n + 1, dtype=np.int64),
            prev_close_px_i64=px_i64,
            adv_usd_causal=adv_usd,
            adv_micro_causal=adv_micro,
            sigma_q32_causal=sigma_q32,
            asof_tradable=asof_tradable,
            active_pit_mask=np.ones((n,), dtype=bool),
            live_qty_micro=qty_micro,
            live_nav_femto=int(nav_usd * float(w4.FEMTO_SCALE)),
            peak_nav_femto=int(nav_usd * float(w4.FEMTO_SCALE)),
            margin_headroom=0.5,
            ow_perm_q32=rng.integers(-50_000, 50_000, size=n, dtype=np.int64),
            ow_trans_q32=rng.integers(-80_000, 80_000, size=n, dtype=np.int64),
            edge_half_spread_rel=rng.uniform(0.0002, 0.0008, size=n),
            stale_age_sessions=np.zeros((n,), dtype=np.int64),
        )
        spec = w4.Wave4ActionSpecV15(
            family="F1",
            portfolio_mode=mode,
            gross_leverage_cap=1.10 if mode == "dollar_neutral" else 0.85,
            max_abs_weight=0.14,
            max_adv_participation=0.05,
            ow_impact_mode=2,
            gp_risk_aversion_gamma=4.0,
            gp_cost_safety_margin=1.1,
            cost_mult=1.0,
        )
        alpha = rng.normal(0.0, 0.04, size=n).astype(np.float64)
        sigma = sigma_daily.astype(np.float64)

        # Solve via frozen MARS-TITAN O(N) OW2 KKT solver
        gp_res = w4.solve_ow2_repaired_gp_step(
            alpha=alpha, sigma=sigma, decision_view=dv, spec=spec
        )

        # Reconstruct exact QP coefficients matching `solve_ow2_repaired_gp_step`
        px_exact = dv.prev_close_px_i64.astype(np.float64) / float(w4.PRICE_TICK_SCALE)
        w_live = (
            (dv.live_qty_micro.astype(np.float64) / float(w4.QTY_MICRO_SCALE)) * px_exact / nav_usd
        )
        lam_p_eff, lam_t_eff = w4.compute_effective_ow2_lambdas_q32(spec)
        i_pre = w4.compute_ow2_pretrade_overhang_rel(
            dv.ow_perm_q32,
            dv.ow_trans_q32,
            gamma_q32=spec.ow_gamma_q32,
            open_px_i64=dv.prev_close_px_i64,
            adv_micro_i64=dv.adv_micro_causal,
            sigma_q32=dv.sigma_q32_causal,
            lam_p_q32=lam_p_eff,
            lam_t_q32=lam_t_eff,
        )
        lam_tot = float(lam_p_eff + lam_t_eff) / float(w4.Q32_ONE)
        sigma_phys = np.maximum(dv.sigma_q32_causal.astype(np.float64) / float(w4.Q32_ONE), 0.0)
        adv_usd_phys = np.maximum(
            (dv.adv_micro_causal.astype(np.float64) / float(w4.QTY_MICRO_SCALE)) * px_exact,
            1e-9,
        )
        d_eff = np.maximum(float(spec.gp_risk_aversion_gamma) * (sigma * sigma), 1e-8)
        lam_q = np.maximum(lam_tot * sigma_phys * (nav_usd / adv_usd_phys), 1e-10)
        h_diag = d_eff + 2.0 * lam_q
        c1 = np.maximum(
            float(spec.gp_cost_safety_margin) * dv.edge_half_spread_rel * float(spec.cost_mult),
            0.0,
        )
        r_base = alpha + 2.0 * lam_q * w_live - i_pre
        frozen = ~asof_tradable
        max_dw = float(spec.max_adv_participation) * (dv.adv_usd_causal / nav_usd)
        base_lo = (
            np.zeros((n,), dtype=np.float64)
            if mode == "long_only"
            else np.full((n,), -float(spec.max_abs_weight))
        )
        base_hi = np.full((n,), float(spec.max_abs_weight), dtype=np.float64)
        lo = np.where(frozen, w_live, np.maximum(base_lo, w_live - max_dw))
        hi = np.where(frozen, w_live, np.minimum(base_hi, w_live + max_dw))

        w_cl, obj_cl, st_cl = _solve_ow2_qp_with_clarabel(
            h_diag=h_diag,
            r_base=r_base,
            w_live=w_live,
            c1=c1,
            lo=lo,
            hi=hi,
            gross_cap=float(spec.gross_leverage_cap),
            dollar_neutral=(mode == "dollar_neutral"),
        )
        obj_kkt = float(
            0.5 * np.sum(h_diag * gp_res.weights * gp_res.weights)
            - np.sum(r_base * gp_res.weights)
            + np.sum(c1 * np.abs(gp_res.weights - w_live))
        )
        max_w_diff = float(np.max(np.abs(gp_res.weights - w_cl)))
        obj_diff = abs(obj_kkt - obj_cl)

        _require_condition(
            "Solved" in st_cl,
            f"CLARABEL_NOT_SOLVED ({mode}): status={st_cl}",
        )
        _require_condition(
            max_w_diff < 1e-6 and obj_diff < 1e-9,
            f"OW2_KKT_VS_CLARABEL_MISMATCH ({mode}): "
            f"max_w={max_w_diff:.3e}, obj_diff={obj_diff:.3e}",
        )

        # Also cross-check `project_weights_legal_exact` against Clarabel L2 projection
        w_raw = rng.normal(0.0, 0.15, size=n)
        w_proj_kkt = w4.project_weights_legal_exact(
            w_raw,
            w_live=w_live,
            frozen_mask=frozen,
            lo_bound=lo,
            hi_bound=hi,
            gross_cap=float(spec.gross_leverage_cap),
            portfolio_mode=mode,
        )
        w_proj_cl, _, st_proj = _solve_ow2_qp_with_clarabel(
            h_diag=np.ones((n,), dtype=np.float64),
            r_base=w_raw,
            w_live=w_live,
            c1=np.zeros((n,), dtype=np.float64),
            lo=lo,
            hi=hi,
            gross_cap=float(spec.gross_leverage_cap),
            dollar_neutral=(mode == "dollar_neutral"),
        )
        proj_diff = float(np.max(np.abs(w_proj_kkt - w_proj_cl)))
        _require_condition(
            "Solved" in st_proj and proj_diff < 1e-6,
            f"PROJ_VS_CLARABEL_MISMATCH ({mode}): status={st_proj}, diff={proj_diff:.3e}",
        )
        results[mode] = {
            "clarabel_status": st_cl,
            "kkt_vs_clarabel_max_abs_weight_err": max_w_diff,
            "kkt_vs_clarabel_obj_err": obj_diff,
            "solver_kkt_residual": float(gp_res.solver_kkt_residual),
            "legal_proj_vs_clarabel_max_abs_err": proj_diff,
        }

    return {"pass": True, "modes": results}


# ---------------------------------------------------------------------------
# 4. Formal Mathematical Proofs via `Z3` SMT Solver (Universal Quantification)
# ---------------------------------------------------------------------------


def _prove_z3_unsat(
    name: str,
    premises: list[z3.BoolRef],
    negated_conclusion: z3.BoolRef,
) -> dict[str, Any]:
    """Prove non-vacuously that `premises` are satisfiable AND `premises & negated` is unsat."""
    prem_solver = z3.Solver()
    if premises:
        prem_solver.add(*premises)
    prem_res = prem_solver.check()
    if prem_res != z3.sat:
        raise OracleParityError(f"Z3_VACUOUS_PREMISES[{name}]: premises_check={prem_res}")

    proof_solver = z3.Solver()
    if premises:
        proof_solver.add(*premises)
    proof_solver.add(negated_conclusion)
    res = proof_solver.check()
    if res != z3.unsat:
        model_str = str(proof_solver.model()) if res == z3.sat else "unknown"
        raise OracleParityError(
            f"Z3_PROOF_FAILED[{name}]: result={res}, counterexample={model_str}"
        )
    return {
        "theorem": name,
        "premises_sat": True,
        "status": "PROVEN_UNSAT_OF_NEGATION",
    }


def run_z3_formal_invariant_proofs() -> dict[str, Any]:
    """Run 4 non-vacuous formal Z3 SMT mathematical proofs over exact integer domains."""
    proofs: list[dict[str, Any]] = []

    # Theorem 1: Strict disjointness of Mode-A (<=18627 \ Reserve), Reserve (13149..14609), Mode-B
    d = z3.Int("d")
    is_reserve = z3.And(d >= RESERVE_START_DAY, d <= RESERVE_END_DAY)
    is_mode_a_discovery = z3.And(d <= MODE_A_MAX_DAY, z3.Not(is_reserve))
    is_mode_b = d >= MODE_B_START_DAY
    proofs.append(
        _prove_z3_unsat(
            "mode_a_reserve_mode_b_disjointness",
            [],
            z3.Or(
                z3.And(is_mode_a_discovery, is_reserve),
                z3.And(is_mode_a_discovery, is_mode_b),
                z3.And(is_reserve, is_mode_b),
                z3.And(is_mode_a_discovery, d > MODE_B_START_DAY - 1096),
            ),
        )
    )

    # Theorem 2: `.v15b` 64-byte alignment & strictly non-overlapping consecutive slabs
    toc_len, n1, n2 = z3.Ints("toc_len n1 n2")
    hdr_end = V15B_HEADER_BYTES + toc_len
    s1_off = ((hdr_end + V15B_ALIGNMENT_BYTES - 1) / V15B_ALIGNMENT_BYTES) * V15B_ALIGNMENT_BYTES
    e1 = s1_off + n1
    s2_off = ((e1 + V15B_ALIGNMENT_BYTES - 1) / V15B_ALIGNMENT_BYTES) * V15B_ALIGNMENT_BYTES
    e2 = s2_off + n2
    proofs.append(
        _prove_z3_unsat(
            "v15b_64b_alignment_and_slab_nonoverlap",
            [toc_len >= 0, n1 >= 0, n2 >= 0],
            z3.Or(
                s1_off % V15B_ALIGNMENT_BYTES != 0,
                s2_off % V15B_ALIGNMENT_BYTES != 0,
                s1_off < hdr_end,
                s1_off >= hdr_end + V15B_ALIGNMENT_BYTES,
                s2_off < e1,
                s2_off >= e1 + V15B_ALIGNMENT_BYTES,
                e2 < s2_off,
            ),
        )
    )

    # Theorem 3: Exact OW2 quadratic-impact integer telescoping (0-femto splitting residual)
    #            AND Gatheral E1 energy round-trip non-arbitrage (W1 + W2 >= 0)
    h0, alpha, q1, q2 = z3.Ints("h0 alpha q1 q2")
    h1 = h0 + alpha * q1
    h2 = h1 + alpha * q2
    h_direct = h0 + alpha * (q1 + q2)
    two_w1 = h1 * h1 - h0 * h0
    two_w2 = h2 * h2 - h1 * h1
    two_w_direct = h_direct * h_direct - h0 * h0
    f_scale, w1_f, w2_f, hz1, hz2 = z3.Ints("f_scale w1_f w2_f hz1 hz2")
    proofs.append(
        _prove_z3_unsat(
            "ow2_exact_integer_telescoping_and_e1_no_arbitrage",
            [
                alpha >= 0,
                f_scale > 0,
                2 * f_scale * w1_f >= f_scale * (hz1 * hz1),
                2 * f_scale * w2_f >= f_scale * (hz2 * hz2 - hz1 * hz1),
            ],
            z3.Or(
                (two_w1 + two_w2) != two_w_direct,
                (w1_f + w2_f) < 0,
            ),
        )
    )

    # Theorem 4: Lag-2 calendar + trading-session causality safety for `MaturedOriginQueue`
    o_d, m_d, c_d, o_s, m_s, c_s = z3.Ints("o_d m_d c_d o_s m_s c_s")
    proofs.append(
        _prove_z3_unsat(
            "lag2_maturity_causality_soundness",
            [m_d >= o_d + 2, m_s >= o_s + 2, m_d <= c_d, c_s >= m_s],
            z3.Or((c_d - o_d) < 2, (c_s - o_s) < 2),
        )
    )

    return {"pass": True, "theorems_proven": len(proofs), "proofs": proofs}


# ---------------------------------------------------------------------------
# 5. Stateful `Hypothesis` `RuleBasedStateMachine` Causality Fuzzers
# ---------------------------------------------------------------------------


def _build_matured_origin_queue_machine() -> type[RuleBasedStateMachine]:
    w3c = _load_frozen_scratch_module(
        "wave3c_reliability_ortho_and_fp.py", "_v15_oracle_wave3c_rel"
    )

    class MaturedOriginQueueStateMachine(RuleBasedStateMachine):
        """Stateful causality & seal fuzzer for frozen `MaturedOriginQueue`."""

        def __init__(self) -> None:
            super().__init__()
            self.queue = w3c.MaturedOriginQueue(
                min_maturity_lag_days=2,
                min_maturity_lag_sessions=2,
                gap_reset_days=30,
                max_allowed_day=MODE_A_MAX_DAY,
                forbid_reserve=True,
                enabled=True,
            )
            self.cur_day: int = 15000  # Post-reserve Mode-A discovery window (15000..18627)
            self.cur_session: int = 0
            self.last_enqueued_mat_day: int = 0
            self.popped_origins: list[tuple[int, int, int, int]] = []

        @rule(
            day_step=st.integers(min_value=1, max_value=7),
            lag_days=st.integers(min_value=2, max_value=6),
            lag_sessions=st.integers(min_value=2, max_value=4),
        )
        def step_enqueue_valid(self, day_step: int, lag_days: int, lag_sessions: int) -> None:
            next_day = self.cur_day + day_step
            if next_day > MODE_A_MAX_DAY - 10:
                return
            mat_day = max(next_day + lag_days, self.last_enqueued_mat_day)
            if mat_day > MODE_A_MAX_DAY:
                return
            self.cur_day = next_day
            self.cur_session += 1
            x0 = np.array([float(self.cur_session), 1.0], dtype=np.float64)
            res = self.queue.enqueue(
                origin_day=self.cur_day,
                mat_day=mat_day,
                origin_x0=x0,
                origin_reg=np.array([0.0], dtype=np.float64),
                matured_y=np.array([0.01], dtype=np.float64),
                origin_session_idx=self.cur_session,
                mat_session_idx=self.cur_session + lag_sessions,
            )
            # Mutate caller array after enqueue to verify deep-copy immutability!
            x0[0] = -999999.0
            if bool(res["enqueued"]):
                self.last_enqueued_mat_day = mat_day

        @rule(day_step=st.integers(min_value=1, max_value=5))
        def step_pop_matured(self, day_step: int) -> None:
            next_day = self.cur_day + day_step
            if next_day > MODE_A_MAX_DAY:
                return
            self.cur_day = next_day
            self.cur_session += 1
            popped = self.queue.pop_matured(self.cur_day, cur_session_idx=self.cur_session)
            for rec in popped:
                if rec.mat_day > self.cur_day:
                    raise OracleParityError(
                        f"UNMATURED_DAY_POPPED: mat={rec.mat_day} > cur={self.cur_day}"
                    )
                if (self.cur_session - rec.origin_session_idx) < 2:
                    raise OracleParityError(
                        f"UNMATURED_SESSION_POPPED: cur_s={self.cur_session}, "
                        f"orig_s={rec.origin_session_idx}"
                    )
                if float(rec.origin_x0[0]) == -999999.0:
                    raise OracleParityError("IMMUTABILITY_BREACH_ON_ENQUEUED_X0")
                self.popped_origins.append(
                    (rec.origin_day, rec.mat_day, self.cur_day, self.cur_session)
                )

        @rule(gap_days=st.integers(min_value=31, max_value=90))
        def step_gap_flush(self, gap_days: int) -> None:
            next_day = self.cur_day + gap_days
            if next_day > MODE_A_MAX_DAY:
                return
            self.cur_day = next_day
            self.cur_session += 1
            popped = self.queue.pop_matured(self.cur_day, cur_session_idx=self.cur_session)
            if popped or len(self.queue) != 0:
                raise OracleParityError("GAP_FLUSH_FAILED_TO_CLEAR_STALE_QUEUE")
            self.last_enqueued_mat_day = 0

        @rule(
            bad_day=st.sampled_from([RESERVE_START_DAY, 14000, RESERVE_END_DAY, MODE_B_START_DAY])
        )
        def step_adversarial_seal_attack(self, bad_day: int) -> None:
            rejected = False
            try:
                self.queue.pop_matured(bad_day, cur_session_idx=self.cur_session + 1)
            except w3c.SealViolationError:
                rejected = True
            if not rejected:
                raise OracleParityError(f"SEAL_ATTACK_NOT_REJECTED: day={bad_day}")

        @rule()
        def step_adversarial_lag1_attack(self) -> None:
            cand_day = self.cur_day + 1
            if cand_day + 1 > MODE_A_MAX_DAY:
                return
            rejected = False
            try:
                self.queue.enqueue(
                    origin_day=cand_day,
                    mat_day=cand_day + 1,
                    origin_x0=np.array([1.0], dtype=np.float64),
                    origin_reg=np.array([0.0], dtype=np.float64),
                    matured_y=np.array([0.0], dtype=np.float64),
                    origin_session_idx=self.cur_session + 1,
                    mat_session_idx=self.cur_session + 2,
                )
            except w3c.CausalityViolationError:
                rejected = True
            if not rejected:
                raise OracleParityError("LAG1_CAUSALITY_ATTACK_NOT_REJECTED")

        @invariant()
        def check_queue_accounting(self) -> None:
            if len(self.queue) < 0:
                raise OracleParityError("NEGATIVE_QUEUE_LEN")
            if self.queue.total_popped > self.queue.total_enqueued:
                raise OracleParityError("POPPED_EXCEEDS_ENQUEUED")

    return MaturedOriginQueueStateMachine


def _build_vol_clock_3f_machine() -> type[RuleBasedStateMachine]:
    w3f = _load_frozen_scratch_module("wave3f_vol_crps_eb_mtl_core.py", "_v15_oracle_wave3f_core")

    class CausalO2OVolClock3FStateMachine(RuleBasedStateMachine):
        """Stateful causality, bounds & 0-ULP Core/Tail isolation fuzzer (`CausalO2OVolClock3F`)."""

        def __init__(self) -> None:
            super().__init__()
            cfg = w3f.CausalO2OVolClockConfig3F(
                family="F1",
                active_fm8_codes=(17, 18),
                half_life_sessions=10.0,
                max_gap_days_reset=30,
                max_allowed_day=MODE_A_MAX_DAY,
                enabled=True,
            )
            self.clock_base = w3f.CausalO2OVolClock3F(cfg)
            self.clock_tail9x = w3f.CausalO2OVolClock3F(cfg)
            self.cur_day: int = 15000
            self.asset_ids = np.array([101, 102, 201, 202], dtype=np.int64)
            self.fm8_ids = np.array([17, 17, 17, 18], dtype=np.int64)
            self.is_core = np.array([True, True, False, True], dtype=bool)
            self.valid = np.array([True, True, True, True], dtype=bool)
            self.last_sigma_base: np.ndarray | None = None

        @rule(
            day_step=st.integers(min_value=1, max_value=6),
            mat_lag=st.integers(min_value=1, max_value=4),
            r_core=st.floats(
                min_value=-0.08, max_value=0.08, allow_nan=False, allow_infinity=False
            ),
            r_tail=st.floats(
                min_value=-0.08, max_value=0.08, allow_nan=False, allow_infinity=False
            ),
        )
        def step_enqueue_and_emit(
            self, day_step: int, mat_lag: int, r_core: float, r_tail: float
        ) -> None:
            next_day = self.cur_day + day_step
            mat_day = next_day + mat_lag
            if mat_day > MODE_A_MAX_DAY:
                return
            self.cur_day = next_day
            ret_base = np.array([r_core, -0.5 * r_core, r_tail, 0.7 * r_core], dtype=np.float64)
            # Perturb Tail (index 2) by 9x — Core assets MUST stay 0-ULP identical (`3F-K05`)!
            ret_tail9x = ret_base.copy()
            ret_tail9x[2] = 9.0 * r_tail

            self.clock_base.enqueue_matured(
                origin_day=self.cur_day,
                mat_day=mat_day,
                asset_ids=self.asset_ids,
                o2o_ret=ret_base,
                is_core_mask=self.is_core,
                valid_mask=self.valid,
                fm8_ids=self.fm8_ids,
            )
            self.clock_tail9x.enqueue_matured(
                origin_day=self.cur_day,
                mat_day=mat_day,
                asset_ids=self.asset_ids,
                o2o_ret=ret_tail9x,
                is_core_mask=self.is_core,
                valid_mask=self.valid,
                fm8_ids=self.fm8_ids,
            )

            sig_b, meta_b = self.clock_base.step_and_emit(
                cur_day=self.cur_day,
                asset_ids=self.asset_ids,
                is_core_mask=self.is_core,
                valid_mask=self.valid,
                fm8_ids=self.fm8_ids,
            )
            sig_t, _ = self.clock_tail9x.step_and_emit(
                cur_day=self.cur_day,
                asset_ids=self.asset_ids,
                is_core_mask=self.is_core,
                valid_mask=self.valid,
                fm8_ids=self.fm8_ids,
            )
            self.last_sigma_base = sig_b

            # Strict mat_day < cur_day consumption invariant (`3F-K03`)
            last_mat = self.clock_base._last_consumed_mat_day
            if last_mat is not None and last_mat >= self.cur_day:
                raise OracleParityError(
                    f"VOL_CLOCK_CONSUMED_UNMATURED: last_mat={last_mat} >= cur_day={self.cur_day}"
                )
            # Strict 0-ULP Core isolation under 9x Tail perturbation (`3F-K05`)
            core_b = sig_b[self.is_core].view(np.uint64)
            core_t = sig_t[self.is_core].view(np.uint64)
            if not bool(np.array_equal(core_b, core_t)):
                raise OracleParityError(
                    f"VOL_CLOCK_CORE_TAIL_ISOLATION_BROKEN: base={sig_b}, tail9x={sig_t}"
                )
            _ = meta_b

        @rule(gap_days=st.integers(min_value=31, max_value=80))
        def step_gap_reset(self, gap_days: int) -> None:
            next_day = self.cur_day + gap_days
            if next_day > MODE_A_MAX_DAY:
                return
            had_prev_day = self.clock_base._last_day is not None
            self.cur_day = next_day
            _, meta_b = self.clock_base.step_and_emit(
                cur_day=self.cur_day,
                asset_ids=self.asset_ids,
                is_core_mask=self.is_core,
                valid_mask=self.valid,
                fm8_ids=self.fm8_ids,
            )
            self.clock_tail9x.step_and_emit(
                cur_day=self.cur_day,
                asset_ids=self.asset_ids,
                is_core_mask=self.is_core,
                valid_mask=self.valid,
                fm8_ids=self.fm8_ids,
            )
            if had_prev_day and not bool(meta_b["segment_reset"]):
                raise OracleParityError("VOL_CLOCK_FAILED_GAP_SEGMENT_RESET")

        @rule(bad_day=st.sampled_from([RESERVE_START_DAY, RESERVE_END_DAY, MODE_B_START_DAY]))
        def step_seal_attack(self, bad_day: int) -> None:
            rejected = False
            try:
                self.clock_base.step_and_emit(
                    cur_day=bad_day,
                    asset_ids=self.asset_ids,
                    is_core_mask=self.is_core,
                    valid_mask=self.valid,
                    fm8_ids=self.fm8_ids,
                )
            except w3f.Wave3FSealError:
                rejected = True
            if not rejected:
                raise OracleParityError(f"VOL_CLOCK_SEAL_ATTACK_NOT_REJECTED: day={bad_day}")

        @invariant()
        def check_sigma_bounds(self) -> None:
            if self.last_sigma_base is None:
                return
            cfg = self.clock_base.config
            if not bool(np.all(np.isfinite(self.last_sigma_base))):
                raise OracleParityError("NON_FINITE_VOL_CLOCK_SIGMA")
            if bool(
                np.any(self.last_sigma_base < cfg.sigma_floor_abs - 1e-15)
                or np.any(self.last_sigma_base > cfg.sigma_cap + 1e-15)
            ):
                raise OracleParityError(f"VOL_CLOCK_SIGMA_OUT_OF_BOUNDS: {self.last_sigma_base}")

    return CausalO2OVolClock3FStateMachine


def run_stateful_hypothesis_fuzzers(
    *, max_examples: int = 25, stateful_step_count: int = 25
) -> dict[str, Any]:
    """Execute both stateful `Hypothesis` `RuleBasedStateMachine` causality fuzzers."""
    hyp_cfg = settings(
        max_examples=max(5, int(max_examples)),
        stateful_step_count=max(5, int(stateful_step_count)),
        deadline=None,
        derandomize=True,
        suppress_health_check=[HealthCheck.too_slow],
    )
    q_machine = _build_matured_origin_queue_machine()
    v_machine = _build_vol_clock_3f_machine()

    run_state_machine_as_test(q_machine, settings=hyp_cfg)
    run_state_machine_as_test(v_machine, settings=hyp_cfg)
    return {
        "pass": True,
        "machines_verified": [
            "MaturedOriginQueueStateMachine",
            "CausalO2OVolClock3FStateMachine",
        ],
        "max_examples": int(max_examples),
        "stateful_step_count": int(stateful_step_count),
    }


# ---------------------------------------------------------------------------
# 6. `pandera.polars` Mode-A Strict FP32/FP64 DataFrame Contract Check
# ---------------------------------------------------------------------------


def verify_pandera_polars_contract() -> dict[str, Any]:
    """Verify Polars DataFrame schema & Mode-A temporal seal enforcement via `pandera`."""
    schema = pa.DataFrameSchema(
        {
            "epoch_day": pa.Column(
                pl.Int64,
                checks=[
                    pa.Check.le(MODE_A_MAX_DAY),
                    pa.Check(
                        lambda data: data.lazyframe.select(
                            ~(
                                (pl.col(data.key) >= RESERVE_START_DAY)
                                & (pl.col(data.key) <= RESERVE_END_DAY)
                            )
                        )
                    ),
                ],
            ),
            "asset_id": pa.Column(pl.Int64, checks=pa.Check.gt(0)),
            "ret_o2o_fp32": pa.Column(pl.Float32, nullable=False),
            "adv_usd_fp64": pa.Column(pl.Float64, checks=pa.Check.gt(0.0)),
        },
        strict=True,
    )

    valid_df = pl.DataFrame(
        {
            "epoch_day": pl.Series([15000, 15001, 18627], dtype=pl.Int64),
            "asset_id": pl.Series([1, 2, 3], dtype=pl.Int64),
            "ret_o2o_fp32": pl.Series([0.01, -0.02, 0.005], dtype=pl.Float32),
            "adv_usd_fp64": pl.Series([1.5e7, 2.5e7, 5.0e7], dtype=pl.Float64),
        }
    )
    validated = schema.validate(valid_df)
    _require_condition(validated.height == 3, "PANDERA_VALID_DF_ROW_MISMATCH")

    # Confirm Reserve day fails closed under Pandera schema
    bad_df = pl.DataFrame(
        {
            "epoch_day": pl.Series([14000], dtype=pl.Int64),
            "asset_id": pl.Series([1], dtype=pl.Int64),
            "ret_o2o_fp32": pl.Series([0.01], dtype=pl.Float32),
            "adv_usd_fp64": pl.Series([1.5e7], dtype=pl.Float64),
        }
    )
    rejected = False
    try:
        schema.validate(bad_df)
    except pa.errors.SchemaError:
        rejected = True
    _require_condition(rejected, "PANDERA_RESERVE_SEAL_BREACH_NOT_REJECTED")
    return {"pass": True, "validated_rows": int(validated.height), "reserve_rejected": rejected}


# ---------------------------------------------------------------------------
# Unified CLI / Programmatic Runner
# ---------------------------------------------------------------------------


def run_all_external_oracles(
    *, max_examples: int = 20, stateful_step_count: int = 20
) -> dict[str, Any]:
    """Run the full external mathematical oracle, Z3 proof, and stateful fuzzer suite."""
    report = {
        "schema": "mars_titan_v15_external_math_oracles_and_z3_v1",
        "scoringrules_crps": verify_crps_against_scoringrules(),
        "arch_spa_mcs": verify_stats_against_arch_spa_mcs(),
        "clarabel_ow2_kkt": verify_ow2_kkt_against_clarabel(),
        "z3_formal_proofs": run_z3_formal_invariant_proofs(),
        "hypothesis_stateful": run_stateful_hypothesis_fuzzers(
            max_examples=max_examples, stateful_step_count=stateful_step_count
        ),
        "pandera_polars": verify_pandera_polars_contract(),
    }
    report["all_pass"] = all(bool(v.get("pass")) for k, v in report.items() if isinstance(v, dict))
    return report


def main() -> int:
    report = run_all_external_oracles()
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""Ultra-Deep Implicit Invariants, Granular Property Testing & External Reference Oracle Suite.

MARS-TITAN V15.5 + Waves 3M / 3N / 4D / 4E / 4F / 5B / 5C / 5D / 5E.
100% READ-ONLY on `/home/gonzalo/mars-titan`, 100% CPU-ONLY, STRICTLY MODE-A (`<= 18627`,
`0` Reserve `13149..14609`, `0` EVAL `18628..19722`, `0` Mode-B `>= 19723`).

5 Independent Verification Blocks:
  - Block 1: `Z3 SMT` formal symbolic invariants (zero blind spots + all built-in Z3 suites).
  - Block 2: `Hypothesis` ultra-deep property & stateful `RuleBasedStateMachine` testing.
  - Block 3: `Pandera` + `Polars` live Mode-A contracts (`US`/`CN`/`CRYPTO`/`DS1`/`FX`).
  - Block 4: External math oracles (`scoringrules`, `arch`, `statsmodels`, `clarabel`, `scipy`).
  - Block 5: AST + `ripgrep` structural invariants across all `14` promoted `V15.5` + `Wave 3M..5E`.
"""

from __future__ import annotations

import ast
import atexit
import json
import math
import pathlib
import re
import shutil
import subprocess
import tempfile
from typing import Any

import arch
import clarabel
import numpy as np
import pandera.polars as pa_pl
import polars as pl
import pytest
import scipy.sparse as sp
import scipy.stats as scipy_stats
import scoringrules
import statsmodels.api as sm
import torch
import z3
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule, run_state_machine_as_test

from mars_titan.ops import (
    wave5b_unified_4phase_5family_production_trainer as w5b,
)
from mars_titan.ops import (
    wave5c_gcp_credit_guard_and_fsdp2_sizer as w5c,
)
from mars_titan.ops import (
    wave5d_blackwell_baremetal_zerocopy_and_profiler as w5d,
)
from mars_titan.v15.data_pipeline import (
    symmetric_ohlcv_3channel_and_inv85 as sym85,
)
from mars_titan.v15.data_pipeline import (
    v15_decoupled_3channel_intraday10tf_adapter as i10tf,
)
from mars_titan.v15.data_pipeline import (
    wave3f_ds1_ds2_v15_5_data_rescue as w3fd,
)
from mars_titan.v15.data_pipeline import (
    wave3f_tier_a_signal_stack as w3fa,
)
from mars_titan.v15.data_pipeline import (
    wave5e_ds1_ds2_purifier_and_v15b_builder as w5e,
)
from mars_titan.v15.data_pipeline import (
    zero_noise_purifier as znp,
)
from mars_titan.v15.families import (
    wave3j_pretrain_jepa_v2_5families as w3j,
)
from mars_titan.v15.families import (
    wave3m_logsig_engram_prior_jepa_5families as w3m,
)
from mars_titan.v15.families import (
    wave3n_frontier_calibration_cautious_oplora_5families as w3n,
)
from mars_titan.v15.rl_worlds import (
    wave4_counterfactual_rl_v15 as w4,
)
from mars_titan.v15.rl_worlds import (
    wave4c_native_cpp20_bridge as w4c,
)
from mars_titan.v15.rl_worlds import (
    wave4d_adaptive_deadzone_and_5family_rl_tuning as w4d,
)
from mars_titan.v15.rl_worlds import (
    wave4e_neural_cvar_calql_5family_rl as w4e,
)
from mars_titan.v15.rl_worlds import (
    wave4f_multiagent_institutional_rl_arena_5families as w4f,
)

REPO_ROOT = pathlib.Path("/home/gonzalo/mars-titan")
SEALED_ROOT = pathlib.Path("/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed")

MIN_MODE_A_DAY = -16_071  # 1926-01-01
RESERVE_START_DAY = 13_149  # 2006-01-01
RESERVE_END_DAY = 14_609  # 2009-12-31
DS2_TRAIN_START_DAY = 14_610  # 2010-01-01
DS2_TRAIN_END_DAY = 17_149  # 2016-12-14
DS2_CAL_START_DAY = 17_150  # 2016-12-15
DS2_CAL_END_DAY = 17_531  # 2017-12-31
DS2_DEV_START_DAY = 17_532  # 2018-01-01
DS2_DEV_END_DAY = 18_627  # 2020-12-31
EVAL_START_DAY = 18_628  # 2021-01-01
EVAL_END_DAY = 19_722  # 2023-12-31
MODE_B_START_DAY = 19_723  # 2024-01-01

PROMOTED_14_FILES: tuple[str, ...] = (
    "src/mars_titan/v15/data_pipeline/wave3f_ds1_ds2_v15_5_data_rescue.py",
    "src/mars_titan/v15/data_pipeline/wave3f_tier_a_signal_stack.py",
    "src/mars_titan/v15/data_pipeline/wave5e_ds1_ds2_purifier_and_v15b_builder.py",
    "src/mars_titan/v15/data_pipeline/v15_decoupled_3channel_intraday10tf_adapter.py",
    "src/mars_titan/v15/data_pipeline/intraday_1m_rescue.py",
    "src/mars_titan/v15/data_pipeline/full_dataset_streaming_auditor.py",
    "src/mars_titan/v15/families/wave3m_logsig_engram_prior_jepa_5families.py",
    "src/mars_titan/v15/families/wave3n_frontier_calibration_cautious_oplora_5families.py",
    "src/mars_titan/v15/rl_worlds/wave4d_adaptive_deadzone_and_5family_rl_tuning.py",
    "src/mars_titan/v15/rl_worlds/wave4e_neural_cvar_calql_5family_rl.py",
    "src/mars_titan/v15/rl_worlds/wave4f_multiagent_institutional_rl_arena_5families.py",
    "src/mars_titan/ops/wave5b_unified_4phase_5family_production_trainer.py",
    "src/mars_titan/ops/wave5c_gcp_credit_guard_and_fsdp2_sizer.py",
    "src/mars_titan/ops/wave5d_blackwell_baremetal_zerocopy_and_profiler.py",
)


def _z3_prove(premises: list[Any], goal: Any) -> dict[str, bool]:
    s_sat = z3.Solver()
    s_sat.add(*premises)
    prem_sat = s_sat.check() == z3.sat
    s_neg = z3.Solver()
    s_neg.add(*premises, z3.Not(goal))
    neg_unsat = s_neg.check() == z3.unsat
    return {"premises_sat": prem_sat, "neg_unsat": neg_unsat, "proved": prem_sat and neg_unsat}


def _solve_clarabel_l1_l2_box_qp(
    r_base: np.ndarray,
    h_diag: np.ndarray,
    w_prev: np.ndarray,
    c1: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    frozen: np.ndarray,
    *,
    eff_cap: float,
    is_dn: bool,
) -> np.ndarray:
    """Independent convex QP reference via Clarabel on exact L1+L2+Box+Gross+DN epigraph.

    Decision vector x = [w (n), d (n), a (n)] in R^(3n):
      min  0.5 * sum_i h_i w_i^2 - sum_i r_i w_i + sum_i c1_i d_i
      s.t. w_i == w_prev_i                      for i in frozen
           sum_i w_i == 0                       if is_dn
           w_i - d_i <= w_prev_i, -w_i - d_i <= -w_prev_i  (d_i >= |w_i - w_prev_i|)
           w_i - a_i <= 0,        -w_i - a_i <= 0          (a_i >= |w_i|)
           sum_i a_i <= eff_cap
           lo_i <= w_i <= hi_i                  for i not in frozen
    """
    n = int(r_base.shape[0])
    n_var = 3 * n

    p_rows = np.arange(n, dtype=np.int64)
    p_csc = sp.csc_matrix((h_diag.astype(np.float64), (p_rows, p_rows)), shape=(n_var, n_var))
    q_vec = np.concatenate(
        [-r_base.astype(np.float64), c1.astype(np.float64), np.zeros(n, dtype=np.float64)]
    )

    eq_rows: list[tuple[list[int], list[float], float]] = []
    for i in range(n):
        if bool(frozen[i]):
            eq_rows.append(([i], [1.0], float(w_prev[i])))
    if is_dn:
        eq_rows.append((list(range(n)), [1.0] * n, 0.0))

    ineq_rows: list[tuple[list[int], list[float], float]] = []
    for i in range(n):
        # w_i - d_i <= w_prev_i
        ineq_rows.append(([i, n + i], [1.0, -1.0], float(w_prev[i])))
        # -w_i - d_i <= -w_prev_i
        ineq_rows.append(([i, n + i], [-1.0, -1.0], float(-w_prev[i])))
        # w_i - a_i <= 0
        ineq_rows.append(([i, 2 * n + i], [1.0, -1.0], 0.0))
        # -w_i - a_i <= 0
        ineq_rows.append(([i, 2 * n + i], [-1.0, -1.0], 0.0))
        if not bool(frozen[i]):
            ineq_rows.append(([i], [1.0], float(hi[i])))
            ineq_rows.append(([i], [-1.0], float(-lo[i])))
    # sum_i a_i <= eff_cap
    ineq_rows.append((list(range(2 * n, 3 * n)), [1.0] * n, float(eff_cap)))

    all_rows = eq_rows + ineq_rows
    r_idx: list[int] = []
    c_idx: list[int] = []
    vals: list[float] = []
    b_list: list[float] = []
    for row_i, (cols, vs, rhs) in enumerate(all_rows):
        for c, v in zip(cols, vs, strict=True):
            r_idx.append(row_i)
            c_idx.append(c)
            vals.append(v)
        b_list.append(rhs)

    a_csc = sp.csc_matrix((vals, (r_idx, c_idx)), shape=(len(all_rows), n_var))
    b_vec = np.asarray(b_list, dtype=np.float64)

    cones: list[Any] = []
    if eq_rows:
        cones.append(clarabel.ZeroConeT(len(eq_rows)))
    cones.append(clarabel.NonnegativeConeT(len(ineq_rows)))

    cfg = clarabel.DefaultSettings()
    cfg.verbose = False
    cfg.tol_gap_abs = 1e-12
    cfg.tol_gap_rel = 1e-12
    cfg.tol_feas = 1e-12
    solver = clarabel.DefaultSolver(p_csc, q_vec, a_csc, b_vec, cones, cfg)
    sol = solver.solve()
    assert str(sol.status) in ("Solved", "AlmostSolved"), f"Clarabel failed: {sol.status}"
    return np.asarray(sol.x[:n], dtype=np.float64)


# ===========================================================================
# BLOCK 1 — Z3 SMT Formal Symbolic Invariants (Zero Blind Spots)
# ===========================================================================


def test_block1_z3_mode_a_calendar_disjointness_and_reserve_bridge_unsat() -> None:
    """Prove 7-era calendar disjointness, Reserve-bridge UNSAT, & all 9 promoted Z3 suites."""
    d = z3.Int("d")
    eras = {
        "DS1": z3.And(d >= MIN_MODE_A_DAY, d <= RESERVE_START_DAY - 1),
        "RESERVE": z3.And(d >= RESERVE_START_DAY, d <= RESERVE_END_DAY),
        "DS2_TRAIN": z3.And(d >= DS2_TRAIN_START_DAY, d <= DS2_TRAIN_END_DAY),
        "DS2_CAL": z3.And(d >= DS2_CAL_START_DAY, d <= DS2_CAL_END_DAY),
        "DS2_DEV": z3.And(d >= DS2_DEV_START_DAY, d <= DS2_DEV_END_DAY),
        "EVAL": z3.And(d >= EVAL_START_DAY, d <= EVAL_END_DAY),
        "MODE_B": d >= MODE_B_START_DAY,
    }
    names = list(eras.keys())
    # 1a. Every era is individually non-empty
    for name, pred in eras.items():
        s = z3.Solver()
        s.add(pred)
        assert s.check() == z3.sat, f"Empty era: {name}"
    # 1b. All C(7, 2) = 21 pairs are strictly disjoint (UNSAT intersection)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            s = z3.Solver()
            s.add(eras[names[i]], eras[names[j]])
            assert s.check() == z3.unsat, f"Overlap between {names[i]} and {names[j]}"
    # 1c. Exact gap-free partition of [MIN_MODE_A_DAY, +inf)
    r_part = _z3_prove([d >= MIN_MODE_A_DAY], z3.Or(*eras.values()))
    assert r_part["proved"] is True

    # 1d. UNSAT proof of cross-array Reserve bridging (origin <= 13148 & mat >= 14610)
    origin, mat, res_day = z3.Ints("origin mat res_day")
    bridge_detected = z3.And(
        z3.If(origin < mat, origin, mat) < RESERVE_START_DAY,
        z3.If(origin > mat, origin, mat) > RESERVE_END_DAY,
    )
    r_bridge = _z3_prove(
        [
            origin >= MIN_MODE_A_DAY,
            origin <= RESERVE_START_DAY - 1,
            mat >= DS2_TRAIN_START_DAY,
            mat <= DS2_DEV_END_DAY,
            res_day >= RESERVE_START_DAY,
            res_day <= RESERVE_END_DAY,
        ],
        z3.And(bridge_detected, origin < res_day, res_day < mat),
    )
    assert r_bridge["proved"] is True

    # 1e. Live verification of ALL 9 promoted built-in Z3 formal proof suites
    z3_suites = {
        "wave5e": w5e.run_z3_wave5e_formal_proofs(),
        "wave3m": w3m.run_z3_wave3m_formal_proofs(),
        "wave3n": w3n.run_z3_wave3n_formal_proofs(),
        "wave4d": w4d.verify_wave4d_z3_theorems(),
        "wave4e": w4e.verify_wave4e_z3_theorems(),
        "wave4f": w4f.verify_wave4f_z3_theorems(),
        "wave5b": w5b.verify_wave5b_z3_theorems(),
        "wave5c": w5c.verify_wave5c_z3_theorems(),
        "wave5d": w5d.verify_wave5d_z3_theorems(),
    }
    total_theorems = 0
    for mod_lbl, res_map in z3_suites.items():
        assert len(res_map) >= 4, f"{mod_lbl} returned too few theorems"
        for tname, info in res_map.items():
            total_theorems += 1
            if isinstance(info, dict):
                passed = info.get(
                    "proved",
                    info.get("passed", info.get("valid", info.get("negation_unsat", False))),
                )
                assert passed is True, f"{mod_lbl}.{tname} failed: {info}"
                for sat_key in ("premises_sat", "witness_sat"):
                    if sat_key in info:
                        assert info[sat_key] is True, f"{mod_lbl}.{tname} vacuous ({sat_key})!"
            else:
                assert bool(info) is True, f"{mod_lbl}.{tname} failed: {info}"
    assert total_theorems >= 50


def test_block1_z3_wave5c_91eur_credit_guard_overrun_unsat() -> None:
    """Prove Wave 5C <= 91 EUR credit guard hard-stop makes budget overrun UNSAT + live check."""
    budget_eur, margin, hourly_usd, fx_usd_to_eur = z3.Reals(
        "budget_eur margin hourly_usd fx_usd_to_eur"
    )
    hard_stop_sec, elapsed_sec = z3.Ints("hard_stop_sec elapsed_sec")
    hourly_eur = hourly_usd * fx_usd_to_eur
    spend_cap_eur = budget_eur * (1 - margin)
    actual_spend_eur = (z3.ToReal(elapsed_sec) / z3.RealVal(3600)) * hourly_eur

    # Integer floor contract: hard_stop_sec <= floor(3600 * spend_cap_eur / hourly_eur)
    premises = [
        budget_eur > 0,
        budget_eur <= z3.RealVal(91),
        margin >= z3.RealVal("0.05"),
        margin < z3.RealVal("0.90"),
        hourly_usd > 0,
        fx_usd_to_eur > 0,
        hard_stop_sec >= 0,
        z3.ToReal(hard_stop_sec) * hourly_eur <= z3.RealVal(3600) * spend_cap_eur,
        elapsed_sec >= 0,
        elapsed_sec <= hard_stop_sec,
    ]
    goal = z3.And(actual_spend_eur <= spend_cap_eur, actual_spend_eur < z3.RealVal(91))
    proof = _z3_prove(premises, goal)
    assert proof["proved"] is True

    # Cross-check live GCPCreditGuard5C envelopes across Spot & On-Demand G4 SKUs
    for machine, prov_model in (
        ("g4-standard-48", "SPOT"),
        ("g4-standard-96", "SPOT"),
        ("g4-standard-48", "STANDARD"),
        ("g4-standard-96", "STANDARD"),
    ):
        guard = w5c.GCPCreditGuard5C(
            w5c.GCPCreditGuardConfig5C(
                budget_eur=91.0,
                safety_margin=0.15,
                machine_type=machine,
                provisioning_model=prov_model,
            )
        )
        env = guard.compute_budget_envelope()
        max_spend_at_hard_stop = float(env.fixed_total_eur) + (
            float(env.max_run_duration_sec) / 3600.0
        ) * float(env.hourly_total_eur)
        assert env.spend_cap_eur <= 91.0 * (1.0 - 0.15) + 1e-9
        assert max_spend_at_hard_stop <= env.spend_cap_eur + 1e-6
        assert float(env.worst_case_total_spend_eur) <= env.spend_cap_eur + 1e-6
        assert float(env.worst_case_total_spend_eur) < 91.0


def test_block1_z3_wave4f_halted_asset_split_gross_cap_feasibility_and_continuity() -> None:
    """Prove Wave 4F halted split gross-cap feasibility + exact Lipschitz zero-discontinuity."""
    # Symbolic 4-asset portfolio: asset 0 halted/frozen at w0_prev; assets 1,2,3 active & tradable
    w0_prev, g_max, eps = z3.Reals("w0_prev g_max eps")
    u1, u2, u3 = z3.Reals("u1 u2 u3")  # desired unconstrained active targets (sum = -w0_prev)

    def _abs_r(x: Any) -> Any:
        return z3.If(x >= 0, x, -x)

    g_h = _abs_r(w0_prev)
    g_rem = g_max - g_h
    g_rem_eps = (g_max + eps) - g_h

    # Proportional radial shrinkage onto active gross cap when desired active gross exceeds g_rem:
    # For DN active split: if sum|u| > g_rem, active weights scale strictly by s = g_rem / sum|u|
    # (when w0_prev == 0) or affine shift preserving sum(w_A) = -w0_prev & gross <= g_max!
    # Theorem A (Exact Feasibility under Slater condition |w0_prev| <= g_max / 2, box [-B, B]):
    # Constructive witness w1 = -w0_prev, w2 = 0, w3 = 0 satisfies:
    #   (1) w0 == w0_prev (0 trade on halted asset),
    #   (2) w0 + w1 + w2 + w3 == 0 (exact dollar neutrality),
    #   (3) |w0| + |w1| + |w2| + |w3| == 2*|w0_prev| <= g_max (gross cap satisfied!).
    box_b = z3.Real("box_b")
    w1_f, w2_f, w3_f = -w0_prev, z3.RealVal(0), z3.RealVal(0)
    r_feas = _z3_prove(
        [g_max >= 0, box_b >= 0, _abs_r(w0_prev) <= box_b, 2 * _abs_r(w0_prev) <= g_max],
        z3.And(
            w0_prev + w1_f + w2_f + w3_f == 0,
            _abs_r(w0_prev) + _abs_r(w1_f) + _abs_r(w2_f) + _abs_r(w3_f) <= g_max,
            w1_f >= -box_b,
            w1_f <= box_b,
        ),
    )
    assert r_feas["proved"] is True

    # Theorem B (Exact Zero-Discontinuity / 1-Lipschitz Sensitivity of Radial Active Projection):
    # Given active desired gross G_u = |u1| + |u2| + |u3| > 0, s(G) = min(1, G_rem / G_u).
    # For any perturbation eps > 0 with g_rem >= 0, |w_i(g_max + eps) - w_i(g_max)| <= eps!
    g_u = _abs_r(u1) + _abs_r(u2) + _abs_r(u3)
    s0 = z3.If(g_u <= g_rem, z3.RealVal(1), g_rem / g_u)
    s1 = z3.If(g_u <= g_rem_eps, z3.RealVal(1), g_rem_eps / g_u)
    r_cont = _z3_prove(
        [g_h >= 0, g_rem >= 0, eps > 0, g_u > 0],
        z3.And(
            _abs_r(s1 * u1 - s0 * u1) <= eps,
            _abs_r(s1 * u2 - s0 * u2) <= eps,
            _abs_r(s1 * u3 - s0 * u3) <= eps,
            _abs_r(s1 * u1 - s0 * u1) + _abs_r(s1 * u2 - s0 * u2) + _abs_r(s1 * u3 - s0 * u3)
            <= eps,
        ),
    )
    assert r_cont["proved"] is True


def test_block1_z3_wave3n_regime_weighted_crc_ess_non_collapse() -> None:
    """Z3 proof & fixed-invariant regression on Wave 3N RegimeWeightedCRC3N unspoofable ESS.

    First-principles Z3 theorem (`#1839` closure of `[CARBON/NEON-IMP-P1-01]`):
      - Theorem 1A (Historical Motivation): Naive Kish ESS = (sum w_i)^2 / sum(w_i^2) is
        scale-invariant (degree 0 in w), so `kish_ess >= 100 AND w_inf >= alpha` is SAT.
      - Theorem 1B (Exact Unspoofable `#1839` Formula UNSAT Proof): With non-sentinel conformal
        `ess = min(kish_ess, w_sum) * (w_sum / (w_sum + 1))` and `w_inf = 1 / (w_sum + 1)`,
        for EVERY threshold `T > 0` (`1, 5, 20, 100`), `ess >= T` strictly implies BOTH
        `w_sum > T`, `kish_ess > T`, AND `w_inf < 1 / (T + 1)` (`negation == UNSAT`!).
    """
    s1, s2, alpha = z3.Reals("s1 s2 alpha")

    # Theorem 1A: Naive Kish-ESS alone allowed w_inf >= alpha (historical motivation)
    s_cex = z3.Solver()
    s_cex.add(
        s1 > 0,
        s2 > 0,
        s2 <= s1,
        s1 * s1 >= z3.RealVal(100) * s2,  # Naive Kish ESS >= 100
        alpha == z3.RealVal("0.10"),
        z3.RealVal(1) >= alpha * (s1 + z3.RealVal(1)),  # w_inf >= alpha (collapse!)
    )
    assert s_cex.check() == z3.sat

    # Theorem 1B: Exact `#1839` non-sentinel conformal ESS is UNSPOOFABLE over Reals for all T > 0!
    kish_expr = (s1 * s1) / s2
    min_kw = z3.If(kish_expr <= s1, kish_expr, s1)
    ess_1839 = min_kw * (s1 / (s1 + z3.RealVal(1)))
    w_inf_expr = z3.RealVal(1) / (s1 + z3.RealVal(1))
    for thresh in (1, 5, 20, 100):
        r_unspoof = _z3_prove(
            [s1 >= 0, s2 > 0, s2 <= s1, ess_1839 >= z3.RealVal(thresh)],
            z3.And(
                s1 > z3.RealVal(thresh),
                kish_expr > z3.RealVal(thresh),
                w_inf_expr < z3.Q(1, thresh + 1),
            ),
        )
        assert r_unspoof["proved"] is True, f"Unspoofable ESS proof failed at T={thresh}"

    # Corollary: At T=100, ess >= 100 guarantees w_inf < 0.01 <= alpha for alpha in [0.01, 0.50]
    r_alpha = _z3_prove(
        [
            s1 >= 0,
            s2 > 0,
            s2 <= s1,
            ess_1839 >= z3.RealVal(100),
            alpha >= z3.RealVal("0.01"),
            alpha <= z3.RealVal("0.50"),
        ],
        w_inf_expr < alpha,
    )
    assert r_alpha["proved"] is True

    # Live fixed-invariant regression #1 (Neon #1825 dist_sq=10 OOD counterexample):
    # M=200 shifted by dist_sq=10 (w_sum ~ 1.348, w_inf ~ 0.426) -> unspoofable ESS drops to ~0.774!
    crc = w3n.RegimeWeightedCRC3N(alpha=0.10, bandwidth=1.0, enabled=True)
    m_cex = 200
    res_cex = torch.full((m_cex,), 0.10, dtype=torch.float64)
    res_cex[-1] = 99.0  # Single outlier; 99.5% of residuals are 0.10
    h_reg_cex = torch.zeros((m_cex, 4), dtype=torch.float64)
    h_days_cex = torch.arange(17_200, 17_200 + m_cex, dtype=torch.int64)
    c_reg_cex = torch.full((4,), math.sqrt(2.5), dtype=torch.float64)  # dist_sq = 4 * 2.5 = 10.0
    diag_neon = crc(
        res_cex, h_reg_cex, h_days_cex, c_reg_cex, cur_day=17_500, return_diagnostics=True
    )
    assert isinstance(diag_neon, dict)
    assert (
        float(diag_neon["effective_sample_size"].item()) < 1.0
    )  # Cured from spoofed 200.0 (~0.774)!
    assert float(diag_neon["w_inf"].item()) > 0.40  # Accurately reports ~0.426 sentinel domination!
    assert float(diag_neon["w_sum"].item()) < 1.40
    assert float(diag_neon["q_hat"].item()) == 99.0  # Conservative fallback to r_max on OOD!

    # Live fixed-invariant regression #2 (Carbon extreme OOD cur_regime=[3,3,3,3], bw=0.5):
    crc_ood = w3n.RegimeWeightedCRC3N(alpha=0.10, bandwidth=0.5, enabled=True)
    diag_ood = crc_ood(
        res_cex,
        h_reg_cex,
        h_days_cex,
        torch.full((4,), 3.0, dtype=torch.float64),
        cur_day=17_500,
        return_diagnostics=True,
    )
    assert isinstance(diag_ood, dict)
    assert float(diag_ood["effective_sample_size"].item()) < 1e-6
    assert float(diag_ood["w_inf"].item()) > 0.999999

    # Live non-collapse check when w_sum = 140 >= 100 (same-regime matured points):
    m = 140
    res = torch.linspace(0.01, 1.40, m, dtype=torch.float64)
    h_reg = torch.full((m, 4), 0.5, dtype=torch.float64)
    h_days = torch.arange(17_200, 17_200 + m, dtype=torch.int64)
    c_reg = torch.full((4,), 0.5, dtype=torch.float64)
    diag_ok = crc(res, h_reg, h_days, c_reg, cur_day=17_500, return_diagnostics=True)
    assert isinstance(diag_ok, dict)
    assert float(diag_ok["effective_sample_size"].item()) >= 100.0
    assert float(diag_ok["w_inf"].item()) < 0.01
    q_hat_v = float(diag_ok["q_hat"].item())
    assert math.isfinite(q_hat_v)
    assert 1.20 <= q_hat_v <= 1.30  # Exact 90th quantile (~1.27), NOT collapsed to 1.40!


def test_block1_z3_and_hypothesis_segmented_mode_a_1926_to_2020_wave5d_seals() -> None:
    """Z3 proof & Hypothesis live regression on #1857 Wave 5D segmented 1926->2020 Mode-A seals.

    Proves mathematically & empirically that segmented Pre+Post-Reserve slabs spanning
    `[-16071 (1926-01-01), 0 (1970-01-01), +13148 (2005-12-31)] | [+14610 (2010-01-01)..18627]`
    guarantee `0` Reserve days and `0` cross-Reserve window or maturity bridging!
    """
    # Part 1: Z3 formal proof over arbitrary 6-session segmented timeline with mat_days
    n_s = 6
    d = [z3.Int(f"d_{i}") for i in range(n_s)]
    m = [z3.Int(f"m_{i}") for i in range(n_s)]
    seg = [z3.Bool(f"seg_{i}") for i in range(n_s)]

    def _mode_a_ok(day_v: Any) -> Any:
        return z3.And(
            day_v >= MIN_MODE_A_DAY,
            day_v <= DS2_DEV_END_DAY,
            z3.Or(day_v <= RESERVE_START_DAY - 1, day_v >= RESERVE_END_DAY + 1),
        )

    axioms: list[Any] = [
        d[0] == MIN_MODE_A_DAY,  # 1926-01-01 negative epoch anchor
        d[1] == 0,  # 1970-01-01 zero epoch anchor
        d[2] <= RESERVE_START_DAY - 1,  # Pre-Reserve segment
        d[3] >= RESERVE_END_DAY + 1,  # Post-Reserve segment
    ]
    for i in range(n_s):
        axioms.append(_mode_a_ok(d[i]))
        axioms.append(_mode_a_ok(m[i]))
        axioms.append(m[i] >= d[i])
        # Zero per-session Reserve-crossing maturity
        axioms.append(z3.Not(z3.And(d[i] < RESERVE_START_DAY, m[i] >= RESERVE_START_DAY)))
        if i > 0:
            axioms.append(d[i - 1] <= d[i])
            # Every transition across Reserve MUST be flagged with is_segment_start[i] == True
            axioms.append(
                z3.Implies(
                    z3.And(d[i - 1] < RESERVE_START_DAY, d[i] > RESERVE_END_DAY),
                    seg[i],
                )
            )

    # Theorem: Every contiguous within-segment pair (a, b) with no seg_j in (a..b] stays strictly
    # on one side of Reserve for BOTH origin days d_t AND maturity days m_t!
    pair_goals: list[Any] = []
    for a in range(n_s):
        for b in range(a, n_s):
            no_jump = z3.And(*[z3.Not(seg[j]) for j in range(a + 1, b + 1)]) if b > a else True
            same_pre = z3.And(
                *[
                    z3.And(d[t] < RESERVE_START_DAY, m[t] < RESERVE_START_DAY)
                    for t in range(a, b + 1)
                ]
            )
            same_post = z3.And(
                *[z3.And(d[t] > RESERVE_END_DAY, m[t] > RESERVE_END_DAY) for t in range(a, b + 1)]
            )
            pair_goals.append(z3.Implies(no_jump, z3.Or(same_pre, same_post)))

    r_seg = _z3_prove(axioms, z3.And(*pair_goals))
    assert r_seg["proved"] is True, f"Segmented 1926->2020 Z3 proof failed: {r_seg}"

    # Part 2: Hypothesis property test against live Wave 5D validator + Active-CSR .v15b roundtrip
    @settings(max_examples=12, deadline=None, derandomize=True, database=None)
    @given(
        pre_mid=st.integers(min_value=-15_000, max_value=-1),
        pre_end=st.integers(min_value=1, max_value=RESERVE_START_DAY - 3),
        post_start=st.integers(min_value=DS2_TRAIN_START_DAY, max_value=DS2_TRAIN_END_DAY - 10),
        post_end=st.integers(min_value=DS2_DEV_START_DAY, max_value=DS2_DEV_END_DAY - 2),
        res_day=st.integers(min_value=RESERVE_START_DAY, max_value=RESERVE_END_DAY),
    )
    def _prop_wave5d_segmented_1926_2020(
        pre_mid: int, pre_end: int, post_start: int, post_end: int, res_day: int
    ) -> None:
        days = np.array([MIN_MODE_A_DAY, pre_mid, 0, pre_end, post_start, post_end], dtype=np.int64)
        mat = np.array(
            [MIN_MODE_A_DAY + 2, pre_mid + 2, 2, pre_end + 2, post_start + 2, post_end + 2],
            dtype=np.int64,
        )
        seg_b = np.array([True, False, False, False, True, False], dtype=np.bool_)
        seg_u8 = seg_b.astype(np.uint8)

        # 1. Valid segmented 1926->2020 passes for both bool & {0,1} uint8!
        r_b = w5d.validate_mode_a_epoch_days_5d(
            days, require_strictly_increasing=True, is_segment_start=seg_b, mat_days=mat
        )
        r_u8 = w5d.validate_mode_a_epoch_days_5d(
            days, require_strictly_increasing=True, is_segment_start=seg_u8, mat_days=mat
        )
        assert r_b["min_day"] == MIN_MODE_A_DAY and r_b["max_day"] == post_end
        assert r_u8["n_days"] == 6

        # 2. Unsegmented (is_segment_start=None) MUST fail closed!
        with pytest.raises(w5d.Wave5DSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
            w5d.validate_mode_a_epoch_days_5d(days)

        # 3. Missing jump flag at post_start index (idx 4) MUST fail closed!
        seg_missing = seg_b.copy()
        seg_missing[4] = False
        with pytest.raises(w5d.Wave5DSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
            w5d.validate_mode_a_epoch_days_5d(days, is_segment_start=seg_missing, mat_days=mat)

        # 4. Per-session mat_day crossing Reserve MUST fail closed!
        mat_cross = mat.copy()
        mat_cross[3] = DS2_TRAIN_START_DAY
        with pytest.raises(w5d.Wave5DSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
            w5d.validate_mode_a_epoch_days_5d(days, is_segment_start=seg_b, mat_days=mat_cross)

        # 5. Any Reserve day in epoch_days MUST fail closed even with is_segment_start!
        days_res = days.copy()
        days_res[3] = res_day
        with pytest.raises(w5d.Wave5DSealError):
            w5d.validate_mode_a_epoch_days_5d(days_res, is_segment_start=seg_b)

    _prop_wave5d_segmented_1926_2020()

    # Part 3: Live Wave 5D Active-CSR .v15b segmented 1926->2020 write + zero-copy stream roundtrip
    days_rt = np.array([MIN_MODE_A_DAY, -5_000, 0, 13_146, 14_610, 18_625], dtype=np.int64)
    mat_rt = np.array([MIN_MODE_A_DAY + 2, -4_998, 2, 13_148, 14_612, 18_627], dtype=np.int64)
    seg_rt = np.array([True, False, False, False, True, False], dtype=np.bool_)
    n_sess, n_per, f_dim = 6, 3, 4
    nnz = n_sess * n_per
    row_ptr = np.arange(0, nnz + 1, n_per, dtype=np.int64)
    feats = np.linspace(-1.0, 1.0, nnz * f_dim, dtype=np.float32).reshape(nnz, f_dim)
    aids = np.tile(np.arange(1, n_per + 1, dtype=np.int64), n_sess)
    fm8 = np.full((nnz,), 17, dtype=np.int64)
    with tempfile.TemporaryDirectory(prefix="v15_seg5d_") as tmp_dir:
        slab_p = pathlib.Path(tmp_dir) / "mode_a_us_segmented_1926_2020.v15b"
        w5d.build_active_csr_v15b_slab_5d(
            slab_p,
            epoch_days=days_rt,
            row_ptr=row_ptr,
            features_fp32=feats,
            asset_ids_i64=aids,
            fm8_partition_ids_i64=fm8,
            market="US",
            era="DS1_TO_DS2",
            actual_train_end_day=DS2_TRAIN_END_DAY,
            cpu_eval_tape={"mat_day_h4_0": mat_rt},
            is_segment_start=seg_rt,
        )
        with w5d.ActiveCSRZeroCopyStreamer5D(
            slab_p,
            cfg=w5d.ActiveCSRZeroCopyConfig5D(requested_breadth=n_per),
            keys=None,
        ) as strm:
            assert strm.is_segment_start is not None
            assert np.array_equal(strm.is_segment_start, seg_rt)
            assert int(strm.n_sessions) == n_sess
            s0 = strm.slice_session(0)
            s4 = strm.slice_session(4)
            assert int(s0.epoch_day) == MIN_MODE_A_DAY and int(s4.epoch_day) == 14_610


# ===========================================================================
# BLOCK 2 — Hypothesis Ultra-Deep Property & Stateful RuleBasedStateMachine
# ===========================================================================


@settings(max_examples=12, deadline=None, derandomize=True, database=None)
@given(
    seed=st.integers(min_value=1, max_value=10_000),
    shock_mag=st.floats(min_value=10.0, max_value=500.0, allow_nan=False, allow_infinity=False),
)
def test_block2_hypothesis_prefix_causality_v155_w5e_w3m_w3n(seed: int, shock_mag: float) -> None:
    """t+1 adversarial shock MUST produce exact 0.000e+00 diff at <= t across V15.5, 5E, 3M, 3N."""
    rng = np.random.default_rng(seed)
    t_len, n_a = 20, 6
    cut = 12  # Shock strictly AFTER cut (at t >= cut+1)
    epochs = np.arange(17_000, 17_000 + t_len, dtype=np.int64)

    base_close = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(t_len, n_a)), axis=0))
    base_open = base_close * np.exp(rng.normal(0.0, 0.003, size=(t_len, n_a)))
    base_high = np.maximum(base_open, base_close) * (1.0 + rng.uniform(0.001, 0.01, (t_len, n_a)))
    base_low = np.minimum(base_open, base_close) * (1.0 - rng.uniform(0.001, 0.01, (t_len, n_a)))
    base_dvol = rng.uniform(1e6, 5e7, size=(t_len, n_a))
    base_vol = base_dvol / np.maximum(base_close, 1e-3)
    act = np.ones((t_len, n_a), dtype=np.bool_)
    tv = np.ones((t_len, n_a), dtype=np.bool_)
    tv[-2:, :] = False
    ty = rng.normal(0.0, 0.01, size=(t_len, n_a))
    qf = np.zeros((t_len, n_a), dtype=np.uint16)

    # Shocked copy mutated STRICTLY at t >= cut + 1
    s_close = base_close.copy()
    s_open = base_open.copy()
    s_high = base_high.copy()
    s_low = base_low.copy()
    s_dvol = base_dvol.copy()
    s_vol = base_vol.copy()
    s_close[cut + 1 :] *= 1.0 + shock_mag
    s_open[cut + 1 :] *= 1.0 + shock_mag
    s_high[cut + 1 :] *= 1.0 + shock_mag
    s_low[cut + 1 :] *= 1.0 + shock_mag
    s_dvol[cut + 1 :] *= 1.0 + shock_mag
    s_vol[cut + 1 :] *= 1.0 + shock_mag

    # 1. V15.5 rescue_unclipped_labels_v155 (O2O at r uses open[r+1..r+2], so r<=cut-2 is causal)
    r_base = w3fd.rescue_unclipped_labels_v155(
        "US", epochs, base_open, base_close, act, ty, tv, quality_flags_u16=qf
    )
    r_shk = w3fd.rescue_unclipped_labels_v155(
        "US", epochs, s_open, s_close, act, ty, tv, quality_flags_u16=qf
    )
    assert np.array_equal(r_base.y_rescued_fp64[: cut - 1], r_shk.y_rescued_fp64[: cut - 1])
    assert np.array_equal(r_base.valid_mask[: cut - 1], r_shk.valid_mask[: cut - 1])

    # 2. V15.5 Tier-A signal stack (prefix <= cut strictly invariant to shock at >= cut + 1!)
    fm8_us = np.full((n_a,), 17, dtype=np.int64)
    m1m_base = {k: rng.uniform(0.05, 0.5, size=(t_len,)) for k in w3fa.WAVE3F_MKT_1M_7_NAMES}
    m1m_shk = {k: v.copy() for k, v in m1m_base.items()}
    for v in m1m_shk.values():
        v[cut + 1 :] += shock_mag
    ta_base = w3fa.build_wave3f_tier_a_signal_stack(
        session_epochs=epochs,
        open_adj=base_open,
        high_adj=base_high,
        low_adj=base_low,
        close_adj=base_close,
        active_mask=act,
        fm8_partition_ids=fm8_us,
        market_1m_overlays=m1m_base,
        dollar_vol_raw=base_dvol,
        config=w3fa.Wave3FTierASignalConfig(
            pca_window=10,
            pca_k=3,
            pca_stride=2,
            train_cutoff_day=int(epochs[cut]),
            min_train_obs=10,
        ),
    )
    ta_shk = w3fa.build_wave3f_tier_a_signal_stack(
        session_epochs=epochs,
        open_adj=s_open,
        high_adj=s_high,
        low_adj=s_low,
        close_adj=s_close,
        active_mask=act,
        fm8_partition_ids=fm8_us,
        market_1m_overlays=m1m_shk,
        dollar_vol_raw=s_dvol,
        config=w3fa.Wave3FTierASignalConfig(
            pca_window=10,
            pca_k=3,
            pca_stride=2,
            train_cutoff_day=int(epochs[cut]),
            min_train_obs=10,
        ),
    )
    assert ta_base.wave3f_extra_7 is not None and ta_shk.wave3f_extra_7 is not None
    assert (
        float(np.max(np.abs(ta_base.wave3f_extra_7[: cut + 1] - ta_shk.wave3f_extra_7[: cut + 1])))
        == 0.0
    )

    # 3. Wave 5E US + CN surgical purifiers & CN PIT FX
    us_base = w5e.apply_us_ds2_surgical_purification_fp64(
        session_epochs=epochs,
        open_adj=base_open,
        high_adj=base_high,
        low_adj=base_low,
        close_adj=base_close,
        vol_raw=base_vol,
        vol_adj=base_vol,
        dollar_vol_raw=base_dvol,
        adv_usd=base_dvol,
        active_mask=act,
        target_valid_mask=tv,
        target_y=ty,
        quality_flags_u16=qf,
    )
    us_shk = w5e.apply_us_ds2_surgical_purification_fp64(
        session_epochs=epochs,
        open_adj=s_open,
        high_adj=s_high,
        low_adj=s_low,
        close_adj=s_close,
        vol_raw=s_vol,
        vol_adj=s_vol,
        dollar_vol_raw=s_dvol,
        adv_usd=s_dvol,
        active_mask=act,
        target_valid_mask=tv,
        target_y=ty,
        quality_flags_u16=qf,
    )
    assert np.array_equal(us_base.target_y[: cut - 1], us_shk.target_y[: cut - 1])

    fx_days = np.arange(16_990, 17_000 + t_len, dtype=np.int64)
    fx_rates = np.full(fx_days.shape, 6.85, dtype=np.float64)
    # Physical future FX shock strictly inside [3.0, 20.0] proves 0-ULP prefix causality
    fx_phys_val = 11.0 + (shock_mag % 8.5)
    fx_rates_shk = fx_rates.copy()
    fx_rates_shk[fx_days > int(epochs[cut])] = fx_phys_val
    cn_base = w5e.apply_cn_ds2_surgical_purification_fp64(
        session_epochs=epochs,
        open_adj=base_open,
        high_adj=base_high,
        low_adj=base_low,
        close_adj=base_close,
        adv_cny=base_dvol,
        active_mask=act,
        target_valid_mask=tv,
        target_y=ty,
        fx_avail_days=fx_days,
        fx_cny_per_usd=fx_rates,
        tickers=[f"60000{i}" for i in range(n_a)],
    )
    cn_shk = w5e.apply_cn_ds2_surgical_purification_fp64(
        session_epochs=epochs,
        open_adj=s_open,
        high_adj=s_high,
        low_adj=s_low,
        close_adj=s_close,
        adv_cny=s_dvol,
        active_mask=act,
        target_valid_mask=tv,
        target_y=ty,
        fx_avail_days=fx_days,
        fx_cny_per_usd=fx_rates_shk,
        tickers=[f"60000{i}" for i in range(n_a)],
    )
    assert np.array_equal(cn_base.adv_usd_true[: cut + 1], cn_shk.adv_usd_true[: cut + 1])
    assert np.array_equal(
        cn_base.cn_open_locked_0930[: cut + 1], cn_shk.cn_open_locked_0930[: cut + 1]
    )
    # Fixed-invariant guard: unphysical FX (> 20.0 or raw-CNY 1.0) MUST fail closed!
    for bad_fx in (1.0, 20.5 + shock_mag):
        fx_unphys = fx_rates.copy()
        fx_unphys[fx_days > int(epochs[cut])] = bad_fx
        with pytest.raises(w5e.Wave5ESealError, match="UNPHYSICAL_CNY_FX_RATE"):
            w5e.apply_cn_ds2_surgical_purification_fp64(
                session_epochs=epochs,
                open_adj=base_open,
                high_adj=base_high,
                low_adj=base_low,
                close_adj=base_close,
                adv_cny=base_dvol,
                active_mask=act,
                target_valid_mask=tv,
                target_y=ty,
                fx_avail_days=fx_days,
                fx_cny_per_usd=fx_unphys,
                tickers=[f"60000{i}" for i in range(n_a)],
            )

    # 4. Wave 3M CausalLogSignatureAndRIE3M (compute_causal_logsig_3ch_fp64)
    path_3ch = torch.tensor(rng.normal(0.0, 0.2, size=(2, n_a, t_len, 3)), dtype=torch.float64)
    path_3ch_shk = path_3ch.clone()
    path_3ch_shk[:, :, cut + 1 :, :] += shock_mag
    ls_base = w3m.compute_causal_logsig_3ch_fp64(path_3ch, window=6)
    ls_shk = w3m.compute_causal_logsig_3ch_fp64(path_3ch_shk, window=6)
    assert torch.equal(ls_base[:, :, : cut + 1, :], ls_shk[:, :, : cut + 1, :])

    # 5. Wave 3N CausalFracDiff3N
    fd = w3n.CausalFracDiff3N(d=0.35, window=8, enabled=True)
    x_seq = torch.tensor(rng.normal(0.0, 1.0, size=(2, t_len, 4)), dtype=torch.float64)
    x_seq_shk = x_seq.clone()
    x_seq_shk[:, cut + 1 :, :] += shock_mag
    assert torch.equal(fd(x_seq)[:, : cut + 1, :], fd(x_seq_shk)[:, : cut + 1, :])

    # 6. Wave 3N RegimeWeightedCRC3N (mutating unmatured hist_mat_days >= cur_day -> 0-ULP)
    crc = w3n.RegimeWeightedCRC3N(alpha=0.10, bandwidth=1.0, enabled=True)
    h_days = torch.tensor(epochs, dtype=torch.int64)
    h_res = torch.tensor(rng.uniform(0.05, 1.0, size=(t_len,)), dtype=torch.float64)
    h_reg = torch.tensor(rng.uniform(0.0, 1.0, size=(t_len, 4)), dtype=torch.float64)
    h_res_shk = h_res.clone()
    h_reg_shk = h_reg.clone()
    cur_day = int(epochs[cut])
    unmatured = h_days >= cur_day
    h_res_shk[unmatured] = shock_mag
    h_reg_shk[unmatured] = 0.99
    c_reg = torch.full((4,), 0.5, dtype=torch.float64)
    q0, e0 = crc(h_res, h_reg, h_days, c_reg, cur_day=cur_day)
    q1, e1 = crc(h_res_shk, h_reg_shk, h_days, c_reg, cur_day=cur_day)
    assert torch.equal(q0, q1) and torch.equal(e0, e1)


@settings(max_examples=12, deadline=None, derandomize=True, database=None)
@given(
    seed=st.integers(min_value=1, max_value=10_000),
    pow2_exp=st.integers(min_value=-4, max_value=6),
)
def test_block2_hypothesis_scale_invariance_inv85_r2_and_cn_fx(seed: int, pow2_exp: int) -> None:
    """Exact 2^k 0-ULP & arbitrary 3.7x scale invariance on INV-85-R2 and CN CNY->USD FX."""
    rng = np.random.default_rng(seed)
    t_len, n_a = 18, 6
    days = np.arange(17_200, 17_200 + t_len, dtype=np.int64)
    close_p = 40.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(t_len, n_a)), axis=0))
    open_p = close_p * np.exp(rng.normal(0.0, 0.004, size=(t_len, n_a)))
    high_p = np.maximum(open_p, close_p) * (1.0 + rng.uniform(0.002, 0.015, (t_len, n_a)))
    low_p = np.minimum(open_p, close_p) * (1.0 - rng.uniform(0.002, 0.015, (t_len, n_a)))
    dvol = rng.uniform(1e6, 2e7, size=(t_len, n_a))
    act = np.ones((t_len, n_a), dtype=np.bool_)

    k_pow2 = float(2.0**pow2_exp)
    k_arb = 3.7

    # 1. INV-85-R2 Symmetric OHLCV 3-Channel Extractor
    res0 = sym85.extract_symmetric_ohlcv_3channel_panel(
        open_adj=open_p,
        high_adj=high_p,
        low_adj=low_p,
        close_adj=close_p,
        dollar_vol_raw=dvol,
        active_mask=act,
        session_days=days,
    )
    res_p2 = sym85.extract_symmetric_ohlcv_3channel_panel(
        open_adj=open_p * k_pow2,
        high_adj=high_p * k_pow2,
        low_adj=low_p * k_pow2,
        close_adj=close_p * k_pow2,
        dollar_vol_raw=dvol * k_pow2,
        active_mask=act,
        session_days=days,
    )
    res_37 = sym85.extract_symmetric_ohlcv_3channel_panel(
        open_adj=open_p * k_arb,
        high_adj=high_p * k_arb,
        low_adj=low_p * k_arb,
        close_adj=close_p * k_arb,
        dollar_vol_raw=dvol * k_arb,
        active_mask=act,
        session_days=days,
    )
    # 2^k exact 0-ULP on log-price ratio channels (channel_a)!
    assert np.array_equal(res0.channel_a.view(np.uint32), res_p2.channel_a.view(np.uint32)), (
        "INV-85-R2 2^k 0-ULP breach on channel_a!"
    )
    assert float(np.max(np.abs(res0.channel_a - res_37.channel_a))) < 1e-5

    # 2. Wave 5E CN PIT FX joint currency-unit rescaling within physical [3.0, 20.0] & fresh PIT lag
    fx_days = np.arange(17_195, 17_200 + t_len, dtype=np.int64)
    fx_rates = rng.uniform(4.0, 5.0, size=fx_days.shape)
    k_pow2_phys = 2.0  # Keeps fx in [8.0, 10.0] subset [3.0, 20.0] -> exact 0-ULP uint64!
    k_arb_phys = 2.7  # Keeps fx in [10.8, 13.5] subset [3.0, 20.0]
    adv0, _, _ = w5e.convert_cn_adv_cny_to_usd_pit_fp64(
        session_epochs=days, adv_cny=dvol, fx_avail_days=fx_days, fx_cny_per_usd=fx_rates
    )
    adv_p2, _, _ = w5e.convert_cn_adv_cny_to_usd_pit_fp64(
        session_epochs=days,
        adv_cny=dvol * k_pow2_phys,
        fx_avail_days=fx_days,
        fx_cny_per_usd=fx_rates * k_pow2_phys,
    )
    adv_arb, _, _ = w5e.convert_cn_adv_cny_to_usd_pit_fp64(
        session_epochs=days,
        adv_cny=dvol * k_arb_phys,
        fx_avail_days=fx_days,
        fx_cny_per_usd=fx_rates * k_arb_phys,
    )
    assert np.array_equal(adv0.view(np.uint64), adv_p2.view(np.uint64))
    assert float(np.max(np.abs(adv0 - adv_arb) / np.maximum(adv0, 1.0))) < 1e-13

    # Permanent fixed-invariant regressions for Wave 5E PIT FX staleness & physical-band seals:
    stale_fx_days = np.arange(16_995, 17_000 + t_len, dtype=np.int64)  # lag=200 > max_stale_days=10
    with pytest.raises(w5e.Wave5ESealError, match="STALE_PIT_FX_BREACH"):
        w5e.convert_cn_adv_cny_to_usd_pit_fp64(
            session_epochs=days, adv_cny=dvol, fx_avail_days=stale_fx_days, fx_cny_per_usd=fx_rates
        )
    for bad_scale in (0.2, 5.0):  # fx < 3.0 or fx > 20.0
        with pytest.raises(w5e.Wave5ESealError, match="UNPHYSICAL_CNY_FX_RATE"):
            w5e.convert_cn_adv_cny_to_usd_pit_fp64(
                session_epochs=days,
                adv_cny=dvol * bad_scale,
                fx_avail_days=fx_days,
                fx_cny_per_usd=fx_rates * bad_scale,
            )

    # 3. Wave 4F CNYFXNormalizer4F joint scale invariance within physical [5.0, 10.0] FX band
    norm4f = w4f.CNYFXNormalizer4F()
    n0 = norm4f.normalize_adv_to_usd(
        dvol[0], adv_currency="CNY", fx_cny_per_usd=5.0, fx_day=17_200, session_day=17_200
    )
    n_p2 = norm4f.normalize_adv_to_usd(
        dvol[0] * 2.0,
        adv_currency="CNY",
        fx_cny_per_usd=10.0,
        fx_day=17_200,
        session_day=17_200,
    )
    n_arb = norm4f.normalize_adv_to_usd(
        dvol[0] * 1.47,
        adv_currency="CNY",
        fx_cny_per_usd=5.0 * 1.47,
        fx_day=17_200,
        session_day=17_200,
    )
    assert np.array_equal(n0.adv_usd.view(np.uint64), n_p2.adv_usd.view(np.uint64))
    assert float(np.max(np.abs(n0.adv_usd - n_arb.adv_usd) / np.maximum(n0.adv_usd, 1.0))) < 1e-13


@settings(max_examples=8, deadline=None, derandomize=True, database=None)
@given(
    seed=st.integers(min_value=1, max_value=5000),
    family=st.sampled_from(["F1", "F2", "F3", "F4", "F5"]),
)
def test_block2_hypothesis_permutation_equivariance_and_pad_isolation_5families_3m_3n(
    seed: int, family: str
) -> None:
    """Asset permutation equivariance & FM-8==-1 pad-row 0-ULP isolation across F1..F5, 3M, 3N."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    b, n_a, t_len, d_in, d_m = 2, 6, 4, 8, 16

    # Build StandaloneFamilyBackbone5B (Wave 5B) + Wave3MUpgradeModule + Wave3N family module
    bb = w5b.build_standalone_family_backbone_5b(
        family=family, d_in=d_in, d_model=d_m, n_phys_layers=1, l2_passes=2, init_seed=seed
    )
    bb.eval()
    x_bb = torch.randn((b, n_a, t_len, d_in), dtype=torch.float32)
    fm8 = torch.tensor([[17, 17, 17, 17, -1, -1]] * b, dtype=torch.int64)
    vm = fm8 != -1

    # 1. Wave 5B Backbone: asset-axis pad-row 0-ULP isolation & permutation equivariance
    x_pad_shk = x_bb.clone()
    x_pad_shk[:, 4:, :, :] += 1.0e4
    with torch.no_grad():
        out0 = bb(x_bb)
        out_s = bb(x_pad_shk)
        mu0, sig0 = out0["mu"], out0["sigma_pred"]
        mu_s, sig_s = out_s["mu"], out_s["sigma_pred"]
        assert torch.equal(mu0[:, :4], mu_s[:, :4]), f"{family} 5B pad-row leak on mu!"
        assert torch.equal(sig0[:, :4], sig_s[:, :4]), f"{family} 5B pad-row leak on sigma!"

        perm = torch.tensor(rng.permutation(n_a), dtype=torch.int64)
        inv_perm = torch.argsort(perm)
        out_p = bb(x_bb[:, perm])
        mu_p, sig_p = out_p["mu"], out_p["sigma_pred"]
        assert float((mu_p[:, inv_perm][:, :4] - mu0[:, :4]).abs().max().item()) < 1e-4
        assert float((sig_p[:, inv_perm][:, :4] - sig0[:, :4]).abs().max().item()) < 1e-4

    # 2. Wave 3M Upgrade Module (2D [N, D]): FM-8==-1 / invalid-row 0-ULP + permutation equivariance
    cfg3m = w3m.Wave3MConfig(family_id=family, hidden_dim=d_m, enabled=True)
    mod3m = w3m.Wave3MUpgradeModule(cfg3m)
    mod3m.eval()
    h3m = torch.randn((b, n_a, d_m), dtype=torch.float32)
    h3m_shk = h3m.clone()
    h3m_shk[:, 4:, :] += 1.0e4
    h2d = h3m[0]
    h2d_shk = h3m_shk[0]
    reg2d = torch.rand((n_a,), dtype=torch.float32)
    fm8_1d = fm8[0]
    vm_1d = vm[0]
    with torch.no_grad():
        y3m_0, _ = mod3m(
            h2d,
            vol_regime=reg2d,
            liquidity_regime=reg2d,
            dispersion_regime=reg2d,
            trend_regime=reg2d,
            fm8_partition_ids=fm8_1d,
            valid_mask=vm_1d,
        )
        y3m_s, _ = mod3m(
            h2d_shk,
            vol_regime=reg2d,
            liquidity_regime=reg2d,
            dispersion_regime=reg2d,
            trend_regime=reg2d,
            fm8_partition_ids=fm8_1d,
            valid_mask=vm_1d,
        )
        assert torch.equal(y3m_0[:4, :], y3m_s[:4, :]), f"{family} 3M pad-row leak!"

        y3m_p, _ = mod3m(
            h2d[perm],
            vol_regime=reg2d[perm],
            liquidity_regime=reg2d[perm],
            dispersion_regime=reg2d[perm],
            trend_regime=reg2d[perm],
            fm8_partition_ids=fm8_1d[perm],
            valid_mask=vm_1d[perm],
        )
        assert float((y3m_p[inv_perm][:4] - y3m_0[:4]).abs().max().item()) < 1e-5

    # 3. Wave 3N F3OuroTLoopFormerMoE3N 4D panel [B, N, T, D] pad-row 0-ULP isolation
    if family == "F3":
        f3 = w3n.F3OuroTLoopFormerMoE3N(latent_dim=d_m, n_heads=2, n_experts=4, max_passes=2)
        f3.eval()
        h4d = torch.randn((b, n_a, 3, d_m), dtype=torch.float32)
        h4d_shk = h4d.clone()
        h4d_shk[:, 4:, :, :] += 1.0e4
        with torch.no_grad():
            res0 = f3(h4d, fm8_partition_ids=fm8)
            ress = f3(h4d_shk, fm8_partition_ids=fm8)
            assert torch.equal(res0["out"][:, :4, :, :], ress["out"][:, :4, :, :])
            assert torch.equal(res0["depth_entropy_reg"], ress["depth_entropy_reg"])


_SHARED_W4C_ACCEL: Any | None = None


def _get_shared_w4c_accel() -> Any:
    global _SHARED_W4C_ACCEL
    if _SHARED_W4C_ACCEL is None:
        acc = w4c.Wave4CNativeAccelerator()
        atexit.register(acc.close)
        _SHARED_W4C_ACCEL = acc
    return _SHARED_W4C_ACCEL


@settings(max_examples=8, deadline=None, derandomize=True, database=None)
@given(
    seed=st.integers(min_value=1, max_value=5000),
    domain=st.sampled_from(["US", "CN", "CRYPTO"]),
)
def test_block2_hypothesis_oplora_orthogonality_and_wave4f_0femto_white_noise(
    seed: int, domain: str
) -> None:
    """OPLoRA ||V_r^T dW_proj|| < 1e-6 + Wave 4F 0-femto conservation + white-noise 0.0 turnover."""
    torch.manual_seed(seed)
    # 1. OPLoRA exact null-space orthogonality (`eps_null=0.0`)
    acts = torch.randn((48, 24), dtype=torch.float32)
    vr = w3n.fit_pretrain_subspace_fp64(acts, rank_frac=0.25, min_rank=2)
    cons = w3n.OPLoRANullSpaceConsolidator3N(vr, eps_null=0.0, enabled=True)
    grad = torch.randn((16, 24), dtype=torch.float32)
    g_proj = cons.project_gradient(grad)
    # Project along input axis: g_proj @ V_r == 0 (or V_r^T @ g_proj^T == 0)
    vr_f64 = vr.to(torch.float64)
    gp_f64 = g_proj.to(torch.float64)
    leak_norm = float(torch.linalg.norm(gp_f64 @ vr_f64).item())
    orig_norm = float(torch.linalg.norm(grad.to(torch.float64)).item()) + 1e-12
    assert leak_norm / orig_norm < 1e-6, f"OPLoRA orthogonality breach: {leak_norm / orig_norm}"

    # 2. Wave 4F 0-femto dual-ledger conservation across US/CN/CRYPTO + white-noise 0.0 turnover
    cfg = w4f.Wave4FConfig(family="F1", domain=domain, action_dim=6, state_dim=12, hidden_dim=24)
    panel = w4f.build_synthetic_alpha_panel_4f(
        domain=domain, n_steps=16, n_assets=6, white_noise_only=True, seed=seed
    )
    ep = w4f.run_arena_episode_4f(
        config=cfg,
        panel=panel,
        stage="PRE_SFT_SPEC_RL",
        policy_mode="STAGE_POLICY",
        accel=_get_shared_w4c_accel(),
    )
    assert ep["max_ledger_residual_femto"] == 0, f"Non-zero femto residual on {domain}!"
    assert ep["max_order_flow_residual_micro"] == 0, f"Non-zero order flow residual on {domain}!"
    assert ep["max_inventory_residual_micro"] == 0, f"Non-zero inventory residual on {domain}!"
    assert ep["turnover_femto"] == 0, f"White-noise traded on {domain} seed={seed}!"


def test_block2_implicit_invariants_neg0_and_cross_module_hazards() -> None:
    """Verify exact -0.0 signbit preservation & permanent #1839 Wave 3N fixed invariants."""
    # 1. Exact IEEE-754 -0.0 signbit preservation on OFF passthroughs (Wave 3M, 3N, 5B, 5D)
    z_neg = torch.tensor([[-0.0, 0.0, -0.0, 1.5]], dtype=torch.float32)
    z_zero = torch.zeros_like(z_neg)
    for out_t in (
        w3m.sign_preserving_add_3m(z_neg, z_zero),
        w3n.sign_preserving_add(z_neg, z_zero),
        w5b.sign_preserving_add_5b(z_neg, z_zero),
        w5d.preserve_neg_zero_identity_5d(z_neg, enabled=False),
    ):
        assert torch.equal(out_t.view(torch.uint8), z_neg.view(torch.uint8))

    # 2. Permanent `#1839` closure of `[CARBON/NEON-IMP-P1-02]` in DampedCautiousNorMuonSF3N:
    #    (a) Any non-finite grad fails closed atomically (Wave3NContractError + 0-ULP weight lock!)
    p_valid = torch.nn.Parameter(torch.full((4, 4), 1.5, dtype=torch.float32))
    p_nan = torch.nn.Parameter(torch.ones((4, 4), dtype=torch.float32))
    p_valid_orig = p_valid.detach().clone()
    p_nan_orig = p_nan.detach().clone()
    opt = w3n.DampedCautiousNorMuonSF3N(
        [p_valid, p_nan], lr=0.5, weight_decay=0.1, schedule_free_beta=0.0
    )
    p_valid.grad = torch.full_like(p_valid, 0.25)
    p_nan.grad = torch.full_like(p_nan, float("nan"))
    with pytest.raises(w3n.Wave3NContractError, match="non-finite"):
        opt.step()
    assert torch.equal(p_valid.detach(), p_valid_orig)
    assert torch.equal(p_nan.detach(), p_nan_orig)
    assert len(opt.state[p_valid]) == 0 and len(opt.state[p_nan]) == 0

    #    (b) Strict `upd * w64 > 0.0` CWD: exact 0.0 gradient NEVER decays 2D or 1D weights!
    p_z2d = torch.nn.Parameter(torch.full((4, 4), 1.75, dtype=torch.float64))
    p_z1d = torch.nn.Parameter(torch.full((4,), -2.25, dtype=torch.float64))
    p_z2d_orig, p_z1d_orig = p_z2d.detach().clone(), p_z1d.detach().clone()
    opt_z = w3n.DampedCautiousNorMuonSF3N(
        [p_z2d, p_z1d],
        lr=0.5,
        adam_lr=0.5,
        weight_decay=0.5,
        cautious_wd=True,
        schedule_free_beta=0.0,
    )
    p_z2d.grad = torch.zeros_like(p_z2d)
    p_z1d.grad = torch.zeros_like(p_z1d)
    opt_z.step()
    assert torch.equal(p_z2d.detach(), p_z2d_orig)
    assert torch.equal(p_z1d.detach(), p_z1d_orig)

    #    (c) `fit_pretrain_subspace_fp64` 1e-13 rank threshold rejects FP64 numerical noise evecs!
    gen = torch.Generator().manual_seed(123)
    x_rank3 = torch.randn(200, 3, generator=gen, dtype=torch.float64) @ torch.randn(
        3, 64, generator=gen, dtype=torch.float64
    )
    vr_rank3 = w3n.fit_pretrain_subspace_fp64(x_rank3, rank_frac=0.5, min_rank=1)
    assert tuple(vr_rank3.shape) == (64, 3)

    #    (d) `surgical_redo_reset_` enforces `min_step=2` (0-ULP inert on Step 0 & Step 1)!
    p_rd = torch.nn.Parameter(torch.ones((8, 4), dtype=torch.float32))
    opt_rd = w3n.DampedCautiousNorMuonSF3N([p_rd], lr=1e-2, adam_lr=1e-3, schedule_free_beta=0.0)
    dorm_scores = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    p_rd_s0 = p_rd.detach().clone()
    assert not bool(opt_rd.surgical_redo_reset_(p_rd, dorm_scores).any())
    assert torch.equal(p_rd.detach(), p_rd_s0)
    p_rd.grad = torch.full_like(p_rd, 0.1)
    opt_rd.step()  # step=1
    p_rd_s1 = p_rd.detach().clone()
    assert not bool(opt_rd.surgical_redo_reset_(p_rd, dorm_scores).any())
    assert torch.equal(p_rd.detach(), p_rd_s1)
    p_rd.grad = torch.full_like(p_rd, 0.1)
    opt_rd.step()  # step=2
    mask_s2 = opt_rd.surgical_redo_reset_(p_rd, dorm_scores)
    assert bool(mask_s2[0]) and bool(mask_s2[1]) and not bool(mask_s2[2:].any())


class MultiMarketModeAStateMachine(RuleBasedStateMachine):
    """Stateful US/CN/CRYPTO Mode-A machine exercising halts, T+1, delistings & seals."""

    def __init__(self) -> None:
        super().__init__()
        self.day = 17_500  # Mode-A CAL -> DEV boundary
        self.phase = "CAL"
        self.markets = ("US", "CN", "CRYPTO")
        self.n_assets = 4
        self.prices: dict[str, np.ndarray] = {
            m: np.array([100.0, 50.0, 25.0, 80.0], dtype=np.float64) for m in self.markets
        }
        self.alive: dict[str, np.ndarray] = {
            m: np.ones(self.n_assets, dtype=np.bool_) for m in self.markets
        }
        self.halted: dict[str, np.ndarray] = {
            m: np.zeros(self.n_assets, dtype=np.bool_) for m in self.markets
        }
        self.weights: dict[str, np.ndarray] = {
            m: np.zeros(self.n_assets, dtype=np.float64) for m in self.markets
        }
        self.history_days: list[int] = [self.day]
        self.cn_fx = 6.85
        self.ds1_seen = False
        self.ds2_seen = True

    @rule(
        market=st.sampled_from(["US", "CN", "CRYPTO"]),
        ret_vec=st.lists(
            st.floats(min_value=-0.15, max_value=0.15, allow_nan=False, allow_infinity=False),
            min_size=4,
            max_size=4,
        ),
        halt_idx=st.integers(min_value=-1, max_value=3),
    )
    def advance_mode_a_session(self, market: str, ret_vec: list[float], halt_idx: int) -> None:
        if self.day + 5 > DS2_DEV_END_DAY:
            return
        self.day += 1
        self.history_days.append(self.day)
        self.phase = "CAL" if self.day <= DS2_CAL_END_DAY else "DEV"
        w5e.validate_mode_a_epochs_5e(np.asarray(self.history_days, dtype=np.int64))

        prev_close = self.prices[market].copy()
        r = np.asarray(ret_vec, dtype=np.float64)
        if market == "CN":
            # Enforce exact CN Main-board +/-10% daily price limit physics
            r = np.clip(r, -0.10, 0.10)
        new_close = np.where(self.alive[market], prev_close * (1.0 + r), prev_close)
        new_open = np.where(self.alive[market], prev_close * (1.0 + 0.5 * r), prev_close)
        new_high = np.maximum(new_open, new_close) * 1.005
        new_low = np.minimum(new_open, new_close) * 0.995
        self.prices[market] = new_close

        self.halted[market] = np.zeros(self.n_assets, dtype=np.bool_)
        if halt_idx >= 0 and self.alive[market][halt_idx]:
            self.halted[market][halt_idx] = True

        # Check CN T+1 limit-lock physics when market == CN
        if market == "CN":
            phys = w3fd.compute_cn_price_limit_lock_physics_session(
                self.day,
                new_open,
                new_high,
                new_low,
                new_close,
                prev_close,
                self.alive[market],
                np.full(self.n_assets, 0.10, dtype=np.float64),
            )
            assert phys.can_buy_at_open.shape == (self.n_assets,)
            assert phys.can_sell_at_open.shape == (self.n_assets,)
            # Limit-up open lock MUST block buying at open!
            for i in range(self.n_assets):
                if self.alive[market][i] and new_open[i] >= prev_close[i] * 1.099:
                    assert not bool(phys.can_buy_at_open[i])

        # Rebalance active assets via Wave 4E KKT projection preserving frozen halted assets!
        w_prev = self.weights[market].copy()
        frozen = (~self.alive[market]) | self.halted[market]
        is_dn = market == "US"
        lo = np.where(frozen, w_prev, -0.25 if is_dn else 0.0)
        hi = np.where(frozen, w_prev, 0.25)
        r_sig = np.where(frozen, 0.0, r)
        h_diag = np.full(self.n_assets, 4.0, dtype=np.float64)
        c1 = np.full(self.n_assets, 0.002, dtype=np.float64)
        eff_cap = max(float(np.sum(np.abs(w_prev[frozen]))) + 0.01, 0.80)
        # Ensure DN feasibility under frozen sum
        if is_dn and abs(float(np.sum(w_prev[frozen]))) > 0.25 * int(np.sum(~frozen)):
            return
        w_new_t, _, _ = w4e.differentiable_kkt_projection_4e(
            torch.tensor(r_sig[None, :], dtype=torch.float64),
            torch.tensor(h_diag[None, :], dtype=torch.float64),
            torch.tensor(w_prev[None, :], dtype=torch.float64),
            torch.tensor(c1[None, :], dtype=torch.float64),
            torch.tensor(lo[None, :], dtype=torch.float64),
            torch.tensor(hi[None, :], dtype=torch.float64),
            torch.tensor(frozen[None, :], dtype=torch.bool),
            torch.tensor([eff_cap], dtype=torch.float64),
            torch.tensor([is_dn], dtype=torch.bool),
        )
        w_new = w_new_t[0].numpy()
        # Frozen/halted assets MUST have 0.0 trade!
        assert np.allclose(w_new[frozen], w_prev[frozen], atol=1e-12)
        self.weights[market] = w_new

    @rule(market=st.sampled_from(["US", "CN", "CRYPTO"]), idx=st.integers(min_value=0, max_value=3))
    def delist_asset(self, market: str, idx: int) -> None:
        if int(np.sum(self.alive[market])) <= 2:
            return
        self.alive[market][idx] = False
        self.weights[market][idx] = 0.0

    @rule(
        bad_day=st.sampled_from([13_149, 14_000, 14_609, 18_628, 19_000, 19_723, 20_000]),
    )
    def verify_sealed_boundary_rejection(self, bad_day: int) -> None:
        pair_sorted = sorted([self.day, bad_day])
        with pytest.raises(w5e.Wave5ESealError):
            w5e.validate_mode_a_epochs_5e(np.array(pair_sorted, dtype=np.int64))
        with pytest.raises(w5d.Wave5DSealError):
            w5d.validate_mode_a_epoch_days_5d([self.day], other_days=[bad_day])

    @rule()
    def verify_reserve_bridge_rejection(self) -> None:
        with pytest.raises(w5e.Wave5ESealError):
            w5e.validate_mode_a_epochs_5e(
                np.array([13_148, self.day], dtype=np.int64), forbid_reserve_bridging=True
            )
        with pytest.raises(w5d.Wave5DSealError):
            w5d.validate_mode_a_epoch_days_5d([self.day], other_days=[13_148])

    @invariant()
    def check_global_invariants(self) -> None:
        assert self.day <= DS2_DEV_END_DAY
        assert not (RESERVE_START_DAY <= self.day <= RESERVE_END_DAY)
        assert self.history_days == sorted(self.history_days)
        for m in self.markets:
            assert bool(np.all(np.isfinite(self.prices[m])))
            assert bool(np.all(self.prices[m] > 0.0))
            assert bool(np.all(np.isfinite(self.weights[m])))
            assert float(np.sum(np.abs(self.weights[m]))) <= 0.85 + 1e-5
            if m == "CN":
                assert bool(np.all(self.weights[m] >= -1e-6))


def test_block2_hypothesis_stateful_multimarket_rule_based_state_machine() -> None:
    """Run deterministic Hypothesis RuleBasedStateMachine across US/CN/CRYPTO sessions & seals."""
    run_state_machine_as_test(
        MultiMarketModeAStateMachine,
        settings=settings(
            max_examples=12, stateful_step_count=15, deadline=None, derandomize=True, database=None
        ),
    )


# ===========================================================================
# BLOCK 3 — Pandera + Polars Schema & Live Mode-A Data Contracts
# ===========================================================================


def test_block3_pandera_polars_live_mode_a_us_cn_crypto_ds1_and_fx() -> None:
    """Validate REAL on-disk Mode-A US, CN, CRYPTO, DS1 & FX via Pandera + Polars schemas."""
    assert SEALED_ROOT.is_dir(), f"Missing sealed Mode-A root: {SEALED_ROOT}"

    # 3A. Mode-A FRED DEXCHUS FX Parquet (strictly modeA_pre2024, <= 18627, positive finite rates)
    fx_path = SEALED_ROOT / "v15_high_density_sources/modeA_pre2024/pack1_fred/fred_DEXCHUS.parquet"
    fx_df = pl.read_parquet(fx_path).with_columns(
        (pl.col("avail_ts_ns") // 86_400_000_000_000).cast(pl.Int64).alias("avail_epoch_day")
    )
    fx_day_col = "avail_epoch_day"
    fx_val_col = "value"
    fx_mode_a = fx_df.filter(
        pl.col("is_strict_pit_eligible")
        & (pl.col(fx_day_col) <= DS2_DEV_END_DAY)
        & ~((pl.col(fx_day_col) >= RESERVE_START_DAY) & (pl.col(fx_day_col) <= RESERVE_END_DAY))
        & pl.col(fx_val_col).is_not_null()
        & pl.col(fx_val_col).is_finite()
    )
    fx_schema = pa_pl.DataFrameSchema(
        {
            fx_day_col: pa_pl.Column(
                pl.Int64,
                checks=[
                    pa_pl.Check.le(DS2_DEV_END_DAY),
                    pa_pl.Check(
                        lambda d: d.lazyframe.select(
                            ~pl.col(d.key).is_between(RESERVE_START_DAY, RESERVE_END_DAY)
                        )
                    ),
                ],
            ),
            fx_val_col: pa_pl.Column(
                pl.Float64,
                checks=[pa_pl.Check.gt(1.0), pa_pl.Check.lt(15.0)],
                nullable=False,
            ),
        }
    )
    fx_schema.validate(fx_mode_a)
    fx_days_np = fx_mode_a[fx_day_col].to_numpy().astype(np.int64)
    fx_vals_np = fx_mode_a[fx_val_col].to_numpy().astype(np.float64)
    ord_fx = np.argsort(fx_days_np)
    fx_days_np, fx_vals_np = fx_days_np[ord_fx], fx_vals_np[ord_fx]

    # Shared OHLCV + Mode-A + FM-8 Pandera Polars Schema builder
    def _ohlcv_schema(legal_fm8: list[int], min_day: int = MIN_MODE_A_DAY) -> pa_pl.DataFrameSchema:
        return pa_pl.DataFrameSchema(
            {
                "epoch_day": pa_pl.Column(
                    pl.Int64,
                    checks=[
                        pa_pl.Check.ge(min_day),
                        pa_pl.Check.le(DS2_DEV_END_DAY),
                        pa_pl.Check(
                            lambda d: d.lazyframe.select(
                                ~pl.col(d.key).is_between(RESERVE_START_DAY, RESERVE_END_DAY)
                            )
                        ),
                    ],
                ),
                "open": pa_pl.Column(pl.Float64, checks=[pa_pl.Check.gt(0.0)]),
                "high": pa_pl.Column(pl.Float64, checks=[pa_pl.Check.gt(0.0)]),
                "low": pa_pl.Column(pl.Float64, checks=[pa_pl.Check.gt(0.0)]),
                "close": pa_pl.Column(pl.Float64, checks=[pa_pl.Check.gt(0.0)]),
                "adv_usd": pa_pl.Column(pl.Float64, checks=[pa_pl.Check.ge(0.0)]),
                "fm8": pa_pl.Column(pl.Int64, checks=[pa_pl.Check.isin(legal_fm8)]),
            },
            checks=[
                pa_pl.Check(
                    lambda d: d.lazyframe.select(
                        (pl.col("low") <= pl.col("open") + 1e-6)
                        & (pl.col("low") <= pl.col("close") + 1e-6)
                        & (pl.col("open") <= pl.col("high") + 1e-6)
                        & (pl.col("close") <= pl.col("high") + 1e-6)
                        & (pl.col("low") <= pl.col("high") + 1e-6)
                    )
                )
            ],
        )

    # 3B. Live Mode-A US Panel (strictly filtered to Mode-A post-Reserve 2010..2020)
    us_dir = SEALED_ROOT / "dataset_v14_complete/panels/US"
    us_ep = np.load(us_dir / "session_epochs.npy", mmap_mode="r")
    us_ma_idx = np.flatnonzero((us_ep >= DS2_TRAIN_START_DAY) & (us_ep <= DS2_DEV_END_DAY))
    assert us_ma_idx.size > 2000
    # Stratified sample across 2010..2020 (every 100th Mode-A session)
    us_sel = us_ma_idx[::100]
    us_op = np.asarray(np.load(us_dir / "open_adj.npy", mmap_mode="r")[us_sel], dtype=np.float64)
    us_hi = np.asarray(np.load(us_dir / "high_adj.npy", mmap_mode="r")[us_sel], dtype=np.float64)
    us_lo = np.asarray(np.load(us_dir / "low_adj.npy", mmap_mode="r")[us_sel], dtype=np.float64)
    us_cl = np.asarray(np.load(us_dir / "close_adj.npy", mmap_mode="r")[us_sel], dtype=np.float64)
    us_adv = np.asarray(np.load(us_dir / "adv_usd.npy", mmap_mode="r")[us_sel], dtype=np.float64)
    us_act = np.asarray(np.load(us_dir / "active_mask.npy", mmap_mode="r")[us_sel], dtype=np.bool_)
    us_tv = np.asarray(
        np.load(us_dir / "target_valid_mask.npy", mmap_mode="r")[us_sel], dtype=np.bool_
    )
    us_qf = np.asarray(
        np.load(us_dir / "quality_flags_u16.npy", mmap_mode="r")[us_sel], dtype=np.uint16
    )
    # Apply Wave 5E 0x8610 scrub so valid rows reflect purified active rows
    us_tv_clean, _ = w5e.scrub_us_quality_flags_0x8610(us_qf, us_tv)
    us_mask = us_act & us_tv_clean
    r_u, c_u = np.nonzero(us_mask)
    assert r_u.size > 10_000
    assert bool(np.all(np.isfinite(us_op[r_u, c_u])))
    assert bool(np.all(np.isfinite(us_cl[r_u, c_u])))
    assert bool(np.all(np.isfinite(us_adv[r_u, c_u])))
    df_us = pl.DataFrame(
        {
            "epoch_day": us_ep[us_sel][r_u].astype(np.int64),
            "open": us_op[r_u, c_u],
            "high": us_hi[r_u, c_u],
            "low": us_lo[r_u, c_u],
            "close": us_cl[r_u, c_u],
            "adv_usd": us_adv[r_u, c_u],
            "fm8": np.full(r_u.size, 17, dtype=np.int64),
        }
    )
    _ohlcv_schema([17, 18], min_day=DS2_TRAIN_START_DAY).validate(df_us)

    # 3C. Live Mode-A CN Panel + PIT FX ratio check across ALL years 2010..2020 + 100% FM-8 == 35
    cn_dir = SEALED_ROOT / "dataset_v14_complete/panels/CN"
    cn_ep = np.load(cn_dir / "session_epochs.npy", mmap_mode="r")
    cn_tickers = json.loads((cn_dir / "tickers.json").read_text(encoding="utf-8"))
    # Under strict 07:00 UTC CN FX causality in legacy Reserve-excluded mode,
    # ep=14613 (2010-01-04) has no non-Reserve FX day < 14613 within 10d and fails closed.
    cn_first_post = np.flatnonzero(cn_ep == 14613)
    if cn_first_post.size == 1 and int(cn_first_post[0]) + 1 < cn_ep.size:
        i0 = np.array([int(cn_first_post[0]), int(cn_first_post[0]) + 1], dtype=np.int64)
        with pytest.raises(w5e.Wave5ESealError, match="STALE_PIT_FX_BREACH"):
            w5e.apply_cn_ds2_surgical_purification_fp64(
                session_epochs=np.asarray(cn_ep[i0], dtype=np.int64),
                open_adj=np.asarray(
                    np.load(cn_dir / "open_adj.npy", mmap_mode="r")[i0], dtype=np.float64
                ),
                high_adj=np.asarray(
                    np.load(cn_dir / "high_adj.npy", mmap_mode="r")[i0], dtype=np.float64
                ),
                low_adj=np.asarray(
                    np.load(cn_dir / "low_adj.npy", mmap_mode="r")[i0], dtype=np.float64
                ),
                close_adj=np.asarray(
                    np.load(cn_dir / "close_adj.npy", mmap_mode="r")[i0], dtype=np.float64
                ),
                adv_cny=np.asarray(
                    np.load(cn_dir / "adv_usd.npy", mmap_mode="r")[i0], dtype=np.float64
                ),
                active_mask=np.asarray(
                    np.load(cn_dir / "active_mask.npy", mmap_mode="r")[i0], dtype=np.bool_
                ),
                target_valid_mask=np.asarray(
                    np.load(cn_dir / "target_valid_mask.npy", mmap_mode="r")[i0], dtype=np.bool_
                ),
                target_y=np.asarray(
                    np.load(cn_dir / "target_y.npy", mmap_mode="r")[i0], dtype=np.float64
                ),
                fx_avail_days=fx_days_np,
                fx_cny_per_usd=fx_vals_np,
                tickers=cn_tickers,
            )
    cn_ma_idx = np.flatnonzero((cn_ep >= 14614) & (cn_ep <= DS2_DEV_END_DAY))
    cn_sel = cn_ma_idx[::80]
    cn_ep_sel = np.asarray(cn_ep[cn_sel], dtype=np.int64)
    cn_op = np.asarray(np.load(cn_dir / "open_adj.npy", mmap_mode="r")[cn_sel], dtype=np.float64)
    cn_hi = np.asarray(np.load(cn_dir / "high_adj.npy", mmap_mode="r")[cn_sel], dtype=np.float64)
    cn_lo = np.asarray(np.load(cn_dir / "low_adj.npy", mmap_mode="r")[cn_sel], dtype=np.float64)
    cn_cl = np.asarray(np.load(cn_dir / "close_adj.npy", mmap_mode="r")[cn_sel], dtype=np.float64)
    cn_adv_cny = np.asarray(
        np.load(cn_dir / "adv_usd.npy", mmap_mode="r")[cn_sel], dtype=np.float64
    )
    cn_act = np.asarray(np.load(cn_dir / "active_mask.npy", mmap_mode="r")[cn_sel], dtype=np.bool_)
    cn_tv = np.asarray(
        np.load(cn_dir / "target_valid_mask.npy", mmap_mode="r")[cn_sel], dtype=np.bool_
    )
    cn_ty = np.asarray(np.load(cn_dir / "target_y.npy", mmap_mode="r")[cn_sel], dtype=np.float64)
    cn_pur = w5e.apply_cn_ds2_surgical_purification_fp64(
        session_epochs=cn_ep_sel,
        open_adj=cn_op,
        high_adj=cn_hi,
        low_adj=cn_lo,
        close_adj=cn_cl,
        adv_cny=cn_adv_cny,
        active_mask=cn_act,
        target_valid_mask=cn_tv,
        target_y=cn_ty,
        fx_avail_days=fx_days_np,
        fx_cny_per_usd=fx_vals_np,
        tickers=cn_tickers,
    )
    # 100% of CN tickers MUST be canonical FM-8 == 35
    assert set(np.unique(cn_pur.fm8_partition_ids).tolist()) == {35}
    # Verify PIT FX conversion ratio ~6.0-7.2x across sampled 2010..2020 sessions
    assert bool(np.all((cn_pur.fx_cny_per_usd >= 5.9) & (cn_pur.fx_cny_per_usd <= 7.3)))
    cn_mask = cn_act & cn_tv & (cn_adv_cny > 0.0)
    r_c, c_c = np.nonzero(cn_mask)
    assert r_c.size > 10_000
    ratios = cn_adv_cny[r_c, c_c] / np.maximum(cn_pur.adv_usd_true[r_c, c_c], 1e-12)
    assert float(ratios.min()) >= 5.9 and float(ratios.max()) <= 7.3
    df_cn = pl.DataFrame(
        {
            "epoch_day": cn_ep_sel[r_c],
            "open": cn_op[r_c, c_c],
            "high": cn_hi[r_c, c_c],
            "low": cn_lo[r_c, c_c],
            "close": cn_cl[r_c, c_c],
            "adv_usd": cn_pur.adv_usd_true[r_c, c_c],
            "fm8": cn_pur.fm8_partition_ids[c_c].astype(np.int64),
        }
    )
    _ohlcv_schema([35], min_day=DS2_TRAIN_START_DAY).validate(df_cn)

    # 3D. Live Mode-A CRYPTO modern chunk_00000 (strictly <= 18627, legal FM-8 in {52, 53})
    cry_c0 = SEALED_ROOT / "dataset_v14_complete/store/CRYPTO/modern/chunk_00000"
    cry_days = np.load(cry_c0 / "day_int.npy", mmap_mode="r").reshape(-1)
    cry_ma = np.flatnonzero((cry_days >= DS2_TRAIN_START_DAY) & (cry_days <= DS2_DEV_END_DAY))
    assert cry_ma.size > 1000
    cry_aids = np.asarray(
        np.load(cry_c0 / "asset_ids.npy", mmap_mode="r")[cry_ma], dtype=np.int64
    ).reshape(-1)
    cry_px_feat = np.asarray(
        np.load(cry_c0 / "prices.npy", mmap_mode="r")[cry_ma], dtype=np.float64
    )
    cry_px_raw = np.asarray(
        np.load(cry_c0 / "price_raw.npy", mmap_mode="r")[cry_ma], dtype=np.float64
    ).reshape(-1)
    cry_adv = np.asarray(
        np.load(cry_c0 / "adv_usd.npy", mmap_mode="r")[cry_ma], dtype=np.float64
    ).reshape(-1)
    assert bool(np.all(np.isfinite(cry_px_feat)))
    cry_fm8 = w5e.classify_crypto_fm8_52_53(cry_aids)
    df_cry = pl.DataFrame(
        {
            "epoch_day": np.asarray(cry_days[cry_ma], dtype=np.int64),
            "price_raw": cry_px_raw,
            "adv_usd": np.nan_to_num(cry_adv, nan=0.0),
            "fm8": cry_fm8.astype(np.int64),
        }
    )
    pa_pl.DataFrameSchema(
        {
            "epoch_day": pa_pl.Column(
                pl.Int64,
                checks=[pa_pl.Check.ge(DS2_TRAIN_START_DAY), pa_pl.Check.le(DS2_DEV_END_DAY)],
            ),
            "price_raw": pa_pl.Column(pl.Float64, checks=[pa_pl.Check.gt(0.0)]),
            "adv_usd": pa_pl.Column(pl.Float64, checks=[pa_pl.Check.ge(0.0)]),
            "fm8": pa_pl.Column(pl.Int64, checks=[pa_pl.Check.isin([52, 53])]),
        }
    ).validate(df_cry)

    # 3E. Live Mode-A DS1 Century US chunk_00000 (5,923 sessions <= 13148; 400,021 CSR rows)
    ds1_c0 = SEALED_ROOT / "century_purified/US/chunk_00000"
    ds1_days = np.asarray(np.load(ds1_c0 / "day_int.npy", mmap_mode="r"), dtype=np.int64).reshape(
        -1
    )
    ds1_aids = np.asarray(np.load(ds1_c0 / "asset_ids.npy", mmap_mode="r"), dtype=np.int64).reshape(
        -1
    )
    ds1_px_feat = np.asarray(np.load(ds1_c0 / "prices.npy", mmap_mode="r"), dtype=np.float64)
    ds1_tr = np.asarray(np.load(ds1_c0 / "target_returns.npy", mmap_mode="r"), dtype=np.float64)
    assert bool(np.all(np.isfinite(ds1_px_feat)))
    assert bool(np.all(np.isfinite(ds1_tr)))
    ds1_fm8 = w5e.classify_ds1_us_fm8_74(ds1_aids)
    assert int(ds1_days.max()) <= RESERVE_START_DAY - 1
    assert int(ds1_days.min()) >= MIN_MODE_A_DAY
    pa_pl.DataFrameSchema(
        {
            "epoch_day": pa_pl.Column(
                pl.Int64,
                checks=[pa_pl.Check.ge(MIN_MODE_A_DAY), pa_pl.Check.le(RESERVE_START_DAY - 1)],
            ),
        }
    ).validate(pl.DataFrame({"epoch_day": ds1_days}))
    df_ds1_rows = pl.DataFrame(
        {
            "px_feat0": ds1_px_feat[:, 0],
            "target_ret0": ds1_tr[:, 0] if ds1_tr.ndim == 2 else ds1_tr.reshape(-1),
            "fm8": ds1_fm8.astype(np.int64),
        }
    )
    pa_pl.DataFrameSchema(
        {
            "px_feat0": pa_pl.Column(pl.Float64, nullable=False),
            "target_ret0": pa_pl.Column(pl.Float64, nullable=False),
            "fm8": pa_pl.Column(pl.Int64, checks=[pa_pl.Check.isin([17, 18, 22, 23])]),
        }
    ).validate(df_ds1_rows)


# ===========================================================================
# BLOCK 4 — External Mathematical Reference Oracles (scoringrules/arch/clarabel)
# ===========================================================================


def test_block4_oracle_scoringrules_vs_wave3n_energy_score_and_wave5b_crps() -> None:
    """Cross-check Wave 3N MultivariatePreRankEnergyScore3N & Wave 5B/3J CRPS vs scoringrules."""
    rng = np.random.default_rng(2026)
    b, n_a, k_scen, h_len = 3, 5, 12, 4
    scen_np = rng.normal(0.0, 0.05, size=(b, n_a, k_scen, h_len))
    targ_np = rng.normal(0.0, 0.05, size=(b, n_a, h_len))
    sig_np = np.ones((b, n_a), dtype=np.float64)
    fm8_t = torch.full((b, n_a), 17, dtype=torch.int64)

    # 1. Wave 3N MultivariatePreRankEnergyScore3N (scales each horizon by sigma * sqrt(h_m)!)
    sqrt_h = np.sqrt(np.array([1.0, 5.0, 21.0, 63.0], dtype=np.float64))
    targ_scaled = targ_np / sqrt_h[None, None, :]
    scen_scaled = scen_np / sqrt_h[None, None, None, :]
    for est in ("fair", "nrg"):
        mod = w3n.MultivariatePreRankEnergyScore3N(
            horizons=(1, 5, 21, 63), estimator=est, w_prerank=0.0, enabled=True
        )
        out = mod(
            torch.tensor(scen_np, dtype=torch.float64),
            torch.tensor(targ_np, dtype=torch.float64),
            torch.tensor(sig_np, dtype=torch.float64),
            fm8_t,
        )
        # scoringrules.es_ensemble expects obs [..., H], fct [..., M, H] (m_axis=-2, v_axis=-1)
        ref_es = scoringrules.es_ensemble(
            targ_scaled, scen_scaled, m_axis=-2, v_axis=-1, estimator=est
        )
        ref_mean = float(np.mean(ref_es))
        got_es = float(out["energy_mh"].item())
        assert abs(got_es - ref_mean) < 1e-12, f"EnergyScore({est}) diff: {got_es} vs {ref_mean}"

    # 2. Wave 3J energy_score_fp64 vs scoringrules.es_ensemble
    es_3j = w3j.energy_score_fp64(
        torch.tensor(scen_np, dtype=torch.float64),
        torch.tensor(targ_np, dtype=torch.float64),
        estimator="fair",
    ).numpy()
    ref_fair = scoringrules.es_ensemble(targ_np, scen_np, m_axis=-2, v_axis=-1, estimator="fair")
    assert float(np.max(np.abs(es_3j - ref_fair))) < 1e-12

    # 3. Wave 5B compute_crps_gaussian_fp64_5b & Wave 3J gaussian_crps vs scoringrules.crps_normal
    y_c = rng.normal(0.0, 2.0, size=(200,))
    mu_c = rng.normal(0.0, 1.5, size=(200,))
    sig_c = np.exp(rng.uniform(-4.0, 1.5, size=(200,)))
    ref_crps = np.asarray(scoringrules.crps_normal(y_c, mu_c, sig_c), dtype=np.float64)
    got_5b = w5b.compute_crps_gaussian_fp64_5b(y_c, mu_c, sig_c)
    got_3j = w3j.gaussian_crps_fp64(
        torch.tensor(mu_c, dtype=torch.float64),
        torch.tensor(sig_c, dtype=torch.float64),
        torch.tensor(y_c, dtype=torch.float64),
    ).numpy()
    assert float(np.max(np.abs(got_5b - ref_crps))) < 1e-12
    assert float(np.max(np.abs(got_3j - ref_crps))) < 1e-12


def test_block4_oracle_arch_statsmodels_scipy_vs_newey_west_hac_and_vol() -> None:
    """Cross-check Newey-West HAC vs statsmodels/scipy & GARCH(1,1) vol/CRPS via arch."""
    rng = np.random.default_rng(777)
    n = 400
    # Generate strongly autocorrelated AR(1) series (rho=0.65)
    eps = rng.normal(0.0, 0.02, size=n)
    x = np.empty(n, dtype=np.float64)
    x[0] = eps[0]
    for i in range(1, n):
        x[i] = 0.002 + 0.65 * x[i - 1] + eps[i]

    lag = 5
    # Reference statsmodels OLS intercept-only model with Bartlett HAC covariance
    ols_res = sm.OLS(x, np.ones((n, 1), dtype=np.float64)).fit()
    # statsmodels cov_hac(use_correction=False) yields var(mean) = Omega_n / n
    cov_nocorr = sm.stats.sandwich_covariance.cov_hac(ols_res, nlags=lag, use_correction=False)
    se_ref_w4d = math.sqrt(float(cov_nocorr[0, 0]))
    mu_ref = float(np.mean(x))
    t_ref_w4d = mu_ref / se_ref_w4d

    # 1. Cross-check Wave 4D _newey_west_hac_tstat_fp64 (exact < 1e-12!)
    mu_4d, se_4d, t_4d = w4d._newey_west_hac_tstat_fp64(x, lag=lag)
    assert abs(mu_4d - mu_ref) < 1e-14
    assert abs(se_4d - se_ref_w4d) < 1e-12
    assert abs(t_4d - t_ref_w4d) < 1e-11

    # 2. Cross-check zero_noise_purifier.newey_west_hac_mean_test_fp64 (n/(n-1) DoF)
    cov_corr = sm.stats.sandwich_covariance.cov_hac(ols_res, nlags=lag, use_correction=True)
    se_ref_znp = math.sqrt(float(cov_corr[0, 0]))
    t_ref_znp = mu_ref / se_ref_znp
    p_ref_znp = float(2.0 * scipy_stats.t.sf(abs(t_ref_znp), df=n - 1))

    mu_z, std_z, se_z, t_z, p_z = znp.newey_west_hac_mean_test_fp64(x, maxlags=lag)
    assert abs(mu_z - mu_ref) < 1e-14
    assert abs(std_z - float(np.std(x, ddof=1))) < 1e-14
    assert abs(se_z - se_ref_znp) < 1e-12
    assert abs(t_z - t_ref_znp) < 1e-11
    assert abs(p_z - p_ref_znp) < 1e-12

    # 3. Cross-check arch GARCH(1,1) conditional vol vs homoskedastic baseline via Wave 5B CRPS
    n_g = 900
    omega_t, alpha_t, beta_t = 0.05, 0.12, 0.83
    r_g = np.zeros(n_g, dtype=np.float64)
    sig2_true = np.zeros(n_g, dtype=np.float64)
    sig2_true[0] = omega_t / (1.0 - alpha_t - beta_t)
    z_g = rng.normal(0.0, 1.0, size=n_g)
    for t in range(1, n_g):
        sig2_true[t] = omega_t + alpha_t * (r_g[t - 1] ** 2) + beta_t * sig2_true[t - 1]
        r_g[t] = math.sqrt(sig2_true[t]) * z_g[t]

    am = arch.arch_model(r_g, mean="Zero", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
    fit = am.fit(disp="off", show_warning=False)
    cond_vol = np.asarray(fit.conditional_volatility, dtype=np.float64)
    true_vol = np.sqrt(sig2_true)
    # GARCH(1,1) conditional vol must strongly correlate with true latent vol (r > 0.90)
    corr_vol = float(scipy_stats.pearsonr(cond_vol[50:], true_vol[50:]).statistic)
    assert corr_vol > 0.90, f"arch GARCH(1,1) vol correlation too low: {corr_vol}"
    # Conditional GARCH vol must strictly improve Wave 5B CRPS over constant homoskedastic vol
    mu_zero = np.zeros_like(r_g[50:])
    crps_garch = float(np.mean(w5b.compute_crps_gaussian_fp64_5b(r_g[50:], mu_zero, cond_vol[50:])))
    crps_homo = float(
        np.mean(
            w5b.compute_crps_gaussian_fp64_5b(
                r_g[50:], mu_zero, np.full_like(r_g[50:], float(np.std(r_g[50:])))
            )
        )
    )
    assert crps_garch < crps_homo


def test_block4_oracle_clarabel_qp_vs_wave4d_wave4e_wave4f_kkt_projection() -> None:
    """Cross-check Wave 4D, Wave 4E, & Wave 4F KKT projections vs Clarabel convex QP (< 1e-6)."""
    rng = np.random.default_rng(1337)
    accel = _get_shared_w4c_accel()

    scenarios = [
        ("US_DN_ACTIVE_GROSS_TIGHT", True, 0.70, False),
        ("US_DN_WITH_FROZEN_HALT", True, 0.85, True),
        ("CN_LONG_ONLY_GROSS_TIGHT", False, 0.65, False),
        ("CN_LONG_ONLY_WITH_FROZEN_HALT", False, 0.80, True),
    ]
    for lbl, is_dn, eff_cap, with_frozen in scenarios:
        n = 8
        r_base = rng.normal(0.0, 0.08, size=n)
        h_diag = rng.uniform(1.5, 5.0, size=n)
        w_prev = rng.normal(0.0, 0.05, size=n) if is_dn else rng.uniform(0.01, 0.08, size=n)
        if is_dn:
            w_prev -= float(np.mean(w_prev))
        c1 = rng.uniform(0.002, 0.015, size=n)
        frozen = np.zeros(n, dtype=np.bool_)
        if with_frozen:
            frozen[0] = True
            frozen[3] = True
            if is_dn:
                w_prev[0] = 0.06
                w_prev[3] = -0.04
        lo = np.where(frozen, w_prev, -0.22 if is_dn else 0.0)
        hi = np.where(frozen, w_prev, 0.22)

        # 1. Clarabel gold-standard convex QP oracle
        w_ref = _solve_clarabel_l1_l2_box_qp(
            r_base, h_diag, w_prev, c1, lo, hi, frozen, eff_cap=eff_cap, is_dn=is_dn
        )

        # 2. Wave 4D C++20 native KKT bridge (_solve_kkt_with_bridge)
        w_4d, nu_4d, mu_4d = w4d._solve_kkt_with_bridge(
            accel,
            r_base,
            h_diag,
            w_prev,
            c1,
            lo,
            hi,
            frozen,
            eff_cap=eff_cap,
            max_abs_w=0.22,
            dual_tol=1e-12,
            is_dn_solve=is_dn,
        )
        err_4d = float(np.max(np.abs(w_4d - w_ref)))
        assert err_4d < 1e-6, f"Wave 4D vs Clarabel mismatch [{lbl}]: max_abs={err_4d:.3e}"
        kkt_4d = w4d.verify_kkt_optimality_residual_fp64(
            r_base,
            h_diag,
            w_prev,
            c1,
            lo,
            hi,
            frozen,
            w_4d,
            nu_4d,
            mu_4d,
            eff_cap=eff_cap,
            is_dn_solve=is_dn,
        )
        assert float(kkt_4d["max_kkt_residual"]) < 1e-6

        # 3. Wave 4E differentiable_kkt_projection_4e
        w_4e_t, nu_4e_t, mu_4e_t = w4e.differentiable_kkt_projection_4e(
            torch.tensor(r_base[None, :], dtype=torch.float64),
            torch.tensor(h_diag[None, :], dtype=torch.float64),
            torch.tensor(w_prev[None, :], dtype=torch.float64),
            torch.tensor(c1[None, :], dtype=torch.float64),
            torch.tensor(lo[None, :], dtype=torch.float64),
            torch.tensor(hi[None, :], dtype=torch.float64),
            torch.tensor(frozen[None, :], dtype=torch.bool),
            torch.tensor([eff_cap], dtype=torch.float64),
            torch.tensor([is_dn], dtype=torch.bool),
        )
        w_4e = w_4e_t[0].numpy()
        err_4e = float(np.max(np.abs(w_4e - w_ref)))
        assert err_4e < 1e-6, f"Wave 4E vs Clarabel mismatch [{lbl}]: max_abs={err_4e:.3e}"
        kkt_4e = w4e.verify_kkt_optimality_4e_fp64(
            r_base,
            h_diag,
            w_prev,
            c1,
            lo,
            hi,
            frozen,
            w_4e,
            float(nu_4e_t[0].item()),
            float(mu_4e_t[0].item()),
            eff_cap=eff_cap,
            is_dn_solve=is_dn,
        )
        assert float(kkt_4e["max_kkt_residual"]) < 1e-6

        # 4. Wave 4 / Wave 4F legal projection (c1=0, h=1 -> exact Euclidean projection!)
        if not with_frozen:
            h_id = np.ones(n, dtype=np.float64)
            c1_zero = np.zeros(n, dtype=np.float64)
            w_ref_euc = _solve_clarabel_l1_l2_box_qp(
                r_base, h_id, w_prev, c1_zero, lo, hi, frozen, eff_cap=eff_cap, is_dn=is_dn
            )
            w_proj = w4.project_weights_legal_exact(
                r_base,
                w_live=w_prev,
                frozen_mask=frozen,
                lo_bound=lo,
                hi_bound=hi,
                gross_cap=eff_cap,
                portfolio_mode="dollar_neutral" if is_dn else "long_only",
            )
            err_proj = float(np.max(np.abs(w_proj - w_ref_euc)))
            assert err_proj < 1e-6, f"Wave 4/4F projection vs Clarabel [{lbl}]: {err_proj:.3e}"


# ===========================================================================
# BLOCK 5 — AST + ripgrep Structural Invariants Across ALL 14 Promoted Files
# ===========================================================================


def test_block5_structural_invariants_ast_and_rg_across_14_promoted_files() -> None:
    """Enforce 0 bare asserts, strict JSON, 0 FP16/BF16/TF32-on, 0 atomics, 0 /home/ code."""
    bare_asserts: list[tuple[str, int]] = []
    json_violations: list[tuple[str, int, str]] = []
    low_prec_violations: list[tuple[str, int, str]] = []
    atomic_violations: list[tuple[str, int, str]] = []
    tf32_true_violations: list[tuple[str, int, str]] = []
    exec_home_literals: list[tuple[str, int, str]] = []

    for rel in PROMOTED_14_FILES:
        path = REPO_ROOT / rel
        assert path.is_file(), f"Missing promoted file: {path}"
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)

        # Collect docstring constant node IDs so docstrings are separated from executable code
        docstring_ids: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    docstring_ids.add(id(node.body[0].value))

        # Parent map to distinguish defensive `dtype == np.dtype(np.float16)` guards from casts
        parent_map: dict[int, ast.AST] = {}
        for p_node in ast.walk(tree):
            for child in ast.iter_child_nodes(p_node):
                parent_map[id(child)] = p_node

        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                bare_asserts.append((rel, node.lineno))
            elif isinstance(node, ast.Call):
                fn = node.func
                attr = (
                    fn.attr
                    if isinstance(fn, ast.Attribute)
                    else (fn.id if isinstance(fn, ast.Name) else "")
                )
                if (
                    isinstance(fn, ast.Attribute)
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id == "json"
                ):
                    kws = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                    if attr in ("dump", "dumps"):
                        an = kws.get("allow_nan")
                        if not (isinstance(an, ast.Constant) and an.value is False):
                            json_violations.append(
                                (rel, node.lineno, f"json.{attr} missing allow_nan=False")
                            )
                    elif attr in ("load", "loads"):
                        if "parse_constant" not in kws:
                            json_violations.append(
                                (rel, node.lineno, f"json.{attr} missing parse_constant")
                            )
                if attr in ("half", "bfloat16"):
                    low_prec_violations.append((rel, node.lineno, f".{attr}()"))
                if attr in ("scatter_add_", "index_add_"):
                    atomic_violations.append((rel, node.lineno, f".{attr}()"))
            elif isinstance(node, ast.Attribute):
                if node.attr in ("float16", "bfloat16"):
                    # Allow ONLY fail-closed `#1934` rejection guards inside an `if ...: raise ...`:
                    #   (1) `arr.dtype == np.dtype(np.float16)`
                    #   (2) `isinstance(val, np.float16)`
                    #   (3) `t.dtype in (torch.float16, torch.bfloat16)`
                    anc = parent_map.get(id(node))
                    anc2 = parent_map.get(id(anc)) if anc is not None else None
                    # Walk up to enclosing `ast.If` (if any) and verify its body strictly raises!
                    enclosing_if: ast.If | None = None
                    cur_n: ast.AST | None = anc
                    while cur_n is not None:
                        if isinstance(cur_n, ast.If):
                            enclosing_if = cur_n
                            break
                        cur_n = parent_map.get(id(cur_n))
                    if_raises_closed = (
                        enclosing_if is not None
                        and bool(enclosing_if.body)
                        and isinstance(enclosing_if.body[0], ast.Raise)
                    )
                    is_defensive_np_f16_cmp = (
                        node.attr == "float16"
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "np"
                        and isinstance(anc, ast.Call)
                        and isinstance(anc2, ast.Compare)
                    )
                    is_defensive_isinstance_np_f16 = (
                        if_raises_closed
                        and node.attr == "float16"
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "np"
                        and isinstance(anc, ast.Call)
                        and isinstance(anc.func, ast.Name)
                        and anc.func.id == "isinstance"
                    )
                    is_defensive_torch_dtype_in = (
                        if_raises_closed
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "torch"
                        and isinstance(anc, ast.Tuple)
                        and isinstance(anc2, ast.Compare)
                        and any(isinstance(op, (ast.In, ast.NotIn)) for op in anc2.ops)
                    )
                    if not (
                        is_defensive_np_f16_cmp
                        or is_defensive_isinstance_np_f16
                        or is_defensive_torch_dtype_in
                    ):
                        low_prec_violations.append((rel, node.lineno, f".{node.attr}"))
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Attribute) and tgt.attr == "allow_tf32":
                        if not (isinstance(node.value, ast.Constant) and node.value.value is False):
                            tf32_true_violations.append((rel, node.lineno, "allow_tf32 != False"))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) not in docstring_ids and re.search(r"/home/(gonzalo|gpic)", node.value):
                    exec_home_literals.append((rel, node.lineno, node.value))

    assert bare_asserts == [], f"Bare asserts found: {bare_asserts}"
    assert json_violations == [], f"Unhardened JSON calls: {json_violations}"
    assert low_prec_violations == [], f"Low-precision FP16/BF16 usages: {low_prec_violations}"
    assert atomic_violations == [], f"Non-deterministic GPU atomics: {atomic_violations}"
    assert tf32_true_violations == [], f"TF32 enabled violations: {tf32_true_violations}"
    assert exec_home_literals == [], (
        f"Hardcoded /home/ literals in executable code: {exec_home_literals}"
    )

    # Verify ripgrep confirms 0 bare asserts & 0 scatter_add_/index_add_ across all 14 files
    rg_bin = shutil.which("rg")
    assert rg_bin is not None, "ripgrep (rg) must be installed"
    rg_paths = [str(REPO_ROOT / rel) for rel in PROMOTED_14_FILES]
    r_assert = subprocess.run(
        [rg_bin, "-n", r"^\s*assert\b", *rg_paths], capture_output=True, text=True
    )
    assert r_assert.returncode == 1 and r_assert.stdout.strip() == ""
    r_atom = subprocess.run(
        [rg_bin, "-n", r"\.(scatter_add_|index_add_)\(", *rg_paths], capture_output=True, text=True
    )
    assert r_atom.returncode == 1 and r_atom.stdout.strip() == ""

    # Verify `#419` standalone family isolation fires fail-closed across ALL 7 family-aware modules
    class _HostF2(torch.nn.Module):
        family_id = "F2"
        family = "F2"

        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Linear(4, 4, dtype=torch.float32)

    with pytest.raises(w3m.Wave3MFamilyError):
        w3m.attach_wave3m_upgrade(_HostF2(), "F1")
    with pytest.raises(w3n.Wave3NFamilyError):
        w3n.attach_wave3n_frontier_engine(_HostF2(), family_id="F1")
    with pytest.raises(w4e.Wave4ESealError):
        w4e.attach_wave4e_neural_rl(_HostF2(), w4e.Wave4EConfig(family="F1"))
    with pytest.raises(w4f.Wave4FSealError):
        w4f.attach_wave4f_arena(_HostF2(), w4f.Wave4FConfig(family="F1"))
    with pytest.raises(w5b.Wave5BFamilyIsolationError):
        w5b.validate_model_family_419_5b(_HostF2(), "F1")
    with pytest.raises(w5c.Wave5CFamilyIsolationError):
        w5c.validate_model_family_419_5c(_HostF2(), "F1")
    with pytest.raises(w5d.Wave5DSealError):
        w5d.validate_standalone_family_5d("F1", model=_HostF2())

    # Verify live `#1934` fail-closed FP16/BF16 rejection on Wave 3F rescue & 10-TF adapter guards
    with pytest.raises(w3fd.V155DataRescueError, match="float16"):
        w3fd.rescue_unclipped_labels_v155(
            "US",
            np.arange(17_000, 17_006, dtype=np.int64),
            np.ones((6, 2), dtype=np.float16),
            np.ones((6, 2), dtype=np.float64),
            np.ones((6, 2), dtype=np.bool_),
            np.zeros((6, 2), dtype=np.float64),
            np.ones((6, 2), dtype=np.bool_),
        )
    for bad_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(TypeError, match="half/bf16"):
            i10tf._validate_mask_array(torch.ones((4,), dtype=bad_dt), "mask")

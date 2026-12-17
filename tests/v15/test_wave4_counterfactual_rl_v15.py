#!/usr/bin/env python3
"""Hostile CPU-only pytest suite for Wave 4 Pillar B (`wave4_counterfactual_rl_v15.py`).

Verifies ALL Lock 5 & Lock 6 invariants (`#844` + `#855` + `#867`):
  - Zero bare `assert`s & zero top-level `torch` imports in production module
  - Phase-0 seals (Mode B, EVAL, Reserve, MaskedArray, sub-FP32, non-int days, banned sources)
  - Lock 1 exact `OW2` root-dollar energy & dimensionless pre-trade GP overhang (`T5-AUD-01`)
  - All `14/14` RL contracts (`RL-W4-01..12`, `RL-W4-03b`, `RL-W4-07b`)
  - All `19/19` killable mutation invariants (`M01..M12` + `7/7` comparator accounting receipts)
  - End-to-end paired-branch counterfactual variance reduction (`>= 100x`), `4`-action `A1+`
    crash de-risking, `0-ULP` OFF parity across all `5/5` standalone families (`#419`),
    and exact `4`-branch streaming RAM budget at `N = 15,000`.
"""

from __future__ import annotations

import ast
import hashlib
import itertools
import math
import sys
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import mars_titan.v15.rl_worlds.wave4_counterfactual_rl_v15 as W4  # noqa: E402

MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/mars_titan/v15/rl_worlds/wave4_counterfactual_rl_v15.py"
)
VALID_SHA = hashlib.sha256(b"mars_titan_v15_wave4_ckpt_ok").hexdigest()
ALT_SHA = hashlib.sha256(b"mars_titan_v15_wave4_ckpt_mutated").hexdigest()


def _make_sample_decision_view(
    *,
    day_int: int = 17100,
    n_assets: int = 8,
    live_qty_micro: np.ndarray | None = None,
    active_pit_mask: np.ndarray | None = None,
    asof_tradable: np.ndarray | None = None,
    ow_perm_q32: np.ndarray | None = None,
    ow_trans_q32: np.ndarray | None = None,
    adv_usd: float = 5_000_000.0,
    nav_usd: float = 1_000_000.0,
    price_usd: float = 100.0,
) -> W4.DecisionViewV15:
    px_i64 = np.full((n_assets,), round(price_usd * W4.PRICE_TICK_SCALE), dtype=np.int64)
    adv_u = np.full((n_assets,), float(adv_usd), dtype=np.float64)
    adv_m = np.full(
        (n_assets,),
        round((adv_usd / price_usd) * W4.QTY_MICRO_SCALE),
        dtype=np.int64,
    )
    sig_q32 = np.full((n_assets,), round(0.02 * W4.Q32_ONE), dtype=np.int64)
    qty = (
        np.zeros((n_assets,), dtype=np.int64)
        if live_qty_micro is None
        else np.asarray(live_qty_micro, dtype=np.int64)
    )
    return W4.DecisionViewV15(
        day_int=day_int,
        asset_ids=np.arange(1, n_assets + 1, dtype=np.int64),
        prev_close_px_i64=px_i64,
        adv_usd_causal=adv_u,
        adv_micro_causal=adv_m,
        sigma_q32_causal=sig_q32,
        asof_tradable=(
            np.ones((n_assets,), dtype=bool) if asof_tradable is None else asof_tradable
        ),
        active_pit_mask=(
            np.ones((n_assets,), dtype=bool) if active_pit_mask is None else active_pit_mask
        ),
        live_qty_micro=qty,
        live_nav_femto=round(nav_usd * W4.FEMTO_SCALE),
        peak_nav_femto=round(nav_usd * W4.FEMTO_SCALE),
        margin_headroom=0.80,
        ow_perm_q32=(np.zeros((n_assets,), dtype=np.int64) if ow_perm_q32 is None else ow_perm_q32),
        ow_trans_q32=(
            np.zeros((n_assets,), dtype=np.int64) if ow_trans_q32 is None else ow_trans_q32
        ),
        edge_half_spread_rel=np.full((n_assets,), 0.0004, dtype=np.float64),
        stale_age_sessions=np.zeros((n_assets,), dtype=np.int64),
    )


def _make_sample_forecast_bundle(
    *,
    family: W4.FamilyCode = "F1",
    n_steps: int = 6,
    n_assets: int = 8,
    start_day: int = 17100,
    prov_sha: str = VALID_SHA,
    seed: int = 42,
) -> W4.FrozenForecastBundleV15:
    rng = np.random.default_rng(seed)
    days = [start_day + i for i in range(n_steps)]
    alphas = [rng.normal(0.001, 0.004, size=n_assets) for _ in range(n_steps)]
    sigmas = [np.full((n_assets,), 0.02, dtype=np.float64) for _ in range(n_steps)]
    quants = [np.stack([a - 0.03, a, a + 0.03], axis=-1).astype(np.float64) for a in alphas]
    epist = [np.full((n_assets,), 0.003, dtype=np.float64) for _ in range(n_steps)]
    fp_up = [np.full((n_assets,), 0.35, dtype=np.float64) for _ in range(n_steps)]
    fp_dn = [np.full((n_assets,), 0.25, dtype=np.float64) for _ in range(n_steps)]
    fp_sv = [np.full((n_assets,), 0.40, dtype=np.float64) for _ in range(n_steps)]
    return W4.make_frozen_forecast_bundle_v15(
        family=family,
        horizon_name="H_O2O",
        checkpoint_provenance_sha256=prov_sha,
        day_ints=days,
        alpha_seq=alphas,
        sigma_seq=sigmas,
        quantiles_seq=quants,
        epistemic_score_seq=epist,
        fp_up_seq=fp_up,
        fp_down_seq=fp_dn,
        fp_survive_seq=fp_sv,
    )


def _make_passing_stress_27() -> dict[tuple[int, int, int], dict[str, Any]]:
    cells: dict[tuple[int, int, int], dict[str, Any]] = {}
    for fm in W4.GATE_STRESS_FEES:
        for im in W4.GATE_STRESS_IMPACTS:
            for sm in W4.GATE_STRESS_SPREADS:
                cells[(fm, im, sm)] = {
                    "zero_physics_violations": True,
                    "ann_sharpe": 1.10 - 0.05 * (fm + im + sm),
                }
    return cells


def _bind_gate_evidence(
    kw: dict[str, Any],
    *,
    r_rl: np.ndarray | None = None,
    r_gp: np.ndarray | None = None,
    sr_trial_variance: float | None = None,
    rl_dominated_trials: bool = False,
) -> dict[str, Any]:
    """Bind ALL reported comparator summaries (SR, DD, ES05, DSR, PBO) to trajectories (`5.1`)."""
    if r_rl is not None:
        kw["rl_2x"]["step_returns"] = np.asarray(r_rl, dtype=np.float64)
    if r_gp is not None:
        kw["gp_2x"]["step_returns"] = np.asarray(r_gp, dtype=np.float64)
    if sr_trial_variance is not None:
        kw["stat_01_sr_trial_variance"] = sr_trial_variance
    rl = kw["rl_2x"]["step_returns"]
    gp = kw["gp_2x"]["step_returns"]
    var_tr = kw["stat_01_sr_trial_variance"]
    n_tg = kw["stat_01_n_trials_global"]
    for key, r in (("rl_2x", rl), ("gp_2x", gp)):
        kw[key].update(W4.compute_trajectory_risk_summary(r))
        kw[key]["ann_sharpe"] = W4.compute_annualized_sharpe(r)
    if (
        r_gp is not None
        or "step_returns" not in kw["det_wait_2x"]
        or len(kw["det_wait_2x"]["step_returns"]) != len(gp)
    ):
        kw["det_wait_2x"]["step_returns"] = gp.copy()
    if (
        r_gp is not None
        or "step_returns" not in kw["gp_3x"]
        or len(kw["gp_3x"]["step_returns"]) != len(gp)
    ):
        kw["gp_3x"]["step_returns"] = gp - 0.0001
    if (
        r_rl is not None
        or "step_returns" not in kw["rl_3x"]
        or len(kw["rl_3x"]["step_returns"]) != len(rl)
    ):
        kw["rl_3x"]["step_returns"] = rl - 0.0001
    for key in ("rl_3x", "gp_3x", "det_wait_2x"):
        kw[key]["ann_sharpe"] = W4.compute_annualized_sharpe(kw[key]["step_returns"])
    for key, r in (("stat_01_dsr_net", rl), ("stat_01_dsr_active", rl - gp)):
        kw[key] = W4.compute_deflated_sharpe_ratio(
            r, n_trials=n_tg, sr_trial_variance=var_tr, require_deflation=True
        )["dsr"]
    mat = np.column_stack([rl, gp, gp - 0.001, gp + 0.0005, gp + 0.001, 0.5 * (rl + gp)])
    if rl_dominated_trials:
        mat = np.column_stack([rl, rl - 0.0005, rl - 0.001, rl - 0.002, rl - 0.003, rl - 0.004])
    kw["stat_02_trial_returns_matrix"] = mat
    kw["stat_02_pbo"] = W4.compute_cpcv_pbo(mat, n_blocks=8, k_test_blocks=2, purge_sessions=7)[
        "pbo"
    ]
    return kw


def _make_passing_gate_kwargs(family: W4.FamilyCode = "F1") -> dict[str, Any]:
    t_len = 160
    rng = np.random.default_rng(7)
    r_gp = rng.normal(0.0008, 0.006, size=t_len)
    r_rl = r_gp + 0.002 + rng.normal(0.0, 0.0005, size=t_len)
    recipe = W4.Wave4ActionSpecV15(family=family).recipe_sha256()
    ckpt_keys = [
        "model_state_dict",
        "decoupled_head_state_dict",
        "f5_tabm_head_state_dict",
        "fp_head_b_state_dict",
    ]
    ckpt_digests = {k: hashlib.sha256(f"{family}:{k}".encode()).hexdigest() for k in ckpt_keys}
    bnd = _make_sample_forecast_bundle(family=family)
    xor_ok = W4.compute_7channel_bitwise_xor(bnd, bnd)
    ckpt_ok = W4.validate_checkpoint_restore_manifest(
        ckpt_keys, ckpt_keys, family=family, state_digests_sha256=ckpt_digests
    )
    gross = np.full((756,), 0.75, dtype=np.float64)
    disc_fill = np.zeros((756,), dtype=bool)
    disc_fill[::4] = True  # 189/756 >> 76/756
    entry_ok = W4.evaluate_entry_01_discretionary(gross, disc_fill)
    ident = {"family": family, "recipe_sha256": recipe}
    kw: dict[str, Any] = {
        "family": family,
        "rl_1x": {**ident, "all_0_femto_verified": True},
        "rl_2x": {**ident, "step_returns": r_rl, "all_0_femto_verified": True},
        "rl_3x": {**ident, "step_returns": r_rl - 0.0003, "all_0_femto_verified": True},
        "gp_2x": {**ident, "step_returns": r_gp, "all_0_femto_verified": True},
        "gp_3x": {**ident, "step_returns": r_gp - 0.0002, "all_0_femto_verified": True},
        "det_wait_2x": {**ident, "step_returns": r_gp.copy(), "all_0_femto_verified": True},
        "gp01_v2": {
            **ident,
            "gp01_v2_pass": True,
            "material_h_frozen_lcb_gt_0": True,
            "all_0_femto_verified": True,
        },
        "forecast_xor": xor_ok,
        "checkpoint_manifest": ckpt_ok,
        "expected_checkpoint_keys": list(ckpt_keys),
        "expected_recipe_sha256": recipe,
        "stat_01_n_trials_within": 2,
        "stat_01_n_trials_global": 5,
        "stat_01_sr_trial_variance": 0.001,
        "stress_01": W4.evaluate_stress_01_27cell(_make_passing_stress_27()),
        "crash_01": {
            "extra_bankruptcies_vs_gp": 0,
            "survival_ok": True,
            "sample_sufficient": True,
        },
        "entry_01": entry_ok,
        "state_action_mismatches": 0,
        "hidden_sync_violations": 0,
        "step_sha256_verified": True,
    }
    return _bind_gate_evidence(kw)


def test_hygiene_zero_bare_asserts_and_zero_torch_imports() -> None:
    """Verify production module has 0 bare `assert`s and 0 top-level `torch` imports."""
    src = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Found bare asserts at lines {bare_asserts}"
    torch_imports = [
        n.lineno
        for n in ast.walk(tree)
        if (
            isinstance(n, ast.Import)
            and any(alias.name == "torch" or alias.name.startswith("torch.") for alias in n.names)
        )
        or (isinstance(n, ast.ImportFrom) and (n.module or "").startswith("torch"))
    ]
    assert torch_imports == [], f"Forbidden torch imports at lines {torch_imports}"
    import subprocess

    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys; sys.path.insert(0, "
            + repr(repo_src)
            + "); import mars_titan.v15.rl_worlds.wave4_counterfactual_rl_v15; "
            + "assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Pure-NumPy subprocess check failed: {proc.stderr}"


def test_phase0_seals_reject_mode_b_eval_reserve_masked_and_sub_fp32() -> None:
    """Verify `P0-01`, `#1934`, `M13`, `M15`, uint64 wrap, bool-list, & source traversal seals."""
    # M13: assert distinct Mode B, EVAL, Reserve, DS1 floor, and non-disableable seals!
    with pytest.raises(W4.Wave4SealViolationError, match="MODE_B_DAY_DETECTED"):
        W4.validate_epoch_days_sealed(np.array([17000, 19723], dtype=np.int64))
    with pytest.raises(W4.Wave4SealViolationError, match="EVAL_SEAL_VIOLATION"):
        W4.validate_epoch_days_sealed(np.array([18627, 18628], dtype=np.int64))
    with pytest.raises(W4.Wave4SealViolationError, match="RESERVE_2006_2009_DAY_DETECTED"):
        W4.validate_epoch_days_sealed(np.array([13148, 13149], dtype=np.int64))
    with pytest.raises(W4.Wave4SealViolationError, match="RESERVE_2006_2009_DAY_DETECTED"):
        W4.validate_epoch_days_sealed(np.array([14609, 14610], dtype=np.int64))
    with pytest.raises(W4.Wave4SealViolationError, match="DISCOVERY_SEALS_REQUIRED"):
        W4.validate_epoch_days_sealed(np.array([14000], dtype=np.int64), forbid_reserve=False)
    with pytest.raises(W4.Wave4SealViolationError, match="EPOCH_DAY_BELOW_DS1_FLOOR"):
        W4.validate_epoch_days_sealed(np.array([-16072], dtype=np.int64))
    with pytest.raises(W4.Wave4SealViolationError, match="EPOCH_DAY_BELOW_DS1_FLOOR"):
        W4.validate_epoch_days_sealed(np.array([-999999], dtype=np.int64))

    # Unsigned uint64 / big-endian `>u8` wraparound (`2**64 - 1 -> -1`) blocked BEFORE int64 cast!
    with pytest.raises(OverflowError, match="UINT_INT64_OVERFLOW"):
        W4.validate_strict_int_array(np.array([2**64 - 1], dtype=np.uint64), name="u64_wrap")
    with pytest.raises(OverflowError, match="UINT_INT64_OVERFLOW"):
        W4.validate_strict_int_array(np.array([2**64 - 1], dtype=">u8"), name="be_u64_wrap")
    with pytest.raises(W4.Wave4SealViolationError, match="MODE_B_DAY_DETECTED_UINT_OVERFLOW"):
        W4.validate_epoch_days_sealed(np.array([2**64 - 1], dtype=">u8"))

    # Mixed Python bool list `[True, 17000]` rejected BEFORE `np.asarray` upcast!
    with pytest.raises(TypeError, match="BOOL_FORBIDDEN"):
        W4.validate_strict_int_array([True, 17000], name="mixed_bool_int")
    with pytest.raises(TypeError, match="BOOL_FORBIDDEN"):
        W4.validate_strict_fp32_fp64_array([True, 1.0], name="mixed_bool_fp")

    # M15: CLEAN valid finite `MaskedArray` rejected across ALL 3 validators + epoch seal!
    clean_ma_int = np.ma.masked_array([17000, 17001], mask=[False, False], dtype=np.int64)
    clean_ma_fp = np.ma.masked_array([1.0, 2.0], mask=[False, False], dtype=np.float64)
    clean_ma_bool = np.ma.masked_array([True, False], mask=[False, False], dtype=bool)
    with pytest.raises(W4.Wave4SealViolationError, match="MASKED_ARRAY_FORBIDDEN"):
        W4.validate_epoch_days_sealed(clean_ma_int)
    with pytest.raises(W4.Wave4SealViolationError, match="MASKED_ARRAY_FORBIDDEN"):
        W4.validate_strict_int_array(clean_ma_int, name="clean_ma_int")
    with pytest.raises(W4.Wave4SealViolationError, match="MASKED_ARRAY_FORBIDDEN"):
        W4.validate_strict_fp32_fp64_array(clean_ma_fp, name="clean_ma_fp")
    with pytest.raises(W4.Wave4SealViolationError, match="MASKED_ARRAY_FORBIDDEN"):
        W4.validate_strict_bool_array(clean_ma_bool, name="clean_ma_bool")

    # Strict `#1934` IEEE-754 FP32/FP64 ONLY (rejects fp16, int64, uint8, complex64, bool)!
    with pytest.raises(TypeError):
        W4.validate_epoch_days_sealed(np.array([17000.0, 17001.0], dtype=np.float64))
    for bad_arr in (
        np.array([1.0], dtype=np.float16),
        np.array([1], dtype=np.int64),
        np.array([1], dtype=np.uint8),
        np.array([1.0 + 0j], dtype=np.complex64),
    ):
        with pytest.raises(TypeError, match="STRICT_FP32_FP64_DTYPE_REQUIRED"):
            W4.validate_strict_fp32_fp64_array(bad_arr, name="bad_fp")

    # Separator obfuscation & path traversal in source identifiers blocked!
    for bad_src in (
        "scaler_train.json",
        "scaler-train.json",
        "us_mode-b_2024",
        "us_intraday_10tf_v2",
        "../secret_ds2",
        "/etc/passwd",
        r"foo\bar",
    ):
        with pytest.raises(W4.Wave4SealViolationError):
            W4.validate_source_identifiers(["us_daily_ds2", bad_src])

    # Strict bool mask rejects float NaN trap (`NaN -> True`) directly and in `project_weights`!
    with pytest.raises(TypeError):
        W4.validate_strict_bool_array(np.array([0.0, np.nan]), name="bad_mask")
    with pytest.raises(TypeError, match="STRICT_BOOL_MASK_REQUIRED"):
        W4.project_weights_legal_exact(
            np.array([0.2, 0.2], dtype=np.float64),
            w_live=np.array([0.1, 0.5], dtype=np.float64),
            frozen_mask=np.array([0.0, np.nan], dtype=np.float64),
            lo_bound=np.zeros((2,), dtype=np.float64),
            hi_bound=np.ones((2,), dtype=np.float64),
            gross_cap=1.0,
            portfolio_mode="long_only",
        )

    # OFF-mode `predict_action` STILL validates strict FP32/FP64 `feature_6d`!
    sp = W4.Wave4ActionSpecV15(family="F1")
    cr_off = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F1", recipe_sha256=sp.recipe_sha256(), enabled=False
    )
    with pytest.raises(TypeError, match="STRICT_FP32_FP64_DTYPE_REQUIRED"):
        cr_off.predict_action(np.array([0.0] * 6, dtype=np.float16))
    with pytest.raises(ValueError, match="NON_FINITE_VALUES"):
        cr_off.predict_action(np.array([np.nan] * 6, dtype=np.float64))


def test_lock1_ow2_root_dollar_energy_and_pretrade_overhang_exactness() -> None:
    """`T5-AUD-01` & `M02`: Prove root-dollar energy matches `U:386` & kills `10^9x`/`14,000x`."""
    open_px = 100 * W4.PRICE_TICK_SCALE  # $100
    adv_micro = 50_000 * W4.QTY_MICRO_SCALE  # $5M ADV
    sigma_q32 = round(0.02 * W4.Q32_ONE)
    lam_t_q32 = round(0.25 * W4.Q32_ONE)
    lam_p_q32 = round(0.05 * W4.Q32_ONE)
    gamma_q32 = W4.Q32_ONE // 2  # 0.5 decay

    at = W4.compute_ow2_alpha_q64_exact(open_px, adv_micro, sigma_q32, lam_t_q32)
    # 1,000 shares ($100,000 notional -> 2% ADV)
    notional_usd = 100_000.0
    adv_usd = 5_000_000.0
    jt_q32 = W4.trunc0_div_int(
        at * open_px * (1_000 * W4.QTY_MICRO_SCALE), W4.FEMTO_SCALE * W4.Q32_ONE
    )
    e_usd = W4.compute_ow2_transient_energy_usd(np.array([jt_q32], dtype=np.int64))
    e_femto = W4.compute_ow2_stored_energy_femto_exact(
        np.array([0], dtype=np.int64), np.array([jt_q32], dtype=np.int64)
    )
    # Analytical Gatheral energy = 0.5 * (lam_t * sigma / ADV_$) * Notional_$^2 = $5.00
    expected_e_usd = 0.5 * (0.25 * 0.02 / adv_usd) * (notional_usd**2)
    assert math.isclose(e_usd, expected_e_usd, rel_tol=1e-6)
    assert abs(e_femto - round(e_usd * W4.FEMTO_SCALE)) <= 1

    # Pre-trade overhang after 0.5 decay: 0.5 * (lam_t * sigma * Notional / ADV) = 5e-5 (0.5 bps)
    i_pre = W4.compute_ow2_pretrade_overhang_rel(
        np.array([0], dtype=np.int64),
        np.array([jt_q32], dtype=np.int64),
        gamma_q32=gamma_q32,
        open_px_i64=np.array([open_px], dtype=np.int64),
        adv_micro_i64=np.array([adv_micro], dtype=np.int64),
        sigma_q32=np.array([sigma_q32], dtype=np.int64),
        lam_p_q32=lam_p_q32,
        lam_t_q32=lam_t_q32,
    )
    expected_i_pre = 0.5 * (0.25 * 0.02 * (notional_usd / adv_usd))
    assert math.isclose(float(i_pre[0]), expected_i_pre, rel_tol=1e-6)
    # Naive `jt_q32 / 2^32` is ~3.162 (off by ~63,000x from 5e-5!)
    assert (jt_q32 / float(W4.Q32_ONE)) / float(i_pre[0]) > 10_000.0

    # M02: zero ADV in mode=2 MUST fail closed!
    with pytest.raises(ValueError, match="OW2_INVALID_PRICE_OR_ADV"):
        W4.compute_ow2_pretrade_overhang_rel(
            np.array([0], dtype=np.int64),
            np.array([jt_q32], dtype=np.int64),
            gamma_q32=gamma_q32,
            open_px_i64=np.array([open_px], dtype=np.int64),
            adv_micro_i64=np.array([0], dtype=np.int64),
            sigma_q32=np.array([sigma_q32], dtype=np.int64),
            lam_p_q32=lam_p_q32,
            lam_t_q32=lam_t_q32,
        )


def test_rl_w4_01_02_03b_and_m01_m07_m08_m09_causality_and_xor_kills() -> None:
    """Verify `#419`, `7`-ch `1-ULP` XOR (`M01`), provenance (`M07`), 4-dict (`M08`), `M09`."""
    # RL-W4-01: reject OMNI_5FAM and cross-family mixing
    with pytest.raises(W4.Wave4IntegrityError):
        W4.validate_standalone_family("OMNI_5FAM")
    with pytest.raises(W4.Wave4IntegrityError):
        W4.validate_standalone_family("F1+F2")

    # M01: ISOLATED 1-ULP perturbation in EACH of the 7 channels (incl. `fp_survive` alone!)
    base = _make_sample_forecast_bundle(family="F5")
    base_xor = W4.compute_7channel_bitwise_xor(base, base)
    assert base_xor["all_zero"] is True
    assert base_xor["family"] == "F5"
    channel_pairs = (
        ("alpha_seq", "alpha"),
        ("sigma_seq", "sigma"),
        ("quantiles_seq", "quantiles"),
        ("epistemic_score_seq", "epistemic_score"),
        ("fp_up_seq", "fp_up"),
        ("fp_down_seq", "fp_down"),
        ("fp_survive_seq", "fp_survive"),
    )
    for ch_attr, ch_key in channel_pairs:
        kw: dict[str, Any] = {
            "family": base.family,
            "horizon_name": base.horizon_name,
            "checkpoint_provenance_sha256": base.checkpoint_provenance_sha256,
            "day_ints": base.day_ints,
            "alpha_seq": [x.copy() for x in base.alpha_seq],
            "sigma_seq": [x.copy() for x in base.sigma_seq],
            "quantiles_seq": [x.copy() for x in base.quantiles_seq],
            "epistemic_score_seq": [x.copy() for x in base.epistemic_score_seq],
            "fp_up_seq": [x.copy() for x in base.fp_up_seq],
            "fp_down_seq": [x.copy() for x in base.fp_down_seq],
            "fp_survive_seq": [x.copy() for x in base.fp_survive_seq],
        }
        arr_t = kw[ch_attr][0]
        flat = arr_t.reshape(-1)
        # Single isolated 1-ULP (~5.55e-17 << 1e-6 simplex tol) ONLY on `ch_attr`!
        flat[0] = float(np.nextafter(flat[0], math.inf))
        mut = W4.make_frozen_forecast_bundle_v15(**kw)
        xor_res = W4.compute_7channel_bitwise_xor(base, mut)
        assert xor_res["all_zero"] is False, f"M01 failed to catch 1-ULP in {ch_attr}"
        assert xor_res["or_xor_u64"] > 0
        assert xor_res["per_channel_or_xor"][ch_key] > 0, (
            f"M01 per_channel_or_xor[{ch_key}] missed isolated 1-ULP!"
        )
        for other_key in xor_res["per_channel_or_xor"]:
            if other_key != ch_key:
                assert xor_res["per_channel_or_xor"][other_key] == 0

    # M07: swapped checkpoint provenance detected even with identical numbers!
    swapped = W4.make_frozen_forecast_bundle_v15(
        family=base.family,
        horizon_name=base.horizon_name,
        checkpoint_provenance_sha256=ALT_SHA,
        day_ints=base.day_ints,
        alpha_seq=base.alpha_seq,
        sigma_seq=base.sigma_seq,
        quantiles_seq=base.quantiles_seq,
        epistemic_score_seq=base.epistemic_score_seq,
        fp_up_seq=base.fp_up_seq,
        fp_down_seq=base.fp_down_seq,
        fp_survive_seq=base.fp_survive_seq,
    )
    swap_res = W4.compute_7channel_bitwise_xor(base, swapped)
    assert swap_res["all_zero"] is False
    assert swap_res["provenance_match"] is False

    # M08: omitting `f5_tabm_head_state_dict` or `fp_head_b_state_dict` fails closed!
    with pytest.raises(W4.Wave4IntegrityError, match="INCOMPLETE_SFT_RESTORE"):
        W4.validate_checkpoint_restore_manifest(
            [
                "model_state_dict",
                "decoupled_head_state_dict",
                "f5_tabm_head_state_dict",
            ],
            ["model_state_dict", "decoupled_head_state_dict"],
            family="F5",
        )
    with pytest.raises(W4.Wave4IntegrityError, match="INCOMPLETE_SFT_RESTORE"):
        W4.validate_checkpoint_restore_manifest(
            ["model_state_dict", "decoupled_head_state_dict", "fp_head_b_state_dict"],
            ["model_state_dict", "decoupled_head_state_dict"],
            family="F1",
        )

    # M09 & Carbon P0-02: Session-indexed `MaturedOriginLagQueue` kills lag-1 leak & deadlock!
    q_clean = W4.MaturedOriginLagQueue(min_lag_sessions=2)
    q_pert = W4.MaturedOriginLagQueue(min_lag_sessions=2)
    days = [17100, 17101, 17102, 17103]
    for idx, d in enumerate(days):
        mat_clean = q_clean.pop_matured(d)
        mat_pert = q_pert.pop_matured(d)
        if idx < 2:
            assert mat_clean == []
            assert mat_pert == []
        if idx == 1:
            assert mat_clean == mat_pert == []
        val_c = 0.01 * (idx + 1)
        val_p = 1e6 if idx == 0 else val_c
        q_clean.push_origin(origin_day=d, maturity_day=d + 2, payload=val_c)
        q_pert.push_origin(origin_day=d, maturity_day=d + 2, payload=val_p)

    # M09 direct kill: `origin=17100, maturity=17101` MUST NOT release at `17101` (lag=1 < 2)!
    # Also kills Carbon Counterexample A (2 pushes on SAME day 17100 must NOT advance lag)!
    q_lag = W4.MaturedOriginLagQueue(min_lag_sessions=2)
    assert q_lag.pop_matured(17100) == []
    arr_payload = np.array([1.25, -0.5], dtype=np.float64)
    q_lag.push_origin(origin_day=17100, maturity_day=17101, payload={"arr": arr_payload})
    q_lag.push_origin(origin_day=17100, maturity_day=17105, payload={"tag": "h5"})
    arr_payload[0] = 999.0  # Mutating caller array MUST NOT corrupt queued deep copy!
    assert (
        q_lag.pop_matured(17101) == []
    )  # Lag=1 blocked EVEN with maturity_day <= 17101 & 2 pushes!
    # Carbon Counterexample B: ZERO pushes on 17101 & 17102 still release at 17102 (no deadlock)!
    popped_t2 = q_lag.pop_matured(17102)
    assert len(popped_t2) == 1
    assert popped_t2[0].origin_day == 17100
    assert float(popped_t2[0].payload["arr"][0]) == 1.25
    # And second multi-horizon origin releases cleanly at 17105 with zero intermediate pushes!
    assert q_lag.pop_matured(17104) == []
    popped_t5 = q_lag.pop_matured(17105)
    assert len(popped_t5) == 1 and popped_t5[0].payload["tag"] == "h5"

    # Queue rejects floats, bools, Reserve, EVAL, and Mode-B days fail-closed!
    with pytest.raises(TypeError, match="STRICT_INT_EPOCH_DAY_REQUIRED"):
        q_lag.pop_matured(18627.9)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="STRICT_INT_EPOCH_DAY_REQUIRED"):
        q_lag.pop_matured(True)  # type: ignore[arg-type]
    with pytest.raises(W4.Wave4SealViolationError, match="RESERVE_2006_2009_DAY_DETECTED"):
        q_lag.push_origin(origin_day=14000, maturity_day=17000, payload=0.0)
    with pytest.raises(W4.Wave4SealViolationError, match="MODE_B_DAY_DETECTED"):
        q_lag.push_origin(origin_day=17105, maturity_day=19723, payload=0.0)

    # Also verify >30d Reserve gap flushes buffer cleanly!
    q_gap = W4.MaturedOriginLagQueue(min_lag_sessions=2)
    q_gap.pop_matured(13147)
    q_gap.push_origin(origin_day=13147, maturity_day=13148, payload=1.0)
    assert q_gap.pop_matured(14610) == []


def test_a1_plus_derisk_pit_pov_m03_m04_dollar_neutral_and_signed_fp() -> None:
    """Verify `A1+` Crash-Freeze cure, `M03` PIT exit `5%` cap, DN `net=0`, and signed FP."""
    n = 6
    # Hold 80% long across 4 assets (20% each -> capped at 12.5% by w_M, plus 1 large PIT exit!)
    # Asset 0 exits PIT with 20% of NAV ($200k vs $1M ADV -> 5% ADV cap = $50k = 500 shares!)
    qty_live = np.array([2_000, 1_000, 1_000, 1_000, 0, 0], dtype=np.int64) * W4.QTY_MICRO_SCALE
    pit_mask = np.array([False, True, True, True, True, True], dtype=bool)
    dv = _make_sample_decision_view(
        n_assets=n,
        live_qty_micro=qty_live,
        active_pit_mask=pit_mask,
        adv_usd=1_000_000.0,  # 5% ADV = $50,000 = 500 shares!
        nav_usd=1_000_000.0,
        price_usd=100.0,
    )
    spec = W4.Wave4ActionSpecV15(
        family="F1", portfolio_mode="long_only", max_adv_participation=0.05
    )
    alpha = np.array([-0.02, 0.005, 0.005, 0.005, 0.004, 0.004], dtype=np.float64)
    sigma = np.full((n,), 0.02, dtype=np.float64)
    epist = np.full((n,), 0.002, dtype=np.float64)
    fp_up = np.array([0.2, 0.3, 0.3, 0.3, 0.4, 0.4], dtype=np.float64)
    fp_dn = np.array([0.7, 0.4, 0.4, 0.4, 0.2, 0.2], dtype=np.float64)

    props = W4.build_a1_plus_action_proposals(
        decision_view=dv,
        alpha_t=alpha,
        sigma_t=sigma,
        epistemic_t=epist,
        fp_up_t=fp_up,
        fp_down_t=fp_dn,
        spec=spec,
    )
    # M03 (`P0-11`) & M03b: Asset 0 exited PIT with 2,000 sh (`w_live=0.20`), MUST cap at
    # `5%` ADV = 500 sh (`max_dw = 0.05`) in BOTH weight-space (`w_mand`) AND micro-shares!
    max_cap_micro = 500 * W4.QTY_MICRO_SCALE
    assert abs(float(props.weights_by_action["a_0_mand"][0]) - 0.20) <= 0.05 + 1e-12
    assert float(props.weights_by_action["a_0_mand"][0]) >= 0.15 - 1e-12
    for aname in W4.ACTION_NAMES_A1_PLUS:
        assert abs(int(props.qty_by_action[aname][0])) <= max_cap_micro, (
            f"M03 violated on {aname}: {props.qty_by_action[aname][0]}"
        )

    # M03 crash-price divergence kill (`adv_usd_causal / px_crashed > adv_micro_causal`):
    # `adv_usd = $1M`, crashed `px = $10` -> weight-space `max_dw` allows 5,000 shares,
    # yet share-space `adv_micro_causal = 10,000 sh` caps at `5% = 500 sh`!
    dv_crash_px = W4.DecisionViewV15(
        day_int=17100,
        asset_ids=np.array([1, 2], dtype=np.int64),
        prev_close_px_i64=np.full((2,), 10 * W4.PRICE_TICK_SCALE, dtype=np.int64),
        adv_usd_causal=np.full((2,), 1_000_000.0, dtype=np.float64),
        adv_micro_causal=np.full((2,), 10_000 * W4.QTY_MICRO_SCALE, dtype=np.int64),
        sigma_q32_causal=np.full((2,), round(0.02 * W4.Q32_ONE), dtype=np.int64),
        asof_tradable=np.array([True, True], dtype=bool),
        active_pit_mask=np.array([False, True], dtype=bool),
        live_qty_micro=np.array([4_000, 0], dtype=np.int64) * W4.QTY_MICRO_SCALE,
        live_nav_femto=1_000_000 * W4.FEMTO_SCALE,
        peak_nav_femto=1_000_000 * W4.FEMTO_SCALE,
        margin_headroom=0.80,
        ow_perm_q32=np.zeros((2,), dtype=np.int64),
        ow_trans_q32=np.zeros((2,), dtype=np.int64),
        edge_half_spread_rel=np.full((2,), 0.0004, dtype=np.float64),
        stale_age_sessions=np.zeros((2,), dtype=np.int64),
    )
    props_cp = W4.build_a1_plus_action_proposals(
        decision_view=dv_crash_px,
        alpha_t=np.array([-0.05, 0.01], dtype=np.float64),
        sigma_t=np.array([0.02, 0.02], dtype=np.float64),
        epistemic_t=np.array([0.001, 0.001], dtype=np.float64),
        fp_up_t=np.array([0.2, 0.4], dtype=np.float64),
        fp_down_t=np.array([0.6, 0.2], dtype=np.float64),
        spec=spec,
    )
    for aname in W4.ACTION_NAMES_A1_PLUS:
        assert abs(int(props_cp.qty_by_action[aname][0])) <= 500 * W4.QTY_MICRO_SCALE

    # W4-RL-NEON-P0-01 sub-lot illiquid cap (`adv_micro=5,000, lot=1,000` -> `5% = 250 < 1,000`):
    # MUST emit `dq == 0` across ALL 4 arms (NEVER forcing 1 lot = `20%` ADV!).
    dv_illiq = W4.DecisionViewV15(
        day_int=17100,
        asset_ids=np.array([1, 2], dtype=np.int64),
        prev_close_px_i64=np.full((2,), 100 * W4.PRICE_TICK_SCALE, dtype=np.int64),
        adv_usd_causal=np.full((2,), 500.0, dtype=np.float64),
        adv_micro_causal=np.full((2,), 5_000, dtype=np.int64),
        sigma_q32_causal=np.full((2,), round(0.02 * W4.Q32_ONE), dtype=np.int64),
        asof_tradable=np.array([True, True], dtype=bool),
        active_pit_mask=np.array([False, True], dtype=bool),
        live_qty_micro=np.array([2_000, 2_000], dtype=np.int64),
        live_nav_femto=1_000_000 * W4.FEMTO_SCALE,
        peak_nav_femto=1_000_000 * W4.FEMTO_SCALE,
        margin_headroom=0.80,
        ow_perm_q32=np.zeros((2,), dtype=np.int64),
        ow_trans_q32=np.zeros((2,), dtype=np.int64),
        edge_half_spread_rel=np.full((2,), 0.0004, dtype=np.float64),
        stale_age_sessions=np.zeros((2,), dtype=np.int64),
    )
    props_il = W4.build_a1_plus_action_proposals(
        decision_view=dv_illiq,
        alpha_t=np.array([-0.05, 0.08], dtype=np.float64),
        sigma_t=np.array([0.02, 0.02], dtype=np.float64),
        epistemic_t=np.array([0.001, 0.001], dtype=np.float64),
        fp_up_t=np.array([0.2, 0.7], dtype=np.float64),
        fp_down_t=np.array([0.6, 0.1], dtype=np.float64),
        spec=W4.Wave4ActionSpecV15(family="F1", lot_size_micro=1_000, max_adv_participation=0.05),
    )
    for aname in W4.ACTION_NAMES_A1_PLUS:
        assert np.array_equal(props_il.qty_by_action[aname], np.array([0, 0], dtype=np.int64)), (
            f"Illiquid 5% ADV breach on {aname}: {props_il.qty_by_action[aname]}"
        )
    # A1+ Crash-Freeze cure: `a_R_derisk` cuts holdings 1..3 while `a_0_mand` holds them!
    for i in (1, 2, 3):
        assert int(props.qty_by_action["a_0_mand"][i]) == 0
        assert int(props.qty_by_action["a_R_derisk"][i]) < 0
    # `a_R_derisk` NEVER opens new positions on zero-weight assets 4..5!
    assert int(props.qty_by_action["a_R_derisk"][4]) == 0
    assert int(props.qty_by_action["a_R_derisk"][5]) == 0

    # Joint dollar-neutral projection with non-zero halted `fixed_sum` (`R:1127–1151` fix!)
    w_dn = W4.project_weights_legal_exact(
        np.array([0.10, 0.20, 0.15, -0.05, -0.05, -0.05], dtype=np.float64),
        w_live=np.array([0.10, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        frozen_mask=np.array([True, False, False, False, False, False], dtype=bool),
        lo_bound=np.full((6,), -0.15, dtype=np.float64),
        hi_bound=np.full((6,), 0.15, dtype=np.float64),
        gross_cap=0.60,
        portfolio_mode="dollar_neutral",
    )
    assert math.isclose(float(w_dn[0]), 0.10, abs_tol=1e-12)
    assert abs(float(np.sum(w_dn))) <= 1e-10
    assert float(np.sum(np.abs(w_dn))) <= 0.60 + 1e-10

    # Signed adverse FP prob includes BOTH long (`fp_down`) and short (`fp_up`) legs!
    dv_dn = _make_sample_decision_view(
        n_assets=2,
        live_qty_micro=np.array([500, -500], dtype=np.int64) * W4.QTY_MICRO_SCALE,
    )
    spec_dn = W4.Wave4ActionSpecV15(
        family="F2",
        portfolio_mode="dollar_neutral",
        max_abs_weight=0.10,
        gross_leverage_cap=0.20,
    )
    props_dn = W4.build_a1_plus_action_proposals(
        decision_view=dv_dn,
        alpha_t=np.array([0.05, -0.05], dtype=np.float64),
        sigma_t=np.array([0.02, 0.02], dtype=np.float64),
        epistemic_t=np.array([0.001, 0.001], dtype=np.float64),
        fp_up_t=np.array([0.10, 0.90], dtype=np.float64),  # adverse for short asset 1 = 0.90!
        fp_down_t=np.array([0.10, 0.05], dtype=np.float64),  # adverse for long asset 0 = 0.10!
        spec=spec_dn,
    )
    # True weighted adverse FP = 0.5 * 0.10 + 0.5 * 0.90 = 0.50 (old bug returned 0.10!)
    assert math.isclose(float(props_dn.critic_features_6d[5]), 0.50, abs_tol=1e-6)


def test_rl_w4_07b_unbiased_continuation_and_purged_oof_pre_dev_folds() -> None:
    """Verify unbiased flat-tape continuation, non-censored halted penalty, & purged OOF folds."""
    n = 4
    w0 = np.array([0.20, 0.20, 0.20, 0.20], dtype=np.float64)
    jt0 = np.array([1000, -500, 0, 200], dtype=np.int64)
    spr = np.full((n,), 0.0005, dtype=np.float64)
    imp = np.full((n,), 0.002, dtype=np.float64)
    hl_none = np.zeros((n,), dtype=bool)

    # Identical state at a == a_1_gp -> exact 0.0 (0-ULP)!
    u_self = W4.compute_unbiased_differential_continuation_target(
        nav_end_action_usd=1_000_000.0,
        nav_end_gp_usd=1_000_000.0,
        jt_end_action_q32=jt0,
        jt_end_gp_q32=jt0,
        weights_end_action=w0,
        weights_end_gp=w0,
        edge_half_spread_end=spr,
        impact_quad_end=imp,
        branch_loss_action=0.0,
        branch_loss_gp=0.0,
        zeta_gp_es05=0.01,
        halted_mask_end=hl_none,
    )
    assert u_self == 0.0

    # Excess halted inventory is penalized (NEVER censored/dropped -> cures P08!)
    hl_one = np.array([True, False, False, False], dtype=bool)
    u_halted = W4.compute_unbiased_differential_continuation_target(
        nav_end_action_usd=1_000_000.0,
        nav_end_gp_usd=1_000_000.0,
        jt_end_action_q32=jt0,
        jt_end_gp_q32=jt0,
        weights_end_action=np.array([0.20, 0.0, 0.0, 0.0]),
        weights_end_gp=np.array([0.0, 0.0, 0.0, 0.0]),
        edge_half_spread_end=spr,
        impact_quad_end=imp,
        branch_loss_action=0.0,
        branch_loss_gp=0.0,
        zeta_gp_es05=0.01,
        halted_mask_end=hl_one,
        halted_haircut=0.05,
    )
    assert math.isclose(u_halted, -0.01, abs_tol=1e-12)  # exact signed penalty, finite, not NaN!

    # Expanding purged OOF pre-DEV folds (`<= 17149`, embargo `>= 7`, pre-fold SFT & calibrator)
    pre_dev_days = np.arange(15600, 15600 + 1000, dtype=np.int64)  # 15600..16599 <= 17149
    folds = W4.build_expanding_purged_oof_pre_dev_folds(
        pre_dev_days,
        n_folds=4,
        min_train_sessions=252,
        horizon_k=5,
        label_maturity_lag=2,
        max_pre_dev_day=W4.PRE_DEV_TRAIN_MAX_DAY,
    )
    assert len(folds) == 4
    total_oof = sum(f.oof_end_idx - f.oof_start_idx + 1 for f in folds)
    assert total_oof >= 700  # Cures P0-10 (`m=60 -> ~741` OOF decisions!)
    for f in folds:
        assert f.embargo_sessions >= 7
        assert f.train_max_day < f.oof_start_day
        assert f.oof_end_day <= W4.PRE_DEV_TRAIN_MAX_DAY

    # Rejects backward calibrator leak (`cal_max_day >= oof_start_day`, `RL-W4-07b`)!
    with pytest.raises(W4.Wave4CausalViolationError, match="BACKWARD_CALIBRATOR_LEAK"):
        W4.build_expanding_purged_oof_pre_dev_folds(
            pre_dev_days,
            n_folds=4,
            min_train_sessions=252,
            per_fold_cal_max_days=[
                17335,
                17335,
                17335,
                17335,
            ],  # 2017 cal_stage2 leaked backward!
        )
    # Rejects DEV/EVAL/Mode-B leakage into OOF pre-DEV fold builder!
    with pytest.raises(W4.Wave4SealViolationError):
        W4.build_expanding_purged_oof_pre_dev_folds(pre_dev_days, max_pre_dev_day=W4.DEV_START_DAY)


def test_m05_m06_m10_exact_tail_risk_factor_var_and_gross_turnover() -> None:
    """Verify `M05` (`54.78x` factor `VaR05`), `M06` (Rockafellar `ES05`), `M10` (wash turnover)."""
    # M06: 99 zeros + 1 loss of 20% -> true Rockafellar-Uryasev ES05 == 0.04 (4%), NOT 0.002!
    losses = np.zeros((100,), dtype=np.float64)
    losses[0] = 0.20
    es05 = W4.compute_rockafellar_uryasev_es(losses, alpha=0.05)
    assert math.isclose(es05, 0.04, rel_tol=0.0, abs_tol=1e-12)

    # M05: N=15,000 equal-weight, sigma=2%, rho=0.20 -> sqrt(1 + 0.2*14999) == 54.78x vs diag!
    n = 15_000
    rho = 0.20
    sig = 0.02
    w = np.full((n,), 1.0 / n, dtype=np.float64)
    b_mat = np.full((n, 1), sig * math.sqrt(rho), dtype=np.float64)
    f_cov = np.array([[1.0]], dtype=np.float64)
    d_var = np.full((n,), (sig * sig) * (1.0 - rho), dtype=np.float64)
    var_fac = W4.compute_factor_var05_onk(w, b_mat, f_cov, d_var)
    var_diag = 1.6448536269514722 * sig / math.sqrt(n)
    ratio = var_fac / var_diag
    assert math.isclose(ratio, math.sqrt(1.0 + rho * (n - 1)), rel_tol=1e-10)
    assert math.isclose(ratio, 54.78, abs_tol=0.01)

    # M10: Intra-bar wash (+$500k phase 1, -$500k phase 2, i128 femto) -> gross turnover == 1.0!
    nav_f = 1_000_000 * W4.FEMTO_SCALE
    p1 = [500_000 * W4.FEMTO_SCALE]
    p2 = [-500_000 * W4.FEMTO_SCALE]
    turn = W4.compute_ledger_gross_turnover([p1, p2], nav_f)
    assert math.isclose(turn, 1.0, abs_tol=1e-12)
    with pytest.raises(TypeError):
        W4.compute_ledger_gross_turnover([[1.5]], nav_f)


def test_paired_ridge_lcb_m11_ood_fallback_and_5family_0ulp_off_parity() -> None:
    """Verify `M11` circular bootstrap, OOD fallback, recipe check, & `5/5` `0-ULP` OFF parity."""
    rng = np.random.default_rng(2026)
    n_obs = 240
    x = rng.normal(0.0, 1.0, size=(n_obs, 6))
    # True signal: high `prudential_dd_solvency` (col 4) strongly rewards `a_R_derisk` (arm 2)
    y = np.zeros((n_obs, 3), dtype=np.float64)
    y[:, 0] = -0.002 + rng.normal(0.0, 0.0005, size=n_obs)
    y[:, 1] = -0.001 + rng.normal(0.0, 0.0005, size=n_obs)
    y[:, 2] = 0.008 * x[:, 4] + 0.001 + rng.normal(0.0, 0.0005, size=n_obs)

    spec = W4.Wave4ActionSpecV15(family="F3")
    critic = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F3",
        recipe_sha256=spec.recipe_sha256(),
        n_boot=64,
        block_len=10,
        seed=1501,
    )
    fit_info = critic.fit(x, y, recipe_sha256=spec.recipe_sha256())
    assert fit_info["n_params"] == 21
    # High drawdown state -> selects `a_R_derisk`!
    x_crash = np.array([0.0, 0.0, 0.0, 0.0, 2.5, 0.0], dtype=np.float64)
    act_c, diag_c = critic.predict_action(x_crash, recipe_sha256=spec.recipe_sha256())
    assert act_c == "a_R_derisk"
    assert diag_c["lcb_by_action"]["a_R_derisk"] > 0.0

    # OOD feature state (`|z| > support_z_cap`) -> falls back cleanly to `a_1_gp` (`RL-W4-09`)!
    x_ood = np.array([20.0, 0.0, 0.0, 0.0, 2.5, 0.0], dtype=np.float64)
    act_ood, diag_ood = critic.predict_action(x_ood, recipe_sha256=spec.recipe_sha256())
    assert act_ood == "a_1_gp"
    assert diag_ood["in_support"] is False

    # RL-W4-05: wrong recipe SHA rejected fail-closed!
    with pytest.raises(W4.Wave4IntegrityError, match="RECIPE_MISMATCH"):
        critic.predict_action(x_crash, recipe_sha256="0" * 64)

    # RL-W4-12 & `#419`: `enabled=False` -> `0-ULP` OFF parity across ALL 5 standalone families!
    dv = _make_sample_decision_view(n_assets=8)
    for fam in W4.CANONICAL_FAMILIES:
        sp_f = W4.Wave4ActionSpecV15(family=fam)
        bnd_f = _make_sample_forecast_bundle(family=fam, n_steps=2, n_assets=8)
        cr_off = W4.PairedDiffRiskPenalizedRidgeLCB(
            family=fam, recipe_sha256=sp_f.recipe_sha256(), enabled=False
        )
        adapter = W4.StandaloneFamilyRLAdapter(spec=sp_f, critic=cr_off)
        chosen, dq_rl, props, _ = adapter.select_order_qty_micro(
            decision_view=dv, forecast_bundle=bnd_f, session_idx=0
        )
        assert chosen == "a_1_gp"
        assert np.array_equal(dq_rl, props.qty_by_action["a_1_gp"])
        # Cross-family bundle rejected fail-closed!
        other_fam: W4.FamilyCode = "F2" if fam != "F2" else "F1"
        bnd_other = _make_sample_forecast_bundle(family=other_fam, n_steps=2, n_assets=8)
        with pytest.raises(W4.Wave4IntegrityError, match="CROSS_FAMILY_FORECAST_FORBIDDEN"):
            adapter.select_order_qty_micro(
                decision_view=dv, forecast_bundle=bnd_other, session_idx=0
            )


def test_paired_counterfactual_variance_reduction_and_0femto_rollout() -> None:
    """Prove `>= 100x` paired counterfactual variance reduction & `0-femto` + `E1` conservation."""
    n = 16
    t_steps = 120
    rng = np.random.default_rng(137)
    spec = W4.Wave4ActionSpecV15(family="F1", ow_impact_mode=2, max_adv_participation=0.05)

    prices = np.full((n,), 100.0, dtype=np.float64)
    nav_init = 1_000_000 * W4.FEMTO_SCALE
    st_base = W4.SimBranchState(
        cash_femto=nav_init,
        qty_micro=np.zeros((n,), dtype=np.int64),
        ow_perm_q32=np.zeros((n,), dtype=np.int64),
        ow_trans_q32=np.zeros((n,), dtype=np.int64),
        peak_nav_femto=nav_init,
    )
    r_gp_list: list[float] = []
    r_alt_list: list[float] = []
    diffs: list[float] = []

    for t in range(t_steps):
        mkt_shock = float(rng.normal(0.0, 0.02))  # common market volatility
        idio = rng.normal(0.0, 0.01, size=n)
        open_p = np.maximum(prices * (1.0 + 0.3 * mkt_shock + 0.3 * idio), 1.0)
        close_p = np.maximum(open_p * (1.0 + 0.7 * mkt_shock + 0.7 * idio), 1.0)
        px_prev_i64 = np.rint(prices * W4.PRICE_TICK_SCALE).astype(np.int64)
        op_i64 = np.rint(open_p * W4.PRICE_TICK_SCALE).astype(np.int64)
        cl_i64 = np.rint(close_p * W4.PRICE_TICK_SCALE).astype(np.int64)
        adv_m = np.full((n,), 50_000 * W4.QTY_MICRO_SCALE, dtype=np.int64)
        sig_q32 = np.full((n,), round(0.02 * W4.Q32_ONE), dtype=np.int64)
        spr = np.full((n,), 0.0004, dtype=np.float64)

        dv = W4.DecisionViewV15(
            day_int=16000 + t,
            asset_ids=np.arange(1, n + 1, dtype=np.int64),
            prev_close_px_i64=px_prev_i64,
            adv_usd_causal=prices * 50_000.0,
            adv_micro_causal=adv_m,
            sigma_q32_causal=sig_q32,
            asof_tradable=np.ones((n,), dtype=bool),
            active_pit_mask=np.ones((n,), dtype=bool),
            live_qty_micro=st_base.qty_micro.copy(),
            live_nav_femto=max(
                st_base.cash_femto
                + int(np.sum(st_base.qty_micro.astype(object) * px_prev_i64.astype(object))),
                W4.FEMTO_SCALE,
            ),
            peak_nav_femto=st_base.peak_nav_femto,
            margin_headroom=0.80,
            ow_perm_q32=st_base.ow_perm_q32.copy(),
            ow_trans_q32=st_base.ow_trans_q32.copy(),
            edge_half_spread_rel=spr,
            stale_age_sessions=np.zeros((n,), dtype=np.int64),
        )
        props = W4.build_a1_plus_action_proposals(
            decision_view=dv,
            alpha_t=rng.normal(0.002, 0.003, size=n),
            sigma_t=np.full((n,), 0.02, dtype=np.float64),
            epistemic_t=np.full((n,), 0.002, dtype=np.float64),
            fp_up_t=np.full((n,), 0.35, dtype=np.float64),
            fp_down_t=np.full((n,), 0.25, dtype=np.float64),
            spec=spec,
        )
        ev = W4.ExecutionViewV15(
            exec_day_int=16001 + t,
            open_px_i64=op_i64,
            close_px_i64=cl_i64,
            exec_open_halt_mask=np.zeros((n,), dtype=bool),
            adv_micro_exec=adv_m,
        )
        # Paired branches from IDENTICAL cloned state!
        st_gp, nav_gp, res_gp, _ = W4.step_exact_ow2_branch_0femto(
            st_base,
            props.qty_by_action["a_1_gp"],
            ev,
            edge_half_spread_rel=spr,
            sigma_q32=sig_q32,
            spec=spec,
        )
        _, nav_half, res_half, _ = W4.step_exact_ow2_branch_0femto(
            st_base,
            props.qty_by_action["a_05_half"],
            ev,
            edge_half_spread_rel=spr,
            sigma_q32=sig_q32,
            spec=spec,
        )
        assert res_gp == 0
        assert res_half == 0
        r_gp = float(nav_gp - dv.live_nav_femto) / float(dv.live_nav_femto)
        r_half = float(nav_half - dv.live_nav_femto) / float(dv.live_nav_femto)
        r_gp_list.append(r_gp)
        r_alt_list.append(r_half)
        diffs.append(r_half - r_gp)
        st_base = st_gp
        prices = close_p

    # Ignore first warmup step where initial book builds from 0 -> check paired variance reduction!
    arr_gp = np.asarray(r_gp_list[5:], dtype=np.float64)
    arr_alt = np.asarray(r_alt_list[5:], dtype=np.float64)
    arr_diff = np.asarray(diffs[5:], dtype=np.float64)
    var_indep = float(np.var(arr_gp, ddof=1) + np.var(arr_alt, ddof=1))
    var_paired = float(np.var(arr_diff, ddof=1))
    assert var_paired > 0.0
    assert (var_indep / var_paired) >= 100.0


def test_lock6_stat01_dsr_stat02_cpcv_pbo_stress01_entry01_and_19_mutation_kills() -> None:
    """Verify Lock 6 (`STAT-01/02`, `STRESS-01`, `ENTRY-01`), tri-state, & `7/7` receipt kills."""
    # STAT-01 DSR: strong signal beats 10 trials; pure noise fails!
    rng = np.random.default_rng(101)
    r_strong = rng.normal(0.0025, 0.005, size=500)
    r_noise = rng.normal(0.0, 0.01, size=500)
    assert W4.compute_deflated_sharpe_ratio(r_strong, n_trials=10)["dsr"] >= 0.95
    assert W4.compute_deflated_sharpe_ratio(r_noise, n_trials=20)["dsr"] < 0.95

    # STAT-02 CPCV/PBO: exact 28 CPCV combos & 70 CSCV splits; clear winner has PBO <= 0.10!
    mat = rng.normal(0.0, 0.01, size=(320, 6))
    mat[:, 2] += 0.0035  # genuine alpha trial
    pbo_res = W4.compute_cpcv_pbo(mat, n_blocks=8, k_test_blocks=2, purge_sessions=7)
    assert pbo_res["n_cpcv_combos"] == 28
    assert pbo_res["n_cscv_splits"] == 70
    assert pbo_res["pbo"] <= 0.10
    assert pbo_res["pbo_pass"] is True

    # ENTRY-01: forced recall/liquidation fills CANNOT satisfy discretionary participation!
    gross = np.full((756,), 0.70, dtype=np.float64)
    fills = np.zeros((756,), dtype=bool)
    fills[:200] = True
    forced = np.zeros((756,), dtype=bool)
    forced[:180] = True  # only 20/756 truly discretionary (< 76/756!)
    assert W4.evaluate_entry_01_discretionary(gross, fills, forced)["entry_01_pass"] is False

    # Base passing gate -> `ADMIT`!
    base_kw = _make_passing_gate_kwargs("F1")
    ok_res = W4.evaluate_wave4_v15_promotion_gate(**base_kw)
    assert ok_res["verdict"] == "ADMIT"
    assert ok_res["admitted"] is True
    assert ok_res["deployed_controller"] == "RL_A1PLUS_F1"
    assert ok_res["gate_z_fixed"] == W4.GATE_Z_FIXED  # M12: immutable!

    # Tri-state `INCONCLUSIVE` when ONLY superiority/power fails (all hard safety checks PASS!)
    inc_kw = _make_passing_gate_kwargs("F2")
    _bind_gate_evidence(inc_kw, r_rl=inc_kw["gp_2x"]["step_returns"] + 1e-5)  # Delta SR ~ 0.03
    inc_res = W4.evaluate_wave4_v15_promotion_gate(**inc_kw)
    assert inc_res["verdict"] == "INCONCLUSIVE"
    assert inc_res["admitted"] is False
    assert inc_res["deployed_controller"] == "REPAIRED_GP_F2"

    # M19 & P24: Explicit hardcoded 7-tuple comparator accounting receipts MUST trigger `REJECT`!
    expected_7_receipts = (
        "rl_1x",
        "rl_2x",
        "rl_3x",
        "gp_2x",
        "gp_3x",
        "det_wait_2x",
        "gp01_v2",
    )
    assert tuple(W4.REQUIRED_ACCOUNTING_RECEIPT_KEYS) == expected_7_receipts
    for key in expected_7_receipts:
        mut_kw = _make_passing_gate_kwargs("F1")
        mut_kw[key]["all_0_femto_verified"] = False
        m_res = W4.evaluate_wave4_v15_promotion_gate(**mut_kw)
        assert m_res["verdict"] == "REJECT", f"P24/M19 accounting receipt mutation {key} survived!"
        assert f"acct_0femto_{key}" in m_res["failed_hard_checks"]

    # P12 infinite ES05, missing 27th stress cell, PBO > 0.10, and XOR failure all `REJECT`!
    for label, mutator in (
        ("inf_es05", lambda kw: kw["gp_2x"].__setitem__("es05_loss", float("inf"))),
        (
            "missing_stress_cell",
            lambda kw: kw["stress_01"].__setitem__("stress_01_pass", False),
        ),
        ("pbo_overfit", lambda kw: kw.__setitem__("stat_02_pbo", 0.35)),
        ("xor_fail", lambda kw: kw["forecast_xor"].__setitem__("all_zero", False)),
        (
            "extra_bankruptcy",
            lambda kw: kw["crash_01"].__setitem__("extra_bankruptcies_vs_gp", 1),
        ),
        ("hidden_sync", lambda kw: kw.__setitem__("hidden_sync_violations", 1)),
        ("state_mismatch", lambda kw: kw.__setitem__("state_action_mismatches", 1)),
        ("missing_step_sha", lambda kw: kw.__setitem__("step_sha256_verified", False)),
    ):
        mk = _make_passing_gate_kwargs("F1")
        mutator(mk)
        r = W4.evaluate_wave4_v15_promotion_gate(**mk)
        assert r["verdict"] == "REJECT", f"Hard mutation {label} survived!"

    # Lock 6.2 (`T5-AUD-06`): standalone deployment decoupled from `5/5` universal claim!
    per_fam: dict[W4.FamilyCode, dict[str, Any]] = {}
    for fam in W4.CANONICAL_FAMILIES:
        kw_f = _make_passing_gate_kwargs(fam)
        if fam == "F4":
            _bind_gate_evidence(kw_f, r_rl=kw_f["gp_2x"]["step_returns"] + 1e-5)  # F4 -> GP
        per_fam[fam] = W4.evaluate_wave4_v15_promotion_gate(**kw_f)
    rel = W4.evaluate_5family_release_decision(per_fam)
    assert rel["standalone_deployed_controllers"]["F1"] == "RL_A1PLUS_F1"
    assert rel["standalone_deployed_controllers"]["F4"] == "REPAIRED_GP_F4"
    assert rel["global_5of5_universal_rl_claim"] is False

    # T5-AUD-07: exact 4-branch A1+ streaming RAM budget at N=15,000!
    mem = W4.compute_a1_plus_streaming_memory_budget(15_000)
    assert math.isclose(mem["basic_mb_decimal"], 199.44, abs_tol=0.01)
    assert math.isclose(mem["basic_mib_binary"], 190.20, abs_tol=0.01)
    assert math.isclose(mem["l2_factors_mb_decimal"], 341.52, abs_tol=0.01)
    assert math.isclose(mem["l2_factors_mib_binary"], 325.70, abs_tol=0.01)


def test_m11_circular_bootstrap_uniformity_and_m12_immutable_gate_z() -> None:
    """Kill `M11a/b/c` directly on `PairedDiffRiskPenalizedRidgeLCB.fit()` & verify `M12` Z."""
    rng = np.random.default_rng(31415)
    n_obs = 60
    x = rng.normal(0.0, 1.0, size=(n_obs, 6))
    y = np.column_stack(
        [
            0.002 * x[:, 0] + rng.normal(0.0, 0.001, size=n_obs),
            -0.001 * x[:, 1] + rng.normal(0.0, 0.001, size=n_obs),
            0.004 * x[:, 4] + rng.normal(0.0, 0.001, size=n_obs),
        ]
    )
    spec = W4.Wave4ActionSpecV15(family="F1")
    critic = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F1",
        recipe_sha256=spec.recipe_sha256(),
        n_boot=300,
        block_len=10,
        seed=31415,
    )
    critic.fit(x, y, recipe_sha256=spec.recipe_sha256())
    assert critic.boot_means is not None
    assert critic.boot_stds is not None
    assert critic.boot_betas is not None
    assert critic.beta_central is not None
    assert critic.boot_sample_indices is not None

    # Kill M11b (shared standardization): per-resample means & stds MUST vary across resamples!
    assert float(np.max(np.std(critic.boot_means, axis=0))) > 1e-2
    assert float(np.max(np.std(critic.boot_stds, axis=0))) > 1e-2

    # Kill M11c (bi==0 original injection): resample 0 MUST NOT equal unperturbed full sample!
    assert not np.array_equal(critic.boot_sample_indices[0], np.arange(n_obs, dtype=np.int64))
    assert not np.allclose(critic.boot_betas[0], critic.beta_central, atol=1e-12)

    # Kill M11a (non-circular MBB 10x edge under-representation): check ACTUAL fit() indices!
    counts = np.bincount(critic.boot_sample_indices.reshape(-1), minlength=n_obs)
    edge_mean = float(np.mean(np.concatenate([counts[:3], counts[-3:]])))
    center_mean = float(np.mean(counts[20:40]))
    assert center_mean / max(edge_mean, 1.0) <= 1.35
    assert float(np.max(counts)) / float(np.min(counts)) <= 1.50

    # M12: Setting `critic_z_score = 0.0` CANNOT weaken `evaluate_wave4_v15_promotion_gate`!
    zero_z_critic = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F1", recipe_sha256=spec.recipe_sha256(), critic_z_score=0.0
    )
    assert zero_z_critic.critic_z_score == 0.0
    kw = _make_passing_gate_kwargs("F1")
    r_gp = np.zeros((80,), dtype=np.float64)
    r_rl = np.tile(np.array([0.002, -0.0018], dtype=np.float64), 40)
    kw["gp_2x"]["step_returns"] = r_gp
    kw["rl_2x"]["step_returns"] = r_rl
    g_res = W4.evaluate_wave4_v15_promotion_gate(**kw)
    assert g_res["gate_z_fixed"] == W4.GATE_Z_FIXED
    assert g_res["admitted"] is False
    assert "gate_3_paired_log_wealth_lcb_gt_0" in g_res["failed_superiority_checks"]


def test_m04_decision_view_0ulp_invariance_to_future_halt_and_crash_derisk() -> None:
    """Verify `M04` (`P0-02`) live `t+1` `ExecutionView` halt invariance & `A1+` crash cut."""
    n = 6
    qty0 = np.full((n,), 1_200 * W4.QTY_MICRO_SCALE, dtype=np.int64)
    dv = _make_sample_decision_view(n_assets=n, live_qty_micro=qty0, adv_usd=5_000_000.0)
    spec = W4.Wave4ActionSpecV15(family="F4")
    alpha = np.full((n,), 0.001, dtype=np.float64)
    sigma = np.full((n,), 0.02, dtype=np.float64)
    ep = np.full((n,), 0.004, dtype=np.float64)
    fu = np.full((n,), 0.20, dtype=np.float64)
    fd = np.full((n,), 0.60, dtype=np.float64)
    ev_no_halt = W4.ExecutionViewV15(
        exec_day_int=17101,
        open_px_i64=np.full((n,), 100 * W4.PRICE_TICK_SCALE, dtype=np.int64),
        close_px_i64=np.full((n,), 95 * W4.PRICE_TICK_SCALE, dtype=np.int64),
        exec_open_halt_mask=np.zeros((n,), dtype=bool),
        adv_micro_exec=dv.adv_micro_causal,
    )
    ev_halt_0 = W4.ExecutionViewV15(
        exec_day_int=17101,
        open_px_i64=np.full((n,), 100 * W4.PRICE_TICK_SCALE, dtype=np.int64),
        close_px_i64=np.full((n,), 95 * W4.PRICE_TICK_SCALE, dtype=np.int64),
        exec_open_halt_mask=np.array([True, False, False, False, False, False], dtype=bool),
        adv_micro_exec=dv.adv_micro_causal,
    )
    # DecisionView[t] cannot accept t+1 ExecutionView -> proposals are 0-ULP invariant to t+1 halt,
    # while simulator execution at t+1 strictly enforces the halt on asset 0!
    p_a = W4.build_a1_plus_action_proposals(
        decision_view=dv,
        alpha_t=alpha,
        sigma_t=sigma,
        epistemic_t=ep,
        fp_up_t=fu,
        fp_down_t=fd,
        spec=spec,
    )
    assert int(p_a.qty_by_action["a_R_derisk"][0]) < 0
    st0 = W4.SimBranchState(
        cash_femto=280_000 * W4.FEMTO_SCALE,
        qty_micro=qty0.copy(),
        ow_perm_q32=np.zeros((n,), dtype=np.int64),
        ow_trans_q32=np.zeros((n,), dtype=np.int64),
        peak_nav_femto=1_000_000 * W4.FEMTO_SCALE,
    )
    st_free, nav_derisk, res_r, _ = W4.step_exact_ow2_branch_0femto(
        st0,
        p_a.qty_by_action["a_R_derisk"],
        ev_no_halt,
        edge_half_spread_rel=dv.edge_half_spread_rel,
        sigma_q32=dv.sigma_q32_causal,
        spec=spec,
    )
    st_halted, _, res_h, _ = W4.step_exact_ow2_branch_0femto(
        st0,
        p_a.qty_by_action["a_R_derisk"],
        ev_halt_0,
        edge_half_spread_rel=dv.edge_half_spread_rel,
        sigma_q32=dv.sigma_q32_causal,
        spec=spec,
    )
    assert res_r == 0 and res_h == 0
    assert int(st_free.qty_micro[0]) < int(qty0[0])
    assert int(st_halted.qty_micro[0]) == int(qty0[0])  # Halted at open t+1 -> 0 fill on asset 0!
    assert int(st_halted.qty_micro[1]) == int(st_free.qty_micro[1])  # Non-halted legs identical!

    # Crash step (-5% close drop): `a_R_derisk` materially beats frozen `a_0_mand`!
    _, nav_mand, res_m, _ = W4.step_exact_ow2_branch_0femto(
        st0,
        p_a.qty_by_action["a_0_mand"],
        ev_no_halt,
        edge_half_spread_rel=dv.edge_half_spread_rel,
        sigma_q32=dv.sigma_q32_causal,
        spec=spec,
    )
    assert res_m == 0
    assert nav_derisk > nav_mand + 10_000 * W4.FEMTO_SCALE


def test_carbon_p0_03b_ow2_2x_quadratic_gp_optimality_on_exact_bar_simulator() -> None:
    """`[W4B-CARBON-P0-03b]`: Prove `OW2` GP picks exact `w* = a / (2*lam_q)` & beats `a/lam_q`."""
    nav_usd = 1_000_000.0
    adv_usd = 5_000_000.0
    px_usd = 100.0
    sigma = 0.02
    alpha_val = 0.0001  # small pure impact-limited alpha (`w* ~ 0.0417 << max_abs_weight=0.50`)
    dv = W4.DecisionViewV15(
        day_int=17100,
        asset_ids=np.array([1], dtype=np.int64),
        prev_close_px_i64=np.array([round(px_usd * W4.PRICE_TICK_SCALE)], dtype=np.int64),
        adv_usd_causal=np.array([adv_usd], dtype=np.float64),
        adv_micro_causal=np.array([round((adv_usd / px_usd) * W4.QTY_MICRO_SCALE)], dtype=np.int64),
        sigma_q32_causal=np.array([round(sigma * W4.Q32_ONE)], dtype=np.int64),
        asof_tradable=np.array([True], dtype=bool),
        active_pit_mask=np.array([True], dtype=bool),
        live_qty_micro=np.array([0], dtype=np.int64),
        live_nav_femto=round(nav_usd * W4.FEMTO_SCALE),
        peak_nav_femto=round(nav_usd * W4.FEMTO_SCALE),
        margin_headroom=1.0,
        ow_perm_q32=np.array([0], dtype=np.int64),
        ow_trans_q32=np.array([0], dtype=np.int64),
        edge_half_spread_rel=np.array([0.0], dtype=np.float64),
        stale_age_sessions=np.array([0], dtype=np.int64),
    )
    spec = W4.Wave4ActionSpecV15(
        family="F1",
        ow_impact_mode=2,
        max_abs_weight=0.50,
        gross_leverage_cap=1.0,
        max_adv_participation=0.05,
        lot_size_micro=1,
        gp_risk_aversion_gamma=1e-9,
        gp_cost_safety_margin=0.0,
        ow_lam_perm_q32=round(0.05 * W4.Q32_ONE),
        ow_lam_trans_q32=round(0.25 * W4.Q32_ONE),
    )
    gp = W4.solve_ow2_repaired_gp_step(
        alpha=np.array([alpha_val], dtype=np.float64),
        sigma=np.array([sigma], dtype=np.float64),
        decision_view=dv,
        spec=spec,
    )
    lam_tot = float(spec.ow_lam_perm_q32 + spec.ow_lam_trans_q32) / float(W4.Q32_ONE)
    lam_q = lam_tot * sigma * (nav_usd / adv_usd)
    w_exact = alpha_val / (2.0 * lam_q)
    assert math.isclose(float(gp.weights[0]), w_exact, rel_tol=1e-4)

    # Verify directly on exact discrete-bar OW2 simulator (`close = open * (1 + alpha)`):
    st0 = W4.SimBranchState(
        cash_femto=round(nav_usd * W4.FEMTO_SCALE),
        qty_micro=np.array([0], dtype=np.int64),
        ow_perm_q32=np.array([0], dtype=np.int64),
        ow_trans_q32=np.array([0], dtype=np.int64),
        peak_nav_femto=round(nav_usd * W4.FEMTO_SCALE),
    )
    op_i64 = round(px_usd * W4.PRICE_TICK_SCALE)
    cl_i64 = round(px_usd * (1.0 + alpha_val) * W4.PRICE_TICK_SCALE)
    ev = W4.ExecutionViewV15(
        exec_day_int=17101,
        open_px_i64=np.array([op_i64], dtype=np.int64),
        close_px_i64=np.array([cl_i64], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=bool),
        adv_micro_exec=dv.adv_micro_causal,
    )
    q_opt = round((w_exact * nav_usd / px_usd) * W4.QTY_MICRO_SCALE)
    q_2x_bug = round((2.0 * w_exact * nav_usd / px_usd) * W4.QTY_MICRO_SCALE)
    _, nav_opt, res_opt, _ = W4.step_exact_ow2_branch_0femto(
        st0,
        np.array([q_opt], dtype=np.int64),
        ev,
        edge_half_spread_rel=np.array([0.0], dtype=np.float64),
        sigma_q32=dv.sigma_q32_causal,
        spec=spec,
        fee_ppb=0,
    )
    _, nav_2x, res_2x, _ = W4.step_exact_ow2_branch_0femto(
        st0,
        np.array([q_2x_bug], dtype=np.int64),
        ev,
        edge_half_spread_rel=np.array([0.0], dtype=np.float64),
        sigma_q32=dv.sigma_q32_causal,
        spec=spec,
        fee_ppb=0,
    )
    assert res_opt == 0 and res_2x == 0
    pnl_opt = nav_opt - st0.cash_femto
    pnl_2x = nav_2x - st0.cash_femto
    # `w* = a/(2*lam_q)` earns `+$2.08` while old `2*w* = a/lam_q` wipes out 100% of alpha (`<= 0`)!
    assert pnl_opt > 1 * W4.FEMTO_SCALE
    assert pnl_2x <= 0


def test_carbon_p0_03c_dual_ledger_delist_settlement_and_ow2_clamp_pullback() -> None:
    """Prove non-tautological dual-ledger `0-femto`, `delist_recovery_px_i64`, & `OW2` pullback."""
    spec = W4.Wave4ActionSpecV15(family="F2", ow_impact_mode=2)
    # 1) Independent dual-ledger check detects even a 1-femto fee/cash corruption!
    assert (
        W4.compute_dual_ledger_0femto_residual(
            cash_open_femto=1_000_000 * W4.FEMTO_SCALE,
            qty_open_micro=[100 * W4.QTY_MICRO_SCALE],
            open_px_i64=[100 * W4.PRICE_TICK_SCALE],
            settle_px_i64=[102 * W4.PRICE_TICK_SCALE],
            qty_exec_micro=[10 * W4.QTY_MICRO_SCALE],
            exec_px_i64=[101 * W4.PRICE_TICK_SCALE],
            total_fees_femto=500,
            nav_close_femto=(1_000_000 * W4.FEMTO_SCALE - 10 * 101 * W4.FEMTO_SCALE - 500)
            + 110 * 102 * W4.FEMTO_SCALE,
        )
        == 0
    )
    assert (
        W4.compute_dual_ledger_0femto_residual(
            cash_open_femto=1_000_000 * W4.FEMTO_SCALE,
            qty_open_micro=[100 * W4.QTY_MICRO_SCALE],
            open_px_i64=[100 * W4.PRICE_TICK_SCALE],
            settle_px_i64=[102 * W4.PRICE_TICK_SCALE],
            qty_exec_micro=[10 * W4.QTY_MICRO_SCALE],
            exec_px_i64=[101 * W4.PRICE_TICK_SCALE],
            total_fees_femto=500,
            nav_close_femto=(1_000_000 * W4.FEMTO_SCALE - 10 * 101 * W4.FEMTO_SCALE - 500)
            + 110 * 102 * W4.FEMTO_SCALE
            + 1,
        )
        == 1
    )

    # 2) `delist_recovery_px_i64` settles holdings to cash (`>=0` delist incl. `0`=-100%, `-1` ok)!
    st0 = W4.SimBranchState(
        cash_femto=500_000 * W4.FEMTO_SCALE,
        qty_micro=np.array([1_000, 1_000], dtype=np.int64) * W4.QTY_MICRO_SCALE,
        ow_perm_q32=np.zeros((2,), dtype=np.int64),
        ow_trans_q32=np.zeros((2,), dtype=np.int64),
        peak_nav_femto=700_000 * W4.FEMTO_SCALE,
    )
    ev_delist_partial = W4.ExecutionViewV15(
        exec_day_int=17101,
        open_px_i64=np.array([100, 100], dtype=np.int64) * W4.PRICE_TICK_SCALE,
        close_px_i64=np.array([100, 100], dtype=np.int64) * W4.PRICE_TICK_SCALE,
        exec_open_halt_mask=np.array([False, False], dtype=bool),
        adv_micro_exec=np.array([50_000, 50_000], dtype=np.int64) * W4.QTY_MICRO_SCALE,
        delist_recovery_px_i64=np.array([45 * W4.PRICE_TICK_SCALE, -1], dtype=np.int64),
    )
    ev_delist_zero = W4.ExecutionViewV15(
        exec_day_int=17101,
        open_px_i64=np.array([100, 100], dtype=np.int64) * W4.PRICE_TICK_SCALE,
        close_px_i64=np.array([100, 100], dtype=np.int64) * W4.PRICE_TICK_SCALE,
        exec_open_halt_mask=np.array([False, False], dtype=bool),
        adv_micro_exec=np.array([50_000, 50_000], dtype=np.int64) * W4.QTY_MICRO_SCALE,
        delist_recovery_px_i64=np.array([0, -1], dtype=np.int64),
    )
    st_p, nav_p, res_p, _ = W4.step_exact_ow2_branch_0femto(
        st0,
        np.zeros((2,), dtype=np.int64),
        ev_delist_partial,
        edge_half_spread_rel=np.zeros((2,), dtype=np.float64),
        sigma_q32=np.full((2,), round(0.02 * W4.Q32_ONE), dtype=np.int64),
        spec=spec,
    )
    st_z, nav_z, res_z, _ = W4.step_exact_ow2_branch_0femto(
        st0,
        np.zeros((2,), dtype=np.int64),
        ev_delist_zero,
        edge_half_spread_rel=np.zeros((2,), dtype=np.float64),
        sigma_q32=np.full((2,), round(0.02 * W4.Q32_ONE), dtype=np.int64),
        spec=spec,
    )
    assert res_p == 0 and res_z == 0
    assert int(st_p.qty_micro[0]) == 0 and int(st_z.qty_micro[0]) == 0
    assert int(st_p.qty_micro[1]) == 1_000 * W4.QTY_MICRO_SCALE
    assert nav_p - nav_z == 45_000 * W4.FEMTO_SCALE

    # 3) Clamp-consistent OW2 pullback on extreme distress sell (`op + ow_shift < 1` -> `ow_px=1`)
    # preserves `E1` & `0-femto` when spread=0, and fails closed when spread pushes `exec_px < 1`!
    st_dist = W4.SimBranchState(
        cash_femto=1_000_000 * W4.FEMTO_SCALE,
        qty_micro=np.array([1_000 * W4.QTY_MICRO_SCALE], dtype=np.int64),
        ow_perm_q32=np.array([0], dtype=np.int64),
        ow_trans_q32=np.array([0], dtype=np.int64),
        peak_nav_femto=2_000_000 * W4.FEMTO_SCALE,
    )
    ev_dist = W4.ExecutionViewV15(
        exec_day_int=17101,
        open_px_i64=np.array([1 * W4.PRICE_TICK_SCALE], dtype=np.int64),
        close_px_i64=np.array([1 * W4.PRICE_TICK_SCALE], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=bool),
        adv_micro_exec=np.array([1_000 * W4.QTY_MICRO_SCALE], dtype=np.int64),
    )
    # Sell exactly the 5% ADV cap (`T6-A-P0-01`) under extreme distress vol (`sigma = 200`)
    dq_dist = np.array([-50 * W4.QTY_MICRO_SCALE], dtype=np.int64)
    sig_dist = np.array([200 * W4.Q32_ONE], dtype=np.int64)
    st_pb, _, res_pb, _ = W4.step_exact_ow2_branch_0femto(
        st_dist,
        dq_dist,
        ev_dist,
        edge_half_spread_rel=np.array([0.0], dtype=np.float64),
        sigma_q32=sig_dist,
        spec=spec,
    )
    assert res_pb == 0
    assert int(st_pb.ow_perm_q32[0]) < 0 and int(st_pb.ow_trans_q32[0]) < 0
    with pytest.raises(W4.Wave4IntegrityError, match="EXEC_PX_BELOW_ONE_TICK"):
        W4.step_exact_ow2_branch_0femto(
            st_dist,
            dq_dist,
            ev_dist,
            edge_half_spread_rel=np.array([0.01], dtype=np.float64),
            sigma_q32=sig_dist,
            spec=spec,
        )


def test_carbon_p0_04_constant_feature_ood_fallback_and_1_over_n_ridge() -> None:
    """`[W4B-CARBON-P0-04]`: Constant pre-DEV feature triggers `OOD_SUPPORT_FALLBACK_GP`."""
    spec = W4.Wave4ActionSpecV15(family="F5")
    with pytest.raises(ValueError, match="RIDGE_ALPHA_TOO_SMALL"):
        W4.PairedDiffRiskPenalizedRidgeLCB(
            family="F5", recipe_sha256=spec.recipe_sha256(), ridge_alpha=1e-9
        )
    rng = np.random.default_rng(77)
    n_obs = 240
    x = rng.normal(0.0, 1.0, size=(n_obs, 6))
    x[:, 1] = 0.0  # Constant pre-DEV feature (e.g., flat book OW2 energy == 0.0)
    y = np.zeros((n_obs, 3), dtype=np.float64)
    y[:, 2] = 0.008 * x[:, 4] + 0.002 + rng.normal(0.0, 0.0005, size=n_obs)

    # Small `ridge_alpha = 1e-6` with constant column succeeds cleanly via `1/n` Gram scaling!
    critic = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F5",
        recipe_sha256=spec.recipe_sha256(),
        ridge_alpha=1e-6,
        n_boot=32,
        block_len=8,
        seed=77,
    )
    fit_res = critic.fit(x, y, recipe_sha256=spec.recipe_sha256())
    assert fit_res["gram_cond"] < 1e8

    # In-support (`x[1] == 0.0`) still picks `a_R_derisk`; ANY shock (`x[1] = 1e-4`) triggers OOD!
    act_in, diag_in = critic.predict_action(
        np.array([0.0, 0.0, 0.0, 0.0, 2.0, 0.0], dtype=np.float64)
    )
    assert act_in == "a_R_derisk" and diag_in["in_support"] is True

    act_ood, diag_ood = critic.predict_action(
        np.array([0.0, 1e-4, 0.0, 0.0, 2.0, 0.0], dtype=np.float64)
    )
    assert act_ood == "a_1_gp"
    assert diag_ood["mode"] == "OOD_SUPPORT_FALLBACK_GP"
    assert diag_ood["in_support"] is False
    assert diag_ood["constant_feature_ood"] is True


def test_carbon_p0_05_06_causal_embargo_stats_and_fail_closed_promotion_gate() -> None:
    """Verify `[W4B-CARBON-P0-05/06]` & `#985 P0-03/04` fail-closed statistical & gate guards."""
    # 1) Calibrator day inside 7-day embargo (`train_max < cal_max < oof_start`) rejected!
    pre_dev_days = np.arange(15600, 15600 + 600, dtype=np.int64)
    folds = W4.build_expanding_purged_oof_pre_dev_folds(
        pre_dev_days, n_folds=2, min_train_sessions=252
    )
    embargo_day = folds[0].train_max_day + 3  # strictly inside 7-day embargo!
    assert folds[0].train_max_day < embargo_day < folds[0].oof_start_day
    with pytest.raises(W4.Wave4CausalViolationError, match="BACKWARD_CALIBRATOR_LEAK"):
        W4.build_expanding_purged_oof_pre_dev_folds(
            pre_dev_days,
            n_folds=2,
            min_train_sessions=252,
            per_fold_cal_max_days=[embargo_day, folds[1].train_max_day],
        )

    # 2) `compute_factor_var05_onk` rejects non-PSD, asymmetric, and negative/bool `z_alpha`!
    w1 = np.array([1.0], dtype=np.float64)
    b1 = np.array([[0.1]], dtype=np.float64)
    d1 = np.array([0.0001], dtype=np.float64)
    with pytest.raises(ValueError, match="FACTOR_COV_NOT_PSD"):
        W4.compute_factor_var05_onk(w1, b1, np.array([[-10.0]], dtype=np.float64), d1)
    with pytest.raises(ValueError, match="FACTOR_COV_NOT_SYMMETRIC"):
        W4.compute_factor_var05_onk(
            np.array([0.5, 0.5], dtype=np.float64),
            np.eye(2, dtype=np.float64),
            np.array([[1.0, 5.0], [-5.0, 1.0]], dtype=np.float64),
            np.array([0.01, 0.01], dtype=np.float64),
        )
    with pytest.raises(ValueError, match="INVALID_Z_ALPHA"):
        W4.compute_factor_var05_onk(w1, b1, np.array([[1.0]], dtype=np.float64), d1, z_alpha=-1.64)

    # 3) `compute_deflated_sharpe_ratio` rejects `sr_trial_variance <= 0`, bools, & `n_trials=1`!
    rng = np.random.default_rng(19)
    rets = rng.normal(0.001, 0.01, size=60)
    with pytest.raises(ValueError, match="SR_TRIAL_VARIANCE_MUST_BE_POSITIVE"):
        W4.compute_deflated_sharpe_ratio(rets, n_trials=5, sr_trial_variance=-5.0)
    with pytest.raises(ValueError, match="N_TRIALS_TOO_SMALL"):
        W4.compute_deflated_sharpe_ratio(rets, n_trials=1, require_deflation=True)
    with pytest.raises(TypeError, match="N_TRIALS_MUST_BE_INT"):
        W4.compute_deflated_sharpe_ratio(rets, n_trials=True)  # type: ignore[arg-type]

    # 4) `compute_cpcv_pbo` rejects negative purge, `k_test_blocks=0`, & short blocks (`< 2p+4`)!
    mat_short = rng.normal(0.0, 0.01, size=(80, 4))
    mat_ok = rng.normal(0.0, 0.01, size=(240, 4))
    with pytest.raises(ValueError, match="NEGATIVE_PURGE_SESSIONS"):
        W4.compute_cpcv_pbo(mat_ok, n_blocks=8, k_test_blocks=2, purge_sessions=-5)
    with pytest.raises(ValueError, match="INVALID_K_TEST_BLOCKS"):
        W4.compute_cpcv_pbo(mat_ok, n_blocks=8, k_test_blocks=0, purge_sessions=7)
    with pytest.raises(ValueError, match="BLOCK_LEN_TOO_SHORT"):
        W4.compute_cpcv_pbo(mat_short, n_blocks=8, k_test_blocks=2, purge_sessions=7)

    # 5) Fail-closed `11+1` Promotion Gate (`#985 P0-03` + `#992 P0-06`)!
    # 5a) Default `step_sha256_verified` omitted -> HARD `REJECT`!
    kw_no_sha = _make_passing_gate_kwargs("F1")
    del kw_no_sha["step_sha256_verified"]
    assert W4.evaluate_wave4_v15_promotion_gate(**kw_no_sha)["verdict"] == "REJECT"

    # 5b) Missing `sample_sufficient` -> `INCONCLUSIVE` (NEVER `ADMIT`!)
    kw_no_ss = _make_passing_gate_kwargs("F1")
    del kw_no_ss["crash_01"]["sample_sufficient"]
    assert W4.evaluate_wave4_v15_promotion_gate(**kw_no_ss)["verdict"] == "INCONCLUSIVE"

    # 5c) Bool scalars, out-of-domain DSR/PBO/DD/ES05, cross-family XOR, low `n_trials`,
    #     bankruptcy `step_returns=-1.0`, and missing `step_returns` -> ALL HARD `REJECT`!
    for tag, mutate in (
        ("bool_dsr", lambda k: k.__setitem__("stat_01_dsr_net", True)),
        ("bool_pbo", lambda k: k.__setitem__("stat_02_pbo", False)),
        ("dsr_gt_1", lambda k: k.__setitem__("stat_01_dsr_net", 5.0)),
        ("pbo_lt_0", lambda k: k.__setitem__("stat_02_pbo", -0.1)),
        ("neg_dd", lambda k: k["rl_2x"].__setitem__("max_dd", -0.05)),
        ("dd_gt_1", lambda k: k["rl_2x"].__setitem__("max_dd", 1.25)),
        ("neg_es05", lambda k: k["rl_2x"].__setitem__("es05_loss", -0.01)),
        ("low_n_within", lambda k: k.__setitem__("stat_01_n_trials_within", 1)),
        ("low_n_global", lambda k: k.__setitem__("stat_01_n_trials_global", 4)),
        (
            "cross_family_xor",
            lambda k: k.__setitem__(
                "forecast_xor",
                W4.compute_7channel_bitwise_xor(
                    _make_sample_forecast_bundle(family="F2"),
                    _make_sample_forecast_bundle(family="F2"),
                ),
            ),
        ),
        (
            "bankruptcy_step_returns",
            lambda k: k["rl_2x"].__setitem__(
                "step_returns",
                np.concatenate([k["rl_2x"]["step_returns"][:-1], np.array([-1.0])]),
            ),
        ),
        ("missing_step_returns", lambda k: k["rl_2x"].pop("step_returns")),
    ):
        kw = _make_passing_gate_kwargs("F1")
        mutate(kw)
        res = W4.evaluate_wave4_v15_promotion_gate(**kw)
        assert res["verdict"] == "REJECT", f"Gate bypass {tag} got {res['verdict']}!"

    # 5d) `MaskedArray` / `float16` in `step_returns` MUST raise fail-closed (NEVER swallowed)!
    kw_ma = _make_passing_gate_kwargs("F1")
    kw_ma["rl_2x"]["step_returns"] = np.ma.masked_array(
        kw_ma["rl_2x"]["step_returns"],
        mask=np.zeros_like(kw_ma["rl_2x"]["step_returns"], dtype=bool),
    )
    with pytest.raises(W4.Wave4SealViolationError, match="MASKED_ARRAY_FORBIDDEN"):
        W4.evaluate_wave4_v15_promotion_gate(**kw_ma)
    kw_f16 = _make_passing_gate_kwargs("F1")
    kw_f16["rl_2x"]["step_returns"] = kw_f16["rl_2x"]["step_returns"].astype(np.float16)
    with pytest.raises(TypeError, match="STRICT_FP32_FP64_DTYPE_REQUIRED"):
        W4.evaluate_wave4_v15_promotion_gate(**kw_f16)


@settings(derandomize=True, database=None, max_examples=40, deadline=None)
@given(
    day_val=st.one_of(
        st.integers(min_value=-1_000_000, max_value=W4.MIN_VALID_EPOCH_DAY - 1),
        st.integers(min_value=W4.RESERVE_2006_START_DAY, max_value=W4.RESERVE_2009_END_DAY),
        st.integers(min_value=W4.DISCOVERY_MAX_EPOCH_DAY + 1, max_value=30_000),
        st.integers(min_value=(1 << 63), max_value=(1 << 64) - 1),
    )
)
def test_hypothesis_epoch_day_seals_never_bypassed(day_val: int) -> None:
    """Deterministic Hypothesis property: forbidden/overflow epoch days ALWAYS fail closed."""
    if day_val >= (1 << 63):
        arr = np.array([day_val], dtype=np.uint64)
    else:
        arr = np.array([day_val], dtype=np.int64)
    with pytest.raises(W4.Wave4SealViolationError):
        W4.validate_epoch_days_sealed(arr)


@settings(derandomize=True, database=None, max_examples=40, deadline=None)
@given(
    q0_sh=st.integers(min_value=-500, max_value=500),
    dq_sh=st.integers(min_value=-200, max_value=200),
    op_usd=st.integers(min_value=5, max_value=500),
    cl_usd=st.integers(min_value=1, max_value=600),
    halted=st.booleans(),
    delist_mode=st.sampled_from((-1, 0, 15)),
)
def test_hypothesis_ow2_0femto_dual_ledger_conservation(
    q0_sh: int,
    dq_sh: int,
    op_usd: int,
    cl_usd: int,
    halted: bool,
    delist_mode: int,
) -> None:
    """Deterministic Hypothesis property: exact `0-femto` conservation & `E1` over arbitrary ops."""
    spec = W4.Wave4ActionSpecV15(family="F1", ow_impact_mode=2, portfolio_mode="dollar_neutral")
    st0 = W4.SimBranchState(
        cash_femto=5_000_000 * W4.FEMTO_SCALE,
        qty_micro=np.array([q0_sh * W4.QTY_MICRO_SCALE], dtype=np.int64),
        ow_perm_q32=np.array([0], dtype=np.int64),
        ow_trans_q32=np.array([0], dtype=np.int64),
        peak_nav_femto=5_000_000 * W4.FEMTO_SCALE,
    )
    delist_px = -1 if delist_mode == -1 else delist_mode * W4.PRICE_TICK_SCALE
    ev = W4.ExecutionViewV15(
        exec_day_int=17101,
        open_px_i64=np.array([op_usd * W4.PRICE_TICK_SCALE], dtype=np.int64),
        close_px_i64=np.array([cl_usd * W4.PRICE_TICK_SCALE], dtype=np.int64),
        exec_open_halt_mask=np.array([halted], dtype=bool),
        adv_micro_exec=np.array([100_000 * W4.QTY_MICRO_SCALE], dtype=np.int64),
        delist_recovery_px_i64=np.array([delist_px], dtype=np.int64),
    )
    st1, _, res, _ = W4.step_exact_ow2_branch_0femto(
        st0,
        np.array([dq_sh * W4.QTY_MICRO_SCALE], dtype=np.int64),
        ev,
        edge_half_spread_rel=np.array([0.0005], dtype=np.float64),
        sigma_q32=np.array([round(0.02 * W4.Q32_ONE)], dtype=np.int64),
        spec=spec,
    )
    assert res == 0
    if delist_mode >= 0:
        assert int(st1.qty_micro[0]) == 0


@settings(derandomize=True, database=None, max_examples=40, deadline=None)
@given(
    losses=st.lists(
        st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=60,
    ),
    shift=st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
    alpha=st.floats(min_value=0.02, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_rockafellar_uryasev_es_axioms(
    losses: list[float], shift: float, alpha: float
) -> None:
    """Deterministic Hypothesis property: coherent translation invariance & bounds on `ES_alpha`."""
    arr = np.asarray(losses, dtype=np.float64)
    es0 = W4.compute_rockafellar_uryasev_es(arr, alpha=alpha)
    es1 = W4.compute_rockafellar_uryasev_es(arr + shift, alpha=alpha)
    assert math.isclose(es1, es0 + shift, rel_tol=1e-9, abs_tol=1e-11)
    assert es0 >= float(np.mean(arr)) - 1e-11
    assert es0 <= float(np.max(arr)) + 1e-11


def test_t5_r2_p0_01_02_03_nested_dtypes_object_queue_and_reserve_folds() -> None:
    """Close `T5-R2-P0-01/02/03`: nested sub-FP32/MaskedArray/longdouble, object queue, folds."""
    # P0-01: mixed list with `np.float16`, nested `MaskedArray`, `longdouble`, `deque` rejected!
    mixed_f16 = [np.float16(1.0)] + [0.0] * 5
    with pytest.raises(TypeError, match="STRICT_FP32_FP64_DTYPE_REQUIRED"):
        W4.validate_strict_fp32_fp64_array(mixed_f16, name="mixed_f16")
    sp = W4.Wave4ActionSpecV15(family="F1")
    cr_off = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F1", recipe_sha256=sp.recipe_sha256(), enabled=False
    )
    with pytest.raises(TypeError, match="STRICT_FP32_FP64_DTYPE_REQUIRED"):
        cr_off.predict_action(mixed_f16)  # type: ignore[arg-type]
    kw_m16 = _make_passing_gate_kwargs("F1")
    kw_m16["rl_2x"]["step_returns"] = [np.float16(0.01)] + [0.0] * 95
    with pytest.raises(TypeError, match="STRICT_FP32_FP64_DTYPE_REQUIRED"):
        W4.evaluate_wave4_v15_promotion_gate(**kw_m16)
    nested_ma = [np.ma.array([1, 2], mask=[0, 1])]
    with pytest.raises(W4.Wave4SealViolationError, match="MASKED_ARRAY_FORBIDDEN"):
        W4.validate_strict_int_array(nested_ma, name="nested_ma_int")
    with pytest.raises(W4.Wave4SealViolationError, match="MASKED_ARRAY_FORBIDDEN"):
        W4.validate_strict_bool_array(nested_ma, name="nested_ma_bool")
    with pytest.raises(TypeError, match="STRICT_FP32_FP64_DTYPE_REQUIRED"):
        W4.validate_strict_fp32_fp64_array(np.array([1.0], dtype=np.longdouble), name="ld")

    # P0-02: `np.ndarray(dtype=object)` payload deep-copy isolation & `max_calendar_gap_days <= 30`
    q_obj = W4.MaturedOriginLagQueue(min_lag_sessions=2, max_calendar_gap_days=30)
    obj_arr = np.empty(1, dtype=object)
    obj_arr[0] = {"vals": [1.0]}
    q_obj.pop_matured(17100)
    q_obj.push_origin(origin_day=17100, maturity_day=17102, payload=obj_arr)
    obj_arr[0]["vals"][0] = 999.0
    assert q_obj.pop_matured(17101) == []
    popped = q_obj.pop_matured(17102)
    assert len(popped) == 1
    assert popped[0].payload[0]["vals"][0] == 1.0
    with pytest.raises(W4.Wave4SealViolationError, match="MAX_CALENDAR_GAP_EXCEEDS_30"):
        W4.MaturedOriginLagQueue(max_calendar_gap_days=2000)
    with pytest.raises(W4.Wave4SealViolationError, match="MAX_CALENDAR_GAP_EXCEEDS_30"):
        W4.MaturedOriginLagQueue(max_calendar_gap_days=31)

    # P0-03: OOF fold parameter floors & Reserve-spanning horizon K guard!
    pre_days = np.arange(15600, 15600 + 600, dtype=np.int64)
    with pytest.raises(ValueError, match="MIN_TRAIN_SESSIONS_MUST_BE_GE_1"):
        W4.build_expanding_purged_oof_pre_dev_folds(pre_days, min_train_sessions=0)
    with pytest.raises(ValueError, match="HORIZON_K_MUST_BE_GE_1"):
        W4.build_expanding_purged_oof_pre_dev_folds(pre_days, horizon_k=0)
    with pytest.raises(W4.Wave4CausalViolationError, match="H_O2O_MATURITY_LAG_MUST_BE_GE_2"):
        W4.build_expanding_purged_oof_pre_dev_folds(pre_days, label_maturity_lag=1)
    reserve_bridge_days = np.array(
        list(range(13000, 13149)) + list(range(14610, 14710)), dtype=np.int64
    )
    with pytest.raises(W4.Wave4SealViolationError, match="OOF_FOLD_HORIZON_SPANS_RESERVE"):
        W4.build_expanding_purged_oof_pre_dev_folds(
            reserve_bridge_days, n_folds=2, min_train_sessions=100, horizon_k=5
        )


def test_t5_r2_p0_04_05_06_pov_uint_derisk_dn_and_ow2_gp_coherence() -> None:
    """Close `T5-R2-P0-04/05/06`: exact POV/uint frozen, DN `a_R_derisk`, & `cost_mult` GP."""
    # P0-04a: Exact integer POV cap without FP64 rounding bloat!
    cap = W4.compute_exact_pov_cap_micro(
        np.array([9_999_999_999_999_999], dtype=np.int64),
        max_adv_participation=0.05,
        lot_size_micro=1_000,
    )
    assert int(cap[0]) == 499_999_999_999_000

    # P0-04b: Unsigned `uint32`/`uint64` `live_qty_micro` on frozen asset MUST stay 0 on all 4 arms!
    for u_dtype in (np.uint32, np.uint64):
        dv_u = W4.DecisionViewV15(
            day_int=17100,
            asset_ids=np.array([1], dtype=np.int64),
            prev_close_px_i64=np.array([100 * W4.PRICE_TICK_SCALE], dtype=np.int64),
            adv_usd_causal=np.array([5_000_000.0], dtype=np.float64),
            adv_micro_causal=np.array([50_000 * W4.QTY_MICRO_SCALE], dtype=np.int64),
            sigma_q32_causal=np.array([round(0.02 * W4.Q32_ONE)], dtype=np.int64),
            asof_tradable=np.array([False], dtype=bool),
            active_pit_mask=np.array([False], dtype=bool),
            live_qty_micro=np.array([1_000], dtype=u_dtype),
            live_nav_femto=1_000_000 * W4.FEMTO_SCALE,
            peak_nav_femto=1_000_000 * W4.FEMTO_SCALE,
            margin_headroom=0.80,
            ow_perm_q32=np.array([0], dtype=np.int64),
            ow_trans_q32=np.array([0], dtype=np.int64),
            edge_half_spread_rel=np.array([0.0004], dtype=np.float64),
            stale_age_sessions=np.array([0], dtype=np.int64),
        )
        assert dv_u.live_qty_micro.dtype == np.int64
        assert not dv_u.live_qty_micro.flags.writeable
        props_u = W4.build_a1_plus_action_proposals(
            decision_view=dv_u,
            alpha_t=np.array([-0.05], dtype=np.float64),
            sigma_t=np.array([0.02], dtype=np.float64),
            epistemic_t=np.array([0.002], dtype=np.float64),
            fp_up_t=np.array([0.2], dtype=np.float64),
            fp_down_t=np.array([0.7], dtype=np.float64),
            spec=W4.Wave4ActionSpecV15(family="F1", portfolio_mode="long_only"),
        )
        for aname in W4.ACTION_NAMES_A1_PLUS:
            assert int(props_u.qty_by_action[aname][0]) == 0

    # P0-05: Dollar-neutral PIT-exit `a_R_derisk` NEVER opens new positions or flips signs!
    q = W4.QTY_MICRO_SCALE
    dv_dn = _make_sample_decision_view(
        n_assets=3,
        live_qty_micro=np.array([1_000 * q, -1_000 * q, 0], dtype=np.int64),
        active_pit_mask=np.array([False, True, True], dtype=bool),
        adv_usd=5_000_000.0,
        nav_usd=1_000_000.0,
        price_usd=100.0,
    )
    spec_dn = W4.Wave4ActionSpecV15(
        family="F2", portfolio_mode="dollar_neutral", max_abs_weight=0.25, gross_leverage_cap=1.0
    )
    props_dn = W4.build_a1_plus_action_proposals(
        decision_view=dv_dn,
        alpha_t=np.array([0.0, 0.0, 0.05], dtype=np.float64),
        sigma_t=np.full((3,), 0.02, dtype=np.float64),
        epistemic_t=np.full((3,), 0.002, dtype=np.float64),
        fp_up_t=np.full((3,), 0.3, dtype=np.float64),
        fp_down_t=np.full((3,), 0.3, dtype=np.float64),
        spec=spec_dn,
    )
    dq_r = props_dn.qty_by_action["a_R_derisk"]
    assert np.array_equal(dq_r, np.array([-1_000 * q, 1_000 * q, 0], dtype=np.int64))
    assert int(np.sum(dv_dn.live_qty_micro + dq_r)) == 0

    # P0-06: GP uses `cost_mult`-scaled OW2 lambdas + physical `sigma_q32_causal` & `adv_micro*px`!
    op_px = 100 * W4.PRICE_TICK_SCALE
    adv_m = 10_000 * q  # $1M physical ADV
    sig_q32 = round(0.02 * W4.Q32_ONE)
    spec_4x = W4.Wave4ActionSpecV15(
        family="F1",
        portfolio_mode="long_only",
        ow_impact_mode=2,
        max_abs_weight=0.50,
        gross_leverage_cap=1.0,
        max_adv_participation=0.05,
        gp_risk_aversion_gamma=1e-9,
        gp_cost_safety_margin=0.0,
        ow_gamma_q32=W4.Q32_ONE // 2,
        ow_lam_perm_q32=0,
        ow_lam_trans_q32=round(0.25 * W4.Q32_ONE),
        cost_mult=4.0,
    )
    _, lam_t_eff = W4.compute_effective_ow2_lambdas_q32(spec_4x)
    at_4x = W4.compute_ow2_alpha_q64_exact(op_px, adv_m, sig_q32, lam_t_eff)
    # Pre-existing positive transient impact from prior 200-share buy (`cost_mult=4x`)
    jt_prior = W4.trunc0_div_int(at_4x * op_px * (200 * q), W4.FEMTO_SCALE * W4.Q32_ONE)
    dv_oh = W4.DecisionViewV15(
        day_int=17100,
        asset_ids=np.array([1], dtype=np.int64),
        prev_close_px_i64=np.array([op_px], dtype=np.int64),
        adv_usd_causal=np.array([50_000_000.0], dtype=np.float64),  # deliberately wrong proxy
        adv_micro_causal=np.array([adv_m], dtype=np.int64),  # true physical $1M ADV!
        sigma_q32_causal=np.array([sig_q32], dtype=np.int64),  # true physical 2% vol!
        asof_tradable=np.array([True], dtype=bool),
        active_pit_mask=np.array([True], dtype=bool),
        live_qty_micro=np.array([1_000 * q], dtype=np.int64),
        live_nav_femto=1_000_000 * W4.FEMTO_SCALE,
        peak_nav_femto=1_000_000 * W4.FEMTO_SCALE,
        margin_headroom=1.0,
        ow_perm_q32=np.array([0], dtype=np.int64),
        ow_trans_q32=np.array([jt_prior], dtype=np.int64),
        edge_half_spread_rel=np.array([0.0], dtype=np.float64),
        stale_age_sessions=np.array([0], dtype=np.int64),
    )
    gp_4x = W4.solve_ow2_repaired_gp_step(
        alpha=np.array([0.0], dtype=np.float64),
        sigma=np.array([0.08], dtype=np.float64),  # different predictive sigma
        decision_view=dv_oh,
        spec=spec_4x,
    )
    # Overhang = 0.5 * (4 * 0.25 * 0.02 * (20_000 / 1_000_000)) = 0.0002 -> GP sells ~50 shares!
    assert math.isclose(float(gp_4x.ow2_pretrade_overhang[0]), 0.0002, rel_tol=1e-4)
    assert float(gp_4x.delta_weights[0]) < -0.004  # unwinds overhang instead of sitting still!
    # Verify actual simulator earns strictly positive PnL from that GP overhang unwind!
    dq_sell = round(float(gp_4x.delta_weights[0]) * 1_000_000.0 / 100.0) * q
    st_oh = W4.SimBranchState(
        cash_femto=900_000 * W4.FEMTO_SCALE,
        qty_micro=np.array([1_000 * q], dtype=np.int64),
        ow_perm_q32=np.array([0], dtype=np.int64),
        ow_trans_q32=np.array([jt_prior], dtype=np.int64),
        peak_nav_femto=1_000_000 * W4.FEMTO_SCALE,
    )
    ev_flat = W4.ExecutionViewV15(
        exec_day_int=17101,
        open_px_i64=np.array([op_px], dtype=np.int64),
        close_px_i64=np.array([op_px], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=bool),
        adv_micro_exec=np.array([adv_m], dtype=np.int64),
    )
    _, nav_sell, res_s, _ = W4.step_exact_ow2_branch_0femto(
        st_oh,
        np.array([dq_sell], dtype=np.int64),
        ev_flat,
        edge_half_spread_rel=np.array([0.0], dtype=np.float64),
        sigma_q32=np.array([sig_q32], dtype=np.int64),
        spec=spec_4x,
        fee_ppb=0,
    )
    assert res_s == 0
    assert nav_sell > 1_000_000 * W4.FEMTO_SCALE


def test_t5_r2_p0_07_08_09_and_p1_03_04_ow2_energy_state_marks_and_spread() -> None:
    """Close `T5-R2-P0-07/08/09` & `P1-03/04`: OW2 domain, strict state, halted marks, spread."""
    # P0-07: Reject invalid `ow_gamma_q32`, negative lambdas, non-positive `cost_mult`, mode != 2!
    with pytest.raises(ValueError, match="INVALID_OW_GAMMA_Q32"):
        W4.Wave4ActionSpecV15(family="F1", ow_gamma_q32=3 * W4.Q32_ONE)
    with pytest.raises(ValueError, match="INVALID_OW_GAMMA_Q32"):
        W4.Wave4ActionSpecV15(family="F1", ow_gamma_q32=-1)
    with pytest.raises(ValueError, match="INVALID_COST_MULT"):
        W4.Wave4ActionSpecV15(family="F1", cost_mult=-1.0)
    with pytest.raises(ValueError, match="INVALID_OW_LAM_TRANS_Q32"):
        W4.Wave4ActionSpecV15(family="F1", ow_lam_trans_q32=-1)
    with pytest.raises(ValueError, match="INVALID_OW_LAM_PERM_Q32"):
        W4.Wave4ActionSpecV15(family="F1", ow_lam_perm_q32=-1)

    p = W4.PRICE_TICK_SCALE
    q = W4.QTY_MICRO_SCALE
    f = W4.FEMTO_SCALE
    st0 = W4.SimBranchState(
        cash_femto=1_000 * f,
        qty_micro=np.array([-1 * q], dtype=np.int64),
        ow_perm_q32=np.array([0], dtype=np.int64),
        ow_trans_q32=np.array([0], dtype=np.int64),
        peak_nav_femto=1_000 * f,
        last_valid_mark_px_i64=np.array([100 * p], dtype=np.int64),
    )
    ev_ok = W4.ExecutionViewV15(
        exec_day_int=17101,
        open_px_i64=np.array([100 * p], dtype=np.int64),
        close_px_i64=np.array([100 * p], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=bool),
        adv_micro_exec=np.array([50_000 * q], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="STEP_EXACT_OW2_REQUIRES_MODE_2"):
        W4.step_exact_ow2_branch_0femto(
            st0,
            np.array([0], dtype=np.int64),
            ev_ok,
            edge_half_spread_rel=np.array([0.0], dtype=np.float64),
            sigma_q32=np.array([round(0.02 * W4.Q32_ONE)], dtype=np.int64),
            spec=W4.Wave4ActionSpecV15(family="F1", ow_impact_mode=1),
        )

    # P0-08: Post-init float32 state mutation & float/mismatched dual-ledger inputs rejected!
    st_bad = st0.clone()
    st_bad.ow_trans_q32 = np.array([float(W4.Q32_ONE)], dtype=np.float32)
    with pytest.raises(TypeError, match="INTEGER_DTYPE_REQUIRED"):
        W4.step_exact_ow2_branch_0femto(
            st_bad,
            np.array([0], dtype=np.int64),
            ev_ok,
            edge_half_spread_rel=np.array([0.0], dtype=np.float64),
            sigma_q32=np.array([round(0.02 * W4.Q32_ONE)], dtype=np.int64),
            spec=W4.Wave4ActionSpecV15(family="F1"),
        )
    with pytest.raises(TypeError, match="STRICT_INT_REQUIRED"):
        W4.compute_dual_ledger_0femto_residual(
            cash_open_femto=100,
            qty_open_micro=[1],
            open_px_i64=[10],
            settle_px_i64=[10],
            qty_exec_micro=[0],
            exec_px_i64=[0],
            total_fees_femto=0.5,  # type: ignore[arg-type]
            nav_close_femto=110,
        )
    with pytest.raises(ValueError, match="DUAL_LEDGER_LENGTH_MISMATCH"):
        W4.compute_dual_ledger_0femto_residual(
            cash_open_femto=100,
            qty_open_micro=[1, 2],
            open_px_i64=[10],
            settle_px_i64=[10, 10],
            qty_exec_micro=[0, 0],
            exec_px_i64=[0, 0],
            total_fees_femto=0,
            nav_close_femto=130,
        )

    # P0-09: Non-halted active `close==0` rejected; halted short carries forward `100*P` mark!
    with pytest.raises(ValueError, match="requires positive close_px_i64"):
        W4.ExecutionViewV15(
            exec_day_int=17101,
            open_px_i64=np.array([100 * p], dtype=np.int64),
            close_px_i64=np.array([0], dtype=np.int64),
            exec_open_halt_mask=np.array([False], dtype=bool),
            adv_micro_exec=np.array([50_000 * q], dtype=np.int64),
        )
    ev_halted_zero = W4.ExecutionViewV15(
        exec_day_int=17101,
        open_px_i64=np.array([0], dtype=np.int64),
        close_px_i64=np.array([0], dtype=np.int64),
        exec_open_halt_mask=np.array([True], dtype=bool),
        adv_micro_exec=np.array([0], dtype=np.int64),
    )
    st_h, nav_h, res_h, _ = W4.step_exact_ow2_branch_0femto(
        st0,
        np.array([1 * q], dtype=np.int64),
        ev_halted_zero,
        edge_half_spread_rel=np.array([0.0004], dtype=np.float64),
        sigma_q32=np.array([round(0.02 * W4.Q32_ONE)], dtype=np.int64),
        spec=W4.Wave4ActionSpecV15(family="F1"),
    )
    assert res_h == 0
    assert nav_h == 900 * f  # NOT 1,000 * f (zero phantom short gain!)
    assert int(st_h.qty_micro[0]) == -1 * q
    # Active halted position with NO prior positive mark fails closed!
    st_nomark = W4.SimBranchState(
        cash_femto=1_000 * f,
        qty_micro=np.array([-1 * q], dtype=np.int64),
        ow_perm_q32=np.array([0], dtype=np.int64),
        ow_trans_q32=np.array([0], dtype=np.int64),
        peak_nav_femto=1_000 * f,
    )
    with pytest.raises(W4.Wave4IntegrityError, match="MISSING_POSITIVE_MARK_ON_ACTIVE_POSITION"):
        W4.step_exact_ow2_branch_0femto(
            st_nomark,
            np.array([0], dtype=np.int64),
            ev_halted_zero,
            edge_half_spread_rel=np.array([0.0], dtype=np.float64),
            sigma_q32=np.array([round(0.02 * W4.Q32_ONE)], dtype=np.int64),
            spec=W4.Wave4ActionSpecV15(family="F1"),
        )

    # P1-03: Exact rational/ppb adverse spread (`0.0004 * 100*P == 40_000_000`, zero +1 bloat!)
    spec_0imp = W4.Wave4ActionSpecV15(family="F1", ow_lam_perm_q32=0, ow_lam_trans_q32=0)
    st_flat = W4.SimBranchState(
        cash_femto=10_000 * f,
        qty_micro=np.array([0], dtype=np.int64),
        ow_perm_q32=np.array([0], dtype=np.int64),
        ow_trans_q32=np.array([0], dtype=np.int64),
        peak_nav_femto=10_000 * f,
    )
    st_rel, nav_rel, res_rel, gross_rel = W4.step_exact_ow2_branch_0femto(
        st_flat,
        np.array([1 * q], dtype=np.int64),
        ev_ok,
        edge_half_spread_rel=np.array([0.0004], dtype=np.float64),
        sigma_q32=np.array([round(0.02 * W4.Q32_ONE)], dtype=np.int64),
        spec=spec_0imp,
        fee_ppb=0,
    )
    _, nav_ppb, res_ppb, gross_ppb = W4.step_exact_ow2_branch_0femto(
        st_flat,
        np.array([1 * q], dtype=np.int64),
        ev_ok,
        edge_half_spread_rel=np.array([0.0004], dtype=np.float64),
        edge_half_spread_ppb=np.array([400_000], dtype=np.int64),
        sigma_q32=np.array([round(0.02 * W4.Q32_ONE)], dtype=np.int64),
        spec=spec_0imp,
        fee_ppb=0,
    )
    assert res_rel == 0 and res_ppb == 0
    assert gross_rel == gross_ppb == (100 * p + 40_000_000) * q
    assert nav_rel == nav_ppb

    # P1-04 + T6-A-P0-01: UNCONDITIONAL monotonic execution day & exec POV cap enforcement!
    with pytest.raises(W4.Wave4CausalViolationError, match="NON_MONOTONIC_EXEC_DAY"):
        W4.step_exact_ow2_branch_0femto(
            st_rel,
            np.array([0], dtype=np.int64),
            ev_ok,  # same exec_day_int=17101 <= last_exec_day_int=17101
            edge_half_spread_rel=np.array([0.0004], dtype=np.float64),
            sigma_q32=np.array([round(0.02 * W4.Q32_ONE)], dtype=np.int64),
            spec=spec_0imp,
        )
    with pytest.raises(W4.Wave4IntegrityError, match="EXEC_ORDER_EXCEEDS_ADV_POV_CAP"):
        W4.step_exact_ow2_branch_0femto(
            st_flat,
            np.array([3_000 * q], dtype=np.int64),  # 6% > 5% of 50,000 ADV (default spec cap)!
            ev_ok,
            edge_half_spread_rel=np.array([0.0004], dtype=np.float64),
            sigma_q32=np.array([round(0.02 * W4.Q32_ONE)], dtype=np.int64),
            spec=spec_0imp,
        )
    with pytest.raises(W4.Wave4IntegrityError, match="EXEC_ORDER_EXCEEDS_ADV_POV_CAP"):
        W4.step_exact_ow2_branch_0femto(
            st_flat,
            np.array([3_000 * q], dtype=np.int64),  # 6% > 5% of 50,000 ADV!
            ev_ok,
            edge_half_spread_rel=np.array([0.0004], dtype=np.float64),
            sigma_q32=np.array([round(0.02 * W4.Q32_ONE)], dtype=np.int64),
            spec=spec_0imp,
            enforce_exec_pov_cap=0.05,
        )


def test_t5_r2_p0_10_11_antisymmetric_continuation_and_bundle_identity() -> None:
    """Close `T5-R2-P0-10/11`: antisymmetric continuation credit & bundle horizon/asset/SHA."""
    # P0-10a: Exact antisymmetry `U(a, g) == -U(g, a)` with non-zero weights, energy, ES, & halts!
    u_ag = W4.compute_unbiased_differential_continuation_target(
        nav_end_action_usd=1_005_000.0,
        nav_end_gp_usd=1_000_000.0,
        jt_end_action_q32=np.array([50_000, -10_000], dtype=np.int64),
        jt_end_gp_q32=np.array([10_000, 20_000], dtype=np.int64),
        weights_end_action=np.array([0.25, 0.05], dtype=np.float64),
        weights_end_gp=np.array([0.00, 0.15], dtype=np.float64),
        edge_half_spread_end=np.array([0.001, 0.001], dtype=np.float64),
        impact_quad_end=np.array([0.002, 0.002], dtype=np.float64),
        branch_loss_action=0.02,
        branch_loss_gp=0.015,
        zeta_gp_es05=0.01,
        halted_mask_end=np.array([True, False], dtype=bool),
    )
    u_ga = W4.compute_unbiased_differential_continuation_target(
        nav_end_action_usd=1_000_000.0,
        nav_end_gp_usd=1_005_000.0,
        jt_end_action_q32=np.array([10_000, 20_000], dtype=np.int64),
        jt_end_gp_q32=np.array([50_000, -10_000], dtype=np.int64),
        weights_end_action=np.array([0.00, 0.15], dtype=np.float64),
        weights_end_gp=np.array([0.25, 0.05], dtype=np.float64),
        edge_half_spread_end=np.array([0.001, 0.001], dtype=np.float64),
        impact_quad_end=np.array([0.002, 0.002], dtype=np.float64),
        branch_loss_action=0.015,
        branch_loss_gp=0.02,
        zeta_gp_es05=0.01,
        halted_mask_end=np.array([True, False], dtype=bool),
    )
    assert math.isclose(u_ag + u_ga, 0.0, abs_tol=1e-15)

    # P0-10b: Real simulator paired rollout where GP over-trades flat bar -> `a_0_mand` beats GP >0!
    p = W4.PRICE_TICK_SCALE
    q = W4.QTY_MICRO_SCALE
    f = W4.FEMTO_SCALE
    spec_r = W4.Wave4ActionSpecV15(
        family="F1",
        portfolio_mode="long_only",
        max_abs_weight=0.25,
        gross_leverage_cap=1.0,
        gp_cost_safety_margin=0.0,
    )
    dv_r = _make_sample_decision_view(n_assets=1, live_qty_micro=np.array([0], dtype=np.int64))
    props_r = W4.build_a1_plus_action_proposals(
        decision_view=dv_r,
        alpha_t=np.array([0.0019], dtype=np.float64),
        sigma_t=np.array([0.02], dtype=np.float64),
        epistemic_t=np.array([0.002], dtype=np.float64),
        fp_up_t=np.array([0.35], dtype=np.float64),
        fp_down_t=np.array([0.25], dtype=np.float64),
        spec=spec_r,
    )
    assert int(props_r.qty_by_action["a_0_mand"][0]) == 0
    assert int(props_r.qty_by_action["a_1_gp"][0]) > 0
    st_r = W4.SimBranchState(
        cash_femto=1_000_000 * f,
        qty_micro=np.array([0], dtype=np.int64),
        ow_perm_q32=np.array([0], dtype=np.int64),
        ow_trans_q32=np.array([0], dtype=np.int64),
        peak_nav_femto=1_000_000 * f,
    )
    ev_r = W4.ExecutionViewV15(
        exec_day_int=17101,
        open_px_i64=np.array([100 * p], dtype=np.int64),
        close_px_i64=np.array([100 * p], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=bool),
        adv_micro_exec=dv_r.adv_micro_causal,
    )
    st_m, nav_m, res_m, _ = W4.step_exact_ow2_branch_0femto(
        st_r,
        props_r.qty_by_action["a_0_mand"],
        ev_r,
        edge_half_spread_rel=np.array([0.001], dtype=np.float64),
        sigma_q32=dv_r.sigma_q32_causal,
        spec=spec_r,
        fee_ppb=500_000,
    )
    st_g, nav_g, res_g, _ = W4.step_exact_ow2_branch_0femto(
        st_r,
        props_r.qty_by_action["a_1_gp"],
        ev_r,
        edge_half_spread_rel=np.array([0.001], dtype=np.float64),
        sigma_q32=dv_r.sigma_q32_causal,
        spec=spec_r,
        fee_ppb=500_000,
    )
    assert res_m == 0 and res_g == 0 and nav_m > nav_g
    u_real = W4.compute_unbiased_differential_continuation_target(
        nav_end_action_usd=float(nav_m) / float(f),
        nav_end_gp_usd=float(nav_g) / float(f),
        jt_end_action_q32=st_m.ow_trans_q32,
        jt_end_gp_q32=st_g.ow_trans_q32,
        weights_end_action=np.array([0.0], dtype=np.float64),
        weights_end_gp=props_r.weights_by_action["a_1_gp"],
        edge_half_spread_end=np.array([0.001], dtype=np.float64),
        impact_quad_end=np.array([0.001], dtype=np.float64),
        branch_loss_action=0.0,
        branch_loss_gp=float(1_000_000 * f - nav_g) / float(1_000_000 * f),
        zeta_gp_es05=0.01,
        halted_mask_end=np.array([False], dtype=bool),
    )
    assert u_real > 0.0  # Old P0-10 artificial unwind toll inverted this to negative!

    # P0-11: Bundle horizon, asset_ids alignment, and tampered `forecast_sha256` ALL caught!
    sp1 = W4.Wave4ActionSpecV15(family="F1", horizon_name="H_O2O")
    cr1 = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F1", recipe_sha256=sp1.recipe_sha256(), enabled=False
    )
    ad1 = W4.StandaloneFamilyRLAdapter(spec=sp1, critic=cr1)
    dv_rev = W4.DecisionViewV15(
        day_int=17100,
        asset_ids=np.array([2, 1], dtype=np.int64),  # reversed vs bundle [1, 2]!
        prev_close_px_i64=np.full((2,), 100 * p, dtype=np.int64),
        adv_usd_causal=np.full((2,), 5_000_000.0, dtype=np.float64),
        adv_micro_causal=np.full((2,), 50_000 * q, dtype=np.int64),
        sigma_q32_causal=np.full((2,), round(0.02 * W4.Q32_ONE), dtype=np.int64),
        asof_tradable=np.ones((2,), dtype=bool),
        active_pit_mask=np.ones((2,), dtype=bool),
        live_qty_micro=np.zeros((2,), dtype=np.int64),
        live_nav_femto=1_000_000 * f,
        peak_nav_femto=1_000_000 * f,
        margin_headroom=0.80,
        ow_perm_q32=np.zeros((2,), dtype=np.int64),
        ow_trans_q32=np.zeros((2,), dtype=np.int64),
        edge_half_spread_rel=np.full((2,), 0.0004, dtype=np.float64),
        stale_age_sessions=np.zeros((2,), dtype=np.int64),
    )
    bnd_2 = _make_sample_forecast_bundle(family="F1", n_steps=2, n_assets=2)
    with pytest.raises(W4.Wave4IntegrityError, match="FORECAST_ASSET_ID_ALIGNMENT_MISMATCH"):
        ad1.select_order_qty_micro(decision_view=dv_rev, forecast_bundle=bnd_2, session_idx=0)
    bnd_h126 = W4.make_frozen_forecast_bundle_v15(
        family="F1",
        horizon_name="H_126D",
        checkpoint_provenance_sha256=VALID_SHA,
        day_ints=bnd_2.day_ints,
        alpha_seq=bnd_2.alpha_seq,
        sigma_seq=bnd_2.sigma_seq,
        quantiles_seq=bnd_2.quantiles_seq,
        epistemic_score_seq=bnd_2.epistemic_score_seq,
        fp_up_seq=bnd_2.fp_up_seq,
        fp_down_seq=bnd_2.fp_down_seq,
        fp_survive_seq=bnd_2.fp_survive_seq,
    )
    dv_2 = _make_sample_decision_view(n_assets=2)
    with pytest.raises(W4.Wave4IntegrityError, match="FORECAST_HORIZON_MISMATCH"):
        ad1.select_order_qty_micro(decision_view=dv_2, forecast_bundle=bnd_h126, session_idx=0)
    assert W4.compute_7channel_bitwise_xor(bnd_2, bnd_h126)["all_zero"] is False
    bnd_tampered = _make_sample_forecast_bundle(family="F1", n_steps=2, n_assets=2)
    object.__setattr__(bnd_tampered, "forecast_sha256", "0" * 64)
    xor_tamp = W4.compute_7channel_bitwise_xor(bnd_2, bnd_tampered)
    assert xor_tamp["sha256_match"] is False and xor_tamp["all_zero"] is False


def test_t5_r2_p0_12_to_17_and_p1_01_02_05_certification_hardening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close `T5-R2-P0-12..17` & `P1-01/02/05`: receipts, trajectories, VaR, DSR, PBO, Ridge."""
    # P0-12a: `"False"` string in `stress_01` fails closed (`is not True`)!
    cells = _make_passing_stress_27()
    cells[(1, 1, 1)]["zero_physics_violations"] = "False"
    s_bad = W4.evaluate_stress_01_27cell(cells)
    assert s_bad["stress_01_pass"] is False
    assert (1, 1, 1) in s_bad["physics_fail_cells"]

    # P0-12b: Forged internal receipt fields & mismatched comparator family/recipe -> HARD `REJECT`!
    for tag, mut in (
        ("xor_after_fam", lambda k: k["forecast_xor"].__setitem__("after_family", "F2")),
        (
            "xor_ch_nonzero",
            lambda k: k["forecast_xor"]["per_channel_or_xor"].__setitem__("sigma", 1),
        ),
        ("xor_sha_diff", lambda k: k["forecast_xor"].__setitem__("after_sha256", "0" * 64)),
        ("xor_sha_nonhex", lambda k: k["forecast_xor"].__setitem__("after_sha256", "g" * 64)),
        ("ckpt_empty_keys", lambda k: k["checkpoint_manifest"].__setitem__("restored_keys", [])),
        ("stress_present_0", lambda k: k["stress_01"].__setitem__("n_cells_present", 0)),
        ("entry_disc_low", lambda k: k["entry_01"].__setitem__("discretionary_fill_frac", 0.01)),
        ("comp_wrong_fam", lambda k: k["rl_3x"].__setitem__("family", "F2")),
        (
            "comp_wrong_recipe",
            lambda k: (
                k["rl_2x"].__setitem__("recipe_sha256", VALID_SHA),
                k["gp_2x"].__setitem__("recipe_sha256", ALT_SHA),
            ),
        ),
    ):
        kw = _make_passing_gate_kwargs("F1")
        mut(kw)
        assert W4.evaluate_wave4_v15_promotion_gate(**kw)["verdict"] == "REJECT", (
            f"P0-12 receipt forgery {tag} survived!"
        )

    # P0-12c: Contradictory gate receipt in `evaluate_5family_release_decision` raises!
    per_fam = {
        fam: W4.evaluate_wave4_v15_promotion_gate(**_make_passing_gate_kwargs(fam))
        for fam in W4.CANONICAL_FAMILIES
    }
    bad_rel = dict(per_fam)
    bad_f1 = dict(per_fam["F1"])
    bad_f1["failed_hard_checks"] = ["gate_8_7ch_xor_zero_and_sha"]  # contradictory with ADMIT!
    bad_rel["F1"] = bad_f1
    with pytest.raises(W4.Wave4IntegrityError):
        W4.evaluate_5family_release_decision(bad_rel)

    # P0-13: `rl_3x` bankrupt/NaN `step_returns` & spoofed `rl_2x` `max_dd`/`es05` -> HARD `REJECT`!
    kw_rl3_bk = _make_passing_gate_kwargs("F1")
    kw_rl3_bk["rl_3x"]["step_returns"] = np.array([0.001, 0.002, -1.0, 0.001], dtype=np.float64)
    assert W4.evaluate_wave4_v15_promotion_gate(**kw_rl3_bk)["verdict"] == "REJECT"
    kw_rl3_nan = _make_passing_gate_kwargs("F1")
    kw_rl3_nan["rl_3x"]["step_returns"] = np.array([0.001, np.nan, 0.001, 0.001], dtype=np.float64)
    assert W4.evaluate_wave4_v15_promotion_gate(**kw_rl3_nan)["verdict"] == "REJECT"
    kw_spoof = _make_passing_gate_kwargs("F1")
    r_crash = kw_spoof["rl_2x"]["step_returns"].copy()
    r_crash[40] -= 0.075  # hidden crash while leaving old small `max_dd` / `es05_loss`!
    kw_spoof["rl_2x"]["step_returns"] = r_crash
    res_spoof = W4.evaluate_wave4_v15_promotion_gate(**kw_spoof)
    assert res_spoof["verdict"] == "REJECT"
    assert "preflight_trajectory_risk_consistent" in res_spoof["failed_hard_checks"]

    # P0-14: Norm-relative PSD rejects `F=[[-1e-10]]`, accepts `F=[[0.0]]` & tiny `-1e-13` roundoff!
    with pytest.raises(ValueError, match="FACTOR_COV_NOT_PSD"):
        W4.compute_factor_var05_onk(
            np.array([1.0]), np.array([[1e4]]), np.array([[-1e-10]]), np.array([1e-4])
        )
    v_zero = W4.compute_factor_var05_onk(
        np.array([1.0]), np.array([[1e4]]), np.array([[0.0]]), np.array([1e-4])
    )
    assert math.isclose(v_zero, 1.6448536269514722 * 0.01, rel_tol=1e-12)
    v_round = W4.compute_factor_var05_onk(
        np.array([1.0, -1.0]),
        np.eye(2, dtype=np.float64),
        np.array([[1.0, 1.0], [1.0, 1.0 - 1e-13]], dtype=np.float64),
        np.array([0.0, 0.0], dtype=np.float64),
    )
    assert math.isfinite(v_round) and v_round >= 0.0

    # P0-15: `require_deflation=True` requires explicit `sr_trial_variance`; gate requires counts!
    rng = np.random.default_rng(55)
    rets = rng.normal(0.001, 0.01, size=60)
    with pytest.raises(ValueError, match="SR_TRIAL_VARIANCE_REQUIRED_FOR_CERTIFICATION"):
        W4.compute_deflated_sharpe_ratio(rets, n_trials=5, require_deflation=True)
    ok_dsr = W4.compute_deflated_sharpe_ratio(
        rets, n_trials=5, sr_trial_variance=0.05, require_deflation=True
    )
    assert 0.0 <= ok_dsr["dsr"] <= 1.0
    for omitted in ("stat_01_n_trials_within", "stat_01_n_trials_global"):
        kw_om = _make_passing_gate_kwargs("F1")
        del kw_om[omitted]
        assert W4.evaluate_wave4_v15_promotion_gate(**kw_om)["verdict"] == "REJECT"

    # P0-16: Astra's exact tie matrix is 0-ULP column-order invariant (`0.10714285714285714`) &
    #        default `require_wave4_purge=True` rejects `purge_sessions < 7`!
    a_tie = np.tile(np.array([[0.01, 0.01], [-0.01, -0.01]], dtype=np.float64), (72, 1))
    a_tie[[9, 27, 45], 0] += 0.01
    r_fwd = W4.compute_cpcv_pbo(a_tie, n_blocks=8, k_test_blocks=2, purge_sessions=7)
    r_rev = W4.compute_cpcv_pbo(a_tie[:, ::-1], n_blocks=8, k_test_blocks=2, purge_sessions=7)
    assert r_fwd["pbo"] == r_rev["pbo"]
    assert r_fwd["cpcv_mean_oos_sr_step"] == r_rev["cpcv_mean_oos_sr_step"]
    assert math.isclose(r_fwd["pbo"], 15.0 / 140.0, rel_tol=0.0, abs_tol=1e-15)
    with pytest.raises(W4.Wave4CausalViolationError, match="WAVE4_CERTIFIED_PURGE_MIN_7_REQUIRED"):
        W4.compute_cpcv_pbo(a_tie, n_blocks=8, k_test_blocks=2, purge_sessions=0)

    # P0-17: `block_len >= n` rejected; `< 4` effective blocks falls back to `a_1_gp`!
    sp = W4.Wave4ActionSpecV15(family="F1")
    x24 = rng.normal(0.0, 1.0, size=(24, 6))
    y24 = np.full((24, 3), 0.05, dtype=np.float64)
    cr_bad_bl = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F1", recipe_sha256=sp.recipe_sha256(), block_len=24, n_boot=16, seed=1
    )
    with pytest.raises(ValueError, match="BLOCK_LEN_MUST_BE_LT_N"):
        cr_bad_bl.fit(x24, y24)
    cr_few = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F1", recipe_sha256=sp.recipe_sha256(), block_len=10, n_boot=32, seed=1
    )
    fit_few = cr_few.fit(x24, y24)
    assert fit_few["n_effective_blocks"] == 2
    act_few, diag_few = cr_few.predict_action(np.zeros((6,), dtype=np.float64))
    assert act_few == "a_1_gp"
    assert diag_few["mode"] == "INSUFFICIENT_BOOTSTRAP_BLOCKS_GP"

    # P1-01: Mutating global `W4.GATE_Z_FIXED = 0.0` CANNOT weaken the promotion gate!
    monkeypatch.setattr(W4, "GATE_Z_FIXED", 0.0)
    kw_z = _make_passing_gate_kwargs("F1")
    # Build paired returns with positive mean but `mu / se == 1.0 < 1.96`, matching DD/ES05
    r_gp_z = np.tile(np.array([0.004, -0.004], dtype=np.float64), 48)
    r_rl_z = np.tile(np.array([0.005, -0.004], dtype=np.float64), 48)
    r_rl_z[1::4] = -0.0048
    r_rl_z[3::4] = -0.0032
    kw_z["gp_2x"]["step_returns"] = r_gp_z
    kw_z["rl_2x"]["step_returns"] = r_rl_z
    g_r = W4.compute_trajectory_risk_summary(r_gp_z)
    r_r = W4.compute_trajectory_risk_summary(r_rl_z)
    kw_z["gp_2x"]["max_dd"], kw_z["gp_2x"]["es05_loss"] = g_r["max_dd"], g_r["es05_loss"]
    kw_z["rl_2x"]["max_dd"], kw_z["rl_2x"]["es05_loss"] = r_r["max_dd"], r_r["es05_loss"]
    res_z = W4.evaluate_wave4_v15_promotion_gate(**kw_z)
    assert res_z["gate_z_fixed"] == 1.96
    assert res_z["admitted"] is False
    monkeypatch.undo()

    # P1-02: Joint Mahalanobis OOD catches off-manifold query `(0.95, 0)` on collinear `X0 == X1`!
    x_col = rng.normal(0.0, 1.0, size=(240, 6))
    x_col[:, 1] = x_col[:, 0]  # exact collinear subspace
    y_col = np.zeros((240, 3), dtype=np.float64)
    y_col[:, 2] = 0.01 + 0.002 * x_col[:, 4] + rng.normal(0.0, 0.0005, size=240)
    cr_col = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F1", recipe_sha256=sp.recipe_sha256(), n_boot=32, block_len=10, seed=9
    )
    cr_col.fit(x_col, y_col)
    act_on, diag_on = cr_col.predict_action(np.array([0.95, 0.95, 0.0, 0.0, 1.0, 0.0]))
    assert act_on == "a_R_derisk" and diag_on["in_support"] is True
    act_off, diag_off = cr_col.predict_action(np.array([0.95, 0.0, 0.0, 0.0, 1.0, 0.0]))
    assert act_off == "a_1_gp"
    assert diag_off["in_support"] is False and diag_off["joint_mahal_ood"] is True

    # P1-05 + A-T02-P1-03: Gate-1 FP64 boundary tolerance `1e-12` on RECOMPUTED `0.15` threshold,
    # AND module global `GATE_MIN_DELTA_SR_2X` mutation can NEVER weaken the certified gate!
    rng_b = np.random.default_rng(19)
    z_b = rng_b.normal(0.0, 1.0, size=160)
    z_b = (z_b - float(np.mean(z_b))) / float(np.std(z_b, ddof=1))
    r_gp_b = 0.002 + 0.005 * z_b
    sr_gp_b = W4.compute_annualized_sharpe(r_gp_b)
    eps_noise = rng_b.normal(0.0, 1e-5, size=160)

    def _shift_for_target_dsr(target_delta: float) -> np.ndarray:
        lo_s, hi_s = 0.0, 0.005
        for _ in range(80):
            mid_s = 0.5 * (lo_s + hi_s)
            cand = r_gp_b + mid_s + eps_noise
            if W4.compute_annualized_sharpe(cand) - sr_gp_b < target_delta:
                lo_s = mid_s
            else:
                hi_s = mid_s
        return r_gp_b + 0.5 * (lo_s + hi_s) + eps_noise

    kw_pass_b = _bind_gate_evidence(
        _make_passing_gate_kwargs("F1"),
        r_rl=_shift_for_target_dsr(0.15 - 5e-13),
        r_gp=r_gp_b,
        sr_trial_variance=1e-6,
        rl_dominated_trials=True,
    )
    assert W4.evaluate_wave4_v15_promotion_gate(**kw_pass_b)["verdict"] == "ADMIT"
    kw_fail_b = _bind_gate_evidence(
        _make_passing_gate_kwargs("F1"),
        r_rl=_shift_for_target_dsr(0.15 - 1e-9),
        r_gp=r_gp_b,
        sr_trial_variance=1e-6,
        rl_dominated_trials=True,
    )
    res_fp = W4.evaluate_wave4_v15_promotion_gate(**kw_fail_b)
    assert res_fp["verdict"] == "INCONCLUSIVE"
    assert res_fp["failed_superiority_checks"] == ["gate_1_delta_sr_2x_ge_015"]
    monkeypatch.setattr(W4, "GATE_MIN_DELTA_SR_2X", 0.0)
    assert W4.evaluate_wave4_v15_promotion_gate(**kw_fail_b)["verdict"] == "INCONCLUSIVE"
    monkeypatch.undo()


def test_kill_all_28_astra_turn02_surviving_mutants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicitly kill ALL `28/61` surviving mutants from Astra Team #5 Turn-02 (`L668-680`)."""
    p = W4.PRICE_TICK_SCALE
    q = W4.QTY_MICRO_SCALE
    f = W4.FEMTO_SCALE

    # 1) Kill `W:103` (`OW2_PULLBACK_DEN = 2^8` vs `2^30`): compare pullback vs exact bisection!
    spec_pb = W4.Wave4ActionSpecV15(family="F1", ow_impact_mode=2)
    st_dist = W4.SimBranchState(
        cash_femto=1_000_000 * f,
        qty_micro=np.array([1_000 * q], dtype=np.int64),
        ow_perm_q32=np.array([0], dtype=np.int64),
        ow_trans_q32=np.array([0], dtype=np.int64),
        peak_nav_femto=2_000_000 * f,
    )
    ev_dist = W4.ExecutionViewV15(
        exec_day_int=17101,
        open_px_i64=np.array([1 * p], dtype=np.int64),
        close_px_i64=np.array([1 * p], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=bool),
        adv_micro_exec=np.array([1_000 * q], dtype=np.int64),
    )
    dq_d = -50 * q  # exactly the 5% ADV cap (`T6-A-P0-01`)
    sig_d = 200 * W4.Q32_ONE  # extreme distress vol forces `op + ow_shift < 1` clamp & pullback
    st_pb, _, res_pb, _ = W4.step_exact_ow2_branch_0femto(
        st_dist,
        np.array([dq_d], dtype=np.int64),
        ev_dist,
        edge_half_spread_rel=np.array([0.0], dtype=np.float64),
        sigma_q32=np.array([sig_d], dtype=np.int64),
        spec=spec_pb,
    )
    assert res_pb == 0
    # Independent 60-step exact bisection on `E1` constraint (`hp=ht=0`)
    lam_p, lam_t = W4.compute_effective_ow2_lambdas_q32(spec_pb)
    ap = W4.compute_ow2_alpha_q64_exact(1 * p, 1_000 * q, sig_d, lam_p)
    at = W4.compute_ow2_alpha_q64_exact(1 * p, 1_000 * q, sig_d, lam_t)
    den_fb = f * W4.Q32_ONE
    v_lim = W4.OW2_MAX_I64 * den_fb
    zp0 = W4.trunc0_div_int(max(-v_lim, min(v_lim, ap * p * dq_d)), den_fb)
    zt0 = W4.trunc0_div_int(max(-v_lim, min(v_lim, at * p * dq_d)), den_fb)
    cap_c = 2 * (dq_d * (1 - p)) * W4.Q64_ONE
    lo_t, hi_t = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo_t + hi_t)
        zm_p = math.trunc(zp0 * mid)
        zm_t = math.trunc(zt0 * mid)
        if f * (zm_p * zm_p + zm_t * zm_t) <= cap_c:
            lo_t = mid
        else:
            hi_t = mid
    assert W4.OW2_PULLBACK_DEN == (1 << 30)
    assert f * (zp0 * zp0 + zt0 * zt0) > cap_c  # pullback genuinely exercised
    assert abs(int(st_pb.ow_perm_q32[0]) - math.trunc(zp0 * lo_t)) <= (abs(zp0) // (1 << 30) + 2)
    assert abs(int(st_pb.ow_trans_q32[0]) - math.trunc(zt0 * lo_t)) <= (abs(zt0) // (1 << 30) + 2)

    # 2) Kill `W:123` (`GATE_Z_FIXED = 1.80` vs `1.96`): `mu / se == 1.88` -> `INCONCLUSIVE`!
    t_z = 200
    # `d_unit` has zero mean & known Bartlett LRV: shift by `1.88 * se_u` so `1.80 < mu/se < 1.96`!
    d_unit = np.tile(np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64), t_z // 4) * 0.001
    # Compute exact Bartlett SE of `d_unit`:
    xc = d_unit - float(np.mean(d_unit))
    lag = min(max(1, round(4.0 * ((t_z / 100.0) ** (2.0 / 9.0)))), t_z - 1)
    lrv = float(np.dot(xc, xc)) / float(t_z)
    for k in range(1, lag + 1):
        w_k = 1.0 - float(k) / float(lag + 1)
        lrv += 2.0 * w_k * float(np.dot(xc[k:], xc[:-k])) / float(t_z)
    se_u = math.sqrt(max(lrv, 0.0) / float(t_z))
    d_target = 1.88 * se_u + d_unit
    # Loss days (even idx) coincide with `d > 0` so RL tail risk & drawdown stay <= GP's.
    r_gp_123 = np.tile(np.array([-0.004, 0.006], dtype=np.float64), t_z // 2)
    r_rl_123 = np.expm1(np.log1p(r_gp_123) + d_target)
    kw_123 = _bind_gate_evidence(_make_passing_gate_kwargs("F1"), r_rl=r_rl_123, r_gp=r_gp_123)
    res_123 = W4.evaluate_wave4_v15_promotion_gate(**kw_123)
    assert res_123["verdict"] == "INCONCLUSIVE"
    assert res_123["failed_hard_checks"] == []
    assert "gate_3_paired_log_wealth_lcb_gt_0" in res_123["failed_superiority_checks"]

    # 3) Kill `W:473` & `W:513` independently (`pop_matured` & `push_origin` >30d gap flushes)!
    q_pop = W4.MaturedOriginLagQueue(min_lag_sessions=2)
    q_pop.pop_matured(13147)
    q_pop.push_origin(origin_day=13147, maturity_day=13148, payload=1.0)
    assert q_pop.pop_matured(14610) == []
    assert q_pop.pop_matured(14612) == []

    q_push = W4.MaturedOriginLagQueue(min_lag_sessions=2)
    q_push.push_origin(origin_day=13147, maturity_day=13148, payload="stale_pre_reserve")
    # Jump straight to `push_origin(14610)` WITHOUT calling `pop_matured(14610)` first!
    q_push.push_origin(origin_day=14610, maturity_day=14612, payload="post_reserve")
    assert q_push.pop_matured(14611) == []
    pop_post = q_push.pop_matured(14612)
    assert len(pop_post) == 1 and pop_post[0].payload == "post_reserve"

    # 4) Kill `W:1301` & `W:1508` (known frozen `asof_tradable[0]==False` in GP & A1+)!
    dv_frz = _make_sample_decision_view(
        n_assets=2,
        live_qty_micro=np.array([500 * q, 500 * q], dtype=np.int64),
        asof_tradable=np.array([False, True], dtype=bool),
    )
    sp_frz = W4.Wave4ActionSpecV15(family="F1")
    gp_frz = W4.solve_ow2_repaired_gp_step(
        alpha=np.array([-0.10, 0.10], dtype=np.float64),
        sigma=np.array([0.02, 0.02], dtype=np.float64),
        decision_view=dv_frz,
        spec=sp_frz,
    )
    assert math.isclose(float(gp_frz.weights[0]), 0.05, abs_tol=1e-12)
    pr_frz = W4.build_a1_plus_action_proposals(
        decision_view=dv_frz,
        alpha_t=np.array([-0.10, 0.10], dtype=np.float64),
        sigma_t=np.array([0.02, 0.02], dtype=np.float64),
        epistemic_t=np.array([0.002, 0.002], dtype=np.float64),
        fp_up_t=np.array([0.2, 0.6], dtype=np.float64),
        fp_down_t=np.array([0.7, 0.1], dtype=np.float64),
        spec=sp_frz,
    )
    for aname in W4.ACTION_NAMES_A1_PLUS:
        assert int(pr_frz.qty_by_action[aname][0]) == 0

    # 5) Kill `W:1710-1711` & `W:1729` (terminal OW2 energy & ES tail penalty in continuation)!
    u_en = W4.compute_unbiased_differential_continuation_target(
        nav_end_action_usd=1_000_000.0,
        nav_end_gp_usd=1_000_000.0,
        jt_end_action_q32=np.array([100 * W4.Q32_ONE], dtype=np.int64),
        jt_end_gp_q32=np.array([0], dtype=np.int64),
        weights_end_action=np.array([0.10], dtype=np.float64),
        weights_end_gp=np.array([0.10], dtype=np.float64),
        edge_half_spread_end=np.array([0.0005], dtype=np.float64),
        impact_quad_end=np.array([0.001], dtype=np.float64),
        branch_loss_action=0.0,
        branch_loss_gp=0.0,
        zeta_gp_es05=0.01,
        halted_mask_end=np.array([False], dtype=bool),
    )
    assert math.isclose(u_en, math.log(995_000.0 / 1_000_000.0), rel_tol=1e-9)
    u_es = W4.compute_unbiased_differential_continuation_target(
        nav_end_action_usd=1_000_000.0,
        nav_end_gp_usd=1_000_000.0,
        jt_end_action_q32=np.array([0], dtype=np.int64),
        jt_end_gp_q32=np.array([0], dtype=np.int64),
        weights_end_action=np.array([0.10], dtype=np.float64),
        weights_end_gp=np.array([0.10], dtype=np.float64),
        edge_half_spread_end=np.array([0.0005], dtype=np.float64),
        impact_quad_end=np.array([0.001], dtype=np.float64),
        branch_loss_action=0.05,
        branch_loss_gp=0.01,
        zeta_gp_es05=0.01,
        halted_mask_end=np.array([False], dtype=bool),
        lambda_es=0.25,
        es_alpha=0.05,
    )
    assert math.isclose(u_es, -0.20, abs_tol=1e-12)

    # 6) Kill `W:1829` (checkpoint day inside 7-day embargo raises `BACKWARD_INSAMPLE_SFT_LEAK`)!
    pre_d = np.arange(15600, 15600 + 600, dtype=np.int64)
    fl = W4.build_expanding_purged_oof_pre_dev_folds(pre_d, n_folds=2, min_train_sessions=252)
    emb_d = fl[0].train_max_day + 3
    with pytest.raises(W4.Wave4CausalViolationError, match="BACKWARD_INSAMPLE_SFT_LEAK"):
        W4.build_expanding_purged_oof_pre_dev_folds(
            pre_d,
            n_folds=2,
            min_train_sessions=252,
            per_fold_ckpt_train_max_days=[emb_d, fl[1].train_max_day],
        )

    # 7) Kill `W:2077` & `W:2100` (const OOD `2e-9` & `- critic_z_score * se_hat` penalty)!
    rng = np.random.default_rng(777)
    x_c = rng.normal(0.0, 1.0, size=(240, 6))
    x_c[:, 1] = 0.0
    y_c = np.zeros((240, 3), dtype=np.float64)
    y_c[:, 2] = 0.008 * x_c[:, 4] + 0.002 + rng.normal(0.0, 0.0005, size=240)
    cr_c = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F1", recipe_sha256=sp_frz.recipe_sha256(), n_boot=32, block_len=10, seed=777
    )
    cr_c.fit(x_c, y_c)
    act_2e9, diag_2e9 = cr_c.predict_action(np.array([0.0, 2e-9, 0.0, 0.0, 2.0, 0.0]))
    assert act_2e9 == "a_1_gp" and diag_2e9["constant_feature_ood"] is True
    # Noisy positive mean `a_hat > 0` overwhelmed by `z * se_hat` -> MUST fall back to `a_1_gp`!
    x_n = rng.normal(0.0, 1.0, size=(120, 6))
    y_n = np.zeros((120, 3), dtype=np.float64)
    y_n[:, 2] = 0.0008 + rng.normal(0.0, 0.02, size=120)
    cr_n = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F1",
        recipe_sha256=sp_frz.recipe_sha256(),
        n_boot=64,
        block_len=10,
        critic_z_score=1.96,
        seed=778,
    )
    cr_n.fit(x_n, y_n)
    act_n, diag_n = cr_n.predict_action(np.zeros((6,), dtype=np.float64))
    assert diag_n["a_hat_by_action"]["a_R_derisk"] > 0.0
    assert diag_n["lcb_by_action"]["a_R_derisk"] < 0.0
    assert act_n == "a_1_gp"

    # 8) Kill `W:2430` & `W:2531` (effective CPCV purge changes PBO; single cell physics fail)!
    mat_p = np.random.default_rng(1).normal(size=(144, 3)) * 0.01
    mat_p[:, 0] += 0.0015
    r_p7 = W4.compute_cpcv_pbo(mat_p, n_blocks=8, k_test_blocks=2, purge_sessions=7)
    r_p0 = W4.compute_cpcv_pbo(
        mat_p, n_blocks=8, k_test_blocks=2, purge_sessions=0, require_wave4_purge=False
    )
    assert math.isclose(r_p7["pbo"], 10.0 / 70.0, rel_tol=0.0, abs_tol=1e-12)
    assert r_p7["pbo_pass"] is False
    assert r_p0["pbo"] == 0.0
    assert r_p0["pbo_pass"] is True
    cells_27 = _make_passing_stress_27()
    cells_27[(2, 2, 2)]["zero_physics_violations"] = False
    st_fail = W4.evaluate_stress_01_27cell(cells_27)
    assert st_fail["stress_01_pass"] is False and (2, 2, 2) in st_fail["physics_fail_cells"]

    # 9-13) Kill `W:2674, 2732, 2757, 2766-2767, 2773, 2780, 2787, 2794, 2804, 2816, 2819, 2824`!
    for label, mut_fn, expected_v, expected_key in (
        (
            "W2674_int1",
            lambda k: k["rl_1x"].__setitem__("all_0_femto_verified", 1),
            "REJECT",
            "acct_0femto_rl_1x",
        ),
        (
            "W2674_str",
            lambda k: k["rl_1x"].__setitem__("all_0_femto_verified", "True"),
            "REJECT",
            "acct_0femto_rl_1x",
        ),
        (
            "W2732_ntw_gt_ntg",
            lambda k: (
                k.__setitem__("stat_01_n_trials_within", 6),
                k.__setitem__("stat_01_n_trials_global", 5),
            ),
            "REJECT",
            "preflight_stat_01_trial_counts",
        ),
        (
            "W2766_heads",
            lambda k: k["checkpoint_manifest"].__setitem__("all_present_heads_restored", False),
            "REJECT",
            "preflight_ckpt_4dict_restored",
        ),
        (
            "W2767_ckpt_fam",
            lambda k: k["checkpoint_manifest"].__setitem__("family", "F2"),
            "REJECT",
            "preflight_ckpt_4dict_restored",
        ),
        (
            "W2773_sr3_neg005",
            lambda k: (
                k["rl_3x"].__setitem__("step_returns", k["gp_3x"]["step_returns"] - 0.0002),
                k["rl_3x"].__setitem__(
                    "ann_sharpe", W4.compute_annualized_sharpe(k["gp_3x"]["step_returns"] - 0.0002)
                ),
            ),
            "REJECT",
            "gate_2_delta_sr_3x_ge_0",
        ),
        (
            "W2794_xor_sha",
            lambda k: k["forecast_xor"].__setitem__("sha256_match", False),
            "REJECT",
            "gate_8_7ch_xor_zero_and_sha",
        ),
        (
            "W2804_entry",
            lambda k: k["entry_01"].__setitem__("entry_01_pass", False),
            "REJECT",
            "entry_01_discretionary_pass",
        ),
        (
            "W2816_wait",
            lambda k: (
                k["det_wait_2x"].__setitem__("step_returns", k["rl_2x"]["step_returns"].copy()),
                k["det_wait_2x"].__setitem__("ann_sharpe", k["rl_2x"]["ann_sharpe"]),
            ),
            "INCONCLUSIVE",
            "gate_1b_beats_det_wait_2x",
        ),
        (
            "W2819_hfroz",
            lambda k: k["gp01_v2"].__setitem__("material_h_frozen_lcb_gt_0", False),
            "INCONCLUSIVE",
            "gate_7_h_frozen_lcb_gt_0",
        ),
    ):
        kw = _make_passing_gate_kwargs("F1")
        mut_fn(kw)
        res = W4.evaluate_wave4_v15_promotion_gate(**kw)
        assert res["verdict"] == expected_v, f"{label} got {res['verdict']}"
        all_failed = res["failed_hard_checks"] + res["failed_superiority_checks"]
        assert expected_key in all_failed, f"{label} missing {expected_key}"

    # Kill `W:2824`: RECOMPUTED active DSR < 0.95 while every other check passes -> `INCONCLUSIVE`
    z_rng = np.random.default_rng(2024)
    z1 = z_rng.normal(size=160)
    z3 = z_rng.normal(size=160)
    r_gp_act = 0.002 + 0.004 * z1
    r_rl_act = r_gp_act + (0.00025 - 0.0005 * z1 + 0.0005 * z3)
    kw_act = _bind_gate_evidence(
        _make_passing_gate_kwargs("F1"), r_rl=r_rl_act, r_gp=r_gp_act, sr_trial_variance=0.0625
    )
    res_act = W4.evaluate_wave4_v15_promotion_gate(**kw_act)
    assert res_act["verdict"] == "INCONCLUSIVE", res_act["failed_hard_checks"]
    assert res_act["failed_superiority_checks"] == ["stat_01_dsr_active_ge_095"]

    # Kill `W:2757` (`paired_lcb == 0.0` is NOT `> 0`), `W:2780` (DD > +0.01), `W:2787` (ES > GP)!
    kw_eq = _make_passing_gate_kwargs("F1")
    _bind_gate_evidence(kw_eq, r_rl=kw_eq["gp_2x"]["step_returns"].copy())
    res_eq = W4.evaluate_wave4_v15_promotion_gate(**kw_eq)
    assert res_eq["verdict"] == "INCONCLUSIVE"
    assert "gate_3_paired_log_wealth_lcb_gt_0" in res_eq["failed_superiority_checks"]

    # Independently kill `W:2780` (ONLY Gate 4 MaxDD fails; Gate 5 ES05 PASSES!)
    wig = 0.0005 * np.tile(np.array([1.0, -1.0], dtype=np.float64), 80)
    r_gp_dd = 0.002 + wig
    r_gp_dd[5:10] = -0.010  # ES05 = 0.00625, MaxDD ~ 0.049
    r_rl_dd = 0.003 + wig
    r_rl_dd[10:25] = -0.006  # ES05 = 0.006 <= 0.00625 (PASS!), MaxDD ~ 0.086 (FAIL!)
    kw_dd = _bind_gate_evidence(
        _make_passing_gate_kwargs("F1"), r_rl=r_rl_dd, r_gp=r_gp_dd, rl_dominated_trials=True
    )
    res_dd = W4.evaluate_wave4_v15_promotion_gate(**kw_dd)
    assert res_dd["verdict"] == "REJECT"
    assert res_dd["failed_hard_checks"] == ["gate_4_max_dd_deterioration_le_001"]

    # Independently kill `W:2787` (ONLY Gate 5 ES05 fails; Gate 4 MaxDD PASSES!)
    r_gp_es = 0.002 + wig
    r_gp_es[10:25] = -0.005  # MaxDD ~ 0.072, ES05 = 0.005
    r_rl_es = 0.003 + wig
    r_rl_es[5] = -0.048  # MaxDD = 0.048 <= 0.082 (PASS!), ES05 = 0.006 > 0.005 (FAIL!)
    kw_es = _bind_gate_evidence(
        _make_passing_gate_kwargs("F1"), r_rl=r_rl_es, r_gp=r_gp_es, rl_dominated_trials=True
    )
    res_es = W4.evaluate_wave4_v15_promotion_gate(**kw_es)
    assert res_es["verdict"] == "REJECT"
    assert res_es["failed_hard_checks"] == ["gate_5_es05_le_gp"]

    # 14) Kill `W:3025` (`cost_mult=4` scales transient `ow_trans_q32` by `sqrt(4)=2x`) &
    #     `W:3067` (bad `math.isqrt` pullback root triggers `OW2_E1_ENERGY_VIOLATION`)!
    st_s = W4.SimBranchState(
        cash_femto=1_000_000 * f,
        qty_micro=np.array([0], dtype=np.int64),
        ow_perm_q32=np.array([0], dtype=np.int64),
        ow_trans_q32=np.array([0], dtype=np.int64),
        peak_nav_femto=1_000_000 * f,
    )
    ev_s = W4.ExecutionViewV15(
        exec_day_int=17101,
        open_px_i64=np.array([100 * p], dtype=np.int64),
        close_px_i64=np.array([100 * p], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=bool),
        adv_micro_exec=np.array([50_000 * q], dtype=np.int64),
    )
    st_1x, _, r1x, _ = W4.step_exact_ow2_branch_0femto(
        st_s,
        np.array([1_000 * q], dtype=np.int64),
        ev_s,
        edge_half_spread_rel=np.array([0.0], dtype=np.float64),
        sigma_q32=np.array([round(0.02 * W4.Q32_ONE)], dtype=np.int64),
        spec=W4.Wave4ActionSpecV15(family="F1", cost_mult=1.0),
    )
    st_4x, _, r4x, _ = W4.step_exact_ow2_branch_0femto(
        st_s,
        np.array([1_000 * q], dtype=np.int64),
        ev_s,
        edge_half_spread_rel=np.array([0.0], dtype=np.float64),
        sigma_q32=np.array([round(0.02 * W4.Q32_ONE)], dtype=np.int64),
        spec=W4.Wave4ActionSpecV15(family="F1", cost_mult=4.0),
    )
    assert r1x == 0 and r4x == 0
    assert math.isclose(
        float(st_4x.ow_trans_q32[0]) / float(st_1x.ow_trans_q32[0]), 2.0, rel_tol=1e-4
    )
    orig_isqrt = math.isqrt
    monkeypatch.setattr(math, "isqrt", lambda v: orig_isqrt(v) * 2 + 1000)
    with pytest.raises(W4.Wave4IntegrityError, match="OW2_E1_ENERGY_VIOLATION"):
        W4.step_exact_ow2_branch_0femto(
            st_dist,
            np.array([dq_d], dtype=np.int64),
            ev_dist,
            edge_half_spread_rel=np.array([0.0], dtype=np.float64),
            sigma_q32=np.array([sig_d], dtype=np.int64),
            spec=spec_pb,
        )
    monkeypatch.undo()


@settings(derandomize=True, database=None, max_examples=30, deadline=None)
@given(
    nav_a=st.floats(
        min_value=500_000.0, max_value=2_000_000.0, allow_nan=False, allow_infinity=False
    ),
    nav_g=st.floats(
        min_value=500_000.0, max_value=2_000_000.0, allow_nan=False, allow_infinity=False
    ),
    jt_a=st.integers(min_value=-100_000, max_value=100_000),
    jt_g=st.integers(min_value=-100_000, max_value=100_000),
    wa=st.floats(min_value=-0.25, max_value=0.25, allow_nan=False, allow_infinity=False),
    wg=st.floats(min_value=-0.25, max_value=0.25, allow_nan=False, allow_infinity=False),
    loss_a=st.floats(min_value=0.0, max_value=0.10, allow_nan=False, allow_infinity=False),
    loss_g=st.floats(min_value=0.0, max_value=0.10, allow_nan=False, allow_infinity=False),
    halted=st.booleans(),
    perm_idx=st.integers(min_value=0, max_value=23),
)
def test_hypothesis_p0_10_antisymmetry_and_p0_16_cpcv_permutation_invariance(
    nav_a: float,
    nav_g: float,
    jt_a: int,
    jt_g: int,
    wa: float,
    wg: float,
    loss_a: float,
    loss_g: float,
    halted: bool,
    perm_idx: int,
) -> None:
    """Deterministic Hypothesis property: `P0-10` antisymmetry & `P0-16` 0-ULP CPCV invariance."""
    u1 = W4.compute_unbiased_differential_continuation_target(
        nav_end_action_usd=nav_a,
        nav_end_gp_usd=nav_g,
        jt_end_action_q32=np.array([jt_a], dtype=np.int64),
        jt_end_gp_q32=np.array([jt_g], dtype=np.int64),
        weights_end_action=np.array([wa], dtype=np.float64),
        weights_end_gp=np.array([wg], dtype=np.float64),
        edge_half_spread_end=np.array([0.0005], dtype=np.float64),
        impact_quad_end=np.array([0.002], dtype=np.float64),
        branch_loss_action=loss_a,
        branch_loss_gp=loss_g,
        zeta_gp_es05=0.01,
        halted_mask_end=np.array([halted], dtype=bool),
    )
    u2 = W4.compute_unbiased_differential_continuation_target(
        nav_end_action_usd=nav_g,
        nav_end_gp_usd=nav_a,
        jt_end_action_q32=np.array([jt_g], dtype=np.int64),
        jt_end_gp_q32=np.array([jt_a], dtype=np.int64),
        weights_end_action=np.array([wg], dtype=np.float64),
        weights_end_gp=np.array([wa], dtype=np.float64),
        edge_half_spread_end=np.array([0.0005], dtype=np.float64),
        impact_quad_end=np.array([0.002], dtype=np.float64),
        branch_loss_action=loss_g,
        branch_loss_gp=loss_a,
        zeta_gp_es05=0.01,
        halted_mask_end=np.array([halted], dtype=bool),
    )
    assert math.isclose(u1 + u2, 0.0, abs_tol=1e-12)

    perms = list(itertools.permutations(range(4)))
    perm = list(perms[perm_idx])
    rng = np.random.default_rng(1000 + perm_idx)
    mat = rng.normal(0.0, 0.01, size=(160, 4))
    mat[:, 1] = mat[:, 0]  # force exact IS ties!
    r0 = W4.compute_cpcv_pbo(mat, n_blocks=8, k_test_blocks=2, purge_sessions=7)
    r1 = W4.compute_cpcv_pbo(mat[:, perm], n_blocks=8, k_test_blocks=2, purge_sessions=7)
    assert r0["pbo"] == r1["pbo"]
    assert r0["cpcv_mean_oos_sr_step"] == r1["cpcv_mean_oos_sr_step"]
    assert r0["pbo_pass"] == r1["pbo_pass"]


def test_round4_neon_and_carbon_p0_kills() -> None:
    """Close `#1118` `[W4PB-R3-NEON-P0-01..03]` & `#1125` `[W4PB-R3-CARBON-P0-01..02]`."""
    # NEON-P0-01: Zero dead unreachable statements after `return` & canonical `recipe_sha256`!
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    dead_after_return: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for idx, stmt in enumerate(node.body):
                if isinstance(stmt, ast.Return) and idx < len(node.body) - 1:
                    dead_after_return.append((node.name, node.body[idx + 1].lineno))
    assert dead_after_return == [], f"Dead code after return: {dead_after_return}"
    spec_f1 = W4.Wave4ActionSpecV15(family="F1")
    rsha = spec_f1.recipe_sha256()
    assert len(rsha) == 64 and all(c in "0123456789abcdef" for c in rsha)

    # NEON-P0-03(a) (`NEW_H01`): Reserve-spanning `(origin_day, maturity_day)` push rejected!
    q_res = W4.MaturedOriginLagQueue(min_lag_sessions=2)
    with pytest.raises(W4.Wave4SealViolationError, match="RESERVE_SPANNING_ORIGIN_MATURITY"):
        q_res.push_origin(origin_day=13147, maturity_day=14611, payload=1.0)

    # NEON-P0-03(b) (`NEW_H02` + `M3-P0-02`): Post-decode NFKC, `Cc`/`Cf`, & blank source seals!
    for bad_src in (
        "%EF%BD%93caler_train.json",
        "a/%2e%2e/x.npy",
        "a/%252e%252e/x.npy",
        "scaler\u200b_train.json",
        "%20",
        "\u200b",
        "%E2%80%8B",
        " \u200b ",
        "\x01",
        "blocks/us/daily%01.parquet",
        "%ZZ",
    ):
        with pytest.raises(W4.Wave4SealViolationError):
            W4.validate_source_identifiers(["us_daily_ds2", bad_src])

    # NEON-P0-03(c) (`NEW_H03`): Negative gross exposure in `ENTRY-01` rejected fail-closed!
    with pytest.raises(ValueError, match="NEGATIVE_GROSS_EXPOSURE_FORBIDDEN"):
        W4.evaluate_entry_01_discretionary(
            np.array([-10.0, 20.0, 1.0, 1.0, 1.0], dtype=np.float64),
            np.array([True, True, True, True, True], dtype=bool),
        )

    # NEON-P0-03(d) (`NEW_H04`): Extra non-canonical key `"OMNI_5FAM"` in 5-family release fails!
    per_fam = {
        fam: W4.evaluate_wave4_v15_promotion_gate(**_make_passing_gate_kwargs(fam))
        for fam in W4.CANONICAL_FAMILIES
    }
    with pytest.raises(W4.Wave4IntegrityError, match="UNEXPECTED_NON_CANONICAL_FAMILY_KEYS"):
        W4.evaluate_5family_release_decision(
            {**per_fam, "OMNI_5FAM": {"verdict": "ADMIT"}}  # type: ignore[arg-type]
        )

    # NEON-P0-03(e) (`NEW_H05`): Non-hex `"z" * 64` rejected across manifest, bundle, & critic!
    non_hex_sha = "z" * 64
    with pytest.raises(W4.Wave4IntegrityError, match="INVALID_STATE_DICT_SHA256"):
        W4.validate_checkpoint_restore_manifest(
            ["model_state_dict", "decoupled_head_state_dict"],
            ["model_state_dict", "decoupled_head_state_dict"],
            family="F1",
            state_digests_sha256={
                "model_state_dict": non_hex_sha,
                "decoupled_head_state_dict": VALID_SHA,
            },
        )
    with pytest.raises(W4.Wave4IntegrityError, match="INVALID_CHECKPOINT_PROVENANCE_SHA256"):
        _make_sample_forecast_bundle(family="F1", prov_sha=non_hex_sha)
    with pytest.raises(W4.Wave4IntegrityError, match="INVALID_RECIPE_SHA256"):
        W4.PairedDiffRiskPenalizedRidgeLCB(family="F1", recipe_sha256=non_hex_sha)

    # CARBON-P0-01 (`PROBE_A`): Training/embargo Reserve-spanning OOF folds fail closed!
    cross_res_days = np.r_[np.arange(12850, 13149), np.arange(14610, 14950)].astype(np.int64)
    with pytest.raises(W4.Wave4SealViolationError, match="OOF_FOLD_HORIZON_SPANS_RESERVE"):
        W4.build_expanding_purged_oof_pre_dev_folds(
            cross_res_days,
            n_folds=4,
            min_train_sessions=295,
            horizon_k=5,
            label_maturity_lag=2,
        )

    # CARBON-P0-02 (`PROBE_F`): `bool` and negative/OOB `session_idx` rejected fail-closed!
    dv = _make_sample_decision_view(day_int=17101, n_assets=8)
    bnd = _make_sample_forecast_bundle(family="F1", n_steps=3, n_assets=8, start_day=17100)
    cr = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F1", recipe_sha256=spec_f1.recipe_sha256(), enabled=False
    )
    ad = W4.StandaloneFamilyRLAdapter(spec=spec_f1, critic=cr)
    with pytest.raises(TypeError, match="SESSION_IDX_MUST_BE_INT"):
        ad.select_order_qty_micro(decision_view=dv, forecast_bundle=bnd, session_idx=True)
    with pytest.raises(IndexError, match="SESSION_IDX_OUT_OF_RANGE"):
        ad.select_order_qty_micro(decision_view=dv, forecast_bundle=bnd, session_idx=-1)
    with pytest.raises(IndexError, match="SESSION_IDX_OUT_OF_RANGE"):
        ad.select_order_qty_micro(decision_view=dv, forecast_bundle=bnd, session_idx=3)


def _cpcv_mean_oos_sr_oracle(mat: np.ndarray, nb: int = 8, kt: int = 2, ps: int = 7) -> float:
    """Independent purged-CPCV oracle: drop every train row within `ps` of any test row."""
    t_len = mat.shape[0]
    bl = t_len // nb
    blocks = [range(b * bl, t_len if b == nb - 1 else (b + 1) * bl) for b in range(nb)]

    def _sr(m: np.ndarray) -> np.ndarray:
        out = np.zeros((m.shape[1],), dtype=np.float64)
        for j in range(m.shape[1]):
            sd = float(np.std(m[:, j], ddof=1))
            out[j] = float(np.mean(m[:, j])) / sd if sd > 1e-12 else 0.0
        return out

    vals: list[float] = []
    for combo in itertools.combinations(range(nb), kt):
        te = [i for b in combo for i in blocks[b]]
        te_set = set(te)
        tr = [i for i in range(t_len) if i not in te_set and min(abs(i - j) for j in te) > ps]
        tr_sr = _sr(mat[tr])
        te_sr = _sr(mat[te])
        mx = float(np.max(tr_sr))
        tied = np.abs(tr_sr - mx) <= 1e-12 * max(1.0, abs(mx))
        vals.append(float(np.mean(te_sr[tied])))
    return float(np.mean(vals))


def test_team6_turn01_part_a_shared_p0_a_p0_p1_and_10_mutant_kills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close Astra Team #6 Turn 01 `P0-G01..03`, `A-P0-01..04`, `A-P1-01..03` + 10 survivors."""
    p = W4.PRICE_TICK_SCALE
    q = W4.QTY_MICRO_SCALE
    f = W4.FEMTO_SCALE
    gate = W4.evaluate_wave4_v15_promotion_gate

    # P0-G01: Astra's `rl = gp + 1e-5` with STALE reported Sharpe/DSR/PBO -> hard `REJECT`;
    # once every summary is bound to the trajectory, true delta-SR ~0.03 < 0.15 -> `INCONCLUSIVE`.
    kw = _make_passing_gate_kwargs("F1")
    y = kw["gp_2x"]["step_returns"] + 1e-5
    kw["rl_2x"].update(step_returns=y, **W4.compute_trajectory_risk_summary(y))
    r_stale = gate(**kw)
    assert r_stale["verdict"] == "REJECT"
    assert "preflight_sharpe_and_stat_evidence_consistent" in r_stale["failed_hard_checks"]
    r_bound = gate(**_bind_gate_evidence(kw))
    assert r_bound["verdict"] == "INCONCLUSIVE"
    assert "gate_1_delta_sr_2x_ge_015" in r_bound["failed_superiority_checks"]
    for tag, mut in (
        ("stale_pbo", lambda k: k.__setitem__("stat_02_pbo", k["stat_02_pbo"] + 0.01)),
        ("stale_dsr", lambda k: k.__setitem__("stat_01_dsr_net", 0.96)),
        ("missing_var", lambda k: k.pop("stat_01_sr_trial_variance")),
        ("missing_matrix", lambda k: k.pop("stat_02_trial_returns_matrix")),
        (
            "matrix_without_rl",
            lambda k: k.__setitem__(
                "stat_02_trial_returns_matrix", k["stat_02_trial_returns_matrix"][:, 1:]
            ),
        ),
        (
            "stale_rl3x_sr",
            lambda k: k["rl_3x"].__setitem__("step_returns", k["rl_2x"]["step_returns"]),
        ),
        ("fp16_dsr", lambda k: k.__setitem__("stat_01_dsr_net", np.float16(0.97))),
    ):
        kw_m = _make_passing_gate_kwargs("F1")
        mut(kw_m)
        assert gate(**kw_m)["verdict"] == "REJECT", f"G01/A-P1-01 bypass {tag}"

    # P0-G02: Partial / non-bool gate receipts can NEVER be aggregated into a 5/5 claim!
    per_fam = {fam: gate(**_make_passing_gate_kwargs(fam)) for fam in W4.CANONICAL_FAMILIES}
    assert W4.evaluate_5family_release_decision(per_fam)["global_5of5_universal_rl_claim"] is True
    for mut_rel in (
        lambda g: g["F1"]["hard_checks"].pop("stat_02_pbo_le_010"),
        lambda g: g["F1"]["superiority_checks"].pop("gate_3_paired_log_wealth_lcb_gt_0"),
        lambda g: g["F1"]["hard_checks"].__setitem__("acct_0femto_rl_2x", 1),
    ):
        g_bad = {fam: gate(**_make_passing_gate_kwargs(fam)) for fam in W4.CANONICAL_FAMILIES}
        mut_rel(g_bad)
        with pytest.raises(W4.Wave4IntegrityError):
            W4.evaluate_5family_release_decision(g_bad)

    # P0-G03: Mandatory family + recipe on all 7 receipts & exact expected checkpoint key set!
    kw_nofam = _make_passing_gate_kwargs("F1")
    for key in W4.REQUIRED_ACCOUNTING_RECEIPT_KEYS:
        del kw_nofam[key]["family"]
    assert gate(**kw_nofam)["verdict"] == "REJECT"
    kw_rec = _make_passing_gate_kwargs("F1")
    kw_rec["expected_recipe_sha256"] = "f" * 64
    assert "preflight_comparator_identity_bound" in gate(**kw_rec)["failed_hard_checks"]
    kw_norec = _make_passing_gate_kwargs("F1")
    del kw_norec["expected_recipe_sha256"]
    assert gate(**kw_norec)["verdict"] == "REJECT"
    kw_ck = _make_passing_gate_kwargs("F1")
    kw_ck["checkpoint_manifest"]["restored_keys"] = [
        "model_state_dict",
        "decoupled_head_state_dict",
    ]
    assert "preflight_ckpt_4dict_restored" in gate(**kw_ck)["failed_hard_checks"]

    # A-P0-01: Unconditional exec POV, chronology, `INT64_MIN` guard, long-only floor!
    def _step_a(qty: int, day: int = 17001, **kw_s: Any) -> Any:
        s0 = W4.SimBranchState(1000 * f, [0], [0], [0], 1000 * f, last_exec_day_int=17000)
        e0 = W4.ExecutionViewV15(day, [p], [p], [False], [100])
        return W4.step_exact_ow2_branch_0femto(
            s0,
            [qty],
            e0,
            edge_half_spread_rel=[0.0],
            sigma_q32=[0],
            spec=W4.Wave4ActionSpecV15("F1", lot_size_micro=1),
            fee_ppb=0,
            **kw_s,
        )

    assert int(_step_a(5)[0].qty_micro[0]) == 5
    with pytest.raises(W4.Wave4IntegrityError, match="EXEC_ORDER_EXCEEDS_ADV_POV_CAP"):
        _step_a(6)
    with pytest.raises(W4.Wave4CausalViolationError, match="NON_MONOTONIC_EXEC_DAY"):
        _step_a(1, 16999)
    with pytest.raises(W4.Wave4IntegrityError, match="EXEC_ORDER_EXCEEDS_ADV_POV_CAP"):
        _step_a(-(2**63), enforce_exec_pov_cap=0.05)
    with pytest.raises(W4.Wave4IntegrityError, match="LONG_ONLY_SHORT_SALE_FORBIDDEN"):
        _step_a(-1)

    # A-P0-02: Post-lot dollar-neutral repair of `a_R_derisk` (Astra `[2, -1, -1]` shares)!
    dv_dn = _make_sample_decision_view(
        n_assets=3, live_qty_micro=np.array([2, -1, -1], dtype=np.int64) * q
    )
    sp_dn = W4.Wave4ActionSpecV15("F1", portfolio_mode="dollar_neutral", lot_size_micro=q)
    u3 = np.ones(3, dtype=np.float64)
    pr_dn = W4.build_a1_plus_action_proposals(
        decision_view=dv_dn,
        alpha_t=0.0 * u3,
        sigma_t=0.02 * u3,
        epistemic_t=0.001 * u3,
        fp_up_t=0.3 * u3,
        fp_down_t=0.3 * u3,
        spec=sp_dn,
    )
    dq_dn = pr_dn.qty_by_action["a_R_derisk"]
    final_dn = dv_dn.live_qty_micro + dq_dn
    assert int(np.sum(final_dn * dv_dn.prev_close_px_i64)) == 0
    assert np.all(np.abs(final_dn) <= np.abs(dv_dn.live_qty_micro))  # reducing only
    assert np.all(final_dn * dv_dn.live_qty_micro >= 0)  # never flips
    assert int(np.sum(np.abs(dq_dn))) > 0  # still de-risks

    # A-P0-03: All 29 Reserve-gap placements rejected + `> 30d` maturity horizon rejected!
    for g in range(1, 30):
        days_g = np.r_[np.arange(13149 - g, 13149), np.arange(14610, 14610 + 30 - g)]
        with pytest.raises(W4.Wave4SealViolationError, match="OOF_FOLD_HORIZON_SPANS_RESERVE"):
            W4.build_expanding_purged_oof_pre_dev_folds(
                days_g.astype(np.int64), n_folds=1, min_train_sessions=10
            )
    q_h = W4.MaturedOriginLagQueue()
    with pytest.raises(W4.Wave4CausalViolationError, match="MATURITY_HORIZON_EXCEEDS_MAX_GAP"):
        q_h.push_origin(origin_day=15000, maturity_day=15031, payload=1.0)
    q_h.push_origin(origin_day=15000, maturity_day=15030, payload=1.0)  # exactly 30d is OK

    # A-P0-04: Direct construction copies channels; stale digests fail at consumption!
    f_b = _make_sample_forecast_bundle(n_steps=1)
    alpha_c = f_b.alpha_seq[0].copy()
    g_b = replace(f_b, alpha_seq=(alpha_c,))
    alpha_c[:] = 0.3
    assert g_b.forecast_sha256 == W4.compute_7channel_bundle_sha256(g_b)
    assert not g_b.alpha_seq[0].flags.writeable
    sp1 = W4.Wave4ActionSpecV15(family="F1")
    ad1 = W4.StandaloneFamilyRLAdapter(
        spec=sp1,
        critic=W4.PairedDiffRiskPenalizedRidgeLCB(
            family="F1", recipe_sha256=sp1.recipe_sha256(), enabled=False
        ),
    )
    g_b.alpha_seq[0].setflags(write=True)
    g_b.alpha_seq[0][:] = 0.3  # owner re-enables writes & mutates after sealing
    with pytest.raises(W4.Wave4IntegrityError, match="FORECAST_SHA256_STALE_AT_CONSUMPTION"):
        ad1.select_order_qty_micro(
            decision_view=_make_sample_decision_view(n_assets=8),
            forecast_bundle=g_b,
            session_idx=0,
        )
    with pytest.raises(TypeError, match="FORECAST_SHA256_MUST_BE_STR"):
        replace(_make_sample_forecast_bundle(), forecast_sha256=False)

    # A-P1-01: Strict scalar typing across spec, decision view & continuation utility!
    with pytest.raises(TypeError, match="STRICT_REAL_SCALAR_REQUIRED"):
        W4.Wave4ActionSpecV15("F1", cost_mult=np.float16(1))
    with pytest.raises(TypeError, match="STRICT_INT_REQUIRED"):
        W4.Wave4ActionSpecV15("F1", ow_impact_mode=2.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="STRICT_REAL_SCALAR_REQUIRED"):
        replace(_make_sample_decision_view(), margin_headroom=np.longdouble(2))
    cont_kw: dict[str, Any] = {
        "nav_end_action_usd": 1.0,
        "nav_end_gp_usd": 1.0,
        "jt_end_action_q32": [0],
        "jt_end_gp_q32": [0],
        "weights_end_action": [0.0],
        "weights_end_gp": [0.0],
        "edge_half_spread_end": [0.0],
        "impact_quad_end": [0.0],
        "branch_loss_action": 0.0,
        "branch_loss_gp": 0.0,
        "zeta_gp_es05": 0.0,
        "halted_mask_end": [False],
    }
    for bad_k, bad_v in (("nav_end_action_usd", np.nan), ("branch_loss_gp", np.inf)):
        with pytest.raises(ValueError, match="NON_FINITE_SCALAR"):
            W4.compute_unbiased_differential_continuation_target(**{**cont_kw, bad_k: bad_v})

    # A-P1-02: Certified `1/20` ceiling independent of FP32 representation & never relaxed!
    for p_rate in (0.05, np.float32(0.05)):
        cap_v = W4.compute_exact_pov_cap_micro(
            np.array([10**11], dtype=np.int64), max_adv_participation=p_rate, lot_size_micro=1
        )
        assert int(cap_v[0]) == 5_000_000_000
    cap_3 = W4.compute_exact_pov_cap_micro(
        np.array([10**11], dtype=np.int64),
        max_adv_participation=np.float32(0.03),
        lot_size_micro=1,
    )
    assert int(cap_3[0]) == 3_000_000_000  # exact `3/100`, not FP32 `0.0299999993...`
    with pytest.raises(ValueError, match="INVALID_MAX_ADV_PARTICIPATION"):
        W4.Wave4ActionSpecV15("F1", max_adv_participation=0.10)

    # A-P1-03: Canonical family stored before hashing (" f1 " == "F1")!
    assert W4.Wave4ActionSpecV15(" f1 ").recipe_sha256() == sp1.recipe_sha256()
    assert W4.Wave4ActionSpecV15(" f1 ").family == "F1"

    # Survivor A:311 (percent decoding) - a valid percent-encoded source MUST still be accepted!
    W4.validate_source_identifiers(["us%5Fdaily%5Fds2", "blocks%2Fus%2Fdaily.parquet"])
    # Survivor A:299 (uppercase digests) - non-lowercase hex rejected by critic & manifest!
    with pytest.raises(W4.Wave4IntegrityError, match="INVALID_RECIPE_SHA256"):
        W4.PairedDiffRiskPenalizedRidgeLCB(family="F1", recipe_sha256="F" * 64)
    # Survivor A:1000 (explicit asset-ID comparison) - diagnostic reason preserved!
    b_ids = _make_sample_forecast_bundle(family="F1", n_steps=1, n_assets=3)
    b_ids2 = replace(
        b_ids,
        asset_ids_seq=(np.array([3, 2, 1], dtype=np.int64),),
        forecast_sha256="",
    )
    xr_ids = W4.compute_7channel_bitwise_xor(b_ids, b_ids2)
    assert xr_ids["failure_reason"] == "ASSET_IDS_MISMATCH" and xr_ids["all_zero"] is False
    # Survivor A:2232 (penalized intercept) - Ridge intercept of a constant target is exactly 1.0
    x_r = np.random.default_rng(5).normal(size=(64, 6))
    beta_r, *_ = W4._fit_ridge_unpenalized_intercept(x_r, np.ones((64, 3), dtype=np.float64), 10.0)
    assert np.allclose(beta_r[0], 1.0, rtol=0.0, atol=1e-12)
    assert np.allclose(beta_r[1:], 0.0, rtol=0.0, atol=1e-12)
    # Survivor A:2827 (DSR deflation) - exact match vs independent `NormalDist` oracle!
    r_d = np.random.default_rng(9).normal(0.003, 0.01, size=250)
    nt_d, v_d = 5, 0.01
    nd = NormalDist()
    mu_d = float(np.mean(r_d))
    sd_d = float(np.std(r_d, ddof=1))
    z_d = (r_d - mu_d) / sd_d
    sr_d = mu_d / sd_d
    eg = 0.5772156649015329
    e_max = (1.0 - eg) * nd.inv_cdf(1.0 - 1.0 / nt_d) + eg * nd.inv_cdf(1.0 - 1.0 / (nt_d * math.e))
    sr_star_d = math.sqrt(v_d) * max(e_max, 0.0)
    den_d = 1.0 - float(np.mean(z_d**3)) * sr_d + 0.25 * (float(np.mean(z_d**4)) - 1.0) * sr_d**2
    dsr_oracle = nd.cdf((sr_d - sr_star_d) * math.sqrt(249.0) / math.sqrt(den_d))
    dsr_prod = W4.compute_deflated_sharpe_ratio(
        r_d, n_trials=nt_d, sr_trial_variance=v_d, require_deflation=True
    )
    assert sr_star_d > 0.05
    assert abs(dsr_prod["sr_star"] - sr_star_d) <= 1e-8
    assert abs(dsr_prod["dsr"] - dsr_oracle) <= 1e-8
    # Survivor A:2895 (one CPCV purge boundary) - exact match vs independent purged oracle!
    m_c = np.random.default_rng(13).normal(0.0, 0.01, size=(160, 4))
    m_c[:, 1] += 0.002
    cp = W4.compute_cpcv_pbo(m_c, n_blocks=8, k_test_blocks=2, purge_sessions=7)
    assert abs(cp["cpcv_mean_oos_sr_step"] - _cpcv_mean_oos_sr_oracle(m_c)) <= 1e-12
    # Survivor A:3302 (RL ES consistency) - understated RL ES05 ALONE is a hard `REJECT`!
    kw_es = _make_passing_gate_kwargs("F1")
    kw_es["rl_2x"]["es05_loss"] = max(kw_es["rl_2x"]["es05_loss"] - 1e-4, 0.0)
    assert gate(**kw_es)["failed_hard_checks"] == ["preflight_trajectory_risk_consistent"]
    # Survivor A:3317 (aggregate XOR) - nonzero `or_xor_u64` ALONE is a hard `REJECT`!
    kw_x = _make_passing_gate_kwargs("F1")
    kw_x["forecast_xor"]["or_xor_u64"] = 1
    assert gate(**kw_x)["failed_hard_checks"] == ["gate_8_7ch_xor_zero_and_sha"]
    # Survivor A:3860 (execution fees) - exact 5 bps fee on a $1,000 buy is charged to the femto!
    st_fee = W4.SimBranchState(
        cash_femto=1_000 * f,
        qty_micro=np.array([0], dtype=np.int64),
        ow_perm_q32=np.array([0], dtype=np.int64),
        ow_trans_q32=np.array([0], dtype=np.int64),
        peak_nav_femto=1_000 * f,
    )
    ev_fee = W4.ExecutionViewV15(
        exec_day_int=17101,
        open_px_i64=np.array([100 * p], dtype=np.int64),
        close_px_i64=np.array([100 * p], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=bool),
        adv_micro_exec=np.array([50_000 * q], dtype=np.int64),
    )
    _, nav_fee, res_fee, _ = W4.step_exact_ow2_branch_0femto(
        st_fee,
        np.array([10 * q], dtype=np.int64),
        ev_fee,
        edge_half_spread_rel=np.array([0.0], dtype=np.float64),
        sigma_q32=np.array([round(0.02 * W4.Q32_ONE)], dtype=np.int64),
        spec=W4.Wave4ActionSpecV15("F1", ow_lam_perm_q32=0, ow_lam_trans_q32=0),
        fee_ppb=500_000,
    )
    assert res_fee == 0
    assert nav_fee == 1_000 * f - 5 * 10**14


def test_team6_turn02_part_a_final_closures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL Astra Team #6 Turn-02 Part-A & §5 blockers (`5.1..5.4`, `P0`, `P1`)."""
    gate = W4.evaluate_wave4_v15_promotion_gate
    f, p, m = W4.FEMTO_SCALE, W4.PRICE_TICK_SCALE, W4.QTY_MICRO_SCALE

    # 5.1: Recomputed `det_wait_2x` & `3x` superiority + mandatory equal-length trajectories!
    k_wait = _make_passing_gate_kwargs("F1")
    x_rl = k_wait["rl_2x"]
    k_wait["det_wait_2x"].update(
        step_returns=x_rl["step_returns"].copy(),
        ann_sharpe=x_rl["ann_sharpe"] - 1e-10,
    )
    assert gate(**k_wait)["verdict"] == "INCONCLUSIVE"
    k_3x = _make_passing_gate_kwargs("F1")
    n_cal = len(k_3x["rl_2x"]["step_returns"])
    x_alt = np.tile([-0.01, 0.01], n_cal // 2)
    k_3x["gp_3x"].update(step_returns=x_alt, ann_sharpe=0.0)
    k_3x["rl_3x"].update(step_returns=x_alt - 1e-13, ann_sharpe=0.0)
    res_3x = gate(**k_3x)
    assert res_3x["verdict"] == "REJECT"
    assert "gate_2_delta_sr_3x_ge_0" in res_3x["failed_hard_checks"]
    for miss_k in ("rl_3x", "gp_3x", "det_wait_2x"):
        k_miss = _make_passing_gate_kwargs("F1")
        del k_miss[miss_k]["step_returns"]
        assert gate(**k_miss)["verdict"] == "REJECT"
    k_len = _make_passing_gate_kwargs("F1")
    k_len["rl_3x"]["step_returns"] = k_len["rl_3x"]["step_returns"][:-4]
    k_len["rl_3x"]["ann_sharpe"] = W4.compute_annualized_sharpe(k_len["rl_3x"]["step_returns"])
    assert gate(**k_len)["verdict"] == "REJECT"

    # 5.2: Reject impossible trial returns `<= -1.0` in CPCV/PBO & gate + zero-std P2 safety!
    k_imp = _make_passing_gate_kwargs("F1")
    r_rl = k_imp["rl_2x"]["step_returns"]
    k_imp.update(stat_02_trial_returns_matrix=np.column_stack([r_rl, r_rl - 1.1]), stat_02_pbo=0.0)
    assert gate(**k_imp)["verdict"] == "REJECT"
    with pytest.raises(ValueError, match="IMPOSSIBLE_TRIAL_RETURNS_LE_MINUS_1"):
        W4.compute_cpcv_pbo(
            np.column_stack([r_rl, r_rl - 1.1]), n_blocks=8, k_test_blocks=2, purge_sessions=7
        )
    with np.errstate(all="raise"):
        const_mat = np.column_stack([r_rl, np.zeros_like(r_rl)])
        pbo_const = W4.compute_cpcv_pbo(const_mat, n_blocks=8, k_test_blocks=2, purge_sessions=7)
        assert 0.0 <= pbo_const["pbo"] <= 1.0

    # 5.3: Shrinking BOTH `restored_keys` & `expected_checkpoint_keys` under 4-head SHA -> REJECT!
    k_ck = _make_passing_gate_kwargs("F1")
    core = ["model_state_dict", "decoupled_head_state_dict"]
    k_ck["checkpoint_manifest"]["restored_keys"] = list(core)
    k_ck["expected_checkpoint_keys"] = list(core)
    assert gate(**k_ck)["verdict"] == "REJECT"
    k_ck2 = _make_passing_gate_kwargs("F1")
    k_ck2["checkpoint_manifest"]["state_digests_sha256"] = {
        k: k_ck2["checkpoint_manifest"]["state_digests_sha256"][k] for k in core
    }
    k_ck2["checkpoint_manifest"]["restored_keys"] = list(core)
    k_ck2["expected_checkpoint_keys"] = list(core)
    assert gate(**k_ck2)["verdict"] == "REJECT"

    # 5.4: Contradictory `paired_log_wealth_lcb = -1.0` & `gate_z_fixed = nan` rejected in release!
    g_rel = {fam: gate(**_make_passing_gate_kwargs(fam)) for fam in W4.CANONICAL_FAMILIES}
    g_rel["F1"]["paired_log_wealth_lcb"] = -1.0
    with pytest.raises(W4.Wave4IntegrityError, match="INCONSISTENT_PAIRED_LCB"):
        W4.evaluate_5family_release_decision(g_rel)
    g_nan = {fam: gate(**_make_passing_gate_kwargs(fam)) for fam in W4.CANONICAL_FAMILIES}
    g_nan["F1"]["gate_z_fixed"] = float("nan")
    with pytest.raises(W4.Wave4IntegrityError, match="INVALID_GATE_Z_FIXED"):
        W4.evaluate_5family_release_decision(g_nan)

    # A-T02-P0-01: Mandatory PIT exit preserved & solved in strictly O(N) (`[1,1,-1,-1,-1]`)!
    dv_5 = _make_sample_decision_view(
        n_assets=5, live_qty_micro=np.array([1, 1, -1, -1, -1], dtype=np.int64) * m
    )
    px_5 = np.array([100, 90, 90, 60, 40], dtype=np.int64)
    dv_5 = replace(
        dv_5,
        prev_close_px_i64=px_5 * p,
        adv_usd_causal=px_5.astype(np.float64) * 50_000.0,
        active_pit_mask=np.array([False, True, True, True, True], dtype=bool),
    )
    u5 = np.ones(5, dtype=np.float64)
    sp_dn = W4.Wave4ActionSpecV15("F1", portfolio_mode="dollar_neutral", lot_size_micro=m)
    pr_5 = W4.build_a1_plus_action_proposals(
        decision_view=dv_5,
        alpha_t=0.0 * u5,
        sigma_t=0.02 * u5,
        epistemic_t=0.001 * u5,
        fp_up_t=0.3 * u5,
        fp_down_t=0.3 * u5,
        spec=sp_dn,
    )
    dq_r5 = pr_5.qty_by_action["a_R_derisk"]
    assert np.array_equal(dq_r5, np.array([-1, 0, 0, 1, 1], dtype=np.int64) * m)
    assert pr_5.dn_derisk_feasible is True and pr_5.dn_derisk_net_residual_femto == 0
    # 3-asset subset `[100, 90, 90, 50, 30, 20]` solved by O(1) meet-in-the-middle!
    dv_6 = _make_sample_decision_view(
        n_assets=6, live_qty_micro=np.array([1, 1, -1, -1, -1, -1], dtype=np.int64) * m
    )
    px_6 = np.array([100, 90, 90, 50, 30, 20], dtype=np.int64)
    dv_6 = replace(
        dv_6,
        prev_close_px_i64=px_6 * p,
        adv_usd_causal=px_6.astype(np.float64) * 50_000.0,
        active_pit_mask=np.array([False, True, True, True, True, True], dtype=bool),
    )
    u6 = np.ones(6, dtype=np.float64)
    pr_6 = W4.build_a1_plus_action_proposals(
        decision_view=dv_6,
        alpha_t=0.0 * u6,
        sigma_t=0.02 * u6,
        epistemic_t=0.001 * u6,
        fp_up_t=0.3 * u6,
        fp_down_t=0.3 * u6,
        spec=sp_dn,
    )
    assert np.array_equal(
        pr_6.qty_by_action["a_R_derisk"], np.array([-1, 0, 0, 1, 1, 1], dtype=np.int64) * m
    )
    assert pr_6.dn_derisk_feasible is True and pr_6.dn_derisk_net_residual_femto == 0
    # Non-neutral initial drift `[+2, -1]` repaired to exact `$0` (not skipped when `r == r_init`)!
    dv_dr = _make_sample_decision_view(
        n_assets=2, live_qty_micro=np.array([2, -1], dtype=np.int64) * m
    )
    u2 = np.ones(2, dtype=np.float64)
    pr_dr = W4.build_a1_plus_action_proposals(
        decision_view=dv_dr,
        alpha_t=0.0 * u2,
        sigma_t=0.02 * u2,
        epistemic_t=0.001 * u2,
        fp_up_t=0.3 * u2,
        fp_down_t=0.3 * u2,
        spec=sp_dn,
    )
    assert pr_dr.dn_derisk_net_residual_femto == 0
    # Infeasible frozen-opposing-leg case preserves mandatory exit and signals infeasibility!
    dv_inf = replace(
        _make_sample_decision_view(
            n_assets=2, live_qty_micro=np.array([1, -1], dtype=np.int64) * m
        ),
        active_pit_mask=np.array([False, True], dtype=bool),
        asof_tradable=np.array([True, False], dtype=bool),
    )
    pr_inf = W4.build_a1_plus_action_proposals(
        decision_view=dv_inf,
        alpha_t=0.0 * u2,
        sigma_t=0.02 * u2,
        epistemic_t=0.001 * u2,
        fp_up_t=0.3 * u2,
        fp_down_t=0.3 * u2,
        spec=sp_dn,
    )
    assert int(pr_inf.qty_by_action["a_R_derisk"][0]) == -1 * m
    assert pr_inf.dn_derisk_feasible is False and pr_inf.dn_derisk_net_residual_femto != 0

    # A-T02-P0-02: Execution respects zero-lot floor & lot divisibility (except full odd-lot exit)!
    st_z = W4.SimBranchState(1000 * f, [0], [0], [0], 1000 * f)
    ev_z = W4.ExecutionViewV15(17001, [p], [p], [False], [100])
    sp_1k = W4.Wave4ActionSpecV15("F1", lot_size_micro=1000)
    with pytest.raises(W4.Wave4IntegrityError, match="EXEC_ORDER_EXCEEDS_ADV_POV_CAP"):
        W4.step_exact_ow2_branch_0femto(
            st_z, [1], ev_z, edge_half_spread_rel=[0.0], sigma_q32=[0], spec=sp_1k, fee_ppb=0
        )
    ev_hi = W4.ExecutionViewV15(17001, [p], [p], [False], [100_000])
    with pytest.raises(W4.Wave4IntegrityError, match="EXEC_ORDER_NOT_LOT_ALIGNED"):
        W4.step_exact_ow2_branch_0femto(
            st_z, [500], ev_hi, edge_half_spread_rel=[0.0], sigma_q32=[0], spec=sp_1k, fee_ppb=0
        )
    # Explicitly permitted full odd-lot exit succeeds with 0-femto residual!
    st_odd = W4.SimBranchState(1000 * f, [500], [0], [0], 1000 * f)
    st_closed, _, res_odd, _ = W4.step_exact_ow2_branch_0femto(
        st_odd, [-500], ev_hi, edge_half_spread_rel=[0.0], sigma_q32=[0], spec=sp_1k, fee_ppb=0
    )
    assert res_odd == 0 and int(st_closed.qty_micro[0]) == 0

    # A-T02-P1-01: Strict scalar/array validation across all public numerical entrypoints!
    with pytest.raises(TypeError):
        W4.compute_rockafellar_uryasev_es([0.2], alpha=np.float16(0.05))
    with pytest.raises(TypeError):
        W4.compute_factor_var05_onk([1.0], [[1.0]], [[1.0]], [0.0], z_alpha=np.longdouble(0.7))
    with pytest.raises(TypeError):
        W4.PairedDiffRiskPenalizedRidgeLCB("F1", "a" * 64, critic_z_score=np.float16(2.0))
    with pytest.raises(TypeError):
        W4.compute_exact_pov_cap_micro([100], max_adv_participation=0.05, lot_size_micro=True)
    with pytest.raises(TypeError):
        W4.trunc_qty_to_lot_i64([True], 1)
    with pytest.raises(TypeError):
        W4.compute_ow2_pretrade_overhang_rel(
            [0],
            [0],
            gamma_q32=True,
            open_px_i64=[p],
            adv_micro_i64=[100],
            sigma_q32=[0],
            lam_p_q32=0,
            lam_t_q32=0,
        )
    with pytest.raises(ValueError, match="DIFFERENTIAL_CONTINUATION_SHAPE_MISMATCH"):
        W4.compute_unbiased_differential_continuation_target(
            nav_end_action_usd=1000.0,
            nav_end_gp_usd=1000.0,
            jt_end_action_q32=np.array([0, 0], dtype=np.int64),
            jt_end_gp_q32=np.array([0, 0], dtype=np.int64),
            weights_end_action=np.array([0.1], dtype=np.float64),
            weights_end_gp=np.array([0.1], dtype=np.float64),
            edge_half_spread_end=np.array([0.0], dtype=np.float64),
            impact_quad_end=np.array([0.0], dtype=np.float64),
            branch_loss_action=0.0,
            branch_loss_gp=0.0,
            zeta_gp_es05=0.01,
            halted_mask_end=np.array([False], dtype=bool),
        )

    # A-T02-P1-02: Canonical FP32 spec rate + zero upward rounding on tighter decimal limits!
    sp_f32 = W4.Wave4ActionSpecV15("F1", max_adv_participation=np.float32(0.05))
    sp_f64 = W4.Wave4ActionSpecV15("F1", max_adv_participation=0.05)
    assert sp_f32.max_adv_participation == 0.05
    assert sp_f32.recipe_sha256() == sp_f64.recipe_sha256()
    cap_tight = W4.compute_exact_pov_cap_micro(
        np.array([10**11], dtype=np.int64), max_adv_participation=0.049999999, lot_size_micro=1
    )
    assert int(cap_tight[0]) == 4_999_999_900

    # A-T02-P1-03: Monkeypatching module gate / ENTRY-01 globals can NEVER weaken certification!
    k_3x_fail = _make_passing_gate_kwargs("F1")
    r_bad3 = k_3x_fail["gp_3x"]["step_returns"] - 0.0005
    k_3x_fail["rl_3x"].update(step_returns=r_bad3, ann_sharpe=W4.compute_annualized_sharpe(r_bad3))
    assert gate(**k_3x_fail)["verdict"] == "REJECT"
    monkeypatch.setattr(W4, "GATE_MIN_DELTA_SR_3X", -10.0)
    monkeypatch.setattr(W4, "GATE_MAX_DD_DETERIORATION", 1.0)
    monkeypatch.setattr(W4, "GATE_MAX_ES05_RATIO", 10.0)
    monkeypatch.setattr(W4, "GATE_MIN_DSR", 0.0)
    monkeypatch.setattr(W4, "GATE_MAX_PBO", 1.0)
    monkeypatch.setattr(W4, "ENTRY01_MAX_TAU_IDX", 999)
    monkeypatch.setattr(W4, "ENTRY01_MIN_MEAN_GROSS", 0.0)
    assert gate(**k_3x_fail)["verdict"] == "REJECT"
    assert (
        W4.evaluate_entry_01_discretionary(
            np.r_[np.zeros(10), np.full(90, 0.3)], np.ones(100, dtype=bool)
        )["entry_01_pass"]
        is False
    )
    monkeypatch.undo()


def test_team6_turn03_part_a_final_closures() -> None:
    """Close ALL Astra Team #6 Turn-03 Part-A & Shared blockers (`T03-P0-01`, `A-P0/P1`)."""
    f, p, m = W4.FEMTO_SCALE, W4.PRICE_TICK_SCALE, W4.QTY_MICRO_SCALE

    def _book(q: list[int], px: list[int], active: list[int] | None = None) -> W4.DecisionViewV15:
        n = len(q)
        v = _make_sample_decision_view(n_assets=n, live_qty_micro=np.array(q, dtype=np.int64) * m)
        return replace(
            v,
            prev_close_px_i64=np.array(px, dtype=np.int64) * p,
            adv_usd_causal=np.array(px, dtype=np.float64) * 50_000.0,
            active_pit_mask=(
                np.ones(n, dtype=bool) if active is None else np.array(active, dtype=bool)
            ),
        )

    def _prop(v: W4.DecisionViewV15) -> W4.A1PlusProposalsV15:
        u = np.ones(len(v.live_qty_micro), dtype=np.float64)
        sp = W4.Wave4ActionSpecV15("F1", portfolio_mode="dollar_neutral", lot_size_micro=m)
        return W4.build_a1_plus_action_proposals(
            decision_view=v,
            alpha_t=0.0 * u,
            sigma_t=0.02 * u,
            epistemic_t=0.001 * u,
            fp_up_t=0.3 * u,
            fp_down_t=0.3 * u,
            spec=sp,
        )

    # T03-P0-01a: Repeated 5-asset book (`m=6`, `m=200`, `m=3000` => `N=15,000`) exact `$0` net!
    for mult in (6, 200, 3000):
        v_rep = _book(
            [1, 1, -1, -1, -1] * mult,
            [100, 90, 90, 60, 40] * mult,
            [0, 1, 1, 1, 1] * mult,
        )
        pr_rep = _prop(v_rep)
        dq_r = pr_rep.qty_by_action["a_R_derisk"]
        net = sum(
            (int(q0) + int(d0)) * int(px0)
            for q0, d0, px0 in zip(v_rep.live_qty_micro, dq_r, v_rep.prev_close_px_i64, strict=True)
        )
        assert net == 0
        assert pr_rep.dn_derisk_feasible is True and pr_rep.dn_derisk_net_residual_femto == 0
        assert np.all(dq_r[0::5] == -m)  # all mandatory exits preserved!

    # T03-P0-01b: Initial `$10` drift `[1,1,-1,-1]` at `[100,90,90,90]` restored to exact `$0`!
    v_d10 = _book([1, 1, -1, -1], [100, 90, 90, 90])
    pr_d10 = _prop(v_d10)
    assert pr_d10.dn_derisk_feasible is True and pr_d10.dn_derisk_net_residual_femto == 0
    assert np.array_equal(
        pr_d10.qty_by_action["a_R_derisk"], np.array([-1, 0, 1, 0], dtype=np.int64) * m
    )

    # T03-P0-01c: Full unwind solves `[1,1,-1,-1]` `[100,90,120,70]` to exact `$0`, AND adapter
    # excludes infeasible `a_R_derisk` on frozen `[1,1,-1,0]` `[100,90,190,100]` (`T04-P1-01`)!
    v_full = _book([1, 1, -1, -1], [100, 90, 120, 70], [0, 1, 1, 1])
    pr_full = _prop(v_full)
    assert pr_full.dn_derisk_feasible is True and pr_full.dn_derisk_net_residual_femto == 0
    assert np.array_equal(
        pr_full.qty_by_action["a_R_derisk"], np.array([-1, -1, 1, 1], dtype=np.int64) * m
    )
    v_inf = replace(
        _book([1, 1, -1, 0], [100, 90, 190, 100], [0, 1, 1, 1]),
        asof_tradable=np.array([True, False, True, True], dtype=bool),
        live_nav_femto=1_000 * f,
        peak_nav_femto=1_000 * f,
    )
    sp_dn = W4.Wave4ActionSpecV15(
        "F1",
        portfolio_mode="dollar_neutral",
        lot_size_micro=m,
        max_abs_weight=0.25,
        gross_leverage_cap=0.50,
    )
    u4 = np.ones(4, dtype=np.float64)
    alpha_inf = np.array([0.0, 0.0, 0.0, 0.02], dtype=np.float64)
    pr_inf = W4.build_a1_plus_action_proposals(
        decision_view=v_inf,
        alpha_t=alpha_inf,
        sigma_t=0.02 * u4,
        epistemic_t=0.001 * u4,
        fp_up_t=0.3 * u4,
        fp_down_t=0.3 * u4,
        spec=sp_dn,
    )
    assert pr_inf.dn_derisk_feasible is False and pr_inf.dn_derisk_net_residual_femto != 0
    assert pr_inf.feasible_by_action["a_1_gp"] is True
    assert pr_inf.net_residual_femto_by_action["a_1_gp"] == 0
    x_tr = np.tile(pr_inf.critic_features_6d, (80, 1))
    y_tr = np.zeros((80, 3), dtype=np.float64)
    y_tr[:, 2] = 0.05  # strongly favors infeasible `a_R_derisk`
    cr = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F1", recipe_sha256=sp_dn.recipe_sha256(), n_boot=16, block_len=5, seed=3
    )
    cr.fit(x_tr, y_tr)
    adapter = W4.StandaloneFamilyRLAdapter(spec=sp_dn, critic=cr)
    bnd = W4.make_frozen_forecast_bundle_v15(
        family="F1",
        horizon_name="H_O2O",
        day_ints=[int(v_inf.day_int)],
        asset_ids_seq=[v_inf.asset_ids],
        alpha_seq=[alpha_inf],
        sigma_seq=[np.full(4, 0.02, dtype=np.float64)],
        quantiles_seq=[np.zeros((4, 3), dtype=np.float64)],
        epistemic_score_seq=[np.full(4, 0.001, dtype=np.float64)],
        fp_up_seq=[np.full(4, 0.3, dtype=np.float64)],
        fp_down_seq=[np.full(4, 0.3, dtype=np.float64)],
        fp_survive_seq=[np.full(4, 0.4, dtype=np.float64)],
        checkpoint_provenance_sha256=VALID_SHA,
    )
    act_sel, dq_sel, _, diag_sel = adapter.select_order_qty_micro(
        decision_view=v_inf, forecast_bundle=bnd, session_idx=0
    )
    assert act_sel != "a_R_derisk"
    assert diag_sel["executable_feasible"] is True
    assert diag_sel["executable_net_residual_femto"] == 0
    assert "a_R_derisk" in diag_sel["excluded_infeasible_actions"]
    assert int(dq_sel[0]) == -m  # mandatory exit still preserved!

    # A-T03-P0-01: GP solver NEVER expands contractual `gross_leverage_cap` for neutrality!
    v_cap = replace(_book([600, 0], [100, 100]), asof_tradable=np.array([False, True], dtype=bool))
    sp_cap = W4.Wave4ActionSpecV15("F1", portfolio_mode="dollar_neutral", gross_leverage_cap=0.10)
    gp_cap = W4.solve_ow2_repaired_gp_step(
        alpha=np.array([0.0, 0.0], dtype=np.float64),
        sigma=np.array([0.02, 0.02], dtype=np.float64),
        decision_view=v_cap,
        spec=sp_cap,
    )
    assert float(np.sum(np.abs(gp_cap.weights))) <= 0.10 + 1e-12
    assert gp_cap.solver_kkt_residual >= 0.02

    # A-T03-P0-02: Signed `INT64_MIN` live position yields positive cover within cap on ALL 4 arms!
    v_i64 = replace(
        _book([0, 0], [1, 2], [0, 1]),
        live_qty_micro=np.array([-(2**63), 2**62], dtype=np.int64),
        prev_close_px_i64=np.array([10**7, 2 * 10**7], dtype=np.int64),
        adv_usd_causal=np.array([500.0, 1000.0], dtype=np.float64),
        live_nav_femto=10**12 * f,
        peak_nav_femto=10**12 * f,
    )
    pr_i64 = _prop(v_i64)
    for aname in W4.ACTION_NAMES_A1_PLUS:
        assert int(pr_i64.qty_by_action[aname][0]) == 2_500_000_000

    # A-T03-P1-01: Strict `project_weights_legal_exact`, `trunc0_div_int`, & exact `trunc_qty`!
    for bad_tol in (True, np.float16(1e-3), float("inf"), -1e-6):
        with pytest.raises((TypeError, ValueError)):
            W4.project_weights_legal_exact(
                [0.1, 0.0],
                w_live=[0.0, 0.0],
                frozen_mask=[False, False],
                lo_bound=[-0.2, -0.2],
                hi_bound=[0.2, 0.2],
                gross_cap=0.1,
                portfolio_mode="dollar_neutral",
                dual_tol=bad_tol,  # type: ignore[arg-type]
            )
    with pytest.raises(TypeError):
        W4.trunc0_div_int(True, 2)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        W4.trunc0_div_int(-2.5, 2)  # type: ignore[arg-type]
    assert int(W4.trunc_qty_to_lot_i64([float(2**54)], 5)[0]) == 18_014_398_509_481_980
    with pytest.raises(OverflowError):
        W4.trunc_qty_to_lot_i64([float(2**63)], 1)

    # A-T03-P1-02: Mandatory partial PIT exit (`10` sh) pinned across ALL 4 actions (not `9`)!
    v_pit10 = replace(
        _book([-100, 100], [100, 100], [0, 1]),
        adv_micro_causal=np.array([200 * m, 50_000 * m], dtype=np.int64),
        adv_usd_causal=np.array([20_000.0, 5e6], dtype=np.float64),
    )
    pr_pit10 = _prop(v_pit10)
    for aname in W4.ACTION_NAMES_A1_PLUS:
        assert int(pr_pit10.qty_by_action[aname][0]) == 10 * m


def test_team6_turn04_part_a_final_closures() -> None:
    """Close ALL Astra Team #6 Turn-04 Part-A blockers (`T04-P0-01`, `T04-P1-01`, P2 `%FF`)."""
    f, p, m = W4.FEMTO_SCALE, W4.PRICE_TICK_SCALE, W4.QTY_MICRO_SCALE

    # T04-P0-01: Post-lot integer gross cap NEVER exceeded by sub-lot truncation across all arms!
    va = replace(
        _make_sample_decision_view(
            n_assets=2, live_qty_micro=np.array([1_000 * m, 0], dtype=np.int64)
        ),
        prev_close_px_i64=np.array([100 * p, 10 * p], dtype=np.int64),
        adv_micro_causal=np.array([50_000 * m, 500_000 * m], dtype=np.int64),
        adv_usd_causal=np.array([5e6, 5e6], dtype=np.float64),
    )
    sa = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="long_only", gross_leverage_cap=0.10, lot_size_micro=100 * m
    )
    u2 = np.ones(2, dtype=np.float64)
    pa = W4.build_a1_plus_action_proposals(
        decision_view=va,
        alpha_t=np.array([0.01, 0.01085], dtype=np.float64),
        sigma_t=0.02 * u2,
        epistemic_t=0.001 * u2,
        fp_up_t=0.3 * u2,
        fp_down_t=0.3 * u2,
        spec=sa,
    )
    assert pa.gross_cap_femto == 100_000 * f
    for aname in W4.ACTION_NAMES_A1_PLUS:
        dq_a = pa.qty_by_action[aname]
        gross_a = sum(
            abs(int(q0) + int(d0)) * int(px0)
            for q0, d0, px0 in zip(va.live_qty_micro, dq_a, va.prev_close_px_i64, strict=True)
        )
        assert gross_a <= 100_000 * f, f"{aname} exceeded gross cap: {gross_a}"
        assert pa.gross_after_femto_by_action[aname] == gross_a
        assert pa.feasible_by_action[aname] is True

    # T04-P1-01a: ALL 4 arms (`a_0_mand`, `a_05_half`, `a_1_gp`, `a_R_derisk`) reach exact `$0`
    # net exposure on repeated 5-asset books (`N=30`, `N=1,000`, `N=15,000`)!
    sp_dn = W4.Wave4ActionSpecV15("F1", portfolio_mode="dollar_neutral", lot_size_micro=m)
    for mult in (6, 200, 3000):
        n_a = 5 * mult
        v_rep = replace(
            _make_sample_decision_view(
                n_assets=n_a,
                live_qty_micro=np.array([1, 1, -1, -1, -1] * mult, dtype=np.int64) * m,
            ),
            prev_close_px_i64=np.array([100, 90, 90, 60, 40] * mult, dtype=np.int64) * p,
            adv_usd_causal=np.array([100, 90, 90, 60, 40] * mult, dtype=np.float64) * 50_000.0,
            active_pit_mask=np.array([False, True, True, True, True] * mult, dtype=bool),
        )
        u_rep = np.ones(n_a, dtype=np.float64)
        pr_rep = W4.build_a1_plus_action_proposals(
            decision_view=v_rep,
            alpha_t=0.0 * u_rep,
            sigma_t=0.02 * u_rep,
            epistemic_t=0.001 * u_rep,
            fp_up_t=0.3 * u_rep,
            fp_down_t=0.3 * u_rep,
            spec=sp_dn,
        )
        for aname in W4.ACTION_NAMES_A1_PLUS:
            dq_arm = pr_rep.qty_by_action[aname]
            net_arm = sum(
                (int(q0) + int(d0)) * int(px0)
                for q0, d0, px0 in zip(
                    v_rep.live_qty_micro, dq_arm, v_rep.prev_close_px_i64, strict=True
                )
            )
            assert net_arm == 0, f"N={n_a} {aname} net={net_arm}"
            assert pr_rep.feasible_by_action[aname] is True
            assert np.all(dq_arm[0::5] == -m)

    # T04-P1-01b: Infeasible frozen `[600, 0]` with `alpha=[0.0, 0.02]` NEVER worsens `$60k` net!
    v_frz = replace(
        _make_sample_decision_view(
            n_assets=2, live_qty_micro=np.array([600 * m, 0], dtype=np.int64)
        ),
        prev_close_px_i64=np.array([100 * p, 100 * p], dtype=np.int64),
        adv_usd_causal=np.array([5e6, 5e6], dtype=np.float64),
        asof_tradable=np.array([False, True], dtype=bool),
    )
    sp_cap = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=0.10, lot_size_micro=m
    )
    gp_frz = W4.solve_ow2_repaired_gp_step(
        alpha=np.array([0.0, 0.02], dtype=np.float64),
        sigma=np.array([0.02, 0.02], dtype=np.float64),
        decision_view=v_frz,
        spec=sp_cap,
    )
    assert abs(float(np.sum(gp_frz.weights))) <= 0.06 + 1e-12
    assert float(np.sum(np.abs(gp_frz.weights))) <= 0.10 + 1e-12
    assert gp_frz.solver_kkt_residual >= 0.059
    pr_frz = W4.build_a1_plus_action_proposals(
        decision_view=v_frz,
        alpha_t=np.array([0.0, 0.02], dtype=np.float64),
        sigma_t=0.02 * u2,
        epistemic_t=0.001 * u2,
        fp_up_t=0.3 * u2,
        fp_down_t=0.3 * u2,
        spec=sp_cap,
    )
    for aname in W4.ACTION_NAMES_A1_PLUS:
        assert abs(pr_frz.net_residual_femto_by_action[aname]) <= 60_000 * f
        assert pr_frz.gross_after_femto_by_action[aname] <= 100_000 * f
        assert pr_frz.feasible_by_action[aname] is False

    # T04-P1-01c: Genuinely impossible 3-asset frozen book reports explicit residual fallback!
    v_imp3 = replace(
        _make_sample_decision_view(
            n_assets=3, live_qty_micro=np.array([1, 1, -1], dtype=np.int64) * m
        ),
        prev_close_px_i64=np.array([100, 90, 190], dtype=np.int64) * p,
        adv_usd_causal=np.array([5e6, 4.5e6, 9.5e6], dtype=np.float64),
        active_pit_mask=np.array([False, True, True], dtype=bool),
        asof_tradable=np.array([True, False, True], dtype=bool),
    )
    u3 = np.ones(3, dtype=np.float64)
    pr_imp3 = W4.build_a1_plus_action_proposals(
        decision_view=v_imp3,
        alpha_t=0.0 * u3,
        sigma_t=0.02 * u3,
        epistemic_t=0.001 * u3,
        fp_up_t=0.3 * u3,
        fp_down_t=0.3 * u3,
        spec=sp_dn,
    )
    assert pr_imp3.feasible_actions == ()
    cr3 = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F1", recipe_sha256=sp_dn.recipe_sha256(), n_boot=16, block_len=5, seed=7
    )
    y3 = np.zeros((80, 3), dtype=np.float64)
    y3[:, 2] = 0.05
    cr3.fit(np.tile(pr_imp3.critic_features_6d, (80, 1)), y3)
    ad3 = W4.StandaloneFamilyRLAdapter(spec=sp_dn, critic=cr3)
    bnd3 = W4.make_frozen_forecast_bundle_v15(
        family="F1",
        horizon_name="H_O2O",
        day_ints=[int(v_imp3.day_int)],
        asset_ids_seq=[v_imp3.asset_ids],
        alpha_seq=[np.zeros(3, dtype=np.float64)],
        sigma_seq=[np.full(3, 0.02, dtype=np.float64)],
        quantiles_seq=[np.zeros((3, 3), dtype=np.float64)],
        epistemic_score_seq=[np.full(3, 0.001, dtype=np.float64)],
        fp_up_seq=[np.full(3, 0.3, dtype=np.float64)],
        fp_down_seq=[np.full(3, 0.3, dtype=np.float64)],
        fp_survive_seq=[np.full(3, 0.4, dtype=np.float64)],
        checkpoint_provenance_sha256=VALID_SHA,
    )
    _, dq_imp3, _, diag_imp3 = ad3.select_order_qty_micro(
        decision_view=v_imp3, forecast_bundle=bnd3, session_idx=0
    )
    assert int(dq_imp3[0]) == -m
    assert diag_imp3["mode"] == "UNAVOIDABLE_INFEASIBLE_RESIDUAL_FALLBACK"
    assert diag_imp3["executable_feasible"] is False
    assert diag_imp3["feasible_actions"] == ()

    # P2 bonus (`A:358`): Malformed UTF-8 percent encoding `%FF` rejected fail-closed!
    with pytest.raises(W4.Wave4SealViolationError, match="MALFORMED_PERCENT_UTF8_FORBIDDEN"):
        W4.validate_source_identifiers(["us_daily_%FF_ds2"])


def test_team6_turn05_part_a_final_closures() -> None:
    """Close ALL Astra Team #6 Turn-05 Part-A blockers (`T05-P0-01`, `T05-P1-01..02`, `P2-01`)."""
    f, p, m = W4.FEMTO_SCALE, W4.PRICE_TICK_SCALE, W4.QTY_MICRO_SCALE
    nav = 1_000_000 * f

    # T05-P0-01a: Single-asset opening gap `$100 -> $110` trims `999 -> 909` sh (`<= $100k` gross)!
    va = _make_sample_decision_view(n_assets=1)
    sa = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="long_only", gross_leverage_cap=0.10, lot_size_micro=m
    )
    qa = W4.build_a1_plus_action_proposals(
        decision_view=va,
        alpha_t=np.array([0.02], dtype=np.float64),
        sigma_t=np.array([0.02], dtype=np.float64),
        epistemic_t=np.array([0.001], dtype=np.float64),
        fp_up_t=np.array([0.3], dtype=np.float64),
        fp_down_t=np.array([0.3], dtype=np.float64),
        spec=sa,
    ).qty_by_action["a_1_gp"]
    assert int(qa[0]) == 999 * m
    xa = W4.ExecutionViewV15(17101, [110 * p], [110 * p], [False], [50_000 * m])
    st_gap, _, res_gap, _ = W4.step_exact_ow2_branch_0femto(
        W4.SimBranchState(nav, [0], [0], [0], nav),
        qa,
        xa,
        edge_half_spread_rel=[0.0],
        sigma_q32=[0],
        spec=sa,
        fee_ppb=0,
    )
    assert res_gap == 0
    assert int(st_gap.qty_micro[0]) == 909 * m
    assert int(st_gap.qty_micro[0]) * (110 * p) <= 100_000 * f

    # T05-P0-01b: Halted closing leg (`open=100` & `0`) & `$11` gap on rotation stay `<= $100k`!
    st_rot = W4.SimBranchState(
        900_000 * f,
        [1_000 * m, 0],
        [0, 0],
        [0, 0],
        nav,
        last_valid_mark_px_i64=np.array([100 * p, 10 * p], dtype=np.int64),
    )
    dq_rot = np.array([-1_000 * m, 9_900 * m], dtype=np.int64)
    for ev_case, px_close in (
        (
            W4.ExecutionViewV15(
                17101,
                [100 * p, 10 * p],
                [100 * p, 10 * p],
                [True, False],
                [50_000 * m, 500_000 * m],
            ),
            [100 * p, 10 * p],
        ),
        (
            W4.ExecutionViewV15(
                17101, [0, 10 * p], [100 * p, 10 * p], [True, False], [50_000 * m, 500_000 * m]
            ),
            [100 * p, 10 * p],
        ),
        (
            W4.ExecutionViewV15(
                17101,
                [100 * p, 11 * p],
                [100 * p, 11 * p],
                [False, False],
                [50_000 * m, 500_000 * m],
            ),
            [100 * p, 11 * p],
        ),
    ):
        st_out, _, res_out, _ = W4.step_exact_ow2_branch_0femto(
            st_rot,
            dq_rot,
            ev_case,
            edge_half_spread_rel=[0.0, 0.0],
            sigma_q32=[0, 0],
            spec=sa,
            fee_ppb=0,
        )
        assert res_out == 0
        gross_out = sum(abs(int(st_out.qty_micro[i])) * px_close[i] for i in range(2))
        assert gross_out <= 100_000 * f

    # T05-P0-01c: Flat dollar-neutral pair with one halted leg produces `$0` net (NOT `-$50k`)!
    sp_dn_1 = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=0.20, lot_size_micro=m
    )
    ev_dn_h = W4.ExecutionViewV15(
        17101, [100 * p, 100 * p], [100 * p, 100 * p], [True, False], [50_000 * m, 50_000 * m]
    )
    st_dn_h, _, res_dn_h, _ = W4.step_exact_ow2_branch_0femto(
        W4.SimBranchState(nav, [0, 0], [0, 0], [0, 0], nav),
        np.array([500 * m, -500 * m], dtype=np.int64),
        ev_dn_h,
        edge_half_spread_rel=[0.0, 0.0],
        sigma_q32=[0, 0],
        spec=sp_dn_1,
        fee_ppb=0,
    )
    assert res_dn_h == 0
    assert int(st_dn_h.qty_micro[0]) == 0 and int(st_dn_h.qty_micro[1]) == 0

    # T05-P1-01a: `[100, -100] @ $501`, `lot=100*M`, `gross_cap=0.10` unwinds to `[-100, +100]`!
    u2 = np.ones(2, dtype=np.float64)
    v_501 = replace(
        _make_sample_decision_view(
            n_assets=2, live_qty_micro=np.array([100, -100], dtype=np.int64) * m
        ),
        prev_close_px_i64=np.array([501 * p, 501 * p], dtype=np.int64),
        adv_micro_causal=np.array([50_000 * m, 50_000 * m], dtype=np.int64),
        adv_usd_causal=np.array([25_050_000.0, 25_050_000.0], dtype=np.float64),
    )
    sp_501 = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=0.10, lot_size_micro=100 * m
    )
    pr_501 = W4.build_a1_plus_action_proposals(
        decision_view=v_501,
        alpha_t=0.0 * u2,
        sigma_t=0.02 * u2,
        epistemic_t=0.001 * u2,
        fp_up_t=0.3 * u2,
        fp_down_t=0.3 * u2,
        spec=sp_501,
    )
    assert len(pr_501.feasible_actions) == 4
    for aname in W4.ACTION_NAMES_A1_PLUS:
        assert np.array_equal(
            pr_501.qty_by_action[aname], np.array([-100 * m, 100 * m], dtype=np.int64)
        )
        assert pr_501.gross_after_femto_by_action[aname] == 0
        assert pr_501.net_residual_femto_by_action[aname] == 0

    # T05-P1-01b: OFF adapter on `[500, -500] @ $100`, `gross_cap=0.0999` returns feasible GP!
    v_off = replace(
        _make_sample_decision_view(
            n_assets=2, live_qty_micro=np.array([500, -500], dtype=np.int64) * m
        ),
        prev_close_px_i64=np.array([100 * p, 100 * p], dtype=np.int64),
        adv_usd_causal=np.array([5e6, 5e6], dtype=np.float64),
    )
    sp_off = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=0.0999, lot_size_micro=m
    )
    cr_off = W4.PairedDiffRiskPenalizedRidgeLCB(
        family="F1", recipe_sha256=sp_off.recipe_sha256(), enabled=False
    )
    ad_off = W4.StandaloneFamilyRLAdapter(spec=sp_off, critic=cr_off)
    bnd_off = W4.make_frozen_forecast_bundle_v15(
        family="F1",
        horizon_name="H_O2O",
        day_ints=[int(v_off.day_int)],
        asset_ids_seq=[v_off.asset_ids],
        alpha_seq=[np.zeros(2, dtype=np.float64)],
        sigma_seq=[np.full(2, 0.02, dtype=np.float64)],
        quantiles_seq=[np.zeros((2, 3), dtype=np.float64)],
        epistemic_score_seq=[np.full(2, 0.001, dtype=np.float64)],
        fp_up_seq=[np.full(2, 0.3, dtype=np.float64)],
        fp_down_seq=[np.full(2, 0.3, dtype=np.float64)],
        fp_survive_seq=[np.full(2, 0.4, dtype=np.float64)],
        checkpoint_provenance_sha256=VALID_SHA,
    )
    act_o, dq_o, pr_o, diag_o = ad_off.select_order_qty_micro(
        decision_view=v_off, forecast_bundle=bnd_off, session_idx=0
    )
    assert act_o == "a_1_gp"
    assert np.array_equal(dq_o, pr_o.qty_by_action["a_1_gp"])
    assert diag_o["executable_feasible"] is True
    assert diag_o["executable_gross_after_femto"] <= 99_900 * f
    assert diag_o["executable_net_residual_femto"] == 0

    # T05-P1-02: Frozen short `[-10, 0]` under `long_only` is NEVER advertised as feasible!
    v_fsh = _make_sample_decision_view(
        n_assets=2,
        live_qty_micro=np.array([-10, 0], dtype=np.int64) * m,
        asof_tradable=np.array([False, True], dtype=bool),
    )
    sp_lo = W4.Wave4ActionSpecV15("F1", portfolio_mode="long_only", lot_size_micro=m)
    pr_fsh = W4.build_a1_plus_action_proposals(
        decision_view=v_fsh,
        alpha_t=0.0 * u2,
        sigma_t=0.02 * u2,
        epistemic_t=0.001 * u2,
        fp_up_t=0.3 * u2,
        fp_down_t=0.3 * u2,
        spec=sp_lo,
    )
    assert pr_fsh.feasible_actions == ()
    for aname in W4.ACTION_NAMES_A1_PLUS:
        assert pr_fsh.feasible_by_action[aname] is False
        assert int(pr_fsh.qty_by_action[aname][0]) == 0

    # P2-01 bonus: `np.float32(0.1)` gross_leverage_cap canonicalizes identically to `0.1`!
    sp_f32_gc = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="long_only", gross_leverage_cap=np.float32(0.1), lot_size_micro=m
    )
    assert sp_f32_gc.gross_leverage_cap == 0.1
    assert sp_f32_gc.recipe_sha256() == sa.recipe_sha256()


def test_team6_turn06_part_a_final_closures() -> None:
    """Close ALL Astra Team #6 Turn-06 Part-A P0 blockers (`A-T06-P0-01`, `A-T06-P0-02`)."""
    f, p, m = W4.FEMTO_SCALE, W4.PRICE_TICK_SCALE, W4.QTY_MICRO_SCALE
    nav = 1_000_000 * f

    # A-T06-P0-01a: Missing opening & carried prior mark on nonzero holding MUST fail closed
    # BEFORE sizing regardless of `close_px_i64` (zero future closing-price causal leak!).
    sp_lo_100 = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="long_only", gross_leverage_cap=0.10, lot_size_micro=100 * m
    )
    st_nomark = W4.SimBranchState(900_000 * f, [1_000 * m, 0], [0, 0], [0, 0], nav)
    for future_close in (80, 90, 100, 110):
        ev_leak = W4.ExecutionViewV15(
            17101,
            [0, 10 * p],
            [future_close * p, 10 * p],
            [True, False],
            [500_000 * m, 500_000 * m],
        )
        with pytest.raises(
            W4.Wave4IntegrityError, match="MISSING_POSITIVE_MARK_ON_ACTIVE_POSITION"
        ):
            W4.step_exact_ow2_branch_0femto(
                st_nomark,
                np.array([0, 1_000 * m], dtype=np.int64),
                ev_leak,
                edge_half_spread_rel=[0.0, 0.0],
                sigma_q32=[0, 0],
                spec=sp_lo_100,
                fee_ppb=0,
            )

    # A-T06-P0-01b: With valid prior carried mark `$100`, opening fills are 100% invariant to
    # future closing prices `(80, 90, 100, 110)`!
    st_carried = W4.SimBranchState(
        900_000 * f,
        [1_000 * m, 0],
        [0, 0],
        [0, 0],
        nav,
        last_valid_mark_px_i64=np.array([100 * p, 10 * p], dtype=np.int64),
    )
    for order_req in (
        np.array([0, 1_000 * m], dtype=np.int64),
        np.array([-1_000 * m, 9_900 * m], dtype=np.int64),
    ):
        fills = []
        for future_close in (80, 90, 100, 110):
            ev_fc = W4.ExecutionViewV15(
                17101,
                [0, 10 * p],
                [future_close * p, 10 * p],
                [True, False],
                [500_000 * m, 500_000 * m],
            )
            st_fc, _, res_fc, _ = W4.step_exact_ow2_branch_0femto(
                st_carried,
                order_req,
                ev_fc,
                edge_half_spread_rel=[0.0, 0.0],
                sigma_q32=[0, 0],
                spec=sp_lo_100,
                fee_ppb=0,
            )
            assert res_fc == 0
            fills.append((st_fc.qty_micro - st_carried.qty_micro).tolist())
        assert fills == [[0, 0]] * 4

    # A-T06-P0-02a: Mandatory & executable closing slices are pinned when hedge leg halts!
    sp_dn_100 = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=0.10, lot_size_micro=100 * m
    )
    u2 = np.ones(2, dtype=np.float64)
    v_pit = replace(
        _make_sample_decision_view(
            n_assets=2,
            live_qty_micro=np.array([100, -100], dtype=np.int64) * m,
        ),
        active_pit_mask=np.array([False, True], dtype=bool),
        prev_close_px_i64=np.array([501 * p, 501 * p], dtype=np.int64),
        adv_micro_causal=np.array([500_000 * m, 500_000 * m], dtype=np.int64),
        adv_usd_causal=np.array([250_500_000.0, 250_500_000.0], dtype=np.float64),
    )
    pr_pit = W4.build_a1_plus_action_proposals(
        decision_view=v_pit,
        alpha_t=0.0 * u2,
        sigma_t=0.02 * u2,
        epistemic_t=0.001 * u2,
        fp_up_t=0.3 * u2,
        fp_down_t=0.3 * u2,
        spec=sp_dn_100,
    )
    st_pit = W4.SimBranchState(nav, [100 * m, -100 * m], [0, 0], [0, 0], nav)
    ev_pit = W4.ExecutionViewV15(
        17101, [501 * p, 501 * p], [501 * p, 501 * p], [False, True], [500_000 * m, 500_000 * m]
    )
    for aname in W4.ACTION_NAMES_A1_PLUS:
        dq_arm = pr_pit.qty_by_action[aname]
        assert np.array_equal(dq_arm, np.array([-100 * m, 100 * m], dtype=np.int64))
        st_ex, _, res_ex, _ = W4.step_exact_ow2_branch_0femto(
            st_pit,
            dq_arm,
            ev_pit,
            edge_half_spread_rel=[0.0, 0.0],
            sigma_q32=[0, 0],
            spec=sp_dn_100,
            fee_ppb=0,
        )
        assert res_ex == 0
        assert (st_ex.qty_micro - st_pit.qty_micro).tolist() == [-100 * m, 0]
        assert st_ex.qty_micro.tolist() == [0, -100 * m]

    # A-T06-P0-02b: Zero phantom / unrequested trades on untouched assets (`[100,-100,100,-100]`)!
    st_4 = W4.SimBranchState(nav, [100 * m, -100 * m, 100 * m, -100 * m], [0] * 4, [0] * 4, nav)
    ev_4 = W4.ExecutionViewV15(
        17101,
        [100 * p] * 4,
        [100 * p] * 4,
        [False, True, False, False],
        [500_000 * m] * 4,
    )
    st_4_out, _, res_4, _ = W4.step_exact_ow2_branch_0femto(
        st_4,
        np.array([-100 * m, 100 * m, 0, 0], dtype=np.int64),
        ev_4,
        edge_half_spread_rel=[0.0] * 4,
        sigma_q32=[0] * 4,
        spec=sp_dn_100,
        fee_ppb=0,
    )
    assert res_4 == 0
    assert (st_4_out.qty_micro - st_4.qty_micro).tolist() == [-100 * m, 0, 0, 0]
    assert st_4_out.qty_micro.tolist() == [0, -100 * m, 100 * m, -100 * m]

    # Even with a 5th asset submitting a worsening discretionary short, assets 2 & 3 stay 0,
    # asset 0 closing slice stays pinned, and only the discretionary opening on asset 4 is trimmed!
    st_5 = W4.SimBranchState(nav, [100 * m, -100 * m, 100 * m, -100 * m, 0], [0] * 5, [0] * 5, nav)
    ev_5 = W4.ExecutionViewV15(
        17101,
        [100 * p] * 5,
        [100 * p] * 5,
        [False, True, False, False, False],
        [500_000 * m] * 5,
    )
    st_5_out, _, res_5, _ = W4.step_exact_ow2_branch_0femto(
        st_5,
        np.array([-100 * m, 100 * m, 0, 0, -100 * m], dtype=np.int64),
        ev_5,
        edge_half_spread_rel=[0.0] * 5,
        sigma_q32=[0] * 5,
        spec=sp_dn_100,
        fee_ppb=0,
    )
    assert res_5 == 0
    assert (st_5_out.qty_micro - st_5.qty_micro).tolist() == [-100 * m, 0, 0, 0, 0]

    # A-T06-P0-02c: Halted-hedge sign-flip reversal (`[100,-100], [-199,+199], h=[False,True]`)
    # preserves `-100` closing slice and suppresses `-99` discretionary short under both caps!
    for cap_val in (0.02, 0.015):
        sp_rev = W4.Wave4ActionSpecV15(
            "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=cap_val, lot_size_micro=m
        )
        st_rev = W4.SimBranchState(nav, [100 * m, -100 * m], [0, 0], [0, 0], nav)
        ev_rev = W4.ExecutionViewV15(
            17101, [100 * p, 100 * p], [100 * p, 100 * p], [False, True], [500_000 * m, 500_000 * m]
        )
        st_rev_out, _, res_rev, _ = W4.step_exact_ow2_branch_0femto(
            st_rev,
            np.array([-199 * m, 199 * m], dtype=np.int64),
            ev_rev,
            edge_half_spread_rel=[0.0, 0.0],
            sigma_q32=[0, 0],
            spec=sp_rev,
            fee_ppb=0,
        )
        assert res_rev == 0
        assert (st_rev_out.qty_micro - st_rev.qty_micro).tolist() == [-100 * m, 0]
        assert st_rev_out.qty_micro.tolist() == [0, -100 * m]

    # A-T06-P0-02d: Opening gap `$100 -> $110` on flat neutral pair `[+100, -100]` (`lot=100`)
    # cleanly cancels both discretionary openings to `[0, 0]` (`$0` net)!
    st_gap2 = W4.SimBranchState(nav, [0, 0], [0, 0], [0, 0], nav)
    ev_gap2 = W4.ExecutionViewV15(
        17101, [110 * p, 100 * p], [110 * p, 100 * p], [False, False], [500_000 * m, 500_000 * m]
    )
    st_gap2_out, _, res_gap2, _ = W4.step_exact_ow2_branch_0femto(
        st_gap2,
        np.array([100 * m, -100 * m], dtype=np.int64),
        ev_gap2,
        edge_half_spread_rel=[0.0, 0.0],
        sigma_q32=[0, 0],
        spec=sp_dn_100,
        fee_ppb=0,
    )
    assert res_gap2 == 0
    assert st_gap2_out.qty_micro.tolist() == [0, 0]


def test_team6_turn07_part_a_final_go_closure() -> None:
    """Close final Astra Team #6 Turn-07 Part-A P1 (`A-T07-P1-01`: shared GP fallback)."""
    f, p, m = W4.FEMTO_SCALE, W4.PRICE_TICK_SCALE, W4.QTY_MICRO_SCALE

    # Exact Astra Turn-07 counterexample (`[400*M, 0, 0]` frozen long, `lot=100*M`, `cap=0.2`):
    # `a_R_derisk` cannot open hedges (`strict_derisk=True`), while `a_0_mand` is `$0` net feasible!
    sp = W4.Wave4ActionSpecV15(
        "F1",
        portfolio_mode="dollar_neutral",
        lot_size_micro=100 * m,
        gross_leverage_cap=0.20,
    )
    dv = _make_sample_decision_view(
        n_assets=3,
        live_qty_micro=np.array([400 * m, 0, 0], dtype=np.int64),
        asof_tradable=np.array([False, True, True], dtype=bool),
    )
    fb_base = _make_sample_forecast_bundle(n_steps=1, n_assets=3)
    fb = replace(
        fb_base,
        alpha_seq=(np.array([0.0, -3e-5, 0.0], dtype=np.float64),),
        forecast_sha256="",
    )
    fb = replace(fb, forecast_sha256=W4.compute_7channel_bundle_sha256(fb))
    critic_off = W4.PairedDiffRiskPenalizedRidgeLCB("F1", sp.recipe_sha256(), enabled=False)
    adapter_off = W4.StandaloneFamilyRLAdapter(spec=sp, critic=critic_off)
    act, dq, props, diag = adapter_off.select_order_qty_micro(
        decision_view=dv, forecast_bundle=fb, session_idx=0
    )
    assert act == "a_1_gp"
    assert np.array_equal(dq, props.qty_by_action["a_1_gp"])
    assert np.array_equal(dq, props.qty_by_action["a_0_mand"])
    assert dq.tolist() == [0, -200 * m, -200 * m]
    assert "a_1_gp" in props.feasible_actions
    assert "a_0_mand" in props.feasible_actions
    assert "a_R_derisk" not in props.feasible_actions
    assert diag["executable_feasible"] is True
    assert diag["executable_net_residual_femto"] == 0
    assert diag["executable_gross_after_femto"] == 80_000 * f
    assert diag["executable_gross_after_femto"] <= props.gross_cap_femto

    # Sweep asymmetric forecasts & frozen-inventory prices: whenever ANY arm is feasible,
    # OFF `a_1_gp` MUST be feasible with `$0` net, `<= gross_cap`, and `0-ULP` OFF byte parity!
    for px_tuple in ((100, 100, 100), (100, 50, 100), (120, 80, 40)):
        dv_px = replace(
            dv,
            prev_close_px_i64=np.array([x * p for x in px_tuple], dtype=np.int64),
            adv_usd_causal=np.array([50_000.0 * x for x in px_tuple], dtype=np.float64),
        )
        for a_vec in (
            (0.0, -3e-5, 0.0),
            (0.0, 0.0, -3e-5),
            (0.0, 3e-5, -6e-5),
            (0.0, -6e-5, 3e-5),
        ):
            fb_i = replace(
                fb_base,
                alpha_seq=(np.array(a_vec, dtype=np.float64),),
                forecast_sha256="",
            )
            fb_i = replace(fb_i, forecast_sha256=W4.compute_7channel_bundle_sha256(fb_i))
            act_i, dq_i, pr_i, dg_i = adapter_off.select_order_qty_micro(
                decision_view=dv_px, forecast_bundle=fb_i, session_idx=0
            )
            assert act_i == "a_1_gp"
            assert np.array_equal(dq_i, pr_i.qty_by_action["a_1_gp"])
            if pr_i.feasible_actions:
                assert dg_i["executable_feasible"] is True
                assert dg_i["executable_net_residual_femto"] == 0
                assert dg_i["executable_gross_after_femto"] <= pr_i.gross_cap_femto


def test_team6_turn08_part_a_final_go_closures() -> None:
    """Close ALL Astra Team #6 Turn-08 Part-A blockers (`T08-P0-01`, `T08-P1-01`)."""
    f, p, m = W4.FEMTO_SCALE, W4.PRICE_TICK_SCALE, W4.QTY_MICRO_SCALE
    nav = 1_000_000 * f

    def _run_step(
        q_sh: list[int],
        dq_sh: list[int],
        px_usd: list[int],
        halt: list[bool],
        *,
        cap: float,
        lot_sh: int = 100,
    ) -> tuple[list[int], int, int]:
        n = len(q_sh)
        sp = W4.Wave4ActionSpecV15(
            "F1",
            portfolio_mode="dollar_neutral",
            gross_leverage_cap=cap,
            lot_size_micro=lot_sh * m,
        )
        q0 = np.asarray(q_sh, dtype=np.int64) * m
        px = np.asarray(px_usd, dtype=np.int64) * p
        st = W4.SimBranchState(nav, q0, [0] * n, [0] * n, nav)
        ev = W4.ExecutionViewV15(17101, px, px, halt, [50_000 * m] * n)
        ns, _, res, _ = W4.step_exact_ow2_branch_0femto(
            st,
            np.asarray(dq_sh, dtype=np.int64) * m,
            ev,
            edge_half_spread_rel=[0.0] * n,
            sigma_q32=[0] * n,
            spec=sp,
            fee_ppb=0,
        )
        assert res == 0
        fill_sh = ((ns.qty_micro - q0) // m).tolist()
        net_usd = sum(int(ns.qty_micro[i] // m) * px_usd[i] for i in range(n))
        gross_usd = sum(abs(int(ns.qty_micro[i] // m)) * px_usd[i] for i in range(n))
        return fill_sh, net_usd, gross_usd

    # T08-P0-01a: ALL 6/6 asset permutations of `[0,100,-100] / [100,-200,100] / halt=[F,F,T]`
    # achieve exact `$0` net & `$20,000 <= cap` at both `cap=0.0201` and `cap=0.021`!
    base_q = [0, 100, -100]
    base_dq = [100, -200, 100]
    base_px = [100, 100, 100]
    base_h = [False, False, True]
    exp_fill = [100, -100, 0]
    for cap_v in (0.0201, 0.021):
        for perm in itertools.permutations(range(3)):
            fill_sh, net_usd, gross_usd = _run_step(
                [base_q[j] for j in perm],
                [base_dq[j] for j in perm],
                [base_px[j] for j in perm],
                [base_h[j] for j in perm],
                cap=cap_v,
                lot_sh=100,
            )
            assert fill_sh == [exp_fill[j] for j in perm]
            assert net_usd == 0
            assert gross_usd == 20_000

    # T08-P0-01b: Naturally generated GP proposal (`alpha=[0.01, -0.01, 0.0]`) achieves `$0` net!
    v_nat = replace(
        _make_sample_decision_view(
            n_assets=3, live_qty_micro=np.array([0, 100, -100], dtype=np.int64) * m
        ),
        prev_close_px_i64=np.array([100 * p, 100 * p, 100 * p], dtype=np.int64),
        adv_micro_causal=np.array([50_000 * m] * 3, dtype=np.int64),
        adv_usd_causal=np.array([5_000_000.0] * 3, dtype=np.float64),
    )
    sp_nat = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=0.0201, lot_size_micro=100 * m
    )
    pr_nat = W4.build_a1_plus_action_proposals(
        decision_view=v_nat,
        alpha_t=np.array([0.01, -0.01, 0.0], dtype=np.float64),
        sigma_t=np.full(3, 0.02, dtype=np.float64),
        epistemic_t=np.full(3, 0.001, dtype=np.float64),
        fp_up_t=np.full(3, 0.3, dtype=np.float64),
        fp_down_t=np.full(3, 0.3, dtype=np.float64),
        spec=sp_nat,
    )
    gp_sh = (pr_nat.qty_by_action["a_1_gp"] // m).tolist()
    assert gp_sh == [100, -200, 100]
    fill_nat, net_nat, gross_nat = _run_step(base_q, gp_sh, base_px, base_h, cap=0.0201, lot_sh=100)
    assert fill_nat == [100, -100, 0]
    assert net_nat == 0
    assert gross_nat == 20_000

    # T08-P1-01: Odd-lot reversal exact full closure `-q0` available in neutrality repair across
    # ALL 6/6 permutations, both signs, and both `cap=0.04` and combined gross-trimmed `cap=0.0201`!
    for sgn in (1, -1):
        oq = [sgn * v for v in (0, 50, -100)]
        odq = [sgn * v for v in (100, -100, 100)]
        opx = [100, 200, 100]
        oh = [False, False, True]
        oexp = [sgn * v for v in (100, -50, 0)]
        for cap_v in (0.04, 0.0201):
            for perm in itertools.permutations(range(3)):
                fill_o, net_o, gross_o = _run_step(
                    [oq[j] for j in perm],
                    [odq[j] for j in perm],
                    [opx[j] for j in perm],
                    [oh[j] for j in perm],
                    cap=cap_v,
                    lot_sh=100,
                )
                assert fill_o == [oexp[j] for j in perm]
                assert net_o == 0
                assert gross_o == 20_000

    # T08-P0-01c: Multi-opening bounded `<= 1,024`-combination recovery (2 retained hedges needed!)
    # Gross trimming removes `[+40, +60]` first, then Step 2 recovers BOTH to reach `$0` net!
    mq = [0, 0, 100, -100]
    mdq = [40, 60, -200, 100]
    mpx = [100, 100, 100, 100]
    mh = [False, False, False, True]
    mexp = [40, 60, -100, 0]
    for perm in ((0, 1, 2, 3), (2, 0, 1, 3), (3, 2, 1, 0)):
        fill_m, net_m, gross_m = _run_step(
            [mq[j] for j in perm],
            [mdq[j] for j in perm],
            [mpx[j] for j in perm],
            [mh[j] for j in perm],
            cap=0.0201,
            lot_sh=20,
        )
        assert fill_m == [mexp[j] for j in perm]
        assert net_m == 0
        assert gross_m == 20_000


def test_team6_turn09_part_a_final_go_closures() -> None:
    """Close Astra Team #6 Turn-09 Part-A blockers (`T09-P0-01`, `T09-P1-01`, `A-T09-P1-02/03`)."""
    f, p, m = W4.FEMTO_SCALE, W4.PRICE_TICK_SCALE, W4.QTY_MICRO_SCALE
    nav = 1_000_000 * f

    def _run_step_sh(
        q_sh: list[int],
        dq_sh: list[int],
        px_usd: list[int],
        halt: list[bool],
        *,
        cap: float,
        lot_sh: int = 10,
        cash_usd: int = 1_000_000,
        adv_sh: int = 50_000,
    ) -> tuple[list[int], int, int]:
        n = len(q_sh)
        sp = W4.Wave4ActionSpecV15(
            "F1",
            portfolio_mode="dollar_neutral",
            gross_leverage_cap=cap,
            lot_size_micro=lot_sh * m,
        )
        q0 = np.asarray(q_sh, dtype=np.int64) * m
        px = np.asarray(px_usd, dtype=np.int64) * p
        st = W4.SimBranchState(cash_usd * f, q0, [0] * n, [0] * n, cash_usd * f)
        ev = W4.ExecutionViewV15(17101, px, px, halt, [adv_sh * m] * n)
        ns, _, res, _ = W4.step_exact_ow2_branch_0femto(
            st,
            np.asarray(dq_sh, dtype=np.int64) * m,
            ev,
            edge_half_spread_rel=[0.0] * n,
            sigma_q32=[0] * n,
            spec=sp,
            fee_ppb=0,
        )
        assert res == 0
        fill_sh = ((ns.qty_micro - q0) // m).tolist()
        net_usd = sum(int(ns.qty_micro[i] // m) * px_usd[i] for i in range(n))
        gross_usd = sum(abs(int(ns.qty_micro[i] // m)) * px_usd[i] for i in range(n))
        return fill_sh, net_usd, gross_usd

    # T09-P0-01a: Exact 2-opposing-opening Diophantine solver above the 1,024 bound (`41 x 43`):
    # BOTH Astra repros x 6/6 permutations x both signs achieve exact `$0` net & `<= gross_cap`!
    for q_b, dq_b, px_b, cap_b, exp_b, exp_gross in (
        ([0, 300, -300], [400, -720, 300], [105, 100, 100], 0.085, [400, -420, 0], 84_000),
        ([0, 300, -300], [450, -840, 300], [115, 100, 100], 0.1081, [400, -460, 0], 92_000),
    ):
        for sgn in (1, -1):
            qs = [sgn * v for v in q_b]
            dqs = [sgn * v for v in dq_b]
            exps = [sgn * v for v in exp_b]
            for perm in itertools.permutations(range(3)):
                fill_p, net_p, gross_p = _run_step_sh(
                    [qs[j] for j in perm],
                    [dqs[j] for j in perm],
                    [px_b[j] for j in perm],
                    [[False, False, True][j] for j in perm],
                    cap=cap_b,
                    lot_sh=10,
                )
                assert fill_p == [exps[j] for j in perm]
                assert net_p == 0
                assert gross_p == exp_gross

    # T09-P0-01b: Natural GP proposal (`alpha=[0.02, -0.02, 0.0]`) achieves exact `$0` net!
    v_t9 = replace(
        _make_sample_decision_view(
            n_assets=3, live_qty_micro=np.array([0, 300, -300], dtype=np.int64) * m
        ),
        prev_close_px_i64=np.array([105 * p, 100 * p, 100 * p], dtype=np.int64),
        adv_micro_causal=np.array([50_000 * m] * 3, dtype=np.int64),
        adv_usd_causal=np.array([5_250_000.0, 5_000_000.0, 5_000_000.0], dtype=np.float64),
    )
    sp_t9 = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=0.085, lot_size_micro=10 * m
    )
    pr_t9 = W4.build_a1_plus_action_proposals(
        decision_view=v_t9,
        alpha_t=np.array([0.02, -0.02, 0.0], dtype=np.float64),
        sigma_t=np.full(3, 0.02, dtype=np.float64),
        epistemic_t=np.full(3, 0.001, dtype=np.float64),
        fp_up_t=np.full(3, 0.3, dtype=np.float64),
        fp_down_t=np.full(3, 0.3, dtype=np.float64),
        spec=sp_t9,
    )
    assert len(pr_t9.feasible_actions) == 4
    gp_t9_sh = (pr_t9.qty_by_action["a_1_gp"] // m).tolist()
    fill_t9, net_t9, gross_t9 = _run_step_sh(
        [0, 300, -300], gp_t9_sh, [105, 100, 100], [False, False, True], cap=0.085, lot_sh=10
    )
    assert net_t9 == 0
    assert gross_t9 <= 85_000
    assert fill_t9[2] == 0

    # T09-P1-01 + P2-03: Ascending vs descending prices stay strictly `O(N)` (zero `O(N^2)` scans)!
    m_sz = 2_000
    q_asc = np.asarray([0] * m_sz + [m_sz * m, -m_sz * m], dtype=np.int64)
    dq_asc = np.asarray([m] * m_sz + [-2 * m_sz * m, m_sz * m], dtype=np.int64)
    px_asc = np.asarray(
        [100 * p + (2 * i - m_sz + 1) * 10_000 for i in range(m_sz)] + [100 * p, 100 * p],
        dtype=np.int64,
    )
    px_desc = np.asarray(
        [100 * p + (2 * (m_sz - 1 - i) - m_sz + 1) * 10_000 for i in range(m_sz)]
        + [100 * p, 100 * p],
        dtype=np.int64,
    )
    h_asc = np.asarray([False] * (m_sz + 1) + [True], dtype=bool)
    adv_asc = np.full(m_sz + 2, 1_000_000 * m, dtype=np.int64)
    sp_asc = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=1.0, lot_size_micro=m
    )
    st_asc = W4.SimBranchState(
        200 * m_sz * f,
        q_asc,
        np.zeros(m_sz + 2, dtype=np.int64),
        np.zeros(m_sz + 2, dtype=np.int64),
        200 * m_sz * f,
    )
    t0 = time.perf_counter()
    st_a_out, _, res_a, _ = W4.step_exact_ow2_branch_0femto(
        st_asc,
        dq_asc,
        W4.ExecutionViewV15(17101, px_asc, px_asc, h_asc, adv_asc),
        edge_half_spread_rel=np.zeros(m_sz + 2, dtype=np.float64),
        sigma_q32=np.zeros(m_sz + 2, dtype=np.int64),
        spec=sp_asc,
        fee_ppb=0,
    )
    dt_asc = time.perf_counter() - t0
    st_d_out, _, res_d, _ = W4.step_exact_ow2_branch_0femto(
        st_asc,
        dq_asc,
        W4.ExecutionViewV15(17101, px_desc, px_desc, h_asc, adv_asc),
        edge_half_spread_rel=np.zeros(m_sz + 2, dtype=np.float64),
        sigma_q32=np.zeros(m_sz + 2, dtype=np.int64),
        spec=sp_asc,
        fee_ppb=0,
    )
    assert res_a == 0 and res_d == 0
    assert dt_asc < 1.5
    net_a = sum(int(st_a_out.qty_micro[i]) * int(px_asc[i]) for i in range(m_sz + 2))
    net_d = sum(int(st_d_out.qty_micro[i]) * int(px_desc[i]) for i in range(m_sz + 2))
    assert abs(net_a) == abs(net_d)

    # A-T09-P1-02 / [A-T09-CARBON-P1-01]: `O(1)` cardinality pre-check prevents eager OOM!
    sp_lot1 = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=1.0, lot_size_micro=1
    )
    st_l1 = W4.SimBranchState(nav, np.array([-250_001, 0], dtype=np.int64), [0, 0], [0, 0], nav)
    ev_l1 = W4.ExecutionViewV15(
        17101, [100 * p, 100 * p], [100 * p, 100 * p], [False, False], [50_000 * m, 50_000 * m]
    )
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        st_l1_out, _, res_l1, _ = W4.step_exact_ow2_branch_0femto(
            st_l1,
            np.array([0, 250_000], dtype=np.int64),
            ev_l1,
            edge_half_spread_rel=[0.0, 0.0],
            sigma_q32=[0, 0],
            spec=sp_lot1,
            fee_ppb=0,
        )
        _, peak_b_l1 = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    assert res_l1 == 0
    assert (st_l1_out.qty_micro - st_l1.qty_micro).tolist() == [0, 250_000]
    assert peak_b_l1 < 512_000

    # Carbon `lot=1` massive micro-unit multi-asset OOM guard (`10^9` raw levels/asset!):
    n_oom = 64
    q_oom = np.zeros(n_oom, dtype=np.int64)
    q_oom[0] = -1_000 * m - 1
    dq_oom = np.full(n_oom, -1_000 * m, dtype=np.int64)
    dq_oom[0] = 0
    dq_oom[1] = 1_000 * m
    px_oom = np.full(n_oom, 100 * p, dtype=np.int64)
    st_oom = W4.SimBranchState(
        10_000_000 * f, q_oom, np.zeros(n_oom, np.int64), np.zeros(n_oom, np.int64), 10_000_000 * f
    )
    ev_oom = W4.ExecutionViewV15(
        17101, px_oom, px_oom, np.zeros(n_oom, dtype=bool), np.full(n_oom, 50_000 * m, np.int64)
    )
    st_oom_out, _, res_oom, _ = W4.step_exact_ow2_branch_0femto(
        st_oom,
        dq_oom,
        ev_oom,
        edge_half_spread_rel=np.zeros(n_oom, dtype=np.float64),
        sigma_q32=np.zeros(n_oom, dtype=np.int64),
        spec=sp_lot1,
        fee_ppb=0,
    )
    assert res_oom == 0
    assert int(st_oom_out.qty_micro[1]) == 1_000 * m

    # A-T09-P1-03: Exact deterministic regression killing `A:2264` (`if r_odd != 0:` -> `False`)!
    fill_odd, net_odd, _ = _run_step_sh(
        [0, 0, 75, -100, -100],
        [102_700, -61_600, -100, 100, 0],
        [9, 15, 4, 1, 2],
        [False, False, False, True, False],
        cap=0.20,
        lot_sh=100,
        cash_usd=10_000_000,
        adv_sh=3_000_000,
    )
    assert fill_odd == [102_700, -61_600, -75, 0, 0]
    assert net_odd == 0


def test_team6_turn10_part_a_final_go_closure() -> None:
    """Close sole Astra Team #6 Turn-10 Part-A P0 (`T10-P0-01`: distributed opening neutrality)."""
    f, p, m = W4.FEMTO_SCALE, W4.PRICE_TICK_SCALE, W4.QTY_MICRO_SCALE

    def _run_sh(
        q_sh: list[int],
        dq_sh: list[int],
        px_usd: list[int],
        halt: list[bool],
        *,
        cap: float,
        lot_sh: int = 10,
        cash_usd: int = 1_000_000,
    ) -> tuple[list[int], int, int]:
        n = len(q_sh)
        sp = W4.Wave4ActionSpecV15(
            "F1",
            portfolio_mode="dollar_neutral",
            gross_leverage_cap=cap,
            lot_size_micro=lot_sh * m,
        )
        q0 = np.asarray(q_sh, dtype=np.int64) * m
        px = np.asarray(px_usd, dtype=np.int64) * p
        st = W4.SimBranchState(cash_usd * f, q0, [0] * n, [0] * n, cash_usd * f)
        ev = W4.ExecutionViewV15(17101, px, px, halt, [50_000 * m] * n)
        ns, _, res, _ = W4.step_exact_ow2_branch_0femto(
            st,
            np.asarray(dq_sh, dtype=np.int64) * m,
            ev,
            edge_half_spread_rel=[0.0] * n,
            sigma_q32=[0] * n,
            spec=sp,
            fee_ppb=0,
        )
        assert res == 0
        fill_sh = ((ns.qty_micro - q0) // m).tolist()
        net_usd = sum(int(ns.qty_micro[i] // m) * px_usd[i] for i in range(n))
        gross_usd = sum(abs(int(ns.qty_micro[i] // m)) * px_usd[i] for i in range(n))
        return fill_sh, net_usd, gross_usd

    # T10-P0-01a: ALL 24/24 permutations x 2 signs on BOTH identical-price `[105,105,100,100]`
    # and distinct-price `[104,106,100,100]` distributed openings achieve exact `$0` net!
    for px_b in ([105, 105, 100, 100], [104, 106, 100, 100]):
        for sgn in (1, -1):
            qs = [sgn * v for v in (0, 0, 300, -300)]
            dqs = [sgn * v for v in (200, 200, -720, 300)]
            exps = [sgn * v for v in (200, 200, -420, 0)]
            for perm in itertools.permutations(range(4)):
                fill_p, net_p, gross_p = _run_sh(
                    [qs[j] for j in perm],
                    [dqs[j] for j in perm],
                    [px_b[j] for j in perm],
                    [[False, False, False, True][j] for j in perm],
                    cap=0.085,
                    lot_sh=10,
                )
                assert fill_p == [exps[j] for j in perm]
                assert net_p == 0
                assert gross_p == 84_000

    # T10-P0-01b: Distributed opening-gap book (`220+230=450 @ $115` vs `-840 @ $100`, `cap=0.1081`)
    # requires aggregated regular-group Diophantine (`400 @ $115`, `-160 @ $100` -> `$0` net)!
    for sgn in (1, -1):
        qs_g = [sgn * v for v in (0, 0, 300, -300)]
        dqs_g = [sgn * v for v in (220, 230, -840, 300)]
        for perm in itertools.permutations(range(4)):
            fill_g, net_g, gross_g = _run_sh(
                [qs_g[j] for j in perm],
                [dqs_g[j] for j in perm],
                [[115, 115, 100, 100][j] for j in perm],
                [[False, False, False, True][j] for j in perm],
                cap=0.1081,
                lot_sh=10,
            )
            assert net_g == 0
            assert gross_g == 92_000
            assert sum(fill_g[k] for k in range(4) if perm[k] in (0, 1)) == sgn * 400
            assert fill_g[perm.index(2)] == sgn * -460
            assert fill_g[perm.index(3)] == 0

    # T10-P0-01c: Natural GP proposal (`alpha=[0.02, 0.02, -0.02, 0.0]`) achieves exact `$0` net!
    v_sp = replace(
        _make_sample_decision_view(
            n_assets=4, live_qty_micro=np.array([0, 0, 300, -300], dtype=np.int64) * m
        ),
        prev_close_px_i64=np.array([105 * p, 105 * p, 100 * p, 100 * p], dtype=np.int64),
        adv_micro_causal=np.array([50_000 * m] * 4, dtype=np.int64),
        adv_usd_causal=np.array([5_250_000.0, 5_250_000.0, 5_000_000.0, 5_000_000.0]),
    )
    sp_sp = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=0.085, lot_size_micro=10 * m
    )
    pr_sp = W4.build_a1_plus_action_proposals(
        decision_view=v_sp,
        alpha_t=np.array([0.02, 0.02, -0.02, 0.0], dtype=np.float64),
        sigma_t=np.full(4, 0.02, dtype=np.float64),
        epistemic_t=np.full(4, 0.001, dtype=np.float64),
        fp_up_t=np.full(4, 0.3, dtype=np.float64),
        fp_down_t=np.full(4, 0.3, dtype=np.float64),
        spec=sp_sp,
    )
    assert len(pr_sp.feasible_actions) == 4
    gp_sp = (pr_sp.qty_by_action["a_1_gp"] // m).tolist()
    _, net_gp, gross_gp = _run_sh(
        [0, 0, 300, -300], gp_sp, [105, 105, 100, 100], [False, False, False, True], cap=0.085
    )
    assert net_gp == 0
    assert gross_gp <= 85_000

    # T10-P0-01d: Production-scale `N=15,000` distributed-opening permutation parity
    # (reversal last vs reversal first -> BOTH reach exact `$0` net & identical `$3.15M` gross!)
    m_d = 14_998
    pos_dq = [2 * m, 2 * m] + [m] * (m_d - 2)
    q_rev_last = np.asarray([0] * m_d + [11_250 * m, -11_250 * m], dtype=np.int64)
    dq_rev_last = np.asarray(pos_dq + [-27_000 * m, 11_250 * m], dtype=np.int64)
    px_rev_last = np.asarray([105 * p] * m_d + [100 * p, 100 * p], dtype=np.int64)
    h_rev_last = np.asarray([False] * (m_d + 1) + [True], dtype=bool)
    q_rev_first = np.asarray([11_250 * m, -11_250 * m] + [0] * m_d, dtype=np.int64)
    dq_rev_first = np.asarray([-27_000 * m, 11_250 * m] + pos_dq, dtype=np.int64)
    px_rev_first = np.asarray([100 * p, 100 * p] + [105 * p] * m_d, dtype=np.int64)
    h_rev_first = np.asarray([False, True] + [False] * m_d, dtype=bool)
    adv_d = np.full(m_d + 2, 1_000_000 * m, dtype=np.int64)
    sp_d = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=0.3155, lot_size_micro=m
    )
    cash_d = 10_000_000 * f
    res_pair: list[tuple[int, int]] = []
    for q_v, dq_v, px_v, h_v in (
        (q_rev_last, dq_rev_last, px_rev_last, h_rev_last),
        (q_rev_first, dq_rev_first, px_rev_first, h_rev_first),
    ):
        st_d = W4.SimBranchState(
            cash_d,
            q_v,
            np.zeros(m_d + 2, dtype=np.int64),
            np.zeros(m_d + 2, dtype=np.int64),
            cash_d,
        )
        ns_d, _, r_d, _ = W4.step_exact_ow2_branch_0femto(
            st_d,
            dq_v,
            W4.ExecutionViewV15(17101, px_v, px_v, h_v, adv_d),
            edge_half_spread_rel=np.zeros(m_d + 2, dtype=np.float64),
            sigma_q32=np.zeros(m_d + 2, dtype=np.int64),
            spec=sp_d,
            fee_ppb=0,
        )
        assert r_d == 0
        net_d = sum(int(ns_d.qty_micro[k]) * int(px_v[k]) for k in range(m_d + 2))
        gross_d = sum(abs(int(ns_d.qty_micro[k])) * int(px_v[k]) for k in range(m_d + 2))
        res_pair.append((net_d, gross_d))
    assert res_pair[0] == (0, 3_150_000 * f)
    assert res_pair[1] == (0, 3_150_000 * f)


def test_team6_turn11_part_a_final_go_closures() -> None:
    """Close ALL Astra Team #6 Turn-11 Part-A blockers (`T11-P0-01`, `T11-P1-01`)."""
    f, p, m = W4.FEMTO_SCALE, W4.PRICE_TICK_SCALE, W4.QTY_MICRO_SCALE

    def _run_t11(
        q_sh: list[int],
        dq_sh: list[int],
        op_usd: list[int],
        halt: list[bool],
        *,
        cap: float,
        lot_sh: int = 10,
        cash_usd: int = 1_000_000,
        cl_usd: list[int] | None = None,
    ) -> tuple[list[int], int, int, int]:
        n = len(q_sh)
        sp = W4.Wave4ActionSpecV15(
            "F1",
            portfolio_mode="dollar_neutral",
            gross_leverage_cap=cap,
            lot_size_micro=lot_sh * m,
        )
        q0 = np.asarray(q_sh, dtype=np.int64) * m
        op = np.asarray(op_usd, dtype=np.int64) * p
        cl = op if cl_usd is None else np.asarray(cl_usd, dtype=np.int64) * p
        st = W4.SimBranchState(cash_usd * f, q0, [0] * n, [0] * n, cash_usd * f)
        ev = W4.ExecutionViewV15(17101, op, cl, halt, [50_000 * m] * n)
        ns, nav_c, res, _ = W4.step_exact_ow2_branch_0femto(
            st,
            np.asarray(dq_sh, dtype=np.int64) * m,
            ev,
            edge_half_spread_rel=[0.0] * n,
            sigma_q32=[0] * n,
            spec=sp,
            fee_ppb=0,
        )
        assert res == 0
        fill_sh = ((ns.qty_micro - q0) // m).tolist()
        net_usd = sum(int(ns.qty_micro[i] // m) * op_usd[i] for i in range(n))
        gross_usd = sum(abs(int(ns.qty_micro[i] // m)) * op_usd[i] for i in range(n))
        return fill_sh, net_usd, gross_usd, nav_c

    # T11-P0-01: Dispersed opening gaps `$113/$117` (`23 x 24 x 55 = 30,360 > 1,024`!):
    # ALL 48/48 permutations & signs achieve exact `$0` net & exact minimum `$64,000` gross!
    for sgn in (1, -1):
        qs = [sgn * v for v in (0, 0, 300, -300)]
        dqs = [sgn * v for v in (220, 230, -840, 300)]
        exps = [sgn * v for v in (190, 90, -320, 0)]
        for perm in itertools.permutations(range(4)):
            fill_p, net_p, gross_p, _ = _run_t11(
                [qs[j] for j in perm],
                [dqs[j] for j in perm],
                [[113, 117, 100, 100][j] for j in perm],
                [[False, False, False, True][j] for j in perm],
                cap=0.1081,
                lot_sh=10,
            )
            assert fill_p == [exps[j] for j in perm]
            assert net_p == 0
            assert gross_p == 64_000

    # T11-P0-01b: When 2-group opposite-sign reaches `$0` net at higher gross (`$92,000`),
    # Layer 2B-MultiGroup still finds the strictly lower-gross 3-group `$0`-net (`$64,000`)!
    fill_3g, net_3g, gross_3g, _ = _run_t11(
        [0, 0, 300, -300],
        [400, 220, -840, 300],
        [115, 113, 100, 100],
        [False, False, False, True],
        cap=0.125,
        lot_sh=10,
    )
    assert fill_3g == [180, 100, -320, 0]
    assert net_3g == 0
    assert gross_3g == 64_000

    # T11-P0-01c: 4-group dispersed prices (`103,950 > 1,024` raw, `rem_prod = 90 <= 1,024`)
    # achieve exact `$0` net and exact triangle-inequality minimum gross (`$60,000`)!
    fill_4g, net_4g, gross_4g, _ = _run_t11(
        [0, 0, 0, 300, -300],
        [80, 90, 200, -840, 300],
        [111, 113, 117, 100, 100],
        [False, False, False, False, True],
        cap=0.1081,
        lot_sh=10,
    )
    assert net_4g == 0
    assert gross_4g == 60_000
    assert fill_4g[3] == -300 and fill_4g[4] == 0

    # T11-P1-01a: Buy-first vs Reversal-first (`[0,100,-100], [200,-300,100], cap=0.0401`)
    # produce IDENTICAL `$0` net, `$40,000` gross, and closing NAV (`$1,000,200` @ close `$101`)!
    for sgn in (1, -1):
        qs1 = [sgn * v for v in (0, 100, -100)]
        dqs1 = [sgn * v for v in (200, -300, 100)]
        exps1 = [sgn * v for v in (200, -200, 0)]
        for perm in itertools.permutations(range(3)):
            fill_1, net_1, gross_1, nav_1 = _run_t11(
                [qs1[j] for j in perm],
                [dqs1[j] for j in perm],
                [100, 100, 100],
                [[False, False, True][j] for j in perm],
                cap=0.0401,
                lot_sh=100,
                cl_usd=[[101, 100, 100][j] for j in perm],
            )
            assert fill_1 == [exps1[j] for j in perm]
            assert net_1 == 0
            assert gross_1 == 40_000
            assert nav_1 == (1_000_000 + sgn * 200) * f

    # T11-P1-01b: When single-reduction `$40k > $25k` doesn't fit, ALL 6/6 perms still agree!
    for perm in itertools.permutations(range(3)):
        fill_2, net_2, gross_2, _ = _run_t11(
            [[0, 100, -100][j] for j in perm],
            [[200, -300, 100][j] for j in perm],
            [100, 100, 100],
            [[False, False, True][j] for j in perm],
            cap=0.025,
            lot_sh=100,
        )
        assert fill_2 == [[100, -100, 0][j] for j in perm]
        assert net_2 == 0
        assert gross_2 == 20_000

    # T11-P1-01c: Production-scale `N=15,000` gross parity (`$3,150,000` in BOTH orderings,
    # eliminating the `$1,260,000` reversal-last vs reversal-first gross discrepancy!)
    m_15 = 14_998
    pos_15 = [2 * m, 2 * m] + [m] * (m_15 - 2)
    q_last = np.asarray([0] * m_15 + [6_300 * m, -6_300 * m], dtype=np.int64)
    dq_last = np.asarray(pos_15 + [-22_050 * m, 6_300 * m], dtype=np.int64)
    px_last = np.asarray([105 * p] * m_15 + [100 * p, 100 * p], dtype=np.int64)
    h_last = np.asarray([False] * (m_15 + 1) + [True], dtype=bool)
    q_first = np.asarray([6_300 * m, -6_300 * m] + [0] * m_15, dtype=np.int64)
    dq_first = np.asarray([-22_050 * m, 6_300 * m] + pos_15, dtype=np.int64)
    px_first = np.asarray([100 * p, 100 * p] + [105 * p] * m_15, dtype=np.int64)
    h_first = np.asarray([False, True] + [False] * m_15, dtype=bool)
    adv_15 = np.full(m_15 + 2, 1_000_000 * m, dtype=np.int64)
    sp_15 = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=0.7875, lot_size_micro=m
    )
    cash_15 = 4_000_000 * f
    res_15: list[tuple[int, int]] = []
    for q_v, dq_v, px_v, h_v in (
        (q_last, dq_last, px_last, h_last),
        (q_first, dq_first, px_first, h_first),
    ):
        st_15 = W4.SimBranchState(
            cash_15,
            q_v,
            np.zeros(m_15 + 2, dtype=np.int64),
            np.zeros(m_15 + 2, dtype=np.int64),
            cash_15,
        )
        ns_15, _, r_15, _ = W4.step_exact_ow2_branch_0femto(
            st_15,
            dq_v,
            W4.ExecutionViewV15(17101, px_v, px_v, h_v, adv_15),
            edge_half_spread_rel=np.zeros(m_15 + 2, dtype=np.float64),
            sigma_q32=np.zeros(m_15 + 2, dtype=np.int64),
            spec=sp_15,
            fee_ppb=0,
        )
        assert r_15 == 0
        net_15 = sum(int(ns_15.qty_micro[k]) * int(px_v[k]) for k in range(m_15 + 2))
        gross_15 = sum(abs(int(ns_15.qty_micro[k])) * int(px_v[k]) for k in range(m_15 + 2))
        res_15.append((net_15, gross_15))
    assert res_15[0] == (0, 3_150_000 * f)
    assert res_15[1] == (0, 3_150_000 * f)

    # T11-P1-01d: Second `N=15,000` gross-parity fixture (`$3,003,000` in BOTH orderings,
    # eliminating the `$3,003,000` vs `$3,145,800` reversal-last vs reversal-first mismatch!)
    ones_15 = [m] * m_15
    q_b_last = np.asarray([0] * m_15 + [15_000 * m, -15_000 * m], dtype=np.int64)
    dq_b_last = np.asarray(ones_15 + [-30_748 * m, 15_000 * m], dtype=np.int64)
    q_b_first = np.asarray([15_000 * m, -15_000 * m] + [0] * m_15, dtype=np.int64)
    dq_b_first = np.asarray([-30_748 * m, 15_000 * m] + ones_15, dtype=np.int64)
    sp_15b = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=0.0315, lot_size_micro=m
    )
    cash_15b = 100_000_000 * f
    res_15b: list[tuple[int, int]] = []
    for q_v, dq_v, px_v, h_v in (
        (q_b_last, dq_b_last, px_last, h_last),
        (q_b_first, dq_b_first, px_first, h_first),
    ):
        st_15b = W4.SimBranchState(
            cash_15b,
            q_v,
            np.zeros(m_15 + 2, dtype=np.int64),
            np.zeros(m_15 + 2, dtype=np.int64),
            cash_15b,
        )
        ns_15b, _, r_15b, _ = W4.step_exact_ow2_branch_0femto(
            st_15b,
            dq_v,
            W4.ExecutionViewV15(17101, px_v, px_v, h_v, adv_15),
            edge_half_spread_rel=np.zeros(m_15 + 2, dtype=np.float64),
            sigma_q32=np.zeros(m_15 + 2, dtype=np.int64),
            spec=sp_15b,
            fee_ppb=0,
        )
        assert r_15b == 0
        net_15b = sum(int(ns_15b.qty_micro[k]) * int(px_v[k]) for k in range(m_15 + 2))
        gross_15b = sum(abs(int(ns_15b.qty_micro[k])) * int(px_v[k]) for k in range(m_15 + 2))
        res_15b.append((net_15b, gross_15b))
    assert res_15b[0] == (0, 3_003_000 * f)
    assert res_15b[1] == (0, 3_003_000 * f)


def test_team6_turn12_part_a_final_go_closure() -> None:
    """Close sole Astra Team #6 Turn-12 Part-A blocker (`A-T12-P0-01`: odd-offset singletons)."""
    f, p, m = W4.FEMTO_SCALE, W4.PRICE_TICK_SCALE, W4.QTY_MICRO_SCALE

    def _run_t12(
        q_sh: list[int],
        dq_sh: list[int],
        op_usd: list[int],
        halt: list[bool],
        *,
        cap: float,
        lot_sh: int = 10,
    ) -> tuple[list[int], int, int]:
        n = len(q_sh)
        sp = W4.Wave4ActionSpecV15(
            "F1",
            portfolio_mode="dollar_neutral",
            gross_leverage_cap=cap,
            lot_size_micro=lot_sh * m,
        )
        q0 = np.asarray(q_sh, dtype=np.int64) * m
        op = np.asarray(op_usd, dtype=np.int64) * p
        st = W4.SimBranchState(1_000_000 * f, q0, [0] * n, [0] * n, 1_000_000 * f)
        ev = W4.ExecutionViewV15(17101, op, op, halt, [50_000 * m] * n)
        ns, _, res, _ = W4.step_exact_ow2_branch_0femto(
            st,
            np.asarray(dq_sh, dtype=np.int64) * m,
            ev,
            edge_half_spread_rel=[0.0] * n,
            sigma_q32=[0] * n,
            spec=sp,
            fee_ppb=0,
        )
        assert res == 0
        fill_sh = ((ns.qty_micro - q0) // m).tolist()
        net_usd = sum(int(ns.qty_micro[i] // m) * op_usd[i] for i in range(n))
        gross_usd = sum(abs(int(ns.qty_micro[i] // m)) * op_usd[i] for i in range(n))
        return fill_sh, net_usd, gross_usd

    # A-T12-P0-01: Identical odd-lot reversal offsets (`q=[-5,-5,310,-300], dq=[230,230,-760,300],
    # open=[105,105,100,100], halt=[F,F,F,T], cap=0.0901, lot=10`) preserve BOTH independent
    # singletons in Layer 2B-MultiGroup (`rem_prod=24 <= 1,024`) -> `$0` net & `$84,000` min gross
    # across ALL `48/48` permutations and signs!
    for sgn in (1, -1):
        qs = [sgn * v for v in (-5, -5, 310, -300)]
        dqs = [sgn * v for v in (230, 230, -760, 300)]
        for perm in itertools.permutations(range(4)):
            fill_p, net_p, gross_p = _run_t12(
                [qs[j] for j in perm],
                [dqs[j] for j in perm],
                [[105, 105, 100, 100][j] for j in perm],
                [[False, False, False, True][j] for j in perm],
                cap=0.0901,
                lot_sh=10,
            )
            assert net_p == 0
            assert gross_p == 84_000
            inv = {orig: pos for pos, orig in enumerate(perm)}
            # Halted asset untouched, reversal closing slice preserved, both odd reversals active
            assert fill_p[inv[3]] == 0
            assert fill_p[inv[2]] == sgn * -430
            assert (fill_p[inv[0]] - sgn * 5) + (fill_p[inv[1]] - sgn * 5) == sgn * 400

    # Three identical odd-lot reversal offsets (`q=[-5,-5,-5,320,-300]`, `px=104`, `rem_prod = 256`)
    # ALL THREE required simultaneously (`375 * 104 - 90 * 100 - 300 * 100 = 0`, `$78,000` gross)!
    for sgn in (1, -1):
        _, net_3, gross_3 = _run_t12(
            [sgn * v for v in (-5, -5, -5, 320, -300)],
            [sgn * v for v in (150, 150, 150, -770, 300)],
            [104, 104, 104, 100, 100],
            [False, False, False, False, True],
            cap=0.0901,
            lot_sh=10,
        )
        assert net_3 == 0
        assert gross_3 == 78_000

    # Overflow guard: `15` identical odd-lot reversals (`rem_prod >= 2^13 > 1,024`) stay `O(N)`
    # cleanly without OOM or illegal fills while preserving `0`-femto conservation!
    q_ov = [-5] * 15 + [375, -300]
    dq_ov = [30] * 15 + [-800, 300]
    px_ov = [105] * 15 + [100, 100]
    h_ov = [False] * 16 + [True]
    _, net_ov, gross_ov = _run_t12(q_ov, dq_ov, px_ov, h_ov, cap=0.0901, lot_sh=10)
    assert gross_ov <= 90_100
    assert abs(net_ov) <= 30_000


def test_team6_turn13_part_a_final_go_closure() -> None:
    """Close sole Astra Team #6 Turn-13 Part-A blocker (`A-T13-P1-01`: nearest bounded residual)."""
    f, p, m = W4.FEMTO_SCALE, W4.PRICE_TICK_SCALE, W4.QTY_MICRO_SCALE

    def _run_t13(
        q_sh: list[int],
        dq_sh: list[int],
        op_usd: list[int],
        halt: list[bool],
        *,
        cap: float,
        lot_sh: int = 10,
        cash_usd: int = 1_000_000,
        cl_usd: list[int] | None = None,
        family: W4.FamilyName = "F1",
    ) -> tuple[list[int], int, int, int]:
        n = len(q_sh)
        sp = W4.Wave4ActionSpecV15(
            family,
            portfolio_mode="dollar_neutral",
            gross_leverage_cap=cap,
            lot_size_micro=lot_sh * m,
        )
        q0 = np.asarray(q_sh, dtype=np.int64) * m
        op = np.asarray(op_usd, dtype=np.int64) * p
        cl = op if cl_usd is None else np.asarray(cl_usd, dtype=np.int64) * p
        st = W4.SimBranchState(cash_usd * f, q0, [0] * n, [0] * n, cash_usd * f)
        ev = W4.ExecutionViewV15(17101, op, cl, halt, [50_000 * m] * n)
        ns, nav_c, res, _ = W4.step_exact_ow2_branch_0femto(
            st,
            np.asarray(dq_sh, dtype=np.int64) * m,
            ev,
            edge_half_spread_rel=[0.0] * n,
            sigma_q32=[0] * n,
            spec=sp,
            fee_ppb=0,
        )
        assert res == 0
        fill_sh = ((ns.qty_micro - q0) // m).tolist()
        net_usd = sum(int(ns.qty_micro[i] // m) * op_usd[i] for i in range(n))
        gross_usd = sum(abs(int(ns.qty_micro[i] // m)) * op_usd[i] for i in range(n))
        return fill_sh, net_usd, gross_usd, nav_c

    # A-T13-P1-01 principal repro: `q=[0,100,-100], dq=[500,-600,100], open=[104,101,100],
    # halt=[F,F,T], cap=0.1001, lot=10` (`$0` unattainable since `104u - 101v = 1000 => u=64 > 50`).
    # ALL `12/12` perms x signs achieve global min `-$10` (`[300,-310,0]`, `$62,410` gross)
    # and identical closing NAV (`$1,000,400` when asset 0 closes at `$105`), plus `cap=0.15`!
    for cap_v in (0.1001, 0.15):
        for sgn in (1, -1):
            qs = [sgn * v for v in (0, 100, -100)]
            dqs = [sgn * v for v in (500, -600, 100)]
            exps = [sgn * v for v in (300, -310, 0)]
            for perm in itertools.permutations(range(3)):
                fill_p, net_p, gross_p, nav_p = _run_t13(
                    [qs[j] for j in perm],
                    [dqs[j] for j in perm],
                    [[104, 101, 100][j] for j in perm],
                    [[False, False, True][j] for j in perm],
                    cap=cap_v,
                    lot_sh=10,
                    cl_usd=[[105, 101, 100][j] for j in perm],
                )
                assert fill_p == [exps[j] for j in perm]
                assert net_p == sgn * -10
                assert gross_p == 62_410
                assert nav_p == (1_000_000 + sgn * 400) * f

    # Verify all 5 standalone families (`F1..F5`) match the exact global minimum!
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        fill_f, net_f, gross_f, _ = _run_t13(
            [0, 100, -100],
            [500, -600, 100],
            [104, 101, 100],
            [False, False, True],
            cap=0.1001,
            lot_sh=10,
            family=fam,
        )
        assert fill_f == [300, -310, 0]
        assert net_f == -10
        assert gross_f == 62_410

    # Smaller 924-combination 3-group repro (`q=[0,0,50,-50], dq=[200,10,-260,50],
    # open=[106,100,99,100], halt=[F,F,F,T], cap=0.0421, lot=10`) -> `[150,0,-160,0]`,
    # `+$10` net, `$31,790` gross across ALL `48/48` perms x signs!
    for sgn in (1, -1):
        qs2 = [sgn * v for v in (0, 0, 50, -50)]
        dqs2 = [sgn * v for v in (200, 10, -260, 50)]
        exps2 = [sgn * v for v in (150, 0, -160, 0)]
        for perm in itertools.permutations(range(4)):
            fill_2, net_2, gross_2, _ = _run_t13(
                [qs2[j] for j in perm],
                [dqs2[j] for j in perm],
                [[106, 100, 99, 100][j] for j in perm],
                [[False, False, False, True][j] for j in perm],
                cap=0.0421,
                lot_sh=10,
            )
            assert fill_2 == [exps2[j] for j in perm]
            assert net_2 == sgn * 10
            assert gross_2 == 31_790

    # Production-scale `N = 15,000` balanced-carried residual parity:
    # BOTH buy-first and reversal-first achieve exact `-$100` net and identical gross!
    n_bal = 14_996
    bal_q = [10 * m if (i % 2 == 0) else -10 * m for i in range(n_bal)] + [0]
    bal_dq = [0] * (n_bal + 1)
    bal_px = [100 * p] * (n_bal + 1)
    bal_h = [False] * (n_bal + 1)
    adv_15 = np.full(15_000, 1_000_000 * m, dtype=np.int64)
    sp_15 = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=0.40, lot_size_micro=100 * m
    )
    cash_15 = 40_000_000 * f
    res_15: list[tuple[int, int]] = []
    for order in (
        (
            [0, 1_000 * m, -1_000 * m] + bal_q,
            [5_000 * m, -6_000 * m, 1_000 * m] + bal_dq,
            [104 * p, 101 * p, 100 * p] + bal_px,
            [False, False, True] + bal_h,
        ),
        (
            bal_q + [1_000 * m, 0, -1_000 * m],
            bal_dq + [-6_000 * m, 5_000 * m, 1_000 * m],
            bal_px + [101 * p, 104 * p, 100 * p],
            bal_h + [False, False, True],
        ),
    ):
        q_v = np.asarray(order[0], dtype=np.int64)
        dq_v = np.asarray(order[1], dtype=np.int64)
        px_v = np.asarray(order[2], dtype=np.int64)
        h_v = np.asarray(order[3], dtype=bool)
        st_15 = W4.SimBranchState(
            cash_15,
            q_v,
            np.zeros(15_000, dtype=np.int64),
            np.zeros(15_000, dtype=np.int64),
            cash_15,
        )
        ns_15, _, r_15, _ = W4.step_exact_ow2_branch_0femto(
            st_15,
            dq_v,
            W4.ExecutionViewV15(17101, px_v, px_v, h_v, adv_15),
            edge_half_spread_rel=np.zeros(15_000, dtype=np.float64),
            sigma_q32=np.zeros(15_000, dtype=np.int64),
            spec=sp_15,
            fee_ppb=0,
        )
        assert r_15 == 0
        net_15 = sum(int(ns_15.qty_micro[k]) * int(px_v[k]) for k in range(15_000))
        gross_15 = sum(abs(int(ns_15.qty_micro[k])) * int(px_v[k]) for k in range(15_000))
        res_15.append((net_15, gross_15))
    assert res_15[0] == (-100 * f, 15_620_100 * f)
    assert res_15[1] == (-100 * f, 15_620_100 * f)


def test_team6_turn14_part_a_final_go_closure() -> None:
    """Close sole Astra Team #6 Turn-14 Part-A blocker (`A-T14-P1-01`) + `[A-T14-NEON-P2-01]`."""
    f, p, m = W4.FEMTO_SCALE, W4.PRICE_TICK_SCALE, W4.QTY_MICRO_SCALE

    def _run_t14(
        q_sh: list[int],
        dq_sh: list[int],
        op_usd: list[int],
        halt: list[bool],
        *,
        cap: float,
        lot_sh: int = 10,
        cash_usd: int = 1_000_000,
        cl_usd: list[int] | None = None,
        family: W4.FamilyName = "F1",
    ) -> tuple[list[int], int, int, int]:
        n = len(q_sh)
        sp = W4.Wave4ActionSpecV15(
            family,
            portfolio_mode="dollar_neutral",
            gross_leverage_cap=cap,
            lot_size_micro=lot_sh * m,
        )
        q0 = np.asarray(q_sh, dtype=np.int64) * m
        op = np.asarray(op_usd, dtype=np.int64) * p
        cl = op if cl_usd is None else np.asarray(cl_usd, dtype=np.int64) * p
        st = W4.SimBranchState(cash_usd * f, q0, [0] * n, [0] * n, cash_usd * f)
        ev = W4.ExecutionViewV15(17101, op, cl, halt, [50_000 * m] * n)
        ns, nav_c, res, _ = W4.step_exact_ow2_branch_0femto(
            st,
            np.asarray(dq_sh, dtype=np.int64) * m,
            ev,
            edge_half_spread_rel=[0.0] * n,
            sigma_q32=[0] * n,
            spec=sp,
            fee_ppb=0,
        )
        assert res == 0
        fill_sh = ((ns.qty_micro - q0) // m).tolist()
        net_usd = sum(int(ns.qty_micro[i] // m) * op_usd[i] for i in range(n))
        gross_usd = sum(abs(int(ns.qty_micro[i] // m)) * op_usd[i] for i in range(n))
        return fill_sh, net_usd, gross_usd, nav_c

    # A-T14-P1-01 principal repro (`not gross_was_trimmed`, 2-sided Step-1 trim):
    # `q=[0,0,10,-10], dq=[130,100,-240,0], op=[104,106,100,100], cl=[105,106,100,100], cap=0.0485`
    # ALL `240/240` (5 families x 2 signs x 24 perms) converge to exact `[100,100,-210,0]`,
    # `$0` net, `$42,000` minimum gross, and `$1,000,100` closing NAV parity!
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        for sgn in (1, -1):
            qs = [sgn * v for v in (0, 0, 10, -10)]
            dqs = [sgn * v for v in (130, 100, -240, 0)]
            exps = [sgn * v for v in (100, 100, -210, 0)]
            for perm in itertools.permutations(range(4)):
                fill_p, net_p, gross_p, nav_p = _run_t14(
                    [qs[j] for j in perm],
                    [dqs[j] for j in perm],
                    [[104, 106, 100, 100][j] for j in perm],
                    [False] * 4,
                    cap=0.0485,
                    lot_sh=10,
                    cl_usd=[[105, 106, 100, 100][j] for j in perm],
                    family=fam,
                )
                assert fill_p == [exps[j] for j in perm]
                assert net_p == 0
                assert gross_p == 42_000
                assert nav_p == (1_000_000 + sgn * 100) * f

    # 1-lot two-sided Step-1 trim path (`j_opp = opp_seen.get(s_a - target)`):
    # `q=[0,0,10,-10], dq=[10,200,-210,0], op=[104,100,100,100], cap=0.05` -> grouped recovery
    # beats the `$40,000` two-sided trim with exact `$2,000` minimum gross (`[0,10,-10,0]`)!
    for perm in ((0, 1, 2, 3), (1, 0, 2, 3), (2, 1, 0, 3)):
        fill_1l, net_1l, gross_1l, _ = _run_t14(
            [[0, 0, 10, -10][j] for j in perm],
            [[10, 200, -210, 0][j] for j in perm],
            [[104, 100, 100, 100][j] for j in perm],
            [False] * 4,
            cap=0.05,
            lot_sh=10,
        )
        assert fill_1l == [[0, 10, -10, 0][j] for j in perm]
        assert net_1l == 0
        assert gross_1l == 2_000

    # Production-scale `N = 15,000` under-cap two-sided parity: BOTH original and swapped orderings
    # converge to identical `$0` net and exact `$15,038,000` minimum gross!
    n_bal = 14_996
    bal_q = [10 * m if (i % 2 == 0) else -10 * m for i in range(n_bal)]
    bal_dq = [0] * n_bal
    bal_px = [100 * p] * n_bal
    bal_h = [False] * n_bal
    adv_15 = np.full(15_000, 1_000_000 * m, dtype=np.int64)
    sp_15 = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=0.50, lot_size_micro=10 * m
    )
    cash_15 = 40_000_000 * f
    res_15: list[tuple[int, int]] = []
    for order in (
        (
            [0, 0, 10 * m, -10 * m] + bal_q,
            [130 * m, 100 * m, -240 * m, 0] + bal_dq,
            [104 * p, 106 * p, 100 * p, 100 * p] + bal_px,
        ),
        (
            [0, 0, 10 * m, -10 * m] + bal_q,
            [100 * m, 130 * m, -240 * m, 0] + bal_dq,
            [106 * p, 104 * p, 100 * p, 100 * p] + bal_px,
        ),
    ):
        q_v = np.asarray(order[0], dtype=np.int64)
        dq_v = np.asarray(order[1], dtype=np.int64)
        px_v = np.asarray(order[2], dtype=np.int64)
        st_15 = W4.SimBranchState(
            cash_15,
            q_v,
            np.zeros(15_000, dtype=np.int64),
            np.zeros(15_000, dtype=np.int64),
            cash_15,
        )
        ns_15, _, r_15, _ = W4.step_exact_ow2_branch_0femto(
            st_15,
            dq_v,
            W4.ExecutionViewV15(17101, px_v, px_v, [False] * 4 + bal_h, adv_15),
            edge_half_spread_rel=np.zeros(15_000, dtype=np.float64),
            sigma_q32=np.zeros(15_000, dtype=np.int64),
            spec=sp_15,
            fee_ppb=0,
        )
        assert r_15 == 0
        net_15 = sum(int(ns_15.qty_micro[k]) * int(px_v[k]) for k in range(15_000))
        gross_15 = sum(abs(int(ns_15.qty_micro[k])) * int(px_v[k]) for k in range(15_000))
        res_15.append((net_15, gross_15))
    assert res_15[0] == (0, 15_038_000 * f)
    assert res_15[1] == (0, 15_038_000 * f)

    # `[A-T14-NEON-P2-01]` over-`1,024` same-direction 2-group Diophantine regression (`2001x2001`
    # grid exceeds `rem1_prod <= 1,024`, strictly requiring same-dir 2-group Diophantine!):
    # `416 * 103 + 1,936 * 107 = 250,000` -> `$0` net & `$500,000` gross (`lot=1`)!
    fill_sd, net_sd, gross_sd, _ = _run_t14(
        [0, 0, -2_500],
        [2_000, 2_000, 0],
        [103, 107, 100],
        [False, False, True],
        cap=0.06,
        lot_sh=1,
        cash_usd=10_000_000,
    )
    assert fill_sd == [416, 1_936, 0]
    assert net_sd == 0
    assert gross_sd == 500_000


def test_team6_turn15_16_part_a_final_go_closure() -> None:
    """Close ALL Turn-15 Part-A blockers (`A-T15-P1-01`, `[A-T15-CARBON-P1-01]`, `A-T15-P1-02`)."""
    f, p, m = W4.FEMTO_SCALE, W4.PRICE_TICK_SCALE, W4.QTY_MICRO_SCALE

    def _run_t16(
        q_sh: list[int],
        dq_sh: list[int],
        op_usd: list[int],
        halt: list[bool],
        *,
        cap: float,
        lot_sh: int = 10,
        cash_usd: int = 1_000_000,
        cl_usd: list[int] | None = None,
        family: W4.FamilyName = "F1",
    ) -> tuple[list[int], int, int, int]:
        n = len(q_sh)
        sp = W4.Wave4ActionSpecV15(
            family,
            portfolio_mode="dollar_neutral",
            gross_leverage_cap=cap,
            lot_size_micro=lot_sh * m,
        )
        q0 = np.asarray(q_sh, dtype=np.int64) * m
        op = np.asarray(op_usd, dtype=np.int64) * p
        cl = op if cl_usd is None else np.asarray(cl_usd, dtype=np.int64) * p
        st = W4.SimBranchState(cash_usd * f, q0, [0] * n, [0] * n, cash_usd * f)
        ev = W4.ExecutionViewV15(17101, op, cl, halt, [50_000 * m] * n)
        ns, nav_c, res, _ = W4.step_exact_ow2_branch_0femto(
            st,
            np.asarray(dq_sh, dtype=np.int64) * m,
            ev,
            edge_half_spread_rel=[0.0] * n,
            sigma_q32=[0] * n,
            spec=sp,
            fee_ppb=0,
        )
        assert res == 0
        fill_sh = ((ns.qty_micro - q0) // m).tolist()
        net_usd = sum(int(ns.qty_micro[i] // m) * op_usd[i] for i in range(n))
        gross_usd = sum(abs(int(ns.qty_micro[i] // m)) * op_usd[i] for i in range(n))
        return fill_sh, net_usd, gross_usd, nav_c

    # 1. `A-T15-P1-01` (`#1398`): Competing aggregated 1-sided vs opposing complement ->
    # ALL `240/240` (`5` families x `2` signs x `24` perms) retain exact `[0,0,60,-70]`,
    # `$0` net, `$12,600` gross, `$1,000,060` closing NAV!
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        for sgn in (1, -1):
            qs = [0, 0, 0, 0]
            dqs = [sgn * v for v in (10, 20, 60, -70)]
            exps = [sgn * v for v in (0, 0, 60, -70)]
            for perm in itertools.permutations(range(4)):
                fill_p, net_p, gross_p, nav_p = _run_t16(
                    [qs[j] for j in perm],
                    [dqs[j] for j in perm],
                    [[5, 5, 105, 90][j] for j in perm],
                    [False] * 4,
                    cap=0.05,
                    lot_sh=10,
                    cl_usd=[[5, 5, 106, 90][j] for j in perm],
                    family=fam,
                )
                assert fill_p == [exps[j] for j in perm]
                assert net_p == 0
                assert gross_p == 12_600
                assert nav_p == (1_000_000 + sgn * 60) * f

    # `> 16`-lot aggregated 1-sided (`len(step_keys)==1`, `too_many=True` skips MITM) vs
    # opposing -> uniquely pins Pass 2 `step_cap.items()` against mutation (`$0` net, `$200` gross)!
    for perm in itertools.permutations(range(3)):
        _, net_p2, gross_p2, _ = _run_t16(
            [0, 0, 0],
            [[110, 110, -10][j] for j in perm],
            [[5, 5, 10][j] for j in perm],
            [False] * 3,
            cap=0.05,
            lot_sh=10,
        )
        assert net_p2 == 0
        assert gross_p2 == 200

    # `> 16`-lot 2-price 1-sided Diophantine (`too_many=True` skips MITM) vs opposing ->
    # uniquely pins Pass 3 1-sided Diophantine (`$0` net, `$1,000` gross across all perms)!
    for perm in itertools.permutations(range(3)):
        _, net_p3, gross_p3, _ = _run_t16(
            [0, 0, 0],
            [[150, 150, -10][j] for j in perm],
            [[3, 7, 50][j] for j in perm],
            [False] * 3,
            cap=0.05,
            lot_sh=10,
        )
        assert net_p3 == 0
        assert gross_p3 == 1_000

    # Greedy Loop-1 (`s_i <= |r|`) + exact single odd-lot closure -> `greedy_modified=True`
    # routes to grouped minimum-gross (`$0` net, `$1,000` gross instead of `$9,000`!)!
    for perm in ((0, 1, 2, 3), (2, 1, 0, 3)):
        fill_gl1, net_gl1, gross_gl1, _ = _run_t16(
            [[0, 0, -8, 10][j] for j in perm],
            [[100, -90, 10, 0][j] for j in perm],
            [50, 50, 50, 50],
            [[False, False, False, True][j] for j in perm],
            cap=0.05,
            lot_sh=10,
        )
        assert fill_gl1 == [[0, -10, 8, 0][j] for j in perm]
        assert net_gl1 == 0
        assert gross_gl1 == 1_000

    # Single aggregated opposing regular group (`best_agg_1`) under `gross_was_trimmed=True`
    # with `len(all_groups)==1` and `7^4 = 2,401 > 1,024` -> `$0` net, `$20,000` gross!
    _, net_ag1, gross_ag1, _ = _run_t16(
        [0, 0, 0, 0, -100],
        [60, 60, 60, 60, 0],
        [100, 100, 100, 100, 100],
        [False, False, False, False, True],
        cap=0.0205,
        lot_sh=10,
    )
    assert net_ag1 == 0
    assert gross_ag1 == 20_000

    # Direct Step-1 (`dq_pre_gross_py=None`) 2-price opposing Diophantine (`3*1000 - 2*1400 = 200`)
    # with nonzero halted base (`r_base=-1000`, `r_cur=+200`) -> `[10, 0, 0]` (`$0` net)!
    d_opp2 = W4._repair_exec_dn_openings_py(
        [40 * m, -20 * m, 0],
        q_live_py=[0, 0, -20 * m],
        px_py=[100 * p, 140 * p, 50 * p],
        frz_py=[False, False, True],
        lot=10 * m,
    )
    assert d_opp2 == [10 * m, 0, 0]

    # 2. `[A-T15-CARBON-P1-01]` (`#1387`): Zero-halt GP-feasible 5-asset under-cap repro ->
    # ALL `240/240` (`2` signs x `120` perms) + all `5` families converge to exact `$0` net,
    # `$4,800` gross, and `$1,000,010` closing NAV!
    for sgn in (1, -1):
        qs_c = [sgn * v for v in (0, 0, 0, -10, 10)]
        dqs_c = [sgn * v for v in (20, 20, 10, -10, -10)]
        for perm in itertools.permutations(range(5)):
            _, net_c, gross_c, nav_c = _run_t16(
                [qs_c[j] for j in perm],
                [dqs_c[j] for j in perm],
                [[30, 30, 210, 120, 120][j] for j in perm],
                [False] * 5,
                cap=0.05,
                lot_sh=10,
                cl_usd=[[31, 31, 210, 120, 120][j] for j in perm],
            )
            assert net_c == 0
            assert gross_c == 4_800
            assert nav_c == (1_000_000 + sgn * 10) * f
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        for perm in ((0, 1, 2, 3, 4), (2, 0, 1, 3, 4)):
            _, net_cf, gross_cf, nav_cf = _run_t16(
                [[0, 0, 0, -10, 10][j] for j in perm],
                [[20, 20, 10, -10, -10][j] for j in perm],
                [[30, 30, 210, 120, 120][j] for j in perm],
                [False] * 5,
                cap=0.05,
                lot_sh=10,
                cl_usd=[[31, 31, 210, 120, 120][j] for j in perm],
                family=fam,
            )
            assert net_cf == 0
            assert gross_cf == 4_800
            assert nav_cf == 1_000_010 * f

    # 3-price 1-sided MITM (`70 + 110 + 130 == 310`) takes strict priority over opposing
    # 1-lot (`600 - 290 == 310`) across all permutations (`$0` net, `$1,200` gross)!
    for perm in ((0, 1, 2, 3, 4, 5), (3, 4, 0, 1, 2, 5), (4, 3, 2, 1, 0, 5)):
        fill_m, net_m, gross_m, _ = _run_t16(
            [[0, 0, 0, 0, 0, -10][j] for j in perm],
            [[10, 10, 10, 10, -10, 0][j] for j in perm],
            [[7, 11, 13, 60, 29, 31][j] for j in perm],
            [[False, False, False, False, False, True][j] for j in perm],
            cap=0.05,
            lot_sh=10,
        )
        assert fill_m == [[0, 0, 0, 10, -10, 0][j] for j in perm]
        assert net_m == 0
        assert gross_m == 1_200

    # 3. `A-T15-P1-02` (`#1398`) 5-asset greedy+odd-lot principal repro ->
    # ALL `1,200/1,200` (`5` families x `2` signs x `120` perms) converge to exact `$0` net,
    # `$19,200` minimum gross, and `$1,000,110` closing NAV!
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        for sgn in (1, -1):
            qs_5 = [sgn * v for v in (0, 0, 95, 7, -102)]
            dqs_5 = [sgn * v for v in (210, -100, -100, -10, 0)]
            for perm in itertools.permutations(range(5)):
                _, net_5, gross_5, nav_5 = _run_t16(
                    [qs_5[j] for j in perm],
                    [dqs_5[j] for j in perm],
                    [[96, 96, 90, 106, 91][j] for j in perm],
                    [False] * 5,
                    cap=0.05,
                    lot_sh=10,
                    cl_usd=[[97, 96, 90, 106, 91][j] for j in perm],
                    family=fam,
                )
                assert net_5 == 0
                assert gross_5 == 19_200
                assert nav_5 == (1_000_000 + sgn * 110) * f

    # 4. `A-T15-P1-02` (`#1398`) 6-asset exact-before-partial odd-lot repro ->
    # ALL `1,440/1,440` (`2` signs x `720` perms) + all `5` families converge to exact
    # `[5, 10, -20, 0, 100, -100]`, `$0` net, `$16,600` gross!
    for sgn in (1, -1):
        qs_6 = [sgn * v for v in (-5, -7, 20, -8, 0, 0)]
        dqs_6 = [sgn * v for v in (10, 10, -20, 0, 100, -100)]
        exps_6 = [sgn * v for v in (5, 10, -20, 0, 100, -100)]
        for perm in itertools.permutations(range(6)):
            fill_6, net_6, gross_6, _ = _run_t16(
                [qs_6[j] for j in perm],
                [dqs_6[j] for j in perm],
                [[79, 100, 100, 100, 80, 75][j] for j in perm],
                [False] * 6,
                cap=0.05,
                lot_sh=10,
            )
            assert fill_6 == [exps_6[j] for j in perm]
            assert net_6 == 0
            assert gross_6 == 16_600
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        fill_6f, net_6f, gross_6f, _ = _run_t16(
            [-7, -5, 20, -8, 0, 0],
            [10, 10, -20, 0, 100, -100],
            [100, 79, 100, 100, 80, 75],
            [False] * 6,
            cap=0.05,
            lot_sh=10,
            family=fam,
        )
        assert fill_6f == [10, 5, -20, 0, 100, -100]
        assert net_6f == 0
        assert gross_6f == 16_600

    # 5. Production-scale `N = 15,000` Turn-15/16 odd-lot greedy parity: BOTH original and
    # swapped odd-holding orders converge to exact `$0` net & identical minimum gross (`< 0.5s`)!
    n_bal = 14_995
    bal_q = [10 * m if (i % 2 == 0) else -10 * m for i in range(n_bal - 1)] + [0]
    bal_dq = [0] * n_bal
    bal_px = [100 * p] * n_bal
    bal_h = [False] * n_bal
    adv_15 = np.full(15_000, 1_000_000 * m, dtype=np.int64)
    sp_15 = W4.Wave4ActionSpecV15(
        "F1", portfolio_mode="dollar_neutral", gross_leverage_cap=0.50, lot_size_micro=10 * m
    )
    cash_15 = 40_000_000 * f
    res_15: list[tuple[int, int]] = []
    for order in (
        (
            [0, 0, 95 * m, 7 * m, -102 * m] + bal_q,
            [210 * m, -100 * m, -100 * m, -10 * m, 0] + bal_dq,
            [96 * p, 96 * p, 90 * p, 106 * p, 91 * p] + bal_px,
        ),
        (
            [0, 0, 7 * m, 95 * m, -102 * m] + bal_q,
            [210 * m, -100 * m, -10 * m, -100 * m, 0] + bal_dq,
            [96 * p, 96 * p, 106 * p, 90 * p, 91 * p] + bal_px,
        ),
    ):
        q_v = np.asarray(order[0], dtype=np.int64)
        dq_v = np.asarray(order[1], dtype=np.int64)
        px_v = np.asarray(order[2], dtype=np.int64)
        st_15 = W4.SimBranchState(
            cash_15,
            q_v,
            np.zeros(15_000, dtype=np.int64),
            np.zeros(15_000, dtype=np.int64),
            cash_15,
        )
        ns_15, _, r_15, _ = W4.step_exact_ow2_branch_0femto(
            st_15,
            dq_v,
            W4.ExecutionViewV15(17101, px_v, px_v, [False] * 5 + bal_h, adv_15),
            edge_half_spread_rel=np.zeros(15_000, dtype=np.float64),
            sigma_q32=np.zeros(15_000, dtype=np.int64),
            spec=sp_15,
            fee_ppb=0,
        )
        assert r_15 == 0
        net_15 = sum(int(ns_15.qty_micro[k]) * int(px_v[k]) for k in range(15_000))
        gross_15 = sum(abs(int(ns_15.qty_micro[k])) * int(px_v[k]) for k in range(15_000))
        res_15.append((net_15, gross_15))
    assert res_15[0] == (0, 15_013_200 * f)
    assert res_15[1] == (0, 15_013_200 * f)

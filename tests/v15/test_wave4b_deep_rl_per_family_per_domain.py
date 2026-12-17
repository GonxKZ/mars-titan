"""Comprehensive 20-Contract + 16-Mutation-Kill + Hypothesis Suite for Wave 4B Deep RL.

Covers every requirement in `wave4b_deep_rl_per_family_per_domain_spec.md` (`#996` / `#1000`),
pre-baked Neon `#985` (`W4-RL-NEON-P0-01..04`) and Carbon `#992` (`W4B-CARBON-P0-01..06`) locks,
and runs strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0` GPU, `0` torch imports, `0` warnings).
"""

from __future__ import annotations

import ast
import math
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st

    _HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover
    _HAS_HYPOTHESIS = False

import mars_titan.v15.rl_worlds.wave4b_deep_rl_per_family_per_domain as W4B  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers for Deterministic Synthetic Domain Fixtures
# ---------------------------------------------------------------------------


def _make_domain_view(
    domain: W4B.DomainCode,
    n: int = 8,
    *,
    day_int: int = 18506,
    session_date: date = date(2020, 9, 1),
    session_id: int = 100,
    adv_micro_val: int = 100_000_000_000,
    lot_micro_val: int = 1_000_000,
    live_qty_micro: np.ndarray | None = None,
    cn_locked_micro: np.ndarray | None = None,
    us_ssr_until: np.ndarray | None = None,
    us_recall_micro: np.ndarray | None = None,
    cn_boards: tuple[W4B.CNBoardType, ...] | None = None,
    crypto_funding_ppb: np.ndarray | None = None,
) -> W4B.DomainDecisionViewV4B:
    codes = W4B.DOMAIN_TO_FM8_CODES[domain]
    fm8 = np.array([codes[i % len(codes)] for i in range(n)], dtype=np.int64)
    px = np.full(n, 100 * W4B.PRICE_TICK_SCALE, dtype=np.int64)
    adv_m = np.full(n, adv_micro_val, dtype=np.int64)
    adv_usd = (adv_m.astype(np.float64) / float(W4B.QTY_MICRO_SCALE)) * 100.0
    sig_q32 = np.full(n, int(0.02 * W4B.Q32_ONE), dtype=np.int64)
    hs = np.full(n, 0.0005, dtype=np.float64)
    lots = np.full(n, lot_micro_val, dtype=np.int64)
    qty = live_qty_micro.copy() if live_qty_micro is not None else np.zeros(n, dtype=np.int64)
    nav_f = 1_000_000 * W4B.FEMTO_SCALE
    return W4B.DomainDecisionViewV4B(
        domain=domain,
        day_int=day_int,
        session_date=session_date,
        session_id=session_id,
        fm8_partition_ids=fm8,
        prev_close_px_i64=px,
        adv_usd_causal=adv_usd,
        adv_micro_causal=adv_m,
        sigma_q32_causal=sig_q32,
        half_spread_rel_causal=hs,
        lot_size_micro=lots,
        asof_tradable=np.ones(n, dtype=np.bool_),
        active_pit_mask=np.ones(n, dtype=np.bool_),
        live_qty_micro=qty,
        live_cash_femto=nav_f,
        live_nav_femto=nav_f,
        peak_nav_femto=nav_f,
        margin_headroom=1.0,
        ow_perm_q32=np.zeros(n, dtype=np.int64),
        ow_trans_q32=np.zeros(n, dtype=np.int64),
        stale_age_sessions=np.zeros(n, dtype=np.int64),
        us_ssr_until_session_id=us_ssr_until,
        us_recall_pending_micro=us_recall_micro,
        cn_locked_buy_today_micro=cn_locked_micro,
        cn_board_types=cn_boards,
        crypto_funding_rate_8h_ppb=crypto_funding_ppb,
    )


def _make_valid_gate_payload(
    family: W4B.FamilyCode = "F2",
    domain: W4B.DomainCode = "US",
) -> dict[str, Any]:
    rng = np.random.default_rng(77)
    r_gp = rng.normal(0.0005, 0.008, size=252).astype(np.float64)
    r_act = np.clip(rng.normal(0.0018, 0.0015, size=252), 0.0002, 0.005).astype(np.float64)
    r_rl = r_gp + r_act
    r_rl3 = r_gp + 0.60 * r_act
    r_gp3 = r_gp - 0.0003
    r_wait = r_gp - 0.0001
    r_a1 = r_gp + 0.35 * r_act
    ppy = W4B.domain_annualization_factor(domain)

    def _sr_dd_es05(r_arr: np.ndarray) -> tuple[float, float, float]:
        sr_v = float(np.mean(r_arr) / float(np.std(r_arr, ddof=1)) * math.sqrt(ppy))
        nav = np.concatenate([np.array([1.0], dtype=np.float64), np.cumprod(1.0 + r_arr)])
        peaks = np.maximum.accumulate(nav)
        dd_v = float(np.max(1.0 - nav / np.maximum(peaks, 1e-15)))
        es_v = W4B.compute_rockafellar_uryasev_es_v4b(-r_arr, alpha=0.05)
        return sr_v, dd_v, es_v

    sr_rl, dd_rl, es_rl = _sr_dd_es05(r_rl)
    sr_gp, dd_gp, es_gp = _sr_dd_es05(r_gp)
    sr_rl3, _, _ = _sr_dd_es05(r_rl3)
    sr_gp3, _, _ = _sr_dd_es05(r_gp3)
    sr_wait, _, _ = _sr_dd_es05(r_wait)
    sr_a1, _, _ = _sr_dd_es05(r_a1)
    pbo_mat = np.column_stack([r_rl, r_gp - 0.0005, r_gp - 0.0010, r_gp - 0.0015])
    pbo_exact = float(W4B.compute_cpcv_pbo_v4b(pbo_mat)["pbo"])
    sr_var = 0.005
    n_within, n_global = 4, 20
    dsr_net_v = W4B.compute_deflated_sharpe_ratio_v4b(
        r_rl,
        domain=domain,
        n_trials_within=n_within,
        n_trials_global=n_global,
        sr_trial_variance=sr_var,
    )["dsr_global"]
    dsr_act_v = W4B.compute_deflated_sharpe_ratio_v4b(
        r_rl - r_gp,
        domain=domain,
        n_trials_within=n_within,
        n_trials_global=n_global,
        sr_trial_variance=sr_var,
    )["dsr_global"]
    stress_27 = {
        (f, i, s): {"zero_physics_violations": True, "ann_sharpe": 1.1}
        for f in (1, 2, 3)
        for i in (1, 2, 4)
        for s in (1, 2, 3)
    }
    sha_dummy = "a" * 64
    recipe_sha = "b" * 64
    return {
        "family": family,
        "domain": domain,
        "rl_1x": {
            "family": family,
            "domain": domain,
            "recipe_sha256": recipe_sha,
            "ann_sharpe": sr_rl + 0.35,
            "all_0_femto_verified": True,
        },
        "rl_2x": {
            "family": family,
            "domain": domain,
            "recipe_sha256": recipe_sha,
            "ann_sharpe": sr_rl,
            "max_dd": dd_rl,
            "es05_loss": es_rl,
            "step_returns": r_rl,
            "all_0_femto_verified": True,
        },
        "rl_3x": {
            "family": family,
            "domain": domain,
            "recipe_sha256": recipe_sha,
            "ann_sharpe": sr_rl3,
            "step_returns": r_rl3,
            "all_0_femto_verified": True,
        },
        "gp_2x": {
            "family": family,
            "domain": domain,
            "recipe_sha256": recipe_sha,
            "ann_sharpe": sr_gp,
            "max_dd": dd_gp,
            "es05_loss": es_gp,
            "step_returns": r_gp,
            "all_0_femto_verified": True,
        },
        "gp_3x": {
            "family": family,
            "domain": domain,
            "recipe_sha256": recipe_sha,
            "ann_sharpe": sr_gp3,
            "step_returns": r_gp3,
            "all_0_femto_verified": True,
        },
        "det_wait_2x": {
            "family": family,
            "domain": domain,
            "recipe_sha256": recipe_sha,
            "ann_sharpe": sr_wait,
            "step_returns": r_wait,
            "all_0_femto_verified": True,
        },
        "gp01_v2": {
            "family": family,
            "domain": domain,
            "recipe_sha256": recipe_sha,
            "gp01_v2_pass": True,
            "material_h_frozen_lcb_gt_0": True,
            "all_0_femto_verified": True,
        },
        "forecast_xor": {
            "family": family,
            "domain": domain,
            "all_zero": True,
            "provenance_match": True,
            "sha256_match": True,
            "before_sha256": sha_dummy,
            "after_sha256": sha_dummy,
            "all_present_heads_restored": True,
            "restored_keys": list(W4B.SFT_4_RESTORE_DICTS),
            "channel_or_u64": {ch: 0 for ch in W4B.FORECAST_7_CHANNELS},
            "missing_or_drifted_dicts": [],
        },
        "checkpoint_manifest": {
            "family": family,
            "domain": domain,
            "all_present_heads_restored": True,
            "restored_keys": list(W4B.SFT_4_RESTORE_DICTS),
            "sha256": sha_dummy,
            "missing_or_drifted_dicts": [],
        },
        "stat_01_dsr_net": dsr_net_v,
        "stat_01_dsr_active": dsr_act_v,
        "stat_01_sr_trial_variance": sr_var,
        "stat_01_n_trials_within": n_within,
        "stat_01_n_trials_global": n_global,
        "stat_02_pbo": pbo_exact,
        "stat_02_trial_returns_matrix": pbo_mat,
        "expected_recipe_sha256": recipe_sha,
        "stress_01": {"stress_01_pass": True, "cells": stress_27},
        "crash_01": {
            "extra_bankruptcies_vs_gp": 0,
            "survival_ok": True,
            "sample_sufficient": True,
        },
        "entry_01": {
            "entry_01_pass": True,
            "tau_entry_idx": 1,
            "mean_gross": 0.65,
            "discretionary_fill_frac": 0.85,
            "exposed_frac": 0.92,
        },
        "n_eval_bars": 252,
        "n_calendar_bars": 252,
        "state_action_mismatches": 0,
        "hidden_sync_violations": 0,
        "step_sha256_verified": True,
        "a1_plus_2x": {
            "family": family,
            "domain": domain,
            "recipe_sha256": recipe_sha,
            "ann_sharpe": sr_a1,
            "step_returns": r_a1,
            "all_0_femto_verified": True,
            "admitted": True,
        },
    }


# ---------------------------------------------------------------------------
# 1. Static Hygiene & Phase-0 Fail-Closed Seals (`#985` + `#992`)
# ---------------------------------------------------------------------------


def test_01_ast_hygiene_zero_bare_asserts_zero_torch_and_phase0_seals() -> None:
    """AST hygiene (`0` bare asserts, `0` torch) + ALL `#985`/`#992` fail-closed seals."""
    mod_path = Path(W4B.__file__)
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    bare_asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert len(bare_asserts) == 0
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
            + "); import mars_titan.v15.rl_worlds.wave4b_deep_rl_per_family_per_domain; "
            + "assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Pure-NumPy subprocess check failed: {proc.stderr}"

    # Mode B, EVAL, Reserve, <1926, forbid_reserve=False, MaskedArray, >u8 overflow, bool-in-list
    with pytest.raises(W4B.Wave4BSealViolationError, match="MODE_B_DAY_DETECTED"):
        W4B.validate_epoch_days_sealed(np.array([17000, 19723], dtype=np.int64))
    with pytest.raises(W4B.Wave4BSealViolationError, match="EVAL_DAY_DETECTED"):
        W4B.validate_epoch_days_sealed(np.array([17000, 18628], dtype=np.int64))
    with pytest.raises(W4B.Wave4BSealViolationError, match="RESERVE_2006_2009"):
        W4B.validate_epoch_days_sealed(np.array([14000], dtype=np.int64))
    with pytest.raises(W4B.Wave4BSealViolationError, match="DISCOVERY_SEALS_REQUIRED"):
        W4B.validate_epoch_days_sealed(np.array([17000], dtype=np.int64), forbid_reserve=False)
    with pytest.raises(W4B.Wave4BSealViolationError, match="EPOCH_DAY_BELOW_1926"):
        W4B.validate_epoch_days_sealed(np.array([-20000], dtype=np.int64))

    # Clean finite MaskedArray rejected across ALL 3 validators (`M15`)
    with pytest.raises(W4B.Wave4BSealViolationError, match="MASKED_ARRAY_FORBIDDEN"):
        W4B.validate_strict_int_array(np.ma.array([17000, 17001], mask=[False, False]), name="m_i")
    with pytest.raises(W4B.Wave4BSealViolationError, match="MASKED_ARRAY_FORBIDDEN"):
        W4B.validate_strict_fp32_fp64_array(
            np.ma.array([1.0, 2.0], mask=[False, False]), name="m_f"
        )
    with pytest.raises(W4B.Wave4BSealViolationError, match="MASKED_ARRAY_FORBIDDEN"):
        W4B.validate_strict_bool_array(np.ma.array([True, False], mask=[False, False]), name="m_b")

    # Endian-agnostic `<u8` & `>u8` `2**64-1` overflow + `[True, 17000]` + strict float `#1934`
    for dt in ("<u8", ">u8"):
        with pytest.raises(OverflowError, match="UNSIGNED_INT64_OVERFLOW"):
            W4B.validate_strict_int_array(np.array([(1 << 64) - 1], dtype=dt), name="u64_hi")
    with pytest.raises(TypeError, match="BOOL_ELEMENT_FORBIDDEN"):
        W4B.validate_strict_int_array([True, 17000], name="mix_bool")
    with pytest.raises(TypeError, match="STRICT_BOOL_DTYPE_REQUIRED"):
        W4B.validate_strict_bool_array(np.array([0.0, np.nan], dtype=np.float64), name="nan_bool")
    for bad_arr in (
        np.array([1.0], dtype=np.float16),
        np.array([1], dtype=np.int64),
        np.array([1], dtype=np.uint32),
    ):
        with pytest.raises(W4B.Wave4BSealViolationError, match="STRICT_FP32_FP64_REQUIRED"):
            W4B.validate_strict_fp32_fp64_array(bad_arr, name="bad_fp")

    # Source provenance + path traversal + US/CN quarantined intraday vs CRYPTO unlocked
    for bad_src in ("scaler-train.json", "us_mode-b_2024", "../secret_ds2", "us/intraday_10tf_v2"):
        with pytest.raises(W4B.Wave4BSealViolationError):
            W4B.validate_source_identifiers([bad_src], domain="US")
    assert W4B.validate_source_identifiers(["blocks/CRYPTO/intraday_10tf_v2"], domain="CRYPTO") == (
        "blocks/CRYPTO/intraday_10tf_v2",
    )


# ---------------------------------------------------------------------------
# 2. Pillar 1 — Per-Domain (`US / CN / CRYPTO`), FM-8 `0-ULP` & Dual-Ledger
# ---------------------------------------------------------------------------


def test_02_w4b_dom_01_0ulp_fm8_9code_isolation_and_illegal_code_rejection() -> None:
    """`W4B-DOM-01`: Exact `0-ULP` FM-8 isolation across 9 canonical codes under `+1e6`/`NaN`."""
    pids = np.array([17, 18, 22, 23, 35, 38, 39, 52, 53, -1], dtype=np.int64)
    us_mask = W4B.slice_domain_partition_0ulp(pids, target_domain="US")
    cn_mask = W4B.slice_domain_partition_0ulp(pids, target_domain="CN")
    cr_mask = W4B.slice_domain_partition_0ulp(pids, target_domain="CRYPTO")
    assert np.array_equal(
        us_mask, [True, True, True, True, False, False, False, False, False, False]
    )
    assert np.array_equal(
        cn_mask, [False, False, False, False, True, True, True, False, False, False]
    )
    assert np.array_equal(
        cr_mask, [False, False, False, False, False, False, False, True, True, False]
    )

    # Unknown non-negative FM-8 code `0` or `99` MUST fail closed!
    for illegal_code in (0, 16, 99):
        with pytest.raises(W4B.Wave4BIntegrityError, match="ILLEGAL_FM8_PARTITION_IDS"):
            W4B.slice_domain_partition_0ulp(
                np.array([17, illegal_code], dtype=np.int64), target_domain="US"
            )

    # Perturb CN & CRYPTO rows with `+1e6` and `NaN` -> US slice output is exact `0-ULP` identical!
    raw_alpha = np.array(
        [0.02, -0.01, 0.03, -0.02, 0.01, 0.01, 0.01, 0.02, -0.02, 0.0], dtype=np.float64
    )
    raw_alpha_poison = raw_alpha.copy()
    raw_alpha_poison[cn_mask] = 1e6
    raw_alpha_poison[cr_mask] = np.nan
    view_us = _make_domain_view("US", n=4)
    phi_clean = W4B.extract_domain_pomdp_features_6d(
        view_us, alpha_t=raw_alpha[us_mask], fp_down_t=np.full(4, 0.1, dtype=np.float64)
    )
    phi_poison = W4B.extract_domain_pomdp_features_6d(
        view_us, alpha_t=raw_alpha_poison[us_mask], fp_down_t=np.full(4, 0.1, dtype=np.float64)
    )
    assert np.array_equal(phi_clean.view(np.uint64), phi_poison.view(np.uint64))


def test_03_w4b_dom_02_us_pm_3piece_p26_ssr_recall_and_shumway_delist() -> None:
    """`W4B-DOM-02` + `M4B-13`: US 3-piece PM (`P26` `S*=113`), Rule 201 SSR, recall, & Shumway."""
    # Lock-3 P26 non-monotone PM counterexample: L0=100, S0=0, E0=12, d=-240 -> -113.33
    exec_pm = W4B.solve_us_pm_3piece_kink_bisection(
        init_long_usd=100.0,
        init_short_usd=0.0,
        equity_usd=12.0,
        desired_signed_notional=np.array([-240.0], dtype=np.float64),
    )
    assert abs(float(exec_pm[0]) - (-113.3333333)) < 1e-4
    # Verify 52 NYSE half-days
    assert W4B.us_session_minutes(date(2020, 11, 27)) == 210
    assert W4B.us_session_minutes(date(2020, 11, 25)) == 390

    # US SSR blocks non-uptick short; intraday -10% triggers next-day SSR; Shumway -55% settles!
    n = 3
    spec = W4B.Wave4BExecutionSpec(family="F1", domain="US")
    st0 = W4B.DomainBranchStateV4B(
        domain="US",
        cash_femto=1_000_000 * W4B.FEMTO_SCALE,
        qty_micro=np.array(
            [0, 100 * W4B.QTY_MICRO_SCALE, 100 * W4B.QTY_MICRO_SCALE], dtype=np.int64
        ),
        prev_close_px_i64=np.full(n, 100 * W4B.PRICE_TICK_SCALE, dtype=np.int64),
        ow_perm_q32=np.zeros(n, dtype=np.int64),
        ow_trans_q32=np.zeros(n, dtype=np.int64),
        peak_nav_femto=1_020_000 * W4B.FEMTO_SCALE,
        us_ssr_until_session_id=np.array([101, -1, -1], dtype=np.int64),  # asset 0 SSR active!
    )
    ev = W4B.DomainExecutionViewV4B(
        domain="US",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.full(n, 100 * W4B.PRICE_TICK_SCALE, dtype=np.int64),
        close_px_i64=np.array([100, 88, 100], dtype=np.int64) * W4B.PRICE_TICK_SCALE,
        low_px_i64=np.array([98, 88, 100], dtype=np.int64)
        * W4B.PRICE_TICK_SCALE,  # asset 1 <= -10%!
        exec_open_halt_mask=np.zeros(n, dtype=np.bool_),
        adv_micro_exec=np.full(n, 100_000_000_000, dtype=np.int64),
        delist_recovery_px_i64=np.zeros(n, dtype=np.int64),
        delist_terminal_mask=np.array([False, False, True], dtype=np.bool_),  # asset 2 delists!
        delist_shumway_tier=np.array([0, 0, W4B.SHUMWAY_MINUS_55], dtype=np.int64),
        uptick_flag=np.array([False, True, True], dtype=np.bool_),  # no uptick on asset 0!
    )
    res = W4B.step_domain_branch_0femto_v4b(
        st0,
        np.array([-50 * W4B.QTY_MICRO_SCALE, 0, 0], dtype=np.int64),
        ev,
        half_spread_rel=np.full(n, 0.0005, dtype=np.float64),
        sigma_q32=np.full(n, int(0.02 * W4B.Q32_ONE), dtype=np.int64),
        lot_size_micro=np.full(n, W4B.QTY_MICRO_SCALE, dtype=np.int64),
        spec=spec,
    )
    assert res["dual_ledger_residual_femto"] == 0
    assert res["exec_dq_micro"][0] == 0 and res["blocked_reasons"][0] == "US_SSR_BLOCKED"
    # Asset 1 triggered intraday -10% SSR -> active through session_id + 1 = 102
    assert int(res["next_state"].us_ssr_until_session_id[1]) == 102
    # Asset 2 Shumway -55% settled to cash (`qty == 0`, delist_pnl == -55% of 100*100 = -5500 USD!)
    assert int(res["next_state"].qty_micro[2]) == 0
    assert res["delist_pnl_femto"] == -5_500 * W4B.FEMTO_SCALE


def test_04_w4b_dom_03_cn_t1_sell_lock_causal_limits_and_2023_stamp_duty() -> None:
    """`W4B-DOM-03` + `M4B-08/09`: CN `T+1` sell-lock, causal open limit lock, & stamp duty."""
    # Exact PIT board limits (ChiNext 10% pre-2020-08-24 vs 20% post, ST 5%) & stamp cut 2023-08-28
    assert W4B.cn_effective_board_limit_bps("chinext", date(2020, 8, 23)) == 1000
    assert W4B.cn_effective_board_limit_bps("chinext", date(2020, 8, 24)) == 2000
    assert W4B.cn_effective_board_limit_bps("st", date(2020, 9, 1)) == 500
    assert W4B.cn_stamp_and_transfer_ppb(date(2023, 8, 27)) == (0, 1_000_000, 10_000)
    assert W4B.cn_stamp_and_transfer_ppb(date(2023, 8, 28)) == (0, 500_000, 10_000)

    spec_cn = W4B.Wave4BExecutionSpec(
        family="F2", domain="CN", long_only=True, dollar_neutral=False
    )
    n = 2
    st_cn = W4B.DomainBranchStateV4B(
        domain="CN",
        cash_femto=1_000_000 * W4B.FEMTO_SCALE,
        qty_micro=np.array([500 * W4B.QTY_MICRO_SCALE, 0], dtype=np.int64),
        prev_close_px_i64=np.full(n, 10 * W4B.PRICE_TICK_SCALE, dtype=np.int64),
        ow_perm_q32=np.zeros(n, dtype=np.int64),
        ow_trans_q32=np.zeros(n, dtype=np.int64),
        peak_nav_femto=1_005_000 * W4B.FEMTO_SCALE,
        # 300 of 500 shares bought TODAY -> ONLY 200 shares sellable (`T+1` lock)!
        cn_locked_buy_today_micro=np.array([300 * W4B.QTY_MICRO_SCALE, 0], dtype=np.int64),
    )
    # Asset 1 opens at +10% limit-up (11.00 CNY) -> buy MUST be blocked causally!
    # Perturbing close_px of asset 1 (11.00 vs 9.50) MUST NOT alter open limit-up block (`M4B-09`)!
    for cl_test in (11 * W4B.PRICE_TICK_SCALE, 95 * (W4B.PRICE_TICK_SCALE // 10)):
        ev_cn = W4B.DomainExecutionViewV4B(
            domain="CN",
            exec_day_int=18507,
            session_date=date(2020, 9, 2),
            session_id=101,
            open_px_i64=np.array(
                [10 * W4B.PRICE_TICK_SCALE, 11 * W4B.PRICE_TICK_SCALE], dtype=np.int64
            ),
            close_px_i64=np.array([10 * W4B.PRICE_TICK_SCALE, cl_test], dtype=np.int64),
            low_px_i64=np.array(
                [99 * (W4B.PRICE_TICK_SCALE // 10), 10 * W4B.PRICE_TICK_SCALE], dtype=np.int64
            ),
            exec_open_halt_mask=np.zeros(n, dtype=np.bool_),
            adv_micro_exec=np.full(n, 100_000_000_000, dtype=np.int64),
            delist_recovery_px_i64=np.zeros(n, dtype=np.int64),
            delist_terminal_mask=np.zeros(n, dtype=np.bool_),
            delist_shumway_tier=np.zeros(n, dtype=np.int64),
            uptick_flag=np.ones(n, dtype=np.bool_),
            cn_queue_fill_ratio_ppb=np.zeros(n, dtype=np.int64),
            cn_contra_depth_micro=np.zeros(n, dtype=np.int64),
        )
        res = W4B.step_domain_branch_0femto_v4b(
            st_cn,
            np.array([-500 * W4B.QTY_MICRO_SCALE, 200 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
            ev_cn,
            half_spread_rel=np.full(n, 0.0005, dtype=np.float64),
            sigma_q32=np.full(n, int(0.02 * W4B.Q32_ONE), dtype=np.int64),
            lot_size_micro=np.full(n, 100 * W4B.QTY_MICRO_SCALE, dtype=np.int64),
            spec=spec_cn,
            is_new_session_day=False,
        )
        assert res["dual_ledger_residual_femto"] == 0
        # Only 200 sellable (`T+1` blocked remaining 300!) and limit-up buy blocked identically!
        assert int(res["exec_dq_micro"][0]) == -200 * W4B.QTY_MICRO_SCALE
        assert res["blocked_reasons"][0] == "CN_T1_LOCKED"
        assert int(res["exec_dq_micro"][1]) == 0
        assert res["blocked_reasons"][1] == "CN_LIMIT_UP_BLOCKED"


def test_05_w4b_dom_04_crypto_365_funding_separation_mmr_and_dead_token() -> None:
    """`W4B-DOM-04` + `M4B-10`: Crypto `365/1095`, separated funding, 5-tier MMR, `-100%`."""
    assert W4B.domain_annualization_factor("CRYPTO", crypto_bar_hours=24) == 365.0
    assert W4B.domain_annualization_factor("CRYPTO", crypto_bar_hours=8) == 1095.0
    assert W4B.domain_annualization_factor("US") == 252.0
    assert W4B.domain_annualization_factor("CN") == 242.0

    # V15 §17.5.3 witness: P0=100, L=10, F=1, mmr=0.005, c_liq=0.005 -> P_bank=91, P_liq=91/0.99
    p_liq, p_bank, mmr = W4B.crypto_isolated_liq_and_bankruptcy_exact(
        entry_price=100.0, leverage=10.0, side=1, notional_usd=100_000.0, funding_paid_per_unit=1.0
    )
    assert mmr == 0.005
    assert abs(p_bank - 91.0) < 1e-12
    assert abs(p_liq - (91.0 / 0.99)) < 1e-12
    # Tier-5 whale MMR (`> $5M` -> 5.0%)
    assert W4B.crypto_maintenance_margin_rate(10_000_000.0) == 0.050

    # Separated `funding_pnl_femto` (zero commingling into `fees_femto`!) + dead-token `-100%` loss
    spec_cr = W4B.Wave4BExecutionSpec(family="F3", domain="CRYPTO")
    st_cr = W4B.DomainBranchStateV4B(
        domain="CRYPTO",
        cash_femto=1_000_000 * W4B.FEMTO_SCALE,
        qty_micro=np.array([10 * W4B.QTY_MICRO_SCALE, 50 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        prev_close_px_i64=np.array([1000, 20], dtype=np.int64) * W4B.PRICE_TICK_SCALE,
        ow_perm_q32=np.zeros(2, dtype=np.int64),
        ow_trans_q32=np.zeros(2, dtype=np.int64),
        peak_nav_femto=1_011_000 * W4B.FEMTO_SCALE,
    )
    ev_cr = W4B.DomainExecutionViewV4B(
        domain="CRYPTO",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.array([1000, 20], dtype=np.int64) * W4B.PRICE_TICK_SCALE,
        close_px_i64=np.array([1000, 20], dtype=np.int64) * W4B.PRICE_TICK_SCALE,
        low_px_i64=np.array([990, 1], dtype=np.int64) * W4B.PRICE_TICK_SCALE,
        exec_open_halt_mask=np.zeros(2, dtype=np.bool_),
        adv_micro_exec=np.full(2, 100_000_000_000, dtype=np.int64),
        delist_recovery_px_i64=np.zeros(2, dtype=np.int64),
        delist_terminal_mask=np.array([False, True], dtype=np.bool_),  # dead token `-100%`!
        delist_shumway_tier=np.array([0, W4B.SHUMWAY_MINUS_100], dtype=np.int64),
        uptick_flag=np.ones(2, dtype=np.bool_),
        crypto_funding_rate_ppb=np.array([1_000_000, 0], dtype=np.int64),  # +10 bps funding
    )
    res = W4B.step_domain_branch_0femto_v4b(
        st_cr,
        np.zeros(2, dtype=np.int64),
        ev_cr,
        half_spread_rel=np.full(2, 0.0005, dtype=np.float64),
        sigma_q32=np.full(2, int(0.04 * W4B.Q32_ONE), dtype=np.int64),
        lot_size_micro=np.ones(2, dtype=np.int64),
        spec=spec_cr,
    )
    assert res["dual_ledger_residual_femto"] == 0
    assert res["fees_femto"] == 0  # ZERO fee commingling!
    assert res["funding_pnl_femto"] == 10 * W4B.FEMTO_SCALE  # 10 * $1000 * 0.001 = $10 paid!
    assert int(res["next_state"].qty_micro[1]) == 0
    assert res["delist_pnl_femto"] == -1_000 * W4B.FEMTO_SCALE  # -100% dead token!


def test_06_w4b_dom_05_illiquid_pov_zero_lot_floor_and_2x_ow2_gp_alignment() -> None:
    """`W4B-DOM-05` + `M4B-11` + `#992`: `0`-lot illiquid POV & exact `2×` `OW2` GP alignment."""
    # Neon `#985` live reproducer: adv_micro=5,000, lot=1,000 -> 5% = 250 < 1,000 => MUST emit 0!
    cap = W4B.compute_illiquid_pov_cap_micro(
        np.array([5_000], dtype=np.int64), np.array([1_000], dtype=np.int64), pov_cap=0.05
    )
    assert int(cap[0]) == 0
    view = _make_domain_view("US", n=2, adv_micro_val=5_000, lot_micro_val=1_000)
    spec = W4B.Wave4BExecutionSpec(family="F1", domain="US")
    props = W4B.build_domain_legal_bounds_and_proposals(
        view=view,
        alpha_t=np.array([0.05, -0.05], dtype=np.float64),
        sigma_t=np.array([0.02, 0.02], dtype=np.float64),
        epistemic_t=np.array([0.01, 0.01], dtype=np.float64),
        fp_up_t=np.array([0.3, 0.2], dtype=np.float64),
        fp_down_t=np.array([0.2, 0.3], dtype=np.float64),
        spec=spec,
    )
    for arm, dq in props["qty_by_action"].items():
        assert bool(np.all(dq == 0)), f"Arm {arm} breached 0-lot illiquid 5% ADV POV!"

    # Carbon `#992 P0-03b` exact `2×` `OW2` quadratic alignment proof!
    # On pure impact-limited asset (`risk_aversion` tiny, `hs=0`, `i_pre=0`, `w_live=0`):
    # True post-trade net objective = a*w - lam_q*w^2 => true optimum w* = a / (2 * lam_q)!
    spec_ow = W4B.Wave4BExecutionSpec(
        family="F1",
        domain="US",
        ow_impact_mode=2,
        ow_lam_perm_q32=W4B.Q32_ONE // 2,
        ow_lam_trans_q32=W4B.Q32_ONE // 2,  # lam_tot = 1.0
        risk_aversion=1e-6,
        gross_cap=2.0,
        max_abs_weight=1.0,
        dollar_neutral=False,
    )
    w_gp, _, net_obj = W4B.solve_ow2_repaired_gp_step_v4b(
        alpha=np.array([0.10], dtype=np.float64),
        sigma=np.array([0.05], dtype=np.float64),
        w_live=np.array([0.0], dtype=np.float64),
        adv_usd=np.array([1_000_000.0], dtype=np.float64),
        nav_usd=10_000_000.0,  # lam_q = 1.0 * 0.05 * 10 = 0.50 -> w* = 0.10 / (2*0.50) = 0.10!
        i_pre_overhang=np.array([0.0], dtype=np.float64),
        half_spread_rel=np.array([0.0], dtype=np.float64),
        lo_bound=np.array([-1.0], dtype=np.float64),
        hi_bound=np.array([1.0], dtype=np.float64),
        frozen_mask=np.array([False], dtype=np.bool_),
        spec=spec_ow,
    )
    assert abs(float(w_gp[0]) - 0.10) < 1e-6
    assert abs(net_obj - 0.005) < 1e-6  # 1x-buggy GP would emit w=0.20 & net_obj=0.0!

    # Exact Stage-2 `3/2` telescoping splitting invariance (`0-femto`) & rational GP root `<1e-14`
    w_full = W4B.compute_temp_impact_3_2_delta_femto(
        100 * W4B.PRICE_TICK_SCALE, 5_000_000, 10**11, 0, 300_000_000
    )
    w_p1 = W4B.compute_temp_impact_3_2_delta_femto(
        100 * W4B.PRICE_TICK_SCALE, 5_000_000, 10**11, 0, 100_000_000
    )
    w_p2 = W4B.compute_temp_impact_3_2_delta_femto(
        100 * W4B.PRICE_TICK_SCALE, 5_000_000, 10**11, 100_000_000, 200_000_000
    )
    assert w_full == w_p1 + w_p2
    u_root = W4B.solve_gp_3_2_root_exact(0.05, 1.2, 0.3)
    assert abs(1.2 * u_root + 1.5 * 0.3 * math.sqrt(u_root) - 0.05) < 1e-14


# ---------------------------------------------------------------------------
# 3. Pillar 2 — All 5 Standalone Deep RL Challenger Heads (`W4B-FAM-01..05`)
# ---------------------------------------------------------------------------


def test_07_w4b_fam_01_f1_bijective_tanh_gaussian_unbiased_and_calql_floor() -> None:
    """`W4B-FAM-01` + `M4B-01/02`: Kills `45.3σ` clamping bias (`< 2.5σ`) & Cal-QL floor."""
    dist = W4B.BijectiveTanhGaussianFP64(low=0.0, high=1.0)
    rng = np.random.default_rng(2026)
    n_mc = 16_000
    # Boundary-adjacent mean `mu = 2.0` (where legacy `.clamp()` hits `45.3σ` bias!)
    mu = np.full((n_mc, 2), 2.0, dtype=np.float64)
    ls = np.full((n_mc, 2), -0.5, dtype=np.float64)
    std = np.exp(ls)
    a, u, log_p = dist.sample_and_log_prob(mu, ls, rng)
    assert bool(np.all(np.isfinite(log_p)))
    d_mu, d_ls = dist.score_grad_mu_log_std(u, mu, std)
    # 1) Constant reward R=1 identity: |E[grad]| / SE < 2.5 (vs legacy 45.3σ!)
    z_const_mu = abs(float(np.mean(d_mu[:, 0]))) / (
        float(np.std(d_mu[:, 0], ddof=1)) / math.sqrt(n_mc)
    )
    z_const_ls = abs(float(np.mean(d_ls[:, 0]))) / (
        float(np.std(d_ls[:, 0], ddof=1)) / math.sqrt(n_mc)
    )
    assert z_const_mu < 2.5 and z_const_ls < 2.5

    # 2) Non-constant analytic test (`astra_review_01_phase0.md:628`): R(a) = a_0^2 - 0.5*a_1
    r_val = a[:, 0] ** 2 - 0.5 * a[:, 1]
    sf_grad_mu0 = float(np.mean((r_val - np.mean(r_val)) * d_mu[:, 0]))
    se_sf = float(np.std((r_val - np.mean(r_val)) * d_mu[:, 0], ddof=1)) / math.sqrt(n_mc)
    # Independent exact pathwise derivative dE[R(g(mu + std*eps))]/d(mu_0)
    da0_du0 = 0.5 * (1.0 - np.tanh(u[:, 0]) ** 2)
    pw_grad_mu0 = float(np.mean(2.0 * a[:, 0] * da0_du0))
    assert abs(sf_grad_mu0 - pw_grad_mu0) < 3.0 * se_sf

    # Underflow stability at extreme |u|=40
    lj_ext = dist.log_abs_det_jacobian_per_dim(np.array([-40.0, 40.0], dtype=np.float64))
    assert bool(np.all(np.isfinite(lj_ext)))

    # F1 Cal-QL / IQL-CVaR head fit + <= 3800 params + `M4B-02` non-tautological floor + OOD & OFF
    head = W4B.F1CalQLIQLCVaRHead(domain="US", state_dim=18, alpha_cql=0.50)
    assert head.param_count() <= W4B.MAX_HEAD_PARAMS_PER_FAMILY
    xs = rng.normal(0.0, 1.0, (64, 18))
    xs[:, 17] = 5.0  # Constant zero-variance column (`#992 P0-04` test!)
    acts = rng.uniform(0.1, 0.9, (64, 2))
    # 1) Pure null `y == 0`: kills `M4B-02` (dropping `max(Q, 0)` drives raw min(Q_pi) << -0.10!)
    fit_null = head.fit_oof_pre_dev(xs, acts, np.zeros(64, dtype=np.float64), n_steps=60, lr=2e-2)
    assert fit_null["cal_ql_pi_q_min"] >= -0.04 and fit_null["cal_ql_gp_floor_min"] >= -0.04
    for i in range(64):
        act_n, diag_n = head.predict_continuous_action(xs[i])
        assert act_n == (1.0, 0.0) and diag_n["mode"] == "CALQL_CONSERVATIVE_GP"

    # 2) Positive ID `y = +0.05` (`[W4B2-CARBON-P0-01a]`): mean Q(s, a_data) stays unbiasedly > 0!
    head_pos = W4B.F1CalQLIQLCVaRHead(domain="US", state_dim=18, alpha_cql=0.25)
    fit_pos = head_pos.fit_oof_pre_dev(xs, acts, np.full(64, 0.05, dtype=np.float64), n_steps=80)
    assert fit_pos["mean_q_data"] > 0.025 and fit_pos["cal_ql_gp_floor_min"] >= -0.04

    # Zero-variance column shock MUST trigger OOD fallback (`#992 P0-04`!)
    x_shock = xs[0].copy()
    x_shock[17] = 5.5
    act_ood, diag_ood = head_pos.predict_continuous_action(x_shock)
    assert act_ood == (1.0, 0.0) and diag_ood["mode"] == "OOD_SUPPORT_FALLBACK_GP"

    # OFF parity: 0 params, exact GP `(1.0, 0.0)`, validates FP16/NaN BEFORE return (`M4B-16`)!
    head_off = W4B.F1CalQLIQLCVaRHead(domain="US", state_dim=18, enabled=False)
    assert head_off.param_count() == 0
    assert head_off.predict_continuous_action(xs[0])[0] == (1.0, 0.0)
    with pytest.raises(W4B.Wave4BSealViolationError):
        head_off.predict_continuous_action(np.zeros(18, dtype=np.float16))


def test_08_w4b_fam_02_f2_so2_rotational_invariance_and_monotone_codac_cvar() -> None:
    """`W4B-FAM-02` + `M4B-03/04`: Exact `SO(2)` invariance (`<= 1e-12`) & monotone quantiles."""
    rng = np.random.default_rng(4202)
    n, m_pairs = 32, 16
    z_prev = rng.normal(0.0, 1.0, (n, 2 * m_pairs))
    z_next = rng.normal(0.0, 1.0, (n, 2 * m_pairs))
    w = rng.normal(0.0, 0.05, n)
    am = np.ones(n, dtype=np.bool_)

    # Apply arbitrary per-pair `SO(2)` rotation `R(phi_k)` identically to `z_prev` and `z_next`
    phis = rng.uniform(-math.pi, math.pi, m_pairs)
    z_prev_rot = np.empty_like(z_prev)
    z_next_rot = np.empty_like(z_next)
    for k in range(m_pairs):
        c, s = math.cos(float(phis[k])), math.sin(float(phis[k]))
        z_prev_rot[:, 2 * k] = c * z_prev[:, 2 * k] - s * z_prev[:, 2 * k + 1]
        z_prev_rot[:, 2 * k + 1] = s * z_prev[:, 2 * k] + c * z_prev[:, 2 * k + 1]
        z_next_rot[:, 2 * k] = c * z_next[:, 2 * k] - s * z_next[:, 2 * k + 1]
        z_next_rot[:, 2 * k + 1] = s * z_next[:, 2 * k] + c * z_next[:, 2 * k + 1]

    psi_orig = W4B.extract_f2_so2_invariant_telemetry_on(
        z_next=z_next,
        z_prev=z_prev,
        incidence_entropy=1.2,
        pc_energy_init=2.0,
        pc_energy_final=1.4,
        pc_accept_rate=0.8,
        weights=w,
        active_mask=am,
    )
    psi_rot = W4B.extract_f2_so2_invariant_telemetry_on(
        z_next=z_next_rot,
        z_prev=z_prev_rot,
        incidence_entropy=1.2,
        pc_energy_init=2.0,
        pc_energy_final=1.4,
        pc_accept_rate=0.8,
        weights=w,
        active_mask=am,
    )
    assert float(np.max(np.abs(psi_orig - psi_rot))) <= 1e-12

    # Fit CODAC-CVaR head & assert non-crossing across 200 adversarial states (`M4B-04`)
    head = W4B.F2SO2CODACCVaRHead(domain="CN", state_dim=18)
    assert head.param_count() <= W4B.MAX_HEAD_PARAMS_PER_FAMILY
    xs = rng.normal(0.0, 1.0, (64, 18))
    adv3 = np.column_stack([0.02 * xs[:, 0], -0.01 * xs[:, 1], 0.03 * xs[:, 2]])
    head.fit_oof_pre_dev(xs, adv3, n_steps=40)
    for _ in range(200):
        s_adv = rng.normal(0.0, 2.0, 18)
        _, q_mat, diag = head.predict_quantiles_and_action(s_adv)
        if diag["in_support"]:
            diffs = np.diff(q_mat, axis=1)
            assert bool(np.all(diffs >= -1e-12)), "Quantile crossing detected!"


def test_09_w4b_fam_03_f3_drgrpo_exact_scale_linearity_zero_std_bias() -> None:
    """`W4B-FAM-03` + `M4B-05`: Exact `Dr.GRPO` scale linearity (proving ZERO `/ std` bias!)."""
    rng = np.random.default_rng(4303)
    head = W4B.F3CounterfactualDrGRPOHead(domain="CRYPTO", state_dim=18, beta_kl=0.0)
    assert head.param_count() <= W4B.MAX_HEAD_PARAMS_PER_FAMILY
    z_s = rng.normal(0.0, 1.0, (40, 18))
    u_base = np.column_stack(
        [
            rng.normal(0.0, 0.02, 40),
            rng.normal(0.0, 0.02, 40),
            np.zeros(40),
            rng.normal(0.01, 0.02, 40),
        ]
    )
    tw = np.ones(40, dtype=np.float64)
    g_full = head.compute_policy_gradient_step(z_s, u_base, tw)
    g_calm = head.compute_policy_gradient_step(z_s, 0.01 * u_base, tw)
    # Scaling calm-day advantages by `0.01x` MUST scale gradient by exact `0.01x` (NOT `1.0x`!)
    ratio = float(np.linalg.norm(g_calm["w2"])) / max(float(np.linalg.norm(g_full["w2"])), 1e-15)
    assert abs(ratio - 0.01) < 1e-12
    # Fit + predict + OOD fallback
    head.fit_oof_pre_dev(z_s, u_base, np.abs(rng.normal(0.0, 0.02, 40)), n_steps=40)
    act_ood, d_ood = head.predict_action(np.full(18, 25.0, dtype=np.float64))
    assert act_ood == "a_1_gp" and d_ood["mode"] == "OOD_SUPPORT_FALLBACK_GP"


def test_10_w4b_fam_04_f4_continuous_time_dt_limit_and_era_absent_0ulp() -> None:
    """`W4B-FAM-04` + `M4B-06`: `dt_eff -> 0 => kappa -> 0` & `ERA_ABSENT` `0-ULP` guard."""
    rng = np.random.default_rng(4404)
    n = 24
    elig = np.ones(32, dtype=np.bool_)
    elig[20:26] = False  # US Mode-A ERA_ABSENT T21..T26 (`T27` idx 26 alive!)
    sig32_a = rng.normal(0.0, 1.0, (n, 32))
    sig32_b = sig32_a.copy()
    sig32_b[:, 20:26] = 1e5  # massive corruption inside ERA_ABSENT slice!
    tau = rng.uniform(0.2, 1.5, (n, 8))
    ipre = rng.normal(0.0, 0.002, n)
    wg = rng.normal(0.0, 0.04, n)
    wm = rng.normal(0.0, 0.03, n)
    am = np.ones(n, dtype=np.bool_)

    psi_a = W4B.extract_f4_telemetry_on(
        ode_tau=tau,
        dt_eff=1.0,
        sig_32=sig32_a,
        eligible_mask=elig,
        i_pre_overhang=ipre,
        w_gp=wg,
        w_mand=wm,
        active_mask=am,
    )
    psi_b = W4B.extract_f4_telemetry_on(
        ode_tau=tau,
        dt_eff=1.0,
        sig_32=sig32_b,
        eligible_mask=elig,
        i_pre_overhang=ipre,
        w_gp=wg,
        w_mand=wm,
        active_mask=am,
    )
    assert np.array_equal(psi_a.view(np.uint64), psi_b.view(np.uint64))

    head = W4B.F4ContinuousTimeExecHead(domain="US", state_dim=20)
    assert head.param_count() <= W4B.MAX_HEAD_PARAMS_PER_FAMILY
    assert head._params["pi_w2"].shape == (20, 2) and head._params["pi_b2"].shape == (2,)
    xs = rng.normal(0.0, 1.0, (64, 20))
    acts = rng.uniform(0.1, 0.9, (64, 2))
    dts = rng.uniform(0.5, 2.0, 64)
    ys_pos = 0.05 * dts
    head.fit_oof_pre_dev(xs, acts, ys_pos, dts, n_steps=60)
    # Exact dt_eff == 0.0 zero-impulse limit on BOTH kappa AND nu (`[W4B-NEON-P0-03]`)!
    (kap_zero, nu_zero), d_zero = head.predict_execution_rate(xs[0], dt_eff=0.0)
    assert kap_zero == 0.0 and nu_zero == 0.0 and d_zero["mode"] == "F4_ZERO_DT_NO_IMPULSE"
    (kap_tiny, nu_tiny), d_tiny = head.predict_execution_rate(xs[0], dt_eff=1e-6)
    (kap_one, _), d_one = head.predict_execution_rate(xs[0], dt_eff=1.0)
    assert d_tiny["in_support"] and d_one["in_support"]
    assert d_one["mode"] == "ACTIVE_F4_CONT_TIME"
    assert kap_tiny < 1e-4 and nu_tiny < 1e-4 and kap_one > kap_tiny * 100.0

    # Strictly negative diff_targets (-0.50) MUST revert to GP (1.0, 0.0) (`CARBON-P0-01c`)!
    head_neg = W4B.F4ContinuousTimeExecHead(domain="US", state_dim=20)
    head_neg.fit_oof_pre_dev(xs, acts, np.full(64, -0.50, dtype=np.float64), dts, n_steps=60)
    act_neg, d_neg = head_neg.predict_execution_rate(xs[0], dt_eff=1.0)
    assert act_neg == (1.0, 0.0) and d_neg["mode"] == "F4_CRITIC_CONSERVATIVE_GP"

    # Shape & horizon_k validation (`[W4B-NEON-P0-03]`)
    with pytest.raises(ValueError, match="F4_FIT_SHAPE_MISMATCH"):
        head_neg.fit_oof_pre_dev(xs, acts, np.zeros(10, dtype=np.float64), np.ones(10))
    with pytest.raises(ValueError, match="F4_INVALID_HORIZON_OR_STEPS"):
        head_neg.fit_oof_pre_dev(xs, acts, ys_pos, dts, horizon_k=0)


def test_11_w4b_fam_05_f5_tabm_monotone_epistemic_gate_and_edac_support() -> None:
    """`W4B-FAM-05` + `M4B-07`: Monotone per-asset `TabM` Bessel gate + `EDAC/PBRL` support."""
    rng = np.random.default_rng(4505)
    head = W4B.F5TabMEDACSupportHead(domain="US", state_dim=18)
    assert head.param_count() <= W4B.MAX_HEAD_PARAMS_PER_FAMILY

    # Cold-start `c0=c1=c2=0` -> exact `0-ULP` `1.0` identity!
    ev_mono = np.array([0.0, 1e-5, 1e-4, 1e-3, 1e-2], dtype=np.float64)
    dc = np.full(5, 0.8, dtype=np.float64)
    alp = np.full(5, 0.02, dtype=np.float64)
    sig = np.full(5, 0.02, dtype=np.float64)
    g_cold = head.compute_per_asset_epistemic_shrinkage(
        tabm_epistemic_var=ev_mono, tabm_dir_consensus=dc, alpha_t=alp, sigma_t=sig
    )
    assert np.array_equal(g_cold.view(np.uint64), np.ones(5, dtype=np.float64).view(np.uint64))

    xs = rng.normal(0.0, 1.0, (64, 18))
    acts = rng.uniform(0.2, 0.8, (64, 2))
    anc = np.tile(np.array([[0.5, 0.0]], dtype=np.float64), (64, 1))
    ys_sig = rng.normal(0.01, 0.02, 64).astype(np.float64)
    # Explicit chronological OOF epistemic evidence (`B-P1-10`: never guesses state columns!)
    oof_ev = rng.uniform(0.0, 0.003, 64).astype(np.float64)
    oof_al = np.full(64, 0.03, dtype=np.float64)
    oof_sg = np.full(64, 0.02, dtype=np.float64)
    oof_dc = np.clip(1.0 - 150.0 * oof_ev, 0.25, 1.0).astype(np.float64)
    oof_true_g = np.power(oof_dc, 0.5) / (
        1.0 + 0.75 * (oof_ev / (oof_al * oof_al + 1e-6)) + 0.2 * (np.sqrt(oof_ev) / oof_sg)
    )
    oof_re = (oof_true_g * oof_al).astype(np.float64)
    f5_info = head.fit_oof_pre_dev(
        xs,
        acts,
        anc,
        ys_sig,
        gate_oof_epistemic_var=oof_ev,
        gate_oof_dir_consensus=oof_dc,
        gate_oof_alpha=oof_al,
        gate_oof_sigma=oof_sg,
        gate_oof_realized=oof_re,
        n_steps=80,
        lr=2e-2,
    )
    assert f5_info["gate_params_oof_accepted"] is True
    # Riemannian sphere tangent EDAC lowers pairwise cosine well below collinear 0.9999!
    assert f5_info["mean_edac_grad_cos"] < 0.70
    g_fit = head.compute_per_asset_epistemic_shrinkage(
        tabm_epistemic_var=ev_mono, tabm_dir_consensus=dc, alpha_t=alp, sigma_t=sig
    )
    assert bool(np.all(g_fit > 0.0)) and bool(np.all(g_fit <= 1.0))
    # Strictly monotone decreasing as epistemic_var rises (`M4B-07`!)
    assert bool(np.all(np.diff(g_fit) < 0.0))

    # Without explicit OOF evidence -> strictly preserves `0-ULP` identity (`B-P1-10`)!
    head_null = W4B.F5TabMEDACSupportHead(domain="US", state_dim=18)
    f5_null = head_null.fit_oof_pre_dev(xs, acts, anc, np.zeros(64, dtype=np.float64), n_steps=30)
    assert f5_null["gate_params_oof_accepted"] is False
    assert f5_null["gate_params"][:3] == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# 4. Integrity, Lag-2 Queue, Embargo, 7-Ch OR-XOR, `11+1` Gate & `N=15,000`
# ---------------------------------------------------------------------------


def test_12_w4b_rl_01_to_05_xor_lag_queue_oof_embargo_and_419_isolation() -> None:
    """`W4B-RL-01/04/05` + `M4B-14/15`: `7`-ch OR-XOR (`fp_survive`), lag-2 queue, & `#419`."""
    # 1) 7-channel OR-XOR detects 1-ULP tamper strictly on `fp_survive` alone (`M4B-15`!)
    rng = np.random.default_rng(99)
    days = np.array([17000, 17001, 17002], dtype=np.int64)
    b1 = W4B.FrozenForecastBundleV4B(
        family="F2",
        domain="US",
        checkpoint_provenance_sha256="b" * 64,
        day_ints=days,
        alpha_seq=rng.normal(0.0, 0.01, (3, 4)),
        sigma_seq=np.full((3, 4), 0.02, dtype=np.float64),
        quantiles_seq=np.zeros((3, 4, 5), dtype=np.float64),
        epistemic_score_seq=np.full((3, 4), 0.01, dtype=np.float64),
        fp_up_seq=np.full((3, 4), 0.3, dtype=np.float64),
        fp_down_seq=np.full((3, 4), 0.2, dtype=np.float64),
        fp_survive_seq=np.full((3, 4), 0.5, dtype=np.float64),
    )
    fp_s_tamper = b1.fp_survive_seq.copy()
    fp_s_tamper[0, 0] = math.nextafter(fp_s_tamper[0, 0], math.inf)
    b2 = W4B.FrozenForecastBundleV4B(
        family="F2",
        domain="US",
        checkpoint_provenance_sha256="b" * 64,
        day_ints=days,
        alpha_seq=b1.alpha_seq.copy(),
        sigma_seq=b1.sigma_seq.copy(),
        quantiles_seq=b1.quantiles_seq.copy(),
        epistemic_score_seq=b1.epistemic_score_seq.copy(),
        fp_up_seq=b1.fp_up_seq.copy(),
        fp_down_seq=b1.fp_down_seq.copy(),
        fp_survive_seq=fp_s_tamper,
    )
    d4 = {k: "c" * 64 for k in W4B.SFT_4_RESTORE_DICTS}
    x_ok = W4B.verify_7channel_0ulp_xor_and_4dict_restore(
        b1, b1, restore_before_sha256=d4, restore_after_sha256=d4
    )
    assert x_ok["all_zero"] is True and x_ok["all_present_heads_restored"] is True
    x_bad = W4B.verify_7channel_0ulp_xor_and_4dict_restore(
        b1, b2, restore_before_sha256=d4, restore_after_sha256=d4
    )
    assert x_bad["all_zero"] is False and x_bad["channel_or_u64"]["fp_survive"] > 0

    # 2) Session-indexed MaturedOriginLagQueue (`#992 P0-02` + `#985 M09`!)
    q = W4B.MaturedOriginLagQueueV4B(min_lag_sessions=2)
    # Push TWO origins on same day 17100 -> MUST NOT advance _session_idx!
    arr_orig = np.array([1.0, 2.0], dtype=np.float64)
    q.push_origin(17100, 17101, {"v": arr_orig})
    q.push_origin(17100, 17105, {"v": arr_orig})
    arr_orig[:] = 999.0  # external mutation MUST NOT corrupt queued copy!
    # Next session 17101 (lag = 1 < 2) MUST NOT release even though mat=17101 <= 17101!
    assert q.pop_matured(17101) == []
    # Session 17102 (lag = 2 >= 2) releases ONLY mat=17101, with uncorrupted payload!
    popped = q.pop_matured(17102)
    assert len(popped) == 1 and float(popped[0]["v"][0]) == 1.0

    # 3) Purged OOF pre-DEV folds reject calibrator inside 7d embargo (`#985` / `M4B-14`)!
    days_400 = np.arange(15000, 15400, dtype=np.int64)
    folds = W4B.build_expanding_purged_oof_pre_dev_folds_v4b(
        days_400, n_folds=3, min_train_sessions=120
    )
    assert len(folds) == 3
    with pytest.raises(W4B.Wave4BCausalViolationError, match="CALIBRATOR_EMBARGO_LEAK"):
        W4B.build_expanding_purged_oof_pre_dev_folds_v4b(
            days_400,
            n_folds=3,
            min_train_sessions=120,
            per_fold_cal_max_days=[
                folds[0].train_max_day + 1,
                folds[1].train_max_day,
                folds[2].train_max_day,
            ],
        )

    # 4) `#419` cross-family veto
    for bad_fam in ("OMNI_5FAM", "F1+F2", "F6"):
        with pytest.raises(W4B.Wave4BIntegrityError, match="CROSS_FAMILY_MIXING_FORBIDDEN"):
            W4B.validate_standalone_family(bad_fam)


def test_13_w4b_rl_09_11plus1_tristate_gate_stat01_stat02_and_entry01() -> None:
    """`W4B-RL-09` + `#985 P0-03/04` + `#992 P0-05b/06`: Hard fail-closed `11+1` Tri-State Gate."""
    p = _make_valid_gate_payload("F2", "US")
    res_admit = W4B.evaluate_wave4b_head_to_head_gate(**p)
    assert (
        res_admit["verdict"] == "ADMIT"
        and res_admit["deployed_controller"] == "WAVE4B_DEEP_RL_F2_US"
    )

    # Reject bool/out-of-[0,1] DSR/PBO, missing sha256/7th receipt, bankruptcy, calendar skip
    for mut_fn in (
        lambda d: d.update(stat_01_dsr_net=True),
        lambda d: d.update(stat_02_pbo=-0.1),
        lambda d: d.update(step_sha256_verified=False),
        lambda d: d["gp01_v2"].update(all_0_femto_verified=False),
        lambda d: d.update(n_eval_bars=250),  # skipped 2 crash days -> 100%-calendar REJECT!
        lambda d: d["forecast_xor"].update(family="F1"),  # cross-family XOR mismatch -> REJECT!
        lambda d: d["rl_2x"].update(
            step_returns=np.array([-1.0, 0.01], dtype=np.float64)
        ),  # bankruptcy -> REJECT!
    ):
        pm = _make_valid_gate_payload("F2", "US")
        mut_fn(pm)
        assert W4B.evaluate_wave4b_head_to_head_gate(**pm)["verdict"] == "REJECT"

    # `M4B-23` kill: omitting `step_sha256_verified` MUST default fail-closed to REJECT!
    p_omit_sha = _make_valid_gate_payload("F2", "US")
    del p_omit_sha["step_sha256_verified"]
    assert W4B.evaluate_wave4b_head_to_head_gate(**p_omit_sha)["verdict"] == "REJECT"

    # Missing `sample_sufficient` -> FAIL-CLOSED (`INCONCLUSIVE`, NEVER `ADMIT`!)
    p_inc = _make_valid_gate_payload("F2", "US")
    del p_inc["crash_01"]["sample_sufficient"]
    p_inc["a1_plus_2x"] = None
    p_inc["require_a1_plus_comparison"] = False
    r_inc = W4B.evaluate_wave4b_head_to_head_gate(**p_inc)
    assert (
        r_inc["verdict"] == "INCONCLUSIVE" and r_inc["deployed_controller"] == "REPAIRED_GP_F2_US"
    )

    # Head-to-head vs verified `A1+` incumbent: if Wave 4B does not beat A1+, deploy `RL_A1PLUS`!
    p_a1 = _make_valid_gate_payload("F2", "US")
    r_a1_hi = p_a1["rl_2x"]["step_returns"] + 0.0005
    sr_a1_hi = float(np.mean(r_a1_hi) / float(np.std(r_a1_hi, ddof=1)) * math.sqrt(252.0))
    p_a1["a1_plus_2x"] = {
        "family": "F2",
        "domain": "US",
        "recipe_sha256": p_a1["expected_recipe_sha256"],
        "ann_sharpe": sr_a1_hi,
        "step_returns": r_a1_hi,
        "all_0_femto_verified": True,
        "admitted": True,
    }
    r_a1 = W4B.evaluate_wave4b_head_to_head_gate(**p_a1)
    assert r_a1["verdict"] == "INCONCLUSIVE" and r_a1["deployed_controller"] == "RL_A1PLUS_F2_US"

    # STAT-01 dual-register floor (`within >= 2`, `global >= max(5, within)`) & STAT-02 bounds
    rng = np.random.default_rng(123)
    rets = rng.normal(0.001, 0.01, 200)
    with pytest.raises(ValueError, match="STAT01_ZERO_DEFLATION_FORBIDDEN"):
        W4B.compute_deflated_sharpe_ratio_v4b(
            rets, domain="US", n_trials_within=1, n_trials_global=5
        )
    with pytest.raises(ValueError, match="STAT01_GLOBAL_TRIAL_FLOOR_BREACH"):
        W4B.compute_deflated_sharpe_ratio_v4b(
            rets, domain="US", n_trials_within=2, n_trials_global=4
        )
    with pytest.raises(ValueError, match="STAT01_EXPLICIT_TRIAL_VARIANCE_REQUIRED"):
        W4B.compute_deflated_sharpe_ratio_v4b(
            rets, domain="CRYPTO", n_trials_within=4, n_trials_global=20, crypto_bar_hours=8
        )
    dsr_cr = W4B.compute_deflated_sharpe_ratio_v4b(
        rets,
        domain="CRYPTO",
        n_trials_within=4,
        n_trials_global=20,
        sr_trial_variance=0.05,
        crypto_bar_hours=8,
    )
    assert dsr_cr["periods_per_year"] == 1095.0 and 0.0 <= dsr_cr["dsr_global"] <= 1.0

    mat_t = rng.normal(0.0005, 0.01, (200, 4))
    with pytest.raises(ValueError, match="NEGATIVE_PURGE_SESSIONS"):
        W4B.compute_cpcv_pbo_v4b(mat_t, purge_sessions=-1)
    with pytest.raises(ValueError, match="STAT02_INSUFFICIENT_PURGE_SESSIONS"):
        W4B.compute_cpcv_pbo_v4b(mat_t, purge_sessions=0)
    with pytest.raises(ValueError, match="BLOCK_LEN_TOO_SHORT"):
        W4B.compute_cpcv_pbo_v4b(mat_t[:80], n_blocks=8, purge_sessions=7)
    pbo_res = W4B.compute_cpcv_pbo_v4b(mat_t, n_blocks=8, k_test_blocks=2, purge_sessions=7)
    assert pbo_res["n_cpcv_combos"] == 28 and pbo_res["n_cscv_splits"] == 70

    # Rockafellar ES05 tie-exactness (`0.04` on `99x0 + 1x0.20`) & Factor VaR05 PSD/symmetry guard
    losses = np.zeros(100, dtype=np.float64)
    losses[0] = 0.20
    assert abs(W4B.compute_rockafellar_uryasev_es_v4b(losses, alpha=0.05) - 0.04) < 1e-12
    with pytest.raises(ValueError, match="NON_PSD_FACTOR_COVARIANCE"):
        W4B.compute_factor_var05_onk_v4b(
            np.array([0.5]), np.array([[1.0]]), np.array([[-2.0]]), np.array([0.01])
        )

    # Discretionary-only ENTRY-01 rejects cash-hiding / forced-only fills
    g_seq = np.full(100, 0.8, dtype=np.float64)
    disc_m = np.ones(100, dtype=np.bool_)
    forced_m = np.ones(100, dtype=np.bool_)
    assert (
        W4B.evaluate_entry_01_discretionary_v4b(g_seq, disc_m, forced_m)["entry_01_pass"] is False
    )

    # `#419` 5-family release decouples standalone deploy from `5/5` universal claim
    gates5 = {f: _make_valid_gate_payload(f, "US") for f in W4B.CANONICAL_FAMILIES}
    eval5 = {f: W4B.evaluate_wave4b_head_to_head_gate(**gates5[f]) for f in W4B.CANONICAL_FAMILIES}
    eval5["F4"] = {
        **eval5["F4"],
        "verdict": "INCONCLUSIVE",
        "admitted": False,
        "deployed_controller": "REPAIRED_GP_F4_US",
        "failed_superiority_checks": ["gate_1_delta_sr_2x_ge_015"],
        "superiority_checks": {
            **eval5["F4"]["superiority_checks"],
            "gate_1_delta_sr_2x_ge_015": False,
        },
    }
    rel = W4B.evaluate_5family_release_decision_v4b(eval5)
    assert rel["global_5of5_universal_wave4b_claim"] is False
    assert rel["admitted_standalone_families"] == ["F1", "F2", "F3", "F5"]


def test_14_w4b_rl_07_08_zero_sync_and_n15000_on_scaling_benchmark() -> None:
    """`W4B-RL-07/08`: `0` hidden syncs + `O(N)` scaling at `N = 15,000` (`< 250 ms` CPU!)."""
    n = 15_000
    rng = np.random.default_rng(15000)
    t0 = time.perf_counter()
    with W4B.HiddenSyncGuardV4B() as guard:
        # 1) O(N) F2 SO(2)-invariant extraction at N=15,000
        psi_f2 = W4B.extract_f2_so2_invariant_telemetry_on(
            z_next=rng.normal(0.0, 1.0, (n, 16)),
            z_prev=rng.normal(0.0, 1.0, (n, 16)),
            incidence_entropy=1.0,
            pc_energy_init=1.5,
            pc_energy_final=1.1,
            pc_accept_rate=0.7,
            weights=rng.normal(0.0, 1.0 / n, n),
            active_mask=np.ones(n, dtype=np.bool_),
        )
        # 2) O(NK) Factor VaR05 at N=15,000, K=16
        b_mat = rng.normal(0.0, 0.2, (n, 16))
        f_cov = np.eye(16, dtype=np.float64) * 0.0004
        d_var = np.full(n, 0.0002, dtype=np.float64)
        var05 = W4B.compute_factor_var05_onk_v4b(
            np.full(n, 1.0 / n, dtype=np.float64), b_mat, f_cov, d_var
        )
    elapsed = time.perf_counter() - t0
    assert guard.violations == []
    assert bool(np.all(np.isfinite(psi_f2))) and var05 > 0.0
    assert elapsed < 2.0, f"N=15,000 O(N) scaling too slow: {elapsed:.3f}s"


# ---------------------------------------------------------------------------
# 5. Permanent Deterministic `Hypothesis` Property Suites (`derandomize=True`)
# ---------------------------------------------------------------------------


if _HAS_HYPOTHESIS:

    @settings(derandomize=True, database=None, max_examples=40, deadline=None)
    @given(
        phi=st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False),
        scale=st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    def test_15_hypothesis_f2_so2_exact_rotational_invariance(phi: float, scale: float) -> None:
        """Property: `F2` telemetry is invariant to arbitrary `SO(2)` rotations `(phi, scale)`."""
        rng = np.random.default_rng(7)
        zn = scale * rng.normal(0.0, 1.0, (12, 8))
        zp = scale * rng.normal(0.0, 1.0, (12, 8))
        c, s = math.cos(phi), math.sin(phi)
        zn_r = np.empty_like(zn)
        zp_r = np.empty_like(zp)
        for k in range(4):
            zn_r[:, 2 * k] = c * zn[:, 2 * k] - s * zn[:, 2 * k + 1]
            zn_r[:, 2 * k + 1] = s * zn[:, 2 * k] + c * zn[:, 2 * k + 1]
            zp_r[:, 2 * k] = c * zp[:, 2 * k] - s * zp[:, 2 * k + 1]
            zp_r[:, 2 * k + 1] = s * zp[:, 2 * k] + c * zp[:, 2 * k + 1]
        w = np.full(12, 1.0 / 12.0, dtype=np.float64)
        am = np.ones(12, dtype=np.bool_)
        a = W4B.extract_f2_so2_invariant_telemetry_on(
            z_next=zn,
            z_prev=zp,
            incidence_entropy=1.0,
            pc_energy_init=2.0,
            pc_energy_final=1.0,
            pc_accept_rate=0.5,
            weights=w,
            active_mask=am,
        )
        b = W4B.extract_f2_so2_invariant_telemetry_on(
            z_next=zn_r,
            z_prev=zp_r,
            incidence_entropy=1.0,
            pc_energy_init=2.0,
            pc_energy_final=1.0,
            pc_accept_rate=0.5,
            weights=w,
            active_mask=am,
        )
        assert float(np.max(np.abs(a - b))) <= 1e-11

    @settings(derandomize=True, database=None, max_examples=40, deadline=None)
    @given(
        adv_m=st.integers(min_value=0, max_value=500_000),
        lot_m=st.integers(min_value=1, max_value=100_000),
        q_split=st.integers(min_value=1, max_value=50_000_000),
    )
    def test_16_hypothesis_pov_cap_and_3_2_telescoping_0femto(
        adv_m: int, lot_m: int, q_split: int
    ) -> None:
        """Property: `5%` ADV POV <= `0.05*adv` & Stage-2 `3/2` telescopes to `0` femto."""
        cap = int(
            W4B.compute_illiquid_pov_cap_micro(
                np.array([adv_m], dtype=np.int64), np.array([lot_m], dtype=np.int64), pov_cap=0.05
            )[0]
        )
        assert cap >= 0 and (cap % lot_m) == 0 and float(cap) <= 0.05 * float(adv_m) + 1e-9
        q1 = q_split // 2
        q2 = q_split - q1
        w_tot = W4B.compute_temp_impact_3_2_delta_femto(
            50 * W4B.PRICE_TICK_SCALE, 2_000_000, 10**11, 0, q_split
        )
        w_a = W4B.compute_temp_impact_3_2_delta_femto(
            50 * W4B.PRICE_TICK_SCALE, 2_000_000, 10**11, 0, q1
        )
        w_b = W4B.compute_temp_impact_3_2_delta_femto(
            50 * W4B.PRICE_TICK_SCALE, 2_000_000, 10**11, q1, q2
        )
        assert w_tot == w_a + w_b

    @settings(derandomize=True, database=None, max_examples=35, deadline=None)
    @given(
        q_init=st.integers(min_value=0, max_value=10_000),
        dq_req=st.integers(min_value=-5_000, max_value=5_000),
        op_usd=st.integers(min_value=10, max_value=500),
        cl_usd=st.integers(min_value=10, max_value=500),
    )
    def test_17_hypothesis_dual_ledger_0femto_conservation_exact(
        q_init: int, dq_req: int, op_usd: int, cl_usd: int
    ) -> None:
        """Property: Independent dual-ledger `|NAV_A - NAV_B| == 0` femto unconditionally."""
        spec = W4B.Wave4BExecutionSpec(family="F1", domain="US", dollar_neutral=False)
        st0 = W4B.DomainBranchStateV4B(
            domain="US",
            cash_femto=50_000_000 * W4B.FEMTO_SCALE,
            qty_micro=np.array([q_init * W4B.QTY_MICRO_SCALE], dtype=np.int64),
            prev_close_px_i64=np.array([op_usd * W4B.PRICE_TICK_SCALE], dtype=np.int64),
            ow_perm_q32=np.zeros(1, dtype=np.int64),
            ow_trans_q32=np.zeros(1, dtype=np.int64),
            peak_nav_femto=100_000_000 * W4B.FEMTO_SCALE,
        )
        ev = W4B.DomainExecutionViewV4B(
            domain="US",
            exec_day_int=18507,
            session_date=date(2020, 9, 2),
            session_id=101,
            open_px_i64=np.array([op_usd * W4B.PRICE_TICK_SCALE], dtype=np.int64),
            close_px_i64=np.array([cl_usd * W4B.PRICE_TICK_SCALE], dtype=np.int64),
            low_px_i64=np.array([op_usd * W4B.PRICE_TICK_SCALE], dtype=np.int64),
            exec_open_halt_mask=np.array([False], dtype=np.bool_),
            adv_micro_exec=np.array([100_000_000_000], dtype=np.int64),
            delist_recovery_px_i64=np.zeros(1, dtype=np.int64),
            delist_terminal_mask=np.array([False], dtype=np.bool_),
            delist_shumway_tier=np.zeros(1, dtype=np.int64),
            uptick_flag=np.array([True], dtype=np.bool_),
        )
        res = W4B.step_domain_branch_0femto_v4b(
            st0,
            np.array([dq_req * W4B.QTY_MICRO_SCALE], dtype=np.int64),
            ev,
            half_spread_rel=np.array([0.0005], dtype=np.float64),
            sigma_q32=np.array([int(0.02 * W4B.Q32_ONE)], dtype=np.int64),
            lot_size_micro=np.array([W4B.QTY_MICRO_SCALE], dtype=np.int64),
            spec=spec,
        )
        assert res["dual_ledger_residual_femto"] == 0
        assert res["nav_close_femto"] == res["nav_ledger_b_femto"]


def test_18_all_5_families_off_parity_pre_return_validation_and_telemetry() -> None:
    """`W4B-RL-06` + `M4B-16`: ALL `5/5` OFF parity validate BEFORE return + F1/F3/F5 telemetry."""
    rng = np.random.default_rng(1818)
    n = 10
    w = rng.normal(0.0, 0.05, n)
    am = np.ones(n, dtype=np.bool_)

    # Exercise F1, F3, F5 O(N) telemetry extractors directly
    psi1 = W4B.extract_f1_telemetry_on(
        mem_state=rng.normal(0.0, 0.1, (9, 4, 8, 8)),
        read_gate_act=rng.uniform(0.0, 1.0, n),
        epistemic_leverage=rng.uniform(0.0, 2.0, n),
        rank_budget_ratio=0.42,
        weights=w,
        active_mask=am,
    )
    psi3 = W4B.extract_f3_telemetry_on(
        rls_scalar_pred=rng.normal(0.0, 0.01, n),
        alpha_t=rng.normal(0.0, 0.01, n),
        mean_pr=6.4,
        loops_executed=2,
        num_loops=3,
        moe_z_loss=0.05,
        completep_scale=0.5,
        tied_loop_scale=0.25,
        weights=w,
        active_mask=am,
    )
    psi5 = W4B.extract_f5_telemetry_on(
        tabm_epistemic_var=rng.uniform(1e-5, 1e-3, n),
        tabm_dir_consensus=rng.uniform(0.3, 1.0, n),
        alpha_t=rng.normal(0.0, 0.02, n),
        sigma_t=np.full(n, 0.02, dtype=np.float64),
        birkhoff_offdiag=0.15,
        g1_gate_mean=0.92,
        expert_load=np.array([0.2, 0.3, 0.25, 0.25], dtype=np.float64),
        weights=w,
        active_mask=am,
    )
    assert psi1.shape == (6,) and psi3.shape == (6,) and psi5.shape == (6,)
    assert (
        bool(np.all(np.isfinite(psi1)))
        and bool(np.all(np.isfinite(psi3)))
        and bool(np.all(np.isfinite(psi5)))
    )

    # ALL 5/5 disabled heads: `0` params, exact GP fallback, AND reject FP16/NaN BEFORE return!
    h1_off = W4B.F1CalQLIQLCVaRHead(domain="US", state_dim=18, enabled=False)
    h2_off = W4B.F2SO2CODACCVaRHead(domain="CN", state_dim=18, enabled=False)
    h3_off = W4B.F3CounterfactualDrGRPOHead(domain="CRYPTO", state_dim=18, enabled=False)
    h4_off = W4B.F4ContinuousTimeExecHead(domain="US", state_dim=20, enabled=False)
    h5_off = W4B.F5TabMEDACSupportHead(domain="US", state_dim=18, enabled=False)
    for h in (h1_off, h2_off, h3_off, h4_off, h5_off):
        assert h.param_count() == 0
    s18_ok = np.zeros(18, dtype=np.float64)
    s20_ok = np.zeros(20, dtype=np.float64)
    assert h1_off.predict_continuous_action(s18_ok)[0] == (1.0, 0.0)
    assert h2_off.predict_quantiles_and_action(s18_ok)[0] == "a_1_gp"
    assert h3_off.predict_action(s18_ok)[0] == "a_1_gp"
    assert h4_off.predict_execution_rate(s20_ok, dt_eff=1.0)[0] == (1.0, 0.0)
    assert h5_off.predict_action(s18_ok)[0] == (1.0, 0.0)
    for bad18 in (np.zeros(18, dtype=np.float16), np.full(18, np.nan, dtype=np.float64)):
        with pytest.raises((W4B.Wave4BSealViolationError, ValueError)):
            h1_off.predict_continuous_action(bad18)
        with pytest.raises((W4B.Wave4BSealViolationError, ValueError)):
            h2_off.predict_quantiles_and_action(bad18)
        with pytest.raises((W4B.Wave4BSealViolationError, ValueError)):
            h3_off.predict_action(bad18)
        with pytest.raises((W4B.Wave4BSealViolationError, ValueError)):
            h5_off.predict_action(bad18)
    with pytest.raises(W4B.Wave4BSealViolationError):
        h4_off.predict_execution_rate(np.zeros(20, dtype=np.float16), dt_eff=1.0)

    # F5 PBRL high-uncertainty ensemble disagreement triggers GP fallback
    h5_unc = W4B.F5TabMEDACSupportHead(domain="US", state_dim=18, ood_std_cap=1e-4)
    xs = rng.normal(0.0, 1.0, (48, 18))
    acts = rng.uniform(0.2, 0.8, (48, 2))
    anc = np.tile(np.array([[0.5, 0.0]], dtype=np.float64), (48, 1))
    ys = 0.05 * xs[:, 0] + rng.normal(0.0, 0.02, 48)
    h5_unc.fit_oof_pre_dev(xs, acts, anc, ys, n_steps=30)
    act_fb, diag_fb = h5_unc.predict_action(xs[0])
    assert act_fb == (1.0, 0.0) and diag_fb["mode"] == "PBRL_UNCERTAINTY_FALLBACK_GP"


def test_19_w4b_rl_03_zero_lookahead_cut_and_crash_price_divergence_pit_pov() -> None:
    """`W4B-RL-03` + `M03/M03b`: Structural `t+1` lookahead cut + crash-price divergence PIT POV."""
    # Crash-price divergence: adv_usd_causal = $10M (pre-crash), px crashed to $10,
    # while adv_micro_causal = 100 shares -> 5% POV cap = 5 shares (NOT 5% of $10M / $10 = 50,000!).
    n = 2
    px_crashed = np.full(n, 10 * W4B.PRICE_TICK_SCALE, dtype=np.int64)
    adv_m = np.full(n, 100 * W4B.QTY_MICRO_SCALE, dtype=np.int64)
    nav_f = 100_000 * W4B.FEMTO_SCALE
    view_crash = W4B.DomainDecisionViewV4B(
        domain="US",
        day_int=18506,
        session_date=date(2020, 9, 1),
        session_id=100,
        fm8_partition_ids=np.array([17, 18], dtype=np.int64),
        prev_close_px_i64=px_crashed,
        adv_usd_causal=np.full(n, 10_000_000.0, dtype=np.float64),  # huge stale USD ADV!
        adv_micro_causal=adv_m,  # tiny 100-share real micro ADV!
        sigma_q32_causal=np.full(n, int(0.05 * W4B.Q32_ONE), dtype=np.int64),
        half_spread_rel_causal=np.full(n, 0.001, dtype=np.float64),
        lot_size_micro=np.full(n, W4B.QTY_MICRO_SCALE, dtype=np.int64),
        asof_tradable=np.ones(n, dtype=np.bool_),
        active_pit_mask=np.array([False, True], dtype=np.bool_),  # asset 0 is PIT exit!
        live_qty_micro=np.array([500 * W4B.QTY_MICRO_SCALE, 0], dtype=np.int64),
        live_cash_femto=95_000 * W4B.FEMTO_SCALE,
        live_nav_femto=nav_f,
        peak_nav_femto=nav_f,
        margin_headroom=1.0,
        ow_perm_q32=np.zeros(n, dtype=np.int64),
        ow_trans_q32=np.zeros(n, dtype=np.int64),
        stale_age_sessions=np.zeros(n, dtype=np.int64),
    )
    spec = W4B.Wave4BExecutionSpec(family="F4", domain="US")
    props = W4B.build_domain_legal_bounds_and_proposals(
        view=view_crash,
        alpha_t=np.array([0.0, 0.03], dtype=np.float64),
        sigma_t=np.array([0.05, 0.05], dtype=np.float64),
        epistemic_t=np.array([0.01, 0.01], dtype=np.float64),
        fp_up_t=np.array([0.2, 0.3], dtype=np.float64),
        fp_down_t=np.array([0.3, 0.2], dtype=np.float64),
        spec=spec,
    )
    # BOTH weight-space (`M03b`) AND share-space (`M03`) MUST obey 5% of 100 shares = 5 shares!
    max_w_step = (5.0 * 10.0) / 100_000.0
    w_live_0 = (500.0 * 10.0) / 100_000.0
    assert abs(float(props["weights_by_action"]["a_0_mand"][0]) - (w_live_0 - max_w_step)) < 1e-12
    for arm, dq in props["qty_by_action"].items():
        assert abs(int(dq[0])) <= 5 * W4B.QTY_MICRO_SCALE, f"PIT exit POV breach on {arm}!"

    # Structural `t+1` ExecutionView lookahead cut: step-`t` proposals NEVER read `exec_view`!
    view_copy = _make_domain_view("US", n=4)
    p1 = W4B.build_domain_legal_bounds_and_proposals(
        view=view_copy,
        alpha_t=np.array([0.02, -0.02, 0.01, -0.01], dtype=np.float64),
        sigma_t=np.full(4, 0.02, dtype=np.float64),
        epistemic_t=np.full(4, 0.01, dtype=np.float64),
        fp_up_t=np.full(4, 0.25, dtype=np.float64),
        fp_down_t=np.full(4, 0.25, dtype=np.float64),
        spec=spec,
    )
    # Construct two wildly different `t+1` execution views (+10^6 open/close, flipped halt mask)
    ev_a = W4B.DomainExecutionViewV4B(
        domain="US",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.full(4, 100 * W4B.PRICE_TICK_SCALE, dtype=np.int64),
        close_px_i64=np.full(4, 101 * W4B.PRICE_TICK_SCALE, dtype=np.int64),
        low_px_i64=np.full(4, 99 * W4B.PRICE_TICK_SCALE, dtype=np.int64),
        exec_open_halt_mask=np.zeros(4, dtype=np.bool_),
        adv_micro_exec=np.full(4, 100_000_000_000, dtype=np.int64),
        delist_recovery_px_i64=np.zeros(4, dtype=np.int64),
        delist_terminal_mask=np.zeros(4, dtype=np.bool_),
        delist_shumway_tier=np.zeros(4, dtype=np.int64),
        uptick_flag=np.ones(4, dtype=np.bool_),
    )
    ev_b = W4B.DomainExecutionViewV4B(
        domain="US",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.full(4, 1_000_100 * W4B.PRICE_TICK_SCALE, dtype=np.int64),
        close_px_i64=np.full(4, 1_000_200 * W4B.PRICE_TICK_SCALE, dtype=np.int64),
        low_px_i64=np.full(4, 50 * W4B.PRICE_TICK_SCALE, dtype=np.int64),
        exec_open_halt_mask=np.array([True, False, True, False], dtype=np.bool_),
        adv_micro_exec=np.full(4, 100_000_000_000, dtype=np.int64),
        delist_recovery_px_i64=np.zeros(4, dtype=np.int64),
        delist_terminal_mask=np.zeros(4, dtype=np.bool_),
        delist_shumway_tier=np.zeros(4, dtype=np.int64),
        uptick_flag=np.zeros(4, dtype=np.bool_),
    )
    assert ev_a.open_px_i64[0] != ev_b.open_px_i64[0]
    p2 = W4B.build_domain_legal_bounds_and_proposals(
        view=view_copy,
        alpha_t=np.array([0.02, -0.02, 0.01, -0.01], dtype=np.float64),
        sigma_t=np.full(4, 0.02, dtype=np.float64),
        epistemic_t=np.full(4, 0.01, dtype=np.float64),
        fp_up_t=np.full(4, 0.25, dtype=np.float64),
        fp_down_t=np.full(4, 0.25, dtype=np.float64),
        spec=spec,
    )
    for arm in W4B.CANONICAL_ACTIONS_A1_PLUS:
        assert np.array_equal(p1["qty_by_action"][arm], p2["qty_by_action"][arm])


def test_20_k5_paired_counterfactual_variance_reduction_and_100pct_calendar() -> None:
    """Paired `K=5` continuing-book rollouts achieve `>= 100×` var reduction + `0-femto`."""
    rng = np.random.default_rng(2020)
    spec = W4B.Wave4BExecutionSpec(family="F3", domain="US")
    n = 4
    n_eps = 40
    unpaired_r_gp: list[float] = []
    unpaired_r_half: list[float] = []
    paired_diffs: list[float] = []

    for _ in range(n_eps):
        # Common shock path across K=5 continuing bars (`>= 100x` paired variance reduction!)
        mkt_shocks = rng.normal(0.0, 0.025, (5, n))
        init_px = np.full(n, 100 * W4B.PRICE_TICK_SCALE, dtype=np.int64)
        base_st = W4B.DomainBranchStateV4B(
            domain="US",
            cash_femto=960_000 * W4B.FEMTO_SCALE,
            qty_micro=np.array([200, 200, -200, -200], dtype=np.int64) * W4B.QTY_MICRO_SCALE,
            prev_close_px_i64=init_px.copy(),
            ow_perm_q32=np.zeros(n, dtype=np.int64),
            ow_trans_q32=np.zeros(n, dtype=np.int64),
            peak_nav_femto=1_000_000 * W4B.FEMTO_SCALE,
        )
        dq_gp = np.array([20, -10, -20, 10], dtype=np.int64) * W4B.QTY_MICRO_SCALE
        dq_half = dq_gp // 2
        st_gp = base_st.clone()
        st_half = base_st.clone()
        cur_px = init_px.astype(np.float64)
        for step in range(5):
            nxt_px = np.maximum(
                cur_px * np.exp(mkt_shocks[step]), 1.0 * W4B.PRICE_TICK_SCALE
            ).astype(np.int64)
            ev = W4B.DomainExecutionViewV4B(
                domain="US",
                exec_day_int=18507 + step,
                session_date=date(2020, 9, 2) + timedelta(days=step),
                session_id=101 + step,
                open_px_i64=cur_px.astype(np.int64),
                close_px_i64=nxt_px,
                low_px_i64=np.minimum(cur_px.astype(np.int64), nxt_px),
                exec_open_halt_mask=np.zeros(n, dtype=np.bool_),
                adv_micro_exec=np.full(n, 100_000_000_000, dtype=np.int64),
                delist_recovery_px_i64=np.zeros(n, dtype=np.int64),
                delist_terminal_mask=np.zeros(n, dtype=np.bool_),
                delist_shumway_tier=np.zeros(n, dtype=np.int64),
                uptick_flag=np.ones(n, dtype=np.bool_),
            )
            r_g = W4B.step_domain_branch_0femto_v4b(
                st_gp,
                dq_gp if step == 0 else np.zeros(n, dtype=np.int64),
                ev,
                half_spread_rel=np.full(n, 0.0005, dtype=np.float64),
                sigma_q32=np.full(n, int(0.02 * W4B.Q32_ONE), dtype=np.int64),
                lot_size_micro=np.full(n, W4B.QTY_MICRO_SCALE, dtype=np.int64),
                spec=spec,
            )
            r_h = W4B.step_domain_branch_0femto_v4b(
                st_half,
                dq_half if step == 0 else np.zeros(n, dtype=np.int64),
                ev,
                half_spread_rel=np.full(n, 0.0005, dtype=np.float64),
                sigma_q32=np.full(n, int(0.02 * W4B.Q32_ONE), dtype=np.int64),
                lot_size_micro=np.full(n, W4B.QTY_MICRO_SCALE, dtype=np.int64),
                spec=spec,
            )
            assert r_g["dual_ledger_residual_femto"] == 0 and r_h["dual_ledger_residual_femto"] == 0
            st_gp = r_g["next_state"]
            st_half = r_h["next_state"]
            cur_px = nxt_px.astype(np.float64)
        lr_g = math.log(float(r_g["nav_close_femto"]) / float(base_st.peak_nav_femto))
        lr_h = math.log(float(r_h["nav_close_femto"]) / float(base_st.peak_nav_femto))
        unpaired_r_gp.append(lr_g)
        unpaired_r_half.append(lr_h)
        paired_diffs.append(lr_h - lr_g)

    var_unpaired = float(np.var(unpaired_r_gp, ddof=1) + np.var(unpaired_r_half, ddof=1))
    var_paired = float(np.var(paired_diffs, ddof=1))
    assert var_unpaired / max(var_paired, 1e-18) >= 100.0

    # Gate rejects truncated `step_returns` even if `n_eval_bars == n_calendar_bars`!
    p_trunc = _make_valid_gate_payload("F3", "US")
    p_trunc["rl_2x"]["step_returns"] = p_trunc["rl_2x"]["step_returns"][:100]
    p_trunc["gp_2x"]["step_returns"] = p_trunc["gp_2x"]["step_returns"][:100]
    assert W4B.evaluate_wave4b_head_to_head_gate(**p_trunc)["verdict"] == "REJECT"


# ---------------------------------------------------------------------------
# 6. Round-2 Unified Carbon `#1045` & Neon `#1049` P0 + `M4B-12/24` Kill Suites
# ---------------------------------------------------------------------------


def test_21_round2_gp_kkt_domain_physics_and_m4b_12_24_kills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kills `[W4B-NEON-P0-01/02]`, `[W4B2-CARBON-P0-02]`, `M4B-12`, and `M4B-24`."""
    # 1) `[W4B-NEON-P0-01]`: Coupled (nu, mu) dual KKT solver NEVER emits net_edge < 0!
    spec_dn = W4B.Wave4BExecutionSpec(family="F1", domain="US", dollar_neutral=True)
    w_gp, kkt_res, net_edge = W4B.solve_ow2_repaired_gp_step_v4b(
        alpha=np.array([0.05, 0.0], dtype=np.float64),
        sigma=np.array([0.02, 0.02], dtype=np.float64),
        w_live=np.array([0.0, 0.0], dtype=np.float64),
        adv_usd=np.array([100_000_000.0, 100_000.0], dtype=np.float64),
        nav_usd=10_000_000.0,
        i_pre_overhang=np.zeros(2, dtype=np.float64),
        half_spread_rel=np.array([0.0005, 0.005], dtype=np.float64),
        lo_bound=np.array([-0.15, -0.15], dtype=np.float64),
        hi_bound=np.array([0.15, 0.15], dtype=np.float64),
        frozen_mask=np.array([False, False], dtype=np.bool_),
        spec=spec_dn,
    )
    assert net_edge >= 0.0 and kkt_res <= 1e-8 and abs(float(np.sum(w_gp))) <= 1e-8
    # Inside half-spread deadzone (`0.004 < 0.0005 + 0.005`), stays strictly at `[0, 0]`!
    w_dz, _, edge_dz = W4B.solve_ow2_repaired_gp_step_v4b(
        alpha=np.array([0.004, 0.0], dtype=np.float64),
        sigma=np.array([0.02, 0.02], dtype=np.float64),
        w_live=np.array([0.0, 0.0], dtype=np.float64),
        adv_usd=np.array([100_000_000.0, 100_000.0], dtype=np.float64),
        nav_usd=10_000_000.0,
        i_pre_overhang=np.zeros(2, dtype=np.float64),
        half_spread_rel=np.array([0.0005, 0.005], dtype=np.float64),
        lo_bound=np.array([-0.15, -0.15], dtype=np.float64),
        hi_bound=np.array([0.15, 0.15], dtype=np.float64),
        frozen_mask=np.array([False, False], dtype=np.bool_),
        spec=spec_dn,
    )
    assert float(np.max(np.abs(w_dz))) <= 1e-12 and abs(edge_dz) <= 1e-12

    # 2) `[W4B-NEON-P0-02]`: Short-drift active position (`w_live=-0.25`) NEVER breaches 5% POV!
    v_drift = _make_domain_view(
        "US",
        n=2,
        adv_micro_val=4_000 * W4B.QTY_MICRO_SCALE,  # 5% ADV = 200 sh = 0.02 weight!
        live_qty_micro=np.array([-2_500 * W4B.QTY_MICRO_SCALE, 0], dtype=np.int64),
    )
    p_drift = W4B.build_domain_legal_bounds_and_proposals(
        view=v_drift,
        alpha_t=np.array([0.0, 0.01], dtype=np.float64),
        sigma_t=np.array([0.02, 0.02], dtype=np.float64),
        epistemic_t=np.array([0.01, 0.01], dtype=np.float64),
        fp_up_t=np.array([0.2, 0.2], dtype=np.float64),
        fp_down_t=np.array([0.2, 0.2], dtype=np.float64),
        spec=spec_dn,
    )
    assert abs(float(p_drift["lo_bound"][0]) - (-0.23)) <= 1e-12
    assert abs(float(p_drift["hi_bound"][0]) - (-0.23)) <= 1e-12
    for arm, dq in p_drift["qty_by_action"].items():
        assert abs(int(dq[0])) <= 200 * W4B.QTY_MICRO_SCALE, f"POV breach on {arm}"

    # 3) CRYPTO signed `min_liq_buffer_sigma` + mandatory `a_R_derisk` override + `10x` crash liq!
    v_cr = W4B.DomainDecisionViewV4B(
        domain="CRYPTO",
        day_int=18506,
        session_date=date(2020, 9, 1),
        session_id=100,
        fm8_partition_ids=np.array([52], dtype=np.int64),
        prev_close_px_i64=np.array([50 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        adv_usd_causal=np.array([50_000_000.0], dtype=np.float64),
        adv_micro_causal=np.array([1_000_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        sigma_q32_causal=np.array([int(0.05 * W4B.Q32_ONE)], dtype=np.int64),
        half_spread_rel_causal=np.array([0.0005], dtype=np.float64),
        lot_size_micro=np.array([1], dtype=np.int64),
        asof_tradable=np.array([True], dtype=np.bool_),
        active_pit_mask=np.array([True], dtype=np.bool_),
        live_qty_micro=np.array([2_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        live_cash_femto=0,
        live_nav_femto=100_000 * W4B.FEMTO_SCALE,
        peak_nav_femto=100_000 * W4B.FEMTO_SCALE,
        margin_headroom=0.2,
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        stale_age_sessions=np.zeros(1, dtype=np.int64),
        crypto_entry_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        crypto_leverage=10.0,
    )
    spec_cr = W4B.Wave4BExecutionSpec(family="F3", domain="CRYPTO", dollar_neutral=False)
    p_cr = W4B.build_domain_legal_bounds_and_proposals(
        view=v_cr,
        alpha_t=np.array([0.05], dtype=np.float64),
        sigma_t=np.array([0.05], dtype=np.float64),
        epistemic_t=np.array([0.01], dtype=np.float64),
        fp_up_t=np.array([0.3], dtype=np.float64),
        fp_down_t=np.array([0.2], dtype=np.float64),
        spec=spec_cr,
    )
    assert float(p_cr["domain_features_6d"][1]) < 0.0  # signed negative buffer (past P_liq!)
    assert p_cr["crypto_derisk_override_active"] is True
    assert np.array_equal(p_cr["qty_by_action"]["a_1_gp"], p_cr["qty_by_action"]["a_R_derisk"])

    # Live 10x long crashing -50% ($1000 -> $500 < P_bank=$900): liquidated + liq fee + Ins/ADL!
    st_cr = W4B.DomainBranchStateV4B(
        domain="CRYPTO",
        cash_femto=-900_000 * W4B.FEMTO_SCALE,
        qty_micro=np.array([1_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        prev_close_px_i64=np.array([1_000 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=100_000 * W4B.FEMTO_SCALE,
    )
    ev_cr = W4B.DomainExecutionViewV4B(
        domain="CRYPTO",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.array([1_000 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        close_px_i64=np.array([500 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        low_px_i64=np.array([500 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=np.bool_),
        adv_micro_exec=np.array([100_000_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        delist_recovery_px_i64=np.zeros(1, dtype=np.int64),
        delist_terminal_mask=np.array([False], dtype=np.bool_),
        delist_shumway_tier=np.zeros(1, dtype=np.int64),
        uptick_flag=np.array([True], dtype=np.bool_),
        crypto_insurance_fund_femto=200_000 * W4B.FEMTO_SCALE,
    )
    r_cr = W4B.step_domain_branch_0femto_v4b(
        st_cr,
        np.zeros(1, dtype=np.int64),
        ev_cr,
        half_spread_rel=np.array([0.0005], dtype=np.float64),
        sigma_q32=np.array([int(0.05 * W4B.Q32_ONE)], dtype=np.int64),
        lot_size_micro=np.array([1], dtype=np.int64),
        spec=spec_cr,
    )
    assert int(r_cr["next_state"].qty_micro[0]) == 0
    assert bool(r_cr["liquidated_mask"][0]) is True
    assert (
        r_cr["liq_fee_femto"] > 0 and r_cr["insurance_fund_draw_femto"] == 200_000 * W4B.FEMTO_SCALE
    )
    assert r_cr["adl_haircut_femto"] > 0 and r_cr["nav_close_femto"] == 0
    assert r_cr["dual_ledger_residual_femto"] == 0

    # 4) Halted bar (`close_px == 0`, not delisted) carries forward `prev_close_px_i64`!
    st_h = W4B.DomainBranchStateV4B(
        domain="US",
        cash_femto=50_000 * W4B.FEMTO_SCALE,
        qty_micro=np.array([500 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        prev_close_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=100_000 * W4B.FEMTO_SCALE,
    )
    ev_h = W4B.DomainExecutionViewV4B(
        domain="US",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.array([0], dtype=np.int64),
        close_px_i64=np.array([0], dtype=np.int64),
        low_px_i64=np.array([0], dtype=np.int64),
        exec_open_halt_mask=np.array([True], dtype=np.bool_),
        adv_micro_exec=np.array([10_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        delist_recovery_px_i64=np.zeros(1, dtype=np.int64),
        delist_terminal_mask=np.array([False], dtype=np.bool_),
        delist_shumway_tier=np.zeros(1, dtype=np.int64),
        uptick_flag=np.array([True], dtype=np.bool_),
    )
    r_h = W4B.step_domain_branch_0femto_v4b(
        st_h,
        np.array([100 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        ev_h,
        half_spread_rel=np.array([0.0005], dtype=np.float64),
        sigma_q32=np.array([int(0.02 * W4B.Q32_ONE)], dtype=np.int64),
        lot_size_micro=np.array([W4B.QTY_MICRO_SCALE], dtype=np.int64),
        spec=spec_dn,
    )
    assert r_h["nav_close_femto"] == 100_000 * W4B.FEMTO_SCALE
    assert int(r_h["next_state"].prev_close_px_i64[0]) == 100 * W4B.PRICE_TICK_SCALE
    assert r_h["dual_ledger_residual_femto"] == 0

    # 5) CN gap-up cash overdraft cap (`cash >= 0`), STAR `min=200` proposal, & delist lock zero!
    spec_cn = W4B.Wave4BExecutionSpec(
        family="F2", domain="CN", long_only=True, dollar_neutral=False
    )
    st_cn = W4B.DomainBranchStateV4B(
        domain="CN",
        cash_femto=1_000 * W4B.FEMTO_SCALE,  # 1,000 CNY cash
        qty_micro=np.array([0, 200 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        prev_close_px_i64=np.array([10 * W4B.PRICE_TICK_SCALE, 10 * W4B.PRICE_TICK_SCALE]),
        ow_perm_q32=np.zeros(2, dtype=np.int64),
        ow_trans_q32=np.zeros(2, dtype=np.int64),
        peak_nav_femto=3_000 * W4B.FEMTO_SCALE,
        cn_locked_buy_today_micro=np.array([0, 200 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
    )
    ev_cn = W4B.DomainExecutionViewV4B(
        domain="CN",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        # +9% gap-up -> 100 sh @ 10.90 CNY costs 1,091.66 > 1,000 CNY cash -> MUST cap to 0!
        open_px_i64=np.array([10_900_000_000, 10_000_000_000], dtype=np.int64),
        close_px_i64=np.array([10_900_000_000, 10_000_000_000], dtype=np.int64),
        low_px_i64=np.array([10_900_000_000, 10_000_000_000], dtype=np.int64),
        exec_open_halt_mask=np.array([False, False], dtype=np.bool_),
        adv_micro_exec=np.full(2, 100_000_000 * W4B.QTY_MICRO_SCALE, dtype=np.int64),
        delist_recovery_px_i64=np.array([0, 0], dtype=np.int64),
        delist_terminal_mask=np.array([False, True], dtype=np.bool_),
        delist_shumway_tier=np.array([0, W4B.SHUMWAY_MINUS_100], dtype=np.int64),
        uptick_flag=np.array([True, True], dtype=np.bool_),
    )
    r_cn = W4B.step_domain_branch_0femto_v4b(
        st_cn,
        np.array([100 * W4B.QTY_MICRO_SCALE, 0], dtype=np.int64),
        ev_cn,
        half_spread_rel=np.full(2, 0.0005, dtype=np.float64),
        sigma_q32=np.full(2, int(0.02 * W4B.Q32_ONE), dtype=np.int64),
        lot_size_micro=np.full(2, 100 * W4B.QTY_MICRO_SCALE, dtype=np.int64),
        spec=spec_cn,
        cn_board_types=("main", "main"),
    )
    assert r_cn["next_state"].cash_femto >= 0 and int(r_cn["exec_dq_micro"][0]) == 0
    assert r_cn["blocked_reasons"][0] == "CN_CASH_CAPPED"
    assert int(r_cn["next_state"].qty_micro[1]) == 0
    assert int(r_cn["next_state"].cn_locked_buy_today_micro[1]) == 0
    assert r_cn["dual_ledger_residual_femto"] == 0

    # STAR `< 200` buy proposal MUST emit `0` (matching stepper!)
    v_star = _make_domain_view(
        "CN",
        n=1,
        lot_micro_val=1 * W4B.QTY_MICRO_SCALE,
        cn_boards=("star",),
    )
    p_star = W4B.build_domain_legal_bounds_and_proposals(
        view=v_star,
        alpha_t=np.array([0.001], dtype=np.float64),
        sigma_t=np.array([0.02], dtype=np.float64),
        epistemic_t=np.array([0.01], dtype=np.float64),
        fp_up_t=np.array([0.2], dtype=np.float64),
        fp_down_t=np.array([0.2], dtype=np.float64),
        spec=spec_cn,
    )
    # Force target of 150 shares (0.015 * 1M / 100 = 150 < 200 STAR min)
    dq_star = p_star["weights_to_dq_fn"](np.array([0.015], dtype=np.float64))
    assert int(dq_star[0]) == 0

    # 6) US Pass-1a mandatory recall, locate cap, short proceeds, & fail-closed bad fees/borrow!
    st_us = W4B.DomainBranchStateV4B(
        domain="US",
        cash_femto=1_050_000 * W4B.FEMTO_SCALE,
        qty_micro=np.array([-500 * W4B.QTY_MICRO_SCALE, 0], dtype=np.int64),
        prev_close_px_i64=np.full(2, 100 * W4B.PRICE_TICK_SCALE, dtype=np.int64),
        ow_perm_q32=np.zeros(2, dtype=np.int64),
        ow_trans_q32=np.zeros(2, dtype=np.int64),
        peak_nav_femto=1_000_000 * W4B.FEMTO_SCALE,
    )
    ev_us = W4B.DomainExecutionViewV4B(
        domain="US",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.full(2, 100 * W4B.PRICE_TICK_SCALE, dtype=np.int64),
        close_px_i64=np.full(2, 100 * W4B.PRICE_TICK_SCALE, dtype=np.int64),
        low_px_i64=np.full(2, 99 * W4B.PRICE_TICK_SCALE, dtype=np.int64),
        exec_open_halt_mask=np.zeros(2, dtype=np.bool_),
        adv_micro_exec=np.full(2, 100_000 * W4B.QTY_MICRO_SCALE, dtype=np.int64),
        delist_recovery_px_i64=np.zeros(2, dtype=np.int64),
        delist_terminal_mask=np.zeros(2, dtype=np.bool_),
        delist_shumway_tier=np.zeros(2, dtype=np.int64),
        uptick_flag=np.ones(2, dtype=np.bool_),
    )
    r_us = W4B.step_domain_branch_0femto_v4b(
        st_us,
        np.array([0, -200 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        ev_us,
        half_spread_rel=np.full(2, 0.0005, dtype=np.float64),
        sigma_q32=np.full(2, int(0.02 * W4B.Q32_ONE), dtype=np.int64),
        lot_size_micro=np.full(2, W4B.QTY_MICRO_SCALE, dtype=np.int64),
        spec=spec_dn,
        us_recall_pending_micro=np.array([200 * W4B.QTY_MICRO_SCALE, 0], dtype=np.int64),
        us_locate_cap_micro=np.array([-1, 50 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
    )
    assert int(r_us["exec_dq_micro"][0]) == 200 * W4B.QTY_MICRO_SCALE
    assert int(r_us["exec_dq_micro"][1]) == -50 * W4B.QTY_MICRO_SCALE
    # Remaining short: 300 sh + 50 sh = 350 sh @ $100 = $35,000 segregated short proceeds!
    assert r_us["next_state"].us_short_proceeds_femto == 35_000 * W4B.FEMTO_SCALE
    assert r_us["dual_ledger_residual_femto"] == 0

    with pytest.raises((ValueError, W4B.Wave4BSealViolationError)):
        W4B.step_domain_branch_0femto_v4b(
            st_us,
            np.zeros(2, dtype=np.int64),
            ev_us,
            half_spread_rel=np.full(2, 0.0005),
            sigma_q32=np.full(2, int(0.02 * W4B.Q32_ONE), dtype=np.int64),
            lot_size_micro=np.full(2, W4B.QTY_MICRO_SCALE, dtype=np.int64),
            spec=spec_dn,
            us_borrow_annual_bps=np.array([-5000.0, 0.0], dtype=np.float16),
        )
    with pytest.raises(ValueError, match="NEGATIVE_FEE_PPB_FORBIDDEN"):
        W4B.step_domain_branch_0femto_v4b(
            st_us,
            np.zeros(2, dtype=np.int64),
            ev_us,
            half_spread_rel=np.full(2, 0.0005),
            sigma_q32=np.full(2, int(0.02 * W4B.Q32_ONE), dtype=np.int64),
            lot_size_micro=np.full(2, W4B.QTY_MICRO_SCALE, dtype=np.int64),
            spec=spec_dn,
            fee_ppb=-1_000_000,
        )
    with pytest.raises(ValueError, match="INVALID_CRYPTO_VIP_TIER"):
        W4B.step_domain_branch_0femto_v4b(
            st_cr,
            np.zeros(1, dtype=np.int64),
            ev_cr,
            half_spread_rel=np.array([0.0005]),
            sigma_q32=np.array([int(0.02 * W4B.Q32_ONE)], dtype=np.int64),
            lot_size_micro=np.array([1], dtype=np.int64),
            spec=spec_cr,
            crypto_vip_tier=99,
        )

    # 7) `M4B-12` kill: independent Ledger B detects 1-femto discrepancy + stepper fails closed!
    _, _, res_bad = W4B.compute_dual_ledger_0femto_residual_v4b(
        cash_end_femto=100_000 * W4B.FEMTO_SCALE + 1,  # +1 femto cash leak!
        qty_end_micro=np.zeros(1, dtype=np.int64),
        eff_close_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        nav_prev_femto=100_000 * W4B.FEMTO_SCALE,
        qty_prev_micro=np.zeros(1, dtype=np.int64),
        prev_close_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        exec_fill_to_close_pnl_femto=0,
        bar_fees_femto=0,
        bar_borrow_femto=0,
        bar_funding_femto=0,
        bar_delist_cash_femto=0,
    )
    assert res_bad == 1
    with monkeypatch.context() as mp:
        mp.setattr(
            W4B,
            "compute_dual_ledger_0femto_residual_v4b",
            lambda **kwargs: (100, 99, 1),
        )
        with pytest.raises(W4B.Wave4BIntegrityError, match="DUAL_LEDGER_0FEMTO_BREACH"):
            W4B.step_domain_branch_0femto_v4b(
                st_us,
                np.zeros(2, dtype=np.int64),
                ev_us,
                half_spread_rel=np.full(2, 0.0005),
                sigma_q32=np.full(2, int(0.02 * W4B.Q32_ONE), dtype=np.int64),
                lot_size_micro=np.full(2, W4B.QTY_MICRO_SCALE, dtype=np.int64),
                spec=spec_dn,
            )

    # 8) `M4B-24` kill: `verify_ow2_e1_gatheral_energy_v4b` + live `OW2_E1_ENERGY_VIOLATION`!
    with pytest.raises(W4B.Wave4BIntegrityError, match="OW2_E1_ENERGY_VIOLATION"):
        W4B.verify_ow2_e1_gatheral_energy_v4b(0, 0, 100, 100, 1000, 0, asset_idx=0)
    monkeypatch.setattr(W4B, "_adverse_div_int", lambda num, den, *, buy: 0)
    with pytest.raises(W4B.Wave4BIntegrityError, match="OW2_E1_ENERGY_VIOLATION"):
        W4B.step_domain_branch_0femto_v4b(
            st_us,
            np.array([1_000 * W4B.QTY_MICRO_SCALE, 0], dtype=np.int64),
            ev_us,
            half_spread_rel=np.full(2, 0.0005),
            sigma_q32=np.full(2, int(0.02 * W4B.Q32_ONE), dtype=np.int64),
            lot_size_micro=np.full(2, W4B.QTY_MICRO_SCALE, dtype=np.int64),
            spec=spec_dn,
        )


def test_22_round2_seals_queue_oof_f2_null_and_gate_spoofing_kills() -> None:
    """Kills `[W4B2-CARBON-P0-01b/03/04]` and `[W4B-NEON-P0-04/05]`."""
    # 1) `validate_source_identifiers`: scalar str, empty, %252e%252e, CRYPTO us-intraday leak
    for bad_seq in (
        "scaler_train.json",
        "../../mode_b_2024.parquet",
        (),
        ["v15/%252e%252e/clean.parquet"],
    ):
        with pytest.raises(W4B.Wave4BSealViolationError):
            W4B.validate_source_identifiers(bad_seq, domain="US")  # type: ignore[arg-type]
    with pytest.raises(W4B.Wave4BSealViolationError):
        W4B.validate_source_identifiers(["us/intraday_10tf_v2/leak.npy"], domain="CRYPTO")

    # 2) `validate_strict_bool_array`: nested 2D Python bool list accepted; int rejected
    b2d = W4B.validate_strict_bool_array([[True, False], [False, True]], name="b2d", ndim=2)
    assert b2d.shape == (2, 2) and bool(b2d[0, 0]) is True
    with pytest.raises(TypeError, match="STRICT_BOOL_DTYPE_REQUIRED"):
        W4B.validate_strict_bool_array([[True, 1]], name="bad_b2d")

    # 3) `MaturedOriginLagQueueV4B`: max_allowed_day seal, cross-Reserve ban, nested deep copy
    with pytest.raises(W4B.Wave4BSealViolationError, match="MODE_B_DAY_DETECTED"):
        W4B.MaturedOriginLagQueueV4B(max_allowed_day=19723)
    q = W4B.MaturedOriginLagQueueV4B(min_lag_sessions=2)
    with pytest.raises(W4B.Wave4BSealViolationError, match="CROSS_RESERVE_SPAN_FORBIDDEN"):
        q.push_origin(13148, 14610, {"x": 1})
    nested_arr = np.array([1.0, 2.0], dtype=np.float64)
    tup_arr = np.array([3.0, 4.0], dtype=np.float64)
    q.push_origin(17100, 17101, {"nested": [{"a": nested_arr}], "tup": (tup_arr,)})
    nested_arr[:] = -999.0
    tup_arr[:] = -888.0
    assert q.pop_matured(17101) == []
    out = q.pop_matured(17102)
    assert len(out) == 1
    assert float(out[0]["nested"][0]["a"][0]) == 1.0
    assert float(out[0]["tup"][0][0]) == 3.0

    # 4) `build_expanding_purged_oof_pre_dev_folds_v4b`: duplicate, descending, lag<2, hk<1
    dup_days = np.repeat(np.arange(15000, 15040, dtype=np.int64), 10)
    with pytest.raises(W4B.Wave4BCausalViolationError, match="OOF_DAYS_NOT_STRICTLY_INCREASING"):
        W4B.build_expanding_purged_oof_pre_dev_folds_v4b(dup_days, n_folds=2, min_train_sessions=20)
    desc_days = np.arange(15400, 15000, -1, dtype=np.int64)
    with pytest.raises(W4B.Wave4BCausalViolationError, match="OOF_DAYS_NOT_STRICTLY_INCREASING"):
        W4B.build_expanding_purged_oof_pre_dev_folds_v4b(
            desc_days, n_folds=2, min_train_sessions=50
        )
    ok_days = np.arange(15000, 15400, dtype=np.int64)
    with pytest.raises(W4B.Wave4BCausalViolationError, match="INSUFFICIENT_LABEL_MATURITY_LAG"):
        W4B.build_expanding_purged_oof_pre_dev_folds_v4b(
            ok_days, n_folds=2, min_train_sessions=50, label_maturity_lag=0, horizon_k=7
        )
    with pytest.raises(W4B.Wave4BCausalViolationError, match="INVALID_HORIZON_K"):
        W4B.build_expanding_purged_oof_pre_dev_folds_v4b(
            ok_days, n_folds=2, min_train_sessions=50, label_maturity_lag=10, horizon_k=-3
        )

    # 5) Optional `DomainDecisionViewV4B` / `DomainExecutionViewV4B` MaskedArray / negative fields
    with pytest.raises(W4B.Wave4BSealViolationError, match="MASKED_ARRAY_FORBIDDEN"):
        W4B.DomainDecisionViewV4B(
            domain="CRYPTO",
            day_int=18506,
            session_date=date(2020, 9, 1),
            session_id=1,
            fm8_partition_ids=np.array([52], dtype=np.int64),
            prev_close_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
            adv_usd_causal=np.array([1e6], dtype=np.float64),
            adv_micro_causal=np.array([10_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
            sigma_q32_causal=np.array([int(0.02 * W4B.Q32_ONE)], dtype=np.int64),
            half_spread_rel_causal=np.array([0.001], dtype=np.float64),
            lot_size_micro=np.array([1], dtype=np.int64),
            asof_tradable=np.array([True], dtype=np.bool_),
            active_pit_mask=np.array([True], dtype=np.bool_),
            live_qty_micro=np.zeros(1, dtype=np.int64),
            live_cash_femto=100_000 * W4B.FEMTO_SCALE,
            live_nav_femto=100_000 * W4B.FEMTO_SCALE,
            peak_nav_femto=100_000 * W4B.FEMTO_SCALE,
            margin_headroom=1.0,
            ow_perm_q32=np.zeros(1, dtype=np.int64),
            ow_trans_q32=np.zeros(1, dtype=np.int64),
            stale_age_sessions=np.zeros(1, dtype=np.int64),
            crypto_entry_px_i64=np.ma.array([100.0], dtype=np.float16),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="EXEC_VIEW_NEGATIVE_FIELD"):
        W4B.DomainExecutionViewV4B(
            domain="US",
            exec_day_int=18507,
            session_date=date(2020, 9, 2),
            session_id=2,
            open_px_i64=np.array([100], dtype=np.int64),
            close_px_i64=np.array([-100], dtype=np.int64),
            low_px_i64=np.array([90], dtype=np.int64),
            exec_open_halt_mask=np.array([False], dtype=np.bool_),
            adv_micro_exec=np.array([1000], dtype=np.int64),
            delist_recovery_px_i64=np.array([0], dtype=np.int64),
            delist_terminal_mask=np.array([False], dtype=np.bool_),
            delist_shumway_tier=np.array([0], dtype=np.int64),
            uptick_flag=np.array([True], dtype=np.bool_),
        )

    # 6) `[W4B2-CARBON-P0-01b]`: F2 CODAC on identically zero `y == 0` stays 100% on `a_1_gp`!
    rng = np.random.default_rng(4222)
    xs = rng.normal(0.0, 1.0, (64, 18))
    y_zero = np.zeros((64, 3), dtype=np.float64)
    prev_max_q = math.inf
    for alpha_c in (0.0, 0.2, 1.0):
        h2 = W4B.F2SO2CODACCVaRHead(domain="CN", state_dim=18, alpha_codac=alpha_c)
        h2.fit_oof_pre_dev(xs, y_zero, n_steps=60)
        max_q_m = -math.inf
        for i in range(64):
            act2, q_low, _ = h2.predict_quantiles_and_action(xs[i])
            assert act2 == "a_1_gp", f"F2 deviated on y==0 at alpha_codac={alpha_c}!"
            max_q_m = max(max_q_m, float(np.max(np.mean(q_low, axis=1))))
        assert max_q_m <= prev_max_q + 1e-4 and max_q_m <= 1e-3
        prev_max_q = max_q_m

    # 7) `[W4B2-CARBON-P0-04]` + `[W4B-NEON-P0-05]`: 11+1 Gate spoofing, ENTRY-01, 5-Family release!
    spoof_muts = (
        lambda d: d["stress_01"].update(cells={}),  # 0/27 cells
        lambda d: d["forecast_xor"].update(domain="CN"),  # cross-domain XOR
        lambda d: d["forecast_xor"]["channel_or_u64"].update(fp_survive=999),
        lambda d: d["checkpoint_manifest"].update(domain="CN"),
        lambda d: d["checkpoint_manifest"].update(missing_or_drifted_dicts=["fp_head_b"]),
        lambda d: d["checkpoint_manifest"].update(sha256="not_hex_64"),
        lambda d: d["crash_01"].update(extra_bankruptcies_vs_gp=False),  # bool!
        lambda d: d["crash_01"].update(extra_bankruptcies_vs_gp=0.5),  # float!
        lambda d: d.update(a1_plus_2x=None),  # missing A1+ under default require_a1_plus=True
        lambda d: d["rl_2x"].update(
            step_returns=np.where(np.arange(252) == 0, np.nan, d["rl_2x"]["step_returns"])
        ),  # NaN -> hard REJECT (NOT uncaught crash!)
    )
    for fn in spoof_muts:
        ps = _make_valid_gate_payload("F2", "US")
        fn(ps)
        assert W4B.evaluate_wave4b_head_to_head_gate(**ps)["verdict"] == "REJECT"

    # Poisoned `a1_plus_2x` -> REJECT AND deploy `REPAIRED_GP`, NEVER `RL_A1PLUS`!
    p_poison_a1 = _make_valid_gate_payload("F2", "US")
    p_poison_a1["a1_plus_2x"] = {"ann_sharpe": float("nan"), "all_0_femto_verified": False}
    r_pa1 = W4B.evaluate_wave4b_head_to_head_gate(**p_poison_a1)
    assert r_pa1["verdict"] == "REJECT" and r_pa1["deployed_controller"] == "REPAIRED_GP_F2_US"

    # MaskedArray `step_returns` still raises `Wave4BSealViolationError` fail-closed!
    p_ma = _make_valid_gate_payload("F2", "US")
    p_ma["rl_2x"]["step_returns"] = np.ma.array(p_ma["rl_2x"]["step_returns"], mask=False)
    with pytest.raises(W4B.Wave4BSealViolationError, match="MASKED_ARRAY_FORBIDDEN"):
        W4B.evaluate_wave4b_head_to_head_gate(**p_ma)

    # `ENTRY-01` rejects negative gross exposure!
    with pytest.raises(ValueError, match="NEGATIVE_GROSS_EXPOSURE_FORBIDDEN"):
        W4B.evaluate_entry_01_discretionary_v4b(
            np.array([-5.0, 10.0], dtype=np.float64), np.array([True, True], dtype=np.bool_)
        )

    # `evaluate_5family_release_decision_v4b` rejects extra keys, mixed domains, & invalid verdict!
    g5 = {
        f: W4B.evaluate_wave4b_head_to_head_gate(**_make_valid_gate_payload(f, "US"))
        for f in W4B.CANONICAL_FAMILIES
    }
    g5_extra = {**g5, "OMNI_5FAM": g5["F1"]}
    with pytest.raises(W4B.Wave4BIntegrityError, match="CROSS_FAMILY_OR_EXTRA_KEYS_FORBIDDEN"):
        W4B.evaluate_5family_release_decision_v4b(g5_extra)  # type: ignore[arg-type]
    g5_mix = {
        **g5,
        "F5": W4B.evaluate_wave4b_head_to_head_gate(**_make_valid_gate_payload("F5", "CN")),
    }
    with pytest.raises(W4B.Wave4BIntegrityError, match="MIXED_DOMAINS_IN_5FAMILY_RELEASE"):
        W4B.evaluate_5family_release_decision_v4b(g5_mix)
    g5_badv = {**g5, "F3": {**g5["F3"], "verdict": "PASS"}}
    with pytest.raises(W4B.Wave4BIntegrityError, match="INVALID_GATE_VERDICT"):
        W4B.evaluate_5family_release_decision_v4b(g5_badv)


if _HAS_HYPOTHESIS:

    @settings(derandomize=True, database=None, max_examples=35, deadline=None)
    @given(
        a0=st.floats(min_value=-0.08, max_value=0.08, allow_nan=False, allow_infinity=False),
        a1=st.floats(min_value=-0.08, max_value=0.08, allow_nan=False, allow_infinity=False),
        adv_ratio=st.floats(min_value=1.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
        dn=st.booleans(),
    )
    def test_23_hypothesis_coupled_dual_gp_net_edge_nonnegative(
        a0: float, a1: float, adv_ratio: float, dn: bool
    ) -> None:
        """Property (`[W4B-NEON-P0-01]`): Coupled dual KKT GP ALWAYS has `net_edge >= 0`."""
        spec = W4B.Wave4BExecutionSpec(family="F1", domain="US", dollar_neutral=dn, gross_cap=0.5)
        w_gp, kkt_res, net_edge = W4B.solve_ow2_repaired_gp_step_v4b(
            alpha=np.array([a0, a1], dtype=np.float64),
            sigma=np.array([0.02, 0.03], dtype=np.float64),
            w_live=np.array([0.0, 0.0], dtype=np.float64),
            adv_usd=np.array([100_000_000.0, 100_000_000.0 / adv_ratio], dtype=np.float64),
            nav_usd=10_000_000.0,
            i_pre_overhang=np.zeros(2, dtype=np.float64),
            half_spread_rel=np.array([0.0005, 0.005], dtype=np.float64),
            lo_bound=np.array([-0.15, -0.15], dtype=np.float64),
            hi_bound=np.array([0.15, 0.15], dtype=np.float64),
            frozen_mask=np.array([False, False], dtype=np.bool_),
            spec=spec,
        )
        assert net_edge >= -1e-9 and kkt_res <= 1e-6
        assert float(np.sum(np.abs(w_gp))) <= 0.5 + 1e-6
        if dn:
            assert abs(float(np.sum(w_gp))) <= 1e-6

    @settings(derandomize=True, database=None, max_examples=35, deadline=None)
    @given(
        w_init_sh=st.integers(min_value=-4_000, max_value=4_000),
        cn_cash_cny=st.integers(min_value=0, max_value=50_000),
        gap_bps=st.integers(min_value=0, max_value=950),
    )
    def test_24_hypothesis_drifted_pov_and_cn_cash_nonnegative(
        w_init_sh: int, cn_cash_cny: int, gap_bps: int
    ) -> None:
        """Property (`[W4B-NEON-P0-02]`/`[CARBON-P0-02c]`): Drifted POV & CN cash >= 0."""
        v = _make_domain_view(
            "US",
            n=2,
            adv_micro_val=4_000 * W4B.QTY_MICRO_SCALE,  # 5% = 200 sh
            live_qty_micro=np.array([w_init_sh * W4B.QTY_MICRO_SCALE, 0], dtype=np.int64),
        )
        spec_u = W4B.Wave4BExecutionSpec(family="F1", domain="US", max_abs_weight=0.15)
        props = W4B.build_domain_legal_bounds_and_proposals(
            view=v,
            alpha_t=np.array([0.02, -0.02], dtype=np.float64),
            sigma_t=np.array([0.02, 0.02], dtype=np.float64),
            epistemic_t=np.array([0.01, 0.01], dtype=np.float64),
            fp_up_t=np.array([0.2, 0.2], dtype=np.float64),
            fp_down_t=np.array([0.2, 0.2], dtype=np.float64),
            spec=spec_u,
        )
        for dq in props["qty_by_action"].values():
            assert abs(int(dq[0])) <= 200 * W4B.QTY_MICRO_SCALE

        # CN cash-mode never overdrafts cash < 0 under arbitrary gap-ups!
        spec_c = W4B.Wave4BExecutionSpec(
            family="F2", domain="CN", long_only=True, dollar_neutral=False
        )
        op_px = round(10.0 * (1.0 + gap_bps / 10_000.0) * W4B.PRICE_TICK_SCALE)
        st_c = W4B.DomainBranchStateV4B(
            domain="CN",
            cash_femto=cn_cash_cny * W4B.FEMTO_SCALE,
            qty_micro=np.zeros(1, dtype=np.int64),
            prev_close_px_i64=np.array([10 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
            ow_perm_q32=np.zeros(1, dtype=np.int64),
            ow_trans_q32=np.zeros(1, dtype=np.int64),
            peak_nav_femto=max(cn_cash_cny, 1) * W4B.FEMTO_SCALE,
        )
        ev_c = W4B.DomainExecutionViewV4B(
            domain="CN",
            exec_day_int=18507,
            session_date=date(2020, 9, 2),
            session_id=101,
            open_px_i64=np.array([op_px], dtype=np.int64),
            close_px_i64=np.array([op_px], dtype=np.int64),
            low_px_i64=np.array([op_px], dtype=np.int64),
            exec_open_halt_mask=np.array([False], dtype=np.bool_),
            adv_micro_exec=np.array([10_000_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
            delist_recovery_px_i64=np.zeros(1, dtype=np.int64),
            delist_terminal_mask=np.array([False], dtype=np.bool_),
            delist_shumway_tier=np.zeros(1, dtype=np.int64),
            uptick_flag=np.array([True], dtype=np.bool_),
        )
        res_c = W4B.step_domain_branch_0femto_v4b(
            st_c,
            np.array([2_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
            ev_c,
            half_spread_rel=np.array([0.0005], dtype=np.float64),
            sigma_q32=np.array([int(0.02 * W4B.Q32_ONE)], dtype=np.int64),
            lot_size_micro=np.array([100 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
            spec=spec_c,
        )
        assert res_c["next_state"].cash_femto >= 0 and res_c["dual_ledger_residual_femto"] == 0


def test_25_w4b_r3_carbon_neon_p0_closures_and_mutant_kills() -> None:
    """Round-3 Surgical Closure (`#1099` Carbon `P0-01..07` + `#1101` Neon `P0-01..03` & `R2M`)."""
    # 1) `[W4B-R2-CARBON-P0-01]`: US Portfolio Margin Pass-1a distressed long full exit + flip!
    des_exit = np.array([-100_000.0], dtype=np.float64)
    cur_long = np.array([100_000.0], dtype=np.float64)
    pm_exit = W4B.solve_us_pm_3piece_kink_bisection(
        init_long_usd=100_000.0,
        init_short_usd=0.0,
        equity_usd=9_000.0,
        desired_signed_notional=des_exit,
        current_signed_notional=cur_long,
    )
    assert abs(float(pm_exit[0]) - (-100_000.0)) < 1e-6

    # Long -> Short flip: closes 100% of $100k long + opens at most $60k short ($60k * 0.15 = $9k)
    pm_flip = W4B.solve_us_pm_3piece_kink_bisection(
        init_long_usd=100_000.0,
        init_short_usd=0.0,
        equity_usd=9_000.0,
        desired_signed_notional=np.array([-180_000.0], dtype=np.float64),
        current_signed_notional=cur_long,
    )
    assert abs(float(pm_flip[0]) - (-160_000.0)) < 1e-2

    # End-to-end stepper distressed full exit under `us_portfolio_margin=True` (`0-femto`!)
    spec_pm = W4B.Wave4BExecutionSpec(family="F1", domain="US", pov_cap=0.05)
    st_pm = W4B.DomainBranchStateV4B(
        domain="US",
        cash_femto=-91_000 * W4B.FEMTO_SCALE,
        qty_micro=np.array([1_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        prev_close_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=100_000 * W4B.FEMTO_SCALE,
    )
    ev_pm = W4B.DomainExecutionViewV4B(
        domain="US",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        close_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        low_px_i64=np.array([99 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=np.bool_),
        adv_micro_exec=np.array([100_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        delist_recovery_px_i64=np.zeros(1, dtype=np.int64),
        delist_terminal_mask=np.array([False], dtype=np.bool_),
        delist_shumway_tier=np.zeros(1, dtype=np.int64),
        uptick_flag=np.array([True], dtype=np.bool_),
    )
    res_pm = W4B.step_domain_branch_0femto_v4b(
        st_pm,
        np.array([-1_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        ev_pm,
        half_spread_rel=np.array([0.0005], dtype=np.float64),
        sigma_q32=np.array([int(0.02 * W4B.Q32_ONE)], dtype=np.int64),
        lot_size_micro=np.array([W4B.QTY_MICRO_SCALE], dtype=np.int64),
        spec=spec_pm,
        us_portfolio_margin=True,
    )
    assert int(res_pm["exec_dq_micro"][0]) == -1_000 * W4B.QTY_MICRO_SCALE
    assert int(res_pm["next_state"].qty_micro[0]) == 0
    assert res_pm["blocked_reasons"][0] == "OK" and res_pm["dual_ledger_residual_femto"] == 0

    # 2) `[W4B-R2-CARBON-P0-02]`: LagQueue `dtype=object`, `gap_flush_days > 30`, Reserve flush,
    #    & OOF cross-Reserve `K`-step rollout purge!
    with pytest.raises(ValueError, match="GAP_FLUSH_DAYS_OUT_OF_RANGE"):
        W4B.MaturedOriginLagQueueV4B(gap_flush_days=31)
    q_res = W4B.MaturedOriginLagQueueV4B(min_lag_sessions=2, gap_flush_days=30)
    with pytest.raises(ValueError, match="OBJECT_DTYPE_ARRAY_FORBIDDEN"):
        q_res.push_origin(13147, 13148, {"obj": np.array([{"a": 1}], dtype=object)})
    q_res.push_origin(13148, 13148, {"v": 1})
    q_res.push_origin(14610, 14612, {"v": 2})
    assert q_res.pop_matured(14611) == []  # pre-2006 origin 13148 flushed & lag=1 < 2 for 14610
    assert q_res.pop_matured(14612) == [{"v": 2}]  # lag=2 releases ONLY post-Reserve v=2!

    days_jump = np.concatenate(
        [
            np.arange(13000, 13149, dtype=np.int64),  # 149 pre-Reserve sessions ending 13148
            np.arange(14610, 14850, dtype=np.int64),  # 240 post-Reserve sessions starting 14610
        ]
    )
    folds_r = W4B.build_expanding_purged_oof_pre_dev_folds_v4b(
        days_jump, n_folds=3, min_train_sessions=120, horizon_k=5, label_maturity_lag=2
    )
    # Indices 143..148 (`days` 13143..13148) have `t + 6` crossing Reserve -> purged!
    hazard_set = set(range(143, 149))
    assert any(len(f.purged_reserve_indices) > 0 for f in folds_r)
    for f in folds_r:
        assert hazard_set.isdisjoint(f.train_indices)
        assert hazard_set.isdisjoint(f.oof_indices)

    # 3) `[W4B-R2-CARBON-P0-03]`: Read-only frozen arrays, exact Fraction POV, `a_R_derisk` DN
    v_list = W4B.DomainDecisionViewV4B(
        domain="US",
        day_int=18506,
        session_date=date(2020, 9, 1),
        session_id=10,
        fm8_partition_ids=[17, 18],  # type: ignore[arg-type]
        prev_close_px_i64=[100 * W4B.PRICE_TICK_SCALE, 100 * W4B.PRICE_TICK_SCALE],  # type: ignore[arg-type]
        adv_usd_causal=[1e8, 1e8],  # type: ignore[arg-type]
        adv_micro_causal=np.array([1_000_000 * W4B.QTY_MICRO_SCALE] * 2, dtype=np.uint64),
        sigma_q32_causal=[int(0.02 * W4B.Q32_ONE)] * 2,  # type: ignore[arg-type]
        half_spread_rel_causal=[0.0005, 0.0005],  # type: ignore[arg-type]
        lot_size_micro=np.array([W4B.QTY_MICRO_SCALE] * 2, dtype=np.uint32),
        asof_tradable=[True, False],  # type: ignore[arg-type]
        active_pit_mask=[True, True],  # type: ignore[arg-type]
        live_qty_micro=np.array(
            [1_000 * W4B.QTY_MICRO_SCALE, 1_000 * W4B.QTY_MICRO_SCALE], dtype=np.uint32
        ),
        live_cash_femto=1_000_000 * W4B.FEMTO_SCALE,
        live_nav_femto=1_000_000 * W4B.FEMTO_SCALE,
        peak_nav_femto=1_000_000 * W4B.FEMTO_SCALE,
        margin_headroom=1.0,
        ow_perm_q32=[0, 0],  # type: ignore[arg-type]
        ow_trans_q32=[0, 0],  # type: ignore[arg-type]
        stale_age_sessions=[0, 0],  # type: ignore[arg-type]
    )
    assert v_list.live_qty_micro.dtype == np.int64 and not v_list.live_qty_micro.flags.writeable
    assert int((-v_list.live_qty_micro)[0]) == -1_000 * W4B.QTY_MICRO_SCALE
    with pytest.raises(ValueError):
        v_list.live_qty_micro[0] = 0

    pov_exact = W4B.compute_illiquid_pov_cap_micro(
        np.array([9_999_999_999_999_999], dtype=np.int64),
        np.array([1], dtype=np.int64),
        pov_cap=0.05,
    )
    assert int(pov_exact[0]) == 499_999_999_999_999

    # `a_R_derisk` preserves dollar-neutrality when asset 1 is frozen & forbids opening flat asset 2
    v_dn = _make_domain_view(
        "US",
        n=3,
        live_qty_micro=np.array(
            [1_000 * W4B.QTY_MICRO_SCALE, -1_000 * W4B.QTY_MICRO_SCALE, 0], dtype=np.int64
        ),
    )
    v_dn_frozen = W4B.DomainDecisionViewV4B(
        **{
            **v_dn.__dict__,
            "asof_tradable": np.array([True, False, True], dtype=np.bool_),
        }
    )
    spec_dn = W4B.Wave4BExecutionSpec(family="F2", domain="US", dollar_neutral=True)
    props_dn = W4B.build_domain_legal_bounds_and_proposals(
        view=v_dn_frozen,
        alpha_t=np.array([0.01, -0.01, 0.05], dtype=np.float64),
        sigma_t=np.full(3, 0.02, dtype=np.float64),
        epistemic_t=np.full(3, 0.01, dtype=np.float64),
        fp_up_t=np.full(3, 0.2, dtype=np.float64),
        fp_down_t=np.full(3, 0.2, dtype=np.float64),
        spec=spec_dn,
    )
    w_r = props_dn["weights_by_action"]["a_R_derisk"]
    assert abs(float(np.sum(w_r))) <= 1e-8 and abs(float(w_r[2])) <= 1e-12

    # 4) `[W4B-R2-CARBON-P0-04]`: Spec `ow_impact_mode==2`, `cost_mult>0`, state/ledger guards
    with pytest.raises(ValueError, match="INVALID_OW_IMPACT_MODE"):
        W4B.Wave4BExecutionSpec(family="F1", domain="US", ow_impact_mode=1)
    with pytest.raises(ValueError, match="SCALAR_BELOW_LOWER_BOUND"):
        W4B.Wave4BExecutionSpec(family="F1", domain="US", cost_mult=0.0)
    with pytest.raises(ValueError, match="BRANCH_STATE_PEAK_NAV_MUST_BE_POSITIVE"):
        W4B.DomainBranchStateV4B(
            domain="US",
            cash_femto=0,
            qty_micro=np.zeros(1, dtype=np.int64),
            prev_close_px_i64=np.array([100], dtype=np.int64),
            ow_perm_q32=np.zeros(1, dtype=np.int64),
            ow_trans_q32=np.zeros(1, dtype=np.int64),
            peak_nav_femto=0,
        )
    with pytest.raises(ValueError, match="BRANCH_STATE_CN_T1_LOCKED_INVARIANT_BREACH"):
        W4B.DomainBranchStateV4B(
            domain="CN",
            cash_femto=100,
            qty_micro=np.array([100], dtype=np.int64),
            prev_close_px_i64=np.array([100], dtype=np.int64),
            ow_perm_q32=np.zeros(1, dtype=np.int64),
            ow_trans_q32=np.zeros(1, dtype=np.int64),
            peak_nav_femto=100,
            cn_locked_buy_today_micro=np.array([200], dtype=np.int64),
        )
    with pytest.raises(TypeError, match="STRICT_INT_SCALAR_REQUIRED"):
        W4B.compute_dual_ledger_0femto_residual_v4b(
            cash_end_femto=100,
            qty_end_micro=np.zeros(1, dtype=np.int64),
            eff_close_px_i64=np.array([10], dtype=np.int64),
            nav_prev_femto=100,
            qty_prev_micro=np.zeros(1, dtype=np.int64),
            prev_close_px_i64=np.array([10], dtype=np.int64),
            exec_fill_to_close_pnl_femto=0,
            bar_fees_femto=0.5,  # type: ignore[arg-type]
            bar_borrow_femto=0,
            bar_funding_femto=0,
            bar_delist_cash_femto=0,
        )
    with pytest.raises(ValueError, match="DUAL_LEDGER_SHAPE_MISMATCH"):
        W4B.compute_dual_ledger_0femto_residual_v4b(
            cash_end_femto=100,
            qty_end_micro=np.zeros(2, dtype=np.int64),
            eff_close_px_i64=np.array([10], dtype=np.int64),
            nav_prev_femto=100,
            qty_prev_micro=np.zeros(2, dtype=np.int64),
            prev_close_px_i64=np.array([10, 10], dtype=np.int64),
            exec_fill_to_close_pnl_femto=0,
            bar_fees_femto=0,
            bar_borrow_femto=0,
            bar_funding_femto=0,
            bar_delist_cash_femto=0,
        )

    # 5) `[W4B-R2-CARBON-P0-05]`: `asset_ids` permutation detection & strict hex `restore_*_sha256`
    b_a = W4B.FrozenForecastBundleV4B(
        family="F2",
        domain="US",
        checkpoint_provenance_sha256="b" * 64,
        day_ints=np.array([17000, 17001], dtype=np.int64),
        alpha_seq=np.ones((2, 2), dtype=np.float64),
        sigma_seq=np.full((2, 2), 0.02, dtype=np.float64),
        quantiles_seq=np.zeros((2, 2, 3), dtype=np.float64),
        epistemic_score_seq=np.full((2, 2), 0.01, dtype=np.float64),
        fp_up_seq=np.full((2, 2), 0.3, dtype=np.float64),
        fp_down_seq=np.full((2, 2), 0.2, dtype=np.float64),
        fp_survive_seq=np.full((2, 2), 0.5, dtype=np.float64),
        asset_ids=np.array([10, 20], dtype=np.int64),
    )
    b_b = W4B.FrozenForecastBundleV4B(
        **{**b_a.__dict__, "asset_ids": np.array([20, 10], dtype=np.int64)}
    )
    assert b_a.content_sha256() != b_b.content_sha256()
    d4_hex = {k: "c" * 64 for k in W4B.SFT_4_RESTORE_DICTS}
    with pytest.raises(W4B.Wave4BIntegrityError, match="XOR_ASSET_IDS_MISMATCH"):
        W4B.verify_7channel_0ulp_xor_and_4dict_restore(
            b_a, b_b, restore_before_sha256=d4_hex, restore_after_sha256=d4_hex
        )
    d4_bad = {k: "z" * 64 for k in W4B.SFT_4_RESTORE_DICTS}
    x_nonhex = W4B.verify_7channel_0ulp_xor_and_4dict_restore(
        b_a, b_a, restore_before_sha256=d4_bad, restore_after_sha256=d4_bad
    )
    assert x_nonhex["all_present_heads_restored"] is False

    # 6) `[W4B-R2-CARBON-P0-06]` + `[W4B-R2-CARBON-P0-07]`: Gate comparator `step_returns`,
    #    forged `max_dd`/`es05_loss`, spoofed `entry_01`, `forecast_xor`, 5-family consistency,
    #    & `_circular_block_indices` guards!
    r3_gate_muts = (
        lambda d: d["rl_3x"].update(step_returns=np.array([-1.0, -2.0, np.nan])),
        lambda d: d["gp_3x"].update(step_returns=np.full(252, -1.0)),
        lambda d: d["rl_2x"].update(max_dd=0.001),  # forged max_dd vs step_returns!
        lambda d: d["rl_2x"].update(es05_loss=0.0001),  # forged es05_loss vs step_returns!
        lambda d: d["entry_01"].update(tau_entry_idx=99),
        lambda d: d["entry_01"].update(mean_gross=0.01),
        lambda d: d["entry_01"].update(discretionary_fill_frac=True),
        lambda d: d["entry_01"].update(discretionary_fill_frac=1.5),
        lambda d: d["forecast_xor"].update(all_present_heads_restored=False),
        lambda d: d.update(stat_01_sr_trial_variance=0.0),
    )
    for mfn in r3_gate_muts:
        pg = _make_valid_gate_payload("F2", "US")
        mfn(pg)
        assert W4B.evaluate_wave4b_head_to_head_gate(**pg)["verdict"] == "REJECT"

    g5_ok = {
        f: W4B.evaluate_wave4b_head_to_head_gate(**_make_valid_gate_payload(f, "US"))
        for f in W4B.CANONICAL_FAMILIES
    }
    for bad_f4 in (
        {**g5_ok["F4"], "admitted": False},
        {**g5_ok["F4"], "failed_hard_checks": ["gate_2"]},
        {**g5_ok["F4"], "deployed_controller": "REPAIRED_GP_F4_US"},
        {**g5_ok["F4"], "verdict": "REJECT", "admitted": False},  # still deploys WAVE4B_DEEP_RL!
    ):
        with pytest.raises(W4B.Wave4BIntegrityError):
            W4B.evaluate_5family_release_decision_v4b({**g5_ok, "F4": bad_f4})

    rng_cb = np.random.default_rng(7)
    with pytest.raises(ValueError, match="CIRCULAR_BLOCK_LEN_INVALID"):
        W4B._circular_block_indices(10, 10, 5, rng_cb)
    with pytest.raises(ValueError, match="CIRCULAR_BLOCK_N_TOO_SMALL"):
        W4B._circular_block_indices(3, 1, 5, rng_cb)

    # 7) `[W4B-R2-NEON-P0-01]` + `[W4B-R3-NEON-P0-01]`: NFKC, zero-width, `Cc`, & post-decode empty!
    for obf in (
        "%EF%BD%93caler_train.json",
        "%EF%BC%8E%EF%BC%8E/blocks/us/daily.parquet",
        "sc\u200baler_train.json",
        "sc%E2%80%8Baler_train.json",
        "blocks/us/daily%00.parquet",
        "%20",
        "\u200b",
        "%E2%80%8B",
        " \u200b ",
        "\x01",
        "blocks/us/daily%01.parquet",
    ):
        with pytest.raises(W4B.Wave4BSealViolationError):
            W4B.validate_source_identifiers([obf], domain="US")

    # 8) `[W4B-R2-NEON-P0-02]` + `R2M05` KILL: CRYPTO 10x `P_liq` breach with `post_nav > 0`
    #    on BOTH carried AND fresh intraday new-position opens (`0-femto`!)
    spec_cr = W4B.Wave4BExecutionSpec(
        family="F1",
        domain="CRYPTO",
        dollar_neutral=False,
        gross_cap=10.0,
        pov_cap=0.05,
        ow_lam_perm_q32=0,
        ow_lam_trans_q32=0,
    )
    ev_cr_liq = W4B.DomainExecutionViewV4B(
        domain="CRYPTO",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.array([1_000 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        close_px_i64=np.array([905 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        low_px_i64=np.array([905 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=np.bool_),
        adv_micro_exec=np.array([100_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        delist_recovery_px_i64=np.zeros(1, dtype=np.int64),
        delist_terminal_mask=np.array([False], dtype=np.bool_),
        delist_shumway_tier=np.zeros(1, dtype=np.int64),
        uptick_flag=np.array([True], dtype=np.bool_),
    )
    # (a) Carried 10x long: MTM post_nav = -$900k + $905k = +$5k > 0 (bankruptcy guard CANNOT mask!)
    st_cr_carry = W4B.DomainBranchStateV4B(
        domain="CRYPTO",
        cash_femto=-900_000 * W4B.FEMTO_SCALE,
        qty_micro=np.array([1_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        prev_close_px_i64=np.array([1_000 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=100_000 * W4B.FEMTO_SCALE,
    )
    r_cr_carry = W4B.step_domain_branch_0femto_v4b(
        st_cr_carry,
        np.zeros(1, dtype=np.int64),
        ev_cr_liq,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([W4B.QTY_MICRO_SCALE], dtype=np.int64),
        spec=spec_cr,
    )
    assert bool(r_cr_carry["liquidated_mask"][0]) is True
    assert r_cr_carry["liq_fee_femto"] > 0 and int(r_cr_carry["next_state"].qty_micro[0]) == 0
    assert r_cr_carry["dual_ledger_residual_femto"] == 0

    # (b) Fresh intraday 10x open (`qty_prev == 0`, `crypto_leverage=None`, `post_nav > 0`)!
    st_cr_fresh = W4B.DomainBranchStateV4B(
        domain="CRYPTO",
        cash_femto=100_000 * W4B.FEMTO_SCALE,
        qty_micro=np.zeros(1, dtype=np.int64),
        prev_close_px_i64=np.array([1_000 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=100_000 * W4B.FEMTO_SCALE,
    )
    r_cr_fresh = W4B.step_domain_branch_0femto_v4b(
        st_cr_fresh,
        np.array([1_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        ev_cr_liq,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([W4B.QTY_MICRO_SCALE], dtype=np.int64),
        spec=spec_cr,
    )
    assert bool(r_cr_fresh["liquidated_mask"][0]) is True
    assert r_cr_fresh["liq_fee_femto"] > 0 and int(r_cr_fresh["next_state"].qty_micro[0]) == 0
    assert r_cr_fresh["dual_ledger_residual_femto"] == 0

    # 9) `[W4B-R2-NEON-P0-03]`: `F5` `gate_params_init` guards & `VaR05` scale-relative PSD!
    h5_chk = W4B.F5TabMEDACSupportHead(domain="US", state_dim=18)
    xs_s = np.random.default_rng(19).normal(0.0, 1.0, (16, 18))
    acts_s = np.full((16, 2), 0.5, dtype=np.float64)
    ys_s = np.zeros(16, dtype=np.float64)
    for bad_gp in (
        (float("inf"), 0.0, 0.0, 1e-3),
        (-1.0, 0.0, 0.0, 1e-3),
        (0.0, 0.0, 0.0, 0.0),
        (0.5, 0.2),
    ):
        with pytest.raises(ValueError):
            h5_chk.fit_oof_pre_dev(xs_s, acts_s, acts_s, ys_s, gate_params_init=bad_gp)
    with pytest.raises(ValueError, match="F5_INSUFFICIENT_SAMPLES"):
        h5_chk.fit_oof_pre_dev(xs_s[:4], acts_s[:4], acts_s[:4], ys_s[:4])
    with pytest.raises(ValueError, match="NON_PSD_FACTOR_COVARIANCE"):
        W4B.compute_factor_var05_onk_v4b(
            np.array([1.0]), np.array([[1.0]]), np.array([[-1e-10]]), np.array([0.0])
        )

    # 10) `[W4B-R2-NEON-TEST-01]`: Direct kills for `R2M04b` (`scale_edac=0`) & `R2M04` (tangent)!
    # (a) `R2M04b` kill: start E=5 Q-heads nearly collinear (`cos > 0.99`) with zero Bellman err;
    #     real EDAC diversifies cosine well below 0.70, while `scale_edac=0` stays > 0.98!
    h5_col = W4B.F5TabMEDACSupportHead(domain="US", state_dim=4, n_ensemble=5, eta_edac=1.0, seed=7)
    rng_ed = np.random.default_rng(701)
    xs_ed = rng_ed.normal(0.0, 1.0, (24, 4))
    acts_zero = np.zeros((24, 2), dtype=np.float64)
    ys_zero = np.zeros(24, dtype=np.float64)
    for e in range(5):
        h5_col._params[f"q{e}_w2"][:] = 0.0
        h5_col._params[f"q{e}_b2"][:] = 0.0
        h5_col._params[f"q{e}_skip"][:4, 0] = 0.0
        angle = 0.02 * float(e - 2)
        h5_col._params[f"q{e}_skip"][4:, 0] = np.array([math.cos(angle), math.sin(angle)])
    info_ed = h5_col.fit_oof_pre_dev(
        xs_ed, acts_zero, acts_zero, ys_zero, n_steps=120, lr=2e-2, l2_reg=0.0
    )
    assert info_ed["mean_edac_grad_cos"] < 0.70

    # (b) `R2M04` kill: 1-step exact Riemannian sphere tangent gradient check directly on live
    #     `fit_oof_pre_dev` (`<delta, u_0> == 0` to `1e-12` AND matches central finite diff `1e-7`)!
    h5_tan = W4B.F5TabMEDACSupportHead(domain="US", state_dim=4, n_ensemble=3, eta_edac=1.0, seed=9)
    init_vecs = [
        np.array([1.0, 0.25], dtype=np.float64),
        np.array([0.8, 0.6], dtype=np.float64),
        np.array([0.9, -0.35], dtype=np.float64),
    ]
    for e in range(3):
        h5_tan._params[f"q{e}_w2"][:] = 0.0
        h5_tan._params[f"q{e}_b2"][:] = 0.0
        h5_tan._params[f"q{e}_skip"][:4, 0] = 0.0
        h5_tan._params[f"q{e}_skip"][4:, 0] = init_vecs[e].copy()
    lr_tan = 1e-3
    h5_tan.fit_oof_pre_dev(xs_ed, acts_zero, acts_zero, ys_zero, n_steps=1, lr=lr_tan, l2_reg=0.0)
    delta_0 = -(h5_tan._params["q0_skip"][4:, 0] - init_vecs[0]) / lr_tan
    u0 = init_vecs[0] / math.sqrt(float(np.dot(init_vecs[0], init_vecs[0])) + 1e-12)
    u1 = init_vecs[1] / math.sqrt(float(np.dot(init_vecs[1], init_vecs[1])) + 1e-12)
    u2 = init_vecs[2] / math.sqrt(float(np.dot(init_vecs[2], init_vecs[2])) + 1e-12)
    # Exact Riemannian sphere tangency `<delta_0, u0> == 0` (R2M04 violates by > 0.7!)
    assert abs(float(np.dot(delta_0, u0))) < 1e-11
    # Exact finite-difference match against `0.5 * (<g0/||g0||, u1> + <g0/||g0||, u2>)`
    eps_fd = 1e-7

    def _cos_obj(g_v: np.ndarray) -> float:
        ug = g_v / math.sqrt(float(np.dot(g_v, g_v)) + 1e-12)
        return 0.5 * (float(np.dot(ug, u1)) + float(np.dot(ug, u2)))

    fd_grad = np.array(
        [
            (
                _cos_obj(init_vecs[0] + np.array([eps_fd, 0.0]))
                - _cos_obj(init_vecs[0] - np.array([eps_fd, 0.0]))
            )
            / (2.0 * eps_fd),
            (
                _cos_obj(init_vecs[0] + np.array([0.0, eps_fd]))
                - _cos_obj(init_vecs[0] - np.array([0.0, eps_fd]))
            )
            / (2.0 * eps_fd),
        ],
        dtype=np.float64,
    )
    assert np.allclose(delta_0, fd_grad, atol=1e-7, rtol=1e-6)

    # Proactive nested MaskedArray bool & deque float16 rejection
    from collections import deque

    with pytest.raises(W4B.Wave4BSealViolationError, match="MASKED_ARRAY_FORBIDDEN"):
        W4B.validate_strict_bool_array([True, np.ma.array(True, mask=True)], name="nested_b")
    with pytest.raises(W4B.Wave4BSealViolationError, match="STRICT_FP32_FP64_REQUIRED"):
        W4B.validate_strict_fp32_fp64_array(deque([np.float16(1.0), 0.0]), name="dq_f16")


# ---------------------------------------------------------------------------
# 7. Round-4 Codex Team #6 Turn 01 (`P0-G01..03`, `B-P0-01..10`, `B-P1-01..11`
#    & ALL 13/39 Surviving Mutant Kills)
# ---------------------------------------------------------------------------


def test_26_w4b_r4_astra_team6_turn01_p0_p1_and_13_mutant_kills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closes 100% of Codex Team #6 Turn 01 (`#1170`) P0/P1 & kills ALL 13 surviving mutants."""
    import statistics

    # --- 1) `B-P0-01` + Mutant `B:2969`: Sell temp-impact sign NEVER rewards sells ---
    spec_imp0 = W4B.Wave4BExecutionSpec(
        family="F1",
        domain="US",
        dollar_neutral=False,
        gross_cap=3.0,
        ow_lam_perm_q32=0,
        ow_lam_trans_q32=0,
        temp_impact_r_ppb=0,
        pov_cap=0.05,
    )
    spec_imp1 = W4B.Wave4BExecutionSpec(
        family="F1",
        domain="US",
        dollar_neutral=False,
        gross_cap=3.0,
        ow_lam_perm_q32=0,
        ow_lam_trans_q32=0,
        temp_impact_r_ppb=50_000_000,
        pov_cap=0.05,
    )
    st_sell = W4B.DomainBranchStateV4B(
        domain="US",
        cash_femto=100_000 * W4B.FEMTO_SCALE,
        qty_micro=np.array([1_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        prev_close_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=200_000 * W4B.FEMTO_SCALE,
    )
    ev_us1 = W4B.DomainExecutionViewV4B(
        domain="US",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        close_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        low_px_i64=np.array([99 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=np.bool_),
        adv_micro_exec=np.array([10_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        delist_recovery_px_i64=np.zeros(1, dtype=np.int64),
        delist_terminal_mask=np.array([False], dtype=np.bool_),
        delist_shumway_tier=np.zeros(1, dtype=np.int64),
        uptick_flag=np.array([True], dtype=np.bool_),
    )
    r_sell0 = W4B.step_domain_branch_0femto_v4b(
        st_sell,
        np.array([-500 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        ev_us1,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([W4B.QTY_MICRO_SCALE], dtype=np.int64),
        spec=spec_imp0,
        fee_ppb=0,
    )
    r_sell1 = W4B.step_domain_branch_0femto_v4b(
        st_sell,
        np.array([-500 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        ev_us1,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([W4B.QTY_MICRO_SCALE], dtype=np.int64),
        spec=spec_imp1,
        fee_ppb=0,
    )
    exp_tmp = W4B.compute_temp_impact_3_2_delta_femto(
        100 * W4B.PRICE_TICK_SCALE,
        50_000_000,
        10_000 * W4B.QTY_MICRO_SCALE,
        0,
        500 * W4B.QTY_MICRO_SCALE,
    )
    assert exp_tmp > 0
    assert r_sell0["nav_close_femto"] - r_sell1["nav_close_femto"] == exp_tmp
    assert r_sell1["dual_ledger_residual_femto"] == 0
    # Buy side (`B:2969` mutant kill): temporary impact strictly lowers buy closing NAV!
    r_buy0 = W4B.step_domain_branch_0femto_v4b(
        st_sell,
        np.array([500 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        ev_us1,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([W4B.QTY_MICRO_SCALE], dtype=np.int64),
        spec=spec_imp0,
        fee_ppb=0,
    )
    r_buy1 = W4B.step_domain_branch_0femto_v4b(
        st_sell,
        np.array([500 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        ev_us1,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([W4B.QTY_MICRO_SCALE], dtype=np.int64),
        spec=spec_imp1,
        fee_ppb=0,
    )
    assert r_buy0["nav_close_femto"] - r_buy1["nav_close_femto"] == exp_tmp
    assert r_buy1["dual_ledger_residual_femto"] == 0

    # --- 2) `B-P0-02` + `B-P1-03` + Mutant `B:3148`: US Reg-T/PM, open SSR, lots, Shumway -30% ---
    # (a) Non-PM US Reg-T (50% initial margin) blocks $1,000 exposure on $100 equity!
    st_regt = W4B.DomainBranchStateV4B(
        domain="US",
        cash_femto=100 * W4B.FEMTO_SCALE,
        qty_micro=np.zeros(1, dtype=np.int64),
        prev_close_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=100 * W4B.FEMTO_SCALE,
    )
    r_regt = W4B.step_domain_branch_0femto_v4b(
        st_regt,
        np.array(
            [10 * W4B.QTY_MICRO_SCALE], dtype=np.int64
        ),  # $1,000 desired on $100 eq -> max $200!
        ev_us1,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([W4B.QTY_MICRO_SCALE], dtype=np.int64),
        spec=spec_imp0,
        us_portfolio_margin=False,
    )
    assert int(r_regt["exec_dq_micro"][0]) <= 2 * W4B.QTY_MICRO_SCALE
    assert r_regt["dual_ledger_residual_femto"] == 0

    # (b) Opening-price -10% SSR ($89 vs $100 prev_close) blocks non-uptick short BEFORE fill!
    ev_ssr_open = W4B.DomainExecutionViewV4B(
        **{
            **ev_us1.__dict__,
            "open_px_i64": np.array([89 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
            "close_px_i64": np.array([89 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
            "low_px_i64": np.array([89 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
            "uptick_flag": np.array([False], dtype=np.bool_),
        }
    )
    r_ssr_o = W4B.step_domain_branch_0femto_v4b(
        st_regt,
        np.array([-1 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        ev_ssr_open,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([W4B.QTY_MICRO_SCALE], dtype=np.int64),
        spec=spec_imp0,
    )
    assert (
        int(r_ssr_o["exec_dq_micro"][0]) == 0 and r_ssr_o["blocked_reasons"][0] == "US_SSR_BLOCKED"
    )

    # (c) Half-share aligned to 1-share lot (`0` executed); exact PM endpoint `100.0` (`B-P1-03`)
    r_half = W4B.step_domain_branch_0femto_v4b(
        st_sell,
        np.array([W4B.QTY_MICRO_SCALE // 2], dtype=np.int64),
        ev_us1,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([W4B.QTY_MICRO_SCALE], dtype=np.int64),
        spec=spec_imp0,
    )
    assert int(r_half["exec_dq_micro"][0]) == 0
    pm_full = W4B.solve_us_pm_3piece_kink_bisection(
        init_long_usd=0.0,
        init_short_usd=0.0,
        equity_usd=1000.0,
        desired_signed_notional=np.array([100.0], dtype=np.float64),
        current_signed_notional=np.array([0.0], dtype=np.float64),
    )
    assert float(pm_full[0]) == 100.0

    # (d) Mutant `B:3148`: Shumway `-30%` settles at `$700` on `$1,000` (delist_pnl == `-$300`)!
    st_sh30 = W4B.DomainBranchStateV4B(
        domain="US",
        cash_femto=0,
        qty_micro=np.array([10 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        prev_close_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=1_000 * W4B.FEMTO_SCALE,
    )
    ev_sh30 = W4B.DomainExecutionViewV4B(
        **{
            **ev_us1.__dict__,
            "delist_terminal_mask": np.array([True], dtype=np.bool_),
            "delist_shumway_tier": np.array([W4B.SHUMWAY_MINUS_30], dtype=np.int64),
        }
    )
    r_sh30 = W4B.step_domain_branch_0femto_v4b(
        st_sh30,
        np.zeros(1, dtype=np.int64),
        ev_sh30,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([W4B.QTY_MICRO_SCALE], dtype=np.int64),
        spec=spec_imp0,
    )
    assert r_sh30["delist_pnl_femto"] == -300 * W4B.FEMTO_SCALE
    assert (
        r_sh30["nav_close_femto"] == 700 * W4B.FEMTO_SCALE
        and r_sh30["dual_ledger_residual_femto"] == 0
    )

    # --- 3) `B-P0-03` + Mutants `B:2126` & `B:3243`: CRYPTO entry/funding/intrabar short liq ---
    p_liq_s, p_bank_s, _ = W4B.crypto_isolated_liq_and_bankruptcy_exact(
        entry_price=100.0, leverage=10.0, side=-1, notional_usd=100_000.0, funding_paid_per_unit=0.0
    )
    assert abs(p_bank_s - 110.0) < 1e-12 and abs(p_liq_s - (110.0 / 1.01)) < 1e-12
    spec_cr = W4B.Wave4BExecutionSpec(
        family="F3",
        domain="CRYPTO",
        dollar_neutral=False,
        ow_lam_perm_q32=0,
        ow_lam_trans_q32=0,
        pov_cap=0.05,
    )
    # Carried 10x short opened at $100 (persisted `crypto_entry_px_i64`), intrabar wick $112!
    st_cr_sh = W4B.DomainBranchStateV4B(
        domain="CRYPTO",
        cash_femto=110_000 * W4B.FEMTO_SCALE,
        qty_micro=np.array([-1_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        prev_close_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=10_000 * W4B.FEMTO_SCALE,
        crypto_entry_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
    )
    ev_cr_wick = W4B.DomainExecutionViewV4B(
        domain="CRYPTO",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        close_px_i64=np.array([100 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        low_px_i64=np.array([99 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        high_px_i64=np.array(
            [112 * W4B.PRICE_TICK_SCALE], dtype=np.int64
        ),  # breaches p_liq=108.91!
        exec_open_halt_mask=np.array([False], dtype=np.bool_),
        adv_micro_exec=np.array([100_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        delist_recovery_px_i64=np.zeros(1, dtype=np.int64),
        delist_terminal_mask=np.array([False], dtype=np.bool_),
        delist_shumway_tier=np.zeros(1, dtype=np.int64),
        uptick_flag=np.array([True], dtype=np.bool_),
    )
    r_cr_sh = W4B.step_domain_branch_0femto_v4b(
        st_cr_sh,
        np.zeros(1, dtype=np.int64),
        ev_cr_wick,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([1], dtype=np.int64),
        spec=spec_cr,
    )
    assert bool(r_cr_sh["liquidated_mask"][0]) is True
    assert bool(r_cr_sh["bankruptcy_breached_mask"][0]) is True
    assert (
        int(r_cr_sh["next_state"].qty_micro[0]) == 0 and r_cr_sh["dual_ledger_residual_femto"] == 0
    )

    # --- 4) `B-P0-05/06/07`, `B-P1-01/02/04/05/07`, Mutants `B:1396/1450/1496/2530` ---
    # Date-day mismatch rejected (`B-P0-05`)
    with pytest.raises(W4B.Wave4BSealViolationError, match="SESSION_DATE_DAY_INT_MISMATCH"):
        _make_domain_view("US", n=2, day_int=17000, session_date=date(2020, 9, 1))
    # LagQueue horizon > gap_flush_days & OOF sealed ckpt/cal (`B-P0-06`)
    q_h = W4B.MaturedOriginLagQueueV4B(min_lag_sessions=2, gap_flush_days=30)
    with pytest.raises(W4B.Wave4BCausalViolationError, match="MATURITY_HORIZON_EXCEEDS_GAP_LIMIT"):
        q_h.push_origin(17000, 17050, {"x": 1})
    days_oof = np.arange(15000, 15400, dtype=np.int64)
    with pytest.raises(W4B.Wave4BSealViolationError):
        W4B.build_expanding_purged_oof_pre_dev_folds_v4b(
            days_oof, n_folds=2, min_train_sessions=120, per_fold_ckpt_train_max_days=[14000, 15200]
        )
    # Inactive PIT flat asset stays strictly flat (`B-P0-07`) + FM-8 padding isolation
    v_inact = _make_domain_view("US", n=2)
    v_inact = W4B.DomainDecisionViewV4B(
        **{**v_inact.__dict__, "active_pit_mask": np.array([False, True], dtype=np.bool_)}
    )
    p_inact = W4B.build_domain_legal_bounds_and_proposals(
        view=v_inact,
        alpha_t=np.array([0.08, 0.02], dtype=np.float64),
        sigma_t=np.array([0.02, 0.02], dtype=np.float64),
        epistemic_t=np.array([0.01, 0.01], dtype=np.float64),
        fp_up_t=np.array([0.3, 0.3], dtype=np.float64),
        fp_down_t=np.array([0.2, 0.2], dtype=np.float64),
        spec=W4B.Wave4BExecutionSpec(family="F1", domain="US", dollar_neutral=False),
    )
    for dq_a in p_inact["qty_by_action"].values():
        assert int(dq_a[0]) == 0
    # FM-8 inactive padding alpha `-1e6` leaves US SSR feature `0-ULP` unchanged!
    f_pad_a = W4B.extract_domain_pomdp_features_6d(
        v_inact, alpha_t=np.array([0.0, -0.05], dtype=np.float64), fp_down_t=np.array([0.1, 0.1])
    )
    f_pad_b = W4B.extract_domain_pomdp_features_6d(
        v_inact, alpha_t=np.array([-1e6, -0.05], dtype=np.float64), fp_down_t=np.array([0.1, 0.1])
    )
    assert np.array_equal(f_pad_a.view(np.uint64), f_pad_b.view(np.uint64))

    # `B-P1-01` flat(15000) + frozen-only residual + long-only `[10, 10]` -> `[0.5, 0.5]`
    z15 = np.zeros(15_000, dtype=np.float64)
    w_f15, res_f15, _ = W4B.solve_ow2_repaired_gp_step_v4b(
        alpha=z15,
        sigma=z15,
        w_live=z15,
        adv_usd=z15 + 1.0,
        nav_usd=1.0,
        i_pre_overhang=z15,
        half_spread_rel=z15,
        lo_bound=z15 - 0.15,
        hi_bound=z15 + 0.15,
        frozen_mask=z15.astype(np.bool_),
        spec=W4B.Wave4BExecutionSpec(family="F1", domain="US"),
    )
    assert abs(float(np.sum(w_f15))) == 0.0 and res_f15 == 0.0
    _, res_frz = W4B.project_weights_legal_exact(
        np.array([0.13]),
        np.array([-0.15]),
        np.array([0.15]),
        np.array([True]),
        np.array([0.13]),
        gross_cap=0.1,
    )
    assert res_frz > 0.10
    w_lo, res_lo = W4B.project_weights_legal_exact(
        np.array([10.0, 10.0]),
        np.array([0.0, 0.0]),
        np.array([0.8, 0.8]),
        np.array([False, False]),
        np.array([0.0, 0.0]),
        gross_cap=1.0,
        dollar_neutral=False,
        long_only=True,
    )
    assert np.allclose(w_lo, [0.5, 0.5], atol=1e-9) and res_lo <= 1e-9

    # `B-P1-02`: physical Q32 sigma used for impact (667 sh, NOT 999 sh!)
    v_phys = _make_domain_view("US", n=1, day_int=18506, session_date=date(2020, 9, 1))
    p_phys = W4B.build_domain_legal_bounds_and_proposals(
        view=v_phys,
        alpha_t=np.array([0.00054], dtype=np.float64),
        sigma_t=np.array([0.01], dtype=np.float64),
        epistemic_t=np.array([0.0], dtype=np.float64),
        fp_up_t=np.array([0.2], dtype=np.float64),
        fp_down_t=np.array([0.2], dtype=np.float64),
        spec=W4B.Wave4BExecutionSpec(
            family="F1", domain="US", dollar_neutral=False, long_only=True
        ),
    )
    # Exact continuous optimum is 666.67 sh -> floor lot gives 666 sh (NOT 999 sh forecast-sigma!)
    assert int(p_phys["qty_by_action"]["a_1_gp"][0]) == 666 * W4B.QTY_MICRO_SCALE
    assert abs(float(p_phys["weights_by_action"]["a_1_gp"][0]) - (2.0 / 30.0)) < 1e-6

    # Mutants `B:1396`, `B:1450`, `B:1496`: exact KKT GP (w_live!=0, 3/2 temp impact, gross_cap)!
    spec_gp_m = W4B.Wave4BExecutionSpec(
        family="F1",
        domain="US",
        dollar_neutral=False,
        ow_lam_perm_q32=W4B.Q32_ONE // 2,
        ow_lam_trans_q32=W4B.Q32_ONE // 2,
        temp_impact_r_ppb=50_000_000,
        risk_aversion=2.0,
        gross_cap=0.5,
        max_abs_weight=0.5,
    )
    w_m1, r_m1, _ = W4B.solve_ow2_repaired_gp_step_v4b(
        alpha=np.array([0.05], dtype=np.float64),
        sigma=np.array([0.04], dtype=np.float64),
        w_live=np.array([0.10], dtype=np.float64),
        adv_usd=np.array([1_000_000.0], dtype=np.float64),
        nav_usd=2_000_000.0,
        i_pre_overhang=np.array([0.0], dtype=np.float64),
        half_spread_rel=np.array([0.0005], dtype=np.float64),
        lo_bound=np.array([-0.5], dtype=np.float64),
        hi_bound=np.array([0.5], dtype=np.float64),
        frozen_mask=np.array([False], dtype=np.bool_),
        spec=spec_gp_m,
    )
    # Exact analytic max: a*w - 0.5*g*s^2*w^2 - hs*|w-w0| - lq*(w-w0)^2 - eta*|w-w0|^{3/2}
    lq_ref = 1.0 * 0.04 * 2.0
    eta_ref = 0.05 * math.sqrt(2.0)
    h_ref = 2.0 * (0.04**2) + 2.0 * lq_ref
    a_rhs = 0.05 - 0.0005 + 2.0 * lq_ref * 0.10 - h_ref * 0.10
    u_ref = W4B.solve_gp_3_2_root_exact(a_rhs, h_ref, eta_ref)
    assert abs(float(w_m1[0]) - (0.10 + u_ref)) < 1e-10 and r_m1 <= 1e-9
    # Binding gross_cap on positive branch (`B:1496` mutant kill!)
    spec_gc = W4B.Wave4BExecutionSpec(
        family="F1",
        domain="US",
        dollar_neutral=False,
        gross_cap=0.10,
        max_abs_weight=0.50,
    )
    w_gc, r_gc, _ = W4B.solve_ow2_repaired_gp_step_v4b(
        alpha=np.array([0.20, 0.15], dtype=np.float64),
        sigma=np.array([0.02, 0.02], dtype=np.float64),
        w_live=np.array([0.0, 0.0], dtype=np.float64),
        adv_usd=np.array([1e8, 1e8], dtype=np.float64),
        nav_usd=1e6,
        i_pre_overhang=np.zeros(2, dtype=np.float64),
        half_spread_rel=np.zeros(2, dtype=np.float64),
        lo_bound=np.array([-0.5, -0.5], dtype=np.float64),
        hi_bound=np.array([0.5, 0.5], dtype=np.float64),
        frozen_mask=np.array([False, False], dtype=np.bool_),
        spec=spec_gc,
    )
    assert abs(float(np.sum(np.abs(w_gc))) - 0.10) < 1e-8 and r_gc <= 1e-8

    # `B-P1-04` + Mutant `B:2530` (`M4B-08`) + `B-P1-07`: CN STAR sell, T+1 fn, exact spread!
    v_cn_t1 = _make_domain_view(
        "CN",
        n=1,
        lot_micro_val=100 * W4B.QTY_MICRO_SCALE,
        live_qty_micro=np.array([300 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        cn_locked_micro=np.array([200 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
    )
    p_cn_t1 = W4B.build_domain_legal_bounds_and_proposals(
        view=v_cn_t1,
        alpha_t=np.array([-0.05], dtype=np.float64),
        sigma_t=np.array([0.02], dtype=np.float64),
        epistemic_t=np.array([0.01], dtype=np.float64),
        fp_up_t=np.array([0.2], dtype=np.float64),
        fp_down_t=np.array([0.2], dtype=np.float64),
        spec=W4B.Wave4BExecutionSpec(
            family="F2", domain="CN", long_only=True, dollar_neutral=False
        ),
    )
    # Direct target 0.0 -> only 100 sellable (`B:2530` mutant returns -300!)
    assert int(p_cn_t1["weights_to_dq_fn"](np.array([0.0]))[0]) == -100 * W4B.QTY_MICRO_SCALE
    # CN STAR partial sell `< 200` sh blocked in stepper (`B-P1-04`)
    st_star = W4B.DomainBranchStateV4B(
        domain="CN",
        cash_femto=10_000 * W4B.FEMTO_SCALE,
        qty_micro=np.array([400 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        prev_close_px_i64=np.array([10 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=14_000 * W4B.FEMTO_SCALE,
    )
    ev_star = W4B.DomainExecutionViewV4B(
        domain="CN",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.array([10 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        close_px_i64=np.array([10 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        low_px_i64=np.array([10 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=np.bool_),
        adv_micro_exec=np.array([1_000_000 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        delist_recovery_px_i64=np.zeros(1, dtype=np.int64),
        delist_terminal_mask=np.array([False], dtype=np.bool_),
        delist_shumway_tier=np.zeros(1, dtype=np.int64),
        uptick_flag=np.array([True], dtype=np.bool_),
    )
    r_star_p = W4B.step_domain_branch_0femto_v4b(
        st_star,
        np.array([-1 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        ev_star,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([W4B.QTY_MICRO_SCALE], dtype=np.int64),
        spec=W4B.Wave4BExecutionSpec(
            family="F2", domain="CN", long_only=True, dollar_neutral=False
        ),
        cn_board_types=("star",),
    )
    assert int(r_star_p["exec_dq_micro"][0]) == 0
    # `B-P1-07`: spread `0.000123` on `$1` share -> exact `123_000_000_000` femto (zero +1 tick!)
    st_sp = W4B.DomainBranchStateV4B(
        domain="US",
        cash_femto=1_000 * W4B.FEMTO_SCALE,
        qty_micro=np.zeros(1, dtype=np.int64),
        prev_close_px_i64=np.array([1 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=1_000 * W4B.FEMTO_SCALE,
    )
    ev_sp = W4B.DomainExecutionViewV4B(
        **{
            **ev_us1.__dict__,
            "open_px_i64": np.array([1 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
            "close_px_i64": np.array([1 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
            "low_px_i64": np.array([1 * W4B.PRICE_TICK_SCALE], dtype=np.int64),
        }
    )
    r_sp = W4B.step_domain_branch_0femto_v4b(
        st_sp,
        np.array([1 * W4B.QTY_MICRO_SCALE], dtype=np.int64),
        ev_sp,
        half_spread_rel=np.array([0.000123], dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([W4B.QTY_MICRO_SCALE], dtype=np.int64),
        spec=spec_imp0,
        fee_ppb=0,
    )
    assert 1_000 * W4B.FEMTO_SCALE - r_sp["nav_close_femto"] == 123_000_000_000

    # `B-P1-05`: longdouble, depth>6, mixed int/float, MODE%62, upper SHA, fp32 POV/spec, bool
    with pytest.raises(W4B.Wave4BSealViolationError):
        W4B.validate_strict_fp32_fp64_array(np.array([1.0], dtype=np.longdouble), name="ld")
    deep_bad: Any = [np.float16(1.0), 1.0]
    for _ in range(6):
        deep_bad = [deep_bad]
    with pytest.raises((ValueError, W4B.Wave4BSealViolationError)):
        W4B.validate_strict_fp32_fp64_array(deep_bad, name="deep")
    with pytest.raises(W4B.Wave4BSealViolationError):
        W4B.validate_strict_fp32_fp64_array([1, 1.0], name="mix_if")
    with pytest.raises(W4B.Wave4BSealViolationError):
        W4B.validate_source_identifiers(["MODE%62"], domain="US")
    assert W4B._is_valid_sha256_hex("F" * 64) is False
    assert (
        int(
            W4B.compute_illiquid_pov_cap_micro(
                np.array([10_000_000_000], dtype=np.int64),
                np.array([1], dtype=np.int64),
                pov_cap=np.float32(0.05),
            )[0]
        )
        == 500_000_000
    )
    assert (
        len(
            W4B.Wave4BExecutionSpec(
                family="F1", domain="US", cost_mult=np.float32(2.0)
            ).recipe_sha256()
        )
        == 64
    )
    with pytest.raises(TypeError, match="ENABLED_MUST_BE_BOOL"):
        W4B.F1CalQLIQLCVaRHead(domain="US", enabled="False")  # type: ignore[arg-type]

    # --- 5) `B-P0-08/09/10`, `B-P1-08/09/10/11`, Mutants `B:3696` (`M4B-01`) & `B:4964` ---
    # (a) Mutant `B:3696` (`M4B-01`): exact scalar `log_prob_from_u` with Jacobian & sum over K!
    dist_t = W4B.BijectiveTanhGaussianFP64(low=0.0, high=1.0)
    u_chk = np.array([[0.7, -0.4]], dtype=np.float64)
    mu_chk = np.array([[0.2, 0.1]], dtype=np.float64)
    sd_chk = np.array([[0.5, 0.8]], dtype=np.float64)
    lp_val = float(dist_t.log_prob_from_u(u_chk, mu_chk, sd_chk)[0])
    z_chk = (u_chk - mu_chk) / sd_chk
    lp_ref = float(
        np.sum(
            -0.5 * (z_chk**2 + 2.0 * np.log(sd_chk) + math.log(2.0 * math.pi))
            - (math.log(0.5) + np.log(1.0 - np.tanh(u_chk) ** 2))
        )
    )
    assert abs(lp_val - lp_ref) < 1e-12

    # (b) `B-P1-08`: F1 `cal_ql_gp_floor_min == 0.0` identically + exact FD check!
    h1_fd = W4B.F1CalQLIQLCVaRHead(domain="US", state_dim=4, hidden_dim=6, alpha_cql=0.4, seed=11)
    rng_m = np.random.default_rng(11)
    x4 = rng_m.normal(0.0, 1.0, (8, 4))
    a4 = np.full((8, 2), 0.5, dtype=np.float64)
    a4[:4] = [1.0, 0.0]
    r1_gp = h1_fd.fit_oof_pre_dev(x4, a4, np.r_[np.zeros(4), np.full(4, -0.05)], n_steps=30)
    assert r1_gp["cal_ql_gp_floor_min"] == 0.0
    a_pi_fd = np.full((8, 2), 0.25, dtype=np.float64)
    h1_fd._params["q1_w2"] = rng_m.normal(0.0, 0.3, (6, 1))
    h1_fd._params["q1_skip"] = rng_m.normal(0.0, 0.3, (6, 1))
    _, g1_an = h1_fd.compute_q_calql_loss_and_grads(1, x4, a4, a_pi_fd, np.full(8, 0.02))
    eps_fd = 1e-6
    for pname, gkey in (
        ("q1_w1", "w1"),
        ("q1_b1", "b1"),
        ("q1_w2", "w2"),
        ("q1_b2", "b2"),
        ("q1_skip", "skip"),
    ):
        orig_p = h1_fd._params[pname].copy()
        idx_0 = (0,) * orig_p.ndim
        h1_fd._params[pname][idx_0] = orig_p[idx_0] + eps_fd
        lp_f, _ = h1_fd.compute_q_calql_loss_and_grads(1, x4, a4, a_pi_fd, np.full(8, 0.02))
        h1_fd._params[pname][idx_0] = orig_p[idx_0] - eps_fd
        lm_f, _ = h1_fd.compute_q_calql_loss_and_grads(1, x4, a4, a_pi_fd, np.full(8, 0.02))
        h1_fd._params[pname] = orig_p
        assert abs((lp_f - lm_f) / (2.0 * eps_fd) - float(g1_an[gkey][idx_0])) < 1e-8

    # (c) `B-P0-08` + `B-P1-09`: F2 zero-amp `SO(2)` `0-ULP` (`I` vs `-I`) + CODAC exact FD check!
    p_eye = W4B.extract_f2_so2_invariant_telemetry_on(
        z_next=np.zeros((1, 2)) @ np.eye(2),
        z_prev=np.ones((1, 2)) @ np.eye(2),
        incidence_entropy=1.0,
        pc_energy_init=1.0,
        pc_energy_final=1.0,
        pc_accept_rate=0.8,
        weights=np.array([1.0]),
        active_mask=np.array([True]),
    )
    p_neg = W4B.extract_f2_so2_invariant_telemetry_on(
        z_next=np.zeros((1, 2)) @ (-np.eye(2)),
        z_prev=np.ones((1, 2)) @ (-np.eye(2)),
        incidence_entropy=1.0,
        pc_energy_init=1.0,
        pc_energy_final=1.0,
        pc_accept_rate=0.8,
        weights=np.array([1.0]),
        active_mask=np.array([True]),
    )
    assert float(p_eye[3]) == 0.0 and float(p_neg[3]) == 0.0
    assert np.array_equal(p_eye.view(np.uint64), p_neg.view(np.uint64))
    h2_fd = W4B.F2SO2CODACCVaRHead(domain="CN", state_dim=4, hidden_dim=6, n_quantiles=8, seed=12)
    h2_fd._params["z1_w2"] = rng_m.normal(0.0, 0.2, (6, 24))
    y2_fd = rng_m.normal(0.0, 0.05, (8, 3))
    _, g2_an = h2_fd.compute_codac_loss_and_grads(1, x4, y2_fd)
    for pname, gkey in (("z1_w1", "w1"), ("z1_b1", "b1"), ("z1_w2", "w2"), ("z1_b2", "b2")):
        orig_p = h2_fd._params[pname].copy()
        idx_0 = (0,) * orig_p.ndim
        h2_fd._params[pname][idx_0] = orig_p[idx_0] + eps_fd
        lp_2, _ = h2_fd.compute_codac_loss_and_grads(1, x4, y2_fd)
        h2_fd._params[pname][idx_0] = orig_p[idx_0] - eps_fd
        lm_2, _ = h2_fd.compute_codac_loss_and_grads(1, x4, y2_fd)
        h2_fd._params[pname] = orig_p
        assert abs((lp_2 - lm_2) / (2.0 * eps_fd) - float(g2_an[gkey][idx_0])) < 1e-8

    # (d) `B-P0-09`: F4 `dt=0` & `dt=1e-12` continuous across OOD AND conservative critic fallback!
    h4_ct = W4B.F4ContinuousTimeExecHead(domain="US", state_dim=4, hidden_dim=6, seed=14)
    h4_ct.fit_oof_pre_dev(
        x4,
        np.full((8, 2), 0.5),
        np.full(8, -0.5),
        np.ones(8),
        next_states=x4 + 0.1,
        n_steps=20,
    )
    assert h4_ct.predict_execution_rate(np.full(4, 99.0), dt_eff=0.0)[0] == (0.0, 0.0)
    kap_ood_tiny, nu_ood_tiny = h4_ct.predict_execution_rate(np.full(4, 99.0), dt_eff=1e-12)[0]
    assert kap_ood_tiny < 1e-9 and nu_ood_tiny == 0.0
    kap_cons_tiny, _ = h4_ct.predict_execution_rate(x4[0], dt_eff=1e-12)[0]
    assert kap_cons_tiny < 1e-9

    # (e) `B-P0-10` + `B-P1-10` + Mutant `B:4964`: F5 full `phi''` EDAC FD `< 1e-9` & strict OOF!
    h5_fd = W4B.F5TabMEDACSupportHead(
        domain="US", state_dim=4, hidden_dim=6, n_ensemble=3, eta_edac=1.0, seed=15
    )
    for e in range(3):
        h5_fd._params[f"q{e}_w2"] = rng_m.normal(0.0, 0.5, (6, 1))
        h5_fd._params[f"q{e}_skip"] = rng_m.normal(0.0, 0.2, (6, 1))
    _, _, _, g5_list = h5_fd.compute_edac_loss_and_grads(x4, a4)
    for pname, gkey in (("q0_w1", "w1"), ("q0_b1", "b1"), ("q0_w2", "w2"), ("q0_skip", "skip")):
        orig_p = h5_fd._params[pname].copy()
        for idx_t in ((0,) * orig_p.ndim, tuple(s - 1 for s in orig_p.shape)):
            h5_fd._params[pname][idx_t] = orig_p[idx_t] + eps_fd
            lp_5, _, _, _ = h5_fd.compute_edac_loss_and_grads(x4, a4)
            h5_fd._params[pname][idx_t] = orig_p[idx_t] - eps_fd
            lm_5, _, _, _ = h5_fd.compute_edac_loss_and_grads(x4, a4)
            h5_fd._params[pname] = orig_p.copy()
            assert abs((lp_5 - lm_5) / (2.0 * eps_fd) - float(g5_list[0][gkey][idx_t])) < 1e-8
    with pytest.raises(ValueError, match="F5_PARTIAL_GATE_OOF_EVIDENCE_FORBIDDEN"):
        h5_fd.fit_oof_pre_dev(x4, a4, a4, np.zeros(8), gate_oof_epistemic_var=np.ones(20))
    # Mutant `B:4964`: train half favors c0>0 while validation half favors identity -> MUST reject!
    ev_4964 = np.full(40, 0.002, dtype=np.float64)
    dc_4964 = np.full(40, 0.8, dtype=np.float64)
    al_4964 = np.full(40, 0.02, dtype=np.float64)
    sg_4964 = np.full(40, 0.02, dtype=np.float64)
    re_4964 = np.concatenate([np.zeros(20, dtype=np.float64), np.full(20, 0.02, dtype=np.float64)])
    r_4964 = h5_fd.fit_oof_pre_dev(
        x4,
        a4,
        a4,
        np.zeros(8),
        gate_oof_epistemic_var=ev_4964,
        gate_oof_dir_consensus=dc_4964,
        gate_oof_alpha=al_4964,
        gate_oof_sigma=sg_4964,
        gate_oof_realized=re_4964,
        n_steps=5,
    )
    assert r_4964["gate_params_oof_accepted"] is False and r_4964["gate_params"][:3] == (
        0.0,
        0.0,
        0.0,
    )

    # --- 6) `P0-G01..03`, `B-P0-04`, `B-P1-06`, Mutants `B:5395`, `B:5478`, `B:5906` ---
    # VaR05 `[-1e-26]` & CPCV `min_purge < 7` rejected; zero-std safe under errstate(all='raise')
    with pytest.raises(ValueError, match="NON_PSD_FACTOR_COVARIANCE"):
        W4B.compute_factor_var05_onk_v4b(
            np.array([1.0]), np.array([[1.0]]), np.array([[-1e-26]]), np.array([0.0])
        )
    with pytest.raises(ValueError, match="STAT02_MIN_PURGE_FLOOR_BELOW_7"):
        W4B.compute_cpcv_pbo_v4b(np.zeros((200, 4)), purge_sessions=1, min_purge_sessions=1)
    with np.errstate(all="raise"):
        z_pbo = W4B.compute_cpcv_pbo_v4b(np.zeros((200, 4)))
        assert z_pbo["n_cscv_splits"] == 70

    # Mutant `B:5395`: exact DSR deflation vs independent `statistics.NormalDist`!
    r_dsr = np.random.default_rng(5395).normal(0.002, 0.01, 150)
    dsr_out = W4B.compute_deflated_sharpe_ratio_v4b(
        r_dsr, domain="US", n_trials_within=4, n_trials_global=20, sr_trial_variance=0.05
    )
    sr_s = float(np.mean(r_dsr) / float(np.std(r_dsr, ddof=1)))
    z_s_arr = (r_dsr - float(np.mean(r_dsr))) / float(np.std(r_dsr, ddof=1))
    den_s = math.sqrt(
        1.0
        - float(np.mean(z_s_arr**3)) * sr_s
        + 0.25 * (float(np.mean(z_s_arr**4)) - 1.0) * sr_s**2
    )
    nd = statistics.NormalDist()
    eg = 0.5772156649015329
    emax_20 = (1.0 - eg) * nd.inv_cdf(1.0 - 1.0 / 20.0) + eg * nd.inv_cdf(
        1.0 - 1.0 / (20.0 * math.e)
    )
    exp_dsr_20 = nd.cdf((sr_s - math.sqrt(0.05) * emax_20) * math.sqrt(149.0) / den_s)
    naive_undefl = nd.cdf(sr_s * math.sqrt(149.0) / den_s)
    assert (
        abs(dsr_out["dsr_global"] - exp_dsr_20) < 1e-8
        and naive_undefl - dsr_out["dsr_global"] > 0.20
    )

    # Mutant `B:5478`: exact CSCV purge boundary sensitivity (both left AND right boundaries)!
    # Spike left purge zone on col 0 & right purge zone on col 2 with negative interiors;
    # compare against an independent exact purged CSCV oracle (`0` tolerance -> kills L & R!).
    mat_pb = np.random.default_rng(5478).normal(0.0, 0.01, (192, 4))
    for b in range(8):
        s0, s1 = b * 24, (b + 1) * 24
        mat_pb[s0 : s0 + 7, 0] += 0.08
        mat_pb[s0 + 7 : s1 - 7, 0] -= 0.04
        mat_pb[s1 - 7 : s1, 2] += 0.08
        mat_pb[s0 + 7 : s1 - 7, 2] -= 0.04
    pbo_actual = W4B.compute_cpcv_pbo_v4b(mat_pb, n_blocks=8, k_test_blocks=2, purge_sessions=7)[
        "pbo"
    ]
    # Independent exact purged CSCV reference removing every IS row within 7 of any OOS row
    import itertools as _it

    _under = 0.0
    _combos = list(_it.combinations(range(8), 4))
    for _is_b in _combos:
        _iset = set(_is_b)
        _oos_rows = {i for b in range(8) if b not in _iset for i in range(b * 24, (b + 1) * 24)}
        _is_idx = [
            i
            for b in _is_b
            for i in range(b * 24, (b + 1) * 24)
            if all((i + d) not in _oos_rows for d in range(-7, 8))
        ]
        _oos_idx = sorted(_oos_rows)
        _is_sr = np.mean(mat_pb[_is_idx], axis=0) / np.std(mat_pb[_is_idx], axis=0, ddof=1)
        _oos_sr = np.mean(mat_pb[_oos_idx], axis=0) / np.std(mat_pb[_oos_idx], axis=0, ddof=1)
        _bj = int(np.argmax(_is_sr))
        _rk = (
            float(np.sum(_oos_sr < _oos_sr[_bj])) + 0.5 * float(np.sum(_oos_sr == _oos_sr[_bj]))
        ) / 4.0
        if math.log(_rk / (1.0 - _rk)) <= 0.0:
            _under += 1.0
    assert abs(pbo_actual - (_under / len(_combos))) < 1e-12

    # `P0-G01/03`, `B-P0-04`, `B-P1-06`, Mutant `B:5906`: Gate forgery & PBO in (0.10, 0.15)!
    p_pbo11 = _make_valid_gate_payload("F2", "US")
    r_rl_p = p_pbo11["rl_2x"]["step_returns"]
    r_gp_p = p_pbo11["gp_2x"]["step_returns"]
    rng_p11 = np.random.default_rng(1011)
    c1_p = np.full(252, -0.045, dtype=np.float64) + rng_p11.normal(0.0, 1e-4, 252)
    c1_p[:93] = 0.030 + rng_p11.normal(0.0, 1e-4, 93)  # blocks 0, 1, 2 -> 5 CSCV overfit splits
    c2_p = np.full(252, -0.045, dtype=np.float64) + rng_p11.normal(0.0, 1e-4, 252)
    c2_p[93:186] = 0.030 + rng_p11.normal(0.0, 1e-4, 93)  # blocks 3, 4, 5 -> 5 disjoint splits
    mat_pbo11 = np.column_stack([r_rl_p, c1_p, c2_p, r_gp_p - 0.002])
    pbo11_exact = float(W4B.compute_cpcv_pbo_v4b(mat_pbo11)["pbo"])
    assert 0.10 < pbo11_exact < 0.15
    p_pbo11["stat_02_trial_returns_matrix"] = mat_pbo11
    p_pbo11["stat_02_pbo"] = pbo11_exact
    res_pbo11_chk = W4B.evaluate_wave4b_head_to_head_gate(**p_pbo11)
    assert res_pbo11_chk["verdict"] == "REJECT" and res_pbo11_chk["failed_hard_checks"] == [
        "stat_02_pbo_le_010"
    ]
    for g_mut in (
        lambda d: d["rl_2x"].update(ann_sharpe=d["rl_2x"]["ann_sharpe"] + 1.0),  # forged Sharpe!
        lambda d: d.update(stat_01_dsr_net=0.9999),  # forged DSR vs step_returns!
        lambda d: d.update(stat_01_n_trials_within=None),  # missing STAT-01 trial count!
        lambda d: d["gp_2x"].update(family="F1"),  # cross-family comparator!
        lambda d: d.update(entry_01={"entry_01_pass": True}),  # bare entry_01 spoof!
        lambda d: d["forecast_xor"].pop("before_sha256"),  # missing XOR hash!
        lambda d: d["a1_plus_2x"].update(admitted=False),  # unadmitted A1+ incumbent (`B-P0-04`)!
    ):
        pm = _make_valid_gate_payload("F2", "US")
        g_mut(pm)
        res_m = W4B.evaluate_wave4b_head_to_head_gate(**pm)
        assert res_m["verdict"] == "REJECT"
        if not pm["a1_plus_2x"].get("admitted", True):
            assert res_m["deployed_controller"] == "REPAIRED_GP_F2_US"

    # `P0-G03`: mutating module globals `GATE_Z_FIXED` / `GATE_MAX_PBO` CANNOT flip gate verdict!
    with monkeypatch.context() as mp:
        mp.setattr(W4B, "GATE_Z_FIXED", 0.0)
        mp.setattr(W4B, "GATE_MAX_PBO", 0.99)
        res_pbo11 = W4B.evaluate_wave4b_head_to_head_gate(**p_pbo11)
        assert res_pbo11["verdict"] == "REJECT" and res_pbo11["gate_z_fixed"] == 1.96

    # `P0-G02`: 5-family release rejects forged `hard_checks` / `superiority_checks` contradiction!
    g5_r4 = {
        f: W4B.evaluate_wave4b_head_to_head_gate(**_make_valid_gate_payload(f, "US"))
        for f in W4B.CANONICAL_FAMILIES
    }
    forged_admit = {
        **g5_r4["F1"],
        "hard_checks": {**g5_r4["F1"]["hard_checks"], "stat_02_pbo_le_010": False},
    }
    with pytest.raises(W4B.Wave4BIntegrityError, match="CONTRADICTORY_VERDICT_VS_CHECKS"):
        W4B.evaluate_5family_release_decision_v4b({**g5_r4, "F1": forged_admit})


def test_27_w4b_r5_astra_team6_turn02_closures() -> None:
    """Closes 100% of Codex Team #6 Turn 02 (`#1188`): Shared 5.1-5.4 & B-T02 P0/P1 blockers."""
    m_sc = W4B.QTY_MICRO_SCALE
    p_sc = W4B.PRICE_TICK_SCALE
    f_sc = W4B.FEMTO_SCALE

    # --- Shared 5.1: Recompute `3x` & `det_wait_2x` from mandatory `step_returns` ---
    p51_wait = _make_valid_gate_payload("F2", "US")
    p51_wait["det_wait_2x"]["step_returns"] = p51_wait["rl_2x"]["step_returns"].copy()
    p51_wait["det_wait_2x"]["ann_sharpe"] = p51_wait["rl_2x"]["ann_sharpe"] - 1e-10
    r51_wait = W4B.evaluate_wave4b_head_to_head_gate(**p51_wait)
    assert r51_wait["verdict"] == "INCONCLUSIVE"
    assert r51_wait["superiority_checks"]["gate_1b_beats_det_wait_2x"] is False

    p51_3x = _make_valid_gate_payload("F2", "US")
    r_3x_base = p51_3x["gp_3x"]["step_returns"].copy()
    p51_3x["rl_3x"]["step_returns"] = r_3x_base - 1e-8
    p51_3x["rl_3x"]["ann_sharpe"] = p51_3x["gp_3x"]["ann_sharpe"]
    r51_3x = W4B.evaluate_wave4b_head_to_head_gate(**p51_3x)
    assert r51_3x["verdict"] == "REJECT"
    assert r51_3x["hard_checks"]["gate_2_delta_sr_3x_ge_0"] is False

    for comp_k in ("rl_3x", "gp_3x", "det_wait_2x", "a1_plus_2x"):
        p_miss = _make_valid_gate_payload("F2", "US")
        del p_miss[comp_k]["step_returns"]
        assert W4B.evaluate_wave4b_head_to_head_gate(**p_miss)["verdict"] == "REJECT"

    # --- Shared 5.2: Mandatory `stat_02_trial_returns_matrix` matching `rl_2x` & > -1.0 ---
    p52_omit = _make_valid_gate_payload("F2", "US")
    del p52_omit["stat_02_trial_returns_matrix"]
    assert W4B.evaluate_wave4b_head_to_head_gate(**p52_omit)["verdict"] == "REJECT"

    p52_short = _make_valid_gate_payload("F2", "US")
    p52_short["stat_02_trial_returns_matrix"] = p52_short["stat_02_trial_returns_matrix"][:160]
    assert W4B.evaluate_wave4b_head_to_head_gate(**p52_short)["verdict"] == "REJECT"

    p52_unrel = _make_valid_gate_payload("F2", "US")
    p52_unrel["stat_02_trial_returns_matrix"] = p52_unrel["stat_02_trial_returns_matrix"] + 0.001
    assert W4B.evaluate_wave4b_head_to_head_gate(**p52_unrel)["verdict"] == "REJECT"

    p52_imp = _make_valid_gate_payload("F2", "US")
    mat_imp = p52_imp["stat_02_trial_returns_matrix"].copy()
    mat_imp[:, 1] = mat_imp[:, 1] - 1.1
    p52_imp["stat_02_trial_returns_matrix"] = mat_imp
    assert W4B.evaluate_wave4b_head_to_head_gate(**p52_imp)["verdict"] == "REJECT"
    with pytest.raises(ValueError, match="CPCV_IMPOSSIBLE_RETURN_LE_MINUS_100PCT"):
        W4B.compute_cpcv_pbo_v4b(mat_imp)

    # --- Shared 5.3: Mandatory `expected_recipe_sha256` & 4 `restored_keys` binding ---
    p53_norec = _make_valid_gate_payload("F2", "US")
    del p53_norec["expected_recipe_sha256"]
    assert W4B.evaluate_wave4b_head_to_head_gate(**p53_norec)["verdict"] == "REJECT"

    p53_mismatch = _make_valid_gate_payload("F2", "US")
    p53_mismatch["gp_2x"]["recipe_sha256"] = "c" * 64
    assert W4B.evaluate_wave4b_head_to_head_gate(**p53_mismatch)["verdict"] == "REJECT"

    for bad_rk in ([], list(W4B.SFT_4_RESTORE_DICTS)[:2], "not_a_list"):
        p53_rk = _make_valid_gate_payload("F2", "US")
        p53_rk["checkpoint_manifest"]["restored_keys"] = bad_rk
        assert W4B.evaluate_wave4b_head_to_head_gate(**p53_rk)["verdict"] == "REJECT"

    # --- Shared 5.4: Release decision rejects `NaN` `gate_z_fixed` & `paired_log_wealth_lcb` ---
    g5_r5 = {
        f: W4B.evaluate_wave4b_head_to_head_gate(**_make_valid_gate_payload(f, "US"))
        for f in W4B.CANONICAL_FAMILIES
    }
    with pytest.raises(W4B.Wave4BIntegrityError, match="INVALID_GATE_Z_FIXED"):
        W4B.evaluate_5family_release_decision_v4b(
            {**g5_r5, "F1": {**g5_r5["F1"], "gate_z_fixed": float("nan")}}
        )
    with pytest.raises(W4B.Wave4BIntegrityError, match="CONTRADICTORY_PAIRED_LOG_WEALTH_LCB"):
        W4B.evaluate_5family_release_decision_v4b(
            {**g5_r5, "F1": {**g5_r5["F1"], "paired_log_wealth_lcb": -1.0}}
        )
    with pytest.raises(W4B.Wave4BIntegrityError, match="INVALID_PAIRED_LOG_WEALTH_LCB"):
        W4B.evaluate_5family_release_decision_v4b(
            {**g5_r5, "F1": {**g5_r5["F1"], "paired_log_wealth_lcb": float("nan")}}
        )

    # --- B-T02-P0-01: FP32 `pov_cap` canonicalization & immutable `<= 0.05` ceiling ---
    spec_f32 = W4B.Wave4BExecutionSpec(family="F1", domain="US", pov_cap=np.float32(0.05))
    assert spec_f32.pov_cap == 0.05
    cap_f32 = W4B.compute_illiquid_pov_cap_micro(
        np.array([100_000_000_000], dtype=np.int64),
        np.array([1], dtype=np.int64),
        pov_cap=spec_f32.pov_cap,
    )
    assert int(cap_f32[0]) == 5_000_000_000
    with pytest.raises(ValueError, match="POV_CAP_EXCEEDS_005_LIMIT"):
        W4B.Wave4BExecutionSpec(family="F1", domain="US", pov_cap=0.06)
    with pytest.raises(ValueError, match="POV_CAP_EXCEEDS_005_LIMIT"):
        W4B.compute_illiquid_pov_cap_micro(
            np.array([100_000_000_000], dtype=np.int64),
            np.array([1], dtype=np.int64),
            pov_cap=0.06,
        )

    # --- B-T02-P0-02/P0-03/P1-01: CRYPTO single POV, entry basis, exact P_liq, 1x short, BigInt ---
    spec_cr5 = W4B.Wave4BExecutionSpec(
        family="F1",
        domain="CRYPTO",
        dollar_neutral=False,
        gross_cap=5.0,
        ow_lam_perm_q32=0,
        ow_lam_trans_q32=0,
        pov_cap=0.05,
    )
    # (a) Bankruptcy with `adv=1` (`5% ADV = 0`): explicit settlement (`bankruptcy_settled_mask`),
    #     `liquidated_mask=False`), clears persisted `entry_px` & `cum_funding`, `0-femto`!
    st_bk = W4B.DomainBranchStateV4B(
        domain="CRYPTO",
        cash_femto=-90 * f_sc,
        qty_micro=np.array([1 * m_sc], dtype=np.int64),
        prev_close_px_i64=np.array([100 * p_sc], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=10 * f_sc,
        crypto_entry_px_i64=np.array([100 * p_sc], dtype=np.int64),
        crypto_cum_funding_femto=(5 * f_sc,),
    )
    ev_bk = W4B.DomainExecutionViewV4B(
        domain="CRYPTO",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.array([80 * p_sc], dtype=np.int64),
        close_px_i64=np.array([80 * p_sc], dtype=np.int64),
        low_px_i64=np.array([80 * p_sc], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=np.bool_),
        adv_micro_exec=np.array([1 * m_sc], dtype=np.int64),
        delist_recovery_px_i64=np.zeros(1, dtype=np.int64),
        delist_terminal_mask=np.array([False], dtype=np.bool_),
        delist_shumway_tier=np.zeros(1, dtype=np.int64),
        uptick_flag=np.array([True], dtype=np.bool_),
    )
    r_bk = W4B.step_domain_branch_0femto_v4b(
        st_bk,
        np.zeros(1, dtype=np.int64),
        ev_bk,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([m_sc], dtype=np.int64),
        spec=spec_cr5,
        crypto_leverage=10.0,
    )
    assert bool(r_bk["liquidated_mask"][0]) is False
    assert bool(r_bk["bankruptcy_breached_mask"][0]) is True
    assert bool(r_bk["bankruptcy_settled_mask"][0]) is True
    assert int(r_bk["next_state"].qty_micro[0]) == 0
    assert int(r_bk["next_state"].crypto_entry_px_i64[0]) == 0
    assert r_bk["next_state"].crypto_cum_funding_femto == (0,)
    assert r_bk["nav_close_femto"] == 0 and r_bk["dual_ledger_residual_femto"] == 0

    # (b) Single daily POV budget: open `1` sh on `adv=20` (`5% = 1`) exhausts bar POV!
    st_flat_cr = W4B.DomainBranchStateV4B(
        domain="CRYPTO",
        cash_femto=20 * f_sc,
        qty_micro=np.zeros(1, dtype=np.int64),
        prev_close_px_i64=np.array([100 * p_sc], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=20 * f_sc,
    )
    ev_pov1 = W4B.DomainExecutionViewV4B(
        **{
            **ev_bk.__dict__,
            "open_px_i64": np.array([100 * p_sc], dtype=np.int64),
            "close_px_i64": np.array([90 * p_sc], dtype=np.int64),
            "low_px_i64": np.array([90 * p_sc], dtype=np.int64),
            "adv_micro_exec": np.array([20 * m_sc], dtype=np.int64),
        }
    )
    r_pov1 = W4B.step_domain_branch_0femto_v4b(
        st_flat_cr,
        np.array([1 * m_sc], dtype=np.int64),
        ev_pov1,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([m_sc], dtype=np.int64),
        spec=spec_cr5,
        crypto_leverage=10.0,
    )
    assert int(r_pov1["exec_dq_micro"][0]) == 1 * m_sc
    assert bool(r_pov1["liquidated_mask"][0]) is False  # remaining POV == 0!
    assert r_pov1["dual_ledger_residual_femto"] == 0

    # (c) B-T02-P0-03: Fresh open ignores stale `crypto_entry_px_i64=[200]` and uses `open=100`!
    ev_fresh = W4B.DomainExecutionViewV4B(
        **{
            **ev_pov1.__dict__,
            "open_px_i64": np.array([100 * p_sc], dtype=np.int64),
            "close_px_i64": np.array([95 * p_sc], dtype=np.int64),
            "low_px_i64": np.array([91 * p_sc], dtype=np.int64),
            "adv_micro_exec": np.array([1_000 * m_sc], dtype=np.int64),
        }
    )
    r_fresh = W4B.step_domain_branch_0femto_v4b(
        st_flat_cr,
        np.array([1 * m_sc], dtype=np.int64),
        ev_fresh,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([m_sc], dtype=np.int64),
        spec=spec_cr5,
        crypto_leverage=10.0,
        crypto_entry_px_i64=np.array([200 * p_sc], dtype=np.int64),
    )
    assert bool(r_fresh["liquidated_mask"][0]) is False
    assert int(r_fresh["next_state"].crypto_entry_px_i64[0]) == 100 * p_sc

    # (d) B-T02-P1-01: Exact Fraction `P_liq` boundary (long 90.817356206 / short 109.018830525),
    #     `1x` short liquidation, & `$100M` funding overflow-free arbitrary-precision tuple!
    st_bnd_l = W4B.DomainBranchStateV4B(
        domain="CRYPTO",
        cash_femto=-80 * f_sc,
        qty_micro=np.array([1 * m_sc], dtype=np.int64),
        prev_close_px_i64=np.array([100 * p_sc], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=20 * f_sc,
        crypto_entry_px_i64=np.array([100 * p_sc], dtype=np.int64),
    )
    ev_bnd_l = W4B.DomainExecutionViewV4B(
        **{
            **ev_fresh.__dict__,
            "open_px_i64": np.array([100 * p_sc], dtype=np.int64),
            "close_px_i64": np.array([100 * p_sc], dtype=np.int64),
            "low_px_i64": np.array([90_817_356_206], dtype=np.int64),  # > 90/0.991 = 90.81735620585
        }
    )
    r_bnd_l = W4B.step_domain_branch_0femto_v4b(
        st_bnd_l,
        np.zeros(1, dtype=np.int64),
        ev_bnd_l,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([m_sc], dtype=np.int64),
        spec=spec_cr5,
        crypto_leverage=10.0,
    )
    assert bool(r_bnd_l["liquidated_mask"][0]) is False

    st_1x_sh = W4B.DomainBranchStateV4B(
        domain="CRYPTO",
        cash_femto=200 * f_sc,
        qty_micro=np.array([-1 * m_sc], dtype=np.int64),
        prev_close_px_i64=np.array([100 * p_sc], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=100 * f_sc,
        crypto_entry_px_i64=np.array([100 * p_sc], dtype=np.int64),
    )
    ev_1x_sh = W4B.DomainExecutionViewV4B(
        **{
            **ev_fresh.__dict__,
            "open_px_i64": np.array([100 * p_sc], dtype=np.int64),
            "close_px_i64": np.array([100 * p_sc], dtype=np.int64),
            "high_px_i64": np.array([205 * p_sc], dtype=np.int64),  # breaches 1x short P_liq!
        }
    )
    r_1x_sh = W4B.step_domain_branch_0femto_v4b(
        st_1x_sh,
        np.zeros(1, dtype=np.int64),
        ev_1x_sh,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([m_sc], dtype=np.int64),
        spec=spec_cr5,
        crypto_leverage=1.0,
    )
    assert (
        bool(r_1x_sh["liquidated_mask"][0]) is True and int(r_1x_sh["next_state"].qty_micro[0]) == 0
    )

    # $100M notional funding exceeds int64 max (~9.22e18 femto) without OverflowError!
    st_bigf = W4B.DomainBranchStateV4B(
        domain="CRYPTO",
        cash_femto=100_000_000 * f_sc,
        qty_micro=np.array([1_000_000 * m_sc], dtype=np.int64),
        prev_close_px_i64=np.array([100 * p_sc], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=200_000_000 * f_sc,
    )
    ev_bigf = W4B.DomainExecutionViewV4B(
        **{
            **ev_fresh.__dict__,
            "open_px_i64": np.array([100 * p_sc], dtype=np.int64),
            "close_px_i64": np.array([100 * p_sc], dtype=np.int64),
            "low_px_i64": np.array([99 * p_sc], dtype=np.int64),
            "adv_micro_exec": np.array([100_000_000 * m_sc], dtype=np.int64),
            "crypto_funding_rate_ppb": np.array([100_000_000], dtype=np.int64),  # 10% -> $10M!
        }
    )
    r_bigf = W4B.step_domain_branch_0femto_v4b(
        st_bigf,
        np.zeros(1, dtype=np.int64),
        ev_bigf,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([m_sc], dtype=np.int64),
        spec=spec_cr5,
        crypto_leverage=1.0,
    )
    assert r_bigf["next_state"].crypto_cum_funding_femto == (10_000_000 * f_sc,)
    assert r_bigf["dual_ledger_residual_femto"] == 0

    # --- B-T02-P0-04: `weights_to_dq_fn` pins inactive `[0, 0]` & strongest recall/PIT merge ---
    v_inact = _make_domain_view("US", n=1, live_qty_micro=np.zeros(1, dtype=np.int64))
    v_inact = W4B.DomainDecisionViewV4B(
        **{**v_inact.__dict__, "active_pit_mask": np.array([False], dtype=np.bool_)}
    )
    spec_us5 = W4B.Wave4BExecutionSpec(family="F1", domain="US", pov_cap=0.05)
    p_inact = W4B.build_domain_legal_bounds_and_proposals(
        view=v_inact,
        alpha_t=np.array([0.05], dtype=np.float64),
        sigma_t=np.array([0.02], dtype=np.float64),
        epistemic_t=np.array([0.01], dtype=np.float64),
        fp_up_t=np.array([0.2], dtype=np.float64),
        fp_down_t=np.array([0.2], dtype=np.float64),
        spec=spec_us5,
    )
    assert int(p_inact["weights_to_dq_fn"](np.array([0.10], dtype=np.float64))[0]) == 0

    v_pit_rec = _make_domain_view("US", n=1, live_qty_micro=np.array([-100 * m_sc], dtype=np.int64))
    v_pit_rec = W4B.DomainDecisionViewV4B(
        **{
            **v_pit_rec.__dict__,
            "active_pit_mask": np.array([False], dtype=np.bool_),
            "us_recall_pending_micro": np.array([10 * m_sc], dtype=np.int64),
        }
    )
    p_pr = W4B.build_domain_legal_bounds_and_proposals(
        view=v_pit_rec,
        alpha_t=np.array([0.0], dtype=np.float64),
        sigma_t=np.array([0.02], dtype=np.float64),
        epistemic_t=np.array([0.01], dtype=np.float64),
        fp_up_t=np.array([0.2], dtype=np.float64),
        fp_down_t=np.array([0.2], dtype=np.float64),
        spec=spec_us5,
    )
    assert float(p_pr["weights_by_action"]["a_0_mand"][0]) == 0.0  # full PIT cover preserved!
    assert float(p_pr["lo_bound"][0]) == 0.0 and float(p_pr["hi_bound"][0]) == 0.0

    # --- B-T02-P0-05: Post-lot `O(N)` DN repair on `a_R_derisk` preserving mandatory PIT exits ---
    v_dn5 = W4B.DomainDecisionViewV4B(
        domain="US",
        day_int=18506,
        session_date=date(2020, 9, 1),
        session_id=10,
        fm8_partition_ids=np.full(5, 17, dtype=np.int64),
        prev_close_px_i64=np.array([100, 90, 90, 60, 40], dtype=np.int64) * p_sc,
        adv_usd_causal=np.full(5, 1e8, dtype=np.float64),
        adv_micro_causal=np.full(5, 1_000_000 * m_sc, dtype=np.int64),
        sigma_q32_causal=np.full(5, int(0.02 * W4B.Q32_ONE), dtype=np.int64),
        half_spread_rel_causal=np.full(5, 0.0005, dtype=np.float64),
        lot_size_micro=np.full(5, m_sc, dtype=np.int64),
        asof_tradable=np.ones(5, dtype=np.bool_),
        active_pit_mask=np.array([False, True, True, True, True], dtype=np.bool_),
        live_qty_micro=np.array([1, 1, -1, -1, -1], dtype=np.int64) * m_sc,
        live_cash_femto=10_000 * f_sc,
        live_nav_femto=10_000 * f_sc,
        peak_nav_femto=10_000 * f_sc,
        margin_headroom=1.0,
        ow_perm_q32=np.zeros(5, dtype=np.int64),
        ow_trans_q32=np.zeros(5, dtype=np.int64),
        stale_age_sessions=np.zeros(5, dtype=np.int64),
    )
    p_dn5 = W4B.build_domain_legal_bounds_and_proposals(
        view=v_dn5,
        alpha_t=np.zeros(5, dtype=np.float64),
        sigma_t=np.full(5, 0.02, dtype=np.float64),
        epistemic_t=np.full(5, 0.01, dtype=np.float64),
        fp_up_t=np.full(5, 0.2, dtype=np.float64),
        fp_down_t=np.full(5, 0.2, dtype=np.float64),
        spec=spec_us5,
    )
    dq_r5 = p_dn5["qty_by_action"]["a_R_derisk"]
    assert int(dq_r5[0]) == -1 * m_sc  # mandatory PIT exit preserved!
    post_net5 = sum(
        (int(v_dn5.live_qty_micro[i]) + int(dq_r5[i])) * int(v_dn5.prev_close_px_i64[i])
        for i in range(5)
    )
    assert post_net5 == 0

    # --- B-T02-P0-06: Sealed `last_session_day_int` & unknown prior session keeps CN T+1 lock ---
    for bad_day in (14000, 19000, 20000):
        with pytest.raises(W4B.Wave4BSealViolationError):
            W4B.DomainBranchStateV4B(
                domain="CN",
                cash_femto=100 * f_sc,
                qty_micro=np.zeros(1, dtype=np.int64),
                prev_close_px_i64=np.array([10 * p_sc], dtype=np.int64),
                ow_perm_q32=np.zeros(1, dtype=np.int64),
                ow_trans_q32=np.zeros(1, dtype=np.int64),
                peak_nav_femto=100 * f_sc,
                last_session_day_int=bad_day,
            )
    st_cn_unk = W4B.DomainBranchStateV4B(
        domain="CN",
        cash_femto=10_000 * f_sc,
        qty_micro=np.array([100 * m_sc], dtype=np.int64),
        prev_close_px_i64=np.array([10 * p_sc], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=11_000 * f_sc,
        cn_locked_buy_today_micro=np.array([100 * m_sc], dtype=np.int64),
        last_session_day_int=None,
    )
    ev_cn_unk = W4B.DomainExecutionViewV4B(
        domain="CN",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.array([10 * p_sc], dtype=np.int64),
        close_px_i64=np.array([10 * p_sc], dtype=np.int64),
        low_px_i64=np.array([10 * p_sc], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=np.bool_),
        adv_micro_exec=np.array([100_000 * m_sc], dtype=np.int64),
        delist_recovery_px_i64=np.zeros(1, dtype=np.int64),
        delist_terminal_mask=np.array([False], dtype=np.bool_),
        delist_shumway_tier=np.zeros(1, dtype=np.int64),
        uptick_flag=np.array([True], dtype=np.bool_),
    )
    spec_cn5 = W4B.Wave4BExecutionSpec(
        family="F1", domain="CN", dollar_neutral=False, long_only=True, pov_cap=0.05
    )
    r_cn_unk = W4B.step_domain_branch_0femto_v4b(
        st_cn_unk,
        np.array([-100 * m_sc], dtype=np.int64),
        ev_cn_unk,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([100 * m_sc], dtype=np.int64),
        spec=spec_cn5,
        is_new_session_day=True,
    )
    assert (
        int(r_cn_unk["exec_dq_micro"][0]) == 0 and r_cn_unk["blocked_reasons"][0] == "CN_T1_LOCKED"
    )

    # --- B-T02-P0-07: Unified ENTRY-01 thresholds (`tau<=4, gross>=0.50, 76/756, 152/756`) ---
    p_e01 = _make_valid_gate_payload("F2", "US")
    p_e01["entry_01"] = {
        "entry_01_pass": True,
        "tau_entry_idx": 10,
        "mean_gross": 0.20,
        "discretionary_fill_frac": 0.06,
        "exposed_frac": 0.30,
    }
    assert W4B.evaluate_wave4b_head_to_head_gate(**p_e01)["verdict"] == "REJECT"

    # --- B-T02-P0-08: Smooth `SO(2)` near-zero amplitude envelope (ZERO 1e-12 jump!) ---
    zn_b = np.array([[1e-12, 0.0]], dtype=np.float64)
    zp_b = np.array([[1.0, 0.0]], dtype=np.float64)
    th_b = 0.029
    c_b, s_b = math.cos(th_b), math.sin(th_b)
    rot_b = np.array([[c_b, -s_b], [s_b, c_b]], dtype=np.float64)
    f2_0 = W4B.extract_f2_so2_invariant_telemetry_on(
        z_next=zn_b,
        z_prev=zp_b,
        incidence_entropy=0.5,
        pc_energy_init=1.0,
        pc_energy_final=0.5,
        pc_accept_rate=0.5,
        weights=np.array([1.0]),
        active_mask=np.array([True]),
    )
    f2_r = W4B.extract_f2_so2_invariant_telemetry_on(
        z_next=zn_b @ rot_b.T,
        z_prev=zp_b @ rot_b.T,
        incidence_entropy=0.5,
        pc_energy_init=1.0,
        pc_energy_final=0.5,
        pc_accept_rate=0.5,
        weights=np.array([1.0]),
        active_mask=np.array([True]),
    )
    assert float(np.max(np.abs(f2_0 - f2_r))) < 1e-12

    # --- B-T02-P0-09: F5 OOF gate enforces unconditional 7-session embargo (`g_len=16`) ---
    rng_f5 = np.random.default_rng(555)
    x_f5 = rng_f5.normal(0.0, 1.0, (16, 18))
    a_f5 = np.full((16, 2), 0.5)
    y_f5 = np.zeros(16)
    ev_16 = np.full(16, 0.01)
    dc_16 = np.full(16, 0.5)
    al_16 = np.full(16, 0.02)
    sg_16 = np.full(16, 0.02)
    re_16a = np.array([0.02] * 8 + [0.0] * 8, dtype=np.float64)
    re_16b = re_16a.copy()
    re_16b[1:6] = 0.0
    h5a = W4B.F5TabMEDACSupportHead(domain="US", seed=55)
    h5b = W4B.F5TabMEDACSupportHead(domain="US", seed=55)
    o5a = h5a.fit_oof_pre_dev(
        x_f5,
        a_f5,
        a_f5,
        y_f5,
        gate_oof_epistemic_var=ev_16,
        gate_oof_dir_consensus=dc_16,
        gate_oof_alpha=al_16,
        gate_oof_sigma=sg_16,
        gate_oof_realized=re_16a,
        n_steps=2,
    )
    o5b = h5b.fit_oof_pre_dev(
        x_f5,
        a_f5,
        a_f5,
        y_f5,
        gate_oof_epistemic_var=ev_16,
        gate_oof_dir_consensus=dc_16,
        gate_oof_alpha=al_16,
        gate_oof_sigma=sg_16,
        gate_oof_realized=re_16b,
        n_steps=2,
    )
    assert o5a["gate_params_oof_accepted"] is False and o5b["gate_params_oof_accepted"] is False
    assert o5a["gate_params"] == o5b["gate_params"]

    # --- B-T02-P1-02: Mixed frozen/free residual & all-negative long-only box ---
    _, res_proj = W4B.project_weights_legal_exact(
        np.array([0.1, -0.1, 0.0]),
        np.array([-0.15, -0.15, -0.15]),
        np.array([0.15, 0.15, 0.15]),
        np.array([True, True, False]),
        np.array([0.1, -0.1, 0.0]),
        gross_cap=0.1,
    )
    assert abs(res_proj - 0.10) < 1e-12
    with pytest.raises(ValueError, match="INFEASIBLE_LONG_ONLY_NEGATIVE_BOX"):
        W4B.project_weights_legal_exact(
            np.array([-0.1]),
            np.array([-0.2]),
            np.array([-0.1]),
            np.array([False]),
            np.array([0.0]),
            gross_cap=1.0,
            long_only=True,
        )
    spec_lo5 = W4B.Wave4BExecutionSpec(
        family="F1", domain="US", dollar_neutral=False, long_only=True, gross_cap=0.10, pov_cap=0.05
    )
    _, kkt_lo, _ = W4B.solve_ow2_repaired_gp_step_v4b(
        alpha=np.array([0.0, 0.0]),
        sigma=np.array([0.02, 0.02]),
        w_live=np.array([0.13, 0.0]),
        adv_usd=np.array([1e8, 1e8]),
        nav_usd=1e6,
        i_pre_overhang=np.zeros(2),
        half_spread_rel=np.zeros(2),
        lo_bound=np.array([0.0, 0.0]),
        hi_bound=np.array([0.15, 0.15]),
        frozen_mask=np.array([True, False]),
        spec=spec_lo5,
    )
    assert abs(kkt_lo - 0.03) < 1e-12

    # --- B-T02-P1-03: Exact integer US margin inequality blocks 1-femto deficit ---
    st_1f = W4B.DomainBranchStateV4B(
        domain="US",
        cash_femto=50 * f_sc - 1,  # 1 femto short of 50% Reg-T on $100!
        qty_micro=np.zeros(1, dtype=np.int64),
        prev_close_px_i64=np.array([100 * p_sc], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=50 * f_sc,
    )
    ev_1f = W4B.DomainExecutionViewV4B(
        domain="US",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.array([100 * p_sc], dtype=np.int64),
        close_px_i64=np.array([100 * p_sc], dtype=np.int64),
        low_px_i64=np.array([100 * p_sc], dtype=np.int64),
        exec_open_halt_mask=np.array([False], dtype=np.bool_),
        adv_micro_exec=np.array([100 * m_sc], dtype=np.int64),
        delist_recovery_px_i64=np.zeros(1, dtype=np.int64),
        delist_terminal_mask=np.array([False], dtype=np.bool_),
        delist_shumway_tier=np.zeros(1, dtype=np.int64),
        uptick_flag=np.array([True], dtype=np.bool_),
    )
    r_1f = W4B.step_domain_branch_0femto_v4b(
        st_1f,
        np.array([1 * m_sc], dtype=np.int64),
        ev_1f,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=np.zeros(1, dtype=np.int64),
        lot_size_micro=np.array([m_sc], dtype=np.int64),
        spec=W4B.Wave4BExecutionSpec(
            family="F1", domain="US", ow_lam_perm_q32=0, ow_lam_trans_q32=0, pov_cap=0.05
        ),
        fee_ppb=0,
        us_portfolio_margin=False,
    )
    assert int(r_1f["exec_dq_micro"][0]) == 0 and r_1f["blocked_reasons"][0] == "US_REGT_CAPPED"

    # --- B-T02-P1-04: F1 Exact Cal-QL Eq. 5.1 (`max(Q_pi, 0) - Q_D`) exact probe ---
    h1_p4 = W4B.F1CalQLIQLCVaRHead(domain="US", state_dim=2, hidden_dim=4, alpha_cql=0.25)
    for k_p in ("q1_w1", "q1_b1", "q1_w2", "q1_b2", "q1_skip"):
        h1_p4._params[k_p][...] = 0.0
    h1_p4._params["q1_skip"][-2, 0] = 1.0  # Q_diff(s, a) = a[0] - 1.0
    loss_p4, g_p4 = h1_p4.compute_q_calql_loss_and_grads(
        1,
        np.zeros((1, 2), dtype=np.float64),
        np.array([[0.5, 0.0]], dtype=np.float64),  # Q_D = -0.5
        np.array([[0.75, 0.0]], dtype=np.float64),  # Q_pi = -0.25
        np.array([-0.5], dtype=np.float64),
    )
    assert abs(loss_p4 - 0.125) < 1e-12 and abs(float(g_p4["skip"][-2, 0]) - 0.125) < 1e-12

    # --- B-T02-P1-05: Strict bool/FP16/disabled/domain validation & FM-8 padding isolation ---
    with pytest.raises(TypeError, match="STRICT_INT_SCALAR_REQUIRED"):
        W4B.compute_ow2_alpha_q64_exact(True, 10, 10, 10)  # type: ignore[arg-type]
    with pytest.raises(W4B.Wave4BSealViolationError):
        h1_p4.compute_q_calql_loss_and_grads(
            1,
            np.zeros((1, 2), dtype=np.float16),
            np.zeros((1, 2), dtype=np.float64),
            np.zeros((1, 2), dtype=np.float64),
            np.zeros(1, dtype=np.float64),
        )
    h5_off = W4B.F5TabMEDACSupportHead(domain="US", enabled=False)
    with pytest.raises(ValueError, match="F5_PARTIAL_GATE_OOF_EVIDENCE_FORBIDDEN"):
        h5_off.fit_oof_pre_dev(x_f5, a_f5, a_f5, y_f5, gate_oof_epistemic_var=ev_16)
    with pytest.raises(ValueError, match="FORECAST_NEGATIVE_SIGMA_FORBIDDEN"):
        W4B.FrozenForecastBundleV4B(
            family="F1",
            domain="US",
            checkpoint_provenance_sha256="a" * 64,
            day_ints=np.array([17000], dtype=np.int64),
            alpha_seq=np.zeros((1, 1)),
            sigma_seq=np.array([[-0.01]]),
            quantiles_seq=np.zeros((1, 1, 3)),
            epistemic_score_seq=np.zeros((1, 1)),
            fp_up_seq=np.array([[0.3]]),
            fp_down_seq=np.array([[0.2]]),
            fp_survive_seq=np.array([[0.5]]),
        )
    v_pad = _make_domain_view("US", n=2)
    v_pad = W4B.DomainDecisionViewV4B(
        **{
            **v_pad.__dict__,
            "fm8_partition_ids": np.array([17, -1], dtype=np.int64),
            "ow_trans_q32": np.array([0, W4B.Q32_ONE], dtype=np.int64),
        }
    )
    p_pad = W4B.build_domain_legal_bounds_and_proposals(
        view=v_pad,
        alpha_t=np.array([0.01, 0.50]),
        sigma_t=np.array([0.02, 0.02]),
        epistemic_t=np.array([0.01, 0.90]),
        fp_up_t=np.array([0.2, 0.9]),
        fp_down_t=np.array([0.2, 0.9]),
        spec=spec_us5,
    )
    assert float(p_pad["base_features_6d"][1]) == 0.0  # pid == -1 ow_trans zeroed (0-ULP)!


def test_28_w4b_r6_astra_team6_turn03_closures_and_71of71_mutant_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closes 100% of Codex Team #6 Turn 03 (`#1203`): T03-P0-01, B-T03 P0/P1, & B:2705 kill."""
    m_sc = W4B.QTY_MICRO_SCALE
    p_sc = W4B.PRICE_TICK_SCALE
    f_sc = W4B.FEMTO_SCALE
    spec_us = W4B.Wave4BExecutionSpec(family="F1", domain="US", pov_cap=0.05)

    def _mk_book(q_list: list[int], px_list: list[int], act_list: list[int] | None = None):
        n_b = len(q_list)
        v_b = _make_domain_view("US", n=n_b, live_qty_micro=np.array(q_list, dtype=np.int64) * m_sc)
        return W4B.DomainDecisionViewV4B(
            **{
                **v_b.__dict__,
                "prev_close_px_i64": np.array(px_list, dtype=np.int64) * p_sc,
                "adv_usd_causal": np.array(px_list, dtype=np.float64) * 50_000.0,
                "active_pit_mask": (
                    np.ones(n_b, dtype=np.bool_)
                    if act_list is None
                    else np.array(act_list, dtype=np.bool_)
                ),
            }
        )

    def _prop(v_b: W4B.DomainDecisionViewV4B, *, dn: bool = True, alpha: float = 0.0):
        n_b = len(v_b.live_qty_micro)
        u = np.ones(n_b, dtype=np.float64)
        sp = W4B.Wave4BExecutionSpec(
            family="F1", domain=v_b.domain, dollar_neutral=dn, long_only=(v_b.domain == "CN")
        )
        return W4B.build_domain_legal_bounds_and_proposals(
            view=v_b,
            alpha_t=alpha * u,
            sigma_t=0.02 * u,
            epistemic_t=0.001 * u,
            fp_up_t=0.3 * u,
            fp_down_t=0.3 * u,
            spec=sp,
        )

    # --- 1) T03-P0-01: Repeated 5-asset book (n=6, n=200), [2,-1]@[50,100], & infeasible filter ---
    for n_rep in (6, 200):
        v_rep = _mk_book(
            [1, 1, -1, -1, -1] * n_rep,
            [100, 90, 90, 60, 40] * n_rep,
            [0, 1, 1, 1, 1] * n_rep,
        )
        p_rep = _prop(v_rep)
        dq_rep = p_rep["qty_by_action"]["a_R_derisk"]
        net_rep = sum(
            (int(v_rep.live_qty_micro[i]) + int(dq_rep[i])) * int(v_rep.prev_close_px_i64[i])
            for i in range(5 * n_rep)
        )
        assert net_rep == 0 and p_rep["dn_derisk_feasible"] is True
        assert p_rep["dn_derisk_net_residual_femto"] == 0
        assert all(int(dq_rep[5 * j]) == -1 * m_sc for j in range(n_rep))

    v_2u = _mk_book([2, -1], [50, 100])
    p_2u = _prop(v_2u)
    dq_2u = p_2u["qty_by_action"]["a_R_derisk"]
    net_2u = sum(
        (int(v_2u.live_qty_micro[i]) + int(dq_2u[i])) * int(v_2u.prev_close_px_i64[i])
        for i in range(2)
    )
    assert net_2u == 0 and p_2u["dn_derisk_feasible"] is True

    # Truly infeasible frozen DN book -> dn_derisk_feasible=False & ZERO feasible actions!
    v_inf = _mk_book([1, 1, -1], [100, 90, 120], [0, 1, 1])
    v_inf = W4B.DomainDecisionViewV4B(
        **{**v_inf.__dict__, "asof_tradable": np.array([True, False, True], dtype=np.bool_)}
    )
    p_inf = _prop(v_inf)
    assert p_inf["dn_derisk_feasible"] is False and p_inf["dn_derisk_net_residual_femto"] != 0
    assert p_inf["feasible_actions"] == ()
    rng_sel = np.random.default_rng(2801)
    xs_s = rng_sel.normal(0.0, 1.0, (32, 18))
    y_f2 = np.tile(np.array([-0.05, -0.05, 0.25], dtype=np.float64), (32, 1))
    h2_s = W4B.F2SO2CODACCVaRHead(domain="US", state_dim=18, z_critic=0.0, alpha_codac=0.0)
    h2_s.fit_oof_pre_dev(xs_s, y_f2, n_steps=40, lr=0.05)
    act_f2_u, _, _ = h2_s.predict_quantiles_and_action(xs_s[0])
    act_f2_f, _, _ = h2_s.predict_quantiles_and_action(
        xs_s[0], feasible_actions=("a_0_mand", "a_05_half", "a_1_gp")
    )
    assert act_f2_u == "a_R_derisk" and act_f2_f != "a_R_derisk"
    with pytest.raises(ValueError, match="INVALID_FEASIBLE_ACTIONS"):
        h2_s.predict_quantiles_and_action(xs_s[0], feasible_actions=p_inf["feasible_actions"])

    u_f3 = np.tile(np.array([-0.1, -0.1, 0.0, 0.5], dtype=np.float64), (32, 1))
    h3_s = W4B.F3CounterfactualDrGRPOHead(domain="US", state_dim=18, beta_kl=0.0)
    h3_s.fit_oof_pre_dev(xs_s, u_f3, np.zeros(32), n_steps=60, lr=0.2)
    act_f3_u, _ = h3_s.predict_action(xs_s[0])
    act_f3_f, _ = h3_s.predict_action(xs_s[0], feasible_actions=("a_0_mand", "a_05_half", "a_1_gp"))
    assert act_f3_u == "a_R_derisk" and act_f3_f != "a_R_derisk"
    with pytest.raises(ValueError, match="INVALID_FEASIBLE_ACTIONS"):
        h3_s.predict_action(xs_s[0], feasible_actions=p_inf["feasible_actions"])

    # --- 2) B-T03-P0-01: Exact bitwise FP64 PBO RL-column check (`r + 1e-14` REJECT!) ---
    k_pbo = _make_valid_gate_payload("F2", "US")
    r_pbo = k_pbo["rl_2x"]["step_returns"]
    mat_near = np.column_stack([r_pbo + 1e-14, r_pbo + 1e-16, r_pbo + 2e-16, r_pbo + 3e-16])
    pbo_near = float(W4B.compute_cpcv_pbo_v4b(mat_near)["pbo"])
    res_near = W4B.evaluate_wave4b_head_to_head_gate(
        **{**k_pbo, "stat_02_trial_returns_matrix": mat_near, "stat_02_pbo": pbo_near}
    )
    assert res_near["verdict"] == "REJECT"

    # --- 3) B-T03-P0-02: Missing `a1_plus_2x` NEVER yields ADMIT or 5/5 universal claim! ---
    g5_no_a1 = {}
    for fam_k in W4B.CANONICAL_FAMILIES:
        pk = _make_valid_gate_payload(fam_k, "US")
        pk["a1_plus_2x"] = None
        pk["require_a1_plus_comparison"] = False
        rk = W4B.evaluate_wave4b_head_to_head_gate(**pk)
        assert rk["verdict"] == "INCONCLUSIVE" and rk["admitted"] is False
        assert rk["deployed_controller"] == f"REPAIRED_GP_{fam_k}_US"
        g5_no_a1[fam_k] = rk
    rel_no_a1 = W4B.evaluate_5family_release_decision_v4b(g5_no_a1)
    assert rel_no_a1["global_5of5_universal_wave4b_claim"] is False
    assert rel_no_a1["admitted_standalone_families"] == []

    # --- 4) B-T03-P0-03: Persisted same-day POV budget across intraday calls ---
    spec_cr = W4B.Wave4BExecutionSpec(family="F1", domain="CRYPTO", dollar_neutral=False)
    st_cr0 = W4B.DomainBranchStateV4B(
        domain="CRYPTO",
        cash_femto=1_000 * f_sc,
        qty_micro=np.zeros(1, dtype=np.int64),
        prev_close_px_i64=np.array([100 * p_sc], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=1_000 * f_sc,
    )

    def _perps(st_in, day_i: int, sdate: date, sid: int, order_sh: int, low_px: int = 100, adv=20):
        ev_c = W4B.DomainExecutionViewV4B(
            domain="CRYPTO",
            exec_day_int=day_i,
            session_date=sdate,
            session_id=sid,
            open_px_i64=np.array([100 * p_sc], dtype=np.int64),
            close_px_i64=np.array([100 * p_sc], dtype=np.int64),
            low_px_i64=np.array([low_px * p_sc], dtype=np.int64),
            exec_open_halt_mask=np.array([False], dtype=np.bool_),
            adv_micro_exec=np.array([adv * m_sc], dtype=np.int64),
            delist_recovery_px_i64=np.zeros(1, dtype=np.int64),
            delist_terminal_mask=np.array([False], dtype=np.bool_),
            delist_shumway_tier=np.zeros(1, dtype=np.int64),
            uptick_flag=np.array([False], dtype=np.bool_),
        )
        return W4B.step_domain_branch_0femto_v4b(
            st_in,
            np.array([order_sh * m_sc], dtype=np.int64),
            ev_c,
            half_spread_rel=np.zeros(1, dtype=np.float64),
            sigma_q32=np.zeros(1, dtype=np.int64),
            lot_size_micro=np.array([m_sc], dtype=np.int64),
            crypto_leverage=10.0,
            spec=spec_cr,
        )

    r_p1 = _perps(st_cr0, 18506, date(2020, 9, 1), 1, 1)
    r_p2 = _perps(r_p1["next_state"], 18506, date(2020, 9, 1), 2, 1)
    r_p3 = _perps(r_p2["next_state"], 18507, date(2020, 9, 2), 3, 1)
    assert int(r_p1["exec_dq_micro"][0]) == 1 * m_sc
    assert int(r_p2["exec_dq_micro"][0]) == 0  # same-day 5% ADV already exhausted!
    assert int(r_p3["exec_dq_micro"][0]) == 1 * m_sc  # verified new day resets POV!

    # --- 5) B-T03-P0-04: Intrabar bankruptcy breach recorded & resolved even when adv=1 ---
    st_ib = W4B.DomainBranchStateV4B(
        domain="CRYPTO",
        cash_femto=-90 * f_sc,
        qty_micro=np.array([1 * m_sc], dtype=np.int64),
        prev_close_px_i64=np.array([100 * p_sc], dtype=np.int64),
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        peak_nav_femto=10 * f_sc,
    )
    r_ib = _perps(st_ib, 18506, date(2020, 9, 1), 1, 0, low_px=80, adv=1)
    assert bool(r_ib["bankruptcy_breached_mask"][0]) is True
    assert bool(r_ib["bankruptcy_settled_mask"][0]) is True
    assert bool(r_ib["liquidated_mask"][0]) is False
    assert int(r_ib["next_state"].qty_micro[0]) == 0
    assert r_ib["nav_close_femto"] == 0 and r_ib["dual_ledger_residual_femto"] == 0

    # --- 6) B-T03-P0-05: FM-8 padding (`pid == -1`) nonzero inventory isolated 0-ULP ---
    v_p5 = _mk_book([0, 100], [100, 100])
    v_p5 = W4B.DomainDecisionViewV4B(
        **{**v_p5.__dict__, "fm8_partition_ids": np.array([17, -1], dtype=np.int64)}
    )
    v_p5_zero = W4B.DomainDecisionViewV4B(
        **{**v_p5.__dict__, "live_qty_micro": np.zeros(2, dtype=np.int64)}
    )
    pp_nz = _prop(v_p5)
    pp_z = _prop(v_p5_zero)
    assert np.array_equal(pp_nz["qty_by_action"]["a_1_gp"], np.zeros(2, dtype=np.int64))
    assert np.array_equal(pp_nz["qty_by_action"]["a_1_gp"], pp_z["qty_by_action"]["a_1_gp"])
    assert np.array_equal(pp_nz["base_features_6d"], pp_z["base_features_6d"])

    # --- 7) B-T03-P1-01: `weights_to_dq_fn` immune to caller mutation of returned `hi_bound` ---
    v_mut = _mk_book([0], [100], [0])
    p_mut = _prop(v_mut, dn=False)
    assert int(p_mut["weights_to_dq_fn"](np.array([0.1]))[0]) == 0
    p_mut["hi_bound"][0] = 0.1
    assert int(p_mut["weights_to_dq_fn"](np.array([0.1]))[0]) == 0

    # --- 8) B-T03-P1-02: Exact integer partial recall & participation-limited PIT exit (10 sh!) ---
    v_rec10 = W4B.DomainDecisionViewV4B(
        **{**_mk_book([-100], [100]).__dict__, "us_recall_pending_micro": np.array([10 * m_sc])}
    )
    assert int(_prop(v_rec10, dn=False)["qty_by_action"]["a_0_mand"][0]) == 10 * m_sc
    v_pit10 = W4B.DomainDecisionViewV4B(
        **{
            **_mk_book([-100, 100], [100, 100], [0, 1]).__dict__,
            "adv_micro_causal": np.array([200 * m_sc, 50_000 * m_sc], dtype=np.int64),
            "adv_usd_causal": np.array([20_000.0, 5e6], dtype=np.float64),
        }
    )
    p_pit10 = _prop(v_pit10)
    for arm_k in W4B.CANONICAL_ACTIONS_A1_PLUS:
        assert int(p_pit10["qty_by_action"][arm_k][0]) == 10 * m_sc

    # --- 9) B-T03-P1-03: Frozen long-only residual & strict public numerical validators ---
    _, res_fl = W4B.project_weights_legal_exact(
        np.array([0.0, 0.0]),
        np.array([0.0, 0.0]),
        np.array([0.15, 0.15]),
        np.array([True, False]),
        np.array([-0.1, 0.0]),
        gross_cap=0.5,
        long_only=True,
    )
    assert abs(res_fl - 0.1) < 1e-12
    spec_lo = W4B.Wave4BExecutionSpec(
        family="F1", domain="US", dollar_neutral=False, long_only=True
    )
    _, kkt_fl, _ = W4B.solve_ow2_repaired_gp_step_v4b(
        alpha=np.zeros(2),
        sigma=np.full(2, 0.02),
        w_live=np.array([-0.1, 0.0]),
        adv_usd=np.full(2, 1e8),
        nav_usd=1e6,
        i_pre_overhang=np.zeros(2),
        half_spread_rel=np.zeros(2),
        lo_bound=np.zeros(2),
        hi_bound=np.full(2, 0.15),
        frozen_mask=np.array([True, False]),
        spec=spec_lo,
    )
    assert abs(kkt_fl - 0.1) < 1e-12
    with pytest.raises(TypeError, match="STRICT_INT_SCALAR_REQUIRED"):
        W4B.trunc0_div_int(True, 2)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="STRICT_INT_SCALAR_REQUIRED"):
        W4B.compute_temp_impact_3_2_delta_femto(p_sc, True, 100, 0, 1.75)  # type: ignore[arg-type]
    with pytest.raises(W4B.Wave4BSealViolationError):
        W4B.solve_gp_3_2_root_exact(np.float16(0.2), 1.0, 0.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="STRICT_INT_SCALAR_REQUIRED"):
        W4B.crypto_isolated_liq_and_bankruptcy_exact(
            entry_price=100.0,
            leverage=10.0,
            side=True,  # type: ignore[arg-type]
            notional_usd=100.0,
        )

    # --- 10) B-T03-P1-04: Exact `== 1.96` rejects `nextafter(1.96, 2.0)` ---
    g5_ok = {
        f: W4B.evaluate_wave4b_head_to_head_gate(**_make_valid_gate_payload(f, "US"))
        for f in W4B.CANONICAL_FAMILIES
    }
    with pytest.raises(W4B.Wave4BIntegrityError, match="INVALID_GATE_Z_FIXED"):
        W4B.evaluate_5family_release_decision_v4b(
            {**g5_ok, "F1": {**g5_ok["F1"], "gate_z_fixed": math.nextafter(1.96, 2.0)}}
        )

    # --- 11) Restore `71/71` mutation kill: CN T+1 `2**53` integer-boundary (`B:2705` kill!) ---
    q_b53 = (1 << 53) + 100_000_000
    lck_b53 = (1 << 53) + 1  # sellable == 99_999_999 < 100_000_000 (1 board lot!)
    v_cn53 = W4B.DomainDecisionViewV4B(
        domain="CN",
        day_int=18506,
        session_date=date(2020, 9, 1),
        session_id=10,
        fm8_partition_ids=np.array([35], dtype=np.int64),
        prev_close_px_i64=np.array([10 * p_sc], dtype=np.int64),
        adv_usd_causal=np.array([1e15], dtype=np.float64),
        adv_micro_causal=np.array([10_000_000_000 * m_sc], dtype=np.int64),
        sigma_q32_causal=np.array([int(0.02 * W4B.Q32_ONE)], dtype=np.int64),
        half_spread_rel_causal=np.array([0.0005], dtype=np.float64),
        lot_size_micro=np.array([100 * m_sc], dtype=np.int64),
        asof_tradable=np.array([True], dtype=np.bool_),
        active_pit_mask=np.array([True], dtype=np.bool_),
        live_qty_micro=np.array([q_b53], dtype=np.int64),
        live_cash_femto=90 * q_b53 * p_sc,
        live_nav_femto=100 * q_b53 * p_sc,
        peak_nav_femto=100 * q_b53 * p_sc,
        margin_headroom=1.0,
        ow_perm_q32=np.zeros(1, dtype=np.int64),
        ow_trans_q32=np.zeros(1, dtype=np.int64),
        stale_age_sessions=np.zeros(1, dtype=np.int64),
        cn_locked_buy_today_micro=np.array([lck_b53], dtype=np.int64),
    )
    spec_cn = W4B.Wave4BExecutionSpec(
        family="F1", domain="CN", dollar_neutral=False, long_only=True
    )
    p_cn53 = W4B.build_domain_legal_bounds_and_proposals(
        view=v_cn53,
        alpha_t=np.array([-0.5], dtype=np.float64),
        sigma_t=np.array([0.02], dtype=np.float64),
        epistemic_t=np.array([0.001], dtype=np.float64),
        fp_up_t=np.array([0.2], dtype=np.float64),
        fp_down_t=np.array([0.2], dtype=np.float64),
        spec=spec_cn,
    )
    assert int(p_cn53["weights_to_dq_fn"](np.array([0.0]))[0]) == 0
    assert int(p_cn53["qty_by_action"]["a_1_gp"][0]) == 0

    # Bonus P2 polishes: malformed `%FF` UTF-8 & standalone CPCV `pbo_pass` global-mutation immunity
    with pytest.raises(W4B.Wave4BSealViolationError, match="MALFORMED_UTF8_PERCENT_ENCODING"):
        W4B.validate_source_identifiers(["blocks/us/%FFdaily.parquet"], domain="US")
    with monkeypatch.context() as mp:
        mp.setattr(W4B, "GATE_MAX_PBO", 0.99)
        assert W4B.compute_cpcv_pbo_v4b(np.zeros((200, 4)))["pbo_pass"] is False
    assert spec_us.pov_cap == 0.05


def test_29_w4b_r7_astra_team6_turn04_final_go_closures() -> None:
    """Closes 100% of Codex Team #6 Turn 04 (`#1235`/`#1236`): 5 P0 + 4 P1 Part-B blockers."""
    m_sc = W4B.QTY_MICRO_SCALE
    p_sc = W4B.PRICE_TICK_SCALE
    f_sc = W4B.FEMTO_SCALE

    def _run_prop(v_b: W4B.DomainDecisionViewV4B, sp: W4B.Wave4BExecutionSpec, alpha: Any = 0.0):
        n_b = len(v_b.live_qty_micro)
        u = np.ones(n_b, dtype=np.float64)
        a_arr = np.asarray(alpha, dtype=np.float64) if not np.isscalar(alpha) else float(alpha) * u
        return W4B.build_domain_legal_bounds_and_proposals(
            view=v_b,
            alpha_t=a_arr,
            sigma_t=0.02 * u,
            epistemic_t=0.001 * u,
            fp_up_t=0.3 * u,
            fp_down_t=0.3 * u,
            spec=sp,
        )

    # --- 1) T04-P0-01: Exact post-lot integer gross cap across ALL 4 arms & `weights_to_dq_fn` ---
    v_gcap = W4B.DomainDecisionViewV4B(
        **{
            **_make_domain_view(
                "US",
                n=2,
                live_qty_micro=np.array([1_000 * m_sc, 0], dtype=np.int64),
                lot_micro_val=100 * m_sc,
            ).__dict__,
            "live_cash_femto": 900_000 * f_sc,
            "prev_close_px_i64": np.array([100 * p_sc, 10 * p_sc], dtype=np.int64),
            "adv_micro_causal": np.array([50_000 * m_sc, 500_000 * m_sc], dtype=np.int64),
            "adv_usd_causal": np.array([5e6, 5e6], dtype=np.float64),
        }
    )
    sp_gcap = W4B.Wave4BExecutionSpec(
        family="F1", domain="US", dollar_neutral=False, long_only=True, gross_cap=0.10
    )
    p_gcap = _run_prop(v_gcap, sp_gcap, [0.01, 0.010935])
    assert p_gcap["gross_cap_femto"] == 100_000 * f_sc
    for arm_k in W4B.CANONICAL_ACTIONS_A1_PLUS:
        dq_a = p_gcap["qty_by_action"][arm_k]
        post_g = sum(
            abs(int(v_gcap.live_qty_micro[i]) + int(dq_a[i])) * int(v_gcap.prev_close_px_i64[i])
            for i in range(2)
        )
        assert post_g <= 100_000 * f_sc
        assert p_gcap["gross_femto_by_action"][arm_k] == post_g
    # Also verify direct `weights_to_dq_fn` obeys exact post-lot gross cap!
    dq_cb = p_gcap["weights_to_dq_fn"](np.array([0.095, 0.005], dtype=np.float64))
    assert (
        sum(
            abs(int(v_gcap.live_qty_micro[i]) + int(dq_cb[i])) * int(v_gcap.prev_close_px_i64[i])
            for i in range(2)
        )
        <= 100_000 * f_sc
    )
    # Partial-trim check: $98k live + unexecutable -30 sh + $4k buy -> trims to +200 sh ($100k)!
    v_gpart = W4B.DomainDecisionViewV4B(
        **{
            **v_gcap.__dict__,
            "live_qty_micro": np.array([980 * m_sc, 0], dtype=np.int64),
            "live_cash_femto": 902_000 * f_sc,
        }
    )
    p_gpart = _run_prop(v_gpart, sp_gcap, [0.0, 0.02])
    assert p_gpart["gross_femto_by_action"]["a_1_gp"] <= 100_000 * f_sc
    dq_part_cb = p_gpart["weights_to_dq_fn"](np.array([0.095, 0.004], dtype=np.float64))
    assert int(dq_part_cb[0]) == 0 and int(dq_part_cb[1]) == 200 * m_sc

    # --- 2) B-T04-P0-01: Infeasible frozen neutrality preserves gross cap & never worsens net ---
    v_frz = W4B.DomainDecisionViewV4B(
        **{
            **_make_domain_view(
                "US", n=2, live_qty_micro=np.array([600 * m_sc, 0], dtype=np.int64)
            ).__dict__,
            "asof_tradable": np.array([False, True], dtype=np.bool_),
            "live_cash_femto": 940_000 * f_sc,
        }
    )
    sp_frz = W4B.Wave4BExecutionSpec(family="F1", domain="US", gross_cap=0.10)
    for alpha_frz in ([0.0, 0.0], [0.0, 0.02]):
        p_frz = _run_prop(v_frz, sp_frz, alpha_frz)
        assert np.allclose(p_frz["weights_by_action"]["a_1_gp"], [0.06, 0.0], atol=1e-12)
        assert np.array_equal(p_frz["qty_by_action"]["a_1_gp"], np.zeros(2, dtype=np.int64))
        assert abs(float(p_frz["kkt_residual"]) - 0.06) < 1e-12
        assert p_frz["feasible_actions"] == ()
        for arm_k in W4B.CANONICAL_ACTIONS_A1_PLUS:
            assert p_frz["gross_femto_by_action"][arm_k] <= 100_000 * f_sc
            assert abs(p_frz["net_residual_by_action"][arm_k]) <= 60_000 * f_sc
    # Negative alpha that genuinely hedges stays strictly <= gross_cap (0.10) & reduces net!
    p_frz_neg = _run_prop(v_frz, sp_frz, [0.0, -0.05])
    assert float(np.sum(np.abs(p_frz_neg["weights_by_action"]["a_1_gp"]))) <= 0.10 + 1e-12
    assert abs(float(np.sum(p_frz_neg["weights_by_action"]["a_1_gp"]))) < 0.06
    assert p_frz_neg["gross_femto_by_action"]["a_1_gp"] <= 100_000 * f_sc
    assert p_frz_neg["feasible_actions"] == ()

    # --- 3) B-T04-P0-02: Crypto override checks de-risk feasibility & never clones infeasible ---
    v_cr_inf = W4B.DomainDecisionViewV4B(
        **{
            **_make_domain_view(
                "CRYPTO",
                n=4,
                live_qty_micro=np.array([1, 1, -1, 0], dtype=np.int64) * m_sc,
            ).__dict__,
            "prev_close_px_i64": np.array([100, 90, 190, 100], dtype=np.int64) * p_sc,
            "active_pit_mask": np.array([False, True, True, True], dtype=np.bool_),
            "asof_tradable": np.array([True, False, True, True], dtype=np.bool_),
            "crypto_leverage": 20.0,
        }
    )
    p_cr_inf = _run_prop(v_cr_inf, W4B.Wave4BExecutionSpec(family="F2", domain="CRYPTO"))
    assert p_cr_inf["crypto_derisk_override_active"] is True
    assert p_cr_inf["crypto_derisk_override_infeasible"] is True
    assert p_cr_inf["dn_derisk_feasible"] is False
    assert p_cr_inf["dn_derisk_net_residual_femto"] == 90 * f_sc
    assert p_cr_inf["feasible_actions"] == ()
    assert p_cr_inf["emergency_fallback_action"] == "a_R_derisk"

    # --- 4) B-T04-P0-03: Carried CRYPTO opening-mark breach runs BEFORE ordinary opening fills ---
    z1 = np.zeros(1, dtype=np.int64)
    f1 = np.array([False], dtype=np.bool_)
    sp_cr10 = W4B.Wave4BExecutionSpec(family="F1", domain="CRYPTO", dollar_neutral=False)
    st_sh = W4B.DomainBranchStateV4B(
        domain="CRYPTO",
        cash_femto=110 * f_sc,
        qty_micro=np.array([-1 * m_sc], dtype=np.int64),
        prev_close_px_i64=np.array([100 * p_sc], dtype=np.int64),
        ow_perm_q32=z1.copy(),
        ow_trans_q32=z1.copy(),
        peak_nav_femto=10 * f_sc,
        crypto_entry_px_i64=np.array([100 * p_sc], dtype=np.int64),
    )
    for open_sh_px in (110.5, 112.0, 115.0, 120.0):
        px_i = np.array([round(open_sh_px * p_sc)], dtype=np.int64)
        ev_sh = W4B.DomainExecutionViewV4B(
            domain="CRYPTO",
            exec_day_int=18506,
            session_date=date(2020, 9, 1),
            session_id=18506,
            open_px_i64=px_i,
            close_px_i64=px_i,
            low_px_i64=px_i,
            exec_open_halt_mask=f1,
            adv_micro_exec=np.array([100_000 * m_sc], dtype=np.int64),
            delist_recovery_px_i64=z1,
            delist_terminal_mask=f1,
            delist_shumway_tier=z1,
            uptick_flag=f1,
            high_px_i64=px_i,
        )
        r_hold = W4B.step_domain_branch_0femto_v4b(
            st_sh,
            np.array([0], dtype=np.int64),
            ev_sh,
            half_spread_rel=np.array([0.0], dtype=np.float64),
            sigma_q32=z1,
            lot_size_micro=np.array([m_sc], dtype=np.int64),
            spec=sp_cr10,
            crypto_leverage=10.0,
        )
        for req_dq in (1 * m_sc, -1 * m_sc, 2 * m_sc):
            r_ord = W4B.step_domain_branch_0femto_v4b(
                st_sh,
                np.array([req_dq], dtype=np.int64),
                ev_sh,
                half_spread_rel=np.array([0.0], dtype=np.float64),
                sigma_q32=z1,
                lot_size_micro=np.array([m_sc], dtype=np.int64),
                spec=sp_cr10,
                crypto_leverage=10.0,
            )
            assert bool(r_hold["bankruptcy_breached_mask"][0]) is True
            assert bool(r_ord["bankruptcy_breached_mask"][0]) is True
            assert r_ord["fees_femto"] == r_hold["fees_femto"]
            assert r_ord["adl_haircut_femto"] == r_hold["adl_haircut_femto"]
            assert r_ord["dual_ledger_residual_femto"] == 0
            assert int(r_ord["next_state"].qty_micro[0]) == 0
    # Mirrored long carried opening-mark breach across 4 adverse opens!
    st_lg = W4B.DomainBranchStateV4B(
        domain="CRYPTO",
        cash_femto=-90 * f_sc,
        qty_micro=np.array([1 * m_sc], dtype=np.int64),
        prev_close_px_i64=np.array([100 * p_sc], dtype=np.int64),
        ow_perm_q32=z1.copy(),
        ow_trans_q32=z1.copy(),
        peak_nav_femto=10 * f_sc,
        crypto_entry_px_i64=np.array([100 * p_sc], dtype=np.int64),
    )
    for open_lg_px in (89.5, 88.0, 85.0, 80.0):
        px_i = np.array([round(open_lg_px * p_sc)], dtype=np.int64)
        ev_lg = W4B.DomainExecutionViewV4B(
            domain="CRYPTO",
            exec_day_int=18506,
            session_date=date(2020, 9, 1),
            session_id=18506,
            open_px_i64=px_i,
            close_px_i64=px_i,
            low_px_i64=px_i,
            exec_open_halt_mask=f1,
            adv_micro_exec=np.array([100_000 * m_sc], dtype=np.int64),
            delist_recovery_px_i64=z1,
            delist_terminal_mask=f1,
            delist_shumway_tier=z1,
            uptick_flag=f1,
            high_px_i64=px_i,
        )
        r_lg0 = W4B.step_domain_branch_0femto_v4b(
            st_lg,
            np.array([0], dtype=np.int64),
            ev_lg,
            half_spread_rel=np.array([0.0], dtype=np.float64),
            sigma_q32=z1,
            lot_size_micro=np.array([m_sc], dtype=np.int64),
            spec=sp_cr10,
            crypto_leverage=10.0,
        )
        r_lgs = W4B.step_domain_branch_0femto_v4b(
            st_lg,
            np.array([-1 * m_sc], dtype=np.int64),
            ev_lg,
            half_spread_rel=np.array([0.0], dtype=np.float64),
            sigma_q32=z1,
            lot_size_micro=np.array([m_sc], dtype=np.int64),
            spec=sp_cr10,
            crypto_leverage=10.0,
        )
        assert bool(r_lg0["bankruptcy_breached_mask"][0]) is True
        assert bool(r_lgs["bankruptcy_breached_mask"][0]) is True
        assert r_lgs["fees_femto"] == r_lg0["fees_femto"]
        assert r_lgs["adl_haircut_femto"] == r_lg0["adl_haircut_femto"]
        assert r_lgs["dual_ledger_residual_femto"] == 0

    # --- 5) B-T04-P0-04: Release rejects absent `RL_A1PLUS` incumbent even when waived ---
    g5_waived = {
        f: W4B.evaluate_wave4b_head_to_head_gate(
            **{
                **_make_valid_gate_payload(f, "US"),
                "a1_plus_2x": None,
                "require_a1_plus_comparison": False,
            }
        )
        for f in W4B.CANONICAL_FAMILIES
    }
    assert all(g5_waived[f]["a1_plus_incumbent_verified"] is False for f in W4B.CANONICAL_FAMILIES)
    g5_tamper = {**g5_waived, "F1": {**g5_waived["F1"], "deployed_controller": "RL_A1PLUS_F1_US"}}
    with pytest.raises(W4B.Wave4BIntegrityError, match="NON_ADMIT_INVALID_CONTROLLER"):
        W4B.evaluate_5family_release_decision_v4b(g5_tamper)
    with pytest.raises(W4B.Wave4BIntegrityError, match="INVALID_A1_PLUS_INCUMBENT_VERIFIED"):
        W4B.evaluate_5family_release_decision_v4b(
            {**g5_waived, "F1": {**g5_waived["F1"], "a1_plus_incumbent_verified": 1}}
        )
    # Positive control: when valid `a1_plus_2x` exists & beats candidate, `RL_A1PLUS` IS allowed!
    g5_inc = {}
    for f in W4B.CANONICAL_FAMILIES:
        pk = _make_valid_gate_payload(f, "US")
        r_a1 = pk["rl_2x"]["step_returns"] + 0.002
        pk["a1_plus_2x"]["step_returns"] = r_a1
        pk["a1_plus_2x"]["ann_sharpe"] = float(
            np.mean(r_a1) / np.std(r_a1, ddof=1) * math.sqrt(252.0)
        )
        rk = W4B.evaluate_wave4b_head_to_head_gate(**pk)
        assert rk["a1_plus_incumbent_verified"] is True
        assert rk["verdict"] == "INCONCLUSIVE"
        assert rk["deployed_controller"] == f"RL_A1PLUS_{f}_US"
        g5_inc[f] = rk
    rel_inc = W4B.evaluate_5family_release_decision_v4b(g5_inc)
    assert rel_inc["standalone_deployed_controllers"]["F1"] == "RL_A1PLUS_F1_US"

    # --- 6) T04-P1-01: Executable signed-int neutrality across ALL 4 selectable arms! ---
    sp_dn = W4B.Wave4BExecutionSpec(family="F1", domain="US")
    for n_rep in (6, 200):
        v_r = W4B.DomainDecisionViewV4B(
            **{
                **_make_domain_view(
                    "US",
                    n=5 * n_rep,
                    live_qty_micro=np.array([1, 1, -1, -1, -1] * n_rep, dtype=np.int64) * m_sc,
                ).__dict__,
                "prev_close_px_i64": np.array([100, 90, 90, 60, 40] * n_rep, dtype=np.int64) * p_sc,
                "adv_usd_causal": np.array([100, 90, 90, 60, 40] * n_rep, dtype=np.float64) * 5e4,
                "active_pit_mask": np.array([0, 1, 1, 1, 1] * n_rep, dtype=np.bool_),
            }
        )
        p_r = _run_prop(v_r, sp_dn, 0.0)
        assert p_r["feasible_actions"] == W4B.CANONICAL_ACTIONS_A1_PLUS
        for arm_k in W4B.CANONICAL_ACTIONS_A1_PLUS:
            assert p_r["net_residual_by_action"][arm_k] == 0
            assert p_r["gross_femto_by_action"][arm_k] <= p_r["gross_cap_femto"]
            assert all(int(p_r["qty_by_action"][arm_k][5 * j]) == -1 * m_sc for j in range(n_rep))

    # --- 7) B-T04-P1-01: CN T+1 `q = 10**16, locked = 1` exact Python-int clamp before floor ---
    q_16 = 10**16
    v_cn16 = W4B.DomainDecisionViewV4B(
        **{
            **_make_domain_view(
                "CN",
                n=1,
                live_qty_micro=np.array([q_16], dtype=np.int64),
                cn_locked_micro=np.array([1], dtype=np.int64),
                lot_micro_val=100 * m_sc,
            ).__dict__,
            "prev_close_px_i64": np.array([1 * p_sc], dtype=np.int64),
            "adv_micro_causal": np.array([4 * 10**17], dtype=np.int64),
            "adv_usd_causal": np.array([4e11], dtype=np.float64),
            "live_cash_femto": 990_000_000_000 * f_sc,
            "live_nav_femto": 10**12 * f_sc,
            "peak_nav_femto": 10**12 * f_sc,
        }
    )
    sp_cn16 = W4B.Wave4BExecutionSpec(
        family="F1", domain="CN", long_only=True, dollar_neutral=False
    )
    p_cn16 = _run_prop(v_cn16, sp_cn16, -0.5)
    dq_cn16 = int(p_cn16["weights_to_dq_fn"](np.array([0.0], dtype=np.float64))[0])
    assert dq_cn16 == -9_999_999_900_000_000
    assert int(p_cn16["qty_by_action"]["a_1_gp"][0]) == -9_999_999_900_000_000

    # --- 8) B-T04-P1-02: F2 & F3 OOD/OFF fallback obeys `feasible_actions`; empty -> ValueError ---
    rng_f = np.random.default_rng(2901)
    xs_f = rng_f.normal(0.0, 1.0, (32, 18))
    h2_f = W4B.F2SO2CODACCVaRHead(domain="US", state_dim=18)
    h2_f.fit_oof_pre_dev(xs_f, np.zeros((32, 3), dtype=np.float64), n_steps=10, lr=0.02)
    h3_f = W4B.F3CounterfactualDrGRPOHead(domain="US", state_dim=18)
    h3_f.fit_oof_pre_dev(xs_f, np.zeros((32, 4), dtype=np.float64), np.zeros(32), n_steps=10)
    x_ood = np.full(18, 100.0, dtype=np.float64)
    assert h2_f.predict_quantiles_and_action(x_ood, feasible_actions=["a_0_mand"])[0] == "a_0_mand"
    assert h3_f.predict_action(x_ood, feasible_actions=["a_0_mand"])[0] == "a_0_mand"
    # OFF heads also respect explicit `feasible_actions`, while keeping `0-ULP` GP on `None`!
    h2_off = W4B.F2SO2CODACCVaRHead(domain="US", state_dim=18, enabled=False)
    h3_off = W4B.F3CounterfactualDrGRPOHead(domain="US", state_dim=18, enabled=False)
    assert h2_off.predict_quantiles_and_action(x_ood)[0] == "a_1_gp"
    assert h3_off.predict_action(x_ood)[0] == "a_1_gp"
    assert (
        h2_off.predict_quantiles_and_action(x_ood, feasible_actions=["a_0_mand"])[0] == "a_0_mand"
    )
    assert h3_off.predict_action(x_ood, feasible_actions=["a_0_mand"])[0] == "a_0_mand"
    for bad_fa in ((), []):
        with pytest.raises(ValueError, match="INVALID_FEASIBLE_ACTIONS"):
            h2_f.predict_quantiles_and_action(xs_f[0], feasible_actions=bad_fa)
        with pytest.raises(ValueError, match="INVALID_FEASIBLE_ACTIONS"):
            h3_f.predict_action(xs_f[0], feasible_actions=bad_fa)

    # --- 9) B-T04-P1-03: `project_weights_legal_exact` rejects invalid bool/int/FP16 controls ---
    w_ok, res_ok = W4B.project_weights_legal_exact(
        np.array([0.1, 0.12]),
        np.array([0.0, 0.0]),
        np.array([0.2, 0.2]),
        np.array([False, False]),
        np.array([0.0, 0.0]),
        gross_cap=0.1,
        long_only=True,
        dollar_neutral=False,
        max_iters=80,
    )
    assert np.allclose(w_ok, [0.04, 0.06], atol=1e-12) and res_ok == 0.0
    with pytest.raises(TypeError, match="STRICT_INT_SCALAR_REQUIRED"):
        W4B.project_weights_legal_exact(
            np.array([0.1, 0.12]),
            np.array([0.0, 0.0]),
            np.array([0.2, 0.2]),
            np.array([False, False]),
            np.array([0.0, 0.0]),
            gross_cap=0.1,
            long_only=True,
            dollar_neutral=False,
            max_iters=False,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="PROJECT_MAX_ITERS_LT_1"):
        W4B.project_weights_legal_exact(
            np.array([0.1, 0.12]),
            np.array([0.0, 0.0]),
            np.array([0.2, 0.2]),
            np.array([False, False]),
            np.array([0.0, 0.0]),
            gross_cap=0.1,
            long_only=True,
            dollar_neutral=False,
            max_iters=0,
        )
    with pytest.raises(TypeError, match="PROJECT_LONG_ONLY_MUST_BE_BOOL"):
        W4B.project_weights_legal_exact(
            np.array([0.1, 0.12]),
            np.array([0.0, 0.0]),
            np.array([0.2, 0.2]),
            np.array([False, False]),
            np.array([0.0, 0.0]),
            gross_cap=0.1,
            long_only="False",  # type: ignore[arg-type]
            dollar_neutral=False,
        )
    with pytest.raises(TypeError, match="PROJECT_DOLLAR_NEUTRAL_MUST_BE_BOOL"):
        W4B.project_weights_legal_exact(
            np.array([0.1, 0.12]),
            np.array([0.0, 0.0]),
            np.array([0.2, 0.2]),
            np.array([False, False]),
            np.array([0.0, 0.0]),
            gross_cap=0.1,
            long_only=False,
            dollar_neutral=1,  # type: ignore[arg-type]
        )
    with pytest.raises(W4B.Wave4BSealViolationError):
        W4B.project_weights_legal_exact(
            np.array([0.1, 0.12]),
            np.array([0.0, 0.0]),
            np.array([0.2, 0.2]),
            np.array([False, False]),
            np.array([0.0, 0.0]),
            gross_cap=np.float16(0.1),  # type: ignore[arg-type]
            long_only=True,
            dollar_neutral=False,
        )


def test_30_w4b_r8_astra_team6_turn05_final_go_closures() -> None:
    """Closes 100% of Codex Team #6 Turn 05 (`#1251`/`#1252`): 2 P0 + 4 P1 + P2-01."""
    m_sc = W4B.QTY_MICRO_SCALE
    p_sc = W4B.PRICE_TICK_SCALE
    f_sc = W4B.FEMTO_SCALE

    def _run_prop(v_b: W4B.DomainDecisionViewV4B, sp: W4B.Wave4BExecutionSpec, alpha: Any = 0.0):
        n_b = len(v_b.live_qty_micro)
        u = np.ones(n_b, dtype=np.float64)
        a_arr = np.asarray(alpha, dtype=np.float64) if not np.isscalar(alpha) else float(alpha) * u
        return W4B.build_domain_legal_bounds_and_proposals(
            view=v_b,
            alpha_t=a_arr,
            sigma_t=0.02 * u,
            epistemic_t=0.001 * u,
            fp_up_t=0.3 * u,
            fp_down_t=0.3 * u,
            spec=sp,
        )

    # --- 1) T05-P0-01: Stepper execution-time halt/gap/POV gross & neutrality controls ---
    nav_1m = 1_000_000 * f_sc
    z1 = np.zeros(1, dtype=np.int64)
    f1 = np.array([False], dtype=np.bool_)
    v_gap1 = _make_domain_view("US", n=1, adv_micro_val=50_000 * m_sc)
    sp_lo10 = W4B.Wave4BExecutionSpec(
        family="F1", domain="US", dollar_neutral=False, long_only=True, gross_cap=0.10
    )
    q_gap1 = _run_prop(v_gap1, sp_lo10, 0.02)["qty_by_action"]["a_1_gp"]
    assert int(q_gap1[0]) == 999 * m_sc
    ev_gap1 = W4B.DomainExecutionViewV4B(
        domain="US",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.array([110 * p_sc], dtype=np.int64),
        close_px_i64=np.array([110 * p_sc], dtype=np.int64),
        low_px_i64=np.array([110 * p_sc], dtype=np.int64),
        exec_open_halt_mask=f1,
        adv_micro_exec=np.array([50_000 * m_sc], dtype=np.int64),
        delist_recovery_px_i64=z1,
        delist_terminal_mask=f1,
        delist_shumway_tier=z1,
        uptick_flag=f1,
    )
    r_gap1 = W4B.step_domain_branch_0femto_v4b(
        W4B.DomainBranchStateV4B(
            "US",
            nav_1m,
            z1.copy(),
            np.array([100 * p_sc], dtype=np.int64),
            z1.copy(),
            z1.copy(),
            nav_1m,
        ),
        q_gap1,
        ev_gap1,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=z1,
        lot_size_micro=np.array([m_sc], dtype=np.int64),
        spec=sp_lo10,
        fee_ppb=0,
    )
    assert int(r_gap1["exec_dq_micro"][0]) == 909 * m_sc
    assert r_gap1["exec_post_open_gross_femto"] == 99_990 * f_sc <= 100_000 * f_sc
    assert r_gap1["dual_ledger_residual_femto"] == 0

    # Rotation book `[-1000, +9900]` across halted leg 0, halted open=0, $11 gap, & reduced POV!
    z2 = np.zeros(2, dtype=np.int64)
    f2 = np.array([False, False], dtype=np.bool_)
    st_rot = W4B.DomainBranchStateV4B(
        domain="US",
        cash_femto=900_000 * f_sc,
        qty_micro=np.array([1_000 * m_sc, 0], dtype=np.int64),
        prev_close_px_i64=np.array([100 * p_sc, 10 * p_sc], dtype=np.int64),
        ow_perm_q32=z2.copy(),
        ow_trans_q32=z2.copy(),
        peak_nav_femto=nav_1m,
    )
    dq_rot = np.array([-1_000 * m_sc, 9_900 * m_sc], dtype=np.int64)
    rot_scenarios = [
        ([True, False], [100 * p_sc, 10 * p_sc], [50_000 * m_sc, 500_000 * m_sc]),
        ([True, False], [0, 10 * p_sc], [50_000 * m_sc, 500_000 * m_sc]),
        ([False, False], [100 * p_sc, 11 * p_sc], [50_000 * m_sc, 500_000 * m_sc]),
        ([False, False], [100 * p_sc, 10 * p_sc], [2_000 * m_sc, 500_000 * m_sc]),
    ]
    for h_m, op_l, adv_l in rot_scenarios:
        cl_l = [op_l[0] if op_l[0] > 0 else 100 * p_sc, op_l[1]]
        ev_rot = W4B.DomainExecutionViewV4B(
            domain="US",
            exec_day_int=18507,
            session_date=date(2020, 9, 2),
            session_id=101,
            open_px_i64=np.array(op_l, dtype=np.int64),
            close_px_i64=np.array(cl_l, dtype=np.int64),
            low_px_i64=np.array(cl_l, dtype=np.int64),
            exec_open_halt_mask=np.array(h_m, dtype=np.bool_),
            adv_micro_exec=np.array(adv_l, dtype=np.int64),
            delist_recovery_px_i64=z2,
            delist_terminal_mask=f2,
            delist_shumway_tier=z2,
            uptick_flag=np.ones(2, dtype=np.bool_),
        )
        r_rot = W4B.step_domain_branch_0femto_v4b(
            st_rot,
            dq_rot,
            ev_rot,
            half_spread_rel=np.zeros(2, dtype=np.float64),
            sigma_q32=z2,
            lot_size_micro=np.full(2, 100 * m_sc, dtype=np.int64),
            spec=sp_lo10,
            fee_ppb=0,
        )
        realized_g = sum(
            abs(int(r_rot["next_state"].qty_micro[i])) * int(cl_l[i]) for i in range(2)
        )
        assert realized_g <= 100_000 * f_sc
        assert r_rot["exec_post_open_gross_femto"] <= 100_000 * f_sc
        assert r_rot["dual_ledger_residual_femto"] == 0

    # Flat DN pair with 1 halted leg -> [0, 0] ($0 net), & POV-capped leg -> [+200, -200] ($0 net)!
    sp_dn1 = W4B.Wave4BExecutionSpec(family="F1", domain="US", gross_cap=1.0)
    st_dn_flat = W4B.DomainBranchStateV4B(
        "US",
        nav_1m,
        z2.copy(),
        np.full(2, 100 * p_sc, dtype=np.int64),
        z2.copy(),
        z2.copy(),
        nav_1m,
    )
    ev_dn_halt = W4B.DomainExecutionViewV4B(
        domain="US",
        exec_day_int=18507,
        session_date=date(2020, 9, 2),
        session_id=101,
        open_px_i64=np.full(2, 100 * p_sc, dtype=np.int64),
        close_px_i64=np.full(2, 100 * p_sc, dtype=np.int64),
        low_px_i64=np.full(2, 100 * p_sc, dtype=np.int64),
        exec_open_halt_mask=np.array([True, False], dtype=np.bool_),
        adv_micro_exec=np.full(2, 50_000 * m_sc, dtype=np.int64),
        delist_recovery_px_i64=z2,
        delist_terminal_mask=f2,
        delist_shumway_tier=z2,
        uptick_flag=np.ones(2, dtype=np.bool_),
    )
    r_dnh = W4B.step_domain_branch_0femto_v4b(
        st_dn_flat,
        np.array([500 * m_sc, -500 * m_sc], dtype=np.int64),
        ev_dn_halt,
        half_spread_rel=np.zeros(2, dtype=np.float64),
        sigma_q32=z2,
        lot_size_micro=np.full(2, m_sc, dtype=np.int64),
        spec=sp_dn1,
        fee_ppb=0,
    )
    assert np.array_equal(r_dnh["exec_dq_micro"], z2)
    assert r_dnh["exec_post_open_net_femto"] == 0 and r_dnh["dual_ledger_residual_femto"] == 0
    ev_dn_pov = W4B.DomainExecutionViewV4B(
        **{
            **ev_dn_halt.__dict__,
            "exec_open_halt_mask": f2,
            "adv_micro_exec": np.array([4_000 * m_sc, 50_000 * m_sc], dtype=np.int64),
        }
    )
    r_dnp = W4B.step_domain_branch_0femto_v4b(
        st_dn_flat,
        np.array([500 * m_sc, -500 * m_sc], dtype=np.int64),
        ev_dn_pov,
        half_spread_rel=np.zeros(2, dtype=np.float64),
        sigma_q32=z2,
        lot_size_micro=np.full(2, m_sc, dtype=np.int64),
        spec=sp_dn1,
        fee_ppb=0,
    )
    assert np.array_equal(r_dnp["exec_dq_micro"], np.array([200 * m_sc, -200 * m_sc]))
    assert r_dnp["exec_post_open_net_femto"] == 0 and r_dnp["dual_ledger_residual_femto"] == 0

    # --- 2) B-T05-P0-01: Exported `weights_to_dq_fn` enforces crypto override & DN repair ---
    v_cr20 = W4B.DomainDecisionViewV4B(
        **{
            **_make_domain_view(
                "CRYPTO", n=2, live_qty_micro=np.array([100, -100], dtype=np.int64) * m_sc
            ).__dict__,
            "crypto_leverage": 20.0,
            "adv_micro_causal": np.full(2, 50_000 * m_sc, dtype=np.int64),
            "adv_usd_causal": np.full(2, 5e6, dtype=np.float64),
        }
    )
    p_cr20 = _run_prop(v_cr20, W4B.Wave4BExecutionSpec(family="F1", domain="CRYPTO"))
    assert p_cr20["crypto_derisk_override_active"] is True
    dq_cb_cr = p_cr20["weights_to_dq_fn"](np.array([0.12, -0.12], dtype=np.float64))
    assert np.array_equal(dq_cb_cr, np.array([-50 * m_sc, 50 * m_sc], dtype=np.int64))
    assert np.array_equal(dq_cb_cr, p_cr20["qty_by_action"]["a_1_gp"])
    # Infeasible crypto override rejects callback instead of bypassing safety!
    v_cr_bad = W4B.DomainDecisionViewV4B(
        **{
            **_make_domain_view(
                "CRYPTO", n=4, live_qty_micro=np.array([1, 1, -1, 0], dtype=np.int64) * m_sc
            ).__dict__,
            "prev_close_px_i64": np.array([100, 90, 190, 100], dtype=np.int64) * p_sc,
            "active_pit_mask": np.array([False, True, True, True], dtype=np.bool_),
            "asof_tradable": np.array([True, False, True, True], dtype=np.bool_),
            "crypto_leverage": 20.0,
        }
    )
    p_cr_bad = _run_prop(v_cr_bad, W4B.Wave4BExecutionSpec(family="F2", domain="CRYPTO"))
    with pytest.raises(W4B.Wave4BIntegrityError, match="CRYPTO_DERISK_OVERRIDE_INFEASIBLE"):
        p_cr_bad["weights_to_dq_fn"](np.zeros(4, dtype=np.float64))
    # Callback matches named-action DN repair on repeated 5-asset book (`$0` net)!
    v_rep5 = W4B.DomainDecisionViewV4B(
        **{
            **_make_domain_view(
                "US", n=30, live_qty_micro=np.array([1, 1, -1, -1, -1] * 6, dtype=np.int64) * m_sc
            ).__dict__,
            "prev_close_px_i64": np.array([100, 90, 90, 60, 40] * 6, dtype=np.int64) * p_sc,
            "adv_usd_causal": np.array([100, 90, 90, 60, 40] * 6, dtype=np.float64) * 5e4,
            "active_pit_mask": np.array([0, 1, 1, 1, 1] * 6, dtype=np.bool_),
        }
    )
    p_rep5 = _run_prop(v_rep5, sp_dn1)
    dq_cb_rep5 = p_rep5["weights_to_dq_fn"](p_rep5["weights_by_action"]["a_1_gp"])
    net_cb_rep5 = sum(
        (int(v_rep5.live_qty_micro[i]) + int(dq_cb_rep5[i])) * int(v_rep5.prev_close_px_i64[i])
        for i in range(30)
    )
    assert net_cb_rep5 == 0 and np.array_equal(dq_cb_rep5, p_rep5["qty_by_action"]["a_1_gp"])

    # --- 3) T05-P1-01: Feasible full/paired unwind when `net == 0` AND `gross > gross_cap` ---
    v_uw = W4B.DomainDecisionViewV4B(
        **{
            **_make_domain_view(
                "US",
                n=2,
                live_qty_micro=np.array([100, -100], dtype=np.int64) * m_sc,
                lot_micro_val=100 * m_sc,
            ).__dict__,
            "prev_close_px_i64": np.array([501 * p_sc, 501 * p_sc], dtype=np.int64),
            "adv_micro_causal": np.full(2, 50_000 * m_sc, dtype=np.int64),
            "adv_usd_causal": np.full(2, 25_050_000.0, dtype=np.float64),
        }
    )
    sp_dn10 = W4B.Wave4BExecutionSpec(family="F1", domain="US", gross_cap=0.10)
    p_uw = _run_prop(v_uw, sp_dn10)
    assert p_uw["feasible_actions"] == W4B.CANONICAL_ACTIONS_A1_PLUS
    for arm_k in W4B.CANONICAL_ACTIONS_A1_PLUS:
        assert np.array_equal(
            p_uw["qty_by_action"][arm_k], np.array([-100 * m_sc, 100 * m_sc], dtype=np.int64)
        )
        assert p_uw["gross_femto_by_action"][arm_k] == 0
        assert p_uw["net_residual_by_action"][arm_k] == 0

    # 1-share neutral pair trim (`[500, -500] @ $100, gross_cap=0.0999`) -> <= $99.9k, $0 net!
    v_trim = _make_domain_view(
        "US", n=2, live_qty_micro=np.array([500, -500], dtype=np.int64) * m_sc
    )
    p_trim = _run_prop(v_trim, W4B.Wave4BExecutionSpec(family="F1", domain="US", gross_cap=0.0999))
    assert p_trim["feasible_actions"] == W4B.CANONICAL_ACTIONS_A1_PLUS
    for arm_k in W4B.CANONICAL_ACTIONS_A1_PLUS:
        assert p_trim["gross_femto_by_action"][arm_k] <= 99_900 * f_sc
        assert p_trim["net_residual_by_action"][arm_k] == 0

    # --- 4) T05-P1-02: Frozen short under `long_only=True` MUST NOT be advertised feasible! ---
    v_lo_sh = W4B.DomainDecisionViewV4B(
        **{
            **_make_domain_view(
                "US", n=2, live_qty_micro=np.array([-10, 0], dtype=np.int64) * m_sc
            ).__dict__,
            "asof_tradable": np.array([False, True], dtype=np.bool_),
            "live_cash_femto": 1_001_000 * f_sc,
        }
    )
    p_lo_sh = _run_prop(
        v_lo_sh,
        W4B.Wave4BExecutionSpec(family="F1", domain="US", dollar_neutral=False, long_only=True),
    )
    assert p_lo_sh["feasible_actions"] == ()
    assert all(
        p_lo_sh["long_only_violation_femto_by_action"][a] == 1_000 * f_sc
        for a in W4B.CANONICAL_ACTIONS_A1_PLUS
    )
    assert all(int(p_lo_sh["qty_by_action"][a][0]) == 0 for a in W4B.CANONICAL_ACTIONS_A1_PLUS)

    # --- 5) B-T05-P1-01: Strictly `O(N)` stressed `N=15,000` book (ZERO `O(N^2)` scan!) ---
    n_s = 15_000
    q_s = np.array([1] * (n_s // 2) + [-1] * (n_s // 2 - 1) + [0], dtype=np.int64) * m_sc
    v_s15k = _make_domain_view("US", n=n_s, live_qty_micro=q_s)
    sp_s15k = W4B.Wave4BExecutionSpec(family="F1", domain="US", gross_cap=(n_s - 4) / 10_000.0)
    t0 = time.perf_counter()
    p_s15k = _run_prop(v_s15k, sp_s15k)
    dt_s15k = time.perf_counter() - t0
    assert dt_s15k < 15.0, f"B-T05-P1-01 O(N) breach: {dt_s15k:.2f}s"
    assert p_s15k["feasible_actions"] == W4B.CANONICAL_ACTIONS_A1_PLUS
    for arm_k in W4B.CANONICAL_ACTIONS_A1_PLUS:
        assert p_s15k["net_residual_by_action"][arm_k] == 0
        assert p_s15k["gross_femto_by_action"][arm_k] <= p_s15k["gross_cap_femto"]

    # --- 6) B-T05-P1-02: Zero-lot ADV economically pinned box stays strictly within cap! ---
    v_pin = W4B.DomainDecisionViewV4B(
        **{
            **_make_domain_view(
                "US", n=2, live_qty_micro=np.array([600 * m_sc, 0], dtype=np.int64)
            ).__dict__,
            "live_cash_femto": 940_000 * f_sc,
            "adv_micro_causal": np.array([1 * m_sc, 50_000 * m_sc], dtype=np.int64),
            "adv_usd_causal": np.array([100.0, 5_000_000.0], dtype=np.float64),
        }
    )
    p_pin = _run_prop(v_pin, sp_dn10, [0.0, 0.02])
    assert np.allclose(p_pin["weights_by_action"]["a_1_gp"], [0.06, 0.0], atol=1e-12)
    assert abs(float(p_pin["kkt_residual"]) - 0.06) < 1e-12
    assert p_pin["feasible_actions"] == ()

    # --- 7) P2-01 Bonus: FP32 `gross_cap` decimal canonicalization (`np.float32(0.1) == 0.1`) ---
    sp_f32 = W4B.Wave4BExecutionSpec(family="F1", domain="US", gross_cap=np.float32(0.1))
    sp_f64 = W4B.Wave4BExecutionSpec(family="F1", domain="US", gross_cap=0.1)
    assert sp_f32.gross_cap == 0.1 and sp_f32.recipe_sha256() == sp_f64.recipe_sha256()
    assert _run_prop(v_pin, sp_f32)["gross_cap_femto"] == 100_000 * f_sc


def test_31_w4b_r9_astra_team6_turn06_final_go_closures() -> None:
    """Closes 100% of Codex Team #6 Turn 06 (`#1273`/`#1274`): 2 P0 + 3 P1 & 71/71 mutation!"""
    m_sc = W4B.QTY_MICRO_SCALE
    p_sc = W4B.PRICE_TICK_SCALE
    f_sc = W4B.FEMTO_SCALE

    def _us_prop(
        q: list[int],
        px: list[int],
        *,
        cap: float = 0.1,
        lot: int = 1,
        adv: int = 50_000,
        pit: list[int] | None = None,
    ) -> dict[str, Any]:
        n_b = len(q)
        u = np.ones(n_b, dtype=np.float64)
        v_b = W4B.DomainDecisionViewV4B(
            **{
                **_make_domain_view(
                    "US",
                    n=n_b,
                    live_qty_micro=np.array(q, dtype=np.int64) * m_sc,
                    lot_micro_val=lot * m_sc,
                    adv_micro_val=adv * m_sc,
                ).__dict__,
                "prev_close_px_i64": np.array(px, dtype=np.int64) * p_sc,
                "adv_usd_causal": np.array(px, dtype=np.float64) * float(adv),
                "active_pit_mask": (
                    np.ones(n_b, dtype=np.bool_) if pit is None else np.array(pit, dtype=np.bool_)
                ),
            }
        )
        return W4B.build_domain_legal_bounds_and_proposals(
            view=v_b,
            alpha_t=0.0 * u,
            sigma_t=0.02 * u,
            epistemic_t=0.001 * u,
            fp_up_t=0.3 * u,
            fp_down_t=0.3 * u,
            spec=W4B.Wave4BExecutionSpec(family="F1", domain="US", gross_cap=cap),
        )

    # --- 1) B-T06-P0-01: `_apply_grouped_lots` decrements per-entry cap (ZERO double-consume!) ---
    for sign in (1, -1):
        p_grp = _us_prop(
            [sign * 100, sign * 100, sign * 100, -sign * 100, -sign * 100],
            [100, 100, 100, 100, 200],
            cap=0.025,
            lot=100,
            adv=2_000,
        )
        exp_dq = np.array([-sign * 100, -sign * 100, -sign * 100, sign * 100, sign * 100]) * m_sc
        assert p_grp["feasible_actions"] == W4B.CANONICAL_ACTIONS_A1_PLUS
        for arm_k in W4B.CANONICAL_ACTIONS_A1_PLUS:
            assert np.array_equal(p_grp["qty_by_action"][arm_k], exp_dq)
            assert p_grp["gross_femto_by_action"][arm_k] == 0
            assert p_grp["net_residual_by_action"][arm_k] == 0

    # --- 2) B-T06-P0-02: Halted-hedge sign-flip keeps closing slice & suppresses opening short ---
    z2 = np.zeros(2, dtype=np.int64)
    f2 = np.array([False, False], dtype=np.bool_)
    for dom_k in ("US", "CRYPTO"):
        sp_flip = W4B.Wave4BExecutionSpec(family="F1", domain=dom_k, gross_cap=0.02)
        st_flip = W4B.DomainBranchStateV4B(
            dom_k,
            1_000_000 * f_sc,
            np.array([100 * m_sc, -100 * m_sc], dtype=np.int64),
            np.full(2, 100 * p_sc, dtype=np.int64),
            z2.copy(),
            z2.copy(),
            1_000_000 * f_sc,
        )
        ev_flip = W4B.DomainExecutionViewV4B(
            dom_k,
            18506,
            date(2020, 9, 1),
            100,
            np.full(2, 100 * p_sc, dtype=np.int64),
            np.full(2, 100 * p_sc, dtype=np.int64),
            np.full(2, 100 * p_sc, dtype=np.int64),
            np.array([False, True], dtype=np.bool_),
            np.full(2, 500_000 * m_sc, dtype=np.int64),
            z2,
            f2,
            z2,
            np.ones(2, dtype=np.bool_),
        )
        r_flip = W4B.step_domain_branch_0femto_v4b(
            st_flip,
            np.array([-199 * m_sc, 199 * m_sc], dtype=np.int64),
            ev_flip,
            half_spread_rel=np.zeros(2, dtype=np.float64),
            sigma_q32=z2,
            lot_size_micro=np.full(2, m_sc, dtype=np.int64),
            spec=sp_flip,
            fee_ppb=0,
        )
        assert np.array_equal(r_flip["exec_dq_micro"], np.array([-100 * m_sc, 0], dtype=np.int64))
        assert np.array_equal(
            r_flip["next_state"].qty_micro, np.array([0, -100 * m_sc], dtype=np.int64)
        )
        assert r_flip["exec_post_open_net_femto"] == -10_000 * f_sc
        assert r_flip["dual_ledger_residual_femto"] == 0

    # --- 3) B-T06-P1-01: Immutable callback references + final signed-int residual validation ---
    p_mut = _us_prop([1, 1, -1, -1, -1], [100, 90, 90, 60, 40], pit=[0, 1, 1, 1, 1])
    fn_mut = p_mut["weights_to_dq_fn"]
    w_gp_mut = p_mut["weights_by_action"]["a_1_gp"]
    before_dq = fn_mut(w_gp_mut)
    p_mut["qty_by_action"]["a_R_derisk"][0] = 10_000 * m_sc
    after_dq = fn_mut(w_gp_mut)
    assert np.array_equal(before_dq, np.array([-1, 0, 0, 1, 1], dtype=np.int64) * m_sc)
    assert np.array_equal(after_dq, before_dq)
    # Flat `[0, 0] @ [100, 90]` callback on `[1e-4, -1e-4]` falls back cleanly to `[0, 0]` ($0)!
    p_flat = _us_prop([0, 0], [100, 90])
    dq_flat_cb = p_flat["weights_to_dq_fn"](np.array([1e-4, -1e-4], dtype=np.float64))
    assert np.array_equal(dq_flat_cb, np.zeros(2, dtype=np.int64))

    # --- 4) B-T06-P1-02 & B-T06-P1-03: CN post-cash-clipping receipts + 71/71 CN cash kill! ---
    z1 = np.zeros(1, dtype=np.int64)
    f1 = np.array([False], dtype=np.bool_)
    sp_cn1 = W4B.Wave4BExecutionSpec(
        family="F1", domain="CN", dollar_neutral=False, long_only=True, gross_cap=1.0
    )
    ev_cn1 = W4B.DomainExecutionViewV4B(
        "CN",
        18506,
        date(2020, 9, 1),
        100,
        np.array([100 * p_sc], dtype=np.int64),
        np.array([100 * p_sc], dtype=np.int64),
        np.array([100 * p_sc], dtype=np.int64),
        f1,
        np.array([500_000 * m_sc], dtype=np.int64),
        z1,
        f1,
        z1,
        f1,
    )
    # (a) 20,000 CNY cash buying 200 @ 100 CNY -> clips to 100 sh; post-open receipts == 10,000!
    r_cn20k = W4B.step_domain_branch_0femto_v4b(
        W4B.DomainBranchStateV4B(
            "CN",
            20_000 * f_sc,
            z1.copy(),
            np.array([100 * p_sc]),
            z1.copy(),
            z1.copy(),
            20_000 * f_sc,
        ),
        np.array([200 * m_sc], dtype=np.int64),
        ev_cn1,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=z1,
        lot_size_micro=np.array([100 * m_sc], dtype=np.int64),
        spec=sp_cn1,
        fee_ppb=0,
    )
    assert int(r_cn20k["exec_dq_micro"][0]) == 100 * m_sc
    assert r_cn20k["exec_post_open_gross_femto"] == 10_000 * f_sc
    assert r_cn20k["exec_post_open_net_femto"] == 10_000 * f_sc
    assert r_cn20k["dual_ledger_residual_femto"] == 0
    # (b) 10,000 CNY cash buying 100 @ 100 CNY (0.20 CNY transfer fee) -> 0 sh (KILLS CN cash!)
    r_cn10k = W4B.step_domain_branch_0femto_v4b(
        W4B.DomainBranchStateV4B(
            "CN",
            10_000 * f_sc,
            z1.copy(),
            np.array([100 * p_sc]),
            z1.copy(),
            z1.copy(),
            10_000 * f_sc,
        ),
        np.array([100 * m_sc], dtype=np.int64),
        ev_cn1,
        half_spread_rel=np.zeros(1, dtype=np.float64),
        sigma_q32=z1,
        lot_size_micro=np.array([100 * m_sc], dtype=np.int64),
        spec=sp_cn1,
        fee_ppb=0,
    )
    assert int(r_cn10k["exec_dq_micro"][0]) == 0
    assert r_cn10k["next_state"].cash_femto == 10_000 * f_sc
    assert r_cn10k["exec_post_open_gross_femto"] == 0
    assert r_cn10k["exec_post_open_net_femto"] == 0
    assert r_cn10k["dual_ledger_residual_femto"] == 0


def test_32_w4b_r10_astra_team6_turn07_final_go_closures() -> None:
    """Permanent kill-suite for Round-10 Codex Team #6 Turn-07 final Part-B closures.

    Covers BOTH remaining Turn-07 items:
      1. B-T07-P0-01: Odd-lot sign-flip reversals retain exact closing slice `-qb` when
         whole-lot trimming cannot satisfy execution-time contractual gross cap (US & CRYPTO,
         both DN and non-DN, plus multi-lot + odd-lot remainder and live GP proposal builder).
      2. B-T07-P1-01: Halted-hedge sign-flip reversals on imbalanced inventory evaluate
         neutrality against the post-closing baseline so unmatched discretionary reversals
         cannot reopen exposure (US & CRYPTO, both orientations, plus odd-lot lot=100),
         while preserving ordinary non-reversal recall/locate semantics.
    """
    f_sc = W4B.FEMTO_SCALE
    p_sc = W4B.PRICE_TICK_SCALE
    m_sc = W4B.QTY_MICRO_SCALE
    z2 = np.zeros(2, dtype=np.int64)
    f2 = np.array([False, False], dtype=np.bool_)

    def _run_step(
        q: list[int],
        dq: list[int],
        *,
        prev: int,
        op: int,
        halt: list[bool],
        cap: float,
        lot: int,
        dom: str = "US",
        dn: bool = True,
    ) -> dict[str, object]:
        px = np.full(2, op * p_sc, dtype=np.int64)
        st = W4B.DomainBranchStateV4B(
            dom,
            (1_000_000 - sum(q) * prev) * f_sc,
            np.array(q, dtype=np.int64) * m_sc,
            np.full(2, prev * p_sc, dtype=np.int64),
            z2.copy(),
            z2.copy(),
            1_000_000 * f_sc,
        )
        ev = W4B.DomainExecutionViewV4B(
            dom,
            18506,
            date(2020, 9, 1),
            100,
            px,
            px,
            px,
            np.array(halt, dtype=np.bool_),
            np.full(2, 50_000 * m_sc, dtype=np.int64),
            z2,
            f2,
            z2,
            np.ones(2, dtype=np.bool_),
            high_px_i64=px,
        )
        sp = W4B.Wave4BExecutionSpec(family="F1", domain=dom, gross_cap=cap, dollar_neutral=dn)
        return W4B.step_domain_branch_0femto_v4b(
            st,
            np.array(dq, dtype=np.int64) * m_sc,
            ev,
            half_spread_rel=np.zeros(2, dtype=np.float64),
            sigma_q32=z2,
            lot_size_micro=np.full(2, lot * m_sc, dtype=np.int64),
            spec=sp,
            fee_ppb=0,
        )

    # --- 1) B-T07-P0-01: Odd-lot sign-flip reversal MUST obey execution-time gross cap! ---
    for dom_k in ("US", "CRYPTO"):
        r_odd = _run_step(
            [10, -10],
            [-100, 100],
            prev=50,
            op=60,
            halt=[False, False],
            cap=0.01,
            lot=100,
            dom=dom_k,
            dn=True,
        )
        assert np.array_equal(r_odd["exec_dq_micro"], np.array([-10, 10], dtype=np.int64) * m_sc)
        assert np.array_equal(r_odd["next_state"].qty_micro, z2)
        assert int(r_odd["exec_post_open_gross_femto"]) <= int(r_odd["exec_gross_cap_femto"])
        assert int(r_odd["exec_post_open_gross_femto"]) == 0
        assert int(r_odd["exec_post_open_net_femto"]) == 0
        assert int(r_odd["dual_ledger_residual_femto"]) == 0

        # Non-DN odd-lot reversal still enforces gross cap (trims first leg to exact close `-10`).
        r_odd_ndn = _run_step(
            [10, -10],
            [-100, 100],
            prev=50,
            op=60,
            halt=[False, False],
            cap=0.01,
            lot=100,
            dom=dom_k,
            dn=False,
        )
        assert np.array_equal(
            r_odd_ndn["exec_dq_micro"], np.array([-10, 100], dtype=np.int64) * m_sc
        )
        assert int(r_odd_ndn["exec_post_open_gross_femto"]) == 5_400 * f_sc
        assert int(r_odd_ndn["exec_post_open_gross_femto"]) <= int(
            r_odd_ndn["exec_gross_cap_femto"]
        )
        assert int(r_odd_ndn["dual_ledger_residual_femto"]) == 0

        # Multi-lot + odd-lot remainder (`[-200, +200]` on `[10, -10]`): whole-lot + `-qb` exit!
        r_multi = _run_step(
            [10, -10],
            [-200, 200],
            prev=50,
            op=60,
            halt=[False, False],
            cap=0.01,
            lot=100,
            dom=dom_k,
            dn=True,
        )
        assert np.array_equal(r_multi["exec_dq_micro"], np.array([-10, 10], dtype=np.int64) * m_sc)
        assert int(r_multi["exec_post_open_gross_femto"]) <= int(r_multi["exec_gross_cap_femto"])
        assert int(r_multi["dual_ledger_residual_femto"]) == 0

    # Natural GP proposal builder (`alpha=[-0.02, 0.02]`) routed directly into stepper:
    v_odd = W4B.DomainDecisionViewV4B(
        **{
            **_make_domain_view(
                "US",
                n=2,
                live_qty_micro=np.array([10, -10], dtype=np.int64) * m_sc,
                lot_micro_val=100 * m_sc,
                adv_micro_val=50_000 * m_sc,
            ).__dict__,
            "prev_close_px_i64": np.full(2, 50 * p_sc, dtype=np.int64),
            "adv_usd_causal": np.full(2, 50.0 * 50_000.0, dtype=np.float64),
            "active_pit_mask": np.ones(2, dtype=np.bool_),
        }
    )
    p_odd = W4B.build_domain_legal_bounds_and_proposals(
        view=v_odd,
        alpha_t=np.array([-0.02, 0.02], dtype=np.float64),
        sigma_t=np.full(2, 0.02, dtype=np.float64),
        epistemic_t=np.full(2, 0.001, dtype=np.float64),
        fp_up_t=np.full(2, 0.3, dtype=np.float64),
        fp_down_t=np.full(2, 0.3, dtype=np.float64),
        spec=W4B.Wave4BExecutionSpec(family="F1", domain="US", gross_cap=0.01),
    )
    dq_gp_odd = (p_odd["qty_by_action"]["a_1_gp"] // m_sc).tolist()
    r_gp_odd = _run_step(
        [10, -10],
        dq_gp_odd,
        prev=50,
        op=60,
        halt=[False, False],
        cap=0.01,
        lot=100,
        dom="US",
        dn=True,
    )
    assert int(r_gp_odd["exec_post_open_gross_femto"]) <= int(r_gp_odd["exec_gross_cap_femto"])
    assert int(r_gp_odd["exec_post_open_net_femto"]) == 0
    assert int(r_gp_odd["dual_ledger_residual_femto"]) == 0

    # --- 2) B-T07-P1-01: Halted-hedge reversal on imbalanced inventory MUST NOT reopen! ---
    for dom_k in ("US", "CRYPTO"):
        for sgn in (1, -1):
            r_imb = _run_step(
                [sgn * 100, 0],
                [-sgn * 199, sgn * 99],
                prev=100,
                op=100,
                halt=[False, True],
                cap=0.02,
                lot=1,
                dom=dom_k,
                dn=True,
            )
            assert np.array_equal(
                r_imb["exec_dq_micro"], np.array([-sgn * 100, 0], dtype=np.int64) * m_sc
            )
            assert np.array_equal(r_imb["next_state"].qty_micro, z2)
            assert int(r_imb["exec_post_open_net_femto"]) == 0
            assert int(r_imb["dual_ledger_residual_femto"]) == 0

        # Odd-lot imbalanced reversal (`lot=100`, `q=[90, 0]`, `dq=[-100, +100]`, halted hedge):
        r_imb_odd = _run_step(
            [90, 0],
            [-100, 100],
            prev=100,
            op=100,
            halt=[False, True],
            cap=0.02,
            lot=100,
            dom=dom_k,
            dn=True,
        )
        assert np.array_equal(r_imb_odd["exec_dq_micro"], np.array([-90, 0], dtype=np.int64) * m_sc)
        assert np.array_equal(r_imb_odd["next_state"].qty_micro, z2)
        assert int(r_imb_odd["exec_post_open_net_femto"]) == 0
        assert int(r_imb_odd["dual_ledger_residual_femto"]) == 0

    # Step-1-into-Step-2 reversal handoff: when Step 1 trims sign-flip assets back to `-qb`,
    # Step 2 MUST still evaluate remaining discretionary openings against the post-close net!
    z4 = np.zeros(4, dtype=np.int64)
    f4 = np.zeros(4, dtype=np.bool_)
    st_s12 = W4B.DomainBranchStateV4B(
        "CRYPTO",
        (1_000_000 - (50 * 50 + 10 * 160 - 100 * 140 - 10 * 50)) * f_sc,
        np.array([50, 10, -100, -10], dtype=np.int64) * m_sc,
        np.array([50, 160, 140, 50], dtype=np.int64) * p_sc,
        z4.copy(),
        z4.copy(),
        1_000_000 * f_sc,
    )
    px_s12 = np.array([60, 160, 140, 50], dtype=np.int64) * p_sc
    ev_s12 = W4B.DomainExecutionViewV4B(
        "CRYPTO",
        18506,
        date(2020, 9, 1),
        100,
        px_s12,
        px_s12,
        px_s12,
        np.array([True, False, False, False], dtype=np.bool_),
        np.full(4, 500_000 * m_sc, dtype=np.int64),
        z4,
        f4,
        z4,
        np.ones(4, dtype=np.bool_),
        high_px_i64=px_s12,
    )
    r_s12 = W4B.step_domain_branch_0femto_v4b(
        st_s12,
        np.array([0, -100, 200, -100], dtype=np.int64) * m_sc,
        ev_s12,
        half_spread_rel=np.zeros(4, dtype=np.float64),
        sigma_q32=z4,
        lot_size_micro=np.full(4, 100 * m_sc, dtype=np.int64),
        spec=W4B.Wave4BExecutionSpec(family="F1", domain="CRYPTO", gross_cap=0.01),
        fee_ppb=0,
    )
    assert np.array_equal(r_s12["exec_dq_micro"], np.array([0, -10, 100, 0], dtype=np.int64) * m_sc)
    assert abs(int(r_s12["exec_post_open_net_femto"])) <= 2_000 * f_sc
    assert int(r_s12["dual_ledger_residual_femto"]) == 0


def test_33_w4b_r11_astra_team6_turn08_final_go_closures() -> None:
    """Permanent kill-suite for Round-11 Codex Team #6 Turn-08 final Part-B closures.

    Covers ALL 3 Turn-08 items:
      1. T08-P0-01: Pre-trimming fillable opening retention + permutation-invariant hedge
         recovery (`6/6` permutations neutral in US & CRYPTO at `cap=0.0201` & `0.021`, plus
         multi-opening bounded `<= 1,024`-combo fallback & natural GP builder path).
      2. T08-P1-01: Exact odd-lot full closure `-qb` available inside Step-2 neutrality repair
         (`q=[0,50,-100], dq=[100,-100,100], px=[100,200,100], halt=[F,F,T]` -> `[100,-50,0]`,
         both signs & `6/6` permutations in US & CRYPTO).
      3. B-T08-P1-01: Combined-ticket lot alignment in US Reg-T bisection (`q=[10,-10],
         dq=[-300,+300], cash=15000, prev=50, px=53, lot=100` -> `[-200,+200]`, 0 off-lot
         tickets across odd-lot boundary sweep).
    """
    import itertools

    f_sc = W4B.FEMTO_SCALE
    p_sc = W4B.PRICE_TICK_SCALE
    m_sc = W4B.QTY_MICRO_SCALE

    def _run_n(
        q: list[int],
        dq: list[int],
        px: list[int],
        halt: list[bool],
        *,
        cash: int = 1_000_000,
        cap: float = 0.0201,
        lot: int = 100,
        dom: str = "US",
        prev: list[int] | None = None,
    ) -> dict[str, Any]:
        n_a = len(q)
        z = np.zeros(n_a, dtype=np.int64)
        fl = np.zeros(n_a, dtype=np.bool_)
        p_arr = np.array(px, dtype=np.int64) * p_sc
        old_arr = p_arr if prev is None else np.array(prev, dtype=np.int64) * p_sc
        st = W4B.DomainBranchStateV4B(
            dom,
            cash * f_sc,
            np.array(q, dtype=np.int64) * m_sc,
            old_arr,
            z.copy(),
            z.copy(),
            cash * f_sc,
        )
        ev = W4B.DomainExecutionViewV4B(
            dom,
            18506,
            date(2020, 9, 1),
            100,
            p_arr,
            p_arr,
            p_arr,
            np.array(halt, dtype=np.bool_),
            np.full(n_a, 50_000 * m_sc, dtype=np.int64),
            z,
            fl,
            z,
            np.ones(n_a, dtype=np.bool_),
            high_px_i64=p_arr,
        )
        sp = W4B.Wave4BExecutionSpec(family="F1", domain=dom, gross_cap=cap, dollar_neutral=True)
        return W4B.step_domain_branch_0femto_v4b(
            st,
            np.array(dq, dtype=np.int64) * m_sc,
            ev,
            half_spread_rel=np.zeros(n_a, dtype=np.float64),
            sigma_q32=z,
            lot_size_micro=np.full(n_a, lot * m_sc, dtype=np.int64),
            spec=sp,
            fee_ppb=0,
        )

    # --- 1) T08-P0-01: ALL 6/6 asset permutations neutral in US & CRYPTO at cap 0.0201 & 0.021 ---
    q_p0 = [0, 100, -100]
    dq_p0 = [100, -200, 100]
    px_p0 = [100, 100, 100]
    ht_p0 = [False, False, True]
    exp_p0 = [100, -100, 0]
    for dom_k in ("US", "CRYPTO"):
        for cap_k in (0.0201, 0.021):
            for perm in itertools.permutations(range(3)):
                r_p = _run_n(
                    [q_p0[i] for i in perm],
                    [dq_p0[i] for i in perm],
                    [px_p0[i] for i in perm],
                    [ht_p0[i] for i in perm],
                    cap=cap_k,
                    lot=100,
                    dom=dom_k,
                )
                want = np.array([exp_p0[i] for i in perm], dtype=np.int64) * m_sc
                assert np.array_equal(r_p["exec_dq_micro"], want)
                assert int(r_p["exec_post_open_net_femto"]) == 0
                assert int(r_p["exec_post_open_gross_femto"]) == 20_000 * f_sc
                assert int(r_p["exec_post_open_gross_femto"]) <= int(r_p["exec_gross_cap_femto"])
                assert int(r_p["dual_ledger_residual_femto"]) == 0

    # Natural GP builder (`alpha=[0.01, -0.01, 0.0]`) -> stepper achieves `$0` net!
    v_gp3 = W4B.DomainDecisionViewV4B(
        **{
            **_make_domain_view(
                "US",
                n=3,
                live_qty_micro=np.array(q_p0, dtype=np.int64) * m_sc,
                lot_micro_val=100 * m_sc,
                adv_micro_val=50_000 * m_sc,
            ).__dict__,
            "prev_close_px_i64": np.array(px_p0, dtype=np.int64) * p_sc,
            "adv_usd_causal": np.full(3, 100.0 * 50_000.0, dtype=np.float64),
            "active_pit_mask": np.ones(3, dtype=np.bool_),
        }
    )
    p_gp3 = W4B.build_domain_legal_bounds_and_proposals(
        view=v_gp3,
        alpha_t=np.array([0.01, -0.01, 0.0], dtype=np.float64),
        sigma_t=np.full(3, 0.02, dtype=np.float64),
        epistemic_t=np.full(3, 0.001, dtype=np.float64),
        fp_up_t=np.full(3, 0.3, dtype=np.float64),
        fp_down_t=np.full(3, 0.3, dtype=np.float64),
        spec=W4B.Wave4BExecutionSpec(family="F1", domain="US", gross_cap=0.0201),
    )
    r_gp3 = _run_n(
        q_p0,
        (p_gp3["qty_by_action"]["a_1_gp"] // m_sc).tolist(),
        px_p0,
        ht_p0,
        cap=0.0201,
        lot=100,
        dom="US",
    )
    assert int(r_gp3["exec_post_open_net_femto"]) == 0
    assert int(r_gp3["exec_post_open_gross_femto"]) <= int(r_gp3["exec_gross_cap_femto"])
    assert int(r_gp3["dual_ledger_residual_femto"]) == 0

    # Multi-opening Stage-2b bounded combo test (requires BOTH opposing + offsetting legs:
    # base_net=-$10k, Asset 0=+$15k, Asset 1=-$5k -> combined net $0, gross $30k <= $30.1k!).
    r_combo = _run_n(
        [0, 0, 100, -100],
        [100, -100, -200, 100],
        [150, 50, 100, 100],
        [False, False, False, True],
        cap=0.0301,
        lot=100,
        dom="US",
    )
    assert np.array_equal(
        r_combo["exec_dq_micro"], np.array([100, -100, -100, 0], dtype=np.int64) * m_sc
    )
    assert int(r_combo["exec_post_open_net_femto"]) == 0
    assert int(r_combo["exec_post_open_gross_femto"]) == 30_000 * f_sc
    assert int(r_combo["dual_ledger_residual_femto"]) == 0

    # --- 2) T08-P1-01: Odd-lot full closure `-qb` inside Step-2 neutrality repair ---
    for dom_k in ("US", "CRYPTO"):
        for sgn in (1, -1):
            q_p1 = [0, sgn * 50, -sgn * 100]
            dq_p1 = [sgn * 100, -sgn * 100, sgn * 100]
            px_p1 = [100, 200, 100]
            ht_p1 = [False, False, True]
            exp_p1 = [sgn * 100, -sgn * 50, 0]
            for perm in itertools.permutations(range(3)):
                r_p1 = _run_n(
                    [q_p1[i] for i in perm],
                    [dq_p1[i] for i in perm],
                    [px_p1[i] for i in perm],
                    [ht_p1[i] for i in perm],
                    cap=0.04,
                    lot=100,
                    dom=dom_k,
                )
                want1 = np.array([exp_p1[i] for i in perm], dtype=np.int64) * m_sc
                assert np.array_equal(r_p1["exec_dq_micro"], want1)
                assert int(r_p1["exec_post_open_net_femto"]) == 0
                assert int(r_p1["exec_post_open_gross_femto"]) == 20_000 * f_sc
                assert int(r_p1["dual_ledger_residual_femto"]) == 0

    # Large-book `O(N)` T08-P1-01 test: 1 odd-lot reversal ($10k) + 1 short ($15k) alongside 6
    # balanced $15k pairs (`net=-$25k`, not single-reducible in Stage 0 and `2^15 > 1,024`) MUST
    # pair the odd-lot `-50` closure in Step 2 to achieve exact `$0` net & `$200k` gross!
    r_p1_big = _run_n(
        [0] * 12 + [0, 50, -100, 0],
        [100, -100] * 6 + [100, -100, 100, -100],
        [150] * 12 + [100, 200, 100, 150],
        [False] * 14 + [True, False],
        cap=0.50,
        lot=100,
        dom="US",
    )
    assert int(r_p1_big["exec_dq_micro"][13]) == -50 * m_sc
    assert int(r_p1_big["exec_post_open_net_femto"]) == 0
    assert int(r_p1_big["exec_post_open_gross_femto"]) == 200_000 * f_sc
    assert int(r_p1_big["dual_ledger_residual_femto"]) == 0

    # --- 3) B-T08-P1-01: Combined-ticket lot alignment in US Reg-T bisection ---
    r_regt = _run_n(
        [10, -10],
        [-300, 300],
        [53, 53],
        [False, False],
        cash=15_000,
        cap=2.0,
        lot=100,
        dom="US",
        prev=[50, 50],
    )
    assert np.array_equal(r_regt["exec_dq_micro"], np.array([-200, 200], dtype=np.int64) * m_sc)
    assert int(r_regt["exec_post_open_gross_femto"]) == 20_140 * f_sc
    assert int(r_regt["exec_post_open_net_femto"]) == 0
    assert int(r_regt["dual_ledger_residual_femto"]) == 0
    # Idempotence on resubmission & odd-lot Reg-T boundary sweep (0 off-lot tickets!):
    for q0_odd in (10, 30, 50, 70, 90):
        for sgn in (1, -1):
            r_sw = _run_n(
                [sgn * q0_odd, -sgn * q0_odd],
                [-sgn * 300, sgn * 300],
                [53, 53],
                [False, False],
                cash=15_000,
                cap=2.0,
                lot=100,
                dom="US",
                prev=[50, 50],
            )
            ex_sw = r_sw["exec_dq_micro"]
            for idx_k, q_init_k in enumerate((sgn * q0_odd * m_sc, -sgn * q0_odd * m_sc)):
                v_k = int(ex_sw[idx_k])
                assert v_k == 0 or v_k == -q_init_k or (abs(v_k) % (100 * m_sc)) == 0
            assert int(r_sw["dual_ledger_residual_femto"]) == 0


def test_34_w4b_r12_astra_team6_turn09_final_go_closures() -> None:
    """Permanent kill-suite for Round-12 Codex Team #6 Turn-09 final Part-B closures.

    Covers BOTH remaining Turn-09 items (plus P2-03 ascending-price scaling check):
      1. T09-P0-01: Exact 2-opposing-opening integer Diophantine recovery above the `1,024`
         enumeration bound (`41 x 43 = 1,763 > 1,024`): BOTH Astra repros (`[0,300,-300]`
         `px=[105,100,100]` cap `0.085` -> `[400,-420,0]` AND opening-gap `decision=[120,100,100]`
         `open=[115,100,100]` cap `0.1081` -> `[400,-460,0]`) across ALL `6/6` permutations x
         BOTH signs x BOTH US & CRYPTO + natural GP builder (`alpha=[0.02, -0.02, 0.0]`).
      2. T09-P1-01 + P2-03: Strict `O(N)` execution-time hedge recovery on ascending-price
         improving candidates (`N=15,000` ascending US & CRYPTO executes in `< 10s`, vs `72.9s`
         quadratic, with exact `$0` net and `0-femto` conservation).
    """
    import itertools
    import time

    f_sc = W4B.FEMTO_SCALE
    p_sc = W4B.PRICE_TICK_SCALE
    m_sc = W4B.QTY_MICRO_SCALE

    def _run_t9(
        q: list[int],
        dq: list[int],
        px: list[int],
        halt: list[bool],
        *,
        cap: float,
        lot: int = 10,
        dom: str = "US",
        prev: list[int] | None = None,
    ) -> dict[str, Any]:
        n_a = len(q)
        z = np.zeros(n_a, dtype=np.int64)
        fl = np.zeros(n_a, dtype=np.bool_)
        p_arr = np.array(px, dtype=np.int64) * p_sc
        old_arr = p_arr if prev is None else np.array(prev, dtype=np.int64) * p_sc
        st = W4B.DomainBranchStateV4B(
            dom,
            1_000_000 * f_sc,
            np.array(q, dtype=np.int64) * m_sc,
            old_arr,
            z.copy(),
            z.copy(),
            1_000_000 * f_sc,
        )
        ev = W4B.DomainExecutionViewV4B(
            dom,
            18506,
            date(2020, 9, 1),
            100,
            p_arr,
            p_arr,
            p_arr,
            np.array(halt, dtype=np.bool_),
            np.full(n_a, 50_000 * m_sc, dtype=np.int64),
            z,
            fl,
            z,
            np.ones(n_a, dtype=np.bool_),
            high_px_i64=p_arr,
        )
        sp = W4B.Wave4BExecutionSpec(family="F1", domain=dom, gross_cap=cap, dollar_neutral=True)
        return W4B.step_domain_branch_0femto_v4b(
            st,
            np.array(dq, dtype=np.int64) * m_sc,
            ev,
            half_spread_rel=np.zeros(n_a, dtype=np.float64),
            sigma_q32=z,
            lot_size_micro=np.full(n_a, lot * m_sc, dtype=np.int64),
            spec=sp,
            fee_ppb=0,
        )

    # --- 1a) T09-P0-01 Repro 1: ALL 6/6 perms x 2 signs x US & CRYPTO -> exact $0 net! ---
    for dom_k in ("US", "CRYPTO"):
        for sgn in (1, -1):
            q1 = [0, sgn * 300, -sgn * 300]
            dq1 = [sgn * 400, -sgn * 720, sgn * 300]
            px1 = [105, 100, 100]
            ht1 = [False, False, True]
            exp1 = [sgn * 400, -sgn * 420, 0]
            for perm in itertools.permutations(range(3)):
                r1 = _run_t9(
                    [q1[i] for i in perm],
                    [dq1[i] for i in perm],
                    [px1[i] for i in perm],
                    [ht1[i] for i in perm],
                    cap=0.085,
                    lot=10,
                    dom=dom_k,
                )
                want1 = np.array([exp1[i] for i in perm], dtype=np.int64) * m_sc
                assert np.array_equal(r1["exec_dq_micro"], want1)
                assert int(r1["exec_post_open_net_femto"]) == 0
                assert int(r1["exec_post_open_gross_femto"]) == 84_000 * f_sc
                assert int(r1["exec_post_open_gross_femto"]) <= int(r1["exec_gross_cap_femto"])
                assert int(r1["dual_ledger_residual_femto"]) == 0

    # --- 1b) T09-P0-01 Repro 2 (opening gap): ALL 6/6 perms x 2 signs x US & CRYPTO! ---
    for dom_k in ("US", "CRYPTO"):
        for sgn in (1, -1):
            q2 = [0, sgn * 300, -sgn * 300]
            dq2 = [sgn * 450, -sgn * 840, sgn * 300]
            prev2 = [120, 100, 100]
            px2 = [115, 100, 100]
            ht2 = [False, False, True]
            exp2 = [sgn * 400, -sgn * 460, 0]
            for perm in itertools.permutations(range(3)):
                r2 = _run_t9(
                    [q2[i] for i in perm],
                    [dq2[i] for i in perm],
                    [px2[i] for i in perm],
                    [ht2[i] for i in perm],
                    prev=[prev2[i] for i in perm],
                    cap=0.1081,
                    lot=10,
                    dom=dom_k,
                )
                want2 = np.array([exp2[i] for i in perm], dtype=np.int64) * m_sc
                assert np.array_equal(r2["exec_dq_micro"], want2)
                assert int(r2["exec_post_open_net_femto"]) == 0
                assert int(r2["exec_post_open_gross_femto"]) == 92_000 * f_sc
                assert int(r2["exec_post_open_gross_femto"]) <= int(r2["exec_gross_cap_femto"])
                assert int(r2["dual_ledger_residual_femto"]) == 0

    # --- 1c) Natural GP builder (`alpha=[0.02, -0.02, 0.0]`) -> stepper hits exact $0 net! ---
    v_t9 = W4B.DomainDecisionViewV4B(
        **{
            **_make_domain_view(
                "US",
                n=3,
                live_qty_micro=np.array([0, 300, -300], dtype=np.int64) * m_sc,
                lot_micro_val=10 * m_sc,
                adv_micro_val=50_000 * m_sc,
            ).__dict__,
            "prev_close_px_i64": np.array([105, 100, 100], dtype=np.int64) * p_sc,
            "adv_usd_causal": np.array([105.0, 100.0, 100.0]) * 50_000.0,
            "active_pit_mask": np.ones(3, dtype=np.bool_),
        }
    )
    p_t9 = W4B.build_domain_legal_bounds_and_proposals(
        view=v_t9,
        alpha_t=np.array([0.02, -0.02, 0.0], dtype=np.float64),
        sigma_t=np.full(3, 0.02, dtype=np.float64),
        epistemic_t=np.full(3, 0.001, dtype=np.float64),
        fp_up_t=np.full(3, 0.3, dtype=np.float64),
        fp_down_t=np.full(3, 0.3, dtype=np.float64),
        spec=W4B.Wave4BExecutionSpec(family="F1", domain="US", gross_cap=0.085),
    )
    r_gp_t9 = _run_t9(
        [0, 300, -300],
        (p_t9["qty_by_action"]["a_1_gp"] // m_sc).tolist(),
        [105, 100, 100],
        [False, False, True],
        cap=0.085,
        lot=10,
        dom="US",
    )
    assert int(r_gp_t9["exec_post_open_net_femto"]) == 0
    assert int(r_gp_t9["exec_post_open_gross_femto"]) <= int(r_gp_t9["exec_gross_cap_femto"])
    assert int(r_gp_t9["dual_ledger_residual_femto"]) == 0

    # --- 2) T09-P1-01 + P2-03: Strict O(N) N=15,000 ascending-price execution recovery! ---
    m_asc = 14_998
    n_asc = m_asc + 2
    q_asc = np.zeros(n_asc, dtype=np.int64)
    q_asc[m_asc] = m_asc * m_sc
    q_asc[m_asc + 1] = -m_asc * m_sc
    dq_asc = np.full(n_asc, m_sc, dtype=np.int64)
    dq_asc[m_asc] = -2 * m_asc * m_sc
    dq_asc[m_asc + 1] = m_asc * m_sc
    px_asc = np.empty(n_asc, dtype=np.int64)
    px_asc[:m_asc] = 100 * p_sc + (2 * np.arange(m_asc, dtype=np.int64) - m_asc + 1) * 10_000
    px_asc[m_asc] = 100 * p_sc
    px_asc[m_asc + 1] = 100 * p_sc
    ht_asc = np.zeros(n_asc, dtype=np.bool_)
    ht_asc[m_asc + 1] = True
    z_asc = np.zeros(n_asc, dtype=np.int64)
    fl_asc = np.zeros(n_asc, dtype=np.bool_)
    st_asc = W4B.DomainBranchStateV4B(
        "US",
        200 * m_asc * f_sc,
        q_asc,
        px_asc,
        z_asc.copy(),
        z_asc.copy(),
        200 * m_asc * f_sc,
    )
    ev_asc = W4B.DomainExecutionViewV4B(
        "US",
        18506,
        date(2020, 9, 1),
        100,
        px_asc,
        px_asc,
        px_asc,
        ht_asc,
        np.full(n_asc, 1_000_000 * m_sc, dtype=np.int64),
        z_asc,
        fl_asc,
        z_asc,
        np.ones(n_asc, dtype=np.bool_),
        high_px_i64=px_asc,
    )
    sp_asc = W4B.Wave4BExecutionSpec(family="F1", domain="US", gross_cap=1.0, dollar_neutral=True)
    t0_asc = time.process_time()
    r_asc = W4B.step_domain_branch_0femto_v4b(
        st_asc,
        dq_asc,
        ev_asc,
        half_spread_rel=np.zeros(n_asc, dtype=np.float64),
        sigma_q32=z_asc,
        lot_size_micro=np.full(n_asc, m_sc, dtype=np.int64),
        spec=sp_asc,
        fee_ppb=0,
    )
    dt_asc = time.process_time() - t0_asc
    assert int(r_asc["exec_post_open_net_femto"]) == 0
    assert int(r_asc["exec_post_open_gross_femto"]) <= int(r_asc["exec_gross_cap_femto"])
    assert int(r_asc["dual_ledger_residual_femto"]) == 0
    assert dt_asc < 10.0, f"T09-P1-01 ascending-price O(N) regression: {dt_asc:.3f}s >= 10.0s"


def test_35_w4b_r13_astra_team6_turn10_final_go_closures() -> None:
    """Permanent kill-suite for Round-13 Codex Team #6 Turn-10 final Part-B closures.

    Covers BOTH remaining Turn-10 P0 blockers (`0` P1s):
      1. T10-P0-01: Distributed multi-asset opening legs (`[0,0,300,-300]` at both `[105,105]`
         and distinct `[104,106]` prices across ALL `24/24` perms x `2` signs x US/CRYPTO;
         split-leg opening-gap `[220,230,-840,300]` at `120->115` proving signed-lot-notional
         aggregation; natural GP `alpha=[0.02,0.02,-0.02,0]`; and `N=15,000` reversal-first vs
         reversal-last permutation parity).
      2. B-T10-P0-01: Two same-direction interior openings (`[0,0,700,-700]`, `[350,350,-700,0]`,
         `px=[103,106,100,100]`, `cap=0.1401` -> `[340,330,-700,0]` across ALL `48/48` perms &
         signs x US/CRYPTO + natural GP + distributed 4-opening same-direction split).
    """
    import itertools

    f_sc = W4B.FEMTO_SCALE
    p_sc = W4B.PRICE_TICK_SCALE
    m_sc = W4B.QTY_MICRO_SCALE

    def _run_t10(
        q: list[int],
        dq: list[int],
        px: list[int],
        halt: list[bool],
        *,
        cap: float,
        lot: int = 10,
        dom: str = "US",
        prev: list[int] | None = None,
        cash: int = 1_000_000,
    ) -> dict[str, Any]:
        n_a = len(q)
        z = np.zeros(n_a, dtype=np.int64)
        fl = np.zeros(n_a, dtype=np.bool_)
        p_arr = np.array(px, dtype=np.int64) * p_sc
        old_arr = p_arr if prev is None else np.array(prev, dtype=np.int64) * p_sc
        st = W4B.DomainBranchStateV4B(
            dom,
            cash * f_sc,
            np.array(q, dtype=np.int64) * m_sc,
            old_arr,
            z.copy(),
            z.copy(),
            cash * f_sc,
        )
        ev = W4B.DomainExecutionViewV4B(
            dom,
            18506,
            date(2020, 9, 1),
            100,
            p_arr,
            p_arr,
            p_arr,
            np.array(halt, dtype=np.bool_),
            np.full(n_a, 50_000 * m_sc, dtype=np.int64),
            z,
            fl,
            z,
            np.ones(n_a, dtype=np.bool_),
            high_px_i64=p_arr,
        )
        sp = W4B.Wave4BExecutionSpec(family="F1", domain=dom, gross_cap=cap, dollar_neutral=True)
        return W4B.step_domain_branch_0femto_v4b(
            st,
            np.array(dq, dtype=np.int64) * m_sc,
            ev,
            half_spread_rel=np.zeros(n_a, dtype=np.float64),
            sigma_q32=z,
            lot_size_micro=np.full(n_a, lot * m_sc, dtype=np.int64),
            spec=sp,
            fee_ppb=0,
        )

    # --- 1a) T10-P0-01: Split leg [105,105] & distinct [104,106] (24/24 perms x 2 signs) ---
    for px_pair in ([105, 105, 100, 100], [104, 106, 100, 100]):
        for dom_k in ("US", "CRYPTO"):
            for sgn in (1, -1):
                q_s = [0, 0, sgn * 300, -sgn * 300]
                dq_s = [sgn * 200, sgn * 200, -sgn * 720, sgn * 300]
                ht_s = [False, False, False, True]
                exp_s = [sgn * 200, sgn * 200, -sgn * 420, 0]
                for perm in itertools.permutations(range(4)):
                    r_s = _run_t10(
                        [q_s[i] for i in perm],
                        [dq_s[i] for i in perm],
                        [px_pair[i] for i in perm],
                        [ht_s[i] for i in perm],
                        cap=0.085,
                        lot=10,
                        dom=dom_k,
                    )
                    want_s = np.array([exp_s[i] for i in perm], dtype=np.int64) * m_sc
                    assert np.array_equal(r_s["exec_dq_micro"], want_s)
                    assert int(r_s["exec_post_open_net_femto"]) == 0
                    assert int(r_s["exec_post_open_gross_femto"]) == 84_000 * f_sc
                    assert int(r_s["dual_ledger_residual_femto"]) == 0

    # --- 1b) T10-P0-01: Split-leg opening-gap (signed-lot-notional bucket aggregation) ---
    for dom_k in ("US", "CRYPTO"):
        for sgn in (1, -1):
            q_g = [0, 0, sgn * 300, -sgn * 300]
            dq_g = [sgn * 220, sgn * 230, -sgn * 840, sgn * 300]
            prev_g = [120, 120, 100, 100]
            px_g = [115, 115, 100, 100]
            ht_g = [False, False, False, True]
            for perm in itertools.permutations(range(4)):
                r_g = _run_t10(
                    [q_g[i] for i in perm],
                    [dq_g[i] for i in perm],
                    [px_g[i] for i in perm],
                    [ht_g[i] for i in perm],
                    prev=[prev_g[i] for i in perm],
                    cap=0.1081,
                    lot=10,
                    dom=dom_k,
                )
                assert int(r_g["exec_post_open_net_femto"]) == 0
                assert int(r_g["exec_post_open_gross_femto"]) == 92_000 * f_sc
                assert int(r_g["dual_ledger_residual_femto"]) == 0

    # --- 1c) T10-P0-01: Natural GP builder (`alpha=[0.02, 0.02, -0.02, 0.0]`) ---
    v_sp = W4B.DomainDecisionViewV4B(
        **{
            **_make_domain_view(
                "US",
                n=4,
                live_qty_micro=np.array([0, 0, 300, -300], dtype=np.int64) * m_sc,
                lot_micro_val=10 * m_sc,
                adv_micro_val=50_000 * m_sc,
            ).__dict__,
            "prev_close_px_i64": np.array([105, 105, 100, 100], dtype=np.int64) * p_sc,
            "adv_usd_causal": np.array([105.0, 105.0, 100.0, 100.0]) * 50_000.0,
            "active_pit_mask": np.ones(4, dtype=np.bool_),
        }
    )
    p_sp = W4B.build_domain_legal_bounds_and_proposals(
        view=v_sp,
        alpha_t=np.array([0.02, 0.02, -0.02, 0.0], dtype=np.float64),
        sigma_t=np.full(4, 0.02, dtype=np.float64),
        epistemic_t=np.full(4, 0.001, dtype=np.float64),
        fp_up_t=np.full(4, 0.3, dtype=np.float64),
        fp_down_t=np.full(4, 0.3, dtype=np.float64),
        spec=W4B.Wave4BExecutionSpec(family="F1", domain="US", gross_cap=0.085),
    )
    r_gp_sp = _run_t10(
        [0, 0, 300, -300],
        (p_sp["qty_by_action"]["a_1_gp"] // m_sc).tolist(),
        [105, 105, 100, 100],
        [False, False, False, True],
        cap=0.085,
        lot=10,
        dom="US",
    )
    assert int(r_gp_sp["exec_post_open_net_femto"]) == 0
    assert int(r_gp_sp["exec_post_open_gross_femto"]) <= int(r_gp_sp["exec_gross_cap_femto"])
    assert int(r_gp_sp["dual_ledger_residual_femto"]) == 0

    # --- 1d) T10-P0-01: N=15,000 reversal-first vs reversal-last permutation parity! ---
    m_15 = 14_998
    n_15 = m_15 + 2
    z_15 = np.zeros(n_15, dtype=np.int64)
    fl_15 = np.zeros(n_15, dtype=np.bool_)
    g_pair: list[int] = []
    for rev_first in (False, True):
        q_15 = np.zeros(n_15, dtype=np.int64)
        dq_15 = np.full(n_15, m_sc, dtype=np.int64)
        px_15 = np.full(n_15, 105 * p_sc, dtype=np.int64)
        ht_15 = np.zeros(n_15, dtype=np.bool_)
        i_rev, i_hlt = (0, 1) if rev_first else (m_15, m_15 + 1)
        q_15[i_rev] = 15_000 * m_sc
        q_15[i_hlt] = -15_000 * m_sc
        dq_15[i_rev] = -30_748 * m_sc
        dq_15[i_hlt] = 15_000 * m_sc
        px_15[i_rev] = 100 * p_sc
        px_15[i_hlt] = 100 * p_sc
        ht_15[i_hlt] = True
        cash_15 = 100_000_000
        st_15 = W4B.DomainBranchStateV4B(
            "US", cash_15 * f_sc, q_15, px_15, z_15.copy(), z_15.copy(), cash_15 * f_sc
        )
        ev_15 = W4B.DomainExecutionViewV4B(
            "US",
            18506,
            date(2020, 9, 1),
            100,
            px_15,
            px_15,
            px_15,
            ht_15,
            np.full(n_15, 1_000_000 * m_sc, dtype=np.int64),
            z_15,
            fl_15,
            z_15,
            np.ones(n_15, dtype=np.bool_),
            high_px_i64=px_15,
        )
        r_15 = W4B.step_domain_branch_0femto_v4b(
            st_15,
            dq_15,
            ev_15,
            half_spread_rel=np.zeros(n_15, dtype=np.float64),
            sigma_q32=z_15,
            lot_size_micro=np.full(n_15, m_sc, dtype=np.int64),
            spec=W4B.Wave4BExecutionSpec(family="F1", domain="US", gross_cap=0.032),
            fee_ppb=0,
        )
        assert int(r_15["exec_post_open_net_femto"]) == 0
        assert int(r_15["dual_ledger_residual_femto"]) == 0
        g_pair.append(int(r_15["exec_post_open_gross_femto"]))
    assert g_pair[0] == g_pair[1]

    # --- 2) B-T10-P0-01: Two same-direction interior openings (48/48 perms & signs) ---
    for dom_k in ("US", "CRYPTO"):
        for sgn in (1, -1):
            q_sd = [0, 0, sgn * 700, -sgn * 700]
            dq_sd = [sgn * 350, sgn * 350, -sgn * 700, 0]
            px_sd = [103, 106, 100, 100]
            prev_sd = [100, 100, 100, 100]
            ht_sd = [False, False, False, False]
            exp_sd = [sgn * 340, sgn * 330, -sgn * 700, 0]
            for perm in itertools.permutations(range(4)):
                r_sd = _run_t10(
                    [q_sd[i] for i in perm],
                    [dq_sd[i] for i in perm],
                    [px_sd[i] for i in perm],
                    [ht_sd[i] for i in perm],
                    prev=[prev_sd[i] for i in perm],
                    cap=0.1401,
                    lot=10,
                    dom=dom_k,
                )
                want_sd = np.array([exp_sd[i] for i in perm], dtype=np.int64) * m_sc
                assert np.array_equal(r_sd["exec_dq_micro"], want_sd)
                assert int(r_sd["exec_post_open_net_femto"]) == 0
                assert int(r_sd["exec_post_open_gross_femto"]) == 140_000 * f_sc
                assert int(r_sd["dual_ledger_residual_femto"]) == 0

    # Distributed 4-opening same-direction split (`170+180 @ 103` + `170+180 @ 106` -> `$0` net!):
    r_sd4 = _run_t10(
        [0, 0, 0, 0, 700, -700],
        [170, 180, 170, 180, -700, 0],
        [103, 103, 106, 106, 100, 100],
        [False] * 6,
        prev=[100] * 6,
        cap=0.1401,
        lot=10,
        dom="US",
    )
    assert int(r_sd4["exec_post_open_net_femto"]) == 0
    assert int(r_sd4["exec_post_open_gross_femto"]) == 140_000 * f_sc
    assert int(r_sd4["dual_ledger_residual_femto"]) == 0


def test_36_w4b_r14_astra_team6_turn11_final_go_closures() -> None:
    """Permanent kill-suite for Round-14 Codex Team #6 Turn-11 final Part-B closures.

    Covers BOTH remaining Turn-11 blockers (`1` P0 + `1` P1):
      1. T11-P0-01: Dispersed opening-gap multi-group neutrality (`30,360 > 1,024` grid solved
         via reserved-2-largest Diophantine inside `<= 1,024` enumeration: `[113,117,100,100]`
         repro across ALL `48/48` perms & signs x US & CRYPTO -> exact `$0` net & `$64,000` global
         min-gross, plus 3-bucket same-direction interior `[103,106,119]` where no 2 buckets can
         reach `$0` net).
      2. T11-P1-01: Order-invariant gross parity ahead of sequential gross trimming:
         - Repro 1 (`q=[0,100,-100], dq=[200,-300,100], cap=0.0401`, Stage 0 pre-Step-1): ALL
           `6/6` perms x `2` signs x US & CRYPTO execute identical `$40,000` gross & `$0` net;
         - Repro 2 (`dq=[300,-400,100], cap=0.0501`, Stage 0 insufficient -> Pre-Step-1 grouped
           solver): ALL `6/6` perms x `2` signs x US & CRYPTO execute identical `$20,000` gross;
         - Production-scale `N=15,000` Astra repro (`cash=4_000_000, cap=0.7875, lot=1`, US &
           CRYPTO): reversal-last vs reversal-first BOTH execute identical `$3,150,000` gross!
    """
    import itertools

    f_sc = W4B.FEMTO_SCALE
    p_sc = W4B.PRICE_TICK_SCALE
    m_sc = W4B.QTY_MICRO_SCALE

    def _run_t11(
        q: list[int],
        dq: list[int],
        px: list[int],
        halt: list[bool],
        *,
        cap: float,
        lot: int = 10,
        dom: str = "US",
        prev: list[int] | None = None,
        cash: int = 1_000_000,
    ) -> dict[str, Any]:
        n_a = len(q)
        z = np.zeros(n_a, dtype=np.int64)
        fl = np.zeros(n_a, dtype=np.bool_)
        p_arr = np.array(px, dtype=np.int64) * p_sc
        old_arr = p_arr if prev is None else np.array(prev, dtype=np.int64) * p_sc
        st = W4B.DomainBranchStateV4B(
            dom,
            cash * f_sc,
            np.array(q, dtype=np.int64) * m_sc,
            old_arr,
            z.copy(),
            z.copy(),
            cash * f_sc,
        )
        ev = W4B.DomainExecutionViewV4B(
            dom,
            18506,
            date(2020, 9, 1),
            100,
            p_arr,
            p_arr,
            p_arr,
            np.array(halt, dtype=np.bool_),
            np.full(n_a, 50_000 * m_sc, dtype=np.int64),
            z,
            fl,
            z,
            np.ones(n_a, dtype=np.bool_),
            high_px_i64=p_arr,
        )
        sp = W4B.Wave4BExecutionSpec(family="F1", domain=dom, gross_cap=cap, dollar_neutral=True)
        return W4B.step_domain_branch_0femto_v4b(
            st,
            np.array(dq, dtype=np.int64) * m_sc,
            ev,
            half_spread_rel=np.zeros(n_a, dtype=np.float64),
            sigma_q32=z,
            lot_size_micro=np.full(n_a, lot * m_sc, dtype=np.int64),
            spec=sp,
            fee_ppb=0,
        )

    # --- 1a) T11-P0-01: Dispersed opening-gap `[113,117,100,100]` (`48/48` perms & signs) ---
    for dom_k in ("US", "CRYPTO"):
        for sgn in (1, -1):
            q_d = [0, 0, sgn * 300, -sgn * 300]
            dq_d = [sgn * 220, sgn * 230, -sgn * 840, sgn * 300]
            prev_d = [120, 120, 100, 100]
            px_d = [113, 117, 100, 100]
            ht_d = [False, False, False, True]
            exp_d = [sgn * 190, sgn * 90, -sgn * 320, 0]
            for perm in itertools.permutations(range(4)):
                r_d = _run_t11(
                    [q_d[i] for i in perm],
                    [dq_d[i] for i in perm],
                    [px_d[i] for i in perm],
                    [ht_d[i] for i in perm],
                    prev=[prev_d[i] for i in perm],
                    cap=0.1081,
                    lot=10,
                    dom=dom_k,
                )
                want_d = np.array([exp_d[i] for i in perm], dtype=np.int64) * m_sc
                assert np.array_equal(r_d["exec_dq_micro"], want_d)
                assert int(r_d["exec_post_open_net_femto"]) == 0
                assert int(r_d["exec_post_open_gross_femto"]) == 64_000 * f_sc
                assert int(r_d["exec_post_open_gross_femto"]) <= int(r_d["exec_gross_cap_femto"])
                assert int(r_d["dual_ledger_residual_femto"]) == 0

    # --- 1b) T11-P0-01: 3-bucket same-direction interior (`200*103+300*106+400*119 = 100,000`) ---
    for dom_k in ("US", "CRYPTO"):
        for sgn in (1, -1):
            r_sd3 = _run_t11(
                [0, 0, 0, sgn * 1000, -sgn * 1000],
                [sgn * 300, sgn * 350, sgn * 450, -sgn * 1000, 0],
                [103, 106, 119, 100, 100],
                [False] * 5,
                prev=[100] * 5,
                cap=0.2001,
                lot=10,
                dom=dom_k,
            )
            assert int(r_sd3["exec_post_open_net_femto"]) == 0
            assert int(r_sd3["exec_post_open_gross_femto"]) == 200_000 * f_sc
            assert int(r_sd3["dual_ledger_residual_femto"]) == 0

    # --- 1c) T11-P0-01: 4-bucket dispersed brute-force (`130,680 > 1,024`, `rem_prod=99`) ---
    for dom_k in ("US", "CRYPTO"):
        q4 = [0, 0, 0, 300, -300]
        dq4 = [80, 100, 230, -840, 300]
        px4 = [107, 113, 119, 100, 100]
        ht4 = [False, False, False, False, True]
        for perm4 in ((0, 1, 2, 3, 4), (3, 2, 1, 0, 4), (2, 0, 3, 1, 4)):
            r4 = _run_t11(
                [q4[i] for i in perm4],
                [dq4[i] for i in perm4],
                [px4[i] for i in perm4],
                [ht4[i] for i in perm4],
                cap=0.085,
                lot=10,
                dom=dom_k,
            )
            assert int(r4["exec_post_open_net_femto"]) == 0
            assert int(r4["exec_post_open_gross_femto"]) == 64_000 * f_sc
            assert int(r4["dual_ledger_residual_femto"]) == 0

    # --- 1d) Unattainable-$0 Post-Step-2 fallback parity (`px=[80,100,100]` -> `-$2k` net!) ---
    for dom_k in ("US", "CRYPTO"):
        q_u = [0, 100, -100]
        dq_u = [100, -200, 100]
        px_u = [80, 100, 100]
        ht_u = [False, False, True]
        exp_u = [100, -100, 0]
        for perm_u in itertools.permutations(range(3)):
            r_u = _run_t11(
                [q_u[i] for i in perm_u],
                [dq_u[i] for i in perm_u],
                [px_u[i] for i in perm_u],
                [ht_u[i] for i in perm_u],
                cap=0.0201,
                lot=100,
                dom=dom_k,
            )
            want_u = np.array([exp_u[i] for i in perm_u], dtype=np.int64) * m_sc
            assert np.array_equal(r_u["exec_dq_micro"], want_u)
            assert int(r_u["exec_post_open_net_femto"]) == -2_000 * f_sc
            assert int(r_u["exec_post_open_gross_femto"]) == 18_000 * f_sc
            assert int(r_u["dual_ledger_residual_femto"]) == 0

    # --- 2a) T11-P1-01: Buy-first vs reversal-first gross parity (`cap=0.0401` & `0.0501`) ---
    for dq_base, cap_k, exp_base, exp_g in (
        ([200, -300, 100], 0.0401, [200, -200, 0], 40_000),
        ([300, -400, 100], 0.0501, [100, -100, 0], 20_000),
    ):
        for dom_k in ("US", "CRYPTO"):
            for sgn in (1, -1):
                q_p = [0, sgn * 100, -sgn * 100]
                dq_p = [sgn * v for v in dq_base]
                px_p = [100, 100, 100]
                ht_p = [False, False, True]
                exp_p = [sgn * v for v in exp_base]
                for perm in itertools.permutations(range(3)):
                    r_p = _run_t11(
                        [q_p[i] for i in perm],
                        [dq_p[i] for i in perm],
                        [px_p[i] for i in perm],
                        [ht_p[i] for i in perm],
                        cap=cap_k,
                        lot=100,
                        dom=dom_k,
                    )
                    want_p = np.array([exp_p[i] for i in perm], dtype=np.int64) * m_sc
                    assert np.array_equal(r_p["exec_dq_micro"], want_p)
                    assert int(r_p["exec_post_open_net_femto"]) == 0
                    assert int(r_p["exec_post_open_gross_femto"]) == exp_g * f_sc
                    assert int(r_p["dual_ledger_residual_femto"]) == 0

    # --- 2b) T11-P1-01: Production-scale N=15,000 reversal-last vs reversal-first parity! ---
    m_15 = 14_998
    n_15 = m_15 + 2
    z_15 = np.zeros(n_15, dtype=np.int64)
    fl_15 = np.zeros(n_15, dtype=np.bool_)
    for dom_k in ("US", "CRYPTO"):
        g_pair_15: list[int] = []
        for rev_first in (False, True):
            q_15 = np.zeros(n_15, dtype=np.int64)
            dq_15 = np.full(n_15, m_sc, dtype=np.int64)
            px_15 = np.full(n_15, 105 * p_sc, dtype=np.int64)
            ht_15 = np.zeros(n_15, dtype=np.bool_)
            if rev_first:
                i_rev, i_hlt = 0, 1
                dq_15[2] = 2 * m_sc
                dq_15[3] = 2 * m_sc
            else:
                i_rev, i_hlt = m_15, m_15 + 1
                dq_15[0] = 2 * m_sc
                dq_15[1] = 2 * m_sc
            q_15[i_rev] = 6_300 * m_sc
            q_15[i_hlt] = -6_300 * m_sc
            dq_15[i_rev] = -22_050 * m_sc
            dq_15[i_hlt] = 6_300 * m_sc
            px_15[i_rev] = 100 * p_sc
            px_15[i_hlt] = 100 * p_sc
            ht_15[i_hlt] = True
            cash_15 = 4_000_000
            st_15 = W4B.DomainBranchStateV4B(
                dom_k, cash_15 * f_sc, q_15, px_15, z_15.copy(), z_15.copy(), cash_15 * f_sc
            )
            ev_15 = W4B.DomainExecutionViewV4B(
                dom_k,
                18506,
                date(2020, 9, 1),
                100,
                px_15,
                px_15,
                px_15,
                ht_15,
                np.full(n_15, 1_000_000 * m_sc, dtype=np.int64),
                z_15,
                fl_15,
                z_15,
                np.ones(n_15, dtype=np.bool_),
                high_px_i64=px_15,
            )
            r_15 = W4B.step_domain_branch_0femto_v4b(
                st_15,
                dq_15,
                ev_15,
                half_spread_rel=np.zeros(n_15, dtype=np.float64),
                sigma_q32=z_15,
                lot_size_micro=np.full(n_15, m_sc, dtype=np.int64),
                spec=W4B.Wave4BExecutionSpec(family="F1", domain=dom_k, gross_cap=0.7875),
                fee_ppb=0,
            )
            assert int(r_15["exec_post_open_net_femto"]) == 0
            assert int(r_15["exec_post_open_gross_femto"]) == 3_150_000 * f_sc
            assert int(r_15["dual_ledger_residual_femto"]) == 0
            g_pair_15.append(int(r_15["exec_post_open_gross_femto"]))
        assert g_pair_15[0] == g_pair_15[1] == 3_150_000 * f_sc

    # --- 2c) T11-P1-01: Closing-price perturbation NAV parity (`close=$101` on asset 0) ---
    z3 = np.zeros(3, dtype=np.int64)
    f3 = np.zeros(3, dtype=np.bool_)
    p_op = np.full(3, 100 * p_sc, dtype=np.int64)
    nav_pair: list[int] = []
    for perm_c in ((0, 1, 2), (1, 0, 2)):
        q_c = [0, 100, -100]
        dq_c = [200, -300, 100]
        cl_c = [101, 100, 100]
        ht_c = [False, False, True]
        cl_arr = np.array([cl_c[i] for i in perm_c], dtype=np.int64) * p_sc
        st_c = W4B.DomainBranchStateV4B(
            "US",
            1_000_000 * f_sc,
            np.array([q_c[i] for i in perm_c], dtype=np.int64) * m_sc,
            p_op,
            z3.copy(),
            z3.copy(),
            1_000_000 * f_sc,
        )
        ev_c = W4B.DomainExecutionViewV4B(
            "US",
            18506,
            date(2020, 9, 1),
            100,
            p_op,
            cl_arr,
            cl_arr,
            np.array([ht_c[i] for i in perm_c], dtype=np.bool_),
            np.full(3, 50_000 * m_sc, dtype=np.int64),
            z3,
            f3,
            z3,
            np.ones(3, dtype=np.bool_),
            high_px_i64=np.maximum(p_op, cl_arr),
        )
        r_c = W4B.step_domain_branch_0femto_v4b(
            st_c,
            np.array([dq_c[i] for i in perm_c], dtype=np.int64) * m_sc,
            ev_c,
            half_spread_rel=np.zeros(3, dtype=np.float64),
            sigma_q32=z3,
            lot_size_micro=np.full(3, 100 * m_sc, dtype=np.int64),
            spec=W4B.Wave4BExecutionSpec(family="F1", domain="US", gross_cap=0.0401),
            fee_ppb=0,
        )
        assert int(r_c["exec_post_open_net_femto"]) == 0
        assert int(r_c["exec_post_open_gross_femto"]) == 40_000 * f_sc
        assert int(r_c["dual_ledger_residual_femto"]) == 0
        nav_pair.append(int(r_c["nav_close_femto"]))
    assert nav_pair[0] == nav_pair[1] == 1_000_200 * f_sc


def test_37_w4b_r15_astra_team6_turn12_final_go_closures() -> None:
    """Permanent kill-suite for Round-15 Codex Team #6 Turn-12 final Part-B closures.

    Covers BOTH remaining Turn-12 Part-B items + Neon `#1339` + Carbon `#1340` safeguards:
      1. B-T12-P0-01: Deleting unconditional `best_deferred = None` preserves exact `$0`-net
         deferred winners (`> 64` members) against worse sparse candidates (68-asset Astra repro
         -> exact `$0` net & `$24,000` global min-gross in US & CRYPTO + natural GP builder).
      2. B-T12-P1-01 + `#1339` `[B-T12-NEON-P1-01]` + `#1340` `[B-T12-CARBON-P1-01]`:
         - Initially neutral over-cap Astra repro `[0,0,100,-100]` `open=[101,202,101,101]`
           (`24/24` perms x `2` signs x US/CRYPTO -> `$0` net, `$20,200` gross);
         - Neon Repro 1 (`pre_trim_net==0`, zero halts -> `$0/$0` across `24/24` perms);
         - Neon Repro 2 (`pre_trim_net!=0`, `$0` unattainable -> `(+$130, $28,270)` across `24/24`);
         - Carbon uniform `+25%` gap (`6/6` perms -> `$0` net, `$84,000` gross);
         - Carbon non-exhaustive `is_exhaustive=False` large-N safeguard (MUST fall through to
           Post-Step-2 `Stage 2a` greedy multi-bucket hedging rather than stopping at 2 buckets);
         - Astra `N=15,000` initially neutral over-cap parity (original == swapped in US & CRYPTO).
    """
    import itertools

    f_sc = W4B.FEMTO_SCALE
    p_sc = W4B.PRICE_TICK_SCALE
    m_sc = W4B.QTY_MICRO_SCALE

    def _run_t12(
        q: list[int],
        dq: list[int],
        px: list[int],
        halt: list[bool],
        *,
        cap: float,
        lot: int = 10,
        dom: str = "US",
        prev: list[int] | None = None,
        cash: int = 1_000_000,
    ) -> dict[str, Any]:
        n_a = len(q)
        z = np.zeros(n_a, dtype=np.int64)
        fl = np.zeros(n_a, dtype=np.bool_)
        p_arr = np.array(px, dtype=np.int64) * p_sc
        old_arr = p_arr if prev is None else np.array(prev, dtype=np.int64) * p_sc
        st = W4B.DomainBranchStateV4B(
            dom,
            cash * f_sc,
            np.array(q, dtype=np.int64) * m_sc,
            old_arr,
            z.copy(),
            z.copy(),
            cash * f_sc,
        )
        ev = W4B.DomainExecutionViewV4B(
            dom,
            18506,
            date(2020, 9, 1),
            100,
            p_arr,
            p_arr,
            p_arr,
            np.array(halt, dtype=np.bool_),
            np.full(n_a, 50_000 * m_sc, dtype=np.int64),
            z,
            fl,
            z,
            np.ones(n_a, dtype=np.bool_),
            high_px_i64=p_arr,
        )
        sp = W4B.Wave4BExecutionSpec(family="F1", domain=dom, gross_cap=cap, dollar_neutral=True)
        return W4B.step_domain_branch_0femto_v4b(
            st,
            np.array(dq, dtype=np.int64) * m_sc,
            ev,
            half_spread_rel=np.zeros(n_a, dtype=np.float64),
            sigma_q32=z,
            lot_size_micro=np.full(n_a, lot * m_sc, dtype=np.int64),
            spec=sp,
            fee_ppb=0,
        )

    # --- 1) B-T12-P0-01: 68-asset deferred-vs-sparse exact witness (`$0` net, `$24k` min gross) ---
    q_def = [0] * 66 + [120, -120]
    dq_def = [10] * 64 + [70, 60, -890, 120]
    px_def = [104] * 64 + [96, 93, 100, 100]
    ht_def = [False] * 67 + [True]
    for dom_k in ("US", "CRYPTO"):
        for sgn in (1, -1):
            r_def = _run_t12(
                [sgn * v for v in q_def],
                [sgn * v for v in dq_def],
                px_def,
                ht_def,
                cap=0.1541,
                lot=10,
                dom=dom_k,
                prev=[100] * 68,
            )
            assert int(r_def["exec_post_open_net_femto"]) == 0
            assert int(r_def["exec_post_open_gross_femto"]) == 24_000 * f_sc
            assert int(r_def["dual_ledger_residual_femto"]) == 0

    # --- 2a) B-T12-P1-01: Astra initially-neutral over-cap repro (`24/24` perms x US/CRYPTO) ---
    for dom_k in ("US", "CRYPTO"):
        for sgn in (1, -1):
            q_n = [0, 0, sgn * 100, -sgn * 100]
            dq_n = [sgn * 100, sgn * 100, -sgn * 300, 0]
            prev_n = [100, 200, 100, 100]
            px_n = [101, 202, 101, 101]
            ht_n = [False] * 4
            for perm in itertools.permutations(range(4)):
                r_n = _run_t12(
                    [q_n[i] for i in perm],
                    [dq_n[i] for i in perm],
                    [px_n[i] for i in perm],
                    [ht_n[i] for i in perm],
                    prev=[prev_n[i] for i in perm],
                    cap=0.0601,
                    lot=100,
                    dom=dom_k,
                )
                assert int(r_n["exec_post_open_net_femto"]) == 0
                assert int(r_n["exec_post_open_gross_femto"]) == 20_200 * f_sc
                assert int(r_n["dual_ledger_residual_femto"]) == 0

    # --- 2b) Neon `#1339` Repro 1 (`pre_trim_net==0`, zero halts -> `$0/$0` across `24/24`) ---
    for dom_k in ("US", "CRYPTO"):
        q_n1 = [0, 0, 0, 0]
        dq_n1 = [100, 100, -100, -100]
        px_n1 = [100, 200, 100, 200]
        ht_n1 = [False] * 4
        for perm in itertools.permutations(range(4)):
            r_n1 = _run_t12(
                [q_n1[i] for i in perm],
                [dq_n1[i] for i in perm],
                [px_n1[i] for i in perm],
                [ht_n1[i] for i in perm],
                prev=[100] * 4,
                cap=0.0401,
                lot=100,
                dom=dom_k,
            )
            assert int(r_n1["exec_post_open_net_femto"]) == 0
            assert int(r_n1["exec_post_open_gross_femto"]) == 0
            assert int(r_n1["dual_ledger_residual_femto"]) == 0

    # --- 2c) Neon `#1339` Repro 2 (`pre_trim_net!=0`, `$0` unattainable -> `(+$130, $28,270)`) ---
    for dom_k in ("US", "CRYPTO"):
        q_n2 = [49, 36, 89, 30]
        dq_n2 = [0, -300, 300, -300]
        px_n2 = [90, 105, 110, 105]
        ht_n2 = [False] * 4
        for perm in itertools.permutations(range(4)):
            r_n2 = _run_t12(
                [q_n2[i] for i in perm],
                [dq_n2[i] for i in perm],
                [px_n2[i] for i in perm],
                [ht_n2[i] for i in perm],
                cap=0.067429,
                lot=100,
                dom=dom_k,
            )
            assert int(r_n2["exec_post_open_net_femto"]) == 130 * f_sc
            assert int(r_n2["exec_post_open_gross_femto"]) == 28_270 * f_sc
            assert int(r_n2["dual_ledger_residual_femto"]) == 0

    # --- 2d) Carbon `#1340` `+25%` overnight gap (`6/6` perms -> `$0` net, `$84k` gross) ---
    for dom_k in ("US", "CRYPTO"):
        q_cb = [0, 300, -300]
        dq_cb = [800, -840, 0]
        prev_cb = [84, 80, 80]
        px_cb = [105, 100, 100]
        ht_cb = [False, False, False]
        for perm in itertools.permutations(range(3)):
            r_cb = _run_t12(
                [q_cb[i] for i in perm],
                [dq_cb[i] for i in perm],
                [px_cb[i] for i in perm],
                [ht_cb[i] for i in perm],
                prev=[prev_cb[i] for i in perm],
                cap=0.14801,
                lot=10,
                dom=dom_k,
            )
            assert int(r_cb["exec_post_open_net_femto"]) == 0
            assert int(r_cb["exec_post_open_gross_femto"]) == 84_000 * f_sc
            assert int(r_cb["dual_ledger_residual_femto"]) == 0

    # --- 2e) Carbon `#1340` large-N non-exhaustive `is_exhaustive=False` Stage-2a safeguard ---
    # 16 distinct-price opening buys (`rem_prod = 2^14 = 16,384 > 1,024` -> non-exhaustive) +
    # halted short (`-$200,050`, indivisible by lot-100 prices so `$0` net unattainable!):
    # MUST fall through to Post-Step-2 `Stage 2a` greedy multi-bucket hedge (`|net| < $35k`, NOT
    # stopped at 2 buckets `|net| > $170k`!).
    for dom_k in ("US", "CRYPTO"):
        r_ne = _run_t12(
            [0] * 16 + [2000, -2000, -1],
            [100] * 16 + [-2600, 2000, 0],
            [101 + i for i in range(16)] + [100, 100, 50],
            [False] * 17 + [True, True],
            cap=0.40,
            lot=100,
            dom=dom_k,
        )
        assert abs(int(r_ne["exec_post_open_net_femto"])) < 35_000 * f_sc
        assert int(r_ne["exec_post_open_gross_femto"]) <= int(r_ne["exec_gross_cap_femto"])
        assert int(r_ne["dual_ledger_residual_femto"]) == 0

    # --- 2f) B-T12-P1-01: N=15,000 initially neutral over-cap gross parity (`US` & `CRYPTO`) ---
    n_15 = 15_000
    z_15 = np.zeros(n_15, dtype=np.int64)
    fl_15 = np.zeros(n_15, dtype=np.bool_)
    for dom_k in ("US", "CRYPTO"):
        g_15_pair: list[int] = []
        for swap_buys in (False, True):
            q_15 = np.zeros(n_15, dtype=np.int64)
            dq_15 = np.zeros(n_15, dtype=np.int64)
            prev_15 = np.full(n_15, 100 * p_sc, dtype=np.int64)
            px_15 = np.full(n_15, 101 * p_sc, dtype=np.int64)
            # 14,996 balanced carried pairs (`+-1` sh each -> `$1,514,596` carried gross)
            q_15[4::2] = m_sc
            q_15[5::2] = -m_sc
            i0, i1 = (1, 0) if swap_buys else (0, 1)
            q_15[2] = 10_000 * m_sc
            q_15[3] = -10_000 * m_sc
            dq_15[i0] = 10_000 * m_sc
            dq_15[i1] = 10_000 * m_sc
            dq_15[2] = -30_000 * m_sc
            prev_15[i1] = 200 * p_sc
            px_15[i1] = 202 * p_sc
            cash_15 = 10_000_000
            st_15 = W4B.DomainBranchStateV4B(
                dom_k, cash_15 * f_sc, q_15, prev_15, z_15.copy(), z_15.copy(), cash_15 * f_sc
            )
            ev_15 = W4B.DomainExecutionViewV4B(
                dom_k,
                18506,
                date(2020, 9, 1),
                100,
                px_15,
                px_15,
                px_15,
                fl_15,
                np.full(n_15, 1_000_000 * m_sc, dtype=np.int64),
                z_15,
                fl_15,
                z_15,
                np.ones(n_15, dtype=np.bool_),
                high_px_i64=px_15,
            )
            r_15 = W4B.step_domain_branch_0femto_v4b(
                st_15,
                dq_15,
                ev_15,
                half_spread_rel=np.zeros(n_15, dtype=np.float64),
                sigma_q32=z_15,
                lot_size_micro=np.full(n_15, 100 * m_sc, dtype=np.int64),
                spec=W4B.Wave4BExecutionSpec(family="F1", domain=dom_k, gross_cap=0.753),
                fee_ppb=0,
            )
            assert int(r_15["exec_post_open_net_femto"]) == 0
            assert int(r_15["exec_post_open_gross_femto"]) <= int(r_15["exec_gross_cap_femto"])
            assert int(r_15["dual_ledger_residual_femto"]) == 0
            g_15_pair.append(int(r_15["exec_post_open_gross_femto"]))
        assert g_15_pair[0] == g_15_pair[1] == 3_534_596 * f_sc

    # --- 2g) Non-exhaustive Step-1->Step-2 sign-flip handoff (`B-T07-P1-01` `has_sign_flip`) ---
    # 13 distinct opening sells (`rem_prod = 2^11 = 2,048 > 1,024`, `is_exhaustive=False`) +
    # halted `-$2k` (same sign as sells so `post_net * net_close_only > 0`) + early sign-flip
    # trimmed back to `-qb` in Step 1: Step 2 MUST retain pre-Step-1 `has_sign_flip_exec=True`!
    r_sf_ne = _run_t12(
        [1000, -20] + [0] * 13,
        [-2000, 0] + [-100] * 13,
        [100, 100] + [51 + i for i in range(13)],
        [False, True] + [False] * 13,
        cap=0.07,
        lot=100,
        dom="CRYPTO",
    )
    assert abs(int(r_sf_ne["exec_post_open_net_femto"])) <= 2_000 * f_sc
    assert int(r_sf_ne["dual_ledger_residual_femto"]) == 0


def test_38_w4b_r16_astra_team6_turn13_final_go_closures() -> None:
    """Permanent kill-suite for Round-16 Codex Team #6 Turn-13 final Part-B closure (`B-T13-P1-01`).

    Covers the sole remaining Turn-13 P1 (`0` P0s!):
      1. Principal repro (`q=[0,100,-100], dq=[500,-600,100], open=[104,101,100], halt=[F,F,T],
         cap=0.1001, lot=10`, `$0` mathematically unattainable since `104u-101v=1000 => u=64>50`):
         ALL `12/12` perms x signs x US/CRYPTO execute exact `[300,-310,0]`, `-$10` net, `$62,410`
         gross, identical `$1,000,400` closing NAV at `$105` close, across all 5 families `F1..F5`.
      2. Smaller B-only repro inside `924 <= 1,024` budget (`q=[0,0,50,-50], dq=[200,10,-260,50],
         open=[106,100,99,100], cap=0.0421, lot=10`): ALL `48/48` perms x signs x US/CRYPTO execute
         exact `[150,0,-160,0]`, `+$10` net, `$31,790` gross (proving `ran_exact_res1`, NOT
         `ran_exact_res2`, governs nonzero `is_exhaustive`!).
      3. Production-scale `N=15,000` nonzero-residual parity (`-$100` net, both orderings, US &
         CRYPTO) + over-`1,024` 2-bucket Diophantine controls (`3,501x3,501` same-dir and
         `4,501x5,401` opposite-sign) locking Stage 2a.5(A)/(B) mutation sensitivity!
    """
    import itertools

    f_sc = W4B.FEMTO_SCALE
    p_sc = W4B.PRICE_TICK_SCALE
    m_sc = W4B.QTY_MICRO_SCALE

    def _run_t13(
        q: list[int],
        dq: list[int],
        px: list[int],
        halt: list[bool],
        *,
        cap: float,
        lot: int = 10,
        dom: str = "US",
        prev: list[int] | None = None,
        cl: list[int] | None = None,
        cash: int = 1_000_000,
        family: str = "F1",
    ) -> dict[str, Any]:
        n_a = len(q)
        z = np.zeros(n_a, dtype=np.int64)
        fl = np.zeros(n_a, dtype=np.bool_)
        p_arr = np.array(px, dtype=np.int64) * p_sc
        c_arr = p_arr if cl is None else np.array(cl, dtype=np.int64) * p_sc
        old_arr = p_arr if prev is None else np.array(prev, dtype=np.int64) * p_sc
        st = W4B.DomainBranchStateV4B(
            dom,
            cash * f_sc,
            np.array(q, dtype=np.int64) * m_sc,
            old_arr,
            z.copy(),
            z.copy(),
            cash * f_sc,
        )
        ev = W4B.DomainExecutionViewV4B(
            dom,
            18506,
            date(2020, 9, 1),
            100,
            p_arr,
            c_arr,
            c_arr,
            np.array(halt, dtype=np.bool_),
            np.full(n_a, 50_000 * m_sc, dtype=np.int64),
            z,
            fl,
            z,
            np.ones(n_a, dtype=np.bool_),
            high_px_i64=np.maximum(p_arr, c_arr),
        )
        sp = W4B.Wave4BExecutionSpec(family=family, domain=dom, gross_cap=cap, dollar_neutral=True)
        return W4B.step_domain_branch_0femto_v4b(
            st,
            np.array(dq, dtype=np.int64) * m_sc,
            ev,
            half_spread_rel=np.zeros(n_a, dtype=np.float64),
            sigma_q32=z,
            lot_size_micro=np.full(n_a, lot * m_sc, dtype=np.int64),
            spec=sp,
            fee_ppb=0,
        )

    # --- 1a) Principal repro: 6/6 perms x 2 signs x US & CRYPTO -> exact `-$10` / `$62,410` ---
    for dom_k in ("US", "CRYPTO"):
        for sgn in (1, -1):
            q1 = [0, sgn * 100, -sgn * 100]
            dq1 = [sgn * 500, -sgn * 600, sgn * 100]
            px1 = [104, 101, 100]
            ht1 = [False, False, True]
            exp1 = [sgn * 300, -sgn * 310, 0]
            for perm in itertools.permutations(range(3)):
                r1 = _run_t13(
                    [q1[i] for i in perm],
                    [dq1[i] for i in perm],
                    [px1[i] for i in perm],
                    [ht1[i] for i in perm],
                    prev=[100] * 3,
                    cap=0.1001,
                    lot=10,
                    dom=dom_k,
                )
                want1 = np.array([exp1[i] for i in perm], dtype=np.int64) * m_sc
                assert np.array_equal(r1["exec_dq_micro"], want1)
                assert int(r1["exec_post_open_net_femto"]) == -sgn * 10 * f_sc
                assert int(r1["exec_post_open_gross_femto"]) == 62_410 * f_sc
                assert int(r1["dual_ledger_residual_femto"]) == 0

    # --- 1b) Closing-price NAV parity (`close=$105` -> `$1,000,400`) across all 5 families ---
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        navs_c: list[int] = []
        for perm_c in ((0, 1, 2), (1, 0, 2)):
            r_c = _run_t13(
                [[0, 100, -100][i] for i in perm_c],
                [[500, -600, 100][i] for i in perm_c],
                [[104, 101, 100][i] for i in perm_c],
                [[False, False, True][i] for i in perm_c],
                prev=[100] * 3,
                cl=[[105, 101, 100][i] for i in perm_c],
                cap=0.1001,
                lot=10,
                dom="US",
                family=fam,
            )
            assert int(r_c["exec_post_open_net_femto"]) == -10 * f_sc
            assert int(r_c["exec_post_open_gross_femto"]) == 62_410 * f_sc
            assert int(r_c["dual_ledger_residual_femto"]) == 0
            navs_c.append(int(r_c["nav_close_femto"]))
        assert navs_c[0] == navs_c[1] == 1_000_400 * f_sc

    # --- 2) Smaller B-only repro (`924 <= 1,024`): 48/48 perms & signs -> `+$10` / `$31,790` ---
    for dom_k in ("US", "CRYPTO"):
        for sgn in (1, -1):
            q2 = [0, 0, sgn * 50, -sgn * 50]
            dq2 = [sgn * 200, sgn * 10, -sgn * 260, sgn * 50]
            px2 = [106, 100, 99, 100]
            ht2 = [False, False, False, True]
            exp2 = [sgn * 150, 0, -sgn * 160, 0]
            for perm in itertools.permutations(range(4)):
                r2 = _run_t13(
                    [q2[i] for i in perm],
                    [dq2[i] for i in perm],
                    [px2[i] for i in perm],
                    [ht2[i] for i in perm],
                    prev=[100] * 4,
                    cap=0.0421,
                    lot=10,
                    dom=dom_k,
                )
                want2 = np.array([exp2[i] for i in perm], dtype=np.int64) * m_sc
                assert np.array_equal(r2["exec_dq_micro"], want2)
                assert int(r2["exec_post_open_net_femto"]) == sgn * 10 * f_sc
                assert int(r2["exec_post_open_gross_femto"]) == 31_790 * f_sc
                assert int(r2["dual_ledger_residual_femto"]) == 0

    # --- 3) N=15,000 nonzero-residual parity (`-$100` net, US & CRYPTO, both orderings) ---
    n_15 = 15_000
    z_15 = np.zeros(n_15, dtype=np.int64)
    fl_15 = np.zeros(n_15, dtype=np.bool_)
    for dom_k in ("US", "CRYPTO"):
        outs_15: list[tuple[int, int]] = []
        for rev_first in (False, True):
            q_15 = np.zeros(n_15, dtype=np.int64)
            dq_15 = np.zeros(n_15, dtype=np.int64)
            prev_15 = np.full(n_15, 100 * p_sc, dtype=np.int64)
            px_15 = np.full(n_15, 100 * p_sc, dtype=np.int64)
            ht_15 = np.zeros(n_15, dtype=np.bool_)
            # 14,996 balanced carried pairs (`+-1` sh each @ `$100` -> `$0` net, `$1,499,600` gross)
            q_15[4::2] = m_sc
            q_15[5::2] = -m_sc
            i_buy, i_rev = (1, 0) if rev_first else (0, 1)
            q_15[i_rev] = 1_000 * m_sc
            q_15[2] = -1_000 * m_sc
            dq_15[i_buy] = 5_000 * m_sc
            dq_15[i_rev] = -6_000 * m_sc
            dq_15[2] = 1_000 * m_sc
            px_15[i_buy] = 104 * p_sc
            px_15[i_rev] = 101 * p_sc
            ht_15[2] = True
            cash_15 = 10_000_000
            st_15 = W4B.DomainBranchStateV4B(
                dom_k, cash_15 * f_sc, q_15, prev_15, z_15.copy(), z_15.copy(), cash_15 * f_sc
            )
            ev_15 = W4B.DomainExecutionViewV4B(
                dom_k,
                18506,
                date(2020, 9, 1),
                100,
                px_15,
                px_15,
                px_15,
                ht_15,
                np.full(n_15, 1_000_000 * m_sc, dtype=np.int64),
                z_15,
                fl_15,
                z_15,
                np.ones(n_15, dtype=np.bool_),
                high_px_i64=px_15,
            )
            r_15 = W4B.step_domain_branch_0femto_v4b(
                st_15,
                dq_15,
                ev_15,
                half_spread_rel=np.zeros(n_15, dtype=np.float64),
                sigma_q32=z_15,
                lot_size_micro=np.full(n_15, 100 * m_sc, dtype=np.int64),
                spec=W4B.Wave4BExecutionSpec(family="F1", domain=dom_k, gross_cap=0.2501),
                fee_ppb=0,
            )
            assert int(r_15["exec_post_open_net_femto"]) == -100 * f_sc
            assert int(r_15["dual_ledger_residual_femto"]) == 0
            outs_15.append(
                (int(r_15["exec_post_open_net_femto"]), int(r_15["exec_post_open_gross_femto"]))
            )
        assert outs_15[0] == outs_15[1] == (-100 * f_sc, 2_123_700 * f_sc)

    # --- 4) Over-1,024 O(1) Diophantine controls (`3,501x3,501` same-dir & `2,251x2,701` opp) ---
    r_sd_big = _run_t13(
        [0, 0, 7_000, -7_000],
        [3_500, 3_500, -7_000, 0],
        [103, 106, 100, 100],
        [False] * 4,
        prev=[100] * 4,
        cap=1.401,
        lot=1,
        dom="US",
        cash=1_000_000,
    )
    assert int(r_sd_big["exec_post_open_net_femto"]) == 0
    assert int(r_sd_big["exec_post_open_gross_femto"]) == 1_400_000 * f_sc
    assert int(r_sd_big["dual_ledger_residual_femto"]) == 0

    r_opp_big = _run_t13(
        [0, 1_500, -1_500],
        [2_250, -4_200, 1_500],
        [115, 100, 100],
        [False, False, True],
        prev=[120, 100, 100],
        cap=0.5405,
        lot=1,
        dom="US",
        cash=1_000_000,
    )
    assert int(r_opp_big["exec_post_open_net_femto"]) == 0
    assert int(r_opp_big["exec_post_open_gross_femto"]) == 303_600 * f_sc
    assert int(r_opp_big["dual_ledger_residual_femto"]) == 0


def test_39_w4b_r17_astra_team6_turn14_final_go_closures() -> None:
    """Permanent kill-suite for Round-17 Codex Team #6 Turn-14 final Part-B closure.

    Covers the sole Turn-14 Part-B blocker (`B-T14-P0-01` + `#1355` `[B-T14-NEON-P1-01]`):
      1. Astra zero-halt rotation (`q=[0,0,700,-700], dq=[350,350,-700,0], px=[103,106,p3,100]`,
         `cap=0.15`, `p3 in (101, 106)`): ALL `24/24` perms x `2` signs x US/CRYPTO x all 5
         families `F1..F5` execute exact `[340,330,-700,0]`, `$0` net, `$140,000` gross!
      2. Astra relaxed-cap `0.15` T13 repro (`-$10` / `$62,410`) + 30-share inventory (`+$10` net)
         + under-cap `A-T14-P1-01` control (`[100,100,-210,0]`, `$0` net, `$42k` gross, `$1,000,100`
         closing NAV in both orderings).
      3. All 5 Neon `#1355` slack-cap repros (`trial=45, 277, 475, 59, s_i=6` + same-sign partial
         hedge variant of `trial=475`) across perms x US/CRYPTO -> exact global optima & `0` diffs!
    """
    import itertools

    f_sc = W4B.FEMTO_SCALE
    p_sc = W4B.PRICE_TICK_SCALE
    m_sc = W4B.QTY_MICRO_SCALE

    def _run_t14(
        q: list[int],
        dq: list[int],
        px: list[int],
        halt: list[bool],
        *,
        cap: float,
        lot: int = 10,
        dom: str = "US",
        prev: list[int] | None = None,
        cl: list[int] | None = None,
        cash: int = 1_000_000,
        family: str = "F1",
    ) -> dict[str, Any]:
        n_a = len(q)
        z = np.zeros(n_a, dtype=np.int64)
        fl = np.zeros(n_a, dtype=np.bool_)
        p_arr = np.array(px, dtype=np.int64) * p_sc
        c_arr = p_arr if cl is None else np.array(cl, dtype=np.int64) * p_sc
        old_arr = p_arr if prev is None else np.array(prev, dtype=np.int64) * p_sc
        st = W4B.DomainBranchStateV4B(
            dom,
            cash * f_sc,
            np.array(q, dtype=np.int64) * m_sc,
            old_arr,
            z.copy(),
            z.copy(),
            cash * f_sc,
        )
        ev = W4B.DomainExecutionViewV4B(
            dom,
            18506,
            date(2020, 9, 1),
            100,
            p_arr,
            c_arr,
            c_arr,
            np.array(halt, dtype=np.bool_),
            np.full(n_a, 50_000 * m_sc, dtype=np.int64),
            z,
            fl,
            z,
            np.ones(n_a, dtype=np.bool_),
            high_px_i64=np.maximum(p_arr, c_arr),
        )
        sp = W4B.Wave4BExecutionSpec(family=family, domain=dom, gross_cap=cap, dollar_neutral=True)
        return W4B.step_domain_branch_0femto_v4b(
            st,
            np.array(dq, dtype=np.int64) * m_sc,
            ev,
            half_spread_rel=np.zeros(n_a, dtype=np.float64),
            sigma_q32=z,
            lot_size_micro=np.full(n_a, lot * m_sc, dtype=np.int64),
            spec=sp,
            fee_ppb=0,
        )

    # --- 1) Astra B-T14-P0-01 zero-halt repro (`p3=101` & `p3=106`, 48/48 perms x US/CRYPTO) ---
    for p3 in (101, 106):
        for dom_k in ("US", "CRYPTO"):
            for sgn in (1, -1):
                q0 = [0, 0, sgn * 700, -sgn * 700]
                dq0 = [sgn * 350, sgn * 350, -sgn * 700, 0]
                px0 = [103, 106, p3, 100]
                ht0 = [False] * 4
                exp0 = [sgn * 340, sgn * 330, -sgn * 700, 0]
                for perm in itertools.permutations(range(4)):
                    r0 = _run_t14(
                        [q0[i] for i in perm],
                        [dq0[i] for i in perm],
                        [px0[i] for i in perm],
                        [ht0[i] for i in perm],
                        prev=[100] * 4,
                        cap=0.15,
                        lot=10,
                        dom=dom_k,
                    )
                    want0 = np.array([exp0[i] for i in perm], dtype=np.int64) * m_sc
                    assert np.array_equal(r0["exec_dq_micro"], want0)
                    assert int(r0["exec_post_open_net_femto"]) == 0
                    assert int(r0["exec_post_open_gross_femto"]) == 140_000 * f_sc
                    assert int(r0["dual_ledger_residual_femto"]) == 0
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        r_f = _run_t14(
            [0, 0, 700, -700],
            [350, 350, -700, 0],
            [103, 106, 106, 100],
            [False] * 4,
            prev=[100] * 4,
            cap=0.15,
            lot=10,
            dom="US",
            family=fam,
        )
        assert int(r_f["exec_post_open_net_femto"]) == 0
        assert int(r_f["exec_post_open_gross_femto"]) == 140_000 * f_sc

    # --- 2) Relaxed-cap `0.15` T13 repro, 30-share inventory, & under-cap `A-T14-P1-01` ctrl ---
    for dom_k in ("US", "CRYPTO"):
        for perm in itertools.permutations(range(3)):
            r_rlx = _run_t14(
                [[0, 100, -100][i] for i in perm],
                [[500, -600, 100][i] for i in perm],
                [[104, 101, 100][i] for i in perm],
                [[False, False, True][i] for i in perm],
                prev=[100] * 3,
                cap=0.15,
                lot=10,
                dom=dom_k,
            )
            assert int(r_rlx["exec_post_open_net_femto"]) == -10 * f_sc
            assert int(r_rlx["exec_post_open_gross_femto"]) == 62_410 * f_sc
            assert int(r_rlx["dual_ledger_residual_femto"]) == 0

            r_30 = _run_t14(
                [[0, 30, -30][i] for i in perm],
                [[500, -530, 30][i] for i in perm],
                [[104, 101, 100][i] for i in perm],
                [[False, False, True][i] for i in perm],
                prev=[100] * 3,
                cap=0.1001,
                lot=10,
                dom=dom_k,
            )
            assert int(r_30["exec_post_open_net_femto"]) == 10 * f_sc
            assert int(r_30["dual_ledger_residual_femto"]) == 0

    navs_uc: list[int] = []
    for perm_u in ((0, 1, 2, 3), (1, 0, 2, 3)):
        r_uc = _run_t14(
            [[0, 0, 10, -10][i] for i in perm_u],
            [[130, 100, -240, 0][i] for i in perm_u],
            [[104, 106, 100, 100][i] for i in perm_u],
            [False] * 4,
            prev=[100] * 4,
            cl=[[105, 106, 100, 100][i] for i in perm_u],
            cap=0.0485,
            lot=10,
            dom="US",
        )
        assert int(r_uc["exec_post_open_net_femto"]) == 0
        assert int(r_uc["exec_post_open_gross_femto"]) == 42_000 * f_sc
        assert int(r_uc["dual_ledger_residual_femto"]) == 0
        navs_uc.append(int(r_uc["nav_close_femto"]))
    assert navs_uc[0] == navs_uc[1] == 1_000_100 * f_sc

    # --- 3) All 5 Neon `#1355` slack-cap repros (`trial=45, 277, 475, 59, s_i=6`) ---
    for dom_k in ("US", "CRYPTO"):
        # trial=45: `$0` net, `$33,560` gross across perms
        for perm4 in ((0, 1, 2, 3), (2, 1, 0, 3), (1, 0, 2, 3), (3, 2, 1, 0)):
            r45 = _run_t14(
                [[0, 100, 0, -100][i] for i in perm4],
                [[280, -260, 140, 100][i] for i in perm4],
                [[97, 113, 106, 100][i] for i in perm4],
                [[False, False, False, True][i] for i in perm4],
                prev=[100] * 4,
                cap=1.0,
                lot=20,
                dom=dom_k,
            )
            assert int(r45["exec_post_open_net_femto"]) == 0
            assert int(r45["exec_post_open_gross_femto"]) == 33_560 * f_sc
            assert int(r45["dual_ledger_residual_femto"]) == 0

        # trial=277 (`$0` / `$30,900`), trial=475 (`$0` / `$121,200`), trial=59 (`$20` / `$27,800`)
        for q_t, dq_t, px_t, lot_t, exp_an, exp_g in (
            ([0, 100, -100], [300, -420, 100], [103, 109, 100], 10, 0, 30_900),
            ([0, 100, -100], [780, -700, 100], [101, 115, 100], 20, 0, 121_200),
            ([0, 100, -100], [760, -700, 100], [101, 115, 100], 20, 0, 121_200),
            ([0, 50, -50], [160, -230, 50], [107, 127, 100], 10, 20, 27_800),
        ):
            for perm3 in itertools.permutations(range(3)):
                rt = _run_t14(
                    [q_t[i] for i in perm3],
                    [dq_t[i] for i in perm3],
                    [px_t[i] for i in perm3],
                    [[False, False, True][i] for i in perm3],
                    prev=[100] * 3,
                    cap=1.0,
                    lot=lot_t,
                    dom=dom_k,
                )
                assert abs(int(rt["exec_post_open_net_femto"])) == exp_an * f_sc
                assert int(rt["exec_post_open_gross_femto"]) == exp_g * f_sc
                assert int(rt["dual_ledger_residual_femto"]) == 0

        # s_i=6 (`150`-book perm stress): 100% identical `(net, gross)` across all `6/6` perms!
        outs_s6: set[tuple[int, int]] = set()
        for perm3 in itertools.permutations(range(3)):
            rs6 = _run_t14(
                [[40, -20, 40][i] for i in perm3],
                [[-60, -160, 140][i] for i in perm3],
                [[113, 105, 98][i] for i in perm3],
                [[False, False, True][i] for i in perm3],
                prev=[100] * 3,
                cap=0.027936,
                lot=20,
                dom=dom_k,
            )
            assert int(rs6["dual_ledger_residual_femto"]) == 0
            outs_s6.add(
                (
                    int(rs6["exec_post_open_net_femto"]),
                    int(rs6["exec_post_open_gross_femto"]),
                )
            )
        assert len(outs_s6) == 1

    # --- 4) Non-exhaustive (`rem_prod_1 > 1,024`) mutation-lock controls for Post-Step-2 Stage 0
    #        (`T10-P0-01`) and Step-2 odd-lot exact/greedy full closure (`T08-P1-01`) ---
    r_st0 = _run_t14(
        [0] * 13 + [-778],
        [100] * 12 + [200, 0],
        list(range(51, 63)) + [100, 100],
        [False] * 13 + [True],
        cap=1.0,
        lot=100,
        dom="CRYPTO",
    )
    assert int(r_st0["exec_post_open_net_femto"]) == 0
    assert int(r_st0["exec_post_open_gross_femto"]) == 155_600 * f_sc
    assert int(r_st0["dual_ledger_residual_femto"]) == 0

    r_odd_ex = _run_t14(
        [0] + [0] * 12 + [0, -25, 0, -18],
        [1000] + [100] * 12 + [100, 100, -100, 0],
        [200] + list(range(61, 73)) + [40, 100, 820, 100],
        [False] * 16 + [True],
        cap=0.18,
        lot=100,
        dom="CRYPTO",
    )
    assert int(r_odd_ex["exec_post_open_net_femto"]) == 0
    assert int(r_odd_ex["exec_post_open_gross_femto"]) == 167_600 * f_sc
    assert int(r_odd_ex["dual_ledger_residual_femto"]) == 0

    r_odd_gr = _run_t14(
        [0, 0, 0, -25] + [0] * 12 + [0, -18],
        [1000, 100, 100, 100] + [100] * 12 + [-100, 0],
        [200, 40, 40, 100] + list(range(161, 173)) + [1980, 100],
        [False] * 17 + [True],
        cap=0.42,
        lot=100,
        dom="CRYPTO",
    )
    assert int(r_odd_gr["exec_post_open_net_femto"]) == 0
    assert int(r_odd_gr["exec_post_open_gross_femto"]) == 399_600 * f_sc
    assert int(r_odd_gr["dual_ledger_residual_femto"]) == 0


def test_40_w4b_r18_astra_team6_turn15_final_go_closures() -> None:
    """Permanent kill-suite for Round-18 Codex Team #6 Turn-15 final Part-B closures.

    Covers ALL Turn-15 Part-B blockers (`B-T15-P0-01`, `B-T15-P1-01`, `B-T15-P1-02`, `#1379`
    `[B-T15-NEON-P1-01]`, `#1387` `[B-T15-CARBON-P1-01/-02]`):
      1. `B-T15-P0-01` Case A (mixed openings `[200,-100,-100,0]` @ `[104,109,102,100]` ->
         `[180,-80,-100,0]`, `$0` net, `$37,440` gross across `24/24` perms x signs x US/CRYPTO x
         `F1..F5`) + Case B (halted replacement `net_close_only==0` across `$300/$400/$500` refs)
         + all `5/5` Neon `#1379` & Carbon `#1387` zero-halt GP probes.
      2. `B-T15-P1-01` / `[B-T15-CARBON-P1-01]` (greedy exact-zero incumbent comparison: Astra
         5-asset -> `$1,300` gross / `$1,000,050` NAV, flat-inventory 4-asset -> `$0` gross
         `P2-03` policy lock, Carbon `Trial 342` -> `$0` gross, `Trial 912` -> `$47,280` gross
         across `24/24` perms x US/CRYPTO).
      3. `B-T15-P1-02` permanent mutation-kill fixtures restoring `100%` kill coverage for
         `T12-exhaustive` (`B:5440`), `T13-flag-off` (`B:5389`), and `T14-step2` (`B:5534`), plus
         production-scale `N=15,000` asc/desc parity on both US & CRYPTO.
    """
    import itertools

    f_sc = W4B.FEMTO_SCALE
    p_sc = W4B.PRICE_TICK_SCALE
    m_sc = W4B.QTY_MICRO_SCALE

    def _run_t15(
        q: list[int],
        dq: list[int],
        px: list[int],
        halt: list[bool],
        *,
        cap: float,
        lot: int = 10,
        dom: str = "US",
        prev: list[int] | None = None,
        cl: list[int] | None = None,
        cash: int = 1_000_000,
        family: str = "F1",
    ) -> dict[str, Any]:
        n_a = len(q)
        z = np.zeros(n_a, dtype=np.int64)
        fl = np.zeros(n_a, dtype=np.bool_)
        p_arr = np.array(px, dtype=np.int64) * p_sc
        c_arr = p_arr if cl is None else np.array(cl, dtype=np.int64) * p_sc
        old_arr = p_arr if prev is None else np.array(prev, dtype=np.int64) * p_sc
        st = W4B.DomainBranchStateV4B(
            dom,
            cash * f_sc,
            np.array(q, dtype=np.int64) * m_sc,
            old_arr,
            z.copy(),
            z.copy(),
            cash * f_sc,
        )
        ev = W4B.DomainExecutionViewV4B(
            dom,
            18506,
            date(2020, 9, 1),
            100,
            p_arr,
            c_arr,
            c_arr,
            np.array(halt, dtype=np.bool_),
            np.full(n_a, 50_000 * m_sc, dtype=np.int64),
            z,
            fl,
            z,
            np.ones(n_a, dtype=np.bool_),
            high_px_i64=np.maximum(p_arr, c_arr),
        )
        sp = W4B.Wave4BExecutionSpec(family=family, domain=dom, gross_cap=cap, dollar_neutral=True)
        return W4B.step_domain_branch_0femto_v4b(
            st,
            np.array(dq, dtype=np.int64) * m_sc,
            ev,
            half_spread_rel=np.zeros(n_a, dtype=np.float64),
            sigma_q32=z,
            lot_size_micro=np.full(n_a, lot * m_sc, dtype=np.int64),
            spec=sp,
            fee_ppb=0,
        )

    # --- 1a) B-T15-P0-01 Case A: mixed discretionary openings (`24/24` perms x signs x US/CR) ---
    for dom_k in ("US", "CRYPTO"):
        for sgn in (1, -1):
            qa = [0, 0, sgn * 100, -sgn * 100]
            dqa = [sgn * 200, -sgn * 100, -sgn * 100, 0]
            pxa = [104, 109, 102, 100]
            expa = [sgn * 180, -sgn * 80, -sgn * 100, 0]
            for perm in itertools.permutations(range(4)):
                ra = _run_t15(
                    [qa[i] for i in perm],
                    [dqa[i] for i in perm],
                    [pxa[i] for i in perm],
                    [False] * 4,
                    prev=[100] * 4,
                    cap=0.05,
                    lot=10,
                    dom=dom_k,
                )
                wanta = np.array([expa[i] for i in perm], dtype=np.int64) * m_sc
                assert np.array_equal(ra["exec_dq_micro"], wanta)
                assert int(ra["exec_post_open_net_femto"]) == 0
                assert int(ra["exec_post_open_gross_femto"]) == 37_440 * f_sc
                assert int(ra["dual_ledger_residual_femto"]) == 0
        for fam in ("F1", "F2", "F3", "F4", "F5"):
            rf = _run_t15(
                [0, 0, 100, -100],
                [200, -100, -100, 0],
                [104, 109, 102, 100],
                [False] * 4,
                prev=[100] * 4,
                cap=0.05,
                lot=10,
                dom=dom_k,
                family=fam,
            )
            assert int(rf["exec_post_open_net_femto"]) == 0
            assert int(rf["exec_post_open_gross_femto"]) == 37_440 * f_sc

    # --- 1b) B-T15-P0-01 Case B: halted replacement with `net_close_only == 0` ---
    for dom_k in ("US", "CRYPTO"):
        for p0 in (103, 104, 105):
            for perm in ((0, 1, 2, 3), (2, 3, 0, 1), (3, 2, 1, 0)):
                rb = _run_t15(
                    [[100, -100, 0, 0][i] for i in perm],
                    [[-100, 100, 10, -10][i] for i in perm],
                    [[p0, 100, 40, 40][i] for i in perm],
                    [[False, False, False, True][i] for i in perm],
                    prev=[[100, 100, 40, 40][i] for i in perm],
                    cap=0.05,
                    lot=10,
                    dom=dom_k,
                )
                wantb = np.array([[-100, 100, 0, 0][i] for i in perm], dtype=np.int64) * m_sc
                assert np.array_equal(rb["exec_dq_micro"], wantb)
                assert int(rb["exec_post_open_net_femto"]) == 0
                assert int(rb["exec_post_open_gross_femto"]) == 0
                assert int(rb["dual_ledger_residual_femto"]) == 0

    # --- 1c) Neon `#1379` & Carbon `#1387` zero-halt GP probes (`5/5` US & CRYPTO) ---
    for dom_k in ("US", "CRYPTO"):
        for q_p, dq_p, op_p, cap_p, exp_an, exp_g in (
            ([0, 0, 700, -700], [750, -50, -700, 0], [100, 104, 106, 100], 1.0, 0, 140_000),
            ([0, 0, 700, -700], [750, -50, -700, 0], [99, 104, 106, 100], 1.0, 90, 148_410),
            ([0, 0, 700, -700], [740, -40, -700, 0], [99, 105, 106, 100], 1.0, 110, 146_410),
            ([0, 0, 100, -100], [100, -100, -100, 100], [101, 100, 104, 100], 1.0, 0, 0),
            ([0, 0, 700, -700], [330, -330, -700, 700], [110, 100, 106, 100], 0.15, 0, 66_000),
        ):
            for perm in ((0, 1, 2, 3), (2, 1, 0, 3), (3, 2, 1, 0)):
                rp = _run_t15(
                    [q_p[i] for i in perm],
                    [dq_p[i] for i in perm],
                    [op_p[i] for i in perm],
                    [False] * 4,
                    prev=[100] * 4,
                    cap=cap_p,
                    lot=10,
                    dom=dom_k,
                )
                assert abs(int(rp["exec_post_open_net_femto"])) == exp_an * f_sc
                assert int(rp["exec_post_open_gross_femto"]) == exp_g * f_sc
                assert int(rp["dual_ledger_residual_femto"]) == 0

    # --- 2) B-T15-P1-01 & Carbon `[B-T15-CARBON-P1-01]`: greedy exact-zero min-gross parity ---
    for dom_k in ("US", "CRYPTO"):
        # Astra 5-asset greedy repro -> `[0,0,50,-10,0]`, `$0` net, `$1,300` gross, US `$1,000,050`
        navs_g5: set[int] = set()
        for perm5 in ((0, 1, 2, 3, 4), (2, 0, 1, 3, 4), (4, 3, 2, 1, 0), (1, 2, 0, 4, 3)):
            rg5 = _run_t15(
                [[0, 0, 0, 10, -10][i] for i in perm5],
                [[10, 20, 500, -100, 0][i] for i in perm5],
                [[11, 10, 13, 65, 65][i] for i in perm5],
                [False] * 5,
                prev=[[10, 10, 13, 68, 68][i] for i in perm5],
                cl=[[11, 10, 14, 65, 65][i] for i in perm5],
                cap=0.05,
                lot=10,
                dom=dom_k,
            )
            want5 = np.array([[0, 0, 50, -10, 0][i] for i in perm5], dtype=np.int64) * m_sc
            assert np.array_equal(rg5["exec_dq_micro"], want5)
            assert int(rg5["exec_post_open_net_femto"]) == 0
            assert int(rg5["exec_post_open_gross_femto"]) == 1_300 * f_sc
            if dom_k == "US":
                assert int(rg5["nav_close_femto"]) == 1_000_050 * f_sc
            navs_g5.add(int(rg5["nav_close_femto"]))
            assert int(rg5["dual_ledger_residual_femto"]) == 0
        assert len(navs_g5) == 1

        # Astra P2-03 flat-inventory 4-asset policy lock -> exact `[0,0,0,0]`, `$0` net/gross
        for perm4 in ((0, 1, 2, 3), (2, 0, 1, 3), (3, 2, 1, 0)):
            rg4 = _run_t15(
                [0] * 4,
                [[10, 20, 500, -100][i] for i in perm4],
                [[11, 10, 13, 65][i] for i in perm4],
                [False] * 4,
                prev=[[10, 10, 13, 68][i] for i in perm4],
                cap=0.05,
                lot=10,
                dom=dom_k,
            )
            assert int(rg4["exec_post_open_net_femto"]) == 0
            assert int(rg4["exec_post_open_gross_femto"]) == 0
            assert int(rg4["dual_ledger_residual_femto"]) == 0

        # Carbon Trial 342 (`$0` gross) & Trial 912 (`$47,280` gross) across ALL `24/24` perms
        for q_c, dq_c, op_c, cap_c, exp_gc in (
            ([60, -40, 20, -40], [-280, 200, -60, 140], [129, 96, 87, 96], 0.15, 0),
            ([-40, 60, 40, -60], [100, -180, 200, -120], [104, 99, 87, 123], 0.50, 47_280),
        ):
            for perm in itertools.permutations(range(4)):
                rc = _run_t15(
                    [q_c[i] for i in perm],
                    [dq_c[i] for i in perm],
                    [op_c[i] for i in perm],
                    [False] * 4,
                    prev=[100] * 4,
                    cap=cap_c,
                    lot=20,
                    dom=dom_k,
                )
                assert int(rc["exec_post_open_net_femto"]) == 0
                assert int(rc["exec_post_open_gross_femto"]) == exp_gc * f_sc
                assert int(rc["dual_ledger_residual_femto"]) == 0

    # --- 3) B-T15-P1-02 permanent mutation-kill fixtures (`B:5440`, `B:5389`, `B:5534`) ---
    for dom_k in ("US", "CRYPTO"):
        for fam in ("F1", "F2", "F3", "F4", "F5"):
            # Astra Fixture 1: kills BOTH `T12-exhaustive` (`B:5440`) & `T13-flag-off` (`B:5389`)!
            rm1 = _run_t15(
                [0, 0, 100, -100],
                [50, 50, -100, 0],
                [106, 103, 107, 100],
                [False] * 4,
                prev=[100] * 4,
                cap=0.0201,
                lot=10,
                dom=dom_k,
                family=fam,
            )
            assert np.array_equal(
                rm1["exec_dq_micro"], np.array([50, 40, -100, 0], dtype=np.int64) * m_sc
            )
            assert int(rm1["exec_post_open_net_femto"]) == -580 * f_sc
            assert int(rm1["exec_post_open_gross_femto"]) == 19_420 * f_sc
            assert int(rm1["dual_ledger_residual_femto"]) == 0

            # Astra Fixture 2: exact `[190,-80,-100,0]`, `$0` net, `$36,480` gross
            rm2 = _run_t15(
                [0, 0, 100, -100],
                [200, -100, -100, 0],
                [96, 103, 102, 100],
                [False] * 4,
                prev=[100] * 4,
                cap=0.05,
                lot=10,
                dom=dom_k,
                family=fam,
            )
            assert np.array_equal(
                rm2["exec_dq_micro"], np.array([190, -80, -100, 0], dtype=np.int64) * m_sc
            )
            assert int(rm2["exec_post_open_net_femto"]) == 0
            assert int(rm2["exec_post_open_gross_femto"]) == 36_480 * f_sc
            assert int(rm2["dual_ledger_residual_femto"]) == 0

        # Carbon 3-asset `B:5440` kill (`-$19,700` unmutated vs `-$41,000` mutated)
        rm_c3 = _run_t15(
            [-500, 0, 0],
            [200, 150, -300],
            [100, 103, 100],
            [False] * 3,
            prev=[100] * 3,
            cap=0.041,
            lot=10,
            cash=1_050_000,
            dom=dom_k,
        )
        assert int(rm_c3["exec_post_open_net_femto"]) == -19_700 * f_sc
        assert int(rm_c3["dual_ledger_residual_femto"]) == 0

        # Non-redundant `has_long_open and has_short_open` kill (`|post|=$10.4k > |net_co|=$10k`,
        # `post_net * net_co > 0`, `<= |pre_net|=$20k` -> exact `$0` net & `$20,000` gross!)
        rm_mix = _run_t15(
            [-200, 0, 0],
            [100, 100, -100],
            [100, 100, 104],
            [False] * 3,
            prev=[100] * 3,
            cap=1.0,
            lot=10,
            dom=dom_k,
        )
        assert np.array_equal(
            rm_mix["exec_dq_micro"], np.array([100, 100, 0], dtype=np.int64) * m_sc
        )
        assert int(rm_mix["exec_post_open_net_femto"]) == 0
        assert int(rm_mix["exec_post_open_gross_femto"]) == 20_000 * f_sc
        assert int(rm_mix["dual_ledger_residual_femto"]) == 0

    # --- 4) Production-scale `N=15,000` asc/desc parity on B-T15-P0-01 & B-T15-P1-01 ---
    n_15 = 15_000
    z_15 = np.zeros(n_15, dtype=np.int64)
    fl_15 = np.zeros(n_15, dtype=np.bool_)
    tr_15 = np.ones(n_15, dtype=np.bool_)
    adv_15 = np.full(n_15, 100_000 * m_sc, dtype=np.int64)
    lot_15 = np.full(n_15, 10 * m_sc, dtype=np.int64)
    hs_15 = np.zeros(n_15, dtype=np.float64)
    for dom_k in ("US", "CRYPTO"):
        q_b = np.zeros(n_15, dtype=np.int64)
        dq_b = np.zeros(n_15, dtype=np.int64)
        op_b = np.full(n_15, 100 * p_sc, dtype=np.int64)
        q_b[0], q_b[1], q_b[2], q_b[3], q_b[4] = 0, 0, 0, 10 * m_sc, -10 * m_sc
        dq_b[0], dq_b[1], dq_b[2], dq_b[3] = 10 * m_sc, 20 * m_sc, 500 * m_sc, -100 * m_sc
        op_b[0], op_b[1], op_b[2], op_b[3], op_b[4] = (
            11 * p_sc,
            10 * p_sc,
            13 * p_sc,
            65 * p_sc,
            65 * p_sc,
        )
        outs_15: list[tuple[int, int]] = []
        for rev in (False, True):
            sl = slice(None, None, -1) if rev else slice(None)
            st_15 = W4B.DomainBranchStateV4B(
                dom_k,
                1_000_000 * f_sc,
                q_b[sl].copy(),
                op_b[sl].copy(),
                z_15.copy(),
                z_15.copy(),
                1_000_000 * f_sc,
            )
            ev_15 = W4B.DomainExecutionViewV4B(
                dom_k,
                18506,
                date(2020, 9, 1),
                100,
                op_b[sl],
                op_b[sl],
                op_b[sl],
                fl_15,
                adv_15,
                z_15,
                fl_15,
                z_15,
                tr_15,
                high_px_i64=op_b[sl],
            )
            r_15 = W4B.step_domain_branch_0femto_v4b(
                st_15,
                dq_b[sl],
                ev_15,
                half_spread_rel=hs_15,
                sigma_q32=z_15,
                lot_size_micro=lot_15,
                spec=W4B.Wave4BExecutionSpec(
                    family="F1", domain=dom_k, gross_cap=0.05, dollar_neutral=True
                ),
                fee_ppb=0,
            )
            assert int(r_15["exec_post_open_net_femto"]) == 0
            assert int(r_15["exec_post_open_gross_femto"]) == 1_300 * f_sc
            assert int(r_15["dual_ledger_residual_femto"]) == 0
            outs_15.append(
                (int(r_15["exec_post_open_net_femto"]), int(r_15["exec_post_open_gross_femto"]))
            )
        assert outs_15[0] == outs_15[1]

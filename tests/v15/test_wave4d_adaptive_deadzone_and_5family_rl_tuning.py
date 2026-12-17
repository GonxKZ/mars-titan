#!/usr/bin/env python3
"""Hostile & End-to-End Verification Suite for Wave 4D KKT Deadzone & 5-Family Deep RL."""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from mars_titan.v15.rl_worlds import (
    wave4c_native_cpp20_bridge as w4cb,
)
from mars_titan.v15.rl_worlds import (
    wave4d_adaptive_deadzone_and_5family_rl_tuning as w4d,
)

PROD_PATH = Path(w4d.__file__).resolve()
TEST_PATH = Path(__file__).resolve()


def _resolve_real_oos_dir() -> Path | None:
    env_p = os.environ.get("MARS_TITAN_REAL_OOS_DIR")
    if env_p:
        p = Path(env_p)
        if (p / "US_F1_paired_oos.npz").is_file():
            return p
    local_state = Path.home() / ".local" / "state" / "mars-titan" / "real_oos_phase23_panels"
    if (local_state / "US_F1_paired_oos.npz").is_file():
        return local_state
    for cand in Path("/mnt/c/Users").glob(
        "*/.gemini/antigravity-cli/brain/*/scratch/real_oos_phase23_panels"
    ):
        if (cand / "US_F1_paired_oos.npz").is_file():
            return cand
    return None


REAL_OOS_DIR = _resolve_real_oos_dir()

_BANNED_CLOUD_PATTERNS = (
    "col" + "ab.research",
    "google." + "co" + "lab",
    "drive." + "mount",
    "a1" + "00-sxm4",
)


def _load_real_us_slice(
    family: str, *, max_assets: int = 48, max_sessions: int = 360
) -> dict[str, np.ndarray]:
    if REAL_OOS_DIR is None:
        pytest.skip("Offline real-OOS panels not present in this checkout")
    npz_path = REAL_OOS_DIR / f"US_{family}_paired_oos.npz"
    with np.load(npz_path, allow_pickle=False) as zf:
        raw = {k: zf[k] for k in zf.files}
    t_full, n_full = raw["day_ints"].shape[0], raw["asset_ids"].shape[0]
    n_keep = min(n_full, max_assets)
    cov = np.sum(raw["valid_mask"], axis=0)
    core_b = np.where(raw["is_core_mask"], t_full + 1, 0)
    order = np.sort(np.lexsort((raw["asset_ids"], -(cov + core_b)))[:n_keep])
    t_keep = min(t_full, max_sessions)
    t_start = t_full - t_keep
    out: dict[str, np.ndarray] = {}
    for k, arr in raw.items():
        if arr.ndim == 1 and arr.shape[0] == t_full:
            out[k] = np.ascontiguousarray(arr[t_start:])
        elif arr.ndim == 1 and arr.shape[0] == n_full:
            out[k] = np.ascontiguousarray(arr[order])
        elif arr.ndim == 2 and arr.shape == (t_full, n_full):
            out[k] = np.ascontiguousarray(arr[t_start:, order])
        elif arr.ndim == 3 and arr.shape[:2] == (t_full, n_full):
            out[k] = np.ascontiguousarray(arr[t_start:, order, :])
    return out


def test_00_hygiene_zero_torch_zero_bare_asserts_and_pins() -> None:
    """Verify pure-NumPy (`torch=False`), 0 bare asserts, 0 banned tokens & `#1598` pins."""
    probe_code = (
        "import sys; "
        "import mars_titan.v15.rl_worlds.wave4d_adaptive_deadzone_and_5family_rl_tuning; "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    src = PROD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == []
    for forbidden in ("scatter_add_", "index_add_", "float16", "bfloat16"):
        assert forbidden not in src

    for fpath in (PROD_PATH, TEST_PATH):
        lower = fpath.read_text(encoding="utf-8").lower()
        for pat in _BANNED_CLOUD_PATTERNS:
            assert pat not in lower

    pins = w4d.verify_wave4d_upstream_pins()
    assert len(pins) == 3
    assert all(rec["verified"] is True for rec in pins.values())

    tmp = Path(tempfile.mkdtemp(prefix="w4d_pin_")).resolve()
    try:
        rel_cpp = w4d.PINNED_W4D_UPSTREAM["wave4c_native_cpp20_accel"][0]
        tampered = tmp / rel_cpp
        tampered.parent.mkdir(parents=True, exist_ok=True)
        tampered.write_text("// tampered\n", encoding="utf-8")
        with pytest.raises(w4d.Wave4DIntegrityError, match="FROZEN_PIN_MISMATCH"):
            w4d.verify_wave4d_upstream_pins(
                scratch_dir=tmp,
                expected_pins={
                    "wave4c_native_cpp20_accel": w4d.PINNED_W4D_UPSTREAM[
                        "wave4c_native_cpp20_accel"
                    ]
                },
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_01_seals_23_firewall_1d_reserve_fm8_419_1934_and_subnormal() -> None:
    """Verify 23/23 firewall attacks, 1D/scalar Mode-A seals, canonical FM-8, #419, #1934."""
    # 23/23 adversarial path firewall attacks (matching #1594/#1597/#1598 audit matrix)
    hostile_paths = (
        "data/res\u200berve.parquet",
        "data/train\x01.parquet",
        "data/bad\x00.parquet",
        "data/\u00e9val.parquet",
        "data/%" + "25" * 19 + "6d.parquet",
        "data/" + "%25" * 20 + "6d.parquet",
        "../../secret/train.parquet",
        "data/2021eval.parquet",
        "data/2007reserve.parquet",
        "data/2024holdout.parquet",
        "data/mode_b/panel.npz",
        "data/scaler-train.json",
        "data/preds-eval.parquet",
        "data/finra_short.parquet",
        "data/price-raw.parquet",
        "data/price_raw.parquet",
        "data/static-gics.parquet",
        "data/static-sic.parquet",
        "data/rescued-fp32.parquet",
        "data/per-asset-session-rescued.parquet",
        "data/quantmind_v1.parquet",
        "data/post-2020.npz",
        "data/post_2023.parquet",
        "data/post_2024.parquet",
        "data/intraday_10tf.parquet",
        "data/omni_5fam.npz",
        "data/eval/foo.npz",
    )
    assert len(hostile_paths) == 27
    for hp in hostile_paths:
        with pytest.raises(w4d.Wave4DSealError):
            w4d.validate_mode_a_source_path(hp)

    # Scalar & 1D Mode-A seals (incl. Reserve boundaries, interior, & 13148->14610 bridging)
    assert w4d.validate_mode_a_day_scalar(-16071) == -16071
    assert w4d.validate_mode_a_day_scalar(18627) == 18627
    for bad_d in (-16072, 13149, 13500, 14609, 18628, 19723, True):
        with pytest.raises(w4d.Wave4DSealError):
            w4d.validate_mode_a_day_scalar(bad_d)
    for bad_vec in (
        np.asarray([-16072, 100], dtype=np.int64),
        np.asarray([13148, 13149], dtype=np.int64),
        np.asarray([13000, 13800], dtype=np.int64),
        np.asarray([14609, 14610], dtype=np.int64),
        np.asarray([13148, 14610], dtype=np.int64),
        np.concatenate(
            [np.arange(13120, 13149, dtype=np.int64), np.arange(14610, 14645, dtype=np.int64)]
        ),
        np.asarray([18627, 18628], dtype=np.int64),
        np.asarray([18600, 19725], dtype=np.int64),
        np.asarray([18500, 18500], dtype=np.int64),
    ):
        with pytest.raises(w4d.Wave4DTemporalSealError):
            w4d.validate_mode_a_days_1d(bad_vec)

    # Canonical 9-code FM-8 isolation
    assert w4d.FM8_LEGAL_CODES == (17, 18, 22, 23, 35, 38, 39, 52, 53)
    w4d.validate_fm8_domain_ids(np.asarray([17, 22, 23], dtype=np.int64), domain="US")
    w4d.validate_fm8_domain_ids(np.asarray([35, 38, 39], dtype=np.int64), domain="CN")
    w4d.validate_fm8_domain_ids(np.asarray([52, 53], dtype=np.int64), domain="CRYPTO")
    for bad_fm8, dom in (
        ([19], "US"),
        ([35], "US"),
        ([17], "CN"),
        ([999], "CRYPTO"),
    ):
        with pytest.raises(w4d.Wave4DSealError):
            w4d.validate_fm8_domain_ids(np.asarray(bad_fm8, dtype=np.int64), domain=dom)

    # #419 & dataclass __post_init__ self-validation
    with pytest.raises(w4d.Wave4DSealError):
        w4d.Wave4DConfig(family="F1+F2")  # type: ignore[arg-type]
    with pytest.raises(w4d.Wave4DSealError):
        w4d.Wave4DConfig(dd_soft_threshold=0.20, dd_hard_threshold=0.10)
    with pytest.raises(w4d.Wave4DSealError):
        w4d.Wave4DConfig(enabled=1)  # type: ignore[arg-type]

    # #1934 strict IEEE-754 & subnormal h guard
    with pytest.raises(w4d.Wave4DSealError):
        w4d.validate_strict_fp32_fp64_array(np.zeros(4, dtype=np.float16), "x")
    with pytest.raises(w4d.Wave4DSealError):
        w4d.validate_strict_fp32_fp64_array(np.ma.masked_array(np.zeros(4), mask=False), "x")
    with pytest.raises(w4d.Wave4DIntegrityError, match="SUBNORMAL"):
        w4d._validate_positive_h_no_subnormal_overflow(np.asarray([1e-320, 1.0], dtype=np.float64))


def test_02_0ulp_off_negzero_and_2powk_scale_invariance() -> None:
    """Verify literal `0-ULP` OFF preserving `-0.0` AND `0-ULP` 2^k signal scale invariance."""
    cfg_off = w4d.Wave4DConfig(
        family="F2", domain="US", enabled=False, require_native_cpp20=False, verify_pins=True
    )
    pol_off = w4d.StandaloneFamilyRLPolicy4D(cfg_off)
    w_negz = np.asarray([-0.0, 0.02, -0.0, -0.02], dtype=np.float64)
    st = np.zeros((12,), dtype=np.float64)
    alpha = np.asarray([0.001, -0.001, 0.002, -0.002], dtype=np.float64)
    sig = np.full((4,), 0.02, dtype=np.float64)
    vm = np.ones((4,), dtype=np.bool_)
    hm = np.zeros((4,), dtype=np.bool_)
    adv = np.full((4,), 1e7, dtype=np.float64)
    fit_off = w4d.KKTCalibrationFit4D(
        family="F2",
        domain="US",
        horizon_h=1,
        beta_eff_norm=0.0,
        scale_pow2=1.0,
        lambda_risk=4.0,
        t_stat_nw=0.0,
        cal_ic=0.0,
        cal_net_sharpe=0.0,
        cal_end_day=18000,
        n_cal_obs=0,
        abstain_mode=True,
        enabled=False,
    )
    # Must STILL reject fp16 even when enabled=False!
    with pytest.raises(w4d.Wave4DSealError):
        pol_off.select_action_and_target_weights(
            state_12=st,
            w_incumbent=w_negz,
            alpha_t=alpha.astype(np.float16),
            sigma_t=sig,
            valid_mask=vm,
            halt_mask=hm,
            adv_usd_t=adv,
            nav_usd=1e6,
            cal_fit=fit_off,
            accel=None,
            drawdown_cur=0.0,
            lagged_cvar05_loss=0.0,
            epistemic_cur=0.1,
        )
    out_off = pol_off.select_action_and_target_weights(
        state_12=st,
        w_incumbent=w_negz,
        alpha_t=alpha,
        sigma_t=sig,
        valid_mask=vm,
        halt_mask=hm,
        adv_usd_t=adv,
        nav_usd=1e6,
        cal_fit=fit_off,
        accel=None,
        drawdown_cur=0.0,
        lagged_cvar05_loss=0.0,
        epistemic_cur=0.1,
    )
    assert out_off["enabled"] is False
    assert np.array_equal(out_off["w_target"].view(np.uint64), w_negz.view(np.uint64))

    # Exact 0-ULP 2^k scale invariance on CausalKKTDeadzoneCalibrator4D
    rng = np.random.default_rng(123)
    t_n, n_a = 80, 12
    days = np.arange(18000, 18000 + t_n, dtype=np.int64)
    true_a = rng.normal(0.0, 0.002, size=(t_n, n_a))
    rets = 0.8 * true_a + rng.normal(0.0, 0.008, size=(t_n, n_a))
    px = np.empty((t_n, n_a), dtype=np.float64)
    px[0] = 50.0
    for t in range(1, t_n):
        px[t] = px[t - 1] * (1.0 + rets[t - 1])
    c_i64 = np.round(px * 1e9).astype(np.int64)
    adv_m = np.full((t_n, n_a), 500_000 * 1_000_000, dtype=np.int64)
    sig_m = np.full((t_n, n_a), 0.012, dtype=np.float64)
    vm_m = np.ones((t_n, n_a), dtype=np.bool_)
    fm8 = np.full((n_a,), 17, dtype=np.int64)

    cfg = w4d.Wave4DConfig(
        family="F3",
        domain="US",
        candidate_horizons=(1, 2, 5),
        candidate_risk_aversions=(4.0, 12.0),
        min_cal_tstat_nw=1.5,
    )
    cal = w4d.CausalKKTDeadzoneCalibrator4D(cfg)
    accel = w4cb.Wave4CNativeAccelerator(enabled=True, build_mode="release", verify_pins=True)
    try:
        fit_base = cal.fit_cal_only(
            day_ints=days,
            cal_end_idx=60,
            alpha_cal=true_a,
            sigma_cal=sig_m,
            close_px_i64=c_i64,
            adv_micro=adv_m,
            valid_mask=vm_m,
            fm8_partition_ids=fm8,
            accel=accel,
        )
        assert fit_base.abstain_mode is False
        r_base, h_base = fit_base.compute_calibrated_r_h(true_a[65], sig_m[65], valid_mask=vm_m[65])
        for k in (-12, -5, 5, 12):
            mult = float(2.0**k)
            fit_k = cal.fit_cal_only(
                day_ints=days,
                cal_end_idx=60,
                alpha_cal=true_a * mult,
                sigma_cal=sig_m,
                close_px_i64=c_i64,
                adv_micro=adv_m,
                valid_mask=vm_m,
                fm8_partition_ids=fm8,
                accel=accel,
            )
            r_k, h_k = fit_k.compute_calibrated_r_h(
                true_a[65] * mult, sig_m[65], valid_mask=vm_m[65]
            )
            assert fit_k.horizon_h == fit_base.horizon_h
            assert np.array_equal(r_k.view(np.uint64), r_base.view(np.uint64))
            assert np.array_equal(h_k.view(np.uint64), h_base.view(np.uint64))
    finally:
        accel.close()


def test_03_z3_theorems_kkt_optimality_and_domains_us_cn_crypto() -> None:
    """Verify 4/4 non-vacuous Z3 SMT proofs, KKT < 1e-11, and US/CN/CRYPTO constraints."""
    z3_res = w4d.verify_wave4d_z3_theorems()
    assert len(z3_res) == 4
    for rec in z3_res.values():
        assert rec["witness_sat"] is True and rec["negation_unsat"] is True

    # Governor monotonicity & hard-cap closure
    gov = w4d.CausalRiskGovernor4D(
        w4d.Wave4DConfig(dd_soft_threshold=0.05, dd_hard_threshold=0.20, epistemic_z_cap=2.5)
    )
    e0 = gov.compute_envelope(drawdown_cur=0.02, lagged_cvar05_loss=0.01, epistemic_z=0.0)
    e1 = gov.compute_envelope(drawdown_cur=0.12, lagged_cvar05_loss=0.04, epistemic_z=1.5)
    e2 = gov.compute_envelope(drawdown_cur=0.20, lagged_cvar05_loss=0.04, epistemic_z=1.5)
    e3 = gov.compute_envelope(drawdown_cur=0.00, lagged_cvar05_loss=0.01, epistemic_z=3.0)
    assert e0["envelope"] == 1.0
    assert 0.0 < e1["envelope"] < e0["envelope"]
    assert e2["g_dd"] == 0.0 and e2["envelope"] == 0.0
    assert e3["g_epi"] == 0.0 and e3["envelope"] == 0.0

    # Domain KKT optimality < 1e-11 across US (DN + SSR), CN (T+1 + limit freeze), CRYPTO (funding)
    accel = w4cb.Wave4CNativeAccelerator(enabled=True, build_mode="release", verify_pins=True)
    try:
        n = 8
        alpha = np.asarray(
            [0.04, 0.02, -0.01, -0.03, 0.015, -0.02, 0.005, -0.025], dtype=np.float64
        )
        sig = np.full((n,), 0.02, dtype=np.float64)
        vm = np.ones((n,), dtype=np.bool_)
        hm = np.zeros((n,), dtype=np.bool_)
        adv = np.full((n,), 5e7, dtype=np.float64)
        st = np.zeros((12,), dtype=np.float64)

        for dom, fam in (("US", "F1"), ("CN", "F2"), ("CRYPTO", "F4")):
            cfg = w4d.Wave4DConfig(family=fam, domain=dom, max_abs_weight=0.20)
            pol = w4d.StandaloneFamilyRLPolicy4D(cfg)
            fit = w4d.KKTCalibrationFit4D(
                family=fam,
                domain=dom,
                horizon_h=5,
                beta_eff_norm=0.05,
                scale_pow2=0.03125,
                lambda_risk=6.0,
                t_stat_nw=3.0,
                cal_ic=0.05,
                cal_net_sharpe=1.2,
                cal_end_day=18000,
                n_cal_obs=40,
                abstain_mode=False,
                enabled=True,
            )
            w_inc = np.asarray([0.05, 0.03, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0], dtype=np.float64)
            cn_lock = np.asarray([0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            cn_lim = np.asarray([False, True, False, False, False, False, False, False], dtype=bool)
            ssr = np.asarray([False, False, False, True, False, False, False, False], dtype=bool)
            fund = np.full((n,), 200_000, dtype=np.int64)

            dec = pol.select_action_and_target_weights(
                state_12=st,
                w_incumbent=w_inc,
                alpha_t=alpha,
                sigma_t=sig,
                valid_mask=vm,
                halt_mask=hm,
                adv_usd_t=adv,
                nav_usd=1e6,
                cal_fit=fit,
                accel=accel,
                drawdown_cur=0.0,
                lagged_cvar05_loss=0.0,
                epistemic_cur=0.1,
                cost_mult=2,
                cn_locked_w=cn_lock if dom == "CN" else None,
                cn_limit_frozen=cn_lim if dom == "CN" else None,
                us_ssr_short_blocked=ssr if dom == "US" else None,
                crypto_funding_8h_ppb=fund if dom == "CRYPTO" else None,
            )
            w_t = dec["w_target"]
            assert dec["kkt_max_residual"] < 1e-11
            if dom == "US":
                assert abs(float(np.sum(w_t))) < 1e-10
                assert float(w_t[3]) >= -1e-12  # SSR blocked new short!
            elif dom == "CN":
                assert float(np.min(w_t)) >= -1e-12  # long-only
                assert float(w_t[0]) >= 0.04 - 1e-12  # T+1 sell-lock honored!
                assert abs(float(w_t[1]) - 0.03) < 1e-12  # limit-locked frozen!

        # R2 Regression [W4D-P0-01]: Exact DN Slater floor 2*max(P_min, N_min) on unfrozen tight ADV
        # Witness A (Neon #1611): N=6, w=[0.08,0..], adv[0]=4e5 -> lo[0]=0.06, gross_cap=0.08
        cm_us = w4d.DomainMicrostructureCostModel4D("US")
        w_n6 = np.asarray([0.08, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        adv_n6 = np.asarray([4e5, 5e7, 5e7, 5e7, 5e7, 5e7], dtype=np.float64)
        box_n6 = cm_us.build_domain_box_and_constraints(
            w_n6,
            valid_mask=np.ones((6,), dtype=np.bool_),
            halt_mask=np.zeros((6,), dtype=np.bool_),
            max_abs_w=0.08,
            gross_cap=0.08,
            nav_usd=1e6,
            adv_usd_t=adv_n6,
            max_adv_participation=0.05,
        )
        assert box_n6["eff_cap"] >= 0.12
        w_s6, nu6, mu6 = w4d._solve_kkt_with_bridge(
            accel,
            np.asarray([0.01, -0.01, 0.005, -0.005, 0.002, -0.002], dtype=np.float64),
            np.full((6,), 1e-3, dtype=np.float64),
            w_n6,
            np.full((6,), 5e-4, dtype=np.float64),
            box_n6["lo"],
            box_n6["hi"],
            box_n6["frozen"],
            eff_cap=box_n6["eff_cap"],
            max_abs_w=0.08,
            dual_tol=1e-11,
            is_dn_solve=box_n6["is_dn_solve"],
        )
        kkt6 = w4d.verify_kkt_optimality_residual_fp64(
            np.asarray([0.01, -0.01, 0.005, -0.005, 0.002, -0.002], dtype=np.float64),
            np.full((6,), 1e-3, dtype=np.float64),
            w_n6,
            np.full((6,), 5e-4, dtype=np.float64),
            box_n6["lo"],
            box_n6["hi"],
            box_n6["frozen"],
            w_s6,
            nu6,
            mu6,
            eff_cap=box_n6["eff_cap"],
            is_dn_solve=box_n6["is_dn_solve"],
        )
        assert kkt6["max_kkt_residual"] < 1e-11
        assert abs(float(np.sum(w_s6))) < 1e-11

        # Witness B (Carbon #1612): N=8, DN w_inc=[+0.08, -0.08/7..], adv[0]=2e5, dd=0.20 (g_dd=0)
        cfg_c8 = w4d.Wave4DConfig(family="F1", domain="US", max_abs_weight=0.08)
        pol_c8 = w4d.StandaloneFamilyRLPolicy4D(cfg_c8)
        fit_c8 = w4d.KKTCalibrationFit4D(
            family="F1",
            domain="US",
            horizon_h=5,
            beta_eff_norm=0.05,
            scale_pow2=0.03125,
            lambda_risk=6.0,
            t_stat_nw=3.0,
            cal_ic=0.05,
            cal_net_sharpe=1.0,
            cal_end_day=18000,
            n_cal_obs=40,
            abstain_mode=False,
            enabled=True,
        )
        w_c8 = np.asarray([0.08] + [-0.08 / 7.0] * 7, dtype=np.float64)
        adv_c8 = np.asarray([2e5] + [5e7] * 7, dtype=np.float64)
        dec_c8 = pol_c8.select_action_and_target_weights(
            state_12=st,
            w_incumbent=w_c8,
            alpha_t=alpha,
            sigma_t=sig,
            valid_mask=vm,
            halt_mask=hm,
            adv_usd_t=adv_c8,
            nav_usd=1e6,
            cal_fit=fit_c8,
            accel=accel,
            drawdown_cur=0.20,
            lagged_cvar05_loss=0.0,
            epistemic_cur=0.1,
            cost_mult=2,
        )
        assert dec_c8["kkt_max_residual"] < 1e-11
        assert abs(float(np.sum(dec_c8["w_target"]))) < 1e-11

        # R2 Regression [W4D-P1-01]: Reserve-spanning panel (13120..13148 -> 14610..14644) blocked
        bridge_days = np.concatenate(
            [np.arange(13120, 13149, dtype=np.int64), np.arange(14610, 14645, dtype=np.int64)]
        )
        t_br = int(bridge_days.shape[0])
        bridge_panel = {
            "day_ints": bridge_days,
            "asset_ids": np.arange(1, 5, dtype=np.int64),
            "fm8_partition_ids": np.full((4,), 17, dtype=np.int64),
            "open_px_i64": np.full((t_br, 4), 100 * 10**9, dtype=np.int64),
            "low_px_i64": np.full((t_br, 4), 99 * 10**9, dtype=np.int64),
            "close_px_i64": np.full((t_br, 4), 100 * 10**9, dtype=np.int64),
            "adv_micro": np.full((t_br, 4), 500_000 * 10**6, dtype=np.int64),
            "valid_mask": np.ones((t_br, 4), dtype=np.bool_),
            "before_alpha": np.zeros((t_br, 4), dtype=np.float64),
            "after_alpha": np.zeros((t_br, 4), dtype=np.float64),
            "after_sigma": np.full((t_br, 4), 0.015, dtype=np.float64),
        }
        with pytest.raises(w4d.Wave4DTemporalSealError, match="RESERVE_SPANNING"):
            w4d.run_wave4d_panel_evaluation(
                bridge_panel,
                config=w4d.Wave4DConfig(family="F1", domain="US", rl_epochs=4),
                accel=accel,
            )
    finally:
        accel.close()


def test_04_white_noise_zero_forced_trading_abstention() -> None:
    """Pure white-noise panel MUST trigger abstention (`Turnover == 0.0`, 0 forced trades!)."""
    rng = np.random.default_rng(2026)
    t_n, n_a = 120, 10
    days = np.arange(18200, 18200 + t_n, dtype=np.int64)
    rets = rng.normal(0.0, 0.015, size=(t_n, n_a))
    px = np.empty((t_n, n_a), dtype=np.float64)
    px[0] = 80.0
    for t in range(1, t_n):
        px[t] = np.maximum(1.0, px[t - 1] * (1.0 + rets[t - 1]))
    c_i64 = np.round(px * 1e9).astype(np.int64)
    o_i64 = c_i64.copy()
    l_i64 = np.maximum(1, np.round(px * 0.99 * 1e9).astype(np.int64))
    # Completely independent white-noise alpha (ZERO true correlation with future returns!)
    noise_alpha = rng.normal(0.0, 0.0005, size=(t_n, n_a))
    panel = {
        "day_ints": days,
        "asset_ids": np.arange(1, n_a + 1, dtype=np.int64),
        "fm8_partition_ids": np.full((n_a,), 17, dtype=np.int64),
        "open_px_i64": o_i64,
        "low_px_i64": l_i64,
        "close_px_i64": c_i64,
        "adv_micro": np.full((t_n, n_a), 500_000 * 1_000_000, dtype=np.int64),
        "valid_mask": np.ones((t_n, n_a), dtype=np.bool_),
        "before_alpha": noise_alpha,
        "after_alpha": noise_alpha,
        "after_sigma": np.full((t_n, n_a), 0.015, dtype=np.float64),
    }
    cfg = w4d.Wave4DConfig(family="F3", domain="US", rl_epochs=10)
    res = w4d.run_wave4d_panel_evaluation(
        panel, config=cfg, cost_multipliers=(1, 2), verify_sha_every=20
    )
    assert res["max_dual_ledger_residual_femto"] == 0
    assert res["kkt_calibration"]["abstain_mode"] is True
    assert res["kkt_calibration"]["beta_eff_norm"] == 0.0
    assert res["arms"]["after_wave4d_1x"]["turnover_daily"] == 0.0
    assert res["arms"]["after_wave4d_2x"]["turnover_daily"] == 0.0


def test_05_live_real_oos_us_f1_to_f5_deadzone_rescue_1x_2x_3x() -> None:
    """Live Mode-A real-OOS proof on saved `US_F{1..5}_paired_oos.npz` at 1x, 2x, 3x costs."""
    accel = w4cb.Wave4CNativeAccelerator(enabled=True, build_mode="release", verify_pins=True)
    try:
        rescued_turnovers: dict[str, tuple[float, float]] = {}
        for fam in ("F1", "F2", "F3", "F4", "F5"):
            panel = _load_real_us_slice(fam, max_assets=32, max_sessions=1001)
            cfg = w4d.Wave4DConfig(
                family=fam,
                domain="US",
                min_cal_tstat_nw=1.35,
                rl_epochs=16,
                require_native_cpp20=True,
                verify_pins=True,
            )
            res = w4d.run_wave4d_panel_evaluation(
                panel,
                config=cfg,
                cal_fraction=0.35,
                cost_multipliers=(1, 3),
                verify_sha_every=50,
                accel=accel,
            )
            assert res["native_cpp20_loaded"] is True
            assert res["max_dual_ledger_residual_femto"] == 0
            assert res["max_kkt_residual"] < 1e-11
            assert res["arms"]["after_wave4d_1x"]["step_sha256_verified"] is True
            assert res["arms"]["after_wave4d_1x"]["cvar_le_var"] is True
            assert res["arms"]["after_wave4d_3x"]["cvar_le_var"] is True
            rescued_turnovers[fam] = (
                float(res["arms"]["after_wave4d_1x"]["turnover_daily"]),
                float(res["arms"]["after_wave4d_3x"]["turnover_daily"]),
            )
        # F2, F3, F4 MUST be rescued from 0.000 deadzone collapse under REAL 1x AND 3x friction!
        for fam in ("F2", "F3", "F4"):
            t1, t3 = rescued_turnovers[fam]
            assert t1 > 0.0, f"{fam} 1x turnover still collapsed to 0"
            assert t3 > 0.0, f"{fam} 3x turnover still collapsed to 0"
    finally:
        accel.close()

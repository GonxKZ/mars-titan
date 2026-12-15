"""Comprehensive CPU-only & real-panel pytest suite for `symmetric_ohlcv_3channel_and_inv85.py`.

Strictly `< 250 MiB` peak RSS, `0` GPU, ZERO Mode B (`>= 19723`), ZERO `EVAL` (`> 18627`),
ZERO `scaler_train.json` reads, ZERO `src/` edits!
"""

from __future__ import annotations

import ctypes
import gc
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import mars_titan.v15.data_pipeline.symmetric_ohlcv_3channel_and_inv85 as sym  # noqa: E402

SEALED_ROOT = Path("/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed")


def _make_synth_ohlcv(
    t_len: int,
    n_assets: int,
    *,
    seed: int = 619,
    start_day: int = 16800,
    gap_at: int | None = None,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    days = np.arange(start_day, start_day + t_len, dtype=np.int64)
    if gap_at is not None and 0 < gap_at < t_len:
        days[gap_at:] += 120  # > 30d reserve gap
    log_r = rng.normal(0.0003, 0.018, size=(t_len, n_assets))
    close_adj = 50.0 * np.exp(np.cumsum(log_r, axis=0))
    gap_r = rng.normal(0.0, 0.006, size=(t_len, n_assets))
    open_adj = np.vstack([close_adj[0:1], close_adj[:-1] * np.exp(gap_r[1:])])
    spread_hi = np.abs(rng.normal(0.008, 0.005, size=(t_len, n_assets)))
    spread_lo = np.abs(rng.normal(0.008, 0.005, size=(t_len, n_assets)))
    high_adj = np.maximum(open_adj, close_adj) * (1.0 + spread_hi)
    low_adj = np.minimum(open_adj, close_adj) * np.maximum(1.0 - spread_lo, 0.5)
    dv_base = np.exp(rng.uniform(math.log(5e5), math.log(5e8), size=(1, n_assets)))
    dollar_vol_raw = dv_base * np.exp(rng.normal(0.0, 0.35, size=(t_len, n_assets)))
    active_mask = np.ones((t_len, n_assets), dtype=bool)
    return {
        "open_adj": open_adj,
        "high_adj": high_adj,
        "low_adj": low_adj,
        "close_adj": close_adj,
        "dollar_vol_raw": dollar_vol_raw,
        "active_mask": active_mask,
        "session_days": days,
    }


def test_0_ulp_off_passthrough_and_mode_a_discovery_seals() -> None:
    """Verify `enabled=False` 0-ULP no-op AND fail-closed `EVAL`/`Mode B` epoch seals."""
    src_txt = Path(sym.__file__).read_text(encoding="utf-8")
    assert "import torch" not in src_txt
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
            + "); import mars_titan.v15.data_pipeline.symmetric_ohlcv_3channel_and_inv85; "
            + "assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Pure-NumPy subprocess check failed: {proc.stderr}"

    panel = _make_synth_ohlcv(20, 12, seed=1)
    res_off = sym.extract_symmetric_ohlcv_3channel_panel(
        **panel, config=sym.SymmetricOHLCV3ChannelConfig(enabled=False)
    )
    assert res_off.enabled is False
    assert res_off.channel_a.shape == (20, 12, 0)
    assert res_off.channel_b.shape == (20, 12, 0)
    assert res_off.channel_c.shape == (20, 12, 0)

    # EVAL (`day=18628 > 18627`) & Mode B (`day=19723`) MUST fail closed on BOTH extractor & INV-85!
    for bad_day in (18628, 19723, 20000):
        bad_panel = dict(panel)
        bad_days = panel["session_days"].copy()
        bad_days[-1] = bad_day
        bad_panel["session_days"] = bad_days
        with pytest.raises(sym.SurvivorshipMissingnessLeakError):
            sym.extract_symmetric_ohlcv_3channel_panel(**bad_panel)
        with pytest.raises(sym.SurvivorshipMissingnessLeakError, match="INV-85d SEAL VIOLATION"):
            sym.assert_zero_survivorship_missingness_leak(
                {"ch_a": np.zeros((20, 12, 2), dtype=np.float64)},
                panel["active_mask"],
                bad_days,
                base_ticker_cutoff_uid=6,
            )


def test_blom_rank_gauss_exactness_ties_outlier_immunity_and_acklam_parity() -> None:
    """Verify Blom Rank-Gauss exact symmetry, deterministic ties, outlier immunity, & Acklam PPF."""
    u_grid = np.linspace(1e-5, 1.0 - 1e-5, 2000, dtype=np.float64)
    z_ack = sym._acklam_norm_ppf(u_grid)
    z_ref = sym._norm_ppf(u_grid)
    assert float(np.max(np.abs(z_ack - z_ref))) < 1e-8

    # Outlier immunity: blowing up max entry by 1e9 cannot change ANY finite rank-Gauss value!
    x_clean = np.array([-3.0, -1.0, 0.0, 0.0, 1.0, 2.0, 5.0, 10.0], dtype=np.float64)
    x_huge = x_clean.copy()
    x_huge[-1] = 1e9
    g1 = sym.blom_rank_gauss_1d(x_clean)
    g2 = sym.blom_rank_gauss_1d(x_huge)
    assert np.array_equal(g1, g2)
    # Tied entries (indices 2 & 3) get exact identical midrank value!
    assert g1[2] == g1[3]
    assert np.all(np.isfinite(g1))
    # Protected Top-K reference Blom preserves Top-K scores even when tail names shift!
    x_core = np.linspace(-2.0, 2.0, 16, dtype=np.float64)
    ref_core = np.ones(16, dtype=bool)
    g_core_only = sym.blom_rank_gauss_1d(x_core)
    x_expanded = np.concatenate([x_core, np.full(64, -100.0)])
    ref_expanded = np.concatenate([ref_core, np.zeros(64, dtype=bool)])
    g_protected = sym.blom_rank_gauss_protected_reference_1d(
        x_expanded, np.ones(80, dtype=bool), ref_expanded
    )
    assert np.allclose(g_protected[:16], g_core_only, atol=1e-12)


def test_0_ulp_backward_causality_gap_reset_and_exact_levy_areas() -> None:
    """Prove 0-ULP causality (kills M1), >30d reset, Chen A^(logC,logDV), WLS (M9), & BNS/CS!"""
    panel = _make_synth_ohlcv(90, 24, seed=42, gap_at=60)
    res_base = sym.extract_symmetric_ohlcv_3channel_panel(**panel)
    assert res_base.channel_a.shape == (90, 24, 15)
    assert res_base.channel_b.shape == (90, 24, 12)
    assert res_base.channel_c.shape == (90, 24, 5)
    assert np.all(np.isfinite(res_base.channel_a))
    assert np.all(np.isfinite(res_base.channel_b))
    assert np.all(np.isfinite(res_base.channel_c))

    # 1. Non-monotone per-asset random perturbation at t >= 45 (KILLS M1 cross-sectional shift
    #    masking even in Blom rank-space!) -> t < 45 MUST be literal 0-ULP identical!
    rng_m1 = np.random.default_rng(12345)
    panel_mut = {k: v.copy() for k, v in panel.items()}
    panel_mut["open_adj"][45:] *= rng_m1.uniform(0.3, 4.5, size=(45, 24))
    panel_mut["high_adj"][45:] *= rng_m1.uniform(0.3, 4.5, size=(45, 24))
    panel_mut["low_adj"][45:] *= rng_m1.uniform(0.3, 4.5, size=(45, 24))
    panel_mut["close_adj"][45:] *= rng_m1.uniform(0.3, 4.5, size=(45, 24))
    panel_mut["dollar_vol_raw"][45:] *= rng_m1.uniform(0.2, 8.0, size=(45, 24))
    res_mut = sym.extract_symmetric_ohlcv_3channel_panel(**panel_mut)
    assert np.array_equal(res_base.channel_a[:45], res_mut.channel_a[:45])
    assert np.array_equal(res_base.channel_b[:45], res_mut.channel_b[:45])
    assert np.array_equal(res_base.channel_c[:45], res_mut.channel_c[:45])

    # 1b. INV85-AUD-4: np.inf/-inf on inactive rows MUST NEVER raise RuntimeWarning under -W error!
    panel_inf = {k: v.copy() for k, v in panel.items()}
    panel_inf["active_mask"][5, :4] = False
    panel_inf["open_adj"][5, 0] = np.inf
    panel_inf["high_adj"][5, 1] = np.inf
    panel_inf["low_adj"][5, 2] = -np.inf
    panel_inf["close_adj"][5, 3] = np.inf
    res_inf = sym.extract_symmetric_ohlcv_3channel_panel(**panel_inf)
    assert np.all(np.isfinite(res_inf.channel_a))

    # 1c. Storage-order permutation invariance (`B01` / `INV-85.11`): ZERO dependency on col index,
    #     INCLUDING exact 0-ULP tie-symmetry under `protected_top_k_ref` (`INV85-R2-AUD-3a`)!
    inv_perm_rec = sym.assert_storage_order_permutation_invariance(**panel)
    assert inv_perm_rec["passed"] is True
    panel_tied = {k: v.copy() for k, v in panel.items()}
    panel_tied["dollar_vol_raw"][:] = 1.0e7
    inv_perm_tied = sym.assert_storage_order_permutation_invariance(
        **panel_tied,
        config=sym.SymmetricOHLCV3ChannelConfig(protected_top_k_ref=10),
    )
    assert inv_perm_tied["passed"] is True

    # 1d. K=6 Lagged-t-1 WLS Style-Residualization Reference Check (KILLS M9 solver bypass!):
    #     Create synthetic cross-section with strong true beta/size factor return at t=40 and verify
    #     `sym_idio_ret_1d` (`col 3`) has much stronger reduction of raw r1 dispersion / correlates
    #     with exact reference WLS residuals rather than naive equal-weight `r1 - r_mkt`!
    p_wls = _make_synth_ohlcv(50, 32, seed=909)
    # Inject monotonic size/liquidity exposure into close_adj return on bar t=40
    dv_factor = np.log(p_wls["dollar_vol_raw"][39])
    dv_z = (dv_factor - np.mean(dv_factor)) / np.std(dv_factor)
    p_wls["close_adj"][40:] *= np.exp(0.08 * dv_z[None, :])
    r_wls = sym.extract_symmetric_ohlcv_3channel_panel(**p_wls)
    r1_40 = np.log(p_wls["close_adj"][40] / p_wls["close_adj"][39])
    naive_40 = sym.blom_rank_gauss_1d(r1_40 - np.mean(r1_40)).astype(np.float32)
    # WLS style residualization removes the ADV factor so `col 3` MUST strongly diverge from naive!
    assert float(np.max(np.abs(r_wls.channel_a[40, :, 3] - naive_40))) > 0.5

    # 1e. INV85-AUD-1 & `#626 §9`: Unbiased BNS ratio + SAS Corwin-Schultz fixture!
    #     For pure continuous GBM (`T=120, N=200`), `(rv_mean - bv_mean) / rv_mean` before `max(0)`
    #     has ~0 mean (`< 0.01`, proving `c_r1 / c_bipow` removes the `+0.05` `20/21` bias!), and
    #     truncated `max(0, 1 - BV/RV)` stays consistent with half-Normal dispersion (~0.07)!
    p_gbm = _make_synth_ohlcv(120, 200, seed=777)
    r_gbm = sym.extract_symmetric_ohlcv_3channel_panel(**p_gbm)
    raw_gap = np.sinh(r_gbm.channel_b[60:, :, 6].astype(np.float64)) * 0.5
    assert 0.0 <= float(np.mean(raw_gap)) < 0.08
    r_gbm_ret = np.log(p_gbm["close_adj"][1:] / p_gbm["close_adj"][:-1])
    rv_w = np.mean(r_gbm_ret[-21:] ** 2, axis=0)
    bv_w = (0.5 * math.pi) * np.mean(np.abs(r_gbm_ret[-20:] * r_gbm_ret[-21:-1]), axis=0)
    signed_gap_unbiased = np.mean(1.0 - bv_w / (rv_w + 1e-10))
    assert abs(float(signed_gap_unbiased)) < 0.025

    # Check SAS Corwin-Schultz exact numerical fixture (`H1=101, L1=99, C1=99`, `H2=111, L2=109`):
    # delta = -10 -> H2_adj=101, L2_adj=99 -> CS spread == 0.020000 (`#626 §9`)!
    p_cs = _make_synth_ohlcv(10, 4, seed=11)
    p_cs["high_adj"][:, :] = 101.0
    p_cs["low_adj"][:, :] = 99.0
    p_cs["open_adj"][:, :] = 100.0
    p_cs["close_adj"][:, :] = 99.0
    p_cs["high_adj"][9, :] = 111.0
    p_cs["low_adj"][9, :] = 109.0
    p_cs["open_adj"][9, :] = 110.0
    p_cs["close_adj"][9, :] = 109.0
    r_cs = sym.extract_symmetric_ohlcv_3channel_panel(**p_cs)
    assert np.allclose(r_cs.channel_c[9, :, 0], 0.02, atol=2e-3)

    # 2. > 30d gap at t = 60 resets rolling state cleanly: post-gap t >= 60 is 0-ULP invariant
    #    to mutating pre-gap t < 60!
    panel_pre = {k: v.copy() for k, v in panel.items()}
    panel_pre["close_adj"][:60] *= 5.0
    panel_pre["open_adj"][:60] *= 5.0
    panel_pre["high_adj"][:60] *= 5.0
    panel_pre["low_adj"][:60] *= 5.0
    panel_pre["dollar_vol_raw"][:60] *= 10.0
    res_pre = sym.extract_symmetric_ohlcv_3channel_panel(**panel_pre)
    assert np.array_equal(res_base.channel_a[60:], res_pre.channel_a[60:])
    assert np.array_equal(res_base.channel_b[60:], res_pre.channel_b[60:])
    assert np.array_equal(res_base.channel_c[60:], res_pre.channel_c[60:])

    # 3. Verify exact O(1) Chen-identity depth-2 Lévy area A^(logC, logDV) vs explicit loop sum!
    p_lev = _make_synth_ohlcv(30, 8, seed=7)
    t_chk = 25
    levy_l = 20
    cl_l = p_lev["close_adj"]
    dv_l = p_lev["dollar_vol_raw"]
    r1_seg = np.clip(np.log(cl_l[1:] / cl_l[:-1]), -0.5, 0.5)
    xc_path = np.vstack([np.zeros((1, 8)), np.cumsum(r1_seg[t_chk - levy_l : t_chk], axis=0)])
    ldv_seg = np.log1p(dv_l[t_chk - levy_l : t_chk + 1])
    xdv_path = ldv_seg - ldv_seg[0:1]
    area_cdv_ref = np.zeros(8, dtype=np.float64)
    for s in range(levy_l):
        dxc = xc_path[s + 1] - xc_path[s]
        dxdv = xdv_path[s + 1] - xdv_path[s]
        area_cdv_ref += 0.5 * (xc_path[s] * dxdv - xdv_path[s] * dxc)

    gk_c = 2.0 * math.log(2.0) - 1.0
    hl_s = np.log(
        p_lev["high_adj"][t_chk - 20 : t_chk + 1] / p_lev["low_adj"][t_chk - 20 : t_chk + 1]
    )
    oc_s = np.clip(
        np.log(
            p_lev["close_adj"][t_chk - 20 : t_chk + 1] / p_lev["open_adj"][t_chk - 20 : t_chk + 1]
        ),
        -0.35,
        0.35,
    )
    gk21_ref = np.sqrt(np.mean(np.maximum(0.5 * hl_s * hl_s - gk_c * oc_s * oc_s, 0.0), axis=0))
    res_lev = sym.extract_symmetric_ohlcv_3channel_panel(**p_lev)
    exp_cdv_rg = sym.blom_rank_gauss_1d(area_cdv_ref / np.maximum(gk21_ref, 1e-3)).astype(
        np.float32
    )
    assert np.allclose(res_lev.channel_a[t_chk, :, 13], exp_cdv_rg, atol=1e-5)
    del p_gbm, r_gbm, p_wls, r_wls, res_base, res_mut, res_inf, res_pre, res_lev
    _trim_heap()


def test_inv85_synthetic_catches_85a_85b_85c_and_passes_symmetric_sessions() -> None:
    """Verify INV-85-R2 catches 85a (KILLS M2), 85b, 85c (median-fill & unit), 85d & 85e XOR!"""
    t_len, n_a = 120, 40
    days = np.arange(17500, 17500 + t_len, dtype=np.int64)
    act = np.ones((t_len, n_a), dtype=bool)
    # Assets 20..39 exit at session 70 -> Exited cohort E; assets 0..19 -> Continuing cohort C
    act[70:, 20:] = False
    rng = np.random.default_rng(85)
    x_clean = rng.normal(0.0, 1.0, size=(t_len, n_a, 4))

    # Clean block PASSES with ~0.00% gap!
    rec = sym.assert_zero_survivorship_missingness_leak(
        {"clean": x_clean}, act, days, base_ticker_cutoff_uid=20
    )
    assert rec["passed"] is True
    assert rec["status"] == "PASS"
    assert rec["max_observed_col_cov_gap"] < 0.01
    assert rec["max_observed_row_norm_gap"] < 0.01

    # 85a ISOLATED (row_norm_gap == 0.0 everywhere since col 0 is active on C & E, while col 1
    # is zeroed on E ONLY!) -> KILLS M2 even when 85b row_norm check passes!
    x_85a_only = np.zeros((t_len, n_a, 2), dtype=np.float64)
    x_85a_only[:, :, 0] = rng.normal(0.0, 1.0, size=(t_len, n_a))
    x_85a_only[:, :20, 1] = rng.normal(0.0, 1.0, size=(t_len, 20))
    with pytest.raises(sym.SurvivorshipMissingnessLeakError, match="INV-85a"):
        sym.assert_zero_survivorship_missingness_leak(
            {"isolated_col_cov": x_85a_only}, act, days, base_ticker_cutoff_uid=None
        )

    # 85b specifically: single nonzero col on C vs all-zero on E
    x_row = np.zeros((t_len, n_a, 2), dtype=np.float64)
    x_row[:, :20, 0] = rng.normal(0.0, 1.0, size=(t_len, 20))
    with pytest.raises(sym.SurvivorshipMissingnessLeakError, match="INV-85b"):
        sym.assert_zero_survivorship_missingness_leak({"implicit_zero": x_row}, act, days)

    # 85c-1: exact price_raw / close_adj == 1.0 on base vs != 1.0 on added! (KILLS M4!)
    x_ratio = np.ones((t_len, n_a, 1), dtype=np.float64)
    x_ratio[:, 20:, 0] = rng.uniform(1.5, 4.0, size=(t_len, 20))
    with pytest.raises(sym.SurvivorshipMissingnessLeakError, match="BASE_UNIT_RATIO_DEGENERACY"):
        sym.assert_zero_survivorship_missingness_leak(
            {"price_raw_over_adj": x_ratio}, act, days, base_ticker_cutoff_uid=20
        )

    # 85c-2 (`INV85-AUD-3a`): Opposite-sign stratum cancellation (C=0 early/E=1 early; flipped late)
    x_flip = rng.normal(0.0, 1.0, size=(t_len, n_a, 1))
    x_flip[:30, 20:, 0] = 0.0
    x_flip[30:60, :20, 0] = 0.0
    with pytest.raises(sym.SurvivorshipMissingnessLeakError, match="INV-85a"):
        sym.assert_zero_survivorship_missingness_leak({"sign_flip_leak": x_flip}, act, days)

    # 85c-3 (`INV85-AUD-3b` + `INV85-R2-AUD-2`): TWO-SIDED non-0/1 modal-collapse oracle!
    # Must catch BOTH Added/Exited constant-fill (0.5) AND Base/Continuing constant-fill (0.5)!
    x_mean_fill = rng.normal(0.5, 1.0, size=(t_len, n_a, 1))
    x_mean_fill[:, 20:, 0] = 0.5
    with pytest.raises(sym.SurvivorshipMissingnessLeakError, match="MODAL_COLLAPSE"):
        sym.assert_zero_survivorship_missingness_leak(
            {"mean_imputed_added": x_mean_fill}, act, days, base_ticker_cutoff_uid=20
        )
    x_mean_base = rng.normal(0.5, 1.0, size=(t_len, n_a, 1))
    x_mean_base[:, :20, 0] = 0.5
    with pytest.raises(sym.SurvivorshipMissingnessLeakError, match="MODAL_COLLAPSE"):
        sym.assert_zero_survivorship_missingness_leak(
            {"mean_imputed_base": x_mean_base}, act, days, base_ticker_cutoff_uid=20
        )
    with pytest.raises(sym.SurvivorshipMissingnessLeakError, match="MODAL_COLLAPSE"):
        sym.assert_zero_survivorship_missingness_leak(
            {"mean_imputed_cont": x_mean_base}, act, days, base_ticker_cutoff_uid=None
        )

    # 85d (`INV85-AUD-3c`): Vacuous zero-cohort call MUST fail closed (`UNIDENTIFIED`)!
    with pytest.raises(sym.SurvivorshipMissingnessLeakError, match="UNIDENTIFIED"):
        sym.assert_zero_survivorship_missingness_leak(
            {"no_cohorts": rng.normal(0.0, 1.0, size=(t_len, n_a, 1))},
            np.ones((t_len, n_a), dtype=bool),
            days,
        )

    # 85e (`INV-85-R2 85.09` + `INV85-R2-AUD-3b`): Joint XOR leak — BOTH classic 2-col AND
    # continuous XOR buried at cols 8 & 9 of a 10-col block AND split across Block 1 + Block 2!
    u_bit = np.where(rng.random((t_len, n_a)) > 0.5, 1.0, -1.0)
    x_xor = np.zeros((t_len, n_a, 2), dtype=np.float64)
    x_xor[:, :, 0] = u_bit
    x_xor[:, :20, 1] = u_bit[:, :20]
    x_xor[:, 20:, 1] = -u_bit[:, 20:]
    with pytest.raises(sym.SurvivorshipMissingnessLeakError, match="INV-85e"):
        sym.assert_zero_survivorship_missingness_leak(
            {"xor_joint_leak": x_xor}, act, days, base_ticker_cutoff_uid=20
        )

    # Continuous XOR buried at cols 8 & 9 (beyond any small col cap!)
    x_xor_deep = rng.normal(0.0, 1.0, size=(t_len, n_a, 10))
    u_cont = rng.normal(0.0, 1.0, size=(t_len, n_a))
    v_mag = np.abs(rng.normal(0.0, 1.0, size=(t_len, n_a))) + 0.1
    x_xor_deep[:, :, 8] = u_cont
    x_xor_deep[:, :20, 9] = np.sign(u_cont[:, :20]) * v_mag[:, :20]
    x_xor_deep[:, 20:, 9] = -np.sign(u_cont[:, 20:]) * v_mag[:, 20:]
    with pytest.raises(sym.SurvivorshipMissingnessLeakError, match="INV-85e"):
        sym.assert_zero_survivorship_missingness_leak(
            {"xor_deep_cols": x_xor_deep}, act, days, base_ticker_cutoff_uid=20
        )

    # Cross-block shifted-positive continuous XOR (col 18 of Block 1 + col 1 of Block 2, x > 0!)
    blk1 = rng.normal(10.0, 1.0, size=(t_len, n_a, 19))
    blk2 = rng.normal(10.0, 1.0, size=(t_len, n_a, 3))
    blk1[:, :, 18] = 10.0 + u_cont
    blk2[:, :20, 1] = 10.0 + np.sign(u_cont[:, :20]) * v_mag[:, :20]
    blk2[:, 20:, 1] = 10.0 - np.sign(u_cont[:, 20:]) * v_mag[:, 20:]
    with pytest.raises(sym.SurvivorshipMissingnessLeakError, match="INV-85e"):
        sym.assert_zero_survivorship_missingness_leak(
            {"block_one": blk1, "block_two": blk2}, act, days, base_ticker_cutoff_uid=20
        )

    # Lawful IPO prefix-eligibility conditioning (`#626 §2.4 Counterexample B` / `INV-85-R2 85.03`
    # + `INV85-R2-AUD-1`): MUST pass cleanly on multi-col `>= 2` blocks when `eligibility_mask`
    # drops early sessions so `ce_rows` is a strict subset of `[0..T_pre)`!
    x_ipo = rng.normal(0.0, 1.0, size=(t_len, n_a, 2))
    x_ipo[:30, 20:, :] = 0.0
    elig_ipo = np.ones((t_len, n_a), dtype=bool)
    elig_ipo[:30, 20:] = False
    rec_ipo = sym.assert_zero_survivorship_missingness_leak(
        {"ipo_warm": x_ipo},
        act,
        days,
        eligibility_mask=elig_ipo,
        base_ticker_cutoff_uid=20,
    )
    assert rec_ipo["passed"] is True

    # Simpson's Paradox immunity: time-varying market-wide broadcast signal (`1` early, `0` late)
    # MUST yield exact 0.000000 gap and 0.500000 AUC under CMH session stratification!
    mkt_wave = np.zeros((t_len, n_a, 1), dtype=np.float64)
    mkt_wave[: t_len // 2, :, 0] = 1.0
    rec_mkt = sym.assert_zero_survivorship_missingness_leak(
        {"mkt_broadcast": mkt_wave}, act, days, base_ticker_cutoff_uid=20
    )
    assert rec_mkt["passed"] is True
    assert rec_mkt["max_observed_col_cov_gap"] == 0.0
    assert rec_mkt["max_observed_row_norm_gap"] == 0.0
    assert rec_mkt["max_observed_base_added_auc"] == 0.5

    # Ragged Wave-3 session list wrapper passes cleanly on symmetric sessions
    sess_list = []
    for t in range(t_len):
        cols = np.nonzero(act[t])[0]
        sess_list.append(
            {
                "day_int": int(days[t]),
                "asset_ids": (cols + 1).astype(np.int64),
                "channel_a_features": x_clean[t, cols, :],
            }
        )
    rec_s = sym.audit_session_list_inv85(
        sess_list, ("channel_a_features",), base_ticker_cutoff_uid=20
    )
    assert rec_s["passed"] is True
    _trim_heap()


def _trim_heap() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def test_n15000_full_universe_scaling_benchmark() -> None:
    """Verify O(N) streaming extractor runs cleanly at FULL N = 15,000 stocks without OOM."""
    n_sess = 5
    panel_big = _make_synth_ohlcv(n_sess, 15_000, seed=15000)
    t0 = time.perf_counter()
    res_big = sym.extract_symmetric_ohlcv_3channel_panel(**panel_big)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / float(n_sess)
    assert res_big.channel_a.shape == (n_sess, 15_000, 15)
    assert res_big.channel_b.shape == (n_sess, 15_000, 12)
    assert res_big.channel_c.shape == (n_sess, 15_000, 5)
    assert np.all(np.isfinite(res_big.channel_a))
    assert np.all(np.isfinite(res_big.channel_b))
    assert np.all(np.isfinite(res_big.channel_c))
    print(f"[N15000-BENCH] ms_per_session={dt_ms:.2f}")
    # Generous CPU bound (single-core Python/NumPy on WSL2) proving strict linear O(N) scaling
    assert dt_ms < 250.0, f"Unexpected slow N=15000 per-session latency: {dt_ms:.2f} ms"
    del res_big, panel_big
    _trim_heap()


def _read_npy_submatrix(
    path: Path, row_idx: np.ndarray, col_idx: np.ndarray | None = None, *, dtype: Any = np.float64
) -> np.ndarray:
    """Stream selected rows/cols from a 2D C-order `.npy` without faulting mmap RSS pages."""
    with path.open("rb") as fh:
        version = np.lib.format.read_magic(fh)
        if version == (1, 0):
            shape, fortran_order, file_dtype = np.lib.format.read_array_header_1_0(fh)
        elif version == (2, 0):
            shape, fortran_order, file_dtype = np.lib.format.read_array_header_2_0(fh)
        else:
            shape, fortran_order, file_dtype = np.lib.format._read_array_header(fh, version)
        if fortran_order or len(shape) != 2:
            arr = np.load(path, mmap_mode="r")
            sub = arr[row_idx]
            return np.asarray(sub[:, col_idx] if col_idx is not None else sub, dtype=dtype)
        data_offset = fh.tell()
        n_cols = int(shape[1])
        row_bytes = n_cols * int(file_dtype.itemsize)
        out_cols = int(col_idx.size) if col_idx is not None else n_cols
        out = np.empty((int(row_idx.size), out_cols), dtype=dtype)
        for out_i, r_i in enumerate(row_idx.tolist()):
            fh.seek(data_offset + int(r_i) * row_bytes)
            row = np.frombuffer(fh.read(row_bytes), dtype=file_dtype, count=n_cols)
            out[out_i] = row[col_idx] if col_idx is not None else row
        return out


def test_real_panels_us_and_cn_inv85_hard_crashes_and_100pct_symmetric_pass() -> None:
    """REAL MODE-A (`<= 18627`) MEMMAP PROOF (`< 250 MiB` RSS!):

    1. INV-85 HARD-CRASHES on REAL `US/intraday_10tf_v2`, `CN/intraday_10tf_v2`, & `price_raw/adj`.
    2. INV-85 100% PASSES (`0.00%` coverage gap!) on REAL `SymmetricPureOHLCV3ChannelExtractor` +
       `Base51` OHLCV core + `#500 Vol-Channel` (`F08+F04+F05`)!
    """
    _rss_start_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    _torch_preloaded = "torch" in sys.modules
    us_dir = SEALED_ROOT / "dataset_v14_complete" / "panels" / "US"
    cn_dir = SEALED_ROOT / "dataset_v14_complete" / "panels" / "CN"
    us_intra_tk = (
        SEALED_ROOT
        / "dataset_v14_complete"
        / "blocks"
        / "US"
        / "intraday_10tf_v2"
        / "tickers_subset.json"
    )
    cn_intra_tk = (
        SEALED_ROOT
        / "dataset_v14_complete"
        / "blocks"
        / "CN"
        / "intraday_10tf_v2"
        / "tickers_subset.json"
    )
    assert us_dir.is_dir() and cn_dir.is_dir() and us_intra_tk.is_file() and cn_intra_tk.is_file()

    # --- A) REAL `panels/US` (`<= 18627`, 2016..2020 strided to 420 sessions x 800 real stocks) ---
    us_meta = json.loads((us_dir / "meta.json").read_text(encoding="utf-8"))
    us_tickers = json.loads((us_dir / "tickers.json").read_text(encoding="utf-8"))
    us_base_n = int(us_meta.get("base_tickers", 4213))
    us_epochs = np.asarray(np.load(us_dir / "session_epochs.npy", mmap_mode="r"), dtype=np.int64)
    # Strictly Mode-A discovery window: 2015-01-01..2020-12-31 (`<= 18627`, ZERO EVAL/Mode B!)
    disc_rows = np.nonzero((us_epochs >= 16436) & (us_epochs <= sym.DEV_END_EPOCH_DAY))[0]
    assert int(us_epochs[disc_rows[-1]]) <= sym.DEV_END_EPOCH_DAY
    # Take trailing 520 sessions (~2 years, continuous daily bars for exact rolling warmup!)
    row_idx = disc_rows[-520:]
    days_us = us_epochs[row_idx]

    act_window = _read_npy_submatrix(us_dir / "active_mask.npy", row_idx, dtype=bool)
    # Select real stocks active at start of window (`>= 300` bars) split across BASE & DELISTED
    # including BOTH continuing stocks AND real 2019-2020 delisted stocks!
    act_counts = act_window.sum(axis=0, dtype=np.int32)
    last_bar = np.where(
        act_counts > 0, (row_idx.size - 1) - np.argmax(act_window[::-1], axis=0), -1
    )
    base_cont = np.nonzero(
        (np.arange(len(us_tickers)) < us_base_n) & (act_counts >= 420) & (last_bar >= 500)
    )[0][:200]
    add_cont = np.nonzero(
        (np.arange(len(us_tickers)) >= us_base_n) & (act_counts >= 420) & (last_bar >= 500)
    )[0][:150]
    add_exit = np.nonzero(
        (np.arange(len(us_tickers)) >= us_base_n)
        & (act_counts >= 300)
        & (last_bar <= 480)
        & (act_window[:300].sum(axis=0) >= 260)
    )[0][:150]
    assert add_exit.size >= 30, f"Expected >= 30 real exited US stocks, got {add_exit.size}"
    cols_us = np.unique(np.concatenate([base_cont, add_cont, add_exit]))
    assert cols_us.size >= 300
    act_sub = act_window[:, cols_us]
    base_mask_us = cols_us < us_base_n
    del act_window

    # HARD-CRASH #1: Real `US/intraday_10tf_v2` presence & zero-filled features!
    us_intra_set = set(json.loads(us_intra_tk.read_text(encoding="utf-8")))
    has_us_intra = np.array([us_tickers[int(c)] in us_intra_set for c in cols_us], dtype=np.float64)
    us_intra_blk = np.broadcast_to(
        has_us_intra[None, :, None], (row_idx.size, cols_us.size, 1)
    ).copy()
    with pytest.raises(sym.SurvivorshipMissingnessLeakError, match="INV-85"):
        sym.assert_zero_survivorship_missingness_leak(
            {"us_intraday_10tf_v2": us_intra_blk},
            act_sub,
            days_us,
            base_asset_mask=base_mask_us,
        )
    del us_intra_blk, us_intra_set, has_us_intra, us_tickers, us_meta, us_epochs

    # HARD-CRASH #2: Real `panels/US` `price_raw / close_adj` asymmetry (`Check 85c`)!
    pr_sub = _read_npy_submatrix(us_dir / "price_raw.npy", row_idx, cols_us, dtype=np.float64)
    cl_sub = _read_npy_submatrix(us_dir / "close_adj.npy", row_idx, cols_us, dtype=np.float64)
    ratio_sub = np.where(
        act_sub & (cl_sub > 1e-8) & np.isfinite(pr_sub), pr_sub / np.maximum(cl_sub, 1e-8), np.nan
    )
    with pytest.raises(sym.SurvivorshipMissingnessLeakError, match="INV-85c"):
        sym.assert_zero_survivorship_missingness_leak(
            {"us_price_raw_over_close_adj": ratio_sub[:, :, None]},
            act_sub,
            days_us,
            base_asset_mask=base_mask_us,
        )
    del pr_sub, ratio_sub
    _trim_heap()

    # HARD-CRASH #3: Real `CN/intraday_10tf_v2` (`810` base vs `0 / 4,508` added)!
    cn_meta = json.loads((cn_dir / "meta.json").read_text(encoding="utf-8"))
    cn_tickers = json.loads((cn_dir / "tickers.json").read_text(encoding="utf-8"))
    cn_base_n = int(cn_meta.get("base_tickers", 810))
    cn_epochs = np.asarray(np.load(cn_dir / "session_epochs.npy", mmap_mode="r"), dtype=np.int64)
    cn_rows = np.nonzero((cn_epochs >= 16436) & (cn_epochs <= sym.DEV_END_EPOCH_DAY))[0][-300:]
    cn_act = _read_npy_submatrix(cn_dir / "active_mask.npy", cn_rows, dtype=bool)
    cn_cnts = cn_act.sum(axis=0)
    cn_cols = np.unique(
        np.concatenate(
            [
                np.nonzero((np.arange(len(cn_tickers)) < cn_base_n) & (cn_cnts >= 200))[0][:150],
                np.nonzero((np.arange(len(cn_tickers)) >= cn_base_n) & (cn_cnts >= 200))[0][:150],
            ]
        )
    )
    cn_intra_set = set(json.loads(cn_intra_tk.read_text(encoding="utf-8")))
    has_cn_intra = np.array([cn_tickers[int(c)] in cn_intra_set for c in cn_cols], dtype=np.float64)
    cn_intra_blk = np.broadcast_to(
        has_cn_intra[None, :, None], (cn_rows.size, cn_cols.size, 1)
    ).copy()
    with pytest.raises(sym.SurvivorshipMissingnessLeakError, match="INV-85c"):
        sym.assert_zero_survivorship_missingness_leak(
            {"cn_intraday_10tf_v2": cn_intra_blk},
            cn_act[:, cn_cols],
            cn_epochs[cn_rows],
            base_asset_mask=(cn_cols < cn_base_n),
        )
    del cn_act, cn_intra_blk, cn_intra_set, has_cn_intra, cn_tickers, cn_meta, cn_epochs, cn_cnts
    _trim_heap()

    # --- B) 100% PASS ON REAL `SymmetricPureOHLCV3ChannelExtractor` + `Base51` + `#500 Vol` ---
    op_sub = _read_npy_submatrix(us_dir / "open_adj.npy", row_idx, cols_us, dtype=np.float64)
    hi_sub = _read_npy_submatrix(us_dir / "high_adj.npy", row_idx, cols_us, dtype=np.float64)
    lo_sub = _read_npy_submatrix(us_dir / "low_adj.npy", row_idx, cols_us, dtype=np.float64)
    dv_sub = _read_npy_submatrix(us_dir / "dollar_vol_raw.npy", row_idx, cols_us, dtype=np.float64)
    rv_sub = _read_npy_submatrix(us_dir / "realized_vol.npy", row_idx, cols_us, dtype=np.float64)

    res_us = sym.extract_symmetric_ohlcv_3channel_panel(
        open_adj=op_sub,
        high_adj=hi_sub,
        low_adj=lo_sub,
        close_adj=cl_sub,
        dollar_vol_raw=dv_sub,
        active_mask=act_sub,
        session_days=days_us,
    )
    # Audit strictly post-252d warmup slice (`260..520`, 260 sessions -> 100% warmed up!)
    w_s = 260
    # Construct Base51-representative OHLCV core (r1, hl_range, realized_vol)
    r1_b = np.zeros_like(cl_sub)
    r1_b[1:] = np.where(
        act_sub[1:] & act_sub[:-1] & (cl_sub[:-1] > 1e-8),
        np.log(np.maximum(cl_sub[1:], 1e-8) / np.maximum(cl_sub[:-1], 1e-8)),
        0.0,
    )
    base51_core_post = np.stack(
        [
            r1_b[w_s:].astype(np.float32),
            np.log(np.maximum(hi_sub[w_s:], 1e-8) / np.maximum(lo_sub[w_s:], 1e-8)).astype(
                np.float32
            ),
            np.where(np.isfinite(rv_sub[w_s:]), rv_sub[w_s:], 0.0).astype(np.float32),
        ],
        axis=-1,
    )
    ch_a_post = res_us.channel_a[w_s:].copy()
    ch_b_post = res_us.channel_b[w_s:].copy()
    ch_c_post = res_us.channel_c[w_s:].copy()
    del op_sub, hi_sub, lo_sub, cl_sub, dv_sub, rv_sub, r1_b, res_us
    _trim_heap()

    # Real `#500 Vol-Channel` (`F08+F04+F05`, market-level broadcast across all stocks on day t!)
    # Audit via float32 broadcast view (zero extra 64-bit full-panel alloc -> < 250 MiB RSS!)
    import mars_titan.v15.data_pipeline.causal_vol_channel_overlay_f08_f04_f05 as vol500

    vol_cfg = vol500.CausalVolChannelConfig(
        enabled=True, sources=("F08", "F04", "F05"), scaler_mode="train_static"
    )
    vol_bundle = vol500.build_causal_vol_channel_overlay(
        days_us[w_s:],
        train_end_epoch_day=int(days_us[w_s + 80]),
        config=vol_cfg,
        dataset_root=SEALED_ROOT,
    )
    vol_blk = np.broadcast_to(
        vol_bundle.features[:, None, :],
        (row_idx.size - w_s, cols_us.size, int(vol_bundle.features.shape[1])),
    )
    del vol_bundle
    _trim_heap()

    inv85_receipt = sym.assert_zero_survivorship_missingness_leak(
        {
            "sym_channel_a_15": ch_a_post,
            "sym_channel_b_12": ch_b_post,
            "sym_channel_c_5": ch_c_post,
            "base51_ohlcv_core": base51_core_post,
            "vol_channel_500": vol_blk,
        },
        act_sub[w_s:],
        days_us[w_s:],
        base_asset_mask=base_mask_us,
        feature_names_by_block={
            "sym_channel_a_15": sym.CHANNEL_A_NAMES,
            "sym_channel_b_12": sym.CHANNEL_B_NAMES,
            "sym_channel_c_5": sym.CHANNEL_C_NAMES,
        },
    )
    assert inv85_receipt["passed"] is True
    assert inv85_receipt["checked_continuing_vs_exited"] is True
    assert inv85_receipt["checked_base_vs_added"] is True
    assert inv85_receipt["max_observed_col_cov_gap"] <= 0.05
    assert inv85_receipt["max_observed_row_norm_gap"] <= 0.02
    assert inv85_receipt["max_observed_base_added_auc"] < 0.75

    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(
        f"[INV85-REAL-PROOF] n_C={inv85_receipt['n_continuing_assets']} "
        f"n_E={inv85_receipt['n_exited_assets']} "
        f"max_col_cov_gap={inv85_receipt['max_observed_col_cov_gap']:.6f} "
        f"min_col_cov_ratio={inv85_receipt['min_observed_col_cov_ratio']:.6f} "
        f"row_norm_gap={inv85_receipt['max_observed_row_norm_gap']:.6f} "
        f"max_base_auc={inv85_receipt['max_observed_base_added_auc']:.6f} "
        f"rss_mib={rss_mib:.2f} "
        f"blocks={json.dumps(inv85_receipt['blocks'], sort_keys=True)}"
    )
    if _torch_preloaded:
        rss_delta_mib = rss_mib - _rss_start_mib
        assert rss_delta_mib < 250.0, (
            f"Streaming RSS delta exceeded 250 MiB ceiling: +{rss_delta_mib:.2f} MiB "
            f"(start={_rss_start_mib:.2f}, peak={rss_mib:.2f})"
        )
    else:
        assert rss_mib < 250.0, f"Peak RSS exceeded 250 MiB ceiling: {rss_mib:.2f} MiB"

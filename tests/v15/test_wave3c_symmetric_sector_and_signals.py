"""Comprehensive unit, property, causality, `INV-85-R2`, and `0-ULP` test suite for
`wave3c_symmetric_sector_and_signals.py`.

Zero GPU use, zero `torch` import, zero repo edits, zero Mode-B/EVAL/Reserve reads.
Run under `CUDA_VISIBLE_DEVICES="" pytest -v -W error` once `Step 3B-2` completes.
"""

from __future__ import annotations

import math
import tracemalloc
from unittest import mock

import numpy as np
import pytest

import mars_titan.v15.data_pipeline.wave3c_symmetric_sector_and_signals as w3c_sig  # noqa: E402
from mars_titan.v15.data_pipeline.symmetric_ohlcv_3channel_and_inv85 import (  # noqa: E402
    INV85Config,
    SurvivorshipMissingnessLeakError,
    assert_zero_survivorship_missingness_leak,
    blom_rank_gauss_protected_reference_1d,
)
from mars_titan.v15.data_pipeline.wave3c_symmetric_sector_and_signals import (  # noqa: E402
    CAL_RL_END_DAY,
    CAL_RL_START_DAY,
    CAL_STAGE2_END_DAY,
    CAL_STAGE2_START_DAY,
    CHARTS_GEOM_8_NAMES,
    COMPANY_TYPE_10_NAMES,
    DEV_END_DAY,
    DEV_START_DAY,
    DS1_MAX_EPOCH_DAY,
    MODE_B_EPOCH_DAY,
    MODERN_EARLY_END_DAY,
    MODERN_EARLY_START_DAY,
    MODERN_RECENT_END_DAY,
    MODERN_RECENT_START_DAY,
    REL_CHA_ALL_NAMES,
    REL_CHA_CORE_NAMES,
    REL_CHB_CONTAGION_NAMES,
    RESERVE_2006_2009_END_DAY,
    RESERVE_2006_2009_START_DAY,
    SYM_CHA_V2_EXTRA_NAMES,
    CalendarSegmentSpec,
    MultiEraCalendarConfig,
    SCRV15Config,
    SlidingLevyAreaFP64,
    Wave3CSignalBundleConfig,
    assert_no_banned_survivorship_sources,
    blom_rank_gauss_full_n_tie_safe_1d,
    compute_centered_ffd_weights_fp64,
    compute_loo_soft_cluster_spillover_fp64,
    compute_zero_sync_cssa_landmarks_fp64,
    extract_wave3c_symmetric_sector_and_signals,
    fit_spherical_prototypes_train_only,
    interleave_ds1_ds2_indices,
    plan_ds1_stratified_ssl_epoch,
    residualize_amihud_by_size_fp64,
    segment_multi_era_calendar,
)


def assert_bitwise_equal(a: np.ndarray, b: np.ndarray, msg: str = "") -> None:
    """Exact IEEE-754 byte-level equality (distinguishes `-0.0` vs `+0.0` and NaN payloads!)."""
    aa = np.ascontiguousarray(a)
    bb = np.ascontiguousarray(b)
    assert aa.shape == bb.shape, f"Shape mismatch {aa.shape} != {bb.shape}: {msg}"
    assert aa.dtype == bb.dtype, f"Dtype mismatch {aa.dtype} != {bb.dtype}: {msg}"
    if not np.array_equal(aa.view(np.uint8), bb.view(np.uint8)):
        diff = (
            float(np.max(np.abs(aa.astype(np.float64) - bb.astype(np.float64)))) if aa.size else 0.0
        )
        raise AssertionError(f"Bitwise mismatch (max_abs={diff}): {msg}")


def _make_synthetic_panel(
    t_len: int = 160,
    n_assets: int = 48,
    *,
    seed: int = 123,
    start_day: int = MODERN_RECENT_START_DAY + 20,
    gap_at: int | None = None,
    gap_days: int = 40,
    include_archetypes: bool = True,
    with_delistings: bool = False,
) -> dict[str, np.ndarray]:
    """Deterministic multi-archetype synthetic OHLCV + exogenous macro panel (Mode-A safe)."""
    rng = np.random.default_rng(seed)
    days = np.empty((t_len,), dtype=np.int64)
    cur = int(start_day)
    for t in range(t_len):
        if gap_at is not None and t == gap_at:
            cur += int(gap_days)
        elif t > 0:
            cur += 1 if (t % 5 != 0) else 3
        days[t] = cur

    # 8 exogenous macro factor shocks
    macro = rng.normal(0.0, 0.01, size=(t_len, 8)).astype(np.float64)
    # 4 latent sector shocks (for RMT recovery)
    lat = rng.normal(0.0, 0.012, size=(t_len, 4)).astype(np.float64)

    betas = np.zeros((n_assets, 8), dtype=np.float64)
    betas[:, 0] = rng.uniform(0.6, 1.4, size=n_assets)
    betas[:, 1] = rng.normal(0.0, 0.3, size=n_assets)
    betas[:, 3] = rng.normal(0.0, 0.3, size=n_assets)
    lat_load = np.zeros((n_assets, 4), dtype=np.float64)
    for i in range(n_assets):
        lat_load[i, i % 4] = 1.0

    idio_sigma = rng.uniform(0.012, 0.025, size=n_assets)
    ov_frac = np.full((n_assets,), 0.25, dtype=np.float64)

    if include_archetypes and n_assets >= 16:
        # 0..2: Pure US index ETFs (high factor R^2, beta ~ +1.0, low idio)
        for i in range(0, 3):
            betas[i] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            lat_load[i] = 0.0
            idio_sigma[i] = 0.0010
        # 3..4: 3x Inverse ETFs (SQQQ-like, beta ~ -3.0, high factor R^2)
        for i in range(3, 5):
            betas[i] = np.array([-3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            lat_load[i] = 0.0
            idio_sigma[i] = 0.0020
        # 5..7: ADRs / Gold Trusts (85% overnight variance)
        for i in range(5, 8):
            ov_frac[i] = 0.85
        # 8..10: Rate-duration REITs / Bond ETFs (strong positive beta to -dDGS10 f_1)
        for i in range(8, 11):
            betas[i] = np.array([0.2, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            idio_sigma[i] = 0.0050
        # 11..13: Banks (negative beta to -dDGS10 f_1)
        for i in range(11, 14):
            betas[i] = np.array([1.1, -1.8, 0.5, 0.4, 0.0, 0.0, 0.0, 0.0])
            idio_sigma[i] = 0.0060

    r_tot = (
        macro @ betas.T
        + lat @ lat_load.T
        + rng.normal(0.0, 1.0, size=(t_len, n_assets)) * idio_sigma[None, :]
    )
    r_tot = np.clip(r_tot, -0.25, 0.25)

    # Split total C2C return into overnight gap + daytime O2C matching `ov_frac`
    eps_split = rng.normal(0.0, 1.0, size=(t_len, n_assets))
    w_ov = np.sqrt(ov_frac)[None, :]
    w_id = np.sqrt(1.0 - ov_frac)[None, :]
    r_gap = ov_frac[None, :] * r_tot + w_ov * w_id * 0.015 * eps_split
    r_oc = r_tot - r_gap

    close_adj = np.empty((t_len, n_assets), dtype=np.float64)
    open_adj = np.empty((t_len, n_assets), dtype=np.float64)
    high_adj = np.empty((t_len, n_assets), dtype=np.float64)
    low_adj = np.empty((t_len, n_assets), dtype=np.float64)
    p_cur = rng.uniform(15.0, 150.0, size=n_assets)
    for t in range(t_len):
        o_t = p_cur * np.exp(r_gap[t])
        c_t = o_t * np.exp(r_oc[t])
        wick_up = np.exp(np.abs(rng.normal(0.0, 0.006, size=n_assets)))
        wick_dn = np.exp(-np.abs(rng.normal(0.0, 0.006, size=n_assets)))
        h_t = np.maximum(o_t, c_t) * wick_up
        l_t = np.minimum(o_t, c_t) * wick_dn
        open_adj[t] = o_t
        close_adj[t] = c_t
        high_adj[t] = h_t
        low_adj[t] = l_t
        p_cur = c_t

    base_dv = np.exp(rng.uniform(math.log(2e5), math.log(5e8), size=n_assets))
    dollar_vol_raw = base_dv[None, :] * np.exp(rng.normal(0.0, 0.35, size=(t_len, n_assets)))
    active_mask = np.ones((t_len, n_assets), dtype=bool)
    if with_delistings and n_assets >= 16:
        # Simulate delistings in second half + late IPOs (testing non-complete rows!)
        half = n_assets // 2
        for j in range(half, n_assets):
            exit_t = int(t_len * 0.55) + ((j - half) * 2) % max(1, int(t_len * 0.35))
            active_mask[exit_t:, j] = False
        # Late IPOs symmetrically on BOTH cohorts (exercises partial-window WLS fairly!)
        active_mask[: min(12, t_len // 4), 0] = False
        active_mask[: min(12, t_len // 4), n_assets - 1] = False

    return {
        "open_adj": open_adj,
        "high_adj": high_adj,
        "low_adj": low_adj,
        "close_adj": close_adj,
        "dollar_vol_raw": dollar_vol_raw,
        "active_mask": active_mask,
        "session_days": days,
        "macro_factors_t8": macro,
    }


# ---------------------------------------------------------------------------
# 1. Fail-Closed `INV-85-R2` Hard-Ban & Mode-B / Discovery Seal Tests
# ---------------------------------------------------------------------------


def test_hard_ban_blocks_all_poisoned_sources() -> None:
    banned_cases = [
        "v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_US.parquet",
        "raw_qm_earnings_surprise",
        "z_qm_sector_contagion",
        "us_sector_taxonomy_4213.parquet",
        "cn_sector_taxonomy_810.parquet",
        "static_gics_map",
        "static_sic_snapshot",
        "company_tickers.json",
        "etf_fund_other",
        "US/intraday_10tf_v2/bars.parquet",
        "panels/US/price_raw.npy",
        "scaler_train.json",
        "fund_compact.npy",
        "exchange_amex",
        "AMEX",
        "log_adv_mcap_proxy",
    ]
    for bad in banned_cases:
        with pytest.raises(SurvivorshipMissingnessLeakError):
            assert_no_banned_survivorship_sources([bad])

    with pytest.raises(SurvivorshipMissingnessLeakError):
        assert_no_banned_survivorship_sources(
            ["panels/US/close_adj.npy"], exchange_values=["NYSE", "AMEX"]
        )

    # Clean allowlisted sources pass cleanly
    res = assert_no_banned_survivorship_sources(
        [
            "panels/US/open_adj.npy",
            "panels/US/close_adj.npy",
            "panels/US/dollar_vol_raw.npy",
            "macro_cboe/VIX.parquet",
            "pack3_ken_french/ken_french_daily_factors.parquet",
        ],
        exchange_values=["NYSE", "NASDAQ"],
    )
    assert res["passed"] is True
    assert res["checked_sources"] == 5

    # Disabled acts as exact `0-ULP` no-op
    res_off = assert_no_banned_survivorship_sources(["quantmind_csr"], enabled=False)
    assert res_off["enabled"] is False
    assert res_off["passed"] is True


def test_mode_b_and_discovery_seals_fail_closed() -> None:
    panel = _make_synthetic_panel(t_len=20, n_assets=8, include_archetypes=False)

    # Mode B >= 19723 must fail closed even when discovery seal is disabled
    days_mode_b = panel["session_days"].copy()
    days_mode_b[-1] = MODE_B_EPOCH_DAY
    with pytest.raises(SurvivorshipMissingnessLeakError, match="MODE_B_SEAL_BREACH"):
        extract_wave3c_symmetric_sector_and_signals(
            **{**panel, "session_days": days_mode_b},
            config=Wave3CSignalBundleConfig(enforce_discovery_seal=False),
        )

    # Discovery seal > 18627 must fail closed by default
    days_eval = panel["session_days"].copy()
    days_eval[-1] = DEV_END_DAY + 1
    with pytest.raises(SurvivorshipMissingnessLeakError, match="DISCOVERY_SEAL_BREACH"):
        extract_wave3c_symmetric_sector_and_signals(**{**panel, "session_days": days_eval})

    # Direct `segment_multi_era_calendar` Mode-B & Discovery seals (`W3C-SIG-AUD-6` / kills M2!)
    with pytest.raises(SurvivorshipMissingnessLeakError, match="MODE_B_SEAL_BREACH"):
        segment_multi_era_calendar(
            days_mode_b, config=MultiEraCalendarConfig(enforce_discovery_seal=False)
        )
    with pytest.raises(SurvivorshipMissingnessLeakError, match="DISCOVERY_SEAL_BREACH"):
        segment_multi_era_calendar(days_eval, config=MultiEraCalendarConfig())

    # Config validators reject Mode-B & Reserve overlaps at construction time
    with pytest.raises(SurvivorshipMissingnessLeakError, match="RESERVE_2006_2009_BREACH"):
        CalendarSegmentSpec("bad_res", 13140, 13200, "train")
    with pytest.raises(SurvivorshipMissingnessLeakError, match="CAL_STAGE2_INVASION"):
        MultiEraCalendarConfig(
            modern_recent=CalendarSegmentSpec(
                "modern_recent", MODERN_RECENT_START_DAY, 17166, "train"
            )
        )
    with pytest.raises(SurvivorshipMissingnessLeakError, match="T58_NEON_04_PURGE_BREACH"):
        MultiEraCalendarConfig(
            cal_rl=CalendarSegmentSpec("cal_rl", CAL_STAGE2_END_DAY + 1, 17521, "cal_rl")
        )


# ---------------------------------------------------------------------------
# 2. Multi-Era Calendar Segmenter & `T2-AUD-01` DS1 Step-Ratio Tests
# ---------------------------------------------------------------------------


def test_multi_era_calendar_exact_boundaries_zero_reserve_and_policies() -> None:
    # Build synthetic weekday-like calendar across 2000..2020 including 2006-2009 Reserve!
    all_days = np.arange(MODERN_EARLY_START_DAY, DEV_END_DAY + 1, 2, dtype=np.int64)
    # Ensure exact boundary days are present
    key_days = np.array(
        [
            MODERN_EARLY_START_DAY,
            MODERN_EARLY_END_DAY,
            RESERVE_2006_2009_START_DAY,
            RESERVE_2006_2009_END_DAY,
            MODERN_RECENT_START_DAY,
            MODERN_RECENT_END_DAY,
            CAL_STAGE2_START_DAY,
            CAL_STAGE2_END_DAY,
            CAL_RL_START_DAY,
            DEV_START_DAY,
            DEV_END_DAY,
        ],
        dtype=np.int64,
    )
    session_days = np.unique(np.concatenate([all_days, key_days]))

    # 1) HISTORY_SHRUNK (20% early mass, 80% recent mass)
    plan_shrunk = segment_multi_era_calendar(
        session_days,
        entry_lag=1,
        holding_sessions=1,
        config=MultiEraCalendarConfig(policy="HISTORY_SHRUNK", early_mass_fraction=0.20),
    )
    assert plan_shrunk.reserve_dropped_count > 0
    assert plan_shrunk.purge_boundary_dropped_count > 0
    # Zero reserve days anywhere
    for arr_idx in (
        plan_shrunk.train_indices,
        plan_shrunk.cal_stage2_indices,
        plan_shrunk.cal_rl_indices,
        plan_shrunk.dev_indices,
    ):
        d_sel = session_days[arr_idx]
        assert not np.any(
            (d_sel >= RESERVE_2006_2009_START_DAY) & (d_sel <= RESERVE_2006_2009_END_DAY)
        )

    # Exact 17149 cap & T58-NEON-04 >= 2d purge gap between cal_stage2 and cal_rl
    assert int(np.max(session_days[plan_shrunk.train_indices])) < MODERN_RECENT_END_DAY
    assert int(np.max(session_days[plan_shrunk.cal_stage2_indices])) < CAL_STAGE2_END_DAY
    assert int(np.min(session_days[plan_shrunk.cal_rl_indices])) >= CAL_RL_START_DAY
    assert (
        int(np.min(session_days[plan_shrunk.cal_rl_indices]))
        - int(np.max(session_days[plan_shrunk.cal_stage2_indices]))
        >= 3
    )

    # Exact `segment(origin) == segment(entry) == segment(maturity)` for EVERY valid example!
    for t in np.flatnonzero(plan_shrunk.example_valid_mask).tolist():
        assert plan_shrunk.segment_ids[t] == plan_shrunk.segment_ids[t + 1]
        assert plan_shrunk.segment_ids[t] == plan_shrunk.segment_ids[t + 2]

    # Exact `is_segment_start` trigger at modern_recent start (`raw_gap > 30` across 2006-2009!)
    idx_recent_first = int(np.searchsorted(session_days, MODERN_RECENT_START_DAY))
    assert bool(plan_shrunk.is_segment_start[idx_recent_first]) is True
    assert abs(plan_shrunk.early_train_mass_realized - 0.20) < 1e-12
    assert abs(plan_shrunk.recent_train_mass_realized - 0.80) < 1e-12

    # 2) HISTORY_RECENT (0% early mass)
    plan_rec = segment_multi_era_calendar(
        session_days, config=MultiEraCalendarConfig(policy="HISTORY_RECENT")
    )
    assert plan_rec.early_train_mass_realized == 0.0
    assert int(np.min(session_days[plan_rec.train_indices])) >= MODERN_RECENT_START_DAY

    # 3) HISTORY_FULL (equal per-session weight across both segments)
    plan_full = segment_multi_era_calendar(
        session_days, config=MultiEraCalendarConfig(policy="HISTORY_FULL")
    )
    assert np.allclose(plan_full.train_sample_weights, 1.0, atol=1e-12)
    assert 0.35 < plan_full.early_train_mass_realized < 0.55


def test_ds1_t2_aud_01_step_ratio_cap_rotation_and_interleaving() -> None:
    # Simulate full 1926-1999 DS1 (~19,611 sessions, epoch days -16071..10956)
    ds1_days = np.linspace(-16071, 10956, 19_611, dtype=np.int64)
    n_ds2 = 504

    p0 = plan_ds1_stratified_ssl_epoch(
        ds1_days, n_ds2, epoch_idx=0, target_ds1_mass=0.03, max_ds1_to_ds2_step_ratio=1.0, seed=42
    )
    p1 = plan_ds1_stratified_ssl_epoch(
        ds1_days, n_ds2, epoch_idx=1, target_ds1_mass=0.03, max_ds1_to_ds2_step_ratio=1.0, seed=42
    )
    assert p0.n_ds1_selected == n_ds2
    assert p0.ds1_to_ds2_step_ratio <= 1.0 + 1e-12
    assert abs(p0.realized_ds1_mass - 0.03) < 1e-12
    # Covers all 8 decades (1920s..1990s)
    assert len(p0.decade_counts) == 8
    assert sum(p0.decade_counts.values()) == n_ds2
    # Consecutive epochs rotate to disjoint pre-2000 slices!
    overlap = np.intersect1d(p0.selected_ds1_indices, p1.selected_ds1_indices)
    assert overlap.size == 0

    # Interleaving guarantees ZERO pure-DS1 8-step micro-batches!
    schedule = interleave_ds1_ds2_indices(p0.selected_ds1_indices, np.arange(n_ds2), accum_steps=8)
    assert len(schedule) == p0.n_ds1_selected + n_ds2
    for chunk_start in range(0, len(schedule), 8):
        chunk = schedule[chunk_start : chunk_start + 8]
        n_ds2_in_chunk = sum(1 for src, _ in chunk if src == "ds2")
        assert n_ds2_in_chunk >= 1

    # Fails closed if any DS1 day >= 2000-01-01 (`10957`)
    bad_ds1 = ds1_days.copy()
    bad_ds1[-1] = MODERN_EARLY_START_DAY
    with pytest.raises(SurvivorshipMissingnessLeakError, match="DS1_BOUNDARY_BREACH"):
        plan_ds1_stratified_ssl_epoch(bad_ds1, n_ds2)


# ---------------------------------------------------------------------------
# 3. `SCR-V15` Latent Sectors, Company-Type, Soft/Hard Clusters, & Native Hooks
# ---------------------------------------------------------------------------


def test_scr_v15_archetype_separation_soft_hard_and_native_hooks() -> None:
    panel = _make_synthetic_panel(
        t_len=150, n_assets=36, seed=7, include_archetypes=True, with_delistings=True
    )
    res_soft = extract_wave3c_symmetric_sector_and_signals(
        **panel,
        config=Wave3CSignalBundleConfig(scr=SCRV15Config(cluster_mode="soft", g_clusters=16)),
    )
    res_hard = extract_wave3c_symmetric_sector_and_signals(
        **panel,
        config=Wave3CSignalBundleConfig(scr=SCRV15Config(cluster_mode="hard", g_clusters=16)),
    )

    assert res_soft.enabled is True
    assert res_soft.b_macro.shape == (150, 36, 8)
    assert res_soft.u_rmt.shape == (150, 36, 8)
    assert res_soft.soft_clusters.shape == (150, 36, 16)
    assert res_soft.company_type.shape == (150, 36, len(COMPANY_TYPE_10_NAMES))
    assert res_soft.exposures_6.shape == (150, 36, 6)
    assert res_soft.exposures_12.shape == (150, 36, 12)
    assert res_soft.rmt_loadings_5.shape == (150, 36, 5)
    assert res_soft.sector_key.shape == (150, 36, 16)
    assert res_soft.sym_cha_v2_extra.shape == (150, 36, len(SYM_CHA_V2_EXTRA_NAMES))
    assert res_soft.charts_geom_8.shape == (150, 36, len(CHARTS_GEOM_8_NAMES))
    assert res_soft.rel_cha.shape == (150, 36, len(REL_CHA_ALL_NAMES))
    assert res_soft.rel_chb.shape == (150, 36, len(REL_CHB_CONTAGION_NAMES))

    # Zero NaNs/Infs anywhere
    for name in (
        "b_macro",
        "u_rmt",
        "soft_clusters",
        "company_type",
        "exposures_6",
        "exposures_12",
        "rmt_loadings_5",
        "sector_key",
        "sym_cha_v2_extra",
        "charts_geom_8",
        "charts_mod_mask",
        "amihud_21d_size_resid",
        "rel_cha",
        "rel_chb",
    ):
        arr = getattr(res_soft, name)
        assert np.all(np.isfinite(arr)), f"Non-finite values in {name}"

    # Inspect post-warmup session `t = 120` (where archetypes 0..13 are active)
    t_chk = 120
    ct = res_soft.company_type[t_chk]
    # c_0 (`ct_factor_r2_63d`): pure ETFs (0..2) vs operating single stocks (14..17)
    assert float(np.mean(ct[0:3, 0])) > 0.70
    assert float(np.mean(ct[14:18, 0])) < 0.55
    # c_1 (`ct_overnight_var_share_63d`): ADRs (5..7) vs domestic stocks (14..17)
    assert float(np.mean(ct[5:8, 1])) > 0.65
    assert float(np.mean(ct[14:18, 1])) < 0.45
    # c_2 (`ct_signed_mkt_beta_63d`): 3x inverse ETFs (3..4) strongly negative vs +1x ETFs (0..2)
    assert float(np.mean(ct[3:5, 2])) < -0.90
    assert float(np.mean(ct[0:3, 2])) > 0.50
    # c_5 (`ct_rate_duration_sens`): REITs (8..10) positive vs Banks (11..13) negative
    assert float(np.mean(ct[8:11, 5])) > 0.30
    assert float(np.mean(ct[11:14, 5])) < -0.20

    # Soft simplex sums to 1.0 on active rows; hard clusters are exact one-hot `{0, 1}`!
    act_t = panel["active_mask"][t_chk]
    assert np.allclose(np.sum(res_soft.soft_clusters[t_chk, act_t], axis=1), 1.0, atol=1e-5)
    assert np.all(res_soft.soft_clusters[t_chk, act_t] >= 0.0)
    hard_p = res_hard.soft_clusters[t_chk, act_t]
    assert np.allclose(np.sum(hard_p, axis=1), 1.0, atol=1e-6)
    assert np.all((hard_p == 0.0) | (hard_p == 1.0))

    # SO(2) sector_key pairs are exact unit-norm on active rows and 0 on inactive rows
    sk_pairs = res_soft.sector_key[t_chk].reshape(36, 8, 2)
    sk_norms = np.hypot(sk_pairs[:, :, 0], sk_pairs[:, :, 1])
    assert np.allclose(sk_norms[act_t], 1.0, atol=1e-5)
    if np.any(~act_t):
        assert np.all(sk_norms[~act_t] == 0.0)

    # Zero-sync CS-SSA landmarks exact weighted cluster mean check
    x_feat = np.random.default_rng(9).standard_normal((36, 12))
    lm = compute_zero_sync_cssa_landmarks_fp64(
        x_feat, res_soft.soft_clusters[t_chk], act_t, n_landmarks=11
    )
    assert lm.shape == (11, 12)
    for g in range(11):
        w_g = res_soft.soft_clusters[t_chk, :, g].astype(np.float64) * act_t.astype(np.float64)
        expected = (w_g[:, None] * x_feat).sum(axis=0) / max(float(w_g.sum()), 1e-6)
        assert np.allclose(lm[g], expected, rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. `Sym-ChA-v2` Rebase-Invariant FFD, Size-Resid Amihud, Full-N Blom, & `charts[N, 8]`
# ---------------------------------------------------------------------------


def test_centered_ffd_and_ohlcv_v2_exact_price_scale_invariance() -> None:
    w_ffd = compute_centered_ffd_weights_fp64(d=0.35, width=64)
    assert w_ffd.shape == (64,)
    assert abs(float(w_ffd[0]) - 1.0) < 1e-15

    panel = _make_synthetic_panel(t_len=95, n_assets=24, seed=55, include_archetypes=False)
    scale = np.random.default_rng(77).uniform(0.05, 250.0, size=(1, 24))
    scaled_panel = {
        **panel,
        "open_adj": panel["open_adj"] * scale,
        "high_adj": panel["high_adj"] * scale,
        "low_adj": panel["low_adj"] * scale,
        "close_adj": panel["close_adj"] * scale,
    }
    r1 = extract_wave3c_symmetric_sector_and_signals(**panel)
    r2 = extract_wave3c_symmetric_sector_and_signals(**scaled_panel)

    # Exact rebase/split-scale invariance across Sym-ChA-v2 (incl. centered FFD) & charts_geom_8!
    assert float(np.max(np.abs(r1.sym_cha_v2_extra - r2.sym_cha_v2_extra))) < 1e-4
    assert float(np.max(np.abs(r1.charts_geom_8 - r2.charts_geom_8))) < 1e-4
    assert np.array_equal(r1.charts_mod_mask, r2.charts_mod_mask)
    # charts_mod_mask wakes mod_mask[:, 4] = 1.0 on active assets!
    assert np.all(r1.charts_mod_mask[panel["active_mask"]] == 1.0)
    assert float(np.std(r1.charts_geom_8[70:])) > 0.25


def test_size_residualized_amihud_and_full_n_blom_no_tail_tie_wall() -> None:
    rng = np.random.default_rng(101)
    n = 2000
    adv = np.exp(rng.uniform(math.log(1e4), math.log(1e9), size=n))
    # Strong synthetic size collinearity in raw Amihud (mimicking AUC=0.6988 trap)
    log_adv = np.log1p(adv)
    ami_raw = -0.75 * log_adv + rng.normal(0.0, 0.4, size=n)
    vm = np.ones((n,), dtype=bool)

    ami_resid = residualize_amihud_by_size_fp64(ami_raw, adv, vm)
    corr_before = float(np.corrcoef(ami_raw, log_adv)[0, 1])
    corr_after = float(np.corrcoef(ami_resid, log_adv)[0, 1])
    assert abs(corr_before) > 0.85
    assert abs(corr_after) < 1e-3

    # Compare protected Top-500 Blom (tail tie wall at -3.0235) vs full-N tie-safe Blom!
    top500_thr = float(np.partition(adv, n - 500)[n - 500])
    ref_mask = adv >= top500_thr
    z_prot = blom_rank_gauss_protected_reference_1d(ami_raw, vm, ref_mask)
    z_full = blom_rank_gauss_full_n_tie_safe_1d(ami_raw, vm)

    # Full-N Blom spans smoothly beyond Top-500 clip wall with ZERO boundary pile-up!
    # (`ami_raw` is negatively correlated with `adv`, so Top-500 pins small-cap tail at +3.0235!)
    n_pinned_prot = max(
        int(np.sum(np.isclose(z_prot, float(np.min(z_prot)), atol=1e-4))),
        int(np.sum(np.isclose(z_prot, float(np.max(z_prot)), atol=1e-4))),
    )
    n_pinned_full = max(
        int(np.sum(np.isclose(z_full, float(np.min(z_full)), atol=1e-4))),
        int(np.sum(np.isclose(z_full, float(np.max(z_full)), atol=1e-4))),
    )
    assert n_pinned_prot > 100
    assert n_pinned_full == 1
    assert float(np.max(z_full)) > 3.3
    assert float(np.min(z_full)) < -3.3


# ---------------------------------------------------------------------------
# 5. `O(N*K)` LOO Zero-Self-Bleed, `T2-AUD-05` Levy Area, & `0`-XOR Channel-B
# ---------------------------------------------------------------------------


def test_loo_soft_cluster_exact_zero_self_bleed() -> None:
    rng = np.random.default_rng(202)
    n, g = 64, 16
    ret = rng.normal(0.0, 0.02, size=n)
    raw_p = rng.uniform(0.01, 1.0, size=(n, g))
    soft_p = raw_p / np.sum(raw_p, axis=1, keepdims=True)
    lw = rng.uniform(0.1, 2.0, size=n)
    vm = np.ones((n,), dtype=bool)
    # Inject NaN on an inactive row to verify 0*NaN safety
    vm[n - 1] = False
    ret[n - 1] = np.nan

    base = compute_loo_soft_cluster_spillover_fp64(ret, soft_p, lw, vm)
    assert np.all(np.isfinite(base))
    assert base[n - 1] == 0.0

    # Perturb stock i0 by +100.0 -> stock i0's OWN LOO peer return has 0 mathematical bleed
    # (`|d_out / d_r| < 1e-16` up to IEEE-754 FP64 total-minus-self rounding vs 100/64=1.56!)
    for i0 in (0, 7, 31):
        ret_p = ret.copy()
        ret_p[i0] += 100.0
        pert = compute_loo_soft_cluster_spillover_fp64(ret_p, soft_p, lw, vm)
        assert abs(float(pert[i0] - base[i0])) < 1e-14


def test_sliding_levy_area_t2_aud_05_3264_steps_and_bilinearity() -> None:
    rng = np.random.default_rng(303)
    w = 21
    n = 8
    steps = 3264
    u_all = rng.normal(0.0, 0.02, size=(steps, n))
    v_all = rng.normal(0.0, 0.02, size=(steps, n))
    ok_all = np.ones((steps, n), dtype=bool)

    tracker = SlidingLevyAreaFP64(window=w, n_assets=n, refresh_every=256)
    max_err = 0.0
    for t in range(steps):
        a_stream, cnt = tracker.push(u_all[t], v_all[t], ok_all[t])
        if t in (0, 1, 20, 21, 50, 255, 256, 1000, 2048, steps - 1):
            s0 = max(0, t - w + 1)
            u_w = u_all[s0 : t + 1]
            v_w = v_all[s0 : t + 1]
            m = u_w.shape[0]
            # Exact O(L^2) definition: 0.5 * sum_{0 <= j < k < m} (u_j v_k - v_j u_k)
            a_ref = np.zeros((n,), dtype=np.float64)
            for j in range(m):
                for k in range(j + 1, m):
                    a_ref += 0.5 * (u_w[j] * v_w[k] - v_w[j] * u_w[k])
            err = float(np.max(np.abs(a_stream - a_ref)))
            max_err = max(max_err, err)
            assert int(cnt[0]) == m
    assert max_err < 1e-13

    # Exact bilinearity `A(0.3*u1 + 0.7*u2, v) == 0.3*A(u1, v) + 0.7*A(u2, v)` & antisymmetry
    u1 = rng.normal(0.0, 1.0, size=(30, 4))
    u2 = rng.normal(0.0, 1.0, size=(30, 4))
    v = rng.normal(0.0, 1.0, size=(30, 4))
    ok4 = np.ones((4,), dtype=bool)
    t1 = SlidingLevyAreaFP64(21, 4)
    t2 = SlidingLevyAreaFP64(21, 4)
    t12 = SlidingLevyAreaFP64(21, 4)
    tswap = SlidingLevyAreaFP64(21, 4)
    for t in range(30):
        a1, _ = t1.push(u1[t], v[t], ok4)
        a2, _ = t2.push(u2[t], v[t], ok4)
        a12, _ = t12.push(0.3 * u1[t] + 0.7 * u2[t], v[t], ok4)
        asw, _ = tswap.push(v[t], u1[t], ok4)
    assert float(np.max(np.abs(a12 - (0.3 * a1 + 0.7 * a2)))) < 1e-13
    assert float(np.max(np.abs(a1 + asw))) < 1e-14


def test_chb_zero_xor_and_a18_toggle_exact_bitwise_isolation() -> None:
    panel = _make_synthetic_panel(t_len=85, n_assets=20, seed=404, include_archetypes=False)
    r_full = extract_wave3c_symmetric_sector_and_signals(
        **panel,
        config=Wave3CSignalBundleConfig(enable_a18_levy_area=True, enable_chb_contagion_2=True),
    )
    r_nochb = extract_wave3c_symmetric_sector_and_signals(
        **panel,
        config=Wave3CSignalBundleConfig(enable_a18_levy_area=True, enable_chb_contagion_2=False),
    )
    r_noa18 = extract_wave3c_symmetric_sector_and_signals(
        **panel,
        config=Wave3CSignalBundleConfig(enable_a18_levy_area=False, enable_chb_contagion_2=True),
    )

    # `0`-XOR: toggling Ch-B contagion causes `0-byte` diff on EVERY Ch-A / structural tensor!
    assert r_nochb.rel_chb.shape == (85, 20, 0)
    assert_bitwise_equal(r_full.sym_cha_v2_extra, r_nochb.sym_cha_v2_extra, "ChB toggle -> ChA")
    assert_bitwise_equal(r_full.charts_geom_8, r_nochb.charts_geom_8, "ChB toggle -> charts")
    assert_bitwise_equal(r_full.rel_cha, r_nochb.rel_cha, "ChB toggle -> rel_cha")
    assert_bitwise_equal(r_full.b_macro, r_nochb.b_macro, "ChB toggle -> b_macro")
    assert_bitwise_equal(r_full.u_rmt, r_nochb.u_rmt, "ChB toggle -> u_rmt")

    # Toggling A18 off drops col 6 cleanly while keeping cols 0..5 bitwise identical!
    assert r_noa18.rel_cha_names == REL_CHA_CORE_NAMES
    assert r_noa18.rel_cha.shape == (85, 20, len(REL_CHA_CORE_NAMES))
    assert_bitwise_equal(
        r_full.rel_cha[:, :, : len(REL_CHA_CORE_NAMES)], r_noa18.rel_cha, "A18 toggle"
    )


# ---------------------------------------------------------------------------
# 6. `0-ULP` OFF, Prefix Causality (`SCR-G3`), Permutation (`B01`), Gap Reset, `INV-85-R2`
# ---------------------------------------------------------------------------


def test_zero_ulp_off_and_exact_prefix_truncation_causality_scr_g3() -> None:
    panel = _make_synthetic_panel(t_len=110, n_assets=24, seed=505, include_archetypes=False)

    # 1) `enabled=False` exact `0-ULP` OFF
    r_off = extract_wave3c_symmetric_sector_and_signals(
        **panel, config=Wave3CSignalBundleConfig(enabled=False)
    )
    assert r_off.enabled is False
    assert r_off.b_macro.shape == (110, 24, 0)
    assert r_off.sym_cha_v2_extra.shape == (110, 24, 0)
    assert r_off.rel_cha.shape == (110, 24, 0)
    assert r_off.rel_chb.shape == (110, 24, 0)

    # 2) Strict prefix-truncation causality (`max_abs_diff == 0.0` BITWISE IDENTICAL!)
    r_full = extract_wave3c_symmetric_sector_and_signals(**panel)
    for t_cut in (35, 70, 95):
        sub_panel = {k: v[:t_cut] for k, v in panel.items()}
        r_cut = extract_wave3c_symmetric_sector_and_signals(**sub_panel)
        for field_name in (
            "b_macro",
            "u_rmt",
            "soft_clusters",
            "company_type",
            "exposures_6",
            "exposures_12",
            "rmt_loadings_5",
            "sector_key",
            "sym_cha_v2_extra",
            "charts_geom_8",
            "charts_mod_mask",
            "amihud_21d_size_resid",
            "rel_cha",
            "rel_chb",
        ):
            a_full = getattr(r_full, field_name)[:t_cut]
            a_cut = getattr(r_cut, field_name)
            assert_bitwise_equal(
                a_full, a_cut, f"Prefix lookahead detected in {field_name} at t_cut={t_cut}!"
            )


def test_storage_order_permutation_invariance_b01() -> None:
    panel = _make_synthetic_panel(t_len=90, n_assets=28, seed=606, include_archetypes=True)
    perm = np.random.default_rng(607).permutation(28)
    inv_perm = np.argsort(perm)

    shuf_panel = {
        **panel,
        "open_adj": panel["open_adj"][:, perm],
        "high_adj": panel["high_adj"][:, perm],
        "low_adj": panel["low_adj"][:, perm],
        "close_adj": panel["close_adj"][:, perm],
        "dollar_vol_raw": panel["dollar_vol_raw"][:, perm],
        "active_mask": panel["active_mask"][:, perm],
    }
    r_ref = extract_wave3c_symmetric_sector_and_signals(**panel)
    r_shuf = extract_wave3c_symmetric_sector_and_signals(**shuf_panel)

    for field_name in (
        "b_macro",
        "u_rmt",
        "soft_clusters",
        "company_type",
        "sym_cha_v2_extra",
        "charts_geom_8",
        "rel_cha",
        "rel_chb",
    ):
        a_ref = getattr(r_ref, field_name)
        a_shuf = getattr(r_shuf, field_name)[:, inv_perm, :]
        diff = float(np.max(np.abs(a_ref - a_shuf)))
        assert diff < 1e-4, f"B01 storage-order drift in {field_name}: max_diff={diff}"


def test_gap_reset_above_30_days_isolates_post_gap_segment() -> None:
    gap_at = 55
    panel = _make_synthetic_panel(
        t_len=130, n_assets=20, seed=707, gap_at=gap_at, gap_days=45, include_archetypes=False
    )
    # Fit frozen train-only prototypes so segment 2 independence is exact bitwise!
    protos = fit_spherical_prototypes_train_only(
        np.random.default_rng(708).standard_normal((gap_at, 20, 16)),
        panel["active_mask"][:gap_at],
        panel["session_days"][:gap_at],
        g_clusters=16,
        train_end_day=MODERN_RECENT_END_DAY,
    )
    r_both = extract_wave3c_symmetric_sector_and_signals(**panel, frozen_prototypes=protos)
    assert bool(r_both.is_segment_start[0]) is True
    assert bool(r_both.is_segment_start[gap_at]) is True
    assert not np.any(r_both.is_segment_start[1:gap_at])

    seg2_panel = {k: v[gap_at:] for k, v in panel.items()}
    r_seg2 = extract_wave3c_symmetric_sector_and_signals(**seg2_panel, frozen_prototypes=protos)

    for field_name in (
        "b_macro",
        "u_rmt",
        "soft_clusters",
        "company_type",
        "sym_cha_v2_extra",
        "charts_geom_8",
        "rel_cha",
        "rel_chb",
    ):
        assert_bitwise_equal(
            getattr(r_both, field_name)[gap_at:],
            getattr(r_seg2, field_name),
            f"State leaked across >30d calendar gap in {field_name}!",
        )

    # W3C-SIG-AUD-4: verify unfrozen online prototypes (`frozen_prototypes=None`) also reset cleanly
    r_both_unfrozen = extract_wave3c_symmetric_sector_and_signals(**panel, frozen_prototypes=None)
    r_seg2_unfrozen = extract_wave3c_symmetric_sector_and_signals(
        **seg2_panel, frozen_prototypes=None
    )
    for field_name in ("soft_clusters", "rel_cha", "rel_chb", "company_type"):
        assert_bitwise_equal(
            getattr(r_both_unfrozen, field_name)[gap_at:],
            getattr(r_seg2_unfrozen, field_name),
            f"Unfrozen prototype state leaked across >30d gap in {field_name}!",
        )


def test_zero_nan_safety_and_inv85_r2_survivorship_symmetry_pass() -> None:
    panel = _make_synthetic_panel(
        t_len=180, n_assets=40, seed=808, include_archetypes=False, with_delistings=True
    )
    # Inject NaNs/Infs strictly on inactive slots to verify double-`where` `0*NaN` hygiene
    inact = ~panel["active_mask"]
    panel["open_adj"][inact] = np.nan
    panel["close_adj"][inact] = np.inf
    panel["dollar_vol_raw"][inact] = np.nan

    res = extract_wave3c_symmetric_sector_and_signals(**panel)
    # Pass all Wave 3C blocks directly through Wave 3B's fail-closed `INV-85-R2` auditor!
    report = assert_zero_survivorship_missingness_leak(
        {
            "sym_cha_v2": res.sym_cha_v2_extra,
            "company_type": res.company_type,
            "charts_geom_8": res.charts_geom_8,
            "rel_cha": res.rel_cha,
            "rel_chb": res.rel_chb,
        },
        panel["active_mask"],
        panel["session_days"],
        asset_ids=np.arange(1, 41, dtype=np.int64),
        base_ticker_cutoff_uid=20,
        config=INV85Config(
            enabled=True,
            eval_tail_exclude_sessions=10,
            exited_tail_buffer_sessions=5,
            min_cohort_obs=20,
        ),
    )
    assert report["passed"] is True


def test_full_universe_n15000_linear_scaling_zero_nxn() -> None:
    # Verify exact O(N * W^2) + O(N * G) scaling at full universe N=15,000 (ZERO `[N, N]`!)
    # Run T=25 sessions hitting WLS macro betas (`min_obs=15`), Dual-Gram RMT (`min_obs=21`),
    # K=16 soft clusters, 10-dim Company-Type, Sym-ChA-v2, charts[N, 8], & A16/A17/A18!
    panel = _make_synthetic_panel(t_len=25, n_assets=15_000, seed=909, include_archetypes=False)
    res = extract_wave3c_symmetric_sector_and_signals(**panel)
    assert res.b_macro.shape == (25, 15_000, 8)
    assert res.u_rmt.shape == (25, 15_000, 8)
    assert res.soft_clusters.shape == (25, 15_000, 16)
    assert res.company_type.shape == (25, 15_000, len(COMPANY_TYPE_10_NAMES))
    assert res.rel_cha.shape == (25, 15_000, len(REL_CHA_ALL_NAMES))
    assert res.rel_chb.shape == (25, 15_000, len(REL_CHB_CONTAGION_NAMES))
    assert np.all(np.isfinite(res.b_macro))
    assert np.all(np.isfinite(res.u_rmt))
    assert np.all(np.isfinite(res.rel_cha))
    assert np.all(np.isfinite(res.sym_cha_v2_extra))
    assert np.allclose(np.sum(res.soft_clusters[-1], axis=1), 1.0, atol=1e-5)


def test_w3c_sig_aud_1_n1200_inv85_r2_and_zero_tail_tie_wall() -> None:
    """`W3C-SIG-AUD-1`: `N=1,200` BASE-600 vs DELISTED-600 passes `INV-85-R2` (0 tail wall!)."""
    panel = _make_synthetic_panel(
        t_len=90, n_assets=1200, seed=1101, include_archetypes=False, with_delistings=True
    )
    # Realistic lower delisted ADV (`>500` active stocks fall below Top-500 ADV threshold!)
    panel["dollar_vol_raw"][:, 600:] *= 0.45
    res = extract_wave3c_symmetric_sector_and_signals(**panel)

    # Verify zero `-3.0235` tail tie-wall pile-up on `company_type[3]` (`ct_size_liq_ref500_z`)!
    c3_last = res.company_type[70, panel["active_mask"][70], 3]
    assert int(np.sum(np.isclose(c3_last, float(np.min(c3_last)), atol=1e-4))) <= 2

    report = assert_zero_survivorship_missingness_leak(
        {
            "sym_cha_v2": res.sym_cha_v2_extra,
            "company_type": res.company_type,
            "charts_geom_8": res.charts_geom_8,
            "rel_cha": res.rel_cha,
            "rel_chb": res.rel_chb,
        },
        panel["active_mask"],
        panel["session_days"],
        asset_ids=np.arange(1, 1201, dtype=np.int64),
        base_ticker_cutoff_uid=600,
        config=INV85Config(
            enabled=True,
            eval_tail_exclude_sessions=10,
            exited_tail_buffer_sessions=5,
            min_cohort_obs=50,
        ),
    )
    assert report["passed"] is True


def test_w3c_sig_aud_2_and_5_zero_ipo_count_bias_bns_and_on_id() -> None:
    """`W3C-SIG-AUD-2` & `W3C-SIG-AUD-5`: full-history, IPO, & intermittent stocks have 0 bias."""
    t_len, n_assets = 75, 16
    days = np.arange(
        MODERN_RECENT_START_DAY + 10, MODERN_RECENT_START_DAY + 10 + t_len, dtype=np.int64
    )
    open_adj = np.empty((t_len, n_assets), dtype=np.float64)
    close_adj = np.empty((t_len, n_assets), dtype=np.float64)
    p = np.full((n_assets,), 50.0, dtype=np.float64)
    for t in range(t_len):
        sgn = 1.0 if (t % 2 == 0) else -1.0
        # Exact constant |r1| = 0.01 for BNS count-normalization check on assets 0..2
        o_t = p * np.exp(0.02)
        c_t = p * np.exp(sgn * 0.01)
        open_adj[t] = o_t
        close_adj[t] = c_t
        p = c_t
    # Assets 3..15: distinct daily (r_gap - r_oc) spreads so we test genuine rank ordering
    # without FP64 1-ULP exact-tie breaking! Asset 3 (75d) & Asset 4 (7d IPO) both have
    # spread +0.015, bracketed tightly by Asset 5 (+0.014) and Asset 6 (+0.016).
    spread_targets = np.linspace(-0.020, 0.040, n_assets - 3, dtype=np.float64)
    spread_targets[0] = 0.015  # Asset 3: full 75d
    spread_targets[1] = 0.015  # Asset 4: 7-day IPO (6 valid gaps, 7 valid o2c)
    spread_targets[2] = 0.014  # Asset 5: full 75d, strictly below 0.015
    spread_targets[3] = 0.016  # Asset 6: full 75d, strictly above 0.015
    p2 = np.full((n_assets - 3,), 50.0, dtype=np.float64)
    for t in range(t_len):
        o_t = p2 * np.exp(0.02)
        c_t = o_t * np.exp(0.02 - spread_targets)
        open_adj[t, 3:] = o_t
        close_adj[t, 3:] = c_t
        p2 = c_t

    high_adj = np.maximum(open_adj, close_adj) * 1.005
    low_adj = np.minimum(open_adj, close_adj) * 0.995
    dv = np.full((t_len, n_assets), 1e7, dtype=np.float64)
    act = np.ones((t_len, n_assets), dtype=bool)
    # Asset 0: full 75d; Asset 1: 12-day IPO; Asset 2: intermittent halts every 6th day
    act[: t_len - 13, 1] = False
    act[10 : t_len - 15 : 6, 2] = False
    # Asset 3: full 75d; Asset 4: 7-day IPO (6 valid gaps, 7 valid o2c)
    act[: t_len - 7, 4] = False

    res = extract_wave3c_symmetric_sector_and_signals(
        open_adj=open_adj,
        high_adj=high_adj,
        low_adj=low_adj,
        close_adj=close_adj,
        dollar_vol_raw=dv,
        active_mask=act,
        session_days=days,
    )
    # W3C-SIG-AUD-2: Exact BNS count-normalized parity across full / IPO / intermittent assets!
    expected_bns = 0.5 + 0.5 * math.tanh(math.log(2.0 / math.pi))
    for col_i in (0, 1, 2):
        got = float(res.company_type[-1, col_i, 8])
        assert abs(got - expected_bns) < 1e-5, (
            f"BNS count bias on asset {col_i}: {got} vs {expected_bns}"
        )

    # W3C-SIG-AUD-5: Both full 75d (asset 3) & 7d IPO (asset 4) rank strictly between
    # 0.014 (asset 5) & 0.016 (asset 6) — zero IPO raw-sum collapse!
    v_full = float(res.sym_cha_v2_extra[-1, 3, 10])
    v_ipo = float(res.sym_cha_v2_extra[-1, 4, 10])
    v_below = float(res.sym_cha_v2_extra[-1, 5, 10])
    v_above = float(res.sym_cha_v2_extra[-1, 6, 10])
    assert v_below < v_full < v_above
    assert v_below < v_ipo < v_above


def test_w3c_sig_aud_3_streaming_prototypes_b01_invariance_above_50k() -> None:
    """`W3C-SIG-AUD-3`: `fit_spherical_prototypes_train_only` is `B01` invariant at `M=60,000`."""
    rng = np.random.default_rng(1202)
    t_len, n_assets, dim = 300, 200, 16  # M = 60,000 > 50,000!
    coords = rng.standard_normal((t_len, n_assets, dim)).astype(np.float64)
    act = np.ones((t_len, n_assets), dtype=bool)
    days = np.arange(MODERN_RECENT_START_DAY, MODERN_RECENT_START_DAY + t_len, dtype=np.int64)
    perm = rng.permutation(n_assets)

    p1 = fit_spherical_prototypes_train_only(coords, act, days, g_clusters=16, n_iters=6, seed=42)
    p2 = fit_spherical_prototypes_train_only(
        coords[:, perm, :], act[:, perm], days, g_clusters=16, n_iters=6, seed=42
    )
    assert float(np.max(np.abs(p1 - p2))) < 1e-12


# ---------------------------------------------------------------------------
# 7. Round-3 Triple-Astra + `@verifier-neon` Regression Kill-Tests (`#756`)
# ---------------------------------------------------------------------------


class _SentinelNoMaterialize:
    """Raises immediately if `__array__` is accessed before fail-closed seals complete."""

    def __init__(self) -> None:
        self.accessed = False

    def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
        self.accessed = True
        raise RuntimeError("SENTINEL_ARRAY_MATERIALIZED_BEFORE_GUARD")


def test_p0_01_reserve_and_seal_fail_before_materialization() -> None:
    """`P0-01`: Reserve/Mode-B/Discovery/source seals fail BEFORE `__array__` materialization."""
    valid_days = np.arange(MODERN_RECENT_START_DAY, MODERN_RECENT_START_DAY + 10, dtype=np.int64)

    # 1) Sentinel NEVER touched on Mode-B, Discovery, Reserve, allowlist, or banned source
    for label, days_bad, src_bad, cfg in (
        (
            "mode_b",
            np.append(valid_days[:-1], MODE_B_EPOCH_DAY),
            None,
            Wave3CSignalBundleConfig(enforce_discovery_seal=False),
        ),
        (
            "discovery",
            np.append(valid_days[:-1], DEV_END_DAY + 1),
            None,
            Wave3CSignalBundleConfig(enforce_discovery_seal=True),
        ),
        (
            "reserve_start",
            np.array([MODERN_EARLY_END_DAY, RESERVE_2006_2009_START_DAY], dtype=np.int64),
            None,
            Wave3CSignalBundleConfig(enforce_discovery_seal=False),
        ),
        (
            "reserve_end",
            np.array([RESERVE_2006_2009_END_DAY, MODERN_RECENT_START_DAY], dtype=np.int64),
            None,
            Wave3CSignalBundleConfig(enforce_discovery_seal=False),
        ),
        (
            "calendar_allowlist_purge",
            np.array([MODERN_RECENT_END_DAY, 17153], dtype=np.int64),
            None,
            Wave3CSignalBundleConfig(enforce_calendar_allowlist=True),
        ),
        (
            "banned_source",
            valid_days,
            ["quantmind-dual-mask-csr"],
            Wave3CSignalBundleConfig(),
        ),
    ):
        sentinel = _SentinelNoMaterialize()
        with pytest.raises(SurvivorshipMissingnessLeakError):
            extract_wave3c_symmetric_sector_and_signals(
                open_adj=sentinel,  # type: ignore[arg-type]
                high_adj=sentinel,  # type: ignore[arg-type]
                low_adj=sentinel,  # type: ignore[arg-type]
                close_adj=sentinel,  # type: ignore[arg-type]
                dollar_vol_raw=sentinel,  # type: ignore[arg-type]
                active_mask=sentinel,  # type: ignore[arg-type]
                session_days=days_bad,
                source_names_audit=src_bad,
                config=cfg,
            )
        assert sentinel.accessed is False, f"Sentinel materialized before guard on {label}!"

    # 2) MultiEraCalendarConfig rejects modern_recent>17149, dev.role='train', dup IDs, >18627
    with pytest.raises(SurvivorshipMissingnessLeakError, match="CAL_STAGE2_INVASION"):
        MultiEraCalendarConfig(
            modern_recent=CalendarSegmentSpec(
                "modern_recent", MODERN_RECENT_START_DAY, MODERN_RECENT_END_DAY + 1, "train"
            )
        )
    with pytest.raises(SurvivorshipMissingnessLeakError, match="INVALID_SEGMENT_ROLE"):
        MultiEraCalendarConfig(dev=CalendarSegmentSpec("dev", DEV_START_DAY, DEV_END_DAY, "train"))
    with pytest.raises(ValueError, match="DUPLICATE_SEGMENT_ID"):
        MultiEraCalendarConfig(
            cal_rl=CalendarSegmentSpec("cal_stage2", CAL_RL_START_DAY, CAL_RL_END_DAY, "cal_rl")
        )
    with pytest.raises(SurvivorshipMissingnessLeakError, match="DISCOVERY_SEAL_BREACH"):
        MultiEraCalendarConfig(max_allowed_epoch_day=DEV_END_DAY + 1, enforce_discovery_seal=True)
    with pytest.raises(SurvivorshipMissingnessLeakError, match="DISCOVERY_SEAL_BREACH"):
        Wave3CSignalBundleConfig(max_allowed_epoch_day=DEV_END_DAY + 1, enforce_discovery_seal=True)

    # 3) fit_spherical_prototypes_train_only rejects Reserve & train_end_day>17149 pre-materialize,
    #    and excludes off-segment days 10956 (DS1) & 17152 (purge gap) identically!
    sent_proto = _SentinelNoMaterialize()
    with pytest.raises(SurvivorshipMissingnessLeakError, match="RESERVE_2006_2009_BREACH"):
        fit_spherical_prototypes_train_only(
            sent_proto,  # type: ignore[arg-type]
            sent_proto,  # type: ignore[arg-type]
            np.array([RESERVE_2006_2009_START_DAY], dtype=np.int64),
        )
    assert sent_proto.accessed is False

    with pytest.raises(SurvivorshipMissingnessLeakError, match="DISCOVERY_SEAL_BREACH"):
        fit_spherical_prototypes_train_only(
            sent_proto,  # type: ignore[arg-type]
            sent_proto,  # type: ignore[arg-type]
            np.array([MODERN_RECENT_START_DAY, DEV_END_DAY + 1], dtype=np.int64),
        )
    assert sent_proto.accessed is False

    with pytest.raises(SurvivorshipMissingnessLeakError, match="CAL_STAGE2_LEAK"):
        fit_spherical_prototypes_train_only(
            sent_proto,  # type: ignore[arg-type]
            sent_proto,  # type: ignore[arg-type]
            valid_days,
            train_end_day=17152,
        )
    assert sent_proto.accessed is False

    rng = np.random.default_rng(1301)
    days_mix = np.array(
        [DS1_MAX_EPOCH_DAY, MODERN_RECENT_START_DAY, MODERN_RECENT_START_DAY + 1, 17152],
        dtype=np.int64,
    )
    coords_a = rng.standard_normal((4, 32, 16)).astype(np.float32)
    coords_b = coords_a.copy()
    coords_b[0] = rng.standard_normal((32, 16)).astype(np.float32) * 100.0  # 10956 (DS1)
    coords_b[3] = rng.standard_normal((32, 16)).astype(np.float32) * 100.0  # 17152 (purge)
    act_mix = np.ones((4, 32), dtype=bool)
    p_a = fit_spherical_prototypes_train_only(coords_a, act_mix, days_mix, g_clusters=8, n_iters=5)
    p_b = fit_spherical_prototypes_train_only(coords_b, act_mix, days_mix, g_clusters=8, n_iters=5)
    assert_bitwise_equal(p_a, p_b, "Off-segment days 10956/17152 leaked into prototypes!")


def test_p0_02_source_guard_scalar_str_empty_and_aliases() -> None:
    """`P0-02`: Rejects scalar `str`/`bytes`, empty lists, 11 Astra aliases, & unapproved IDs."""
    # Scalar str / bytes must raise TypeError (not iterate characters!)
    with pytest.raises(TypeError):
        assert_no_banned_survivorship_sources("static_gics")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        assert_no_banned_survivorship_sources(b"quantmind_csr")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        assert_no_banned_survivorship_sources(
            ["panels/US/close_adj.npy"],
            exchange_values="AMEX",  # type: ignore[arg-type]
        )

    # Empty source_names fails closed when enabled=True
    with pytest.raises(SurvivorshipMissingnessLeakError, match="W3C_SOURCE_PROVENANCE_MISSING"):
        assert_no_banned_survivorship_sources([])

    # All Astra delimiter/case/alias bypasses rejected
    aliases = [
        "AMEX.csv",
        "exchange/AMEX/value",
        "raw_amex",
        "GICS_static",
        "sic_static",
        "quantmind-dual-mask-csr",
        "scaler-train.json",
        "us_2000_2023_rescued_fp32.parquet",
        "sector-taxonomy-v2",
        "company-tickers.json",
        "fund-compact.npy",
    ]
    for alias in aliases:
        with pytest.raises(SurvivorshipMissingnessLeakError, match="INV85_R2_BANNED_SOURCE_VETO"):
            assert_no_banned_survivorship_sources([alias])

    # Positive allowlist check + non-false-positive on words containing "sic" (e.g. "basic_ohlcv")
    ok_res = assert_no_banned_survivorship_sources(
        ["panels/US/basic_ohlcv.npy"],
        approved_source_ids=["panels/US/basic_ohlcv.npy"],
    )
    assert ok_res["passed"] is True
    with pytest.raises(SurvivorshipMissingnessLeakError, match="UNAPPROVED_SOURCE_ID"):
        assert_no_banned_survivorship_sources(
            ["panels/US/unknown_overlay.parquet"],
            approved_source_ids=["panels/US/open_adj.npy", "panels/US/close_adj.npy"],
        )


def test_p0_03_multi_horizon_contiguous_run_oracle() -> None:
    """`P0-03`: Horizons `1..252` match exact contiguous-run oracle (`0` false drops)."""
    # Build realistic weekday schedule across early, Reserve, recent, cal_stage2, cal_rl, dev
    # with an extra internal 45-day closure inside modern_recent to test internal >30d barrier!
    raw_cal = np.arange(MODERN_EARLY_START_DAY, DEV_END_DAY + 1, dtype=np.int64)
    # Keep weekdays (Mon..Fri: (d + 3) % 7 < 5 since 1970-01-01 was Thursday)
    weekdays = raw_cal[((raw_cal + 3) % 7) < 5]
    # Carve a 45-day internal discontinuity inside modern_recent (15500..15544)
    weekdays = weekdays[(weekdays < 15500) | (weekdays > 15544)]

    cfg = MultiEraCalendarConfig(policy="HISTORY_SHRUNK", gap_reset_days=30)
    for h_sess in (1, 5, 10, 21, 63, 126, 252):
        plan = segment_multi_era_calendar(
            weekdays, entry_lag=1, holding_sessions=h_sess, config=cfg
        )
        # Independent brute-force contiguous-run oracle over EVERY step in [t .. t + 1 + h_sess]
        t_len = int(weekdays.size)
        oracle = np.zeros((t_len,), dtype=bool)
        for t in range(t_len):
            if plan.roles[t] == "excluded":
                continue
            t_mat = t + 1 + h_sess
            if t_mat >= t_len:
                continue
            sid = plan.segment_ids[t]
            ok = True
            for u in range(t + 1, t_mat + 1):
                if plan.segment_ids[u] != sid or plan.roles[u] == "excluded":
                    ok = False
                    break
                if int(weekdays[u]) - int(weekdays[u - 1]) > 30:
                    ok = False
                    break
            oracle[t] = ok
        assert_bitwise_equal(
            plan.example_valid_mask, oracle, f"Multi-horizon mismatch at H={h_sess}!"
        )
        # Verify 21d..252d actually recover hundreds of valid modern_recent train sessions!
        assert int(np.sum(plan.train_indices.size)) > 500


def test_p0_04_tminus1_structural_mask_invariance_and_zero_inactive_rmt() -> None:
    """`P0-04`: `close_adj[-1, 0]=NaN` gives `0`-byte drift on `j != 0` & `0` inactive RMT rows."""
    panel = _make_synthetic_panel(
        t_len=95, n_assets=24, seed=1404, include_archetypes=False, with_delistings=True
    )
    panel_pert = {k: v.copy() for k, v in panel.items()}
    # Make asset 0 active on all sessions through T-2, then NaN on the final session T-1!
    panel["active_mask"][:, 0] = True
    panel_pert["active_mask"][:, 0] = True
    panel_pert["close_adj"][-1, 0] = np.nan

    r_base = extract_wave3c_symmetric_sector_and_signals(**panel)
    r_pert = extract_wave3c_symmetric_sector_and_signals(**panel_pert)

    # 1) EVERY structural tensor at t=-1 for ALL other assets j != 0 MUST have 0-byte drift!
    for field_name in (
        "b_macro",
        "u_rmt",
        "soft_clusters",
        "company_type",
        "exposures_6",
        "exposures_12",
        "rmt_loadings_5",
        "sector_key",
    ):
        a_base = getattr(r_base, field_name)[-1, 1:]
        a_pert = getattr(r_pert, field_name)[-1, 1:]
        assert_bitwise_equal(a_base, a_pert, f"Current-bar valid[t] leaked into {field_name}!")
        # And the NaN row 0 itself MUST emit exact 0.0!
        assert np.all(getattr(r_pert, field_name)[-1, 0] == 0.0), (
            f"Inactive row 0 non-zero in {field_name}!"
        )

    # 2) Prototypes must also have 0-byte drift!
    assert_bitwise_equal(r_base.prototypes_final, r_pert.prototypes_final, "Prototype leak!")

    # 3) ZERO non-zero inactive rows in `u_rmt` and `rmt_loadings_5` across delisted panel!
    inact_all = ~panel["active_mask"]
    assert np.any(inact_all)
    assert np.all(r_base.u_rmt[inact_all] == 0.0)
    assert np.all(r_base.rmt_loadings_5[inact_all] == 0.0)


def test_p0_05_canonical_uid_b01_degenerate_spectrum() -> None:
    """`P0-05`: Canonical `asset_ids` guarantees `0`-byte `B01` even on degenerate spectra."""
    t_len, n_assets = 85, 24
    days = np.arange(MODERN_RECENT_START_DAY, MODERN_RECENT_START_DAY + t_len, dtype=np.int64)
    # Build exact degenerate periodic clusters (multiple identical eigenvalues in Dual-Gram!)
    t_grid = np.arange(t_len, dtype=np.float64)[:, None]
    r_mat = np.zeros((t_len, n_assets), dtype=np.float64)
    for i in range(n_assets):
        grp = i % 4
        r_mat[:, i] = 0.015 * np.sin(0.35 * t_grid[:, 0] + grp * (math.pi / 4.0))
    close_adj = 50.0 * np.exp(np.cumsum(r_mat, axis=0))
    open_adj = close_adj * 0.999
    high_adj = close_adj * 1.005
    low_adj = open_adj * 0.995
    dv = np.full((t_len, n_assets), 1e7, dtype=np.float64)
    act = np.ones((t_len, n_assets), dtype=bool)
    aids = np.arange(1001, 1001 + n_assets, dtype=np.int64)
    perm = np.random.default_rng(1505).permutation(n_assets)
    inv_perm = np.argsort(perm)

    r_ref = extract_wave3c_symmetric_sector_and_signals(
        open_adj=open_adj,
        high_adj=high_adj,
        low_adj=low_adj,
        close_adj=close_adj,
        dollar_vol_raw=dv,
        active_mask=act,
        session_days=days,
        asset_ids=aids,
    )
    r_shuf = extract_wave3c_symmetric_sector_and_signals(
        open_adj=open_adj[:, perm],
        high_adj=high_adj[:, perm],
        low_adj=low_adj[:, perm],
        close_adj=close_adj[:, perm],
        dollar_vol_raw=dv[:, perm],
        active_mask=act[:, perm],
        session_days=days,
        asset_ids=aids[perm],
    )
    for field_name in (
        "b_macro",
        "u_rmt",
        "soft_clusters",
        "company_type",
        "exposures_6",
        "exposures_12",
        "rmt_loadings_5",
        "sector_key",
        "sym_cha_v2_extra",
        "charts_geom_8",
        "rel_cha",
        "rel_chb",
    ):
        assert_bitwise_equal(
            getattr(r_ref, field_name),
            getattr(r_shuf, field_name)[:, inv_perm, :],
            f"B01 canonical UID mismatch in {field_name}!",
        )
    assert_bitwise_equal(r_ref.prototypes_final, r_shuf.prototypes_final, "Prototypes B01 mismatch")

    # Duplicate asset_ids must fail closed on BOTH extractor AND prototype fitter!
    bad_aids = aids.copy()
    bad_aids[1] = bad_aids[0]
    with pytest.raises(ValueError, match="DUPLICATE_ASSET_IDS"):
        extract_wave3c_symmetric_sector_and_signals(
            open_adj=open_adj,
            high_adj=high_adj,
            low_adj=low_adj,
            close_adj=close_adj,
            dollar_vol_raw=dv,
            active_mask=act,
            session_days=days,
            asset_ids=bad_aids,
        )

    # Canonical `asset_ids` on `fit_spherical_prototypes_train_only`: 0-byte B01 + dup reject!
    rng_p = np.random.default_rng(1506)
    coords_p = rng_p.standard_normal((12, n_assets, 16)).astype(np.float64)
    act_p = np.ones((12, n_assets), dtype=bool)
    days_p = days[:12]
    pf_ref = fit_spherical_prototypes_train_only(
        coords_p, act_p, days_p, g_clusters=8, n_iters=6, seed=42, asset_ids=aids
    )
    pf_shuf = fit_spherical_prototypes_train_only(
        coords_p[:, perm, :],
        act_p[:, perm],
        days_p,
        g_clusters=8,
        n_iters=6,
        seed=42,
        asset_ids=aids[perm],
    )
    assert_bitwise_equal(pf_ref, pf_shuf, "fit_spherical_prototypes canonical UID mismatch!")
    with pytest.raises(ValueError, match="DUPLICATE_ASSET_IDS"):
        fit_spherical_prototypes_train_only(
            coords_p, act_p, days_p, g_clusters=8, n_iters=2, seed=42, asset_ids=bad_aids
        )


def test_p0_06_ratio_ffd_and_legendre_rebase_x2_exact() -> None:
    """`P0-06`: Identical trajectories under `x2` power-of-2 rebase give `0-byte` FFD & Legendre."""
    panel = _make_synthetic_panel(t_len=85, n_assets=16, seed=1606, include_archetypes=False)
    # Give assets 0 and 1 identical price trajectory, then rebase ONLY asset 1 by exact x2.0!
    for key in ("open_adj", "high_adj", "low_adj", "close_adj", "dollar_vol_raw"):
        panel[key][:, 1] = panel[key][:, 0]
    rebased = {k: v.copy() for k, v in panel.items()}
    for key in ("open_adj", "high_adj", "low_adj", "close_adj"):
        rebased[key][:, 1] *= 2.0
        rebased[key][:, 3] *= 8.0
        rebased[key][:, 5] *= 0.25

    r1 = extract_wave3c_symmetric_sector_and_signals(**panel)
    r2 = extract_wave3c_symmetric_sector_and_signals(**rebased)
    # FFD col 9, Kaufman ER col 12, and Legendre slope/curv cols 6, 7 are exact 0-byte identical!
    assert_bitwise_equal(
        r1.sym_cha_v2_extra[:, :, 9], r2.sym_cha_v2_extra[:, :, 9], "FFD x2 rebase"
    )
    assert_bitwise_equal(
        r1.sym_cha_v2_extra[:, :, 12], r2.sym_cha_v2_extra[:, :, 12], "Kaufman x2 rebase"
    )
    assert_bitwise_equal(r1.charts_geom_8[:, :, 6:8], r2.charts_geom_8[:, :, 6:8], "Legendre x2")
    # Asset 0 and its x2-rebased clone asset 1 tie bit-for-bit on FFD & Legendre!
    assert_bitwise_equal(
        r2.sym_cha_v2_extra[-1, 0:1, 9], r2.sym_cha_v2_extra[-1, 1:2, 9], "FFD tie"
    )
    assert_bitwise_equal(r2.charts_geom_8[-1, 0:1, 6:8], r2.charts_geom_8[-1, 1:2, 6:8], "Leg tie")


def test_p0_07_cmf_zero_vol_and_levy_empty_window_zero_ghosts() -> None:
    """`P0-07`: 5 zero-vol sessions emit `0` CMF; 21 zero-increment sessions emit `0` A18 ghosts!"""
    # 1) Direct SlidingLevyAreaFP64: huge increments then 21 zero-increment steps -> exact 0.0!
    rng = np.random.default_rng(1707)
    n_lev = 64
    tracker = SlidingLevyAreaFP64(window=21, n_assets=n_lev, refresh_every=256)
    ok_all = np.ones((n_lev,), dtype=bool)
    for _ in range(30):
        tracker.push(rng.normal(0.0, 5.0, size=n_lev), rng.normal(0.0, 5.0, size=n_lev), ok_all)
    zeros = np.zeros((n_lev,), dtype=np.float64)
    for _ in range(21):
        area_z, _ = tracker.push(zeros, zeros, ok_all)
    assert np.all(area_z == 0.0)

    # 2) Full extractor: 35 noisy sessions then 25 flat zero-vol/zero-shock sessions -> ZERO ghosts!
    panel = _make_synthetic_panel(t_len=60, n_assets=32, seed=1708, include_archetypes=False)
    for t in range(35, 60):
        panel["open_adj"][t] = panel["close_adj"][34]
        panel["high_adj"][t] = panel["close_adj"][34]
        panel["low_adj"][t] = panel["close_adj"][34]
        panel["close_adj"][t] = panel["close_adj"][34]
        panel["dollar_vol_raw"][t] = 0.0
        panel["macro_factors_t8"][t] = 0.0
    res_exo = extract_wave3c_symmetric_sector_and_signals(**panel)
    panel_endog = {k: v for k, v in panel.items() if k != "macro_factors_t8"}
    res_endog = extract_wave3c_symmetric_sector_and_signals(**panel_endog)
    for res in (res_exo, res_endog):
        # CMF col 2 at t=59 (25 consecutive zero-vol sessions) MUST be exact 0.0!
        assert np.all(res.sym_cha_v2_extra[-1, :, 2] == 0.0)
        # A18 col 6 at t=59 (25 consecutive zero-increment sessions) MUST be exact 0.0!
        assert np.all(res.rel_cha[-1, :, 6] == 0.0)


def test_p0_08_loo_exclusive_sum_singletons_and_endogenous_zero_self_bleed() -> None:
    """`P0-08`: `1e-14` weight `0-bit` LOO, singleton masking, & endogenous `d(LOO_i)/d(r_i)==0`."""
    # 1) Cancellation check: self weight 1.0 vs peer weight 1e-14 -> exact 0-bit invariance!
    ret = np.array([0.0, 0.023], dtype=np.float64)
    soft_p = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    lw = np.array([1.0, 1e-14], dtype=np.float64)
    vm = np.array([True, True], dtype=bool)
    out0, ok0 = compute_loo_soft_cluster_spillover_fp64(ret, soft_p, lw, vm, return_peer_ok=True)
    assert bool(ok0[0]) is True
    assert abs(float(out0[0]) - 0.023) < 1e-15

    ret_huge = np.array([1e6, 0.023], dtype=np.float64)
    out1, ok1 = compute_loo_soft_cluster_spillover_fp64(
        ret_huge, soft_p, lw, vm, return_peer_ok=True
    )
    assert_bitwise_equal(out0[0:1], out1[0:1], "Exclusive-sum LOO self-bleed at 1e-14 weight!")
    assert bool(ok1[0]) is True

    # 2) Partial simplex [0.9, 0.1] where cluster 0 has NO peers & cluster 1 mean = 0.03
    ret_ps = np.array([0.05, 0.03, 0.03], dtype=np.float64)
    p_ps = np.array([[0.9, 0.1], [0.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    lw_ps = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    vm_ps = np.array([True, True, True], dtype=bool)
    out_ps, ok_ps = compute_loo_soft_cluster_spillover_fp64(
        ret_ps, p_ps, lw_ps, vm_ps, return_peer_ok=True
    )
    assert bool(ok_ps[0]) is True
    assert abs(float(out_ps[0]) - 0.03) < 1e-15

    # 3) Singleton cluster & 1-asset panel -> peer_ok == False and exact 0.0 emitted rel_cha!
    p_sing = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    out_s, ok_s = compute_loo_soft_cluster_spillover_fp64(
        ret_ps, p_sing, lw_ps, vm_ps, return_peer_ok=True
    )
    assert bool(ok_s[0]) is False
    assert float(out_s[0]) == 0.0

    panel_1 = _make_synthetic_panel(t_len=35, n_assets=1, seed=1808, include_archetypes=False)
    r_1 = extract_wave3c_symmetric_sector_and_signals(**panel_1)
    assert np.all(r_1.rel_cha == 0.0)

    # 4) Endogenous 8-factor LOO spillover: perturbing asset i0 return by +0.10 causes 0-bit shift!
    rng = np.random.default_rng(1809)
    n_e, g_e = 64, 8
    r_ok = np.ones((n_e,), dtype=bool)
    r1_base = rng.normal(0.0, 0.02, size=n_e)
    r_oc = rng.normal(0.0, 0.015, size=n_e)
    r_gap = r1_base - r_oc
    w_sq = rng.uniform(100.0, 5000.0, size=n_e)
    low_v = np.arange(n_e) < (n_e // 2)
    hi_v = ~low_v
    sml_m = (np.arange(n_e) % 2) == 0
    big_m = ~sml_m
    val_m = (np.arange(n_e) % 3) == 0
    gro_m = ~val_m
    b_eff = rng.normal(0.0, 0.02, size=(n_e, 8))
    b_eff[:, 0] = rng.uniform(0.5, 1.5, size=n_e)
    f_rms = np.full((8,), 0.01, dtype=np.float64)
    p_raw = rng.uniform(0.01, 1.0, size=(n_e, g_e))
    p_mat = p_raw / np.sum(p_raw, axis=1, keepdims=True)
    lw_e = rng.uniform(0.2, 1.5, size=n_e)
    zeros_e = np.zeros((n_e,), dtype=np.float64)

    f_loo_0 = w3c_sig._compute_endogenous_loo_factors_fp64(
        r_ok, r1_base, r_oc, r_gap, w_sq, low_v, hi_v, sml_m, big_m, val_m, gro_m
    )
    f_std_0 = np.clip(f_loo_0 / f_rms[None, :], -6.0, 6.0)
    loo_0, pk_0 = w3c_sig._compute_endogenous_loo_spillover_fp64(
        zeros_e, r1_base, b_eff, f_std_0, p_mat, lw_e, r_ok
    )

    for i0 in (0, 17, 63):
        r1_p = r1_base.copy()
        r_oc_p = r_oc.copy()
        r1_p[i0] += 0.10
        r_oc_p[i0] += 0.10
        f_loo_p = w3c_sig._compute_endogenous_loo_factors_fp64(
            r_ok, r1_p, r_oc_p, r_gap, w_sq, low_v, hi_v, sml_m, big_m, val_m, gro_m
        )
        f_std_p = np.clip(f_loo_p / f_rms[None, :], -6.0, 6.0)
        loo_p, pk_p = w3c_sig._compute_endogenous_loo_spillover_fp64(
            zeros_e, r1_p, b_eff, f_std_p, p_mat, lw_e, r_ok
        )
        assert bool(pk_0[i0]) and bool(pk_p[i0])
        assert_bitwise_equal(
            loo_0[i0 : i0 + 1],
            loo_p[i0 : i0 + 1],
            f"Endogenous LOO self-bleed detected on asset {i0}!",
        )


def test_p0_09_amihud_toggle_zero_bleed_to_cha_v2() -> None:
    """`P0-09`: Toggling `enable_size_resid_amihud` mutates ONLY `amihud_21d_size_resid`."""
    panel = _make_synthetic_panel(t_len=70, n_assets=24, seed=1909, include_archetypes=False)
    r_on = extract_wave3c_symmetric_sector_and_signals(
        **panel, config=Wave3CSignalBundleConfig(enable_size_resid_amihud=True)
    )
    r_off = extract_wave3c_symmetric_sector_and_signals(
        **panel, config=Wave3CSignalBundleConfig(enable_size_resid_amihud=False)
    )
    # `amihud_21d_size_resid` export itself genuinely differs between raw vs residualized
    assert float(np.max(np.abs(r_on.amihud_21d_size_resid - r_off.amihud_21d_size_resid))) > 1e-3
    # Every other tensor — especially `sym_cha_v2_extra` col 7 (A7) — is 0-byte identical!
    for field_name in (
        "b_macro",
        "u_rmt",
        "soft_clusters",
        "company_type",
        "exposures_6",
        "exposures_12",
        "rmt_loadings_5",
        "sector_key",
        "sym_cha_v2_extra",
        "charts_geom_8",
        "charts_mod_mask",
        "rel_cha",
        "rel_chb",
    ):
        assert_bitwise_equal(
            getattr(r_on, field_name),
            getattr(r_off, field_name),
            f"enable_size_resid_amihud bled into {field_name}!",
        )


def test_p1_01_02_04_05_06_11_14_numeric_and_tail_guards() -> None:
    """Folded `P1-01/02/04/05/06/07b/08b/09b/11/14`: numeric hygiene, tail wall, JL, masks, FFT."""
    # P1-01: Pure unexplainable 1e-5 noise -> ct_factor_r2_63d MUST stay ~0.0 (NOT 0.98984!)
    rng = np.random.default_rng(2001)
    t_n, n_n = 70, 12
    days_n = np.arange(MODERN_RECENT_START_DAY, MODERN_RECENT_START_DAY + t_n, dtype=np.int64)
    r_tiny = rng.normal(0.0, 1e-5, size=(t_n, n_n))
    cl_tiny = 100.0 * np.exp(np.cumsum(r_tiny, axis=0))
    op_tiny = cl_tiny * np.exp(-0.5 * r_tiny)
    hi_tiny = np.maximum(op_tiny, cl_tiny) * (1.0 + 1e-6)
    lo_tiny = np.minimum(op_tiny, cl_tiny) * (1.0 - 1e-6)
    dv_tiny = np.full((t_n, n_n), 1e7, dtype=np.float64)
    act_tiny = np.ones((t_n, n_n), dtype=bool)
    macro_indep = rng.normal(0.0, 0.01, size=(t_n, 8))
    r_tiny_res = extract_wave3c_symmetric_sector_and_signals(
        open_adj=op_tiny,
        high_adj=hi_tiny,
        low_adj=lo_tiny,
        close_adj=cl_tiny,
        dollar_vol_raw=dv_tiny,
        active_mask=act_tiny,
        session_days=days_n,
        macro_factors_t8=macro_indep,
    )
    assert float(np.max(r_tiny_res.company_type[-1, :, 0])) < 0.25

    # P1-02: `np.arcsinh(z_raw)` gives 14,500/14,500 distinct FP32 tail values @ N=15k + 0-ULP!
    n_big = 15_000
    log_adv_big = np.linspace(2.0, 22.0, n_big, dtype=np.float64)
    ref_vals = log_adv_big[-500:]
    med_r = float(np.median(ref_vals))
    q25, q75 = np.percentile(ref_vals, [25.0, 75.0])
    sc_r = max(float(q75 - q25) / 1.3489795003921634, float(np.std(ref_vals)), 0.25)
    c3_big = np.arcsinh((log_adv_big - med_r) / sc_r).astype(np.float32)
    assert np.unique(c3_big[:-500]).size == 14_500
    # Top-500 invariance when tail is removed
    c3_top500_only = np.arcsinh((ref_vals - med_r) / sc_r).astype(np.float32)
    assert_bitwise_equal(c3_big[-500:], c3_top500_only, "Top-500 asinh invariance!")

    # P1-04: FFT spectral entropy excludes DC (`log(16)` -> impulse reaches 1.0)
    #        and missing return in 32d window is masked out cleanly!
    t_f, n_f = 40, 8
    days_f = np.arange(MODERN_RECENT_START_DAY, MODERN_RECENT_START_DAY + t_f, dtype=np.int64)
    r_f = rng.normal(0.0, 0.01, size=(t_f, n_f))
    # Asset 0: exact impulse inside trailing 32 returns -> flat non-DC PSD -> raw entropy = 1.0!
    r_f[8:, 0] = 0.0
    r_f[20, 0] = 0.05
    # Asset 1: pure cosine -> raw entropy = 0.0 (lowest!)
    r_f[8:, 1] = 0.02 * np.cos(2.0 * math.pi * 4.0 * np.arange(32) / 32.0)
    cl_f = 50.0 * np.exp(np.cumsum(r_f, axis=0))
    op_f = cl_f * 0.999
    hi_f = cl_f * 1.002
    lo_f = op_f * 0.998
    act_f = np.ones((t_f, n_f), dtype=bool)
    act_f[15, 2] = (
        False  # Halt inside 32d window -> asset 2 MUST NOT get valid FFT or ER10 if within 10d
    )
    act_f[35, 3] = False  # Halt inside 10d Kaufman window -> asset 3 ER10 masked!
    r_fft = extract_wave3c_symmetric_sector_and_signals(
        open_adj=op_f,
        high_adj=hi_f,
        low_adj=lo_f,
        close_adj=cl_f,
        dollar_vol_raw=np.full((t_f, n_f), 1e7),
        active_mask=act_f,
        session_days=days_f,
    )
    # Asset 0 (impulse, entropy=1.0) ranks strictly highest; asset 1 (cosine, entropy=0.0) lowest;
    # asset 2 (halted inside 32d) gets neutral 0.0!
    assert float(r_fft.sym_cha_v2_extra[-1, 0, 13]) > float(r_fft.sym_cha_v2_extra[-1, 1, 13])
    assert float(r_fft.sym_cha_v2_extra[-1, 2, 13]) == 0.0
    assert float(r_fft.sym_cha_v2_extra[-1, 3, 12]) == 0.0

    # P1-05: NaN config parameters and NaN/zero-norm frozen_prototypes rejected fail-closed!
    with pytest.raises(ValueError):
        SCRV15Config(cluster_temp=float("nan"))
    with pytest.raises(ValueError):
        SCRV15Config(prototype_online_lr=float("inf"))
    with pytest.raises(ValueError):
        Wave3CSignalBundleConfig(blom_alpha=float("nan"))
    panel_s = _make_synthetic_panel(t_len=10, n_assets=8, include_archetypes=False)
    bad_protos = np.ones((16, 16), dtype=np.float64)
    bad_protos[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        extract_wave3c_symmetric_sector_and_signals(**panel_s, frozen_prototypes=bad_protos)
    zero_protos = np.ones((16, 16), dtype=np.float64)
    zero_protos[3] = 0.0
    with pytest.raises(ValueError, match="positive L2 norm"):
        extract_wave3c_symmetric_sector_and_signals(**panel_s, frozen_prototypes=zero_protos)

    # P1-06: k_rmt in {3, 4, 5} (where concept_dim < sector_key_dim=16) succeeds cleanly!
    for k_r in (3, 4, 5):
        r_kr = extract_wave3c_symmetric_sector_and_signals(
            **panel_s,
            config=Wave3CSignalBundleConfig(scr=SCRV15Config(k_rmt=k_r, sector_key_dim=16)),
        )
        assert r_kr.sector_key.shape == (10, 8, 16)
        assert np.all(np.isfinite(r_kr.sector_key))

    # P1-09b: DS1 cap with ratio * n2 < 1 returns 0 selected & rejects duplicate days
    ds1_small = np.array([-5000, -4000, -3000], dtype=np.int64)
    p_cap0 = plan_ds1_stratified_ssl_epoch(ds1_small, n_ds2=1, max_ds1_to_ds2_step_ratio=0.5)
    assert p_cap0.n_ds1_selected == 0
    assert p_cap0.ds1_to_ds2_step_ratio <= 0.5
    with pytest.raises(ValueError, match="strictly increasing"):
        plan_ds1_stratified_ssl_epoch(np.array([-5000, -5000, -3000], dtype=np.int64), n_ds2=10)

    # P1-11: CS-SSA landmarks per-feature finite denominator handles partial NaNs unbiasedly!
    x_part = np.array([[2.0, 10.0], [4.0, np.nan], [6.0, 20.0]], dtype=np.float64)
    p_eq = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    lm_part = compute_zero_sync_cssa_landmarks_fp64(
        x_part, p_eq, np.array([True, True, True]), n_landmarks=2
    )
    assert abs(float(lm_part[0, 0]) - 4.0) < 1e-12
    assert abs(float(lm_part[0, 1]) - 15.0) < 1e-12  # (10 + 20) / 2 == 15 (NOT 30/3 == 10!)

    # P1-14: Non-boolean float active_mask with NaN or 2.0 raises ValueError (no NaN->True!)
    bad_mask_nan = panel_s["active_mask"].astype(np.float64)
    bad_mask_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        extract_wave3c_symmetric_sector_and_signals(**{**panel_s, "active_mask": bad_mask_nan})
    bad_mask_int = panel_s["active_mask"].astype(np.int64)
    bad_mask_int[0, 0] = 2
    with pytest.raises(ValueError, match="\\{0, 1\\}"):
        extract_wave3c_symmetric_sector_and_signals(**{**panel_s, "active_mask": bad_mask_int})


def test_p1_12_13_partial_off_zero_wasted_loo_and_fp32_streaming_prototypes() -> None:
    """`P1-12` & `P1-13`: Relational OFF calls `0` LOO ops; FP32 fit avoids full FP64 copy."""
    panel = _make_synthetic_panel(t_len=40, n_assets=20, seed=2112, include_archetypes=False)

    # P1-12: With enable_relational_a16_a17=False & enable_sym_cha_v2=False, ZERO LOO & FFD calls!
    with (
        mock.patch.object(
            w3c_sig,
            "compute_loo_soft_cluster_spillover_fp64",
            side_effect=AssertionError("LOO called when relational OFF!"),
        ),
        mock.patch.object(
            w3c_sig,
            "compute_centered_ffd_weights_fp64",
            side_effect=AssertionError("FFD called when Sym-ChA-v2 OFF!"),
        ),
    ):
        res_off = extract_wave3c_symmetric_sector_and_signals(
            **panel,
            config=Wave3CSignalBundleConfig(
                enable_sym_cha_v2=False,
                enable_relational_a16_a17=False,
                enable_chb_contagion_2=False,
            ),
        )
    assert res_off.rel_cha.shape == (40, 20, 0)
    assert res_off.sym_cha_v2_extra.shape == (40, 20, 0)

    # P1-13: FP32 coords panel (~32 MiB; 64 MiB if full FP64 copy!) streams in < 12 MiB!
    rng = np.random.default_rng(2113)
    t_s, n_s, dim_s = 100, 5000, 16  # 32 MB FP32 (64 MB if full FP64 copy!)
    coords_fp32 = rng.standard_normal((t_s, n_s, dim_s)).astype(np.float32)
    act_fp32 = np.ones((t_s, n_s), dtype=bool)
    days_fp32 = np.arange(MODERN_RECENT_START_DAY, MODERN_RECENT_START_DAY + t_s, dtype=np.int64)

    tracemalloc.start()
    try:
        protos_fp32 = fit_spherical_prototypes_train_only(
            coords_fp32, act_fp32, days_fp32, g_clusters=16, n_iters=2, seed=42
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert protos_fp32.shape == (16, 16)
    assert np.all(np.isfinite(protos_fp32))
    assert np.allclose(np.linalg.norm(protos_fp32, axis=1), 1.0, rtol=0.0, atol=1e-12)
    # Full FP64 copy would exceed 64 MiB; single-session FP64 streaming stays well under 12 MiB!
    assert peak_bytes < 12 * 1024 * 1024, f"Unexpected FP64 full-panel copy: peak={peak_bytes} B"


# ---------------------------------------------------------------------------
# 10. Round-4 Astra Team #2 Turn 03 Surgical Closure Regression Tests
# ---------------------------------------------------------------------------


def test_p0_01_r3_unconditional_eval_seal_disabled_calendar_proto_cap_and_uid_dtype() -> None:
    """`P0-01-R3` & `P0-05`: Unconditional EVAL seal, disabled-calendar Reserve/allowlist guards,
    Discovery online prototype cap `<= 17149`, and strict integer `asset_ids` validation.
    """
    valid_days = np.arange(MODERN_RECENT_START_DAY, MODERN_RECENT_START_DAY + 6, dtype=np.int64)

    # 1) EVAL days (18628, 19722) MUST fail BEFORE sentinel materialization even with
    #    `enforce_discovery_seal=False` in BOTH extract_panel & fit_spherical_prototypes_train_only!
    for eval_day in (DEV_END_DAY + 1, MODE_B_EPOCH_DAY - 1):
        days_eval = np.append(valid_days[:-1], eval_day)
        sent_ex = _SentinelNoMaterialize()
        with pytest.raises(SurvivorshipMissingnessLeakError, match="DISCOVERY_SEAL_BREACH"):
            extract_wave3c_symmetric_sector_and_signals(
                open_adj=sent_ex,  # type: ignore[arg-type]
                high_adj=sent_ex,  # type: ignore[arg-type]
                low_adj=sent_ex,  # type: ignore[arg-type]
                close_adj=sent_ex,  # type: ignore[arg-type]
                dollar_vol_raw=sent_ex,  # type: ignore[arg-type]
                active_mask=sent_ex,  # type: ignore[arg-type]
                session_days=days_eval,
                config=Wave3CSignalBundleConfig(enforce_discovery_seal=False),
            )
        assert sent_ex.accessed is False, f"extract_panel touched sentinel on EVAL day {eval_day}"

        sent_fit = _SentinelNoMaterialize()
        with pytest.raises(SurvivorshipMissingnessLeakError, match="DISCOVERY_SEAL_BREACH"):
            fit_spherical_prototypes_train_only(
                sent_fit,  # type: ignore[arg-type]
                sent_fit,  # type: ignore[arg-type]
                days_eval,
                enforce_discovery_seal=False,
            )
        assert sent_fit.accessed is False, f"fitter touched sentinel on EVAL day {eval_day}"

        with pytest.raises(SurvivorshipMissingnessLeakError, match="DISCOVERY_SEAL_BREACH"):
            segment_multi_era_calendar(
                days_eval, config=MultiEraCalendarConfig(enforce_discovery_seal=False)
            )

    # Config constructors also enforce Discovery seal unconditionally
    with pytest.raises(SurvivorshipMissingnessLeakError, match="DISCOVERY_SEAL_BREACH"):
        MultiEraCalendarConfig(max_allowed_epoch_day=DEV_END_DAY + 1, enforce_discovery_seal=False)
    with pytest.raises(SurvivorshipMissingnessLeakError, match="DISCOVERY_SEAL_BREACH"):
        Wave3CSignalBundleConfig(
            max_allowed_epoch_day=DEV_END_DAY + 1, enforce_discovery_seal=False
        )
    with pytest.raises(SurvivorshipMissingnessLeakError, match="DISCOVERY_SEAL_BREACH"):
        SCRV15Config(prototype_fit_end_day=DEV_END_DAY + 1)

    # 2) Disabled calendar (`enabled=False`) MUST reject Reserve days (13149..14609)
    with pytest.raises(SurvivorshipMissingnessLeakError, match="RESERVE_2006_2009_BREACH"):
        segment_multi_era_calendar(
            np.array([13148, 13149, 14610, 17533], dtype=np.int64),
            config=MultiEraCalendarConfig(enabled=False),
        )

    # 3) `enforce_calendar_allowlist=True` + `calendar.enabled=False` rejects pre-materialization
    cfg_bad_cal = Wave3CSignalBundleConfig(
        enforce_calendar_allowlist=True,
        calendar=MultiEraCalendarConfig(enabled=False),
    )
    for bad_days in (
        np.array([MODERN_RECENT_END_DAY, 17153], dtype=np.int64),
        np.empty((0,), dtype=np.int64),
    ):
        sent_cal = _SentinelNoMaterialize()
        with pytest.raises(ValueError, match="CALENDAR_ALLOWLIST_DISABLED"):
            extract_wave3c_symmetric_sector_and_signals(
                open_adj=sent_cal,  # type: ignore[arg-type]
                high_adj=sent_cal,  # type: ignore[arg-type]
                low_adj=sent_cal,  # type: ignore[arg-type]
                close_adj=sent_cal,  # type: ignore[arg-type]
                dollar_vol_raw=sent_cal,  # type: ignore[arg-type]
                active_mask=sent_cal,  # type: ignore[arg-type]
                session_days=bad_days,
                config=cfg_bad_cal,
            )
        assert sent_cal.accessed is False

    # 4) Discovery online prototype updates MUST freeze strictly at `<= 17149` even when
    #    `prototype_fit_end_day=None` or `prototype_fit_end_day=17335`!
    panel_cal = _make_synthetic_panel(
        t_len=90,
        n_assets=24,
        seed=2401,
        start_day=MODERN_RECENT_END_DAY - 70,
        include_archetypes=False,
    )
    assert int(panel_cal["session_days"][-1]) > CAL_STAGE2_START_DAY
    r_17149 = extract_wave3c_symmetric_sector_and_signals(
        **panel_cal,
        config=Wave3CSignalBundleConfig(scr=SCRV15Config(prototype_fit_end_day=17149)),
    )
    r_none = extract_wave3c_symmetric_sector_and_signals(
        **panel_cal,
        config=Wave3CSignalBundleConfig(scr=SCRV15Config(prototype_fit_end_day=None)),
    )
    r_17335 = extract_wave3c_symmetric_sector_and_signals(
        **panel_cal,
        config=Wave3CSignalBundleConfig(scr=SCRV15Config(prototype_fit_end_day=17335)),
    )
    assert_bitwise_equal(r_17149.prototypes_final, r_none.prototypes_final, "proto cap None")
    assert_bitwise_equal(r_17149.prototypes_final, r_17335.prototypes_final, "proto cap 17335")

    # 5) `P0-05` integer `asset_ids` dtype guard (reject float/object/complex/bool; admit UID 0!)
    small = _make_synthetic_panel(t_len=6, n_assets=2, seed=2402, include_archetypes=False)
    for bad_aids in (
        [1.2, 2.1],
        np.array([np.nan, np.nan], dtype=object),
        np.array([1.0 + 0.0j, 2.0 + 0.0j]),
        [True, False],
    ):
        with pytest.raises(ValueError, match="asset_ids must be integer dtype"):
            extract_wave3c_symmetric_sector_and_signals(**small, asset_ids=bad_aids)  # type: ignore[arg-type]
    r_uid0 = extract_wave3c_symmetric_sector_and_signals(
        **small, asset_ids=np.array([0, 1], dtype=np.int64)
    )
    assert r_uid0.n_assets == 2


def test_p0_06_r3_nonbinary_x3_rebase_zero_byte_and_inv85_r2_pass() -> None:
    """`P0-06-R3`: Non-chaining `_rank_input` preserves monotone ramps, cures `x3` non-binary
    rebase to `0-byte` across all 14 tensors (both `full_n` & `protected_ref`), and passes
    canonical `INV-85-R2` (`AUC = 0.5000`, `ba_mode_gap = 0.0`)!
    """
    # 1) Non-chaining & overflow-safe `_rank_input` unit invariants
    ramp = np.linspace(0.0, 1e-9, 2000, dtype=np.float64)
    ramp_out = w3c_sig._rank_input(ramp)
    assert int(np.unique(ramp_out).size) == 2000, "Non-chaining guard failed: ramp collapsed!"
    near_pair = np.array([1.0, 1.0 + 5e-14, 2.0, -1e308, 1e308], dtype=np.float64)
    near_out = w3c_sig._rank_input(near_pair)
    assert near_out[0] == near_out[1]
    assert near_out[2] == 2.0

    # 2) Astra Counterexample 1: T=85, N=16, seed=1606, clone col 1 = col 0, rebase col 1 *= 3.0
    panel = _make_synthetic_panel(t_len=85, n_assets=16, seed=1606, include_archetypes=False)
    for key in ("open_adj", "high_adj", "low_adj", "close_adj", "dollar_vol_raw"):
        panel[key][:, 1] = panel[key][:, 0]
    rebased = {k: v.copy() for k, v in panel.items()}
    for key in ("open_adj", "high_adj", "low_adj", "close_adj"):
        rebased[key][:, 1] *= 3.0
        rebased[key][:, 3] *= 7.0
        rebased[key][:, 5] /= 3.0

    all_tensor_fields = (
        "b_macro",
        "u_rmt",
        "soft_clusters",
        "company_type",
        "exposures_6",
        "exposures_12",
        "rmt_loadings_5",
        "sector_key",
        "sym_cha_v2_extra",
        "charts_geom_8",
        "charts_mod_mask",
        "amihud_21d_size_resid",
        "rel_cha",
        "rel_chb",
    )
    for mode in ("full_n", "protected_ref"):
        cfg = Wave3CSignalBundleConfig(blom_mode_cha_v2=mode)
        r1 = extract_wave3c_symmetric_sector_and_signals(**panel, config=cfg)
        r2 = extract_wave3c_symmetric_sector_and_signals(**rebased, config=cfg)
        for fname in all_tensor_fields:
            assert_bitwise_equal(
                getattr(r1, fname),
                getattr(r2, fname),
                f"x3/x7 rebase drift in {fname} ({mode})",
            )

    # 3) Astra Counterexample 2: Canonical `INV-85-R2` on paired Top-64 cohorts with `x3` rebase
    rng = np.random.default_rng(57)
    t_len, n_assets = 192, 64
    base_c = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=t_len)))
    base_o = base_c * np.exp(rng.normal(0.0, 0.01, size=t_len))
    base_h = np.maximum(base_c, base_o) * 1.01
    base_l = np.minimum(base_c, base_o) * 0.99
    ref_c = 12.0 * np.exp(np.cumsum(rng.normal(0.001, 0.015, size=t_len)))
    ref_o = ref_c * np.exp(rng.normal(0.0, 0.01, size=t_len))
    ref_h = np.maximum(ref_c, ref_o) * 1.012
    ref_l = np.minimum(ref_c, ref_o) * 0.988

    op = np.broadcast_to(base_o[:, None], (t_len, n_assets)).copy()
    hi = np.broadcast_to(base_h[:, None], (t_len, n_assets)).copy()
    lo = np.broadcast_to(base_l[:, None], (t_len, n_assets)).copy()
    cl = np.broadcast_to(base_c[:, None], (t_len, n_assets)).copy()
    for ref_col in (31, 63):
        op[:, ref_col] = ref_o
        hi[:, ref_col] = ref_h
        lo[:, ref_col] = ref_l
        cl[:, ref_col] = ref_c
    dv = np.full((t_len, n_assets), 5_000_000.0, dtype=np.float64)
    act = np.ones((t_len, n_assets), dtype=bool)
    days = np.arange(MODERN_RECENT_START_DAY, MODERN_RECENT_START_DAY + t_len, dtype=np.int64)
    aids = np.arange(1, n_assets + 1, dtype=np.int64)

    r_orig = extract_wave3c_symmetric_sector_and_signals(
        open_adj=op,
        high_adj=hi,
        low_adj=lo,
        close_adj=cl,
        dollar_vol_raw=dv,
        active_mask=act,
        session_days=days,
        asset_ids=aids,
    )
    r_x3 = extract_wave3c_symmetric_sector_and_signals(
        open_adj=np.hstack([op[:, :32] * 3.0, op[:, 32:]]),
        high_adj=np.hstack([hi[:, :32] * 3.0, hi[:, 32:]]),
        low_adj=np.hstack([lo[:, :32] * 3.0, lo[:, 32:]]),
        close_adj=np.hstack([cl[:, :32] * 3.0, cl[:, 32:]]),
        dollar_vol_raw=dv,
        active_mask=act,
        session_days=days,
        asset_ids=aids,
    )
    for fname in all_tensor_fields:
        assert_bitwise_equal(
            getattr(r_orig, fname), getattr(r_x3, fname), f"Top-64 x3 cohort drift in {fname}"
        )

    rep_x3 = assert_zero_survivorship_missingness_leak(
        {
            "sym_cha_v2": r_x3.sym_cha_v2_extra,
            "charts_geom_8": r_x3.charts_geom_8,
            "rel_cha": r_x3.rel_cha,
        },
        act,
        days,
        asset_ids=aids,
        base_ticker_cutoff_uid=32,
        config=INV85Config(
            enabled=True,
            eval_tail_exclude_sessions=0,
            exited_tail_buffer_sessions=0,
            min_cohort_obs=20,
        ),
    )
    assert rep_x3["passed"] is True
    assert abs(float(rep_x3["max_observed_base_added_auc"]) - 0.5) < 1e-6
    assert float(rep_x3["max_observed_mode_gap"]) < 1e-6


def test_p0_07_r3_constant_adv_a6_zero_and_collinear_a18_zero_ghosts() -> None:
    """`P0-07-R3`: Constant positive `$10M` ADV emits `0/64` ghost `A6` ranks, zero ADV emits `0`,
    and 21 collinear `(1, 1)` increments emit exact `0.0` `A18` Levy Area!
    """
    # 1) Constant positive `$10M` ADV over 22 sessions -> exact 0.0 on A6 (`col 6`)!
    panel_10m = _make_synthetic_panel(t_len=110, n_assets=64, seed=404, include_archetypes=False)
    panel_10m["dollar_vol_raw"][-22:] = 10_000_000.0
    res_10m = extract_wave3c_symmetric_sector_and_signals(**panel_10m)
    assert np.all(res_10m.sym_cha_v2_extra[-1, :, 6] == 0.0)

    # 2) Zero ADV over 22 sessions -> exact 0.0 on A6 (`col 6`) and finite Company-Type C3!
    panel_0 = _make_synthetic_panel(t_len=110, n_assets=64, seed=404, include_archetypes=False)
    panel_0["dollar_vol_raw"][-22:] = 0.0
    res_0 = extract_wave3c_symmetric_sector_and_signals(**panel_0)
    assert np.all(res_0.sym_cha_v2_extra[-1, :, 6] == 0.0)
    assert np.all(np.isfinite(res_0.company_type[-1]))

    # 3) Collinear `(1, 1)` increments in `SlidingLevyAreaFP64(..., refresh_every=1)` -> exact 0.0!
    rng = np.random.default_rng(405)
    n_lev = 64
    tracker = SlidingLevyAreaFP64(21, n_lev, refresh_every=1)
    ok_all = np.ones((n_lev,), dtype=bool)
    for _ in range(79):
        tracker.push(rng.normal(0.0, 2.0, size=n_lev), rng.normal(0.0, 2.0, size=n_lev), ok_all)
    ones = np.ones((n_lev,), dtype=np.float64)
    for _ in range(21):
        area_col, _ = tracker.push(ones, ones, ok_all)
    assert np.all(area_col == 0.0)

    # 4) End-to-end collinear non-zero returns over last 25 sessions -> exact 0/64 ghost `A18`!
    panel_col = _make_synthetic_panel(t_len=110, n_assets=64, seed=406, include_archetypes=False)
    panel_col["macro_factors_t8"][-25:] = 0.0
    c_prev = panel_col["close_adj"][-26].copy()
    step_mult = math.exp(0.01)
    for t in range(110 - 25, 110):
        c_next = c_prev * step_mult
        panel_col["open_adj"][t] = c_next
        panel_col["high_adj"][t] = c_next * 1.005
        panel_col["low_adj"][t] = c_next * 0.995
        panel_col["close_adj"][t] = c_next
        c_prev = c_next
    res_col = extract_wave3c_symmetric_sector_and_signals(**panel_col)
    assert np.all(res_col.rel_cha[-1, :, 6] == 0.0)


# ---------------------------------------------------------------------------
# 11. Round-5 Astra Team #2 Turn 04 Final Closure Tests (P0-A1, P0-A2, P0-A3)
# ---------------------------------------------------------------------------


def test_p0_a1_top256_x3_bmacro_and_exposures12_zero_byte_day14756() -> None:
    """`P0-A1`: Top-256 `x3` rebase has `0-byte` cohort parity on `b_macro`/`exp12` (day 14756)."""
    rng = np.random.default_rng(57)
    t_len, n_assets = 192, 256
    base_c = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=t_len)))
    base_o = base_c * np.exp(rng.normal(0.0, 0.01, size=t_len))
    base_h = np.maximum(base_c, base_o) * 1.01
    base_l = np.minimum(base_c, base_o) * 0.99
    ref_c = 12.0 * np.exp(np.cumsum(rng.normal(0.001, 0.015, size=t_len)))
    ref_o = ref_c * np.exp(rng.normal(0.0, 0.01, size=t_len))
    ref_h = np.maximum(ref_c, ref_o) * 1.012
    ref_l = np.minimum(ref_c, ref_o) * 0.988

    op = np.broadcast_to(base_o[:, None], (t_len, n_assets)).copy()
    hi = np.broadcast_to(base_h[:, None], (t_len, n_assets)).copy()
    lo = np.broadcast_to(base_l[:, None], (t_len, n_assets)).copy()
    cl = np.broadcast_to(base_c[:, None], (t_len, n_assets)).copy()
    for rc in (127, 255):
        op[:, rc], hi[:, rc], lo[:, rc], cl[:, rc] = ref_o, ref_h, ref_l, ref_c
    dv = np.full((t_len, n_assets), 5_000_000.0, dtype=np.float64)
    act = np.ones((t_len, n_assets), dtype=bool)
    days = np.arange(MODERN_RECENT_START_DAY, MODERN_RECENT_START_DAY + t_len, dtype=np.int64)
    aids = np.arange(1, n_assets + 1, dtype=np.int64)

    r0 = extract_wave3c_symmetric_sector_and_signals(
        open_adj=op,
        high_adj=hi,
        low_adj=lo,
        close_adj=cl,
        dollar_vol_raw=dv,
        active_mask=act,
        session_days=days,
        asset_ids=aids,
    )
    r3 = extract_wave3c_symmetric_sector_and_signals(
        open_adj=np.hstack([op[:, :128] * 3.0, op[:, 128:]]),
        high_adj=np.hstack([hi[:, :128] * 3.0, hi[:, 128:]]),
        low_adj=np.hstack([lo[:, :128] * 3.0, lo[:, 128:]]),
        close_adj=np.hstack([cl[:, :128] * 3.0, cl[:, 128:]]),
        dollar_vol_raw=dv,
        active_mask=act,
        session_days=days,
        asset_ids=aids,
    )
    for fname in (
        "b_macro",
        "u_rmt",
        "soft_clusters",
        "company_type",
        "exposures_6",
        "exposures_12",
        "rmt_loadings_5",
        "sector_key",
        "sym_cha_v2_extra",
        "charts_geom_8",
        "charts_mod_mask",
        "amihud_21d_size_resid",
        "rel_cha",
        "rel_chb",
    ):
        arr3 = getattr(r3, fname)
        assert_bitwise_equal(
            arr3[:, :127], arr3[:, 128:255], f"Top-256 x3 cohort A vs B drift in {fname}"
        )
        assert_bitwise_equal(
            arr3[:, 127:128], arr3[:, 255:256], f"Top-256 x3 ref A vs B drift in {fname}"
        )
        if fname in ("b_macro", "exposures_12"):
            assert float(np.max(np.abs(getattr(r0, fname) - arr3))) < 1e-12
        else:
            assert_bitwise_equal(getattr(r0, fname), arr3, f"Top-256 x3 drift in {fname}")

    # Audit day 14756 (`idx=146`) and window 14749..14769 (`idx=139..160`) on `b_macro`/`exp12`
    cfg_aud = INV85Config(
        enabled=True,
        eval_tail_exclude_sessions=0,
        exited_tail_buffer_sessions=0,
        min_cohort_obs=20,
        max_auc_sessions=256,
    )
    for sl in (slice(146, 147), slice(139, 160), slice(0, t_len)):
        rep = w3c_sig.assert_zero_survivorship_missingness_leak(
            {
                "b_macro": r3.b_macro[sl],
                "exposures_12": r3.exposures_12[sl],
                "sym_cha_v2": r3.sym_cha_v2_extra[sl],
            },
            act[sl],
            days[sl],
            asset_ids=aids,
            base_ticker_cutoff_uid=128,
            config=cfg_aud,
        )
        assert rep["passed"] is True
        assert abs(float(rep["max_observed_base_added_auc"]) - 0.5) < 1e-6
        assert float(rep["max_observed_mode_gap"]) < 1e-6


def test_p0_a2_narrow_candle_x3_rebase_zero_inv85_violations() -> None:
    """`P0-A2`: Narrow candles `(999.99..1000.01)` under `x3` rebase -> `0-byte`, `AUC=0.5`."""
    t_len, n_assets = 6, 64
    op = np.full((t_len, n_assets), 999.99, dtype=np.float64)
    hi = np.full((t_len, n_assets), 1000.01, dtype=np.float64)
    lo = np.full((t_len, n_assets), 999.98, dtype=np.float64)
    cl = np.full((t_len, n_assets), 1000.00, dtype=np.float64)
    dv = np.full((t_len, n_assets), 5_000_000.0, dtype=np.float64)
    act = np.ones((t_len, n_assets), dtype=bool)
    days = np.arange(MODERN_RECENT_START_DAY, MODERN_RECENT_START_DAY + t_len, dtype=np.int64)
    aids = np.arange(1, n_assets + 1, dtype=np.int64)

    r0 = extract_wave3c_symmetric_sector_and_signals(
        open_adj=op,
        high_adj=hi,
        low_adj=lo,
        close_adj=cl,
        dollar_vol_raw=dv,
        active_mask=act,
        session_days=days,
        asset_ids=aids,
    )
    r3 = extract_wave3c_symmetric_sector_and_signals(
        open_adj=np.hstack([op[:, :32] * 3.0, op[:, 32:]]),
        high_adj=np.hstack([hi[:, :32] * 3.0, hi[:, 32:]]),
        low_adj=np.hstack([lo[:, :32] * 3.0, lo[:, 32:]]),
        close_adj=np.hstack([cl[:, :32] * 3.0, cl[:, 32:]]),
        dollar_vol_raw=dv,
        active_mask=act,
        session_days=days,
        asset_ids=aids,
    )
    assert_bitwise_equal(r0.charts_geom_8, r3.charts_geom_8, "Narrow candle x3 charts_geom_8")
    assert_bitwise_equal(r0.sym_cha_v2_extra, r3.sym_cha_v2_extra, "Narrow candle x3 sym_cha_v2")

    rep = w3c_sig.assert_zero_survivorship_missingness_leak(
        {"charts_geom_8": r3.charts_geom_8, "sym_cha_v2": r3.sym_cha_v2_extra},
        act,
        days,
        asset_ids=aids,
        base_ticker_cutoff_uid=32,
        config=INV85Config(
            enabled=True,
            eval_tail_exclude_sessions=0,
            exited_tail_buffer_sessions=0,
            min_cohort_obs=10,
        ),
    )
    assert rep["passed"] is True
    assert abs(float(rep["max_observed_base_added_auc"]) - 0.5) < 1e-6
    assert float(rep["max_observed_mode_gap"]) < 1e-6


def test_p0_a3_residual_seals_uint64_float_bool_modeb_off_and_reexport() -> None:
    """`P0-A3`: `uint64` wrap, float/bool days, mixed `[True, 2]` UIDs, Mode-B/OFF provenance,
    and sealed re-exported `assert_zero_survivorship_missingness_leak`.
    """
    # 1) uint64(2**64 - 1), 18627.75, and [True, 15000] MUST fail pre-materialization!
    bad_day_inputs: tuple[object, ...] = (
        np.array([np.uint64((1 << 64) - 1)], dtype=np.uint64),
        np.array([18627.75], dtype=np.float64),
        [18627.75],
        [True, MODERN_RECENT_START_DAY],
    )
    for bad_days in bad_day_inputs:
        sent_ex = _SentinelNoMaterialize()
        with pytest.raises(ValueError):
            extract_wave3c_symmetric_sector_and_signals(
                open_adj=sent_ex,  # type: ignore[arg-type]
                high_adj=sent_ex,  # type: ignore[arg-type]
                low_adj=sent_ex,  # type: ignore[arg-type]
                close_adj=sent_ex,  # type: ignore[arg-type]
                dollar_vol_raw=sent_ex,  # type: ignore[arg-type]
                active_mask=sent_ex,  # type: ignore[arg-type]
                session_days=bad_days,  # type: ignore[arg-type]
            )
        assert sent_ex.accessed is False

        sent_fit = _SentinelNoMaterialize()
        with pytest.raises(ValueError):
            fit_spherical_prototypes_train_only(
                sent_fit,  # type: ignore[arg-type]
                sent_fit,  # type: ignore[arg-type]
                bad_days,  # type: ignore[arg-type]
            )
        assert sent_fit.accessed is False

        with pytest.raises(ValueError):
            segment_multi_era_calendar(bad_days)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            plan_ds1_stratified_ssl_epoch(bad_days, n_ds2=10)  # type: ignore[arg-type]

    # 2) Mixed bool+int asset_ids `[True, 2]` rejected cleanly
    small = _make_synthetic_panel(t_len=6, n_assets=2, seed=2501, include_archetypes=False)
    for bad_aids in ([True, 2], [np.bool_(False), 1]):
        with pytest.raises(ValueError, match="asset_ids must be integer dtype"):
            extract_wave3c_symmetric_sector_and_signals(**small, asset_ids=bad_aids)  # type: ignore[arg-type]

    # 3) Mode-B & per-symbol funding source bans + unconditional provenance even when OFF!
    for bad_src in (
        "us_modeB_sp500",
        "us_modeB2024.parquet",
        "mode_b/features.npy",
        "binance_um_funding_per_symbol.parquet",
    ):
        with pytest.raises(SurvivorshipMissingnessLeakError):
            assert_no_banned_survivorship_sources([bad_src])

    sent_off = _SentinelNoMaterialize()
    valid_days = np.arange(MODERN_RECENT_START_DAY, MODERN_RECENT_START_DAY + 4, dtype=np.int64)
    with pytest.raises(SurvivorshipMissingnessLeakError):
        extract_wave3c_symmetric_sector_and_signals(
            open_adj=sent_off,  # type: ignore[arg-type]
            high_adj=sent_off,  # type: ignore[arg-type]
            low_adj=sent_off,  # type: ignore[arg-type]
            close_adj=sent_off,  # type: ignore[arg-type]
            dollar_vol_raw=sent_off,  # type: ignore[arg-type]
            active_mask=sent_off,  # type: ignore[arg-type]
            session_days=valid_days,
            source_names_audit=["scaler_train.json"],
            config=Wave3CSignalBundleConfig(enabled=False),
        )
    assert sent_off.accessed is False

    # 4) Re-exported `w3c_sig.assert_zero_survivorship_missingness_leak` seals Reserve & EVAL
    #    BEFORE materializing active_mask even under widened INV85Config(max_allowed_epoch_day)!
    for sealed_days in (
        np.array([MODERN_EARLY_END_DAY, RESERVE_2006_2009_START_DAY], dtype=np.int64),
        np.array([MODERN_RECENT_START_DAY, DEV_END_DAY + 1], dtype=np.int64),
    ):
        sent_aud = _SentinelNoMaterialize()
        with pytest.raises(SurvivorshipMissingnessLeakError):
            w3c_sig.assert_zero_survivorship_missingness_leak(
                {"b": sent_aud},  # type: ignore[dict-item]
                sent_aud,  # type: ignore[arg-type]
                sealed_days,
                config=INV85Config(max_allowed_epoch_day=MODE_B_EPOCH_DAY - 1),
            )
        assert sent_aud.accessed is False


def test_round6_masked_array_seal_and_mixed_narrow_candle_parity() -> None:
    """#933 Round-6 closure: pre-materialization MaskedArray rejection & mixed narrow candles."""
    # 1) np.ma.MaskedArray with masked forbidden date (Reserve / EVAL / Mode-B) MUST raise
    #    BEFORE touching any sentinel payload array across all entry points!
    masked_cases = (
        np.ma.masked_array([15000, 15001, RESERVE_2006_2009_START_DAY], mask=[False, False, True]),
        np.ma.masked_array([15000, 15001, DEV_END_DAY + 1], mask=[False, False, True]),
        np.ma.masked_array([15000, 15001, MODE_B_EPOCH_DAY], mask=[False, False, True]),
        np.ma.masked_array([15000, 15001], mask=[False, False]),
    )
    for bad_ma in masked_cases:
        sent_ex = _SentinelNoMaterialize()
        with pytest.raises(SurvivorshipMissingnessLeakError, match="MASKED_EPOCH_DAYS_FORBIDDEN"):
            extract_wave3c_symmetric_sector_and_signals(
                open_adj=sent_ex,  # type: ignore[arg-type]
                high_adj=sent_ex,  # type: ignore[arg-type]
                low_adj=sent_ex,  # type: ignore[arg-type]
                close_adj=sent_ex,  # type: ignore[arg-type]
                dollar_vol_raw=sent_ex,  # type: ignore[arg-type]
                active_mask=sent_ex,  # type: ignore[arg-type]
                session_days=bad_ma,
            )
        assert sent_ex.accessed is False

        sent_fit = _SentinelNoMaterialize()
        with pytest.raises(SurvivorshipMissingnessLeakError, match="MASKED_EPOCH_DAYS_FORBIDDEN"):
            fit_spherical_prototypes_train_only(
                sent_fit,  # type: ignore[arg-type]
                sent_fit,  # type: ignore[arg-type]
                bad_ma,
            )
        assert sent_fit.accessed is False

        sent_aud = _SentinelNoMaterialize()
        with pytest.raises(SurvivorshipMissingnessLeakError, match="MASKED_EPOCH_DAYS_FORBIDDEN"):
            w3c_sig.assert_zero_survivorship_missingness_leak(
                {"b": sent_aud},  # type: ignore[dict-item]
                sent_aud,  # type: ignore[arg-type]
                bad_ma,
            )
        assert sent_aud.accessed is False

        with pytest.raises(SurvivorshipMissingnessLeakError, match="MASKED_EPOCH_DAYS_FORBIDDEN"):
            segment_multi_era_calendar(bad_ma)
        with pytest.raises(SurvivorshipMissingnessLeakError, match="MASKED_EPOCH_DAYS_FORBIDDEN"):
            plan_ds1_stratified_ssl_epoch(bad_ma, n_ds2=10)

    # 2) Mixed 3-width narrow candles near 1e-12, 1e-8, and 1e-5 in the SAME panel under
    #    x3, x7, /3 MUST achieve 0-byte parity across ALL 14/14 tensors & 0 INV-85c violations!
    t_len, n_assets = 32, 12
    days = np.arange(MODERN_RECENT_START_DAY, MODERN_RECENT_START_DAY + t_len, dtype=np.int64)
    dv = np.full((t_len, n_assets), 1.0e7, dtype=np.float64)
    act = np.ones((t_len, n_assets), dtype=bool)
    base_mask = np.array([i < (n_assets // 2) for i in range(n_assets)], dtype=bool)
    tensor_fields = (
        "b_macro",
        "u_rmt",
        "soft_clusters",
        "company_type",
        "exposures_6",
        "exposures_12",
        "rmt_loadings_5",
        "sector_key",
        "sym_cha_v2_extra",
        "charts_geom_8",
        "charts_mod_mask",
        "amihud_21d_size_resid",
        "rel_cha",
        "rel_chb",
    )
    for widths in (
        (1.0e-12, 2.0e-12, 3.0e-12),
        (0.8e-12, 1.0e-12, 1.2e-12),
        (1.0e-8, 2.0e-8, 3.0e-8),
        (1.0e-5, 2.0e-5, 3.0e-5),
    ):
        op = np.full((t_len, n_assets), 1000.0, dtype=np.float64)
        hi = np.full((t_len, n_assets), 1000.0, dtype=np.float64)
        lo = np.full((t_len, n_assets), 1000.0, dtype=np.float64)
        cl = np.full((t_len, n_assets), 1000.0, dtype=np.float64)
        for j in range(n_assets):
            w = widths[j % 3] * 1000.0
            lo[:, j] = 1000.0 - 0.25 * w
            op[:, j] = 1000.0 - 0.05 * w
            cl[:, j] = 1000.0 + 0.25 * w
            hi[:, j] = 1000.0 + 0.75 * w
        r_base = extract_wave3c_symmetric_sector_and_signals(
            open_adj=op,
            high_adj=hi,
            low_adj=lo,
            close_adj=cl,
            dollar_vol_raw=dv,
            active_mask=act,
            session_days=days,
            source_names_audit=("ds2_us_ohlcv_clean",),
        )
        for fac in (3.0, 7.0, 1.0 / 3.0):
            # Full-panel scaling parity (x3, x7, /3)
            r_sc = extract_wave3c_symmetric_sector_and_signals(
                open_adj=op * fac,
                high_adj=hi * fac,
                low_adj=lo * fac,
                close_adj=cl * fac,
                dollar_vol_raw=dv,
                active_mask=act,
                session_days=days,
                source_names_audit=("ds2_us_ohlcv_clean",),
            )
            for fname in tensor_fields:
                a0 = getattr(r_base, fname)
                a1 = getattr(r_sc, fname)
                assert np.array_equal(a0.view(np.uint32), a1.view(np.uint32)), (
                    f"Non-zero drift on {fname} widths={widths} fac={fac}: "
                    f"max_abs={float(np.max(np.abs(a0 - a1)))}"
                )
            # Paired-cohort INV-85c check (half panel x1, half panel x fac in the SAME panel)
            scale_col = np.where(base_mask, 1.0, fac)[None, :]
            r_pair = extract_wave3c_symmetric_sector_and_signals(
                open_adj=op * scale_col,
                high_adj=hi * scale_col,
                low_adj=lo * scale_col,
                close_adj=cl * scale_col,
                dollar_vol_raw=dv,
                active_mask=act,
                session_days=days,
                source_names_audit=("ds2_us_ohlcv_clean",),
            )
            rep = w3c_sig.assert_zero_survivorship_missingness_leak(
                {
                    "ct": r_pair.company_type,
                    "cha": r_pair.sym_cha_v2_extra,
                    "charts": r_pair.charts_geom_8,
                    "exp12": r_pair.exposures_12,
                },
                act,
                days,
                base_asset_mask=base_mask,
            )
            assert rep["passed"] is True
            assert rep["max_observed_base_added_auc"] == pytest.approx(0.5, abs=1e-12)
            assert rep["max_observed_mode_gap"] == pytest.approx(0.0, abs=1e-12)

#!/usr/bin/env python3
"""Comprehensive deterministic + Hypothesis test suite for `wave3f_tier_a_signal_stack.py`.

CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero repo edits, zero Mode B / EVAL / Reserve / banned
survivorship reads.
"""

from __future__ import annotations

import ast
import importlib
import math
import subprocess
import sys
import tracemalloc
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

_TORCH_PRELOADED = "torch" in sys.modules
mod = importlib.import_module("mars_titan.v15.data_pipeline.wave3f_tier_a_signal_stack")
_MOD_IMPORTED_TORCH = (not _TORCH_PRELOADED) and ("torch" in sys.modules)
w3c_sig = importlib.import_module(
    "mars_titan.v15.data_pipeline.wave3c_symmetric_sector_and_signals"
)

SEALED_ROOT = Path("/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed")


def _assert_0ulp(a: np.ndarray, b: np.ndarray) -> None:
    assert a.dtype == b.dtype
    assert a.shape == b.shape
    if a.dtype == np.float32:
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
    elif a.dtype == np.float64:
        assert np.array_equal(a.view(np.uint64), b.view(np.uint64))
    else:
        assert np.array_equal(a, b)


def _make_synthetic_panel(
    *,
    n_t: int = 160,
    n_a: int = 36,
    seed: int = 2026,
    start_day: int = 17050,
    n_train_days: int = 90,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ep = np.arange(start_day, start_day + n_t, dtype=np.int64)
    # Place train_cutoff_day right after n_train_days (<= 17149)
    train_cutoff = int(ep[n_train_days - 1])
    assert train_cutoff <= mod.TRAIN_END_EPOCH_DAY
    assert int(ep[-1]) <= mod.DEV_END_EPOCH_DAY

    rets = rng.normal(0.0003, 0.018, size=(n_t, n_a))
    # Shared market + 2 sector factor structure
    mkt = rng.normal(0.0, 0.009, size=(n_t, 1))
    sec = rng.normal(0.0, 0.007, size=(n_t, 2))
    load = np.zeros((n_a, 2), dtype=np.float64)
    load[: n_a // 2, 0] = 1.0
    load[n_a // 2 :, 1] = 1.0
    tot_r = rets + mkt + sec @ load.T
    cl = 50.0 * np.exp(np.cumsum(tot_r, axis=0))
    gap = rng.normal(0.0, 0.006, size=(n_t, n_a))
    op = np.empty_like(cl)
    op[0] = cl[0] * np.exp(-0.002)
    op[1:] = cl[:-1] * np.exp(gap[1:])
    spread_hi = np.abs(rng.normal(0.008, 0.004, size=(n_t, n_a))) + 0.001
    spread_lo = np.abs(rng.normal(0.008, 0.004, size=(n_t, n_a))) + 0.001
    hi = np.maximum(op, cl) * np.exp(spread_hi)
    lo = np.minimum(op, cl) * np.exp(-spread_lo)
    dvol = rng.uniform(5e6, 5e8, size=(n_t, n_a))
    act = np.ones((n_t, n_a), dtype=np.bool_)
    pids = np.full(n_a, 17, dtype=np.int64)
    core = np.zeros(n_a, dtype=np.bool_)
    core[: max(16, (2 * n_a) // 3)] = True
    base_15 = rng.normal(0.0, 1.0, size=(n_t, n_a, 15)).astype(np.float32)
    base_15[0, 0, 0] = np.float32(-0.0)
    w3c_21 = rng.normal(0.0, 1.0, size=(n_t, n_a, 21)).astype(np.float32)

    overlays = {
        k: rng.normal(0.0, 1.0, size=(n_t,)).astype(np.float64) for k in mod.WAVE3F_MKT_1M_7_NAMES
    }
    # Strictly valid PIT: 20:00 UTC on session day (17.5h before O_{t+1})
    av_ts = {k: ep * mod.DAY_NS + 20 * 3600 * 1_000_000_000 for k in mod.WAVE3F_MKT_1M_7_NAMES}
    cfg = mod.Wave3FTierASignalConfig(
        enabled=True,
        pca_window=30,
        pca_k=4,
        pca_stride=5,
        train_cutoff_day=train_cutoff,
        max_allowed_day=mod.DEV_END_EPOCH_DAY,
        min_train_obs=min(40, n_train_days - 5),
        enforce_core_anchor=True,
    )
    return {
        "session_epochs": ep,
        "open_adj": op,
        "high_adj": hi,
        "low_adj": lo,
        "close_adj": cl,
        "dollar_vol_raw": dvol,
        "active_mask": act,
        "fm8_partition_ids": pids,
        "core_mask": core,
        "base_15": base_15,
        "w3c_21": w3c_21,
        "overlays": overlays,
        "avail_ts": av_ts,
        "config": cfg,
    }


def test_01_source_provenance_allows_tier_a_and_bans_finra_and_all_tier_c() -> None:
    good = (
        "sealed_v15_mode_a_us",
        "dataset_v14_complete/panels/US",
        "v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/market_session_1m_rescued_fp64.parquet",
        "wave2_overlays/modeA_pre2024/w2_us_equity_physics_intraday.parquet",
        "wave2_overlays/modeA_pre2024/w2_vol_surface_corr_dispersion.parquet",
        "encyclopedia_overlays/modeA_pre2024/fm8_market_breadth_physics_encyclopedia_US.parquet",
    )
    assert mod.validate_wave3f_source_names(good) == good

    banned_cases = [
        # Tier-B FINRA RegSHO (B10=FAIL + MOO PIT lag1)
        "v15_high_density_sources/modeA_pre2024/pack5_finra_regsho/finra_cnms_symbol_daily.parquet",
        "encyclopedia_overlays/modeA_pre2024/finra_shortflow_market_encyclopedia.parquet",
        "%66%69%6e%72%61_cnms_symbol_daily.parquet",
        # Tier-C Survivorship / Non-PIT / Mode-B traps
        "intraday_1m_extra/modeA_pre2024/per_asset_session_rescued/us_2000_2023_rescued_fp32.parquet",
        "dataset_v14_complete/blocks/US/intraday_10tf_v2/features.npy",
        "blocks/US/intraday__traj__v2/features.npy",
        "static_gics_map.parquet",
        "static_sic_codes.parquet",
        "us_sector_taxonomy_4213.parquet",
        "quantmind_v15_dual_mask_csr_US.parquet",
        "panels/US/price_raw.npy",
        "v14_fund_compact.npy",
        "scaler_train.json",
        "modeB_2024plus/us_panel.parquet",
        "holdout_2024_purified/us.parquet",
        "macro_cboe/VIX1D.parquet",
        "macro_fred/BAMLH0A0HYM2.parquet",
        "exchange_AMEX_dummy",
        # Path traversal, EVAL, OMNI, Mode B
        "a/../secret.parquet",
        "a/%2e%2e/secret.parquet",
        "eval_holdout_us.parquet",
        "preds_eval_F1.parquet",
        "omni_5fam_panel.parquet",
        "mode_b_us.parquet",
        "modeb.parquet",
        # Unicode control / combining smuggling
        "finra\u200b_daily",
        "clean_source\u0301",
    ]
    for src in banned_cases:
        with pytest.raises(mod.Wave3FSignalSealError):
            mod.validate_wave3f_source_names((src,))

    # AST hygiene on production module: 0 bare asserts, 0 top-level torch imports
    src_text = (
        Path(__file__).resolve().parents[2]
        / "src/mars_titan/v15/data_pipeline/wave3f_tier_a_signal_stack.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    top_torch = [
        n.lineno
        for n in tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom))
        and (
            (isinstance(n, ast.ImportFrom) and (n.module or "").startswith("torch"))
            or any(getattr(a, "name", "").startswith("torch") for a in getattr(n, "names", []))
        )
    ]
    assert bare_asserts == []
    assert top_torch == []
    assert not _MOD_IMPORTED_TORCH
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            (
                "import sys; sys.path.insert(0, "
                + repr(str(Path(__file__).resolve().parents[2] / "src"))
                + "); "
                "import mars_titan.v15.data_pipeline.wave3f_tier_a_signal_stack; "
                "assert 'torch' not in sys.modules"
            ),
        ],
        check=True,
    )


def test_02_mode_a_epoch_reserve_eval_mode_b_pit_and_b10_seals() -> None:
    # Reserve breach
    with pytest.raises(mod.Wave3FSignalSealError, match="RESERVE"):
        mod.validate_mode_a_epochs(np.array([13148, 13149, 14610], dtype=np.int64))
    # EVAL breach
    with pytest.raises(mod.Wave3FSignalSealError, match="MODE_A_CAP_BREACH"):
        mod.validate_mode_a_epochs(np.array([18626, 18627, 18628], dtype=np.int64))
    # Mode B breach
    with pytest.raises(mod.Wave3FSignalSealError, match="MODE_B"):
        mod.validate_mode_a_epochs(np.array([18626, 19723], dtype=np.int64))
    # Non-increasing epochs rejected
    with pytest.raises(mod.Wave3FSignalContractError, match="strictly increasing"):
        mod.validate_mode_a_epochs(np.array([17000, 17000, 17001], dtype=np.int64))
    # Hard-enforced Reserve ban: forbid_reserve=False, Reserve cap, pre-1926 floor MUST fail!
    with pytest.raises(mod.Wave3FSignalSealError, match="RESERVE_SEAL_CANNOT_BE_DISABLED"):
        mod.validate_mode_a_epochs(
            np.array([13149, 14000, 14609], dtype=np.int64), forbid_reserve=False
        )
    with pytest.raises(mod.Wave3FSignalSealError, match="RESERVE_SEAL_CANNOT_BE_DISABLED"):
        mod.Wave3FTierASignalConfig(forbid_reserve=False).validate()
    with pytest.raises(mod.Wave3FSignalSealError, match="RESERVE_CAP_BREACH"):
        mod.validate_mode_a_epochs(np.array([12000, 12001], dtype=np.int64), max_allowed_day=14000)
    with pytest.raises(mod.Wave3FSignalSealError, match="RESERVE_CAP_BREACH"):
        mod.Wave3FTierASignalConfig(max_allowed_day=14000).validate()
    with pytest.raises(mod.Wave3FSignalSealError, match="RESERVE_CAP_BREACH"):
        mod.Wave3FTierASignalConfig(train_cutoff_day=14000).validate()
    with pytest.raises(mod.Wave3FSignalSealError, match="MIN_EPOCH_FLOOR_BREACH"):
        mod.validate_mode_a_epochs(np.array([-20000, 17000], dtype=np.int64))

    # PIT breach: FINRA-style 13:30 UTC on t+1 MUST fail closed!
    p = _make_synthetic_panel(n_t=100, n_a=24, n_train_days=60)
    # Empty or partial avail_ts_ns_by_key MUST fail closed (never claim pit_verified=True)!
    for bad_partial_av in ({}, {"mean_bv_1m": p["avail_ts"]["mean_bv_1m"]}):
        with pytest.raises(mod.Wave3FSignalSealError, match="MISSING_PIT_AVAIL_TS"):
            mod.build_wave3f_tier_a_signal_stack(
                session_epochs=p["session_epochs"],
                open_adj=p["open_adj"],
                high_adj=p["high_adj"],
                low_adj=p["low_adj"],
                close_adj=p["close_adj"],
                active_mask=p["active_mask"],
                fm8_partition_ids=p["fm8_partition_ids"],
                market_1m_overlays=p["overlays"],
                avail_ts_ns_by_key=bad_partial_av,
                config=p["config"],
            )
    bad_av = dict(p["avail_ts"])
    bad_av["mean_bv_1m"] = (p["session_epochs"] + 1) * mod.DAY_NS + (
        13 * 3600 + 1800
    ) * 1_000_000_000
    with pytest.raises(mod.Wave3FSignalSealError, match="PIT_CLOCK_BREACH"):
        mod.build_wave3f_tier_a_signal_stack(
            session_epochs=p["session_epochs"],
            open_adj=p["open_adj"],
            high_adj=p["high_adj"],
            low_adj=p["low_adj"],
            close_adj=p["close_adj"],
            active_mask=p["active_mask"],
            fm8_partition_ids=p["fm8_partition_ids"],
            market_1m_overlays=p["overlays"],
            avail_ts_ns_by_key=bad_av,
            config=p["config"],
        )

    # Astra B10 breach: overlay missing in TRAIN (all NaN <= train_cutoff_day) MUST fail closed!
    bad_ov = dict(p["overlays"])
    v_b10 = bad_ov["w2_us_1m_ofi"].copy()
    v_b10[p["session_epochs"] <= p["config"].train_cutoff_day] = np.nan
    bad_ov["w2_us_1m_ofi"] = v_b10
    with pytest.raises(mod.Wave3FSignalSealError, match="ASTRA_B10_TRAIN_SUPPORT_FAIL"):
        mod.build_wave3f_tier_a_signal_stack(
            session_epochs=p["session_epochs"],
            open_adj=p["open_adj"],
            high_adj=p["high_adj"],
            low_adj=p["low_adj"],
            close_adj=p["close_adj"],
            active_mask=p["active_mask"],
            fm8_partition_ids=p["fm8_partition_ids"],
            market_1m_overlays=bad_ov,
            config=p["config"],
        )


def test_03_zero_ulp_reversible_off_preserves_neg_zero_and_zero_rng() -> None:
    p = _make_synthetic_panel(n_t=90, n_a=24, n_train_days=55)
    cfg_off = mod.Wave3FTierASignalConfig(enabled=False)
    rng_before = np.random.get_state()
    res = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=p["open_adj"],
        high_adj=p["high_adj"],
        low_adj=p["low_adj"],
        close_adj=p["close_adj"],
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        base_channel_a=p["base_15"],
        config=cfg_off,
    )
    rng_after = np.random.get_state()
    assert res.enabled is False
    assert res.wave3f_extra_7 is None
    assert res.market_1m_head_5 is None
    assert res.market_1m_all_7 is None
    assert res.causal_yz_sigma is None
    assert res.channel_a_out is not None
    _assert_0ulp(res.channel_a_out, p["base_15"])
    # Verify exact -0.0 sign bit preserved!
    assert int(res.channel_a_out[0, 0, 0].view(np.uint32)) == int(np.float32(-0.0).view(np.uint32))
    # Verify zero RNG advance
    assert rng_before[0] == rng_after[0]
    assert np.array_equal(rng_before[1], rng_after[1])
    assert rng_before[2] == rng_after[2]

    # Even when OFF, banned sources & MaskedArray fail closed!
    with pytest.raises(mod.Wave3FSignalSealError):
        mod.build_wave3f_tier_a_signal_stack(
            session_epochs=p["session_epochs"],
            open_adj=p["open_adj"],
            high_adj=p["high_adj"],
            low_adj=p["low_adj"],
            close_adj=p["close_adj"],
            active_mask=p["active_mask"],
            fm8_partition_ids=p["fm8_partition_ids"],
            base_channel_a=p["base_15"],
            source_names=("finra_cnms_symbol_daily.parquet",),
            config=cfg_off,
        )
    with pytest.raises(mod.Wave3FSignalSealError, match="MASKED_ARRAY_FORBIDDEN"):
        mod.build_wave3f_tier_a_signal_stack(
            session_epochs=p["session_epochs"],
            open_adj=p["open_adj"],
            high_adj=p["high_adj"],
            low_adj=p["low_adj"],
            close_adj=p["close_adj"],
            active_mask=p["active_mask"],
            fm8_partition_ids=p["fm8_partition_ids"],
            base_channel_a=np.ma.masked_array(p["base_15"]),
            config=cfg_off,
        )


def test_04_channel_a_15_to_36_to_43_and_36_to_43_exact_shapes_and_finiteness() -> None:
    p = _make_synthetic_panel(n_t=155, n_a=32, n_train_days=90)
    # 1) 15 + precomputed 21 -> 43
    r_43a = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=p["open_adj"],
        high_adj=p["high_adj"],
        low_adj=p["low_adj"],
        close_adj=p["close_adj"],
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        market_1m_overlays=p["overlays"],
        avail_ts_ns_by_key=p["avail_ts"],
        base_channel_a=p["base_15"],
        wave3c_extra_21=p["w3c_21"],
        core_mask=p["core_mask"],
        config=p["config"],
    )
    assert r_43a.channel_a_out is not None
    assert r_43a.channel_a_out.shape == (155, 32, 43)
    assert r_43a.channel_a_out.dtype == np.float32
    assert r_43a.wave3f_extra_7 is not None and r_43a.wave3f_extra_7.shape == (155, 32, 7)
    assert r_43a.market_1m_head_5 is not None and r_43a.market_1m_head_5.shape == (155, 5)
    assert r_43a.market_1m_all_7 is not None and r_43a.market_1m_all_7.shape == (155, 7)
    assert r_43a.feature_names_out == mod.CHANNEL_A_43_NAMES
    assert bool(np.all(np.isfinite(r_43a.channel_a_out)))
    assert bool(np.all(np.isfinite(r_43a.market_1m_all_7)))
    assert r_43a.receipt["wave3c_21_restored"] is True
    assert r_43a.receipt["b10_verified"] is True
    assert r_43a.receipt["pit_verified"] is True

    # 2) 36 -> 43 matches 15 + 21 -> 43 at 0-ULP!
    base_36 = np.concatenate([p["base_15"], p["w3c_21"]], axis=-1)
    r_43b = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=p["open_adj"],
        high_adj=p["high_adj"],
        low_adj=p["low_adj"],
        close_adj=p["close_adj"],
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        market_1m_overlays=p["overlays"],
        avail_ts_ns_by_key=p["avail_ts"],
        base_channel_a=base_36,
        core_mask=p["core_mask"],
        config=p["config"],
    )
    _assert_0ulp(r_43a.channel_a_out, r_43b.channel_a_out)

    # 3) Live lazy bridge 15 + dollar_vol_raw -> restores Wave 3C 21 automatically -> 43!
    r_43_live = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=p["open_adj"],
        high_adj=p["high_adj"],
        low_adj=p["low_adj"],
        close_adj=p["close_adj"],
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        market_1m_overlays=p["overlays"],
        base_channel_a=p["base_15"],
        dollar_vol_raw=p["dollar_vol_raw"],
        core_mask=p["core_mask"],
        config=p["config"],
    )
    assert r_43_live.channel_a_out.shape == (155, 32, 43)
    assert bool(np.all(np.isfinite(r_43_live.channel_a_out)))
    _assert_0ulp(r_43_live.wave3f_extra_7, r_43a.wave3f_extra_7)


def test_05_zero_ulp_prefix_causality_and_train_only_overlay_scaling() -> None:
    p = _make_synthetic_panel(n_t=155, n_a=30, n_train_days=85)
    t_cut = 120  # strictly in DEV (> train_cutoff_day)
    r_orig = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=p["open_adj"],
        high_adj=p["high_adj"],
        low_adj=p["low_adj"],
        close_adj=p["close_adj"],
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        market_1m_overlays=p["overlays"],
        base_channel_a=p["base_15"],
        wave3c_extra_21=p["w3c_21"],
        core_mask=p["core_mask"],
        config=p["config"],
    )

    # Wildly corrupt ALL prices AND 1m overlays strictly AFTER t_cut!
    op2 = p["open_adj"].copy()
    hi2 = p["high_adj"].copy()
    lo2 = p["low_adj"].copy()
    cl2 = p["close_adj"].copy()
    op2[t_cut + 1 :] *= 13.7
    hi2[t_cut + 1 :] *= 18.2
    lo2[t_cut + 1 :] *= 0.25
    cl2[t_cut + 1 :] *= 7.3
    ov2 = {k: v.copy() for k, v in p["overlays"].items()}
    for val in ov2.values():
        val[t_cut + 1 :] = 9999.0

    r_mut = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=op2,
        high_adj=hi2,
        low_adj=lo2,
        close_adj=cl2,
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        market_1m_overlays=ov2,
        base_channel_a=p["base_15"],
        wave3c_extra_21=p["w3c_21"],
        core_mask=p["core_mask"],
        config=p["config"],
    )
    _assert_0ulp(r_orig.channel_a_out[: t_cut + 1], r_mut.channel_a_out[: t_cut + 1])
    _assert_0ulp(r_orig.wave3f_extra_7[: t_cut + 1], r_mut.wave3f_extra_7[: t_cut + 1])
    _assert_0ulp(r_orig.market_1m_head_5[: t_cut + 1], r_mut.market_1m_head_5[: t_cut + 1])
    _assert_0ulp(r_orig.market_1m_all_7[: t_cut + 1], r_mut.market_1m_all_7[: t_cut + 1])
    _assert_0ulp(r_orig.causal_yz_sigma[: t_cut + 1], r_mut.causal_yz_sigma[: t_cut + 1])

    # Day-t PCA basis strict lagged invariance (kills same-day lookahead mutant zc_p[t-pw+1:t+1]!):
    # Scale ALL 4 OHLC prices on PCA refresh day t_pca by asset-specific powers of 2 ({0.5, 2.0}):
    # r_oc[t_pca] & lagged sigma[t_pca] are 0-ULP unchanged, while r_c2c[t_pca] shifts by +-log(2).
    # True lagged [t-pw:t] PCA basis V_t MUST keep w3f_sec_idio_oc_1d[t_pca] literally 0-ULP exact!
    for t_pca in (
        int(p["config"].pca_window),
        int(p["config"].pca_window + p["config"].pca_stride),
    ):
        op_s, hi_s, lo_s, cl_s = (
            p["open_adj"].copy(),
            p["high_adj"].copy(),
            p["low_adj"].copy(),
            p["close_adj"].copy(),
        )
        m_vec = np.where((np.arange(30) % 2) == 0, 2.0, 0.5)
        op_s[t_pca] *= m_vec
        hi_s[t_pca] *= m_vec
        lo_s[t_pca] *= m_vec
        cl_s[t_pca] *= m_vec
        r_pca_shk = mod.build_wave3f_tier_a_signal_stack(
            session_epochs=p["session_epochs"],
            open_adj=op_s,
            high_adj=hi_s,
            low_adj=lo_s,
            close_adj=cl_s,
            active_mask=p["active_mask"],
            fm8_partition_ids=p["fm8_partition_ids"],
            market_1m_overlays=p["overlays"],
            core_mask=p["core_mask"],
            config=p["config"],
        )
        _assert_0ulp(r_orig.wave3f_extra_7[t_pca, :, 0], r_pca_shk.wave3f_extra_7[t_pca, :, 0])


def test_06_inv85_r2_scale_invariance_power2_0ulp_and_arbitrary_3_7x() -> None:
    p = _make_synthetic_panel(n_t=155, n_a=30, n_train_days=85)
    r_base = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=p["open_adj"],
        high_adj=p["high_adj"],
        low_adj=p["low_adj"],
        close_adj=p["close_adj"],
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        market_1m_overlays=p["overlays"],
        core_mask=p["core_mask"],
        config=p["config"],
    )

    # Exact 0-ULP invariance for extreme power-of-2 scales (2^35 and 2^-35)!
    for scale in (float(2.0**35), float(2.0**-35)):
        r_pow2 = mod.build_wave3f_tier_a_signal_stack(
            session_epochs=p["session_epochs"],
            open_adj=p["open_adj"] * scale,
            high_adj=p["high_adj"] * scale,
            low_adj=p["low_adj"] * scale,
            close_adj=p["close_adj"] * scale,
            active_mask=p["active_mask"],
            fm8_partition_ids=p["fm8_partition_ids"],
            market_1m_overlays=p["overlays"],
            core_mask=p["core_mask"],
            config=p["config"],
        )
        _assert_0ulp(r_base.wave3f_extra_7, r_pow2.wave3f_extra_7)
        _assert_0ulp(r_base.causal_yz_sigma, r_pow2.causal_yz_sigma)

    # Arbitrary non-binary corporate-action scale 3.7x
    r_37 = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=p["open_adj"] * 3.7,
        high_adj=p["high_adj"] * 3.7,
        low_adj=p["low_adj"] * 3.7,
        close_adj=p["close_adj"] * 3.7,
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        market_1m_overlays=p["overlays"],
        core_mask=p["core_mask"],
        config=p["config"],
    )
    max_diff = float(np.max(np.abs(r_base.wave3f_extra_7 - r_37.wave3f_extra_7)))
    assert max_diff < 1e-5
    assert float(np.max(np.abs(r_base.causal_yz_sigma - r_37.causal_yz_sigma))) < 1e-6

    # Extreme 1e±120 magnitudes never overflow/underflow CLV or log-ratio
    h_ext = np.array([1.2e120, 1.2e-120], dtype=np.float64)
    l_ext = np.array([1.0e120, 1.0e-120], dtype=np.float64)
    c_ext = np.array([1.15e120, 1.15e-120], dtype=np.float64)
    clv_ext = mod._exact_clv_fp64(h_ext, l_ext, c_ext)
    lr_ext = mod._exact_log_ratio_fp64(h_ext, l_ext)
    assert bool(np.all(np.isfinite(clv_ext)))
    assert abs(float(clv_ext[0] - 0.5)) < 1e-12
    assert abs(float(clv_ext[1] - 0.5)) < 1e-12
    assert abs(float(lr_ext[0] - math.log(1.2))) < 1e-12
    assert abs(float(lr_ext[1] - math.log(1.2))) < 1e-12


def test_07_zero_ulp_fm8_partition_and_core_tail_isolation() -> None:
    p = _make_synthetic_panel(n_t=155, n_a=44, n_train_days=85)
    # Partition 17 (US): cols 0..23 (Core 0..15, Tail 16..23)
    # Partition 35 (CN): cols 24..39
    # Padding (-1): cols 40..43
    pids = np.array([17] * 24 + [35] * 16 + [-1] * 4, dtype=np.int64)
    core = np.zeros(44, dtype=np.bool_)
    core[:16] = True
    core[24:36] = True

    r_base = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=p["open_adj"],
        high_adj=p["high_adj"],
        low_adj=p["low_adj"],
        close_adj=p["close_adj"],
        active_mask=p["active_mask"],
        fm8_partition_ids=pids,
        market_1m_overlays=p["overlays"],
        base_channel_a=p["base_15"],
        dollar_vol_raw=p["dollar_vol_raw"],
        core_mask=core,
        config=p["config"],
    )
    # Padding columns strictly 0.0 across ALL restored 15:36 AND wave3f 36:43 channels!
    assert bool(np.all(r_base.wave3f_extra_7[:, 40:, :] == 0.0))
    assert bool(np.all(r_base.channel_a_out[:, 40:, 15:] == 0.0))

    # Mutate ALL Tail assets in US (16..23) + ALL of CN (24..39) + ALL padding (40..43)
    rng = np.random.default_rng(999)
    op2, hi2, lo2, cl2, dv2 = (
        p["open_adj"].copy(),
        p["high_adj"].copy(),
        p["low_adj"].copy(),
        p["close_adj"].copy(),
        p["dollar_vol_raw"].copy(),
    )
    shk = rng.uniform(0.3, 4.5, size=(155, 28))
    op2[:, 16:] *= shk
    cl2[:, 16:] *= rng.uniform(0.4, 3.0, size=(155, 28))
    hi2[:, 16:] = np.maximum(op2[:, 16:], cl2[:, 16:]) * 1.15
    lo2[:, 16:] = np.minimum(op2[:, 16:], cl2[:, 16:]) * 0.85
    dv2[:, 16:] *= rng.uniform(0.05, 50.0, size=(155, 28))

    r_mut = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=op2,
        high_adj=hi2,
        low_adj=lo2,
        close_adj=cl2,
        active_mask=p["active_mask"],
        fm8_partition_ids=pids,
        market_1m_overlays=p["overlays"],
        base_channel_a=p["base_15"],
        dollar_vol_raw=dv2,
        core_mask=core,
        config=p["config"],
    )
    # Literal 0-ULP isolation of US Core (cols 0..15) across ALL 43 channels (incl. Wave 3C 15:36)!
    _assert_0ulp(r_base.channel_a_out[:, :16, :], r_mut.channel_a_out[:, :16, :])
    _assert_0ulp(r_base.wave3f_extra_7[:, :16, :], r_mut.wave3f_extra_7[:, :16, :])
    _assert_0ulp(r_base.causal_yz_sigma[:, :16], r_mut.causal_yz_sigma[:, :16])

    # Small-Core regression (n_c = 4 < 5 & n_c = 1 < 2): MUST NEVER fall back to mixing Tail!
    row_s = np.arange(20, dtype=np.float64) * 0.1
    row_s_mut = row_s.copy()
    row_s_mut[4:] *= -50.0
    valid_s = np.ones(20, dtype=np.bool_)
    pids_s = np.full(20, 17, dtype=np.int64)
    core_4 = np.zeros(20, dtype=np.bool_)
    core_4[:4] = True
    b4_a = mod._tie_safe_blom_row_fm8(row_s, valid_s, pids_s, core_4, enforce_core_anchor=True)
    b4_b = mod._tie_safe_blom_row_fm8(row_s_mut, valid_s, pids_s, core_4, enforce_core_anchor=True)
    _assert_0ulp(b4_a[:4], b4_b[:4])

    core_1 = np.zeros(20, dtype=np.bool_)
    core_1[:1] = True
    b1_a = mod._tie_safe_blom_row_fm8(row_s, valid_s, pids_s, core_1, enforce_core_anchor=True)
    b1_b = mod._tie_safe_blom_row_fm8(row_s_mut, valid_s, pids_s, core_1, enforce_core_anchor=True)
    assert bool(np.all(b1_a == 0.0)) and bool(np.all(b1_b == 0.0))

    # Full-pipeline n_c=4 Core/Tail isolation
    p_sc = _make_synthetic_panel(n_t=95, n_a=20, n_train_days=55)
    core_sc = np.zeros(20, dtype=np.bool_)
    core_sc[:4] = True
    r_sc1 = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p_sc["session_epochs"],
        open_adj=p_sc["open_adj"],
        high_adj=p_sc["high_adj"],
        low_adj=p_sc["low_adj"],
        close_adj=p_sc["close_adj"],
        active_mask=p_sc["active_mask"],
        fm8_partition_ids=pids_s,
        market_1m_overlays=p_sc["overlays"],
        core_mask=core_sc,
        config=p_sc["config"],
    )
    op_sc2 = p_sc["open_adj"].copy()
    cl_sc2 = p_sc["close_adj"].copy()
    hi_sc2 = p_sc["high_adj"].copy()
    lo_sc2 = p_sc["low_adj"].copy()
    op_sc2[:, 4:] *= 3.1
    cl_sc2[:, 4:] *= 0.45
    hi_sc2[:, 4:] = np.maximum(op_sc2[:, 4:], cl_sc2[:, 4:]) * 1.1
    lo_sc2[:, 4:] = np.minimum(op_sc2[:, 4:], cl_sc2[:, 4:]) * 0.9
    r_sc2 = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p_sc["session_epochs"],
        open_adj=op_sc2,
        high_adj=hi_sc2,
        low_adj=lo_sc2,
        close_adj=cl_sc2,
        active_mask=p_sc["active_mask"],
        fm8_partition_ids=pids_s,
        market_1m_overlays=p_sc["overlays"],
        core_mask=core_sc,
        config=p_sc["config"],
    )
    _assert_0ulp(r_sc1.wave3f_extra_7[:, :4, :], r_sc2.wave3f_extra_7[:, :4, :])


def test_08_gap_reset_post_reserve_0ulp_and_1900_session_subnormal_ewm_guard() -> None:
    # 1) Pre-Reserve (13080..13148) + post-Reserve (14610..14699): >30d gap resets state 0-ULP!
    ep_pre = np.arange(13080, 13149, dtype=np.int64)  # 69 days (< 13149)
    ep_post = np.arange(14610, 14710, dtype=np.int64)  # 100 days (> 14609)
    ep = np.concatenate([ep_pre, ep_post])
    p = _make_synthetic_panel(n_t=ep.size, n_a=24, start_day=17000, n_train_days=80)
    cfg = mod.Wave3FTierASignalConfig(
        enabled=True,
        pca_window=25,
        pca_k=3,
        pca_stride=5,
        train_cutoff_day=17149,
        max_allowed_day=mod.DEV_END_EPOCH_DAY,
        min_train_obs=50,
    )
    r1 = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=ep,
        open_adj=p["open_adj"],
        high_adj=p["high_adj"],
        low_adj=p["low_adj"],
        close_adj=p["close_adj"],
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        market_1m_overlays=p["overlays"],
        config=cfg,
    )
    # Wildly corrupt ALL pre-Reserve prices! Post-Reserve outputs must be 0-ULP identical!
    op2, hi2, lo2, cl2 = (
        p["open_adj"].copy(),
        p["high_adj"].copy(),
        p["low_adj"].copy(),
        p["close_adj"].copy(),
    )
    op2[: ep_pre.size] *= 9.5
    hi2[: ep_pre.size] *= 11.0
    lo2[: ep_pre.size] *= 0.2
    cl2[: ep_pre.size] *= 4.3
    r2 = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=ep,
        open_adj=op2,
        high_adj=hi2,
        low_adj=lo2,
        close_adj=cl2,
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        market_1m_overlays=p["overlays"],
        config=cfg,
    )
    _assert_0ulp(r1.wave3f_extra_7[ep_pre.size :], r2.wave3f_extra_7[ep_pre.size :])
    _assert_0ulp(r1.causal_yz_sigma[ep_pre.size :], r2.causal_yz_sigma[ep_pre.size :])

    # 2) Subnormal EWM guard over 1,900 consecutive quiet sessions
    t_q = 1950
    ep_q = np.arange(15000, 15000 + t_q, dtype=np.int64)
    arr_q = np.full((t_q, 2), np.nan, dtype=np.float64)
    arr_q[0] = [0.25, 0.75]
    ewm_q = mod._ewm_causal_subnormal_safe(arr_q, ep_q, halflife=2.0)
    assert bool(np.all(np.isfinite(ewm_q)))
    # Value must remain anchored near [0.25, 0.75] without subnormal stall to 1.0 or NaN!
    assert abs(float(ewm_q[-1, 0]) - 0.25) < 1e-6
    assert abs(float(ewm_q[-1, 1]) - 0.75) < 1e-6


def test_09_hostile_closed_allowlist_masked_memoryview_fp16_wrappers_and_dag_oom() -> None:
    class _HostileSeq(Sequence):
        def __init__(self, a: np.ndarray) -> None:
            self._a = a

        def __getitem__(self, idx: int) -> Any:
            return self._a[idx]

        def __len__(self) -> int:
            return len(self._a)

        def __array__(self, dtype: Any = None) -> np.ndarray:
            return self._a

    arr = np.ones((4, 4), dtype=np.float64)
    with pytest.raises(mod.Wave3FSignalSealError, match="MASKED_ARRAY_FORBIDDEN"):
        mod._as_strict_fp64(np.ma.masked_array(arr), "x")
    with pytest.raises(mod.Wave3FSignalSealError, match="MEMORYVIEW_FORBIDDEN"):
        mod._as_strict_fp64(memoryview(arr), "x")
    with pytest.raises(mod.Wave3FSignalContractError, match="FORBIDDEN_LOW_PRECISION_DTYPE"):
        mod._as_strict_fp64(arr.astype(np.float16), "x")
    with pytest.raises(mod.Wave3FSignalContractError, match="BOOL_DISGUISED_AS_FLOAT"):
        mod._as_strict_fp64(np.ones((4, 4), dtype=np.bool_), "x")
    with pytest.raises(mod.Wave3FSignalContractError, match="BOOL_DISGUISED_AS_INT"):
        mod._as_strict_int64(np.ones((4,), dtype=np.bool_), "x")
    with pytest.raises(mod.Wave3FSignalContractError, match="UNSUPPORTED_INPUT_TYPE"):
        mod._as_strict_fp64(_HostileSeq(arr), "x")
    with pytest.raises(mod.Wave3FSignalContractError, match="OBJECT_ARRAY_FORBIDDEN"):
        mod._as_strict_fp64(np.array([1.0, 2.0], dtype=object), "x")

    # Preflight element budget accommodates full US Mode-A panels (2769x15300 = 42.4M) up to 512M!
    assert mod.DEFAULT_MAX_PREFLIGHT_ELEMENTS == 536_870_912
    leaf_4 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    # 42,365,700 logical elements (exact US 2769 x 15300 panel size) MUST pass preflight!
    us_panel_42m = [[leaf_4] * 3825] * 2769  # 42,365,700 logical elements <= 536,870,912
    mod._normalize_closed_input_tree(us_panel_42m, "us_panel_42m", mode="float")
    # Anti-aliasing DAG memory bomb (> 536,870,912 elements, < 8 MiB peak!)
    nested_540m = [[leaf_4] * 15300] * 8824  # 540,028,800 logical elements > 536,870,912 cap
    dag_1e12: Any = [1.0] * 100
    for _ in range(5):
        dag_1e12 = [dag_1e12] * 100
    tracemalloc.start()
    try:
        with pytest.raises(mod.Wave3FSignalContractError, match="PREFLIGHT_ELEMENT_BUDGET"):
            mod._normalize_closed_input_tree(nested_540m, "nested", mode="float")
        with pytest.raises(mod.Wave3FSignalContractError, match="PREFLIGHT_ELEMENT_BUDGET"):
            mod._normalize_closed_input_tree(dag_1e12, "dag", mode="float")
        _, pk_b = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert pk_b < 8 * 1024 * 1024


def test_10_block_coherent_ssl_interleaver_rc3_cure_and_0ulp_off_parity() -> None:
    # Exact reproduction of Wave 3C SSL 5040-session bug (2520 DS1 + 2520 DS2)
    r_off = mod.interleave_ds1_ds2_blocks_v3f(2520, 2520, accum_steps=8, enabled=False)
    legacy = w3c_sig.interleave_ds1_ds2_indices(list(range(2520)), list(range(2520)), accum_steps=8)
    assert r_off.schedule == legacy
    assert r_off.receipt.n_domain_switches == 5039
    assert r_off.receipt.reset_rate > 0.999

    # Block-coherent accum_steps=8 -> slashes resets by 87.5% (5039 -> 629), T_eff=8.0!
    r_on8 = mod.interleave_ds1_ds2_blocks_v3f(2520, 2520, accum_steps=8, enabled=True)
    assert r_on8.receipt.bijection_verified is True
    assert r_on8.receipt.chronological_preserved is True
    assert r_on8.receipt.step_boundary_aligned is True
    assert r_on8.receipt.n_domain_switches == 629
    assert abs(r_on8.receipt.mean_contiguous_run_len - 8.0) < 1e-12
    assert r_on8.receipt.min_full_block_run_len == 8
    assert r_on8.receipt.reset_rate < 0.13

    # Block-coherent min_block_len=32 -> slashes resets by 96.9% (5039 -> 157), T_eff>=31!
    r_on32 = mod.interleave_ds1_ds2_blocks_v3f(
        2520, 2520, accum_steps=8, min_block_len=32, enabled=True
    )
    assert r_on32.receipt.bijection_verified is True
    assert r_on32.receipt.n_domain_switches == 157
    assert r_on32.receipt.min_full_block_run_len == 32
    assert r_on32.receipt.reset_rate < 0.032

    # Reject bool / negative / bad accum_steps
    with pytest.raises(mod.Wave3FSignalContractError):
        mod.interleave_ds1_ds2_blocks_v3f(True, 10, accum_steps=8)
    with pytest.raises(mod.Wave3FSignalContractError):
        mod.interleave_ds1_ds2_blocks_v3f(-1, 10, accum_steps=8)
    with pytest.raises(mod.Wave3FSignalContractError):
        mod.interleave_ds1_ds2_blocks_v3f(10, 10, accum_steps=0)
    # Duplicate stream indices MUST NOT emit bijection_verified=True!
    r_dup = mod.interleave_ds1_ds2_blocks_v3f([0, 0, 1, 2], [10, 11, 12, 13], accum_steps=2)
    assert r_dup.receipt.bijection_verified is False


@settings(
    max_examples=40, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow]
)
@given(
    n1=st.integers(min_value=0, max_value=120),
    n2=st.integers(min_value=0, max_value=120),
    acc=st.integers(min_value=1, max_value=16),
    mbl=st.one_of(st.none(), st.integers(min_value=1, max_value=24)),
)
def test_11_hypothesis_block_interleaver_bijection_chronology_and_reset_reduction(
    n1: int, n2: int, acc: int, mbl: int | None
) -> None:
    idx1 = list(range(100, 100 + n1))
    idx2 = list(range(500, 500 + n2))
    r_on = mod.interleave_ds1_ds2_blocks_v3f(
        idx1, idx2, accum_steps=acc, min_block_len=mbl, enabled=True
    )
    r_off = mod.interleave_ds1_ds2_blocks_v3f(
        idx1, idx2, accum_steps=acc, min_block_len=mbl, enabled=False
    )
    assert r_on.receipt.bijection_verified is True
    assert r_on.receipt.chronological_preserved is True
    assert len(r_on.schedule) == n1 + n2
    assert [i for t, i in r_on.schedule if t == "ds1"] == idx1
    assert [i for t, i in r_on.schedule if t == "ds2"] == idx2
    # Exact legacy OFF parity
    leg = w3c_sig.interleave_ds1_ds2_indices(idx1, idx2, accum_steps=acc)
    assert r_off.schedule == leg
    bsize = max(acc, mbl) if mbl is not None else acc
    if min(n1, n2) >= 2 * bsize and bsize >= 2:
        assert r_on.receipt.n_domain_switches < r_off.receipt.n_domain_switches
        assert r_on.receipt.min_full_block_run_len >= bsize


@settings(
    max_examples=12, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow]
)
@given(
    seed=st.integers(min_value=1, max_value=10000),
    exp_k=st.integers(min_value=-25, max_value=25),
    t_cut_off=st.integers(min_value=5, max_value=20),
)
def test_12_hypothesis_prefix_causality_and_power2_0ulp_invariance(
    seed: int, exp_k: int, t_cut_off: int
) -> None:
    p = _make_synthetic_panel(n_t=95, n_a=20, seed=seed, start_day=17060, n_train_days=55)
    t_cut = 95 - t_cut_off - 1
    r0 = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=p["open_adj"],
        high_adj=p["high_adj"],
        low_adj=p["low_adj"],
        close_adj=p["close_adj"],
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        market_1m_overlays=p["overlays"],
        core_mask=p["core_mask"],
        config=p["config"],
    )
    # 1) Exact 0-ULP power-of-2 invariance
    sc = float(2.0**exp_k)
    r_sc = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=p["open_adj"] * sc,
        high_adj=p["high_adj"] * sc,
        low_adj=p["low_adj"] * sc,
        close_adj=p["close_adj"] * sc,
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        market_1m_overlays=p["overlays"],
        core_mask=p["core_mask"],
        config=p["config"],
    )
    _assert_0ulp(r0.wave3f_extra_7, r_sc.wave3f_extra_7)

    # 2) Exact 0-ULP prefix causality
    op_m = p["open_adj"].copy()
    cl_m = p["close_adj"].copy()
    hi_m = p["high_adj"].copy()
    lo_m = p["low_adj"].copy()
    op_m[t_cut + 1 :] *= 3.0
    cl_m[t_cut + 1 :] *= 2.5
    hi_m[t_cut + 1 :] = (
        np.maximum(hi_m[t_cut + 1 :], np.maximum(op_m[t_cut + 1 :], cl_m[t_cut + 1 :])) * 1.05
    )
    lo_m[t_cut + 1 :] = (
        np.minimum(lo_m[t_cut + 1 :], np.minimum(op_m[t_cut + 1 :], cl_m[t_cut + 1 :])) * 0.95
    )
    r_m = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=op_m,
        high_adj=hi_m,
        low_adj=lo_m,
        close_adj=cl_m,
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        market_1m_overlays=p["overlays"],
        core_mask=p["core_mask"],
        config=p["config"],
    )
    _assert_0ulp(r0.wave3f_extra_7[: t_cut + 1], r_m.wave3f_extra_7[: t_cut + 1])


def test_13_enrich_splits_runner_adapter_numpy_and_zero_ulp_off() -> None:
    p = _make_synthetic_panel(n_t=100, n_a=24, n_train_days=60)
    aids = np.arange(1, 25, dtype=np.int64)
    splits = {
        "train": [
            {
                "day_int": int(p["session_epochs"][t]),
                "asset_ids": aids.copy(),
                "channel_a_features": p["base_15"][t].copy(),
            }
            for t in range(60)
        ],
        "dev": [
            {
                "day_int": int(p["session_epochs"][t]),
                "asset_ids": aids.copy(),
                "channel_a_features": p["base_15"][t].copy(),
            }
            for t in range(60, 100)
        ],
    }

    # OFF -> exact 0-ULP passthrough
    sp_off, meta_off = mod.enrich_splits_with_wave3f_tier_a_signals(splits, enabled=False)
    assert meta_off["wave3f_signals_enabled"] is False
    assert meta_off["channel_a_dim"] == 15
    _assert_0ulp(sp_off["train"][0]["channel_a_features"], p["base_15"][0])

    # ON -> exact 15 -> 43 + market_1m_head_5 + market_1m_all_7, original splits untouched!
    panel_dict = {
        "session_epochs": p["session_epochs"],
        "open_adj": p["open_adj"],
        "high_adj": p["high_adj"],
        "low_adj": p["low_adj"],
        "close_adj": p["close_adj"],
        "active_mask": p["active_mask"],
        "fm8_partition_ids": p["fm8_partition_ids"],
        "wave3c_extra_21": p["w3c_21"],
        "core_mask": p["core_mask"],
        "asset_ids": aids,
    }
    sp_on, meta_on = mod.enrich_splits_with_wave3f_tier_a_signals(
        splits,
        enabled=True,
        market_1m_overlays=p["overlays"],
        avail_ts_ns_by_key=p["avail_ts"],
        panel_ohlc_by_day=panel_dict,
        config=p["config"],
    )
    assert meta_on["wave3f_signals_enabled"] is True
    assert meta_on["channel_a_dim"] == 43
    assert sp_on["dev"][0]["channel_a_features"].shape == (24, 43)
    assert sp_on["dev"][0]["market_1m_head_5"].shape == (5,)
    assert sp_on["dev"][0]["market_1m_all_7"].shape == (7,)
    # Original split dict was NOT mutated in place!
    assert splits["dev"][0]["channel_a_features"].shape == (24, 15)
    assert "market_1m_head_5" not in splits["dev"][0]

    # [M2-CARBON-P1-02]: panel_ohlc_by_day with 15-dim base_channel_a + dollar_vol_raw
    # (or + wave3c_extra_21) must reuse stack_res.channel_a_out[:, :, 15:36] cleanly
    # without crashing 15-dim sessions!
    panel_base15_dv = {
        "session_epochs": p["session_epochs"],
        "open_adj": p["open_adj"],
        "high_adj": p["high_adj"],
        "low_adj": p["low_adj"],
        "close_adj": p["close_adj"],
        "active_mask": p["active_mask"],
        "fm8_partition_ids": p["fm8_partition_ids"],
        "base_channel_a": p["base_15"],
        "dollar_vol_raw": p["dollar_vol_raw"],
        "core_mask": p["core_mask"],
        "asset_ids": aids,
    }
    sp_b15_dv, meta_b15_dv = mod.enrich_splits_with_wave3f_tier_a_signals(
        splits,
        enabled=True,
        market_1m_overlays=p["overlays"],
        avail_ts_ns_by_key=p["avail_ts"],
        panel_ohlc_by_day=panel_base15_dv,
        config=p["config"],
    )
    assert meta_b15_dv["wave3f_signals_enabled"] is True
    assert meta_b15_dv["channel_a_dim"] == 43
    assert sp_b15_dv["dev"][0]["channel_a_features"].shape == (24, 43)
    assert bool(np.all(np.isfinite(sp_b15_dv["dev"][0]["channel_a_features"])))
    _assert_0ulp(sp_b15_dv["dev"][0]["channel_a_features"][:, :15], p["base_15"][60])
    _assert_0ulp(
        sp_b15_dv["dev"][0]["channel_a_features"][:, 36:43],
        sp_on["dev"][0]["channel_a_features"][:, 36:43],
    )

    panel_base15_w3c = dict(panel_dict)
    panel_base15_w3c["base_channel_a"] = p["base_15"]
    sp_b15_w3c, meta_b15_w3c = mod.enrich_splits_with_wave3f_tier_a_signals(
        splits,
        enabled=True,
        market_1m_overlays=p["overlays"],
        avail_ts_ns_by_key=p["avail_ts"],
        panel_ohlc_by_day=panel_base15_w3c,
        config=p["config"],
    )
    assert meta_b15_w3c["channel_a_dim"] == 43
    _assert_0ulp(
        sp_b15_w3c["dev"][0]["channel_a_features"],
        sp_on["dev"][0]["channel_a_features"],
    )

    # Strict type enforcement: reject bool/int/fp16 channel_a_features & float64/bool asset_ids!
    bad_cha_bool = {
        "train": [
            {
                "day_int": int(p["session_epochs"][0]),
                "asset_ids": aids.copy(),
                "channel_a_features": np.ones((24, 15), dtype=np.bool_),
            }
        ]
    }
    with pytest.raises(mod.Wave3FSignalContractError, match="STRICT_FP32_FP64_REQUIRED"):
        mod.enrich_splits_with_wave3f_tier_a_signals(bad_cha_bool, enabled=False)
    with pytest.raises(mod.Wave3FSignalContractError, match="STRICT_FP32_FP64_REQUIRED"):
        mod.enrich_splits_with_wave3f_tier_a_signals(
            bad_cha_bool,
            enabled=True,
            market_1m_overlays=p["overlays"],
            avail_ts_ns_by_key=p["avail_ts"],
            panel_ohlc_by_day=panel_dict,
            config=p["config"],
        )
    for bad_aids in (aids.astype(np.float64), np.ones(24, dtype=np.bool_)):
        bad_aid_splits = {
            "train": [
                {
                    "day_int": int(p["session_epochs"][0]),
                    "asset_ids": bad_aids,
                    "channel_a_features": p["base_15"][0].copy(),
                }
            ]
        }
        with pytest.raises(mod.Wave3FSignalContractError, match="STRICT_NON_BOOL_INT_REQUIRED"):
            mod.enrich_splits_with_wave3f_tier_a_signals(
                bad_aid_splits,
                enabled=True,
                market_1m_overlays=p["overlays"],
                avail_ts_ns_by_key=p["avail_ts"],
                panel_ohlc_by_day=panel_dict,
                config=p["config"],
            )


def test_14_live_mode_a_sealed_disk_readonly_smoke() -> None:
    us_dir = SEALED_ROOT / "dataset_v14_complete/panels/US"
    if not us_dir.is_dir():
        pytest.skip("Sealed Mode-A US directory unavailable")

    ep_all = np.load(us_dir / "session_epochs.npy", mmap_mode="r")
    idx_mod = np.flatnonzero((ep_all >= 14610) & (ep_all <= mod.DEV_END_EPOCH_DAY))
    ep_mod = ep_all[idx_mod].astype(np.int64)
    # 1) Load ALL 2,769 real Mode-A US sessions (2010..2020) for Tier-A 1m market overlays,
    #    verifying via PyArrow spy that ZERO Reserve rows are ever materialized from disk!
    import pyarrow.parquet as pq

    orig_read_table = pq.read_table
    reserve_rows_seen = 0

    def _spy_read_table(*args: Any, **kwargs: Any) -> Any:
        nonlocal reserve_rows_seen
        tbl = orig_read_table(*args, **kwargs)
        cols = set(tbl.column_names)
        if "session_epoch_day" in cols:
            ds = tbl["session_epoch_day"].to_numpy()
            reserve_rows_seen += int(((ds >= 13149) & (ds <= 14609)).sum())
        if "session_date" in cols:
            reserve_rows_seen += sum(
                1
                for s in tbl["session_date"].to_pylist()
                if "2006-01-01" <= str(s)[:10] <= "2009-12-31"
            )
        return tbl

    pq.read_table = _spy_read_table
    try:
        ov_vals, ov_av = mod.load_tier_a_1m_market_overlays_mode_a(
            SEALED_ROOT,
            ep_mod,
            train_cutoff_day=mod.TRAIN_END_EPOCH_DAY,
            max_allowed_day=mod.DEV_END_EPOCH_DAY,
            min_train_obs=252,
        )
    finally:
        pq.read_table = orig_read_table
    assert reserve_rows_seen == 0, f"Materialized {reserve_rows_seen} Reserve rows from Parquet!"
    for k in mod.WAVE3F_MKT_1M_7_NAMES:
        tr_fin = int(np.isfinite(ov_vals[k][ep_mod <= mod.TRAIN_END_EPOCH_DAY]).sum())
        assert tr_fin >= 1700, f"Unexpected low B10 train support on {k}: {tr_fin}"

    # 2) Build live Wave 3F signal stack on a compact 160-session x 32-liquid-asset slice!
    # Slice spans TRAIN (17040..17149, 77d) -> DEV (17533..17650, 83d) strictly <= 18627!
    idx_sub = np.flatnonzero(
        ((ep_mod >= 17040) & (ep_mod <= mod.TRAIN_END_EPOCH_DAY))
        | ((ep_mod >= 17533) & (ep_mod <= 17655))
    )
    ep_sub = ep_mod[idx_sub]
    g_sub = idx_mod[idx_sub]
    adv_0 = np.load(us_dir / "adv_usd.npy", mmap_mode="r")[int(g_sub[0])]
    act_0 = np.load(us_dir / "active_mask.npy", mmap_mode="r")[int(g_sub[0])].astype(bool)
    cand = np.flatnonzero(act_0 & np.isfinite(adv_0) & (adv_0 > 0))
    top32 = cand[np.argsort(adv_0[cand])[-32:]]

    op = np.load(us_dir / "open_adj.npy", mmap_mode="r")[g_sub][:, top32].astype(np.float64)
    hi = np.load(us_dir / "high_adj.npy", mmap_mode="r")[g_sub][:, top32].astype(np.float64)
    lo = np.load(us_dir / "low_adj.npy", mmap_mode="r")[g_sub][:, top32].astype(np.float64)
    cl = np.load(us_dir / "close_adj.npy", mmap_mode="r")[g_sub][:, top32].astype(np.float64)
    dv = np.load(us_dir / "dollar_vol_raw.npy", mmap_mode="r")[g_sub][:, top32].astype(np.float64)
    ac = np.load(us_dir / "active_mask.npy", mmap_mode="r")[g_sub][:, top32].astype(bool)
    ov_sub = {k: v[idx_sub] for k, v in ov_vals.items()}
    av_sub = {k: v[idx_sub] for k, v in ov_av.items()}
    base_15 = np.zeros((ep_sub.size, 32, 15), dtype=np.float32)

    cfg = mod.Wave3FTierASignalConfig(
        enabled=True,
        pca_window=30,
        pca_k=4,
        pca_stride=5,
        train_cutoff_day=mod.TRAIN_END_EPOCH_DAY,
        max_allowed_day=mod.DEV_END_EPOCH_DAY,
        min_train_obs=50,
    )
    res_live = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=ep_sub,
        open_adj=op,
        high_adj=hi,
        low_adj=lo,
        close_adj=cl,
        active_mask=ac,
        fm8_partition_ids=np.full(32, 17, dtype=np.int64),
        market_1m_overlays=ov_sub,
        avail_ts_ns_by_key=av_sub,
        base_channel_a=base_15,
        dollar_vol_raw=dv,
        source_names=(
            "dataset_v14_complete/panels/US",
            "v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/market_session_1m_rescued_fp64.parquet",
            "wave2_overlays/modeA_pre2024/w2_us_equity_physics_intraday.parquet",
        ),
        config=cfg,
    )
    assert res_live.channel_a_out.shape == (ep_sub.size, 32, 43)
    assert bool(np.all(np.isfinite(res_live.channel_a_out)))
    assert bool(np.all(np.isfinite(res_live.market_1m_head_5)))
    assert res_live.receipt["b10_verified"] is True
    assert res_live.receipt["pit_verified"] is True
    assert res_live.receipt["wave3c_21_restored"] is True
    # Confirm non-trivial signal variance on live US DEV sessions
    dev_extra = res_live.wave3f_extra_7[ep_sub >= 17533]
    assert float(np.std(dev_extra[:, :, 0])) > 0.3
    assert float(np.std(dev_extra[:, :, 1])) > 0.3
    assert float(np.std(dev_extra[:, :, 3])) > 0.3


def test_15_zero_ulp_pca_invariance_to_inactive_future_ipo_columns() -> None:
    """Defect #2 (#1815 P0-4/#1821 P0-2): Active-only PCA yields 0-ULP future-IPO invariance."""
    p = _make_synthetic_panel(n_t=155, n_a=30, n_train_days=85)
    rng = np.random.default_rng(31415)
    n_pre, n_post = 15, 25

    def _pad_future_ipos(mat: np.ndarray, *, is_mask: bool = False) -> np.ndarray:
        if is_mask:
            return np.concatenate(
                [
                    np.zeros((mat.shape[0], n_pre), dtype=np.bool_),
                    mat,
                    np.zeros((mat.shape[0], n_post), dtype=np.bool_),
                ],
                axis=1,
            )
        # Fill inactive future-IPO columns with hostile junk/large prices (must NEVER leak!)
        junk_pre = rng.uniform(5.0, 5000.0, size=(mat.shape[0], n_pre))
        junk_post = rng.uniform(5.0, 5000.0, size=(mat.shape[0], n_post))
        return np.concatenate([junk_pre, mat, junk_post], axis=1)

    op_aug = _pad_future_ipos(p["open_adj"])
    hi_aug = _pad_future_ipos(p["high_adj"])
    lo_aug = _pad_future_ipos(p["low_adj"])
    cl_aug = _pad_future_ipos(p["close_adj"])
    act_aug = _pad_future_ipos(p["active_mask"], is_mask=True)
    pids_aug = np.concatenate(
        [
            np.full(n_pre, 17, dtype=np.int64),
            p["fm8_partition_ids"],
            np.full(n_post, 17, dtype=np.int64),
        ]
    )
    core_aug = np.concatenate(
        [
            np.ones(n_pre, dtype=np.bool_),
            p["core_mask"],
            np.ones(n_post, dtype=np.bool_),
        ]
    )

    for use_core in (False, True):
        r_base = mod.build_wave3f_tier_a_signal_stack(
            session_epochs=p["session_epochs"],
            open_adj=p["open_adj"],
            high_adj=p["high_adj"],
            low_adj=p["low_adj"],
            close_adj=p["close_adj"],
            active_mask=p["active_mask"],
            fm8_partition_ids=p["fm8_partition_ids"],
            market_1m_overlays=p["overlays"],
            core_mask=p["core_mask"] if use_core else None,
            config=p["config"],
        )
        r_aug = mod.build_wave3f_tier_a_signal_stack(
            session_epochs=p["session_epochs"],
            open_adj=op_aug,
            high_adj=hi_aug,
            low_adj=lo_aug,
            close_adj=cl_aug,
            active_mask=act_aug,
            fm8_partition_ids=pids_aug,
            market_1m_overlays=p["overlays"],
            core_mask=core_aug if use_core else None,
            config=p["config"],
        )
        _assert_0ulp(r_base.wave3f_extra_7, r_aug.wave3f_extra_7[:, n_pre : n_pre + 30, :])
        _assert_0ulp(r_base.causal_yz_sigma, r_aug.causal_yz_sigma[:, n_pre : n_pre + 30])
        # Inactive future-IPO columns stay strictly 0.0
        assert bool(np.all(r_aug.wave3f_extra_7[:, :n_pre, :] == 0.0))
        assert bool(np.all(r_aug.wave3f_extra_7[:, n_pre + 30 :, :] == 0.0))


def test_16_within_train_1m_overlay_0ulp_prefix_causality_and_close_window_sentinel(
    tmp_path: Path,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    # 1. Defect #3C (#1821 P1-5): Shock inside TRAIN (t >= 70 < n_train=110) gives 0-ULP on [:70]!
    p = _make_synthetic_panel(n_t=150, n_a=24, start_day=17020, n_train_days=110)
    t_shk_in_train = 70
    assert int(p["session_epochs"][t_shk_in_train]) < int(p["config"].train_cutoff_day)
    r_orig = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=p["open_adj"],
        high_adj=p["high_adj"],
        low_adj=p["low_adj"],
        close_adj=p["close_adj"],
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        market_1m_overlays=p["overlays"],
        avail_ts_ns_by_key=p["avail_ts"],
        base_channel_a=p["base_15"],
        wave3c_extra_21=p["w3c_21"],
        core_mask=p["core_mask"],
        config=p["config"],
    )
    assert (
        r_orig.receipt["overlay_standardization_mode"]
        == "causal_expanding_welford_train_frozen_dev"
    )

    ov_shk = {k: v.copy() for k, v in p["overlays"].items()}
    for val in ov_shk.values():
        val[t_shk_in_train:] = 5000.0
    r_shk = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=p["open_adj"],
        high_adj=p["high_adj"],
        low_adj=p["low_adj"],
        close_adj=p["close_adj"],
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        market_1m_overlays=ov_shk,
        avail_ts_ns_by_key=p["avail_ts"],
        base_channel_a=p["base_15"],
        wave3c_extra_21=p["w3c_21"],
        core_mask=p["core_mask"],
        config=p["config"],
    )
    _assert_0ulp(r_orig.market_1m_head_5[:t_shk_in_train], r_shk.market_1m_head_5[:t_shk_in_train])
    _assert_0ulp(r_orig.market_1m_all_7[:t_shk_in_train], r_shk.market_1m_all_7[:t_shk_in_train])
    _assert_0ulp(r_orig.wave3f_extra_7[:t_shk_in_train], r_shk.wave3f_extra_7[:t_shk_in_train])
    _assert_0ulp(r_orig.channel_a_out[:t_shk_in_train], r_shk.channel_a_out[:t_shk_in_train])

    # 2. Defect #3B (#1821 P0-6): US 1996-01-08 (day=9503) close_window_avail_ts_ns=-1 masked!
    d_1m_dir = tmp_path / "v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024"
    d_w2_dir = tmp_path / "wave2_overlays/modeA_pre2024"
    d_1m_dir.mkdir(parents=True)
    d_w2_dir.mkdir(parents=True)
    ep_syn = np.concatenate([[9503], np.arange(14610, 14680, dtype=np.int64)])
    n_s = int(ep_syn.size)
    av_good = (ep_syn + 1) * mod.DAY_NS
    cw_ts = av_good.copy()
    cw_ts[0] = -1  # exact 1996-01-08 blizzard close-window sentinel!
    cw_flag = np.ones(n_s, dtype=np.int64)
    cw_flag[0] = 0
    pq.write_table(
        pa.table(
            {
                "market": ["US"] * n_s,
                "session_epoch_day": ep_syn,
                "avail_ts_ns": av_good,
                "intraday_1m_avail": np.ones(n_s, dtype=np.int64),
                "mean_bv_1m": np.linspace(0.5, 1.5, n_s),
                "mean_rs_neg": np.linspace(0.1, 0.9, n_s),
                "close_window_avail_ts_ns": cw_ts,
                "close_window_avail_flag": cw_flag,
            }
        ),
        d_1m_dir / "market_session_1m_rescued_fp64.parquet",
    )
    from datetime import date

    ord0 = date(1970, 1, 1).toordinal()
    iso_s = [date.fromordinal(ord0 + int(d)).isoformat() for d in ep_syn.tolist()]
    pq.write_table(
        pa.table(
            {
                "market": ["US"] * n_s,
                "session_date": iso_s,
                "avail_ts_ns": av_good,
                "w2_us_1m_jv_share": np.linspace(0.1, 0.5, n_s),
                "w2_us_1m_ofi": np.linspace(-0.2, 0.2, n_s),
                "w2_us_1m_smart_money": np.linspace(-0.1, 0.3, n_s),
                "w2_us_mkt_dd_252": np.linspace(-0.2, 0.0, n_s),
                "w2_us_1m_roll_spread": np.linspace(0.01, 0.05, n_s),
            }
        ),
        d_w2_dir / "w2_us_equity_physics_intraday.parquet",
    )
    ov_syn, av_syn = mod.load_tier_a_1m_market_overlays_mode_a(
        tmp_path,
        ep_syn,
        train_cutoff_day=mod.TRAIN_END_EPOCH_DAY,
        max_allowed_day=mod.DEV_END_EPOCH_DAY,
        min_train_obs=50,
    )
    # [R2-P1-2]: ALL 6 1m-derived overlays masked (NaN, av=0) on 9503; daily dd_252 preserved!
    all_1m_keys = (
        "mean_bv_1m",
        "mean_rs_neg",
        "w2_us_1m_jv_share",
        "w2_us_1m_ofi",
        "w2_us_1m_smart_money",
        "w2_us_1m_roll_spread",
    )
    for k1m in all_1m_keys:
        assert np.isnan(ov_syn[k1m][0]), f"{k1m} leaked on 9503 blizzard: {ov_syn[k1m][0]}"
        assert int(av_syn[k1m][0]) == 0, f"{k1m} avail_ts_ns leaked on 9503"
        assert bool(np.all(np.isfinite(ov_syn[k1m][1:])))
    assert np.isfinite(ov_syn["w2_us_mkt_dd_252"][0]) and int(av_syn["w2_us_mkt_dd_252"][0]) > 0

    # Live sealed disk check on US 1996-01-08 (day=9503) if mounted
    p_live_1m = (
        SEALED_ROOT
        / "v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/"
        / "market_session_1m_rescued_fp64.parquet"
    )
    if p_live_1m.is_file():
        ep_live_check = np.concatenate([[9503], np.arange(14613, 15200, dtype=np.int64)])
        ov_l, av_l = mod.load_tier_a_1m_market_overlays_mode_a(
            SEALED_ROOT,
            ep_live_check,
            train_cutoff_day=mod.TRAIN_END_EPOCH_DAY,
            max_allowed_day=mod.DEV_END_EPOCH_DAY,
            min_train_obs=252,
        )
        for k1m in all_1m_keys:
            assert np.isnan(ov_l[k1m][0]), f"Live {k1m} leaked on US 9503: {ov_l[k1m][0]}"
            assert int(av_l[k1m][0]) == 0, f"Live {k1m} avail_ts_ns leaked on US 9503"
        # Daily w2_us_mkt_dd_252 MUST remain finite & preserved on 1996-01-08!
        assert np.isfinite(ov_l["w2_us_mkt_dd_252"][0])
        assert int(av_l["w2_us_mkt_dd_252"][0]) > 0
        assert float(ov_l["w2_us_mkt_dd_252"][0]) == pytest.approx(-0.026687406102830824, rel=1e-6)


def test_17_enrich_splits_0based_asset_id_0_hardened_sources_and_reserve_bridging() -> None:
    # 1. Defect #3D (#1821 P1-6): Omitting panel_ohlc_by_day['asset_ids'] uses 0-based [0..N-1]!
    p = _make_synthetic_panel(n_t=100, n_a=24, n_train_days=60)
    aids_0 = np.arange(0, 24, dtype=np.int64)
    splits_0 = {
        "train": [
            {
                "day_int": int(p["session_epochs"][t]),
                "asset_ids": aids_0.copy(),
                "channel_a_features": p["base_15"][t].copy(),
            }
            for t in range(60)
        ],
        "dev": [
            {
                "day_int": int(p["session_epochs"][t]),
                "asset_ids": aids_0.copy(),
                "channel_a_features": p["base_15"][t].copy(),
            }
            for t in range(60, 100)
        ],
    }
    panel_no_ids = {
        "session_epochs": p["session_epochs"],
        "open_adj": p["open_adj"],
        "high_adj": p["high_adj"],
        "low_adj": p["low_adj"],
        "close_adj": p["close_adj"],
        "active_mask": p["active_mask"],
        "fm8_partition_ids": p["fm8_partition_ids"],
        "wave3c_extra_21": p["w3c_21"],
        "core_mask": p["core_mask"],
    }
    sp_0, meta_0 = mod.enrich_splits_with_wave3f_tier_a_signals(
        splits_0,
        enabled=True,
        market_1m_overlays=p["overlays"],
        avail_ts_ns_by_key=p["avail_ts"],
        panel_ohlc_by_day=panel_no_ids,
        config=p["config"],
    )
    r_direct = mod.build_wave3f_tier_a_signal_stack(
        session_epochs=p["session_epochs"],
        open_adj=p["open_adj"],
        high_adj=p["high_adj"],
        low_adj=p["low_adj"],
        close_adj=p["close_adj"],
        active_mask=p["active_mask"],
        fm8_partition_ids=p["fm8_partition_ids"],
        market_1m_overlays=p["overlays"],
        avail_ts_ns_by_key=p["avail_ts"],
        base_channel_a=p["base_15"],
        wave3c_extra_21=p["w3c_21"],
        core_mask=p["core_mask"],
        config=p["config"],
    )
    assert meta_0["channel_a_dim"] == 43
    # Asset 0 MUST NOT be silently zeroed; matches direct stack col 0 at literal 0-ULP!
    assert float(np.max(np.abs(sp_0["dev"][0]["channel_a_features"][0, 36:43]))) > 1e-4
    _assert_0ulp(sp_0["dev"][0]["channel_a_features"][0], r_direct.channel_a_out[60, 0])

    # 2. Defect #9: Hardened source firewall & default Reserve-bridging rejection
    hardened_banned = (
        "~/panel.parquet",
        "data/optionmetrics_iv.parquet",
        "data/polygon_us.parquet",
        "data/bloomberg_px.parquet",
        "data/taq_quotes.parquet",
        "data/reserve/us.parquet",
        "data/2006/panel.parquet",
        "data/us_2024_bars.parquet",
        "data/test_2021.parquet",
        "data/20240102_bars.parquet",
        "d20240102.parquet",
        "x20210615.parquet",
        "p20080915.npy",
        "data/day_18628.parquet",
        "data/day_14000.parquet",
    )
    for bad_s in hardened_banned:
        with pytest.raises(mod.Wave3FSignalSealError):
            mod.validate_wave3f_source_names((bad_s,))
    assert mod.validate_wave3f_source_names(("wave2_overlays/modeA_pre2024/w2_2010_2020.parquet",))

    with pytest.raises(mod.Wave3FSignalSealError, match="RESERVE_BRIDGING_SEAL_BREACH"):
        mod.validate_mode_a_epochs(np.array([13148, 14610], dtype=np.int64))
    ok_ep = mod.validate_mode_a_epochs(
        np.array([13148, 14610], dtype=np.int64), forbid_reserve_bridging=False
    )
    np.testing.assert_array_equal(ok_ep, np.array([13148, 14610], dtype=np.int64))

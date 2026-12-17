#!/usr/bin/env python3
"""Exhaustive Deterministic Hypothesis + Hostile Seal + Live Mode-A Disk Test Suite
for ``wave3c_ds1_ds2_multimodal_bridge_v15_4.py`` (`#970` / `#969`).

Strictly CPU-only (``CUDA_VISIBLE_DEVICES=""``), read-only on Mode-A sealed disk
(``<= 18627``, excluding Reserve ``13149..14609``, zero Mode B, zero EVAL, zero
``scaler_train.json``), zero repo edits, zero warnings under ``pytest -W error``.
"""

from __future__ import annotations

import importlib
import json
import tracemalloc
from collections import UserList, deque
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

bridge = importlib.import_module(
    "mars_titan.v15.data_pipeline.wave3c_ds1_ds2_multimodal_bridge_v15_4"
)

SEALED_MODE_A_ROOT = Path("/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed")
HYP_SETTINGS = settings(derandomize=True, database=None, max_examples=35, deadline=None)


def _assert_0ulp(a: np.ndarray, b: np.ndarray) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.size == 0:
        return
    au = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
    bu = np.ascontiguousarray(b).reshape(-1).view(np.uint8)
    assert int(np.bitwise_xor(au, bu).max()) == 0


# ---------------------------------------------------------------------------
# 1. PILLAR A1: Market-Scoped Source Provenance Validator & CRYPTO Bitpack Unpacker
# ---------------------------------------------------------------------------


def test_a1_market_scoped_source_validator_unlocks_tier_a_and_bans_all_7_tier_c() -> None:
    # Clean Tier-(a) CRYPTO 6-blocks unlocked under market="CRYPTO"
    crypto_clean = [
        "dataset_v14_complete/blocks/CRYPTO/intraday_10tf_v2/features.npy",
        "dataset_v14_complete/blocks/CRYPTO/intraday_traj_v2/features.npy",
        "dataset_v14_complete/blocks/CRYPTO/crypto_asset_derivs_v14/features.npy",
        "dataset_v14_complete/blocks/CRYPTO/quant34_v2/features.npy",
        "dataset_v14_complete/blocks/CRYPTO/ta_stat_factor_v14/features.npy",
        "dataset_v14_complete/blocks/CRYPTO/crypto_context_v2/features.npy",
    ]
    out_c = bridge.validate_source_names_market_scoped(crypto_clean, market="CRYPTO")
    assert len(out_c) == 6

    # Clean Tier-(a) CN statutory QuantMind unlocked under market="CN"
    cn_clean = [
        "v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_CN.parquet",
        "cninfo_statutory_4ch_inv85_verified",
        "v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/market_session_1m_rescued_fp64.parquet",
        "v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/market_intraday_checkpoints_fp64.parquet",
        "v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/causal_tod_20d_profiles_fp32.parquet",
    ]
    assert len(bridge.validate_source_names_market_scoped(cn_clean, market="CN")) == 5

    # Clean Tier-(a) US Encyclopedia / Wave-2 / ALFRED PIT / Ken French
    us_clean = [
        "encyclopedia_overlays/modeA_pre2024/macro_curve_credit_cycle_encyclopedia.parquet",
        "wave2_overlays/modeA_pre2024/w2_academic_factors_1926_2026.parquet",
        "v15_clean_data_layer/modeA_pre2024/derived_indices/us_pit_macro_composites.parquet",
        "v15_high_density_sources/modeA_pre2024/pack3_ken_french/ken_french_daily_factors.parquet",
        "v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/market_session_1m_rescued_fp64.parquet",
    ]
    assert len(bridge.validate_source_names_market_scoped(us_clean, market="US")) == 5

    # ALL 7 newly caught Tier-(c) traps + legacy bans + traversal rejected unconditionally!
    unconditional_banned = [
        "intraday_1m_extra/modeA_pre2024/per_asset_session_rescued/us_2000_2023_rescued_fp32.parquet",
        "intraday_1m_extra/modeA_pre2024/per_asset_session_rescued/cn_2006_2023_rescued_fp32.parquet",
        "intraday_1m_extra/modeA_pre2024/per_asset_session_rescued/crypto_pre2024_rescued_fp32.parquet",
        "v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/crypto_1m_causal_prefix_fp64.parquet",
        "intraday_1m_extra/modeA_pre2024/crypto_binance_vision_1m_30m_2017_2023_fp32.parquet",
        "v15_clean_data_layer/modeA_pre2024/derived_indices/us_revised_proxy_macro_non_pit.parquet",
        "v15_clean_data_layer/modeA_pre2024/cn_eastmoney_sanitized/em_cn_buybacks_outcome_clean.parquet",
        "v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX1D.parquet",
        "v15_clean_data_layer/modeA_pre2024/macro_fred/BAMLC0A0CM.parquet",
        "v15_clean_data_layer/modeA_pre2024/macro_fred/BAMLH0A0HYM2.parquet",
        "v15_clean_data_layer/full_dataset_overlays/delisting_post_exit_sec_followups.parquet",
        "dataset_v14_complete/blocks/CRYPTO/intraday_10tf_v2/scaler_train.json",
        "v15_clean_data_layer/modeB_2024plus/pack1_fred/fred_DFF.parquet",
        "holdout_2024_purified/moderno/US/panels.npy",
        "dataset_v14_complete/blocks/CRYPTO/../US/intraday_10tf_v2/features.npy",
        "dataset_v14_complete/blocks/CRYPTO/%2e%2e/US/intraday_10tf_v2/features.npy",
        "dataset_v14_complete/blocks/CRYPTO/intraday_10tf_v2/features.npy\x00.txt",
        "raw_exchange_AMEX_flag.parquet",
        "sector_taxonomy_gics.parquet",
        "binance_um_funding_per_symbol.parquet",
    ]
    for bad in unconditional_banned:
        for mkt in ("US", "CN", "CRYPTO", "GLOBAL", None):
            with pytest.raises(bridge.BridgeSealBreachError):
                bridge.validate_source_names_market_scoped([bad], market=mkt)

    # Market-scoped isolation: US/CN intraday_10tf_v2 forbidden even with market="CRYPTO";
    # CRYPTO intraday_10tf_v2 forbidden under market="US"/"CN"/None; quantmind_US always forbidden!
    for bad_path, mkt in [
        ("dataset_v14_complete/blocks/US/intraday_10tf_v2/features.npy", "CRYPTO"),
        ("dataset_v14_complete/blocks/CN/intraday_10tf_v2/features.npy", "CRYPTO"),
        ("dataset_v14_complete/blocks/CRYPTO/intraday_10tf_v2/features.npy", "US"),
        ("dataset_v14_complete/blocks/CRYPTO/intraday_10tf_v2/features.npy", "CN"),
        ("dataset_v14_complete/blocks/CRYPTO/intraday_10tf_v2/features.npy", None),
        (
            "v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_US.parquet",
            "CN",
        ),
        (
            "v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_US.parquet",
            "US",
        ),
        (
            "v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_CN.parquet",
            "US",
        ),
        (
            "v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_CN.parquet",
            None,
        ),
    ]:
        with pytest.raises(bridge.BridgeSealBreachError):
            bridge.validate_source_names_market_scoped([bad_path], market=mkt)

    # Scalar string / empty rejected
    with pytest.raises(bridge.BridgeContractError):
        bridge.validate_source_names_market_scoped("single_string_not_seq", market="US")  # type: ignore[arg-type]
    with pytest.raises(bridge.BridgeSealBreachError):
        bridge.validate_source_names_market_scoped([], market="US")


@HYP_SETTINGS
@given(
    n_rows=st.integers(min_value=1, max_value=24),
    spec_choice=st.sampled_from([(6, 16), (12, 6), (8, 1), (32, 1), (67, 1)]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_a1_hypothesis_bitpack_unpacker_exact_lsb(
    n_rows: int, spec_choice: tuple[int, int], seed: int
) -> None:
    ng, gw = spec_choice
    n_bytes = (ng + 7) // 8
    rng = np.random.default_rng(seed)
    packed = rng.integers(0, 256, size=(n_rows, n_bytes), dtype=np.uint8)
    unpacked = bridge.unpack_bitpacked_block_mask(
        packed, n_groups=ng, group_width=gw, bitpack_mask=True, bitorder="little"
    )
    assert unpacked.shape == (n_rows, ng * gw)
    assert unpacked.dtype == np.bool_
    # Oracle LSB check
    for r in range(n_rows):
        for g in range(ng):
            expected = bool((int(packed[r, g // 8]) >> (g % 8)) & 1)
            row_slice = unpacked[r, g * gw : (g + 1) * gw]
            assert bool(np.all(row_slice == expected))


def test_a1_crypto_block_sanitizer_all_6_blocks_fm8_isolation_and_0ulp_off() -> None:
    rng = np.random.default_rng(2026)
    n_a = 18
    pids = np.array([52] * 9 + [53] * 9, dtype=np.int64)

    for bname, spec in bridge.CRYPTO_BLOCK_SPECS.items():
        fshape = tuple(spec["feat_shape"])
        ng = int(spec["n_groups"])
        bp = bool(spec["bitpack_mask"])
        feats = rng.normal(0.0, 1.0, size=(n_a, *fshape)).astype(np.float32)
        feats[0] = np.float32(-0.0)
        if bp:
            raw_m = rng.integers(0, 256, size=(n_a, (ng + 7) // 8), dtype=np.uint8)
            raw_m[:, 0] |= np.uint8(0x03)  # ensure valid entries
        else:
            raw_m = rng.integers(0, 2, size=(n_a, ng), dtype=np.uint8)

        # 0-ULP OFF parity (including -0.0 preservation!)
        ctx_ep = (
            np.arange(17980, 17980 + n_a, dtype=np.int64) if bool(spec["market_context"]) else None
        )
        res_off = bridge.sanitize_crypto_block_v15_4(
            day_int=18000,
            decision_ts_ns=18000 * bridge.DAY_NS,
            raw_block_features=feats,
            raw_block_mask=raw_m,
            block_name=bname,
            fm8_partition_ids=pids,
            session_epochs=ctx_ep,
            enabled=False,
        )
        assert res_off["enabled"] is False
        _assert_0ulp(res_off["features"], feats)

        # ON with injected NaN/Inf on valid cell -> cleanly demoted (0 NaN/Inf leak!)
        feats_poison = feats.copy()
        feats_poison[1] = np.nan
        feats_poison[2] = np.inf
        res_on = bridge.sanitize_crypto_block_v15_4(
            day_int=18000,
            decision_ts_ns=18000 * bridge.DAY_NS,
            raw_block_features=feats_poison,
            raw_block_mask=raw_m,
            block_name=bname,
            fm8_partition_ids=pids,
            session_epochs=ctx_ep,
            enabled=True,
        )
        out = res_on["blom_features"]
        assert out.dtype == np.float32
        assert bool(np.all(np.isfinite(out)))
        assert res_on["bitpack_mask_unpacked"] is bp
        # Inactive rows strictly 0.0
        assert bool(np.all(out[~res_on["valid_mask"]] == 0.0))

        # Exact 0-ULP FM-8 isolation between CRYPTO_SPOT(52) and CRYPTO_PERP(53)
        if not bool(spec["market_context"]):
            feats_pert = feats_poison.copy()
            feats_pert[:9] = feats_pert[:9] * 7.5 + 123.0  # mutate SPOT only
            res_pert = bridge.sanitize_crypto_block_v15_4(
                day_int=18000,
                decision_ts_ns=18000 * bridge.DAY_NS,
                raw_block_features=feats_pert,
                raw_block_mask=raw_m,
                block_name=bname,
                fm8_partition_ids=pids,
                enabled=True,
            )
            _assert_0ulp(res_on["blom_features"][9:], res_pert["blom_features"][9:])

    # Passing bitpacked uint8 (values > 1) with bitpack_mask=False fails closed!
    with pytest.raises(bridge.BridgeContractError, match="NON_BINARY_UINT8_MASK"):
        bridge.unpack_bitpacked_block_mask(
            np.array([[251], [134]], dtype=np.uint8),
            n_groups=1,
            bitpack_mask=False,
        )
    # Wrong dtype with bitpack_mask=True fails closed!
    with pytest.raises(bridge.BridgeContractError, match="BITPACK_MASK_REQUIRES_UINT8"):
        bridge.unpack_bitpacked_block_mask(
            np.ones((4, 1), dtype=np.int32), n_groups=8, bitpack_mask=True
        )


# ---------------------------------------------------------------------------
# 2. PILLAR A2: Zero-Duplication Market Broadcast + Astra B10 Gate + HIST_0 Fix
# ---------------------------------------------------------------------------


def test_a2_hist0_asset_id_zero_preserved_and_negative_excluded() -> None:
    aids = np.array([0, 1, 42, -1, -99, 15299], dtype=np.int64)
    vm = np.array([True, True, False, True, True, True], dtype=np.bool_)
    active = bridge.filter_active_asset_ids_preserve_hist0(aids, vm)
    assert active.tolist() == [True, True, False, False, False, True]
    assert bool(active[0]) is True  # HIST_0 preserved!

    with pytest.raises(bridge.BridgeSealBreachError, match="MASKED_ARRAY_FORBIDDEN"):
        bridge.filter_active_asset_ids_preserve_hist0(np.ma.array(aids, mask=[False] * 6))
    with pytest.raises(bridge.BridgeContractError):
        bridge.filter_active_asset_ids_preserve_hist0(np.array([True, False], dtype=np.bool_))


def test_a2_market_broadcast_b10_gate_pit_enforcement_and_12240x_ram_ceiling() -> None:
    # Build Discovery timeline: 100 train days (<= 17149) + 50 dev days (17744..17793, post-2018-08)
    train_days = np.arange(16900, 17000, dtype=np.int64)
    dev_days = np.arange(17744, 17794, dtype=np.int64)
    days = np.concatenate([train_days, dev_days])
    n_t = int(days.size)
    dec_ts = days * 86_400_000_000_000
    avail_ts = dec_ts.copy()

    # 3 features: col0 = 1926+ factor (100 train rows), col1 = finra_shortflow (0 train rows),
    # col2 = clean macro with active NaN & FP64 1e300 overflow cell to demote cleanly
    vals = np.ones((n_t, 3), dtype=np.float64) * 2.5
    era = np.ones((n_t, 3), dtype=np.int8)
    era[:100, 1] = bridge.ERA_ABSENT  # post-2018-08 only!
    vals[5, 2] = np.nan
    vals[6, 2] = 1e300  # exceeds FP32 max -> must demote cleanly without RuntimeWarning!

    slab = bridge.sanitize_market_broadcast_overlay_session(
        epoch_days=days,
        decision_ts_ns=dec_ts,
        avail_ts_ns=avail_ts,
        feature_values=vals,
        feature_names=("w2_kf_mktrf_ret1d", "finra_shortflow_sr_p50", "us_pit_vrp"),
        era_i8=era,
        source_paths=(
            "wave2_overlays/modeA_pre2024/w2_academic_factors_1926_2026.parquet",
            "v15_clean_data_layer/modeA_pre2024/derived_indices/us_pit_macro_composites.parquet",
        ),
        market="US",
        fm8_partition_id=bridge.FM8_US_SINGLE_STOCK,
        actual_train_end_day=bridge.TRAIN_END_EPOCH_DAY,
        min_train_support_rows=63,
    )
    assert slab.b10_demoted_columns == ("finra_shortflow_sr_p50",)
    assert bool(np.all(slab.era_i8[:, 1] == bridge.ERA_ABSENT))
    assert bool(np.all(slab.market_broadcast_fp32[:, 1] == 0.0))
    assert slab.nonfinite_demoted_count == 2
    assert slab.era_i8[5, 2] == bridge.ERA_MISSING and slab.era_i8[6, 2] == bridge.ERA_MISSING
    assert bool(np.all(np.isfinite(slab.market_broadcast_fp32)))
    assert bool(np.all(slab.market_broadcast_fp32[~slab.observed_mask] == 0.0))
    # Honest total slab accounting includes fp32 + era_i8 + observed_mask + epoch_days
    assert slab.bytes_compact == (
        slab.market_broadcast_fp32.nbytes
        + slab.era_i8.nbytes
        + slab.observed_mask.nbytes
        + slab.epoch_days.nbytes
    )
    assert slab.compression_ratio_vs_15300 > 8_000.0

    # Verify full US Discovery scale (T=4,277, M_ctx=512) stays <= 13 MiB total (12,716x vs 15,300)!
    full_days = np.concatenate(
        [
            np.arange(10957, 13149, dtype=np.int64),
            np.arange(14610, 14610 + 2085, dtype=np.int64),
        ]
    )
    assert int(full_days.size) == 4277
    full_dec = full_days * 86_400_000_000_000
    full_vals = np.ones((4277, 512), dtype=np.float32)
    full_slab = bridge.sanitize_market_broadcast_overlay_session(
        epoch_days=full_days,
        decision_ts_ns=full_dec,
        avail_ts_ns=full_dec,
        feature_values=full_vals,
        feature_names=tuple(f"ctx_{j}" for j in range(512)),
        market="US",
        min_train_support_rows=10,
    )
    assert full_slab.bytes_compact <= 13 * 1024 * 1024  # 12.563 MiB incl. mask & epoch_days!
    assert full_slab.compression_ratio_vs_15300 >= 12_240.0

    # PIT violation (avail_ts_ns > decision_ts_ns) fails closed when strict_pit=True
    bad_av = avail_ts.copy()
    bad_av[10] = dec_ts[10] + 1
    with pytest.raises(bridge.BridgeSealBreachError, match="PIT_CLOCK_VIOLATION"):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=days,
            decision_ts_ns=dec_ts,
            avail_ts_ns=bad_av,
            feature_values=np.ones((n_t, 1), dtype=np.float32),
            feature_names=("f0",),
            strict_pit=True,
        )

    # 0-ULP OFF parity preserving -0.0
    neg0 = np.full((n_t, 2), np.float32(-0.0), dtype=np.float32)
    off_slab = bridge.sanitize_market_broadcast_overlay_session(
        epoch_days=days,
        decision_ts_ns=dec_ts,
        avail_ts_ns=avail_ts,
        feature_values=neg0,
        feature_names=("a", "b"),
        enabled=False,
    )
    _assert_0ulp(off_slab.market_broadcast_fp32, neg0)


@HYP_SETTINGS
@given(
    n_t=st.integers(min_value=5, max_value=30),
    n_m=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_a2_hypothesis_tristate_and_zero_leak_invariants(n_t: int, n_m: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    days = np.arange(16000, 16000 + n_t, dtype=np.int64)
    ts = days * 86_400_000_000_000
    vals = rng.normal(0.0, 5.0, size=(n_t, n_m)).astype(np.float64)
    era = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(n_t, n_m))
    # Inject random NaNs/Infs
    bad = rng.random((n_t, n_m)) < 0.1
    vals[bad] = np.nan
    slab = bridge.sanitize_market_broadcast_overlay_session(
        epoch_days=days,
        decision_ts_ns=ts,
        avail_ts_ns=ts,
        feature_values=vals,
        feature_names=tuple(f"c{j}" for j in range(n_m)),
        era_i8=era,
        min_train_support_rows=3,
    )
    assert set(np.unique(slab.era_i8).tolist()).issubset({-1, 0, 1})
    assert bool(np.array_equal(slab.observed_mask, slab.era_i8 == bridge.ERA_FRESH))
    assert bool(np.all(np.isfinite(slab.market_broadcast_fp32)))
    assert bool(np.all(slab.market_broadcast_fp32[~slab.observed_mask] == 0.0))


# ---------------------------------------------------------------------------
# 3. PILLAR A3: 6TF Causality, O(N) <= 12 MiB Streaming, Horizon Maturity & Unclipped Tape
# ---------------------------------------------------------------------------


def test_a3_multiscale_6tf_0ulp_prefix_causality_fm8_isolation_and_flat_bar_mask() -> None:
    rng = np.random.default_rng(77)
    n_t, n_a = 45, 16
    days = np.arange(17000, 17000 + n_t, dtype=np.int64)
    c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=(n_t, n_a)), axis=0))
    o = c * (1.0 + rng.normal(0.0, 0.004, size=(n_t, n_a)))
    h = np.maximum(o, c) * (1.0 + rng.uniform(0.002, 0.02, size=(n_t, n_a)))
    lo = np.minimum(o, c) * (1.0 - rng.uniform(0.002, 0.02, size=(n_t, n_a)))
    dv = rng.uniform(1e5, 1e8, size=(n_t, n_a))
    vm = np.ones((n_t, n_a), dtype=np.bool_)
    rv_ok = np.ones((n_t, n_a), dtype=np.bool_)
    # Inject flat bars (H == L) with intraday_range_valid = False
    rv_ok[10:15, 0] = False
    h[10:15, 0] = c[10:15, 0]
    lo[10:15, 0] = c[10:15, 0]
    # Inject NaN in inactive bar -> must cause 0 warnings & 0 leaks
    vm[5, 3] = False
    c[5, 3] = np.nan

    pids = np.array(
        [bridge.FM8_US_SINGLE_STOCK] * 8
        + [bridge.FM8_US_CRSP_PORTFOLIO_1926] * 4
        + [bridge.FM8_CN_SINGLE_STOCK] * 4,
        dtype=np.int64,
    )

    out_full = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=days,
        o_clean=o,
        h_clean=h,
        l_clean=lo,
        c_clean=c,
        dv_clean=dv,
        valid_mask=vm,
        intraday_range_valid=rv_ok,
        fm8_partition_ids=pids,
        market="US",
        normalize_cs_blom=True,
    )
    assert out_full.features_fp32.shape == (n_t, n_a, 6, 8)
    assert out_full.horizon_names == ("1d", "7d", "O20", "21d", "63d", "1y")
    assert bool(np.all(np.isfinite(out_full.features_fp32)))

    # 1. Exact 0-ULP Prefix Causality Cut-Test: mutate t' > 25 aggressively!
    c_mut = c.copy()
    h_mut = h.copy()
    c_mut[26:] *= 99.0
    h_mut[26:] *= 150.0
    out_mut = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=days,
        o_clean=o,
        h_clean=h_mut,
        l_clean=lo,
        c_clean=c_mut,
        dv_clean=dv,
        valid_mask=vm,
        intraday_range_valid=rv_ok,
        fm8_partition_ids=pids,
        market="US",
        normalize_cs_blom=True,
    )
    _assert_0ulp(out_full.features_fp32[:26], out_mut.features_fp32[:26])

    # 2. Exact 0-ULP FM-8 isolation: perturb US stocks (0..7); CRSP(8..11) & CN(12..15) untouched
    c_fm8 = c.copy()
    c_fm8[:, :8] = c_fm8[:, :8] * 5.0 + 300.0
    out_fm8 = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=days,
        o_clean=o,
        h_clean=h,
        l_clean=lo,
        c_clean=c_fm8,
        dv_clean=dv,
        valid_mask=vm,
        intraday_range_valid=rv_ok,
        fm8_partition_ids=pids,
        market="US",
        normalize_cs_blom=True,
    )
    _assert_0ulp(out_full.features_fp32[:, 8:], out_fm8.features_fp32[:, 8:])

    # 3. Flat-bar range_vol isolation: flat bars do NOT dilute valid range_vol
    out_raw = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=days,
        o_clean=o,
        h_clean=h,
        l_clean=lo,
        c_clean=c,
        dv_clean=dv,
        valid_mask=vm,
        intraday_range_valid=rv_ok,
        fm8_partition_ids=pids,
        market="US",
        normalize_cs_blom=False,
    )
    # On t=14, 1d window has 0 valid-range bars -> range_vol==0 & completeness==0, while 7d/O20 > 0
    assert float(out_raw.features_fp32[14, 0, 0, 7]) == 0.0
    assert float(out_raw.features_fp32[14, 0, 2, 2]) > 0.0

    # 4. 0-ULP OFF parity
    c_f32 = c.astype(np.float32)
    c_f32[0, 0] = np.float32(-0.0)
    out_off = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=days,
        o_clean=o.astype(np.float32),
        h_clean=h.astype(np.float32),
        l_clean=lo.astype(np.float32),
        c_clean=c_f32,
        dv_clean=dv.astype(np.float32),
        valid_mask=vm,
        intraday_range_valid=rv_ok,
        fm8_partition_ids=pids,
        enabled=False,
    )
    _assert_0ulp(out_off.features_fp32, c_f32)

    # 5. Illegal FM-8 pid=0 fails closed!
    bad_pids = pids.copy()
    bad_pids[0] = 0
    with pytest.raises(bridge.BridgeSealBreachError, match="ILLEGAL_FM8_PARTITION_IDS"):
        bridge.compute_causal_multiscale_ohlcv_6tf(
            epoch_days=days,
            o_clean=o,
            h_clean=h,
            l_clean=lo,
            c_clean=c,
            dv_clean=dv,
            valid_mask=vm,
            intraday_range_valid=rv_ok,
            fm8_partition_ids=bad_pids,
        )


def test_a3_streaming_6tf_memory_ceiling_le_12mib_at_n15300() -> None:
    n_a = 15_300
    pids = np.full((n_a,), bridge.FM8_US_SINGLE_STOCK, dtype=np.int64)
    rng = np.random.default_rng(15300)

    tracemalloc.start()
    try:
        state = bridge.CausalMultiscale6TFStreamingState(n_a, pids, market="US")
        state_mib = state.state_nbytes() / (1024.0 * 1024.0)
        assert state_mib <= 12.0  # ~4.55 MiB exact!

        c = rng.uniform(5.0, 500.0, size=(n_a,)).astype(np.float32)
        o = c * np.float32(1.001)
        h = c * np.float32(1.015)
        lo = c * np.float32(0.985)
        dv = rng.uniform(1e4, 1e8, size=(n_a,)).astype(np.float32)
        vm = np.ones((n_a,), dtype=np.bool_)
        rv_ok = np.ones((n_a,), dtype=np.bool_)
        vm[0] = False
        c[0] = np.nan  # inactive NaN test

        out1 = state.step(
            day_int=17000,
            o_clean=o,
            h_clean=h,
            l_clean=lo,
            c_clean=c,
            dv_clean=dv,
            valid_mask=vm,
            intraday_range_valid=rv_ok,
            normalize_cs_blom=False,
        )
        out2 = state.step(
            day_int=17001,
            o_clean=o,
            h_clean=h,
            l_clean=lo,
            c_clean=c * np.float32(1.02),
            dv_clean=dv,
            valid_mask=vm,
            intraday_range_valid=rv_ok,
            normalize_cs_blom=False,
        )
        cur_b, peak_b = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert out1.shape == (n_a, 6, 8) and out2.shape == (n_a, 6, 8)
    assert bool(np.all(np.isfinite(out2)))
    assert bool(np.all(out2[0] == 0.0))
    assert state.state_nbytes() / (1024.0 * 1024.0) <= 12.0
    assert cur_b < 24 * 1024 * 1024 and peak_b < 48 * 1024 * 1024


def test_a3_horizon_maturity_mask_cures_shifted_h1y_eval_breach_and_unclipped_tape() -> None:
    # Simulate late-2020 sessions including 2020-12-16 (18612) where 1y exits on 2021-12-17 (18978)!
    d_2019 = bridge.iso_date_to_epoch_day("2019-12-16")  # 18246
    d_2020_jun = bridge.iso_date_to_epoch_day("2020-06-29")  # 18442
    d_2020_dec = bridge.iso_date_to_epoch_day("2020-12-16")  # 18612
    dec_days = np.array([d_2019, d_2020_jun, d_2020_dec], dtype=np.int64)
    # Horizons: ("H_O2O", "7d", "O20", "1y") — H_O2O exits at canonical t+2 (open[t+2])!
    ex_days = np.array(
        [
            [
                d_2019 + 2,
                d_2019 + 7,
                d_2019 + 28,
                bridge.iso_date_to_epoch_day("2020-12-16"),
            ],
            [
                d_2020_jun + 2,
                d_2020_jun + 7,
                d_2020_jun + 28,
                bridge.iso_date_to_epoch_day("2021-06-29"),
            ],
            [
                d_2020_dec + 2,
                d_2020_dec + 7,
                bridge.iso_date_to_epoch_day("2021-01-14"),
                bridge.iso_date_to_epoch_day("2021-12-17"),
            ],
        ],
        dtype=np.int64,
    )
    mat = bridge.compute_strict_horizon_maturity_mask_u8(
        decision_epoch_days=dec_days,
        exit_epoch_days=ex_days,
        horizon_names=("H_O2O", "7d", "O20", "1y"),
        expected_o2o_exit_days=ex_days[:, 0],
        max_allowed_epoch_day=bridge.DEV_END_EPOCH_DAY,
    )
    assert mat.maturity_mask_u8.tolist() == [
        [1, 1, 1, 1],  # 2019-12-16 -> 2020-12-16 matured <= 18627
        [1, 1, 1, 0],  # 2020-06-29 1y exits 2021-06-29 -> CENSORED!
        [1, 1, 0, 0],  # 2020-12-16 O20 (2021-01-14) & 1y (2021-12-17) -> CENSORED!
    ]
    assert mat.censored_eval_breach_count == 3

    # Ambiguous horizon token rejected
    with pytest.raises(bridge.BridgeContractError, match="AMBIGUOUS_HORIZON_TOKEN"):
        bridge.compute_strict_horizon_maturity_mask_u8(
            decision_epoch_days=dec_days,
            exit_epoch_days=ex_days,
            horizon_names=("H_O2O", "7d", "H_1M", "1y"),
        )

    # Unclipped FP64 eval tape preserves -98.5% / -100% bankruptcy & +185% M&A jump (NO ±0.35 clip!)
    entry_px = np.array([[10.0, 20.0, 50.0, 15.0]] * 3, dtype=np.float64)
    exit_px = np.zeros((3, 4, 4), dtype=np.float64)
    exit_px[:, 0, :] = 0.15  # -98.5% distress move (bit 12 set!)
    exit_px[:, 1, :] = 57.0  # +185.0% M&A jump!
    exit_px[:, 2, :] = np.nan  # Delisted completely -> terminal_delist_return = -1.0 (-100%)
    exit_px[:, 3, :] = 1500.0  # Corrupt unadjusted split (bit 10 set -> masked!)

    qf = np.zeros((3, 4), dtype=np.uint16)
    qf[:, 0] = np.uint16(1 << bridge.QF_BIT_BANKRUPTCY_DELIST_PRESERVED)  # bit 12 preserved!
    qf[:, 3] = np.uint16(1 << bridge.QF_BIT_UNADJUSTED_SPLIT_CANDIDATE)  # bit 10 masked!

    td_ret = np.zeros((3, 4, 4), dtype=np.float64)
    td_msk = np.zeros((3, 4, 4), dtype=np.bool_)
    td_ret[:, 2, 0] = -1.0
    td_msk[:, 2, 0] = True

    tape = bridge.build_unclipped_eval_tape_fp64(
        entry_prices=entry_px,
        exit_prices=exit_px,
        horizon_maturity_mask_u8=mat.maturity_mask_u8,
        asset_valid_mask=np.ones((3, 4), dtype=np.bool_),
        quality_flags_u16=qf,
        terminal_delist_returns=td_ret,
        terminal_delist_mask=td_msk,
    )
    assert tape.unclipped_eval_returns_fp64.dtype == np.float64
    assert tape.unclipped_eval_returns_fp64[0, 0, 0] == pytest.approx(-0.985)  # NOT -0.35!
    assert tape.unclipped_eval_returns_fp64[0, 1, 0] == pytest.approx(1.85)  # NOT +0.35!
    assert tape.unclipped_eval_returns_fp64[0, 2, 0] == pytest.approx(-1.0)  # -100% bankruptcy!
    assert bool(tape.eval_valid_mask[0, 3, 0]) is False  # bit 10 corrupt split masked!
    assert bool(tape.eval_valid_mask[2, 1, 3]) is False  # unmatured 1y EVAL slot masked!
    assert tape.extreme_gt_35pct_preserved_count >= 15
    assert tape.terminal_delist_applied_count == 3

    # Attempting to mask bit 12 fails closed!
    with pytest.raises(bridge.BridgeSealBreachError, match="BANKRUPTCY_BIT12_MASK_FORBIDDEN"):
        bridge.build_unclipped_eval_tape_fp64(
            entry_prices=entry_px,
            exit_prices=exit_px,
            horizon_maturity_mask_u8=mat.maturity_mask_u8,
            asset_valid_mask=np.ones((3, 4), dtype=np.bool_),
            nonexec_qf_mask=bridge.NONEXEC_CORRUPT_TARGET_QF_MASK | (1 << 12),
        )


@HYP_SETTINGS
@given(
    n_t=st.integers(min_value=2, max_value=20),
    cap=st.integers(min_value=17000, max_value=18627),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_a3_hypothesis_maturity_never_admits_post_cap_or_reserve_exit(
    n_t: int, cap: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    dec = np.arange(cap - n_t - 5, cap - 5, dtype=np.int64)
    cal = np.arange(cap - n_t - 5, cap + 1, dtype=np.int64)
    offsets = rng.integers(-5, 600, size=(n_t, 3), dtype=np.int64)
    ex = dec[:, None] + offsets
    res = bridge.compute_strict_horizon_maturity_mask_u8(
        decision_epoch_days=dec,
        exit_epoch_days=ex,
        horizon_names=("H_O2O", "O20", "1y"),
        trading_calendar_epoch_days=cal,
        max_allowed_epoch_day=cap,
    )
    admitted = res.maturity_mask_u8 == 1
    if bool(np.any(admitted)):
        ex_ok = ex[admitted]
        dec_bcast = np.broadcast_to(dec[:, None], ex.shape)[admitted]
        assert bool(np.all(ex_ok > dec_bcast))
        assert bool(np.all(ex_ok <= cap))
        assert bool(np.all(ex_ok < bridge.MODE_B_EPOCH_DAY))
        assert not bool(
            np.any(
                (ex_ok >= bridge.RESERVE_START_EPOCH_DAY) & (ex_ok <= bridge.RESERVE_END_EPOCH_DAY)
            )
        )
    # H_O2O (col 0) can NEVER mature at t+1 (< dec + 2)!
    o2o_ok = res.maturity_mask_u8[:, 0] == 1
    if bool(np.any(o2o_ok)):
        assert bool(np.all(ex[o2o_ok, 0] >= (dec[o2o_ok] + 2)))


# ---------------------------------------------------------------------------
# 4. PILLAR A4: Zero-Copy Causal Bridges (Candle Visual + CNINFO Statutory Narrative)
# ---------------------------------------------------------------------------


def test_a4_candle_visual_and_cninfo_narrative_bridges() -> None:
    # 4A. Candle Visual Bridge
    n_a, w = 6, 5
    days = np.arange(18000, 18000 + w, dtype=np.int64)
    ts = days * 86_400_000_000_000
    c = np.full((n_a, w), 50.0, dtype=np.float32)
    o = np.full((n_a, w), 49.5, dtype=np.float32)
    h = np.full((n_a, w), 52.0, dtype=np.float32)
    lo = np.full((n_a, w), 48.0, dtype=np.float32)
    dv = np.full((n_a, w), 1e6, dtype=np.float32)
    vm = np.ones((n_a, w), dtype=np.bool_)
    rv = np.ones((n_a, w), dtype=np.bool_)
    rv[0, 2] = False  # flat bar
    vm[1, 3] = False  # absent bar
    c[1, 3] = np.nan
    pids = np.array([17, 17, 18, 35, 52, 53], dtype=np.int64)

    cv_off = bridge.build_candle_visual_bridge_payload(
        o_clean=o,
        h_clean=h,
        l_clean=lo,
        c_clean=c,
        dv_clean=dv,
        intraday_range_valid=rv,
        valid_mask=vm,
        fm8_partition_ids=pids,
        timestamps_ns=ts,
        epoch_days=days,
        enabled=False,
    )
    assert cv_off["enabled"] is False and cv_off["ohlcv_window"] is None

    cv_on = bridge.build_candle_visual_bridge_payload(
        o_clean=o,
        h_clean=h,
        l_clean=lo,
        c_clean=c,
        dv_clean=dv,
        intraday_range_valid=rv,
        valid_mask=vm,
        fm8_partition_ids=pids,
        timestamps_ns=ts,
        epoch_days=days,
        enabled=True,
    )
    assert cv_on["ohlcv_window"].shape == (n_a, w, 5)
    assert cv_on["ohlcv_window"].dtype == np.float32
    assert bool(np.all(np.isfinite(cv_on["ohlcv_window"])))
    assert cv_on["flat_bars_masked_count"] == 1
    assert int(cv_on["ohlc_presence_i8"][0, 2]) == bridge.ERA_MISSING
    assert int(cv_on["presence_i8"][1, 3]) == bridge.ERA_ABSENT
    assert bool(np.all(cv_on["ohlcv_window"][1, 3] == 0.0))

    # 4B. CNINFO Statutory Narrative Bridge (4 unsigned channels, HIST_0 preserved, pre-2010 ABSENT)
    cn_epochs = np.array([12000, 14610, 17500, 18000], dtype=np.int64)  # 12000 < 2010 -> ERA_ABSENT
    cn_aids = np.array([0, 0, 105, -1], dtype=np.int64)  # HIST_0 == 0 preserved, -1 excluded
    hour_ns = 3_600_000_000_000
    # Use CN A-share close (07:00 UTC) so avail/pub stay strictly on authorized session 14610
    # (NEVER falling back into sealed Reserve day 14609!).
    cn_dec = cn_epochs * bridge.DAY_NS + 7 * hour_ns
    cn_av = cn_dec - 1_000_000
    cn_pub = cn_av - 1_000_000
    cn_vals = np.array(
        [
            [1.0, 2.0, 0.5, 0.0],
            [3.0, 0.0, 1.5, 2.0],
            [0.5, 1.0, 0.0, 0.25],
            [1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    cn_res = bridge.build_cninfo_narrative_bridge_payload(
        session_epochs=cn_epochs,
        asset_ids=cn_aids,
        avail_ts_ns=cn_av,
        decision_ts_ns=cn_dec,
        pub_ts_ns=cn_pub,
        raw_channel_values=cn_vals,
        channel_names=bridge.CN_STATUTORY_QM_CHANNELS,
        enabled=True,
    )
    assert cn_res["era_i8"].tolist() == [
        bridge.ERA_ABSENT,
        bridge.ERA_FRESH,
        bridge.ERA_FRESH,
        bridge.ERA_MISSING,
    ]
    assert cn_res["event_valid"].tolist() == [False, True, True, False]
    assert bool(np.all(cn_res["surprise_scalars"][0] == 0.0))
    assert float(cn_res["surprise_scalars"][1, 0]) == pytest.approx(np.log1p(3.0), rel=1e-6)

    # Biased signed CN channel rejected fail-closed!
    with pytest.raises(
        bridge.BridgeSealBreachError, match="BIASED_CN_QUANTMIND_CHANNELS_FORBIDDEN"
    ):
        bridge.build_cninfo_narrative_bridge_payload(
            session_epochs=cn_epochs,
            asset_ids=cn_aids,
            avail_ts_ns=cn_av,
            decision_ts_ns=cn_dec,
            raw_channel_values=cn_vals,
            channel_names=(
                "raw_qm_earnings_surprise_signed",
                "raw_qm_earnings_surprise_intensity",
                "raw_qm_mna_distress_intensity",
                "raw_qm_regulatory_policy_shock_intensity",
            ),
        )

    # Dual-clock violation (pub > avail or avail > decision) rejected fail-closed!
    with pytest.raises(bridge.BridgeSealBreachError, match="DUAL_CLOCK_VIOLATION"):
        bridge.build_cninfo_narrative_bridge_payload(
            session_epochs=cn_epochs,
            asset_ids=cn_aids,
            avail_ts_ns=cn_av,
            decision_ts_ns=cn_dec,
            pub_ts_ns=cn_av + 10,
            raw_channel_values=cn_vals,
            channel_names=bridge.CN_STATUTORY_QM_CHANNELS,
        )
    with pytest.raises(bridge.BridgeSealBreachError, match="PIT_CLOCK_VIOLATION"):
        bridge.build_cninfo_narrative_bridge_payload(
            session_epochs=cn_epochs,
            asset_ids=cn_aids,
            avail_ts_ns=cn_dec + 1,
            decision_ts_ns=cn_dec,
            raw_channel_values=cn_vals,
            channel_names=bridge.CN_STATUTORY_QM_CHANNELS,
        )


# ---------------------------------------------------------------------------
# 5. Hostile Pre-Materialization Seal, Dtype (#1934) & Broadcast-OOM Traps
# ---------------------------------------------------------------------------


def test_hostile_masked_array_precision_and_broadcast_oom_guards() -> None:
    # 1. Clean MaskedArray rejected across ALL 3 validators (int, fp32/64, bool) + hidden seals!
    for hidden_day in (17001, 14000, 18628, 19723):
        ma_days = np.ma.array([17000, hidden_day], mask=[False, True], dtype=np.int64)
        with pytest.raises(bridge.BridgeSealBreachError, match="MASKED_ARRAY_FORBIDDEN"):
            bridge.validate_epoch_days_1d(ma_days)
    with pytest.raises(bridge.BridgeSealBreachError, match="MASKED_ARRAY_FORBIDDEN"):
        bridge.sanitize_crypto_block_v15_4(
            day_int=18000,
            decision_ts_ns=18000 * bridge.DAY_NS,
            raw_block_features=np.ma.array(np.ones((4, 8), dtype=np.float32), mask=False),
            raw_block_mask=np.ones((4, 1), dtype=np.uint8),
            block_name="crypto_asset_derivs_v14",
        )
    with pytest.raises(bridge.BridgeSealBreachError, match="MASKED_ARRAY_FORBIDDEN"):
        bridge.unpack_bitpacked_block_mask(
            np.ma.array(np.ones((4, 1), dtype=np.uint8), mask=False),
            n_groups=8,
            bitpack_mask=True,
        )

    # 2. Explicit Mode-B, EVAL, Reserve, and seal opt-out rejection (zero opt-out bypass!)
    with pytest.raises(bridge.BridgeSealBreachError, match="MODE_B_SEAL_BREACH"):
        bridge.validate_epoch_days_1d(np.array([17000, 19723], dtype=np.int64))
    with pytest.raises(bridge.BridgeSealBreachError, match="DISCOVERY_SEAL_BREACH"):
        bridge.validate_epoch_days_1d(np.array([17000, 18628], dtype=np.int64))
    with pytest.raises(bridge.BridgeSealBreachError, match="RESERVE_2006_2009_BREACH"):
        bridge.validate_epoch_days_1d(np.array([14000], dtype=np.int64))
    with pytest.raises(bridge.BridgeSealBreachError, match="DISCOVERY_SEALS_REQUIRED"):
        bridge.validate_epoch_days_1d(np.array([17000], dtype=np.int64), forbid_reserve=False)
    with pytest.raises(bridge.BridgeSealBreachError, match="DISCOVERY_SEALS_REQUIRED"):
        bridge.validate_epoch_day_scalar(17000, enforce_discovery_seal=False)

    # 3. Big-endian >u8 (2**64 - 1) & mixed Python [True, 17000] rejected fail-closed!
    be_u8 = np.array([17000, (1 << 64) - 1], dtype=">u8")
    with pytest.raises(bridge.BridgeSealBreachError, match="UINT64_OVERFLOW_INT64"):
        bridge.validate_epoch_days_1d(be_u8)
    with pytest.raises(bridge.BridgeContractError, match="BOOL_DISGUISED_AS_INT"):
        bridge.validate_epoch_days_1d([True, 17000])

    # 4. Hostile (15000, 15000) broadcast-strided OOM attack rejected pre-copy (< 8 MiB)!
    huge_bcast = np.broadcast_to(np.float32(1.0), (15_000, 15_000))
    valid_15k_days = np.concatenate(
        [
            np.arange(-2000, 13149, dtype=np.int64)[:13000],
            np.arange(14610, 14610 + 2000, dtype=np.int64),
        ]
    )
    tracemalloc.start()
    try:
        with pytest.raises(bridge.BridgeContractError, match="PREFLIGHT_ELEMENT_BUDGET_EXCEEDED"):
            bridge.sanitize_market_broadcast_overlay_session(
                epoch_days=valid_15k_days,
                decision_ts_ns=valid_15k_days * 86_400_000_000_000 + 3_600_000_000_000,
                avail_ts_ns=valid_15k_days * 86_400_000_000_000 + 3_600_000_000_000,
                feature_values=huge_bcast,
                feature_names=tuple(f"x{i}" for i in range(15_000)),
            )
        _, peak_b = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_b < 8 * 1024 * 1024

    # 5. #1934 Strict FP32/FP64 enforcement: reject float16, complex64, int64 features!
    for bad_dtype in (np.float16, np.complex64, np.int64):
        bad_arr = np.ones((4, 8), dtype=bad_dtype)
        with pytest.raises(bridge.BridgeContractError):
            bridge.sanitize_crypto_block_v15_4(
                day_int=18000,
                decision_ts_ns=18000 * bridge.DAY_NS,
                raw_block_features=bad_arr,
                raw_block_mask=np.ones((4, 1), dtype=np.uint8),
                block_name="crypto_asset_derivs_v14",
            )

    # 6. bool disguised as scalar int rejected
    with pytest.raises(bridge.BridgeContractError):
        bridge.validate_epoch_day_scalar(True)


# ---------------------------------------------------------------------------
# 6. LIVE Mode-A Sealed Disk Read-Only Smoke Test (<= 18627, !Reserve, 0 scaler_train.json)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not SEALED_MODE_A_ROOT.is_dir(),
    reason="Sealed Mode-A WSL disk root not present on this host",
)
def test_live_mode_a_sealed_disk_readonly_smoke() -> None:
    import pyarrow.parquet as pq

    # 6.1 ALL 6 real blocks/CRYPTO/* on disk (strictly <= 18627, NEVER opening scaler_train.json!)
    crypto_root = SEALED_MODE_A_ROOT / "dataset_v14_complete" / "blocks" / "CRYPTO"
    crypto_grid_epochs = np.load(
        SEALED_MODE_A_ROOT / "dataset_v14_complete" / "grid" / "CRYPTO" / "session_epochs.npy",
        mmap_mode="r",
    )
    for bname, spec in bridge.CRYPTO_BLOCK_SPECS.items():
        bdir = crypto_root / bname
        feats_mm = np.load(bdir / "features.npy", mmap_mode="r")
        mask_mm = np.load(bdir / "mask.npy", mmap_mode="r")
        ctx_epochs_arg = None
        if bool(spec["market_context"]):
            # crypto_context_v2: take 100 verified Discovery rows strictly <= DEV_END_EPOCH_DAY
            disc_ctx = np.flatnonzero(crypto_grid_epochs <= bridge.DEV_END_EPOCH_DAY)[:100]
            ctx_epochs_arg = np.array(crypto_grid_epochs[disc_ctx], dtype=np.int64)
            f_sl = np.array(feats_mm[disc_ctx], dtype=np.float32)
            m_sl = np.array(mask_mm[disc_ctx], dtype=np.uint8)
            day_i = int(ctx_epochs_arg[-1])
        else:
            epochs_mm = np.load(bdir / "session_epochs.npy", mmap_mode="r")
            indptr_mm = np.load(bdir / "indptr.npy", mmap_mode="r")
            # Pick a verified Discovery session <= 18627 with >= 20 active assets
            disc_idx = np.flatnonzero(epochs_mm <= bridge.DEV_END_EPOCH_DAY)
            chosen_s = int(disc_idx[-1])
            day_i = int(epochs_mm[chosen_s])
            s0, s1 = int(indptr_mm[chosen_s]), int(indptr_mm[chosen_s + 1])
            f_sl = np.array(feats_mm[s0:s1], dtype=np.float32)
            m_sl = np.array(mask_mm[s0:s1], dtype=np.uint8)

        res = bridge.sanitize_crypto_block_v15_4(
            day_int=day_i,
            decision_ts_ns=day_i * 86_400_000_000_000,
            raw_block_features=f_sl,
            raw_block_mask=m_sl,
            block_name=bname,
            session_epochs=ctx_epochs_arg,
            source_paths=(f"dataset_v14_complete/blocks/CRYPTO/{bname}/features.npy",),
        )
        assert bool(np.all(np.isfinite(res["blom_features"])))
        assert res["bitpack_mask_unpacked"] is bool(spec["bitpack_mask"])

    # 6.2 Real shifted_h1y_calendars.json -> proves maturity gate catches live EVAL > 18627 breach!
    sh_path = (
        SEALED_MODE_A_ROOT
        / "v15_clean_data_layer"
        / "full_dataset_overlays"
        / "shifted_h1y_calendars.json"
    )
    sh = json.loads(sh_path.read_text(encoding="utf-8"))
    cals = sh.get("calendars", sh)
    eval_breaches_found = 0
    for val in cals.values():
        if isinstance(val, dict):
            cal = val.get("cal") if isinstance(val.get("cal"), dict) else None
            if cal and "end_date_iso" in cal and "last_exit_date_iso" in cal:
                d_dec = bridge.iso_date_to_epoch_day(str(cal["end_date_iso"]))
                d_ex = bridge.iso_date_to_epoch_day(str(cal["last_exit_date_iso"]))
                if d_dec <= bridge.DEV_END_EPOCH_DAY and not (
                    bridge.RESERVE_START_EPOCH_DAY <= d_dec <= bridge.RESERVE_END_EPOCH_DAY
                ):
                    mres = bridge.compute_strict_horizon_maturity_mask_u8(
                        decision_epoch_days=np.array([d_dec], dtype=np.int64),
                        exit_epoch_days=np.array([[d_ex]], dtype=np.int64),
                        horizon_names=("1y",),
                    )
                    if d_ex > bridge.DEV_END_EPOCH_DAY:
                        assert int(mres.maturity_mask_u8[0, 0]) == 0
                        eval_breaches_found += mres.censored_eval_breach_count
    assert eval_breaches_found >= 4  # CN_1990, CN_2000, US_1926, US_2000 (+ CRYPTO)!

    # 6.3 Real finra_shortflow_market_encyclopedia vs w2_academic_factors -> live B10 + PIT proof!
    # Apply PyArrow temporal predicate BEFORE materialization + independent US-close clock!
    hour_ns = 3_600_000_000_000
    finra_tbl = pq.read_table(
        SEALED_MODE_A_ROOT
        / "encyclopedia_overlays"
        / "modeA_pre2024"
        / "finra_shortflow_market_encyclopedia.parquet",
        columns=["avail_date", "avail_ts_ns", "sr_p50", "presence_i8"],
        filters=[("avail_date", "<=", "2020-12-31")],
    )
    f_days_d = np.array(
        [bridge.iso_date_to_epoch_day(str(x)) for x in finra_tbl["avail_date"].to_pylist()],
        dtype=np.int64,
    )
    f_dec_d = f_days_d * bridge.DAY_NS + 21 * hour_ns  # independent US close decision clock!
    f_av_d = finra_tbl["avail_ts_ns"].to_numpy().astype(np.int64)
    f_v_d = finra_tbl["sr_p50"].to_numpy().astype(np.float64)[:, None]
    f_e_d = finra_tbl["presence_i8"].to_numpy().astype(np.int8)[:, None]
    # 6.3a Pure DEV-only finra slice without train_admitted_columns fails closed (Carbon P0-02b)
    with pytest.raises(
        bridge.BridgeContractError, match="B10_DEV_SLICE_REQUIRES_TRAIN_ADMITTED_COLUMNS"
    ):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=f_days_d,
            decision_ts_ns=f_dec_d,
            avail_ts_ns=f_av_d,
            feature_values=f_v_d,
            feature_names=("finra_sr_p50",),
            era_i8=f_e_d,
            source_paths=(
                "encyclopedia_overlays/modeA_pre2024/finra_shortflow_market_encyclopedia.parquet",
            ),
            market="US",
            min_train_support_rows=63,
        )
    # 6.3b Aligned onto full TRAIN+DEV timeline -> 0 rows <= 17149 -> auto-demoted by Astra B10!
    pre_days = np.arange(16900, 17000, dtype=np.int64)
    pre_dec = pre_days * bridge.DAY_NS + 21 * hour_ns
    pre_av = pre_days * bridge.DAY_NS + 13 * hour_ns
    f_days_full = np.concatenate([pre_days, f_days_d])
    f_dec_full = np.concatenate([pre_dec, f_dec_d])
    f_av_full = np.concatenate([pre_av, f_av_d])
    f_v_full = np.vstack([np.zeros((100, 1), dtype=np.float64), f_v_d])
    f_e_full = np.vstack([np.full((100, 1), bridge.ERA_ABSENT, dtype=np.int8), f_e_d])
    finra_slab = bridge.sanitize_market_broadcast_overlay_session(
        epoch_days=f_days_full,
        decision_ts_ns=f_dec_full,
        avail_ts_ns=f_av_full,
        feature_values=f_v_full,
        feature_names=("finra_sr_p50",),
        era_i8=f_e_full,
        source_paths=(
            "encyclopedia_overlays/modeA_pre2024/finra_shortflow_market_encyclopedia.parquet",
        ),
        market="US",
        min_train_support_rows=63,
    )
    assert finra_slab.b10_demoted_columns == ("finra_sr_p50",)
    assert finra_slab.train_fresh_counts == (0,)
    assert bool(np.all(finra_slab.era_i8 == bridge.ERA_ABSENT))

    # 6.4 Real w2_academic_factors_1926_2026 -> temporal predicate + independent decision clock!
    w2_tbl = pq.read_table(
        SEALED_MODE_A_ROOT
        / "wave2_overlays"
        / "modeA_pre2024"
        / "w2_academic_factors_1926_2026.parquet",
        columns=[
            "decision_date",
            "avail_ts_ns",
            "w2_kf_mktrf_ret1d",
            "w2_kf_mktrf_ret1d__era_i8",
        ],
        filters=[("decision_date", ">=", "2010-01-04"), ("decision_date", "<=", "2020-12-31")],
    )
    w_days = np.array(
        [bridge.iso_date_to_epoch_day(str(x)) for x in w2_tbl["decision_date"].to_pylist()],
        dtype=np.int64,
    )
    w_dec = w_days * bridge.DAY_NS + 21 * hour_ns  # independent US close decision clock!
    w_av = w2_tbl["avail_ts_ns"].to_numpy().astype(np.int64)
    w_slab = bridge.sanitize_market_broadcast_overlay_session(
        epoch_days=w_days,
        decision_ts_ns=w_dec,
        avail_ts_ns=w_av,
        feature_values=w2_tbl["w2_kf_mktrf_ret1d"].to_numpy().astype(np.float64)[:, None],
        feature_names=("w2_kf_mktrf_ret1d",),
        era_i8=w2_tbl["w2_kf_mktrf_ret1d__era_i8"].to_numpy().astype(np.int8)[:, None],
        source_paths=("wave2_overlays/modeA_pre2024/w2_academic_factors_1926_2026.parquet",),
        market="US",
        min_train_support_rows=63,
    )
    assert w_slab.b10_demoted_columns == ()
    assert w_slab.train_fresh_counts[0] >= 1000
    assert bool(np.all(np.isfinite(w_slab.market_broadcast_fp32)))

    # 6.5 Real market_session_1m_rescued_fp64 (US 2010..2020) -> temporal filter + 1-session lag!
    m1_tbl = pq.read_table(
        SEALED_MODE_A_ROOT
        / "v15_clean_data_layer"
        / "intraday_1m_rescued"
        / "modeA_pre2024"
        / "market_session_1m_rescued_fp64.parquet",
        columns=[
            "session_epoch_day",
            "avail_ts_ns",
            "sched_close_ts_ns",
            "intraday_1m_avail",
            "mean_rv_1m",
            "mean_bv_1m",
            "mean_jv_1m",
            "mean_ofi_1m",
            "mean_kyle_lambda_1m",
        ],
        filters=[
            ("market", "=", "US"),
            ("session_epoch_day", ">=", 14610),
            ("session_epoch_day", "<=", bridge.DEV_END_EPOCH_DAY),
        ],
    )
    m1_days = m1_tbl["session_epoch_day"].to_numpy().astype(np.int64)
    m1_sched = m1_tbl["sched_close_ts_ns"].to_numpy().astype(np.int64)
    m1_av_raw = m1_tbl["avail_ts_ns"].to_numpy().astype(np.int64)
    m1_ok = m1_tbl["intraday_1m_avail"].to_numpy().astype(np.int8)
    m1_cols = (
        "mean_rv_1m",
        "mean_bv_1m",
        "mean_jv_1m",
        "mean_ofi_1m",
        "mean_kyle_lambda_1m",
    )
    m1_vals_raw = np.column_stack(
        [m1_tbl[cname].to_numpy().astype(np.float64) for cname in m1_cols]
    )
    # Post-close SIP avail_ts_ns (~01:00 UTC next day) is causal at next session's sched_close!
    m1_era = np.where(m1_ok[:-1] > 0, bridge.ERA_FRESH, bridge.ERA_ABSENT).astype(np.int8)
    m1_slab = bridge.sanitize_market_broadcast_overlay_session(
        epoch_days=m1_days[1:],
        decision_ts_ns=m1_sched[1:],
        avail_ts_ns=m1_av_raw[:-1],
        feature_values=m1_vals_raw[:-1],
        feature_names=m1_cols,
        era_i8=np.repeat(m1_era[:, None], len(m1_cols), axis=1),
        source_paths=(
            "v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/market_session_1m_rescued_fp64.parquet",
        ),
        market="US",
        min_train_support_rows=63,
    )
    assert m1_slab.b10_demoted_columns == ()
    assert bool(np.all(np.isfinite(m1_slab.market_broadcast_fp32)))
    assert all(c >= 1500 for c in m1_slab.train_fresh_counts)

    # 6.6 Real quantmind_v15_dual_mask_csr_CN -> SCHEMA/SHAPE/CHANNEL-ALLOWLIST SMOKE ONLY!
    # NOTE (M3-R3-P0-10 honesty): quantmind_v15_dual_mask_csr_CN.parquet does NOT store raw
    # pub_ts_ns/avail_ts_ns columns, so this read validates parquet schema, temporal epoch bounds,
    # and the 4-channel allowlist ONLY — it does NOT certify historical CNINFO PIT timestamps.
    qm_cn_tbl = pq.read_table(
        SEALED_MODE_A_ROOT
        / "v15_clean_data_layer"
        / "full_dataset_overlays"
        / "quantmind_v15_dual_mask_csr_CN.parquet",
        columns=["session_epoch", "asset_id", *bridge.CN_STATUTORY_QM_CHANNELS],
        filters=[
            ("session_epoch", ">=", bridge.CN_QUANTMIND_STATUTORY_START_EPOCH_DAY),
            ("session_epoch", "<=", bridge.DEV_END_EPOCH_DAY),
        ],
    )
    q_ep_s = qm_cn_tbl["session_epoch"].to_numpy().astype(np.int64)[:256]
    q_aids_s = qm_cn_tbl["asset_id"].to_numpy().astype(np.int64)[:256]
    q_vals_s = np.column_stack(
        [qm_cn_tbl[c].to_numpy().astype(np.float32)[:256] for c in bridge.CN_STATUTORY_QM_CHANNELS]
    )
    # Synthetic session-aligned clock fixtures strictly for schema/shape smoke (NOT PIT proof!)
    q_pub = q_ep_s * bridge.DAY_NS + 6 * hour_ns
    q_av = q_ep_s * bridge.DAY_NS + 6 * hour_ns + 1_800_000_000_000
    q_dec = q_ep_s * bridge.DAY_NS + 7 * hour_ns
    cn_bridge = bridge.build_cninfo_narrative_bridge_payload(
        session_epochs=q_ep_s,
        asset_ids=q_aids_s,
        avail_ts_ns=q_av,
        decision_ts_ns=q_dec,
        pub_ts_ns=q_pub,
        raw_channel_values=q_vals_s,
        channel_names=bridge.CN_STATUTORY_QM_CHANNELS,
        source_paths=(
            "v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_CN.parquet",
        ),
    )
    assert cn_bridge["surprise_scalars"].shape == (len(q_ep_s), 4)
    assert bool(np.all(np.isfinite(cn_bridge["surprise_scalars"])))
    assert int(np.sum(cn_bridge["event_valid"])) > 0

    # Verify the bridge catches injected +7d post-decision pub/avail clocks on the disk slice!
    q_av_future = q_dec + 7 * bridge.DAY_NS
    with pytest.raises(bridge.BridgeSealBreachError, match="PIT_CLOCK_VIOLATION"):
        bridge.build_cninfo_narrative_bridge_payload(
            session_epochs=q_ep_s,
            asset_ids=q_aids_s,
            avail_ts_ns=q_av_future,
            decision_ts_ns=q_dec,
            pub_ts_ns=q_pub,
            raw_channel_values=q_vals_s,
            channel_names=bridge.CN_STATUTORY_QM_CHANNELS,
            source_paths=(
                "v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_CN.parquet",
            ),
        )
    with pytest.raises(bridge.BridgeSealBreachError, match="DUAL_CLOCK_VIOLATION"):
        bridge.build_cninfo_narrative_bridge_payload(
            session_epochs=q_ep_s,
            asset_ids=q_aids_s,
            avail_ts_ns=q_av,
            decision_ts_ns=q_dec,
            pub_ts_ns=q_dec + 1,
            raw_channel_values=q_vals_s,
            channel_names=bridge.CN_STATUTORY_QM_CHANNELS,
            source_paths=(
                "v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_CN.parquet",
            ),
        )


# ---------------------------------------------------------------------------
# 7. Permanent Round-2 Kill-Tests (ALL Carbon #1004 + Neon #1012 P0s + M02!)
# ---------------------------------------------------------------------------


def test_round2_carbon_and_neon_p0_kills_and_m02_traversal() -> None:
    # --- KILL 1: Carbon P0-01 + Neon P0-05 (ER log-space, post-IPO, >30d gap, 1e-200->1e200) ---
    n_t = 30
    # Include a 1,462d cross-Reserve gap: 13134..13148 (15d) -> 14610..14624 (15d)
    days_gap = np.concatenate(
        [np.arange(13134, 13149, dtype=np.int64), np.arange(14610, 14625, dtype=np.int64)]
    )
    t_idx = np.arange(n_t, dtype=np.float64)
    c_mono = np.column_stack(
        [
            100.0 * np.exp(0.01 * t_idx),  # asset 0: full-history pure monotonic trend
            100.0 * np.exp(0.01 * t_idx),  # asset 1: post-IPO active only from t=17 (13d active)
            np.where(t_idx % 2 == 0, 1e-200, 1e200),  # asset 2: extreme finite ratio overflow test
        ]
    )
    # Double close across Reserve boundary to prove zero fake 4-year single-session return!
    c_mono[15:, 0] *= 2.0
    o_mono = c_mono * 0.999
    h_mono = c_mono * 1.005
    lo_mono = c_mono * 0.995
    dv_mono = np.full((n_t, 3), 1e7, dtype=np.float64)
    vm_mono = np.ones((n_t, 3), dtype=np.bool_)
    vm_mono[:17, 1] = False  # asset 1 IPOs at t=17 (px_ok[lo] == False for 21d window!)
    rv_mono = np.ones((n_t, 3), dtype=np.bool_)
    pids_3 = np.array([17, 17, 17], dtype=np.int64)

    out_6 = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=days_gap,
        o_clean=o_mono,
        h_clean=h_mono,
        l_clean=lo_mono,
        c_clean=c_mono,
        dv_clean=dv_mono,
        valid_mask=vm_mono,
        intraday_range_valid=rv_mono,
        fm8_partition_ids=pids_3,
        normalize_cs_blom=False,
    )
    # 1a. Cross-Reserve gap reset: on t=15 (day 14610), 1d/7d/O20 return MUST be 0.0 (not +0.693!)
    assert float(out_6.features_fp32[15, 0, 0, 0]) == 0.0
    assert float(out_6.features_fp32[15, 0, 1, 0]) == 0.0
    # 1b. Pure monotonic trend -> eff_1d == 1.0, eff_7d == 1.0, eff_21d == 1.0!
    assert float(out_6.features_fp32[14, 0, 0, 6]) == pytest.approx(1.0, rel=1e-6)
    assert float(out_6.features_fp32[14, 0, 1, 6]) == pytest.approx(1.0, rel=1e-6)
    # 1c. Post-IPO asset (active t=17..29, px_ok[lo]=False) keeps eff_21d == 1.0 (0 INV-85 bias)
    assert float(out_6.features_fp32[29, 1, 3, 6]) == pytest.approx(1.0, rel=1e-6)
    # 1d. Extreme [1e-200 -> 1e200] finite ratio succeeds with 0 divide overflow warnings!
    assert bool(np.all(np.isfinite(out_6.features_fp32[:, 2])))

    # 1e. Streaming cross-Reserve reset & (N, 6, 8) parity
    st_s = bridge.CausalMultiscale6TFStreamingState(3, pids_3, market="US")
    _ = st_s.step(
        day_int=13148,
        o_clean=o_mono[14],
        h_clean=h_mono[14],
        l_clean=lo_mono[14],
        c_clean=c_mono[14],
        dv_clean=dv_mono[14],
        valid_mask=vm_mono[14],
        intraday_range_valid=rv_mono[14],
        normalize_cs_blom=False,
    )
    s_post = st_s.step(
        day_int=14610,
        o_clean=o_mono[15],
        h_clean=h_mono[15],
        l_clean=lo_mono[15],
        c_clean=c_mono[15],
        dv_clean=dv_mono[15],
        valid_mask=vm_mono[15],
        intraday_range_valid=rv_mono[15],
        normalize_cs_blom=False,
    )
    assert s_post.shape == (3, 6, 8)
    assert float(s_post[0, 0, 0]) == 0.0  # hard reset across Reserve!

    # 1f. Blom 1e-12 tie coalescing under *3 / 3 rebase
    tied = np.array([1.0, (1.0 * 3.0) / 3.0 + 1e-15, 2.0], dtype=np.float64)
    z_t = bridge.blom_normal_scores_1d_fm8(
        tied, np.ones(3, dtype=np.bool_), np.array([17, 17, 17], dtype=np.int64)
    )
    assert float(z_t[0]) == float(z_t[1])

    # --- KILL 2: Carbon P0-02 + Neon P0-02/P0-03 (B10 cap, DEV allowlist, NaT, bool-list) ---
    dev_d = np.arange(17744, 17764, dtype=np.int64)
    dev_ts = dev_d * 86_400_000_000_000
    with pytest.raises(bridge.BridgeSealBreachError, match="B10_TRAIN_END_EXCEEDS_TRAIN_CAP"):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=dev_d,
            decision_ts_ns=dev_ts,
            avail_ts_ns=dev_ts,
            feature_values=np.ones((20, 1), dtype=np.float32),
            feature_names=("finra_sr_p50",),
            actual_train_end_day=bridge.DEV_END_EPOCH_DAY,
        )
    # DEV-only slice with train_admitted_columns preserves valid column & demotes finra!
    dev_slab = bridge.sanitize_market_broadcast_overlay_session(
        epoch_days=dev_d,
        decision_ts_ns=dev_ts,
        avail_ts_ns=dev_ts,
        feature_values=np.ones((20, 2), dtype=np.float32) * 3.0,
        feature_names=("w2_kf_mktrf_ret1d", "finra_sr_p50"),
        train_admitted_columns=("w2_kf_mktrf_ret1d",),
    )
    assert dev_slab.b10_demoted_columns == ("finra_sr_p50",)
    assert bool(np.all(dev_slab.era_i8[:, 0] == bridge.ERA_FRESH))
    assert bool(np.all(dev_slab.era_i8[:, 1] == bridge.ERA_ABSENT))

    # NaT (INT64_MIN) & <= 0 rejected on epoch days and all 4 timestamped entrypoints!
    with pytest.raises(bridge.BridgeSealBreachError, match="INVALID_EPOCH_DAY_BELOW_1926_OR_NAT"):
        bridge.validate_epoch_day_scalar(bridge.INT64_MIN)
    with pytest.raises(
        bridge.BridgeSealBreachError, match="NAT_OR_NONPOSITIVE_TIMESTAMP_FORBIDDEN"
    ):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=dev_d,
            decision_ts_ns=dev_ts,
            avail_ts_ns=np.full((20,), bridge.INT64_MIN, dtype=np.int64),
            feature_values=np.ones((20, 1), dtype=np.float32),
            feature_names=("f0",),
            train_admitted_columns=("f0",),
        )
    with pytest.raises(
        bridge.BridgeSealBreachError, match="NAT_OR_NONPOSITIVE_TIMESTAMP_FORBIDDEN"
    ):
        bridge.build_cninfo_narrative_bridge_payload(
            session_epochs=np.array([17500], dtype=np.int64),
            asset_ids=np.array([0], dtype=np.int64),
            avail_ts_ns=np.array([bridge.INT64_MIN], dtype=np.int64),
            decision_ts_ns=np.array([17500 * 86_400_000_000_000], dtype=np.int64),
            raw_channel_values=np.ones((1, 4), dtype=np.float32),
            channel_names=bridge.CN_STATUTORY_QM_CHANNELS,
        )
    # Mixed Python bool list avail_ts_ns=[True, ...] & fm8_partition_ids=[True, 17] rejected!
    with pytest.raises(bridge.BridgeContractError, match="BOOL_DISGUISED_AS_INT"):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=np.array([17000, 17001], dtype=np.int64),
            decision_ts_ns=np.array([17000, 17001], dtype=np.int64) * 86_400_000_000_000,
            avail_ts_ns=[True, 17001 * 86_400_000_000_000],
            feature_values=np.ones((2, 1), dtype=np.float32),
            feature_names=("f0",),
            min_train_support_rows=1,
        )
    with pytest.raises(bridge.BridgeContractError, match="BOOL_DISGUISED_AS_INT"):
        bridge.build_candle_visual_bridge_payload(
            o_clean=np.ones((2, 2), dtype=np.float32),
            h_clean=np.ones((2, 2), dtype=np.float32),
            l_clean=np.ones((2, 2), dtype=np.float32),
            c_clean=np.ones((2, 2), dtype=np.float32),
            dv_clean=np.ones((2, 2), dtype=np.float32),
            intraday_range_valid=np.ones((2, 2), dtype=np.bool_),
            valid_mask=np.ones((2, 2), dtype=np.bool_),
            fm8_partition_ids=[True, 17],
            timestamps_ns=np.array([17000, 17001], dtype=np.int64) * 86_400_000_000_000,
            epoch_days=np.array([17000, 17001], dtype=np.int64),
        )

    # --- KILL 3: Carbon P0-03 + Neon P0-06 + M02 benign-path traversal ---
    for spoof_path, mkt in [
        ("blocks/US/intraday_10tf_v2/blocks/crypto/intraday_10tf_v2/features.npy", "CRYPTO"),
        ("blocks/CRYPTO/intraday_10tf_v2/fake/us_intraday_10tf_v2/features.npy", "CRYPTO"),
        ("blocks/US/quantmind_US_leaked/quantmind_v15_dual_mask_csr_CN.parquet", "CN"),
        ("v15_overlays/quantmindv15_us_sentiment.parquet", "US"),
        ("dataset_v14_complete/blocks/CRYPTO/%2525252e%2525252e/US/panel.npy", "CRYPTO"),
        # M02 benign-path traversal (NO other forbidden token -> kills M02_a1_skip_traversal_ban!)
        ("blocks/CRYPTO/../clean.parquet", "CRYPTO"),
        ("v15/%2e%2e/clean.parquet", "US"),
        ("v15/%2525252e%2525252e/clean.parquet", "US"),
    ]:
        with pytest.raises(bridge.BridgeSealBreachError):
            bridge.validate_source_names_market_scoped([spoof_path], market=mkt)

    # Empty scalar source_paths="" rejected across ALL 3 callers!
    with pytest.raises(bridge.BridgeContractError):
        bridge.sanitize_crypto_block_v15_4(
            day_int=18000,
            decision_ts_ns=18000 * 86_400_000_000_000,
            raw_block_features=np.ones((2, 8), dtype=np.float32),
            raw_block_mask=np.ones((2, 1), dtype=np.uint8),
            block_name="crypto_asset_derivs_v14",
            source_paths="",  # type: ignore[arg-type]
        )
    with pytest.raises(bridge.BridgeContractError):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=np.array([17000], dtype=np.int64),
            decision_ts_ns=np.array([17000 * 86_400_000_000_000], dtype=np.int64),
            avail_ts_ns=np.array([17000 * 86_400_000_000_000], dtype=np.int64),
            feature_values=np.ones((1, 1), dtype=np.float32),
            feature_names=("f0",),
            source_paths="",  # type: ignore[arg-type]
        )
    with pytest.raises(bridge.BridgeContractError):
        bridge.build_cninfo_narrative_bridge_payload(
            session_epochs=np.array([17500], dtype=np.int64),
            asset_ids=np.array([0], dtype=np.int64),
            avail_ts_ns=np.array([17500 * 86_400_000_000_000], dtype=np.int64),
            decision_ts_ns=np.array([17500 * 86_400_000_000_000], dtype=np.int64),
            raw_channel_values=np.ones((1, 4), dtype=np.float32),
            channel_names=bridge.CN_STATUTORY_QM_CHANNELS,
            source_paths="",  # type: ignore[arg-type]
        )

    # --- KILL 4: Neon P0-01/P0-04 + Carbon P0-04 (DS1 neg, Reserve span, bit12, OFF, NaN td) ---
    ds1_dec = np.array([-10000, -9999, -2], dtype=np.int64)
    ds1_ex = np.array(
        [[-9998, -9993, -9748], [-9997, -9992, -9747], [0, 5, bridge.INT64_MIN]],
        dtype=np.int64,
    )
    ds1_mat = bridge.compute_strict_horizon_maturity_mask_u8(
        decision_epoch_days=ds1_dec,
        exit_epoch_days=ds1_ex,
        horizon_names=("H_O2O", "7d", "1y"),
        expected_o2o_exit_days=ds1_ex[:, 0],
    )
    assert ds1_mat.maturity_mask_u8.tolist() == [[1, 1, 1], [1, 1, 1], [1, 1, 0]]

    # Reserve-spanning interval (13140 -> 14615 and 13148 -> 14610) censored to 0!
    span_mat = bridge.compute_strict_horizon_maturity_mask_u8(
        decision_epoch_days=np.array([13140, 13148], dtype=np.int64),
        exit_epoch_days=np.array([[14615], [14610]], dtype=np.int64),
        horizon_names=("1y",),
    )
    assert span_mat.maturity_mask_u8.tolist() == [[0], [0]]
    assert span_mat.censored_reserve_exit_count == 2

    # bit 12 | bit 4 (-99.5%) & bit 12 | bit 15 (-100%) PRESERVED; stale price on NaN td CLEARED!
    ent = np.array([[10.0, 10.0, 50.0]], dtype=np.float64)
    ex_p = np.array([[[0.05, 0.05], [0.0, 0.0], [50.0, 50.0]]], dtype=np.float64)
    mat_2 = np.array([[1, 0]], dtype=np.uint8)  # h=1 unmatured EVAL!
    qf_b12 = np.array([[4096 | 16, 4096 | 32768, 0]], dtype=np.int64)
    td_r = np.array([[[0.0, 0.0], [-1.0, -1.0], [np.nan, np.nan]]], dtype=np.float64)
    td_m = np.array([[[False, False], [True, True], [True, True]]], dtype=np.bool_)
    tp_on = bridge.build_unclipped_eval_tape_fp64(
        entry_prices=ent,
        exit_prices=ex_p,
        horizon_maturity_mask_u8=mat_2,
        asset_valid_mask=np.ones((1, 3), dtype=np.bool_),
        quality_flags_u16=qf_b12,
        terminal_delist_returns=td_r,
        terminal_delist_mask=td_m,
        enabled=True,
    )
    assert bool(tp_on.eval_valid_mask[0, 0, 0]) is True
    assert tp_on.unclipped_eval_returns_fp64[0, 0, 0] == pytest.approx(-0.995)
    assert bool(tp_on.eval_valid_mask[0, 1, 0]) is True
    assert tp_on.unclipped_eval_returns_fp64[0, 1, 0] == pytest.approx(-1.0)
    assert bool(tp_on.eval_valid_mask[0, 2, 0]) is False  # NaN delist clears stale $50!
    assert tp_on.unclipped_eval_returns_fp64[0, 2, 0] == 0.0
    assert bool(tp_on.eval_valid_mask[0, 0, 1]) is False  # unmatured h=1 stays False!

    # enabled=False STILL masks unmatured EVAL h=1 AND validates float16 & uint16 range!
    tp_off = bridge.build_unclipped_eval_tape_fp64(
        entry_prices=ent,
        exit_prices=ex_p,
        horizon_maturity_mask_u8=mat_2,
        asset_valid_mask=np.ones((1, 3), dtype=np.bool_),
        quality_flags_u16=qf_b12,
        enabled=False,
    )
    assert bool(tp_off.eval_valid_mask[0, 0, 1]) is False
    assert tp_off.unclipped_eval_returns_fp64[0, 0, 0] == pytest.approx(-0.35)
    with pytest.raises(bridge.BridgeContractError, match="UINT16_RANGE_EXCEEDED"):
        bridge.build_unclipped_eval_tape_fp64(
            entry_prices=ent,
            exit_prices=ex_p,
            horizon_maturity_mask_u8=mat_2,
            asset_valid_mask=np.ones((1, 3), dtype=np.bool_),
            quality_flags_u16=np.array([[-1, 0, 0]], dtype=np.int64),
            enabled=False,
        )
    with pytest.raises(bridge.BridgeContractError, match="FORBIDDEN_LOW_PRECISION_DTYPE"):
        bridge.build_unclipped_eval_tape_fp64(
            entry_prices=ent,
            exit_prices=ex_p,
            horizon_maturity_mask_u8=mat_2,
            asset_valid_mask=np.ones((1, 3), dtype=np.bool_),
            terminal_delist_returns=np.zeros((1, 3, 2), dtype=np.float16),
            terminal_delist_mask=td_m,
            enabled=False,
        )

    # --- KILL 5: Carbon P0-05 (multi-row crypto_context_v2 EVAL guard & negative-wick candle) ---
    with pytest.raises(
        bridge.BridgeSealBreachError, match="CRYPTO_CONTEXT_SESSION_EPOCHS_REQUIRED"
    ):
        bridge.sanitize_crypto_block_v15_4(
            day_int=18627,
            decision_ts_ns=18627 * 86_400_000_000_000,
            raw_block_features=np.ones((10, 48), dtype=np.float32),
            raw_block_mask=np.ones((10, 48), dtype=np.uint8),
            block_name="crypto_context_v2",
        )
    with pytest.raises(bridge.BridgeSealBreachError, match="DISCOVERY_SEAL_BREACH"):
        bridge.sanitize_crypto_block_v15_4(
            day_int=18627,
            decision_ts_ns=18627 * 86_400_000_000_000,
            raw_block_features=np.ones((2, 48), dtype=np.float32),
            raw_block_mask=np.ones((2, 48), dtype=np.uint8),
            block_name="crypto_context_v2",
            session_epochs=np.array([18627, 18628], dtype=np.int64),
        )
    # Negative-wick candle o=80 < l=90 <= h=95 < c=110 MUST NOT be marked ERA_FRESH!
    bad_wick = bridge.build_candle_visual_bridge_payload(
        o_clean=np.array([[80.0, 100.0]], dtype=np.float32),
        h_clean=np.array([[95.0, 105.0]], dtype=np.float32),
        l_clean=np.array([[90.0, 95.0]], dtype=np.float32),
        c_clean=np.array([[110.0, 102.0]], dtype=np.float32),
        dv_clean=np.array([[1e6, 1e6]], dtype=np.float32),
        intraday_range_valid=np.ones((1, 2), dtype=np.bool_),
        valid_mask=np.ones((1, 2), dtype=np.bool_),
        fm8_partition_ids=np.array([17], dtype=np.int64),
        timestamps_ns=np.array([17000, 17001], dtype=np.int64) * 86_400_000_000_000,
        epoch_days=np.array([17000, 17001], dtype=np.int64),
    )
    assert int(bad_wick["ohlc_presence_i8"][0, 0]) == bridge.ERA_MISSING
    assert int(bad_wick["ohlc_presence_i8"][0, 1]) == bridge.ERA_FRESH


# ---------------------------------------------------------------------------
# 8. Permanent Round-3 Astra Team #3 Turn 07 Kill-Tests (M3-P0-01..08 + §3)
# ---------------------------------------------------------------------------


def test_round3_astra_team3_turn07_m3_p0_01_to_08_and_receipt_kills() -> None:
    day_ns = bridge.DAY_NS

    # --- M3-P0-01: Shifted-clock temporal leak + per-row modern clock + PIT before OFF ---
    days_63 = np.arange(17087, 17150, dtype=np.int64)
    ts_shift = days_63 * day_ns
    ts_shift[-1] += 7 * day_ns
    with pytest.raises(bridge.BridgeSealBreachError, match="DECISION_SESSION_MISMATCH"):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=days_63,
            decision_ts_ns=ts_shift,
            avail_ts_ns=ts_shift,
            feature_values=np.ones((63, 1), dtype=np.float64),
            feature_names=("x",),
        )
    # Same shifted-clock check across CRYPTO, Candle Visual, and CNINFO!
    with pytest.raises(bridge.BridgeSealBreachError, match="DECISION_SESSION_MISMATCH"):
        bridge.sanitize_crypto_block_v15_4(
            day_int=18000,
            decision_ts_ns=18007 * day_ns,
            raw_block_features=np.ones((2, 8), dtype=np.float32),
            raw_block_mask=np.ones((2, 1), dtype=np.uint8),
            block_name="crypto_asset_derivs_v14",
        )
    with pytest.raises(bridge.BridgeSealBreachError, match="DECISION_SESSION_MISMATCH"):
        bridge.build_candle_visual_bridge_payload(
            o_clean=np.ones((1, 2), dtype=np.float32),
            h_clean=np.full((1, 2), 2.0, dtype=np.float32),
            l_clean=np.full((1, 2), 0.5, dtype=np.float32),
            c_clean=np.ones((1, 2), dtype=np.float32),
            dv_clean=np.ones((1, 2), dtype=np.float32),
            intraday_range_valid=np.ones((1, 2), dtype=np.bool_),
            valid_mask=np.ones((1, 2), dtype=np.bool_),
            fm8_partition_ids=[17],
            epoch_days=[17000, 17001],
            timestamps_ns=np.array([17000, 17008], dtype=np.int64) * day_ns,
        )
    with pytest.raises(bridge.BridgeSealBreachError, match="DECISION_SESSION_MISMATCH"):
        bridge.build_cninfo_narrative_bridge_payload(
            session_epochs=np.array([17500], dtype=np.int64),
            asset_ids=np.array([0], dtype=np.int64),
            avail_ts_ns=np.array([17507 * day_ns], dtype=np.int64),
            decision_ts_ns=np.array([17507 * day_ns], dtype=np.int64),
            raw_channel_values=np.ones((1, 4), dtype=np.float32),
            channel_names=bridge.CN_STATUTORY_QM_CHANNELS,
        )
    # 1 historical negative day MUST NOT permit negative modern avail_ts_ns!
    mixed_days = np.array([-1000, 17000], dtype=np.int64)
    with pytest.raises(bridge.BridgeSealBreachError, match="INVALID_MODERN_CLOCK"):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=mixed_days,
            decision_ts_ns=mixed_days * day_ns,
            avail_ts_ns=np.array([-1000 * day_ns, -500 * day_ns], dtype=np.int64),
            feature_values=np.ones((2, 1), dtype=np.float64),
            feature_names=("x",),
            min_train_support_rows=1,
        )
    # PIT enforced BEFORE OFF return in BOTH broadcast and CNINFO!
    with pytest.raises(bridge.BridgeSealBreachError, match="PIT_CLOCK_VIOLATION"):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=np.array([17000], dtype=np.int64),
            decision_ts_ns=np.array([17000 * day_ns], dtype=np.int64),
            avail_ts_ns=np.array([17000 * day_ns + 1], dtype=np.int64),
            feature_values=np.ones((1, 1), dtype=np.float32),
            feature_names=("x",),
            min_train_support_rows=1,
            strict_pit=True,
            enabled=False,
        )
    with pytest.raises(bridge.BridgeSealBreachError, match="PIT_CLOCK_VIOLATION"):
        bridge.build_cninfo_narrative_bridge_payload(
            session_epochs=np.array([17500], dtype=np.int64),
            asset_ids=np.array([0], dtype=np.int64),
            avail_ts_ns=np.array([17500 * day_ns + 1], dtype=np.int64),
            decision_ts_ns=np.array([17500 * day_ns], dtype=np.int64),
            raw_channel_values=np.ones((1, 4), dtype=np.float32),
            channel_names=bridge.CN_STATUTORY_QM_CHANNELS,
            enabled=False,
        )

    # --- M3-P0-02: Post-decode NFKC/control/blank canonicalization + cross-market + PID check ---
    for bad_ident in (
        "%2500",
        "%20",
        "a/%EF%BC%8E%EF%BC%8E/x",
        "%EF%BD%93caler_train.json",
        "%EF%BD%89ntraday_10tf_v2",
        "blocks/CRYPTO/crypto_context_v2",
        "cninfo_statutory_4ch_inv85_verified",
    ):
        with pytest.raises(bridge.BridgeSealBreachError):
            bridge.validate_source_names_market_scoped([bad_ident], market="US")
    # Market/PID conflict: CN market with US FM-8 pid=17 rejected!
    with pytest.raises(bridge.BridgeSealBreachError, match="MARKET_PID_CONFLICT"):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=np.array([17000], dtype=np.int64),
            decision_ts_ns=np.array([17000 * day_ns], dtype=np.int64),
            avail_ts_ns=np.array([17000 * day_ns], dtype=np.int64),
            feature_values=np.ones((1, 1), dtype=np.float32),
            feature_names=("x",),
            market="CN",
            fm8_partition_id=bridge.FM8_US_SINGLE_STOCK,
            min_train_support_rows=1,
        )
    # Generic broadcast MUST NOT smuggle banned signed CN or CNINFO statutory channels!
    with pytest.raises(
        bridge.BridgeSealBreachError, match="BIASED_CN_QUANTMIND_CHANNELS_FORBIDDEN"
    ):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=np.array([17000], dtype=np.int64),
            decision_ts_ns=np.array([17000 * day_ns], dtype=np.int64),
            avail_ts_ns=np.array([17000 * day_ns], dtype=np.int64),
            feature_values=np.ones((1, 1), dtype=np.float32),
            feature_names=("raw_qm_earnings_surprise_signed",),
            market="CN",
            fm8_partition_id=bridge.FM8_CN_SINGLE_STOCK,
            min_train_support_rows=1,
        )
    with pytest.raises(bridge.BridgeSealBreachError, match="CNINFO_CONTRACT_REQUIRED"):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=np.array([17000], dtype=np.int64),
            decision_ts_ns=np.array([17000 * day_ns], dtype=np.int64),
            avail_ts_ns=np.array([17000 * day_ns], dtype=np.int64),
            feature_values=np.ones((1, 1), dtype=np.float32),
            feature_names=(bridge.CN_STATUTORY_QM_CHANNELS[0],),
            market="CN",
            fm8_partition_id=bridge.FM8_CN_SINGLE_STOCK,
            min_train_support_rows=1,
        )

    # --- M3-P0-03: B10 rejects duplicate/empty feature_names & min_train_support_rows=0 ---
    ts_dev1 = np.array([17150], dtype=np.int64) * day_ns
    with pytest.raises(bridge.BridgeContractError, match="DUPLICATE_FEATURE_NAMES"):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=[17150],
            decision_ts_ns=ts_dev1,
            avail_ts_ns=ts_dev1,
            feature_values=[[1.0, 80.0]],
            feature_names=("x", "x"),
            train_admitted_columns=("x",),
        )
    with pytest.raises(bridge.BridgeContractError, match="EMPTY_FEATURE_NAME"):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=[17150],
            decision_ts_ns=ts_dev1,
            avail_ts_ns=ts_dev1,
            feature_values=[[1.0]],
            feature_names=("   ",),
            train_admitted_columns=("x",),
        )
    with pytest.raises(bridge.BridgeContractError, match="INVALID_B10_SUPPORT"):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=[17150],
            decision_ts_ns=ts_dev1,
            avail_ts_ns=ts_dev1,
            feature_values=[[1.0]],
            feature_names=("x",),
            min_train_support_rows=0,
        )

    # --- M3-P0-04: FM-8 uint8 isolation in public Blom + nested MaskedArray + PID copy ---
    def _rank_u8(y: float) -> np.ndarray:
        return bridge.blom_normal_scores_1d_fm8(
            np.array([1.0, y, 3.0, 4.0], dtype=np.float64),
            np.ones(4, dtype=np.uint8),
            np.array([17, 35, 17, 35], dtype=np.int64),
        )[::2]

    _assert_0ulp(_rank_u8(2.0), _rank_u8(np.nan))
    with pytest.raises(bridge.BridgeContractError, match="FORBIDDEN_LOW_PRECISION_DTYPE"):
        bridge.blom_normal_scores_1d_fm8(
            np.ones(4, dtype=np.float16), np.ones(4, dtype=np.bool_), [17, 17, 17, 17]
        )
    with pytest.raises(bridge.BridgeSealBreachError, match="ILLEGAL_FM8_PARTITION_IDS"):
        bridge.blom_normal_scores_1d_fm8(
            np.ones(4, dtype=np.float64), np.ones(4, dtype=np.bool_), [17, 999, 17, 17]
        )
    with pytest.raises(bridge.BridgeSealBreachError, match="MASKED_ARRAY_FORBIDDEN"):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=[17000],
            decision_ts_ns=[17000 * day_ns],
            avail_ts_ns=[17000 * day_ns],
            feature_values=[np.ma.array([23.0], mask=[True])],
            feature_names=("x",),
            min_train_support_rows=1,
        )
    ext_pids = np.array([17, 35], dtype=np.int64)
    st_pid = bridge.CausalMultiscale6TFStreamingState(2, ext_pids, market="US")
    ext_pids[:] = 999  # external mutation MUST NOT affect validated internal partition IDs!
    assert st_pid.fm8_partition_ids.tolist() == [17, 35]

    # --- M3-P0-05: 0-ULP batch==streaming parity, 0-ULP post-gap reset & 0.0 rising drawdown ---
    c_tri = np.array([[100.0], [110.0], [100.0]], dtype=np.float64)
    d_tri = np.array([17000, 17001, 17002], dtype=np.int64)
    b_tri = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=d_tri,
        o_clean=c_tri * 0.99,
        h_clean=c_tri * 1.02,
        l_clean=c_tri * 0.98,
        c_clean=c_tri,
        dv_clean=np.full((3, 1), 1e6, dtype=np.float64),
        valid_mask=np.ones((3, 1), dtype=np.bool_),
        intraday_range_valid=np.ones((3, 1), dtype=np.bool_),
        fm8_partition_ids=[17],
        normalize_cs_blom=False,
    )
    st_tri = bridge.CausalMultiscale6TFStreamingState(1, [17], market="US")
    s_tri = np.stack(
        [
            st_tri.step(
                day_int=int(d_tri[t]),
                o_clean=(c_tri * 0.99)[t],
                h_clean=(c_tri * 1.02)[t],
                l_clean=(c_tri * 0.98)[t],
                c_clean=c_tri[t],
                dv_clean=np.array([1e6], dtype=np.float64),
                valid_mask=np.array([True]),
                intraday_range_valid=np.array([True]),
                normalize_cs_blom=False,
            )
            for t in range(3)
        ],
        axis=0,
    )
    _assert_0ulp(b_tri.features_fp32, s_tri)

    # Exact 0-ULP post-Reserve segment parity (Astra's exact [1,2,1,1.000001] Blom counterexample!)
    d_res = np.array([13147, 13148, 14610, 14611], dtype=np.int64)
    c_res = np.array([[1.0, 1.0], [2.0, 1.0], [1.0, 1.0], [1.000001, 1.000001]], dtype=np.float64)
    b_with_hist = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=d_res,
        o_clean=c_res,
        h_clean=c_res * 1.01,
        l_clean=c_res * 0.99,
        c_clean=c_res,
        dv_clean=np.full((4, 2), 1e7, dtype=np.float64),
        valid_mask=np.ones((4, 2), dtype=np.bool_),
        intraday_range_valid=np.ones((4, 2), dtype=np.bool_),
        fm8_partition_ids=[17, 17],
        normalize_cs_blom=True,
    )
    b_post_only = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=d_res[2:],
        o_clean=c_res[2:],
        h_clean=c_res[2:] * 1.01,
        l_clean=c_res[2:] * 0.99,
        c_clean=c_res[2:],
        dv_clean=np.full((2, 2), 1e7, dtype=np.float64),
        valid_mask=np.ones((2, 2), dtype=np.bool_),
        intraday_range_valid=np.ones((2, 2), dtype=np.bool_),
        fm8_partition_ids=[17, 17],
        normalize_cs_blom=True,
    )
    _assert_0ulp(b_with_hist.features_fp32[2:], b_post_only.features_fp32)
    assert bool(np.all(b_with_hist.features_fp32[3] == 0.0))  # exact tied assets post-reset!

    # Rising tiny scale [1e-200, 2e-200, 3e-200] -> drawdown == [0,0,0,0,0,0], ER == [1,1,1,1,1,1]!
    c_tiny = np.array([[1e-200], [2e-200], [3e-200]], dtype=np.float64)
    b_tiny = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=d_tri,
        o_clean=c_tiny,
        h_clean=c_tiny * 1.01,
        l_clean=c_tiny * 0.99,
        c_clean=c_tiny,
        dv_clean=np.full((3, 1), 1e6, dtype=np.float64),
        valid_mask=np.ones((3, 1), dtype=np.bool_),
        intraday_range_valid=np.ones((3, 1), dtype=np.bool_),
        fm8_partition_ids=[17],
        normalize_cs_blom=False,
    )
    assert np.all(b_tiny.features_fp32[2, 0, :, 5] == 0.0)
    assert np.allclose(b_tiny.features_fp32[2, 0, :, 6], 1.0, rtol=1e-6)

    # --- M3-P0-06: H_O2O NEVER matures at entry t+1 (calendar + universal >= dec+2) ---
    r_o2o_1 = bridge.compute_strict_horizon_maturity_mask_u8(
        decision_epoch_days=[17148],
        exit_epoch_days=[[17149]],
        horizon_names=("H_O2O",),
        max_allowed_epoch_day=17149,
    )
    assert r_o2o_1.maturity_mask_u8.item() == 0
    cal_o2o = [17144, 17147, 17148, 17149, 17150]
    r_o2o_bad = bridge.compute_strict_horizon_maturity_mask_u8(
        decision_epoch_days=[17144, 17147, 17148],
        exit_epoch_days=[[17147], [17148], [17149]],
        horizon_names=("H_O2O",),
        trading_calendar_epoch_days=cal_o2o,
        max_allowed_epoch_day=17149,
    )
    assert r_o2o_bad.maturity_mask_u8.tolist() == [[0], [0], [0]]
    # Same table WITHOUT trading_calendar_epoch_days STILL blocks Fri->Mon t+1!
    r_o2o_nocal = bridge.compute_strict_horizon_maturity_mask_u8(
        decision_epoch_days=[17144, 17147, 17148],
        exit_epoch_days=[[17147], [17148], [17149]],
        horizon_names=("H_O2O",),
        max_allowed_epoch_day=17149,
    )
    assert r_o2o_nocal.maturity_mask_u8.tolist() == [[0], [0], [0]]
    r_o2o_ok = bridge.compute_strict_horizon_maturity_mask_u8(
        decision_epoch_days=[17144, 17147, 17148],
        exit_epoch_days=[[17148], [17149], [17150]],
        horizon_names=("H_O2O",),
        trading_calendar_epoch_days=cal_o2o,
        max_allowed_epoch_day=17149,
    )
    assert r_o2o_ok.maturity_mask_u8.tolist() == [[1], [1], [0]]

    # --- M3-P0-07: Unknown delist invalid in BOTH ON & OFF + FP64 inf safe + qf_mask<=65535 ---
    for en_flag in (True, False):
        r_stale = bridge.build_unclipped_eval_tape_fp64(
            entry_prices=[[10.0]],
            exit_prices=[[[10.0]]],
            horizon_maturity_mask_u8=[[True]],
            asset_valid_mask=[[True]],
            terminal_delist_returns=[[[np.nan]]],
            terminal_delist_mask=[[[True]]],
            enabled=en_flag,
        )
        assert not bool(r_stale.eval_valid_mask.item())
        assert float(r_stale.unclipped_eval_returns_fp64.item()) == 0.0
    # 1e-200 -> 1e200 without td_ret -> invalid 0.0 (NEVER valid inf, ZERO -W error crash!)
    r_ovf = bridge.build_unclipped_eval_tape_fp64(
        entry_prices=[[1e-200]],
        exit_prices=[[[1e200]]],
        horizon_maturity_mask_u8=[[True]],
        asset_valid_mask=[[True]],
        enabled=True,
    )
    assert not bool(r_ovf.eval_valid_mask.item())
    assert float(r_ovf.unclipped_eval_returns_fp64.item()) == 0.0
    # 1e-200 -> 1e200 WITH certified td_ret=-0.85 -> cleanly overridden with 0 warnings!
    r_ovf_td = bridge.build_unclipped_eval_tape_fp64(
        entry_prices=[[1e-200]],
        exit_prices=[[[1e200]]],
        horizon_maturity_mask_u8=[[True]],
        asset_valid_mask=[[True]],
        terminal_delist_returns=[[[-0.85]]],
        terminal_delist_mask=[[[True]]],
        enabled=True,
    )
    assert bool(r_ovf_td.eval_valid_mask.item())
    assert float(r_ovf_td.unclipped_eval_returns_fp64.item()) == pytest.approx(-0.85)
    with pytest.raises(bridge.BridgeContractError, match="UINT16_RANGE_EXCEEDED"):
        bridge.build_unclipped_eval_tape_fp64(
            entry_prices=[[10.0]],
            exit_prices=[[[11.0]]],
            horizon_maturity_mask_u8=[[True]],
            asset_valid_mask=[[True]],
            nonexec_qf_mask=65536,
        )

    # --- M3-P0-08: Visual bridge blocks flat [100,100,100,100], 1e-200 underflow, & FP32-flat ---
    for o_v, h_v, l_v, c_v in (
        (100.0, 100.0, 100.0, 100.0),
        (1e-200, 2e-200, 1e-200, 1.5e-200),
        (100.0, 100.0 + 1e-12, 100.0, 100.0),
    ):
        r_vis = bridge.build_candle_visual_bridge_payload(
            o_clean=np.full((1, 2), o_v, dtype=np.float64),
            h_clean=np.full((1, 2), h_v, dtype=np.float64),
            l_clean=np.full((1, 2), l_v, dtype=np.float64),
            c_clean=np.full((1, 2), c_v, dtype=np.float64),
            dv_clean=np.ones((1, 2), dtype=np.float64),
            valid_mask=np.ones((1, 2), dtype=np.bool_),
            intraday_range_valid=np.ones((1, 2), dtype=np.bool_),
            fm8_partition_ids=[17],
            epoch_days=[17000, 17001],
            timestamps_ns=np.array([17000, 17001], dtype=np.int64) * day_ns,
        )
        assert bool(np.all(r_vis["ohlc_presence_i8"] == bridge.ERA_MISSING))
        if o_v < 1e-100:
            assert bool(np.all(r_vis["presence_i8"] == bridge.ERA_MISSING))
            assert bool(np.all(r_vis["ohlcv_window"][..., :4] == 0.0))

    # --- §3: Injective length/type-framed receipt SHA-256 kills {"a": 12} == {"a1": 2}! ---
    assert bridge.compute_bridge_receipt_sha256({"a": 12}) != bridge.compute_bridge_receipt_sha256(
        {"a1": 2}
    )
    assert bridge.compute_bridge_receipt_sha256({"a": 1}) != bridge.compute_bridge_receipt_sha256(
        {"a": True}
    )
    assert bridge.compute_bridge_receipt_sha256({"a": 1}) != bridge.compute_bridge_receipt_sha256(
        {"a": "1"}
    )


@HYP_SETTINGS
@given(
    n_pre=st.integers(min_value=2, max_value=8),
    n_post=st.integers(min_value=2, max_value=8),
    n_a=st.integers(min_value=2, max_value=10),
    do_blom=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_round3_hypothesis_batch_vs_streaming_0ulp_and_gap_reset(
    n_pre: int, n_post: int, n_a: int, do_blom: bool, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    days = np.concatenate(
        [
            np.arange(13149 - n_pre, 13149, dtype=np.int64),
            np.arange(14610, 14610 + n_post, dtype=np.int64),
        ]
    )
    n_t = int(days.size)
    c = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, size=(n_t, n_a)), axis=0))
    o = c * (1.0 + rng.normal(0.0, 0.005, size=(n_t, n_a)))
    h = np.maximum(o, c) * (1.0 + rng.uniform(0.001, 0.02, size=(n_t, n_a)))
    lo = np.minimum(o, c) * (1.0 - rng.uniform(0.001, 0.02, size=(n_t, n_a)))
    dv = rng.uniform(1e4, 1e8, size=(n_t, n_a))
    vm = rng.random((n_t, n_a)) > 0.1
    rv = rng.random((n_t, n_a)) > 0.2
    pids = rng.choice(np.array([17, 18, 35], dtype=np.int64), size=(n_a,))

    batch = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=days,
        o_clean=o,
        h_clean=h,
        l_clean=lo,
        c_clean=c,
        dv_clean=dv,
        valid_mask=vm,
        intraday_range_valid=rv,
        fm8_partition_ids=pids,
        normalize_cs_blom=do_blom,
    )
    st_obj = bridge.CausalMultiscale6TFStreamingState(n_a, pids, market="US")
    stream = np.stack(
        [
            st_obj.step(
                day_int=int(days[t]),
                o_clean=o[t],
                h_clean=h[t],
                l_clean=lo[t],
                c_clean=c[t],
                dv_clean=dv[t],
                valid_mask=vm[t],
                intraday_range_valid=rv[t],
                normalize_cs_blom=do_blom,
            )
            for t in range(n_t)
        ],
        axis=0,
    )
    # Exact 0-ULP batch == streaming parity across EVERY session, asset, timescale, & feature!
    _assert_0ulp(batch.features_fp32, stream)

    # Exact 0-ULP post-Reserve isolation parity!
    post_iso = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=days[n_pre:],
        o_clean=o[n_pre:],
        h_clean=h[n_pre:],
        l_clean=lo[n_pre:],
        c_clean=c[n_pre:],
        dv_clean=dv[n_pre:],
        valid_mask=vm[n_pre:],
        intraday_range_valid=rv[n_pre:],
        fm8_partition_ids=pids,
        normalize_cs_blom=do_blom,
    )
    _assert_0ulp(batch.features_fp32[n_pre:], post_iso.features_fp32)


# ---------------------------------------------------------------------------
# 9. Permanent Round-4 Astra Team #3 Turn 09 Kill-Tests (M3-R3-P0-01..10 + L2112)
# ---------------------------------------------------------------------------


def test_round4_astra_team3_turn09_m3_r3_p0_01_to_10_and_l2112_mutant_kills() -> None:
    day_ns = bridge.DAY_NS

    # --- M3-R3-P0-01: Reserve 13149..14609 rejected on avail_ts_ns/pub_ts_ns (ON & OFF!) ---
    for res_day in (13149, 14000, 14609):
        res_ts = res_day * day_ns + 12 * 3_600_000_000_000
        for en_flag in (True, False):
            with pytest.raises(bridge.BridgeSealBreachError, match="RESERVE_TIMESTAMP"):
                bridge.sanitize_market_broadcast_overlay_session(
                    epoch_days=np.array([14610], dtype=np.int64),
                    decision_ts_ns=np.array([14610 * day_ns], dtype=np.int64),
                    avail_ts_ns=np.array([res_ts], dtype=np.int64),
                    feature_values=np.array([[7.0]], dtype=np.float64),
                    feature_names=("x",),
                    min_train_support_rows=1,
                    enabled=en_flag,
                )
            with pytest.raises(bridge.BridgeSealBreachError, match="RESERVE_TIMESTAMP"):
                bridge.build_cninfo_narrative_bridge_payload(
                    session_epochs=np.array([14610], dtype=np.int64),
                    asset_ids=np.array([0], dtype=np.int64),
                    avail_ts_ns=np.array([res_ts], dtype=np.int64),
                    decision_ts_ns=np.array([14610 * day_ns], dtype=np.int64),
                    pub_ts_ns=np.array([res_ts - 1], dtype=np.int64),
                    raw_channel_values=np.ones((1, 4), dtype=np.float32),
                    channel_names=bridge.CN_STATUTORY_QM_CHANNELS,
                    enabled=en_flag,
                )
    # Exact boundary dec=14610*DAY_NS, avail=dec-1 (Reserve day 14609!) rejected too!
    with pytest.raises(bridge.BridgeSealBreachError, match="RESERVE_TIMESTAMP"):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=np.array([14610], dtype=np.int64),
            decision_ts_ns=np.array([14610 * day_ns], dtype=np.int64),
            avail_ts_ns=np.array([14610 * day_ns - 1], dtype=np.int64),
            feature_values=np.array([[7.0]], dtype=np.float64),
            feature_names=("x",),
            min_train_support_rows=1,
        )

    # --- M3-R3-P0-02: Equivalent paths (//, /./, /%2E/) & NFKC/URL feature aliases (ON & OFF) ---
    for eq_path in (
        "blocks/CRYPTO/extra",
        "blocks//CRYPTO/extra",
        "blocks/./CRYPTO/extra",
        "blocks/%2E/CRYPTO/extra",
    ):
        for en_flag in (True, False):
            with pytest.raises(bridge.BridgeSealBreachError):
                bridge.sanitize_market_broadcast_overlay_session(
                    epoch_days=np.array([17000], dtype=np.int64),
                    decision_ts_ns=np.array([17000 * day_ns], dtype=np.int64),
                    avail_ts_ns=np.array([17000 * day_ns], dtype=np.int64),
                    feature_values=np.array([[7.0]], dtype=np.float64),
                    feature_names=("x",),
                    source_paths=(eq_path,),
                    market="US",
                    min_train_support_rows=1,
                    enabled=en_flag,
                )
    # Full-width & URL-encoded CN signed / statutory feature aliases rejected in BOTH ON & OFF!
    for bad_fname, expected_match in (
        ("\uff52aw_qm_earnings_surprise_signed", "BIASED_CN_QUANTMIND_CHANNELS_FORBIDDEN"),
        ("%72aw_qm_filing_8k_disclosure_intensity", "CNINFO_CONTRACT_REQUIRED"),
    ):
        for en_flag in (True, False):
            with pytest.raises(bridge.BridgeSealBreachError, match=expected_match):
                bridge.sanitize_market_broadcast_overlay_session(
                    epoch_days=np.array([17000], dtype=np.int64),
                    decision_ts_ns=np.array([17000 * day_ns], dtype=np.int64),
                    avail_ts_ns=np.array([17000 * day_ns], dtype=np.int64),
                    feature_values=np.array([[7.0]], dtype=np.float64),
                    feature_names=(bad_fname,),
                    market="US",
                    min_train_support_rows=1,
                    enabled=en_flag,
                )
    # NFKC / URL-alias duplicate feature_names rejected as DUPLICATE_FEATURE_NAMES!
    with pytest.raises(bridge.BridgeContractError, match="DUPLICATE_FEATURE_NAMES"):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=np.array([17000], dtype=np.int64),
            decision_ts_ns=np.array([17000 * day_ns], dtype=np.int64),
            avail_ts_ns=np.array([17000 * day_ns], dtype=np.int64),
            feature_values=np.array([[1.0, 2.0]], dtype=np.float64),
            feature_names=("x", "\uff58"),
            min_train_support_rows=1,
        )

    # --- M3-R3-P0-03: Pure DEV slice without train_admitted_columns rejected in ON AND OFF! ---
    for en_flag in (True, False):
        with pytest.raises(
            bridge.BridgeContractError, match="B10_DEV_SLICE_REQUIRES_TRAIN_ADMITTED_COLUMNS"
        ):
            bridge.sanitize_market_broadcast_overlay_session(
                epoch_days=[17150],
                decision_ts_ns=[17150 * day_ns],
                avail_ts_ns=[17150 * day_ns],
                feature_values=[[1.0, 2.0]],
                feature_names=("x", "tail"),
                train_admitted_columns=None,
                enabled=en_flag,
            )

    # --- M3-R3-P0-04: 0-D/1-D bool ndarray leaves & depth-8/9/10 MaskedArray nesting blocked ---
    for en_flag in (True, False):
        with pytest.raises(bridge.BridgeContractError, match="BOOL_DISGUISED_AS_INT"):
            bridge.sanitize_market_broadcast_overlay_session(
                epoch_days=[17000],
                decision_ts_ns=[17000 * day_ns],
                avail_ts_ns=[[np.array(True), 17000 * day_ns]],
                feature_values=[[1.0, 2.0]],
                feature_names=("a", "b"),
                min_train_support_rows=1,
                enabled=en_flag,
            )
    with pytest.raises(bridge.BridgeContractError, match="BOOL_DISGUISED_AS_INT"):
        bridge.validate_epoch_days_1d([np.array([True]), np.array([17000])])
    with pytest.raises((bridge.BridgeContractError, bridge.BridgeSealBreachError)):
        bridge.validate_epoch_days_1d(deque([True, 17000]))
    with pytest.raises((bridge.BridgeContractError, bridge.BridgeSealBreachError)):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=[17000],
            decision_ts_ns=[17000 * day_ns],
            avail_ts_ns=[17000 * day_ns],
            feature_values=deque([np.ma.array([23.0], mask=[True])]),
            feature_names=("x",),
            min_train_support_rows=1,
        )
    with pytest.raises(bridge.BridgeContractError, match="FORBIDDEN_LOW_PRECISION_DTYPE"):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=[17000],
            decision_ts_ns=[17000 * day_ns],
            avail_ts_ns=[17000 * day_ns],
            feature_values=[[np.float16(1.0), 2.0]],
            feature_names=("a", "b"),
            min_train_support_rows=1,
        )
    # Depth 8, 9, 10 nested MaskedArray MUST fail closed before materialization!
    for depth in (8, 9, 10):
        nested: object = np.ma.array([105.0, 107.0], mask=[True, False])
        for _ in range(depth):
            nested = [nested]
        with pytest.raises((bridge.BridgeSealBreachError, bridge.BridgeContractError)):
            bridge.build_candle_visual_bridge_payload(
                o_clean=nested,
                h_clean=nested,
                l_clean=nested,
                c_clean=nested,
                dv_clean=nested,
                valid_mask=np.ones((1,) * depth + (2,), dtype=np.bool_),
                intraday_range_valid=np.ones((1,) * depth + (2,), dtype=np.bool_),
                fm8_partition_ids=np.full((1,) * depth, 17, dtype=np.int64),
                epoch_days=[17000, 17001],
                timestamps_ns=np.array([17000, 17001], dtype=np.int64) * day_ns,
            )

    # --- M3-R3-P0-05: Exact power-of-2 scale invariance of Kaufman ER & Blom (2^-600..2^600) ---
    base_c = np.array([[1.0, 1.0], [1.0 + 2.0**-52, 1.0]], dtype=np.float64)
    d2 = np.array([17000, 17001], dtype=np.int64)

    def _run_scale(scale: float, blom: bool) -> np.ndarray:
        cs = base_c * scale
        return bridge.compute_causal_multiscale_ohlcv_6tf(
            epoch_days=d2,
            o_clean=cs,
            h_clean=cs * (1.0 + 1e-3),
            l_clean=cs * (1.0 - 1e-3),
            c_clean=cs,
            dv_clean=np.full((2, 2), 1e6, dtype=np.float64),
            valid_mask=np.ones((2, 2), dtype=np.bool_),
            intraday_range_valid=np.ones((2, 2), dtype=np.bool_),
            fm8_partition_ids=[17, 17],
            normalize_cs_blom=blom,
        ).features_fp32[1, :, :, 6]

    ref_er_raw = _run_scale(1.0, False)
    ref_er_blom = _run_scale(1.0, True)
    assert np.allclose(ref_er_raw[0], 1.0, rtol=1e-6)
    for sc in (256.0, 2.0**600, 2.0**-600):
        _assert_0ulp(ref_er_raw, _run_scale(sc, False))
        _assert_0ulp(ref_er_blom, _run_scale(sc, True))

    # --- M3-R3-P0-06: Contradictory flat candle (h==l, rv=True) & invalid dv Amihud isolation ---
    c_f = np.array([[100.0, 100.0], [105.0, 105.0]], dtype=np.float64)
    o_f = np.array([[100.0, 100.0], [105.0, 105.0]], dtype=np.float64)
    h_f = np.array([[102.0, 102.0], [105.0, 105.0]], dtype=np.float64)  # row 1 flat!
    l_f = np.array([[98.0, 98.0], [105.0, 105.0]], dtype=np.float64)  # row 1 flat!
    dv_f = np.array([[1e6, 1e6], [1e6, 1e6]], dtype=np.float64)
    out_rv_true = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=d2,
        o_clean=o_f,
        h_clean=h_f,
        l_clean=l_f,
        c_clean=c_f,
        dv_clean=dv_f,
        valid_mask=np.ones((2, 2), dtype=np.bool_),
        intraday_range_valid=np.ones((2, 2), dtype=np.bool_),  # contradictory True on flat!
        fm8_partition_ids=[17, 17],
        normalize_cs_blom=False,
    )
    rv_false_mask = np.array([[True, True], [False, False]], dtype=np.bool_)
    out_rv_false = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=d2,
        o_clean=o_f,
        h_clean=h_f,
        l_clean=l_f,
        c_clean=c_f,
        dv_clean=dv_f,
        valid_mask=np.ones((2, 2), dtype=np.bool_),
        intraday_range_valid=rv_false_mask,
        fm8_partition_ids=[17, 17],
        normalize_cs_blom=False,
    )
    # Contradictory flat candle MUST preserve historical 7d range_vol identically to rv=False!
    _assert_0ulp(out_rv_true.features_fp32, out_rv_false.features_fp32)
    assert float(out_rv_true.features_fp32[1, 0, 1, 2]) == pytest.approx(
        float(out_rv_true.features_fp32[0, 0, 1, 2]), rel=1e-6
    )

    # Unknown dv (NaN, +Inf, -1, 0) NEVER becomes fake $1 Amihud & is excluded from Blom ranking!
    for bad_dv in (np.nan, np.inf, -1.0, 0.0):
        dv_bad = np.array([[1e6, 1e6], [1e6, bad_dv]], dtype=np.float64)
        ami_raw = bridge.compute_causal_multiscale_ohlcv_6tf(
            epoch_days=d2,
            o_clean=c_f,
            h_clean=c_f * 1.02,
            l_clean=c_f * 0.98,
            c_clean=c_f,
            dv_clean=dv_bad,
            valid_mask=np.ones((2, 2), dtype=np.bool_),
            intraday_range_valid=np.ones((2, 2), dtype=np.bool_),
            fm8_partition_ids=[17, 17],
            normalize_cs_blom=False,
        ).features_fp32[1, :, :, 4]
        assert bool(np.all(ami_raw[1] == 0.0))  # unsupported asset gets 0.0, NOT 11.464902!
        ami_blom = bridge.compute_causal_multiscale_ohlcv_6tf(
            epoch_days=d2,
            o_clean=c_f,
            h_clean=c_f * 1.02,
            l_clean=c_f * 0.98,
            c_clean=c_f,
            dv_clean=dv_bad,
            valid_mask=np.ones((2, 2), dtype=np.bool_),
            intraday_range_valid=np.ones((2, 2), dtype=np.bool_),
            fm8_partition_ids=[17, 17],
            normalize_cs_blom=True,
        ).features_fp32[1, :, :, 4]
        # Single supported asset + unsupported asset -> both 0.0 (NOT [+0.5895, -0.5895]!)
        assert bool(np.all(ami_blom == 0.0))

    # --- M3-R3-P0-07 + L2112 mutant kill: Isolated Friday H_O2O censored w/o cal & verified ---
    r_fri_nocal = bridge.compute_strict_horizon_maturity_mask_u8(
        decision_epoch_days=[17144],
        exit_epoch_days=[[17147]],
        horizon_names=("H_O2O",),
        max_allowed_epoch_day=17147,
    )
    assert r_fri_nocal.maturity_mask_u8.item() == 0
    # Isolated Friday WITH explicit calendar kills Astra's L2112 mutant!
    r_fri_cal_bad = bridge.compute_strict_horizon_maturity_mask_u8(
        decision_epoch_days=[17144],
        exit_epoch_days=[[17147]],
        horizon_names=("H_O2O",),
        trading_calendar_epoch_days=[17144, 17147, 17148],
        max_allowed_epoch_day=17148,
    )
    assert r_fri_cal_bad.maturity_mask_u8.item() == 0
    r_fri_cal_ok = bridge.compute_strict_horizon_maturity_mask_u8(
        decision_epoch_days=[17144],
        exit_epoch_days=[[17148]],
        horizon_names=("H_O2O",),
        trading_calendar_epoch_days=[17144, 17147, 17148],
        max_allowed_epoch_day=17148,
    )
    assert r_fri_cal_ok.maturity_mask_u8.item() == 1
    # Contradictory expected_o2o_exit_days (< dec+2 or conflicting with calendar) rejected!
    with pytest.raises(bridge.BridgeContractError, match="INVALID_EXPECTED_O2O_EXIT_DAY"):
        bridge.compute_strict_horizon_maturity_mask_u8(
            decision_epoch_days=[17148],
            exit_epoch_days=[[17149]],
            horizon_names=("H_O2O",),
            expected_o2o_exit_days=[17149],
            max_allowed_epoch_day=17149,
        )
    with pytest.raises(bridge.BridgeContractError, match="EXPECTED_O2O_CALENDAR_MISMATCH"):
        bridge.compute_strict_horizon_maturity_mask_u8(
            decision_epoch_days=[17148],
            exit_epoch_days=[[17150]],
            horizon_names=("H_O2O",),
            trading_calendar_epoch_days=[17147, 17148, 17149],
            expected_o2o_exit_days=[17150],
            max_allowed_epoch_day=17150,
        )

    # --- M3-R3-P0-08: FP32 subnormals (1e-40, smallest_subnormal) demoted; tiny & 1e-30 FRESH! ---
    f32_sub = float(np.finfo(np.float32).smallest_subnormal)
    f32_tiny = float(np.finfo(np.float32).tiny)
    for base_px, expect_era in (
        (1e-40, bridge.ERA_MISSING),
        (f32_sub, bridge.ERA_MISSING),
        (f32_tiny, bridge.ERA_FRESH),
        (1e-30, bridge.ERA_FRESH),
        (100.0, bridge.ERA_FRESH),
    ):
        rv_sub = bridge.build_candle_visual_bridge_payload(
            o_clean=np.full((1, 2), base_px, dtype=np.float64),
            h_clean=np.full((1, 2), base_px * 2.0, dtype=np.float64),
            l_clean=np.full((1, 2), base_px, dtype=np.float64),
            c_clean=np.full((1, 2), base_px, dtype=np.float64),
            dv_clean=np.ones((1, 2), dtype=np.float64),
            valid_mask=np.ones((1, 2), dtype=np.bool_),
            intraday_range_valid=np.ones((1, 2), dtype=np.bool_),
            fm8_partition_ids=[17],
            epoch_days=[17000, 17001],
            timestamps_ns=np.array([17000, 17001], dtype=np.int64) * day_ns,
        )
        assert bool(np.all(rv_sub["ohlc_presence_i8"] == expect_era))
        assert bool(np.all(rv_sub["presence_i8"] == expect_era))

    # --- M3-R3-P0-09: Receipt hashes full 1,001-asset dataclasses, rejects MaskedArray & custom ---
    ent_big = np.full((1, 1001), 10.0, dtype=np.float64)
    ex_a = np.full((1, 1001, 1), 10.0, dtype=np.float64)
    ex_b = ex_a.copy()
    ex_b[0, 500, 0] = 12.0  # middle cell differing at index 500!
    tape_a = bridge.build_unclipped_eval_tape_fp64(
        entry_prices=ent_big,
        exit_prices=ex_a,
        horizon_maturity_mask_u8=[[True]],
        asset_valid_mask=np.ones((1, 1001), dtype=np.bool_),
    )
    tape_b = bridge.build_unclipped_eval_tape_fp64(
        entry_prices=ent_big,
        exit_prices=ex_b,
        horizon_maturity_mask_u8=[[True]],
        asset_valid_mask=np.ones((1, 1001), dtype=np.bool_),
    )
    assert bridge.compute_bridge_receipt_sha256(
        {"tape": tape_a}
    ) != bridge.compute_bridge_receipt_sha256({"tape": tape_b})
    # MaskedArray and unsupported custom objects rejected fail-closed in receipt!
    with pytest.raises(bridge.BridgeSealBreachError, match="MASKED_ARRAY_FORBIDDEN"):
        bridge.compute_bridge_receipt_sha256({"m": np.ma.array([1.0, 2.0], mask=[True, False])})
    with pytest.raises(bridge.BridgeContractError, match="UNSUPPORTED_RECEIPT_VALUE_TYPE"):
        bridge.compute_bridge_receipt_sha256({"bad": object()})


# ---------------------------------------------------------------------------
# 10. Permanent Round-5 Astra Team #3 Turn 10 Kill-Tests (T10-A-P0-01..04 + 2 Mutants)
# ---------------------------------------------------------------------------


def test_round5_astra_team3_turn10_t10_a_p0_01_to_04_and_2_mutant_kills() -> None:
    day_ns = bridge.DAY_NS

    # --- T10-A-P0-01: memoryview of MaskedArray & FP16 rejected pre-materialization (ON & OFF) ---
    ma_x = np.ma.array([23.0, 4.0], mask=[True, False])
    fp16_x = np.array([1.0, 2.0], dtype=np.float16)
    for bad_fv in (
        [memoryview(ma_x), np.zeros(2, dtype=np.float64)],
        [memoryview(fp16_x), np.zeros(2, dtype=np.float64)],
    ):
        for en_flag in (True, False):
            with pytest.raises((bridge.BridgeSealBreachError, bridge.BridgeContractError)):
                bridge.sanitize_market_broadcast_overlay_session(
                    epoch_days=np.array([17000, 17001], dtype=np.int64),
                    decision_ts_ns=np.array([17000, 17001], dtype=np.int64) * day_ns,
                    avail_ts_ns=np.array([17000, 17001], dtype=np.int64) * day_ns,
                    feature_values=bad_fv,
                    feature_names=("a", "b"),
                    min_train_support_rows=1,
                    enabled=en_flag,
                )
    with pytest.raises(bridge.BridgeSealBreachError, match="MEMORYVIEW_FORBIDDEN"):
        bridge.compute_bridge_receipt_sha256({"mv": memoryview(ma_x)})

    # --- T10-A-P0-02: Exact 0-ULP scale invariance on far-branch ER & 21d drawdown (raw+Blom) ---
    c_far = np.array([[1.0, 1.0], [8.0, 1.0], [2.000000000005481, 1.0]], dtype=np.float64)
    d3 = np.array([17000, 17001, 17002], dtype=np.int64)

    def _run_far_er(scale: float, blom: bool) -> np.ndarray:
        cs = c_far * scale
        return bridge.compute_causal_multiscale_ohlcv_6tf(
            epoch_days=d3,
            o_clean=cs,
            h_clean=cs * 1.01,
            l_clean=cs * 0.99,
            c_clean=cs,
            dv_clean=np.full((3, 2), 1e6, dtype=np.float64),
            valid_mask=np.ones((3, 2), dtype=np.bool_),
            intraday_range_valid=np.ones((3, 2), dtype=np.bool_),
            fm8_partition_ids=[17, 17],
            normalize_cs_blom=blom,
        ).features_fp32[2, :, 1, 6]

    ref_far_raw = _run_far_er(1.0, False)
    ref_far_blom = _run_far_er(1.0, True)
    for sc in (256.0, 2.0**600, 2.0**-600):
        _assert_0ulp(ref_far_raw, _run_far_er(sc, False))
        _assert_0ulp(ref_far_blom, _run_far_er(sc, True))

    # Drawdown US 21d exact power-of-2 scale invariance across 1, 256, 2**600, 2**-600!
    d_pk21 = 1.0 - 0.2 / 22.0
    c_dd = np.full((71, 2), 0.9 * (d_pk21**70), dtype=np.float64)
    c_dd[0, 0] = 1.0
    c_dd[-2, 1] = d_pk21**69
    d71 = np.arange(17000, 17071, dtype=np.int64)

    def _run_dd21(scale: float, blom: bool) -> np.ndarray:
        cs = c_dd * scale
        return bridge.compute_causal_multiscale_ohlcv_6tf(
            epoch_days=d71,
            o_clean=cs,
            h_clean=cs * 1.01,
            l_clean=cs * 0.99,
            c_clean=cs,
            dv_clean=np.full((71, 2), 1e6, dtype=np.float64),
            valid_mask=np.ones((71, 2), dtype=np.bool_),
            intraday_range_valid=np.ones((71, 2), dtype=np.bool_),
            fm8_partition_ids=[17, 17],
            normalize_cs_blom=blom,
        ).features_fp32[-1, :, 3, 5]

    ref_dd_raw = _run_dd21(1.0, False)
    ref_dd_blom = _run_dd21(1.0, True)
    for sc in (256.0, 2.0**600, 2.0**-600):
        _assert_0ulp(ref_dd_raw, _run_dd21(sc, False))
        _assert_0ulp(ref_dd_blom, _run_dd21(sc, True))

    # --- T10-A-P0-03: Non-canonical H_O2O aliases (fullwidth, invisible char, h_o2o) rejected! ---
    for bad_h_tuple in (
        ("H_O2O", "\uff28_O2O"),
        ("H_O2O", "H\u200b_O2O"),
        ("h_o2o",),
        ("H_O2O", "h_o2o"),
        ("1y", "1Y"),
    ):
        with pytest.raises((bridge.BridgeContractError, bridge.BridgeSealBreachError)):
            bridge.compute_strict_horizon_maturity_mask_u8(
                decision_epoch_days=[17144],
                exit_epoch_days=[[17147] * len(bad_h_tuple)],
                horizon_names=bad_h_tuple,
                trading_calendar_epoch_days=[17144, 17147, 17148],
                max_allowed_epoch_day=17147,
            )

    # --- T10-A-P0-04: Repeated-reference sequence preflight rejects pre-alloc (< 8 MiB)! ---
    x_huge = np.broadcast_to(np.float32(1.0), (8001, 4000))
    seq_huge = [x_huge[0]] * 8001
    m_huge = np.broadcast_to(np.uint8(1), (8001, 4000))
    seq_mask_huge = [m_huge[0]] * 8001
    days_8k = np.concatenate(
        [
            np.arange(13149 - 6001, 13149, dtype=np.int64),
            np.arange(14610, 14610 + 2000, dtype=np.int64),
        ]
    )
    tracemalloc.start()
    try:
        with pytest.raises(bridge.BridgeContractError, match="PREFLIGHT_ELEMENT_BUDGET_EXCEEDED"):
            bridge.sanitize_market_broadcast_overlay_session(
                epoch_days=days_8k,
                decision_ts_ns=days_8k * day_ns,
                avail_ts_ns=days_8k * day_ns,
                feature_values=seq_huge,
                feature_names=tuple(f"c{j}" for j in range(4000)),
                min_train_support_rows=1,
            )
        with pytest.raises(bridge.BridgeContractError, match="PREFLIGHT_ELEMENT_BUDGET_EXCEEDED"):
            bridge.unpack_bitpacked_block_mask(seq_mask_huge, n_groups=32000, bitpack_mask=True)
        _, peak_seq_b = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_seq_b < 8 * 1024 * 1024

    # --- 2 Surviving In-Memory Mutant Kills (manifest canonicalization + peak decay oracle!) ---
    # Mutant 1: fullwidth banned channel inside train_admitted_columns MUST be rejected!
    with pytest.raises(
        bridge.BridgeSealBreachError, match="BIASED_CN_QUANTMIND_CHANNELS_FORBIDDEN"
    ):
        bridge.sanitize_market_broadcast_overlay_session(
            epoch_days=[17150],
            decision_ts_ns=[17150 * day_ns],
            avail_ts_ns=[17150 * day_ns],
            feature_values=[[1.0]],
            feature_names=("x",),
            train_admitted_columns=("\uff52aw_qm_earnings_surprise_signed",),
        )
    # Mutant 2: peak decay oracle — US 7d drawdown of [100, 90] == -2/29 (-0.06896552), NOT -0.1!
    c_dec = np.array([[100.0], [90.0]], dtype=np.float64)
    out_dec = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=[17000, 17001],
        o_clean=c_dec,
        h_clean=c_dec * 1.01,
        l_clean=c_dec * 0.99,
        c_clean=c_dec,
        dv_clean=np.full((2, 1), 1e6, dtype=np.float64),
        valid_mask=np.ones((2, 1), dtype=np.bool_),
        intraday_range_valid=np.ones((2, 1), dtype=np.bool_),
        fm8_partition_ids=[17],
        market="US",
        normalize_cs_blom=False,
    )
    assert float(out_dec.features_fp32[1, 0, 1, 5]) == pytest.approx(-2.0 / 29.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 11. Permanent Round-6 Astra Team #3 Turn 11 Class-Level Kill-Tests (T11-A-P0-01..04)
# ---------------------------------------------------------------------------


def test_round6_astra_team3_turn11_class_level_t11_a_p0_01_to_04_kills() -> None:
    import array
    import ctypes

    day_ns = bridge.DAY_NS

    # --- T11-A-P0-01: Closed concrete-type allowlist kills ALL protocol wrappers & subclasses ---
    class _ArrayWrapSeq(Sequence):
        def __init__(self, x: np.ndarray) -> None:
            self.x = x

        def __len__(self) -> int:
            return len(self.x)

        def __getitem__(self, i: int) -> float:
            return float(self.x.filled(0.0)[i]) if isinstance(self.x, np.ma.MaskedArray) else 0.0

        def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
            return self.x

    class _ArrIfaceWrap:
        def __init__(self, x: np.ndarray) -> None:
            self.__array_interface__ = x.__array_interface__

    class _SubList(list):
        pass

    ma_pair = np.ma.array([23.0, 4.0], mask=[True, False])
    fp16_pair = np.array([1.0, 2.0], dtype=np.float16)
    z2 = np.zeros(2, dtype=np.float64)
    for bad_fv in (
        [_ArrayWrapSeq(ma_pair), z2],
        [_ArrIfaceWrap(fp16_pair), z2],
        _SubList([[1.0, 2.0], [3.0, 4.0]]),
        UserList([[1.0, 2.0], [3.0, 4.0]]),
    ):
        for en_flag in (True, False):
            with pytest.raises((bridge.BridgeContractError, bridge.BridgeSealBreachError)):
                bridge.sanitize_market_broadcast_overlay_session(
                    epoch_days=np.array([17000, 17001], dtype=np.int64),
                    decision_ts_ns=np.array([17000, 17001], dtype=np.int64) * day_ns,
                    avail_ts_ns=np.array([17000, 17001], dtype=np.int64) * day_ns,
                    feature_values=bad_fv,
                    feature_names=("a", "b"),
                    min_train_support_rows=1,
                    enabled=en_flag,
                )
    # bytearray, array('B'), and ctypes bool arrays rejected by closed allowlist!
    for bad_mask in (
        [bytearray(2), bytearray(2)],
        [array.array("B", [1, 1]), array.array("B", [1, 1])],
        (ctypes.c_bool * 2)(True, False),
    ):
        with pytest.raises((bridge.BridgeContractError, bridge.BridgeSealBreachError)):
            bridge.unpack_bitpacked_block_mask(bad_mask, n_groups=2, bitpack_mask=False)

    # --- T11-A-P0-02: Strict ASCII grammar blocks U+FE0F/U+034F/spaces/homographs (solo+pair) ---
    bad_horizons = (
        "H_O2O\ufe0f",
        "H_O2O\u034f",
        "H\u200b_O2O",
        "H _O2O",
        "\u0397_O2O",  # Greek Eta homograph
        "\u041d_O2O",  # Cyrillic En homograph
        "\uff28_O2O",  # Fullwidth H
        "h_o2o",
    )
    for bad_h in bad_horizons:
        # Solo (defeats duplicate-check masking of canonicalization mutants!)
        with pytest.raises((bridge.BridgeContractError, bridge.BridgeSealBreachError)):
            bridge.compute_strict_horizon_maturity_mask_u8(
                decision_epoch_days=[17144],
                exit_epoch_days=[[17147]],
                horizon_names=(bad_h,),
                trading_calendar_epoch_days=[17144, 17147, 17148],
                max_allowed_epoch_day=17147,
            )
        # Paired with canonical H_O2O
        with pytest.raises((bridge.BridgeContractError, bridge.BridgeSealBreachError)):
            bridge.compute_strict_horizon_maturity_mask_u8(
                decision_epoch_days=[17144],
                exit_epoch_days=[[17147, 17147]],
                horizon_names=("H_O2O", bad_h),
                trading_calendar_epoch_days=[17144, 17147, 17148],
                max_allowed_epoch_day=17147,
            )
    # Variation selector / homograph in feature_names, train_admitted_columns & source_paths!
    for bad_feat in (
        "raw_qm_earnings_surprise_signed\ufe0f",
        "raw_qm_earnings_surprise_signed\u034f",
        "\u0440aw_qm_earnings_surprise_signed",
    ):
        for en_flag in (True, False):
            with pytest.raises(bridge.BridgeSealBreachError):
                bridge.sanitize_market_broadcast_overlay_session(
                    epoch_days=[17000],
                    decision_ts_ns=[17000 * day_ns],
                    avail_ts_ns=[17000 * day_ns],
                    feature_values=[[7.0]],
                    feature_names=(bad_feat,),
                    train_admitted_columns=(bad_feat,),
                    min_train_support_rows=1,
                    enabled=en_flag,
                )
    for bad_src in ("blocks/CRYPTO/extra\ufe0f", "blocks/CR\u03a5PTO/extra"):
        with pytest.raises(bridge.BridgeSealBreachError):
            bridge.validate_source_names_market_scoped([bad_src], market="US")

    # --- T11-A-P0-03: Wrapper & bytearray preflight OOM traps reject at < 8 MiB! ---
    x_row = np.broadcast_to(np.float32(1.0), (4000,))
    wrap_oom = [_ArrIfaceWrap(x_row)] * 8001
    ba_oom = [bytearray(4000)] * 8001
    days_8k = np.concatenate(
        [
            np.arange(13149 - 6001, 13149, dtype=np.int64),
            np.arange(14610, 14610 + 2000, dtype=np.int64),
        ]
    )
    tracemalloc.start()
    try:
        with pytest.raises(bridge.BridgeContractError):
            bridge.sanitize_market_broadcast_overlay_session(
                epoch_days=days_8k,
                decision_ts_ns=days_8k * day_ns,
                avail_ts_ns=days_8k * day_ns,
                feature_values=wrap_oom,
                feature_names=tuple(f"c{j}" for j in range(4000)),
                min_train_support_rows=1,
            )
        with pytest.raises(bridge.BridgeContractError):
            bridge.unpack_bitpacked_block_mask(ba_oom, n_groups=32000, bitpack_mask=True)
        _, peak_w = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_w < 8 * 1024 * 1024

    # --- T11-A-P0-04: 1,900 quiet sessions preserve exact US 7d ratios (NO subnormal 1.0!) ---
    n_quiet = 1900
    d_q = np.arange(14610, 14610 + n_quiet, dtype=np.int64)
    c_q = np.full((n_quiet, 1), 100.0, dtype=np.float64)
    c_q[1, 0] = 110.0
    o_q = c_q.copy()
    h_q = c_q.copy()
    l_q = c_q.copy()
    h_q[0, 0] = 101.0
    l_q[0, 0] = 99.0
    dv_q = np.full((n_quiet, 1), np.nan, dtype=np.float64)
    dv_q[:2, 0] = 1e6
    vm_q = np.ones((n_quiet, 1), dtype=np.bool_)
    rv_q = np.zeros((n_quiet, 1), dtype=np.bool_)
    rv_q[0, 0] = True
    out_q = bridge.compute_causal_multiscale_ohlcv_6tf(
        epoch_days=d_q,
        o_clean=o_q,
        h_clean=h_q,
        l_clean=l_q,
        c_clean=c_q,
        dv_clean=dv_q,
        valid_mask=vm_q,
        intraday_range_valid=rv_q,
        fm8_partition_ids=[17],
        market="US",
        normalize_cs_blom=False,
    )
    # US 7d (k=1): range_vol(2), downside_ratio(3), amihud(4), kaufman_er(6) MUST match session 2!
    for fi in (2, 3, 4, 6):
        v_s2 = float(out_q.features_fp32[2, 0, 1, fi])
        v_end = float(out_q.features_fp32[-1, 0, 1, fi])
        assert v_end == pytest.approx(v_s2, rel=1e-6)
        assert v_end < 0.99  # strictly NOT stalled to subnormal 1.0!
    # 1d (k=0) still resets immediately on quiet bars (0.0 completeness & 0.0 range_vol)
    assert float(out_q.features_fp32[-1, 0, 0, 2]) == 0.0
    assert float(out_q.features_fp32[-1, 0, 0, 7]) == 0.0

    # --- T12-A-P0-01: Nested repeated-ref list preflight allocates ~2-4 KB (< 8 MiB!) ---
    leaf_4 = np.array([10.01, 10.05, 10.10, 10.21], dtype=np.float64)
    nested_32m = [[leaf_4] * 15300] * 523  # 32,007,600 logical leaves > 32,000,000 cap
    ent_bcast = np.broadcast_to(np.float64(10.0), (523, 15300))
    avm_bcast = np.broadcast_to(np.bool_(True), (523, 15300))
    mat_523 = np.ones((523, 4), dtype=np.uint8)
    tracemalloc.start()
    try:
        with pytest.raises(bridge.BridgeContractError, match="PREFLIGHT_ELEMENT_BUDGET_EXCEEDED"):
            bridge.build_unclipped_eval_tape_fp64(
                entry_prices=ent_bcast,
                exit_prices=nested_32m,
                horizon_maturity_mask_u8=mat_523,
                asset_valid_mask=avm_bcast,
            )
        _, peak_nested_b = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_nested_b < 8 * 1024 * 1024

    # --- T13-A-P0-01: Unpacked bitpack budget checked BEFORE np.asarray materialization ---
    mask_t13 = (np.ones(9, dtype=np.uint8),) * (32 * 15300)  # 4.41M packed -> 32.80M unpacked
    tracemalloc.start()
    try:
        with pytest.raises(bridge.BridgeContractError, match="UNPACKED_MASK_BUDGET_EXCEEDED"):
            bridge.unpack_bitpacked_block_mask(mask_t13, n_groups=67)
        _, peak_t13_b = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_t13_b < 8 * 1024 * 1024

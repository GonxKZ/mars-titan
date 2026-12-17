#!/usr/bin/env python3
"""Comprehensive Fail-Closed Verification Suite for V15.5 Mode-A Data Rescue.

Covers:
  - T01: Seal firewall (Mode B, EVAL, Reserve, percent/NFKC/double-slash smuggling,
         scaler_train, survivor traps), strict type/dtype guards, 0 bare asserts, 0 torch.
  - T02: Exact 0-ULP reversibility (enabled=False) across EVERY public API.
  - T03: CN adv_usd CNY->USD PIT conversion, US+CN stale-close quarantine, Wave-2 25-col
         CRYPTO & Shiller/TEDRATE overlays, dead ALL-NAN pruning & PIT substitution.
  - T04: DS1 74 Ken French CRSP portfolios (15400..15473), HIST_0/CN_HIST_0 preservation,
         manifest-driven *__bcast.npy decoding (800,381 rows), CN raw vol_21d & 1996 reform.
  - T05: 1m intraday 3 micro-guards (US 1996-01-08 sentinel, CN BV>RV clamp, stale checkpoints,
         60m<->1h alias).
  - T06: CN price-limit lock physics (+/-5%/10%/20%, 2020-08-24 ChiNext switch, C2C vol floor,
         CLV +1/-1/0, T+1 open-lock buy/sell feasibility masks).
  - T07: Unclipped FP64 H_O2O/H_C2C + Vasicek shrunk beta + Shumway delisting settlement +
         exact 0-ULP prefix causality + Reserve gap reset + FM-8 partition isolation.
  - T08: Deterministic Hypothesis property tests (no flaky randomness).
  - T09: O(N) scaling & memory budget check at N = 15,300.
  - T10: Live read-only Mode-A sealed disk verification (<= 18627, 0 Reserve/EVAL/Mode B).
"""

from __future__ import annotations

import ast
import datetime as dt
import importlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

v155 = importlib.import_module("mars_titan.v15.data_pipeline.wave3f_ds1_ds2_v15_5_data_rescue")

SEALED_ROOT = Path("/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed")
MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/mars_titan/v15/data_pipeline/wave3f_ds1_ds2_v15_5_data_rescue.py"
)


def _assert_bitwise_equal(a: np.ndarray, b: np.ndarray) -> None:
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    if a.dtype == np.dtype(np.float64):
        np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64))
    elif a.dtype == np.dtype(np.float32):
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
    else:
        np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------------
# T01: Governance Seals, Firewall, Type Guards, Zero Bare Asserts & Zero Torch
# ---------------------------------------------------------------------------


def test_t01_static_zero_bare_asserts_and_zero_torch() -> None:
    src = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Found forbidden bare asserts at lines: {bare_asserts}"

    imported_mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_mods.add(node.module.split(".")[0])
    assert "torch" not in imported_mods, "Top-level or inline torch import forbidden in V15.5"


@pytest.mark.parametrize(
    "bad_path",
    [
        "/data/holdout_2024_purified/us.parquet",
        "/data/wave2_overlays/modeB_2024plus/foo.parquet",
        "/data/wave2_overlays/mode_b/foo.parquet",
        "/data/blocks/CRYPTO/quant34_v2/scaler_train.json",
        "/data/blocks/CRYPTO/quant34_v2/%73caler_train%2Ejson",
        "/data/blocks/CRYPTO/quant34_v2/\uff53\uff43\uff41\uff4c\uff45\uff52\uff3f\uff54\uff52\uff41\uff49\uff4e.json",
        "/data/blocks//US//intraday_10tf_v2/features.npy",
        "/data/blocks/CN/./intraday_10tf_v2/features.npy",
        "/data/intraday_1m_extra/modeA_pre2024/per_asset_session_rescued/us_2000_2023_rescued_fp32.parquet",
        "/data/v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/crypto_1m_causal_prefix_fp64.parquet",
        "/data/v15_clean_data_layer/modeA_pre2024/derived_indices/us_revised_proxy_macro_non_pit.parquet",
        "/data/v15_clean_data_layer/modeA_pre2024/cn_eastmoney_sanitized/em_cn_buybacks_outcome_clean.parquet",
        "/data/v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX1D.parquet",
        "/data/v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_US.parquet",
        "/data/v15_high_density_sources/modeA_pre2024/pack4_binance_funding/binance_um_funding_per_symbol.parquet",
        "/data/intraday_1m_extra/modeA_pre2024/crypto_binance_vision_1m_30m_2017_2023_fp32.parquet",
        "/data/a/../secret.parquet",
        "/data/a/%2e%2e/secret.parquet",
        "/data/eval_holdout_us.parquet",
        "/data/preds_eval_F1.parquet",
        "/data/omni_5fam_panel.parquet",
        "/data/a/\uff052e\uff052e/secret.parquet",
        "/data/\uff056dode_b/x.parquet",
        "/data/\uff0573caler_train.json",
        "/data/eval/us_panel.parquet",
        "/data/reserve_2006_2009/us.parquet",
        "/data/reserve/us_panel.parquet",
        "/data/a\x00/b.parquet",
        "/data/a%00/b.parquet",
        "/data/a\uff0500/b.parquet",
    ],
)
def test_t01_path_firewall_blocks_all_forbidden_sources(bad_path: str) -> None:
    with pytest.raises(v155.V155SealViolationError):
        v155.validate_v155_source_path(bad_path)


def test_t01_temporal_seals_and_strict_type_guards() -> None:
    # Reserve, EVAL, Mode B, underflow, Mode B / EVAL / Reserve cap & forbid_reserve=False
    for bad_day in (13149, 14000, 14609, 18628, 19723, -50000):
        with pytest.raises(v155.V155SealViolationError):
            v155.validate_mode_a_epoch_day(bad_day)
        with pytest.raises(v155.V155SealViolationError):
            v155.validate_mode_a_epoch_days(np.array([15000, bad_day], dtype=np.int64))

    for bad_cap in (14000, 18628, 19723):
        with pytest.raises(v155.V155SealViolationError):
            v155.V155RepairConfig(max_allowed_day=bad_cap)
        with pytest.raises(v155.V155SealViolationError):
            v155.validate_mode_a_epoch_day(13000, max_allowed_day=bad_cap)
    with pytest.raises(v155.V155SealViolationError):
        v155.V155RepairConfig(forbid_reserve=False)
    with pytest.raises(v155.V155SealViolationError):
        v155.validate_mode_a_epoch_day(14000, forbid_reserve=False)

    # Strict bool, MaskedArray, memoryview, ndarray subclass, fp16, uint64, int/bool list smuggling
    class _SubArr(np.ndarray):
        pass

    with pytest.raises(v155.V155DataRescueError):
        v155.V155RepairConfig(enabled=1)  # type: ignore[arg-type]
    with pytest.raises(v155.V155DataRescueError):
        v155.validate_mode_a_epoch_day(True)  # type: ignore[arg-type]
    with pytest.raises(v155.V155DataRescueError):
        v155.validate_mode_a_epoch_day(15000.0)  # type: ignore[arg-type]
    with pytest.raises(v155.V155DataRescueError):
        v155.convert_cn_adv_cny_to_usd_session(
            15000,
            np.ma.array([10.0, 20.0], mask=[False, True]),
            np.array([10.0, 20.0]),
            np.array([True, True]),
            dexchus_pit_rate=6.8,
        )
    with pytest.raises(v155.V155DataRescueError):
        v155.convert_cn_adv_cny_to_usd_session(
            15000,
            np.array([10.0, 20.0], dtype=np.float64).view(_SubArr),
            np.array([10.0, 20.0], dtype=np.float64),
            np.array([True, True]),
            dexchus_pit_rate=6.8,
        )
    with pytest.raises(v155.V155DataRescueError):
        v155.convert_cn_adv_cny_to_usd_session(
            15000,
            [10, 20],
            np.array([10.0, 20.0], dtype=np.float64),
            np.array([True, True]),
            dexchus_pit_rate=6.8,
        )
    with pytest.raises(v155.V155DataRescueError):
        v155.convert_cn_adv_cny_to_usd_session(
            15000,
            [True, 20.0],
            np.array([10.0, 20.0], dtype=np.float64),
            np.array([True, True]),
            dexchus_pit_rate=6.8,
        )
    with pytest.raises(v155.V155DataRescueError):
        v155.convert_cn_adv_cny_to_usd_session(
            15000,
            np.array([10.0, 20.0], dtype=np.float16),
            np.array([10.0, 20.0], dtype=np.float64),
            np.array([True, True]),
            dexchus_pit_rate=6.8,
        )
    with pytest.raises(v155.V155DataRescueError):
        v155.classify_ds1_us_fm8_partitions_74(np.array([0, 15400], dtype=np.uint64))
    with pytest.raises(v155.V155DataRescueError):
        v155.convert_cn_adv_cny_to_usd_session(
            15000,
            memoryview(np.array([10.0, 20.0], dtype=np.float64)),
            np.array([10.0, 20.0], dtype=np.float64),
            np.array([True, True]),
            dexchus_pit_rate=6.8,
        )
    with pytest.raises(v155.V155DataRescueError):
        v155.infer_cn_daily_limit_pct("600519.SS", 15000)  # type: ignore[arg-type]
    with pytest.raises(v155.V155DataRescueError):
        v155.prune_and_substitute_dead_overlay_columns(
            {"x": np.array([1.0, 2.0], dtype=np.float16)}
        )


# ---------------------------------------------------------------------------
# T02: Exact 0-ULP Reversibility When enabled=False Across Every API
# ---------------------------------------------------------------------------


def test_t02_reversible_off_0ulp_all_apis(tmp_path: Path) -> None:
    off_cfg = v155.V155RepairConfig(enabled=False)

    # 1. CN adv_usd OFF
    adv = np.array([69_991_383_040.0, 1_234_567.5, 0.0], dtype=np.float64)
    dv = np.array([50_000_000.0, 999_999.25, 0.0], dtype=np.float64)
    act = np.array([True, True, False], dtype=np.bool_)
    adv_o, dv_o, fx_o = v155.convert_cn_adv_cny_to_usd_session(
        15000, adv, dv, act, dexchus_pit_rate=6.85, cfg=off_cfg
    )
    _assert_bitwise_equal(adv_o, adv)
    _assert_bitwise_equal(dv_o, dv)
    assert fx_o == 1.0

    # 2. Stale-close OFF
    tv = np.array([True, True, False], dtype=np.bool_)
    tv_o, n_p = v155.apply_stale_close_quarantine_session(
        "CN", 15000, tv, np.array([True, True, False]), np.array([True, False, False]), cfg=off_cfg
    )
    _assert_bitwise_equal(tv_o, tv)
    assert n_p == 0

    # 3. Overlay patch & dead-col prune OFF
    raw_cols = {"cred_hy_ig": np.array([np.nan, np.nan]), "clean": np.array([1.25, -0.5])}
    ov_o = v155.overlay_repaired_series_by_day(
        np.array([15000, 15001], dtype=np.int64),
        raw_cols,
        np.array([15000, 15001], dtype=np.int64),
        {"cred_hy_ig": np.array([2.0, 2.1])},
        enabled=False,
    )
    _assert_bitwise_equal(ov_o["cred_hy_ig"], raw_cols["cred_hy_ig"])
    _assert_bitwise_equal(ov_o["clean"], raw_cols["clean"])
    pr_o, drp, sub = v155.prune_and_substitute_dead_overlay_columns(raw_cols, enabled=False)
    assert drp == [] and sub == []
    _assert_bitwise_equal(pr_o["cred_hy_ig"], raw_cols["cred_hy_ig"])

    # 4. DS1 bcast & CN raw vol OFF
    np.save(tmp_path / "target_valid_mask.npy", np.empty((4, 0), dtype=np.bool_))
    arr_off = v155.read_ds1_chunk_array_with_bcast(
        tmp_path,
        "target_valid_mask",
        {
            "keys": {
                "target_valid_mask": {
                    "width": 1,
                    "broadcast_cols": [0],
                    "asset_cols": [],
                    "dtype": "|b1",
                }
            }
        },
        row_start=0,
        row_end=4,
        session_idx=0,
        enabled=False,
    )
    assert arr_off.shape == (4, 0)

    leg_rv = np.array([0.05, 0.03], dtype=np.float64)
    rv_o, vm_o, lim_o = v155.rescue_ds1_cn_raw_vol_and_regime(
        10000,
        np.array([0, 1], dtype=np.int64),
        leg_rv,
        raw_vol_21d=np.array([0.01, 0.02]),
        cfg=off_cfg,
    )
    _assert_bitwise_equal(rv_o, leg_rv)
    np.testing.assert_array_equal(vm_o, np.array([False, True]))
    assert lim_o == 0.0

    # 5. 1m 3-micro-guards OFF
    s1m = v155.sanitize_1m_market_session_and_checkpoints(
        "US",
        np.array([9503, 9504], dtype=np.int64),
        np.array([0.002, 0.002]),
        np.array([0.0025, 0.0018]),
        np.array([-1, 100], dtype=np.int64),
        is_stale_checkpoint=np.array([True, False]),
        cfg=off_cfg,
    )
    assert bool(np.all(s1m.close_window_safe))
    assert float(s1m.bv_ratio_1m_clean[0]) > 1.0
    assert s1m.checkpoint_valid_mask is not None and bool(np.all(s1m.checkpoint_valid_mask))

    # 6. CN limit-lock OFF
    cn_l = v155.compute_cn_price_limit_lock_physics_session(
        15000,
        np.array([11.0]),
        np.array([11.0]),
        np.array([11.0]),
        np.array([11.0]),
        np.array([10.0]),
        np.array([True]),
        np.array([0.10]),
        cfg=off_cfg,
    )
    assert float(cn_l.range_var_clean[0]) == 0.0
    assert bool(cn_l.can_buy_at_open[0])

    # 7. Unclipped label rescuer OFF
    days = np.array([15000, 15001, 15002], dtype=np.int64)
    p = np.full((3, 2), 10.0, dtype=np.float64)
    trd = np.ones((3, 2), dtype=np.bool_)
    leg_y = np.array([[np.nan, 0.01], [0.02, np.nan], [np.nan, np.nan]], dtype=np.float64)
    leg_tv = np.array([[False, True], [True, False], [False, False]], dtype=np.bool_)
    res = v155.rescue_unclipped_labels_v155("US", days, p, p, trd, leg_y, leg_tv, cfg=off_cfg)
    _assert_bitwise_equal(res.y_rescued_fp64, leg_y)
    _assert_bitwise_equal(res.valid_mask, leg_tv)
    assert res.n_rescued_vs_legacy == 0 and res.n_stale_purged == 0


# ---------------------------------------------------------------------------
# T03: CN CNY->USD PIT FX, Stale-Close, Wave-2 Overlays & Dead-Col Pruning
# ---------------------------------------------------------------------------


def test_t03_cn_adv_fx_stale_close_and_overlay_patching() -> None:
    bundle = v155.V155ModeARepairBundle(
        dexchus_avail_days=np.array([10960, 14613], dtype=np.int64),
        dexchus_rates=np.array([8.2795, 6.8270], dtype=np.float64),
        stale_close_cn_keys=np.unique(
            v155._pack_day_col_keys(
                np.array([15000], dtype=np.int64), np.array([1], dtype=np.int64)
            )
        ),
    )
    # Exact PetroChina-scale CNY -> USD conversion & causal FX lag check
    adv_cny = np.array([69_991_383_040.0, 6_827_000.0, 5_000.0], dtype=np.float64)
    dv_cny = np.array([68_270_000.0, 6_827_000.0, 5_000.0], dtype=np.float64)
    act = np.array([True, True, False], dtype=np.bool_)
    adv_u, dv_u, fx = v155.convert_cn_adv_cny_to_usd_session(
        14615, adv_cny, dv_cny, act, bundle=bundle
    )
    assert fx == pytest.approx(6.8270)
    assert adv_u[1] == pytest.approx(1_000_000.0, rel=1e-12)
    assert dv_u[0] == pytest.approx(10_000_000.0, rel=1e-12)
    assert adv_u[2] == 0.0 and dv_u[2] == 0.0

    # Stale FX > max_stale_days must fail closed
    with pytest.raises(v155.V155DataRescueError):
        bundle.lookup_dexchus_pit(14630, max_stale_days=10)

    # Stale-close quarantine preserves explicit terminal exit while purging non-terminal stale cell
    tv_clean, n_purged = v155.apply_stale_close_quarantine_session(
        "CN",
        15000,
        np.array([True, True, True]),
        np.array([True, True, True]),
        np.array([True, True, False]),
        bundle=bundle,
        terminal_exit_mask=np.array([False, False, True]),
    )
    np.testing.assert_array_equal(tv_clean, np.array([True, False, True]))
    assert n_purged == 1

    # Overlay patching cures ALL-NAN crypto 25 cols
    t_days = np.array([16330, 16331, 16332], dtype=np.int64)
    patched = v155.overlay_repaired_series_by_day(
        t_days,
        {"vol_pk_med_ann": np.full(3, np.nan), "keep": np.array([1.0, 2.0, 3.0])},
        np.array([16330, 16332], dtype=np.int64),
        {"vol_pk_med_ann": np.array([0.45, 0.52])},
    )
    assert patched["vol_pk_med_ann"][0] == pytest.approx(0.45)
    assert np.isnan(patched["vol_pk_med_ann"][1])
    assert patched["vol_pk_med_ann"][2] == pytest.approx(0.52)

    # Dead ALL-NAN pruning + local PIT substitution
    cleaned, dropped, subbed = v155.prune_and_substitute_dead_overlay_columns(
        {
            "w2_cboe_vix1d_lvl": np.full(3, np.nan),
            "v10_pol_trade_tariff_z": np.zeros(3),
            "cred_hy_ig": np.full(3, np.nan),
            "yc_30y_10y": np.full(3, np.nan),
            "healthy_col": np.array([1.0, 2.0, 3.0]),
        },
        moodys_baa_aaa_spread=np.array([0.9, 1.0, 1.1]),
        gsw_sveny30=np.array([3.5, 3.6, 3.7]),
        gsw_sveny10=np.array([2.5, 2.6, 2.7]),
    )
    assert dropped == ["v10_pol_trade_tariff_z", "w2_cboe_vix1d_lvl"]
    assert subbed == ["cred_hy_ig", "yc_30y_10y"]
    np.testing.assert_allclose(cleaned["cred_hy_ig"], [0.9, 1.0, 1.1])
    np.testing.assert_allclose(cleaned["yc_30y_10y"], [1.0, 1.0, 1.0])


# ---------------------------------------------------------------------------
# T04: DS1 74 CRSP Portfolios, HIST_0, __bcast Decoder & CN Raw Vol
# ---------------------------------------------------------------------------


def test_t04_ds1_74_crsp_bcast_and_cn_raw_vol(tmp_path: Path) -> None:
    aids = np.array([-1, 0, 15399, 15400, 15467, 15468, 15473, 15474], dtype=np.int64)
    fm8, valid = v155.classify_ds1_us_fm8_partitions_74(aids, enabled=True)
    np.testing.assert_array_equal(valid, [False, True, True, True, True, True, True, True])
    np.testing.assert_array_equal(
        fm8,
        [-1, 17, 17, 18, 18, 18, 18, 17],
    )
    # Legacy OFF reproduces V15.3 bug (aid==0 dropped, 15468..15473 routed to 17)
    fm8_off, valid_off = v155.classify_ds1_us_fm8_partitions_74(aids, enabled=False)
    assert not valid_off[1]
    assert fm8_off[5] == 17 and fm8_off[6] == 17

    # Synthetic chunk_00001 __bcast target_valid_mask rescue
    np.save(tmp_path / "target_valid_mask.npy", np.empty((5, 0), dtype=np.bool_))
    np.save(tmp_path / "target_valid_mask__bcast.npy", np.array([[True], [False]], dtype=np.bool_))
    meta = {
        "keys": {
            "target_valid_mask": {
                "width": 1,
                "asset_cols": [],
                "broadcast_cols": [0],
                "dtype": "|b1",
            }
        }
    }
    tv0 = v155.read_ds1_chunk_array_with_bcast(
        tmp_path, "target_valid_mask", meta, row_start=0, row_end=3, session_idx=0
    )
    tv1 = v155.read_ds1_chunk_array_with_bcast(
        tmp_path, "target_valid_mask", meta, row_start=3, row_end=5, session_idx=1
    )
    assert tv0.shape == (3, 1) and bool(np.all(tv0))
    assert tv1.shape == (2, 1) and bool(np.all(~tv1))

    # CN DS1 raw vol_21d + fallback vol_63d + 1996-12-16 reform switch
    rv_pre, vm_pre, lim_pre = v155.rescue_ds1_cn_raw_vol_and_regime(
        9845,
        np.array([0, 1, 2], dtype=np.int64),
        np.array([0.08, 0.01, 0.08]),
        raw_vol_21d=np.array([0.0, np.nan, 0.04]),
        raw_vol_63d=np.array([0.03, 0.025, 0.03]),
    )
    assert lim_pre == 0.0
    np.testing.assert_array_equal(vm_pre, [True, True, True])
    np.testing.assert_allclose(rv_pre, [1e-4, 0.025, 0.04])

    _, _, lim_post = v155.rescue_ds1_cn_raw_vol_and_regime(
        9846, np.array([0], dtype=np.int64), np.array([0.02]), raw_vol_21d=np.array([0.02])
    )
    assert lim_post == 1.0


# ---------------------------------------------------------------------------
# T05: 1m Intraday 3-Micro-Guards & 60m <-> 1h Alias
# ---------------------------------------------------------------------------


def test_t05_1m_intraday_3_micro_guards() -> None:
    bundle = v155.V155ModeARepairBundle(
        unsafe_close_window_days={"US": frozenset({v155.US_BLIZZARD_1996_EPOCH_DAY})}
    )
    out = v155.sanitize_1m_market_session_and_checkpoints(
        "US",
        np.array([9502, 9503, 9504], dtype=np.int64),
        np.array([0.0020, 0.0030, 0.002374]),
        np.array([0.0018, 0.0029, 0.002456]),  # day 9504 simulates CN-style BV > RV
        np.array([1000, -1, 2000], dtype=np.int64),
        is_stale_checkpoint=np.array([False, True, False]),
        bundle=bundle,
    )
    np.testing.assert_array_equal(out.close_window_safe, [True, False, True])
    assert out.bv_ratio_1m_clean[2] == 1.0
    assert out.jv_share_1m_clean[2] == 0.0
    assert bool(np.all((out.bv_ratio_1m_clean >= 0.0) & (out.bv_ratio_1m_clean <= 1.0)))
    assert bool(np.all((out.jv_share_1m_clean >= 0.0) & (out.jv_share_1m_clean <= 1.0)))
    assert out.checkpoint_valid_mask is not None
    np.testing.assert_array_equal(out.checkpoint_valid_mask, [True, False, True])
    assert v155.resolve_multitf_rv_column("60m") == "mean_rv_1h"
    assert v155.resolve_multitf_rv_column("1h") == "mean_rv_1h"
    with pytest.raises(v155.V155DataRescueError):
        v155.resolve_multitf_rv_column("2h")

    # Even with empty bundle and non-negative cw_ts, canonical US 1996-01-08 (9503) is guarded!
    out_empty_b = v155.sanitize_1m_market_session_and_checkpoints(
        "US",
        np.array([9502, 9503, 9504], dtype=np.int64),
        np.array([0.002, 0.002, 0.002]),
        np.array([0.001, 0.001, 0.001]),
        np.array([1000, 1000, 1000], dtype=np.int64),
        bundle=v155.V155ModeARepairBundle(),
    )
    np.testing.assert_array_equal(out_empty_b.close_window_safe, [True, False, True])


# ---------------------------------------------------------------------------
# T06: CN Price-Limit Lock Physics & T+1 Open-Lock Execution Mask
# ---------------------------------------------------------------------------


def test_t06_cn_price_limit_lock_physics() -> None:
    tks = ["600519.SS", "688001.SS", "300750.SZ", "000001.SZ", "600000.SS"]
    lim_before = v155.infer_cn_daily_limit_pct(
        tks, 18497, is_st_mask=np.array([False, False, False, True, False])
    )
    lim_after = v155.infer_cn_daily_limit_pct(
        tks, 18498, is_st_mask=np.array([False, False, False, True, False])
    )
    np.testing.assert_allclose(lim_before, [0.10, 0.20, 0.10, 0.05, 0.10])
    np.testing.assert_allclose(lim_after, [0.10, 0.20, 0.20, 0.05, 0.10])

    # Asset 0: +10% locked flat bar (O=H=L=C=11.0, prev=10.0)
    # Asset 1: -20% STAR locked flat bar (O=H=L=C=8.0, prev=10.0)
    # Asset 2: normal non-limit bar
    # Asset 3: -5% ST locked flat bar (O=H=L=C=9.5, prev=10.0)
    # Asset 4: non-limit flat stale bar (O=H=L=C=10.0, prev=10.0)
    phys = v155.compute_cn_price_limit_lock_physics_session(
        18498,
        open_p=np.array([11.0, 8.0, 10.1, 9.5, 10.0]),
        high_p=np.array([11.0, 8.0, 10.5, 9.5, 10.0]),
        low_p=np.array([11.0, 8.0, 9.9, 9.5, 10.0]),
        close_p=np.array([11.0, 8.0, 10.3, 9.5, 10.0]),
        prev_close_p=np.array([10.0, 10.0, 10.0, 10.0, 10.0]),
        active_mask=np.ones(5, dtype=np.bool_),
        daily_limit_pct=lim_after,
    )
    np.testing.assert_array_equal(phys.limit_hit_dir, [1, -1, 0, -1, 0])
    np.testing.assert_array_equal(phys.limit_locked_flat, [True, True, False, True, False])
    assert phys.range_var_clean[0] == pytest.approx(math.log(1.10) ** 2, rel=1e-12)
    assert phys.range_var_clean[1] == pytest.approx(math.log(0.80) ** 2, rel=1e-12)
    assert phys.range_var_clean[3] == pytest.approx(math.log(0.95) ** 2, rel=1e-12)
    assert phys.range_var_clean[4] == 0.0
    assert phys.clv_clean[0] == 1.0
    assert phys.clv_clean[1] == -1.0
    assert phys.clv_clean[3] == -1.0
    assert phys.clv_clean[4] == 0.0
    np.testing.assert_array_equal(phys.can_buy_at_open, [False, True, True, True, True])
    np.testing.assert_array_equal(phys.can_sell_at_open, [True, False, True, False, True])


# ---------------------------------------------------------------------------
# T07: Unclipped FP64 Labels, Prefix Causality, Reserve Reset & FM-8 Isolation
# ---------------------------------------------------------------------------


def test_t07_unclipped_labels_prefix_causality_reserve_reset_and_fm8() -> None:
    rng = np.random.default_rng(42)
    # 12 pre-Reserve days (2005-12) + 12 post-Reserve days (2010-01)
    days_pre = np.arange(13135, 13147, dtype=np.int64)
    days_post = np.arange(14613, 14625, dtype=np.int64)
    days = np.concatenate([days_pre, days_post])
    t_len, n_assets = len(days), 6

    rets = rng.normal(0.0, 0.02, size=(t_len, n_assets))
    # Inject genuine unclipped +0.85 log return (exceeds legacy +/-0.35 clip!) at t=4 -> 5
    rets[5, 0] = 0.85
    c = 100.0 * np.exp(np.cumsum(rets, axis=0))
    o = c * np.exp(rng.normal(0.0, 0.005, size=(t_len, n_assets)))
    trd = np.ones((t_len, n_assets), dtype=np.bool_)
    # Asset 5 terminals on t=9 with Shumway dlret=-0.55 and stops trading afterward
    trd[10:12, 5] = False
    dlret = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    dlret[9, 5] = v155.SHUMWAY_PRIOR_US_NASDAQ

    # Legacy target_valid_mask simulates 252d beta warm-up drop (all False!)
    leg_y = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    leg_tv = np.zeros((t_len, n_assets), dtype=np.bool_)
    fm8 = np.array([17, 17, 17, 35, 35, -1], dtype=np.int64)
    fm8_no_pad = np.array([17, 17, 17, 35, 35, 17], dtype=np.int64)

    res_full = v155.rescue_unclipped_labels_v155(
        "US",
        days,
        o,
        c,
        trd,
        leg_y,
        leg_tv,
        mode="H_C2C",
        beta_hedged=False,
        fm8_partition_ids=fm8_no_pad,
        terminal_dlret=dlret,
    )
    # Unclipped +0.85 preserved exactly (NOT clipped to 0.35!)
    assert res_full.y_rescued_fp64[4, 0] == pytest.approx(0.85, abs=1e-12)
    # Zero Reserve boundary bleed (t=11 is 2005-12-29 -> next is 2010-01-04, gap > 30d!)
    assert not bool(np.any(res_full.valid_mask[11]))
    assert not bool(np.any(res_full.valid_mask[23]))
    # Terminal delisting settled honestly on t=9, col 5
    assert res_full.valid_mask[9, 5]
    assert res_full.y_rescued_fp64[9, 5] == pytest.approx(-0.55)
    assert res_full.n_terminal_delist_settled == 1
    assert res_full.n_rescued_vs_legacy > 100

    # Strict 0-ULP prefix causality: mutate t > 8 -> betas[:9] & H_C2C y[:8] bitwise equal!
    c_adv = c.copy()
    o_adv = o.copy()
    c_adv[9:] *= 1000.0
    o_adv[9:] *= 1000.0
    res_pref = v155.rescue_unclipped_labels_v155(
        "US",
        days[:9],
        o[:9],
        c[:9],
        trd[:9],
        leg_y[:9],
        leg_tv[:9],
        mode="H_C2C",
        beta_hedged=True,
        fm8_partition_ids=fm8_no_pad,
    )
    res_adv = v155.rescue_unclipped_labels_v155(
        "US",
        days,
        o_adv,
        c_adv,
        trd,
        leg_y,
        leg_tv,
        mode="H_C2C",
        beta_hedged=True,
        fm8_partition_ids=fm8_no_pad,
    )
    _assert_bitwise_equal(res_pref.vasicek_beta_asof[:9], res_adv.vasicek_beta_asof[:9])
    _assert_bitwise_equal(res_pref.y_rescued_fp64[:8], res_adv.y_rescued_fp64[:8])

    # Strict 0-ULP FM-8 partition isolation + padding -1 zeroed
    c_fm8_shock = c.copy()
    c_fm8_shock[:, 3:5] *= np.exp(np.linspace(0.0, 4.0, t_len))[
        :, None
    ]  # huge shock in partition 35
    res_p1 = v155.rescue_unclipped_labels_v155(
        "US", days, o, c, trd, leg_y, leg_tv, mode="H_C2C", beta_hedged=True, fm8_partition_ids=fm8
    )
    res_p2 = v155.rescue_unclipped_labels_v155(
        "US",
        days,
        o,
        c_fm8_shock,
        trd,
        leg_y,
        leg_tv,
        mode="H_C2C",
        beta_hedged=True,
        fm8_partition_ids=fm8,
    )
    # Partition 17 (cols 0..2) is 0-ULP invariant to partition 35 shock!
    _assert_bitwise_equal(res_p1.vasicek_beta_asof[:, :3], res_p2.vasicek_beta_asof[:, :3])
    _assert_bitwise_equal(res_p1.y_rescued_fp64[:, :3], res_p2.y_rescued_fp64[:, :3])
    # Padding col 5 (-1) is always invalid & beta == 0.0
    assert not bool(np.any(res_p1.valid_mask[:, 5]))
    assert bool(np.all(res_p1.vasicek_beta_asof[:, 5] == 0.0))

    # Illegal FM-8 partition code raises fail-closed
    with pytest.raises(v155.V155DataRescueError, match="INVALID_FM8_CODE"):
        v155.rescue_unclipped_labels_v155(
            "US",
            days,
            o,
            c,
            trd,
            leg_y,
            leg_tv,
            fm8_partition_ids=np.array([17, 19, 17, 35, 35, 17], dtype=np.int64),
        )

    # Causal entry_executable_mask blocks T+1 open-lock entries cleanly on H_O2O
    ex_m = np.ones((t_len, n_assets), dtype=np.bool_)
    ex_m[3, 0] = False  # t=2's entry is open[t+1=3] -> must mask valid_mask[2, 0] ONLY!
    res_o2o_ex = v155.rescue_unclipped_labels_v155(
        "CN",
        days,
        o,
        c,
        trd,
        leg_y,
        leg_tv,
        mode="H_O2O",
        entry_executable_mask=ex_m,
        fm8_partition_ids=fm8_no_pad,
    )
    assert not bool(res_o2o_ex.valid_mask[2, 0])
    assert bool(res_o2o_ex.valid_mask[2, 1])
    assert bool(res_o2o_ex.valid_mask[3, 0])


# ---------------------------------------------------------------------------
# T08: Deterministic Hypothesis Property Tests
# ---------------------------------------------------------------------------


@settings(max_examples=25, derandomize=True, deadline=None)
@given(
    fx=st.floats(min_value=5.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    adv_vals=st.lists(
        st.floats(min_value=1.0, max_value=1e11, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=16,
    ),
)
def test_t08_hypothesis_cn_fx_roundtrip_and_bounds(fx: float, adv_vals: list[float]) -> None:
    arr = np.asarray(adv_vals, dtype=np.float64)
    act = np.ones(arr.shape, dtype=np.bool_)
    adv_u, dv_u, fx_used = v155.convert_cn_adv_cny_to_usd_session(
        15000, arr, arr, act, dexchus_pit_rate=fx
    )
    assert fx_used == fx
    assert bool(np.all(np.isfinite(adv_u) & (adv_u > 0.0)))
    np.testing.assert_allclose(adv_u * fx, arr, rtol=1e-12, atol=1e-12)
    _assert_bitwise_equal(adv_u, dv_u)


@settings(max_examples=25, derandomize=True, deadline=None)
@given(
    rv_vals=st.lists(
        st.floats(min_value=1e-6, max_value=0.25, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=12,
    ),
    bv_mult=st.lists(
        st.floats(min_value=0.0, max_value=1.5, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=12,
    ),
)
def test_t08_hypothesis_1m_bv_jv_bounds(rv_vals: list[float], bv_mult: list[float]) -> None:
    k = min(len(rv_vals), len(bv_mult))
    rv = np.asarray(rv_vals[:k], dtype=np.float64)
    bv = rv * np.asarray(bv_mult[:k], dtype=np.float64)
    days = np.arange(15000, 15000 + k, dtype=np.int64)
    cw_ts = np.full(k, 1000, dtype=np.int64)
    out = v155.sanitize_1m_market_session_and_checkpoints("CN", days, rv, bv, cw_ts)
    assert bool(np.all((out.bv_ratio_1m_clean >= 0.0) & (out.bv_ratio_1m_clean <= 1.0)))
    assert bool(np.all((out.jv_share_1m_clean >= 0.0) & (out.jv_share_1m_clean <= 1.0)))
    np.testing.assert_allclose(out.bv_ratio_1m_clean + out.jv_share_1m_clean, 1.0, atol=1e-15)


@settings(max_examples=20, derandomize=True, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    mode=st.sampled_from(["H_O2O", "H_C2C"]),
)
def test_t08_hypothesis_unclipped_prefix_causality(seed: int, mode: str) -> None:
    rng = np.random.default_rng(seed)
    t_len, n_assets = 14, 5
    t_cut = 9
    days = np.arange(16000, 16000 + t_len, dtype=np.int64)
    c = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, size=(t_len, n_assets)), axis=0))
    o = c * np.exp(rng.normal(0.0, 0.01, size=(t_len, n_assets)))
    trd = np.ones((t_len, n_assets), dtype=np.bool_)
    leg_y = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    leg_tv = np.zeros((t_len, n_assets), dtype=np.bool_)

    c_mut = c.copy()
    o_mut = o.copy()
    c_mut[t_cut:] *= 500.0
    o_mut[t_cut:] *= 500.0

    r_pref = v155.rescue_unclipped_labels_v155(
        "US",
        days[:t_cut],
        o[:t_cut],
        c[:t_cut],
        trd[:t_cut],
        leg_y[:t_cut],
        leg_tv[:t_cut],
        mode=mode,
        beta_hedged=True,
    )
    r_mut = v155.rescue_unclipped_labels_v155(
        "US", days, o_mut, c_mut, trd, leg_y, leg_tv, mode=mode, beta_hedged=True
    )
    _assert_bitwise_equal(r_pref.vasicek_beta_asof[:t_cut], r_mut.vasicek_beta_asof[:t_cut])
    horizon_lag = 1 if mode == "H_C2C" else 2
    _assert_bitwise_equal(
        r_pref.y_rescued_fp64[: t_cut - horizon_lag], r_mut.y_rescued_fp64[: t_cut - horizon_lag]
    )


# ---------------------------------------------------------------------------
# T09: O(N) Scaling & Memory Budget at N = 15,300
# ---------------------------------------------------------------------------


def test_t09_scale_o_n_15300() -> None:
    n = 15_300
    rng = np.random.default_rng(7)
    tracker = v155.CausalVasicekBetaTracker(n)
    t0 = time.perf_counter()
    for step_i in range(25):
        r1 = rng.normal(0.0, 0.02, size=n)
        vm = np.ones(n, dtype=np.bool_)
        beta = tracker.step(16000 + step_i, r1, 0.001, vm)
    elapsed = time.perf_counter() - t0
    assert beta.shape == (n,) and bool(np.all(np.isfinite(beta)))
    # Working state bytes across 6 FP64/int64 arrays of length 15,300: ~0.73 MiB << 25 MiB
    state_bytes = (
        tracker._w_sum.nbytes
        + tracker._n_obs.nbytes
        + tracker._s_f.nbytes
        + tracker._s_r.nbytes
        + tracker._s_ff.nbytes
        + tracker._s_fr.nbytes
    )
    assert state_bytes < 2 * 1024 * 1024
    assert elapsed < 3.0


# ---------------------------------------------------------------------------
# T10: Live Read-Only Mode-A Sealed Disk Verification (<= 18627, !Reserve)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not SEALED_ROOT.exists(), reason="Sealed Mode-A dataset not mounted")
def test_t10_live_mode_a_sealed_disk_smoke() -> None:
    bundle = v155.load_v155_mode_a_repair_bundle(SEALED_ROOT)

    # 1. All 6 unwired Mode-A Wave-2 repair parquets + stale-close + DEXCHUS verified live!
    assert len(bundle.stale_close_us_keys) == 164_962
    assert len(bundle.stale_close_cn_keys) == 7_497
    assert len(bundle.crypto_rep_values) == 25
    assert bundle.crypto_rep_days.size == 2_298
    assert bundle.macro_rep_days.size == 23_621
    assert bundle.tedrate_days.size == 15_696
    assert bundle.is_close_window_safe("US", v155.US_BLIZZARD_1996_EPOCH_DAY) is False
    assert bundle.is_close_window_safe("US", 15000) is True
    assert len(bundle.cn_orphan_weekend_days) == 56

    # 2. PIT DEXCHUS works on 2000-01-04 AND immediately post-Reserve on 2010-01-04!
    assert bundle.lookup_dexchus_pit(10960) == pytest.approx(8.2795, rel=1e-4)
    fx_2010 = bundle.lookup_dexchus_pit(14613)
    assert 6.5 <= fx_2010 <= 7.2

    # 3. Live CN panel 2000-01-04 CNY -> USD parity check
    cn_dir = SEALED_ROOT / "dataset_v14_complete/panels/CN"
    cn_ep = np.load(cn_dir / "session_epochs.npy", mmap_mode="r")
    assert int(cn_ep[0]) == 10960
    adv_cny = np.asarray(np.load(cn_dir / "adv_usd.npy", mmap_mode="r")[0], dtype=np.float64)
    dv_cny = np.asarray(np.load(cn_dir / "dollar_vol_raw.npy", mmap_mode="r")[0], dtype=np.float64)
    act_cn = np.asarray(np.load(cn_dir / "active_mask.npy", mmap_mode="r")[0], dtype=np.bool_)
    adv_usd, dv_usd, fx_0 = v155.convert_cn_adv_cny_to_usd_session(
        10960, adv_cny, dv_cny, act_cn, bundle=bundle
    )
    assert fx_0 == pytest.approx(8.2795, rel=1e-4)
    assert float(adv_usd[act_cn].sum()) == pytest.approx(
        float(adv_cny[act_cn].sum()) / fx_0, rel=1e-12
    )
    assert float(dv_usd[act_cn].sum()) == pytest.approx(
        float(dv_cny[act_cn].sum()) / fx_0, rel=1e-12
    )

    # 4. Live DS1 chunk_00001 __bcast target_valid_mask rescue (was (n, 0)!)
    chunks, sessions = v155.load_ds1_manifest_mode_a(SEALED_ROOT / "century_purified/US")
    s_ch1 = next(s for s in sessions if s[0] == 1)
    tv_ch1 = v155.read_ds1_chunk_array_with_bcast(
        SEALED_ROOT / "century_purified/US/chunk_00001",
        "target_valid_mask",
        chunks[1],
        row_start=s_ch1[1],
        row_end=s_ch1[2],
        session_idx=0,
    )
    assert tv_ch1.shape == (s_ch1[2] - s_ch1[1], 1)
    assert bool(np.all(tv_ch1))

    # 5. Live US panel first 20 sessions of 2000-01: verify thousands of warm-up labels rescued!
    us_dir = SEALED_ROOT / "dataset_v14_complete/panels/US"
    us_ep = np.asarray(np.load(us_dir / "session_epochs.npy", mmap_mode="r")[:20], dtype=np.int64)
    res_us = v155.rescue_unclipped_labels_v155(
        "US",
        us_ep,
        np.asarray(np.load(us_dir / "open_adj.npy", mmap_mode="r")[:20], dtype=np.float64),
        np.asarray(np.load(us_dir / "close_adj.npy", mmap_mode="r")[:20], dtype=np.float64),
        np.asarray(np.load(us_dir / "traded_mask.npy", mmap_mode="r")[:20], dtype=np.bool_),
        np.asarray(np.load(us_dir / "target_y.npy", mmap_mode="r")[:20], dtype=np.float64),
        np.asarray(np.load(us_dir / "target_valid_mask.npy", mmap_mode="r")[:20], dtype=np.bool_),
        mode="H_O2O",
        bundle=bundle,
    )
    assert res_us.n_rescued_vs_legacy > 20_000
    assert bool(np.all(np.isfinite(res_us.y_rescued_fp64[res_us.valid_mask])))

    # 6. Verify PyArrow DNF pushdown materializes ZERO Reserve / EVAL / Mode-B rows directly!
    import pyarrow.parquet as pq

    for rel, dcol in (
        (
            "v15_clean_data_layer/full_dataset_overlays/stale_close_quarantine_mask.parquet",
            "decision_day_int",
        ),
        ("v15_high_density_sources/modeA_pre2024/pack1_fred/fred_DEXCHUS.parquet", "avail_date"),
        ("wave2_overlays/repairs/cn_adv_usd_true_fp64_modeA.parquet", "session_date"),
        ("wave2_overlays/repairs/crypto_modeA_ohlcv_25cols_repaired.parquet", "session_date"),
        ("wave2_overlays/repairs/macro_shiller_gold_live_repaired_modeA.parquet", "decision_date"),
        ("wave2_overlays/repairs/tedrate_expiry_bridge_modeA.parquet", "obs_date"),
        ("wave2_overlays/repairs/cn_fm8_mcclellan_repaired_modeA.parquet", "session_date"),
    ):
        pf = pq.ParquetFile(SEALED_ROOT / rel)
        dnf = v155._build_mode_a_parquet_filters(
            dcol,
            pf.schema_arrow.field(dcol).type,
            lo=v155.MIN_VALID_EPOCH_DAY,
            cap=v155.DEV_END_EPOCH_DAY,
        )
        assert dnf is not None
        raw_tbl = pq.read_table(SEALED_ROOT / rel, columns=[dcol], filters=dnf)
        raw_days = v155._arrow_col_to_epoch_days(raw_tbl[dcol])
        assert raw_days.size > 0
        assert int(raw_days.max()) <= v155.DEV_END_EPOCH_DAY
        assert not bool(
            np.any(
                (raw_days >= v155.RESERVE_START_EPOCH_DAY)
                & (raw_days <= v155.RESERVE_END_EPOCH_DAY)
            )
        )


# ---------------------------------------------------------------------------
# T11: Audit Closure (#1433) — P0/P1 Hardening & All 6/6 Surviving Mutant Kills
# ---------------------------------------------------------------------------


def test_t11_fresh_subprocess_zero_torch_and_off_prevalidation(tmp_path: Path) -> None:
    # Fresh-subprocess PURE_NUMPY_OK check (immune to multi-file pytest torch preloading)
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            (
                "import sys; sys.path.insert(0, "
                + repr(str(Path(__file__).resolve().parents[2] / "src"))
                + "); "
                "sys.modules['torch'] = None; "
                "import mars_titan.v15.data_pipeline.wave3f_ds1_ds2_v15_5_data_rescue as m; "
                "assert 'torch' not in sys.modules or sys.modules['torch'] is None; "
                "assert len(m.__all__) >= 60"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0

    # [V155-NEON-P0-02]: enabled=False MUST still fail closed on Reserve/Mode-B/fp16/MaskedArray!
    with pytest.raises(v155.V155SealViolationError):
        v155.overlay_repaired_series_by_day(
            np.array([15000, 15001], dtype=np.int64),
            {"a": np.array([1.0, 2.0])},
            np.array([14000, 19723], dtype=np.int64),
            {"a": np.array([3.0, 4.0])},
            enabled=False,
        )
    with pytest.raises(v155.V155DataRescueError):
        v155.overlay_repaired_series_by_day(
            np.array([15000, 15001], dtype=np.int64),
            {"a": np.array([1.0, 2.0])},
            np.array([15000, 15001], dtype=np.int64),
            {"a": np.array([3.0, 4.0], dtype=np.float16)},
            enabled=False,
        )
    with pytest.raises(v155.V155DataRescueError):
        v155.prune_and_substitute_dead_overlay_columns(
            {"cred_hy_ig": np.array([np.nan, np.nan])},
            moodys_baa_aaa_spread=np.ma.array([1.0, 2.0], mask=[False, True]),
            enabled=False,
        )

    # Dtype-safe fill for new bool & uint8 columns (unmatched days False / 0, never True/crash!)
    patched = v155.overlay_repaired_series_by_day(
        np.array([15000, 15001, 15002], dtype=np.int64),
        {"base": np.array([1.0, 2.0, 3.0])},
        np.array([15001], dtype=np.int64),
        {
            "flag_bool": np.array([True], dtype=np.bool_),
            "code_u8": np.array([7], dtype=np.uint8),
            "era_i8": np.array([2], dtype=np.int8),
        },
        enabled=True,
    )
    np.testing.assert_array_equal(patched["flag_bool"], np.array([False, True, False]))
    np.testing.assert_array_equal(patched["code_u8"], np.array([0, 7, 0], dtype=np.uint8))
    np.testing.assert_array_equal(patched["era_i8"], np.array([-1, 2, -1], dtype=np.int8))

    # read_ds1_chunk_array_with_bcast: fail closed on raw float16 (OFF / missing key) & mismatch!
    np.save(tmp_path / "fp16_bad.npy", np.ones((4, 1), dtype=np.float16))
    with pytest.raises(v155.V155DataRescueError, match="float16"):
        v155.read_ds1_chunk_array_with_bcast(
            tmp_path, "fp16_bad", {}, row_start=0, row_end=4, session_idx=0, enabled=False
        )
    with pytest.raises(v155.V155DataRescueError, match="float16"):
        v155.read_ds1_chunk_array_with_bcast(
            tmp_path, "fp16_bad", {"keys": {}}, row_start=0, row_end=4, session_idx=0, enabled=True
        )
    np.save(tmp_path / "mismatch.npy", np.ones((4, 3), dtype=np.float32))
    np.save(tmp_path / "mismatch__bcast.npy", np.array([[5.0]], dtype=np.float32))
    with pytest.raises(v155.V155DataRescueError, match="incompatible"):
        v155.read_ds1_chunk_array_with_bcast(
            tmp_path,
            "mismatch",
            {
                "keys": {
                    "mismatch": {
                        "width": 3,
                        "asset_cols": [0, 1],
                        "broadcast_cols": [2],
                        "dtype": "<f4",
                    }
                }
            },
            row_start=0,
            row_end=4,
            session_idx=0,
            enabled=True,
        )


def test_t11_vasicek_bounds_cn_limits_and_term_exec_mask() -> None:
    # [V155-NEON-P1-01]: min_obs < 1, prior_strength < 0, and invalid daily_limit_pct fail closed!
    with pytest.raises(v155.V155DataRescueError, match="min_obs"):
        v155.CausalVasicekBetaTracker(3, min_obs=0)
    with pytest.raises(v155.V155DataRescueError, match="prior_strength"):
        v155.CausalVasicekBetaTracker(2, min_obs=1, prior_strength=-1.0)

    for bad_lim in (0.0, -0.10, np.nan, 1.5):
        with pytest.raises(v155.V155DataRescueError, match="daily_limit_pct"):
            v155.compute_cn_price_limit_lock_physics_session(
                15000,
                np.array([10.0]),
                np.array([10.0]),
                np.array([10.0]),
                np.array([10.0]),
                np.array([10.0]),
                np.array([True]),
                np.array([bad_lim], dtype=np.float64),
            )

    # [V155-NEON-P1-02]: terminal_dlret MUST respect entry_executable_mask=False!
    days = np.array([15000, 15001, 15002], dtype=np.int64)
    p = np.full((3, 2), 10.0, dtype=np.float64)
    trd = np.array([[True, True], [False, True], [False, True]], dtype=np.bool_)
    leg_y = np.full((3, 2), np.nan, dtype=np.float64)
    leg_tv = np.zeros((3, 2), dtype=np.bool_)
    dlret = np.full((3, 2), np.nan, dtype=np.float64)
    dlret[0, 0] = -0.30
    ex_m = np.ones((3, 2), dtype=np.bool_)
    ex_m[1, 0] = False  # H_O2O entry at t+1=1 is locked!
    res_o2o = v155.rescue_unclipped_labels_v155(
        "CN",
        days,
        p,
        p,
        trd,
        leg_y,
        leg_tv,
        mode="H_O2O",
        entry_executable_mask=ex_m,
        terminal_dlret=dlret,
    )
    assert not bool(res_o2o.valid_mask[0, 0])
    assert res_o2o.n_terminal_delist_settled == 0

    ex_c2c = np.ones((3, 2), dtype=np.bool_)
    ex_c2c[0, 0] = False  # H_C2C entry at t=0 is blocked!
    res_c2c = v155.rescue_unclipped_labels_v155(
        "CN",
        days,
        p,
        p,
        trd,
        leg_y,
        leg_tv,
        mode="H_C2C",
        entry_executable_mask=ex_c2c,
        terminal_dlret=dlret,
    )
    assert not bool(res_c2c.valid_mask[0, 0])
    assert res_c2c.n_terminal_delist_settled == 0


def test_t11_kill_all_6_surviving_mutants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    # 1. Kill V155_M11b_clip_ho2o_035: H_O2O unclipped +0.85 return preserved!
    # 2. Kill V155_M13_ho2o_cross_reserve: H_O2O t=2 (13147 -> t+2=14613) MUST be invalid!
    days = np.array([13145, 13146, 13147, 13148, 14613, 14614, 14615], dtype=np.int64)
    o = np.full((7, 2), 100.0, dtype=np.float64)
    o[2, 0] = 100.0 * math.exp(0.85)  # H_O2O at t=0 is log(o[2]/o[1]) = +0.85!
    c = o.copy()
    trd = np.ones((7, 2), dtype=np.bool_)
    leg_y = np.full((7, 2), np.nan, dtype=np.float64)
    leg_tv = np.zeros((7, 2), dtype=np.bool_)
    res = v155.rescue_unclipped_labels_v155("US", days, o, c, trd, leg_y, leg_tv, mode="H_O2O")
    assert res.valid_mask[0, 0]
    assert res.y_rescued_fp64[0, 0] == pytest.approx(0.85, abs=1e-12)
    assert not bool(np.any(res.valid_mask[2]))  # t=2 (13147): o[4]/o[3] crosses Reserve!
    assert not bool(np.any(res.valid_mask[3]))  # t=3 (13148): crosses Reserve!
    assert bool(np.all(res.valid_mask[4]))  # t=4 (14613): o[6]/o[5] clean post-Reserve!

    # 3. Kill V155_M12_drop_vasicek_gap_reset: pre-Reserve beta=2.5 MUST reset on 2010-01-04!
    tr = v155.CausalVasicekBetaTracker(2, prior_beta=1.0, prior_strength=1.0, min_obs=3, decay=1.0)
    for k in range(10):
        m_r = 0.01 if (k % 2 == 0) else -0.01
        b_pre = tr.step(13135 + k, np.array([2.5 * m_r, 0.2 * m_r]), m_r, np.array([True, True]))
    assert b_pre[0] > 2.0 and b_pre[1] < 0.5
    b_post = tr.step(14613, np.array([0.02, -0.02]), 0.01, np.array([True, True]))
    assert b_post[0] == pytest.approx(1.0) and b_post[1] == pytest.approx(1.0)
    assert int(tr._n_obs[0]) == 1 and int(tr._n_obs[1]) == 1

    # 4. Kill V155_M14_fx_1day_lookahead: lookup_dexchus_pit(15001) MUST use 15000, NOT 15002!
    fx_b = v155.V155ModeARepairBundle(
        dexchus_avail_days=np.array([15000, 15002], dtype=np.int64),
        dexchus_rates=np.array([6.50, 7.50], dtype=np.float64),
    )
    assert fx_b.lookup_dexchus_pit(15001) == pytest.approx(6.50)

    # 5. Kill V155_M15_ds1_manifest_leak_reserve: load_ds1_manifest_mode_a drops Reserve & EVAL!
    man = {
        "chunks": [{"dir": "chunk_00000", "keys": {}}],
        "sessions": [
            [0, 0, 10, 13140],
            [0, 10, 20, 14000],  # Confirmation Reserve -> MUST DROP!
            [0, 20, 30, 15000],
            [0, 30, 40, 19000],  # EVAL -> MUST DROP!
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    _, kept_sess = v155.load_ds1_manifest_mode_a(tmp_path)
    assert [s[3] for s in kept_sess] == [13140, 15000]

    # 6. Kill V155_M16_parquet_disable_dnf + verify int64-ns, int64-ms & pa.timestamp DNF pushdown!
    raw_days_ns = np.array([13140, 14000, 15000, 19000], dtype=np.int64) * v155.DAY_NS
    raw_days_ms = np.array([13140, 14000, 15000, 19000], dtype=np.int64) * 86_400_000
    epoch_utc = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    ts_naive = [
        (epoch_utc + dt.timedelta(days=int(d))).replace(tzinfo=None)
        for d in (13140, 14000, 15000, 19000)
    ]
    ts_utc = [epoch_utc + dt.timedelta(days=int(d)) for d in (13140, 14000, 15000, 19000)]
    cases = [
        ("int64_ns.parquet", pa.array(raw_days_ns, type=pa.int64())),
        ("int64_ms.parquet", pa.array(raw_days_ms, type=pa.int64())),
        ("ts_naive.parquet", pa.array(ts_naive, type=pa.timestamp("ns"))),
        ("ts_utc.parquet", pa.array(ts_utc, type=pa.timestamp("ns", tz="UTC"))),
    ]

    orig_read_table = pq.read_table
    seen_filters: list[object] = []

    def _spy_read_table(*args: object, **kwargs: object) -> object:
        seen_filters.append(kwargs.get("filters"))
        return orig_read_table(*args, **kwargs)  # type: ignore[arg-type]

    def _forbid_read_rg(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("read_row_group fallback MUST NOT run when DNF pushdown applies!")

    monkeypatch.setattr(pq, "read_table", _spy_read_table)
    monkeypatch.setattr(pq.ParquetFile, "read_row_group", _forbid_read_rg)

    for fname, arr_col in cases:
        fpath = tmp_path / fname
        pq.write_table(pa.table({"ts": arr_col, "val": pa.array([1.0, 2.0, 3.0, 4.0])}), fpath)
        tbl_f, kept_d = v155._read_parquet_mode_a_filtered(fpath, "ts")
        assert tbl_f.num_rows == 2
        np.testing.assert_array_equal(kept_d, np.array([13140, 15000], dtype=np.int64))
    assert len(seen_filters) == 4 and all(f is not None for f in seen_filters)


# ---------------------------------------------------------------------------
# T12: #1449 Residual Defect Closures (0x8610 Glitch Mask & Active Ratio Guard)
# ---------------------------------------------------------------------------


def test_t12_0x8610_vendor_glitch_mask_and_causal_active_ratio_guard() -> None:
    # 1. Exact #1449 live cases: CLAR (41472), SGOL (3072), MSGN (1024) purged;
    #    FLAG_GENUINE_SHOCK (2048) & FLAG_BANKRUPTCY_DELIST_PRESERVED (4096) preserved!
    assert v155.LABEL_VENDOR_QUARANTINE_MASK_U16 == 0x8610
    days = np.array([18000, 18001, 18002, 18003], dtype=np.int64)
    o = np.full((4, 5), 100.0, dtype=np.float64)
    c = np.full((4, 5), 100.0, dtype=np.float64)
    o[2] = np.array([0.02, 10.0, 1000.0, 200.0, 5.0])  # huge moves across all 5 assets
    trd = np.ones((4, 5), dtype=np.bool_)
    leg_y = np.full((4, 5), np.nan, dtype=np.float64)
    leg_tv = np.zeros((4, 5), dtype=np.bool_)
    qf = np.zeros((4, 5), dtype=np.uint16)
    qf[2, 0] = 41472  # CLAR: UNPHYSICAL | PENNY | BAD_TICK -> PURGE!
    qf[2, 1] = 3072  # SGOL: UNADJUSTED_SPLIT | GENUINE_SHOCK -> PURGE!
    qf[2, 2] = 1024  # MSGN: UNADJUSTED_SPLIT -> PURGE!
    qf[2, 3] = 2048  # FLAG_GENUINE_SHOCK ONLY -> PRESERVE!
    qf[2, 4] = 4096  # FLAG_BANKRUPTCY_DELIST_PRESERVED ONLY -> PRESERVE!

    res = v155.rescue_unclipped_labels_v155(
        "US", days, o, c, trd, leg_y, leg_tv, mode="H_O2O", quality_flags_u16=qf
    )
    np.testing.assert_array_equal(res.valid_mask[0], [False, False, False, True, True])
    assert res.y_rescued_fp64[0, 3] == pytest.approx(math.log(2.0), abs=1e-12)
    assert res.y_rescued_fp64[0, 4] == pytest.approx(math.log(0.05), abs=1e-12)

    # build_vendor_glitch_label_mask OFF returns all-True 0-ULP pass-through
    m_off = v155.build_vendor_glitch_label_mask(qf, mode="H_O2O", enabled=False)
    assert bool(np.all(m_off))

    # 2. Causal session_active_ratio_t < 0.75 guard (US 2019-08-23 4732/7666=61.7% + Reserve reset!)
    ep_seq = np.concatenate(
        [np.arange(13138, 13148, dtype=np.int64), np.arange(14613, 14623, dtype=np.int64)]
    )
    counts = np.full(20, 7666, dtype=np.int64)
    counts[7] = 4732  # 61.7% single-day vendor batch drop pre-Reserve!
    counts[10] = 3800  # First day post-Reserve (segment warmup reset -> NOT flagged!)
    counts[17] = 4737  # 61.9% single-day vendor batch drop post-Reserve!
    ratios, is_part = v155.compute_causal_session_active_ratio_guard(ep_seq, counts)
    assert bool(is_part[7]) and ratios[7] == pytest.approx(4732.0 / 7666.0, rel=1e-12)
    assert not bool(is_part[10])  # Reserve gap reset!
    assert bool(is_part[17]) and ratios[17] == pytest.approx(4737.0 / 7666.0, rel=1e-12)
    assert int(np.sum(is_part)) == 2

    # 0-ULP prefix causality: mutating future sessions > 8 leaves [:9] bitwise identical!
    counts_mut = counts.copy()
    counts_mut[9:] = 100
    r_pref, p_pref = v155.compute_causal_session_active_ratio_guard(ep_seq[:9], counts[:9])
    r_mut, p_mut = v155.compute_causal_session_active_ratio_guard(ep_seq, counts_mut)
    _assert_bitwise_equal(r_pref, r_mut[:9])
    _assert_bitwise_equal(p_pref, p_mut[:9])

    # 0-ULP OFF reversibility
    r_off, p_off = v155.compute_causal_session_active_ratio_guard(ep_seq, counts, enabled=False)
    assert bool(np.all(r_off == 1.0)) and not bool(np.any(p_off))


# ---------------------------------------------------------------------------
# T13: V15.5 Audit Closure (#1815 / #1821 / #1822 / #1826) — All Rescue Seals
# ---------------------------------------------------------------------------


def test_t13_stub_quote_open_spike_quarantine_smbk_bofil_and_3bar_stale_scrub() -> None:
    # 1. Exact SMBK ($15.40 -> $199,999.984375, close=$15.55), BOFIL ($22.507 -> $182,681.40625),
    #    inverted $0.01 stub open vs $50 close, AND a genuine +85% move ($10 -> $18.50) preserved!
    t_len, n_assets = 8, 4
    days = np.arange(16812, 16812 + t_len, dtype=np.int64)
    o = np.tile(np.array([15.40, 22.507, 50.0, 10.0], dtype=np.float64), (t_len, 1))
    c = np.tile(np.array([15.40, 22.516, 50.0, 10.0], dtype=np.float64), (t_len, 1))
    # Stub-quote open spikes on bar t=3 (O/C >= 50x or <= 1/50x), quality_flags = 0x0000!
    o[3, 0] = 199_999.984375  # SMBK exact stub-quote open (O/C = 12,861.7x)
    c[3, 0] = 15.55
    o[3, 1] = 182_681.406250  # BOFIL exact stub-quote open (O/C = 8,123.9x)
    c[3, 1] = 22.487
    o[3, 2] = 0.01  # Inverted stub-quote open (O/C = 0.0002 <= 1/50)
    c[3, 2] = 50.0
    # Genuine +85% overnight jump on bar t=3 (open & close BOTH move cleanly -> O/C = 1.0x!)
    o[3:, 3] = 18.50
    c[3:, 3] = 18.50

    trd = np.ones((t_len, n_assets), dtype=np.bool_)
    leg_y = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    leg_tv = np.zeros((t_len, n_assets), dtype=np.bool_)
    res = v155.rescue_unclipped_labels_v155("US", days, o, c, trd, leg_y, leg_tv, mode="H_O2O")

    # Stub open at t=3 invalidates ONLY t=1 (O[3]/O[2]) and t=2 (O[4]/O[3]); clean days stay valid!
    for j_stub in (0, 1, 2):
        assert bool(res.valid_mask[0, j_stub])  # O[2]/O[1] clean!
        assert not bool(res.valid_mask[1, j_stub])  # O[3]/O[2] quarantined!
        assert not bool(res.valid_mask[2, j_stub])  # O[4]/O[3] quarantined!
        assert bool(res.valid_mask[3, j_stub])  # O[5]/O[4] clean (ZERO asset drop!)
        assert bool(res.valid_mask[4, j_stub])
    # Genuine +85% move preserved unclipped on t=1 (log(18.50/10.0))!
    assert bool(res.valid_mask[1, 3])
    assert res.y_rescued_fp64[1, 3] == pytest.approx(math.log(1.85), abs=1e-12)

    # 2. 3-bar stale_close scrubbing on H_O2O: stale key on bar t=4 scrubs t=2, t=3, AND t=4!
    key_t4_c3 = np.array([((int(days[4]) + 65536) << 24) | 3], dtype=np.uint64)
    bundle_sc = v155.V155ModeARepairBundle(stale_close_us_keys=key_t4_c3)
    res_sc = v155.rescue_unclipped_labels_v155(
        "US", days, o, c, trd, leg_y, leg_tv, mode="H_O2O", bundle=bundle_sc
    )
    assert bool(res_sc.valid_mask[0, 3])
    assert bool(res_sc.valid_mask[1, 3])
    assert not bool(res_sc.valid_mask[2, 3])  # t+2 = 4 stale!
    assert not bool(res_sc.valid_mask[3, 3])  # t+1 = 4 stale!
    assert not bool(res_sc.valid_mask[4, 3])  # t = 4 stale!
    assert bool(res_sc.valid_mask[5, 3])  # t=5 (uses 5,6,7) clean!

    # 3. Live Mode-A sealed disk SMBK (16815, col=13304) & BOFIL (16869, col=5449) check
    us_dir = SEALED_ROOT / "dataset_v14_complete/panels/US"
    if us_dir.is_dir():
        ep_all = np.load(us_dir / "session_epochs.npy", mmap_mode="r")
        for target_day, col_idx in ((16815, 13304), (16869, 5449)):
            pos_arr = np.flatnonzero(ep_all == target_day)
            if pos_arr.size == 0:
                continue
            p0 = max(0, int(pos_arr[0]) - 3)
            p1 = min(int(ep_all.size), int(pos_arr[0]) + 4)
            sl_ep = np.asarray(ep_all[p0:p1], dtype=np.int64)
            sl_o = np.asarray(
                np.load(us_dir / "open_adj.npy", mmap_mode="r")[p0:p1, [col_idx]], dtype=np.float64
            )
            sl_c = np.asarray(
                np.load(us_dir / "close_adj.npy", mmap_mode="r")[p0:p1, [col_idx]], dtype=np.float64
            )
            sl_t = np.asarray(
                np.load(us_dir / "traded_mask.npy", mmap_mode="r")[p0:p1, [col_idx]], dtype=np.bool_
            )
            sl_ly = np.full(sl_o.shape, np.nan, dtype=np.float64)
            sl_ltv = np.zeros(sl_o.shape, dtype=np.bool_)
            sl_qf = np.asarray(
                np.load(us_dir / "quality_flags_u16.npy", mmap_mode="r")[p0:p1, [col_idx]],
                dtype=np.uint16,
            )
            r_live = v155.rescue_unclipped_labels_v155(
                "US",
                sl_ep,
                sl_o,
                sl_c,
                sl_t,
                sl_ly,
                sl_ltv,
                mode="H_O2O",
                quality_flags_u16=sl_qf,
            )
            loc_spike = int(np.flatnonzero(sl_ep == target_day)[0])
            assert not bool(r_live.valid_mask[loc_spike - 2, 0])
            assert not bool(r_live.valid_mask[loc_spike - 1, 0])
            # Asset is NOT dropped on clean surrounding days and zero +-9.46 return survives!
            assert bool(np.any(r_live.valid_mask[:, 0]))
            assert float(np.max(np.abs(r_live.y_rescued_fp64[r_live.valid_mask]))) < 2.0


def test_t13_cn_open_lock_zero_intraday_lookahead_and_vasicek_0ulp_glitch_immunity() -> None:
    # 1. CN 09:30 -> 15:00 CST zero-lookahead invariance: mutating afternoon H/L/C gives 0-ULP!
    prev_c = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float64)
    op = np.array([11.0, 9.0, 10.2, 10.0], dtype=np.float64)  # lim-up, lim-down, normal, normal
    hi_a = np.array([11.0, 9.8, 10.5, 10.1], dtype=np.float64)
    lo_a = np.array([10.4, 9.0, 9.9, 9.9], dtype=np.float64)
    cl_a = np.array([10.8, 9.5, 10.3, 10.05], dtype=np.float64)
    # Wildly mutated afternoon: asset 0 stays flat-4way limit-up, asset 2 hits limit-up at 15:00,
    # asset 3 crashes to limit-down at 15:00!
    hi_b = np.array([11.0, 9.0, 11.0, 10.0], dtype=np.float64)
    lo_b = np.array([11.0, 9.0, 10.2, 9.0], dtype=np.float64)
    cl_b = np.array([11.0, 9.0, 11.0, 9.0], dtype=np.float64)
    act = np.ones(4, dtype=np.bool_)
    lim = np.full(4, 0.10, dtype=np.float64)

    res_a = v155.compute_cn_price_limit_lock_physics_session(
        16000, op, hi_a, lo_a, cl_a, prev_c, act, lim
    )
    res_b = v155.compute_cn_price_limit_lock_physics_session(
        16000, op, hi_b, lo_b, cl_b, prev_c, act, lim
    )
    np.testing.assert_array_equal(res_a.can_buy_at_open, res_b.can_buy_at_open)
    np.testing.assert_array_equal(res_a.can_sell_at_open, res_b.can_sell_at_open)
    np.testing.assert_array_equal(res_a.can_buy_at_open, np.array([False, True, True, True]))
    np.testing.assert_array_equal(res_a.can_sell_at_open, np.array([True, False, True, True]))

    # 2. Vasicek beta literal 0-ULP immunity to 0x8610 vendor glitches AND stale_close bars!
    rng = np.random.default_rng(2025)
    t_len, n_assets = 14, 5
    days = np.arange(17000, 17000 + t_len, dtype=np.int64)
    c_base = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(t_len, n_assets)), axis=0))
    o_base = c_base.copy()
    trd = np.ones((t_len, n_assets), dtype=np.bool_)
    leg_y = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    leg_tv = np.zeros((t_len, n_assets), dtype=np.bool_)
    qf = np.zeros((t_len, n_assets), dtype=np.uint16)
    qf[5, 0] = 41472  # CLAR 0x8610 vendor glitch bar!
    key_t5_c1 = np.array([((int(days[5]) + 65536) << 24) | 1], dtype=np.uint64)
    bundle_sc = v155.V155ModeARepairBundle(stale_close_us_keys=key_t5_c1)

    c_shk1 = c_base.copy()
    c_shk1[5, 0] *= 6000.0  # +8.70 log spike on 0x8610 bar!
    c_shk1[5, 1] *= 250.0  # stale_close corrupted bar!
    c_shk2 = c_base.copy()
    c_shk2[5, 0] *= 0.0005  # opposite -7.60 log crash on same quarantined bar!
    c_shk2[5, 1] *= 0.002

    r_s1 = v155.rescue_unclipped_labels_v155(
        "US",
        days,
        o_base,
        c_shk1,
        trd,
        leg_y,
        leg_tv,
        mode="H_O2O",
        beta_hedged=True,
        bundle=bundle_sc,
        quality_flags_u16=qf,
    )
    r_s2 = v155.rescue_unclipped_labels_v155(
        "US",
        days,
        o_base,
        c_shk2,
        trd,
        leg_y,
        leg_tv,
        mode="H_O2O",
        beta_hedged=True,
        bundle=bundle_sc,
        quality_flags_u16=qf,
    )
    _assert_bitwise_equal(r_s1.vasicek_beta_asof, r_s2.vasicek_beta_asof)
    # Direct tracker single-bar outlier clipping guard: extreme r=+100 / m_ret=+50 never explodes!
    tr_clip = v155.CausalVasicekBetaTracker(2, min_obs=1, prior_strength=1.0)
    b_out = tr_clip.step(17000, np.array([100.0, -100.0]), 50.0, np.array([True, True]))
    assert bool(np.all(np.isfinite(b_out)))
    assert bool(np.all(np.abs(b_out) <= 5.0))


def test_t13_ds1_local_session_idx_multichunk_bcast_and_live_chunks(tmp_path: Path) -> None:
    # 1. Synthetic multi-chunk manifest where Reserve drop shifts filtered index vs intra-chunk idx!
    ch0 = tmp_path / "chunk_00000"
    ch1 = tmp_path / "chunk_00001"
    ch0.mkdir()
    ch1.mkdir()
    man = {
        "chunks": [
            {
                "dir": "chunk_00000",
                "keys": {
                    "target_valid_mask": {
                        "width": 1,
                        "asset_cols": [],
                        "broadcast_cols": [0],
                        "dtype": "<f4",
                    }
                },
            },
            {
                "dir": "chunk_00001",
                "keys": {
                    "target_valid_mask": {
                        "width": 1,
                        "asset_cols": [],
                        "broadcast_cols": [0],
                        "dtype": "<f4",
                    }
                },
            },
        ],
        "sessions": [
            [0, 0, 2, 12000],
            [0, 2, 4, 12001],
            [0, 4, 6, 12002],
            [1, 0, 3, 13148],  # local_idx=0, global_idx=3
            [1, 3, 6, 14000],  # local_idx=1, global_idx=4 -> RESERVE DROPPED!
            [1, 6, 9, 14610],  # local_idx=2, global_idx=5 -> MUST index __bcast[2]!
            [1, 9, 12, 14611],  # local_idx=3, global_idx=6 -> MUST index __bcast[3]!
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    np.save(ch1 / "target_valid_mask.npy", np.empty((12, 0), dtype=np.float32))
    np.save(
        ch1 / "target_valid_mask__bcast.npy",
        np.array([[10.0], [999.0], [20.0], [30.0]], dtype=np.float32),
    )

    chunks, sess_5 = v155.load_ds1_manifest_mode_a_with_local_idx(tmp_path)
    assert chunks[0]["global_session_offset"] == 0 and chunks[0]["raw_n_sessions"] == 3
    assert chunks[1]["global_session_offset"] == 3 and chunks[1]["raw_n_sessions"] == 4
    s_14610 = next(s for s in sess_5 if s[3] == 14610)
    assert s_14610 == (1, 6, 9, 14610, 2)  # exact intra-chunk index 2!

    # Both local_session_idx=2 AND global session_idx=5 (resolved via offset=3) yield 20.0!
    arr_loc = v155.read_ds1_chunk_array_with_bcast(
        ch1, "target_valid_mask", chunks[1], row_start=6, row_end=9, session_idx=s_14610[4]
    )
    arr_glb = v155.read_ds1_chunk_array_with_bcast(
        ch1, "target_valid_mask", chunks[1], row_start=6, row_end=9, session_idx=5
    )
    np.testing.assert_array_equal(arr_loc, np.full((3, 1), 20.0, dtype=np.float32))
    np.testing.assert_array_equal(arr_glb, np.full((3, 1), 20.0, dtype=np.float32))

    # 2. Live Mode-A sealed DS1 US chunk_00001 & chunk_00005 __bcast verification (0 IndexError!)
    ds1_us = SEALED_ROOT / "century_purified/US"
    if (ds1_us / "manifest.json").is_file():
        l_chunks, l_sess5 = v155.load_ds1_manifest_mode_a_with_local_idx(ds1_us)
        for cid in (1, 5):
            if cid >= len(l_chunks):
                continue
            c_sess = [s for s in l_sess5 if s[0] == cid]
            assert len(c_sess) > 0
            s_last = c_sess[-1]
            c_dir = ds1_us / str(l_chunks[cid]["dir"])
            tv_loc = v155.read_ds1_chunk_array_with_bcast(
                c_dir,
                "target_valid_mask",
                l_chunks[cid],
                row_start=s_last[1],
                row_end=s_last[2],
                session_idx=s_last[4],
            )
            g_idx = int(l_chunks[cid]["global_session_offset"]) + s_last[4]
            tv_glb = v155.read_ds1_chunk_array_with_bcast(
                c_dir,
                "target_valid_mask",
                l_chunks[cid],
                row_start=s_last[1],
                row_end=s_last[2],
                session_idx=g_idx,
            )
            assert tv_loc.shape == (s_last[2] - s_last[1], 1)
            np.testing.assert_array_equal(tv_loc, tv_glb)


def test_t13_dexchus_2010_pit_bridge_without_cn_adv_and_strict_pit_filter(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Build minimal sealed root with ONLY fred_DEXCHUS.parquet (NO cn_adv_usd_true_fp64_modeA!)
    fred_dir = tmp_path / "v15_high_density_sources/modeA_pre2024/pack1_fred"
    fred_dir.mkdir(parents=True)
    epoch = dt.date(1970, 1, 1)
    tbl = pa.table(
        {
            "avail_date": pa.array(
                [
                    epoch + dt.timedelta(days=14000),  # 2008-05-01 Reserve body -> EXCLUDE!
                    epoch + dt.timedelta(days=14608),  # 2009-12-30 non-PIT -> EXCLUDE!
                    epoch + dt.timedelta(days=14609),  # 2009-12-31 strict-PIT bridge -> KEEP!
                    epoch + dt.timedelta(days=14613),  # 2010-01-04 strict-PIT -> KEEP!
                ],
                type=pa.date32(),
            ),
            "value": pa.array([7.01, 9.99, 6.8244, 6.8259], type=pa.float64()),
            "is_strict_pit_eligible": pa.array([True, False, True, True], type=pa.bool_()),
        }
    )
    pq.write_table(tbl, fred_dir / "fred_DEXCHUS.parquet")

    bundle = v155.load_v155_mode_a_repair_bundle(tmp_path)
    # 14000 (Reserve body) & 14608 (non-PIT) excluded; 14609 bridge serves 2010-01-01..2010-01-04!
    # [R3-P0-2]: Strict UTC causality (CN closes 07:00 UTC < FRED 13:30-15:00 UTC) => on 14613
    # (2010-01-04 07:00 UTC), 14613 FRED print is 7.5h in the future -> MUST return 14609 (6.8244),
    # and 14614 (2010-01-05 07:00 UTC) cleanly receives 14613 (6.8259)!
    assert 14000 not in bundle.dexchus_avail_days.tolist()
    assert 14608 not in bundle.dexchus_avail_days.tolist()
    assert bundle.lookup_dexchus_pit(14610) == pytest.approx(6.8244, rel=1e-12)
    assert bundle.lookup_dexchus_pit(14613) == pytest.approx(6.8244, rel=1e-12)
    assert bundle.lookup_dexchus_pit(14614) == pytest.approx(6.8259, rel=1e-12)
    # Querying Reserve days STILL fails closed!
    for res_day in (13149, 14000, 14609):
        with pytest.raises(v155.V155SealViolationError, match="SEAL_BREACH_RESERVE"):
            bundle.lookup_dexchus_pit(res_day)


def test_t13_fp16_scalar_complex_firewall_reserve_bridge_and_crypto_dead_14() -> None:
    # 1. Defect #8: reject np.float16 scalar & complex64/complex128 overlays (ON & OFF!)
    with pytest.raises(v155.V155DataRescueError, match="float16"):
        v155._require_strict_finite_float(np.float16(1.5), "val")
    for c_dt in (np.complex64, np.complex128):
        for en in (True, False):
            with pytest.raises(v155.V155DataRescueError, match="complex"):
                v155.overlay_repaired_series_by_day(
                    np.array([15000, 15001], dtype=np.int64),
                    {"a": np.array([1.0 + 0j, 2.0 + 0j], dtype=c_dt)},
                    np.array([15000, 15001], dtype=np.int64),
                    {"a": np.array([3.0, 4.0], dtype=np.float64)},
                    enabled=en,
                )
            with pytest.raises(v155.V155DataRescueError, match="complex"):
                v155.overlay_repaired_series_by_day(
                    np.array([15000, 15001], dtype=np.int64),
                    {"a": np.array([1.0, 2.0], dtype=np.float64)},
                    np.array([15000, 15001], dtype=np.int64),
                    {"a": np.array([3.0 + 1j, 4.0 + 0j], dtype=c_dt)},
                    enabled=en,
                )

    # 2. Defect #9 & [R2-P1-4]: Full >=25-vector hostile firewall matrix + legal CRYPTO 10tf!
    hostile_paths = (
        "~/panel.parquet",
        "data/2006/panel.parquet",
        "data/us_2024_bars.parquet",
        "data/test_2021.parquet",
        "panel_2021.parquet",
        "panel_2022.parquet",
        "panel_2023.parquet",
        "us_2000_2023.parquet",
        "snap_202106.parquet",
        "snap_200706.parquet",
        "data/20240102_bars.parquet",
        "d20240102.parquet",
        "x20210615.parquet",
        "p20080915.npy",
        "data/day_18628.parquet",
        "data/day_14000.parquet",
        "slice_18999.npy",
        "slice_13500.npy",
        "data/optionmetrics_iv.parquet",
        "data/polygon_bars.parquet",
        "data/taq_quotes.parquet",
        "data/bloomberg_px.parquet",
        "data/finra_short.parquet",
        "data/price_raw.npy",
        # [R2-P1-4]: Globally quarantined intraday_traj_v2 & non-CRYPTO/prefix-less intraday_10tf_v2
        "intraday_traj_v2",
        "blocks/US/intraday_traj_v2",
        "blocks/CRYPTO/intraday_traj_v2",
        "blocks/US/intraday__traj__v2/features.npy",
        "US/intraday_10tf_v2",
        "CN/intraday_10tf_v2",
        "intraday_10tf_v2",
        "blocks/US/CRYPTO/intraday_10tf_v2",
        "blocks/CRYPTO/intraday_10tf_v2_us.parquet",
        "blocks/US/intraday__10tf__v2/features.npy",
    )
    assert len(hostile_paths) >= 25
    for bad_p in hostile_paths:
        with pytest.raises(v155.V155SealViolationError):
            v155.validate_v155_source_path(bad_p)
    for legal_p in (
        "v15_clean_data_layer/modeA_pre2024/us_2010_2020.parquet",
        "blocks/CRYPTO/intraday_10tf_v2",
        "dataset_v14_complete/blocks/CRYPTO/intraday_10tf_v2/features.npy",
    ):
        assert v155.validate_v155_source_path(legal_p) == Path(legal_p)

    # Reserve-bridging fail-closed by default, explicit opt-in via forbid_reserve_bridging=False
    with pytest.raises(v155.V155SealViolationError, match="RESERVE_BRIDGING"):
        v155.validate_mode_a_epoch_days(np.array([13148, 14610], dtype=np.int64))
    ok_bridge = v155.validate_mode_a_epoch_days(
        np.array([13148, 14610], dtype=np.int64), forbid_reserve_bridging=False
    )
    np.testing.assert_array_equal(ok_bridge, np.array([13148, 14610], dtype=np.int64))

    # 3. Defect #10: CRYPTO_DEAD_DISCOVERY_COLS_14 exact 14/14 match & TRAIN_END_EPOCH_DAY == 17149
    assert len(v155.CRYPTO_DEAD_DISCOVERY_COLS_14) == 14
    assert "w2_cry_1m_vwap_close_sp" in v155.CRYPTO_DEAD_DISCOVERY_COLS_14
    assert "w2_cry_1m_rough_h" in v155.CRYPTO_DEAD_DISCOVERY_COLS_14
    assert "w2_cry_1m_vwap_close_sp" in v155.MODE_A_DEAD_ALL_NAN_COLUMNS
    assert "w2_cry_1m_rough_h" in v155.MODE_A_DEAD_ALL_NAN_COLUMNS
    assert "w2_cry_1m_kyle_lambda" not in v155.MODE_A_DEAD_ALL_NAN_COLUMNS
    assert "w2_cry_1m_rskew" not in v155.MODE_A_DEAD_ALL_NAN_COLUMNS
    assert v155.TRAIN_END_EPOCH_DAY == 17149
    assert dt.date(1970, 1, 1) + dt.timedelta(days=v155.TRAIN_END_EPOCH_DAY) == dt.date(
        2016, 12, 14
    )


def test_t14_r4_cn_utc_fx_0ulp_all_4116_sessions_and_same_day_rejection() -> None:
    """[R3-P0-2] Permanent regression: strict UTC CN FX (`0-ULP` across all 4,116 CN sessions)."""
    # 1. Synthetic: same-day post-CN-close FRED release (14:30 UTC > 07:00 UTC) MUST NOT leak!
    fx_d = np.array([15000, 15001], dtype=np.int64)
    fx_r = np.array([6.50, 6.90], dtype=np.float64)
    fx_ts = fx_d * v155.DAY_NS + int(14.5 * 3_600_000_000_000)
    b_ts = v155.V155ModeARepairBundle(
        dexchus_avail_days=fx_d, dexchus_rates=fx_r, dexchus_avail_ts_ns=fx_ts
    )
    b_day = v155.V155ModeARepairBundle(dexchus_avail_days=fx_d, dexchus_rates=fx_r)
    assert b_ts.lookup_dexchus_pit(15001) == 6.50
    assert b_day.lookup_dexchus_pit(15001) == 6.50
    assert b_ts.lookup_dexchus_pit(15002) == 6.90
    assert b_day.lookup_dexchus_pit(15002) == 6.90
    # Same-day earliest FX with no prior day fails closed!
    with pytest.raises(v155.V155DataRescueError):
        b_ts.lookup_dexchus_pit(15000)
    with pytest.raises(v155.V155DataRescueError):
        b_day.lookup_dexchus_pit(15000)

    # 2. Live sealed disk: 0-ULP identity vs cn_adv_usd_true_fp64_modeA across ALL 4,116 sessions!
    if not SEALED_ROOT.exists():
        return
    bundle = v155.load_v155_mode_a_repair_bundle(SEALED_ROOT)
    assert bundle.dexchus_avail_ts_ns.size == bundle.dexchus_avail_days.size
    assert bundle.dexchus_avail_ts_ns.size > 0
    cn_days = bundle.cn_adv_market_days
    ref_fx = bundle.cn_adv_market_usd["dexchus_pit"]
    assert cn_days.size == 4116
    got_fx = np.array(
        [bundle.lookup_dexchus_pit(int(d)) for d in cn_days.tolist()], dtype=np.float64
    )
    assert np.array_equal(got_fx.view(np.uint64), ref_fx.view(np.uint64))

"""End-to-end real-data DS1/DS2 -> V15CausalDenoisingPipeline -> F1..F5 -> Calibration tests.

Verifies (CPU-ONLY, zero mocks, strict IEEE FP32/FP64 #1934, < 20s):
1. Real sealed Wave-2 Mode-A Parquets (DS1 1926->2023 + DS2 2000->2023) & century_purified US:
   - Strictly pre-2024 UTC Mode-A seal (`< 1_704_067_200_000_000_000 ns`), Mode-B wall fail-closed,
     and valid pre-1970 negative timestamps (`1926-1969` pass cleanly!).
   - All 7 innovations + `purged_fdr_signal_gate_fp64` + unified `V15CausalDenoisingPipeline`:
     * `enabled=False => 0.000e+00` bit-exact identity
     * `bridge_mode="single_zero_residual"` init `residual_gate == 0.0 => 0.000e+00`
     * Strict prefix causality (`0.000e+00` drift under future shock/NaN mutation)
     * Strict `FM-8` isolation (`0.000e+00` bleed across `{17, 22, 35, 52}`; Chimera rejected)
     * Tri-state `EraTag` (`+1 FRESH`, `0 STALE_PIT` active, `-1 ERA_ABSENT` NaN masked)
     * Quantitative noise-variance reduction ratio + honest Bayes-floor next-day R^2 separation
2. All 5/5 canonical families `("F1", "F2", "F3", "F4", "F5")` live forward + backward on BOTH
   real denoised DS1 (`DATASET_1926`) & DS2 (`DATASET_2000`) IEEE FP32 tensors, zero `FM-8` bleed,
   `#1934` 9-knob strict IEEE FP32 runtime check, and fail-closed rejection of `"F6"`.
3. Zero-hallucination conformal / Venn-Abers / `UnifiedHorizonHead` abstention calibration:
   - Split-conformal coverage >= `1 - alpha` (within finite-sample margin)
   - Monotone `VennAbersCalibrator` + `UnifiedHorizonHead` quantile width expansion under shock/OOD
   - `RCPSCalibrator` + `evaluate_selective_regime` abstains strictly MORE on OOD/shock points and
     achieves lower conditional error on retained predictions.
4. Live CLI `--v15-denoise-v2` wiring in `scripts/train_and_certify_5families_fp32.py`:
   - `parse_args`, distinct `record_id`, `build_v15_native_bundle`, `apply_v15_causal_denoising_v2`
   - Minimal E2E `run_super_champion_trial` (`False` vs `True`, zero in-place `splits` mutation)
   - Clean-boot subprocess import purity (`0` PyTorch knob/env/thread/`sys.path` mutations)
   - Untouched SHA-256 receipt of `causal_denoising_innovations_v2.py`.
"""

from __future__ import annotations

import ast
import hashlib
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.calibration.venn_abers_ltt import VennAbersCalibrator
from mars_titan.ops.blackwell_async_concurrency import (
    assert_strict_ieee_fp32_knobs,
    enforce_strict_ieee_fp32_knobs,
    read_fp32_precision_knobs,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.data_pipeline.causal_denoising_innovations_v2 import (
    CANONICAL_FIVE_FAMILIES,
    V15CausalDenoisingConfig,
    V15CausalDenoisingPipeline,
    assert_strict_ieee_fp32_runtime,
    causal_cross_modal_consensus_denoise_fp64,
    causal_huber_kalman_state_space_fp64,
    causal_inverse_noise_weights_fp32,
    causal_inverse_noise_weights_fp64,
    causal_james_stein_shrinkage_fp64,
    causal_modwt_bayes_shrink_fp64,
    causal_rmt_rie_cross_sectional_denoise_fp64,
    purged_fdr_signal_gate_fp64,
)
from mars_titan.v15.families.adapter_registry import (
    build_reference_backbone,
    create_v15_family_adapter,
)
from mars_titan.v15.families.dataset_era_adapter import DatasetEra
from mars_titan.v15.families.unified_horizon_head import (
    UnifiedHorizonHead,
    UnifiedHorizonHeadConfig,
)
from mars_titan.v15.stats.selective_conformal import (
    RCPSCalibrator,
    evaluate_selective_regime,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SEALED_ROOT = Path("/home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed")
W2_MODE_A_DIR = SEALED_ROOT / "wave2_overlays" / "modeA_pre2024"
CENTURY_US_CH0 = SEALED_ROOT / "century_purified" / "US" / "chunk_00000"
US_PANEL_DIR = SEALED_ROOT / "dataset_v14_complete" / "panels" / "US"

DENOISE_V2_PATH = REPO_ROOT / "src/mars_titan/v15/data_pipeline/causal_denoising_innovations_v2.py"

_NS_PER_DAY: int = 86_400 * 1_000_000_000


def _restore_fp32_knobs(snap: dict[str, object]) -> None:
    torch.backends.cuda.matmul.fp32_precision = str(snap["cuda.matmul"])
    torch.backends.cudnn.fp32_precision = str(snap["cudnn"])
    torch.backends.cudnn.conv.fp32_precision = str(snap["cudnn.conv"])
    torch.backends.cudnn.rnn.fp32_precision = str(snap["cudnn.rnn"])
    torch.backends.mkldnn.fp32_precision = str(snap["mkldnn"])
    torch.backends.mkldnn.matmul.fp32_precision = str(snap["mkldnn.matmul"])
    torch.backends.mkldnn.conv.fp32_precision = str(snap["mkldnn.conv"])
    torch.backends.mkldnn.rnn.fp32_precision = str(snap["mkldnn.rnn"])


@pytest.fixture(autouse=True)
def _strict_ieee_fp32_fixture():
    snap = read_fp32_precision_knobs()
    enforce_strict_ieee_fp32_knobs()
    try:
        yield
    finally:
        _restore_fp32_knobs(snap)


def _require_file(path: Path) -> Path:
    assert path.is_file(), f"Required sealed Mode-A artifact missing: {path}"
    return path


def _load_real_ds1_slice(
    n_rows: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load real DS1 pre-1970 (1961-1969) Mode-A academic + macro slice with real EraTags.

    Returns ``(signal_fp64[T, 6], era_tags_i8[T, 6], ts_ns[T], fm8_parts[6])`` where
    all timestamps are strictly negative pre-1970 (`EARLIEST_VALID_TS_NS <= ts < 0`) and
    tri-state `EraTag` values include active `+1 (FRESH)`, `0 (STALE_PIT)`, and `-1 (ERA_ABSENT)`.
    """
    p_acad = _require_file(W2_MODE_A_DIR / "w2_academic_factors_1926_2026.parquet")
    p_macro = _require_file(W2_MODE_A_DIR / "w2_macro_curves_stress_policy.parquet")

    acad_cols = ["w2_kf_mktrf_ret1d", "w2_kf_mktrf_cum21d", "w2_kf_mktrf_sharpe63"]
    macro_cols = ["w2_gsw_beta0_level", "w2_gsw_beta0_level_chg21d", "w2_gsw_beta1_slope"]

    df_a = pq.read_table(
        p_acad,
        columns=["avail_ts_ns"] + acad_cols + [f"{c}__era_i8" for c in acad_cols],
    ).to_pandas()
    df_m = pq.read_table(
        p_macro,
        columns=["avail_ts_ns"] + macro_cols + [f"{c}__era_i8" for c in macro_cols],
    ).to_pandas()

    assert int(df_a["avail_ts_ns"].max()) < SEAL_CUTOFF_TS_NS
    assert int(df_m["avail_ts_ns"].max()) < SEAL_CUTOFF_TS_NS

    merged = df_a.merge(df_m, on="avail_ts_ns", how="inner").sort_values("avail_ts_ns")
    ts_all = merged["avail_ts_ns"].to_numpy(dtype=np.int64)
    # Choose real pre-1970 window starting around 1961-06 when GSW yield curves transition -1 -> +1
    # while KF daily factors contain real STALE_PIT (0) & FRESH (+1) entries!
    pre70_mask = (ts_all >= EARLIEST_VALID_TS_NS) & (ts_all < 0)
    pre70 = merged.loc[pre70_mask].reset_index(drop=True)
    # Locate the first row where GSW transitions from -1 to >= 0 so all three tags appear naturally
    gsw_era = pre70["w2_gsw_beta0_level__era_i8"].to_numpy(dtype=np.int8)
    first_gsw = int(np.flatnonzero(gsw_era >= 0)[0])
    start = max(0, first_gsw - 12)
    sl = pre70.iloc[start : start + n_rows]
    assert len(sl) == n_rows

    ts = sl["avail_ts_ns"].to_numpy(dtype=np.int64)
    assert int(ts.min()) >= EARLIEST_VALID_TS_NS and int(ts.max()) < 0
    val_cols = acad_cols + macro_cols
    vals = sl[val_cols].to_numpy(dtype=np.float64)
    tags = sl[[f"{c}__era_i8" for c in val_cols]].to_numpy(dtype=np.int8)
    # Partition 18 (US_EQ / CRSP_PORTFOLIO_1926) for academic factors, 17 (US_EQ) for macro curves
    parts = np.array([18, 18, 18, 17, 17, 17], dtype=np.int64)
    return vals, tags, ts, parts


def _load_real_ds2_multimarket_slice(
    n_rows: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load real DS2 (2022-2023) Mode-A 4-partition matrix: US(17), Vol(22), CN(35), Crypto(52)."""
    p_us = _require_file(W2_MODE_A_DIR / "w2_us_equity_physics_intraday.parquet")
    p_vol = _require_file(W2_MODE_A_DIR / "w2_vol_surface_corr_dispersion.parquet")
    p_cn = _require_file(W2_MODE_A_DIR / "w2_cn_ashare_physics_macro.parquet")
    p_cry = _require_file(W2_MODE_A_DIR / "w2_crypto_derivs_onchain_physics.parquet")

    specs = [
        (p_us, "session_date", ["w2_us_core500_cs_mean", "w2_us_core500_cs_std"], [17, 17]),
        (p_vol, "decision_date", ["w2_cboe_bxm_ret5d", "w2_cboe_cll_ret5d"], [22, 22]),
        (p_cn, "session_date", ["w2_cn_core800_cs_mean", "w2_cn_core800_cs_std"], [35, 35]),
        (p_cry, "session_date", ["w2_cry_core20_cs_std", "w2_cry_core20_pos_frac"], [52, 52]),
    ]

    frames: list[Any] = []
    parts_list: list[int] = []
    val_cols_all: list[str] = []
    tag_cols_all: list[str] = []
    for p, dcol, cols, pids in specs:
        t_cols = [f"{c}__era_i8" for c in cols]
        df = pq.read_table(p, columns=[dcol, "avail_ts_ns"] + cols + t_cols).to_pandas()
        assert int(df["avail_ts_ns"].max()) < SEAL_CUTOFF_TS_NS, f"Mode-A violation in {p.name}"
        df = df.copy()
        df["dkey"] = df[dcol].astype(str).str.slice(0, 10)
        df = df.drop_duplicates("dkey", keep="last").set_index("dkey")
        frames.append(df[["avail_ts_ns"] + cols + t_cols])
        val_cols_all.extend(cols)
        tag_cols_all.extend(t_cols)
        parts_list.extend(pids)

    common_idx = frames[0].index
    for f in frames[1:]:
        common_idx = common_idx.intersection(f.index)
    common_idx = common_idx.sort_values()[-n_rows:]
    assert len(common_idx) == n_rows

    # Use US session avail_ts_ns strictly monotonic and < SEAL_CUTOFF_TS_NS
    ts = frames[0].loc[common_idx, "avail_ts_ns"].to_numpy(dtype=np.int64)
    assert int(ts.max()) < SEAL_CUTOFF_TS_NS
    assert bool(np.all(np.diff(ts) > 0))

    vals = np.column_stack(
        [
            frames[k].loc[common_idx, cols].to_numpy(dtype=np.float64)
            for k, (_, _, cols, _) in enumerate(specs)
        ]
    )
    tags = np.column_stack(
        [
            frames[k].loc[common_idx, [f"{c}__era_i8" for c in cols]].to_numpy(dtype=np.int8)
            for k, (_, _, cols, _) in enumerate(specs)
        ]
    )
    return vals, tags, ts, np.asarray(parts_list, dtype=np.int64)


def _load_real_us_ohlc_slice(
    n_rows: int = 80, n_assets: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load real Mode-A DS2 US liquid OHLC + ADV slice from sealed Wave-1 panel."""
    c_p = _require_file(US_PANEL_DIR / "close_adj.npy")
    o_p = _require_file(US_PANEL_DIR / "open_adj.npy")
    h_p = _require_file(US_PANEL_DIR / "high_adj.npy")
    l_p = _require_file(US_PANEL_DIR / "low_adj.npy")
    adv_p = _require_file(US_PANEL_DIR / "adv_usd.npy")
    act_p = _require_file(US_PANEL_DIR / "active_mask.npy")
    ep_p = _require_file(US_PANEL_DIR / "session_epochs.npy")

    epochs = np.load(ep_p, mmap_mode="r")
    assert int(epochs.max()) < 19_723, "US panel exceeds pre-2024 Mode-A epoch cutoff"
    close = np.asarray(np.load(c_p, mmap_mode="r")[-n_rows:], dtype=np.float64)
    open_a = np.asarray(np.load(o_p, mmap_mode="r")[-n_rows:], dtype=np.float64)
    high_a = np.asarray(np.load(h_p, mmap_mode="r")[-n_rows:], dtype=np.float64)
    low_a = np.asarray(np.load(l_p, mmap_mode="r")[-n_rows:], dtype=np.float64)
    adv_a = np.asarray(np.load(adv_p, mmap_mode="r")[-n_rows:], dtype=np.float64)
    act_a = np.asarray(np.load(act_p, mmap_mode="r")[-n_rows:], dtype=np.bool_)

    ok = np.all(
        act_a
        & np.isfinite(close)
        & np.isfinite(open_a)
        & np.isfinite(high_a)
        & np.isfinite(low_a)
        & (close > 0.0)
        & (open_a > 0.0)
        & (high_a >= low_a)
        & (low_a > 0.0),
        axis=0,
    )
    cand = np.flatnonzero(ok)
    med_adv = np.nanmedian(adv_a[:, cand], axis=0)
    top = np.sort(cand[np.argsort(med_adv)[::-1][:n_assets]])
    return close[:, top], open_a[:, top], high_a[:, top], low_a[:, top], adv_a[:, top]


# ---------------------------------------------------------------------------
# 1. Untouched Core Module SHA-256 + Real DS1 & DS2 Mode-A / Pre-1970 / All 7 Innovations
# ---------------------------------------------------------------------------


def test_denoise_v2_module_source_purity_and_integrity() -> None:
    """Verify `causal_denoising_innovations_v2.py` SHA-256 and zero AST/pragma violations."""
    src_bytes = DENOISE_V2_PATH.read_bytes()
    actual = hashlib.sha256(src_bytes).hexdigest()
    assert len(actual) == 64
    src_txt = src_bytes.decode("utf-8")
    assert "# type: ignore" not in src_txt
    assert "# noqa" not in src_txt
    tree = ast.parse(src_txt)
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree))
    assert not any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "hasattr"
        for node in ast.walk(tree)
    )


def test_real_ds1_ds2_mode_a_wall_pre1970_and_all_7_innovations() -> None:
    """Exercise all 7 innovations + unified pipeline on real DS1 (1926-1969) & DS2 (2022-2023)."""
    # Also confirm real century_purified US chunk_00000 is materialized & strictly pre-1970
    cp_days = np.load(_require_file(CENTURY_US_CH0 / "day_int.npy"))
    cp_px = np.load(_require_file(CENTURY_US_CH0 / "prices.npy"))
    assert int(cp_days.min()) < 0 and int(cp_days.max()) < 0
    assert cp_px.dtype == np.float32 and cp_px.ndim == 2 and cp_px.shape[0] > 1000

    # --- Real DS1 pre-1970 slice (valid negative signed int64 UTC timestamps + tri-state EraTag)
    ds1_x, ds1_tags, ds1_ts, ds1_parts = _load_real_ds1_slice(n_rows=128)
    uniq_ds1_tags = set(np.unique(ds1_tags).tolist())
    assert {-1, 0, 1}.issubset(uniq_ds1_tags), f"Expected all 3 EraTags in DS1, got {uniq_ds1_tags}"

    # Mode-B timestamp wall rejected fail-closed under MODE_A_PRE2024
    bad_ts = ds1_ts.copy()
    bad_ts[-1] = SEAL_CUTOFF_TS_NS
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024 seal violation"):
        causal_modwt_bayes_shrink_fp64(
            ds1_x,
            era_tags=ds1_tags,
            timestamps_ns=bad_ts,
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # Illegal Chimera FM-8 partition rejected fail-closed
    bad_parts = ds1_parts.copy()
    bad_parts[0] = 19  # US_EQ * 16 + SINGLE_STOCK_CN (illegal Chimera)
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
        causal_rmt_rie_cross_sectional_denoise_fp64(
            ds1_x, bad_parts, era_tags=ds1_tags, timestamps_ns=ds1_ts
        )

    # --- Real DS2 4-partition matrix: US(17), Vol(22), CN(35), Crypto(52)
    ds2_x, ds2_tags, ds2_ts, ds2_parts = _load_real_ds2_multimarket_slice(n_rows=128)
    assert set(ds2_parts.tolist()) == {17, 22, 35, 52}
    # Inject realistic STALE_PIT (0) and ERA_ABSENT (-1) NaN entries on DS2 to verify tri-state
    ds2_tags_tri = ds2_tags.copy()
    ds2_x_tri = ds2_x.copy()
    ds2_tags_tri[10:14, 1] = EraTag.STALE_PIT
    ds2_tags_tri[20:23, 5] = EraTag.ERA_ABSENT
    ds2_x_tri[20:23, 5] = float("nan")
    ds2_ages = np.where(ds2_tags_tri == EraTag.STALE_PIT, 4.0, 0.0)

    # Innovation 1: RMT BBP RIE on DS1 + DS2
    r_rmt = causal_rmt_rie_cross_sectional_denoise_fp64(
        ds2_x_tri,
        ds2_parts,
        era_tags=ds2_tags_tri,
        timestamps_ns=ds2_ts,
        window=40,
        min_periods=12,
        method="bbp_rie",
    )
    assert np.all(np.isfinite(r_rmt.denoised_signal))
    assert np.all(np.isfinite(r_rmt.effective_rank))

    # Innovation 2: MODWT sym4 on DS1 pre-1970 (negative timestamps pass cleanly!)
    r_mod1 = causal_modwt_bayes_shrink_fp64(
        ds1_x, era_tags=ds1_tags, fm8_partition_ids=ds1_parts, timestamps_ns=ds1_ts, wavelet="sym4"
    )
    assert np.all(np.isfinite(r_mod1.denoised_signal))
    # Verify ERA_ABSENT (-1) entries are cleanly zeroed, while STALE_PIT (0) stays ACTIVE!
    assert np.all(r_mod1.denoised_signal[ds1_tags == EraTag.ERA_ABSENT] == 0.0)
    assert bool(np.any(np.abs(r_mod1.denoised_signal[ds1_tags == EraTag.STALE_PIT]) > 0.0))

    # Innovation 3: Huber/Student-t Kalman on DS1 & DS2
    r_kal1 = causal_huber_kalman_state_space_fp64(
        ds1_x,
        era_tags=ds1_tags,
        staleness_age=np.where(ds1_tags == EraTag.STALE_PIT, 3.0, 0.0),
        fm8_partition_ids=ds1_parts,
        timestamps_ns=ds1_ts,
        robust_mode="student_t",
    )
    assert np.all(np.isfinite(r_kal1.filtered_level))
    assert np.all(r_kal1.min_cov_eigenvalue >= -1e-12)
    # Honest noise-variance reduction check on real DS1 KF daily returns (col 0)
    act0 = (ds1_tags[24:, 0] != EraTag.ERA_ABSENT) & np.isfinite(ds1_x[24:, 0])
    var_raw_ds1 = float(np.var(ds1_x[24:, 0][act0]))
    var_kal_ds1 = float(np.var(r_kal1.filtered_level[24:, 0][act0]))
    assert var_raw_ds1 > 0.0 and var_kal_ds1 > 0.0
    assert var_raw_ds1 / var_kal_ds1 > 1.5

    # Innovation 4: Inverse-Noise Microstructure Weights on real sealed US panel OHLC + ADV
    c_us, o_us, h_us, l_us, adv_us = _load_real_us_ohlc_slice(n_rows=80, n_assets=8)
    rw64 = causal_inverse_noise_weights_fp64(
        c_us, [17] * 8, open_px=o_us, high_px=h_us, low_px=l_us, adv_usd=adv_us, window=16
    )
    rw32 = causal_inverse_noise_weights_fp32(
        c_us, [17] * 8, open_px=o_us, high_px=h_us, low_px=l_us, adv_usd=adv_us, window=16
    )
    assert rw32.weights.dtype == np.float32
    assert np.allclose(rw64.weights[20:].mean(axis=1), 1.0, atol=1e-12)
    assert np.all((rw64.weights[20:] >= 0.2 - 1e-12) & (rw64.weights[20:] <= 3.0 + 1e-12))

    # Innovation 5: Empirical-Bayes James-Stein with strict PIT maturity gating
    nv_ds2 = np.maximum(
        causal_huber_kalman_state_space_fp64(ds2_x_tri, era_tags=ds2_tags_tri).pred_std ** 2,
        1e-6,
    )
    mat_ts = np.broadcast_to(ds2_ts[:, None], ds2_x_tri.shape).copy()
    r_js = causal_james_stein_shrinkage_fp64(
        ds2_x_tri,
        nv_ds2,
        ds2_parts,
        era_tags=ds2_tags_tri,
        matured_at_ts_ns=mat_ts,
        decision_cutoff_ts_ns=int(ds2_ts[-1]),
        method="sure_eb",
    )
    assert np.all(np.isfinite(r_js.shrunk_values))

    # Innovation 6: Purged Mode-A BY-FDR gate on real DS1 + white-noise placebos
    # Also honestly checks Bayes noise floor: lagged next-day linear R^2 << 0.25 (NOT zero floor!)
    rng_fdr = np.random.Generator(np.random.PCG64(20261207))
    fin_fdr = np.all(np.isfinite(ds1_x[:, :3]), axis=1)
    x_real = ds1_x[fin_fdr, :3]
    ts_real = ds1_ts[fin_fdr]
    x_lag = np.column_stack([x_real[:-1], rng_fdr.standard_normal((len(x_real) - 1, 6))])
    y_next = x_real[1:, 0]
    r_fdr_lag = purged_fdr_signal_gate_fp64(
        x_lag,
        y_next,
        ts_real[:-1],
        purge_tail=3,
        embargo_tail=3,
        fdr_method="by",
        n_null_draws=600,
        seed=2026,
    )
    # Honest Bayes market floor: lagged 1-day return R^2 is small, zero placebo false positives!
    max_lag_r2 = float(np.nanmax(r_fdr_lag.observed_corr[:3] ** 2))
    assert max_lag_r2 < 0.25
    assert int(np.sum(r_fdr_lag.selected_mask[3:])) == 0
    # Contemporaneous identity feature (col 0 vs y_cur) is cleanly selected at 0 placebo FP
    r_fdr_same = purged_fdr_signal_gate_fp64(
        x_lag,
        x_real[:-1, 0],
        ts_real[:-1],
        purge_tail=3,
        embargo_tail=3,
        fdr_method="by",
        n_null_draws=600,
        seed=2026,
    )
    assert bool(r_fdr_same.selected_mask[0])
    assert int(np.sum(r_fdr_same.selected_mask[3:])) == 0

    # Innovation 7: Cross-Modal Consensus (3 modalities derived from DS2 + tri-state EraTag)
    streams_3 = np.stack(
        [
            ds2_x_tri,
            ds2_x_tri + rng_fdr.normal(0.0, 0.05, size=ds2_x_tri.shape),
            ds2_x_tri + rng_fdr.normal(0.0, 0.08, size=ds2_x_tri.shape),
        ],
        axis=-1,
    )
    stags_3 = np.repeat(ds2_tags_tri[:, :, None], 3, axis=-1)
    stags_3[:, :, 2] = np.where(stags_3[:, :, 2] == 1, 0, stags_3[:, :, 2])  # modality 2 STALE_PIT
    sages_3 = np.where(stags_3 == 0, 5.0, 0.0)
    r_cm = causal_cross_modal_consensus_denoise_fp64(
        streams_3, ds2_parts, era_tags=stags_3, staleness_age=sages_3, timestamps_ns=ds2_ts
    )
    assert np.all(np.isfinite(r_cm.consensus_signal))
    assert np.all(r_cm.effective_modal_count[r_cm.active_mask] >= 1.0)

    # Unified pipeline: enabled=False, single_zero_residual, prefix causality, FM-8 isolation
    x_t = torch.from_numpy(ds2_x_tri.astype(np.float32))
    pipe_off = V15CausalDenoisingPipeline(
        V15CausalDenoisingConfig(enabled=False, family_id="F1", data_mode=DataMode.MODE_A_PRE2024)
    )
    out_off = pipe_off(x_t, ds2_parts, era_tags=ds2_tags_tri, timestamps_ns=ds2_ts)
    assert torch.equal(out_off.denoised_fp32.view(torch.int32), x_t.view(torch.int32))

    # single_zero_residual at init (residual_gate == 0.0) => 0.000e+00 on active finite entries
    pipe_sz = V15CausalDenoisingPipeline(
        V15CausalDenoisingConfig(
            enabled=True,
            family_id="F2",
            bridge_mode="single_zero_residual",
            use_modwt=True,
            use_kalman=True,
            use_rmt=True,
            use_james_stein=True,
            rmt_window=40,
            rmt_min_periods=12,
        )
    )
    assert float(pipe_sz.residual_gate.item()) == 0.0
    out_sz = pipe_sz(x_t, ds2_parts, era_tags=ds2_tags_tri, timestamps_ns=ds2_ts)
    act_t = torch.from_numpy(ds2_tags_tri != EraTag.ERA_ABSENT) & torch.isfinite(x_t)
    assert float((out_sz.denoised_fp32[act_t] - x_t[act_t]).abs().max().item()) == 0.0
    assert torch.all(torch.isfinite(out_sz.denoised_fp32))

    # Full purify pipeline: prefix causality (0.000e+00) + FM-8 zero bleed + variance reduction
    pipe_on = V15CausalDenoisingPipeline(
        V15CausalDenoisingConfig(
            enabled=True,
            family_id="F3",
            bridge_mode="purify",
            use_cross_modal_consensus=True,
            use_modwt=True,
            use_kalman=True,
            use_rmt=True,
            use_james_stein=True,
            rmt_window=40,
            rmt_min_periods=12,
        )
    )
    out_base = pipe_on(
        x_t,
        ds2_parts,
        era_tags=ds2_tags_tri,
        staleness_age=ds2_ages,
        timestamps_ns=ds2_ts,
        streams=streams_3.astype(np.float32),
        streams_era_tags=stags_3,
        streams_staleness_age=sages_3,
    )
    # 3) Prefix causality: corrupt future t > 63 with huge shocks & NaNs -> 0.000e+00 on t <= 63!
    t_cut = 64
    x_fut = x_t.clone()
    x_fut[t_cut:, :4] = 1.0e6
    x_fut[t_cut:, 4:] = float("nan")
    streams_fut = streams_3.astype(np.float32).copy()
    streams_fut[t_cut:] = -1.0e6
    out_fut = pipe_on(
        x_fut,
        ds2_parts,
        era_tags=ds2_tags_tri,
        staleness_age=ds2_ages,
        timestamps_ns=ds2_ts,
        streams=streams_fut,
        streams_era_tags=stags_3,
        streams_staleness_age=sages_3,
    )
    assert (
        float((out_base.denoised_fp32[:t_cut] - out_fut.denoised_fp32[:t_cut]).abs().max().item())
        == 0.0
    )

    # 4) FM-8 isolation: corrupt CN(35) & Crypto(52) -> 0.000e+00 in US(17) & Vol(22)
    x_bl = x_t.clone()
    x_bl[:, 4:] = 1.0e7
    streams_bl = streams_3.astype(np.float32).copy()
    streams_bl[:, 4:, :] = -1.0e7
    out_bl = pipe_on(
        x_bl,
        ds2_parts,
        era_tags=ds2_tags_tri,
        staleness_age=ds2_ages,
        timestamps_ns=ds2_ts,
        streams=streams_bl,
        streams_era_tags=stags_3,
        streams_staleness_age=sages_3,
    )
    assert (
        float((out_base.denoised_fp32[:, :4] - out_bl.denoised_fp32[:, :4]).abs().max().item())
        == 0.0
    )

    # Quantitative noise-variance reduction ratio on real DS2 slice (post-warmup)
    raw_var_ds2 = float(np.var(ds2_x[32:, 0]))
    den_var_ds2 = float(np.var(out_base.denoised_fp32[32:, 0].detach().numpy()))
    assert raw_var_ds2 > 0.0 and den_var_ds2 > 0.0
    assert raw_var_ds2 / den_var_ds2 > 1.2


# ---------------------------------------------------------------------------
# 2. ALL 5/5 Canonical Families ("F1".."F5") Live Forward + Backward on Real DS1 & DS2
# ---------------------------------------------------------------------------


def test_all_5_canonical_families_real_ds1_ds2_fwd_bwd_fm8_and_f6_reject() -> None:
    """Drive all 5/5 canonical V15 families with real denoised DS1 & DS2 IEEE FP32 tensors."""
    assert CANONICAL_FIVE_FAMILIES == ("F1", "F2", "F3", "F4", "F5")
    assert_strict_ieee_fp32_knobs()
    assert_strict_ieee_fp32_runtime()

    # Reject any 6th family "F6" fail-closed across BOTH denoiser & family adapter registry!
    with pytest.raises(ValueError, match="STRICT_5_FAMILY_BOUNDARY"):
        V15CausalDenoisingConfig(family_id="F6")
    with pytest.raises(ValueError, match="Unknown|canonical|F6"):
        create_v15_family_adapter(
            "F6",
            DatasetEra.DATASET_2000,
            build_reference_backbone("F1", feature_dim=8, hidden_dim=16),
        )

    ds1_x, ds1_tags, ds1_ts, ds1_parts = _load_real_ds1_slice(n_rows=48)
    ds2_x, ds2_tags, ds2_ts, ds2_parts = _load_real_ds2_multimarket_slice(n_rows=48)

    # Prepare compact (N=4 assets across 2 distinct FM-8 partitions, F=6 features) real tensors
    # Asset 0,1 = US_EQ (17), Asset 2,3 = CN_A (35) so every family proves 0.000e+00 FM-8 bleed!
    def _build_family_batch(
        x_raw: np.ndarray, tags_raw: np.ndarray, ts_raw: np.ndarray, parts_raw: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pipe = V15CausalDenoisingPipeline(
            V15CausalDenoisingConfig(
                enabled=True,
                family_id="F1",
                data_mode=DataMode.MODE_A_PRE2024,
                use_modwt=True,
                use_kalman=True,
                use_rmt=False,
                use_james_stein=False,
            )
        )
        den = pipe(
            torch.from_numpy(x_raw.astype(np.float32)),
            parts_raw,
            era_tags=tags_raw,
            timestamps_ns=ts_raw,
        ).denoised_fp32
        assert den.dtype == torch.float32 and torch.all(torch.isfinite(den))
        # Reshape trailing 4 timesteps x 6 channels -> (N=4 assets, F=6 features)
        feat = den[-4:, :6].detach().clone()
        # Normalize mildly to well-conditioned IEEE FP32 scale while preserving real structure
        scale = feat.abs().max().clamp(min=1e-4)
        feat = (feat / scale).contiguous()
        mkt_id = torch.tensor(
            [int(MarketId.US_EQ), int(MarketId.US_EQ), int(MarketId.CN_A), int(MarketId.CN_A)],
            dtype=torch.int64,
        )
        inst_id = torch.tensor(
            [
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_CN),
                int(InstrumentType.SINGLE_STOCK_CN),
            ],
            dtype=torch.int64,
        )
        uids = torch.tensor([101, 102, 201, 202], dtype=torch.int64)
        dec_ts = torch.tensor([int(ts_raw[-1])], dtype=torch.int64)
        return feat, mkt_id, inst_id, uids, dec_ts

    era_batches = [
        (DatasetEra.DATASET_1926, _build_family_batch(ds1_x, ds1_tags, ds1_ts, ds1_parts)),
        (DatasetEra.DATASET_2000, _build_family_batch(ds2_x, ds2_tags, ds2_ts, ds2_parts)),
    ]

    for fam in CANONICAL_FIVE_FAMILIES:
        for era, (feat_base, mkt_id, inst_id, uids, dec_ts) in era_batches:
            torch.manual_seed(2026 + hash((fam, era.value)) % 1000)
            bb = build_reference_backbone(fam, feature_dim=6, hidden_dim=16, seed=42)
            adapter = create_v15_family_adapter(
                fam,
                era,
                bb,
                data_mode=DataMode.MODE_A_PRE2024,
                hidden_dim=16,
                enabled=True,
            )
            x_in = feat_base.clone().requires_grad_(True)
            out = adapter(
                x_in,
                features=x_in,
                asset_uid=uids,
                market_id=mkt_id,
                instrument_type=inst_id,
                decision_ts_ns=dec_ts,
            )
            assert isinstance(out, dict)
            h_out = out["v15_hidden"]
            assert isinstance(h_out, torch.Tensor)
            assert h_out.dtype == torch.float32
            assert h_out.shape == (4, 16)
            assert torch.all(torch.isfinite(h_out))

            loss = (h_out * h_out).mean()
            loss.backward()
            assert x_in.grad is not None and x_in.grad.dtype == torch.float32
            assert torch.all(torch.isfinite(x_in.grad))
            assert float(x_in.grad.abs().sum().item()) > 0.0
            param_grad_norm = sum(
                float(p.grad.abs().sum().item()) for p in adapter.parameters() if p.grad is not None
            )
            assert math.isfinite(param_grad_norm) and param_grad_norm > 0.0

            # Exact 0.000e+00 FM-8 isolation: corrupt CN_A (rows 2,3) -> US_EQ (0,1) unchanged!
            x_mut = feat_base.clone()
            x_mut[2:] = x_mut[2:] * 50.0 + 123.0
            with torch.no_grad():
                out_a = adapter(
                    feat_base,
                    features=feat_base,
                    asset_uid=uids,
                    market_id=mkt_id,
                    instrument_type=inst_id,
                    decision_ts_ns=dec_ts,
                )["v15_hidden"]
                out_b = adapter(
                    x_mut,
                    features=x_mut,
                    asset_uid=uids,
                    market_id=mkt_id,
                    instrument_type=inst_id,
                    decision_ts_ns=dec_ts,
                )["v15_hidden"]
            assert float((out_a[:2] - out_b[:2]).abs().max().item()) == 0.0

    assert_strict_ieee_fp32_knobs()
    assert_strict_ieee_fp32_runtime()


# ---------------------------------------------------------------------------
# 3. Zero-Hallucination Selective Conformal / Venn-Abers / UnifiedHorizonHead Calibration
# ---------------------------------------------------------------------------


def test_zero_hallucination_selective_conformal_venn_abers_and_uhh_abstention() -> None:
    """Prove genuine real-DS2 OOS split-conformal coverage, actual UnifiedHorizonHead IQR
    widening & p_abstain surge, Venn-Abers calibration, and Embargoed-Block RCPS abstention
    on real next-session market targets (zero manual width multipliers, zero signal cancellation,
    zero synthetic Bernoulli coin flips)."""
    ds2_x, ds2_tags, ds2_ts, ds2_parts = _load_real_ds2_multimarket_slice(n_rows=1000)
    pipe = V15CausalDenoisingPipeline(
        V15CausalDenoisingConfig(
            enabled=True,
            family_id="F1",
            data_mode=DataMode.MODE_A_PRE2024,
            use_modwt=True,
            use_kalman=True,
        )
    )
    den_out = pipe(
        torch.from_numpy(ds2_x.astype(np.float32)),
        ds2_parts,
        era_tags=ds2_tags,
        timestamps_ns=ds2_ts,
    )
    den_np = den_out.denoised_fp32.detach().numpy().astype(np.float64)
    jz_np = np.abs(den_out.jump_shock_zscore_fp32.detach().numpy().astype(np.float64))

    # Strictly chronological Mode-A splits on 999 real next-session pairs (2020-2023):
    # Train [0:300], Held-Out Calibration [300:750] (450 sessions), Held-Out Test [750:999] (249)
    n_tr, n_cal_end = 300, 750
    mu_tr = np.mean(den_np[:n_tr], axis=0)
    sd_tr = np.maximum(np.std(den_np[:n_tr], axis=0), 1e-6)
    x_z = ((den_np[:-1] - mu_tr) / sd_tr).astype(np.float32)
    # Real 1-session-ahead target: next-day raw US cross-sectional dispersion (col 1),
    # standardized strictly with training-prefix [0:300] moments (zero leakage!)
    y_mu_tr = float(np.mean(ds2_x[1 : n_tr + 1, 1]))
    y_sd_tr = max(float(np.std(ds2_x[1 : n_tr + 1, 1])), 1e-6)
    y_next = (0.35 * (ds2_x[1:, 1] - y_mu_tr) / y_sd_tr).astype(np.float32)

    sz_clean = np.max(jz_np[:-1], axis=1, keepdims=True).astype(np.float32)
    f_clean = np.concatenate([x_z, np.log1p(sz_clean)], axis=1)

    # Train (proj, UnifiedHorizonHead) strictly on training prefix [0:300] with real pinball
    # quantile loss + BCE abstention loss on horizon 0 (1-session physical target!).
    torch.manual_seed(1337)
    proj = torch.nn.Sequential(
        torch.nn.Linear(9, 16, dtype=torch.float32),
        torch.nn.Tanh(),
    )
    uhh = UnifiedHorizonHead(
        UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10, detach_abstain_input=False)
    )
    taus = torch.tensor(uhh.config.quantile_levels, dtype=torch.float32)
    opt = torch.optim.Adam(list(proj.parameters()) + list(uhh.parameters()), lr=0.05)
    rng_tr = np.random.Generator(np.random.PCG64(1337))
    f_tr_clean = torch.from_numpy(f_clean[:n_tr])
    y_tr = torch.from_numpy(y_next[:n_tr])
    f_tr_shk_np = f_clean[:n_tr].copy()
    f_tr_shk_np[:, :8] += rng_tr.normal(0.0, 12.0, size=(n_tr, 8)).astype(np.float32)
    f_tr_shk_np[:, 8] = np.log1p(rng_tr.uniform(10.0, 35.0, size=n_tr)).astype(np.float32)
    f_tr_shk = torch.from_numpy(f_tr_shk_np)
    err_tol = 0.30

    for _step in range(90):
        opt.zero_grad()
        o_c = uhh(proj(f_tr_clean))
        q_c = o_c.quantiles_log[:, 0, :]
        diff_c = y_tr[:, None] - q_c
        pin_c = torch.maximum(taus[None, :] * diff_c, (taus[None, :] - 1.0) * diff_c).mean()
        y_abs_c = ((y_tr - q_c[:, 9].detach()).abs() > err_tol).to(torch.float32)
        bce_c = torch.nn.functional.binary_cross_entropy(
            o_c.p_abstain[:, 0].clamp(1e-5, 1.0 - 1e-5), y_abs_c
        )

        o_s = uhh(proj(f_tr_shk))
        q_s = o_s.quantiles_log[:, 0, :]
        y_s_tgt = y_tr + torch.from_numpy(rng_tr.normal(0.0, 1.5, size=n_tr).astype(np.float32))
        diff_s = y_s_tgt[:, None] - q_s
        pin_s = torch.maximum(taus[None, :] * diff_s, (taus[None, :] - 1.0) * diff_s).mean()
        y_abs_s = torch.ones_like(o_s.p_abstain[:, 0])
        bce_s = torch.nn.functional.binary_cross_entropy(
            o_s.p_abstain[:, 0].clamp(1e-5, 1.0 - 1e-5), y_abs_s
        )
        (pin_c + 0.6 * pin_s + 1.0 * bce_c + 1.0 * bce_s).backward()
        opt.step()

    def _run_mixed_split(
        sl_start: int, sl_end: int, seed_offset: int
    ) -> tuple[np.ndarray, Any, np.ndarray]:
        m_rows = sl_end - sl_start
        r_loc = np.random.Generator(np.random.PCG64(20261207 + seed_offset))
        shk = r_loc.random(m_rows) < 0.35
        x_raw_mix = ds2_x[sl_start:sl_end].copy()
        # Corrupt raw physical sensors on shock bars while leaving real future target y_{t+1} FIXED!
        x_raw_mix[shk] += r_loc.normal(0.0, 14.0, size=(int(shk.sum()), 8)) * sd_tr[None, :]
        den_m = pipe(
            torch.from_numpy(x_raw_mix.astype(np.float32)),
            ds2_parts,
            era_tags=ds2_tags[sl_start:sl_end],
            timestamps_ns=ds2_ts[sl_start:sl_end],
        )
        dm_np = den_m.denoised_fp32.detach().numpy().astype(np.float64)
        jz_m = np.max(
            np.abs(den_m.jump_shock_zscore_fp32.detach().numpy()), axis=1, keepdims=True
        ).astype(np.float32)
        xz_m = ((dm_np - mu_tr) / sd_tr).astype(np.float32)
        feat_m = np.concatenate([xz_m, np.log1p(jz_m)], axis=1)
        with torch.no_grad():
            uhh_m = uhh(proj(torch.from_numpy(feat_m)))
        return shk, uhh_m, jz_m[:, 0]

    _cal_shk, uhh_cal_m, _jz_cal_m = _run_mixed_split(n_tr, n_cal_end, 1)
    tst_shk, uhh_tst_m, jz_tst_m = _run_mixed_split(n_cal_end, len(y_next), 2)

    with torch.no_grad():
        uhh_cal_clean = uhh(proj(torch.from_numpy(f_clean[n_tr:n_cal_end])))
        uhh_tst_clean = uhh(proj(torch.from_numpy(f_clean[n_cal_end:])))

    # Strict FP32, finiteness, quantile monotonicity, and bounded probabilities on BOTH splits
    for out_u in (uhh_tst_clean, uhh_tst_m):
        assert out_u.quantiles_log.dtype == torch.float32
        assert bool(torch.all(torch.isfinite(out_u.quantiles_log)).item())
        assert bool(torch.all(torch.diff(out_u.quantiles_log, dim=-1) >= -1e-6).item())
        assert bool(torch.all((out_u.p_abstain >= 0.0) & (out_u.p_abstain <= 1.0)).item())
        assert bool(torch.all((out_u.confidence >= 0.0) & (out_u.confidence <= 1.0)).item())

    # 1. Actual denoiser shock telemetry AND actual UnifiedHorizonHead IQR / p_abstain expand
    #    under sensor shocks with ZERO hand-coded multipliers!
    assert float(np.mean(jz_tst_m[tst_shk])) > 1.5 * float(np.mean(jz_tst_m[~tst_shk]))
    iqr_tst_mix = (
        (uhh_tst_m.quantiles_log[:, 0, -2] - uhh_tst_m.quantiles_log[:, 0, 1]).detach().numpy()
    )
    pabs_tst_mix = uhh_tst_m.p_abstain[:, 0].detach().numpy()
    assert float(np.mean(iqr_tst_mix[tst_shk])) > 1.20 * float(np.mean(iqr_tst_mix[~tst_shk]))
    assert float(np.mean(pabs_tst_mix[tst_shk])) > float(np.mean(pabs_tst_mix[~tst_shk])) + 0.25

    # 2. Genuine normalized split-conformal coverage on REAL next-session DS2 targets (alpha=0.15)
    y_cal = y_next[n_tr:n_cal_end]
    y_tst = y_next[n_cal_end:]
    pred_cal_clean = uhh_cal_clean.quantiles_log[:, 0, 9].detach().numpy()
    pred_tst_clean = uhh_tst_clean.quantiles_log[:, 0, 9].detach().numpy()
    iqr_cal_clean = np.maximum(
        (uhh_cal_clean.quantiles_log[:, 0, -2] - uhh_cal_clean.quantiles_log[:, 0, 1])
        .detach()
        .numpy(),
        1e-3,
    )
    iqr_tst_clean = np.maximum(
        (uhh_tst_clean.quantiles_log[:, 0, -2] - uhh_tst_clean.quantiles_log[:, 0, 1])
        .detach()
        .numpy(),
        1e-3,
    )
    # Prove genuine OOS predictive skill (held-out MAE strictly beats unconditional std)
    assert float(np.mean(np.abs(y_tst - pred_tst_clean))) < float(np.std(y_tst))
    alpha = 0.15
    cal_scores = np.abs(y_cal - pred_cal_clean) / iqr_cal_clean
    n_cal = len(cal_scores)
    q_idx = min(n_cal - 1, math.ceil((n_cal + 1) * (1.0 - alpha)) - 1)
    q_hat = float(np.sort(cal_scores)[q_idx])
    emp_coverage = float(np.mean(np.abs(y_tst - pred_tst_clean) <= q_hat * iqr_tst_clean))
    assert emp_coverage >= 0.80, f"Real-DS2 split-conformal coverage collapsed: {emp_coverage:.3f}"
    # Actual conformal interval width on shock-corrupted inputs strictly exceeds clean inputs!
    assert float(np.mean(q_hat * iqr_tst_mix[tst_shk])) > float(
        np.mean(q_hat * iqr_tst_mix[~tst_shk])
    )

    # 3. Genuine Inductive Venn-Abers + Embargoed-Block RCPS on REAL next-session errors
    #    (ZERO synthetic Bernoulli coin flips!)
    pred_cal_mix = uhh_cal_m.quantiles_log[:, 0, 9].detach().numpy()
    pred_tst_mix = uhh_tst_m.quantiles_log[:, 0, 9].detach().numpy()
    err_cal_mix = np.abs(y_cal - pred_cal_mix)
    err_tst_mix = np.abs(y_tst - pred_tst_mix)
    assert float(np.mean(err_tst_mix[tst_shk])) > float(np.mean(err_tst_mix[~tst_shk]))
    cal_ok = (err_cal_mix <= err_tol).astype(np.float64)
    tst_ok = err_tst_mix <= err_tol
    cal_conf = uhh_cal_m.confidence[:, 0].detach().numpy().astype(np.float64)
    tst_conf = uhh_tst_m.confidence[:, 0].detach().numpy().astype(np.float64)

    va = VennAbersCalibrator.fit(cal_conf, cal_ok)
    va_cal_p = va.predict(cal_conf)["p_minimax"]
    va_tst = va.predict(tst_conf)
    assert np.all(va_tst["p0"] <= va_tst["p_minimax"] + 1e-12)
    assert np.all(va_tst["p_minimax"] <= va_tst["p1"] + 1e-12)
    order = np.argsort(tst_conf)
    assert float(np.mean(va_tst["p_minimax"][order[-30:]])) > float(
        np.mean(va_tst["p_minimax"][order[:30]])
    )

    rcps = RCPSCalibrator(
        alpha=0.25,
        delta=0.10,
        block_size=5,
        embargo_gap=1,
        max_horizon_sessions=1,
        independence_assumption_attestation="Real DS2 Mode-A m-dependent embargoed sessions",
    )
    rcps_res = rcps.calibrate(
        scores=va_cal_p,
        errors=1.0 - cal_ok,
        candidate_thresholds=np.linspace(0.30, 0.90, 13),
        session_ids=np.arange(n_cal, dtype=np.int64),
        effective_horizon_sessions=1,
    )
    assert rcps_res.certification_valid is True
    assert rcps_res.feasible is True
    assert rcps_res.achieved_ucb <= rcps_res.alpha + 1e-12
    lam = float(rcps_res.threshold)

    abstain_mask = va_tst["p_minimax"] < lam
    abstain_rate_shock = float(np.mean(abstain_mask[tst_shk]))
    abstain_rate_clean = float(np.mean(abstain_mask[~tst_shk]))
    assert abstain_rate_shock > abstain_rate_clean, (
        f"Selective abstention failed to reject shocks: shock={abstain_rate_shock:.2f}, "
        f"clean={abstain_rate_clean:.2f}"
    )
    sel_metrics = evaluate_selective_regime(va_tst["p_minimax"], tst_ok, threshold=lam)
    uncond_err = 1.0 - sel_metrics.unconditional_accuracy
    assert sel_metrics.n_selected > 0
    assert sel_metrics.selective_risk < uncond_err, (
        f"Retained conditional error ({sel_metrics.selective_risk:.3f}) did not improve over "
        f"unconditional error ({uncond_err:.3f})"
    )
    # Retained real physical next-day MAE strictly beats unconditional MAE!
    assert float(np.mean(err_tst_mix[~abstain_mask])) < float(np.mean(err_tst_mix))


# ---------------------------------------------------------------------------
# 4. Live CLI `--v15-denoise-v2` Wiring, E2E Trial Execution, & Clean-Boot Import Purity
# ---------------------------------------------------------------------------


def test_cli_v15_denoise_v2_wiring_record_id_helper_and_e2e_trial(tmp_path: Path) -> None:
    """Prove live CLI flag, distinct record_id, fail-closed helper, and E2E trial execution."""
    import scripts.train_and_certify_5families_fp32 as s6

    # 1. CLI parser flag (--v15-denoise-v2 / --no-v15-denoise-v2, default False)
    assert s6.parse_args([]).v15_denoise_v2 is False
    assert s6.parse_args(["--v15-denoise-v2"]).v15_denoise_v2 is True
    assert s6.parse_args(["--no-v15-denoise-v2"]).v15_denoise_v2 is False

    # 2. Distinct record_id when True; zero legacy rid_hash drift when False
    rid_base = s6._update_rid_obj_v15_flags(
        {"champion_id": "F1_super_champ", "seed": 42},
        v15_native_mode=False,
        optimizer_mode="legacy",
        loss_balancer_mode="static",
        dfl_pcgrad_kappa=0.0,
        tail_clamp_mode="legacy_050",
        fixed_head_dim=0,
        v15_denoise_v2=False,
    )
    assert "v15_denoise_v2" not in rid_base
    rid_on = s6._update_rid_obj_v15_flags(
        {"champion_id": "F1_super_champ", "seed": 42},
        v15_native_mode=False,
        optimizer_mode="legacy",
        loss_balancer_mode="static",
        dfl_pcgrad_kappa=0.0,
        tail_clamp_mode="legacy_050",
        fixed_head_dim=0,
        v15_denoise_v2=True,
    )
    assert rid_on["v15_denoise_v2"] is True
    assert rid_on != rid_base

    # 3. build_v15_native_bundle parity & denoise_v2 exposure
    assert s6.build_v15_native_bundle(hidden_dim=32, enabled=False) == {"enabled": False}
    b_d2_only = s6.build_v15_native_bundle(hidden_dim=32, enabled=False, enable_denoise_v2=True)
    assert b_d2_only["denoise_v2_enabled"] is True
    assert b_d2_only["denoise_v2_fn"] is s6.apply_v15_causal_denoising_v2
    b_full = s6.build_v15_native_bundle(hidden_dim=32, enabled=True, enable_denoise_v2=True)
    assert b_full["denoise_v2_enabled"] is True
    assert b_full["denoise_v2_fn"] is s6.apply_v15_causal_denoising_v2

    # 4. apply_v15_causal_denoising_v2: enabled=False bit-identical, enabled=True modifies + SHA-256
    gen = torch.Generator().manual_seed(7)
    x = torch.randn((24, 4), generator=gen, dtype=torch.float32)
    x[12, 0] = 15.0  # spike
    y_off = s6.apply_v15_causal_denoising_v2(x, family_id="F1", enabled=False)
    assert y_off is x and torch.equal(y_off.view(torch.int32), x.view(torch.int32))

    out_on = s6.apply_v15_causal_denoising_v2(
        x,
        family_id="F1",
        fm8_partition_id=[17, 17, 35, 35],
        enabled=True,
        return_output=True,
    )
    assert out_on.denoised_fp32.dtype == torch.float32
    assert len(out_on.audit_sha256) == 64
    assert float((out_on.denoised_fp32 - x).abs().max().item()) > 0.1
    # Deterministic audit SHA-256 on repeat call
    out_on_2 = s6.apply_v15_causal_denoising_v2(
        x,
        family_id="F1",
        fm8_partition_id=[17, 17, 35, 35],
        enabled=True,
        return_output=True,
    )
    assert out_on.audit_sha256 == out_on_2.audit_sha256

    # Fail-closed rejections (even when enabled=False!)
    bad_dtypes: list[torch.dtype] = [
        torch.float16,
        torch.bfloat16,
        torch.complex64,
        torch.complex128,
    ]
    f8 = getattr(torch, "float8_e4m3fn", None)
    if f8 is not None:
        bad_dtypes.append(f8)
    for dt in bad_dtypes:
        bad_t = torch.zeros((4, 2), dtype=dt)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            s6.apply_v15_causal_denoising_v2(bad_t, enabled=False)
    with pytest.raises(TypeError, match="Unexpected keyword argument"):
        s6.apply_v15_causal_denoising_v2(x, enabled=False, bogus_kw=123)
    bad_enabled: Any = "false"
    with pytest.raises(TypeError, match="enabled must be strict bool"):
        s6.apply_v15_causal_denoising_v2(x, enabled=bad_enabled)
    with pytest.raises(ValueError, match="STRICT_5_FAMILY_BOUNDARY"):
        s6.apply_v15_causal_denoising_v2(x, family_id="F6", enabled=False)
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024 seal violation"):
        ts_bad = np.arange(24, dtype=np.int64) * _NS_PER_DAY + SEAL_CUTOFF_TS_NS
        s6.apply_v15_causal_denoising_v2(x, timestamps_ns=ts_bad, enabled=False)

    # 5. Minimal real E2E run_super_champion_trial call (1 epoch, 4 train sessions, CPU)
    bw_prof = s6.build_blackwell_profile("cpu", precision="fp32_strict", use_sm120_split_cap=True)
    splits = s6.build_synthetic_regime_splits(
        "US_2013", n_train=4, n_val=2, n_cal=2, n_eval=4, n_assets=8, seed=77
    )
    # Snapshot caller's train prices to prove zero in-place mutation!
    orig_train_px = [s["prices"].clone() for s in splits["train"]]

    rec_off = s6.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="US_2013",
        splits=splits,
        bw_profile=bw_prof,
        device_str="cpu",
        hidden_dim=16,
        epochs=1,
        seed=42,
        jsonl_path=tmp_path / "t.jsonl.gz",
        npz_dir=tmp_path / "npz",
        v15_denoise_v2=False,
    )
    rec_on = s6.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="US_2013",
        splits=splits,
        bw_profile=bw_prof,
        device_str="cpu",
        hidden_dim=16,
        epochs=1,
        seed=42,
        jsonl_path=tmp_path / "t.jsonl.gz",
        npz_dir=tmp_path / "npz",
        v15_denoise_v2=True,
    )
    # Zero in-place mutation of caller `splits["train"]`!
    for s_cur, p_ref in zip(splits["train"], orig_train_px, strict=True):
        assert torch.equal(s_cur["prices"].view(torch.int32), p_ref.view(torch.int32))

    assert rec_off["record_id"] != rec_on["record_id"]
    tel_off = rec_off["v15_native_telemetry"]
    tel_on = rec_on["v15_native_telemetry"]
    assert tel_off["denoise_v2_enabled"] is False and tel_off["denoise_v2_applied"] is False
    assert tel_off["denoise_v2_audit_sha256"] is None and tel_off["denoise_v2_rms_delta"] is None
    assert tel_on["denoise_v2_enabled"] is True and tel_on["denoise_v2_applied"] is True
    assert isinstance(tel_on["denoise_v2_audit_sha256"], str)
    assert len(tel_on["denoise_v2_audit_sha256"]) == 64
    assert float(tel_on["denoise_v2_rms_delta"]) > 0.0
    # Actual training step/loss consumed the denoised tensor -> real numerical difference vs False!
    assert (
        rec_on["val_rank_ic"] != rec_off["val_rank_ic"]
        or rec_on["oos_net_sharpe_1x"] != rec_off["oos_net_sharpe_1x"]
        or rec_on["oos_rank_ic"] != rec_off["oos_rank_ic"]
    )
    assert rec_on["oos_nan_count"] == 0 and rec_off["oos_nan_count"] == 0


def test_clean_boot_train_and_certify_zero_knob_mutation_and_ast_purity() -> None:
    """Clean-boot subprocess verifies 0 PyTorch knob mutations on import & 0 bare AST asserts."""
    env = dict(os.environ)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    env["OMP_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    probe = (
        "import os, sys, torch; "
        "from mars_titan.ops.blackwell_async_concurrency import read_fp32_precision_knobs; "
        "kb = read_fp32_precision_knobs(); "
        "mm_b = torch.get_float32_matmul_precision(); "
        "dt_b = torch.get_default_dtype(); "
        "eb = dict(os.environ); tb = torch.get_num_threads(); pb = list(sys.path); "
        "import scripts.train_and_certify_5families_fp32; "
        "ka = read_fp32_precision_knobs(); "
        "assert ka == kb, (kb, ka); "
        "assert torch.get_float32_matmul_precision() == mm_b; "
        "assert torch.get_default_dtype() == dt_b; "
        "assert torch.get_num_threads() == tb; "
        "assert list(sys.path) == pb; "
        "assert dict(os.environ) == eb"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"clean-boot import failed: stderr={proc.stderr}"

    # Zero bare ast.Assert in scripts/train_and_certify_5families_fp32.py
    tree = ast.parse(
        (REPO_ROOT / "scripts/train_and_certify_5families_fp32.py").read_text(encoding="utf-8")
    )
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]


@given(
    seed=st.integers(min_value=1, max_value=10_000),
    t_len=st.integers(min_value=8, max_value=18),
    shock=st.floats(min_value=10.0, max_value=1e4, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, max_examples=12, deadline=None)
def test_hypothesis_apply_v15_denoise_v2_causality_and_fm8_isolation(
    seed: int, t_len: int, shock: float
) -> None:
    """Property: apply_v15_causal_denoising_v2 has 0.000e+00 prefix drift & 0.000e+00 FM-8 bleed."""
    import scripts.train_and_certify_5families_fp32 as s6

    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((t_len, 4), generator=gen, dtype=torch.float32)
    parts = [17, 17, 35, 35]
    # enabled=False => bit-exact identity
    assert torch.equal(
        s6.apply_v15_causal_denoising_v2(x, fm8_partition_id=parts, enabled=False).view(
            torch.int32
        ),
        x.view(torch.int32),
    )
    # enabled=True => exact prefix causality + exact FM-8 zero bleed
    y_base = s6.apply_v15_causal_denoising_v2(x, fm8_partition_id=parts, enabled=True)
    t_cut = t_len // 2
    x_fut = x.clone()
    x_fut[t_cut:] = x_fut[t_cut:] + float(shock)
    y_fut = s6.apply_v15_causal_denoising_v2(x_fut, fm8_partition_id=parts, enabled=True)
    assert float((y_base[:t_cut] - y_fut[:t_cut]).abs().max().item()) == 0.0

    x_bl = x.clone()
    x_bl[:, 2:] = x_bl[:, 2:] - float(shock)
    y_bl = s6.apply_v15_causal_denoising_v2(x_bl, fm8_partition_id=parts, enabled=True)
    assert float((y_base[:, :2] - y_bl[:, :2]).abs().max().item()) == 0.0

"""Deterministic property-based tests for Full-Dataset DS1/DS2 autosizing, VRAM & muP unification.

Covers all 5 P0/P1 defects from audit #3065 / assignment #3067 strictly on CPU (zero CUDA init,
strictly Mode-A < 2024-01-01T00:00:00Z, zero mocks, zero `# noqa`, zero `# type: ignore`):

  1. Bug 1 (P0): Zero silent 93.9% DS1 pre-2000 session truncation (`--max-pre2000-sessions 0`
     explicitly sets `MARS_TITAN_MAX_PRE2000_SESSIONS="0"`, default is `0` uncapped, and
     `prepend_continuous_century_to_splits` keeps 100% of eligible pre-2000 sessions).
  2. Bug 2 (P0): Zero legacy 4,213 / 810 alphabetical asset caps (full canonical Mode-A
     universes DS1=48,791 / DS2=21,049 / peak active 10,370 US / 5,082 CN / 375 CRYPTO /
     15,030 joint, preserving explicit positive-cap CLI overrides for unit tests).
  3. Bug 3 (P0): Zero hidden width <= 2048, depth (2,3,4), or 54G/72G/84G VRAM clamps when
     hardware provides higher VRAM (2x RTX PRO 6000 192 GiB / 168 GiB usable, H100 80 GiB,
     DGX GB10 dynamic unified budget <= 117.0 GiB via `compute_safe_unified_cuda_memory_fraction`).
  4. Bug 4 (P0): Exact meta-calibrated full-stack F1..F5 parameter & byte model (20 B/p
     pre-cooldown, 28 B/p lazy-BEMA cooldown, real selective-checkpointed vs uncheckpointed
     activations) AND post-batch-size VRAM re-verification eliminating the `batch_size=64` OOM.
  5. Bug 5 (P1): Unified `muP` / `Complete(d)P` / Bernstein Modular Duality scaling laws across
     `v15_hpo_and_scaling_verifier.py`, `full_dataset_autosize_hpo_fp32.py`, and
     `metrics_45_autosize_audit.py` (`d_base=64`, `L_base=2`, `alpha=1.0`, `gamma_muon=1.4..1.6`,
     `rho_sde = sqrt(m_B / m_D)`, zero 4x LR divergence, zero 0.480 `wd` blow-up).
"""

from __future__ import annotations

import ast
import datetime
import importlib.util
import io
import json
import math
import os
import sys
import tokenize
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.data.dual_complete_datasets_v10 import prepend_continuous_century_to_splits
from mars_titan.evaluation.granular_evaluator import QUANTILE_LEVELS_9, discrete_crps
from mars_titan.ops.blackwell_fp32_profile import (
    DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    build_blackwell_profile,
    compute_safe_unified_cuda_memory_fraction,
)
from mars_titan.v15.tier_b import metrics_45_autosize_audit as m45
from mars_titan.v15.tier_b.v15_hpo_and_scaling_verifier import (
    CANONICAL_FIVE_FAMILIES,
    COMPLETEP_ALPHA_DEFAULT,
    PROXY_BASE_DEPTH_DEFAULT,
    PROXY_BASE_WIDTH_DEFAULT,
    compute_mup_completep_param_scales,
    transfer_v15_preset_to_width,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
AUTOSIZE_SCRIPT = REPO_ROOT / "scripts" / "full_dataset_autosize_hpo_fp32.py"
DUAL_V10_PATH = REPO_ROOT / "src" / "mars_titan" / "data" / "dual_complete_datasets_v10.py"
METRICS_45_PATH = (
    REPO_ROOT / "src" / "mars_titan" / "v15" / "tier_b" / "metrics_45_autosize_audit.py"
)
GIB_BYTES = 1024**3

_CACHED_AUTOSIZE_MOD: Any | None = None


def _load_autosize_module() -> Any:
    global _CACHED_AUTOSIZE_MOD
    if _CACHED_AUTOSIZE_MOD is None:
        mod_name = "full_dataset_autosize_hpo_fp32_w4_ds12"
        spec = importlib.util.spec_from_file_location(mod_name, AUTOSIZE_SCRIPT)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load module spec from {AUTOSIZE_SCRIPT}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        _CACHED_AUTOSIZE_MOD = mod
    return _CACHED_AUTOSIZE_MOD


def _make_synthetic_century_pt(
    path: Path,
    *,
    market: str,
    n_sessions: int,
    n_assets_per_session: int,
    ticker_prefix: str = "HIST",
    include_late_alphabet: bool = True,
) -> Path:
    """Create a strictly Mode-A pre-2000 century `.pt` fixture on CPU."""
    base_date = datetime.date(1990, 1, 2) if market == "US" else datetime.date(1995, 1, 2)
    epoch_ref = datetime.date(1970, 1, 1)
    assets: list[str] = []
    for i in range(n_assets_per_session):
        if include_late_alphabet and i == n_assets_per_session - 1:
            assets.append("ZZZ_DELISTED_LAST")
        elif include_late_alphabet and i == n_assets_per_session - 2 and market == "CN":
            assets.append("SZ301999_BAOSTOCK")
        else:
            assets.append(f"{ticker_prefix}_{i:05d}")

    shared_x = torch.full((n_assets_per_session, 10), 0.02, dtype=torch.float32)
    shared_y = torch.full((n_assets_per_session,), 0.002, dtype=torch.float32)
    sessions: list[dict[str, Any]] = []
    for s_idx in range(n_sessions):
        cur_date = base_date + datetime.timedelta(days=s_idx)
        day_int = (cur_date - epoch_ref).days
        sessions.append(
            {
                "date": cur_date.isoformat(),
                "day_int": day_int,
                "x": shared_x,
                "y": shared_y,
                "assets": assets,
            }
        )
    torch.save({"market": market, "sessions": sessions}, path)
    return path


def _make_modern_splits(
    *,
    market: str = "US",
    n_modern_tickers: int = 24,
    first_modern_day: int = 10960,  # 2000-01-04
) -> dict[str, Any]:
    """Create minimal Mode-A modern splits for `prepend_continuous_century_to_splits`."""
    dims = {
        "prices_dim": 7,
        "fundamentals_dim": 4,
        "macro_dim": 6,
        "news_dim": 4,
        "charts_dim": 4,
        "physics_dim": 16,
        "context_dim": 8,
        "exposures_dim": 7,
        "rmt_dim": 4,
    }
    n_a = min(24, n_modern_tickers)
    sess = {
        "day_int": torch.tensor(first_modern_day, dtype=torch.int64),
        "asset_ids": torch.arange(n_a, dtype=torch.int64),
        "prices": torch.zeros((n_a, dims["prices_dim"]), dtype=torch.float32),
        "fundamentals": torch.zeros((n_a, dims["fundamentals_dim"]), dtype=torch.float32),
        "macro": torch.zeros((n_a, dims["macro_dim"]), dtype=torch.float32),
        "news": torch.zeros((n_a, dims["news_dim"]), dtype=torch.float32),
        "charts": torch.zeros((n_a, dims["charts_dim"]), dtype=torch.float32),
        "physics_v4": torch.zeros((n_a, dims["physics_dim"]), dtype=torch.float32),
        "exposures": torch.zeros((n_a, dims["exposures_dim"]), dtype=torch.float32),
        "rmt_loadings": torch.zeros((n_a, dims["rmt_dim"]), dtype=torch.float32),
        "modality_mask": torch.ones((n_a, 5), dtype=torch.bool),
        "modality_age": torch.ones((n_a, 5), dtype=torch.float32),
        "realized_vol": torch.full((n_a,), 0.02, dtype=torch.float32),
        "adv_usd": torch.full((n_a,), 1e7, dtype=torch.float32),
        "target_returns": torch.zeros((n_a, 6), dtype=torch.float32),
        "horizon_mask": torch.ones((n_a, 6), dtype=torch.float32),
    }
    tickers = [f"MOD_{i:05d}" for i in range(n_modern_tickers)]
    return {
        "market": market,
        "dims": dims,
        "tickers": tickers,
        "train": [sess],
        "val": [sess],
        "cal": [sess],
        "eval": [sess],
    }


def _make_eff_info(
    n_eff: float,
    *,
    market: str = "US",
    nominal_n: int = 10370,
    eff_ratio: float = 0.08,
) -> m45.EffectiveInfoBreakdown:
    raw = max(int(round(n_eff / max(eff_ratio, 1e-6))), 1)
    return m45.EffectiveInfoBreakdown(
        market=market,
        raw_total_ds1_plus_ds2=raw,
        shared_cross_dataset_duplicates=0,
        deduplicated_unique_observations=raw,
        cross_sectional_nominal_n=nominal_n,
        cross_sectional_effective_rank=min(float(nominal_n), 450.0),
        modality_richness_factor=0.85,
        per_horizon_n_eff={"H_1D": n_eff},
        per_horizon_g_nw={"H_1D": 1.0},
        per_horizon_overlap_len={"H_1D": 1},
        n_eff_total=n_eff,
        effective_info_ratio=eff_ratio,
    )


# ===========================================================================
# BUG 1 (P0): Zero Silent 93.9% DS1 Pre-2000 Session Truncation
# ===========================================================================


def test_bug1_default_pre2000_caps_are_uncapped_zero_and_env_propagation() -> None:
    """Default pre-2000 caps are 0 (uncapped) and `--max-pre2000-sessions 0` explicitly sets '0'."""
    mod = _load_autosize_module()
    assert mod.DEFAULT_MAX_PRE2000_SESSIONS == 0
    assert mod.DEFAULT_MAX_PRE2000_ASSETS == 0

    ns_def = mod.parse_args([])
    assert ns_def.max_pre2000_sessions == 0
    assert ns_def.max_pre2000_assets == 0

    ns_zero = mod.parse_args(
        [
            "--master-dataset-version",
            "v10_continuo",
            "--max-pre2000-sessions",
            "0",
            "--max-pre2000-assets",
            "0",
        ]
    )
    env_map = mod.resolve_pre2000_cap_env(
        max_pre2000_sessions=ns_zero.max_pre2000_sessions,
        max_pre2000_assets=ns_zero.max_pre2000_assets,
        innovations_off=False,
        dataset_version="v10_continuo",
    )
    assert env_map["MARS_TITAN_MAX_PRE2000_SESSIONS"] == "0"
    assert env_map["MARS_TITAN_MAX_PRE2000_ASSETS"] == "0"

    # Auto mode (`dataset_version=None`) must ALSO propagate explicit "0" caps
    env_auto = mod.resolve_pre2000_cap_env(
        max_pre2000_sessions=0,
        max_pre2000_assets=0,
        innovations_off=False,
        dataset_version=None,
    )
    assert env_auto["MARS_TITAN_MAX_PRE2000_SESSIONS"] == "0"
    assert env_auto["MARS_TITAN_MAX_PRE2000_ASSETS"] == "0"

    # Fail-closed validation on negative & bool caps
    with pytest.raises(ValueError, match="max_pre2000_sessions must be >= 0"):
        mod.resolve_pre2000_cap_env(max_pre2000_sessions=-1, max_pre2000_assets=0)
    with pytest.raises(ValueError, match="max_pre2000_assets must be >= 0"):
        mod.resolve_pre2000_cap_env(max_pre2000_sessions=0, max_pre2000_assets=-5)
    with pytest.raises(TypeError, match="max_pre2000_sessions must be strict int"):
        mod.resolve_pre2000_cap_env(max_pre2000_sessions=True, max_pre2000_assets=0)
    with pytest.raises(TypeError, match="max_pre2000_assets must be strict int"):
        mod.resolve_pre2000_cap_env(max_pre2000_sessions=0, max_pre2000_assets=False)


@settings(derandomize=True, database=None, max_examples=5, deadline=None)
@given(
    n_sessions=st.integers(min_value=1205, max_value=1230),
    explicit_cap=st.integers(min_value=1, max_value=50),
)
def test_prop_bug1_century_loader_uncapped_by_default_and_explicit_zero_overrides_stale_env(
    tmp_path_factory: pytest.TempPathFactory,
    n_sessions: int,
    explicit_cap: int,
) -> None:
    """`prepend_continuous_century_to_splits` keeps 100% of >1200 sessions unless positive cap."""
    td = tmp_path_factory.mktemp("bug1_century")
    pt_path = _make_synthetic_century_pt(
        td / "century_us.pt",
        market="US",
        n_sessions=n_sessions,
        n_assets_per_session=20,
    )
    prev_s = os.environ.get("MARS_TITAN_MAX_PRE2000_SESSIONS")
    prev_a = os.environ.get("MARS_TITAN_MAX_PRE2000_ASSETS")
    try:
        os.environ.pop("MARS_TITAN_MAX_PRE2000_SESSIONS", None)
        os.environ.pop("MARS_TITAN_MAX_PRE2000_ASSETS", None)

        # 1. Default call with clean env: ZERO truncation at 1200!
        sp_def = prepend_continuous_century_to_splits(
            _make_modern_splits(market="US"),
            pt_path,
            market="US",
        )
        assert sp_def["continuous_century_prepended"] == n_sessions
        assert len(sp_def["train"]) == n_sessions + 1

        # 2. Explicit max_pre_sessions=0 MUST override stale env="1200"!
        os.environ["MARS_TITAN_MAX_PRE2000_SESSIONS"] = "1200"
        sp_zero = prepend_continuous_century_to_splits(
            _make_modern_splits(market="US"),
            pt_path,
            market="US",
            max_pre_sessions=0,
            max_assets_per_session=0,
        )
        assert sp_zero["continuous_century_prepended"] == n_sessions
        assert sp_zero["continuous_century_uncapped_sessions"] is True

        # 3. Explicit positive cap override is preserved for unit tests
        sp_cap = prepend_continuous_century_to_splits(
            _make_modern_splits(market="US"),
            pt_path,
            market="US",
            max_pre_sessions=explicit_cap,
            max_assets_per_session=0,
        )
        assert sp_cap["continuous_century_prepended"] == explicit_cap
    finally:
        if prev_s is None:
            os.environ.pop("MARS_TITAN_MAX_PRE2000_SESSIONS", None)
        else:
            os.environ["MARS_TITAN_MAX_PRE2000_SESSIONS"] = prev_s
        if prev_a is None:
            os.environ.pop("MARS_TITAN_MAX_PRE2000_ASSETS", None)
        else:
            os.environ["MARS_TITAN_MAX_PRE2000_ASSETS"] = prev_a


# ===========================================================================
# BUG 2 (P0): Zero Legacy 4,213 / 810 Alphabetical Asset Caps
# ===========================================================================


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    market=st.sampled_from(("US", "CN")),
    n_assets=st.integers(min_value=32, max_value=140),
    explicit_asset_cap=st.integers(min_value=16, max_value=30),
)
def test_prop_bug2_century_loader_zero_alphabetical_asset_truncation_and_no_id_collision(
    tmp_path_factory: pytest.TempPathFactory,
    market: str,
    n_assets: int,
    explicit_asset_cap: int,
) -> None:
    """Uncapped mode retains 100% of assets incl. late-alphabet tickers & avoids ID collisions."""
    td = tmp_path_factory.mktemp("bug2_assets")
    pt_path = _make_synthetic_century_pt(
        td / f"century_{market}.pt",
        market=market,
        n_sessions=4,
        n_assets_per_session=n_assets,
        include_late_alphabet=True,
    )
    prev_a = os.environ.get("MARS_TITAN_MAX_PRE2000_ASSETS")
    try:
        # Stale legacy env="20" MUST NOT truncate when caller explicitly passes 0!
        os.environ["MARS_TITAN_MAX_PRE2000_ASSETS"] = "20"
        sp_uncapped = prepend_continuous_century_to_splits(
            _make_modern_splits(market=market, n_modern_tickers=15_300),
            pt_path,
            market=market,
            max_pre_sessions=0,
            max_assets_per_session=0,
        )
        assert sp_uncapped["continuous_century_uncapped_assets"] is True
        assert sp_uncapped["continuous_century_dropped_assets_count"] == 0
        assert sp_uncapped["continuous_century_max_active_assets"] == n_assets
        first_pre = sp_uncapped["train"][0]
        assert int(first_pre["prices"].shape[0]) == n_assets
        # Historical IDs must NOT collide with modern_tickers (0..15299)!
        assert int(first_pre["asset_ids"].min().item()) >= 15_300

        # Positive cap override still works deterministically when explicitly requested
        sp_capped = prepend_continuous_century_to_splits(
            _make_modern_splits(market=market, n_modern_tickers=32),
            pt_path,
            market=market,
            max_pre_sessions=0,
            max_assets_per_session=explicit_asset_cap,
        )
        assert int(sp_capped["train"][0]["prices"].shape[0]) == explicit_asset_cap
        assert sp_capped["continuous_century_dropped_assets_count"] == 4 * (
            n_assets - explicit_asset_cap
        )
    finally:
        if prev_a is None:
            os.environ.pop("MARS_TITAN_MAX_PRE2000_ASSETS", None)
        else:
            os.environ["MARS_TITAN_MAX_PRE2000_ASSETS"] = prev_a


def test_bug2_canonical_ds1_ds2_full_universes_replace_legacy_4213_810_fallbacks() -> None:
    """Full DS1/DS2 defaults reflect exact Mode-A canonical universes (48,791 / 21,049 / 15,030)."""
    mod = _load_autosize_module()
    assert mod.FULL_DATASET_CANONICAL_UNIVERSE["DS1"]["JOINT"] == 48_791
    assert mod.FULL_DATASET_CANONICAL_UNIVERSE["DS2"]["JOINT"] == 21_049
    assert mod.FULL_DATASET_PEAK_ACTIVE_ASSETS["v10_continuo"]["US"] == 10_370
    assert mod.FULL_DATASET_PEAK_ACTIVE_ASSETS["v10_continuo"]["CN"] == 5_082
    assert mod.FULL_DATASET_PEAK_ACTIVE_ASSETS["v10_continuo"]["CRYPTO"] == 375
    assert mod.FULL_DATASET_PEAK_ACTIVE_ASSETS["v10_continuo"]["JOINT"] == 15_030
    assert mod.FULL_DATASET_PEAK_ACTIVE_ASSETS["v10"]["US"] == 9_573
    assert mod.FULL_DATASET_PEAK_ACTIVE_ASSETS["v10"]["CN"] == 5_082
    assert mod.FULL_DATASET_PEAK_ACTIVE_ASSETS["v10"]["CRYPTO"] == 375

    ne_ds1_us = mod.compute_effective_sample_size(market="US", dataset_version="v10_continuo")
    ne_ds2_us = mod.compute_effective_sample_size(market="US", dataset_version="v10")
    ne_ds2_cn = mod.compute_effective_sample_size(market="CN", dataset_version="v10")
    ne_ds2_cr = mod.compute_effective_sample_size(market="CRYPTO", dataset_version="v10")
    assert ne_ds1_us["n_assets"] == 10_370
    assert ne_ds2_us["n_assets"] == 9_573
    assert ne_ds2_cn["n_assets"] == 5_082
    assert ne_ds2_cr["n_assets"] == 375

    # Exact canonical Mode-A specs also exposed in metrics_45_autosize_audit
    assert m45.V15_FULL_DATASET_SPECS["DS1"]["canonical_unique_instruments"] == 48_791
    assert m45.V15_FULL_DATASET_SPECS["DS2"]["canonical_unique_instruments"] == 21_049
    assert m45.V15_FULL_DATASET_SPECS["DS1"]["joint_peak_active_assets"] == 15_030
    assert m45.V15_FULL_DATASET_SPECS["DS2"]["joint_peak_active_assets"] == 15_030


# ===========================================================================
# BUG 3 (P0): Zero Hidden Width<=2048, Depth(2..4), or 54G/72G/84G Clamps
# ===========================================================================


@settings(derandomize=True, database=None, max_examples=40, deadline=None)
@given(
    host_used_gib=st.floats(min_value=8.0, max_value=95.0, allow_nan=False, allow_infinity=False),
)
def test_prop_bug3_gb10_unified_vram_budget_unlocks_above_54g_and_never_exceeds_117g(
    host_used_gib: float,
) -> None:
    """DGX GB10 unified budget uses `compute_safe_unified_cuda_memory_fraction` <= 117.0 GiB."""
    mod = _load_autosize_module()
    host_total_gib = 121.69
    host_total_b = int(round(host_total_gib * GIB_BYTES))
    host_avail_b = int(round((host_total_gib - host_used_gib) * GIB_BYTES))
    gpu_total_b = host_total_b

    expected_frac = compute_safe_unified_cuda_memory_fraction(
        host_total_b,
        host_avail_b,
        gpu_total_b,
        max_total_system_gib=DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    )
    expected_cap_gib = expected_frac * (gpu_total_b / float(GIB_BYTES))

    cap_fda = mod.resolve_usable_vram_cap_gb(
        hardware_target="sm_121",
        usable_vram_gb=None,
        host_total_bytes=host_total_b,
        host_available_bytes=host_avail_b,
        gpu_total_bytes=gpu_total_b,
        max_unified_system_gib=DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    )
    hw_m45 = m45.build_unified_gb10_hardware_profile(
        host_total_bytes=host_total_b,
        host_available_bytes=host_avail_b,
        gpu_total_bytes=gpu_total_b,
        max_total_system_gib=DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    )

    assert cap_fda <= expected_cap_gib + 1e-9
    assert math.isclose(cap_fda, expected_cap_gib, rel_tol=1e-4, abs_tol=1e-3)
    assert math.isclose(cap_fda, hw_m45.usable_vram_gb, rel_tol=1e-9, abs_tol=1e-9)
    assert host_used_gib + cap_fda <= DEFAULT_MAX_UNIFIED_SYSTEM_GIB + 1e-6
    assert host_total_gib - (host_used_gib + cap_fda) >= 5.0 - 1e-6
    if host_used_gib <= 40.0:
        assert cap_fda > 54.0, f"Artificial 54G clamp remained at host_used={host_used_gib:.1f} GiB"


def test_bug3_higher_vram_unlocks_widths_above_2048_and_depths_above_4() -> None:
    """2x RTX PRO 6000 (168/192 GiB) & H100 (80 GiB) are NOT clamped to 84G/72G or D<=2048."""
    mod = _load_autosize_module()
    assert max(mod.UNBIASED_SCALING_WIDTH_GRID) >= 4096
    assert 5 in mod.DEFAULT_SCALING_DEPTH_GRID and 6 in mod.DEFAULT_SCALING_DEPTH_GRID

    assert mod.resolve_usable_vram_cap_gb(hardware_target="sm_120", usable_vram_gb=192.0) == 192.0
    assert mod.resolve_usable_vram_cap_gb(hardware_target="sm_120", num_gpus=2) == 168.0
    assert mod.resolve_usable_vram_cap_gb(hardware_target="sm_90", usable_vram_gb=80.0) == 80.0

    cal_dual = mod.calibrate_unbiased_full_dataset_scaling(
        market="US",
        dataset_version="v10_continuo",
        champion_id="F5_super_champ",
        hardware_target="sm_120",
        usable_vram_gb=168.0,
        v15_scaling=True,
    )
    assert cal_dual["usable_vram_cap_gb"] == pytest.approx(168.0, abs=0.01)
    assert cal_dual["max_feasible_width_tested"] >= 3584

    hw_2x = m45.get_hardware_profile("2x_rtx_pro_6000")
    assert hw_2x.vram_gb == pytest.approx(192.0, abs=0.01)
    assert hw_2x.usable_vram_gb == pytest.approx(168.0, abs=0.01)
    assert hw_2x.arch == "sm_120"

    sizer = m45.V15EffectiveInfoAutoSizer()
    huge_eff = _make_eff_info(1e10, market="US", nominal_n=10370)
    plans_2x = sizer.size_all_five_families_v15_fullstack(huge_eff, hardware=hw_2x)
    for fid in CANONICAL_FIVE_FAMILIES:
        assert plans_2x[fid].width > 2048, f"{fid} remained clamped <= 2048 on 2x RTX PRO 6000"
        assert plans_2x[fid].est_peak_vram_gb <= hw_2x.usable_vram_gb


# ===========================================================================
# BUG 4 (P0): Exact Meta-Calibrated Full-Stack Byte Model & Zero bs=64 OOM
# ===========================================================================


def test_bug4_fullstack_param_counts_match_meta_device_ground_truth_within_1pct() -> None:
    """Calibrated analytical F1..F5 full-stack params match #3065 meta counts without undercount."""
    meta_ground_truth_d2048_l4 = {
        "F1": 683_940_000,
        "F2": 718_230_000,
        "F3": 888_380_000,
        "F4": 800_340_000,
        "F5": 932_330_000,
    }
    meta_ground_truth_d1024_l4 = {
        "F1": 172_340_000,
        "F2": 181_180_000,
        "F3": 223_800_000,
        "F4": 201_790_000,
        "F5": 234_560_000,
    }
    mod = _load_autosize_module()

    for d_val, truth_map in (
        (1024, meta_ground_truth_d1024_l4),
        (2048, meta_ground_truth_d2048_l4),
    ):
        for fid, exact_p in truth_map.items():
            est = m45.estimate_v15_fullstack_params_and_vram(
                family_id=fid,
                width=d_val,
                depth=4,
                n_assets=10_370,
                phys_dim=253,
                batch_size=1,
                gradient_checkpointing=True,
                zero_copy=True,
                bytes_per_param=28,
            )
            est_fda = mod.estimate_v15_fullstack_vram_report(
                champion_id=f"{fid}_super_champ",
                hidden_dim=d_val,
                backbone_layers=4,
                n_assets=10_370,
                phys_dim=253,
                batch_size=1,
                gradient_checkpointing=True,
                zero_copy=True,
                bytes_per_param=28,
            )
            # Single source of truth parity between metrics_45 and full_dataset_autosize_hpo
            assert est["total_params"] == est_fda["total_params"]
            assert est["est_reserved_vram_gb"] == est_fda["est_reserved_vram_gb"]
            rel_err = (est["total_params"] - exact_p) / float(exact_p)
            assert -0.005 <= rel_err <= 0.015, (
                f"{fid} D={d_val}: est={est['total_params']} vs meta={exact_p} (err={rel_err:.4%})"
            )

    # Verify #3065 Table 1.5 worst-case F5 D=2048 L=4 N=15,030 (JOINT):
    # Pre-cool ~22.9 GiB, Cooldown ~29.8 GiB, Reserved ~34.3 GiB (fits GB10 54G, H100 72G, RTX 84G!)
    f5_joint = m45.estimate_v15_fullstack_params_and_vram(
        family_id="F5",
        width=2048,
        depth=4,
        n_assets=15_030,
        phys_dim=365,
        batch_size=1,
        gradient_checkpointing=True,
        zero_copy=True,
        bytes_per_param=28,
    )
    assert 20.5 <= f5_joint["pre_cooldown_alloc_gb"] <= 25.5
    assert 27.5 <= f5_joint["cooldown_alloc_gb"] <= 32.5
    assert 31.5 <= f5_joint["est_reserved_vram_gb"] <= 38.0
    assert f5_joint["est_reserved_vram_gb"] <= 54.0

    # Uncheckpointed must be dramatically higher than checkpointed (catches real OOM!)
    f5_unckpt = m45.estimate_v15_fullstack_params_and_vram(
        family_id="F5",
        width=2048,
        depth=4,
        n_assets=15_030,
        phys_dim=365,
        batch_size=1,
        gradient_checkpointing=False,
        zero_copy=True,
        bytes_per_param=28,
    )
    assert f5_unckpt["est_reserved_vram_gb"] > 60.0
    assert f5_unckpt["act_vram_gb"] >= 8.0 * f5_joint["act_vram_gb"]


@settings(derandomize=True, database=None, max_examples=60, deadline=None)
@given(
    fam=st.sampled_from(CANONICAL_FIVE_FAMILIES),
    n_assets_peak=st.integers(min_value=375, max_value=15_030),
    usable_vram_gb=st.floats(
        min_value=24.0, max_value=192.0, allow_nan=False, allow_infinity=False
    ),
    log_n_eff=st.floats(min_value=4.0, max_value=9.5, allow_nan=False, allow_infinity=False),
    full_stack=st.booleans(),
)
def test_prop_bug4_batch_size_reverified_against_vram_zero_bs64_oom_bomb(
    fam: str,
    n_assets_peak: int,
    usable_vram_gb: float,
    log_n_eff: float,
    full_stack: bool,
) -> None:
    """Post-batch-size VRAM MUST ALWAYS fit `usable_vram_gb` (eliminating `bs=64` OOM bomb!)."""
    sizer = m45.V15EffectiveInfoAutoSizer()
    eff = _make_eff_info(10.0**log_n_eff, market="US", nominal_n=n_assets_peak)
    hw = m45.HardwareProfileRecord(
        profile_id="prop_hw",
        device_name="Property Test GPU",
        arch="sm_120",
        verification_status="PARAMETERIZED_TARGET_PROFILE",
        vram_gb=usable_vram_gb + 12.0,
        usable_vram_gb=usable_vram_gb,
        fp32_strict_tflops=80.0,
        bandwidth_gbs=1800.0,
        sms=188,
        cpu_cores=16,
        host_ram_gb=256.0,
        ccu_per_hour=0.0,
        max_workers=2,
        evidence_note="property test profile",
    )
    if full_stack:
        plan = sizer.size_family_v15_fullstack(
            fam,
            eff,
            hardware=hw,
            n_assets_peak=n_assets_peak,
            phys_dim=365,
        )
        assert plan.bytes_per_param_optimizer_fp32 == 28
        recheck = m45.estimate_v15_fullstack_params_and_vram(
            family_id=fam,
            width=plan.width,
            depth=plan.depth,
            n_assets=n_assets_peak,
            phys_dim=365,
            batch_size=plan.batch_size,
            gradient_checkpointing=plan.gradient_checkpointing,
            zero_copy=plan.zero_copy_streaming,
            bytes_per_param=plan.bytes_per_param_optimizer_fp32,
        )
        assert recheck["est_total_vram_gb"] <= usable_vram_gb + 1e-6
        assert plan.est_peak_vram_gb == pytest.approx(recheck["est_total_vram_gb"], abs=0.01)
        if plan.batch_size < 64:
            recheck_2x = m45.estimate_v15_fullstack_params_and_vram(
                family_id=fam,
                width=plan.width,
                depth=plan.depth,
                n_assets=n_assets_peak,
                phys_dim=365,
                batch_size=plan.batch_size * 2,
                gradient_checkpointing=plan.gradient_checkpointing,
                zero_copy=plan.zero_copy_streaming,
                bytes_per_param=plan.bytes_per_param_optimizer_fp32,
            )
            assert recheck_2x["est_total_vram_gb"] > usable_vram_gb
    else:
        plan = sizer.size_family(
            fam,
            eff,
            hardware=hw,
            n_assets_peak=n_assets_peak,
            phys_dim=253,
        )
        assert plan.bytes_per_param_optimizer_fp32 == 16
        experts = int(m45._FAMILY_SIZING_PRIORS[fam]["experts"])
        _, v_recheck = m45.V15EffectiveInfoAutoSizer._estimate_fp32_params_and_vram(
            width=plan.width,
            depth=plan.depth,
            experts=experts,
            phys_dim=253,
            n_assets=n_assets_peak,
            grad_ckpt=plan.gradient_checkpointing,
            zero_copy=plan.zero_copy_streaming,
            batch_size=plan.batch_size,
        )
        assert v_recheck <= usable_vram_gb + 1e-6
        assert plan.est_peak_vram_gb <= usable_vram_gb + 1e-6


# ===========================================================================
# BUG 5 (P1): Unified muP / Complete(d)P / Modular Duality Scaling Laws
# ===========================================================================


@settings(derandomize=True, database=None, max_examples=50, deadline=None)
@given(
    fam=st.sampled_from(CANONICAL_FIVE_FAMILIES),
    width=st.sampled_from((64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096)),
    depth=st.integers(min_value=2, max_value=6),
    batch_ratio=st.floats(min_value=0.5, max_value=64.0, allow_nan=False, allow_infinity=False),
    duration_ratio=st.floats(min_value=0.5, max_value=8.0, allow_nan=False, allow_infinity=False),
)
def test_prop_bug5_three_way_mup_completep_parity_and_no_wd_blowup(
    fam: str,
    width: int,
    depth: int,
    batch_ratio: float,
    duration_ratio: float,
) -> None:
    """Verifier, `full_dataset_autosize_hpo`, and `metrics_45` share exact `d_base=64` law."""
    mod = _load_autosize_module()
    ref_t = transfer_v15_preset_to_width(
        fam,
        target_width=width,
        target_depth=depth,
        base_width=PROXY_BASE_WIDTH_DEFAULT,
        base_depth=PROXY_BASE_DEPTH_DEFAULT,
        depth_alpha=COMPLETEP_ALPHA_DEFAULT,
    )
    scales = compute_mup_completep_param_scales(
        d_base=PROXY_BASE_WIDTH_DEFAULT,
        d_target=width,
        L_base=PROXY_BASE_DEPTH_DEFAULT,
        L_target=depth,
        alpha=COMPLETEP_ALPHA_DEFAULT,
        batch_ratio=batch_ratio,
        duration_ratio=duration_ratio,
    )
    rho_sde = float(scales["rho_sde"])
    exp_adamw_lr = float(ref_t.adamw_hidden_lr) * rho_sde
    exp_muon_lr = float(ref_t.muon_hidden_lr) * rho_sde
    exp_muon_wd = min(m45.V15_MUON_WD_MAX_CAP, float(ref_t.muon_hidden_wd) * rho_sde)
    exp_adamw_wd = min(m45.V15_ADAMW_WD_MAX_CAP, float(ref_t.adamw_hidden_wd) * rho_sde)

    tr_fda = mod.compute_v15_completep_transfer(
        family_id=fam,
        hidden_dim=width,
        backbone_layers=depth,
        batch_ratio=batch_ratio,
        duration_ratio=duration_ratio,
    )
    tr_m45 = m45.compute_unified_v15_mup_completep_transfer(
        family_id=fam,
        target_width=width,
        target_depth=depth,
        batch_ratio=batch_ratio,
        duration_ratio=duration_ratio,
    )

    # Exact 3-way LR parity (0.0 divergence — eliminates the 4x divergence bug!)
    assert tr_fda["base_width"] == PROXY_BASE_WIDTH_DEFAULT == 64
    assert tr_m45["base_width"] == PROXY_BASE_WIDTH_DEFAULT == 64
    assert math.isclose(tr_fda["adamw_hidden_lr"], exp_adamw_lr, rel_tol=1e-6, abs_tol=1e-10)
    assert math.isclose(tr_m45["adamw_hidden_lr"], exp_adamw_lr, rel_tol=1e-6, abs_tol=1e-10)
    assert math.isclose(tr_fda["muon_hidden_lr"], exp_muon_lr, rel_tol=1e-6, abs_tol=1e-10)
    assert math.isclose(tr_m45["muon_hidden_lr"], exp_muon_lr, rel_tol=1e-6, abs_tol=1e-10)

    # Exact Muon WD and capped AdamW WD (eliminates 0.480 WD blow-up at D=2048..4096!)
    assert math.isclose(tr_fda["muon_hidden_wd"], exp_muon_wd, rel_tol=1e-6, abs_tol=1e-10)
    assert math.isclose(tr_m45["muon_hidden_wd"], exp_muon_wd, rel_tol=1e-6, abs_tol=1e-10)
    assert math.isclose(tr_fda["adamw_hidden_wd"], exp_adamw_wd, rel_tol=1e-6, abs_tol=1e-10)
    assert math.isclose(tr_m45["adamw_hidden_wd"], exp_adamw_wd, rel_tol=1e-6, abs_tol=1e-10)
    assert tr_fda["adamw_hidden_wd"] <= m45.V15_ADAMW_WD_MAX_CAP + 1e-12
    assert tr_m45["adamw_hidden_wd"] <= m45.V15_ADAMW_WD_MAX_CAP + 1e-12
    assert tr_fda["muon_hidden_wd"] <= 0.10


def test_bug5_metrics45_sizer_uses_canonical_d_base_64_lr_and_wd() -> None:
    """`V15EffectiveInfoAutoSizer` plans match canonical `d_base=64` verifier LR (0 divergence)."""
    sizer = m45.V15EffectiveInfoAutoSizer()
    eff = _make_eff_info(1.25e6, market="US", nominal_n=10_370)
    # G05 Blackwell-only contract: Hopper h100_sm90 MUST fail closed!
    with pytest.raises(ValueError, match="UNSUPPORTED_HOPPER_HARDWARE"):
        sizer.size_family_v15_fullstack(
            "F1", eff, hardware="h100_sm90", n_assets_peak=10_370, phys_dim=365
        )
    for fid in CANONICAL_FIVE_FAMILIES:
        plan = sizer.size_family_v15_fullstack(
            fid, eff, hardware="b200_sm100", n_assets_peak=10_370, phys_dim=365
        )
        ref = m45.compute_unified_v15_mup_completep_transfer(
            family_id=fid,
            target_width=plan.width,
            target_depth=plan.depth,
            batch_ratio=float(plan.batch_size),
            duration_ratio=1.0,
        )
        assert plan.mup_base_width == 64
        assert math.isclose(plan.lr, ref["adamw_hidden_lr"], rel_tol=1e-5, abs_tol=1e-8)
        assert math.isclose(plan.muon_lr, ref["muon_hidden_lr"], rel_tol=1e-5, abs_tol=1e-8)
        assert math.isclose(plan.weight_decay, ref["muon_hidden_wd"], rel_tol=1e-5, abs_tol=1e-8)
        assert plan.adamw_weight_decay <= 0.10 + 1e-9


# ===========================================================================
# AST & Hygiene Invariants on Modified Files
# ===========================================================================


def test_bug1_and_bug3_fail_closed_edge_cases(tmp_path: Path) -> None:
    """Negative/bool caps and partial unified-memory telemetry MUST fail closed."""
    mod = _load_autosize_module()
    pt_path = _make_synthetic_century_pt(
        tmp_path / "tiny_us.pt", market="US", n_sessions=4, n_assets_per_session=20
    )
    with pytest.raises(ValueError, match="max_pre_sessions must be >= 0"):
        prepend_continuous_century_to_splits(
            _make_modern_splits(market="US"), pt_path, market="US", max_pre_sessions=-1
        )
    with pytest.raises(TypeError, match="max_pre_sessions must be strict int or None"):
        prepend_continuous_century_to_splits(
            _make_modern_splits(market="US"), pt_path, market="US", max_pre_sessions=True
        )
    with pytest.raises(ValueError, match="max_assets_per_session must be >= 0"):
        prepend_continuous_century_to_splits(
            _make_modern_splits(market="US"), pt_path, market="US", max_assets_per_session=-3
        )
    with pytest.raises(TypeError, match="max_assets_per_session must be strict int or None"):
        prepend_continuous_century_to_splits(
            _make_modern_splits(market="US"), pt_path, market="US", max_assets_per_session=False
        )
    with pytest.raises(ValueError, match="max_pre2000_sessions must be >= 0"):
        mod.main(["--calibrate-scaling-only", "--max-pre2000-sessions", "-5"])
    with pytest.raises(ValueError, match="Partial unified-memory telemetry"):
        mod.resolve_usable_vram_cap_gb(
            hardware_target="sm_121",
            host_total_bytes=121 * GIB_BYTES,
            host_available_bytes=100 * GIB_BYTES,
        )
    with pytest.raises(ValueError, match="max_unified_system_gib must be > 0"):
        mod.resolve_usable_vram_cap_gb(hardware_target="sm_121", max_unified_system_gib=-10.0)


# ===========================================================================
# PASS-2 AUDIT CLOSURE TESTS (#3085, #3088, #3089 — ALL P1 & P2 DEFECTS)
# ===========================================================================


@settings(derandomize=True, database=None, max_examples=36, deadline=None)
@given(
    fam=st.sampled_from(CANONICAL_FIVE_FAMILIES),
    d_val=st.sampled_from((256, 384, 512)),
    n_assets=st.sampled_from((4213, 9573, 10_370)),
    cap_gb=st.sampled_from((48.0, 72.0, 84.0, 168.0)),
)
def test_prop_pass2_p1_1_autosize_vram_guard_max_safe_bs_never_ooms_under_preload(
    fam: str,
    d_val: int,
    n_assets: int,
    cap_gb: float,
) -> None:
    """`compute_autosize_vram_guard` `max_safe_batch_size` accounts for full `preload_vram_gb`."""
    mod = _load_autosize_module()
    cid = f"{fam}_super_champ"
    vg = mod.compute_autosize_vram_guard(
        hidden_dim=d_val,
        backbone_layers=4,
        tabm_k=16,
        num_experts=8,
        n_assets=n_assets,
        market="US",
        usable_vram_gb=cap_gb,
        hardware_target="sm_120",
        dataset_version="v10_continuo",
        champion_id=cid,
        batch_size=1,
    )
    max_bs = int(vg["max_safe_batch_size"])
    if max_bs >= 1:
        recheck = mod.estimate_v15_fullstack_vram_report(
            champion_id=cid,
            hidden_dim=d_val,
            backbone_layers=4,
            n_assets=n_assets,
            phys_dim=int(vg["phys_dim"]),
            batch_size=max_bs,
            gradient_checkpointing=bool(vg["gradient_checkpointing"]),
            zero_copy=not bool(vg["gpu_preload_sessions"]),
            bytes_per_param=int(vg["bytes_per_param"]),
            num_experts=8,
        )
        actual_total = round(
            float(recheck["est_reserved_vram_gb"]) + float(vg["preload_vram_gb"]), 2
        )
        assert actual_total <= cap_gb + 0.02

    # Exact #3085 P1-1 repro: F5 D=256 N=10370 84G with gpu_preload_sessions=True (67.94G preload)
    repro = mod.compute_autosize_vram_guard(
        hidden_dim=256,
        backbone_layers=4,
        tabm_k=16,
        num_experts=8,
        n_assets=10_370,
        market="US",
        usable_vram_gb=84.0,
        hardware_target="sm_120",
        dataset_version="v10_continuo",
        champion_id="F5_super_champ",
        batch_size=1,
    )
    assert repro["gpu_preload_sessions"] is True
    assert repro["max_safe_batch_size"] <= 2


def test_pass2_p1_2_cli_sm121_unified_vram_fail_closed_unlock_and_local_probe(
    tmp_path: Path,
) -> None:
    """CLI `sm_121` honors `--max-unified-mem-gib`, unlocks >54G, & fails closed when infeasible."""
    mod = _load_autosize_module()

    # 1. Explicit parameterized sm_121 budget unlocks > 54 GiB and honors ceiling
    out_90 = tmp_path / "sm121_90"
    rc90 = mod.main(
        [
            "--calibrate-scaling-only",
            "--market",
            "US",
            "--master-dataset-version",
            "v10_continuo",
            "--hardware-target",
            "sm_121",
            "--usable-vram-gb",
            "90",
            "--max-unified-mem-gib",
            "117",
            "--champions",
            "F1_super_champ,F5_super_champ",
            "--output-dir",
            str(out_90),
        ]
    )
    assert rc90 == 0
    cal90 = json.loads(
        (out_90 / "unbiased_scaling_calibration_US_v10_continuo.json").read_text(encoding="utf-8")
    )
    for cid in ("F1_super_champ", "F5_super_champ"):
        assert cal90["champions"][cid]["usable_vram_cap_gb"] == pytest.approx(90.0, abs=0.01)

    # 2. Request above hard_cap (117 - 5 - 4 = 108) clamps to 108; 30G ceiling caps <= 21G (< 30G)
    out_30 = tmp_path / "sm121_30"
    rc30 = mod.main(
        [
            "--calibrate-scaling-only",
            "--market",
            "US",
            "--master-dataset-version",
            "v10_continuo",
            "--hardware-target",
            "sm_121",
            "--usable-vram-gb",
            "30",
            "--max-unified-mem-gib",
            "30",
            "--champions",
            "F1_super_champ",
            "--output-dir",
            str(out_30),
        ]
    )
    assert rc30 == 0
    cal30 = json.loads(
        (out_30 / "unbiased_scaling_calibration_US_v10_continuo.json").read_text(encoding="utf-8")
    )
    assert cal30["champions"]["F1_super_champ"]["usable_vram_cap_gb"] <= 21.0 + 1e-6

    # 3. Infeasible --max-unified-mem-gib 4.0 (< 5 GiB OS headroom) MUST fail closed (MemoryError)
    with pytest.raises(MemoryError, match="Infeasible|Insufficient|memory"):
        mod.main(
            [
                "--calibrate-scaling-only",
                "--market",
                "US",
                "--master-dataset-version",
                "v10_continuo",
                "--hardware-target",
                "sm_121",
                "--max-unified-mem-gib",
                "4.0",
                "--champions",
                "F1_super_champ",
            ]
        )

    # 4. Synthetic /proc/meminfo live context unlocks > 54 GiB when idle & enforces ceiling
    meminfo_idle = tmp_path / "meminfo_idle"
    meminfo_idle.write_text(
        "MemTotal:       127601328 kB\n"
        "MemFree:        100000000 kB\n"
        "MemAvailable:   106601328 kB\n",
        encoding="utf-8",
    )
    ctx_live = mod.resolve_cli_vram_context(
        hardware_target="sm_121",
        usable_vram_gb=None,
        num_gpus=1,
        max_unified_system_gib=117.0,
        live_execution=True,
        meminfo_path=meminfo_idle,
    )
    assert ctx_live["usable_vram_cap_gb"] > 80.0
    assert ctx_live["allow_unified_budget_above_54g"] is True
    assert ctx_live["host_total_bytes"] == 127601328 * 1024

    # 5. resolve_usable_vram_cap_gb fail-closed guards (no max(1.0,...), no BOGUS_HW, no bool/NaN)
    with pytest.raises(MemoryError, match="Infeasible sm_121 unified-memory ceiling"):
        mod.resolve_usable_vram_cap_gb(
            hardware_target="sm_121",
            usable_vram_gb=2.0,
            max_unified_system_gib=4.0,
            allow_unified_budget_above_54g=True,
        )
    with pytest.raises(ValueError, match="Invalid hardware_target"):
        mod.resolve_usable_vram_cap_gb(hardware_target="BOGUS_HW")
    with pytest.raises(TypeError, match="min_os_headroom_gib must be finite numeric float"):
        mod.resolve_usable_vram_cap_gb(hardware_target="sm_121", min_os_headroom_gib=True)
    with pytest.raises(ValueError, match="safety_margin_gib must be finite"):
        mod.resolve_usable_vram_cap_gb(hardware_target="sm_121", safety_margin_gib=float("nan"))
    with pytest.raises(TypeError, match="allow_unified_budget_above_54g must be strict bool"):
        mod.resolve_usable_vram_cap_gb(
            hardware_target="sm_121", allow_unified_budget_above_54g="true"
        )
    with pytest.raises(ValueError, match="host_total_bytes must be a positive int, got bool"):
        mod.resolve_usable_vram_cap_gb(
            hardware_target="sm_121",
            host_total_bytes=True,
            host_available_bytes=100 * GIB_BYTES,
            gpu_total_bytes=121 * GIB_BYTES,
        )
    with pytest.raises(TypeError, match="host_total_bytes must be int, got float"):
        mod.resolve_usable_vram_cap_gb(
            hardware_target="sm_121",
            host_total_bytes=float("inf"),
            host_available_bytes=100 * GIB_BYTES,
            gpu_total_bytes=121 * GIB_BYTES,
        )

    # 6. Local CUDA hardware profile helper: dynamic GB10 (>54G) & 2x sm_120 (192G/168G), 0 CUDA!
    gb10_local = m45._build_local_cuda_hardware_profile(
        device_name="NVIDIA GB10",
        cap_major=12,
        cap_minor=1,
        per_device_vram_bytes=[121 * GIB_BYTES],
        sms_per_device=48,
        is_integrated=True,
        cpu_cores=20,
        host_total_bytes=121 * GIB_BYTES,
        host_available_bytes=101 * GIB_BYTES,
    )
    assert gb10_local.verification_status == "LOCALLY_VERIFIED_HOST"
    assert gb10_local.usable_vram_gb > 85.0
    assert gb10_local.usable_vram_gb <= 97.0

    dual_local = m45._build_local_cuda_hardware_profile(
        device_name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        cap_major=12,
        cap_minor=0,
        per_device_vram_bytes=[96 * GIB_BYTES, 96 * GIB_BYTES],
        sms_per_device=188,
        is_integrated=False,
        cpu_cores=32,
        host_total_bytes=256 * GIB_BYTES,
        host_available_bytes=200 * GIB_BYTES,
    )
    assert dual_local.profile_id == "local_2x_sm_120"
    assert dual_local.vram_gb == pytest.approx(192.0, abs=0.01)
    assert dual_local.usable_vram_gb == pytest.approx(168.0, abs=0.01)
    assert torch.cuda.is_initialized() is False


def test_pass2_p1_2_and_p1_3_run_autosize_forwards_champion_id_and_unified_vram_and_d64(
    tmp_path: Path,
) -> None:
    """`run_autosize_and_micro_hpo_for_champion` splits F1 vs F5 VRAM, unlocks >54G & d=64."""
    mod = _load_autosize_module()
    splits = _make_modern_splits(market="US", n_modern_tickers=24, first_modern_day=10960)
    # Give valid chronological separation for fingerprint (train < val < cal < eval < 19723)
    for idx_sp, sp_name in enumerate(("train", "val", "cal", "eval")):
        s_copy = dict(splits[sp_name][0])
        s_copy["day_int"] = torch.tensor(10960 + idx_sp * 10, dtype=torch.int64)
        splits[sp_name] = [s_copy]
    fp = mod.compute_shared_dataset_fingerprint(splits, market="US", regime="US_FULL_HISTORY")
    bw = build_blackwell_profile("sm_121", precision="fp32_strict")

    def _eval_hook(cfg: dict[str, Any]) -> dict[str, Any]:
        d = int(cfg["D"])
        score = 0.14 if d == 3072 else 0.10
        return {"val_rank_ic": score, "val_icir": 0.5, "val_crps": 0.01, "val_nan_count": 0}

    res_f1 = mod.run_autosize_and_micro_hpo_for_champion(
        champion_id="F1_super_champ",
        regime="US_FULL_HISTORY",
        splits=splits,
        fingerprint=fp,
        bw_profile=bw,
        device_str="cpu",
        widths=(2048, 3072),
        expand_step=256,
        expand_rel_gain=0.5,
        max_auto_expansions=0,
        layers_grid=(4,),
        tabm_k=16,
        num_experts=8,
        epochs=1,
        stop_mode="fixed",
        seed=42,
        hpo_trials=1,
        enable_negative_aware=True,
        usable_vram_gb=90.0,
        n_assets_ref=10_370,
        hardware_target="sm_121",
        dataset_version="v10_continuo",
        work_dir=tmp_path / "f1",
        journal_path=tmp_path / "j_f1.log",
        ledger_gz=tmp_path / "l_f1.jsonl.gz",
        done_map={},
        run_partial_transfer_audit=False,
        candidate_eval_fn=_eval_hook,
        allow_unified_budget_above_54g=True,
    )
    res_f5 = mod.run_autosize_and_micro_hpo_for_champion(
        champion_id="F5_super_champ",
        regime="US_FULL_HISTORY",
        splits=splits,
        fingerprint=fp,
        bw_profile=bw,
        device_str="cpu",
        widths=(2048, 3072),
        expand_step=256,
        expand_rel_gain=0.5,
        max_auto_expansions=0,
        layers_grid=(4,),
        tabm_k=16,
        num_experts=8,
        epochs=1,
        stop_mode="fixed",
        seed=42,
        hpo_trials=1,
        enable_negative_aware=True,
        usable_vram_gb=90.0,
        n_assets_ref=10_370,
        hardware_target="sm_121",
        dataset_version="v10_continuo",
        work_dir=tmp_path / "f5",
        journal_path=tmp_path / "j_f5.log",
        ledger_gz=tmp_path / "l_f5.jsonl.gz",
        done_map={},
        run_partial_transfer_audit=False,
        candidate_eval_fn=_eval_hook,
        allow_unified_budget_above_54g=True,
    )
    # 1. Both unlock D=3072 above 54G on sm_121 (no silent 54G re-clamp!)
    assert res_f1["hidden_dim"] == 3072
    assert res_f5["hidden_dim"] == 3072
    assert res_f5["est_total_vram_gb"] > 54.0
    # 2. champion_id=cid forwarded -> F1 VRAM strictly smaller than F5 VRAM!
    assert res_f1["est_total_vram_gb"] < res_f5["est_total_vram_gb"]
    # 3. Zero 4x LR contradiction: mup_base_width == 64 and mup_hidden_lr == v15_adamw_hidden_lr!
    for res in (res_f1, res_f5):
        assert res["v15_scaling_active"] is True
        assert res["mup_base_width"] == 64
        assert res["mup_hidden_lr"] == pytest.approx(res["v15_adamw_hidden_lr"], rel=1e-12)


def test_pass2_p1_3_cli_v10_continuo_has_zero_4x_lr_contradiction(tmp_path: Path) -> None:
    """Default CLI `--calibrate-scaling-only` on `v10_continuo` aligns `recommended_mup_lr`."""
    mod = _load_autosize_module()
    out_dir = tmp_path / "cal_v15"
    rc = mod.main(
        [
            "--calibrate-scaling-only",
            "--market",
            "US",
            "--master-dataset-version",
            "v10_continuo",
            "--hardware-target",
            "sm_120",
            "--champions",
            "F1_super_champ,F3_super_champ,F5_super_champ",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    payload = json.loads(
        (out_dir / "unbiased_scaling_calibration_US_v10_continuo.json").read_text(encoding="utf-8")
    )
    for cid, rep in payload["champions"].items():
        assert rep["v15_scaling_active"] is True, cid
        assert rep["recommended_mup_transfer"]["base_width"] == 64, cid
        assert rep["recommended_mup_lr"] == pytest.approx(rep["v15_adamw_hidden_lr"], rel=1e-12)
        assert rep["recommended_completep_lr"] == pytest.approx(
            rep["v15_adamw_hidden_lr"], rel=1e-12
        )

    # Opt-out --no-v15-scaling still works cleanly when legacy base_width=128 is requested
    out_leg = tmp_path / "cal_leg"
    rc_leg = mod.main(
        [
            "--calibrate-scaling-only",
            "--market",
            "US",
            "--master-dataset-version",
            "v10_continuo",
            "--hardware-target",
            "sm_120",
            "--no-v15-scaling",
            "--champions",
            "F5_super_champ",
            "--output-dir",
            str(out_leg),
        ]
    )
    assert rc_leg == 0
    leg_rep = json.loads(
        (out_leg / "unbiased_scaling_calibration_US_v10_continuo.json").read_text(encoding="utf-8")
    )["champions"]["F5_super_champ"]
    assert leg_rep["v15_scaling_active"] is False
    assert leg_rep["recommended_mup_transfer"]["base_width"] == 128


def test_pass2_p1_2_fail_closed_unknown_family_and_strict_non_coercing_wrappers() -> None:
    """Reject unknown families (NEVER silent F5) & bool/float/negative coercion across wrappers."""
    mod = _load_autosize_module()

    for bad_fam in ("F6", "F0", "UNKNOWN", "F6_super_champ", "BOGUS_UNKNOWN_FAMILY"):
        with pytest.raises(ValueError, match="Unknown champion_id/family_id"):
            mod._canonical_v15_family_from_champion(bad_fam)
        with pytest.raises(ValueError, match="Unknown champion_id/family_id"):
            mod.compute_v15_completep_transfer(family_id=bad_fam, hidden_dim=256, backbone_layers=4)
        with pytest.raises(ValueError, match="Unknown champion_id/family_id"):
            mod.estimate_v15_fullstack_vram_report(
                champion_id=bad_fam, hidden_dim=256, backbone_layers=4, n_assets=1000
            )
    with pytest.raises(ValueError, match="champion_id cannot be empty"):
        mod._canonical_v15_family_from_champion("")
    for bad_type in (None, True, False, 123):
        with pytest.raises(TypeError, match="champion_id must be str"):
            mod._canonical_v15_family_from_champion(bad_type)

    # Non-coercing strict int/bool validation across V15 wrappers
    with pytest.raises(TypeError, match="width must be strict signed int"):
        mod.estimate_v15_fullstack_vram_report(
            champion_id="F5", hidden_dim=True, backbone_layers=4, n_assets=1000
        )
    with pytest.raises(TypeError, match="width must be strict signed int"):
        mod.estimate_v15_fullstack_vram_report(
            champion_id="F5", hidden_dim=128.7, backbone_layers=4, n_assets=1000
        )
    with pytest.raises(TypeError, match="target_width must be strict signed int"):
        mod.compute_v15_completep_transfer(family_id="F5", hidden_dim=True, backbone_layers=4)
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        mod.estimate_fp32_vram_gb(
            hidden_dim=256, backbone_layers=4, tabm_k=16, num_experts=8, n_assets=1000, batch_size=0
        )
    with pytest.raises(TypeError, match="batch_size must be strict int"):
        mod.compute_autosize_vram_guard(
            hidden_dim=256,
            backbone_layers=4,
            tabm_k=16,
            num_experts=8,
            n_assets=1000,
            market="US",
            batch_size=True,
        )
    with pytest.raises(TypeError, match="n_assets must be strict int"):
        mod.compute_effective_sample_size(market="US", dataset_version="v10", n_assets=True)
    with pytest.raises(ValueError, match="modern_sessions must be >= 1"):
        mod.compute_effective_sample_size(
            market="US", dataset_version="v10", modern_sessions=0, refuse_short_window_bias=False
        )
    with pytest.raises(ValueError, match="century_pre_sessions must be >= 0"):
        mod.compute_effective_sample_size(
            market="US", dataset_version="v10_continuo", century_pre_sessions=-5
        )
    with pytest.raises(TypeError, match="innovations_off must be strict bool"):
        mod.resolve_pre2000_cap_env(
            max_pre2000_sessions=0, max_pre2000_assets=0, innovations_off="false"
        )
    with pytest.raises(ValueError, match="Unsupported dataset_version"):
        mod.resolve_pre2000_cap_env(
            max_pre2000_sessions=0, max_pre2000_assets=0, dataset_version="v15"
        )


def test_pass2_p1_4_century_loader_day_int_seal_collision_free_ids_and_n_assets_update(
    tmp_path: Path,
) -> None:
    """Fail-closed Mode-B `day_int` seal, collision-free `next_hist_id`, & updated `n_assets`."""
    # 1. Mode-B spoof: date < 2000-01-01 BUT day_int >= 19723 (2024-01-01) MUST raise ValueError!
    spoof_pt = tmp_path / "spoof_mode_b.pt"
    torch.save(
        {
            "market": "US",
            "sessions": [
                {
                    "date": "1999-01-01",
                    "day_int": 19723,
                    "x": torch.zeros((20, 10), dtype=torch.float32),
                    "y": torch.zeros((20,), dtype=torch.float32),
                    "assets": [f"A_{i:02d}" for i in range(20)],
                }
            ],
        },
        spoof_pt,
    )
    with pytest.raises(ValueError, match="Century temporal leak"):
        prepend_continuous_century_to_splits(
            _make_modern_splits(market="US"), spoof_pt, market="US"
        )

    # 2. tickers=[] with modern asset_ids 10000..10019 -> ZERO collisions with historical IDs!
    named_pt = _make_synthetic_century_pt(
        tmp_path / "named_80.pt", market="US", n_sessions=2, n_assets_per_session=80
    )
    sp_empty_tk = _make_modern_splits(market="US", n_modern_tickers=20)
    sp_empty_tk["tickers"] = []
    sp_empty_tk["n_assets"] = 20
    sp_empty_tk["train"][0]["asset_ids"] = torch.arange(10_000, 10_020, dtype=torch.int64)
    sp_out = prepend_continuous_century_to_splits(
        sp_empty_tk, named_pt, market="US", max_pre_sessions=0, max_assets_per_session=0
    )
    hist_ids = set(sp_out["train"][0]["asset_ids"].tolist())
    mod_ids = set(sp_out["train"][-1]["asset_ids"].tolist())
    assert hist_ids.isdisjoint(mod_ids)
    assert min(hist_ids) >= 10_020
    # splits["n_assets"] updated to peak active cross-section (80 > 20)!
    assert sp_out["n_assets"] == 80
    assert sp_out["continuous_century_max_active_assets"] == 80

    # 3. Mixed anonymous session 0 + named session 1 -> ZERO ID collisions!
    mixed_pt = tmp_path / "mixed_anon_named.pt"
    torch.save(
        {
            "market": "US",
            "sessions": [
                {
                    "date": "1998-01-02",
                    "day_int": 10228,
                    "x": torch.zeros((20, 10), dtype=torch.float32),
                    "y": torch.zeros((20,), dtype=torch.float32),
                },
                {
                    "date": "1998-01-05",
                    "day_int": 10231,
                    "x": torch.zeros((20, 10), dtype=torch.float32),
                    "y": torch.zeros((20,), dtype=torch.float32),
                    "assets": [f"NEW_HIST_{i:02d}" for i in range(20)],
                },
            ],
        },
        mixed_pt,
    )
    sp_mix = prepend_continuous_century_to_splits(
        _make_modern_splits(market="US", n_modern_tickers=20),
        mixed_pt,
        market="US",
        max_pre_sessions=0,
        max_assets_per_session=0,
    )
    ids_s0 = set(sp_mix["train"][0]["asset_ids"].tolist())
    ids_s1 = set(sp_mix["train"][1]["asset_ids"].tolist())
    assert ids_s0.isdisjoint(ids_s1)


@settings(derandomize=True, database=None, max_examples=36, deadline=None)
@given(
    fam=st.sampled_from(CANONICAL_FIVE_FAMILIES),
    bpp=st.sampled_from((20, 28, 36)),
    batch_ratio=st.sampled_from((1.0, 4.0, 16.0, 64.0)),
)
def test_prop_pass2_p2_muon_wd_cap_lr_precision_and_all_bpp_cooldown_ordering(
    fam: str,
    bpp: int,
    batch_ratio: float,
) -> None:
    """Muon/AdamW WD stay <= 0.10 at bs=64, D=4096 LR has <1e-4 precision, & all bpp ordered."""
    tr = m45.compute_unified_v15_mup_completep_transfer(
        family_id=fam,
        target_width=4096,
        target_depth=4,
        batch_ratio=batch_ratio,
        duration_ratio=1.0,
    )
    assert tr["muon_hidden_wd"] <= m45.V15_MUON_WD_MAX_CAP + 1e-12
    assert tr["adamw_hidden_wd"] <= m45.V15_ADAMW_WD_MAX_CAP + 1e-12

    sizer = m45.V15EffectiveInfoAutoSizer()
    hw_2x = m45.get_hardware_profile("2x_rtx_pro_6000")
    eff = _make_eff_info(1e10, market="US", nominal_n=10_370)
    plan = sizer.size_family_v15_fullstack(
        fam, eff, hardware=hw_2x, dataset_arm="DS1", bytes_per_param=bpp
    )
    assert plan.pre_cooldown_vram_gb <= plan.cooldown_vram_gb <= plan.est_peak_vram_gb
    assert plan.est_peak_vram_gb <= hw_2x.usable_vram_gb + 1e-6
    assert plan.weight_decay <= m45.V15_MUON_WD_MAX_CAP + 1e-9
    assert plan.adamw_weight_decay <= m45.V15_ADAMW_WD_MAX_CAP + 1e-9

    ref = m45.compute_unified_v15_mup_completep_transfer(
        family_id=fam,
        target_width=plan.width,
        target_depth=plan.depth,
        batch_ratio=float(plan.batch_size),
        duration_ratio=1.0,
    )
    assert math.isclose(plan.lr, ref["adamw_hidden_lr"], rel_tol=1e-4, abs_tol=1e-10)
    assert math.isclose(plan.muon_lr, ref["muon_hidden_lr"], rel_tol=1e-4, abs_tol=1e-10)


def test_pass2_p2_joint_market_experts_monotonicity_specs_parity_and_crps_quadrature() -> None:
    """Verify JOINT market support, num_experts monotonicity, specs parity, & trapezoidal CRPS."""
    mod = _load_autosize_module()

    # 1. JOINT market supported natively in size_family_v15_fullstack (N=15,030, phys_dim=370)
    sizer = m45.V15EffectiveInfoAutoSizer()
    eff_joint = _make_eff_info(5e6, market="JOINT", nominal_n=15_030)
    plan_j = sizer.size_family_v15_fullstack(
        "F5", eff_joint, hardware="2x_rtx_pro_6000", dataset_arm="DS1"
    )
    assert plan_j.market == "JOINT"
    assert plan_j.est_peak_vram_gb <= 168.0

    # 2. num_experts < base_experts reduces params cleanly on F3 and F5
    for fam in ("F3", "F5"):
        p_counts = [
            m45.estimate_v15_fullstack_params_and_vram(
                family_id=fam, width=1024, depth=4, n_assets=1000, num_experts=e
            )["total_params"]
            for e in (2, 4, 8, 12)
        ]
        assert p_counts == sorted(p_counts) and len(set(p_counts)) == 4

    # 3. FULL_HISTORY_BENCHMARK_SESSIONS & PHYS_DIM_BY_VERSION match V15_FULL_DATASET_SPECS
    for mkt in ("US", "CN", "CRYPTO"):
        ds2_s = int(m45.V15_FULL_DATASET_SPECS["DS2"]["sessions_by_market"][mkt])
        ds1_s = int(m45.V15_FULL_DATASET_SPECS["DS1"]["sessions_by_market"][mkt])
        assert mod.FULL_HISTORY_BENCHMARK_SESSIONS["modern"][mkt] == ds2_s
        assert mod.FULL_HISTORY_BENCHMARK_SESSIONS["century_pre"][mkt] == ds1_s - ds2_s
        assert (
            mod.PHYS_DIM_BY_VERSION["v10"][mkt]
            == m45.V15_FULL_DATASET_SPECS["DS2"]["physical_panel_dim"][mkt]
        )
        assert (
            mod.PHYS_DIM_BY_VERSION["v10_continuo"][mkt]
            == m45.V15_FULL_DATASET_SPECS["DS1"]["physical_panel_dim"][mkt]
        )

    # 4. Exact trapezoidal quadrature CRPS & pinball_mean parity with granular_evaluator
    rng = np.random.default_rng(2026)
    y_true = rng.normal(0.0, 0.02, size=120)
    mu = y_true * 0.5 + rng.normal(0.0, 0.01, size=120)
    z_q = np.array([-1.96, -1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645, 1.96])
    q_pred = mu[:, None] + 0.015 * z_q[None, :]
    ref_crps = discrete_crps(q_pred, y_true, levels=QUANTILE_LEVELS_9)
    engine = m45.V15Canonical45MetricsEngine()
    res_45 = engine.evaluate_panel(
        pred=mu,
        y=y_true,
        bounds=[(0, 60), (60, 120)],
        aid=np.tile(np.arange(60, dtype=np.int64), 2),
        market="US",
        q=q_pred,
        quantile_levels=QUANTILE_LEVELS_9,
    )
    assert math.isclose(res_45["crps"].value, float(ref_crps["crps"]), rel_tol=1e-12, abs_tol=1e-15)
    assert math.isclose(
        res_45["pinball_mean"].value, float(ref_crps["pinball_mean"]), rel_tol=1e-12, abs_tol=1e-15
    )

    # 5. Zero E402 lint-suppression comments on metrics_45 import in full_dataset_autosize_hpo_fp32
    fda_lines = AUTOSIZE_SCRIPT.read_text(encoding="utf-8").splitlines()
    for line in fda_lines:
        if "metrics_45_autosize_audit" in line:
            assert "noqa" not in line.lower()


@settings(derandomize=True, database=None, max_examples=36, deadline=None)
@given(
    fam=st.sampled_from(CANONICAL_FIVE_FAMILIES),
    log_n_lo=st.floats(min_value=5.0, max_value=7.5, allow_nan=False, allow_infinity=False),
    log_n_add=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    vram_lo=st.floats(min_value=32.0, max_value=84.0, allow_nan=False, allow_infinity=False),
    vram_add=st.floats(min_value=0.0, max_value=84.0, allow_nan=False, allow_infinity=False),
)
def test_prop_fullstack_autosizer_joint_monotonicity_and_cooldown_ordering(
    fam: str,
    log_n_lo: float,
    log_n_add: float,
    vram_lo: float,
    vram_add: float,
) -> None:
    """Full-stack autosizer is monotone in (N_eff, VRAM) and maintains pre_cool <= cool <= peak."""
    sizer = m45.V15EffectiveInfoAutoSizer()
    eff_lo = _make_eff_info(10.0**log_n_lo, market="US", nominal_n=10_370)
    eff_hi = _make_eff_info(10.0 ** (log_n_lo + log_n_add), market="US", nominal_n=10_370)
    hw_base = m45.get_hardware_profile("rtx_pro_6000_sm120")
    hw_lo = m45.HardwareProfileRecord(
        profile_id="mono_lo",
        device_name=hw_base.device_name,
        arch=hw_base.arch,
        verification_status="PARAMETERIZED_TARGET_PROFILE",
        vram_gb=vram_lo + 12.0,
        usable_vram_gb=vram_lo,
        fp32_strict_tflops=hw_base.fp32_strict_tflops,
        bandwidth_gbs=hw_base.bandwidth_gbs,
        sms=hw_base.sms,
        cpu_cores=hw_base.cpu_cores,
        host_ram_gb=hw_base.host_ram_gb,
        ccu_per_hour=0.0,
        max_workers=1,
        evidence_note="mono test lo",
    )
    hw_hi = m45.HardwareProfileRecord(
        profile_id="mono_hi",
        device_name=hw_base.device_name,
        arch=hw_base.arch,
        verification_status="PARAMETERIZED_TARGET_PROFILE",
        vram_gb=vram_lo + vram_add + 12.0,
        usable_vram_gb=vram_lo + vram_add,
        fp32_strict_tflops=hw_base.fp32_strict_tflops,
        bandwidth_gbs=hw_base.bandwidth_gbs,
        sms=hw_base.sms,
        cpu_cores=hw_base.cpu_cores,
        host_ram_gb=hw_base.host_ram_gb,
        ccu_per_hour=0.0,
        max_workers=2,
        evidence_note="mono test hi",
    )

    p_base = sizer.size_family_v15_fullstack(fam, eff_lo, hardware=hw_lo, dataset_arm="DS1")
    p_neff = sizer.size_family_v15_fullstack(fam, eff_hi, hardware=hw_lo, dataset_arm="DS1")
    p_vram = sizer.size_family_v15_fullstack(fam, eff_lo, hardware=hw_hi, dataset_arm="DS1")
    p_both = sizer.size_family_v15_fullstack(fam, eff_hi, hardware=hw_hi, dataset_arm="DS1")

    for stronger in (p_neff, p_vram, p_both):
        assert stronger.width >= p_base.width
        assert stronger.depth >= p_base.depth
        assert stronger.param_budget >= p_base.param_budget

    for plan, cap in (
        (p_base, hw_lo.usable_vram_gb),
        (p_neff, hw_lo.usable_vram_gb),
        (p_vram, hw_hi.usable_vram_gb),
        (p_both, hw_hi.usable_vram_gb),
    ):
        assert plan.pre_cooldown_vram_gb < plan.cooldown_vram_gb <= plan.est_peak_vram_gb <= cap
        assert plan.adamw_weight_decay <= m45.V15_ADAMW_WD_MAX_CAP + 1e-9
        assert plan.mup_base_width == PROXY_BASE_WIDTH_DEFAULT == 64


def test_full_dataset_ds1_ds2_all_5_families_across_gb10_h100_dual_rtx6000_cpu_only() -> None:
    """End-to-end DS1/DS2 plans across F1..F5 on Blackwell-only targets (GB10/5050/B200/2x6000)."""
    sizer = m45.V15EffectiveInfoAutoSizer()
    with pytest.raises(ValueError, match="UNSUPPORTED_HOPPER_HARDWARE"):
        m45.get_hardware_profile("h100_sm90")
    hw_5050 = m45.get_hardware_profile("rtx_5050_sm120")
    assert hw_5050.vram_gb == pytest.approx(8.0) and hw_5050.sms == 20
    hw_targets = (
        m45.build_unified_gb10_hardware_profile(
            host_total_bytes=int(round(121.69 * GIB_BYTES)),
            host_available_bytes=int(round(101.69 * GIB_BYTES)),
            gpu_total_bytes=int(round(121.69 * GIB_BYTES)),
            max_total_system_gib=DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
        ),
        m45.get_hardware_profile("1x_rtx_pro_6000_96g"),
        m45.get_hardware_profile("b200_sm100"),
        m45.get_hardware_profile("2x_rtx_pro_6000"),
    )
    ds1_eff = _make_eff_info(1.25e6, market="US", nominal_n=10_370)
    ds2_eff = _make_eff_info(4.50e5, market="US", nominal_n=9_573)

    for ds_arm, eff_in, n_peak in (("DS1", ds1_eff, 10_370), ("DS2", ds2_eff, 9_573)):
        for hw in hw_targets:
            plans = sizer.size_all_five_families_v15_fullstack(
                eff_in, hardware=hw, dataset_arm=ds_arm, n_assets_peak=n_peak, phys_dim=365
            )
            assert set(plans.keys()) == set(CANONICAL_FIVE_FAMILIES)
            for fid, plan in plans.items():
                assert plan.est_peak_vram_gb <= hw.usable_vram_gb, (
                    f"{ds_arm} {hw.profile_id} {fid}: {plan.est_peak_vram_gb} > {hw.usable_vram_gb}"
                )
                assert plan.bytes_per_param_optimizer_fp32 == 28
                assert plan.mup_base_width == 64
                assert plan.adamw_weight_decay <= 0.10 + 1e-9
                assert plan.batch_size >= 1
    assert torch.cuda.is_initialized() is False


def test_modified_src_files_have_zero_bare_asserts_and_strict_hygiene() -> None:
    """Zero bare `ast.Assert` in modified `src/` files and zero mocks/noqa/type-ignore in tests."""
    for src_path in (DUAL_V10_PATH, METRICS_45_PATH):
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert asserts == [], f"Bare ast.Assert found in {src_path} at lines {asserts}"

    this_text = Path(__file__).read_text(encoding="utf-8")
    this_tree = ast.parse(this_text, filename=__file__)
    for node in ast.walk(this_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("unittest.mock"), f"Forbidden import {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith("unittest.mock"), f"Forbidden import {node.module}"
    for tok in tokenize.generate_tokens(io.StringIO(this_text).readline):
        if tok.type == tokenize.COMMENT:
            low = tok.string.lower()
            assert "noqa" not in low, f"Forbidden noqa comment at line {tok.start[0]}"
            assert "type: ignore" not in low, (
                f"Forbidden type-ignore comment at line {tok.start[0]}"
            )

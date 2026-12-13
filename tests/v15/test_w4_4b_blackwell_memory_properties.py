"""Property-based & contract regression suite for 500M / 1B / 4B Blackwell memory hardening.

Covers MEM-BUG-02..06 strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, zero CUDA initialization,
zero mocks, zero `monkeypatch`, zero `# noqa`, zero `# type: ignore`, pure IEEE FP32 `#1934`):

  1. MEM-BUG-02 (`blackwell_async_concurrency.py`):
     - Calibrated V15 full-stack quadratic+linear per-family estimators (`F1..F5`) matching
       exact `#3160`/`#3186` `meta`-device counts across `500M`, `1B`, and `4B` (`DS2` &
       `DS1_MM3`) within `< 2%`, fixing the `3.45x` legacy V14 undercount while preserving
       100% backward compatibility for legacy V14 `exact_family_param_count`.
     - Explicit V15 `ScheduleFreeMuonOptimizer` memory accounting modes (`20 B/p` pre-cooldown
       & discrete `bema_cpu_offload=True`, `28 B/p` active on-GPU WSD+BEMA, `16 B/p`
       `muon_momentum=0.0` pre-cool, `24 B/p` `muon_momentum=0.0` on-GPU BEMA), strictly
       enforcing `saved_bytes = 0` on unified `is_unified_memory=True` (`DGX GB10 sm_121`)
       while accounting for `~29.8 GiB` Host DDR5 + `64 MiB` pinned staging on discrete GPUs
       (`1x/2x RTX PRO 6000 sm_120`, `H100 sm_90`).
  2. MEM-BUG-03 (`metrics_45_autosize_audit.py` & `scripts/full_dataset_autosize_hpo_fp32.py`):
     - Fixes `2x_rtx_pro_6000` unsharded DDP `168 GiB` OOM illusion: per-card safe ceiling is
       strictly `84.0 GiB` (`96.0 GiB` physical); models `> 84 GiB` require explicit
       `sharding_mode in {"fsdp", "zero2"}` OR discrete `bema_cpu_offload=True`.
     - Explicitly distinguishes `1x_rtx_pro_6000_96g`, `2x_rtx_pro_6000_192g` (DDP vs
       FSDP/ZeRO-2), `dgx_gb10_unified_le117g`, and `h100_80g`.
  3. MEM-BUG-04 (`metrics_45_autosize_audit.py` & `scripts/full_dataset_autosize_hpo_fp32.py`):
     - Lifts the hard `D <= 4096` width ceiling to support all 5 canonical `4.0B` widths
       (`F1 D=5120`, `F2 D=4992`, `F3 D=4352 L=8`, `F4 D=4736`, `F5 D=4160`, up to `D <= 6144`)
       whenever hardware tier + sharding/offload fit `<= 84.0 GiB/GPU`.
  4. MEM-BUG-05 & MEM-BUG-06 (`metrics_45_autosize_audit.py` + `blackwell_async_concurrency.py`):
     - Dynamic `/proc/meminfo` unified (`<= 117.0 GiB` hard cap) vs discrete (`176+ GiB` host)
       headroom helpers, plus accurate `DS1_MM3` vs `DS2` parameter breakdown and `+4 B/p`
       `frozen_shadowed_params` static VRAM accounting (`0 B/p` optimizer / host offload).
"""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import tokenize
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.ops import blackwell_async_concurrency as bac
from mars_titan.v15.tier_b import metrics_45_autosize_audit as m45
from mars_titan.v15.tier_b.intra_family_deep_coupling import CANONICAL_FIVE_FAMILIES

REPO_ROOT = Path(__file__).resolve().parents[2]
BAC_PATH = REPO_ROOT / "src" / "mars_titan" / "ops" / "blackwell_async_concurrency.py"
M45_PATH = REPO_ROOT / "src" / "mars_titan" / "v15" / "tier_b" / "metrics_45_autosize_audit.py"
AUTOSIZE_SCRIPT = REPO_ROOT / "scripts" / "full_dataset_autosize_hpo_fp32.py"

GIB_BYTES = 1024**3
MIB_BYTES = 1024**2
BEMA_RING_BYTES = 64 * MIB_BYTES

# Exact #3160 / #3186 meta-device ground-truth table across 500M, 1B, and 4B (DS2 & DS1_MM3):
# (label, family_id, width, depth, multimodal_tier, exact_trainable, exact_frozen)
EXACT_META_GROUND_TRUTH: tuple[tuple[str, str, int, int, str, int, int], ...] = (
    # 500M US_2013 (DS2)
    ("500M_DS2", "F1", 1856, 5, "DS2", 511_318_671, 24_200_411),
    ("500M_DS2", "F2", 1792, 5, "DS2", 513_424_520, 6_476_314),
    ("500M_DS2", "F3", 1536, 6, "DS2", 491_049_348, 14_208_231),
    ("500M_DS2", "F4", 1664, 5, "DS2", 495_702_649, 12_586_637),
    ("500M_DS2", "F5", 1472, 5, "DS2", 487_850_035, 8_691_428),
    # 1B US_2013 (DS2) nearest 1.00B + #3160 exact parity
    ("1B_DS2", "F1", 2560, 5, "DS2", 971_442_425, 45_995_547),
    ("1B_DS2", "F2", 2496, 5, "DS2", 992_560_080, 12_534_938),
    ("1B_3160", "F2", 2560, 5, "DS2", 1_044_594_344, 13_184_026),
    ("1B_DS2", "F3", 2176, 8, "DS2", 1_020_680_338, 28_484_071),
    ("1B_3160", "F3", 2048, 8, "DS2", 904_492_636, 25_235_687),
    ("1B_DS2", "F4", 2368, 5, "DS2", 1_000_301_041, 25_413_517),
    ("1B_3160", "F4", 2304, 5, "DS2", 947_720_329, 24_063_117),
    ("1B_DS2", "F5", 2112, 5, "DS2", 1_001_883_705, 17_877_028),
    ("1B_3160", "F5", 2048, 5, "DS2", 942_770_130, 16_811_012),
    # 4B US_2013 (DS2)
    ("4B_DS2", "F1", 5120, 6, "DS2", 3_978_804_905, 183_741_467),
    ("4B_DS2", "F2", 4992, 6, "DS2", 4_057_882_168, 49_989_914),
    ("4B_DS2", "F3", 4352, 8, "DS2", 4_069_701_160, 113_787_623),
    ("4B_DS2", "F4", 4736, 6, "DS2", 4_079_364_217, 101_293_709),
    ("4B_DS2", "F5", 4160, 6, "DS2", 3_945_702_745, 69_291_044),
    # 4B US_2015 (DS1_MM3, phys_dim=253, n_horizons=12)
    ("4B_MM3", "F1", 4992, 6, "DS1_MM3", 4_071_898_623, 174_824_889),
    ("4B_MM3", "F2", 4736, 6, "DS1_MM3", 3_957_362_304, 45_143_608),
    ("4B_MM3", "F3", 4352, 8, "DS1_MM3", 4_101_745_466, 113_918_213),
    ("4B_MM3", "F4", 4608, 6, "DS1_MM3", 4_108_975_938, 96_040_107),
    ("4B_MM3", "F5", 4160, 6, "DS1_MM3", 3_949_160_427, 69_291_044),
)

CANONICAL_4B_DS2_BY_FAMILY: dict[str, tuple[int, int]] = {
    "F1": (5120, 6),
    "F2": (4992, 6),
    "F3": (4352, 8),
    "F4": (4736, 6),
    "F5": (4160, 6),
}

_CACHED_AUTOSIZE_MOD: Any | None = None


def _load_autosize_module() -> Any:
    global _CACHED_AUTOSIZE_MOD
    if _CACHED_AUTOSIZE_MOD is None:
        mod_name = "full_dataset_autosize_hpo_fp32_w4_4b_memfix"
        spec = importlib.util.spec_from_file_location(mod_name, AUTOSIZE_SCRIPT)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load module spec from {AUTOSIZE_SCRIPT}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        _CACHED_AUTOSIZE_MOD = mod
    return _CACHED_AUTOSIZE_MOD


def _make_eff_info(
    n_eff: float,
    *,
    market: str = "US",
    nominal_n: int = 256,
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
# MEM-BUG-02 & MEM-BUG-06: Exact V15 Full-Stack Param & Frozen Calibration
# ===========================================================================


def test_mem_bug02_and_06_exact_v15_fullstack_meta_parity_within_2pct_all_500m_1b_4b() -> None:
    """V15 full-stack estimators match ALL 24 #3160/#3186 meta counts (<2%) & fix 3.45x gap."""
    for label, fid, width, depth, tier, exact_tr, exact_frz in EXACT_META_GROUND_TRUTH:
        pdim = 253 if tier == "DS1_MM3" else 169

        # 1. blackwell_async_concurrency exact rational V15 estimator
        est_bac = bac.exact_v15_fullstack_param_count(
            fid,
            width,
            depth=depth,
            multimodal_tier=tier,
            phys_dim=pdim,
        )
        err_tr_bac = abs(est_bac.trainable_params - exact_tr) / float(exact_tr)
        err_frz_bac = abs(est_bac.frozen_shadowed_params - exact_frz) / float(exact_frz)
        assert err_tr_bac < 0.02, (
            f"BAC trainable drift {label} {fid} ({width},{depth}) {tier}: "
            f"est={est_bac.trainable_params:,} vs exact={exact_tr:,} ({err_tr_bac:.3%})"
        )
        assert err_frz_bac < 0.02, (
            f"BAC frozen drift {label} {fid} ({width},{depth}) {tier}: "
            f"est={est_bac.frozen_shadowed_params:,} vs exact={exact_frz:,} ({err_frz_bac:.3%})"
        )
        assert est_bac.total_resident_params == (
            est_bac.trainable_params + est_bac.frozen_shadowed_params
        )

        # 2. metrics_45_autosize_audit exact breakdown + full-stack VRAM estimator parity
        est_m45_brk = m45.estimate_v15_family_parameter_breakdown(
            family_id=fid,
            width=width,
            depth=depth,
            multimodal_tier=tier,
            phys_dim=pdim,
        )
        est_m45_vram = m45.estimate_v15_fullstack_params_and_vram(
            family_id=fid,
            width=width,
            depth=depth,
            n_assets=256,
            phys_dim=pdim,
            batch_size=1,
            gradient_checkpointing=True,
            zero_copy=True,
            bytes_per_param=28,
            multimodal_tier=tier,
        )
        assert est_m45_brk["trainable_params"] == est_m45_vram["trainable_params"]
        assert est_m45_brk["frozen_shadowed_params"] == est_m45_vram["frozen_shadowed_params"]
        assert est_m45_vram["total_params"] == est_m45_brk["trainable_params"]
        assert est_m45_vram["total_resident_params"] == (
            est_m45_brk["trainable_params"] + est_m45_brk["frozen_shadowed_params"]
        )

        err_tr_m45 = abs(est_m45_brk["trainable_params"] - exact_tr) / float(exact_tr)
        err_frz_m45 = abs(est_m45_brk["frozen_shadowed_params"] - exact_frz) / float(exact_frz)
        assert err_tr_m45 < 0.02, (
            f"M45 trainable drift {label} {fid} ({width},{depth}) {tier}: "
            f"est={est_m45_brk['trainable_params']:,} vs exact={exact_tr:,} ({err_tr_m45:.3%})"
        )
        assert err_frz_m45 < 0.02, (
            f"M45 frozen drift {label} {fid} ({width},{depth}) {tier}: "
            f"est={est_m45_brk['frozen_shadowed_params']:,} vs exact={exact_frz:,} "
            f"({err_frz_m45:.3%})"
        )

        # Exact +4 B/p frozen static VRAM accounting (0 B/p optimizer state!)
        exp_frz_gb = (4.0 * float(est_m45_brk["frozen_shadowed_params"])) / float(GIB_BYTES)
        assert math.isclose(est_m45_vram["frozen_vram_gb"], exp_frz_gb, rel_tol=1e-3, abs_tol=2e-3)

    # Confirm legacy V14 undercount (~3.45x on F1) is cured without breaking V14 backward compat
    v14_f1_2560 = bac.exact_family_param_count("F1", 2560)
    v15_f1_2560 = bac.exact_v15_fullstack_param_count(
        "F1", 2560, depth=5, multimodal_tier="DS2"
    ).trainable_params
    ratio = v15_f1_2560 / float(v14_f1_2560)
    assert 3.30 <= ratio <= 3.60, f"Expected ~3.45x V15/V14 F1 ratio, got {ratio:.3f}x"

    # Confirm DS1_MM3 strictly exceeds DS2 trainable count for F1, F2, F4 at identical (D, L)
    for fid in ("F1", "F2", "F4"):
        p_ds2 = m45.estimate_v15_family_parameter_breakdown(
            family_id=fid, width=4096, depth=6, multimodal_tier="DS2", phys_dim=169
        )["trainable_params"]
        p_mm3 = m45.estimate_v15_family_parameter_breakdown(
            family_id=fid, width=4096, depth=6, multimodal_tier="DS1_MM3", phys_dim=253
        )["trainable_params"]
        assert p_mm3 > p_ds2 * 1.05, (
            f"{fid} DS1_MM3 ({p_mm3:,}) must exceed DS2 ({p_ds2:,}) by >5% MM3 projections"
        )


def test_mem_bug02_schedule_free_muon_optimizer_byte_modes_and_bema_offload_contract() -> None:
    """Verify all V15 ScheduleFreeMuonOptimizer byte modes (16/20/24/28 B/p & CPU offload)."""
    modes = bac.OPTIMIZER_STATE_BYTES_PER_PARAM
    # Legacy V14 keys preserved untouched
    assert modes["adamw_16b"] == (16, 0)
    assert modes["adamw_cpu_offload_8b"] == (8, 8)
    assert modes["muon_12b"] == (12, 0)
    assert modes["muon_cpu_offload_8b"] == (8, 4)
    # V15 ScheduleFreeMuonOptimizer keys
    assert modes["sf_muon_20b"] == (20, 0)
    assert modes["sf_muon_pre_cooldown_20b"] == (20, 0)
    assert modes["sf_muon_wsd_bema_28b"] == (28, 0)
    assert modes["sf_muon_bema_cpu_offload"] == (20, 8)
    assert modes["sf_muon_mom0_16b"] == (16, 0)
    assert modes["sf_muon_mom0_wsd_bema_24b"] == (24, 0)
    assert modes["sf_muon_mom0_bema_cpu_offload"] == (16, 8)
    assert bac.BEMA_OFFLOAD_PINNED_RING_BYTES == BEMA_RING_BYTES

    # 4.0B F1 on discrete 1x RTX PRO 6000 (96 GiB GDDR7 + 176 GiB Host DDR5):
    # - On-GPU WSD+BEMA (28 B/p): HARD OOM (> 96 GiB physical, > 84 GiB usable)
    # - Discrete bema_cpu_offload=True (20 B/p GPU + 8 B/p Host + 64 MiB ring): FITS <= 84 GiB!
    host_176g = 176 * GIB_BYTES
    host_avail_150g = 150 * GIB_BYTES
    v_on_gpu = bac.evaluate_v15_fullstack_feasibility(
        "F1",
        5120,
        depth=6,
        target="1x_rtx_pro_6000_96g",
        optimizer_mode="sf_muon_wsd_bema_28b",
        multimodal_tier="DS2",
        host_total_bytes=host_176g,
        host_available_bytes=host_avail_150g,
    )
    assert v_on_gpu.feasible is False
    assert v_on_gpu.bottleneck_resource == "vram"
    assert float(v_on_gpu.per_gpu_vram_req_gib_exact) > 96.0
    assert v_on_gpu.cpu_offload_vram_saved_bytes_exact == 0
    assert v_on_gpu.bema_pinned_ring_bytes_exact == 0

    v_offload = bac.evaluate_v15_fullstack_feasibility(
        "F1",
        5120,
        depth=6,
        target="1x_rtx_pro_6000_96g",
        optimizer_mode="sf_muon_bema_cpu_offload",
        multimodal_tier="DS2",
        host_total_bytes=host_176g,
        host_available_bytes=host_avail_150g,
    )
    assert v_offload.feasible is True
    assert float(v_offload.per_gpu_vram_req_gib_exact) <= 84.0
    assert v_offload.bema_pinned_ring_bytes_exact == BEMA_RING_BYTES
    assert v_offload.cpu_offload_vram_saved_bytes_exact == Fraction(
        8 * v_offload.trainable_params, 1
    )
    # Host RAM holds 8 B/p (~29.6 GiB for F1 3.98B; ~29.8 GiB at 4.0B) + 64 MiB pinned ring
    host_bema_gib = float(v_offload.host_offload_bytes_exact) / float(GIB_BYTES)
    assert 29.0 <= host_bema_gib <= 31.0, f"Unexpected 4B host BEMA GiB: {host_bema_gib:.3f}"


@settings(derandomize=True, database=None, max_examples=40, deadline=None)
@given(
    row=st.sampled_from(EXACT_META_GROUND_TRUTH),
    mom_zero=st.booleans(),
)
def test_prop_mem_bug02_unified_gb10_never_claims_cpu_offload_savings(
    row: tuple[str, str, int, int, str, int, int],
    mom_zero: bool,
) -> None:
    """On DGX GB10 unified memory, CPU offload ALWAYS saves 0 B and adds +64 MiB ring overhead."""
    _label, fid, width, depth, tier, _ex_tr, _ex_frz = row
    on_gpu_mode = "sf_muon_mom0_wsd_bema_24b" if mom_zero else "sf_muon_wsd_bema_28b"
    offload_mode = "sf_muon_mom0_bema_cpu_offload" if mom_zero else "sf_muon_bema_cpu_offload"

    host_tot = int(round(121.69 * GIB_BYTES))
    host_avail = int(round(111.69 * GIB_BYTES))

    v_gpu = bac.evaluate_v15_fullstack_feasibility(
        fid,
        width,
        depth=depth,
        target="dgx_gb10_unified_le117g",
        optimizer_mode=on_gpu_mode,
        multimodal_tier=tier,
        host_total_bytes=host_tot,
        host_available_bytes=host_avail,
    )
    v_off = bac.evaluate_v15_fullstack_feasibility(
        fid,
        width,
        depth=depth,
        target="dgx_gb10_unified_le117g",
        optimizer_mode=offload_mode,
        multimodal_tier=tier,
        host_total_bytes=host_tot,
        host_available_bytes=host_avail,
    )
    assert v_gpu.is_unified_memory is True
    assert v_off.is_unified_memory is True
    assert v_off.cpu_offload_vram_saved_bytes_exact == Fraction(0, 1)
    assert v_gpu.unified_req_gib_exact is not None
    assert v_off.unified_req_gib_exact is not None
    # Unified pool NEVER shrinks under CPU offload (strictly +64 MiB pinned ring penalty!)
    ring_gib = Fraction(BEMA_RING_BYTES, GIB_BYTES)
    assert v_off.unified_req_gib_exact == v_gpu.unified_req_gib_exact + ring_gib
    # Unified GB10 NEVER returns feasible=True for forbidden BEMA CPU offload modes (Blueprint 2.2)
    assert v_off.feasible is False
    assert v_off.bottleneck_resource == "unified_memory"
    assert any("BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY" in r for r in v_off.remediations)
    if width >= 4160 and not mom_zero:
        assert v_gpu.feasible is False

    # Fail-closed guard forbids unified bema_cpu_offload=True
    with pytest.raises(ValueError, match="BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY"):
        bac.validate_bema_cpu_offload_policy("dgx_gb10_unified_le117g", bema_cpu_offload=True)
    with pytest.raises(ValueError, match="BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY"):
        bac.evaluate_v15_fullstack_feasibility(
            fid,
            width,
            depth=depth,
            target="dgx_gb10_unified_le117g",
            optimizer_mode=offload_mode,
            multimodal_tier=tier,
            forbid_unified_bema_offload=True,
        )


# ===========================================================================
# MEM-BUG-03: 4 Distinct Hardware Tiers & 2x RTX PRO 6000 DDP vs FSDP/ZeRO-2
# ===========================================================================


def test_mem_bug03_four_distinct_hardware_tiers_and_2x_ddp_vs_fsdp_zero2() -> None:
    """Explicitly distinguish 4 tiers & kill the 2x RTX PRO 6000 unsharded DDP 168 GiB bug."""
    hw_1x = m45.get_hardware_profile("1x_rtx_pro_6000_96g")
    hw_2x_ddp = m45.get_hardware_profile("2x_rtx_pro_6000_192g")
    hw_2x_fsdp = m45.get_hardware_profile("2x_rtx_pro_6000_192g", sharding_mode="fsdp")
    hw_2x_zero2 = m45.get_hardware_profile("2x_rtx_pro_6000_192g", sharding_mode="zero2")
    hw_gb10 = m45.get_hardware_profile("dgx_gb10_unified_le117g")
    hw_5050 = m45.get_hardware_profile("rtx_5050_sm120")
    hw_b200 = m45.get_hardware_profile("b200_sm100")

    assert hw_1x.profile_id == "1x_rtx_pro_6000_96g"
    assert hw_1x.num_gpus == 1
    assert hw_1x.vram_gb == pytest.approx(96.0)
    assert hw_1x.effective_per_device_usable_vram_gb == pytest.approx(84.0)
    assert hw_1x.effective_is_unified_memory is False

    assert hw_2x_ddp.profile_id == "2x_rtx_pro_6000_192g"
    assert hw_2x_ddp.num_gpus == 2
    assert hw_2x_ddp.vram_gb == pytest.approx(192.0)
    assert hw_2x_ddp.usable_vram_gb == pytest.approx(168.0)
    assert hw_2x_ddp.effective_per_device_vram_gb == pytest.approx(96.0)
    assert hw_2x_ddp.effective_per_device_usable_vram_gb == pytest.approx(84.0)
    assert hw_2x_ddp.sharding_mode == "ddp"
    assert hw_2x_fsdp.sharding_mode == "fsdp"
    assert hw_2x_zero2.sharding_mode == "zero2"

    assert hw_gb10.profile_id == "dgx_gb10_unified_le117g"
    assert hw_gb10.effective_is_unified_memory is True
    assert hw_gb10.usable_vram_gb <= 117.0

    # G05 Blackwell-only contract: local RTX 5050 (sm_120) & A4 B200 (sm_100) supported;
    # Hopper H100 (sm_90) MUST fail closed!
    assert hw_5050.profile_id == "rtx_5050_sm120"
    assert hw_5050.num_gpus == 1
    assert hw_5050.vram_gb == pytest.approx(8.0)
    assert hw_5050.effective_per_device_usable_vram_gb == pytest.approx(6.37)
    assert hw_5050.sms == 20
    assert hw_5050.effective_is_unified_memory is False

    assert hw_b200.profile_id == "b200_sm100"
    assert hw_b200.num_gpus == 1
    assert hw_b200.vram_gb == pytest.approx(180.0)
    assert hw_b200.effective_per_device_usable_vram_gb == pytest.approx(160.0)
    assert hw_b200.effective_is_unified_memory is False

    with pytest.raises(ValueError, match="UNSUPPORTED_HOPPER_HARDWARE"):
        m45.get_hardware_profile("h100_80g")

    # All 5 canonical 4B families across 2x RTX PRO 6000 DDP vs FSDP vs ZeRO-2 vs 1x Offload
    host_256g = 256 * GIB_BYTES
    host_avail_200g = 200 * GIB_BYTES
    for fid, (w_4b, d_4b) in CANONICAL_4B_DS2_BY_FAMILY.items():
        # Unsharded 2x RTX PRO 6000 DDP at 28 B/p MUST FAIL-CLOSED (each GPU has only 96/84 GiB!)
        v_2x_ddp = bac.evaluate_v15_fullstack_feasibility(
            fid,
            w_4b,
            depth=d_4b,
            target="2x_rtx_pro_6000_192g",
            optimizer_mode="sf_muon_wsd_bema_28b",
            sharding_mode="ddp",
            multimodal_tier="DS2",
            host_total_bytes=host_256g,
            host_available_bytes=host_avail_200g,
        )
        assert v_2x_ddp.feasible is False, f"{fid} 4B unsharded DDP falsely passed 2x 96 GiB!"
        assert float(v_2x_ddp.per_gpu_vram_req_gib_exact) > 96.0
        assert float(v_2x_ddp.per_gpu_vram_limit_gib_exact) == pytest.approx(84.0)

        # 2x RTX PRO 6000 WITH FSDP (14 B/p) MUST FIT <= 84 GiB/GPU
        v_2x_fsdp = bac.evaluate_v15_fullstack_feasibility(
            fid,
            w_4b,
            depth=d_4b,
            target="2x_rtx_pro_6000_192g",
            optimizer_mode="sf_muon_wsd_bema_28b",
            sharding_mode="fsdp",
            multimodal_tier="DS2",
            host_total_bytes=host_256g,
            host_available_bytes=host_avail_200g,
        )
        assert v_2x_fsdp.feasible is True
        assert float(v_2x_fsdp.per_gpu_vram_req_gib_exact) <= 65.0

        # 2x RTX PRO 6000 WITH ZeRO-2 (16 B/p) MUST FIT <= 84 GiB/GPU
        v_2x_z2 = bac.evaluate_v15_fullstack_feasibility(
            fid,
            w_4b,
            depth=d_4b,
            target="2x_rtx_pro_6000_192g",
            optimizer_mode="sf_muon_wsd_bema_28b",
            sharding_mode="zero2",
            multimodal_tier="DS2",
            host_total_bytes=host_256g,
            host_available_bytes=host_avail_200g,
        )
        assert v_2x_z2.feasible is True
        assert float(v_2x_z2.per_gpu_vram_req_gib_exact) <= 72.0

        # 1x RTX PRO 6000 WITH bema_cpu_offload=True (20 B/p + 64 MiB ring) MUST FIT <= 84 GiB!
        v_1x_off = bac.evaluate_v15_fullstack_feasibility(
            fid,
            w_4b,
            depth=d_4b,
            target="1x_rtx_pro_6000_96g",
            optimizer_mode="sf_muon_bema_cpu_offload",
            sharding_mode="ddp",
            multimodal_tier="DS2",
            host_total_bytes=176 * GIB_BYTES,
            host_available_bytes=150 * GIB_BYTES,
        )
        assert v_1x_off.feasible is True
        assert float(v_1x_off.per_gpu_vram_req_gib_exact) <= 84.0

        # 1x H100 80 GiB (72 GiB safe cap): 28 B/p & 20 B/p OOM; mom=0 (16 B/p) + offload FITS!
        v_h100_20 = bac.evaluate_v15_fullstack_feasibility(
            fid,
            w_4b,
            depth=d_4b,
            target="h100_80g",
            optimizer_mode="sf_muon_bema_cpu_offload",
            multimodal_tier="DS2",
            host_total_bytes=176 * GIB_BYTES,
            host_available_bytes=150 * GIB_BYTES,
        )
        assert v_h100_20.feasible is False
        v_h100_16 = bac.evaluate_v15_fullstack_feasibility(
            fid,
            w_4b,
            depth=d_4b,
            target="h100_80g",
            optimizer_mode="sf_muon_mom0_bema_cpu_offload",
            multimodal_tier="DS2",
            host_total_bytes=176 * GIB_BYTES,
            host_available_bytes=150 * GIB_BYTES,
        )
        assert v_h100_16.feasible is True
        assert float(v_h100_16.per_gpu_vram_req_gib_exact) <= 72.0

    # Autosizer itself NEVER exceeds 84 GiB/GPU under 2x_rtx_pro_6000_192g unsharded DDP!
    sizer = m45.V15EffectiveInfoAutoSizer()
    huge_eff = _make_eff_info(1e11, market="US", nominal_n=256)
    plans_ddp = sizer.size_all_five_families_v15_fullstack(
        huge_eff,
        hardware=hw_2x_ddp,
        dataset_arm="DS2",
        n_assets_peak=256,
        phys_dim=169,
        multimodal_tier="DS2",
    )
    for fid in CANONICAL_FIVE_FAMILIES:
        assert plans_ddp[fid].sharding_mode == "ddp"
        assert plans_ddp[fid].est_peak_vram_gb <= 84.0
        assert plans_ddp[fid].width < CANONICAL_4B_DS2_BY_FAMILY[fid][0]


# ===========================================================================
# MEM-BUG-04: Lift D <= 4096 Ceiling cleanly to 4.0B (D=4160..5120..6144, L=8)
# ===========================================================================


def test_mem_bug04_lift_d4096_ceiling_unlocks_4b_with_offload_or_fsdp_all_5_families() -> None:
    """Lifting D<=4096 unlocks canonical 4B widths across F1..F5 in audit & autosize script."""
    mod = _load_autosize_module()
    for w_req in (4160, 4352, 4608, 4736, 4992, 5120, 6144):
        assert w_req in mod.UNBIASED_SCALING_WIDTH_GRID, f"Missing 4B width {w_req}"
    assert 8 in mod.DEFAULT_SCALING_DEPTH_GRID

    sizer = m45.V15EffectiveInfoAutoSizer()
    huge_eff = _make_eff_info(1e11, market="US", nominal_n=256)

    # 1. 1x RTX PRO 6000 96 GiB WITH bema_cpu_offload=True unlocks >= 4B canonical width/depth!
    hw_1x = m45.get_hardware_profile("1x_rtx_pro_6000_96g")
    plans_1x_off = sizer.size_all_five_families_v15_fullstack(
        huge_eff,
        hardware=hw_1x,
        dataset_arm="DS2",
        n_assets_peak=256,
        phys_dim=169,
        multimodal_tier="DS2",
        bema_cpu_offload=True,
    )
    for fid, (w_4b, d_4b) in CANONICAL_4B_DS2_BY_FAMILY.items():
        pl = plans_1x_off[fid]
        assert pl.width >= w_4b, f"{fid} 1x+offload failed to reach 4B width {w_4b}: got {pl.width}"
        assert pl.depth >= d_4b, f"{fid} 1x+offload failed to reach 4B depth {d_4b}: got {pl.depth}"
        assert pl.est_peak_vram_gb <= 84.0
        assert pl.bema_cpu_offload is True
        assert pl.host_bema_offload_gb >= 29.0
        assert pl.frozen_shadowed_params > 0

    # 2. 2x RTX PRO 6000 192 GiB WITH FSDP AND ZeRO-2 unlock >= 4B without offload!
    for smode in ("fsdp", "zero2"):
        hw_2x_sh = m45.get_hardware_profile("2x_rtx_pro_6000_192g", sharding_mode=smode)
        plans_sh = sizer.size_all_five_families_v15_fullstack(
            huge_eff,
            hardware=hw_2x_sh,
            dataset_arm="DS2",
            n_assets_peak=256,
            phys_dim=169,
            multimodal_tier="DS2",
            sharding_mode=smode,
        )
        for fid, (w_4b, d_4b) in CANONICAL_4B_DS2_BY_FAMILY.items():
            pl = plans_sh[fid]
            assert pl.width >= w_4b, f"{fid} 2x {smode} failed to reach {w_4b}: got {pl.width}"
            assert pl.depth >= d_4b
            assert pl.est_peak_vram_gb <= 84.0
            assert pl.sharding_mode == smode

    # 3. full_dataset_autosize_hpo_fp32.py VRAM guard & calibrator enforce the identical contract!
    for fid, (w_4b, d_4b) in CANONICAL_4B_DS2_BY_FAMILY.items():
        cid = f"{fid}_super_champ"
        vg_ddp = mod.compute_autosize_vram_guard(
            hidden_dim=w_4b,
            backbone_layers=d_4b,
            tabm_k=16,
            num_experts=8,
            n_assets=256,
            market="US",
            usable_vram_gb=None,
            hardware_target="sm_120",
            dataset_version="v10",
            phys_dim=169,
            champion_id=cid,
            num_gpus=2,
            sharding_mode="ddp",
            bema_cpu_offload=False,
            multimodal_tier="DS2",
        )
        assert vg_ddp["fits_vram_guard"] is False
        assert vg_ddp["est_total_vram_gb"] > 96.0

        vg_off = mod.compute_autosize_vram_guard(
            hidden_dim=w_4b,
            backbone_layers=d_4b,
            tabm_k=16,
            num_experts=8,
            n_assets=256,
            market="US",
            usable_vram_gb=84.0,
            hardware_target="sm_120",
            dataset_version="v10",
            phys_dim=169,
            champion_id=cid,
            num_gpus=1,
            sharding_mode="ddp",
            bema_cpu_offload=True,
            multimodal_tier="DS2",
        )
        assert vg_off["fits_vram_guard"] is True
        assert vg_off["est_total_vram_gb"] <= 84.0

        vg_fsdp = mod.compute_autosize_vram_guard(
            hidden_dim=w_4b,
            backbone_layers=d_4b,
            tabm_k=16,
            num_experts=8,
            n_assets=256,
            market="US",
            usable_vram_gb=None,
            hardware_target="sm_120",
            dataset_version="v10",
            phys_dim=169,
            champion_id=cid,
            num_gpus=2,
            sharding_mode="fsdp",
            bema_cpu_offload=False,
            multimodal_tier="DS2",
        )
        assert vg_fsdp["fits_vram_guard"] is True
        assert vg_fsdp["est_total_vram_gb"] <= 84.0

    cal_fsdp = mod.calibrate_unbiased_full_dataset_scaling(
        market="US",
        dataset_version="v10",
        champion_id="F1_super_champ",
        hardware_target="sm_120",
        num_gpus=2,
        sharding_mode="fsdp",
        multimodal_tier="DS2",
        n_assets=256,
        phys_dim=169,
    )
    assert cal_fsdp["max_feasible_width_tested"] >= 5120


# ===========================================================================
# MEM-BUG-05: Dynamic Unified (<= 117 GiB) vs Discrete (176+ GiB) Headroom
# ===========================================================================


@settings(derandomize=True, database=None, max_examples=30, deadline=None)
@given(
    gb10_used_gib=st.floats(min_value=8.0, max_value=85.0, allow_nan=False, allow_infinity=False),
    discrete_host_gib=st.integers(min_value=128, max_value=512),
    discrete_used_gib=st.integers(min_value=12, max_value=64),
)
def test_prop_mem_bug05_dynamic_unified_vs_discrete_headroom_helpers(
    tmp_path_factory: pytest.TempPathFactory,
    gb10_used_gib: float,
    discrete_host_gib: int,
    discrete_used_gib: int,
) -> None:
    """Unified GB10 enforces <=117 GiB & forbids offload; discrete unlocks real /proc/meminfo."""
    td = tmp_path_factory.mktemp("meminfo_prop")

    # 1. Synthetic DGX GB10 /proc/meminfo (121.69 GiB LPDDR5X)
    gb10_tot_kb = int(round(121.69 * 1024 * 1024))
    gb10_avail_kb = max(1024, gb10_tot_kb - int(round(gb10_used_gib * 1024 * 1024)))
    gb10_mi = td / "meminfo_gb10"
    gb10_mi.write_text(
        f"MemTotal:       {gb10_tot_kb} kB\nMemAvailable:   {gb10_avail_kb} kB\n",
        encoding="utf-8",
    )
    pool_gb10 = bac.resolve_dynamic_memory_pool_spec(
        "dgx_gb10_unified_le117g", meminfo_path=gb10_mi
    )
    hd_gb10 = m45.compute_hardware_memory_headroom("dgx_gb10_unified_le117g", meminfo_path=gb10_mi)
    assert pool_gb10.is_unified_memory is True
    assert pool_gb10.bema_cpu_offload_allowed is False
    assert hd_gb10["is_unified_memory"] is True
    assert hd_gb10["bema_cpu_offload_allowed"] is False

    actual_used_gib = (gb10_tot_kb - gb10_avail_kb) / float(1024 * 1024)
    assert actual_used_gib + float(pool_gb10.per_device_usable_vram_gib) <= 117.0 + 1e-6
    assert actual_used_gib + float(hd_gb10["per_device_usable_vram_gb"]) <= 117.0 + 1e-6
    if actual_used_gib <= 40.0:
        assert float(pool_gb10.per_device_usable_vram_gib) > 54.0
        assert float(hd_gb10["per_device_usable_vram_gb"]) > 54.0

    # 2. Synthetic Discrete RTX PRO 6000 /proc/meminfo (e.g. 176..512 GiB Host DDR5)
    disc_tot_kb = discrete_host_gib * 1024 * 1024
    disc_avail_kb = (discrete_host_gib - discrete_used_gib) * 1024 * 1024
    disc_mi = td / "meminfo_disc"
    disc_mi.write_text(
        f"MemTotal:       {disc_tot_kb} kB\nMemAvailable:   {disc_avail_kb} kB\n",
        encoding="utf-8",
    )
    pool_1x = bac.resolve_dynamic_memory_pool_spec("1x_rtx_pro_6000_96g", meminfo_path=disc_mi)
    pool_2x = bac.resolve_dynamic_memory_pool_spec("2x_rtx_pro_6000_192g", meminfo_path=disc_mi)
    hd_1x = m45.compute_hardware_memory_headroom("1x_rtx_pro_6000_96g", meminfo_path=disc_mi)
    assert pool_1x.is_unified_memory is False
    assert pool_1x.bema_cpu_offload_allowed is True
    assert float(pool_1x.total_host_ram_gib) == pytest.approx(float(discrete_host_gib), abs=0.05)
    expected_usable_host = float(discrete_host_gib - discrete_used_gib - 16)
    assert float(pool_1x.usable_host_ram_gib) == pytest.approx(expected_usable_host, abs=0.05)
    assert float(hd_1x["usable_host_ram_gb"]) == pytest.approx(expected_usable_host, abs=0.05)
    assert pool_2x.num_gpus == 2
    assert float(pool_2x.per_device_usable_vram_gib) == pytest.approx(84.0)
    assert float(pool_2x.aggregate_usable_vram_gib) == pytest.approx(168.0)


# ===========================================================================
# Fail-Closed Validation & Strict AST / Hygiene Invariants
# ===========================================================================


def test_fail_closed_validation_sharding_offload_and_tier_inputs() -> None:
    """Reject single-GPU FSDP/ZeRO-2, unified offload, unknown sharding/tiers, and bad bools."""
    mod = _load_autosize_module()
    sizer = m45.V15EffectiveInfoAutoSizer()
    eff = _make_eff_info(1e8, market="US", nominal_n=256)

    # Single-GPU sharding rejected fail-closed
    with pytest.raises(ValueError, match="SHARDING_REQUIRES_MULTI_GPU"):
        bac.evaluate_v15_fullstack_feasibility(
            "F1", 5120, depth=6, target="1x_rtx_pro_6000_96g", sharding_mode="fsdp"
        )
    with pytest.raises(ValueError, match="SHARDING_REQUIRES_MULTI_GPU"):
        m45.estimate_v15_fullstack_params_and_vram(
            family_id="F1", width=5120, depth=6, n_assets=256, sharding_mode="zero2", num_gpus=1
        )
    with pytest.raises(ValueError, match="SHARDING_REQUIRES_MULTI_GPU"):
        sizer.size_family_v15_fullstack(
            "F1", eff, hardware="1x_rtx_pro_6000_96g", sharding_mode="fsdp"
        )
    with pytest.raises(ValueError, match="SHARDING_REQUIRES_MULTI_GPU"):
        mod.compute_autosize_vram_guard(
            hidden_dim=5120,
            backbone_layers=6,
            tabm_k=16,
            num_experts=8,
            n_assets=256,
            market="US",
            hardware_target="sm_120",
            champion_id="F1_super_champ",
            num_gpus=1,
            sharding_mode="fsdp",
        )

    # Unified-memory BEMA CPU offload rejected fail-closed in autosizer & guard
    with pytest.raises(ValueError, match="BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY"):
        sizer.size_family_v15_fullstack(
            "F1", eff, hardware="dgx_gb10_unified_le117g", bema_cpu_offload=True
        )
    with pytest.raises(ValueError, match="BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY"):
        mod.compute_autosize_vram_guard(
            hidden_dim=2560,
            backbone_layers=5,
            tabm_k=16,
            num_experts=8,
            n_assets=256,
            market="US",
            hardware_target="sm_121",
            champion_id="F1_super_champ",
            bema_cpu_offload=True,
        )

    # Invalid sharding_mode, multimodal_tier, and non-strict bool
    with pytest.raises(ValueError, match="sharding_mode must be one of"):
        m45.get_hardware_profile("2x_rtx_pro_6000_192g", sharding_mode="zero99")
    with pytest.raises(ValueError, match="multimodal_tier must be"):
        m45.estimate_v15_family_parameter_breakdown(
            family_id="F1", width=2560, depth=5, multimodal_tier="MM99"
        )
    with pytest.raises(TypeError, match="bema_cpu_offload must be strict bool"):
        bac.validate_bema_cpu_offload_policy("1x_rtx_pro_6000_96g", bema_cpu_offload=1)
    with pytest.raises(ValueError, match="SHARDING_REQUIRES_MULTI_GPU"):
        mod.resolve_usable_vram_cap_gb(hardware_target="sm_120", num_gpus=1, sharding_mode="fsdp")
    assert (
        mod.resolve_usable_vram_cap_gb(hardware_target="sm_120", num_gpus=2, sharding_mode="ddp")
        == 84.0
    )


@settings(derandomize=True, database=None, max_examples=48, deadline=None)
@given(
    row=st.sampled_from(EXACT_META_GROUND_TRUTH),
    sharding_mode=st.sampled_from(("ddp", "zero2", "fsdp")),
)
def test_prop_all_500m_1b_4b_ds1_ds2_matrix_and_multirank_host_offload(
    row: tuple[str, str, int, int, str, int, int],
    sharding_mode: str,
) -> None:
    """Verify 500M/1B/4B DS1_MM3 & DS2 across all 4 tiers, sharding modes, and host RAM math."""
    label, fid, width, depth, tier, _ex_tr, _ex_frz = row
    host_256g = 256 * GIB_BYTES
    host_avail_220g = 220 * GIB_BYTES

    # 2x RTX PRO 6000 192 GiB on-GPU WSD+BEMA (28 B/p)
    v_2x = bac.evaluate_v15_fullstack_feasibility(
        fid,
        width,
        depth=depth,
        target="2x_rtx_pro_6000_192g",
        optimizer_mode="sf_muon_wsd_bema_28b",
        multimodal_tier=tier,
        sharding_mode=sharding_mode,
        host_total_bytes=host_256g,
        host_available_bytes=host_avail_220g,
    )
    if label.startswith(("500M_", "1B_")):
        assert v_2x.feasible is True
    else:
        # 4B: unsharded DDP MUST FAIL (>96 GiB/card); FSDP & ZeRO-2 MUST FIT (<=84 GiB/card)!
        if sharding_mode == "ddp":
            assert v_2x.feasible is False
            assert float(v_2x.per_gpu_vram_req_gib_exact) > 96.0
        else:
            assert v_2x.feasible is True
            assert float(v_2x.per_gpu_vram_req_gib_exact) <= 84.0

    # Multi-rank host RAM scaling for bema_cpu_offload=True on 2x RTX PRO 6000:
    # DDP replicates 2x (8 B/p) on host; FSDP/ZeRO-2 shards 1x (8 B/p) total across both ranks.
    v_2x_off = bac.evaluate_v15_fullstack_feasibility(
        fid,
        width,
        depth=depth,
        target="2x_rtx_pro_6000_192g",
        optimizer_mode="sf_muon_bema_cpu_offload",
        multimodal_tier=tier,
        sharding_mode=sharding_mode,
        host_total_bytes=host_256g,
        host_available_bytes=host_avail_220g,
    )
    assert v_2x_off.feasible is True
    assert float(v_2x_off.per_gpu_vram_req_gib_exact) <= 84.0
    exp_host_copies = 2 if sharding_mode == "ddp" else 1
    exp_host_bytes = Fraction(exp_host_copies * 8 * v_2x_off.trainable_params, 1) + 2 * Fraction(
        BEMA_RING_BYTES, 1
    )
    assert v_2x_off.host_offload_bytes_exact == exp_host_bytes

    # Cross-module parity between blackwell_async_concurrency and metrics_45_autosize_audit
    m45_rep = m45.estimate_v15_fullstack_params_and_vram(
        family_id=fid,
        width=width,
        depth=depth,
        n_assets=256,
        phys_dim=253 if tier == "DS1_MM3" else 169,
        batch_size=1,
        gradient_checkpointing=True,
        zero_copy=True,
        bytes_per_param=28,
        multimodal_tier=tier,
        bema_cpu_offload=True,
        is_unified_memory=False,
        sharding_mode=sharding_mode,
        num_gpus=2,
    )
    assert m45_rep["trainable_params"] == v_2x_off.trainable_params
    assert m45_rep["frozen_shadowed_params"] == v_2x_off.frozen_shadowed_params
    assert math.isclose(
        float(m45_rep["est_total_vram_gb"]),
        float(v_2x_off.per_gpu_vram_req_gib_exact),
        rel_tol=1e-3,
        abs_tol=0.05,
    )
    assert math.isclose(
        float(m45_rep["host_bema_offload_gb"]),
        float(v_2x_off.host_req_gib_exact),
        rel_tol=1e-3,
        abs_tol=0.05,
    )

    # 1x RTX PRO 6000 96 GiB WITH bema_cpu_offload=True fits ALL 500M / 1B / 4B DS2 & DS1_MM3!
    v_1x_off = bac.evaluate_v15_fullstack_feasibility(
        fid,
        width,
        depth=depth,
        target="1x_rtx_pro_6000_96g",
        optimizer_mode="sf_muon_bema_cpu_offload",
        multimodal_tier=tier,
        host_total_bytes=176 * GIB_BYTES,
        host_available_bytes=150 * GIB_BYTES,
    )
    assert v_1x_off.feasible is True
    assert float(v_1x_off.per_gpu_vram_req_gib_exact) <= 84.0


def test_clean_boot_import_zero_precision_knob_mutation_and_zero_cuda_init() -> None:
    """Virgin subprocess importing all 3 modified modules mutates 0 precision knobs & 0 CUDA."""
    probe = (
        "import importlib.util, json, sys, torch\n"
        "def snap():\n"
        "    be = torch.backends\n"
        "    return {\n"
        "        'default_dtype': str(torch.get_default_dtype()),\n"
        "        'cuda_init': bool(torch.cuda.is_initialized()),\n"
        "        'backends': str(getattr(be, 'fp32_precision', None)),\n"
        "        'cuda.matmul': str(getattr(be.cuda.matmul, 'fp32_precision', None)),\n"
        "        'cudnn': str(getattr(be.cudnn, 'fp32_precision', None)),\n"
        "        'cudnn.conv': str(getattr(be.cudnn.conv, 'fp32_precision', None)),\n"
        "        'cudnn.rnn': str(getattr(be.cudnn.rnn, 'fp32_precision', None)),\n"
        "        'mkldnn': str(getattr(be.mkldnn, 'fp32_precision', None)),\n"
        "        'mkldnn.matmul': str(getattr(be.mkldnn.matmul, 'fp32_precision', None)),\n"
        "        'mkldnn.conv': str(getattr(be.mkldnn.conv, 'fp32_precision', None)),\n"
        "        'mkldnn.rnn': str(getattr(be.mkldnn.rnn, 'fp32_precision', None)),\n"
        "    }\n"
        "before = snap()\n"
        "import mars_titan.ops.blackwell_async_concurrency\n"
        "import mars_titan.v15.tier_b.metrics_45_autosize_audit\n"
        f"spec = importlib.util.spec_from_file_location('fda_probe', {str(AUTOSIZE_SCRIPT)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['fda_probe'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "after = snap()\n"
        "print(json.dumps({'before': before, 'after': after}))\n"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["before"] == payload["after"], (
        f"Import mutated precision knobs or CUDA state: {payload['before']} -> {payload['after']}"
    )
    assert payload["after"]["cuda_init"] is False


def test_strict_ast_hygiene_zero_bare_asserts_zero_mocks_zero_cuda_init() -> None:
    """Zero bare ast.Assert in modified src/scripts, zero mocks/noqa/type-ignore, zero CUDA."""
    assert torch.cuda.is_initialized() is False

    for path in (BAC_PATH, M45_PATH, AUTOSIZE_SCRIPT):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert asserts == [], f"Bare ast.Assert found in {path} at lines {asserts}"

    for hygiene_path in (BAC_PATH, M45_PATH, Path(__file__)):
        text = hygiene_path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(hygiene_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("unittest.mock"), (
                        f"Forbidden import {alias.name} in {hygiene_path}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith("unittest.mock"), (
                    f"Forbidden import {node.module} in {hygiene_path}"
                )
            elif isinstance(node, ast.Name):
                assert node.id != "monkeypatch", f"Forbidden monkeypatch in {hygiene_path}"
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                low = tok.string.lower()
                assert "noqa" not in low, (
                    f"Forbidden noqa comment in {hygiene_path} at line {tok.start[0]}"
                )
                assert "type: ignore" not in low, (
                    f"Forbidden type-ignore comment in {hygiene_path} at line {tok.start[0]}"
                )


# ===========================================================================
# PASS-2 CLOSURE: Exhaustive Regression Coverage for #3193 & #3194 Findings
# ===========================================================================


def test_pass2_p1_1_vram_guard_defaults_h100_oom_multigpu_cap_host_ram_and_optuna() -> None:
    """Close #3193 P1-1 & #3194 P1-1: H100 cap, 2x FSDP default, DDP composition, host RAM, HPO."""
    mod = _load_autosize_module()

    # 1. H100 80 GiB (sm_90) omitting usable_vram_gb resolves 72.0 GiB (NOT 84.0!) -> 4B F1 fails!
    vg_h100 = mod.compute_autosize_vram_guard(
        hidden_dim=5120,
        backbone_layers=6,
        tabm_k=16,
        num_experts=8,
        n_assets=256,
        market="US",
        hardware_target="sm_90",
        dataset_version="v10",
        phys_dim=169,
        champion_id="F1_super_champ",
        num_gpus=1,
        sharding_mode="ddp",
        bema_cpu_offload=True,
        multimodal_tier="DS2",
    )
    assert vg_h100["per_gpu_usable_vram_cap_gb"] == pytest.approx(72.0, abs=0.01)
    assert vg_h100["est_total_vram_gb"] > 72.0
    assert vg_h100["fits_vram_guard"] is False
    assert vg_h100["max_safe_batch_size"] == 0

    # 2. 2x RTX PRO 6000 FSDP omitting usable_vram_gb resolves 84.0 GiB/GPU (NOT 42.0!) -> FITS!
    vg_2x_fsdp = mod.compute_autosize_vram_guard(
        hidden_dim=5120,
        backbone_layers=6,
        tabm_k=16,
        num_experts=8,
        n_assets=256,
        market="US",
        hardware_target="sm_120",
        dataset_version="v10",
        phys_dim=169,
        champion_id="F1_super_champ",
        num_gpus=2,
        sharding_mode="fsdp",
        multimodal_tier="DS2",
    )
    assert vg_2x_fsdp["per_gpu_usable_vram_cap_gb"] == pytest.approx(84.0, abs=0.01)
    assert vg_2x_fsdp["fits_vram_guard"] is True
    assert vg_2x_fsdp["max_safe_batch_size"] >= 1

    # 3. Composing resolve_usable_vram_cap_gb(..., num_gpus=2, sharding_mode="ddp") -> NO halving!
    ddp_cap = mod.resolve_usable_vram_cap_gb(
        hardware_target="sm_120", num_gpus=2, sharding_mode="ddp"
    )
    assert ddp_cap == pytest.approx(84.0, abs=0.01)
    vg_2x_ddp_comp = mod.compute_autosize_vram_guard(
        hidden_dim=2560,
        backbone_layers=5,
        tabm_k=16,
        num_experts=8,
        n_assets=256,
        market="US",
        usable_vram_gb=ddp_cap,
        hardware_target="sm_120",
        dataset_version="v10",
        phys_dim=169,
        champion_id="F1_super_champ",
        num_gpus=2,
        sharding_mode="ddp",
        multimodal_tier="DS2",
    )
    assert vg_2x_ddp_comp["per_gpu_usable_vram_cap_gb"] == pytest.approx(84.0, abs=0.01)
    assert vg_2x_ddp_comp["fits_vram_guard"] is True

    cal_2x_ddp = mod.calibrate_unbiased_full_dataset_scaling(
        market="US",
        dataset_version="v10",
        champion_id="F1_super_champ",
        hardware_target="sm_120",
        num_gpus=2,
        sharding_mode="ddp",
        multimodal_tier="DS2",
        n_assets=256,
        phys_dim=169,
    )
    assert cal_2x_ddp["per_gpu_usable_vram_cap_gb"] == pytest.approx(84.0, abs=0.01)
    assert cal_2x_ddp["max_feasible_width_tested"] < 5120

    # 4. Oversized explicit usable_vram_gb=300.0 with 2x DDP caps at 84.0/GPU (NEVER 150.0!)
    vg_300_ddp = mod.compute_autosize_vram_guard(
        hidden_dim=5120,
        backbone_layers=6,
        tabm_k=16,
        num_experts=8,
        n_assets=256,
        market="US",
        usable_vram_gb=300.0,
        hardware_target="sm_120",
        dataset_version="v10",
        phys_dim=169,
        champion_id="F1_super_champ",
        num_gpus=2,
        sharding_mode="ddp",
        multimodal_tier="DS2",
    )
    assert vg_300_ddp["per_gpu_usable_vram_cap_gb"] == pytest.approx(84.0, abs=0.01)
    assert vg_300_ddp["fits_vram_guard"] is False

    # 5. Unified sm_121 strictly rejects num_gpus > 1 fail-closed
    with pytest.raises(ValueError, match="UNIFIED_MEMORY_SINGLE_DEVICE_ONLY"):
        mod.resolve_usable_vram_cap_gb(hardware_target="sm_121", num_gpus=2, sharding_mode="fsdp")
    with pytest.raises(ValueError, match="UNIFIED_MEMORY_SINGLE_DEVICE_ONLY"):
        mod.compute_autosize_vram_guard(
            hidden_dim=2560,
            backbone_layers=5,
            tabm_k=16,
            num_experts=8,
            n_assets=256,
            market="US",
            hardware_target="sm_121",
            dataset_version="v10",
            champion_id="F1_super_champ",
            num_gpus=2,
            sharding_mode="fsdp",
        )

    # 6. Discrete bema_cpu_offload=True MUST fail when host RAM is insufficient (29.72 > 4.0 GiB)
    vg_low_host = mod.compute_autosize_vram_guard(
        hidden_dim=5120,
        backbone_layers=6,
        tabm_k=16,
        num_experts=8,
        n_assets=256,
        market="US",
        hardware_target="sm_120",
        dataset_version="v10",
        phys_dim=169,
        champion_id="F1_super_champ",
        num_gpus=1,
        sharding_mode="ddp",
        bema_cpu_offload=True,
        multimodal_tier="DS2",
        host_total_bytes=32 * GIB_BYTES,
        host_available_bytes=20 * GIB_BYTES,
    )
    assert vg_low_host["usable_host_ram_gb"] == pytest.approx(4.0, abs=0.05)
    assert vg_low_host["fits_host_ram_guard"] is False
    assert vg_low_host["fits_vram_guard"] is False
    assert vg_low_host["max_safe_batch_size"] == 0

    # 7. Phase-B Optuna _objective in run_autosize_and_micro_hpo_for_champion forwards GPU args
    src_tree = ast.parse(AUTOSIZE_SCRIPT.read_text(encoding="utf-8"), filename=str(AUTOSIZE_SCRIPT))
    obj_calls: list[set[str]] = []
    for node in ast.walk(src_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_objective":
            for inner in ast.walk(node):
                if (
                    isinstance(inner, ast.Call)
                    and isinstance(inner.func, ast.Name)
                    and inner.func.id == "compute_autosize_vram_guard"
                ):
                    obj_calls.append({kw.arg for kw in inner.keywords if kw.arg is not None})
    assert len(obj_calls) == 1
    assert {"num_gpus", "champion_id", "sharding_mode", "bema_cpu_offload", "multimodal_tier"} <= (
        obj_calls[0]
    )


def test_pass2_p1_2_default_multimodal_tier_none_auto_resolves_ds2_and_unlocks_4b_f1() -> None:
    """Close #3194 P1-2: default multimodal_tier=None auto-resolves DS2 & unlocks 4B F1 (5120,6)."""
    mod = _load_autosize_module()
    sizer = m45.V15EffectiveInfoAutoSizer()
    huge_eff = _make_eff_info(1e11, market="US", nominal_n=256)

    plan_f1 = sizer.size_family_v15_fullstack(
        "F1",
        huge_eff,
        hardware="1x_rtx_pro_6000_96g",
        dataset_arm="DS2",
        n_assets_peak=256,
        phys_dim=169,
        bema_cpu_offload=True,
    )
    assert plan_f1.width >= 5120
    assert plan_f1.depth >= 6
    assert plan_f1.est_peak_vram_gb <= 84.0
    assert plan_f1.bema_cpu_offload is True

    cal_f1 = mod.calibrate_unbiased_full_dataset_scaling(
        market="US",
        dataset_version="v10",
        champion_id="F1_super_champ",
        hardware_target="sm_120",
        num_gpus=1,
        bema_cpu_offload=True,
        n_assets=256,
        phys_dim=169,
    )
    assert cal_f1["max_feasible_width_tested"] >= 5120


def test_pass2_p1_3_pre_cooldown_non_bema_offload_cpu_target_and_cross_module_parity() -> None:
    """Close #3193 P1-2/P1-5B/P2-3 & #3194 P1-3/P1-4/P2-2 across pre-cool, CPU, & non-BEMA."""
    mod = _load_autosize_module()
    sizer = m45.V15EffectiveInfoAutoSizer()
    eff = _make_eff_info(1e8, market="US", nominal_n=256)
    host_176g = 176 * GIB_BYTES
    host_avail_150g = 150 * GIB_BYTES

    # 1. Pre-cooldown (20 B/p) + bema_cpu_offload=True: 0 BEMA allocated -> 0 saved, 0 ring, 0 host
    v_pre_off = bac.evaluate_v15_fullstack_feasibility(
        "F1",
        5120,
        depth=6,
        target="1x_rtx_pro_6000_96g",
        optimizer_mode="sf_muon_pre_cooldown_20b",
        bema_cpu_offload=True,
        multimodal_tier="DS2",
        host_total_bytes=host_176g,
        host_available_bytes=host_avail_150g,
    )
    v_pre_no = bac.evaluate_v15_fullstack_feasibility(
        "F1",
        5120,
        depth=6,
        target="1x_rtx_pro_6000_96g",
        optimizer_mode="sf_muon_pre_cooldown_20b",
        bema_cpu_offload=False,
        multimodal_tier="DS2",
        host_total_bytes=host_176g,
        host_available_bytes=host_avail_150g,
    )
    assert v_pre_off.bema_cpu_offload_effective is False
    assert v_pre_off.cpu_offload_vram_saved_bytes_exact == Fraction(0, 1)
    assert v_pre_off.bema_pinned_ring_bytes_exact == Fraction(0, 1)
    assert v_pre_off.host_offload_bytes_exact == Fraction(0, 1)
    assert v_pre_off.per_gpu_vram_req_gib_exact == v_pre_no.per_gpu_vram_req_gib_exact

    # 2. Unified GB10 pre-cooldown (20 B/p) + bema_cpu_offload=True does NOT inflate 20 -> 28 B/p
    gb10_tot = int(round(121.69 * GIB_BYTES))
    gb10_avail = int(round(111.69 * GIB_BYTES))
    v_gb10_pre = bac.evaluate_v15_fullstack_feasibility(
        "F1",
        5120,
        depth=6,
        target="dgx_gb10_unified_le117g",
        optimizer_mode="sf_muon_pre_cooldown_20b",
        bema_cpu_offload=True,
        multimodal_tier="DS2",
        host_total_bytes=gb10_tot,
        host_available_bytes=gb10_avail,
    )
    m45_gb10_pre = m45.estimate_v15_fullstack_params_and_vram(
        family_id="F1",
        width=5120,
        depth=6,
        n_assets=256,
        phys_dim=169,
        bytes_per_param=20,
        multimodal_tier="DS2",
        bema_cpu_offload=True,
        is_unified_memory=True,
    )
    assert v_gb10_pre.unified_req_gib_exact is not None
    assert float(v_gb10_pre.unified_req_gib_exact) < 85.0
    assert v_gb10_pre.bema_pinned_ring_bytes_exact == Fraction(0, 1)
    assert v_gb10_pre.feasible is False
    assert any("BEMA_CPU_OFFLOAD_FORBIDDEN_UNIFIED_MEMORY" in r for r in v_gb10_pre.remediations)
    assert m45_gb10_pre["bema_cpu_offload_effective"] is False
    assert m45_gb10_pre["bema_pinned_ring_gb"] == 0.0
    assert math.isclose(
        float(v_gb10_pre.unified_req_gib_exact),
        float(m45_gb10_pre["est_total_vram_gb"]),
        rel_tol=1e-3,
        abs_tol=0.05,
    )

    # 3. m45 bpp=36 + bema_cpu_offload=True & bac adamw_16b + bema_cpu_offload=True: 0 ring/offload
    m45_36 = m45.estimate_v15_fullstack_params_and_vram(
        family_id="F1",
        width=2560,
        depth=5,
        n_assets=256,
        phys_dim=169,
        bytes_per_param=36,
        multimodal_tier="DS2",
        bema_cpu_offload=True,
    )
    assert m45_36["bema_cpu_offload_effective"] is False
    assert m45_36["bema_pinned_ring_gb"] == 0.0
    assert m45_36["host_bema_offload_gb"] == 0.0
    assert m45_36["bema_offload_vram_saved_gb"] == 0.0

    v_adamw_off = bac.evaluate_v15_fullstack_feasibility(
        "F1",
        2560,
        depth=5,
        target="1x_rtx_pro_6000_96g",
        optimizer_mode="adamw_16b",
        bema_cpu_offload=True,
        multimodal_tier="DS2",
        host_total_bytes=host_176g,
        host_available_bytes=host_avail_150g,
    )
    assert v_adamw_off.bema_cpu_offload_effective is False
    assert v_adamw_off.bema_pinned_ring_bytes_exact == Fraction(0, 1)
    assert v_adamw_off.host_offload_bytes_exact == Fraction(0, 1)

    # 4. Non-BEMA discrete offload modes accurately report cpu_offload_vram_saved == host_offload
    for mode_nb in ("adamw_cpu_offload_8b", "muon_cpu_offload_8b"):
        v_nb = bac.evaluate_v15_fullstack_feasibility(
            "F1",
            5120,
            depth=6,
            target="1x_rtx_pro_6000_96g",
            optimizer_mode=mode_nb,
            multimodal_tier="DS2",
            host_total_bytes=host_176g,
            host_available_bytes=host_avail_150g,
        )
        assert v_nb.host_offload_bytes_exact > 0
        assert v_nb.bema_pinned_ring_bytes_exact == Fraction(0, 1)
        assert v_nb.cpu_offload_vram_saved_bytes_exact == v_nb.host_offload_bytes_exact

    # 5. target="cpu" accounts full 110.14 GiB in host RAM & forbids CPU->CPU BEMA offload
    with pytest.raises(ValueError, match="BEMA_CPU_OFFLOAD_FORBIDDEN_CPU_TARGET"):
        bac.validate_bema_cpu_offload_policy("cpu", bema_cpu_offload=True)

    v_cpu_4b = bac.evaluate_v15_fullstack_feasibility(
        "F1",
        5120,
        depth=6,
        target="cpu",
        optimizer_mode="sf_muon_wsd_bema_28b",
        multimodal_tier="DS2",
        host_total_bytes=64 * GIB_BYTES,
        host_available_bytes=48 * GIB_BYTES,
    )
    assert v_cpu_4b.feasible is False
    assert v_cpu_4b.bottleneck_resource == "host_ram"
    assert float(v_cpu_4b.host_req_gib_exact) > 100.0
    assert float(v_cpu_4b.host_limit_gib_exact) == pytest.approx(32.0, abs=0.05)

    v_cpu_off = bac.evaluate_v15_fullstack_feasibility(
        "F1",
        5120,
        depth=6,
        target="cpu",
        optimizer_mode="sf_muon_bema_cpu_offload",
        multimodal_tier="DS2",
        host_total_bytes=256 * GIB_BYTES,
        host_available_bytes=240 * GIB_BYTES,
    )
    assert v_cpu_off.feasible is False
    assert v_cpu_off.bema_cpu_offload_effective is False
    assert v_cpu_off.cpu_offload_vram_saved_bytes_exact == Fraction(0, 1)
    assert v_cpu_off.bema_pinned_ring_bytes_exact == Fraction(0, 1)
    assert any("BEMA_CPU_OFFLOAD_FORBIDDEN_CPU_TARGET" in r for r in v_cpu_off.remediations)

    with pytest.raises(ValueError, match="BEMA_CPU_OFFLOAD_FORBIDDEN_CPU_TARGET"):
        sizer.size_family_v15_fullstack("F1", eff, hardware="local", bema_cpu_offload=True)
    with pytest.raises(ValueError, match="BEMA_CPU_OFFLOAD_FORBIDDEN_CPU_TARGET"):
        mod.compute_autosize_vram_guard(
            hidden_dim=2560,
            backbone_layers=5,
            tabm_k=16,
            num_experts=8,
            n_assets=256,
            market="US",
            hardware_target="cpu",
            dataset_version="v10",
            champion_id="F1_super_champ",
            bema_cpu_offload=True,
        )


def test_pass2_p1_4_p1_5_and_p2_profiles_headroom_validation_bounds_and_ring_accounting() -> None:
    """Close #3193 P1-3/P1-4/P1-5A/P2-1/P2-2/P2-4 & #3194 P2-1/P2-2/P2-3."""
    mod = _load_autosize_module()
    sizer = m45.V15EffectiveInfoAutoSizer()
    eff = _make_eff_info(1e8, market="US", nominal_n=256)

    # 1. get_hardware_profile("local", sharding_mode="fsdp") & suffixed conflicts fail closed
    with pytest.raises(ValueError, match="SHARDING_REQUIRES_MULTI_GPU"):
        m45.get_hardware_profile("local", sharding_mode="fsdp")
    with pytest.raises(ValueError, match="CONFLICTING_SHARDING_MODE"):
        m45.get_hardware_profile("2x_rtx_pro_6000_192g_ddp", sharding_mode="fsdp")
    with pytest.raises(ValueError, match="CONFLICTING_SHARDING_MODE"):
        m45.get_hardware_profile("2x_rtx_pro_6000_192g_fsdp", sharding_mode="ddp")
    # Default sharding_mode=None preserves suffixed profile mode
    assert m45.get_hardware_profile("2x_rtx_pro_6000_192g_fsdp").sharding_mode == "fsdp"

    # 2. Custom unified HardwareProfileRecord(num_gpus=2) rejected fail-closed in headroom & sizer
    bad_uni = m45.HardwareProfileRecord(
        profile_id="fake_2x_gb10",
        device_name="Invalid 2x Unified GB10",
        arch="sm_121",
        verification_status="PARAMETERIZED_TARGET_PROFILE",
        vram_gb=240.0,
        usable_vram_gb=100.0,
        fp32_strict_tflops=62.0,
        bandwidth_gbs=546.0,
        sms=96,
        cpu_cores=40,
        host_ram_gb=240.0,
        ccu_per_hour=0.0,
        max_workers=1,
        evidence_note="adversarial unified num_gpus=2",
        num_gpus=2,
        is_unified_memory=True,
        sharding_mode="fsdp",
    )
    with pytest.raises(ValueError, match="UNIFIED_MEMORY_SINGLE_DEVICE_ONLY"):
        m45.compute_hardware_memory_headroom(bad_uni)
    with pytest.raises(ValueError, match="UNIFIED_MEMORY_SINGLE_DEVICE_ONLY"):
        sizer.size_family_v15_fullstack("F1", eff, hardware=bad_uni)

    # 3. compute_hardware_memory_headroom validates NaN/Inf/negatives & reports 10.0 GiB OS used
    hd_default = m45.compute_hardware_memory_headroom("dgx_gb10_unified_le117g")
    assert hd_default["host_used_gb"] == pytest.approx(10.0, abs=0.05)
    for hw_id in ("dgx_gb10_unified_le117g", "1x_rtx_pro_6000_96g"):
        with pytest.raises(ValueError, match="max_total_system_gib must be finite"):
            m45.compute_hardware_memory_headroom(hw_id, max_total_system_gib=float("nan"))
        with pytest.raises(ValueError, match="max_total_system_gib must be finite"):
            m45.compute_hardware_memory_headroom(hw_id, max_total_system_gib=float("inf"))
        with pytest.raises(ValueError, match="min_os_headroom_gib must be > 0.0"):
            m45.compute_hardware_memory_headroom(hw_id, min_os_headroom_gib=-5.0)
        with pytest.raises(ValueError, match="safety_margin_gib must be > 0.0"):
            m45.compute_hardware_memory_headroom(hw_id, safety_margin_gib=-1.0)

    # 4. estimate_fp32_vram_gb strictly validates args even on legacy full_stack_v15=False branch
    with pytest.raises(TypeError, match="bema_cpu_offload must be strict bool"):
        mod.estimate_fp32_vram_gb(
            hidden_dim=256,
            backbone_layers=2,
            tabm_k=16,
            num_experts=8,
            n_assets=256,
            dataset_version="v9",
            full_stack_v15=False,
            bema_cpu_offload=1,
        )
    with pytest.raises(ValueError, match="sharding_mode must be one of"):
        mod.estimate_fp32_vram_gb(
            hidden_dim=256,
            backbone_layers=2,
            tabm_k=16,
            num_experts=8,
            n_assets=256,
            dataset_version="v9",
            full_stack_v15=False,
            sharding_mode="zero99",
        )
    with pytest.raises(ValueError, match="num_gpus must be >= 1"):
        mod.estimate_fp32_vram_gb(
            hidden_dim=256,
            backbone_layers=2,
            tabm_k=16,
            num_experts=8,
            n_assets=256,
            dataset_version="v9",
            full_stack_v15=False,
            num_gpus=-5,
        )
    with pytest.raises(TypeError, match="is_unified_memory must be strict bool"):
        mod.estimate_fp32_vram_gb(
            hidden_dim=256,
            backbone_layers=2,
            tabm_k=16,
            num_experts=8,
            n_assets=256,
            dataset_version="v9",
            full_stack_v15=False,
            is_unified_memory="yes",
        )

    # 5. evaluate_ultrawide_family_feasibility does NOT double-count 64 MiB ring on unified sm_121
    uw_gpu = bac.evaluate_ultrawide_family_feasibility(
        "F1",
        4096,
        target="sm_121",
        optimizer_mode="sf_muon_wsd_bema_28b",
        policy="dynamic_mps_oom_proof",
    )
    uw_off = bac.evaluate_ultrawide_family_feasibility(
        "F1",
        4096,
        target="sm_121",
        optimizer_mode="sf_muon_bema_cpu_offload",
        policy="dynamic_mps_oom_proof",
    )
    ring_gib = Fraction(BEMA_RING_BYTES, GIB_BYTES)
    assert uw_gpu.unified_req_gib_exact is not None
    assert uw_off.unified_req_gib_exact is not None
    assert uw_gpu.max_safe_workers == uw_off.max_safe_workers
    w_cnt = max(1, uw_gpu.max_safe_workers)
    # On unified sm_121, unified RAM differs by strictly 1x ring_gib * safety_mult (5/4) per worker
    assert uw_off.unified_req_gib_exact - uw_gpu.unified_req_gib_exact == (
        w_cnt * Fraction(5, 4) * ring_gib
    )

    # 6. resolve_dynamic_memory_pool_spec clamps fallback usable_host_ram_gib >= 0
    pool_clamped = bac.resolve_dynamic_memory_pool_spec(
        "1x_rtx_pro_6000_96g",
        min_discrete_host_os_headroom_gib=500.0,
    )
    assert pool_clamped.usable_host_ram_gib >= Fraction(0, 1)

    # 7. estimate_v15_family_parameter_breakdown enforces sane width/depth upper bounds
    with pytest.raises(ValueError, match="width must be <= 16384"):
        m45.estimate_v15_family_parameter_breakdown(family_id="F1", width=10**100, depth=6)
    with pytest.raises(ValueError, match="depth must be <= 64"):
        m45.estimate_v15_family_parameter_breakdown(family_id="F1", width=2560, depth=1000)

    # 8. CLI help string in full_dataset_autosize_hpo_fp32.py advertises D=256..6144
    script_text = AUTOSIZE_SCRIPT.read_text(encoding="utf-8")
    assert "(D=256..6144)" in script_text
    assert "(D=256..4096)" not in script_text

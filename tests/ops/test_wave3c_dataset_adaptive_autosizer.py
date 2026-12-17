"""Hostile unit, Cartesian sweep, and adversarial fail-closed test suite for AutoSize-V15."""

from __future__ import annotations

import ast
import json
import math
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import mars_titan.ops.wave3c_dataset_adaptive_autosizer as autosizer
from mars_titan.ops.wave3c_dataset_adaptive_autosizer import (
    CANONICAL_FIVE_FAMILIES,
    CANONICAL_STAGES,
    DISCOVERY_MAX_EPOCH_DAY,
    DS1_PRE2000_END_DAY,
    FINANCIAL_BREADTH_LR_MAX_CAP,
    FORBIDDEN_EXEMPTION_SUBSTRINGS,
    MAX_ASSETS,
    MAX_DENSE_CORR_DIM,
    MAX_FACTOR_K,
    MODE_B_EPOCH_DAY,
    MUON_EXACT_LR_MULT,
    MUON_INTERNAL_LR_SCALE,
    RESERVE_2006_START_DAY,
    RESERVE_2009_END_DAY,
    AutoSizeSealViolationError,
    CrossFamilyMixingError,
    DatasetProfile,
    HardwareProfile,
    InvalidArchitectureConstraintError,
    InvalidDatasetProfileError,
    PrecisionPolicyViolationError,
    VRAMBudgetInfeasibleError,
    get_hardware_profile,
    inspect_dataset_profile,
    plan_heterogeneous_gpu_waves,
    route_parameter_by_role,
    solve_family_autosize_plan,
    verify_parameter_role_partition,
)

try:
    from hypothesis import given as _hyp_given
    from hypothesis import settings as _hyp_settings
    from hypothesis import strategies as _hyp_st

    _HAS_HYPOTHESIS = True
except ImportError:
    _HAS_HYPOTHESIS = False

MODULE_PATH = (
    Path(__file__).resolve().parents[2] / "src/mars_titan/ops/wave3c_dataset_adaptive_autosizer.py"
)


# ---------------------------------------------------------------------------
# Deterministic Sealed Dataset Builders (0 Mode B / 0 EVAL / 0 Reserve)
# ---------------------------------------------------------------------------


def _make_clean_days(n_sessions: int, *, end_day: int = 17165) -> np.ndarray:
    """Build strictly increasing post-2009 clean trading days (<= 18627, > 14609)."""
    start_day = end_day - n_sessions + 1
    assert start_day > RESERVE_2009_END_DAY
    return np.arange(start_day, end_day + 1, dtype=np.int64)


def _make_multi_era_days(
    *,
    ds1_count: int = 0,
    pre2006_count: int = 0,
    post2009_count: int = 1764,
) -> np.ndarray:
    """Build strictly increasing multi-era days skipping sealed 2006-2009 Reserve."""
    parts: list[np.ndarray] = []
    if ds1_count > 0:
        d1_start = DS1_PRE2000_END_DAY - ds1_count + 1
        parts.append(np.arange(d1_start, DS1_PRE2000_END_DAY + 1, dtype=np.int64))
    if pre2006_count > 0:
        p06_start = (RESERVE_2006_START_DAY - 1) - pre2006_count + 1
        assert p06_start > DS1_PRE2000_END_DAY
        parts.append(np.arange(p06_start, RESERVE_2006_START_DAY, dtype=np.int64))
    if post2009_count > 0:
        p09_end = min(DISCOVERY_MAX_EPOCH_DAY, RESERVE_2009_END_DAY + post2009_count)
        p09_start = p09_end - post2009_count + 1
        assert p09_start > RESERVE_2009_END_DAY
        parts.append(np.arange(p09_start, p09_end + 1, dtype=np.int64))
    return np.concatenate(parts)


def _build_canonical_dataset_profiles() -> dict[str, DatasetProfile]:
    """Construct all 8 canonical test regimes (5 US scales + DS1+DS2 + CN + CRYPTO)."""
    profiles: dict[str, DatasetProfile] = {}

    # 1. US Top-64 (1008 recent sessions, 2013-2016)
    d_64 = _make_clean_days(1008, end_day=17165)
    profiles["US_Top64"] = inspect_dataset_profile(
        epoch_days=d_64,
        active_counts_by_day=np.full(1008, 64, dtype=np.int64),
        d_in=169,
        market="US",
    )

    # 2. US Top-256 (1764 post-reserve sessions, 2010-2016)
    d_256 = _make_clean_days(1764, end_day=17165)
    profiles["US_Top256"] = inspect_dataset_profile(
        epoch_days=d_256,
        active_counts_by_day=np.full(1764, 256, dtype=np.int64),
        d_in=215,
        market="US",
    )

    # 3. US Top-1024 (3264 multi-era DS2 sessions: 2000-2005 + 2010-2016, skipping Reserve!)
    d_1024 = _make_multi_era_days(ds1_count=0, pre2006_count=1500, post2009_count=1764)
    c_1024 = np.linspace(820, 1024, d_1024.size, dtype=np.int64)
    profiles["US_Top1024"] = inspect_dataset_profile(
        epoch_days=d_1024,
        active_counts_by_day=c_1024,
        d_in=253,
        market="US",
    )

    # 4. US 4000 (full modern DS2 ex-Reserve)
    d_4k = _make_multi_era_days(ds1_count=0, pre2006_count=1500, post2009_count=2750)
    c_4k = np.linspace(3200, 4213, d_4k.size, dtype=np.int64)
    profiles["US_4000"] = inspect_dataset_profile(
        epoch_days=d_4k,
        active_counts_by_day=c_4k,
        d_in=253,
        market="US",
    )

    # 5. US Full 15,000 DS2 (max breadth stress test)
    d_15k_ds2 = _make_multi_era_days(ds1_count=0, pre2006_count=1500, post2009_count=3000)
    c_15k_ds2 = np.linspace(4500, 15000, d_15k_ds2.size, dtype=np.int64)
    profiles["US_Full15000_DS2"] = inspect_dataset_profile(
        epoch_days=d_15k_ds2,
        active_counts_by_day=c_15k_ds2,
        d_in=253,
        market="US",
    )

    # 6. US Full 15,000 Century DS1 (1926-1999) + DS2 (2000-2005 + 2010-2020, 0 Reserve!)
    d_15k_ds1 = _make_multi_era_days(ds1_count=15000, pre2006_count=1500, post2009_count=3111)
    c_15k_ds1 = np.concatenate(
        [
            np.linspace(500, 5200, 15000, dtype=np.int64),
            np.linspace(5250, 15000, 4611, dtype=np.int64),
        ]
    )
    profiles["US_Full15000_DS1_DS2"] = inspect_dataset_profile(
        epoch_days=d_15k_ds1,
        active_counts_by_day=c_15k_ds1,
        d_in=365,
        market="US",
    )

    # 7. CN A-Shares (statutory market, up to 5,318 symbols, Reserve skipped)
    d_cn = _make_multi_era_days(ds1_count=0, pre2006_count=0, post2009_count=2674)
    c_cn = np.linspace(1600, 4200, d_cn.size, dtype=np.int64)
    profiles["CN_Full"] = inspect_dataset_profile(
        epoch_days=d_cn,
        active_counts_by_day=c_cn,
        d_in=258,
        market="CN",
    )

    # 8. CRYPTO 24x7 (up to 431 SPOT/PERP, post-2017 Mode A <= 18627)
    d_cry = _make_clean_days(1100, end_day=18627)
    c_cry = np.linspace(60, 375, d_cry.size, dtype=np.int64)
    profiles["CRYPTO_24x7"] = inspect_dataset_profile(
        epoch_days=d_cry,
        active_counts_by_day=c_cry,
        d_in=80,
        market="CRYPTO",
    )
    return profiles


# ---------------------------------------------------------------------------
# 1. AST & Purity Hygiene Gate (Triple-Gate Requirement)
# ---------------------------------------------------------------------------


def test_module_ast_hygiene_zero_bare_asserts_zero_torch() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    bare_asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert len(bare_asserts) == 0, f"Found forbidden bare assert(s): {bare_asserts}"

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "torch" not in imported_roots, "Module must have ZERO top-level torch imports"
    assert "scipy" not in imported_roots, "Module must remain lean stdlib+NumPy only"


# ---------------------------------------------------------------------------
# 2. Full Cartesian Matrix: 5 Families x 4 Stages x 3 Hardware x 8 Datasets (480 Plans!)
# ---------------------------------------------------------------------------


def test_full_cartesian_matrix_480_plans_zero_oom_zero_recapture_strict_fp32() -> None:
    profiles = _build_canonical_dataset_profiles()
    hw_names = ("RTX5050_8G", "G4_96G", "2xG4_192G")
    count = 0

    for ds_name, prof in profiles.items():
        for hw_name in hw_names:
            hw = get_hardware_profile(hw_name)
            for fam in CANONICAL_FIVE_FAMILIES:
                for stg in CANONICAL_STAGES:
                    plan = solve_family_autosize_plan(prof, fam, hw, stg)
                    count += 1

                    # Strict standalone & precision laws
                    assert plan.family == fam
                    assert plan.stage == stg
                    assert plan.autosize_enabled is True
                    assert plan.precision_policy == "strict_ieee_fp32"
                    assert plan.allow_tf32 is False
                    assert plan.autocast_enabled is False
                    assert plan.use_bf16_ns is False

                    # Power-of-2 heads & exact divisibility
                    assert plan.num_heads > 0
                    assert (plan.num_heads & (plan.num_heads - 1)) == 0
                    assert plan.width_d % plan.num_heads == 0
                    assert plan.width_d % 8 == 0
                    assert 16 <= plan.head_dim <= 128

                    # Upward-certified <= 0.90 * hard_vram_cap (ZERO OOM!)
                    vb = plan.vram_budget
                    assert vb.within_90pct_safety_cap is True
                    assert vb.packed_per_gpu_peak_vram_gib <= 0.90 * hw.per_gpu_hard_vram_cap_gib
                    assert vb.packed_aggregate_peak_vram_gib <= 0.90 * hw.hard_vram_cap_gib
                    assert vb.single_worker_peak_vram_gib <= 0.90 * hw.per_gpu_hard_vram_cap_gib

                    # Zero CUDAGraph recaptures & full-session cross-sectional bucket (#837 P0-03)
                    assert plan.expected_cudagraph_recaptures == 0
                    assert plan.cudagraph_static_bucket_n == prof.n_active_max
                    assert 1 <= plan.micro_batch_chunk_n <= prof.n_active_max
                    assert 1 <= plan.mps_workers_per_gpu <= 8
                    if not hw.supports_cuda_mps:
                        assert plan.mps_workers_per_gpu == 1
                        assert 1 <= plan.recommended_interleaved_lanes <= hw.max_interleaved_lanes
                    else:
                        assert plan.total_mps_workers == plan.mps_workers_per_gpu * hw.num_gpus

                    # Financial Complete(d)P & SF-Muon stability invariants
                    assert plan.s_sde_breadth_factor <= FINANCIAL_BREADTH_LR_MAX_CAP + 1e-12
                    assert 0.35 <= plan.s_sde_fin <= 2.0
                    assert plan.adamw_weight_decay <= 0.10 + 1e-12
                    assert plan.muon_weight_decay <= 0.10 + 1e-12
                    assert plan.residual_multiplier == pytest.approx(1.0 / float(plan.depth_l))
                    assert plan.muon_momentum == pytest.approx(0.90)
                    assert plan.nesterov_muon is True
                    assert plan.cautious_weight_decay is True
                    assert plan.modular_duality is True
                    assert plan.muon_lr_scale == pytest.approx(MUON_INTERNAL_LR_SCALE, rel=1e-12)
                    assert plan.modular_duality_lr_compensation == pytest.approx(1.0, rel=1e-12)
                    assert plan.ortho_loss_a_enabled is True

                    # Stage freeze & single-warmup-owner invariants (#837 P1-06 + #859 INV-157)
                    if stg in ("posttrain_cal", "rl_counterfactual"):
                        assert plan.backbone_frozen is True
                        assert plan.trainable_params < plan.total_params
                        assert all(g.optimizer == "adamw" for g in plan.optimizer_groups)
                        assert plan.wsd_warmup_frac == 0.0
                        assert plan.wsd_cooldown_frac == 0.0
                    else:
                        assert plan.backbone_frozen is False
                        muon_grps = [g for g in plan.optimizer_groups if g.optimizer == "sf_muon"]
                        assert len(muon_grps) == 1
                        # Exact single-owner 5.0x Muon LR & wd/5 contract (INV-157, kills M12!)
                        assert muon_grps[0].lr == pytest.approx(
                            MUON_EXACT_LR_MULT * plan.adamw_hidden_lr, rel=1e-12
                        )
                        assert plan.muon_weight_decay == pytest.approx(
                            plan.adamw_weight_decay / MUON_EXACT_LR_MULT, rel=1e-12
                        )
                        if stg == "sft_supervised":
                            assert plan.lp_ft_warmup_epochs == 1
                            assert plan.wsd_warmup_frac == 0.0
                        else:
                            assert plan.lp_ft_warmup_epochs == 0
                            assert plan.wsd_warmup_frac == pytest.approx(0.08)

                    # Strict RFC-8259 JSON round-trip & valid SHA-256
                    raw_json = plan.to_strict_json()
                    parsed = json.loads(raw_json)
                    assert parsed["family"] == fam
                    assert parsed["plan_sha256"] == plan.plan_sha256
                    assert len(plan.plan_sha256) == 64
                    assert ds_name in profiles

    assert count == 5 * 4 * 3 * 8


# ---------------------------------------------------------------------------
# 3. Distinct Family-Native Structural Parameters (#808 + #810/#811)
# ---------------------------------------------------------------------------


def test_family_native_structural_parameters_are_distinct_and_compliant() -> None:
    profiles = _build_canonical_dataset_profiles()
    p_15k = profiles["US_Full15000_DS1_DS2"]
    p_cn = profiles["CN_Full"]
    p_cry = profiles["CRYPTO_24x7"]
    hw_g4 = get_hardware_profile("G4_96G")

    plans = {
        fam: solve_family_autosize_plan(p_15k, fam, hw_g4, "sft_supervised")
        for fam in CANONICAL_FIVE_FAMILIES
    }

    # Each family has a genuinely distinct architecture signature & key set
    arch_names = {plans[f].family_structural_params["architecture_family"] for f in plans}
    assert len(arch_names) == 5
    key_sets = [
        frozenset(plans[f].family_structural_params.keys()) for f in CANONICAL_FIVE_FAMILIES
    ]
    assert len(set(key_sets)) == 5

    # F1: Titans-LMM memory + trunk_ffn softcap + cold-start norm eps + spectral guard
    sp1 = plans["F1"].family_structural_params
    assert sp1["d_mem"] > 0
    assert 0.0 < sp1["eta_mem_fast"] < sp1["eta_mem_med"] < sp1["eta_mem_slow"] < 1.0
    assert sp1["trunk_ffn_softcap_width"] >= 2 * plans["F1"].width_d
    assert sp1["cold_start_norm_eps"] == pytest.approx(1e-5)
    assert sp1["apply_f1_spectral_weight_guard_mandatory"] is True
    assert sp1["csssa_liquidity_weighted_landmarks"] is True
    assert sp1["mem_table_cap"] <= 15_300

    # F2: Dendritic + LI/RMT strictly <= 54 MiB even at N=15,000 + Ito-OU ECD + 5-group split
    sp2 = plans["F2"].family_structural_params
    assert sp2["dendritic_pre_gate_width"] == plans["F2"].width_d
    assert sp2["dendritic_pre_gate_rmsnorm"] is True
    assert sp2["post_gate_soma_norm_disabled"] is True
    assert sp2["li_rmt_est_vram_mib"] <= 54.0
    assert sp2["rmt_dual_gram_nm_tw"] is True
    assert sp2["ecd_ito_ou_lru_normalization"] is True
    assert len(sp2["ecd_timescales_days"]) == 4
    assert sp2["optimizer_group_count"] == 5
    assert len(plans["F2"].optimizer_groups) == 5
    # Verify wd=0 on F2 spheres/poles/norms
    f2_by_name = {g.group_name: g for g in plans["F2"].optimizer_groups}
    assert f2_by_name["f2_group2_adamw_no_decay_sphere_spectral_zero_init"].weight_decay == 0.0
    assert f2_by_name["f2_group3_adamw_no_decay_ecd_poles_dendritic_pi"].weight_decay == 0.0
    assert f2_by_name["f2_group5_adamw_no_decay_norms_biases"].weight_decay == 0.0

    # F3: MMARRS SwiGLU-MoE-V3 + Smooth-Log-ADV SSMax + RLS V2 + 1/K tied loop + router exemption
    sp3 = plans["F3"].family_structural_params
    assert sp3["moe_num_experts"] in (4, 8, 12)
    assert sp3["moe_top_k"] == 2
    assert sp3["kish_ssmax_heads"] == plans["F3"].num_heads
    assert sp3["smooth_log_adv_ssmax"] is True
    assert sp3["raw_isotropic_sigreg_vetoed"] is True
    assert 16 <= sp3["rls_rank"] <= 32
    assert 0.95 < sp3["rls_forgetting_factor_base"] < 1.0
    assert plans["F3"].tied_loop_residual_scale == pytest.approx(1.0 / float(sp3["loop_k"]))
    f3_router = [g for g in plans["F3"].optimizer_groups if "routers" in g.group_name][0]
    assert f3_router.optimizer == "adamw"
    assert f3_router.weight_decay == 0.0

    # F4: Cognitive LiquidODE ETD4RK(n=1) + SmoothSoftCap-GroupSort-2 + 4-Super-Domain Arsenal32
    sp4 = plans["F4"].family_structural_params
    assert sp4["ode_integrator"] == "ETD4RK"
    assert sp4["ode_n_substeps"] == 1
    assert sp4["ode_phi_activation"] == "SmoothSoftCap-GroupSort-2"
    assert sp4["tool_mlp_super_domains"] == 4
    assert sp4["tool_mlp_rank_per_domain"] == 16
    assert sp4["tool_mlp_shared_tools"] == 2
    assert sp4["tool_mlp_routed_top_k"] == 6
    assert sp4["arsenal_active_tools"] == 26
    assert sp4["inner_toolbox_active_ids"] == ["T0", "T1", "T2", "T9"]
    assert sp4["consensus_var_ctx_out_dim"] == 8
    # Market-specific Arsenal tool counts
    p4_cn = solve_family_autosize_plan(p_cn, "F4", hw_g4, "sft_supervised")
    p4_cry = solve_family_autosize_plan(p_cry, "F4", hw_g4, "sft_supervised")
    assert p4_cn.family_structural_params["arsenal_active_tools"] == 20
    assert p4_cry.family_structural_params["arsenal_active_tools"] == 16

    # F5: Apex TabM-mini+ + centered PLE-Q + Unified Single-MoE + mHC-lite + zero-WD TabM adapters
    sp5 = plans["F5"].family_structural_params
    assert sp5["tabm_k"] == 16
    assert sp5["ple_q_bins"] == 16
    assert sp5["ple_q_bin_mean_centered"] is True
    assert sp5["unified_single_moe"] is True
    assert sp5["mhc_lite_bvn"] is True
    assert sp5["dual_polarity_expost_deadzone_vetoed"] is True
    assert plans["F5"].tied_loop_residual_scale == pytest.approx(0.5)
    f5_tabm = [g for g in plans["F5"].optimizer_groups if "tabm_adapters" in g.group_name][0]
    assert f5_tabm.optimizer == "adamw"
    assert f5_tabm.weight_decay == 0.0
    # Verify PLE-Q bin scaling on smaller T_train
    p5_64 = solve_family_autosize_plan(profiles["US_Top64"], "F5", hw_g4, "sft_supervised")
    assert p5_64.family_structural_params["ple_q_bins"] == 8
    assert p5_64.family_structural_params["tabm_k"] == 8


# ---------------------------------------------------------------------------
# 4. Carbon-High #810/#811 Guardrails & Financial Complete(d)P Anti-Divergence
# ---------------------------------------------------------------------------


def test_carbon_p0_adaptive_core_k_and_exemption_collision_safety() -> None:
    profiles = _build_canonical_dataset_profiles()
    hw = get_hardware_profile("G4_96G")

    # CARBON-P0-01: Top-256 MUST NOT have dead core_k=500!
    assert solve_family_autosize_plan(profiles["US_Top64"], "F1", hw).adaptive_core_k == 64
    assert solve_family_autosize_plan(profiles["US_Top256"], "F1", hw).adaptive_core_k == 64
    assert solve_family_autosize_plan(profiles["US_Top1024"], "F1", hw).adaptive_core_k == 230
    assert solve_family_autosize_plan(profiles["US_4000"], "F1", hw).adaptive_core_k == 500
    assert (
        solve_family_autosize_plan(profiles["US_Full15000_DS1_DS2"], "F1", hw).adaptive_core_k
        == 500
    )

    # Zero forbidden substring collisions across ALL families & stages (#837 P0-01 + #841 P0-01)
    sentinels = (
        "trunk_ffn.w_gate",
        "experts.0.w_gate",
        "swiglu.w_gate",
        "tabm.w1",
        "tabm_backbone.w1",
        "core.layer1.ffn.w_up.weight",
        "core.layer2.attn.q_proj.weight",
        "transformer.layers.0.linear1.weight",
        "transformer.layers.0.linear2.weight",
        "depth_bias_proj.weight",
        "encoder1.linear.weight",
        "router1.linear.weight",
        "block_b1.weight",
        "sub1.proj.weight",
        "sub2.fc.weight",
        "emb1.proj.weight",
    )
    for fam in CANONICAL_FIVE_FAMILIES:
        for stg in CANONICAL_STAGES:
            plan = solve_family_autosize_plan(profiles["US_Top256"], fam, hw, stg)
            for grp in plan.optimizer_groups:
                if grp.optimizer != "adamw":
                    continue
                for tok in grp.param_match_tokens:
                    assert tok.lower() not in FORBIDDEN_EXEMPTION_SUBSTRINGS
                    for s_name in sentinels:
                        assert tok.lower() not in s_name.lower()

    # Verify F2 Group 2 matches real _SpectralLinear param paths & F5 Group 2 matches TabM leaves
    f2_plan = solve_family_autosize_plan(profiles["US_Top256"], "F2", hw, "sft_supervised")
    f2_g2 = [g for g in f2_plan.optimizer_groups if "group2" in g.group_name][0]
    for real_spec_param in ("pc_trunk.w_td.weight", "pc_trunk.w_h.weight", "pc_trunk.w_o.weight"):
        assert any(tok in real_spec_param for tok in f2_g2.param_match_tokens)
    f5_plan = solve_family_autosize_plan(profiles["US_Top256"], "F5", hw, "sft_supervised")
    f5_tabm = [g for g in f5_plan.optimizer_groups if "tabm_adapters" in g.group_name][0]
    for real_tabm_param in ("f5_tabm.r1", "f5_tabm.r2", "f5_tabm.s1", "f5_tabm.s2", "f5_tabm.b1"):
        assert any(tok in real_tabm_param for tok in f5_tabm.param_match_tokens)


def test_financial_completep_prevents_naive_iid_lr_explosion_at_15k() -> None:
    d_15k = _make_clean_days(1764, end_day=17165)
    prof_15k = inspect_dataset_profile(
        epoch_days=d_15k,
        active_counts_by_day=np.full(1764, 15_000, dtype=np.int64),
        d_in=253,
        market="US",
    )
    plan = solve_family_autosize_plan(prof_15k, "F3", "G4_96G", "sft_supervised")
    fin_d = plan.diagnostics["financial_completep_derivation"]
    assert fin_d["naive_iid_sde_ratio_avoided"] > 15.0  # sqrt(15000/64) = 15.31x
    assert plan.s_sde_breadth_factor <= FINANCIAL_BREADTH_LR_MAX_CAP
    assert plan.s_sde_fin < 1.5  # Strictly bounded vs naive 15.3x blowup!


def test_unified_memory_gb10_never_enables_bema_cpu_offload() -> None:
    profiles = _build_canonical_dataset_profiles()
    for fam in CANONICAL_FIVE_FAMILIES:
        plan = solve_family_autosize_plan(
            profiles["US_Full15000_DS1_DS2"], fam, "DGX_GB10_121G", "sft_supervised"
        )
        assert plan.bema_cpu_offload is False
        assert plan.vram_budget.bema_state_host_gib == 0.0
        assert plan.vram_budget.within_90pct_safety_cap is True


# ---------------------------------------------------------------------------
# 5. Anti-Overfit / Anti-Underfit Monotonicity & RTX 5050 Auto-Mitigation
# ---------------------------------------------------------------------------


def test_capacity_scales_monotonically_under_low_snr_top256_holds_d128() -> None:
    """Verify #837 P0-04: R^2_Bayes=0.01 keeps Top-64/256 at D*=128, L*=2 & scales smoothly."""
    profiles = _build_canonical_dataset_profiles()
    ordered_keys = (
        "US_Top64",
        "US_Top256",
        "US_Top1024",
        "US_4000",
        "US_Full15000_DS1_DS2",
    )
    for fam in CANONICAL_FIVE_FAMILIES:
        plans = [
            solve_family_autosize_plan(profiles[k], fam, "G4_96G", "sft_supervised")
            for k in ordered_keys
        ]
        # Top-64 AND Top-256 (T <= 2,000) strictly hold D*=128, L*=2 at low SNR (anti-overfit!)
        assert plans[0].width_d == 128
        assert plans[0].depth_l == 2
        assert plans[1].width_d == 128
        assert plans[1].depth_l == 2
        # US_4000 unlocks D* >= 192; Full 15k DS1+DS2 unlocks D* in [256, 384] & L* <= 4!
        assert plans[3].width_d >= 192
        assert 256 <= plans[-1].width_d <= 384
        assert plans[-1].depth_l <= 4
        assert plans[-1].active_params > 2 * plans[0].active_params
        # Monotonic non-decreasing width and depth along dataset growth
        widths = [p.width_d for p in plans]
        depths = [p.depth_l for p in plans]
        assert widths == sorted(widths)
        assert depths == sorted(depths)


def test_rtx5050_auto_mitigates_full_15000_preserving_full_session_bucket() -> None:
    """Verify #837 P0-03: RTX 5050 uses operator chunking while keeping full-session bucket."""
    profiles = _build_canonical_dataset_profiles()
    prof_15k = profiles["US_Full15000_DS1_DS2"]
    for fam in CANONICAL_FIVE_FAMILIES:
        plan = solve_family_autosize_plan(prof_15k, fam, "RTX5050_8G", "sft_supervised")
        assert plan.zero_copy_session_store is True
        assert plan.gradient_checkpointing is True
        assert plan.micro_batch_chunk_n < prof_15k.n_active_max
        assert plan.cudagraph_static_bucket_n == prof_15k.n_active_max
        assert plan.bema_cpu_offload is False  # operator chunking precedes BEMA CPU offload!
        assert plan.vram_budget.packed_per_gpu_peak_vram_gib <= 0.90 * (5400.0 / 1024.0)
        assert plan.expected_cudagraph_recaptures == 0


# ---------------------------------------------------------------------------
# 6. Causal Inspection, Feature-Rank Proxy, Spectrum & Determinism Tests
# ---------------------------------------------------------------------------


def test_causal_truncation_matches_train_only_bit_for_bit() -> None:
    days_all = _make_clean_days(1200, end_day=18000)
    counts_all = np.linspace(64, 512, 1200, dtype=np.int64)
    cutoff_day = int(days_all[999])

    prof_train_only = inspect_dataset_profile(
        epoch_days=days_all[:1000],
        active_counts_by_day=counts_all[:1000],
        d_in=169,
        market="US",
        train_end_day=cutoff_day,
    )
    prof_truncated = inspect_dataset_profile(
        epoch_days=days_all,
        active_counts_by_day=counts_all,
        d_in=169,
        market="US",
        train_end_day=cutoff_day,
        allow_causal_truncation=True,
    )
    assert prof_train_only.profile_sha256 == prof_truncated.profile_sha256
    assert prof_train_only == prof_truncated


def test_feature_rank_proxy_and_cs_spectrum_fp64() -> None:
    days = _make_clean_days(200, end_day=17000)
    counts = np.full(200, 64, dtype=np.int64)

    # Full-rank orthogonal features vs rank-1 redundant features
    rng = np.random.default_rng(42)
    x_full = rng.standard_normal((128, 32))
    v1 = rng.standard_normal((128, 1))
    x_rank1 = v1 @ np.ones((1, 32), dtype=np.float64)

    p_full = inspect_dataset_profile(
        epoch_days=days,
        active_counts_by_day=counts,
        d_in=32,
        train_feature_sample=x_full,
        cs_corr_matrix=np.eye(16, dtype=np.float64),
    )
    p_rank1 = inspect_dataset_profile(
        epoch_days=days,
        active_counts_by_day=counts,
        d_in=32,
        train_feature_sample=x_rank1,
        cs_eigenvalues=np.array([16.0] + [0.0] * 15, dtype=np.float64),
    )
    assert p_full.feature_rank_proxy > 15.0
    assert p_rank1.feature_rank_proxy == pytest.approx(1.0, abs=1e-9)
    assert p_full.cs_eff_breadth == pytest.approx(64.0, rel=1e-9)
    assert p_rank1.cs_eff_breadth == pytest.approx(4.0, rel=1e-9)


def test_bit_exact_determinism_and_0ulp_off_passthrough() -> None:
    profiles = _build_canonical_dataset_profiles()
    p = profiles["US_Top256"]
    plan_a = solve_family_autosize_plan(p, "F5", "G4_96G", "sft_supervised")
    plan_b = solve_family_autosize_plan(p, "F5", "G4_96G", "sft_supervised")
    assert plan_a == plan_b
    assert plan_a.plan_sha256 == plan_b.plan_sha256
    assert plan_a.to_strict_json() == plan_b.to_strict_json()

    # 0-ULP OFF passthrough preserves exact caller baseline config (#837 P1-05 & #841 P0-02)
    base_a = {
        "width_d": 256,
        "depth_l": 3,
        "num_heads": 8,
        "base_lr_adamw": 1.234567e-4,
        "weight_decay": 0.15,  # Must NOT be silently clamped to 0.10 when enabled=False!
        "modular_duality": False,
        "ortho_loss_a_enabled": False,
        "wsd_warmup_frac": 0.0,
        "gradient_checkpointing": True,
        "zero_copy_session_store": False,
    }
    base_b = dict(base_a, base_lr_adamw=9.0e-4, weight_decay=0.05, gradient_checkpointing=False)
    off_a = solve_family_autosize_plan(
        p, "F5", "G4_96G", "sft_supervised", enabled=False, baseline_config=base_a
    )
    off_b = solve_family_autosize_plan(
        p, "F5", "G4_96G", "sft_supervised", enabled=False, baseline_config=base_b
    )
    assert off_a.autosize_enabled is False
    assert off_a.width_d == 256
    assert off_a.depth_l == 3
    assert off_a.num_heads == 8
    assert off_a.base_lr_adamw == 1.234567e-4
    assert off_a.adamw_weight_decay == pytest.approx(0.15)
    assert off_a.muon_weight_decay == pytest.approx(0.15)
    assert off_a.modular_duality is False
    assert off_a.modular_duality_lr_compensation == pytest.approx(1.0)
    assert off_a.ortho_loss_a_enabled is False
    assert off_a.wsd_warmup_frac == 0.0
    assert off_a.gradient_checkpointing is True
    assert off_a.zero_copy_session_store is False
    assert off_a.plan_sha256 != off_b.plan_sha256  # Zero hash collision on distinct OFF configs!


# ---------------------------------------------------------------------------
# 7. Adversarial Fail-Closed Kill-Tests (ZERO Silent Bypass!)
# ---------------------------------------------------------------------------


def test_fail_closed_hard_seals_mode_b_eval_reserve_peek_and_scaler() -> None:
    clean_days = _make_clean_days(100, end_day=17000)
    clean_counts = np.full(100, 64, dtype=np.int64)

    # Mode B (>= 19723)
    with pytest.raises(AutoSizeSealViolationError, match="MODE_B"):
        inspect_dataset_profile(
            epoch_days=np.append(clean_days, MODE_B_EPOCH_DAY),
            active_counts_by_day=np.append(clean_counts, 64),
            d_in=169,
        )

    # Discovery EVAL (> 18627)
    with pytest.raises(AutoSizeSealViolationError, match="EVAL_DISCOVERY"):
        inspect_dataset_profile(
            epoch_days=np.append(clean_days, DISCOVERY_MAX_EPOCH_DAY + 1),
            active_counts_by_day=np.append(clean_counts, 64),
            d_in=169,
            enforce_discovery_seal=True,
        )

    # Even with allow_causal_truncation=True, sealed EVAL/Mode-B days MUST fail closed upfront!
    with pytest.raises(AutoSizeSealViolationError, match="EVAL_DISCOVERY"):
        inspect_dataset_profile(
            epoch_days=np.append(clean_days, DISCOVERY_MAX_EPOCH_DAY + 1),
            active_counts_by_day=np.append(clean_counts, 64),
            d_in=169,
            train_end_day=17000,
            allow_causal_truncation=True,
        )

    # Sealed 2006-2009 Reserve (13149..14609)
    for bad_res_day in (RESERVE_2006_START_DAY, 14000, RESERVE_2009_END_DAY):
        with pytest.raises(AutoSizeSealViolationError, match="RESERVE_2006_2009"):
            inspect_dataset_profile(
                epoch_days=np.array([12000, bad_res_day, 15000], dtype=np.int64),
                active_counts_by_day=np.array([64, 64, 64], dtype=np.int64),
                d_in=169,
                forbid_reserve=True,
            )

    # Post-train dev/val peek without allow_causal_truncation
    with pytest.raises(AutoSizeSealViolationError, match="CAUSAL_TRAIN_PEEK"):
        inspect_dataset_profile(
            epoch_days=clean_days,
            active_counts_by_day=clean_counts,
            d_in=169,
            train_end_day=int(clean_days[-2]),
        )

    # Forbidden scaler_train.json and intraday_10tf_v2 sources
    for bad_src in ("artifacts/scaler_train.json", "panels/intraday_10tf_v2/us.npy"):
        with pytest.raises(AutoSizeSealViolationError, match="FORBIDDEN_SOURCE"):
            inspect_dataset_profile(
                epoch_days=clean_days,
                active_counts_by_day=clean_counts,
                d_in=169,
                source_names=[bad_src],
            )

    # Crafted DatasetProfile hiding Reserve days fails closed inside solve_family_autosize_plan!
    legit = _build_canonical_dataset_profiles()["US_Top1024"]
    forged = replace(legit, pre2006_ds2_sessions=1000)  # hides 500 DS2 reserve days!
    with pytest.raises(AutoSizeSealViolationError, match="RESERVE_2006_2009"):
        solve_family_autosize_plan(forged, "F1", "G4_96G", "sft_supervised")


def test_fail_closed_invalid_dataset_n0_t0_nan_inf_bool_and_subfp32() -> None:
    days = _make_clean_days(50, end_day=17000)
    counts = np.full(50, 64, dtype=np.int64)

    # T=0
    with pytest.raises(InvalidDatasetProfileError, match="T=0"):
        inspect_dataset_profile(epoch_days=[], active_counts_by_day=[], d_in=64)

    # N=0 and negative N
    bad_c = counts.copy()
    bad_c[10] = 0
    with pytest.raises(InvalidDatasetProfileError, match="N<=0"):
        inspect_dataset_profile(epoch_days=days, active_counts_by_day=bad_c, d_in=64)

    # D_in <= 0
    with pytest.raises(ValueError, match="d_in"):
        inspect_dataset_profile(epoch_days=days, active_counts_by_day=counts, d_in=0)

    # NaN / Inf in feature matrix, corr matrix, scalar corr
    nan_feat = np.ones((10, 8), dtype=np.float64)
    nan_feat[3, 2] = float("nan")
    with pytest.raises(InvalidDatasetProfileError, match="non-finite"):
        inspect_dataset_profile(
            epoch_days=days, active_counts_by_day=counts, d_in=8, train_feature_sample=nan_feat
        )

    inf_corr = np.eye(4, dtype=np.float64)
    inf_corr[0, 1] = float("inf")
    with pytest.raises(InvalidDatasetProfileError, match="non-finite"):
        inspect_dataset_profile(
            epoch_days=days, active_counts_by_day=counts, d_in=8, cs_corr_matrix=inf_corr
        )

    with pytest.raises(ValueError, match="finite"):
        inspect_dataset_profile(
            epoch_days=days,
            active_counts_by_day=counts,
            d_in=8,
            mean_pairwise_corr=float("nan"),
        )

    # Bool injection inside nested list
    with pytest.raises(InvalidDatasetProfileError, match="boolean"):
        inspect_dataset_profile(
            epoch_days=days,
            active_counts_by_day=counts,
            d_in=2,
            train_feature_sample=[[1.0, True], [2.0, 3.0]],
        )

    # Sub-FP32 float16 feature sample rejected
    with pytest.raises(PrecisionPolicyViolationError, match="PRECISION_POLICY"):
        inspect_dataset_profile(
            epoch_days=days,
            active_counts_by_day=counts,
            d_in=8,
            train_feature_sample=np.ones((10, 8), dtype=np.float16),
        )

    # Unsorted / duplicate epoch_days rejected
    dup_days = days.copy()
    dup_days[5] = dup_days[4]
    with pytest.raises(InvalidDatasetProfileError, match="strictly increasing"):
        inspect_dataset_profile(epoch_days=dup_days, active_counts_by_day=counts, d_in=64)


def test_fail_closed_cross_family_precision_vram_overflow_and_bad_heads() -> None:
    prof = _build_canonical_dataset_profiles()["US_Top256"]

    # Cross-family / OMNI / unknown family (#419)
    for bad_fam in ("F1+F2", "OMNI_5FAM", "F5_F3", "ALL", "F6", "F1 ", 1):
        with pytest.raises(CrossFamilyMixingError):
            solve_family_autosize_plan(prof, bad_fam, "G4_96G", "sft_supervised")  # type: ignore[arg-type]

    # Non-strict-FP32 policies
    for bad_pol in ("bf16", "fp16", "fp8", "tf32", "mixed_fp16"):
        with pytest.raises(PrecisionPolicyViolationError):
            solve_family_autosize_plan(
                prof, "F1", "G4_96G", "sft_supervised", precision_policy=bad_pol
            )
    with pytest.raises(PrecisionPolicyViolationError):
        solve_family_autosize_plan(prof, "F1", "G4_96G", "sft_supervised", allow_tf32=True)
    with pytest.raises(PrecisionPolicyViolationError):
        solve_family_autosize_plan(prof, "F1", "G4_96G", "sft_supervised", autocast_enabled=True)
    with pytest.raises(PrecisionPolicyViolationError):
        solve_family_autosize_plan(prof, "F1", "G4_96G", "sft_supervised", use_bf16_ns=True)

    # Non-power-of-2 heads & indivisible layout
    for bad_h in (3, 5, 6, 12):
        with pytest.raises(InvalidArchitectureConstraintError, match="NON_POWER_OF_TWO"):
            solve_family_autosize_plan(
                prof, "F1", "G4_96G", "sft_supervised", override_width=192, override_heads=bad_h
            )
    with pytest.raises(InvalidArchitectureConstraintError, match="HEAD_DIM_OUT_OF_RANGE"):
        solve_family_autosize_plan(
            prof, "F1", "G4_96G", "sft_supervised", override_width=64, override_heads=8
        )

    # Hopper H100 / sm_90 rejected
    with pytest.raises(InvalidArchitectureConstraintError, match="HOPPER"):
        solve_family_autosize_plan(prof, "F1", "H100_80G", "sft_supervised")

    # Impossible tiny VRAM cap overflow -> fail-closed VRAMBudgetInfeasibleError
    tiny_hw = HardwareProfile(
        profile_id="TINY_TEST_GPU",
        device_name="Adversarial Tiny GPU",
        arch="sm_120",
        num_gpus=1,
        total_vram_gib=0.20,
        hard_vram_cap_gib=0.15,
        per_gpu_hard_vram_cap_gib=0.15,
        sms_per_gpu=4,
        l2_cache_mib=4,
        smem_bytes_per_cta=98_304,
        fp32_tflops_per_gpu=2.0,
        bandwidth_gbs_per_gpu=64.0,
        pcie_h2d_gbs=8.0,
        cuda_ctx_mib=416.0,
        supports_cuda_mps=False,
        max_mps_workers_per_gpu=1,
        max_interleaved_lanes=1,
        is_unified_memory=False,
        host_ram_gib=4.0,
    )
    with pytest.raises(VRAMBudgetInfeasibleError, match="VRAM_BUDGET_INFEASIBLE"):
        solve_family_autosize_plan(prof, "F4", tiny_hw, "sft_supervised")

    # Massive forced override on RTX5050_8G -> fail-closed VRAMBudgetInfeasibleError
    with pytest.raises(VRAMBudgetInfeasibleError, match="VRAM_BUDGET_INFEASIBLE"):
        solve_family_autosize_plan(
            prof, "F5", "RTX5050_8G", "sft_supervised", override_width=1024, override_depth=8
        )


def test_mps_clamping_records_mitigation_and_respects_90pct_cap() -> None:
    prof_15k = _build_canonical_dataset_profiles()["US_Full15000_DS1_DS2"]
    plan = solve_family_autosize_plan(
        prof_15k,
        "F4",
        "G4_96G",
        "sft_supervised",
        override_width=768,
        override_depth=4,
        requested_mps_workers=8,
    )
    assert plan.vram_budget.within_90pct_safety_cap is True
    assert plan.vram_budget.packed_per_gpu_peak_vram_gib <= 0.90 * 84.0
    assert 1 <= plan.mps_workers_per_gpu <= 8
    assert autosizer.SCHEMA_VERSION == plan.schema_version


def test_exemption_collision_guard_kills_bare_gate_and_tabm() -> None:
    for bad_tok in ("gate", "tabm", "w_gate"):
        bad_grp = autosizer.OptimizerGroupSpec(
            group_name="bad_group",
            optimizer="adamw",
            lr=1e-4,
            weight_decay=0.0,
            cautious_weight_decay=False,
            lr_multiplier_vs_base=1.0,
            param_match_tokens=(bad_tok,),
            rationale="adversarial collision test",
        )
        with pytest.raises(InvalidArchitectureConstraintError, match="COLLISION"):
            autosizer._verify_exemption_token_hygiene((bad_grp,))


def test_forged_profiles_corrupt_hardware_and_bad_corr_spectra_fail_closed() -> None:
    legit = _build_canonical_dataset_profiles()["US_Top256"]

    # Forged Mode B / EVAL / non-monotone / mismatched era sums
    with pytest.raises(AutoSizeSealViolationError, match="MODE_B"):
        solve_family_autosize_plan(replace(legit, train_end_day=MODE_B_EPOCH_DAY), "F1", "G4_96G")
    with pytest.raises(AutoSizeSealViolationError, match="EVAL_DISCOVERY"):
        solve_family_autosize_plan(
            replace(legit, train_end_day=DISCOVERY_MAX_EPOCH_DAY + 1), "F1", "G4_96G"
        )
    with pytest.raises(InvalidDatasetProfileError, match="Non-monotone"):
        solve_family_autosize_plan(
            replace(legit, n_active_p50=300.0, n_active_p95=256.0), "F1", "G4_96G"
        )
    with pytest.raises(InvalidDatasetProfileError, match="Era session sum"):
        solve_family_autosize_plan(replace(legit, ds1_sessions=10), "F1", "G4_96G")

    # Corrupt HardwareProfile fields
    g4 = get_hardware_profile("G4_96G")
    with pytest.raises(ValueError, match="finite"):
        solve_family_autosize_plan(legit, "F1", replace(g4, hard_vram_cap_gib=float("nan")))
    with pytest.raises(InvalidArchitectureConstraintError, match="cannot exceed"):
        solve_family_autosize_plan(legit, "F1", replace(g4, hard_vram_cap_gib=120.0))
    with pytest.raises(InvalidArchitectureConstraintError, match="NON_BLACKWELL"):
        solve_family_autosize_plan(legit, "F1", replace(g4, arch="sm_90"))
    with pytest.raises(InvalidArchitectureConstraintError, match="num_gpus=1 only"):
        solve_family_autosize_plan(
            legit, "F1", replace(g4, is_unified_memory=True, num_gpus=2, hard_vram_cap_gib=84.0)
        )

    # Windows uppercase backslash scaler_train.json + asymmetric / non-PSD corr matrices
    days = _make_clean_days(40, end_day=17000)
    counts = np.full(40, 64, dtype=np.int64)
    with pytest.raises(AutoSizeSealViolationError, match="FORBIDDEN_SOURCE"):
        inspect_dataset_profile(
            epoch_days=days,
            active_counts_by_day=counts,
            d_in=16,
            source_names=[r"C:\data\SCALER_TRAIN.JSON"],
        )
    asym = np.array([[1.0, 0.5], [0.1, 1.0]], dtype=np.float64)
    with pytest.raises(InvalidDatasetProfileError, match="symmetric"):
        inspect_dataset_profile(
            epoch_days=days, active_counts_by_day=counts, d_in=16, cs_corr_matrix=asym
        )
    non_psd = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64)
    with pytest.raises(InvalidDatasetProfileError, match="not PSD"):
        inspect_dataset_profile(
            epoch_days=days, active_counts_by_day=counts, d_in=16, cs_corr_matrix=non_psd
        )


def test_round2_carbon_and_neon_regression_and_mutation_kill_gates() -> None:
    """Close ALL #837 P0-01..04/P1-05..06 + #841 P0-01..05/P1-01 + M12/M13/M19 mutation gaps."""

    # 1. #837 P0-02 + #841 P0-05: Causal truncation slices train_feature_sample & rejects leaks
    days_all = _make_clean_days(120, end_day=17500)
    counts_all = np.full(120, 64, dtype=np.int64)
    cutoff = int(days_all[99])
    rng = np.random.default_rng(7)
    x_train = rng.standard_normal((100, 16))
    # Poison post-cutoff rows with extreme rank-1 spikes that would collapse rank if leaked!
    x_post_poison = np.ones((20, 16), dtype=np.float64) * 1e6
    x_all = np.vstack([x_train, x_post_poison])
    p_ref = inspect_dataset_profile(
        epoch_days=days_all[:100],
        active_counts_by_day=counts_all[:100],
        d_in=16,
        train_end_day=cutoff,
        train_feature_sample=x_train,
    )
    p_trunc = inspect_dataset_profile(
        epoch_days=days_all,
        active_counts_by_day=counts_all,
        d_in=16,
        train_end_day=cutoff,
        allow_causal_truncation=True,
        train_feature_sample=x_all,
    )
    assert p_trunc.feature_rank_proxy == p_ref.feature_rank_proxy
    assert p_trunc.profile_sha256 == p_ref.profile_sha256

    # Mismatched row count or unindexed cs_corr_matrix/cs_eigenvalues under truncation fails closed
    with pytest.raises(AutoSizeSealViolationError, match="CAUSAL_TRAIN_PEEK"):
        inspect_dataset_profile(
            epoch_days=days_all,
            active_counts_by_day=counts_all,
            d_in=16,
            train_end_day=cutoff,
            allow_causal_truncation=True,
            train_feature_sample=x_train[:50],
        )
    with pytest.raises(AutoSizeSealViolationError, match="CAUSAL_TRAIN_PEEK"):
        inspect_dataset_profile(
            epoch_days=days_all,
            active_counts_by_day=counts_all,
            d_in=16,
            train_end_day=cutoff,
            allow_causal_truncation=True,
            cs_corr_matrix=np.eye(8, dtype=np.float64),
        )

    # Pre-materialization seal order: poison counts never fault before MODE_B / EVAL / Reserve seal
    class _PoisonCounts:
        def __array__(self, *args: object, **kwargs: object) -> np.ndarray:
            raise AssertionError("POISON_MATERIALIZED_BEFORE_SEAL")

    with pytest.raises(AutoSizeSealViolationError, match="MODE_B"):
        inspect_dataset_profile(
            epoch_days=np.array([17000, MODE_B_EPOCH_DAY], dtype=np.int64),
            active_counts_by_day=_PoisonCounts(),  # type: ignore[arg-type]
            d_in=16,
        )
    with pytest.raises(AutoSizeSealViolationError, match="EVAL_DISCOVERY"):
        inspect_dataset_profile(
            epoch_days=_PoisonCounts(),  # type: ignore[arg-type]
            active_counts_by_day=_PoisonCounts(),  # type: ignore[arg-type]
            d_in=16,
            train_end_day=DISCOVERY_MAX_EPOCH_DAY + 1,
        )

    # 2. #837 P0-01 + #841 P0-01: bare tokens rejected & F2 _SpectralLinear param-path routing
    for bad_tok in ("bias", "r1", "r2", "b1", "b2"):
        bad_g = autosizer.OptimizerGroupSpec(
            group_name="bad_tok_grp",
            optimizer="adamw",
            lr=1e-4,
            weight_decay=0.0,
            cautious_weight_decay=False,
            lr_multiplier_vs_base=1.0,
            param_match_tokens=(bad_tok,),
            rationale="kill unanchored collision",
        )
        with pytest.raises(InvalidArchitectureConstraintError, match="COLLISION"):
            autosizer._verify_exemption_token_hygiene((bad_g,))

    legit = _build_canonical_dataset_profiles()["US_Top256"]
    pl_f2 = solve_family_autosize_plan(legit, "F2", "G4_96G", "sft_supervised")
    f2_g1 = next(g for g in pl_f2.optimizer_groups if g.group_name == "f2_group1_muon_hidden_2d")
    f2_g2 = next(
        g
        for g in pl_f2.optimizer_groups
        if g.group_name == "f2_group2_adamw_no_decay_sphere_spectral_zero_init"
    )
    for spec_name in ("pc_trunk.w_td.weight", "pc_trunk.w_h.weight"):
        assert any(tok in spec_name for tok in f2_g2.param_match_tokens)
        assert not any(tok in spec_name for tok in f2_g1.param_match_tokens)

    # 3. #841 P0-03: Tampered DatasetProfile (negative era counts, stale sha, huge n_max)
    with pytest.raises(ValueError, match="pre2006_ds2_sessions"):
        solve_family_autosize_plan(
            replace(legit, pre2006_ds2_sessions=-50, post2009_ds2_sessions=1814), "F1", "G4_96G"
        )
    with pytest.raises(InvalidDatasetProfileError, match="Chronological era violation"):
        solve_family_autosize_plan(
            replace(legit, ds1_sessions=500, ds2_sessions=1264), "F1", "G4_96G"
        )
    with pytest.raises(ValueError, match="n_active_max"):
        solve_family_autosize_plan(replace(legit, n_active_max=10_000_000), "F1", "G4_96G")
    with pytest.raises(InvalidDatasetProfileError, match="PROFILE_SHA256_TAMPER"):
        solve_family_autosize_plan(
            replace(legit, profile_sha256="forged_not_a_hash"), "F1", "G4_96G"
        )
    with pytest.raises(InvalidDatasetProfileError, match="PROFILE_SHA256_TAMPER"):
        solve_family_autosize_plan(
            replace(legit, n_eff_total=legit.n_eff_total + 10.0), "F1", "G4_96G"
        )

    # 4. #841 P0-04: mem_table_cap >= n_active_max even when n_max > market_universe_cap
    d_big = _make_clean_days(100, end_day=17000)
    p_cry_big = inspect_dataset_profile(
        epoch_days=d_big,
        active_counts_by_day=np.full(100, 2000, dtype=np.int64),
        d_in=80,
        market="CRYPTO",
    )
    pl_cry = solve_family_autosize_plan(p_cry_big, "F1", "G4_96G", "sft_supervised")
    assert pl_cry.family_structural_params["mem_table_cap"] >= 2000

    # 5. #841 P1-01: 1e308 feature matrix overflow safety, unit-diag corr check, override_heads
    p_huge = inspect_dataset_profile(
        epoch_days=d_big,
        active_counts_by_day=np.full(100, 64, dtype=np.int64),
        d_in=8,
        train_feature_sample=np.full((10, 8), 1e308, dtype=np.float64),
    )
    assert p_huge.feature_rank_proxy == pytest.approx(1.0)
    with pytest.raises(InvalidDatasetProfileError, match="unit diagonal"):
        inspect_dataset_profile(
            epoch_days=d_big,
            active_counts_by_day=np.full(100, 64, dtype=np.int64),
            d_in=8,
            cs_corr_matrix=np.diag([1.0, 100.0]),
        )
    with pytest.raises(InvalidDatasetProfileError, match="non-empty"):
        inspect_dataset_profile(
            epoch_days=d_big,
            active_counts_by_day=np.full(100, 64, dtype=np.int64),
            d_in=8,
            source_names=["   "],
        )
    # override_heads preserved when compatible, or relaxation logged when incompatible
    prof_15k = _build_canonical_dataset_profiles()["US_Full15000_DS1_DS2"]
    pl_ovh = solve_family_autosize_plan(
        prof_15k, "F3", "RTX5050_8G", "sft_supervised", override_heads=16
    )
    if pl_ovh.width_d % 16 == 0 and 16 <= (pl_ovh.width_d // 16) <= 128:
        assert pl_ovh.num_heads == 16
    else:
        assert any(
            m.startswith("override_heads_relaxed:16->")
            for m in pl_ovh.diagnostics["mitigations_applied"]
        )

    # 6. Kill M13 (breadth cap 2.25x at rho=0.0, N=15,000) & M19 (F2 54 MiB cap at N=250k/400k)
    p_rho0 = inspect_dataset_profile(
        epoch_days=d_big,
        active_counts_by_day=np.full(100, 15_000, dtype=np.int64),
        d_in=64,
        market="US",
        mean_pairwise_corr=0.0,
    )
    pl_m13 = solve_family_autosize_plan(p_rho0, "F1", "G4_96G", "sft_supervised")
    assert pl_m13.s_sde_breadth_factor == pytest.approx(FINANCIAL_BREADTH_LR_MAX_CAP, abs=1e-12)

    p_250k = inspect_dataset_profile(
        epoch_days=d_big,
        active_counts_by_day=np.full(100, 250_000, dtype=np.int64),
        d_in=64,
        market="US",
    )
    pl_m19_sft = solve_family_autosize_plan(
        p_250k, "F2", "G4_96G", "sft_supervised", override_width=256, override_depth=2
    )
    assert pl_m19_sft.family_structural_params["k_rmt"] <= 18
    assert pl_m19_sft.family_structural_params["li_rmt_est_vram_mib"] <= 54.0

    p_400k = inspect_dataset_profile(
        epoch_days=d_big,
        active_counts_by_day=np.full(100, 400_000, dtype=np.int64),
        d_in=64,
        market="US",
    )
    pl_m19_cal = solve_family_autosize_plan(
        p_400k, "F2", "G4_96G", "posttrain_cal", override_width=512, override_depth=2
    )
    assert pl_m19_cal.family_structural_params["k_rmt"] <= 12
    assert pl_m19_cal.family_structural_params["li_rmt_est_vram_mib"] <= 54.0


def test_astra_turn06a_as6_01_to_10_complete_closures() -> None:
    """Verify ALL 10/10 Codex Astra Team #1 (#859/#866) AS6-01..10 gates."""
    # AS6-01: Live mars-g4-1 & strict 5,400 MiB RTX 5050 constants + 28 B/p SF-Muon+BEMA
    hw_5050 = get_hardware_profile("RTX5050_8G")
    hw_g4 = get_hardware_profile("G4_96G")
    assert hw_5050.hard_vram_cap_gib == pytest.approx(5400.0 / 1024.0, rel=1e-12)
    assert hw_g4.fp32_tflops_per_gpu == pytest.approx(75.26, rel=1e-12)
    assert hw_g4.bandwidth_gbs_per_gpu == pytest.approx(1453.7, rel=1e-12)
    assert hw_g4.pcie_h2d_gbs == pytest.approx(56.6, rel=1e-12)
    assert hw_g4.hard_vram_cap_gib == pytest.approx(86_016.0 / 1024.0, rel=1e-12)

    profiles = _build_canonical_dataset_profiles()
    pl_f1 = solve_family_autosize_plan(profiles["US_Top64"], "F1", hw_g4, "sft_supervised")
    assert pl_f1.diagnostics["vram_certification"]["fp32_optimizer_bytes_per_trainable_param"] == 28

    # AS6-02: Pure a-priori structural defaults (zero DEV-derived correlation)
    assert autosizer.MARKET_DEFAULT_MEAN_CORR["US"] == pytest.approx(1.0 / 32.0, rel=1e-12)

    # AS6-03: O(NK+K^2) factor model at N=15,000 & 30x PR vs mean_estimation_breadth separation
    d_100 = _make_clean_days(100, end_day=17000)
    p_eq15k = inspect_dataset_profile(
        epoch_days=d_100,
        active_counts_by_day=np.full(100, 15_000, dtype=np.int64),
        d_in=64,
        market="US",
        mean_pairwise_corr=1.0 / 32.0,
    )
    assert p_eq15k.cs_eff_breadth == pytest.approx(31.934003, rel=1e-5)
    assert p_eq15k.cs_participation_ratio == pytest.approx(958.621981, rel=1e-5)
    assert p_eq15k.cs_participation_ratio > 25.0 * p_eq15k.cs_eff_breadth

    # O(NK) factor loadings match exact equicorrelation at N=15,000 with ZERO [N,N] allocation!
    b_fac = np.full((15_000, 1), math.sqrt(1.0 / 32.0), dtype=np.float64)
    d_idio = np.full(15_000, 1.0 - (1.0 / 32.0), dtype=np.float64)
    p_fac15k = inspect_dataset_profile(
        epoch_days=d_100,
        active_counts_by_day=np.full(100, 15_000, dtype=np.int64),
        d_in=64,
        market="US",
        cs_factor_loadings=b_fac,
        cs_idio_variances=d_idio,
    )
    assert p_fac15k.cs_eff_breadth == pytest.approx(p_eq15k.cs_eff_breadth, rel=1e-9)
    assert p_fac15k.cs_participation_ratio == pytest.approx(
        p_eq15k.cs_participation_ratio, rel=1e-9
    )
    # Dense [N,N] > MAX_DENSE_CORR_DIM fails closed!
    with pytest.raises(InvalidDatasetProfileError, match="DENSE_CORR_MATRIX_TOO_LARGE"):
        inspect_dataset_profile(
            epoch_days=d_100,
            active_counts_by_day=np.full(100, 300, dtype=np.int64),
            d_in=64,
            cs_corr_matrix=np.eye(MAX_DENSE_CORR_DIM + 1, dtype=np.float64),
        )

    # AS6-04: Unverified n_eff_total=1e20 fails closed
    with pytest.raises((ValueError, InvalidDatasetProfileError)):
        solve_family_autosize_plan(replace(profiles["US_Top64"], n_eff_total=1e20), "F1", hw_g4)

    # AS6-05: Dormant baseline routed experts subtracted in F3 & F5 even when E == 4, top_k == 2
    for sparse_fam in ("F3", "F5"):
        pl_sp = solve_family_autosize_plan(
            profiles["US_Top64"], sparse_fam, hw_g4, "sft_supervised"
        )
        assert pl_sp.active_params < pl_sp.total_params

    # AS6-06: Exact cross-multiplied capacity (0 forced D=128 override) & small dataset -> D=64
    for fam in CANONICAL_FIVE_FAMILIES:
        pl64 = solve_family_autosize_plan(profiles["US_Top64"], fam, hw_g4, "sft_supervised")
        dof_d = pl64.diagnostics["dof_capacity_derivation"]
        assert dof_d["forced_min_width_override"] is False
        assert pl64.active_params <= dof_d["target_active_params"]
        assert pl64.width_d == 128
    p_tiny = inspect_dataset_profile(
        epoch_days=_make_clean_days(50, end_day=17000),
        active_counts_by_day=np.full(50, 16, dtype=np.int64),
        d_in=32,
        market="US",
    )
    assert solve_family_autosize_plan(p_tiny, "F1", hw_g4, "sft_supervised").width_d == 64

    # AS6-07 & AS6-08: Explicit role registry (INV-156) + exact single-owner 5x Muon LR (INV-157)
    assert route_parameter_by_role("hidden_dense", ndim=2, shape=(128, 128)) == "sf_muon"
    assert route_parameter_by_role("hidden_dense", ndim=1, shape=(128,)) == "adamw"
    assert (
        route_parameter_by_role("hidden_dense", ndim=2, shape=(128, 128), is_sphere_manifold=True)
        == "adamw"
    )
    assert route_parameter_by_role("tabm_r", ndim=2, shape=(8, 128)) == "adamw"
    assert route_parameter_by_role("spectral", ndim=2, shape=(128, 128)) == "adamw"
    assert (
        route_parameter_by_role("hidden_dense", ndim=2, shape=(128, 128), requires_grad=False)
        == "frozen"
    )
    with pytest.raises(InvalidArchitectureConstraintError, match="NONTRAINABLE_STATE"):
        route_parameter_by_role("rls_stat", ndim=2, shape=(32, 32))
    with pytest.raises(InvalidArchitectureConstraintError, match="UNREGISTERED_PARAMETER_ROLE"):
        route_parameter_by_role("mystery_role", ndim=2, shape=(128, 128))

    manifest = [
        {"name": "trunk.w_up", "role": "hidden_dense", "ndim": 2, "shape": (256, 128)},
        {"name": "trunk.norm", "role": "norm", "ndim": 1, "shape": (128,)},
        {"name": "f5.r1", "role": "tabm_r", "ndim": 2, "shape": (8, 128)},
        {
            "name": "frozen.emb",
            "role": "embedding",
            "ndim": 2,
            "shape": (16, 128),
            "requires_grad": False,
        },
    ]
    for fam in CANONICAL_FIVE_FAMILIES:
        pl = solve_family_autosize_plan(profiles["US_Top256"], fam, hw_g4, "sft_supervised")
        res = verify_parameter_role_partition(manifest, pl)
        assert res["inv_156_pass"] is True
        assert res["inv_157_pass"] is True
        assert pl.muon_hidden_lr == pytest.approx(5.0 * pl.adamw_hidden_lr, rel=1e-12)
        assert pl.muon_lr_scale == pytest.approx(1.0, rel=1e-12)
        assert pl.muon_hidden_lr * pl.muon_weight_decay == pytest.approx(
            pl.adamw_hidden_lr * pl.adamw_weight_decay, rel=1e-12
        )

    # AS6-09: Non-MPS multi-lane VRAM reflected in packed budget + heterogeneous GPU wave packing
    pl_5050_64 = solve_family_autosize_plan(profiles["US_Top64"], "F1", hw_5050, "sft_supervised")
    if pl_5050_64.recommended_interleaved_lanes > 1:
        assert (
            pl_5050_64.vram_budget.packed_per_gpu_peak_vram_gib
            > pl_5050_64.vram_budget.single_worker_peak_vram_gib
        )
        assert pl_5050_64.vram_budget.packed_per_gpu_peak_vram_gib <= 4860.0 / 1024.0

    # Heterogeneous packing on 1x G4: N=1024 fits 5/5 in 1 wave; N=15k splits across waves cleanly!
    plans_1k = [
        solve_family_autosize_plan(profiles["US_Top1024"], fam, hw_g4, "sft_supervised")
        for fam in CANONICAL_FIVE_FAMILIES
    ]
    sched_1k = plan_heterogeneous_gpu_waves(plans_1k, hw_g4)
    assert sched_1k["fits_single_gpu"] is True
    assert sched_1k["num_waves"] == 1
    assert sched_1k["all_waves_within_90pct_cap"] is True

    plans_15k_2x = [
        solve_family_autosize_plan(
            profiles["US_Full15000_DS1_DS2"], fam, "2xG4_192G", "sft_supervised"
        )
        for fam in CANONICAL_FIVE_FAMILIES
    ]
    sched_15k_2x = plan_heterogeneous_gpu_waves(plans_15k_2x, "2xG4_192G")
    assert sched_15k_2x["all_waves_within_90pct_cap"] is True
    packed_fams = {f for w in sched_15k_2x["waves"] for g in w["gpus"] for f in g["families"]}
    assert packed_fams == set(CANONICAL_FIVE_FAMILIES)

    # AS6-10: OFF plan_sha256 sensitive to muon_momentum, cautious_weight_decay & muon_lr_scale
    off1 = solve_family_autosize_plan(
        profiles["US_Top256"],
        "F2",
        hw_g4,
        "sft_supervised",
        enabled=False,
        baseline_config={
            "muon_momentum": 0.90,
            "cautious_weight_decay": False,
            "muon_lr_scale": 1.0,
        },
    )
    off2 = solve_family_autosize_plan(
        profiles["US_Top256"],
        "F2",
        hw_g4,
        "sft_supervised",
        enabled=False,
        baseline_config={
            "muon_momentum": 0.95,
            "cautious_weight_decay": True,
            "muon_lr_scale": 1.0,
        },
    )
    assert off1.plan_sha256 != off2.plan_sha256


def test_astra_turn06b_t6b_a_p0_01_to_06_kills() -> None:
    """Close ALL 6/6 Codex Astra Team #1 Turn 06B (#921) P0s (T6B-A-P0-01..06) + P1 hex digest."""
    d_8 = _make_clean_days(8, end_day=17000)
    c_8 = np.full(8, 64, dtype=np.int64)

    # T6B-A-P0-01: Broadcast (15000, 15000) dense corr fails preflight BEFORE contiguous allocation!
    r_bcast = np.broadcast_to(np.float64(1.0), (15_000, 15_000))
    with pytest.raises(InvalidDatasetProfileError, match="DENSE_CORR_MATRIX_TOO_LARGE"):
        inspect_dataset_profile(
            epoch_days=d_8, active_counts_by_day=c_8, d_in=16, cs_corr_matrix=r_bcast
        )

    # T6B-A-P0-02a: Unconditional discovery & reserve seals (False flags fail closed!)
    with pytest.raises(AutoSizeSealViolationError, match="DISCOVERY_SEALS_REQUIRED"):
        inspect_dataset_profile(
            epoch_days=np.array([17000, DISCOVERY_MAX_EPOCH_DAY + 1], dtype=np.int64),
            active_counts_by_day=np.array([64, 64], dtype=np.int64),
            d_in=16,
            enforce_discovery_seal=False,
        )
    with pytest.raises(AutoSizeSealViolationError, match="DISCOVERY_SEALS_REQUIRED"):
        inspect_dataset_profile(
            epoch_days=np.array([12000, 14000], dtype=np.int64),
            active_counts_by_day=np.array([64, 64], dtype=np.int64),
            d_in=16,
            forbid_reserve=False,
        )
    legit = _build_canonical_dataset_profiles()["US_Top64"]
    with pytest.raises(AutoSizeSealViolationError, match="DISCOVERY_SEALS_REQUIRED"):
        solve_family_autosize_plan(replace(legit, enforce_discovery_seal=False), "F1", "G4_96G")
    with pytest.raises(AutoSizeSealViolationError, match="DISCOVERY_SEALS_REQUIRED"):
        solve_family_autosize_plan(replace(legit, forbid_reserve=False), "F1", "G4_96G")

    # T6B-A-P0-02b: Discarded future suffix NaN/Inf NEVER touches/rejects clean causal prefix!
    rng = np.random.default_rng(19)
    x_pref = rng.standard_normal((6, 8))
    x_clean_full = np.vstack([x_pref, np.ones((2, 8), dtype=np.float64)])
    x_nan_suffix = np.vstack([x_pref, np.full((2, 8), float("nan"), dtype=np.float64)])
    cutoff_6 = int(d_8[5])
    p_clean = inspect_dataset_profile(
        epoch_days=d_8,
        active_counts_by_day=c_8,
        d_in=8,
        train_end_day=cutoff_6,
        allow_causal_truncation=True,
        train_feature_sample=x_clean_full,
    )
    p_nan_suf = inspect_dataset_profile(
        epoch_days=d_8,
        active_counts_by_day=c_8,
        d_in=8,
        train_end_day=cutoff_6,
        allow_causal_truncation=True,
        train_feature_sample=x_nan_suffix,
    )
    assert p_clean.profile_sha256 == p_nan_suf.profile_sha256
    assert p_clean == p_nan_suf

    # Poison counts sequence NEVER accessed when ordinary post-train peek fails closed!
    class _PoisonSeq:
        def __array__(self, *args: object, **kwargs: object) -> np.ndarray:
            raise AssertionError("COUNTS_TOUCHED_BEFORE_CAUSAL_PEEK_CHECK")

    with pytest.raises(AutoSizeSealViolationError, match="CAUSAL_TRAIN_PEEK"):
        inspect_dataset_profile(
            epoch_days=d_8,
            active_counts_by_day=_PoisonSeq(),  # type: ignore[arg-type]
            d_in=8,
            train_end_day=cutoff_6,
            allow_causal_truncation=False,
        )

    # T6B-A-P0-03: Tiny dataset exceeding D=64 budget explicitly sets capacity_feasible=False!
    p_tiny = inspect_dataset_profile(
        epoch_days=_make_clean_days(50, end_day=17000),
        active_counts_by_day=np.full(50, 16, dtype=np.int64),
        d_in=32,
        market="US",
    )
    for fam in CANONICAL_FIVE_FAMILIES:
        pl_tiny = solve_family_autosize_plan(p_tiny, fam, "G4_96G", "sft_supervised")
        dof_d = pl_tiny.diagnostics["dof_capacity_derivation"]
        assert pl_tiny.width_d == 64
        assert pl_tiny.active_params > dof_d["target_active_params"]
        assert dof_d["capacity_feasible"] is False
        assert dof_d["auto_promotion_allowed"] is False
        assert dof_d["minimum_candidate_exceeds_target"] is True

    # T6B-A-P0-04: Unknown role fails closed even on scalar/(128,)/(5,1)/sphere + duplicate ID!
    for nd, sh, sph in (
        (0, (), False),
        (1, (128,), False),
        (2, (5, 1), False),
        (2, (128, 128), True),
    ):
        with pytest.raises(InvalidArchitectureConstraintError, match="UNREGISTERED_PARAMETER_ROLE"):
            route_parameter_by_role("bogus_role", ndim=nd, shape=sh, is_sphere_manifold=sph)

    pl_f2 = solve_family_autosize_plan(legit, "F2", "G4_96G", "sft_supervised")
    dup_id_manifest = [
        {"name": "w_a", "param_id": 1001, "role": "hidden_dense", "ndim": 2, "shape": (64, 64)},
        {"name": "w_b", "param_id": 1001, "role": "norm", "ndim": 1, "shape": (64,)},
    ]
    with pytest.raises(InvalidArchitectureConstraintError, match="DUPLICATE_PARAM_IDENTITY"):
        verify_parameter_role_partition(dup_id_manifest, pl_f2)

    valid_m = [
        {"name": "w_a", "param_id": 1, "role": "hidden_dense", "ndim": 2, "shape": (64, 64)},
        {"name": "n_a", "param_id": 2, "role": "norm", "ndim": 1, "shape": (64,)},
    ]
    # Corrupted muon_weight_decay, muon_hidden_lr, or modular_duality_lr_compensation fails closed!
    with pytest.raises(InvalidArchitectureConstraintError, match="INV157_BREACH"):
        verify_parameter_role_partition(valid_m, replace(pl_f2, muon_weight_decay=0.09))
    with pytest.raises(InvalidArchitectureConstraintError, match="INV157_BREACH"):
        verify_parameter_role_partition(valid_m, replace(pl_f2, muon_hidden_lr=1e-4))
    with pytest.raises(InvalidArchitectureConstraintError, match="INV157_BREACH"):
        verify_parameter_role_partition(
            valid_m, replace(pl_f2, modular_duality_lr_compensation=2.0)
        )

    # T6B-A-P0-05: Exact Turn 06B reproducer (N=324, T=723, F4, RTX5050_8G) admits <= 2 lanes!
    p_324 = inspect_dataset_profile(
        epoch_days=np.arange(16000, 16723, dtype=np.int64),
        active_counts_by_day=np.full(723, 324, dtype=np.int64),
        d_in=169,
    )
    pl_324 = solve_family_autosize_plan(p_324, "F4", "RTX5050_8G")
    assert pl_324.recommended_interleaved_lanes <= 2
    assert pl_324.vram_budget.packed_per_gpu_peak_vram_gib <= 4860.0 / 1024.0
    assert pl_324.vram_budget.vram_utilization_vs_hard_cap <= 0.90

    # T6B-A-P0-06: Complete lossless OFF passthrough (ns_steps, polar, bema, wsd_min, 1-ULP, cwd)
    off_base = solve_family_autosize_plan(
        legit,
        "F2",
        "G4_96G",
        "sft_supervised",
        enabled=False,
        baseline_config={
            "ns_steps": 7,
            "use_polar_express": False,
            "use_bema": True,
            "wsd_min_lr_ratio": 0.1,
            "muon_momentum": 0.9,
            "cautious_weight_decay": False,
        },
    )
    assert off_base.ns_steps == 7
    assert off_base.use_polar_express is False
    assert off_base.use_bema is True
    assert off_base.wsd_min_lr_ratio == pytest.approx(0.1)
    assert all(g.cautious_weight_decay is False for g in off_base.optimizer_groups)

    # 1-ULP float shift produces distinct OFF plan_sha256!
    off_ulp = solve_family_autosize_plan(
        legit,
        "F2",
        "G4_96G",
        "sft_supervised",
        enabled=False,
        baseline_config={
            "ns_steps": 7,
            "use_polar_express": False,
            "use_bema": True,
            "wsd_min_lr_ratio": 0.1,
            "muon_momentum": math.nextafter(0.9, math.inf),
            "cautious_weight_decay": False,
        },
    )
    assert off_ulp.plan_sha256 != off_base.plan_sha256

    # Unsupported baseline key fails closed!
    with pytest.raises(InvalidArchitectureConstraintError, match="UNSUPPORTED_OFF_BASELINE_KEYS"):
        solve_family_autosize_plan(
            legit, "F2", "G4_96G", "sft_supervised", enabled=False, baseline_config={"bogus_k": 1}
        )

    # P1 lossless float.hex() profile digest catches 1-ULP profile tamper!
    with pytest.raises(InvalidDatasetProfileError, match="PROFILE_SHA256_TAMPER"):
        solve_family_autosize_plan(
            replace(legit, n_eff_total=math.nextafter(legit.n_eff_total, math.inf)),
            "F1",
            "G4_96G",
        )


def test_astra_turn06c_t6c_a_p0_01_02_kills() -> None:
    """Close BOTH Astra Turn 06C (#975/#978) P0s (T6C-A-P0-01/02) + 1-ULP INV-157 & sources."""
    d_8 = _make_clean_days(8, end_day=17000)
    c_8 = np.full(8, 64, dtype=np.int64)

    # T6C-A-P0-01: Factor loadings / idio / eigenvalues / ragged dense corr fail BEFORE FP64 copy!
    fp64_calls: list[str] = []
    orig_fp64 = autosizer._as_strict_fp64_nd

    def _spy_fp64(arr: object, name: str, *, expected_ndim: int) -> np.ndarray:
        fp64_calls.append(name)
        return orig_fp64(arr, name, expected_ndim=expected_ndim)

    autosizer._as_strict_fp64_nd = _spy_fp64  # type: ignore[assignment]
    try:
        # Exact Turn 06C reproducer: broadcast (15000, 15000) factor loadings -> 0 allocation!
        b_huge = np.broadcast_to(np.float64(1.0), (15_000, 15_000))
        d_huge = np.ones(15_000, dtype=np.float64)
        with pytest.raises(InvalidDatasetProfileError, match="INVALID_FACTOR_LOADING_SHAPE"):
            inspect_dataset_profile(
                epoch_days=d_8,
                active_counts_by_day=c_8,
                d_in=16,
                cs_factor_loadings=b_huge,
                cs_idio_variances=d_huge,
            )
        assert fp64_calls == []

        # Oversized N > MAX_ASSETS broadcast -> 0 allocation!
        b_n_over = np.broadcast_to(np.float64(1.0), (MAX_ASSETS + 1, 4))
        d_n_over = np.broadcast_to(np.float64(1.0), (MAX_ASSETS + 1,))
        with pytest.raises(InvalidDatasetProfileError, match="INVALID_FACTOR_LOADING_SHAPE"):
            inspect_dataset_profile(
                epoch_days=d_8,
                active_counts_by_day=c_8,
                d_in=16,
                cs_factor_loadings=b_n_over,
                cs_idio_variances=d_n_over,
            )
        assert fp64_calls == []

        # Nested Python sequence with K > 64 & ragged wide row -> 0 allocation!
        with pytest.raises(InvalidDatasetProfileError, match="INVALID_FACTOR_LOADING_SHAPE"):
            inspect_dataset_profile(
                epoch_days=d_8,
                active_counts_by_day=c_8,
                d_in=16,
                cs_factor_loadings=[[1.0] * (MAX_FACTOR_K + 1) for _ in range(4)],
                cs_idio_variances=[0.0] * 4,
            )
        with pytest.raises(InvalidDatasetProfileError, match="INVALID_FACTOR_LOADING_SHAPE"):
            inspect_dataset_profile(
                epoch_days=d_8,
                active_counts_by_day=c_8,
                d_in=16,
                cs_factor_loadings=[[1.0], [1.0] * (MAX_FACTOR_K + 1)],
                cs_idio_variances=[0.0, 0.0],
            )
        assert fp64_calls == []

        # Oversized cs_idio_variances & cs_eigenvalues & ragged dense corr -> 0 allocation!
        with pytest.raises(InvalidDatasetProfileError, match="INVALID_IDIO_VARIANCES_SHAPE"):
            inspect_dataset_profile(
                epoch_days=d_8,
                active_counts_by_day=c_8,
                d_in=16,
                cs_factor_loadings=np.ones((8, 4), dtype=np.float64),
                cs_idio_variances=np.broadcast_to(np.float64(1.0), (15_000_000,)),
            )
        with pytest.raises(InvalidDatasetProfileError, match="length"):
            inspect_dataset_profile(
                epoch_days=d_8,
                active_counts_by_day=c_8,
                d_in=16,
                cs_eigenvalues=np.broadcast_to(np.float64(1.0), (MAX_ASSETS + 1,)),
            )
        with pytest.raises(InvalidDatasetProfileError, match="DENSE_CORR_MATRIX_TOO_LARGE"):
            inspect_dataset_profile(
                epoch_days=d_8,
                active_counts_by_day=c_8,
                d_in=16,
                cs_corr_matrix=[[1.0, 0.0], [0.0] * (MAX_DENSE_CORR_DIM + 1)],
            )
        assert fp64_calls == []
    finally:
        autosizer._as_strict_fp64_nd = orig_fp64  # type: ignore[assignment]

    # T6C-A-P0-02a: override_depth=12 on US_Top64 across F1..F5 fails capacity certification!
    prof_64 = _build_canonical_dataset_profiles()["US_Top64"]
    for fam in CANONICAL_FIVE_FAMILIES:
        pl_auto = solve_family_autosize_plan(prof_64, fam, "G4_96G", "sft_supervised")
        pl_ov_d = solve_family_autosize_plan(
            prof_64, fam, "G4_96G", "sft_supervised", override_depth=12
        )
        dof_auto = pl_auto.diagnostics["dof_capacity_derivation"]
        dof_ov = pl_ov_d.diagnostics["dof_capacity_derivation"]
        assert dof_ov["target_active_params"] == dof_auto["target_active_params"]
        assert dof_ov["target_active_params"] > 0
        assert pl_ov_d.active_params > dof_ov["target_active_params"]
        assert dof_ov["capacity_feasible"] is False
        assert dof_ov["auto_promotion_allowed"] is False
        assert any(
            "CAPACITY_BUDGET_EXCEEDED_OVERRIDE" in msg
            for msg in pl_ov_d.diagnostics["binding_constraints"]
        )

    # T6C-A-P0-02b: Exact tiny-data override_width=64 reproducer (T=50, N=16, D_in=32) across F1..F5
    p_tiny = inspect_dataset_profile(
        epoch_days=_make_clean_days(50, end_day=17000),
        active_counts_by_day=np.full(50, 16, dtype=np.int64),
        d_in=32,
        market="US",
    )
    for fam in CANONICAL_FIVE_FAMILIES:
        pl_auto = solve_family_autosize_plan(p_tiny, fam, "G4_96G", "sft_supervised")
        pl_ov_w = solve_family_autosize_plan(
            p_tiny, fam, "G4_96G", "sft_supervised", override_width=64
        )
        dof_auto = pl_auto.diagnostics["dof_capacity_derivation"]
        dof_ov = pl_ov_w.diagnostics["dof_capacity_derivation"]
        assert dof_ov["target_active_params"] == dof_auto["target_active_params"]
        assert dof_ov["target_active_params"] > 0
        assert pl_ov_w.active_params > dof_ov["target_active_params"]
        assert dof_ov["capacity_feasible"] is False
        assert dof_ov["auto_promotion_allowed"] is False
        assert dof_ov["minimum_candidate_exceeds_target"] is True

    # Downsized override within budget remains genuinely capacity_feasible=True
    pl_small_ov = solve_family_autosize_plan(
        prof_64, "F1", "G4_96G", "sft_supervised", override_width=64, override_depth=2
    )
    dof_small = pl_small_ov.diagnostics["dof_capacity_derivation"]
    assert pl_small_ov.active_params <= dof_small["target_active_params"]
    assert dof_small["capacity_feasible"] is True
    assert dof_small["auto_promotion_allowed"] is True

    # Exact FP64 INV-157 equality rejects even 1-ULP corruption on all 4 values!
    pl_f2 = solve_family_autosize_plan(prof_64, "F2", "G4_96G", "sft_supervised")
    valid_m = [
        {"name": "w_a", "param_id": 1, "role": "hidden_dense", "ndim": 2, "shape": (64, 64)},
        {"name": "n_a", "param_id": 2, "role": "norm", "ndim": 1, "shape": (64,)},
    ]
    for field_name in (
        "muon_hidden_lr",
        "muon_weight_decay",
        "muon_lr_scale",
        "modular_duality_lr_compensation",
    ):
        orig_v = float(getattr(pl_f2, field_name))
        bumped = math.nextafter(orig_v, math.inf)
        with pytest.raises(InvalidArchitectureConstraintError, match="INV157_BREACH"):
            verify_parameter_role_partition(valid_m, replace(pl_f2, **{field_name: bumped}))

    # Harmonized forbidden source tokens (intraday_traj_v2, quantmind, static_gics, AMEX, rescued)
    for bad_src in (
        "data/intraday_traj_v2.parquet",
        "external/quantmind_v1.npy",
        "meta/static_gics_sectors.csv",
        "meta/gics_static.json",
        "panels/AMEX_tickers.parquet",
        "panels/us_rescued_v2.npy",
    ):
        with pytest.raises(AutoSizeSealViolationError, match="FORBIDDEN_SOURCE_SEAL_VIOLATION"):
            inspect_dataset_profile(
                epoch_days=d_8,
                active_counts_by_day=c_8,
                d_in=16,
                source_names=[bad_src],
            )


def test_astra_turn06d_t6d_a_p0_01_nested_ndarray_zero_alloc_kills() -> None:
    """Close Astra Turn 06D (`#1063`/`#1064` `T6D-A-P0-01`): nested broadcast ndarrays fail
    STRICTLY BEFORE `np.asarray` across factor loadings, idio variances, corr, eigs & features!"""
    d_8 = _make_clean_days(8, end_day=17000)
    c_8 = np.full(8, 64, dtype=np.int64)
    b_huge = np.broadcast_to(np.float64(1.0), (15_000, 15_000))

    asarray_calls: list[str] = []
    orig_asarray = autosizer.np.asarray

    def _spy_asarray(obj: object, *args: object, **kwargs: object) -> np.ndarray:
        if (
            isinstance(obj, (list, tuple))
            and obj
            and (
                obj[0] is b_huge
                or (isinstance(obj[0], (list, tuple)) and obj[0] and obj[0][0] is b_huge)
            )
        ):
            asarray_calls.append("NESTED_HUGE_MATERIALIZED")
        return orig_asarray(obj, *args, **kwargs)

    autosizer.np.asarray = _spy_asarray  # type: ignore[assignment]
    try:
        # 1) Exact Turn 06D reproducer: cs_factor_loadings=[[B]], cs_idio_variances=[1.0]
        with pytest.raises(InvalidDatasetProfileError, match="INVALID_FACTOR_LOADING_SHAPE"):
            inspect_dataset_profile(
                epoch_days=d_8,
                active_counts_by_day=c_8,
                d_in=16,
                cs_factor_loadings=[[b_huge]],  # type: ignore[list-item]
                cs_idio_variances=[1.0],
            )
        # 2) Nested 2-D ndarray directly as row: cs_factor_loadings=[B]
        with pytest.raises(InvalidDatasetProfileError, match="INVALID_FACTOR_LOADING_SHAPE"):
            inspect_dataset_profile(
                epoch_days=d_8,
                active_counts_by_day=c_8,
                d_in=16,
                cs_factor_loadings=[b_huge],  # type: ignore[list-item]
                cs_idio_variances=[1.0],
            )
        # 3) Exact Turn 06D vector bypass: cs_idio_variances=[B]
        with pytest.raises(InvalidDatasetProfileError, match="INVALID_IDIO_VARIANCES_SHAPE"):
            inspect_dataset_profile(
                epoch_days=d_8,
                active_counts_by_day=c_8,
                d_in=16,
                cs_factor_loadings=[[0.5]],
                cs_idio_variances=[b_huge],  # type: ignore[list-item]
            )
        # 4) Nested broadcast inside cs_corr_matrix=[[B]], cs_eigenvalues=[B]
        with pytest.raises(InvalidDatasetProfileError):
            inspect_dataset_profile(
                epoch_days=d_8,
                active_counts_by_day=c_8,
                d_in=16,
                cs_corr_matrix=[[b_huge]],  # type: ignore[arg-type]
            )
        with pytest.raises(InvalidDatasetProfileError, match="INVALID_VECTOR_SHAPE"):
            inspect_dataset_profile(
                epoch_days=d_8,
                active_counts_by_day=c_8,
                d_in=16,
                cs_eigenvalues=[b_huge],  # type: ignore[list-item]
            )
        # 5) Direct _as_strict_fp64_nd defense-in-depth on 1-D & 2-D nested payloads
        with pytest.raises(InvalidDatasetProfileError, match="INVALID_VECTOR_SHAPE"):
            autosizer._as_strict_fp64_nd([b_huge], "vec", expected_ndim=1)
        with pytest.raises(InvalidDatasetProfileError, match="INVALID_FACTOR_LOADING_SHAPE"):
            autosizer._as_strict_fp64_nd([[b_huge]], "mat", expected_ndim=2)
        with pytest.raises(InvalidDatasetProfileError, match="INVALID_FACTOR_LOADING_SHAPE"):
            inspect_dataset_profile(
                epoch_days=d_8,
                active_counts_by_day=c_8,
                d_in=16,
                train_feature_sample=[[b_huge]],  # type: ignore[arg-type]
            )
        with pytest.raises(InvalidDatasetProfileError, match="INVALID_VECTOR_SHAPE"):
            inspect_dataset_profile(
                epoch_days=d_8,
                active_counts_by_day=c_8,
                d_in=16,
                return_autocorrs=[b_huge],  # type: ignore[list-item]
            )
        assert asarray_calls == []
    finally:
        autosizer.np.asarray = orig_asarray  # type: ignore[assignment]


def _check_override_capacity_invariant(
    family: str,
    t_train: int,
    n_assets: int,
    d_in: int,
    ov_width: int | None,
    ov_depth: int | None,
) -> None:
    prof = inspect_dataset_profile(
        epoch_days=_make_clean_days(t_train, end_day=17165),
        active_counts_by_day=np.full(t_train, n_assets, dtype=np.int64),
        d_in=d_in,
        market="US",
    )
    pl_auto = solve_family_autosize_plan(prof, family, "G4_96G", "sft_supervised")
    pl_ov = solve_family_autosize_plan(
        prof,
        family,
        "G4_96G",
        "sft_supervised",
        override_width=ov_width,
        override_depth=ov_depth,
    )
    dof_auto = pl_auto.diagnostics["dof_capacity_derivation"]
    dof_ov = pl_ov.diagnostics["dof_capacity_derivation"]
    target = int(dof_ov["target_active_params"])
    assert target == int(dof_auto["target_active_params"])
    expected_ok = (target > 0) and (pl_ov.active_params <= target)
    assert dof_ov["capacity_feasible"] is expected_ok
    assert dof_ov["auto_promotion_allowed"] is expected_ok
    if not expected_ok:
        assert any(
            "CAPACITY_BUDGET_EXCEEDED" in msg for msg in pl_ov.diagnostics["binding_constraints"]
        )


def _check_factor_preflight_rejects_before_alloc(n_rows: int, k_cols: int) -> None:
    d_4 = _make_clean_days(4, end_day=17000)
    c_4 = np.full(4, 32, dtype=np.int64)
    b_view = np.broadcast_to(np.float64(1.0), (n_rows, k_cols))
    d_view = np.broadcast_to(np.float64(1.0), (n_rows,))
    calls: list[str] = []
    orig = autosizer._as_strict_fp64_nd

    def _spy(arr: object, name: str, *, expected_ndim: int) -> np.ndarray:
        calls.append(name)
        return orig(arr, name, expected_ndim=expected_ndim)

    autosizer._as_strict_fp64_nd = _spy  # type: ignore[assignment]
    try:
        with pytest.raises(InvalidDatasetProfileError, match="INVALID_FACTOR_LOADING_SHAPE"):
            inspect_dataset_profile(
                epoch_days=d_4,
                active_counts_by_day=c_4,
                d_in=16,
                cs_factor_loadings=b_view,
                cs_idio_variances=d_view,
            )
        assert calls == []
    finally:
        autosizer._as_strict_fp64_nd = orig  # type: ignore[assignment]


if _HAS_HYPOTHESIS:

    @_hyp_settings(derandomize=True, database=None, max_examples=40, deadline=None)
    @_hyp_given(
        family=_hyp_st.sampled_from(CANONICAL_FIVE_FAMILIES),
        t_train=_hyp_st.integers(min_value=16, max_value=1500),
        n_assets=_hyp_st.integers(min_value=8, max_value=256),
        d_in=_hyp_st.integers(min_value=16, max_value=256),
        ov_width=_hyp_st.sampled_from([None, 64, 128, 256, 512]),
        ov_depth=_hyp_st.sampled_from([None, 1, 2, 4, 8, 12]),
    )
    def test_hypothesis_capacity_override_certification(
        family: str,
        t_train: int,
        n_assets: int,
        d_in: int,
        ov_width: int | None,
        ov_depth: int | None,
    ) -> None:
        """Deterministic Hypothesis proof: overrides NEVER bypass capacity certification."""
        _check_override_capacity_invariant(family, t_train, n_assets, d_in, ov_width, ov_depth)

    @_hyp_settings(derandomize=True, database=None, max_examples=40, deadline=None)
    @_hyp_given(
        n_rows=_hyp_st.one_of(
            _hyp_st.integers(min_value=1, max_value=32),
            _hyp_st.integers(min_value=MAX_ASSETS + 1, max_value=MAX_ASSETS + 5000),
        ),
        k_cols=_hyp_st.one_of(
            _hyp_st.just(0),
            _hyp_st.integers(min_value=MAX_FACTOR_K + 1, max_value=50_000),
        ),
    )
    def test_hypothesis_factor_preflight_bounds(n_rows: int, k_cols: int) -> None:
        """Deterministic Hypothesis proof: invalid factor shapes fail BEFORE FP64 allocation."""
        _check_factor_preflight_rejects_before_alloc(n_rows, k_cols)

else:

    def test_hypothesis_capacity_override_certification() -> None:
        """Deterministic fallback when Hypothesis is absent in stripped host Python."""
        rng = random.Random(20261215)
        for _ in range(40):
            _check_override_capacity_invariant(
                rng.choice(CANONICAL_FIVE_FAMILIES),
                rng.randint(16, 1500),
                rng.randint(8, 256),
                rng.randint(16, 256),
                rng.choice([None, 64, 128, 256, 512]),
                rng.choice([None, 1, 2, 4, 8, 12]),
            )

    def test_hypothesis_factor_preflight_bounds() -> None:
        """Deterministic fallback when Hypothesis is absent in stripped host Python."""
        rng = random.Random(20261216)
        for _ in range(40):
            n_rows = (
                rng.randint(1, 32)
                if rng.random() < 0.5
                else rng.randint(MAX_ASSETS + 1, MAX_ASSETS + 5000)
            )
            k_cols = 0 if rng.random() < 0.2 else rng.randint(MAX_FACTOR_K + 1, 50_000)
            _check_factor_preflight_rejects_before_alloc(n_rows, k_cols)

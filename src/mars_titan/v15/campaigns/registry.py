"""Canonical V15 Campaign Module Registry (Zero Scratch / Zero sys.path Hacks)."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any

REPO_ROOT: Path = Path(__file__).resolve().parents[4]

_P_DP = "mars_titan.v15.data_pipeline."
_P_FAM = "mars_titan.v15.families."
_P_STAT = "mars_titan.v15.stats."
_P_RL = "mars_titan.v15.rl_worlds."
_P_KERN = "mars_titan.v15.kernels."
_P_OPS = "mars_titan.ops."
_P_CAMP = "mars_titan.v15.campaigns."
_P_SCR = "scripts."

CANONICAL_V15_MODULE_MAP: dict[str, str] = {
    "causal_vol_channel_overlay_f08_f04_f05": _P_DP + "causal_vol_channel_overlay_f08_f04_f05",
    "coherent_dist_and_astra_bugfixes": _P_CAMP + "coherent_dist_and_astra_bugfixes",
    "diagnose_memorization_overfit_underfit": _P_CAMP + "diagnose_memorization_overfit_underfit",
    "exact_gp_gatheral_planner": _P_CAMP + "exact_gp_gatheral_planner",
    "family_specific_original_inventions_f1_f2": _P_CAMP
    + "family_specific_original_inventions_f1_f2",
    "family_specific_original_inventions_f3_f4_f5": _P_CAMP
    + "family_specific_original_inventions_f3_f4_f5",
    "fast_eval_and_astra4_diagnostics": _P_CAMP + "fast_eval_and_astra4_diagnostics",
    "per_family_cpcv_dsr_and_regime_audit": _P_CAMP + "per_family_cpcv_dsr_and_regime_audit",
    "rank_preserving_ssl_regularizer": _P_CAMP + "rank_preserving_ssl_regularizer",
    "run_phase2_5family_campaign": _P_CAMP + "mode_a_campaign_runtime",
    "run_wave3_5family_breakthrough_campaign": _P_CAMP + "mode_a_campaign_runtime",
    "run_wave3c_5family_mastery_campaign": _P_SCR + "run_wave3c_5family_mastery_campaign",
    "run_wave3d_5family_mastery_campaign": _P_SCR + "run_wave3d_5family_mastery_campaign",
    "run_wave3e_wave4_wave4b_real_oos_eval": _P_SCR + "run_wave3e_wave4_wave4b_real_oos_eval",
    "run_wave3f_5family_predictive_breakthrough_campaign": _P_SCR
    + "run_wave3f_5family_predictive_breakthrough_campaign",
    "symmetric_ohlcv_3channel_and_inv85": _P_DP + "symmetric_ohlcv_3channel_and_inv85",
    "v15_decoupled_3channel_intraday10tf_adapter": _P_DP
    + "v15_decoupled_3channel_intraday10tf_adapter",
    "wave3_per_family_surgical_upgrade_kit": _P_CAMP + "wave3_per_family_surgical_upgrade_kit",
    "wave3b_clean_validated_upgrades": _P_FAM + "wave3b_clean_validated_upgrades",
    "wave3c_baremetal_turbo_v15b_and_profiler": _P_OPS + "wave3c_baremetal_turbo_v15b_and_profiler",
    "wave3c_blackwell_fp32_triton_kernels": _P_KERN + "triton_v15_wave3c_fp32",
    "wave3c_dataset_adaptive_autosizer": _P_OPS + "wave3c_dataset_adaptive_autosizer",
    "wave3c_ds1_ds2_multimodal_bridge_v15_4": _P_DP + "wave3c_ds1_ds2_multimodal_bridge_v15_4",
    "wave3c_ds1_ds2_sanitizer_v15": _P_DP + "wave3c_ds1_ds2_sanitizer_v15",
    "wave3c_reliability_ortho_and_fp": _P_STAT + "wave3c_reliability_ortho_and_fp",
    "wave3c_standalone_5family_upgrades": _P_FAM + "wave3c_standalone_5family_upgrades",
    "wave3c_symmetric_sector_and_signals": _P_DP + "wave3c_symmetric_sector_and_signals",
    "wave3d_f1_arch_learning_pieces": _P_FAM + "wave3d_f1_arch_learning_pieces",
    "wave3d_f2_arch_learning_pieces": _P_FAM + "wave3d_f2_arch_learning_pieces",
    "wave3d_f3_arch_learning_pieces": _P_FAM + "wave3d_f3_arch_learning_pieces",
    "wave3d_f4_arch_learning_pieces": _P_FAM + "wave3d_f4_arch_learning_pieces",
    "wave3d_f5_arch_learning_pieces": _P_FAM + "wave3d_f5_arch_learning_pieces",
    "wave3e_sft_calibration_antiforgetting": _P_STAT + "wave3e_sft_calibration_antiforgetting",
    "wave3f_ds1_ds2_v15_5_data_rescue": _P_DP + "wave3f_ds1_ds2_v15_5_data_rescue",
    "wave3f_f1_f2_standalone_upgrades": _P_FAM + "wave3f_f1_f2_standalone_upgrades",
    "wave3f_f3_f4_f5_standalone_upgrades": _P_FAM + "wave3f_f3_f4_f5_standalone_upgrades",
    "wave3f_f4_f5_baremetal_speedups": _P_FAM + "wave3f_f4_f5_baremetal_speedups",
    "wave3f_tier_a_signal_stack": _P_DP + "wave3f_tier_a_signal_stack",
    "wave3f_vol_crps_eb_mtl_core": _P_STAT + "wave3f_vol_crps_eb_mtl_core",
    "wave3g_plasticity_f1_f2_and_damped_muon": _P_FAM + "wave3g_plasticity_f1_f2_and_damped_muon",
    "wave3g_plasticity_f3_f4_f5_and_l2": _P_FAM + "wave3g_plasticity_f3_f4_f5_and_l2",
    "wave3h_stock_r2_signal_and_heads": _P_DP + "wave3h_stock_r2_signal_and_heads",
    "wave3i_autosize_v15_5": _P_OPS + "wave3i_autosize_v15_5",
    "wave4_counterfactual_rl_v15": _P_RL + "wave4_counterfactual_rl_v15",
    "wave4_sim_exact_math_v3_upgrade": _P_RL + "wave4_sim_exact_math_v3_upgrade",
    "wave4b_deep_rl_per_family_per_domain": _P_RL + "wave4b_deep_rl_per_family_per_domain",
    "wave4c_microstructure_and_cvar_rl": _P_RL + "wave4c_microstructure_and_cvar_rl",
    "wave3e_vol_std_conformal_upgrade": _P_STAT + "wave3e_vol_std_conformal_upgrade",
    "wave3h_contrastive_mtl_5families": _P_FAM + "wave3h_contrastive_mtl_5families",
    "wave3h_f1_precision_and_error_collapse_engine": _P_STAT
    + "wave3h_f1_precision_and_error_collapse_engine",
    "wave3h_max_context_conditioning_5families": _P_FAM
    + "wave3h_max_context_conditioning_5families",
    "wave3h_specialization_and_posttrain_5families": _P_FAM
    + "wave3h_specialization_and_posttrain_5families",
    "wave3j_pretrain_jepa_v2_5families": _P_FAM + "wave3j_pretrain_jepa_v2_5families",
    "wave3k_blackwell_fused_triton_kernels": _P_KERN + "wave3k_blackwell_fused_triton_kernels",
    "wave3k_zero_gap_frontier_5families": _P_FAM + "wave3k_zero_gap_frontier_5families",
    "wave3l_cross_chart_dual_proto_jepa_5families": _P_FAM
    + "wave3l_cross_chart_dual_proto_jepa_5families",
    "wave3m_logsig_engram_prior_jepa_5families": _P_FAM
    + "wave3m_logsig_engram_prior_jepa_5families",
    "wave3n_frontier_calibration_cautious_oplora_5families": _P_FAM
    + "wave3n_frontier_calibration_cautious_oplora_5families",
    "wave4c_native_cpp20_bridge": _P_RL + "wave4c_native_cpp20_bridge",
    "wave4d_adaptive_deadzone_and_5family_rl_tuning": _P_RL
    + "wave4d_adaptive_deadzone_and_5family_rl_tuning",
    "wave4e_neural_cvar_calql_5family_rl": _P_RL + "wave4e_neural_cvar_calql_5family_rl",
    "wave4f_multiagent_institutional_rl_arena_5families": _P_RL
    + "wave4f_multiagent_institutional_rl_arena_5families",
    "wave5a_autonomous_scale_trainer_and_monitor": _P_OPS
    + "wave5a_autonomous_scale_trainer_and_monitor",
    "wave5b_unified_4phase_5family_production_trainer": _P_OPS
    + "wave5b_unified_4phase_5family_production_trainer",
    "wave5c_gcp_credit_guard_and_fsdp2_sizer": _P_OPS + "wave5c_gcp_credit_guard_and_fsdp2_sizer",
    "wave5d_blackwell_baremetal_zerocopy_and_profiler": _P_OPS
    + "wave5d_blackwell_baremetal_zerocopy_and_profiler",
    "wave5e_ds1_ds2_purifier_and_v15b_builder": _P_DP + "wave5e_ds1_ds2_purifier_and_v15b_builder",
}


def resolve_v15_module_name(name: str) -> str:
    """Map a logical V15 module stem (or `.py` filename) to its canonical package import path."""
    key = name[:-3] if name.endswith(".py") else name
    if key in CANONICAL_V15_MODULE_MAP:
        return CANONICAL_V15_MODULE_MAP[key]
    if key.startswith(("mars_titan.", _P_SCR + "")):
        return key
    raise ImportError(f"UNKNOWN_V15_CAMPAIGN_MODULE: {name!r}")


def resolve_v15_module_path(name: str) -> Path:
    """Resolve the on-disk canonical file path of a promoted V15 module without importing it."""
    key = name[:-3] if name.endswith(".py") else name
    canon = resolve_v15_module_name(key)
    if canon.startswith(_P_SCR + ""):
        p = (REPO_ROOT / (canon.replace(".", "/") + ".py")).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"MISSING_V15_SCRIPT: {p}")
        return p
    p_src = (REPO_ROOT / "src" / (canon.replace(".", "/") + ".py")).resolve()
    if p_src.is_file():
        return p_src
    spec = importlib.util.find_spec(canon)
    if spec is None or not spec.origin:
        raise FileNotFoundError(f"MISSING_V15_MODULE: {canon} ({p_src})")
    return Path(spec.origin).resolve()


def load_v15_module(name: str, filename: str | None = None) -> Any:
    """Import a canonical promoted V15 module cleanly via standard Python import machinery."""
    target = filename or name
    canon = resolve_v15_module_name(target)
    return importlib.import_module(canon)


__all__ = [
    "CANONICAL_V15_MODULE_MAP",
    "REPO_ROOT",
    "load_v15_module",
    "resolve_v15_module_name",
    "resolve_v15_module_path",
]

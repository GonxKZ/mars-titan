"""V15 Tier A Clean-Room Statistical Certification, Selective Conformal, & Purged Scaling.

Uses PEP 562 lazy attribute resolution so pure-NumPy statistical submodules
(`wave3e_vol_std_conformal_upgrade`, `wave3h_f1_precision_and_error_collapse_engine`,
`wave3f_vol_crps_eb_mtl_core`, `v15_external_math_oracles_and_z3`) never eagerly import `torch`.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "certification_v15",
        "purged_scaler_v15",
        "selective_conformal",
    }
)

_CERT_EXPORTS: tuple[str, ...] = (
    "CANONICAL_19Q_GRID",
    "CERT_MIN_BOOTSTRAP_REPLICATES",
    "EULER_MASCHERONI",
    "DependentDSRResult",
    "DSREOResult",
    "DSRLSResult",
    "FZ0Result",
    "LoSharpeResult",
    "RealityCheckResult",
    "RomanoWolfResult",
    "SPAResult",
    "StatCertificationEngineV15",
    "WWZ26BacktestResult",
    "acerbi_tasche_es",
    "crps_mix_with_ruin",
    "dsr_dependent_bootstrap",
    "dsr_eo",
    "dsr_ls",
    "effective_trials_from_correlation",
    "euler_cvar_attribution",
    "fz0_loss",
    "hansen_spa_test",
    "lo_2002_eta_from_acf",
    "lo_2002_sharpe",
    "politis_romano_variance",
    "quantile_quadrature_weights",
    "romano_wolf_stepm",
    "sample_autocorrelations_fp64",
    "sharpe_hac_se",
    "shiryaev_roberts_e_detector",
    "stationary_bootstrap_indices",
    "white_rc_test",
    "wwz26_e_backtest",
    "wwz26_e_backtest_raw_diagnostic",
    "wwz26_e_value",
)

_SCALER_EXPORTS: tuple[str, ...] = (
    "CERT_MIN_EMBARGO_SESSIONS",
    "GATE_QM3_MAX_FALLBACK_RATE",
    "GATE_QM3_MAX_SATURATION_RATE",
    "GATE_QM3_MIN_IQR_Z",
    "GATE_QM3_MIN_SPEARMAN",
    "IQR_TO_SIGMA",
    "MAD_TO_SIGMA",
    "MIN_VALID_TS_NS",
    "FM8TierASplitSpec",
    "PurgedScalerV15",
    "PurgedSplitIndices",
    "ScalerCertificationReceipt",
    "ScalerHealthAudit",
    "build_single_market_purged_split",
)

_CONFORMAL_EXPORTS: tuple[str, ...] = (
    "EMPIRICAL_DEPENDENCE_SCREEN_NOTE",
    "CAOCRCController",
    "DependenceAssumption",
    "LTTCalibrator",
    "LTTResult",
    "RCPSCalibrator",
    "RCPSResult",
    "SelectiveRegimeMetrics",
    "clopper_pearson_pvalue",
    "clopper_pearson_ucb",
    "embargoed_block_means",
    "embargoed_block_slices",
    "embargoed_session_block_indices",
    "empirical_bernstein_pvalue",
    "empirical_bernstein_ucb",
    "evaluate_selective_regime",
    "hoeffding_pvalue",
    "hoeffding_ucb",
)

_EXPORT_TO_SUBMODULE: dict[str, str] = {
    **{name: "certification_v15" for name in _CERT_EXPORTS},
    **{name: "purged_scaler_v15" for name in _SCALER_EXPORTS},
    **{name: "selective_conformal" for name in _CONFORMAL_EXPORTS},
}

__all__ = sorted(_EXPORT_TO_SUBMODULE)


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    submod_name = _EXPORT_TO_SUBMODULE.get(name)
    if submod_name is not None:
        mod = importlib.import_module(f"{__name__}.{submod_name}")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_LAZY_SUBMODULES))

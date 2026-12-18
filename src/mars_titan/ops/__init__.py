"""Operational hardware profiles & campaign budgeters for MARS-TITAN (`sm_120` & `sm_121`).

Uses PEP 562 lazy attribute resolution so pure-NumPy ops modules (`wave3i_autosize_v15_5`,
`wave3i_autosize_v15_5`, `v15_live_tui_monitor`, etc.) never eagerly import `torch`.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "blackwell_async_concurrency",
        "blackwell_fp32_profile",
        "wave5a_autonomous_scale_trainer_and_monitor",
        "wave5a_learning_observability_4level",
        "wave5b_unified_4phase_5family_production_trainer",
        "wave5c_gcp_credit_guard_and_fsdp2_sizer",
        "wave5d_blackwell_baremetal_zerocopy_and_profiler",
    }
)

_LAZY_ATTRS: dict[str, str] = {
    "CANONICAL_FAMILY_EFFECTIVE_DEPTH": "mars_titan.ops.blackwell_async_concurrency",
    "CANONICAL_FAMILY_PARAM_POLYNOMIALS": "mars_titan.ops.blackwell_async_concurrency",
    "CANONICAL_WIDTH_LADDER": "mars_titan.ops.blackwell_async_concurrency",
    "MEMORY_POOL_SPECS": "mars_titan.ops.blackwell_async_concurrency",
    "OPTIMIZER_STATE_BYTES_PER_PARAM": "mars_titan.ops.blackwell_async_concurrency",
    "PYTORCH_FP32_PRECISION_KNOB_NAMES": "mars_titan.ops.blackwell_async_concurrency",
    "ConcurrencyJobSpec": "mars_titan.ops.blackwell_async_concurrency",
    "ConcurrencyPlan": "mars_titan.ops.blackwell_async_concurrency",
    "OOMBudgetInfeasibleError": "mars_titan.ops.blackwell_async_concurrency",
    "OOMProofCertificate": "mars_titan.ops.blackwell_async_concurrency",
    "StrictFP32ViolationError": "mars_titan.ops.blackwell_async_concurrency",
    "UltraWideFeasibilityVerdict": "mars_titan.ops.blackwell_async_concurrency",
    "assert_strict_ieee_fp32_knobs": "mars_titan.ops.blackwell_async_concurrency",
    "assert_strict_ieee_fp32_runtime_policy": "mars_titan.ops.blackwell_async_concurrency",
    "attach_strict_ieee_fp32_backward_guard": "mars_titan.ops.blackwell_async_concurrency",
    "compute_oom_proof_concurrency_plan": "mars_titan.ops.blackwell_async_concurrency",
    "enforce_strict_ieee_fp32_knobs": "mars_titan.ops.blackwell_async_concurrency",
    "evaluate_ultrawide_family_feasibility": "mars_titan.ops.blackwell_async_concurrency",
    "exact_family_param_count": "mars_titan.ops.blackwell_async_concurrency",
    "get_memory_pool_spec": "mars_titan.ops.blackwell_async_concurrency",
    "pack_oom_proof_waves": "mars_titan.ops.blackwell_async_concurrency",
    "read_fp32_precision_knobs": "mars_titan.ops.blackwell_async_concurrency",
    "strict_ieee_fp32_guard": "mars_titan.ops.blackwell_async_concurrency",
    "HARDWARE_SPECS": "mars_titan.ops.blackwell_fp32_profile",
    "PRODUCTION_MODEL_CATALOG": "mars_titan.ops.blackwell_fp32_profile",
    "VALID_HARDWARE_TARGETS": "mars_titan.ops.blackwell_fp32_profile",
    "VALID_MARKETS": "mars_titan.ops.blackwell_fp32_profile",
    "VALID_PRECISION_MODES": "mars_titan.ops.blackwell_fp32_profile",
    "BlackwellProfile": "mars_titan.ops.blackwell_fp32_profile",
    "HardwareSpec": "mars_titan.ops.blackwell_fp32_profile",
    "ProductionModelSpec": "mars_titan.ops.blackwell_fp32_profile",
    "build_blackwell_profile": "mars_titan.ops.blackwell_fp32_profile",
    "estimate_strict_fp32_vram_gb": "mars_titan.ops.blackwell_fp32_profile",
}

__all__ = sorted([*_LAZY_SUBMODULES, *_LAZY_ATTRS])


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"mars_titan.ops.{name}")
        globals()[name] = mod
        return mod
    target_mod = _LAZY_ATTRS.get(name)
    if target_mod is not None:
        mod = importlib.import_module(target_mod)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

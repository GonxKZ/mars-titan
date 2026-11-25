"""Operational hardware profiles & campaign budgeters for MARS-TITAN (`sm_120` & `sm_121`)."""

from . import blackwell_fp32_profile
from .blackwell_fp32_profile import (
    HARDWARE_SPECS,
    PRODUCTION_MODEL_CATALOG,
    VALID_HARDWARE_TARGETS,
    VALID_MARKETS,
    VALID_PRECISION_MODES,
    BlackwellProfile,
    HardwareSpec,
    ProductionModelSpec,
    build_blackwell_profile,
    estimate_strict_fp32_vram_gb,
)

__all__ = [
    "HARDWARE_SPECS",
    "PRODUCTION_MODEL_CATALOG",
    "VALID_HARDWARE_TARGETS",
    "VALID_MARKETS",
    "VALID_PRECISION_MODES",
    "BlackwellProfile",
    "HardwareSpec",
    "ProductionModelSpec",
    "blackwell_fp32_profile",
    "build_blackwell_profile",
    "estimate_strict_fp32_vram_gb",
]

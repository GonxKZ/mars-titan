"""Canonical 5-Family (`F1`–`F5`) Strict-FP32 Model Factory for MARS-TITAN V15 Campaigns & Tests."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from torch import nn

CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
F4_VERIFIED_6_TOOL_INDICES: tuple[int, ...] = (0, 2, 5, 11, 14, 15)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_canonical_family_model(
    family: str,
    *,
    market: str,
    hidden_dim: int = 96,
    seed: int = 1501,
    device: torch.device,
    enable_etblom_v2: bool = False,
    etblom_passes: int = 2,
    f4_final_head_only: bool = False,
    enable_f1_semigroup_clock: bool = False,
    enable_f2_damped_so2_chord: bool = False,
    enable_f3_stress_abstention: bool = False,
    enable_f4_mad_tool_norm: bool = False,
    enable_f5_tabm_mini_head: bool = False,
) -> nn.Module:
    """Instantiate any of the 5 canonical families (`F1..F5`) or `OMNI_5FAM` in strict FP32."""
    from mars_titan.models.mmarrs.config import MMARRSConfig
    from mars_titan.models.mmarrs.mars_titan_3mem_sota import (
        MarsTitan3MemConfig,
        MarsTitanThreeMemoryV3,
    )
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )
    from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (
        attach_massive_tool_arsenal_32_to_f4,
    )
    from mars_titan.models.mmarrs.model import MMARRSTitan, build_family_model
    from mars_titan.models.mmarrs.neuro_brain_sota import (
        NeuroBrainConfig,
        StandaloneHolographicBrainModel,
    )
    from mars_titan.models.mmarrs.omni_5family_grand_synthesis_sota import (
        build_omni_5family_apex,
    )
    from mars_titan.v15.tier_b.v15_expert_tied_block_loop import (
        ExpertTiedBlockLoopConfig,
        ExpertTiedBlockLoopOrgan,
        resolve_etblom_intermediate_layers,
    )

    fam = str(family).strip().upper()
    mkt_base = "CN" if str(market).strip().upper() == "CN" else "US"
    d = int(hidden_dim)
    seed_everything(seed)

    common_kw: dict[str, Any] = {
        "hidden_dim": d,
        "prices_dim": 16,
        "fundamentals_dim": 8,
        "macro_dim": 8,
        "news_dim": 8,
        "charts_dim": 8,
        "physics_dim": 8,
        "context_dim": 12,
        "exposures_dim": 6,
        "rmt_dim": 5,
    }

    model: nn.Module
    backbone_layers = 4
    if fam == "F1":
        cfg = MarsTitan3MemConfig(
            **common_kw,
            max_loops=1,
            use_fused_blackwell_kernels=False,
            use_f1_semigroup_clock=bool(enable_f1_semigroup_clock),
        )
        model = MarsTitanThreeMemoryV3(cfg)
    elif fam == "F2":
        cfg_f2 = NeuroBrainConfig(
            **common_kw,
            max_cycles=1,
            use_unitary_fhrr=True,
            use_f2_damped_so2_chord=bool(enable_f2_damped_so2_chord),
        )
        model = StandaloneHolographicBrainModel(cfg_f2)
    elif fam == "F3":
        cfg_f3 = MMARRSConfig(
            **common_kw,
            max_loops=2,
            use_looped_transformer=True,
            use_fused_blackwell_kernels=False,
            use_f3_stress_abstention=bool(enable_f3_stress_abstention),
        )
        model = MMARRSTitan(cfg_f3)
        if enable_etblom_v2 and hasattr(model, "enable_expert_tied_block_loop"):
            model.enable_expert_tied_block_loop()
    elif fam == "F4":
        model = build_family_model(
            "cog_v2_10tools_soft_k3",
            market=mkt_base,
            **common_kw,
            use_fused_blackwell_kernels=False,
        )
        attach_massive_tool_arsenal_32_to_f4(
            model,
            apply_to_final_head_only=bool(f4_final_head_only),
            use_causal_mad_tool_norm=bool(enable_f4_mad_tool_norm),
        )
        model.v15_verified_tool_indices = F4_VERIFIED_6_TOOL_INDICES  # type: ignore[attr-defined]
    elif fam == "F5":
        model = build_mars_titan_f5_apex_agentic(
            "F5_apex_agentic",
            market=mkt_base,
            **common_kw,
            max_loops=1,
            num_experts=4,
            tabm_k=4,
            n_landmarks=8,
            use_fused_blackwell_kernels=False,
            use_f5_tabm_mini_head=bool(enable_f5_tabm_mini_head),
        )
    elif fam == "OMNI_5FAM":
        omni_mkt = str(market).strip().upper()
        if omni_mkt not in ("US", "CN", "CRYPTO"):
            omni_mkt = "US"
        model = build_omni_5family_apex(
            market=omni_mkt,  # type: ignore[arg-type]
            hidden_dim=d,
            n_horizons=6,
            n_quantiles=9,
            seed=seed,
        )
    else:
        raise ValueError(f"Unsupported family {family!r}; expected one of {CANONICAL_FAMILIES}")

    if enable_etblom_v2:
        loop_layers = resolve_etblom_intermediate_layers(backbone_layers)
        et_cfg = ExpertTiedBlockLoopConfig(
            hidden_dim=d,
            n_horizons=6,
            block_layers=loop_layers,
            n_passes=int(etblom_passes),
            enabled=True,
        )
        model.v15_etblom_organ = ExpertTiedBlockLoopOrgan(et_cfg)  # type: ignore[attr-defined]

    model = model.to(device=device, dtype=torch.float32)
    return model


__all__ = [
    "CANONICAL_FAMILIES",
    "F4_VERIFIED_6_TOOL_INDICES",
    "build_canonical_family_model",
    "seed_everything",
]

#!/usr/bin/env python3
"""Stage-6 Final Super-Champion 3-Seed Strict-FP32 Certification Lab (`<2024`, FM-8 Separate).

Combines ALL empirically verified Wave-3 / Wave-4 / Wave-5 / Carbon (`#448`) / Safe-RL (`#445`) /
Dual-Blackwell Strict-`FP32` (`#439`) winners across ALL 4 independent model families + Crown-Jewel
3-Memory Causal `MARS-TITAN` + Real Stage-2 + Frontier Safe RL + 14-Gate Statistical Certification:

  1. `F1_super_champ`: `t15b_full_v2` + `MM1` (`US_2013`) / `MM3` (`CN_2013`, `US_2015`) +
     `RMSNorm + w_crps=2 + AGC=all + PeriodicASAM + bptt=1` + `WhitenedOrthoAlphaHead` +
     `CautiousOrthoGradOptimizerWrapper` + `FisherWeightedModelSoup`.
  2. `F2_super_champ`: `nb_v2_fhrr_lgn_pi` + `MM0_SetFusion` (`US_2013`) / `MM3` (`CN_2013`,
     `US_2015`) + `RMSNorm + Polar + w_crps=2 + churn=0.03 + cov=0.02 + AGC=all + bptt=1` +
     Google `D2_dca_dynamic` + `GHRRSpectralMixAdapter`/`CliffordRotorMoEAdapter` (`k=1`, 0% neuro).
  3. `F3_super_champ`: `v14c_tied_xasset_cf` + `MM2` (`US_2013`) / `MM3` (`CN_2013`, `US_2015`) +
     `DiffInducedFactorCrossAttention + K=2 loops + w_crps=2 + AGC=all + PeriodicASAM + bptt=2` +
     Google `D3_dca_plus_mhc` + `SigmoidLossFreeFactorMoE`.
  4. `F4_super_champ`: `cog_v2_10tools_soft_k3` + `MM1` (`US_2013`) / `MM3` (`CN_2013`, `US_2015`)
     + `RMSNorm + AGC=OFF + D2_dca=OFF (D1_static on CN/US15) + bptt=1` +
     `CognitiveToolsV3Expansion` (`T11-T14 + GRPO-LOTO`, explicitly calling
     `compute_grpo_loto_router_loss`).
  5. `3MEM_M5_baseline`: `M5_mars_titan_v3_unified` + `MM3` + `agc_mode=exclude_f4` +
     `w_mem_ortho` + `bptt=2`.
  6. `3MEM_M7_crown`: `M7_mars_titan_v4_crown` + `MM3` + `agc_mode=exclude_f4` +
     `w_mem_ortho` + `bptt=2`.
  7. `3MEM_M8_super_crown`: `M7_mars_titan_v4_crown` (US/US15) / `M5_mars_titan_v3_unified` (CN)
     + `MM3` + `WhitenedOrthoAlphaHead` + `CautiousOrthoGradOptimizerWrapper` +
     `FisherWeightedModelSoup` + `agc_mode=exclude_f4` + `w_mem_ortho` + `bptt=2`.

Hard Invariants:
  - Strict IEEE `FP32` default (`--precision fp32_strict`) via `blackwell_fp32_profile.py`
    (`autocast=False, allow_tf32=False, float32_matmul_precision='highest', SDPBackend.MATH`).
  - Uncapped full universes (`--max-assets 0`), all 5 modalities active, strict `<2024` seal
    (`epoch_day < 19723`), strict FM-8 US/CN market separation.
  - Mandatory canonical 20-key Stage-6 `.npz` dump per champion + 3-seed averaged `.npz` +
    Real Stage-2 (`F7-b + Mondrian PID + Venn-Abers + OAS-ICIR + P+ + kappa=2.0`) +
    Wave-5 Safe RL (`iql`, `grpo_std`, `grpo_gross_floor min_gross_target=0.65`, `tdmpc2`) +
    automatic 14-gate certification via `mars_titan.evaluation.sota_certification_harness`.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import datetime
import gc
import gzip
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

# Wave-9G: Zero-fragmentation CUDA VMM allocator (native expandable_segments eliminates
# variable-N_t slab fragmentation on both sm_121 unified RAM and sm_120 GDDR7 with ZERO
# inner-loop syncs or throughput loss). Configured ONLY at CLI entrypoint (`main()` /
# `__main__`), NEVER at import time (F-19).
DEFAULT_PYTORCH_CUDA_ALLOC_CONF: str = "expandable_segments:True,garbage_collection_threshold:0.6"

if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", DEFAULT_PYTORCH_CUDA_ALLOC_CONF)

SM121_DEFAULT_MEMORY_FRACTION_US: float = 0.45
SM121_DEFAULT_MEMORY_FRACTION_CN: float = 0.55

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
LAB_DIR = Path(
    os.environ.get("MARS_TITAN_WORK_DIR", str(REPO_ROOT / "artifacts" / "stage6_campaign"))
)
ENRICH_DIR = Path(os.environ.get("MARS_TITAN_ENRICH_DIR", str(LAB_DIR / "enriched_data")))
DEFAULT_OUT_GZ = LAB_DIR / "stage6_super_champion_cert_lab.jsonl.gz"
DEFAULT_NPZ_DIR = LAB_DIR / "stage6_preds"
DEFAULT_CERT_DIR = LAB_DIR / "stage6_certification"


def _configure_cli_runtime(*, cpu_threads: int = 2) -> None:
    """Apply process-level env/thread/path configuration strictly at CLI entrypoint (F-19)."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", DEFAULT_PYTORCH_CUDA_ALLOC_CONF)
    if int(cpu_threads) > 0:
        torch.set_num_threads(int(cpu_threads))
    for _p in (str(REPO_SRC), str(LAB_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)


if __name__ == "__main__":
    _configure_cli_runtime(cpu_threads=2)

PRE_2024_DAY_LIMIT: int = 19723  # 2024-01-01 strictly sealed
DAY_US: int = 86_400 * 1_000_000
VALID_REGIMES: tuple[str, ...] = ("US_2013", "CN_2013", "US_2015", "CRYPTO_2017", "CRYPTO_2020")
VALID_MARKETS: tuple[str, ...] = ("US", "CN", "CRYPTO")

# Strict FM-8 isolated per-market mechanics (parameters/scalers NEVER mixed across markets)
MARKET_MECHANICS: dict[str, dict[str, Any]] = {
    "US": dict(
        periods_per_year=252.0,
        t_plus_1_lock=False,
        stamp_tax_bps=0.0,
        taker_fee_bps=1.0,
        impact_bps_scale=1.0,
        base_model_market="US",
    ),
    "CN": dict(
        periods_per_year=252.0,
        t_plus_1_lock=True,
        stamp_tax_bps=10.0,
        stamp_tax_bps_post_2023_08_28=5.0,
        stamp_tax_cut_date="2023-08-28",
        stamp_tax_dated=True,
        taker_fee_bps=2.5,
        impact_bps_scale=1.2,
        base_model_market="CN",
    ),
    "CRYPTO": dict(
        periods_per_year=365.0,
        t_plus_1_lock=False,
        stamp_tax_bps=0.0,
        taker_fee_bps=4.0,
        impact_bps_scale=1.5,
        base_model_market="US",
    ),
}

_EPOCH_ORIGIN = datetime.date(1970, 1, 1)


def get_cn_stamp_tax_bps(
    session_date: datetime.date | datetime.datetime | int | str | None = None,
) -> float:
    """Return dated CN A-share sell-side stamp duty in bps via ``CNAshareExchangeLaw`` (F-24).

    Returns ``10.0`` bps prior to ``2023-08-28`` (2008-09-19..2023-08-27) and ``5.0`` bps
    on/after ``2023-08-28`` (and exact historical bilateral rates pre-2008-09-19).
    """
    from mars_titan.v15.rl_worlds.exchange_laws import CNAshareExchangeLaw

    if session_date is None:
        d = datetime.date(2023, 8, 27)
    elif isinstance(session_date, datetime.datetime):
        d = session_date.date()
    elif isinstance(session_date, datetime.date):
        d = session_date
    elif isinstance(session_date, bool):
        raise TypeError("session_date cannot be bool")
    elif isinstance(session_date, int):
        d = _EPOCH_ORIGIN + datetime.timedelta(days=int(session_date))
    elif isinstance(session_date, str):
        d = datetime.date.fromisoformat(session_date.strip()[:10])
    else:
        raise TypeError(f"Unsupported session_date type: {type(session_date).__name__}")
    _buy_ppb, sell_ppb = CNAshareExchangeLaw.stamp_duty_ppb(d)
    return float(sell_ppb) * 1.0e-5


def resolve_market_mechanics(
    market: str,
    *,
    session_date: datetime.date | datetime.datetime | int | str | None = None,
) -> dict[str, Any]:
    """Return FM-8 market mechanics with dated CN stamp duty lookup (F-24)."""
    mkt_norm = str(market).strip().upper()
    if mkt_norm not in MARKET_MECHANICS:
        raise ValueError(f"FM-8 violation: invalid market {market!r}; valid: {VALID_MARKETS}")
    mech = dict(MARKET_MECHANICS[mkt_norm])
    if mkt_norm == "CN" and session_date is not None:
        mech["stamp_tax_bps"] = get_cn_stamp_tax_bps(session_date)
    return mech


CANONICAL_NPZ_KEYS_20: tuple[str, ...] = (
    "cal_pred",
    "cal_y",
    "cal_q",
    "cal_vol",
    "cal_adv",
    "cal_exp",
    "cal_aid",
    "cal_day",
    "cal_bounds",
    "cal_conf",
    "ev_pred",
    "ev_y",
    "ev_q",
    "ev_vol",
    "ev_adv",
    "ev_exp",
    "ev_aid",
    "ev_day",
    "ev_bounds",
    "ev_conf",
)

from mars_titan.data.dataset_enrichment_sota import MissingnessResilientFeaturizer  # noqa: E402
from mars_titan.models.mmarrs.carbon_verified_winners import (  # noqa: E402
    CautiousOrthoGradOptimizerWrapper,
    FisherWeightedModelSoup,
    attach_cognitive_tools_v3_to_f4,
    attach_f2_algebraic_adapter,
    attach_sigmoid_factor_moe_to_f3,
    attach_whitened_ortho_head,
    compute_grpo_loto_router_loss,
)
from mars_titan.models.mmarrs.deep_cross_attention_sota import attach_dca_to_model  # noqa: E402
from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (  # noqa: E402
    AdaptiveConvergenceConfig,
    AdaptiveLearningConvergenceController,
    CausalWeightEMA,
    CrossSectionalJEPAPretrainer,
    HiddenRankFloorRegularizer,
    JEPAConvergenceConfig,
    JEPAPretrainConvergenceController,
    _cross_sectional_rank_ic_tensor,
    compute_val_composite_score,
)
from mars_titan.models.mmarrs.dl_training_sota import (  # noqa: E402
    apply_mup_init_and_param_groups,
    v15_adaptive_gradient_clip_,
)
from mars_titan.models.mmarrs.holonic_multiscale_holographic_sota import (  # noqa: E402
    attach_holonic_multiscale_to_f2,
)
from mars_titan.models.mmarrs.mars_titan_3mem_sota import (  # noqa: E402
    MarsTitanThreeMemoryV3,
    build_mars_titan_3mem_v3,
)
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (  # noqa: E402
    MarsTitanF5ApexAgentic,
    build_mars_titan_f5_apex_agentic,
    f5_known_active_fm8_codes_context,
)
from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (  # noqa: E402
    attach_massive_tool_arsenal_32_to_f4,
)
from mars_titan.models.mmarrs.model import MMARRSTitan, build_family_model  # noqa: E402
from mars_titan.models.mmarrs.multimodal_frontier_sota import (  # noqa: E402
    MULTIMODAL_FRONTIER_ARMS,
    attach_multimodal_frontier_to_model,
    featurize_batch_preserving_slot_masks,
)
from mars_titan.models.mmarrs.rl_frontier_sota import (  # noqa: E402
    MarketTrajectoryTensorPack,
    RLAuditConfig,
    RLParadigmConfig,
    RLVerificationAuditor,
    SafeProjectorConfig,
    VectorizedEnvConfig,
    VectorizedMarketExecutionEnv,
    build_reference_stage2_action,
    build_rl_agent,
    evaluate_policy_rollout,
)
from mars_titan.models.mmarrs.wave4_innovations_sota import (  # noqa: E402
    PeriodicASAMController,
    ScheduleFreeMuonOptimizer,
    step_optimizer_zero_sync_guarded,
)
from mars_titan.models.mmarrs.wave6_frontier_innovations_sota import (  # noqa: E402
    TailMonotonicRankLoss,
    apply_wave6_innovation,
)
from mars_titan.models.mmarrs.wave6_rl_innovations_sota import (  # noqa: E402
    EpistemicConformalRLMetaRouter,
    MetaRouterConfig,
    OrthogonalGradientProjector,
    SandboxStressConfig,
    VectorizedMarketSandboxEnv,
    run_sandbox_rollout,
)
from mars_titan.ops.blackwell_fp32_profile import (  # noqa: E402
    DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    VALID_HARDWARE_TARGETS,
    VALID_PRECISION_MODES,
    BlackwellProfile,
    apply_blackwell_fp32_profile,
    blackwell_precision_context,
    build_blackwell_profile,
    enforce_unified_memory_hard_cap,
    resolve_sm120_safe_vram_fraction,
)

# ---------------------------------------------------------------------------
# Stage-6 Super-Champion Registry (Exact Empirical Winners from #451)
# ---------------------------------------------------------------------------

CHAMPION_ORDER: tuple[str, ...] = (
    "F1_super_champ",
    "F2_super_champ",
    "F3_super_champ",
    "F4_super_champ",
    "F5_super_champ",
    "3MEM_M5_baseline",
    "3MEM_M7_crown",
    "3MEM_M8_super_crown",
)

HOLONIC_VARIATION_ORDER: tuple[str, ...] = (
    "F2_holonic_multiscale",
    "F2_holonic_apex",
    "F5_apex_holonic",
)

ARSENAL32_VARIATION_ORDER: tuple[str, ...] = (
    "F4_arsenal32",
    "F5_apex_arsenal32",
)

NOISE_VARIATION_ORDER: tuple[str, ...] = (
    "F5_apex_noise_disentangled",
    "F5_apex_ultimate_sota",
)

INTERLOOP_VARIATION_ORDER: tuple[str, ...] = (
    "F1_interloop",
    "F2_interloop",
    "F3_interloop",
    "F4_interloop",
    "F5_apex_interloop",
)

CONSCIOUS_VARIATION_ORDER: tuple[str, ...] = (
    "F1_conscious",
    "F2_conscious",
    "F3_conscious",
    "F4_conscious",
    "F5_apex_conscious",
)

GAUGE_VARIATION_ORDER: tuple[str, ...] = (
    "F1_gauge",
    "F2_gauge",
    "F3_gauge",
    "F4_gauge",
    "F5_apex_gauge",
)

APEX_SYNTHESIS_VARIATION_ORDER: tuple[str, ...] = (
    "F1_apex_synthesis",
    "F2_apex_synthesis",
    "F3_apex_synthesis",
    "F4_apex_synthesis",
    "F5_apex_synthesis",
    "3MEM_M8_apex_synthesis",
)

OMNI_5FAM_VARIATION_ORDER: tuple[str, ...] = ("MARS_TITAN_OMNI_5FAM_APEX",)

EXTENDED_CHAMPION_ORDER: tuple[str, ...] = (
    *CHAMPION_ORDER,
    *HOLONIC_VARIATION_ORDER,
    *ARSENAL32_VARIATION_ORDER,
    *NOISE_VARIATION_ORDER,
    *INTERLOOP_VARIATION_ORDER,
    *CONSCIOUS_VARIATION_ORDER,
    *GAUGE_VARIATION_ORDER,
    *APEX_SYNTHESIS_VARIATION_ORDER,
    *OMNI_5FAM_VARIATION_ORDER,
)

HARD_GROSS_FLOOR_MIN: float = 0.65

FOUR_FAM_STAGE6_KEYS: tuple[str, ...] = (
    "F1_super_champ",
    "F2_super_champ",
    "F3_super_champ",
    "F4_super_champ",
)

FIVE_FAM_STAGE6_KEYS: tuple[str, ...] = (
    "F1_super_champ",
    "F2_super_champ",
    "F3_super_champ",
    "F4_super_champ",
    "F5_super_champ",
)

WAVE6A_ARCH_KEYS: tuple[str, ...] = (
    "W6_student_t_surprise",
    "W6_f2_phase_demod",
    "W6_f3_ortho_simplex",
    "W6_f4_precision_consensus",
)

WAVE6A_PRESETS: dict[str, dict[str, list[str]]] = {
    "all_arch": {
        "F1_super_champ": ["W6_student_t_surprise"],
        "F2_super_champ": ["W6_f2_phase_demod"],
        "F3_super_champ": ["W6_f3_ortho_simplex"],
        "F4_super_champ": ["W6_f4_precision_consensus"],
        "3MEM_M7_crown": ["W6_student_t_surprise"],
        "3MEM_M8_super_crown": ["W6_student_t_surprise"],
    },
    "all_with_loss": {
        "F1_super_champ": ["W6_student_t_surprise", "W6_tail_mono_loss"],
        "F2_super_champ": ["W6_f2_phase_demod", "W6_tail_mono_loss"],
        "F3_super_champ": ["W6_f3_ortho_simplex", "W6_tail_mono_loss"],
        "F4_super_champ": ["W6_f4_precision_consensus", "W6_tail_mono_loss"],
        "F5_super_champ": ["W6_tail_mono_loss"],
        "3MEM_M7_crown": ["W6_student_t_surprise", "W6_tail_mono_loss"],
        "3MEM_M8_super_crown": ["W6_student_t_surprise", "W6_tail_mono_loss"],
    },
}


def parse_wave6a_map(raw: str | None) -> dict[str, list[str]]:
    """Parse opt-in `--wave6a-map` (empty, preset name, JSON string, or path to JSON file)."""
    if not raw or not str(raw).strip():
        return {}
    s = str(raw).strip()
    if s in WAVE6A_PRESETS:
        return {k: list(v) for k, v in WAVE6A_PRESETS[s].items()}
    p = Path(s)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
    else:
        data = json.loads(s)
    if not isinstance(data, Mapping):
        raise ValueError("--wave6a-map must resolve to a JSON object mapping champion_id -> list")
    out: dict[str, list[str]] = {}
    for k, v in data.items():
        out[str(k)] = [str(x) for x in v] if isinstance(v, list | tuple) else [str(v)]
    return out


REGIME_META: dict[str, dict[str, Any]] = {
    "US_2013": dict(market="US", default_epochs=6, stamp_tax_bps=0.0, periods_per_year=252.0),
    "CN_2013": dict(market="CN", default_epochs=8, stamp_tax_bps=10.0, periods_per_year=252.0),
    "US_2015": dict(market="US", default_epochs=6, stamp_tax_bps=0.0, periods_per_year=252.0),
    "CRYPTO_2017": dict(
        market="CRYPTO",
        default_epochs=6,
        stamp_tax_bps=0.0,
        taker_fee_bps=4.0,
        periods_per_year=365.0,
        t_plus_1_lock=False,
    ),
    "CRYPTO_2020": dict(
        market="CRYPTO",
        default_epochs=6,
        stamp_tax_bps=0.0,
        taker_fee_bps=4.0,
        periods_per_year=365.0,
        t_plus_1_lock=False,
    ),
}

DEFAULT_RL_PROJECTOR_CFG: SafeProjectorConfig = SafeProjectorConfig(
    gross_limit=1.0,
    pos_cap=0.05,
    neutral_tol=1e-4,
    turnover_budget=0.50,
    max_participation=0.05,
    aum_usd=50_000_000.0,
    ood_threshold=1.2,
    ood_beta=1.0,
    ood_min_scale=0.10,
)


@dataclass(frozen=True)
class SuperChampionSpec:
    champion_id: str
    kind: Literal["family", "3mem", "f5", "omni"]
    family: str
    variant: str
    mm_arm: str
    dca_mode: str | None
    dca_use_mhc: bool
    carbon_adapter: str | None
    use_cautious_ortho: bool
    use_fisher_soup: bool
    use_periodic_asam: bool
    asam_rho: float
    agc_mode: Literal["all", "off", "exclude_f4"]
    bptt_steps: int
    base_lr: float
    weight_decay: float
    w_crps: float
    w_churn: float
    w_latent_cov: float
    use_polar_head: bool
    use_diff_xasset_attn: bool
    max_loops: int
    use_grpo_loto_loss: bool
    w_grpo_loto: float
    use_holonic_multiscale: bool = False
    use_holonic_apex: bool = False
    use_arsenal32: bool = False
    use_extreme_noise_filter: bool = False
    use_regime_gated_ttc: bool = False
    use_interloop: bool = False
    use_conscious: bool = False
    use_gauge: bool = False
    use_apex_synthesis: bool = False


def resolve_champion_spec(
    champion_id: str,
    regime: str,
    market: str,
    *,
    innovations_off: bool = False,
) -> SuperChampionSpec:
    """Resolve regime- and market-specific Super-Champion (or innovations-OFF baseline) recipe."""
    spec = _resolve_champion_spec_on(champion_id, regime, market)
    if not innovations_off:
        return spec
    off_variant = (
        "F5_apex_agentic"
        if spec.variant
        in (
            "F5_apex_holonic",
            "F5_apex_arsenal32",
            "F5_apex_noise_disentangled",
            "F5_apex_ultimate_sota",
        )
        else spec.variant
    )
    return replace(
        spec,
        variant=off_variant,
        mm_arm="MM0_base_set_fusion",
        dca_mode=None,
        dca_use_mhc=False,
        carbon_adapter=None,
        use_cautious_ortho=False,
        use_fisher_soup=False,
        use_periodic_asam=False,
        asam_rho=0.0,
        agc_mode="off",
        use_polar_head=False,
        use_diff_xasset_attn=False,
        use_grpo_loto_loss=False,
        w_grpo_loto=0.0,
        use_holonic_multiscale=False,
        use_holonic_apex=False,
        use_arsenal32=False,
        use_extreme_noise_filter=False,
        use_regime_gated_ttc=False,
        use_interloop=False,
        use_conscious=False,
        use_gauge=False,
        use_apex_synthesis=False,
    )


def _resolve_champion_spec_on(champion_id: str, regime: str, market: str) -> SuperChampionSpec:
    """Resolve regime- and market-specific Super-Champion recipe per `#451`."""
    _interloop_base_map = {
        "F1_interloop": "F1_super_champ",
        "F2_interloop": "F2_super_champ",
        "F3_interloop": "F3_super_champ",
        "F4_interloop": "F4_super_champ",
        "F5_apex_interloop": "F5_super_champ",
    }
    if champion_id in _interloop_base_map:
        base_s = _resolve_champion_spec_on(_interloop_base_map[champion_id], regime, market)
        return replace(base_s, champion_id=champion_id, use_interloop=True)
    _conscious_base_map = {
        "F1_conscious": "F1_super_champ",
        "F2_conscious": "F2_super_champ",
        "F3_conscious": "F3_super_champ",
        "F4_conscious": "F4_super_champ",
        "F5_apex_conscious": "F5_super_champ",
    }
    if champion_id in _conscious_base_map:
        base_s = _resolve_champion_spec_on(_conscious_base_map[champion_id], regime, market)
        return replace(base_s, champion_id=champion_id, use_conscious=True)
    _gauge_base_map = {
        "F1_gauge": "F1_super_champ",
        "F2_gauge": "F2_super_champ",
        "F3_gauge": "F3_super_champ",
        "F4_gauge": "F4_super_champ",
        "F5_apex_gauge": "F5_super_champ",
    }
    if champion_id in _gauge_base_map:
        base_s = _resolve_champion_spec_on(_gauge_base_map[champion_id], regime, market)
        return replace(base_s, champion_id=champion_id, use_gauge=True)
    _apex_synthesis_base_map = {
        "F1_apex_synthesis": "F1_super_champ",
        "F2_apex_synthesis": "F2_super_champ",
        "F3_apex_synthesis": "F3_super_champ",
        "F4_apex_synthesis": "F4_super_champ",
        "F5_apex_synthesis": "F5_super_champ",
        "3MEM_M8_apex_synthesis": "3MEM_M8_super_crown",
    }
    if champion_id in _apex_synthesis_base_map:
        base_s = _resolve_champion_spec_on(_apex_synthesis_base_map[champion_id], regime, market)
        return replace(base_s, champion_id=champion_id, use_apex_synthesis=True)
    is_us13 = regime == "US_2013"
    is_cn = market == "CN"

    if champion_id == "F1_super_champ":
        return SuperChampionSpec(
            champion_id=champion_id,
            kind="family",
            family="titans_original",
            variant="t15b_full_v2",
            mm_arm="MM1_staleness_evidential" if is_us13 else "MM3_full_cm_align_drop",
            dca_mode=None,
            dca_use_mhc=False,
            carbon_adapter="whitened_ortho_head",
            use_cautious_ortho=True,
            use_fisher_soup=True,
            use_periodic_asam=True,
            asam_rho=0.05,
            agc_mode="all",
            bptt_steps=2,
            base_lr=1.0e-3,
            weight_decay=1.0e-2,
            w_crps=2.0,
            w_churn=0.0,
            w_latent_cov=0.0,
            use_polar_head=False,
            use_diff_xasset_attn=False,
            max_loops=2,
            use_grpo_loto_loss=False,
            w_grpo_loto=0.0,
        )

    if champion_id in ("F2_super_champ", "F2_holonic_multiscale", "F2_holonic_apex"):
        return SuperChampionSpec(
            champion_id=champion_id,
            kind="family",
            family="holographic_brain",
            variant="nb_v2_fhrr_lgn_pi",
            mm_arm="MM0_base_set_fusion" if is_us13 else "MM3_full_cm_align_drop",
            dca_mode="grn_v3_dynamic",
            dca_use_mhc=False,
            carbon_adapter="f2_ghrr" if is_cn else "f2_clifford",
            use_cautious_ortho=False,
            use_fisher_soup=False,
            use_periodic_asam=False,
            asam_rho=0.0,
            agc_mode="all",
            bptt_steps=1,
            base_lr=1.0e-3,
            weight_decay=1.0e-2,
            w_crps=2.0,
            w_churn=0.03,
            w_latent_cov=0.02,
            use_polar_head=True,
            use_diff_xasset_attn=False,
            max_loops=2,
            use_grpo_loto_loss=False,
            w_grpo_loto=0.0,
            use_holonic_multiscale=(champion_id in ("F2_holonic_multiscale", "F2_holonic_apex")),
            use_holonic_apex=(champion_id == "F2_holonic_apex"),
        )

    if champion_id == "F3_super_champ":
        return SuperChampionSpec(
            champion_id=champion_id,
            kind="family",
            family="mmarrs_titan",
            variant="v14c_tied_xasset_cf",
            mm_arm="MM2_crossmodal_interact" if is_us13 else "MM3_full_cm_align_drop",
            dca_mode="grn_v3_dynamic",
            dca_use_mhc=True,
            carbon_adapter="f3_sigmoid_moe",
            use_cautious_ortho=False,
            use_fisher_soup=False,
            use_periodic_asam=True,
            asam_rho=0.05,
            agc_mode="all",
            bptt_steps=2,
            base_lr=8.0e-4,
            weight_decay=1.0e-2,
            w_crps=2.0,
            w_churn=0.0,
            w_latent_cov=0.0,
            use_polar_head=False,
            use_diff_xasset_attn=True,
            max_loops=2,
            use_grpo_loto_loss=False,
            w_grpo_loto=0.0,
        )

    if champion_id in ("F4_super_champ", "F4_arsenal32"):
        return SuperChampionSpec(
            champion_id=champion_id,
            kind="family",
            family="titans_cognitive_core",
            variant="cog_v2_10tools_soft_k3",
            mm_arm="MM1_staleness_evidential" if is_us13 else "MM3_full_cm_align_drop",
            # Explicitly D2_dca=OFF on F4; D1_static on CN / US_2015 per #451!
            dca_mode=None if is_us13 else "grn_v1_static",
            dca_use_mhc=False,
            carbon_adapter="f4_tools_v3_grpo",
            use_cautious_ortho=False,
            use_fisher_soup=False,
            use_periodic_asam=False,
            asam_rho=0.0,
            agc_mode="exclude_f4",
            bptt_steps=2,
            base_lr=8.0e-4,
            weight_decay=1.0e-2,
            w_crps=2.0,
            w_churn=0.0,
            w_latent_cov=0.0,
            use_polar_head=False,
            use_diff_xasset_attn=False,
            max_loops=2,
            use_grpo_loto_loss=True,
            w_grpo_loto=0.15,
            use_arsenal32=(champion_id == "F4_arsenal32"),
        )

    if champion_id in (
        "F5_super_champ",
        "F5_apex_holonic",
        "F5_apex_arsenal32",
        "F5_apex_noise_disentangled",
        "F5_apex_ultimate_sota",
    ):
        is_ult_f5 = champion_id == "F5_apex_ultimate_sota"
        is_hol_f5 = (champion_id == "F5_apex_holonic") or is_ult_f5
        is_ars_f5 = (champion_id == "F5_apex_arsenal32") or is_ult_f5
        is_noise_f5 = (champion_id == "F5_apex_noise_disentangled") or is_ult_f5
        f5_v = (
            "F5_apex_ultimate_sota"
            if is_ult_f5
            else (
                "F5_apex_holonic"
                if champion_id == "F5_apex_holonic"
                else (
                    "F5_apex_arsenal32"
                    if champion_id == "F5_apex_arsenal32"
                    else (
                        "F5_apex_noise_disentangled"
                        if champion_id == "F5_apex_noise_disentangled"
                        else "F5_apex_agentic"
                    )
                )
            )
        )
        return SuperChampionSpec(
            champion_id=champion_id,
            kind="f5",
            family="f5_apex_agentic",
            variant=f5_v,
            mm_arm="MM3_full_cm_align_drop",
            dca_mode=None,
            dca_use_mhc=False,
            carbon_adapter=None,
            use_cautious_ortho=True,
            use_fisher_soup=True,
            use_periodic_asam=False,
            asam_rho=0.0,
            agc_mode="exclude_f4",
            bptt_steps=2,
            base_lr=1.0e-3,
            weight_decay=1.0e-2,
            w_crps=2.0,
            w_churn=0.0,
            w_latent_cov=0.0,
            use_polar_head=False,
            use_diff_xasset_attn=False,
            max_loops=3,
            use_grpo_loto_loss=False,
            w_grpo_loto=0.0,
            use_holonic_multiscale=is_hol_f5,
            use_arsenal32=is_ars_f5,
            use_extreme_noise_filter=is_noise_f5,
            use_regime_gated_ttc=is_noise_f5,
        )

    if champion_id == "3MEM_M5_baseline":
        return SuperChampionSpec(
            champion_id=champion_id,
            kind="3mem",
            family="mars_titan_3mem",
            variant="M5_mars_titan_v3_unified",
            mm_arm="MM3_full_cm_align_drop",
            dca_mode=None,
            dca_use_mhc=False,
            carbon_adapter=None,
            use_cautious_ortho=False,
            use_fisher_soup=False,
            use_periodic_asam=False,
            asam_rho=0.0,
            agc_mode="exclude_f4",
            bptt_steps=2,
            base_lr=1.0e-3,
            weight_decay=1.0e-2,
            w_crps=2.0,
            w_churn=0.0,
            w_latent_cov=0.0,
            use_polar_head=False,
            use_diff_xasset_attn=False,
            max_loops=2,
            use_grpo_loto_loss=False,
            w_grpo_loto=0.0,
        )

    if champion_id == "3MEM_M7_crown":
        return SuperChampionSpec(
            champion_id=champion_id,
            kind="3mem",
            family="mars_titan_3mem",
            variant="M7_mars_titan_v4_crown",
            mm_arm="MM3_full_cm_align_drop",
            dca_mode=None,
            dca_use_mhc=False,
            carbon_adapter=None,
            use_cautious_ortho=False,
            use_fisher_soup=False,
            use_periodic_asam=False,
            asam_rho=0.0,
            agc_mode="exclude_f4",
            bptt_steps=2,
            base_lr=1.0e-3,
            weight_decay=1.0e-2,
            w_crps=2.0,
            w_churn=0.0,
            w_latent_cov=0.0,
            use_polar_head=False,
            use_diff_xasset_attn=False,
            max_loops=2,
            use_grpo_loto_loss=False,
            w_grpo_loto=0.0,
        )

    if champion_id == "3MEM_M8_super_crown":
        return SuperChampionSpec(
            champion_id=champion_id,
            kind="3mem",
            family="mars_titan_3mem",
            variant="M5_mars_titan_v3_unified" if is_cn else "M7_mars_titan_v4_crown",
            mm_arm="MM3_full_cm_align_drop",
            dca_mode=None,
            dca_use_mhc=False,
            carbon_adapter="whitened_ortho_head",
            use_cautious_ortho=True,
            use_fisher_soup=True,
            use_periodic_asam=False,
            asam_rho=0.0,
            agc_mode="exclude_f4",
            bptt_steps=2,
            base_lr=1.0e-3,
            weight_decay=1.0e-2,
            w_crps=2.0,
            w_churn=0.0,
            w_latent_cov=0.0,
            use_polar_head=False,
            use_diff_xasset_attn=False,
            max_loops=2,
            use_grpo_loto_loss=False,
            w_grpo_loto=0.0,
        )

    if champion_id == "MARS_TITAN_OMNI_5FAM_APEX":
        return SuperChampionSpec(
            champion_id=champion_id,
            kind="omni",
            family="omni_5fam_apex",
            variant="MARS_TITAN_OMNI_5FAM_APEX",
            mm_arm="MM3_full_cm_align_drop",
            dca_mode=None,
            dca_use_mhc=False,
            carbon_adapter=None,
            use_cautious_ortho=True,
            use_fisher_soup=True,
            use_periodic_asam=False,
            asam_rho=0.0,
            agc_mode="exclude_f4",
            bptt_steps=2,
            base_lr=8.0e-4,
            weight_decay=1.0e-2,
            w_crps=2.0,
            w_churn=0.0,
            w_latent_cov=0.0,
            use_polar_head=False,
            use_diff_xasset_attn=False,
            max_loops=2,
            use_grpo_loto_loss=False,
            w_grpo_loto=0.0,
        )

    raise ValueError(f"Unknown champion_id {champion_id!r}; valid: {EXTENDED_CHAMPION_ORDER}")


# ---------------------------------------------------------------------------
# Strict RFC-8259 JSON & Resume-Safe RFC-1952 `.jsonl.gz` Utilities
# ---------------------------------------------------------------------------


def _json_clean(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool | str | int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_json_clean(x) for x in obj.tolist()]
    if isinstance(obj, torch.Tensor):
        return _json_clean(obj.detach().cpu().tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_clean(x) for x in obj]
    return str(obj)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(_json_clean(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def load_done_gz(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return done
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            rid = rec.get("record_id")
            if rid is not None:
                done[str(rid)] = rec
    return done


def append_record_gz(path: Path, rec: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_json_clean(rec), sort_keys=True, separators=(",", ":"), allow_nan=False)
    payload = (line + "\n").encode("utf-8")
    with (
        path.open("ab") as raw_fh,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, compresslevel=6, mtime=0) as gz_fh,
    ):
        gz_fh.write(payload)
        gz_fh.flush()


_MIN_VALID_EPOCH_DAY: int = -25_567  # 1900-01-01 floor (rejects INT64_MIN / NaT wrap)


def _extract_verified_session_day(raw_d: Any, *, split_name: str, key_name: str) -> int:
    """Validate one strictly integral, finite, uniform pre-2024 session day."""
    if isinstance(raw_d, bool):
        raise RuntimeError(f"SEAL VIOLATION in {split_name}: boolean {key_name}={raw_d!r}")
    if isinstance(raw_d, (int, np.integer)):
        dv = int(raw_d)
        if dv < _MIN_VALID_EPOCH_DAY or dv >= PRE_2024_DAY_LIMIT:
            raise RuntimeError(
                f"SEAL VIOLATION in {split_name}: {key_name}={dv} outside "
                f"[{_MIN_VALID_EPOCH_DAY}, {PRE_2024_DAY_LIMIT})"
            )
        return dv
    if isinstance(raw_d, torch.Tensor):
        if raw_d.numel() == 0:
            raise RuntimeError(f"SEAL VIOLATION in {split_name}: empty tensor {key_name}")
        if raw_d.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
            raise RuntimeError(
                f"SEAL VIOLATION in {split_name}: non-integral tensor "
                f"{key_name} dtype={raw_d.dtype}"
            )
        flat = raw_d.detach().reshape(-1)
        t_min, t_max = torch.aminmax(flat)
        dv_min, dv_max = (int(v) for v in torch.stack([t_min, t_max]).tolist())
        if dv_min < _MIN_VALID_EPOCH_DAY or dv_max >= PRE_2024_DAY_LIMIT:
            raise RuntimeError(
                f"SEAL VIOLATION in {split_name}: {key_name}={dv_max} >= {PRE_2024_DAY_LIMIT}"
            )
        if dv_min != dv_max:
            raise RuntimeError(
                f"SEAL VIOLATION in {split_name}: mixed {key_name} values [{dv_min}, {dv_max}]"
            )
        return dv_max
    if isinstance(raw_d, np.ndarray):
        if raw_d.size == 0:
            raise RuntimeError(f"SEAL VIOLATION in {split_name}: empty ndarray {key_name}")
        if raw_d.dtype == np.bool_ or not np.issubdtype(raw_d.dtype, np.integer):
            raise RuntimeError(
                f"SEAL VIOLATION in {split_name}: non-integral ndarray "
                f"{key_name} dtype={raw_d.dtype}"
            )
        dv_max = int(np.max(raw_d))
        dv_min = int(np.min(raw_d))
        if dv_min < _MIN_VALID_EPOCH_DAY or dv_max >= PRE_2024_DAY_LIMIT:
            raise RuntimeError(
                f"SEAL VIOLATION in {split_name}: {key_name}={dv_max} >= {PRE_2024_DAY_LIMIT}"
            )
        if dv_min != dv_max:
            raise RuntimeError(
                f"SEAL VIOLATION in {split_name}: mixed {key_name} values [{dv_min}, {dv_max}]"
            )
        return dv_max
    if isinstance(raw_d, (list, tuple)):
        if not raw_d:
            raise RuntimeError(f"SEAL VIOLATION in {split_name}: empty sequence {key_name}")
        vals: list[int] = []
        for elem in raw_d:
            if isinstance(elem, bool) or not isinstance(elem, (int, np.integer)):
                raise RuntimeError(
                    f"SEAL VIOLATION in {split_name}: non-integral element {elem!r} in {key_name}"
                )
            vals.append(int(elem))
        dv_max = max(vals)
        dv_min = min(vals)
        if dv_min < _MIN_VALID_EPOCH_DAY or dv_max >= PRE_2024_DAY_LIMIT:
            raise RuntimeError(
                f"SEAL VIOLATION in {split_name}: {key_name}={dv_max} >= {PRE_2024_DAY_LIMIT}"
            )
        if dv_min != dv_max:
            raise RuntimeError(
                f"SEAL VIOLATION in {split_name}: mixed {key_name} values [{dv_min}, {dv_max}]"
            )
        return dv_max
    raise RuntimeError(
        f"SEAL VIOLATION in {split_name}: invalid {key_name}={raw_d!r} ({type(raw_d).__name__})"
    )


def validate_mode_a_bitemporal_seal_ns(
    decision_ts_ns: Any | None = None,
    matured_at_ts_ns: Any | None = None,
    *,
    label_horizon_days: int = 0,
) -> None:
    """Fail-closed Mode-A bitemporal seal rejecting `NaT`/`INT64_MIN` & `>= 2024-01-01Z`."""
    from mars_titan.v15.contracts.types import (
        EARLIEST_PRE_1926_TS_NS,
        INT64_MAX,
        PADDING_TS_NS,
        SEAL_CUTOFF_TS_NS,
        SealViolationError,
    )

    if (
        isinstance(label_horizon_days, bool)
        or not isinstance(label_horizon_days, int | np.integer)
        or int(label_horizon_days) < 0
    ):
        raise ValueError(f"label_horizon_days must be int >= 0; got {label_horizon_days!r}")
    eff_h_days = int(label_horizon_days)

    def _coerce_ns_1d(raw_ts: Any, field_name: str) -> np.ndarray:
        if isinstance(raw_ts, bool | np.bool_):
            raise SealViolationError(
                f"MODE-A SEAL VIOLATION: boolean {field_name}={raw_ts!r} forbidden"
            )
        if isinstance(raw_ts, torch.Tensor):
            if raw_ts.dtype == torch.bool or raw_ts.is_floating_point() or raw_ts.is_complex():
                raise SealViolationError(
                    f"MODE-A SEAL VIOLATION: non-integral tensor {field_name} dtype={raw_ts.dtype}"
                )
            arr = raw_ts.detach().cpu().numpy()
        else:
            arr = np.asarray(raw_ts)
        if np.issubdtype(arr.dtype, np.datetime64):
            if bool(np.isnat(arr).any()):
                raise SealViolationError(f"MODE-A SEAL VIOLATION: NaT detected in {field_name}")
            arr_i64 = arr.astype("datetime64[ns]").astype(np.int64)
        else:
            if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
                raise SealViolationError(
                    f"MODE-A SEAL VIOLATION: {field_name} requires int64/datetime64, "
                    f"got dtype={arr.dtype}"
                )
            if arr.dtype == np.uint64 and arr.size > 0 and bool(np.any(arr > np.uint64(INT64_MAX))):
                raise SealViolationError(f"MODE-A SEAL VIOLATION: uint64 overflow in {field_name}")
            arr_i64 = arr.astype(np.int64, copy=False)
        flat = arr_i64.reshape(-1)
        if flat.size > 0:
            min_ts = int(np.min(flat))
            if min_ts <= int(PADDING_TS_NS) or min_ts < int(EARLIEST_PRE_1926_TS_NS):
                raise SealViolationError(
                    f"MODE-A SEAL VIOLATION: NaT / sentinel / pre-1850 timestamp "
                    f"min({field_name})={min_ts}"
                )
        return flat

    dec_arr: np.ndarray | None = None
    if decision_ts_ns is not None:
        dec_arr = _coerce_ns_1d(decision_ts_ns, "decision_ts_ns")
        if dec_arr.size > 0:
            max_dec = int(np.max(dec_arr))
            if max_dec >= int(SEAL_CUTOFF_TS_NS):
                raise SealViolationError(
                    f"HOLD-OUT MODE-A BITEMPORAL SEAL VIOLATION: max(decision_ts_ns)={max_dec} "
                    f">= SEAL_CUTOFF_TS_NS={SEAL_CUTOFF_TS_NS}"
                )
            if eff_h_days > 0 and matured_at_ts_ns is None:
                implied_mat = max_dec + eff_h_days * 86_400_000_000_000
                if implied_mat >= int(SEAL_CUTOFF_TS_NS):
                    raise SealViolationError(
                        "HOLD-OUT MODE-A MATURITY SEAL VIOLATION: "
                        f"max(decision_ts_ns)+{eff_h_days}d={implied_mat} "
                        f">= SEAL_CUTOFF_TS_NS={SEAL_CUTOFF_TS_NS}"
                    )
    if matured_at_ts_ns is not None:
        mat_arr = _coerce_ns_1d(matured_at_ts_ns, "matured_at_ts_ns")
        if mat_arr.size > 0 and int(np.max(mat_arr)) >= int(SEAL_CUTOFF_TS_NS):
            raise SealViolationError(
                "HOLD-OUT MODE-A MATURITY SEAL VIOLATION: "
                f"max(matured_at_ts_ns)={int(np.max(mat_arr))} "
                f">= SEAL_CUTOFF_TS_NS={SEAL_CUTOFF_TS_NS}"
            )
        if dec_arr is not None:
            if dec_arr.size != mat_arr.size:
                raise SealViolationError(
                    f"MODE-A BITEMPORAL SEAL SHAPE MISMATCH: decision_ts_ns({dec_arr.size}) != "
                    f"matured_at_ts_ns({mat_arr.size})"
                )
            if dec_arr.size > 0 and bool(np.any(mat_arr < dec_arr)):
                raise SealViolationError(
                    "MODE-A BITEMPORAL SEAL CAUSALITY VIOLATION: matured_at_ts_ns < decision_ts_ns"
                )


def _validate_pre2024_session_epochs_i64(
    raw_epochs: Any,
    *,
    source_label: str,
) -> np.ndarray:
    """Validate 1D `session_epochs` in full `np.int64` BEFORE any narrowing (`CE-03`)."""
    arr_raw = np.asarray(raw_epochs)
    if arr_raw.ndim != 1 or arr_raw.size == 0:
        raise RuntimeError(
            f"SEAL VIOLATION in {source_label}: invalid session_epochs "
            f"(shape={arr_raw.shape}, dtype={arr_raw.dtype})"
        )
    if np.issubdtype(arr_raw.dtype, np.datetime64):
        if bool(np.isnat(arr_raw).any()):
            raise RuntimeError(f"SEAL VIOLATION in {source_label}: NaT in session_epochs")
        dt_unit = np.datetime_data(arr_raw.dtype)[0]
        if dt_unit in ("Y", "M", "W", "D") and bool(
            (arr_raw >= np.datetime64("2024-01-01", dt_unit)).any()
        ):
            raise RuntimeError(f"SEAL VIOLATION in {source_label}: session_epochs >= 2024-01-01")
        arr_i64 = arr_raw.astype("datetime64[D]").astype(np.int64)
    else:
        if arr_raw.dtype == np.bool_ or not np.issubdtype(arr_raw.dtype, np.integer):
            raise RuntimeError(
                f"SEAL VIOLATION in {source_label}: non-integral session_epochs "
                f"dtype={arr_raw.dtype}"
            )
        if arr_raw.dtype == np.uint64 and bool(np.any(arr_raw > np.uint64((1 << 63) - 1))):
            raise RuntimeError(
                f"SEAL VIOLATION in {source_label}: uint64 overflow in session_epochs"
            )
        arr_i64 = np.asarray(arr_raw, dtype=np.int64)
    min_ep = int(np.min(arr_i64))
    max_ep = int(np.max(arr_i64))
    if min_ep < _MIN_VALID_EPOCH_DAY or max_ep >= PRE_2024_DAY_LIMIT:
        raise RuntimeError(
            f"SEAL VIOLATION in {source_label}: session_epochs range [{min_ep}, {max_ep}] "
            f"outside [{_MIN_VALID_EPOCH_DAY}, {PRE_2024_DAY_LIMIT})"
        )
    return arr_i64


@dataclass(frozen=True)
class TrainerDatasetFingerprint:
    """Immutable Mode-A dataset fingerprint enforcing `< 2024-01-01Z` decision & maturity seals."""

    market: str
    regime: str
    dataset_sha256: str
    max_epoch_day: int
    pre_2024_sealed: bool
    n_train: int
    n_val: int
    n_cal: int
    n_eval: int
    split_day_ranges: dict[str, tuple[int, int]]
    dims: dict[str, int]
    label_horizon: int
    purge_days: int
    embargo_days: int


def compute_shared_dataset_fingerprint(
    splits: Mapping[str, Any],
    *,
    market: str,
    regime: str,
    external_multimodal_sha256: str | None = None,
    master_v8_sha256: str | None = None,
    label_horizon: int = 1,
    purge_days: int | None = None,
    embargo_days: int = 5,
) -> TrainerDatasetFingerprint:
    """Compute Mode-A `dataset_sha256` enforcing `day_int + label_horizon < 19723` (`CE-03`)."""
    from mars_titan.v15.contracts.types import SealViolationError

    if market not in VALID_MARKETS:
        raise ValueError(f"FM-8 invalid market {market!r}; valid: {VALID_MARKETS}")
    if isinstance(label_horizon, bool) or not isinstance(label_horizon, int) or label_horizon < 1:
        raise ValueError(f"label_horizon must be int >= 1, got {label_horizon!r}")
    eff_label_horizon = int(label_horizon)
    if purge_days is not None and (isinstance(purge_days, bool) or not isinstance(purge_days, int)):
        raise ValueError(f"purge_days must be int or None, got {purge_days!r}")
    eff_purge = eff_label_horizon if purge_days is None else int(purge_days)
    if isinstance(embargo_days, bool) or not isinstance(embargo_days, int) or embargo_days < 0:
        raise ValueError(f"embargo_days must be int >= 0, got {embargo_days!r}")
    eff_embargo = int(embargo_days)
    if eff_purge < eff_label_horizon:
        raise ValueError(f"purge_days ({eff_purge}) must be >= label_horizon ({eff_label_horizon})")
    min_gap_days = eff_purge + eff_embargo

    h = hashlib.sha256()
    h.update(
        f"MARS_TITAN_SHARED_DATASET_V1|{market}|{regime}|"
        f"H{eff_label_horizon}|P{eff_purge}|E{eff_embargo}|".encode()
    )
    ranges: dict[str, tuple[int, int]] = {}
    max_day = -1
    max_matured_day = -1
    prev_hi = -1
    for sp_name in ("train", "val", "cal", "eval"):
        sess_seq = splits.get(sp_name, [])
        days: list[int] = []
        for s_obj in sess_seq:
            if not isinstance(s_obj, Mapping):
                raise SealViolationError(
                    f"HOLD-OUT SEAL VIOLATION in {sp_name}: "
                    f"non-mapping session {type(s_obj).__name__}"
                )
            raw_d = s_obj.get("day_int", s_obj.get("session_day"))
            if raw_d is None:
                raise SealViolationError(
                    f"HOLD-OUT SEAL VIOLATION in {sp_name}: missing day_int/session_day"
                )
            try:
                d_val = _extract_verified_session_day(raw_d, split_name=sp_name, key_name="day_int")
            except RuntimeError as exc:
                raise SealViolationError(str(exc)) from exc
            d_ns = s_obj.get("decision_ts_ns")
            m_ns = s_obj.get("matured_at_ts_ns")
            if d_ns is not None or m_ns is not None:
                validate_mode_a_bitemporal_seal_ns(
                    d_ns,
                    m_ns,
                    label_horizon_days=(0 if m_ns is not None else eff_label_horizon),
                )
            if m_ns is None:
                mat_day = d_val + eff_label_horizon
                if mat_day >= PRE_2024_DAY_LIMIT:
                    raise SealViolationError(
                        f"HOLD-OUT MODE-A MATURITY SEAL VIOLATION in {sp_name}: "
                        f"day_int({d_val}) + label_horizon({eff_label_horizon}) = {mat_day} "
                        f">= {PRE_2024_DAY_LIMIT}"
                    )
                max_matured_day = max(max_matured_day, mat_day)
            else:
                max_matured_day = max(max_matured_day, d_val)
            days.append(d_val)
        if days:
            first_s = sess_seq[0]
            last_s = sess_seq[-1]
            n_a_first = (
                int(first_s["prices"].shape[0])
                if isinstance(first_s.get("prices"), torch.Tensor | np.ndarray)
                else 0
            )
            n_a_last = (
                int(last_s["prices"].shape[0])
                if isinstance(last_s.get("prices"), torch.Tensor | np.ndarray)
                else 0
            )
            lo_d, hi_d = min(days), max(days)
            if hi_d >= PRE_2024_DAY_LIMIT:
                raise SealViolationError(
                    f"HOLD-OUT SEAL VIOLATION in {sp_name}: max_day={hi_d} >= {PRE_2024_DAY_LIMIT}"
                )
            if prev_hi >= 0 and lo_d <= prev_hi + min_gap_days:
                raise SealViolationError(
                    f"PURGE/EMBARGO SEAL GAP VIOLATION in {sp_name}: "
                    f"lo_day={lo_d} <= prev_hi({prev_hi}) + {min_gap_days}"
                )
            prev_hi = hi_d
            max_day = max(max_day, hi_d)
            ranges[sp_name] = (lo_d, hi_d)
            h.update(f"{sp_name}:{len(days)}:{lo_d}:{hi_d}:{n_a_first}:{n_a_last}|".encode())
            h.update(json.dumps(days, separators=(",", ":")).encode("utf-8"))
        else:
            ranges[sp_name] = (0, 0)
            h.update(f"{sp_name}:0|".encode())

    dims = {str(k): int(v) for k, v in sorted(dict(splits.get("dims", {})).items())}
    h.update(json.dumps(dims, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    if external_multimodal_sha256:
        h.update(f"|ext_mm:{str(external_multimodal_sha256).strip()}".encode())
    eff_v8_sha = (
        str(master_v8_sha256).strip()
        if master_v8_sha256
        else (str(splits.get("master_v8_sha256")).strip() if splits.get("master_v8_sha256") else "")
    )
    if eff_v8_sha:
        h.update(f"|master_v8:{eff_v8_sha}".encode())
    return TrainerDatasetFingerprint(
        market=market,
        regime=regime,
        dataset_sha256=h.hexdigest(),
        max_epoch_day=max_day,
        pre_2024_sealed=(max_day < PRE_2024_DAY_LIMIT and max_matured_day < PRE_2024_DAY_LIMIT),
        n_train=len(splits.get("train", [])),
        n_val=len(splits.get("val", [])),
        n_cal=len(splits.get("cal", [])),
        n_eval=len(splits.get("eval", [])),
        split_day_ranges=ranges,
        dims=dims,
        label_horizon=eff_label_horizon,
        purge_days=eff_purge,
        embargo_days=eff_embargo,
    )


def _assert_pre2024_and_fm8(
    splits: Mapping[str, Any],
    expected_market: str,
    *,
    label_horizon_days: int = 0,
    allow_val_only_aliases: bool = False,
) -> int:
    if type(allow_val_only_aliases) is not bool:
        raise TypeError(
            "allow_val_only_aliases must be strict bool, "
            f"got {type(allow_val_only_aliases).__name__}"
        )
    if expected_market not in VALID_MARKETS:
        raise ValueError(f"FM-8 violation: invalid market {expected_market!r}")
    if str(splits.get("market", "")).upper() != expected_market:
        raise ValueError(
            f"FM-8 violation: splits market={splits.get('market')!r} != {expected_market!r}"
        )
    if (
        isinstance(label_horizon_days, bool)
        or not isinstance(label_horizon_days, int)
        or label_horizon_days < 0
    ):
        raise ValueError(f"label_horizon_days must be int >= 0, got {label_horizon_days!r}")
    raw_sp_h = splits.get("label_horizon_days", 0)
    eff_sp_h = (
        int(label_horizon_days)
        if label_horizon_days > 0
        else (int(raw_sp_h) if isinstance(raw_sp_h, int) and not isinstance(raw_sp_h, bool) else 0)
    )
    max_day = 0
    split_windows: list[tuple[str, int, int, int, int | None, int | None]] = []
    if allow_val_only_aliases:
        val_ref = splits.get("val")
        if splits.get("cal") is not val_ref or splits.get("eval") is not val_ref:
            raise RuntimeError(
                "VAL_ONLY_ALIAS_CONTRACT_VIOLATION: allow_val_only_aliases=True requires "
                "splits['cal'] is splits['val'] and splits['eval'] is splits['val']"
            )
        checked_splits: tuple[str, ...] = ("train", "val")
    else:
        checked_splits = ("train", "val", "cal", "eval")
    for split_name in checked_splits:
        sp_min_day: int | None = None
        sp_max_day: int | None = None
        sp_max_mat_day: int | None = None
        sp_min_dec_ns: int | None = None
        sp_max_mat_ns: int | None = None
        for sess in splits.get(split_name, []):
            has_day = False
            sess_day: int | None = None
            for key_name in ("day_int", "session_day"):
                if key_name in sess and sess[key_name] is not None:
                    dv = _extract_verified_session_day(
                        sess[key_name], split_name=split_name, key_name=key_name
                    )
                    if sess_day is not None and dv != sess_day:
                        raise RuntimeError(
                            f"SEAL VIOLATION in {split_name}: "
                            f"day_int={sess_day} != session_day={dv}"
                        )
                    sess_day = dv
                    has_day = True
            if not has_day or sess_day is None:
                raise RuntimeError(
                    f"SEAL VIOLATION in {split_name}: missing required day_int/session_day"
                )
            d_ns = sess.get("decision_ts_ns")
            m_ns = sess.get("matured_at_ts_ns")
            raw_sess_h = sess.get("label_horizon_days")
            sess_h = (
                int(raw_sess_h)
                if isinstance(raw_sess_h, int) and not isinstance(raw_sess_h, bool)
                else eff_sp_h
            )
            if d_ns is not None or m_ns is not None:
                try:
                    validate_mode_a_bitemporal_seal_ns(
                        d_ns,
                        m_ns,
                        label_horizon_days=(0 if m_ns is not None else max(0, sess_h)),
                    )
                except ValueError as exc:
                    raise RuntimeError(f"SEAL VIOLATION in {split_name}: {exc}") from exc
            elif sess_h > 0 and (sess_day + sess_h) >= PRE_2024_DAY_LIMIT:
                raise RuntimeError(
                    f"SEAL VIOLATION in {split_name}: day_int={sess_day} + "
                    f"label_horizon_days={sess_h} >= {PRE_2024_DAY_LIMIT}"
                )
            sess_mat_day = sess_day + max(0, sess_h)
            if m_ns is not None:
                m_ns_int = int(m_ns.item()) if isinstance(m_ns, torch.Tensor) else int(m_ns)
                sp_max_mat_ns = m_ns_int if sp_max_mat_ns is None else max(sp_max_mat_ns, m_ns_int)
                sess_mat_day = max(sess_mat_day, m_ns_int // 86_400_000_000_000)
            if d_ns is not None:
                d_ns_int = int(d_ns.item()) if isinstance(d_ns, torch.Tensor) else int(d_ns)
                sp_min_dec_ns = d_ns_int if sp_min_dec_ns is None else min(sp_min_dec_ns, d_ns_int)
            sp_min_day = sess_day if sp_min_day is None else min(sp_min_day, sess_day)
            sp_max_day = sess_day if sp_max_day is None else max(sp_max_day, sess_day)
            sp_max_mat_day = (
                sess_mat_day if sp_max_mat_day is None else max(sp_max_mat_day, sess_mat_day)
            )
            max_day = max(max_day, sess_day)
        if sp_min_day is not None and sp_max_day is not None and sp_max_mat_day is not None:
            split_windows.append(
                (split_name, sp_min_day, sp_max_day, sp_max_mat_day, sp_min_dec_ns, sp_max_mat_ns)
            )

    # D04: Fail-closed inter-split chronological disjointness & label-maturity purge check
    for (p_name, _p_min, p_max, p_mat, _p_dec_ns, p_mat_ns), (
        c_name,
        c_min,
        _c_max,
        _c_mat,
        c_dec_ns,
        _c_mat_ns,
    ) in zip(split_windows, split_windows[1:], strict=False):
        if p_max >= c_min:
            raise RuntimeError(
                f"SPLIT_OVERLAP_VIOLATION: {p_name} max_day={p_max} >= {c_name} min_day={c_min}"
            )
        if p_mat > c_min:
            raise RuntimeError(
                f"SPLIT_PURGE_VIOLATION: {p_name} max_matured_day={p_mat} "
                f"> {c_name} min_day={c_min}"
            )
        if p_mat_ns is not None and c_dec_ns is not None and p_mat_ns > c_dec_ns:
            raise RuntimeError(
                f"SPLIT_PURGE_NS_VIOLATION: {p_name} max_matured_ts_ns={p_mat_ns} "
                f"> {c_name} min_decision_ts_ns={c_dec_ns}"
            )
    return max_day


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_torch_save_with_sha256(payload: Any, target_path: Path) -> str:
    """Atomically persist a torch checkpoint via tmp + fsync + os.replace + `.sha256` sidecar."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    with open(tmp_path, "wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, target_path)
    digest = _sha256_file(target_path)
    sha_path = target_path.with_name(f"{target_path.name}.sha256")
    sha_tmp = target_path.with_name(f".{target_path.name}.sha256.tmp.{os.getpid()}")
    with open(sha_tmp, "w", encoding="utf-8") as fh_sha:
        fh_sha.write(f"{digest}  {target_path.name}\n")
        fh_sha.flush()
        os.fsync(fh_sha.fileno())
    os.replace(sha_tmp, sha_path)
    return digest


def _safe_torch_load(
    path: Path,
    *,
    map_location: str = "cpu",
    verify_sha256: bool = True,
    allow_missing_sha256: bool = False,
    allow_unsafe_legacy_pickle: bool = False,
) -> Any:
    """S01 safe torch.load (`weights_only=True` default + fail-closed `.sha256` sidecar check)."""
    p = Path(path)
    if verify_sha256:
        sha_path = p.with_name(f"{p.name}.sha256")
        if not sha_path.is_file():
            if not allow_missing_sha256:
                raise RuntimeError(
                    f"CHECKPOINT_SHA256_MISSING on {p}: required sidecar {sha_path} not found"
                )
        else:
            raw_line = sha_path.read_text(encoding="utf-8").strip().split()
            expected = raw_line[0].lower() if raw_line else ""
            actual = _sha256_file(p).lower()
            if not expected or actual != expected:
                raise RuntimeError(
                    f"CHECKPOINT_SHA256_MISMATCH on {p}: expected={expected!r}, actual={actual!r}"
                )
    if allow_unsafe_legacy_pickle:
        return torch.load(p, map_location=map_location, weights_only=False)
    return torch.load(p, map_location=map_location, weights_only=True)


def _pack_np_rng_primitive(state: tuple[Any, ...]) -> list[Any]:
    """Convert `np.random.get_state()` to `weights_only=True`-safe primitives/tensors."""
    return [
        str(state[0]),
        torch.from_numpy(np.asarray(state[1], dtype=np.uint32).astype(np.int64).copy()),
        int(state[2]),
        int(state[3]),
        float(state[4]),
    ]


def _unpack_np_rng_primitive(packed: Sequence[Any]) -> tuple[Any, ...]:
    if not isinstance(packed, (list, tuple)) or len(packed) != 5:
        raise ValueError("Invalid numpy_rng_state format in checkpoint")
    arr_raw = packed[1]
    if isinstance(arr_raw, torch.Tensor):
        key_arr = arr_raw.detach().cpu().numpy().astype(np.uint32)
    else:
        key_arr = np.asarray(arr_raw, dtype=np.uint32)
    return (str(packed[0]), key_arr, int(packed[2]), int(packed[3]), float(packed[4]))


def _pack_py_rng_primitive(state: tuple[Any, ...]) -> list[Any]:
    """Convert `random.getstate()` to `weights_only=True`-safe primitives."""
    return [
        int(state[0]),
        [int(x) for x in state[1]],
        None if state[2] is None else float(state[2]),
    ]


def _unpack_py_rng_primitive(packed: Sequence[Any]) -> tuple[Any, ...]:
    if not isinstance(packed, (list, tuple)) or len(packed) != 3:
        raise ValueError("Invalid python_rng_state format in checkpoint")
    return (
        int(packed[0]),
        tuple(int(x) for x in packed[1]),
        None if packed[2] is None else float(packed[2]),
    )


def _build_causal_decision_horizon_mask(
    batch: Mapping[str, Any],
    *,
    n_horizons: int = 6,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """D02: Strictly causal decision-time horizon mask (ZERO target_returns peek)."""
    explicit = batch.get("decision_horizon_mask")
    if isinstance(explicit, torch.Tensor):
        if explicit.ndim == 1 and int(explicit.shape[0]) == int(n_horizons):
            return explicit.to(device=device, dtype=dtype)
        if explicit.ndim == 2 and int(explicit.shape[1]) == int(n_horizons):
            return (explicit.to(device=device, dtype=dtype) > 0.5).any(dim=0).to(dtype=dtype)
    return torch.ones((int(n_horizons),), device=device, dtype=dtype)


def _resolve_causal_asset_valid_mask(
    batch: Mapping[str, Any],
    hidden_t: torch.Tensor,
    fm8_t: torch.Tensor | None,
) -> torch.Tensor:
    """Derive per-asset causal validity mask ONLY from decision-time inputs (NEVER target masks)."""
    n_a = int(hidden_t.shape[0])
    dev_h = hidden_t.device
    vm = torch.isfinite(hidden_t).all(dim=-1)
    if fm8_t is not None and int(fm8_t.numel()) == n_a:
        vm = vm & (fm8_t.reshape(n_a).to(device=dev_h) >= 0)
    for k_mask in ("is_investable_liq", "investable_mask", "asset_valid_mask", "valid_mask"):
        raw_m = batch.get(k_mask)
        if isinstance(raw_m, torch.Tensor) and int(raw_m.numel()) == n_a:
            vm = vm & raw_m.reshape(n_a).to(device=dev_h, dtype=torch.bool)
    return vm


def _validate_cached_npz_pre2024(npz_path: Path) -> int:
    """Validate strictly integral pre-2024 dates, epochs & UTC ns timestamps on a cached NPZ."""
    with np.load(npz_path, allow_pickle=False) as z:
        files = set(z.files)
        for req_k in ("cal_day", "ev_day"):
            if req_k not in files:
                raise RuntimeError(
                    f"SEAL VIOLATION in cached NPZ {npz_path}: missing required key {req_k!r}"
                )
        for val_k, day_k in (
            ("cal_pred", "cal_day"),
            ("ev_pred", "ev_day"),
            ("cal_y", "cal_day"),
            ("ev_y", "ev_day"),
            ("pred", "day"),
        ):
            if val_k in files:
                if day_k not in files:
                    raise RuntimeError(
                        f"SEAL VIOLATION in cached NPZ {npz_path}: "
                        f"{val_k!r} present without matching {day_k!r}"
                    )
                v_arr = np.asarray(z[val_k])
                d_arr = np.asarray(z[day_k])
                if v_arr.ndim == 0 or d_arr.ndim != 1 or int(v_arr.shape[0]) != int(d_arr.shape[0]):
                    raise RuntimeError(
                        f"SEAL VIOLATION in cached NPZ {npz_path}: "
                        f"{val_k} shape={v_arr.shape} misaligned with {day_k} shape={d_arr.shape}"
                    )
        day_keys = [
            k
            for k in sorted(files)
            if k
            in (
                "cal_day",
                "ev_day",
                "day",
                "days",
                "date",
                "dates",
                "val_day",
                "train_day",
                "session_dates",
                "session_epochs",
                "epoch_days",
                "day_int",
                "session_day",
            )
            or k.endswith(("_day", "_days", "_date", "_dates", "_epochs"))
        ]
        max_day = 0
        for key_name in day_keys:
            arr = np.asarray(z[key_name])
            if arr.ndim != 1 or arr.size == 0:
                raise RuntimeError(
                    f"SEAL VIOLATION in cached NPZ {npz_path}: invalid {key_name} "
                    f"(shape={arr.shape}, dtype={arr.dtype})"
                )
            if np.issubdtype(arr.dtype, np.datetime64):
                if bool(np.isnat(arr).any()):
                    raise RuntimeError(
                        f"SEAL VIOLATION in cached NPZ {npz_path}: NaT in {key_name}"
                    )
                _dt_unit = np.datetime_data(arr.dtype)[0]
                if _dt_unit in ("Y", "M", "W", "D") and bool(
                    (arr >= np.datetime64("2024-01-01", _dt_unit)).any()
                ):
                    raise RuntimeError(
                        f"SEAL VIOLATION in cached NPZ {npz_path}: {key_name} >= 2024-01-01"
                    )
                arr = arr.astype("datetime64[D]").astype(np.int64)
            if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
                raise RuntimeError(
                    f"SEAL VIOLATION in cached NPZ {npz_path}: invalid {key_name} "
                    f"(shape={arr.shape}, dtype={arr.dtype})"
                )
            if arr.dtype == np.uint64 and bool(np.any(arr > np.uint64((1 << 63) - 1))):
                raise RuntimeError(
                    f"SEAL VIOLATION in cached NPZ {npz_path}: uint64 overflow in {key_name}"
                )
            arr_i64 = np.asarray(arr, dtype=np.int64)
            min_dv = int(np.min(arr_i64))
            dv = int(np.max(arr_i64))
            if min_dv < _MIN_VALID_EPOCH_DAY or dv >= PRE_2024_DAY_LIMIT:
                raise RuntimeError(
                    f"SEAL VIOLATION in cached NPZ {npz_path}: "
                    f"{key_name}=[{min_dv}, {dv}] outside "
                    f"[{_MIN_VALID_EPOCH_DAY}, {PRE_2024_DAY_LIMIT})"
                )
            max_day = max(max_day, dv)

        ns_keys = [
            k
            for k in sorted(files)
            if k
            in (
                "decision_ts_ns",
                "matured_at_ts_ns",
                "timestamps_ns",
                "label_avail_ts_ns",
                "public_avail_ts_ns",
            )
            or k.endswith("_ts_ns")
        ]
        for ns_k in ns_keys:
            ns_arr = np.asarray(z[ns_k])
            if ns_arr.size == 0:
                raise RuntimeError(
                    f"SEAL VIOLATION in cached NPZ {npz_path}: empty {ns_k} timestamp array"
                )
            try:
                validate_mode_a_bitemporal_seal_ns(ns_arr)
            except ValueError as exc:
                raise RuntimeError(
                    f"SEAL VIOLATION in cached NPZ {npz_path} ({ns_k}): {exc}"
                ) from exc
        if "decision_ts_ns" in files and "matured_at_ts_ns" in files:
            try:
                validate_mode_a_bitemporal_seal_ns(
                    np.asarray(z["decision_ts_ns"]),
                    np.asarray(z["matured_at_ts_ns"]),
                )
            except ValueError as exc:
                raise RuntimeError(
                    f"SEAL VIOLATION in cached NPZ {npz_path} (bitemporal): {exc}"
                ) from exc
    return max_day


def load_regime_splits_ro(
    regime: str,
    *,
    max_assets: int = 0,
    max_train_sessions: int = 0,
) -> dict[str, Any]:
    """Read-only loader for strictly pre-2024 enriched splits (`US_2013`, `CN_2013`, `US_2015`)."""
    if regime not in REGIME_META:
        raise ValueError(f"Unknown regime {regime!r}; valid: {VALID_REGIMES}")
    expected_market = str(REGIME_META[regime]["market"])
    candidates: list[tuple[str, Path]] = []
    for tier in ("D3", "D2", "D1", "D0"):
        # Support both US (tr80) and CN (tr120) precomputed enriched split caches (#455 P0-1)
        matched = sorted(ENRICH_DIR.glob(f"splits_flat_{regime}_{tier}_tr*_s*.pt"), reverse=True)
        for pt_path in matched:
            candidates.append((tier, pt_path))
    for tier, pt_path in candidates:
        if not pt_path.is_file():
            continue
        sp = _safe_torch_load(
            pt_path, map_location="cpu", verify_sha256=True, allow_missing_sha256=True
        )
        _assert_pre2024_and_fm8(sp, expected_market)
        if max_train_sessions > 0 and len(sp["train"]) > int(max_train_sessions):
            sp["train"] = sp["train"][-int(max_train_sessions) :]
        if max_assets > 0:
            # Deterministic causal slice only if explicitly requested (default 0 = uncapped!)
            for split_name in ("train", "val", "cal", "eval"):
                trimmed = []
                for sess in sp.get(split_name, []):
                    n_s = int(sess["prices"].shape[0])
                    if n_s <= int(max_assets):
                        trimmed.append(sess)
                        continue
                    adv = sess["adv_usd"].detach().float()
                    keep_idx = torch.argsort(adv, descending=True)[: int(max_assets)].sort().values
                    new_s = {}
                    for k, v in sess.items():
                        if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == n_s:
                            new_s[k] = v[keep_idx]
                        else:
                            new_s[k] = v
                    trimmed.append(new_s)
                sp[split_name] = trimmed
        sp["regime"] = regime
        sp["enrichment_mode"] = tier
        return sp
    raise FileNotFoundError(f"No precomputed splits found for {regime} in {ENRICH_DIR}")


def attach_external_multimodal_to_splits(
    splits: dict[str, Any],
    external_multimodal_dir: Path | str | None,
    *,
    market: str,
) -> dict[str, Any]:
    """Fail-closed fusion of verified Wave-7J external PIT multimodal tensors (`28+12`)."""
    if external_multimodal_dir is None or not str(external_multimodal_dir).strip():
        return splits
    from mars_titan.data.external_multimodal_harvester_sota import (
        load_external_multimodal_bundle,
    )

    ext_path = Path(str(external_multimodal_dir).strip())
    bundle = load_external_multimodal_bundle(ext_path, market=market)
    reg_mm = bundle["regime_features"]  # [T, 28]
    ass_mm = bundle["asset_features"]  # [T, N_u, 12]
    ext_epochs = _validate_pre2024_session_epochs_i64(
        bundle["session_epochs"], source_label=str(ext_path)
    )
    ext_tickers = [str(t) for t in bundle["tickers"]]
    day_to_row = {int(d): i for i, d in enumerate(ext_epochs.tolist())}
    r_dim = int(reg_mm.shape[-1])
    a_dim = int(ass_mm.shape[-1])

    sp_tickers = splits.get("tickers")
    ticker_to_col: np.ndarray | None = None
    if isinstance(sp_tickers, list | tuple) and len(sp_tickers) > 0:
        t_map = {t: j for j, t in enumerate(ext_tickers)}
        ticker_to_col = np.array([t_map.get(str(t), -1) for t in sp_tickers], dtype=np.int64)

    for split_name in ("train", "val", "cal", "eval"):
        for sess in splits.get(split_name, []):
            phys = sess["physics_v4"]
            n_a = int(phys.shape[0])
            raw_d = sess["day_int"]
            day_val = int(raw_d.item()) if isinstance(raw_d, torch.Tensor) else int(raw_d)
            d_row = day_to_row.get(day_val, -1)
            reg_blk = np.zeros((n_a, r_dim), dtype=np.float32)
            ass_blk = np.zeros((n_a, a_dim), dtype=np.float32)
            if d_row >= 0:
                reg_v = np.nan_to_num(
                    np.asarray(reg_mm[d_row], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
                )
                reg_blk[:] = reg_v[None, :]
                if ticker_to_col is not None and "asset_ids" in sess:
                    aids = sess["asset_ids"].detach().cpu().numpy().astype(np.int64)
                    in_rng = (aids >= 0) & (aids < len(ticker_to_col))
                    cols = np.full(n_a, -1, dtype=np.int64)
                    cols[in_rng] = ticker_to_col[aids[in_rng]]
                    ok_c = cols >= 0
                    if np.any(ok_c):
                        ass_blk[ok_c] = np.nan_to_num(
                            np.asarray(ass_mm[d_row, cols[ok_c]], dtype=np.float32),
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
            ext_t = torch.from_numpy(np.concatenate((reg_blk, ass_blk), axis=-1))
            new_phys = torch.cat((phys, ext_t.to(dtype=phys.dtype)), dim=-1)
            sess["physics_v4"] = new_phys
            del phys, new_phys, ext_t, reg_blk, ass_blk
        gc.collect()

    ext_sha = str(bundle["dataset_sha256"])
    del bundle, reg_mm, ass_mm, ext_epochs, ext_tickers, day_to_row, ticker_to_col
    gc.collect()

    splits["dims"] = dict(splits["dims"])
    splits["dims"]["physics_dim"] = int(splits["dims"]["physics_dim"]) + r_dim + a_dim
    splits["external_multimodal_sha256"] = ext_sha
    splits["external_multimodal_dims"] = (r_dim, a_dim)
    return splits


def attach_master_v8_to_splits(
    splits: dict[str, Any],
    master_v8_dir: Path | str | None,
    *,
    market: str,
) -> dict[str, Any]:
    """Fail-closed fusion of verified Master v8/v9 tensors (80d core + optional daily_v9)."""
    if master_v8_dir is None or not str(master_v8_dir).strip():
        return splits
    from mars_titan.data.multimodal_gap_filler_v8_sota import load_master_multimodal_v8_bundle

    v8_path = Path(str(master_v8_dir).strip())
    bundle = load_master_multimodal_v8_bundle(v8_path, market=market)
    charts_mm = bundle["charts_v8"]  # [T, N_u, 16]
    funds_mm = bundle["fundamentals_v8"]  # [T, N_u, 12]
    news_mm = bundle["news_v8"]  # [T, N_u, 8]
    macro_mm = bundle["macro_v8_regime"]  # [T, 44]
    obs_mm = bundle["modality_observed_masks"]  # [T, N_u, 5]
    d9_reg_mm = bundle.get("daily_v9_regime")  # optional [T, R_v9]
    d9_ass_mm = bundle.get("daily_v9_asset")  # optional [T, N_u, A_v9]
    v8_epochs = _validate_pre2024_session_epochs_i64(
        bundle["session_epochs"], source_label=str(v8_path)
    )
    v8_tickers = [str(t) for t in bundle["tickers"]]
    day_to_row = {int(d): i for i, d in enumerate(v8_epochs.tolist())}
    c_dim = int(charts_mm.shape[-1])
    f_dim = int(funds_mm.shape[-1])
    n_dim = int(news_mm.shape[-1])
    m_dim = int(macro_mm.shape[-1])
    r9_dim = int(d9_reg_mm.shape[-1]) if d9_reg_mm is not None else 0
    a9_dim = int(d9_ass_mm.shape[-1]) if d9_ass_mm is not None else 0
    v8_schema_early = str(bundle.get("schema_version", ""))
    ext_dims = splits.get("external_multimodal_dims")
    dedup_ext_28 = (
        v8_schema_early in ("master_multimodal_v9_sota_v1", "master_multimodal_v10_sota_v1")
        and isinstance(ext_dims, tuple | list)
        and len(ext_dims) == 2
        and int(ext_dims[0]) == 28
        and m_dim >= 28
    )
    eff_m_append = (m_dim - 28) if dedup_ext_28 else m_dim
    add_dim = c_dim + f_dim + n_dim + eff_m_append + r9_dim + a9_dim

    sp_tickers = splits.get("tickers")
    ticker_to_col: np.ndarray | None = None
    if isinstance(sp_tickers, list | tuple) and len(sp_tickers) > 0:
        t_map = {t: j for j, t in enumerate(v8_tickers)}
        ticker_to_col = np.array([t_map.get(str(t), -1) for t in sp_tickers], dtype=np.int64)

    for split_name in ("train", "val", "cal", "eval"):
        for sess in splits.get(split_name, []):
            phys = sess["physics_v4"]
            n_a = int(phys.shape[0])
            raw_d = sess["day_int"]
            day_val = int(raw_d.item()) if isinstance(raw_d, torch.Tensor) else int(raw_d)
            d_row = day_to_row.get(day_val, -1)
            c_blk = np.zeros((n_a, c_dim), dtype=np.float32)
            f_blk = np.zeros((n_a, f_dim), dtype=np.float32)
            n_blk = np.zeros((n_a, n_dim), dtype=np.float32)
            m_blk = np.zeros((n_a, m_dim), dtype=np.float32)
            r9_blk = np.zeros((n_a, r9_dim), dtype=np.float32) if r9_dim > 0 else None
            a9_blk = np.zeros((n_a, a9_dim), dtype=np.float32) if a9_dim > 0 else None
            obs_blk: np.ndarray | None = None
            if d_row >= 0:
                m_v = np.nan_to_num(
                    np.asarray(macro_mm[d_row], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
                )
                m_blk[:] = m_v[None, :]
                if r9_blk is not None and d9_reg_mm is not None:
                    r9_v = np.nan_to_num(
                        np.asarray(d9_reg_mm[d_row], dtype=np.float32),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                    r9_blk[:] = r9_v[None, :]
                if ticker_to_col is not None and "asset_ids" in sess:
                    aids = sess["asset_ids"].detach().cpu().numpy().astype(np.int64)
                    in_rng = (aids >= 0) & (aids < len(ticker_to_col))
                    cols = np.full(n_a, -1, dtype=np.int64)
                    cols[in_rng] = ticker_to_col[aids[in_rng]]
                    ok_c = cols >= 0
                    if np.any(ok_c):
                        c_blk[ok_c] = np.nan_to_num(
                            np.asarray(charts_mm[d_row, cols[ok_c]], dtype=np.float32),
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                        f_blk[ok_c] = np.nan_to_num(
                            np.asarray(funds_mm[d_row, cols[ok_c]], dtype=np.float32),
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                        n_blk[ok_c] = np.nan_to_num(
                            np.asarray(news_mm[d_row, cols[ok_c]], dtype=np.float32),
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                        if a9_blk is not None and d9_ass_mm is not None:
                            a9_blk[ok_c] = np.nan_to_num(
                                np.asarray(d9_ass_mm[d_row, cols[ok_c]], dtype=np.float32),
                                nan=0.0,
                                posinf=0.0,
                                neginf=0.0,
                            )
                        obs_blk = np.zeros((n_a, int(obs_mm.shape[-1])), dtype=np.float32)
                        obs_blk[ok_c] = (
                            np.asarray(obs_mm[d_row, cols[ok_c]], dtype=np.uint8) > 0
                        ).astype(np.float32)
            if dedup_ext_28:
                ext_r_d = int(ext_dims[0])
                ext_a_d = int(ext_dims[1])
                ext_tot = ext_r_d + ext_a_d
                if int(phys.shape[-1]) >= ext_tot:
                    phys = phys.clone()
                    start_c = int(phys.shape[-1]) - ext_tot
                    m28_t = torch.from_numpy(m_blk[:, :ext_r_d]).to(dtype=phys.dtype)
                    phys[:, start_c : start_c + ext_r_d] = m28_t
                    del m28_t
                v8_parts = [c_blk, f_blk, n_blk, m_blk[:, ext_r_d:]]
            else:
                v8_parts = [c_blk, f_blk, n_blk, m_blk]
            if r9_blk is not None:
                v8_parts.append(r9_blk)
            if a9_blk is not None:
                v8_parts.append(a9_blk)
            v8_t = torch.from_numpy(np.concatenate(v8_parts, axis=-1))
            new_phys = torch.cat((phys, v8_t.to(dtype=phys.dtype)), dim=-1)
            sess["physics_v4"] = new_phys
            del phys, new_phys, v8_t, v8_parts, c_blk, f_blk, n_blk, m_blk, r9_blk, a9_blk
            if obs_blk is not None:
                obs_t = torch.from_numpy(obs_blk)
                for mk_key in ("modality_mask", "modality_present"):
                    if (
                        isinstance(sess.get(mk_key), torch.Tensor)
                        and sess[mk_key].ndim == 2
                        and int(sess[mk_key].shape[0]) == n_a
                        and int(sess[mk_key].shape[1]) == int(obs_t.shape[1])
                    ):
                        old_mk = sess[mk_key]
                        sess[mk_key] = torch.maximum(
                            old_mk.float(), obs_t.to(dtype=torch.float32)
                        ).to(dtype=old_mk.dtype)
                        del old_mk
                del obs_t, obs_blk
        gc.collect()

    v8_sha = str(bundle["dataset_sha256"])
    v8_schema = str(bundle.get("schema_version", ""))
    cont_ext_path = bundle.get("continuous_century_extension_path")
    d9_reg_names = list((bundle.get("manifest") or {}).get("daily_v9_regime_feature_names") or [])
    del (
        bundle,
        charts_mm,
        funds_mm,
        news_mm,
        macro_mm,
        obs_mm,
        d9_reg_mm,
        d9_ass_mm,
        v8_epochs,
        v8_tickers,
        day_to_row,
        ticker_to_col,
    )
    gc.collect()

    splits["dims"] = dict(splits["dims"])
    splits["dims"]["physics_dim"] = int(splits["dims"]["physics_dim"]) + add_dim
    splits["master_v8_sha256"] = v8_sha
    splits["master_v8_dims"] = (c_dim, f_dim, n_dim, m_dim)
    splits["master_v8_schema_version"] = v8_schema
    if r9_dim > 0 or a9_dim > 0:
        splits["daily_v9_dims"] = (r9_dim, a9_dim)
    if d9_reg_names:
        splits["daily_v9_regime_names"] = d9_reg_names
    if cont_ext_path:
        from mars_titan.data.dual_complete_datasets_v10 import prepend_continuous_century_to_splits

        splits = prepend_continuous_century_to_splits(
            splits,
            cont_ext_path,
            market=market,
            max_pre_sessions=None,
            max_assets_per_session=None,
        )
    return splits


def load_full_history_splits_from_d3_manifest(
    d3_manifest_path: Path | str,
    materialization_root: Path | str | None = None,
    *,
    market: str,
    max_assets: int = 0,
    max_train_sessions: int = 0,
    n_val_sessions: int = 120,
    n_cal_sessions: int = 120,
    n_eval_sessions: int = 240,
    purge_days: int = 5,
    embargo_days: int = 5,
    include_noise_purity: bool = True,
) -> dict[str, Any]:
    """Native full-history Stage-1 D3+NoisePurity `.npy` memmap loader (fresh Colab & DGX ready).

    Reads `manifest.json`, `universe_index_{MKT}.npz`, `enriched_v2_full.npy` (33d D3), and
    optional `noise_purity_features.npy` (16d Wave-7B) alongside read-only raw panels under
    `materialization_root`, enforcing `< 2024-01-01` (`epoch_day < 19723`), FM-8 isolation,
    and strict `purge_days + embargo_days` temporal separation across `train/val/cal/eval`.
    """
    man_p = Path(d3_manifest_path)
    if man_p.is_dir():
        man_p = man_p / "manifest.json"
    if not man_p.is_file():
        raise FileNotFoundError(f"D3 manifest not found: {man_p}")
    d3_dir = man_p.parent
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    mkt = str(market).strip().upper()
    man_mkt = str(manifest.get("market", "")).strip().upper()
    if man_mkt != mkt:
        raise ValueError(f"FM-8 market mismatch in {man_p}: {man_mkt!r} != {mkt!r}")
    if int(manifest.get("max_epoch_day", PRE_2024_DAY_LIMIT)) >= PRE_2024_DAY_LIMIT:
        raise RuntimeError(
            f"SEAL VIOLATION in {man_p}: max_epoch_day={manifest.get('max_epoch_day')}"
        )

    idx_p = d3_dir / str(manifest.get("universe_index_file", f"universe_index_{mkt}.npz"))
    d3_npy_p = d3_dir / str(
        manifest.get("enriched_memmap_file")
        or manifest.get("memmap_file")
        or "enriched_v2_full.npy"
    )
    np_npy_p = d3_dir / str(manifest.get("noise_purity_memmap_file", "noise_purity_features.npy"))
    with np.load(str(idx_p), allow_pickle=False) as iz:
        epochs_arr = _validate_pre2024_session_epochs_i64(
            iz["session_epochs"], source_label=str(idx_p)
        )
        tickers = [str(t) for t in iz["tickers"]]

    d3_mm = np.load(str(d3_npy_p), mmap_mode="r")
    np_mm = (
        np.load(str(np_npy_p), mmap_mode="r")
        if (include_noise_purity and np_npy_p.is_file())
        else None
    )
    t_total = int(d3_mm.shape[0])
    np_dim = int(np_mm.shape[-1]) if np_mm is not None else 0

    mat_root = (
        Path(str(materialization_root).strip())
        if materialization_root and str(materialization_root).strip()
        else Path(str(manifest.get("materialization_root", "") or ""))
    )
    if not mat_root.is_dir():
        raise FileNotFoundError(
            f"Raw materialization_root required for native D3 memmap loading not found: {mat_root}"
        )

    import importlib.util

    e_spec = importlib.util.spec_from_file_location(
        "_enrich_d3_loader", REPO_ROOT / "scripts" / "enrich_full_dataset_d3.py"
    )
    if not (e_spec is not None and e_spec.loader is not None):
        raise RuntimeError("Invariant violation: e_spec is not None and e_spec.loader is not None")
    e_mod = importlib.util.module_from_spec(e_spec)
    e_spec.loader.exec_module(e_mod)
    raw_sub_dir = (mat_root / mkt) if (mat_root / mkt / "close_adj.npy").is_file() else mat_root
    if callable(getattr(e_mod, "load_full_history_panel", None)):
        panel = e_mod.load_full_history_panel(
            materialization_root=mat_root,
            market=mkt,
            tickers=tickers,
            session_epochs=epochs_arr,
            strict_fail_on_2024=False,
        )
    elif (raw_sub_dir / "close_adj.npy").is_file():
        panel = {
            "close": np.load(str(raw_sub_dir / "close_adj.npy"), mmap_mode="r"),
            "open": np.load(str(raw_sub_dir / "open_adj.npy"), mmap_mode="r"),
            "high": np.load(str(raw_sub_dir / "high_adj.npy"), mmap_mode="r"),
            "low": np.load(str(raw_sub_dir / "low_adj.npy"), mmap_mode="r"),
            "volume": np.load(str(raw_sub_dir / "volume_adj.npy"), mmap_mode="r"),
            "target": np.load(str(raw_sub_dir / "target_fwd_ret_1d.npy"), mmap_mode="r"),
            "fundamentals": np.load(str(raw_sub_dir / "fund_panel.npy"), mmap_mode="r"),
            "fundamentals_mask": np.load(str(raw_sub_dir / "fund_present.npy"), mmap_mode="r"),
            "news": np.load(str(raw_sub_dir / "news_panel.npy"), mmap_mode="r"),
            "news_mask": np.load(str(raw_sub_dir / "news_present.npy"), mmap_mode="r"),
            "charts": np.load(str(raw_sub_dir / "chart_panel.npy"), mmap_mode="r"),
            "charts_mask": np.load(str(raw_sub_dir / "chart_present.npy"), mmap_mode="r"),
        }
    else:
        raise FileNotFoundError(
            f"Raw .npy panels not found under {raw_sub_dir} (expected close_adj.npy, ...)"
        )

    close_p = np.asarray(panel["close"], dtype=np.float32)
    open_p = np.asarray(panel["open"], dtype=np.float32)
    high_p = np.asarray(panel["high"], dtype=np.float32)
    low_p = np.asarray(panel["low"], dtype=np.float32)
    vol_p = np.asarray(panel["volume"], dtype=np.float32)
    tgt_p = np.asarray(panel["target"], dtype=np.float32)
    fund_p = panel["fundamentals"]
    news_p = np.asarray(panel["news"], dtype=np.float32)
    chart_p = np.asarray(panel["charts"], dtype=np.float32)
    fund_m = np.asarray(panel["fundamentals_mask"], dtype=bool)
    news_m = np.asarray(panel["news_mask"], dtype=bool)
    chart_m = np.asarray(panel["charts_mask"], dtype=bool)

    gap = max(1, int(purge_days) + int(embargo_days))
    ev_end = t_total
    ev_start = max(0, ev_end - int(n_eval_sessions))
    ca_end = max(0, ev_start - gap)
    ca_start = max(0, ca_end - int(n_cal_sessions))
    va_end = max(0, ca_start - gap)
    va_start = max(0, va_end - int(n_val_sessions))
    tr_end = max(0, va_start - gap)
    tr_start = max(0, tr_end - int(max_train_sessions)) if int(max_train_sessions) > 0 else 0
    if tr_end <= tr_start + 16:
        raise RuntimeError(
            f"Insufficient full-history sessions ({t_total}) for purge+embargo={gap} splits"
        )

    # Precompute causal rolling 1d/5d/21d returns and 21d realized vol + dollar ADV
    safe_c = np.where(np.isfinite(close_p) & (close_p > 1e-8), close_p, np.nan)
    log_c = np.log(np.where(np.isfinite(safe_c), safe_c, 1.0)).astype(np.float32)
    ret_1d = np.zeros_like(log_c)
    ret_1d[1:] = np.where(
        np.isfinite(safe_c[1:]) & np.isfinite(safe_c[:-1]), log_c[1:] - log_c[:-1], 0.0
    )
    ret_5d = np.zeros_like(log_c)
    ret_5d[5:] = np.where(
        np.isfinite(safe_c[5:]) & np.isfinite(safe_c[:-5]), log_c[5:] - log_c[:-5], 0.0
    )
    ret_21d = np.zeros_like(log_c)
    ret_21d[21:] = np.where(
        np.isfinite(safe_c[21:]) & np.isfinite(safe_c[:-21]), log_c[21:] - log_c[:-21], 0.0
    )
    dvol_all = np.where(
        np.isfinite(safe_c) & np.isfinite(vol_p),
        np.maximum(safe_c * np.maximum(vol_p, 0.0), 1e4),
        1e4,
    ).astype(np.float32)

    def _build_split(i0: int, i1: int) -> list[dict[str, torch.Tensor]]:
        out_s: list[dict[str, torch.Tensor]] = []
        for ti in range(i0, i1):
            y_row = tgt_p[ti]
            act = np.isfinite(safe_c[ti]) & np.isfinite(y_row)
            idx_a = np.nonzero(act)[0]
            if len(idx_a) < 16:
                continue
            if int(max_assets) > 0 and len(idx_a) > int(max_assets):
                top_k = np.argsort(dvol_all[ti, idx_a])[::-1][: int(max_assets)]
                idx_a = np.sort(idx_a[top_k])
            n_a = len(idx_a)
            c_t = safe_c[ti, idx_a]
            op_s = open_p[ti, idx_a]
            o_t = np.where(np.isfinite(op_s) & (op_s > 1e-8), op_s, c_t)
            h_t = np.where(np.isfinite(high_p[ti, idx_a]), high_p[ti, idx_a], np.maximum(o_t, c_t))
            l_t = np.where(np.isfinite(low_p[ti, idx_a]), low_p[ti, idx_a], np.minimum(o_t, c_t))
            r1 = np.clip(ret_1d[ti, idx_a], -0.5, 0.5)
            r5 = np.clip(ret_5d[ti, idx_a], -1.0, 1.0)
            r21 = np.clip(ret_21d[ti, idx_a], -2.0, 2.0)
            hl_rng = np.clip((h_t - l_t) / np.maximum(c_t, 1e-6), 0.0, 1.0)
            oc_ret = np.clip((c_t - o_t) / np.maximum(o_t, 1e-6), -0.5, 0.5)
            log_dv = np.log1p(dvol_all[ti, idx_a]).astype(np.float32)
            r_win = ret_1d[max(0, ti - 20) : ti + 1, :][:, idx_a]
            r_vol = np.clip(np.std(r_win, axis=0).astype(np.float32), 1e-4, 0.5)
            px = np.stack((r1, r5, r21, hl_rng, oc_ret, log_dv, r_vol), axis=-1).astype(np.float32)
            fd = np.nan_to_num(np.asarray(fund_p[ti, idx_a], dtype=np.float32), nan=0.0)
            if fd.ndim == 1:
                fd = fd[:, None]
            nw = np.nan_to_num(news_p[ti, idx_a], nan=0.0).astype(np.float32)
            if nw.ndim == 1:
                nw = nw[:, None]
            ch = np.nan_to_num(chart_p[ti, idx_a], nan=0.0).astype(np.float32)
            if ch.ndim == 1:
                ch = ch[:, None]
            d3_blk = np.nan_to_num(
                np.asarray(d3_mm[ti, idx_a], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
            )
            if np_mm is not None:
                np_blk = np.nan_to_num(
                    np.asarray(np_mm[ti, idx_a], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
                )
                phys = np.concatenate((d3_blk, np_blk), axis=-1)
            else:
                phys = d3_blk
            mc_v = np.array(
                [
                    float(np.mean(r1)),
                    float(np.std(r1)),
                    float(np.mean(r_vol)),
                    float(np.mean(hl_rng)),
                ],
                dtype=np.float32,
            )
            mc = np.repeat(mc_v[None, :], n_a, axis=0)
            mm = np.stack(
                (
                    np.ones(n_a, dtype=bool),
                    fund_m[ti, idx_a],
                    np.ones(n_a, dtype=bool),
                    news_m[ti, idx_a],
                    chart_m[ti, idx_a],
                ),
                axis=-1,
            )
            exp_s = np.stack(
                (
                    (log_dv - float(np.mean(log_dv))) / (float(np.std(log_dv)) + 1e-6),
                    (r21 - float(np.mean(r21))) / (float(np.std(r21)) + 1e-6),
                    (r_vol - float(np.mean(r_vol))) / (float(np.std(r_vol)) + 1e-6),
                    (r1 - float(np.mean(r1))) / (float(np.std(r1)) + 1e-6),
                ),
                axis=-1,
            ).astype(np.float32)
            ctx = np.concatenate((mc, exp_s), axis=-1).astype(np.float32)
            rmt_s = np.zeros((n_a, 5), dtype=np.float32)
            # CE-5b: Realized forward multi-horizon simple returns strictly inside split [i0, i1)
            # (never fabricate rank-1 y1 * sqrt(h), never nan_to_num targets to 0.0, and never
            # leak across split boundary i1 into val/cal/eval!).
            y1_raw = np.asarray(y_row[idx_a], dtype=np.float64)
            c_t64 = np.asarray(c_t, dtype=np.float64)
            yh_cols: list[np.ndarray] = [y1_raw]
            for h_step in (5, 10, 21, 42, 63):
                t_fut = ti + h_step
                if t_fut < i1:
                    c_fut = np.asarray(safe_c[t_fut, idx_a], dtype=np.float64)
                    ok_h = np.isfinite(c_fut) & np.isfinite(c_t64) & (c_t64 > 1e-8) & (c_fut > 0.0)
                    yh = np.where(
                        ok_h,
                        (c_fut / np.maximum(c_t64, 1e-8)) - 1.0,
                        np.nan,
                    )
                else:
                    yh = np.full(n_a, np.nan, dtype=np.float64)
                yh_cols.append(yh)
            y6 = np.stack(yh_cols, axis=-1).astype(np.float32)
            hm6 = np.isfinite(y6).astype(np.float32)
            out_s.append(
                {
                    "day_int": torch.tensor(int(epochs_arr[ti]), dtype=torch.int64),
                    "asset_ids": torch.from_numpy(idx_a.astype(np.int64)),
                    "prices": torch.from_numpy(px),
                    "fundamentals": torch.from_numpy(fd),
                    "macro": torch.from_numpy(mc),
                    "news": torch.from_numpy(nw),
                    "charts": torch.from_numpy(ch),
                    "physics_v4": torch.from_numpy(phys),
                    "modality_mask": torch.from_numpy(mm),
                    "modality_age": torch.ones((n_a, 5), dtype=torch.float32),
                    "context": torch.from_numpy(ctx),
                    "exposures": torch.from_numpy(exp_s),
                    "rmt_loadings": torch.from_numpy(rmt_s),
                    "target_returns": torch.from_numpy(y6),
                    "horizon_mask": torch.from_numpy(hm6),
                    "realized_vol": torch.from_numpy(r_vol),
                    "adv_usd": torch.from_numpy(dvol_all[ti, idx_a]),
                }
            )
        return out_s

    tr_s = _build_split(tr_start, tr_end)
    va_s = _build_split(va_start, va_end)
    ca_s = _build_split(ca_start, ca_end)
    ev_s = _build_split(ev_start, ev_end)
    s0 = tr_s[0]
    dims = dict(
        prices_dim=int(s0["prices"].shape[-1]),
        fundamentals_dim=int(s0["fundamentals"].shape[-1]),
        macro_dim=int(s0["macro"].shape[-1]),
        news_dim=int(s0["news"].shape[-1]),
        charts_dim=int(s0["charts"].shape[-1]),
        physics_dim=int(s0["physics_v4"].shape[-1]),
        context_dim=int(s0["context"].shape[-1]),
        exposures_dim=int(s0["exposures"].shape[-1]),
        rmt_dim=int(s0["rmt_loadings"].shape[-1]),
    )
    sp = dict(
        regime=f"{mkt}_FULL_HISTORY",
        market=mkt,
        enrichment_mode="D3_NP16" if np_dim > 0 else "D3",
        dataset_sha256=str(manifest.get("dataset_sha256", "")),
        tickers=tickers,
        dims=dims,
        train=tr_s,
        val=va_s,
        cal=ca_s,
        eval=ev_s,
        purge_embargo_days=gap,
    )
    _assert_pre2024_and_fm8(sp, mkt)
    return sp


def build_synthetic_regime_splits(
    regime: str,
    *,
    n_train: int = 16,
    n_val: int = 8,
    n_cal: int = 12,
    n_eval: int = 24,
    n_assets: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministic strictly pre-2024 synthetic 5-modality splits for CPU smoke verification."""
    reg_u = str(regime).strip().upper()
    market = "CRYPTO" if reg_u.startswith("CRYPTO") else ("CN" if reg_u.startswith("CN") else "US")
    seed_off = 0 if market == "US" else (137 if market == "CN" else 271)
    rng = np.random.default_rng(seed + seed_off)
    total_s = int(n_train + n_val + n_cal + n_eval)
    dims = dict(
        prices_dim=24,
        fundamentals_dim=19,
        macro_dim=18,
        news_dim=8,
        charts_dim=16,
        physics_dim=48,
        context_dim=8,
        exposures_dim=4,
        rmt_dim=5,
    )
    start_day = PRE_2024_DAY_LIMIT - total_s - 20
    all_sessions: list[dict[str, torch.Tensor]] = []
    for t in range(total_s):
        px = rng.normal(0.0, 1.0, size=(n_assets, dims["prices_dim"])).astype(np.float32)
        fd = rng.normal(0.0, 1.0, size=(n_assets, dims["fundamentals_dim"])).astype(np.float32)
        mc_row = rng.normal(0.0, 1.0, size=(1, dims["macro_dim"])).astype(np.float32)
        mc = np.repeat(mc_row, n_assets, axis=0)
        nw = rng.normal(0.0, 1.0, size=(n_assets, dims["news_dim"])).astype(np.float32)
        ch = rng.normal(0.0, 1.0, size=(n_assets, dims["charts_dim"])).astype(np.float32)
        ph = rng.normal(0.0, 1.0, size=(n_assets, dims["physics_dim"])).astype(np.float32)
        ct = rng.normal(0.0, 1.0, size=(n_assets, dims["context_dim"])).astype(np.float32)
        ex = rng.normal(0.0, 1.0, size=(n_assets, dims["exposures_dim"])).astype(np.float32)
        rm = rng.normal(0.0, 1.0, size=(n_assets, dims["rmt_dim"])).astype(np.float32)

        mm = np.ones((n_assets, 5), dtype=bool)
        mm[:, 1] = rng.random(n_assets) < 0.70
        mm[:, 3] = rng.random(n_assets) < 0.40
        mm[:, 4] = rng.random(n_assets) < 0.85
        age = np.ones((n_assets, 5), dtype=np.float32)
        age[:, 1] = rng.uniform(1.0, 60.0, size=n_assets).astype(np.float32)
        age[:, 3] = rng.uniform(0.0, 10.0, size=n_assets).astype(np.float32)

        # Mild, clean synthetic signal with independent multi-horizon innovations (no y1*sqrt(h)!)
        sig = 0.0020 * px[:, 0] - 0.0015 * ph[:, 0] + 0.0012 * nw[:, 0] * mm[:, 3]
        y1 = sig + rng.normal(0.0, 0.015, size=n_assets)
        y_cols = [y1]
        prev_h = 1
        acc_y = y1.copy()
        for h_day in (5, 10, 21, 42, 63):
            dh = h_day - prev_h
            acc_y = acc_y + rng.normal(0.0, 0.015 * math.sqrt(float(dh)), size=n_assets)
            y_cols.append(acc_y.copy())
            prev_h = h_day
        y6 = np.stack(y_cols, axis=-1).astype(np.float32)
        all_sessions.append(
            {
                "day_int": torch.tensor(start_day + t, dtype=torch.int64),
                "asset_ids": torch.arange(n_assets, dtype=torch.long),
                "prices": torch.from_numpy(px),
                "fundamentals": torch.from_numpy(fd),
                "macro": torch.from_numpy(mc),
                "news": torch.from_numpy(nw),
                "charts": torch.from_numpy(ch),
                "physics_v4": torch.from_numpy(ph),
                "high_snr_context": torch.from_numpy(ct),
                "exposures": torch.from_numpy(ex),
                "rmt_loadings": torch.from_numpy(rm),
                "modality_mask": torch.from_numpy(mm),
                "modality_age": torch.from_numpy(age),
                "realized_vol": torch.full((n_assets,), 0.02, dtype=torch.float32),
                "adv_usd": torch.full((n_assets,), 2.5e7, dtype=torch.float32),
                "target_returns": torch.from_numpy(y6),
            }
        )

    i1 = n_train
    i2 = i1 + n_val
    i3 = i2 + n_cal
    sp: dict[str, Any] = dict(
        regime=regime,
        market=market,
        enrichment_mode="D3",
        dims=dims,
        train=all_sessions[:i1],
        val=all_sessions[i1:i2],
        cal=all_sessions[i2:i3],
        eval=all_sessions[i3:],
    )
    _assert_pre2024_and_fm8(sp, market)
    return sp


# ---------------------------------------------------------------------------
# Super-Champion Builder (Multimodal + DCA + Carbon Winners Composition)
# ---------------------------------------------------------------------------


class _Stage6DepthResidualAdapter(nn.Module):
    """Optional zero-init Pre-RMSNorm / Peri-LN residual depth layers for Stage-6 (`L > 2`)."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_extra: int,
        use_peri_ln: bool = False,
        use_swiglu: bool = False,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        self.use_gradient_checkpointing: bool = False
        self.use_peri_ln: bool = bool(use_peri_ln)
        self.use_swiglu: bool = bool(use_swiglu)
        d = int(hidden_dim)
        d_ff = max(d * 2, 128)
        for _ in range(max(0, int(n_extra))):
            w_out = nn.Linear(d_ff, d, bias=False)
            nn.init.zeros_(w_out.weight)
            parts: dict[str, nn.Module] = dict(
                norm=nn.RMSNorm(d),
                w_in=nn.Linear(d, d_ff, bias=False),
                w_out=w_out,
            )
            if self.use_swiglu:
                parts["w_gate"] = nn.Linear(d, d_ff, bias=False)
            if self.use_peri_ln:
                parts["post_norm"] = nn.RMSNorm(d)
                parts["peri_gate"] = nn.Linear(d, d, bias=False)
                nn.init.zeros_(parts["peri_gate"].weight)
            self.blocks.append(nn.ModuleDict(parts))

    def _run_block(self, x_in: torch.Tensor, blk: nn.Module) -> torch.Tensor:
        h_n = blk["norm"](x_in)
        if self.use_swiglu and "w_gate" in blk:
            h_act = torch.nn.functional.silu(blk["w_gate"](h_n)) * blk["w_in"](h_n)
        else:
            h_act = torch.nn.functional.silu(blk["w_in"](h_n))
        delta = blk["w_out"](h_act)
        if self.use_peri_ln and "post_norm" in blk:
            delta = blk["peri_gate"](blk["post_norm"](delta))
        return x_in + delta

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        out = h
        for blk in self.blocks:
            if self.training and self.use_gradient_checkpointing and out.requires_grad:

                def _blk_fn(x_in: torch.Tensor, _b: nn.Module = blk) -> torch.Tensor:
                    return self._run_block(x_in, _b)

                out = torch.utils.checkpoint.checkpoint(_blk_fn, out, use_reentrant=False)
            else:
                out = self._run_block(out, blk)
        return out


def resolve_trainer_safe_head_count(
    d_model: int,
    *,
    target_head_dim: int = 64,
    max_head_dim: int = 128,
    require_even_head_dim: bool = False,
) -> int:
    """Resolve an exact divisor `n_heads | d_model` safe for odd, prime, and ultrawide `d_model`.

    Closes `#2941 F-10`:
    - Returns `1` for odd and prime widths (`1, 3, 7, 17, 65, 257`), eliminating `% 2` crashes.
    - Preserves canonical `4 / 2 / 1` defaults for `d_model <= 512` (honoring
      `require_even_head_dim` for `F5` DiffAttn paired heads so `(d_model // n_heads) % 2 == 0`
      when `d_model` is even).
    - Scales `n_heads` cleanly (`16, 32, 64, 128`) for wide `d_model >= 1024` so `head_dim` stays
      anchored near `target_head_dim=64` and `<= max_head_dim` (preventing `head_dim > 256` SSA
      crashes at `d_model in {2048, 4096, 8192}`).
    """
    if isinstance(d_model, bool) or not isinstance(d_model, (int, np.integer)):
        raise TypeError(f"d_model must be int >= 1, got {type(d_model).__name__}")
    if isinstance(target_head_dim, bool) or isinstance(max_head_dim, bool):
        raise TypeError("target_head_dim and max_head_dim must be strict ints")
    d = int(d_model)
    t_hd = int(target_head_dim)
    m_hd = int(max_head_dim)
    if d < 1:
        raise ValueError(f"TRAINER_SAFE_HEAD_INVALID_DIM: d_model must be >= 1, got {d}")
    if t_hd < 1 or m_hd < 1 or m_hd < t_hd:
        raise ValueError(
            f"TRAINER_SAFE_HEAD_INVALID_BOUNDS: require 1 <= target_head_dim ({t_hd}) "
            f"<= max_head_dim ({m_hd})"
        )
    need_even_hd = bool(require_even_head_dim) and (d % 2 == 0)
    if d <= 512:
        if need_even_hd:
            if d % 8 == 0 and (d // 4) <= m_hd:
                return 4
            if d % 4 == 0 and (d // 2) <= m_hd:
                return 2
            if d <= m_hd:
                return 1
        else:
            if d % 4 == 0 and (d // 4) <= m_hd:
                return 4
            if d % 2 == 0 and (d // 2) <= m_hd:
                return 2
            if d <= m_hd:
                return 1
    min_hd = 2 if need_even_hd else (1 if d < 8 else min(8, t_hd))
    divisors = [
        h
        for h in range(1, d + 1)
        if d % h == 0 and min_hd <= (d // h) <= m_hd and (not need_even_hd or ((d // h) % 2 == 0))
    ]
    if not divisors:
        return 1
    return min(divisors, key=lambda h: (abs((d // h) - t_hd), h))


V15_CANONICAL_MUP_BASE_WIDTH: int = 64


def compute_trainer_v15_mup_transfer(
    family_id: str,
    *,
    target_width: int,
    target_depth: int = 2,
    base_width: int = V15_CANONICAL_MUP_BASE_WIDTH,
    base_depth: int = 2,
    depth_alpha: float = 1.0,
    batch_ratio: float = 1.0,
    duration_ratio: float = 1.0,
) -> dict[str, Any]:
    """Unified `d_base=64` `muP / Complete(d)P / Modular Duality` transfer matching verifier."""
    from mars_titan.v15.tier_b.v15_hpo_and_scaling_verifier import transfer_v15_preset_to_width

    if (
        isinstance(batch_ratio, bool)
        or not isinstance(batch_ratio, int | float)
        or not math.isfinite(float(batch_ratio))
        or float(batch_ratio) <= 0.0
    ):
        raise ValueError(f"batch_ratio must be finite > 0.0; got {batch_ratio!r}")
    if (
        isinstance(duration_ratio, bool)
        or not isinstance(duration_ratio, int | float)
        or not math.isfinite(float(duration_ratio))
        or float(duration_ratio) <= 0.0
    ):
        raise ValueError(f"duration_ratio must be finite > 0.0; got {duration_ratio!r}")
    fam_map: dict[str, Literal["F1", "F2", "F3", "F4", "F5"]] = {
        "F1": "F1",
        "F2": "F2",
        "F3": "F3",
        "F4": "F4",
        "F5": "F5",
    }
    fam_norm = str(family_id).strip().upper()
    fam_lit = fam_map.get(fam_norm)
    if fam_lit is None:
        raise ValueError(f"Unsupported canonical V15 family_id={family_id!r}; expected F1..F5")
    tr = transfer_v15_preset_to_width(
        fam_lit,
        target_width=target_width,
        target_depth=target_depth,
        base_width=base_width,
        base_depth=base_depth,
        depth_alpha=depth_alpha,
    )
    sde_ratio = math.sqrt(float(batch_ratio) / float(duration_ratio))
    return {
        "family_id": tr.family_id,
        "base_width": int(base_width),
        "target_width": int(tr.target_width),
        "base_depth": int(base_depth),
        "target_depth": int(tr.target_depth),
        "depth_alpha": float(depth_alpha),
        "sde_ratio": sde_ratio,
        "adamw_hidden_lr": float(tr.adamw_hidden_lr) * sde_ratio,
        "adamw_readout_lr": float(tr.adamw_readout_lr) * sde_ratio,
        "adamw_input_lr": float(tr.adamw_input_lr) * sde_ratio,
        "adamw_norm_bias_lr": float(tr.adamw_norm_bias_lr) * sde_ratio,
        "adamw_router_width_lr": float(tr.adamw_router_width_lr) * sde_ratio,
        "muon_hidden_lr": float(tr.muon_hidden_lr) * sde_ratio,
        "adamw_hidden_wd": float(tr.adamw_hidden_wd) * sde_ratio,
        "muon_hidden_wd": float(tr.muon_hidden_wd) * sde_ratio,
        "transferred": tr,
    }


def build_mup_modular_duality_muon_optimizer(
    model: nn.Module,
    *,
    base_width: int = V15_CANONICAL_MUP_BASE_WIDTH,
    width: int,
    base_lr: float,
    weight_decay: float,
    warmup_steps: int,
    v15_native_mode: bool = False,
    family: str = "",
    base_depth: int = 2,
    depth: int = 2,
    depth_alpha: float = 1.0,
    batch_ratio: float = 1.0,
    duration_ratio: float = 1.0,
    use_wsd_bema_tail: bool = False,
    bema_rho: float = 1.0,
    bema_kappa: float = 0.5,
    bema_eta: float = 0.5,
    bema_lag_scale: float = 1.0,
    wsd_total_steps: int | None = None,
    wsd_warmup_frac: float = 0.05,
    wsd_cooldown_frac: float = 0.20,
    wsd_decay_shape: str = "1-sqrt",
    wsd_min_lr_ratio: float = 0.05,
    readout_lr_floor: float | None = None,
    readout_weight_decay: float = 0.0,
    muon_momentum: float = 0.95,
    bema_cpu_offload: bool = False,
) -> ScheduleFreeMuonOptimizer:
    """Build `ScheduleFreeMuonOptimizer` with Modular Duality + width-invariant Muon LR (`F-05`).

    Closes `#2941 F-05` and `#3065 Bug 5` (`d_base=64` canonical V15 alignment + WSD+BEMA tail):
    - Uses `apply_mup_init_and_param_groups` for proper `muP` weight initialization and AdamW
      `1 / m_N` readout (`UnifiedHorizonHead`, heads) & `1.0x` input/norm/router LRs.
    - Routes `hidden_2d` matrices (`ndim in {2, 3}`, `min(rows, cols) >= 2`) to `use_muon=True`,
      `modular_duality=True` (`scale = sqrt(d_out / d_in)`), `rms_match_adamw=False`, with
      **width-independent** Complete(d)P Muon LR `base_lr * m_L^(alpha - 1) * sqrt(m_B / m_D)`
      (eliminating `1/m_N` + `0.2*sqrt(max(r,c))` $O(D^{-1/2})$ collapse and `4x` aspect error).
    """
    if readout_lr_floor is not None:
        if (
            type(readout_lr_floor) is bool
            or not isinstance(readout_lr_floor, (int, float))
            or not math.isfinite(float(readout_lr_floor))
            or float(readout_lr_floor) <= 0.0
        ):
            raise ValueError(
                f"readout_lr_floor must be a finite float > 0; got {readout_lr_floor!r}"
            )
    if (
        type(readout_weight_decay) is bool
        or not isinstance(readout_weight_decay, (int, float))
        or not math.isfinite(float(readout_weight_decay))
        or float(readout_weight_decay) < 0.0
    ):
        raise ValueError(
            f"readout_weight_decay must be a finite float >= 0; got {readout_weight_decay!r}"
        )
    no_wd_roles = ("readout", "input_or_embed_decay", "router_decay", "router_no_decay")
    raw_groups = apply_mup_init_and_param_groups(
        model,
        base_width=int(base_width),
        width=int(width),
        base_lr=float(base_lr),
        weight_decay=float(weight_decay),
        base_depth=int(base_depth),
        depth=int(depth),
        depth_alpha=float(depth_alpha),
        batch_ratio=float(batch_ratio),
        duration_ratio=float(duration_ratio),
        apply_init=True,
        reinit_weights=False,
        geometry_strict_mup=bool(v15_native_mode),
        scale_invariant_readout=bool(v15_native_mode),
        ortho_init_f2_readback=bool(v15_native_mode and str(family) == "holographic_brain"),
    )
    m_l = float(depth) / float(base_depth)
    sde_ratio = math.sqrt(float(batch_ratio) / float(duration_ratio))
    depth_lr_mult = m_l ** (float(depth_alpha) - 1.0)
    eta_muon = float(base_lr) * depth_lr_mult * sde_ratio
    muon_lr_scale_meta = depth_lr_mult * sde_ratio
    eff_wsd_total = wsd_total_steps if bool(use_wsd_bema_tail) else None
    eff_warmup_steps = (
        0 if (bool(use_wsd_bema_tail) and eff_wsd_total is not None) else int(warmup_steps)
    )

    muon_groups: list[dict[str, Any]] = []
    for raw_g in raw_groups:
        g = dict(raw_g)
        if eff_warmup_steps == 0 and eff_wsd_total is not None and "warmup_steps" in g:
            g["warmup_steps"] = 0
        role = str(g.get("mup_role", ""))
        if role in ("router_decay", "router_no_decay"):
            g["lr"] = float(g["lr"]) / 3.0
        if role == "readout" and readout_lr_floor is not None:
            g["lr"] = max(float(g["lr"]), float(readout_lr_floor))
        if role in no_wd_roles:
            g["weight_decay"] = float(readout_weight_decay) if role == "readout" else 0.0
        if role == "hidden_2d":
            p_list = list(g["params"])
            muon_ps = [
                p
                for p in p_list
                if p.ndim in (2, 3) and min(int(p.shape[-2]), int(p.shape[-1])) >= 2
            ]
            adam_ps = [
                p
                for p in p_list
                if not (p.ndim in (2, 3) and min(int(p.shape[-2]), int(p.shape[-1])) >= 2)
            ]
            if muon_ps:
                g_m = dict(
                    g,
                    params=muon_ps,
                    lr=eta_muon,
                    mup_lr_scale=muon_lr_scale_meta,
                    mup_width_lr_scale=1.0,
                    _mup_width_undone=True,
                    use_muon=True,
                    modular_duality=True,
                    rms_match_adamw=False,
                )
                muon_groups.append(g_m)
            if adam_ps:
                muon_groups.append(dict(g, params=adam_ps, use_muon=False))
        else:
            muon_groups.append(dict(g, use_muon=False))

    return ScheduleFreeMuonOptimizer(
        muon_groups,
        lr=float(base_lr),
        betas=(0.9, 0.95),
        eps=1e-10,
        weight_decay=float(weight_decay),
        warmup_steps=eff_warmup_steps,
        router_lr_scale=None,
        auto_classify_tensors=False,
        muon_momentum=float(muon_momentum),
        rms_match_adamw=False,
        modular_duality=True,
        use_polar_express=True,
        nesterov_muon=True,
        cautious_weight_decay=True,
        use_bf16_ns=False,
        use_wsd_bema_tail=bool(use_wsd_bema_tail),
        bema_rho=float(bema_rho),
        bema_kappa=float(bema_kappa),
        bema_eta=float(bema_eta),
        bema_lag_scale=float(bema_lag_scale),
        bema_cpu_offload=bool(bema_cpu_offload),
        wsd_total_steps=eff_wsd_total,
        wsd_warmup_frac=float(wsd_warmup_frac),
        wsd_cooldown_frac=float(wsd_cooldown_frac),
        wsd_decay_shape=str(wsd_decay_shape),
        wsd_min_lr_ratio=float(wsd_min_lr_ratio),
    )


class _MultiScale10TFModelWrapper(nn.Module):
    """Opt-in Wave-11 10-TF + Intra-Session Trajectory + QuantMind Fusion wrapper.

    Attaches ``MultiScale10TFFusionAdapter`` onto any family model (``F1..F5`` + ``3MEM``)
    with strict IEEE FP32 math, zero host/``cuSOLVER`` syncs, zero runtime ``torch.tensor``,
    and zero ``torch._dynamo`` graph breaks.

    When a batch omits 10-TF keys (``tf_features`` / ``multires_10tf_features``), a zero-observed
    mask is passed so ``delta_h == 0`` and ``pred_return`` / ``alpha`` remain bit-exact to
    ``base_model``. When 10-TF features are supplied, the precision-gated residual fuses cleanly
    into ``final_hidden`` and ``alpha`` / ``pred_return`` with live step-0 gradients.
    """

    def __init__(
        self,
        base_model: nn.Module,
        *,
        hidden_dim: int,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        from mars_titan.data.multires_10tf_direct_fusion_v11 import (
            MultiScale10TFConfig,
            MultiScale10TFFusionAdapter,
        )

        d = int(hidden_dim)
        if int(n_heads) > 0 and d % int(n_heads) == 0 and (d // int(n_heads)) <= 256:
            eff_heads = int(n_heads)
        else:
            eff_heads = resolve_trainer_safe_head_count(d, max_head_dim=128)

        self.base_model = base_model
        self.hidden_dim = d
        self.tf10_config = MultiScale10TFConfig(hidden_dim=d, n_heads=eff_heads)
        self.adapter_10tf = MultiScale10TFFusionAdapter(self.tf10_config)
        self.tf10_alpha_delta = nn.Linear(d, 1, bias=False)
        nn.init.normal_(self.tf10_alpha_delta.weight, mean=0.0, std=0.02 / math.sqrt(max(d, 1)))

    @property
    def base_config(self) -> Any:
        return getattr(self.base_model, "base_config", getattr(self.base_model, "config", None))

    def reset_memory(self) -> None:
        if hasattr(self.base_model, "reset_memory"):
            self.base_model.reset_memory()

    def step_matured(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self.base_model, "step_matured"):
            return self.base_model.step_matured(*args, **kwargs)
        return None

    def detach_state(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self.base_model, "detach_state"):
            return self.base_model.detach_state(*args, **kwargs)
        return None

    def reset_grpo_loto_prior(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self.base_model, "reset_grpo_loto_prior"):
            return self.base_model.reset_grpo_loto_prior(*args, **kwargs)
        return None

    def _apply_10tf_fusion(
        self,
        h_base: torch.Tensor,
        tf_features: torch.Tensor,
        observed_mask: torch.Tensor | None,
        traj_features: torch.Tensor | None,
        traj_mask: torch.Tensor | None,
        quantmind_features: torch.Tensor | None,
        quantmind_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        dev = h_base.device
        orig_dt = h_base.dtype
        cd = torch.float64 if orig_dt == torch.float64 else torch.float32
        autocast_dev = "cuda" if dev.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            h_in = h_base.to(device=dev, dtype=cd)
            h_fused, tf_diag = self.adapter_10tf(
                tf_features.to(device=dev, dtype=cd),
                observed_mask=observed_mask.to(device=dev, dtype=cd)
                if observed_mask is not None
                else None,
                traj_features=traj_features.to(device=dev, dtype=cd)
                if traj_features is not None
                else None,
                traj_mask=traj_mask.to(device=dev, dtype=cd) if traj_mask is not None else None,
                quantmind_features=quantmind_features.to(device=dev, dtype=cd)
                if quantmind_features is not None
                else None,
                quantmind_mask=quantmind_mask.to(device=dev, dtype=cd)
                if quantmind_mask is not None
                else None,
                base_latent=h_in,
            )
            delta_h = h_fused - h_in
            delta_alpha = torch.nn.functional.linear(
                delta_h,
                self.tf10_alpha_delta.weight.to(device=dev, dtype=cd),
            )
        return (
            h_fused.to(dtype=orig_dt),
            delta_alpha.to(dtype=orig_dt),
            tf_diag,
        )

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        raw_out = self.base_model(batch, *args, **kwargs)
        if not isinstance(raw_out, Mapping):
            return raw_out
        out: dict[str, Any] = dict(raw_out)

        fh = out.get("final_hidden")
        ref_t = (
            fh
            if isinstance(fh, torch.Tensor)
            else (
                out.get("pred_return")
                if isinstance(out.get("pred_return"), torch.Tensor)
                else out.get("alpha")
            )
        )
        if not isinstance(ref_t, torch.Tensor) or ref_t.ndim < 1:
            return out

        n_assets = int(ref_t.shape[0])
        dev = ref_t.device
        cd = torch.float64 if ref_t.dtype == torch.float64 else torch.float32
        if isinstance(fh, torch.Tensor) and fh.ndim == 2 and int(fh.shape[-1]) == self.hidden_dim:
            h_base = fh
        else:
            h_base = torch.zeros((n_assets, self.hidden_dim), device=dev, dtype=cd)

        tf_feat = batch.get("tf_features")
        if tf_feat is None:
            tf_feat = batch.get("multires_10tf_features")

        obs_mask = batch.get("tf_observed_mask")
        if obs_mask is None:
            obs_mask = batch.get("multires_10tf_observed_mask")
        if obs_mask is None:
            cand_om = batch.get("observed_mask")
            if (
                isinstance(cand_om, torch.Tensor)
                and cand_om.ndim == 2
                and int(cand_om.shape[0]) == n_assets
                and int(cand_om.shape[-1]) == self.tf10_config.n_timeframes
            ):
                obs_mask = cand_om

        if not isinstance(tf_feat, torch.Tensor):
            tf_feat = torch.zeros(
                (n_assets, self.tf10_config.n_timeframes, self.tf10_config.in_channels),
                device=dev,
                dtype=cd,
            )
            obs_mask = torch.zeros(
                (n_assets, self.tf10_config.n_timeframes),
                device=dev,
                dtype=cd,
            )

        traj_feat = batch.get("traj_features")
        traj_mask = batch.get("traj_mask")
        qm_feat = batch.get("quantmind_features")
        qm_mask = batch.get("quantmind_mask")

        h_fused, delta_alpha, tf_diag = self._apply_10tf_fusion(
            h_base,
            tf_feat,
            obs_mask if isinstance(obs_mask, torch.Tensor) else None,
            traj_feat if isinstance(traj_feat, torch.Tensor) else None,
            traj_mask if isinstance(traj_mask, torch.Tensor) else None,
            qm_feat if isinstance(qm_feat, torch.Tensor) else None,
            qm_mask if isinstance(qm_mask, torch.Tensor) else None,
        )

        if isinstance(fh, torch.Tensor) and fh.ndim == 2 and int(fh.shape[-1]) == self.hidden_dim:
            out["final_hidden"] = h_fused
        else:
            out["tf10_fused_hidden"] = h_fused

        for key in ("alpha", "pred_return"):
            val = out.get(key)
            if isinstance(val, torch.Tensor) and int(val.shape[0]) == n_assets:
                da = delta_alpha.to(device=val.device, dtype=val.dtype)
                if val.ndim == 1:
                    out[key] = val + da.squeeze(-1)
                elif val.ndim == 2:
                    out[key] = val + da
        # M04 fix: propagate adapter delta into loop_outputs[-1] so Stage-6 loss trains the adapter!
        louts = out.get("loop_outputs")
        if isinstance(louts, list) and louts and isinstance(louts[-1], dict):
            last_l = dict(louts[-1])
            for key in ("alpha", "pred_return"):
                lv = last_l.get(key)
                if isinstance(lv, torch.Tensor) and int(lv.shape[0]) == n_assets:
                    da = delta_alpha.to(device=lv.device, dtype=lv.dtype)
                    last_l[key] = (lv + da.squeeze(-1)) if lv.ndim == 1 else (lv + da)
            out["loop_outputs"] = [*louts[:-1], last_l]

        out["tf10_scale_weights"] = tf_diag["scale_weights"]
        out["tf10_scale_precision_mean"] = tf_diag["scale_precision_mean"]
        out["tf10_observed_scale_frac"] = tf_diag["observed_scale_frac"]
        out["tf10_effective_scale_entropy"] = tf_diag["effective_scale_entropy"]
        out["tf10_traj_weight"] = tf_diag["traj_weight"]
        out["tf10_quantmind_weight"] = tf_diag["quantmind_weight"]
        return out


class _ObsessiveQuantToolkitModelWrapper(nn.Module):
    """Opt-in Wave-11 40-channel Obsessive Institutional Quant Toolkit Fusion wrapper.

    Fuses strictly-causal 40-channel ``obsessive_quant_features`` (with explicit
    ``obsessive_quant_mask``) via ``ObsessiveQuantFusionLayer`` into ``final_hidden`` and
    ``alpha``/``pred_return`` across all 5 families + 3MEM with strict IEEE FP32, 0 syncs,
    0 Dynamo breaks, and bit-exact ``0.00e+00`` identity when 40-channel keys are omitted.
    """

    def __init__(
        self,
        base_model: nn.Module,
        *,
        hidden_dim: int,
        market: str = "US",
    ) -> None:
        super().__init__()
        from mars_titan.data.obsessive_quant_financial_toolkit_v11 import (
            OBSESSIVE_QUANT_NUM_FEATURES,
            ObsessiveQuantFusionLayer,
            ObsessiveQuantToolkitConfig,
        )

        mkt_u = str(market).strip().upper()
        if mkt_u not in VALID_MARKETS:
            raise ValueError(f"FM-8 violation: invalid market {market!r}")
        d = int(hidden_dim)
        self.base_model = base_model
        self.hidden_dim = d
        self.in_features = OBSESSIVE_QUANT_NUM_FEATURES
        self.obs_quant_config = ObsessiveQuantToolkitConfig(
            market=mkt_u,  # type: ignore[arg-type]
            hidden_dim=d,
        )
        self.obs_quant_fusion = ObsessiveQuantFusionLayer(self.obs_quant_config)
        self.obs_quant_alpha_delta = nn.Linear(d, 1, bias=False)
        nn.init.normal_(
            self.obs_quant_alpha_delta.weight, mean=0.0, std=0.02 / math.sqrt(max(d, 1))
        )

    @property
    def base_config(self) -> Any:
        return getattr(self.base_model, "base_config", getattr(self.base_model, "config", None))

    def reset_memory(self) -> None:
        if hasattr(self.base_model, "reset_memory"):
            self.base_model.reset_memory()

    def step_matured(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self.base_model, "step_matured"):
            return self.base_model.step_matured(*args, **kwargs)
        return None

    def detach_state(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self.base_model, "detach_state"):
            return self.base_model.detach_state(*args, **kwargs)
        return None

    def reset_grpo_loto_prior(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self.base_model, "reset_grpo_loto_prior"):
            return self.base_model.reset_grpo_loto_prior(*args, **kwargs)
        return None

    def _apply_obs_quant_fusion(
        self,
        h_base: torch.Tensor,
        quant_features: torch.Tensor,
        observed_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        dev = h_base.device
        orig_dt = h_base.dtype
        cd = torch.float64 if orig_dt == torch.float64 else torch.float32
        autocast_dev = "cuda" if dev.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            h_in = h_base.to(device=dev, dtype=cd)
            h_fused, q_diag = self.obs_quant_fusion(
                quant_features.to(device=dev, dtype=cd),
                observed_mask.to(device=dev, dtype=cd) if observed_mask is not None else None,
                base_latent=h_in,
            )
            delta_h = h_fused - h_in
            delta_alpha = torch.nn.functional.linear(
                delta_h,
                self.obs_quant_alpha_delta.weight.to(device=dev, dtype=cd),
            )
        return h_fused.to(dtype=orig_dt), delta_alpha.to(dtype=orig_dt), q_diag

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        raw_out = self.base_model(batch, *args, **kwargs)
        if not isinstance(raw_out, Mapping):
            return raw_out
        out: dict[str, Any] = dict(raw_out)

        fh = out.get("final_hidden")
        ref_t = (
            fh
            if isinstance(fh, torch.Tensor)
            else (
                out.get("pred_return")
                if isinstance(out.get("pred_return"), torch.Tensor)
                else out.get("alpha")
            )
        )
        if not isinstance(ref_t, torch.Tensor) or ref_t.ndim < 1:
            return out

        n_assets = int(ref_t.shape[0])
        dev = ref_t.device
        cd = torch.float64 if ref_t.dtype == torch.float64 else torch.float32
        if isinstance(fh, torch.Tensor) and fh.ndim == 2 and int(fh.shape[-1]) == self.hidden_dim:
            h_base = fh
        else:
            h_base = torch.zeros((n_assets, self.hidden_dim), device=dev, dtype=cd)

        q_feat = batch.get("obsessive_quant_features")
        q_mask = batch.get("obsessive_quant_mask")
        if not isinstance(q_feat, torch.Tensor):
            q_feat = torch.zeros((n_assets, self.in_features), device=dev, dtype=cd)
            q_mask = torch.zeros((n_assets, self.in_features), device=dev, dtype=cd)

        h_fused, delta_alpha, q_diag = self._apply_obs_quant_fusion(
            h_base,
            q_feat,
            q_mask if isinstance(q_mask, torch.Tensor) else None,
        )
        if isinstance(fh, torch.Tensor) and fh.ndim == 2 and int(fh.shape[-1]) == self.hidden_dim:
            out["final_hidden"] = h_fused
        else:
            out["obs_quant_fused_hidden"] = h_fused

        for key in ("alpha", "pred_return"):
            val = out.get(key)
            if isinstance(val, torch.Tensor) and int(val.shape[0]) == n_assets:
                da = delta_alpha.to(device=val.device, dtype=val.dtype)
                if val.ndim == 1:
                    out[key] = val + da.squeeze(-1)
                elif val.ndim == 2:
                    out[key] = val + da
        # M04 fix: propagate 40-ch adapter delta into loop_outputs[-1] so Stage-6 loss trains it!
        louts = out.get("loop_outputs")
        if isinstance(louts, list) and louts and isinstance(louts[-1], dict):
            last_l = dict(louts[-1])
            for key in ("alpha", "pred_return"):
                lv = last_l.get(key)
                if isinstance(lv, torch.Tensor) and int(lv.shape[0]) == n_assets:
                    da = delta_alpha.to(device=lv.device, dtype=lv.dtype)
                    last_l[key] = (lv + da.squeeze(-1)) if lv.ndim == 1 else (lv + da)
            out["loop_outputs"] = [*louts[:-1], last_l]

        out["obs_quant_block_weights"] = q_diag["block_weights"]
        out["obs_quant_precision_mean"] = q_diag["block_precision_mean"]
        out["obs_quant_observed_frac"] = q_diag["observed_feature_frac"]
        return out


_FM8_ISOLATED_HEAD_OR_SCALER_TOKENS: tuple[str, ...] = (
    "head",
    "alpha",
    "pred",
    "readout",
    "quantile",
    "scaler",
    "norm_stat",
    "running_mean",
    "running_var",
    "num_batches_tracked",
    "_traces",
    "memory_state",
    "ocrc_",
    "loto_",
    "matured_",
    "liq_head",
    "cal_head",
    "obs_quant_alpha_delta",
    "tf10_alpha_delta",
)


def load_crypto_pretrain_backbone_fm8_isolated(
    model: nn.Module,
    checkpoint_path: Path | str,
    *,
    target_market: str,
) -> dict[str, Any]:
    """Transfer ONLY shape-matched backbone weights from a CRYPTO 24/7 trajectory checkpoint.

    Guarantees strict FM-8 market isolation: target heads, alpha/pred/quantile readouts,
    input scalers, and episodic/causal state buffers are NEVER overwritten across markets.
    """
    tgt_mkt = str(target_market).strip().upper()
    if tgt_mkt not in VALID_MARKETS:
        raise ValueError(f"FM-8 violation: invalid target_market {target_market!r}")
    p = Path(checkpoint_path)
    if not p.is_file():
        raise FileNotFoundError(f"Crypto pretrain checkpoint not found: {p}")

    raw = _safe_torch_load(p, map_location="cpu", verify_sha256=True, allow_missing_sha256=True)
    if isinstance(raw, Mapping):
        src_mkt = str(raw.get("market", "CRYPTO")).strip().upper()
        sd_src = raw.get("model_state_dict") or raw.get("state_dict") or raw
    else:
        src_mkt = "CRYPTO"
        sd_src = raw
    if not isinstance(sd_src, Mapping):
        raise ValueError(f"Invalid checkpoint state_dict in {p}")

    loaded_keys: list[str] = []
    skipped_head_keys: list[str] = []
    skipped_mismatch_keys: list[str] = []
    n_skipped_buffers = sum(1 for _ in model.named_buffers())

    # FM-8 P1-FM8-BUF fix: iterate ONLY over `named_parameters()`, NEVER `named_buffers()`,
    # so zero market-specific turbulence/conformal/governor/episodic buffers bleed across markets.
    with torch.no_grad():
        for k, dst_p in model.named_parameters():
            k_low = k.lower()
            if any(tok in k_low for tok in _FM8_ISOLATED_HEAD_OR_SCALER_TOKENS):
                skipped_head_keys.append(k)
                continue
            src_t = sd_src.get(k)
            if not isinstance(src_t, torch.Tensor):
                continue
            if tuple(src_t.shape) != tuple(dst_p.shape):
                skipped_mismatch_keys.append(k)
                continue
            if not torch.isfinite(src_t).all():
                skipped_mismatch_keys.append(k)
                continue
            dst_p.copy_(src_t.to(device=dst_p.device, dtype=dst_p.dtype))
            loaded_keys.append(k)

    return dict(
        checkpoint=str(p.name),
        source_market=src_mkt,
        target_market=tgt_mkt,
        fm8_heads_isolated=True,
        fm8_buffers_isolated=True,
        loaded_backbone_keys=len(loaded_keys),
        skipped_head_or_scaler_keys=len(skipped_head_keys),
        skipped_buffers=int(n_skipped_buffers),
        skipped_shape_mismatch_keys=len(skipped_mismatch_keys),
        loaded_backbone_key_samples=loaded_keys[:8],
        skipped_head_key_samples=skipped_head_keys[:8],
    )


def build_super_champion_model(
    spec: SuperChampionSpec,
    *,
    market: str,
    dims: Mapping[str, int],
    hidden_dim: int,
    seed: int,
    is_cuda: bool,
    tabm_k: int = 0,
    backbone_layers: int = 0,
    memory_heads: int = 0,
    num_experts: int = 0,
    wave6a_innovations: Sequence[str] = (),
    f5_variant_override: str | None = None,
    enable_wave7_noise_rejection: bool = False,
    enable_interloop: bool | None = None,
    interloop_k: int | None = None,
    enable_conscious: bool | None = None,
    enable_gauge: bool | None = None,
    enable_apex_synthesis: bool | None = None,
    enable_10tf_fusion: bool = False,
    enable_obsessive_quant_toolkit: bool = False,
    gross_floor: float = HARD_GROSS_FLOOR_MIN,
    fixed_head_dim: int = 0,
) -> tuple[nn.Module, list[Any]]:
    """Construct base architecture & attach Multimodal + DCA + Carbon + opt-in Wave-6/7/8/11."""
    mkt_norm = str(market).strip().upper()
    if mkt_norm not in VALID_MARKETS:
        raise ValueError(f"FM-8 violation: invalid market {market!r}; valid: {VALID_MARKETS}")
    base_mkt: Literal["US", "CN"] = "CN" if mkt_norm == "CN" else "US"
    handles: list[Any] = []
    d = int(hidden_dim)
    if int(fixed_head_dim) < 0:
        raise ValueError(f"fixed_head_dim must be >= 0, got {fixed_head_dim}")
    if int(fixed_head_dim) > 0:
        if d < int(fixed_head_dim) or (d % int(fixed_head_dim) != 0):
            raise ValueError(f"fixed_head_dim={fixed_head_dim} must evenly divide hidden_dim={d}")
        n_heads = max(1, d // int(fixed_head_dim))
    elif int(memory_heads) > 0 and d % int(memory_heads) == 0:
        n_heads = int(memory_heads)
    else:
        n_heads = resolve_trainer_safe_head_count(
            d,
            max_head_dim=128,
            require_even_head_dim=(spec.kind == "f5"),
        )
    eff_tabm_k = int(tabm_k) if int(tabm_k) > 0 else 8
    dims_d = dict(dims)

    def _maybe_wrap_frontier(m_in: nn.Module) -> nn.Module:
        m_cur = m_in
        if bool(enable_10tf_fusion):
            m_cur = _MultiScale10TFModelWrapper(m_cur, hidden_dim=d, n_heads=n_heads)
        if bool(enable_obsessive_quant_toolkit):
            m_cur = _ObsessiveQuantToolkitModelWrapper(m_cur, hidden_dim=d, market=mkt_norm)
        eff_il = bool(spec.use_interloop) if enable_interloop is None else bool(enable_interloop)
        if eff_il:
            from mars_titan.models.mmarrs.intermediate_depth_compute_sota import (
                get_interloop_family_preset,
                wrap_family_with_interloop,
            )

            il_cfg = None
            if interloop_k is not None:
                k_clamped = max(1, min(3, int(interloop_k)))
                il_cfg = replace(get_interloop_family_preset(spec.family), max_loops=k_clamped)
            m_cur = wrap_family_with_interloop(m_cur, spec.family, config=il_cfg)
        eff_con = bool(spec.use_conscious) if enable_conscious is None else bool(enable_conscious)
        if eff_con:
            from mars_titan.models.mmarrs.consciousness_predictive_brain_sota import (
                wrap_family_with_consciousness,
            )

            m_cur = wrap_family_with_consciousness(m_cur, spec.family)
        eff_gau = bool(spec.use_gauge) if enable_gauge is None else bool(enable_gauge)
        if eff_gau:
            from mars_titan.models.mmarrs.riemannian_gauge_alpha_sota import (
                RiemannianGaugeConfig,
                wrap_family_with_riemannian_gauge,
            )

            g_cfg = RiemannianGaugeConfig(
                hidden_dim=d,
                metric_rank=min(12, d),
                market="CN" if str(market).upper() == "CN" else "US",
            )
            m_cur = wrap_family_with_riemannian_gauge(m_cur, spec.family, config=g_cfg)
        eff_apex = (
            bool(spec.use_apex_synthesis)
            if enable_apex_synthesis is None
            else bool(enable_apex_synthesis)
        )
        if eff_apex:
            from mars_titan.models.mmarrs.apex_synthesis_sota import (
                build_apex_synthesis_wrapper,
                get_apex_synthesis_family_preset,
            )

            apex_tag = (
                spec.champion_id
                if spec.champion_id in APEX_SYNTHESIS_VARIATION_ORDER
                else ("3MEM_M8_apex_synthesis" if spec.kind == "3mem" else spec.family)
            )
            apex_ov: dict[str, Any] = dict(
                gross_floor=max(float(gross_floor), HARD_GROSS_FLOOR_MIN),
            )
            if interloop_k is not None:
                apex_ov["max_loops"] = max(1, min(3, int(interloop_k)))
            apex_cfg = get_apex_synthesis_family_preset(
                apex_tag,
                hidden_dim=d,
                market="CN" if str(market).upper() == "CN" else "US",
                **apex_ov,
            )
            m_cur = build_apex_synthesis_wrapper(m_cur, apex_tag, config=apex_cfg)
        # E02 fix: attach Stage-6 depth residual adapter inside _maybe_wrap_frontier so ALL
        # families (`omni`, `f5`, `3mem`, `F1..F4`) honor `backbone_layers > 2`!
        if int(backbone_layers) > 2 and not hasattr(m_cur, "stage6_depth_adapter"):
            depth_target_head: nn.Module | None = None
            for cand_owner in (
                m_cur,
                getattr(m_cur, "core", None),
                getattr(m_cur, "base_model", None),
            ):
                if (
                    cand_owner is not None
                    and hasattr(cand_owner, "head")
                    and isinstance(cand_owner.head, nn.Module)
                ):
                    depth_target_head = cand_owner.head
                    break
            depth_ad = _Stage6DepthResidualAdapter(d, n_extra=int(backbone_layers) - 2)
            m_cur.stage6_depth_adapter = depth_ad
            if depth_target_head is not None:
                depth_target_head._stage6_depth_ad_ref = [depth_ad]  # type: ignore[attr-defined]
                handles.append(depth_target_head.register_forward_pre_hook(_stage6_depth_pre_hook))
            else:
                depth_readout = nn.Linear(d, 1)
                nn.init.normal_(depth_readout.weight, std=1e-3)
                nn.init.zeros_(depth_readout.bias)
                m_cur.stage6_depth_readout = depth_readout
                handles.append(m_cur.register_forward_hook(_stage6_depth_post_hook))
        m_cur._fm8_market = mkt_norm
        m_cur._market_mechanics = dict(MARKET_MECHANICS[mkt_norm])
        return _install_fm8_session_isolation(m_cur)

    if spec.kind == "omni":
        from mars_titan.models.mmarrs.omni_5family_grand_synthesis_sota import (
            build_omni_5family_apex,
        )

        omni_kw: dict[str, Any] = dict(dims_d)
        omni_kw["gross_floor"] = max(float(gross_floor), HARD_GROSS_FLOOR_MIN)
        if interloop_k is not None:
            omni_kw["max_loops"] = max(1, min(3, int(interloop_k)))
        if int(num_experts) >= 2:
            omni_kw["n_specialists"] = int(num_experts)
        model = build_omni_5family_apex(
            market=mkt_norm,  # type: ignore[arg-type]
            hidden_dim=d,
            seed=seed,
            **omni_kw,
        )
        return _maybe_wrap_frontier(model), handles

    if spec.kind == "f5":
        f5_var = str(f5_variant_override or spec.variant)
        is_ult = f5_var == "F5_apex_ultimate_sota"
        is_full_f5 = f5_var in (
            "F5_apex_agentic",
            "F5_apex_holonic",
            "F5_apex_arsenal32",
            "F5_apex_noise_disentangled",
            "F5_apex_ultimate_sota",
        )
        f5_tabm = int(tabm_k) if int(tabm_k) > 0 else (16 if is_full_f5 else 8)
        f5_exp = int(num_experts) if int(num_experts) > 0 else (8 if is_full_f5 else 6)
        f5_kw: dict[str, Any] = dict(dims_d)
        if is_ult:
            f5_kw["use_holonic_multiscale"] = True
            f5_kw["use_arsenal32"] = True
            f5_kw["use_extreme_noise_filter"] = True
            f5_kw["use_regime_gated_ttc"] = True
        elif enable_wave7_noise_rejection or spec.use_extreme_noise_filter:
            f5_kw["use_extreme_noise_filter"] = True
            f5_kw["use_regime_gated_ttc"] = True
        # Preserve each F5 variant's canonical max_loops (3 for full apex variants)
        model: nn.Module = build_mars_titan_f5_apex_agentic(
            "F5_apex_agentic" if is_ult else f5_var,
            market=base_mkt,
            hidden_dim=d,
            n_heads=n_heads,
            tabm_k=f5_tabm,
            num_experts=f5_exp,
            use_fused_blackwell_kernels=is_cuda,
            seed=int(seed),
            **f5_kw,
        )
        return _maybe_wrap_frontier(model), handles

    if spec.kind == "3mem":
        model = build_mars_titan_3mem_v3(
            spec.variant,
            market=base_mkt,
            hidden_dim=d,
            n_heads=n_heads,
            max_loops=spec.max_loops,
            tabm_k=eff_tabm_k,
            tabm_skip_members=eff_tabm_k,
            bptt_steps=spec.bptt_steps,
            norm_kind="rmsnorm",
            use_fused_blackwell_kernels=is_cuda,
            seed=seed,
            **dims_d,
        )
    else:
        mkw: dict[str, Any] = dict(dims_d, hidden_dim=d, norm_kind="rmsnorm", seed=seed)
        if spec.family == "holographic_brain":
            mkw["max_cycles"] = spec.max_loops
            if spec.use_polar_head:
                mkw["use_polar_alpha_head"] = True
        else:
            mkw["bptt_steps"] = spec.bptt_steps
            mkw["use_fused_blackwell_kernels"] = is_cuda
            mkw["max_loops"] = spec.max_loops
            # #462 P1-2: enable TabM K>=8 across F1/F3/F4 & dual-level rank on F3/F4
            mkw["tabm_k"] = eff_tabm_k
            mkw["tabm_members"] = eff_tabm_k
            if spec.family in ("mmarrs_titan", "titans_cognitive_core"):
                mkw["use_dual_level_rank_input"] = True
            if spec.family == "mmarrs_titan":
                if spec.use_diff_xasset_attn:
                    mkw["use_diff_xasset_attn"] = True
                if int(num_experts) > 0:
                    mkw["n_shared_experts"] = 2
                    mkw["n_routed_experts"] = max(2, int(num_experts) - 2)
            if spec.use_polar_head:
                mkw["use_polar_alpha_head"] = True
            if int(fixed_head_dim) > 0 or int(memory_heads) > 0 or d > 512:
                mkw["n_attn_heads"] = n_heads
        model = build_family_model(spec.variant, market=base_mkt, family=spec.family, **mkw)

    # Attach order (#455 P0-2): 1. DCA -> 2. Carbon Winner -> 3. MultimodalFrontier LAST
    # so DCA on F2 (`NeuroBrainSOTA.forward`) never overwrites `MM3` `out["cm_align_loss"]`!
    if spec.dca_mode is not None and spec.kind == "family":
        dca_handle = attach_dca_to_model(
            model,
            spec.family,
            mode=spec.dca_mode,
            use_mhc=spec.dca_use_mhc,
            use_triton=is_cuda,
        )
        handles.append(dca_handle)

    if spec.carbon_adapter == "whitened_ortho_head":
        handles.append(
            attach_whitened_ortho_head(model, ortho_k=eff_tabm_k if int(tabm_k) > 0 else None)
        )
    elif spec.carbon_adapter == "f2_clifford":
        handles.append(attach_f2_algebraic_adapter(model, kind="clifford"))
    elif spec.carbon_adapter == "f2_ghrr":
        handles.append(attach_f2_algebraic_adapter(model, kind="ghrr"))
    elif spec.carbon_adapter == "f3_sigmoid_moe":
        n_routed_ov = max(2, int(num_experts) - 1) if int(num_experts) > 0 else None
        handles.append(attach_sigmoid_factor_moe_to_f3(model, n_routed_experts=n_routed_ov))
    elif spec.carbon_adapter == "f4_tools_v3_grpo":
        handles.append(
            attach_cognitive_tools_v3_to_f4(model, router_mode="soft", use_grpo_advantage=True)
        )

    if int(backbone_layers) > 2:
        # E02 fix: locate `.head` directly OR on wrapped `.base_model` (e.g. F5_super_champ)!
        depth_target_head: nn.Module | None = None
        if hasattr(model, "head") and isinstance(model.head, nn.Module):
            depth_target_head = model.head
        else:
            bm = getattr(model, "base_model", None)
            if bm is not None and hasattr(bm, "head") and isinstance(bm.head, nn.Module):
                depth_target_head = bm.head
        depth_ad = _Stage6DepthResidualAdapter(d, n_extra=int(backbone_layers) - 2)
        model.stage6_depth_adapter = depth_ad

        if depth_target_head is not None:
            depth_target_head._stage6_depth_ad_ref = [depth_ad]  # type: ignore[attr-defined]
            handles.append(depth_target_head.register_forward_pre_hook(_stage6_depth_pre_hook))
        else:
            # Fallback: apply depth residual directly to final_hidden -> alpha readout perturbation
            depth_readout = nn.Linear(d, 1)
            nn.init.normal_(depth_readout.weight, std=1e-3)
            nn.init.zeros_(depth_readout.bias)
            model.stage6_depth_readout = depth_readout
            handles.append(model.register_forward_hook(_stage6_depth_post_hook))

    mm_cfg_ov = None
    if int(fixed_head_dim) > 0 or int(memory_heads) > 0 or d > 512:
        from mars_titan.models.mmarrs.multimodal_frontier_sota import MultimodalFrontierConfig

        mm_cfg_ov = replace(
            MultimodalFrontierConfig.from_arm(spec.mm_arm, hidden_dim=d),
            n_heads=n_heads,
        )
    mm_handle = attach_multimodal_frontier_to_model(
        model, spec.family, arm=spec.mm_arm, config=mm_cfg_ov
    )
    handles.append(mm_handle)

    # Explicit Multi-Scale Holonic variation for F2 (`F2_holonic_multiscale` / `F2_holonic_apex`)
    if spec.use_holonic_multiscale and spec.family == "holographic_brain":
        if spec.use_holonic_apex:
            import inspect as _inspect

            from mars_titan.models.mmarrs import (
                holonic_multiscale_holographic_sota as _hol_mod,
            )

            _apex_builder = (
                getattr(_hol_mod, "build_holonic_wrapper", None) or attach_holonic_multiscale_to_f2
            )
            _sig = _inspect.signature(_apex_builder)
            if "use_holonic_apex" in _sig.parameters:
                handles.append(
                    _apex_builder(model, n_galaxies=24, gamma_init=0.15, use_holonic_apex=True)
                )
            elif hasattr(_hol_mod, "preset_f2_holonic_apex"):
                _cfg_h = _hol_mod.preset_f2_holonic_apex(hidden_dim=d)
                handles.append(attach_holonic_multiscale_to_f2(model, config=_cfg_h))
            else:
                handles.append(
                    attach_holonic_multiscale_to_f2(model, n_galaxies=24, gamma_init=0.15)
                )
        else:
            handles.append(attach_holonic_multiscale_to_f2(model, n_galaxies=24, gamma_init=0.15))

    # Explicit 32-Tool Arsenal variation for F4 (`F4_arsenal32`, base F4 untouched!)
    if spec.use_arsenal32 and spec.family == "titans_cognitive_core":
        handles.append(
            attach_massive_tool_arsenal_32_to_f4(
                model,
                market=base_mkt,
                top_k=8,
                gamma_init=0.15,
            )
        )

    # Opt-in Wave-6A architectural innovations (attached strictly AFTER DCA/Carbon/MM3!)
    for w6_key in wave6a_innovations:
        if w6_key == "W6_f2_phase_demod" and spec.use_holonic_multiscale:
            continue
        if w6_key in WAVE6A_ARCH_KEYS:
            handles.append(apply_wave6_innovation(model, w6_key))

    return _maybe_wrap_frontier(model), handles


def _normalize_dev_batch(raw: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if k in ("day_int", "session_day"):
            continue
        if isinstance(v, torch.Tensor):
            if v.dtype in (torch.bfloat16, torch.float16):
                raise TypeError(
                    f"STRICT_FP32_POLICY_VIOLATION (#1934): batch key {k!r} has forbidden "
                    f"sub-FP32 dtype {v.dtype} in _normalize_dev_batch"
                )
            out[k] = v
    # Align `physics_v4` / `high_snr_context` naming & 2D `macro` across split formats
    if "physics" not in out and "physics_v4" in out:
        out["physics"] = out["physics_v4"]
    if "context" not in out and "high_snr_context" in out:
        out["context"] = out["high_snr_context"]
    if "macro" in out and out["macro"].ndim == 1 and "prices" in out:
        out["macro"] = out["macro"].unsqueeze(0).expand(out["prices"].shape[0], -1).contiguous()
    return out


def _get_active_step_telemetry() -> Any | None:
    """Return active Track 2B `StepTelemetry` when installed, else `None` (zero overhead)."""
    try:
        from mars_titan.training.campaign_v13.telemetry import active_step_telemetry

        return active_step_telemetry()
    except Exception:  # noqa: BLE001
        return None


def _session_to_dev(s_cpu: Mapping[str, Any], dev: torch.device) -> dict[str, torch.Tensor]:
    tel = _get_active_step_telemetry()
    if tel is not None:
        tel.mark_h2d_start()
    try:
        out: dict[str, torch.Tensor] = {}
        for k, v in s_cpu.items():
            if k in ("day_int", "session_day"):
                continue
            if isinstance(v, torch.Tensor):
                if v.dtype in (torch.bfloat16, torch.float16):
                    raise TypeError(
                        f"STRICT_FP32_POLICY_VIOLATION (#1934): session key {k!r} has forbidden "
                        f"sub-FP32 dtype {v.dtype} in _session_to_dev"
                    )
                out[k] = v.to(device=dev, non_blocking=(dev.type == "cuda"))
        return _normalize_dev_batch(out)
    finally:
        if tel is not None:
            tel.mark_h2d_end()


def _iter_lazy_pinned_h2d(
    sessions: Sequence[dict[str, torch.Tensor]],
    dev: torch.device,
    *,
    yield_cpu: bool = False,
) -> Any:
    """Lazy O(2-session) double-buffered pinned H2D prefetcher (never calls `list(sessions)`)."""
    it = iter(sessions)
    try:
        first = next(it)
    except StopIteration:
        close_fn = getattr(it, "close", None)
        if callable(close_fn):
            close_fn()
        return
    except BaseException:
        close_fn = getattr(it, "close", None)
        if callable(close_fn):
            close_fn()
        raise
    stream = torch.cuda.Stream(device=dev)
    staging_slabs: list[dict[tuple[str, torch.dtype], torch.Tensor]] = [{}, {}]
    slot_events = [torch.cuda.Event(), torch.cuda.Event()]
    slot_in_flight = [False, False]

    def _stage(batch: Mapping[str, Any], slot: int) -> dict[str, Any]:
        tel = _get_active_step_telemetry()
        if tel is not None:
            tel.mark_h2d_start(stream=stream)
        try:
            if slot_in_flight[slot]:
                slot_events[slot].synchronize()
                slot_in_flight[slot] = False
            out_gpu: dict[str, Any] = {}
            slabs = staging_slabs[slot]
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    if not v.is_cuda:
                        need = int(v.numel())
                        skey = (k, v.dtype)
                        slab = slabs.get(skey)
                        if slab is None or int(slab.numel()) < need:
                            cap = max(need, int(math.ceil(float(need) * 1.25)), 1)
                            slab = torch.empty((cap,), dtype=v.dtype, pin_memory=True)
                            slabs[skey] = slab
                        view = slab[:need].view(v.shape)
                        view.copy_(v, non_blocking=False)
                        out_gpu[k] = view.to(dev, non_blocking=True)
                    else:
                        out_gpu[k] = v.to(dev, non_blocking=True)
                else:
                    out_gpu[k] = v
            slot_events[slot].record(stream)
            slot_in_flight[slot] = True
            return out_gpu
        finally:
            if tel is not None:
                tel.mark_h2d_end(stream=stream)

    try:
        with torch.cuda.stream(stream):
            nxt_cpu = first
            nxt = _stage(first, 0)
        idx = 0
        while True:
            cur_stream = torch.cuda.current_stream(dev)
            cur_stream.wait_stream(stream)
            cur_cpu = nxt_cpu
            cur = nxt
            for v in cur.values():
                if isinstance(v, torch.Tensor):
                    v.record_stream(cur_stream)
            try:
                following = next(it)
            except StopIteration:
                yield (cur_cpu, cur) if yield_cpu else cur
                return
            idx += 1
            with torch.cuda.stream(stream):
                nxt_cpu = following
                nxt = _stage(following, idx & 1)
            yield (cur_cpu, cur) if yield_cpu else cur
    finally:
        # Drain in-flight async H2D DMA on early break / JobPaused / OOM before
        # pinned `staging_slabs` are garbage-collected AND close upstream prefetch iterator!
        try:
            for s in (0, 1):
                if slot_in_flight[s]:
                    slot_events[s].synchronize()
                    slot_in_flight[s] = False
            stream.synchronize()
        finally:
            close_fn = getattr(it, "close", None)
            if callable(close_fn):
                close_fn()


def _iter_dev_sessions(
    sessions: Sequence[dict[str, torch.Tensor]],
    dev: torch.device,
    bw_profile: BlackwellProfile,
    *,
    preloaded_dev: Sequence[dict[str, torch.Tensor]] | None = None,
) -> Any:
    """Yield device batches using GPU-resident cache or pinned double-buffered H2D prefetch."""
    if preloaded_dev is not None:
        yield from preloaded_dev
        return
    use_pinned = (
        dev.type == "cuda"
        and str(getattr(bw_profile, "target", "")) in ("sm_120", "sm_90")
        and bool(getattr(bw_profile, "use_pinned_prefetch", True))
    )
    if use_pinned:
        from mars_titan.models.mmarrs.hardware_blackwell import iter_sessions_h2d

        if hasattr(sessions, "iter_pinned_h2d") or isinstance(sessions, list | tuple):
            for b_gpu in iter_sessions_h2d(sessions, dev, use_pinned=True):
                yield _normalize_dev_batch(b_gpu)
        else:
            # Lazy memmap/prefetch sequence: stream via O(2-session) double-buffered pinned H2D
            # without ever calling list(sessions) (~19.5 GB host-RAM spike eliminated!).
            h2d_it = _iter_lazy_pinned_h2d(sessions, dev)
            try:
                for b_gpu in h2d_it:
                    yield _normalize_dev_batch(b_gpu)
            finally:
                h2d_it.close()
    else:
        src_it = iter(sessions)
        try:
            for s_cpu in src_it:
                yield _session_to_dev(s_cpu, dev)
        finally:
            close_fn = getattr(src_it, "close", None)
            if callable(close_fn):
                close_fn()


def _iter_cpu_and_dev_sessions(
    sessions: Sequence[dict[str, torch.Tensor]],
    dev: torch.device,
    bw_profile: BlackwellProfile,
    *,
    preloaded_dev: Sequence[dict[str, torch.Tensor]] | None = None,
) -> Any:
    """Single-read evaluation streamer yielding `(s_cpu, b_dev)` with EXACTLY 1 read per session."""
    if preloaded_dev is not None:
        yield from zip(sessions, preloaded_dev, strict=True)
        return
    use_pinned = (
        dev.type == "cuda"
        and str(getattr(bw_profile, "target", "")) in ("sm_120", "sm_90")
        and bool(getattr(bw_profile, "use_pinned_prefetch", True))
    )
    if use_pinned:
        # Single-read double-buffered pinned H2D traversal for BOTH lazy sequences AND native
        # `ZeroCopySessionView` (never traverses `sessions` twice via `zip(sessions, ...)`!).
        h2d_it = _iter_lazy_pinned_h2d(sessions, dev, yield_cpu=True)
        try:
            for s_cpu, b_gpu in h2d_it:
                yield s_cpu, _normalize_dev_batch(b_gpu)
        finally:
            h2d_it.close()
    else:
        src_it = iter(sessions)
        try:
            for s_cpu in src_it:
                yield s_cpu, _session_to_dev(s_cpu, dev)
        finally:
            close_fn = getattr(src_it, "close", None)
            if callable(close_fn):
                close_fn()


def _preload_sessions_to_dev(
    sessions: Sequence[dict[str, torch.Tensor]],
    dev: torch.device,
) -> list[dict[str, torch.Tensor]]:
    """Preload session tensors onto `dev` once for zero-H2D-stall streaming on 96GB sm_120."""
    return [_session_to_dev(s_cpu, dev) for s_cpu in sessions]


def _unwrap_base_model(model: nn.Module) -> nn.Module:
    inner = model
    while hasattr(inner, "base_model") and isinstance(inner.base_model, nn.Module):
        inner = inner.base_model
    return inner


_PURE_CHECKPOINTABLE_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "Sequential",
        "_ModalityEncoder",
        "_CompactModalityEncoder",
        "ObservedSlotEncoder",
        "_TabMTechnicalSkip",
        "_TabMSkipBranch",
        "SwiGLUFFN",
        "DiffInducedFactorCrossAttention",
        "InducedFactorCrossAttention",
        "MultiHorizonGranularHead",
        "DendriticCompartmentLayer",
        "EvidentialPrecisionMultimodalFusion",
        "MissingnessAwareSetModalityFusion",
        "UnitaryFHRRPhaseBinder",
        "RMTSpilloverHypergraph",
        "_Stage6DepthResidualAdapter",
    }
)


def _enable_selective_submodule_checkpointing(model: nn.Module) -> int:
    """Wrap allowlisted pure stateless submodules with non-reentrant gradient checkpointing.

    Strictly skips stateful/memory modules (e.g. HolographicBrain3L, NeuromodulatedTitansMemory)
    and any module holding buffers or hooks, guaranteeing 0 crashes and <1e-5 numerical parity
    across ALL 5 official families (`F1..F5`), `3MEM_M5/M7/M8`, and Wave-7/8 wrappers.
    """
    wrapped = 0
    _containers = (nn.ModuleList, nn.ModuleDict, nn.ParameterList, nn.ParameterDict)

    def _wrap_one(sub: nn.Module) -> None:
        orig_fwd = sub.forward

        def _ckpt_forward(*args: Any, **kwargs: Any) -> Any:
            if (
                sub.training
                and torch.is_grad_enabled()
                and not kwargs
                and len(args) >= 1
                and all(isinstance(a, torch.Tensor) for a in args)
            ):
                return torch.utils.checkpoint.checkpoint(
                    orig_fwd,
                    *args,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            return orig_fwd(*args, **kwargs)

        sub.forward = _ckpt_forward  # type: ignore[method-assign]

    def _walk(mod: nn.Module) -> None:
        nonlocal wrapped
        for child in mod.children():
            if isinstance(child, _containers):
                _walk(child)
                continue
            cls_name = type(child).__name__
            n_buf = sum(1 for _ in child.buffers(recurse=True))
            n_hooks = len(child._forward_hooks) + len(child._forward_pre_hooks)
            has_kids = any(True for _ in child.children())
            n_par = sum(p.numel() for p in child.parameters(recurse=True))
            if (
                cls_name in _PURE_CHECKPOINTABLE_CLASS_NAMES
                and n_buf == 0
                and n_hooks == 0
                and has_kids
                and n_par >= 256
            ):
                _wrap_one(child)
                wrapped += 1
            else:
                _walk(child)

    _walk(model)
    return wrapped


V15_HEAVY_CHECKPOINTABLE_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "V15Wave3ArchitectureSuite",
        "V15Wave4LossAndTraceSuite",
        "DualSSABridge",
        "UnifiedHorizonHead",
        "DatasetEraAdapter",
        "V15IntraFamilyCoupling",
        "SigmoidLossFreeFactorMoE",
        "WhitenedOrthoAlphaHead",
        "MultiScaleHolonicPhaseTower",
        "MassiveQuantToolArsenal32",
        "CausalSignalNoiseVIB",
        "PrecisionWeightedToolConsensus",
        "_Stage6DepthResidualAdapter",
        "ExpertTiedBlockLoopOrgan",
    }
)

_V15_CKPT_MUTABLE_BUFFER_TOKENS: tuple[str, ...] = (
    "balance_bias",
    "tool_prior_logits",
    "_sparse_schedule_step",
    "fault_bitmask",
    "pebay_",
    "consecutive_rollbacks",
    "total_rollbacks",
    "lr_backoff_scale",
    "_trace",
    "prior_bias",
    "loto_updates",
    "usage_ema",
)


def enable_v15_selective_activation_checkpointing(model: nn.Module) -> int:
    """Wrap heavy V15 organs & stateless leaf blocks with `0`-ULP non-reentrant checkpointing.

    - Supports `V15Wave3ArchitectureSuite`, `V15Wave4LossAndTraceSuite`, `DualSSABridge`,
      `UnifiedHorizonHead`, `DatasetEraAdapter`, `V15IntraFamilyCoupling`, and stateless V12/V13
      blocks (`_PURE_CHECKPOINTABLE_CLASS_NAMES`) with kwargs/dataclass arguments.
    - Preserves `0.000e+00` (`0`-ULP) forward, gradient, multi-step BPTT mutable buffer
      (`fm8_balance_bias`, `fm8_tool_prior_logits`, `_sparse_schedule_step`, `trace_breaker.*`),
      and `V15ZeroSyncTraceHub` counter parity while cutting saved-for-backward RAM by `> 50x`.
    - Instance-bound via `types.MethodType` so `copy.deepcopy(model)` isolates cloned buffers.
    """
    from mars_titan.v15.tier_b.v15_observability_traces import (
        get_active_v15_trace_hub,
        v15_trace_hub_context,
    )

    wrapped = 0
    _containers = (nn.ModuleList, nn.ModuleDict, nn.ParameterList, nn.ParameterDict)

    def _wrap_v15_module(sub: nn.Module) -> None:
        orig_inst_fwd = sub.__dict__.get("forward")
        orig_cls_fwd = type(sub).forward
        orig_unbound = (
            getattr(orig_inst_fwd, "__func__", None) if orig_inst_fwd is not None else None
        )

        def _call_orig(target_self: nn.Module, *c_args: Any, **c_kwargs: Any) -> Any:
            if orig_inst_fwd is None:
                return orig_cls_fwd(target_self, *c_args, **c_kwargs)
            if orig_unbound is not None:
                return orig_unbound(target_self, *c_args, **c_kwargs)
            return orig_inst_fwd(*c_args, **c_kwargs)

        cached_mut_buf_names: tuple[str, ...] = tuple(
            b_name
            for b_name, _buf in sub.named_buffers()
            if any(tok in b_name for tok in _V15_CKPT_MUTABLE_BUFFER_TOKENS)
        )

        def _module_has_static_stochasticity(m_d: nn.Module) -> bool:
            if isinstance(
                m_d,
                (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout),
            ):
                return float(getattr(m_d, "p", 0.0)) > 0.0
            for attr_name in (
                "dropout",
                "drop_rate",
                "drop_path_rate",
                "attn_dropout",
                "noise_std",
            ):
                v_a = getattr(m_d, attr_name, None)
                if isinstance(v_a, (int, float)) and not isinstance(v_a, bool) and float(v_a) > 0.0:
                    return True
            return False

        has_static_rng: bool = any(_module_has_static_stochasticity(m_d) for m_d in sub.modules())
        uses_rng_state: list[bool] = [has_static_rng]
        rng_probed: list[bool] = [has_static_rng]

        def _ckpt_method(_self: nn.Module, *args: Any, **kwargs: Any) -> Any:
            if not (_self.training and torch.is_grad_enabled()):
                return _call_orig(_self, *args, **kwargs)
            if cached_mut_buf_names:
                buf_map = dict(_self.named_buffers())
                mut_bufs: list[torch.Tensor] = [
                    buf_map[bn] for bn in cached_mut_buf_names if bn in buf_map
                ]
            else:
                mut_bufs = []
            pre_buf_snaps: list[torch.Tensor] = [b.detach().clone() for b in mut_bufs]
            call_counter = [0]
            do_probe = not rng_probed[0]
            preserve_rng = True if do_probe else uses_rng_state[0]

            def _body(*b_args: Any, **b_kwargs: Any) -> Any:
                idx = call_counter[0]
                call_counter[0] = idx + 1
                if idx == 0:
                    if do_probe:
                        cpu_rng0 = torch.get_rng_state()
                        cuda_dev_idx: int | None = None
                        cuda_rng0: torch.Tensor | None = None
                        if (
                            torch.cuda.is_available()
                            and not torch.cuda.is_current_stream_capturing()
                        ):
                            for p_chk in _self.parameters():
                                if p_chk.is_cuda:
                                    cuda_dev_idx = int(p_chk.device.index or 0)
                                    cuda_rng0 = torch.cuda.get_rng_state(cuda_dev_idx)
                                    break
                        out_0 = _call_orig(_self, *b_args, **b_kwargs)
                        touched = not torch.equal(cpu_rng0, torch.get_rng_state())
                        if not touched and cuda_rng0 is not None and cuda_dev_idx is not None:
                            touched = not torch.equal(
                                cuda_rng0, torch.cuda.get_rng_state(cuda_dev_idx)
                            )
                        if touched:
                            uses_rng_state[0] = True
                        rng_probed[0] = True
                        return out_0
                    return _call_orig(_self, *b_args, **b_kwargs)
                cur_buf_snaps = [b.detach().clone() for b in mut_bufs]
                recomp_hub = get_active_v15_trace_hub()
                cur_hub_snaps: list[tuple[torch.Tensor, torch.Tensor]] = []
                if recomp_hub is not None:
                    for h_key, h_val in vars(recomp_hub).items():
                        if isinstance(h_val, torch.Tensor) and h_key != "_legal_fm8_lut_bool":
                            cur_hub_snaps.append((h_val, h_val.detach().clone()))
                with torch.no_grad():
                    for b_ref, pre_snap in zip(mut_bufs, pre_buf_snaps, strict=True):
                        b_ref.copy_(pre_snap)
                try:
                    with v15_trace_hub_context(None):
                        return _call_orig(_self, *b_args, **b_kwargs)
                finally:
                    with torch.no_grad():
                        for b_ref, cur_snap in zip(mut_bufs, cur_buf_snaps, strict=True):
                            b_ref.copy_(cur_snap)
                        for h_ref, h_snap in cur_hub_snaps:
                            h_ref.copy_(h_snap)

            return torch.utils.checkpoint.checkpoint(
                _body,
                *args,
                use_reentrant=False,
                preserve_rng_state=preserve_rng,
                **kwargs,
            )

        sub.__dict__["forward"] = types.MethodType(_ckpt_method, sub)
        sub.__dict__["_v15_sel_act_ckpt_wrapped"] = True

    def _visit(mod: nn.Module) -> None:
        nonlocal wrapped
        if isinstance(mod, _containers):
            for child in mod.children():
                _visit(child)
            return
        if bool(getattr(mod, "_v15_sel_act_ckpt_wrapped", False)):
            return
        cls_name = type(mod).__name__
        if cls_name in V15_HEAVY_CHECKPOINTABLE_CLASS_NAMES:
            _wrap_v15_module(mod)
            wrapped += 1
            return
        n_buf = sum(1 for _ in mod.buffers(recurse=True))
        n_hooks = len(mod._forward_hooks) + len(mod._forward_pre_hooks)
        has_kids = any(True for _ in mod.children())
        n_par = sum(p.numel() for p in mod.parameters(recurse=True))
        if (
            cls_name in _PURE_CHECKPOINTABLE_CLASS_NAMES
            and n_buf == 0
            and n_hooks == 0
            and has_kids
            and n_par >= 256
        ):
            _wrap_v15_module(mod)
            wrapped += 1
            return
        for child in mod.children():
            _visit(child)

    _visit(model)
    return wrapped


def _forward_model(model: nn.Module, batch: dict[str, torch.Tensor], state: Any) -> dict[str, Any]:
    inner = _unwrap_base_model(model)
    if isinstance(inner, (MMARRSTitan, MarsTitanThreeMemoryV3, MarsTitanF5ApexAgentic)):
        return model(batch, state=state, enable_early_exit=False)
    return model(batch, state=state)


def _step_model_matured(
    model: nn.Module,
    out: Mapping[str, Any],
    *,
    batch: dict[str, torch.Tensor],
    y_ret: torch.Tensor,
    keep_grad: bool,
) -> Any:
    st = out.get("state")
    if not hasattr(model, "step_matured"):
        return st
    if not keep_grad and hasattr(model, "detach_state") and st is not None:
        st = model.detach_state(st)
    a_det = out["alpha"].detach()
    p_det = a_det[:, 0] if a_det.ndim == 2 else a_det
    p_det = torch.nan_to_num(p_det, nan=0.0, posinf=0.0, neginf=0.0)
    inner = _unwrap_base_model(model)
    if isinstance(inner, (MMARRSTitan, MarsTitanThreeMemoryV3, MarsTitanF5ApexAgentic)):
        return model.step_matured(
            st,
            matured_batch=batch,
            matured_targets=y_ret,
            matured_preds=p_det,
            keep_grad=keep_grad,
        )
    return model.step_matured(
        st,
        matured_targets=y_ret,
        matured_preds=p_det,
        asset_ids=batch["asset_ids"],
    )


def _compute_liqw3(batch: Mapping[str, torch.Tensor]) -> torch.Tensor | None:
    ctx = batch.get("high_snr_context", batch.get("context"))
    if isinstance(ctx, torch.Tensor) and ctx.ndim == 2 and ctx.shape[-1] > 7:
        liq01 = ((ctx[:, 7].detach().float() + 1.0) * 0.5).clamp(0.0, 1.0)
        liq01 = torch.where(torch.isfinite(liq01), liq01, torch.full_like(liq01, 0.5))
        w = 0.25 + 2.75 * liq01
        return w / w.mean().clamp_min(1e-6)
    return None


def _fit_causal_platt_1d_fp64(
    cal_pred: np.ndarray,
    cal_y: np.ndarray,
    *,
    ridge_b: float = 1.0,
) -> tuple[float, float, float, float]:
    """Fit 1-D causal Platt calibration `P(Y > 0 | pred) = sigmoid(a + b * z)` on past data.

    Eliminates EXP-BUG-04:
      1. Zero future-session lookahead (standardization `(mu_c, sd_c)` and logistic map `(a, b)` are
         fitted strictly on historical calibration/prefix rows).
      2. Zero artificial `ECE ~ 0.19` miscalibration floor when `pred` has low/zero directional IC
         (`b -> 0`, `a -> logit(P(Y > 0))` under L2-regularized damped Newton updates in FP64).
    """
    cp_raw = np.asarray(cal_pred, dtype=np.float64).reshape(-1)
    cy_raw = np.asarray(cal_y, dtype=np.float64).reshape(-1)
    n_m = min(cp_raw.size, cy_raw.size)
    if n_m < 8:
        return 0.0, 1.0, 0.0, 0.0
    cp_sub = cp_raw[:n_m]
    cy_sub = cy_raw[:n_m]
    fin = np.isfinite(cp_sub) & np.isfinite(cy_sub)
    if int(np.sum(fin)) < 8:
        return 0.0, 1.0, 0.0, 0.0
    cp = cp_sub[fin]
    yu = (cy_sub[fin] > 0.0).astype(np.float64)
    mu_c = float(np.mean(cp))
    sd_raw = float(np.std(cp))
    pi = float(np.clip(np.mean(yu), 1e-4, 1.0 - 1e-4))
    a_val = math.log(pi / (1.0 - pi))
    if sd_raw <= 1e-10:
        return mu_c, 1.0, a_val, 0.0
    z = np.clip((cp - mu_c) / sd_raw, -8.0, 8.0)
    b_val = 0.0
    n_f = float(z.size)
    lam = max(float(ridge_b), 1e-6) / n_f
    for _ in range(12):
        logits = np.clip(a_val + b_val * z, -20.0, 20.0)
        pr = 1.0 / (1.0 + np.exp(-logits))
        diff = pr - yu
        g_a = float(np.mean(diff))
        g_b = float(np.mean(diff * z)) + lam * b_val
        w = np.maximum(pr * (1.0 - pr), 1e-6)
        h_aa = float(np.mean(w)) + 1e-8
        h_ab = float(np.mean(w * z))
        h_bb = float(np.mean(w * z * z)) + lam + 1e-8
        det = h_aa * h_bb - h_ab * h_ab
        if det <= 1e-14:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a_val = float(np.clip(a_val - da, -8.0, 8.0))
        b_val = float(np.clip(b_val - db, -8.0, 8.0))
        if abs(da) + abs(db) < 1e-8:
            break
    return mu_c, sd_raw, a_val, b_val


def _compute_phd_observability(
    *,
    y_all: np.ndarray,
    pred_all: np.ndarray,
    q_all: np.ndarray | None,
    bounds_l: Sequence[tuple[int, int]],
    ics: Sequence[float],
    rep_six_dim: Mapping[str, Any] | None = None,
    periods_per_year: float = 252.0,
    cal_pred_all: np.ndarray | None = None,
    cal_y_all: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute PhD Maximum-Observability error, calibration, precision & Q1..Q5 metrics (#482)."""
    from mars_titan.evaluation.granular_evaluator import compute_quantile_quadrature_weights

    y = np.asarray(y_all, dtype=np.float64)
    p = np.asarray(pred_all, dtype=np.float64)
    fin = np.isfinite(y) & np.isfinite(p)
    if not np.any(fin):
        return {}
    yf, pf = y[fin], p[fin]
    err = pf - yf
    abs_err = np.abs(err)
    rmse_bps = float(np.sqrt(np.mean(err**2)) * 1e4)
    mae_bps = float(np.mean(abs_err) * 1e4)
    medae_bps = float(np.median(abs_err) * 1e4)
    huber_d = 0.02
    huber = np.where(abs_err <= huber_d, 0.5 * err**2, huber_d * (abs_err - 0.5 * huber_d))
    huber_bps = float(np.mean(huber) * 1e4)

    # Mincer-Zarnowitz regression y = alpha + beta * pred
    var_p = float(np.var(pf))
    var_y = float(np.var(yf))
    if var_p > 1e-14 and var_y > 1e-14:
        cov_py = float(np.mean((pf - np.mean(pf)) * (yf - np.mean(yf))))
        mz_beta = cov_py / var_p
        mz_alpha = float(np.mean(yf) - mz_beta * np.mean(pf))
        pearson_ic = cov_py / math.sqrt(var_p * var_y)
        mz_r2 = float(pearson_ic**2)
    else:
        mz_alpha, mz_beta, pearson_ic, mz_r2 = 0.0, 0.0, 0.0, 0.0

    # EXP-BUG-04: Strictly causal directional probability calibration (0.000e+00 future lookahead!):
    # fit standardization & 1-D Platt map strictly on historical calibration split when provided,
    # otherwise strictly on matured prior sessions [:lo] before each session [lo:hi].
    if cal_pred_all is not None and cal_y_all is not None:
        mu_c, sd_c, a_pl, b_pl = _fit_causal_platt_1d_fp64(cal_pred_all, cal_y_all)
        z_p = np.clip((pf - mu_c) / max(sd_c, 1e-6), -8.0, 8.0)
        prob_up = 1.0 / (1.0 + np.exp(-np.clip(a_pl + b_pl * z_p, -20.0, 20.0)))
    else:
        prob_full = np.full(len(p), 0.5, dtype=np.float64)
        covered = np.zeros(len(p), dtype=bool)
        for lo_raw, hi_raw in bounds_l:
            lo_i = max(0, min(int(lo_raw), len(p)))
            hi_i = max(lo_i, min(int(hi_raw), len(p)))
            if hi_i <= lo_i:
                continue
            covered[lo_i:hi_i] = True
            if lo_i >= 8:
                mu_c, sd_c, a_pl, b_pl = _fit_causal_platt_1d_fp64(p[:lo_i], y[:lo_i])
                p_seg = np.where(np.isfinite(p[lo_i:hi_i]), p[lo_i:hi_i], mu_c)
                z_seg = np.clip((p_seg - mu_c) / max(sd_c, 1e-6), -8.0, 8.0)
                prob_full[lo_i:hi_i] = 1.0 / (
                    1.0 + np.exp(-np.clip(a_pl + b_pl * z_seg, -20.0, 20.0))
                )
        if not bool(np.all(covered)):
            # Fallback for any uncovered rows using strictly preceding row prefix
            for r_i in range(len(p)):
                if not covered[r_i] and r_i >= 8:
                    mu_c, sd_c, a_pl, b_pl = _fit_causal_platt_1d_fp64(p[:r_i], y[:r_i])
                    pr_v = p[r_i] if math.isfinite(float(p[r_i])) else mu_c
                    z_one = float(np.clip((pr_v - mu_c) / max(sd_c, 1e-6), -8.0, 8.0))
                    prob_full[r_i] = 1.0 / (
                        1.0 + math.exp(-max(-20.0, min(20.0, a_pl + b_pl * z_one)))
                    )
        prob_up = prob_full[fin]
    y_up = (yf > 0.0).astype(np.float64)
    brier_dir = float(np.mean((prob_up - y_up) ** 2))
    nll_dir = float(
        -np.mean(
            y_up * np.log(np.clip(prob_up, 1e-6, 1.0))
            + (1.0 - y_up) * np.log(np.clip(1.0 - prob_up, 1e-6, 1.0))
        )
    )
    bins = np.linspace(0.0, 1.0, 11)
    ece_acc, mce_val = 0.0, 0.0
    n_tot = float(len(prob_up))
    for b_i in range(10):
        in_b = (prob_up >= bins[b_i]) & (
            prob_up <= bins[b_i + 1] if b_i == 9 else prob_up < bins[b_i + 1]
        )
        cnt = int(np.sum(in_b))
        if cnt > 0:
            gap = abs(float(np.mean(prob_up[in_b])) - float(np.mean(y_up[in_b])))
            ece_acc += (float(cnt) / n_tot) * gap
            mce_val = max(mce_val, gap)

    # Quantile pinball (EXP-BUG-03 quadrature & W4-BUG-10b raw finiteness), coverage & sharpness
    pinball_mean = float("nan")
    cov_80, cov_90, sharp_80, sharp_90 = (
        float("nan"),
        float("nan"),
        float("nan"),
        float("nan"),
    )
    if q_all is not None and q_all.ndim == 2 and q_all.shape[0] == len(y) and q_all.shape[1] == 9:
        qf_raw = np.asarray(q_all[fin], dtype=np.float64)
        q_row_ok = np.isfinite(qf_raw).all(axis=-1)
        if bool(np.any(q_row_ok)):
            qf = qf_raw[q_row_ok]
            yf_q = yf[q_row_ok]
            taus = np.array(
                [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99], dtype=np.float64
            )
            w_q = compute_quantile_quadrature_weights(taus)
            diff_q = yf_q[:, None] - qf
            pb = np.maximum(taus[None, :] * diff_q, (taus[None, :] - 1.0) * diff_q)
            pinball_mean = float(np.mean(pb @ w_q))
            cov_80 = float(np.mean((yf_q >= qf[:, 2]) & (yf_q <= qf[:, 6])))
            cov_90 = float(np.mean((yf_q >= qf[:, 1]) & (yf_q <= qf[:, 7])))
            sharp_80 = float(np.mean(np.maximum(qf[:, 6] - qf[:, 2], 0.0)) * 1e4)
            sharp_90 = float(np.mean(np.maximum(qf[:, 7] - qf[:, 1], 0.0)) * 1e4)

    # Session-averaged Q1..Q5 quintile returns, D10-D1, directional hit-rate, Top/Bot Q precision
    q_buckets: list[list[float]] = [[] for _ in range(5)]
    d10_d1_list: list[float] = []
    hit_list: list[float] = []
    top_q_prec_l: list[float] = []
    bot_q_prec_l: list[float] = []
    ls_sess_rets: list[float] = []
    for lo, hi in bounds_l:
        ps = p[int(lo) : int(hi)]
        ys = y[int(lo) : int(hi)]
        ok = np.isfinite(ps) & np.isfinite(ys)
        if int(np.sum(ok)) < 5:
            continue
        ps, ys = ps[ok], ys[ok]
        pc = ps - float(np.mean(ps))
        pl1 = float(np.sum(np.abs(pc)))
        if pl1 > 1e-12:
            ls_sess_rets.append(float(np.sum((pc / pl1) * ys)))
        order = np.argsort(ps)
        y_ord = ys[order]
        m_n = len(y_ord)
        hit_list.append(float(np.mean((ps > np.median(ps)) == (ys > np.median(ys)))))
        splits_q = np.array_split(y_ord, 5)
        for qi in range(5):
            if len(splits_q[qi]) > 0:
                q_buckets[qi].append(float(np.mean(splits_q[qi])))
        if m_n >= 10:
            splits_d = np.array_split(y_ord, 10)
            d10_d1_list.append(float(np.mean(splits_d[-1]) - np.mean(splits_d[0])))
        k_q = max(1, m_n // 5)
        y_med = float(np.median(ys))
        top_q_prec_l.append(float(np.mean(y_ord[-k_q:] > y_med)))
        bot_q_prec_l.append(float(np.mean(y_ord[:k_q] < y_med)))

    q_means = [float(np.mean(b)) * 1e4 if b else 0.0 for b in q_buckets]
    q5_q1_bps = float(q_means[4] - q_means[0])
    q_mono_pairs = sum(1 for i in range(4) if q_means[i + 1] > q_means[i]) / 4.0
    top_p = float(np.mean(top_q_prec_l)) if top_q_prec_l else 0.0
    bot_p = float(np.mean(bot_q_prec_l)) if bot_q_prec_l else 0.0
    top_q_f1 = (2.0 * top_p * bot_p / max(top_p + bot_p, 1e-8)) if (top_p + bot_p) > 0 else 0.0

    obs: dict[str, Any] = dict(
        rmse_bps=round(rmse_bps, 2),
        mae_bps=round(mae_bps, 2),
        medae_bps=round(medae_bps, 2),
        huber_bps=round(huber_bps, 2),
        pinball_mean=round(pinball_mean, 6) if math.isfinite(pinball_mean) else None,
        brier_dir=round(brier_dir, 5),
        nll_dir=round(nll_dir, 5),
        ece_dir=round(ece_acc, 5),
        mce_dir=round(mce_val, 5),
        mz_alpha=round(mz_alpha, 6),
        mz_beta=round(mz_beta, 4),
        mz_r2=round(mz_r2, 5),
        cov_80=round(cov_80, 4) if math.isfinite(cov_80) else None,
        cov_90=round(cov_90, 4) if math.isfinite(cov_90) else None,
        sharpness_80_bps=round(sharp_80, 2) if math.isfinite(sharp_80) else None,
        sharpness_90_bps=round(sharp_90, 2) if math.isfinite(sharp_90) else None,
        pearson_ic=round(pearson_ic, 5),
        dir_hit_rate=round(float(np.mean(hit_list)) if hit_list else 0.0, 4),
        top_q_precision=round(top_p, 4),
        bot_q_precision=round(bot_p, 4),
        top_bot_q_f1=round(top_q_f1, 4),
        q1_to_q5_bps=[round(x, 2) for x in q_means],
        q5_minus_q1_bps=round(q5_q1_bps, 2),
        d10_minus_d1_bps=round(float(np.mean(d10_d1_list)) * 1e4 if d10_d1_list else 0.0, 2),
        q1_q5_monotonicity=round(q_mono_pairs, 3),
        worst_session_ic=round(float(min(ics)) if ics else 0.0, 5),
        pos_ic_session_frac=round(
            float(np.mean([1.0 if x > 0.0 else 0.0 for x in ics])) if ics else 0.0, 4
        ),
    )
    # Realized tail & downside risk metrics from session L/S returns (signed left-tail return:
    # negative = tail loss, unified across granular_evaluator / sota_certification / master_38).
    if len(ls_sess_rets) >= 2:
        r_ls = np.asarray(ls_sess_rets, dtype=np.float64)
        losses = np.sort(-r_ls)
        k95 = max(1, int(math.ceil(0.05 * len(losses))))
        k99 = max(1, int(math.ceil(0.01 * len(losses))))
        var_95_ls = float(-losses[-k95])
        cvar_95_ls = float(-np.mean(losses[-k95:]))
        var_99_ls = float(-losses[-k99])
        cvar_99_ls = float(-np.mean(losses[-k99:]))
        down_rms = math.sqrt(float(np.mean(np.minimum(r_ls, 0.0) ** 2)))
        ann_sqrt = math.sqrt(max(float(periods_per_year), 1.0))
        sortino_ls = float(np.mean(r_ls) / down_rms * ann_sqrt) if down_rms > 1e-12 else 0.0
        pos_s = float(np.sum(np.maximum(r_ls, 0.0)))
        neg_s = float(np.sum(np.maximum(-r_ls, 0.0)))
        omega_ls = min(pos_s / max(neg_s, 1e-12), 100.0) if neg_s > 1e-12 else 10.0
        eq_ls = np.concatenate(
            ([1.0], np.exp(np.clip(np.cumsum(np.log(np.maximum(1.0 + r_ls, 1e-4))), -50.0, 50.0)))
        )
        dd_ls = (np.maximum.accumulate(eq_ls) - eq_ls) / np.maximum(
            np.maximum.accumulate(eq_ls), 1e-6
        )
        ulcer_ls = float(math.sqrt(float(np.mean(dd_ls**2))))
        obs["var_95_ls"] = round(var_95_ls, 5)
        obs["cvar_95_ls"] = round(cvar_95_ls, 5)
        obs["var_99_ls"] = round(var_99_ls, 5)
        obs["cvar_99_ls"] = round(cvar_99_ls, 5)
        obs["sortino_exact_t_ls"] = round(sortino_ls, 3)
        obs["omega_ratio_ls"] = round(omega_ls, 4)
        obs["ulcer_index_ls"] = round(ulcer_ls, 5)
    else:
        cvar_95_ls = float("nan")

    if rep_six_dim is not None:
        d6 = rep_six_dim.get("dim6_economics", {})
        obs["sortino_1x"] = round(float(d6.get("sortino_1x", 0.0)), 3)
        raw_calmar = d6.get("calmar_1x")
        obs["calmar_1x"] = (
            round(float(raw_calmar), 3)
            if (raw_calmar is not None and math.isfinite(float(raw_calmar)))
            else None
        )
        raw_cvar = d6.get("cvar_95_1x", d6.get("cvar_95"))
        if raw_cvar is not None and math.isfinite(float(raw_cvar)):
            obs["cvar_95_1x"] = round(float(raw_cvar), 5)
        elif math.isfinite(cvar_95_ls):
            obs["cvar_95_1x"] = round(cvar_95_ls, 5)
        else:
            obs["cvar_95_1x"] = None
    return obs


def _eval_split_and_collect_arrays(
    model: nn.Module,
    sessions: Sequence[dict[str, torch.Tensor]],
    dev: torch.device,
    bw_profile: BlackwellProfile,
    *,
    market: str,
    n_trials: int,
    featurizer: MissingnessResilientFeaturizer | None,
    full_six_dim: bool,
    collect_arrays: bool,
    preloaded_dev: Sequence[dict[str, torch.Tensor]] | None = None,
    wave7_dz_mod: nn.Module | None = None,
    cal_pred_for_phd: np.ndarray | None = None,
    cal_y_for_phd: np.ndarray | None = None,
) -> dict[str, Any]:
    from mars_titan.evaluation.granular_evaluator import (
        compute_quantile_quadrature_weights,
        evaluate_granular_six_dimensions,
    )
    from mars_titan.models.mmarrs.full_history_train import (
        _safe_session_rank_ic,
        reset_episodic_buffers,
    )

    model.eval()
    reset_episodic_buffers(model)
    if hasattr(model, "reset_memory"):
        model.reset_memory()
    state = None

    preds_l: list[np.ndarray] = []
    rl_weights_l: list[np.ndarray] = []
    has_rl_weights = False
    prev_rl_w_by_aid: dict[int, float] = {}
    y_l: list[np.ndarray] = []
    tv_l: list[np.ndarray] = []
    inv_l: list[np.ndarray] = []
    is_crypto_l: list[np.ndarray] = []
    q_l: list[np.ndarray] = []
    vol_l: list[np.ndarray] = []
    adv_l: list[np.ndarray] = []
    exp_l: list[np.ndarray] = []
    aid_l: list[np.ndarray] = []
    day_l: list[np.ndarray] = []
    conf_l: list[np.ndarray] = []
    ep_std_l: list[np.ndarray] = []
    al_std_l: list[np.ndarray] = []
    p_noise_l: list[np.ndarray] = []
    z_noise_l: list[np.ndarray] = []
    gate_w_l: list[np.ndarray] = []
    gross_l: list[float] = []
    il_depth_t: list[torch.Tensor] = []
    il_lcka_t: list[torch.Tensor] = []
    con_hrisk_t: list[torch.Tensor] = []
    con_ign_t: list[torch.Tensor] = []
    gauge_inv_t: list[torch.Tensor] = []
    gauge_cond_t: list[torch.Tensor] = []
    bounds_l: list[tuple[int, int]] = []
    offset = 0
    nan_count_t = torch.zeros((), device=dev, dtype=torch.int64)
    q_nonfinite_rows_t = torch.zeros((), device=dev, dtype=torch.int64)
    q_crps_row_sum = 0.0
    q_crps_row_cnt = 0
    taus_9 = np.array([0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99], dtype=np.float64)
    w_q_9 = compute_quantile_quadrature_weights(taus_9)
    z9_fallback = np.array(
        [-2.33, -1.64, -1.28, -0.67, 0.0, 0.67, 1.28, 1.64, 2.33],
        dtype=np.float32,
    )

    with torch.no_grad(), blackwell_precision_context(bw_profile, device=dev):
        for s_cpu, b in _iter_cpu_and_dev_sessions(
            sessions, dev, bw_profile, preloaded_dev=preloaded_dev
        ):
            if featurizer is not None:
                b = featurize_batch_preserving_slot_masks(featurizer, b)
            y_ret = b["target_returns"]
            # D02 strict causal/scoring split: NEVER peek at `y_ret` or retrospective `horizon_mask`
            # when building `b_fwd["horizon_mask"]` — inference sees ONLY decision-time inputs.
            decision_hm = _build_causal_decision_horizon_mask(
                b, n_horizons=6, device=y_ret.device, dtype=torch.float32
            )
            # P0-1: NEVER leak t+1 target_returns, target_valid_mask, or retrospective horizon_mask!
            b_fwd = {
                k: v
                for k, v in b.items()
                if k not in ("target_valid_mask", "target_returns", "horizon_mask")
            }
            b_fwd["horizon_mask"] = decision_hm
            out = _forward_model(model, b_fwd, state)
            _tb_ev = getattr(model, "v15_tierb_organ", None)
            if _tb_ev is not None:
                _fh_ev = out.get("final_hidden")
                _al_ev = out.get("alpha")
                if (
                    isinstance(_fh_ev, torch.Tensor)
                    and _fh_ev.ndim == 2
                    and isinstance(_al_ev, torch.Tensor)
                    and _al_ev.ndim == 2
                ):
                    _raw_ev = b_fwd.get("x_num")
                    _fm8_ev = _resolve_session_fm8_tensor(b_fwd, int(_fh_ev.shape[0]))
                    _vm_ev = _resolve_causal_asset_valid_mask(b_fwd, _fh_ev, _fm8_ev)
                    _fh_enr_ev, _ = _tb_ev.enrich_hidden(
                        _fh_ev.float(),
                        raw_features=_raw_ev if isinstance(_raw_ev, torch.Tensor) else None,
                        fm8_partition_id=_fm8_ev,
                        valid_mask=_vm_ev,
                    )
                    out["final_hidden"] = _fh_enr_ev
                    _cg_ev = getattr(model, "_v15_eval_graph_runner", None)
                    if _cg_ev is not None and _al_ev.is_cuda:
                        out["alpha"] = _cg_ev.run(
                            ("tierb_refine", tuple(_al_ev.shape), tuple(_fh_ev.shape)),
                            [_al_ev.float(), _fh_ev.float(), _fh_enr_ev],
                            _tb_ev.refine_alpha,
                        )
                    else:
                        out["alpha"] = _tb_ev.refine_alpha(
                            _al_ev.float(), _fh_ev.float(), _fh_enr_ev
                        )
            _et_ev = getattr(model, "v15_etblom_organ", None)
            if _et_ev is not None:
                _fh_et = out.get("final_hidden")
                _al_et = out.get("alpha")
                if (
                    isinstance(_fh_et, torch.Tensor)
                    and _fh_et.ndim == 2
                    and isinstance(_al_et, torch.Tensor)
                    and _al_et.ndim == 2
                ):
                    _fm8_et = _resolve_session_fm8_tensor(b_fwd, int(_fh_et.shape[0]))
                    _vm_et = _resolve_causal_asset_valid_mask(b_fwd, _fh_et, _fm8_et)
                    _fh_et_out, _ = _et_ev(
                        _fh_et.float(), fm8_partition_id=_fm8_et, valid_mask=_vm_et
                    )
                    out["final_hidden"] = _fh_et_out
                    out["alpha"] = _et_ev.refine_alpha(_al_et.float(), _fh_et.float(), _fh_et_out)
            alpha = out["alpha"].detach().float()
            _ov_ev = getattr(model, "v15_posttrain_overlay", None)
            _w_exec_np: np.ndarray | None = None
            if _ov_ev is not None and alpha.ndim >= 1 and int(alpha.shape[0]) >= 2:
                _a0_ov = alpha[:, 0] if alpha.ndim == 2 else alpha.reshape(-1)
                _v_raw_ov = out.get("vol_pred")
                _v0_ov = (
                    (_v_raw_ov[:, 0] if _v_raw_ov.ndim == 2 else _v_raw_ov.reshape(-1))
                    .detach()
                    .float()
                    .abs()
                    .clamp_min(1e-3)
                    if isinstance(_v_raw_ov, torch.Tensor)
                    and int(_v_raw_ov.shape[0]) == int(_a0_ov.shape[0])
                    else torch.full_like(_a0_ov, 0.02)
                )
                _sc_ov = torch.nan_to_num(_a0_ov / _v0_ov, nan=0.0, posinf=0.0, neginf=0.0)
                _sc_c = _sc_ov - _sc_ov.mean()
                _wb_ov = (_sc_c / _sc_c.abs().sum().clamp_min(1e-8)).clamp(-0.20, 0.20)
                _wb_ov = _wb_ov - _wb_ov.mean()
                _wb_ov = _wb_ov / _wb_ov.abs().sum().clamp_min(1e-8)
                _az_ov = (_a0_ov - _a0_ov.mean()) / _a0_ov.std().clamp_min(1e-6)
                _vz_ov = (_v0_ov - _v0_ov.mean()) / _v0_ov.std().clamp_min(1e-6)
                # Track stateful closed-loop w_prev by asset_id (NEVER overwrite alpha[:,0]!)
                _aid_ov_cpu = s_cpu.get("asset_ids")
                if isinstance(_aid_ov_cpu, torch.Tensor) and int(_aid_ov_cpu.numel()) == int(
                    _wb_ov.shape[0]
                ):
                    _aid_keys_ov = [int(x) for x in _aid_ov_cpu.detach().cpu().reshape(-1).tolist()]
                    _wp_ov = torch.tensor(
                        [prev_rl_w_by_aid.get(k, 0.0) for k in _aid_keys_ov],
                        device=_wb_ov.device,
                        dtype=_wb_ov.dtype,
                    )
                else:
                    _aid_keys_ov = None
                    _wp_ov = torch.zeros_like(_wb_ov)
                _w_exec_ov, _ = _ov_ev(_wb_ov, _az_ov, _vz_ov, _wp_ov, noise=None)
                _w_exec_np = (
                    torch.nan_to_num(_w_exec_ov.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                if _aid_keys_ov is not None:
                    prev_rl_w_by_aid = {
                        k: float(wv)
                        for k, wv in zip(_aid_keys_ov, _w_exec_np.tolist(), strict=True)
                    }
                has_rl_weights = True
                out["rl_weights"] = _w_exec_ov.detach().float()
            p0 = alpha[:, 0] if alpha.ndim == 2 else alpha
            nan_count_t = nan_count_t + (~torch.isfinite(p0)).sum()
            p_clean = torch.nan_to_num(p0, nan=0.0, posinf=0.0, neginf=0.0)
            p_np = p_clean.cpu().numpy().astype(np.float32)
            y_np = s_cpu["target_returns"][:, 0].numpy().astype(np.float32)
            n_i = len(p_np)
            tv_np = np.isfinite(y_np)
            hm_cpu = s_cpu.get("horizon_mask")
            if (
                isinstance(hm_cpu, torch.Tensor)
                and hm_cpu.ndim >= 2
                and int(hm_cpu.shape[0]) == n_i
            ):
                tv_np &= hm_cpu[:, 0].detach().cpu().numpy() > 0.5
            tv_cpu = s_cpu.get("target_valid_mask")
            if isinstance(tv_cpu, torch.Tensor) and int(tv_cpu.numel()) == n_i:
                tv_np &= tv_cpu.detach().cpu().numpy().astype(bool).reshape(-1)
            inv_cpu = s_cpu.get("is_investable_liq")
            inv_np = (
                inv_cpu.detach().cpu().numpy().astype(bool).reshape(-1)
                if isinstance(inv_cpu, torch.Tensor) and int(inv_cpu.numel()) == n_i
                else np.ones(n_i, dtype=bool)
            )
            ic_cpu = s_cpu.get("is_crypto")
            ic_np = (
                ic_cpu.detach().cpu().numpy().astype(bool).reshape(-1)
                if isinstance(ic_cpu, torch.Tensor) and int(ic_cpu.numel()) == n_i
                else (
                    np.asarray(ic_cpu, dtype=bool).reshape(-1)
                    if ic_cpu is not None and int(np.asarray(ic_cpu).size) == n_i
                    else np.zeros(n_i, dtype=bool)
                )
            )
            y_np_clean = np.where(tv_np, y_np, np.float32(0.0)).astype(np.float32)
            preds_l.append(p_np)
            rl_weights_l.append(
                _w_exec_np if _w_exec_np is not None else np.zeros(n_i, dtype=np.float32)
            )
            y_l.append(y_np_clean)
            tv_l.append(tv_np)
            inv_l.append(inv_np)
            is_crypto_l.append(ic_np)
            bounds_l.append((offset, offset + n_i))
            offset += n_i

            p_c = p_np.astype(np.float64) - float(np.mean(p_np)) if n_i > 0 else np.zeros(0)
            p_l1 = float(np.sum(np.abs(p_c)))
            gross_l.append(1.0 if p_l1 > 1e-12 else 0.0)
            il_d = out.get("interloop_mean_depth")
            if isinstance(il_d, torch.Tensor):
                il_depth_t.append(il_d.detach().float().reshape(()))
            il_c = out.get("interloop_lcka")
            if isinstance(il_c, torch.Tensor):
                il_lcka_t.append(il_c.detach().float().reshape(()))
            c_hr = out.get("consciousness_hallucination_risk")
            if isinstance(c_hr, torch.Tensor) and c_hr.numel() > 0:
                con_hrisk_t.append(c_hr.detach().float().mean().reshape(()))
            c_ig = out.get("consciousness_ignition")
            if isinstance(c_ig, torch.Tensor) and c_ig.numel() > 0:
                con_ign_t.append(c_ig.detach().float().mean().reshape(()))
            g_inv = out.get("gauge_invariant_frac")
            if isinstance(g_inv, torch.Tensor) and g_inv.numel() > 0:
                gauge_inv_t.append(g_inv.detach().float().mean().reshape(()))
            g_cnd = out.get("gauge_metric_cond")
            if isinstance(g_cnd, torch.Tensor) and g_cnd.numel() > 0:
                gauge_cond_t.append(g_cnd.detach().float().mean().reshape(()))

            q_t_raw = out.get("quantiles")
            q_np_cached: np.ndarray | None = None
            if isinstance(q_t_raw, torch.Tensor):
                # W4-BUG-10b: inspect raw quantiles BEFORE any nan_to_num so +inf/-inf/NaN
                # never turn into +3.4028e38 or 0.0 and corrupt validation/eval CRPS!
                qf_raw = q_t_raw.detach().float()
                q_h0_raw = qf_raw[:, 0, :] if qf_raw.ndim == 3 else qf_raw
                if (
                    q_h0_raw.ndim == 2
                    and int(q_h0_raw.shape[0]) == n_i
                    and int(q_h0_raw.shape[-1]) == 9
                ):
                    tv_dev_q = torch.as_tensor(tv_np, device=q_h0_raw.device, dtype=torch.bool)
                    q_nf_mask = (~torch.isfinite(q_h0_raw)) & tv_dev_q.unsqueeze(-1)
                    nan_count_t = nan_count_t + q_nf_mask.sum()
                    q_nonfinite_rows_t = q_nonfinite_rows_t + q_nf_mask.any(dim=-1).sum()
                    q_np_raw32 = q_h0_raw.cpu().numpy().astype(np.float32)
                    q_np_v = q_np_raw32.astype(np.float64)
                    fin_q = tv_np & np.isfinite(y_np) & np.isfinite(q_np_v).all(axis=-1)
                    if np.any(fin_q):
                        diff_q = y_np[fin_q].astype(np.float64)[:, None] - q_np_v[fin_q]
                        pb_v = np.maximum(
                            taus_9[None, :] * diff_q, (taus_9[None, :] - 1.0) * diff_q
                        )
                        # EXP-BUG-03: exact non-uniform trapezoidal quadrature + row-weighted sum
                        row_crps_v = 2.0 * (pb_v @ w_q_9)
                        q_crps_row_sum += float(np.sum(row_crps_v))
                        q_crps_row_cnt += int(row_crps_v.size)
                    # Keep active target_valid rows raw (fail-closed on non-finite .npz export)
                    # while zero-cleaning inactive PAD/unmatured rows.
                    q_np_cached = np.where(
                        tv_np[:, None],
                        q_np_raw32,
                        np.nan_to_num(q_np_raw32, nan=0.0, posinf=0.0, neginf=0.0),
                    ).astype(np.float32)

            if full_six_dim or collect_arrays:
                vol_np = s_cpu["realized_vol"].numpy().astype(np.float32)
                adv_np = s_cpu["adv_usd"].numpy().astype(np.float32)
                exp_np = s_cpu["exposures"].numpy().astype(np.float32)
                aid_np = s_cpu["asset_ids"].numpy().astype(np.int64)
                raw_day_exp = (
                    s_cpu["day_int"]
                    if s_cpu.get("day_int") is not None
                    else s_cpu.get("session_day")
                )
                d_val = _extract_verified_session_day(
                    raw_day_exp,
                    split_name="eval_collect",
                    key_name="day_int",
                )
                vol_l.append(vol_np)
                adv_l.append(adv_np)
                exp_l.append(exp_np)
                aid_l.append(aid_np)
                day_l.append(np.full(n_i, d_val, dtype=np.int64))

                if q_np_cached is not None:
                    q_l.append(q_np_cached)
                else:
                    q_l.append(p_np[:, None] + vol_np[:, None] * z9_fallback[None, :])

                c_t = out.get("mm_confidence")
                if isinstance(c_t, torch.Tensor) and c_t.numel() == n_i:
                    c_np = torch.nan_to_num(c_t.detach().float().reshape(-1), nan=0.5).cpu().numpy()
                else:
                    c_np = np.ones(n_i, dtype=np.float32)
                conf_l.append(c_np.astype(np.float32))

                # Wave-7/#588 enriched uncertainty & noise observability tensors
                ep_t = out.get("epistemic_error")
                if isinstance(ep_t, torch.Tensor) and int(ep_t.shape[0]) == n_i:
                    ep_1d = ep_t[:, 0] if ep_t.ndim >= 2 else ep_t.reshape(-1)
                    ep_np = (
                        torch.nan_to_num(ep_1d.detach().float(), nan=0.02)
                        .clamp(1e-5, 2.0)
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                else:
                    ep_lv = out.get("epistemic_logvar")
                    if isinstance(ep_lv, torch.Tensor) and int(ep_lv.shape[0]) == n_i:
                        lv_1d = ep_lv[:, 0] if ep_lv.ndim >= 2 else ep_lv.reshape(-1)
                        ep_np = (
                            torch.exp(0.5 * torch.nan_to_num(lv_1d.detach().float()).clamp(-8, 4))
                            .cpu()
                            .numpy()
                            .astype(np.float32)
                        )
                    else:
                        ep_np = np.clip(vol_np, 1e-4, 0.5).astype(np.float32)
                ep_std_l.append(ep_np)

                vp_t = out.get("vol_pred")
                if isinstance(vp_t, torch.Tensor) and int(vp_t.shape[0]) == n_i:
                    vp_1d = vp_t[:, 0] if vp_t.ndim >= 2 else vp_t.reshape(-1)
                    al_np = (
                        torch.nan_to_num(vp_1d.detach().float(), nan=0.02)
                        .clamp(1e-4, 0.5)
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                else:
                    al_np = np.clip(vol_np, 1e-4, 0.5).astype(np.float32)
                al_std_l.append(al_np)

                pn_t = out.get("p_noise")
                if (
                    pn_t is None
                    and wave7_dz_mod is not None
                    and hasattr(wave7_dz_mod, "predict_noise_prob")
                ):
                    fh_ev = out.get("final_hidden")
                    pn_res = wave7_dz_mod.predict_noise_prob(
                        h=fh_ev.float() if isinstance(fh_ev, torch.Tensor) else None,
                        alpha_pred=p_clean,
                        realized_vol=b.get("realized_vol"),
                        adv_usd=b.get("adv_usd"),
                        z_noise_energy=out.get("z_noise_energy"),
                        modality_present=b.get("modality_mask", b.get("modality_present")),
                    )
                    pn_t = pn_res["p_noise"]
                if isinstance(pn_t, torch.Tensor) and int(pn_t.numel()) == n_i:
                    pn_np = (
                        torch.nan_to_num(pn_t.detach().float().reshape(-1), nan=0.5)
                        .clamp(0.0, 1.0)
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                else:
                    pn_np = np.zeros(n_i, dtype=np.float32)
                p_noise_l.append(pn_np)

                zn_t = out.get("z_noise_energy")
                if isinstance(zn_t, torch.Tensor) and int(zn_t.numel()) == n_i:
                    zn_np = (
                        torch.nan_to_num(zn_t.detach().float().reshape(-1), nan=0.0)
                        .clamp(0.0, 1e3)
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                else:
                    zn_np = np.zeros(n_i, dtype=np.float32)
                z_noise_l.append(zn_np)
                gate_w_l.append((1.0 - 0.5 * pn_np).astype(np.float32))

            tv_dev = torch.as_tensor(tv_np, device=y_ret.device, dtype=torch.bool)
            y_matured = (
                torch.where(
                    tv_dev.unsqueeze(-1),
                    y_ret,
                    torch.full_like(y_ret, float("nan")),
                )
                if y_ret.ndim == 2
                else torch.where(tv_dev, y_ret, torch.full_like(y_ret, float("nan")))
            )
            state = _step_model_matured(model, out, batch=b_fwd, y_ret=y_matured, keep_grad=False)

    def _drain_finite_mean(ts: list[torch.Tensor]) -> float | None:
        if not ts:
            return None
        arr = torch.stack(ts).detach().cpu().numpy()
        fin = arr[np.isfinite(arr)]
        return float(np.mean(fin)) if fin.size > 0 else None

    nan_count = int(nan_count_t.item())
    q_nonfinite_rows = int(q_nonfinite_rows_t.item())
    pred_all = np.concatenate(preds_l) if preds_l else np.zeros(0, dtype=np.float32)
    y_all = np.concatenate(y_l) if y_l else np.zeros(0, dtype=np.float32)
    tv_all = np.concatenate(tv_l) if tv_l else np.zeros(0, dtype=bool)
    inv_all = np.concatenate(inv_l) if inv_l else np.zeros(0, dtype=bool)
    is_crypto_all = np.concatenate(is_crypto_l) if is_crypto_l else np.zeros(0, dtype=bool)
    ics: list[float] = []
    for lo, hi in bounds_l:
        m_s = tv_all[lo:hi]
        if int(m_s.sum()) >= 2:
            ic_s = _safe_session_rank_ic(pred_all[lo:hi][m_s], y_all[lo:hi][m_s])
            if math.isfinite(ic_s):
                ics.append(ic_s)
    ic_m = float(np.mean(ics)) if ics else 0.0
    ic_sd = float(np.std(ics)) if len(ics) > 1 else 1.0
    mean_gross = float(np.mean(gross_l)) if gross_l else 0.0
    min_gross = float(np.min(gross_l)) if gross_l else 0.0

    result: dict[str, Any] = dict(
        rank_ic=ic_m,
        icir=ic_m / max(ic_sd, 1e-8),
        crps=(q_crps_row_sum / float(q_crps_row_cnt)) if q_crps_row_cnt > 0 else float("nan"),
        nan_count=nan_count,
        quantile_nonfinite_rows=q_nonfinite_rows,
        mean_gross_exposure=mean_gross,
        min_gross_exposure=min_gross,
        interloop_mean_depth=_drain_finite_mean(il_depth_t),
        interloop_lcka=_drain_finite_mean(il_lcka_t),
        conscious_hallucination_risk=_drain_finite_mean(con_hrisk_t),
        conscious_gwt_ignition=_drain_finite_mean(con_ign_t),
        gauge_invariant_frac=_drain_finite_mean(gauge_inv_t),
        gauge_metric_cond=_drain_finite_mean(gauge_cond_t),
    )
    if collect_arrays and preds_l:
        split_arr_dict: dict[str, Any] = dict(
            pred=pred_all,
            y=y_all,
            raw_nan_count=nan_count,
            q=np.concatenate(q_l, axis=0),
            vol=np.concatenate(vol_l, axis=0),
            adv=np.concatenate(adv_l, axis=0),
            exp=np.concatenate(exp_l, axis=0),
            aid=np.concatenate(aid_l, axis=0),
            day=np.concatenate(day_l, axis=0),
            bounds=np.asarray(bounds_l, dtype=np.int64),
            conf=np.concatenate(conf_l, axis=0),
            epistemic_std=np.concatenate(ep_std_l, axis=0),
            aleatoric_std=np.concatenate(al_std_l, axis=0),
            p_noise=np.concatenate(p_noise_l, axis=0),
            z_noise_energy=np.concatenate(z_noise_l, axis=0),
            gate_weight=np.concatenate(gate_w_l, axis=0),
            target_valid=tv_all,
            investable=inv_all,
            is_crypto=is_crypto_all,
        )
        if has_rl_weights and rl_weights_l:
            split_arr_dict["rl_weights"] = np.concatenate(rl_weights_l, axis=0)
        result["split_arrays"] = split_arr_dict

    if full_six_dim and preds_l:
        q_cat = np.concatenate(q_l, axis=0)
        exp_cat = np.concatenate(exp_l, axis=0)
        vol_cat = np.concatenate(vol_l, axis=0)
        adv_cat = np.concatenate(adv_l, axis=0)
        aid_cat = np.concatenate(aid_l, axis=0)
        day_cat = np.concatenate(day_l, axis=0)
        rl_w_cat = (
            np.concatenate(rl_weights_l, axis=0) if (has_rl_weights and rl_weights_l) else None
        )
        # P0-1: score ONLY target_valid rows in 6-dim & PhD observability (never fake y=0.0!)
        if bool(tv_all.all()):
            y_ev, pred_ev, q_ev = y_all, pred_all, q_cat
            exp_ev, vol_ev, adv_ev, aid_ev, day_ev = exp_cat, vol_cat, adv_cat, aid_cat, day_cat
            inv_ev, ic_ev = inv_all, is_crypto_all
            rl_w_ev = rl_w_cat
            bounds_ev = bounds_l
        else:
            sel_parts: list[np.ndarray] = []
            bounds_ev = []
            off_ev = 0
            for lo, hi in bounds_l:
                idx_s = np.nonzero(tv_all[lo:hi])[0] + lo
                if idx_s.size >= 2:
                    sel_parts.append(idx_s)
                    bounds_ev.append((off_ev, off_ev + int(idx_s.size)))
                    off_ev += int(idx_s.size)
            if sel_parts:
                sel_idx = np.concatenate(sel_parts)
                y_ev = y_all[sel_idx]
                pred_ev = pred_all[sel_idx]
                q_ev = q_cat[sel_idx]
                exp_ev = exp_cat[sel_idx]
                vol_ev = vol_cat[sel_idx]
                adv_ev = adv_cat[sel_idx]
                aid_ev = aid_cat[sel_idx]
                day_ev = day_cat[sel_idx]
                inv_ev = inv_all[sel_idx]
                ic_ev = is_crypto_all[sel_idx]
                rl_w_ev = None if rl_w_cat is None else rl_w_cat[sel_idx]
            else:
                y_ev, pred_ev, q_ev = y_all[:0], pred_all[:0], q_cat[:0]
                exp_ev, vol_ev, adv_ev, aid_ev = exp_cat[:0], vol_cat[:0], adv_cat[:0], aid_cat[:0]
                day_ev = day_cat[:0]
                inv_ev, ic_ev = inv_all[:0], is_crypto_all[:0]
                rl_w_ev = None if rl_w_cat is None else rl_w_cat[:0]
                bounds_ev = []
        from mars_titan.evaluation.granular_evaluator import get_market_cost_profile
        from mars_titan.v15.tier_b.metrics_45_autosize_audit import V15Canonical45MetricsEngine

        mkt_u = str(market).strip().upper()
        eval_mkt: Literal["US", "CN", "CRYPTO"] = (
            "CN" if mkt_u == "CN" else ("CRYPTO" if mkt_u == "CRYPTO" else "US")
        )
        prof = get_market_cost_profile(eval_mkt)
        eff_ppy = float(prof["periods_per_year"])
        if bounds_ev:
            rep = evaluate_granular_six_dimensions(
                y=y_ev,
                pred=pred_ev,
                bounds=bounds_ev,
                quantiles=q_ev,
                exposures=exp_ev,
                volatility=vol_ev,
                liquidity=adv_ev,
                asset_ids=aid_ev,
                portfolio_weights=rl_w_ev,
                market=eval_mkt,
                periods_per_year=eff_ppy,
                spread_bps=float(prof["spread_bps"]),
                impact_eta=float(prof["impact_eta"]),
                aum_musd=float(prof["aum_musd"]),
                day=day_ev,
                is_crypto=ic_ev if bool(np.any(ic_ev)) else None,
                investable=inv_ev if not bool(np.all(inv_ev)) else None,
                n_trials=max(1, int(n_trials)),
                trial_sharpes=None,
            )
            # METRIC-01: Authoritative 45-metric evaluation via V15Canonical45MetricsEngine
            _m45_engine = V15Canonical45MetricsEngine(
                use_dated_exchange_costs=True, enforce_mode_a_seal=True
            )
            _m45_recs = _m45_engine.evaluate_panel(
                pred=pred_ev.astype(np.float64),
                y=y_ev.astype(np.float64),
                bounds=bounds_ev,
                aid=aid_ev.astype(np.int64),
                market=eval_mkt,
                vol=vol_ev.astype(np.float64),
                adv=adv_ev.astype(np.float64),
                exp=exp_ev.astype(np.float64),
                q=q_ev.astype(np.float64),
                quantile_levels=taus_9,
                day=day_ev.astype(np.int64),
                is_crypto=ic_ev if bool(np.any(ic_ev)) else None,
                investable=inv_ev if not bool(np.all(inv_ev)) else None,
                weights=None if rl_w_ev is None else rl_w_ev.astype(np.float64),
            )
            result["canonical_45_metrics"] = {
                k_m: {"value": rec.value, "na_reason": rec.na_reason, "n_obs": rec.n_obs}
                for k_m, rec in _m45_recs.items()
            }
            d1, d2, d4, d6 = (
                rep["dim1_value"],
                rep["dim2_ranking"],
                rep["dim4_uncertainty"],
                rep["dim6_economics"],
            )
            from mars_titan.models.mmarrs.negative_aware_learning_sota import (
                compute_audited_economics_metrics,
            )

            aud_ec = compute_audited_economics_metrics(d4, d6)
            result.update(
                rank_ic=float(d2["rank_ic_mean"]),
                icir=float(d2["rank_icir"]),
                t_nw=float(d2["rank_ic_t_nw"]),
                mae_bps=float(d1["mae_bps"]),
                crps=float(d4.get("crps", float("nan"))),
                ece=float(aud_ec["oos_ece"]),
                net_sharpe_1x=float(d6["net_sharpe_1x"]),
                net_sharpe_2x=float(d6["net_sharpe_2x"]),
                turnover=float(d6["turnover_mean"]),
                max_dd=float(d6["max_drawdown_1x"]),
                max_dd_1x=float(aud_ec["oos_max_dd_1x"]),
                max_dd_2x=float(aud_ec["oos_max_dd_2x"]),
                sr1x_minus_sr2x_gap=float(aud_ec["sr1x_minus_sr2x_gap"]),
                friction_survival_ratio_2x_over_1x=float(
                    aud_ec["friction_survival_ratio_2x_over_1x"]
                ),
                dsr=float(d6["dsr"]),
                phd_observability=_compute_phd_observability(
                    y_all=y_ev,
                    pred_all=pred_ev,
                    q_all=q_ev,
                    bounds_l=bounds_ev,
                    ics=ics,
                    rep_six_dim=rep,
                    periods_per_year=eff_ppy,
                    cal_pred_all=cal_pred_for_phd,
                    cal_y_all=cal_y_for_phd,
                ),
            )
    return result


# ---------------------------------------------------------------------------
# Single Champion × Regime × Seed Trainer (Strict FP32 + Canonical 20-Key NPZ)
# ---------------------------------------------------------------------------


def save_canonical_20key_npz(
    path: Path,
    *,
    cal_arr: Mapping[str, np.ndarray],
    ev_arr: Mapping[str, np.ndarray],
    market: str,
    regime: str,
    champion_id: str,
    record_id: str,
    precision: str,
) -> Path:
    """Save canonical 20-key `.npz` archive and enforce strict pre-2024 & zero-NaN invariants."""
    max_day = max(int(np.max(cal_arr["day"])), int(np.max(ev_arr["day"])))
    if max_day >= PRE_2024_DAY_LIMIT:
        raise RuntimeError(f"SEAL VIOLATION on .npz dump: max_day={max_day} >= 19723")
    payload: dict[str, np.ndarray] = {
        "cal_pred": np.asarray(cal_arr["pred"], dtype=np.float32),
        "cal_y": np.asarray(cal_arr["y"], dtype=np.float32),
        "cal_q": np.asarray(cal_arr["q"], dtype=np.float32),
        "cal_vol": np.asarray(cal_arr["vol"], dtype=np.float32),
        "cal_adv": np.asarray(cal_arr["adv"], dtype=np.float32),
        "cal_exp": np.asarray(cal_arr["exp"], dtype=np.float32),
        "cal_aid": np.asarray(cal_arr["aid"], dtype=np.int64),
        "cal_day": np.asarray(cal_arr["day"], dtype=np.int64),
        "cal_bounds": np.asarray(cal_arr["bounds"], dtype=np.int64),
        "cal_conf": np.asarray(cal_arr["conf"], dtype=np.float32),
        "ev_pred": np.asarray(ev_arr["pred"], dtype=np.float32),
        "ev_y": np.asarray(ev_arr["y"], dtype=np.float32),
        "ev_q": np.asarray(ev_arr["q"], dtype=np.float32),
        "ev_vol": np.asarray(ev_arr["vol"], dtype=np.float32),
        "ev_adv": np.asarray(ev_arr["adv"], dtype=np.float32),
        "ev_exp": np.asarray(ev_arr["exp"], dtype=np.float32),
        "ev_aid": np.asarray(ev_arr["aid"], dtype=np.int64),
        "ev_day": np.asarray(ev_arr["day"], dtype=np.int64),
        "ev_bounds": np.asarray(ev_arr["bounds"], dtype=np.int64),
        "ev_conf": np.asarray(ev_arr["conf"], dtype=np.float32),
        "market": np.asarray(market),
        "regime": np.asarray(regime),
        "champion_id": np.asarray(champion_id),
        "record_id": np.asarray(record_id),
        "precision": np.asarray(precision),
        # Additive Wave-7 / #588 enriched PhD & Brutal Benchmark observability keys
        "session_returns": np.asarray(ev_arr["y"], dtype=np.float32),
        "session_dates": np.asarray(ev_arr["day"], dtype=np.int64),
        "asset_ids": np.asarray(ev_arr["aid"], dtype=np.int64),
        # M12 & E15 fixes: persist raw pre-sanitization NaN counts & canonical quantile grid!
        "cal_raw_nan_count": np.asarray(int(cal_arr.get("raw_nan_count", 0)), dtype=np.int64),
        "ev_raw_nan_count": np.asarray(int(ev_arr.get("raw_nan_count", 0)), dtype=np.int64),
        "quantile_levels": np.asarray(
            ev_arr.get(
                "quantile_levels",
                (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99),
            ),
            dtype=np.float32,
        ),
    }
    for pref, arr_map in (("cal", cal_arr), ("ev", ev_arr)):
        for opt_k, out_k in (
            ("epistemic_std", f"{pref}_epistemic_std"),
            ("aleatoric_std", f"{pref}_aleatoric_std"),
            ("p_noise", f"{pref}_p_noise"),
            ("z_noise_energy", f"{pref}_z_noise_energy"),
            ("gate_weight", f"{pref}_gate_weight"),
            ("prob_up", f"{pref}_prob_up"),
            ("rl_weights", f"{pref}_rl_weights"),
        ):
            if opt_k in arr_map:
                payload[out_k] = np.nan_to_num(
                    np.asarray(arr_map[opt_k], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
                )
        for mask_k, out_mk in (
            ("target_valid", f"{pref}_target_valid"),
            ("investable", f"{pref}_investable"),
        ):
            if mask_k in arr_map:
                payload[out_mk] = np.asarray(arr_map[mask_k], dtype=bool)
        n_rows_pref = int(payload[f"{pref}_pred"].shape[0])
        if "is_crypto" in arr_map:
            ic_arr = np.asarray(arr_map["is_crypto"], dtype=bool).reshape(-1)
            if int(ic_arr.shape[0]) != n_rows_pref:
                raise ValueError(
                    f"{pref}_is_crypto length mismatch: {ic_arr.shape[0]} vs {n_rows_pref}"
                )
            payload[f"{pref}_is_crypto"] = ic_arr
        else:
            payload[f"{pref}_is_crypto"] = np.zeros(n_rows_pref, dtype=bool)
    if "ev_p_noise" in payload:
        payload["ev_noise_prob"] = payload["ev_p_noise"]
        payload["ev_trap_prob"] = payload["ev_p_noise"]
    for k in CANONICAL_NPZ_KEYS_20:
        if k not in payload:
            raise RuntimeError(f"Missing canonical key {k}")
        if np.issubdtype(payload[k].dtype, np.floating):
            if not np.isfinite(payload[k]).all():
                raise ValueError(f"Non-finite values detected in canonical .npz key {k}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # E14 fix: atomic write via sibling unique temp file + os.replace so crashes never corrupt NPZ!
    tmp_path = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npz")
    with open(tmp_path, "wb") as fh_tmp:
        np.savez_compressed(fh_tmp, **payload)
        fh_tmp.flush()
        os.fsync(fh_tmp.fileno())
    os.replace(tmp_path, path)
    return path


def build_multiseed_champion_npz(
    seed_npz_paths: Sequence[Path],
    out_path: Path,
    *,
    market: str,
    regime: str,
    champion_id: str,
    precision: str,
) -> Path:
    """Strictly causal multi-seed ensemble `.npz` averaging standardized scores & quantiles."""
    if not seed_npz_paths:
        raise ValueError("No seed .npz paths provided for multi-seed ensemble")
    resolved_paths = [Path(p).resolve() for p in seed_npz_paths]
    if len(set(resolved_paths)) != len(resolved_paths):
        raise ValueError("M07 violation: duplicate seed .npz paths provided to multi-seed ensemble")
    loaded = [dict(np.load(p, allow_pickle=False)) for p in resolved_paths]
    ref = loaded[0]

    def _avg_split(prefix: str) -> dict[str, np.ndarray]:
        bounds = ref[f"{prefix}_bounds"].astype(np.int64)
        ref_day = ref[f"{prefix}_day"].astype(np.int64)
        ref_aid = ref[f"{prefix}_aid"].astype(np.int64)
        ref_y = ref[f"{prefix}_y"].astype(np.float64)
        preds_stack = []
        for idx_z, z in enumerate(loaded):
            # M07 fix: verify exact row alignment (bounds, day, asset_id, y) before averaging!
            if not np.array_equal(z[f"{prefix}_bounds"].astype(np.int64), bounds):
                raise ValueError(f"M07 violation: seed[{idx_z}] {prefix}_bounds mismatch")
            if not np.array_equal(z[f"{prefix}_day"].astype(np.int64), ref_day):
                raise ValueError(f"M07 violation: seed[{idx_z}] {prefix}_day mismatch")
            if not np.array_equal(z[f"{prefix}_aid"].astype(np.int64), ref_aid):
                raise ValueError(f"M07 violation: seed[{idx_z}] {prefix}_aid mismatch")
            if not np.allclose(
                z[f"{prefix}_y"].astype(np.float64), ref_y, rtol=1e-5, atol=1e-6, equal_nan=True
            ):
                raise ValueError(f"M07 violation: seed[{idx_z}] {prefix}_y mismatch")
            p_raw = z[f"{prefix}_pred"].astype(np.float64).copy()
            # Session-wise standardization so equal-weight seed average is scale-invariant
            p_std = np.zeros_like(p_raw)
            for lo, hi in bounds:
                seg = p_raw[int(lo) : int(hi)]
                sd = float(np.std(seg))
                p_std[int(lo) : int(hi)] = (seg - float(np.mean(seg))) / max(sd, 1e-6) * 0.01
            preds_stack.append(p_std)
        avg_pred = np.mean(np.stack(preds_stack, axis=0), axis=0).astype(np.float32)
        avg_q = np.mean(
            np.stack([z[f"{prefix}_q"].astype(np.float64) for z in loaded], axis=0), axis=0
        ).astype(np.float32)
        avg_conf = np.mean(
            np.stack([z[f"{prefix}_conf"].astype(np.float64) for z in loaded], axis=0), axis=0
        ).astype(np.float32)
        out_split: dict[str, np.ndarray] = dict(
            pred=avg_pred,
            y=ref[f"{prefix}_y"],
            q=avg_q,
            vol=ref[f"{prefix}_vol"],
            adv=ref[f"{prefix}_adv"],
            exp=ref[f"{prefix}_exp"],
            aid=ref[f"{prefix}_aid"],
            day=ref[f"{prefix}_day"],
            bounds=bounds,
            conf=avg_conf,
        )
        for mask_k in ("target_valid", "investable", "is_crypto"):
            full_mk = f"{prefix}_{mask_k}"
            if full_mk in ref:
                ref_m = np.asarray(ref[full_mk], dtype=bool).reshape(-1)
                for idx_z, z in enumerate(loaded):
                    if full_mk in z and not np.array_equal(
                        np.asarray(z[full_mk], dtype=bool).reshape(-1), ref_m
                    ):
                        raise ValueError(f"M07 violation: seed[{idx_z}] {full_mk} mismatch")
                out_split[mask_k] = ref_m
        return out_split

    rid = f"stage6_ens_{len(loaded)}seed__{regime}__{champion_id}__{precision}"
    return save_canonical_20key_npz(
        out_path,
        cal_arr=_avg_split("cal"),
        ev_arr=_avg_split("ev"),
        market=market,
        regime=regime,
        champion_id=champion_id,
        record_id=rid,
        precision=precision,
    )


_JEPA_MODALITY_KEYS: tuple[str, ...] = ("prices", "fundamentals", "macro", "news", "charts")

_JEPA_MOD_MATCH_TOKENS: dict[str, tuple[str, ...]] = {
    "prices": ("price", "prices"),
    "fundamentals": ("fund", "fundamental"),
    "macro": ("macro",),
    "news": ("news",),
    "charts": ("chart", "charts"),
}

_JEPA_NON_INPUT_TOKENS: tuple[str, ...] = (
    "regime",
    "context",
    "ctx",
    "head",
    "router",
    "gate",
    "film",
    "pool",
    "out",
    "readout",
    "physics",
    "tool",
    "memory",
    "pred",
    "cal",
    "fusion",
    "meta",
)


def _extract_jepa_modalities(
    batch: Mapping[str, torch.Tensor],
) -> tuple[list[torch.Tensor], torch.Tensor | None]:
    present_idx: list[int] = []
    mods: list[torch.Tensor] = []
    for idx_m, k in enumerate(_JEPA_MODALITY_KEYS):
        if k in batch:
            present_idx.append(idx_m)
            mods.append(batch[k].float())
    mm = batch.get("modality_mask")
    if isinstance(mm, torch.Tensor) and mm.ndim == 2 and present_idx:
        n_cols = int(mm.shape[-1])
        if n_cols == len(_JEPA_MODALITY_KEYS):
            # Canonical 5-column mask: gather exact columns for present modalities
            # (e.g. prices+macro+news -> [0, 2, 3], NEVER prefix slice [0, 1, 2]!).
            idx_t = torch.tensor(present_idx, device=mm.device, dtype=torch.long)
            mm_use: torch.Tensor | None = mm.index_select(-1, idx_t).to(dtype=torch.bool)
        elif n_cols == len(mods):
            mm_use = mm.to(dtype=torch.bool)
        else:
            mm_use = None
    else:
        mm_use = None
    return mods, mm_use


def _transfer_jepa_encoder_weights(
    model: nn.Module,
    *,
    mod_names: Sequence[str],
    jepa_mod_projs: Sequence[nn.Module],
    hidden_dim: int,
    dev: torch.device,
) -> int:
    """Explicit modality-keyed norm-preserving warm-start transfer (never matches `regime_proj`)."""
    d = int(hidden_dim)
    jepa_w_by_mod_dim: dict[tuple[str, int], torch.Tensor] = {}
    for m_name, proj in zip(mod_names, jepa_mod_projs, strict=False):
        if isinstance(proj, nn.Linear):
            in_f = int(proj.in_features)
            jepa_w_by_mod_dim[(str(m_name), in_f)] = proj.weight.detach().to(
                device=dev, dtype=torch.float32
            )

    transferred = 0
    seen_mod_owners: set[tuple[str, str]] = set()
    with torch.no_grad():
        for mod_name, sub in model.named_modules():
            if not isinstance(sub, nn.Linear):
                continue
            in_f = int(sub.in_features)
            lname = mod_name.lower()
            parts = tuple(p for p in lname.replace("_", ".").split(".") if p)
            is_non_input = any(bad in parts for bad in _JEPA_NON_INPUT_TOKENS)
            dot_parts = lname.split(".")
            w_src: torch.Tensor | None = None

            # 1) Check explicitly indexed modality containers (`mod_projs.<idx>`,
            #    `modality_projs.<idx>`) FIRST so a container's very first `nn.Linear`
            #    (even if named e.g. `mod_projs.0.news_gate`) claims the container slot
            #    and blocks later hidden layers (`mod_projs.0.hidden`), and out-of-range
            #    indices (`idx >= len(mod_names)`) NEVER fall through to name matching!
            is_indexed_container = False
            indexed_owner: tuple[str, str] | None = None
            for i_p, seg_p in enumerate(dot_parts[:-1]):
                if seg_p in ("mod_projs", "modality_projs") and dot_parts[i_p + 1].isdigit():
                    is_indexed_container = True
                    m_idx = int(dot_parts[i_p + 1])
                    if 0 <= m_idx < len(mod_names):
                        indexed_owner = (str(mod_names[m_idx]), ".".join(dot_parts[: i_p + 2]))
                    break

            if is_indexed_container:
                if indexed_owner is None:
                    continue
                m_key, _ = indexed_owner
                if indexed_owner in seen_mod_owners:
                    continue
                seen_mod_owners.add(indexed_owner)
                all_matched_mods = [
                    mk
                    for mk, toks in _JEPA_MOD_MATCH_TOKENS.items()
                    if any(tok in lname for tok in toks)
                ]
                if (
                    is_non_input
                    or int(sub.out_features) != d
                    or any(mk != m_key for mk in all_matched_mods)
                ):
                    continue
                w_src = jepa_w_by_mod_dim.get((m_key, in_f))
            else:
                # 2) Otherwise walk outermost-to-innermost segments to claim the named modality
                #    encoder prefix on its VERY FIRST `nn.Linear` BEFORE checking child tokens
                #    (e.g. `news_gate` inside `enc_macro`), `_JEPA_NON_INPUT_TOKENS`, or `d`!
                outer_mk: str | None = None
                owner_prefix: str | None = None
                for i_seg, seg_s in enumerate(dot_parts):
                    seg_mods = [
                        mk
                        for mk, toks in _JEPA_MOD_MATCH_TOKENS.items()
                        if any(tok in seg_s for tok in toks)
                    ]
                    if len(seg_mods) == 1:
                        outer_mk = seg_mods[0]
                        owner_prefix = ".".join(dot_parts[: i_seg + 1])
                        break
                    if len(seg_mods) > 1:
                        break

                if outer_mk is not None and owner_prefix is not None:
                    owner_key = (outer_mk, owner_prefix)
                    if owner_key in seen_mod_owners:
                        continue
                    seen_mod_owners.add(owner_key)
                    all_matched_mods = [
                        mk
                        for mk, toks in _JEPA_MOD_MATCH_TOKENS.items()
                        if any(tok in lname for tok in toks)
                    ]
                    if is_non_input or len(all_matched_mods) != 1 or int(sub.out_features) != d:
                        continue
                    w_src = jepa_w_by_mod_dim.get((outer_mk, in_f))
            if w_src is None:
                continue
            w_dst = sub.weight.data.float()
            dst_norm = torch.linalg.vector_norm(w_dst).clamp_min(1e-6)
            src_norm = torch.linalg.vector_norm(w_src).clamp_min(1e-6)
            w_scaled = w_src * (dst_norm / src_norm)
            w_blend = 0.70 * w_dst + 0.30 * w_scaled
            if torch.isfinite(w_blend).all():
                sub.weight.data.copy_(w_blend.to(dtype=sub.weight.dtype))
                transferred += 1
    return transferred


def _run_causal_jepa_pretraining(
    model: nn.Module,
    *,
    train_s: Sequence[dict[str, torch.Tensor]],
    val_s: Sequence[dict[str, torch.Tensor]],
    dims: Mapping[str, int],
    hidden_dim: int,
    dev: torch.device,
    bw_profile: BlackwellProfile,
    featurizer: MissingnessResilientFeaturizer | None,
    seed: int,
    min_epochs: int = 2,
    max_epochs: int = 15,
    patience: int = 3,
) -> dict[str, Any]:
    """Run strictly unlabeled (`0` labels, `0` eval leak) JEPA pretraining with dynamic stopping."""
    mod_names = tuple(k for k in _JEPA_MODALITY_KEYS if int(dims.get(f"{k}_dim", 0)) > 0)
    mod_dims = tuple(int(dims[f"{k}_dim"]) for k in mod_names)
    if not mod_dims or not train_s or not val_s:
        return dict(
            pretrain_epochs_run=0,
            jepa_stop_reason=None,
            jepa_best_epoch=0,
            jepa_final_erank=0.0,
            jepa_final_val_loss=None,
            jepa_weights_transferred=0,
        )

    d = int(hidden_dim)
    n_heads = resolve_trainer_safe_head_count(d, max_head_dim=128)
    n_landmarks = min(16, max(4, d // 4))
    jepa = CrossSectionalJEPAPretrainer(
        modality_dims=mod_dims,
        hidden_dim=d,
        n_landmarks=n_landmarks,
        n_heads=n_heads,
    ).to(dev)
    jepa_params = [p for p in jepa.parameters() if p.requires_grad]
    jepa_opt_kwargs: dict[str, Any] = dict(
        lr=1.5e-3,
        weight_decay=1e-2,
        betas=(0.9, 0.95),
        eps=1e-10,
    )
    if dev.type == "cuda":
        try:
            jepa_opt = torch.optim.AdamW(jepa_params, fused=True, **jepa_opt_kwargs)
        except (RuntimeError, TypeError):
            try:
                jepa_opt = torch.optim.AdamW(jepa_params, capturable=True, **jepa_opt_kwargs)
            except (RuntimeError, TypeError):
                jepa_opt = torch.optim.AdamW(jepa_params, **jepa_opt_kwargs)
    else:
        jepa_opt = torch.optim.AdamW(jepa_params, **jepa_opt_kwargs)
    min_erank_floor = min(8.0, max(2.0, 0.15 * float(d)))
    j_ctrl = JEPAPretrainConvergenceController(
        JEPAConvergenceConfig(
            min_pretrain_epochs=max(1, int(min_epochs)),
            max_pretrain_epochs=max(1, int(max_epochs)),
            patience=max(1, int(patience)),
            rel_tol=0.01,
            ema_alpha=0.45,
            min_erank=min_erank_floor,
        )
    )
    tr_gen = torch.Generator(device=dev).manual_seed(int(seed) + 31337)
    best_ctx_sd: dict[str, torch.Tensor] | None = None

    for _ep_i in range(max(1, int(max_epochs))):
        jepa.train()
        tr_loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
        tr_cnt_t = torch.zeros((), device=dev, dtype=torch.float32)
        _jepa_tel = _get_active_step_telemetry()
        _jepa_cm = (
            _jepa_tel.extra_fwd_module(jepa)
            if _jepa_tel is not None and hasattr(_jepa_tel, "extra_fwd_module")
            else contextlib.nullcontext()
        )
        with _jepa_cm:
            for b_raw in _iter_dev_sessions(train_s, dev, bw_profile):
                b_feat = (
                    featurize_batch_preserving_slot_masks(featurizer, b_raw)
                    if featurizer is not None
                    else b_raw
                )
                mods, mm = _extract_jepa_modalities(b_feat)
                if len(mods) != len(mod_dims):
                    continue
                jepa_opt.zero_grad(set_to_none=True)
                with blackwell_precision_context(bw_profile, device=dev):
                    out_j = jepa(mods, modality_mask=mm, generator=tr_gen)
                    loss_j = out_j["total_loss"]
                loss_j.backward()
                gn_j = torch.nn.utils.clip_grad_norm_(
                    jepa.parameters(), max_norm=2.0, error_if_nonfinite=False
                )
                loss_j_ok = torch.isfinite(loss_j.detach().float())
                gn_j_ok = (
                    torch.isfinite(gn_j.detach())
                    if isinstance(gn_j, torch.Tensor)
                    else torch.full((), math.isfinite(float(gn_j)), device=dev, dtype=torch.bool)
                )
                found_inf_j = (~loss_j_ok) | (~gn_j_ok)
                eff_found_inf_j = step_optimizer_zero_sync_guarded(jepa_opt, found_inf=found_inf_j)
                jepa.update_target_ema(found_inf=eff_found_inf_j)
                jl_f = out_j["jepa_loss"].detach().float()
                jl_ok = torch.isfinite(jl_f) & (~eff_found_inf_j)
                tr_loss_acc = tr_loss_acc + torch.where(jl_ok, jl_f, torch.zeros_like(jl_f))
                tr_cnt_t = tr_cnt_t + jl_ok.to(dtype=torch.float32)

        jepa.eval()
        val_loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
        val_erank_acc = torch.zeros((), device=dev, dtype=torch.float32)
        val_cnt = 0
        # Fixed deterministic mask seed across epochs eliminates mask variance in early stopping
        val_gen = torch.Generator(device=dev).manual_seed(int(seed) + 70001)
        with torch.no_grad(), blackwell_precision_context(bw_profile, device=dev):
            for b_raw in _iter_dev_sessions(val_s, dev, bw_profile):
                b_feat = (
                    featurize_batch_preserving_slot_masks(featurizer, b_raw)
                    if featurizer is not None
                    else b_raw
                )
                mods, mm = _extract_jepa_modalities(b_feat)
                if len(mods) != len(mod_dims):
                    continue
                v_out = jepa(mods, modality_mask=mm, generator=val_gen)
                val_loss_acc = val_loss_acc + v_out["jepa_loss"].detach().float()
                val_erank_acc = val_erank_acc + v_out["participation_rank"].detach().float()
                val_cnt += 1

        tr_cnt_val = float(tr_cnt_t.item())
        tr_j_val = float(tr_loss_acc.item()) / tr_cnt_val if tr_cnt_val > 0.0 else float("nan")
        val_j_val = float(val_loss_acc.item()) / float(val_cnt) if val_cnt > 0 else float("nan")
        val_er_val = float(val_erank_acc.item()) / float(val_cnt) if val_cnt > 0 else float("nan")
        step_res = j_ctrl.step_epoch(
            val_jepa_loss=val_j_val,
            participation_rank=val_er_val,
            train_jepa_loss=tr_j_val,
        )
        if step_res["is_best_epoch"] or (best_ctx_sd is None and math.isfinite(val_j_val)):
            best_ctx_sd = {
                k: v.detach().cpu().clone() for k, v in jepa.context_encoder.state_dict().items()
            }
        if step_res["should_stop"]:
            break

    if best_ctx_sd is not None:
        jepa.context_encoder.load_state_dict(best_ctx_sd, strict=True)
        transferred = _transfer_jepa_encoder_weights(
            model,
            mod_names=mod_names,
            jepa_mod_projs=jepa.context_encoder.mod_projs,
            hidden_dim=d,
            dev=dev,
        )
    else:
        transferred = 0

    j_tel = j_ctrl.telemetry()
    del jepa, jepa_opt, best_ctx_sd
    return dict(
        pretrain_epochs_run=int(j_tel["epochs_run"]),
        jepa_stop_reason=j_tel["stop_reason"],
        jepa_best_epoch=int(j_tel["best_epoch"]),
        jepa_final_erank=round(float(j_tel["final_participation_rank"]), 3),
        jepa_final_val_loss=(
            round(float(j_tel["ema_val_loss"]), 6)
            if j_tel["ema_val_loss"] is not None and math.isfinite(float(j_tel["ema_val_loss"]))
            else None
        ),
        jepa_weights_transferred=int(transferred),
    )


def resolve_cuda_memory_fraction(
    cuda_memory_fraction: float,
    *,
    hardware_target: str,
    market: str,
    mps_enabled: bool | None = None,
    max_parallel: int | None = None,
    env: Mapping[str, str] | None = None,
) -> float | None:
    """Resolve per-process CUDA memory cap (``0.0`` = auto: ``sm_121`` / ``sm_120`` MPS cap)."""
    if mps_enabled is not None and not isinstance(mps_enabled, bool):
        raise TypeError(f"mps_enabled must be bool or None, got {type(mps_enabled).__name__}")
    if isinstance(cuda_memory_fraction, bool):
        raise ValueError(
            f"--cuda-memory-fraction must be float in [0.0, 1.0], got bool {cuda_memory_fraction!r}"
        )
    frac = float(cuda_memory_fraction)
    if not math.isfinite(frac) or not (0.0 <= frac <= 1.0):
        raise ValueError(
            f"--cuda-memory-fraction must be finite in [0.0, 1.0], got {cuda_memory_fraction!r}"
        )
    if frac > 0.0:
        return frac
    hw = str(hardware_target).strip().lower()
    if hw == "sm_121":
        return (
            SM121_DEFAULT_MEMORY_FRACTION_CN
            if str(market).strip().upper() == "CN"
            else SM121_DEFAULT_MEMORY_FRACTION_US
        )
    if hw == "sm_120":
        env_map = os.environ if env is None else env
        mps_env_active = bool(str(env_map.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "")).strip())
        mps_eff = mps_env_active if mps_enabled is None else mps_enabled
        if mps_enabled is not None or max_parallel is not None or mps_eff:
            eff_par = (2 if mps_eff else 1) if max_parallel is None else max_parallel
            return resolve_sm120_safe_vram_fraction(
                max_parallel=eff_par, mps_enabled=mps_eff, env=env_map
            )
    return None


def _parse_cuda_device_index(device_str: str) -> int | None:
    """Parse CUDA device index (`'cuda'` -> `0`, `'cuda:2'` -> `2`, `'cpu'` -> `None`)."""
    if not isinstance(device_str, str):
        raise TypeError(f"device must be str, got {type(device_str).__name__}")
    dev_norm = device_str.strip().lower()
    if not dev_norm.startswith("cuda"):
        return None
    if ":" not in dev_norm:
        return 0
    suffix = dev_norm.split(":", 1)[1].strip()
    if not suffix:
        return 0
    idx = int(suffix)
    if idx < 0:
        raise ValueError(f"CUDA device index must be >= 0, got {device_str!r}")
    return idx


def _validate_max_unified_mem_gib(value: float) -> float:
    """Validate `--max-unified-mem-gib` fail-closed (`> 0.0`, finite, non-bool)."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"max_unified_mem_gib must be finite > 0.0; got {value!r}")
    return float(value)


def resolve_gradient_checkpointing(
    gradient_checkpointing: bool | None,
    *,
    hardware_target: str,
    market: str,
    hidden_dim: int,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Resolve selective gradient checkpointing (auto-ON on sm_121 US D >= 256 unless opted out)."""
    if gradient_checkpointing is True:
        return True
    if gradient_checkpointing is False:
        return False
    env_map = os.environ if env is None else env
    raw_env = str(env_map.get("MARS_TITAN_GRADIENT_CHECKPOINTING", "")).strip().lower()
    if raw_env in ("1", "true", "yes"):
        return True
    if raw_env in ("0", "false", "no"):
        return False
    return (
        str(hardware_target).strip().lower() == "sm_121"
        and str(market).strip().upper() == "US"
        and int(hidden_dim) >= 256
    )


def resolve_selective_activation_checkpointing(
    mode: str | bool | None = "auto",
    *,
    hardware_target: str = "cpu",
    market: str = "US",
    hidden_dim: int = 128,
    n_assets_peak: int = 0,
    gradient_checkpointing: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Resolve V15 selective activation checkpointing (`'auto'`, `'on'`, `'off'`).

    - `'on'` / `True`: unconditionally enabled.
    - `'off'` / `False`: unconditionally disabled.
    - `'auto'` / `None`: respects explicit `gradient_checkpointing=False` opt-out; otherwise
      enables on large widths (`hidden_dim >= 512`), large universes (`n_assets_peak >= 2048`),
      explicit `gradient_checkpointing=True`, or `sm_121` US `D >= 256`.
    """
    if isinstance(mode, bool):
        return mode
    env_map = os.environ if env is None else env
    if mode is None:
        tok = "auto"
    elif isinstance(mode, str):
        tok = mode.strip().lower()
    else:
        raise ValueError(
            f"Invalid selective_activation_checkpointing={mode!r}; expected 'auto', 'on', or 'off'"
        )
    if tok in ("on", "true", "1", "yes"):
        return True
    if tok in ("off", "false", "0", "no"):
        return False
    if tok != "auto":
        raise ValueError(
            f"Invalid selective_activation_checkpointing={mode!r}; expected 'auto', 'on', or 'off'"
        )
    raw_env_orig = str(env_map.get("MARS_TITAN_SELECTIVE_ACTIVATION_CHECKPOINTING", "")).strip()
    raw_env = raw_env_orig.lower()
    if raw_env:
        if raw_env in ("on", "true", "1", "yes"):
            return True
        if raw_env in ("off", "false", "0", "no"):
            return False
        if raw_env != "auto":
            raise ValueError(
                "Invalid MARS_TITAN_SELECTIVE_ACTIVATION_CHECKPOINTING="
                f"{raw_env_orig!r}; expected 'auto', 'on', or 'off'"
            )
    if gradient_checkpointing is False:
        return False
    if gradient_checkpointing is True:
        return True
    if int(hidden_dim) >= 512 or int(n_assets_peak) >= 2048:
        return True
    return resolve_gradient_checkpointing(
        None,
        hardware_target=hardware_target,
        market=market,
        hidden_dim=int(hidden_dim),
        env=env_map,
    )


def _is_selective_activation_checkpointing_explicit_off(
    mode: str | bool | None,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when selective checkpointing is explicitly opted out via arg or env."""
    if isinstance(mode, bool):
        return not mode
    if isinstance(mode, str):
        tok = mode.strip().lower()
        if tok in ("off", "false", "0", "no"):
            return True
        if tok in ("on", "true", "1", "yes"):
            return False
    env_map = os.environ if env is None else env
    raw_env = str(env_map.get("MARS_TITAN_SELECTIVE_ACTIVATION_CHECKPOINTING", "")).strip().lower()
    return raw_env in ("off", "false", "0", "no")


def _validate_trainer_wsd_bema_args(
    *,
    use_wsd_bema_tail: bool,
    bema_rho: float,
    bema_kappa: float,
    bema_eta: float,
    bema_lag_scale: float,
    wsd_warmup_frac: float,
    wsd_cooldown_frac: float,
    mup_base_width: int = 0,
) -> None:
    """Fail-closed validation of WSD + Cooldown-Reset Lazy BEMA & `mup_base_width` trainer args."""
    if type(use_wsd_bema_tail) is not bool:
        raise TypeError(
            f"use_wsd_bema_tail must be strict bool, got {type(use_wsd_bema_tail).__name__}"
        )
    if (
        isinstance(bema_rho, bool)
        or not isinstance(bema_rho, int | float)
        or not math.isfinite(float(bema_rho))
        or float(bema_rho) <= 0.0
    ):
        raise ValueError(f"bema_rho must be a finite float > 0.0; got {bema_rho!r}")
    if (
        isinstance(bema_kappa, bool)
        or not isinstance(bema_kappa, int | float)
        or not math.isfinite(float(bema_kappa))
        or not (0.0 < float(bema_kappa) <= 1.0)
    ):
        raise ValueError(f"bema_kappa must be a finite float in (0.0, 1.0]; got {bema_kappa!r}")
    if (
        isinstance(bema_eta, bool)
        or not isinstance(bema_eta, int | float)
        or not math.isfinite(float(bema_eta))
        or not (0.0 < float(bema_eta) <= 1.0)
    ):
        raise ValueError(f"bema_eta must be a finite float in (0.0, 1.0]; got {bema_eta!r}")
    if (
        isinstance(bema_lag_scale, bool)
        or not isinstance(bema_lag_scale, int | float)
        or not math.isfinite(float(bema_lag_scale))
        or float(bema_lag_scale) < 0.0
    ):
        raise ValueError(f"bema_lag_scale must be a finite float >= 0.0; got {bema_lag_scale!r}")
    if (
        isinstance(wsd_warmup_frac, bool)
        or not isinstance(wsd_warmup_frac, int | float)
        or not math.isfinite(float(wsd_warmup_frac))
        or not (0.0 <= float(wsd_warmup_frac) < 1.0)
    ):
        raise ValueError(
            f"wsd_warmup_frac must be a finite float in [0.0, 1.0); got {wsd_warmup_frac!r}"
        )
    if (
        isinstance(wsd_cooldown_frac, bool)
        or not isinstance(wsd_cooldown_frac, int | float)
        or not math.isfinite(float(wsd_cooldown_frac))
        or not (0.0 <= float(wsd_cooldown_frac) <= 1.0)
    ):
        raise ValueError(
            f"wsd_cooldown_frac must be a finite float in [0.0, 1.0]; got {wsd_cooldown_frac!r}"
        )
    if float(wsd_warmup_frac) + float(wsd_cooldown_frac) > 1.0:
        raise ValueError(
            "warmup_frac + cooldown_frac must be <= 1.0; "
            f"got {float(wsd_warmup_frac)} + {float(wsd_cooldown_frac)}"
        )
    if (
        isinstance(mup_base_width, bool)
        or not isinstance(mup_base_width, int)
        or mup_base_width < 0
    ):
        raise ValueError(f"mup_base_width must be exact int >= 0; got {mup_base_width!r}")


_F4_AGC_EXCLUDE_ATTRS: tuple[str, ...] = (
    "quant_tool_adapter",
    "agentic_tools",
    "toolbox",
    "tool_router",
    "core_cell",
    "massive_tool_arsenal_32",
    "arsenal32",
)

_STEP_MUTABLE_BUFFER_TOKENS: tuple[str, ...] = (
    "slot_keys",
    "slot_vals",
    "slot_filled",
    "write_ptr",
    "proto_latent",
    "proto_context",
    "proto_target",
    "proto_priority",
    "proto_filled",
    "proto_regime",
    "traces",
    "balance_bias",
    "router_balance_bias",
    "tool_balance_bias",
    "anneal_step",
    "expert_bias",
    "last_load_frac",
    "layer_precision",
    "pc_err_var_ema",
    "_gov_",
    "grpo_loto_prior_bias",
    "grpo_loto_updates",
    "_ema",
    "running_mean",
    "running_var",
    "num_batches_tracked",
    "tool_prior_logits",
    "_sparse_schedule_step",
    "fault_bitmask",
    "pebay_",
    "consecutive_rollbacks",
    "total_rollbacks",
    "lr_backoff_scale",
)


def _select_agc_params(model: nn.Module, agc_mode: str) -> list[torch.nn.Parameter] | None:
    """Select trainable parameters subject to AGC using actual module subtrees (wrapper-safe)."""
    if agc_mode == "off":
        return None
    if agc_mode == "exclude_f4":
        excluded_ids: set[int] = set()
        exclude_set = set(_F4_AGC_EXCLUDE_ATTRS)
        for mod_name, sub in model.named_modules():
            hook_fn = getattr(sub, "agc_excluded_param_ids", None)
            if callable(hook_fn):
                excluded_ids.update(int(pid) for pid in hook_fn())
            parts = set(mod_name.split(".")) if mod_name else set()
            if parts & exclude_set:
                for p in sub.parameters():
                    excluded_ids.add(id(p))
                continue
            for attr in _F4_AGC_EXCLUDE_ATTRS:
                child = getattr(sub, attr, None)
                if isinstance(child, nn.Module):
                    for p in child.parameters():
                        excluded_ids.add(id(p))
        try:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                collect_v15_agc_excluded_param_ids,
            )

            excluded_ids.update(collect_v15_agc_excluded_param_ids(model, agc_mode="exclude_f4"))
        except ModuleNotFoundError as exc:
            if exc.name != "mars_titan.v15.tier_b.intra_family_deep_coupling":
                raise
        return [p for p in model.parameters() if p.requires_grad and id(p) not in excluded_ids]
    return [p for p in model.parameters() if p.requires_grad]


def _apply_train_loop_agc_(
    model: nn.Module,
    *,
    agc_mode: str,
    agc_params: Sequence[torch.nn.Parameter] | None = None,
    clip_factor: float = 0.01,
    eps: float = 1e-3,
    exempt_single_zero_rows: bool = True,
    exempt_final_readouts: bool = True,
) -> torch.Tensor | None:
    """Apply V15 AGC in the 5-family training loop (preserves ``W_out=0`` & readouts)."""
    if agc_mode in ("off", "none"):
        return None
    extra_excl: frozenset[int] | None = None
    if agc_params is not None:
        keep_ids = {id(p) for p in agc_params}
        extra_excl = frozenset(
            id(p) for p in model.parameters() if p.requires_grad and id(p) not in keep_ids
        )
    return v15_adaptive_gradient_clip_(
        model,
        agc_mode=agc_mode,
        clip_factor=clip_factor,
        eps=eps,
        exempt_single_zero_rows=exempt_single_zero_rows,
        exempt_final_readouts=exempt_final_readouts,
        extra_exclude_param_ids=extra_excl,
    )


def _stopping_policy_fingerprint(
    *,
    stop_mode: str,
    min_abs_erank: float,
    min_erank_ratio: float,
    overfit_gap_patience: int,
    overfit_gap_tol: float,
) -> str:
    """Deterministic lossless fingerprint of stopping/guard policy for cache-reuse compatibility."""

    def _fmt_f(v: float) -> str:
        fv = float(v)
        if fv == 0.0:
            fv = 0.0  # canonicalize -0.0 -> 0.0
        return f"{fv:.17g}"

    payload = json.dumps(
        {
            "policy_version": 2,
            "stop_mode": str(stop_mode),
            "min_abs_erank": _fmt_f(min_abs_erank),
            "min_erank_ratio": _fmt_f(min_erank_ratio),
            "overfit_gap_patience": int(overfit_gap_patience),
            "overfit_gap_tol": _fmt_f(overfit_gap_tol),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _is_step_mutable_buffer(buf_name: str) -> bool:
    return any(tok in buf_name for tok in _STEP_MUTABLE_BUFFER_TOKENS)


# CX-06: Separate sentinel (1 << 62) strictly above MAX_VALID_ASSET_UID = (1 << 62) - 1
_ASSET_ID_SENTINEL: int = 1 << 62


def _where_tree_step_gated(
    ok_b: torch.Tensor,
    new_obj: Any,
    old_obj: Any,
    *,
    id_sentinel: bool = False,
    suffix_sentinel: bool = False,
    cold_fill: float | None = None,
    _seen: set[int] | None = None,
) -> Any:
    """Zero-sync recursive `torch.where(ok_b, new_obj, old_obj)` for recurrent carry rollback."""
    if new_obj is None:
        return old_obj if old_obj is not None else None
    if isinstance(new_obj, torch.Tensor):
        cond = ok_b.to(device=new_obj.device, dtype=torch.bool).reshape(())
        is_int_id = (
            id_sentinel and (not new_obj.is_floating_point()) and (new_obj.dtype != torch.bool)
        )
        if suffix_sentinel and is_int_id:
            sentinel_id_val: int = (
                _ASSET_ID_SENTINEL
                if new_obj.dtype == torch.int64
                else int(torch.iinfo(new_obj.dtype).max)
            )
        else:
            sentinel_id_val = -1
        if isinstance(old_obj, torch.Tensor):
            old_t = old_obj.to(device=new_obj.device, dtype=new_obj.dtype)
            if old_t.shape == new_obj.shape:
                if new_obj.is_floating_point():
                    safe_new = torch.where(torch.isfinite(new_obj), new_obj, old_t)
                else:
                    safe_new = new_obj
                return torch.where(cond, safe_new, old_t)
            # Variable asset-count carry rollback (`N_prev != N_cur`):
            # - Suffix-sentinel banks (`NeuromodulatedTitansMemory`, `C4-LEARN-P1-4`): SUFFIX-pad
            #   with `_ASSET_ID_SENTINEL = 1<<62` for `asset_ids` and `0` at `[n:]` for bank
            #   rows so ascending real IDs stay strictly `>= 0` and unique (zero phantom `-1`s!).
            # - Legacy 3MEM (`B_fast`/`B_med`/`B_slow`) and 1D `w_prev_ids`: PREFIX-pad with `-1`.
            if (
                old_t.ndim == new_obj.ndim
                and old_t.ndim >= 1
                and old_t.shape[1:] == new_obj.shape[1:]
            ):
                n_old = int(old_t.shape[0])
                n_new = int(new_obj.shape[0])
                m_len = max(n_old, n_new)
                if is_int_id:
                    pad_fill: int | float = sentinel_id_val
                elif cold_fill is not None and new_obj.is_floating_point():
                    pad_fill = float(cold_fill)
                else:
                    pad_fill = 0
                if n_old < m_len:
                    old_pad = torch.full(
                        (m_len, *old_t.shape[1:]),
                        pad_fill,
                        device=new_obj.device,
                        dtype=new_obj.dtype,
                    )
                    if suffix_sentinel:
                        old_pad[:n_old] = old_t
                    else:
                        old_pad[m_len - n_old :] = old_t
                else:
                    old_pad = old_t
                if n_new < m_len:
                    new_pad = torch.full(
                        (m_len, *new_obj.shape[1:]),
                        pad_fill,
                        device=new_obj.device,
                        dtype=new_obj.dtype,
                    )
                    if suffix_sentinel:
                        new_pad[:n_new] = new_obj
                    else:
                        new_pad[m_len - n_new :] = new_obj
                else:
                    new_pad = new_obj
                if new_obj.is_floating_point():
                    safe_new_p = torch.where(torch.isfinite(new_pad), new_pad, old_pad)
                else:
                    safe_new_p = new_pad
                return torch.where(cond, safe_new_p, old_pad)
        elif (
            isinstance(old_obj, (int, float))
            and not isinstance(old_obj, bool)
            and new_obj.ndim == 0
        ):
            old_t = torch.full((), old_obj, device=new_obj.device, dtype=new_obj.dtype)
            safe_new = (
                torch.where(torch.isfinite(new_obj), new_obj, old_t)
                if new_obj.is_floating_point()
                else new_obj
            )
            return torch.where(cond, safe_new, old_t)
        if new_obj.is_floating_point():
            cold = (
                torch.full_like(new_obj, float(cold_fill))
                if cold_fill is not None
                else torch.zeros_like(new_obj)
            )
            safe_new = torch.where(torch.isfinite(new_obj), new_obj, cold)
            return torch.where(cond, safe_new, cold)
        if is_int_id:
            return torch.where(cond, new_obj, torch.full_like(new_obj, sentinel_id_val))
        return torch.where(cond, new_obj, torch.zeros_like(new_obj))
    if isinstance(new_obj, dict):
        active_seen = set() if _seen is None else _seen
        obj_id = id(new_obj)
        if obj_id in active_seen:
            raise ValueError("CYCLIC_CONTAINER_FORBIDDEN: cyclic dict in _where_tree_step_gated")
        active_seen.add(obj_id)
        try:
            old_d = old_obj if isinstance(old_obj, Mapping) else {}
            is_legacy_3mem = ("B_fast" in new_obj) or ("B_med" in new_obj) or ("B_slow" in new_obj)
            has_id_key = ("asset_ids" in new_obj) or ("last_asset_ids" in new_obj)
            use_suffix = suffix_sentinel or ((not is_legacy_3mem) and has_id_key)
            return {
                k: _where_tree_step_gated(
                    ok_b,
                    v,
                    old_d.get(k),
                    id_sentinel=(id_sentinel or "asset_ids" in str(k) or str(k).endswith("_ids")),
                    suffix_sentinel=(False if isinstance(v, dict) else use_suffix),
                    cold_fill=(1e-2 if str(k) == "err_var" else None),
                    _seen=active_seen,
                )
                for k, v in new_obj.items()
            }
        finally:
            active_seen.discard(obj_id)
    if isinstance(new_obj, list):
        active_seen = set() if _seen is None else _seen
        obj_id = id(new_obj)
        if obj_id in active_seen:
            raise ValueError("CYCLIC_CONTAINER_FORBIDDEN: cyclic list in _where_tree_step_gated")
        active_seen.add(obj_id)
        try:
            old_l = old_obj if isinstance(old_obj, (list, tuple)) else []
            return [
                _where_tree_step_gated(
                    ok_b,
                    x,
                    old_l[i] if i < len(old_l) else None,
                    id_sentinel=id_sentinel,
                    suffix_sentinel=suffix_sentinel,
                    cold_fill=cold_fill,
                    _seen=active_seen,
                )
                for i, x in enumerate(new_obj)
            ]
        finally:
            active_seen.discard(obj_id)
    if isinstance(new_obj, tuple):
        active_seen = set() if _seen is None else _seen
        obj_id = id(new_obj)
        if obj_id in active_seen:
            raise ValueError("CYCLIC_CONTAINER_FORBIDDEN: cyclic tuple in _where_tree_step_gated")
        active_seen.add(obj_id)
        try:
            old_t = old_obj if isinstance(old_obj, (list, tuple)) else ()
            return tuple(
                _where_tree_step_gated(
                    ok_b,
                    x,
                    old_t[i] if i < len(old_t) else None,
                    id_sentinel=id_sentinel,
                    suffix_sentinel=suffix_sentinel,
                    cold_fill=cold_fill,
                    _seen=active_seen,
                )
                for i, x in enumerate(new_obj)
            )
        finally:
            active_seen.discard(obj_id)
    # Numeric Python scalars (e.g., `state["matured_steps"]`): roll back zero-sync via 0-D tensor!
    if isinstance(new_obj, (int, float)) and not isinstance(new_obj, bool):
        cond = ok_b.to(dtype=torch.bool).reshape(())
        if isinstance(old_obj, torch.Tensor) and old_obj.ndim == 0:
            new_t = torch.full((), new_obj, device=old_obj.device, dtype=old_obj.dtype)
            c_dev = cond.to(device=old_obj.device)
            return torch.where(c_dev, new_t, old_obj)
        if isinstance(old_obj, (int, float)) and not isinstance(old_obj, bool):
            if new_obj == old_obj:
                return old_obj
            dt = (
                torch.int64
                if isinstance(new_obj, int) and isinstance(old_obj, int)
                else torch.float32
            )
            new_t = torch.full((), new_obj, device=cond.device, dtype=dt)
            old_t = torch.full((), old_obj, device=cond.device, dtype=dt)
            return torch.where(cond, new_t, old_t)
        if old_obj is None:
            dt = torch.int64 if isinstance(new_obj, int) else torch.float32
            new_t = torch.full((), new_obj, device=cond.device, dtype=dt)
            return torch.where(cond, new_t, torch.zeros_like(new_t))
    return new_obj


def _tree_to_cpu_clone(obj: Any) -> Any:
    """Recursively copy tensors onto CPU so rollback backups allocate ZERO GPU VRAM."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device="cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _tree_to_cpu_clone(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_tree_to_cpu_clone(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_tree_to_cpu_clone(v) for v in obj)
    return copy.deepcopy(obj)


def _snapshot_optimizer_state_cpu(opt: Any) -> dict[str, Any]:
    """Snapshot an optimizer's `state_dict()` directly onto CPU with ZERO extra GPU clones."""
    eff_opt = getattr(opt, "_base_optimizer", None) or opt
    param_to_idx: dict[int, int] = {}
    packed_groups: list[dict[str, Any]] = []
    idx = 0
    for grp in eff_opt.param_groups:
        g_ids: list[int] = []
        for p in grp["params"]:
            pid = id(p)
            if pid not in param_to_idx:
                param_to_idx[pid] = idx
                idx += 1
            g_ids.append(param_to_idx[pid])
        packed_g = {k: _tree_to_cpu_clone(v) for k, v in grp.items() if k != "params"}
        packed_g["params"] = g_ids
        packed_groups.append(packed_g)
    packed_state: dict[int, Any] = {}
    for p, st_v in eff_opt.state.items():
        pid = id(p)
        if pid in param_to_idx:
            packed_state[param_to_idx[pid]] = _tree_to_cpu_clone(st_v)
    return {"state": packed_state, "param_groups": packed_groups}


def _validate_optimizer_state_dict(
    opt: Any,
    osd: Any,
    *,
    require_populated: bool,
) -> None:
    """Validate an optimizer `state_dict` strictly against the live concrete optimizer."""
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ForeachCautiousOrthoAdamW

    eff_opt = getattr(opt, "_base_optimizer", None) or opt
    if (
        not isinstance(osd, Mapping)
        or "state" not in osd
        or not isinstance(osd["state"], Mapping)
        or "param_groups" not in osd
        or not isinstance(osd["param_groups"], list)
        or len(osd["param_groups"]) != len(eff_opt.param_groups)
    ):
        raise ValueError("Missing/invalid optimizer_state_dict in checkpoint")

    pid_to_live: dict[Any, tuple[torch.Tensor, Mapping[str, Any], Mapping[str, Any], int]] = {}
    group_step_valid: list[bool] = []
    for g_idx, (sg, lg) in enumerate(zip(osd["param_groups"], eff_opt.param_groups, strict=True)):
        if not isinstance(sg, Mapping):
            raise ValueError("Invalid optimizer param_group entry in checkpoint")
        s_params = sg.get("params")
        l_params = lg.get("params")
        if not isinstance(s_params, (list, tuple)) or len(s_params) != len(l_params):
            raise ValueError("Optimizer param_group parameter count mismatch in checkpoint")
        has_valid_step_t = False
        if "_step_t" in sg and sg["_step_t"] is not None:
            st_g = sg["_step_t"]
            if isinstance(st_g, torch.Tensor):
                if st_g.numel() != 1 or not bool(torch.isfinite(st_g).all()):
                    raise ValueError("Non-finite or malformed group _step_t in checkpoint")
                has_valid_step_t = float(st_g.detach().reshape(()).item()) > 0.0
            elif isinstance(eff_opt, ForeachCautiousOrthoAdamW):
                raise ValueError(
                    "Foreach group _step_t must be a scalar Tensor in checkpoint "
                    f"(got {type(st_g).__name__})"
                )
            elif (
                isinstance(st_g, bool)
                or not isinstance(st_g, (int, float))
                or not math.isfinite(float(st_g))
            ):
                raise ValueError("Invalid group _step_t scalar in checkpoint")
            else:
                has_valid_step_t = float(st_g) > 0.0
        group_step_valid.append(has_valid_step_t)
        for pid, lp in zip(s_params, l_params, strict=True):
            if pid in pid_to_live:
                raise ValueError(f"Duplicate parameter id {pid!r} in optimizer_state_dict")
            pid_to_live[pid] = (lp, lg, sg, g_idx)

    populated_entries = 0
    populated_groups: set[int] = set()
    for pid, sv in osd["state"].items():
        if pid not in pid_to_live:
            raise ValueError(f"Orphan parameter id {pid!r} in optimizer_state_dict['state']")
        if not isinstance(sv, Mapping):
            raise ValueError(f"Non-mapping state entry for param id {pid!r}")
        if len(sv) == 0:
            continue
        populated_entries += 1
        live_p, live_grp, saved_grp, g_idx = pid_to_live[pid]
        populated_groups.add(g_idx)
        if isinstance(eff_opt, ForeachCautiousOrthoAdamW):
            req_t_keys: tuple[str, ...] = ("exp_avg", "exp_avg_sq")
            req_s_keys: tuple[str, ...] = ()
        elif isinstance(eff_opt, CautiousOrthoGradOptimizerWrapper):
            req_t_keys = ("z", "x", "exp_avg", "exp_avg_sq")
            req_s_keys = ("step", "lr_sum")
        elif isinstance(eff_opt, ScheduleFreeMuonOptimizer):
            eff_use_muon = bool(saved_grp.get("use_muon", live_grp.get("use_muon", False)))
            eff_muon_mom = float(saved_grp.get("muon_momentum", live_grp.get("muon_momentum", 0.0)))
            if eff_use_muon:
                req_t_keys = ("z", "x", "momentum_buffer") if eff_muon_mom > 0.0 else ("z", "x")
            else:
                req_t_keys = ("z", "x", "exp_avg_sq")
            req_s_keys = ("step", "weight_sum")
        elif isinstance(eff_opt, (torch.optim.Adam, torch.optim.AdamW)):
            eff_amsgrad = bool(live_grp.get("amsgrad", False)) or bool(
                saved_grp.get("amsgrad", False)
            )
            req_t_keys = (
                ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
                if eff_amsgrad
                else ("exp_avg", "exp_avg_sq")
            )
            req_s_keys = ("step",)
        else:
            req_t_keys = ()
            req_s_keys = ()

        for tk in req_t_keys:
            tv = sv.get(tk)
            if (
                not isinstance(tv, torch.Tensor)
                or not tv.is_floating_point()
                or tuple(tv.shape) != tuple(live_p.shape)
                or not bool(torch.isfinite(tv).all())
            ):
                raise ValueError(
                    f"Missing, shape-mismatched, or non-finite optimizer tensor "
                    f"{tk!r} for param {pid!r}"
                )
        for sk in req_s_keys:
            sc = sv.get(sk)
            if isinstance(sc, torch.Tensor):
                if sc.numel() != 1 or not bool(torch.isfinite(sc).all()):
                    raise ValueError(f"Invalid scalar tensor {sk!r} in optimizer state for {pid!r}")
            elif (
                isinstance(sc, bool)
                or not isinstance(sc, (int, float))
                or not math.isfinite(float(sc))
            ):
                raise ValueError(f"Missing/invalid scalar {sk!r} in optimizer state for {pid!r}")
        for ak, av in sv.items():
            if isinstance(av, torch.Tensor) and av.is_floating_point():
                if not bool(torch.isfinite(av).all()):
                    raise ValueError(f"Non-finite optimizer tensor {ak!r} for param {pid!r}")
                if ak in ("exp_avg_sq", "max_exp_avg_sq") and bool((av < 0.0).any()):
                    raise ValueError(
                        f"Negative second-moment optimizer tensor {ak!r} for param {pid!r}"
                    )

    if isinstance(eff_opt, ForeachCautiousOrthoAdamW):
        for g_idx in populated_groups:
            if not group_step_valid[g_idx]:
                raise ValueError(
                    f"Missing or non-positive Foreach group _step_t on active group {g_idx}"
                )

    if require_populated and populated_entries == 0:
        raise ValueError("Checkpoint optimizer_state_dict has empty state despite trained progress")


def _try_resume_five_family_checkpoint(
    *,
    last_ckpt_p: Path,
    record_id: str,
    cur_policy_fp: str,
    reopen_false_erank_guard: bool,
    eff_max_epochs: int,
    model: nn.Module,
    opt: Any,
    conv_ctrl: Any,
    soup: Any,
    weight_ema: Any,
    asam: Any,
    drop_gen: torch.Generator,
    defaults: dict[str, Any],
    device: torch.device | None = None,
    ignore_corrupt_checkpoint: bool = False,
    allow_unsafe_legacy_pickle: bool = False,
) -> dict[str, Any] | None:
    """Validate and atomically restore a 5-family checkpoint with ZERO GPU clone backups.

    Phase A loads on CPU (`weights_only=True` by default + `.sha256` verification) and validates
    EVERY component read-only BEFORE mutating any live object. Fails closed on corrupt/incompatible
    checkpoints (no silent `except Exception: return None`!).
    """
    if not last_ckpt_p.is_file():
        return None
    try:
        ck = _safe_torch_load(
            last_ckpt_p,
            map_location="cpu",
            verify_sha256=True,
            allow_unsafe_legacy_pickle=bool(allow_unsafe_legacy_pickle),
        )
        if not isinstance(ck, Mapping) or str(ck.get("record_id", "")) != record_id:
            raise ValueError(
                f"Checkpoint record_id mismatch in {last_ckpt_p}: "
                f"{ck.get('record_id') if isinstance(ck, Mapping) else type(ck).__name__!r} "
                f"!= {record_id!r}"
            )

        # Phase A: strict read-only validation BEFORE any backup or live mutation!
        ck_policy_fp = ck.get("stopping_policy_fingerprint")
        ck_ctrl_raw = ck.get("conv_ctrl_state")
        is_true_legacy_ckpt = ck_policy_fp is None
        allow_legacy_reopen = (
            bool(reopen_false_erank_guard)
            and is_true_legacy_ckpt
            and isinstance(ck_ctrl_raw, Mapping)
            and int(ck_ctrl_raw.get("policy_version", 1)) < 2
            and (ck_ctrl_raw.get("should_stop") is True)
            and ck_ctrl_raw.get("stop_reason") == "erank_collapse_guard"
        )
        if str(ck_policy_fp or "") != cur_policy_fp:
            if not allow_legacy_reopen:
                raise ValueError(
                    f"Checkpoint stopping_policy_fingerprint missing/mismatch: "
                    f"{ck_policy_fp!r} != {cur_policy_fp!r}"
                )

        def _check_tensor_representable(src_t: Any, dst_t: torch.Tensor, label: str) -> None:
            if not isinstance(src_t, torch.Tensor) or tuple(src_t.shape) != tuple(dst_t.shape):
                raise ValueError(f"Checkpoint tensor shape/type mismatch on {label!r}")
            if (
                src_t.is_complex() != dst_t.is_complex()
                or src_t.is_floating_point() != dst_t.is_floating_point()
                or (src_t.dtype == torch.bool) != (dst_t.dtype == torch.bool)
            ):
                raise ValueError(
                    f"Checkpoint tensor dtype family mismatch on {label!r}: "
                    f"{src_t.dtype} vs {dst_t.dtype}"
                )
            if (src_t.is_floating_point() or src_t.is_complex()) and not bool(
                torch.isfinite(src_t).all()
            ):
                raise ValueError(f"Checkpoint tensor non-finite on {label!r}")
            if dst_t.is_floating_point() and src_t.numel() > 0:
                max_abs = float(src_t.detach().abs().amax().item())
                if max_abs > float(torch.finfo(dst_t.dtype).max):
                    raise ValueError(
                        f"Checkpoint tensor overflows target dtype {dst_t.dtype} on {label!r}"
                    )

        msd = ck.get("model_state_dict")
        if not isinstance(msd, Mapping):
            raise ValueError("Missing/invalid model_state_dict in checkpoint")
        cur_msd = model.state_dict()
        if set(msd.keys()) != set(cur_msd.keys()):
            raise ValueError("Checkpoint model_state_dict keys mismatch")
        for _mk, _mv in cur_msd.items():
            if isinstance(_mv, torch.Tensor):
                _check_tensor_representable(msd[_mk], _mv, _mk)

        ck_epochs_run = int(ck.get("epochs_run", 0))
        if ck_epochs_run < 0:
            raise ValueError(f"Negative epochs_run={ck_epochs_run}")
        ck_best_val_ic = float(ck.get("best_val_ic", defaults["best_val_ic"]))
        ck_best_val_score = float(ck.get("best_val_score", defaults["best_val_score"]))
        ck_best_val_epoch = int(ck.get("best_val_epoch", defaults["best_val_epoch"]))
        ck_opt_steps_done = int(ck.get("opt_steps_done", defaults["opt_steps_done"]))
        ck_wd_step_cur = int(ck.get("wd_step_cur", defaults["wd_step_cur"]))
        ck_wd_total_steps = max(1, int(ck.get("wd_total_steps", defaults["wd_total_steps"])))
        if ck_opt_steps_done < 0 or ck_wd_step_cur < 0 or ck_best_val_epoch < 0:
            raise ValueError("Negative step/epoch counters in checkpoint")

        osd = ck.get("optimizer_state_dict")
        _validate_optimizer_state_dict(
            opt,
            osd,
            require_populated=(ck_opt_steps_done > 0 or ck_best_val_epoch > 0),
        )

        ck_best_sd = ck.get("best_sd")
        if ck_best_sd is not None:
            if ck_opt_steps_done == 0 and ck_best_val_epoch == 0:
                raise ValueError(
                    "Checkpoint contains best_sd despite opt_steps_done == 0 "
                    "and best_val_epoch == 0"
                )
            if not isinstance(ck_best_sd, Mapping) or set(ck_best_sd.keys()) != set(cur_msd.keys()):
                raise ValueError("Invalid/incomplete best_sd in checkpoint")
            for _bk, _bv in cur_msd.items():
                _check_tensor_representable(ck_best_sd[_bk], _bv, f"best_sd.{_bk}")
        elif ck_epochs_run > 0 and ck_best_val_epoch > 0:
            raise ValueError("Checkpoint missing best_sd despite best_val_epoch > 0")

        if soup is not None and ck.get("soup_state") is not None:
            if not isinstance(ck["soup_state"], Mapping):
                raise ValueError("Invalid soup_state in checkpoint")
            expected_p_shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
            FisherWeightedModelSoup.validate_state_dict(
                ck["soup_state"],
                max_snapshots=soup.max_snapshots,
                expected_param_shapes=expected_p_shapes,
            )
        if conv_ctrl is not None and ck_ctrl_raw is not None:
            if not isinstance(ck_ctrl_raw, Mapping):
                raise ValueError("Invalid conv_ctrl_state in checkpoint")
        if weight_ema is not None and ck.get("weight_ema_state") is not None:
            if not isinstance(ck["weight_ema_state"], Mapping):
                raise ValueError("Invalid weight_ema_state in checkpoint")

        # NEVER exempt a current-fingerprint checkpoint from `asam_state` / `drop_gen_state`!
        is_current_fmt_ckpt = (ck_policy_fp is not None) or (
            isinstance(ck_ctrl_raw, Mapping) and int(ck_ctrl_raw.get("policy_version", 1)) >= 2
        )
        ck_asam_sd = ck.get("asam_state")
        if asam is not None:
            if ck_asam_sd is None:
                if is_current_fmt_ckpt or not allow_legacy_reopen:
                    raise ValueError("Missing asam_state in checkpoint")
            else:
                PeriodicASAMController.validate_state_dict(ck_asam_sd)
        ck_dg_sd = ck.get("drop_gen_state")
        expected_dg_shape = tuple(drop_gen.get_state().shape)
        if ck_dg_sd is None:
            if is_current_fmt_ckpt or not allow_legacy_reopen:
                raise ValueError("Missing drop_gen_state in checkpoint")
        elif (
            not isinstance(ck_dg_sd, torch.Tensor)
            or ck_dg_sd.dtype != torch.uint8
            or tuple(ck_dg_sd.shape) != expected_dg_shape
        ):
            raise ValueError("Invalid drop_gen_state in checkpoint")

        ck_cpu_rng = ck.get("torch_cpu_rng_state")
        ck_cuda_rng = ck.get("torch_cuda_rng_state")
        ck_np_rng = ck.get("numpy_rng_state")
        ck_py_rng = ck.get("python_rng_state")
        ck_rec_state = ck.get("recurrent_state")
        ck_ov_sd = ck.get("v15_posttrain_overlay_sd")
        # Validate optional RNG & posttrain overlay states read-only BEFORE Phase B backups
        _unpacked_np_rng = _unpack_np_rng_primitive(ck_np_rng) if ck_np_rng is not None else None
        _unpacked_py_rng = _unpack_py_rng_primitive(ck_py_rng) if ck_py_rng is not None else None
        if ck_cpu_rng is not None and (
            not isinstance(ck_cpu_rng, torch.Tensor) or ck_cpu_rng.dtype != torch.uint8
        ):
            raise ValueError("Invalid torch_cpu_rng_state in checkpoint")
        if ck_cuda_rng is not None and (
            not isinstance(ck_cuda_rng, torch.Tensor) or ck_cuda_rng.dtype != torch.uint8
        ):
            raise ValueError("Invalid torch_cuda_rng_state in checkpoint")
        if ck_ov_sd is not None:
            if not isinstance(ck_ov_sd, Mapping) or not ck_ov_sd:
                raise ValueError("Invalid v15_posttrain_overlay_sd in checkpoint")
            for _ok, _ov in ck_ov_sd.items():
                if not isinstance(_ov, torch.Tensor) or (
                    _ov.is_floating_point() and not bool(torch.isfinite(_ov).all().item())
                ):
                    raise ValueError(f"Non-finite or invalid overlay tensor {_ok!r} in checkpoint")

        # Phase B: CPU-only rollback snapshots & `out_best_sd` clone (0 extra GPU bytes!)
        # BEFORE mutating any live object, then atomic commit with `BaseException` rollback.
        out_best_sd = (
            {k: v.detach().to(device="cpu", copy=True) for k, v in ck_best_sd.items()}
            if isinstance(ck_best_sd, Mapping)
            else None
        )
        _pre_model_sd = {k: v.detach().to(device="cpu", copy=True) for k, v in cur_msd.items()}
        _pre_opt_sd = _snapshot_optimizer_state_cpu(opt)
        _pre_ctrl_sd = conv_ctrl.state_dict() if conv_ctrl is not None else None
        _pre_soup_sd = _tree_to_cpu_clone(soup.state_dict()) if soup is not None else None
        _pre_ema_sd = weight_ema.state_dict(to_cpu=True) if weight_ema is not None else None
        _pre_asam_sd = copy.deepcopy(asam.state_dict()) if asam is not None else None
        _pre_drop_gen_sd = drop_gen.get_state().detach().to(device="cpu", copy=True)
        _pre_cpu_rng = torch.get_rng_state().detach().cpu().clone()
        _pre_np_rng = np.random.get_state()
        _pre_py_rng = random.getstate()
        _dev_is_cuda = device is not None and device.type == "cuda" and torch.cuda.is_available()
        _pre_cuda_rng = (
            torch.cuda.get_rng_state(device).detach().cpu().clone() if _dev_is_cuda else None
        )
        try:
            if soup is not None and isinstance(ck.get("soup_state"), Mapping):
                soup.load_state_dict(ck["soup_state"])
            if weight_ema is not None and isinstance(ck.get("weight_ema_state"), Mapping):
                weight_ema.load_state_dict(ck["weight_ema_state"])
            if conv_ctrl is not None and isinstance(ck_ctrl_raw, Mapping):
                conv_ctrl.load_state_dict(
                    ck_ctrl_raw,
                    reopen_false_erank_guard=bool(reopen_false_erank_guard),
                )
            model.load_state_dict(msd, strict=True)
            opt.load_state_dict(osd)
            if asam is not None and isinstance(ck_asam_sd, dict):
                asam.load_state_dict(ck_asam_sd)
            if isinstance(ck_dg_sd, torch.Tensor):
                drop_gen.set_state(ck_dg_sd.detach().cpu())
            if isinstance(ck_cpu_rng, torch.Tensor):
                torch.set_rng_state(ck_cpu_rng.detach().cpu())
            if _dev_is_cuda and isinstance(ck_cuda_rng, torch.Tensor):
                torch.cuda.set_rng_state(ck_cuda_rng.detach().cpu(), device)
            if _unpacked_np_rng is not None:
                np.random.set_state(_unpacked_np_rng)
            if _unpacked_py_rng is not None:
                random.setstate(_unpacked_py_rng)
            # If rung guard cleared stale warmdown (or checkpoint is still pre-warmdown),
            # restore base optimizer LRs AFTER `opt.load_state_dict` so resumed steps NEVER
            # run at a decayed warmdown LR!
            if conv_ctrl is not None and not conv_ctrl.in_warmdown:
                if getattr(conv_ctrl, "_stale_warmdown_cleared", False) or (
                    conv_ctrl.epochs_run < conv_ctrl.effective_min_epochs
                ):
                    conv_ctrl.restore_base_optimizer_hyperparams(opt)
            start_epoch_out = ck_epochs_run
            # Never re-enter training loop for a terminal checkpoint whose reopen was refused!
            if conv_ctrl is not None and conv_ctrl.should_stop:
                start_epoch_out = eff_max_epochs
            return dict(
                start_epoch_idx=start_epoch_out,
                epochs_run=ck_epochs_run,
                best_val_ic=ck_best_val_ic,
                best_val_score=ck_best_val_score,
                best_val_epoch=ck_best_val_epoch,
                opt_steps_done=ck_opt_steps_done,
                wd_step_cur=ck_wd_step_cur,
                wd_total_steps=ck_wd_total_steps,
                best_sd=out_best_sd,
                recurrent_state=ck_rec_state,
                v15_posttrain_overlay_sd=ck_ov_sd,
            )
        except BaseException as _commit_err:
            _rb_errors: list[str] = []
            for _rb_label, _rb_fn in (
                ("model", lambda: model.load_state_dict(_pre_model_sd, strict=True)),
                ("opt", lambda: opt.load_state_dict(_pre_opt_sd)),
                (
                    "conv_ctrl",
                    lambda: (
                        conv_ctrl.load_state_dict(_pre_ctrl_sd)
                        if (conv_ctrl is not None and _pre_ctrl_sd is not None)
                        else None
                    ),
                ),
                (
                    "soup",
                    lambda: (
                        soup.load_state_dict(_pre_soup_sd)
                        if (soup is not None and _pre_soup_sd is not None)
                        else None
                    ),
                ),
                (
                    "weight_ema",
                    lambda: (
                        weight_ema.load_state_dict(_pre_ema_sd)
                        if (weight_ema is not None and _pre_ema_sd is not None)
                        else None
                    ),
                ),
                (
                    "asam",
                    lambda: (
                        asam.load_state_dict(_pre_asam_sd)
                        if (asam is not None and _pre_asam_sd is not None)
                        else None
                    ),
                ),
                ("drop_gen", lambda: drop_gen.set_state(_pre_drop_gen_sd)),
                ("cpu_rng", lambda: torch.set_rng_state(_pre_cpu_rng)),
                (
                    "cuda_rng",
                    lambda: (
                        torch.cuda.set_rng_state(_pre_cuda_rng, device)
                        if (_dev_is_cuda and _pre_cuda_rng is not None)
                        else None
                    ),
                ),
                ("np_rng", lambda: np.random.set_state(_pre_np_rng)),
                ("py_rng", lambda: random.setstate(_pre_py_rng)),
            ):
                try:
                    _rb_fn()
                except BaseException as _rb_exc:
                    _rb_errors.append(f"{_rb_label}: {_rb_exc!r}")
            if _rb_errors:
                raise RuntimeError(
                    f"Atomic checkpoint rollback failed after {_commit_err!r}: {_rb_errors}"
                ) from _commit_err
            if not isinstance(_commit_err, Exception):
                raise
            if ignore_corrupt_checkpoint:
                return None
            raise RuntimeError(
                f"Corrupt or incompatible checkpoint commit on {last_ckpt_p}: {_commit_err}"
            ) from _commit_err
    except Exception as _load_err:
        if ignore_corrupt_checkpoint:
            return None
        raise RuntimeError(
            f"Fail-closed checkpoint load error on {last_ckpt_p}: {_load_err}"
        ) from _load_err


def _resolve_v15_family_id_for_spec(spec: SuperChampionSpec) -> str:
    """Resolve canonical V15 family ID ('F1'..'F5') via adapter_registry (fail-closed)."""
    from mars_titan.v15.families.adapter_registry import resolve_family_id

    if spec.kind in ("f5", "omni"):
        return "F5"
    return resolve_family_id(str(spec.family))


def _resolve_effective_posttrain_mode(
    v15_fam_id: str,
    *,
    enabled: bool,
    mode: Literal["off", "sft", "rl", "sft_rl"],
) -> Literal["off", "sft", "rl", "sft_rl"]:
    """Canonical Stage-4 policy: WorldStepperV3 RL applies strictly to F5 (incl. OMNI_5FAM)."""
    eff_mode: Literal["off", "sft", "rl", "sft_rl"] = (
        ("sft_rl" if mode == "off" else mode) if enabled else "off"
    )
    if str(v15_fam_id).strip().upper() != "F5":
        if eff_mode == "sft_rl":
            return "sft"
        if eff_mode == "rl":
            return "off"
    return eff_mode


def _restore_v15_posttrain_overlay_from_sd(
    overlay_sd: Mapping[str, Any],
    *,
    device: torch.device,
    max_abs_weight: float = 0.05,
) -> nn.Module:
    """Reconstruct and strictly load a persisted `ResidualExecutionOverlayPolicy`."""
    from mars_titan.v15.tier_b.v15_frontier_integration import ResidualExecutionOverlayPolicy

    overlay = ResidualExecutionOverlayPolicy(
        hidden_dim=32, max_delta=0.15, max_abs_weight=float(max_abs_weight)
    ).to(device=device, dtype=torch.float32)
    overlay.load_state_dict(dict(overlay_sd), strict=True)
    overlay.eval()
    return overlay


def run_super_champion_trial(
    *,
    champion_id: str,
    regime: str,
    splits: Mapping[str, Any],
    bw_profile: BlackwellProfile,
    device_str: str = "cpu",
    hidden_dim: int = 128,
    epochs: int = 6,
    seed: int = 42,
    n_trials_dsr: int = 1,
    jsonl_path: Path | None = None,
    npz_dir: Path | None = None,
    tabm_k: int = 0,
    backbone_layers: int = 0,
    memory_heads: int = 0,
    num_experts: int = 0,
    wave6a_innovations: Sequence[str] = (),
    w_tail_mono: float = 0.35,
    f5_variant_override: str | None = None,
    record_id_prefix: str = "s6",
    base_lr_override: float = 0.0,
    weight_decay_override: float = -1.0,
    mm_arm_override: str = "",
    recency_half_life: int | None = None,
    innovations_off: bool = False,
    stop_mode: Literal["adaptive_learning", "fixed"] = "fixed",
    min_epochs: int = 4,
    max_epochs: int = 60,
    patience: int = 4,
    warmdown_epochs: int = 3,
    overfit_gap_patience: int = 2,
    overfit_gap_tol: float = 0.025,
    min_erank_ratio: float = 0.0,
    min_abs_erank: float = 1.005,
    reopen_false_erank_guard: bool = False,
    enable_jepa_pretrain: bool | Literal["auto"] = False,
    jepa_min_epochs: int = 2,
    jepa_max_epochs: int = 15,
    jepa_patience: int = 3,
    enable_negative_aware: bool = False,
    enable_wave7_noise_rejection: bool = False,
    enable_interloop: bool | None = None,
    enable_conscious: bool | None = None,
    enable_gauge: bool | None = None,
    enable_apex_synthesis: bool | None = None,
    enable_10tf_fusion: bool = False,
    enable_obsessive_quant_toolkit: bool = False,
    crypto_pretrain_checkpoint: Path | str | None = None,
    enable_completedp: bool = False,
    completedp_depth_alpha: float = 1.0,
    gradient_checkpointing: bool | None = None,
    cuda_memory_fraction: float = 0.0,
    max_unified_mem_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
    interloop_k: int | None = None,
    noise_deadzone_w: float | None = None,
    w_crps: float | None = None,
    w_churn: float | None = None,
    asam_rho: float | None = None,
    gross_floor: float = HARD_GROSS_FLOOR_MIN,
    node_id: str = "",
    gpu_preload_sessions: bool = False,
    artifact_dir: Path | None = None,
    century_pretrain_pt: Path | str | None = None,
    century_pretrain_epochs: int = 2,
    v15_native_mode: bool = False,
    v15_denoise_v2: bool = False,
    v15_wave3_arch: bool = False,
    v15_trace_observability: bool = False,
    v15_trace_flush_every: int = 16,
    optimizer_mode: Literal["legacy", "muon_fp32_cwd"] = "legacy",
    loss_balancer_mode: Literal["static", "famo"] = "static",
    dfl_pcgrad_kappa: float = 0.0,
    tail_clamp_mode: Literal["legacy_050", "horizon_aware"] = "legacy_050",
    fixed_head_dim: int = 0,
    selective_activation_checkpointing: str | bool | None = "auto",
    use_wsd_bema_tail: bool = False,
    bema_rho: float = 1.0,
    bema_kappa: float = 0.5,
    bema_eta: float = 0.5,
    bema_lag_scale: float = 1.0,
    wsd_warmup_frac: float = 0.05,
    wsd_cooldown_frac: float = 0.20,
    mup_base_width: int = 0,
    v15_tierb_intelligence: bool = False,
    v15_jepa_world_warmstart: bool = False,
    v15_jepa_warmstart_epochs: int = 2,
    v15_posttrain_sft_rl: bool = False,
    v15_posttrain_mode: Literal["off", "sft", "rl", "sft_rl"] = "off",
    v15_posttrain_rl_episodes: int = 8,
    v15_blackwell_fastpath: bool = False,
    v15_auto_hpo_sizing: bool = False,
    v15_dataset_world: Literal["ds1", "ds2", "dual"] = "ds2",
    v15_expert_tied_loop: bool = False,
    v15_etblom_passes: int = 2,
    val_only_eval: bool = False,
) -> dict[str, Any]:
    """Train, validate, soup-select, evaluate, and emit canonical 20-key `.npz` for one champion."""
    if type(v15_tierb_intelligence) is not bool:
        raise TypeError(
            "v15_tierb_intelligence must be strict bool, "
            f"got {type(v15_tierb_intelligence).__name__}"
        )
    if type(v15_jepa_world_warmstart) is not bool:
        raise TypeError(
            "v15_jepa_world_warmstart must be strict bool, "
            f"got {type(v15_jepa_world_warmstart).__name__}"
        )
    if type(v15_posttrain_sft_rl) is not bool:
        raise TypeError(
            f"v15_posttrain_sft_rl must be strict bool, got {type(v15_posttrain_sft_rl).__name__}"
        )
    if v15_posttrain_mode not in ("off", "sft", "rl", "sft_rl"):
        raise ValueError(f"Invalid v15_posttrain_mode={v15_posttrain_mode!r}")
    if type(v15_blackwell_fastpath) is not bool:
        raise TypeError(
            "v15_blackwell_fastpath must be strict bool, "
            f"got {type(v15_blackwell_fastpath).__name__}"
        )
    if type(v15_auto_hpo_sizing) is not bool:
        raise TypeError(
            f"v15_auto_hpo_sizing must be strict bool, got {type(v15_auto_hpo_sizing).__name__}"
        )
    if v15_dataset_world not in ("ds1", "ds2", "dual"):
        raise ValueError(f"Invalid v15_dataset_world={v15_dataset_world!r}")
    if type(v15_expert_tied_loop) is not bool:
        raise TypeError(
            f"v15_expert_tied_loop must be strict bool, got {type(v15_expert_tied_loop).__name__}"
        )
    if type(v15_etblom_passes) is not int or v15_etblom_passes not in (2, 3):
        raise ValueError(f"v15_etblom_passes must be int 2 or 3, got {v15_etblom_passes!r}")
    if type(v15_denoise_v2) is not bool:
        raise TypeError(f"v15_denoise_v2 must be strict bool, got {type(v15_denoise_v2).__name__}")
    if type(v15_wave3_arch) is not bool:
        raise TypeError(f"v15_wave3_arch must be strict bool, got {type(v15_wave3_arch).__name__}")
    if type(v15_trace_observability) is not bool:
        raise TypeError(
            f"v15_trace_observability must be strict bool, "
            f"got {type(v15_trace_observability).__name__}"
        )
    if type(val_only_eval) is not bool:
        raise TypeError(f"val_only_eval must be strict bool, got {type(val_only_eval).__name__}")
    if optimizer_mode not in ("legacy", "muon_fp32_cwd"):
        raise ValueError(
            f"Invalid optimizer_mode={optimizer_mode!r}; expected 'legacy' or 'muon_fp32_cwd'"
        )
    if loss_balancer_mode not in ("static", "famo"):
        raise ValueError(
            f"Invalid loss_balancer_mode={loss_balancer_mode!r}; expected 'static' or 'famo'"
        )
    if tail_clamp_mode not in ("legacy_050", "horizon_aware"):
        raise ValueError(
            f"Invalid tail_clamp_mode={tail_clamp_mode!r}; expected 'legacy_050' or 'horizon_aware'"
        )
    if (
        isinstance(dfl_pcgrad_kappa, bool)
        or not math.isfinite(float(dfl_pcgrad_kappa))
        or float(dfl_pcgrad_kappa) < 0.0
    ):
        raise ValueError(f"dfl_pcgrad_kappa must be finite >= 0.0; got {dfl_pcgrad_kappa!r}")
    if (
        isinstance(max_unified_mem_gib, bool)
        or not isinstance(max_unified_mem_gib, int | float)
        or not math.isfinite(float(max_unified_mem_gib))
        or float(max_unified_mem_gib) <= 0.0
    ):
        raise ValueError(f"max_unified_mem_gib must be finite > 0.0; got {max_unified_mem_gib!r}")
    _validate_trainer_wsd_bema_args(
        use_wsd_bema_tail=use_wsd_bema_tail,
        bema_rho=bema_rho,
        bema_kappa=bema_kappa,
        bema_eta=bema_eta,
        bema_lag_scale=bema_lag_scale,
        wsd_warmup_frac=wsd_warmup_frac,
        wsd_cooldown_frac=wsd_cooldown_frac,
        mup_base_width=mup_base_width,
    )
    if not (HARD_GROSS_FLOOR_MIN <= float(gross_floor) <= 1.0):
        raise ValueError(
            f"Anti-cash-hiding violation: gross_floor={gross_floor} must be in "
            f"[{HARD_GROSS_FLOOR_MIN}, 1.0]"
        )
    from mars_titan.models.mmarrs.full_history_train import (
        _align_w_prev_ids,
        _apply_structured_modality_dropout,
        _collect_aux_losses,
        _extract_liquidity_weights,
        _promote_fp32_outputs,
        _update_spectral_buffers_post_step,
        reset_episodic_buffers,
    )
    from mars_titan.models.mmarrs.granular_heads import MMARRSMultiTaskLoss

    market = str(splits["market"])
    max_day = _assert_pre2024_and_fm8(splits, market, allow_val_only_aliases=val_only_eval)
    eff_innov_off = bool(
        innovations_off
        or os.environ.get("MARS_TITAN_INNOVATIONS_MODE", "on").strip().lower() == "off"
    )
    base_spec = resolve_champion_spec(champion_id, regime, market, innovations_off=eff_innov_off)
    if eff_innov_off:
        wave6a_innovations = ()
        tabm_k = 1
    eff_lr_ov = float(base_lr_override)
    if eff_lr_ov <= 0.0 and os.environ.get("MARS_TITAN_MANIFEST_LR", "").strip():
        eff_lr_ov = float(os.environ["MARS_TITAN_MANIFEST_LR"].strip())
    eff_wd_ov = float(weight_decay_override)
    if eff_wd_ov < 0.0 and os.environ.get("MARS_TITAN_MANIFEST_WD", "").strip():
        eff_wd_ov = float(os.environ["MARS_TITAN_MANIFEST_WD"].strip())
    eff_rhl: int | None = (
        int(recency_half_life)
        if recency_half_life is not None and int(recency_half_life) > 0
        else None
    )
    if eff_rhl is None and os.environ.get("MARS_TITAN_MANIFEST_RECENCY_HALF_LIFE", "").strip():
        _env_rhl = int(os.environ["MARS_TITAN_MANIFEST_RECENCY_HALF_LIFE"].strip())
        eff_rhl = _env_rhl if _env_rhl > 0 else None
    if eff_innov_off:
        eff_mm_ov = ""
    else:
        eff_mm_ov = str(mm_arm_override).strip()
        if not eff_mm_ov and os.environ.get("MARS_TITAN_MANIFEST_MM_ARM", "").strip():
            eff_mm_ov = os.environ["MARS_TITAN_MANIFEST_MM_ARM"].strip()

    eff_grad_ckpt = resolve_gradient_checkpointing(
        gradient_checkpointing,
        hardware_target=bw_profile.target,
        market=market,
        hidden_dim=int(hidden_dim),
    )
    _peak_asset_candidates = [
        int(splits.get("n_assets", 0) or 0),
        int(splits.get("continuous_century_max_active_assets", 0) or 0),
    ]
    for _s_probe in tuple(splits.get("train", ()) or ())[:8]:
        if isinstance(_s_probe, Mapping) and isinstance(_s_probe.get("prices"), torch.Tensor):
            _peak_asset_candidates.append(int(_s_probe["prices"].shape[0]))
    eff_sel_act_ckpt = resolve_selective_activation_checkpointing(
        selective_activation_checkpointing,
        hardware_target=bw_profile.target,
        market=market,
        hidden_dim=int(hidden_dim),
        n_assets_peak=max(_peak_asset_candidates),
        gradient_checkpointing=gradient_checkpointing,
    )
    eff_cuda_mem_frac = resolve_cuda_memory_fraction(
        cuda_memory_fraction,
        hardware_target=bw_profile.target,
        market=market,
    )
    eff_interloop_k: int | None = (
        max(1, min(3, int(interloop_k))) if interloop_k is not None else None
    )
    if eff_interloop_k is None and os.environ.get("MARS_TITAN_INTERLOOP_K", "").strip():
        eff_interloop_k = max(1, min(3, int(os.environ["MARS_TITAN_INTERLOOP_K"].strip())))

    eff_noise_dz_w: float = 0.15
    if noise_deadzone_w is not None:
        eff_noise_dz_w = max(0.0, float(noise_deadzone_w))
    elif os.environ.get("MARS_TITAN_NOISE_DEADZONE_W", "").strip():
        eff_noise_dz_w = max(0.0, float(os.environ["MARS_TITAN_NOISE_DEADZONE_W"].strip()))
    if eff_innov_off:
        eff_noise_dz_w = 0.0

    eff_w_crps_ov: float | None = float(w_crps) if w_crps is not None else None
    if eff_w_crps_ov is None and os.environ.get("MARS_TITAN_W_CRPS", "").strip():
        eff_w_crps_ov = float(os.environ["MARS_TITAN_W_CRPS"].strip())

    eff_w_churn_ov: float | None = float(w_churn) if w_churn is not None else None
    if eff_w_churn_ov is None and os.environ.get("MARS_TITAN_W_CHURN", "").strip():
        eff_w_churn_ov = float(os.environ["MARS_TITAN_W_CHURN"].strip())

    eff_asam_rho_ov: float | None = (
        None if eff_innov_off else (float(asam_rho) if asam_rho is not None else None)
    )
    if (
        not eff_innov_off
        and eff_asam_rho_ov is None
        and os.environ.get("MARS_TITAN_ASAM_RHO", "").strip()
    ):
        eff_asam_rho_ov = float(os.environ["MARS_TITAN_ASAM_RHO"].strip())

    spec_updates: dict[str, Any] = {}
    if eff_lr_ov > 0.0:
        spec_updates["base_lr"] = eff_lr_ov
    if eff_wd_ov >= 0.0:
        spec_updates["weight_decay"] = eff_wd_ov
    if eff_mm_ov:
        if eff_mm_ov not in MULTIMODAL_FRONTIER_ARMS:
            raise ValueError(
                f"Invalid mm_arm_override={eff_mm_ov!r}; expected one of {MULTIMODAL_FRONTIER_ARMS}"
            )
        spec_updates["mm_arm"] = eff_mm_ov
    if eff_interloop_k is not None:
        spec_updates["max_loops"] = int(eff_interloop_k)
    if eff_w_crps_ov is not None:
        spec_updates["w_crps"] = max(0.0, float(eff_w_crps_ov))
    if eff_w_churn_ov is not None:
        spec_updates["w_churn"] = max(0.0, float(eff_w_churn_ov))
    if eff_asam_rho_ov is not None:
        spec_updates["asam_rho"] = max(0.0, float(eff_asam_rho_ov))
        spec_updates["use_periodic_asam"] = float(eff_asam_rho_ov) > 0.0
    spec = replace(base_spec, **spec_updates) if spec_updates else base_spec
    use_cuda = device_str.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device_str if use_cuda else "cpu")
    is_cuda = dev.type == "cuda"

    bw_applied = apply_blackwell_fp32_profile(
        bw_profile,
        apply_env=True,
        device=dev,
        max_total_system_gib=float(max_unified_mem_gib),
        enforce_vram_cap=False,
    )
    if is_cuda:
        dev_idx = 0 if dev.index is None else int(dev.index)
        unified_cap_rep = enforce_unified_memory_hard_cap(
            device=dev_idx,
            max_total_system_gib=float(max_unified_mem_gib),
            requested_fraction=eff_cuda_mem_frac,
        )
        if unified_cap_rep.get("effective_fraction") is not None:
            eff_cuda_mem_frac = float(unified_cap_rep["effective_fraction"])
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    if stop_mode not in ("adaptive_learning", "fixed"):
        raise ValueError(f"Unsupported stop_mode={stop_mode!r}; expected adaptive_learning|fixed")
    use_adaptive = stop_mode == "adaptive_learning"
    eff_max_epochs = max(1, int(max_epochs)) if use_adaptive else max(1, int(epochs))
    eff_min_epochs = (
        max(1, min(int(min_epochs), eff_max_epochs)) if use_adaptive else eff_max_epochs
    )
    train_s_preview = splits["train"]
    env_jepa = os.environ.get("MARS_TITAN_ENABLE_JEPA_PRETRAIN", "").strip().lower()
    run_jepa = (
        (enable_jepa_pretrain is True)
        or (enable_jepa_pretrain == "auto" and len(train_s_preview) >= 750)
        or (env_jepa in ("1", "true", "yes"))
        or (env_jepa == "auto" and len(train_s_preview) >= 750)
    )
    run_neg_aware = False if eff_innov_off else bool(enable_negative_aware)
    run_wave7_noise = (
        False
        if eff_innov_off
        else bool(enable_wave7_noise_rejection or spec.use_extreme_noise_filter)
    )
    # Pure base F1..F5_super_champ never silently turn into interloop clones when
    # --enable-interloop is passed alongside *_interloop variants; explicit False or
    # --innovations-off disables interloop on *_interloop variants as well.
    run_interloop = (
        False if eff_innov_off else (bool(spec.use_interloop) and (enable_interloop is not False))
    )
    run_conscious = (
        False if eff_innov_off else (bool(spec.use_conscious) and (enable_conscious is not False))
    )
    run_gauge = False if eff_innov_off else (bool(spec.use_gauge) and (enable_gauge is not False))
    run_apex_synthesis = (
        False
        if eff_innov_off
        else (bool(spec.use_apex_synthesis) and (enable_apex_synthesis is not False))
    )
    run_10tf_fusion = False if eff_innov_off else bool(enable_10tf_fusion)
    run_obs_quant = False if eff_innov_off else bool(enable_obsessive_quant_toolkit)
    eff_crypto_ckpt = (
        ""
        if eff_innov_off or crypto_pretrain_checkpoint is None
        else str(crypto_pretrain_checkpoint).strip()
    )
    run_completedp = False if eff_innov_off else bool(enable_completedp)
    if (
        bool(use_wsd_bema_tail)
        and optimizer_mode != "muon_fp32_cwd"
        and (run_completedp or bool(spec.use_cautious_ortho))
    ):
        raise ValueError(
            "use_wsd_bema_tail=True requires ScheduleFreeMuonOptimizer "
            f"(got optimizer_mode={optimizer_mode!r}, run_completedp={run_completedp}, "
            f"use_cautious_ortho={bool(spec.use_cautious_ortho)} on champion_id={champion_id!r}); "
            "set optimizer_mode='muon_fp32_cwd' or disable enable_completedp/use_cautious_ortho"
        )

    # Pillar 5: Resolve dataset-derived Auto-Sizing & muP/Complete(d)P HPO BEFORE rid_obj & model
    auto_hpo_plan: Any = None
    if v15_auto_hpo_sizing:
        from mars_titan.v15.tier_b.v15_frontier_integration import (
            resolve_v15_auto_hpo_and_sizing_plan,
        )

        _tr_peek = splits["train"]
        _n_ass_p = max(
            (int(s["target_returns"].shape[0]) for s in _tr_peek if "target_returns" in s),
            default=256,
        )
        _ret_rows: list[np.ndarray] = []
        _min_c = min(
            (int(s["target_returns"].shape[0]) for s in _tr_peek[:32] if "target_returns" in s),
            default=0,
        )
        if _min_c >= 4:
            for _sr in _tr_peek[:32]:
                _yr_t = _sr.get("target_returns")
                if isinstance(_yr_t, torch.Tensor):
                    _y0_np = (
                        (_yr_t[:_min_c, 0] if _yr_t.ndim >= 2 else _yr_t[:_min_c])
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    _ret_rows.append(_y0_np)
        _ret_sample = np.stack(_ret_rows, axis=0) if len(_ret_rows) >= 4 else None
        auto_hpo_plan = resolve_v15_auto_hpo_and_sizing_plan(
            str(spec.family),
            dataset_world=v15_dataset_world,
            market=market,
            n_train_sessions=len(_tr_peek),
            n_assets_peak=_n_ass_p,
            phys_dim=int(splits.get("dims", {}).get("x_num", 64)),
            returns_panel_sample=_ret_sample,
            target_width_override=int(hidden_dim),
        )
        if base_lr_override <= 0.0:
            spec = replace(spec, base_lr=float(auto_hpo_plan.base_lr))
        if weight_decay_override < 0.0:
            spec = replace(spec, weight_decay=float(auto_hpo_plan.weight_decay))

    rid_obj: dict[str, Any] = dict(
        champion_id=champion_id,
        regime=regime,
        market=market,
        precision=bw_profile.precision,
        hidden_dim=int(hidden_dim),
        epochs=int(eff_max_epochs if use_adaptive else epochs),
        seed=int(seed),
        enrichment=str(splits.get("enrichment_mode", "D2")),
    )
    if use_adaptive:
        rid_obj["stop_mode"] = "adaptive_learning"
        rid_obj["min_epochs"] = int(eff_min_epochs)
        rid_obj["max_epochs"] = int(eff_max_epochs)
        rid_obj["patience"] = int(patience)
        rid_obj["warmdown_epochs"] = int(warmdown_epochs)
    if century_pretrain_pt is not None and str(century_pretrain_pt).strip():
        rid_obj["century_pretrain"] = True
        rid_obj["century_pretrain_epochs"] = int(century_pretrain_epochs)
    if run_jepa:
        rid_obj["enable_jepa_pretrain"] = True
    if run_neg_aware:
        rid_obj["enable_negative_aware"] = True
    if run_wave7_noise:
        rid_obj["enable_wave7_noise_rejection"] = True
    if run_interloop:
        rid_obj["enable_interloop"] = True
    if run_conscious:
        rid_obj["enable_conscious"] = True
    if run_gauge:
        rid_obj["enable_gauge"] = True
    if run_apex_synthesis:
        rid_obj["enable_apex_synthesis"] = True
    if run_10tf_fusion:
        rid_obj["enable_10tf_fusion"] = True
    if run_obs_quant:
        rid_obj["enable_obsessive_quant_toolkit"] = True
    if eff_crypto_ckpt:
        rid_obj["crypto_pretrain_ckpt"] = Path(eff_crypto_ckpt).name
    if run_completedp:
        rid_obj["enable_completedp"] = True
    if splits.get("external_multimodal_sha256"):
        rid_obj["external_multimodal_sha256"] = str(splits["external_multimodal_sha256"])[:16]
    if splits.get("master_v8_sha256"):
        rid_obj["master_v8_sha256"] = str(splits["master_v8_sha256"])[:16]
    if int(tabm_k) > 0:
        rid_obj["tabm_k"] = int(tabm_k)
    if int(backbone_layers) > 0:
        rid_obj["backbone_layers"] = int(backbone_layers)
    if int(memory_heads) > 0:
        rid_obj["memory_heads"] = int(memory_heads)
    if int(num_experts) > 0:
        rid_obj["num_experts"] = int(num_experts)
    w6a_sorted = sorted(str(x) for x in wave6a_innovations if str(x).strip())
    if w6a_sorted:
        rid_obj["wave6a"] = w6a_sorted
    if f5_variant_override:
        rid_obj["f5_variant"] = str(f5_variant_override)
    if eff_innov_off:
        rid_obj["innovations_off"] = True
    if abs(float(spec.base_lr) - float(base_spec.base_lr)) > 1e-12:
        rid_obj["base_lr"] = float(spec.base_lr)
    if abs(float(spec.weight_decay) - float(base_spec.weight_decay)) > 1e-12:
        rid_obj["weight_decay"] = float(spec.weight_decay)
    if spec.mm_arm != base_spec.mm_arm:
        rid_obj["mm_arm"] = str(spec.mm_arm)
    if eff_rhl is not None:
        rid_obj["recency_half_life"] = int(eff_rhl)
    _update_rid_obj_v15_flags(
        rid_obj,
        v15_native_mode=bool(v15_native_mode),
        optimizer_mode=str(optimizer_mode),
        loss_balancer_mode=str(loss_balancer_mode),
        dfl_pcgrad_kappa=float(dfl_pcgrad_kappa),
        tail_clamp_mode=str(tail_clamp_mode),
        fixed_head_dim=int(fixed_head_dim),
        v15_denoise_v2=bool(v15_denoise_v2),
        v15_wave3_arch=bool(v15_wave3_arch),
        use_wsd_bema_tail=bool(use_wsd_bema_tail),
        bema_rho=float(bema_rho),
        bema_kappa=float(bema_kappa),
        bema_eta=float(bema_eta),
        bema_lag_scale=float(bema_lag_scale),
        wsd_warmup_frac=float(wsd_warmup_frac),
        wsd_cooldown_frac=float(wsd_cooldown_frac),
        mup_base_width=int(mup_base_width),
        v15_tierb_intelligence=bool(v15_tierb_intelligence),
        v15_jepa_world_warmstart=bool(v15_jepa_world_warmstart),
        v15_jepa_warmstart_epochs=int(v15_jepa_warmstart_epochs),
        v15_posttrain_sft_rl=bool(v15_posttrain_sft_rl),
        v15_posttrain_mode=str(v15_posttrain_mode),
        v15_posttrain_rl_episodes=int(v15_posttrain_rl_episodes),
        v15_blackwell_fastpath=bool(v15_blackwell_fastpath),
        v15_auto_hpo_sizing=bool(v15_auto_hpo_sizing),
        v15_dataset_world=str(v15_dataset_world),
        v15_expert_tied_loop=bool(v15_expert_tied_loop),
        v15_etblom_passes=int(v15_etblom_passes),
    )
    rid_payload = json.dumps(rid_obj, sort_keys=True, separators=(",", ":"))
    rid_hash = hashlib.sha256(rid_payload.encode("utf-8")).hexdigest()[:8]
    record_id = (
        f"{record_id_prefix}__{regime}__{champion_id}__{bw_profile.precision}"
        f"__D{int(hidden_dim)}_s{int(seed)}_{rid_hash}"
    )

    model, _handles = build_super_champion_model(
        spec,
        market=market,
        dims=splits["dims"],
        hidden_dim=hidden_dim,
        seed=seed,
        is_cuda=is_cuda,
        tabm_k=int(tabm_k),
        backbone_layers=int(backbone_layers),
        memory_heads=int(memory_heads),
        num_experts=int(num_experts),
        wave6a_innovations=w6a_sorted,
        f5_variant_override=f5_variant_override,
        enable_wave7_noise_rejection=run_wave7_noise,
        enable_interloop=run_interloop,
        interloop_k=eff_interloop_k,
        enable_conscious=run_conscious,
        enable_gauge=run_gauge,
        enable_apex_synthesis=run_apex_synthesis,
        enable_10tf_fusion=run_10tf_fusion,
        enable_obsessive_quant_toolkit=run_obs_quant,
        gross_floor=float(gross_floor),
        fixed_head_dim=int(fixed_head_dim),
    )
    model = model.to(dev)
    _v15_fam_id = _resolve_v15_family_id_for_spec(spec)
    v15_bundle = build_v15_native_bundle(
        hidden_dim=int(hidden_dim),
        n_horizons=6,
        family_id=_v15_fam_id,
        device=dev,
        enabled=bool(v15_native_mode),
        enable_denoise_v2=bool(v15_denoise_v2),
        fixed_head_dim=int(fixed_head_dim),
    )
    v15_native_telemetry: dict[str, Any] = dict(
        enabled=bool(v15_native_mode),
        family_id=_v15_fam_id,
        optimizer_mode=str(optimizer_mode),
        loss_balancer_mode=str(loss_balancer_mode),
        dfl_pcgrad_kappa=float(dfl_pcgrad_kappa),
        tail_clamp_mode=str(tail_clamp_mode),
        fixed_head_dim=int(fixed_head_dim),
        v15_organs_built=sorted(v15_bundle.get("v15_organs", {}).keys()),
        v15_organs_invoked=[],
        v15_organs_invoked_steps=0,
        famo_updates=0,
        famo_weights=None,
        pcgrad_steps=0,
        fe2_revin_applied=False,
        fe2_revin_rms=None,
        fe3_qis_cov_applied=False,
        fe3_qis_cov_trace=None,
        denoise_v2_enabled=bool(v15_denoise_v2),
        denoise_v2_applied=False,
        denoise_v2_audit_sha256=None,
        denoise_v2_rms_delta=None,
        wave3_arch_enabled=bool(v15_wave3_arch),
        wave3_arch_applied=False,
        wave3_arch_invoked_steps=0,
        uhh_proper_loss_steps=0,
        raw_total_loss_fp64=None,
        trace_observability_enabled=bool(v15_trace_observability),
        trace_hub_summary=None,
    )
    if v15_native_mode:
        model._v15_native_bundle = v15_bundle  # type: ignore[attr-defined]
        model.v15_native_organs = nn.ModuleDict(v15_bundle["v15_organs"])  # type: ignore[assignment]
        _install_v15_native_organs_hook(
            model,
            v15_bundle=v15_bundle,
            market=market,
            telemetry=v15_native_telemetry,
        )
        for _hm in model.modules():
            if hasattr(_hm, "neutralize_alpha_in_forward"):
                _hm.neutralize_alpha_in_forward = True
            _fsp = getattr(_hm, "freeze_shadowed_params", None)
            if callable(_fsp):
                _fsp()
        # Wire FE-3 (devolatilized QIS cov) on matured train slices (FE-2 applied causally below)
        _tr_seq = splits.get("train", ())
        if len(_tr_seq) >= 2:
            with torch.no_grad(), blackwell_precision_context(bw_profile, device=dev):
                _fe_win = min(len(_tr_seq), 16)
                _fe_slices = [_tr_seq[i] for i in range(_fe_win)]
                _y0 = _fe_slices[0].get("target_returns")
                if isinstance(_y0, torch.Tensor) and _y0.ndim >= 1 and int(_y0.shape[0]) >= 2:
                    _ny_min = min(
                        int(s["target_returns"].shape[0])
                        for s in _fe_slices
                        if isinstance(s.get("target_returns"), torch.Tensor)
                    )
                    if _ny_min >= 2:
                        _r_cols = []
                        for _s_fe in _fe_slices:
                            _yr = _s_fe["target_returns"]
                            _y1 = _yr[:_ny_min, 0] if _yr.ndim >= 2 else _yr[:_ny_min]
                            _r_cols.append(
                                torch.nan_to_num(
                                    _y1.to(device=dev, dtype=torch.float32),
                                    nan=0.0,
                                    posinf=0.0,
                                    neginf=0.0,
                                )
                            )
                        _r_mat = torch.stack(_r_cols, dim=0)
                        _cov_out = v15_bundle["fe3_qis_cov_fn"](_r_mat)
                        _cov_t = _cov_out[0] if isinstance(_cov_out, tuple) else _cov_out
                        v15_native_telemetry["fe3_qis_cov_applied"] = True
                        v15_native_telemetry["fe3_qis_cov_trace"] = float(
                            torch.diagonal(_cov_t.detach(), dim1=-2, dim2=-1).sum().item()
                        )
    if v15_wave3_arch:
        _install_v15_wave3_arch_hook(
            model,
            family_id=_v15_fam_id,
            hidden_dim=int(hidden_dim),
            market=market,
            device=dev,
            seed=int(seed),
            telemetry=v15_native_telemetry,
        )
    # Pillar 1: Unified V15 Tier-B Intelligence Organ
    tierb_organ: Any = None
    if v15_tierb_intelligence:
        from mars_titan.v15.tier_b.v15_frontier_integration import (
            V15TierBIntelligenceConfig,
            V15TierBIntelligenceOrgan,
        )

        _in_feat_d = int(splits.get("dims", {}).get("x_num", 0))
        tierb_organ = V15TierBIntelligenceOrgan(
            V15TierBIntelligenceConfig(
                hidden_dim=int(hidden_dim),
                in_feature_dim=_in_feat_d,
                n_horizons=6,
                family_id=_v15_fam_id,
            )
        ).to(device=dev, dtype=torch.float32)
        model.v15_tierb_organ = tierb_organ
        v15_native_telemetry["tierb_intelligence_enabled"] = True
    if v15_blackwell_fastpath and is_cuda:
        from mars_titan.v15.kernels.triton_v15_blackwell_hotpath import (
            StrictIEEEFP32CUDAGraphRunner,
        )

        model._v15_eval_graph_runner = StrictIEEEFP32CUDAGraphRunner(warmup_iters=3, max_buckets=8)
        v15_native_telemetry["blackwell_cuda_graph_runner_enabled"] = True
    if auto_hpo_plan is not None:
        v15_native_telemetry["auto_hpo_sizing_plan"] = auto_hpo_plan.to_dict()
    # ET-BLoM (toggleable): Expert-Tied Block-Looped Market Reasoning for F3 / F5 MoE-loop families
    etblom_organ: Any = None
    if v15_expert_tied_loop and _v15_fam_id in ("F3", "F5"):
        from mars_titan.v15.tier_b.v15_expert_tied_block_loop import (
            ExpertTiedBlockLoopConfig,
            ExpertTiedBlockLoopOrgan,
            resolve_etblom_intermediate_layers,
        )

        _eff_total_layers = (
            int(backbone_layers)
            if int(backbone_layers) > 0
            else (int(auto_hpo_plan.recommended_depth) if auto_hpo_plan is not None else 4)
        )
        _eff_etblom_passes = 3 if int(v15_etblom_passes) == 3 else 2
        etblom_organ = ExpertTiedBlockLoopOrgan(
            ExpertTiedBlockLoopConfig(
                hidden_dim=int(hidden_dim),
                n_horizons=6,
                block_layers=resolve_etblom_intermediate_layers(_eff_total_layers),
                n_passes=_eff_etblom_passes,
                n_routed_experts=max(4, int(num_experts) if int(num_experts) > 0 else 6),
                expert_mult=1.5,
                top_k=2,
            )
        ).to(device=dev, dtype=torch.float32)
        model.v15_etblom_organ = etblom_organ
        # Also enable per-pass decoupled norms/attn inside native F3 LoopedCrossAssetTransformer
        for _sub_m in model.modules():
            if callable(getattr(_sub_m, "enable_expert_tied_block_loop", None)):
                _sub_m.enable_expert_tied_block_loop()
        v15_native_telemetry["expert_tied_block_loop"] = {
            "enabled": True,
            **etblom_organ.parameter_efficiency_summary(),
        }
    else:
        v15_native_telemetry["expert_tied_block_loop"] = {"enabled": False}
    if eff_crypto_ckpt:
        _crypto_tel = load_crypto_pretrain_backbone_fm8_isolated(
            model, eff_crypto_ckpt, target_market=market
        )
        print(
            f"[CRYPTO-PRETRAIN][{market}][{champion_id}] "
            f"src={_crypto_tel['source_market']} loaded={_crypto_tel['loaded_backbone_keys']} "
            f"isolated_heads={_crypto_tel['skipped_head_or_scaler_keys']}",
            flush=True,
        )
    _sel_explicit_off = _is_selective_activation_checkpointing_explicit_off(
        selective_activation_checkpointing
    )
    run_any_ckpt = (
        bool(gradient_checkpointing) if _sel_explicit_off else (eff_sel_act_ckpt or eff_grad_ckpt)
    )
    grad_ckpt_blocks = 0
    if run_any_ckpt:
        for _mod_c in model.modules():
            if hasattr(_mod_c, "use_gradient_checkpointing"):
                _mod_c.use_gradient_checkpointing = True
        grad_ckpt_blocks = enable_v15_selective_activation_checkpointing(model)
    neg_aux = None
    if run_neg_aware:
        from mars_titan.models.mmarrs.negative_aware_learning_sota import (
            attach_negative_aware_to_model,
        )

        neg_aux = attach_negative_aware_to_model(
            model, hidden_dim=int(hidden_dim), market=market
        ).to(dev)
    wave7_dz_mod: nn.Module | None = None
    if run_wave7_noise:
        if getattr(model, "noise_deadzone_loss", None) is not None:
            wave7_dz_mod = model.noise_deadzone_loss
        else:
            from mars_titan.models.mmarrs.extreme_noise_rejection_sota import (
                DualPolarityNoiseDeadzoneLoss,
            )

            wave7_dz_mod = DualPolarityNoiseDeadzoneLoss(
                hidden_dim=int(hidden_dim),
                market="CN" if market == "CN" else "US",
            ).to(dev)
            model.wave7_noise_deadzone_aux = wave7_dz_mod
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    train_s = splits["train"]
    val_s = splits["val"]
    cal_s = splits.get("cal") or val_s
    eval_s = splits["eval"]
    if v15_denoise_v2:
        train_s, val_s, cal_s, eval_s, _d2_info = _apply_denoise_v2_to_splits(
            train_s=train_s,
            val_s=val_s,
            cal_s=splits.get("cal"),
            eval_s=eval_s,
            family_id=_v15_fam_id,
            market=market,
        )
        v15_native_telemetry.update(_d2_info)
    if v15_native_mode:
        with torch.no_grad(), blackwell_precision_context(bw_profile, device=dev):
            train_s, val_s, cal_s, eval_s, _fe2_info = _apply_fe2_revin_to_splits(
                train_s=train_s,
                val_s=val_s,
                cal_s=None if cal_s is val_s else cal_s,
                eval_s=eval_s,
                fe2_fn=v15_bundle["fe2_revin_fn"],
                device=dev,
            )
            v15_native_telemetry.update(_fe2_info)
    pre_tr = _preload_sessions_to_dev(train_s, dev) if (gpu_preload_sessions and is_cuda) else None
    pre_va = _preload_sessions_to_dev(val_s, dev) if (gpu_preload_sessions and is_cuda) else None
    pre_ca = _preload_sessions_to_dev(cal_s, dev) if (gpu_preload_sessions and is_cuda) else None
    pre_ev = _preload_sessions_to_dev(eval_s, dev) if (gpu_preload_sessions and is_cuda) else None
    # Strictly causal train-only exponential recency weighting (mean normalized to 1.0)
    train_session_weights: list[float] | None = None
    if eff_rhl is not None and eff_rhl > 0 and len(train_s) > 1:
        _t_max = float(len(train_s) - 1)
        _ln2 = math.log(2.0)
        _raw_w = [
            math.exp(-_ln2 * (_t_max - float(i)) / float(eff_rhl)) for i in range(len(train_s))
        ]
        _w_mean = sum(_raw_w) / float(len(_raw_w))
        train_session_weights = [w / max(_w_mean, 1e-12) for w in _raw_w]
    eff_bptt = max(1, int(spec.bptt_steps))
    steps_per_epoch = max(1, math.ceil(max(1, len(train_s)) / eff_bptt))
    if use_adaptive:
        # Adaptive stopping must NOT stretch ScheduleFree warmup over max_epochs=60!
        sf_wu = max(1, int(round(0.25 * steps_per_epoch)))
    else:
        total_steps = max(1, int(epochs) * steps_per_epoch)
        sf_wu = max(1, int(round(0.05 * total_steps)))

    eff_mup_base_width = (
        int(mup_base_width)
        if int(mup_base_width) > 0
        else (
            V15_CANONICAL_MUP_BASE_WIDTH
            if (v15_native_mode or optimizer_mode == "muon_fp32_cwd")
            else 128
        )
    )
    eff_wsd_total_steps: int | None = (
        max(1, int(epochs) * steps_per_epoch)
        if (bool(use_wsd_bema_tail) and not use_adaptive)
        else None
    )
    eff_sf_wu_wsd = 0 if (bool(use_wsd_bema_tail) and eff_wsd_total_steps is not None) else sf_wu

    # AdamC / Muon-SW split WD: keep non-zero readout weight decay in V15 native / Muon modes
    # to eliminate post-epoch-15 quantile/alpha readout norm inflation (`rho = -0.9566` ECE bug).
    no_wd_roles = (
        ("input_or_embed_decay", "router_decay", "router_no_decay")
        if (v15_native_mode or optimizer_mode == "muon_fp32_cwd")
        else ("readout", "input_or_embed_decay", "router_decay", "router_no_decay")
    )
    eff_readout_lr_floor = (
        max(1.0e-4, float(spec.base_lr) * 0.15)
        if (v15_native_mode or optimizer_mode == "muon_fp32_cwd")
        else None
    )
    eff_readout_wd = (
        float(spec.weight_decay) if (v15_native_mode or optimizer_mode == "muon_fp32_cwd") else 0.0
    )
    opt: torch.optim.Optimizer
    if optimizer_mode == "muon_fp32_cwd":
        eff_depth_mu = (
            max(2, int(backbone_layers))
            if (run_completedp and int(backbone_layers) > 0)
            else (max(2, int(spec.max_loops)) if run_completedp else 2)
        )
        dur_ratio_mu = max(1.0, float(len(train_s)) / 500.0) if run_completedp else 1.0
        alpha_mu = float(completedp_depth_alpha) if run_completedp else 1.0
        opt = build_mup_modular_duality_muon_optimizer(
            model,
            base_width=eff_mup_base_width,
            width=int(hidden_dim),
            base_lr=float(spec.base_lr),
            weight_decay=float(spec.weight_decay),
            warmup_steps=sf_wu,
            v15_native_mode=bool(v15_native_mode),
            family=str(spec.family),
            base_depth=2,
            depth=eff_depth_mu,
            depth_alpha=alpha_mu,
            batch_ratio=1.0,
            duration_ratio=dur_ratio_mu,
            use_wsd_bema_tail=bool(use_wsd_bema_tail),
            bema_rho=float(bema_rho),
            bema_kappa=float(bema_kappa),
            bema_eta=float(bema_eta),
            bema_lag_scale=float(bema_lag_scale),
            wsd_total_steps=eff_wsd_total_steps,
            wsd_warmup_frac=float(wsd_warmup_frac),
            wsd_cooldown_frac=float(wsd_cooldown_frac),
            readout_lr_floor=eff_readout_lr_floor,
            readout_weight_decay=eff_readout_wd,
        )
    elif run_completedp:
        from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
            ForeachCautiousOrthoAdamW,
        )

        eff_depth = (
            max(2, int(backbone_layers))
            if int(backbone_layers) > 0
            else max(2, int(spec.max_loops))
        )
        dur_ratio = max(1.0, float(len(train_s)) / 500.0)
        opt = ForeachCautiousOrthoAdamW.from_mup(
            model,
            base_width=eff_mup_base_width,
            width=int(hidden_dim),
            base_lr=float(spec.base_lr),
            weight_decay=float(spec.weight_decay),
            router_lr_scale=1.0 / 3.0,
            warmup_steps=sf_wu,
            betas=(0.9, 0.95),
            eps=1e-10,
            use_orthograd=bool(spec.use_cautious_ortho),
            use_cautious=True,
            cautious_wd=True,
            base_depth=2,
            depth=eff_depth,
            depth_alpha=float(completedp_depth_alpha),
            batch_ratio=1.0,
            duration_ratio=dur_ratio,
            scale_wd_mup=True,
            scale_eps_mup=True,
            scale_betas_mup=True,
            geometry_strict_mup=bool(v15_native_mode),
            scale_invariant_readout=bool(v15_native_mode),
            ortho_init_f2_readback=bool(v15_native_mode and spec.family == "holographic_brain"),
        )
    elif spec.use_cautious_ortho:
        # #462 P0-1: use `.from_mup(model, ...)` so `is_orthograd_eligible()` filters
        # out readout/router/embedding 2D tensors (fixes 20/40 mis-projected params!)
        opt = CautiousOrthoGradOptimizerWrapper.from_mup(
            model,
            base_width=eff_mup_base_width,
            width=int(hidden_dim),
            base_lr=float(spec.base_lr),
            weight_decay=float(spec.weight_decay),
            router_lr_scale=1.0 / 3.0,
            warmup_steps=sf_wu,
            betas=(0.9, 0.95),
            eps=1e-10,
            use_orthograd=True,
            use_cautious=True,
            cautious_wd=True,
            apply_init=True,
            reinit_weights=False,
            geometry_strict_mup=bool(v15_native_mode),
            scale_invariant_readout=bool(v15_native_mode),
            ortho_init_f2_readback=bool(v15_native_mode and spec.family == "holographic_brain"),
        )
        for g in opt.param_groups:
            if g.get("mup_role") in no_wd_roles:
                g["weight_decay"] = 0.0
    else:
        raw_groups = apply_mup_init_and_param_groups(
            model,
            base_width=eff_mup_base_width,
            width=int(hidden_dim),
            base_lr=float(spec.base_lr),
            weight_decay=float(spec.weight_decay),
            apply_init=True,
            reinit_weights=False,
            geometry_strict_mup=bool(v15_native_mode),
            scale_invariant_readout=bool(v15_native_mode),
            ortho_init_f2_readback=bool(v15_native_mode and spec.family == "holographic_brain"),
        )
        for g in raw_groups:
            if eff_sf_wu_wsd == 0 and eff_wsd_total_steps is not None and "warmup_steps" in g:
                g["warmup_steps"] = 0
            if g.get("mup_role") in ("router_decay", "router_no_decay"):
                g["lr"] = float(g["lr"]) / 3.0
            if g.get("mup_role") in no_wd_roles:
                g["weight_decay"] = 0.0
        adamw_groups = [dict(g, use_muon=False) for g in raw_groups]
        opt = ScheduleFreeMuonOptimizer(
            adamw_groups,
            lr=float(spec.base_lr),
            betas=(0.9, 0.95),
            eps=1e-10,
            weight_decay=float(spec.weight_decay),
            warmup_steps=eff_sf_wu_wsd,
            router_lr_scale=None,
            auto_classify_tensors=False,
            use_wsd_bema_tail=bool(use_wsd_bema_tail),
            bema_rho=float(bema_rho),
            bema_kappa=float(bema_kappa),
            bema_eta=float(bema_eta),
            bema_lag_scale=float(bema_lag_scale),
            wsd_total_steps=eff_wsd_total_steps,
            wsd_warmup_frac=float(wsd_warmup_frac),
            wsd_cooldown_frac=float(wsd_cooldown_frac),
        )

    asam = (
        PeriodicASAMController(opt, rho=float(spec.asam_rho), period_k=4, eta=1e-2)
        if spec.use_periodic_asam and float(spec.asam_rho) > 0.0
        else None
    )
    _model_param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    soup = (
        FisherWeightedModelSoup(
            max_snapshots=4,
            temperature=0.02,
            offload_to_cpu=(not is_cuda or _model_param_bytes > 64 * 1024 * 1024),
        )
        if spec.use_fisher_soup
        else None
    )

    # Protect V15 coupling & router parameters on F1-F3 when v15_native_mode is active
    eff_agc_mode = (
        "exclude_f4" if (bool(v15_native_mode) and spec.agc_mode == "all") else spec.agc_mode
    )
    agc_params = _select_agc_params(model, eff_agc_mode)
    # Split global gradient clipping between trunk vs AGC-exempt readouts when v15_native_mode
    # is active: live GB10 forensic traces proved `head.alpha_head.weight` (0.06% of params)
    # held 97.5% of squared global grad norm (1.97/2.00) because readouts are AGC-exempt,
    # causing `clip_grad_norm_(model.parameters(), 2.0)` to crush the entire backbone 10x-100x!
    _clip_readout_params: list[torch.nn.Parameter] = []
    _clip_trunk_params: list[torch.nn.Parameter] = []
    if bool(v15_native_mode):
        from mars_titan.v15.tier_b.intra_family_deep_coupling import collect_v15_readout_param_ids

        _ro_ids = collect_v15_readout_param_ids(model)
        for _p in model.parameters():
            if not _p.requires_grad:
                continue
            if id(_p) in _ro_ids:
                _clip_readout_params.append(_p)
            else:
                _clip_trunk_params.append(_p)

    def _clip_model_grads_split(mod_arg: nn.Module) -> torch.Tensor:
        if bool(v15_native_mode) and _clip_trunk_params and _clip_readout_params:
            g_tr = torch.nn.utils.clip_grad_norm_(
                _clip_trunk_params, max_norm=2.0, error_if_nonfinite=False
            )
            g_ro = torch.nn.utils.clip_grad_norm_(
                _clip_readout_params, max_norm=0.5, error_if_nonfinite=False
            )
            g_tr_t = (
                g_tr.detach().to(device=dev, dtype=torch.float32)
                if isinstance(g_tr, torch.Tensor)
                else torch.full((), float(g_tr), device=dev, dtype=torch.float32)
            )
            g_ro_t = (
                g_ro.detach().to(device=dev, dtype=torch.float32)
                if isinstance(g_ro, torch.Tensor)
                else torch.full((), float(g_ro), device=dev, dtype=torch.float32)
            )
            both_fin = torch.isfinite(g_tr_t) & torch.isfinite(g_ro_t)
            return torch.where(
                both_fin,
                torch.hypot(g_tr_t, g_ro_t),
                torch.full_like(g_tr_t, float("nan")),
            )
        gn_raw = torch.nn.utils.clip_grad_norm_(
            mod_arg.parameters(), max_norm=2.0, error_if_nonfinite=False
        )
        return (
            gn_raw.detach().to(device=dev, dtype=torch.float32)
            if isinstance(gn_raw, torch.Tensor)
            else torch.full((), float(gn_raw), device=dev, dtype=torch.float32)
        )

    # Exact canonical 6-horizon grid matching DS1/DS2 & synthetic splits (`y6` at :2092/:2215)
    loss_fn = MMARRSMultiTaskLoss(
        horizons=(1, 5, 10, 21, 42, 63),
        noic_pinball_twin=False,
        use_fused_blackwell_kernels=is_cuda,
        use_gaussian_rank_targets=True,
        w_stab_downside=0.05,
        w_crps=max(float(spec.w_crps), 6.0) if bool(v15_native_mode) else float(spec.w_crps),
        w_churn=float(spec.w_churn),
        w_latent_cov=float(spec.w_latent_cov),
        w_cq_brier=0.02 if bool(v15_native_mode) else 0.0,
        w_cq_bce=0.01 if bool(v15_native_mode) else 0.0,
        w_cq_winkler=0.01 if bool(v15_native_mode) else 0.0,
        w_kurt_guard=0.01 if bool(v15_native_mode) else 0.0,
        w_gp_stf=0.20 if bool(v15_native_mode) else 0.0,
        w_fwd_inc=0.20 if bool(v15_native_mode) else 0.0,
    ).to(dev)
    famo_balancer: Any | None = None
    if loss_balancer_mode == "famo":
        if v15_bundle.get("famo") is not None:
            famo_balancer = v15_bundle["famo"]
        else:
            from mars_titan.models.mmarrs.pareto_v12_sota import FinanceFAMO

            famo_balancer = FinanceFAMO(
                n_tasks=2, device=dev, min_weight_floor=0.05, normalize_scale=True
            )
    pcgrad_project_fn: Any | None = None
    eff_pcgrad_kappa = float(dfl_pcgrad_kappa)
    if eff_pcgrad_kappa > 0.0:
        if v15_bundle.get("pcgrad_fn") is not None:
            pcgrad_project_fn = v15_bundle["pcgrad_fn"]
        else:
            from mars_titan.models.mmarrs.pareto_v12_sota import pcgrad_h_space_project

            pcgrad_project_fn = pcgrad_h_space_project
    chunk_famo_holder: list[torch.Tensor | None] = [None]
    chunk_raw_loss_holder: list[torch.Tensor | None] = [None]
    uhh_loss_fn: Any | None = None
    uhh_err_flag_buf: torch.Tensor | None = None
    if v15_native_mode:
        from mars_titan.v15.families.unified_horizon_head import compute_unified_horizon_loss

        uhh_loss_fn = compute_unified_horizon_loss
        uhh_err_flag_buf = torch.zeros((), device=dev, dtype=torch.int32)
    use_tail_mono = ("W6_tail_mono_loss" in w6a_sorted) or (spec.kind == "f5")
    tail_mono_fn = (
        TailMonotonicRankLoss(min_std_gate=1e-3 if v15_native_mode else 0.0).to(dev)
        if use_tail_mono
        else None
    )
    featurizer = (
        MissingnessResilientFeaturizer().eval()
        if str(splits.get("enrichment_mode", "D2")) != "D0"
        else None
    )
    # Pillar 1b: Strictly Mode-A Market-Physics JEPA warm-start on train_s ONLY (after featurizer)
    if v15_jepa_world_warmstart and len(train_s) >= 4:
        from mars_titan.v15.tier_b.v15_frontier_integration import (
            run_v15_market_physics_jepa_warmstart,
        )

        def _jepa_hidden_fn(
            sess_raw: Mapping[str, Any],
            _m: nn.Module = model,
            _feat: Any = featurizer,
        ) -> torch.Tensor:
            b_d = _normalize_dev_batch(
                {
                    k: (v.to(device=dev) if isinstance(v, torch.Tensor) else v)
                    for k, v in sess_raw.items()
                    if k
                    not in ("target_valid_mask", "target_returns", "_loss_tv_row", "_loss_hm_2d")
                }
            )
            if _feat is not None:
                b_d = featurize_batch_preserving_slot_masks(_feat, b_d)
            with blackwell_precision_context(bw_profile, device=dev):
                out_j = _forward_model(_m, b_d, None)
            fh_j = out_j.get("final_hidden")
            if isinstance(fh_j, torch.Tensor):
                return fh_j
            a_j = out_j.get("alpha")
            if not isinstance(a_j, torch.Tensor):
                raise RuntimeError("JEPA warmstart forward output missing tensor 'alpha'")
            return a_j

        _jepa_ws = run_v15_market_physics_jepa_warmstart(
            model,
            train_s,
            forward_hidden_fn=_jepa_hidden_fn,
            device=dev,
            epochs=max(1, int(v15_jepa_warmstart_epochs)),
            lr=min(float(spec.base_lr), 3e-4),
            weight_decay=max(float(spec.weight_decay), 1e-4),
        )
        v15_native_telemetry["jepa_world_warmstart"] = _jepa_ws
    jepa_telemetry: dict[str, Any] = dict(
        pretrain_epochs_run=0,
        jepa_stop_reason=None,
        jepa_best_epoch=0,
        jepa_final_erank=0.0,
        jepa_final_val_loss=None,
        jepa_weights_transferred=0,
    )
    century_telemetry: dict[str, Any] = {}
    if century_pretrain_pt is not None and str(century_pretrain_pt).strip():
        from mars_titan.models.mmarrs.century_pretraining_v10 import (
            run_century_stage1_pretraining,
        )

        century_telemetry = run_century_stage1_pretraining(
            model,
            century_pt_path=century_pretrain_pt,
            market=market,
            dims=splits["dims"],
            dev=dev,
            forward_fn=_forward_model,
            reset_state_fn=reset_episodic_buffers,
            epochs=int(century_pretrain_epochs),
            seed=int(seed),
        )
        print(
            f"[CENTURY-PRETRAIN][{market}][{champion_id}] "
            f"sessions={century_telemetry.get('century_sessions_used', 0)} "
            f"range={century_telemetry.get('century_min_date')}.."
            f"{century_telemetry.get('century_max_date')} "
            f"ic={century_telemetry.get('century_mean_ic')} "
            f"wall={century_telemetry.get('wall_s')}s",
            flush=True,
        )
    if run_jepa:
        jepa_telemetry = _run_causal_jepa_pretraining(
            model,
            train_s=train_s,
            val_s=val_s,
            dims=splits["dims"],
            hidden_dim=int(hidden_dim),
            dev=dev,
            bw_profile=bw_profile,
            featurizer=featurizer,
            seed=int(seed),
            min_epochs=int(jepa_min_epochs),
            max_epochs=int(jepa_max_epochs),
            patience=int(jepa_patience),
        )

    rank_probe = HiddenRankFloorRegularizer(w_var=0.0, w_cov=0.0).to(dev)
    conv_ctrl = (
        AdaptiveLearningConvergenceController(
            AdaptiveConvergenceConfig(
                min_epochs=eff_min_epochs,
                max_epochs=eff_max_epochs,
                patience=max(1, int(patience)),
                warmdown_epochs=max(0, int(warmdown_epochs)),
                overfit_gap_patience=max(1, int(overfit_gap_patience)),
                overfit_gap_tol=float(overfit_gap_tol),
                min_erank_ratio=float(min_erank_ratio),
                min_abs_erank=float(min_abs_erank),
            ),
            optimizer=opt,
        )
        if use_adaptive
        else None
    )
    weight_ema = (
        CausalWeightEMA(
            model,
            decay=0.99,
            mode="hybrid_wsd_swa",
            swa_start_step=10**9,
            use_warmup_decay=True,
        )
        if use_adaptive
        else None
    )
    drop_gen = torch.Generator(device=dev).manual_seed(int(seed) + 999)

    def _detach_tree(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.detach().clone()
        if isinstance(obj, dict):
            return {k: _detach_tree(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_detach_tree(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(_detach_tree(x) for x in obj)
        return obj

    grpo_loto_steps = 0
    cm_align_steps = 0
    neg_aware_steps = 0
    wave7_noise_steps = 0
    interloop_steps = 0
    conscious_steps = 0
    gauge_steps = 0

    def _run_chunk(
        chunk_batches: list[dict[str, torch.Tensor]],
        st_init: Any,
        wp_init: torch.Tensor | None,
        wp_ids_init: torch.Tensor | None,
        pa_u_init: torch.Tensor | None,
        pa_ids_init: torch.Tensor | None,
        chunk_weights: list[float] | None = None,
        *,
        mod: nn.Module = model,
        lfn: nn.Module = loss_fn,
        rprobe: nn.Module = rank_probe,
        collect_metrics: bool = True,
    ) -> tuple[
        torch.Tensor,
        Any,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        nonlocal grpo_loto_steps, cm_align_steps, neg_aware_steps
        nonlocal wave7_noise_steps, interloop_steps, conscious_steps, gauge_steps
        st_cur = st_init
        wp_cur = wp_init
        wp_ids_cur = wp_ids_init
        pa_u_cur = pa_u_init
        pa_ids_cur = pa_ids_init
        tot_loss: torch.Tensor | None = None
        raw_tot_loss_f64 = torch.zeros((), device=dev, dtype=torch.float64)
        ic_sum_t = torch.zeros((), device=dev, dtype=torch.float32)
        ic_cnt_t = torch.zeros((), device=dev, dtype=torch.float32)
        er_sum_t = torch.zeros((), device=dev, dtype=torch.float32)
        er_cnt_t = torch.zeros((), device=dev, dtype=torch.float32)
        n_c = len(chunk_batches)

        for idx_c, b_in in enumerate(chunk_batches):
            y_ret = b_in["target_returns"]
            cur_ids = b_in.get("asset_ids")
            wp_al = _align_w_prev_ids(cur_ids, wp_ids_cur, wp_cur, y_ret.shape[0])
            # P0-1: strip target_valid_mask & per-asset 2-D mask before _forward_model()!
            tv_row_in = b_in.get("_loss_tv_row")
            hm_2d_in = b_in.get("_loss_hm_2d")
            y_f = y_ret.float()
            tv_row = (
                tv_row_in.to(device=dev, dtype=torch.bool)
                if isinstance(tv_row_in, torch.Tensor)
                else (torch.isfinite(y_f[:, 0]) if y_f.ndim == 2 else torch.isfinite(y_f))
            )
            if y_f.ndim == 2:
                cell_ok = torch.isfinite(y_f) & tv_row.unsqueeze(-1)
                if isinstance(hm_2d_in, torch.Tensor) and hm_2d_in.shape == y_f.shape:
                    cell_ok = cell_ok & (hm_2d_in.to(device=dev) > 0.5)
            else:
                cell_ok = torch.isfinite(y_f) & tv_row
            y_train = torch.where(
                cell_ok,
                _clamp_training_returns(y_f, tail_clamp_mode=tail_clamp_mode),
                torch.full_like(y_f, float("nan")),
            )
            b_step = {
                k: v
                for k, v in b_in.items()
                if k not in ("target_valid_mask", "_loss_tv_row", "_loss_hm_2d")
            }
            # Mask invalid target_valid_mask cells as NaN for internal training-only aux losses too
            b_step["target_returns"] = y_train
            if wp_al is not None:
                b_step["w_prev"] = wp_al.detach()

            with blackwell_precision_context(bw_profile, device=dev):
                o_step = _forward_model(mod, b_step, st_cur)

            with torch.amp.autocast(device_type=dev.type, enabled=False):
                _scoring_hm_1d = (
                    cell_ok.any(dim=0).to(dtype=torch.float32)
                    if cell_ok.ndim == 2
                    else b_step["horizon_mask"]
                )
                aux = _collect_aux_losses(o_step, mod, y_train, horizon_mask=_scoring_hm_1d)
                # Pillar 1: Tier-B Organ + 0-ULP RankIC-invariant OrthogonalFM8DriftHead
                if tierb_organ is not None:
                    _fh_tb = o_step.get("final_hidden")
                    _al_tb = o_step.get("alpha")
                    if isinstance(_fh_tb, torch.Tensor) and _fh_tb.ndim == 2:
                        _raw_f_tb = b_step.get("x_num")
                        _fm8_tb = _resolve_session_fm8_tensor(b_step, int(_fh_tb.shape[0]))
                        _fh_enr, _tb_h_aux = tierb_organ.enrich_hidden(
                            _fh_tb.float(),
                            raw_features=_raw_f_tb if isinstance(_raw_f_tb, torch.Tensor) else None,
                            fm8_partition_id=_fm8_tb,
                            valid_mask=tv_row,
                        )
                        o_step["final_hidden"] = _fh_enr
                        aux.update(_tb_h_aux)
                        if isinstance(_al_tb, torch.Tensor) and _al_tb.ndim == 2:
                            _al_ref_tb = tierb_organ.refine_alpha(
                                _al_tb.float(), _fh_tb.float(), _fh_enr
                            )
                            o_step["alpha"] = _al_ref_tb
                            _pred_mu_tb, _tb_d_aux = tierb_organ.compute_orthogonal_drift_and_aux(
                                _fh_enr,
                                _al_ref_tb,
                                y_train,
                                valid_mask=tv_row,
                                fm8_p_safe=_fm8_tb,
                                fm8_valid_p=tv_row if _fm8_tb is not None else None,
                                horizon_mask=b_step["horizon_mask"].float(),
                            )
                            o_step["pred_return"] = _pred_mu_tb
                            aux.update(_tb_d_aux)
                # ET-BLoM (toggleable): Expert-Tied Block-Looped Market Reasoning on F3 / F5
                if etblom_organ is not None:
                    _fh_et = o_step.get("final_hidden")
                    _al_et = o_step.get("alpha")
                    if isinstance(_fh_et, torch.Tensor) and _fh_et.ndim == 2:
                        _fm8_et = _resolve_session_fm8_tensor(b_step, int(_fh_et.shape[0]))
                        _fh_et_out, _et_aux = etblom_organ(
                            _fh_et.float(), fm8_partition_id=_fm8_et, valid_mask=tv_row
                        )
                        o_step["final_hidden"] = _fh_et_out
                        aux.update(_et_aux)
                        if isinstance(_al_et, torch.Tensor) and _al_et.ndim == 2:
                            o_step["alpha"] = etblom_organ.refine_alpha(
                                _al_et.float(), _fh_et.float(), _fh_et_out
                            )
                # CE-5a: Wire strictly proper UnifiedHorizonHead loss (CRPS_mix + Pinball +
                # Telescoping + RuinBCE + RuinRecovery + AbstainBCE) into training step so
                # UnifiedHorizonHead (including ruin_head & abstain_head) receives live gradient!
                uhh_step_out = o_step.get("v15_unified_horizon_out")
                if (
                    uhh_loss_fn is not None
                    and uhh_step_out is not None
                    and hasattr(uhh_step_out, "quantiles_log")
                    and isinstance(uhh_step_out.quantiles_log, torch.Tensor)
                    and uhh_step_out.quantiles_log.ndim == 3
                ):
                    n_u = int(uhh_step_out.quantiles_log.shape[0])
                    h_u = int(uhh_step_out.quantiles_log.shape[1])
                    if y_train.ndim == 2 and int(y_train.shape[0]) == n_u:
                        uhh_tgt = torch.zeros((n_u, h_u), device=dev, dtype=torch.float32)
                        uhh_m = torch.zeros((n_u, h_u), device=dev, dtype=torch.bool)
                        hm_st = b_step["horizon_mask"]
                        hm_2d = (
                            (hm_st > 0.5).unsqueeze(0).expand(n_u, -1)
                            if hm_st.ndim == 1
                            else (hm_st > 0.5)
                        )
                        if h_u == 10 and int(y_train.shape[1]) >= 6:
                            _u_pairs: tuple[tuple[int, int], ...] = ((0, 4), (1, 6), (3, 7), (5, 8))
                        elif h_u == 12 and int(y_train.shape[1]) >= 6:
                            _u_pairs = ((0, 6), (1, 8), (3, 9), (5, 10))
                        else:
                            _u_pairs = tuple(
                                (ci, ci) for ci in range(min(h_u, int(y_train.shape[1])))
                            )
                        for src_c, dst_c in _u_pairs:
                            if src_c < int(hm_2d.shape[1]) and dst_c < h_u:
                                m_col = hm_2d[:, src_c] & torch.isfinite(y_train[:, src_c])
                                uhh_m[:, dst_c] = m_col
                                uhh_tgt[:, dst_c] = torch.where(
                                    m_col,
                                    y_train[:, src_c],
                                    torch.zeros_like(y_train[:, src_c]),
                                )
                        if uhh_err_flag_buf is not None:
                            uhh_err_flag_buf.zero_()
                        uhh_brk = uhh_loss_fn(
                            uhh_step_out,
                            target_simple=uhh_tgt,
                            mask_valid=uhh_m,
                            w_pinball=0.0,
                            w_telescoping=0.25 if len(_u_pairs) >= 2 else 0.0,
                            use_fused_kernel=(dev.type == "cuda"),
                            check_finite=False,
                            out_err_flag=uhh_err_flag_buf,
                        )
                        aux["v15_uhh_proper_loss"] = 0.25 * uhh_brk.total_loss.to(
                            dtype=torch.float32
                        )
                        v15_native_telemetry["uhh_proper_loss_steps"] = (
                            int(v15_native_telemetry.get("uhh_proper_loss_steps", 0)) + 1
                        )
                if trace_hub is not None and trace_hub.enabled:
                    from mars_titan.v15.tier_b.v15_observability_traces import (
                        BIT_NAN_ALPHA,
                        BIT_NAN_QUANTILE,
                        BIT_QUANTILE_CROSSING,
                    )

                    a_tr = o_step.get("alpha")
                    if isinstance(a_tr, torch.Tensor):
                        nf_a = (~torch.isfinite(a_tr.detach())) & tv_row.unsqueeze(-1)
                        trace_hub.record_fault_bit_nosync(BIT_NAN_ALPHA, nf_a)
                    q_tr = o_step.get("quantiles")
                    if isinstance(q_tr, torch.Tensor) and q_tr.ndim >= 2:
                        nf_q = ~torch.isfinite(q_tr.detach())
                        trace_hub.record_fault_bit_nosync(BIT_NAN_QUANTILE, nf_q)
                        if int(q_tr.shape[-1]) >= 2:
                            qc_q = q_tr.detach()[..., 1:] < q_tr.detach()[..., :-1]
                            trace_hub.record_fault_bit_nosync(BIT_QUANTILE_CROSSING, qc_q)
                    fm8_tr = _resolve_session_fm8_tensor(b_step, int(y_ret.shape[0]))
                    mm_tr = b_step.get("modality_mask")
                    era_tr = (
                        mm_tr.detach().reshape(-1)
                        if isinstance(mm_tr, torch.Tensor)
                        and mm_tr.dtype in _SIGNED_TORCH_INT_DTYPES
                        else None
                    )
                    trace_hub.record_fm8_and_era_nosync(
                        fm8_ids=fm8_tr,
                        era_tags=era_tr,
                    )
                cm_l = o_step.get("cm_align_loss")
                if isinstance(cm_l, torch.Tensor):
                    aux["cm_align"] = cm_l.float()
                    if cm_l.requires_grad:
                        cm_align_steps += 1
                for z_k in ("router_z_loss", "arsenal32_router_z_loss"):
                    rz_l = o_step.get(z_k)
                    if isinstance(rz_l, torch.Tensor):
                        aux[z_k] = rz_l.float()
                for ortho_k in ("f5_ortho_loss", "wave6_f3_ortho_loss", "holonic_loss"):
                    ol_t = o_step.get(ortho_k)
                    if isinstance(ol_t, torch.Tensor):
                        aux[ortho_k] = 0.05 * ol_t.float()
                ap_aux = o_step.get("apex_aux_loss")
                if isinstance(ap_aux, torch.Tensor):
                    aux["apex_aux"] = 0.25 * ap_aux.float()
                else:
                    il_aux = o_step.get("interloop_aux_loss")
                    if isinstance(il_aux, torch.Tensor):
                        aux["interloop_aux"] = 0.25 * il_aux.float()
                        interloop_steps += 1
                con_aux = o_step.get("consciousness_aux_loss")
                if isinstance(con_aux, torch.Tensor):
                    aux["consciousness_aux"] = 0.20 * con_aux.float()
                    conscious_steps += 1
                gau_aux = o_step.get("gauge_aux_loss")
                if isinstance(gau_aux, torch.Tensor):
                    aux["gauge_aux"] = 0.25 * gau_aux.float()
                    gauge_steps += 1
                if tail_mono_fn is not None and isinstance(o_step.get("alpha"), torch.Tensor):
                    tm_res = tail_mono_fn(
                        o_step["alpha"].float(),
                        y_train,
                        epistemic_logvar=(
                            o_step["epistemic_logvar"].float()
                            if isinstance(o_step.get("epistemic_logvar"), torch.Tensor)
                            else None
                        ),
                    )
                    aux["wave6_tail_mono"] = float(w_tail_mono) * tm_res["total"].float()
                base_cfg = getattr(mod, "config", None)
                w_ortho = float(getattr(base_cfg, "w_mem_ortho", 0.0))
                if w_ortho <= 0.0 and hasattr(mod, "core"):
                    w_ortho = float(getattr(getattr(mod.core, "config", None), "w_mem_ortho", 0.0))
                if w_ortho > 0.0 and isinstance(o_step.get("mem_ortho_loss"), torch.Tensor):
                    aux["mem_ortho"] = w_ortho * o_step["mem_ortho_loss"].float()

                liq_w = _compute_liqw3(b_step)
                if liq_w is None:
                    liq_w = _extract_liquidity_weights(b_step)
                if spec.use_grpo_loto_loss:
                    loto_l = compute_grpo_loto_router_loss(
                        o_step,
                        y_train[:, 0],
                        exposures=b_step["exposures"].float(),
                        liquidity_weights=liq_w,
                    )
                    aux["grpo_loto"] = float(spec.w_grpo_loto) * loto_l.float()
                    if isinstance(o_step.get("grpo_router_cache"), Mapping):
                        grpo_loto_steps += 1
                if neg_aux is not None and isinstance(o_step.get("alpha"), torch.Tensor):
                    pa_aligned = _align_w_prev_ids(
                        cur_ids,
                        pa_ids_cur,
                        pa_u_cur[:, 0]
                        if isinstance(pa_u_cur, torch.Tensor) and pa_u_cur.ndim == 2
                        else pa_u_cur,
                        y_ret.shape[0],
                    )
                    na_l = neg_aux.compute_training_loss(
                        o_step,
                        y_ret=y_train,
                        realized_vol=b_step.get("realized_vol"),
                        adv_usd=b_step.get("adv_usd"),
                        prev_alpha=pa_aligned,
                        modality_present=b_step.get("modality_present"),
                    )
                    aux["negative_aware"] = na_l["total"].float()
                    neg_aware_steps += 1
                if run_wave7_noise:
                    en_aux = o_step.get("extreme_noise_aux_loss")
                    if isinstance(en_aux, torch.Tensor):
                        aux["wave7_vib_ortho"] = 0.05 * en_aux.float()
                    if wave7_dz_mod is not None and isinstance(o_step.get("alpha"), torch.Tensor):
                        fh_w7 = o_step.get("final_hidden")
                        dz_l = wave7_dz_mod(
                            o_step["alpha"].float(),
                            y_train,
                            h=fh_w7.float() if isinstance(fh_w7, torch.Tensor) else None,
                            realized_vol=b_step.get("realized_vol"),
                            adv_usd=b_step.get("adv_usd"),
                            z_noise_energy=o_step.get("z_noise_energy"),
                            modality_present=b_step.get(
                                "modality_mask", b_step.get("modality_present")
                            ),
                            noise_logits=o_step.get("noise_zone_logits"),
                            p_noise=o_step.get("p_noise"),
                        )
                        aux["wave7_noise_deadzone"] = float(eff_noise_dz_w) * dz_l["total"].float()
                        wave7_noise_steps += 1

                raw_steps = o_step.get("loop_outputs") or o_step.get("cycle_outputs") or [o_step]
                step_outs = _promote_fp32_outputs(raw_steps)
                en_d = o_step.get("energy")
                en_t = (
                    en_d.get("total").float()
                    if isinstance(en_d, dict) and isinstance(en_d.get("total"), torch.Tensor)
                    else None
                )
                fh_raw = o_step.get("final_hidden")
                fh_t = fh_raw.float() if isinstance(fh_raw, torch.Tensor) else None
                step_targets: dict[str, torch.Tensor] = dict(returns=y_train)
                rv_step = b_step.get("realized_vol")
                if isinstance(rv_step, torch.Tensor):
                    step_targets["vol"] = rv_step.float()
                ld = lfn(
                    step_outputs=step_outs,
                    targets=step_targets,
                    exposures=b_step["exposures"].float(),
                    energy_total=en_t,
                    w_prev=wp_al.float() if wp_al is not None else None,
                    horizon_mask=b_step["horizon_mask"].float(),
                    aux_losses=aux if aux else None,
                    liquidity_weights=liq_w,
                    final_hidden=fh_t,
                    prev_alpha_u=pa_u_cur if float(spec.w_churn) > 0.0 else None,
                    cur_asset_ids=cur_ids if float(spec.w_churn) > 0.0 else None,
                    prev_asset_ids=pa_ids_cur if float(spec.w_churn) > 0.0 else None,
                )
            # Use exact loop-weighted `crps_deep` + proper distributional terms (`cq_twc`,
            # `v15_uhh_proper_loss`) so `dfl_group = total - crps_group` has ZERO negative-CRPS
            # gradient leakage across multi-loop deep supervision (`F1..F5`).
            crps_raw = ld.get("crps_deep", ld.get("crps"))
            if isinstance(crps_raw, torch.Tensor):
                crps_group = (float(getattr(lfn, "w_crps", spec.w_crps)) * crps_raw).float()
                cq_t = ld.get("cq_twc")
                if isinstance(cq_t, torch.Tensor):
                    crps_group = crps_group + cq_t.float()
                uhh_aux_t = aux.get("v15_uhh_proper_loss")
                if isinstance(uhh_aux_t, torch.Tensor):
                    crps_group = crps_group + uhh_aux_t.float()
                dfl_group = (ld["total"].float() - crps_group).float()
            else:
                crps_group = 0.5 * ld["total"].float()
                dfl_group = ld["total"].float() - crps_group
            famo_eff_w: torch.Tensor | None = None
            if famo_balancer is not None:
                task_vec = torch.stack([crps_group, dfl_group])
                s_loss = famo_balancer.combine_losses(task_vec)
                if hasattr(famo_balancer, "effective_weights"):
                    famo_eff_w = famo_balancer.effective_weights(task_vec)
                tv_det = task_vec.detach()
                if idx_c == 0 or chunk_famo_holder[0] is None:
                    chunk_famo_holder[0] = tv_det
                else:
                    chunk_famo_holder[0] = chunk_famo_holder[0] + tv_det
            else:
                s_loss = ld["total"]
            if (
                pcgrad_project_fn is not None
                and fh_t is not None
                and fh_t.requires_grad
                and torch.is_grad_enabled()
            ):
                g_c_opt = torch.autograd.grad(
                    crps_group, fh_t, retain_graph=True, allow_unused=True
                )[0]
                g_d_opt = torch.autograd.grad(
                    dfl_group, fh_t, retain_graph=True, allow_unused=True
                )[0]
                if g_c_opt is not None and g_d_opt is not None:
                    g_c_d = g_c_opt.detach()
                    g_d_d = g_d_opt.detach()
                    # Unified FAMO + PCGrad via exact analytical chain rule (0 3rd autograd pass):
                    # backbone and heads share identical task weights `(w_c, w_d)`.
                    if famo_eff_w is not None:
                        w_c_eff = famo_eff_w[0].to(dtype=g_c_d.dtype)
                        w_d_eff = famo_eff_w[1].to(dtype=g_d_d.dtype)
                        g_c_w = w_c_eff * g_c_d
                        g_d_w = w_d_eff * g_d_d
                        g_proj = pcgrad_project_fn(
                            g_c_w, g_d_w, gamma_dfl=1.0, kappa=eff_pcgrad_kappa
                        ).detach()
                        g_base = g_c_w + g_d_w
                    else:
                        g_proj = pcgrad_project_fn(
                            g_c_d, g_d_d, gamma_dfl=1.0, kappa=eff_pcgrad_kappa
                        ).detach()
                        g_base = g_c_d + g_d_d
                    g_delta = (g_proj - g_base).detach()
                    # Zero-forward-shift straight-through gradient replacement on final_hidden
                    s_loss = s_loss + ((fh_t - fh_t.detach()) * g_delta).sum()
                    v15_native_telemetry["pcgrad_steps"] = (
                        int(v15_native_telemetry["pcgrad_steps"]) + 1
                    )
            raw_step_f64 = ld["total"].detach().to(dtype=torch.float64)
            if chunk_weights is not None:
                s_loss = s_loss * float(chunk_weights[idx_c])
                raw_step_f64 = raw_step_f64 * float(chunk_weights[idx_c])
            tot_loss = s_loss if tot_loss is None else (tot_loss + s_loss)
            raw_tot_loss_f64 = raw_tot_loss_f64 + raw_step_f64
            if collect_metrics:
                with torch.no_grad():
                    a_det_m = o_step.get("alpha")
                    if isinstance(a_det_m, torch.Tensor):
                        p0_m = a_det_m.detach().float()
                        p0_1d = p0_m[:, 0] if p0_m.ndim == 2 else p0_m.reshape(-1)
                        ic_v, act_v = _cross_sectional_rank_ic_tensor(
                            p0_1d.unsqueeze(0),
                            y_ret[:, 0].detach().float().unsqueeze(0),
                            valid_mask=tv_row.unsqueeze(0),
                        )
                        act_f = act_v.to(dtype=torch.float32).sum()
                        ic_sum_t = ic_sum_t + (ic_v * act_v.to(dtype=torch.float32)).sum()
                        ic_cnt_t = ic_cnt_t + act_f
                    if fh_t is not None and fh_t.ndim >= 2 and int(fh_t.shape[0]) >= 4:
                        rp_out = rprobe(fh_t.detach(), rank_only=True)
                        er_v = rp_out["participation_rank"]
                        er_ok = (
                            torch.isfinite(er_v) & (er_v >= 0.0) & (rp_out["active_rows"] >= 4.0)
                        )
                        er_sum_t = er_sum_t + torch.where(er_ok, er_v, torch.zeros_like(er_v))
                        er_cnt_t = er_cnt_t + er_ok.to(dtype=torch.float32)
            wp_cur = ld["portfolio_weights"]
            wp_ids_cur = cur_ids.detach() if cur_ids is not None else None
            if float(spec.w_churn) > 0.0 or neg_aux is not None:
                cu = (
                    o_step.get("alpha_u")
                    if isinstance(o_step.get("alpha_u"), torch.Tensor)
                    else o_step.get("alpha")
                )
                pa_u_cur = cu.detach().float() if isinstance(cu, torch.Tensor) else None
                pa_ids_cur = cur_ids.detach() if cur_ids is not None else None
            is_last = idx_c + 1 == n_c
            st_cur = _step_model_matured(
                mod, o_step, batch=b_step, y_ret=y_train, keep_grad=not is_last
            )

        if not (tot_loss is not None):
            raise RuntimeError("Invariant violation: tot_loss is not None")
        if famo_balancer is not None and chunk_famo_holder[0] is not None:
            chunk_famo_holder[0] = chunk_famo_holder[0] / float(max(n_c, 1))
        chunk_raw_loss_holder[0] = raw_tot_loss_f64 / float(max(n_c, 1))
        return (
            tot_loss / float(max(n_c, 1)),
            st_cur,
            wp_cur,
            wp_ids_cur,
            pa_u_cur,
            pa_ids_cur,
            ic_sum_t,
            ic_cnt_t,
            er_sum_t,
            er_cnt_t,
        )

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    best_val_ic = -1e9
    best_val_score = float("-inf")
    best_val_epoch = 0
    epochs_run = 0
    peak_train_val_gap_fixed = 0.0
    final_train_val_gap_fixed = 0.0
    best_sd: dict[str, torch.Tensor] | None = None
    sessions_seen = 0
    opt_steps_done = 0
    wd_step_cur = 0
    wd_total_steps = max(1, max(1, int(warmdown_epochs)) * steps_per_epoch)
    gc_was_enabled = gc.isenabled()
    gc_frozen = False
    should_gc_freeze = bool(getattr(bw_profile, "gc_freeze_after_step0", True))

    run_art_dir: Path | None = (
        (Path(artifact_dir) / record_id) if artifact_dir is not None else None
    )
    if run_art_dir is not None:
        run_art_dir.mkdir(parents=True, exist_ok=True)
    epoch_tel_gz = (run_art_dir / "epoch_telemetry.jsonl.gz") if run_art_dir is not None else None
    last_ckpt_p = (run_art_dir / "last_checkpoint.pt") if run_art_dir is not None else None
    cur_policy_fp = _stopping_policy_fingerprint(
        stop_mode=stop_mode,
        min_abs_erank=min_abs_erank,
        min_erank_ratio=min_erank_ratio,
        overfit_gap_patience=overfit_gap_patience,
        overfit_gap_tol=overfit_gap_tol,
    )
    start_epoch_idx = 0
    resumed_recurrent_state: Any | None = None
    resumed_overlay_sd: dict[str, Any] | None = None
    if last_ckpt_p is not None and last_ckpt_p.is_file():
        _resumed_ck = _try_resume_five_family_checkpoint(
            last_ckpt_p=last_ckpt_p,
            record_id=record_id,
            cur_policy_fp=cur_policy_fp,
            reopen_false_erank_guard=bool(reopen_false_erank_guard),
            eff_max_epochs=eff_max_epochs,
            model=model,
            opt=opt,
            conv_ctrl=conv_ctrl,
            soup=soup,
            weight_ema=weight_ema,
            asam=asam,
            drop_gen=drop_gen,
            defaults=dict(
                best_val_ic=best_val_ic,
                best_val_score=best_val_score,
                best_val_epoch=best_val_epoch,
                opt_steps_done=opt_steps_done,
                wd_step_cur=wd_step_cur,
                wd_total_steps=wd_total_steps,
            ),
            device=dev,
        )
        if _resumed_ck is not None:
            start_epoch_idx = int(_resumed_ck["start_epoch_idx"])
            epochs_run = int(_resumed_ck["epochs_run"])
            best_val_ic = float(_resumed_ck["best_val_ic"])
            best_val_score = float(_resumed_ck["best_val_score"])
            best_val_epoch = int(_resumed_ck["best_val_epoch"])
            opt_steps_done = int(_resumed_ck["opt_steps_done"])
            wd_step_cur = int(_resumed_ck["wd_step_cur"])
            wd_total_steps = int(_resumed_ck["wd_total_steps"])
            if isinstance(_resumed_ck.get("best_sd"), Mapping):
                best_sd = dict(_resumed_ck["best_sd"])
            if _resumed_ck.get("recurrent_state") is not None:
                resumed_recurrent_state = _resumed_ck["recurrent_state"]
                model.v15_last_recurrent_state = resumed_recurrent_state
            if isinstance(_resumed_ck.get("v15_posttrain_overlay_sd"), Mapping):
                resumed_overlay_sd = dict(_resumed_ck["v15_posttrain_overlay_sd"])
        del _resumed_ck
    if (
        resumed_overlay_sd is None
        and run_art_dir is not None
        and (run_art_dir / "v15_posttrain_overlay.pt").is_file()
        and start_epoch_idx >= eff_max_epochs
    ):
        _ov_disk = _safe_torch_load(
            run_art_dir / "v15_posttrain_overlay.pt",
            map_location="cpu",
            verify_sha256=True,
            allow_missing_sha256=False,
        )
        if isinstance(_ov_disk, Mapping) and _ov_disk:
            resumed_overlay_sd = dict(_ov_disk)

    opt_steps_done_t = torch.full((), int(opt_steps_done), device=dev, dtype=torch.int64)
    wd_step_cur_t = torch.full((), int(wd_step_cur), device=dev, dtype=torch.int64)
    famo_accepted_t = torch.zeros((), device=dev, dtype=torch.int64)
    last_raw_train_loss_fp64: float | None = None
    last_trace_hub_summary: dict[str, Any] | None = None
    trace_step_seq = 0
    trace_hub: Any | None = None
    trace_ctx_mgr: Any = contextlib.nullcontext()
    if v15_trace_observability:
        from mars_titan.v15.tier_b.v15_observability_traces import (
            V15TraceHubConfig,
            V15ZeroSyncTraceHub,
            v15_trace_hub_context,
        )

        _trace_ledger_p = (
            (run_art_dir / "v15_trace_ledger.jsonl") if run_art_dir is not None else None
        )
        trace_hub = V15ZeroSyncTraceHub(
            V15TraceHubConfig(
                enabled=True,
                run_id=record_id,
                family=_v15_fam_id,
                flush_every=max(1, int(v15_trace_flush_every)),
                ledger_path=_trace_ledger_p,
                allowed_root=run_art_dir,
                strict_circuit_breaker=False,
                check_runtime_1934=True,
            ),
            device=dev,
        )
        trace_ctx_mgr = v15_trace_hub_context(trace_hub)
    step_buf_refs: list[tuple[str, torch.Tensor]] = [
        (bn, bv) for bn, bv in model.named_buffers() if _is_step_mutable_buffer(bn)
    ]
    spec_buf_refs: list[tuple[str, torch.Tensor]] = []
    for _sn, _sm in model.named_modules():
        if callable(getattr(_sm, "update_spectral_buffers", None)):
            for _bn, _bv in _sm.named_buffers(recurse=False):
                spec_buf_refs.append((f"{_sn}.{_bn}" if _sn else _bn, _bv))
    loss_buf_refs: list[tuple[str, torch.Tensor]] = list(loss_fn.named_buffers())

    trace_ctx_entered = False
    try:
        trace_ctx_mgr.__enter__()
        trace_ctx_entered = True
        for _ep in range(start_epoch_idx, eff_max_epochs):
            epochs_run += 1
            model.train()
            if hasattr(opt, "train"):
                opt.train()
            reset_episodic_buffers(model)
            if hasattr(model, "reset_memory"):
                model.reset_memory()
            if hasattr(loss_fn, "reset_stab_ema"):
                loss_fn.reset_stab_ema()

            state = None
            w_prev = None
            w_prev_ids = None
            prev_alpha_u = None
            prev_alpha_ids = None

            ep_loss_sum = torch.zeros((), device=dev, dtype=torch.float32)
            ep_loss_valid_cnt = torch.zeros((), device=dev, dtype=torch.float32)
            ep_raw_loss_sum_f64 = torch.zeros((), device=dev, dtype=torch.float64)
            ep_raw_loss_cnt_f64 = torch.zeros((), device=dev, dtype=torch.float64)
            ep_accepted_steps = torch.zeros((), device=dev, dtype=torch.float32)
            ep_ic_sum = torch.zeros((), device=dev, dtype=torch.float32)
            ep_ic_cnt = torch.zeros((), device=dev, dtype=torch.float32)
            ep_er_sum = torch.zeros((), device=dev, dtype=torch.float32)
            ep_er_cnt = torch.zeros((), device=dev, dtype=torch.float32)
            ep_gnorm_sum = torch.zeros((), device=dev, dtype=torch.float32)
            ep_gnorm_cnt = torch.zeros((), device=dev, dtype=torch.float32)
            wd_chunks_in_ep = 0

            if v15_blackwell_fastpath and pre_tr is None and is_cuda:
                from mars_titan.v15.kernels.triton_v15_blackwell_hotpath import (
                    AsyncDoubleBufferedSessionPrefetcher,
                )

                _pin_bw = str(getattr(bw_profile, "target", "")) in ("sm_120", "sm_90")
                dev_iter = (
                    _normalize_dev_batch(b_pf)
                    for b_pf in AsyncDoubleBufferedSessionPrefetcher(
                        train_s, dev, pin_memory=_pin_bw
                    )
                )
                v15_native_telemetry["blackwell_async_prefetch_enabled"] = True
            else:
                dev_iter = _iter_dev_sessions(train_s, dev, bw_profile, preloaded_dev=pre_tr)
            chunk_batches: list[dict[str, torch.Tensor]] = []
            chunk_weights: list[float] = []
            for s_idx, b_raw in enumerate(dev_iter):
                b_feat = (
                    featurize_batch_preserving_slot_masks(featurizer, b_raw)
                    if featurizer is not None
                    else b_raw
                )
                b_in = _apply_structured_modality_dropout(b_feat, 0.1, drop_gen)
                y_in = b_in["target_returns"]
                # D02 strict causal/scoring split: keep retrospective `[N, 6]` `raw_hm` solely in
                # `_loss_hm_2d` / `_loss_tv_row` for loss masking, and pass strictly causal
                # `decision_horizon_mask` (ZERO `y_in` peek!) into `b_in["horizon_mask"]`.
                raw_hm = b_in.get("horizon_mask")
                tv_row_b = torch.isfinite(y_in[:, 0]) if y_in.ndim == 2 else torch.isfinite(y_in)
                if (
                    isinstance(raw_hm, torch.Tensor)
                    and raw_hm.ndim == 2
                    and int(raw_hm.shape[0]) == int(y_in.shape[0])
                ):
                    b_in["_loss_hm_2d"] = raw_hm.to(device=y_in.device)
                    tv_row_b = tv_row_b & (raw_hm[:, 0].to(device=y_in.device) > 0.5)
                tv_in = b_in.get("target_valid_mask")
                if isinstance(tv_in, torch.Tensor) and int(tv_in.numel()) == int(y_in.shape[0]):
                    tv_row_b = tv_row_b & tv_in.to(device=y_in.device, dtype=torch.bool).reshape(-1)
                b_in["_loss_tv_row"] = tv_row_b
                b_in["horizon_mask"] = _build_causal_decision_horizon_mask(
                    b_in, n_horizons=6, device=y_in.device, dtype=torch.float32
                )
                chunk_batches.append(b_in)
                if train_session_weights is not None:
                    chunk_weights.append(train_session_weights[s_idx])
                if len(chunk_batches) < eff_bptt and (s_idx + 1) < len(train_s):
                    continue

                sessions_seen += len(chunk_batches)

                in_wd_now = conv_ctrl is not None and conv_ctrl.in_warmdown
                if in_wd_now:
                    if not (conv_ctrl is not None):
                        raise RuntimeError("Invariant violation: conv_ctrl is not None")
                    # Zero-sync exact accepted-step warmdown on device (rejected steps NEVER
                    # advance `wd_step_cur_t`, so the first accepted step receives initial LR!).
                    conv_ctrl.step_warmdown_optimizer_zero_sync(
                        opt,
                        step_in_warmdown_t=wd_step_cur_t,
                        total_warmdown_steps=wd_total_steps,
                        fallback_step_in_warmdown=wd_step_cur + wd_chunks_in_ep,
                    )
                    wd_chunks_in_ep += 1

                do_asam_now = asam is not None and asam.should_apply_asam()
                # Snapshot pre-chunk recurrent carry & mutable episodic/loss buffers so a
                # rejected chunk (`found_inf_step=True`) never poisons subsequent sessions.
                st_snap = _detach_tree(state)
                wp_snap = w_prev.detach().clone() if w_prev is not None else None
                wp_ids_snap = w_prev_ids.detach().clone() if w_prev_ids is not None else None
                pa_u_snap = prev_alpha_u.detach().clone() if prev_alpha_u is not None else None
                pa_ids_snap = (
                    prev_alpha_ids.detach().clone() if prev_alpha_ids is not None else None
                )
                loss_sd_snap = {ln: lv.detach().clone() for ln, lv in loss_buf_refs}
                step_buf_snap = {bn: bv.detach().clone() for bn, bv in step_buf_refs}

                opt.zero_grad(set_to_none=True)
                (
                    loss_1,
                    state_next,
                    wp_next,
                    wp_ids_next,
                    pa_u_next,
                    pa_ids_next,
                    c_ic_s,
                    c_ic_n,
                    c_er_s,
                    c_er_n,
                ) = _run_chunk(
                    chunk_batches,
                    state,
                    w_prev,
                    w_prev_ids,
                    prev_alpha_u,
                    prev_alpha_ids,
                    chunk_weights if train_session_weights is not None else None,
                )
                loss_1_f = loss_1.detach().float()
                loss_1_ok = torch.isfinite(loss_1_f)

                loss_1.backward()
                loss_1 = loss_1.detach()
                if agc_params is not None:
                    _apply_train_loop_agc_(
                        model, agc_mode=eff_agc_mode, agc_params=agc_params, clip_factor=0.01
                    )
                gn_f = _clip_model_grads_split(model)
                gn_1_ok = torch.isfinite(gn_f)
                found_inf_1 = (~loss_1_ok) | (~gn_1_ok)

                if asam is not None:
                    if do_asam_now:
                        asam.first_step(zero_grad=True, found_inf=found_inf_1)
                        with torch.no_grad():
                            for ln, lv in loss_buf_refs:
                                lv.copy_(loss_sd_snap[ln])
                            for bn, bv in step_buf_refs:
                                bv.copy_(step_buf_snap[bn])
                        try:
                            (
                                loss_2,
                                state_next,
                                wp_next,
                                wp_ids_next,
                                pa_u_next,
                                pa_ids_next,
                                _,
                                _,
                                _,
                                _,
                            ) = _run_chunk(
                                chunk_batches,
                                st_snap,
                                wp_snap,
                                wp_ids_snap,
                                pa_u_snap,
                                pa_ids_snap,
                                chunk_weights if train_session_weights is not None else None,
                                collect_metrics=False,
                            )
                            loss_2.backward()
                            loss_2 = loss_2.detach()
                            if agc_params is not None:
                                _apply_train_loop_agc_(
                                    model,
                                    agc_mode=eff_agc_mode,
                                    agc_params=agc_params,
                                    clip_factor=0.01,
                                )
                            gn_2 = _clip_model_grads_split(model)
                            gn_2_ok = torch.isfinite(gn_2)
                            found_inf_2 = (
                                found_inf_1 | (~torch.isfinite(loss_2.detach())) | (~gn_2_ok)
                            )
                        except Exception:
                            with torch.no_grad():
                                for ln, lv in loss_buf_refs:
                                    lv.copy_(loss_sd_snap[ln])
                                for bn, bv in step_buf_refs:
                                    bv.copy_(step_buf_snap[bn])
                            asam._restore_saved_params_on_abort()
                            raise
                        found_inf_step = asam.second_step(zero_grad=False, found_inf=found_inf_2)
                    else:
                        found_inf_step = asam.second_step(zero_grad=False, found_inf=found_inf_1)
                else:
                    found_inf_step = step_optimizer_zero_sync_guarded(opt, found_inf=found_inf_1)

                ok_step_b = (~found_inf_step).to(device=dev, dtype=torch.bool).reshape(())
                ok_step_i64 = ok_step_b.to(dtype=torch.int64)
                ep_accepted_steps = ep_accepted_steps + ok_step_b.to(dtype=torch.float32)
                if famo_balancer is not None and chunk_famo_holder[0] is not None:
                    _fv = chunk_famo_holder[0]
                    _fv_accepted_b = _famo_update_logits_zero_sync_guarded(
                        famo_balancer,
                        _fv,
                        valid_step_b=ok_step_b,
                    )
                    famo_accepted_t = famo_accepted_t + _fv_accepted_b.to(dtype=torch.int64)
                    chunk_famo_holder[0] = None

                if trace_hub is not None and trace_hub.enabled:
                    trace_hub.commit_step_nosync(
                        step=trace_step_seq,
                        loss_ok=loss_1_ok,
                        gn_f=gn_f,
                        ok_step_b=ok_step_b,
                        loss_val=loss_1_f,
                    )
                    trace_step_seq += 1

                # Commit epoch telemetry ONLY for accepted optimizer steps so a rejected rank-0
                # chunk can NEVER pollute epoch eRank or falsely trigger `erank_collapse_guard`!
                ep_loss_sum = ep_loss_sum + torch.where(
                    ok_step_b & loss_1_ok, loss_1_f, torch.zeros_like(loss_1_f)
                )
                ep_loss_valid_cnt = ep_loss_valid_cnt + (ok_step_b & loss_1_ok).to(
                    dtype=torch.float32
                )
                if chunk_raw_loss_holder[0] is not None:
                    _raw_c64 = chunk_raw_loss_holder[0]
                    _raw_ok = torch.isfinite(_raw_c64)
                    ep_raw_loss_sum_f64 = ep_raw_loss_sum_f64 + torch.where(
                        ok_step_b & _raw_ok, _raw_c64, torch.zeros_like(_raw_c64)
                    )
                    ep_raw_loss_cnt_f64 = ep_raw_loss_cnt_f64 + (ok_step_b & _raw_ok).to(
                        dtype=torch.float64
                    )
                    chunk_raw_loss_holder[0] = None
                ep_ic_sum = ep_ic_sum + torch.where(ok_step_b, c_ic_s, torch.zeros_like(c_ic_s))
                ep_ic_cnt = ep_ic_cnt + torch.where(ok_step_b, c_ic_n, torch.zeros_like(c_ic_n))
                ep_er_sum = ep_er_sum + torch.where(ok_step_b, c_er_s, torch.zeros_like(c_er_s))
                ep_er_cnt = ep_er_cnt + torch.where(ok_step_b, c_er_n, torch.zeros_like(c_er_n))
                ep_gnorm_sum = ep_gnorm_sum + torch.where(
                    ok_step_b & gn_1_ok, gn_f, torch.zeros_like(gn_f)
                )
                ep_gnorm_cnt = ep_gnorm_cnt + (ok_step_b & gn_1_ok).to(dtype=torch.float32)

                # Zero-sync rollback of step-mutated episodic/trace/routing/loss buffers & carry!
                with torch.no_grad():
                    for bn, bv in step_buf_refs:
                        c_b = ok_step_b.to(device=bv.device)
                        bv.copy_(torch.where(c_b, bv, step_buf_snap[bn]))
                    for ln, lv in loss_buf_refs:
                        c_l = ok_step_b.to(device=lv.device)
                        lv.copy_(torch.where(c_l, lv, loss_sd_snap[ln]))

                if spec_buf_refs:
                    spec_buf_snap = {bn: bv.detach().clone() for bn, bv in spec_buf_refs}
                    _update_spectral_buffers_post_step(model)
                    with torch.no_grad():
                        for bn, bv in spec_buf_refs:
                            c_s = ok_step_b.to(device=bv.device)
                            bv.copy_(torch.where(c_s, bv, spec_buf_snap[bn]))
                else:
                    _update_spectral_buffers_post_step(model)
                if weight_ema is not None:
                    weight_ema.update(
                        step_idx=opt_steps_done_t,
                        found_inf=found_inf_step,
                        optimizer=opt,
                    )
                if should_gc_freeze and not gc_frozen:
                    gc.collect()
                    gc.freeze()
                    gc.disable()
                    gc_frozen = True
                opt_steps_done_t.add_(ok_step_i64)
                if in_wd_now:
                    wd_step_cur_t.add_(ok_step_i64)

                state = _where_tree_step_gated(ok_step_b, state_next, st_snap)
                w_prev = _where_tree_step_gated(ok_step_b, wp_next, wp_snap, suffix_sentinel=True)
                w_prev_ids = _where_tree_step_gated(
                    ok_step_b, wp_ids_next, wp_ids_snap, id_sentinel=True, suffix_sentinel=True
                )
                prev_alpha_u = _where_tree_step_gated(
                    ok_step_b, pa_u_next, pa_u_snap, suffix_sentinel=True
                )
                prev_alpha_ids = _where_tree_step_gated(
                    ok_step_b, pa_ids_next, pa_ids_snap, id_sentinel=True, suffix_sentinel=True
                )
                chunk_batches = []
                chunk_weights = []

            # Single epoch-boundary telemetry & counter sync (0 inner-loop syncs!)
            opt_steps_done = int(opt_steps_done_t.item())
            wd_step_cur = int(wd_step_cur_t.item())
            if conv_ctrl is not None and conv_ctrl.in_warmdown:
                conv_ctrl.step_warmdown_optimizer(
                    opt,
                    step_in_warmdown=wd_step_cur,
                    total_warmdown_steps=wd_total_steps,
                )
            loss_n_val = float(ep_loss_valid_cnt.item())
            ep_train_loss = (
                float(ep_loss_sum.item()) / loss_n_val if loss_n_val > 0.0 else float("nan")
            )
            raw_n_val = float(ep_raw_loss_cnt_f64.item())
            ep_raw_train_loss_fp64 = (
                float(ep_raw_loss_sum_f64.item()) / raw_n_val if raw_n_val > 0.0 else float("nan")
            )
            if math.isfinite(ep_raw_train_loss_fp64):
                last_raw_train_loss_fp64 = ep_raw_train_loss_fp64
            if famo_balancer is not None:
                v15_native_telemetry["famo_updates"] = int(famo_accepted_t.item())
            if trace_hub is not None and trace_hub.enabled:
                last_trace_hub_summary = trace_hub.flush_epoch_observers(
                    epoch=epochs_run,
                    model=model,
                )
            ep_accepted_cnt = int(round(float(ep_accepted_steps.item())))
            ic_n_val = float(ep_ic_cnt.item())
            ep_train_ic = float(ep_ic_sum.item()) / ic_n_val if ic_n_val > 0.0 else None
            er_n_val = float(ep_er_cnt.item())
            ep_erank = float(ep_er_sum.item()) / er_n_val if er_n_val > 0.0 else None

            # Strictly validation-only checkpoint, adaptive controller & Fisher-soup tracking
            if hasattr(opt, "eval"):
                opt.eval()
            val_m = _eval_split_and_collect_arrays(
                model,
                val_s,
                dev,
                bw_profile,
                market=market,
                n_trials=n_trials_dsr,
                featurizer=featurizer,
                full_six_dim=False,
                collect_arrays=False,
                preloaded_dev=pre_va,
                wave7_dz_mod=wave7_dz_mod,
            )
            v_ic = float(val_m["rank_ic"])
            v_icir = float(val_m.get("icir", 0.0))
            v_crps_raw = float(val_m.get("crps", float("nan")))
            v_crps = v_crps_raw if math.isfinite(v_crps_raw) else None
            v_comp_ep = float(compute_val_composite_score(v_ic, val_icir=v_icir, val_crps=v_crps))
            gn_n_val = float(ep_gnorm_cnt.item())
            ep_grad_norm = float(ep_gnorm_sum.item()) / gn_n_val if gn_n_val > 0.0 else 0.0
            should_stop_now = False

            if conv_ctrl is not None:
                ctrl_out = conv_ctrl.step_epoch(
                    val_rank_ic=v_ic,
                    val_icir=v_icir,
                    val_crps=v_crps,
                    train_rank_ic=ep_train_ic,
                    train_loss=ep_train_loss,
                    grad_norm=ep_grad_norm,
                    erank=ep_erank,
                    hidden_dim=int(hidden_dim),
                    steps_in_epoch=ep_accepted_cnt,
                )
                v_score = float(ctrl_out["val_score"])
                if soup is not None and ep_accepted_cnt > 0 and math.isfinite(v_score):
                    soup.add_snapshot(model, optimizer=opt, val_score=v_score)
                if (
                    ep_accepted_cnt > 0
                    and math.isfinite(v_score)
                    and (ctrl_out["is_best_epoch"] or best_sd is None)
                ):
                    best_val_score = v_score
                    best_val_ic = v_ic
                    best_val_epoch = int(ctrl_out["best_val_epoch"])
                    best_sd = _tree_to_cpu_clone(model.state_dict())
                if ctrl_out["warmdown_just_started"]:
                    if use_wsd_bema_tail and hasattr(opt, "enter_wsd_cooldown"):
                        opt.enter_wsd_cooldown()
                        if hasattr(opt, "eval"):
                            opt.eval()
                    if weight_ema is not None:
                        weight_ema.swa_start_step = opt_steps_done
                    wd_total_steps = max(1, max(1, int(warmdown_epochs)) * steps_per_epoch)
                    wd_step_cur = 0
                    wd_step_cur_t.zero_()
                should_stop_now = bool(ctrl_out["should_stop"])
            else:
                if ep_train_ic is not None and math.isfinite(v_ic):
                    gap_f = ep_train_ic - v_ic
                    final_train_val_gap_fixed = gap_f
                    peak_train_val_gap_fixed = max(peak_train_val_gap_fixed, gap_f)
                if soup is not None and ep_accepted_cnt > 0 and math.isfinite(v_ic):
                    soup.add_snapshot(model, optimizer=opt, val_score=v_ic)
                if (
                    ep_accepted_cnt > 0
                    and math.isfinite(v_ic)
                    and (v_ic > best_val_ic or best_sd is None)
                ):
                    best_val_ic = v_ic
                    best_val_score = v_ic
                    best_val_epoch = epochs_run
                    best_sd = _tree_to_cpu_clone(model.state_dict())

            if epoch_tel_gz is not None:
                _gap_ep = (
                    round(float(ep_train_ic - v_ic), 5)
                    if (ep_train_ic is not None and math.isfinite(v_ic))
                    else None
                )
                _lcka_ep = val_m.get("interloop_lcka")
                append_record_gz(
                    epoch_tel_gz,
                    dict(
                        record_id=record_id,
                        epoch=epochs_run,
                        train_loss=round(ep_train_loss, 6),
                        raw_total_loss_fp64=(
                            round(ep_raw_train_loss_fp64, 8)
                            if math.isfinite(ep_raw_train_loss_fp64)
                            else None
                        ),
                        train_rank_ic=round(ep_train_ic, 5) if ep_train_ic is not None else None,
                        val_rank_ic=round(v_ic, 5),
                        train_val_gap=_gap_ep,
                        val_icir=round(v_icir, 4),
                        val_crps=round(v_crps, 6) if v_crps is not None else None,
                        val_composite=round(v_comp_ep, 6),
                        eRank=round(ep_erank, 3) if ep_erank is not None else None,
                        grad_norm=round(ep_grad_norm, 5),
                        lCKA=round(float(_lcka_ep), 5) if _lcka_ep is not None else None,
                        cos_fs=None,
                        underfit_cleared=(
                            bool(conv_ctrl.underfit_cleared) if conv_ctrl is not None else True
                        ),
                        overfit_blocked=(
                            bool(conv_ctrl.overfit_blocked) if conv_ctrl is not None else False
                        ),
                        warmdown_active=(
                            bool(conv_ctrl.in_warmdown) if conv_ctrl is not None else False
                        ),
                        overfit_gap_strikes=(
                            int(conv_ctrl.overfit_gap_strikes) if conv_ctrl is not None else 0
                        ),
                        erank_collapse_strikes=(
                            int(conv_ctrl.erank_collapse_strikes) if conv_ctrl is not None else 0
                        ),
                        gross_exposure=round(float(val_m.get("mean_gross_exposure", 1.0)), 4),
                    ),
                )
            if last_ckpt_p is not None:
                _ctrl_state = conv_ctrl.state_dict() if conv_ctrl is not None else None
                _ema_state = weight_ema.state_dict(to_cpu=True) if weight_ema is not None else None
                _asam_state = asam.state_dict() if asam is not None else None
                _dg_state = drop_gen.get_state().detach().cpu()
                _ov_cur = getattr(model, "v15_posttrain_overlay", None)
                _rec_cpu = _tree_to_cpu_clone(state) if state is not None else None
                model.v15_last_recurrent_state = _rec_cpu
                _atomic_torch_save_with_sha256(
                    dict(
                        record_id=record_id,
                        stopping_policy_fingerprint=cur_policy_fp,
                        epochs_run=epochs_run,
                        opt_steps_done=opt_steps_done,
                        wd_step_cur=int(wd_step_cur),
                        wd_total_steps=int(wd_total_steps),
                        best_val_ic=best_val_ic,
                        best_val_score=best_val_score,
                        best_val_epoch=best_val_epoch,
                        model_state_dict=_tree_to_cpu_clone(model.state_dict()),
                        optimizer_state_dict=_tree_to_cpu_clone(opt.state_dict()),
                        best_sd=best_sd,
                        conv_ctrl_state=_ctrl_state,
                        weight_ema_state=_ema_state,
                        asam_state=_asam_state,
                        drop_gen_state=_dg_state,
                        soup_state=soup.state_dict() if soup is not None else None,
                        torch_cpu_rng_state=torch.get_rng_state().detach().cpu(),
                        torch_cuda_rng_state=(
                            torch.cuda.get_rng_state(dev).detach().cpu() if is_cuda else None
                        ),
                        numpy_rng_state=_pack_np_rng_primitive(np.random.get_state()),
                        python_rng_state=_pack_py_rng_primitive(random.getstate()),
                        recurrent_state=_rec_cpu,
                        v15_posttrain_overlay_sd=(
                            _tree_to_cpu_clone(_ov_cur.state_dict())
                            if _ov_cur is not None
                            else None
                        ),
                    ),
                    last_ckpt_p,
                )
                del _ema_state, _ctrl_state, _asam_state, _dg_state
            # Wave-9G: On sm_121 unified memory, release cached CUDA allocator blocks ONLY at
            # epoch boundaries (ZERO inner-loop host syncs!) so fragmented pages return to OS.
            if is_cuda and bw_profile.target == "sm_121":
                torch.cuda.empty_cache()
            if should_stop_now:
                break
    finally:
        if trace_ctx_entered:
            trace_ctx_mgr.__exit__(None, None, None)
        if gc_frozen:
            if hasattr(gc, "unfreeze"):
                gc.unfreeze()
            if gc_was_enabled:
                gc.enable()

    # Strictly validation-only weight restoration: best_val vs CausalWeightEMA vs Fisher soup
    if best_sd is not None:
        model.load_state_dict(best_sd, strict=True)
    if hasattr(opt, "eval"):
        opt.eval()

    selected_weights_source = "best_val"
    ema_selected = False
    soup_selected = False
    best_sel_score = best_val_score if use_adaptive else best_val_ic

    if (
        best_sd is not None
        and use_adaptive
        and weight_ema is not None
        and weight_ema.num_updates > 0
    ):
        with weight_ema.average_parameters():
            val_ema = _eval_split_and_collect_arrays(
                model,
                val_s,
                dev,
                bw_profile,
                market=market,
                n_trials=n_trials_dsr,
                featurizer=featurizer,
                full_six_dim=False,
                collect_arrays=False,
            )
        ema_crps_r = float(val_ema.get("crps", float("nan")))
        ema_score = compute_val_composite_score(
            float(val_ema["rank_ic"]),
            val_icir=float(val_ema.get("icir", 0.0)),
            val_crps=ema_crps_r if math.isfinite(ema_crps_r) else None,
        )
        if math.isfinite(ema_score) and ema_score >= best_sel_score:
            weight_ema.swap_to_ema()
            best_sel_score = ema_score
            best_val_ic = float(val_ema["rank_ic"])
            ema_selected = True
            selected_weights_source = "ema"

    if soup is not None and soup.num_snapshots >= 2 and best_sd is not None:
        cur_best_sd = _tree_to_cpu_clone(model.state_dict())
        soup.merge_into(model)
        val_soup = _eval_split_and_collect_arrays(
            model,
            val_s,
            dev,
            bw_profile,
            market=market,
            n_trials=n_trials_dsr,
            featurizer=featurizer,
            full_six_dim=False,
            collect_arrays=False,
        )
        if use_adaptive:
            s_crps_r = float(val_soup.get("crps", float("nan")))
            soup_score = compute_val_composite_score(
                float(val_soup["rank_ic"]),
                val_icir=float(val_soup.get("icir", 0.0)),
                val_crps=s_crps_r if math.isfinite(s_crps_r) else None,
            )
        else:
            soup_score = float(val_soup["rank_ic"])
        if math.isfinite(soup_score) and soup_score >= best_sel_score:
            soup_selected = True
            ema_selected = False
            selected_weights_source = "soup"
            best_sel_score = soup_score
            best_val_ic = float(val_soup["rank_ic"])
        else:
            model.load_state_dict(cur_best_sd, strict=True)
        del cur_best_sd

    if hasattr(opt, "eval"):
        opt.eval()

    # Pillar 2 (EXPLICITLY TOGGLEABLE): Post-Training SFT + Multi-Week RL inside WorldStepperV3
    _eff_pt_mode = _resolve_effective_posttrain_mode(
        _v15_fam_id,
        enabled=bool(v15_posttrain_sft_rl),
        mode=v15_posttrain_mode,
    )
    if (
        v15_posttrain_sft_rl
        and _eff_pt_mode != "off"
        and start_epoch_idx >= eff_max_epochs
        and resumed_overlay_sd is not None
    ):
        from mars_titan.v15.tier_b.v15_frontier_integration import V15PostTrainSFTRLConfig

        model.v15_posttrain_overlay = _restore_v15_posttrain_overlay_from_sd(
            resumed_overlay_sd,
            device=dev,
            max_abs_weight=float(V15PostTrainSFTRLConfig().max_abs_weight),
        )
        v15_native_telemetry["posttrain_sft_rl"] = {
            "enabled": True,
            "mode": _eff_pt_mode,
            "restored_from_checkpoint": True,
            "rl_accepted": True,
            "accepted": True,
        }
    elif v15_posttrain_sft_rl and _eff_pt_mode != "off":
        from mars_titan.v15.tier_b.v15_frontier_integration import (
            V15PostTrainSFTRLConfig,
            run_v15_toggleable_posttrain_sft_rl,
        )

        def _pt_predict_alpha_vol(
            sess_raw: Mapping[str, Any], _m: nn.Module = model
        ) -> tuple[torch.Tensor, torch.Tensor]:
            b_d = _normalize_dev_batch(
                {
                    k: (v.to(device=dev) if isinstance(v, torch.Tensor) else v)
                    for k, v in sess_raw.items()
                    if k
                    not in ("target_valid_mask", "target_returns", "_loss_tv_row", "_loss_hm_2d")
                }
            )
            if featurizer is not None:
                b_d = featurize_batch_preserving_slot_masks(featurizer, b_d)
            with blackwell_precision_context(bw_profile, device=dev):
                out_pt = _forward_model(_m, b_d, None)
            _tb_pt = getattr(_m, "v15_tierb_organ", None)
            if _tb_pt is not None:
                _fh_pt = out_pt.get("final_hidden")
                _al_pt = out_pt.get("alpha")
                if (
                    isinstance(_fh_pt, torch.Tensor)
                    and _fh_pt.ndim == 2
                    and isinstance(_al_pt, torch.Tensor)
                    and _al_pt.ndim == 2
                ):
                    _raw_pt = b_d.get("x_num")
                    _fm8_pt = _resolve_session_fm8_tensor(b_d, int(_fh_pt.shape[0]))
                    _vm_pt = _resolve_causal_asset_valid_mask(b_d, _fh_pt, _fm8_pt)
                    _fh_enr_pt, _ = _tb_pt.enrich_hidden(
                        _fh_pt.float(),
                        raw_features=_raw_pt if isinstance(_raw_pt, torch.Tensor) else None,
                        fm8_partition_id=_fm8_pt,
                        valid_mask=_vm_pt,
                    )
                    out_pt["final_hidden"] = _fh_enr_pt
                    out_pt["alpha"] = _tb_pt.refine_alpha(
                        _al_pt.float(), _fh_pt.float(), _fh_enr_pt
                    )
            _et_pt = getattr(_m, "v15_etblom_organ", None)
            if _et_pt is not None:
                _fh_ep = out_pt.get("final_hidden")
                _al_ep = out_pt.get("alpha")
                if (
                    isinstance(_fh_ep, torch.Tensor)
                    and _fh_ep.ndim == 2
                    and isinstance(_al_ep, torch.Tensor)
                    and _al_ep.ndim == 2
                ):
                    _fm8_ep = _resolve_session_fm8_tensor(b_d, int(_fh_ep.shape[0]))
                    _vm_ep = _resolve_causal_asset_valid_mask(b_d, _fh_ep, _fm8_ep)
                    _fh_ep_out, _ = _et_pt(
                        _fh_ep.float(), fm8_partition_id=_fm8_ep, valid_mask=_vm_ep
                    )
                    out_pt["final_hidden"] = _fh_ep_out
                    out_pt["alpha"] = _et_pt.refine_alpha(
                        _al_ep.float(), _fh_ep.float(), _fh_ep_out
                    )
            a_pt = out_pt["alpha"].float()
            v_pt = (
                out_pt["vol_pred"].float()
                if isinstance(out_pt.get("vol_pred"), torch.Tensor)
                else torch.full_like(a_pt, 0.02)
            )
            return a_pt, v_pt

        _pt_res = run_v15_toggleable_posttrain_sft_rl(
            model,
            train_s,
            val_s,
            predict_alpha_vol_fn=_pt_predict_alpha_vol,
            config=V15PostTrainSFTRLConfig(
                enabled=True,
                mode=_eff_pt_mode,
                rl_episodes=max(1, int(v15_posttrain_rl_episodes)),
                min_gross_exposure=float(gross_floor),
                seed=int(seed),
            ),
            device=dev,
        )
        model.v15_posttrain_overlay = _pt_res.get("overlay_module")
        v15_native_telemetry["posttrain_sft_rl"] = {
            k: v for k, v in _pt_res.items() if k not in ("overlay_state_dict", "overlay_module")
        }
        if model.v15_posttrain_overlay is not None and run_art_dir is not None:
            _ov_sd_cpu = _tree_to_cpu_clone(model.v15_posttrain_overlay.state_dict())
            _atomic_torch_save_with_sha256(_ov_sd_cpu, run_art_dir / "v15_posttrain_overlay.pt")
            if last_ckpt_p is not None and last_ckpt_p.is_file():
                _ck_upd = _safe_torch_load(
                    last_ckpt_p,
                    map_location="cpu",
                    verify_sha256=True,
                    allow_missing_sha256=False,
                )
                if isinstance(_ck_upd, dict):
                    _ck_upd["v15_posttrain_overlay_sd"] = _ov_sd_cpu
                    if getattr(model, "v15_last_recurrent_state", None) is not None:
                        _ck_upd["recurrent_state"] = model.v15_last_recurrent_state
                    _atomic_torch_save_with_sha256(_ck_upd, last_ckpt_p)
                del _ck_upd
    else:
        model.v15_posttrain_overlay = None
        v15_native_telemetry["posttrain_sft_rl"] = {"enabled": False, "mode": "off"}

    val_final = _eval_split_and_collect_arrays(
        model,
        val_s,
        dev,
        bw_profile,
        market=market,
        n_trials=n_trials_dsr,
        featurizer=featurizer,
        full_six_dim=False,
        collect_arrays=False,
        preloaded_dev=pre_va,
        wave7_dz_mod=wave7_dz_mod,
    )
    cal_final = _eval_split_and_collect_arrays(
        model,
        cal_s,
        dev,
        bw_profile,
        market=market,
        n_trials=n_trials_dsr,
        featurizer=featurizer,
        full_six_dim=False,
        collect_arrays=True,
        preloaded_dev=pre_ca,
        wave7_dz_mod=wave7_dz_mod,
    )
    _cal_sa = cal_final.get("split_arrays")
    _cal_pred_phd: np.ndarray | None = None
    _cal_y_phd: np.ndarray | None = None
    if isinstance(_cal_sa, Mapping) and "pred" in _cal_sa and "y" in _cal_sa:
        _cal_tv_m = _cal_sa.get("target_valid")
        if (
            isinstance(_cal_tv_m, np.ndarray)
            and _cal_tv_m.dtype == bool
            and bool(np.any(_cal_tv_m))
        ):
            _cal_pred_phd = np.asarray(_cal_sa["pred"])[_cal_tv_m]
            _cal_y_phd = np.asarray(_cal_sa["y"])[_cal_tv_m]
        else:
            _cal_pred_phd = np.asarray(_cal_sa["pred"])
            _cal_y_phd = np.asarray(_cal_sa["y"])
    ev_final = _eval_split_and_collect_arrays(
        model,
        eval_s,
        dev,
        bw_profile,
        market=market,
        n_trials=n_trials_dsr,
        featurizer=featurizer,
        full_six_dim=True,
        collect_arrays=True,
        preloaded_dev=pre_ev,
        wave7_dz_mod=wave7_dz_mod,
        cal_pred_for_phd=_cal_pred_phd,
        cal_y_for_phd=_cal_y_phd,
    )

    if run_art_dir is not None:
        if best_sd is not None:
            _atomic_torch_save_with_sha256(
                _tree_to_cpu_clone(best_sd),
                run_art_dir / "best_model.pt",
            )
        if best_sd is not None and (ema_selected or soup_selected):
            swa_sd = _tree_to_cpu_clone(model.state_dict())
            _atomic_torch_save_with_sha256(swa_sd, run_art_dir / "swa_model.pt")
        elif best_sd is not None:
            swa_sd = _tree_to_cpu_clone(best_sd)
            _atomic_torch_save_with_sha256(swa_sd, run_art_dir / "swa_model.pt")
        _write_json_atomic(
            run_art_dir / "config.json",
            dict(
                record_id=record_id,
                champion_id=champion_id,
                regime=regime,
                market=market,
                node_id=str(node_id),
                precision=bw_profile.precision,
                hidden_dim=int(hidden_dim),
                tabm_k=int(tabm_k),
                backbone_layers=int(backbone_layers),
                etblom_block_layers=(
                    int(etblom_organ.config.block_layers) if etblom_organ is not None else 0
                ),
                etblom_n_passes=(
                    int(etblom_organ.config.n_passes) if etblom_organ is not None else 0
                ),
                memory_heads=int(memory_heads),
                num_experts=int(num_experts),
                stop_mode=str(stop_mode),
                min_epochs=int(eff_min_epochs),
                max_epochs=int(eff_max_epochs),
                min_abs_erank=float(min_abs_erank),
                min_erank_ratio=float(min_erank_ratio),
                enable_negative_aware=bool(run_neg_aware),
                enable_wave7_noise_rejection=bool(run_wave7_noise),
                enable_interloop=bool(run_interloop),
                interloop_k=eff_interloop_k,
                enable_conscious=bool(run_conscious),
                enable_gauge=bool(run_gauge),
                enable_apex_synthesis=bool(run_apex_synthesis),
                enable_10tf_fusion=bool(run_10tf_fusion),
                enable_obsessive_quant_toolkit=bool(run_obs_quant),
                wave6a_innovations=list(w6a_sorted),
                f5_variant_override=f5_variant_override,
                gross_floor=float(gross_floor),
                innovations_off=bool(eff_innov_off),
                gpu_preload_sessions=bool(gpu_preload_sessions and is_cuda),
                seed=int(seed),
                dims={str(k): int(v) for k, v in dict(splits["dims"]).items()},
                spec=asdict(spec),
            ),
        )
        if epoch_tel_gz is not None:
            append_record_gz(
                epoch_tel_gz,
                dict(
                    record_id=record_id,
                    epoch="final_eval",
                    val_rank_ic=round(float(val_final["rank_ic"]), 5),
                    val_icir=round(float(val_final["icir"]), 4),
                    val_crps=round(float(val_final.get("crps", float("nan"))), 6),
                    SR1x=round(float(ev_final.get("net_sharpe_1x", float("nan"))), 3),
                    SR2x=round(float(ev_final.get("net_sharpe_2x", float("nan"))), 3),
                    MaxDD_1x=round(float(ev_final.get("max_dd_1x", float("nan"))), 5),
                    MaxDD_2x=round(float(ev_final.get("max_dd_2x", float("nan"))), 5),
                    ECE=round(float(ev_final.get("ece", float("nan"))), 5),
                    gross_exposure=round(float(ev_final.get("mean_gross_exposure", 0.0)), 4),
                ),
            )

    npz_path_str: str | None = None
    if npz_dir is not None and "split_arrays" in cal_final and "split_arrays" in ev_final:
        npz_fp = Path(npz_dir) / f"{record_id}.npz"
        save_canonical_20key_npz(
            npz_fp,
            cal_arr=cal_final["split_arrays"],
            ev_arr=ev_final["split_arrays"],
            market=market,
            regime=regime,
            champion_id=champion_id,
            record_id=record_id,
            precision=bw_profile.precision,
        )
        npz_path_str = str(npz_fp)

    wall_s = time.perf_counter() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / 1e6) if is_cuda else 0.0
    conv_tel = conv_ctrl.telemetry() if conv_ctrl is not None else None
    eff_stop_reason = (
        str(conv_tel["stop_reason"] or "max_epochs_safety_cap")
        if conv_tel is not None
        else "fixed_epochs_completed"
    )
    eff_underfit_cleared = bool(conv_tel["underfit_cleared"]) if conv_tel is not None else True
    eff_overfit_blocked = bool(conv_tel["overfit_blocked"]) if conv_tel is not None else False
    eff_final_gap = (
        round(float(conv_tel["final_train_val_gap"]), 5)
        if conv_tel is not None
        else round(float(final_train_val_gap_fixed), 5)
    )
    eff_peak_gap = (
        round(float(conv_tel["peak_train_val_gap"]), 5)
        if conv_tel is not None
        else round(float(peak_train_val_gap_fixed), 5)
    )

    rec: dict[str, Any] = dict(
        record_id=record_id,
        stage="stage6_super_champion",
        regime=regime,
        market=market,
        champion_id=champion_id,
        spec=asdict(spec),
        mm_arm=str(spec.mm_arm),
        tabm_k=int(tabm_k),
        innovations_off=bool(eff_innov_off),
        enrichment_mode=str(splits.get("enrichment_mode", "D2")),
        external_multimodal_sha256=splits.get("external_multimodal_sha256"),
        precision=bw_profile.precision,
        hardware_target=bw_profile.target,
        allow_tf32=bool(bw_applied["allow_tf32"]),
        autocast_enabled=bool(bw_applied["autocast_enabled"]),
        hidden_dim=int(hidden_dim),
        epochs=int(eff_max_epochs if use_adaptive else epochs),
        stop_mode=str(stop_mode),
        stop_reason=eff_stop_reason,
        stopping_policy_fingerprint=_stopping_policy_fingerprint(
            stop_mode=str(stop_mode),
            min_abs_erank=float(min_abs_erank),
            min_erank_ratio=float(min_erank_ratio),
            overfit_gap_patience=int(overfit_gap_patience),
            overfit_gap_tol=float(overfit_gap_tol),
        ),
        min_abs_erank=float(min_abs_erank),
        min_erank_ratio=float(min_erank_ratio),
        best_val_epoch=(
            int(conv_tel["best_val_epoch"]) if conv_tel is not None else int(best_val_epoch)
        ),
        epochs_run=int(conv_tel["epochs_run"]) if conv_tel is not None else int(epochs_run),
        warmdown_started_epoch=(
            conv_tel["warmdown_started_epoch"] if conv_tel is not None else None
        ),
        pretrain_epochs_run=int(jepa_telemetry["pretrain_epochs_run"]),
        jepa_stop_reason=jepa_telemetry["jepa_stop_reason"],
        jepa_telemetry=jepa_telemetry,
        century_pretrain_telemetry=century_telemetry or None,
        underfit_cleared=eff_underfit_cleared,
        overfit_blocked=eff_overfit_blocked,
        final_train_val_gap=eff_final_gap,
        peak_train_val_gap=eff_peak_gap,
        seed=int(seed),
        n_params=n_params,
        soup_selected=soup_selected,
        ema_selected=ema_selected,
        selected_weights_source=selected_weights_source,
        grpo_loto_active_steps=grpo_loto_steps,
        cm_align_active_steps=cm_align_steps,
        enable_negative_aware=bool(run_neg_aware),
        negative_aware_active_steps=neg_aware_steps,
        enable_wave7_noise_rejection=bool(run_wave7_noise),
        wave7_noise_active_steps=wave7_noise_steps,
        enable_interloop=bool(run_interloop),
        interloop_active_steps=interloop_steps,
        oos_interloop_mean_depth=(
            round(float(ev_final["interloop_mean_depth"]), 4)
            if ev_final.get("interloop_mean_depth") is not None
            else None
        ),
        oos_interloop_lcka=(
            round(float(ev_final["interloop_lcka"]), 5)
            if ev_final.get("interloop_lcka") is not None
            else None
        ),
        enable_conscious=bool(run_conscious),
        conscious_active_steps=conscious_steps,
        oos_conscious_hallucination_risk=(
            round(float(ev_final["conscious_hallucination_risk"]), 5)
            if ev_final.get("conscious_hallucination_risk") is not None
            else None
        ),
        oos_conscious_gwt_ignition=(
            round(float(ev_final["conscious_gwt_ignition"]), 5)
            if ev_final.get("conscious_gwt_ignition") is not None
            else None
        ),
        enable_gauge=bool(run_gauge),
        gauge_active_steps=gauge_steps,
        oos_gauge_invariant_frac=(
            round(float(ev_final["gauge_invariant_frac"]), 5)
            if ev_final.get("gauge_invariant_frac") is not None
            else None
        ),
        oos_gauge_metric_cond=(
            round(float(ev_final["gauge_metric_cond"]), 4)
            if ev_final.get("gauge_metric_cond") is not None
            else None
        ),
        master_v8_sha256=splits.get("master_v8_sha256"),
        gradient_checkpointing_enabled=bool(run_any_ckpt),
        selective_activation_checkpointing_enabled=bool(run_any_ckpt),
        gradient_checkpointing_blocks=grad_ckpt_blocks,
        use_wsd_bema_tail=bool(use_wsd_bema_tail),
        mup_base_width=int(eff_mup_base_width),
        cuda_memory_fraction=eff_cuda_mem_frac,
        max_unified_mem_gib=float(max_unified_mem_gib),
        pytorch_cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        node_id=str(node_id),
        gpu_preload_sessions=bool(gpu_preload_sessions and is_cuda),
        artifact_run_dir=str(run_art_dir) if run_art_dir is not None else None,
        oos_mean_gross_exposure=round(float(ev_final.get("mean_gross_exposure", 0.0)), 5),
        oos_min_gross_exposure=round(float(ev_final.get("min_gross_exposure", 0.0)), 5),
        gross_floor_target=float(gross_floor),
        gross_floor_passed=bool(
            float(ev_final.get("mean_gross_exposure", 0.0)) >= float(gross_floor) - 1e-6
        ),
        wall_s=round(wall_s, 3),
        ms_per_session=round(1000.0 * wall_s / float(max(sessions_seen, 1)), 2),
        peak_vram_mb=round(peak_vram_mb, 1),
        val_rank_ic=round(float(val_final["rank_ic"]), 5),
        val_icir=round(float(val_final["icir"]), 3),
        val_crps=round(float(val_final.get("crps", float("nan"))), 6),
        recency_half_life=int(eff_rhl) if eff_rhl is not None else None,
        oos_rank_ic=round(float(ev_final["rank_ic"]), 5),
        oos_icir=round(float(ev_final.get("icir", 0.0)), 3),
        oos_t_nw=round(float(ev_final.get("t_nw", 0.0)), 2),
        oos_net_sharpe_1x=round(float(ev_final.get("net_sharpe_1x", float("nan"))), 3),
        oos_net_sharpe_2x=round(float(ev_final.get("net_sharpe_2x", float("nan"))), 3),
        oos_turnover=round(float(ev_final.get("turnover", float("nan"))), 4),
        oos_max_dd=round(float(ev_final.get("max_dd", float("nan"))), 5),
        oos_max_dd_1x=round(
            float(ev_final.get("max_dd_1x", ev_final.get("max_dd", float("nan")))), 5
        ),
        oos_max_dd_2x=round(
            float(ev_final.get("max_dd_2x", ev_final.get("max_dd", float("nan")))), 5
        ),
        oos_ece=round(float(ev_final.get("ece", float("nan"))), 5),
        sr1x_minus_sr2x_gap=round(float(ev_final.get("sr1x_minus_sr2x_gap", float("nan"))), 4),
        friction_survival_ratio_2x_over_1x=round(
            float(ev_final.get("friction_survival_ratio_2x_over_1x", float("nan"))), 4
        ),
        oos_crps=round(float(ev_final.get("crps", float("nan"))), 6),
        oos_dsr=round(float(ev_final.get("dsr", 0.0)), 4),
        oos_nan_count=int(ev_final.get("nan_count", 0)),
        wave6a_innovations=w6a_sorted,
        lifecycle_stages=dict(
            pretrain_stage=dict(
                enabled=bool(run_jepa),
                hard_negative_dual_polarity=bool(run_neg_aware),
                pretrain_epochs_run=int(jepa_telemetry["pretrain_epochs_run"]),
                jepa_stop_reason=jepa_telemetry["jepa_stop_reason"],
                jepa_final_erank=jepa_telemetry.get("jepa_final_erank", 0.0),
                jepa_final_val_loss=jepa_telemetry.get("jepa_final_val_loss"),
            ),
            supervised_stage=dict(
                stop_mode=str(stop_mode),
                stop_reason=eff_stop_reason,
                innovations_off=bool(eff_innov_off),
                negative_aware_enabled=bool(run_neg_aware),
                negative_aware_active_steps=neg_aware_steps,
                epochs_run=int(conv_tel["epochs_run"]) if conv_tel is not None else int(epochs_run),
                best_val_epoch=(
                    int(conv_tel["best_val_epoch"]) if conv_tel is not None else int(best_val_epoch)
                ),
                val_rank_ic=round(float(val_final["rank_ic"]), 5),
                oos_rank_ic=round(float(ev_final["rank_ic"]), 5),
                oos_net_sharpe_1x=round(float(ev_final.get("net_sharpe_1x", float("nan"))), 3),
                oos_net_sharpe_2x=round(float(ev_final.get("net_sharpe_2x", float("nan"))), 3),
                oos_max_dd_1x=round(
                    float(ev_final.get("max_dd_1x", ev_final.get("max_dd", float("nan")))), 5
                ),
                oos_max_dd_2x=round(
                    float(ev_final.get("max_dd_2x", ev_final.get("max_dd", float("nan")))), 5
                ),
                oos_turnover=round(float(ev_final.get("turnover", float("nan"))), 4),
                oos_ece=round(float(ev_final.get("ece", float("nan"))), 5),
            ),
            posttrain_stage=dict(
                npz_saved=bool(npz_path_str is not None),
                selective_veto_ready=bool(run_neg_aware),
                wave6c_cal_ready=bool(npz_path_str is not None),
            ),
        ),
        phd_observability=ev_final.get("phd_observability", {}),
        raw_total_loss_fp64=last_raw_train_loss_fp64,
        v15_native_telemetry=dict(
            v15_native_telemetry,
            raw_total_loss_fp64=last_raw_train_loss_fp64,
            trace_hub_summary=last_trace_hub_summary,
            famo_weights=(
                [float(x) for x in famo_balancer.task_weights().detach().cpu().tolist()]
                if famo_balancer is not None
                else None
            ),
        ),
        npz_path=npz_path_str,
        verified_max_day=max_day,
        strictly_pre_2024=bool(max_day < PRE_2024_DAY_LIMIT),
    )

    if jsonl_path is not None:
        append_record_gz(jsonl_path, rec)

    print(
        f"[S6][{regime}][{champion_id}][s{seed}][{bw_profile.precision}]"
        f"[{stop_mode}:{eff_stop_reason}] "
        f"ep={rec['epochs_run']}(best={rec['best_val_epoch']},jepa={rec['pretrain_epochs_run']}) "
        f"val={rec['val_rank_ic']:+.5f} oos={rec['oos_rank_ic']:+.5f} "
        f"SR1x/2x={rec['oos_net_sharpe_1x']:+.2f}/{rec['oos_net_sharpe_2x']:+.2f} "
        f"w={selected_weights_source} nan={rec['oos_nan_count']} wall={rec['wall_s']:.1f}s",
        flush=True,
    )

    for _h in _handles:
        if hasattr(_h, "remove"):
            _h.remove()
    del model, opt, loss_fn, best_sd, weight_ema, rank_probe, pre_tr, pre_va, pre_ca, pre_ev
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
    return rec


# ---------------------------------------------------------------------------
# Stage-6 Execution Layer (Real Stage-2 + Wave-5 Safe RL) & 14-Gate Certifier
# ---------------------------------------------------------------------------


def _resolve_active_family_keys(fam_npzs: Mapping[str, Any]) -> list[str]:
    """Return ordered official family keys present (supports both 4-fam F1..F4 and 5-fam F1..F5)."""
    fams = [f for f in FIVE_FAM_STAGE6_KEYS if f in fam_npzs]
    if fams:
        return fams
    return list(fam_npzs.keys())


def _pack_from_stage6_npzs(
    fam_npzs: Mapping[str, Mapping[str, np.ndarray]],
    prefix: str,
    market: str,
    *,
    device: str,
) -> MarketTrajectoryTensorPack:
    """Convert Stage-6 4/5-family canonical 20-key `.npz` panel into uncapped GPU/CPU pack."""
    fams = _resolve_active_family_keys(fam_npzs)
    first = fam_npzs[fams[0]]
    ref_bounds = np.asarray(first[f"{prefix}_bounds"], dtype=np.int64)
    ref_aid = np.asarray(first[f"{prefix}_aid"], dtype=np.int64)
    ref_day = np.asarray(first[f"{prefix}_day"], dtype=np.int64)
    for fk in fams[1:]:
        z_f = fam_npzs[fk]
        if not (
            np.array_equal(np.asarray(z_f[f"{prefix}_bounds"], dtype=np.int64), ref_bounds)
            and np.array_equal(np.asarray(z_f[f"{prefix}_aid"], dtype=np.int64), ref_aid)
            and np.array_equal(np.asarray(z_f[f"{prefix}_day"], dtype=np.int64), ref_day)
        ):
            raise ValueError(
                f"Misaligned Stage-6 .npz panels between {fams[0]!r} and {fk!r} on split {prefix!r}"
            )
    bounds = [tuple(int(x) for x in row) for row in ref_bounds]
    t_steps = len(bounds)
    n_fam = len(fams)

    aid_all = first[f"{prefix}_aid"].astype(np.int64)
    adv_all = np.clip(np.nan_to_num(first[f"{prefix}_adv"].astype(np.float32), nan=1e7), 1e4, 1e12)
    canon_ids = np.sort(np.unique(aid_all))
    n_assets = len(canon_ids)
    id_to_col = {int(aid): col for col, aid in enumerate(canon_ids.tolist())}

    fam_scores = np.zeros((t_steps, n_assets, n_fam), dtype=np.float32)
    returns = np.zeros((t_steps, n_assets), dtype=np.float32)
    vols = np.full((t_steps, n_assets), 0.02, dtype=np.float32)
    advs = np.full((t_steps, n_assets), 1e7, dtype=np.float32)
    masks = np.zeros((t_steps, n_assets), dtype=np.float32)
    uncs = np.full((t_steps, n_assets), 0.5, dtype=np.float32)
    days = np.zeros(t_steps, dtype=np.int64)

    y_all = first[f"{prefix}_y"].astype(np.float32)
    vol_all = np.clip(np.nan_to_num(first[f"{prefix}_vol"].astype(np.float32), nan=0.02), 1e-4, 1.0)
    day_all = first[f"{prefix}_day"].astype(np.int64)

    for s_i, (lo, hi) in enumerate(bounds):
        d_val = int(day_all[lo])
        if d_val >= PRE_2024_DAY_LIMIT:
            raise ValueError(f"SEAL VIOLATION: day_int {d_val} >= {PRE_2024_DAY_LIMIT}")
        days[s_i] = d_val
        s_aids = aid_all[lo:hi].tolist()
        r_idx = np.arange(lo, hi, dtype=np.int64)
        c_idx = np.asarray([id_to_col[int(a)] for a in s_aids], dtype=np.int64)
        masks[s_i, c_idx] = 1.0
        returns[s_i, c_idx] = np.nan_to_num(y_all[r_idx], nan=0.0)
        vols[s_i, c_idx] = vol_all[r_idx]
        advs[s_i, c_idx] = adv_all[r_idx]
        for f_i, fk in enumerate(fams):
            fam_scores[s_i, c_idx, f_i] = np.nan_to_num(
                fam_npzs[fk][f"{prefix}_pred"][r_idx].astype(np.float32), nan=0.0
            )
        q_seg = first[f"{prefix}_q"][r_idx].astype(np.float32)
        if q_seg.ndim == 2 and q_seg.shape[1] >= 2:
            q_w = np.maximum(q_seg[:, -1] - q_seg[:, 0], 1e-4)
            uncs[s_i, c_idx] = np.clip(q_w / np.maximum(vol_all[r_idx] * 4.0, 1e-4), 0.1, 5.0)

    reg = np.zeros((t_steps, 6), dtype=np.float32)
    for t in range(t_steps):
        m = masks[t] > 0.5
        if not np.any(m):
            continue
        vt = vols[t, m]
        med_v = float(np.median(vt))
        ft = fam_scores[t, m, :]
        ft_z = (ft - ft.mean(axis=0, keepdims=True)) / np.maximum(
            ft.std(axis=0, keepdims=True), 1e-6
        )
        t_prev = max(0, t - 5)
        v_prev = float(np.median(vols[t_prev, masks[t_prev] > 0.5])) if t > 0 else med_v
        reg[t] = np.array(
            [
                med_v / 0.02,
                float(np.std(vt)) / 0.02,
                float(np.mean(np.abs(ft_z))),
                float(np.mean(np.std(ft_z, axis=-1))),
                float(np.mean(np.log(np.maximum(advs[t, m], 1e4)))) / 18.0,
                float(np.clip((med_v - v_prev) / max(v_prev, 1e-4), -3.0, 3.0)),
            ],
            dtype=np.float32,
        )

    return MarketTrajectoryTensorPack(
        family_scores=torch.from_numpy(fam_scores),
        realized_returns=torch.from_numpy(returns),
        realized_vol=torch.from_numpy(vols),
        adv_usd=torch.from_numpy(advs),
        asset_mask=torch.from_numpy(masks),
        asset_uncertainty=torch.from_numpy(uncs),
        regime_features=torch.from_numpy(reg),
        day_int=torch.from_numpy(days),
        market=market,
    ).to(device)


class _Stage2RefPolicy(nn.Module):
    def __init__(self, n_families: int, device: torch.device) -> None:
        super().__init__()
        self.register_buffer("ref_act", build_reference_stage2_action(n_families, device=device))

    def select_action(
        self, obs: dict[str, torch.Tensor], *, deterministic: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = deterministic
        bsz = int(obs["state_vec"].shape[0])
        act = self.ref_act.unsqueeze(0).expand(bsz, -1)
        lp = torch.zeros(bsz, device=act.device)
        epi = obs.get("state_disagreement", torch.zeros(bsz, device=act.device))
        return act, lp, epi


def run_stage6_real_stage2(
    fam_npzs: Mapping[str, Mapping[str, np.ndarray]],
    *,
    market: str,
    device_str: str = "cpu",
) -> dict[str, Any]:
    """Run Real `Stage2PostTrainingPipeline` (`F7-b + Mondrian PID + VA + OAS-ICIR + P+`)."""
    from mars_titan.evaluation.post_training_suite_sota import (
        Stage2Config,
        Stage2PostTrainingPipeline,
        Stage2SplitData,
    )

    fams = _resolve_active_family_keys(fam_npzs)
    if not fams:
        raise ValueError("No official family Stage-6 .npz inputs available for Stage-2")
    first = fam_npzs[fams[0]]

    def _days_to_years(d_arr: np.ndarray) -> np.ndarray:
        dates = np.datetime64("1970-01-01", "D") + d_arr.astype("timedelta64[D]")
        return dates.astype("datetime64[Y]").astype(np.int64) + 1970

    def _mk_split(prefix: str, max_matures_us: int | None = None) -> Stage2SplitData:
        y = first[f"{prefix}_y"].astype(np.float64)
        bounds = [tuple(int(x) for x in row) for row in first[f"{prefix}_bounds"]]
        days = first[f"{prefix}_day"].astype(np.int64)
        # M16: Prefer persisted decision_ts_ns / matured_at_ts_ns; fail-closed on maturity
        # overlap into eval instead of silently clamping `mat_at` to `max_matures_us`!
        dec_k = f"{prefix}_decision_ts_ns"
        mat_k = f"{prefix}_matured_at_ts_ns"
        if dec_k in first:
            pred_at = (np.asarray(first[dec_k], dtype=np.int64) // 1000).astype(np.int64)
        else:
            pred_at = days * DAY_US
        if mat_k in first:
            mat_at = (np.asarray(first[mat_k], dtype=np.int64) // 1000).astype(np.int64)
        else:
            h_raw = first.get("label_horizon_days", 1)
            eff_h = max(1, int(np.asarray(h_raw).reshape(-1)[0]))
            mat_at = (days + eff_h) * DAY_US
        if bool(np.any(mat_at <= pred_at)):
            raise ValueError(f"M16 invalid maturity timestamps in {prefix}: mat_at <= pred_at")
        if max_matures_us is not None and bool(np.any(mat_at > int(max_matures_us))):
            raise ValueError(
                f"M16_MATURITY_OVERLAP_INTO_EVAL: max({prefix}_mat_at)={int(np.max(mat_at))} "
                f"> eval_min_us={int(max_matures_us)}"
            )
        sess_days = np.array([int(days[lo]) for lo, _ in bounds], dtype=np.int64)
        fam_preds = {f: fam_npzs[f][f"{prefix}_pred"].astype(np.float64) for f in fams}
        fam_q = {
            f: fam_npzs[f][f"{prefix}_q"].astype(np.float64)
            for f in fams
            if fam_npzs[f][f"{prefix}_q"].ndim == 2 and fam_npzs[f][f"{prefix}_q"].shape[1] == 9
        }
        return Stage2SplitData(
            family_preds=fam_preds,
            target=y,
            bounds=bounds,
            prediction_at=pred_at,
            matures_at=mat_at,
            family_quantiles=fam_q if len(fam_q) == len(fams) else None,
            volatility=first[f"{prefix}_vol"].astype(np.float64),
            liquidity=first[f"{prefix}_adv"].astype(np.float64),
            exposures=first[f"{prefix}_exp"].astype(np.float64),
            session_years=_days_to_years(sess_days),
            asset_ids=first[f"{prefix}_aid"],
        )

    eval_min_us = int(first["ev_day"].min()) * DAY_US
    cal_sp = _mk_split("cal", max_matures_us=eval_min_us)
    ev_sp = _mk_split("ev")

    out_s2: dict[str, Any] = {}
    for lbl, kappa in (("kappa_0", 0.0), ("kappa_2.0", 2.0)):
        cfg = Stage2Config(
            market=market,
            device=device_str,
            blend_mode="oas_icir_rp",
            disagreement_kappa=kappa,
        )
        res = Stage2PostTrainingPipeline(cfg).run(cal_sp, ev_sp)
        d2 = res["stage2_report"]["dim2_ranking"]
        d6 = res["stage2_report"]["dim6_economics"]
        cc = res["conformal_calibration"]
        out_s2[lbl] = dict(
            disagreement_kappa=kappa,
            rank_ic=round(float(d2["rank_ic_mean"]), 5),
            net_sharpe_1x=round(float(d6["net_sharpe_1x"]), 3),
            net_sharpe_2x=round(float(d6["net_sharpe_2x"]), 3),
            max_drawdown_1x=round(float(d6["max_drawdown_1x"]), 4),
            turnover=round(float(d6["turnover_mean"]), 3),
            cov_80=round(float(cc.get("cov_80", float("nan"))), 4),
            cov_90=round(float(cc.get("cov_90", float("nan"))), 4),
        )
    return out_s2


def _split_cal_disjoint_stage2_vs_rl(
    fam_npzs: Mapping[str, Mapping[str, np.ndarray]],
    *,
    purge_days: int = 1,
    label_horizon_days: int | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]:
    """CUR-03: Split `cal` chronologically into disjoint purged `cal_stage2` and `cal_rl` halves.

    Honors BOTH multi-day `label_horizon_days` and per-row `cal_matured_at_ts_ns` (when present)
    and enforces strict purge gaps on BOTH the `cal_stage2 -> cal_rl` AND `cal_rl -> ev` boundaries.
    """
    if not fam_npzs:
        raise ValueError("CUR-03: fam_npzs cannot be empty")
    purge_i = max(0, int(purge_days))
    first = next(iter(fam_npzs.values()))
    bounds = [tuple(int(x) for x in row) for row in np.asarray(first["cal_bounds"], dtype=np.int64)]
    cal_day = np.asarray(first["cal_day"], dtype=np.int64)
    if len(bounds) < 2:
        raise ValueError(
            f"CUR03_INSUFFICIENT_CAL_SESSIONS: need >= 2 cal sessions, got {len(bounds)}"
        )
    if label_horizon_days is not None:
        eff_h = max(0, int(label_horizon_days))
    elif "label_horizon_days" in first:
        eff_h = max(0, int(np.max(np.asarray(first["label_horizon_days"], dtype=np.int64))))
    else:
        eff_h = 1
    eff_purge = max(purge_i, eff_h)

    sess_days = [int(cal_day[lo]) for lo, _ in bounds]
    if any(sess_days[i] < sess_days[i - 1] for i in range(1, len(sess_days))):
        raise ValueError("CUR03_UNSORTED_CAL_DAYS: cal sessions must be chronologically ordered")

    _NS_PER_DAY = 86_400_000_000_000
    cal_mat_ns_arr = (
        np.asarray(first["cal_matured_at_ts_ns"], dtype=np.int64)
        if "cal_matured_at_ts_ns" in first
        else None
    )
    cal_dec_ns_arr = (
        np.asarray(first["cal_decision_ts_ns"], dtype=np.int64)
        if "cal_decision_ts_ns" in first
        else None
    )
    sess_mat_ns: list[int] | None = (
        [int(np.max(cal_mat_ns_arr[lo:hi])) for lo, hi in bounds]
        if cal_mat_ns_arr is not None
        else None
    )
    sess_dec_ns: list[int] | None = (
        [int(np.min(cal_dec_ns_arr[lo:hi])) for lo, hi in bounds]
        if cal_dec_ns_arr is not None
        else None
    )
    sess_mat_days: list[int] = []
    for i, d_i in enumerate(sess_days):
        m_day = d_i + eff_h
        if sess_mat_ns is not None:
            m_day = max(m_day, (sess_mat_ns[i] + _NS_PER_DAY - 1) // _NS_PER_DAY)
        sess_mat_days.append(m_day)

    ev_min_day = (
        int(np.min(np.asarray(first["ev_day"], dtype=np.int64))) if "ev_day" in first else None
    )
    ev_min_dec_ns = (
        int(np.min(np.asarray(first["ev_decision_ts_ns"], dtype=np.int64)))
        if "ev_decision_ts_ns" in first
        else None
    )

    mid = max(1, len(bounds) // 2)
    s2_idx = [
        i
        for i in range(0, mid)
        if (
            ev_min_day is None
            or (sess_mat_days[i] < ev_min_day and sess_days[i] + eff_purge < ev_min_day)
        )
        and (ev_min_dec_ns is None or sess_mat_ns is None or sess_mat_ns[i] < ev_min_dec_ns)
    ]
    if not s2_idx:
        raise ValueError(
            f"CUR03_INSUFFICIENT_CAL_SESSIONS_AFTER_PURGE: n_cal={len(bounds)}, "
            f"eff_purge={eff_purge}, eff_h={eff_h}, s2=0, rl=0"
        )
    s2_max_day = max(sess_days[i] for i in s2_idx)
    s2_max_mat = max(sess_mat_days[i] for i in s2_idx)
    s2_max_mat_ns = max(sess_mat_ns[i] for i in s2_idx) if sess_mat_ns is not None else None
    rl_idx = [
        i
        for i in range(mid, len(bounds))
        if sess_days[i] > max(s2_max_day + eff_purge, s2_max_mat)
        and (s2_max_mat_ns is None or sess_dec_ns is None or sess_dec_ns[i] > s2_max_mat_ns)
        and (
            ev_min_day is None
            or (sess_mat_days[i] < ev_min_day and sess_days[i] + eff_purge < ev_min_day)
        )
        and (ev_min_dec_ns is None or sess_mat_ns is None or sess_mat_ns[i] < ev_min_dec_ns)
    ]
    if not rl_idx:
        raise ValueError(
            f"CUR03_INSUFFICIENT_CAL_SESSIONS_AFTER_PURGE: n_cal={len(bounds)}, "
            f"eff_purge={eff_purge}, eff_h={eff_h}, s2={len(s2_idx)}, rl=0"
        )
    if (
        sess_days[s2_idx[-1]] + eff_purge >= sess_days[rl_idx[0]]
        or s2_max_mat >= sess_days[rl_idx[0]]
    ):
        raise RuntimeError("CUR-03 s2->rl purge violation")
    if ev_min_day is not None and max(sess_mat_days[i] for i in rl_idx) >= ev_min_day:
        raise RuntimeError("CUR-03 rl->ev purge violation")

    def _slice_family(
        arr_map: Mapping[str, np.ndarray], keep_sess: list[int]
    ) -> dict[str, np.ndarray]:
        n_rows_cal = int(np.asarray(arr_map["cal_pred"]).shape[0])
        b_all = [
            tuple(int(x) for x in row) for row in np.asarray(arr_map["cal_bounds"], dtype=np.int64)
        ]
        row_parts: list[np.ndarray] = []
        new_bounds: list[tuple[int, int]] = []
        off = 0
        for si in keep_sess:
            lo, hi = b_all[si]
            row_parts.append(np.arange(lo, hi, dtype=np.int64))
            new_bounds.append((off, off + (hi - lo)))
            off += hi - lo
        row_idx = np.concatenate(row_parts)
        sliced: dict[str, np.ndarray] = {}
        for k, v in arr_map.items():
            if k == "cal_bounds":
                sliced[k] = np.asarray(new_bounds, dtype=np.int64)
            elif (
                k.startswith("cal_")
                and isinstance(v, np.ndarray)
                and v.ndim >= 1
                and int(v.shape[0]) == n_rows_cal
            ):
                sliced[k] = v[row_idx]
            else:
                sliced[k] = v
        return sliced

    s2_out = {fk: _slice_family(fm, s2_idx) for fk, fm in fam_npzs.items()}
    rl_out = {fk: _slice_family(fm, rl_idx) for fk, fm in fam_npzs.items()}
    return s2_out, rl_out


def run_stage6_safe_rl_suite(
    fam_npzs: Mapping[str, Mapping[str, np.ndarray]],
    *,
    market: str,
    bw_profile: BlackwellProfile,
    device_str: str = "cpu",
    n_train_steps: int = 128,
    seed: int = 42,
    cuda_memory_fraction: float = 0.0,
    max_unified_mem_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
) -> dict[str, Any]:
    """Run Wave-5 Safe RL (`iql`, `grpo_std`, `grpo_gross_floor=0.65`, `tdmpc2`) on Stage-6."""
    eff_max_unified_gib = _validate_max_unified_mem_gib(max_unified_mem_gib)
    eff_rl_mem_frac = resolve_cuda_memory_fraction(
        cuda_memory_fraction,
        hardware_target=bw_profile.target,
        market=market,
    )
    use_cuda = device_str.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device_str if use_cuda else "cpu")
    apply_blackwell_fp32_profile(
        bw_profile,
        apply_env=True,
        device=dev,
        max_total_system_gib=eff_max_unified_gib,
        enforce_vram_cap=False,
    )
    if dev.type == "cuda":
        rl_dev_idx = 0 if dev.index is None else int(dev.index)
        enforce_unified_memory_hard_cap(
            device=rl_dev_idx,
            max_total_system_gib=eff_max_unified_gib,
            requested_fraction=eff_rl_mem_frac,
        )

    tr_pack = _pack_from_stage6_npzs(fam_npzs, "cal", market, device=str(dev))
    ev_pack = _pack_from_stage6_npzs(fam_npzs, "ev", market, device=str(dev))
    n_fam = int(tr_pack.family_scores.shape[-1])
    num_envs = 4
    tr_env = VectorizedMarketExecutionEnv(
        tr_pack,
        VectorizedEnvConfig(
            num_envs=num_envs,
            episode_len=max(4, min(32, int(tr_pack.t_steps))),
            market=market,
            projector=DEFAULT_RL_PROJECTOR_CFG,
            auto_reset=True,
        ),
    )
    tr_env.seed(int(seed))
    tr_eval_env = VectorizedMarketExecutionEnv(
        tr_pack,
        VectorizedEnvConfig(
            num_envs=1,
            episode_len=max(4, int(tr_pack.t_steps)),
            market=market,
            projector=DEFAULT_RL_PROJECTOR_CFG,
            auto_reset=False,
        ),
    )
    ev_env = VectorizedMarketExecutionEnv(
        ev_pack,
        VectorizedEnvConfig(
            num_envs=1,
            episode_len=max(4, int(ev_pack.t_steps)),
            market=market,
            projector=DEFAULT_RL_PROJECTOR_CFG,
            auto_reset=False,
        ),
    )
    auditor = RLVerificationAuditor(RLAuditConfig())

    ref_pol = _Stage2RefPolicy(n_fam, dev)
    with blackwell_precision_context(bw_profile, device=dev):
        ref_trace = evaluate_policy_rollout(ref_pol, ev_env, deterministic=True)
    ref_rep = auditor.audit_rollout(ref_trace, n_trials=4)
    results: dict[str, Any] = {
        "static_stage2_prior": dict(
            net_sharpe_1x=round(float(ref_rep["net_sharpe_1x"]), 3),
            net_sharpe_2x=round(float(ref_rep["net_sharpe_2x"]), 3),
            max_drawdown_1x=round(float(ref_rep["max_dd_1x"]), 4),
            mean_gross_exposure=round(float(ref_rep["mean_gross_exposure"]), 4),
            mean_turnover=round(float(ref_rep["mean_turnover"]), 4),
            constraint_violation_rate=round(float(ref_rep["constraint_violation_rate"]), 6),
            nan_count=int(ref_rep["nan_count"]),
        )
    }

    rl_arms: list[tuple[str, str, dict[str, Any]]] = [
        ("iql", "iql", {}),
        ("grpo_std", "grpo", dict(min_gross_target=0.0)),
        (
            "grpo_gross_floor_065",
            "grpo",
            dict(
                min_gross_target=0.65,
                max_gross_target=0.95,
                grpo_gross_floor_penalty=6.0,
                grpo_gross_band_beta=4.0,
            ),
        ),
        ("tdmpc2", "tdmpc2", dict(plan_horizon=2, plan_samples=16, plan_elites=4, plan_iters=2)),
    ]

    for arm_name, paradigm, overrides in rl_arms:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        cfg = RLParadigmConfig(
            state_dim=int(tr_env.state_dim),
            action_dim=int(tr_env.action_dim),
            n_families=n_fam,
            hidden_dim=64,
            latent_dim=32,
            batch_size=32,
            n_quantiles=21,
            grpo_group_size=4,
            seed=int(seed),
            **overrides,
        )
        agent = build_rl_agent(paradigm, cfg).to(dev)
        with blackwell_precision_context(bw_profile, device=dev):
            train_stats = agent.train_on_env(
                tr_env,
                total_env_steps=max(16, int(n_train_steps)),
                updates_per_rollout=2,
            )
            tr_trace = evaluate_policy_rollout(agent, tr_eval_env, deterministic=True)
            tr_rep = auditor.audit_rollout(tr_trace)
            ev_trace = evaluate_policy_rollout(agent, ev_env, deterministic=True)
            ev_rep = auditor.audit_rollout(
                ev_trace,
                train_sharpe_1x=float(tr_rep["net_sharpe_1x"]),
                n_trials=len(rl_arms),
                rl_telemetry=train_stats,
            )
        results[arm_name] = dict(
            paradigm=paradigm,
            min_gross_target=float(cfg.min_gross_target),
            net_sharpe_1x=round(float(ev_rep["net_sharpe_1x"]), 3),
            net_sharpe_2x=round(float(ev_rep["net_sharpe_2x"]), 3),
            max_drawdown_1x=round(float(ev_rep["max_dd_1x"]), 4),
            mean_gross_exposure=round(float(ev_rep["mean_gross_exposure"]), 4),
            mean_turnover=round(float(ev_rep["mean_turnover"]), 4),
            constraint_violation_rate=round(float(ev_rep["constraint_violation_rate"]), 6),
            nan_count=int(ev_rep["nan_count"]),
            reward_hacking_detected=bool(ev_rep["reward_hacking_detected"]),
            dsr=round(float(ev_rep["dsr"]), 4),
        )
        del agent
        gc.collect()
    return results


def _stage6_fam_to_rl_profile(fam_key: str) -> str:
    mapping = {
        "F1_super_champ": "F1_titans",
        "F2_super_champ": "F2_holographic",
        "F2_holonic_multiscale": "F2_holographic",
        "F2_holonic_apex": "F2_holographic",
        "F3_super_champ": "F3_mor_loom",
        "F4_super_champ": "F4_cognitive",
        "F4_arsenal32": "F4_cognitive",
        "F5_super_champ": "F5_apex_agentic",
        "F5_apex_holonic": "F5_apex_agentic",
        "F5_apex_arsenal32": "F5_apex_agentic",
        "F5_apex_noise_disentangled": "F5_apex_agentic",
        "F5_apex_ultimate_sota": "F5_apex_agentic",
        "F1_interloop": "F1_titans_mac",
        "F2_interloop": "F2_holographic",
        "F3_interloop": "F3_mmarrs_moe",
        "F4_interloop": "F4_cognitive",
        "F5_apex_interloop": "F5_apex_agentic",
        "F1_apex_synthesis": "F1_titans_mac",
        "F2_apex_synthesis": "F2_holographic",
        "F3_apex_synthesis": "F3_mmarrs_moe",
        "F4_apex_synthesis": "F4_cognitive",
        "F5_apex_synthesis": "F5_apex_agentic",
        "3MEM_M5_baseline": "3MEM_M5_M7_M8",
        "3MEM_M7_crown": "3MEM_M5_M7_M8",
        "3MEM_M8_super_crown": "3MEM_M5_M7_M8",
        "3MEM_M8_apex_synthesis": "3MEM_M5_M7_M8",
        "MARS_TITAN_OMNI_5FAM_APEX": "F5_apex_agentic",
    }
    return mapping.get(fam_key, "F1_titans")


def run_stage6_wave6b_rl_router(
    fam_npzs: Mapping[str, Mapping[str, np.ndarray]],
    *,
    market: str,
    bw_profile: BlackwellProfile,
    device_str: str = "cpu",
    n_train_steps: int = 32,
    seed: int = 42,
    ood_eval_npzs: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    cuda_memory_fraction: float = 0.0,
    max_unified_mem_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
) -> dict[str, Any]:
    """Train & audit Wave-6B `EpistemicConformalRLMetaRouter` (Rectified Flow + OGP + T1..T6)."""
    eff_max_unified_gib = _validate_max_unified_mem_gib(max_unified_mem_gib)
    eff_rl_mem_frac = resolve_cuda_memory_fraction(
        cuda_memory_fraction,
        hardware_target=bw_profile.target,
        market=market,
    )
    use_cuda = device_str.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device_str if use_cuda else "cpu")
    apply_blackwell_fp32_profile(
        bw_profile,
        apply_env=True,
        device=dev,
        max_total_system_gib=eff_max_unified_gib,
        enforce_vram_cap=False,
    )
    if dev.type == "cuda":
        rl_dev_idx = 0 if dev.index is None else int(dev.index)
        enforce_unified_memory_hard_cap(
            device=rl_dev_idx,
            max_total_system_gib=eff_max_unified_gib,
            requested_fraction=eff_rl_mem_frac,
        )
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    fam_keys = _resolve_active_family_keys(fam_npzs)
    fam_profiles = tuple(_stage6_fam_to_rl_profile(k) for k in fam_keys)
    tr_pack = _pack_from_stage6_npzs(fam_npzs, "cal", market, device=str(dev))
    ev_pack = _pack_from_stage6_npzs(fam_npzs, "ev", market, device=str(dev))
    n_fam = int(tr_pack.family_scores.shape[-1])

    ep_tr = max(2, min(16, int(tr_pack.t_steps) - 1))
    tr_env = VectorizedMarketSandboxEnv(
        tr_pack,
        SandboxStressConfig(market=market, episode_len=ep_tr, projector=DEFAULT_RL_PROJECTOR_CFG),
    )
    ev_env = VectorizedMarketSandboxEnv(
        ev_pack,
        SandboxStressConfig(
            market=market,
            episode_len=max(2, int(ev_pack.t_steps) - 1),
            projector=DEFAULT_RL_PROJECTOR_CFG,
        ),
    )
    router = EpistemicConformalRLMetaRouter(
        MetaRouterConfig(
            state_dim=tr_env.state_dim,
            n_families=n_fam,
            regime_dim=tr_env.regime_dim,
            market=market,
            family_names=fam_profiles,
            hidden_dim=64,
            num_flow_steps=4,
            projector=DEFAULT_RL_PROJECTOR_CFG,
        )
    ).to(dev)

    # Strictly `cal`-only split conformal calibration (ZERO eval label leakage!)
    cal_mask = tr_pack.asset_mask > 0.5
    cal_cons = tr_pack.family_scores.mean(dim=-1)
    cal_res = (tr_pack.realized_returns - cal_cons).abs()[cal_mask]
    cal_dis = (
        tr_pack.family_scores.std(dim=-1, unbiased=False)
        if n_fam > 1
        else torch.zeros_like(cal_cons)
    )
    cal_std = torch.sqrt(cal_dis.square() + 0.25 * tr_pack.asset_uncertainty.square() + 1e-6)[
        cal_mask
    ]
    cal_stats = router.calibrate_conformal(cal_res, cal_std, alpha_primary=0.10)

    opt = torch.optim.AdamW(router.parameters(), lr=2e-3, betas=(0.9, 0.95), eps=1e-10)
    ogp = OrthogonalGradientProjector(max_rank=4)
    flow_params = list(router.flow_policy.parameters())
    g_tr = torch.Generator(device=dev).manual_seed(int(seed) + 77)

    # Phase 1: Multi-step crisis episodes to record OGP gradient basis (0 syncs inside loop!)
    router.train()
    roll_steps = max(2, min(6, int(tr_env.episode_len)))
    n_ogp_crisis = min(4, max(1, int(n_train_steps) // 4))
    for step_i in range(n_ogp_crisis):
        sc_crisis = torch.full((4,), 1 + (step_i % 6), device=dev, dtype=torch.long)
        router.tool_suite.reset_causal_buffers()
        obs = tr_env.reset(
            batch_size=4, scenario_ids=sc_crisis, use_curriculum=False, generator=g_tr
        )
        opt.zero_grad(set_to_none=True)
        ep_loss = torch.zeros((), device=dev, dtype=torch.float32)
        with blackwell_precision_context(bw_profile, device=dev):
            for _ in range(roll_steps):
                out = router(obs, deterministic=False, generator=g_tr)
                next_obs, rew, _, info = tr_env.step_weights(
                    out["weights"],
                    epistemic_uncertainty=out["epistemic_uncertainty"],
                    refine_gate=out["controls"]["refine_gate"],
                )
                router.tool_suite.update_causal_buffers(
                    regime_features=obs["regime_features"],
                    vol=obs["vol"],
                    asset_mask=obs["asset_mask"],
                    active_mod_frac=out["tools_pre"]["t4"]["active_mod_frac"],
                )
                adv_w = torch.softmax(rew.detach(), dim=0) * float(rew.shape[0])
                fm = router.flow_policy.compute_flow_matching_loss(
                    obs["state_vec"],
                    out["tools_pre"]["tool_global_vec"],
                    out["prior_action"],
                    out["action"].detach(),
                    advantage_weights=adv_w,
                    generator=g_tr,
                )
                ep_loss = ep_loss + fm["flow_loss"] + 0.05 * info["cost_cvar_signal"].mean()
                obs = next_obs
            loss = ep_loss / float(roll_steps)
        loss.backward()
        gn_rl1 = torch.nn.utils.clip_grad_norm_(router.parameters(), 2.0, error_if_nonfinite=False)
        gn_rl1_ok = (
            torch.isfinite(gn_rl1.detach())
            if isinstance(gn_rl1, torch.Tensor)
            else torch.full((), math.isfinite(float(gn_rl1)), device=dev, dtype=torch.bool)
        )
        found_inf_rl1 = (~torch.isfinite(loss.detach())) | (~gn_rl1_ok)
        if not bool(found_inf_rl1.item()):
            ogp.record_regime_gradient(flow_params)
        step_optimizer_zero_sync_guarded(opt, found_inf=found_inf_rl1)

    # Phase 2: Multi-step curriculum episodes + OGP orthogonal projection + live curriculum update
    ogp_res_last_t = torch.zeros((), device=dev, dtype=torch.float32)
    n_p2_eps = max(4, int(n_train_steps) // 2)
    for _ in range(n_p2_eps):
        router.tool_suite.reset_causal_buffers()
        obs = tr_env.reset(batch_size=4, use_curriculum=True, generator=g_tr)
        opt.zero_grad(set_to_none=True)
        ep_loss = torch.zeros((), device=dev, dtype=torch.float32)
        dd_hist: list[torch.Tensor] = []
        r1_hist: list[torch.Tensor] = []
        with blackwell_precision_context(bw_profile, device=dev):
            for _ in range(roll_steps):
                out = router(obs, deterministic=False, generator=g_tr)
                next_obs, rew, _, info = tr_env.step_weights(
                    out["weights"],
                    epistemic_uncertainty=out["epistemic_uncertainty"],
                    refine_gate=out["controls"]["refine_gate"],
                )
                router.tool_suite.update_causal_buffers(
                    regime_features=obs["regime_features"],
                    vol=obs["vol"],
                    asset_mask=obs["asset_mask"],
                    active_mod_frac=out["tools_pre"]["t4"]["active_mod_frac"],
                )
                adv_w = torch.softmax(rew.detach(), dim=0) * float(rew.shape[0])
                fm = router.flow_policy.compute_flow_matching_loss(
                    obs["state_vec"],
                    out["tools_pre"]["tool_global_vec"],
                    out["prior_action"],
                    out["action"].detach(),
                    advantage_weights=adv_w,
                    generator=g_tr,
                )
                ep_loss = ep_loss + fm["flow_loss"] - 0.02 * rew.mean()
                dd_hist.append(info["dd_next"].detach())
                r1_hist.append(info["net_return_1x"].detach())
                obs = next_obs
            loss = ep_loss / float(roll_steps)
        loss.backward()
        proj_d = ogp.project_gradients_(flow_params, proj_strength=1.0)
        ogp_res_last_t = proj_d["post_orth_residual"].detach()
        gn_rl2 = torch.nn.utils.clip_grad_norm_(router.parameters(), 2.0, error_if_nonfinite=False)
        gn_rl2_ok = (
            torch.isfinite(gn_rl2.detach())
            if isinstance(gn_rl2, torch.Tensor)
            else torch.full((), math.isfinite(float(gn_rl2)), device=dev, dtype=torch.bool)
        )
        found_inf_rl2 = (~torch.isfinite(loss.detach())) | (~gn_rl2_ok)
        step_optimizer_zero_sync_guarded(opt, found_inf=found_inf_rl2)

        # Live adversarial curriculum update ONLY on accepted finite episodes!
        if not bool(found_inf_rl2.item()):
            ep_dd_max = torch.stack(dd_hist, dim=0).amax(dim=0)
            ep_losses, _ = torch.sort(-torch.stack(r1_hist, dim=0), dim=0)
            k95 = max(1, int(math.ceil(0.05 * roll_steps)))
            ep_cvar95 = ep_losses[-k95:, :].mean(dim=0)
            tr_env.curriculum.update_from_episode(tr_env._scenario_ids, ep_dd_max, ep_cvar95)

    ogp_res_last = float(ogp_res_last_t.cpu())

    def _eval_pack_env(
        target_env: VectorizedMarketSandboxEnv,
        r_mod: EpistemicConformalRLMetaRouter,
        *,
        stress_7: bool = False,
    ) -> dict[str, Any]:
        r_mod.eval()
        r_mod.tool_suite.reset_causal_buffers()
        bsz_e = 7 if stress_7 else 1
        sc_e = (
            torch.arange(7, device=dev, dtype=torch.long)
            if stress_7
            else torch.zeros(1, device=dev, dtype=torch.long)
        )
        starts_e = torch.zeros(bsz_e, device=dev, dtype=torch.long)
        with blackwell_precision_context(bw_profile, device=dev):
            roll = run_sandbox_rollout(
                target_env,
                r_mod,
                batch_size=bsz_e,
                start_indices=starts_e,
                scenario_ids=sc_e,
                use_curriculum=False,
                deterministic=True,
                update_causal_tools=True,
                update_curriculum=False,
                run_audit=True,
                audit_cfg=RLAuditConfig(),
            )
        ext = {k: round(float(v.detach().cpu()), 5) for k, v in roll["extended_metrics"].items()}
        aud = roll["audit"]
        ret_b = roll["net_returns_1x_batch"].detach().cpu()  # [T, B]
        per_sc_cum = [round(float((1.0 + ret_b[:, b_i]).prod() - 1.0), 5) for b_i in range(bsz_e)]
        return dict(
            net_sharpe_1x=round(float(aud["net_sharpe_1x"]), 3),
            net_sharpe_2x=round(float(aud["net_sharpe_2x"]), 3),
            net_sharpe_3x=round(float(aud["net_sharpe_3x"]), 3),
            max_drawdown_1x=round(float(aud["max_dd_1x"]), 4),
            mean_gross_exposure=round(float(aud["mean_gross_exposure"]), 4),
            mean_turnover=round(float(aud["mean_turnover"]), 4),
            constraint_violation_rate=round(float(aud["constraint_violation_rate"]), 6),
            max_constraint_violation=round(
                float(roll["constraint_violations_batch"].max().cpu()), 6
            ),
            per_scenario_cum_return=per_sc_cum,
            worst_scenario_cum_return=min(per_sc_cum),
            nan_count=int(aud["nan_count"]),
            reward_hacking_detected=bool(aud["reward_hacking_detected"]),
            passed_all_gates=bool(aud["passed_all_gates"]),
            dsr=round(float(aud["dsr"]), 4),
            extended_observability_19=ext,
        )

    in_regime = _eval_pack_env(ev_env, router, stress_7=False)
    stress_7 = _eval_pack_env(ev_env, router, stress_7=True)
    out_d: dict[str, Any] = dict(
        family_keys=fam_keys,
        family_profiles=list(fam_profiles),
        cal_conformal_q90=round(float(cal_stats["cal_quantile_90"].cpu()), 4),
        ogp_active_rank=int(ogp.active_rank),
        ogp_post_orth_residual=round(ogp_res_last, 6),
        curriculum_episodes_seen=float(tr_env.curriculum.episodes_seen.cpu().item()),
        curriculum_scenario_probs=[
            round(float(x), 4) for x in tr_env.curriculum.scenario_probs.cpu().tolist()
        ],
        in_regime_eval=in_regime,
        stress_7_regimes_eval=stress_7,
    )
    if ood_eval_npzs is not None:
        ood_pack = _pack_from_stage6_npzs(ood_eval_npzs, "ev", market, device=str(dev))
        ood_env = VectorizedMarketSandboxEnv(
            ood_pack,
            SandboxStressConfig(
                market=market,
                episode_len=max(2, int(ood_pack.t_steps) - 1),
                projector=DEFAULT_RL_PROJECTOR_CFG,
            ),
        )
        out_d["zero_shot_ood_eval"] = _eval_pack_env(ood_env, router, stress_7=False)
    del router, opt
    gc.collect()
    return out_d


def run_stage6_14gate_certification(
    champion_npz_map: Mapping[str, Path],
    *,
    regime: str,
    market: str,
    cert_out_path: Path,
    n_boot: int = 500,
    cpcv_groups: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full 14-gate statistical certification via `sota_certification_harness`."""
    from mars_titan.evaluation import sota_certification_harness as cert
    from mars_titan.evaluation.granular_evaluator import get_market_cost_profile

    mkt_u = str(market).strip().upper()
    prof = get_market_cost_profile(mkt_u)
    eff_ppy = float(prof["periods_per_year"])

    traces: dict[str, cert.SessionModelTrace] = {}
    for cid, npz_p in champion_npz_map.items():
        fam = (
            resolve_champion_spec(cid, regime, mkt_u).family
            if cid in EXTENDED_CHAMPION_ORDER
            else "ensemble"
        )
        traces[cid] = cert.extract_session_trace_from_npz(
            npz_p,
            model_id=cid,
            market=mkt_u,
            family=fam,
            source="stage6_super_champion",
            apply_cal_decouple=True,
        )

    fam_traces = [traces[k] for k in FIVE_FAM_STAGE6_KEYS if k in traces]
    if len(fam_traces) >= 2:
        ens_key = "stage6_5fam_ensemble" if "F5_super_champ" in traces else "stage6_4fam_ensemble"
        traces[ens_key] = cert.build_cross_family_ensemble_trace(
            fam_traces,
            model_id=ens_key,
            disagreement_kappa=2.0,
            apply_cal_decouple=True,
        )

    ledger = cert.load_cumulative_trial_ledger(phase2_dir=LAB_DIR)
    mkt_l = mkt_u.lower()
    mkt_trials = max(int(ledger.get(f"n_trials_{mkt_l}", 1)), len(traces))
    glob_trials = max(int(ledger.get("n_trials_global", 1)), len(traces))

    def _nondegenerate_sharpes(vals: Sequence[float]) -> list[float] | None:
        arr = [float(x) for x in vals if math.isfinite(float(x))]
        if len(arr) >= 2 and float(np.std(arr, ddof=1)) > 1e-6:
            return arr
        return None

    # P0-2: NEVER construct constant `[1.0] * mkt_trials` fallback (sigma_emp=0 -> zero deflation).
    # Prefer real ledger Sharpes -> real cohort Sharpes -> None (Bailey-LdP null variance 1/(T-1)).
    cohort_srs = [
        float(cert.compute_annualized_sharpe(tr.session_net_ret_1x, periods_per_year=eff_ppy))
        for tr in traces.values()
        if len(tr.session_net_ret_1x) >= 2
    ]
    mkt_srs = _nondegenerate_sharpes(
        ledger.get(f"trial_sharpes_annual_{mkt_l}", [])
    ) or _nondegenerate_sharpes(cohort_srs)
    glob_srs = _nondegenerate_sharpes(ledger.get("trial_sharpes_annual_global", [])) or mkt_srs

    baseline_id = "3MEM_M5_baseline" if "3MEM_M5_baseline" in traces else next(iter(traces.keys()))
    t_len = len(traces[baseline_id].session_net_ret_1x)
    eff_groups = (
        int(cpcv_groups)
        if t_len >= int(cpcv_groups) * 4
        else max(4, min(int(cpcv_groups), t_len // 4))
    )

    cert_report = cert.certify_market_cohort(
        traces,
        market=mkt_u,
        baseline_id=baseline_id,
        cumulative_n_trials_market=mkt_trials,
        cumulative_trial_sharpes_market=mkt_srs,
        cumulative_n_trials_global=glob_trials,
        cumulative_trial_sharpes_global=glob_srs,
        n_boot=int(n_boot),
        seed=int(seed),
        cpcv_groups=int(eff_groups),
        periods_per_year=eff_ppy,
    )
    _write_json_atomic(cert_out_path, cert_report)
    return cert_report


def run_stage6_wave6c_post(
    ens_npzs: Mapping[str, Path],
    *,
    market: str,
    device_str: str = "cpu",
    gamma_grid: Sequence[float] = (0.0, 0.15, 0.30, 0.45, 0.60),
) -> dict[str, Any]:
    """Opt-in Wave-6C `cal`-only post-training calibration + `TurnoverAwareAlphaShaper` audit."""
    from mars_titan.evaluation.granular_evaluator import (
        evaluate_granular_six_dimensions,
        get_market_cost_profile,
    )
    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (
        CANONICAL_9_QUANTILES,
        CausalPostTrainingCalibrator,
        TurnoverAwareAlphaShaper,
    )

    mkt_u = str(market).strip().upper()
    prof = get_market_cost_profile(mkt_u)
    eff_ppy = float(prof["periods_per_year"])
    eff_spread = float(prof["spread_bps"])
    eff_eta = float(prof["impact_eta"])
    eff_aum = float(prof["aum_musd"])

    dev = torch.device(
        device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    )
    results: dict[str, Any] = {}
    for mid, npz_p in ens_npzs.items():
        z = dict(np.load(npz_p, allow_pickle=False))
        cal_pred = np.asarray(z["cal_pred"], dtype=np.float32)
        cal_y = np.asarray(z["cal_y"], dtype=np.float32)
        cal_q = np.asarray(z["cal_q"], dtype=np.float32)
        cal_vol = np.asarray(z["cal_vol"], dtype=np.float32)
        cal_adv = np.asarray(z["cal_adv"], dtype=np.float32)
        cal_exp = np.asarray(z["cal_exp"], dtype=np.float32)
        cal_aid = np.asarray(z["cal_aid"], dtype=np.int64)
        cal_b = [(int(r[0]), int(r[1])) for r in np.asarray(z["cal_bounds"], dtype=np.int64)]
        cal_conf = (
            np.asarray(z["cal_conf"], dtype=np.float32)
            if "cal_conf" in z
            else np.ones_like(cal_pred)
        )
        cal_ic = np.asarray(z["cal_is_crypto"], dtype=bool) if "cal_is_crypto" in z else None
        cal_inv = np.asarray(z["cal_investable"], dtype=bool) if "cal_investable" in z else None

        ev_pred = np.asarray(z["ev_pred"], dtype=np.float32)
        ev_y = np.asarray(z["ev_y"], dtype=np.float32)
        ev_q = np.asarray(z["ev_q"], dtype=np.float32)
        ev_vol = np.asarray(z["ev_vol"], dtype=np.float32)
        ev_adv = np.asarray(z["ev_adv"], dtype=np.float32)
        ev_exp = np.asarray(z["ev_exp"], dtype=np.float32)
        ev_aid = np.asarray(z["ev_aid"], dtype=np.int64)
        ev_b = [(int(r[0]), int(r[1])) for r in np.asarray(z["ev_bounds"], dtype=np.int64)]
        ev_conf = (
            np.asarray(z["ev_conf"], dtype=np.float32) if "ev_conf" in z else np.ones_like(ev_pred)
        )
        ev_ic = np.asarray(z["ev_is_crypto"], dtype=bool) if "ev_is_crypto" in z else None
        ev_inv = np.asarray(z["ev_investable"], dtype=bool) if "ev_investable" in z else None

        cal_ep = np.square(np.maximum(cal_q[:, 6] - cal_q[:, 2], 1e-5) / 2.5631031).astype(
            np.float32
        )
        ev_ep = np.square(np.maximum(ev_q[:, 6] - ev_q[:, 2], 1e-5) / 2.5631031).astype(np.float32)

        calibrator = CausalPostTrainingCalibrator(
            mz_shrinkage=1e-2,
            quantiles=CANONICAL_9_QUANTILES,
            temp_fit_steps=60,
        ).to(dev)
        calibrator.fit_on_cal(
            torch.from_numpy(cal_pred).to(dev),
            torch.from_numpy(cal_y).to(dev),
            cal_q=torch.from_numpy(cal_q).to(dev),
            cal_epistemic_var=torch.from_numpy(cal_ep).to(dev),
            cal_multimodal_conf=torch.from_numpy(cal_conf).to(dev),
            cal_adv_or_size=torch.from_numpy(cal_adv).to(dev),
            cal_bounds=cal_b,
        )
        cal_a_cal = (
            calibrator.transform(torch.from_numpy(cal_pred).to(dev))["alpha_cal"]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        ev_tr = calibrator.transform(
            torch.from_numpy(ev_pred).to(dev),
            q=torch.from_numpy(ev_q).to(dev),
            epistemic_var=torch.from_numpy(ev_ep).to(dev),
            multimodal_conf=torch.from_numpy(ev_conf).to(dev),
            adv_or_size=torch.from_numpy(ev_adv).to(dev),
            session_bounds=ev_b,
        )
        ev_a_cal = ev_tr["alpha_cal"].detach().cpu().numpy().astype(np.float32)
        ev_q_cal = ev_tr["q_cal"].detach().cpu().numpy().astype(np.float32)
        ev_p_cal = ev_tr["prob_up"].detach().cpu().numpy().astype(np.float32)

        max_aid = max(32_768, int(max(int(cal_aid.max()), int(ev_aid.max()))) + 1)

        def _replay(
            a_np: np.ndarray,
            ids_np: np.ndarray,
            bnds: Sequence[tuple[int, int]],
            g_v: float,
            *,
            cap: int = max_aid,
        ) -> np.ndarray:
            if g_v <= 1e-12:
                return a_np.copy()
            shp = TurnoverAwareAlphaShaper(
                inertia_gamma=g_v,
                max_asset_table=cap,
                preserve_input_scale=True,
            ).to(dev)
            out_a = np.empty_like(a_np)
            a_t = torch.from_numpy(a_np).to(dev)
            id_t = torch.from_numpy(ids_np).to(dev)
            with torch.no_grad():
                for lo, hi in bnds:
                    out_a[lo:hi] = (
                        shp(a_t[lo:hi], id_t[lo:hi])["alpha_shaped"].detach().cpu().numpy()
                    )
            return out_a

        best_g = 0.0
        best_sr2 = -1e18
        for g_v in gamma_grid:
            a_c_g = _replay(cal_a_cal, cal_aid, cal_b, float(g_v))
            rep_g = evaluate_granular_six_dimensions(
                y=cal_y,
                pred=a_c_g,
                bounds=cal_b,
                quantiles=cal_q,
                exposures=cal_exp,
                volatility=cal_vol,
                liquidity=cal_adv,
                asset_ids=cal_aid,
                market=mkt_u,  # type: ignore[arg-type]
                periods_per_year=eff_ppy,
                spread_bps=eff_spread,
                impact_eta=eff_eta,
                aum_musd=eff_aum,
                is_crypto=cal_ic,
                investable=cal_inv,
                n_trials=1,
            )
            sr2_g = float(rep_g["dim6_economics"]["net_sharpe_2x"])
            if math.isfinite(sr2_g) and sr2_g > best_sr2:
                best_sr2 = sr2_g
                best_g = float(g_v)

        ev_a_shp = _replay(ev_a_cal, ev_aid, ev_b, best_g)
        rep_b = evaluate_granular_six_dimensions(
            y=ev_y,
            pred=ev_pred,
            bounds=ev_b,
            quantiles=ev_q,
            exposures=ev_exp,
            volatility=ev_vol,
            liquidity=ev_adv,
            asset_ids=ev_aid,
            market=mkt_u,  # type: ignore[arg-type]
            periods_per_year=eff_ppy,
            spread_bps=eff_spread,
            impact_eta=eff_eta,
            aum_musd=eff_aum,
            is_crypto=ev_ic,
            investable=ev_inv,
            n_trials=1,
        )
        rep_a = evaluate_granular_six_dimensions(
            y=ev_y,
            pred=ev_a_shp,
            bounds=ev_b,
            quantiles=ev_q_cal,
            probabilities=ev_p_cal,
            exposures=ev_exp,
            volatility=ev_vol,
            liquidity=ev_adv,
            asset_ids=ev_aid,
            market=mkt_u,  # type: ignore[arg-type]
            periods_per_year=eff_ppy,
            spread_bps=eff_spread,
            impact_eta=eff_eta,
            aum_musd=eff_aum,
            is_crypto=ev_ic,
            investable=ev_inv,
            n_trials=1,
        )
        q_cross = int(np.sum((ev_q_cal[:, 1:] - ev_q_cal[:, :-1]) < -1e-6))
        nan_cnt = int((~np.isfinite(ev_a_shp)).sum() + (~np.isfinite(ev_q_cal)).sum())
        results[mid] = dict(
            selected_gamma=best_g,
            before_sr1x=round(float(rep_b["dim6_economics"]["net_sharpe_1x"]), 3),
            after_sr1x=round(float(rep_a["dim6_economics"]["net_sharpe_1x"]), 3),
            before_sr2x=round(float(rep_b["dim6_economics"]["net_sharpe_2x"]), 3),
            after_sr2x=round(float(rep_a["dim6_economics"]["net_sharpe_2x"]), 3),
            before_turnover=round(float(rep_b["dim6_economics"]["turnover_mean"]), 4),
            after_turnover=round(float(rep_a["dim6_economics"]["turnover_mean"]), 4),
            before_cov80=round(float(rep_b["dim4_uncertainty"].get("cov_80", 0.0)), 4),
            after_cov80=round(float(rep_a["dim4_uncertainty"].get("cov_80", 0.0)), 4),
            before_cov90=round(float(rep_b["dim4_uncertainty"].get("cov_90", 0.0)), 4),
            after_cov90=round(float(rep_a["dim4_uncertainty"].get("cov_90", 0.0)), 4),
            after_ece=round(float(rep_a["dim4_uncertainty"].get("ece", 0.0)), 5),
            q_crossings=q_cross,
            nan_count=nan_cnt,
        )
    return results


# ---------------------------------------------------------------------------
# End-to-End Orchestrator & Comprehensive `--smoke-synthetic --device cpu`
# ---------------------------------------------------------------------------


def run_smoke_synthetic(
    *,
    device_str: str = "cpu",
    precision: str = "fp32_strict",
    cuda_memory_fraction: float = 0.0,
    max_unified_mem_gib: float = DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
) -> dict[str, Any]:
    """End-to-end synthetic self-test verifying ALL 7 Super-Champions, canonical 20-key `.npz`,
    RFC-1952 resume safety, Real Stage-2, Wave-5 Safe RL (incl. GRPO gross_floor=0.65), and
    14-gate certification via `sota_certification_harness` (ZERO pollution of real logs).
    """
    t0 = time.perf_counter()
    eff_smoke_max_gib = _validate_max_unified_mem_gib(max_unified_mem_gib)
    smoke_dev_idx = _parse_cuda_device_index(device_str)
    bw_profile = build_blackwell_profile(
        "cpu" if smoke_dev_idx is None else "auto",
        precision=precision,
        use_sm120_split_cap=True,
        device_index=0 if smoke_dev_idx is None else smoke_dev_idx,
    )
    smoke_req_frac = resolve_cuda_memory_fraction(
        cuda_memory_fraction,
        hardware_target=bw_profile.target,
        market="US",
    )
    enforce_unified_memory_hard_cap(
        device=0 if smoke_dev_idx is None else smoke_dev_idx,
        max_total_system_gib=eff_smoke_max_gib,
        requested_fraction=smoke_req_frac,
        cuda_available=(False if smoke_dev_idx is None else None),
    )
    with tempfile.TemporaryDirectory(prefix="stage6_super_champ_smoke_") as td:
        tmp_dir = Path(td)
        gz_path = tmp_dir / "stage6_smoke.jsonl.gz"
        npz_dir = tmp_dir / "stage6_preds"
        cert_json = tmp_dir / "stage6_cert_US_2013.json"

        splits_us = build_synthetic_regime_splits(
            "US_2013", n_train=8, n_val=6, n_cal=12, n_eval=24, n_assets=20, seed=101
        )
        splits_cn = build_synthetic_regime_splits(
            "CN_2013", n_train=8, n_val=6, n_cal=12, n_eval=24, n_assets=20, seed=202
        )

        # 1. Run ALL 7 Super-Champions on US_2013 (+ F2/F4/M8 CN_2013 recipe verification!)
        champ_npzs_us: dict[str, Path] = {}
        records: list[dict[str, Any]] = []
        for cid in CHAMPION_ORDER:
            rec = run_super_champion_trial(
                champion_id=cid,
                regime="US_2013",
                splits=splits_us,
                bw_profile=bw_profile,
                device_str=device_str,
                hidden_dim=32,
                epochs=2,
                seed=42,
                n_trials_dsr=len(CHAMPION_ORDER),
                jsonl_path=gz_path,
                npz_dir=npz_dir,
                cuda_memory_fraction=float(cuda_memory_fraction),
                max_unified_mem_gib=float(max_unified_mem_gib),
            )
            if not (rec["oos_nan_count"] == 0):
                raise RuntimeError(f"NaN in {cid}")
            if rec["strictly_pre_2024"] is not True:
                raise RuntimeError('Invariant violation: rec["strictly_pre_2024"] is True')
            if not (rec["precision"] == precision):
                raise RuntimeError('Invariant violation: rec["precision"] == precision')
            if precision == "fp32_strict":
                if rec["allow_tf32"] is not False:
                    raise RuntimeError('Invariant violation: rec["allow_tf32"] is False')
                if rec["autocast_enabled"] is not False:
                    raise RuntimeError('Invariant violation: rec["autocast_enabled"] is False')
            if cid == "F4_super_champ":
                if not (rec["grpo_loto_active_steps"] > 0):
                    raise RuntimeError("GRPO-LOTO router cache never fired!")
            if not (rec["npz_path"] is not None):
                raise RuntimeError('Invariant violation: rec["npz_path"] is not None')
            npz_p = Path(rec["npz_path"])
            z = np.load(npz_p, allow_pickle=False)
            for k in CANONICAL_NPZ_KEYS_20:
                if k not in z.files:
                    raise RuntimeError(f"Missing {k} in {npz_p}")
            champ_npzs_us[cid] = npz_p
            records.append(rec)

        # Verify CN-specific variants (GHRR on F2, D1_static on F4, M5 base on M8)
        for cid_cn in ("F2_super_champ", "F4_super_champ", "3MEM_M8_super_crown"):
            rec_cn = run_super_champion_trial(
                champion_id=cid_cn,
                regime="CN_2013",
                splits=splits_cn,
                bw_profile=bw_profile,
                device_str=device_str,
                hidden_dim=32,
                epochs=2,
                seed=42,
                n_trials_dsr=3,
                jsonl_path=gz_path,
                npz_dir=npz_dir,
                cuda_memory_fraction=float(cuda_memory_fraction),
                max_unified_mem_gib=float(max_unified_mem_gib),
            )
            if not (rec_cn["oos_nan_count"] == 0):
                raise RuntimeError('Invariant violation: rec_cn["oos_nan_count"] == 0')
            if not (rec_cn["market"] == "CN"):
                raise RuntimeError('Invariant violation: rec_cn["market"] == "CN"')
            # Verify #455 P0-2: MM3 `cm_align_loss` stays live (req_grad=True) on F2/F4/M8!
            if not (rec_cn["cm_align_active_steps"] > 0):
                raise RuntimeError(f"MM3 cm_align_loss dropped on CN {cid_cn}!")

        # 2. Verify multi-seed `.npz` builder with two distinct seeds (M07) + RFC-1952 reload
        rec_f1_s43 = run_super_champion_trial(
            champion_id="F1_super_champ",
            regime="US_2013",
            splits=splits_us,
            bw_profile=bw_profile,
            device_str=device_str,
            hidden_dim=32,
            epochs=2,
            seed=43,
            n_trials_dsr=len(CHAMPION_ORDER),
            jsonl_path=gz_path,
            npz_dir=npz_dir,
            cuda_memory_fraction=float(cuda_memory_fraction),
            max_unified_mem_gib=float(max_unified_mem_gib),
        )
        if not (rec_f1_s43["npz_path"] is not None):
            raise RuntimeError('Invariant violation: rec_f1_s43["npz_path"] is not None')
        ens_npz = build_multiseed_champion_npz(
            [champ_npzs_us["F1_super_champ"], Path(rec_f1_s43["npz_path"])],
            npz_dir / "F1_super_champ_ens_smoke.npz",
            market="US",
            regime="US_2013",
            champion_id="F1_super_champ",
            precision=precision,
        )
        if not (ens_npz.is_file()):
            raise RuntimeError("Invariant violation: ens_npz.is_file()")
        reloaded = load_done_gz(gz_path)
        if not (len(reloaded) == len(CHAMPION_ORDER) + 4):
            raise RuntimeError("Invariant violation: len(reloaded) == len(CHAMPION_ORDER) + 4")

        # 3. Stage-6 Real Stage-2 + Wave-5 Safe RL + Wave-6B Meta-Router (CUR-03 disjoint splits!)
        fam_npzs = {
            fk: dict(np.load(champ_npzs_us[fk], allow_pickle=False)) for fk in FIVE_FAM_STAGE6_KEYS
        }
        fam_npzs_s2, fam_npzs_rl = _split_cal_disjoint_stage2_vs_rl(fam_npzs, purge_days=1)
        s2_res = run_stage6_real_stage2(fam_npzs_s2, market="US", device_str=device_str)
        if not ("kappa_2.0" in s2_res and "kappa_0" in s2_res):
            raise RuntimeError('Invariant violation: "kappa_2.0" in s2_res and "kappa_0" in s2_res')

        rl_res = run_stage6_safe_rl_suite(
            fam_npzs_rl,
            market="US",
            bw_profile=bw_profile,
            device_str=device_str,
            n_train_steps=32,
            seed=42,
            cuda_memory_fraction=float(cuda_memory_fraction),
            max_unified_mem_gib=eff_smoke_max_gib,
        )
        for k_rl in ("static_stage2_prior", "iql", "grpo_std", "grpo_gross_floor_065", "tdmpc2"):
            if k_rl not in rl_res:
                raise RuntimeError("Invariant violation: k_rl in rl_res")
            if not (rl_res[k_rl]["constraint_violation_rate"] == 0.0):
                raise RuntimeError(
                    'Invariant violation: rl_res[k_rl]["constraint_violation_rate"] == 0.0'
                )
            if not (rl_res[k_rl]["nan_count"] == 0):
                raise RuntimeError('Invariant violation: rl_res[k_rl]["nan_count"] == 0')
            if not (rl_res[k_rl]["mean_gross_exposure"] > 0.0):
                raise RuntimeError('Invariant violation: rl_res[k_rl]["mean_gross_exposure"] > 0.0')

        w6b_res = run_stage6_wave6b_rl_router(
            fam_npzs_rl,
            market="US",
            bw_profile=bw_profile,
            device_str=device_str,
            n_train_steps=8,
            seed=42,
            cuda_memory_fraction=float(cuda_memory_fraction),
            max_unified_mem_gib=eff_smoke_max_gib,
        )
        if not (w6b_res["in_regime_eval"]["max_constraint_violation"] <= 1e-4):
            raise RuntimeError(
                'Invariant violation: w6b_res["in_regime_eval"]["max_constraint_violation"] <= 1e-4'
            )
        if not (w6b_res["in_regime_eval"]["nan_count"] == 0):
            raise RuntimeError('Invariant violation: w6b_res["in_regime_eval"]["nan_count"] == 0')
        if not (w6b_res["stress_7_regimes_eval"]["max_constraint_violation"] <= 1e-4):
            raise RuntimeError(
                'Invariant violation: w6b_res["stress_7_regimes_eval"]["max_constraint_violation"] '
                "<= 1e-4"
            )
        if not (len(w6b_res["in_regime_eval"]["extended_observability_19"]) == 19):
            raise RuntimeError(
                'Invariant violation: len(w6b_res["in_regime_eval"]["extended_observability_19"]) '
                "== 19"
            )

        # 4. Automatic 14-Gate Statistical Certification via sota_certification_harness
        cert_rep = run_stage6_14gate_certification(
            champ_npzs_us,
            regime="US_2013",
            market="US",
            cert_out_path=cert_json,
            n_boot=100,
            cpcv_groups=4,
            seed=42,
        )
        if not (cert_json.is_file()):
            raise RuntimeError("Invariant violation: cert_json.is_file()")
        if "models" not in cert_rep:
            raise RuntimeError('Invariant violation: "models" in cert_rep')
        if not (len(cert_rep["models"]) >= len(CHAMPION_ORDER)):
            raise RuntimeError(
                'Invariant violation: len(cert_rep["models"]) >= len(CHAMPION_ORDER)'
            )
        for mid, mrep in cert_rep["models"].items():
            if "scorecard" not in mrep:
                raise RuntimeError(f"Missing scorecard for {mid}")

        # 5. Verify opt-in Wave-6C post-training calibration + `--innovations-off` baseline parity
        w6c_post_smoke = run_stage6_wave6c_post(
            {"F1_super_champ": champ_npzs_us["F1_super_champ"]},
            market="US",
            device_str=device_str,
        )
        if not (w6c_post_smoke["F1_super_champ"]["nan_count"] == 0):
            raise RuntimeError(
                'Invariant violation: w6c_post_smoke["F1_super_champ"]["nan_count"] == 0'
            )
        if not (w6c_post_smoke["F1_super_champ"]["q_crossings"] == 0):
            raise RuntimeError(
                'Invariant violation: w6c_post_smoke["F1_super_champ"]["q_crossings"] == 0'
            )
        rec_off = run_super_champion_trial(
            champion_id="F4_super_champ",
            regime="US_2013",
            splits=splits_us,
            bw_profile=bw_profile,
            device_str=device_str,
            hidden_dim=32,
            epochs=1,
            seed=42,
            n_trials_dsr=1,
            tabm_k=8,
            mm_arm_override="MM3_full_cm_align_drop",
            wave6a_innovations=("W6_f4_precision_consensus",),
            innovations_off=True,
            enable_negative_aware=True,
        )
        if not (rec_off["oos_nan_count"] == 0):
            raise RuntimeError('Invariant violation: rec_off["oos_nan_count"] == 0')
        if not (rec_off["grpo_loto_active_steps"] == 0):
            raise RuntimeError('Invariant violation: rec_off["grpo_loto_active_steps"] == 0')
        if not (rec_off["cm_align_active_steps"] == 0):
            raise RuntimeError('Invariant violation: rec_off["cm_align_active_steps"] == 0')
        if rec_off["enable_negative_aware"] is not False:
            raise RuntimeError('Invariant violation: rec_off["enable_negative_aware"] is False')
        if not (rec_off["negative_aware_active_steps"] == 0):
            raise RuntimeError('Invariant violation: rec_off["negative_aware_active_steps"] == 0')
        if not (rec_off["mm_arm"] == "MM0_base_set_fusion"):
            raise RuntimeError('Invariant violation: rec_off["mm_arm"] == "MM0_base_set_fusion"')
        if not (rec_off["spec"]["mm_arm"] == "MM0_base_set_fusion"):
            raise RuntimeError(
                'Invariant violation: rec_off["spec"]["mm_arm"] == "MM0_base_set_fusion"'
            )
        if not (rec_off["tabm_k"] == 1):
            raise RuntimeError('Invariant violation: rec_off["tabm_k"] == 1')
        if not (rec_off["wave6a_innovations"] == []):
            raise RuntimeError('Invariant violation: rec_off["wave6a_innovations"] == []')
        if rec_off["innovations_off"] is not True:
            raise RuntimeError('Invariant violation: rec_off["innovations_off"] is True')
        if not (rec_off["stop_mode"] == "fixed"):
            raise RuntimeError('Invariant violation: rec_off["stop_mode"] == "fixed"')
        if not (rec_off["stop_reason"] == "fixed_epochs_completed"):
            raise RuntimeError(
                'Invariant violation: rec_off["stop_reason"] == "fixed_epochs_completed"'
            )

        # 6. Verify Pillar-4 Adaptive Learning Convergence Stopping + Dynamic JEPA + Negative-Aware
        rec_adapt = run_super_champion_trial(
            champion_id="F1_super_champ",
            regime="US_2013",
            splits=splits_us,
            bw_profile=bw_profile,
            device_str=device_str,
            hidden_dim=32,
            epochs=2,
            seed=42,
            n_trials_dsr=1,
            stop_mode="adaptive_learning",
            min_epochs=2,
            max_epochs=4,
            patience=1,
            warmdown_epochs=1,
            enable_jepa_pretrain=True,
            jepa_min_epochs=2,
            jepa_max_epochs=4,
            jepa_patience=1,
            enable_negative_aware=True,
        )
        if not (rec_adapt["oos_nan_count"] == 0):
            raise RuntimeError('Invariant violation: rec_adapt["oos_nan_count"] == 0')
        if rec_adapt["strictly_pre_2024"] is not True:
            raise RuntimeError('Invariant violation: rec_adapt["strictly_pre_2024"] is True')
        if rec_adapt["enable_negative_aware"] is not True:
            raise RuntimeError('Invariant violation: rec_adapt["enable_negative_aware"] is True')
        if not (rec_adapt["negative_aware_active_steps"] > 0):
            raise RuntimeError('Invariant violation: rec_adapt["negative_aware_active_steps"] > 0')
        if not (math.isfinite(float(rec_adapt["oos_max_dd_1x"]))):
            raise RuntimeError(
                'Invariant violation: math.isfinite(float(rec_adapt["oos_max_dd_1x"]))'
            )
        if not (math.isfinite(float(rec_adapt["oos_max_dd_2x"]))):
            raise RuntimeError(
                'Invariant violation: math.isfinite(float(rec_adapt["oos_max_dd_2x"]))'
            )
        if not (math.isfinite(float(rec_adapt["sr1x_minus_sr2x_gap"]))):
            raise RuntimeError(
                'Invariant violation: math.isfinite(float(rec_adapt["sr1x_minus_sr2x_gap"]))'
            )
        if not (
            set(rec_adapt["lifecycle_stages"].keys())
            == {
                "pretrain_stage",
                "supervised_stage",
                "posttrain_stage",
            }
        ):
            raise RuntimeError(
                'Invariant violation: set(rec_adapt["lifecycle_stages"].keys()) == { '
                '"pretrain_stage", "supervised_stage", "posttrain_stage", }'
            )
        if not (rec_adapt["stop_mode"] == "adaptive_learning"):
            raise RuntimeError('Invariant violation: rec_adapt["stop_mode"] == "adaptive_learning"')
        if rec_adapt["stop_reason"] not in AdaptiveLearningConvergenceController.VALID_STOP_REASONS:
            raise RuntimeError(
                'Invariant violation: rec_adapt["stop_reason"] in '
                "AdaptiveLearningConvergenceController.VALID_STOP_REASONS"
            )
        if not (1 <= rec_adapt["best_val_epoch"] <= rec_adapt["epochs_run"] <= 4):
            raise RuntimeError(
                'Invariant violation: 1 <= rec_adapt["best_val_epoch"] <= rec_adapt["epochs_run"] '
                "<= 4"
            )
        if not (rec_adapt["pretrain_epochs_run"] >= 2):
            raise RuntimeError('Invariant violation: rec_adapt["pretrain_epochs_run"] >= 2')
        _valid_jepa_stops = JEPAPretrainConvergenceController.VALID_STOP_REASONS
        if rec_adapt["jepa_stop_reason"] not in _valid_jepa_stops:
            raise RuntimeError(
                'Invariant violation: rec_adapt["jepa_stop_reason"] in '
                "JEPAPretrainConvergenceController.VALID_STOP_REASONS"
            )
        if not (isinstance(rec_adapt["underfit_cleared"], bool)):
            raise RuntimeError(
                'Invariant violation: isinstance(rec_adapt["underfit_cleared"], bool)'
            )
        if not (isinstance(rec_adapt["overfit_blocked"], bool)):
            raise RuntimeError(
                'Invariant violation: isinstance(rec_adapt["overfit_blocked"], bool)'
            )
        if not (math.isfinite(float(rec_adapt["final_train_val_gap"]))):
            raise RuntimeError(
                'Invariant violation: math.isfinite(float(rec_adapt["final_train_val_gap"]))'
            )

        # Verify 0 eval leakage on adaptive stopping + negative-aware: mutating eval targets
        # MUST NOT alter val/stop!
        splits_us_mut_eval = dict(splits_us)
        mut_ev = []
        for s_ev in splits_us["eval"]:
            s_c = dict(s_ev)
            s_c["target_returns"] = -s_ev["target_returns"].clone() * 5.0
            mut_ev.append(s_c)
        splits_us_mut_eval["eval"] = mut_ev
        rec_adapt_mut = run_super_champion_trial(
            champion_id="F1_super_champ",
            regime="US_2013",
            splits=splits_us_mut_eval,
            bw_profile=bw_profile,
            device_str=device_str,
            hidden_dim=32,
            epochs=2,
            seed=42,
            n_trials_dsr=1,
            stop_mode="adaptive_learning",
            min_epochs=2,
            max_epochs=4,
            patience=1,
            warmdown_epochs=1,
            enable_jepa_pretrain=True,
            jepa_min_epochs=2,
            jepa_max_epochs=4,
            jepa_patience=1,
            enable_negative_aware=True,
        )
        if not (rec_adapt_mut["epochs_run"] == rec_adapt["epochs_run"]):
            raise RuntimeError(
                'Invariant violation: rec_adapt_mut["epochs_run"] == rec_adapt["epochs_run"]'
            )
        if not (rec_adapt_mut["best_val_epoch"] == rec_adapt["best_val_epoch"]):
            raise RuntimeError(
                'Invariant violation: rec_adapt_mut["best_val_epoch"] == '
                'rec_adapt["best_val_epoch"]'
            )
        if not (rec_adapt_mut["stop_reason"] == rec_adapt["stop_reason"]):
            raise RuntimeError(
                'Invariant violation: rec_adapt_mut["stop_reason"] == rec_adapt["stop_reason"]'
            )
        if not (rec_adapt_mut["pretrain_epochs_run"] == rec_adapt["pretrain_epochs_run"]):
            raise RuntimeError(
                'Invariant violation: rec_adapt_mut["pretrain_epochs_run"] == '
                'rec_adapt["pretrain_epochs_run"]'
            )
        if not (rec_adapt_mut["val_rank_ic"] == rec_adapt["val_rank_ic"]):
            raise RuntimeError(
                'Invariant violation: rec_adapt_mut["val_rank_ic"] == rec_adapt["val_rank_ic"]'
            )

    elapsed = time.perf_counter() - t0
    summary = dict(
        smoke_passed=True,
        precision=bw_profile.precision,
        hardware_target=bw_profile.target,
        elapsed_s=round(elapsed, 2),
        champions_verified=list(CHAMPION_ORDER),
        cn_recipes_verified=["F2_super_champ", "F4_super_champ", "3MEM_M8_super_crown"],
        canonical_20_keys_verified=True,
        stage2_summary=s2_res,
        rl_summary=rl_res,
        wave6b_rl_summary=w6b_res,
        wave6c_post_summary=w6c_post_smoke,
        innovations_off_verified=True,
        adaptive_stopping_summary=dict(
            stop_mode=rec_adapt["stop_mode"],
            stop_reason=rec_adapt["stop_reason"],
            epochs_run=rec_adapt["epochs_run"],
            best_val_epoch=rec_adapt["best_val_epoch"],
            pretrain_epochs_run=rec_adapt["pretrain_epochs_run"],
            jepa_stop_reason=rec_adapt["jepa_stop_reason"],
            zero_eval_leakage_verified=True,
        ),
        n_certified_models=len(cert_rep["models"]),
    )
    print(json.dumps(_json_clean(summary), indent=2, sort_keys=True), flush=True)
    return summary


def _configure_campaign_hardware_and_memory_guard(
    args: argparse.Namespace,
    *,
    cuda_available: bool | None = None,
    cuda_device_count: int | None = None,
    device_properties_fn: Callable[[int], Any] | None = None,
    set_fraction_fn: Callable[[float, int], None] | None = None,
    meminfo_path: str | Path = "/proc/meminfo",
) -> tuple[BlackwellProfile, float, float | None, dict[str, Any]]:
    """Resolve campaign `BlackwellProfile` & enforce unified-memory guard with pure DI support."""
    max_unified_mem_gib = _validate_max_unified_mem_gib(
        getattr(args, "max_unified_mem_gib", DEFAULT_MAX_UNIFIED_SYSTEM_GIB)
    )
    startup_dev_idx = _parse_cuda_device_index(str(getattr(args, "device", "cuda:0")))
    eff_cuda_available: bool | None = False if startup_dev_idx is None else cuda_available
    has_cuda = (
        bool(torch.cuda.is_available()) if eff_cuda_available is None else bool(eff_cuda_available)
    )
    raw_hw_target = str(args.hardware_target)
    eff_hw_target = (
        "cpu"
        if ((startup_dev_idx is None or not has_cuda) and raw_hw_target.strip().lower() == "auto")
        else raw_hw_target
    )
    dev_idx = 0 if startup_dev_idx is None else startup_dev_idx
    sim_props: Any | None = None
    sim_name: str | None = None
    sim_cc: tuple[int, int] | None = None
    sim_vram_gb: float | None = None
    if (
        startup_dev_idx is not None
        and has_cuda
        and device_properties_fn is not None
        and (cuda_device_count is None or (cuda_device_count > 0 and dev_idx < cuda_device_count))
    ):
        sim_props = device_properties_fn(dev_idx)
        sim_name = str(getattr(sim_props, "name", ""))
        sim_cc = (int(getattr(sim_props, "major", 0)), int(getattr(sim_props, "minor", 0)))
        sim_vram_gb = float(getattr(sim_props, "total_memory", 0)) / float(1 << 30)
    bw_profile = build_blackwell_profile(
        eff_hw_target,  # type: ignore[arg-type]
        precision=str(args.precision),
        use_sm120_split_cap=True,
        device_index=dev_idx,
        device_name=sim_name,
        compute_capability=sim_cc,
        vram_gb=sim_vram_gb,
    )
    raw_cuda_mem_frac = getattr(args, "cuda_memory_fraction", 0.0)
    startup_cuda_mem_frac = resolve_cuda_memory_fraction(
        raw_cuda_mem_frac,
        hardware_target=bw_profile.target,
        market="US",
    )
    cap_report = enforce_unified_memory_hard_cap(
        device=dev_idx,
        max_total_system_gib=max_unified_mem_gib,
        requested_fraction=startup_cuda_mem_frac,
        meminfo_path=meminfo_path,
        cuda_available=eff_cuda_available,
        cuda_device_count=cuda_device_count,
        device_properties=sim_props,
        set_fraction_fn=set_fraction_fn,
    )
    return bw_profile, max_unified_mem_gib, startup_cuda_mem_frac, cap_report


def run_production_campaign(args: argparse.Namespace) -> None:
    """Run full 3-seed strict-FP32 Stage-6 Super-Champion campaign + Stage-2 + RL + 14-Gate Cert."""
    regimes = (
        VALID_REGIMES
        if args.regimes.strip().upper() == "ALL"
        else tuple(r.strip() for r in args.regimes.split(",") if r.strip())
    )
    champions_tok = args.champions.strip().upper()
    champions = (
        CHAMPION_ORDER
        if champions_tok == "ALL"
        else (
            EXTENDED_CHAMPION_ORDER
            if champions_tok in ("ALL_WITH_HOLONIC", "ALL_WITH_ARSENAL32", "ALL_EXTENDED")
            else tuple(c.strip() for c in args.champions.split(",") if c.strip())
        )
    )
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    out_gz = Path(args.out_gz)
    npz_dir = Path(args.npz_dir)
    cert_dir = Path(args.cert_dir)
    bw_profile, max_unified_mem_gib, _startup_cuda_mem_frac, _cap_report = (
        _configure_campaign_hardware_and_memory_guard(args)
    )
    global ENRICH_DIR
    if getattr(args, "enrich_dir", "").strip():
        ENRICH_DIR = Path(args.enrich_dir.strip())
    eff_innov_off = bool(
        getattr(args, "innovations_off", False)
        or os.environ.get("MARS_TITAN_INNOVATIONS_MODE", "on").strip().lower() == "off"
    )
    wave6a_map = {} if eff_innov_off else parse_wave6a_map(getattr(args, "wave6a_map", ""))
    done_map = load_done_gz(out_gz)

    for regime in regimes:
        meta = REGIME_META[regime]
        market = str(meta["market"])
        eff_epochs = int(args.epochs) if int(args.epochs) > 0 else int(meta["default_epochs"])
        raw_d3_man = str(getattr(args, "d3_manifest", "") or "").strip()
        raw_mat_root = str(getattr(args, "materialization_root", "") or "").strip()
        if raw_d3_man:
            if not Path(raw_d3_man).is_file():
                raise FileNotFoundError(f"Explicit --d3-manifest path does not exist: {raw_d3_man}")
            splits = load_full_history_splits_from_d3_manifest(
                raw_d3_man,
                raw_mat_root or None,
                market=market,
                max_assets=int(args.max_assets),
                max_train_sessions=int(args.max_train_sessions),
                include_noise_purity=not eff_innov_off,
            )
            splits["regime"] = regime
        else:
            splits = load_regime_splits_ro(
                regime,
                max_assets=int(args.max_assets),
                max_train_sessions=int(args.max_train_sessions),
            )
        raw_ext_mm_dir = (
            ""
            if eff_innov_off
            else (
                str(getattr(args, "external_multimodal_dir", "") or "").strip()
                or os.environ.get("MARS_TITAN_EXTERNAL_MULTIMODAL_DIR", "").strip()
            )
        )
        if raw_ext_mm_dir:
            splits = attach_external_multimodal_to_splits(splits, raw_ext_mm_dir, market=market)
        raw_master_v8_dir = (
            ""
            if eff_innov_off
            else (
                str(getattr(args, "master_v8_dir", "") or "").strip()
                or os.environ.get("MARS_TITAN_MASTER_V8_DIR", "").strip()
            )
        )
        if raw_master_v8_dir:
            splits = attach_master_v8_to_splits(splits, raw_master_v8_dir, market=market)

        champ_seed_npzs: dict[str, list[Path]] = {c: [] for c in champions}
        base_lr_ov = float(getattr(args, "base_lr", 0.0))
        if base_lr_ov <= 0.0 and os.environ.get("MARS_TITAN_MANIFEST_LR", "").strip():
            base_lr_ov = float(os.environ["MARS_TITAN_MANIFEST_LR"].strip())
        wd_ov = float(getattr(args, "weight_decay", -1.0))
        if wd_ov < 0.0 and os.environ.get("MARS_TITAN_MANIFEST_WD", "").strip():
            wd_ov = float(os.environ["MARS_TITAN_MANIFEST_WD"].strip())
        mm_arm_ov = "" if eff_innov_off else str(getattr(args, "mm_arm", "")).strip()
        env_mm = os.environ.get("MARS_TITAN_MANIFEST_MM_ARM", "").strip()
        if not eff_innov_off and not mm_arm_ov and env_mm:
            mm_arm_ov = env_mm
        _rhl_arg = int(getattr(args, "recency_half_life", 0) or 0)
        if _rhl_arg <= 0 and os.environ.get("MARS_TITAN_MANIFEST_RECENCY_HALF_LIFE", "").strip():
            _rhl_arg = int(os.environ["MARS_TITAN_MANIFEST_RECENCY_HALF_LIFE"].strip())
        rhl_ov: int | None = _rhl_arg if _rhl_arg > 0 else None
        stop_mode = str(getattr(args, "stop_mode", "adaptive_learning"))
        use_adaptive = stop_mode == "adaptive_learning"
        raw_max_ep = int(getattr(args, "max_epochs", 60))
        safety_max_ep = int(getattr(args, "max_epochs_safety", 500))
        eff_max_ep = (
            max(1, safety_max_ep if (raw_max_ep == 60 and safety_max_ep > 0) else raw_max_ep)
            if use_adaptive
            else eff_epochs
        )
        eff_min_ep = (
            max(1, min(int(getattr(args, "min_epochs", 4)), eff_max_ep))
            if use_adaptive
            else eff_epochs
        )
        eff_patience = max(1, int(getattr(args, "patience", 4)))
        eff_warmdown = max(0, int(getattr(args, "warmdown_epochs", 3)))
        eff_jepa = bool(getattr(args, "enable_jepa_pretrain", False))
        env_jepa_flag = os.environ.get("MARS_TITAN_ENABLE_JEPA_PRETRAIN", "").strip().lower()
        run_jepa_prod = (
            eff_jepa
            or (env_jepa_flag in ("1", "true", "yes"))
            or (env_jepa_flag == "auto" and len(splits["train"]) >= 750)
        )
        eff_neg_aware = (
            False if eff_innov_off else bool(getattr(args, "enable_negative_aware", False))
        )
        eff_wave7_noise = (
            False if eff_innov_off else bool(getattr(args, "enable_wave7_noise_rejection", False))
        )
        raw_enable_interloop = getattr(args, "enable_interloop", None)
        eff_interloop = False if eff_innov_off else (raw_enable_interloop is not False)
        raw_enable_conscious = getattr(args, "enable_conscious", None)
        eff_conscious = False if eff_innov_off else (raw_enable_conscious is not False)
        raw_enable_gauge = getattr(args, "enable_gauge", None)
        eff_gauge = False if eff_innov_off else (raw_enable_gauge is not False)
        raw_enable_apex = getattr(args, "enable_apex_synthesis", None)
        eff_apex_synthesis = False if eff_innov_off else (raw_enable_apex is not False)
        eff_10tf_fusion = (
            False if eff_innov_off else bool(getattr(args, "enable_10tf_fusion", False))
        )
        eff_obs_quant = (
            False if eff_innov_off else bool(getattr(args, "enable_obsessive_quant_toolkit", False))
        )
        eff_crypto_ckpt_prod = (
            ""
            if eff_innov_off
            else str(getattr(args, "crypto_pretrain_checkpoint", "") or "").strip()
        )
        eff_completedp = False if eff_innov_off else bool(getattr(args, "enable_completedp", False))
        eff_completedp_alpha = float(getattr(args, "completedp_depth_alpha", 1.0))
        eff_gross_floor = float(getattr(args, "gross_floor", HARD_GROSS_FLOOR_MIN))
        if not (HARD_GROSS_FLOOR_MIN <= eff_gross_floor <= 1.0):
            raise ValueError(
                f"Anti-cash-hiding violation: --gross-floor={eff_gross_floor} must be in "
                f"[{HARD_GROSS_FLOOR_MIN}, 1.0]"
            )
        eff_node_id = str(getattr(args, "node_id", "") or "")
        eff_gpu_preload = bool(getattr(args, "gpu_preload_sessions", False))
        raw_art_dir = str(getattr(args, "artifact_dir", "") or "").strip()
        eff_art_dir: Path | None = Path(raw_art_dir) if raw_art_dir else None
        for cid in champions:
            cid_w6a = (
                []
                if eff_innov_off
                else sorted(str(x) for x in wave6a_map.get(cid, []) if str(x).strip())
            )
            base_spec = resolve_champion_spec(cid, regime, market, innovations_off=eff_innov_off)
            eff_tabm_k = 1 if eff_innov_off else int(args.tabm_k)
            eff_lr = base_lr_ov if base_lr_ov > 0.0 else float(base_spec.base_lr)
            eff_wd = wd_ov if wd_ov >= 0.0 else float(base_spec.weight_decay)
            eff_mm = (
                str(base_spec.mm_arm) if eff_innov_off else (mm_arm_ov or str(base_spec.mm_arm))
            )
            for sd in seeds:
                rid_obj: dict[str, Any] = dict(
                    champion_id=cid,
                    regime=regime,
                    market=market,
                    precision=bw_profile.precision,
                    hidden_dim=int(args.hidden_dim),
                    epochs=int(eff_max_ep if use_adaptive else eff_epochs),
                    seed=int(sd),
                    enrichment=str(splits.get("enrichment_mode", "D2")),
                )
                if use_adaptive:
                    rid_obj["stop_mode"] = "adaptive_learning"
                    rid_obj["min_epochs"] = eff_min_ep
                    rid_obj["max_epochs"] = eff_max_ep
                    rid_obj["patience"] = eff_patience
                    rid_obj["warmdown_epochs"] = eff_warmdown
                if run_jepa_prod:
                    rid_obj["enable_jepa_pretrain"] = True
                if eff_neg_aware:
                    rid_obj["enable_negative_aware"] = True
                if eff_wave7_noise or base_spec.use_extreme_noise_filter:
                    rid_obj["enable_wave7_noise_rejection"] = True
                cid_run_interloop = (
                    (not eff_innov_off) and bool(base_spec.use_interloop) and bool(eff_interloop)
                )
                if cid_run_interloop:
                    rid_obj["enable_interloop"] = True
                cid_run_conscious = (
                    (not eff_innov_off) and bool(base_spec.use_conscious) and bool(eff_conscious)
                )
                if cid_run_conscious:
                    rid_obj["enable_conscious"] = True
                cid_run_gauge = (
                    (not eff_innov_off) and bool(base_spec.use_gauge) and bool(eff_gauge)
                )
                if cid_run_gauge:
                    rid_obj["enable_gauge"] = True
                cid_run_apex = (
                    (not eff_innov_off)
                    and bool(base_spec.use_apex_synthesis)
                    and bool(eff_apex_synthesis)
                )
                if cid_run_apex:
                    rid_obj["enable_apex_synthesis"] = True
                if eff_10tf_fusion:
                    rid_obj["enable_10tf_fusion"] = True
                if eff_obs_quant:
                    rid_obj["enable_obsessive_quant_toolkit"] = True
                if eff_crypto_ckpt_prod:
                    rid_obj["crypto_pretrain_ckpt"] = Path(eff_crypto_ckpt_prod).name
                if eff_completedp:
                    rid_obj["enable_completedp"] = True
                if splits.get("external_multimodal_sha256"):
                    rid_obj["external_multimodal_sha256"] = str(
                        splits["external_multimodal_sha256"]
                    )[:16]
                if splits.get("master_v8_sha256"):
                    rid_obj["master_v8_sha256"] = str(splits["master_v8_sha256"])[:16]
                if eff_tabm_k > 0:
                    rid_obj["tabm_k"] = eff_tabm_k
                if int(args.backbone_layers) > 0:
                    rid_obj["backbone_layers"] = int(args.backbone_layers)
                if int(args.memory_heads) > 0:
                    rid_obj["memory_heads"] = int(args.memory_heads)
                if int(args.num_experts) > 0:
                    rid_obj["num_experts"] = int(args.num_experts)
                if cid_w6a:
                    rid_obj["wave6a"] = cid_w6a
                if eff_innov_off:
                    rid_obj["innovations_off"] = True
                if abs(eff_lr - float(base_spec.base_lr)) > 1e-12:
                    rid_obj["base_lr"] = eff_lr
                if abs(eff_wd - float(base_spec.weight_decay)) > 1e-12:
                    rid_obj["weight_decay"] = eff_wd
                if eff_mm != base_spec.mm_arm:
                    rid_obj["mm_arm"] = eff_mm
                if rhl_ov is not None:
                    rid_obj["recency_half_life"] = rhl_ov
                if (
                    bool(getattr(args, "use_wsd_bema_tail", False))
                    and str(getattr(args, "optimizer_mode", "legacy")) != "muon_fp32_cwd"
                    and (eff_completedp or bool(base_spec.use_cautious_ortho))
                ):
                    raise ValueError(
                        "use_wsd_bema_tail=True requires ScheduleFreeMuonOptimizer "
                        f"(got optimizer_mode={getattr(args, 'optimizer_mode', 'legacy')!r} "
                        f"on champion_id={cid!r}); set --optimizer-mode muon_fp32_cwd"
                    )
                _update_rid_obj_v15_flags(
                    rid_obj,
                    v15_native_mode=bool(getattr(args, "v15_native_mode", False)),
                    optimizer_mode=str(getattr(args, "optimizer_mode", "legacy")),
                    loss_balancer_mode=str(getattr(args, "loss_balancer_mode", "static")),
                    dfl_pcgrad_kappa=float(getattr(args, "dfl_pcgrad_kappa", 0.0)),
                    tail_clamp_mode=str(getattr(args, "tail_clamp_mode", "legacy_050")),
                    fixed_head_dim=int(getattr(args, "fixed_head_dim", 0)),
                    v15_denoise_v2=bool(getattr(args, "v15_denoise_v2", False)),
                    v15_wave3_arch=bool(getattr(args, "v15_wave3_arch", False)),
                    use_wsd_bema_tail=bool(getattr(args, "use_wsd_bema_tail", False)),
                    bema_rho=float(getattr(args, "bema_rho", 1.0)),
                    bema_kappa=float(getattr(args, "bema_kappa", 0.5)),
                    bema_eta=float(getattr(args, "bema_eta", 0.5)),
                    bema_lag_scale=float(getattr(args, "bema_lag_scale", 1.0)),
                    wsd_warmup_frac=float(getattr(args, "wsd_warmup_frac", 0.05)),
                    wsd_cooldown_frac=float(getattr(args, "wsd_cooldown_frac", 0.20)),
                    mup_base_width=int(getattr(args, "mup_base_width", 0)),
                    v15_tierb_intelligence=bool(
                        getattr(args, "v15_tierb_intelligence", False)
                        or getattr(args, "v15_frontier_all", False)
                    ),
                    v15_jepa_world_warmstart=bool(
                        getattr(args, "v15_jepa_world_warmstart", False)
                        or getattr(args, "v15_frontier_all", False)
                    ),
                    v15_jepa_warmstart_epochs=int(getattr(args, "v15_jepa_warmstart_epochs", 2)),
                    v15_posttrain_sft_rl=bool(getattr(args, "v15_posttrain_sft_rl", False)),
                    v15_posttrain_mode=str(getattr(args, "v15_posttrain_mode", "off")),  # type: ignore[arg-type]
                    v15_posttrain_rl_episodes=int(getattr(args, "v15_posttrain_rl_episodes", 8)),
                    v15_blackwell_fastpath=bool(
                        getattr(args, "v15_blackwell_fastpath", False)
                        or getattr(args, "v15_frontier_all", False)
                    ),
                    v15_auto_hpo_sizing=bool(
                        getattr(args, "v15_auto_hpo_sizing", False)
                        or getattr(args, "v15_frontier_all", False)
                    ),
                    v15_dataset_world=str(getattr(args, "v15_dataset_world", "ds2")),  # type: ignore[arg-type]
                    v15_expert_tied_loop=bool(getattr(args, "v15_expert_tied_loop", False)),
                    v15_etblom_passes=int(getattr(args, "v15_etblom_passes", 2)),
                )
                rid_payload = json.dumps(rid_obj, sort_keys=True, separators=(",", ":"))
                rid_hash = hashlib.sha256(rid_payload.encode("utf-8")).hexdigest()[:8]
                rid = (
                    f"s6__{regime}__{cid}__{bw_profile.precision}"
                    f"__D{int(args.hidden_dim)}_s{int(sd)}_{rid_hash}"
                )
                want_policy_fp = _stopping_policy_fingerprint(
                    stop_mode=stop_mode,
                    min_abs_erank=float(getattr(args, "min_abs_erank", 1.005)),
                    min_erank_ratio=float(getattr(args, "min_erank_ratio", 0.0)),
                    overfit_gap_patience=int(getattr(args, "overfit_gap_patience", 2)),
                    overfit_gap_tol=float(getattr(args, "overfit_gap_tol", 0.025)),
                )
                if rid in done_map and done_map[rid].get("npz_path"):
                    cached_rec = done_map[rid]
                    p_ex = Path(str(cached_rec["npz_path"]))
                    fp_ok = cached_rec.get("stopping_policy_fingerprint") == want_policy_fp
                    if p_ex.is_file() and fp_ok:
                        _validate_cached_npz_pre2024(p_ex)
                        champ_seed_npzs[cid].append(p_ex)
                        continue
                rec = run_super_champion_trial(
                    champion_id=cid,
                    regime=regime,
                    splits=splits,
                    bw_profile=bw_profile,
                    device_str=args.device,
                    hidden_dim=int(args.hidden_dim),
                    epochs=eff_epochs,
                    seed=sd,
                    n_trials_dsr=max(len(done_map) + 1, len(champions) * len(seeds)),
                    jsonl_path=out_gz,
                    npz_dir=npz_dir,
                    tabm_k=eff_tabm_k,
                    backbone_layers=int(args.backbone_layers),
                    memory_heads=int(args.memory_heads),
                    num_experts=int(args.num_experts),
                    wave6a_innovations=cid_w6a,
                    w_tail_mono=float(getattr(args, "w_tail_mono", 0.35)),
                    base_lr_override=base_lr_ov,
                    weight_decay_override=wd_ov,
                    mm_arm_override=mm_arm_ov,
                    recency_half_life=rhl_ov,
                    innovations_off=eff_innov_off,
                    stop_mode=stop_mode,  # type: ignore[arg-type]
                    min_epochs=eff_min_ep,
                    max_epochs=eff_max_ep,
                    patience=eff_patience,
                    warmdown_epochs=eff_warmdown,
                    overfit_gap_patience=int(getattr(args, "overfit_gap_patience", 2)),
                    overfit_gap_tol=float(getattr(args, "overfit_gap_tol", 0.025)),
                    min_abs_erank=float(getattr(args, "min_abs_erank", 1.005)),
                    min_erank_ratio=float(getattr(args, "min_erank_ratio", 0.0)),
                    enable_jepa_pretrain=run_jepa_prod,
                    jepa_min_epochs=int(getattr(args, "jepa_min_epochs", 2)),
                    jepa_max_epochs=int(getattr(args, "jepa_max_epochs", 15)),
                    jepa_patience=int(getattr(args, "jepa_patience", 3)),
                    enable_negative_aware=eff_neg_aware,
                    enable_wave7_noise_rejection=eff_wave7_noise,
                    enable_interloop=cid_run_interloop,
                    enable_conscious=cid_run_conscious,
                    enable_gauge=cid_run_gauge,
                    enable_apex_synthesis=cid_run_apex,
                    enable_10tf_fusion=eff_10tf_fusion,
                    enable_obsessive_quant_toolkit=eff_obs_quant,
                    crypto_pretrain_checkpoint=eff_crypto_ckpt_prod or None,
                    enable_completedp=eff_completedp,
                    completedp_depth_alpha=eff_completedp_alpha,
                    gradient_checkpointing=getattr(args, "gradient_checkpointing", None),
                    cuda_memory_fraction=float(getattr(args, "cuda_memory_fraction", 0.0)),
                    max_unified_mem_gib=max_unified_mem_gib,
                    interloop_k=getattr(args, "interloop_k", None),
                    noise_deadzone_w=getattr(args, "noise_deadzone_w", None),
                    w_crps=getattr(args, "w_crps", None),
                    w_churn=getattr(args, "w_churn", None),
                    asam_rho=getattr(args, "asam_rho", None),
                    gross_floor=eff_gross_floor,
                    node_id=eff_node_id,
                    gpu_preload_sessions=eff_gpu_preload,
                    artifact_dir=eff_art_dir,
                    v15_native_mode=bool(getattr(args, "v15_native_mode", False)),
                    v15_denoise_v2=bool(getattr(args, "v15_denoise_v2", False)),
                    v15_wave3_arch=bool(getattr(args, "v15_wave3_arch", False)),
                    v15_trace_observability=bool(getattr(args, "v15_trace_observability", False)),
                    v15_trace_flush_every=int(getattr(args, "v15_trace_flush_every", 16)),
                    optimizer_mode=str(getattr(args, "optimizer_mode", "legacy")),  # type: ignore[arg-type]
                    loss_balancer_mode=str(getattr(args, "loss_balancer_mode", "static")),  # type: ignore[arg-type]
                    dfl_pcgrad_kappa=float(getattr(args, "dfl_pcgrad_kappa", 0.0)),
                    tail_clamp_mode=str(getattr(args, "tail_clamp_mode", "legacy_050")),  # type: ignore[arg-type]
                    fixed_head_dim=int(getattr(args, "fixed_head_dim", 0)),
                    selective_activation_checkpointing=getattr(
                        args, "selective_activation_checkpointing", "auto"
                    ),
                    use_wsd_bema_tail=bool(getattr(args, "use_wsd_bema_tail", False)),
                    bema_rho=float(getattr(args, "bema_rho", 1.0)),
                    bema_kappa=float(getattr(args, "bema_kappa", 0.5)),
                    bema_eta=float(getattr(args, "bema_eta", 0.5)),
                    bema_lag_scale=float(getattr(args, "bema_lag_scale", 1.0)),
                    wsd_warmup_frac=float(getattr(args, "wsd_warmup_frac", 0.05)),
                    wsd_cooldown_frac=float(getattr(args, "wsd_cooldown_frac", 0.20)),
                    mup_base_width=int(getattr(args, "mup_base_width", 0)),
                    v15_tierb_intelligence=bool(
                        getattr(args, "v15_tierb_intelligence", False)
                        or getattr(args, "v15_frontier_all", False)
                    ),
                    v15_jepa_world_warmstart=bool(
                        getattr(args, "v15_jepa_world_warmstart", False)
                        or getattr(args, "v15_frontier_all", False)
                    ),
                    v15_jepa_warmstart_epochs=int(getattr(args, "v15_jepa_warmstart_epochs", 2)),
                    v15_posttrain_sft_rl=bool(getattr(args, "v15_posttrain_sft_rl", False)),
                    v15_posttrain_mode=str(getattr(args, "v15_posttrain_mode", "off")),  # type: ignore[arg-type]
                    v15_posttrain_rl_episodes=int(getattr(args, "v15_posttrain_rl_episodes", 8)),
                    v15_blackwell_fastpath=bool(
                        getattr(args, "v15_blackwell_fastpath", False)
                        or getattr(args, "v15_frontier_all", False)
                    ),
                    v15_auto_hpo_sizing=bool(
                        getattr(args, "v15_auto_hpo_sizing", False)
                        or getattr(args, "v15_frontier_all", False)
                    ),
                    v15_dataset_world=str(getattr(args, "v15_dataset_world", "ds2")),  # type: ignore[arg-type]
                    v15_expert_tied_loop=bool(getattr(args, "v15_expert_tied_loop", False)),
                    v15_etblom_passes=int(getattr(args, "v15_etblom_passes", 2)),
                )
                done_map[rec["record_id"]] = rec
                if rec.get("npz_path"):
                    champ_seed_npzs[cid].append(Path(str(rec["npz_path"])))

        # Build canonical 3-seed averaged champion `.npz` archives
        ens_npzs: dict[str, Path] = {}
        for cid, paths in champ_seed_npzs.items():
            if not paths:
                continue
            out_ens = npz_dir / f"stage6_3seed__{regime}__{cid}__{bw_profile.precision}.npz"
            ens_npzs[cid] = build_multiseed_champion_npz(
                paths,
                out_ens,
                market=market,
                regime=regime,
                champion_id=cid,
                precision=bw_profile.precision,
            )

        stage6_summary: dict[str, Any] = dict(
            generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
            regime=regime,
            market=market,
            precision=bw_profile.precision,
            seeds=seeds,
            wave6a_map=wave6a_map,
            champion_ensemble_npzs={k: str(v) for k, v in ens_npzs.items()},
        )

        # Stage-6 Execution Layer (Real Stage-2 + Wave-5 Safe RL + opt-in Wave-6B Meta-Router)
        avail_fams = [k for k in FIVE_FAM_STAGE6_KEYS if k in ens_npzs]
        have_core_fams = all(k in ens_npzs for k in FOUR_FAM_STAGE6_KEYS)
        if have_core_fams and (args.run_stage2 or args.run_rl or args.enable_wave6b_rl):
            fam_npzs = {k: dict(np.load(ens_npzs[k], allow_pickle=False)) for k in avail_fams}
            # CUR-03: Enforce strict disjoint purged calibration vs RL sub-splits whenever both run
            if args.run_stage2 and (args.run_rl or args.enable_wave6b_rl):
                fam_npzs_s2, fam_npzs_rl = _split_cal_disjoint_stage2_vs_rl(fam_npzs, purge_days=1)
            else:
                fam_npzs_s2, fam_npzs_rl = fam_npzs, fam_npzs
            if args.run_stage2:
                stage6_summary["stage2"] = run_stage6_real_stage2(
                    fam_npzs_s2, market=market, device_str=args.device
                )
            if args.run_rl:
                stage6_summary["safe_rl"] = run_stage6_safe_rl_suite(
                    fam_npzs_rl,
                    market=market,
                    bw_profile=bw_profile,
                    device_str=args.device,
                    n_train_steps=int(args.rl_updates),
                    seed=seeds[0],
                    cuda_memory_fraction=float(getattr(args, "cuda_memory_fraction", 0.0)),
                    max_unified_mem_gib=max_unified_mem_gib,
                )
            if args.enable_wave6b_rl:
                stage6_summary["wave6b_rl_router"] = run_stage6_wave6b_rl_router(
                    fam_npzs_rl,
                    market=market,
                    bw_profile=bw_profile,
                    device_str=args.device,
                    n_train_steps=max(16, int(args.rl_updates) // 4),
                    seed=seeds[0],
                    cuda_memory_fraction=float(getattr(args, "cuda_memory_fraction", 0.0)),
                    max_unified_mem_gib=max_unified_mem_gib,
                )

        if getattr(args, "enable_wave6c_post", False) and ens_npzs:
            stage6_summary["wave6c_post"] = run_stage6_wave6c_post(
                ens_npzs, market=market, device_str=args.device
            )
        stage6_summary["lifecycle_progression"] = dict(
            pretrain_stage=dict(enable_jepa_pretrain=bool(run_jepa_prod)),
            supervised_stage=dict(
                stop_mode=stop_mode,
                innovations_off=bool(eff_innov_off),
                enable_negative_aware=bool(eff_neg_aware),
                champions=list(ens_npzs.keys()),
            ),
            posttrain_stage=dict(
                wave6c_post_enabled=bool(getattr(args, "enable_wave6c_post", False)),
                wave6b_rl_enabled=bool(args.enable_wave6b_rl),
                wave6c_post_summary=stage6_summary.get("wave6c_post"),
                wave6b_rl_summary=stage6_summary.get("wave6b_rl_router"),
            ),
        )

        if args.run_cert and ens_npzs:
            cert_p = cert_dir / f"stage6_certification_{regime}_{bw_profile.precision}.json"
            cert_rep = run_stage6_14gate_certification(
                ens_npzs,
                regime=regime,
                market=market,
                cert_out_path=cert_p,
                n_boot=int(args.cert_boot),
                seed=seeds[0],
            )
            stage6_summary["certification_json"] = str(cert_p)
            stage6_summary["certified_models"] = list(cert_rep.get("models", {}).keys())

        _write_json_atomic(
            cert_dir / f"stage6_exec_summary_{regime}_{bw_profile.precision}.json",
            stage6_summary,
        )
        print(f"[STAGE-6 COMPLETE {regime}] -> {cert_dir}", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage-6 Super-Champion 3-Seed Strict-FP32 Certification Lab (<2024)"
    )
    ap.add_argument("--smoke-synthetic", action="store_true")
    ap.add_argument("--regimes", default="US_2013,CN_2013,US_2015")
    ap.add_argument("--champions", default="ALL")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument(
        "--precision",
        choices=VALID_PRECISION_MODES,
        default="fp32_strict",
        help="Strict IEEE FP32 default via blackwell_fp32_profile.py",
    )
    ap.add_argument("--hardware-target", choices=("auto", *VALID_HARDWARE_TARGETS), default="auto")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--tabm-k", type=int, default=0, help="0 = champion default (8)")
    ap.add_argument("--backbone-layers", type=int, default=0, help="0 = base depth")
    ap.add_argument("--memory-heads", type=int, default=0, help="0 = default heads")
    ap.add_argument("--num-experts", type=int, default=0, help="0 = champion default experts")
    ap.add_argument("--base-lr", type=float, default=0.0, help="<=0 = champion recipe default")
    ap.add_argument("--weight-decay", type=float, default=-1.0, help="<0 = champion recipe default")
    ap.add_argument(
        "--mm-arm",
        default="",
        choices=("", *MULTIMODAL_FRONTIER_ARMS),
        help="Empty = champion recipe default",
    )
    ap.add_argument(
        "--recency-half-life",
        type=int,
        default=0,
        help="<=0 = uniform; >0 = causal exponential recency half-life (sessions)",
    )
    ap.add_argument("--epochs", type=int, default=0, help="0 = regime default (fixed mode)")
    ap.add_argument(
        "--stop-mode",
        choices=("adaptive_learning", "fixed"),
        default="adaptive_learning",
        help="Pillar-4 adaptive learning-driven convergence stopping (default) or legacy fixed",
    )
    ap.add_argument("--min-epochs", type=int, default=4, help="Anti-underfitting minimum epochs")
    ap.add_argument(
        "--max-epochs",
        type=int,
        default=60,
        help="Explicit ceiling override for adaptive_learning (default uses --max-epochs-safety)",
    )
    ap.add_argument(
        "--max-epochs-safety",
        type=int,
        default=500,
        help="Uncapped adaptive_learning safety ceiling (default 500; stops on val convergence)",
    )
    ap.add_argument("--patience", type=int, default=4, help="Val plateau patience before warmdown")
    ap.add_argument("--warmdown-epochs", type=int, default=3, help="Phase-2 WSD warmdown epochs")
    ap.add_argument(
        "--overfit-gap-patience",
        type=int,
        default=2,
        help="Consecutive train-val divergence epochs triggering overfit_gap_guard_warmdown",
    )
    ap.add_argument(
        "--overfit-gap-tol",
        type=float,
        default=0.025,
        help="Minimum train-val RankIC gap threshold before overfit guard counts strikes",
    )
    ap.add_argument(
        "--min-abs-erank",
        type=float,
        default=1.005,
        help=(
            "Dimension-invariant absolute participation-rank collapse floor "
            "(0 disables; must be >= 0)"
        ),
    )
    ap.add_argument(
        "--min-erank-ratio",
        type=float,
        default=0.0,
        help="Optional relative eRank/D collapse floor (0.0 default = dimension-invariant)",
    )
    ap.add_argument(
        "--enable-jepa-pretrain",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in strictly unlabeled CrossSectionalJEPAPretrainer + dynamic JEPA stopping",
    )
    ap.add_argument("--jepa-min-epochs", type=int, default=2)
    ap.add_argument("--jepa-max-epochs", type=int, default=15)
    ap.add_argument("--jepa-patience", type=int, default=3)
    ap.add_argument("--max-assets", type=int, default=0, help="0 = full uncapped universe")
    ap.add_argument("--max-train-sessions", type=int, default=0)
    ap.add_argument("--rl-updates", type=int, default=400)
    ap.add_argument("--cert-boot", type=int, default=2000)
    ap.add_argument("--run-stage2", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--run-rl", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--enable-wave6b-rl",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave-6B EpistemicConformalRLMetaRouter + OGP + 19 PhD metrics",
    )
    ap.add_argument(
        "--enable-wave6c-post",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave-6C cal-only CausalPostTrainingCalibrator + TurnoverAwareAlphaShaper",
    )
    ap.add_argument(
        "--enable-negative-aware",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Opt-in Dual-Polarity Hard Negative Contrastive + Anti-Trap Failure Heads + "
            "Aleatoric/Epistemic Reject Gate (strictly disabled under --innovations-off)"
        ),
    )
    ap.add_argument(
        "--enable-wave7-noise-rejection",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Opt-in Wave-7A Extreme Signal-vs-Noise Disentanglement + Dual-Polarity Noise "
            "Deadzone Loss + RegimeGatedCausalTTC (strictly disabled under --innovations-off)"
        ),
    )
    ap.add_argument(
        "--enable-interloop",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Opt-in Wave-7F Noise-Aware Birkhoff-AttnRes Recurrent Intermediate Depth "
            "(controls *_interloop variants without mutating base F1..F5_super_champ; "
            "strictly disabled under --innovations-off)"
        ),
    )
    ap.add_argument(
        "--enable-conscious",
        "--enable-consciousness",
        dest="enable_conscious",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Opt-in Wave-8B Consciousness Predictive Brain Wrapper (controls *_conscious "
            "variants without mutating base F1..F5_super_champ; OFF under --innovations-off)"
        ),
    )
    ap.add_argument(
        "--enable-gauge",
        "--enable-riemannian-gauge",
        dest="enable_gauge",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Opt-in Wave-8D Causal Riemannian Gauge-Equivariant Operator (controls *_gauge "
            "variants without mutating base F1..F5_super_champ; OFF under --innovations-off)"
        ),
    )
    ap.add_argument(
        "--enable-apex-synthesis",
        dest="enable_apex_synthesis",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Opt-in Wave-11 SSPG-RS Apex Synthesis wrapper (controls *_apex_synthesis variants "
            "across F1..F5 + 3MEM_M8 without mutating base champions; OFF under --innovations-off)"
        ),
    )
    ap.add_argument(
        "--enable-10tf-fusion",
        dest="enable_10tf_fusion",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Opt-in Wave-11 10-Timeframe (1m..1y) + Intra-Session Trajectory + QuantMind "
            "MultiScale10TFFusionAdapter across F1..F5 + 3MEM_M8 (exact no-op when False)"
        ),
    )
    ap.add_argument(
        "--enable-obsessive-quant-toolkit",
        dest="enable_obsessive_quant_toolkit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Opt-in Wave-11 40-channel Obsessive Institutional Quant Financial Toolkit "
            "(ObsessiveQuantFusionLayer across F1..F5 + 3MEM_M8; exact no-op when False)"
        ),
    )
    ap.add_argument(
        "--crypto-pretrain-checkpoint",
        default="",
        help=(
            "Optional FM-8-isolated CRYPTO 24/7 trajectory pretrain checkpoint (.pt); transfers "
            "ONLY shape-matched backbone weights while keeping target heads/scalers strictly "
            "market-isolated"
        ),
    )
    ap.add_argument(
        "--enable-completedp",
        dest="enable_completedp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Opt-in Wave-11 Complete(d)P width-depth-duration scaling in "
            "ForeachCautiousOrthoAdamW.from_mup (fixes 1/m_N hidden WD shrinkage at D=512..2048+)"
        ),
    )
    ap.add_argument(
        "--completedp-depth-alpha",
        type=float,
        default=1.0,
        help="Complete(d)P depth scaling exponent alpha (default 1.0; 0.5 with QK-Norm)",
    )
    ap.add_argument(
        "--gross-floor",
        type=float,
        default=HARD_GROSS_FLOOR_MIN,
        help="Mandatory anti-cash-hiding gross exposure floor in [0.65, 1.0]",
    )
    ap.add_argument(
        "--node-id",
        default="",
        help="Optional dual-node identifier (e.g. node_a_us, node_b_cn) for zero-collision runs",
    )
    ap.add_argument(
        "--gpu-preload-sessions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Preload session tensors onto CUDA once for zero-H2D-stall streaming (when VRAM safe)",
    )
    ap.add_argument(
        "--artifact-dir",
        default="",
        help=(
            "Optional root dir saving best_model.pt, swa_model.pt, last_checkpoint.pt, "
            "config.json, and epoch_telemetry.jsonl.gz"
        ),
    )
    ap.add_argument(
        "--innovations-off",
        action="store_true",
        default=False,
        help="Disable MM1..3/DCA/OrthoGrad/ASAM/Soup/GRPO-LOTO/Wave-6A/TabM for TFM baselines",
    )
    ap.add_argument(
        "--enrich-dir",
        default="",
        help="Optional pre-2024 enriched splits directory override (defaults to ENRICH_DIR)",
    )
    ap.add_argument(
        "--d3-manifest",
        default="",
        help="Optional Stage-1 full-history D3+NoisePurity manifest.json for native memmap loading",
    )
    ap.add_argument(
        "--materialization-root",
        default="",
        help="Optional read-only pre-2024 raw materialization root paired with --d3-manifest",
    )
    ap.add_argument(
        "--external-multimodal-dir",
        default="",
        help=(
            "Optional Wave-7J external PIT multimodal root (strictly disabled under "
            "--innovations-off; fail-closed FM-8 & <2024 verified)"
        ),
    )
    ap.add_argument(
        "--master-v8-dir",
        default="",
        help=(
            "Optional Wave-8A Master v8 5-modality dataset root (strictly disabled under "
            "--innovations-off; fail-closed FM-8 & <2024 verified)"
        ),
    )
    ap.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable bit-exact selective gradient checkpointing (use_reentrant=False); "
            "default None = auto (ON for sm_121 US D >= 256); "
            "pass --no-gradient-checkpointing to opt out"
        ),
    )
    ap.add_argument(
        "--selective-activation-checkpointing",
        choices=("auto", "on", "off"),
        default="auto",
        help=(
            "V15 0-ULP selective activation checkpointing across Wave-3/Wave-4/DualSSA/UHH/Era/"
            "Coupling & stateless leaf blocks: 'auto' (default: ON at D >= 512, N >= 2048, or "
            "sm_121 US D >= 256), 'on', or 'off'"
        ),
    )
    ap.add_argument(
        "--cuda-memory-fraction",
        type=float,
        default=0.0,
        help=(
            "Per-process CUDA memory fraction in (0, 1]; 0.0 = auto "
            "(on sm_121 DGX GB10 unified memory: 0.45 US / 0.55 CN to prevent OS swap)"
        ),
    )
    ap.add_argument(
        "--max-unified-mem-gib",
        type=float,
        default=DEFAULT_MAX_UNIFIED_SYSTEM_GIB,
        help=(
            "Hard unified-memory ceiling in GiB on NVIDIA DGX Spark GB10 / sm_121 "
            "(default 117.0 GiB: host_used + cuda_cap <= 117.0 GiB with >= 5.0 GiB OS headroom; "
            "no-op on discrete RTX PRO 6000 sm_120 and H100 sm_90)"
        ),
    )
    ap.add_argument("--interloop-k", type=int, default=None, help="Bounded loop depth in [1, 3]")
    ap.add_argument("--noise-deadzone-w", type=float, default=None, help="Wave-7A deadzone weight")
    ap.add_argument("--w-crps", type=float, default=None, help="Override CRPS loss weight")
    ap.add_argument("--w-churn", type=float, default=None, help="Override churn penalty weight")
    ap.add_argument("--asam-rho", type=float, default=None, help="Override periodic ASAM rho")
    ap.add_argument(
        "--wave6a-map",
        default="",
        help="Opt-in Wave-6A per-champion JSON/file/preset ('all_arch', 'all_with_loss')",
    )
    ap.add_argument(
        "--v15-native-mode",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Opt-in V15 native mode (U-03): activates forward factor neutralization, "
            "geometry-strict muP/Complete(d)P param grouping, and scale-invariant readout scaling "
            "(default False => 0.000e+00 legacy parity)"
        ),
    )
    ap.add_argument(
        "--v15-denoise-v2",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Opt-in V15 Wave-2 causal denoising (V15CausalDenoisingPipeline): "
            "pure IEEE FP32/FP64 leak-free prefix purification per FM-8 partition "
            "(default False => 0.000e+00 exact no-op)"
        ),
    )
    ap.add_argument(
        "--v15-wave3-arch",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Opt-in V15 Wave-3 mathematical architecture organ (V15Wave3ArchitectureSuite): "
            "lazy Single-Zero residual organ across F1..F5 (default False => 0.000e+00 exact no-op)"
        ),
    )
    ap.add_argument(
        "--v15-trace-observability",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Opt-in Wave-4 V15ZeroSyncTraceHub zero-sync 16-bit device fault mask & FM-8/EraTag "
            "observability ledger (default False => 0.000e+00 overhead, 0 RNG/alloc)"
        ),
    )
    ap.add_argument(
        "--v15-trace-flush-every",
        type=int,
        default=16,
        help="Flush cadence in steps for V15ZeroSyncTraceHub ring buffer (default 16)",
    )
    ap.add_argument(
        "--v15-tierb-intelligence",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Pillar-1 unified V15 Tier-B Intelligence Organ (CausalSignalPurifier + "
            "DynamicEconomicGraph + DifferentiableObliviousTrees + OrthogonalRegimeMoE + "
            "0-ULP RankIC-invariant OrthogonalFM8DriftHead; default False => 0-ULP legacy parity)"
        ),
    )
    ap.add_argument(
        "--v15-jepa-world-warmstart",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pillar-1b strictly Mode-A Market-Physics JEPA warm-start on train split",
    )
    ap.add_argument("--v15-jepa-warmstart-epochs", type=int, default=2)
    ap.add_argument(
        "--v15-posttrain-sft-rl",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Pillar-2 TOGGLEABLE post-training SFT (DifferentiableKKT + CAGrad) + Multi-Week RL "
            "(WorldStepperV3 + DrGRPO) with fail-closed validation rollback (default False = OFF)"
        ),
    )
    ap.add_argument(
        "--v15-posttrain-mode",
        choices=("off", "sft", "rl", "sft_rl"),
        default="off",
        help="Pillar-2 toggleable post-training mode: off | sft | rl | sft_rl",
    )
    ap.add_argument("--v15-posttrain-rl-episodes", type=int, default=8)
    ap.add_argument(
        "--v15-blackwell-fastpath",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Pillar-3 pure-IEEE Blackwell fastpath (AsyncDoubleBufferedSessionPrefetcher + "
            "StrictIEEEFP32CUDAGraphRunner + fused FP64 Triton CS-ZScore/Kurtosis; PTX .ftz.f32=0)"
        ),
    )
    ap.add_argument(
        "--v15-auto-hpo-sizing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Pillar-5 dataset-derived Auto-Sizing (DS1 1926+ vs DS2 2000+) & zero-shot "
            "muP+Complete(d)P HPO transfer via V15EffectiveInfoAutoSizer + HEBO"
        ),
    )
    ap.add_argument(
        "--v15-dataset-world",
        choices=("ds1", "ds2", "dual"),
        default="ds2",
        help="Dataset world driving Pillar-5 auto-sizing (ds1=1926+, ds2=2000+, dual=both)",
    )
    ap.add_argument(
        "--v15-frontier-all",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable Pillars 1 + 3 + 5 together while keeping Pillar 2 (--v15-posttrain-sft-rl) "
            "independently toggleable"
        ),
    )
    ap.add_argument(
        "--v15-expert-tied-loop",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Toggleable ET-BLoM (Expert-Tied Block-Looped Market Reasoning) for F3/F5: loops the "
            "intermediate half (L//2, min 2) sharing routed experts & QKV weights while keeping "
            "landmarks/routers/norms separate per pass + KM-FPR damping (default False => 0-ULP)"
        ),
    )
    ap.add_argument(
        "--v15-etblom-passes",
        type=int,
        choices=(2, 3),
        default=2,
        help="ET-BLoM loop passes over the intermediate half: 2 (canonical paper default) or 3",
    )
    ap.add_argument(
        "--optimizer-mode",
        choices=("legacy", "muon_fp32_cwd"),
        default="legacy",
        help=(
            "Optimizer mode (U-05): 'legacy' (default) or pure-FP32 'muon_fp32_cwd' "
            "(Polar Express + CWD)"
        ),
    )
    ap.add_argument(
        "--loss-balancer-mode",
        choices=("static", "famo"),
        default="static",
        help="Multi-task loss balancer (U-06): 'static' (default) or 'famo' (FinanceFAMO)",
    )
    ap.add_argument(
        "--dfl-pcgrad-kappa",
        type=float,
        default=0.0,
        help="Opt-in h-space 2-group PCGrad conflict projection factor kappa >= 0 (U-06)",
    )
    ap.add_argument(
        "--tail-clamp-mode",
        choices=("legacy_050", "horizon_aware"),
        default="legacy_050",
        help="Tail-return clamp mode: 'legacy_050' (default) or 'horizon_aware'",
    )
    ap.add_argument(
        "--fixed-head-dim",
        type=int,
        default=0,
        help="Opt-in fixed head dimension d_head for width-scaling n_heads = D // d_head (U-01)",
    )
    ap.add_argument(
        "--mup-base-width",
        type=int,
        default=0,
        help=(
            "Override muP base_width (0 = canonical 64 in V15 native / muon_fp32_cwd modes, "
            "128 in non-V15 legacy trials)"
        ),
    )
    ap.add_argument(
        "--use-wsd-bema-tail",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable Warmup-Stable-Decay (WSD) + Cooldown-Reset Lazy BEMA tail evaluation "
            "in ScheduleFreeMuonOptimizer (default False => 0.000e+00 legacy parity)"
        ),
    )
    ap.add_argument(
        "--bema-rho",
        type=float,
        default=1.0,
        help="BEMA time-offset rho > 0 controlling short-cooldown bias cancellation (default 1.0)",
    )
    ap.add_argument(
        "--bema-kappa",
        type=float,
        default=0.5,
        help="BEMA Polyak decay exponent kappa in (0, 1] (default 0.5)",
    )
    ap.add_argument(
        "--bema-eta",
        type=float,
        default=0.5,
        help="BEMA Richardson lead decay exponent eta in (0, 1] (default 0.5)",
    )
    ap.add_argument(
        "--bema-lag-scale",
        type=float,
        default=1.0,
        help="BEMA Richardson extrapolation lead scale alpha_0 >= 0 (default 1.0)",
    )
    ap.add_argument(
        "--wsd-warmup-frac",
        type=float,
        default=0.05,
        help="WSD linear warmup fraction in [0, 1) (default 0.05)",
    )
    ap.add_argument(
        "--wsd-cooldown-frac",
        type=float,
        default=0.20,
        help="WSD 1-sqrt cooldown fraction in [0, 1] (default 0.20)",
    )
    ap.add_argument("--w-tail-mono", type=float, default=0.35)
    ap.add_argument("--run-cert", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out-gz", default=str(DEFAULT_OUT_GZ))
    ap.add_argument("--npz-dir", default=str(DEFAULT_NPZ_DIR))
    ap.add_argument("--cert-dir", default=str(DEFAULT_CERT_DIR))
    ns = ap.parse_args(argv)
    _validate_max_unified_mem_gib(ns.max_unified_mem_gib)
    _validate_trainer_wsd_bema_args(
        use_wsd_bema_tail=bool(ns.use_wsd_bema_tail),
        bema_rho=ns.bema_rho,
        bema_kappa=ns.bema_kappa,
        bema_eta=ns.bema_eta,
        bema_lag_scale=ns.bema_lag_scale,
        wsd_warmup_frac=ns.wsd_warmup_frac,
        wsd_cooldown_frac=ns.wsd_cooldown_frac,
        mup_base_width=ns.mup_base_width,
    )
    if (
        bool(ns.use_wsd_bema_tail)
        and str(ns.optimizer_mode) != "muon_fp32_cwd"
        and bool(getattr(ns, "enable_completedp", False))
        and not bool(getattr(ns, "innovations_off", False))
    ):
        raise ValueError(
            "use_wsd_bema_tail=True with --enable-completedp requires ScheduleFreeMuonOptimizer "
            "(pass --optimizer-mode muon_fp32_cwd)"
        )
    return ns


def apply_fe2_scale_only_causal_revin(
    x: torch.Tensor,
    *,
    window: int = 20,
    valid_mask: torch.Tensor | None = None,
    era_tag: torch.Tensor | None = None,
    fm8_partition_id: torch.Tensor | None = None,
    enabled: bool = True,
    **kwargs: Any,
) -> torch.Tensor:
    """Opt-in FE-2 ``scale_only_causal_revin_fp32`` wiring helper (no-op when ``enabled=False``)."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"FE-2 requires torch.Tensor, got {type(x).__name__}")
    dev_t = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
    if torch.is_autocast_enabled(dev_t):
        raise TypeError("STRICT_FP32_POLICY_VIOLATION (#1934): active autocast forbidden in FE-2")
    if x.is_complex() or x.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): FE-2 rejects forbidden dtype {x.dtype} "
            "(only float32/float64 allowed)"
        )
    if not enabled:
        return x
    from mars_titan.v15.kernels.triton_v15_fe_and_targets import scale_only_causal_revin_fp32

    out = scale_only_causal_revin_fp32(
        x,
        window=int(window),
        valid_mask=valid_mask,
        era_tag=era_tag,
        fm8_partition_id=fm8_partition_id,
        **kwargs,
    )
    return out[0] if isinstance(out, tuple) else out


def compute_fe3_devolatilized_qis_cov(
    returns: torch.Tensor,
    *,
    fm8_partition_id: torch.Tensor | None = None,
    asset_vol: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    era_tag: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Opt-in FE-3 ``devolatilized_ledoit_wolf_qis_fp64`` wiring helper (exact FM-8 block-diag)."""
    if not isinstance(returns, torch.Tensor):
        raise TypeError(f"FE-3 requires torch.Tensor, got {type(returns).__name__}")
    dev_t = returns.device.type if returns.device.type in ("cuda", "cpu") else "cpu"
    if torch.is_autocast_enabled(dev_t):
        raise TypeError("STRICT_FP32_POLICY_VIOLATION (#1934): active autocast forbidden in FE-3")
    if returns.is_complex() or returns.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): FE-3 rejects forbidden dtype {returns.dtype} "
            "(only float32/float64 allowed)"
        )
    from mars_titan.v15.kernels.triton_v15_fe_and_targets import devolatilized_ledoit_wolf_qis_fp64

    return devolatilized_ledoit_wolf_qis_fp64(
        returns,
        fm8_partition_id=fm8_partition_id,
        asset_vol=asset_vol,
        valid_mask=valid_mask,
        era_tag=era_tag,
        **kwargs,
    )


_DENOISE_V2_ALLOWED_KWARGS: frozenset[str] = frozenset(
    {
        "staleness_age",
        "streams",
        "streams_era_tags",
        "streams_staleness_age",
        "open_px",
        "high_px",
        "low_px",
        "close_px",
        "adv_usd",
        "matured_at_ts_ns",
        "decision_cutoff_ts_ns",
    }
)


def apply_v15_causal_denoising_v2(
    x: torch.Tensor,
    *,
    family_id: str = "F1",
    fm8_partition_id: torch.Tensor | np.ndarray | Sequence[int] | None = None,
    era_tag: torch.Tensor | np.ndarray | None = None,
    timestamps_ns: torch.Tensor | np.ndarray | None = None,
    enabled: bool = False,
    data_mode: Any = None,
    config: Any | None = None,
    return_output: bool = False,
    **kwargs: Any,
) -> Any:
    """Opt-in Wave-2 ``V15CausalDenoisingPipeline`` wrapper (``enabled=False => 0.000e+00``).

    Fail-closed under ``#1934``: unconditionally rejects sub-FP32 (``float16``, ``bfloat16``,
    ``float8*``) and ``complex*`` tensors, unknown keyword arguments, illegal ``FM-8`` partitions,
    non-canonical families, and Mode-A / PIT maturity violations even when ``enabled=False``.
    Imports lazily to preserve zero import-time PyTorch knob mutations.
    """
    if type(enabled) is not bool:
        raise TypeError(f"enabled must be strict bool, got {type(enabled).__name__}")
    if type(return_output) is not bool:
        raise TypeError(f"return_output must be strict bool, got {type(return_output).__name__}")
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be torch.Tensor, got {type(x).__name__}")
    if x.is_complex() or x.dtype != torch.float32:
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): apply_v15_causal_denoising_v2 requires pure "
            f"IEEE torch.float32 input (rejecting {x.dtype})"
        )
    if x.ndim != 2:
        raise ValueError(f"x must have 2D shape (T, N), got {tuple(x.shape)}")
    unknown_kw = sorted(set(kwargs.keys()) - _DENOISE_V2_ALLOWED_KWARGS)
    if unknown_kw:
        raise TypeError(f"Unexpected keyword argument(s) for denoise_v2: {unknown_kw}")

    from mars_titan.v15.contracts.types import DataMode
    from mars_titan.v15.data_pipeline.causal_denoising_innovations_v2 import (
        V15CausalDenoisingConfig,
        V15CausalDenoisingPipeline,
        assert_canonical_family_id,
    )

    fam = assert_canonical_family_id(family_id)
    mode = DataMode.MODE_A_PRE2024 if data_mode is None else data_mode
    if config is not None:
        if not isinstance(config, V15CausalDenoisingConfig):
            raise TypeError(f"config must be V15CausalDenoisingConfig, got {type(config).__name__}")
        cfg = replace(config, enabled=enabled) if config.enabled != enabled else config
    else:
        cfg = V15CausalDenoisingConfig(
            enabled=enabled,
            family_id=fam,
            data_mode=mode,
            bridge_mode="purify",
        )

    part_ids: Any = (
        np.full(int(x.shape[1]), 17, dtype=np.int64)
        if fm8_partition_id is None
        else fm8_partition_id
    )
    pipe = V15CausalDenoisingPipeline(cfg)
    out = pipe(
        x,
        part_ids,
        era_tags=era_tag,
        timestamps_ns=timestamps_ns,
        **kwargs,
    )
    if return_output:
        return out
    return x if not enabled else out.denoised_fp32


_CANONICAL_FM8_LEGAL_PIDS: frozenset[int] = frozenset({17, 18, 22, 23, 35, 38, 39, 52, 53})
_SESSION_FM8_ALLOWED_PIDS: frozenset[int] = frozenset({-1, 17, 18, 22, 23, 35, 38, 39, 52, 53})
_SIGNED_TORCH_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_NS_PER_DAY_PY: int = 86_400_000_000_000
_INT64_MIN_PY: int = -(1 << 63)
_INT64_MAX_PY: int = (1 << 63) - 1
_MIN_INT64_NS_DAY_PY: int = -((1 << 63) // _NS_PER_DAY_PY)
_SESSION_FM8_LUT_CPU_CACHE: list[torch.Tensor] = []


def _get_session_fm8_lut_cpu() -> torch.Tensor:
    """Return cached 129-entry CPU bool LUT (`code + 1`) over `{-1} | legal_9`."""
    if not _SESSION_FM8_LUT_CPU_CACHE:
        lut = torch.zeros((129,), dtype=torch.bool, device="cpu")
        lut[0] = True  # PAD = -1 -> index 0
        for code in _CANONICAL_FM8_LEGAL_PIDS:
            lut[code + 1] = True
        _SESSION_FM8_LUT_CPU_CACHE.append(lut)
    return _SESSION_FM8_LUT_CPU_CACHE[0]


def _parse_strict_day_int_scalar(dv: Any, *, ctx_label: str) -> int:
    """Parse scalar `day_int` (int / np.integer / 0-D int ndarray / 0-D or 1-el int Tensor)."""
    if isinstance(dv, (bool, np.bool_)):
        raise TypeError(
            f"Invalid day_int type at {ctx_label}: bool is forbidden, expected integer scalar"
        )
    if type(dv) is int or isinstance(dv, np.integer):
        return int(dv)
    if isinstance(dv, np.ndarray):
        if (
            isinstance(dv, np.ma.MaskedArray)
            or dv.dtype == np.bool_
            or not np.issubdtype(dv.dtype, np.integer)
        ):
            raise TypeError(
                f"Invalid day_int dtype at {ctx_label}: expected integer ndarray, got {dv.dtype}"
            )
        if dv.ndim != 0:
            raise ValueError(
                f"Malformed day_int at {ctx_label}: expected 0-D integer ndarray, "
                f"got shape={dv.shape}"
            )
        return int(dv.item())
    if isinstance(dv, torch.Tensor):
        if dv.is_floating_point() or dv.is_complex() or dv.dtype == torch.bool:
            raise TypeError(
                f"Invalid day_int dtype at {ctx_label}: expected integer tensor, got {dv.dtype}"
            )
        if dv.ndim > 1 or int(dv.numel()) != 1:
            raise ValueError(
                f"Malformed day_int at {ctx_label}: expected 0-D or 1-element integer tensor, "
                f"got shape={tuple(dv.shape)}"
            )
        return int(dv.detach().item())
    raise TypeError(
        f"Invalid day_int type at {ctx_label}: expected scalar integer, got {type(dv).__name__}"
    )


def _validate_1d_signed_int_seq_np(
    raw: Any,
    n_rows: int,
    *,
    field_name: str,
    ctx_label: str,
) -> np.ndarray:
    """Validate 1D signed-int64 sequence (Tensor / ndarray / list / tuple) of length `n_rows`."""
    if isinstance(raw, torch.Tensor):
        if (
            raw.ndim != 1
            or int(raw.shape[0]) != n_rows
            or raw.dtype not in _SIGNED_TORCH_INT_DTYPES
        ):
            raise ValueError(
                f"Malformed {field_name} at {ctx_label}: expected 1D signed integer tensor of "
                f"length {n_rows}, got shape={tuple(raw.shape)}, dtype={raw.dtype}"
            )
        return raw.detach().to(device="cpu", dtype=torch.int64).numpy().copy()
    if isinstance(raw, np.ndarray):
        if (
            isinstance(raw, np.ma.MaskedArray)
            or raw.ndim != 1
            or int(raw.shape[0]) != n_rows
            or raw.dtype.kind != "i"
            or raw.dtype.itemsize not in (1, 2, 4, 8)
        ):
            raise ValueError(
                f"Malformed {field_name} at {ctx_label}: expected 1D signed integer ndarray of "
                f"length {n_rows}, got shape={getattr(raw, 'shape', None)}, "
                f"dtype={getattr(raw, 'dtype', None)}"
            )
        return np.asarray(raw, dtype=np.int64).copy()
    if isinstance(raw, (list, tuple)):
        if len(raw) != n_rows:
            raise ValueError(
                f"Malformed {field_name} at {ctx_label}: expected 1D signed integer sequence of "
                f"length {n_rows}, got len={len(raw)}"
            )
        vals: list[int] = []
        for x in raw:
            if isinstance(x, (bool, np.bool_)) or not (
                type(x) is int or (isinstance(x, np.signedinteger) and x.dtype.kind == "i")
            ):
                raise ValueError(
                    f"Malformed {field_name} at {ctx_label}: non-signed-integer element "
                    f"of type {type(x).__name__}"
                )
            iv = int(x)
            if iv < _INT64_MIN_PY or iv > _INT64_MAX_PY:
                raise ValueError(
                    f"Malformed {field_name} at {ctx_label}: integer overflow out of int64 range"
                )
            vals.append(iv)
        return np.asarray(vals, dtype=np.int64)
    raise ValueError(
        f"Malformed {field_name} at {ctx_label}: unsupported type {type(raw).__name__} "
        f"(expected 1D signed integer sequence of length {n_rows})"
    )


def _validate_session_fm8_np(
    sess: Mapping[str, Any],
    n_rows: int,
    *,
    default_pid: int | None,
    ctx_label: str,
) -> np.ndarray | None:
    """Validate `fm8_partition_ids` / `fm8_partition_id` on a session dict (rejecting conflicts)."""
    raw_pl = sess.get("fm8_partition_ids")
    raw_sg = sess.get("fm8_partition_id")
    arr_pl: np.ndarray | None = None
    arr_sg: np.ndarray | None = None
    if raw_pl is not None:
        arr_pl = _validate_1d_signed_int_seq_np(
            raw_pl, n_rows, field_name="fm8_partition_ids", ctx_label=ctx_label
        )
        for pid_v in arr_pl.tolist():
            if pid_v not in _SESSION_FM8_ALLOWED_PIDS:
                raise ValueError(
                    f"ILLEGAL_FM8_PARTITION_ID at {ctx_label}: {pid_v} not in legal "
                    f"set {sorted(_CANONICAL_FM8_LEGAL_PIDS)}"
                )
    if raw_sg is not None:
        arr_sg = _validate_1d_signed_int_seq_np(
            raw_sg, n_rows, field_name="fm8_partition_ids", ctx_label=ctx_label
        )
        for pid_v in arr_sg.tolist():
            if pid_v not in _SESSION_FM8_ALLOWED_PIDS:
                raise ValueError(
                    f"ILLEGAL_FM8_PARTITION_ID at {ctx_label}: {pid_v} not in legal "
                    f"set {sorted(_CANONICAL_FM8_LEGAL_PIDS)}"
                )
    if arr_pl is not None and arr_sg is not None:
        if not np.array_equal(arr_pl, arr_sg):
            raise ValueError(f"Conflicting fm8_partition_ids and fm8_partition_id at {ctx_label}")
        return arr_pl
    if arr_pl is not None:
        return arr_pl
    if arr_sg is not None:
        return arr_sg
    if default_pid is not None:
        return np.full(n_rows, default_pid, dtype=np.int64)
    return None


def _validate_session_fm8_tensor(
    raw_pids: Any,
    n_assets: int,
    *,
    key_name: str = "fm8_partition_ids",
) -> torch.Tensor:
    """Strictly validate 1D signed-integer `torch.Tensor` FM-8 partition IDs in `{-1} | legal_9`."""
    if not isinstance(raw_pids, torch.Tensor):
        raise TypeError(
            f"Malformed {key_name}: expected 1D signed integer torch.Tensor of length {n_assets}, "
            f"got {type(raw_pids).__name__}"
        )
    if raw_pids.dtype not in _SIGNED_TORCH_INT_DTYPES:
        raise TypeError(
            f"Malformed {key_name}: expected signed integer torch.Tensor dtype "
            f"(int8/int16/int32/int64), got {raw_pids.dtype}"
        )
    if raw_pids.ndim != 1 or int(raw_pids.shape[0]) != int(n_assets):
        raise ValueError(
            f"Malformed {key_name}: expected 1D tensor of shape ({n_assets},), "
            f"got shape={tuple(raw_pids.shape)}"
        )
    if n_assets > 0 and raw_pids.device.type == "cpu":
        p_cpu = raw_pids.detach().to(dtype=torch.int64)
        lut = _get_session_fm8_lut_cpu()
        in_bounds = (p_cpu >= -1) & (p_cpu < 128)
        lut_ok = in_bounds & lut[(p_cpu + 1).clamp(0, 128)]
        # Zero-sync OOB trap: 0 host syncs on valid batches; materializes bad_codes only on error.
        trap = torch.zeros((1,), dtype=torch.long, device=p_cpu.device)
        try:
            _ = torch.index_select(trap, 0, (~lut_ok).any().to(dtype=torch.long).reshape(1))
        except (IndexError, RuntimeError) as exc:
            bad_codes = sorted({int(x) for x in torch.unique(p_cpu[~lut_ok]).tolist()})
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_ID: {key_name} contains codes {bad_codes} not in "
                f"{{-1}} | canonical 9-code legal allowlist {sorted(_CANONICAL_FM8_LEGAL_PIDS)}"
            ) from exc
    elif n_assets > 0 and not (raw_pids.is_cuda and torch.cuda.is_current_stream_capturing()):
        p_cpu = raw_pids.detach().to(device="cpu", dtype=torch.int64)
        lut = _get_session_fm8_lut_cpu()
        in_bounds = (p_cpu >= -1) & (p_cpu < 128)
        lut_ok = in_bounds & lut[(p_cpu + 1).clamp(0, 128)]
        if not bool(lut_ok.all().item()):
            bad_codes = sorted({int(x) for x in torch.unique(p_cpu[~lut_ok]).tolist()})
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_ID: {key_name} contains codes {bad_codes} not in "
                f"{{-1}} | canonical 9-code legal allowlist {sorted(_CANONICAL_FM8_LEGAL_PIDS)}"
            )
    return raw_pids


def _resolve_session_fm8_tensor(
    batch: Mapping[str, Any] | None,
    n_assets: int,
    *,
    extra_kw: Mapping[str, Any] | None = None,
    v15_ctx: Any = None,
    check_v15_ctx: bool = False,
) -> torch.Tensor | None:
    """Resolve and strictly validate all non-None FM-8 tensor carriers without silent fallback."""
    cands: list[tuple[str, torch.Tensor]] = []
    if isinstance(batch, Mapping):
        if batch.get("fm8_partition_ids") is not None:
            cands.append(
                (
                    "fm8_partition_ids",
                    _validate_session_fm8_tensor(
                        batch["fm8_partition_ids"], n_assets, key_name="fm8_partition_ids"
                    ),
                )
            )
        if batch.get("fm8_partition_id") is not None:
            cands.append(
                (
                    "fm8_partition_id",
                    _validate_session_fm8_tensor(
                        batch["fm8_partition_id"], n_assets, key_name="fm8_partition_id"
                    ),
                )
            )
    if isinstance(extra_kw, Mapping):
        if extra_kw.get("fm8_partition_ids") is not None:
            cands.append(
                (
                    "kwargs.fm8_partition_ids",
                    _validate_session_fm8_tensor(
                        extra_kw["fm8_partition_ids"], n_assets, key_name="fm8_partition_ids"
                    ),
                )
            )
        if extra_kw.get("fm8_partition_id") is not None:
            cands.append(
                (
                    "kwargs.fm8_partition_id",
                    _validate_session_fm8_tensor(
                        extra_kw["fm8_partition_id"], n_assets, key_name="fm8_partition_id"
                    ),
                )
            )
    if check_v15_ctx and v15_ctx is not None:
        ctx_fm8 = getattr(v15_ctx, "fm8_partition_id", None)
        if isinstance(ctx_fm8, torch.Tensor):
            cands.append(
                (
                    "v15_context.fm8_partition_id",
                    _validate_session_fm8_tensor(
                        ctx_fm8, n_assets, key_name="v15_context.fm8_partition_id"
                    ),
                )
            )
    if not cands:
        return None
    first_name, first_t = cands[0]
    if len(cands) > 1 and not (first_t.is_cuda and torch.cuda.is_current_stream_capturing()):
        first_cpu = first_t.detach().to(device="cpu", dtype=torch.int64)
        for other_name, other_t in cands[1:]:
            other_cpu = other_t.detach().to(device="cpu", dtype=torch.int64)
            if not torch.equal(first_cpu, other_cpu):
                raise ValueError(
                    f"Conflicting FM-8 partition carriers ({first_name} vs {other_name})"
                )
    return first_t


def _is_spectral_norm_buffer(owner_mod: nn.Module, leaf_name: str) -> bool:
    """Return True iff `leaf_name` on `owner_mod` is a parameter-coupled spectral-norm vector."""
    cls_name = type(owner_mod).__name__
    if cls_name in ("_SpectralLinear", "_SpectralNorm"):
        return leaf_name in ("u", "v", "_u", "_v")
    if leaf_name in ("weight_u", "weight_v"):
        return True
    return leaf_name in ("u", "v", "_u", "_v") and callable(
        getattr(owner_mod, "update_spectral_buffers", None)
    )


def _partition_fm8_buffers(
    root_mod: nn.Module,
) -> tuple[list[tuple[str, torch.Tensor]], list[tuple[str, torch.Tensor]]]:
    """Split `root_mod` buffers into `(partition_mutable_bufs, spectral_weight_bufs)`."""
    mut_refs: list[tuple[str, torch.Tensor]] = []
    spec_refs: list[tuple[str, torch.Tensor]] = []
    seen_ids: set[int] = set()
    for mod_prefix, sub_mod in root_mod.named_modules():
        for leaf_bn, bv in sub_mod.named_buffers(recurse=False):
            if not isinstance(bv, torch.Tensor):
                continue
            bid = id(bv)
            if bid in seen_ids:
                continue
            seen_ids.add(bid)
            full_bn = f"{mod_prefix}.{leaf_bn}" if mod_prefix else leaf_bn
            if _is_spectral_norm_buffer(sub_mod, leaf_bn):
                spec_refs.append((full_bn, bv))
            else:
                mut_refs.append((full_bn, bv))
    return mut_refs, spec_refs


def _apply_denoise_v2_to_splits(
    *,
    train_s: list[dict[str, Any]],
    val_s: list[dict[str, Any]],
    cal_s: list[dict[str, Any]] | None,
    eval_s: list[dict[str, Any]],
    family_id: str,
    market: str,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Chronologically align & causally denoise ``train -> val -> cal -> eval`` by ``asset_ids``.

    Closes `#2745 P1-1`, `#2737 P1-03/P2-03`, `#2756 P2-3`, `#2818 W2F-F4-P2-02`, & `#2825 P1-1`:
      - Aligns sessions by canonical ``asset_ids`` union (never raw positional ``pt[:min_n, 0]``),
      - Strictly validates ``day_int``, ``asset_ids``, and ``fm8_partition_id(s)`` fail-closed,
      - Masks ``PAD=-1`` rows as ``ERA_ABSENT (-1)`` (never crashing on ``-1`` pad sentinels),
      - Fails closed on non-monotonic ``day_int`` or per-asset FM-8 partition flips,
      - Supports ``len(train_s) >= 1`` (including unconditional ``#1934`` ``prices`` dtype check),
      - Runs strictly causal prefix denoising across ``train -> val -> cal -> eval`` without
        ever mutating caller ``splits`` in-place.
    """
    from mars_titan.v15.contracts.types import DataMode as _V15DataMode
    from mars_titan.v15.data_pipeline.causal_denoising_innovations_v2 import (
        SEAL_CUTOFF_TS_NS as _DEN_SEAL_CUTOFF_NS,
    )
    from mars_titan.v15.data_pipeline.causal_denoising_innovations_v2 import (
        SealViolationError as _DenSealViolationError,
    )

    cal_distinct = (cal_s is not None) and (len(cal_s) > 0) and (cal_s is not val_s)
    split_specs: list[tuple[str, list[dict[str, Any]]]] = [("train", list(train_s))]
    if len(val_s) > 0:
        split_specs.append(("val", list(val_s)))
    if cal_distinct and cal_s is not None:
        split_specs.append(("cal", list(cal_s)))
    if len(eval_s) > 0:
        split_specs.append(("eval", list(eval_s)))

    all_meta: list[tuple[str, int, dict[str, Any]]] = []
    for sname, slist in split_specs:
        for sidx, sdict in enumerate(slist):
            all_meta.append((sname, sidx, sdict))

    if len(train_s) < 1 or not all_meta:
        cal_out = list(cal_s) if cal_distinct and cal_s is not None else list(val_s)
        return list(train_s), list(val_s), cal_out, list(eval_s), {}

    for _sname, _sidx, _sess in all_meta:
        _pt = _sess.get("prices")
        if not (
            isinstance(_pt, torch.Tensor)
            and _pt.ndim == 2
            and int(_pt.shape[0]) >= 1
            and int(_pt.shape[1]) >= 1
        ):
            cal_out = list(cal_s) if cal_distinct and cal_s is not None else list(val_s)
            return list(train_s), list(val_s), cal_out, list(eval_s), {}
        if _pt.is_complex() or _pt.dtype != torch.float32:
            raise TypeError(
                "STRICT_FP32_POLICY_VIOLATION (#1934): session prices must be pure IEEE "
                f"torch.float32 when v15_denoise_v2=True (got {_pt.dtype} in {_sname}[{_sidx}])"
            )

    # Strictly monotonic increasing `day_int` + int64 ns overflow + Mode-A pre-2024 seal check
    _d2_ts: np.ndarray | None = None
    _present_days: list[tuple[int, int]] = []
    for _idx_d, (_sn_d, _si_d, _sess_d) in enumerate(all_meta):
        _dv_raw = _sess_d.get("day_int")
        if _dv_raw is None:
            continue
        _dv_i = _parse_strict_day_int_scalar(_dv_raw, ctx_label=f"{_sn_d}[{_si_d}]")
        if _dv_i < _MIN_INT64_NS_DAY_PY:
            raise ValueError(
                f"day_int={_dv_i} at {_sn_d}[{_si_d}] overflows signed int64 nanoseconds "
                f"(< {_MIN_INT64_NS_DAY_PY})"
            )
        _ts_ns_i = _dv_i * _NS_PER_DAY_PY
        if _ts_ns_i >= int(_DEN_SEAL_CUTOFF_NS):
            raise _DenSealViolationError(
                f"MODE_A_PRE2024 seal violation in v15_denoise_v2 at {_sn_d}[{_si_d}]: "
                f"day_int={_dv_i} ({_ts_ns_i} ns >= {int(_DEN_SEAL_CUTOFF_NS)})"
            )
        _present_days.append((_idx_d, _dv_i))

    if len(_present_days) >= 2:
        _p_vals = [d_v for _, d_v in _present_days]
        if any(_p_vals[k + 1] <= _p_vals[k] for k in range(len(_p_vals) - 1)):
            raise ValueError(
                "v15_denoise_v2 requires strictly monotonically increasing day_int across "
                f"chronological sessions; got non-monotonic sequence {_p_vals[:8]}"
            )
    if len(_present_days) == len(all_meta):
        _d2_ts = np.asarray(
            [d_v * _NS_PER_DAY_PY for _, d_v in _present_days],
            dtype=np.int64,
        )

    _mkt_pid = 52 if market == "CRYPTO" else (35 if market == "CN" else 17)
    _max_valid_aid = (1 << 62) - 1
    aid_to_pid: dict[int, int] = {}
    sess_row_maps: list[list[tuple[int, int]]] = []  # per session: list of (row_idx, aid)

    for _sname, _sidx, _sess in all_meta:
        _ctx_lbl = f"{_sname}[{_sidx}]"
        _pt = _sess["prices"]
        n_rows = int(_pt.shape[0])
        _aid_raw = _sess.get("asset_ids")
        if _aid_raw is not None:
            aids_np = _validate_1d_signed_int_seq_np(
                _aid_raw, n_rows, field_name="asset_ids", ctx_label=_ctx_lbl
            )
            if bool(np.any((aids_np < -1) | (aids_np > _max_valid_aid))):
                raise ValueError(
                    f"Malformed asset_ids at {_ctx_lbl}: values must lie in [-1, {_max_valid_aid}]"
                )
        else:
            aids_np = np.arange(n_rows, dtype=np.int64)

        pids_opt = _validate_session_fm8_np(_sess, n_rows, default_pid=_mkt_pid, ctx_label=_ctx_lbl)
        pids_np = pids_opt if pids_opt is not None else np.full(n_rows, _mkt_pid, dtype=np.int64)

        row_pairs: list[tuple[int, int]] = []
        for r in range(n_rows):
            aid_i = int(aids_np[r])
            pid_i = int(pids_np[r])
            if aid_i < 0 or aid_i > _max_valid_aid or pid_i == -1:
                continue
            prev_pid = aid_to_pid.get(aid_i)
            if prev_pid is not None and prev_pid != pid_i:
                raise ValueError(
                    f"FM-8 partition flip for asset_id={aid_i}: {prev_pid} -> {pid_i} "
                    f"at {_sname}[{_sidx}]"
                )
            aid_to_pid[aid_i] = pid_i
            row_pairs.append((r, aid_i))
        sess_row_maps.append(row_pairs)

    t_all = len(all_meta)
    union_aids = sorted(aid_to_pid.keys())
    if len(union_aids) == 0:
        _panel = np.zeros((t_all, 1), dtype=np.float32)
        _era_tags = np.full((t_all, 1), -1, dtype=np.int8)
        _u_pids = np.asarray([_mkt_pid], dtype=np.int64)
        aid_to_col: dict[int, int] = {}
    else:
        u_cnt = len(union_aids)
        aid_to_col = {a: idx for idx, a in enumerate(union_aids)}
        _panel = np.zeros((t_all, u_cnt), dtype=np.float32)
        _era_tags = np.full((t_all, u_cnt), -1, dtype=np.int8)
        _u_pids = np.asarray([aid_to_pid[a] for a in union_aids], dtype=np.int64)
        for ti, ((_, _, _sess), rpairs) in enumerate(zip(all_meta, sess_row_maps, strict=True)):
            col0 = _sess["prices"][:, 0].detach().to(device="cpu", dtype=torch.float32).numpy()
            for r, aid_i in rpairs:
                c = aid_to_col[aid_i]
                v = float(col0[r])
                if math.isfinite(v):
                    _panel[ti, c] = v
                    _era_tags[ti, c] = 1

    _panel_t = torch.from_numpy(_panel)
    with torch.no_grad():
        _d2_out = apply_v15_causal_denoising_v2(
            _panel_t,
            family_id=family_id,
            fm8_partition_id=_u_pids,
            era_tag=_era_tags,
            timestamps_ns=_d2_ts,
            enabled=True,
            data_mode=_V15DataMode.MODE_A_PRE2024,
            return_output=True,
        )
    _d2_den = _d2_out.denoised_fp32
    _obs_mask = torch.from_numpy(_era_tags == 1)
    if bool(_obs_mask.any().item()):
        _d2_rms = float(
            (_d2_den[_obs_mask].to(torch.float64) - _panel_t[_obs_mask].to(torch.float64))
            .pow(2)
            .mean()
            .sqrt()
            .item()
        )
    else:
        _d2_rms = 0.0

    # Scatter denoised values back into cloned session dicts/tensors (zero in-place mutation!)
    cloned_by_split: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "val": [],
        "cal": [],
        "eval": [],
    }
    for ti, ((sname, _, _sess), rpairs) in enumerate(zip(all_meta, sess_row_maps, strict=True)):
        _p_orig = _sess["prices"]
        _p_clone = _p_orig.clone()
        if rpairs and aid_to_col:
            r_idxs = torch.tensor([r for r, _ in rpairs], dtype=torch.long)
            c_idxs = torch.tensor([aid_to_col[a] for _, a in rpairs], dtype=torch.long)
            den_vals = _d2_den[ti, c_idxs].to(device=_p_clone.device, dtype=_p_clone.dtype)
            _p_clone[r_idxs.to(device=_p_clone.device), 0] = den_vals
        _sess_copy = dict(_sess)
        _sess_copy["prices"] = _p_clone
        cloned_by_split[sname].append(_sess_copy)

    out_tr = cloned_by_split["train"]
    out_va = cloned_by_split["val"]
    out_ca = cloned_by_split["cal"] if cal_distinct else out_va
    out_ev = cloned_by_split["eval"]
    return (
        out_tr,
        out_va,
        out_ca,
        out_ev,
        dict(
            denoise_v2_applied=True,
            denoise_v2_audit_sha256=str(_d2_out.audit_sha256),
            denoise_v2_rms_delta=_d2_rms,
            denoise_v2_splits_applied=[sname for sname, _ in split_specs],
            denoise_v2_union_assets=len(union_aids),
        ),
    )


def _apply_fe2_revin_to_splits(
    *,
    train_s: list[dict[str, Any]],
    val_s: list[dict[str, Any]],
    cal_s: list[dict[str, Any]] | None,
    eval_s: list[dict[str, Any]],
    fe2_fn: Any,
    device: torch.device,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Causally apply FE-2 scale-only RevIN across chronological cloned splits for native mode."""
    cal_distinct = (cal_s is not None) and (len(cal_s) > 0) and (cal_s is not val_s)
    split_specs: list[tuple[str, list[dict[str, Any]]]] = [("train", list(train_s))]
    if len(val_s) > 0:
        split_specs.append(("val", list(val_s)))
    if cal_distinct and cal_s is not None:
        split_specs.append(("cal", list(cal_s)))
    if len(eval_s) > 0:
        split_specs.append(("eval", list(eval_s)))
    all_meta: list[tuple[str, int, dict[str, Any]]] = [
        (sname, sidx, sdict) for sname, slist in split_specs for sidx, sdict in enumerate(slist)
    ]
    if not all_meta:
        cal_out = list(cal_s) if cal_distinct and cal_s is not None else list(val_s)
        return list(train_s), list(val_s), cal_out, list(eval_s), {}

    _max_valid_aid = (1 << 62) - 1
    row_aids_list: list[list[int]] = []
    aid_set: set[int] = set()
    for _sname, _sidx, _sess in all_meta:
        _ctx_lbl = f"{_sname}[{_sidx}]"
        _pt = _sess.get("prices")
        if not (
            isinstance(_pt, torch.Tensor)
            and _pt.ndim == 2
            and int(_pt.shape[0]) >= 1
            and int(_pt.shape[1]) >= 1
        ):
            cal_out = list(cal_s) if cal_distinct and cal_s is not None else list(val_s)
            return list(train_s), list(val_s), cal_out, list(eval_s), {}
        if _pt.is_complex() or _pt.dtype != torch.float32:
            raise TypeError(
                "STRICT_FP32_POLICY_VIOLATION (#1934): session prices must be pure IEEE "
                f"torch.float32 in _apply_fe2_revin_to_splits (got {_pt.dtype} in {_ctx_lbl})"
            )
        n_r = int(_pt.shape[0])
        ar = _sess.get("asset_ids")
        if ar is not None:
            aids_np = _validate_1d_signed_int_seq_np(
                ar, n_r, field_name="asset_ids", ctx_label=_ctx_lbl
            )
            if bool(np.any((aids_np < -1) | (aids_np > _max_valid_aid))):
                raise ValueError(
                    f"Malformed asset_ids at {_ctx_lbl}: values must lie in [-1, {_max_valid_aid}]"
                )
            aids = [int(v) for v in aids_np.tolist()]
        else:
            aids = list(range(n_r))
        pids_opt = _validate_session_fm8_np(_sess, n_r, default_pid=None, ctx_label=_ctx_lbl)
        if pids_opt is not None:
            aids = [(-1 if int(pids_opt[r_i]) == -1 else a_v) for r_i, a_v in enumerate(aids)]
        row_aids_list.append(aids)
        for a in aids:
            if 0 <= a <= _max_valid_aid:
                aid_set.add(a)

    if len(all_meta) < 2:
        cal_out = list(cal_s) if cal_distinct and cal_s is not None else list(val_s)
        return list(train_s), list(val_s), cal_out, list(eval_s), {}
    f_dim = int(all_meta[0][2]["prices"].shape[1])
    if not all(int(s["prices"].shape[1]) == f_dim for _, _, s in all_meta):
        cal_out = list(cal_s) if cal_distinct and cal_s is not None else list(val_s)
        return list(train_s), list(val_s), cal_out, list(eval_s), {}
    if not aid_set:
        cal_out = list(cal_s) if cal_distinct and cal_s is not None else list(val_s)
        return list(train_s), list(val_s), cal_out, list(eval_s), {}
    union_a = sorted(aid_set)
    a2c = {a: i for i, a in enumerate(union_a)}
    t_all = len(all_meta)
    u_cnt = len(union_a)
    p_panel = torch.zeros((t_all, u_cnt, f_dim), device=device, dtype=torch.float32)
    v_mask = torch.zeros((t_all, u_cnt), device=device, dtype=torch.bool)
    for ti, ((_, _, s), aids) in enumerate(zip(all_meta, row_aids_list, strict=True)):
        px = torch.nan_to_num(
            s["prices"].detach().to(device=device),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        for r, a in enumerate(aids):
            c = a2c.get(a)
            if c is not None:
                p_panel[ti, c] = px[r]
                v_mask[ti, c] = True
    rev_out = fe2_fn(
        p_panel,
        window=max(2, min(20, t_all)),
        valid_mask=v_mask,
        time_dim=0,
        enabled=True,
    )
    fe2_rms = float(rev_out.detach().to(torch.float64).pow(2).mean().sqrt().item())
    cloned_by_split: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "val": [],
        "cal": [],
        "eval": [],
    }
    for ti, ((sname, _, s), aids) in enumerate(zip(all_meta, row_aids_list, strict=True)):
        p_clone = s["prices"].clone()
        for r, a in enumerate(aids):
            c = a2c.get(a)
            if c is not None:
                rev_row = rev_out[ti, c].to(device=p_clone.device)
                p_clone[r] = 0.90 * p_clone[r] + 0.10 * rev_row
        s_copy = dict(s)
        s_copy["prices"] = p_clone
        cloned_by_split[sname].append(s_copy)
    out_tr = cloned_by_split["train"]
    out_va = cloned_by_split["val"]
    out_ca = cloned_by_split["cal"] if cal_distinct else out_va
    out_ev = cloned_by_split["eval"]
    return (
        out_tr,
        out_va,
        out_ca,
        out_ev,
        dict(fe2_revin_applied=True, fe2_revin_rms=fe2_rms),
    )


def _stage6_depth_pre_hook(mod: nn.Module, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Deepcopy-safe Stage-6 depth residual pre-hook resolving per-instance adapter."""
    if not inputs or not isinstance(inputs[0], torch.Tensor):
        return inputs
    ref = getattr(mod, "_stage6_depth_ad_ref", None)
    if isinstance(ref, list) and ref:
        return (ref[0](inputs[0]), *inputs[1:])
    return inputs


def _stage6_depth_post_hook(mod: nn.Module, _inputs: tuple[Any, ...], out: Any) -> Any:
    """Deepcopy-safe Stage-6 depth residual post-hook resolving per-instance modules."""
    depth_ad = getattr(mod, "stage6_depth_adapter", None)
    depth_readout = getattr(mod, "stage6_depth_readout", None)
    if (
        depth_ad is not None
        and depth_readout is not None
        and isinstance(out, dict)
        and isinstance(out.get("final_hidden"), torch.Tensor)
    ):
        fh = out["final_hidden"]
        if fh.ndim == 2 and int(fh.shape[-1]) == int(depth_readout.in_features):
            h_deep = depth_ad(fh)
            delta = depth_readout(h_deep)
            out["final_hidden"] = h_deep
            for k in ("alpha", "pred_return"):
                v = out.get(k)
                if isinstance(v, torch.Tensor) and int(v.shape[0]) == int(fh.shape[0]):
                    out[k] = v + (delta.squeeze(-1) if v.ndim == 1 else delta)
    return out


def _famo_update_logits_zero_sync_guarded(
    famo_balancer: Any,
    task_losses: torch.Tensor,
    *,
    valid_step_b: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync rejected-step guard for ``FinanceFAMO`` (`W4-BUG-10a`, `0` host syncs).

    Rolls back ``xi``, ``min_losses``, ``prev_ema_log`` (including Step-0 ``None`` semantics!),
    AND ``famo.opt.state[famo.xi]`` (``step``, ``exp_avg``, ``exp_avg_sq``) whenever
    ``valid_step_b & isfinite(task_losses).all()`` is ``False``. Returns 0-D bool acceptance mask.
    """
    dev_f = famo_balancer.xi.device
    fv_ok = valid_step_b.to(device=dev_f, dtype=torch.bool).reshape(()) & torch.isfinite(
        task_losses
    ).all().to(device=dev_f)
    safe_l = torch.where(
        torch.isfinite(task_losses),
        task_losses.detach(),
        torch.zeros_like(task_losses.detach()),
    )

    has_ema_attr = getattr(famo_balancer, "_w4_has_ema_init_b", None)
    if famo_balancer.prev_ema_log is None:
        had_ema_b = torch.zeros((), device=dev_f, dtype=torch.bool)
    elif isinstance(has_ema_attr, torch.Tensor):
        had_ema_b = has_ema_attr.to(device=dev_f, dtype=torch.bool).reshape(()).clone()
    else:
        had_ema_b = torch.ones((), device=dev_f, dtype=torch.bool)

    xi_snap = famo_balancer.xi.detach().clone()
    ml_snap = famo_balancer.min_losses.detach().clone()
    pe_snap = (
        famo_balancer.prev_ema_log.detach().clone()
        if isinstance(famo_balancer.prev_ema_log, torch.Tensor)
        else torch.zeros_like(xi_snap)
    )

    # Precompute exact Step-0 initialization & Step-t>=1 Adam update in pure device tensors
    # (0 `step_t.item()` host syncs and 0 CPU `capturable=True` errors across CPU & CUDA!).
    ml_cast = ml_snap.to(device=safe_l.device, dtype=safe_l.dtype)
    need_shift = safe_l <= ml_cast
    new_ml_cast = torch.where(need_shift, safe_l - 1.0, ml_cast)
    new_ml = new_ml_cast.to(device=ml_snap.device, dtype=ml_snap.dtype)
    eps_f = float(getattr(famo_balancer, "eps", 1e-6))
    curr_log = torch.log((safe_l - new_ml_cast + eps_f).clamp_min(eps_f)).to(
        device=xi_snap.device, dtype=xi_snap.dtype
    )

    prev_raw = torch.exp(pe_snap) + ml_snap.to(device=pe_snap.device, dtype=pe_snap.dtype) - eps_f
    reanchored = torch.log(
        (prev_raw - new_ml.to(device=pe_snap.device, dtype=pe_snap.dtype) + eps_f).clamp_min(eps_f)
    )
    pe_re = torch.where(need_shift.to(device=pe_snap.device), reanchored, pe_snap)
    ema_d = float(getattr(famo_balancer, "ema_decay", 0.90))
    new_ema = ema_d * pe_re + (1.0 - ema_d) * curr_log
    delta_log = pe_re - new_ema

    with torch.enable_grad():
        xi_req = xi_snap.detach().requires_grad_(True)
        z_sm = torch.softmax(xi_req, dim=0)
        grad_xi = torch.autograd.grad(z_sm, xi_req, grad_outputs=delta_log)[0]

    had_opt_state = famo_balancer.xi in famo_balancer.opt.state and bool(
        famo_balancer.opt.state[famo_balancer.xi]
    )
    if not had_opt_state:
        famo_balancer.opt.state[famo_balancer.xi] = {
            "step": torch.zeros((), device=dev_f, dtype=torch.float32),
            "exp_avg": torch.zeros_like(xi_snap),
            "exp_avg_sq": torch.zeros_like(xi_snap),
        }
    else:
        _st_init = famo_balancer.opt.state[famo_balancer.xi]
        _step_v = _st_init.get("step")
        if not isinstance(_step_v, torch.Tensor):
            _st_init["step"] = torch.full(
                (), float(_step_v or 0.0), device=dev_f, dtype=torch.float32
            )
        elif _step_v.device != dev_f or not _step_v.is_floating_point():
            _st_init["step"] = _step_v.to(device=dev_f, dtype=torch.float32)

    st_cur = famo_balancer.opt.state[famo_balancer.xi]
    step_old = st_cur["step"].detach().clone()
    ea_old = st_cur["exp_avg"].detach().clone()
    easq_old = st_cur["exp_avg_sq"].detach().clone()

    pg0 = famo_balancer.opt.param_groups[0]
    lr_f = float(pg0["lr"])
    b1_f, b2_f = float(pg0["betas"][0]), float(pg0["betas"][1])
    eps_opt = float(pg0["eps"])
    wd_f = float(pg0.get("weight_decay", 0.0))
    g_wd = grad_xi + wd_f * xi_snap if wd_f != 0.0 else grad_xi
    step_cand = step_old + 1.0
    ea_cand = ea_old * b1_f + (1.0 - b1_f) * g_wd
    easq_cand = easq_old * b2_f + (1.0 - b2_f) * (g_wd * g_wd)
    bc1 = 1.0 - torch.pow(torch.full_like(step_cand, b1_f), step_cand)
    bc2 = 1.0 - torch.pow(torch.full_like(step_cand, b2_f), step_cand)
    denom = (easq_cand.sqrt() / bc2.sqrt()) + eps_opt
    xi_cand = xi_snap - (lr_f / bc1) * (ea_cand / denom)

    do_full = fv_ok & had_ema_b
    do_init = fv_ok & (~had_ema_b)
    next_has_ema_b = had_ema_b | fv_ok
    with torch.no_grad():
        famo_balancer.xi.copy_(torch.where(do_full, xi_cand, xi_snap))
        famo_balancer.min_losses.copy_(torch.where(fv_ok, new_ml, ml_snap))
        pe_merged = torch.where(do_full, new_ema, torch.where(do_init, curr_log, pe_snap))
        famo_balancer.prev_ema_log = pe_merged
        famo_balancer._w4_has_ema_init_b = next_has_ema_b
        st_cur["step"].copy_(torch.where(do_full, step_cand, step_old))
        st_cur["exp_avg"].copy_(torch.where(do_full, ea_cand, ea_old))
        st_cur["exp_avg_sq"].copy_(torch.where(do_full, easq_cand, easq_old))
        # On CPU, direct C-buffer numpy inspection causes 0 __torch_dispatch__ syncs and
        # preserves exact `prev_ema_log is None` when Step 0 is rejected.
        if next_has_ema_b.device.type == "cpu" and not bool(next_has_ema_b.detach().numpy()):
            famo_balancer.prev_ema_log = None
            if not had_opt_state:
                famo_balancer.opt.state.pop(famo_balancer.xi, None)
    return fv_ok


def _resolve_mode_a_day_ts_ns_zero_sync(
    day_raw: Any,
    *,
    n_assets: int,
    device: torch.device,
) -> tuple[int, torch.Tensor, torch.Tensor | None]:
    """Resolve Mode-A `day_int -> ts_ns` with int64 overflow & `< 2024-01-01Z` checks (`0` syncs).

    - For Python ints, NumPy scalars, and CPU integer tensors (inspected via `.detach().numpy()`,
      triggering `0` `__torch_dispatch__` syncs!), raises fail-closed `OverflowError` when
      `abs(day_int) > 106_751_991` and `SealViolationError` when `day_int * 86_400_000_000_000 >=
      1_704_067_200_000_000_000` (`day_int >= 19723`, `2024-01-01T00:00:00Z`).
    - For CUDA tensors, performs pure on-device checking (`0` host syncs), latches fault bits on
      any active `V15ZeroSyncTraceHub`, and returns `bad_ts_b` to poison step outputs fail-closed.
    """
    from mars_titan.v15.contracts.types import SEAL_CUTOFF_TS_NS, SealViolationError
    from mars_titan.v15.tier_b.v15_observability_traces import (
        BIT_MODE_A_SEAL_OR_OVF,
        get_active_v15_trace_hub,
    )

    _default_ts = 1_672_531_200_000_000_000  # 2023-01-01T00:00:00Z (strictly Mode-A)
    _max_day_i64 = 106_751_991
    hub = get_active_v15_trace_hub()

    day_py: int | None = None
    if (
        isinstance(day_raw, torch.Tensor)
        and day_raw.ndim <= 1
        and int(day_raw.numel()) == 1
        and not day_raw.is_floating_point()
        and not day_raw.is_complex()
        and day_raw.dtype != torch.bool
    ):
        if day_raw.device.type == "cpu":
            day_py = int(day_raw.detach().numpy().reshape(-1)[0])
        else:
            d64 = day_raw.detach().to(device=device, dtype=torch.int64).reshape(())
            ovf_b = d64.abs() > _max_day_i64
            d_clamped = d64.clamp(-_max_day_i64, _max_day_i64)
            ts_0d = d_clamped * _NS_PER_DAY_PY
            seal_b = ts_0d >= int(SEAL_CUTOFF_TS_NS)
            if hub is not None and hub.enabled:
                hub.record_fault_bit_nosync(BIT_MODE_A_SEAL_OR_OVF, ovf_b | seal_b)
            ts_safe_0d = torch.where(
                ovf_b | seal_b,
                torch.full_like(ts_0d, _default_ts),
                ts_0d,
            )
            return _default_ts, ts_safe_0d.reshape(1).expand(n_assets), (ovf_b | seal_b)
    elif (
        isinstance(day_raw, np.ndarray)
        and not isinstance(day_raw, np.ma.MaskedArray)
        and day_raw.ndim <= 1
        and int(day_raw.size) == 1
        and day_raw.dtype != np.bool_
        and np.issubdtype(day_raw.dtype, np.integer)
    ):
        day_py = int(day_raw.reshape(-1)[0])
    elif isinstance(day_raw, (int, np.integer)) and not isinstance(day_raw, (bool, np.bool_)):
        day_py = int(day_raw)

    if day_py is None:
        return (
            _default_ts,
            torch.full((n_assets,), _default_ts, device=device, dtype=torch.int64),
            None,
        )

    if abs(day_py) > _max_day_i64:
        if hub is not None and hub.enabled:
            hub.record_fault_bit_nosync(
                BIT_MODE_A_SEAL_OR_OVF,
                torch.ones((), device=device, dtype=torch.bool),
            )
        raise OverflowError(
            f"INT64_TIMESTAMP_OVERFLOW: day_int={day_py} exceeds +-{_max_day_i64} int64 ns bound"
        )
    ts_val = day_py * _NS_PER_DAY_PY
    if ts_val >= int(SEAL_CUTOFF_TS_NS):
        if hub is not None and hub.enabled:
            hub.record_fault_bit_nosync(
                BIT_MODE_A_SEAL_OR_OVF,
                torch.ones((), device=device, dtype=torch.bool),
            )
        raise SealViolationError(
            f"MODE_A_SEAL_VIOLATION: day_int={day_py} (ts_ns={ts_val}) >= 2024-01-01T00:00:00Z"
        )
    return ts_val, torch.full((n_assets,), ts_val, device=device, dtype=torch.int64), None


def _apply_residual_delta_to_prediction_outputs(
    out: dict[str, Any],
    delta_2d: torch.Tensor,
    valid_1d: torch.Tensor,
) -> None:
    """Propagate residual forecast delta across top-level `out` AND `loop_outputs`/`cycle_outputs`.

    Fixes `EXP-BUG-01`: `MMARRSMultiTaskLoss` scores `step_outputs[-1]` (`pred_return`, `alpha`,
    `quantiles`), while `_eval_split_and_collect_arrays` scores top-level `out["alpha"]` and
    `out["quantiles"]`. Updating all aligned prediction surfaces consistently (without double-
    applying when `step_outputs[-1] is out`) gives strictly non-zero supervised gradient to
    residual organs across ALL 5 families (`F1..F5`) and keeps OOS scale calibrated.
    """
    n_assets = int(delta_2d.shape[0])
    n_dh = int(delta_2d.shape[1])

    def _patch_dict(d_tgt: dict[str, Any]) -> None:
        for k_2d in ("alpha", "pred_return", "alpha_u", "alpha_cal_1x", "alpha_cal_2x"):
            t_cur = d_tgt.get(k_2d)
            if isinstance(t_cur, torch.Tensor) and int(t_cur.shape[0]) == n_assets:
                v_m = valid_1d.to(device=t_cur.device)
                d_c = delta_2d.to(device=t_cur.device, dtype=t_cur.dtype)
                if t_cur.ndim == 2:
                    nh = min(int(t_cur.shape[1]), n_dh)
                    if nh == int(t_cur.shape[1]):
                        d_add = d_c[:, :nh]
                    else:
                        d_add = torch.cat(
                            [
                                d_c[:, :nh],
                                torch.zeros(
                                    (n_assets, int(t_cur.shape[1]) - nh),
                                    device=t_cur.device,
                                    dtype=t_cur.dtype,
                                ),
                            ],
                            dim=1,
                        )
                    d_tgt[k_2d] = torch.where(
                        v_m.unsqueeze(-1), t_cur + d_add, torch.zeros_like(t_cur)
                    )
                elif t_cur.ndim == 1 and n_dh >= 1:
                    d_tgt[k_2d] = torch.where(v_m, t_cur + d_c[:, 0], torch.zeros_like(t_cur))

        am_cur = d_tgt.get("alpha_members")
        if (
            isinstance(am_cur, torch.Tensor)
            and am_cur.ndim == 3
            and int(am_cur.shape[0]) == n_assets
        ):
            v_m = valid_1d.to(device=am_cur.device)
            d_c = delta_2d.to(device=am_cur.device, dtype=am_cur.dtype)
            nh = min(int(am_cur.shape[2]), n_dh)
            if nh == int(am_cur.shape[2]):
                d_add3 = d_c[:, :nh].unsqueeze(1)
            else:
                d_pad = torch.cat(
                    [
                        d_c[:, :nh],
                        torch.zeros(
                            (n_assets, int(am_cur.shape[2]) - nh),
                            device=am_cur.device,
                            dtype=am_cur.dtype,
                        ),
                    ],
                    dim=1,
                )
                d_add3 = d_pad.unsqueeze(1)
            d_tgt["alpha_members"] = torch.where(
                v_m.view(n_assets, 1, 1), am_cur + d_add3, torch.zeros_like(am_cur)
            )

        q_cur = d_tgt.get("quantiles")
        if isinstance(q_cur, torch.Tensor) and int(q_cur.shape[0]) == n_assets:
            v_m = valid_1d.to(device=q_cur.device)
            d_c = delta_2d.to(device=q_cur.device, dtype=q_cur.dtype)
            if q_cur.ndim == 3:
                nh = min(int(q_cur.shape[1]), n_dh)
                if nh == int(q_cur.shape[1]):
                    dq = d_c[:, :nh].unsqueeze(-1)
                else:
                    d_pad = torch.cat(
                        [
                            d_c[:, :nh],
                            torch.zeros(
                                (n_assets, int(q_cur.shape[1]) - nh),
                                device=q_cur.device,
                                dtype=q_cur.dtype,
                            ),
                        ],
                        dim=1,
                    )
                    dq = d_pad.unsqueeze(-1)
                d_tgt["quantiles"] = torch.where(
                    v_m.view(n_assets, 1, 1), q_cur + dq, torch.zeros_like(q_cur)
                )
            elif q_cur.ndim == 2 and n_dh >= 1:
                d_tgt["quantiles"] = torch.where(
                    v_m.unsqueeze(-1), q_cur + d_c[:, 0:1], torch.zeros_like(q_cur)
                )

    # Snapshot non-aliased last step dicts BEFORE patching `out` so aliased `[out]` lists are
    # never patched twice.
    seq_copies: dict[str, tuple[list[Any], dict[str, Any] | None]] = {}
    for seq_k in ("loop_outputs", "cycle_outputs"):
        seq_v = out.get(seq_k)
        if isinstance(seq_v, list) and len(seq_v) > 0 and isinstance(seq_v[-1], dict):
            new_seq = list(seq_v)
            last_copy = None if (seq_v[-1] is out) else dict(seq_v[-1])
            seq_copies[seq_k] = (new_seq, last_copy)

    _patch_dict(out)
    fh_now = out.get("final_hidden")
    for seq_k, (new_seq, last_copy) in seq_copies.items():
        if last_copy is not None:
            _patch_dict(last_copy)
            if isinstance(fh_now, torch.Tensor) and "final_hidden" in last_copy:
                last_copy["final_hidden"] = fh_now
            new_seq[-1] = last_copy
        else:
            new_seq[-1] = out
        out[seq_k] = new_seq


def _install_v15_native_organs_hook(
    model: nn.Module,
    *,
    v15_bundle: dict[str, Any],
    market: str,
    telemetry: dict[str, Any],
) -> None:
    """Invoke all 4 V15 native organs (`v15_coupling`, `era_adapter`, `dual_ssa_bridge`, `uhh`).

    Installed ONLY when ``--v15-native-mode`` is True (zero overhead & ``0.000e+00`` drift when
    False). Preserves Single-Zero safety, FM-8 isolation, deepcopy isolation, era honesty, and
    live autograd gradients.
    """
    if getattr(model, "_w2_v15_native_organs_hooked", False):
        return
    orig_fs = getattr(model, "forward_session", None)
    if not callable(orig_fs):
        return
    orig_fs_is_self_bound = getattr(orig_fs, "__self__", None) is model
    orig_fs_fn = orig_fs.__func__ if orig_fs_is_self_bound else orig_fs  # type: ignore[union-attr]
    organs_init = v15_bundle.get("v15_organs")
    if not isinstance(organs_init, dict) or not organs_init:
        return

    from mars_titan.v15.contracts.types import (
        DataMode,
        InstrumentType,
        LabelAbsentReason,
        MarketId,
    )
    from mars_titan.v15.families.dataset_era_adapter import (
        DatasetEra,
        TypedEraBatch,
        infer_era_presence_and_reason,
    )
    from mars_titan.v15.tier_b.intra_family_deep_coupling import V15CouplingContext

    mkt_u = str(market).strip().upper()
    if mkt_u == "CRYPTO":
        default_mid = int(MarketId.CRYPTO_24X7)
        default_itype = int(InstrumentType.CRYPTO_SPOT)
    elif mkt_u == "CN":
        default_mid = int(MarketId.CN_A)
        default_itype = int(InstrumentType.SINGLE_STOCK_CN)
    else:
        default_mid = int(MarketId.US_EQ)
        default_itype = int(InstrumentType.SINGLE_STOCK_US)
    default_pid = default_mid * 16 + default_itype
    invoked_set: set[str] = set()
    _sentinel_hi = _ASSET_ID_SENTINEL

    def _v15_native_forward_session(
        _self: nn.Module,
        batch: dict[str, torch.Tensor],
        state: dict[str, object] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        def _call_orig_fs(
            b_arg: dict[str, torch.Tensor], st_arg: Any, kw_arg: dict[str, Any]
        ) -> dict[str, Any]:
            if orig_fs_is_self_bound:
                return orig_fs_fn(_self, b_arg, state=st_arg, **kw_arg)
            return orig_fs_fn(b_arg, state=st_arg, **kw_arg)

        # Resolve organs dynamically from `_self.v15_native_organs` so `copy.deepcopy(model)`
        # uses the copy's own deepcopied organs (0.000e+00 cross-instance sharing!).
        organs_m = getattr(_self, "v15_native_organs", None)
        if organs_m is None:
            return _call_orig_fs(batch, state, kwargs)

        def _get_organ(name: str) -> nn.Module | None:
            if isinstance(organs_m, nn.ModuleDict):
                return organs_m[name] if name in organs_m else None
            if isinstance(organs_m, dict):
                return organs_m.get(name)
            return None

        px = batch.get("prices")
        n_assets = int(px.shape[0]) if isinstance(px, torch.Tensor) else 0
        dev = px.device if isinstance(px, torch.Tensor) else next(_self.parameters()).device
        resolved_pids = _resolve_session_fm8_tensor(batch, n_assets)
        if n_assets == 0:
            return _call_orig_fs(batch, state, kwargs)

        if resolved_pids is not None:
            fm8_1d = resolved_pids.detach().to(device=dev, dtype=torch.int64)
        else:
            fm8_1d = torch.full((n_assets,), default_pid, device=dev, dtype=torch.int64)
        valid_1d = fm8_1d >= 0
        raw_aids = batch.get("asset_ids")
        aids_masked_any = False
        if (
            isinstance(raw_aids, torch.Tensor)
            and raw_aids.ndim == 1
            and int(raw_aids.shape[0]) == n_assets
            and raw_aids.dtype in _SIGNED_TORCH_INT_DTYPES
        ):
            aids_raw_i64 = raw_aids.detach().to(device=dev, dtype=torch.int64)
            aid_valid = (aids_raw_i64 >= 0) & (aids_raw_i64 < _sentinel_hi)
            valid_1d = valid_1d & aid_valid
            aids_masked_any = True
            aids_1d = torch.where(
                valid_1d,
                aids_raw_i64,
                torch.full((n_assets,), -1, device=dev, dtype=torch.int64),
            )
        else:
            aids_1d = torch.where(
                valid_1d,
                torch.arange(n_assets, device=dev, dtype=torch.int64),
                torch.full((n_assets,), -1, device=dev, dtype=torch.int64),
            )
        fm8_eff = torch.where(
            valid_1d,
            fm8_1d,
            torch.full((n_assets,), -1, device=dev, dtype=torch.int64),
        )
        day_raw = batch.get("day_int")
        ts_val, ts_1d_dev, bad_ts_b = _resolve_mode_a_day_ts_ns_zero_sync(
            day_raw, n_assets=n_assets, device=dev
        )

        b_call = batch
        call_kw = dict(kwargs)
        v15_c = _get_organ("v15_coupling")
        if v15_c is not None and "v15_coupling" not in call_kw:
            call_kw["v15_coupling"] = v15_c
            call_kw["v15_context"] = V15CouplingContext(
                enabled=True,
                fm8_partition_id=fm8_eff,
                as_of_ts_ns=ts_val,
            )
            invoked_set.add("v15_coupling")
            if resolved_pids is not None and aids_masked_any:
                b_call = dict(batch)
                if b_call.get("fm8_partition_ids") is not None:
                    b_call["fm8_partition_ids"] = fm8_eff
                if b_call.get("fm8_partition_id") is not None:
                    b_call["fm8_partition_id"] = fm8_eff

        out = _call_orig_fs(b_call, state, call_kw)
        fh = out.get("final_hidden")
        if not (isinstance(fh, torch.Tensor) and fh.ndim == 2 and int(fh.shape[0]) == n_assets):
            return out

        era_mod = _get_organ("era_adapter")
        dsa_mod = _get_organ("dual_ssa_bridge")
        uhh_mod = _get_organ("unified_horizon_head")
        era_eff = getattr(era_mod, "dataset_era", DatasetEra.DATASET_1926)
        m_streams = int(getattr(getattr(era_mod, "config", None), "num_modality_streams", 8))

        m_id_1d = torch.where(valid_1d, fm8_eff // 16, torch.zeros_like(fm8_eff))
        i_tp_1d = torch.where(valid_1d, fm8_eff % 16, torch.zeros_like(fm8_eff))
        dec_4d = ts_1d_dev.view(1, 1, n_assets)
        m_id_4d = m_id_1d.view(1, 1, n_assets)
        i_tp_4d = i_tp_1d.view(1, 1, n_assets)
        valid_4d = valid_1d.view(1, 1, n_assets)

        # Derive structurally honest era/market/instrument presence flags BEFORE intersecting
        # with batch modality_mask so CN/CRYPTO/US_1926 never violate era honesty!
        exp_pres, exp_reas = infer_era_presence_and_reason(
            dataset_era=era_eff,
            decision_ts_ns=dec_4d,
            market_id=m_id_4d,
            instrument_type=i_tp_4d,
            valid_mask=valid_4d,
        )
        pres = exp_pres[..., :m_streams].clone()
        abs_r = exp_reas[..., :m_streams].clone()
        mm_raw = batch.get("modality_mask")
        if (
            isinstance(mm_raw, torch.Tensor)
            and mm_raw.ndim == 2
            and int(mm_raw.shape[0]) == n_assets
        ):
            # Map legacy 5 modalities (prices, fundamentals, macro, news, charts) onto canonical
            # 8 streams (0:prices_daily, 4:fundamentals_pit, 3:macro_pit, 5:news_events, 2:intraday)
            # W4-BUG-09a: preserve tri-state EraTag.STALE_PIT == 0 as active PIT data (`pres = 0`)
            # instead of wiping `<= 0` into `ERA_ABSENT = -1`!
            _legacy_to_canon = ((0, 0), (1, 4), (2, 3), (3, 5), (4, 2))
            n_mm_cols = int(mm_raw.shape[1])
            raw_mm_mode = batch.get("modality_mask_mode", "auto")
            mm_mode_s = str(raw_mm_mode) if isinstance(raw_mm_mode, str) else "auto"
            mm_float_era_mode = mm_mode_s in ("era_tag", "era_tristate")
            mm_dev = mm_raw.to(device=dev)
            mm_is_signed_int = mm_dev.dtype in _SIGNED_TORCH_INT_DTYPES
            mm_is_bool = mm_dev.dtype == torch.bool
            for b_col, c_idx in _legacy_to_canon:
                if b_col < n_mm_cols and c_idx < m_streams:
                    col_v = mm_dev[:, b_col]
                    if mm_is_bool:
                        b_abs = (~col_v).view(1, 1, n_assets)
                        b_stale = torch.zeros((1, 1, n_assets), device=dev, dtype=torch.bool)
                    elif mm_is_signed_int:
                        if mm_mode_s == "binary":
                            b_abs = (col_v <= 0).view(1, 1, n_assets)
                            b_stale = torch.zeros((1, 1, n_assets), device=dev, dtype=torch.bool)
                        else:
                            b_abs = (col_v < 0).view(1, 1, n_assets)
                            b_stale = (col_v == 0).view(1, 1, n_assets) & (pres[..., c_idx] >= 0)
                    elif mm_dev.is_floating_point():
                        nf_c = ~torch.isfinite(col_v)
                        if mm_float_era_mode:
                            b_abs = (nf_c | (col_v < -0.5)).view(1, 1, n_assets)
                            b_stale = ((~nf_c) & (col_v >= -0.5) & (col_v <= 0.5)).view(
                                1, 1, n_assets
                            ) & (pres[..., c_idx] >= 0)
                        else:
                            b_abs = (nf_c | (col_v <= 0.5)).view(1, 1, n_assets)
                            b_stale = torch.zeros((1, 1, n_assets), device=dev, dtype=torch.bool)
                    else:
                        b_abs = (col_v <= 0).view(1, 1, n_assets)
                        b_stale = torch.zeros((1, 1, n_assets), device=dev, dtype=torch.bool)
                    b_abs = b_abs | (~valid_4d)
                    b_stale = b_stale & valid_4d
                    pres[..., c_idx] = torch.where(
                        b_abs,
                        torch.full_like(pres[..., c_idx], -1),
                        torch.where(
                            b_stale,
                            torch.zeros_like(pres[..., c_idx]),
                            pres[..., c_idx],
                        ),
                    )
                    abs_r[..., c_idx] = torch.where(
                        b_abs,
                        torch.full_like(abs_r[..., c_idx], int(LabelAbsentReason.ERA_ABSENT)),
                        torch.where(
                            b_stale,
                            torch.full_like(abs_r[..., c_idx], int(LabelAbsentReason.OK)),
                            abs_r[..., c_idx],
                        ),
                    )

        px_clean = torch.nan_to_num(
            px.detach().to(device=dev, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        px_clean = torch.where(valid_1d.unsqueeze(-1), px_clean, torch.zeros_like(px_clean))
        typed_b = TypedEraBatch(
            features=px_clean.view(1, 1, n_assets, -1),
            presence_flags=pres,
            absent_reason=abs_r,
            asset_uid=aids_1d.view(1, 1, n_assets),
            market_id=m_id_4d,
            instrument_type=i_tp_4d,
            decision_ts_ns=dec_4d,
            label_avail_ts_ns=None,
            public_avail_ts_ns=dec_4d,
            fm8_partition_id=fm8_eff.view(1, 1, n_assets),
            valid_mask=valid_4d,
            dataset_era=era_eff,
            data_mode=DataMode.MODE_A_PRE2024,
            original_ndim=2,
        )
        # Zero-sync all-PAD handling (`0` `__torch_dispatch__` host syncs!):
        # - On CPU, `.detach().numpy().any()` reads C memory directly (`0` dispatch syncs) and skips
        #   organ execution/buffer snapshots completely unless the batch is genuinely all-PAD.
        # - On CUDA, `any_valid_b = valid_1d.any()` restores only `_is_step_mutable_buffer` buffers
        #   via `torch.where`, never bumping autograd versions on constant buffers (`19Q` grids).
        is_all_pad_cpu = (valid_1d.device.type == "cpu") and (
            not bool(valid_1d.detach().numpy().any())
        )
        any_valid_b = valid_1d.any()
        organ_buf_snap: list[tuple[torch.Tensor, torch.Tensor]] = []
        if isinstance(organs_m, nn.Module):
            if is_all_pad_cpu:
                organ_buf_snap = [
                    (bv_o, bv_o.detach().clone())
                    for _, bv_o in organs_m.named_buffers()
                    if isinstance(bv_o, torch.Tensor)
                ]
            elif valid_1d.device.type != "cpu":
                organ_buf_snap = [
                    (bv_o, bv_o.detach().clone())
                    for bn_o, bv_o in organs_m.named_buffers()
                    if isinstance(bv_o, torch.Tensor) and _is_step_mutable_buffer(bn_o)
                ]
        pad_ctx: Any = torch.no_grad() if is_all_pad_cpu else contextlib.nullcontext()
        try:
            with pad_ctx:
                h_4d = torch.where(valid_1d.unsqueeze(-1), fh, torch.zeros_like(fh.detach())).view(
                    1, 1, n_assets, -1
                )
                if era_mod is not None:
                    h_4d = era_mod(h_4d, typed_b)
                    invoked_set.add("era_adapter")
                if dsa_mod is not None:
                    h_4d = dsa_mod(h_4d, typed_b)
                    invoked_set.add("dual_ssa_bridge")
                if is_all_pad_cpu:
                    h_v15 = torch.zeros_like(fh.detach())
                else:
                    h_v15 = torch.where(
                        valid_1d.unsqueeze(-1),
                        h_4d.view(n_assets, -1),
                        torch.zeros_like(fh.detach()),
                    )
                if bad_ts_b is not None:
                    h_v15 = torch.where(
                        bad_ts_b.to(device=h_v15.device),
                        torch.full_like(h_v15, float("nan")),
                        h_v15,
                    )
                out["final_hidden"] = h_v15
                if uhh_mod is not None:
                    uhh_out = uhh_mod(h_v15, fm8_partition_id=fm8_eff)
                    invoked_set.add("unified_horizon_head")
                    if dataclasses.is_dataclass(uhh_out) and not isinstance(uhh_out, type):
                        _uhh_upd: dict[str, Any] = {}
                        for _uf in dataclasses.fields(uhh_out):
                            _uv = getattr(uhh_out, _uf.name)
                            if (
                                isinstance(_uv, torch.Tensor)
                                and _uv.ndim >= 1
                                and int(_uv.shape[0]) == n_assets
                            ):
                                if is_all_pad_cpu:
                                    _uhh_upd[_uf.name] = torch.zeros_like(_uv.detach())
                                else:
                                    _vm = valid_1d.to(device=_uv.device).view(
                                        n_assets, *([1] * (_uv.ndim - 1))
                                    )
                                    _uhh_upd[_uf.name] = torch.where(
                                        _vm, _uv, torch.zeros_like(_uv)
                                    )
                        if _uhh_upd:
                            uhh_out = dataclasses.replace(uhh_out, **_uhh_upd)
                    out["v15_unified_horizon_out"] = uhh_out
                    alpha_cur = out.get("alpha")
                    if (
                        isinstance(alpha_cur, torch.Tensor)
                        and alpha_cur.ndim == 2
                        and int(alpha_cur.shape[0]) == n_assets
                    ):
                        if is_all_pad_cpu:
                            _apply_residual_delta_to_prediction_outputs(
                                out, torch.zeros_like(alpha_cur.detach()), valid_1d
                            )
                        else:
                            esr = uhh_out.expected_simple_return
                            n_uhh_h = int(esr.shape[1])
                            n_alpha_h = int(alpha_cur.shape[1])
                            # Align 10/12-slot UnifiedHorizonHead daily forecasts onto 6 daily
                            # horizons (1d, 5d, 10d, 21d, 42d, 63d) instead of intraday 5m..1d_oc!
                            if n_uhh_h == 10 and n_alpha_h == 6:
                                u_aligned = torch.stack(
                                    [
                                        esr[:, 4],
                                        esr[:, 6],
                                        0.5 * (esr[:, 6] + esr[:, 7]),
                                        esr[:, 7],
                                        0.5 * (esr[:, 7] + esr[:, 8]),
                                        esr[:, 8],
                                    ],
                                    dim=1,
                                )
                            elif n_uhh_h == 12 and n_alpha_h == 6:
                                u_aligned = torch.stack(
                                    [
                                        esr[:, 6],
                                        esr[:, 8],
                                        0.5 * (esr[:, 8] + esr[:, 9]),
                                        esr[:, 9],
                                        0.5 * (esr[:, 9] + esr[:, 10]),
                                        esr[:, 10],
                                    ],
                                    dim=1,
                                )
                            else:
                                u_aligned = esr[:, : min(n_alpha_h, n_uhh_h)]
                            n_h_a = int(u_aligned.shape[1])
                            u_sig_raw = u_aligned.to(device=alpha_cur.device, dtype=torch.float64)
                            v_dev = valid_1d.to(device=alpha_cur.device)
                            p_safe = torch.where(
                                v_dev,
                                fm8_eff.to(device=alpha_cur.device, dtype=torch.int64),
                                torch.zeros(
                                    (n_assets,), device=alpha_cur.device, dtype=torch.int64
                                ),
                            )
                            v_f64 = v_dev.to(dtype=torch.float64).unsqueeze(-1)
                            sum_b = torch.zeros(
                                (128, n_h_a), device=alpha_cur.device, dtype=torch.float64
                            )
                            cnt_b = torch.zeros(
                                (128, 1), device=alpha_cur.device, dtype=torch.float64
                            )
                            sum_b.scatter_add_(
                                0, p_safe.unsqueeze(-1).expand(-1, n_h_a), u_sig_raw * v_f64
                            )
                            cnt_b.scatter_add_(0, p_safe.unsqueeze(-1), v_f64)
                            mean_b = sum_b / cnt_b.clamp_min(1.0)
                            u_sig_c = (
                                0.02
                                * torch.where(
                                    v_dev.unsqueeze(-1),
                                    u_sig_raw - mean_b.index_select(0, p_safe),
                                    torch.zeros_like(u_sig_raw),
                                )
                            ).to(dtype=alpha_cur.dtype)
                            if bad_ts_b is not None:
                                u_sig_c = torch.where(
                                    bad_ts_b.to(device=u_sig_c.device),
                                    torch.full_like(u_sig_c, float("nan")),
                                    u_sig_c,
                                )
                            _apply_residual_delta_to_prediction_outputs(out, u_sig_c, valid_1d)
        finally:
            if organ_buf_snap:
                with torch.no_grad():
                    if is_all_pad_cpu:
                        for bv_o, orig_o in organ_buf_snap:
                            bv_o.copy_(orig_o)
                    else:
                        for bv_o, orig_o in organ_buf_snap:
                            _av_b = any_valid_b.to(device=bv_o.device)
                            bv_o.copy_(torch.where(_av_b, bv_o, orig_o))
        telemetry["v15_organs_invoked_steps"] = (
            int(telemetry.get("v15_organs_invoked_steps", 0)) + 1
        )
        telemetry["v15_organs_invoked"] = sorted(invoked_set)
        return out

    model.forward_session = types.MethodType(_v15_native_forward_session, model)  # type: ignore[method-assign]
    model._w2_v15_native_organs_hooked = True  # type: ignore[attr-defined]


def _install_v15_wave3_arch_hook(
    model: nn.Module,
    *,
    family_id: str,
    hidden_dim: int,
    market: str,
    device: torch.device,
    seed: int,
    telemetry: dict[str, Any],
) -> None:
    """Lazily attach ``V15Wave3ArchitectureSuite`` Single-Zero residual organ across ``F1..F5``.

    Installed ONLY when ``--v15-wave3-arch`` is ``True`` (zero import/RNG/runtime effect when
    ``False``). Preserves Step-0 ``0.000e+00`` identity on ``final_hidden`` and ``alpha``, live
    Step-0 gradient flow into ``w_out`` (``FM-5`` deadlock-free), ``FM-8`` & ``PAD=-1`` isolation,
    and ``copy.deepcopy(model)`` independence.
    """
    if getattr(model, "_w3_v15_wave3_arch_hooked", False):
        return
    orig_fs = getattr(model, "forward_session", None)
    if not callable(orig_fs):
        return
    orig_fs_is_self_bound = getattr(orig_fs, "__self__", None) is model
    orig_fs_fn = orig_fs.__func__ if orig_fs_is_self_bound else orig_fs  # type: ignore[union-attr]

    from mars_titan.v15.contracts.types import InstrumentType, MarketId
    from mars_titan.v15.tier_b.wave3_mathematical_innovations import V15Wave3ArchitectureSuite

    fork_devs = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devs):
        torch.manual_seed(int(seed) + 3000)
        w3_suite = V15Wave3ArchitectureSuite(str(family_id), d_model=int(hidden_dim)).to(
            device=device
        )
        w3_alpha_proj = nn.Linear(int(hidden_dim), 6, bias=False, dtype=torch.float32)
        # EXP-BUG-01: calibrate readout scale to daily return units (0.02 vs 1.0) while keeping
        # Single-Zero W_out=0 active (Step-0 0.000e+00 output identity + Step-0 w_out grad > 0).
        nn.init.orthogonal_(w3_alpha_proj.weight, gain=0.02)
        w3_alpha_proj = w3_alpha_proj.to(device=device)

    model.v15_wave3_suite = w3_suite  # type: ignore[assignment]
    model.v15_wave3_alpha_proj = w3_alpha_proj  # type: ignore[assignment]
    telemetry["wave3_arch_applied"] = True

    mkt_u = str(market).strip().upper()
    if mkt_u == "CRYPTO":
        default_mid = int(MarketId.CRYPTO_24X7)
        default_itype = int(InstrumentType.CRYPTO_SPOT)
    elif mkt_u == "CN":
        default_mid = int(MarketId.CN_A)
        default_itype = int(InstrumentType.SINGLE_STOCK_CN)
    else:
        default_mid = int(MarketId.US_EQ)
        default_itype = int(InstrumentType.SINGLE_STOCK_US)
    default_pid = default_mid * 16 + default_itype

    def _v15_wave3_forward_session(
        _self: nn.Module,
        batch: dict[str, torch.Tensor],
        state: dict[str, object] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        def _call_orig_fs(
            b_arg: dict[str, torch.Tensor], st_arg: Any, kw_arg: dict[str, Any]
        ) -> dict[str, Any]:
            if orig_fs_is_self_bound:
                return orig_fs_fn(_self, b_arg, state=st_arg, **kw_arg)
            return orig_fs_fn(b_arg, state=st_arg, **kw_arg)

        suite_m = getattr(_self, "v15_wave3_suite", None)
        proj_m = getattr(_self, "v15_wave3_alpha_proj", None)
        out = _call_orig_fs(batch, state, kwargs)
        if suite_m is None or not isinstance(out, dict):
            return out
        fh = out.get("final_hidden")
        if not (isinstance(fh, torch.Tensor) and fh.ndim == 2 and int(fh.shape[0]) > 0):
            return out

        n_assets = int(fh.shape[0])
        dev_h = fh.device
        resolved_pids = _resolve_session_fm8_tensor(batch, n_assets)
        if resolved_pids is not None:
            fm8_1d = resolved_pids.detach().to(device=dev_h, dtype=torch.int64)
        else:
            fm8_1d = torch.full((n_assets,), default_pid, device=dev_h, dtype=torch.int64)
        valid_1d = fm8_1d >= 0
        fm8_eff = torch.where(
            valid_1d,
            fm8_1d,
            torch.full((n_assets,), -1, device=dev_h, dtype=torch.int64),
        )
        day_raw = batch.get("day_int")
        _, ts_1d, bad_ts_b = _resolve_mode_a_day_ts_ns_zero_sync(
            day_raw, n_assets=n_assets, device=dev_h
        )

        # Pure zero-sync path (0 `.item()` calls): V15Wave3ArchitectureSuite already handles
        # partial and all-PAD=-1 batches with 0 host syncs and exact 0.000e+00 output.
        h_w3 = suite_m(fh, fm8_partition_ids=fm8_eff, timestamps_ns=ts_1d)
        vm_2d = valid_1d.unsqueeze(-1)
        h_w3_clean = torch.where(vm_2d, h_w3, torch.zeros_like(h_w3))
        if bad_ts_b is not None:
            h_w3_clean = torch.where(
                bad_ts_b.to(device=h_w3_clean.device),
                torch.full_like(h_w3_clean, float("nan")),
                h_w3_clean,
            )
        delta_h = torch.where(vm_2d, h_w3_clean - fh, torch.zeros_like(fh))
        out["final_hidden"] = h_w3_clean

        alpha_cur = out.get("alpha")
        if (
            proj_m is not None
            and isinstance(alpha_cur, torch.Tensor)
            and alpha_cur.ndim == 2
            and int(alpha_cur.shape[0]) == n_assets
        ):
            raw_da = proj_m(delta_h.to(dtype=torch.float32))
            n_h_a = min(int(alpha_cur.shape[1]), int(raw_da.shape[1]))
            da_64 = raw_da[:, :n_h_a].to(device=alpha_cur.device, dtype=torch.float64)
            v_dev = valid_1d.to(device=alpha_cur.device)
            p_safe = torch.where(
                v_dev,
                fm8_eff.to(device=alpha_cur.device, dtype=torch.int64),
                torch.zeros((n_assets,), device=alpha_cur.device, dtype=torch.int64),
            )
            v_f64 = v_dev.to(dtype=torch.float64).unsqueeze(-1)
            sum_b = torch.zeros((128, n_h_a), device=alpha_cur.device, dtype=torch.float64)
            cnt_b = torch.zeros((128, 1), device=alpha_cur.device, dtype=torch.float64)
            sum_b.scatter_add_(0, p_safe.unsqueeze(-1).expand(-1, n_h_a), da_64 * v_f64)
            cnt_b.scatter_add_(0, p_safe.unsqueeze(-1), v_f64)
            mean_b = sum_b / cnt_b.clamp_min(1.0)
            da_centered = torch.where(
                v_dev.unsqueeze(-1),
                da_64 - mean_b.index_select(0, p_safe),
                torch.zeros_like(da_64),
            ).to(dtype=alpha_cur.dtype)
            if bad_ts_b is not None:
                da_centered = torch.where(
                    bad_ts_b.to(device=da_centered.device),
                    torch.full_like(da_centered, float("nan")),
                    da_centered,
                )
            _apply_residual_delta_to_prediction_outputs(out, da_centered, valid_1d)

        telemetry["wave3_arch_invoked_steps"] = (
            int(telemetry.get("wave3_arch_invoked_steps", 0)) + 1
        )
        return out

    model.forward_session = types.MethodType(_v15_wave3_forward_session, model)  # type: ignore[method-assign]
    model._w3_v15_wave3_arch_hooked = True  # type: ignore[attr-defined]


_FM8_NON_ASSET_1D_KEYS: frozenset[str] = frozenset(
    {
        "regime_vec",
        "horizons",
        "horizon_mask",
        "horizon_weights",
        "physics_rank_cols",
        "price_rank_cols",
        "macro",
        "quantiles",
        "q_levels",
    }
)
_FM8_NON_ASSET_OUT_KEYS: frozenset[str] = frozenset(
    {
        "expert_loads",
        "moe_expert_loads",
        "last_moe_loads",
        "last_tool_loads",
        "energy_trajectory",
        "structural_energy_trajectory",
        "horizon_scales",
        "quantile_levels",
    }
)


def _slice_fm8_context(ctx_obj: Any, idx_dev: torch.Tensor, n_assets: int) -> Any:
    """Slice length-`N` per-asset tensor fields inside a `V15CouplingContext`-like object."""
    if ctx_obj is None:
        return None
    if dataclasses.is_dataclass(ctx_obj) and not isinstance(ctx_obj, type):
        updates: dict[str, Any] = {}
        for f in dataclasses.fields(ctx_obj):
            val = getattr(ctx_obj, f.name)
            if (
                isinstance(val, torch.Tensor)
                and val.ndim >= 1
                and int(val.shape[0]) == n_assets
                and f.name not in ("macro_state",)
            ):
                updates[f.name] = val.index_select(0, idx_dev.to(device=val.device))
        return dataclasses.replace(ctx_obj, **updates) if updates else ctx_obj
    return ctx_obj


def _merge_fm8_output_tree(
    part_outputs: list[tuple[torch.Tensor, int, Any]],
    n_assets: int,
    total_valid: int,
    *,
    key_name: str = "",
) -> Any:
    """Differentiably merge per-partition outputs back to `[N, ...]` (`0.0` at pad rows)."""
    first = part_outputs[0][2]
    if isinstance(first, torch.Tensor):
        if key_name in _FM8_NON_ASSET_OUT_KEYS:
            if first.is_floating_point():
                acc = torch.zeros_like(first)
                denom = float(max(total_valid, 1))
                for _, np_i, v_i in part_outputs:
                    if isinstance(v_i, torch.Tensor) and v_i.shape == first.shape:
                        acc = acc + v_i * (float(np_i) / denom)
                return acc
            return first
        if first.ndim >= 1 and all(
            isinstance(v_i, torch.Tensor)
            and v_i.ndim == first.ndim
            and int(v_i.shape[0]) == np_i
            and tuple(v_i.shape[1:]) == tuple(first.shape[1:])
            for _, np_i, v_i in part_outputs
        ):
            out_t = torch.zeros(
                (n_assets, *first.shape[1:]), device=first.device, dtype=first.dtype
            )
            for idx_i, _, v_i in part_outputs:
                out_t = out_t.index_copy(0, idx_i.to(device=first.device), v_i)
            return out_t
        if first.ndim == 0 and first.is_floating_point():
            acc = torch.zeros_like(first)
            denom = float(max(total_valid, 1))
            for _, np_i, v_i in part_outputs:
                if isinstance(v_i, torch.Tensor):
                    acc = acc + v_i.to(device=first.device, dtype=first.dtype) * (
                        float(np_i) / denom
                    )
            return acc
        return first
    if isinstance(first, dict):
        merged_d: dict[Any, Any] = {}
        for k in first:
            if k == "state":
                continue
            if all(isinstance(v_i, dict) and k in v_i for _, _, v_i in part_outputs):
                merged_d[k] = _merge_fm8_output_tree(
                    [(idx_i, np_i, v_i[k]) for idx_i, np_i, v_i in part_outputs],
                    n_assets,
                    total_valid,
                    key_name=str(k),
                )
            else:
                merged_d[k] = first[k]
        return merged_d
    if isinstance(first, list):
        if len(first) > 0 and all(
            isinstance(v_i, list) and len(v_i) == len(first) for _, _, v_i in part_outputs
        ):
            return [
                _merge_fm8_output_tree(
                    [(idx_i, np_i, v_i[j]) for idx_i, np_i, v_i in part_outputs],
                    n_assets,
                    total_valid,
                    key_name=key_name,
                )
                for j in range(len(first))
            ]
        return first
    if isinstance(first, tuple):
        if len(first) > 0 and all(
            isinstance(v_i, tuple) and len(v_i) == len(first) for _, _, v_i in part_outputs
        ):
            return tuple(
                _merge_fm8_output_tree(
                    [(idx_i, np_i, v_i[j]) for idx_i, np_i, v_i in part_outputs],
                    n_assets,
                    total_valid,
                    key_name=key_name,
                )
                for j in range(len(first))
            )
        return first
    if dataclasses.is_dataclass(first) and not isinstance(first, type):
        if all(type(v_i) is type(first) for _, _, v_i in part_outputs):
            dc_updates: dict[str, Any] = {}
            for dc_f in dataclasses.fields(first):
                f_val0 = getattr(first, dc_f.name)
                if isinstance(f_val0, (torch.Tensor, dict, list, tuple)) or (
                    dataclasses.is_dataclass(f_val0) and not isinstance(f_val0, type)
                ):
                    dc_updates[dc_f.name] = _merge_fm8_output_tree(
                        [
                            (idx_i, np_i, getattr(v_i, dc_f.name))
                            for idx_i, np_i, v_i in part_outputs
                        ],
                        n_assets,
                        total_valid,
                        key_name=dc_f.name,
                    )
            return dataclasses.replace(first, **dc_updates) if dc_updates else first
        return first
    return first


def _zero_fm8_output_tree(val: Any, n_assets: int, *, key_name: str = "") -> Any:
    """Return detached exact zeros for all per-asset `[N, ...]` / scalar float outputs."""
    if isinstance(val, torch.Tensor):
        if val.is_floating_point():
            return torch.zeros_like(val.detach())
        return torch.zeros_like(val)
    if isinstance(val, dict):
        return {
            k: (v if k == "state" else _zero_fm8_output_tree(v, n_assets, key_name=str(k)))
            for k, v in val.items()
        }
    if isinstance(val, list):
        return [_zero_fm8_output_tree(x, n_assets, key_name=key_name) for x in val]
    if isinstance(val, tuple):
        return tuple(_zero_fm8_output_tree(x, n_assets, key_name=key_name) for x in val)
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        upd = {
            f.name: _zero_fm8_output_tree(getattr(val, f.name), n_assets, key_name=f.name)
            for f in dataclasses.fields(val)
            if isinstance(getattr(val, f.name), torch.Tensor)
        }
        return dataclasses.replace(val, **upd) if upd else val
    return val


def _slice_fm8_batch(
    batch: Mapping[str, Any], idx_dev: torch.Tensor, n_assets: int
) -> dict[str, Any]:
    """Slice asset-axis tensors in a session dict while keeping 1D non-asset keys intact."""
    sub_b: dict[str, Any] = {}
    for bk, bv in batch.items():
        if isinstance(bv, torch.Tensor) and bv.ndim >= 1 and int(bv.shape[0]) == n_assets:
            if bv.ndim == 1 and bk in _FM8_NON_ASSET_1D_KEYS:
                sub_b[bk] = bv
            else:
                sub_b[bk] = bv.index_select(0, idx_dev.to(device=bv.device))
        else:
            sub_b[bk] = bv
    return sub_b


def _detach_fm8_tree(val: Any) -> Any:
    """Recursively detach tensors inside nested state dicts/lists/tuples."""
    if isinstance(val, torch.Tensor):
        return val.detach()
    if isinstance(val, dict):
        return {k: _detach_fm8_tree(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_detach_fm8_tree(v) for v in val]
    if isinstance(val, tuple):
        return tuple(_detach_fm8_tree(v) for v in val)
    return val


def _install_fm8_session_isolation(m_cur: nn.Module) -> nn.Module:
    """Enforce exact `0.000e+00` FM-8 & `PAD=-1` isolation on forward/step_matured/detach_state.

    Zero-overhead instant bypass when `fm8_partition_ids` is absent, single-partition valid
    (with no prior multi-partition FM-8 state), empty (`N == 0`), or under active CUDA graph
    capture. Preserves `type(m_cur)` and all `state_dict()` keys verbatim.
    """
    if getattr(m_cur, "_w2_fm8_isolated_wrapped", False):
        return m_cur
    orig_fs = getattr(m_cur, "forward_session", None)
    if not callable(orig_fs):
        return m_cur
    orig_sm = getattr(m_cur, "step_matured", None)
    orig_ds = getattr(m_cur, "detach_state", None)
    # Unbind self-bound methods so `copy.deepcopy(model)` ALWAYS dispatches to `_self` (NOT
    # the original model instance!).
    orig_fs_self_bound = getattr(orig_fs, "__self__", None) is m_cur
    orig_fs_fn = orig_fs.__func__ if orig_fs_self_bound else orig_fs  # type: ignore[union-attr]
    orig_sm_self_bound = callable(orig_sm) and getattr(orig_sm, "__self__", None) is m_cur
    orig_sm_fn = orig_sm.__func__ if orig_sm_self_bound else orig_sm  # type: ignore[union-attr]
    orig_ds_self_bound = callable(orig_ds) and getattr(orig_ds, "__self__", None) is m_cur
    orig_ds_fn = orig_ds.__func__ if orig_ds_self_bound else orig_ds  # type: ignore[union-attr]

    def _call_orig_fs_iso(
        _self_m: nn.Module, b_a: dict[str, Any], st_a: Any, kw_a: dict[str, Any]
    ) -> dict[str, Any]:
        if orig_fs_self_bound:
            return orig_fs_fn(_self_m, b_a, state=st_a, **kw_a)
        return orig_fs_fn(b_a, state=st_a, **kw_a)

    def _call_orig_sm_iso(
        _self_m: nn.Module, st_a: Any, args_a: tuple[Any, ...], kw_a: dict[str, Any]
    ) -> Any:
        if orig_sm_self_bound:
            return orig_sm_fn(_self_m, st_a, *args_a, **kw_a)
        return orig_sm_fn(st_a, *args_a, **kw_a)

    def _fm8_isolated_forward_session(
        _self: nn.Module,
        batch: dict[str, torch.Tensor],
        state: dict[str, object] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        v15_c = kwargs.get("v15_coupling")
        v15_ctx = kwargs.get("v15_context")
        v15_fb = kwargs.get("v15_factor_bridge")
        v15_fac = kwargs.get("v15_factors")
        v15_active = (
            v15_c is not None
            and bool(getattr(v15_c, "enabled", False))
            and (v15_ctx is None or getattr(v15_ctx, "enabled", True) is not False)
        )
        v15_bridge_active = (
            v15_fb is not None and v15_fac is not None and bool(getattr(v15_fb, "enabled", True))
        )
        prices_t = batch.get("prices")
        n_assets = int(prices_t.shape[0]) if isinstance(prices_t, torch.Tensor) else 0
        fm8_ids = _resolve_session_fm8_tensor(
            batch,
            n_assets,
            v15_ctx=v15_ctx,
            check_v15_ctx=(v15_active or v15_bridge_active),
        )
        if (
            fm8_ids is None
            or n_assets == 0
            or (fm8_ids.is_cuda and torch.cuda.is_current_stream_capturing())
        ):
            return _call_orig_fs_iso(_self, batch, state, kwargs)

        p_cpu = fm8_ids.detach().to(device="cpu", dtype=torch.int64)
        valid_cpu = p_cpu >= 0
        all_valid = bool(valid_cpu.all().item())
        valid_parts = torch.unique(p_cpu[valid_cpu], sorted=True).tolist()

        dev = prices_t.device if isinstance(prices_t, torch.Tensor) else fm8_ids.device
        mut_buf_refs, spec_buf_refs = _partition_fm8_buffers(_self)
        base_buf_snap = {bn: bv.detach().clone() for bn, bv in mut_buf_refs}
        base_buf_vers = {bn: int(bv._version) for bn, bv in mut_buf_refs}
        spec_entry_snap = {bn: bv.detach().clone() for bn, bv in spec_buf_refs}
        spec_entry_vers = {bn: int(bv._version) for bn, bv in spec_buf_refs}

        prev_part_states: dict[int, Any] = {}
        prev_part_bufs: dict[int, dict[str, torch.Tensor]] = {}
        init_buf_snap: dict[str, torch.Tensor] = base_buf_snap
        prev_mutated_bufs: set[str] = set()
        if isinstance(state, dict):
            if isinstance(state.get("_fm8_part_states"), dict):
                prev_part_states = dict(state["_fm8_part_states"])  # type: ignore[arg-type]
            if isinstance(state.get("_fm8_part_bufs"), dict):
                prev_part_bufs = {
                    int(k): dict(v)
                    for k, v in state["_fm8_part_bufs"].items()  # type: ignore[union-attr]
                }
            if isinstance(state.get("_fm8_init_bufs"), dict):
                init_buf_snap = dict(state["_fm8_init_bufs"])  # type: ignore[arg-type]
            if isinstance(state.get("_fm8_mutated_bufs"), (set, list, tuple)):
                prev_mutated_bufs = {str(x) for x in state["_fm8_mutated_bufs"]}  # type: ignore[union-attr]
            elif prev_part_bufs:
                prev_mutated_bufs = {bn for d in prev_part_bufs.values() for bn in d}

        if len(valid_parts) == 0:
            zero_batch: dict[str, torch.Tensor] = {}
            for bk, bv in batch.items():
                if bk in ("fm8_partition_ids", "fm8_partition_id"):
                    continue
                if isinstance(bv, torch.Tensor) and bv.is_floating_point():
                    zero_batch[bk] = torch.zeros_like(bv.detach())
                else:
                    zero_batch[bk] = bv
            zero_kw = {
                kk: kv
                for kk, kv in kwargs.items()
                if kk
                not in (
                    "v15_coupling",
                    "v15_context",
                    "v15_factor_bridge",
                    "v15_factors",
                    "v15_factor_mask",
                )
            }
            try:
                with torch.no_grad(), f5_known_active_fm8_codes_context((17,)):
                    dummy_out = _call_orig_fs_iso(_self, zero_batch, None, zero_kw)
            finally:
                with torch.no_grad():
                    for bn, bv in mut_buf_refs:
                        if int(bv._version) != base_buf_vers[bn]:
                            bv.copy_(base_buf_snap[bn])
                    for bn_s, bv_s in spec_buf_refs:
                        if int(bv_s._version) != spec_entry_vers[bn_s]:
                            bv_s.copy_(spec_entry_snap[bn_s])
            z_out = _zero_fm8_output_tree(dummy_out, n_assets)
            z_st: dict[str, object] = {
                "_fm8_part_states": prev_part_states,
                "_fm8_part_bufs": prev_part_bufs,
                "_fm8_init_bufs": init_buf_snap,
                "_fm8_mutated_bufs": set(prev_mutated_bufs),
                "_fm8_last_p_cpu": p_cpu,
                "_fm8_last_n_assets": n_assets,
            }
            z_out["state"] = z_st
            return z_out

        # Snapshot clean pre-t=0 non-spectral buffers & maintain per-partition states/buffers even
        # on single-partition batches while excluding parameter-coupled spectral-norm vectors
        # (`_SpectralLinear` `.u`/`.v`, `_SpectralNorm` `._u`/`._v`) so post-optimizer
        # `update_spectral_buffers()` updates are never rolled back to stale `t=0` vectors!
        part_outputs: list[tuple[torch.Tensor, int, dict[str, Any]]] = []
        next_part_states: dict[int, Any] = dict(prev_part_states)
        next_part_bufs: dict[int, dict[str, torch.Tensor]] = {
            int(k): dict(v) for k, v in prev_part_bufs.items()
        }
        next_mutated_bufs: set[str] = set(prev_mutated_bufs)
        total_valid = 0
        single_unmasked = all_valid and len(valid_parts) == 1
        single_out: dict[str, Any] | None = None
        fwd_completed = False
        try:
            for p_ord, pid in enumerate(valid_parts):
                pid_i = int(pid)
                p_buf_in = prev_part_bufs.get(pid_i, init_buf_snap)
                with torch.no_grad():
                    for bn, bv in mut_buf_refs:
                        # Zero-sync + autograd-version-safe skip: immutable buffers never mutated
                        # since entry (nor in prior partitions) keep exact values & _version!
                        if bn not in next_mutated_bufs and int(bv._version) == base_buf_vers[bn]:
                            continue
                        src_b = p_buf_in.get(bn)
                        if src_b is not None and src_b.shape == bv.shape:
                            if src_b.device != bv.device or src_b.dtype != bv.dtype:
                                bv.copy_(src_b.to(device=bv.device, dtype=bv.dtype))
                            else:
                                bv.copy_(src_b)
                    if p_ord > 0 and spec_buf_refs:
                        for bn_s, bv_s in spec_buf_refs:
                            if int(bv_s._version) != spec_entry_vers[bn_s]:
                                bv_s.copy_(spec_entry_snap[bn_s])
                pre_p_vers = {bn: int(bv._version) for bn, bv in mut_buf_refs}
                st_p_in = prev_part_states.get(pid_i, None)
                is_legal_pid = pid_i in (17, 18, 22, 23, 35, 38, 39, 52, 53)
                prev_matches_pid = st_p_in is None or (
                    isinstance(st_p_in, dict) and st_p_in.get("_fm8_verified_pure_pid") == pid_i
                )
                hint_ctx = (
                    f5_known_active_fm8_codes_context(
                        (pid_i,), pure_single_unmasked=bool(prev_matches_pid)
                    )
                    if is_legal_pid
                    else contextlib.nullcontext()
                )
                if single_unmasked:
                    with hint_ctx:
                        out_p = _call_orig_fs_iso(_self, batch, st_p_in, kwargs)
                    single_out = out_p
                    total_valid = n_assets
                else:
                    idx_cpu = torch.nonzero(p_cpu == pid_i, as_tuple=False).reshape(-1)
                    idx_dev = idx_cpu.to(device=dev, dtype=torch.int64)
                    n_p = int(idx_cpu.numel())
                    total_valid += n_p
                    sub_b = _slice_fm8_batch(batch, idx_dev, n_assets)
                    sub_kw = dict(kwargs)
                    if v15_ctx is not None:
                        sub_kw["v15_context"] = _slice_fm8_context(v15_ctx, idx_dev, n_assets)
                    for fk in ("v15_factors", "v15_factor_mask"):
                        fv = sub_kw.get(fk)
                        if (
                            isinstance(fv, torch.Tensor)
                            and fv.ndim >= 1
                            and int(fv.shape[0]) == n_assets
                        ):
                            sub_kw[fk] = fv.index_select(0, idx_dev.to(device=fv.device))
                    with hint_ctx:
                        out_p = _call_orig_fs_iso(_self, sub_b, st_p_in, sub_kw)
                    part_outputs.append((idx_dev, n_p, out_p))
                if isinstance(out_p, dict) and "state" in out_p:
                    if is_legal_pid and isinstance(out_p["state"], dict):
                        out_p["state"]["_fm8_verified_pure_pid"] = pid_i
                    next_part_states[pid_i] = out_p["state"]
                for bn, bv in mut_buf_refs:
                    if int(bv._version) != pre_p_vers[bn]:
                        next_mutated_bufs.add(bn)
                next_part_bufs[pid_i] = {bn: bv.detach().clone() for bn, bv in mut_buf_refs}
            fwd_completed = True
        finally:
            with torch.no_grad():
                for bn, bv in mut_buf_refs:
                    if int(bv._version) != base_buf_vers[bn]:
                        bv.copy_(base_buf_snap[bn])
                if not fwd_completed and spec_buf_refs:
                    for bn_s, bv_s in spec_buf_refs:
                        if int(bv_s._version) != spec_entry_vers[bn_s]:
                            bv_s.copy_(spec_entry_snap[bn_s])

        merged: dict[str, Any] = (
            dict(single_out)
            if (single_unmasked and isinstance(single_out, dict))
            else _merge_fm8_output_tree(part_outputs, n_assets, total_valid)
        )
        merged_state: dict[str, object] = {
            "_fm8_part_states": next_part_states,
            "_fm8_part_bufs": next_part_bufs,
            "_fm8_mutated_bufs": next_mutated_bufs,
            "_fm8_init_bufs": init_buf_snap,
            "_fm8_last_p_cpu": p_cpu,
            "_fm8_last_n_assets": n_assets,
        }
        merged["state"] = merged_state
        return merged

    def _fm8_isolated_step_matured(
        _self: nn.Module,
        state: dict[str, object] | None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        has_fm8_state = isinstance(state, dict) and "_fm8_part_states" in state
        mb = kwargs.get("matured_batch")
        v15_c = kwargs.get("v15_coupling")
        v15_ctx = kwargs.get("v15_context")
        v15_active = (
            v15_c is not None
            and bool(getattr(v15_c, "enabled", False))
            and (v15_ctx is None or getattr(v15_ctx, "enabled", True) is not False)
        )

        n_assets = 0
        mt = kwargs.get("matured_targets")
        mp = kwargs.get("matured_preds")
        aid_kw = kwargs.get("asset_ids")
        if isinstance(mt, torch.Tensor) and mt.ndim >= 1:
            n_assets = int(mt.shape[0])
        elif isinstance(mb, dict) and isinstance(mb.get("prices"), torch.Tensor):
            n_assets = int(mb["prices"].shape[0])
        elif isinstance(mp, torch.Tensor) and mp.ndim >= 1:
            n_assets = int(mp.shape[0])
        elif isinstance(aid_kw, torch.Tensor) and aid_kw.ndim == 1:
            n_assets = int(aid_kw.shape[0])
        elif args and isinstance(args[0], torch.Tensor) and args[0].ndim >= 1:
            n_assets = int(args[0].shape[0])
        elif has_fm8_state and isinstance(state.get("_fm8_last_n_assets"), int):
            n_assets = int(state["_fm8_last_n_assets"])  # type: ignore[arg-type]

        fm8_ids = _resolve_session_fm8_tensor(
            mb if isinstance(mb, Mapping) else None,
            n_assets,
            extra_kw=kwargs,
            v15_ctx=v15_ctx,
            check_v15_ctx=v15_active,
        )
        if (
            fm8_ids is None
            and has_fm8_state
            and isinstance(state.get("_fm8_last_p_cpu"), torch.Tensor)
            and int(state["_fm8_last_p_cpu"].shape[0]) == n_assets  # type: ignore[union-attr]
        ):
            fm8_ids = state["_fm8_last_p_cpu"]  # type: ignore[assignment]

        if (
            fm8_ids is None
            or n_assets == 0
            or (fm8_ids.is_cuda and torch.cuda.is_current_stream_capturing())
        ):
            if has_fm8_state:
                return state
            return _call_orig_sm_iso(_self, state, args, kwargs)

        p_cpu = fm8_ids.detach().to(device="cpu", dtype=torch.int64)
        valid_cpu = p_cpu >= 0
        all_valid = bool(valid_cpu.all().item())
        valid_parts = torch.unique(p_cpu[valid_cpu], sorted=True).tolist()

        mut_buf_refs, _ = _partition_fm8_buffers(_self)
        base_buf_snap = {bn: bv.detach().clone() for bn, bv in mut_buf_refs}
        base_buf_vers = {bn: int(bv._version) for bn, bv in mut_buf_refs}

        prev_part_states: dict[int, Any] = {}
        prev_part_bufs: dict[int, dict[str, torch.Tensor]] = {}
        init_buf_snap: dict[str, torch.Tensor] = base_buf_snap
        prev_mutated_bufs: set[str] = set()
        if has_fm8_state:
            if isinstance(state.get("_fm8_part_states"), dict):
                prev_part_states = dict(state["_fm8_part_states"])  # type: ignore[arg-type]
            if isinstance(state.get("_fm8_part_bufs"), dict):
                prev_part_bufs = {
                    int(k): dict(v)
                    for k, v in state["_fm8_part_bufs"].items()  # type: ignore[union-attr]
                }
            if isinstance(state.get("_fm8_init_bufs"), dict):
                init_buf_snap = dict(state["_fm8_init_bufs"])  # type: ignore[arg-type]
            if isinstance(state.get("_fm8_mutated_bufs"), (set, list, tuple)):
                prev_mutated_bufs = {str(x) for x in state["_fm8_mutated_bufs"]}  # type: ignore[union-attr]

        if len(valid_parts) == 0:
            return {
                "_fm8_part_states": prev_part_states,
                "_fm8_part_bufs": prev_part_bufs,
                "_fm8_mutated_bufs": set(prev_mutated_bufs),
                "_fm8_init_bufs": init_buf_snap,
                "_fm8_last_p_cpu": p_cpu,
                "_fm8_last_n_assets": n_assets,
            }

        next_part_states: dict[int, Any] = dict(prev_part_states)
        next_part_bufs: dict[int, dict[str, torch.Tensor]] = {
            int(k): dict(v) for k, v in prev_part_bufs.items()
        }
        next_mutated_bufs: set[str] = set(prev_mutated_bufs)
        single_unmasked = all_valid and len(valid_parts) == 1
        try:
            for pid in valid_parts:
                pid_i = int(pid)
                p_buf_in = prev_part_bufs.get(pid_i, init_buf_snap)
                with torch.no_grad():
                    for bn, bv in mut_buf_refs:
                        # Zero-sync + autograd-version-safe skip: never copy untouched immutable
                        # buffers (avoids GPU->CPU torch.equal syncs & autograd version bumps!).
                        if bn not in next_mutated_bufs and int(bv._version) == base_buf_vers[bn]:
                            continue
                        src_b = p_buf_in.get(bn)
                        if src_b is not None and src_b.shape == bv.shape:
                            if src_b.device != bv.device or src_b.dtype != bv.dtype:
                                bv.copy_(src_b.to(device=bv.device, dtype=bv.dtype))
                            else:
                                bv.copy_(src_b)
                pre_p_vers = {bn: int(bv._version) for bn, bv in mut_buf_refs}
                st_p_in = prev_part_states.get(pid_i, None)
                if single_unmasked:
                    st_p_out = _call_orig_sm_iso(_self, st_p_in, args, kwargs)
                else:
                    idx_cpu = torch.nonzero(p_cpu == pid_i, as_tuple=False).reshape(-1)
                    sub_args = tuple(
                        a.index_select(0, idx_cpu.to(device=a.device))
                        if (
                            isinstance(a, torch.Tensor)
                            and a.ndim >= 1
                            and int(a.shape[0]) == n_assets
                        )
                        else a
                        for a in args
                    )
                    sub_kw: dict[str, Any] = {}
                    for kk, kv in kwargs.items():
                        if kk == "matured_batch" and isinstance(kv, dict):
                            sub_kw[kk] = _slice_fm8_batch(kv, idx_cpu, n_assets)
                        elif kk == "v15_context" and kv is not None:
                            sub_kw[kk] = _slice_fm8_context(kv, idx_cpu, n_assets)
                        elif (
                            isinstance(kv, torch.Tensor)
                            and kv.ndim >= 1
                            and int(kv.shape[0]) == n_assets
                            and not (kv.ndim == 1 and kk in _FM8_NON_ASSET_1D_KEYS)
                        ):
                            sub_kw[kk] = kv.index_select(0, idx_cpu.to(device=kv.device))
                        else:
                            sub_kw[kk] = kv
                    st_p_out = _call_orig_sm_iso(_self, st_p_in, sub_args, sub_kw)
                next_part_states[pid_i] = st_p_out
                for bn, bv in mut_buf_refs:
                    if int(bv._version) != pre_p_vers[bn]:
                        next_mutated_bufs.add(bn)
                next_part_bufs[pid_i] = {bn: bv.detach().clone() for bn, bv in mut_buf_refs}
        finally:
            with torch.no_grad():
                for bn, bv in mut_buf_refs:
                    if int(bv._version) != base_buf_vers[bn]:
                        bv.copy_(base_buf_snap[bn])
        return {
            "_fm8_part_states": next_part_states,
            "_fm8_part_bufs": next_part_bufs,
            "_fm8_mutated_bufs": next_mutated_bufs,
            "_fm8_init_bufs": init_buf_snap,
            "_fm8_last_p_cpu": p_cpu,
            "_fm8_last_n_assets": n_assets,
        }

    def _fm8_isolated_detach_state(_self: nn.Module, state: Any) -> Any:
        if state is None:
            return None
        if isinstance(state, dict) and "_fm8_part_states" in state:
            out_ps: dict[int, Any] = {}
            for pid_k, sub_st in state["_fm8_part_states"].items():
                if callable(orig_ds_fn):
                    out_ps[int(pid_k)] = (
                        orig_ds_fn(_self, sub_st) if orig_ds_self_bound else orig_ds_fn(sub_st)
                    )
                else:
                    out_ps[int(pid_k)] = _detach_fm8_tree(sub_st)
            out_d: dict[str, Any] = {
                "_fm8_part_states": out_ps,
                "_fm8_part_bufs": _detach_fm8_tree(state.get("_fm8_part_bufs", {})),
            }
            if "_fm8_mutated_bufs" in state and isinstance(
                state["_fm8_mutated_bufs"], (set, list, tuple)
            ):
                out_d["_fm8_mutated_bufs"] = {str(x) for x in state["_fm8_mutated_bufs"]}
            if "_fm8_init_bufs" in state:
                out_d["_fm8_init_bufs"] = _detach_fm8_tree(state["_fm8_init_bufs"])
            if "_fm8_last_p_cpu" in state:
                out_d["_fm8_last_p_cpu"] = _detach_fm8_tree(state["_fm8_last_p_cpu"])
            if "_fm8_last_n_assets" in state:
                out_d["_fm8_last_n_assets"] = state["_fm8_last_n_assets"]
            return out_d
        if callable(orig_ds_fn):
            return orig_ds_fn(_self, state) if orig_ds_self_bound else orig_ds_fn(state)
        return _detach_fm8_tree(state)

    m_cur.forward_session = types.MethodType(_fm8_isolated_forward_session, m_cur)  # type: ignore[method-assign]
    if callable(orig_sm):
        m_cur.step_matured = types.MethodType(_fm8_isolated_step_matured, m_cur)  # type: ignore[method-assign]
    m_cur.detach_state = types.MethodType(_fm8_isolated_detach_state, m_cur)  # type: ignore[method-assign]
    m_cur._w2_fm8_isolated_wrapped = True  # type: ignore[attr-defined]
    return m_cur


def _update_rid_obj_v15_flags(
    rid_obj: dict[str, Any],
    *,
    v15_native_mode: bool,
    optimizer_mode: str,
    loss_balancer_mode: str,
    dfl_pcgrad_kappa: float,
    tail_clamp_mode: str,
    fixed_head_dim: int,
    v15_denoise_v2: bool = False,
    v15_wave3_arch: bool = False,
    use_wsd_bema_tail: bool = False,
    bema_rho: float = 1.0,
    bema_kappa: float = 0.5,
    bema_eta: float = 0.5,
    bema_lag_scale: float = 1.0,
    wsd_warmup_frac: float = 0.05,
    wsd_cooldown_frac: float = 0.20,
    mup_base_width: int = 0,
    v15_tierb_intelligence: bool = False,
    v15_jepa_world_warmstart: bool = False,
    v15_jepa_warmstart_epochs: int = 2,
    v15_posttrain_sft_rl: bool = False,
    v15_posttrain_mode: str = "off",
    v15_posttrain_rl_episodes: int = 8,
    v15_blackwell_fastpath: bool = False,
    v15_auto_hpo_sizing: bool = False,
    v15_dataset_world: str = "ds2",
    v15_expert_tied_loop: bool = False,
    v15_etblom_passes: int = 2,
) -> dict[str, Any]:
    """Append non-default V15 CLI flags to `rid_obj` without breaking legacy `rid_hash`."""
    if bool(v15_expert_tied_loop):
        rid_obj["v15_expert_tied_loop"] = True
        if int(v15_etblom_passes) != 2:
            rid_obj["v15_etblom_passes"] = int(v15_etblom_passes)
    if bool(v15_tierb_intelligence):
        rid_obj["v15_tierb_intelligence"] = True
    if bool(v15_jepa_world_warmstart):
        rid_obj["v15_jepa_world_warmstart"] = True
        rid_obj["v15_jepa_warmstart_epochs"] = int(v15_jepa_warmstart_epochs)
    if bool(v15_posttrain_sft_rl):
        rid_obj["v15_posttrain_sft_rl"] = True
        rid_obj["v15_posttrain_mode"] = str(v15_posttrain_mode)
        rid_obj["v15_posttrain_rl_episodes"] = int(v15_posttrain_rl_episodes)
    if bool(v15_blackwell_fastpath):
        rid_obj["v15_blackwell_fastpath"] = True
    if bool(v15_auto_hpo_sizing):
        rid_obj["v15_auto_hpo_sizing"] = True
        rid_obj["v15_dataset_world"] = str(v15_dataset_world)
    if bool(v15_native_mode):
        rid_obj["v15_native_mode"] = True
    if bool(v15_denoise_v2):
        rid_obj["v15_denoise_v2"] = True
    if bool(v15_wave3_arch):
        rid_obj["v15_wave3_arch"] = True
    if str(optimizer_mode) != "legacy":
        rid_obj["optimizer_mode"] = str(optimizer_mode)
    if str(loss_balancer_mode) != "static":
        rid_obj["loss_balancer_mode"] = str(loss_balancer_mode)
    if float(dfl_pcgrad_kappa) > 0.0:
        rid_obj["dfl_pcgrad_kappa"] = float(dfl_pcgrad_kappa)
    if str(tail_clamp_mode) != "legacy_050":
        rid_obj["tail_clamp_mode"] = str(tail_clamp_mode)
    if int(fixed_head_dim) > 0:
        rid_obj["fixed_head_dim"] = int(fixed_head_dim)
    if int(mup_base_width) > 0:
        rid_obj["mup_base_width"] = int(mup_base_width)
    if bool(use_wsd_bema_tail):
        rid_obj["use_wsd_bema_tail"] = True
        rid_obj["bema_rho"] = float(bema_rho)
        rid_obj["bema_kappa"] = float(bema_kappa)
        rid_obj["bema_eta"] = float(bema_eta)
        rid_obj["bema_lag_scale"] = float(bema_lag_scale)
        rid_obj["wsd_warmup_frac"] = float(wsd_warmup_frac)
        rid_obj["wsd_cooldown_frac"] = float(wsd_cooldown_frac)
    return rid_obj


def _clamp_training_returns(
    y_f: torch.Tensor,
    *,
    tail_clamp_mode: str = "legacy_050",
) -> torch.Tensor:
    """Apply legacy `[-0.50, 0.50]` or horizon-aware `sqrt(h)` return clamp."""
    y_clean = torch.nan_to_num(y_f, nan=0.0)
    if str(tail_clamp_mode) == "legacy_050":
        return y_clean.clamp(-0.50, 0.50)
    if str(tail_clamp_mode) != "horizon_aware":
        raise ValueError(
            f"Invalid tail_clamp_mode={tail_clamp_mode!r}; expected 'legacy_050' or 'horizon_aware'"
        )
    from mars_titan.models.mmarrs.config import DEFAULT_HORIZONS

    if y_clean.ndim >= 2:
        n_h = int(y_clean.shape[-1])
        h_vals = list(DEFAULT_HORIZONS[:n_h])
        while len(h_vals) < n_h:
            h_vals.append(int(h_vals[-1] * 2) if h_vals else 1)
        h_t = torch.tensor(h_vals, device=y_clean.device, dtype=y_clean.dtype)
        hi = (0.50 * torch.sqrt(h_t)).clamp(max=5.0)
        lo = (-hi).clamp(min=-0.999)
        return torch.minimum(torch.maximum(y_clean, lo), hi)
    return y_clean.clamp(-0.50, 0.50)


def build_v15_native_bundle(
    *,
    hidden_dim: int,
    n_horizons: int = 6,
    family_id: str = "F1",
    device: torch.device | str | None = None,
    enabled: bool = True,
    enable_denoise_v2: bool = False,
    fixed_head_dim: int = 0,
) -> dict[str, Any]:
    """Lazily assemble canonical V15 native components for ``--v15-native-mode`` (U-03)."""
    if type(enable_denoise_v2) is not bool:
        raise TypeError(
            f"enable_denoise_v2 must be strict bool, got {type(enable_denoise_v2).__name__}"
        )
    fam_str = str(family_id)
    if fam_str not in ("F1", "F2", "F3", "F4", "F5"):
        raise ValueError(
            f"STRICT_5_FAMILY_BOUNDARY: invalid family_id={family_id!r}; "
            "only canonical ('F1', 'F2', 'F3', 'F4', 'F5') are allowed"
        )
    d_eff = int(hidden_dim)
    if int(fixed_head_dim) < 0:
        raise ValueError(f"fixed_head_dim must be >= 0, got {fixed_head_dim}")
    if int(fixed_head_dim) > 0:
        if d_eff < int(fixed_head_dim) or (d_eff % int(fixed_head_dim) != 0):
            raise ValueError(
                f"fixed_head_dim={fixed_head_dim} must evenly divide hidden_dim={d_eff}"
            )
    if not enabled:
        if enable_denoise_v2:
            return {
                "enabled": False,
                "denoise_v2_fn": apply_v15_causal_denoising_v2,
                "denoise_v2_enabled": True,
            }
        return {"enabled": False}
    from mars_titan.models.mmarrs.pareto_v12_sota import FinanceFAMO, pcgrad_h_space_project
    from mars_titan.v15.families.dataset_era_adapter import (
        DatasetEra,
        DatasetEraAdapter,
        DatasetEraAdapterConfig,
    )
    from mars_titan.v15.families.dual_ssa_bridge import DualSSABridge, DualSSABridgeConfig
    from mars_titan.v15.families.unified_horizon_head import (
        UnifiedHorizonHead,
        UnifiedHorizonHeadConfig,
    )
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        V15DeepCouplingConfig,
        V15IntraFamilyCoupling,
    )

    dev = torch.device("cpu") if device is None else torch.device(device)
    if int(fixed_head_dim) > 0:
        if d_eff < int(fixed_head_dim) or (d_eff % int(fixed_head_dim) != 0):
            raise ValueError(
                f"fixed_head_dim={fixed_head_dim} must evenly divide hidden_dim={d_eff}"
            )
        n_heads_eff = max(1, d_eff // int(fixed_head_dim))
    else:
        n_heads_eff = resolve_trainer_safe_head_count(d_eff, max_head_dim=128)
    n_kv_eff = 2 if (n_heads_eff % 2 == 0 and n_heads_eff >= 2) else 1
    uhh_horizons = int(n_horizons) if int(n_horizons) in (10, 12) else 10
    v15_organs: dict[str, nn.Module] = {
        "unified_horizon_head": UnifiedHorizonHead(
            UnifiedHorizonHeadConfig(
                hidden_dim=d_eff,
                n_horizons=uhh_horizons,
                use_gaussian_gap_init=True,
            )
        ).to(dev),
        "era_adapter": DatasetEraAdapter(
            DatasetEraAdapterConfig(dataset_era=DatasetEra.DATASET_1926, hidden_dim=d_eff)
        ).to(dev),
        "v15_coupling": V15IntraFamilyCoupling(
            V15DeepCouplingConfig(
                family_id=fam_str,
                hidden_dim=d_eff,
                n_attn_heads=n_heads_eff,
                enabled=True,
            )
        ).to(dev),
        "dual_ssa_bridge": DualSSABridge(
            DualSSABridgeConfig(
                hidden_dim=d_eff,
                n_heads=n_heads_eff,
                n_kv_heads=n_kv_eff,
                enabled=True,
                use_fused_triton_csssa=False,
            )
        ).to(dev),
    }
    return {
        "enabled": True,
        "hidden_dim": d_eff,
        "n_horizons": int(n_horizons),
        "family_id": fam_str,
        "famo": FinanceFAMO(n_tasks=2, device=dev, min_weight_floor=0.05, normalize_scale=True),
        "pcgrad_fn": pcgrad_h_space_project,
        "fe2_revin_fn": apply_fe2_scale_only_causal_revin,
        "fe3_qis_cov_fn": compute_fe3_devolatilized_qis_cov,
        "denoise_v2_fn": apply_v15_causal_denoising_v2,
        "denoise_v2_enabled": bool(enable_denoise_v2),
        "v15_organs": v15_organs,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint configuring runtime env/threads/path lazily (F-19)."""
    _configure_cli_runtime(cpu_threads=2)
    ns = parse_args(argv)
    if ns.smoke_synthetic:
        run_smoke_synthetic(
            device_str=ns.device,
            precision=ns.precision,
            cuda_memory_fraction=float(ns.cuda_memory_fraction),
            max_unified_mem_gib=float(ns.max_unified_mem_gib),
        )
    else:
        run_production_campaign(ns)


if __name__ == "__main__":
    main()

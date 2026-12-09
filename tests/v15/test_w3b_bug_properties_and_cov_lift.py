"""Wave-3B deterministic Hypothesis bug-to-property conversions and CPU coverage lift.

Covers:
  1. Wave-1 & Wave-2 fixed-bug classes converted to deterministic ``@given`` property tests:
     ``F-05``, ``F-07``, ``F-09..F-20``, ``F-24``, ``FIX-01``, ``FIX-05``, ``FIX-06``,
     ``U-01..03``, ``U-05..08``, ``U-11..13``, ``W2-01``, ``W2-02``, ``W2-09``, ``FM-5``
     Single-Zero deadlock immunity, and intraday 1m rescue invariants.
  2. High-impact zero-mock CPU-only branch+line coverage lift across:
     - ``src/mars_titan/v15/data_pipeline/full_dataset_streaming_auditor.py``
     - ``src/mars_titan/v15/tier_b/pretrain_world_model_curriculum.py``
     - ``src/mars_titan/v15/tier_b/sota_decision_models.py``
     - ``src/mars_titan/v15/stats/selective_conformal.py``
     - ``src/mars_titan/v15/tier_b/regime_killswitch_ttt.py``
     - ``src/mars_titan/v15/families/adapter_registry.py``
     - ``src/mars_titan/v15/data_pipeline/intraday_1m_rescue.py``
     - ``src/mars_titan/ops/blackwell_fp32_profile.py``

Discipline:
  - ZERO mocks (no ``unittest.mock``, no ``monkeypatch``).
  - ZERO linter or type-checker suppression comments.
  - Inline ``@settings(derandomize=True, database=None, deadline=None, ...)`` on every ``@given``.
  - Tight literal ``match=`` on every ``pytest.raises``.
  - Strict ``#1934`` pure IEEE ``FP32``/``FP64`` restored unconditionally in ``try``/``finally``.
"""

from __future__ import annotations

import ast
import dataclasses
import datetime as dt
import enum
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import deque
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

from mars_titan.data.session_store_v13 import SessionStoreWriter
from mars_titan.models.mmarrs.apex_synthesis_sota import LiquidityAmplitudeCalibratedHead
from mars_titan.models.mmarrs.autotuner_sota import zeropower_via_newtonschulz5
from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import configure_dual_blackwell_fidelity
from mars_titan.models.mmarrs.config import MMARRSConfig
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
    CausalFactorVolTargetResidualizer,
    ForeachCautiousOrthoAdamW,
)
from mars_titan.models.mmarrs.frontier_modules_sota import (
    DiffInducedFactorCrossAttention,
    compute_cross_family_disagreement_risk,
)
from mars_titan.models.mmarrs.frontier_modules_sota import (
    ObservedSlotEncoder as FrontierObservedSlotEncoder,
)
from mars_titan.models.mmarrs.hardware_blackwell import (
    BlackwellRuntimeConfig,
    configure_blackwell_runtime,
)
from mars_titan.models.mmarrs.holonic_multiscale_holographic_sota import DyadicSO2PhaseBank
from mars_titan.models.mmarrs.hypergraph_hrr import HRRModernHopfieldMemory
from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (
    MassiveArsenal32Config,
    MassiveQuantToolArsenal32,
)
from mars_titan.models.mmarrs.mor_loom_pc import FinancialEnergyVerifier
from mars_titan.models.mmarrs.neuro_brain_sota import _stable_calc_dtype
from mars_titan.models.mmarrs.neuromod_memory import NeuromodulatedTitansMemory
from mars_titan.models.mmarrs.omni_5family_grand_synthesis_sota import (
    exact_discrete_crps_oq_fp64,
    sqf_linear_crps_fp64,
)
from mars_titan.models.mmarrs.pareto_v12_sota import FinanceFAMO, pcgrad_h_space_project
from mars_titan.models.titans.config import MACConfig, MemoryConfig
from mars_titan.models.titans.differential_attention import DifferentialMap
from mars_titan.models.titans.mac import TitansMAC
from mars_titan.models.titans.neural_memory import NeuralMemory
from mars_titan.ops import blackwell_fp32_profile as bfp
from mars_titan.ops.blackwell_async_concurrency import (
    StrictFP32ViolationError,
    enforce_strict_ieee_fp32_knobs,
)
from mars_titan.v15.contracts import (
    DataMode,
    EraTag,
    InstrumentType,
    MarketId,
)
from mars_titan.v15.data_pipeline import full_dataset_streaming_auditor as fda
from mars_titan.v15.data_pipeline import intraday_1m_rescue as i1m
from mars_titan.v15.data_pipeline.quantmind_causal_v15 import (
    QUANTMIND_V2_FEATURE_NAMES,
    CausalNewsEventV15,
    TimestampPrecision,
    fit_quantmind_v15_asinh_scaler,
)
from mars_titan.v15.families import adapter_registry as ar
from mars_titan.v15.families.dataset_era_adapter import (
    DatasetEra,
    ObservedSlotEncoder,
    TypedEraBatch,
)
from mars_titan.v15.families.dual_ssa_bridge import DualSSABridge, DualSSABridgeConfig
from mars_titan.v15.families.unified_horizon_head import (
    CANONICAL_HORIZON_SLOTS,
    NUM_CANONICAL_HORIZONS,
    UnifiedHorizonHead,
    UnifiedHorizonHeadConfig,
    compute_unified_horizon_loss,
    pinball_loss_fp64,
)
from mars_titan.v15.kernels.ssa_cross_sectional import CrossSectionalSSA
from mars_titan.v15.kernels.ssa_temporal import TemporalSSA
from mars_titan.v15.stats import selective_conformal as sc
from mars_titan.v15.tier_b import market_physics_jepa as mpj
from mars_titan.v15.tier_b import pretrain_world_model_curriculum as pwm
from mars_titan.v15.tier_b import regime_killswitch_ttt as rkt
from mars_titan.v15.tier_b import sota_decision_models as sdm
from mars_titan.v15.tier_b import tournament_rung123_runner as trr
from mars_titan.v15.tier_b import v15_observability_traces as vot
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    DyadicRotarySO2PhaseBank,
    V15CouplingContext,
    V15DeepCouplingConfig,
    V15IntraFamilyCoupling,
    V15KillSwitchSignal,
)
from mars_titan.v15.tier_b.posttrain_sft_rl_engine import (
    DifferentiableKKTDecisionHead,
    PostTrainSFTConfig,
    compute_20atom_crps_fz0_loss_fp64,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DAY_NS = 86_400_000_000_000
TS_2020_NS = 1_577_836_800_000_000_000
TS_2022_NS = 1_650_000_000_000_000_000
LEGAL_FM8_THREE = (
    int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US),
    int(MarketId.CN_A) * 16 + int(InstrumentType.SINGLE_STOCK_CN),
    int(MarketId.CRYPTO_24X7) * 16 + int(InstrumentType.CRYPTO_SPOT),
)


def _load_stage6_trainer() -> Any:
    """Import ``scripts/train_and_certify_5families_fp32.py`` without mutating ``sys.path``."""
    mod_name = "_w3b_stage6_trainer"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(
        mod_name, REPO_ROOT / "scripts" / "train_and_certify_5families_fp32.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to locate scripts/train_and_certify_5families_fp32.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _restore_ieee_fp32() -> None:
    torch.set_default_dtype(torch.float32)
    enforce_strict_ieee_fp32_knobs()


def _restore_exact_env(saved_env: dict[str, str]) -> None:
    for key in list(os.environ):
        if key not in saved_env:
            os.environ.pop(key, None)
    for key, val in saved_env.items():
        if os.environ.get(key) != val:
            os.environ[key] = val


def _make_ssl_batch_cpu(
    n: int,
    f_dim: int,
    *,
    family: str = "F1",
    seed: int = 17,
    with_mm: bool = False,
    wide_era_tags: bool = False,
) -> pwm.PretrainWorldModelBatch:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x_ctx = torch.randn((n, f_dim), generator=g, dtype=torch.float32)
    x_tgt = torch.randn((n, f_dim), generator=g, dtype=torch.float32)
    fm8 = torch.tensor([LEGAL_FM8_THREE[i % 3] for i in range(n)], dtype=torch.int64)
    ts_ctx = torch.full((n,), TS_2022_NS, dtype=torch.int64)
    ts_tgt = torch.full((n,), TS_2022_NS + DAY_NS, dtype=torch.int64)
    ts_obs = torch.full((n,), TS_2022_NS + DAY_NS, dtype=torch.int64)
    if wide_era_tags:
        era = torch.ones((n, f_dim), dtype=torch.int64)
        era[0, 0] = 0
        era[-1, -1] = -1
    else:
        era = torch.ones((n, f_dim), dtype=torch.int8)
    obs = torch.randn((n, 6), generator=g, dtype=torch.float32)
    obs_era = torch.ones((n, 6), dtype=torch.int8)
    f5_qt: Tensor | None = None
    f5_q_era: Tensor | None = None
    b1_pred: Tensor | None = None
    b1_ts: Tensor | None = None
    b1_era: Tensor | None = None
    if family == "F5":
        f5_qt = torch.randn((n, 1), generator=g, dtype=torch.float32) * 0.02
        f5_q_era = torch.ones((n, 1), dtype=torch.int8)
        b1_pred = torch.randn((n, 1), generator=g, dtype=torch.float32) * 0.02
        b1_ts = torch.full((n,), TS_2022_NS - 100_000_000_000, dtype=torch.int64)
        b1_era = torch.ones((n, 1), dtype=torch.int8)
    ov_feat: Tensor | None = None
    ov_era: Tensor | None = None
    intra_tgt: Tensor | None = None
    intra_era: Tensor | None = None
    pit_w: Tensor | None = None
    if with_mm:
        ov_feat = torch.randn((n, 8), generator=g, dtype=torch.float32)
        ov_era = torch.zeros((n, 8), dtype=torch.int8)
        intra_tgt = torch.randn((n, 4), generator=g, dtype=torch.float32)
        intra_era = torch.ones((n, 4), dtype=torch.int8)
        pit_w = torch.full((n,), 0.75, dtype=torch.float32)
    return pwm.PretrainWorldModelBatch(
        context_features=x_ctx,
        target_features=x_tgt,
        fm8_partition_ids=fm8,
        context_ts_ns=ts_ctx,
        target_ts_ns=ts_tgt,
        context_era_tags=era,
        target_era_tags=era.clone(),
        observable_targets=obs,
        observable_era_tags=obs_era,
        target_obs_ts_ns=ts_obs,
        batch_max_train_ts_ns=TS_2022_NS + DAY_NS,
        horizon_slot=0,
        f5_quantile_targets=f5_qt,
        f5_quantile_era_tags=f5_q_era,
        b1_teacher_oof_pred=b1_pred,
        b1_teacher_matured_ts_ns=b1_ts,
        b1_teacher_era_tags=b1_era,
        overlay_features=ov_feat,
        overlay_era_tags=ov_era,
        intraday_1m_targets=intra_tgt,
        intraday_1m_era_tags=intra_era,
        purifier_pit_weights=pit_w,
    )


# ===========================================================================
# 1. Fixed-Bug @given Conversions: F-05, F-07, F-09..F-20, F-24
# ===========================================================================


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    adv_tiny=st.sampled_from([0.0, 1e-35, 1e-20, 1e-6, 1e6]),
    const_val=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_prop_f05_liquidity_amplitude_and_arsenal_boundary_finite_grads(
    adv_tiny: float, const_val: float, seed: int
) -> None:
    """F-05: Zero/tiny ADV and constant targets keep 100% finite gradients."""
    gen = torch.Generator().manual_seed(seed)
    head = LiquidityAmplitudeCalibratedHead()
    alpha = torch.randn((4, 3), generator=gen, dtype=torch.float32, requires_grad=True)
    adv = torch.tensor([0.0, adv_tiny, 1e6, 2e6], dtype=torch.float32, requires_grad=True)
    cal, _ = head(alpha, adv_usd=adv)
    cal.square().sum().backward()
    assert adv.grad is not None and bool(torch.isfinite(adv.grad).all().item())
    assert alpha.grad is not None and bool(torch.isfinite(alpha.grad).all().item())

    ars = MassiveQuantToolArsenal32(MassiveArsenal32Config(hidden_dim=16, top_k=4))
    spec_const = torch.full((6, 32), const_val, dtype=torch.float32)
    tgt_const = torch.full((6,), const_val, dtype=torch.float32)
    loto_bias = ars.update_grpo_loto_prior(spec_const, tgt_const)
    assert bool(torch.isfinite(loto_bias).all().item())
    h2 = torch.randn((6, 16), generator=gen, dtype=torch.float32, requires_grad=True)
    ars_out = ars(h2, batch={"adv_usd": torch.full((6,), max(adv_tiny, 0.0), dtype=torch.float32)})
    ars_out["h_arsenal"].square().sum().backward()
    assert h2.grad is not None and bool(torch.isfinite(h2.grad).all().item())


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    sub_dt=st.sampled_from([torch.float16, torch.bfloat16]),
    bad_dual_fid=st.sampled_from(["tf32_tensorcore", "bf16_amp_fp32_master"]),
    bad_rt_mode=st.sampled_from(["bf16_amp", "tf32_fast"]),
    organ_idx=st.integers(min_value=0, max_value=5),
)
def test_prop_f07_f15_f16_f20_strict_fp32_fail_closed_and_autocast_bwd_guards(
    sub_dt: torch.dtype, bad_dual_fid: str, bad_rt_mode: str, organ_idx: int
) -> None:
    """F-07/F-15/F-16/F-20: Sub-FP32 dtypes, reduced modes, and autocast backward fail closed."""
    s6 = _load_stage6_trainer()
    configure_dual_blackwell_fidelity("strict_fp32")
    with pytest.raises(StrictFP32ViolationError, match="strict_fp32|forbidden|1934"):
        configure_dual_blackwell_fidelity(bad_dual_fid)

    configure_blackwell_runtime(BlackwellRuntimeConfig(precision_mode="fp32_strict"))
    with pytest.raises(StrictFP32ViolationError, match="fp32_strict|forbidden|1934"):
        configure_blackwell_runtime(BlackwellRuntimeConfig(precision_mode=bad_rt_mode))

    with pytest.raises(ValueError, match="use_bf16|1934"):
        zeropower_via_newtonschulz5(torch.randn((4, 4), dtype=torch.float32), use_bf16=True)
    with pytest.raises(TypeError, match="sub-FP32|bfloat16|float16|1934"):
        _stable_calc_dtype(sub_dt)
    with pytest.raises(TypeError, match="sub-FP32|bfloat16|float16|1934"):
        s6._normalize_dev_batch({"prices": torch.ones((2, 2), dtype=sub_dt)})
    with pytest.raises(TypeError, match="sub-FP32|bfloat16|float16|1934"):
        s6._session_to_dev({"prices": torch.ones((2, 2), dtype=sub_dt)}, torch.device("cpu"))

    uid = torch.arange(1, 5, dtype=torch.int64)
    mkt = torch.full((4,), int(MarketId.US_EQ), dtype=torch.int64)
    inst = torch.full((4,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    if organ_idx == 0:
        out_t = UnifiedHorizonHead(hidden_dim=16, n_horizons=10)(
            torch.randn(2, 4, 16, dtype=torch.float32, requires_grad=True)
        ).quantiles_log
    elif organ_idx == 1:
        out_t = TemporalSSA(d_model=16, n_heads=2, n_kv_heads=1, block_size=4, window_size=4)(
            torch.randn(1, 6, 16, dtype=torch.float32, requires_grad=True)
        )
    elif organ_idx == 2:
        out_t = CrossSectionalSSA(
            d_model=16, n_heads=2, n_landmarks=4, k_peer=2, k_lead=2, d_idx=8
        )(
            torch.randn(4, 16, dtype=torch.float32, requires_grad=True),
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
        )
    elif organ_idx == 3:
        out_t = DualSSABridge(DualSSABridgeConfig(hidden_dim=16, n_heads=2, n_kv_heads=1))(
            torch.randn(1, 3, 4, 16, dtype=torch.float32, requires_grad=True),
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
        )
    elif organ_idx == 4:
        out_t = ObservedSlotEncoder(n_features=8, hidden_dim=16).encode(
            torch.randn(2, 8, dtype=torch.float32, requires_grad=True),
            torch.ones((2, 8), dtype=torch.int8),
        )
    else:
        out_t = DyadicRotarySO2PhaseBank(hidden_dim=16)(
            torch.randn(2, 16, dtype=torch.float32, requires_grad=True)
        )
    with (
        pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION|autocast|mixed-precision"),
        torch.amp.autocast("cpu", dtype=torch.bfloat16),
    ):
        out_t.sum().backward()


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    p_pair=st.sampled_from([(17, 35), (17, 52), (35, 53), (22, 38)]),
    n_a=st.integers(min_value=3, max_value=6),
    n_b=st.integers(min_value=3, max_value=6),
    shock=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)
def test_prop_f09_fm8_isolation_attention_disagreement_verifier_residualizer(
    p_pair: tuple[int, int], n_a: int, n_b: int, shock: float
) -> None:
    """F-09: Perturbing partition B yields exact 0.000e+00 bleed in partition A."""
    p_a, p_b = p_pair
    gen = torch.Generator().manual_seed(p_a * 31 + p_b * 7 + n_a)
    n_tot = n_a + n_b
    fm8 = torch.tensor([p_a] * n_a + [p_b] * n_b, dtype=torch.int64)

    attn = DiffInducedFactorCrossAttention(hidden_dim=16, n_heads=2, n_landmarks=4)
    h1 = torch.randn((n_tot, 16), generator=gen, dtype=torch.float32)
    h2 = h1.clone()
    h2[n_a:] = h2[n_a:] * 40.0 + shock
    o1, _ = attn(h1, fm8_partition_ids=fm8)
    o2, _ = attn(h2, fm8_partition_ids=fm8)
    assert float((o1[:n_a] - o2[:n_a]).abs().max().item()) == 0.0

    f_preds1 = torch.randn((3, n_tot, 4), generator=gen, dtype=torch.float32)
    f_preds2 = f_preds1.clone()
    f_preds2[:, n_a:] = f_preds2[:, n_a:] * 50.0 + shock
    rv1 = torch.full((n_tot,), 0.02, dtype=torch.float32)
    rv2 = rv1.clone()
    rv2[n_a:] = 0.75
    d1 = compute_cross_family_disagreement_risk(f_preds1, rv1, fm8_partition_ids=fm8)
    d2 = compute_cross_family_disagreement_risk(f_preds2, rv2, fm8_partition_ids=fm8)
    d_key = "disagreement" if "disagreement" in d1 else next(iter(d1))
    assert float((d1[d_key][:n_a] - d2[d_key][:n_a]).abs().max().item()) == 0.0

    ver = FinancialEnergyVerifier(horizons=(1, 5, 21))
    alpha1 = torch.randn((n_tot, 3), generator=gen, dtype=torch.float32)
    alpha2 = alpha1.clone()
    alpha2[n_a:] = alpha2[n_a:] * 25.0 + shock
    vol = torch.full((n_tot, 3), 0.02, dtype=torch.float32)
    exp1 = torch.randn((n_tot, 3), generator=gen, dtype=torch.float32)
    exp2 = exp1.clone()
    exp2[n_a:] = exp2[n_a:] * 25.0 + shock
    q_grid = torch.linspace(-0.02, 0.02, 5, dtype=torch.float32).view(1, 1, 5)
    e1 = ver(
        {
            "alpha": alpha1,
            "pred_return": alpha1,
            "vol_pred": vol,
            "quantiles": alpha1.unsqueeze(-1) + q_grid,
        },
        exposures=exp1,
        fm8_partition_ids=fm8,
    )
    e2 = ver(
        {
            "alpha": alpha2,
            "pred_return": alpha2,
            "vol_pred": vol,
            "quantiles": alpha2.unsqueeze(-1) + q_grid,
        },
        exposures=exp2,
        fm8_partition_ids=fm8,
    )
    assert float((e1["per_asset"][:n_a] - e2["per_asset"][:n_a]).abs().max().item()) == 0.0

    res = CausalFactorVolTargetResidualizer()
    y1 = torch.randn((n_tot, 3), generator=gen, dtype=torch.float32) * 0.02
    y2 = y1.clone()
    y2[n_a:] = y2[n_a:] * 60.0 + shock
    r1, _ = res.residualize_session(y1, exposures=exp1, fm8_partition_ids=fm8)
    r2, _ = res.residualize_session(y2, exposures=exp2, fm8_partition_ids=fm8)
    assert float((r1[:n_a] - r2[:n_a]).abs().max().item()) == 0.0
    with pytest.raises(ValueError, match="inference|is_inference|leak"):
        res.residualize_session(y1, exposures=exp1, is_inference=True)


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    era_row=st.lists(st.sampled_from([-1, 0, 1]), min_size=5, max_size=5),
    big_exp=st.integers(min_value=8, max_value=22),
    yaad_d=st.floats(min_value=0.05, max_value=2.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_prop_f10_f11_f12_f13_f17_tristate_eratag_bias_orthograd_miras_hrr(
    era_row: list[int], big_exp: int, yaad_d: float, seed: int
) -> None:
    """F-10/11/12/13/17: Tri-state EraTag, JEPA fresh_scale, balance bias, OrthoGrad, MIRAS, HRR."""
    gen = torch.Generator().manual_seed(seed)
    n = 3
    tb = TypedEraBatch(
        features=torch.randn(1, 1, n, 4, generator=gen, dtype=torch.float32),
        dataset_era=DatasetEra.DATASET_2000,
        data_mode=DataMode.MODE_A_PRE2024,
        asset_uid=torch.tensor([[[1, 2, 3]]], dtype=torch.int64),
        market_id=torch.full((1, 1, n), int(MarketId.US_EQ), dtype=torch.int64),
        instrument_type=torch.full(
            (1, 1, n), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
        ),
        decision_ts_ns=torch.full((1, 1, n), TS_2020_NS, dtype=torch.int64),
        public_avail_ts_ns=torch.full((1, 1, n), TS_2020_NS, dtype=torch.int64),
        valid_mask=torch.ones((1, 1, n), dtype=torch.bool),
        presence_flags=torch.ones((1, 1, n, 8), dtype=torch.int8),
        absent_reason=torch.zeros((1, 1, n, 8), dtype=torch.int8),
        label_avail_ts_ns=None,
        fm8_partition_id=torch.full((1, 1, n), LEGAL_FM8_THREE[0], dtype=torch.int64),
        original_ndim=3,
    )
    mm_i8 = torch.tensor([era_row, [0, 0, 0, 0, 0], [-1, -1, -1, -1, -1]], dtype=torch.int8)
    out_map = ar._sanitize_mapping_by_era_presence({"modality_mask": mm_i8}, tb, nn.Identity())
    mm_out = out_map["modality_mask"]
    expected_row0 = torch.tensor([1.0 if v >= 0 else 0.0 for v in era_row], dtype=torch.float32)
    assert torch.equal(mm_out[0], expected_row0)
    assert torch.equal(mm_out[1], torch.ones(5, dtype=torch.float32))
    assert torch.equal(mm_out[2], torch.zeros(5, dtype=torch.float32))

    # F-10 Frontier ObservedSlotEncoder preserves STALE_PIT==0 when tri-state has -1
    fenc = FrontierObservedSlotEncoder(n_slots=3, hidden_dim=8)
    fvals = torch.ones((2, 3), dtype=torch.float32)
    out_st = fenc(fvals, obs_mask=torch.tensor([[1, 0, -1], [1, 0, -1]], dtype=torch.int8))
    out_ob = fenc(fvals, obs_mask=torch.tensor([[1, 1, -1], [1, 1, -1]], dtype=torch.int8))
    assert torch.equal(out_st, out_ob)

    # F-10 JEPA fresh_scale (0.5x exact ratio between STALE_PIT and FRESH, 0.0 on ERA_ABSENT)
    coup = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(family_id="F1", hidden_dim=16, physics_latent_dim=8)
    )
    with torch.no_grad():
        torch.nn.init.normal_(coup.jepa_w_out.weight, mean=0.0, std=0.25)
        if coup.jepa_w_out.bias is not None:
            coup.jepa_w_out.bias.zero_()
    h_j = torch.randn((4, 16), generator=gen, dtype=torch.float32)
    p_j = torch.randn((4, 8), generator=gen, dtype=torch.float32)
    d_fr = (
        coup.apply_jepa_physics_conditioning(
            h_j, physics_latent=p_j, era_mask=torch.full((4,), int(EraTag.FRESH), dtype=torch.int8)
        )
        - h_j
    )
    d_st = (
        coup.apply_jepa_physics_conditioning(
            h_j,
            physics_latent=p_j,
            era_mask=torch.full((4,), int(EraTag.STALE_PIT), dtype=torch.int8),
        )
        - h_j
    )
    d_ab = (
        coup.apply_jepa_physics_conditioning(
            h_j,
            physics_latent=p_j,
            era_mask=torch.full((4,), int(EraTag.ERA_ABSENT), dtype=torch.int8),
        )
        - h_j
    )
    assert torch.allclose(d_st, 0.5 * d_fr, rtol=1e-5, atol=1e-6)
    assert float(d_ab.abs().max().item()) == 0.0

    # F-11: balance bias stays zero-centered under skewed routing
    ars = MassiveQuantToolArsenal32(MassiveArsenal32Config(hidden_dim=16, top_k=2))
    ars.train()
    top_idx = torch.zeros((6, 2), dtype=torch.int64)
    top_idx[:, 1] = 1
    ars._update_balance_bias(top_idx, torch.ones((6, 1), dtype=torch.float32))
    assert abs(float(ars.router_balance_bias.mean().item())) < 1e-6

    # F-12: Single-Zero wn==0 exempt + extreme scale OrthoGrad finite
    w_zero = nn.Parameter(torch.zeros((6, 6), dtype=torch.float32))
    w_big = nn.Parameter(torch.randn((6, 6), generator=gen, dtype=torch.float32) * (10.0**big_exp))
    opt = ForeachCautiousOrthoAdamW([w_zero, w_big], lr=1e-3, use_orthograd=True)
    w_zero.grad = torch.ones((6, 6), dtype=torch.float32) * 0.5
    w_big.grad = torch.randn((6, 6), generator=gen, dtype=torch.float32)
    opt.step()
    assert bool(torch.isfinite(w_zero).all().item()) and float(w_zero.abs().max().item()) > 0.0
    assert bool(torch.isfinite(w_big).all().item())

    # F-13: NeuralMemory accepts 1D tensor miras_yaad_delta & damping
    mem = NeuralMemory(MemoryConfig(dim=8, depth=2, parameter_seed=1))
    ms = mem.initial_state(batch_size=2, differentiable=True)
    seg = torch.randn((2, 3, 8), generator=gen, dtype=torch.float32) * 2.0
    ctx_d = V15CouplingContext(
        killswitch_signal=V15KillSwitchSignal(
            enabled=True,
            ttt_lr_scale=0.5,
            ttt_momentum_scale=0.5,
            miras_yaad_delta=torch.tensor([yaad_d, 0.5 * yaad_d], dtype=torch.float32),
            decision_ts_ns=TS_2022_NS,
        ),
        as_of_ts_ns=TS_2022_NS,
    )
    ms2 = mem.update(
        seg, ms, differentiable=True, v15_coupling=SimpleNamespace(enabled=True), v15_context=ctx_d
    )
    assert all(bool(torch.isfinite(w).all().item()) for w in ms2.weights)

    # F-17: real-pair SO(2) FHRR exact inverse & zero-input finite grads
    a = torch.randn((4, 16), generator=gen, dtype=torch.float32)
    b = torch.randn((4, 16), generator=gen, dtype=torch.float32)
    bound = HRRModernHopfieldMemory.circular_bind(a, b)
    assert not bound.is_complex()
    rec = HRRModernHopfieldMemory.circular_unbind(bound, b)
    torch.testing.assert_close(rec, a, atol=1e-5, rtol=1e-5)
    a0 = torch.zeros((4, 8), dtype=torch.float32, requires_grad=True)
    b0 = torch.zeros((4, 8), dtype=torch.float32, requires_grad=True)
    HRRModernHopfieldMemory.circular_bind(a0, b0).sum().backward()
    assert a0.grad is not None and bool(torch.isfinite(a0.grad).all().item())
    assert b0.grad is not None and bool(torch.isfinite(b0.grad).all().item())


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    poison_uhh=st.booleans(),
    poison_pinball=st.booleans(),
    poison_bridge=st.booleans(),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_prop_f14_deferred_out_err_flag_sticky_accumulation_across_organs(
    poison_uhh: bool, poison_pinball: bool, poison_bridge: bool, seed: int
) -> None:
    """F-14: Deferred ``out_err_flag`` accumulates exact sticky bits across UHH/pinball/bridge."""
    gen = torch.Generator().manual_seed(seed)
    flag = torch.zeros((1,), dtype=torch.int32)
    expected = 0

    uhh = UnifiedHorizonHead(hidden_dim=16, n_horizons=10)
    h = torch.randn((2, 16), generator=gen, dtype=torch.float32)
    if poison_uhh:
        h[0, 0] = float("nan")
        expected |= 1
    out = uhh(h, out_err_flag=flag)
    assert bool(torch.isfinite(out.quantiles_log).all().item())

    y = torch.zeros((2, 10), dtype=torch.float32)
    if poison_pinball:
        y[1, 3] = float("inf")
        expected |= 2
    loss_p = pinball_loss_fp64(out.quantiles_log, y, out_err_flag=flag)
    assert math.isfinite(float(loss_p.item()))

    bridge = DualSSABridge(DualSSABridgeConfig(hidden_dim=16, n_heads=2, n_kv_heads=1))
    h_b = torch.randn((1, 1, 2, 16), generator=gen, dtype=torch.float32)
    if poison_bridge:
        h_b[0, 0, 1, 0] = float("nan")
        expected |= 1
    uid = torch.arange(1, 3, dtype=torch.int64)
    mkt = torch.full((2,), int(MarketId.US_EQ), dtype=torch.int64)
    inst = torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    out_b = bridge(h_b, asset_uid=uid, market_id=mkt, instrument_type=inst, out_err_flag=flag)
    assert bool(torch.isfinite(out_b).all().item())
    assert int(flag.item()) == expected


@settings(derandomize=True, database=None, deadline=None, max_examples=24)
@given(
    session_day=st.dates(min_value=dt.date(1991, 1, 1), max_value=dt.date(2023, 12, 31)),
)
def test_prop_f18_f19_f24_dated_cn_stamp_tax_and_hygiene_invariants(
    session_day: dt.date,
) -> None:
    """F-18/F-19/F-24: Exact historical CN stamp duty schedule & US exemption."""
    s6 = _load_stage6_trainer()
    if session_day < dt.date(2005, 1, 24):
        expected_bps = 20.0
    elif session_day < dt.date(2007, 5, 30):
        expected_bps = 10.0
    elif session_day < dt.date(2008, 4, 24):
        expected_bps = 30.0
    elif session_day < dt.date(2023, 8, 28):
        expected_bps = 10.0
    else:
        expected_bps = 5.0
    epoch_day = (session_day - dt.date(1970, 1, 1)).days
    assert s6.get_cn_stamp_tax_bps(session_day) == pytest.approx(expected_bps, abs=1e-12)
    assert s6.get_cn_stamp_tax_bps(session_day.isoformat()) == pytest.approx(
        expected_bps, abs=1e-12
    )
    assert s6.get_cn_stamp_tax_bps(epoch_day) == pytest.approx(expected_bps, abs=1e-12)
    assert s6.resolve_market_mechanics("CN", session_date=session_day.isoformat())[
        "stamp_tax_bps"
    ] == pytest.approx(expected_bps, abs=1e-12)
    assert (
        s6.resolve_market_mechanics("US", session_date=session_day.isoformat())["stamp_tax_bps"]
        == 0.0
    )


def test_f18_f19_f24_clean_import_and_zero_bare_asserts() -> None:
    """F-18/F-19/F-24: Pre-2024 seal ordering, zero bare asserts, and clean subprocess import."""
    v127_src = (REPO_ROOT / "scripts" / "run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py").read_text(
        encoding="utf-8"
    )
    idx_assert = v127_src.find("assert_npz_strictly_pre_2024(_cand_npz)")
    idx_load = v127_src.find("_load_full_unreduced_splits(")
    assert idx_assert != -1 and idx_load != -1 and idx_assert < idx_load

    for rel in (
        "scripts/train_and_certify_5families_fp32.py",
        "scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        assert not [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]

    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"}
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    env["OMP_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "import os, sys, torch; "
        "eb = dict(os.environ); tb = torch.get_num_threads(); pb = list(sys.path); "
        "import scripts.train_and_certify_5families_fp32; "
        "assert torch.get_num_threads() == tb; "
        "assert 'PYTORCH_CUDA_ALLOC_CONF' not in os.environ; "
        "assert list(sys.path) == pb; "
        "assert dict(os.environ) == eb"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"


# ===========================================================================
# 2. FIX-01, FIX-05, FIX-06, U-01..03, U-05..08, U-11..13 & FM-5 Properties
# ===========================================================================


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    n_rows=st.integers(min_value=2, max_value=8),
    n_extra=st.integers(min_value=1, max_value=3),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_prop_fix01_u03_u11_bptt_defaults_and_stage6_single_zero_birth(
    n_rows: int, n_extra: int, seed: int
) -> None:
    """FIX-01/U-03/U-11: BPTT=2 champion specs, default CLI off-switches, Single-Zero birth."""
    s6 = _load_stage6_trainer()
    f1 = s6._resolve_champion_spec_on("F1_super_champ", "US_2015", "US")
    f4 = s6._resolve_champion_spec_on("F4_super_champ", "US_2015", "US")
    assert f1.bptt_steps == 2 and f4.bptt_steps == 2 and f4.agc_mode == "exclude_f4"
    ns = s6.parse_args([])
    assert ns.v15_native_mode is False
    assert ns.optimizer_mode == "legacy"
    assert ns.loss_balancer_mode == "static"
    assert s6.build_v15_native_bundle(hidden_dim=32, enabled=False) == {"enabled": False}

    gen = torch.Generator().manual_seed(seed)
    ad = s6._Stage6DepthResidualAdapter(16, n_extra=n_extra, use_peri_ln=True, use_swiglu=True)
    x = torch.randn((n_rows, 16), generator=gen, dtype=torch.float32)
    assert torch.equal(ad(x), x)


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    n_ruin=st.integers(min_value=1, max_value=4),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_prop_fix05_u02_ruin_recovery_norm_abstain_detach_smooth_clamp_and_horizon_scales(
    n_ruin: int, seed: int
) -> None:
    """FIX-05/U-02: Exact ruin norm ratio, abstain trunk detach, smooth clamp, Gaussian gaps."""
    gen = torch.Generator().manual_seed(seed)
    head = UnifiedHorizonHead(
        UnifiedHorizonHeadConfig(
            hidden_dim=16,
            n_horizons=10,
            horizon_scale_norm=True,
            use_gaussian_gap_init=True,
        )
    )
    with torch.no_grad():
        head.recovery_head.weight.copy_(
            torch.randn(head.recovery_head.weight.shape, generator=gen, dtype=torch.float32) * 0.5
        )
    head.train()
    h = torch.randn((4, 8, 16), generator=gen, dtype=torch.float32, requires_grad=True)
    y = torch.randn((4, 8, 10), generator=gen, dtype=torch.float32) * 0.02
    for idx_r in range(n_ruin):
        y[idx_r, 0, 0] = -1.0
    out = head(h)
    diffs = out.quantiles_log[..., 1:] - out.quantiles_log[..., :-1]
    assert bool((diffs > 0.0).all().item())
    iqr_5m = float((out.quantiles_log[:, :, 0, 13] - out.quantiles_log[:, :, 0, 5]).mean().item())
    iqr_1y = float((out.quantiles_log[:, :, 9, 13] - out.quantiles_log[:, :, 9, 5]).mean().item())
    assert iqr_1y > 10.0 * iqr_5m

    bd_val = compute_unified_horizon_loss(out, target_simple=y, ruin_recovery_norm_mode="valid")
    bd_rc = compute_unified_horizon_loss(out, target_simple=y, ruin_recovery_norm_mode="ruin_count")
    expected_ratio = float(n_ruin) / float(y.numel())
    assert float(bd_val.ruin_recovery_loss.item()) == pytest.approx(
        float(bd_rc.ruin_recovery_loss.item()) * expected_ratio, rel=1e-11
    )
    g_abst = torch.autograd.grad(
        bd_val.abstain_calibration_loss, h, retain_graph=True, allow_unused=True
    )[0]
    assert g_abst is None or float(g_abst.abs().max().item()) == 0.0
    g_rec = torch.autograd.grad(out.ruin_recovery_factor.sum(), h)[0]
    assert float((g_rec.abs().sum(dim=-1) == 0.0).float().mean().item()) == 0.0


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    ste_w=st.floats(min_value=0.05, max_value=0.45, allow_nan=False, allow_infinity=False),
    lock_w=st.floats(min_value=0.005, max_value=0.018, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_prop_fix06_soft_box_ste_us_and_cn_t1_locked_zero_primal_drift_and_fm8_bleed(
    ste_w: float, lock_w: float, seed: int
) -> None:
    """FIX-06: Soft-box STE preserves 0.0 primal drift, non-zero CN T+1 grad, 0.0 FM-8 bleed."""
    gen = torch.Generator().manual_seed(seed)
    n = 16
    head_ref = DifferentiableKKTDecisionHead(
        max_abs_weight=0.02, gross_cap=1.0, soft_box_ste_weight=0.0
    )
    head_ste = DifferentiableKKTDecisionHead(
        max_abs_weight=0.02, gross_cap=1.0, soft_box_ste_weight=ste_w
    )
    head_ste.load_state_dict(head_ref.state_dict())

    mu_cn = (torch.randn((1, n), generator=gen, dtype=torch.float32) * 0.3 - 0.5).requires_grad_(
        True
    )
    q05 = torch.full((1, n), -0.05, dtype=torch.float32)
    pr = torch.full((1, n), 0.002, dtype=torch.float32)
    fm8_cn = torch.full((n,), LEGAL_FM8_THREE[1], dtype=torch.int64)
    locked = torch.full((1, n), lock_w, dtype=torch.float32)
    w_ref = head_ref(mu_cn.detach(), q05, pr, fm8_cn, cn_t1_locked_weights=locked)
    w_ste = head_ste(mu_cn, q05, pr, fm8_cn, cn_t1_locked_weights=locked)
    assert float((w_ste.detach() - w_ref).abs().max().item()) == 0.0
    ret = torch.randn((1, n), generator=gen, dtype=torch.float32) * 0.03
    (-(w_ste * ret).sum()).backward()
    assert mu_cn.grad is not None and float((mu_cn.grad == 0.0).float().mean().item()) == 0.0

    with pytest.raises(ValueError, match="w_crps must be >= 0.25"):
        PostTrainSFTConfig(w_crps=0.24)
    uhh = UnifiedHorizonHead(hidden_dim=16, n_horizons=10)
    out_h = uhh(torch.randn((2, 16), generator=gen, dtype=torch.float32))
    with pytest.raises(ValueError, match="w_crps must be >= 0.25"):
        compute_20atom_crps_fz0_loss_fp64(
            out_h, torch.zeros((2, 10), dtype=torch.float32), w_crps=0.10
        )


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    seed=st.integers(min_value=1, max_value=5000),
    dt_large=st.floats(min_value=3.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    gate_mode=st.sampled_from(["head_scalar", "elementwise"]),
)
def test_prop_u01_u05_u06_u07_u08_u12_u13_polar_famo_pcgrad_crps_mac_dt_diffmap(
    seed: int, dt_large: float, gate_mode: str
) -> None:
    """U-01/05/06/07/08/12/13/14: Polar Express, FAMO, PCGrad, CRPS, MAC, dt decay, DiffMap."""
    gen = torch.Generator().manual_seed(seed)
    u_m, _ = torch.linalg.qr(torch.randn((6, 6), generator=gen, dtype=torch.float64))
    v_m, _ = torch.linalg.qr(torch.randn((6, 6), generator=gen, dtype=torch.float64))
    s_m = torch.linspace(0.05, 1.0, 6, dtype=torch.float64)
    orth = zeropower_via_newtonschulz5(
        (u_m @ torch.diag(s_m) @ v_m.T).float(), steps=5, use_polar_express=True
    )
    sv_out = torch.linalg.svdvals(orth.double())
    assert float((sv_out - 1.0).abs().max().item()) < 5e-5

    famo = FinanceFAMO(n_tasks=2, device=torch.device("cpu"), min_weight_floor=0.05)
    assert float(famo.task_weights().min().item()) >= 0.05 - 1e-6
    g_crps = torch.randn((4,), generator=gen, dtype=torch.float32)
    if float(g_crps.norm().item()) < 1e-3:
        g_crps = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    g_dfl = -1.5 * g_crps + torch.randn((4,), generator=gen, dtype=torch.float32) * 0.2
    g_comb = pcgrad_h_space_project(g_crps, g_dfl, gamma_dfl=1.0, kappa=0.5)
    assert float((g_comb.double() * g_crps.double()).sum().item()) > 0.0

    # U-07 exact CRPS O(Q) == O(Q^2)
    raw = torch.randn((3, 2, 5), generator=gen, dtype=torch.float64)
    q = torch.cumsum(torch.nn.functional.softplus(raw), dim=-1) - 1.0
    m_raw = torch.rand((3, 2, 5), generator=gen, dtype=torch.float64) + 0.1
    p = m_raw / m_raw.sum(dim=-1, keepdim=True)
    y = torch.randn((3, 2), generator=gen, dtype=torch.float64)
    c_oq = exact_discrete_crps_oq_fp64(q, m_raw, y)
    c_ref = (p * (q - y.unsqueeze(-1)).abs()).sum(dim=-1) - 0.5 * (
        p.unsqueeze(-1) * p.unsqueeze(-2) * (q.unsqueeze(-1) - q.unsqueeze(-2)).abs()
    ).sum(dim=(-1, -2))
    assert float((c_oq - c_ref).abs().max().item()) < 1e-13
    val_u = sqf_linear_crps_fp64(
        torch.tensor([[0.0, 1.0]], dtype=torch.float64),
        torch.tensor([[0.0, 1.0]], dtype=torch.float64),
        torch.tensor([0.5], dtype=torch.float64),
    )
    assert abs(float(val_u.item()) - 1.0 / 12.0) < 1e-15

    # U-08 TitansMAC post-SDPA gate birth identity
    mcfg = MACConfig(memory=MemoryConfig(dim=8, depth=2), heads=2)
    mac_off = TitansMAC(mcfg, post_sdpa_gate="off")
    mac_g = TitansMAC(mcfg, post_sdpa_gate=gate_mode)
    seg = torch.randn((2, 3, 8), generator=gen, dtype=torch.float32)
    o_off, _ = mac_off(seg, mac_off.initial_state(2))
    o_g, _ = mac_g(seg, mac_g.initial_state(2))
    assert torch.equal(o_off, o_g)

    # U-12 Continuous delta_t decay monotonicity
    nm = NeuromodulatedTitansMemory(hidden_dim=8)
    ids = torch.tensor([1, 2, 3], dtype=torch.int64)
    st0 = nm.init_state(3, device=torch.device("cpu"), dtype=torch.float32, asset_ids=ids)
    st0["fast"] = torch.ones_like(st0["fast"])
    st0["medium"] = torch.ones_like(st0["medium"])
    st0["slow"] = torch.ones_like(st0["slow"])
    h_zero = torch.zeros((3, 8), dtype=torch.float32)
    st_disc, _ = nm.update(h_zero, st0, asset_ids=ids)
    st_dt1, _ = nm.update(h_zero, st0, asset_ids=ids, delta_t=1.0, use_continuous_dt_decay=True)
    st_dtl, _ = nm.update(
        h_zero, st0, asset_ids=ids, delta_t=dt_large, use_continuous_dt_decay=True
    )
    torch.testing.assert_close(st_disc["fast"], st_dt1["fast"], atol=1e-6, rtol=1e-6)
    assert float(st_dtl["fast"].abs().mean().item()) < float(st_dt1["fast"].abs().mean().item())

    # U-13 DifferentialMap v2 GroupRMSNorm init parity & MMARRSConfig guard
    with pytest.raises(ValueError, match="use_diff_xasset_attn"):
        MMARRSConfig(
            family="holographic_brain",
            variation="v08_holographic_3l_hrr_only",
            use_diff_xasset_attn=True,
            allow_cross_family_diff_attn=True,
        )
    dm1 = DifferentialMap(8, 2, seed=3, dtype=torch.float32, use_group_rmsnorm=False)
    dm2 = DifferentialMap(8, 2, seed=3, dtype=torch.float32, use_group_rmsnorm=True)
    packed = torch.randn((2, 4, 8), generator=gen, dtype=torch.float32)
    vw = torch.randn((8, 8), generator=gen, dtype=torch.float32)
    out_p = nn.Linear(8, 8, bias=False)
    cmask = torch.ones((4, 4), dtype=torch.bool).triu(1)
    assert torch.equal(dm1(packed, vw, out_p, cmask, 2), dm2(packed, vw, out_p, cmask, 2))

    # U-14 DyadicSO2PhaseBank unit norm & Single-Zero birth
    bank = DyadicSO2PhaseBank(hidden_dim=16, min_half_life=2.0, max_half_life=252.0)
    assert float(bank.bounded_omega().abs().max().item()) < 0.5 * math.pi
    x_ph = torch.randn((4, 16), generator=gen, dtype=torch.float32)
    assert torch.equal(bank(x_ph, delta_t=dt_large), x_ph)


@settings(derandomize=True, database=None, deadline=None, max_examples=10)
@given(
    family_id=st.sampled_from(["F1", "F2", "F3", "F4", "F5"]),
    dataset_era=st.sampled_from([DatasetEra.DATASET_1926, DatasetEra.DATASET_2000]),
    seed=st.integers(min_value=1, max_value=2000),
)
def test_prop_fm5_single_zero_step0_identity_and_step1_upstream_grad_wakeup_all_5_families(
    family_id: str, dataset_era: DatasetEra, seed: int
) -> None:
    """FM-5: Single-Zero W_out=0 gives 0.000e+00 birth delta and wakes up upstream grads."""
    gen = torch.Generator().manual_seed(seed)
    b, t, n, f_dim, h_dim = 1, 3, 4, 12, 16
    ts_base = (
        1_000_000_000_000_000_000
        if dataset_era is DatasetEra.DATASET_2000
        else -500_000_000_000_000_000
    )
    feats = torch.randn((b, t, n, f_dim), generator=gen, dtype=torch.float32)
    uid = torch.arange(1, n + 1, dtype=torch.int64).view(1, 1, n).expand(b, t, n).clone()
    mkt = torch.full((b, t, n), int(MarketId.US_EQ), dtype=torch.int64)
    inst = torch.full((b, t, n), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    dec_ts = (
        torch.tensor([ts_base + ti * DAY_NS for ti in range(t)], dtype=torch.int64)
        .view(1, t, 1)
        .expand(b, t, n)
        .clone()
    )

    backbone = ar.build_reference_backbone(
        family_id, feature_dim=f_dim, hidden_dim=h_dim, seed=seed
    )
    wrapper = ar.create_v15_family_adapter(
        family_id,
        dataset_era,
        backbone,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=h_dim,
        enabled=True,
    )
    typed = wrapper.era_adapter.ingest(
        features=feats,
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=dec_ts,
    )
    assert wrapper.verify_single_zero_init(feats, typed_batch=typed) == 0.0

    # Step 0: W_out gets non-zero finite gradient (zero FM-5 deadlock!)
    wrapper.zero_grad(set_to_none=True)
    out0 = wrapper(feats, typed_batch=typed)
    assert float(out0["v15_residual_delta"].abs().max().item()) == 0.0
    assert out0["v15_horizon"].horizon_names == CANONICAL_HORIZON_SLOTS
    y_tgt = (
        torch.randn((b, t, n, NUM_CANONICAL_HORIZONS), generator=gen, dtype=torch.float32) * 0.05
    )
    compute_unified_horizon_loss(out0["v15_horizon"], target_simple=y_tgt).total_loss.backward()
    for w_out in wrapper.ssa_bridge.w_out_modules():
        assert w_out.weight.grad is not None
        assert float(w_out.weight.grad.abs().max().item()) > 0.0
    assert wrapper.era_adapter.w_out.weight.grad is not None
    assert float(wrapper.era_adapter.w_out.weight.grad.abs().max().item()) > 0.0

    # Step 1: 1 SGD step awakens upstream T-SSA & CS-SSA Q projections!
    with torch.no_grad():
        for p in wrapper.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-0.1)
    wrapper.zero_grad(set_to_none=True)
    out1 = wrapper(feats, typed_batch=typed)
    assert float(out1["v15_residual_delta"].abs().max().item()) > 0.0
    compute_unified_horizon_loss(out1["v15_horizon"], target_simple=y_tgt).total_loss.backward()
    assert wrapper.ssa_bridge.temporal_ssa.w_q.weight.grad is not None
    assert float(wrapper.ssa_bridge.temporal_ssa.w_q.weight.grad.abs().max().item()) > 0.0
    assert wrapper.ssa_bridge.cross_sectional_ssa.w_q.weight.grad is not None
    assert float(wrapper.ssa_bridge.cross_sectional_ssa.w_q.weight.grad.abs().max().item()) > 0.0


# ===========================================================================
# 3. W2-01, W2-02, W2-09 Properties + pretrain_world_model_curriculum.py Lift
# ===========================================================================


@settings(derandomize=True, database=None, deadline=None, max_examples=10)
@given(
    family=st.sampled_from(["F1", "F2", "F3", "F4", "F5"]),
    with_mm=st.booleans(),
    use_sigreg_v2=st.booleans(),
    seed=st.integers(min_value=1, max_value=2000),
)
def test_prop_w2_01_pretrain_forward_zero_sync_all_5_families_and_multimodal_cpu(
    family: str, with_mm: bool, use_sigreg_v2: bool, seed: int
) -> None:
    """W2-01 + cov lift: ``forward_zero_sync`` across F1..F5, multimodal, SIGReg v2, off-switch."""
    pwm.enforce_strict_ieee_fp32()
    cfg = pwm.PretrainWorldModelConfig(
        family_id=family,
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=1 if family == "F5" else 2,
        mae_mask_ratio=0.25 if with_mm else 0.0,
        seed=seed,
        use_sigreg_v2=use_sigreg_v2,
        sigreg_num_slices=64,
        predict_innovation_residual=True,
        f2_use_so2_circular_vicreg=(family == "F2"),
        overlay_dim=8 if with_mm else 0,
        intraday_1m_dim=4 if with_mm else 0,
    )
    eng = pwm.PretrainWorldModelEngine(cfg)
    batch = _make_ssl_batch_cpu(
        12, 16, family=family, seed=seed, with_mm=with_mm, wide_era_tags=True
    )
    ff = torch.zeros((), dtype=torch.int32)
    loss_zs, z_ctx, z_pred, z_tgt = eng.forward_zero_sync(
        batch, step=0, validate_knobs=True, fault_flag_i32=ff
    )
    assert int(ff.item()) == 0
    assert bool(torch.isfinite(loss_zs).item())
    assert z_ctx.shape == (12, 16) and z_pred.shape == (12, 16) and z_tgt.shape == (12, 16)

    # Disabled mode returns 0.0 loss with zero parameter updates
    cfg_off = dataclasses.replace(cfg, enabled=False)
    eng_off = pwm.PretrainWorldModelEngine(cfg_off)
    loss_off, _, _, _ = eng_off.forward_zero_sync(batch, step=0, validate_knobs=False)
    assert float(loss_off.item()) == 0.0


@settings(derandomize=True, database=None, deadline=None, max_examples=10)
@given(
    lr_mode=st.sampled_from(["float", "tensor", "neg_lr_fault", "nan_lr_fault", "nan_batch_fault"]),
    family=st.sampled_from(["F1", "F4", "F5"]),
    seed=st.integers(min_value=1, max_value=2000),
)
def test_prop_w2_01_train_step_zero_sync_lr_modes_and_fault_rollback_cpu(
    lr_mode: str, family: str, seed: int
) -> None:
    """W2-01 + cov lift: ``train_step_zero_sync`` multi-group LR modes and fault rollback."""
    cfg = pwm.PretrainWorldModelConfig(
        family_id=family,
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=1 if family == "F5" else 2,
        seed=seed,
        use_sigreg_v2=True,
        sigreg_num_slices=32,
    )
    eng = pwm.PretrainWorldModelEngine(cfg)
    params = [p for p in eng.parameters() if p.requires_grad]
    half = max(1, len(params) // 2)
    uses_tensor_lr = lr_mode in ("tensor", "neg_lr_fault", "nan_lr_fault")
    if uses_tensor_lr:
        lr_t0 = torch.tensor(1e-3, dtype=torch.float32)
        lr_t1 = lr_t0.view(())
        opt = torch.optim.AdamW(
            [{"params": params[:half], "lr": lr_t0}, {"params": params[half:], "lr": lr_t1}],
        )
    else:
        opt = torch.optim.AdamW(
            [{"params": params[:half], "lr": 1e-3}, {"params": params[half:], "lr": 1e-3}],
        )

    batch = _make_ssl_batch_cpu(12, 16, family=family, seed=seed)
    warm_lr = torch.tensor(1e-3, dtype=torch.float32) if uses_tensor_lr else None
    res0 = eng.train_step_zero_sync(
        batch,
        opt,
        step=0,
        total_steps=10,
        base_lr=1e-3,
        lr_tensor=warm_lr,
        validate_knobs=True,
    )
    assert int(res0.fault_flag_i32.item()) == 0
    assert bool(torch.isfinite(res0.total_loss).item())

    snap_params = [p.detach().clone() for p in params]
    snap_sigreg = eng._sigreg_step_i64.detach().clone()
    ff = torch.zeros((), dtype=torch.int32)
    if lr_mode in ("neg_lr_fault", "nan_lr_fault"):
        bad_lr_v = -1e-3 if lr_mode == "neg_lr_fault" else float("nan")
        res_bad = eng.train_step_zero_sync(
            batch,
            opt,
            step=1,
            total_steps=10,
            lr_tensor=torch.tensor(bad_lr_v, dtype=torch.float32),
            fault_flag_i32=ff,
            validate_knobs=False,
        )
        assert int(res_bad.fault_flag_i32.item()) != 0
        assert torch.equal(eng._sigreg_step_i64, snap_sigreg)
        for p, p_old in zip(params, snap_params, strict=True):
            assert torch.equal(p.detach(), p_old)
    elif lr_mode == "nan_batch_fault":
        bad_batch = dataclasses.replace(batch, context_features=batch.context_features.clone())
        bad_batch.context_features[0, 0] = float("nan")
        with pytest.raises(ValueError, match="Non-finite values"):
            eng.train_step_zero_sync(
                bad_batch,
                opt,
                step=1,
                total_steps=10,
                base_lr=1e-3,
                fault_flag_i32=ff,
                validate_knobs=False,
            )
        assert torch.equal(eng._sigreg_step_i64, snap_sigreg)
        for p, p_old in zip(params, snap_params, strict=True):
            assert torch.equal(p.detach(), p_old)
    else:
        res1 = eng.train_step_zero_sync(
            batch,
            opt,
            step=1,
            total_steps=10,
            base_lr=1e-3,
            lr_tensor=warm_lr,
            fault_flag_i32=ff,
            validate_knobs=False,
        )
        assert int(res1.fault_flag_i32.item()) == 0

    # Disabled engine early-return branch in train_step_zero_sync
    eng_off = pwm.PretrainWorldModelEngine(dataclasses.replace(cfg, enabled=False))
    opt_off = torch.optim.AdamW(eng_off.parameters(), lr=1e-3)
    res_off = eng_off.train_step_zero_sync(batch, opt_off, step=0, total_steps=5, base_lr=1e-3)
    assert float(res_off.total_loss.item()) == 0.0

    # Fail-closed PretrainCUDAGraphRunner on CPU + bad fault_flag / lr_tensor validation
    with pytest.raises(ValueError, match="requires a CUDA device"):
        pwm.PretrainCUDAGraphRunner(eng, batch)
    with pytest.raises(TypeError, match="fault_flag_i32 must be a scalar"):
        eng.train_step_zero_sync(batch, opt, fault_flag_i32=torch.zeros((2,), dtype=torch.int32))
    with pytest.raises(TypeError, match="lr_tensor must be a float32 Tensor"):
        eng.train_step_zero_sync(batch, opt, lr_tensor=torch.tensor(1e-3, dtype=torch.float64))


def test_cov_pretrain_sigreg_v2_and_sealed_multimodal_loader(tmp_path: Path) -> None:
    """CPU cov lift: ``sigreg_epps_pulley_loss_v2`` & ``load_sealed_multimodal_ssl_channels``."""
    z = torch.randn((16, 8), dtype=torch.float32, requires_grad=True)
    fm8 = torch.tensor([LEGAL_FM8_THREE[i % 2] for i in range(16)], dtype=torch.int64)
    loss_v2 = pwm.sigreg_epps_pulley_loss_v2(
        z, fm8_partition_ids=fm8, num_slices=64, seed=11, use_orthogonal_blocks=True
    )
    assert bool(torch.isfinite(loss_v2).item()) and float(loss_v2.item()) >= 0.0
    loss_v2.backward()
    assert z.grad is not None and bool(torch.isfinite(z.grad).all().item())

    loss_zs = pwm.sigreg_epps_pulley_loss_v2(
        z.detach(), fm8_partition_ids=fm8, num_slices=64, seed=11, zero_sync=True
    )
    assert bool(torch.isfinite(loss_zs).item()) and float(loss_zs.item()) >= 0.0

    with pytest.raises(ValueError, match="2-D"):
        pwm.sigreg_epps_pulley_loss_v2(
            torch.randn((4, 4, 4), dtype=torch.float32), fm8_partition_ids=fm8[:4]
        )
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION|float16|bfloat16"):
        pwm.sigreg_epps_pulley_loss_v2(
            torch.randn((8, 4), dtype=torch.float16), fm8_partition_ids=fm8[:8]
        )

    # Synthetic sealed directory covering Wave-1 + Wave-2 overlay loading & fail-closed guards
    sealed_dir = tmp_path / "sealed_mode_a"
    w1_dir = sealed_dir / "encyclopedia_overlays" / "modeA_pre2024"
    w1_dir.mkdir(parents=True, exist_ok=True)
    ts_grid = [TS_2022_NS + k * DAY_NS for k in range(4)]
    pq.write_table(
        pa.table(
            {
                "avail_ts_ns": pa.array(ts_grid, type=pa.int64()),
                "breadth_ratio": pa.array([0.55, 0.48, 0.62, 0.51], type=pa.float64()),
                "breadth_era": pa.array([1, 1, 0, -1], type=pa.int8()),
            }
        ),
        w1_dir / "fm8_market_breadth_physics_encyclopedia_US.parquet",
    )
    bundle = pwm.load_sealed_multimodal_ssl_channels(
        sealed_dir,
        market="US",
        data_mode=DataMode.MODE_A_PRE2024,
        max_rows=3,
        allow_missing_optional=True,
    )
    assert bundle.market == "US" and bundle.data_mode is DataMode.MODE_A_PRE2024
    assert bundle.overlay_features.shape[0] == 3
    with pytest.raises(pwm.SealViolationError, match="MODE_A_PRE2024"):
        pwm.load_sealed_multimodal_ssl_channels(
            sealed_dir, market="US", data_mode=DataMode.MODE_B_LIVE_T0
        )
    with pytest.raises(FileNotFoundError, match="does not exist"):
        pwm.load_sealed_multimodal_ssl_channels(tmp_path / "missing_sealed_root")


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    n_sess=st.integers(min_value=6, max_value=14),
    rows_per=st.integers(min_value=3, max_value=8),
    chunk_sessions=st.integers(min_value=2, max_value=4),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_prop_w2_02_zero_copy_session_store_double_buffer_ring_parity(
    n_sess: int, rows_per: int, chunk_sessions: int, seed: int
) -> None:
    """W2-02: ZeroCopySessionStore double-buffered ring matches ``copy_out=True`` bit-exact."""
    rng = np.random.default_rng(seed)
    store = trr.ZeroCopySessionStore(
        "dataset_2000_unified",
        data_mode=DataMode.MODE_A_PRE2024,
        store_mode="pinned_h2d",
    )
    try:
        n_tot = n_sess * rows_per
        sids = np.repeat(np.arange(n_sess, dtype=np.int64), rows_per)
        store.append_session_arrays(
            features=rng.standard_normal((n_tot, 6)).astype(np.float32),
            asset_uid=np.tile(np.arange(1, rows_per + 1, dtype=np.int64), n_sess),
            market_id=np.full(n_tot, int(MarketId.US_EQ), dtype=np.int64),
            instrument_type=np.full(n_tot, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            session_id=sids,
            decision_ts_ns=TS_2020_NS + sids * DAY_NS,
        )
        ptrs: list[int] = []
        snaps: list[Tensor] = []
        for cv in store.iter_double_buffered_chunks(
            chunk_sessions=chunk_sessions, pin_memory=False, copy_out=False
        ):
            ptrs.append(cv.features_fp32.data_ptr())
            snaps.append(cv.features_fp32.clone())
        copies = list(
            store.iter_double_buffered_chunks(
                chunk_sessions=chunk_sessions, pin_memory=False, copy_out=True
            )
        )
        assert len(snaps) == len(copies) and len(snaps) >= 2
        assert ptrs[0] != ptrs[1]
        if len(ptrs) >= 3:
            assert ptrs[0] == ptrs[2]
        for s_v, c_v in zip(snaps, copies, strict=True):
            assert torch.equal(s_v, c_v.features_fp32)
    finally:
        store.close()


@settings(derandomize=True, database=None, deadline=None, max_examples=18)
@given(
    exp_pow=st.integers(min_value=-250, max_value=250),
    shift_exp=st.integers(min_value=8, max_value=15),
)
def test_prop_w2_09_extreme_scale_sharpe_corrcoef_jepa_vrp_and_observer_welford(
    exp_pow: int, shift_exp: int
) -> None:
    """W2-09: Scale-invariant Sharpe, corrcoef, JEPA VRP target, observer L2, and Welford."""
    scale = math.ldexp(1.0, exp_pow)
    base_col = np.array([[1.0], [1.0], [1.5]], dtype=np.float64)
    s_ref = trr._sharpe_col_fp64(base_col)
    s_sc = trr._sharpe_col_fp64(base_col * scale)
    assert math.isfinite(float(s_sc[0]))
    assert abs(float(s_sc[0]) - float(s_ref[0])) < 1e-12

    shift = 10.0**shift_exp
    s_sh = trr._sharpe_col_fp64(np.array([[shift + 1.0], [shift + 2.0], [shift + 3.0]]))
    assert math.isfinite(float(s_sh[0])) and float(s_sh[0]) > 0.0

    corr_base = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]], dtype=np.float64)
    cc = trr._scale_safe_corrcoef_fp64(corr_base * scale)
    assert abs(float(cc[0, 1]) - 1.0) < 1e-12

    ctx_r = np.array([0.01, -0.02, 0.015, -0.01, 0.025, -0.005], dtype=np.float64)
    tgt_r = np.array([0.02, -0.01, 0.03, -0.015, 0.01, -0.02], dtype=np.float64)
    y_ref = mpj.produce_vol_jump_vrp_target_fp64(ctx_r, tgt_r)
    y_sc = mpj.produce_vol_jump_vrp_target_fp64(ctx_r * scale, tgt_r * scale)
    assert bool(np.all(np.isfinite(y_sc)))
    assert float(np.max(np.abs(y_ref - y_sc))) < 1e-11

    obs = vot.AttentionStabilityObserver()
    rec = obs.observe(
        step=1, rmsnorm_scales={"g": torch.tensor([scale, scale], dtype=torch.float64)}
    )
    assert rec["rmsnorm_scales"]["g"]["finite"] is True
    assert math.isfinite(rec["rmsnorm_scales"]["g"]["l2_norm"])

    wf = vot.OnlineWelfordFP64()
    for v in (shift + 1.0, shift + 2.0, shift + 3.0):
        wf.update(v)
    assert wf.count == 3 and math.isfinite(wf.variance())


# ===========================================================================
# 4. Intraday 1m Rescue @given Properties & Coverage Lift
# ===========================================================================


@settings(derandomize=True, database=None, deadline=None, max_examples=24)
@given(
    market_tok=st.sampled_from(["us", "cn", "crypto", "binance_vision", "other_vendor"]),
    tf_tok=st.sampled_from(["1m", "5m", "15m", "1h", "4h", "daily"]),
    year_tok=st.sampled_from(["1995", "2018", "2024", "holdout_2024_bars", "pre2024_bars", "raw"]),
)
def test_prop_intraday_1m_infer_market_tf_era_and_date_stat_ordering(
    market_tok: str, tf_tok: str, year_tok: str
) -> None:
    """Intraday 1m cov lift: ``_infer_market_tf_era`` + date stat ordering + UTC offsets."""
    if tf_tok == "daily":
        p = Path(f"/data/{market_tok}/bars/{year_tok}_15m.parquet")
    else:
        p = Path(f"/data/{market_tok}/{tf_tok}/{year_tok}.parquet")
    mkt, tf, era_b, mode, y_hint = i1m._infer_market_tf_era(p)
    assert mkt in ("US", "CN", "CRYPTO", "UNKNOWN")
    assert isinstance(tf, str) and isinstance(era_b, str)
    assert mode in ("modeA_pre2024", "modeB_live_t0", "mixed_split_required")
    if year_tok.isdigit() and tf_tok != "daily":
        assert y_hint == int(year_tok)
        if int(year_tok) >= 2024:
            assert mode == "modeB_live_t0"
        else:
            assert mode == "modeA_pre2024"

    assert i1m._is_lexicographically_orderable_date_stat("2023-06-15") is True
    assert i1m._is_lexicographically_orderable_date_stat(b"20230615") is True
    assert i1m._is_lexicographically_orderable_date_stat("2023-06") is True
    assert i1m._is_lexicographically_orderable_date_stat("202306") is True
    assert i1m._is_lexicographically_orderable_date_stat("2023") is True
    assert i1m._is_lexicographically_orderable_date_stat("Apr 01, 2023") is False
    assert i1m._is_lexicographically_orderable_date_stat("") is False
    assert i1m._is_lexicographically_orderable_date_stat(dt.date(2023, 6, 15)) is True
    assert i1m._is_lexicographically_orderable_date_stat(20230615) is False

    days = np.array([19358, 19520, 19700], dtype=np.int64)
    for m_key in ("US", "CN", "CRYPTO"):
        offs = i1m.get_utc_offset_minutes(m_key, days)
        assert offs.shape == days.shape and bool(np.all(np.isfinite(offs)))


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    market=st.sampled_from(["US", "CN", "CRYPTO"]),
    cutoff_k=st.integers(min_value=4, max_value=16),
    shock_mult=st.floats(min_value=1.05, max_value=1.50, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_prop_intraday_1m_gate_a_prefix_causality_and_rv_conservation(
    market: str, cutoff_k: int, shock_mult: float, seed: int
) -> None:
    """Intraday 1m top-level @given: Gate A 0.000e+00 prefix causality & RV == RS+ + RS-."""
    rng = np.random.default_rng(seed)
    n = 24
    if market == "US":
        t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp())
        s_date = "2023-06-15"
    elif market == "CN":
        t0 = int(dt.datetime.fromisoformat("2023-06-15T01:30:00+00:00").timestamp())
        s_date = "2023-06-15"
    else:
        t0 = int(dt.datetime.fromisoformat("2023-12-15T00:00:00+00:00").timestamp())
        s_date = "2023-12-15"
    ts_ns = t0 * 1_000_000_000 + np.arange(n, dtype=np.int64) * 60_000_000_000
    closes = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=n)))
    opens = np.empty(n, dtype=np.float64)
    opens[0] = 50.0
    opens[1:] = closes[:-1]
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.0, 0.002, size=n))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.0, 0.002, size=n))
    vols = rng.uniform(50.0, 5000.0, size=n)

    out_a = i1m.extract_causal_1m_session_features(
        market=market,
        session_date=s_date,
        ts_ns=ts_ns,
        open_p=opens,
        high_p=highs,
        low_p=lows,
        close_p=closes,
        volume=vols,
        prev_session_close=49.5,
        enforce_mode_a_seal=True,
    )
    o_b, h_b, l_b, c_b, v_b = opens.copy(), highs.copy(), lows.copy(), closes.copy(), vols.copy()
    o_b[cutoff_k + 1 :] *= shock_mult
    h_b[cutoff_k + 1 :] *= shock_mult
    l_b[cutoff_k + 1 :] *= shock_mult
    c_b[cutoff_k + 1 :] *= shock_mult
    v_b[cutoff_k + 1 :] *= 100.0
    out_b = i1m.extract_causal_1m_session_features(
        market=market,
        session_date=s_date,
        ts_ns=ts_ns,
        open_p=o_b,
        high_p=h_b,
        low_p=l_b,
        close_p=c_b,
        volume=v_b,
        prev_session_close=49.5,
        enforce_mode_a_seal=True,
    )
    assert (
        float(np.max(np.abs(out_a.features[: cutoff_k + 1] - out_b.features[: cutoff_k + 1])))
        == 0.0
    )
    idx = {nm: i for i, nm in enumerate(i1m.CAUSAL_1M_FEATURE_NAMES)}
    assert np.allclose(
        out_a.features[:, idx["rs_pos"]] + out_a.features[:, idx["rs_neg"]],
        out_a.features[:, idx["rv_1m"]],
        rtol=1e-13,
        atol=1e-15,
    )
    assert bool(np.all(out_a.features[:, idx["jv_1m"]] >= 0.0))


def test_cov_intraday_1m_pruning_predicates_tod_profile_atomic_write_and_discovery(
    tmp_path: Path,
) -> None:
    """CPU cov lift for ``intraday_1m_rescue.py``: pruning, lagged TOD, atomic zstd, discovery."""
    # 1. Multi-row-group parquet sorted by session_date (triggers 2-level date + ticker pruning!)
    pq_multi = tmp_path / "multi_rg.parquet"
    writer = pq.ParquetWriter(
        pq_multi,
        pa.schema(
            [
                ("ticker", pa.string()),
                ("session_date", pa.string()),
                ("timestamp_utc", pa.timestamp("ns", tz="UTC")),
                ("open", pa.float64()),
                ("high", pa.float64()),
                ("low", pa.float64()),
                ("close", pa.float64()),
                ("volume", pa.float64()),
            ]
        ),
    )
    try:
        t0 = int(dt.datetime.fromisoformat("2023-06-12T13:30:00+00:00").timestamp()) * 1_000_000_000
        for d_idx, d_str in enumerate(("2023-06-12", "2023-06-13", "2023-06-14", "2023-06-15")):
            for tk in ("AAA", "BBB"):
                ts_v = t0 + d_idx * DAY_NS + np.arange(8, dtype=np.int64) * 60_000_000_000
                tbl = pa.table(
                    {
                        "ticker": pa.array([tk] * 8, type=pa.string()),
                        "session_date": pa.array([d_str] * 8, type=pa.string()),
                        "timestamp_utc": pa.array(ts_v, type=pa.timestamp("ns", tz="UTC")),
                        "open": pa.array(np.full(8, 100.0)),
                        "high": pa.array(np.full(8, 101.0)),
                        "low": pa.array(np.full(8, 99.0)),
                        "close": pa.array(np.full(8, 100.5)),
                        "volume": pa.array(np.full(8, 1000.0 + d_idx * 50.0)),
                    }
                )
                writer.write_table(tbl)
    finally:
        writer.close()

    pf = pq.ParquetFile(pq_multi)
    preds = i1m._build_parquet_pruning_predicates(pf, is_crypto_schema=False, target_rows=10)
    assert len(preds) >= 2 and all(isinstance(p, str) for p in preds)

    # 2. Lagged TOD profile across multiple prior sessions
    tod_prof, mean_vol = i1m.compute_single_asset_lagged_tod_profile(
        pq_multi,
        market="US",
        ticker="AAA",
        session_date="2023-06-15",
        window=10,
        min_obs=2,
        enforce_mode_a_seal=True,
    )
    assert tod_prof is not None and mean_vol is not None and mean_vol > 0.0

    # 3. write_parquet_zstd_atomic roundtrip + tiny max_written_bytes guard
    dst_pq = tmp_path / "out" / "atomic_test.parquet"
    sha, n_bytes = i1m.write_parquet_zstd_atomic(
        pq.read_table(pq_multi),
        dst_pq,
        out_root=tmp_path / "out",
        min_free_bytes=1,
        max_written_bytes=50_000_000,
    )
    assert len(sha) == 64 and n_bytes > 0 and dst_pq.is_file()
    with pytest.raises(i1m.DiskSafetyError, match="size cap exceeded"):
        i1m.write_parquet_zstd_atomic(
            pq.read_table(pq_multi),
            tmp_path / "out" / "too_big.parquet",
            out_root=tmp_path / "out",
            min_free_bytes=1,
            max_written_bytes=1,
        )

    # 4. discover_intraday_archives on synthetic state_root with duplicate hardlink
    fake_state = tmp_path / "fake_state"
    arch_dir = fake_state / "multiframe_market_lake_v10" / "us" / "1m"
    arch_dir.mkdir(parents=True, exist_ok=True)
    p1 = arch_dir / "2022.parquet"
    pq.write_table(pq.read_table(pq_multi), p1)
    dup_dir = fake_state / "dataset_v10_moderno_2000_2023" / "us" / "1m"
    dup_dir.mkdir(parents=True, exist_ok=True)
    os.link(p1, dup_dir / "2022.parquet")
    disc = i1m.discover_intraday_archives(
        state_root=fake_state, workspace_root=tmp_path / "empty_ws", include_subdaily=True
    )
    assert disc["unique_1m_count"] >= 1 and disc["hardlink_duplicates_skipped"] >= 1


# ===========================================================================
# 5. full_dataset_streaming_auditor.py Zero-Mock Synthetic Disk Lift
# ===========================================================================


@settings(derandomize=True, database=None, deadline=None, max_examples=20)
@given(
    raw_date=st.sampled_from(
        [
            None,
            dt.date(2023, 5, 1),
            dt.datetime(2023, 5, 1, 14, 0, tzinfo=dt.UTC),
            b"2023-05-01",
            "20230501",
            "2023-05",
            "202305",
            "2023",
            "May 01, 2023",
            "not-a-date",
            20230501,
            1_682_899_200_000,
            1_682_899_200_000_000,
            1_682_899_200_000_000_000,
            19478,
        ]
    ),
    hl=st.sampled_from(["", "earnings", "SEC 8-K merger announcement beat", "CNINFO dividend"]),
    raw_key=st.sampled_from(
        [
            "8k|AAPL|0000320193-23-000106|7",
            "8k|AAPL|None|12",
            "cninfo|000001|ANN_999",
            "cninfo|000001|null",
            None,
        ]
    ),
)
def test_prop_fda_date_formatters_simhash_accession_and_causal_filter(
    raw_date: Any, hl: str, raw_key: str | None
) -> None:
    """CPU cov lift: date formatters, SimHash 4-bands, accession synthesis, civil-date & filter."""
    col_name = "day_int" if raw_date == 19478 else ("year" if raw_date == 2023 else "date")
    res = fda._format_stat_date(raw_date, col_name)
    if raw_date in (None, "not-a-date"):
        assert res is None
    else:
        assert res is not None and len(res) == 10

    assert fda._is_lexicographically_orderable_date_stat("2023-05-01") is True
    assert fda._is_lexicographically_orderable_date_stat("May 01, 2023") is False
    assert fda._is_lexicographically_orderable_date_stat(b"202305") is True
    assert fda._is_lexicographically_orderable_date_stat("2023") is True
    assert fda._is_lexicographically_orderable_date_stat("") is False

    cache: dict[str, tuple[int, np.ndarray]] = {}
    sh = fda._fast_simhash_64(hl.lower(), cache)
    bands = fda._simhash_4bands(sh)
    assert len(bands) == 4 and all(0 <= b <= 0xFFFF for b in bands)

    src = "cn_cninfo_disclosures" if (raw_key or "").startswith("cninfo") else "us_sec_8k"
    acc = fda._extract_canonical_accession_id(
        src, raw_key, "ev|0", ticker="AAPL", pub_ts_ns=TS_2022_NS, form="8-K", headline=hl
    )
    assert isinstance(acc, str) and len(acc) > 0

    civ_us = fda._infer_source_civil_date_iso(TS_2020_NS, "US")
    civ_cn = fda._infer_source_civil_date_iso(TS_2020_NS - 8 * 3600 * 1_000_000_000, "CN")
    assert civ_us == "2020-01-01" and civ_cn == "2020-01-01"

    evs = [
        CausalNewsEventV15(
            event_id="us_sec_8k|0",
            source="us_sec_8k",
            market="US",
            ticker="AAPL",
            asset_uid=101,
            pub_ts_ns=TS_2022_NS,
            arrival_ts_ns=None,
            precision=TimestampPrecision.SECOND,
            headline="SEC 8-K merger announcement beat",
            is_filing=True,
            accession_id=acc,
        ),
        CausalNewsEventV15(
            event_id="us_sec_8k|1",
            source="us_sec_8k",
            market="US",
            ticker="AAPL",
            asset_uid=101,
            pub_ts_ns=TS_2022_NS + 60_000_000_000,
            arrival_ts_ns=None,
            precision=TimestampPrecision.SECOND,
            headline="SEC 8-K merger announcement beat",
            is_filing=True,
            accession_id=acc,
        ),
    ]
    kept, acc_d, _, _, _, lineage = fda._run_fast_exact_v15_causal_filter(evs, track_lineage=True)
    assert len(kept) == 1 and acc_d["n_dedup_with_lineage"] == 1
    summary = fda._summarize_dedup_lineage_compact(lineage)
    assert summary["n_parent_events"] == 1 and summary["n_discarded_child_events"] == 1


def _build_synthetic_mini_v14_store(v14_root: Path) -> dict[str, dict[int, int]]:
    """Build a tiny, valid synthetic V14 store (US, CN, CRYPTO) with stale-close transitions."""
    uid_maps: dict[str, dict[int, int]] = {}
    base_day = 18_500  # ~2020-08-26 (strictly pre-2024)
    n_sessions = 12
    for mkt_idx, market in enumerate(("US", "CN", "CRYPTO")):
        mod_dir = v14_root / "store" / market / "modern"
        cdir = mod_dir / "chunk_000"
        cdir.mkdir(parents=True, exist_ok=True)
        grid_dir = v14_root / "grid" / market
        grid_dir.mkdir(parents=True, exist_ok=True)
        tickers = [f"{market}_A0", f"{market}_A1", f"{market}_A2"]
        (grid_dir / "tickers.json").write_text(json.dumps(tickers), encoding="utf-8")
        uid_maps[market] = {i: (mkt_idx + 1) * 1000 + i + 1 for i in range(3)}

        day_ints = np.arange(base_day, base_day + n_sessions, dtype=np.int64)
        aids_list: list[int] = []
        tv_list: list[bool] = []
        yr_list: list[list[float]] = []
        pr_list: list[float] = []
        hm_bcast = np.ones((n_sessions, 4), dtype=np.bool_)
        sessions_meta: list[list[int]] = []
        cursor = 0
        for s_i in range(n_sessions):
            # Asset 0 trades daily; Asset 1 stops after s_i==4 (stale transition at s_i==4);
            # Asset 2 has an interior gap at s_i==5 and returns at s_i==7.
            active_assets = [0]
            if s_i <= 4:
                active_assets.append(1)
            if s_i != 5 and s_i != 6:
                active_assets.append(2)
            r0 = cursor
            for a_id in active_assets:
                aids_list.append(a_id)
                tv_list.append(True)
                yr_list.append([0.01 * (a_id + 1), -0.005, 0.002, 0.004])
                pr_list.append(100.0 + s_i + a_id)
                cursor += 1
            sessions_meta.append([0, r0, cursor, int(day_ints[s_i])])

        np.save(cdir / "day_int.npy", day_ints)
        np.save(cdir / "asset_ids.npy", np.asarray(aids_list, dtype=np.int64))
        np.save(cdir / "target_valid_mask.npy", np.asarray(tv_list, dtype=np.bool_))
        np.save(cdir / "target_returns.npy", np.asarray(yr_list, dtype=np.float32))
        np.save(cdir / "price_raw.npy", np.asarray(pr_list, dtype=np.float32))
        np.save(cdir / "horizon_mask__bcast.npy", hm_bcast)

        keys_meta = {
            "asset_ids": {"dtype": "int64", "trailing_shape": [], "kind": "per_row"},
            "target_valid_mask": {
                "dtype": "bool",
                "trailing_shape": [],
                "kind": "per_row",
                "width": 1,
                "support": [0],
            },
            "target_returns": {"dtype": "float32", "trailing_shape": [4], "kind": "per_row"},
            "price_raw": {"dtype": "float32", "trailing_shape": [], "kind": "per_row"},
            "horizon_mask": {
                "dtype": "bool",
                "trailing_shape": [4],
                "kind": "session_bcast",
                "width": 4,
                "support": "all",
                "broadcast_cols": [0, 1, 2, 3],
                "bcast_file": "horizon_mask__bcast.npy",
            },
        }
        manifest = {
            "sessions": sessions_meta,
            "chunks": [{"dir": "chunk_000", "keys": keys_meta}],
            "meta": {"splits_meta": {"n_equity_tickers": 3}},
        }
        (mod_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return uid_maps


def test_cov_fda_synthetic_mini_store_chunks_stale_closes_roundtrip_and_reverify(
    tmp_path: Path,
) -> None:
    """Zero-mock CPU cov lift for ``full_dataset_streaming_auditor.py`` store & overlay paths."""
    state_root = tmp_path / "state"
    v14_root = state_root / "dataset_v14_complete"
    ov_root = tmp_path / "overlay"
    ov_root.mkdir(parents=True, exist_ok=True)
    uid_maps = _build_synthetic_mini_v14_store(v14_root)

    # 1. _audit_single_store_chunk with __bcast.npy + structural schema check
    us_mod = v14_root / "store" / "US" / "modern"
    us_man = json.loads((us_mod / "manifest.json").read_text(encoding="utf-8"))
    us_sess = np.asarray(us_man["sessions"], dtype=np.int64).reshape(-1, 4)
    cmeta = us_man["chunks"][0]
    ref_struct = {
        k: (
            str(v.get("dtype", "")),
            tuple(int(x) for x in v.get("trailing_shape", [])),
            str(v.get("kind", "")),
        )
        for k, v in cmeta["keys"].items()
    }
    ref_sup = {k: v.get("support") for k, v in cmeta["keys"].items()}
    chunk_rep = fda._audit_single_store_chunk(
        us_mod, 0, cmeta, us_sess, ref_struct, ref_sup, slice_rows=8
    )
    assert chunk_rep["mode_a_pre2024_clean"] is True
    assert chunk_rep["nan_count"] == 0 and chunk_rep["inf_count"] == 0
    assert "horizon_mask" in chunk_rep["bcast_decoded_keys"]

    # 2. _scan_modern_store_stale_closes + _build_quarantine_mask_table + roundtrip reader
    scans_and_maps: list[tuple[dict[str, Any], dict[int, int]]] = []
    for mkt in ("US", "CN", "CRYPTO"):
        scan = fda._scan_modern_store_stale_closes(
            v14_root,
            mkt,
            exit_margin_sessions=2,
            collect_transitions=True,
            collect_causal_episodes=True,
        )
        assert scan["total_stale_transitions"] >= 2
        scans_and_maps.append((scan, uid_maps[mkt]))

    mask_tbl = fda._build_quarantine_mask_table(scans_and_maps)
    mask_pq = ov_root / "stale_close_quarantine_mask.parquet"
    pq.write_table(mask_tbl, mask_pq)

    # Persist matching asset_uid_master_map.parquet for permanent-UID join
    mm_rows: list[dict[str, Any]] = []
    for mkt, univ in (
        ("US", "US_2000_MODERN"),
        ("CN", "CN_2000_MODERN"),
        ("CRYPTO", "CRYPTO_PRE2024"),
    ):
        for lid, uid_v in uid_maps[mkt].items():
            mm_rows.append({"universe": univ, "legacy_asset_id": lid, "asset_uid": uid_v})
    mm_pq = ov_root / "asset_uid_master_map.parquet"
    pq.write_table(pa.Table.from_pylist(mm_rows), mm_pq)

    rt_before = fda.audit_stale_close_overlay_roundtrip_reader(
        v14_root,
        "US",
        mask_pq,
        uid_by_legacy_id=uid_maps["US"],
        apply_overlay=False,
        exit_margin_sessions=2,
    )
    rt_after = fda.audit_stale_close_overlay_roundtrip_reader(
        v14_root, "US", mask_pq, master_map_path=mm_pq, apply_overlay=True, exit_margin_sessions=2
    )
    assert rt_before["n_total_stale_transitions"] >= 2
    assert rt_after["n_total_stale_transitions"] == 0
    assert rt_after["n_excess_quarantine_tradable_cells"] == 0

    # 3. reverify_stale_close_mask_on_disk across US + CN + CRYPTO
    cfg = fda.FullDatasetAuditConfig(
        state_root=state_root,
        overlay_root=ov_root,
        exit_margin_sessions=2,
    )
    reverify = fda.reverify_stale_close_mask_on_disk(
        cfg,
        delist_audit={
            "us_modern": {
                "named_witnesses": [{"ticker": "US_A1", "last_traded_session_idx": 4}],
            },
            "cn_modern_summary": {},
            "crypto_modern_summary": {},
        },
        mask_pq_path=mask_pq,
        master_map_path=mm_pq,
    )
    assert reverify["reader_roundtrip_verified_from_persisted_parquet"] is True
    assert reverify["us_modern"]["n_stale_transitions_after"] == 0

    # 4. _audit_directory_tree + _scan_col_bounds_with_missing_rg_fallback (non-ISO month strings)
    tree_dir = tmp_path / "mini_tree"
    sub_a = tree_dir / "prices"
    sub_a.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"date": ["2023-01-03", "2024-02-01"], "val": [1.0, 2.0]}),
        sub_a / "dated_mixed.parquet",
    )
    pq.write_table(
        pa.table({"date": ["Apr 01, 2023", "May 02, 2023"], "val": [1.0, 2.0]}),
        sub_a / "month_names.parquet",
    )
    pq.write_table(pa.table({"ticker": ["AAA", "BBB"], "sector": [1, 2]}), sub_a / "static.parquet")
    (tree_dir / "manifest.json").write_text("{}", encoding="utf-8")

    rep_a = fda._audit_directory_tree(tree_dir, state_root, is_mode_b=False)
    assert rep_a["exists"] is True and rep_a["n_parquets_total"] == 3
    assert len(rep_a["raw_files_with_dates_ge_2024_requiring_mode_a_seal"]) == 1
    rep_b = fda._audit_directory_tree(tree_dir, state_root, is_mode_b=True)
    assert "raw_files_with_dates_ge_2024_requiring_mode_a_seal" not in rep_b
    rep_miss = fda._audit_directory_tree(tmp_path / "does_not_exist", state_root)
    assert rep_miss["exists"] is False


def test_cov_fda_eastmoney_cn_audit_and_gate_qm3_v15_csr(tmp_path: Path) -> None:
    """Cov lift: ``audit_all_eastmoney_cn_parquets`` + ``_evaluate_gate_qm3_on_v15_csr``."""
    sr = tmp_path / "state_em"
    pit_dir = sr / "external_v14" / "cn_pit_carry"
    pit_dir.mkdir(parents=True, exist_ok=True)
    san_dir = sr / "v15_clean_data_layer" / "modeA_pre2024" / "cn_eastmoney_sanitized"
    san_dir.mkdir(parents=True, exist_ok=True)

    # Create valid minimal Eastmoney PIT-carry tables with 1 denylisted lookahead column each
    div_df = pd.DataFrame(
        {
            "SECURITY_CODE": ["000001", "000002"],
            "NOTICE_DATE": ["2023-03-10", "2023-04-12"],
            "PLAN_NOTICE_DATE": ["2023-03-10", "2023-04-12"],
            "EX_DIVIDEND_DATE": ["2023-06-01", "2023-07-01"],
            "PRETAX_BONUS_RMB": [1.5, 2.0],
        }
    )
    buy_df = pd.DataFrame(
        {
            "SECURITY_CODE": ["000001", "000002"],
            "NOTICEDATE": ["2023-02-01", "2023-05-01"],
            "DIM_DATE": ["2023-02-01", "2023-05-01"],
            "REPURCHASE_PROGRESS": ["COMPLETED", "IN_PROGRESS"],
            "REPURNUM": [1000.0, 2000.0],
        }
    )
    cap_df = pd.DataFrame(
        {
            "SECURITY_CODE": ["000001", "000002"],
            "NOTICE_DATE": ["2023-01-15", "2023-06-15"],
            "TOTAL_SHARES": [1e8, 2e8],
            "FREE_SHARES": [5e7, 1e8],
        }
    )
    pq.write_table(pa.Table.from_pandas(div_df), pit_dir / "em_cn_dividends.parquet")
    pq.write_table(pa.Table.from_pandas(buy_df), pit_dir / "em_cn_buybacks.parquet")
    pq.write_table(pa.Table.from_pandas(cap_df), pit_dir / "em_cn_share_capital.parquet")

    # Materialized sanitized parquets
    for _kind, fname, extra_col in (
        ("dividends", "em_cn_dividends_clean.parquet", "NOTICE_DATE"),
        ("buybacks", "em_cn_buybacks_clean.parquet", "NOTICEDATE"),
        ("buybacks_outcome", "em_cn_buybacks_outcome_clean.parquet", "UPDATEDATE"),
        ("share_capital", "em_cn_share_capital_clean.parquet", "NOTICE_DATE"),
    ):
        sdf = pd.DataFrame(
            {
                "SECURITY_CODE": ["000001", "000002"],
                extra_col: ["2023-03-10", "2023-04-12"],
                "announcement_date": ["2023-03-10", "2023-04-12"],
                "avail_date": ["2023-03-11", "2023-04-13"],
            }
        )
        pq.write_table(pa.Table.from_pandas(sdf), san_dir / fname)

    cfg = fda.FullDatasetAuditConfig(state_root=sr, overlay_root=tmp_path / "ov")
    em_rep = fda.audit_all_eastmoney_cn_parquets(cfg)
    assert em_rep["n_core_pit_carry_tables_audited"] == 3
    assert em_rep["all_required_sanitized_tables_present"] is True
    assert em_rep["total_surviving_forbidden_columns"] == 0
    assert em_rep["total_notice_date_ordering_violations"] == 0

    # Gate_QM_3 evaluation on synthetic 24-channel V15 dual-mask CSR
    rng = np.random.default_rng(77)
    n_ch = len(QUANTMIND_V2_FEATURE_NAMES)
    n_rows = 160
    raw_feats = rng.normal(0.0, 1.5, size=(n_rows, n_ch)).astype(np.float32)
    dual_mask = np.ones((n_rows, 2), dtype=np.int8)
    dual_mask[::5, 0] = 0
    sess_epochs = np.array(
        [
            int(dt.datetime(2005, 6, 1, tzinfo=dt.UTC).timestamp()),
            int(dt.datetime(2015, 6, 1, tzinfo=dt.UTC).timestamp()),
            int(dt.datetime(2022, 6, 1, tzinfo=dt.UTC).timestamp()),
        ],
        dtype=np.int64,
    )
    sess_idx = np.arange(n_rows, dtype=np.int64) % 3
    scaler = fit_quantmind_v15_asinh_scaler(raw_feats, dual_mask)
    qm3 = fda._evaluate_gate_qm3_on_v15_csr(
        raw_feats, dual_mask, sess_idx, sess_epochs, scaler, slice_rows=64
    )
    assert "full_span" in qm3 and "by_era" in qm3
    assert qm3["full_span"]["n_rows"] == n_rows


# ===========================================================================
# 6. sota_decision_models.py Whitened Factor Backward, OW-QP & Trade Guards
# ===========================================================================


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    mode=st.sampled_from(["f_zero", "r1_diag", "full_qr_nondiag", "rank_def", "k0"]),
    enforce_neutrality=st.booleans(),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_prop_sdm_exact_whitened_factor_solve_backward_all_branches(
    mode: str, enforce_neutrality: bool, seed: int
) -> None:
    """Cov lift: ``_ExactWhitenedFactorSolveFn.backward`` across all rank/QR/neutrality paths."""
    gen = torch.Generator().manual_seed(seed)
    n_assets, h_len = 5, 2
    a_raw = torch.randn((n_assets, h_len, h_len), generator=gen, dtype=torch.float64) * 0.2
    a_spd = (
        torch.matmul(a_raw, a_raw.transpose(-1, -2))
        + torch.eye(h_len, dtype=torch.float64).unsqueeze(0) * 1.5
    ).requires_grad_(True)
    rhs = torch.randn((n_assets, h_len), generator=gen, dtype=torch.float64).requires_grad_(True)

    if mode == "k0":
        fb = torch.zeros((n_assets, 0), dtype=torch.float64, requires_grad=True)
        ff = torch.zeros((0, 0), dtype=torch.float64, requires_grad=True)
    elif mode == "r1_diag":
        fb = torch.randn((n_assets, 1), generator=gen, dtype=torch.float64).requires_grad_(True)
        ff = torch.tensor([[0.5]], dtype=torch.float64, requires_grad=True)
    elif mode == "f_zero":
        fb = torch.randn((n_assets, 2), generator=gen, dtype=torch.float64).requires_grad_(True)
        ff = torch.zeros((2, 2), dtype=torch.float64, requires_grad=True)
    elif mode == "rank_def":
        fb = torch.randn((n_assets, 3), generator=gen, dtype=torch.float64).requires_grad_(True)
        v_col = torch.tensor([[1.0], [0.5], [-0.25]], dtype=torch.float64)
        ff = (v_col @ v_col.T).requires_grad_(True)
    else:
        fb = torch.randn((n_assets, 2), generator=gen, dtype=torch.float64).requires_grad_(True)
        ff_r = torch.randn((2, 2), generator=gen, dtype=torch.float64)
        ff = (ff_r @ ff_r.T + 0.5 * torch.eye(2, dtype=torch.float64)).requires_grad_(True)

    w_hn = sdm._ExactWhitenedFactorSolveFn.apply(a_spd, rhs, fb, ff, 0.75, enforce_neutrality)
    assert w_hn.shape == (h_len, n_assets) and bool(torch.isfinite(w_hn).all().item())
    if enforce_neutrality:
        assert float(w_hn.sum(dim=-1).abs().max().item()) < 1e-10
    cot = torch.randn((h_len, n_assets), generator=gen, dtype=torch.float64)
    (w_hn * cot).sum().backward()
    assert a_spd.grad is not None and bool(torch.isfinite(a_spd.grad).all().item())
    assert rhs.grad is not None and bool(torch.isfinite(rhs.grad).all().item())
    assert fb.grad is not None and bool(torch.isfinite(fb.grad).all().item())
    assert ff.grad is not None and bool(torch.isfinite(ff.grad).all().item())

    # NaN upstream cotangent must propagate NaN cleanly (P1-B5-14B)
    a2 = a_spd.detach().clone().requires_grad_(True)
    r2 = rhs.detach().clone().requires_grad_(True)
    w2 = sdm._ExactWhitenedFactorSolveFn.apply(
        a2, r2, fb.detach(), ff.detach(), 0.75, enforce_neutrality
    )
    bad_cot = torch.full_like(w2, float("nan"))
    w2.backward(bad_cot)
    assert r2.grad is not None and bool(torch.isnan(r2.grad).all().item())


def test_cov_sdm_polish_ow_qp_blocking_linesearch_and_validate_executable_trades() -> None:
    """CPU cov lift: ``_polish_ow_qp_collapsed_single`` blocking line search & trade validation."""
    h_len, n_assets = 3, 4
    dim = h_len * n_assets
    q_mat = torch.eye(dim, dtype=torch.float64) * 2.0
    # Strong positive gradient driving candidate beyond box + tail + gross_cap bounds!
    r_vec = torch.tensor(
        [10.0, -8.0, 6.0, -4.0, 9.0, -7.0, 5.0, -3.0, 8.0, -6.0, 4.0, -2.0], dtype=torch.float64
    )
    lo = torch.full((h_len, n_assets), -0.30, dtype=torch.float64)
    hi = torch.full((h_len, n_assets), 0.30, dtype=torch.float64)
    tl = torch.full((h_len - 1, n_assets), -0.05, dtype=torch.float64)
    th = torch.full((h_len - 1, n_assets), 0.05, dtype=torch.float64)
    tl[0, 2] = 0.0
    th[0, 2] = 0.0  # Mandatory hold-equality chain
    x_init = torch.zeros((h_len, n_assets), dtype=torch.float64)

    x_pol = sdm._polish_ow_qp_collapsed_single(
        q_mat,
        r_vec,
        lo,
        hi,
        x_init,
        market_neutral=True,
        gross_cap=0.50,
        tl_bi=tl,
        th_bi=th,
        r_scale_bi=1.0,
        max_rounds=8,
    )
    assert x_pol.shape == (h_len, n_assets) and bool(torch.isfinite(x_pol).all().item())
    assert float(x_pol.abs().sum(dim=-1).max().item()) <= 0.50 + 1e-9

    # validate_executable_trade_quantities across US, CN (main/star/st/chinext + halted), Crypto
    ledger = sdm.CNTPlusOneLotLedger(
        qty_total_micro=500 * 1_000_000, locked_buy_today_micro=100 * 1_000_000
    )
    res_ok = sdm.validate_executable_trade_quantities(
        np.array([0.05, -0.004, 0.03, 0.0], dtype=np.float64),
        nav=1_000_000.0,
        prices=np.array([100.0, 20.0, 50000.0, 10.0], dtype=np.float64),
        asset_markets=[MarketId.US_EQ, MarketId.CN_A, MarketId.CRYPTO_24X7, MarketId.CN_A],
        session_date=dt.date(2023, 9, 1),
        cn_ledgers=[None, ledger, None, ledger],
        cn_boards=[None, "main", None, "star"],
        cn_prev_close_prices=[100.0, 20.0, 50000.0, 10.0],
        halted_mask=[False, False, False, True],
        strict=False,
    )
    assert res_ok.all_valid is True

    # Non-strict violation: selling halted asset or exceeding CN T+1 settled shares
    res_bad = sdm.validate_executable_trade_quantities(
        np.array([0.0, -0.50, 0.0, 0.05], dtype=np.float64),
        nav=1_000_000.0,
        prices=np.array([100.0, 20.0, 50000.0, 10.0], dtype=np.float64),
        asset_markets=[MarketId.US_EQ, MarketId.CN_A, MarketId.CRYPTO_24X7, MarketId.CN_A],
        session_date=dt.date(2023, 9, 1),
        cn_ledgers=[None, ledger, None, ledger],
        cn_boards=[None, "main", None, "st"],
        cn_prev_close_prices=[100.0, 20.0, 50000.0, 10.0],
        halted_mask=[False, False, False, True],
        strict=False,
    )
    assert res_bad.all_valid is False
    with pytest.raises(ValueError, match="HALTED|T\\+1|EXECUTABLE|VIOLATION|halted|sell"):
        sdm.validate_executable_trade_quantities(
            np.array([0.05], dtype=np.float64),
            nav=1_000_000.0,
            prices=np.array([10.0], dtype=np.float64),
            asset_markets=[MarketId.CN_A],
            halted_mask=[True],
            strict=True,
        )


# ===========================================================================
# 7. selective_conformal.py Coverage Lift
# ===========================================================================


@settings(derandomize=True, database=None, deadline=None, max_examples=20)
@given(
    n_total=st.integers(min_value=5, max_value=80),
    err_frac=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    delta=st.sampled_from([0.1, 0.05, 1e-6, 1e-310]),
    method=st.sampled_from(["hoeffding", "empirical_bernstein"]),
)
def test_prop_selective_conformal_clopper_pearson_and_coverage_pvalues(
    n_total: int, err_frac: float, delta: float, method: str
) -> None:
    """CPU cov lift: ``clopper_pearson_ucb`` (normal + subnormal), decimal/log coverage p-values."""
    n_err = int(round(n_total * err_frac))
    ucb = sc.clopper_pearson_ucb(n_err, n_total, delta=delta)
    assert 0.0 <= ucb <= 1.0
    if n_err == n_total:
        assert ucb == 1.0
    assert sc.clopper_pearson_ucb(0, n_total, delta=delta) <= ucb + 1e-15

    b_sel = np.array([0.9, 0.85, 0.95, 0.8, 0.92, 0.88], dtype=np.float64)
    b_row = np.ones(6, dtype=np.float64)
    p_dec = sc._coverage_lower_bound_pvalue_decimal(b_sel, b_row, 0.5, method)
    assert Decimal(0) <= p_dec <= Decimal(1)
    log_p = sc._coverage_lower_bound_log_pvalue(b_sel, b_row, 0.5, method)
    assert log_p <= 0.0
    # Gap <= 0 -> p == 1.0, log_p == 0.0
    assert sc._coverage_lower_bound_pvalue_decimal(b_sel, b_row, 0.99, method) == Decimal(1)
    assert sc._coverage_lower_bound_log_pvalue(b_sel, b_row, 0.99, method) == 0.0
    # Insufficient blocks -> p == 1.0
    assert sc._coverage_lower_bound_pvalue_decimal(
        b_sel[:1], b_row[:1], 0.5, "empirical_bernstein"
    ) == Decimal(1)

    b_means = np.array([0.01, 0.02, 0.015, 0.03, 0.005, 0.025], dtype=np.float64)
    lp_eb = sc._empirical_bernstein_log_pvalue(b_means, alpha=0.20)
    lp_hf = sc._hoeffding_log_pvalue(b_means, alpha=0.20)
    assert lp_eb <= 0.0 and lp_hf <= 0.0
    assert Decimal(0) <= sc._decimal_exp_from_log(lp_eb) <= Decimal(1)
    assert sc._decimal_exp_from_log(float("-inf")) == Decimal(0)
    assert sc._decimal_exp_from_log(0.5) == Decimal(1)

    with pytest.raises(ValueError, match="Invalid counts"):
        sc.clopper_pearson_ucb(-1, 5, delta=0.05)
    with pytest.raises(ValueError, match="delta must be finite"):
        sc.clopper_pearson_ucb(1, 5, delta=1.0)
    with pytest.raises(ValueError, match="Unsupported bound method"):
        sc._coverage_lower_bound_pvalue_decimal(b_sel, b_row, 0.5, "unknown_method")


@settings(derandomize=True, database=None, deadline=None, max_examples=18)
@given(
    raw_p_list=st.lists(
        st.floats(min_value=1e-6, max_value=0.5, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=8,
    ),
    fwer_method=st.sampled_from(["holm", "bonferroni", "fixed_sequence"]),
    delta=st.floats(min_value=0.01, max_value=0.25, allow_nan=False, allow_infinity=False),
)
def test_prop_selective_conformal_fwer_holm_bonferroni_and_fixed_sequence(
    raw_p_list: list[float], fwer_method: str, delta: float
) -> None:
    """CPU cov lift: ``_holm_bonferroni_adjust`` and ``_apply_fwer`` (all 3 FWER methods)."""
    raw_p = np.asarray(raw_p_list, dtype=np.float64)
    grid = np.linspace(0.1, 0.9, raw_p.size, dtype=np.float64)
    adj_h = sc._holm_bonferroni_adjust(raw_p)
    assert adj_h.shape == raw_p.shape
    assert bool(np.all((adj_h >= raw_p - 1e-15) & (adj_h <= 1.0)))
    assert sc._holm_bonferroni_adjust(np.empty(0, dtype=np.float64)).size == 0

    adj, rej = sc._apply_fwer(raw_p, grid, fwer_method=fwer_method, delta=delta)
    assert adj.shape == raw_p.shape and rej.shape == raw_p.shape
    assert bool(np.all((adj >= 0.0) & (adj <= 1.0)))
    if fwer_method == "bonferroni":
        assert bool(np.allclose(adj, np.minimum(1.0, raw_p * raw_p.size)))


# ===========================================================================
# 8. regime_killswitch_ttt.py Coverage Lift
# ===========================================================================


@settings(derandomize=True, database=None, deadline=None, max_examples=16)
@given(
    cap=st.sampled_from([0.0, 0.25, 0.5, 1.0]),
    scale_exp=st.sampled_from([-50, 0, 50, 305]),
    use_tensor=st.booleans(),
)
def test_prop_killswitch_apply_exposure_cap_and_wwz26_bounds(
    cap: float, scale_exp: int, use_tensor: bool
) -> None:
    """Cov lift: ``apply_exposure_cap`` extreme scales/policies & ``_wwz26_log_e_and_display``."""
    base_dec = rkt.RegimeShiftKillSwitch().step(decision_ts_ns=TS_2022_NS)
    dec = dataclasses.replace(base_dec, gross_exposure_cap=cap)
    sc_v = 10.0**scale_exp
    w_np = np.array([sc_v, -sc_v, 0.5 * sc_v], dtype=np.float64)
    w_in: np.ndarray | Tensor = torch.tensor(w_np, dtype=torch.float64) if use_tensor else w_np
    w_out = rkt.apply_exposure_cap(w_in, dec)
    gross = math.fsum(abs(float(x)) for x in (w_out.tolist() if use_tensor else w_out.tolist()))
    assert gross <= cap + 1e-12

    # Non-finite weights: raise vs abstain
    w_nan: np.ndarray | Tensor = (
        torch.tensor([float("nan"), 0.2], dtype=torch.float32)
        if use_tensor
        else np.array([float("nan"), 0.2], dtype=np.float64)
    )
    with pytest.raises(ValueError, match="NON_FINITE_PORTFOLIO_WEIGHTS"):
        rkt.apply_exposure_cap(w_nan, dec, nonfinite_policy="raise")
    w_abs = rkt.apply_exposure_cap(w_nan, dec, nonfinite_policy="abstain")
    assert all(float(x) == 0.0 for x in w_abs.tolist())

    # Empty array/tensor & invalid policy
    w_emp: np.ndarray | Tensor = (
        torch.empty((0,), dtype=torch.float32) if use_tensor else np.empty((0,), dtype=np.float64)
    )
    assert len(rkt.apply_exposure_cap(w_emp, dec)) == 0
    with pytest.raises(ValueError, match="nonfinite_policy must be"):
        rkt.apply_exposure_cap(w_in, dec, nonfinite_policy="ignore")  # runtime check

    log_e, disp = rkt._wwz26_log_e_and_display(
        loss=0.12, var_loss=0.05, es_loss=0.10, p_tail=0.05, gamma=0.5
    )
    assert math.isfinite(log_e) and math.isfinite(disp) and disp > 0.0


def test_cov_killswitch_quarantine_drain_rollback_and_moe_extra_state() -> None:
    """CPU cov lift: quarantine drain (internal + external conflict), rollback & MoE extra_state."""
    ks_q = rkt.RegimeShiftKillSwitch(
        rkt.KillSwitchConfig(
            conformal_session_market_id=MarketId.CRYPTO_24X7,
            data_mode=DataMode.MODE_A_PRE2024,
            nonfinite_policy="abstain",
        )
    )
    dec_id, _, _, _ = ks_q.decide_conformal(0.9, decision_ts_ns=TS_2022_NS)
    t_mat = TS_2022_NS + 2 * DAY_NS
    ks_q.deliver_conformal_outcome(
        decision_id=dec_id, matured_ts_ns=t_mat, loss=float("nan"), current_ts_ns=t_mat
    )
    # External outcome followed by duplicate external_decision_id conflict with NaN
    ks_q.step(
        decision_ts_ns=t_mat + 60_000_000_000,
        conformal_loss=0.2,
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_external_decision_id="ext_1",
        conformal_session_id=20000,
    )
    ks_q.step(
        decision_ts_ns=t_mat + 120_000_000_000,
        conformal_loss=float("nan"),
        conformal_selected=True,
        conformal_include_prob=1.0,
        conformal_external_decision_id="ext_1",
        conformal_session_id=20000,
    )

    # MoE _parse_extra_state fail-closed validation paths
    moe = rkt.OrthogonalRegimeMoERouter(
        rkt.OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8, top_k=2)
    )
    with pytest.raises(ValueError, match="Unsupported OrthogonalRegimeMoERouter extra_state"):
        moe._parse_extra_state({"format_version": 99})
    with pytest.raises(ValueError, match="Corrupted OrthogonalRegimeMoERouter extra_state"):
        moe._parse_extra_state(
            {"format_version": 1, "partition_bias_history": [], "partition_session_records": []}
        )
    with pytest.raises(ValueError, match="NON_MONOTONIC_BIAS_SNAPSHOT_TIMESTAMP"):
        moe._parse_extra_state(
            {
                "format_version": 1,
                "partition_bias_history": {
                    17: [
                        {
                            "as_of_ts_ns": TS_2022_NS,
                            "completed_session_id": 1,
                            "bias": [0.0] * moe.n_experts,
                            "past_loads": [1.0 / moe.n_experts] * moe.n_experts,
                        },
                        {
                            "as_of_ts_ns": TS_2022_NS,
                            "completed_session_id": 2,
                            "bias": [0.0] * moe.n_experts,
                            "past_loads": [1.0 / moe.n_experts] * moe.n_experts,
                        },
                    ]
                },
                "partition_session_records": [],
            }
        )


# ===========================================================================
# 9. adapter_registry.py Coverage Lift
# ===========================================================================


@dataclasses.dataclass
class _DummyStateDC:
    tag: str
    tensor_val: Tensor


class _DummyEnum(enum.Enum):
    ALPHA = "alpha"


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    seed=st.integers(min_value=1, max_value=5000),
    n_assets=st.integers(min_value=3, max_value=5),
)
def test_prop_adapter_registry_digest_clone_restore_panel_slice_and_unpack(
    seed: int, n_assets: int
) -> None:
    """CPU cov lift: ``_state_content_digest``, clone/restore, ``_slice_panel_tree``, unpack."""
    gen = torch.Generator().manual_seed(seed)
    t_a = torch.randn((1, 2, n_assets, 6), generator=gen, dtype=torch.float32)
    rich_obj: dict[str, Any] = {
        "flt": 1.25,
        "str": "hello",
        "bytes": b"xyz",
        "enum": _DummyEnum.ALPHA,
        "tensor": t_a,
        "tuple": (1, 2),
        "list": [t_a.clone()],
        "deque": deque([1, 2]),
        "set": {1, 2},
        "frozenset": frozenset({"a", "b"}),
        "dc": _DummyStateDC(tag="k", tensor_val=t_a.clone()),
        "custom": SimpleNamespace(x=3),
    }
    d1 = ar._state_content_digest(rich_obj)
    d2 = ar._state_content_digest(rich_obj)
    assert len(d1) == 32 and d1 == d2

    mutated, saved = ar._clone_mutable_state_val(rich_obj, set(), {})
    assert isinstance(mutated, bool)
    restored = ar._restore_mutable_state_val(saved, {})
    assert isinstance(restored, dict) and torch.equal(restored["tensor"], t_a)

    # _slice_panel_tree (unambiguous N!=T AND PanelAlignedKwarg when N==T) & _unpack_backbone_output
    col_idx = torch.tensor([0, n_assets - 1], dtype=torch.int64)
    sliced = ar._slice_panel_tree(
        {"feat": t_a, "plain": 7}, col_idx, b=1, t=2, n=n_assets, orig_ndim=4
    )
    assert sliced["feat"].shape == (1, 2, 2, 6) and sliced["plain"] == 7

    t_ambig = torch.randn((1, 2, 2, 4), generator=gen, dtype=torch.float32)
    with pytest.raises(ValueError, match="AMBIGUOUS ASSET KWARG LAYOUT"):
        ar._slice_panel_tree(
            {"feat": t_ambig}, torch.tensor([0], dtype=torch.int64), b=1, t=2, n=2, orig_ndim=4
        )
    sliced_pak = ar._slice_panel_tree(
        {"feat": ar.PanelAlignedKwarg(t_ambig)},
        torch.tensor([0], dtype=torch.int64),
        b=1,
        t=2,
        n=2,
        orig_ndim=4,
    )
    assert sliced_pak["feat"].shape == (1, 2, 1, 4)

    h_raw = torch.randn((1, 2, n_assets, 8), generator=gen, dtype=torch.float32)
    unp_t, extra_t, _st_t = ar._unpack_backbone_output((h_raw, {"s": 1}), hidden_dim=8)
    assert torch.equal(unp_t, h_raw) and extra_t == ({"s": 1},)
    unp_d, _, st_d = ar._unpack_backbone_output(
        {"final_hidden": h_raw, "state": {"s": 1}}, hidden_dim=8
    )
    assert torch.equal(unp_d, h_raw) and st_d == {"s": 1}


# ===========================================================================
# 10. blackwell_fp32_profile.py Coverage Lift
# ===========================================================================


@settings(derandomize=True, database=None, deadline=None, max_examples=12)
@given(
    target_spec=st.sampled_from(
        [
            ("NVIDIA H100 80GB HBM3", (9, 0), 80.0, "sm_90"),
            ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", (12, 0), 96.0, "sm_120"),
            ("NVIDIA GB10", (12, 1), 128.0, "sm_121"),
            ("CPU", None, 0.0, "cpu"),
        ]
    ),
    hidden_dim=st.sampled_from([256, 512, 768, 1024, 2048, 3072]),
)
def test_prop_blackwell_fp32_profile_strict_guards_and_targets(
    target_spec: tuple[str, tuple[int, int] | None, float, str], hidden_dim: int
) -> None:
    """CPU cov lift: ``blackwell_fp32_profile.py`` target detection, strict guards, VRAM plans."""
    dev_name, cc, vram, expected_t = target_spec
    det_target, det_meta = bfp.detect_hardware_target(
        device_name=dev_name, compute_capability=cc, vram_gb=vram
    )
    assert det_target == expected_t and isinstance(det_meta, dict)
    assert bfp.resolve_d_bucket(hidden_dim).startswith("D")

    # _any_tensor_requires_grad across Tensor, tuple, list, dict, scalar
    t_req = torch.zeros((2,), dtype=torch.float32, requires_grad=True)
    t_no = torch.zeros((2,), dtype=torch.float32, requires_grad=False)
    assert bfp._any_tensor_requires_grad(t_req) is True
    assert bfp._any_tensor_requires_grad({"a": [t_no, (t_req,)]}) is True
    assert bfp._any_tensor_requires_grad({"a": [t_no, "plain"]}) is False

    ctrl = bfp.WideModelActivationAndVRAMController(
        expected_t, device_name=dev_name, compute_capability=cc, vram_gb=vram
    )
    plan = ctrl.plan_runtime(hidden_dim=hidden_dim, market="US")
    assert plan.target == expected_t and plan.precision == "fp32_strict"

    # Strict FP32 guard catches default_dtype=float16 and CPU autocast and restores cleanly
    prev_dt = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            ctrl.assert_strict_fp32_active()
    finally:
        torch.set_default_dtype(prev_dt)
        _restore_ieee_fp32()

    with (
        torch.amp.autocast("cpu", dtype=torch.bfloat16),
        pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"),
    ):
        ctrl.assert_strict_fp32_active()

    # blackwell_precision_context & checkpoint_block execution
    with ctrl.strict_fp32_context():
        y_chk = ctrl.checkpoint_block(lambda x: x * 2.0 + 1.0, t_req, hidden_dim=hidden_dim)
        assert bool(torch.isfinite(y_chk).all().item())
        y_plain = ctrl.checkpoint_block(lambda x: x + 1.0, t_no, enabled=False)
        assert bool(torch.isfinite(y_plain).all().item())


def test_cov_blackwell_fp32_profile_resolve_git_sha_and_precision_snapshot() -> None:
    """Cov lift: ``resolve_git_sha_fast`` ref/packed-refs/detached/gitdir + precision snapshot."""
    saved_env = dict(os.environ)
    try:
        os.environ.pop("MARS_TITAN_GIT_SHA", None)
        os.environ.pop("GIT_COMMIT_SHA", None)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Detached HEAD
            r_det = root / "det"
            (r_det / ".git").mkdir(parents=True)
            (r_det / ".git" / "HEAD").write_text("abcdef0123456789\n", encoding="utf-8")
            assert bfp.resolve_git_sha_fast(r_det) == "abcdef012345"

            # 2. Packed refs
            r_pack = root / "pack"
            (r_pack / ".git").mkdir(parents=True)
            (r_pack / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (r_pack / ".git" / "packed-refs").write_text(
                "# comment\n1122334455667788 refs/heads/main\n", encoding="utf-8"
            )
            assert bfp.resolve_git_sha_fast(r_pack) == "112233445566"

            # 3. Gitdir pointer file (worktree layout)
            r_wt = root / "wt"
            r_wt.mkdir(parents=True)
            (r_wt / ".git").write_text(f"gitdir: {r_det / '.git'}\n", encoding="utf-8")
            assert bfp.resolve_git_sha_fast(r_wt) == "abcdef012345"

            # 4. No .git directory
            r_none = root / "nogit_sub"
            r_none.mkdir(parents=True)
            assert isinstance(bfp.resolve_git_sha_fast(r_none), str)

        # Snapshot/restore precision flags + tf32 rejection check
        snap = bfp._snapshot_torch_precision_flags()
        try:
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            ctrl = bfp.WideModelActivationAndVRAMController("cpu")
            with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
                ctrl.assert_strict_fp32_active()
        finally:
            bfp._restore_torch_precision_flags(snap)
            _restore_ieee_fp32()
    finally:
        _restore_exact_env(saved_env)


# ===========================================================================
# 11. Round-2 Surgical CPU Coverage Lift Across Top Remaining Uncovered Paths
# ===========================================================================


@settings(derandomize=True, database=None, deadline=None, max_examples=6)
@given(
    mode=st.sampled_from(["full_qr", "rank_def", "f_zero", "multiscale"]),
    enforce_neutrality=st.booleans(),
)
def test_prop_sdm_dense_schur_whitened_forward_and_backward_all_modes(
    mode: str, enforce_neutrality: bool
) -> None:
    """Cov lift: dense Schur-whitened ``_ExactWhitenedFactorSolveFn`` fwd+bwd (d_exact > 256)."""
    gen = torch.Generator().manual_seed(42)
    # h_len=16, k_fac=17 -> d_exact = 272 > 256 with dense fb/ff forces the non-dec Schur path!
    n_assets, h_len, k_fac = 20, 16, 17
    a_raw = torch.randn((n_assets, h_len, h_len), generator=gen, dtype=torch.float64) * 0.05
    a_spd = (
        torch.matmul(a_raw, a_raw.transpose(-1, -2))
        + torch.eye(h_len, dtype=torch.float64).unsqueeze(0) * 2.0
    ).requires_grad_(True)
    rhs = torch.randn((n_assets, h_len), generator=gen, dtype=torch.float64).requires_grad_(True)
    fb_base = torch.randn((n_assets, k_fac), generator=gen, dtype=torch.float64)

    if mode == "f_zero":
        fb = fb_base.requires_grad_(True)
        ff = torch.zeros((k_fac, k_fac), dtype=torch.float64, requires_grad=True)
    elif mode == "rank_def":
        fb = fb_base.requires_grad_(True)
        u_low = torch.randn((k_fac, 4), generator=gen, dtype=torch.float64)
        ff = (u_low @ u_low.T).requires_grad_(True)
    elif mode == "multiscale":
        scales = torch.tensor(
            [1e12 if j < 5 else (1.0 if j < 11 else 1e-12) for j in range(k_fac)],
            dtype=torch.float64,
        )
        fb = (fb_base * scales.unsqueeze(0)).requires_grad_(True)
        ff_r = torch.randn((k_fac, k_fac), generator=gen, dtype=torch.float64) * 0.1
        ff = (ff_r @ ff_r.T + torch.eye(k_fac, dtype=torch.float64)).requires_grad_(True)
    else:
        fb = fb_base.requires_grad_(True)
        ff_r = torch.randn((k_fac, k_fac), generator=gen, dtype=torch.float64) * 0.15
        ff = (ff_r @ ff_r.T + torch.eye(k_fac, dtype=torch.float64)).requires_grad_(True)

    w_hn = sdm._ExactWhitenedFactorSolveFn.apply(a_spd, rhs, fb, ff, 0.5, enforce_neutrality)
    assert w_hn.shape == (h_len, n_assets) and bool(torch.isfinite(w_hn).all().item())
    if enforce_neutrality:
        assert float(w_hn.sum(dim=-1).abs().max().item()) < 1e-8
    cot = torch.randn((h_len, n_assets), generator=gen, dtype=torch.float64)
    (w_hn * cot).sum().backward()
    assert a_spd.grad is not None and bool(torch.isfinite(a_spd.grad).all().item())
    assert rhs.grad is not None and bool(torch.isfinite(rhs.grad).all().item())
    assert fb.grad is not None and bool(torch.isfinite(fb.grad).all().item())
    assert ff.grad is not None and bool(torch.isfinite(ff.grad).all().item())

    # Also cover trivial_n1=True path (enforce_neutrality=True, n_assets=1)
    a1 = torch.eye(2, dtype=torch.float64).unsqueeze(0).requires_grad_(True)
    r1 = torch.ones((1, 2), dtype=torch.float64, requires_grad=True)
    fb1 = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
    ff1 = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
    w1 = sdm._ExactWhitenedFactorSolveFn.apply(a1, r1, fb1, ff1, 0.5, True)
    assert float(w1.abs().max().item()) == 0.0
    w1.sum().backward()
    assert r1.grad is not None and float(r1.grad.abs().max().item()) == 0.0


def test_cov_fda_sec_metadata_v15_csr_roundtrip_and_v14_complete_audit(tmp_path: Path) -> None:
    """Cov lift: SEC/exchange metadata, V15 CSR build/persist/read, and full 5-partition v14."""
    sr = tmp_path / "state_full"
    # 1. _load_us_exchange_and_sec_metadata (Dolt CSV + SEC entity_map + items)
    dolt_dir = sr / "external_v13" / "us_delisted" / "raw" / "dolt_stocks"
    dolt_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"act_symbol": ["AAA", "BBB"], "listing_exchange": ["NYSE", "NASDAQ"]}).to_csv(
        dolt_dir / "symbol_sealed.csv", index=False
    )

    sec_dir = sr / "external_v14" / "us_sec_8k"
    sec_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame(
                {
                    "cik": ["0000001001", "0000001002", "0000001003"],
                    "ticker": ["AAA", "CCC", "FUT"],
                    "exchange": ["NYSE", "AMEX", "NYSE"],
                    "valid_from": [
                        dt.date(2010, 1, 1),
                        dt.date(2015, 1, 1),
                        dt.date(2024, 2, 1),
                    ],
                    "valid_to": [
                        dt.date(2025, 1, 1),
                        dt.date(2023, 12, 1),
                        dt.date(2025, 1, 1),
                    ],
                }
            )
        ),
        sec_dir / "entity_map.parquet",
    )
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame(
                {
                    "cik": ["0000001001", "0000001002", "0000001001"],
                    "item_code": ["1.03", "3.01", "2.01"],
                    "event_date": [
                        dt.date(2022, 5, 10),
                        dt.date(2022, 6, 15),
                        dt.date(2024, 3, 1),
                    ],
                    "filing_date": [
                        dt.date(2022, 5, 11),
                        dt.date(2022, 6, 16),
                        dt.date(2024, 3, 2),
                    ],
                    "accepted_at": [
                        pd.Timestamp("2022-05-11T16:30:00Z"),
                        pd.NaT,
                        pd.Timestamp("2024-03-02T14:00:00Z"),
                    ],
                    "knowledge_date": [
                        pd.Timestamp("2022-05-11T16:30:00Z"),
                        pd.NaT,
                        pd.Timestamp("2024-03-02T14:00:00Z"),
                    ],
                    "next_regular_session_open": [
                        pd.Timestamp("2022-05-12T13:30:00Z"),
                        pd.Timestamp("2022-06-17T13:30:00Z"),
                        pd.Timestamp("2024-03-04T13:30:00Z"),
                    ],
                }
            )
        ),
        sec_dir / "items.parquet",
    )
    ex_map, sec_evs = fda._load_us_exchange_and_sec_metadata(sr)
    assert ex_map["AAA"] == "NYSE" and "AAA" in sec_evs and "CCC" in sec_evs
    assert len(sec_evs["AAA"]["1.03"]) == 1 and len(sec_evs["AAA"]["2.01"]) == 0

    # 2. _build_v15_dual_mask_csr_from_events + persist + read_quantmind_v15_dual_mask_csr
    n_sess = 10
    epoch0 = dt.date(1970, 1, 1)
    sess_dates = [dt.date(2022, 6, 1 + k) for k in range(n_sess)]
    sess_epochs = np.array([(d - epoch0).days for d in sess_dates], dtype=np.int64)
    sess_preopen_ns = [
        int(dt.datetime(d.year, d.month, d.day, 12, 0, tzinfo=dt.UTC).timestamp()) * 1_000_000_000
        for d in sess_dates
    ]
    tickers = ["AAA", "BBB"]
    uid_map = {0: 1001, 1: 1002}
    evs_csr = [
        CausalNewsEventV15(
            source="us_sec_8k",
            event_id="us_sec_8k|0",
            headline="AAA beats revenue estimates strongly",
            pub_ts_ns=sess_preopen_ns[1],
            market="US",
            ticker="AAA",
            asset_uid=1001,
            precision=TimestampPrecision.SECOND,
            is_filing=True,
            sentiment_hint=0.75,
        ),
        CausalNewsEventV15(
            source="us_sec_8k",
            event_id="us_sec_8k|1",
            headline="BBB files restructuring notice",
            pub_ts_ns=sess_preopen_ns[3],
            market="US",
            ticker="BBB",
            asset_uid=1002,
            precision=TimestampPrecision.SECOND,
            is_filing=True,
            sentiment_hint=-0.6,
        ),
        CausalNewsEventV15(
            source="macro_feed",
            event_id="macro_feed|2",
            headline="FOMC holds policy rate steady",
            pub_ts_ns=sess_preopen_ns[2],
            market="US",
            ticker=None,
            is_macro=True,
        ),
    ]
    csr_built = fda._build_v15_dual_mask_csr_from_events(
        evs_csr,
        session_epochs=sess_epochs,
        tickers=tickers,
        uid_by_legacy_id=uid_map,
        market="US",
    )
    raw_f = csr_built["features"]
    dm = csr_built["mask"]
    assert raw_f.shape[0] >= 2 and dm.shape == (raw_f.shape[0], 2)
    with pytest.raises(ValueError, match="min_active_obs must be >= 32"):
        fit_quantmind_v15_asinh_scaler(raw_f, dm, min_active_obs=1)
    sc_csr = fit_quantmind_v15_asinh_scaler(raw_f, dm)
    z_f = sc_csr.transform(raw_f, dm)
    csr_pq = tmp_path / "qm_v15_csr.parquet"
    pers = fda._persist_compact_v15_dual_mask_csr_sample(
        csr_pq,
        session_idx=csr_built["session_idx"],
        session_epochs=sess_epochs,
        asset_ids=csr_built["asset_ids"],
        asset_uids=csr_built["asset_uids"],
        raw_feats=raw_f,
        z_feats=z_f,
        dual_mask=dm,
        flood_session_indices={1},
    )
    assert pers["rows"] >= 2 and csr_pq.is_file()
    csr_read = fda.read_quantmind_v15_dual_mask_csr(csr_pq)
    assert csr_read["mask"].shape == dm.shape
    assert csr_read["all_24ch_inactive_z_violations"] == 0

    # 3. audit_v14_complete_172_chunks across all 5 STORE_PARTITIONS + grid/panels/blocks/century
    v14 = sr / "dataset_v14_complete"
    for mkt_p, era_p in fda.STORE_PARTITIONS:
        sdir = v14 / "store" / mkt_p / era_p
        n_part_sess = 6 if (mkt_p, era_p) == ("US", "century") else 1
        writer = SessionStoreWriter(sdir, chunk_rows=2, dedup_broadcast=(era_p == "century"))
        for s_k in range(n_part_sess):
            day_i = 18000 + s_k
            hm = np.zeros((2, 6), dtype=np.float32)
            hm[:, 0] = 1.0
            writer.append(
                {
                    "asset_ids": np.array([0, 1], dtype=np.int32),
                    "day_int": np.array([day_i, day_i], dtype=np.int32),
                    "target_valid_mask": np.array([True, True], dtype=bool),
                    "horizon_mask": hm,
                    "feat": np.array([[0.5, 0.25], [0.5, 0.25]], dtype=np.float32),
                }
            )
        writer.close()
        (v14 / "store" / mkt_p / "build_report.json").write_text("{}", encoding="utf-8")

    # Populate minimal grid/, panels/, blocks/ (+ crypto_overlay), century/
    for mkt_g in ("US", "CN", "CRYPTO"):
        gd = v14 / "grid" / mkt_g
        gd.mkdir(parents=True, exist_ok=True)
        (gd / "tickers.json").write_text(json.dumps(["AAA", "BBB"]), encoding="utf-8")
        np.save(gd / "session_epochs.npy", np.array([18000, 18001], dtype=np.int64))
        if mkt_g in ("US", "CN"):
            np.save(gd / "century_session_epochs.npy", np.array([18000, 18001], dtype=np.int64))
            pd_dir = v14 / "panels" / mkt_g
            pd_dir.mkdir(parents=True, exist_ok=True)
            (pd_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "n_sessions": 2,
                        "n_assets": 2,
                        "first_date": "2019-04-14",
                        "last_date": "2019-04-15",
                        "n_traded_rows": 4,
                        "n_target_valid_rows": 4,
                    }
                ),
                encoding="utf-8",
            )
            np.save(pd_dir / "close.npy", np.array([[10.0, 20.0], [10.5, 19.5]], dtype=np.float32))
        bdir = v14 / "blocks" / mkt_g / "blk_a"
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "manifest.json").write_text(
            json.dumps(
                {
                    "nnz": 4,
                    "n_sessions": 2,
                    "n_assets": 2,
                    "feat_shape": [2],
                    "mask_shape": [1],
                    "observed_fraction": 1.0,
                    "min_session_date": "2019-04-14",
                    "max_session_date": "2019-04-15",
                }
            ),
            encoding="utf-8",
        )
        (bdir / "VERIFIED.json").write_text("{}", encoding="utf-8")
        if mkt_g == "CRYPTO":
            co_dir = bdir / "crypto_overlay"
            co_dir.mkdir(parents=True, exist_ok=True)
            (co_dir / "manifest.json").write_text(
                json.dumps({"nnz": 2, "n_assets": 2, "max_session_date": "2019-04-15"}),
                encoding="utf-8",
            )
    cen_dir = v14 / "century"
    cen_dir.mkdir(parents=True, exist_ok=True)
    (cen_dir / "summary.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    pq.write_table(
        pa.table({"day": pa.array([18000, 18001], type=pa.int64())}), cen_dir / "c.parquet"
    )

    cfg_v14 = fda.FullDatasetAuditConfig(state_root=sr, overlay_root=tmp_path / "ov_v14")
    rep_v14 = fda.audit_v14_complete_172_chunks(cfg_v14)
    assert rep_v14["totals"]["n_stores"] == 5 and rep_v14["totals"]["n_chunks_audited"] == 10
    assert rep_v14["totals"]["store_nan_count"] == 0 and rep_v14["totals"]["store_inf_count"] == 0
    assert rep_v14["totals"]["all_stores_mode_a_pre2024_clean"] is True
    assert "US" in rep_v14["grid"] and "US" in rep_v14["panels"] and "CRYPTO" in rep_v14["blocks"]


def test_cov_pretrain_f3_loo_mc_jepa_padded_fm8_and_zero_sync_branches() -> None:
    """Cov lift: F3 LOO-MC-JEPA + padded ``-1`` FM-8 rows + on-device ``batch_max_train_ts_t``."""
    cfg_f3 = pwm.PretrainWorldModelConfig(
        family_id="F3",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        seed=23,
        use_sigreg_v2=True,
        sigreg_num_slices=32,
        overlay_dim=8,
        intraday_1m_dim=4,
    )
    eng_f3 = pwm.PretrainWorldModelEngine(cfg_f3)
    b = _make_ssl_batch_cpu(12, 16, family="F3", seed=23, with_mm=True)
    ff_ok = torch.zeros((), dtype=torch.int32)
    max_ts_t = torch.tensor(TS_2022_NS + DAY_NS, dtype=torch.int64)
    loss_f3, z_c, z_p, z_t = eng_f3.forward_zero_sync(
        b, step=2, validate_knobs=True, fault_flag_i32=ff_ok, batch_max_train_ts_t=max_ts_t
    )
    assert int(ff_ok.item()) == 0 and bool(torch.isfinite(loss_f3).item())
    assert z_c.shape == (12, 16) and z_p.shape == (12, 16) and z_t.shape == (12, 16)

    # Illegal/Chimera FM-8 partition triggers on-device fault bit 128 cleanly
    fm8_bad = b.fm8_partition_ids.clone()
    fm8_bad[-2:] = -1
    b_bad = dataclasses.replace(b, fm8_partition_ids=fm8_bad)
    ff_bad = torch.zeros((), dtype=torch.int32)
    eng_f3.forward_zero_sync(
        b_bad, step=3, validate_knobs=False, fault_flag_i32=ff_bad, batch_max_train_ts_t=max_ts_t
    )
    assert int(ff_bad.item()) & 128 == 128

    # Also cover eager forward() with padded rows & F2 circular VICReg
    cfg_f2 = pwm.PretrainWorldModelConfig(
        family_id="F2",
        input_dim=16,
        hidden_dim=16,
        latent_dim=16,
        num_horizons=2,
        seed=29,
        f2_use_so2_circular_vicreg=True,
    )
    eng_f2 = pwm.PretrainWorldModelEngine(cfg_f2)
    out_f2 = eng_f2.forward(_make_ssl_batch_cpu(12, 16, family="F2", seed=29))
    assert bool(torch.isfinite(out_f2.total_loss).item())


def test_cov_killswitch_streaming_turbulence_rollback_and_moe_forward() -> None:
    """Cov lift: streaming turbulence (equilibrated + shock), rollback journal, & MoE forward."""
    ks = rkt.RegimeShiftKillSwitch(
        rkt.KillSwitchConfig(
            turb_window=12,
            turb_min_obs=6,
            turb_z_min_obs=3,
            conformal_session_market_id=MarketId.CRYPTO_24X7,
            data_mode=DataMode.MODE_A_PRE2024,
        )
    )
    rng = np.random.default_rng(13)
    last_dec: rkt.KillSwitchDecision | None = None
    for i in range(14):
        obs_v = rng.normal(0.0, 0.01, size=3)
        if i == 13:
            obs_v = np.array([2.5, -2.5, 2.5], dtype=np.float64)
        now_ts = TS_2022_NS + i * DAY_NS
        last_dec = ks.step(
            decision_ts_ns=now_ts,
            obs_vector=obs_v,
            router_probs=np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64),
            realized_loss=0.02 if i < 12 else 0.35,
            var_loss=0.05,
            es_loss=0.08,
            bet_start_ts_ns=now_ts,
            bet_matured_ts_ns=now_ts + DAY_NS,
        )
    assert last_dec is not None and last_dec.turbulence_d is not None
    assert math.isfinite(last_dec.turbulence_zscore)

    # Dimension mismatch and non-finite obs_vector trigger clean rollback without advancing state
    step_before = ks._step_index
    with pytest.raises(ValueError, match="obs_vector dimension changed"):
        ks.step(decision_ts_ns=TS_2022_NS + 15 * DAY_NS, obs_vector=np.array([0.1, 0.2]))
    assert ks._step_index == step_before

    with pytest.raises(ValueError, match="NON_FINITE_KILLSWITCH_INPUT"):
        ks.step(
            decision_ts_ns=TS_2022_NS + 15 * DAY_NS,
            obs_vector=np.array([float("nan"), 0.0, 0.0]),
        )
    assert ks._step_index == step_before

    # OrthogonalRegimeMoERouter.forward with mixed FM-8 partitions, valid_mask & load bias
    moe = rkt.OrthogonalRegimeMoERouter(
        rkt.OrthogonalRegimeMoEConfig(hidden_dim=8, expert_ffn_dim=8, top_k=2)
    )
    moe.update_historical_load_bias(
        [0.6, 0.2, 0.1, 0.1],
        completed_session_id=1,
        as_of_ts_ns=TS_2022_NS,
        fm8_partition_id=LEGAL_FM8_THREE[0],
    )
    h_in = torch.randn((4, 8), dtype=torch.float32)
    fm8_ids = torch.tensor([LEGAL_FM8_THREE[0], LEGAL_FM8_THREE[0], LEGAL_FM8_THREE[1], -1])
    v_mask = torch.tensor([True, True, True, False], dtype=torch.bool)
    out_det = moe(
        h_in,
        valid_mask=v_mask,
        decision_ts_ns=TS_2022_NS + DAY_NS,
        fm8_partition_id=fm8_ids,
        return_details=True,
    )
    assert isinstance(out_det, rkt.OrthogonalRegimeMoEOutput)
    assert bool(torch.isfinite(out_det.output).all().item())
    out_off = moe(h_in, enabled=False)
    assert isinstance(out_off, Tensor) and torch.equal(out_off, h_in)


def test_cov_selective_conformal_rcps_ltt_and_caocrc_lifecycle() -> None:
    """Cov lift: ``RCPSCalibrator``, ``LTTCalibrator`` (3 FWER modes), and ``CAOCRCController``."""
    rng = np.random.default_rng(19)
    n_blocks = 64
    per_sess = 4
    n_sess = n_blocks * 4  # block_size=2 + embargo_gap=2 -> 64 embargoed blocks
    sids = np.repeat(np.arange(n_sess, dtype=np.int64), per_sess)
    scores = rng.uniform(0.1, 0.99, size=sids.size)
    errors = (scores < 0.45).astype(np.float64) * rng.uniform(0.2, 0.9, size=sids.size)
    grid = np.array([0.3, 0.5, 0.7, 0.85], dtype=np.float64)

    for b_meth in ("empirical_bernstein", "hoeffding"):
        rcps = sc.RCPSCalibrator(
            alpha=0.35,
            delta=0.10,
            block_size=2,
            embargo_gap=2,
            bound_method=b_meth,
            max_block_lag1_autocorr=0.95,
        )
        res_r = rcps.calibrate(scores, errors, grid, session_ids=sids, effective_horizon_sessions=1)
        assert res_r.n_blocks >= 30 and res_r.grid_size == grid.size
        assert (
            res_r.feasible and math.isfinite(res_r.achieved_ucb) and math.isfinite(res_r.threshold)
        )
        # Strict alpha=0.01 triggers infeasible fail-closed branch cleanly (threshold=inf)
        rcps_strict = sc.RCPSCalibrator(
            alpha=0.01,
            delta=0.05,
            block_size=2,
            embargo_gap=2,
            bound_method=b_meth,
            max_block_lag1_autocorr=0.95,
        )
        res_infeas = rcps_strict.calibrate(
            scores, errors, grid, session_ids=sids, effective_horizon_sessions=1
        )
        assert not res_infeas.feasible and math.isinf(res_infeas.threshold)

    for fwer in ("holm", "bonferroni", "fixed_sequence"):
        ltt = sc.LTTCalibrator(
            alpha=0.35,
            delta=0.10,
            block_size=2,
            embargo_gap=2,
            fwer_method=fwer,
            min_coverage_lcb=0.05,
            max_block_lag1_autocorr=0.95,
        )
        res_l = ltt.calibrate(scores, errors, grid, session_ids=sids, effective_horizon_sessions=1)
        assert res_l.adjusted_p_values.shape == grid.shape
        assert res_l.raw_p_values.shape == grid.shape

    # CAOCRCController decide / decide_with_id / drain_matured lifecycle & validation guards
    ctrl = sc.CAOCRCController(alpha=0.05, step_size=0.05, exploration_prob=0.10, seed=7)
    sel, pi, lam = ctrl.decide(0.75, current_ts_ns=TS_2022_NS)
    assert isinstance(sel, bool) and 0.0 < pi <= 1.0 and 0.0 <= lam <= 1.0
    ctrl.record_outcome(
        emit_ts_ns=TS_2022_NS,
        matured_ts_ns=TS_2022_NS + DAY_NS,
        selected=sel,
        loss=0.2,
        include_prob=pi,
        score=0.75,
    )
    dec_id, sel2, pi2, _lam2 = ctrl.decide_with_id(0.10, current_ts_ns=TS_2022_NS + DAY_NS)
    assert ctrl.n_matured_updates == 1
    ctrl.record_outcome(
        emit_ts_ns=TS_2022_NS + DAY_NS,
        matured_ts_ns=TS_2022_NS + 2 * DAY_NS,
        selected=sel2,
        loss=0.1,
        decision_id=dec_id,
        include_prob=pi2,
    )
    assert ctrl.drain_matured(TS_2022_NS + 2 * DAY_NS) == 1
    with pytest.raises(ValueError, match="matured_ts_ns must be >= emit_ts_ns"):
        ctrl.record_outcome(
            emit_ts_ns=TS_2022_NS + 3 * DAY_NS,
            matured_ts_ns=TS_2022_NS + 2 * DAY_NS,
            selected=True,
            loss=0.1,
            include_prob=1.0,
        )
    with pytest.raises(ValueError, match="Non-monotonic decision clock"):
        ctrl.drain_matured(TS_2022_NS)


def test_cov_adapter_registry_gather_prefix_step_matured_and_nonfinite_guards() -> None:
    """Cov lift: ``_gather_prefix_tree``, ``step_matured``, and non-finite validation guards."""
    t_x = torch.arange(24, dtype=torch.float32).view(1, 2, 3, 4)
    elig = torch.tensor([0, 2], dtype=torch.int64)
    src_flat = torch.tensor([0, 1], dtype=torch.int64)
    dst_flat = torch.tensor([0, 1], dtype=torch.int64)
    gathered = ar._gather_prefix_tree(
        {"x": ar.PanelAlignedKwarg(t_x), "seq": [1, 2], "tup": (3, 4)},
        b=1,
        t=2,
        n=3,
        orig_ndim=4,
        invariant_cols=True,
        b_idx=0,
        t_len=2,
        elig_col_t=elig,
        src_flat_t=src_flat,
        dst_flat_t=dst_flat,
        k_el=2,
    )
    assert gathered["x"].shape == (1, 2, 2, 4)
    assert gathered["seq"] == [1, 2] and gathered["tup"] == (3, 4)

    # V15FamilyAdapterWrapper step_matured with valid and non-finite matured payload
    backbone = ar.build_reference_backbone("F1", feature_dim=8, hidden_dim=16, seed=17)
    wrapper = ar.create_v15_family_adapter(
        "F1",
        DatasetEra.DATASET_2000,
        backbone,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        enabled=True,
    )
    feats = torch.randn((1, 2, 3, 8), dtype=torch.float32)
    uid = torch.tensor([[[1, 2, 3], [1, 2, 3]]], dtype=torch.int64)
    mkt = torch.full((1, 2, 3), int(MarketId.US_EQ), dtype=torch.int64)
    inst = torch.full((1, 2, 3), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    dec_ts = torch.tensor([[[TS_2022_NS] * 3, [TS_2022_NS + DAY_NS] * 3]], dtype=torch.int64)
    out = wrapper(
        feats,
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=dec_ts,
    )
    assert "v15_horizon" in out and "final_hidden" in out
    # Non-finite input raises ValueError fail-closed
    bad_feats = feats.clone()
    bad_feats[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite|NaN|finite"):
        wrapper(
            bad_feats,
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            decision_ts_ns=dec_ts,
        )

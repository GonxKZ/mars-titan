"""Deterministic Hypothesis property & regression tests for UNIT W2-B2 (`#2647`).

Covers:
  - P0 bugs: `F-01`..`F-07` (`PolarAlphaHead` + 3 losses 128-bucket FM-8 isolation,
    `WhitenedOrthoAlphaHead` FM-8 isolation + `_FM8BoundHeadProxy`, `CrossAssetAttention`
    tensor-key/FM-8 grouping, `-1` sentinel rejection in `3MEM` / `ThreeFactorDopaminePlasticity`
    / `align_by_asset_ids` / `_align_vector_by_asset_ids` / `_where_tree_step_gated`,
    `clamp`-inside-`sqrt` gradient hygiene across 4 modules, `K6-F2-SO2` retraction &
    quaternion pre-scaling in `spin4_isoclinic_rotate`, strict FP32 Blackwell knob delegation).
  - P1/P2 bugs: `F-09`..`F-20`, `F-24` (128-bucket FM-8 on `DiffInducedFactorCrossAttention`,
    `compute_cross_family_disagreement_risk`, `FinancialEnergyVerifier`,
    `CausalFactorVolTargetResidualizer`, `verify_structure`, signed-int tri-state `EraTag`,
    `MassiveQuantToolArsenal32` centered bias + live 32-tool grad, `ForeachCautiousOrthoAdamW`
    Single-Zero & extreme-scale OrthoGrad, `miras_yaad_delta` float/tensor, `hardware_blackwell`
    strict FP32 fail-closed, `autotuner_sota` `use_bf16=True` fail-closed, `HRRModernHopfieldMemory`
    real-pair `SO(2)` unitary FHRR with zero `complex64`, `run_v12_7` pre-2024 check before load,
    `train_and_certify` knob/env/thread/path-pure clean subprocess import, sub-FP32 `TypeError`,
    dated CN stamp tax `10.0` pre-`2023-08-28` vs `5.0` on/after `2023-08-28`, zero bare `assert`s).
  - Architecture & Blueprint upgrades: `FIX-01..04, 07..10` and `U-01, U-03, U-05..U-14`,
    plus `K4`, `K5`, `K6`, `FE-2`, `FE-3`, `FE-4` wiring parity.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import datetime
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

import scripts.train_and_certify_5families_fp32 as s6
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.cognitive_core import TitansCognitiveCore
from mars_titan.models.mmarrs.counterfactual_sim import (
    CounterfactualStressSimulator,
    prepare_cf_factor_cache,
)
from mars_titan.models.mmarrs.deep_cross_attention_sota import (
    _reduce_regime_vec_1d,
    _run_xasset_attn_qkv,
    attach_dca_to_model,
)
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
    ZeroSyncAndCuSolverDispatchGuard,
)
from mars_titan.models.mmarrs.frontier_modules_sota import DiffInducedFactorCrossAttention
from mars_titan.models.mmarrs.model import build_family_model
from mars_titan.models.mmarrs.mor_loom_pc import (
    InducedFactorCrossAttention,
    _prepare_cf_factor_cache_fm8,
    _run_cf_sim_fm8,
    _standardize_factor_concat,
)
from mars_titan.ops.blackwell_async_concurrency import (
    assert_strict_ieee_fp32_knobs,
    enforce_strict_ieee_fp32_knobs,
    read_fp32_precision_knobs,
)
from mars_titan.v15.data_pipeline.causal_denoising_innovations_v2 import SealViolationError
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    V15CouplingContext,
    V15DeepCouplingConfig,
    V15IntraFamilyCoupling,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_V12_PATH = REPO_ROOT / "src/mars_titan/models/mmarrs/scalable_moe_loop_mcjepa_v12.py"
FROZEN_V12_6_PATH = (
    REPO_ROOT / "src/mars_titan/models/mmarrs/dual_path_orthogonal_symplectic_v12_6.py"
)
# Phase-1 Blackwell mastery (`v15-blackwell-mastery`): intentional sync-storm fix
# (`DeepSeekAuxFreeSparseMoELayer` zero-sync sparse SwiGLU dispatch replacing `counts.tolist()`
# with 0.0*Inf NaN immunity + `FactoredCautiousAdamWFP32` zero-grad unrouted-expert gating)
# + `enable_reflect_ftz=False` strict IEEE-FP32 Blackwell PTX closure (`f4508c0f` on v12.6
# Triton launches L474/L723/L799) + `a950e444` 1-line ruff-format wrap on v12 L259.
FROZEN_V12_SHA256 = "b20611fbeaafb32f3882f7df578f748a3af30e6381da9c90c8f894c9804cbe28"
FROZEN_V12_6_SHA256 = "cc6b4877051274c36110d0aa2c6f5e8a0583d2cef176896cfdcecac2fb517404"


def _restore_fp32_knobs(snap: dict[str, object]) -> None:
    torch.backends.cuda.matmul.fp32_precision = str(snap["cuda.matmul"])
    torch.backends.cudnn.fp32_precision = str(snap["cudnn"])
    torch.backends.cudnn.conv.fp32_precision = str(snap["cudnn.conv"])
    torch.backends.cudnn.rnn.fp32_precision = str(snap["cudnn.rnn"])
    torch.backends.mkldnn.fp32_precision = str(snap["mkldnn"])
    torch.backends.mkldnn.matmul.fp32_precision = str(snap["mkldnn.matmul"])
    torch.backends.mkldnn.conv.fp32_precision = str(snap["mkldnn.conv"])
    torch.backends.mkldnn.rnn.fp32_precision = str(snap["mkldnn.rnn"])


@pytest.fixture(autouse=True)
def _strict_fp32_knobs_fixture():
    snap = read_fp32_precision_knobs()
    enforce_strict_ieee_fp32_knobs()
    try:
        yield
    finally:
        _restore_fp32_knobs(snap)


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_v12_and_v12_6_baselines_untouched() -> None:
    assert _sha256(FROZEN_V12_PATH) == FROZEN_V12_SHA256
    assert _sha256(FROZEN_V12_6_PATH) == FROZEN_V12_6_SHA256


# ---------------------------------------------------------------------------
# F-01: PolarAlphaHead + 3 losses 128-bucket FM-8 isolation (0.000e+00 bleed)
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=10_000),
    shock_scale=st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    n_us=st.integers(min_value=3, max_value=8),
    n_cn=st.integers(min_value=3, max_value=8),
)
def test_f01_polar_alpha_head_zero_fm8_bleed(
    seed: int, shock_scale: float, n_us: int, n_cn: int
) -> None:
    from mars_titan.models.mmarrs.frontier_modules_sota import (
        PolarAlphaHead,
        polar_alpha_calibration_loss,
        polar_alpha_order_loss,
        polar_alpha_persistence_loss,
    )

    gen = torch.Generator().manual_seed(seed)
    n_h = 6
    n_tot = n_us + n_cn
    fm8 = torch.cat(
        [
            torch.full((n_us,), 17, dtype=torch.int64),
            torch.full((n_cn,), 35, dtype=torch.int64),
        ]
    )
    a1 = torch.randn((n_tot, n_h), generator=gen, dtype=torch.float32)
    v1 = torch.rand((n_tot, n_h), generator=gen, dtype=torch.float32) * 0.05 + 0.005
    a2 = a1.clone()
    v2 = v1.clone()
    a2[n_us:] = a2[n_us:] * shock_scale + 7.5
    v2[n_us:] = v2[n_us:] * shock_scale + 1.0

    head = PolarAlphaHead(n_horizons=n_h)
    o1 = head(a1, vol=v1, fm8_partition_ids=fm8)
    o2 = head(a2, vol=v2, fm8_partition_ids=fm8)
    assert torch.equal(o1["u"][:n_us], o2["u"][:n_us])
    assert torch.equal(o1["alpha_cal"][:n_us], o2["alpha_cal"][:n_us])
    assert torch.equal(o1["alpha_cal_for_cal"][:n_us], o2["alpha_cal_for_cal"][:n_us])

    # Verify all 3 losses produce exact 0.0 gradient bleed from CN shock onto US slice
    y1 = torch.randn((n_tot, n_h), generator=gen, dtype=torch.float32) * 0.02
    y2 = y1.clone()
    y2[n_us:] = y2[n_us:] * shock_scale + 2.0
    p1 = a1.clone().requires_grad_(True)
    p2 = a2.clone().requires_grad_(True)
    l1 = polar_alpha_calibration_loss(p1, y1, fm8_partition_ids=fm8)
    l2 = polar_alpha_calibration_loss(p2, y2, fm8_partition_ids=fm8)
    g1 = torch.autograd.grad(l1, p1)[0][:n_us]
    g2 = torch.autograd.grad(l2, p2)[0][:n_us]
    assert float((g1 - g2).abs().max().item()) == 0.0

    q1 = a1.clone().requires_grad_(True)
    q2 = a2.clone().requires_grad_(True)
    lo1 = polar_alpha_order_loss(q1, y1, fm8_partition_ids=fm8)
    lo2 = polar_alpha_order_loss(q2, y2, fm8_partition_ids=fm8)
    go1 = torch.autograd.grad(lo1, q1)[0][:n_us]
    go2 = torch.autograd.grad(lo2, q2)[0][:n_us]
    assert float((go1 - go2).abs().max().item()) == 0.0

    ids = torch.arange(100, 100 + n_tot, dtype=torch.int64)
    prev1 = torch.randn((n_tot, n_h), generator=gen, dtype=torch.float32)
    prev2 = prev1.clone()
    prev2[n_us:] = prev2[n_us:] * shock_scale - 4.0
    r1 = a1.clone().requires_grad_(True)
    r2 = a2.clone().requires_grad_(True)
    lp1 = polar_alpha_persistence_loss(
        r1, prev1, cur_asset_ids=ids, prev_asset_ids=ids, fm8_partition_ids=fm8
    )
    lp2 = polar_alpha_persistence_loss(
        r2, prev2, cur_asset_ids=ids, prev_asset_ids=ids, fm8_partition_ids=fm8
    )
    gp1 = torch.autograd.grad(lp1, r1)[0][:n_us]
    gp2 = torch.autograd.grad(lp2, r2)[0][:n_us]
    assert float((gp1 - gp2).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# F-02: WhitenedOrthoAlphaHead FM-8 isolation + _FM8BoundHeadProxy (no TypeError)
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=10, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=10_000),
    shock=st.floats(min_value=5.0, max_value=250.0, allow_nan=False, allow_infinity=False),
)
def test_f02_whitened_ortho_head_zero_fm8_bleed_and_proxy(seed: int, shock: float) -> None:
    from mars_titan.models.mmarrs.carbon_verified_winners import WhitenedOrthoAlphaHead
    from mars_titan.models.mmarrs.model import _FM8BoundHeadProxy

    torch.manual_seed(seed)
    n_us, n_cn, d = 6, 6, 32
    head = WhitenedOrthoAlphaHead(
        hidden_dim=d,
        horizons=(1, 5, 21),
        quantile_levels=(0.1, 0.25, 0.5, 0.75, 0.9),
        exposures_dim=4,
    )
    fm8 = torch.tensor([17] * n_us + [35] * n_cn, dtype=torch.int64)
    proxy = _FM8BoundHeadProxy(head, fm8)

    h1 = torch.randn((n_us + n_cn, d), dtype=torch.float32)
    e1 = torch.randn((n_us + n_cn, 4), dtype=torch.float32)
    h2 = h1.clone()
    e2 = e1.clone()
    h2[n_us:] = h2[n_us:] * shock + 12.0
    e2[n_us:] = e2[n_us:] * shock - 9.0

    o1 = proxy(h1, exposures=e1)
    o2 = proxy(h2, exposures=e2)
    assert float((o1["alpha"][:n_us] - o2["alpha"][:n_us]).abs().max().item()) == 0.0
    assert float((o1["pred_return"][:n_us] - o2["pred_return"][:n_us]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# F-03: CrossAssetAttention 1D tensor keys match list keys + instrument_type
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=10, deadline=None)
@given(seed=st.integers(min_value=1, max_value=10_000))
def test_f03_cross_asset_attention_tensor_keys_and_instrument_isolation(seed: int) -> None:
    from mars_titan.models.titans.cross_asset_attention import (
        CrossAssetAttention,
        CrossAssetAttentionConfig,
    )

    torch.manual_seed(seed)
    cfg = CrossAssetAttentionConfig(heads=2, mode="same_session")
    mod = CrossAssetAttention(16, cfg, seed=seed)
    x = torch.randn((4, 16), dtype=torch.float32)
    mkts_list = ["US", "US", "CN", "CN"]
    ts_list = [100, 100, 100, 100]
    ts_tensor = torch.tensor(ts_list, dtype=torch.int64)
    mkts_tensor = torch.tensor([1, 1, 2, 2], dtype=torch.int64)

    out_list = mod(x, mkts_list, ts_list)
    out_tensor = mod(x, mkts_tensor, ts_tensor)
    torch.testing.assert_close(out_list, out_tensor, atol=1e-6, rtol=1e-6)

    # Different instrument_type within same market/timestamp must NOT bleed across groups!
    x_shock = x.clone()
    x_shock[1] = x_shock[1] * 100.0 + 50.0
    inst = ["equity", "etf", "equity", "equity"]
    o_a = mod(x, mkts_list, ts_list, instrument_types=inst)
    o_b = mod(x_shock, mkts_list, ts_list, instrument_types=inst)
    assert float((o_a[0] - o_b[0]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# F-04: Sentinel -1 (PADDING_ASSET_UID) never treated as live asset
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=10, deadline=None)
@given(seed=st.integers(min_value=1, max_value=10_000))
def test_f04_sentinel_minus_one_rejected_everywhere(seed: int) -> None:
    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.models.mmarrs.frontier_modules_sota import align_by_asset_ids
    from mars_titan.models.mmarrs.mars_titan_3mem_sota import CausalThreeMemoryBank
    from mars_titan.models.mmarrs.model import MMARRSTitan
    from mars_titan.models.mmarrs.neuro_brain_sota import ThreeFactorDopaminePlasticity

    torch.manual_seed(seed)
    # 1) align_by_asset_ids & MMARRSTitan._align_vector_by_asset_ids
    prev_ids = torch.tensor([-1, 10, 20, 1 << 62], dtype=torch.int64)
    prev_vals = torch.tensor([777.0, 1.5, -2.5, 999.0], dtype=torch.float32)
    cur_ids = torch.tensor([10, 99, -1, 1 << 62], dtype=torch.int64)
    aligned, matched = align_by_asset_ids(cur_ids, prev_ids, prev_vals)
    assert matched.tolist() == [True, False, False, False]
    assert aligned.tolist() == pytest.approx([1.5, 0.0, 0.0, 0.0])

    vec_al = MMARRSTitan._align_vector_by_asset_ids(cur_ids, prev_ids, prev_vals)
    assert vec_al.tolist() == pytest.approx([1.5, 0.0, 0.0, 0.0])

    # 2) CausalThreeMemoryBank rejects -1 from ever entering active bank slots
    bank = CausalThreeMemoryBank(
        hidden_dim=16, max_asset_table=64, use_fused_blackwell_kernels=False
    )
    ids = torch.tensor([101, 102, -1, -1], dtype=torch.int64)
    st0 = bank.init_state(4, device=torch.device("cpu"), dtype=torch.float32, asset_ids=ids)
    assert int((st0["asset_ids"] == -1).sum().item()) == 0

    # 3) ThreeFactorDopaminePlasticity rejects -1 == -1 Hebbian consolidation
    dop = ThreeFactorDopaminePlasticity(hidden_dim=16)
    dst0 = dop.init_state(device=torch.device("cpu"), dtype=torch.float32)
    r_dim = int(dst0["fast_weights"].shape[0])
    dst0["last_pre"] = torch.ones((2, r_dim), dtype=torch.float32) * 5.0
    dst0["last_post"] = torch.ones((2, r_dim), dtype=torch.float32) * 5.0
    dst0["last_asset_ids"] = torch.tensor([-1, -1], dtype=torch.int64)
    dst0["has_last_pair"] = torch.ones((), dtype=torch.bool)
    dst1, _ = dop.consolidate(
        dst0,
        matured_rpe=torch.ones((2,), dtype=torch.float32) * 3.0,
        asset_ids=torch.tensor([-1, -1], dtype=torch.int64),
    )
    assert float(dst1["fast_weights"].abs().max().item()) == 0.0

    # 4) _where_tree_step_gated suffix-pads last_asset_ids with _ASSET_ID_SENTINEL
    old_d = {
        "last_asset_ids": torch.tensor([10, 20], dtype=torch.int64),
        "last_h": torch.ones((2, 4), dtype=torch.float32),
    }
    new_d = {
        "last_asset_ids": torch.tensor([10, 20, 30, 40], dtype=torch.int64),
        "last_h": torch.full((4, 4), 2.0, dtype=torch.float32),
    }
    rolled = s6._where_tree_step_gated(torch.tensor(False), new_d, old_d)
    assert rolled["last_asset_ids"].tolist() == [10, 20, 1 << 62, 1 << 62]


# ---------------------------------------------------------------------------
# F-05: clamp-inside-sqrt gradient finiteness on zero / constant inputs
# ---------------------------------------------------------------------------


def test_f05_sqrt_boundary_finite_gradients() -> None:
    from mars_titan.models.mmarrs.apex_synthesis_sota import LiquidityAmplitudeCalibratedHead
    from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (
        MassiveArsenal32Config,
        MassiveQuantToolArsenal32,
    )

    head = LiquidityAmplitudeCalibratedHead()
    alpha = torch.randn((4, 3), dtype=torch.float32, requires_grad=True)
    adv = torch.tensor([0.0, 0.0, 1e6, 2e6], dtype=torch.float32, requires_grad=True)
    cal, _ = head(alpha, adv_usd=adv)
    cal.square().sum().backward()
    assert adv.grad is not None and torch.isfinite(adv.grad).all()
    assert alpha.grad is not None and torch.isfinite(alpha.grad).all()

    ars = MassiveQuantToolArsenal32(MassiveArsenal32Config(hidden_dim=16, top_k=4))
    spec_const = torch.ones((6, 32), dtype=torch.float32)
    tgt_const = torch.ones((6,), dtype=torch.float32)
    loto_bias = ars.update_grpo_loto_prior(spec_const, tgt_const)
    assert torch.isfinite(loto_bias).all()
    h2 = torch.randn((6, 16), dtype=torch.float32, requires_grad=True)
    ars_out = ars(h2, batch={"adv_usd": torch.full((6,), 1e6, dtype=torch.float32)})
    ars_out["h_arsenal"].square().sum().backward()
    assert h2.grad is not None and torch.isfinite(h2.grad).all()


# ---------------------------------------------------------------------------
# F-06 & K6: SO(2) retraction across [1.4e-45..1e20] & spin4 [N, 8] pre-scale
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=10, deadline=None)
@given(exp_pow=st.sampled_from([-44.0, -30.0, -10.0, 0.0, 10.0, 20.0]))
def test_f06_k6_so2_retract_and_spin4_extreme_scales(exp_pow: float) -> None:
    from mars_titan.models.mmarrs.carbon_verified_winners import spin4_isoclinic_rotate
    from mars_titan.models.mmarrs.holonic_multiscale_holographic_sota import _unit_phasor
    from mars_titan.models.mmarrs.neuro_brain_sota import _fhrr_unitary_pair_norm

    scale = 10.0**exp_pow
    re = (torch.tensor([[3.0, -4.0]], dtype=torch.float32) * scale).requires_grad_(True)
    im = (torch.tensor([[4.0, 3.0]], dtype=torch.float32) * scale).requires_grad_(True)
    ur, ui = _unit_phasor(re, im, 1e-8)
    radii = torch.hypot(ur.double(), ui.double())
    torch.testing.assert_close(radii, torch.ones_like(radii), atol=1e-6, rtol=1e-6)
    (ur.sum() - 0.5 * ui.sum()).backward()
    assert re.grad is not None and torch.isfinite(re.grad).all()
    assert im.grad is not None and torch.isfinite(im.grad).all()

    z = (torch.tensor([[3.0, 4.0, -5.0, 12.0]], dtype=torch.float32) * scale).requires_grad_(True)
    zn = _fhrr_unitary_pair_norm(z)
    zr = torch.hypot(zn[..., 0].double(), zn[..., 1].double())
    torch.testing.assert_close(zr, torch.ones_like(zr), atol=1e-6, rtol=1e-6)
    zn.sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()

    # spin4_isoclinic_rotate: handles [N, 8] broadcast and extreme quaternion magnitude
    if exp_pow >= -20.0:
        x = torch.randn((4, 8), dtype=torch.float32)
        pq = torch.ones((4, 8), dtype=torch.float32) * scale
        rot = spin4_isoclinic_rotate(x, pq)
        assert rot.shape == x.shape
        assert torch.isfinite(rot).all()
        torch.testing.assert_close(rot.norm(dim=-1), x.norm(dim=-1), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# F-07, F-15, F-16, F-20: Strict IEEE FP32 fail-closed guards (#1934)
# ---------------------------------------------------------------------------


def test_f07_f15_f16_f20_strict_fp32_fail_closed() -> None:
    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.models.mmarrs.autotuner_sota import zeropower_via_newtonschulz5
    from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import (
        configure_dual_blackwell_fidelity,
    )
    from mars_titan.models.mmarrs.hardware_blackwell import (
        BlackwellRuntimeConfig,
        configure_blackwell_runtime,
    )
    from mars_titan.models.mmarrs.neuro_brain_sota import _stable_calc_dtype
    from mars_titan.ops.blackwell_async_concurrency import StrictFP32ViolationError

    configure_dual_blackwell_fidelity("strict_fp32")
    assert_strict_ieee_fp32_knobs()
    with pytest.raises(StrictFP32ViolationError, match=r"1934|strict_fp32|forbidden"):
        configure_dual_blackwell_fidelity("tf32_tensorcore")

    configure_blackwell_runtime(BlackwellRuntimeConfig(precision_mode="fp32_strict"))
    assert_strict_ieee_fp32_knobs()
    with pytest.raises(StrictFP32ViolationError, match=r"1934|fp32_strict|forbidden"):
        configure_blackwell_runtime(BlackwellRuntimeConfig(precision_mode="bf16_amp"))

    m = torch.randn((4, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match=r"1934|use_bf16|BF16"):
        zeropower_via_newtonschulz5(m, use_bf16=True)
    with pytest.raises(TypeError, match=r"1934|bfloat16|sub-FP32"):
        _stable_calc_dtype(torch.bfloat16)
    with pytest.raises(TypeError, match=r"1934|bfloat16|sub-FP32"):
        s6._normalize_dev_batch({"prices": torch.ones((2, 2), dtype=torch.bfloat16)})
    with pytest.raises(TypeError, match=r"1934|float16|sub-FP32"):
        s6._session_to_dev({"prices": torch.ones((2, 2), dtype=torch.float16)}, torch.device("cpu"))


# ---------------------------------------------------------------------------
# F-09, F-10, F-11, F-12, F-13, F-17: Core model P1/P2 invariants
# ---------------------------------------------------------------------------


def test_f09_fm8_isolation_attention_verifier_disagreement_residualizer() -> None:
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
        CausalFactorVolTargetResidualizer,
    )
    from mars_titan.models.mmarrs.frontier_modules_sota import (
        DiffInducedFactorCrossAttention,
        compute_cross_family_disagreement_risk,
    )
    from mars_titan.models.mmarrs.mor_loom_pc import FinancialEnergyVerifier

    torch.manual_seed(7)
    n_us, n_cn, d = 5, 5, 16
    fm8 = torch.tensor([17] * n_us + [35] * n_cn, dtype=torch.int64)

    attn = DiffInducedFactorCrossAttention(hidden_dim=d, n_heads=2, n_landmarks=4)
    h1 = torch.randn((n_us + n_cn, d))
    h2 = h1.clone()
    h2[n_us:] = h2[n_us:] * 80.0 + 30.0
    o1, _ = attn(h1, fm8_partition_ids=fm8)
    o2, _ = attn(h2, fm8_partition_ids=fm8)
    assert float((o1[:n_us] - o2[:n_us]).abs().max().item()) == 0.0

    f_preds1 = torch.randn((3, n_us + n_cn, 4))
    f_preds2 = f_preds1.clone()
    f_preds2[:, n_us:] = f_preds2[:, n_us:] * 100.0 - 20.0
    rv1 = torch.full((n_us + n_cn,), 0.02)
    rv2 = rv1.clone()
    rv2[n_us:] = 0.80
    d1 = compute_cross_family_disagreement_risk(f_preds1, rv1, fm8_partition_ids=fm8)
    d2 = compute_cross_family_disagreement_risk(f_preds2, rv2, fm8_partition_ids=fm8)
    d_key = "disagreement" if "disagreement" in d1 else next(iter(d1))
    assert float((d1[d_key][:n_us] - d2[d_key][:n_us]).abs().max().item()) == 0.0

    ver = FinancialEnergyVerifier(horizons=(1, 5, 21))
    alpha1 = torch.randn((n_us + n_cn, 3))
    alpha2 = alpha1.clone()
    alpha2[n_us:] = alpha2[n_us:] * 50.0 + 10.0
    vol = torch.full((n_us + n_cn, 3), 0.02)
    exp1 = torch.randn((n_us + n_cn, 3))
    exp2 = exp1.clone()
    exp2[n_us:] = exp2[n_us:] * 50.0
    q_dummy = alpha1.unsqueeze(-1) + torch.linspace(-0.02, 0.02, 5).view(1, 1, 5)
    q_dummy2 = alpha2.unsqueeze(-1) + torch.linspace(-0.02, 0.02, 5).view(1, 1, 5)
    e1 = ver(
        {"alpha": alpha1, "pred_return": alpha1, "vol_pred": vol, "quantiles": q_dummy},
        exposures=exp1,
        fm8_partition_ids=fm8,
    )
    e2 = ver(
        {"alpha": alpha2, "pred_return": alpha2, "vol_pred": vol, "quantiles": q_dummy2},
        exposures=exp2,
        fm8_partition_ids=fm8,
    )
    assert float((e1["per_asset"][:n_us] - e2["per_asset"][:n_us]).abs().max().item()) == 0.0

    res = CausalFactorVolTargetResidualizer()
    y1 = torch.randn((n_us + n_cn, 3)) * 0.02
    y2 = y1.clone()
    y2[n_us:] = y2[n_us:] * 90.0 + 5.0
    r1, _ = res.residualize_session(y1, exposures=exp1, fm8_partition_ids=fm8)
    r2, _ = res.residualize_session(y2, exposures=exp2, fm8_partition_ids=fm8)
    assert float((r1[:n_us] - r2[:n_us]).abs().max().item()) == 0.0
    with pytest.raises(ValueError, match=r"inference|is_inference|leak"):
        res.residualize_session(y1, exposures=exp1, is_inference=True)


def test_f10_f11_f12_f13_f17_core_invariants() -> None:
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ForeachCautiousOrthoAdamW
    from mars_titan.models.mmarrs.frontier_modules_sota import ObservedSlotEncoder
    from mars_titan.models.mmarrs.hypergraph_hrr import HRRModernHopfieldMemory
    from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (
        MassiveArsenal32Config,
        MassiveQuantToolArsenal32,
    )
    from mars_titan.models.titans.config import MemoryConfig
    from mars_titan.models.titans.neural_memory import NeuralMemory

    # F-10: Signed-int tri-state EraTag preserves STALE_PIT == 0 as observed, only -1 masked
    enc = ObservedSlotEncoder(n_slots=3, hidden_dim=8)
    vals = torch.ones((2, 3), dtype=torch.float32)
    era_stale = torch.tensor([[1, 0, -1], [1, 0, -1]], dtype=torch.int8)
    era_all_obs = torch.tensor([[1, 1, -1], [1, 1, -1]], dtype=torch.int8)
    era_drop_mid = torch.tensor([[1, -1, -1], [1, -1, -1]], dtype=torch.int8)
    out_stale = enc(vals, obs_mask=era_stale)
    out_obs = enc(vals, obs_mask=era_all_obs)
    out_drop = enc(vals, obs_mask=era_drop_mid)
    assert torch.equal(out_stale, out_obs)
    assert not torch.equal(out_stale, out_drop)

    # F-11: router_balance_bias stays zero-centered after skewed routing load updates
    ars = MassiveQuantToolArsenal32(MassiveArsenal32Config(hidden_dim=16, top_k=2))
    ars.train()
    top_idx = torch.zeros((6, 2), dtype=torch.int64)
    top_idx[:, 1] = 1
    w_row = torch.ones((6, 1), dtype=torch.float32)
    ars._update_balance_bias(top_idx, w_row)
    assert abs(float(ars.router_balance_bias.mean().item())) < 1e-6

    # F-12: Single-Zero wn==0 exempt & extreme scale OrthoGrad finite
    w_zero = nn.Parameter(torch.zeros((8, 8), dtype=torch.float32))
    w_big = nn.Parameter(torch.randn((8, 8), dtype=torch.float32) * 1e20)
    opt = ForeachCautiousOrthoAdamW([w_zero, w_big], lr=1e-3, use_orthograd=True)
    w_zero.grad = torch.ones((8, 8), dtype=torch.float32) * 0.5
    w_big.grad = torch.randn((8, 8), dtype=torch.float32)
    opt.step()
    assert torch.isfinite(w_zero).all() and float(w_zero.abs().max().item()) > 0.0
    assert torch.isfinite(w_big).all()

    # F-13: NeuralMemory reads real 1D tensor miras_yaad_delta & damping without float() crash
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        V15CouplingContext,
        V15KillSwitchSignal,
    )

    ts_pre2024 = 1_672_531_200_000_000_000
    mem = NeuralMemory(MemoryConfig(dim=8, depth=2, parameter_seed=1))
    ms = mem.initial_state(batch_size=2, differentiable=True)
    seg = torch.randn((2, 3, 8), dtype=torch.float32) * 3.0
    fake_coupling = SimpleNamespace(enabled=True)
    ctx_delta = V15CouplingContext(
        killswitch_signal=V15KillSwitchSignal(
            enabled=True,
            ttt_lr_scale=0.5,
            ttt_momentum_scale=0.5,
            miras_yaad_delta=torch.tensor([0.05, 1.5], dtype=torch.float32),
            decision_ts_ns=ts_pre2024,
        ),
        as_of_ts_ns=ts_pre2024,
    )
    ms2 = mem.update(
        seg, ms, differentiable=True, v15_coupling=fake_coupling, v15_context=ctx_delta
    )
    assert all(torch.isfinite(w).all() for w in ms2.weights)
    ctx_dmp = V15CouplingContext(
        killswitch_signal=V15KillSwitchSignal(
            enabled=True,
            ttt_lr_scale=0.5,
            ttt_momentum_scale=0.5,
            miras_yaad_damping_scale=torch.tensor([0.5, 0.8], dtype=torch.float32),
            decision_ts_ns=ts_pre2024,
        ),
        as_of_ts_ns=ts_pre2024,
    )
    ms3 = mem.update(seg, ms, differentiable=True, v15_coupling=fake_coupling, v15_context=ctx_dmp)
    assert all(torch.isfinite(w).all() for w in ms3.weights)

    # F-17: real-pair SO(2) unitary FHRR exact inverse, zero complex64 & finite zero-input grad
    a = torch.randn((6, 16), dtype=torch.float32)
    b = torch.randn((6, 16), dtype=torch.float32)
    bound = HRRModernHopfieldMemory.circular_bind(a, b)
    assert not bound.is_complex()
    rec = HRRModernHopfieldMemory.circular_unbind(bound, b)
    torch.testing.assert_close(rec, a, atol=1e-5, rtol=1e-5)
    a0 = torch.zeros((4, 8), dtype=torch.float32, requires_grad=True)
    b0 = torch.zeros((4, 8), dtype=torch.float32, requires_grad=True)
    HRRModernHopfieldMemory.circular_bind(a0, b0).sum().backward()
    assert a0.grad is not None and torch.isfinite(a0.grad).all()
    assert b0.grad is not None and torch.isfinite(b0.grad).all()


# ---------------------------------------------------------------------------
# F-18, F-19, F-24: Script hygiene, pre-2024 ordering, dated CN stamp tax
# ---------------------------------------------------------------------------


def test_f18_f19_f24_script_hygiene_and_cn_stamp_tax() -> None:
    import scripts.train_and_certify_5families_fp32 as s6

    # F-18: assert_npz_strictly_pre_2024 appears before _load_full_unreduced_splits
    v127_src = (REPO_ROOT / "scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py").read_text(
        encoding="utf-8"
    )
    idx_assert = v127_src.find("assert_npz_strictly_pre_2024(_cand_npz)")
    idx_load = v127_src.find("_load_full_unreduced_splits(")
    assert idx_assert != -1 and idx_load != -1 and idx_assert < idx_load

    # F-19: clean subprocess import mutates zero env/threads/sys.path
    env = dict(os.environ)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    env["OMP_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "import os, sys, torch; "
        "eb = dict(os.environ); tb = torch.get_num_threads(); pb = list(sys.path); "
        "import scripts.train_and_certify_5families_fp32; "
        "assert torch.get_num_threads() == tb, (tb, torch.get_num_threads()); "
        "assert 'PYTORCH_CUDA_ALLOC_CONF' not in os.environ; "
        "assert list(sys.path) == pb, (pb[0], sys.path[0]); "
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

    # F-24: dated CN stamp tax (10 bps pre-2023-08-28, 5 bps on/after 2023-08-28)
    assert s6.get_cn_stamp_tax_bps("2023-08-27") == pytest.approx(10.0)
    assert s6.get_cn_stamp_tax_bps(datetime.date(2023, 8, 28)) == pytest.approx(5.0)
    epoch_cut = (datetime.date(2023, 8, 28) - datetime.date(1970, 1, 1)).days
    assert s6.get_cn_stamp_tax_bps(epoch_cut - 1) == pytest.approx(10.0)
    assert s6.get_cn_stamp_tax_bps(epoch_cut) == pytest.approx(5.0)
    assert s6.resolve_market_mechanics("CN", session_date="2023-09-01")["stamp_tax_bps"] == 5.0
    assert s6.resolve_market_mechanics("US", session_date="2023-09-01")["stamp_tax_bps"] == 0.0

    # F-24: zero bare asserts in train_and_certify & run_v12_7
    for rel in (
        "scripts/train_and_certify_5families_fp32.py",
        "scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        assert not [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]


# ---------------------------------------------------------------------------
# FIX-01..03 & U-01, U-03, U-05..U-14: Architecture & Blueprint upgrades
# ---------------------------------------------------------------------------


def test_fix01_bptt_and_u03_cli_flags_default_parity() -> None:
    import scripts.train_and_certify_5families_fp32 as s6

    f1 = s6._resolve_champion_spec_on("F1_super_champ", "US_2015", "US")
    f4 = s6._resolve_champion_spec_on("F4_super_champ", "US_2015", "US")
    assert f1.bptt_steps == 2
    assert f4.bptt_steps == 2
    assert f4.agc_mode == "exclude_f4"

    ns = s6.parse_args([])
    assert ns.v15_native_mode is False
    assert ns.optimizer_mode == "legacy"
    assert ns.loss_balancer_mode == "static"
    assert ns.dfl_pcgrad_kappa == 0.0
    assert ns.tail_clamp_mode == "legacy_050"
    assert ns.fixed_head_dim == 0
    assert s6.build_v15_native_bundle(hidden_dim=64, enabled=False) == {"enabled": False}

    # U-11: _Stage6DepthResidualAdapter Peri-LN + SwiGLU Single-Zero 0.000e+00 birth parity
    ad = s6._Stage6DepthResidualAdapter(16, n_extra=2, use_peri_ln=True, use_swiglu=True)
    x = torch.randn((4, 16), dtype=torch.float32)
    assert torch.equal(ad(x), x)


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=10_000),
    n_q=st.integers(min_value=2, max_value=11),
)
def test_u07_exact_discrete_crps_oq_matches_oq2_fp64(seed: int, n_q: int) -> None:
    from mars_titan.models.mmarrs.omni_5family_grand_synthesis_sota import (
        exact_discrete_crps_oq_fp64,
        sqf_linear_crps_fp64,
    )

    gen = torch.Generator().manual_seed(seed)
    raw = torch.randn((5, 3, n_q), generator=gen, dtype=torch.float64)
    q = torch.cumsum(torch.nn.functional.softplus(raw), dim=-1) - 1.5
    q.requires_grad_(True)
    m_raw = torch.rand((5, 3, n_q), generator=gen, dtype=torch.float64) + 0.05
    p = m_raw / m_raw.sum(dim=-1, keepdim=True)
    y = torch.randn((5, 3), generator=gen, dtype=torch.float64)

    crps_oq = exact_discrete_crps_oq_fp64(q, m_raw, y)
    # Gneiting-Raftery exact O(Q^2) reference: E|X - y| - 0.5 * E|X - X'|
    term1 = (p * (q - y.unsqueeze(-1)).abs()).sum(dim=-1)
    pair = (q.unsqueeze(-1) - q.unsqueeze(-2)).abs()
    term2 = 0.5 * (p.unsqueeze(-1) * p.unsqueeze(-2) * pair).sum(dim=(-1, -2))
    crps_oq2 = term1 - term2
    assert float((crps_oq - crps_oq2).abs().max().item()) < 1e-14
    crps_oq.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()

    # Uniform [0, 1] exact analytical check for sqf_linear_crps_fp64: at y=0.5 -> 1/12
    q_u = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    t_u = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    val_u = sqf_linear_crps_fp64(q_u, t_u, torch.tensor([0.5], dtype=torch.float64))
    assert abs(float(val_u.item()) - 1.0 / 12.0) < 1e-15


def test_u05_polar_express_u06_famo_pcgrad_u08_mac_u12_dt_u13_diff_u14_dyadic() -> None:
    from mars_titan.models.mmarrs.autotuner_sota import zeropower_via_newtonschulz5
    from mars_titan.models.mmarrs.config import MMARRSConfig
    from mars_titan.models.mmarrs.holonic_multiscale_holographic_sota import DyadicSO2PhaseBank
    from mars_titan.models.mmarrs.neuromod_memory import NeuromodulatedTitansMemory
    from mars_titan.models.mmarrs.pareto_v12_sota import FinanceFAMO, pcgrad_h_space_project
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.differential_attention import DifferentialMap
    from mars_titan.models.titans.mac import TitansMAC

    # U-05: Polar Express FP32 orthogonalization accuracy on singular values in [0.01, 1.0]
    # after Frobenius normalization (s_min / ||s||_2 >= 0.01).
    torch.manual_seed(11)
    u, _ = torch.linalg.qr(torch.randn((8, 8), dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn((8, 8), dtype=torch.float64))
    s = torch.linspace(0.02, 1.0, 8, dtype=torch.float64)
    mat = (u @ torch.diag(s) @ v.T).float()
    orth = zeropower_via_newtonschulz5(mat, steps=5, use_polar_express=True)
    sv_out = torch.linalg.svdvals(orth.double())
    assert float((sv_out - 1.0).abs().max().item()) < 5e-5

    # U-06: FinanceFAMO min_weight_floor & pcgrad_h_space_project non-negative dot with g_crps
    famo = FinanceFAMO(n_tasks=2, device=torch.device("cpu"), min_weight_floor=0.05)
    w = famo.task_weights()
    assert float(w.min().item()) >= 0.05 - 1e-6
    g_crps = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
    g_dfl = torch.tensor([-2.0, 3.0, 0.0], dtype=torch.float32)
    g_comb = pcgrad_h_space_project(g_crps, g_dfl, gamma_dfl=1.0, kappa=0.5)
    assert float((g_comb * g_crps).sum().item()) >= float((g_crps * g_crps).sum().item()) - 1e-6

    # U-08: TitansMAC post-SDPA sigmoid gate Single-Zero exact identity at birth
    mcfg = MACConfig(memory=MemoryConfig(dim=8, depth=2), heads=2)
    mac_off = TitansMAC(mcfg, post_sdpa_gate="off")
    mac_hs = TitansMAC(mcfg, post_sdpa_gate="head_scalar")
    mac_ew = TitansMAC(mcfg, post_sdpa_gate="elementwise")
    seg = torch.randn((2, 3, 8), dtype=torch.float32)
    o_off, _ = mac_off(seg, mac_off.initial_state(2))
    o_hs, _ = mac_hs(seg, mac_hs.initial_state(2))
    o_ew, _ = mac_ew(seg, mac_ew.initial_state(2))
    assert torch.equal(o_off, o_hs)
    assert torch.equal(o_off, o_ew)

    # U-12: Continuous delta_t decay (dt=1.0 matches discrete; dt=10.0 decays stronger)
    nm = NeuromodulatedTitansMemory(hidden_dim=8)
    ids = torch.tensor([1, 2, 3], dtype=torch.int64)
    st_init = nm.init_state(3, device=torch.device("cpu"), dtype=torch.float32, asset_ids=ids)
    st_init["fast"] = torch.ones_like(st_init["fast"])
    st_init["medium"] = torch.ones_like(st_init["medium"])
    st_init["slow"] = torch.ones_like(st_init["slow"])
    h_in = torch.zeros((3, 8), dtype=torch.float32)
    st_disc, _ = nm.update(h_in, st_init, asset_ids=ids)
    st_dt1, _ = nm.update(h_in, st_init, asset_ids=ids, delta_t=1.0, use_continuous_dt_decay=True)
    st_dt10, _ = nm.update(h_in, st_init, asset_ids=ids, delta_t=10.0, use_continuous_dt_decay=True)
    torch.testing.assert_close(st_disc["fast"], st_dt1["fast"], atol=1e-6, rtol=1e-6)
    assert float(st_dt10["fast"].abs().mean().item()) < float(st_dt1["fast"].abs().mean().item())

    # U-13: MMARRSConfig allow_cross_family_diff_attn & DifferentialMap v2 GroupRMSNorm init
    cfg_f1 = MMARRSConfig(
        family="titans_original",
        variation="t15b_full_v2",
        use_diff_xasset_attn=True,
        allow_cross_family_diff_attn=True,
    )
    assert cfg_f1.use_diff_xasset_attn is True
    with pytest.raises(ValueError, match=r"use_diff_xasset_attn"):
        MMARRSConfig(
            family="holographic_brain",
            variation="v08_holographic_3l_hrr_only",
            use_diff_xasset_attn=True,
            allow_cross_family_diff_attn=True,
        )
    dm_v1 = DifferentialMap(8, 2, seed=3, dtype=torch.float32, use_group_rmsnorm=False)
    dm_v2 = DifferentialMap(8, 2, seed=3, dtype=torch.float32, use_group_rmsnorm=True)
    packed = torch.randn((2, 4, 8))
    vw = torch.randn((8, 8))
    out_proj = nn.Linear(8, 8, bias=False)
    mask = torch.ones((4, 4), dtype=torch.bool).triu(1)
    assert torch.equal(
        dm_v1(packed, vw, out_proj, mask, 2),
        dm_v2(packed, vw, out_proj, mask, 2),
    )

    # U-14: DyadicSO2PhaseBank exact unit norm, |omega| < pi/2, and Single-Zero 0.000e+00 birth
    bank = DyadicSO2PhaseBank(hidden_dim=16, min_half_life=2.0, max_half_life=252.0)
    assert float(bank.bounded_omega().abs().max().item()) < 0.5 * math.pi
    x_ph = torch.randn((4, 16), dtype=torch.float32)
    assert torch.equal(bank(x_ph, delta_t=3.0), x_ph)
    rr, ri = bank.rotate_unit(x_ph[:, 0::2], x_ph[:, 1::2], delta_t=5.0)
    torch.testing.assert_close(
        torch.hypot(rr.double(), ri.double()),
        torch.ones((4, 8), dtype=torch.float64),
        atol=1e-6,
        rtol=1e-6,
    )


def test_k4_k5_fe2_fe3_fe4_wiring_cpu_parity() -> None:
    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
        CausalFactorVolTargetResidualizer,
    )
    from mars_titan.models.mmarrs.granular_heads import _fm8_project_neutral_box_zero_sync

    torch.manual_seed(19)
    n_us, n_cn = 6, 6
    fm8 = torch.tensor([17] * n_us + [35] * n_cn, dtype=torch.int64)
    raw = torch.randn((n_us + n_cn,), dtype=torch.float32)
    valid = torch.ones((n_us + n_cn,), dtype=torch.bool)
    w = _fm8_project_neutral_box_zero_sync(raw, fm8, valid, pos_cap=0.25, gross_limit=1.0)
    assert abs(float(w[:n_us].sum().item())) < 1e-5
    assert abs(float(w[n_us:].sum().item())) < 1e-5
    assert float(w.abs().max().item()) <= 0.25 + 1e-5

    # FE-2 no-op when enabled=False + active run
    x_seq = torch.randn((4, 24), dtype=torch.float32)
    assert torch.equal(s6.apply_fe2_scale_only_causal_revin(x_seq, enabled=False), x_seq)
    x_norm = s6.apply_fe2_scale_only_causal_revin(x_seq, window=8, enabled=True)
    assert x_norm.shape == x_seq.shape and torch.isfinite(x_norm).all()

    # FE-3 FM-8 block-diagonal covariance
    rets = torch.randn((20, 6), dtype=torch.float32) * 0.02
    part6 = torch.tensor([17, 17, 17, 35, 35, 35], dtype=torch.int64)
    cov = s6.compute_fe3_devolatilized_qis_cov(rets, fm8_partition_id=part6)
    assert cov.shape == (6, 6)
    assert float(cov[:3, 3:].abs().max().item()) == 0.0
    assert float(cov[3:, :3].abs().max().item()) == 0.0

    # FE-4 parity in CausalFactorVolTargetResidualizer
    res = CausalFactorVolTargetResidualizer()
    y = torch.randn((12, 3), dtype=torch.float32) * 0.02
    exp = torch.randn((12, 2), dtype=torch.float32)
    r_fe4, _ = res.residualize_session(y, exposures=exp, fm8_partition_ids=fm8, use_fe4_kernel=True)
    assert r_fe4.shape == y.shape and torch.isfinite(r_fe4).all()


# ---------------------------------------------------------------------------
# Pass-2 Hostile Audit Regression & Property Tests (#2695 & #2700 / #2703)
# ---------------------------------------------------------------------------


def _pass2_dims() -> dict[str, int]:
    return dict(
        prices_dim=12,
        fundamentals_dim=8,
        news_dim=4,
        macro_dim=6,
        physics_dim=8,
        context_dim=12,
    )


def _pass2_batch(
    n_assets: int = 8,
    *,
    scale: float = 1.0,
    seed: int = 0,
    fm8: torch.Tensor | None = None,
    req_grad: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(int(seed))
    prices = torch.randn((n_assets, 12), generator=g, dtype=torch.float32) * float(scale)
    if req_grad:
        prices = prices.clone().detach().requires_grad_(True)
    out: dict[str, torch.Tensor] = dict(
        prices=prices,
        fundamentals=torch.randn((n_assets, 8), generator=g, dtype=torch.float32) * float(scale),
        news=torch.randn((n_assets, 4), generator=g, dtype=torch.float32) * float(scale),
        macro=torch.randn((n_assets, 6), generator=g, dtype=torch.float32) * float(scale),
        physics_v4=torch.randn((n_assets, 8), generator=g, dtype=torch.float32) * float(scale),
        high_snr_context=(
            torch.randn((n_assets, 12), generator=g, dtype=torch.float32) * float(scale)
        ),
        exposures=torch.randn((n_assets, 5), generator=g, dtype=torch.float32),
        rmt_loadings=torch.randn((n_assets, 3), generator=g, dtype=torch.float32),
        modality_mask=torch.ones((n_assets, 5), dtype=torch.float32),
        asset_ids=torch.arange(n_assets, dtype=torch.long),
        horizon_mask=torch.ones((6,), dtype=torch.float32),
    )
    if fm8 is not None:
        out["fm8_partition_ids"] = fm8
    return out


def test_pass2_p0_1_unwrapped_fm8_isolation_all_5_families_and_f2_v15_coupling() -> None:
    """#2695 P0-1: zero crash on F3 fm8, 0.0 fwd/bwd bleed on F1..F5, and F2 v15_coupling."""
    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        V15CouplingContext,
        V15DeepCouplingConfig,
        V15IntraFamilyCoupling,
    )

    dims = _pass2_dims()
    fm8_single = torch.full((8,), 17, dtype=torch.long)
    fm8_mix = torch.tensor([17, 17, 35, 35, 52, 52, -1, -1], dtype=torch.long)
    for cid in (
        "F1_super_champ",
        "F2_holonic_apex",
        "F3_super_champ",
        "F4_super_champ",
        "F5_apex_ultimate_sota",
    ):
        spec = s6.resolve_champion_spec(cid, "full", "US")
        m, _ = s6.build_super_champion_model(
            spec, market="US", dims=dims, hidden_dim=32, seed=42, is_cuda=False
        )
        m.eval()
        o_single = m.forward_session(_pass2_batch(8, fm8=fm8_single))
        assert torch.isfinite(o_single["alpha"]).all(), cid
        b1 = _pass2_batch(8, seed=3, fm8=fm8_mix, req_grad=True)
        b2 = _pass2_batch(8, seed=3, fm8=fm8_mix, req_grad=True)
        with torch.no_grad():
            for k in (
                "prices",
                "fundamentals",
                "news",
                "macro",
                "physics_v4",
                "high_snr_context",
                "exposures",
                "rmt_loadings",
            ):
                b2[k][2:] = b2[k][2:] * 50.0 + 13.0
        o1 = m.forward_session(b1)
        o2 = m.forward_session(b2)
        assert float((o1["alpha"][:2] - o2["alpha"][:2]).abs().max().item()) == 0.0, cid
        assert float(o2["alpha"][6:].abs().max().item()) == 0.0, cid
        o2["alpha"][:2].sum().backward()
        assert b2["prices"].grad is not None
        assert float(b2["prices"].grad[2:].abs().max().item()) == 0.0, cid

    # Direct F2_holonic_apex v15_coupling call (enabled=False => 0.0, enabled=True => finite)
    sp_f2 = s6.resolve_champion_spec("F2_holonic_apex", "full", "US")
    m_a, _ = s6.build_super_champion_model(
        sp_f2, market="US", dims=dims, hidden_dim=32, seed=42, is_cuda=False
    )
    m_b, _ = s6.build_super_champion_model(
        sp_f2, market="US", dims=dims, hidden_dim=32, seed=42, is_cuda=False
    )
    m_b.load_state_dict(m_a.state_dict())
    m_a.eval()
    m_b.eval()
    bf = _pass2_batch(8, seed=5)
    c_off = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(family_id="F2", hidden_dim=32, enabled=False)
    )
    c_on = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(family_id="F2", hidden_dim=32, enabled=True)
    )
    assert torch.equal(
        m_a.forward_session(bf)["alpha"],
        m_b.forward_session(bf, v15_coupling=c_off)["alpha"],
    )
    o_on = m_a.forward_session(
        bf, v15_coupling=c_on, v15_context=V15CouplingContext(fm8_partition_id=fm8_single)
    )
    assert torch.isfinite(o_on["alpha"]).all()


def test_pass2_p0_2_cli_flags_live_not_stubs_and_rid_hash_uniqueness() -> None:
    """#2695 P0-2 + #2700 #14 + P2-3: famo, pcgrad, horizon_aware, v15 bundle, rid, F5 seed."""
    import scripts.train_and_certify_5families_fp32 as s6

    dims = _pass2_dims()
    bw = s6.build_blackwell_profile("cpu", precision="fp32_strict")

    def _mk_sess(t_idx: int, n_a: int = 8) -> dict[str, object]:
        g = torch.Generator().manual_seed(200 + t_idx)
        p = torch.randn((n_a, 12), generator=g, dtype=torch.float32)
        y = 0.05 * p[:, :6] + 0.01 * torch.randn((n_a, 6), generator=g, dtype=torch.float32)
        if t_idx < 6:
            y[0, 1:] = 3.5
            y[1, 1:] = -0.95
        return dict(
            day_int=18000 + t_idx,
            prices=p,
            fundamentals=torch.randn((n_a, 8), generator=g, dtype=torch.float32),
            news=torch.randn((n_a, 4), generator=g, dtype=torch.float32),
            macro=torch.randn((n_a, 6), generator=g, dtype=torch.float32),
            physics_v4=torch.randn((n_a, 8), generator=g, dtype=torch.float32),
            high_snr_context=torch.randn((n_a, 12), generator=g, dtype=torch.float32),
            exposures=torch.randn((n_a, 4), generator=g, dtype=torch.float32),
            rmt_loadings=torch.randn((n_a, 2), generator=g, dtype=torch.float32),
            modality_mask=torch.ones((n_a, 5), dtype=torch.float32),
            asset_ids=torch.arange(n_a, dtype=torch.long),
            horizon_mask=torch.ones((6,), dtype=torch.float32),
            target_returns=y,
            realized_vol=torch.full((n_a,), 0.02, dtype=torch.float32),
            adv_usd=torch.full((n_a,), 1e6, dtype=torch.float32),
            close=torch.full((n_a,), 50.0, dtype=torch.float32),
        )

    splits: dict[str, object] = dict(
        market="US",
        enrichment_mode="D0",
        dims=dims,
        train=[_mk_sess(i) for i in range(6)],
        val=[_mk_sess(10 + i) for i in range(2)],
        cal=[_mk_sess(20 + i) for i in range(2)],
        eval=[_mk_sess(30 + i) for i in range(2)],
    )
    for bad_k in (float("nan"), float("inf"), -0.25, True):
        with pytest.raises(ValueError, match=r"dfl_pcgrad_kappa must be finite >= 0\.0"):
            s6.run_super_champion_trial(
                champion_id="F1_super_champ",
                regime="full",
                splits=splits,
                bw_profile=bw,
                device_str="cpu",
                hidden_dim=32,
                epochs=1,
                seed=7,
                n_trials_dsr=1,
                dfl_pcgrad_kappa=bad_k,  # type: ignore[arg-type]
            )

    r_base = s6.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="full",
        splits=splits,
        bw_profile=bw,
        device_str="cpu",
        hidden_dim=32,
        epochs=2,
        seed=7,
        n_trials_dsr=1,
    )
    r_famo = s6.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="full",
        splits=splits,
        bw_profile=bw,
        device_str="cpu",
        hidden_dim=32,
        epochs=2,
        seed=7,
        n_trials_dsr=1,
        loss_balancer_mode="famo",
    )
    r_pcg = s6.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="full",
        splits=splits,
        bw_profile=bw,
        device_str="cpu",
        hidden_dim=32,
        epochs=2,
        seed=7,
        n_trials_dsr=1,
        dfl_pcgrad_kappa=0.5,
    )
    r_ha = s6.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="full",
        splits=splits,
        bw_profile=bw,
        device_str="cpu",
        hidden_dim=32,
        epochs=2,
        seed=7,
        n_trials_dsr=1,
        tail_clamp_mode="horizon_aware",
    )
    r_v15 = s6.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="full",
        splits=splits,
        bw_profile=bw,
        device_str="cpu",
        hidden_dim=32,
        epochs=1,
        seed=7,
        n_trials_dsr=1,
        v15_native_mode=True,
    )
    rids = {
        r_base["record_id"],
        r_famo["record_id"],
        r_pcg["record_id"],
        r_ha["record_id"],
        r_v15["record_id"],
    }
    assert len(rids) == 5
    assert r_famo["v15_native_telemetry"]["famo_updates"] > 0
    assert r_famo["v15_native_telemetry"]["famo_weights"] != [0.5, 0.5]
    assert (r_famo["val_rank_ic"], r_famo["oos_net_sharpe_1x"]) != (
        r_base["val_rank_ic"],
        r_base["oos_net_sharpe_1x"],
    )
    assert r_pcg["v15_native_telemetry"]["pcgrad_steps"] > 0
    assert (r_pcg["val_rank_ic"], r_pcg["oos_net_sharpe_1x"]) != (
        r_base["val_rank_ic"],
        r_base["oos_net_sharpe_1x"],
    )
    assert (r_ha["val_rank_ic"], r_ha["oos_net_sharpe_1x"]) != (
        r_base["val_rank_ic"],
        r_base["oos_net_sharpe_1x"],
    )
    assert r_v15["v15_native_telemetry"]["fe2_revin_applied"] is True
    assert r_v15["v15_native_telemetry"]["fe3_qis_cov_applied"] is True
    assert set(r_v15["v15_native_telemetry"]["v15_organs_built"]) == {
        "dual_ssa_bridge",
        "era_adapter",
        "unified_horizon_head",
        "v15_coupling",
    }

    # P2-3: F5 seed determinism
    sp_f5 = s6.resolve_champion_spec("F5_apex_ultimate_sota", "full", "US")
    f5_a, _ = s6.build_super_champion_model(
        sp_f5, market="US", dims=dims, hidden_dim=32, seed=99, is_cuda=False
    )
    f5_b, _ = s6.build_super_champion_model(
        sp_f5, market="US", dims=dims, hidden_dim=32, seed=99, is_cuda=False
    )
    assert all(
        torch.equal(va, vb)
        for va, vb in zip(f5_a.state_dict().values(), f5_b.state_dict().values(), strict=True)
    )


def test_pass2_p0_3_extreme_1e20_inputs_finite_fwd_bwd_f1_to_f5() -> None:
    """#2695 P0-3: 1e20 inputs stay 100% finite in forward, aux losses, and bwd across F1..F5."""
    import scripts.train_and_certify_5families_fp32 as s6

    dims = _pass2_dims()
    for cid in (
        "F1_super_champ",
        "F2_holonic_apex",
        "F3_super_champ",
        "F4_super_champ",
        "F5_apex_ultimate_sota",
    ):
        spec = s6.resolve_champion_spec(cid, "full", "US")
        m, _ = s6.build_super_champion_model(
            spec, market="US", dims=dims, hidden_dim=32, seed=11, is_cuda=False
        )
        m.train()
        bx = _pass2_batch(8, scale=1e20, seed=2, req_grad=True)
        bx["target_returns"] = torch.zeros((8, 6), dtype=torch.float32)
        ox = m.forward_session(bx)
        loss = ox["alpha"].sum()
        for lk in ("ponder_kl_loss", "tool_aux_loss", "cm_align_loss"):
            v = ox.get(lk)
            if isinstance(v, torch.Tensor):
                assert torch.isfinite(v).all(), (cid, lk)
                loss = loss + v
        assert torch.isfinite(loss).all(), cid
        loss.backward()
        assert bx["prices"].grad is not None and torch.isfinite(bx["prices"].grad).all(), cid
        for pname, p in m.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), (cid, pname)


@settings(derandomize=True, database=None, max_examples=12)
@given(
    cutoff=st.integers(min_value=50, max_value=180),
    use_fm8=st.booleans(),
)
def test_pass2_2700_2_residualizer_maturity_gate_property(cutoff: int, use_fm8: bool) -> None:
    """#2700 #2: Weapon #6 maturity gate fails closed on use_fe4_kernel=False & exposures=None."""
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
        CausalFactorVolTargetResidualizer,
    )

    res = CausalFactorVolTargetResidualizer()
    y = torch.full((6, 2), 0.01, dtype=torch.float32)
    fm8 = torch.tensor([17, 17, 17, 35, 35, 35], dtype=torch.long) if use_fm8 else None
    mat_bad = torch.tensor([cutoff - 10] * 3 + [cutoff + 1] * 3, dtype=torch.int64)
    with pytest.raises(ValueError, match=r"FE-4 Weapon #6 violation: active unmatured target"):
        res.residualize_session(
            y,
            exposures=None,
            fm8_partition_ids=fm8,
            use_fe4_kernel=False,
            matured_at_ts_ns=mat_bad,
            decision_cutoff_ts_ns=cutoff,
        )
    with pytest.raises(
        ValueError, match=r"both matured_at_ts_ns and decision_cutoff_ts_ns must be provided"
    ):
        res.residualize_session(y, matured_at_ts_ns=mat_bad)
    # Inactive unmatured rows (valid_mask=False) do not leak or fail
    vm = torch.tensor([True, True, True, False, False, False], dtype=torch.bool)
    y_shock = y.clone()
    y_shock[3:] = 1e6
    r_ok, v_ok = res.residualize_session(
        y_shock,
        valid_mask=vm,
        fm8_partition_ids=fm8,
        use_fe4_kernel=False,
        matured_at_ts_ns=mat_bad,
        decision_cutoff_ts_ns=cutoff,
    )
    assert torch.isfinite(r_ok).all() and not bool(v_ok[3:].any().item())


@settings(derandomize=True, database=None, max_examples=10)
@given(
    scale_exp=st.sampled_from([-45, -44, -40, -30, 0, 20, 37]),
    seed=st.integers(min_value=0, max_value=100),
)
def test_pass2_2700_6_7_so2_spin4_subnormal_grads_and_hrr_policy(scale_exp: int, seed: int) -> None:
    """#2700 #6 & #7: strict #1934 HRR dtypes/autocast/d=1 + finite subnormal FP32 grads."""
    from mars_titan.models.mmarrs.carbon_verified_winners import (
        ghrr_block_bind,
        spin4_isoclinic_rotate,
    )
    from mars_titan.models.mmarrs.holonic_multiscale_holographic_sota import _unit_phasor
    from mars_titan.models.mmarrs.hypergraph_hrr import HRRModernHopfieldMemory
    from mars_titan.models.mmarrs.neuro_brain_sota import _fhrr_unitary_pair_norm

    sc = 1.4e-45 if scale_exp == -45 else float(10.0**scale_exp)
    g = torch.Generator().manual_seed(seed)
    base8 = torch.randn((2, 8), generator=g, dtype=torch.float32).clamp(-2.0, 2.0)
    base8[:, 0] = 3.0
    base8[:, 4] = 4.0

    pq = (base8 * sc).detach().requires_grad_(True)
    ys = spin4_isoclinic_rotate(torch.ones((2, 8), dtype=torch.float32), pq)
    ys.sum().backward()
    assert torch.isfinite(ys).all() and pq.grad is not None and torch.isfinite(pq.grad).all()

    rg = (base8 * sc).detach().requires_grad_(True)
    yg = ghrr_block_bind(rg, torch.ones((2, 8), dtype=torch.float32))
    yg.sum().backward()
    assert torch.isfinite(yg).all() and rg.grad is not None and torch.isfinite(rg.grad).all()

    re = (torch.tensor([3.0, -2.0], dtype=torch.float32) * sc).detach().requires_grad_(True)
    im = (torch.tensor([4.0, 1.0], dtype=torch.float32) * sc).detach().requires_grad_(True)
    ur, ui = _unit_phasor(re, im, 1e-6)
    (ur + 2.0 * ui).sum().backward()
    assert re.grad is not None and im.grad is not None
    assert torch.isfinite(re.grad).all() and torch.isfinite(im.grad).all()

    bf = (
        (torch.tensor([3.0, 4.0, -1.0, 2.0], dtype=torch.float32) * sc)
        .detach()
        .requires_grad_(True)
    )
    pn = _fhrr_unitary_pair_norm(bf)
    (pn[..., 0] + 2.0 * pn[..., 1]).sum().backward()
    assert bf.grad is not None and torch.isfinite(bf.grad).all()

    bh = (torch.tensor([3.0, 4.0], dtype=torch.float32) * sc).detach().requires_grad_(True)
    cb = HRRModernHopfieldMemory.circular_bind(torch.tensor([1.0, 2.0], dtype=torch.float32), bh)
    cb.sum().backward()
    assert bh.grad is not None and torch.isfinite(bh.grad).all()

    if seed == 0 and scale_exp == 0:
        for bad_dt in (torch.complex64, torch.complex128, torch.float16, torch.bfloat16):
            with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
                HRRModernHopfieldMemory.circular_bind(
                    torch.ones((4,), dtype=bad_dt), torch.ones((4,), dtype=bad_dt)
                )
        with (
            torch.autocast("cpu", dtype=torch.bfloat16),
            pytest.raises(RuntimeError, match=r"active autocast forbidden in circular_bind"),
        ):
            HRRModernHopfieldMemory.circular_bind(torch.ones((4,)), torch.ones((4,)))
        assert torch.equal(
            HRRModernHopfieldMemory.circular_bind(torch.tensor([3.0]), torch.tensor([-5.0])),
            torch.tensor([-3.0]),
        )


def test_pass2_p1_and_p2_sentinels_crps_muon_diffmap_sync_and_clean_boot() -> None:
    """Covers #2700 #3,#4,#5,#10,#11,#12,#14 + #2695 P1-1,P1-2,P1-3,P1-4,P1-6,P2-1,P2-2."""
    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.models.mmarrs.autotuner_sota import zeropower_via_newtonschulz5
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
        ZeroSyncAndCuSolverDispatchGuard,
    )
    from mars_titan.models.mmarrs.dl_training_sota import apply_mup_init_and_param_groups
    from mars_titan.models.mmarrs.frontier_modules_sota import DiffInducedFactorCrossAttention
    from mars_titan.models.mmarrs.granular_heads import (
        MMARRSMultiTaskLoss,
        _fm8_project_neutral_box_zero_sync,
    )
    from mars_titan.models.mmarrs.holonic_multiscale_holographic_sota import (
        DyadicSO2PhaseBank,
        HolonicMultiScaleConfig,
        MultiScaleHolonicPhaseTower,
    )
    from mars_titan.models.mmarrs.mars_titan_3mem_sota import CausalThreeMemoryBank
    from mars_titan.models.mmarrs.model import build_family_model
    from mars_titan.models.mmarrs.mor_loom_pc import (
        FinancialEnergyVerifier,
        LoopedCrossAssetTransformer,
    )
    from mars_titan.models.mmarrs.neuro_brain_sota import ThreeFactorDopaminePlasticity
    from mars_titan.models.mmarrs.neuromod_memory import DualAxisTitansMemory
    from mars_titan.models.mmarrs.omni_5family_grand_synthesis_sota import (
        exact_discrete_crps_oq_fp64,
        sqf_linear_crps_fp64,
    )
    from mars_titan.models.mmarrs.pareto_v12_sota import FinanceFAMO
    from mars_titan.models.titans.config import MACConfig, MemoryConfig
    from mars_titan.models.titans.differential_attention import DifferentialMap
    from mars_titan.models.titans.mac import TitansMAC
    from mars_titan.models.titans.neural_memory import NeuralMemory

    # #2700 #3: K4 float32 fallback & float64 K4 zero-sync
    w32 = torch.randn((16,), dtype=torch.float32, requires_grad=True)
    w64 = torch.randn((16,), dtype=torch.float64, requires_grad=True)
    ps = torch.tensor([17] * 8 + [35] * 8, dtype=torch.long)
    act = torch.ones((16,), dtype=torch.bool)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        ofb = _fm8_project_neutral_box_zero_sync(
            w32, ps, act, pos_cap=0.2, gross_limit=1.0, use_k4_kernel=False
        )
        ok32 = _fm8_project_neutral_box_zero_sync(
            w32, ps, act, pos_cap=0.2, gross_limit=1.0, use_k4_kernel=True
        )
        ok64 = _fm8_project_neutral_box_zero_sync(
            w64, ps, act, pos_cap=0.2, gross_limit=1.0, use_k4_kernel=True
        )
    assert (
        ofb.dtype == torch.float32 and ok32.dtype == torch.float32 and ok64.dtype == torch.float64
    )

    # #2700 #4: Dopamine plasticity sentinel -1 zero-shift/dilution
    dp = ThreeFactorDopaminePlasticity(16, plasticity_rank=4, use_homeostatic_bcm=True)
    xa, ha, idsa = torch.randn((2, 16)), torch.randn((2, 16)), torch.tensor([10, 20])
    xb = torch.cat([xa, torch.full((2, 16), 1e4)], dim=0)
    hb = torch.cat([ha, torch.full((2, 16), -1e4)], dim=0)
    idsb = torch.tensor([10, 20, -1, -1])
    sa = dp.record_eligibility(xa, ha, None, asset_ids=idsa)
    sb = dp.record_eligibility(xb, hb, None, asset_ids=idsb)
    assert float((sa["eligibility"] - sb["eligibility"]).abs().max().item()) == 0.0
    sa2, _ = dp.consolidate(sa, matured_rpe=torch.tensor([0.2, -0.1]), asset_ids=idsa)
    sb2, _ = dp.consolidate(sb, matured_rpe=torch.tensor([0.2, -0.1, 1e6, -1e6]), asset_ids=idsb)
    assert float((sa2["rpe_baseline"] - sb2["rpe_baseline"]).abs().max().item()) == 0.0
    assert float((sa2["fast_weights"] - sb2["fast_weights"]).abs().max().item()) == 0.0

    # #2700 #5: 3MEM Tukey sentinel -1 & write_mask=0 zero-shift
    bank = CausalThreeMemoryBank(hidden_dim=16, n_heads=2)
    ra = torch.randn((2, 2, 8))
    rb = torch.cat([ra, torch.full((2, 2, 8), 1e4)], dim=1)
    wa, ca, ea = bank._compute_tukey_weights(ra, asset_ids=torch.tensor([10, 20]))
    wb, cb, eb = bank._compute_tukey_weights(rb, asset_ids=torch.tensor([10, 20, -1, -1]))
    assert float((wa - wb[:2]).abs().max().item()) == 0.0
    assert float((ca - cb[:2]).abs().max().item()) == 0.0
    assert float((ea - eb).abs().item()) == 0.0

    # #2695 P1-1: F4_super_champ all fast-weight/memory tensors get live non-zero grad
    dims = _pass2_dims()
    mf4, _ = s6.build_super_champion_model(
        s6.resolve_champion_spec("F4_super_champ", "full", "US"),
        market="US",
        dims=dims,
        hidden_dim=32,
        seed=42,
        is_cuda=False,
    )
    mf4.train()
    lfn = MMARRSMultiTaskLoss(use_fused_blackwell_kernels=False)
    st_f4 = None
    tot_f4 = None
    for ts_i in range(3):
        bt = _pass2_batch(8, seed=10 + ts_i)
        yt = torch.randn((8, 6), dtype=torch.float32) * 0.01
        ot = mf4.forward_session(bt, state=st_f4)
        ld = lfn(
            step_outputs=ot["loop_outputs"],
            targets={"returns": yt},
            exposures=bt["exposures"],
            horizon_mask=bt["horizon_mask"],
        )
        tot_f4 = ld["total"] if tot_f4 is None else (tot_f4 + ld["total"])
        st_f4 = mf4.step_matured(
            ot["state"],
            matured_batch=bt,
            matured_targets=yt,
            matured_preds=ot["alpha"],
            keep_grad=(ts_i < 2),
        )
    assert tot_f4 is not None
    tot_f4.backward()
    dead_f4 = [
        nm
        for nm, p in mf4.named_parameters()
        if any(k in nm for k in ("target_encoder", "fusion_proj", "neuromod_memory"))
        and (p.grad is None or float(p.grad.abs().max().item()) == 0.0)
    ]
    assert dead_f4 == []

    # #2695 P1-2: DifferentialMap paired-init exact 0.0 + live step-0 grads + MAC & F1 wiring
    dm = DifferentialMap(
        16, 4, seed=7, dtype=torch.float32, use_group_rmsnorm=True, lambda_init=0.0
    )
    op_lin = nn.Linear(16, 16, bias=False)
    yd = dm(
        torch.randn((2, 6, 16)),
        torch.randn((16, 16)),
        op_lin,
        torch.zeros((6, 6), dtype=torch.bool),
        4,
    )
    assert float(yd.abs().max().item()) == 0.0
    (yd * torch.randn_like(yd)).sum().backward()
    for pname in ("lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2", "weight"):
        gv = getattr(dm, pname).grad
        assert gv is not None and float(gv.abs().max().item()) > 0.0
    mac = TitansMAC(
        MACConfig(
            memory=MemoryConfig(dim=16, depth=1, parameter_seed=1),
            heads=4,
            persistent_tokens=2,
            differential_attention="differential_attention_v1",
        ),
        differential_use_group_rmsnorm=True,
    )
    assert mac.differential is not None and mac.differential.use_group_rmsnorm
    f1_var = s6.resolve_champion_spec("F1_super_champ", "full", "US").variant
    m_no = build_family_model(f1_var, market="US", family="titans_original", hidden_dim=32, **dims)
    m_yes = build_family_model(
        f1_var,
        market="US",
        family="titans_original",
        hidden_dim=32,
        use_diff_xasset_attn=True,
        allow_cross_family_diff_attn=True,
        **dims,
    )
    assert len(m_yes.state_dict()) > len(m_no.state_dict())

    # #2695 P1-3 & #2700 #11: Muon NS-5 scale invariance + dtype rejection
    for sc in (1e-20, 1.0, 1e20):
        sv = torch.linalg.svdvals(
            zeropower_via_newtonschulz5(torch.eye(8) * sc, use_polar_express=True)
        )
        assert float((sv - 1.0).abs().max().item()) < 0.05
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        zeropower_via_newtonschulz5(torch.eye(4, dtype=torch.complex64))

    # #2695 P1-4: Collapsed-quantile CRPS exact gradients
    qc = torch.zeros((1, 5), dtype=torch.float64, requires_grad=True)
    mc = torch.tensor([[0.1, 0.2, 0.4, 0.2, 0.1]], dtype=torch.float64)
    exact_discrete_crps_oq_fp64(qc, mc, torch.tensor([-1.0], dtype=torch.float64)).sum().backward()
    assert qc.grad is not None and torch.allclose(qc.grad, mc, atol=1e-14)
    qs = torch.zeros((1, 5), dtype=torch.float64, requires_grad=True)
    sqf_linear_crps_fp64(
        qs,
        torch.tensor([[0.1, 0.25, 0.5, 0.75, 0.9]], dtype=torch.float64),
        torch.tensor([-1.0], dtype=torch.float64),
    ).sum().backward()
    assert qs.grad is not None and bool((qs.grad > 0.0).all().item())
    assert abs(float(qs.grad.sum().item()) - 1.0) < 1e-12

    # #2695 P1-6: enc_tabm_skip.fc2.weight -> hidden_2d
    f3_var = s6.resolve_champion_spec("F3_super_champ", "full", "US").variant
    mf3 = build_family_model(f3_var, market="US", family="mmarrs_titan", hidden_dim=64, **dims)
    pgs = apply_mup_init_and_param_groups(mf3, base_width=128, width=64, geometry_strict_mup=True)
    roles = {id(p): g["mup_role"] for g in pgs for p in g["params"]}
    found_skip = False
    for nm, p in mf3.named_parameters():
        if "enc_tabm_skip.fc2.weight" in nm:
            assert roles[id(p)] == "hidden_2d"
            found_skip = True
    assert found_skip

    # #2695 P2-1: FinanceFAMO live positive grad on <= 0 losses
    famo = FinanceFAMO(2, device=torch.device("cpu"))
    lv = torch.tensor([-0.5, 0.0], dtype=torch.float32, requires_grad=True)
    famo.combine_losses(lv).backward()
    assert lv.grad is not None and bool((lv.grad > 0.0).all().item())

    # #2695 P2-2: LoopedCrossAssetTransformer kwargs, DualAxisTitansMemory dt, DyadicSO2PhaseBank
    lct = LoopedCrossAssetTransformer(
        16,
        4,
        use_post_sdpa_gate="head_scalar",
        use_loop_value_residual=True,
        use_peri_ln=True,
        use_decoupled_v3_balance=True,
        loop_integrator_kind="symplectic_peri",
    )
    assert lct.use_loop_value_residual and lct.use_peri_ln
    dam = DualAxisTitansMemory(16, n_heads=2)
    st_d, _ = dam.update(torch.randn((4, 16)), None, delta_t=3.0, use_continuous_dt_decay=True)
    assert torch.isfinite(st_d["M_mkt"]).all()
    dpb = DyadicSO2PhaseBank(8, enabled=True)
    with torch.no_grad():
        dpb.out_gate.fill_(0.5)
    xd = torch.randn((3, 8), dtype=torch.float32)
    ydp = dpb(xd, delta_t=torch.tensor([1.0, float("nan"), 3.0]))
    assert torch.isfinite(ydp).all()
    torch.testing.assert_close(
        torch.hypot(ydp[..., 0::2], ydp[..., 1::2]),
        torch.hypot(xd[..., 0::2], xd[..., 1::2]),
        atol=1e-6,
        rtol=1e-6,
    )
    tw = MultiScaleHolonicPhaseTower(
        HolonicMultiScaleConfig(hidden_dim=16, use_dyadic_phase_bank=True)
    )
    ho, _ = tw(torch.randn((4, 16)), delta_t=2.0)
    assert torch.isfinite(ho).all()

    # #2700 #10: DiffInducedFactorCrossAttention 0 syncs + 0 bleed
    fm8_mix = torch.tensor([17, 17, 35, 35, 52, 52, -1, -1], dtype=torch.long)
    da = DiffInducedFactorCrossAttention(16, n_landmarks=4, n_heads=2, context_dim=4)
    h1 = torch.randn((8, 16), requires_grad=True)
    h2 = h1.detach().clone()
    h2[2:] = h2[2:] * 30.0 + 7.0
    h2.requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        d1, _ = da(h1, fm8_partition_ids=fm8_mix)
        d2, _ = da(h2, fm8_partition_ids=fm8_mix)
    assert float((d1[:2] - d2[:2]).abs().max().item()) == 0.0
    d2[:2].sum().backward()
    assert h2.grad is not None and float(h2.grad[2:].abs().max().item()) == 0.0

    # #2700 #12: FinancialEnergyVerifier masks sentinel -1 out of scalar total
    fv = FinancialEnergyVerifier()
    pr1 = dict(
        pred_return=torch.randn((4, 6)),
        alpha=torch.randn((4, 6)),
        quantiles=torch.randn((4, 6, 9)).sort(-1).values,
        vol_pred=torch.full((4, 6), 0.02),
    )
    pr2 = {k: v.clone() for k, v in pr1.items()}
    pr2["pred_return"][2:] = 1e5
    pr2["alpha"][2:] = 1e5
    pr2["vol_pred"][2:] = 1e5
    e1 = fv(pr1, fm8_partition_ids=torch.tensor([17, 17, -1, -1]))
    e2 = fv(pr2, fm8_partition_ids=torch.tensor([17, 17, -1, -1]))
    assert float((e1["total"] - e2["total"]).abs().item()) == 0.0

    # #2700 #14: miras_yaad_delta dtype rejection + tensor(0.0) skip (real V15KillSwitchSignal
    # + inner guard bypass on NeuralMemory & CausalThreeMemoryBank) + run_v12_7 clean-boot sys.path
    from unittest.mock import patch

    import mars_titan.v15.tier_b.intra_family_deep_coupling as _idc
    from mars_titan.models.mmarrs.mars_titan_3mem_sota import CausalThreeMemoryBank

    ts_pre = 1_672_531_200_000_000_000
    cpl_on = SimpleNamespace(enabled=True)
    nm_mod = NeuralMemory(MemoryConfig(dim=8, depth=2, parameter_seed=1))
    ms0 = nm_mod.initial_state(batch_size=2, differentiable=True)
    seg = torch.randn((2, 3, 8), dtype=torch.float32) * 3.0

    # Real V15KillSwitchSignal path: 1D tensor delta succeeds, bfloat16 rejected with TypeError
    ctx_ok = _idc.V15CouplingContext(
        killswitch_signal=_idc.V15KillSwitchSignal(
            enabled=True,
            ttt_lr_scale=0.5,
            ttt_momentum_scale=0.5,
            miras_yaad_delta=torch.tensor([0.05, 1.5], dtype=torch.float32),
            decision_ts_ns=ts_pre,
        ),
        as_of_ts_ns=ts_pre,
    )
    ms_ok = nm_mod.update(seg, ms0, differentiable=True, v15_coupling=cpl_on, v15_context=ctx_ok)
    assert all(torch.isfinite(w).all() for w in ms_ok.weights)
    ctx_bf16 = _idc.V15CouplingContext(
        killswitch_signal=_idc.V15KillSwitchSignal(
            enabled=True,
            ttt_lr_scale=0.5,
            ttt_momentum_scale=0.5,
            miras_yaad_delta=torch.tensor(0.5, dtype=torch.bfloat16),
            decision_ts_ns=ts_pre,
        ),
        as_of_ts_ns=ts_pre,
    )
    with pytest.raises(TypeError, match=r"miras_yaad_delta violates strict IEEE FP32/FP64"):
        nm_mod.update(seg, ms0, differentiable=True, v15_coupling=cpl_on, v15_context=ctx_bf16)

    # Inner guard direct verification (tensor(0.0) parity with scalar 0.0 & bf16 #1934 rejection)
    def _fake_scales(yd_val):
        def _fn(c, ctx, *, device, dtype, n_assets=None, require_caller_clock=True):
            return (
                True,
                torch.full((), 0.5, device=device, dtype=dtype),
                torch.full((), 0.5, device=device, dtype=dtype),
                torch.zeros((), device=device, dtype=torch.bool),
                SimpleNamespace(
                    ttt_lr_scale=0.5,
                    ttt_momentum_scale=0.5,
                    miras_yaad_delta=yd_val,
                    miras_yaad_damping_scale=None,
                ),
            )

        return _fn

    with patch.object(_idc, "resolve_v15_ttt_scales", side_effect=_fake_scales(0.0)):
        ms_s0 = nm_mod.update(seg, ms0, differentiable=True, v15_coupling=cpl_on)
    with patch.object(
        _idc,
        "resolve_v15_ttt_scales",
        side_effect=_fake_scales(torch.tensor(0.0, dtype=torch.float32)),
    ):
        ms_t0 = nm_mod.update(seg, ms0, differentiable=True, v15_coupling=cpl_on)
    assert all(torch.equal(a, b) for a, b in zip(ms_s0.weights, ms_t0.weights, strict=True))
    with (
        patch.object(
            _idc,
            "resolve_v15_ttt_scales",
            side_effect=_fake_scales(torch.tensor(0.5, dtype=torch.bfloat16)),
        ),
        pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"),
    ):
        nm_mod.update(seg, ms0, differentiable=True, v15_coupling=cpl_on)

    # Same inner guard verification on CausalThreeMemoryBank (both Axis-1 and Axis-2 sites)
    bank_y = CausalThreeMemoryBank(hidden_dim=16, n_heads=2)
    xb = torch.randn((4, 16), dtype=torch.float32) * 3.0
    thb = torch.randn((4, 16), dtype=torch.float32) * 3.0
    aids_b = torch.arange(4, dtype=torch.long)
    ctx_stub = SimpleNamespace(enabled=True)
    with patch.object(_idc, "resolve_v15_ttt_scales", side_effect=_fake_scales(0.0)):
        st_s0, _ = bank_y.update(
            xb, None, target_hint=thb, asset_ids=aids_b, v15_coupling=cpl_on, v15_context=ctx_stub
        )
    with patch.object(
        _idc,
        "resolve_v15_ttt_scales",
        side_effect=_fake_scales(torch.tensor(0.0, dtype=torch.float32)),
    ):
        st_t0, _ = bank_y.update(
            xb, None, target_hint=thb, asset_ids=aids_b, v15_coupling=cpl_on, v15_context=ctx_stub
        )
    for k in st_s0:
        if isinstance(st_s0[k], torch.Tensor):
            assert torch.equal(st_s0[k], st_t0[k]), f"3MEM tensor(0.0) drift on {k}"
    with (
        patch.object(
            _idc,
            "resolve_v15_ttt_scales",
            side_effect=_fake_scales(torch.tensor(0.5, dtype=torch.bfloat16)),
        ),
        pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"),
    ):
        bank_y.update(
            xb, None, target_hint=thb, asset_ids=aids_b, v15_coupling=cpl_on, v15_context=ctx_stub
        )

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT / 'scripts'}"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; p=list(sys.path); __import__('run_v12_7_dfl_sharpe_symplectic_gpu_fp32'); "
            "assert sys.path == p, (p, sys.path)",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# Pass-3 (#2758): FM-8 step_matured, denoise_v2 alignment, fixed_head_dim,
# active V15 native organs, Muon NaN recovery, #1934 whitelist, CRPS & DCA
# ---------------------------------------------------------------------------


def test_pass3_fm8_step_matured_5families_f4_bptt_and_n6_horizon_mask() -> None:
    """#2745 P0-1: 5/5 step_matured own_delta>0 + 0 bleed, F4 15/15 live BPTT, N=6 horizon_mask."""
    import scripts.train_and_certify_5families_fp32 as s6

    fams = [
        "F1_super_champ",
        "F2_holonic_apex",
        "F3_super_champ",
        "F4_super_champ",
        "F5_apex_ultimate_sota",
    ]
    sp = s6.build_synthetic_regime_splits(
        "US_2013", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=8, seed=7
    )
    pids = torch.tensor([17, 17, 17, 17, 35, 35, -1, -1], dtype=torch.long)
    b0 = dict(sp["train"][0], fm8_partition_ids=pids, horizon_mask=torch.ones(6))
    b1 = dict(sp["train"][1], fm8_partition_ids=pids, horizon_mask=torch.ones(6))

    for cid in fams:
        spec = s6.resolve_champion_spec(cid, "US_2013", "US")
        torch.manual_seed(42)
        m1, _ = s6.build_super_champion_model(
            spec, dims=sp["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
        )
        torch.manual_seed(42)
        m2, _ = s6.build_super_champion_model(
            spec, dims=sp["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
        )
        m1.eval()
        m2.eval()
        torch.manual_seed(101)
        o0_a = m1.forward_session(b0, state=None)
        torch.manual_seed(101)
        o0_b = m2.forward_session(b0, state=None)
        y_a = torch.full((8, 6), 0.02, dtype=torch.float32)
        y_b = y_a.clone()
        y_b[:4] = -0.40
        torch.manual_seed(202)
        st1_a = s6._step_model_matured(m1, o0_a, batch=b0, y_ret=y_a, keep_grad=False)
        torch.manual_seed(202)
        st1_b = s6._step_model_matured(m2, o0_b, batch=b0, y_ret=y_b, keep_grad=False)
        assert isinstance(st1_a, dict) and "_fm8_part_states" in st1_a
        st1_det = m1.detach_state(st1_a)
        assert isinstance(st1_det, dict) and "_fm8_part_states" in st1_det
        torch.manual_seed(303)
        o1_a = m1.forward_session(b1, state=st1_a)
        torch.manual_seed(303)
        o1_b = m2.forward_session(b1, state=st1_b)
        own_d = float((o1_a["alpha"][:4] - o1_b["alpha"][:4]).abs().max().item())
        bleed_35 = float((o1_a["alpha"][4:6] - o1_b["alpha"][4:6]).abs().max().item())
        pad_m = float(o1_b["alpha"][6:].abs().max().item())
        assert own_d > 0.0, f"{cid} multi-partition step_matured own_delta == 0"
        assert bleed_35 == 0.0, f"{cid} cross-partition bleed_35={bleed_35}"
        assert pad_m == 0.0, f"{cid} non-zero pad={pad_m}"

    # 3-step F4 multi-partition BPTT (keep_grad=True) -> all fast-weight/neuromod params live
    spec4 = s6.resolve_champion_spec("F4_super_champ", "US_2013", "US")
    m4, _ = s6.build_super_champion_model(
        spec4, dims=sp["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
    )
    m4.train()
    pids4 = torch.tensor([17, 17, 35, 35, 52, 52, -1, -1], dtype=torch.long)
    st4 = None
    loss4 = torch.zeros(())
    for t in range(3):
        bt = dict(sp["train"][t], fm8_partition_ids=pids4, horizon_mask=torch.ones(6))
        ot = m4.forward_session(bt, state=st4)
        loss4 = loss4 + ot["alpha"].pow(2).mean()
        st4 = s6._step_model_matured(m4, ot, batch=bt, y_ret=bt["target_returns"], keep_grad=True)
    loss4.backward()
    fw_names = [
        n
        for n, _ in m4.named_parameters()
        if any(k in n for k in ("neuromod_memory", "target_encoder", "fusion_proj"))
    ]
    dead4 = [
        n
        for n, p in m4.named_parameters()
        if n in fw_names and (p.grad is None or float(p.grad.abs().max().item()) == 0.0)
    ]
    assert len(fw_names) >= 13 and len(dead4) == 0, f"F4 dead fast weights: {dead4}"

    # N == 6 == n_horizons horizon_mask never sliced on any of F1..F5
    sp6 = s6.build_synthetic_regime_splits(
        "US_2013", n_train=2, n_val=1, n_cal=1, n_eval=1, n_assets=6, seed=9
    )
    b6 = dict(
        sp6["train"][0],
        fm8_partition_ids=torch.tensor([17, 17, 35, 35, -1, -1], dtype=torch.long),
        horizon_mask=torch.ones(6, dtype=torch.float32),
    )
    for cid in fams:
        spec = s6.resolve_champion_spec(cid, "US_2013", "US")
        m6, _ = s6.build_super_champion_model(
            spec, dims=sp6["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
        )
        m6.eval()
        o6 = m6.forward_session(b6, state=None)
        assert o6["alpha"].shape == (6, 6) and torch.isfinite(o6["alpha"]).all()


def test_pass3_denoise_v2_dynamic_asset_ids_pad_splits_monotonic_and_t1() -> None:
    """#2745 P1-1 + #2737 P1-03/P2-03 + #2756 P2-3: dynamic asset_ids, PAD=-1, val/cal/eval, T=1."""
    import scripts.train_and_certify_5families_fp32 as s6

    sp = s6.build_synthetic_regime_splits(
        "US_2013", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=8, seed=13
    )
    all_orig = sp["train"] + sp["val"] + sp["cal"] + sp["eval"]
    for idx, sess in enumerate(all_orig):
        if idx % 2 == 0:
            sess["asset_ids"] = torch.tensor([10, 11, 12, 20, 21, 22, -1, -1], dtype=torch.long)
            sess["fm8_partition_ids"] = torch.tensor(
                [17, 17, 17, 35, 35, 35, -1, -1], dtype=torch.long
            )
        else:
            sess["asset_ids"] = torch.tensor([22, 21, 20, 12, 11, 10, -1, -1], dtype=torch.long)
            sess["fm8_partition_ids"] = torch.tensor(
                [35, 35, 35, 17, 17, 17, -1, -1], dtype=torch.long
            )
    orig_snap = [s["prices"].clone() for s in all_orig]

    def _clone_splits(src: dict[str, object]) -> dict[str, object]:
        return {
            k: (
                [
                    {
                        kk: (vv.clone() if isinstance(vv, torch.Tensor) else vv)
                        for kk, vv in s.items()
                    }
                    for s in v
                ]
                if isinstance(v, list)
                else v
            )
            for k, v in src.items()
        }

    sp_shock = _clone_splits(sp)
    for sess in sp_shock["train"] + sp_shock["val"] + sp_shock["cal"] + sp_shock["eval"]:
        m35 = sess["fm8_partition_ids"] == 35
        sess["prices"][m35, 0] += 500.0

    tr1, va1, ca1, ev1, inf1 = s6._apply_denoise_v2_to_splits(
        train_s=sp["train"],
        val_s=sp["val"],
        cal_s=sp["cal"],
        eval_s=sp["eval"],
        family_id="F1",
        market="US",
    )
    tr2, va2, ca2, ev2, _ = s6._apply_denoise_v2_to_splits(
        train_s=sp_shock["train"],
        val_s=sp_shock["val"],
        cal_s=sp_shock["cal"],
        eval_s=sp_shock["eval"],
        family_id="F1",
        market="US",
    )
    # Zero caller splits mutation
    for s_cur, p_ref in zip(all_orig, orig_snap, strict=True):
        assert torch.equal(s_cur["prices"].view(torch.int32), p_ref.view(torch.int32))
    # Zero cross-partition bleed on permuted asset_ids & untouched PAD=-1 rows across ALL splits
    assert inf1["denoise_v2_splits_applied"] == ["train", "val", "cal", "eval"]
    for s1, s2 in zip(tr1 + va1 + ca1 + ev1, tr2 + va2 + ca2 + ev2, strict=True):
        m17 = s1["fm8_partition_ids"] == 17
        assert float((s1["prices"][m17, 0] - s2["prices"][m17, 0]).abs().max().item()) == 0.0
        mpad = s1["fm8_partition_ids"] == -1
        assert torch.equal(s1["prices"][mpad, 0], s2["prices"][mpad, 0])
    # Eval split genuinely denoised (not left raw)
    assert (
        float((ev1[-1]["prices"][:6, 0] - sp["eval"][-1]["prices"][:6, 0]).abs().max().item())
        > 1e-4
    )

    # Out-of-order day_int fails closed
    sp_bad = _clone_splits(sp)
    sp_bad["train"][2]["day_int"] = sp_bad["train"][0]["day_int"]
    with pytest.raises(ValueError, match=r"strictly monotonically increasing day_int"):
        s6._apply_denoise_v2_to_splits(
            train_s=sp_bad["train"],
            val_s=sp_bad["val"],
            cal_s=sp_bad["cal"],
            eval_s=sp_bad["eval"],
            family_id="F1",
            market="US",
        )

    # Per-asset FM-8 partition flip fails closed
    sp_flip = _clone_splits(sp)
    sp_flip["train"][1]["fm8_partition_ids"] = torch.tensor(
        [17, 17, 17, 35, 35, 35, -1, -1], dtype=torch.long
    )
    with pytest.raises(ValueError, match=r"FM-8 partition flip"):
        s6._apply_denoise_v2_to_splits(
            train_s=sp_flip["train"],
            val_s=sp_flip["val"],
            cal_s=sp_flip["cal"],
            eval_s=sp_flip["eval"],
            family_id="F1",
            market="US",
        )

    # T=1 succeeds & rejects bfloat16 prices fail-closed
    _, _, _, _, inf_t1 = s6._apply_denoise_v2_to_splits(
        train_s=sp["train"][:1], val_s=[], cal_s=None, eval_s=[], family_id="F1", market="US"
    )
    assert inf_t1["denoise_v2_applied"] is True and len(inf_t1["denoise_v2_audit_sha256"]) == 64
    s_bf16 = [dict(sp["train"][0], prices=sp["train"][0]["prices"].to(torch.bfloat16))]
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        s6._apply_denoise_v2_to_splits(
            train_s=s_bf16, val_s=[], cal_s=None, eval_s=[], family_id="F1", market="US"
        )


def test_pass3_fixed_head_dim_5families_native_bundle_fe2_and_active_organs(tmp_path: Path) -> None:
    """#2756 P1-4/P2-1/P2-2: fixed_head_dim F1..F5, F6 fail-closed, FE-2, active V15 organs."""
    import scripts.train_and_certify_5families_fp32 as s6

    sp = s6.build_synthetic_regime_splits(
        "US_2013", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=8, seed=7
    )
    for cid in [
        "F1_super_champ",
        "F2_holonic_apex",
        "F3_super_champ",
        "F4_super_champ",
        "F5_apex_ultimate_sota",
    ]:
        spec = s6.resolve_champion_spec(cid, "US_2013", "US")
        m0, _ = s6.build_super_champion_model(
            spec,
            dims=sp["dims"],
            market="US",
            hidden_dim=32,
            is_cuda=False,
            seed=42,
            fixed_head_dim=0,
        )
        m8, _ = s6.build_super_champion_model(
            spec,
            dims=sp["dims"],
            market="US",
            hidden_dim=32,
            is_cuda=False,
            seed=42,
            fixed_head_dim=4,
        )
        h0 = sorted(
            {
                getattr(mod, "n_heads", getattr(mod, "num_heads", None))
                for _, mod in m0.named_modules()
                if hasattr(mod, "n_heads") or hasattr(mod, "num_heads")
            }
        )
        h8 = sorted(
            {
                getattr(mod, "n_heads", getattr(mod, "num_heads", None))
                for _, mod in m8.named_modules()
                if hasattr(mod, "n_heads") or hasattr(mod, "num_heads")
            }
        )
        assert 8 in h8 and h0 != h8, f"{cid} fixed_head_dim=4 did not change heads: {h0} vs {h8}"

    spec1 = s6.resolve_champion_spec("F1_super_champ", "US_2013", "US")
    with pytest.raises(ValueError, match=r"must evenly divide hidden_dim"):
        s6.build_super_champion_model(
            spec1,
            dims=sp["dims"],
            market="US",
            hidden_dim=32,
            is_cuda=False,
            seed=42,
            fixed_head_dim=5,
        )

    with pytest.raises(ValueError, match=r"STRICT_5_FAMILY_BOUNDARY"):
        s6.build_v15_native_bundle(hidden_dim=32, family_id="F6", enabled=True)

    bad_dtypes = [torch.bfloat16, torch.float16, torch.complex64]
    f8 = getattr(torch, "float8_e4m3fn", None)
    if f8 is not None:
        bad_dtypes.append(f8)
    for dt in bad_dtypes:
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            s6.apply_fe2_scale_only_causal_revin(torch.zeros((4, 2), dtype=dt), enabled=False)
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            s6.compute_fe3_devolatilized_qis_cov(torch.zeros((4, 2), dtype=dt))

    bw = s6.build_blackwell_profile("cpu", precision="fp32_strict", use_sm120_split_cap=True)
    rec_off = s6.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="US_2013",
        splits=sp,
        bw_profile=bw,
        device_str="cpu",
        hidden_dim=32,
        epochs=1,
        seed=42,
        jsonl_path=tmp_path / "off.jsonl.gz",
        npz_dir=tmp_path / "npz_off",
        v15_native_mode=False,
    )
    rec_on = s6.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="US_2013",
        splits=sp,
        bw_profile=bw,
        device_str="cpu",
        hidden_dim=32,
        epochs=1,
        seed=42,
        jsonl_path=tmp_path / "on.jsonl.gz",
        npz_dir=tmp_path / "npz_on",
        v15_native_mode=True,
        v15_denoise_v2=True,
        fixed_head_dim=4,
    )
    assert rec_off["v15_native_telemetry"]["v15_organs_invoked_steps"] == 0
    tel_on = rec_on["v15_native_telemetry"]
    assert len(tel_on["v15_organs_invoked"]) == 4 and tel_on["v15_organs_invoked_steps"] > 0
    assert tel_on["fe2_revin_applied"] is True and tel_on["fe3_qis_cov_applied"] is True
    assert tel_on["denoise_v2_applied"] is True and rec_on["oos_nan_count"] == 0


def test_pass3_muon_nan_preservation_and_transient_recovery() -> None:
    """#2745 P1-2: zeropower preserves NaN; Muon optimizers recover from transient NaN."""
    from mars_titan.models.mmarrs.autotuner_sota import (
        MuonHybridOptimizer,
        zeropower_via_newtonschulz5,
    )
    from mars_titan.models.mmarrs.wave4_innovations_sota import ScheduleFreeMuonOptimizer

    g_nan = torch.randn((4, 4), dtype=torch.float32)
    g_nan[0, 0] = float("nan")
    u_nan = zeropower_via_newtonschulz5(g_nan, use_polar_express=True)
    assert torch.isnan(u_nan).any()
    u_zero = zeropower_via_newtonschulz5(torch.zeros((4, 4)), use_polar_express=True)
    assert float(u_zero.abs().max().item()) == 0.0

    for make_opt in (
        lambda p: ScheduleFreeMuonOptimizer(
            [p], lr=0.05, muon_momentum=0.95, use_polar_express=True
        ),
        lambda p: MuonHybridOptimizer(
            [{"params": [p], "use_muon": True, "lr": 0.05, "momentum": 0.95}]
        ),
    ):
        p_m = nn.Parameter(torch.randn((4, 4), dtype=torch.float32))
        opt = make_opt(p_m)
        p_m.grad = g_nan.clone()
        opt.step()
        w_after_nan = p_m.detach().clone()
        assert torch.isfinite(w_after_nan).all()
        for _ in range(3):
            p_m.grad = torch.ones((4, 4), dtype=torch.float32)
            opt.step()
        delta3 = float((p_m.detach() - w_after_nan).abs().max().item())
        assert torch.isfinite(p_m).all() and delta3 > 1e-3


def test_pass3_strict_fp32_whitelist_cognitive_core_hrr_and_ghrr() -> None:
    """#2745/#2756 P1-3: reject bf16/fp16/fp8/complex64 across cognitive_core & GHRR APIs."""
    from mars_titan.models.mmarrs.carbon_verified_winners import (
        ghrr_block_bind,
        ghrr_block_unbind,
        spin4_isoclinic_rotate,
    )
    from mars_titan.models.mmarrs.cognitive_core import (
        AdaptiveHaltGate,
        DifferentiableQuantToolbox,
        ToolRouter,
    )
    from mars_titan.models.mmarrs.hypergraph_hrr import HRRModernHopfieldMemory

    tb = DifferentiableQuantToolbox(hidden_dim=16, rmt_dim=5, horizons=(1, 5, 10, 21, 42, 63))
    tr_nt = ToolRouter(context_dim=8, n_tools=6, mode="no_tools")
    hg = AdaptiveHaltGate(hidden_dim=16, context_dim=8)
    hrr_empty = HRRModernHopfieldMemory(hidden_dim=16, max_slots=8)

    bad_dtypes = [torch.bfloat16, torch.float16, torch.complex64]
    f8 = getattr(torch, "float8_e4m3fn", None)
    if f8 is not None:
        bad_dtypes.append(f8)

    f32_16 = torch.ones((4, 16), dtype=torch.float32)
    f32_4 = torch.ones((4,), dtype=torch.float32)
    f32_8 = torch.ones((4, 8), dtype=torch.float32)
    f32_step = torch.ones((8,), dtype=torch.float32)

    for dt in bad_dtypes:
        bh = torch.ones((4, 16), dtype=dt)
        b6 = torch.ones((4, 6), dtype=dt)
        b8 = torch.ones((4, 8), dtype=dt)
        calls = [
            lambda bh=bh: tb.lookup_hrr_memory(bh, None),
            lambda bh=bh: tb.lookup_hrr_memory(f32_16, hrr_empty, regime_key=bh),
            lambda bh=bh: tb.lookup_hrr_memory(f32_16, hrr_empty, sector_key=bh),
            lambda bh=bh: tb.estimate_hypothesis(bh),
            lambda b6=b6: tb.verify_structure({"pred_return": b6, "alpha": b6, "vol_pred": b6}),
            lambda b6=b6: tb.check_epistemic_risk(
                {"pred_return": b6, "alpha": b6, "vol_pred": b6, "epistemic_error": b6}
            ),
            lambda b8=b8: tr_nt(b8, 0),
            lambda bh=bh: hg(bh, f32_4, f32_4, f32_4, f32_8, f32_step),
            lambda bh=bh: ghrr_block_bind(bh, f32_16),
            lambda bh=bh: ghrr_block_unbind(f32_16, bh),
            lambda bh=bh: spin4_isoclinic_rotate(bh, f32_8),
        ]
        for fn in calls:
            with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
                fn()


@given(
    y_val=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    q_mid=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    shock=st.floats(min_value=10.0, max_value=1e4, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, max_examples=12, deadline=None)
def test_hypothesis_pass3_crps_tie_masses_and_dca_regime_isolation(
    y_val: float, q_mid: float, shock: float
) -> None:
    """#2756 P1-2 & P2-4: exact O(Q^2) dCRPS/dmasses on ties + 0.000e+00 DCA regime bleed."""
    from mars_titan.models.mmarrs.deep_cross_attention_sota import _reduce_regime_vec_1d
    from mars_titan.models.mmarrs.omni_5family_grand_synthesis_sota import (
        exact_discrete_crps_oq_fp64,
    )

    masses_list = [0.1, 0.2, 0.4, 0.2, 0.1]
    for q_list in (
        [q_mid] * 5,
        [q_mid - 0.3, q_mid, q_mid, q_mid, q_mid + 0.5],
    ):
        q1 = torch.tensor(q_list, dtype=torch.float64, requires_grad=True)
        m1 = torch.tensor(masses_list, dtype=torch.float64, requires_grad=True)
        y_t = torch.tensor(y_val, dtype=torch.float64)
        c1 = exact_discrete_crps_oq_fp64(q1, m1, y_t)
        c1.backward()

        q2 = torch.tensor(q_list, dtype=torch.float64, requires_grad=True)
        m2 = torch.tensor(masses_list, dtype=torch.float64, requires_grad=True)
        p2 = m2 / m2.sum()
        c2 = (p2 * (q2 - y_t).abs()).sum() - 0.5 * (
            p2[:, None] * p2[None, :] * (q2[:, None] - q2[None, :]).abs()
        ).sum()
        c2.backward()
        assert abs(float(c1.detach().item() - c2.detach().item())) <= 1e-13
        assert q1.grad is not None and q2.grad is not None
        assert m1.grad is not None and m2.grad is not None
        assert float((q1.grad - q2.grad).abs().max().item()) <= 1e-13
        assert float((m1.grad - m2.grad).abs().max().item()) <= 1e-13

    rv_a = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [10.0, 20.0], [30.0, 40.0], [5.0, 6.0]],
        dtype=torch.float32,
    )
    rv_b = rv_a.clone()
    rv_b[2:] = rv_b[2:] + float(shock)
    pids = torch.tensor([17, 17, 35, 35, -1], dtype=torch.long)
    ra = _reduce_regime_vec_1d(rv_a, device=rv_a.device, dtype=rv_a.dtype, fm8_partition_id=pids)
    rb = _reduce_regime_vec_1d(rv_b, device=rv_b.device, dtype=rv_b.dtype, fm8_partition_id=pids)
    assert float((ra[:2] - rb[:2]).abs().max().item()) == 0.0
    assert float(ra[4].abs().max().item()) == 0.0 and float(rb[4].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# Pass-4 (#2790): deepcopy isolation, t=0->t=1 FM-8 transitions, native mode
# FM-8 + era honesty + F4 DCA V15, Muon AdamW NaN, #1934 whitelist, F3 QKV
# isolation, denoise/FE2 edge cases, CRPS unsorted guard
# ---------------------------------------------------------------------------


def test_pass4_deepcopy_isolation_all_5families_and_native_organs() -> None:
    """#2790 Item 1: 100% deepcopy isolation across F1..F5 incl. native organs & step_matured."""
    import copy

    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import (
        configure_dual_blackwell_fidelity,
    )

    configure_dual_blackwell_fidelity("strict_fp32")
    sp = s6.build_synthetic_regime_splits(
        "US_2015", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=8, seed=7
    )
    b_mix = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sp["train"][0].items()
    }
    b_mix["fm8_partition_ids"] = torch.tensor([17, 17, 17, 17, 35, 35, 35, 35], dtype=torch.long)
    b_mix["asset_ids"] = torch.arange(8, dtype=torch.long)
    b_mix["horizon_mask"] = torch.ones(6, dtype=torch.float32)
    b_mix["day_int"] = 16436

    for fam in (
        "F1_super_champ",
        "F2_holonic_apex",
        "F3_super_champ",
        "F4_super_champ",
        "F5_apex_ultimate_sota",
    ):
        spec = s6.resolve_champion_spec(fam, "US_2015", "US")
        m1, _ = s6.build_super_champion_model(
            spec, dims=sp["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
        )
        vb = s6.build_v15_native_bundle(
            enabled=True, family_id=fam[:2], hidden_dim=32, n_horizons=6
        )
        m1.v15_native_organs = torch.nn.ModuleDict(vb["v15_organs"])
        s6._install_v15_native_organs_hook(m1, v15_bundle=vb, market="US", telemetry={})
        m1.eval()
        m2 = copy.deepcopy(m1)

        with torch.no_grad():
            y1_0 = m1.forward_session(b_mix)["alpha"].clone()
            y2_0 = m2.forward_session(b_mix)["alpha"].clone()
            assert float((y1_0 - y2_0).abs().max().item()) == 0.0

            for p in m2.v15_native_organs.parameters():
                p.add_(0.25)
            y1_org = m1.forward_session(b_mix)["alpha"].clone()
            y2_org = m2.forward_session(b_mix)["alpha"].clone()
            assert float((y2_org - y2_0).abs().max().item()) > 0.0
            assert float((y1_org - y1_0).abs().max().item()) == 0.0

            for p in m2.parameters():
                p.add_(0.5)
            y1_p = m1.forward_session(b_mix)["alpha"].clone()
            y2_p = m2.forward_session(b_mix)["alpha"].clone()
            assert float((y2_p - y2_0).abs().max().item()) > 0.0
            assert float((y1_p - y1_0).abs().max().item()) == 0.0

        m2.train()
        o2 = m2.forward_session(b_mix)
        _ = s6._step_model_matured(
            m2, o2, batch=b_mix, y_ret=b_mix["target_returns"], keep_grad=False
        )
        with torch.no_grad():
            y1_sm = m1.forward_session(b_mix)["alpha"].clone()
            assert float((y1_sm - y1_0).abs().max().item()) == 0.0


def test_pass4_fm8_t0_single_to_t1_padded_and_multipart_transition_5families() -> None:
    """#2790 Item 2: t=0 single-part -> t=1 padded/multi preserves own state & 0.0 bleed."""
    import copy

    import scripts.train_and_certify_5families_fp32 as s6

    sp = s6.build_synthetic_regime_splits(
        "US_2015", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=8, seed=7
    )

    def _mk(idx: int, pids: list[int], shock: bool = False) -> dict[str, object]:
        b = {
            k: (v.clone() if isinstance(v, torch.Tensor) else v)
            for k, v in sp["train"][idx].items()
        }
        b["fm8_partition_ids"] = torch.tensor(pids, dtype=torch.long)
        b["asset_ids"] = torch.arange(8, dtype=torch.long)
        b["horizon_mask"] = torch.ones(6, dtype=torch.float32)
        if shock:
            b["prices"] = b["prices"] + 50.0
            b["target_returns"] = b["target_returns"] + 50.0
        return b

    b0_base, b0_shk = _mk(0, [17] * 8, False), _mk(0, [17] * 8, True)
    b1_pad = _mk(1, [17] * 6 + [-1] * 2, False)
    b1_mul = _mk(1, [17] * 4 + [35] * 4, False)

    for fam in (
        "F1_super_champ",
        "F2_holonic_apex",
        "F3_super_champ",
        "F4_super_champ",
        "F5_apex_ultimate_sota",
    ):
        spec = s6.resolve_champion_spec(fam, "US_2015", "US")
        m_base, _ = s6.build_super_champion_model(
            spec, dims=sp["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
        )
        m_shk = copy.deepcopy(m_base)
        m_base.train()
        m_shk.train()
        with torch.no_grad():
            torch.manual_seed(11)
            o0_b = m_base.forward_session(b0_base, state=None)
            torch.manual_seed(12)
            st0_b = s6._step_model_matured(
                m_base, o0_b, batch=b0_base, y_ret=b0_base["target_returns"], keep_grad=False
            )
            torch.manual_seed(11)
            o0_s = m_shk.forward_session(b0_shk, state=None)
            torch.manual_seed(12)
            st0_s = s6._step_model_matured(
                m_shk, o0_s, batch=b0_shk, y_ret=b0_shk["target_returns"], keep_grad=False
            )

            torch.manual_seed(21)
            a_pad_b = m_base.forward_session(b1_pad, state=st0_b)["alpha"]
            torch.manual_seed(21)
            a_pad_s = m_shk.forward_session(b1_pad, state=st0_s)["alpha"]
            assert float((a_pad_s[:6] - a_pad_b[:6]).abs().max().item()) > 0.0
            assert float(a_pad_b[6:].abs().max().item()) == 0.0
            assert float(a_pad_s[6:].abs().max().item()) == 0.0

            torch.manual_seed(31)
            a_mul_b = m_base.forward_session(b1_mul, state=st0_b)["alpha"]
            torch.manual_seed(31)
            a_mul_s = m_shk.forward_session(b1_mul, state=st0_s)["alpha"]
            assert float((a_mul_s[:4] - a_mul_b[:4]).abs().max().item()) > 0.0
            assert float((a_mul_s[4:] - a_mul_b[4:]).abs().max().item()) == 0.0

    # F4 3-step BPTT across single -> padded -> multi must keep 100% of neuromod_memory live
    spec4 = s6.resolve_champion_spec("F4_super_champ", "US_2015", "US")
    m4, _ = s6.build_super_champion_model(
        spec4, dims=sp["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
    )
    m4.train()
    st = None
    out_t: dict[str, object] = {}
    for bt in (b0_base, b1_pad, _mk(2, [17] * 4 + [35] * 4, False)):
        out_t = m4.forward_session(bt, state=st)
        st = s6._step_model_matured(m4, out_t, batch=bt, y_ret=bt["target_returns"], keep_grad=True)
    out_t["alpha"].pow(2).mean().backward()
    mem_ps = [p for n, p in m4.named_parameters() if "neuromod_memory" in n and p.requires_grad]
    assert len(mem_ps) > 0
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0
        for p in mem_ps
    )


def test_pass4_v15_native_mode_fm8_bleed_era_honesty_and_f4_trial(tmp_path: Path) -> None:
    """#2790 Item 3: 0.0 native FM-8 bleed, all eras/CRSP-18 honest, F4 DCA native trial."""
    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import (
        configure_dual_blackwell_fidelity,
    )

    configure_dual_blackwell_fidelity("strict_fp32")
    sp = s6.build_synthetic_regime_splits(
        "US_2015", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=8, seed=7
    )

    def _mk(pids: list[int], day_int: int, shock_35: bool = False) -> dict[str, object]:
        b = {
            k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sp["train"][0].items()
        }
        b["fm8_partition_ids"] = torch.tensor(pids, dtype=torch.long)
        b["asset_ids"] = torch.arange(8, dtype=torch.long)
        b["horizon_mask"] = torch.ones(6, dtype=torch.float32)
        b["day_int"] = day_int
        if shock_35:
            b["prices"][4:] = b["prices"][4:] + 200.0
        return b

    b_a = _mk([17, 17, 17, 17, 35, 35, 35, 35], 16436, False)
    b_b = _mk([17, 17, 17, 17, 35, 35, 35, 35], 16436, True)
    for fam in (
        "F1_super_champ",
        "F2_holonic_apex",
        "F3_super_champ",
        "F4_super_champ",
        "F5_apex_ultimate_sota",
    ):
        spec = s6.resolve_champion_spec(fam, "US_2015", "US")
        m, _ = s6.build_super_champion_model(
            spec, dims=sp["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
        )
        vb = s6.build_v15_native_bundle(
            enabled=True, family_id=fam[:2], hidden_dim=32, n_horizons=6
        )
        m.v15_native_organs = torch.nn.ModuleDict(vb["v15_organs"])
        with torch.no_grad():
            for p in m.v15_native_organs.parameters():
                p.add_(0.15)
        tel: dict[str, object] = {}
        s6._install_v15_native_organs_hook(m, v15_bundle=vb, market="US", telemetry=tel)
        m.eval()
        with torch.no_grad():
            ya = m.forward_session(b_a)["alpha"]
            yb = m.forward_session(b_b)["alpha"]
            assert float((ya[:4] - yb[:4]).abs().max().item()) == 0.0
            for pids_t, day_t in (
                ([18] * 8, 16436),
                ([35] * 8, 15706),
                ([35] * 8, 17532),
                ([52] * 8, 18262),
            ):
                ot = m.forward_session(_mk(pids_t, day_t))
                assert torch.isfinite(ot["alpha"]).all()
        assert tel["v15_organs_invoked"] == [
            "dual_ssa_bridge",
            "era_adapter",
            "unified_horizon_head",
            "v15_coupling",
        ]

    bw = s6.build_blackwell_profile("cpu", precision="fp32_strict", use_sm120_split_cap=True)
    for reg_t in ("US_2015", "CN_2013"):
        sp_r = s6.build_synthetic_regime_splits(
            reg_t, n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=8, seed=11
        )
        res = s6.run_super_champion_trial(
            champion_id="F4_super_champ",
            regime=reg_t,
            splits=sp_r,
            bw_profile=bw,
            device_str="cpu",
            hidden_dim=32,
            epochs=1,
            seed=42,
            jsonl_path=tmp_path / f"f4_{reg_t}.jsonl.gz",
            npz_dir=tmp_path / f"npz_{reg_t}",
            v15_native_mode=True,
            v15_denoise_v2=True,
        )
        tel_r = res["v15_native_telemetry"]
        assert tel_r["v15_organs_invoked"] == [
            "dual_ssa_bridge",
            "era_adapter",
            "unified_horizon_head",
            "v15_coupling",
        ]
        assert tel_r["denoise_v2_applied"] is True


def test_pass4_muon_adamw_nan_immunity_and_strict_fp32_whitelist_complete() -> None:
    """#2790 Items 4 & 5: Muon AdamW NaN recovery + complete #1934 whitelist."""
    from mars_titan.models.mmarrs.autotuner_sota import MuonHybridOptimizer
    from mars_titan.models.mmarrs.carbon_verified_winners import (
        CliffordRotorMoEAdapter,
        CognitiveToolsV3Expansion,
        GHRRSpectralMixAdapter,
        SigmoidLossFreeFactorMoE,
        WhitenedOrthoAlphaHead,
    )
    from mars_titan.models.mmarrs.cognitive_core import (
        DifferentiableQuantToolbox,
        TitansCognitiveCore,
    )
    from mars_titan.models.mmarrs.hypergraph_hrr import (
        HolographicBrain3L,
        HRRModernHopfieldMemory,
        RMTSpilloverHypergraph,
    )
    from mars_titan.models.mmarrs.mor_loom_pc import _sparsemax

    w_mat = torch.nn.Parameter(torch.randn(8, 8))
    b_vec = torch.nn.Parameter(torch.randn(8))
    opt = MuonHybridOptimizer(
        [
            {"params": [w_mat], "use_muon": True, "lr": 1e-2},
            {"params": [b_vec], "use_muon": False, "lr": 1e-2},
        ]
    )
    w_mat.grad = torch.full_like(w_mat, 0.1)
    b_vec.grad = torch.full_like(b_vec, 0.1)
    opt.step()
    b_snap = b_vec.detach().clone()
    m_snap = opt.state[b_vec]["exp_avg"].clone()
    v_snap = opt.state[b_vec]["exp_avg_sq"].clone()

    w_mat.grad = torch.full_like(w_mat, float("nan"))
    b_vec.grad = torch.full_like(b_vec, float("nan"))
    opt.step()
    assert torch.isfinite(b_vec).all() and torch.equal(b_vec.detach(), b_snap)
    assert torch.equal(opt.state[b_vec]["exp_avg"], m_snap)
    assert torch.equal(opt.state[b_vec]["exp_avg_sq"], v_snap)

    w_mat.grad = torch.full_like(w_mat, 0.1)
    b_vec.grad = torch.full_like(b_vec, 0.1)
    opt.step()
    assert torch.isfinite(b_vec).all() and not torch.equal(b_vec.detach(), b_snap)

    tb = DifferentiableQuantToolbox(16, toolbox_version="v2_10tools")
    cog = TitansCognitiveCore(16, context_dim=8)
    hg = RMTSpilloverHypergraph(16, n_hyperedges=4, rmt_dim=4)
    hrr = HRRModernHopfieldMemory(16, max_slots=8, k_proto=2)
    hb3 = HolographicBrain3L(16, n_modalities=5, regime_dim=8, rmt_dim=4)
    wh = WhitenedOrthoAlphaHead(16)
    gh = GHRRSpectralMixAdapter(16, 8)
    cl = CliffordRotorMoEAdapter(16, 8)
    sm = SigmoidLossFreeFactorMoE(16, 8)
    cv3 = CognitiveToolsV3Expansion(16, 8)
    for dt_bad in (torch.float16, torch.bfloat16):
        calls = [
            lambda dt=dt_bad: _sparsemax(torch.randn(4, 4, dtype=dt)),
            lambda dt=dt_bad: hg(torch.randn(4, 16, dtype=dt)),
            lambda dt=dt_bad: hrr.store(torch.randn(4, 16, dtype=dt), torch.randn(4, 16)),
            lambda dt=dt_bad: hrr.retrieve(torch.randn(4, 16, dtype=dt)),
            lambda dt=dt_bad: hb3(torch.randn(4, 5, 16, dtype=dt), torch.ones(4, 5)),
            lambda dt=dt_bad: wh(torch.randn(4, 16, dtype=dt)),
            lambda dt=dt_bad: gh(torch.randn(4, 16, dtype=dt), torch.randn(4, 8)),
            lambda dt=dt_bad: cl(torch.randn(4, 16, dtype=dt), torch.randn(4, 8)),
            lambda dt=dt_bad: sm(torch.randn(4, 16, dtype=dt), torch.randn(4, 8)),
            lambda dt=dt_bad: cv3(torch.randn(4, 16, dtype=dt), context=torch.randn(4, 8)),
            lambda dt=dt_bad: tb.run_portfolio_feasibility(torch.randn(4, dtype=dt)),
            lambda dt=dt_bad: tb.run_scratchpad_ops(
                torch.randn(4, 16), torch.randn(8, 16, dtype=dt)
            ),
            lambda dt=dt_bad: tb.derive_sector_key(
                exposures=torch.randn(4, 4, dtype=dt),
                device=torch.device("cpu"),
                dtype=torch.float32,
            ),
            lambda dt=dt_bad: DifferentiableQuantToolbox.decompose_factors(
                torch.randn(4, 16), exposures=torch.randn(4, 4, dtype=dt)
            ),
            lambda dt=dt_bad: tb.run_hypergraph_spillover(
                torch.randn(4, 16), rmt_loadings=torch.randn(4, 8, dtype=dt)
            ),
            lambda dt=dt_bad: tb.calibrate_cross_sectional_ranks(
                torch.randn(4), torch.randn(4, dtype=dt)
            ),
            lambda dt=dt_bad: cog(torch.randn(4, 16), torch.randn(4, 8, dtype=dt)),
        ]
        for fn in calls:
            with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
                fn()


def test_pass4_unwrapped_f3_dca_fm8_isolation_and_denoise_fe2_edge_cases() -> None:
    """#2790 Items 6 & 7: unwrapped F3 DCA 0.0 bleed + denoise/FE2 edge-case fail-closed."""
    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.models.mmarrs.deep_cross_attention_sota import _run_xasset_attn_qkv
    from mars_titan.v15.data_pipeline.causal_denoising_innovations_v2 import SealViolationError
    from mars_titan.v15.tier_b.intra_family_deep_coupling import V15CouplingContext

    sp = s6.build_synthetic_regime_splits(
        "US_2015", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=8, seed=7
    )
    spec3 = s6.resolve_champion_spec("F3_super_champ", "US_2015", "US")
    m3, _ = s6.build_super_champion_model(
        spec3, dims=sp["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
    )
    m3.eval()
    rc3 = m3.recursive_core
    torch.manual_seed(9)
    hq = torch.randn(8, 32)
    hk = torch.randn(8, 32)
    hv = torch.randn(8, 32)
    ctx = torch.randn(8, 8)
    reg_a = torch.randn(8, 8)
    reg_b = reg_a.clone()
    reg_b[4:] = reg_b[4:] + 500.0
    pids = torch.tensor([17, 17, 17, 17, 35, 35, 35, 35], dtype=torch.long)
    with torch.no_grad():
        oa, _ = _run_xasset_attn_qkv(
            rc3.cross_asset_attn, hq, hk, hv, regime_vec=reg_a, fm8_partition_id=pids
        )
        ob, _ = _run_xasset_attn_qkv(
            rc3.cross_asset_attn, hq, hk, hv, regime_vec=reg_b, fm8_partition_id=pids
        )
        assert float((oa[:4] - ob[:4]).abs().max().item()) == 0.0
        ra = rc3(
            hq,
            ctx,
            head=m3.head,
            verifier=m3.verifier,
            regime_vec=reg_a,
            v15_context=V15CouplingContext(enabled=False, fm8_partition_id=pids),
        )
        rb = rc3(
            hq,
            ctx,
            head=m3.head,
            verifier=m3.verifier,
            regime_vec=reg_b,
            v15_context=V15CouplingContext(enabled=False, fm8_partition_id=pids),
        )
        assert float((ra["final_hidden"][:4] - rb["final_hidden"][:4]).abs().max().item()) == 0.0
        assert (
            float(
                (ra["final_pred"]["alpha"][:4] - rb["final_pred"]["alpha"][:4]).abs().max().item()
            )
            == 0.0
        )

    def _mk_s(idx: int, day_int: int | None, pids_v: object = None) -> dict[str, object]:
        s_d = {
            k: (v.clone() if isinstance(v, torch.Tensor) else v)
            for k, v in sp["train"][idx].items()
        }
        s_d["asset_ids"] = torch.arange(8, dtype=torch.long)
        if day_int is not None:
            s_d["day_int"] = day_int
        else:
            s_d.pop("day_int", None)
        if pids_v is not None:
            s_d["fm8_partition_ids"] = pids_v
        return s_d

    tr_s = [_mk_s(0, 16436, [17] * 8), _mk_s(1, 16437, [17] * 8)]
    va_s = [_mk_s(2, 16438, [17] * 8)]
    ev_s = [_mk_s(3, 16439, [17] * 8)]
    _, o_va, o_ca, _, _ = s6._apply_denoise_v2_to_splits(
        train_s=tr_s, val_s=va_s, cal_s=[], eval_s=ev_s, family_id="F1", market="US"
    )
    assert len(o_ca) == len(o_va) == 1
    _, o_va2, o_ca2, _, _ = s6._apply_fe2_revin_to_splits(
        train_s=tr_s,
        val_s=va_s,
        cal_s=[],
        eval_s=ev_s,
        fe2_fn=s6.apply_fe2_scale_only_causal_revin,
        device=torch.device("cpu"),
    )
    assert len(o_ca2) == len(o_va2) == 1

    with pytest.raises(SealViolationError, match=r"MODE_A_PRE2024 seal violation"):
        s6._apply_denoise_v2_to_splits(
            train_s=[_mk_s(0, 19723, [17] * 8), _mk_s(1, None, [17] * 8)],
            val_s=[],
            cal_s=None,
            eval_s=[],
            family_id="F1",
            market="US",
        )
    with pytest.raises(ValueError, match=r"Malformed fm8_partition_ids"):
        s6._apply_denoise_v2_to_splits(
            train_s=[_mk_s(0, 16436, torch.tensor(17))],
            val_s=[],
            cal_s=None,
            eval_s=[],
            family_id="F1",
            market="US",
        )
    with pytest.raises(ValueError, match=r"Malformed fm8_partition_ids"):
        s6._apply_denoise_v2_to_splits(
            train_s=[_mk_s(0, 16436, [17, 17, 17])],
            val_s=[],
            cal_s=None,
            eval_s=[],
            family_id="F1",
            market="US",
        )
    with pytest.raises(ValueError, match=r"ILLEGAL_FM8_PARTITION_ID"):
        s6._apply_denoise_v2_to_splits(
            train_s=[_mk_s(0, 16436, [19] * 8)],
            val_s=[],
            cal_s=None,
            eval_s=[],
            family_id="F1",
            market="US",
        )


@given(
    a=st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    gap=st.floats(min_value=1e-3, max_value=2.0, allow_nan=False, allow_infinity=False),
    y_val=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    grad_s=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, max_examples=12, deadline=None)
def test_hypothesis_pass4_crps_unsorted_guard_and_muon_adamw_recovery(
    a: float, gap: float, y_val: float, grad_s: float
) -> None:
    """#2790 Items 4 & 8: CRPS rejects unsorted quantiles when sort_quantiles=False + Muon AdamW."""
    from mars_titan.models.mmarrs.autotuner_sota import MuonHybridOptimizer
    from mars_titan.models.mmarrs.omni_5family_grand_synthesis_sota import (
        exact_discrete_crps_oq_fp64,
    )

    q_bad = torch.tensor([[a + gap, a, a + 2.0 * gap]], dtype=torch.float64)
    masses = torch.full((1, 3), 1.0 / 3.0, dtype=torch.float64)
    y_t = torch.tensor([y_val], dtype=torch.float64)
    with pytest.raises(ValueError, match=r"monotonically non-decreasing"):
        exact_discrete_crps_oq_fp64(q_bad, masses, y_t, sort_quantiles=False)
    c_sorted = exact_discrete_crps_oq_fp64(q_bad, masses, y_t, sort_quantiles=True)
    assert torch.isfinite(c_sorted).all() and float(c_sorted.item()) >= 0.0

    b_p = torch.nn.Parameter(torch.full((4,), float(a), dtype=torch.float32))
    opt = MuonHybridOptimizer([{"params": [b_p], "use_muon": False, "lr": 1e-2}])
    b_p.grad = torch.full_like(b_p, float(grad_s))
    opt.step()
    snap_p = b_p.detach().clone()
    b_p.grad = torch.tensor([float("nan"), float("inf"), -float("inf"), 0.0], dtype=torch.float32)
    opt.step()
    assert torch.isfinite(b_p).all() and torch.equal(b_p.detach(), snap_p)
    assert torch.isfinite(opt.state[b_p]["exp_avg"]).all()
    assert torch.isfinite(opt.state[b_p]["exp_avg_sq"]).all()


# ===========================================================================
# PASS-5 DETERMINISTIC REGRESSION & HYPOTHESIS SUITE (#2826 / #2823 / #2825 / #2818)
# ===========================================================================


_P5_MMARRS_DIR = Path(__file__).resolve().parents[2] / "src" / "mars_titan" / "models" / "mmarrs"
_P5_DCA_PROD_FILES: tuple[Path, ...] = (
    _P5_MMARRS_DIR / "deep_cross_attention_sota.py",
    _P5_MMARRS_DIR / "mor_loom_pc.py",
    _P5_MMARRS_DIR / "cognitive_core.py",
)
_P5_FORBIDDEN_1934_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.complex64,
    torch.complex128,
)


def _p5_max_abs(t: torch.Tensor) -> float:
    return float(t.detach().abs().max().item())


def _p5_make_forbidden_tensor(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    base = torch.ones(shape, dtype=torch.float32)
    if dtype in (torch.complex64, torch.complex128):
        cplx_dt = torch.float32 if dtype == torch.complex64 else torch.float64
        return torch.complex(base.to(dtype=cplx_dt), 0.5 * base.to(dtype=cplx_dt))
    return base.to(dtype=dtype)


# ---------------------------------------------------------------------------
# 1. Task 1: Unwrapped F3 DCA (_f3_dca_forward) + mor_loom_pc Zero-Bleed & Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_diff_xasset", [False, True])
@pytest.mark.parametrize("dca_mode", ["dca_attn_qkv", "grn_v3_dynamic", "std_res"])
@pytest.mark.parametrize("use_mhc", [False, True])
def test_f3_dca_unwrapped_fm8_zero_bleed_and_pad_zero_eval_and_train(
    use_diff_xasset: bool,
    dca_mode: str,
    use_mhc: bool,
) -> None:
    """Exposures+rmt_loadings with fm8=[17,17,17,17,35,35,-1,-1], +500 shock -> 0.000e+00 bleed."""
    torch.manual_seed(123)
    m3 = build_family_model(
        "v14c_tied_xasset_cf",
        market="US",
        family="mmarrs_titan",
        hidden_dim=32,
        norm_kind="rmsnorm",
        use_diff_xasset_attn=use_diff_xasset,
    )
    handle = attach_dca_to_model(
        m3,
        "mmarrs_titan",
        mode=dca_mode,
        use_mhc=use_mhc,
        use_triton=False,
    )
    try:
        rc = m3.recursive_core
        with torch.no_grad():
            for p in rc.dca_adapter.parameters():
                p.add_(0.05 * torch.randn_like(p))

        g = torch.Generator(device="cpu").manual_seed(77)
        c_dim = int(rc.context_dim)
        exp_dim = int(m3.head.exposures_dim)
        x_a = torch.randn((8, 32), generator=g, dtype=torch.float32)
        ctx_a = torch.randn((8, c_dim), generator=g, dtype=torch.float32)
        exp_a = torch.randn((8, exp_dim), generator=g, dtype=torch.float32)
        rmt_a = torch.randn((8, 5), generator=g, dtype=torch.float32)
        reg_a = torch.randn((8, c_dim), generator=g, dtype=torch.float32)
        ood_a = torch.rand((8,), generator=g, dtype=torch.float32)
        conf_a = torch.rand((8,), generator=g, dtype=torch.float32)
        w_a = torch.randn((8,), generator=g, dtype=torch.float32) * 0.02
        pids = torch.tensor([17, 17, 17, 17, 35, 35, -1, -1], dtype=torch.long)

        x_b = x_a.clone()
        ctx_b = ctx_a.clone()
        exp_b = exp_a.clone()
        rmt_b = rmt_a.clone()
        reg_b = reg_a.clone()
        ood_b = ood_a.clone()
        conf_b = conf_a.clone()
        w_b = w_a.clone()
        for t_shock in (x_b, ctx_b, exp_b, rmt_b, reg_b, ood_b, conf_b, w_b):
            t_shock[4:8] = t_shock[4:8] + 500.0

        for train_mode in (False, True):
            m3.train(train_mode)
            torch.manual_seed(2026)
            with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_a:
                xa = x_a.clone().requires_grad_(train_mode)
                oa = rc(
                    xa,
                    ctx_a,
                    head=m3.head,
                    verifier=m3.verifier,
                    exposures=exp_a,
                    rmt_loadings=rmt_a,
                    regime_vec=reg_a,
                    ood_energy=ood_a,
                    conflict=conf_a,
                    w_opt=w_a,
                    v15_context=V15CouplingContext(enabled=False, fm8_partition_id=pids),
                )
                if train_mode:
                    loss_a = (
                        oa["final_hidden"][:4].sum()
                        + oa["final_pred"]["alpha"][:4].sum()
                        + oa["energy"]["per_asset"][:4].sum()
                    )
                    loss_a.backward()

            torch.manual_seed(2026)
            with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_b:
                xb = x_b.clone().requires_grad_(train_mode)
                ob = rc(
                    xb,
                    ctx_b,
                    head=m3.head,
                    verifier=m3.verifier,
                    exposures=exp_b,
                    rmt_loadings=rmt_b,
                    regime_vec=reg_b,
                    ood_energy=ood_b,
                    conflict=conf_b,
                    w_opt=w_b,
                    v15_context=V15CouplingContext(enabled=False, fm8_partition_id=pids),
                )
                if train_mode:
                    loss_b = (
                        ob["final_hidden"][:4].sum()
                        + ob["final_pred"]["alpha"][:4].sum()
                        + ob["energy"]["per_asset"][:4].sum()
                    )
                    loss_b.backward()

            assert guard_a.clean and guard_b.clean
            assert _p5_max_abs(oa["final_hidden"][:4] - ob["final_hidden"][:4]) == 0.0
            assert _p5_max_abs(oa["final_pred"]["alpha"][:4] - ob["final_pred"]["alpha"][:4]) == 0.0
            assert _p5_max_abs(oa["energy"]["per_asset"][:4] - ob["energy"]["per_asset"][:4]) == 0.0

            for out_d in (oa, ob):
                assert _p5_max_abs(out_d["final_hidden"][6:8]) == 0.0
                assert _p5_max_abs(out_d["energy"]["per_asset"][6:8]) == 0.0
                for pred_t in out_d["final_pred"].values():
                    if isinstance(pred_t, torch.Tensor) and pred_t.shape[0] == 8:
                        assert _p5_max_abs(pred_t[6:8]) == 0.0
                for step_d in out_d["step_outputs"]:
                    for step_t in step_d.values():
                        if isinstance(step_t, torch.Tensor) and step_t.shape[0] == 8:
                            assert _p5_max_abs(step_t[6:8]) == 0.0

            if train_mode:
                assert xa.grad is not None and xb.grad is not None
                assert _p5_max_abs(xa.grad[:4] - xb.grad[:4]) == 0.0
                assert _p5_max_abs(xa.grad[6:8]) == 0.0
                assert _p5_max_abs(xb.grad[6:8]) == 0.0
    finally:
        handle.detach()


def test_base_looped_cross_asset_transformer_fm8_zero_bleed_and_legacy_parity() -> None:
    """Base LoopedCrossAssetTransformer + legacy fm8=None bit-identity (0.000e+00 drift)."""
    torch.manual_seed(314)
    m3 = build_family_model(
        "v14c_tied_xasset_cf",
        market="US",
        family="mmarrs_titan",
        hidden_dim=32,
        norm_kind="rmsnorm",
    )
    rc_base = m3.recursive_core
    c_dim = int(rc_base.context_dim)
    exp_dim = int(m3.head.exposures_dim)
    g = torch.Generator(device="cpu").manual_seed(88)
    x0 = torch.randn((8, 32), generator=g)
    ctx = torch.randn((8, c_dim), generator=g)
    exp = torch.randn((8, exp_dim), generator=g)
    rmt = torch.randn((8, 4), generator=g)
    reg = torch.randn((8, c_dim), generator=g)
    pids = torch.tensor([17, 17, 17, 17, 35, 35, -1, -1], dtype=torch.int32)

    # 1) Legacy helpers bit-identical when fm8_partition_ids is None
    f_leg = _standardize_factor_concat(
        exposures=exp,
        rmt_loadings=rmt,
        n_assets=8,
        device=x0.device,
        dtype=x0.dtype,
    )
    f_none = _standardize_factor_concat(
        exposures=exp,
        rmt_loadings=rmt,
        n_assets=8,
        device=x0.device,
        dtype=x0.dtype,
        fm8_partition_ids=None,
    )
    assert f_leg is not None and f_none is not None
    assert torch.equal(f_leg, f_none)

    c_leg = prepare_cf_factor_cache(exposures=exp, rmt_loadings=rmt, device=x0.device)
    c_none = _prepare_cf_factor_cache_fm8(
        exposures=exp,
        rmt_loadings=rmt,
        fm8_partition_ids=None,
        device=x0.device,
    )
    for k in c_leg:
        v1, v2 = c_leg[k], c_none[k]
        if v1 is None:
            assert v2 is None
        else:
            assert v2 is not None and torch.equal(v1, v2)

    cf_sim = CounterfactualStressSimulator()
    alpha0 = torch.randn((8,), generator=g)
    vol0 = torch.rand((8,), generator=g) * 0.05 + 0.01
    cf_a = cf_sim(
        alpha0,
        vol0,
        high_snr_context=ctx,
        exposures=exp,
        rmt_loadings=rmt,
        factor_cache=c_leg,
    )
    cf_b = _run_cf_sim_fm8(
        cf_sim,
        alpha0,
        vol0,
        high_snr_context=ctx,
        exposures=exp,
        rmt_loadings=rmt,
        factor_cache=c_none,
        fm8_partition_ids=None,
    )
    for k in cf_a:
        assert torch.equal(cf_a[k], cf_b[k])

    # 2) Base non-DCA LoopedCrossAssetTransformer zero bleed in eval & train
    x_sh = x0.clone()
    ctx_sh = ctx.clone()
    exp_sh = exp.clone()
    rmt_sh = rmt.clone()
    reg_sh = reg.clone()
    for t_s in (x_sh, ctx_sh, exp_sh, rmt_sh, reg_sh):
        t_s[4:8] = t_s[4:8] + 500.0

    for tr in (False, True):
        m3.train(tr)
        with torch.set_grad_enabled(tr):
            r0 = rc_base(
                x0,
                ctx,
                head=m3.head,
                verifier=m3.verifier,
                exposures=exp,
                rmt_loadings=rmt,
                regime_vec=reg,
                v15_context=V15CouplingContext(enabled=False, fm8_partition_id=pids),
            )
            r1 = rc_base(
                x_sh,
                ctx_sh,
                head=m3.head,
                verifier=m3.verifier,
                exposures=exp_sh,
                rmt_loadings=rmt_sh,
                regime_vec=reg_sh,
                v15_context=V15CouplingContext(enabled=False, fm8_partition_id=pids),
            )
        assert _p5_max_abs(r0["final_hidden"][:4] - r1["final_hidden"][:4]) == 0.0
        assert _p5_max_abs(r0["final_pred"]["alpha"][:4] - r1["final_pred"]["alpha"][:4]) == 0.0
        assert _p5_max_abs(r0["final_hidden"][6:8]) == 0.0
        assert _p5_max_abs(r1["final_pred"]["alpha"][6:8]) == 0.0

    # 3) Attached F3 DCA with v15_context=None vs fm8_partition_id=None bit-identical
    h_dca = attach_dca_to_model(m3, "mmarrs_titan", mode="dca_attn_qkv", use_triton=False)
    try:
        m3.eval()
        with torch.no_grad():
            o_no_ctx = m3.recursive_core(
                x0,
                ctx,
                head=m3.head,
                verifier=m3.verifier,
                exposures=exp,
                rmt_loadings=rmt,
                regime_vec=reg,
                v15_context=None,
            )
            o_none_fm8 = m3.recursive_core(
                x0,
                ctx,
                head=m3.head,
                verifier=m3.verifier,
                exposures=exp,
                rmt_loadings=rmt,
                regime_vec=reg,
                v15_context=V15CouplingContext(enabled=False, fm8_partition_id=None),
            )
        assert torch.equal(o_no_ctx["final_hidden"], o_none_fm8["final_hidden"])
        assert torch.equal(o_no_ctx["final_pred"]["alpha"], o_none_fm8["final_pred"]["alpha"])
    finally:
        h_dca.detach()


@settings(derandomize=True, database=None, max_examples=16)
@given(
    shock=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    placebo=st.booleans(),
)
def test_factor_concat_and_cf_sim_fm8_property(shock: float, placebo: bool) -> None:
    """Property: arbitrary shocks on other FM-8 buckets / PAD / Chimera 19 never bleed."""
    g = torch.Generator(device="cpu").manual_seed(5150)
    exp_a = torch.randn((9, 4), generator=g)
    rmt_a = torch.randn((9, 3), generator=g)
    alpha_a = torch.randn((9,), generator=g)
    vol_a = torch.rand((9,), generator=g) * 0.03 + 0.01
    ctx_a = torch.randn((9, 8), generator=g)
    # Rows 0..3: partition 17; rows 4..5: partition 35; row 6: PAD -1; row 7: Chimera 19; row 8: 200
    pids = torch.tensor([17, 17, 17, 17, 35, 35, -1, 19, 200], dtype=torch.int64)

    exp_b = exp_a.clone()
    rmt_b = rmt_a.clone()
    alpha_b = alpha_a.clone()
    vol_b = vol_a.clone()
    ctx_b = ctx_a.clone()
    for t_m in (exp_b, rmt_b, alpha_b, vol_b, ctx_b):
        t_m[4:] = t_m[4:] + float(shock)

    fa = _standardize_factor_concat(
        exposures=exp_a,
        rmt_loadings=rmt_a,
        n_assets=9,
        device=exp_a.device,
        dtype=exp_a.dtype,
        fm8_partition_ids=pids,
    )
    fb = _standardize_factor_concat(
        exposures=exp_b,
        rmt_loadings=rmt_b,
        n_assets=9,
        device=exp_b.device,
        dtype=exp_b.dtype,
        fm8_partition_ids=pids,
    )
    assert fa is not None and fb is not None
    assert _p5_max_abs(fa[:4] - fb[:4]) == 0.0
    assert _p5_max_abs(fa[6:]) == 0.0 and _p5_max_abs(fb[6:]) == 0.0

    cf_sim = CounterfactualStressSimulator(placebo_mode=placebo)
    ca = _prepare_cf_factor_cache_fm8(
        exposures=exp_a,
        rmt_loadings=rmt_a,
        fm8_partition_ids=pids,
        n_assets=9,
        device=exp_a.device,
    )
    cb = _prepare_cf_factor_cache_fm8(
        exposures=exp_b,
        rmt_loadings=rmt_b,
        fm8_partition_ids=pids,
        n_assets=9,
        device=exp_b.device,
    )
    oa = _run_cf_sim_fm8(
        cf_sim,
        alpha_a,
        vol_a,
        high_snr_context=ctx_a,
        exposures=exp_a,
        rmt_loadings=rmt_a,
        factor_cache=ca,
        placebo_mode=placebo,
        fm8_partition_ids=pids,
    )
    ob = _run_cf_sim_fm8(
        cf_sim,
        alpha_b,
        vol_b,
        high_snr_context=ctx_b,
        exposures=exp_b,
        rmt_loadings=rmt_b,
        factor_cache=cb,
        placebo_mode=placebo,
        fm8_partition_ids=pids,
    )
    for key in ("e_cf", "p_flip", "worst_pnl", "cf_trace", "scenario_drawdowns"):
        assert _p5_max_abs(oa[key][:4] - ob[key][:4]) == 0.0
        assert _p5_max_abs(oa[key][6:]) == 0.0
        assert _p5_max_abs(ob[key][6:]) == 0.0


# ---------------------------------------------------------------------------
# 2. Task 2: Metadata-Only FM-8 Validation on _run_xasset_attn_qkv & _reduce_regime_vec_1d
# ---------------------------------------------------------------------------


def test_run_xasset_attn_qkv_and_reduce_regime_vec_strict_metadata_validation() -> None:
    """Reject non-1D, wrong-length, float/bool/complex/uint8/non-tensor fm8_partition_id."""
    torch.manual_seed(42)
    ind_attn = InducedFactorCrossAttention(16, n_landmarks=4, n_heads=4, context_dim=6)
    diff_attn = DiffInducedFactorCrossAttention(16, n_landmarks=4, n_heads=4, context_dim=6)
    hq = torch.randn(6, 16)
    hk = torch.randn(6, 16)
    hv = torch.randn(6, 16)
    rv_2d = torch.randn(6, 6)
    rv_1d = torch.randn(6)

    bad_type_inputs: list[object] = [
        torch.tensor([17.0] * 6, dtype=torch.float32),
        torch.tensor([17.0] * 6, dtype=torch.float64),
        torch.tensor([17.0] * 6, dtype=torch.float16),
        torch.tensor([17.0] * 6, dtype=torch.bfloat16),
        torch.ones(6, dtype=torch.float32).to(dtype=torch.float8_e4m3fn),
        torch.ones(6, dtype=torch.float32).to(dtype=torch.float8_e5m2),
        torch.tensor([True, False, True, False, True, False], dtype=torch.bool),
        torch.tensor([17] * 6, dtype=torch.uint8),
        torch.complex(torch.ones(6), torch.zeros(6)),
        torch.complex(torch.ones(6, dtype=torch.float64), torch.zeros(6, dtype=torch.float64)),
        [17, 17, 17, 35, 35, 35],
        (17, 17, 17, 35, 35, 35),
        17,
    ]
    for bad_t in bad_type_inputs:
        for attn_mod in (ind_attn, diff_attn):
            with pytest.raises(
                TypeError, match=r"fm8_partition_ids must be a signed integer torch\.Tensor"
            ):
                _run_xasset_attn_qkv(
                    attn_mod,
                    hq,
                    hk,
                    hv,
                    regime_vec=rv_2d,
                    fm8_partition_id=bad_t,  # type: ignore[arg-type]
                )
        with pytest.raises(
            TypeError, match=r"fm8_partition_ids must be a signed integer torch\.Tensor"
        ):
            _reduce_regime_vec_1d(
                rv_2d,
                device=rv_2d.device,
                dtype=rv_2d.dtype,
                fm8_partition_id=bad_t,  # type: ignore[arg-type]
            )
        with pytest.raises(
            TypeError, match=r"fm8_partition_ids must be a signed integer torch\.Tensor"
        ):
            _reduce_regime_vec_1d(
                rv_1d,
                device=rv_1d.device,
                dtype=rv_1d.dtype,
                fm8_partition_id=bad_t,  # type: ignore[arg-type]
                n_assets=6,
            )

    bad_shape_inputs: list[torch.Tensor] = [
        torch.tensor(17, dtype=torch.long),
        torch.full((6, 1), 17, dtype=torch.long),
        torch.full((1, 6), 17, dtype=torch.long),
        torch.full((1, 6, 1), 17, dtype=torch.long),
        torch.tensor([17, 17, 17], dtype=torch.long),
        torch.tensor([17] * 7, dtype=torch.long),
        torch.empty((0,), dtype=torch.long),
    ]
    for bad_s in bad_shape_inputs:
        for attn_mod in (ind_attn, diff_attn):
            with pytest.raises(ValueError, match=r"fm8_partition_ids must have shape \(6,\)"):
                _run_xasset_attn_qkv(
                    attn_mod,
                    hq,
                    hk,
                    hv,
                    regime_vec=rv_2d,
                    fm8_partition_id=bad_s,
                )
        with pytest.raises(ValueError, match=r"fm8_partition_ids must have shape \(6,\)"):
            _reduce_regime_vec_1d(
                rv_2d,
                device=rv_2d.device,
                dtype=rv_2d.dtype,
                fm8_partition_id=bad_s,
            )
        with pytest.raises(ValueError, match=r"fm8_partition_ids must have shape \(6,\)"):
            _reduce_regime_vec_1d(
                rv_1d,
                device=rv_1d.device,
                dtype=rv_1d.dtype,
                fm8_partition_id=bad_s,
                n_assets=6,
            )

    with pytest.raises(ValueError, match=r"regime_vec must be 1D \[C\] or 2D \[N, C\]"):
        _reduce_regime_vec_1d(
            torch.randn(2, 3, 6),
            device=rv_2d.device,
            dtype=rv_2d.dtype,
            fm8_partition_id=torch.tensor([17] * 6, dtype=torch.long),
        )

    class _UnsupportedCustomAttn(nn.Module):
        def forward(
            self, h: torch.Tensor, **kwargs: object
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            _ = kwargs
            return h, {}

    with pytest.raises(TypeError, match=r"Unsupported cross-asset attention module"):
        _run_xasset_attn_qkv(
            _UnsupportedCustomAttn(),
            hq,
            hk,
            hv,
            fm8_partition_id=torch.tensor([17] * 6, dtype=torch.long),
        )

    # Signed int8/int16/int32/int64 + out-of-range values (-2, 19, 200 on int16/32/64) run 0-sync!
    for s_dt in (torch.int8, torch.int16, torch.int32, torch.int64):
        oob_val = 99 if s_dt == torch.int8 else 200
        pids_ok = torch.tensor([17, 17, 35, -1, 19, oob_val], dtype=s_dt)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
            r_red = _reduce_regime_vec_1d(
                rv_2d, device=rv_2d.device, dtype=rv_2d.dtype, fm8_partition_id=pids_ok
            )
            o_ind, _ = _run_xasset_attn_qkv(
                ind_attn, hq, hk, hv, regime_vec=rv_2d, fm8_partition_id=pids_ok
            )
            o_dif, _ = _run_xasset_attn_qkv(
                diff_attn, hq, hk, hv, regime_vec=rv_2d, fm8_partition_id=pids_ok
            )
        assert guard.clean
        assert _p5_max_abs(r_red[3:]) == 0.0
        assert _p5_max_abs(o_ind[3:]) == 0.0
        assert _p5_max_abs(o_dif[3:]) == 0.0


# ---------------------------------------------------------------------------
# 3. Task 3: #1934 Strict (float32, float64) Enforcement on state["cognitive_notes"] & state
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_dtype", _P5_FORBIDDEN_1934_DTYPES)
def test_cognitive_core_and_f4_dca_reject_forbidden_dtypes_in_state(
    bad_dtype: torch.dtype,
) -> None:
    """TitansCognitiveCore.forward and _f4_dca_forward reject sub-FP32/FP8/complex in state."""
    torch.manual_seed(1934)
    core = TitansCognitiveCore(
        hidden_dim=16,
        context_dim=8,
        thinking_steps=2,
        toolbox_version="v2_10tools",
        use_context_engineer=False,
    )
    x0 = torch.randn(5, 16, dtype=torch.float32)
    ctx = torch.randn(5, 8, dtype=torch.float32)
    bad_notes = _p5_make_forbidden_tensor((8, 16), bad_dtype)
    bad_aux = _p5_make_forbidden_tensor((5, 4), bad_dtype)

    for bad_state in (
        {"cognitive_notes": bad_notes},
        {"arbitrary_state_tensor": bad_aux},
        {"nested": {"history": [torch.zeros(2, dtype=torch.float32), bad_aux]}},
    ):
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            core(x0, ctx, state=bad_state)

    f4_model = build_family_model(
        "cog_v1_6tools_k3",
        market="US",
        family="titans_cognitive_core",
        hidden_dim=32,
        norm_kind="rmsnorm",
    )
    h_f4 = attach_dca_to_model(
        f4_model,
        "titans_cognitive_core",
        mode="grn_v3_dynamic",
        use_triton=False,
    )
    try:
        cog_dca = f4_model.cognitive_core
        x4 = torch.randn(5, 32, dtype=torch.float32)
        c4 = torch.randn(5, int(cog_dca.context_dim), dtype=torch.float32)
        bad_notes_32 = _p5_make_forbidden_tensor((8, 32), bad_dtype)
        for bad_st4 in (
            {"cognitive_notes": bad_notes_32},
            {"extra_float_buf": bad_aux},
            {"tuple_nested": (bad_notes_32,)},
        ):
            with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
                cog_dca(x4, c4, head=f4_model.head, state=bad_st4)
    finally:
        h_f4.detach()


def test_cognitive_core_and_f4_dca_accept_fp32_fp64_and_int_state() -> None:
    """Valid FP32/FP64 cognitive_notes and integer/bool metadata tensors in state succeed."""
    torch.manual_seed(2025)
    f4_model = build_family_model(
        "cog_v1_6tools_k3",
        market="US",
        family="titans_cognitive_core",
        hidden_dim=32,
        norm_kind="rmsnorm",
    )
    cog = f4_model.cognitive_core
    x4 = torch.randn(4, 32, dtype=torch.float32)
    c4 = torch.randn(4, int(cog.context_dim), dtype=torch.float32)
    ok_state: dict[str, object] = {
        "cognitive_notes": torch.randn(8, 32, dtype=torch.float32),
        "fp64_ref": torch.randn(4, dtype=torch.float64),
        "step_idx": torch.tensor([1, 2, 3, 4], dtype=torch.long),
        "valid_mask": torch.tensor([True, True, False, True], dtype=torch.bool),
    }
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g1:
        h_base, _, _ = cog(x4, c4, head=f4_model.head, state=ok_state)
    assert g1.clean and torch.isfinite(h_base).all()

    h_f4 = attach_dca_to_model(
        f4_model,
        "titans_cognitive_core",
        mode="grn_v3_dynamic",
        use_triton=False,
    )
    try:
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g2:
            h_dca, _, _ = f4_model.cognitive_core(x4, c4, head=f4_model.head, state=ok_state)
        assert g2.clean and torch.isfinite(h_dca).all()
    finally:
        h_f4.detach()


# ---------------------------------------------------------------------------
# 4. Static Zero-Host-Sync & No-Bare-Assert Gates Across Owned Production Modules
# ---------------------------------------------------------------------------


def test_owned_modules_zero_host_syncs_and_no_bare_asserts() -> None:
    """Verify audit_zero_host_syncs == 0 and 0 bare assert statements in owned prod files."""
    for prod_path in _P5_DCA_PROD_FILES:
        assert prod_path.is_file(), f"Missing {prod_path}"
        audit = audit_zero_host_syncs(prod_path)
        assert audit["total_findings"] == 0, f"{prod_path.name}: {audit['findings']}"
        assert audit["forward_findings"] == 0, f"{prod_path.name}: {audit['findings']}"
        tree = ast.parse(prod_path.read_text(encoding="utf-8"), filename=str(prod_path))
        bare_asserts = [int(n.lineno) for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert bare_asserts == [], f"Bare assert in {prod_path.name} at lines {bare_asserts}"


_P5_ALL_5_FAMILIES: tuple[str, ...] = (
    "F1_super_champ",
    "F2_holonic_apex",
    "F3_super_champ",
    "F4_super_champ",
    "F5_apex_ultimate_sota",
)
_P5_LEGAL_9_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)


def _p5_clone_batch(
    src: dict[str, Any],
    *,
    fm8: Any = None,
    fm8_key: str = "fm8_partition_ids",
    day_int: Any = 16436,
) -> dict[str, Any]:
    b = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in src.items()}
    b["asset_ids"] = torch.arange(int(b["prices"].shape[0]), dtype=torch.long)
    b["horizon_mask"] = torch.ones(6, dtype=torch.float32)
    b.pop("fm8_partition_ids", None)
    b.pop("fm8_partition_id", None)
    if day_int is not None:
        b["day_int"] = day_int
    else:
        b.pop("day_int", None)
    if fm8 is not None:
        b[fm8_key] = fm8
    return b


# ---------------------------------------------------------------------------
# Task A: Strict fail-closed `fm8_partition_id(s)` validation in hooks
# ---------------------------------------------------------------------------


def test_p5_task_a_hooks_reject_malformed_and_illegal_fm8_ids() -> None:
    sp = s6.build_synthetic_regime_splits(
        "US_2015", n_train=2, n_val=1, n_cal=1, n_eval=1, n_assets=8, seed=17
    )
    spec = s6.resolve_champion_spec("F1_super_champ", "US_2015", "US")
    m_iso, _ = s6.build_super_champion_model(
        spec, dims=sp["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
    )
    m_iso.eval()

    m_nat, _ = s6.build_super_champion_model(
        spec, dims=sp["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
    )
    vb = s6.build_v15_native_bundle(enabled=True, family_id="F1", hidden_dim=32, n_horizons=6)
    m_nat.v15_native_organs = torch.nn.ModuleDict(vb["v15_organs"])
    s6._install_v15_native_organs_hook(m_nat, v15_bundle=vb, market="US", telemetry={})
    m_nat.eval()

    type_err_payloads: list[Any] = [
        [17] * 8,
        [True, 17, 17, 17, 17, 17, 17, 17],
        [17.5] * 8,
        tuple([17] * 8),
        np.full(8, 17, dtype=np.int64),
        17,
        "17",
        torch.tensor([17.9] * 4 + [35.1] * 4, dtype=torch.float32),
        torch.full((8,), 17.0, dtype=torch.float64),
        torch.full((8,), 17, dtype=torch.bfloat16),
        torch.full((8,), 17, dtype=torch.float16),
        torch.ones((8,), dtype=torch.bool),
        torch.zeros((8,), dtype=torch.complex64),
        torch.full((8,), 17, dtype=torch.uint8),
        torch.full((8,), (1 << 64) - 1, dtype=torch.uint64),
    ]
    shape_err_payloads: list[torch.Tensor] = [
        torch.tensor(17, dtype=torch.int64),
        torch.full((8, 1), 17, dtype=torch.int64),
        torch.full((1, 8), 17, dtype=torch.int64),
        torch.tensor([17, 17, 17], dtype=torch.int64),
        torch.full((9,), 17, dtype=torch.int64),
    ]
    illegal_code_payloads: list[torch.Tensor] = [
        torch.tensor([-2, -2, 17, 17, 17, 17, 17, 17], dtype=torch.int64),
        torch.tensor([19] * 8, dtype=torch.int64),
        torch.tensor([145, 145, 17, 17, 17, 17, 17, 17], dtype=torch.int64),
        torch.tensor([200] * 8, dtype=torch.int64),
        torch.tensor([0, 17, 17, 17, 17, 17, 17, 17], dtype=torch.int64),
        torch.tensor([128, 17, 17, 17, 17, 17, 17, 17], dtype=torch.int64),
    ]

    for target_m in (m_iso, m_nat):
        for key_nm in ("fm8_partition_ids", "fm8_partition_id"):
            for bad_t in type_err_payloads:
                b_bad = _p5_clone_batch(sp["train"][0], fm8=bad_t, fm8_key=key_nm)
                with pytest.raises(TypeError, match=r"Malformed fm8_partition_id"):
                    target_m.forward_session(b_bad)
            for bad_s in shape_err_payloads:
                b_bad = _p5_clone_batch(sp["train"][0], fm8=bad_s, fm8_key=key_nm)
                with pytest.raises(ValueError, match=r"Malformed fm8_partition_id"):
                    target_m.forward_session(b_bad)
            for bad_c in illegal_code_payloads:
                b_bad = _p5_clone_batch(sp["train"][0], fm8=bad_c, fm8_key=key_nm)
                with pytest.raises(ValueError, match=r"ILLEGAL_FM8_PARTITION_ID"):
                    target_m.forward_session(b_bad)

        # Conflicting plural vs singular keys must raise ValueError
        b_conf = _p5_clone_batch(
            sp["train"][0], fm8=torch.full((8,), 17, dtype=torch.int64), fm8_key="fm8_partition_ids"
        )
        b_conf["fm8_partition_id"] = torch.full((8,), 35, dtype=torch.int64)
        with pytest.raises(ValueError, match=r"Conflicting FM-8 partition carriers"):
            target_m.forward_session(b_conf)

    # Also verify step_matured fails closed on malformed / illegal FM-8 tensors
    b_ok = _p5_clone_batch(sp["train"][0], fm8=torch.full((8,), 17, dtype=torch.int64))
    out_ok = m_iso.forward_session(b_ok)
    with pytest.raises(TypeError, match=r"Malformed fm8_partition_ids"):
        m_iso.step_matured(
            out_ok["state"],
            matured_batch=_p5_clone_batch(sp["train"][0], fm8=[17] * 8),
            matured_targets=b_ok["target_returns"],
            matured_preds=out_ok["alpha"][:, 0].detach(),
        )
    with pytest.raises(ValueError, match=r"ILLEGAL_FM8_PARTITION_ID"):
        m_iso.step_matured(
            out_ok["state"],
            matured_batch=_p5_clone_batch(
                sp["train"][0], fm8=torch.tensor([-2] * 4 + [200] * 4, dtype=torch.int64)
            ),
            matured_targets=b_ok["target_returns"],
            matured_preds=out_ok["alpha"][:, 0].detach(),
        )


@settings(derandomize=True, database=None, max_examples=15, deadline=None)
@given(
    bad_code=st.integers(min_value=-500, max_value=500).filter(
        lambda c: c != -1 and c not in _P5_LEGAL_9_CODES
    ),
    pos=st.integers(min_value=0, max_value=7),
)
def test_p5_task_a_hypothesis_any_non_allowlist_fm8_code_rejected(bad_code: int, pos: int) -> None:
    sp = s6.build_synthetic_regime_splits(
        "US_2015", n_train=1, n_val=1, n_cal=1, n_eval=1, n_assets=8, seed=5
    )
    spec = s6.resolve_champion_spec("F2_holonic_apex", "US_2015", "US")
    m, _ = s6.build_super_champion_model(
        spec, dims=sp["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
    )
    vb = s6.build_v15_native_bundle(enabled=True, family_id="F2", hidden_dim=32, n_horizons=6)
    m.v15_native_organs = torch.nn.ModuleDict(vb["v15_organs"])
    s6._install_v15_native_organs_hook(m, v15_bundle=vb, market="US", telemetry={})
    m.eval()

    pids = torch.tensor([17, 18, 22, 23, 35, 38, 52, -1], dtype=torch.int64)
    pids[pos] = int(bad_code)
    b = _p5_clone_batch(sp["train"][0], fm8=pids)
    with pytest.raises(ValueError, match=r"ILLEGAL_FM8_PARTITION_ID"):
        m.forward_session(b)


# ---------------------------------------------------------------------------
# Task B: All-pad `[-1]*N` under `--v15-native-mode` / `v15_coupling` + UHH PAD zeroing
# ---------------------------------------------------------------------------


def test_p5_task_b_all_pad_native_mode_all_5_families_and_uhh_pad_zeroing() -> None:
    sp = s6.build_synthetic_regime_splits(
        "US_2015", n_train=3, n_val=1, n_cal=1, n_eval=1, n_assets=8, seed=23
    )
    pids_allpad = torch.full((8,), -1, dtype=torch.int64)
    pids_17 = torch.full((8,), 17, dtype=torch.int64)
    pids_mix = torch.tensor([17, 17, 17, 17, 35, 35, -1, -1], dtype=torch.int64)

    b0_17 = _p5_clone_batch(sp["train"][0], fm8=pids_17, day_int=16436)
    b_pad_base = _p5_clone_batch(sp["train"][1], fm8=pids_allpad, day_int=16437)
    b_pad_shk = _p5_clone_batch(sp["train"][1], fm8=pids_allpad, day_int=16437)
    b_pad_shk["prices"] = b_pad_shk["prices"] + 500.0
    b1_17 = _p5_clone_batch(sp["train"][2], fm8=pids_17, day_int=16438)
    b_mix = _p5_clone_batch(sp["train"][0], fm8=pids_mix, day_int=16436)

    for fam in _P5_ALL_5_FAMILIES:
        spec = s6.resolve_champion_spec(fam, "US_2015", "US")
        m, _ = s6.build_super_champion_model(
            spec, dims=sp["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
        )
        # Direct `v15_coupling` + `v15_context(fm8=[-1]*8)` on `_install_fm8_session_isolation`
        c_on = V15IntraFamilyCoupling(
            V15DeepCouplingConfig(family_id=fam[:2], hidden_dim=32, enabled=True)
        )
        m.eval()
        out_direct = m.forward_session(
            b_pad_base,
            v15_coupling=c_on,
            v15_context=V15CouplingContext(
                enabled=True,
                fm8_partition_id=pids_allpad,
                as_of_ts_ns=16437 * 86_400_000_000_000,
            ),
        )
        assert float(out_direct["alpha"].abs().max().item()) == 0.0, fam
        assert float(out_direct["final_hidden"].abs().max().item()) == 0.0, fam

        # Full `--v15-native-mode` organs hook with perturbed non-zero organ weights (+0.15)
        vb = s6.build_v15_native_bundle(
            enabled=True, family_id=fam[:2], hidden_dim=32, n_horizons=6
        )
        m.v15_native_organs = torch.nn.ModuleDict(vb["v15_organs"])
        with torch.no_grad():
            for p in m.v15_native_organs.parameters():
                p.add_(0.15)
        tel: dict[str, Any] = {}
        s6._install_v15_native_organs_hook(m, v15_bundle=vb, market="US", telemetry=tel)

        # Check mixed batch UHH PAD=-1 zeroing (rows 6:8 exact 0.0, rows :6 non-zero)
        m.eval()
        with torch.no_grad():
            out_mix = m.forward_session(b_mix)
            uhh_mix = out_mix["v15_unified_horizon_out"]
            assert float(out_mix["alpha"][6:].abs().max().item()) == 0.0, fam
            assert float(out_mix["final_hidden"][6:].abs().max().item()) == 0.0, fam
            for f_dc in dataclasses.fields(uhh_mix):
                fv = getattr(uhh_mix, f_dc.name)
                if isinstance(fv, torch.Tensor) and fv.ndim >= 1 and int(fv.shape[0]) == 8:
                    assert float(fv[6:].abs().max().item()) == 0.0, (fam, f_dc.name)
            assert float(uhh_mix.expected_simple_return[:6].abs().max().item()) > 0.0, fam

        # Check all-pad `[-1]*8` exact 0.0 & 0.0 `bleed_to_t1` in BOTH eval() and train()
        for is_train in (False, True):
            m_a = copy.deepcopy(m)
            m_b = copy.deepcopy(m)
            m_c = copy.deepcopy(m)
            m_a.train(is_train)
            m_b.train(is_train)
            m_c.train(is_train)
            with torch.no_grad():
                torch.manual_seed(101)
                st0_a = m_a.forward_session(b0_17, state=None)["state"]
                torch.manual_seed(101)
                st0_b = m_b.forward_session(b0_17, state=None)["state"]
                torch.manual_seed(101)
                st0_c = m_c.forward_session(b0_17, state=None)["state"]

                out_pad_a = m_a.forward_session(b_pad_base, state=st0_a)
                out_pad_b = m_b.forward_session(b_pad_shk, state=st0_b)
                for out_p in (out_pad_a, out_pad_b):
                    assert float(out_p["alpha"].abs().max().item()) == 0.0, (fam, is_train)
                    assert float(out_p["final_hidden"].abs().max().item()) == 0.0, (fam, is_train)
                    uhh_p = out_p["v15_unified_horizon_out"]
                    for f_dc in dataclasses.fields(uhh_p):
                        fv = getattr(uhh_p, f_dc.name)
                        if isinstance(fv, torch.Tensor):
                            assert float(fv.abs().max().item()) == 0.0, (fam, is_train, f_dc.name)

                torch.manual_seed(202)
                y1_a = m_a.forward_session(b1_17, state=out_pad_a["state"])["alpha"]
                torch.manual_seed(202)
                y1_b = m_b.forward_session(b1_17, state=out_pad_b["state"])["alpha"]
                torch.manual_seed(202)
                y1_c = m_c.forward_session(b1_17, state=st0_c)["alpha"]
                assert float((y1_a - y1_b).abs().max().item()) == 0.0, (fam, is_train)
                assert float((y1_a - y1_c).abs().max().item()) == 0.0, (fam, is_train)


# ---------------------------------------------------------------------------
# Task C: `_apply_denoise_v2_to_splits` strict `day_int`, `fm8`, & `asset_ids`
# ---------------------------------------------------------------------------


def test_p5_task_c_denoise_v2_day_int_fm8_and_asset_ids_hardening() -> None:
    sp = s6.build_synthetic_regime_splits(
        "US_2015", n_train=2, n_val=1, n_cal=1, n_eval=1, n_assets=4, seed=31
    )

    def _sess(
        idx: int, *, day_v: Any = 16436, aids_v: Any = None, pids_v: Any = None
    ) -> dict[str, Any]:
        d = {
            k: (v.clone() if isinstance(v, torch.Tensor) else v)
            for k, v in sp["train"][idx % 2].items()
        }
        d["day_int"] = day_v
        if aids_v is not None:
            d["asset_ids"] = aids_v
        else:
            d["asset_ids"] = torch.arange(4, dtype=torch.long)
        d.pop("fm8_partition_ids", None)
        d.pop("fm8_partition_id", None)
        if pids_v is not None:
            d["fm8_partition_ids"] = pids_v
        return d

    # 1. Valid `day_int` scalar forms (`int`, `np.int64`, 0-D `np.ndarray`, 0-D / 1-el `Tensor`)
    shas: set[str] = set()
    for d0, d1 in (
        (16436, 16437),
        (np.int64(16436), np.int32(16437)),
        (np.array(16436, dtype=np.int64), np.array(16437, dtype=np.int64)),
        (torch.tensor(16436, dtype=torch.int64), torch.tensor([16437], dtype=torch.int64)),
    ):
        _, _, _, _, info = s6._apply_denoise_v2_to_splits(
            train_s=[_sess(0, day_v=d0), _sess(1, day_v=d1)],
            val_s=[],
            cal_s=None,
            eval_s=[],
            family_id="F1",
            market="US",
        )
        shas.add(str(info["denoise_v2_audit_sha256"]))
    assert len(shas) == 1

    # 2. Mode-A `SealViolationError` on `day_int >= 19723` across 0-D `.npz` ndarray, int, Tensor
    for seal_day in (
        19723,
        np.int64(20000),
        np.array(19723, dtype=np.int64),
        np.array(20000, dtype=np.int32),
        torch.tensor(19723, dtype=torch.int64),
        torch.tensor([20000], dtype=torch.int64),
    ):
        with pytest.raises(SealViolationError, match=r"MODE_A_PRE2024 seal violation"):
            s6._apply_denoise_v2_to_splits(
                train_s=[_sess(0, day_v=seal_day)],
                val_s=[],
                cal_s=None,
                eval_s=[],
                family_id="F1",
                market="US",
            )

    # 3. Non-monotonic `day_int` rejected on 0-D `np.ndarray`
    with pytest.raises(ValueError, match=r"strictly monotonically increasing day_int"):
        s6._apply_denoise_v2_to_splits(
            train_s=[
                _sess(0, day_v=np.array(16500, dtype=np.int64)),
                _sess(1, day_v=np.array(16437, dtype=np.int64)),
            ],
            val_s=[],
            cal_s=None,
            eval_s=[],
            family_id="F1",
            market="US",
        )

    # 4. Forbidden `day_int` types (bool, float, str) -> TypeError; multi-element/2D -> ValueError
    for bad_day_t in (
        True,
        False,
        np.bool_(True),
        torch.tensor(True),
        20000.0,
        16436.5,
        np.array(20000.0, dtype=np.float64),
        torch.tensor(16436.0, dtype=torch.float32),
        "20000",
        "16436",
        [16436],
    ):
        with pytest.raises(TypeError, match=r"Invalid day_int"):
            s6._apply_denoise_v2_to_splits(
                train_s=[_sess(0, day_v=bad_day_t)],
                val_s=[],
                cal_s=None,
                eval_s=[],
                family_id="F1",
                market="US",
            )

    for bad_day_shape in (
        np.array([16436], dtype=np.int64),
        np.array([16436, 16437], dtype=np.int64),
        torch.tensor([16436, 16437], dtype=torch.int64),
        torch.tensor([[16436]], dtype=torch.int64),
        torch.empty((0,), dtype=torch.int64),
    ):
        with pytest.raises(ValueError, match=r"Malformed day_int"):
            s6._apply_denoise_v2_to_splits(
                train_s=[_sess(0, day_v=bad_day_shape)],
                val_s=[],
                cal_s=None,
                eval_s=[],
                family_id="F1",
                market="US",
            )

    # 5. Negative `int64` nanosecond wrap (`-213504`, `-213503`, `-106752`) rejected before `*`
    for wrap_day in (-213504, -213503, -106752, np.array(-213504, dtype=np.int64)):
        with pytest.raises(ValueError, match=r"overflows signed int64 nanoseconds"):
            s6._apply_denoise_v2_to_splits(
                train_s=[_sess(0, day_v=wrap_day)],
                val_s=[],
                cal_s=None,
                eval_s=[],
                family_id="F1",
                market="US",
            )

    # 6. `uint64` wrap & conflicting plural vs singular `fm8_partition_id(s)` rejected
    u64_max = (1 << 64) - 1
    for bad_u64_pids in (
        torch.full((4,), u64_max, dtype=torch.uint64),
        np.full(4, u64_max, dtype=np.uint64),
        [np.uint64(u64_max)] * 4,
        [u64_max] * 4,
    ):
        with pytest.raises(ValueError, match=r"Malformed fm8_partition_ids"):
            s6._apply_denoise_v2_to_splits(
                train_s=[_sess(0, pids_v=bad_u64_pids)],
                val_s=[],
                cal_s=None,
                eval_s=[],
                family_id="F1",
                market="US",
            )

    s_conf1 = _sess(0, pids_v=[17, 17, 17, 17])
    s_conf1["fm8_partition_id"] = torch.tensor(19)
    with pytest.raises(ValueError, match=r"Malformed fm8_partition_ids"):
        s6._apply_denoise_v2_to_splits(
            train_s=[s_conf1], val_s=[], cal_s=None, eval_s=[], family_id="F1", market="US"
        )

    s_conf2 = _sess(0, pids_v=[17, 17, 17, 17])
    s_conf2["fm8_partition_id"] = [35, 35, 35, 35]
    with pytest.raises(ValueError, match=r"Conflicting fm8_partition_ids and fm8_partition_id"):
        s6._apply_denoise_v2_to_splits(
            train_s=[s_conf2], val_s=[], cal_s=None, eval_s=[], family_id="F1", market="US"
        )

    # 7. Permuted `asset_ids` across `list`/`tuple`/`ndarray`/`Tensor` + untouched `PAD=-1`
    s0_base = _sess(0, day_v=16436)
    s1_base = _sess(1, day_v=16437)
    s0_base["prices"][2:, 0] = -777.0
    s1_base["prices"][2:, 0] = -888.0

    def _mk_aid_pair(kind: str) -> list[dict[str, Any]]:
        a0 = [10, 20, -1, -1]
        a1 = [20, 10, -1, -1]
        s0 = dict(s0_base, prices=s0_base["prices"].clone())
        s1 = dict(s1_base, prices=s1_base["prices"].clone())
        if kind == "tensor":
            s0["asset_ids"] = torch.tensor(a0, dtype=torch.int64)
            s1["asset_ids"] = torch.tensor(a1, dtype=torch.int64)
        elif kind == "ndarray":
            s0["asset_ids"] = np.asarray(a0, dtype=np.int64)
            s1["asset_ids"] = np.asarray(a1, dtype=np.int64)
        elif kind == "list":
            s0["asset_ids"] = list(a0)
            s1["asset_ids"] = list(a1)
        else:
            s0["asset_ids"] = tuple(a0)
            s1["asset_ids"] = tuple(a1)
        return [s0, s1]

    ref_tr, _, _, _, _ = s6._apply_denoise_v2_to_splits(
        train_s=_mk_aid_pair("tensor"),
        val_s=[],
        cal_s=None,
        eval_s=[],
        family_id="F1",
        market="US",
    )
    assert torch.equal(
        ref_tr[0]["prices"][2:, 0], torch.tensor([-777.0, -777.0], dtype=torch.float32)
    )
    assert torch.equal(
        ref_tr[1]["prices"][2:, 0], torch.tensor([-888.0, -888.0], dtype=torch.float32)
    )
    for k_kind in ("ndarray", "list", "tuple"):
        cur_tr, _, _, _, _ = s6._apply_denoise_v2_to_splits(
            train_s=_mk_aid_pair(k_kind),
            val_s=[],
            cal_s=None,
            eval_s=[],
            family_id="F1",
            market="US",
        )
        for t_i in (0, 1):
            assert float((cur_tr[t_i]["prices"] - ref_tr[t_i]["prices"]).abs().max().item()) == 0.0

    # Malformed `asset_ids` fails closed (never silently falls back to `np.arange`)
    for bad_aids in (
        torch.tensor([10, 20], dtype=torch.int64),
        torch.zeros((4, 1), dtype=torch.int64),
        torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32),
        torch.ones((4,), dtype=torch.bool),
        torch.full((4,), u64_max, dtype=torch.uint64),
        np.array([10, 20], dtype=np.int64),
        np.full(4, u64_max, dtype=np.uint64),
        [10, 20],
        [True, 1, 2, 3],
        [1.5, 2.0, 3.0, 4.0],
        [-2, 1, 2, 3],
        "0123",
    ):
        with pytest.raises(ValueError, match=r"Malformed asset_ids"):
            s6._apply_denoise_v2_to_splits(
                train_s=[_sess(0, aids_v=bad_aids)],
                val_s=[],
                cal_s=None,
                eval_s=[],
                family_id="F1",
                market="US",
            )


# ---------------------------------------------------------------------------
# Task D: `_apply_fe2_revin_to_splits` `#1934` guard, `asset_ids`, & `N = 1`
# ---------------------------------------------------------------------------


def test_p5_task_d_fe2_revin_strict_fp32_permuted_asset_ids_and_n1() -> None:
    sp = s6.build_synthetic_regime_splits(
        "US_2015", n_train=3, n_val=1, n_cal=1, n_eval=1, n_assets=8, seed=41
    )
    dev = torch.device("cpu")

    # 1. `#1934` fail-closed on sub-FP32, FP64, and complex `prices` (both T=2 and T=1)
    for bad_dt in (
        torch.float16,
        torch.bfloat16,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        p_bad = (
            torch.complex(sp["train"][0]["prices"], torch.zeros_like(sp["train"][0]["prices"]))
            if bad_dt in (torch.complex64, torch.complex128)
            else sp["train"][0]["prices"].to(dtype=bad_dt)
        ).to(dtype=bad_dt)
        s_bad0 = dict(sp["train"][0], prices=p_bad)
        s_bad1 = dict(sp["train"][1], prices=p_bad.clone())
        for tr_in in ([s_bad0], [s_bad0, s_bad1]):
            with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
                s6._apply_fe2_revin_to_splits(
                    train_s=tr_in,
                    val_s=[],
                    cal_s=None,
                    eval_s=[],
                    fe2_fn=s6.apply_fe2_scale_only_causal_revin,
                    device=dev,
                )

    # 2. Permuted `[7..0] -> [0..7]` `asset_ids`: 0.000e+00 across Tensor / ndarray / list / tuple
    #    (eliminating the 8.62 cross-asset contamination!)
    g = torch.Generator().manual_seed(77)
    p_true_t0 = torch.arange(1, 9, dtype=torch.float32).unsqueeze(1) * 25.0 + torch.randn(
        (8, 12), generator=g, dtype=torch.float32
    )
    p_true_t1 = torch.arange(1, 9, dtype=torch.float32).unsqueeze(1) * 26.0 + torch.randn(
        (8, 12), generator=g, dtype=torch.float32
    )
    perm0 = [7, 6, 5, 4, 3, 2, 1, 0]
    perm1 = [0, 1, 2, 3, 4, 5, 6, 7]
    p_row_t0 = p_true_t0[torch.tensor(perm0, dtype=torch.long)]
    p_row_t1 = p_true_t1[torch.tensor(perm1, dtype=torch.long)]

    def _mk_fe2_splits(kind: str) -> list[dict[str, Any]]:
        conv = {
            "tensor": lambda seq: torch.tensor(seq, dtype=torch.int64),
            "ndarray": lambda seq: np.asarray(seq, dtype=np.int64),
            "list": list,
            "tuple": tuple,
        }[kind]
        return [
            {"prices": p_row_t0.clone(), "asset_ids": conv(perm0)},
            {"prices": p_row_t1.clone(), "asset_ids": conv(perm1)},
        ]

    tr_ref, _, _, _, inf_ref = s6._apply_fe2_revin_to_splits(
        train_s=_mk_fe2_splits("tensor"),
        val_s=[],
        cal_s=None,
        eval_s=[],
        fe2_fn=s6.apply_fe2_scale_only_causal_revin,
        device=dev,
    )
    assert inf_ref["fe2_revin_applied"] is True
    for k_kind in ("ndarray", "list", "tuple"):
        tr_k, _, _, _, inf_k = s6._apply_fe2_revin_to_splits(
            train_s=_mk_fe2_splits(k_kind),
            val_s=[],
            cal_s=None,
            eval_s=[],
            fe2_fn=s6.apply_fe2_scale_only_causal_revin,
            device=dev,
        )
        assert inf_k["fe2_revin_applied"] is True
        for t_i in (0, 1):
            assert float((tr_k[t_i]["prices"] - tr_ref[t_i]["prices"]).abs().max().item()) == 0.0

    # 3. Malformed / short `asset_ids` fails closed in `_apply_fe2_revin_to_splits`
    u64_max = (1 << 64) - 1
    for bad_aids in (
        torch.tensor([0, 1], dtype=torch.int64),
        np.array([0, 1], dtype=np.int64),
        [0, 1],
        torch.zeros((8, 1), dtype=torch.int64),
        torch.ones((8,), dtype=torch.float32),
        torch.ones((8,), dtype=torch.bool),
        np.full(8, u64_max, dtype=np.uint64),
        [-2, 1, 2, 3, 4, 5, 6, 7],
    ):
        with pytest.raises(ValueError, match=r"Malformed asset_ids"):
            s6._apply_fe2_revin_to_splits(
                train_s=[
                    {"prices": p_row_t0.clone(), "asset_ids": bad_aids},
                    {"prices": p_row_t1.clone(), "asset_ids": torch.arange(8, dtype=torch.int64)},
                ],
                val_s=[],
                cal_s=None,
                eval_s=[],
                fe2_fn=s6.apply_fe2_scale_only_causal_revin,
                device=dev,
            )

    # 4. `N = 1` single-asset sessions are NOT skipped (`fe2_revin_applied=True`)
    n1_s0 = {"prices": torch.tensor([[10.0, 20.0, 30.0, 40.0]], dtype=torch.float32)}
    n1_s1 = {"prices": torch.tensor([[12.0, 25.0, 35.0, 45.0]], dtype=torch.float32)}
    n1_s2 = {"prices": torch.tensor([[15.0, 28.0, 38.0, 50.0]], dtype=torch.float32)}
    tr_n1, va_n1, _, _, inf_n1 = s6._apply_fe2_revin_to_splits(
        train_s=[n1_s0, n1_s1],
        val_s=[n1_s2],
        cal_s=None,
        eval_s=[],
        fe2_fn=s6.apply_fe2_scale_only_causal_revin,
        device=dev,
    )
    assert inf_n1["fe2_revin_applied"] is True
    assert float(inf_n1["fe2_revin_rms"]) > 0.0
    assert float((tr_n1[1]["prices"] - n1_s1["prices"]).abs().max().item()) > 0.0
    assert float((va_n1[0]["prices"] - n1_s2["prices"]).abs().max().item()) > 0.0


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    perm0=st.permutations([101, 202, 303, 404]),
    perm1=st.permutations([101, 202, 303, 404]),
)
def test_p5_task_cd_hypothesis_permuted_asset_ids_container_invariance(
    perm0: list[int], perm1: list[int]
) -> None:
    g = torch.Generator().manual_seed(99)
    canon_aids = [101, 202, 303, 404]
    p_map0 = {
        a: torch.randn((6,), generator=g, dtype=torch.float32) * float(i + 1) * 10.0
        for i, a in enumerate(canon_aids)
    }
    p_map1 = {
        a: torch.randn((6,), generator=g, dtype=torch.float32) * float(i + 1) * 11.0
        for i, a in enumerate(canon_aids)
    }
    pad_row = torch.full((6,), -777.0, dtype=torch.float32)
    px0 = torch.stack([p_map0[a] for a in perm0] + [pad_row], dim=0)
    px1 = torch.stack([p_map1[a] for a in perm1] + [pad_row], dim=0)
    aids0 = list(perm0) + [-1]
    aids1 = list(perm1) + [-1]

    s_ten = [
        {
            "prices": px0.clone(),
            "asset_ids": torch.tensor(aids0, dtype=torch.int64),
            "day_int": 16000,
        },
        {
            "prices": px1.clone(),
            "asset_ids": torch.tensor(aids1, dtype=torch.int64),
            "day_int": 16001,
        },
    ]
    s_np = [
        {
            "prices": px0.clone(),
            "asset_ids": np.asarray(aids0, dtype=np.int64),
            "day_int": np.array(16000, dtype=np.int64),
        },
        {
            "prices": px1.clone(),
            "asset_ids": np.asarray(aids1, dtype=np.int64),
            "day_int": np.array(16001, dtype=np.int64),
        },
    ]
    s_lst = [
        {"prices": px0.clone(), "asset_ids": list(aids0), "day_int": 16000},
        {"prices": px1.clone(), "asset_ids": tuple(aids1), "day_int": 16001},
    ]

    d_ten, _, _, _, _ = s6._apply_denoise_v2_to_splits(
        train_s=s_ten, val_s=[], cal_s=None, eval_s=[], family_id="F1", market="US"
    )
    d_np, _, _, _, _ = s6._apply_denoise_v2_to_splits(
        train_s=s_np, val_s=[], cal_s=None, eval_s=[], family_id="F1", market="US"
    )
    d_lst, _, _, _, _ = s6._apply_denoise_v2_to_splits(
        train_s=s_lst, val_s=[], cal_s=None, eval_s=[], family_id="F1", market="US"
    )
    for t_i in (0, 1):
        assert torch.equal(d_ten[t_i]["prices"], d_np[t_i]["prices"])
        assert torch.equal(d_ten[t_i]["prices"], d_lst[t_i]["prices"])
        assert torch.equal(d_ten[t_i]["prices"][4], pad_row)

    f_ten, _, _, _, _ = s6._apply_fe2_revin_to_splits(
        train_s=s_ten,
        val_s=[],
        cal_s=None,
        eval_s=[],
        fe2_fn=s6.apply_fe2_scale_only_causal_revin,
        device=torch.device("cpu"),
    )
    f_np, _, _, _, _ = s6._apply_fe2_revin_to_splits(
        train_s=s_np,
        val_s=[],
        cal_s=None,
        eval_s=[],
        fe2_fn=s6.apply_fe2_scale_only_causal_revin,
        device=torch.device("cpu"),
    )
    f_lst, _, _, _, _ = s6._apply_fe2_revin_to_splits(
        train_s=s_lst,
        val_s=[],
        cal_s=None,
        eval_s=[],
        fe2_fn=s6.apply_fe2_scale_only_causal_revin,
        device=torch.device("cpu"),
    )
    for t_i in (0, 1):
        assert torch.equal(f_ten[t_i]["prices"], f_np[t_i]["prices"])
        assert torch.equal(f_ten[t_i]["prices"], f_lst[t_i]["prices"])
        assert torch.equal(f_ten[t_i]["prices"][4], pad_row)


# ---------------------------------------------------------------------------
# Task E: `_install_fm8_session_isolation` preserves post-step spectral buffers
# ---------------------------------------------------------------------------


def test_p5_task_e_fm8_isolation_preserves_post_optimizer_spectral_buffers() -> None:
    sp = s6.build_synthetic_regime_splits(
        "US_2015", n_train=2, n_val=1, n_cal=1, n_eval=1, n_assets=8, seed=53
    )
    pids_17 = torch.full((8,), 17, dtype=torch.int64)
    pids_mix = torch.tensor([17, 17, 17, 17, 35, 35, 35, 35], dtype=torch.int64)
    b0 = _p5_clone_batch(sp["train"][0], fm8=pids_17, day_int=16436)
    b1_single = _p5_clone_batch(sp["train"][1], fm8=pids_17, day_int=16437)
    b1_mix = _p5_clone_batch(sp["train"][1], fm8=pids_mix, day_int=16437)
    b0_unw = _p5_clone_batch(sp["train"][0], fm8=None, day_int=16436)
    b1_unw = _p5_clone_batch(sp["train"][1], fm8=None, day_int=16437)

    for fam, min_spec_cnt in (
        ("F2_holonic_apex", 10),
        ("F3_super_champ", 8),
        ("F4_super_champ", 10),
    ):
        spec = s6.resolve_champion_spec(fam, "US_2015", "US")
        m_iso, _ = s6.build_super_champion_model(
            spec, dims=sp["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
        )
        _, spec_refs = s6._partition_fm8_buffers(m_iso)
        assert len(spec_refs) == min_spec_cnt, (fam, len(spec_refs))

        m_unw = copy.deepcopy(m_iso)
        m_iso.train()
        m_unw.train()
        opt_iso = torch.optim.SGD(m_iso.parameters(), lr=0.15)
        opt_unw = torch.optim.SGD(m_unw.parameters(), lr=0.15)

        snap_t0 = {bn: bv.detach().clone() for bn, bv in spec_refs}

        torch.manual_seed(301)
        out0_iso = m_iso.forward_session(b0, state=None)
        st0_iso = m_iso.detach_state(out0_iso["state"])
        assert "_fm8_part_bufs" in st0_iso
        for part_d in st0_iso["_fm8_part_bufs"].values():
            for bn_s, _ in spec_refs:
                assert bn_s not in part_d, (fam, bn_s)
        loss0_iso = (out0_iso["alpha"] - b0["target_returns"]).pow(2).mean()
        loss0_iso.backward()
        opt_iso.step()
        opt_iso.zero_grad(set_to_none=True)
        m_iso.update_spectral_buffers()

        snap_updated = {bn: bv.detach().clone() for bn, bv in spec_refs}
        changed_cnt = sum(
            1
            for bn, _ in spec_refs
            if float((snap_updated[bn] - snap_t0[bn]).abs().max().item()) > 1e-7
        )
        assert changed_cnt == min_spec_cnt, (fam, changed_cnt)

        # Unwrapped reference step
        torch.manual_seed(301)
        out0_unw = m_unw.forward_session(b0_unw, state=None)
        st0_unw = m_unw.detach_state(out0_unw["state"])
        loss0_unw = (out0_unw["alpha"] - b0_unw["target_returns"]).pow(2).mean()
        loss0_unw.backward()
        opt_unw.step()
        opt_unw.zero_grad(set_to_none=True)
        m_unw.update_spectral_buffers()

        # t=1 single-partition & multi-partition forward carrying `st0_iso` must NOT overwrite
        # updated spectral buffers with stale `t=0` vectors and must match unwrapped parity!
        m_iso.eval()
        m_unw.eval()
        with torch.no_grad():
            out1_iso = m_iso.forward_session(b1_single, state=st0_iso)
            out1_unw = m_unw.forward_session(b1_unw, state=st0_unw)
            assert float((out1_iso["alpha"] - out1_unw["alpha"]).abs().max().item()) <= 1e-6, fam
            for bn, bv in spec_refs:
                assert torch.equal(bv, snap_updated[bn]), (fam, bn)

            _ = m_iso.forward_session(b1_mix, state=st0_iso)
            for bn, bv in spec_refs:
                assert torch.equal(bv, snap_updated[bn]), (fam, bn)

    # Also verify `F1_super_champ` PyTorch `_SpectralNorm` (`._u`, `._v`) buffers are excluded
    # from `_fm8_part_bufs` and advance identically to unwrapped single-partition `train()`!
    spec1 = s6.resolve_champion_spec("F1_super_champ", "US_2015", "US")
    m1_iso, _ = s6.build_super_champion_model(
        spec1, dims=sp["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
    )
    _, spec1_refs = s6._partition_fm8_buffers(m1_iso)
    assert len(spec1_refs) == 6
    m1_unw = copy.deepcopy(m1_iso)
    m1_iso.train()
    m1_unw.train()
    opt1_iso = torch.optim.SGD(m1_iso.parameters(), lr=0.15)
    opt1_unw = torch.optim.SGD(m1_unw.parameters(), lr=0.15)

    torch.manual_seed(401)
    o1_0_iso = m1_iso.forward_session(b0, state=None)
    st1_0_iso = m1_iso.detach_state(o1_0_iso["state"])
    for part_d in st1_0_iso["_fm8_part_bufs"].values():
        for bn_s, _ in spec1_refs:
            assert bn_s not in part_d, bn_s
    (o1_0_iso["alpha"] - b0["target_returns"]).pow(2).mean().backward()
    opt1_iso.step()
    opt1_iso.zero_grad(set_to_none=True)

    torch.manual_seed(401)
    o1_0_unw = m1_unw.forward_session(b0_unw, state=None)
    st1_0_unw = m1_unw.detach_state(o1_0_unw["state"])
    (o1_0_unw["alpha"] - b0_unw["target_returns"]).pow(2).mean().backward()
    opt1_unw.step()
    opt1_unw.zero_grad(set_to_none=True)

    torch.manual_seed(402)
    o1_1_iso = m1_iso.forward_session(b1_single, state=st1_0_iso)
    torch.manual_seed(402)
    o1_1_unw = m1_unw.forward_session(b1_unw, state=st1_0_unw)
    assert float((o1_1_iso["alpha"] - o1_1_unw["alpha"]).abs().max().item()) <= 1e-6
    for (_, bv_i), (_, bv_u) in zip(
        s6._partition_fm8_buffers(m1_iso)[1],
        s6._partition_fm8_buffers(m1_unw)[1],
        strict=True,
    ):
        assert torch.allclose(bv_i, bv_u, atol=1e-6, rtol=0.0)


# ---------------------------------------------------------------------------
# Pass-5 Slice Closures: Train-Mode Deepcopy, F3 MoE Balance Bias, Unwrapped F3
# `model.forward_session` Zero-Bleed, `#1934` Whitelist, Zero-Sync CRPS, & Muon Step Counter
# ---------------------------------------------------------------------------


def test_p5_unwrapped_f3_model_forward_session_fm8_zero_bleed_eval_and_train() -> None:
    """#2826 Item 4: Unwrapped F3 `model.forward_session` (`dca` off/on) -> 0.000e+00 bleed."""
    for with_dca in (False, True):
        m3 = build_family_model("v14c_tied_xasset_cf", family="mmarrs_titan", hidden_dim=32)
        h_dca = None
        if with_dca:
            h_dca = attach_dca_to_model(m3, "mmarrs_titan", mode="dca_attn_qkv", use_triton=False)
            with torch.no_grad():
                for p in m3.recursive_core.dca_adapter.parameters():
                    p.add_(0.05 * torch.randn_like(p))
        try:
            cfg = m3.config
            g = torch.Generator().manual_seed(99)
            pids = torch.tensor([17, 17, 17, 17, 35, 35, -1, -1], dtype=torch.long)
            ba = {
                "prices": torch.randn(8, cfg.prices_dim, generator=g, dtype=torch.float32),
                "fundamentals": torch.randn(
                    8, cfg.fundamentals_dim, generator=g, dtype=torch.float32
                ),
                "macro": torch.randn(8, cfg.macro_dim, generator=g, dtype=torch.float32),
                "news": torch.randn(8, cfg.news_dim, generator=g, dtype=torch.float32),
                "charts": torch.randn(8, cfg.charts_dim, generator=g, dtype=torch.float32),
                "physics_v4": torch.randn(8, cfg.physics_dim, generator=g, dtype=torch.float32),
                "high_snr_context": torch.randn(
                    8, cfg.context_dim, generator=g, dtype=torch.float32
                ),
                "exposures": torch.randn(8, cfg.exposures_dim, generator=g, dtype=torch.float32),
                "rmt_loadings": torch.randn(8, cfg.rmt_dim, generator=g, dtype=torch.float32),
                "asset_ids": torch.tensor([10, 11, 12, 13, 20, 21, -1, -1], dtype=torch.long),
                "fm8_partition_ids": pids,
            }
            bb = {k: v.clone() for k, v in ba.items()}
            for k in (
                "prices",
                "fundamentals",
                "macro",
                "news",
                "charts",
                "physics_v4",
                "high_snr_context",
                "exposures",
                "rmt_loadings",
            ):
                bb[k][4:8] = bb[k][4:8] + 500.0
            for tr_mode in (False, True):
                m3.train(tr_mode)
                torch.manual_seed(1234)
                with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as ga:
                    oa = m3.forward_session(ba)
                torch.manual_seed(1234)
                with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as gb:
                    ob = m3.forward_session(bb)
                assert ga.clean and gb.clean
                assert _p5_max_abs(oa["final_hidden"][:4] - ob["final_hidden"][:4]) == 0.0
                assert _p5_max_abs(oa["alpha"][:4] - ob["alpha"][:4]) == 0.0
                assert _p5_max_abs(oa["final_hidden"][6:8]) == 0.0
                assert _p5_max_abs(oa["alpha"][6:8]) == 0.0
                assert _p5_max_abs(ob["final_hidden"][6:8]) == 0.0
                assert _p5_max_abs(ob["alpha"][6:8]) == 0.0
        finally:
            if h_dca is not None:
                h_dca.detach()


def test_p5_train_mode_deepcopy_all_5families_and_wave6_attachments_no_graph_leak() -> None:
    """#2826 Item 1: `copy.deepcopy` succeeds after `train()` `forward_session`+`backward()`."""
    from mars_titan.models.mmarrs.carbon_verified_winners import (
        attach_cognitive_tools_v3_to_f4,
        attach_f2_algebraic_adapter,
        attach_sigmoid_factor_moe_to_f3,
        compute_grpo_loto_router_loss,
    )
    from mars_titan.models.mmarrs.wave6_frontier_innovations_sota import (
        attach_cross_sectional_phase_demodulator_to_f2,
        attach_orthogonal_basis_and_loop_simplex_to_f3,
        attach_precision_weighted_tool_consensus_to_f4,
    )

    sp = s6.build_synthetic_regime_splits(
        "US_2015", n_train=2, n_val=1, n_cal=1, n_eval=1, n_assets=6, seed=71
    )
    b_tr = _p5_clone_batch(sp["train"][0], fm8=torch.full((6,), 17, dtype=torch.int64))

    # 1) All 5 canonical super-champions (`native=False` and `native=True`) in `train()` mode
    for native_on in (False, True):
        for fam in _P5_ALL_5_FAMILIES:
            spec = s6.resolve_champion_spec(fam, "US_2015", "US")
            m, _ = s6.build_super_champion_model(
                spec, dims=sp["dims"], market="US", hidden_dim=32, is_cuda=False, seed=42
            )
            if native_on:
                vb = s6.build_v15_native_bundle(
                    enabled=True, family_id=fam[:2], hidden_dim=32, n_horizons=6
                )
                m.v15_native_organs = nn.ModuleDict(vb["v15_organs"])
                s6._install_v15_native_organs_hook(m, v15_bundle=vb, market="US", telemetry={})
            m.train()
            for _ in range(2):
                out = m.forward_session(b_tr)
                loss = out["alpha"].sum()
                if fam == "F3_super_champ":
                    assert "router_z_loss" in out and isinstance(out["router_z_loss"], torch.Tensor)
                    assert len(m.recursive_core.shared_moe._accum_z_losses) == 0
                    loss = loss + out["router_z_loss"]
                if fam == "F4_super_champ":
                    assert "grpo_router_cache" in out
                    assert m.cognitive_core.core_cell._step_caches == []
                    loss = loss + compute_grpo_loto_router_loss(out, b_tr["target_returns"][:, 0])
                loss.backward()
                m_cp = copy.deepcopy(m)
                assert sum(p.numel() for p in m_cp.parameters()) == sum(
                    p.numel() for p in m.parameters()
                )
                m.zero_grad(set_to_none=True)

    # 2) Standalone Carbon & Wave-6 attachments (`forward_session` & `forward` in `train()` mode)
    def _raw_batch(model: nn.Module, n: int = 6) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(42)
        c = model.config
        return {
            "prices": torch.randn(n, c.prices_dim, generator=g, dtype=torch.float32),
            "fundamentals": torch.randn(n, c.fundamentals_dim, generator=g, dtype=torch.float32),
            "macro": torch.randn(n, c.macro_dim, generator=g, dtype=torch.float32),
            "news": torch.randn(n, c.news_dim, generator=g, dtype=torch.float32),
            "charts": torch.randn(n, c.charts_dim, generator=g, dtype=torch.float32),
            "physics_v4": torch.randn(n, c.physics_dim, generator=g, dtype=torch.float32),
            "high_snr_context": torch.randn(n, c.context_dim, generator=g, dtype=torch.float32),
            "exposures": torch.randn(n, c.exposures_dim, generator=g, dtype=torch.float32),
            "rmt_loadings": torch.randn(n, c.rmt_dim, generator=g, dtype=torch.float32),
            "asset_ids": torch.arange(10, 10 + n, dtype=torch.long),
        }

    m3_sig = build_family_model("v14c_tied_xasset_cf", family="mmarrs_titan", hidden_dim=32)
    attach_sigmoid_factor_moe_to_f3(m3_sig, n_shared_experts=1, n_routed_experts=4, top_k=2)
    m3_sig.train()
    b3 = _raw_batch(m3_sig)
    for _ in range(3):
        o3 = m3_sig.forward_session(b3)
        assert "router_z_loss" in o3
        assert len(m3_sig.recursive_core.shared_moe._accum_z_losses) == 0
        (o3["alpha"].sum() + o3["router_z_loss"]).backward()
        _ = copy.deepcopy(m3_sig)
        m3_sig.zero_grad(set_to_none=True)

    m4_v3 = build_family_model(
        "cog_v2_10tools_soft_k3", family="titans_cognitive_core", hidden_dim=32
    )
    attach_cognitive_tools_v3_to_f4(m4_v3)
    m4_v3.train()
    b4 = _raw_batch(m4_v3)
    o4 = m4_v3.forward_session(b4)
    (o4["alpha"].sum() + compute_grpo_loto_router_loss(o4, torch.ones(6))).backward()
    assert m4_v3.cognitive_core.core_cell._step_caches == []
    _ = copy.deepcopy(m4_v3)

    m2_alg = build_family_model("nb_v2_fhrr_lgn_pi", family="holographic_brain", hidden_dim=32)
    attach_f2_algebraic_adapter(m2_alg, kind="both")
    m2_alg.train()
    b2 = _raw_batch(m2_alg)
    m2_alg.forward_session(b2)["alpha"].sum().backward()
    assert m2_alg.pc_cycle._last_diag == {}
    _ = copy.deepcopy(m2_alg)

    m2_w6 = build_family_model("nb_v2_fhrr_lgn_pi", family="holographic_brain", hidden_dim=32)
    attach_cross_sectional_phase_demodulator_to_f2(m2_w6, gamma_init=0.2)
    m2_w6.train()
    o2w = m2_w6.forward_session(b2)
    assert "wave6_phase_coherence" in o2w
    (o2w["alpha"].sum() + o2w["wave6_phase_coherence"]).backward()
    assert m2_w6._wave6_f2_last_diag == []
    _ = copy.deepcopy(m2_w6)

    m3_w6 = build_family_model("v14c_tied_xasset_cf", family="mmarrs_titan", hidden_dim=32)
    attach_orthogonal_basis_and_loop_simplex_to_f3(m3_w6)
    m3_w6.train()
    torch.manual_seed(77)
    o3w_fs = m3_w6.forward_session(b3)
    assert "wave6_f3_ortho_loss" in o3w_fs and "loop_simplex_weights" in o3w_fs
    (o3w_fs["alpha"].sum() + o3w_fs["wave6_f3_ortho_loss"]).backward()
    assert (
        m3_w6.recursive_core.cross_asset_attn.parametrizations.landmarks[0]._last_ortho_loss is None
    )
    _ = copy.deepcopy(m3_w6)
    m3_w6.zero_grad(set_to_none=True)
    torch.manual_seed(77)
    o3w_f = m3_w6(b3)
    assert torch.equal(o3w_fs["alpha"].detach(), o3w_f["alpha"].detach())

    m4_w6 = build_family_model(
        "cog_v2_10tools_soft_k3", family="titans_cognitive_core", hidden_dim=32
    )
    attach_precision_weighted_tool_consensus_to_f4(m4_w6)
    m4_w6.train()
    for _ in range(2):
        o4w = m4_w6.forward_session(b4)
        assert "tool_epistemic_var" in o4w and "tool_precision_weights" in o4w
        (o4w["alpha"].sum() + o4w["epistemic_logvar"].sum()).backward()
        assert m4_w6._wave6_f4_ctx["step_epist_deltas"] == []
        _ = copy.deepcopy(m4_w6)
        m4_w6.zero_grad(set_to_none=True)


@settings(derandomize=True, database=None, max_examples=10, deadline=None)
@given(
    dom_load=st.floats(min_value=0.55, max_value=0.92, allow_nan=False, allow_infinity=False),
    lr_bal=st.floats(min_value=0.02, max_value=0.20, allow_nan=False, allow_infinity=False),
)
def test_p5_f3_super_champ_moe_balance_bias_updates_live_and_deepcopy_isolated(
    dom_load: float, lr_bal: float
) -> None:
    """#2826 Item 2: F3 `update_balance_biases` & `step_matured` update `router_balance_bias`."""
    from mars_titan.models.mmarrs.carbon_verified_winners import attach_sigmoid_factor_moe_to_f3

    m3 = build_family_model("v14c_tied_xasset_cf", family="mmarrs_titan", hidden_dim=32)
    attach_sigmoid_factor_moe_to_f3(m3, n_shared_experts=1, n_routed_experts=4, top_k=2)
    m3.train()

    b0 = m3.recursive_core.shared_moe.moe.router_balance_bias.detach().clone()
    rem = (1.0 - float(dom_load)) / 3.0
    skew = torch.tensor([float(dom_load), rem, rem, rem], dtype=torch.float32)
    m3.recursive_core.update_balance_biases([skew, skew], lr=float(lr_bal))
    b1 = m3.recursive_core.shared_moe.moe.router_balance_bias.detach().clone()
    assert float((b1 - b0).abs().max().item()) > 0.0
    assert float(b1[0].item()) < float(b0[0].item())

    m3_cp = copy.deepcopy(m3)
    snap_orig = m3.recursive_core.shared_moe.moe.router_balance_bias.detach().clone()
    g = torch.Generator().manual_seed(33)
    c = m3_cp.config
    batch = {
        "prices": torch.randn(6, c.prices_dim, generator=g, dtype=torch.float32),
        "fundamentals": torch.randn(6, c.fundamentals_dim, generator=g, dtype=torch.float32),
        "macro": torch.randn(6, c.macro_dim, generator=g, dtype=torch.float32),
        "news": torch.randn(6, c.news_dim, generator=g, dtype=torch.float32),
        "charts": torch.randn(6, c.charts_dim, generator=g, dtype=torch.float32),
        "physics_v4": torch.randn(6, c.physics_dim, generator=g, dtype=torch.float32),
        "high_snr_context": torch.randn(6, c.context_dim, generator=g, dtype=torch.float32),
        "exposures": torch.randn(6, c.exposures_dim, generator=g, dtype=torch.float32),
        "rmt_loadings": torch.randn(6, c.rmt_dim, generator=g, dtype=torch.float32),
        "asset_ids": torch.arange(1, 7, dtype=torch.long),
    }
    o_cp = m3_cp.forward_session(batch)
    m3_cp.step_matured(
        o_cp["state"],
        matured_batch=batch,
        matured_targets=torch.randn_like(o_cp["alpha"]),
        matured_preds=o_cp["alpha"].detach(),
    )
    assert (
        float(
            (m3_cp.recursive_core.shared_moe.moe.router_balance_bias - snap_orig).abs().max().item()
        )
        > 0.0
    )
    assert torch.equal(m3.recursive_core.shared_moe.moe.router_balance_bias, snap_orig)


@pytest.mark.parametrize("bad_dtype", _P5_FORBIDDEN_1934_DTYPES)
def test_p5_carbon_winners_and_muon_optimizer_strict_1934_whitelist(
    bad_dtype: torch.dtype,
) -> None:
    """#2826 Item 3: All 5 `carbon_verified_winners` entrypoints & Muon reject forbidden dtypes."""
    from mars_titan.models.mmarrs.autotuner_sota import MuonHybridOptimizer
    from mars_titan.models.mmarrs.carbon_verified_winners import (
        GRPOLOTOToolRouter,
        HuberKalmanKinematicFilter,
        LeadLagSVDSpilloverOperator,
        MultiScaleHurstRoughSigFilter,
        WoodburyEigenAlphaProjector,
        compute_grpo_loto_router_loss,
    )

    h_ok = torch.randn(6, 16, dtype=torch.float32)
    ctx_ok = torch.randn(6, 8, dtype=torch.float32)
    pr_ok = torch.randn(6, 16, 5, dtype=torch.float32)
    exp_ok = torch.randn(6, 4, dtype=torch.float32)
    rmt_ok = torch.randn(6, 3, dtype=torch.float32)

    w_mod = WoodburyEigenAlphaProjector(16)
    hu_mod = MultiScaleHurstRoughSigFilter(16)
    ll_mod = LeadLagSVDSpilloverOperator(16)
    ka_mod = HuberKalmanKinematicFilter(16)
    gr_mod = GRPOLOTOToolRouter(16, 8)

    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        w_mod(h_ok, exposures=_p5_make_forbidden_tensor((6, 4), bad_dtype), rmt_loadings=rmt_ok)
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        w_mod(h_ok, exposures=exp_ok, rmt_loadings=_p5_make_forbidden_tensor((6, 3), bad_dtype))
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        hu_mod(
            h_ok,
            prices=_p5_make_forbidden_tensor((6, 16, 5), bad_dtype),
            context=ctx_ok,
            asset_ids=None,
            hurst_state=None,
        )
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        hu_mod(
            h_ok,
            prices=pr_ok,
            context=_p5_make_forbidden_tensor((6, 8), bad_dtype),
            asset_ids=None,
            hurst_state=None,
        )
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        ll_mod(
            h_ok,
            prices=_p5_make_forbidden_tensor((6, 16, 5), bad_dtype),
            context=ctx_ok,
            exposures=exp_ok,
            rmt_loadings=rmt_ok,
            lead_lag_state=None,
        )
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        ll_mod(
            h_ok,
            prices=pr_ok,
            context=_p5_make_forbidden_tensor((6, 8), bad_dtype),
            exposures=exp_ok,
            rmt_loadings=rmt_ok,
            lead_lag_state=None,
        )
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        ll_mod(
            h_ok,
            prices=pr_ok,
            context=ctx_ok,
            exposures=_p5_make_forbidden_tensor((6, 4), bad_dtype),
            rmt_loadings=rmt_ok,
            lead_lag_state=None,
        )
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        ll_mod(
            h_ok,
            prices=pr_ok,
            context=ctx_ok,
            exposures=exp_ok,
            rmt_loadings=_p5_make_forbidden_tensor((6, 3), bad_dtype),
            lead_lag_state=None,
        )
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        ka_mod(
            h_ok,
            asset_ids=None,
            kalman_state={
                "xva": _p5_make_forbidden_tensor((6, 9), bad_dtype),
                "p_diag": torch.ones(6, 9),
            },
        )
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        gr_mod(h_ok, _p5_make_forbidden_tensor((6, 8), bad_dtype))
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        gr_mod(h_ok, ctx_ok, factor_summary=_p5_make_forbidden_tensor((6, 4), bad_dtype))
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        gr_mod(h_ok, ctx_ok, prev_diag=_p5_make_forbidden_tensor((6, 4), bad_dtype))

    base_cache = {
        "log_probs": torch.zeros(2, 6, 4, dtype=torch.float32),
        "cand_alpha": torch.zeros(2, 6, 4, dtype=torch.float32),
        "loto_alpha": torch.zeros(2, 6, 4, dtype=torch.float32),
        "mix_alpha": torch.zeros(2, 6, dtype=torch.float32),
    }
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        compute_grpo_loto_router_loss(
            {"grpo_router_cache": base_cache}, _p5_make_forbidden_tensor((6,), bad_dtype)
        )
    with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
        compute_grpo_loto_router_loss(
            {
                "grpo_router_cache": {
                    **base_cache,
                    "cand_alpha": _p5_make_forbidden_tensor((2, 6, 4), bad_dtype),
                }
            },
            torch.zeros(6, dtype=torch.float32),
        )

    p_bad = nn.Parameter(_p5_make_forbidden_tensor((4, 4), bad_dtype), requires_grad=False)
    with pytest.raises(TypeError, match=r"V15_STRICT_FP32_VIOLATION"):
        MuonHybridOptimizer([p_bad], strict_v15_fp32=True)

    p_g = nn.Parameter(torch.ones(4, dtype=torch.float32))
    opt_g = MuonHybridOptimizer([p_g], strict_v15_fp32=True)
    p_g.grad_dtype = None
    p_g.grad = _p5_make_forbidden_tensor((4,), bad_dtype)  # type: ignore[assignment]
    with pytest.raises(TypeError, match=r"V15_STRICT_FP32_VIOLATION"):
        opt_g.step()


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    base_q=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    gap=st.floats(min_value=1e-3, max_value=2.0, allow_nan=False, allow_infinity=False),
    n_nan_steps=st.integers(min_value=1, max_value=8),
)
def test_p5_crps_zero_sync_nan_monotonic_guard_and_muon_skipped_step_counter(
    base_q: float, gap: float, n_nan_steps: int
) -> None:
    """#2826 Items 7 & 8: Zero-sync CRPS NaN/unsorted guard + Muon skipped-NaN step counter."""
    from mars_titan.models.mmarrs.autotuner_sota import MuonHybridOptimizer
    from mars_titan.models.mmarrs.omni_5family_grand_synthesis_sota import (
        exact_discrete_crps_oq_fp64,
        sqf_linear_crps_fp64,
    )

    q_valid = torch.tensor([[base_q, base_q + gap, base_q + 2.0 * gap]], dtype=torch.float64)
    q_unsorted = torch.tensor([[base_q + gap, base_q, base_q + 2.0 * gap]], dtype=torch.float64)
    q_nan_masked = torch.tensor([[base_q + 10.0, float("nan"), base_q - 10.0]], dtype=torch.float64)
    m_w = torch.tensor([0.25, 0.50, 0.25], dtype=torch.float64)
    taus = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float64)
    y_t = torch.tensor([base_q + 0.5 * gap], dtype=torch.float64)

    for fn, w_t in ((exact_discrete_crps_oq_fp64, m_w), (sqf_linear_crps_fp64, taus)):
        with pytest.raises(ValueError, match=r"monotonically non-decreasing"):
            fn(q_unsorted, w_t, y_t, sort_quantiles=False)
        with pytest.raises(ValueError, match=r"monotonically non-decreasing"):
            fn(q_nan_masked, w_t, y_t, sort_quantiles=False)

    q_batch = torch.cat([q_valid, q_nan_masked], dim=0)
    y_batch = torch.cat([y_t, y_t], dim=0)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        cd_ok = exact_discrete_crps_oq_fp64(q_valid, m_w, y_t, sort_quantiles=False)
        cs_ok = sqf_linear_crps_fp64(q_valid, taus, y_t, sort_quantiles=False)
        cd_mix = exact_discrete_crps_oq_fp64(q_batch, m_w, y_batch, sort_quantiles=False)
        cs_mix = sqf_linear_crps_fp64(q_batch, taus, y_batch, sort_quantiles=False)
    assert guard.clean
    assert torch.isfinite(cd_ok).all() and torch.isfinite(cs_ok).all()
    assert torch.isfinite(cd_mix[0]) and torch.isnan(cd_mix[1])
    assert torch.isfinite(cs_mix[0]) and torch.isnan(cs_mix[1])

    # MuonHybridOptimizer skipped-NaN step counter == 0 bias-correction shrinkage
    p_ref = nn.Parameter(torch.ones(4, dtype=torch.float32))
    opt_ref = MuonHybridOptimizer([p_ref], lr=1e-2, weight_decay=0.0, strict_v15_fp32=True)
    p_ref.grad = torch.full((4,), 0.1, dtype=torch.float32)
    opt_ref.step()

    p_nan = nn.Parameter(torch.ones(4, dtype=torch.float32))
    opt_nan = MuonHybridOptimizer([p_nan], lr=1e-2, weight_decay=0.0, strict_v15_fp32=True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_skip:
        for k_idx in range(int(n_nan_steps)):
            bad_val = float("nan") if (k_idx % 2 == 0) else float("inf")
            p_nan.grad = torch.full((4,), bad_val, dtype=torch.float32)
            opt_nan.step()
    assert g_skip.clean
    assert int(opt_nan.state[p_nan]["step"]) == 0

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_good:
        p_nan.grad = torch.full((4,), 0.1, dtype=torch.float32)
        opt_nan.step()
    assert g_good.clean
    assert int(opt_nan.state[p_nan]["step"]) == 1
    assert torch.equal(p_nan.detach(), p_ref.detach())


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    saved_step=st.integers(min_value=5, max_value=750),
    legacy_kind=st.sampled_from(["int64", "int32", "float32", "float64", "1d_int64"]),
)
def test_p6_muon_optimizer_preserves_step_across_load_state_dict_devices_and_legacy_dtypes(
    saved_step: int, legacy_kind: str
) -> None:
    """#2846 P1-1: `MuonHybridOptimizer.step` preserves tensor `step` across devices/dtypes."""
    from mars_titan.models.mmarrs.autotuner_sota import (
        MuonHybridOptimizer,
        _normalize_muon_step_tensor,
    )

    # 1) Cross-device `load_state_dict()` check (`device="meta"` param vs `device="cpu"` `step`)
    p_meta = nn.Parameter(torch.empty((4, 4), device="meta", dtype=torch.float32))
    opt_meta = MuonHybridOptimizer([{"params": [p_meta], "use_muon": False, "lr": 1e-2}])
    sd_cpu = {
        "state": {
            0: {
                "step": torch.tensor(saved_step, device="cpu", dtype=torch.int64),
                "exp_avg": torch.zeros((4, 4), device="cpu", dtype=torch.float32),
                "exp_avg_sq": torch.ones((4, 4), device="cpu", dtype=torch.float32),
            }
        },
        "param_groups": copy.deepcopy(opt_meta.state_dict()["param_groups"]),
    }
    opt_meta.load_state_dict(sd_cpu)
    assert opt_meta.state[p_meta]["step"].device.type == "cpu"
    p_meta.grad = torch.ones((4, 4), device="meta", dtype=torch.float32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_meta:
        opt_meta.step()
    assert g_meta.clean
    assert opt_meta.state[p_meta]["step"].device.type == "meta"
    assert opt_meta.state[p_meta]["step"].dtype == torch.int64
    assert opt_meta.state[p_meta]["step"].shape == ()

    # Malformed multi-element / bool / complex `step` fails closed
    for bad_s in (
        torch.tensor([1, 2], dtype=torch.int64),
        torch.tensor(True, dtype=torch.bool),
        torch.complex(torch.ones(()), torch.zeros(())),
    ):
        with pytest.raises(ValueError, match=r"Invalid optimizer state\['step'\] tensor"):
            _normalize_muon_step_tensor(bad_s, torch.device("cpu"))
    with pytest.raises(TypeError, match=r"Invalid optimizer state\['step'\]"):
        _normalize_muon_step_tensor(True, torch.device("cpu"))

    # 2) Exact 0.000e+00 AdamW & Muon step=N->N+1 parity across legacy float32/int32/1D tensor state
    p_cont_a = nn.Parameter(torch.ones((4,), dtype=torch.float32))
    p_cont_m = nn.Parameter(torch.eye(4, dtype=torch.float32))
    opt_cont = MuonHybridOptimizer(
        [
            {"params": [p_cont_a], "use_muon": False, "lr": 1e-2, "weight_decay": 0.0},
            {"params": [p_cont_m], "use_muon": True, "lr": 1e-2, "weight_decay": 0.0},
        ],
        strict_v15_fp32=True,
    )
    opt_cont.state[p_cont_a] = {
        "step": torch.tensor(saved_step, dtype=torch.int64),
        "exp_avg": torch.full((4,), 0.1, dtype=torch.float32),
        "exp_avg_sq": torch.full((4,), 0.01, dtype=torch.float32),
    }
    opt_cont.state[p_cont_m] = {
        "step": torch.tensor(saved_step, dtype=torch.int64),
        "momentum_buffer": torch.full((4, 4), 0.05, dtype=torch.float32),
    }
    sd_snap = copy.deepcopy(opt_cont.state_dict())

    p_cont_a.grad = torch.full((4,), 0.1, dtype=torch.float32)
    p_cont_m.grad = torch.full((4, 4), 0.1, dtype=torch.float32)
    opt_cont.step()

    p_res_a = nn.Parameter(torch.ones((4,), dtype=torch.float32))
    p_res_m = nn.Parameter(torch.eye(4, dtype=torch.float32))
    opt_res = MuonHybridOptimizer(
        [
            {"params": [p_res_a], "use_muon": False, "lr": 1e-2, "weight_decay": 0.0},
            {"params": [p_res_m], "use_muon": True, "lr": 1e-2, "weight_decay": 0.0},
        ],
        strict_v15_fp32=True,
    )
    for idx_s in (0, 1):
        if legacy_kind == "int64":
            sd_snap["state"][idx_s]["step"] = torch.tensor(saved_step, dtype=torch.int64)
        elif legacy_kind == "int32":
            sd_snap["state"][idx_s]["step"] = torch.tensor(saved_step, dtype=torch.int32)
        elif legacy_kind == "float32":
            sd_snap["state"][idx_s]["step"] = torch.tensor(float(saved_step), dtype=torch.float32)
        elif legacy_kind == "float64":
            sd_snap["state"][idx_s]["step"] = torch.tensor(float(saved_step), dtype=torch.float64)
        else:
            sd_snap["state"][idx_s]["step"] = torch.tensor([saved_step], dtype=torch.int64)
    opt_res.load_state_dict(sd_snap)
    p_res_a.grad = torch.full((4,), 0.1, dtype=torch.float32)
    p_res_m.grad = torch.full((4, 4), 0.1, dtype=torch.float32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_res:
        opt_res.step()
    assert g_res.clean
    assert int(opt_res.state[p_res_a]["step"]) == saved_step + 1
    assert int(opt_res.state[p_res_m]["step"]) == saved_step + 1
    assert torch.equal(p_res_a.detach(), p_cont_a.detach())
    assert torch.equal(p_res_m.detach(), p_cont_m.detach())


@pytest.mark.parametrize("bad_dtype", _P5_FORBIDDEN_1934_DTYPES)
def test_p6_f3_dca_v15_and_carbon_wrappers_mutators_strict_1934_whitelist(
    bad_dtype: torch.dtype,
) -> None:
    """#2846 P2-1: `_f3_dca_forward`, `_wrapped_forward_session`, and `update_*` enforce #1934."""
    from mars_titan.models.mmarrs.carbon_verified_winners import (
        CliffordRotorMoEAdapter,
        GRPOLOTOToolRouter,
        SigmoidLossFreeFactorMoE,
        attach_cognitive_tools_v3_to_f4,
        attach_sigmoid_factor_moe_to_f3,
    )

    # 1) `_f3_dca_forward` rejects forbidden `context`, `exposures`, `rmt_loadings`, `regime_vec`,
    #    `ood_energy`, `conflict`, `w_opt` under BOTH `v15_active=True` and `v15_active=False`
    m3 = build_family_model("v14c_tied_xasset_cf", family="mmarrs_titan", hidden_dim=32)
    h_dca = attach_dca_to_model(m3, "mmarrs_titan", mode="dca_attn_qkv", use_triton=False)
    try:
        rc = m3.recursive_core
        c_dim = int(rc.context_dim)
        e_dim = int(m3.head.exposures_dim)
        x0 = torch.randn(4, 32, dtype=torch.float32)
        ctx = torch.randn(4, c_dim, dtype=torch.float32)
        exp = torch.randn(4, e_dim, dtype=torch.float32)
        rmt = torch.randn(4, 5, dtype=torch.float32)
        pids = torch.full((4,), 17, dtype=torch.long)
        c_v15 = V15IntraFamilyCoupling(
            V15DeepCouplingConfig(family_id="F3", hidden_dim=32, enabled=True)
        )
        ctx_v15 = V15CouplingContext(enabled=True, fm8_partition_id=pids, as_of_ts_ns=1_000_000)

        for v15_kw in ({}, {"v15_coupling": c_v15, "v15_context": ctx_v15}):
            with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
                rc(
                    x0,
                    _p5_make_forbidden_tensor((4, c_dim), bad_dtype),
                    head=m3.head,
                    verifier=m3.verifier,
                    exposures=exp,
                    rmt_loadings=rmt,
                    **v15_kw,
                )
            for kw_nm, shp in (
                ("exposures", (4, e_dim)),
                ("rmt_loadings", (4, 5)),
                ("regime_vec", (4, c_dim)),
                ("ood_energy", (4,)),
                ("conflict", (4,)),
                ("w_opt", (4,)),
            ):
                base_kw: dict[str, Any] = {
                    "head": m3.head,
                    "verifier": m3.verifier,
                    "exposures": exp,
                    "rmt_loadings": rmt,
                    **v15_kw,
                    kw_nm: _p5_make_forbidden_tensor(shp, bad_dtype),
                }
                with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
                    rc(x0, ctx, **base_kw)
    finally:
        h_dca.detach()

    # 2) `attach_cognitive_tools_v3_to_f4._wrapped_forward_session` & `_wrapped_step_matured`
    m4 = build_family_model("cog_v2_10tools_soft_k3", family="titans_cognitive_core", hidden_dim=32)
    h_v3 = attach_cognitive_tools_v3_to_f4(m4)
    try:
        m4.train()
        c4 = m4.config
        b_ok = {
            "prices": torch.randn(4, c4.prices_dim, dtype=torch.float32),
            "fundamentals": torch.randn(4, c4.fundamentals_dim, dtype=torch.float32),
            "macro": torch.randn(4, c4.macro_dim, dtype=torch.float32),
            "news": torch.randn(4, c4.news_dim, dtype=torch.float32),
            "charts": torch.randn(4, c4.charts_dim, dtype=torch.float32),
            "physics_v4": torch.randn(4, c4.physics_dim, dtype=torch.float32),
            "high_snr_context": torch.randn(4, c4.context_dim, dtype=torch.float32),
            "exposures": torch.randn(4, c4.exposures_dim, dtype=torch.float32),
            "rmt_loadings": torch.randn(4, c4.rmt_dim, dtype=torch.float32),
            "asset_ids": torch.arange(1, 5, dtype=torch.long),
        }
        b_bad_ctx = dict(
            b_ok, high_snr_context=_p5_make_forbidden_tensor((4, c4.context_dim), bad_dtype)
        )
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            m4.forward_session(b_bad_ctx)
        out_ok = m4.forward_session(b_ok)
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            m4.step_matured(
                out_ok["state"],
                matured_batch=b_ok,
                matured_targets=_p5_make_forbidden_tensor((4, 6), bad_dtype),
                matured_preds=out_ok["alpha"].detach(),
            )
    finally:
        h_v3.detach()

    # 3) Bias / advantage mutators (`train()` & `eval()`)
    clif = CliffordRotorMoEAdapter(16, 8, n_routed_experts=4)
    smoe = SigmoidLossFreeFactorMoE(16, 8, n_routed_experts=4)
    grouter = GRPOLOTOToolRouter(16, 8, n_tools=4)
    bad_4 = _p5_make_forbidden_tensor((4,), bad_dtype)
    for is_tr in (True, False):
        clif.train(is_tr)
        smoe.train(is_tr)
        grouter.train(is_tr)
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            clif.update_balance_bias(bad_4)
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            smoe.update_balance_bias(bad_4)
        with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
            grouter.update_matured_advantage_prior(bad_4)

    h_f3_moe = attach_sigmoid_factor_moe_to_f3(m3, n_routed_experts=4)
    try:
        for is_tr in (True, False):
            m3.train(is_tr)
            with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
                m3.recursive_core.update_balance_biases([bad_4])
    finally:
        h_f3_moe.detach()


@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    neg_step=st.integers(min_value=-1000, max_value=-1),
    frac_step=st.floats(min_value=0.1, max_value=0.9, allow_nan=False, allow_infinity=False),
)
def test_p7_muon_step_tensor_rejects_negative_nan_inf_fractional_zero_sync(
    neg_step: int, frac_step: float
) -> None:
    """#2852 P2-1: `_normalize_muon_step_tensor` rejects negative/NaN/Inf/fractional steps."""
    from mars_titan.models.mmarrs.autotuner_sota import (
        MuonHybridOptimizer,
        _normalize_muon_step_tensor,
    )

    bad_scalars: list[Any] = [
        neg_step,
        float(neg_step),
        2.0 + float(frac_step),
        float("nan"),
        float("inf"),
        float("-inf"),
        (1 << 62) + 1,
    ]
    bad_cpu_tensors: list[torch.Tensor] = [
        torch.tensor(neg_step, dtype=torch.int64),
        torch.tensor(neg_step, dtype=torch.int32),
        torch.tensor(-1, dtype=torch.int16),
        torch.tensor(-1, dtype=torch.int8),
        torch.tensor(float(neg_step), dtype=torch.float32),
        torch.tensor(float(neg_step), dtype=torch.float64),
        torch.tensor(2.0 + float(frac_step), dtype=torch.float32),
        torch.tensor(2.0 + float(frac_step), dtype=torch.float64),
        torch.tensor(float("nan"), dtype=torch.float32),
        torch.tensor(float("nan"), dtype=torch.float64),
        torch.tensor(float("nan"), dtype=torch.bfloat16),
        torch.tensor(float("nan"), dtype=torch.float16),
        torch.tensor(float("inf"), dtype=torch.float32),
        torch.tensor(float("-inf"), dtype=torch.float64),
        torch.tensor(1, dtype=torch.uint64),
    ]

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        for bs in bad_scalars:
            with pytest.raises(ValueError, match=r"Invalid optimizer state\['step'\]"):
                _normalize_muon_step_tensor(bs, torch.device("cpu"))
        for bt in bad_cpu_tensors:
            for dst_dev in (torch.device("cpu"), torch.device("meta")):
                with pytest.raises(ValueError, match=r"Invalid optimizer state\['step'\]"):
                    _normalize_muon_step_tensor(bt, dst_dev)

        p = nn.Parameter(torch.ones((4,), dtype=torch.float32))
        opt = MuonHybridOptimizer([{"params": [p], "use_muon": False, "lr": 1e-2}])
        opt.state[p] = {
            "step": torch.tensor(float("nan"), dtype=torch.float32),
            "exp_avg": torch.zeros((4,), dtype=torch.float32),
            "exp_avg_sq": torch.ones((4,), dtype=torch.float32),
        }
        p.grad = torch.full((4,), 0.1, dtype=torch.float32)
        with pytest.raises(ValueError, match=r"Invalid optimizer state\['step'\]"):
            opt.step()
    assert guard.clean


@pytest.mark.parametrize("bad_dtype", _P5_FORBIDDEN_1934_DTYPES)
def test_p7_carbon_list_tuple_state_f3_sigmoe_wrappers_and_v15_coupling(
    bad_dtype: torch.dtype,
) -> None:
    """#2852 P2-2: `_check_mapping_fp32` list/tuple + `attach_sigmoid_factor_moe_to_f3` V15."""
    from mars_titan.models.mmarrs.carbon_verified_winners import (
        attach_cognitive_tools_v3_to_f4,
        attach_sigmoid_factor_moe_to_f3,
    )

    # 1) `_check_mapping_fp32` recurses into `list`/`tuple` in `step_matured`
    m4 = build_family_model("cog_v2_10tools_soft_k3", family="titans_cognitive_core", hidden_dim=32)
    h_v3 = attach_cognitive_tools_v3_to_f4(m4)
    try:
        c4 = m4.config
        b4 = {
            "prices": torch.randn(4, c4.prices_dim, dtype=torch.float32),
            "fundamentals": torch.randn(4, c4.fundamentals_dim, dtype=torch.float32),
            "macro": torch.randn(4, c4.macro_dim, dtype=torch.float32),
            "news": torch.randn(4, c4.news_dim, dtype=torch.float32),
            "charts": torch.randn(4, c4.charts_dim, dtype=torch.float32),
            "physics_v4": torch.randn(4, c4.physics_dim, dtype=torch.float32),
            "high_snr_context": torch.randn(4, c4.context_dim, dtype=torch.float32),
            "exposures": torch.randn(4, c4.exposures_dim, dtype=torch.float32),
            "rmt_loadings": torch.randn(4, c4.rmt_dim, dtype=torch.float32),
            "asset_ids": torch.arange(1, 5, dtype=torch.long),
        }
        out4 = m4.forward_session(b4)
        bad_note = _p5_make_forbidden_tensor((4, 32), bad_dtype)
        for is_tr in (True, False):
            m4.train(is_tr)
            for wrapped_st in (
                dict(out4["state"], cognitive_notes=[bad_note]),
                dict(out4["state"], cognitive_notes=(bad_note,)),
            ):
                with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
                    m4.step_matured(
                        wrapped_st,
                        matured_batch=b4,
                        matured_targets=torch.zeros(4, 6, dtype=torch.float32),
                        matured_preds=out4["alpha"].detach(),
                    )
    finally:
        h_v3.detach()

    # 2) `attach_sigmoid_factor_moe_to_f3` (both standalone AND with DCA) rejects forbidden dtypes
    #    on `forward` / `forward_session` / `step_matured` across `v15_active in {False, True}`
    #    AND standalone `attach_sigmoid_factor_moe_to_f3` works cleanly with `v15_coupling`!
    for with_dca in (False, True):
        m3 = build_family_model("v14c_tied_xasset_cf", family="mmarrs_titan", hidden_dim=32)
        h_dca = (
            attach_dca_to_model(m3, "mmarrs_titan", mode="dca_attn_qkv", use_triton=False)
            if with_dca
            else None
        )
        h_moe = attach_sigmoid_factor_moe_to_f3(m3, n_routed_experts=4)
        try:
            c3 = m3.config
            pids = torch.full((4,), 17, dtype=torch.long)
            b3 = {
                "prices": torch.randn(4, c3.prices_dim, dtype=torch.float32),
                "fundamentals": torch.randn(4, c3.fundamentals_dim, dtype=torch.float32),
                "macro": torch.randn(4, c3.macro_dim, dtype=torch.float32),
                "news": torch.randn(4, c3.news_dim, dtype=torch.float32),
                "charts": torch.randn(4, c3.charts_dim, dtype=torch.float32),
                "physics_v4": torch.randn(4, c3.physics_dim, dtype=torch.float32),
                "high_snr_context": torch.randn(4, c3.context_dim, dtype=torch.float32),
                "exposures": torch.randn(4, c3.exposures_dim, dtype=torch.float32),
                "rmt_loadings": torch.randn(4, c3.rmt_dim, dtype=torch.float32),
                "asset_ids": torch.arange(1, 5, dtype=torch.long),
                "fm8_partition_ids": pids,
            }
            c_on = V15IntraFamilyCoupling(
                V15DeepCouplingConfig(family_id="F3", hidden_dim=32, enabled=True)
            )
            c_off = V15IntraFamilyCoupling(
                V15DeepCouplingConfig(family_id="F3", hidden_dim=32, enabled=False)
            )
            ctx_on = V15CouplingContext(enabled=True, fm8_partition_id=pids, as_of_ts_ns=1_000_000)

            if not with_dca and bad_dtype == torch.float16:
                m3.eval()
                with torch.no_grad():
                    o_base = m3.forward_session(b3)
                    o_off = m3.forward_session(b3, v15_coupling=c_off, v15_context=ctx_on)
                    o_on = m3.forward_session(b3, v15_coupling=c_on, v15_context=ctx_on)
                assert torch.equal(o_base["alpha"], o_off["alpha"])
                assert torch.isfinite(o_on["alpha"]).all()

            b3_bad = dict(
                b3, high_snr_context=_p5_make_forbidden_tensor((4, c3.context_dim), bad_dtype)
            )
            out3_ok = m3.forward_session(b3)
            bad_loads = _p5_make_forbidden_tensor((4,), bad_dtype)
            for is_tr in (True, False):
                m3.train(is_tr)
                with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
                    m3(b3_bad)
                with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
                    m3.forward_session(b3_bad)
                with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
                    m3.forward_session(b3_bad, v15_coupling=c_on, v15_context=ctx_on)
                with pytest.raises(TypeError, match=r"STRICT_FP32_POLICY_VIOLATION \(#1934\)"):
                    m3.step_matured(
                        dict(out3_ok["state"], expert_loads=[bad_loads]),
                        matured_batch=b3,
                        matured_targets=torch.zeros_like(out3_ok["alpha"]),
                        matured_preds=out3_ok["alpha"].detach(),
                    )
        finally:
            h_moe.detach()
            if h_dca is not None:
                h_dca.detach()

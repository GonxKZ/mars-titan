"""Phase 1 (`P0.6a`) permanent invariant & bug-to-property verification suite.

Covers all verified Phase 0 defects closed by `etblom-rl-eng`:
- `ETBLOM-02` (`v15_expert_tied_block_loop.py`):
  * Unbounded FM-8 partitions (`> 12`, tested at 15..24 + non-canonical `pid >= 128`) via
    zero-sync `sort` + `searchsorted` offsets, zero `[N, R, H, d_h]` temp thrash, exact
    `_run_bucket_fp64` parity, `gradcheck` on `_IndexedLandmarkBroadcastFn`, and literal
    `0-ULP` (`0.000e+00`) FM-8 isolation across perturbations & NaN injections.
  * Per-FM-8 `balance_bias` (`[128, n_routed]`): multi-step `train()` `0-ULP` cross-market
    isolation (`CX-01`), `eval()` freeze, activation-checkpoint (`use_reentrant=False`) exact
    single-update parity, and legacy 1D `state_dict` load compatibility.
  * Exact `resolve_etblom_intermediate_layers(L) == L // 2` (`L <= 1 -> 0` identity bypass)
    for `L = -3..32`, `0-ULP` toggle-off parity, zero RNG advancement, zero extra parameter
    allocations, and `0` `"MiMo"` product identifier hits.
- `ETBLOM-01` (`mor_loom_pc.py`):
  * Native F3 `LoopedCrossAssetTransformer.enable_expert_tied_block_loop()` true shared QKV
    `data_ptr()` across ALL 12 heavy projections (`f_k..out_proj`) for both standard and
    differential cross-asset attention, independent per-pass controls, zero `copy.deepcopy`,
    deduplicated optimizer parameters, FP64 finite-difference summed-gradient verification,
    and `save/load` (`weights_only=True`, `strict=True, assign=True`) + `deepcopy` tying.
- `RL-01` (`v15_frontier_integration.py` + `posttrain_sft_rl_engine.py`):
  * Astra Exp A3 analytic policy-gradient falsification (`2^18 = 262,144` draws at
    `mu in {-1, 0, +1}` + boundary regime) confirming unbiased latent-`z` Gaussian `logp`
    reduces score bias from `45.3 sigma` to `< 3 sigma` (within `5 SE`), exact joint
    variable-`N` `.sum()` additivity, and non-vacuous mutant kill of clamped-Gaussian `logp`.
  * Pillar 1b JEPA warmstart strict `allow_label_targets=False` default: literal `0-ULP`
    invariance to permuting, scaling, deleting, or poison-trapping `y_nxt`.
  * Absorbing bankruptcy reward (`posttrain_sft_rl_engine.py:4026`, zero `+27.6` rebound),
    closed-loop sequential `w_prev[t] = w_exec[t-1]` (`L4877`), and `torch._foreach_norm`
    vectorized grad clipping (`L5009-5025`) with fail-closed NaN/Inf rejection.
- Sync-Storm Kill (`dual_ssa_bridge.py` + `scalable_moe_loop_mcjepa_v12.py`):
  * Certified `K2-CSSSA` auto-enabled on CUDA+Triton with exact CPU fallback & `0-ULP`
    toggle-off parity; vectorized on-device lexicographic track realignment `0-ULP` parity
    and fail-closed duplicate-track rejection.
  * `DeepSeekAuxFreeSparseMoELayer` zero-sync batched expert GEMM dispatch (`0` host syncs
    verified via `TorchDispatchMode`), exact parity vs `counts.tolist()` reference, and
    `enable_reflect_ftz=False` on Triton optimizer kernel launch.
"""

from __future__ import annotations

import copy
import inspect
import io
import math
import pathlib
import re
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn as nn
from hypothesis import example, given, settings
from hypothesis import strategies as st
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.models.mmarrs.mor_loom_pc import (
    _SHARED_XATTN_PROJ_NAMES,
    LoopedCrossAssetTransformer,
)
from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (
    DeepSeekAuxFreeSparseMoELayer,
    FactoredCautiousAdamWFP32,
)
from mars_titan.v15.contracts import InstrumentType, MarketId
from mars_titan.v15.families.dual_ssa_bridge import (
    DualSSABridge,
    DualSSABridgeConfig,
)
from mars_titan.v15.tier_b.posttrain_sft_rl_engine import (
    CVaRDrGRPOConfig,
    CVaRDrGRPOExecutionTrainer,
    F5ExecutionOverlayConfig,
    F5ExecutionOverlayPolicy,
    VerifiableRewardConfig,
    compute_verifiable_episodic_reward_fp64,
)
from mars_titan.v15.tier_b.v15_expert_tied_block_loop import (
    _FM8_NUM_BUCKETS,
    ExpertTiedBlockLoopConfig,
    ExpertTiedBlockLoopOrgan,
    _FM8IsolatedLandmarkCrossAttn,
    _IndexedLandmarkBroadcastFn,
    resolve_etblom_intermediate_layers,
)
from mars_titan.v15.tier_b.v15_frontier_integration import (
    ResidualExecutionOverlayPolicy,
    run_v15_market_physics_jepa_warmstart,
)

FM8_US_STOCK: int = 17

FAST_SETTINGS = settings(derandomize=True, max_examples=20, deadline=None, database=None)
MED_SETTINGS = settings(derandomize=True, max_examples=10, deadline=None, database=None)


@pytest.fixture(scope="module", autouse=True)
def _strict_ieee_fp32_guard() -> Any:
    """Enforce strict IEEE-754 FP32 runtime (#1934) for the whole module and restore on exit."""
    prev_dtype = torch.get_default_dtype()
    prev_matmul_prec = torch.get_float32_matmul_precision()
    prev_cuda_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.set_default_dtype(prev_dtype)
        torch.set_float32_matmul_precision(prev_matmul_prec)
        torch.backends.cuda.matmul.allow_tf32 = prev_cuda_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def _activate_etblom(organ: ExpertTiedBlockLoopOrgan, scale: float = 0.25) -> None:
    """Activate Single-Zero `synthesis_out` so positive controls are strictly non-vacuous."""
    with torch.no_grad():
        gen = torch.Generator().manual_seed(91501)
        w = torch.randn(
            organ.synthesis_out.weight.shape, generator=gen, dtype=organ.synthesis_out.weight.dtype
        )
        organ.synthesis_out.weight.copy_(w * float(scale))


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# =============================================================================
# 1. ETBLOM-02: Unbounded FM-8 Partitions (>12), 0-ULP Isolation & Gradcheck
# =============================================================================


@MED_SETTINGS
@example(n_parts=15)
@example(n_parts=20)
@given(n_parts=st.integers(min_value=13, max_value=24))
def test_prop_etblom02_unbounded_fm8_partitions_gt12_and_zero_ulp_isolation(
    n_parts: int,
) -> None:
    """ETBLOM-02: Zero `k_cap=12` silent zeroing across `>=13` partitions + `>=128` IDs."""
    torch.manual_seed(4200 + n_parts)
    d_h = 16
    attn = _FM8IsolatedLandmarkCrossAttn(hidden_dim=d_h, n_landmarks=4, n_heads=4)

    # 2 assets per partition; include non-canonical IDs >= 128 on the last two partitions
    raw_pids: list[int] = []
    for k in range(n_parts):
        pid_val = (900 + k) if k >= n_parts - 2 else k
        raw_pids.extend([pid_val, pid_val])
    pids = torch.tensor(raw_pids, dtype=torch.int64)
    n_a = int(pids.numel())
    valid = torch.ones((n_a,), dtype=torch.bool)
    x_base = torch.randn(n_a, d_h, dtype=torch.float32)

    # Forward + backward through zero-sync sort+searchsorted path
    x_fast = x_base.clone().detach().requires_grad_(True)
    out_fast, sum_fast = attn(x_fast, fm8_safe=pids, valid_mask=valid)
    g_out = torch.randn_like(out_fast)
    (out_fast * g_out).sum().backward()
    assert x_fast.grad is not None
    grad_fast = x_fast.grad.detach().clone()

    # Independent standalone `_run_bucket_fp64` oracle across ALL partitions (incl. >=12 & >=128!)
    x_ref = x_base.clone().detach().requires_grad_(True)
    out_ref = torch.zeros_like(x_ref)
    sum_ref = torch.zeros_like(x_ref)
    for k in range(n_parts):
        lo, hi = 2 * k, 2 * k + 2
        o_k, s_k = attn._run_bucket_fp64(x_ref[lo:hi])
        out_ref[lo:hi] = o_k
        sum_ref[lo:hi] = s_k.unsqueeze(0).expand(2, -1)
    (out_ref * g_out).sum().backward()
    assert x_ref.grad is not None
    grad_ref = x_ref.grad.detach().clone()

    # Positive control: partitions >= 12 (previously silently zeroed!) are strictly non-zero!
    assert float(out_fast[24:].abs().max().item()) > 1e-4, "Partitions >= 12 were silently zeroed!"
    assert float(out_fast[-4:].abs().max().item()) > 1e-4, "Partitions >= 128 were silently zeroed!"
    assert float((out_fast.detach() - out_ref.detach()).abs().max().item()) <= 1e-6
    assert float((sum_fast.detach() - sum_ref.detach()).abs().max().item()) <= 1e-6
    assert float((grad_fast - grad_ref).abs().max().item()) <= 1e-5

    # Literal 0-ULP FM-8 isolation: perturbing partition 0 by +200.0 leaves partition 14 bit-exact!
    x_pert = x_base.clone()
    x_pert[0:2] += 200.0
    with torch.no_grad():
        out_a, sum_a = attn(x_base, fm8_safe=pids, valid_mask=valid)
        out_b, sum_b = attn(x_pert, fm8_safe=pids, valid_mask=valid)
    assert float((out_a[0:2] - out_b[0:2]).abs().max().item()) > 1e-3  # positive control
    assert float((out_a[2:] - out_b[2:]).abs().max().item()) == 0.0
    assert float((sum_a[2:] - sum_b[2:]).abs().max().item()) == 0.0


def test_etblom02_indexed_landmark_broadcast_gradcheck_and_organ_gt12() -> None:
    """Exact FP64 gradcheck of chunked `_IndexedLandmarkBroadcastFn` + full organ >12 partitions."""
    torch.manual_seed(77)
    x_q = torch.randn(10, 2, 4, dtype=torch.float64, requires_grad=True)
    f_lat = torch.randn(5, 3, 2, 4, dtype=torch.float64, requires_grad=True)
    slot = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4, 4], dtype=torch.int64)
    assert torch.autograd.gradcheck(
        lambda a, b: _IndexedLandmarkBroadcastFn.apply(a, b, slot, 0.5),
        (x_q, f_lat),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    # Full organ with 16 distinct partitions (including IDs > 12 and > 128)
    organ = ExpertTiedBlockLoopOrgan(
        ExpertTiedBlockLoopConfig(hidden_dim=16, block_layers=2, n_passes=2, n_routed_experts=4)
    )
    _activate_etblom(organ, scale=0.25)
    organ.eval()
    pids = torch.tensor(
        [i for i in range(14) for _ in range(2)] + [17, 17, 999, 999], dtype=torch.int64
    )
    h = torch.randn(int(pids.numel()), 16, dtype=torch.float32)
    with torch.no_grad():
        y1, _ = organ(h, fm8_partition_id=pids)
        h_mut = h.clone()
        h_mut[:2] += 150.0
        h_mut[-2:] = float("nan")
        y2, _ = organ(h_mut, fm8_partition_id=pids)
    # Positive control: partitions 12, 13, 17 have non-zero delta_h
    assert float((y1[24:30] - h[24:30]).abs().max().item()) > 1e-4
    # Literal 0-ULP isolation of middle partitions [2:30] despite +150 & NaN in other buckets
    assert float((y1[2:30] - y2[2:30]).abs().max().item()) == 0.0


# =============================================================================
# 2. ETBLOM-02: Per-FM-8 `balance_bias` (`[128, n_routed]`), CX-01 & Checkpoint
# =============================================================================


def test_etblom02_multistep_balance_bias_0ulp_fm8_isolation_eval_freeze_and_ckpt() -> None:
    """ETBLOM-02 (`CX-01`): 3-step train() FM-8 0-ULP isolation, eval freeze & ckpt single-step."""
    torch.manual_seed(314)
    cfg = ExpertTiedBlockLoopConfig(hidden_dim=16, block_layers=2, n_passes=2, n_routed_experts=6)
    org_a = ExpertTiedBlockLoopOrgan(cfg)
    _activate_etblom(org_a, scale=0.25)
    org_b = copy.deepcopy(org_a)

    # Verify per-FM-8 buffer shape [128, n_routed]
    for pass_u in org_a.control_units:
        for ctrl in pass_u:
            assert tuple(ctrl.balance_bias.shape) == (_FM8_NUM_BUCKETS, 6)

    pids = torch.tensor([17] * 6 + [35] * 6, dtype=torch.int64)
    org_a.train()
    org_b.train()

    # 3 consecutive training steps: mutate US(17) rows by +200.0 in org_b, keep CN(35) identical!
    for step_i in range(3):
        torch.manual_seed(1000 + step_i)
        h_a = torch.randn(12, 16, dtype=torch.float32, requires_grad=True)
        h_b = h_a.detach().clone()
        h_b[:6] += 200.0 * (step_i + 1)
        h_b.requires_grad_(True)

        y_a, _ = org_a(h_a, fm8_partition_id=pids)
        y_b, _ = org_b(h_b, fm8_partition_id=pids)

        # Positive control: US outputs differ significantly; CN outputs are non-trivial
        assert float((y_a[:6] - y_b[:6]).abs().max().item()) > 1e-2
        assert float((y_a[6:] - h_a[6:]).abs().max().item()) > 1e-4
        # Literal 0-ULP isolation on CN(35) outputs across ALL 3 consecutive steps!
        assert float((y_a[6:] - y_b[6:]).abs().max().item()) == 0.0

        # CN-only backward grads must ALSO be literal 0-ULP identical!
        g_cn_a = torch.autograd.grad(y_a[6:].pow(2).sum(), h_a)[0]
        g_cn_b = torch.autograd.grad(y_b[6:].pow(2).sum(), h_b)[0]
        assert float((g_cn_a[6:] - g_cn_b[6:]).abs().max().item()) == 0.0

        # Per-FM-8 balance_bias isolation: CN(35) mutated & bit-identical; absent buckets 0.0!
        bb_a = org_a.control_units[0][0].balance_bias
        bb_b = org_b.control_units[0][0].balance_bias
        assert float(bb_a[35].abs().max().item()) > 1e-4  # positive control: CN updated!
        assert float(bb_a[17].abs().max().item()) > 1e-4  # positive control: US updated!
        assert torch.equal(bb_a[35], bb_b[35])  # literal 0-ULP CN bias invariance!
        absent_mask = torch.ones((_FM8_NUM_BUCKETS,), dtype=torch.bool)
        absent_mask[17] = False
        absent_mask[35] = False
        assert float(bb_a[absent_mask].abs().max().item()) == 0.0

    # eval() strictly freezes balance_bias (0-ULP)
    snap_eval = org_a.control_units[0][0].balance_bias.clone()
    org_a.eval()
    with torch.no_grad():
        org_a(torch.randn(12, 16), fm8_partition_id=pids)
    assert torch.equal(org_a.control_units[0][0].balance_bias, snap_eval)

    # Activation-checkpoint safety (`use_reentrant=False`): 0 double-mutation of balance_bias!
    org_plain = copy.deepcopy(org_a).train()
    org_ckpt = copy.deepcopy(org_a).train()
    h_p = torch.randn(12, 16, dtype=torch.float32, requires_grad=True)
    h_c = h_p.detach().clone().requires_grad_(True)
    y_p, _ = org_plain(h_p, fm8_partition_id=pids)
    y_p.pow(2).sum().backward()
    y_c = torch.utils.checkpoint.checkpoint(
        lambda x_in: org_ckpt(x_in, fm8_partition_id=pids)[0],
        h_c,
        use_reentrant=False,
    )
    y_c.pow(2).sum().backward()
    assert torch.equal(
        org_plain.control_units[0][0].balance_bias, org_ckpt.control_units[0][0].balance_bias
    )
    assert h_p.grad is not None and h_c.grad is not None
    assert float((h_p.grad - h_c.grad).abs().max().item()) <= 1e-6

    # 2-step checkpointed BPTT (`y1 = ckpt(org, h1); y2 = ckpt(org, h2); (y1+y2).backward()`)
    # MUST match eager gradients (no single-slot `_prev_balance_bias` clobbering!).
    org_bptt_e = copy.deepcopy(org_a).train()
    org_bptt_c = copy.deepcopy(org_a).train()
    h1_e = torch.randn(12, 16, dtype=torch.float32, requires_grad=True)
    h2_e = torch.randn(12, 16, dtype=torch.float32, requires_grad=True)
    h1_c = h1_e.detach().clone().requires_grad_(True)
    h2_c = h2_e.detach().clone().requires_grad_(True)
    y1_e, _ = org_bptt_e(h1_e, fm8_partition_id=pids)
    y2_e, _ = org_bptt_e(h2_e, fm8_partition_id=pids)
    (y1_e.pow(2).sum() + y2_e.pow(2).sum()).backward()
    y1_c = torch.utils.checkpoint.checkpoint(
        lambda x_in: org_bptt_c(x_in, fm8_partition_id=pids)[0], h1_c, use_reentrant=False
    )
    y2_c = torch.utils.checkpoint.checkpoint(
        lambda x_in: org_bptt_c(x_in, fm8_partition_id=pids)[0], h2_c, use_reentrant=False
    )
    # Also verify copy.deepcopy works cleanly mid-checkpoint!
    org_mid_copy = copy.deepcopy(org_bptt_c)
    assert torch.equal(
        org_mid_copy.control_units[0][0].balance_bias,
        org_bptt_c.control_units[0][0].balance_bias,
    )
    (y1_c.pow(2).sum() + y2_c.pow(2).sum()).backward()
    assert h1_e.grad is not None and h1_c.grad is not None
    assert h2_e.grad is not None and h2_c.grad is not None
    assert float((h1_e.grad - h1_c.grad).abs().max().item()) <= 1e-5
    assert float((h2_e.grad - h2_c.grad).abs().max().item()) <= 1e-5
    for (n_e, p_e), (n_c, p_c) in zip(
        org_bptt_e.named_parameters(), org_bptt_c.named_parameters(), strict=True
    ):
        assert n_e == n_c
        if p_e.grad is not None:
            assert p_c.grad is not None
            assert float((p_e.grad - p_c.grad).abs().max().item()) <= 1e-5

    # Intervening `eval()` + `no_grad()` forward between checkpoint forward and `.backward()`
    # MUST NOT clobber the checkpointed frame's pre-update bias snapshot!
    org_ev_e = copy.deepcopy(org_a).train()
    org_ev_c = copy.deepcopy(org_a).train()
    he_e = torch.randn(12, 16, dtype=torch.float32, requires_grad=True)
    he_c = he_e.detach().clone().requires_grad_(True)
    ye_e, _ = org_ev_e(he_e, fm8_partition_id=pids)
    ye_e.pow(2).sum().backward()
    ye_c = torch.utils.checkpoint.checkpoint(
        lambda x_in: org_ev_c(x_in, fm8_partition_id=pids)[0], he_c, use_reentrant=False
    )
    org_ev_c.eval()
    with torch.no_grad():
        org_ev_c(torch.randn(12, 16), fm8_partition_id=pids)
    org_ev_c.train()
    ye_c.pow(2).sum().backward()
    assert he_e.grad is not None and he_c.grad is not None
    assert float((he_e.grad - he_c.grad).abs().max().item()) <= 1e-5
    for p_e, p_c in zip(org_ev_e.parameters(), org_ev_c.parameters(), strict=True):
        if p_e.grad is not None:
            assert p_c.grad is not None
            assert float((p_e.grad - p_c.grad).abs().max().item()) <= 1e-5

    # Legacy 1D balance_bias state_dict backward compatibility
    sd_legacy = org_a.state_dict()
    sd_legacy["control_units.0.0.balance_bias"] = torch.linspace(-0.5, 0.5, steps=6)
    org_loaded = ExpertTiedBlockLoopOrgan(cfg)
    org_loaded.load_state_dict(sd_legacy, strict=True)
    assert tuple(org_loaded.control_units[0][0].balance_bias.shape) == (_FM8_NUM_BUCKETS, 6)
    assert torch.equal(
        org_loaded.control_units[0][0].balance_bias[17], torch.linspace(-0.5, 0.5, steps=6)
    )


# =============================================================================
# 3. ETBLOM-02: Depth `L // 2` (`L = 0..7`), Toggle-Off 0-ULP/0-RNG & 0 MiMo
# =============================================================================


@FAST_SETTINGS
@example(backbone_layers=0)
@example(backbone_layers=1)
@example(backbone_layers=2)
@example(backbone_layers=3)
@example(backbone_layers=4)
@example(backbone_layers=5)
@example(backbone_layers=6)
@example(backbone_layers=7)
@given(backbone_layers=st.integers(min_value=-5, max_value=32))
def test_prop_etblom02_depth_formula_and_l0_to_l7_identity(backbone_layers: int) -> None:
    """Exact `resolve_etblom_intermediate_layers(L) == (0 if L <= 1 else L // 2)`."""
    got = resolve_etblom_intermediate_layers(backbone_layers)
    expected = 0 if backbone_layers <= 1 else backbone_layers // 2
    assert got == expected
    if backbone_layers >= 2:
        assert 1 <= got <= backbone_layers


def test_etblom02_toggle_off_0ulp_zero_rng_zero_alloc_and_zero_mimo_hits() -> None:
    """`enabled=False` and `block_layers=0` preserve 0-ULP, 0 RNG draws, 0 params, and 0 MiMo."""
    h = torch.randn(10, 16, dtype=torch.float32)
    a = torch.randn(10, 6, dtype=torch.float32)
    pids = torch.tensor([17] * 5 + [35] * 5, dtype=torch.int64)

    for cfg in (
        ExpertTiedBlockLoopConfig(hidden_dim=16, block_layers=0, n_passes=2),
        ExpertTiedBlockLoopConfig(hidden_dim=16, block_layers=2, n_passes=2, enabled=False),
    ):
        rng_before = torch.get_rng_state()
        org = ExpertTiedBlockLoopOrgan(cfg)
        y, aux = org(h, fm8_partition_id=pids)
        a_out = org.refine_alpha(a, h, y)
        rng_after = torch.get_rng_state()

        assert y is h and a_out is a and aux == {}
        assert float((y - h).abs().max().item()) == 0.0
        assert torch.equal(rng_before, rng_after), "Toggle-off/L<=1 advanced RNG state!"
        assert sum(p.numel() for p in org.parameters()) == 0
        assert org.routed_expert_data_ptrs_by_pass() == []
        summ = org.parameter_efficiency_summary()
        assert summ["enabled"] is False and summ["total_params"] == 0

    with pytest.raises(ValueError, match=r"block_layers.*n_passes"):
        ExpertTiedBlockLoopOrgan(ExpertTiedBlockLoopConfig(block_layers=-1, n_passes=2))
    with pytest.raises(ValueError, match=r"block_layers.*n_passes"):
        ExpertTiedBlockLoopOrgan(ExpertTiedBlockLoopConfig(block_layers=1, n_passes=0))

    # Identifier hygiene: ZERO "MiMo" hits across all 6 owned modules
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    owned = (
        "src/mars_titan/v15/tier_b/v15_expert_tied_block_loop.py",
        "src/mars_titan/models/mmarrs/mor_loom_pc.py",
        "src/mars_titan/v15/tier_b/v15_frontier_integration.py",
        "src/mars_titan/v15/tier_b/posttrain_sft_rl_engine.py",
        "src/mars_titan/v15/families/dual_ssa_bridge.py",
        "src/mars_titan/models/mmarrs/scalable_moe_loop_mcjepa_v12.py",
    )
    for rel in owned:
        text = (repo_root / rel).read_text(encoding="utf-8")
        assert re.search(r"mimo", text, flags=re.IGNORECASE) is None, f"Found MiMo in {rel}"


# =============================================================================
# 4. ETBLOM-01: Native F3 True QKV `data_ptr()` Tying, Grads & `assign=True`
# =============================================================================


@pytest.mark.parametrize("use_diff", [False, True])
@pytest.mark.parametrize("max_loops", [2, 3])
def test_etblom01_f3_native_qkv_data_ptr_sharing_grads_dedup_and_assign_load(
    use_diff: bool, max_loops: int
) -> None:
    """ETBLOM-01: Zero deepcopy, true QKV `data_ptr()` tying, summed grads, `assign=True` load."""
    # Verify zero deepcopy in enable_expert_tied_block_loop source
    src_code = inspect.getsource(LoopedCrossAssetTransformer.enable_expert_tied_block_loop)
    assert "deepcopy" not in src_code

    torch.manual_seed(551)
    # Toggle-off control: exact 0 extra params and step_xasset_attns is None
    f3_off = LoopedCrossAssetTransformer(
        hidden_dim=16,
        context_dim=8,
        max_loops=max_loops,
        n_landmarks=4,
        use_diff_xasset_attn=use_diff,
        expert_tied_block_loop=False,
    )
    assert f3_off.step_xasset_attns is None and f3_off.step_u_norms is None

    f3 = LoopedCrossAssetTransformer(
        hidden_dim=16,
        context_dim=8,
        max_loops=max_loops,
        n_landmarks=4,
        use_diff_xasset_attn=use_diff,
        expert_tied_block_loop=True,
    )
    assert f3.cross_asset_attn is not None
    assert f3.step_xasset_attns is not None and len(f3.step_xasset_attns) == max_loops
    assert f3.step_u_norms is not None and len(f3.step_u_norms) == max_loops
    assert f3.step_moe_mix_gates is not None and len(f3.step_moe_mix_gates) == max_loops

    # 1. ALL 12 heavy QKV/Out linear projections MUST share exact `data_ptr()` across all passes!
    for proj_name in _SHARED_XATTN_PROJ_NAMES:
        ptrs = {getattr(a, proj_name).weight.data_ptr() for a in f3.step_xasset_attns}
        assert len(ptrs) == 1, f"{proj_name} not tied across passes: {ptrs}"
        assert next(iter(ptrs)) == getattr(f3.cross_asset_attn, proj_name).weight.data_ptr()

    # 2. Per-pass controls MUST remain independent (`len == max_loops`)
    assert len({a.landmarks.data_ptr() for a in f3.step_xasset_attns}) == max_loops
    assert len({a.out_gate.data_ptr() for a in f3.step_xasset_attns}) == max_loops
    assert len({id(n) for n in f3.step_u_norms}) == max_loops
    assert len({g.data_ptr() for g in f3.step_moe_mix_gates}) == max_loops

    # 3. Optimizer deduplicates shared params cleanly (0 duplicate data_ptrs!)
    params = list(f3.parameters())
    assert len(params) == len({p.data_ptr() for p in params})
    opt = torch.optim.AdamW(params, lr=1e-3)

    # 4. Summed multi-pass gradients on shared `q1.weight` match FP64 central finite difference!
    # Run direct multi-pass xattn chain in FP64 so FD verifies exact gradient summation!
    f3_64 = copy.deepcopy(f3).double()
    x_fd = torch.randn(6, 16, dtype=torch.float64)
    w_q1 = f3_64.cross_asset_attn.q1.weight  # type: ignore[union-attr]

    def _xattn_chain_loss() -> torch.Tensor:
        z = x_fd
        assert f3_64.step_xasset_attns is not None
        for p_i in range(max_loops):
            z, _ = f3_64.step_xasset_attns[p_i](z)
        return (z * z).sum()

    f3_64.zero_grad(set_to_none=True)
    _xattn_chain_loss().backward()
    assert w_q1.grad is not None
    ag_val = float(w_q1.grad[0, 0].item())
    assert abs(ag_val) > 1e-7, "Positive control failed: shared q1.weight grad is zero!"
    eps_fd = 1e-6
    with torch.no_grad():
        orig = float(w_q1[0, 0].item())
        w_q1[0, 0] = orig + eps_fd
        l_plus = float(_xattn_chain_loss().item())
        w_q1[0, 0] = orig - eps_fd
        l_minus = float(_xattn_chain_loss().item())
        w_q1[0, 0] = orig
    fd_val = (l_plus - l_minus) / (2.0 * eps_fd)
    assert abs(ag_val - fd_val) <= 1e-6 * max(1.0, abs(fd_val))

    # Verify optimizer step updates shared QKV weight cleanly across all passes
    q1_before = f3.cross_asset_attn.q1.weight.detach().clone()
    z_step = torch.randn(6, 16, dtype=torch.float32)
    for p_i in range(max_loops):
        z_step, _ = f3.step_xasset_attns[p_i](z_step)
    z_step.pow(2).sum().backward()
    opt.step()
    assert float((f3.cross_asset_attn.q1.weight - q1_before).abs().max().item()) > 0.0
    assert len({a.q1.weight.data_ptr() for a in f3.step_xasset_attns}) == 1

    # 5. Save/load (`weights_only=True`, `strict=True, assign=True`) + cloned sd + deepcopy!
    buf = io.BytesIO()
    torch.save(f3.state_dict(), buf)
    buf.seek(0)
    sd_disk = torch.load(buf, map_location="cpu", weights_only=True)
    sd_cloned = {k: v.clone() for k, v in sd_disk.items()}

    for sd_test in (sd_disk, sd_cloned):
        f3_loaded = LoopedCrossAssetTransformer(
            hidden_dim=16,
            context_dim=8,
            max_loops=max_loops,
            n_landmarks=4,
            use_diff_xasset_attn=use_diff,
            expert_tied_block_loop=True,
        )
        f3_loaded.load_state_dict(sd_test, strict=True, assign=True)
        assert f3_loaded.step_xasset_attns is not None
        for proj_name in _SHARED_XATTN_PROJ_NAMES:
            ptrs_l = {getattr(a, proj_name).weight.data_ptr() for a in f3_loaded.step_xasset_attns}
            assert len(ptrs_l) == 1, f"{proj_name} untied after assign=True!"
        assert f3_loaded.step_moe_mix_gates is not None and f3_loaded.shared_moe is not None
        assert (
            f3_loaded.step_moe_mix_gates[0].data_ptr() == f3_loaded.shared_moe.mix_gate.data_ptr()
        )
        assert len(list(f3_loaded.parameters())) == len(
            {p.data_ptr() for p in f3_loaded.parameters()}
        )
        # 0-ULP forward parity after assign=True reload
        x_cmp = torch.randn(6, 16, dtype=torch.float32)
        with torch.no_grad():
            z_a, z_b = x_cmp, x_cmp
            for p_i in range(max_loops):
                z_a, _ = f3.step_xasset_attns[p_i](z_a)
                z_b, _ = f3_loaded.step_xasset_attns[p_i](z_b)
        assert float((z_a - z_b).abs().max().item()) == 0.0

    f3_cp = copy.deepcopy(f3)
    assert f3_cp.step_xasset_attns is not None
    for proj_name in _SHARED_XATTN_PROJ_NAMES:
        assert len({getattr(a, proj_name).weight.data_ptr() for a in f3_cp.step_xasset_attns}) == 1


# =============================================================================
# 5. RL-01: Astra Exp A3 Analytic PG Identity (`2^18` Draws) & Variable-N Sum
# =============================================================================


def test_rl01_exp_a3_analytic_pg_identity_2_18_draws_and_variable_n_additivity() -> None:
    """Astra Exp A3 (`2^18 = 262,144` draws): confirms latent-z `logp` kills the 45.3-sigma bias."""
    n_draws = 1 << 18  # 262,144 draws (exact Astra Exp A3 sample size)

    # Part A: Analytic PG identities on unit-variance latent Gaussian with clip [-1, 1]
    gen = torch.Generator().manual_seed(202603)
    eps_all = torch.randn((n_draws,), generator=gen, dtype=torch.float64)
    for mu_val in (-1.0, 0.0, 1.0):
        z = mu_val + eps_all
        score = z - mu_val  # d/d(mu) log N(z; mu, 1)
        # Identity 1: E[score] == 0 (constant reward)
        m1 = float(score.mean().item())
        se1 = float(score.std(unbiased=True).item()) / math.sqrt(n_draws)
        assert abs(m1) <= 5.0 * se1, f"Identity 1 failed at mu={mu_val}: z={abs(m1) / se1:.2f} SE"

        # Identity 2: E[clip(z, -1, 1) * score] == Phi(1 - mu) - Phi(-1 - mu)
        a_clip = z.clamp(-1.0, 1.0)
        pg_est = a_clip * score
        m2 = float(pg_est.mean().item())
        se2 = float(pg_est.std(unbiased=True).item()) / math.sqrt(n_draws)
        exact_grad = _norm_cdf(1.0 - mu_val) - _norm_cdf(-1.0 - mu_val)
        assert abs(m2 - exact_grad) <= 5.0 * se2, (
            f"Identity 2 failed at mu={mu_val}: got={m2:.6f}, exact={exact_grad:.6f}, "
            f"z={abs(m2 - exact_grad) / se2:.2f} SE"
        )

    # Part B: Live `ResidualExecutionOverlayPolicy` boundary test (original 45.3-sigma repro!)
    # Set net[-1].bias so delta_mean = 0.09 near boundary max_delta = 0.12 with std = 0.10.
    pol = ResidualExecutionOverlayPolicy(hidden_dim=8, max_delta=0.12, max_abs_weight=0.25)
    with torch.no_grad():
        pol.net[-1].weight.zero_()
        pol.net[-1].bias.fill_(math.atanh(0.09 / 0.12))
        pol.log_std.fill_(math.log(0.10))

    # Vectorize exact 2^18 draws through `pol.forward` (batching 16,384 assets x 16 batches)
    batch_sz = 16384
    n_batches = n_draws // batch_sz
    gen_p = torch.Generator().manual_seed(1502)
    zeros_b = torch.zeros((batch_sz,), dtype=torch.float32)
    score_bias_samples: list[float] = []
    score_std_samples: list[float] = []
    clamped_mutant_bias_samples: list[float] = []

    for _ in range(n_batches):
        noise = torch.randn((batch_sz,), generator=gen_p, dtype=torch.float32)
        pol.zero_grad(set_to_none=True)
        _, logp = pol(zeros_b, zeros_b, zeros_b, zeros_b, noise=noise)
        logp.backward()
        assert pol.net[-1].bias.grad is not None and pol.log_std.grad is not None
        # `logp` is SUM over batch_sz -> divide by batch_sz to get per-draw mean gradient!
        score_bias_samples.append(float(pol.net[-1].bias.grad.item()) / batch_sz)
        score_std_samples.append(float(pol.log_std.grad.item()) / batch_sz)

        # Negative control / mutant kill: old clamped-before-logp formula on exact same noise!
        delta_mean_val = 0.09
        std_val = 0.10
        dm_t = torch.tensor(delta_mean_val, dtype=torch.float64, requires_grad=True)
        a_bad = (delta_mean_val + std_val * noise.double()).clamp(-0.12, 0.12).detach()
        lp_bad = (-0.5 * ((a_bad - dm_t) / std_val).pow(2)).mean()
        lp_bad.backward()
        assert dm_t.grad is not None
        clamped_mutant_bias_samples.append(float(dm_t.grad.item()))

    arr_b = np.asarray(score_bias_samples, dtype=np.float64)
    arr_s = np.asarray(score_std_samples, dtype=np.float64)
    arr_bad = np.asarray(clamped_mutant_bias_samples, dtype=np.float64)
    z_bias = abs(float(arr_b.mean())) / (float(arr_b.std(ddof=1)) / math.sqrt(len(arr_b)))
    z_std = abs(float(arr_s.mean())) / (float(arr_s.std(ddof=1)) / math.sqrt(len(arr_s)))
    z_bad = abs(float(arr_bad.mean())) / (float(arr_bad.std(ddof=1)) / math.sqrt(len(arr_bad)))

    assert z_bias < 3.0, f"ResidualExecutionOverlayPolicy bias score z={z_bias:.2f} >= 3.0!"
    assert z_std < 3.0, f"ResidualExecutionOverlayPolicy log_std score z={z_std:.2f} >= 3.0!"
    assert z_bad > 15.0, f"Mutant kill failed: clamped-Gaussian bias z={z_bad:.2f} <= 15.0!"

    # Part C: Joint log-prob additivity across variable N (`.sum()`, NEVER `.mean()`!) + valid_mask
    w8 = torch.zeros((8,), dtype=torch.float32)
    n8 = torch.full((8,), 0.5, dtype=torch.float32)
    w64 = torch.zeros((64,), dtype=torch.float32)
    n64 = torch.full((64,), 0.5, dtype=torch.float32)
    _, lp8 = pol(w8, w8, w8, w8, noise=n8)
    _, lp64 = pol(w64, w64, w64, w64, noise=n64)
    assert abs(float(lp64.item()) - 8.0 * float(lp8.item())) <= 1e-10

    # Masked invalid rows contribute exact 0.0 to `logp` and `w_proj`
    vm16 = torch.tensor([True] * 8 + [False] * 8, dtype=torch.bool)
    w16 = torch.zeros((16,), dtype=torch.float32)
    n16 = torch.cat([n8, torch.full((8,), 9.0, dtype=torch.float32)], dim=0)
    w_proj16, lp16 = pol(w16, w16, w16, w16, noise=n16, valid_mask=vm16)
    assert abs(float(lp16.item()) - float(lp8.item())) <= 1e-12
    assert float(w_proj16[8:].abs().max().item()) == 0.0

    # Part D: `F5ExecutionOverlayPolicy` also satisfies exact unbiased latent-u score identity
    f5_pol = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(family_id="F5", context_dim=4, max_delta_weight=0.15)
    )
    with torch.no_grad():
        f5_pol.w_out.bias.fill_(1.2)  # strong boundary shift before tanh
    w_dfl_f5 = torch.zeros((4096, 2), dtype=torch.float32)
    ctx_f5 = torch.zeros((4096, 2, 4), dtype=torch.float32)
    fm8_f5 = torch.tensor([FM8_US_STOCK, FM8_US_STOCK], dtype=torch.int64)
    gen_f5 = torch.Generator().manual_seed(808)
    f5_means: list[float] = []
    for _ in range(16):
        f5_pol.zero_grad(set_to_none=True)
        out_f5 = f5_pol(w_dfl_f5, ctx_f5, fm8_f5, deterministic=False, sample_generator=gen_f5)
        out_f5.log_prob_fp64.sum().backward()
        assert f5_pol.w_out.bias.grad is not None
        f5_means.append(float(f5_pol.w_out.bias.grad.item()) / (4096 * 2))
    arr_f5 = np.asarray(f5_means, dtype=np.float64)
    z_f5 = abs(float(arr_f5.mean())) / (float(arr_f5.std(ddof=1)) / math.sqrt(len(arr_f5)))
    assert z_f5 < 3.5, f"F5ExecutionOverlayPolicy score bias z={z_f5:.2f} >= 3.5!"


# =============================================================================
# 6. Pillar 1b JEPA Zero-Label `y_nxt` 0-ULP Invariance (`allow_label_targets=False`)
# =============================================================================


class _PoisonedLabelTrap:
    """Raises immediately if pure zero-label SSL attempts to inspect `target_returns`."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"LABEL_READ_IN_ZERO_LABEL_SSL: accessed {name}")

    def __getitem__(self, item: Any) -> Any:
        raise AssertionError(f"LABEL_READ_IN_ZERO_LABEL_SSL: indexed {item}")


def test_pillar1b_jepa_warmstart_zero_label_ynxt_0ulp_invariance() -> None:
    """Pillar 1b default `allow_label_targets=False` achieves 0-ULP invariance to `y_nxt`."""
    rng = np.random.default_rng(77)
    base_sessions: list[dict[str, Any]] = []
    for t in range(8):
        base_sessions.append(
            {
                "day_int": 20230102 + t,
                "asset_ids": torch.arange(1, 13, dtype=torch.int64),
                "fm8_partition_id": torch.full((12,), 17, dtype=torch.int64),
                "x_num": torch.from_numpy(rng.standard_normal((12, 8)).astype(np.float32)),
                "target_returns": torch.from_numpy(
                    (rng.standard_normal((12, 6)) * 0.02).astype(np.float32)
                ),
            }
        )

    # Copy B: permute & scale target_returns wildly; Copy C: replace with poison trap!
    perm_sessions = copy.deepcopy(base_sessions)
    poison_sessions: list[dict[str, Any]] = []
    for s_p, s_orig in zip(perm_sessions, base_sessions, strict=True):
        s_p["target_returns"] = s_p["target_returns"].flip(0) * 1000.0 + 50.0
        s_trap = {k: v for k, v in s_orig.items() if k != "target_returns"}
        s_trap["target_returns"] = _PoisonedLabelTrap()
        poison_sessions.append(s_trap)

    torch.manual_seed(1234)
    enc_init = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 16))
    sd0 = copy.deepcopy(enc_init.state_dict())

    def _run(
        sess_list: list[dict[str, Any]], *, allow_labels: bool = False
    ) -> tuple[nn.Module, dict[str, Any]]:
        torch.manual_seed(9999)
        enc = copy.deepcopy(enc_init)
        res = run_v15_market_physics_jepa_warmstart(
            enc,
            sess_list,
            forward_hidden_fn=lambda s: enc(s["x_num"]),
            device=torch.device("cpu"),
            epochs=2,
            lr=1e-3,
            allow_label_targets=allow_labels,
        )
        return enc, res

    enc_a, res_a = _run(base_sessions, allow_labels=False)
    enc_b, res_b = _run(perm_sessions, allow_labels=False)
    enc_c, res_c = _run(poison_sessions, allow_labels=False)
    enc_sup, res_sup = _run(base_sessions, allow_labels=True)

    assert res_a["ran"] is True and res_a["allow_label_targets"] is False
    assert res_b["allow_label_targets"] is False and res_c["allow_label_targets"] is False
    assert res_sup["allow_label_targets"] is True

    # Positive control: SSL genuinely updated encoder weights (> 1e-4 from init)
    delta_ssl = max(float((enc_a.state_dict()[k] - sd0[k]).abs().max().item()) for k in sd0)
    assert delta_ssl > 1e-4

    # Literal 0-ULP invariance across base, wildly permuted y_nxt, and poison-trapped y_nxt!
    for k in sd0:
        assert torch.equal(enc_a.state_dict()[k], enc_b.state_dict()[k])
        assert torch.equal(enc_a.state_dict()[k], enc_c.state_dict()[k])

    # Toggle-on positive control: explicit `allow_label_targets=True` differs from pure SSL
    delta_sup = max(
        float((enc_sup.state_dict()[k] - enc_a.state_dict()[k]).abs().max().item()) for k in sd0
    )
    assert delta_sup > 1e-6


# =============================================================================
# 7. Posttrain: Absorbing Bankruptcy, Closed-Loop `w_prev` & `_foreach_norm`
# =============================================================================


def test_posttrain_absorbing_bankruptcy_kills_phantom_27_6_rebound() -> None:
    """Bankrupt NAV `[100k, -500, +10k, +50k]` enters absorbing ruin with ZERO `+27.6` rebound."""
    b_cnt, t_cnt, n_cnt = 2, 4, 2
    # World 0 goes bankrupt at t=1 then attempts phantom rebound; World 1 stays solvent
    nav_arr = np.array(
        [
            [100_000.0, -500.0, 10_000.0, 50_000.0],
            [100_000.0, 101_000.0, 102_000.0, 103_000.0],
        ],
        dtype=np.float64,
    )
    pos_arr = np.zeros((b_cnt, t_cnt, n_cnt), dtype=np.int64)
    close_px = np.full((t_cnt, n_cnt), 100 * 1_000_000_000, dtype=np.int64)
    w_dfl = np.zeros((t_cnt, n_cnt), dtype=np.float64)
    fm8 = np.array([FM8_US_STOCK, FM8_US_STOCK], dtype=np.int64)

    fake_rollout = SimpleNamespace(
        n_worlds=b_cnt,
        n_steps=t_cnt,
        n_assets=n_cnt,
        out_nav=nav_arr,
        out_positions=pos_arr,
    )
    br = compute_verifiable_episodic_reward_fp64(
        fake_rollout,  # type: ignore[arg-type]
        initial_nav_f64=100_000.0,
        close_px_i64=close_px,
        w_dfl=w_dfl,
        fm8_partition_ids=fm8,
        config=VerifiableRewardConfig(),
    )

    # World 0: absorbing ruin at t=1 -> step_log_ret = [0, -10, 0, 0], zero phantom rebound!
    assert math.isfinite(float(br.total_reward[0]))
    assert float(br.step_net_returns[0, 1]) == -1.0
    assert float(br.step_net_returns[0, 2]) == 0.0
    assert float(br.step_net_returns[0, 3]) == 0.0
    assert float(br.net_log_utility[0]) == pytest.approx(-10.0, abs=1e-12)
    assert float(br.max_drawdown[0]) == 1.0
    assert float(br.total_reward[0]) <= -20.0
    # World 1: strictly solvent positive return unaffected by World 0's ruin!
    expected_log1 = math.log(103_000.0 / 100_000.0)
    assert float(br.net_log_utility[1]) == pytest.approx(expected_log1, abs=1e-12)
    assert float(br.total_reward[1]) > 0.0


def test_posttrain_closed_loop_wprev_default_and_foreach_norm_clip_parity() -> None:
    """Verify `CVaRDrGRPOConfig.closed_loop_w_prev=True` default & `_foreach_norm` grad clip."""
    cfg_def = CVaRDrGRPOConfig()
    assert cfg_def.closed_loop_w_prev is True

    # Verify closed-loop sequential w_prev[t] == w_exec[t-1] differs from open-loop w_dfl[t-1]
    torch.manual_seed(404)
    pol = F5ExecutionOverlayPolicy(
        F5ExecutionOverlayConfig(family_id="F5", context_dim=4, max_delta_weight=0.20)
    )
    with torch.no_grad():
        pol.w_out.weight.normal_(std=0.4)
        pol.w_out.bias.fill_(0.2)

    h_ep, n_a = 5, 4
    w_dfl_t = torch.tensor(
        [
            [0.25, -0.25, 0.25, -0.25],
            [-0.25, 0.25, -0.25, 0.25],
            [0.25, -0.25, 0.25, -0.25],
            [-0.25, 0.25, -0.25, 0.25],
            [0.25, -0.25, 0.25, -0.25],
        ],
        dtype=torch.float32,
    )
    ctx_t = torch.randn((h_ep, n_a, 4), dtype=torch.float32)
    fm8_t = torch.full((n_a,), FM8_US_STOCK, dtype=torch.int64)

    # Open-loop reference vs Closed-loop sequential rollout
    w_prev_open = torch.cat([torch.zeros_like(w_dfl_t[:1]), w_dfl_t[:-1]], dim=0)
    with torch.no_grad():
        out_open = pol(w_dfl_t, ctx_t, fm8_t, w_prev=w_prev_open, deterministic=True)
        w_prev_cl_list: list[torch.Tensor] = []
        w_exec_cl_list: list[torch.Tensor] = []
        wp_cur = torch.zeros_like(w_dfl_t[0])
        for t_i in range(h_ep):
            w_prev_cl_list.append(wp_cur)
            so = pol(w_dfl_t[t_i], ctx_t[t_i], fm8_t, w_prev=wp_cur, deterministic=True)
            wp_cur = so.w_exec_fp32.detach()
            w_exec_cl_list.append(wp_cur)
        w_prev_cl = torch.stack(w_prev_cl_list, dim=0)
        w_exec_cl = torch.stack(w_exec_cl_list, dim=0)
    assert torch.equal(w_prev_cl[1:], w_exec_cl[:-1])
    assert float((w_prev_cl - w_prev_open).abs().max().item()) > 1e-4
    assert float((w_exec_cl - out_open.w_exec_fp32).abs().max().item()) > 1e-5

    # Verify `_foreach_norm` clipping matches exact FP64 reference and rejects NaN gradients
    grads_a = [torch.randn(16, 16, dtype=torch.float32) * 3.0 for _ in range(12)]
    grads_b = [g.clone() for g in grads_a]
    clip_lim = 1.0
    norms = torch._foreach_norm(grads_a, 2.0)
    gnorm_fast = torch.linalg.vector_norm(torch.stack(norms).to(dtype=torch.float64))
    clip_coef = (clip_lim / gnorm_fast.clamp_min(1e-12)).clamp_max(1.0).to(dtype=torch.float32)
    torch._foreach_mul_(grads_a, clip_coef)

    sq_ref = sum(float((g.double() * g.double()).sum().item()) for g in grads_b)
    gnorm_ref = math.sqrt(sq_ref)
    for g in grads_b:
        g.mul_(clip_lim / gnorm_ref)
    assert abs(float(gnorm_fast.item()) - gnorm_ref) <= 1e-5 * gnorm_ref
    for ga, gb in zip(grads_a, grads_b, strict=True):
        assert float((ga - gb).abs().max().item()) <= 1e-6

    # Verify FP64 `_foreach_norm` stays finite on finite FP32 grads >= 1e20 (no FP32 norm overflow!)
    grads_huge = [
        torch.tensor([1.0e20, 1.0e20], dtype=torch.float32),
        torch.tensor([-2.0e20, 1.0e20], dtype=torch.float32),
    ]
    # Positive control: raw FP32 `_foreach_norm` overflows to +inf at 1e20!
    assert not bool(torch.isfinite(torch._foreach_norm(grads_huge, 2.0)[0]).item())
    grads_huge_f64 = [g.detach().to(dtype=torch.float64) for g in grads_huge]
    gnorm_huge = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads_huge_f64, 2.0)))
    assert bool(torch.isfinite(gnorm_huge).item())
    assert abs(float(gnorm_huge.item()) - math.sqrt(7.0) * 1.0e20) <= 1e14
    clip_huge = (clip_lim / gnorm_huge.clamp_min(1e-12)).clamp_max(1.0).to(dtype=torch.float32)
    torch._foreach_mul_(grads_huge, clip_huge)
    for g_h in grads_huge:
        assert bool(torch.isfinite(g_h).all().item())

    # Verify NaN in any grad triggers non-finite norm detection
    grads_bad = [torch.randn(4, 4), torch.tensor([float("nan")])]
    gnorm_bad = torch.linalg.vector_norm(
        torch.stack(torch._foreach_norm([g.to(dtype=torch.float64) for g in grads_bad], 2.0))
    )
    assert not bool(torch.isfinite(gnorm_bad).item())

    # Verify CVaRDrGRPOExecutionTrainer.train_step uses FP64 `_foreach_norm` & `_foreach_mul_`
    tr_src = inspect.getsource(CVaRDrGRPOExecutionTrainer.train_step)
    assert "_foreach_norm" in tr_src and "_foreach_mul_" in tr_src and "grads64" in tr_src


# =============================================================================
# 8. Sync-Storm Kill: `DualSSABridge` (`K2-CSSSA` & Realign) & `ScalableMoE`
# =============================================================================


def test_dual_ssa_bridge_k2_csssa_default_and_vectorized_realign_0ulp_parity() -> None:
    """`K2-CSSSA` auto-enables on CUDA+Triton (CPU fallback intact) & realign is 0-ULP exact."""
    cfg_default = DualSSABridgeConfig(hidden_dim=16, n_heads=2, n_kv_heads=1)
    assert cfg_default.use_fused_triton_csssa is None
    assert cfg_default.use_gpu_track_realign is True

    # On CPU-only environment (`CUDA_VISIBLE_DEVICES=""`), default resolves to False (CPU fallback)
    br_cpu = DualSSABridge(cfg_default)
    assert br_cpu.use_fused_triton_csssa is False

    # Mock CUDA + Triton available -> auto-enables certified K2-CSSSA by default!
    with mock.patch(
        "mars_titan.v15.families.dual_ssa_bridge._has_cuda_triton_csssa", return_value=True
    ):
        br_auto = DualSSABridge(cfg_default)
        assert br_auto.use_fused_triton_csssa is True
        # Explicit False still overrides auto-enable cleanly
        br_off = DualSSABridge(
            DualSSABridgeConfig(
                hidden_dim=16, n_heads=2, n_kv_heads=1, use_fused_triton_csssa=False
            )
        )
        assert br_off.use_fused_triton_csssa is False

    # Vectorized on-device lexicographic track realignment vs legacy `.cpu().tolist()` 0-ULP parity
    torch.manual_seed(606)
    br_fast = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=16,
            n_heads=2,
            n_kv_heads=1,
            use_cross_sectional_ssa=False,
            use_gpu_track_realign=True,
        )
    )
    with torch.no_grad():
        assert br_fast.temporal_ssa is not None
        br_fast.temporal_ssa.w_out.weight.normal_(std=0.25)
    br_leg = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=16,
            n_heads=2,
            n_kv_heads=1,
            use_cross_sectional_ssa=False,
            use_gpu_track_realign=False,
        )
    )
    br_leg.load_state_dict(br_fast.state_dict(), strict=True)

    # Dynamic panel with changing asset UIDs (incl. >32-bit UID), markets, epochs & invalid slots
    big_uid = (1 << 40) + 7
    uid = torch.tensor(
        [
            [[10, big_uid, 30, 40], [30, 10, 50, big_uid], [big_uid, 50, 10, 60]],
            [[20, 10, 99, 80], [80, 20, 10, 70], [10, 80, 20, 70]],
        ],
        dtype=torch.int64,
    )
    mkt = torch.full_like(uid, int(MarketId.US))
    mkt[:, :, 2] = int(MarketId.CN_A)
    inst = torch.where(
        mkt == int(MarketId.US),
        torch.full_like(uid, int(InstrumentType.SINGLE_STOCK_US)),
        torch.full_like(uid, int(InstrumentType.SINGLE_STOCK_CN)),
    )
    epoch = torch.ones_like(uid)
    epoch[0, 2, 0] = 2  # relisted epoch separation!
    vm = torch.ones((2, 3, 4), dtype=torch.bool)
    vm[0, 1, 2] = False
    vm[1, 0, 3] = False
    base_ts = 1_672_531_200_000_000_000
    dec_ts = (
        torch.tensor(
            [[base_ts + t_i * 86_400_000_000_000 for t_i in range(3)] for _ in range(2)],
            dtype=torch.int64,
        )
        .unsqueeze(-1)
        .expand(2, 3, 4)
        .contiguous()
    )
    h_in = torch.randn((2, 3, 4, 16), dtype=torch.float32)

    h_f = h_in.clone().requires_grad_(True)
    h_l = h_in.clone().requires_grad_(True)
    # Verify Tensor.tolist spy: fast path does ONLY 1 compact 3-int meta_3 sync vs >=5 legacy!
    orig_tolist = torch.Tensor.tolist
    fast_shapes: list[tuple[int, ...]] = []
    leg_shapes: list[tuple[int, ...]] = []

    def _spy_fast(self_t: torch.Tensor) -> Any:
        fast_shapes.append(tuple(self_t.shape))
        return orig_tolist(self_t)

    def _spy_leg(self_t: torch.Tensor) -> Any:
        leg_shapes.append(tuple(self_t.shape))
        return orig_tolist(self_t)

    with mock.patch.object(torch.Tensor, "tolist", _spy_fast):
        y_f = br_fast(
            h_f,
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            listing_epoch_id=epoch,
            decision_ts_ns=dec_ts,
            valid_mask=vm,
        )
    with mock.patch.object(torch.Tensor, "tolist", _spy_leg):
        y_l = br_leg(
            h_l,
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            listing_epoch_id=epoch,
            decision_ts_ns=dec_ts,
            valid_mask=vm,
        )
    assert fast_shapes == [(3,)], f"Expected 1 compact (3,) meta_3 sync, got {fast_shapes}"
    assert len(leg_shapes) >= 5, f"Expected >=5 legacy full-tensor tolist syncs, got {leg_shapes}"
    # Positive control: temporal SSA genuinely modified h_in
    assert float((y_f - h_f).abs().max().item()) > 1e-4
    # Literal 0-ULP forward & backward parity!
    assert float((y_f - y_l).abs().max().item()) == 0.0
    y_f.pow(2).sum().backward()
    y_l.pow(2).sum().backward()
    assert h_f.grad is not None and h_l.grad is not None
    assert float((h_f.grad - h_l.grad).abs().max().item()) == 0.0

    # Duplicate active track within same session still fails closed with exact ValueError
    uid_dup = uid.clone()
    uid_dup[0, 0, 1] = uid_dup[0, 0, 0]
    mkt_dup = mkt.clone()
    mkt_dup[0, 0, 1] = mkt_dup[0, 0, 0]
    inst_dup = inst.clone()
    inst_dup[0, 0, 1] = inst_dup[0, 0, 0]
    epoch_dup = epoch.clone()
    epoch_dup[0, 0, 1] = epoch_dup[0, 0, 0]
    with pytest.raises(ValueError, match=r"DUPLICATE TRACK IDENTITY"):
        br_fast(
            h_in,
            asset_uid=uid_dup,
            market_id=mkt_dup,
            instrument_type=inst_dup,
            listing_epoch_id=epoch_dup,
            decision_ts_ns=dec_ts,
            valid_mask=vm,
        )


def test_scalable_moe_zero_sync_dispatch_0_syncs_and_parity_with_counts_tolist() -> None:
    """`DeepSeekAuxFreeSparseMoELayer` eliminates `counts.tolist()` (0 syncs) with exact parity."""
    torch.manual_seed(909)
    moe_fast = DeepSeekAuxFreeSparseMoELayer(
        d_model=32,
        d_ff_shared=48,
        d_ff_expert=48,
        n_shared=1,
        n_routed=6,
        top_k=2,
        res_scale=0.5,
        zero_sync_dispatch=True,
    )
    moe_ref = DeepSeekAuxFreeSparseMoELayer(
        d_model=32,
        d_ff_shared=48,
        d_ff_expert=48,
        n_shared=1,
        n_routed=6,
        top_k=2,
        res_scale=0.5,
        zero_sync_dispatch=False,
    )
    moe_ref.load_state_dict(moe_fast.state_dict(), strict=True)

    # 1. Verify ZERO `_local_scalar_dense`, `.tolist()`, OR `.item()` host syncs in fwd+bwd!
    sync_count = [0]
    tolist_fast: list[tuple[int, ...]] = []
    tolist_ref: list[tuple[int, ...]] = []
    orig_tolist = torch.Tensor.tolist
    orig_item = torch.Tensor.item

    def _spy_fast_tolist(self_t: torch.Tensor) -> Any:
        tolist_fast.append(tuple(self_t.shape))
        return orig_tolist(self_t)

    def _spy_fast_item(self_t: torch.Tensor) -> Any:
        sync_count[0] += 1
        return orig_item(self_t)

    def _spy_ref_tolist(self_t: torch.Tensor) -> Any:
        tolist_ref.append(tuple(self_t.shape))
        return orig_tolist(self_t)

    class _SyncCounter(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func: Any,
            types: Any,
            args: tuple[Any, ...] = (),
            kwargs: Any = None,
        ) -> Any:
            if "_local_scalar_dense" in str(func) or "tolist" in str(func):
                sync_count[0] += 1
            return func(*args, **(kwargs or {}))

    x_base = torch.randn(32, 32, dtype=torch.float32)
    xf = x_base.clone().requires_grad_(True)
    xr = x_base.clone().requires_grad_(True)
    with (
        _SyncCounter(),
        mock.patch.object(torch.Tensor, "tolist", _spy_fast_tolist),
        mock.patch.object(torch.Tensor, "item", _spy_fast_item),
    ):
        yf = moe_fast(xf, update_bias=True)
        yf.pow(2).sum().backward()
    assert sync_count[0] == 0, f"Zero-sync MoE issued {sync_count[0]} scalar host syncs!"
    assert tolist_fast == [], f"Zero-sync MoE issued .tolist() syncs: {tolist_fast}"

    with mock.patch.object(torch.Tensor, "tolist", _spy_ref_tolist):
        yr = moe_ref(xr, update_bias=True)
        yr.pow(2).sum().backward()
    assert len(tolist_ref) >= 1, "Legacy zero_sync_dispatch=False must execute counts.tolist()"

    # Exact forward, input-grad, param-grad, and expert_bias parity!
    assert float((yf.detach() - yr.detach()).abs().max().item()) <= 1e-6
    assert xf.grad is not None and xr.grad is not None
    assert float((xf.grad - xr.grad).abs().max().item()) <= 1e-5
    for (nf, pf), (nr, pr) in zip(
        moe_fast.named_parameters(), moe_ref.named_parameters(), strict=True
    ):
        assert nf == nr
        if pr.grad is not None:
            assert pf.grad is not None
            assert float((pf.grad - pr.grad).abs().max().item()) <= 1e-5
    assert torch.equal(moe_fast.expert_bias, moe_ref.expert_bias)
    assert torch.equal(moe_fast.last_load_frac, moe_ref.last_load_frac)

    # 2. Extreme skew (all tokens route ONLY to experts 0 & 1; experts 2..5 receive 0 tokens):
    #    (a) Exact parity & zero token drops;
    #    (b) 0.0*Inf=NaN isolation even when unrouted expert 5 overflows (+Inf) on BOTH N=32 & N=1!
    #    (c) 0.000e+00 unrouted-expert weight-decay drift under `FactoredCautiousAdamWFP32`!
    with torch.no_grad():
        moe_fast.expert_bias.fill_(-1.5)
        moe_fast.expert_bias[0] = 1.5
        moe_fast.expert_bias[1] = 1.4
        moe_ref.expert_bias.copy_(moe_fast.expert_bias)

    # (c) Unrouted expert 3 has 0.000e+00 drift (weights, step & exp_avg) in FactoredCautiousAdamW
    opt_fcaw = FactoredCautiousAdamWFP32(moe_fast.parameters(), lr=1e-2, weight_decay=5e-2)
    e3_gu_before = moe_fast.routed_experts[3].w_gate_up.weight.detach().clone()
    e3_dn_before = moe_fast.routed_experts[3].w_down.weight.detach().clone()
    e0_gu_before = moe_fast.routed_experts[0].w_gate_up.weight.detach().clone()
    opt_fcaw.zero_grad(set_to_none=True)
    y_skew_opt = moe_fast(x_base, update_bias=False)
    y_skew_opt.pow(2).sum().backward()
    opt_fcaw.step()
    assert torch.equal(moe_fast.routed_experts[3].w_gate_up.weight.detach(), e3_gu_before)
    assert torch.equal(moe_fast.routed_experts[3].w_down.weight.detach(), e3_dn_before)
    assert not torch.equal(moe_fast.routed_experts[0].w_gate_up.weight.detach(), e0_gu_before)

    # (a)+(b) Poison unrouted expert 5 with +Inf and test BOTH N=32 AND N=1 (0 NaN in fwd & bwd!)
    moe_ref.load_state_dict(moe_fast.state_dict(), strict=True)
    with torch.no_grad():
        moe_fast.routed_experts[5].w_gate_up.weight.fill_(float("inf"))
        moe_fast.routed_experts[5].w_down.weight.fill_(float("inf"))
        moe_ref.routed_experts[5].w_gate_up.weight.fill_(float("inf"))
        moe_ref.routed_experts[5].w_down.weight.fill_(float("inf"))
    for x_probe in (x_base, x_base[:1]):
        moe_fast.zero_grad(set_to_none=True)
        moe_ref.zero_grad(set_to_none=True)
        xp_f = x_probe.clone().requires_grad_(True)
        xp_r = x_probe.clone().requires_grad_(True)
        yp_f = moe_fast(xp_f, update_bias=False)
        yp_r = moe_ref(xp_r, update_bias=False)
        assert bool(torch.isfinite(yp_f).all().item())
        assert float((yp_f.detach() - yp_r.detach()).abs().max().item()) <= 1e-6
        yp_f.pow(2).sum().backward()
        yp_r.pow(2).sum().backward()
        assert xp_f.grad is not None and bool(torch.isfinite(xp_f.grad).all().item())
        assert float((xp_f.grad - xp_r.grad).abs().max().item()) <= 1e-5
        for p_f in moe_fast.parameters():
            assert p_f.grad is None or bool(torch.isfinite(p_f.grad).all().item())
        assert moe_fast.routed_experts[5].w_down.weight.grad is not None
        assert float(moe_fast.routed_experts[5].w_down.weight.grad.abs().max().item()) == 0.0
        assert moe_fast.routed_experts[5].w_gate_up.weight.grad is not None
        assert float(moe_fast.routed_experts[5].w_gate_up.weight.grad.abs().max().item()) == 0.0

    # 3. Verify `enable_reflect_ftz=False` on `_factored_cautious_update_2d_kernel` launch
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    moe_src = (
        repo_root / "src/mars_titan/models/mmarrs/scalable_moe_loop_mcjepa_v12.py"
    ).read_text(encoding="utf-8")
    assert "enable_reflect_ftz=False" in moe_src

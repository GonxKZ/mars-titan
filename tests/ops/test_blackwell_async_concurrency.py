"""Property, contract, AST-hygiene & live-CUDA tests for Blackwell async concurrency & D<=4096.

Verifies:
1. NEVER-OOM exact rational theorem across arbitrary job lists on ``sm_120``, ``sm_121``,
   ``sm_90``, and ``cpu`` under both ``rung3_strict_cap2`` and ``dynamic_mps_oom_proof``.
2. Permutation invariance, zero job drop/duplication, strict SM ``<= 100%``, strict
   ``memory_fraction < slot_budget / total_vram``, unified ``sm_121`` single-pool accounting
   (``<= 54.0 GiB``, ``>= 67 GiB`` OS headroom, ``safety_mult >= 1.25``, ``pin_memory=False``),
   and shared OS page-cache slab counted once (``1x``, never ``Wx``).
3. Actionable ``OOMBudgetInfeasibleError`` remediation and fail-closed rejection of
   ``NaN``/``±Inf``/``<=0``/``bool``/``uint*``/``float16``/control-char IDs/foreign Enums.
4. Ultra-wide ``D <= 4096`` (``880.6M`` F1/F2/F4, ``1.28B`` F5, ``1.48B`` F3) monotonicity theorem
   w.r.t. BOTH ``N_eff`` AND ``usable_vram_gb``, exact ``16 B/param`` FP32 VRAM proof, strict
   ``bool`` gating, and 100% backwards compatibility when ``allow_ultra_wide_4096=False``.
5. All 9 PyTorch ``2.14.0+cu130`` ``fp32_precision='ieee'`` knobs (``#1934``), AST check banning
   ``hasattr``, ``mkldnn.allow_tf32`` writes, bare ``assert``, and replay host-syncs.
6. ``OOMProofSlotGuard`` deterministic Pure-FP32 backoff ladder, sticky fail-closed latch, and
   oracle validation.
7. ``BlackwellAsyncPrefetchPipeline`` bit-exact ordering & parity (CPU + live ``GB10`` CUDA for
   both zero-copy unified ``sm_121`` and triple-stream double-buffered discrete ``sm_120``).
8. ``PureFP32CUDAGraphRunner`` parity, 9-knob guard before warmup/capture/replay, shape drift
   rejection & optional eager fallback, forbidden dtype ``TypeError`` (even under eager fallback),
   and live ``GB10`` CUDA Graph parity vs eager FP32.
"""

from __future__ import annotations

import ast
import dataclasses
import enum
import gc
import inspect
import math
import random
import warnings
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from mars_titan.ops import blackwell_async_concurrency as mod
from mars_titan.ops.blackwell_async_concurrency import (
    MEMORY_POOL_SPECS,
    PYTORCH_FP32_PRECISION_KNOB_NAMES,
    SM120_MAX_DYNAMIC_MPS_WORKERS,
    SM121_USABLE_UNIFIED_GIB,
    BackoffStage,
    BlackwellAsyncPrefetchPipeline,
    ConcurrencyJobSpec,
    CUDAGraphContractError,
    MPSWaveScheduler,
    OOMBudgetInfeasibleError,
    OOMProofSlotGuard,
    PureFP32CUDAGraphRunner,
    SlotPausedFailClosedError,
    StrictFP32ViolationError,
    assert_strict_ieee_fp32_knobs,
    compute_oom_proof_concurrency_plan,
    enforce_strict_ieee_fp32_knobs,
    pack_oom_proof_waves,
    read_fp32_precision_knobs,
    strict_ieee_fp32_guard,
    validate_strict_fp32_tensor,
)
from mars_titan.v15.tier_b.intra_family_deep_coupling import CANONICAL_FIVE_FAMILIES
from mars_titan.v15.tier_b.metrics_45_autosize_audit import (
    EffectiveInfoBreakdown,
    EffectiveInfoInputs,
    V15EffectiveInfoAutoSizer,
    get_hardware_profile,
)


class _ForeignIntEnum(enum.IntEnum):
    ONE = 1


def _make_eff_info(n_eff: float, *, ratio: float = 0.25) -> EffectiveInfoBreakdown:
    return EffectiveInfoBreakdown(
        market="US_EQ",
        raw_total_ds1_plus_ds2=max(1, int(min(1e12, max(1.0, n_eff / max(ratio, 1e-6))))),
        shared_cross_dataset_duplicates=0,
        deduplicated_unique_observations=max(1, int(min(1e12, max(1.0, n_eff)))),
        cross_sectional_nominal_n=4213,
        cross_sectional_effective_rank=180.0,
        modality_richness_factor=1.0,
        per_horizon_n_eff={"H_1D": float(n_eff)},
        per_horizon_g_nw={"H_1D": 1.0},
        per_horizon_overlap_len={"H_1D": 1},
        n_eff_total=float(n_eff),
        effective_info_ratio=float(ratio),
    )


def _node_by_knob_label(label: str) -> Any:
    mapping = {
        "backends": torch.backends,
        "cuda.matmul": torch.backends.cuda.matmul,
        "cudnn": torch.backends.cudnn,
        "cudnn.conv": torch.backends.cudnn.conv,
        "cudnn.rnn": torch.backends.cudnn.rnn,
        "mkldnn": torch.backends.mkldnn,
        "mkldnn.matmul": torch.backends.mkldnn.matmul,
        "mkldnn.conv": torch.backends.mkldnn.conv,
        "mkldnn.rnn": torch.backends.mkldnn.rnn,
    }
    return mapping[label]


def _forbidden_torch_dtypes() -> list[torch.dtype]:
    names = (
        "float16",
        "bfloat16",
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
        "float4_e2m1fn_x2",
        "complex64",
        "complex128",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
    )
    out: list[torch.dtype] = []
    for n in names:
        dt = getattr(torch, n, None)
        if isinstance(dt, torch.dtype):
            out.append(dt)
    return out


# ---------------------------------------------------------------------------
# 1. Static AST Hygiene & Security Audit (#1934 + Zero Stubs + Zero Bare Asserts)
# ---------------------------------------------------------------------------


def test_ast_zero_hasattr_zero_mkldnn_write_zero_bare_assert_zero_replay_sync() -> None:
    """Enforce static AST invariants on ``blackwell_async_concurrency.py``."""
    src_path = Path(inspect.getfile(mod))
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            raise AssertionError(
                f"Bare assert forbidden in production module at line {node.lineno}"
            )
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "hasattr"
        ):
            raise AssertionError(f"hasattr() forbidden (ContextProp rule) at line {node.lineno}")
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Attribute) and tgt.attr == "allow_tf32":
                    seg = ast.get_source_segment(source, tgt) or ""
                    if "mkldnn" in seg:
                        raise AssertionError(
                            f"Unconditional mkldnn.allow_tf32 write forbidden at line {node.lineno}"
                        )

    # Verify zero host-device synchronizations inside PureFP32CUDAGraphRunner.replay
    forbidden_sync_attrs = frozenset({"item", "tolist", "cpu", "numpy", "synchronize"})
    replay_found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "PureFP32CUDAGraphRunner":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "replay":
                    replay_found = True
                    for sub in ast.walk(item):
                        if (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr in forbidden_sync_attrs
                        ):
                            raise AssertionError(
                                f"Forbidden host-sync .{sub.func.attr}() inside "
                                f"PureFP32CUDAGraphRunner.replay at line {sub.lineno}"
                            )
    if not replay_found:
        raise AssertionError("PureFP32CUDAGraphRunner.replay method not found in AST")


# ---------------------------------------------------------------------------
# 2. Hypothesis NEVER-OOM Exact Rational Concurrency & LPT Packing Theorems
# ---------------------------------------------------------------------------


_JOB_LIST_STRATEGY = st.lists(
    st.tuples(
        st.floats(min_value=0.1, max_value=75.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.0, max_value=24.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.5, max_value=7200.0, allow_nan=False, allow_infinity=False),
        st.sampled_from((None, 128, 256, 512, 1024, 2048, 3072, 4096)),
        st.booleans(),
        st.sampled_from((1, 2, 4, 8)),
    ),
    min_size=0,
    max_size=18,
)


@settings(derandomize=True, database=None, max_examples=60, deadline=None)
@given(
    raw_jobs=_JOB_LIST_STRATEGY,
    target=st.sampled_from(("sm_120", "sm_121", "sm_90", "cpu")),
    policy=st.sampled_from(("rung3_strict_cap2", "dynamic_mps_oom_proof")),
    shared_slab=st.floats(min_value=0.0, max_value=24.0, allow_nan=False, allow_infinity=False),
    extra_safety=st.floats(min_value=0.0, max_value=0.35, allow_nan=False, allow_infinity=False),
    perm_seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_never_oom_exact_rational_lpt_waves(
    raw_jobs: list[tuple[float, float, float, int | None, bool, int]],
    target: str,
    policy: Any,
    shared_slab: float,
    extra_safety: float,
    perm_seed: int,
) -> None:
    """NEVER-OOM theorem: every packed wave satisfies exact rational memory & SM invariants."""
    spec = MEMORY_POOL_SPECS[target]  # type: ignore[index]
    safety = float(spec.min_safety_mult) + extra_safety
    jobs = [
        ConcurrencyJobSpec(
            job_id=f"job_{i:02d}",
            peak_vram_gib=v,
            worker_private_ram_gib=r,
            estimated_duration_s=d,
            width=w,
            grad_ckpt=ckpt,
            microbatch_size=mb,
        )
        for i, (v, r, d, w, ckpt, mb) in enumerate(raw_jobs)
    ]

    sm_f = Fraction(safety)
    slab_f = Fraction(shared_slab)
    ctx_f = spec.default_cuda_ctx_overhead_gib
    res_f = spec.default_allocator_reserve_gib

    expect_infeasible = False
    for j in jobs:
        vj = Fraction(j.peak_vram_gib)
        rj = Fraction(j.worker_private_ram_gib)
        if spec.is_unified_memory:
            if (vj + rj) * sm_f + slab_f + ctx_f + res_f > spec.usable_vram_gib:
                expect_infeasible = True
                break
        elif target == "cpu":
            if (vj + rj) * sm_f + slab_f > spec.usable_host_ram_gib:
                expect_infeasible = True
                break
        else:
            if vj * sm_f + ctx_f + res_f > spec.usable_vram_gib:
                expect_infeasible = True
                break
            if rj * sm_f + slab_f > spec.usable_host_ram_gib:
                expect_infeasible = True
                break

    if expect_infeasible:
        with pytest.raises(OOMBudgetInfeasibleError, match="OOM_BUDGET_INFEASIBLE") as exc_info:
            pack_oom_proof_waves(
                jobs,
                target=target,
                policy=policy,
                shared_slab_gib=shared_slab,
                safety_mult=safety,
            )
        err = exc_info.value
        assert len(err.recommendations) >= 2, f"Expected actionable recs, got {err.recommendations}"
        assert err.required_gib >= err.available_gib, (
            f"required={err.required_gib} must be >= available={err.available_gib}"
        )
        assert any("microbatch_split" in r for r in err.recommendations), (
            f"Missing microbatch_split recommendation: {err.recommendations}"
        )
        assert any("downgrade_width" in r for r in err.recommendations), (
            f"Missing downgrade_width recommendation: {err.recommendations}"
        )
        return

    plan = pack_oom_proof_waves(
        jobs,
        target=target,
        policy=policy,
        shared_slab_gib=shared_slab,
        safety_mult=safety,
    )
    assert plan.all_certificates_verified is True, "Plan certificates must be verified"
    assert plan.total_jobs == len(jobs), "Total job count mismatch"

    # Zero job dropped, zero job duplicated
    scheduled_ids = [a.job.job_id for wv in plan.waves for a in wv.assignments]
    assert Counter(scheduled_ids) == Counter(j.job_id for j in jobs), (
        "Jobs dropped or duplicated in wave packing"
    )

    cap = spec.rung3_max_workers if policy == "rung3_strict_cap2" else spec.dynamic_mps_max_workers
    for w_idx, wv in enumerate(plan.waves):
        cert = wv.certificate
        w_cnt = len(wv.assignments)
        assert wv.wave_index == w_idx, "Wave index must be sequential"
        assert 1 <= w_cnt <= cap, f"Wave width {w_cnt} violates cap {cap}"
        assert cert.worker_count == w_cnt, "Certificate worker count mismatch"
        assert cert.proven_oom_free is True, "Certificate must assert proven_oom_free"

        sum_v = sum((Fraction(a.job.peak_vram_gib) for a in wv.assignments), Fraction(0, 1))
        sum_r = sum(
            (Fraction(a.job.worker_private_ram_gib) for a in wv.assignments), Fraction(0, 1)
        )
        if spec.is_unified_memory:
            uni_req = (sum_v + sum_r) * sm_f + slab_f + w_cnt * ctx_f + res_f
            assert uni_req <= spec.usable_vram_gib, (
                f"sm_121 unified pool overflow: {float(uni_req)} > {float(spec.usable_vram_gib)}"
            )
            assert cert.total_unified_required_gib is not None, "Missing unified required field"
            assert cert.usable_unified_gib is not None, "Missing usable unified field"
            assert cert.total_unified_required_gib <= cert.usable_unified_gib, (
                "FP64 unified required exceeds usable unified cap"
            )
            assert cert.pin_memory_allowed is False, "sm_121 MUST forbid pin_memory"
        elif target == "cpu":
            host_req = (sum_v + sum_r) * sm_f + slab_f
            assert host_req <= spec.usable_host_ram_gib, "CPU host RAM overflow"
            assert cert.pin_memory_allowed is False, "CPU MUST disable pin_memory"
        else:
            vram_req = sum_v * sm_f + w_cnt * ctx_f + res_f
            host_req = sum_r * sm_f + slab_f
            assert vram_req <= spec.usable_vram_gib, (
                f"{target} VRAM overflow: {float(vram_req)} > {float(spec.usable_vram_gib)}"
            )
            assert host_req <= spec.usable_host_ram_gib, (
                f"{target} host RAM overflow: {float(host_req)} > {float(spec.usable_host_ram_gib)}"
            )
            assert cert.total_vram_required_gib <= cert.usable_vram_gib, "FP64 VRAM overflow"
            assert cert.total_host_ram_required_gib <= cert.usable_host_ram_gib, "FP64 RAM overflow"

        if target != "cpu":
            assert cert.sm_pct_per_worker == 100 // w_cnt, "SM pct must equal 100 // W"
            assert cert.sm_pct_sum <= 100, f"SM sum {cert.sm_pct_sum} > 100"
            frac_sum = Fraction(0, 1)
            for a in wv.assignments:
                slot_f = Fraction(a.job.peak_vram_gib) * sm_f
                assert 0.0 < a.memory_fraction < 1.0, f"Invalid memory_fraction {a.memory_fraction}"
                assert Fraction(a.memory_fraction) < slot_f / spec.total_vram_gib, (
                    "memory_fraction must be strictly < slot_budget / total_vram"
                )
                assert a.memory_fraction < a.slot_vram_budget_gib / float(spec.total_vram_gib), (
                    "FP64 memory_fraction must be strictly < slot_vram_budget_gib / total_vram"
                )
                assert a.env_vars["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == str(100 // w_cnt), (
                    "Missing/wrong CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"
                )
                assert a.env_vars["CUDA_MODULE_LOADING"] == "LAZY", (
                    "Missing CUDA_MODULE_LOADING=LAZY"
                )
                env_mf = float(a.env_vars["MARS_TITAN_MEMORY_FRACTION"])
                assert env_mf == a.memory_fraction, (
                    f"Env MARS_TITAN_MEMORY_FRACTION={a.env_vars['MARS_TITAN_MEMORY_FRACTION']!r} "
                    f"must round-trip bit-exact to {a.memory_fraction!r}"
                )
                assert Fraction(env_mf) < slot_f / spec.total_vram_gib and env_mf < 1.0, (
                    "Parsed env MARS_TITAN_MEMORY_FRACTION violates strict < slot/total_vram"
                )
                assert a.env_vars["PYTORCH_CUDA_ALLOC_CONF"] == spec.allocator_conf, (
                    "Wrong PYTORCH_CUDA_ALLOC_CONF"
                )
                assert a.env_vars["TORCH_CUDA_ARCH_LIST"] == spec.cuda_arch_list, (
                    "Wrong TORCH_CUDA_ARCH_LIST"
                )
                assert a.env_vars["NVIDIA_TF32_OVERRIDE"] == "0", "TF32 override must be 0"
                assert a.pin_memory is spec.pin_memory_allowed, "pin_memory policy mismatch"
                frac_sum += Fraction(a.memory_fraction) * spec.total_vram_gib
            assert frac_sum < spec.usable_vram_gib, "Sum of per-worker VRAM caps exceeds usable"

    # Exact permutation invariance & determinism
    rng = random.Random(perm_seed)
    shuffled = list(jobs)
    rng.shuffle(shuffled)
    plan_shuf = pack_oom_proof_waves(
        shuffled,
        target=target,
        policy=policy,
        shared_slab_gib=shared_slab,
        safety_mult=safety,
    )
    assert plan_shuf.schedule_sha256 == plan.schedule_sha256, "Schedule must be permutation-safe"
    assert [[a.job.job_id for a in wv.assignments] for wv in plan_shuf.waves] == [
        [a.job.job_id for a in wv.assignments] for wv in plan.waves
    ], "Wave job ordering must be deterministic across input permutations"
    if jobs:
        assert plan.estimated_speedup >= 1.0 - 1e-12, "Speedup must be >= 1.0"


@settings(derandomize=True, database=None, max_examples=50, deadline=None)
@given(
    v_lo=st.floats(min_value=0.25, max_value=20.0, allow_nan=False, allow_infinity=False),
    v_add=st.floats(min_value=0.0, max_value=25.0, allow_nan=False, allow_infinity=False),
    priv_ram=st.floats(min_value=0.0, max_value=4.0, allow_nan=False, allow_infinity=False),
    slab=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    target=st.sampled_from(("sm_120", "sm_121")),
    policy=st.sampled_from(("rung3_strict_cap2", "dynamic_mps_oom_proof")),
)
def test_prop_homogeneous_concurrency_plan_monotone_and_maximal(
    v_lo: float,
    v_add: float,
    priv_ram: float,
    slab: float,
    target: str,
    policy: Any,
) -> None:
    """Raising peak_vram_gib never increases W, and W+1 fails the reported bottleneck."""
    spec = MEMORY_POOL_SPECS[target]  # type: ignore[index]
    p_lo = compute_oom_proof_concurrency_plan(
        peak_vram_gib=v_lo,
        target=target,
        worker_private_ram_gib=priv_ram,
        shared_slab_gib=slab,
        policy=policy,
    )
    # Verify exact maximality of p_lo.max_safe_workers
    w_plus = p_lo.max_safe_workers + 1
    if p_lo.max_safe_workers < p_lo.policy_worker_cap:
        assert p_lo.bottleneck_resource != "policy_cap", (
            "Below policy cap, bottleneck cannot be policy_cap"
        )
        sm = spec.default_safety_mult
        v_req = w_plus * Fraction(v_lo) * sm + w_plus * Fraction(1, 1) + Fraction(1, 1)
        h_req = w_plus * Fraction(priv_ram) * sm + Fraction(slab)
        if spec.is_unified_memory:
            uni_req = (
                w_plus * (Fraction(v_lo) + Fraction(priv_ram)) * sm
                + Fraction(slab)
                + w_plus * Fraction(1, 1)
                + Fraction(1, 1)
            )
            assert uni_req > spec.usable_vram_gib, "W+1 would have fit in unified pool"
            assert p_lo.bottleneck_resource == "unified_memory", "Wrong bottleneck tag"
        elif p_lo.bottleneck_resource == "vram":
            assert v_req > spec.usable_vram_gib, "W+1 would have fit in VRAM"
        else:
            assert p_lo.bottleneck_resource == "host_ram", "Expected host_ram bottleneck"
            assert h_req > spec.usable_host_ram_gib, "W+1 would have fit in host RAM"

    v_hi = v_lo + v_add
    try:
        p_hi = compute_oom_proof_concurrency_plan(
            peak_vram_gib=v_hi,
            target=target,
            worker_private_ram_gib=priv_ram,
            shared_slab_gib=slab,
            policy=policy,
        )
    except OOMBudgetInfeasibleError:
        return
    assert p_hi.max_safe_workers <= p_lo.max_safe_workers, (
        f"Monotonicity violated: v_lo={v_lo}->W={p_lo.max_safe_workers}, "
        f"v_hi={v_hi}->W={p_hi.max_safe_workers}"
    )


def test_canonical_sm120_and_sm121_scaling_regimes_and_shared_slab_1x() -> None:
    """Verify exact target worker counts for D=4096, D=2048..3072, D=128..512, and 1x slab."""
    # sm_120 dynamic_mps_oom_proof: D=4096 (55-64 GiB) -> W=1
    for v_4096 in (55.0, 58.79, 64.0):
        pl = compute_oom_proof_concurrency_plan(
            v_4096, "sm_120", policy="dynamic_mps_oom_proof", width=4096, grad_ckpt=True
        )
        assert pl.max_safe_workers == 1, f"D=4096 ({v_4096} GiB) must give W=1, got {pl}"
        assert pl.mps_enabled is False, "W=1 should not enable MPS"
        assert pl.pin_memory is True, "Discrete sm_120 enables pin_memory"
        assert "max_split_size_mb:256" in pl.env_vars["PYTORCH_CUDA_ALLOC_CONF"], (
            "sm_120 allocator conf must include max_split_size_mb:256"
        )

    # sm_120 dynamic_mps_oom_proof: D=2048..3072 (18..34 GiB) -> W=2
    for v_mid in (18.0, 23.744, 25.947, 33.794):
        pl = compute_oom_proof_concurrency_plan(
            v_mid, "sm_120", policy="dynamic_mps_oom_proof", width=2048, grad_ckpt=True
        )
        assert pl.max_safe_workers in (2, 3), f"Unexpected W for {v_mid} GiB: {pl.max_safe_workers}"
        if v_mid >= 25.0:
            assert pl.max_safe_workers == 2, f"Expected W=2 for {v_mid} GiB"
            assert pl.sm_active_thread_pct == 50, "Expected 50% SM per dual-MPS worker"
            assert pl.mps_enabled is True, "Expected MPS active for W=2"

    # sm_120 dynamic_mps_oom_proof: D=128..512 (2.3-4.5 GiB) -> W=8 with 1x shared 40 GiB slab!
    for v_small in (2.3, 4.5):
        pl = compute_oom_proof_concurrency_plan(
            v_small,
            "sm_120",
            worker_private_ram_gib=2.0,
            shared_slab_gib=40.0,
            policy="dynamic_mps_oom_proof",
        )
        assert pl.max_safe_workers == SM120_MAX_DYNAMIC_MPS_WORKERS == 8, (
            f"Expected W=8 for {v_small} GiB with 1x shared slab, got {pl.max_safe_workers}"
        )
        assert pl.sm_active_thread_pct == 12, "100 // 8 must be 12"
        assert pl.certificate.sm_pct_sum == 96, "8 * 12 = 96 <= 100"
        # Shared slab counted ONCE (40 + 8*2*1.15 = 58.4 <= 80.0), NOT 8*40=320!
        assert math.isclose(pl.certificate.total_host_ram_required_gib, 58.4, rel_tol=1e-12), (
            f"Shared slab must be 1x, got {pl.certificate.total_host_ram_required_gib}"
        )

    # sm_120 rung3_strict_cap2 default guardrail: hard cap W <= 2 even for tiny 2.3 GiB
    pl_r3 = compute_oom_proof_concurrency_plan(2.3, "sm_120")
    assert pl_r3.policy == "rung3_strict_cap2", "Default policy must be rung3_strict_cap2"
    assert pl_r3.max_safe_workers == 2, "Rung 3 strict cap must keep W <= 2"
    assert pl_r3.bottleneck_resource == "policy_cap", "Expected policy_cap bottleneck"

    # sm_121 unified GB10: default W=1, dynamic W <= 2, pin_memory=False, safety_mult >= 1.25
    pl_gb10_def = compute_oom_proof_concurrency_plan(0.5, "sm_121", worker_private_ram_gib=0.5)
    assert pl_gb10_def.max_safe_workers == 1, "sm_121 default must be W=1"
    assert pl_gb10_def.pin_memory is False, "sm_121 must enforce pin_memory=False"
    assert pl_gb10_def.certificate.usable_unified_gib == float(SM121_USABLE_UNIFIED_GIB) == 54.0, (
        "sm_121 safe unified cap must be 54.0 GiB"
    )

    pl_gb10_dyn = compute_oom_proof_concurrency_plan(
        0.5,
        "sm_121",
        worker_private_ram_gib=0.5,
        shared_slab_gib=10.0,
        policy="dynamic_mps_oom_proof",
    )
    assert pl_gb10_dyn.max_safe_workers == 2, "sm_121 dynamic caps at W <= 2"
    assert pl_gb10_dyn.pin_memory is False, "sm_121 dynamic must still keep pin_memory=False"
    assert pl_gb10_dyn.certificate.safety_mult == 1.25, "sm_121 default safety_mult must be 1.25"
    # Unified pool: 2 * (0.5 + 0.5) * 1.25 + 10.0 + 2 * 1.0 + 1.0 = 15.5 GiB
    assert math.isclose(
        pl_gb10_dyn.certificate.total_unified_required_gib or 0.0, 15.5, rel_tol=1e-12
    ), f"Unexpected unified total: {pl_gb10_dyn.certificate.total_unified_required_gib}"

    # Unified-pool trap caught: 28 GiB VRAM + 16 GiB RAM each look < 54 separately,
    # yet (28 + 16) * 1.25 + 2 = 57.0 > 54.0 GiB unified -> MUST fail closed!
    with pytest.raises(OOMBudgetInfeasibleError, match="unified_memory"):
        compute_oom_proof_concurrency_plan(
            28.0, "sm_121", worker_private_ram_gib=16.0, shared_slab_gib=0.0
        )


def test_planner_fail_closed_invalid_inputs_and_scheduler_lifecycle() -> None:
    """Reject NaN/Inf/<=0/bool/uint*/float16/Enums/bad IDs/oversized caps and guard waves."""
    for bad_num in (float("nan"), float("inf"), float("-inf"), 0.0, -1.5):
        with pytest.raises(ValueError, match="finite|must be > 0"):
            ConcurrencyJobSpec(job_id="j1", peak_vram_gib=bad_num)

    for bad_type in (True, np.bool_(True), np.uint32(4), np.uint64(4), np.float16(2.0), 1 + 2j):
        with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION|must be finite signed"):
            ConcurrencyJobSpec(job_id="j1", peak_vram_gib=bad_type)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="must be finite signed"):
        ConcurrencyJobSpec(job_id="j1", peak_vram_gib=_ForeignIntEnum.ONE)

    with pytest.raises(TypeError, match="must be strict bool"):
        ConcurrencyJobSpec(job_id="j1", peak_vram_gib=2.0, grad_ckpt=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="control characters"):
        ConcurrencyJobSpec(job_id="bad\nid", peak_vram_gib=2.0)

    with pytest.raises(ValueError, match="non-empty stripped"):
        ConcurrencyJobSpec(job_id=" padded ", peak_vram_gib=2.0)

    with pytest.raises(ValueError, match="SAFETY_MULT_TOO_LOW"):
        compute_oom_proof_concurrency_plan(2.0, "sm_121", safety_mult=1.20)

    with pytest.raises(ValueError, match="UNIFIED_OS_HEADROOM_VIOLATION"):
        compute_oom_proof_concurrency_plan(2.0, "sm_121", usable_vram_gib=60.0)

    with pytest.raises(ValueError, match="POLICY_WORKER_CAP_EXCEEDED"):
        compute_oom_proof_concurrency_plan(2.0, "sm_120", policy="rung3_strict_cap2", max_workers=3)

    with pytest.raises(ValueError, match="POLICY_WORKER_CAP_EXCEEDED"):
        compute_oom_proof_concurrency_plan(
            2.0, "sm_121", policy="dynamic_mps_oom_proof", max_workers=3
        )

    with pytest.raises(ValueError, match="Unsupported hardware target"):
        compute_oom_proof_concurrency_plan(2.0, "sm_999")

    with pytest.raises(ValueError, match="Unsupported concurrency policy"):
        compute_oom_proof_concurrency_plan(2.0, "sm_120", policy="yolo")  # type: ignore[arg-type]

    dup_jobs = [
        ConcurrencyJobSpec(job_id="dup", peak_vram_gib=2.0),
        ConcurrencyJobSpec(job_id="dup", peak_vram_gib=3.0),
    ]
    with pytest.raises(ValueError, match="DUPLICATE_JOB_ID"):
        pack_oom_proof_waves(dup_jobs, "sm_120")

    # MPSWaveScheduler strict non-overlapping lifecycle
    sched = MPSWaveScheduler("sm_120", policy="dynamic_mps_oom_proof")
    with pytest.raises(RuntimeError, match="SCHEDULER_NOT_PLANNED"):
        sched.next_wave()

    jobs = [
        ConcurrencyJobSpec(job_id=f"r{i}", peak_vram_gib=30.0, estimated_duration_s=100.0 + i)
        for i in range(4)
    ]
    plan = sched.plan_waves(jobs)
    assert plan.total_waves == 2, f"4 x 30 GiB should pack into 2 waves of W=2, got {plan}"
    assert plan.estimated_speedup > 1.9, f"Expected ~2x speedup, got {plan.estimated_speedup}"

    w0 = sched.next_wave()
    assert w0 is not None and w0.wave_index == 0, "Expected wave 0 first"
    with pytest.raises(RuntimeError, match="WAVE_IN_FLIGHT"):
        sched.next_wave()
    with pytest.raises(ValueError, match="WAVE_NOT_DISPATCHED"):
        sched.mark_wave_complete(1)
    sched.mark_wave_complete(0)
    with pytest.raises(ValueError, match="WAVE_ALREADY_COMPLETED"):
        sched.mark_wave_complete(0)

    w1 = sched.next_wave()
    assert w1 is not None and w1.wave_index == 1, "Expected wave 1 second"
    sched.mark_wave_complete(1)
    assert sched.next_wave() is None, "Expected None after all waves complete"
    assert sched.completed_wave_indices == (0, 1), "Completed wave indices mismatch"
    assert sched.remaining_wave_count == 0, "No waves should remain"

    out = sched.run_waves(jobs, lambda w: len(w.assignments))
    assert out == [2, 2], f"Expected [2, 2] wave sizes, got {out}"
    hom = sched.plan_homogeneous(4.0)
    assert hom.max_safe_workers == 8, "Expected W=8 homogeneous on sm_120 dynamic"


# ---------------------------------------------------------------------------
# 3. Ultra-Wide D <= 4096 Autosizer Monotonicity & Backwards Compatibility
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=60, deadline=None)
@given(
    fam=st.sampled_from(CANONICAL_FIVE_FAMILIES),
    log_n_lo=st.floats(min_value=2.0, max_value=11.0, allow_nan=False, allow_infinity=False),
    log_n_add=st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    vram_lo=st.floats(min_value=8.0, max_value=96.0, allow_nan=False, allow_infinity=False),
    vram_add=st.floats(min_value=0.0, max_value=96.0, allow_nan=False, allow_infinity=False),
    arch=st.sampled_from(("sm_120", "sm_121")),
    allow_4096=st.booleans(),
)
def test_prop_autosizer_d4096_joint_monotonicity_and_fp32_proof(
    fam: str,
    log_n_lo: float,
    log_n_add: float,
    vram_lo: float,
    vram_add: float,
    arch: str,
    allow_4096: bool,
) -> None:
    """Raising N_eff, usable_vram_gb, or allow_ultra_wide_4096 never shrinks (w, d, params)."""
    sizer = V15EffectiveInfoAutoSizer()
    b_lo = _make_eff_info(10.0**log_n_lo)
    b_hi = _make_eff_info(10.0 ** (log_n_lo + log_n_add))

    base_hw = get_hardware_profile("colab_g4_sm120" if arch == "sm_120" else "gb10_sm121")
    hw_lo = dataclasses.replace(
        base_hw,
        profile_id=f"test_{arch}_lo",
        vram_gb=vram_lo + 12.0,
        usable_vram_gb=vram_lo,
    )
    hw_hi = dataclasses.replace(
        hw_lo,
        profile_id=f"test_{arch}_hi",
        vram_gb=vram_lo + vram_add + 12.0,
        usable_vram_gb=vram_lo + vram_add,
    )

    p_base = sizer.size_family(fam, b_lo, hardware=hw_lo, allow_ultra_wide_4096=allow_4096)
    p_neff = sizer.size_family(fam, b_hi, hardware=hw_lo, allow_ultra_wide_4096=allow_4096)
    p_vram = sizer.size_family(fam, b_lo, hardware=hw_hi, allow_ultra_wide_4096=allow_4096)
    p_both = sizer.size_family(fam, b_hi, hardware=hw_hi, allow_ultra_wide_4096=allow_4096)

    for stronger, label in ((p_neff, "N_eff"), (p_vram, "VRAM"), (p_both, "joint")):
        assert stronger.width >= p_base.width, f"{fam} width shrunk under +{label}"
        assert stronger.depth >= p_base.depth, f"{fam} depth shrunk under +{label}"
        assert stronger.param_budget >= p_base.param_budget, f"{fam} params shrunk under +{label}"

    for plan, cap in (
        (p_base, hw_lo.usable_vram_gb),
        (p_neff, hw_lo.usable_vram_gb),
        (p_vram, hw_hi.usable_vram_gb),
        (p_both, hw_hi.usable_vram_gb),
    ):
        assert plan.est_peak_vram_gb <= cap, f"{fam} VRAM {plan.est_peak_vram_gb} > {cap}"
        assert plan.bytes_per_param_optimizer_fp32 == 16, "Must enforce 16 B/param IEEE FP32"
        assert Fraction(16 * plan.param_budget, 1024**3) < Fraction(cap), (
            "Pure param+grad+AdamW FP32 footprint must fit inside usable cap"
        )
        if not allow_4096:
            assert plan.width <= 2048, f"Default ladder exceeded 2048: {plan.width}"
        else:
            assert plan.width <= 4096, f"Ultra-wide ladder exceeded 4096: {plan.width}"

    # Opting into allow_ultra_wide_4096=True never shrinks relative to False
    p_off = sizer.size_family(fam, b_hi, hardware=hw_hi, allow_ultra_wide_4096=False)
    p_on = sizer.size_family(fam, b_hi, hardware=hw_hi, allow_ultra_wide_4096=True)
    assert p_on.width >= p_off.width, "allow_ultra_wide_4096=True shrunk width"
    assert p_on.depth >= p_off.depth, "allow_ultra_wide_4096=True shrunk depth"
    assert p_on.param_budget >= p_off.param_budget, "allow_ultra_wide_4096=True shrunk params"


def test_autosizer_ultra_wide_4096_exact_family_capacities_and_strict_bool() -> None:
    """Confirm exact D=4096 parameter counts (880.6M F1/F2/F4, 1.28B F5, 1.48B F3) & compat."""
    sizer = V15EffectiveInfoAutoSizer()
    huge_eff = _make_eff_info(1e11)

    g4_default = sizer.size_all_five_families(huge_eff, hardware="colab_g4_sm120")
    g4_wide = sizer.size_all_five_families(
        huge_eff, hardware="colab_g4_sm120", allow_ultra_wide_4096=True
    )
    gb10_wide = sizer.size_all_five_families(
        huge_eff, hardware="gb10_sm121", allow_ultra_wide_4096=True
    )

    for fid in CANONICAL_FIVE_FAMILIES:
        assert g4_default[fid].width == 2048, f"Default {fid} must stay capped at 2048"
        assert g4_wide[fid].width == 4096, f"sm_120 ultra-wide {fid} should reach 4096"
        assert g4_wide[fid].gradient_checkpointing is True, "D=4096 must enable grad_ckpt"
        assert g4_wide[fid].zero_copy_streaming is True, "D=4096 must enable zero_copy"
        assert g4_wide[fid].est_peak_vram_gb <= 84.0, f"sm_120 {fid} exceeds 84 GiB"
        assert gb10_wide[fid].est_peak_vram_gb <= 54.0, f"sm_121 {fid} exceeds 54 GiB"

    # Exact integer parameter counts at width=4096, phys_dim=253
    for fid in ("F1", "F2", "F4"):
        assert g4_wide[fid].param_budget == 880_632_960, f"Unexpected {fid} D=4096 params"
    assert g4_wide["F5"].param_budget == 1_283_286_144, "Unexpected F5 D=4096 params (~1.28B)"
    assert g4_wide["F3"].param_budget == 1_484_612_736, "Unexpected F3 D=4096 params (~1.48B)"

    # On GB10 (54.0 GiB), F3 D=4096 (~58.79 GiB) must NOT OOM -> stops at D=3584!
    assert gb10_wide["F3"].width == 3584, f"Expected F3 GB10 cap at 3584, got {gb10_wide['F3']}"
    assert gb10_wide["F5"].width == 4096, f"Expected F5 GB10 D=4096 fit, got {gb10_wide['F5']}"

    # Strict backwards compatibility check on medium N_eff
    corr = 0.7 * np.eye(8) + 0.3 * np.ones((8, 8))
    eff_small = sizer.compute_effective_information(
        EffectiveInfoInputs(
            market="US",
            horizon_session_counts={"H_1D": (500, 0, 0)},
            horizon_autocorrelations={"H_1D": (0.1,)},
            cross_sectional_spectrum=corr,
        )
    )
    hw_g4 = get_hardware_profile("colab_g4_sm120")
    assert sizer.size_family("F3", eff_small, hardware=hw_g4) == sizer.size_family(
        "F3", eff_small, hardware=hw_g4, allow_ultra_wide_4096=True
    ), "Sub-2048 plans must be identical regardless of allow_ultra_wide_4096"

    # Strict bool enforcement on both methods
    for bad_bool in (1, 0, "true", None, np.bool_(True)):
        with pytest.raises(TypeError, match="allow_ultra_wide_4096 must be strict bool"):
            sizer.size_family(
                "F1",
                huge_eff,
                hardware="colab_g4_sm120",
                allow_ultra_wide_4096=bad_bool,  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="allow_ultra_wide_4096 must be strict bool"):
            sizer.size_all_five_families(
                huge_eff,
                hardware="colab_g4_sm120",
                allow_ultra_wide_4096=bad_bool,  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# 4. All 9 PyTorch 2.14.0+cu130 fp32_precision='ieee' Knobs & Dtype Allowlist
# ---------------------------------------------------------------------------


def test_all_9_fp32_precision_knobs_enforced_and_individually_detected() -> None:
    """Flipping ANY of the 9 PyTorch 2.14 knobs to tf32/none raises StrictFP32ViolationError."""
    assert len(PYTORCH_FP32_PRECISION_KNOB_NAMES) == 9, "Expected exactly 9 knobs"
    with strict_ieee_fp32_guard() as verified:
        assert set(verified.keys()) == set(PYTORCH_FP32_PRECISION_KNOB_NAMES), (
            "Verified knob map must contain all 9 canonical names"
        )
        assert all(v == "ieee" for v in verified.values()), f"Expected all 'ieee': {verified}"

        # ALL 9/9 knobs MUST actively catch 'tf32' (zero silent continues!)
        tested_tf32: set[str] = set()
        for label in PYTORCH_FP32_PRECISION_KNOB_NAMES:
            node = _node_by_knob_label(label)
            enforce_strict_ieee_fp32_knobs()
            node.fp32_precision = "tf32"
            assert read_fp32_precision_knobs()[label] == "tf32", (
                f"Expected knob {label} to read back 'tf32'"
            )
            expected_fqn = "torch.backends" if label == "backends" else f"torch.backends.{label}"
            with pytest.raises(
                StrictFP32ViolationError,
                match=rf"STRICT_FP32_POLICY_VIOLATION.*{expected_fqn}\.fp32_precision='tf32'",
            ) as exc_info:
                assert_strict_ieee_fp32_knobs()
            assert "torch.backends.backends" not in str(exc_info.value), (
                f"Duplicate 'backends.backends' in message: {exc_info.value}"
            )
            tested_tf32.add(label)
        assert tested_tf32 == set(PYTORCH_FP32_PRECISION_KNOB_NAMES), (
            f"Not all 9 knobs verified: {tested_tf32}"
        )

        # Root knobs 'backends' and 'mkldnn' set to 'none' MUST raise explicitly
        for root_lbl in ("backends", "mkldnn"):
            enforce_strict_ieee_fp32_knobs()
            _node_by_knob_label(root_lbl).fp32_precision = "none"
            assert read_fp32_precision_knobs()[root_lbl] == "none", (
                f"Root knob {root_lbl} must read back 'none'"
            )
            fqn = "torch.backends" if root_lbl == "backends" else f"torch.backends.{root_lbl}"
            with pytest.raises(StrictFP32ViolationError, match=rf"{fqn}\.fp32_precision='none'"):
                assert_strict_ieee_fp32_knobs()

        # Legacy matmul precision & autocast & default dtype checks
        enforce_strict_ieee_fp32_knobs()
        torch.set_float32_matmul_precision("high")
        with pytest.raises(StrictFP32ViolationError, match="STRICT_FP32_POLICY_VIOLATION"):
            assert_strict_ieee_fp32_knobs()

        enforce_strict_ieee_fp32_knobs()
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises(StrictFP32ViolationError, match="is_autocast_enabled"):
                assert_strict_ieee_fp32_knobs()

        enforce_strict_ieee_fp32_knobs()
        prev_dt = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float16)
            with pytest.raises(StrictFP32ViolationError, match="get_default_dtype"):
                assert_strict_ieee_fp32_knobs()
        finally:
            torch.set_default_dtype(prev_dt)


def test_validate_strict_fp32_tensor_allowlist_and_forbidden_dtypes() -> None:
    """Allow FP32 (+ opt-in FP64) & signed int/bool; reject bf16/fp16/fp8/fp4/complex/uint."""
    x32 = torch.zeros(4, dtype=torch.float32)
    assert validate_strict_fp32_tensor(x32) is x32, "float32 must pass"

    x64 = torch.zeros(4, dtype=torch.float64)
    with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
        validate_strict_fp32_tensor(x64)
    assert validate_strict_fp32_tensor(x64, allow_float64=True) is x64, "opt-in float64 must pass"

    for aux_dt in (torch.int8, torch.int16, torch.int32, torch.int64, torch.bool):
        t = torch.zeros(3, dtype=aux_dt)
        assert validate_strict_fp32_tensor(t) is t, f"aux {aux_dt} must pass"
        with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
            validate_strict_fp32_tensor(t, allow_auxiliary_int_bool=False)

    for bad_dt in _forbidden_torch_dtypes():
        try:
            t_bad = torch.empty(4, dtype=bad_dt)
        except (RuntimeError, TypeError):
            continue
        with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
            validate_strict_fp32_tensor(t_bad)

    sparse = torch.sparse_coo_tensor(
        torch.tensor([[0], [0]]), torch.tensor([1.0]), (2, 2), check_invariants=True
    )
    with pytest.raises(CUDAGraphContractError, match="torch.strided"):
        validate_strict_fp32_tensor(sparse)

    non_contig = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    with pytest.raises(CUDAGraphContractError, match="NON_CONTIGUOUS_TENSOR"):
        validate_strict_fp32_tensor(non_contig, require_contiguous=True)

    # P2-3: strided nested_tensor MUST be rejected fail-closed!
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*nested tensors is in prototype.*",
            category=UserWarning,
        )
        nested = torch.nested.nested_tensor(
            [torch.ones(2, 3, dtype=torch.float32), torch.ones(1, 3, dtype=torch.float32)]
        )
    with pytest.raises(CUDAGraphContractError, match="nested tensor"):
        validate_strict_fp32_tensor(nested)

    with pytest.raises(TypeError, match="must be torch.Tensor"):
        validate_strict_fp32_tensor([1.0, 2.0])


# ---------------------------------------------------------------------------
# 5. Runtime OOM Circuit-Breaker & Auto-Backoff (OOMProofSlotGuard)
# ---------------------------------------------------------------------------


def test_slot_guard_exact_escalation_ladder_sticky_latch_and_cooldown() -> None:
    """Verify exact ladder: normal -> grad_ckpt -> halve_mb -> empty_cache -> pause_fail_closed."""
    total_b = 96 * (1024**3)
    state = {"used_frac": 0.50}
    emptied_calls = 0

    def _oracle() -> tuple[int, int]:
        used_b = int(round(state["used_frac"] * total_b))
        return total_b - used_b, total_b

    def _empty_cache() -> None:
        nonlocal emptied_calls
        emptied_calls += 1

    guard = OOMProofSlotGuard(
        initial_microbatch_size=8,
        min_microbatch_size=1,
        grad_ckpt_enabled=False,
        warn_watermark=0.80,
        high_watermark=0.85,
        max_empty_cache_retries=2,
        cooldown_steps=3,
        mem_info_oracle=_oracle,
        empty_cache_fn=_empty_cache,
    )

    d0 = guard.check_step(step=0)
    assert d0.stage == BackoffStage.NORMAL, f"Expected NORMAL, got {d0.stage}"
    assert d0.precision_policy == "strict_ieee_fp32", "Must preserve strict_ieee_fp32"

    # Push over high_watermark -> full deterministic escalation ladder
    state["used_frac"] = 0.90
    expected = [
        (BackoffStage.ENABLE_GRAD_CKPT, True, 8, 0, False),
        (BackoffStage.HALVE_MICROBATCH, True, 4, 0, False),
        (BackoffStage.HALVE_MICROBATCH, True, 2, 0, False),
        (BackoffStage.HALVE_MICROBATCH, True, 1, 0, False),
        (BackoffStage.EMPTY_CACHE_RETRY, True, 1, 1, False),
        (BackoffStage.EMPTY_CACHE_RETRY, True, 1, 2, False),
        (BackoffStage.PAUSE_SLOT_FAIL_CLOSED, True, 1, 2, True),
    ]
    for step_idx, (exp_stage, exp_ckpt, exp_mb, exp_ret, exp_paused) in enumerate(expected, 1):
        dec = guard.check_step(step=step_idx)
        assert dec.stage == exp_stage, f"step {step_idx}: {dec.stage} != {exp_stage}"
        assert dec.grad_ckpt_enabled is exp_ckpt, f"step {step_idx}: ckpt mismatch"
        assert dec.microbatch_size == exp_mb, f"step {step_idx}: mb mismatch"
        assert dec.empty_cache_retries_used == exp_ret, f"step {step_idx}: retry mismatch"
        assert dec.paused is exp_paused, f"step {step_idx}: paused mismatch"
        assert dec.precision_policy == "strict_ieee_fp32", "Never drop precision"
        assert dec.allow_tf32 is False and dec.autocast_enabled is False, "Never enable TF32/AMP"

    assert emptied_calls == 2, f"Expected 2 cache flushes, got {emptied_calls}"

    # Sticky pause latch stays paused even when VRAM drops back to 10%!
    state["used_frac"] = 0.10
    d_stuck = guard.check_step(step=99)
    assert d_stuck.stage == BackoffStage.PAUSE_SLOT_FAIL_CLOSED and d_stuck.paused is True, (
        "Pause latch must stay sticky until explicit reset()"
    )
    with pytest.raises(SlotPausedFailClosedError, match="SLOT_PAUSED_FAIL_CLOSED"):
        guard.check_step(step=100, enforce=True)

    # Explicit reset restores operation; verify record_oom_exception + cooldown retry reset
    guard.reset(microbatch_size=1, grad_ckpt_enabled=True, clear_history=True)
    assert guard.paused is False and len(guard.history) == 0, "reset() must clear pause & history"
    d_oom = guard.record_oom_exception(RuntimeError("CUDA out of memory"), step=1)
    assert d_oom.stage == BackoffStage.EMPTY_CACHE_RETRY, "OOM must escalate to empty_cache_retry"
    assert guard.empty_cache_retries_used == 1, "Retry counter must increment"

    # 3 consecutive healthy steps < warn_watermark reset retry counter
    for s in (2, 3, 4):
        assert guard.check_step(step=s).stage == BackoffStage.NORMAL, "Expected healthy NORMAL"
    assert guard.empty_cache_retries_used == 0, "Cooldown must reset empty_cache_retries_used"


def test_slot_guard_rejects_invalid_oracle_outputs_and_params() -> None:
    """Reject corrupt oracle outputs (free > total, bool, float, total=0) fail-closed."""
    for bad_oracle, exc_cls, pattern in (
        (lambda: (200, 100), ValueError, "INVALID_MEM_INFO"),
        (lambda: (0, 0), ValueError, "must be >= 1"),
        (lambda: (True, 100), TypeError, "must be strict signed int"),
        (lambda: (50.0, 100), TypeError, "must be strict signed int"),
        (lambda: (100,), TypeError, "2-tuple"),
    ):
        g = OOMProofSlotGuard(mem_info_oracle=bad_oracle)  # type: ignore[arg-type]
        with pytest.raises(exc_cls, match=pattern):
            g.check_step()

    with pytest.raises(ValueError, match="warn_watermark"):
        OOMProofSlotGuard(warn_watermark=0.90, high_watermark=0.80)
    with pytest.raises(ValueError, match="min_microbatch_size"):
        OOMProofSlotGuard(initial_microbatch_size=2, min_microbatch_size=4)


@settings(derandomize=True, database=None, max_examples=50, deadline=None)
@given(
    init_mb=st.integers(min_value=1, max_value=32),
    max_retries=st.integers(min_value=0, max_value=3),
    used_pcts=st.lists(st.integers(min_value=0, max_value=100), min_size=1, max_size=25),
)
def test_prop_slot_guard_monotone_backoff_and_precision_invariance(
    init_mb: int,
    max_retries: int,
    used_pcts: list[int],
) -> None:
    """Under any memory trace, backoff is monotone, pause is sticky, and FP32 never drops."""
    total_b = 100 * (1024**3)
    cur = {"pct": 0}
    guard = OOMProofSlotGuard(
        initial_microbatch_size=init_mb,
        min_microbatch_size=1,
        grad_ckpt_enabled=False,
        warn_watermark=0.80,
        high_watermark=0.85,
        max_empty_cache_retries=max_retries,
        mem_info_oracle=lambda: (total_b - cur["pct"] * (1024**3), total_b),
        empty_cache_fn=lambda: None,
    )
    prev_mb = init_mb
    prev_ckpt = False
    was_paused = False
    for step_idx, pct in enumerate(used_pcts):
        cur["pct"] = pct
        dec = guard.check_step(step=step_idx)
        assert dec.precision_policy == "strict_ieee_fp32", "Precision must stay strict_ieee_fp32"
        assert dec.dtype_str == "torch.float32", "dtype must stay torch.float32"
        assert dec.allow_tf32 is False and dec.autocast_enabled is False, "No TF32/autocast"
        assert 1 <= dec.microbatch_size <= prev_mb, "microbatch_size must never increase"
        assert dec.grad_ckpt_enabled >= prev_ckpt, "grad_ckpt must never silently disable"
        if was_paused:
            assert dec.paused is True and dec.stage == BackoffStage.PAUSE_SLOT_FAIL_CLOSED, (
                "paused latch must stay sticky"
            )
        prev_mb = dec.microbatch_size
        prev_ckpt = dec.grad_ckpt_enabled
        was_paused = dec.paused


def test_infeasible_sm120_remediation_and_fraction_boundary_precision() -> None:
    """Verify exact actionable recommendations on infeasible D=4096 job and Fraction inputs."""
    with pytest.raises(OOMBudgetInfeasibleError, match="enable_grad_ckpt") as exc_info:
        compute_oom_proof_concurrency_plan(
            78.0, "sm_120", policy="dynamic_mps_oom_proof", width=4096, grad_ckpt=False
        )
    recs = exc_info.value.recommendations
    assert any("enable_grad_ckpt" in r for r in recs), f"Missing grad_ckpt rec: {recs}"
    assert any("microbatch_split=2" in r for r in recs), f"Missing microbatch_split=2: {recs}"
    assert any("downgrade_width=3584" in r for r in recs), f"Expected downgrade to 3584: {recs}"

    # Exact rational non-dyadic inputs remain strictly OOM-proof
    pl = compute_oom_proof_concurrency_plan(
        Fraction(1, 3),
        "sm_121",
        worker_private_ram_gib=Fraction(2, 7),
        shared_slab_gib=Fraction(10, 3),
        safety_mult=Fraction(5, 4),
        policy="dynamic_mps_oom_proof",
    )
    assert pl.max_safe_workers == 2, "Tiny rational jobs fit W=2 on sm_121 dynamic"
    assert pl.certificate.total_unified_required_gib is not None, "Expected unified total"
    assert pl.certificate.total_unified_required_gib <= 54.0, "Exceeded 54.0 GiB unified cap"
    assert Fraction(pl.certificate.exact_proof_fractions["unified_required_gib"]) <= Fraction(
        54, 1
    ), "Exact rational unified proof failed"

    # Extreme 1.7e308 finite VRAM must still raise OOMBudgetInfeasibleError (never OverflowError)
    with pytest.raises(OOMBudgetInfeasibleError, match="OOM_BUDGET_INFEASIBLE") as huge_exc:
        compute_oom_proof_concurrency_plan(1.7e308, "sm_120", width=4096)
    assert math.isinf(huge_exc.value.required_gib), "Overflowed required_gib must be +inf"
    assert any("microbatch_split=>=2^30" in r for r in huge_exc.value.recommendations), (
        f"Expected bounded split recommendation, got {huge_exc.value.recommendations}"
    )

    # Extreme 1e308 durations across 2 concurrent jobs preserve finite exact speedup
    big_dur_jobs = [
        ConcurrencyJobSpec(job_id="d0", peak_vram_gib=4.0, estimated_duration_s=1.0e308),
        ConcurrencyJobSpec(job_id="d1", peak_vram_gib=4.0, estimated_duration_s=1.0e308),
    ]
    big_plan = pack_oom_proof_waves(big_dur_jobs, "sm_120", policy="dynamic_mps_oom_proof")
    assert big_plan.total_waves == 1, "Both 4 GiB jobs fit in 1 wave"
    assert math.isclose(big_plan.estimated_speedup, 2.0, rel_tol=1e-12), (
        f"Expected exact 2.0x speedup even at 1e308 duration, got {big_plan.estimated_speedup}"
    )


# ---------------------------------------------------------------------------
# 6. Triple-Stream Async Pipeline (CPU + Live GB10 CUDA)
# ---------------------------------------------------------------------------


def test_async_pipeline_cpu_bit_exact_parity_telemetry_and_rejections() -> None:
    """CPU zero-copy path preserves exact batch ordering, validates 9 knobs & strict FP32."""
    with strict_ieee_fp32_guard():
        gen = torch.Generator().manual_seed(1234)
        src_batches = [
            {
                "x": torch.randn(4, 8, generator=gen, dtype=torch.float32),
                "idx": torch.arange(i * 4, (i + 1) * 4, dtype=torch.int64),
                "mask": torch.tensor([True, False, True, True], dtype=torch.bool),
            }
            for i in range(6)
        ]
        with BlackwellAsyncPrefetchPipeline(target="cpu", device="cpu") as pipe:
            assert pipe.pin_memory is False, "CPU must not pin memory"
            assert pipe.is_triple_stream_active is False, "CPU must not spawn CUDA streams"
            assert list(pipe.iter_batches([])) == [], "Empty iterable must yield empty list"

            got = list(pipe.iter_batches(src_batches))
            assert len(got) == len(src_batches), "Batch count mismatch"
            for exp_b, got_b in zip(src_batches, got, strict=True):
                assert torch.equal(got_b["x"], exp_b["x"]), "FP32 tensor ordering/value drift"
                assert torch.equal(got_b["idx"], exp_b["idx"]), "int64 index drift"
                assert torch.equal(got_b["mask"], exp_b["mask"]), "bool mask drift"

            handle = pipe.submit_telemetry({"loss": got[-1]["x"].mean()})
            assert handle.is_ready is True, "CPU telemetry handle is immediately ready"
            mat = handle.materialize()
            assert torch.equal(mat["loss"], src_batches[-1]["x"].mean()), "Telemetry drift"

        # Idempotent close + closed-pipeline rejection
        pipe.close()
        assert pipe.is_closed is True, "Pipeline must report closed"
        with pytest.raises(RuntimeError, match="PIPELINE_CLOSED"):
            list(pipe.iter_batches(src_batches))

        # Unified sm_121 strictly forbids pin_memory=True!
        with pytest.raises(ValueError, match="UNIFIED_MEMORY_PIN_FORBIDDEN"):
            BlackwellAsyncPrefetchPipeline(target="sm_121", device="cpu", pin_memory=True)

        # Reject str/bytes iterable & forbidden dtypes (bf16, fp16, complex64, uint8)
        with BlackwellAsyncPrefetchPipeline(target="cpu", device="cpu") as pipe_bad:
            with pytest.raises(TypeError, match="iterable of tensor batches"):
                list(pipe_bad.iter_batches("not_batches"))
            for bad_dt in (torch.bfloat16, torch.float16, torch.complex64, torch.uint8):
                with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
                    list(pipe_bad.iter_batches([torch.zeros(2, 2, dtype=bad_dt)]))
            with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
                pipe_bad.submit_telemetry({"bad": torch.zeros(1, dtype=torch.bfloat16)})

            # Reject mid-iteration TF32 knob flip
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            with pytest.raises(StrictFP32ViolationError, match="STRICT_FP32_POLICY_VIOLATION"):
                list(pipe_bad.iter_batches(src_batches))


@pytest.mark.cuda
def test_async_pipeline_live_cuda_unified_and_triple_stream_parity() -> None:
    """Live CUDA test: unified sm_121 zero-copy + discrete sm_120 triple-stream race-free parity."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")

    with strict_ieee_fp32_guard():
        dev = torch.device("cuda:0")
        gen = torch.Generator().manual_seed(2026)
        w = torch.randn(32, 32, generator=gen, dtype=torch.float32).to(dev)
        src_batches = [
            (
                torch.randn(16, 32, generator=gen, dtype=torch.float32),
                torch.full((16,), i, dtype=torch.int64),
            )
            for i in range(24)
        ]
        # Sequential eager FP32 reference
        ref_outs = [(x.to(dev) @ w) for x, _ in src_batches]
        torch.cuda.synchronize(dev)

        # 1) Unified sm_121 path: strictly non-pinned, zero double-buffer staging
        with BlackwellAsyncPrefetchPipeline(target="sm_121", device=dev) as p_uni:
            assert p_uni.pin_memory is False, "sm_121 MUST keep pin_memory=False"
            assert p_uni.is_triple_stream_active is False, "sm_121 MUST use zero-copy path"
            assert p_uni.is_zero_copy_unified is True, "Expected unified flag True"
            uni_outs = []
            for idx_b, (x_g, tag_g) in enumerate(p_uni.iter_batches(src_batches)):
                assert int(tag_g[0].item()) == idx_b, "Ordering drift in sm_121 pipeline"
                uni_outs.append(x_g @ w)
            assert p_uni.pinned_staging_bytes_peak == 0, "sm_121 must allocate 0 pinned bytes"
            for r, u in zip(ref_outs, uni_outs, strict=True):
                assert float((r - u).abs().max().item()) == 0.0, "sm_121 parity mismatch"

        # 2) Discrete sm_120 triple-stream async path (double-buffered H2D + compute + D2H)
        with BlackwellAsyncPrefetchPipeline(target="sm_120", device=dev) as p_tri:
            assert p_tri.pin_memory is True, "sm_120 enables pin_memory"
            assert p_tri.is_triple_stream_active is True, "sm_120 enables triple-stream async"
            tri_outs: list[torch.Tensor] = []
            handles = []
            for x_g, tag_g in p_tri.iter_batches(src_batches):
                y_g = x_g @ w
                tri_outs.append(y_g)
                handles.append(p_tri.submit_telemetry({"tag0": tag_g[:1], "sum": y_g.sum()}))
            torch.cuda.synchronize(dev)
            assert p_tri.batches_yielded == len(src_batches), "Yielded batch count mismatch"
            assert p_tri.record_stream_calls >= len(src_batches) * 2, (
                "Must invoke record_stream() on compute & telemetry streams"
            )
            assert p_tri.active_pinned_tensor_count == 0, "Pinned slots must be released after loop"
            max_err = max(
                float((r - t).abs().max().item()) for r, t in zip(ref_outs, tri_outs, strict=True)
            )
            assert max_err == 0.0, f"Triple-stream max_abs_diff={max_err} != 0.0"
            for idx_b, (h, r) in enumerate(zip(handles, ref_outs, strict=True)):
                mat = h.materialize()
                assert int(mat["tag0"][0].item()) == idx_b, "Telemetry ordering drift"
                assert float((mat["sum"] - r.sum().cpu()).abs().item()) <= 1e-5, (
                    "Async telemetry D2H value drift"
                )

        # 3) Early break & exception safety: zero leaked pinned staging buffers
        with BlackwellAsyncPrefetchPipeline(target="sm_120", device=dev) as p_brk:
            for idx_b, _b in enumerate(p_brk.iter_batches(src_batches)):
                if idx_b == 2:
                    break
            assert p_brk.active_pinned_tensor_count == 0, "Early break leaked pinned tensors"

        with BlackwellAsyncPrefetchPipeline(target="sm_120", device=dev) as p_exc:
            with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
                bad_seq = [src_batches[0], (torch.zeros(16, 32, dtype=torch.bfloat16),)]
                list(p_exc.iter_batches(bad_seq))
            assert p_exc.active_pinned_tensor_count == 0, "Exception leaked pinned tensors"


# ---------------------------------------------------------------------------
# 7. Pure-IEEE-FP32 Static-Shape CUDA Graph Runner (CPU + Live GB10 CUDA)
# ---------------------------------------------------------------------------


def test_cuda_graph_runner_cpu_fallback_contracts_and_9_knob_guard() -> None:
    """Verify CPU fallback parity, warmup >= 3, shape/dtype drift, and 9-knob guards."""
    with pytest.raises(ValueError, match="warmup_steps must be >= 3"):
        PureFP32CUDAGraphRunner(lambda x: x, warmup_steps=2)

    with pytest.raises(TypeError, match="fn must be callable"):
        PureFP32CUDAGraphRunner("not_callable")  # type: ignore[arg-type]

    with strict_ieee_fp32_guard():
        torch.manual_seed(7)
        layer = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8)).to(torch.float32)
        layer.eval()

        def _fwd(x: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return layer(x)

        runner = PureFP32CUDAGraphRunner(_fwd, warmup_steps=3, auto_fallback_eager=False)
        with pytest.raises(RuntimeError, match="CUDA_GRAPH_NOT_CAPTURED"):
            runner.replay(torch.randn(4, 16, dtype=torch.float32))

        # Reject non-tensor Python scalar input (prevents stale baked constants)
        with pytest.raises(TypeError, match="UNSUPPORTED_GRAPH_INPUT"):
            runner.capture(3.14)

        # Reject capture if any of the 9 knobs drifts
        torch.backends.cudnn.rnn.fp32_precision = "tf32"
        with pytest.raises(StrictFP32ViolationError, match="cudnn.rnn"):
            runner.capture(torch.randn(4, 16, dtype=torch.float32))
        enforce_strict_ieee_fp32_knobs()

        x0 = torch.randn(4, 16, dtype=torch.float32)
        cap_out = runner.capture(x0)
        assert runner.is_captured is True and runner.mode == "cpu_eager_fallback", (
            f"Expected cpu_eager_fallback, got {runner.mode}"
        )
        assert torch.equal(cap_out, _fwd(x0)), "CPU capture output mismatch"

        x1 = torch.randn(4, 16, dtype=torch.float32)
        assert torch.equal(runner.replay(x1), _fwd(x1)), "CPU replay parity mismatch"
        assert runner.replay_count == 1, "replay_count should be 1"

        # Shape drift rejected when auto_fallback_eager=False
        with pytest.raises(CUDAGraphContractError, match="SHAPE_DRIFT_REJECTED"):
            runner.replay(torch.randn(6, 16, dtype=torch.float32))

        # Structure drift & requires_grad=True input rejected (P1-5)
        with pytest.raises(CUDAGraphContractError, match="INPUT_STRUCTURE_MISMATCH"):
            runner.replay(x1, x1)
        with pytest.raises(CUDAGraphContractError, match="AUTOGRAD_REQUIRES_GRAD_FORBIDDEN"):
            runner.replay(x1.clone().requires_grad_(True))
        with pytest.raises(CUDAGraphContractError, match="AUTOGRAD_REQUIRES_GRAD_FORBIDDEN"):
            runner.capture(x1.clone().requires_grad_(True))
        # Allowed-dtype mismatch (int64 where float32 was captured)
        with pytest.raises(TypeError, match="DTYPE_MISMATCH"):
            runner.replay(torch.zeros(4, 16, dtype=torch.int64))
        # Output requires_grad=True rejected fail-closed (P1-5)
        with PureFP32CUDAGraphRunner(lambda t: layer(t), warmup_steps=3) as grad_out_runner:
            with pytest.raises(CUDAGraphContractError, match="AUTOGRAD_REQUIRES_GRAD_FORBIDDEN"):
                grad_out_runner.capture(x0)

        # Forbidden dtype rejected
        for bad_dt in (torch.bfloat16, torch.float16, torch.float64):
            with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
                runner.replay(torch.randn(4, 16, dtype=bad_dt))

        # Knob flip rejected on replay()
        torch.backends.mkldnn.matmul.fp32_precision = "tf32"
        with pytest.raises(StrictFP32ViolationError, match="mkldnn.matmul"):
            runner.replay(x1)
        enforce_strict_ieee_fp32_knobs()

        runner.close()
        runner.close()  # idempotent
        with pytest.raises(RuntimeError, match="CUDA_GRAPH_RUNNER_CLOSED"):
            runner.replay(x1)

        # auto_fallback_eager=True allows shape drift, STILL rejects forbidden dtypes & TF32!
        with PureFP32CUDAGraphRunner(_fwd, warmup_steps=3, auto_fallback_eager=True) as fb:
            fb.capture(x0)
            x_big = torch.randn(9, 16, dtype=torch.float32)
            y_big = fb.replay(x_big)
            assert torch.equal(y_big, _fwd(x_big)), "Eager fallback parity mismatch"
            assert fb.eager_fallback_count == 1, "eager_fallback_count must increment"
            with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
                fb.replay(torch.randn(9, 16, dtype=torch.bfloat16))


@pytest.mark.cuda
def test_cuda_graph_runner_live_gb10_parity_and_guards() -> None:
    """Live CUDA Graph capture & replay: bit-exact/<=1e-6 parity vs eager FP32 & drift guards."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")

    with strict_ieee_fp32_guard():
        dev = torch.device("cuda:0")
        torch.manual_seed(42)
        net = nn.Sequential(
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 32),
        ).to(device=dev, dtype=torch.float32)
        net.eval()

        def _step(x: torch.Tensor, scale: torch.Tensor) -> dict[str, torch.Tensor]:
            with torch.no_grad():
                y = net(x) * scale
                return {"pred": y, "norm": (y * y).sum(dim=-1)}

        x0 = torch.randn(32, 64, device=dev, dtype=torch.float32)
        s0 = torch.ones(1, 32, device=dev, dtype=torch.float32)

        with PureFP32CUDAGraphRunner(_step, warmup_steps=3, auto_fallback_eager=False) as runner:
            out_cap = runner.capture(x0, scale=s0)
            torch.cuda.synchronize(dev)
            assert runner.is_cuda_graph_active is True, "Expected live CUDA graph active"
            ref0 = _step(x0, s0)
            assert float((out_cap["pred"] - ref0["pred"]).abs().max().item()) <= 1e-6, (
                "Capture warmup output diverged from eager FP32"
            )

            max_diff = 0.0
            saved_clones: list[torch.Tensor] = []
            for k in range(10):
                xk = torch.randn(32, 64, device=dev, dtype=torch.float32)
                sk = torch.full((1, 32), 0.5 + 0.1 * k, device=dev, dtype=torch.float32)
                yk = runner.replay(xk, clone_output=True, scale=sk)
                saved_clones.append(yk["pred"])
                rk = _step(xk, sk)
                torch.cuda.synchronize(dev)
                diff_p = float((yk["pred"] - rk["pred"]).abs().max().item())
                diff_n = float((yk["norm"] - rk["norm"]).abs().max().item())
                max_diff = max(max_diff, diff_p, diff_n)

            assert runner.replay_count == 10, "Expected 10 CUDA graph replays"
            assert max_diff <= 1e-6, f"CUDA Graph vs eager FP32 max_abs_diff={max_diff} > 1e-6"
            # Verify clone_output=True protected prior replays from static buffer overwrite
            assert not torch.equal(saved_clones[0], saved_clones[-1]), (
                "Cloned outputs must not alias the same static CUDA graph output tensor"
            )

            # Shape drift, non-contiguous drift, device drift, dtype drift, and TF32 flip
            with pytest.raises(CUDAGraphContractError, match="SHAPE_DRIFT_REJECTED"):
                runner.replay(torch.randn(16, 64, device=dev, dtype=torch.float32), scale=s0)

            x_nc = torch.randn(64, 32, device=dev, dtype=torch.float32).t()
            with pytest.raises(CUDAGraphContractError, match="NON_CONTIGUOUS_TENSOR"):
                runner.replay(x_nc, scale=s0)

            with pytest.raises(CUDAGraphContractError, match="DEVICE_MISMATCH"):
                runner.replay(torch.randn(32, 64, device="cpu", dtype=torch.float32), scale=s0)

            with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
                runner.replay(torch.randn(32, 64, device=dev, dtype=torch.bfloat16), scale=s0)

            with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
                runner.replay(torch.randn(32, 64, device=dev, dtype=torch.float16), scale=s0)

            torch.backends.cuda.matmul.fp32_precision = "tf32"
            with pytest.raises(StrictFP32ViolationError, match="cuda.matmul"):
                runner.replay(x0, scale=s0)
            enforce_strict_ieee_fp32_knobs()

            torch.backends.cudnn.conv.fp32_precision = "tf32"
            with pytest.raises(StrictFP32ViolationError, match="cudnn.conv"):
                runner.replay(x0, scale=s0)
            enforce_strict_ieee_fp32_knobs()

            # Re-capture with new shape works cleanly without leak
            x_new = torch.randn(16, 64, device=dev, dtype=torch.float32)
            runner.capture(x_new, scale=s0)
            y_new = runner.replay(x_new, scale=s0)
            torch.cuda.synchronize(dev)
            assert float((y_new["pred"] - _step(x_new, s0)["pred"]).abs().max().item()) <= 1e-6, (
                "Re-captured CUDA graph output diverged"
            )

        # auto_fallback_eager=True on live CUDA
        with PureFP32CUDAGraphRunner(_step, warmup_steps=3, auto_fallback_eager=True) as fb_gpu:
            fb_gpu.capture(x0, scale=s0)
            x_alt = torch.randn(20, 64, device=dev, dtype=torch.float32)
            y_alt = fb_gpu.replay(x_alt, scale=s0)
            torch.cuda.synchronize(dev)
            assert fb_gpu.eager_fallback_count == 1, "Expected 1 eager fallback"
            assert float((y_alt["pred"] - _step(x_alt, s0)["pred"]).abs().max().item()) <= 1e-6, (
                "Live CUDA eager fallback output diverged"
            )
            with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
                fb_gpu.replay(torch.randn(20, 64, device=dev, dtype=torch.bfloat16), scale=s0)

        # Live CUDA mem_get_info integration via OOMProofSlotGuard (zero mocks)
        live_guard = OOMProofSlotGuard(device_index=0)
        live_dec = live_guard.check_step(step=0)
        assert live_dec.total_gib > 0.0 and 0.0 <= live_dec.free_gib <= live_dec.total_gib, (
            f"Invalid live mem_get_info reading: {live_dec}"
        )
        assert live_dec.precision_policy == "strict_ieee_fp32", "Must stay strict_ieee_fp32"

        # P0-2: Mid-capture TF32 knob flip (step #4 after 3 clean warmups) MUST fail closed!
        step_counter = {"n": 0}
        w_sq = torch.randn(32, 32, device=dev, dtype=torch.float32)

        def _flip_tf32_on_capture(x: torch.Tensor) -> torch.Tensor:
            step_counter["n"] += 1
            if step_counter["n"] == 4:
                torch.backends.cuda.matmul.fp32_precision = "tf32"
            return x @ w_sq

        with PureFP32CUDAGraphRunner(_flip_tf32_on_capture, warmup_steps=3) as r_tf32:
            with pytest.raises(StrictFP32ViolationError, match="cuda.matmul"):
                r_tf32.capture(torch.randn(32, 32, device=dev, dtype=torch.float32))
            assert r_tf32.is_captured is False and r_tf32.mode == "uninitialized", (
                "Tainted TF32 graph must be discarded"
            )
        enforce_strict_ieee_fp32_knobs()

        # P0-2 defense-in-depth: covert self-cleaning TF32 AND scoped bf16 autocast caught!
        def _covert_self_cleaning_tf32(x: torch.Tensor) -> torch.Tensor:
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            try:
                return x @ w_sq
            finally:
                torch.backends.cuda.matmul.fp32_precision = "ieee"

        with PureFP32CUDAGraphRunner(_covert_self_cleaning_tf32, warmup_steps=3) as r_cov:
            with pytest.raises(StrictFP32ViolationError, match="cuda.matmul"):
                r_cov.capture(torch.randn(32, 32, device=dev, dtype=torch.float32))
            assert r_cov.is_captured is False, "Covert TF32 graph must not be captured"
        enforce_strict_ieee_fp32_knobs()

        def _covert_bf16_autocast(x: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return (x @ w_sq).float()

        with PureFP32CUDAGraphRunner(_covert_bf16_autocast, warmup_steps=3) as r_amp:
            with pytest.raises(StrictFP32ViolationError, match="STRICT_FP32_POLICY_VIOLATION"):
                r_amp.capture(torch.randn(32, 32, device=dev, dtype=torch.float32))
            assert r_amp.is_captured is False, "Covert bf16 autocast graph must not be captured"

        # P2-2: Empty zero-element CUDA graph emits ZERO UserWarning under -W error
        x_empty = torch.empty(0, 16, device=dev, dtype=torch.float32)
        with PureFP32CUDAGraphRunner(lambda t: t * 2.0, warmup_steps=3) as r_emp:
            with pytest.raises(CUDAGraphContractError, match="EMPTY_CUDA_GRAPH_REJECTED"):
                r_emp.capture(x_empty)
        with PureFP32CUDAGraphRunner(
            lambda t: t * 2.0, warmup_steps=3, auto_fallback_eager=True
        ) as r_emp_fb:
            out_e = r_emp_fb.capture(x_empty)
            assert r_emp_fb.mode == "cuda_eager_fallback", (
                f"Expected cuda_eager_fallback on CUDA empty graph, got {r_emp_fb.mode}"
            )
            assert tuple(out_e.shape) == (0, 16), "Empty eager fallback capture shape mismatch"
            rep_e = r_emp_fb.replay(x_empty)
            assert tuple(rep_e.shape) == (0, 16), "Empty eager fallback replay shape mismatch"

        # C4E-P2-P1-1: replay() blocks covert tf32 & bf16 autocast on CUDA eager/empty fallbacks!
        gate = {"poison": False}

        def _gated_tf32(t: torch.Tensor) -> torch.Tensor:
            if gate["poison"]:
                torch.backends.cuda.matmul.fp32_precision = "tf32"
                try:
                    return t @ w_sq
                finally:
                    torch.backends.cuda.matmul.fp32_precision = "ieee"
            return t @ w_sq

        with PureFP32CUDAGraphRunner(
            _gated_tf32, warmup_steps=3, auto_fallback_eager=True
        ) as r_gtf:
            r_gtf.capture(torch.randn(32, 32, device=dev, dtype=torch.float32))
            gate["poison"] = True
            with pytest.raises(StrictFP32ViolationError, match="cuda.matmul"):
                r_gtf.replay(torch.randn(16, 32, device=dev, dtype=torch.float32))
        enforce_strict_ieee_fp32_knobs()

        gate_amp = {"poison": False}

        def _gated_amp(t: torch.Tensor) -> torch.Tensor:
            if gate_amp["poison"]:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    return (t @ w_sq).float()
            return t @ w_sq

        with PureFP32CUDAGraphRunner(
            _gated_amp, warmup_steps=3, auto_fallback_eager=True
        ) as r_gamp:
            r_gamp.capture(torch.randn(32, 32, device=dev, dtype=torch.float32))
            gate_amp["poison"] = True
            with pytest.raises(StrictFP32ViolationError, match="STRICT_FP32_POLICY_VIOLATION"):
                r_gamp.replay(torch.randn(16, 32, device=dev, dtype=torch.float32))

        gate_emp = {"poison": False}

        def _gated_empty_tf32(t: torch.Tensor) -> torch.Tensor:
            if gate_emp["poison"]:
                torch.backends.cuda.matmul.fp32_precision = "tf32"
                try:
                    return t * 2.0
                finally:
                    torch.backends.cuda.matmul.fp32_precision = "ieee"
            return t * 2.0

        with PureFP32CUDAGraphRunner(
            _gated_empty_tf32, warmup_steps=3, auto_fallback_eager=True
        ) as r_getf:
            r_getf.capture(x_empty)
            assert r_getf.mode == "cuda_eager_fallback", "Expected cuda_eager_fallback"
            gate_emp["poison"] = True
            with pytest.raises(StrictFP32ViolationError, match="cuda.matmul"):
                r_getf.replay(x_empty)
        enforce_strict_ieee_fp32_knobs()

        # C4E-P2-P1-3: failed re-capture resets mode="uninitialized" & is_cuda_graph_active=False
        with PureFP32CUDAGraphRunner(
            lambda t: t + 1.0, warmup_steps=3, require_contiguous=False
        ) as r_recap:
            r_recap.capture(torch.ones(4, 4, device=dev, dtype=torch.float32))
            assert r_recap.is_cuda_graph_active is True, "Initial capture must be cuda_graph"
            with pytest.raises(CUDAGraphContractError, match="OVERLAPPING_STRIDE_UNSUPPORTED"):
                r_recap.capture(torch.ones(1, 4, device=dev, dtype=torch.float32).expand(4, 4))
            assert r_recap.is_captured is False, "Failed recapture must set is_captured=False"
            assert r_recap.is_cuda_graph_active is False, "is_cuda_graph_active must be False"
            assert r_recap.mode == "uninitialized", f"Expected uninitialized, got {r_recap.mode}"

        # C4E-P2-P2-2: default require_contiguous=True + auto_fallback_eager=True falls back!
        with PureFP32CUDAGraphRunner(
            lambda t: t * 3.0, warmup_steps=3, auto_fallback_eager=True
        ) as r_nc_fb:
            r_nc_fb.capture(torch.ones(4, 4, device=dev, dtype=torch.float32))
            t_trans = torch.arange(16, device=dev, dtype=torch.float32).reshape(4, 4).t()
            y_trans = r_nc_fb.replay(t_trans)
            assert r_nc_fb.eager_fallback_count == 1, "Expected non-contig eager fallback"
            assert torch.equal(y_trans, t_trans * 3.0), "Non-contig CUDA eager fallback mismatch"

        # C4E-P2-P2-3: legit FP32 nn.GRU (internal cuDNN uint8 reserve buffer) captures cleanly!
        torch.manual_seed(11)
        gru = nn.GRU(8, 8, batch_first=True).to(device=dev, dtype=torch.float32).eval()
        xg = torch.randn(4, 6, 8, device=dev, dtype=torch.float32)

        def _gru_fwd(inp: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return gru(inp)[0]

        with PureFP32CUDAGraphRunner(_gru_fwd, warmup_steps=3) as r_gru:
            r_gru.capture(xg)
            assert r_gru.is_cuda_graph_active is True, "FP32 GRU must capture cleanly"
            xg2 = torch.randn(4, 6, 8, device=dev, dtype=torch.float32)
            yg = r_gru.replay(xg2, clone_output=True)
            assert float((yg - _gru_fwd(xg2)).abs().max().item()) <= 1e-6, "GRU parity drift"

        # Zero host-sync proof on live CUDA graph replay() via set_sync_debug_mode('error')
        prev_sync_mode = torch.cuda.get_sync_debug_mode()
        with PureFP32CUDAGraphRunner(lambda t: t + 2.0, warmup_steps=3) as r_nosync:
            xs = torch.ones(16, 16, device=dev, dtype=torch.float32)
            r_nosync.capture(xs)
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=".*Synchronization debug mode.*",
                        category=UserWarning,
                    )
                    torch.cuda.set_sync_debug_mode("error")
                for _ in range(5):
                    _ = r_nosync.replay(xs)
                _ = r_nosync.replay(xs, clone_output=True)
            finally:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=".*Synchronization debug mode.*",
                        category=UserWarning,
                    )
                    torch.cuda.set_sync_debug_mode(prev_sync_mode)

        # C4E-P3-P2-1: _copy_into_static_tree device mismatch, huge keys & dynamic device flips
        huge_k = 10**5000
        cpu_probe = torch.full((4,), 9.0, device="cpu", dtype=torch.float32)
        gpu_probe = torch.full((4,), 7.0, device=dev, dtype=torch.float32)
        assert mod._copy_into_static_tree(cpu_probe.clone(), gpu_probe) is False, (
            "cpu<-cuda _copy_into_static_tree must return False"
        )
        assert mod._copy_into_static_tree(gpu_probe.clone(), cpu_probe) is False, (
            "cuda<-cpu _copy_into_static_tree must return False"
        )

        x_hk = torch.arange(4, device=dev, dtype=torch.float32)
        for key_obj in (huge_k, (huge_k,)):
            with PureFP32CUDAGraphRunner(
                lambda z, _k=key_obj: {_k: z},
                warmup_steps=3,
                auto_fallback_eager=True,
            ) as r_hk:
                r_hk.capture(x_hk)
                assert r_hk.mode == "cuda_eager_fallback", (
                    f"Expected cuda_eager_fallback, got {r_hk.mode}"
                )
                y_hk = r_hk.replay(x_hk + 3.0, clone_output=True)
                assert torch.equal(y_hk[key_obj], x_hk + 3.0), "Huge-key CUDA eager replay mismatch"

        flip_cuda = {"to_cpu": False}
        with PureFP32CUDAGraphRunner(
            lambda _z: cpu_probe if flip_cuda["to_cpu"] else gpu_probe,
            warmup_steps=3,
            auto_fallback_eager=True,
        ) as r_flip_g:
            r_flip_g.capture(x_hk)
            assert r_flip_g.mode == "cuda_eager_fallback", "Expected cuda_eager_fallback"
            flip_cuda["to_cpu"] = True
            y_to_cpu = r_flip_g.replay(x_hk)
            assert y_to_cpu.device.type == "cpu" and torch.equal(y_to_cpu, cpu_probe), (
                f"Expected rebound cpu output, got {y_to_cpu.device}"
            )
            flip_cuda["to_cpu"] = False
            y_back_gpu = r_flip_g.replay(x_hk)
            assert y_back_gpu.device == dev and torch.equal(y_back_gpu, gpu_probe), (
                f"Expected rebound cuda output, got {y_back_gpu.device}"
            )

        flip_cpu = {"to_gpu": False}
        with PureFP32CUDAGraphRunner(
            lambda _z: gpu_probe if flip_cpu["to_gpu"] else cpu_probe,
            warmup_steps=3,
            device="cpu",
        ) as r_flip_c:
            r_flip_c.capture(cpu_probe)
            assert r_flip_c.mode == "cpu_eager_fallback", "Expected cpu_eager_fallback"
            flip_cpu["to_gpu"] = True
            yc_gpu = r_flip_c.replay(cpu_probe)
            assert yc_gpu.device == dev and torch.equal(yc_gpu, gpu_probe), (
                f"Expected cpu->cuda rebound output, got {yc_gpu.device}"
            )
            flip_cpu["to_gpu"] = False
            yc_cpu = r_flip_c.replay(cpu_probe)
            assert yc_cpu.device.type == "cpu" and torch.equal(yc_cpu, cpu_probe), (
                f"Expected cuda->cpu rebound output, got {yc_cpu.device}"
            )

        # C4E-P3-P2-2: failed/rejected drifted CUDA replay must NOT increment eager_fallback_count
        drift_mode = {"kind": "ok"}

        def _cuda_drift_guard(z: torch.Tensor) -> torch.Tensor:
            if drift_mode["kind"] == "tf32":
                torch.backends.cuda.matmul.fp32_precision = "tf32"
                try:
                    return z @ z
                finally:
                    torch.backends.cuda.matmul.fp32_precision = "ieee"
            if drift_mode["kind"] == "boom":
                raise RuntimeError("DRIFT_CUDA_BOOM")
            return z @ z

        with PureFP32CUDAGraphRunner(
            _cuda_drift_guard, warmup_steps=3, auto_fallback_eager=True
        ) as r_dc:
            r_dc.capture(torch.ones(4, 4, device=dev, dtype=torch.float32))
            xd = torch.ones(6, 6, device=dev, dtype=torch.float32)
            drift_mode["kind"] = "tf32"
            with pytest.raises(StrictFP32ViolationError, match="cuda.matmul"):
                r_dc.replay(xd)
            enforce_strict_ieee_fp32_knobs()
            drift_mode["kind"] = "boom"
            with pytest.raises(RuntimeError, match="DRIFT_CUDA_BOOM"):
                r_dc.replay(xd)
            assert r_dc.replay_count == 0 and r_dc.eager_fallback_count == 0, (
                f"Rejected CUDA drifts mutated counts: replay={r_dc.replay_count} "
                f"fallback={r_dc.eager_fallback_count}"
            )
            drift_mode["kind"] = "ok"
            yd = r_dc.replay(xd)
            assert torch.equal(yd, xd @ xd), "Clean CUDA drift output mismatch"
            assert r_dc.replay_count == 0 and r_dc.eager_fallback_count == 1, (
                f"Expected fallback=1 after valid CUDA drift, got {r_dc.eager_fallback_count}"
            )

        # P2-2: Inplace op on CUDA leaves caller x0 intact & returns single-step result (not 3x!)
        x_ip = torch.zeros(4, device=dev, dtype=torch.float32)

        def _inplace_fn(t: torch.Tensor) -> torch.Tensor:
            t.add_(1.0)
            return t * 2.0

        with PureFP32CUDAGraphRunner(_inplace_fn, warmup_steps=3) as r_ip:
            cap_ip = r_ip.capture(x_ip)
            rep_ip1 = r_ip.replay(x_ip)
            rep_ip2 = r_ip.replay(x_ip)
            torch.cuda.synchronize(dev)
            assert torch.equal(x_ip, torch.zeros(4, device=dev)), "Caller x_ip mutated on CUDA"
            assert torch.equal(cap_ip, torch.full((4,), 2.0, device=dev)), (
                f"Expected single-step [2], got {cap_ip}"
            )
            assert torch.equal(rep_ip1, torch.full((4,), 2.0, device=dev)), "Replay #1 != [2]"
            assert rep_ip1 is rep_ip2, "clone_output=False must alias static output buffer"

        # P1-5: Full in-callable training step (.backward + opt.step, detached loss) is bit-exact!
        torch.manual_seed(99)
        m_ref = nn.Linear(16, 8, device=dev, dtype=torch.float32)
        m_cg = nn.Linear(16, 8, device=dev, dtype=torch.float32)
        m_cg.load_state_dict(m_ref.state_dict())
        x_tr = torch.randn(8, 16, device=dev, dtype=torch.float32)

        def _train_step_cg(xb: torch.Tensor) -> torch.Tensor:
            m_cg.zero_grad(set_to_none=False)
            loss = (m_cg(xb) ** 2).mean()
            loss.backward()
            return loss.detach()

        with PureFP32CUDAGraphRunner(_train_step_cg, warmup_steps=3) as r_tr:
            r_tr.capture(x_tr)
            xb2 = torch.randn(8, 16, device=dev, dtype=torch.float32)
            l_cg = r_tr.replay(xb2, clone_output=True)
            m_ref.zero_grad(set_to_none=False)
            l_ref = (m_ref(xb2) ** 2).mean()
            l_ref.backward()
            torch.cuda.synchronize(dev)
            assert float((l_cg - l_ref.detach()).abs().item()) <= 1e-6, "Train loss diverged"
            assert m_cg.weight.grad is not None and m_ref.weight.grad is not None, "Missing grads"
            assert float((m_cg.weight.grad - m_ref.weight.grad).abs().max().item()) <= 1e-6, (
                "Train weight grad diverged"
            )

        # P1-5: requires_grad=True input & output rejected on CUDA too
        with PureFP32CUDAGraphRunner(lambda t: (t * 3.0).sum(), warmup_steps=3) as r_rg:
            with pytest.raises(CUDAGraphContractError, match="AUTOGRAD_REQUIRES_GRAD_FORBIDDEN"):
                r_rg.capture(torch.ones(4, device=dev, dtype=torch.float32, requires_grad=True))

        # Capture exception cleanup test
        def _boom(t: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("INTENTIONAL_CAPTURE_FAULT")

        with PureFP32CUDAGraphRunner(_boom, warmup_steps=3) as r_boom:
            with pytest.raises(RuntimeError, match="INTENTIONAL_CAPTURE_FAULT"):
                r_boom.capture(torch.ones(4, device=dev, dtype=torch.float32))
            assert r_boom.is_captured is False and r_boom.mode == "uninitialized", (
                "Failed capture must reset runner state cleanly"
            )


@pytest.mark.cuda
def test_async_pipeline_p0_1_non_default_producer_stream_stress_and_p1_2_post_close() -> None:
    """P0-1: 0/12 corrupted (512,512) GPU batches from non-default stream + P1-2 post-close."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")

    with strict_ieee_fp32_guard():
        dev = torch.device("cuda:0")
        w_big = torch.eye(512, device=dev, dtype=torch.float32) * 0.99
        s_prod = torch.cuda.Stream(device=dev)

        def _gpu_gen_active_stream() -> Any:
            for i in range(12):
                a = torch.randn(512, 512, device=dev, dtype=torch.float32)
                for _ in range(8):
                    a = a @ w_big
                a.fill_(float(i + 1))
                yield a

        # Pattern A: caller runs inside `with torch.cuda.stream(s_prod):`
        corrupted_a = 0
        with BlackwellAsyncPrefetchPipeline(target="sm_120", device=dev) as pipe_a:
            with torch.cuda.stream(s_prod):
                for i, batch in enumerate(pipe_a.iter_batches(_gpu_gen_active_stream())):
                    snap = batch.clone()
                    torch.cuda.current_stream(dev).synchronize()
                    exp = float(i + 1)
                    if float(snap.min().item()) != exp or float(snap.max().item()) != exp:
                        corrupted_a += 1
        assert corrupted_a == 0, f"P0-1 stream race (pattern A): {corrupted_a}/12 corrupted"

        # Pattern B: generator yields on explicit `producer_stream=s_prod` after exiting context
        def _gpu_gen_private_stream() -> Any:
            for i in range(12):
                with torch.cuda.stream(s_prod):
                    a = torch.randn(512, 512, device=dev, dtype=torch.float32)
                    for _ in range(8):
                        a = a @ w_big
                    a.fill_(float(i + 1))
                yield a

        corrupted_b = 0
        with BlackwellAsyncPrefetchPipeline(target="sm_120", device=dev) as pipe_b:
            for i, batch in enumerate(
                pipe_b.iter_batches(_gpu_gen_private_stream(), producer_stream=s_prod)
            ):
                snap = batch.clone()
                torch.cuda.current_stream(dev).synchronize()
                exp = float(i + 1)
                if float(snap.min().item()) != exp or float(snap.max().item()) != exp:
                    corrupted_b += 1
        assert corrupted_b == 0, f"P0-1 stream race (pattern B): {corrupted_b}/12 corrupted"

        # C4E-P2-P0-1: Pattern C unified sm_121 ASYNC consumer stress (NO per-batch .item() sync!)
        def _fast_prod_30() -> Any:
            for i in range(30):
                with torch.cuda.stream(s_prod):
                    buf = torch.empty(512, 512, device=dev, dtype=torch.float32)
                    buf.fill_(float(i + 1))
                yield buf

        total_corrupted_u = 0
        for _trial in range(4):
            deferred_minmax: list[tuple[int, torch.Tensor, torch.Tensor]] = []
            with BlackwellAsyncPrefetchPipeline(target="sm_121", device=dev) as pipe_u:
                for i, b in enumerate(pipe_u.iter_batches(_fast_prod_30(), producer_stream=s_prod)):
                    # Queue slow GPU work asynchronously on consumer stream BEFORE reading b
                    tmp = w_big @ w_big
                    tmp = tmp @ w_big
                    _ = tmp
                    deferred_minmax.append((i + 1, b.amin(), b.amax()))
                assert pipe_u.record_stream_calls >= 30, (
                    f"sm_121 producer_stream must invoke record_stream (>=30), "
                    f"got {pipe_u.record_stream_calls}"
                )
            torch.cuda.synchronize(dev)
            for exp_i, mn_t, mx_t in deferred_minmax:
                if float(mn_t.item()) != float(exp_i) or float(mx_t.item()) != float(exp_i):
                    total_corrupted_u += 1
        assert total_corrupted_u == 0, (
            f"C4E-P2-P0-1 sm_121 async race: {total_corrupted_u}/120 batches corrupted!"
        )

        # C4E-P2-P2-3: dropped unmaterialized telemetry handles are GC-able via weakref!
        with BlackwellAsyncPrefetchPipeline(target="sm_120", device=dev) as pipe_wk:
            for _ in range(50):
                _ = pipe_wk.submit_telemetry({"v": torch.ones(4, device=dev, dtype=torch.float32)})
            gc.collect()
            _ = pipe_wk.submit_telemetry({"v": torch.ones(4, device=dev, dtype=torch.float32)})
            gc.collect()
            assert len(pipe_wk._telemetry_handles) <= 2, (
                f"Dropped telemetry handles leaked: {len(pipe_wk._telemetry_handles)}"
            )

        # P1-2: 6 telemetry handles materialized AFTER exiting `with pipe:` -> 6/6 intact, 0 `{}`!
        handles = []
        with BlackwellAsyncPrefetchPipeline(target="sm_120", device=dev) as pipe_t:
            for i in range(6):
                t_val = torch.full((4,), float(i + 10), device=dev, dtype=torch.float32)
                handles.append(pipe_t.submit_telemetry({"val": t_val}))
        for i, h in enumerate(handles):
            mat = h.materialize()
            assert list(mat.keys()) == ["val"], f"Handle {i} lost payload post-close: {mat}"
            assert not mat["val"].is_pinned(), "Post-close materialized tensor must be unpinned"
            assert torch.equal(mat["val"], torch.full((4,), float(i + 10))), (
                f"Handle {i} value mismatch"
            )
            # Re-materializing works idempotently until explicit release()
            assert torch.equal(h.materialize()["val"], mat["val"]), "Re-materialize mismatch"
            h.release()
            h.release()  # idempotent
            assert h.is_released is True, "Handle must report is_released=True"
            with pytest.raises(RuntimeError, match="TELEMETRY_HANDLE_RELEASED"):
                h.materialize()

        # CPU tensor leaf, None leaf, dict batch, empty iterable, explicit pin_memory=False,
        # duplicate same-device CUDA leaves + real torch.cuda.empty_cache() in OOMProofSlotGuard
        with BlackwellAsyncPrefetchPipeline(target="sm_120") as pipe_auto:
            assert pipe_auto.target == "sm_120" and pipe_auto.device.type == "cuda", (
                "Auto device resolution on CUDA must pick cuda:0"
            )
            assert list(pipe_auto.iter_batches([])) == [], "Empty CUDA triple-stream iterable"
            g_pair = (
                torch.ones(4, 4, device=dev, dtype=torch.float32),
                {"b": torch.ones(4, 4, device=dev, dtype=torch.float32), "opt": None},
            )
            got_pair = list(pipe_auto.iter_batches([g_pair]))
            assert len(got_pair) == 1 and got_pair[0][1]["opt"] is None, "None leaf lost"
            pinned_in = torch.ones(4, 4, dtype=torch.float32).pin_memory()
            got_pin = list(pipe_auto.iter_batches([pinned_in]))
            assert torch.equal(got_pin[0].cpu(), pinned_in), "Pre-pinned H2D mismatch"
            h_mix = pipe_auto.submit_telemetry({"cpu_t": torch.tensor([3.5], dtype=torch.float32)})
            assert pipe_auto.telemetry_submitted == 1, "telemetry_submitted mismatch"
            _ = h_mix.is_ready
            assert torch.equal(h_mix.materialize()["cpu_t"], torch.tensor([3.5])), (
                "Mixed CPU telemetry leaf mismatch"
            )
            # Release a pending handle directly (covers pending done_event sync in release())
            h_pend = pipe_auto.submit_telemetry({"g": torch.ones(64, 64, device=dev)})
            _ = h_pend.is_ready
            h_pend.release()
            h_pend.finalize_to_unpinned()  # no-op once released
            assert h_pend.is_released is True, "Pending handle must be released"

        with BlackwellAsyncPrefetchPipeline(
            target="sm_120", device="cuda", pin_memory=False
        ) as pipe_nopin:
            assert pipe_nopin.pin_memory is False and pipe_nopin.device.index is not None, (
                "Explicit pin_memory=False and implicit 'cuda' index failed"
            )

        with pytest.raises(ValueError, match="DEVICE_TARGET_MISMATCH"):
            BlackwellAsyncPrefetchPipeline(target="cpu", device="cuda:0")

        # 0-input live CUDA graph + mixed-device rejection + list input + real empty_cache()
        p_const = torch.full((8,), 3.0, device=dev, dtype=torch.float32)
        with PureFP32CUDAGraphRunner(
            lambda: p_const * 2.0, warmup_steps=3, device="cuda"
        ) as cg_zero:
            z_out = cg_zero.capture()
            assert cg_zero.is_cuda_graph_active is True, "0-input CUDA graph must capture"
            assert torch.equal(cg_zero.replay(clone_output=True), z_out), "0-input replay drift"

        with PureFP32CUDAGraphRunner(lambda a, b: a, warmup_steps=3) as cg_mix:
            with pytest.raises(CUDAGraphContractError, match="DEVICE_MISMATCH"):
                cg_mix.capture(
                    torch.ones(2, device=dev, dtype=torch.float32),
                    torch.ones(2, device="cpu", dtype=torch.float32),
                )

        # Cover real torch.cuda.empty_cache() branch inside OOMProofSlotGuard
        g_real_ec = OOMProofSlotGuard(
            initial_microbatch_size=1,
            grad_ckpt_enabled=True,
            max_empty_cache_retries=1,
            mem_info_oracle=lambda: (1, 100),
        )
        assert g_real_ec.check_step(step=0).stage == BackoffStage.EMPTY_CACHE_RETRY, (
            "Expected live empty_cache retry"
        )


# ---------------------------------------------------------------------------
# 8. Pass-2 Audit Regressions (P1-1..P1-6, CARBON-C4E-P1-1..3, P2-1..P2-6)
# ---------------------------------------------------------------------------


class _IntSub(int):
    pass


class _FloatSub(float):
    pass


class _FractionSub(Fraction):
    pass


def test_p1_1_memory_fraction_env_exact_roundtrip_199_sweep() -> None:
    """P1-1 / CARBON-C4E-P1-3: 0/199 violations of env MARS_TITAN_MEMORY_FRACTION < slot/total."""
    spec_120 = MEMORY_POOL_SPECS["sm_120"]
    for k in range(1, 200):
        v = Fraction(k, 3)
        if v + 2 > 84:
            continue
        pl = compute_oom_proof_concurrency_plan(
            v,
            "sm_120",
            safety_mult=Fraction(1, 1),
            cuda_ctx_overhead_gib=1,
            allocator_reserve_gib=1,
            policy="dynamic_mps_oom_proof",
        )
        raw_env = pl.env_vars["MARS_TITAN_MEMORY_FRACTION"]
        parsed = float(raw_env)
        assert parsed == pl.memory_fraction, f"k={k}: {raw_env!r} != {pl.memory_fraction!r}"
        assert Fraction(parsed) < v / spec_120.total_vram_gib and parsed < 1.0, (
            f"k={k}: env {raw_env!r} violated strict < {v}/96"
        )
    # Exact boundary W=3 x 28 GiB = 84 GiB -> 3 * float(env) * 96 < 84.0 strictly!
    pl_28 = compute_oom_proof_concurrency_plan(
        28,
        "sm_120",
        safety_mult=1,
        cuda_ctx_overhead_gib=0,
        allocator_reserve_gib=0,
        policy="dynamic_mps_oom_proof",
    )
    assert pl_28.max_safe_workers == 3, "Expected W=3 for 28 GiB * 3 == 84 GiB"
    env_28 = float(pl_28.env_vars["MARS_TITAN_MEMORY_FRACTION"])
    assert 3 * Fraction(env_28) * 96 < Fraction(84, 1), "3 * env * 96 exceeded 84 GiB!"


def test_carbon_p1_1_exact_fraction_preserved_and_p1_2_headroom_caps() -> None:
    """CARBON-C4E-P1-1 exact (82/3)*3+1+1==84 + CARBON-C4E-P1-2/P2-1 physical headroom caps."""
    pl_exact = compute_oom_proof_concurrency_plan(
        Fraction(82, 3),
        "sm_120",
        safety_mult=Fraction(3, 1),
        cuda_ctx_overhead_gib=1,
        allocator_reserve_gib=1,
        usable_vram_gib=84,
    )
    assert pl_exact.max_safe_workers == 1, "Exact (82/3)*3+1+1==84 MUST succeed with W=1"
    assert pl_exact.certificate.proven_oom_free is True, "Must prove OOM free"
    assert pl_exact.certificate.vram_headroom_gib == 0.0, "Exact tie headroom must be 0.0"
    assert pl_exact.certificate.exact_proof_fractions["vram_required_gib"] == "84/1", (
        "Exact rational sum must equal 84/1"
    )

    # Physical RAM & OS-headroom upper bounds on all targets (P1-2 / P2-1)
    with pytest.raises(ValueError, match="UNIFIED_OS_HEADROOM_VIOLATION"):
        compute_oom_proof_concurrency_plan(2.0, "sm_121", usable_vram_gib=Fraction(547, 10))
    with pytest.raises(ValueError, match="UNIFIED_OS_HEADROOM_VIOLATION"):
        compute_oom_proof_concurrency_plan(2.0, "sm_121", usable_host_ram_gib=54.1)
    # Tightening sm_121 usable_host_ram_gib downward IS permitted and shrinks unified cap
    pl_tight = compute_oom_proof_concurrency_plan(2.0, "sm_121", usable_host_ram_gib=40.0)
    assert pl_tight.certificate.usable_unified_gib == 40.0, "Expected tightened 40 GiB cap"

    with pytest.raises(ValueError, match="VRAM_HEADROOM_VIOLATION"):
        compute_oom_proof_concurrency_plan(2.0, "sm_120", usable_vram_gib=96.0)
    with pytest.raises(ValueError, match="HOST_RAM_HEADROOM_VIOLATION"):
        compute_oom_proof_concurrency_plan(2.0, "sm_120", usable_host_ram_gib=10_000.0)
    with pytest.raises(ValueError, match="VRAM_HEADROOM_VIOLATION"):
        compute_oom_proof_concurrency_plan(2.0, "sm_90", usable_vram_gib=80.0)
    with pytest.raises(ValueError, match="HOST_RAM_HEADROOM_VIOLATION"):
        compute_oom_proof_concurrency_plan(2.0, "cpu", usable_host_ram_gib=64.0)
    with pytest.raises(ValueError, match="non-zero usable_vram_gib"):
        compute_oom_proof_concurrency_plan(2.0, "cpu", usable_vram_gib=1.0)


@settings(derandomize=True, database=None, max_examples=40, deadline=None)
@given(
    denom=st.integers(min_value=2, max_value=97),
    mult_num=st.integers(min_value=1, max_value=5),
)
def test_prop_exact_fraction_tight_pack_never_falsely_rejected(denom: int, mult_num: int) -> None:
    """Any exact Fraction job with v * sm + 2 == 84 on sm_120 MUST be accepted with headroom 0."""
    sm = Fraction(denom + mult_num, denom)
    v = Fraction(82, 1) / sm
    pl = compute_oom_proof_concurrency_plan(
        v,
        "sm_120",
        safety_mult=sm,
        cuda_ctx_overhead_gib=1,
        allocator_reserve_gib=1,
        usable_vram_gib=84,
    )
    assert pl.max_safe_workers == 1 and pl.certificate.vram_headroom_gib == 0.0, (
        f"Exact tight tie failed for sm={sm}, v={v}"
    )
    assert pl.certificate.exact_proof_fractions["vram_required_gib"] == "84/1", (
        "Exact proof fraction mismatch"
    )


def test_p1_3_huge_int_dos_and_p1_6_longdouble_subclasses_rejected() -> None:
    """P1-3 (10**5000 / Fraction(1, 10**5000)) & P1-6 (np.longdouble / scalar subclasses)."""
    huge = 10**5000
    for kwargs in (
        {"peak_vram_gib": huge},
        {"peak_vram_gib": -huge},
        {"peak_vram_gib": 2.0, "shared_slab_gib": huge},
        {"peak_vram_gib": 2.0, "usable_vram_gib": huge},
        {"peak_vram_gib": 2.0, "usable_host_ram_gib": huge},
        {"peak_vram_gib": 2.0, "max_workers": huge},
        {"peak_vram_gib": 2.0, "width": -huge},
        {"peak_vram_gib": 2.0, "shared_slab_gib": Fraction(1, huge)},
    ):
        for tgt in ("sm_120", "sm_121", "cpu"):
            with pytest.raises(ValueError, match="MAGNITUDE_EXCEEDED|PRECISION_EXCEEDED"):
                compute_oom_proof_concurrency_plan(target=tgt, **kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="MAGNITUDE_EXCEEDED"):
        OOMProofSlotGuard(min_free_gib=huge)
    g_huge = OOMProofSlotGuard(mem_info_oracle=lambda: (0, huge))
    with pytest.raises(ValueError, match="MAGNITUDE_EXCEEDED"):
        g_huge.check_step()

    # 10**400 (1329 bits <= 2048, > DBL_MAX) maps cleanly to OOMBudgetInfeasibleError(inf)
    with pytest.raises(OOMBudgetInfeasibleError, match="OOM_BUDGET_INFEASIBLE") as e400:
        compute_oom_proof_concurrency_plan(10**400, "sm_120")
    assert math.isinf(e400.value.required_gib), "10**400 required_gib must be +inf"

    # P1-6: np.longdouble strictly rejected (prevents binary128 -> float64 truncation bypass!)
    with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
        compute_oom_proof_concurrency_plan(
            4.0, "sm_121", safety_mult=np.longdouble("1.25") - np.longdouble("1e-30")
        )
    with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
        ConcurrencyJobSpec(
            "j_ld", peak_vram_gib=4.0, worker_private_ram_gib=np.longdouble("1e-400")
        )

    # Scalar subclasses & C1 control characters rejected
    for sub in (_IntSub(4), _FloatSub(4.0), _FractionSub(4, 1)):
        with pytest.raises(TypeError, match="must be finite signed int"):
            ConcurrencyJobSpec("j_sub", peak_vram_gib=sub)
    with pytest.raises(TypeError, match="must be strict signed int"):
        ConcurrencyJobSpec("j_wsub", peak_vram_gib=4.0, width=_IntSub(256))
    with pytest.raises(ValueError, match="control characters"):
        ConcurrencyJobSpec("bad\x85id", peak_vram_gib=4.0)


def test_p1_4_cycles_depth_cap_dag_sharing_and_p2_6_secondary_guards() -> None:
    """P1-4 cyclic trees + P2-2/P2-4/P2-6 secondary guards & scheduler lifecycle."""
    with strict_ieee_fp32_guard():
        t = torch.ones(2, 2, dtype=torch.float32)
        cyc_d: dict[str, Any] = {}
        cyc_d["self"] = cyc_d
        cyc_l: list[Any] = []
        cyc_l.append(cyc_l)

        deep: Any = t
        for _ in range(70):
            deep = [deep]

        with BlackwellAsyncPrefetchPipeline("cpu", device="cpu") as pipe:
            for bad_tree, pat in (
                (cyc_d, "CYCLIC_TENSOR_TREE"),
                (cyc_l, "CYCLIC_TENSOR_TREE"),
                (deep, "TENSOR_TREE_TOO_DEEP"),
            ):
                with pytest.raises(ValueError, match=pat):
                    list(pipe.iter_batches([bad_tree]))

            # Non-cyclic shared DAG references remain 100% valid!
            shared = [t]
            out_dag = list(pipe.iter_batches([(shared, shared)]))
            assert len(out_dag) == 1 and torch.equal(out_dag[0][0][0], t), "DAG sharing broken"

            # P2-6: bytearray / memoryview / range rejected
            for bad_seq in (bytearray(), memoryview(b""), range(0)):
                with pytest.raises(TypeError, match="iterable of tensor batches"):
                    list(pipe.iter_batches(bad_seq))
                with pytest.raises(TypeError, match="sequence of ConcurrencyJobSpec"):
                    pack_oom_proof_waves(bad_seq, "sm_120")  # type: ignore[arg-type]

            # P2-6: re-entrant iter_batches() rejected fail-closed
            it1 = pipe.iter_batches([t, t])
            _ = next(it1)
            with pytest.raises(RuntimeError, match="PIPELINE_REENTRANT_ITERATION"):
                list(pipe.iter_batches([t]))
            it1.close()

        # Cyclic inputs & cyclic outputs rejected in PureFP32CUDAGraphRunner
        with PureFP32CUDAGraphRunner(lambda x: x, warmup_steps=3) as cg:
            with pytest.raises(ValueError, match="CYCLIC_TENSOR_TREE"):
                cg.capture(cyc_d)
            with pytest.raises(ValueError, match="TENSOR_TREE_TOO_DEEP"):
                cg.capture(deep)
            # Reserved kwarg name 'clone_output' rejected at capture()
            with pytest.raises(CUDAGraphContractError, match="RESERVED_KWARG_NAME"):
                cg.capture(t, clone_output=t)

        with PureFP32CUDAGraphRunner(lambda _x: cyc_d, warmup_steps=3) as cg_cyc_out:
            with pytest.raises(ValueError, match="CYCLIC_TENSOR_TREE"):
                cg_cyc_out.capture(t)

        # P2-2 / CARBON-C4E-P2-1: CPU inplace reset, static output aliasing, & stride drift
        x0 = torch.zeros(4, dtype=torch.float32)

        def _ip(v: torch.Tensor) -> torch.Tensor:
            v.add_(1.0)
            return v * 2.0

        with PureFP32CUDAGraphRunner(_ip, warmup_steps=3) as cg_ip:
            cap_v = cg_ip.capture(x0)
            assert torch.equal(x0, torch.zeros(4)), "CPU capture must not mutate caller input"
            assert torch.equal(cap_v, torch.full((4,), 2.0)), "CPU warmup must not accumulate 3x"
            r1 = cg_ip.replay(x0)
            r2 = cg_ip.replay(torch.ones(4, dtype=torch.float32))
            assert r1 is r2, "CPU clone_output=False must match CUDA static output aliasing"
            assert torch.equal(r2, torch.full((4,), 4.0)), "Expected (1+1)*2=4"
            r3 = cg_ip.replay(x0, clone_output=True)
            assert r3 is not r2, "clone_output=True must return fresh copy"

        # Non-contiguous stride matching, stride drift rejection, & broadcast stride-0 rejection
        base_mat = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        t_nc = base_mat.t()  # shape (4, 3), stride (1, 4)
        with PureFP32CUDAGraphRunner(
            lambda m: m + 1.0, warmup_steps=3, require_contiguous=False
        ) as cg_nc:
            cg_nc.capture(t_nc)
            ok_nc = torch.arange(12, 24, dtype=torch.float32).reshape(3, 4).t()
            assert torch.equal(cg_nc.replay(ok_nc), ok_nc + 1.0), "Matching stride must pass"
            c_mat = ok_nc.contiguous()  # same shape (4, 3), stride (3, 1) != (1, 4)!
            with pytest.raises(CUDAGraphContractError, match="STRIDE_DRIFT_REJECTED"):
                cg_nc.replay(c_mat)
            bcast = torch.ones(1, 3, dtype=torch.float32).expand(4, 3)  # stride (0, 1)
            with pytest.raises(CUDAGraphContractError, match="OVERLAPPING_STRIDE_UNSUPPORTED"):
                cg_nc.capture(bcast)

        # P2-4: atomic OOMProofSlotGuard.reset() + max_history + min_free_gib + warn band
        g = OOMProofSlotGuard(
            initial_microbatch_size=8,
            min_microbatch_size=1,
            warn_watermark=0.80,
            high_watermark=0.85,
            min_free_gib=20.0,
            max_history=3,
            mem_info_oracle=lambda: (15 * (1024**3), 100 * (1024**3)),
            empty_cache_fn=lambda: None,
        )
        # 85% used / 15 GiB free < 20 GiB triggers escalation
        g.check_step(step=0)  # enable_grad_ckpt
        g.check_step(step=1)  # mb 8->4
        g.check_step(step=2)  # mb 4->2
        g.check_step(step=3)  # mb 2->1
        assert len(g.history) == 3, f"max_history=3 violated: {len(g.history)}"
        assert g.microbatch_size == 1, "Expected microbatch_size=1"
        with pytest.raises(TypeError, match="grad_ckpt_enabled must be strict bool"):
            g.reset(microbatch_size=8, grad_ckpt_enabled="bad")  # type: ignore[arg-type]
        assert g.microbatch_size == 1, "Atomic reset() must not partially mutate microbatch_size"

        # min_free_gib alone (used=50% < high=85%, yet free=5 GiB < min_free_gib=10 GiB)
        g_mf = OOMProofSlotGuard(
            min_free_gib=10.0,
            mem_info_oracle=lambda: (5 * (1024**3), 10 * (1024**3)),
            empty_cache_fn=lambda: None,
        )
        assert g_mf.check_step(step=0).stage == BackoffStage.ENABLE_GRAD_CKPT, (
            "min_free_gib must trigger escalation even below high_watermark"
        )
        # Warn band resets healthy streak
        g_warn = OOMProofSlotGuard(
            warn_watermark=0.80,
            high_watermark=0.90,
            mem_info_oracle=lambda: (18 * (1024**3), 100 * (1024**3)),
        )
        assert "warn_band" in g_warn.check_step(step=0).reason, "Expected warn_band reason"

        # P2-6: MPSWaveScheduler empty plan & mid-flight replan protection
        sched = MPSWaveScheduler("sm_120", policy="dynamic_mps_oom_proof")
        sched.plan_waves([])
        with pytest.raises(ValueError, match="WAVE_PLAN_EMPTY"):
            sched.mark_wave_complete(0)
        j = [ConcurrencyJobSpec("solo", peak_vram_gib=4.0)]
        sched.plan_waves(j)
        _ = sched.next_wave()
        with pytest.raises(RuntimeError, match="WAVE_IN_FLIGHT"):
            sched.plan_waves(j)
        sched.plan_waves(j, force=True)
        assert sched.remaining_wave_count == 1, "force=True replan should reset schedule"


@settings(derandomize=True, database=None, max_examples=40, deadline=None)
@given(
    n_assets=st.integers(min_value=10**13, max_value=10**24),
    width=st.sampled_from((2560, 3072, 3584, 4096)),
)
def test_p2_5_autosizer_exact_ceil_never_underestimates_above_2p53(
    n_assets: int, width: int
) -> None:
    """P2-5: ceil_vram_gb >= exact_vram_gib even when 1 FP64 ULP exceeds 0.001 GiB."""
    _, exact_f, ceil_fp = V15EffectiveInfoAutoSizer._estimate_fp32_params_and_vram_exact(
        width=width,
        depth=6,
        experts=4,
        phys_dim=253,
        n_assets=n_assets,
        grad_ckpt=True,
        zero_copy=True,
    )
    assert math.isfinite(ceil_fp) and Fraction(ceil_fp) >= exact_f, (
        f"Underestimated exact_vram_gib at n_assets={n_assets}: {ceil_fp} < {float(exact_f)}"
    )
    # Also test exact audit repro point n_assets=10**16 + 21
    _, ex_rep, ce_rep = V15EffectiveInfoAutoSizer._estimate_fp32_params_and_vram_exact(
        width=4096,
        depth=4,
        experts=1,
        phys_dim=253,
        n_assets=10**16 + 21,
        grad_ckpt=True,
        zero_copy=True,
    )
    assert Fraction(ce_rep) >= ex_rep, "Exact repro 10**16+21 underestimated"


def test_comprehensive_edge_branches_and_api_properties() -> None:
    """Exercise remaining validation, rational boundary, tree, scheduler, and runner branches."""
    # Exact numpy signed int / IEEE float32 / float64 non-finite / negative / family_id
    j_np = ConcurrencyJobSpec(
        job_id="np_ok",
        peak_vram_gib=np.float32(4.0),
        worker_private_ram_gib=np.int64(1),
        estimated_duration_s=np.int32(30),
        width=np.int64(128),  # type: ignore[arg-type]
        family_id="F1",
    )
    assert j_np.peak_vram_gib == 4.0 and j_np.family_id == "F1", "NumPy scalar job spec failed"

    with pytest.raises(ValueError, match="finite"):
        ConcurrencyJobSpec(job_id="np_nan", peak_vram_gib=np.float64(float("nan")))
    with pytest.raises(ValueError, match="must be >= 0"):
        ConcurrencyJobSpec(job_id="neg_ram", peak_vram_gib=2.0, worker_private_ram_gib=-0.5)
    with pytest.raises(TypeError, match="must be str"):
        ConcurrencyJobSpec(job_id=123, peak_vram_gib=2.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty stripped"):
        ConcurrencyJobSpec(job_id="ok", peak_vram_gib=2.0, family_id=" ")
    with pytest.raises(TypeError, match="target must be str"):
        compute_oom_proof_concurrency_plan(2.0, 120)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="policy must be str"):
        compute_oom_proof_concurrency_plan(2.0, "sm_120", policy=1)  # type: ignore[arg-type]

    # Hex fallback for _safe_frac_str & overflow/underflow checks on internal rational helpers
    huge_den = Fraction(1, 1 << 12005)
    assert mod._safe_frac_str(huge_den).startswith("0x1/0x"), "Expected hex fallback string"
    with pytest.raises(ValueError, match="must be >="):
        mod._require_rational(1, "x", min_value=Fraction(2, 1))
    with pytest.raises(ValueError, match="must be <="):
        mod._require_rational(5, "x", max_value=Fraction(2, 1))
    big_f = Fraction(10**400, 1)
    with pytest.raises(ValueError, match="overflows IEEE-754"):
        mod._ceil_fp64(big_f)
    with pytest.raises(ValueError, match="overflows IEEE-754"):
        mod._floor_fp64(big_f)
    assert math.isinf(mod._floor_fp64_or_inf(big_f)), "Expected +inf on _floor_fp64_or_inf"
    dbl_max_plus = Fraction(1.7976931348623157e308) + Fraction(1, 1)
    with pytest.raises(ValueError, match="overflows IEEE-754"):
        mod._ceil_fp64(dbl_max_plus)
    with pytest.raises(ValueError, match="strictly positive"):
        mod._strict_lt_memory_fraction(Fraction(0, 1), Fraction(96, 1))
    assert mod._strict_lt_memory_fraction(Fraction(120, 1), Fraction(96, 1)) < 1.0, (
        "Clamped ratio > 1 must still stay strictly < 1.0"
    )
    with pytest.raises(ValueError, match="underflows"):
        mod._strict_lt_memory_fraction(Fraction(5e-324), Fraction(96, 1))

    # width=128 min_rung recommendation & host_ram bottleneck & _build_verified_wave fail-closed
    with pytest.raises(OOMBudgetInfeasibleError, match="min_rung"):
        compute_oom_proof_concurrency_plan(83.0, "sm_120", width=128)
    pl_hr = compute_oom_proof_concurrency_plan(
        2.0,
        "sm_120",
        worker_private_ram_gib=30.0,
        shared_slab_gib=20.0,
        policy="dynamic_mps_oom_proof",
    )
    assert pl_hr.max_safe_workers == 1 and pl_hr.bottleneck_resource == "host_ram", (
        f"Expected host_ram bottleneck at W=1, got {pl_hr}"
    )
    with pytest.raises(TypeError, match="must be ConcurrencyJobSpec"):
        pack_oom_proof_waves(["not_a_job"], "sm_120")  # type: ignore[list-item]

    params = mod._resolve_budget_params(
        target="sm_120",
        policy="rung3_strict_cap2",
        shared_slab_gib=0,
        safety_mult=None,
        cuda_ctx_overhead_gib=None,
        allocator_reserve_gib=None,
        usable_vram_gib=None,
        usable_host_ram_gib=None,
        max_workers=None,
    )
    assert mod._wave_fits_exact((), params) == (True, None), "Empty wave must fit"
    with pytest.raises(ValueError, match="empty job list"):
        mod._build_verified_wave(wave_index=0, jobs=(), params=params)
    with pytest.raises(OOMBudgetInfeasibleError, match="OOM_PROOF_FAILED"):
        mod._build_verified_wave(
            wave_index=0,
            jobs=(ConcurrencyJobSpec("huge", peak_vram_gib=83.0),),
            params=params,
        )

    # MPSWaveScheduler properties & error paths
    sc = MPSWaveScheduler("sm_120", policy="rung3_strict_cap2")
    assert sc.target == "sm_120" and sc.policy == "rung3_strict_cap2", "Scheduler props mismatch"
    assert sc.current_plan is None and sc.remaining_wave_count == 0, "Unplanned props mismatch"
    with pytest.raises(RuntimeError, match="SCHEDULER_NOT_PLANNED"):
        sc.mark_wave_complete(0)
    with pytest.raises(TypeError, match="executor must be callable"):
        sc.run_waves([], "bad")  # type: ignore[arg-type]
    sc.plan_waves([ConcurrencyJobSpec("a", peak_vram_gib=2.0)])
    with pytest.raises(ValueError, match="must be <= 0"):
        sc.mark_wave_complete(5)

    # OOMProofSlotGuard properties & invalid ctor/method args
    with pytest.raises(ValueError, match="strictly < 1.0"):
        OOMProofSlotGuard(warn_watermark=0.5, high_watermark=1.0)
    with pytest.raises(TypeError, match="mem_info_oracle must be callable"):
        OOMProofSlotGuard(mem_info_oracle="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="empty_cache_fn must be callable"):
        OOMProofSlotGuard(empty_cache_fn="bad")  # type: ignore[arg-type]
    gg = OOMProofSlotGuard(mem_info_oracle=lambda: (80, 100), max_history=None)
    assert gg.precision_policy == "strict_ieee_fp32" and gg.stage == BackoffStage.NORMAL, (
        "SlotGuard props mismatch"
    )
    assert gg.grad_ckpt_enabled is False, "Expected grad_ckpt_enabled=False"
    gg.reset()  # default reset path
    with pytest.raises(TypeError, match="exc must be BaseException"):
        gg.record_oom_exception("not_exc")  # type: ignore[arg-type]

    # Tensor tree helpers: None, bad leaves, cycles/depth in _walk_tensors, _copy_into_static
    t1 = torch.ones(2, 2, dtype=torch.float32)
    assert mod._map_tensor_tree(None, lambda x, _p: x, "r") is None, "None map failed"
    with pytest.raises(TypeError, match="UNSUPPORTED_TREE_LEAF"):
        mod._map_tensor_tree("bad", lambda x, _p: x, "r")
    assert list(mod._walk_tensors({"a": t1, "b": None})) == [("root['a']", t1)], "walk dict failed"
    with pytest.raises(TypeError, match="UNSUPPORTED_TREE_LEAF"):
        list(mod._walk_tensors("bad"))
    cyc_w: list[Any] = []
    cyc_w.append(cyc_w)
    with pytest.raises(ValueError, match="CYCLIC_TENSOR_TREE"):
        list(mod._walk_tensors(cyc_w))
    deep_w: Any = t1
    for _ in range(70):
        deep_w = (deep_w,)
    with pytest.raises(ValueError, match="TENSOR_TREE_TOO_DEEP"):
        list(mod._walk_tensors(deep_w))

    assert mod._copy_into_static_tree(None, None) is True, "None static copy failed"
    assert mod._copy_into_static_tree(t1.clone(), torch.ones(3, 2)) is False, "Shape diff false"
    assert mod._copy_into_static_tree([t1.clone()], (t1,)) is False, "Type diff false"
    assert mod._copy_into_static_tree([t1.clone()], [t1, t1]) is False, "Len diff false"
    assert mod._copy_into_static_tree([t1.clone()], [t1 * 2]) is True, "List copy true"
    assert mod._copy_into_static_tree({"a": t1.clone()}, {"b": t1}) is False, "Dict keys diff"
    assert mod._copy_into_static_tree({"a": t1.clone()}, {"a": t1 * 3}) is True, "Dict copy true"
    assert mod._copy_into_static_tree(1, 1) is False, "Non-tensor copy false"

    # Overlapping strides (as_strided diagonal overlap) & numel<=1 & size-1 dim
    assert mod._has_overlapping_strides(torch.empty(0, 4)) is False, "Empty stride not overlapping"
    assert mod._has_overlapping_strides(torch.ones(1, 4).t()) is False, "Size-1 dim not overlapping"
    ov = torch.arange(6, dtype=torch.float32).as_strided((3, 3), (1, 1))
    assert mod._has_overlapping_strides(ov) is True, "as_strided (3,3)/(1,1) overlaps"
    with pytest.raises(RuntimeError, match="Unknown internal tree tag"):
        mod._tree_unflatten(("bad", None), [])

    # Pipeline & runner invalid device / kwarg / property / context-manager branches
    with pytest.raises(TypeError, match="device must be exact str"):
        BlackwellAsyncPrefetchPipeline("cpu", device=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported device type"):
        BlackwellAsyncPrefetchPipeline("sm_120", device="meta")
    with pytest.raises(ValueError, match="pin_memory=True requires a CUDA device"):
        BlackwellAsyncPrefetchPipeline("sm_120", device="cpu", pin_memory=True)

    with strict_ieee_fp32_guard():
        with BlackwellAsyncPrefetchPipeline("cpu") as pc:
            assert pc.target == "cpu" and pc.device == torch.device("cpu"), "CPU default device"
            with pytest.raises(TypeError, match="producer_stream must be"):
                list(pc.iter_batches([], producer_stream="bad"))
            with pytest.raises(TypeError, match="metrics must be Mapping"):
                pc.submit_telemetry("bad")  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="PIPELINE_CLOSED"):
            with pc:
                pass

        with pytest.raises(TypeError, match="device must be exact str"):
            PureFP32CUDAGraphRunner(lambda x: x, device=123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unsupported device type"):
            PureFP32CUDAGraphRunner(lambda x: x, device="meta")

        # Dynamic-shape output on CPU fallback + list input + properties + closed __enter__/capture
        dyn_state = {"sz": 2}
        with PureFP32CUDAGraphRunner(
            lambda xs: torch.zeros(dyn_state["sz"], dtype=torch.float32) + xs[0].sum(),
            warmup_steps=3,
            device="cpu",
        ) as rc:
            assert rc.warmup_steps == 3 and rc.auto_fallback_eager is False, "Props mismatch"
            assert rc.is_closed is False and rc.device is None and rc.input_specs == (), (
                "Initial runner props mismatch"
            )
            rc.capture([t1])
            assert rc.device == torch.device("cpu") and len(rc.input_specs) == 1, "Captured props"
            dyn_state["sz"] = 5
            assert tuple(rc.replay([t1]).shape) == (5,), "Dynamic CPU output rebind failed"
            with pytest.raises(TypeError, match="DICT_KEY_MUST_BE_STR"):
                rc.capture({1: t1})
        with pytest.raises(RuntimeError, match="CUDA_GRAPH_RUNNER_CLOSED"):
            rc.capture([t1])
        with pytest.raises(RuntimeError, match="CUDA_GRAPH_RUNNER_CLOSED"):
            with rc:
                pass

        # 0-input CPU runner + meta input device + stride drift eager fallback + kwargs bf16 cast
        with PureFP32CUDAGraphRunner(lambda: t1 + 1.0, warmup_steps=3) as r0:
            assert torch.equal(r0.capture(), t1 + 1.0), "0-input CPU capture failed"
        with PureFP32CUDAGraphRunner(lambda x: x, warmup_steps=3) as rm:
            with pytest.raises(CUDAGraphContractError, match="UNSUPPORTED_INPUT_DEVICE"):
                rm.capture(torch.empty(2, device="meta", dtype=torch.float32))
        with PureFP32CUDAGraphRunner(
            lambda m: m * 2.0, warmup_steps=3, require_contiguous=False, auto_fallback_eager=True
        ) as r_sfb:
            nc = torch.arange(6, dtype=torch.float32).reshape(2, 3).t()
            r_sfb.capture(nc)
            cc = nc.contiguous()
            assert torch.equal(r_sfb.replay(cc), cc * 2.0) and r_sfb.eager_fallback_count == 1, (
                "Stride drift eager fallback failed"
            )
        with PureFP32CUDAGraphRunner(
            lambda x: torch.zeros(x.shape, dtype=torch.bfloat16).float(), warmup_steps=3
        ) as r_kwdt:
            with pytest.raises(StrictFP32ViolationError, match="STRICT_FP32_POLICY_VIOLATION"):
                r_kwdt.capture(t1)


class _StrSub(str):
    pass


@settings(derandomize=True, database=None, max_examples=26, deadline=None)
@given(
    unit=st.sampled_from(("Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as")),
    val=st.integers(min_value=1, max_value=16),
)
def test_prop_c4e_p2_p1_2_timedelta64_rejected_all_units(unit: str, val: int) -> None:
    """C4E-P2-P1-2: np.timedelta64 is rejected across ALL units (zero DeprecationWarning)."""
    td = np.timedelta64(val, unit)  # type: ignore[call-overload]
    with pytest.raises(TypeError, match="must be finite signed int"):
        ConcurrencyJobSpec(job_id="td", peak_vram_gib=td)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be finite signed int"):
        compute_oom_proof_concurrency_plan(td, "sm_120")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be strict signed int"):
        PureFP32CUDAGraphRunner(lambda x: x, warmup_steps=td)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be strict signed int"):
        OOMProofSlotGuard(initial_microbatch_size=td)  # type: ignore[arg-type]


def test_pass3_audit_regressions_all_p1_p2_items() -> None:
    """Verify Pass-3 fixes: NaT timedelta64, CPU replay dispatch guard, P2-1, P2-2, P2-3."""
    # Generic & unit-qualified NaT timedelta64 rejected with zero DeprecationWarning in prod code
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*generic.*", category=DeprecationWarning)
        td_nat_generic = np.timedelta64("NaT")
    for td_nat in (td_nat_generic, np.timedelta64("NaT", "ns")):
        with pytest.raises(TypeError, match="must be finite signed int"):
            ConcurrencyJobSpec(
                job_id="td_nat",
                peak_vram_gib=td_nat,  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="must be strict signed int"):
            mod._require_strict_int(td_nat, "x")

    # C4E-P2-P2-1: residual int_max_str_digits on subclasses, lists, oracle tuple, dict keys
    huge = 10**5000
    with pytest.raises(TypeError, match="must be strict bool"):
        mod._require_strict_bool(_IntSub(huge), "flag")
    with pytest.raises(TypeError, match="must be strict bool"):
        mod._require_strict_bool([huge], "flag")
    assert "num_bits=" in mod._safe_repr(_FractionSub(huge, 1)), "FractionSub _safe_repr failed"
    assert "len=" in mod._safe_repr("x" * 400), "Long repr truncation failed"

    g_bad_tup = OOMProofSlotGuard(mem_info_oracle=lambda: (huge,))  # type: ignore[arg-type,return-value]
    with pytest.raises(TypeError, match="2-tuple"):
        g_bad_tup.check_step()

    t = torch.ones(4, 4, dtype=torch.float32)
    assert list(mod._walk_tensors({huge: t}))[0][0].startswith("root[<int"), "walk huge key"
    assert huge in mod._map_tensor_tree({huge: t}, lambda x, _p: x, "r"), "map huge key"
    with pytest.raises(TypeError, match="DICT_KEY_MUST_BE_STR"):
        mod._tree_flatten({huge: t})

    # C4E-P2-P2-1: feasible exact-Fraction plans with 2**2000 components succeed cleanly!
    pl_2k = compute_oom_proof_concurrency_plan(
        Fraction(1, 1 << 2000),
        "sm_120",
        worker_private_ram_gib=0,
        safety_mult=1 << 2000,
    )
    assert pl_2k.max_safe_workers == 2 and math.isinf(pl_2k.certificate.safety_mult), (
        "Feasible 2**2000 safety_mult plan must succeed with W=2 and inf display float"
    )
    assert pl_2k.certificate.exact_proof_fractions["vram_required_gib"] == "5/1", (
        "Exact rational sum for W=2 (2*1 + 2*1 ctx + 1 reserve) must be 5/1"
    )
    pl_cpu_2k = compute_oom_proof_concurrency_plan(
        4.0,
        "cpu",
        cuda_ctx_overhead_gib=1 << 2000,
        allocator_reserve_gib=1 << 2000,
    )
    assert (
        pl_cpu_2k.max_safe_workers == 1
        and math.isinf(pl_cpu_2k.certificate.cuda_ctx_overhead_gib)
        and math.isinf(pl_cpu_2k.certificate.allocator_reserve_gib)
    ), "Feasible CPU 2**2000 ctx/reserve plan must succeed with inf display floats"

    # C4E-P2-P2-3: str subclass rejected for device
    with pytest.raises(TypeError, match="device must be exact str"):
        BlackwellAsyncPrefetchPipeline("cpu", device=_StrSub("cpu"))
    with pytest.raises(TypeError, match="device must be exact str"):
        PureFP32CUDAGraphRunner(lambda x: x, device=_StrSub("cpu"))

    # C4E-P2-P2-3: diamond DAG 2^20 blowup aborted cleanly by _MAX_TREE_NODES
    dag: Any = t
    for _ in range(20):
        dag = (dag, dag)
    with pytest.raises(ValueError, match="TENSOR_TREE_TOO_LARGE"):
        mod._map_tensor_tree(dag, lambda x, _p: x, "r")
    with pytest.raises(ValueError, match="TENSOR_TREE_TOO_LARGE"):
        list(mod._walk_tensors(dag))
    with pytest.raises(ValueError, match="TENSOR_TREE_TOO_LARGE"):
        mod._tree_flatten(dag)

    with strict_ieee_fp32_guard():
        # C4E-P2-P1-1: CPU replay() & eager-drift fallback block covert autocast bf16 & fp16!
        flag = {"on": False}

        def _cpu_amp(x: torch.Tensor) -> torch.Tensor:
            if flag["on"]:
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    return (x @ x).float()
            return x @ x

        with PureFP32CUDAGraphRunner(_cpu_amp, warmup_steps=3, auto_fallback_eager=True) as rc:
            rc.capture(t)
            flag["on"] = True
            with pytest.raises(StrictFP32ViolationError, match="STRICT_FP32_POLICY_VIOLATION"):
                rc.replay(t)
            with pytest.raises(StrictFP32ViolationError, match="STRICT_FP32_POLICY_VIOLATION"):
                rc.replay(torch.ones(6, 6, dtype=torch.float32))

        # C4E-P2-P1-3: failed CPU re-capture resets mode="uninitialized"
        boom_flag = {"on": False}

        def _cpu_boom(x: torch.Tensor) -> torch.Tensor:
            if boom_flag["on"]:
                raise RuntimeError("RECAP_CPU_BOOM")
            return x + 1.0

        with PureFP32CUDAGraphRunner(_cpu_boom, warmup_steps=3) as rcb:
            rcb.capture(t)
            assert rcb.mode == "cpu_eager_fallback", "Expected cpu_eager_fallback"
            boom_flag["on"] = True
            with pytest.raises(RuntimeError, match="RECAP_CPU_BOOM"):
                rcb.capture(t)
            assert rcb.is_captured is False and rcb.mode == "uninitialized", (
                f"Failed CPU recapture left stale mode={rcb.mode}"
            )

        # C4E-P2-P2-2: CPU default require_contiguous=True + auto_fallback_eager=True falls back!
        with PureFP32CUDAGraphRunner(
            lambda m: m + 5.0, warmup_steps=3, auto_fallback_eager=True
        ) as rnc:
            rnc.capture(t)
            t_t = torch.arange(16, dtype=torch.float32).reshape(4, 4).t()
            y_t = rnc.replay(t_t)
            assert rnc.eager_fallback_count == 1 and torch.equal(y_t, t_t + 5.0), (
                "CPU non-contig eager fallback failed"
            )

        # C4E-P2-P2-3: uint16/32/64 & quint8 blocked in capture dispatch mode
        for u_name in ("uint16", "uint32", "uint64"):
            u_dt = getattr(torch, u_name, None)
            if isinstance(u_dt, torch.dtype):
                with PureFP32CUDAGraphRunner(
                    lambda x, _dt=u_dt: x.to(_dt).float(), warmup_steps=3
                ) as ru:
                    with pytest.raises(
                        StrictFP32ViolationError, match="STRICT_FP32_POLICY_VIOLATION"
                    ):
                        ru.capture(t)

        def _quant_fn(x: torch.Tensor) -> torch.Tensor:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return torch.quantize_per_tensor(x, 0.1, 0, torch.quint8).dequantize()

        with PureFP32CUDAGraphRunner(_quant_fn, warmup_steps=3) as rq:
            with pytest.raises(StrictFP32ViolationError, match="STRICT_FP32_POLICY_VIOLATION"):
                rq.capture(t)

    # C4E-P2-P2-3: metrics_45_autosize_audit exact finite ceiling in [1.8e305, DBL_MAX]
    for n_huge in (10**308, 10**309, 10**310):
        _, ex_h, ce_h = V15EffectiveInfoAutoSizer._estimate_fp32_params_and_vram_exact(
            width=4096,
            depth=4,
            experts=1,
            phys_dim=253,
            n_assets=n_huge,
            grad_ckpt=True,
            zero_copy=True,
        )
        assert math.isfinite(ce_h) and Fraction(ce_h) >= ex_h, (
            f"Premature inf or underestimate at n_assets={n_huge}: ce_h={ce_h}"
        )
    with pytest.raises(TypeError, match="grad_ckpt must be strict bool"):
        V15EffectiveInfoAutoSizer._estimate_fp32_params_and_vram_exact(
            width=4096,
            depth=4,
            experts=1,
            phys_dim=253,
            n_assets=100,
            grad_ckpt=1,  # type: ignore[arg-type]
            zero_copy=True,
        )
    with pytest.raises(TypeError, match="zero_copy must be strict bool"):
        V15EffectiveInfoAutoSizer._estimate_fp32_params_and_vram_exact(
            width=4096,
            depth=4,
            experts=1,
            phys_dim=253,
            n_assets=100,
            grad_ckpt=True,
            zero_copy=1,  # type: ignore[arg-type]
        )


def test_pass4_audit_regressions_copy_static_and_fallback_counter() -> None:
    """Verify Pass-4 P2 fixes: huge-key _copy_into_static_tree and atomic fallback counters."""
    huge = 10**5000
    t = torch.arange(16, dtype=torch.float32).reshape(4, 4)

    # C4E-P3-P2-1 / CARBON-C4E-R3-P2-1: direct & cpu_eager_fallback huge int/tuple dict keys
    for key_obj in (huge, (huge,)):
        dst = {key_obj: torch.zeros_like(t)}
        assert mod._copy_into_static_tree(dst, {key_obj: t * 2.0}) is True, (
            "Huge-key _copy_into_static_tree must return True"
        )
        assert torch.equal(dst[key_obj], t * 2.0), "Huge-key static copy content mismatch"

    with strict_ieee_fp32_guard():
        with PureFP32CUDAGraphRunner(lambda x: {huge: x + 1.0}, warmup_steps=3) as r_int:
            r_int.capture(t)
            y_int = r_int.replay(t * 2.0, clone_output=True)
            assert torch.equal(y_int[huge], t * 2.0 + 1.0), "Huge int key CPU replay failed"

        with PureFP32CUDAGraphRunner(lambda x: {(huge,): x + 2.0}, warmup_steps=3) as r_tup:
            r_tup.capture(t)
            y_tup = r_tup.replay(t * 3.0, clone_output=True)
            assert torch.equal(y_tup[(huge,)], t * 3.0 + 2.0), "Huge tuple key CPU replay failed"

        # C4E-P3-P2-2 / CARBON-C4E-R3-P2-2: rejected/failing drifted replays keep count == 0
        bf16_const = torch.ones(6, 6, dtype=torch.bfloat16)
        bf16_same = torch.ones(4, 4, dtype=torch.bfloat16)
        state = {"mode": "ok"}

        def _cpu_guard_fn(x: torch.Tensor) -> torch.Tensor:
            if state["mode"] == "amp":
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    return (x @ x).float()
            if state["mode"] == "boom":
                raise RuntimeError("DRIFT_CPU_BOOM")
            if state["mode"] == "bad_out":
                return bf16_const if x.shape[0] == 6 else bf16_same
            return x @ x

        with PureFP32CUDAGraphRunner(
            _cpu_guard_fn, warmup_steps=3, auto_fallback_eager=True
        ) as r_cnt:
            r_cnt.capture(t)
            x_drift = torch.ones(6, 6, dtype=torch.float32)
            state["mode"] = "amp"
            with pytest.raises(StrictFP32ViolationError, match="STRICT_FP32_POLICY_VIOLATION"):
                r_cnt.replay(x_drift)
            state["mode"] = "boom"
            with pytest.raises(RuntimeError, match="DRIFT_CPU_BOOM"):
                r_cnt.replay(x_drift)
            state["mode"] = "bad_out"
            with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
                r_cnt.replay(x_drift)
            with pytest.raises(TypeError, match="PRECISION_POLICY_VIOLATION"):
                r_cnt.replay(t)
            assert r_cnt.replay_count == 0 and r_cnt.eager_fallback_count == 0, (
                f"Failed CPU replays mutated counters: replay={r_cnt.replay_count} "
                f"fallback={r_cnt.eager_fallback_count}"
            )
            state["mode"] = "ok"
            y_ok = r_cnt.replay(x_drift)
            assert torch.equal(y_ok, x_drift @ x_drift), "Valid drifted CPU replay mismatch"
            assert r_cnt.replay_count == 0 and r_cnt.eager_fallback_count == 1, (
                f"Expected fallback=1 after valid CPU drift, got {r_cnt.eager_fallback_count}"
            )
